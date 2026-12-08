"""Persistent Triton gated delta kernels with document and intra-document parallelism."""

from __future__ import annotations

import contextlib
import functools
import math
import weakref
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

try:
    from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel
    from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd_kernel, recompute_w_u_fwd_kernel
    from fla.ops.utils.index import prepare_chunk_indices

    from halo.kernels.gated_delta_backward import (
        _supports_hopper_triton,
        chunk_bwd_dqkwg_hopper_triton,
    )

    _HAS_FLA_KERNELS = True
except Exception:  # pragma: no cover - hosts without fla Triton kernels
    _HAS_FLA_KERNELS = False

from halo.env import env_str
from halo.kernels.gdn_cutedsl_sm90 import (
    GdnReferenceImplementations,
    cutedsl_gdn_enabled,
    probe_cutedsl_gdn_capabilities,
    register_gdn_reference_implementations,
)
from halo.kernels.tensor_memo import TensorMemo

_GDN_BT = 64
_GDN_BM = 32
_GDN_BV = 32
_GDN_RECOMP_BV = 32
_GDN_SCAN_BV = 16
_GDN_BWD_BV = 16
_GDN_BK_M = 32
_GDN_L2_EPS = 1e-6
_GDN_RCP_LN2 = 1.0 / math.log(2.0)
_GDN_DEFAULT_MAX_CHUNKS_PER_PART = 16
_GDN_SINGLE_PASS_MAX_CHUNKS = 1 << 20
_GDN_MAX_PARTS_PER_DOC = 8
# Base-2 cumulative decay cutoff: 2^-36 < 1.5e-11 (equivalent to exp(-25) in natural log).
# Since ||I - beta_t k_t k_t^T||_2 <= 1 for ||k_t||_2 = 1 and beta_t in (0, 1), ||M_p||_2 <= 2^(gamma_acc).
_GDN_DECAY_CUTOFF_LOG2 = -36.0
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@dataclass(frozen=True)
class PartitionPlan:
    """Host+device partition schedule across documents and intra-document CP slices."""

    # [N_parts, 7] int64: (doc_id, bos, eos, c_start, c_end, boh_doc, part_in_doc)
    part_meta: torch.Tensor
    # [N_docs, 2] int64: (first_part_idx, num_parts)
    doc_part_span: torch.Tensor
    # [N_pass1_fwd] int64: partition indices needing Pass-1 fwd (part_in_doc < doc_num_parts - 1, or doc_num_parts == 1)
    fwd_pass1_ids: torch.Tensor
    # [N_interior] int64: partition indices needing M_p summary (0 < part_in_doc < doc_num_parts - 1)
    interior_ids: torch.Tensor
    # [N_pass3_fwd] int64: partition indices needing Pass-3 fwd (part_in_doc >= 1)
    fwd_pass3_ids: torch.Tensor
    # [N_pass1_bwd] int64: partition indices needing Pass-1 bwd (part_in_doc > 0, or doc_num_parts == 1)
    bwd_pass1_ids: torch.Tensor
    # [N_pass3_bwd] int64: partition indices needing Pass-3 bwd (part_in_doc < doc_num_parts - 1)
    bwd_pass3_ids: torch.Tensor
    # [N_multi_docs] int64: doc indices with num_parts > 1
    multi_doc_ids: torch.Tensor
    # [NT, 2] int64 chunk_indices (for varlen) or None (for dense)
    chunk_indices: torch.Tensor | None
    total_chunks: int
    has_multi_part: bool


def build_partition_plan(
    *,
    batch_size: int,
    seq_len: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device: torch.device,
    chunk_size: int = _GDN_BT,
    max_chunks_per_part: int = _GDN_DEFAULT_MAX_CHUNKS_PER_PART,
    max_parts_per_doc: int = _GDN_MAX_PARTS_PER_DOC,
) -> PartitionPlan:
    """Build document-parallel first, intra-card-CP second partition metadata. Short documents (<= max_chunks_per_part)
    get P=1 (single pass, zero summary overhead); long documents split into <= max_parts_per_doc partitions."""
    if cu_seqlens is None:
        doc_bounds = [(b * seq_len, (b + 1) * seq_len) for b in range(batch_size)]
    else:
        host_cu = cu_seqlens_cpu.tolist() if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu().tolist()
        doc_bounds = [(int(host_cu[i]), int(host_cu[i + 1])) for i in range(len(host_cu) - 1)]

    part_rows: list[list[int]] = []
    doc_spans: list[list[int]] = []
    fwd_pass1: list[int] = []
    interior: list[int] = []
    fwd_pass3: list[int] = []
    bwd_pass1: list[int] = []
    bwd_pass3: list[int] = []
    multi_docs: list[int] = []
    chunk_idx_rows: list[list[int]] = []

    boh = 0
    for doc_id, (bos, eos) in enumerate(doc_bounds):
        doc_len = max(0, eos - bos)
        nt_doc = (doc_len + chunk_size - 1) // chunk_size if doc_len > 0 else 0
        if cu_seqlens is not None:
            for c in range(nt_doc):
                chunk_idx_rows.append([doc_id, c])

        first_part = len(part_rows)
        if nt_doc == 0:
            doc_spans.append([first_part, 0])
            continue

        if nt_doc <= max_chunks_per_part:
            n_parts = 1
        else:
            n_parts = min(max_parts_per_doc, (nt_doc + max_chunks_per_part - 1) // max_chunks_per_part)
            # Never emit empty partitions.
            n_parts = min(n_parts, nt_doc)

        if n_parts > 1:
            multi_docs.append(doc_id)

        base_c = nt_doc // n_parts
        rem_c = nt_doc % n_parts
        c_cur = 0
        for p in range(n_parts):
            c_cnt = base_c + (1 if p < rem_c else 0)
            c_end = c_cur + c_cnt
            p_global = len(part_rows)
            part_rows.append([doc_id, bos, eos, c_cur, c_end, boh, p])
            if n_parts == 1:
                fwd_pass1.append(p_global)
                bwd_pass1.append(p_global)
            else:
                if p < n_parts - 1:
                    fwd_pass1.append(p_global)
                    bwd_pass3.append(p_global)
                if 0 < p < n_parts - 1:
                    interior.append(p_global)
                if p >= 1:
                    fwd_pass3.append(p_global)
                    bwd_pass1.append(p_global)
            c_cur = c_end

        doc_spans.append([first_part, n_parts])
        boh += nt_doc

    def _to_i64(rows, shape_if_empty):
        if not rows:
            return torch.empty(shape_if_empty, dtype=torch.int64, device=device)
        return torch.tensor(rows, dtype=torch.int64, device=device)

    ci_out = chunk_indices
    if cu_seqlens is not None and ci_out is None:
        ci_out = _to_i64(chunk_idx_rows, (0, 2))

    return PartitionPlan(
        part_meta=_to_i64(part_rows, (0, 7)),
        doc_part_span=_to_i64(doc_spans, (0, 2)),
        fwd_pass1_ids=_to_i64(fwd_pass1, (0,)),
        interior_ids=_to_i64(interior, (0,)),
        fwd_pass3_ids=_to_i64(fwd_pass3, (0,)),
        bwd_pass1_ids=_to_i64(bwd_pass1, (0,)),
        bwd_pass3_ids=_to_i64(bwd_pass3, (0,)),
        multi_doc_ids=_to_i64(multi_docs, (0,)),
        chunk_indices=ci_out,
        total_chunks=boh,
        has_multi_part=bool(multi_docs),
    )


@functools.lru_cache(maxsize=16)
def _cuda_sm_count(device_index: int) -> int:
    try:
        return int(torch.cuda.get_device_properties(device_index).multi_processor_count)
    except Exception:
        return 0


def choose_gdn_max_chunks_per_part(
    *,
    batch_size: int,
    is_varlen: bool,
    num_v_heads: int | None,
    head_v_dim: int | None,
    device: torch.device,
    max_chunks_per_part: int | None = None,
) -> int:
    """Choose intra-document CP partition chunk threshold: keep 1-pass recurrence whenever single-pass CTAs already
    saturate >=75% of GPU SMs (avoiding redundant Pass-1/M_p/scan/Pass-3 work), and enable multi-part affine CP
    whenever a small head/batch grid would otherwise under-occupy SMs."""
    if max_chunks_per_part is not None:
        return max(1, int(max_chunks_per_part))
    env_override = env_str("HALO_GDN_MAX_CHUNKS_PER_PART")
    if env_override:
        with contextlib.suppress(ValueError):
            parsed = int(env_override.strip())
            if parsed > 0:
                return parsed
    if num_v_heads is None or head_v_dim is None or device.type != "cuda":
        return _GDN_DEFAULT_MAX_CHUNKS_PER_PART
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _cuda_sm_count(int(dev_idx))
    if sm_count <= 0:
        return _GDN_DEFAULT_MAX_CHUNKS_PER_PART
    nv_fwd = (int(head_v_dim) + _GDN_BV - 1) // _GDN_BV
    ctas_per_doc = int(num_v_heads) * nv_fwd
    min_ctas = ctas_per_doc if is_varlen else max(1, int(batch_size)) * ctas_per_doc
    if min_ctas * 4 >= sm_count * 3:
        return _GDN_SINGLE_PASS_MAX_CHUNKS
    return _GDN_DEFAULT_MAX_CHUNKS_PER_PART


_varlen_plan_memo = TensorMemo(
    lambda cu: build_partition_plan(
        batch_size=1,
        seq_len=0,
        cu_seqlens=cu,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        device=cu.device,
    )
)
_varlen_plan_memos: dict[int, TensorMemo] = {_GDN_DEFAULT_MAX_CHUNKS_PER_PART: _varlen_plan_memo}
_dense_plan_cache: dict[tuple[int, int, str, int | None, int], PartitionPlan] = {}
_cpu_cu_plan_cache: dict[tuple[int, int, str, int | None, int], tuple[weakref.ref, PartitionPlan]] = {}


def _get_varlen_plan_memo(max_chunks_per_part: int) -> TensorMemo:
    memo = _varlen_plan_memos.get(max_chunks_per_part)
    if memo is None:
        if len(_varlen_plan_memos) > 16:
            _varlen_plan_memos.clear()
            _varlen_plan_memos[_GDN_DEFAULT_MAX_CHUNKS_PER_PART] = _varlen_plan_memo
        memo = TensorMemo(
            lambda cu, mc=max_chunks_per_part: build_partition_plan(
                batch_size=1,
                seq_len=0,
                cu_seqlens=cu,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                device=cu.device,
                max_chunks_per_part=mc,
            )
        )
        _varlen_plan_memos[max_chunks_per_part] = memo
    return memo


def get_partition_plan(
    *,
    batch_size: int,
    seq_len: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device: torch.device,
    num_v_heads: int | None = None,
    head_v_dim: int | None = None,
    max_chunks_per_part: int | None = None,
) -> PartitionPlan:
    """Memoized partition plan: zero D2H syncs on dense batches and at most one build per step on packed ``cu_seqlens``."""
    eff_max_chunks = choose_gdn_max_chunks_per_part(
        batch_size=batch_size,
        is_varlen=cu_seqlens is not None,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        device=device,
        max_chunks_per_part=max_chunks_per_part,
    )
    if cu_seqlens is None:
        key = (batch_size, seq_len, device.type, device.index, eff_max_chunks)
        plan = _dense_plan_cache.get(key)
        if plan is None:
            if len(_dense_plan_cache) > 64:
                _dense_plan_cache.clear()
            plan = build_partition_plan(
                batch_size=batch_size,
                seq_len=seq_len,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                device=device,
                max_chunks_per_part=eff_max_chunks,
            )
            _dense_plan_cache[key] = plan
        return plan
    if cu_seqlens_cpu is not None:
        cpu_key = (id(cu_seqlens_cpu), int(cu_seqlens_cpu._version), device.type, device.index, eff_max_chunks)
        cached = _cpu_cu_plan_cache.get(cpu_key)
        if cached is not None and cached[0]() is cu_seqlens_cpu:
            plan = cached[1]
            if chunk_indices is None or plan.chunk_indices is chunk_indices:
                return plan
        if len(_cpu_cu_plan_cache) > 64:
            _cpu_cu_plan_cache.clear()
        plan = build_partition_plan(
            batch_size=batch_size,
            seq_len=seq_len,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            device=device,
            max_chunks_per_part=eff_max_chunks,
        )
        _cpu_cu_plan_cache[cpu_key] = (weakref.ref(cu_seqlens_cpu), plan)
        return plan
    return _get_varlen_plan_memo(eff_max_chunks)(cu_seqlens)


def supports_persistent_gdn(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int = _GDN_BT,
    state_v_first: bool = False,
    allow_neg_eigval: bool = False,
    cp_context=None,
) -> bool:
    """Whether the inputs qualify for the SM90-safe persistent fused GDN path."""
    if triton is None or not _HAS_FLA_KERNELS or not torch.cuda.is_available():
        return False
    if not mixed_qkv.is_cuda or mixed_qkv.device.type != "cuda":
        return False
    if mixed_qkv.ndim != 3 or mixed_qkv.dtype not in _SUPPORTED_DTYPES:
        return False
    if a.device != mixed_qkv.device or b.device != mixed_qkv.device:
        return False
    if a_log.device != mixed_qkv.device or dt_bias.device != mixed_qkv.device:
        return False
    if chunk_size != _GDN_BT or state_v_first or allow_neg_eigval or cp_context is not None:
        return False
    if head_k_dim <= 0 or head_v_dim <= 0 or head_k_dim > 128 or head_v_dim > 128:
        return False
    if key_dim % head_k_dim != 0 or value_dim % head_v_dim != 0:
        return False
    if mixed_qkv.shape[-1] != 2 * key_dim + value_dim:
        return False
    num_k_heads = key_dim // head_k_dim
    num_v_heads = value_dim // head_v_dim
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads != 0:
        return False
    if a.shape[-1] != num_v_heads or b.shape[-1] != num_v_heads:
        return False
    return mixed_qkv.shape[0] > 0 and mixed_qkv.shape[1] > 0


# ---------------------------------------------------------------------------
# Pure-PyTorch Eager Reference Implementation (exact bit-faithful parity oracle)
# ---------------------------------------------------------------------------


def _gdn_affine_fwd_h_eager(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    plan: PartitionPlan,
    *,
    chunk_size: int = _GDN_BT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Eager reference for Document-Parallel + Affine Intra-Card-CP forward recurrence (matches serial recurrence)."""
    bsz, seq_len, num_k, k_dim = k.shape
    num_v, v_dim = u.shape[2], u.shape[3]
    group = num_v // num_k
    device = k.device
    nt_total = plan.total_chunks
    k_flat = k.reshape(bsz * seq_len, num_k, k_dim)
    w_flat = w.reshape(bsz * seq_len, num_v, k_dim)
    u_flat = u.reshape(bsz * seq_len, num_v, v_dim)
    g_flat = g.reshape(bsz * seq_len, num_v)

    h = torch.empty((nt_total, num_v, k_dim, v_dim), device=device, dtype=k.dtype)
    v_new_flat = torch.empty_like(u_flat)

    n_parts = plan.part_meta.shape[0]
    meta_list = plan.part_meta.tolist()
    doc_spans = plan.doc_part_span.tolist()

    part_b = (
        torch.zeros((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
        if plan.has_multi_part
        else None
    )
    part_m = (
        torch.zeros((n_parts, num_v, k_dim, k_dim), device=device, dtype=torch.float32)
        if plan.has_multi_part
        else None
    )
    skip_m = torch.zeros((n_parts, num_v), device=device, dtype=torch.bool) if plan.has_multi_part else None

    def _run_part_h(p_idx: int, init_state: torch.Tensor | None, write_out: bool) -> torch.Tensor:
        _, bos, eos, c_start, c_end, boh_doc, _ = meta_list[p_idx]
        state = (
            torch.zeros((num_v, k_dim, v_dim), device=device, dtype=torch.float32)
            if init_state is None
            else init_state.float().clone()
        )
        for c in range(c_start, c_end):
            t0 = bos + c * chunk_size
            t1 = min(bos + (c + 1) * chunk_size, eos)
            if write_out:
                h[boh_doc + c].copy_(state.to(h.dtype))
            wc = w_flat[t0:t1].transpose(0, 1).float()  # [HV, L, K]
            uc = u_flat[t0:t1].transpose(0, 1).float()  # [HV, L, V]
            kc = k_flat[t0:t1].transpose(0, 1).repeat_interleave(group, dim=0).float()  # [HV, L, K]
            gc = g_flat[t0:t1].transpose(0, 1).float()  # [HV, L]
            g_last = gc[:, -1]
            v_c = uc - torch.bmm(wc, state)  # [HV, L, V]
            if write_out:
                v_new_flat[t0:t1].copy_(v_c.transpose(0, 1).to(v_new_flat.dtype))
            v_scaled = v_c * torch.exp2(g_last[:, None] - gc)[:, :, None]
            state = state * torch.exp2(g_last)[:, None, None] + torch.bmm(kc.transpose(1, 2), v_scaled)
        return state

    def _run_part_m(p_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        _, bos, eos, c_start, c_end, _, _ = meta_list[p_idx]
        eye = torch.eye(k_dim, device=device, dtype=torch.float32).unsqueeze(0).expand(num_v, k_dim, k_dim).clone()
        gamma_acc = torch.zeros((num_v,), device=device, dtype=torch.float32)
        for c in range(c_start, c_end):
            t0 = bos + c * chunk_size
            t1 = min(bos + (c + 1) * chunk_size, eos)
            wc = w_flat[t0:t1].transpose(0, 1).float()
            kc = k_flat[t0:t1].transpose(0, 1).repeat_interleave(group, dim=0).float()
            gc = g_flat[t0:t1].transpose(0, 1).float()
            g_last = gc[:, -1]
            gamma_acc = gamma_acc + g_last
            decay = torch.exp2(g_last)[:, None, None]
            k_tilde = kc * torch.exp2(g_last[:, None] - gc)[:, :, None]
            eye = decay * eye - torch.bmm(k_tilde.transpose(1, 2), torch.bmm(wc, eye))
        cutoff = gamma_acc <= _GDN_DECAY_CUTOFF_LOG2
        if cutoff.any():
            eye = torch.where(cutoff[:, None, None], torch.zeros_like(eye), eye)
        return eye, cutoff

    # Pass 1: single-part docs + part 0 (writes outputs) + interior summaries B_p and M_p.
    for p_idx in plan.fwd_pass1_ids.tolist():
        doc_id, _, _, _, _, _, part_in_doc = meta_list[p_idx]
        n_doc_parts = doc_spans[doc_id][1]
        st = _run_part_h(p_idx, None, write_out=(part_in_doc == 0))
        if n_doc_parts > 1 and part_b is not None:
            part_b[p_idx] = st

    for p_idx in plan.interior_ids.tolist():
        assert part_m is not None and skip_m is not None
        m_mat, cut = _run_part_m(p_idx)
        part_m[p_idx] = m_mat
        skip_m[p_idx] = cut

    # Pass 2 + Pass 3 for multi-part documents.
    if plan.has_multi_part:
        assert part_b is not None and part_m is not None and skip_m is not None
        h_init = torch.zeros((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
        for doc_id in plan.multi_doc_ids.tolist():
            p0, n_doc_parts = doc_spans[doc_id]
            cur = part_b[p0]
            h_init[p0 + 1] = cur
            for off in range(1, n_doc_parts - 1):
                p_cur = p0 + off
                propagated = torch.bmm(part_m[p_cur], cur)
                cur = torch.where(skip_m[p_cur][:, None, None], part_b[p_cur], propagated + part_b[p_cur])
                h_init[p_cur + 1] = cur
        for p_idx in plan.fwd_pass3_ids.tolist():
            _run_part_h(p_idx, h_init[p_idx], write_out=True)

    return h, v_new_flat.view_as(u), part_m, skip_m


def _gdn_affine_bwd_dhu_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dv_local: torch.Tensor,
    scale: float,
    plan: PartitionPlan,
    part_m: torch.Tensor | None,
    skip_m: torch.Tensor | None,
    *,
    chunk_size: int = _GDN_BT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager reference for Document-Parallel + Affine Intra-Card-CP reverse backward recurrence."""
    bsz, seq_len, num_k, k_dim = k.shape
    num_v, v_dim = do.shape[2], do.shape[3]
    group = num_v // num_k
    device = k.device
    nt_total = plan.total_chunks

    q_flat = q.reshape(bsz * seq_len, num_k, k_dim)
    k_flat = k.reshape(bsz * seq_len, num_k, k_dim)
    w_flat = w.reshape(bsz * seq_len, num_v, k_dim)
    g_flat = g.reshape(bsz * seq_len, num_v)
    do_flat = do.reshape(bsz * seq_len, num_v, v_dim)
    dv_loc_flat = dv_local.reshape(bsz * seq_len, num_v, v_dim)

    dh = torch.empty((nt_total, num_v, k_dim, v_dim), device=device, dtype=k.dtype)
    dv_out_flat = torch.empty_like(do_flat)

    n_parts = plan.part_meta.shape[0]
    meta_list = plan.part_meta.tolist()
    doc_spans = plan.doc_part_span.tolist()
    part_d = (
        torch.zeros((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
        if plan.has_multi_part
        else None
    )

    def _run_part_dh(p_idx: int, init_dh: torch.Tensor | None, write_out: bool) -> torch.Tensor:
        _, bos, eos, c_start, c_end, boh_doc, _ = meta_list[p_idx]
        d_state = (
            torch.zeros((num_v, k_dim, v_dim), device=device, dtype=torch.float32)
            if init_dh is None
            else init_dh.float().clone()
        )
        for c in range(c_end - 1, c_start - 1, -1):
            t0 = bos + c * chunk_size
            t1 = min(bos + (c + 1) * chunk_size, eos)
            if write_out:
                dh[boh_doc + c].copy_(d_state.to(dh.dtype))
            qc = q_flat[t0:t1].transpose(0, 1).repeat_interleave(group, dim=0).float()
            kc = k_flat[t0:t1].transpose(0, 1).repeat_interleave(group, dim=0).float()
            wc = w_flat[t0:t1].transpose(0, 1).float()
            gc = g_flat[t0:t1].transpose(0, 1).float()
            doc = do_flat[t0:t1].transpose(0, 1).float()
            dv_l = dv_loc_flat[t0:t1].transpose(0, 1).float()
            g_last = gc[:, -1]

            dv_c = torch.bmm(kc, d_state) * torch.exp2(g_last[:, None] - gc)[:, :, None] + dv_l
            if write_out:
                dv_out_flat[t0:t1].copy_(dv_c.transpose(0, 1).to(dv_out_flat.dtype))
            q_scaled = qc * torch.exp2(gc)[:, :, None] * scale
            d_state = (
                d_state * torch.exp2(g_last)[:, None, None]
                + torch.bmm(q_scaled.transpose(1, 2), doc)
                - torch.bmm(wc.transpose(1, 2), dv_c)
            )
        return d_state

    # Pass 1: single-part docs + last partition of each multi-part doc (writes outputs) + interior summaries D_p.
    for p_idx in plan.bwd_pass1_ids.tolist():
        doc_id, _, _, _, _, _, part_in_doc = meta_list[p_idx]
        n_doc_parts = doc_spans[doc_id][1]
        is_last = part_in_doc == n_doc_parts - 1
        ds = _run_part_dh(p_idx, None, write_out=is_last)
        if n_doc_parts > 1 and part_d is not None:
            part_d[p_idx] = ds

    if plan.has_multi_part:
        assert part_d is not None and part_m is not None and skip_m is not None
        dh_end = torch.zeros((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
        for doc_id in plan.multi_doc_ids.tolist():
            p0, n_doc_parts = doc_spans[doc_id]
            cur = part_d[p0 + n_doc_parts - 1]
            dh_end[p0 + n_doc_parts - 2] = cur
            for off in range(n_doc_parts - 2, 0, -1):
                p_cur = p0 + off
                propagated = torch.bmm(part_m[p_cur].transpose(1, 2), cur)
                cur = torch.where(skip_m[p_cur][:, None, None], part_d[p_cur], propagated + part_d[p_cur])
                dh_end[p_cur - 1] = cur
        for p_idx in plan.bwd_pass3_ids.tolist():
            _run_part_dh(p_idx, dh_end[p_idx], write_out=True)

    return dh, dv_out_flat.view_as(do)


def persistent_gdn_eager_reference(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    save_h: bool = True,
    max_chunks_per_part: int = _GDN_DEFAULT_MAX_CHUNKS_PER_PART,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference matching :func:`persistent_gated_delta_rule` (uses the same affine
    intra-card-CP partition math so CPU tests verify both exactness and gradient parity against token-by-token GDN)."""
    del save_h, max_chunks_per_part
    bsz, seq_len, _ = mixed_qkv.shape
    num_k = key_dim // head_k_dim
    num_v = value_dim // head_v_dim
    group = num_v // num_k
    eff_scale = head_k_dim**-0.5 if scale is None else float(scale)

    q_raw, k_raw, v = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
    q_raw = q_raw.reshape(bsz, seq_len, num_k, head_k_dim).float()
    k_raw = k_raw.reshape(bsz, seq_len, num_k, head_k_dim).float()
    v_f = v.reshape(bsz, seq_len, num_v, head_v_dim).float()

    q_n = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + _GDN_L2_EPS)
    k_n = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + _GDN_L2_EPS)
    g_step = -torch.exp(a_log.float()) * F.softplus(a.float() + dt_bias.float())
    beta_f = torch.sigmoid(b.float())

    q_rep = q_n.repeat_interleave(group, dim=2).reshape(bsz * seq_len, num_v, head_k_dim)
    k_rep = k_n.repeat_interleave(group, dim=2).reshape(bsz * seq_len, num_v, head_k_dim)
    v_flat = v_f.reshape(bsz * seq_len, num_v, head_v_dim)
    g_flat = g_step.reshape(bsz * seq_len, num_v)
    beta_flat = beta_f.reshape(bsz * seq_len, num_v)

    if cu_seqlens is None:
        bounds = [(i * seq_len, (i + 1) * seq_len) for i in range(bsz)]
    else:
        host_cu = cu_seqlens_cpu.tolist() if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu().tolist()
        bounds = [(int(host_cu[i]), int(host_cu[i + 1])) for i in range(len(host_cu) - 1)]

    outs: list[torch.Tensor] = []
    for bos, eos in bounds:
        state = torch.zeros((num_v, head_k_dim, head_v_dim), device=mixed_qkv.device, dtype=torch.float32)
        for t in range(bos, eos):
            qt = q_rep[t]
            kt = k_rep[t]
            vt = v_flat[t]
            decay = torch.exp(g_flat[t])[:, None, None]
            bt = beta_flat[t][:, None]
            state = state * decay
            kv_mem = (state * kt[:, :, None]).sum(dim=1)
            delta = (vt - kv_mem) * bt
            state = state + kt[:, :, None] * delta[:, None, :]
            ot = (state * qt[:, :, None]).sum(dim=1) * eff_scale
            outs.append(ot)
    if not outs:
        return torch.empty((bsz, seq_len, num_v, head_v_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
    return torch.stack(outs, dim=0).reshape(bsz, seq_len, num_v, head_v_dim).to(mixed_qkv.dtype)


# ---------------------------------------------------------------------------
# Triton 3.6 + SM90 Hopper Zero-Spill Kernels
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "seq_len", "stride_m_b", "stride_m_t", "stride_m_d"])
    def _gdn_split_l2norm_qkv_kernel(
        mixed_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        n_rows,
        seq_len,
        stride_m_b,
        stride_m_t,
        stride_m_d,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_R: tl.constexpr,
        IS_CONTIGUOUS_D: tl.constexpr = False,
    ):
        """Fused 3D strided QKV split (zero-copy for B>=1) + Q/K FP32 L2-norm (eps=1e-6) + contiguous V copy."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        o_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        m_r = o_r < n_rows
        i_b = o_r // seq_len
        i_t = o_r % seq_len
        row_off = i_b * stride_m_b + i_t * stride_m_t
        key_dim = H * K

        if pid_h < H:
            o_k = tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            col_off = pid_h * K + o_k
            if IS_CONTIGUOUS_D:
                x = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :],
                    mask=m_rk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                x = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    mask=m_rk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) + 1e-6)
            y = x * rstd[:, None]
            tl.store(
                q_ptr + (o_r[:, None] * H + pid_h) * K + o_k[None, :],
                y.to(q_ptr.dtype.element_ty),
                mask=m_rk,
            )
            tl.store(q_rstd_ptr + o_r * H + pid_h, rstd, mask=m_r)
        elif pid_h < 2 * H:
            ih = pid_h - H
            o_k = tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            col_off = key_dim + ih * K + o_k
            if IS_CONTIGUOUS_D:
                x = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :],
                    mask=m_rk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                x = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    mask=m_rk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) + 1e-6)
            y = x * rstd[:, None]
            tl.store(
                k_ptr + (o_r[:, None] * H + ih) * K + o_k[None, :],
                y.to(k_ptr.dtype.element_ty),
                mask=m_rk,
            )
            tl.store(k_rstd_ptr + o_r * H + ih, rstd, mask=m_r)
        else:
            ihv = pid_h - 2 * H
            o_v = tl.arange(0, BV)
            m_v = o_v < V
            m_rv = m_r[:, None] & m_v[None, :]
            col_off = 2 * key_dim + ihv * V + o_v
            if IS_CONTIGUOUS_D:
                val = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :],
                    mask=m_rv,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                val = tl.load(
                    mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    mask=m_rv,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            tl.store(
                v_ptr + (o_r[:, None] * HV + ihv) * V + o_v[None, :],
                val.to(v_ptr.dtype.element_ty),
                mask=m_rv,
            )

    @triton.jit(do_not_specialize=["T"])
    def _gdn_gate_cumsum_beta_kernel(
        a_ptr,
        b_ptr,
        a_log_ptr,
        dt_bias_ptr,
        g_out_ptr,
        beta_out_ptr,
        cu_seqlens_ptr,
        chunk_indices_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """Fused ``g = cumsum(-exp(A_log) * softplus(a + dt_bias)) / ln(2)`` + ``beta = sigmoid(b)`` in one pass."""
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // HV
        i_h = i_bh % HV

        if IS_VARLEN:
            i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
            i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            doc_len = eos - bos
        else:
            i_c = i_t
            bos = i_b * T
            doc_len = T

        o_t = i_c * BT + tl.arange(0, BT).to(tl.int64)
        m_t = o_t < doc_len
        base_off = (bos + o_t) * HV + i_h

        b_a = tl.load(a_ptr + base_off, mask=m_t, other=0.0).to(tl.float32)
        b_b = tl.load(b_ptr + base_off, mask=m_t, other=0.0).to(tl.float32)
        b_dt = tl.load(dt_bias_ptr + i_h).to(tl.float32)
        b_alog = tl.load(a_log_ptr + i_h).to(tl.float32)

        x = b_a + b_dt
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        gate = tl.where(m_t, -tl.exp(b_alog) * sp, 0.0)
        g_cs = tl.cumsum(gate, axis=0) * 1.4426950408889634
        beta = tl.sigmoid(b_b)

        tl.store(g_out_ptr + base_off, g_cs, mask=m_t)
        tl.store(beta_out_ptr + base_off, beta, mask=m_t)

    @triton.jit(do_not_specialize=["T"])
    def _gdn_recompute_w_u_vnew_kernel(
        k_ptr,
        v_ptr,
        beta_ptr,
        a_mat_ptr,
        g_ptr,
        h_ptr,
        w_ptr,
        v_new_ptr,
        cu_seqlens_ptr,
        chunk_indices_ptr,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """Chunk-and-half-chunk parallel backward ``w, v_new = A @ (v * beta) - w @ h`` using saved BF16 ``h``
        (eliminates backward ``fwd_h`` recurrence and dead ``u`` HBM write). Grid dim-0 splits each chunk into
        ``BT // BM`` row blocks and computes ``w0`` / ``w1`` sequentially before the ``V`` loop for SM90 0-spill."""
        n_rb = BT // BM
        pid0 = tl.program_id(0).to(tl.int64)
        i_t = pid0 // n_rb
        r_blk = (pid0 % n_rb).to(tl.int32)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // HV
        i_h = i_bh % HV
        i_hk = i_h // (HV // H)

        if IS_VARLEN:
            i_tg = i_t
            i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
            i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            doc_len = eos - bos
        else:
            nt = tl.cdiv(T, BT)
            i_c = i_t
            i_tg = i_b * nt + i_c
            bos = i_b * T
            doc_len = T

        bos_c = bos + i_c * BT
        bos_c_hk = bos_c * H + i_hk
        bos_c_hv = bos_c * HV + i_h
        rem_c = tl.minimum(doc_len - i_c * BT, BT).to(tl.int32)
        o_col = tl.arange(0, BT)
        m_full = o_col < rem_c
        o_r = r_blk * BM + tl.arange(0, BM)
        m_r = o_r < rem_c

        b_beta = tl.load(beta_ptr + bos_c_hv + o_col * HV, mask=m_full, other=0.0).to(tl.float32)
        b_g = tl.load(g_ptr + bos_c_hv + o_col * HV, mask=m_full, other=0.0).to(tl.float32)
        b_bg = b_beta * tl.exp2(b_g)

        # Fold beta*exp2(g) and beta onto the small [BM, BT] A-tile (A @ diag(s) @ X == (A * s[None, :]) @ X)
        # so K and V stay in compact input dtype without large FP32 intermediates (SM90 0-spill).
        a_c = a_mat_ptr + bos_c_hv * BT
        b_A_f = tl.load(
            a_c + o_r[:, None] * (HV * BT) + o_col[None, :],
            mask=m_r[:, None] & m_full[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        b_A_bg = (b_A_f * b_bg[None, :]).to(k_ptr.dtype.element_ty)
        b_A_beta = (b_A_f * b_beta[None, :]).to(v_ptr.dtype.element_ty)

        o_k0 = tl.arange(0, 64)
        m_k0 = o_k0 < K
        k_c = k_ptr + bos_c_hk * K
        w_c = w_ptr + bos_c_hv * K

        b_k0 = tl.load(
            k_c + o_col[:, None] * (H * K) + o_k0[None, :],
            mask=m_full[:, None] & m_k0[None, :],
            other=0.0,
        )
        b_w0_f = tl.dot(b_A_bg, b_k0, allow_tf32=False)
        tl.store(
            w_c + o_r[:, None] * (HV * K) + o_k0[None, :],
            b_w0_f.to(w_ptr.dtype.element_ty),
            mask=m_r[:, None] & m_k0[None, :],
        )
        neg_w0 = (-b_w0_f).to(w_ptr.dtype.element_ty)

        if K > 64:
            o_k1 = 64 + o_k0
            m_k1 = o_k1 < K
            b_k1 = tl.load(
                k_c + o_col[:, None] * (H * K) + o_k1[None, :],
                mask=m_full[:, None] & m_k1[None, :],
                other=0.0,
            )
            b_w1_f = tl.dot(b_A_bg, b_k1, allow_tf32=False)
            tl.store(
                w_c + o_r[:, None] * (HV * K) + o_k1[None, :],
                b_w1_f.to(w_ptr.dtype.element_ty),
                mask=m_r[:, None] & m_k1[None, :],
            )
            neg_w1 = (-b_w1_f).to(w_ptr.dtype.element_ty)

        v_c = v_ptr + bos_c_hv * V
        vn_c = v_new_ptr + bos_c_hv * V
        h_base = h_ptr + (i_tg * HV + i_h) * K * V

        for iv in range(tl.cdiv(V, BV)):
            o_v = iv * BV + tl.arange(0, BV)
            m_v = o_v < V
            b_v = tl.load(
                v_c + o_col[:, None] * (HV * V) + o_v[None, :],
                mask=m_full[:, None] & m_v[None, :],
                other=0.0,
            )
            b_vn = tl.dot(b_A_beta, b_v, allow_tf32=False)
            b_h0 = tl.load(
                h_base + o_k0[:, None] * V + o_v[None, :],
                mask=m_k0[:, None] & m_v[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(w_ptr.dtype.element_ty)
            b_vn = tl.dot(neg_w0, b_h0, b_vn, allow_tf32=False)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                b_h1 = tl.load(
                    h_base + o_k1[:, None] * V + o_v[None, :],
                    mask=m_k1[:, None] & m_v[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(w_ptr.dtype.element_ty)
                b_vn = tl.dot(neg_w1, b_h1, b_vn, allow_tf32=False)
            tl.store(
                vn_c + o_r[:, None] * (HV * V) + o_v[None, :],
                b_vn.to(v_new_ptr.dtype.element_ty),
                mask=m_r[:, None] & m_v[None, :],
            )

    @triton.jit
    def _gdn_fwd_h_partition_kernel(
        k_ptr,
        w_ptr,
        u_ptr,
        g_ptr,
        h_ptr,
        v_new_ptr,
        init_h_ptr,
        final_b_ptr,
        part_meta_ptr,
        part_ids_ptr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INIT: tl.constexpr,
        WRITE_OUTPUTS: tl.constexpr,
        STORE_FINAL_B: tl.constexpr,
        ONLY_PART0_WRITES: tl.constexpr,
    ):
        """Persistent partition-parallel Split-d_v (BV=32) forward ``h`` recurrence. Keeps state transposed as
        ``[BV=32, 64]`` in FP32 registers so EVERY ``tl.dot`` has ``M=32 < 64`` (0 WGMMA, 0 SM90 spills)."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)
        nv = tl.cdiv(V, BV)
        i_v = pid_hv % nv
        i_h = pid_hv // nv
        i_hk = i_h // (HV // H)

        p_global = tl.load(part_ids_ptr + pid_p).to(tl.int64)
        meta_off = p_global * 7
        bos = tl.load(part_meta_ptr + meta_off + 1).to(tl.int64)
        eos = tl.load(part_meta_ptr + meta_off + 2).to(tl.int64)
        c_start = tl.load(part_meta_ptr + meta_off + 3).to(tl.int64)
        c_end = tl.load(part_meta_ptr + meta_off + 4).to(tl.int64)
        boh_doc = tl.load(part_meta_ptr + meta_off + 5).to(tl.int64)
        part_in_doc = tl.load(part_meta_ptr + meta_off + 6).to(tl.int64)
        doc_len = eos - bos
        do_write = WRITE_OUTPUTS and ((not ONLY_PART0_WRITES) or (part_in_doc == 0))

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k0 = tl.arange(0, 64)
        m_k0 = o_k0 < K
        o_k1 = 64 + o_k0
        m_k1 = o_k1 < K
        o_half = tl.arange(0, 32)

        b_ht0 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_ht1 = tl.zeros([BV, 64], dtype=tl.float32)

        if USE_INIT:
            init_base = init_h_ptr + (p_global * HV + i_h) * K * V
            b_ht0 = tl.trans(
                tl.load(init_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0)
            ).to(tl.float32)
            if K > 64:
                b_ht1 = tl.trans(
                    tl.load(init_base + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
                ).to(tl.float32)

        k_base = k_ptr + (bos * H + i_hk) * K
        w_base = w_ptr + (bos * HV + i_h) * K
        u_base = u_ptr + (bos * HV + i_h) * V
        vn_base = v_new_ptr + (bos * HV + i_h) * V
        g_base = g_ptr + bos * HV + i_h

        n_chunks = c_end - c_start
        for step in range(n_chunks):
            c_idx = c_start + step
            if do_write:
                h_c = h_ptr + ((boh_doc + c_idx) * HV + i_h) * K * V
                tl.store(
                    h_c + o_k0[:, None] * V + o_v[None, :],
                    tl.trans(b_ht0).to(h_ptr.dtype.element_ty),
                    mask=m_k0[:, None] & m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        h_c + o_k1[:, None] * V + o_v[None, :],
                        tl.trans(b_ht1).to(h_ptr.dtype.element_ty),
                        mask=m_k1[:, None] & m_v[None, :],
                    )

            last_idx = tl.minimum((c_idx + 1) * BT, doc_len) - 1
            b_g_last = tl.load(g_base + last_idx * HV).to(tl.float32)

            # Serialize lo-half and hi-half live ranges so wh/u/v FP32 tiles never coexist across halves (0 SM90 spills).
            t_lo = c_idx * BT + o_half.to(tl.int64)
            m_lo = t_lo < doc_len
            w_lo0 = tl.load(
                w_base + t_lo[:, None] * (HV * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
            )
            wh_lo = tl.dot(w_lo0, tl.trans(b_ht0).to(w_ptr.dtype.element_ty))
            if K > 64:
                w_lo1 = tl.load(
                    w_base + t_lo[:, None] * (HV * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                )
                wh_lo = tl.dot(w_lo1, tl.trans(b_ht1).to(w_ptr.dtype.element_ty), wh_lo)
            u_lo = tl.load(
                u_base + t_lo[:, None] * (HV * V) + o_v[None, :], mask=m_lo[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            v_lo = u_lo - wh_lo
            if do_write:
                tl.store(
                    vn_base + t_lo[:, None] * (HV * V) + o_v[None, :],
                    v_lo.to(v_new_ptr.dtype.element_ty),
                    mask=m_lo[:, None] & m_v[None, :],
                )
            b_g_lo = tl.load(g_base + t_lo * HV, mask=m_lo, other=0.0).to(tl.float32)
            v_lo_s = (v_lo * tl.where(m_lo, tl.exp2(b_g_last - b_g_lo), 0.0)[:, None]).to(k_ptr.dtype.element_ty)

            t_hi = c_idx * BT + 32 + o_half.to(tl.int64)
            m_hi = t_hi < doc_len
            w_hi0 = tl.load(
                w_base + t_hi[:, None] * (HV * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
            )
            wh_hi = tl.dot(w_hi0, tl.trans(b_ht0).to(w_ptr.dtype.element_ty))
            if K > 64:
                w_hi1 = tl.load(
                    w_base + t_hi[:, None] * (HV * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                )
                wh_hi = tl.dot(w_hi1, tl.trans(b_ht1).to(w_ptr.dtype.element_ty), wh_hi)
            u_hi = tl.load(
                u_base + t_hi[:, None] * (HV * V) + o_v[None, :], mask=m_hi[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            v_hi = u_hi - wh_hi
            if do_write:
                tl.store(
                    vn_base + t_hi[:, None] * (HV * V) + o_v[None, :],
                    v_hi.to(v_new_ptr.dtype.element_ty),
                    mask=m_hi[:, None] & m_v[None, :],
                )
            b_g_hi = tl.load(g_base + t_hi * HV, mask=m_hi, other=0.0).to(tl.float32)
            v_hi_s = (v_hi * tl.where(m_hi, tl.exp2(b_g_last - b_g_hi), 0.0)[:, None]).to(k_ptr.dtype.element_ty)

            decay = tl.exp2(b_g_last)
            b_ht0 *= decay
            k_lo0 = tl.load(
                k_base + t_lo[:, None] * (H * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
            )
            b_ht0 = tl.dot(tl.trans(v_lo_s), k_lo0, b_ht0)
            k_hi0 = tl.load(
                k_base + t_hi[:, None] * (H * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
            )
            b_ht0 = tl.dot(tl.trans(v_hi_s), k_hi0, b_ht0)
            if K > 64:
                b_ht1 *= decay
                k_lo1 = tl.load(
                    k_base + t_lo[:, None] * (H * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                )
                b_ht1 = tl.dot(tl.trans(v_lo_s), k_lo1, b_ht1)
                k_hi1 = tl.load(
                    k_base + t_hi[:, None] * (H * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                )
                b_ht1 = tl.dot(tl.trans(v_hi_s), k_hi1, b_ht1)

        if STORE_FINAL_B:
            fb_base = final_b_ptr + (p_global * HV + i_h) * K * V
            tl.store(
                fb_base + o_k0[:, None] * V + o_v[None, :],
                tl.trans(b_ht0).to(final_b_ptr.dtype.element_ty),
                mask=m_k0[:, None] & m_v[None, :],
            )
            if K > 64:
                tl.store(
                    fb_base + o_k1[:, None] * V + o_v[None, :],
                    tl.trans(b_ht1).to(final_b_ptr.dtype.element_ty),
                    mask=m_k1[:, None] & m_v[None, :],
                )

    @triton.jit
    def _gdn_fwd_m_partition_kernel(
        k_ptr,
        w_ptr,
        g_ptr,
        part_m_ptr,
        skip_m_ptr,
        part_meta_ptr,
        interior_ids_ptr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BK_OUT: tl.constexpr,
    ):
        """Compute affine partition transition ``M_p [K, K]`` for interior partitions in parallel, with Gate-Driven
        Cutoff (``gamma_acc <= -36.0`` -> ``M_p = 0, skip_m = 1``). Uses ``[BK_OUT=32, 64]`` tiles (M=32 < 64)."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_hk = tl.program_id(1).to(tl.int64)
        nk_out = tl.cdiv(K, BK_OUT)
        i_j = pid_hk % nk_out
        i_h = pid_hk // nk_out
        i_hk = i_h // (HV // H)

        p_global = tl.load(interior_ids_ptr + pid_p).to(tl.int64)
        meta_off = p_global * 7
        bos = tl.load(part_meta_ptr + meta_off + 1).to(tl.int64)
        eos = tl.load(part_meta_ptr + meta_off + 2).to(tl.int64)
        c_start = tl.load(part_meta_ptr + meta_off + 3).to(tl.int64)
        c_end = tl.load(part_meta_ptr + meta_off + 4).to(tl.int64)
        doc_len = eos - bos

        o_j = i_j * BK_OUT + tl.arange(0, BK_OUT)
        m_j = o_j < K
        o_k0 = tl.arange(0, 64)
        m_k0 = o_k0 < K
        o_k1 = 64 + o_k0
        m_k1 = o_k1 < K
        o_half = tl.arange(0, 32).to(tl.int64)

        b_mt0 = tl.where((o_j[:, None] == o_k0[None, :]) & m_j[:, None] & m_k0[None, :], 1.0, 0.0).to(tl.float32)
        if K > 64:
            b_mt1 = tl.where((o_j[:, None] == o_k1[None, :]) & m_j[:, None] & m_k1[None, :], 1.0, 0.0).to(tl.float32)

        k_base = k_ptr + (bos * H + i_hk) * K
        w_base = w_ptr + (bos * HV + i_h) * K
        g_base = g_ptr + bos * HV + i_h

        gamma_acc = tl.full((), 0.0, dtype=tl.float32)
        n_chunks = c_end - c_start
        for step in range(n_chunks):
            c_idx = c_start + step
            last_idx = tl.minimum((c_idx + 1) * BT, doc_len) - 1
            b_g_last = tl.load(g_base + last_idx * HV).to(tl.float32)
            gamma_acc += b_g_last
            if gamma_acc > -36.0:
                t_lo = c_idx * BT + o_half
                t_hi = c_idx * BT + 32 + o_half
                m_lo = t_lo < doc_len
                m_hi = t_hi < doc_len

                m0_t = tl.trans(b_mt0).to(w_ptr.dtype.element_ty)
                w_lo0 = tl.load(
                    w_base + t_lo[:, None] * (HV * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
                )
                wm_lo = tl.dot(w_lo0, m0_t)
                w_hi0 = tl.load(
                    w_base + t_hi[:, None] * (HV * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
                )
                wm_hi = tl.dot(w_hi0, m0_t)
                if K > 64:
                    m1_t = tl.trans(b_mt1).to(w_ptr.dtype.element_ty)
                    w_lo1 = tl.load(
                        w_base + t_lo[:, None] * (HV * K) + o_k1[None, :],
                        mask=m_lo[:, None] & m_k1[None, :],
                        other=0.0,
                    )
                    wm_lo = tl.dot(w_lo1, m1_t, wm_lo)
                    w_hi1 = tl.load(
                        w_base + t_hi[:, None] * (HV * K) + o_k1[None, :],
                        mask=m_hi[:, None] & m_k1[None, :],
                        other=0.0,
                    )
                    wm_hi = tl.dot(w_hi1, m1_t, wm_hi)

                b_g_lo = tl.load(g_base + t_lo * HV, mask=m_lo, other=0.0).to(tl.float32)
                b_g_hi = tl.load(g_base + t_hi * HV, mask=m_hi, other=0.0).to(tl.float32)
                neg_lo_s = (-wm_lo * tl.where(m_lo, tl.exp2(b_g_last - b_g_lo), 0.0)[:, None]).to(
                    k_ptr.dtype.element_ty
                )
                neg_hi_s = (-wm_hi * tl.where(m_hi, tl.exp2(b_g_last - b_g_hi), 0.0)[:, None]).to(
                    k_ptr.dtype.element_ty
                )

                decay = tl.exp2(b_g_last)
                b_mt0 *= decay
                k_lo0 = tl.load(
                    k_base + t_lo[:, None] * (H * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
                )
                k_hi0 = tl.load(
                    k_base + t_hi[:, None] * (H * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
                )
                b_mt0 = tl.dot(tl.trans(neg_lo_s), k_lo0, b_mt0)
                b_mt0 = tl.dot(tl.trans(neg_hi_s), k_hi0, b_mt0)
                if K > 64:
                    b_mt1 *= decay
                    k_lo1 = tl.load(
                        k_base + t_lo[:, None] * (H * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                    )
                    k_hi1 = tl.load(
                        k_base + t_hi[:, None] * (H * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                    )
                    b_mt1 = tl.dot(tl.trans(neg_lo_s), k_lo1, b_mt1)
                    b_mt1 = tl.dot(tl.trans(neg_hi_s), k_hi1, b_mt1)

        is_cut = gamma_acc <= -36.0
        keep_scale = tl.where(is_cut, 0.0, 1.0).to(tl.float32)
        b_mt0 = b_mt0 * keep_scale
        if K > 64:
            b_mt1 = b_mt1 * keep_scale
        if i_j == 0:
            tl.store(skip_m_ptr + p_global * HV + i_h, is_cut.to(tl.uint8))

        pm_base = part_m_ptr + (p_global * HV + i_h) * K * K
        tl.store(
            pm_base + o_k0[:, None] * K + o_j[None, :],
            tl.trans(b_mt0).to(part_m_ptr.dtype.element_ty),
            mask=m_k0[:, None] & m_j[None, :],
        )
        if K > 64:
            tl.store(
                pm_base + o_k1[:, None] * K + o_j[None, :],
                tl.trans(b_mt1).to(part_m_ptr.dtype.element_ty),
                mask=m_k1[:, None] & m_j[None, :],
            )

    @triton.jit
    def _gdn_affine_scan_kernel(
        part_m_ptr,
        part_b_ptr,
        skip_m_ptr,
        out_init_ptr,
        doc_part_span_ptr,
        multi_doc_ids_ptr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        REVERSE: tl.constexpr,
    ):
        """Micro inter-partition summary scan (<= 7 partitions/doc): forward ``H_{p+1} = M_p H_p + B_p`` or reverse
        ``dH_{p-1} = M_p^T dH_p + D_p``. Keeps ``[BV=32, 64]`` state tiles (M=32 < 64, 0 WGMMA, 0 spills)."""
        pid_d = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)
        nv = tl.cdiv(V, BV)
        i_v = pid_hv % nv
        i_h = pid_hv // nv

        doc_id = tl.load(multi_doc_ids_ptr + pid_d).to(tl.int64)
        p0 = tl.load(doc_part_span_ptr + doc_id * 2).to(tl.int64)
        n_parts = tl.load(doc_part_span_ptr + doc_id * 2 + 1).to(tl.int64)

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k0 = tl.arange(0, 64)
        m_k0 = o_k0 < K
        o_k1 = 64 + o_k0
        m_k1 = o_k1 < K

        if not REVERSE:
            b0_base = part_b_ptr + (p0 * HV + i_h) * K * V
            cur_t0 = tl.trans(
                tl.load(b0_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0)
            ).to(tl.float32)
            if K > 64:
                cur_t1 = tl.trans(
                    tl.load(b0_base + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
                ).to(tl.float32)

            out1 = out_init_ptr + ((p0 + 1) * HV + i_h) * K * V
            tl.store(
                out1 + o_k0[:, None] * V + o_v[None, :],
                tl.trans(cur_t0).to(out_init_ptr.dtype.element_ty),
                mask=m_k0[:, None] & m_v[None, :],
            )
            if K > 64:
                tl.store(
                    out1 + o_k1[:, None] * V + o_v[None, :],
                    tl.trans(cur_t1).to(out_init_ptr.dtype.element_ty),
                    mask=m_k1[:, None] & m_v[None, :],
                )

            for off in range(1, n_parts - 1):
                p_cur = p0 + off
                bp_base = part_b_ptr + (p_cur * HV + i_h) * K * V
                is_skip = tl.load(skip_m_ptr + p_cur * HV + i_h) != 0
                if is_skip:
                    cur_t0 = tl.trans(
                        tl.load(
                            bp_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0
                        )
                    ).to(tl.float32)
                    if K > 64:
                        cur_t1 = tl.trans(
                            tl.load(
                                bp_base + o_k1[:, None] * V + o_v[None, :],
                                mask=m_k1[:, None] & m_v[None, :],
                                other=0.0,
                            )
                        ).to(tl.float32)
                else:
                    # Sequential 64x64 M-block load -> dot -> free (BV=16 -> <=56 data regs/thread, 0 SM90 spills).
                    mp_base = part_m_ptr + (p_cur * HV + i_h) * K * K
                    c0_dt = cur_t0.to(part_m_ptr.dtype.element_ty)
                    nxt0 = tl.trans(
                        tl.load(
                            bp_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0
                        )
                    ).to(tl.float32)
                    m00_t = tl.trans(
                        tl.load(
                            mp_base + o_k0[:, None] * K + o_k0[None, :], mask=m_k0[:, None] & m_k0[None, :], other=0.0
                        )
                    )
                    nxt0 = tl.dot(c0_dt, m00_t, nxt0)
                    if K > 64:
                        c1_dt = cur_t1.to(part_m_ptr.dtype.element_ty)
                        m01_t = tl.trans(
                            tl.load(
                                mp_base + o_k0[:, None] * K + o_k1[None, :],
                                mask=m_k0[:, None] & m_k1[None, :],
                                other=0.0,
                            )
                        )
                        nxt0 = tl.dot(c1_dt, m01_t, nxt0)
                        nxt1 = tl.trans(
                            tl.load(
                                bp_base + o_k1[:, None] * V + o_v[None, :],
                                mask=m_k1[:, None] & m_v[None, :],
                                other=0.0,
                            )
                        ).to(tl.float32)
                        m10_t = tl.trans(
                            tl.load(
                                mp_base + o_k1[:, None] * K + o_k0[None, :],
                                mask=m_k1[:, None] & m_k0[None, :],
                                other=0.0,
                            )
                        )
                        nxt1 = tl.dot(c0_dt, m10_t, nxt1)
                        m11_t = tl.trans(
                            tl.load(
                                mp_base + o_k1[:, None] * K + o_k1[None, :],
                                mask=m_k1[:, None] & m_k1[None, :],
                                other=0.0,
                            )
                        )
                        nxt1 = tl.dot(c1_dt, m11_t, nxt1)
                        cur_t1 = nxt1
                    cur_t0 = nxt0

                out_n = out_init_ptr + ((p_cur + 1) * HV + i_h) * K * V
                tl.store(
                    out_n + o_k0[:, None] * V + o_v[None, :],
                    tl.trans(cur_t0).to(out_init_ptr.dtype.element_ty),
                    mask=m_k0[:, None] & m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        out_n + o_k1[:, None] * V + o_v[None, :],
                        tl.trans(cur_t1).to(out_init_ptr.dtype.element_ty),
                        mask=m_k1[:, None] & m_v[None, :],
                    )
        else:
            p_last = p0 + n_parts - 1
            bl_base = part_b_ptr + (p_last * HV + i_h) * K * V
            cur_t0 = tl.trans(
                tl.load(bl_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0)
            ).to(tl.float32)
            if K > 64:
                cur_t1 = tl.trans(
                    tl.load(bl_base + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
                ).to(tl.float32)

            out_prev = out_init_ptr + ((p_last - 1) * HV + i_h) * K * V
            tl.store(
                out_prev + o_k0[:, None] * V + o_v[None, :],
                tl.trans(cur_t0).to(out_init_ptr.dtype.element_ty),
                mask=m_k0[:, None] & m_v[None, :],
            )
            if K > 64:
                tl.store(
                    out_prev + o_k1[:, None] * V + o_v[None, :],
                    tl.trans(cur_t1).to(out_init_ptr.dtype.element_ty),
                    mask=m_k1[:, None] & m_v[None, :],
                )

            for step in range(n_parts - 2):
                p_cur = p_last - 1 - step
                bp_base = part_b_ptr + (p_cur * HV + i_h) * K * V
                is_skip = tl.load(skip_m_ptr + p_cur * HV + i_h) != 0
                if is_skip:
                    cur_t0 = tl.trans(
                        tl.load(
                            bp_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0
                        )
                    ).to(tl.float32)
                    if K > 64:
                        cur_t1 = tl.trans(
                            tl.load(
                                bp_base + o_k1[:, None] * V + o_v[None, :],
                                mask=m_k1[:, None] & m_v[None, :],
                                other=0.0,
                            )
                        ).to(tl.float32)
                else:
                    # Sequential 64x64 M-block load -> dot -> free (BV=16 -> <=56 data regs/thread, 0 SM90 spills).
                    mp_base = part_m_ptr + (p_cur * HV + i_h) * K * K
                    c0_dt = cur_t0.to(part_m_ptr.dtype.element_ty)
                    nxt0 = tl.trans(
                        tl.load(
                            bp_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0
                        )
                    ).to(tl.float32)
                    m00 = tl.load(
                        mp_base + o_k0[:, None] * K + o_k0[None, :], mask=m_k0[:, None] & m_k0[None, :], other=0.0
                    )
                    nxt0 = tl.dot(c0_dt, m00, nxt0)
                    if K > 64:
                        c1_dt = cur_t1.to(part_m_ptr.dtype.element_ty)
                        m10 = tl.load(
                            mp_base + o_k1[:, None] * K + o_k0[None, :], mask=m_k1[:, None] & m_k0[None, :], other=0.0
                        )
                        nxt0 = tl.dot(c1_dt, m10, nxt0)
                        nxt1 = tl.trans(
                            tl.load(
                                bp_base + o_k1[:, None] * V + o_v[None, :],
                                mask=m_k1[:, None] & m_v[None, :],
                                other=0.0,
                            )
                        ).to(tl.float32)
                        m01 = tl.load(
                            mp_base + o_k0[:, None] * K + o_k1[None, :], mask=m_k0[:, None] & m_k1[None, :], other=0.0
                        )
                        nxt1 = tl.dot(c0_dt, m01, nxt1)
                        m11 = tl.load(
                            mp_base + o_k1[:, None] * K + o_k1[None, :], mask=m_k1[:, None] & m_k1[None, :], other=0.0
                        )
                        nxt1 = tl.dot(c1_dt, m11, nxt1)
                        cur_t1 = nxt1
                    cur_t0 = nxt0

                out_n = out_init_ptr + ((p_cur - 1) * HV + i_h) * K * V
                tl.store(
                    out_n + o_k0[:, None] * V + o_v[None, :],
                    tl.trans(cur_t0).to(out_init_ptr.dtype.element_ty),
                    mask=m_k0[:, None] & m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        out_n + o_k1[:, None] * V + o_v[None, :],
                        tl.trans(cur_t1).to(out_init_ptr.dtype.element_ty),
                        mask=m_k1[:, None] & m_v[None, :],
                    )

    @triton.jit(do_not_specialize=["scale"])
    def _gdn_bwd_dhu_partition_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        g_ptr,
        do_ptr,
        dv_local_ptr,
        dh_ptr,
        dv_out_ptr,
        init_dh_ptr,
        final_d_ptr,
        part_meta_ptr,
        doc_part_span_ptr,
        part_ids_ptr,
        scale,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INIT: tl.constexpr,
        WRITE_OUTPUTS: tl.constexpr,
        STORE_FINAL_D: tl.constexpr,
        ONLY_LAST_PART_WRITES: tl.constexpr,
    ):
        """Persistent partition-parallel Split-d_v (BV=16) reverse ``dhu`` recurrence. Keeps ``[BV=16, 64]`` state
        tiles in FP32 registers and serializes half-chunk live ranges so EVERY ``tl.dot`` has ``M <= 32 < 64``
        (0 WGMMA, 0 SM90 register spills)."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)
        nv = tl.cdiv(V, BV)
        i_v = pid_hv % nv
        i_h = pid_hv // nv
        i_hk = i_h // (HV // H)

        p_global = tl.load(part_ids_ptr + pid_p).to(tl.int64)
        meta_off = p_global * 7
        doc_id = tl.load(part_meta_ptr + meta_off + 0).to(tl.int64)
        bos = tl.load(part_meta_ptr + meta_off + 1).to(tl.int64)
        eos = tl.load(part_meta_ptr + meta_off + 2).to(tl.int64)
        c_start = tl.load(part_meta_ptr + meta_off + 3).to(tl.int64)
        c_end = tl.load(part_meta_ptr + meta_off + 4).to(tl.int64)
        boh_doc = tl.load(part_meta_ptr + meta_off + 5).to(tl.int64)
        part_in_doc = tl.load(part_meta_ptr + meta_off + 6).to(tl.int64)
        n_doc_parts = tl.load(doc_part_span_ptr + doc_id * 2 + 1).to(tl.int64)
        doc_len = eos - bos
        do_write = WRITE_OUTPUTS and ((not ONLY_LAST_PART_WRITES) or (part_in_doc == n_doc_parts - 1))

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k0 = tl.arange(0, 64)
        m_k0 = o_k0 < K
        o_lo = tl.arange(0, 32)

        b_dht0 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_dht1 = tl.zeros([BV, 64], dtype=tl.float32)

        if USE_INIT:
            init_base = init_dh_ptr + (p_global * HV + i_h) * K * V
            b_dht0 = tl.trans(
                tl.load(init_base + o_k0[:, None] * V + o_v[None, :], mask=m_k0[:, None] & m_v[None, :], other=0.0)
            ).to(tl.float32)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                b_dht1 = tl.trans(
                    tl.load(init_base + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
                ).to(tl.float32)

        n_chunks = c_end - c_start
        for step in range(n_chunks):
            c_idx = c_end - 1 - step
            if do_write:
                dh_c = dh_ptr + ((boh_doc + c_idx) * HV + i_h) * K * V
                tl.store(
                    dh_c + o_k0[:, None] * V + o_v[None, :],
                    tl.trans(b_dht0.to(dh_ptr.dtype.element_ty)),
                    mask=m_k0[:, None] & m_v[None, :],
                )
                if K > 64:
                    o_k1 = 64 + o_k0
                    m_k1 = o_k1 < K
                    tl.store(
                        dh_c + o_k1[:, None] * V + o_v[None, :],
                        tl.trans(b_dht1.to(dh_ptr.dtype.element_ty)),
                        mask=m_k1[:, None] & m_v[None, :],
                    )

            # Chunk-local int32 addressing eliminates 7 hoisted 64-bit base pointers and int64 2D address vectors,
            # shaving >40 registers so ptxas -v compiles with 0 B local spills on SM90.
            bos_c = bos + c_idx * BT
            bos_c_hk = bos_c * H + i_hk
            bos_c_hv = bos_c * HV + i_h
            rem_c = tl.minimum(doc_len - c_idx * BT, BT).to(tl.int32)
            g_c = g_ptr + bos_c_hv
            b_g_last = tl.load(g_c + (rem_c - 1) * HV).to(tl.float32)

            # Stage 1a: lo-half dv.
            m_lo = o_lo < rem_c
            k_c = k_ptr + bos_c_hk * K
            k_lo0 = tl.load(
                k_c + o_lo[:, None] * (H * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
            )
            dv_lo = tl.dot(k_lo0, tl.trans(b_dht0.to(k_ptr.dtype.element_ty)))
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                k_lo1 = tl.load(
                    k_c + o_lo[:, None] * (H * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                )
                dv_lo = tl.dot(k_lo1, tl.trans(b_dht1.to(k_ptr.dtype.element_ty)), dv_lo)
            dvl_c = dv_local_ptr + bos_c_hv * V
            dvl_lo = tl.load(
                dvl_c + o_lo[:, None] * (HV * V) + o_v[None, :], mask=m_lo[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            b_g_lo = tl.load(g_c + o_lo * HV, mask=m_lo, other=0.0).to(tl.float32)
            dv_lo = dv_lo * tl.where(m_lo, tl.exp2(b_g_last - b_g_lo), 0.0)[:, None] + dvl_lo
            if do_write:
                dvo_c = dv_out_ptr + bos_c_hv * V
                tl.store(
                    dvo_c + o_lo[:, None] * (HV * V) + o_v[None, :],
                    dv_lo.to(dv_out_ptr.dtype.element_ty),
                    mask=m_lo[:, None] & m_v[None, :],
                )
            neg_dv_lo_t = tl.trans((-dv_lo).to(w_ptr.dtype.element_ty))

            # Stage 1b: hi-half dv.
            o_hi = 32 + o_lo
            m_hi = o_hi < rem_c
            k_hi0 = tl.load(
                k_c + o_hi[:, None] * (H * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
            )
            dv_hi = tl.dot(k_hi0, tl.trans(b_dht0.to(k_ptr.dtype.element_ty)))
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                k_hi1 = tl.load(
                    k_c + o_hi[:, None] * (H * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                )
                dv_hi = tl.dot(k_hi1, tl.trans(b_dht1.to(k_ptr.dtype.element_ty)), dv_hi)
            dvl_hi = tl.load(
                dvl_c + o_hi[:, None] * (HV * V) + o_v[None, :], mask=m_hi[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            b_g_hi = tl.load(g_c + o_hi * HV, mask=m_hi, other=0.0).to(tl.float32)
            dv_hi = dv_hi * tl.where(m_hi, tl.exp2(b_g_last - b_g_hi), 0.0)[:, None] + dvl_hi
            if do_write:
                dvo_c = dv_out_ptr + bos_c_hv * V
                tl.store(
                    dvo_c + o_hi[:, None] * (HV * V) + o_v[None, :],
                    dv_hi.to(dv_out_ptr.dtype.element_ty),
                    mask=m_hi[:, None] & m_v[None, :],
                )
            neg_dv_hi_t = tl.trans((-dv_hi).to(w_ptr.dtype.element_ty))

            # Stage 2a: decay state and consume BOTH neg_dv_hi_t and neg_dv_lo_t BEFORE loading do/q so neither
            # neg_dv tile overlaps with do_hi/q_hi or do_lo/q_lo live ranges.
            decay = tl.exp2(b_g_last)
            b_dht0 *= decay
            if K > 64:
                b_dht1 *= decay
            w_c = w_ptr + bos_c_hv * K
            w_hi0 = tl.load(
                w_c + o_hi[:, None] * (HV * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
            )
            b_dht0 = tl.dot(neg_dv_hi_t, w_hi0, b_dht0)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                w_hi1 = tl.load(
                    w_c + o_hi[:, None] * (HV * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                )
                b_dht1 = tl.dot(neg_dv_hi_t, w_hi1, b_dht1)

            w_lo0 = tl.load(
                w_c + o_lo[:, None] * (HV * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
            )
            b_dht0 = tl.dot(neg_dv_lo_t, w_lo0, b_dht0)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                w_lo1 = tl.load(
                    w_c + o_lo[:, None] * (HV * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                )
                b_dht1 = tl.dot(neg_dv_lo_t, w_lo1, b_dht1)

            # Stage 2b: scaled [32, BV] do_hi @ native-dtype q_hi, then do_lo @ q_lo.
            do_c = do_ptr + bos_c_hv * V
            q_c = q_ptr + bos_c_hk * K
            b_g_hi_s = tl.load(g_c + o_hi * HV, mask=m_hi, other=0.0).to(tl.float32)
            g_hi_s = tl.where(m_hi, tl.exp2(b_g_hi_s), 0.0) * scale
            do_hi = tl.load(
                do_c + o_hi[:, None] * (HV * V) + o_v[None, :], mask=m_hi[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            do_hi_s_t = tl.trans((do_hi * g_hi_s[:, None]).to(q_ptr.dtype.element_ty))
            q_hi0 = tl.load(
                q_c + o_hi[:, None] * (H * K) + o_k0[None, :], mask=m_hi[:, None] & m_k0[None, :], other=0.0
            )
            b_dht0 = tl.dot(do_hi_s_t, q_hi0, b_dht0)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                q_hi1 = tl.load(
                    q_c + o_hi[:, None] * (H * K) + o_k1[None, :], mask=m_hi[:, None] & m_k1[None, :], other=0.0
                )
                b_dht1 = tl.dot(do_hi_s_t, q_hi1, b_dht1)

            b_g_lo_s = tl.load(g_c + o_lo * HV, mask=m_lo, other=0.0).to(tl.float32)
            g_lo_s = tl.where(m_lo, tl.exp2(b_g_lo_s), 0.0) * scale
            do_lo = tl.load(
                do_c + o_lo[:, None] * (HV * V) + o_v[None, :], mask=m_lo[:, None] & m_v[None, :], other=0.0
            ).to(tl.float32)
            do_lo_s_t = tl.trans((do_lo * g_lo_s[:, None]).to(q_ptr.dtype.element_ty))
            q_lo0 = tl.load(
                q_c + o_lo[:, None] * (H * K) + o_k0[None, :], mask=m_lo[:, None] & m_k0[None, :], other=0.0
            )
            b_dht0 = tl.dot(do_lo_s_t, q_lo0, b_dht0)
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                q_lo1 = tl.load(
                    q_c + o_lo[:, None] * (H * K) + o_k1[None, :], mask=m_lo[:, None] & m_k1[None, :], other=0.0
                )
                b_dht1 = tl.dot(do_lo_s_t, q_lo1, b_dht1)

        if STORE_FINAL_D:
            fd_base = final_d_ptr + (p_global * HV + i_h) * K * V
            tl.store(
                fd_base + o_k0[:, None] * V + o_v[None, :],
                tl.trans(b_dht0.to(final_d_ptr.dtype.element_ty)),
                mask=m_k0[:, None] & m_v[None, :],
            )
            if K > 64:
                o_k1 = 64 + o_k0
                m_k1 = o_k1 < K
                tl.store(
                    fd_base + o_k1[:, None] * V + o_v[None, :],
                    tl.trans(b_dht1.to(final_d_ptr.dtype.element_ty)),
                    mask=m_k1[:, None] & m_v[None, :],
                )

    @triton.jit(do_not_specialize=["n_rows", "seq_len", "stride_m_b", "stride_m_t", "stride_m_d"])
    def _gdn_bwd_l2norm_merge_qkv_kernel(
        q_norm_ptr,
        q_rstd_ptr,
        dq_ptr,
        k_norm_ptr,
        k_rstd_ptr,
        dk_ptr,
        dk2_hv_ptr,
        dv_ptr,
        d_mixed_ptr,
        n_rows,
        seq_len,
        stride_m_b,
        stride_m_t,
        stride_m_d,
        H: tl.constexpr,
        HV: tl.constexpr,
        GROUP: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_R: tl.constexpr,
        IS_CONTIGUOUS_D: tl.constexpr = False,
    ):
        """Fused ``dk2.sum(group) + dk`` + ``l2norm_bwd(q)`` + ``l2norm_bwd(k)`` + 3D QKV merge matching input layout."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        o_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        m_r = o_r < n_rows
        i_b = o_r // seq_len
        i_t = o_r % seq_len
        row_off = i_b * stride_m_b + i_t * stride_m_t
        key_dim = H * K

        if pid_h < H:
            o_k = tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            y = tl.load(
                q_norm_ptr + (o_r[:, None] * H + pid_h) * K + o_k[None, :],
                mask=m_rk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            rstd = tl.load(q_rstd_ptr + o_r * H + pid_h, mask=m_r, other=0.0).to(tl.float32)
            dy = tl.load(
                dq_ptr + (o_r[:, None] * H + pid_h) * K + o_k[None, :],
                mask=m_rk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            dot = tl.sum(dy * y, axis=1)
            dx = (dy - dot[:, None] * y) * rstd[:, None]
            col_off = pid_h * K + o_k
            if IS_CONTIGUOUS_D:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :],
                    dx.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rk,
                )
            else:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    dx.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rk,
                )
        elif pid_h < 2 * H:
            ih = pid_h - H
            o_k = tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            y = tl.load(
                k_norm_ptr + (o_r[:, None] * H + ih) * K + o_k[None, :],
                mask=m_rk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            rstd = tl.load(k_rstd_ptr + o_r * H + ih, mask=m_r, other=0.0).to(tl.float32)
            dy = tl.load(
                dk_ptr + (o_r[:, None] * H + ih) * K + o_k[None, :],
                mask=m_rk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            for g_i in range(GROUP):
                ihv = ih * GROUP + g_i
                dy += tl.load(
                    dk2_hv_ptr + (o_r[:, None] * HV + ihv) * K + o_k[None, :],
                    mask=m_rk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            dot = tl.sum(dy * y, axis=1)
            dx = (dy - dot[:, None] * y) * rstd[:, None]
            col_off = key_dim + ih * K + o_k
            if IS_CONTIGUOUS_D:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :],
                    dx.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rk,
                )
            else:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    dx.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rk,
                )
        else:
            ihv = pid_h - 2 * H
            o_v = tl.arange(0, BV)
            m_v = o_v < V
            m_rv = m_r[:, None] & m_v[None, :]
            val = tl.load(
                dv_ptr + (o_r[:, None] * HV + ihv) * V + o_v[None, :],
                mask=m_rv,
                other=0.0,
                eviction_policy="evict_first",
            )
            col_off = 2 * key_dim + ihv * V + o_v
            if IS_CONTIGUOUS_D:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :],
                    val.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rv,
                )
            else:
                tl.store(
                    d_mixed_ptr + row_off[:, None] + col_off[None, :] * stride_m_d,
                    val.to(d_mixed_ptr.dtype.element_ty),
                    mask=m_rv,
                )

    @triton.jit(do_not_specialize=["T"])
    def _gdn_bwd_gate_cumsum_beta_kernel(
        a_ptr,
        b_ptr,
        a_log_ptr,
        dt_bias_ptr,
        dg1_ptr,
        dg2_ptr,
        db_in_ptr,
        da_out_ptr,
        db_out_ptr,
        d_alog_part_ptr,
        d_dt_part_ptr,
        cu_seqlens_ptr,
        chunk_indices_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """Fused ``rev_cumsum(dg1 + dg2)`` + ``gdn_gate_bwd`` + ``beta_sigmoid_bwd`` in one single pass."""
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // HV
        i_h = i_bh % HV

        if IS_VARLEN:
            i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
            i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            doc_len = eos - bos
            part_row = i_t
        else:
            nt = tl.cdiv(T, BT)
            i_c = i_t
            bos = i_b * T
            doc_len = T
            part_row = i_b * nt + i_t

        o_t = i_c * BT + tl.arange(0, BT).to(tl.int64)
        m_t = o_t < doc_len
        base_off = (bos + o_t) * HV + i_h

        dg_sum = tl.load(dg1_ptr + base_off, mask=m_t, other=0.0).to(tl.float32) + tl.load(
            dg2_ptr + base_off, mask=m_t, other=0.0
        ).to(tl.float32)
        dg_sum = tl.where(m_t, dg_sum, 0.0)
        # Reverse chunk-local cumulative sum: rev_cs[i] = sum_{j >= i} dg_sum[j]
        total_dg = tl.sum(dg_sum, axis=0)
        dyg = total_dg - tl.cumsum(dg_sum, axis=0) + dg_sum

        b_a = tl.load(a_ptr + base_off, mask=m_t, other=0.0).to(tl.float32)
        b_b = tl.load(b_ptr + base_off, mask=m_t, other=0.0).to(tl.float32)
        b_db = tl.load(db_in_ptr + base_off, mask=m_t, other=0.0).to(tl.float32)
        b_dt = tl.load(dt_bias_ptr + i_h).to(tl.float32)
        b_alog = tl.load(a_log_ptr + i_h).to(tl.float32)

        x = b_a + b_dt
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        neg_exp_a = -tl.exp(b_alog)
        yg = neg_exp_a * sp
        da = tl.where(m_t, neg_exp_a * dyg * tl.sigmoid(x), 0.0)
        d_alog_c = tl.sum(tl.where(m_t, dyg * yg, 0.0), axis=0)
        d_dt_c = tl.sum(da, axis=0)

        sig_b = tl.sigmoid(b_b)
        db_raw = b_db * sig_b * (1.0 - sig_b)

        tl.store(da_out_ptr + base_off, da.to(da_out_ptr.dtype.element_ty), mask=m_t)
        tl.store(db_out_ptr + base_off, db_raw.to(db_out_ptr.dtype.element_ty), mask=m_t)
        tl.store(d_alog_part_ptr + part_row * HV + i_h, d_alog_c)
        tl.store(d_dt_part_ptr + part_row * HV + i_h, d_dt_c)


# ---------------------------------------------------------------------------
# Triton Host Wrappers
# ---------------------------------------------------------------------------


def _run_persistent_fwd_h_triton(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    plan: PartitionPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    _, _, num_k, k_dim = k.shape
    num_v, v_dim = u.shape[2], u.shape[3]
    device = k.device
    nv = triton.cdiv(v_dim, _GDN_BV)
    n_parts = plan.part_meta.shape[0]

    h = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=device, dtype=k.dtype)
    v_new = torch.empty_like(u)
    dummy = h

    if not plan.has_multi_part:
        n_p1 = plan.fwd_pass1_ids.shape[0]
        if n_p1 > 0:
            _gdn_fwd_h_partition_kernel[(n_p1, num_v * nv)](
                k,
                w,
                u,
                g,
                h,
                v_new,
                dummy,
                dummy,
                plan.part_meta,
                plan.fwd_pass1_ids,
                H=num_k,
                HV=num_v,
                K=k_dim,
                V=v_dim,
                BT=_GDN_BT,
                BV=_GDN_BV,
                USE_INIT=False,
                WRITE_OUTPUTS=True,
                STORE_FINAL_B=False,
                ONLY_PART0_WRITES=False,
                num_warps=4,
                num_stages=1,
            )
        return h, v_new, None, None

    part_b = torch.empty((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
    part_m = torch.empty((n_parts, num_v, k_dim, k_dim), device=device, dtype=k.dtype)
    skip_m = torch.zeros((n_parts, num_v), device=device, dtype=torch.uint8)
    h_init = torch.empty((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)

    n_p1 = plan.fwd_pass1_ids.shape[0]
    if n_p1 > 0:
        _gdn_fwd_h_partition_kernel[(n_p1, num_v * nv)](
            k,
            w,
            u,
            g,
            h,
            v_new,
            dummy,
            part_b,
            plan.part_meta,
            plan.fwd_pass1_ids,
            H=num_k,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BT=_GDN_BT,
            BV=_GDN_BV,
            USE_INIT=False,
            WRITE_OUTPUTS=True,
            STORE_FINAL_B=True,
            ONLY_PART0_WRITES=True,
            num_warps=4,
            num_stages=1,
        )

    n_int = plan.interior_ids.shape[0]
    if n_int > 0:
        nk_out = triton.cdiv(k_dim, _GDN_BK_M)
        _gdn_fwd_m_partition_kernel[(n_int, num_v * nk_out)](
            k,
            w,
            g,
            part_m,
            skip_m,
            plan.part_meta,
            plan.interior_ids,
            H=num_k,
            HV=num_v,
            K=k_dim,
            BT=_GDN_BT,
            BK_OUT=_GDN_BK_M,
            num_warps=4,
            num_stages=1,
        )

    n_md = plan.multi_doc_ids.shape[0]
    if n_md > 0:
        nv_scan = triton.cdiv(v_dim, _GDN_SCAN_BV)
        _gdn_affine_scan_kernel[(n_md, num_v * nv_scan)](
            part_m,
            part_b,
            skip_m,
            h_init,
            plan.doc_part_span,
            plan.multi_doc_ids,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BV=_GDN_SCAN_BV,
            REVERSE=False,
            num_warps=4,
            num_stages=1,
        )

    n_p3 = plan.fwd_pass3_ids.shape[0]
    if n_p3 > 0:
        _gdn_fwd_h_partition_kernel[(n_p3, num_v * nv)](
            k,
            w,
            u,
            g,
            h,
            v_new,
            h_init,
            dummy,
            plan.part_meta,
            plan.fwd_pass3_ids,
            H=num_k,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BT=_GDN_BT,
            BV=_GDN_BV,
            USE_INIT=True,
            WRITE_OUTPUTS=True,
            STORE_FINAL_B=False,
            ONLY_PART0_WRITES=False,
            num_warps=4,
            num_stages=1,
        )

    return h, v_new, part_m, skip_m


def _run_persistent_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    plan: PartitionPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not plan.has_multi_part and k.is_cuda and cutedsl_gdn_enabled():
        _, _, num_k, k_dim = k.shape
        num_v, v_dim = u.shape[2], u.shape[3]
        caps = probe_cutedsl_gdn_capabilities(
            k.device,
            k.dtype,
            num_k=num_k,
            num_v=num_v,
            k_dim=k_dim,
            v_dim=v_dim,
        )
        if caps.available and caps.fwd_launcher is not None:
            h = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=k.device, dtype=k.dtype)
            v_new = torch.empty_like(u)
            if plan.fwd_pass1_ids.shape[0] > 0:
                caps.fwd_launcher(
                    k.contiguous(),
                    w.contiguous(),
                    u.contiguous(),
                    g.contiguous(),
                    h,
                    v_new,
                    plan.part_meta,
                    plan.fwd_pass1_ids,
                )
            return h, v_new, None, None
    return _run_persistent_fwd_h_triton(k, w, u, g, plan)


def _run_persistent_bwd_dhu_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dv_local: torch.Tensor,
    scale: float,
    plan: PartitionPlan,
    part_m: torch.Tensor | None,
    skip_m: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, num_k, k_dim = k.shape
    num_v, v_dim = do.shape[2], do.shape[3]
    device = k.device
    nv_bwd = triton.cdiv(v_dim, _GDN_BWD_BV)
    n_parts = plan.part_meta.shape[0]

    dh = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=device, dtype=k.dtype)
    dv_out = torch.empty_like(do)
    dummy = dh

    if not plan.has_multi_part:
        n_p1 = plan.bwd_pass1_ids.shape[0]
        if n_p1 > 0:
            _gdn_bwd_dhu_partition_kernel[(n_p1, num_v * nv_bwd)](
                q,
                k,
                w,
                g,
                do,
                dv_local,
                dh,
                dv_out,
                dummy,
                dummy,
                plan.part_meta,
                plan.doc_part_span,
                plan.bwd_pass1_ids,
                scale,
                H=num_k,
                HV=num_v,
                K=k_dim,
                V=v_dim,
                BT=_GDN_BT,
                BV=_GDN_BWD_BV,
                USE_INIT=False,
                WRITE_OUTPUTS=True,
                STORE_FINAL_D=False,
                ONLY_LAST_PART_WRITES=False,
                num_warps=4,
                num_stages=1,
            )
        return dh, dv_out

    assert part_m is not None and skip_m is not None
    part_d = torch.empty((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)
    dh_end = torch.empty((n_parts, num_v, k_dim, v_dim), device=device, dtype=torch.float32)

    n_p1 = plan.bwd_pass1_ids.shape[0]
    if n_p1 > 0:
        _gdn_bwd_dhu_partition_kernel[(n_p1, num_v * nv_bwd)](
            q,
            k,
            w,
            g,
            do,
            dv_local,
            dh,
            dv_out,
            dummy,
            part_d,
            plan.part_meta,
            plan.doc_part_span,
            plan.bwd_pass1_ids,
            scale,
            H=num_k,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BT=_GDN_BT,
            BV=_GDN_BWD_BV,
            USE_INIT=False,
            WRITE_OUTPUTS=True,
            STORE_FINAL_D=True,
            ONLY_LAST_PART_WRITES=True,
            num_warps=4,
            num_stages=1,
        )

    n_md = plan.multi_doc_ids.shape[0]
    if n_md > 0:
        nv_scan = triton.cdiv(v_dim, _GDN_SCAN_BV)
        _gdn_affine_scan_kernel[(n_md, num_v * nv_scan)](
            part_m,
            part_d,
            skip_m,
            dh_end,
            plan.doc_part_span,
            plan.multi_doc_ids,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BV=_GDN_SCAN_BV,
            REVERSE=True,
            num_warps=4,
            num_stages=1,
        )

    n_p3 = plan.bwd_pass3_ids.shape[0]
    if n_p3 > 0:
        _gdn_bwd_dhu_partition_kernel[(n_p3, num_v * nv_bwd)](
            q,
            k,
            w,
            g,
            do,
            dv_local,
            dh,
            dv_out,
            dh_end,
            dummy,
            plan.part_meta,
            plan.doc_part_span,
            plan.bwd_pass3_ids,
            scale,
            H=num_k,
            HV=num_v,
            K=k_dim,
            V=v_dim,
            BT=_GDN_BT,
            BV=_GDN_BWD_BV,
            USE_INIT=True,
            WRITE_OUTPUTS=True,
            STORE_FINAL_D=False,
            ONLY_LAST_PART_WRITES=False,
            num_warps=4,
            num_stages=1,
        )

    return dh, dv_out


def _run_persistent_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dv_local: torch.Tensor,
    scale: float,
    plan: PartitionPlan,
    part_m: torch.Tensor | None,
    skip_m: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not plan.has_multi_part and k.is_cuda and cutedsl_gdn_enabled():
        _, _, num_k, k_dim = k.shape
        num_v, v_dim = do.shape[2], do.shape[3]
        caps = probe_cutedsl_gdn_capabilities(
            k.device,
            k.dtype,
            num_k=num_k,
            num_v=num_v,
            k_dim=k_dim,
            v_dim=v_dim,
        )
        if caps.available and caps.bwd_launcher is not None:
            dh = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=k.device, dtype=k.dtype)
            dv_out = torch.empty_like(do)
            if plan.bwd_pass1_ids.shape[0] > 0:
                caps.bwd_launcher(
                    q.contiguous(),
                    k.contiguous(),
                    w.contiguous(),
                    g.contiguous(),
                    do.contiguous(),
                    dv_local.contiguous(),
                    dh,
                    dv_out,
                    plan.part_meta,
                    plan.bwd_pass1_ids,
                    scale,
                )
            return dh, dv_out
    return _run_persistent_bwd_dhu_triton(q, k, w, g, do, dv_local, scale, plan, part_m, skip_m)


def _run_kkt_solve_and_wu(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    nt: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, num_k, k_dim = k.shape
    num_v, v_dim = v.shape[2], v.shape[3]
    # Strictly zero-initialized: kkt_solve only writes the lower triangle of A.
    a_mat = torch.zeros((bsz, seq_len, num_v, _GDN_BT), device=k.device, dtype=k.dtype)
    chunk_gated_delta_rule_fwd_kkt_solve_kernel[(nt, bsz * num_v)](
        k=k,
        g=g,
        beta=beta,
        A=a_mat,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=seq_len,
        H=num_k,
        HV=num_v,
        K=k_dim,
        BT=_GDN_BT,
        BC=16,
    )
    w = torch.empty((bsz, seq_len, num_v, k_dim), device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    recompute_w_u_fwd_kernel[(nt, bsz * num_v)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=a_mat,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=seq_len,
        H=num_k,
        HV=num_v,
        K=k_dim,
        V=v_dim,
        BT=_GDN_BT,
        BK=64,
        BV=64,
    )
    return w, u, a_mat


class _PersistentGatedDeltaRuleFunction(torch.autograd.Function):
    """End-to-end fused persistent GDN autograd function bypassing ``fla`` wrapper dispatch overhead, fusing split+L2,
    gate+beta, optional saved BF16 ``h``, Document-Parallel + Affine Intra-Card-CP + Split-d_v, and fused tail bwd."""

    @staticmethod
    def forward(
        ctx,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        key_dim: int,
        value_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        scale: float,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
        chunk_indices: torch.Tensor | None,
        save_h: bool,
        offload_pool=None,
        offload_layer_idx: int = -1,
        max_chunks_per_part: int | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = mixed_qkv.shape
        num_k = key_dim // head_k_dim
        num_v = value_dim // head_v_dim
        n_rows = bsz * seq_len
        device = mixed_qkv.device
        dtype = mixed_qkv.dtype
        mixed_contig_d = mixed_qkv.stride(2) == 1
        mixed_channel_first = bool(seq_len > 1 and mixed_qkv.stride(1) == 1 and mixed_qkv.stride(2) > 1)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            # 1. Fused QKV split + Q/K L2-norm + contiguous V copy directly from 3D strided conv1d transpose (zero-copy).
            q = torch.empty((bsz, seq_len, num_k, head_k_dim), device=device, dtype=dtype)
            k = torch.empty((bsz, seq_len, num_k, head_k_dim), device=device, dtype=dtype)
            v = torch.empty((bsz, seq_len, num_v, head_v_dim), device=device, dtype=dtype)
            q_rstd = torch.empty((bsz, seq_len, num_k), device=device, dtype=torch.float32)
            k_rstd = torch.empty((bsz, seq_len, num_k), device=device, dtype=torch.float32)

            bk = triton.next_power_of_2(head_k_dim)
            bv = triton.next_power_of_2(head_v_dim)
            fwd_block_r = 16 if mixed_contig_d else 32
            _gdn_split_l2norm_qkv_kernel[(triton.cdiv(n_rows, fwd_block_r), 2 * num_k + num_v)](
                mixed_qkv,
                q,
                k,
                v,
                q_rstd,
                k_rstd,
                n_rows,
                seq_len,
                mixed_qkv.stride(0),
                mixed_qkv.stride(1),
                mixed_qkv.stride(2),
                H=num_k,
                HV=num_v,
                K=head_k_dim,
                V=head_v_dim,
                BK=bk,
                BV=bv,
                BLOCK_R=fwd_block_r,
                IS_CONTIGUOUS_D=mixed_contig_d,
                num_warps=4,
            )

            # 2. Partition plan + fused gate cumsum + beta sigmoid.
            plan = get_partition_plan(
                batch_size=bsz,
                seq_len=seq_len,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                device=device,
                num_v_heads=num_v,
                head_v_dim=head_v_dim,
                max_chunks_per_part=max_chunks_per_part,
            )
            ci = plan.chunk_indices
            is_varlen = cu_seqlens is not None
            nt_grid = plan.total_chunks if is_varlen else triton.cdiv(seq_len, _GDN_BT)

            a_c = a if a.is_contiguous() else a.contiguous()
            b_c = b if b.is_contiguous() else b.contiguous()
            a_log_c = a_log if a_log.is_contiguous() else a_log.contiguous()
            dt_bias_c = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
            alloc_fn = torch.zeros if is_varlen else torch.empty
            g = alloc_fn((bsz, seq_len, num_v), device=device, dtype=torch.float32)
            beta = alloc_fn((bsz, seq_len, num_v), device=device, dtype=torch.float32)

            cu_arg = cu_seqlens if is_varlen else a_c
            ci_arg = ci if is_varlen else a_c
            _gdn_gate_cumsum_beta_kernel[(nt_grid, (1 if is_varlen else bsz) * num_v)](
                a_c,
                b_c,
                a_log_c,
                dt_bias_c,
                g,
                beta,
                cu_arg,
                ci_arg,
                seq_len,
                HV=num_v,
                BT=_GDN_BT,
                IS_VARLEN=is_varlen,
                num_warps=2,
            )

            # 3. Fused KKT + solve_tril + WY (w, u).
            w, u, a_mat = _run_kkt_solve_and_wu(k, v, g, beta, cu_seqlens, ci, nt_grid)

            # 4. Persistent Document-Parallel + Affine Intra-Card-CP + Split-d_v forward h.
            h, v_new, part_m, skip_m = _run_persistent_fwd_h(k, w, u, g, plan)

            # 5. Output projection chunk_fwd_o.
            o = chunk_fwd_o(
                q=q,
                k=k,
                v=v_new,
                h=h,
                g=g,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=ci,
                state_v_first=False,
                chunk_size=_GDN_BT,
            )

        ctx.plan = plan
        ctx.scale = scale
        ctx.key_dim = key_dim
        ctx.value_dim = value_dim
        ctx.head_k_dim = head_k_dim
        ctx.head_v_dim = head_v_dim
        ctx.save_h = bool(save_h)
        ctx.mixed_shape = mixed_qkv.shape
        ctx.mixed_dtype = dtype
        ctx.mixed_channel_first = mixed_channel_first
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        ctx.a_log_dtype = a_log.dtype
        ctx.dt_bias_dtype = dt_bias.dtype

        offload_handle = None
        if save_h and offload_pool is not None and offload_layer_idx >= 0:
            offload_handle = offload_pool.pack_gdn_h(offload_layer_idx, h)
        ctx.offload_pool = offload_pool if offload_handle is not None else None
        ctx.offload_handle = offload_handle
        saved_h = None if offload_handle is not None else (h if save_h else None)
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            a_c,
            b_c,
            beta,
            a_mat,
            a_log_c,
            dt_bias_c,
            cu_seqlens,
            ci,
            saved_h,
            part_m,
            skip_m,
        )
        return o if o.dtype == dtype else o.to(dtype)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            a_c,
            b_c,
            beta,
            a_mat,
            a_log_c,
            dt_bias_c,
            cu_seqlens,
            ci,
            saved_h,
            part_m,
            skip_m,
        ) = ctx.saved_tensors
        plan: PartitionPlan = ctx.plan
        bsz, seq_len, num_k, head_k_dim = k.shape
        num_v, head_v_dim = v.shape[2], v.shape[3]
        group = num_v // num_k
        n_rows = bsz * seq_len
        device = k.device
        is_varlen = cu_seqlens is not None
        nt_grid = plan.total_chunks if is_varlen else triton.cdiv(seq_len, _GDN_BT)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            do_c = do if do.is_contiguous() else do.contiguous()

            release_offload_slot = None
            if saved_h is None and ctx.offload_handle is not None and ctx.offload_pool is not None:
                saved_h, release_offload_slot = ctx.offload_pool.unpack_gdn_h(ctx.offload_handle)
                ctx.offload_handle = None

            try:
                # 1. Reconstruct (w, v_new, h): chunk-parallel from saved h (ZERO fwd_h recurrence!) or persistent fwd_h.
                if saved_h is not None:
                    h = saved_h
                    w = torch.empty((bsz, seq_len, num_v, head_k_dim), device=device, dtype=k.dtype)
                    v_new = torch.empty_like(v)
                    cu_arg = cu_seqlens if is_varlen else k
                    ci_arg = ci if is_varlen else k
                    _gdn_recompute_w_u_vnew_kernel[
                        (nt_grid * (_GDN_BT // _GDN_BM), (1 if is_varlen else bsz) * num_v)
                    ](
                        k,
                        v,
                        beta,
                        a_mat,
                        g,
                        h,
                        w,
                        v_new,
                        cu_arg,
                        ci_arg,
                        seq_len,
                        H=num_k,
                        HV=num_v,
                        K=head_k_dim,
                        V=head_v_dim,
                        BT=_GDN_BT,
                        BM=_GDN_BM,
                        BV=_GDN_RECOMP_BV,
                        IS_VARLEN=is_varlen,
                        num_warps=4,
                        num_stages=1,
                    )
                else:
                    w = torch.empty((bsz, seq_len, num_v, head_k_dim), device=device, dtype=k.dtype)
                    u = torch.empty_like(v)
                    recompute_w_u_fwd_kernel[(nt_grid, (1 if is_varlen else bsz) * num_v)](
                        k=k,
                        v=v,
                        beta=beta,
                        w=w,
                        u=u,
                        A=a_mat,
                        g=g,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=ci,
                        T=seq_len,
                        H=num_k,
                        HV=num_v,
                        K=head_k_dim,
                        V=head_v_dim,
                        BT=_GDN_BT,
                        BK=64,
                        BV=64,
                    )
                    h, v_new, pm2, sm2 = _run_persistent_fwd_h(k, w, u, g, plan)
                    if part_m is None:
                        part_m, skip_m = pm2, sm2
                    del u

                # 2. Local dv + persistent reverse Document-Parallel + Intra-Card-CP + Split-d_v bwd_dhu.
                dv_local = chunk_bwd_dv_local(
                    q=q,
                    k=k,
                    g=g,
                    do=do_c,
                    scale=ctx.scale,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=ci,
                    chunk_size=_GDN_BT,
                )
                dh, dv = _run_persistent_bwd_dhu(q, k, w, g, do_c, dv_local, ctx.scale, plan, part_m, skip_m)
                del dv_local

                # 3. SM90 zero-spill 4-kernel split dq/dk/dw/dg.
                if _supports_hopper_triton(
                    q=q,
                    k=k,
                    v=v_new,
                    do=do_c,
                    h=h,
                    dh=dh,
                    w=w,
                    g=g,
                    g_gamma=None,
                    dv=dv,
                    chunk_size=_GDN_BT,
                ):
                    dq, dk, dw, dg1 = chunk_bwd_dqkwg_hopper_triton(
                        q=q,
                        k=k,
                        v=v_new,
                        do=do_c,
                        h=h,
                        dh=dh,
                        w=w,
                        g=g,
                        dv=dv,
                        scale=ctx.scale,
                        state_v_first=False,
                        cu_seqlens=cu_seqlens,
                        chunk_size=_GDN_BT,
                        chunk_indices=ci,
                    )
                else:
                    dq, dk, dw, dg1 = chunk_bwd_dqkwg(
                        q=q,
                        k=k,
                        v=v_new,
                        w=w,
                        g=g,
                        h=h,
                        dv=dv,
                        do=do_c,
                        dh=dh,
                        scale=ctx.scale,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=ci,
                        state_v_first=False,
                        chunk_size=_GDN_BT,
                    )
            finally:
                if release_offload_slot is not None:
                    release_offload_slot()

            # 4. WY backward emitting dk2_hv [B, T, HV, K] directly (GQA sum fused into tail merge below).
            dk2_hv = torch.empty((bsz, seq_len, num_v, head_k_dim), device=device, dtype=k.dtype)
            dv_wy = torch.empty_like(v)
            dg2 = torch.empty_like(g)
            db_wy = torch.empty_like(beta)
            bk_wy = min(max(triton.next_power_of_2(head_k_dim), 16), 64)
            bv_wy = min(max(triton.next_power_of_2(head_v_dim), 16), 64)
            prepare_wy_repr_bwd_kernel[(nt_grid, (1 if is_varlen else bsz) * num_v)](
                k=k,
                v=v,
                beta=beta,
                g=g,
                A=a_mat,
                dw=dw,
                du=dv,
                dk=dk2_hv,
                dv=dv_wy,
                db=db_wy,
                dg=dg2,
                cu_seqlens=cu_seqlens,
                chunk_indices=ci,
                T=seq_len,
                H=num_k,
                HV=num_v,
                K=head_k_dim,
                V=head_v_dim,
                BT=_GDN_BT,
                BK=bk_wy,
                BV=bv_wy,
            )

            # 5. Fused tail kernel A: dk + sum(dk2_hv) + l2norm_bwd(q, k) + QKV merge matching mixed_qkv's exact
            # memory layout (contiguous [B, T, D] for channel-last causal_conv1d -> coalesced stores AND zero
            # transpose copy inside causal_conv1d backward; transposed [B, D, T] only if mixed_qkv was channel-first).
            total_d = ctx.mixed_shape[-1]
            if ctx.mixed_channel_first:
                d_mixed = torch.empty((bsz, total_d, seq_len), device=device, dtype=ctx.mixed_dtype).transpose(1, 2)
            else:
                d_mixed = torch.empty((bsz, seq_len, total_d), device=device, dtype=ctx.mixed_dtype)
            d_mixed_contig_d = d_mixed.stride(2) == 1
            bwd_block_r = 16 if d_mixed_contig_d else 32
            _gdn_bwd_l2norm_merge_qkv_kernel[(triton.cdiv(n_rows, bwd_block_r), 2 * num_k + num_v)](
                q,
                q_rstd,
                dq,
                k,
                k_rstd,
                dk,
                dk2_hv,
                dv_wy,
                d_mixed,
                n_rows,
                seq_len,
                d_mixed.stride(0),
                d_mixed.stride(1),
                d_mixed.stride(2),
                H=num_k,
                HV=num_v,
                GROUP=group,
                K=head_k_dim,
                V=head_v_dim,
                BK=triton.next_power_of_2(head_k_dim),
                BV=triton.next_power_of_2(head_v_dim),
                BLOCK_R=bwd_block_r,
                IS_CONTIGUOUS_D=d_mixed_contig_d,
                num_warps=4,
            )

            # 6. Fused tail kernel B: rev_cumsum(dg1 + dg2) + gdn_gate_bwd + beta_sigmoid_bwd.
            alloc_bwd = torch.zeros_like if is_varlen else torch.empty_like
            da = alloc_bwd(a_c, dtype=ctx.a_dtype)
            db = alloc_bwd(b_c, dtype=ctx.b_dtype)
            n_part_rows = plan.total_chunks if is_varlen else bsz * nt_grid
            d_alog_part = torch.empty((n_part_rows, num_v), device=device, dtype=torch.float32)
            d_dt_part = torch.empty((n_part_rows, num_v), device=device, dtype=torch.float32)
            cu_arg = cu_seqlens if is_varlen else a_c
            ci_arg = ci if is_varlen else a_c
            _gdn_bwd_gate_cumsum_beta_kernel[(nt_grid, (1 if is_varlen else bsz) * num_v)](
                a_c,
                b_c,
                a_log_c,
                dt_bias_c,
                dg1,
                dg2,
                db_wy,
                da,
                db,
                d_alog_part,
                d_dt_part,
                cu_arg,
                ci_arg,
                seq_len,
                HV=num_v,
                BT=_GDN_BT,
                IS_VARLEN=is_varlen,
                num_warps=2,
            )
            d_alog_s = d_alog_part.sum(dim=0)
            d_dt_s = d_dt_part.sum(dim=0)
            d_alog = d_alog_s if d_alog_s.dtype == ctx.a_log_dtype else d_alog_s.to(ctx.a_log_dtype)
            d_dt = d_dt_s if d_dt_s.dtype == ctx.dt_bias_dtype else d_dt_s.to(ctx.dt_bias_dtype)

        return (
            d_mixed,
            da,
            db,
            d_alog,
            d_dt,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def persistent_gated_delta_rule(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    save_h: bool = True,
    offload_pool: object | None = None,
    offload_layer_idx: int = -1,
    max_chunks_per_part: int | None = None,
) -> torch.Tensor:
    """Run the fused persistent GatedDeltaNet op (or exact eager reference off CUDA)."""
    eff_scale = head_k_dim**-0.5 if scale is None else float(scale)
    if supports_persistent_gdn(
        mixed_qkv,
        a,
        b,
        a_log,
        dt_bias,
        key_dim=key_dim,
        value_dim=value_dim,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
    ):
        return _PersistentGatedDeltaRuleFunction.apply(
            mixed_qkv,
            a,
            b,
            a_log,
            dt_bias,
            int(key_dim),
            int(value_dim),
            int(head_k_dim),
            int(head_v_dim),
            eff_scale,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            bool(save_h),
            offload_pool,
            int(offload_layer_idx),
            max_chunks_per_part,
        )
    return persistent_gdn_eager_reference(
        mixed_qkv,
        a,
        b,
        a_log,
        dt_bias,
        key_dim=key_dim,
        value_dim=value_dim,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        scale=eff_scale,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        save_h=save_h,
    )


def _warm_one_persistent_gdn_layout(
    *,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
    device: torch.device,
) -> None:
    if triton is None or not _HAS_FLA_KERNELS or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    num_k = key_dim // head_k_dim
    num_v = value_dim // head_v_dim
    if cutedsl_gdn_enabled():
        probe_cutedsl_gdn_capabilities(
            device,
            dtype,
            num_k=num_k,
            num_v=num_v,
            k_dim=head_k_dim,
            v_dim=head_v_dim,
        )
    # Probe 1: short single-partition dense + varlen (save_h=True & False, plus channel-first layout).
    # Probe 2: explicit multi-partition (max_chunks_per_part=16) so M_p + affine scan stay compiled if ever needed.
    for seq_len, cu_vals, save_h, mc_override, channel_first in (
        (128, None, True, None, False),
        (128, None, True, None, True),
        (128, [0, 64, 128], True, None, False),
        (128, [0, 64, 128], False, None, False),
        (2048, [0, 2048], True, _GDN_DEFAULT_MAX_CHUNKS_PER_PART, False),
        (2560, [0, 2560], False, _GDN_DEFAULT_MAX_CHUNKS_PER_PART, False),
    ):
        with torch.enable_grad():
            total_d = 2 * key_dim + value_dim
            if channel_first:
                mixed = (
                    torch.zeros((1, total_d, seq_len), device=device, dtype=dtype)
                    .transpose(1, 2)
                    .detach()
                    .requires_grad_(True)
                )
            else:
                mixed = torch.zeros((1, seq_len, total_d), device=device, dtype=dtype, requires_grad=True)
            a = torch.zeros((1, seq_len, num_v), device=device, dtype=dtype, requires_grad=True)
            b = torch.zeros((1, seq_len, num_v), device=device, dtype=dtype, requires_grad=True)
            a_log = torch.zeros((num_v,), device=device, dtype=gate_dtype, requires_grad=True)
            dt_bias = torch.ones((num_v,), device=device, dtype=gate_dtype, requires_grad=True)
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int64) if cu_vals is not None else None
            ci = prepare_chunk_indices(cu, _GDN_BT) if cu is not None else None
            out = persistent_gated_delta_rule(
                mixed,
                a,
                b,
                a_log,
                dt_bias,
                key_dim=key_dim,
                value_dim=value_dim,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                cu_seqlens=cu,
                chunk_indices=ci,
                save_h=save_h,
                max_chunks_per_part=mc_override,
            )
            out.sum().backward()


def warm_persistent_gdn_kernels(
    model: nn.Module | None = None,
    *,
    key_dim: int = 2048,
    value_dim: int = 4096,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    gate_dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> None:
    """Rank-local startup warmup compiling dense + varlen + multi-partition + ``save_h=True/False`` Triton kernels.

    Accepts either a ``model`` (scanning all GDN modules for unique layouts) or explicit / default Qwen3.5 layout
    dimensions (defaulting to Qwen3.5-35B-A3B ``key_dim=2048, value_dim=4096, head_k_dim=128, head_v_dim=128``)."""
    if model is not None:
        layouts: set[tuple[int, int, int, int, torch.dtype, torch.dtype, torch.device]] = set()
        for module in model.modules():
            if (
                hasattr(module, "key_dim")
                and hasattr(module, "value_dim")
                and hasattr(module, "head_k_dim")
                and hasattr(module, "head_v_dim")
                and hasattr(module, "A_log")
            ):
                params = list(module.parameters())
                if not params or params[0].device.type != "cuda":
                    continue
                mod_dev = params[0].device
                mod_dt = next(
                    (p.dtype for p in params if p.ndim >= 2 and p.dtype in _SUPPORTED_DTYPES), torch.bfloat16
                )
                mod_gdt = module.A_log.dtype if module.A_log.dtype in _SUPPORTED_DTYPES else torch.float32
                layouts.add(
                    (
                        int(module.key_dim),
                        int(module.value_dim),
                        int(module.head_k_dim),
                        int(module.head_v_dim),
                        mod_dt,
                        mod_gdt,
                        mod_dev,
                    )
                )
                if mod_dt == torch.float32:
                    layouts.add(
                        (
                            int(module.key_dim),
                            int(module.value_dim),
                            int(module.head_k_dim),
                            int(module.head_v_dim),
                            torch.bfloat16,
                            mod_gdt,
                            mod_dev,
                        )
                    )
        for kd, vd, hkd, hvd, dt, gdt, dev in sorted(layouts, key=str):
            _warm_one_persistent_gdn_layout(
                key_dim=kd,
                value_dim=vd,
                head_k_dim=hkd,
                head_v_dim=hvd,
                dtype=dt,
                gate_dtype=gdt,
                device=dev,
            )
        return

    resolved_device = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    _warm_one_persistent_gdn_layout(
        key_dim=int(key_dim),
        value_dim=int(value_dim),
        head_k_dim=int(head_k_dim),
        head_v_dim=int(head_v_dim),
        dtype=dtype,
        gate_dtype=gate_dtype,
        device=resolved_device,
    )


register_gdn_reference_implementations(
    GdnReferenceImplementations(
        build_partition_plan=build_partition_plan,
        affine_fwd=_gdn_affine_fwd_h_eager,
        affine_bwd=_gdn_affine_bwd_dhu_eager,
        triton_fwd=_run_persistent_fwd_h_triton,
        triton_bwd=_run_persistent_bwd_dhu_triton,
        max_chunks=_GDN_SINGLE_PASS_MAX_CHUNKS,
    )
)
