"""SonicMoE exact adjoint backward and Hopper SM90 QuACK persistent grouped GEMM for GptOss MoE.

Eliminates materializing ``sorted_tokens``, ``gated``, ``down_out``, and ``grad_expert`` across forward and backward
via the exact adjoint identity ``ds_i = <dO_tok W_2^T, A_i> + <dO_tok, b_2>`` (100% lossless, zero token rounding),
accelerates grouped GEMMs with ``quack.gemm_interface.gemm`` (``varlen_m`` / ``varlen_k``, TMA ``A_idx`` gather, and
LPT ``batch_idx_permute`` skew scheduling), and overlaps async DeepEP ``dispatch_backward`` with deferred ``dW2``/``dW1``
under ``CUDA_DEVICE_MAX_CONNECTIONS=1``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.kernels.fused_grad_norm import fused_grad_norm_sq
from halo.kernels.gptoss_moe_fused import (
    _BLOCK_H,
    _FUSED_UNPERM_DBIAS_MAX_HIDDEN,
    _PERM_NUM_WARPS,
    _gather_reduce_with_bias_kernel,
    _glu_tile,
    _gptoss_glu_bias_fwd_kernel,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert_with_dest
from halo.runtime.ranks import is_global_main_process

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

# Wider column tile (256 bf16 = 512 B/row) halves partial_ds rows and improves HBM3e coalescing; capping
# split-K at 8 fills 128 CTAs (1 full wave on H200's 132 SMs for 16 experts) with 4x smaller partial buffers.
_SONIC_BLOCK_W = 256
_SONIC_NUM_WARPS = 8
_SONIC_MAX_SPLITS = 8


def _sonic_seg_splits(n_rows: int, num_experts: int) -> int:
    if num_experts <= 0 or n_rows <= 1024:
        return 1
    target = max(1, (128 + num_experts - 1) // num_experts)
    return min(_SONIC_MAX_SPLITS, target)


# Cached per-(device_index, dtype) QuACK capability probe result:
#   "quack_full"        -> varlen_m/k + A_idx + m-major dW2 view verified on 2 distinct buffers
#   "quack_nmajor_dw2"  -> varlen_m/k + A_idx verified, dW2 written n-major then transposed
#   "grouped_mm"        -> fallback to torch._grouped_mm / eager
_quack_mode_cache: dict[tuple[int, torch.dtype], str] = {}
_quack_gemm_fn: Callable | None = None


def sonic_moe_enabled() -> bool:
    return os.environ.get("HALO_GPTOSS_SONIC_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


def quack_moe_enabled() -> bool:
    return os.environ.get("HALO_GPTOSS_QUACK", "1").strip().lower() not in ("0", "false", "no", "off")


def _load_quack_gemm() -> Callable | None:
    global _quack_gemm_fn
    if _quack_gemm_fn is not None:
        return _quack_gemm_fn
    try:
        from quack.gemm_interface import gemm as quack_gemm  # noqa: PLC0415 — optional SM90 dep

        _quack_gemm_fn = quack_gemm
    except Exception:
        return None
    return _quack_gemm_fn


def _ref_varlen_m(
    A: torch.Tensor, B: torch.Tensor, offs: torch.Tensor, A_idx: torch.Tensor | None = None
) -> torch.Tensor:
    src = A.index_select(0, A_idx.long()) if A_idx is not None else A
    n_rows = src.shape[0]
    out_n = B.shape[-1]
    if n_rows == 0:
        return src.new_empty((0, out_n))
    if src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(src, B, offs=offs)
    offs_list = offs.tolist()
    out = src.new_empty((n_rows, out_n))
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            torch.mm(src[start:end], B[e], out=out[start:end])
        start = end
    return out


def _ref_varlen_k(
    A_m_major: torch.Tensor,
    B_kn: torch.Tensor,
    offs: torch.Tensor,
    A_idx: torch.Tensor | None,
    *,
    transpose_out: bool,
) -> torch.Tensor:
    """Reference grouped outer product ``out[e] = A[:, idx_e] @ B[start:end]`` (or its transpose if ``transpose_out``)."""
    num_experts = offs.shape[0]
    m_dim = A_m_major.shape[0]
    n_dim = B_kn.shape[-1]
    out_shape = (num_experts, n_dim, m_dim) if transpose_out else (num_experts, m_dim, n_dim)
    n_rows = B_kn.shape[0]
    if n_rows == 0:
        return B_kn.new_zeros(out_shape)
    src_rows = A_m_major.T  # [N_src, M]
    if A_idx is not None:
        src_rows = src_rows.index_select(0, A_idx.long())
    if src_rows.is_cuda and hasattr(F, "grouped_mm"):
        if transpose_out:
            return F.grouped_mm(B_kn.transpose(0, 1), src_rows, offs=offs)
        return F.grouped_mm(src_rows.transpose(0, 1), B_kn, offs=offs)
    offs_list = offs.tolist()
    out = B_kn.new_zeros(out_shape)
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            if transpose_out:
                torch.mm(B_kn[start:end].T, src_rows[start:end], out=out[e])
            else:
                torch.mm(src_rows[start:end].T, B_kn[start:end], out=out[e])
        start = end
    return out


def verify_quack_distinct_buffer_parity(
    gemm_fn: Callable,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> str:
    """Two-call distinct-buffer parity probe guarding against TVM-FFI stale TMA descriptor reuse on call 2+,
    empty-expert zeroing in ``varlen_k``, and m-major output view legality. Returns one of ``"quack_full"``,
    ``"quack_nmajor_dw2"``, or ``"grouped_mm"``."""
    # Include an empty expert (count=0) and wire-padded outer stride (hidden + 16) matching DeepEP's
    # padded wire buffer to prove empty segments never leak garbage and TMA handles strided slices.
    num_experts, n_tokens, hidden, wire_hidden, inter = 3, 24, 128, 144, 128
    counts = [16, 0, 16]
    # Explicit dtype=torch.int32: PyTorch's cumsum(0) promotes int32 -> int64 by default, which QuACK rejects.
    offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
    lpt = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)
    a_idx = ((torch.arange(32, dtype=torch.int32, device=device) * 7) % n_tokens).to(torch.int32)

    gen = torch.Generator(device=device).manual_seed(17)
    A1 = (torch.randn((n_tokens, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.5)[:, :hidden]
    A2 = (torch.randn((n_tokens, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.5)[:, :hidden]
    B1 = torch.randn((num_experts, hidden, inter), device=device, dtype=dtype, generator=gen) * 0.5
    B2 = torch.randn((num_experts, hidden, inter), device=device, dtype=dtype, generator=gen) * 0.5
    G1 = torch.randn((32, inter), device=device, dtype=dtype, generator=gen) * 0.5
    G2 = torch.randn((32, inter), device=device, dtype=dtype, generator=gen) * 0.5
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-3

    try:
        # 1. varlen_m + A_idx + batch_idx_permute (k-major and m-major B) on two distinct buffers of identical shape.
        for A, B in ((A1, B1), (A2, B2)):
            out = torch.empty((32, inter), device=device, dtype=dtype)
            gemm_fn(A, B, out=out, cu_seqlens_m=cu_offs, A_idx=a_idx, batch_idx_permute=lpt, tuned=False)
            ref = _ref_varlen_m(A, B, offs, a_idx)
            if (out.float() - ref.float()).abs().max().item() > tol:
                return "grouped_mm"
            out_t = torch.empty((32, inter), device=device, dtype=dtype)
            gemm_fn(
                A,
                B.transpose(-1, -2),
                out=out_t,
                cu_seqlens_m=cu_offs,
                A_idx=a_idx,
                batch_idx_permute=lpt,
                tuned=False,
            )
            ref_t = _ref_varlen_m(A, B.transpose(-1, -2), offs, a_idx)
            if (out_t.float() - ref_t.float()).abs().max().item() > tol:
                return "grouped_mm"

        # 2. varlen_m without A_idx + batch_idx_permute on two distinct buffers.
        for G, B in ((G1, B1), (G2, B2)):
            out = torch.empty((32, hidden), device=device, dtype=dtype)
            gemm_fn(G, B.transpose(-1, -2), out=out, cu_seqlens_m=cu_offs, batch_idx_permute=lpt, tuned=False)
            ref = _ref_varlen_m(G, B.transpose(-1, -2), offs, None)
            if (out.float() - ref.float()).abs().max().item() > tol:
                return "grouped_mm"

        # 3. varlen_k + A_idx into n-major [E, H, M] (dW1 layout), checking empty expert 1 is exact 0.0.
        for A, G in ((A1, G1), (A2, G2)):
            dw = torch.zeros((num_experts, hidden, inter), device=device, dtype=dtype)
            gemm_fn(A.T, G, out=dw, cu_seqlens_k=cu_offs, A_idx=a_idx, tuned=False)
            ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=False)
            if (dw.float() - ref.float()).abs().max().item() > tol or torch.count_nonzero(dw[1]).item() != 0:
                return "grouped_mm"

        # 4. varlen_k + A_idx into m-major view dW2.transpose(-1, -2); fall back to n-major + transpose if rejected.
        try:
            for A, G in ((A1, G1), (A2, G2)):
                dw2 = torch.zeros((num_experts, inter, hidden), device=device, dtype=dtype)
                gemm_fn(A.T, G, out=dw2.transpose(-1, -2), cu_seqlens_k=cu_offs, A_idx=a_idx, tuned=False)
                ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
                if (dw2.float() - ref.float()).abs().max().item() > tol or torch.count_nonzero(dw2[1]).item() != 0:
                    raise RuntimeError("m-major varlen_k parity mismatch")
            return "quack_full"
        except Exception:
            for A, G in ((A1, G1), (A2, G2)):
                dw2_t = torch.zeros((num_experts, hidden, inter), device=device, dtype=dtype)
                gemm_fn(A.T, G, out=dw2_t, cu_seqlens_k=cu_offs, A_idx=a_idx, tuned=False)
                ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
                if (dw2_t.transpose(-1, -2).float() - ref.float()).abs().max().item() > tol:
                    return "grouped_mm"
            return "quack_nmajor_dw2"
    except Exception as exc:
        if is_global_main_process():
            logger.warning(f"QuACK SM90 grouped GEMM probe fell back to grouped_mm ({type(exc).__name__}: {exc})")
        return "grouped_mm"


def resolve_quack_mode(device: torch.device, dtype: torch.dtype) -> str:
    """Resolve and cache the QuACK grouped-GEMM capability on ``(device, dtype)``."""
    if not quack_moe_enabled() or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return "grouped_mm"
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    cached = _quack_mode_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.get_device_capability(dev_idx)[0] < 9:
        _quack_mode_cache[key] = "grouped_mm"
        return "grouped_mm"
    gemm_fn = _load_quack_gemm()
    if gemm_fn is None:
        _quack_mode_cache[key] = "grouped_mm"
        return "grouped_mm"
    mode = verify_quack_distinct_buffer_parity(gemm_fn, device=torch.device("cuda", dev_idx), dtype=dtype)
    _quack_mode_cache[key] = mode
    if is_global_main_process():
        logger.info(f"GptOss SonicMoE grouped GEMM backend on {dtype}: {mode}")
    return mode


def build_lpt_schedule(
    counts: tuple[int, ...] | None, offs_i32: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, bool]:
    """Longest-Processing-Time-First expert permutation ``[E]`` (int32) computed 100% on-device from ``offs_i32``
    (zero host-to-device ``cudaMemcpyAsync``) and whether any expert is empty."""
    prev = F.pad(offs_i32[:-1], (1, 0))
    cnt = offs_i32 - prev
    order_t = torch.argsort(cnt, descending=True, stable=True).to(torch.int32)
    has_empty = any(c == 0 for c in counts) if counts is not None else True
    return order_t, has_empty


def sonic_varlen_m_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    *,
    A_idx_i32: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    mode: str = "grouped_mm",
) -> torch.Tensor:
    """Compute grouped ``A[A_idx] @ B`` with QuACK SM90 persistent WGMMA + TMA gather when active, else ``grouped_mm``."""
    total_m = A_idx_i32.shape[0] if A_idx_i32 is not None else A.shape[0]
    out_n = B.shape[-1]
    if total_m == 0:
        return A.new_empty((0, out_n))
    if mode.startswith("quack") and cu_offs is not None and A.is_cuda:
        gemm_fn = _load_quack_gemm()
        if gemm_fn is not None:
            if A.stride(-1) != 1:
                A = A.contiguous()
            cu_m = cu_offs if cu_offs.dtype is torch.int32 else cu_offs.to(torch.int32)
            a_idx = (
                None
                if A_idx_i32 is None
                else (A_idx_i32 if A_idx_i32.dtype is torch.int32 else A_idx_i32.to(torch.int32))
            )
            perm = (
                None if lpt_perm is None else (lpt_perm if lpt_perm.dtype is torch.int32 else lpt_perm.to(torch.int32))
            )
            out = torch.empty((total_m, out_n), device=A.device, dtype=A.dtype)
            gemm_fn(
                A,
                B,
                out=out,
                cu_seqlens_m=cu_m,
                A_idx=a_idx,
                batch_idx_permute=perm,
                tuned=False,
            )
            return out
    return _ref_varlen_m(A, B, offs_i32, A_idx_i32)


def sonic_varlen_k_gemm(
    A_m_major: torch.Tensor,
    B_kn: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    *,
    A_idx_i32: torch.Tensor | None,
    transpose_out: bool,
    has_empty_expert: bool,
    mode: str = "grouped_mm",
) -> torch.Tensor:
    """Compute grouped weight gradient ``A_m_major[:, A_idx] @ B_kn`` (or its transpose for ``dW2``)."""
    num_experts = offs_i32.shape[0]
    m_dim = A_m_major.shape[0]
    n_dim = B_kn.shape[-1]
    out_shape = (num_experts, n_dim, m_dim) if transpose_out else (num_experts, m_dim, n_dim)
    if B_kn.shape[0] == 0:
        return B_kn.new_zeros(out_shape)
    if mode.startswith("quack") and cu_offs is not None and A_m_major.is_cuda:
        gemm_fn = _load_quack_gemm()
        if gemm_fn is not None:
            if A_m_major.stride(-2) != 1:
                A_m_major = A_m_major.T.contiguous().T
            if B_kn.stride(-1) != 1:
                B_kn = B_kn.contiguous()
            cu_k = cu_offs if cu_offs.dtype is torch.int32 else cu_offs.to(torch.int32)
            a_idx = (
                None
                if A_idx_i32 is None
                else (A_idx_i32 if A_idx_i32.dtype is torch.int32 else A_idx_i32.to(torch.int32))
            )
            alloc = torch.zeros if has_empty_expert else torch.empty
            if not transpose_out:
                out = alloc((num_experts, m_dim, n_dim), device=B_kn.device, dtype=B_kn.dtype)
                gemm_fn(A_m_major, B_kn, out=out, cu_seqlens_k=cu_k, A_idx=a_idx, tuned=False)
                return out
            if mode == "quack_full":
                out = alloc((num_experts, n_dim, m_dim), device=B_kn.device, dtype=B_kn.dtype)
                gemm_fn(
                    A_m_major,
                    B_kn,
                    out=out.transpose(-1, -2),
                    cu_seqlens_k=cu_k,
                    A_idx=a_idx,
                    tuned=False,
                )
                return out
            out_t = alloc((num_experts, m_dim, n_dim), device=B_kn.device, dtype=B_kn.dtype)
            gemm_fn(A_m_major, B_kn, out=out_t, cu_seqlens_k=cu_k, A_idx=a_idx, tuned=False)
            return out_t.transpose(-1, -2).contiguous()
    return _ref_varlen_k(A_m_major, B_kn, offs_i32, A_idx_i32, transpose_out=transpose_out)


if triton is not None:

    @triton.jit(do_not_specialize=["grad_out_stride", "num_splits"])
    def _sonic_db2_and_ds_bias_kernel(
        grad_out_ptr,
        bias_ptr,
        offs_ptr,
        weight_ptr,
        token_idx_ptr,
        ds_bias_ptr,
        dbias_out_ptr,
        num_experts,
        hidden,
        grad_out_stride,
        num_splits,
        WRITE_DB2: tl.constexpr,
        WRITE_DS_BIAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Zero-``grad_expert`` pass computing ``d_b2[e] = sum_{i in e} s_i * dO[tok(i)]`` and
        ``ds_bias[i] = <dO[tok(i)], b2[e]>`` in a single read of ``dO`` with ``b2[e]`` pinned in registers."""
        e = tl.program_id(0)
        pid_s = tl.program_id(1)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        cols_i64 = cols.to(tl.int64)
        e_i64 = e.to(tl.int64)
        hidden_i64 = tl.cast(hidden, tl.int64)
        go_stride_i64 = tl.cast(grad_out_stride, tl.int64)

        if WRITE_DS_BIAS:
            b = tl.load(bias_ptr + e_i64 * hidden_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)

        acc_db = tl.zeros((BLOCK_H,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            # Keep grad_out L2-resident across top_k=4 expert visits (~24 MB fits comfortably in Hopper's 50 MB L2).
            grad = tl.load(
                grad_out_ptr + token * go_stride_i64 + cols_i64,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            if WRITE_DB2:
                w = tl.load(weight_ptr + row).to(tl.float32)
                acc_db += (grad * w).to(grad_out_ptr.dtype.element_ty).to(tl.float32)
            if WRITE_DS_BIAS:
                tl.store(ds_bias_ptr + row, tl.sum(grad * b, axis=0))

        if WRITE_DB2:
            out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
            tl.store(
                dbias_out_ptr + out_row * hidden_i64 + cols_i64,
                acc_db.to(dbias_out_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit(do_not_specialize=["n_rows", "num_splits"])
    def _sonic_dglu_ds_aprime_db1_kernel(
        gate_ptr,
        up_ptr,
        gate_bias_ptr,
        up_bias_ptr,
        offs_ptr,
        da_tilde_ptr,
        weight_ptr,
        dgate_ptr,
        dup_ptr,
        a_prime_ptr,
        partial_ds_ptr,
        dgb_out_ptr,
        dub_out_ptr,
        n_rows,
        num_experts,
        width,
        stride_gate,
        stride_up,
        stride_gb,
        stride_ub,
        stride_dgate,
        stride_dup,
        stride_dgb_out,
        stride_dub_out,
        alpha,
        limit,
        num_splits,
        HAS_BIAS: tl.constexpr,
        WRITE_DB1: tl.constexpr,
        WRITE_DS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """SonicMoE exact adjoint epilogue: recomputes ``A_i = GLU(H_i + b_1)`` in registers, computes
        ``ds_partial[tile, i] = <dA_tilde_i, A_i>``, emits ``A'_i = s_i * A_i`` for ``dW2``, computes
        ``dH_i = dGLU(s_i * dA_tilde_i, H_i + b_1)``, and accumulates deterministic split-segment ``d_b1``."""
        e = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_s = tl.program_id(2)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        e_i64 = e.to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        width_i64 = tl.cast(width, tl.int64)
        sg = tl.cast(stride_gate, tl.int64)
        su = tl.cast(stride_up, tl.int64)
        sgb = tl.cast(stride_gb, tl.int64)
        sub = tl.cast(stride_ub, tl.int64)
        sdg = tl.cast(stride_dgate, tl.int64)
        sdu = tl.cast(stride_dup, tl.int64)
        sdgbo = tl.cast(stride_dgb_out, tl.int64)
        sdubo = tl.cast(stride_dub_out, tl.int64)
        ds_row_base = pid_w.to(tl.int64) * n_rows_i64

        if HAS_BIAS:
            gb = tl.load(gate_bias_ptr + e_i64 * sgb + cols_i64, mask=col_mask, other=0.0).to(tl.float32)
            ub = tl.load(up_bias_ptr + e_i64 * sub + cols_i64, mask=col_mask, other=0.0).to(tl.float32)

        acc_gb = tl.zeros((BLOCK_W,), dtype=tl.float32)
        acc_ub = tl.zeros((BLOCK_W,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            gate = tl.load(gate_ptr + row * sg + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            up = tl.load(up_ptr + row * su + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if HAS_BIAS:
                gate = gate + gb
                up = up + ub
                if CAST_BF16:
                    gate = gate.to(tl.bfloat16).to(tl.float32)
                    up = up.to(tl.bfloat16).to(tl.float32)

            da_tilde = tl.load(
                da_tilde_ptr + row * width_i64 + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            s = tl.load(weight_ptr + row).to(tl.float32)

            gate_c = tl.minimum(gate, limit)
            up_c = tl.minimum(tl.maximum(up, -limit), limit)
            sig = tl.sigmoid(gate_c * alpha)
            glu = gate_c * sig
            act = (up_c + 1.0) * glu
            # Match forward activation dtype rounding before dW2 and adjoint inner product.
            act_q = act.to(a_prime_ptr.dtype.element_ty).to(tl.float32)

            if WRITE_DS:
                tl.store(partial_ds_ptr + ds_row_base + row, tl.sum(da_tilde * act_q, axis=0))

            a_prime = (act_q * s).to(a_prime_ptr.dtype.element_ty)
            tl.store(a_prime_ptr + row * width_i64 + cols_i64, a_prime, mask=col_mask)

            da = da_tilde * s
            dglu = sig + gate_c * alpha * sig * (1.0 - sig)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(gate <= limit, 1.0, 0.0)
            dgate_out = (da * (up_c + 1.0) * dglu * gate_in).to(dgate_ptr.dtype.element_ty)
            dup_out = (da * glu * up_in).to(dup_ptr.dtype.element_ty)
            tl.store(dgate_ptr + row * sdg + cols_i64, dgate_out, mask=col_mask)
            tl.store(dup_ptr + row * sdu + cols_i64, dup_out, mask=col_mask)
            if WRITE_DB1:
                acc_gb += dgate_out.to(tl.float32)
                acc_ub += dup_out.to(tl.float32)

        if WRITE_DB1:
            out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
            tl.store(
                dgb_out_ptr + out_row * sdgbo + cols_i64,
                acc_gb.to(dgb_out_ptr.dtype.element_ty),
                mask=col_mask,
            )
            tl.store(
                dub_out_ptr + out_row * sdubo + cols_i64,
                acc_ub.to(dub_out_ptr.dtype.element_ty),
                mask=col_mask,
            )


def _sonic_glu_bias_fwd(
    gate_up: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    eids: torch.Tensor,
    alpha: float,
    limit: float,
    cast_bf16: bool,
) -> torch.Tensor:
    n_rows, two_m = gate_up.shape
    width = two_m // 2
    if n_rows == 0:
        return gate_up.new_empty((0, width))
    has_bias = gate_up_bias is not None
    if triton is None or not gate_up.is_cuda:
        gate = gate_up[:, :width]
        up = gate_up[:, width:]
        if has_bias:
            b = gate_up_bias.index_select(0, eids)
            gate = gate + b[:, :width]
            up = up + b[:, width:]
        gate_c = gate.float().clamp(max=limit)
        up_c = up.float().clamp(min=-limit, max=limit)
        return ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gate_up.dtype)
    out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    grid, tile = _glu_tile(n_rows, width)
    gb_ptr = gate_up_bias[:, :width] if has_bias else gate_up
    ub_ptr = gate_up_bias[:, width:] if has_bias else gate_up
    _gptoss_glu_bias_fwd_kernel[grid](
        gate_up[:, :width],
        gate_up[:, width:],
        gb_ptr,
        ub_ptr,
        eids,
        out,
        n_rows,
        width,
        gate_up.stride(0),
        gate_up.stride(0),
        gate_up_bias.stride(0) if has_bias else 0,
        gate_up_bias.stride(0) if has_bias else 0,
        alpha,
        limit,
        HAS_BIAS=has_bias,
        CAST_BF16=cast_bf16,
        **tile,
    )
    return out


def _sonic_unpermute_fwd(
    down_out: torch.Tensor,
    down_bias: torch.Tensor | None,
    weights: torch.Tensor,
    eids: torch.Tensor,
    inv_map: torch.Tensor,
    wire_hidden: int,
    cast_bf16: bool,
) -> torch.Tensor:
    n_out, top_k = inv_map.shape
    hidden = down_out.shape[-1]
    if n_out == 0:
        return down_out.new_empty((0, wire_hidden))
    has_bias = down_bias is not None
    if triton is None or not down_out.is_cuda:
        y = down_out
        if has_bias:
            y_f = y.float() + down_bias.index_select(0, eids).float()
            y = y_f.bfloat16() if cast_bf16 else y_f.to(down_out.dtype)
        weighted = y.float() * weights.unsqueeze(-1).float()
        pad_row = weighted.new_zeros(1, hidden)
        reduced = torch.cat([weighted, pad_row], 0)[inv_map].sum(dim=1).to(down_out.dtype)
        if wire_hidden == hidden:
            return reduced
        out = down_out.new_zeros((n_out, wire_hidden))
        out[:, :hidden] = reduced
        return out
    out = torch.empty((n_out, wire_hidden), device=down_out.device, dtype=down_out.dtype)
    grid = (n_out, triton.cdiv(wire_hidden, _BLOCK_H))
    _gather_reduce_with_bias_kernel[grid](
        down_out,
        down_bias if has_bias else down_out,
        eids,
        weights,
        inv_map,
        out,
        down_out.shape[0],
        hidden,
        wire_hidden,
        TOP_K=top_k,
        HAS_WEIGHT=True,
        HAS_BIAS=has_bias,
        CAST_BF16=cast_bf16,
        BLOCK_H=_BLOCK_H,
        num_warps=_PERM_NUM_WARPS,
    )
    return out


def _sonic_gather_reduce_dx(dx_sorted: torch.Tensor, inv_map: torch.Tensor, wire_hidden: int) -> torch.Tensor:
    n_out, top_k = inv_map.shape
    hidden = dx_sorted.shape[-1]
    if n_out == 0:
        return dx_sorted.new_empty((0, wire_hidden))
    if triton is None or not dx_sorted.is_cuda:
        pad_row = dx_sorted.new_zeros(1, hidden)
        reduced = torch.cat([dx_sorted, pad_row], 0)[inv_map].sum(dim=1)
        if wire_hidden == hidden:
            return reduced
        out = dx_sorted.new_zeros((n_out, wire_hidden))
        out[:, :hidden] = reduced
        return out
    dx_sorted = dx_sorted.contiguous()
    out = torch.empty((n_out, wire_hidden), device=dx_sorted.device, dtype=dx_sorted.dtype)
    grid = (n_out, triton.cdiv(wire_hidden, _BLOCK_H))
    _gather_reduce_with_bias_kernel[grid](
        dx_sorted,
        dx_sorted,
        inv_map,
        dx_sorted,
        inv_map,
        out,
        dx_sorted.shape[0],
        hidden,
        wire_hidden,
        TOP_K=top_k,
        HAS_WEIGHT=False,
        HAS_BIAS=False,
        CAST_BF16=False,
        BLOCK_H=_BLOCK_H,
        num_warps=_PERM_NUM_WARPS,
    )
    return out


def _sonic_db2_and_ds_bias(
    grad_out: torch.Tensor,
    down_bias: torch.Tensor | None,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    offs_i32: torch.Tensor,
    hidden: int,
    *,
    need_db2: bool,
    need_ds: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    num_experts = offs_i32.shape[0]
    n_sorted = sorted_token_idx.shape[0]
    has_bias = down_bias is not None
    need_ds_bias = has_bias and need_ds
    if not need_db2 and not need_ds_bias:
        return None, None
    if n_sorted == 0:
        db2 = torch.zeros((num_experts, hidden), device=grad_out.device, dtype=down_bias.dtype) if need_db2 else None
        ds_b = torch.empty((0,), device=grad_out.device, dtype=torch.float32) if need_ds_bias else None
        return db2, ds_b

    if triton is None or not grad_out.is_cuda or hidden > _FUSED_UNPERM_DBIAS_MAX_HIDDEN:
        go_slice = grad_out[:, :hidden]
        gathered = go_slice.index_select(0, sorted_token_idx)
        ds_b = None
        if need_ds_bias:
            ds_b = (gathered.float() * down_bias.index_select(0, sorted_expert_ids).float()).sum(dim=-1)
        db2 = None
        if need_db2:
            scaled = (gathered.float() * weights.unsqueeze(-1).float()).to(grad_out.dtype)
            offs_list = offs_i32.tolist()
            db2_f = torch.zeros((num_experts, hidden), device=grad_out.device, dtype=torch.float32)
            start = 0
            for e, end in enumerate(offs_list):
                if end > start:
                    db2_f[e] = scaled[start:end].float().sum(dim=0)
                start = end
            db2 = db2_f.to(down_bias.dtype)
        return db2, ds_b

    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    num_splits = _sonic_seg_splits(n_sorted, num_experts)
    block_h = max(128, triton.next_power_of_2(hidden))
    num_warps = 8 if block_h >= 2048 else 4
    ds_bias = torch.empty((n_sorted,), device=grad_out.device, dtype=torch.float32) if need_ds_bias else weights
    if need_db2:
        if num_splits == 1:
            db2 = torch.empty((num_experts, hidden), device=grad_out.device, dtype=down_bias.dtype)
            db2_out = db2
        else:
            partial = torch.empty((num_splits, num_experts, hidden), device=grad_out.device, dtype=torch.float32)
            db2_out = partial
    else:
        db2 = None
        db2_out = grad_out
    _sonic_db2_and_ds_bias_kernel[(num_experts, num_splits)](
        grad_out,
        down_bias if has_bias else grad_out,
        offs_i32,
        weights,
        sorted_token_idx,
        ds_bias,
        db2_out,
        num_experts,
        hidden,
        grad_out.stride(0),
        num_splits,
        WRITE_DB2=need_db2,
        WRITE_DS_BIAS=need_ds_bias,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    if need_db2 and num_splits > 1:
        db2 = partial.sum(dim=0).to(down_bias.dtype)
    return db2, (ds_bias if need_ds_bias else None)


def _sonic_dglu_ds_aprime_db1(
    gate_up: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    da_tilde: torch.Tensor,
    weights: torch.Tensor,
    ds_bias: torch.Tensor | None,
    sorted_expert_ids: torch.Tensor,
    offs_i32: torch.Tensor,
    alpha: float,
    limit: float,
    cast_bf16: bool,
    *,
    need_db1: bool,
    need_ds: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_rows, two_m = gate_up.shape
    width = two_m // 2
    num_experts = offs_i32.shape[0]
    has_bias = gate_up_bias is not None
    if n_rows == 0:
        dh = gate_up.new_empty((0, two_m))
        a_prime = gate_up.new_empty((0, width))
        db1 = (
            torch.zeros((num_experts, two_m), device=gate_up.device, dtype=gate_up_bias.dtype)
            if (has_bias and need_db1)
            else None
        )
        ds = torch.empty((0,), device=gate_up.device, dtype=weights.dtype) if need_ds else None
        return dh, a_prime, db1, ds

    if triton is None or not gate_up.is_cuda:
        gate = gate_up[:, :width].float()
        up = gate_up[:, width:].float()
        if has_bias:
            gate = gate + gate_up_bias[:, :width].index_select(0, sorted_expert_ids).float()
            up = up + gate_up_bias[:, width:].index_select(0, sorted_expert_ids).float()
            if cast_bf16:
                gate = gate.bfloat16().float()
                up = up.bfloat16().float()
        gate_c = gate.clamp(max=limit)
        up_c = up.clamp(min=-limit, max=limit)
        sig = torch.sigmoid(gate_c * alpha)
        glu = gate_c * sig
        act_q = ((up_c + 1.0) * glu).to(gate_up.dtype).float()
        s = weights.float()
        a_prime = (act_q * s.unsqueeze(-1)).to(gate_up.dtype)
        ds = None
        if need_ds:
            ds_f = (da_tilde.float() * act_q).sum(dim=-1)
            if ds_bias is not None:
                ds_f = ds_f + ds_bias
            ds = ds_f.to(weights.dtype)
        da = da_tilde.float() * s.unsqueeze(-1)
        dglu = sig + gate_c * alpha * sig * (1.0 - sig)
        dgate = (da * (up_c + 1.0) * dglu * (gate <= limit).to(da.dtype)).to(gate_up.dtype)
        dup = (da * glu * ((up >= -limit) & (up <= limit)).to(da.dtype)).to(gate_up.dtype)
        dh = torch.cat((dgate, dup), dim=-1)
        db1 = None
        if has_bias and need_db1:
            offs_list = offs_i32.tolist()
            db1_f = torch.zeros((num_experts, two_m), device=gate_up.device, dtype=torch.float32)
            start = 0
            for e, end in enumerate(offs_list):
                if end > start:
                    db1_f[e] = dh[start:end].float().sum(dim=0)
                start = end
            db1 = db1_f.to(gate_up_bias.dtype)
        return dh, a_prime, db1, ds

    dh = torch.empty((n_rows, two_m), device=gate_up.device, dtype=gate_up.dtype)
    a_prime = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    n_col_tiles = triton.cdiv(width, _SONIC_BLOCK_W)
    num_splits = _sonic_seg_splits(n_rows, num_experts)
    grid = (num_experts, n_col_tiles, num_splits)
    partial_ds = torch.empty((n_col_tiles, n_rows), device=gate_up.device, dtype=torch.float32) if need_ds else weights
    write_db1 = has_bias and need_db1
    if write_db1:
        if num_splits == 1:
            db1 = torch.empty((num_experts, two_m), device=gate_up.device, dtype=gate_up_bias.dtype)
            dgb_out, dub_out = db1[:, :width], db1[:, width:]
            out_stride = db1.stride(0)
        else:
            partial_db1 = torch.empty((num_splits, num_experts, two_m), device=gate_up.device, dtype=torch.float32)
            p2d = partial_db1.view(num_splits * num_experts, two_m)
            dgb_out, dub_out = p2d[:, :width], p2d[:, width:]
            out_stride = p2d.stride(0)
    else:
        db1 = None
        dgb_out, dub_out = dh[:, :width], dh[:, width:]
        out_stride = dh.stride(0)

    gb_ptr = gate_up_bias[:, :width] if has_bias else gate_up
    ub_ptr = gate_up_bias[:, width:] if has_bias else gate_up
    _sonic_dglu_ds_aprime_db1_kernel[grid](
        gate_up[:, :width],
        gate_up[:, width:],
        gb_ptr,
        ub_ptr,
        offs_i32,
        da_tilde,
        weights,
        dh[:, :width],
        dh[:, width:],
        a_prime,
        partial_ds,
        dgb_out,
        dub_out,
        n_rows,
        num_experts,
        width,
        gate_up.stride(0),
        gate_up.stride(0),
        gate_up_bias.stride(0) if has_bias else 0,
        gate_up_bias.stride(0) if has_bias else 0,
        dh.stride(0),
        dh.stride(0),
        out_stride,
        out_stride,
        alpha,
        limit,
        num_splits,
        HAS_BIAS=has_bias,
        WRITE_DB1=write_db1,
        WRITE_DS=need_ds,
        CAST_BF16=cast_bf16,
        BLOCK_W=_SONIC_BLOCK_W,
        num_warps=_SONIC_NUM_WARPS,
    )
    if write_db1 and num_splits > 1:
        db1 = partial_db1.sum(dim=0).to(gate_up_bias.dtype)
    ds = None
    if need_ds:
        ds_f = partial_ds[0] if n_col_tiles == 1 else partial_ds.sum(dim=0)
        if ds_bias is not None:
            ds_f = ds_f + ds_bias
        ds = ds_f if ds_f.dtype == weights.dtype else ds_f.to(weights.dtype)
    return dh, a_prime, db1, ds


def _record_layer_expert_norm_sq(
    owner,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    dw1: torch.Tensor | None,
    dw2: torch.Tensor | None,
    db1: torch.Tensor | None,
    db2: torch.Tensor | None,
) -> None:
    """Record this layer's L2-warm expert gradient squared norm when ``owner`` has an active single-microbatch
    step token and none of the expert parameters hold a prior accumulated gradient."""
    token = getattr(owner, "_sonic_norm_step_token", None)
    if token is None:
        return
    pairs = [(w1, dw1), (w2, dw2)]
    if b1 is not None:
        pairs.append((b1, db1))
    if b2 is not None:
        pairs.append((b2, db2))
    # Only safe when no gradient was accumulated from an earlier microbatch on any of these parameters.
    for param, grad in pairs:
        if grad is not None and param.grad is not None:
            owner._sonic_norm_sq_record = None
            return
    shards = [grad for _, grad in pairs if grad is not None]
    param_ids = tuple(id(param) for param, grad in pairs if grad is not None)
    if not shards:
        owner._sonic_norm_sq_record = None
        return
    norm_sq = fused_grad_norm_sq(shards, device=shards[0].device)
    owner._sonic_norm_sq_record = (token, param_ids, norm_sq)


def _sonic_expert_forward_body(
    recv_x: torch.Tensor,
    sorted_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    offs_i32: torch.Tensor,
    inv_map: torch.Tensor,
    counts: tuple[int, ...] | None,
    hidden_dim: int,
    wire_hidden: int,
    alpha: float,
    limit: float,
    output_dtype: torch.dtype,
    quack_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, bool]:
    """Run SonicMoE forward returning ``(out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty)`` without
    retaining ``sorted_tokens``, ``gated``, or ``down_out``."""
    x_slice = recv_x[:, :hidden_dim]
    if x_slice.dtype != output_dtype:
        x_slice = x_slice.to(output_dtype)
    w1_c = w1 if w1.dtype == output_dtype else w1.to(output_dtype)
    w2_c = w2 if w2.dtype == output_dtype else w2.to(output_dtype)
    offs_i32 = offs_i32 if offs_i32.dtype is torch.int32 else offs_i32.to(torch.int32)
    cu_offs = F.pad(offs_i32, (1, 0)).to(torch.int32)
    if quack_mode.startswith("quack"):
        lpt_perm, has_empty = build_lpt_schedule(counts, offs_i32, recv_x.device)
    else:
        lpt_perm = None
        has_empty = any(c == 0 for c in counts) if counts is not None else True
    a_idx_i32 = sorted_token_idx.to(torch.int32)

    gate_up = sonic_varlen_m_gemm(
        x_slice,
        w1_c,
        offs_i32,
        cu_offs,
        A_idx_i32=a_idx_i32,
        lpt_perm=lpt_perm,
        mode=quack_mode,
    )
    cast_bf16_b1 = gate_up.dtype == torch.bfloat16 and (b1 is None or b1.dtype == torch.bfloat16)
    gated = _sonic_glu_bias_fwd(gate_up, b1, sorted_expert_ids, alpha, limit, cast_bf16_b1)
    down_out = sonic_varlen_m_gemm(
        gated,
        w2_c,
        offs_i32,
        cu_offs,
        A_idx_i32=None,
        lpt_perm=lpt_perm,
        mode=quack_mode,
    )
    del gated
    cast_bf16_b2 = down_out.dtype == torch.bfloat16 and (b2 is None or b2.dtype == torch.bfloat16)
    out = _sonic_unpermute_fwd(down_out, b2, sorted_weights, sorted_expert_ids, inv_map, wire_hidden, cast_bf16_b2)
    del down_out
    return out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty


def _sonic_expert_backward_dx_and_db(
    grad_out: torch.Tensor,
    recv_x: torch.Tensor,
    gate_up: torch.Tensor,
    sorted_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor,
    lpt_perm: torch.Tensor | None,
    a_idx_i32: torch.Tensor,
    inv_map: torch.Tensor,
    *,
    hidden_dim: int,
    wire_hidden: int,
    alpha: float,
    limit: float,
    output_dtype: torch.dtype,
    quack_mode: str,
    need_dx: bool,
    need_ds: bool,
    need_db1: bool,
    need_db2: bool,
) -> tuple[
    torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    """Compute ``(dx_recv, grad_sorted_weights, dh, a_prime, db1, db2)`` FIRST so ``dispatch_backward_async``
    can launch ahead of ``dW2`` and ``dW1``."""
    go_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
    w1_c = w1 if w1.dtype == output_dtype else w1.to(output_dtype)
    w2_c = w2 if w2.dtype == output_dtype else w2.to(output_dtype)

    # B1: unscaled dA_tilde = dO[tok(i)] @ W2^T (zero grad_expert buffer!).
    da_tilde = sonic_varlen_m_gemm(
        go_c[:, :hidden_dim],
        w2_c.transpose(-1, -2),
        offs_i32,
        cu_offs,
        A_idx_i32=a_idx_i32,
        lpt_perm=lpt_perm,
        mode=quack_mode,
    )
    # B2: d_b2 + ds_bias = <dO[tok(i)], b2[e]>.
    db2, ds_bias = _sonic_db2_and_ds_bias(
        go_c,
        b2,
        sorted_weights,
        sorted_token_idx,
        sorted_expert_ids,
        offs_i32,
        hidden_dim,
        need_db2=need_db2,
        need_ds=need_ds,
    )
    # B3: fused recompute A + ds + A' = s*A + dH + d_b1.
    cast_bf16_b1 = gate_up.dtype == torch.bfloat16 and (b1 is None or b1.dtype == torch.bfloat16)
    dh, a_prime, db1, grad_sorted_w = _sonic_dglu_ds_aprime_db1(
        gate_up,
        b1,
        da_tilde,
        sorted_weights,
        ds_bias,
        sorted_expert_ids,
        offs_i32,
        alpha,
        limit,
        cast_bf16_b1,
        need_db1=need_db1,
        need_ds=need_ds,
    )
    del da_tilde, ds_bias

    # B4: dX_sorted = dH @ W1^T -> atomic-free gather_reduce(inv_map).
    dx_recv = None
    if need_dx:
        dx_sorted = sonic_varlen_m_gemm(
            dh,
            w1_c.transpose(-1, -2),
            offs_i32,
            cu_offs,
            A_idx_i32=None,
            lpt_perm=lpt_perm,
            mode=quack_mode,
        )
        dx_recv = _sonic_gather_reduce_dx(dx_sorted, inv_map, wire_hidden)
        del dx_sorted
    return dx_recv, grad_sorted_w, dh, a_prime, db1, db2


def _sonic_expert_backward_dw(
    grad_out: torch.Tensor,
    recv_x: torch.Tensor,
    dh: torch.Tensor,
    a_prime: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor,
    *,
    hidden_dim: int,
    output_dtype: torch.dtype,
    w1_dtype: torch.dtype,
    w2_dtype: torch.dtype,
    has_empty: bool,
    quack_mode: str,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Deferred weight gradients ``dW2 = (A')^T @ dO[tok]`` and ``dW1 = X[tok]^T @ dH``, designed to execute on
    the compute stream concurrently with 22-SM async DeepEP ``dispatch_backward``."""
    dw2 = None
    if need_dw2:
        go_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
        dw2 = sonic_varlen_k_gemm(
            go_c[:, :hidden_dim].T,
            a_prime,
            offs_i32,
            cu_offs,
            A_idx_i32=a_idx_i32,
            transpose_out=True,
            has_empty_expert=has_empty,
            mode=quack_mode,
        )
        if dw2.dtype != w2_dtype:
            dw2 = dw2.to(w2_dtype)
    dw1 = None
    if need_dw1:
        x_c = recv_x[:, :hidden_dim]
        if x_c.dtype != output_dtype:
            x_c = x_c.to(output_dtype)
        dw1 = sonic_varlen_k_gemm(
            x_c.T,
            dh,
            offs_i32,
            cu_offs,
            A_idx_i32=a_idx_i32,
            transpose_out=False,
            has_empty_expert=has_empty,
            mode=quack_mode,
        )
        if dw1.dtype != w1_dtype:
            dw1 = dw1.to(w1_dtype)
    return dw1, dw2


class GptOssSonicExpertFFN(torch.autograd.Function):
    """SonicMoE exact-adjoint expert FFN (used under GC recompute scopes and ``ep_size == 1``)."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        sorted_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        b1: torch.Tensor | None,
        b2: torch.Tensor | None,
        sorted_token_idx: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        offs_i32: torch.Tensor,
        inv_map: torch.Tensor,
        counts: tuple[int, ...] | None,
        hidden_dim: int,
        alpha: float,
        limit: float,
        output_dtype: torch.dtype,
        quack_mode: str,
        owner,
    ) -> torch.Tensor:
        wire_hidden = recv_x.shape[-1]
        out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty = _sonic_expert_forward_body(
            recv_x,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            inv_map,
            counts,
            hidden_dim,
            wire_hidden,
            alpha,
            limit,
            output_dtype,
            quack_mode,
        )
        ctx.hidden_dim = hidden_dim
        ctx.wire_hidden = wire_hidden
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.output_dtype = output_dtype
        ctx.quack_mode = quack_mode
        ctx.has_empty = has_empty
        ctx.owner = owner
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.save_for_backward(
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
        ) = ctx.saved_tensors
        need = ctx.needs_input_grad
        dx_recv, grad_sw, dh, a_prime, db1, db2 = _sonic_expert_backward_dx_and_db(
            grad_out,
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
            hidden_dim=ctx.hidden_dim,
            wire_hidden=ctx.wire_hidden,
            alpha=ctx.alpha,
            limit=ctx.limit,
            output_dtype=ctx.output_dtype,
            quack_mode=ctx.quack_mode,
            need_dx=need[0],
            need_ds=need[1],
            need_db1=ctx.has_b1 and need[4],
            need_db2=ctx.has_b2 and need[5],
        )
        dw1, dw2 = _sonic_expert_backward_dw(
            grad_out,
            recv_x,
            dh,
            a_prime,
            offs_i32,
            cu_offs,
            a_idx_i32,
            hidden_dim=ctx.hidden_dim,
            output_dtype=ctx.output_dtype,
            w1_dtype=w1.dtype,
            w2_dtype=w2.dtype,
            has_empty=ctx.has_empty,
            quack_mode=ctx.quack_mode,
            need_dw1=need[2],
            need_dw2=need[3],
        )
        if ctx.owner is not None:
            _record_layer_expert_norm_sq(ctx.owner, w1, w2, b1, b2, dw1, dw2, db1, db2)
        return (
            dx_recv,
            grad_sw,
            dw1,
            dw2,
            db1,
            db2,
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


class EPGptOssSonicDispatchComputeCombine(torch.autograd.Function):
    """Single-node ``DeepEP dispatch -> SonicMoE exact-adjoint experts -> DeepEP combine`` autograd function.

    In backward, computes ``dX_recv`` and ``d_recv_weights`` first, launches 22-SM async DeepEP
    ``dispatch_backward`` FIRST on DeepEP's communication stream, and immediately runs deferred 110-SM
    ``dW2`` + ``dW1`` on the compute stream (swallowing 85-100% of backward DeepEP under
    ``CUDA_DEVICE_MAX_CONNECTIONS=1`` with zero token chunking and zero extra memory).
    """

    @staticmethod
    def forward(
        ctx,
        flat_x: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        b1: torch.Tensor | None,
        b2: torch.Tensor | None,
        owner,
        output_dtype: torch.dtype,
        quack_mode: str,
    ) -> torch.Tensor:
        dispatcher = owner.dispatcher
        x_contig = flat_x.contiguous()
        topk_idx = experts.contiguous()
        if topk_idx.is_cuda:
            from halo.distributed.expert_parallel.deepep.backends import deep_ep  # noqa: PLC0415

            topk_idx = topk_idx.to(deep_ep().topk_idx_t)
        topk_w = weights.to(dtype=torch.float32).contiguous()

        dispatcher._ensure_buffer(x_contig.shape[0], topk_idx.shape[1])
        keep_wire = dispatcher.needs_wire_pad
        with owner._perf("ep.dispatch"):
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
                x_contig, topk_idx, topk_w, keep_wire_width=keep_wire
            )

        counts = owner._require_recv_counts(recv_counts)
        with owner._perf("ep.expert_compute"):
            sorted_token_idx, sorted_weights, sorted_expert_ids, offs_i32, inv_map, dest = (
                sort_routing_by_expert_with_dest(recv_topk_idx, recv_topk_weights, owner.experts_per_rank, counts)
            )
            wire_hidden = recv_x.shape[-1]
            expert_out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty = _sonic_expert_forward_body(
                recv_x,
                sorted_weights,
                w1,
                w2,
                b1,
                b2,
                sorted_token_idx,
                sorted_expert_ids,
                offs_i32,
                inv_map,
                counts,
                owner.hidden_dim,
                wire_hidden,
                owner._gptoss_alpha,
                owner._gptoss_limit,
                output_dtype,
                quack_mode,
            )

        with owner._perf("ep.combine"):
            combine_w = recv_topk_weights.to(dtype=torch.float32).contiguous()
            combined = dispatcher.backend.combine_forward(expert_out.contiguous(), combine_w, handle)
        del expert_out

        ctx.owner = owner
        ctx.handle = handle
        ctx.input_dtype = flat_x.dtype
        ctx.weights_dtype = weights.dtype
        ctx.recv_weights_shape = recv_topk_weights.shape
        ctx.output_dtype = output_dtype
        ctx.quack_mode = quack_mode
        ctx.keep_wire = keep_wire
        ctx.wire_hidden = wire_hidden
        ctx.has_empty = has_empty
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.save_for_backward(
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
            dest,
        )
        return combined

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor):
        (
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
            dest,
        ) = ctx.saved_tensors
        owner = ctx.owner
        backend = owner.dispatcher.backend
        need = ctx.needs_input_grad

        # Step 0: combine_backward (DeepEP dispatch reusing cached handle, do_cpu_sync=False).
        grad_out = backend.combine_backward(grad_combined.contiguous(), ctx.handle, keep_wire_width=ctx.keep_wire)
        if grad_out.dtype != ctx.output_dtype:
            grad_out = grad_out.to(ctx.output_dtype)

        # Steps B1-B4: compute dX_recv, d_sorted_weights, dH, A', d_b1, d_b2 FIRST.
        need_dx = need[0]
        need_ds = need[2]
        dx_recv, grad_sw, dh, a_prime, db1, db2 = _sonic_expert_backward_dx_and_db(
            grad_out,
            recv_x,
            gate_up,
            sorted_weights,
            w1,
            w2,
            b1,
            b2,
            sorted_token_idx,
            sorted_expert_ids,
            offs_i32,
            cu_offs,
            lpt_perm,
            a_idx_i32,
            inv_map,
            hidden_dim=owner.hidden_dim,
            wire_hidden=ctx.wire_hidden,
            alpha=owner._gptoss_alpha,
            limit=owner._gptoss_limit,
            output_dtype=ctx.output_dtype,
            quack_mode=ctx.quack_mode,
            need_dx=True,  # DeepEP collective requires a valid tensor on every rank
            need_ds=need_ds,
            need_db1=ctx.has_b1 and need[5],
            need_db2=ctx.has_b2 and need[6],
        )

        grad_recv_w = None
        if need_ds and grad_sw is not None:
            # Direct gather via _place_kernel's dest index (identical to _CountingSort.backward, zero nested autograd).
            grad_recv_w = (
                F.pad(grad_sw.to(torch.float32), (0, 1))
                .gather(0, dest.long())
                .view(ctx.recv_weights_shape)
                .contiguous()
            )

        # Step B5: launch 22-SM async DeepEP dispatch_backward FIRST, then run 110-SM deferred dW2 + dW1 SECOND!
        dx_contig = dx_recv.contiguous()
        grad_x, grad_w, overlap_evt = backend.dispatch_backward_async(dx_contig, grad_recv_w, ctx.handle)
        try:
            dw1, dw2 = _sonic_expert_backward_dw(
                grad_out,
                recv_x,
                dh,
                a_prime,
                offs_i32,
                cu_offs,
                a_idx_i32,
                hidden_dim=owner.hidden_dim,
                output_dtype=ctx.output_dtype,
                w1_dtype=w1.dtype,
                w2_dtype=w2.dtype,
                has_empty=ctx.has_empty,
                quack_mode=ctx.quack_mode,
                need_dw1=need[3],
                need_dw2=need[4],
            )
            _record_layer_expert_norm_sq(owner, w1, w2, b1, b2, dw1, dw2, db1, db2)
        finally:
            if overlap_evt is not None:
                overlap_evt.current_stream_wait(release_handle=True)

        if grad_x.dtype != ctx.input_dtype:
            grad_x = grad_x.to(ctx.input_dtype)
        if grad_w is not None and grad_w.dtype != ctx.weights_dtype:
            grad_w = grad_w.to(ctx.weights_dtype)

        return (
            grad_x if need_dx else None,
            None,
            grad_w if need_ds else None,
            dw1,
            dw2,
            db1,
            db2,
            None,
            None,
            None,
        )


def warm_gptoss_sonic_kernels(
    num_tokens: int,
    num_experts: int,
    hidden: int,
    wire_hidden: int,
    intermediate: int,
    top_k: int,
    *,
    has_gate_up_bias: bool,
    has_down_bias: bool,
    alpha: float,
    limit: float,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
) -> str:
    """Pre-compile QuACK SM90 + SonicMoE Triton adjoint kernels before the first DeepEP barrier."""
    if device.type != "cuda":
        return "grouped_mm"
    mode = resolve_quack_mode(device, dtype)
    b_dtype = dtype if bias_dtype is None else bias_dtype
    rows_per_expert = max(1, (num_tokens + num_experts - 1) // max(num_experts, 1))
    rows = rows_per_expert * num_experts
    sorted_token_idx = torch.arange(rows, device=device) % max(num_tokens, 1)
    inv_map = torch.full((num_tokens, top_k), rows, dtype=torch.long, device=device)
    if num_tokens > 0 and top_k > 0:
        inv_map[:, 0] = torch.arange(num_tokens, device=device)
    eids = torch.arange(rows, device=device) // rows_per_expert
    offs = (torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * rows_per_expert).to(torch.int32)
    counts = tuple([rows_per_expert] * num_experts)

    recv_x = torch.zeros((num_tokens, wire_hidden), device=device, dtype=dtype, requires_grad=True)
    sw = torch.zeros((rows,), device=device, dtype=torch.float32, requires_grad=True)
    w1 = torch.zeros((num_experts, hidden, 2 * intermediate), device=device, dtype=dtype, requires_grad=True)
    w2 = torch.zeros((num_experts, intermediate, hidden), device=device, dtype=dtype, requires_grad=True)
    b1 = (
        torch.zeros((num_experts, 2 * intermediate), device=device, dtype=b_dtype, requires_grad=True)
        if has_gate_up_bias
        else None
    )
    b2 = (
        torch.zeros((num_experts, hidden), device=device, dtype=b_dtype, requires_grad=True) if has_down_bias else None
    )
    out = GptOssSonicExpertFFN.apply(
        recv_x,
        sw,
        w1,
        w2,
        b1,
        b2,
        sorted_token_idx,
        eids,
        offs,
        inv_map,
        counts,
        hidden,
        alpha,
        limit,
        dtype,
        mode,
        None,
    )
    grad_inputs = [t for t in (recv_x, sw, w1, w2, b1, b2) if t is not None]
    torch.autograd.grad(out.sum(), grad_inputs)

    # Also pre-compile fp32 split-partial variants used when n_rows > _SEG_SPLIT_THRESHOLD.
    if triton is not None:
        if has_down_bias and hidden <= _FUSED_UNPERM_DBIAS_MAX_HIDDEN:
            block_h = max(128, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 2048 else 4
            go_d = torch.zeros((num_tokens, wire_hidden), device=device, dtype=dtype)
            b2_d = torch.zeros((num_experts, hidden), device=device, dtype=b_dtype)
            ds_d = torch.empty((rows,), device=device, dtype=torch.float32)
            p_db2 = torch.empty((1, num_experts, hidden), device=device, dtype=torch.float32)
            _sonic_db2_and_ds_bias_kernel[(num_experts, 1)](
                go_d,
                b2_d,
                offs,
                sw.detach(),
                sorted_token_idx,
                ds_d,
                p_db2,
                num_experts,
                hidden,
                go_d.stride(0),
                1,
                WRITE_DB2=True,
                WRITE_DS_BIAS=True,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        if has_gate_up_bias:
            n_tiles = triton.cdiv(intermediate, _SONIC_BLOCK_W)
            gu_d = torch.zeros((rows, 2 * intermediate), device=device, dtype=dtype)
            b1_d = torch.zeros((num_experts, 2 * intermediate), device=device, dtype=b_dtype)
            da_d = torch.zeros((rows, intermediate), device=device, dtype=dtype)
            dh_d = torch.empty_like(gu_d)
            ap_d = torch.empty_like(da_d)
            p_ds = torch.empty((n_tiles, rows), device=device, dtype=torch.float32)
            p_db1 = torch.empty((1, num_experts, 2 * intermediate), device=device, dtype=torch.float32).view(
                num_experts, 2 * intermediate
            )
            _sonic_dglu_ds_aprime_db1_kernel[(num_experts, n_tiles, 1)](
                gu_d[:, :intermediate],
                gu_d[:, intermediate:],
                b1_d[:, :intermediate],
                b1_d[:, intermediate:],
                offs,
                da_d,
                sw.detach(),
                dh_d[:, :intermediate],
                dh_d[:, intermediate:],
                ap_d,
                p_ds,
                p_db1[:, :intermediate],
                p_db1[:, intermediate:],
                rows,
                num_experts,
                intermediate,
                gu_d.stride(0),
                gu_d.stride(0),
                b1_d.stride(0),
                b1_d.stride(0),
                dh_d.stride(0),
                dh_d.stride(0),
                p_db1.stride(0),
                p_db1.stride(0),
                alpha,
                limit,
                1,
                HAS_BIAS=True,
                WRITE_DB1=True,
                WRITE_DS=True,
                CAST_BF16=(dtype == torch.bfloat16 and b_dtype == torch.bfloat16),
                BLOCK_W=_SONIC_BLOCK_W,
                num_warps=_SONIC_NUM_WARPS,
            )
    return mode
