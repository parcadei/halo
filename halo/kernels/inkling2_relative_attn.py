"""Fused batched Triton FlashAttention-2 with coalesced reversed-distance relative position bias and online attention
sinks for Inkling 2: uses Tensor-Core cuBLAS for ``R @ P_rev`` (chunked along ``Q`` when above 1 GiB so long contexts
never OOM), reads ``bias_rev`` with unit stride along keys, takes strided ``[B, H, Q, D]`` views with zero copies, and
runs atomic-free bitwise-deterministic ``dQ``/``dR``/``dP``/``dK``/``dV`` backward passes."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

FUSED_REL_ATTN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DISTANT_FA_DTYPES = (torch.bfloat16, torch.float16)
REL_BIAS_DIM = 16
MAX_REL_EXTENT = 1024
SUPPORTED_REL_ATTN_HEAD_DIMS = (64, 128)
# Above 1 GiB of materialized [B, S, H, E] bias, chunk along Q into <= 512 MiB slices so long contexts never OOM.
_MAX_SINGLE_CHUNK_BIAS_BYTES = 1024 * 1024 * 1024
_TARGET_CHUNK_BIAS_BYTES = 512 * 1024 * 1024
# Minimum free VRAM headroom before caching recompute bias_rev for its immediate backward.
_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES = 8 << 30
_RECOMPUTE_BIAS_HEADROOM_FRACTION = 0.12
_BOUNDS_CACHE_ATTR = "_inkling2_relative_attn_bounds"
_DISTANT_PLAN_CACHE_ATTR = "_inkling2_relative_attn_distant_plan"
_DOCUMENT_STARTS_ATTR = "_inkling2_relative_attn_document_starts"
_RESTARTS_ATTR = "_inkling2_restarts"
_VALID_K_CACHE_ATTR = "_inkling2_relative_attn_valid_k"
_DISTANT_FA_ENV = "HALO_INKLING2_DISTANT_FA"
_CUTE_REL_ATTN_ENV = "HALO_INKLING2_CUTE_REL_ATTN"
_REL_ATTN_ALIGNED_BIAS_ENV = "HALO_INKLING2_REL_ATTN_ALIGNED_BIAS"
_REL_ATTN_BENCH_ENV = "HALO_INKLING2_REL_ATTN_BENCH"
_REL_ATTN_AUTO_ENV = "HALO_INKLING2_REL_ATTN_AUTO"
_REL_ATTN_SPLIT_Q_ENV = "HALO_INKLING2_REL_ATTN_SPLIT_Q"
_REL_ATTN_TMA_ENV = "HALO_INKLING2_REL_ATTN_TMA"
_TOEPLITZ_ONCHIP_ENV = "HALO_INKLING2_TOEPLITZ_ONCHIP"
_FA_DETERMINISTIC_ENV = "FLASH_ATTENTION_DETERMINISTIC"
_sm_cap_by_device: dict[int, tuple[int, int]] = {}
_total_mem_by_device: dict[int, int] = {}
_distant_flash_backend_cache: dict[tuple[int, torch.dtype], _DistantFlashBackend | None] = {}
_distant_flash_logged: set[tuple[int, torch.dtype]] = set()
_cute_local_backend_cache: dict[tuple[int, torch.dtype, int], _CuteLocalRelAttnBackend | None] = {}
_cute_local_backend_logged: set[tuple[int, torch.dtype, int]] = set()
_CUTE_REL_ATTN_PARITY_ATOL = 2e-2
_rel_attn_profile_cache: dict[tuple[int, torch.dtype, int], _RelAttnProfile] = {}
_rel_attn_profile_logged: set[tuple[int, torch.dtype, int]] = set()
# Optional callback registered by TapeSAC to subtract ephemeral recompute bias cache bytes during calibration.
_RECOMPUTE_EPHEMERAL_OBSERVER: Callable[[int], None] | None = None


@dataclass(frozen=True)
class _RelAttnProfile:
    """Relative-attention tile configs, TMA/warp-spec, split-Q GQA backward, and bias
    layout for ``(device, dtype, head_dim)``."""

    fwd_cfg: tuple[int, int, int, int]
    dq_cfg: tuple[int, int, int, int]
    dk_cfg: tuple[int, int, int, int]
    use_aligned_bias: bool = False
    use_tma_fwd: bool = False
    use_warp_spec_fwd: bool = False
    use_tma_dq: bool = False
    use_split_q_dkdv: bool = False
    use_tma_dkdv: bool = False
    dk_split_cfg: tuple[int, int, int, int] = (64, 64, 4, 3)


_TMA_ALLOCATOR_INSTALLED = False


def _tma_alloc_fn(size: int, alignment: int, _stream: int | None) -> torch.Tensor:
    del alignment
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_triton_tma_allocator() -> bool:
    """Install a lightweight PyTorch CUDA scratch allocator in the current ContextVar/thread.

    Triton 3.x stores its runtime scratch allocator in a ``contextvars.ContextVar``, so PyTorch's
    autograd backward thread starts with ``NullAllocator`` even after ``forward()`` installed one
    on the main thread. Calling ``triton.set_allocator`` unconditionally (~30 ns) guarantees every
    thread/context has a live allocator before any TMA/global-scratch kernel launch.
    """
    global _TMA_ALLOCATOR_INSTALLED
    if triton is None or tl is None:
        return False
    set_alloc = getattr(triton, "set_allocator", None)
    if set_alloc is None:
        return False
    set_alloc(_tma_alloc_fn)
    _TMA_ALLOCATOR_INSTALLED = True
    return hasattr(tl, "make_tensor_descriptor")


def _tensor_supports_tma_2d(tensor: torch.Tensor, b_dim: int, h_dim: int, s_dim: int) -> bool:
    """Verify strict 16-byte pointer, head-dim, and non-contiguous stride alignment required by SM90+ 2D TMA."""
    if not tensor.is_cuda or tensor.stride(-1) != 1 or tensor.numel() == 0:
        return False
    align_elems = max(1, 16 // max(1, tensor.element_size()))
    if tensor.data_ptr() % 16 != 0 or tensor.shape[-1] % align_elems != 0:
        return False
    if tensor.stride(s_dim) % align_elems != 0:
        return False
    return all(not (tensor.shape[dim] > 1 and tensor.stride(dim) % align_elems != 0) for dim in (b_dim, h_dim))


def set_recompute_ephemeral_observer(observer: Callable[[int], None] | None) -> None:
    """Register a lightweight observer notified when recompute attaches an ephemeral ``bias_rev`` cache."""
    global _RECOMPUTE_EPHEMERAL_OBSERVER
    _RECOMPUTE_EPHEMERAL_OBSERVER = observer


_LOG2E = tl.constexpr(1.4426950408889634) if triton is not None else 1.4426950408889634
_LN2 = tl.constexpr(0.6931471805599453) if triton is not None else 0.6931471805599453


@dataclass(frozen=True)
class _DistantFlashBackend:
    """Verified low-level FlashAttention forward/backward pair accepting standard BSHD dense or THD varlen tensors
    with natural-log ``softmax_lse`` and global-LSE backward support."""

    name: str
    forward_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    backward_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class _CuteLocalRelAttnBackend:
    """Parity- and latency-verified CuTeDSL SM90+ local-window relative-bias backend using ``flash_attn.cute``
    ``score_mod`` + ``aux_tensors`` and fused per-token sink rescaling."""

    name: str
    forward_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    supports_bwd: bool = False
    backward_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None


def _cute_rel_attn_enabled() -> bool:
    """Opt-out switch for live-probed CuTeDSL SM90+ local-window relative attention."""
    return env_str(_CUTE_REL_ATTN_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _toeplitz_onchip_enabled() -> bool:
    """Opt-in switch for rank-16 Toeplitz on-chip ``R @ P_rev`` contraction (eliminates ``bias_rev`` HBM)."""
    return env_flag(_TOEPLITZ_ONCHIP_ENV, default=False)


def _apply_token_sink_fwd_ref(
    out_nosink: torch.Tensor,
    lse_nosink: torch.Tensor,
    sinks_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32/fp64 per-token attention-sink rescale: combines ``(O_nosink, LSE_nosink)`` with per-token sink
    logits ``sinks_3d`` ``[B, H_q, S]`` via ``alpha = sigmoid(LSE_nosink - sink)``, ``O_tot = alpha * O_nosink``,
    ``LSE_tot = logaddexp(LSE_nosink, sink)``."""
    b_size, seq_len, h_q, _ = out_nosink.shape
    compute_dtype = torch.promote_types(out_nosink.dtype, torch.float32)
    l_ns = lse_nosink.view(b_size, h_q, seq_len).to(compute_dtype)
    s_val = sinks_3d.to(compute_dtype)
    # Handle l_ns == -inf cleanly: alpha = 0, lse_tot = s_val.
    alpha = torch.where(torch.isfinite(l_ns), torch.sigmoid(l_ns - s_val), torch.zeros_like(l_ns))
    l_tot = torch.logaddexp(l_ns, s_val)
    o_tot = (out_nosink.to(compute_dtype) * alpha.transpose(1, 2).unsqueeze(-1)).to(out_nosink.dtype)
    return o_tot, l_tot.reshape(b_size * h_q, seq_len).to(torch.float32)


@dataclass(frozen=True)
class _DistantDocPlan:
    """Memoized per-forward partition plan for distant causal attention pairs ``(q, k)`` with ``q - k >= extent``."""

    mode: str
    q_idx: torch.Tensor | None
    kv_idx: torch.Tensor | None
    cu_seqlens: torch.Tensor | None
    max_seqlen: int
    total_dist: int


_EMPTY_DISTANT_PLAN = _DistantDocPlan("none", None, None, None, 0, 0)


def inkling2_full_attention_graphs_enabled() -> bool:
    return env_flag("HALO_INKLING2_FULL_ATTENTION_GRAPHS", default=False)


def inkling2_position_cache_version(position_ids: torch.Tensor) -> int | None:
    """Return the mutation version when position metadata can be cached."""
    # Inference results must not enter caches later consumed by autograd.
    if (
        torch.is_inference_mode_enabled()
        or position_ids.is_inference()
        or getattr(position_ids, "_halo_graph_force_pos", False)
    ):
        return None
    return position_ids._version


def get_inkling2_position_restarts(position_ids: torch.Tensor) -> bool | None:
    """Read the restart flag only if it describes the current positions."""
    version = inkling2_position_cache_version(position_ids)
    entry = getattr(position_ids, _RESTARTS_ATTR, None)
    if version is not None and isinstance(entry, tuple) and entry[0] == version:
        return entry[1]
    return None


def cache_inkling2_position_restarts(position_ids: torch.Tensor, restarts: bool) -> None:
    """Store a restart flag for the current positions if cacheable."""
    version = inkling2_position_cache_version(position_ids)
    if version is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(position_ids, _RESTARTS_ATTR, (version, restarts))


def _position_cache(position_ids: torch.Tensor, attr: str, version: int | None) -> dict:
    if version is None:
        return {}
    entry = getattr(position_ids, attr, None)
    if entry is None or entry[0] != version:
        entry = (version, {})
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(position_ids, attr, entry)
    return entry[1]


def _cached_document_starts(position_ids: torch.Tensor, version: int | None) -> tuple[tuple[int, ...], ...] | None:
    entry = getattr(position_ids, _DOCUMENT_STARTS_ATTR, None)
    if version is not None and entry is not None and entry[0] == version:
        return entry[1]
    return None


def cache_inkling2_document_starts(position_ids: torch.Tensor, restart_flags: list[bool]) -> None:
    """Store the host restart indices from the batch metadata transfer."""
    version = inkling2_position_cache_version(position_ids)
    if version is None:
        return
    width = position_ids.shape[-1] - 1
    starts = ((),) * position_ids.shape[0]
    if width > 0:
        starts = tuple(
            tuple(i + 1 for i, restart in enumerate(restart_flags[start : start + width]) if restart)
            for start in range(0, len(restart_flags), width)
        )
    cache_inkling2_position_restarts(position_ids, any(starts))
    setattr(position_ids, _DOCUMENT_STARTS_ATTR, (version, starts))


def _distant_doc_plan(
    position_ids: torch.Tensor,
    extent: int,
    batch: int,
    seq_len: int,
) -> _DistantDocPlan:
    """Derive and cache the distant-prefix plan for ``position_ids`` matching :func:`_document_bounds`."""
    if batch == 0 or seq_len <= extent:
        return _EMPTY_DISTANT_PLAN
    version = inkling2_position_cache_version(position_ids)
    cache = _position_cache(position_ids, _DISTANT_PLAN_CACHE_ATTR, version)
    key = (extent, batch, seq_len)
    cached = cache.get(key)
    if cached is not None:
        return cached

    device = position_ids.device
    starts = _cached_document_starts(position_ids, version)
    if (starts is not None and not any(starts)) or (
        starts is None and get_inkling2_position_restarts(position_ids) is False
    ):
        plan = _DistantDocPlan("dense", None, None, None, seq_len - extent, batch * (seq_len - extent))
        cache[key] = plan
        return plan
    if starts is None:
        reset_mask = position_ids.expand(batch, seq_len)[:, 1:] == 0
        if not bool(reset_mask.any().item()):
            cache_inkling2_position_restarts(position_ids, False)
            plan = _DistantDocPlan("dense", None, None, None, seq_len - extent, batch * (seq_len - extent))
            cache[key] = plan
            return plan
        starts = tuple(tuple(i + 1 for i in reset_row.nonzero().flatten().tolist()) for reset_row in reset_mask)
        non_blocking = False
    else:
        non_blocking = True
        if len(starts) == 1:
            starts = starts * batch

    q_parts: list[torch.Tensor] = []
    kv_parts: list[torch.Tensor] = []
    cu_list = [0]
    max_dist = 0
    for b, row_starts in enumerate(starts):
        boundaries = (0, *row_starts, seq_len)
        row_offset = b * seq_len
        for doc_start, doc_end in zip(boundaries[:-1], boundaries[1:], strict=True):
            doc_len = doc_end - doc_start
            if doc_len <= extent:
                continue
            d_len = doc_len - extent
            q_parts.append(torch.arange(row_offset + doc_start + extent, row_offset + doc_end, dtype=torch.int64))
            kv_parts.append(torch.arange(row_offset + doc_start, row_offset + doc_end - extent, dtype=torch.int64))
            cu_list.append(cu_list[-1] + d_len)
            max_dist = max(max_dist, d_len)

    if not q_parts:
        plan = _DistantDocPlan("none", None, None, None, 0, 0)
    else:
        q_idx = torch.cat(q_parts).to(device=device, non_blocking=non_blocking)
        kv_idx = torch.cat(kv_parts).to(device=device, non_blocking=non_blocking)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32).to(device=device, non_blocking=non_blocking)
        plan = _DistantDocPlan("varlen", q_idx, kv_idx, cu_seqlens, max_dist, int(cu_list[-1]))
    cache[key] = plan
    return plan


def _merge_distant_local_fwd_ref(
    o_tot: torch.Tensor,
    lse_tot: torch.Tensor,
    o_dist: torch.Tensor,
    lse_dist: torch.Tensor,
    *,
    extent: int,
    q_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32/fp64 LogSumExp merge of disjoint local ``(o_tot, lse_tot)`` and distant ``(o_dist, lse_dist)``."""
    b_size, seq_len, h_q, head_dim = o_tot.shape
    compute_dtype = torch.promote_types(o_tot.dtype, torch.float32)
    out = o_tot.clone()
    lse = lse_tot.clone()
    if q_idx is None:
        l_loc = lse.view(b_size, h_q, seq_len)[:, :, extent:].to(compute_dtype)
        l_dst = lse_dist.to(compute_dtype)
        l_max = torch.maximum(l_loc, l_dst)
        l_merged = l_max + torch.log1p(torch.exp(-torch.abs(l_loc - l_dst)))
        w_dist = torch.sigmoid(l_dst - l_loc).transpose(1, 2).unsqueeze(-1)
        o_loc = out[:, extent:].to(compute_dtype)
        o_merged = o_loc + w_dist * (o_dist.to(compute_dtype) - o_loc)
        out[:, extent:] = o_merged.to(out.dtype)
        lse.view(b_size, h_q, seq_len)[:, :, extent:] = l_merged.to(lse.dtype)
        return out, lse

    b_idx = q_idx // seq_len
    s_idx = q_idx % seq_len
    lse_3d = lse.view(b_size, h_q, seq_len)
    l_loc = lse_3d[b_idx, :, s_idx].transpose(0, 1).to(compute_dtype)
    l_dst = lse_dist.to(compute_dtype)
    l_max = torch.maximum(l_loc, l_dst)
    l_merged = l_max + torch.log1p(torch.exp(-torch.abs(l_loc - l_dst)))
    w_dist = torch.sigmoid(l_dst - l_loc).transpose(0, 1).unsqueeze(-1)
    out_flat = out.view(b_size * seq_len, h_q, head_dim)
    o_loc = out_flat.index_select(0, q_idx).to(compute_dtype)
    o_merged = o_loc + w_dist * (o_dist.to(compute_dtype) - o_loc)
    out_flat.index_copy_(0, q_idx, o_merged.to(out.dtype))
    lse_3d[b_idx, :, s_idx] = l_merged.transpose(0, 1).to(lse.dtype)
    return out, lse


def _make_fa4_backend() -> _DistantFlashBackend | None:
    try:
        ensure_fa4_kernel_cache_env()
        mod = importlib.import_module("flash_attn.cute.interface")
    except Exception:
        return None
    fwd = getattr(mod, "_flash_attn_fwd", None)
    bwd = getattr(mod, "_flash_attn_bwd", None)
    if fwd is None or bwd is None:
        return None

    def _fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
        res = fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=True,
            return_lse=True,
        )
        return res[0], res[1]

    def _bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        *,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        deterministic,
    ):
        res = bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            softmax_scale=softmax_scale,
            causal=True,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            deterministic=deterministic,
            dq=dq,
            dk=dk,
            dv=dv,
        )
        return res[0], res[1], res[2]

    return _DistantFlashBackend("flash_attention_4", _fwd, _bwd)


def _op_param_names(fn: Callable[..., object]) -> set[str]:
    """Extract real parameter names across PyTorch ``CustomOpDef``, ``OpOverloadPacket``, ``OpOverload``, and plain
    Python callables (where ``inspect.signature`` on a custom op only sees ``*args, **kwargs``)."""
    for cand in (
        getattr(fn, "_schema", None),
        getattr(getattr(fn, "_opoverload", None), "_schema", None),
        getattr(getattr(fn, "default", None), "_schema", None),
    ):
        args = getattr(cand, "arguments", None)
        if args is not None:
            return {a.name for a in args}
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def _make_fa3_backend() -> _DistantFlashBackend | None:
    mod = None
    for module_name in ("flash_attn_interface", "flash_attn_3.flash_attn_interface", "flash_attn_3"):
        try:
            cand = importlib.import_module(module_name)
        except Exception:
            continue
        if getattr(cand, "_flash_attn_forward", None) is not None and (
            getattr(cand, "_flash_attn_backward", None) is not None
        ):
            mod = cand
            break
    if mod is None:
        return None
    fwd = mod._flash_attn_forward
    bwd = mod._flash_attn_backward
    fwd_params = _op_param_names(fwd)
    bwd_params = _op_param_names(bwd)
    fwd_causal_kw = "is_causal" if ("is_causal" in fwd_params and "causal" not in fwd_params) else "causal"
    bwd_causal_kw = "is_causal" if ("is_causal" in bwd_params or "causal" not in bwd_params) else "causal"
    has_det = "deterministic" in bwd_params

    def _fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
        res = fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            **{fwd_causal_kw: True},
        )
        return res[0], res[1]

    def _bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        *,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        deterministic,
    ):
        kwargs = {
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
            "dq": dq,
            "dk": dk,
            "dv": dv,
            "softmax_scale": softmax_scale,
            bwd_causal_kw: True,
        }
        if has_det:
            kwargs["deterministic"] = deterministic
        bwd(dout, q, k, v, out, lse, **kwargs)
        return dq, dk, dv

    return _DistantFlashBackend("flash_attention_3", _fwd, _bwd)


def _make_fa2_backend() -> _DistantFlashBackend | None:
    try:
        mod = importlib.import_module("flash_attn.flash_attn_interface")
    except Exception:
        return None
    fwd_dense = getattr(mod, "_wrapped_flash_attn_forward", None) or getattr(mod, "_flash_attn_forward", None)
    bwd_dense = getattr(mod, "_wrapped_flash_attn_backward", None) or getattr(mod, "_flash_attn_backward", None)
    fwd_varlen = getattr(mod, "_wrapped_flash_attn_varlen_forward", None) or getattr(
        mod, "_flash_attn_varlen_forward", None
    )
    bwd_varlen = getattr(mod, "_wrapped_flash_attn_varlen_backward", None) or getattr(
        mod, "_flash_attn_varlen_backward", None
    )
    if None in (fwd_dense, bwd_dense, fwd_varlen, bwd_varlen):
        return None

    def _fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
        if cu_seqlens_q is None:
            res = fwd_dense(q, k, v, 0.0, softmax_scale, True, -1, -1, 0.0, None, False)
        else:
            res = fwd_varlen(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                0.0,
                softmax_scale,
                True,
                -1,
                -1,
                0.0,
                None,
                False,
            )
        return res[0], res[1]

    def _bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        *,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        deterministic,
    ):
        if cu_seqlens_q is None:
            bwd_dense(dout, q, k, v, out, lse, dq, dk, dv, 0.0, softmax_scale, True, -1, -1, 0.0, None, deterministic)
        else:
            bwd_varlen(
                dout,
                q,
                k,
                v,
                out,
                lse,
                dq,
                dk,
                dv,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                0.0,
                softmax_scale,
                True,
                -1,
                -1,
                0.0,
                None,
                deterministic,
            )
        return dq, dk, dv

    return _DistantFlashBackend("flash_attention_2", _fwd, _bwd)


def _probe_distant_flash_backend(
    backend: _DistantFlashBackend,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Live dense + varlen forward/backward numerical parity check proving ``backend`` returns natural-log
    ``softmax_lse`` and accepts merged global ``(O_tot, LSE_tot)`` in backward."""
    tol = 2.5e-2 if dtype == torch.bfloat16 else 8e-3
    gen = torch.Generator(device="cpu").manual_seed(17)
    scale = 64.0**-0.5
    extent = 32
    h_q, h_kv, head_dim = 4, 2, 64
    cases = (
        (2, 64, torch.arange(64, dtype=torch.long).unsqueeze(0).expand(2, -1)),
        (1, 96, torch.cat([torch.arange(16), torch.arange(48), torch.arange(32)]).unsqueeze(0)),
    )
    try:
        # First invocation may happen inside reentrant checkpointing (no_grad) or non-reentrant saved_tensors_hooks;
        # enable grad with identity saved-tensor hooks so the live autograd parity probe runs cleanly in all contexts.
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.amp.autocast("cuda", enabled=False),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            for case_idx, (b_size, seq_len, pos_cpu) in enumerate(cases):
                q_cpu = torch.randn((b_size, h_q, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.4
                k_cpu = torch.randn((b_size, h_kv, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.4
                v_cpu = torch.randn((b_size, h_kv, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.4
                r_cpu = torch.randn((b_size, seq_len, h_q, REL_BIAS_DIM), generator=gen, dtype=torch.float32) * 0.25
                p_cpu = torch.randn((REL_BIAS_DIM, extent), generator=gen, dtype=torch.float32) * 0.25
                s_cpu = torch.randn((b_size, h_q, seq_len, 1), generator=gen, dtype=torch.float32) * 0.3
                do_cpu = torch.randn((b_size, seq_len, h_q, head_dim), generator=gen, dtype=torch.float32) * 0.5

                q_ref = q_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                k_ref = k_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                v_ref = v_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                r_ref = r_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                p_ref = p_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                s_ref = s_cpu.to(device=device, dtype=dtype).float().requires_grad_(True)
                pos = pos_cpu.to(device=device)
                out_ref = eager_inkling2_relative_attention(
                    q_ref, k_ref, v_ref, r_ref, p_ref, s_ref, scale, position_ids=pos
                )
                grads_ref = torch.autograd.grad(
                    out_ref, (q_ref, k_ref, v_ref, r_ref, p_ref, s_ref), do_cpu.to(device=device, dtype=dtype).float()
                )

                q = (
                    q_cpu.to(device=device, dtype=dtype)
                    .transpose(1, 2)
                    .contiguous()
                    .transpose(1, 2)
                    .requires_grad_(True)
                )
                k = (
                    k_cpu.to(device=device, dtype=dtype)
                    .transpose(1, 2)
                    .contiguous()
                    .transpose(1, 2)
                    .requires_grad_(True)
                )
                v = (
                    v_cpu.to(device=device, dtype=dtype)
                    .transpose(1, 2)
                    .contiguous()
                    .transpose(1, 2)
                    .requires_grad_(True)
                )
                r = r_cpu.to(device=device, dtype=dtype).requires_grad_(True)
                p = p_cpu.to(device=device, dtype=dtype).requires_grad_(True)
                s = s_cpu.to(device=device, dtype=dtype).requires_grad_(True)
                plan = _distant_doc_plan(pos, extent, b_size, seq_len)
                first_local, last_local = _document_bounds(pos, extent, b_size, seq_len)
                out_got = _Inkling2DistantPrefixRelativeAttention.apply(
                    q, k, v, r, p, s, first_local, last_local, plan, backend, scale, False
                )
                grads_got = torch.autograd.grad(out_got, (q, k, v, r, p, s), do_cpu.to(device=device, dtype=dtype))
                names = ("out", "dq", "dk", "dv", "dr", "dp", "dsink")
                for name, got, ref in zip(names, (out_got, *grads_got), (out_ref, *grads_ref), strict=True):
                    if not torch.isfinite(got).all():
                        logger.warning(
                            f"Inkling 2 distant-prefix probe rejected {backend.name} on ({device}, {dtype}) "
                            f"case={case_idx}: non-finite {name}."
                        )
                        return False
                    diff = float((got.float() - ref.float()).abs().max().item())
                    if diff > tol:
                        logger.warning(
                            f"Inkling 2 distant-prefix probe rejected {backend.name} on ({device}, {dtype}) "
                            f"case={case_idx}: {name} max_abs_diff={diff:.4e} > tol={tol:.4e}."
                        )
                        return False
        return True
    except Exception as exc:
        logger.warning(
            f"Inkling 2 distant-prefix probe failed for {backend.name} on ({device}, {dtype}): "
            f"{type(exc).__name__}: {exc}"
        )
        return False


def _resolve_distant_flash_backend(device: torch.device, dtype: torch.dtype) -> _DistantFlashBackend | None:
    """Resolve and cache a live-probed FlashAttention backend for distant-prefix factorization on ``(device, dtype)``."""
    if env_str(_DISTANT_FA_ENV, "1") == "0":
        return None
    if triton is None or device.type != "cuda" or dtype not in _DISTANT_FA_DTYPES:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    if key in _distant_flash_backend_cache:
        return _distant_flash_backend_cache[key]

    major, _ = _device_capability(device)
    if major >= 10:
        builders = (_make_fa4_backend, _make_fa3_backend, _make_fa2_backend)
    elif major == 9:
        builders = (_make_fa3_backend, _make_fa2_backend)
    elif major >= 8:
        builders = (_make_fa2_backend,)
    else:
        builders = ()

    chosen: _DistantFlashBackend | None = None
    for build in builders:
        cand = build()
        if cand is not None and _probe_distant_flash_backend(cand, device, dtype):
            chosen = cand
            break

    _distant_flash_backend_cache[key] = chosen
    if key not in _distant_flash_logged:
        _distant_flash_logged.add(key)
        if chosen is not None:
            logger.info(
                f"Inkling 2 full-attention distant-prefix factorization enabled via {chosen.name} "
                f"(cuda:{dev_idx}, {dtype})."
            )
        else:
            logger.info(
                f"Inkling 2 full-attention distant-prefix factorization unavailable on (cuda:{dev_idx}, {dtype}); "
                "using fused Triton distant-prefix path."
            )
    return chosen


@dataclass(frozen=True)
class RelativePositionBiasFactors:
    """Lightweight carrier for ``relative_states @ proj`` passed from ``RelativePositionBias`` into
    ``inkling2_relative_flex_attention`` so the fused Triton kernel materializes reversed-distance bias in unit-stride
    layout (and chunks along ``Q`` on long contexts to stay OOM-free)."""

    relative_states: torch.Tensor
    proj: torch.Tensor


def supports_inkling2_relative_attn() -> bool:
    """Whether the Triton backend for fused relative-bias attention is importable."""
    return triton is not None


def is_supported_relative_attn_call(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    """Whether ``(query, key, value, relative_states, proj, sinks)`` qualify for the fused CUDA Triton kernel."""
    if triton is None or not query.is_cuda:
        return False
    if not (key.is_cuda and value.is_cuda and relative_states.is_cuda and proj.is_cuda and sinks.is_cuda):
        return False
    device = query.device
    if not (
        key.device == device
        and value.device == device
        and relative_states.device == device
        and proj.device == device
        and sinks.device == device
    ):
        return False
    if query.dtype not in FUSED_REL_ATTN_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if (
        relative_states.dtype not in FUSED_REL_ATTN_DTYPES
        or proj.dtype not in FUSED_REL_ATTN_DTYPES
        or sinks.dtype not in FUSED_REL_ATTN_DTYPES
    ):
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or relative_states.ndim != 4 or proj.ndim != 2:
        return False
    b_size, h_q, q_len, head_dim = query.shape
    if key.shape[0] != b_size or value.shape[0] != b_size or key.shape[2] != q_len or value.shape[2] != q_len:
        return False
    if key.shape[3] != head_dim or value.shape[3] != head_dim or key.shape[1] != value.shape[1]:
        return False
    if head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS:
        return False
    if key.shape[1] <= 0 or h_q % key.shape[1] != 0:
        return False
    if relative_states.shape != (b_size, q_len, h_q, REL_BIAS_DIM):
        return False
    if proj.shape[0] != REL_BIAS_DIM or not (1 <= proj.shape[1] <= MAX_REL_EXTENT):
        return False
    return sinks.shape == (b_size, h_q, q_len, 1)


def _device_capability(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _sm_cap_by_device.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _sm_cap_by_device[idx] = cap
    return cap


def _device_total_memory(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _total_mem_by_device.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _total_mem_by_device[idx] = total
    return total


def _has_recompute_bias_headroom(device: torch.device, bias_nbytes: int) -> bool:
    """Host-only allocator check (no CUDA sync) guarding the single-layer recompute-to-backward ``bias_rev`` cache."""
    total_mem = _device_total_memory(device)
    headroom = max(_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES, int(total_mem * _RECOMPUTE_BIAS_HEADROOM_FRACTION))
    return torch.cuda.memory_allocated(device) + bias_nbytes + headroom < total_mem


def _q_chunk_size(b_size: int, seq_len: int, h_q: int, extent: int, elem_size: int, align: int) -> int:
    """Return ``seq_len`` when ``bias_rev`` fits in ``_MAX_SINGLE_CHUNK_BIAS_BYTES``, else a tile-aligned chunk size
    keeping each ``bias_rev`` slice under ``_TARGET_CHUNK_BIAS_BYTES``."""
    row_bytes = b_size * h_q * extent * elem_size
    if row_bytes <= 0 or row_bytes * seq_len <= _MAX_SINGLE_CHUNK_BIAS_BYTES:
        return seq_len
    raw = max(align, _TARGET_CHUNK_BIAS_BYTES // row_bytes)
    aligned = max(align, (raw // align) * align)
    return min(seq_len, aligned)


def _document_bounds(
    position_ids: torch.Tensor,
    window: int | None,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int32 ``[B, S]`` document/window bounds for the current positions."""
    version = inkling2_position_cache_version(position_ids)
    cache = _position_cache(position_ids, _BOUNDS_CACHE_ATTR, version)
    key = (window, batch, length)
    cached = cache.get(key)
    if cached is not None:
        return cached

    device = position_ids.device
    pos = position_ids.expand(batch, -1)
    index = torch.arange(length, device=device, dtype=torch.int32)
    first_key = torch.where(pos == 0, index, 0).cummax(dim=-1).values

    # A token ends its document at the end of the row or immediately before a position-0 restart.
    is_end = torch.ones((batch, length), device=device, dtype=torch.bool)
    if length > 1:
        is_end[:, :-1] = pos[:, 1:] == 0
    end_marker = torch.where(is_end, index.unsqueeze(0), length)
    last_query = end_marker.flip(-1).cummin(dim=-1).values.flip(-1)

    if window is not None:
        first_key = torch.maximum(first_key, index - (window - 1))
        last_query = torch.minimum(last_query, (index + (window - 1)).clamp(max=max(length - 1, 0)))

    result = (first_key.contiguous(), last_query.contiguous())
    cache[key] = result
    return result


def _cached_valid_k(attention_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """Cache contiguous int8 padding mask on ``attention_mask`` so every layer shares one conversion."""
    if attention_mask is None:
        return None
    cached = getattr(attention_mask, _VALID_K_CACHE_ATTR, None)
    if cached is not None and cached.device == device:
        return cached
    valid_k = attention_mask.bool().to(device=device, dtype=torch.int8).contiguous()
    with contextlib.suppress(AttributeError, RuntimeError):
        setattr(attention_mask, _VALID_K_CACHE_ATTR, valid_k)
    return valid_k


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


_P_REV_CACHE_ATTR = "_inkling2_p_rev_cache"
_P_SHIFTED_CACHE_ATTR = "_inkling2_p_shifted_cache"


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _cached_p_rev(proj: torch.Tensor, bias_dtype: torch.dtype) -> torch.Tensor:
    """Return detached contiguous reversed ``proj.flip(-1).to(bias_dtype)``, cached on ``proj`` keyed by
    ``(bias_dtype, device, data_ptr, _version, shape)`` so frozen or same-step weights skip flip+cast launches
    (bypassed for trainable ``proj`` during CUDA graph capture so optimizer updates stay live)."""
    bypass = bool(proj.requires_grad and proj.is_cuda and _is_cuda_graph_capturing())
    key = (bias_dtype, proj.device, proj.data_ptr(), proj._version, proj.shape)
    if not bypass:
        cached = getattr(proj, _P_REV_CACHE_ATTR, None)
        if cached is not None and cached[0] == key:
            return cached[1]
    with torch.no_grad():
        p_rev = proj.detach().flip(-1).to(bias_dtype).contiguous()
    if not bypass:
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(proj, _P_REV_CACHE_ATTR, (key, p_rev))
    return p_rev


def _cached_p_shifted(p_rev: torch.Tensor) -> torch.Tensor:
    """Return cached 8-residue shifted projection ``[8, D_rel, E + 8]`` where slice ``r`` holds ``p_rev`` shifted right
    by ``(r + 1) & 7`` columns with exact zero padding, enabling 16-byte-aligned 128-bit bias loads/stores."""
    bypass = bool(p_rev.is_cuda and _is_cuda_graph_capturing())
    key = (p_rev.dtype, p_rev.device, p_rev.data_ptr(), p_rev._version, p_rev.shape)
    if not bypass:
        cached = getattr(p_rev, _P_SHIFTED_CACHE_ATTR, None)
        if cached is not None and cached[0] == key:
            return cached[1]
    d_rel, extent = p_rev.shape
    with torch.no_grad():
        p_shifted = torch.zeros((8, d_rel, extent + 8), device=p_rev.device, dtype=p_rev.dtype)
        for r in range(8):
            shift = (r + 1) & 7
            p_shifted[r, :, shift : shift + extent] = p_rev
    if not bypass:
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(p_rev, _P_SHIFTED_CACHE_ATTR, (key, p_shifted))
    return p_shifted


def _materialize_bias_rev_chunk(
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    q_lo: int,
    q_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute contiguous head-major ``[B, H_q, q_hi - q_lo, E]`` reversed-distance relative bias and its matching
    contiguous ``[B, H_q, q_hi - q_lo, 16]`` ``relative_states`` view so every Q tile accesses contiguous 2 KiB rows
    rather than 48 KiB head-interleaved strides."""
    b_size, _, h_q, d_rel = relative_states.shape
    extent = p_rev.shape[1]
    r_bhs = relative_states[:, q_lo:q_hi, :, :].transpose(1, 2)
    if r_bhs.dtype != p_rev.dtype:
        r_bhs = r_bhs.to(p_rev.dtype)
    if not r_bhs.is_contiguous():
        r_bhs = r_bhs.contiguous()
    bias_rev = torch.mm(r_bhs.reshape(-1, d_rel), p_rev).view(b_size, h_q, q_hi - q_lo, extent)
    return bias_rev, r_bhs


def _materialize_bias_aligned_chunk(
    relative_states: torch.Tensor,
    p_shifted: torch.Tensor,
    q_lo: int,
    q_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 8-residue 16-byte-aligned ``[8, B, H_q, (q_hi - q_lo) // 8, E + 8]`` bias via one batched ``bmm``."""
    b_size, _, h_q, d_rel = relative_states.shape
    s_chunk = q_hi - q_lo
    m_chunk = s_chunk // 8
    e_pad = p_shifted.shape[2]
    r_chunk = relative_states[:, q_lo:q_hi, :, :]
    if r_chunk.dtype != p_shifted.dtype:
        r_chunk = r_chunk.to(p_shifted.dtype)
    # [B, m_chunk, 8, H_q, d_rel] -> [8, B, H_q, m_chunk, d_rel] -> [8, B*H_q*m_chunk, d_rel]
    r8 = (
        r_chunk.view(b_size, m_chunk, 8, h_q, d_rel)
        .permute(2, 0, 3, 1, 4)
        .reshape(8, b_size * h_q * m_chunk, d_rel)
        .contiguous()
    )
    bias_al = torch.bmm(r8, p_shifted).view(8, b_size, h_q, m_chunk, e_pad)
    return bias_al, r8


def eager_inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Exact fp32/fp64 reference matching Inkling 2's relative bias, causal/window/document/padding masks, and sinks.
    Returns ``[B, Q, H_q, D]`` in ``query.dtype``."""
    b_size, h_q, q_len, _head_dim = query.shape
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = proj.shape[1]
    device = query.device
    compute_dtype = torch.promote_types(query.dtype, torch.float32)

    if q_len == 0 or b_size == 0:
        return torch.empty((b_size, q_len, h_q, query.shape[-1]), device=device, dtype=query.dtype)

    if position_ids is None:
        position_ids = torch.arange(q_len, device=device).unsqueeze(0)
    first_key, _ = _document_bounds(position_ids, sliding_window, b_size, q_len)

    if groups > 1:
        k_exp = key[:, :, None, :, :].expand(b_size, h_kv, groups, q_len, -1).reshape(b_size, h_q, q_len, -1)
        v_exp = value[:, :, None, :, :].expand(b_size, h_kv, groups, q_len, -1).reshape(b_size, h_q, q_len, -1)
    else:
        k_exp, v_exp = key, value

    scores = torch.matmul(query.to(compute_dtype), k_exp.to(compute_dtype).transpose(-1, -2)) * scaling

    rel_logits = torch.matmul(relative_states.to(compute_dtype), proj.to(compute_dtype)).transpose(1, 2)
    idx = torch.arange(q_len, device=device)
    dist = idx[:, None] - idx[None, :]
    gather_idx = dist.clamp(0, extent - 1)[None, None].expand(b_size, h_q, -1, -1)
    bias = rel_logits.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    scores = scores + bias

    valid = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= first_key[:, :, None])
    if attention_mask is not None:
        valid = valid & attention_mask.bool()[:, None, :]
    scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))

    combined = torch.cat([scores, sinks.to(compute_dtype)], dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :-1]
    out = torch.matmul(probs, v_exp.to(compute_dtype))
    return out.transpose(1, 2).contiguous().to(query.dtype)


def _eager_local_window_fwd_and_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first_key_local: torch.Tensor,
    scaling: float,
    *,
    grad_out: torch.Tensor | None = None,
    o_tot: torch.Tensor | None = None,
    lse_tot: torch.Tensor | None = None,
):
    """Exact fp32/fp64 local-window ``[max(doc_start, q - extent + 1), q]`` + sink helper for CPU reference tests."""
    b_size, h_q, seq_len, _head_dim = query.shape
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = proj.shape[1]
    device = query.device
    compute_dtype = torch.promote_types(query.dtype, torch.float32)

    if groups > 1:
        k_exp = key[:, :, None, :, :].expand(b_size, h_kv, groups, seq_len, -1).reshape(b_size, h_q, seq_len, -1)
        v_exp = value[:, :, None, :, :].expand(b_size, h_kv, groups, seq_len, -1).reshape(b_size, h_q, seq_len, -1)
    else:
        k_exp, v_exp = key, value

    q_c = query.to(compute_dtype)
    k_c = k_exp.to(compute_dtype)
    v_c = v_exp.to(compute_dtype)
    r_c = relative_states.to(compute_dtype)
    p_c = proj.to(compute_dtype)
    s_c = sinks.to(compute_dtype)

    scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scaling
    rel_logits = torch.matmul(r_c, p_c).transpose(1, 2)
    idx = torch.arange(seq_len, device=device)
    dist = idx[:, None] - idx[None, :]
    gather_idx = dist.clamp(0, extent - 1)[None, None].expand(b_size, h_q, -1, -1)
    bias = rel_logits.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    scores = scores + bias

    valid = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= first_key_local[:, :, None])
    masked_scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
    combined = torch.cat([masked_scores, s_c], dim=-1)

    if grad_out is None:
        lse_loc = torch.logsumexp(combined, dim=-1)
        probs = torch.exp(masked_scores - lse_loc.unsqueeze(-1)).masked_fill(~valid[:, None, :, :], 0.0)
        o_loc = torch.matmul(probs, v_c).transpose(1, 2).contiguous()
        return o_loc.to(query.dtype), lse_loc.reshape(b_size * h_q, seq_len)

    assert o_tot is not None and lse_tot is not None
    do_c = grad_out.to(compute_dtype).transpose(1, 2)
    o_tot_c = o_tot.to(compute_dtype).transpose(1, 2)
    lse_c = lse_tot.view(b_size, h_q, seq_len).to(compute_dtype)
    delta = (do_c * o_tot_c).sum(dim=-1)
    dsink = (-torch.exp(s_c.squeeze(-1) - lse_c) * delta).unsqueeze(-1).to(sinks.dtype)

    p_loc = torch.exp(masked_scores - lse_c.unsqueeze(-1)).masked_fill(~valid[:, None, :, :], 0.0)
    dp_loc = torch.matmul(do_c, v_c.transpose(-1, -2))
    ds_loc = (p_loc * (dp_loc - delta.unsqueeze(-1))).masked_fill(~valid[:, None, :, :], 0.0)

    dq_loc = (torch.matmul(ds_loc, k_c) * scaling).to(query.dtype)
    dk_exp = torch.matmul(ds_loc.transpose(-1, -2), q_c) * scaling
    dv_exp = torch.matmul(p_loc.transpose(-1, -2), do_c)
    if groups > 1:
        dk_loc = dk_exp.view(b_size, h_kv, groups, seq_len, -1).sum(dim=2).to(key.dtype)
        dv_loc = dv_exp.view(b_size, h_kv, groups, seq_len, -1).sum(dim=2).to(value.dtype)
    else:
        dk_loc = dk_exp.to(key.dtype)
        dv_loc = dv_exp.to(value.dtype)

    db_rel = torch.zeros((b_size, h_q, seq_len, extent), device=device, dtype=compute_dtype)
    valid_rel = valid[:, None, :, :] & (dist[None, None] >= 0) & (dist[None, None] < extent)
    db_rel.scatter_add_(-1, gather_idx, ds_loc.masked_fill(~valid_rel, 0.0))
    db_rel_t = db_rel.transpose(1, 2)
    dr = torch.matmul(db_rel_t, p_c.transpose(-1, -2)).to(relative_states.dtype)
    dp = torch.matmul(
        r_c.reshape(-1, REL_BIAS_DIM).transpose(0, 1),
        db_rel_t.reshape(-1, extent),
    ).to(proj.dtype)
    return dq_loc, dk_loc, dv_loc, dr, dp, dsink


class _DistantPrefixReferenceFunction(torch.autograd.Function):
    """Pure-PyTorch autograd function exercising the exact production distant-prefix factorization protocol."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key_local: torch.Tensor,
        plan: _DistantDocPlan,
        backend: _DistantFlashBackend,
        scaling: float,
    ) -> torch.Tensor:
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        extent = proj.shape[1]

        o_tot, lse_tot = _eager_local_window_fwd_and_bwd(
            query, key, value, relative_states, proj, sinks, first_key_local, scaling
        )
        if plan.mode == "dense":
            q_dist = query.transpose(1, 2)[:, extent:].contiguous()
            k_dist = key.transpose(1, 2)[:, :-extent].contiguous()
            v_dist = value.transpose(1, 2)[:, :-extent].contiguous()
            o_dist, lse_dist = backend.forward_fn(
                q_dist,
                k_dist,
                v_dist,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=None,
                max_seqlen_k=None,
                softmax_scale=scaling,
            )
            o_tot, lse_tot = _merge_distant_local_fwd_ref(o_tot, lse_tot, o_dist, lse_dist, extent=extent)
        elif plan.mode == "varlen":
            assert plan.q_idx is not None and plan.kv_idx is not None and plan.cu_seqlens is not None
            q_flat = query.transpose(1, 2).reshape(b_size * seq_len, h_q, head_dim)
            k_flat = key.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim)
            v_flat = value.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim)
            q_dist = q_flat.index_select(0, plan.q_idx)
            k_dist = k_flat.index_select(0, plan.kv_idx)
            v_dist = v_flat.index_select(0, plan.kv_idx)
            o_dist, lse_dist = backend.forward_fn(
                q_dist,
                k_dist,
                v_dist,
                cu_seqlens_q=plan.cu_seqlens,
                cu_seqlens_k=plan.cu_seqlens,
                max_seqlen_q=plan.max_seqlen,
                max_seqlen_k=plan.max_seqlen,
                softmax_scale=scaling,
            )
            o_tot, lse_tot = _merge_distant_local_fwd_ref(
                o_tot, lse_tot, o_dist, lse_dist, extent=extent, q_idx=plan.q_idx
            )

        ctx.save_for_backward(query, key, value, relative_states, proj, sinks, o_tot, lse_tot, first_key_local)
        ctx.plan = plan
        ctx.backend = backend
        ctx.scaling = float(scaling)
        return o_tot

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, relative_states, proj, sinks, o_tot, lse_tot, first_key_local = ctx.saved_tensors
        plan: _DistantDocPlan = ctx.plan
        backend: _DistantFlashBackend = ctx.backend
        scaling: float = ctx.scaling
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        extent = proj.shape[1]

        dq, dk, dv, dr, dp, dsink = _eager_local_window_fwd_and_bwd(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            first_key_local,
            scaling,
            grad_out=grad_out,
            o_tot=o_tot,
            lse_tot=lse_tot,
        )
        if plan.mode == "dense":
            q_dist = query.transpose(1, 2)[:, extent:].contiguous()
            k_dist = key.transpose(1, 2)[:, :-extent].contiguous()
            v_dist = value.transpose(1, 2)[:, :-extent].contiguous()
            o_dist = o_tot[:, extent:].contiguous()
            do_dist = grad_out[:, extent:].contiguous()
            lse_dist = lse_tot.view(b_size, h_q, seq_len)[:, :, extent:].contiguous()
            dq_dist, dk_dist, dv_dist = backend.backward_fn(
                do_dist,
                q_dist,
                k_dist,
                v_dist,
                o_dist,
                lse_dist,
                dq=torch.empty_like(q_dist),
                dk=torch.empty_like(k_dist),
                dv=torch.empty_like(v_dist),
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=None,
                max_seqlen_k=None,
                softmax_scale=scaling,
                deterministic=True,
            )
            dq = dq.clone()
            dk = dk.clone()
            dv = dv.clone()
            dq[:, :, extent:] = dq[:, :, extent:] + dq_dist.transpose(1, 2)
            dk[:, :, :-extent] = dk[:, :, :-extent] + dk_dist.transpose(1, 2)
            dv[:, :, :-extent] = dv[:, :, :-extent] + dv_dist.transpose(1, 2)
        elif plan.mode == "varlen":
            assert plan.q_idx is not None and plan.kv_idx is not None and plan.cu_seqlens is not None
            q_flat = query.transpose(1, 2).reshape(b_size * seq_len, h_q, head_dim)
            k_flat = key.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim)
            v_flat = value.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim)
            q_dist = q_flat.index_select(0, plan.q_idx)
            k_dist = k_flat.index_select(0, plan.kv_idx)
            v_dist = v_flat.index_select(0, plan.kv_idx)
            o_dist = o_tot.reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
            do_dist = grad_out.reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
            b_idx = plan.q_idx // seq_len
            s_idx = plan.q_idx % seq_len
            lse_dist = lse_tot.view(b_size, h_q, seq_len)[b_idx, :, s_idx].transpose(0, 1).contiguous()
            dq_dist, dk_dist, dv_dist = backend.backward_fn(
                do_dist,
                q_dist,
                k_dist,
                v_dist,
                o_dist,
                lse_dist,
                dq=torch.empty_like(q_dist),
                dk=torch.empty_like(k_dist),
                dv=torch.empty_like(v_dist),
                cu_seqlens_q=plan.cu_seqlens,
                cu_seqlens_k=plan.cu_seqlens,
                max_seqlen_q=plan.max_seqlen,
                max_seqlen_k=plan.max_seqlen,
                softmax_scale=scaling,
                deterministic=True,
            )
            dq_bshd = dq.transpose(1, 2).contiguous().view(b_size * seq_len, h_q, head_dim)
            dk_bshd = dk.transpose(1, 2).contiguous().view(b_size * seq_len, h_kv, head_dim)
            dv_bshd = dv.transpose(1, 2).contiguous().view(b_size * seq_len, h_kv, head_dim)
            dq_bshd.index_add_(0, plan.q_idx, dq_dist)
            dk_bshd.index_add_(0, plan.kv_idx, dk_dist)
            dv_bshd.index_add_(0, plan.kv_idx, dv_dist)
            dq = dq_bshd.view(b_size, seq_len, h_q, head_dim).transpose(1, 2)
            dk = dk_bshd.view(b_size, seq_len, h_kv, head_dim).transpose(1, 2)
            dv = dv_bshd.view(b_size, seq_len, h_kv, head_dim).transpose(1, 2)

        return dq, dk, dv, dr, dp, dsink, None, None, None, None


def distant_prefix_relative_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    backend: _DistantFlashBackend,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference entry point exercising the exact distant-prefix planner, merge, and global-LSE backward protocol."""
    b_size, _, seq_len, _ = query.shape
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=query.device).unsqueeze(0)
    plan = _distant_doc_plan(position_ids, proj.shape[1], b_size, seq_len)
    first_local, _ = _document_bounds(position_ids, proj.shape[1], b_size, seq_len)
    return _DistantPrefixReferenceFunction.apply(
        query, key, value, relative_states, proj, sinks, first_local, plan, backend, float(scaling)
    )


if triton is not None:

    @triton.jit(do_not_specialize=["S", "so_b", "so_s", "so_h", "ss_b", "ss_h", "ss_s"])
    def _apply_token_sink_fwd_kernel(
        O_ptr,
        L_ptr,
        Sinks_ptr,
        S,
        so_b,
        so_s,
        so_h,
        ss_b,
        ss_h,
        ss_s,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
    ):
        """In-place fp32 per-token attention-sink rescale on ``(O_nosink, LSE_nosink)``:
        ``alpha = sigmoid(LSE_nosink - sink)``, ``O *= alpha``, ``LSE = logaddexp(LSE_nosink, sink)``."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        h_idx = pid_bh % H_Q
        q_offs = pid_m * BM + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)

        l_ptrs = L_ptr + tl.cast(pid_bh, tl.int64) * S + q_offs
        l_ns = tl.load(l_ptrs, mask=q_mask, other=0.0).to(tl.float32)
        s_val = tl.load(
            Sinks_ptr + tl.cast(b_idx, tl.int64) * ss_b + tl.cast(h_idx, tl.int64) * ss_h + q_offs.to(tl.int64) * ss_s,
            mask=q_mask,
            other=0.0,
        ).to(tl.float32)

        is_fin = l_ns > -1.0e30
        diff = l_ns - s_val
        alpha = tl.where(is_fin, tl.sigmoid(diff), 0.0)
        l_max = tl.maximum(l_ns, s_val)
        l_tot = tl.where(is_fin, l_max + tl.log(1.0 + tl.exp(-tl.abs(diff))), s_val)
        tl.store(l_ptrs, l_tot, mask=q_mask)

        o_ptrs = (
            O_ptr
            + tl.cast(b_idx, tl.int64) * so_b
            + q_offs[:, None].to(tl.int64) * so_s
            + tl.cast(h_idx, tl.int64) * so_h
            + d_offs[None, :]
        )
        o_vals = tl.load(o_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        tl.store(o_ptrs, (o_vals * alpha[:, None]).to(O_ptr.dtype.element_ty), mask=q_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "E",
            "sb_r",
            "sb_b",
            "sb_s",
            "sb_h",
            "ss_b",
            "ss_h",
            "ss_s",
        ],
    )
    def _rel_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Bias_rev_ptr,
        sinks_ptr,
        first_key_ptr,
        valid_k_ptr,
        O_ptr,
        L_ptr,
        S,
        S_chunk,
        q_offset,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        ss_b,
        ss_h,
        ss_s,
        so_b,
        so_s,
        so_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        ALIGNED_BIAS: tl.constexpr = False,
        USE_TMA: tl.constexpr = False,
        USE_WARP_SPEC: tl.constexpr = False,
    ):
        """Batched FlashAttention-2 forward with online sinks, in-place WGMMA accumulation, optional Hopper TMA and
        warp specialization, ``evict_first`` bias streaming (head-major or 16-byte-aligned 8-residue), reverse-LPT Q
        scheduling, and an unmasked interior loop."""
        # Reverse-LPT block scheduling: launch heavy full-window Q blocks before short causal-prefix blocks.
        q_blk = tl.num_programs(0) - 1 - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        q_local_offs = q_local0 + tl.arange(0, BM)
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        bias_base = b * sb_b + h * sb_h
        s_base = b * ss_b + h * ss_h
        o_base = b * so_b + h * so_h
        row_seq_base = b * S

        if USE_TMA:
            k_desc = tl.make_tensor_descriptor(
                K_ptr + k_base, shape=[S, HEAD_DIM], strides=[sk_s, 1], block_shape=[BN, HEAD_DIM]
            )
            v_desc = tl.make_tensor_descriptor(
                V_ptr + v_base, shape=[S, HEAD_DIM], strides=[sv_s, 1], block_shape=[BN, HEAD_DIM]
            )

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)
        sink_i = tl.load(sinks_ptr + s_base + q_offs.to(tl.int64) * ss_s, mask=q_mask, other=0.0).to(tl.float32)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, q_offset + S_chunk)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        # Unmasked interior range [full_start, full_end): strictly causal, in-window, in-document, 0 <= rev_d < E.
        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q_local0 + BM <= S_chunk) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        if ALIGNED_BIAS:
            q_r = (q_local_offs & 7).to(tl.int64)
            q_m = (q_local_offs >> 3).to(tl.int64)
            bias_row_ptrs = Bias_rev_ptr + q_r[:, None] * sb_r + bias_base + q_m[:, None] * sb_s
            al_base = ((E >> 3) << 3) - (((q_offs[:, None] + 1) >> 3) << 3)
        else:
            bias_row_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
            al_base = E - 1 - q_offs[:, None]
        rev_base = E - 1 - q_offs[:, None]

        # Online sink initialization in log2 space: exact identity to appending one logit `sink_i` with value zero.
        m_i = sink_i * _LOG2E
        l_i = tl.full((BM,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        scale_log2 = scale * _LOG2E

        # 1. Distant KV tiles: every pair has distance >= E, so relative bias is identically zero.
        if HAS_DISTANT:
            for k0 in range(k_start, near_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                if USE_TMA:
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                else:
                    k = tl.load(
                        K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    v = tl.load(
                        V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                qk_log2 = tl.where(valid, qk_log2, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                m_i = m_new

        # 2a. Near-left boundary tiles (may cross first_k or distance == E).
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            b_col = (al_base + k0) + n_offs[None, :] if ALIGNED_BIAS else rev_d
            bias_raw = tl.load(bias_row_ptrs + b_col, mask=bias_mask, other=0.0, eviction_policy="evict_first")
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            qk_log2 = qk * scale_log2 + bias_raw.to(tl.float32) * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_new

        # 2b. Near interior unmasked tiles: all pairs valid and 0 <= rev_d < E (dominant loop on sliding layers).
        # Hoist k, v, and bias loads together so Triton pipelines all three under Hopper WGMMA (with optional TMA).
        if not HAS_PAD_MASK:
            if USE_TMA:
                if USE_WARP_SPEC:
                    for k0 in tl.range(full_start, full_end, BN, warp_specialize=True):
                        k = k_desc.load([k0, 0])
                        v = v_desc.load([k0, 0])
                        b_col = (
                            (al_base + k0) + n_offs[None, :] if ALIGNED_BIAS else (rev_base + (k0 + n_offs)[None, :])
                        )
                        bias_raw = tl.load(bias_row_ptrs + b_col, eviction_policy="evict_first")
                        qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                        qk_log2 = qk * scale_log2 + bias_raw.to(tl.float32) * _LOG2E
                        m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                        alpha = tl.exp2(m_i - m_new)
                        p = tl.exp2(qk_log2 - m_new[:, None])
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        acc = acc * alpha[:, None]
                        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                        m_i = m_new
                else:
                    b_init_col = (
                        (al_base + full_start) + n_offs[None, :]
                        if ALIGNED_BIAS
                        else (rev_base + (full_start + n_offs)[None, :])
                    )
                    bias_ptrs = bias_row_ptrs + b_init_col
                    for k0 in range(full_start, full_end, BN):
                        k = k_desc.load([k0, 0])
                        v = v_desc.load([k0, 0])
                        bias_raw = tl.load(bias_ptrs, eviction_policy="evict_first")
                        qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                        qk_log2 = qk * scale_log2 + bias_raw.to(tl.float32) * _LOG2E
                        m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                        alpha = tl.exp2(m_i - m_new)
                        p = tl.exp2(qk_log2 - m_new[:, None])
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        acc = acc * alpha[:, None]
                        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                        m_i = m_new
                        bias_ptrs += BN
            else:
                k_step = tl.cast(BN, tl.int64) * sk_s
                v_step = tl.cast(BN, tl.int64) * sv_s
                k_ptrs = K_ptr + k_base + (full_start + n_offs)[:, None].to(tl.int64) * sk_s + d_offs[None, :]
                v_ptrs = V_ptr + v_base + (full_start + n_offs)[:, None].to(tl.int64) * sv_s + d_offs[None, :]
                b_init_col = (
                    (al_base + full_start) + n_offs[None, :]
                    if ALIGNED_BIAS
                    else (rev_base + (full_start + n_offs)[None, :])
                )
                bias_ptrs = bias_row_ptrs + b_init_col
                for _k0 in range(full_start, full_end, BN):
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                    bias_raw = tl.load(bias_ptrs, eviction_policy="evict_first")
                    qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                    qk_log2 = qk * scale_log2 + bias_raw.to(tl.float32) * _LOG2E
                    m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p = tl.exp2(qk_log2 - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None]
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                    m_i = m_new
                    k_ptrs += k_step
                    v_ptrs += v_step
                    bias_ptrs += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            b_col = (al_base + k0) + n_offs[None, :] if ALIGNED_BIAS else rev_d
            bias_raw = tl.load(bias_row_ptrs + b_col, mask=bias_mask, other=0.0, eviction_policy="evict_first")
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            qk_log2 = qk * scale_log2 + bias_raw.to(tl.float32) * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_new

        lse = (m_i + tl.log2(l_i)) * _LN2
        out = acc / l_i[:, None]
        tl.store(L_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), lse, mask=q_mask)
        tl.store(
            O_ptr + o_base + q_offs[:, None].to(tl.int64) * so_s + d_offs[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=q_mask[:, None],
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "ss_b",
            "ss_h",
            "ss_s",
            "sds_b",
            "sds_s",
            "sds_h",
        ],
    )
    def _rel_attn_bwd_preprocess_kernel(
        O_ptr,
        dO_ptr,
        L_ptr,
        sinks_ptr,
        delta_ptr,
        d_sink_ptr,
        S,
        so_b,
        so_s,
        so_h,
        sdo_b,
        sdo_s,
        sdo_h,
        ss_b,
        ss_h,
        ss_s,
        sds_b,
        sds_s,
        sds_h,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        WRITE_DSINK: tl.constexpr,
    ):
        """Compute ``delta = sum_d(dO * O)`` and exact closed-form sink gradient ``-exp(sink - lse) * delta``."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)

        q_offs = q_blk * BM + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)

        o = tl.load(
            O_ptr + b * so_b + h * so_h + q_offs[:, None].to(tl.int64) * so_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO_ptr + b * sdo_b + h * sdo_h + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), delta, mask=q_mask)

        if WRITE_DSINK:
            lse = tl.load(L_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            sink_i = tl.load(
                sinks_ptr + b * ss_b + h * ss_h + q_offs.to(tl.int64) * ss_s,
                mask=q_mask,
                other=0.0,
            ).to(tl.float32)
            d_sink = -tl.exp2((sink_i - lse) * _LOG2E) * delta
            tl.store(
                d_sink_ptr + b * sds_b + h * sds_h + q_offs.to(tl.int64) * sds_s,
                d_sink.to(d_sink_ptr.dtype.element_ty),
                mask=q_mask,
            )

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "E",
            "sb_r",
            "sb_b",
            "sb_s",
            "sb_h",
        ],
    )
    def _rel_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_rev_ptr,
        first_key_ptr,
        valid_k_ptr,
        dQ_ptr,
        dBias_rev_ptr,
        S,
        S_chunk,
        q_offset,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sdo_b,
        sdo_s,
        sdo_h,
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        sdq_b,
        sdq_s,
        sdq_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        ADD_INTO_DQ: tl.constexpr = False,
        WRITE_DQ: tl.constexpr = True,
        WRITE_DBIAS: tl.constexpr = True,
        ALIGNED_BIAS: tl.constexpr = False,
        USE_TMA: tl.constexpr = False,
    ):
        """Atomic-free ``dQ`` and ``dBias_rev`` backward with reverse-LPT scheduling, hoisted incremental pointers,
        optional Hopper TMA, in-place WGMMA accumulation, and ``evict_first`` bias streaming."""
        # Reverse-LPT Q-block scheduling: heavy full-window Q blocks launch before short causal-prefix blocks.
        q_blk = tl.num_programs(0) - 1 - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        q_local_offs = q_local0 + tl.arange(0, BM)
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        do_base = b * sdo_b + h * sdo_h
        bias_base = b * sb_b + h * sb_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        if USE_TMA:
            k_desc = tl.make_tensor_descriptor(
                K_ptr + k_base, shape=[S, HEAD_DIM], strides=[sk_s, 1], block_shape=[BN, HEAD_DIM]
            )
            v_desc = tl.make_tensor_descriptor(
                V_ptr + v_base, shape=[S, HEAD_DIM], strides=[sv_s, 1], block_shape=[BN, HEAD_DIM]
            )

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
        delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, q_offset + S_chunk)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q_local0 + BM <= S_chunk) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        if ALIGNED_BIAS:
            q_r = (q_local_offs & 7).to(tl.int64)
            q_m = (q_local_offs >> 3).to(tl.int64)
            row_off = q_r[:, None] * sb_r + bias_base + q_m[:, None] * sb_s
            bias_row_ptrs = Bias_rev_ptr + row_off
            dbias_row_ptrs = dBias_rev_ptr + row_off
            al_base = ((E >> 3) << 3) - (((q_offs[:, None] + 1) >> 3) << 3)
        else:
            row_off = bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
            bias_row_ptrs = Bias_rev_ptr + row_off
            dbias_row_ptrs = dBias_rev_ptr + row_off
            al_base = E - 1 - q_offs[:, None]
        rev_base = E - 1 - q_offs[:, None]
        scale_log2 = scale * _LOG2E

        dq = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

        # 1. Distant KV tiles: zero relative bias and zero contribution to dBias_rev.
        if HAS_DISTANT and WRITE_DQ:
            for k0 in range(k_start, near_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                if USE_TMA:
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                else:
                    k = tl.load(
                        K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    v = tl.load(
                        V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)

        # 2a. Near-left boundary tiles.
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            b_col = (al_base + k0) + n_offs[None, :] if ALIGNED_BIAS else rev_d
            bias = tl.load(bias_row_ptrs + b_col, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2 + bias * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
            if WRITE_DBIAS:
                tl.store(
                    dbias_row_ptrs + b_col,
                    ds.to(dBias_rev_ptr.dtype.element_ty),
                    mask=bias_mask,
                    eviction_policy="evict_first",
                )

        # 2b. Near interior unmasked tiles: hoist k, v, bias loads + incremental pointers so WGMMA pipelines cleanly.
        if not HAS_PAD_MASK:
            b_init_col = (
                (al_base + full_start) + n_offs[None, :]
                if ALIGNED_BIAS
                else (rev_base + (full_start + n_offs)[None, :])
            )
            bias_ptrs = bias_row_ptrs + b_init_col
            dbias_ptrs = dbias_row_ptrs + b_init_col
            if USE_TMA:
                for k0 in range(full_start, full_end, BN):
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                    bias = tl.load(bias_ptrs, eviction_policy="evict_first").to(tl.float32)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2 + bias * _LOG2E
                    p = tl.exp2(qk_log2 - lse_log2[:, None])
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    if WRITE_DQ:
                        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                    if WRITE_DBIAS:
                        tl.store(
                            dbias_ptrs,
                            ds.to(dBias_rev_ptr.dtype.element_ty),
                            eviction_policy="evict_first",
                        )
                    bias_ptrs += BN
                    dbias_ptrs += BN
            else:
                k_step = tl.cast(BN, tl.int64) * sk_s
                v_step = tl.cast(BN, tl.int64) * sv_s
                k_ptrs = K_ptr + k_base + (full_start + n_offs)[:, None].to(tl.int64) * sk_s + d_offs[None, :]
                v_ptrs = V_ptr + v_base + (full_start + n_offs)[:, None].to(tl.int64) * sv_s + d_offs[None, :]
                for _k0 in range(full_start, full_end, BN):
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                    bias = tl.load(bias_ptrs, eviction_policy="evict_first").to(tl.float32)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2 + bias * _LOG2E
                    p = tl.exp2(qk_log2 - lse_log2[:, None])
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    if WRITE_DQ:
                        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                    if WRITE_DBIAS:
                        tl.store(
                            dbias_ptrs,
                            ds.to(dBias_rev_ptr.dtype.element_ty),
                            eviction_policy="evict_first",
                        )
                    k_ptrs += k_step
                    v_ptrs += v_step
                    bias_ptrs += BN
                    dbias_ptrs += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            b_col = (al_base + k0) + n_offs[None, :] if ALIGNED_BIAS else rev_d
            bias = tl.load(bias_row_ptrs + b_col, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2 + bias * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
            if WRITE_DBIAS:
                tl.store(
                    dbias_row_ptrs + b_col,
                    ds.to(dBias_rev_ptr.dtype.element_ty),
                    mask=bias_mask,
                    eviction_policy="evict_first",
                )

        if WRITE_DQ:
            dq = dq * scale
            dq_ptrs = dQ_ptr + b * sdq_b + h * sdq_h + q_offs[:, None].to(tl.int64) * sdq_s + d_offs[None, :]
            if ADD_INTO_DQ:
                dq = dq + tl.load(dq_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dq_ptrs, dq.to(dQ_ptr.dtype.element_ty), mask=q_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "q_chunk_start",
            "q_chunk_end",
            "E",
            "sb_r",
            "sb_b",
            "sb_s",
            "sb_h",
            "accum_in",
            "apply_scale",
        ],
    )
    def _rel_attn_bwd_dk_dv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_rev_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_ptr,
        dV_ptr,
        S,
        q_chunk_start,
        q_chunk_end,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sdo_b,
        sdo_s,
        sdo_h,
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        accum_in,
        apply_scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        ADD_INTO_DK_DV: tl.constexpr = False,
        WRITE_DK: tl.constexpr = True,
        WRITE_DV: tl.constexpr = True,
        ALIGNED_BIAS: tl.constexpr = False,
    ):
        """Atomic-free bitwise-deterministic ``dK`` and ``dV`` backward reducing across all ``G`` query heads per KV
        head with in-place WGMMA accumulation and ``evict_first`` bias streaming."""
        k_blk = tl.program_id(0)
        bh_kv = tl.program_id(1)
        b = (bh_kv // H_KV).to(tl.int64)
        h_kv = (bh_kv % H_KV).to(tl.int64)

        k0 = k_blk * BN
        n_offs = tl.arange(0, BN)
        k_offs = k0 + n_offs
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        m_offs = tl.arange(0, BM)

        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        row_seq_base = b * S

        k = tl.load(
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_active_lo = tl.minimum(tl.maximum(k0, q_chunk_start), q_chunk_end)
        q_active_hi = tl.maximum(tl.minimum(tl.max(last_q, axis=0) + 1, q_chunk_end), q_active_lo)
        has_work = q_active_hi > q_active_lo
        q_start = q_chunk_start + (tl.maximum(q_active_lo - q_chunk_start, 0) // BM) * BM
        q_start = tl.where(has_work, tl.minimum(q_start, q_active_hi), q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + BN - 1 + E)
        q_distant_start = q_chunk_start + tl.cdiv(tl.maximum(near_q_hi - q_chunk_start, 0), BM) * BM
        q_distant_start = tl.where(
            has_work, tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi), q_active_hi
        )

        # Unmasked interior Q range [q_full_start, q_full_end) inside [q_start, q_distant_start):
        # q >= k0 + BN (causal), q <= min(last_q) (same doc & in window -> k >= first_k[q]), q <= k0 + E - 1 (rev_d >= 0).
        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start = q_chunk_start + tl.cdiv(tl.maximum(q_full_lo_raw - q_chunk_start, 0), BM) * BM
            q_full_hi_raw = tl.minimum(tl.minimum(min_last_q + 1, k0 + E), q_distant_start)
            q_full_end_cand = q_chunk_start + (tl.maximum(q_full_hi_raw - q_chunk_start, 0) // BM) * BM
            can_unmask = has_work & (k0 + BN <= S) & (q_full_end_cand > q_full_start)
            q_full_start = tl.minimum(q_full_start, q_distant_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_full_start)

        if accum_in != 0:
            dk = (
                tl.load(
                    dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if WRITE_DK
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
            dv = (
                tl.load(
                    dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if WRITE_DV
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
        else:
            dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

        scale_log2 = scale * _LOG2E
        e_al = (E >> 3) << 3
        q_step = tl.cast(BM, tl.int64) * sq_s
        do_step = tl.cast(BM, tl.int64) * sdo_s
        b_q_step = tl.cast(BM, tl.int64) * sb_s - BM

        for g in range(0, G):
            h = h_kv * G + g
            bh_seq_base = (b * H_Q + h) * S
            q_base = b * sq_b + h * sq_h
            do_base = b * sdo_b + h * sdo_h
            bias_base = b * sb_b + h * sb_h

            # 1a. Near-left / diagonal masked Q tiles (RS-WGMMA transposed qkT/dpT eliminates p/ds SMEM transposes).
            for q0 in range(q_start, q_full_start, BM):
                q_offs = q0 + m_offs
                q_local_offs = q_offs - q_chunk_start
                q_mask = q_offs < q_chunk_end
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
                if ALIGNED_BIAS:
                    q_r = (q_local_offs & 7).to(tl.int64)
                    q_m = (q_local_offs >> 3).to(tl.int64)
                    col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                    b_ptrs = (
                        Bias_rev_ptr
                        + q_r[:, None] * sb_r
                        + bias_base
                        + q_m[:, None] * sb_s
                        + col_al0
                        + n_offs[None, :]
                    )
                else:
                    b_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d
                bias_t = tl.trans(
                    tl.load(b_ptrs, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                )
                qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

            # 1b. Near interior unmasked Q tiles (dominant loop: hoisted pointers + direct RS-WGMMA qkT/dpT).
            if not HAS_PAD_MASK:
                q_ptrs = Q_ptr + q_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sq_s + d_offs[None, :]
                do_ptrs = dO_ptr + do_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sdo_s + d_offs[None, :]
                lse_ptrs = L_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
                delta_ptrs = delta_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
                if not ALIGNED_BIAS:
                    q0_offs = q_full_start + m_offs
                    q0_local = q0_offs - q_chunk_start
                    b_ptrs_inc = (
                        Bias_rev_ptr
                        + bias_base
                        + q0_local[:, None].to(tl.int64) * sb_s
                        + ((E - 1 - q0_offs[:, None]) + k_offs[None, :])
                    )
                    for _q0 in range(q_full_start, q_full_end, BM):
                        q = tl.load(q_ptrs)
                        do = tl.load(do_ptrs)
                        lse_log2 = tl.load(lse_ptrs) * _LOG2E
                        delta = tl.load(delta_ptrs)
                        bias_t = tl.trans(tl.load(b_ptrs_inc, eviction_policy="evict_first").to(tl.float32))
                        qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                        p_t = tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :])
                        if WRITE_DV:
                            dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                        if WRITE_DK:
                            dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                            ds_t = p_t * (dp_t - delta[None, :])
                            dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                        q_ptrs += q_step
                        do_ptrs += do_step
                        lse_ptrs += BM
                        delta_ptrs += BM
                        b_ptrs_inc += b_q_step
                else:
                    for q0 in range(q_full_start, q_full_end, BM):
                        q_offs = q0 + m_offs
                        q_local_offs = q_offs - q_chunk_start
                        q = tl.load(q_ptrs)
                        do = tl.load(do_ptrs)
                        lse_log2 = tl.load(lse_ptrs) * _LOG2E
                        delta = tl.load(delta_ptrs)
                        q_r = (q_local_offs & 7).to(tl.int64)
                        q_m = (q_local_offs >> 3).to(tl.int64)
                        col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                        b_ptrs = (
                            Bias_rev_ptr
                            + q_r[:, None] * sb_r
                            + bias_base
                            + q_m[:, None] * sb_s
                            + col_al0
                            + n_offs[None, :]
                        )
                        bias_t = tl.trans(tl.load(b_ptrs, eviction_policy="evict_first").to(tl.float32))
                        qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                        p_t = tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :])
                        if WRITE_DV:
                            dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                        if WRITE_DK:
                            dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                            ds_t = p_t * (dp_t - delta[None, :])
                            dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                        q_ptrs += q_step
                        do_ptrs += do_step
                        lse_ptrs += BM
                        delta_ptrs += BM

            # 1c. Near-right boundary Q tiles.
            for q0 in range(q_full_end, q_distant_start, BM):
                q_offs = q0 + m_offs
                q_local_offs = q_offs - q_chunk_start
                q_mask = q_offs < q_chunk_end
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
                if ALIGNED_BIAS:
                    q_r = (q_local_offs & 7).to(tl.int64)
                    q_m = (q_local_offs >> 3).to(tl.int64)
                    col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                    b_ptrs = (
                        Bias_rev_ptr
                        + q_r[:, None] * sb_r
                        + bias_base
                        + q_m[:, None] * sb_s
                        + col_al0
                        + n_offs[None, :]
                    )
                else:
                    b_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d
                bias_t = tl.trans(
                    tl.load(b_ptrs, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                )
                qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

            # 2. Distant Q tiles: every pair has distance >= E, so relative bias is identically zero.
            if HAS_DISTANT:
                for q0 in range(q_distant_start, q_active_hi, BM):
                    q_offs = q0 + m_offs
                    q_mask = q_offs < q_chunk_end
                    q = tl.load(
                        Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                    delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                    first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                    qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                    valid_t = (
                        (k_offs[:, None] >= first_k[None, :])
                        & (k_offs[:, None] <= q_offs[None, :])
                        & k_mask[:, None]
                        & q_mask[None, :]
                    )
                    if HAS_PAD_MASK:
                        valid_t = valid_t & vk[:, None]
                    p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 - lse_log2[None, :]), 0.0)
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        if WRITE_DK:
            if apply_scale != 0:
                dk = dk * scale
            dk_ptrs = dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :]
            if ADD_INTO_DK_DV:
                dk = dk + tl.load(dk_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dk_ptrs, dk.to(dK_ptr.dtype.element_ty), mask=k_mask[:, None])
        if WRITE_DV:
            dv_ptrs = dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :]
            if ADD_INTO_DK_DV:
                dv = dv + tl.load(dv_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dv_ptrs, dv.to(dV_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "q_chunk_start",
            "q_chunk_end",
            "E",
            "sb_r",
            "sb_b",
            "sb_s",
            "sb_h",
            "accum_in",
        ],
    )
    def _rel_attn_bwd_dk_dv_split_q_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_rev_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_hq_ptr,
        dV_hq_ptr,
        S,
        q_chunk_start,
        q_chunk_end,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sdo_b,
        sdo_s,
        sdo_h,
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        accum_in,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        WRITE_DK: tl.constexpr = True,
        WRITE_DV: tl.constexpr = True,
        ALIGNED_BIAS: tl.constexpr = False,
        USE_TMA: tl.constexpr = False,
        REORDER: tl.constexpr = False,
    ):
        """GQA-parallel ``dK_hq``/``dV_hq`` backward with one CTA per K tile, batch row, and query head
        (eliminating the serial ``G`` loop, keeping ``K/V`` L2-shared across peer heads, using direct RS-WGMMA
        transposed ``qkT``/``dpT``, hoisted incremental pointers, and optional SM90 TMA)."""
        if REORDER:
            # Do not restart the long causal suffixes at each head.
            pid = tl.program_id(0)
            b = tl.program_id(1)
            k_blk = pid // H_Q
            h = pid % H_Q
            bh = b * H_Q + h
        else:
            k_blk = tl.program_id(0)
            bh = tl.program_id(1)
            b = bh // H_Q
            h = bh % H_Q
        b = b.to(tl.int64)
        h = h.to(tl.int64)
        h_kv = h // G

        k0 = k_blk * BN
        n_offs = tl.arange(0, BN)
        k_offs = k0 + n_offs
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        m_offs = tl.arange(0, BM)

        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        q_base = b * sq_b + h * sq_h
        do_base = b * sdo_b + h * sdo_h
        bias_base = b * sb_b + h * sb_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        if USE_TMA:
            q_desc = tl.make_tensor_descriptor(
                Q_ptr + q_base, shape=[S, HEAD_DIM], strides=[sq_s, 1], block_shape=[BM, HEAD_DIM]
            )
            do_desc = tl.make_tensor_descriptor(
                dO_ptr + do_base, shape=[S, HEAD_DIM], strides=[sdo_s, 1], block_shape=[BM, HEAD_DIM]
            )

        k = tl.load(
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_active_lo = tl.minimum(tl.maximum(k0, q_chunk_start), q_chunk_end)
        q_active_hi = tl.maximum(tl.minimum(tl.max(last_q, axis=0) + 1, q_chunk_end), q_active_lo)
        has_work = q_active_hi > q_active_lo
        q_start = q_chunk_start + (tl.maximum(q_active_lo - q_chunk_start, 0) // BM) * BM
        q_start = tl.where(has_work, tl.minimum(q_start, q_active_hi), q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + BN - 1 + E)
        q_distant_start = q_chunk_start + tl.cdiv(tl.maximum(near_q_hi - q_chunk_start, 0), BM) * BM
        q_distant_start = tl.where(
            has_work, tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi), q_active_hi
        )

        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start = q_chunk_start + tl.cdiv(tl.maximum(q_full_lo_raw - q_chunk_start, 0), BM) * BM
            q_full_hi_raw = tl.minimum(tl.minimum(min_last_q + 1, k0 + E), q_distant_start)
            q_full_end_cand = q_chunk_start + (tl.maximum(q_full_hi_raw - q_chunk_start, 0) // BM) * BM
            can_unmask = has_work & (k0 + BN <= S) & (q_full_end_cand > q_full_start)
            q_full_start = tl.minimum(q_full_start, q_distant_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_full_start)

        if accum_in != 0:
            dk = (
                tl.load(
                    dK_hq_ptr + b * sdk_b + h * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if WRITE_DK
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
            dv = (
                tl.load(
                    dV_hq_ptr + b * sdv_b + h * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if WRITE_DV
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
        else:
            dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

        scale_log2 = scale * _LOG2E
        e_al = (E >> 3) << 3
        q_step = tl.cast(BM, tl.int64) * sq_s
        do_step = tl.cast(BM, tl.int64) * sdo_s
        b_q_step = tl.cast(BM, tl.int64) * sb_s - BM

        # 1a. Near-left / diagonal masked Q tiles.
        for q0 in range(q_start, q_full_start, BM):
            q_offs = q0 + m_offs
            q_local_offs = q_offs - q_chunk_start
            q_mask = q_offs < q_chunk_end
            if USE_TMA:
                q = q_desc.load([q0, 0])
                do = do_desc.load([q0, 0])
            else:
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
            lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
            delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

            rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            if ALIGNED_BIAS:
                q_r = (q_local_offs & 7).to(tl.int64)
                q_m = (q_local_offs >> 3).to(tl.int64)
                col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                b_ptrs = (
                    Bias_rev_ptr + q_r[:, None] * sb_r + bias_base + q_m[:, None] * sb_s + col_al0 + n_offs[None, :]
                )
            else:
                b_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d
            bias_t = tl.trans(tl.load(b_ptrs, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(tl.float32))
            qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
            valid_t = (
                (k_offs[:, None] >= first_k[None, :])
                & (k_offs[:, None] <= q_offs[None, :])
                & k_mask[:, None]
                & q_mask[None, :]
            )
            if HAS_PAD_MASK:
                valid_t = valid_t & vk[:, None]
            p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :]), 0.0)
            if WRITE_DV:
                dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
            if WRITE_DK:
                dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        # 1b. Near interior unmasked Q tiles (dominant loop).
        if not HAS_PAD_MASK:
            lse_ptrs = L_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
            delta_ptrs = delta_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
            if USE_TMA and not ALIGNED_BIAS:
                q0_offs = q_full_start + m_offs
                q0_local = q0_offs - q_chunk_start
                b_ptrs_inc = (
                    Bias_rev_ptr
                    + bias_base
                    + q0_local[:, None].to(tl.int64) * sb_s
                    + ((E - 1 - q0_offs[:, None]) + k_offs[None, :])
                )
                for q0 in range(q_full_start, q_full_end, BM):
                    q = q_desc.load([q0, 0])
                    do = do_desc.load([q0, 0])
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    bias_t = tl.trans(tl.load(b_ptrs_inc, eviction_policy="evict_first").to(tl.float32))
                    qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                    p_t = tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    lse_ptrs += BM
                    delta_ptrs += BM
                    b_ptrs_inc += b_q_step
            elif not ALIGNED_BIAS:
                q_ptrs = Q_ptr + q_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sq_s + d_offs[None, :]
                do_ptrs = dO_ptr + do_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sdo_s + d_offs[None, :]
                q0_offs = q_full_start + m_offs
                q0_local = q0_offs - q_chunk_start
                b_ptrs_inc = (
                    Bias_rev_ptr
                    + bias_base
                    + q0_local[:, None].to(tl.int64) * sb_s
                    + ((E - 1 - q0_offs[:, None]) + k_offs[None, :])
                )
                for _q0 in range(q_full_start, q_full_end, BM):
                    q = tl.load(q_ptrs)
                    do = tl.load(do_ptrs)
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    bias_t = tl.trans(tl.load(b_ptrs_inc, eviction_policy="evict_first").to(tl.float32))
                    qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                    p_t = tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    q_ptrs += q_step
                    do_ptrs += do_step
                    lse_ptrs += BM
                    delta_ptrs += BM
                    b_ptrs_inc += b_q_step
            else:
                q_ptrs = Q_ptr + q_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sq_s + d_offs[None, :]
                do_ptrs = dO_ptr + do_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sdo_s + d_offs[None, :]
                for q0 in range(q_full_start, q_full_end, BM):
                    q_offs = q0 + m_offs
                    q_local_offs = q_offs - q_chunk_start
                    if USE_TMA:
                        q = q_desc.load([q0, 0])
                        do = do_desc.load([q0, 0])
                    else:
                        q = tl.load(q_ptrs)
                        do = tl.load(do_ptrs)
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    q_r = (q_local_offs & 7).to(tl.int64)
                    q_m = (q_local_offs >> 3).to(tl.int64)
                    col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                    b_ptrs = (
                        Bias_rev_ptr
                        + q_r[:, None] * sb_r
                        + bias_base
                        + q_m[:, None] * sb_s
                        + col_al0
                        + n_offs[None, :]
                    )
                    bias_t = tl.trans(tl.load(b_ptrs, eviction_policy="evict_first").to(tl.float32))
                    qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                    p_t = tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    if not USE_TMA:
                        q_ptrs += q_step
                        do_ptrs += do_step
                    lse_ptrs += BM
                    delta_ptrs += BM

        # 1c. Near-right boundary Q tiles.
        for q0 in range(q_full_end, q_distant_start, BM):
            q_offs = q0 + m_offs
            q_local_offs = q_offs - q_chunk_start
            q_mask = q_offs < q_chunk_end
            if USE_TMA:
                q = q_desc.load([q0, 0])
                do = do_desc.load([q0, 0])
            else:
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
            lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
            delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

            rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            if ALIGNED_BIAS:
                q_r = (q_local_offs & 7).to(tl.int64)
                q_m = (q_local_offs >> 3).to(tl.int64)
                col_al0 = e_al - (((q_offs[:, None] + 1) >> 3) << 3) + k0
                b_ptrs = (
                    Bias_rev_ptr + q_r[:, None] * sb_r + bias_base + q_m[:, None] * sb_s + col_al0 + n_offs[None, :]
                )
            else:
                b_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d
            bias_t = tl.trans(tl.load(b_ptrs, mask=bias_mask, other=0.0, eviction_policy="evict_first").to(tl.float32))
            qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
            valid_t = (
                (k_offs[:, None] >= first_k[None, :])
                & (k_offs[:, None] <= q_offs[None, :])
                & k_mask[:, None]
                & q_mask[None, :]
            )
            if HAS_PAD_MASK:
                valid_t = valid_t & vk[:, None]
            p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 + bias_t * _LOG2E - lse_log2[None, :]), 0.0)
            if WRITE_DV:
                dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
            if WRITE_DK:
                dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        # 2. Distant Q tiles: zero relative bias.
        if HAS_DISTANT:
            for q0 in range(q_distant_start, q_active_hi, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < q_chunk_end
                if USE_TMA:
                    q = q_desc.load([q0, 0])
                    do = do_desc.load([q0, 0])
                else:
                    q = tl.load(
                        Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        if WRITE_DK:
            dk_ptrs = dK_hq_ptr + b * sdk_b + h * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :]
            tl.store(dk_ptrs, dk.to(dK_hq_ptr.dtype.element_ty), mask=k_mask[:, None])
        if WRITE_DV:
            dv_ptrs = dV_hq_ptr + b * sdv_b + h * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :]
            tl.store(dv_ptrs, dv.to(dV_hq_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit(
        do_not_specialize=["S"],
    )
    def _reduce_gqa_dk_dv_kernel(
        dK_hq_ptr,
        dV_hq_ptr,
        dK_ptr,
        dV_ptr,
        S,
        scale,
        sdk_hq_b,
        sdk_hq_s,
        sdk_hq_h,
        sdv_hq_b,
        sdv_hq_s,
        sdv_hq_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BN: tl.constexpr,
        WRITE_DK: tl.constexpr,
        WRITE_DV: tl.constexpr,
        ADD_INTO_DST: tl.constexpr,
    ):
        """Atomic-free bitwise-deterministic GQA head-group reduction ``[B, S, H_Q, D] -> [B, S, H_KV, D]`` in fp32
        with fused ``scale`` multiplication on ``dK`` and optional accumulation into pre-populated distant grads."""
        k_blk = tl.program_id(0)
        bh_kv = tl.program_id(1)
        b = (bh_kv // H_KV).to(tl.int64)
        h_kv = (bh_kv % H_KV).to(tl.int64)

        k_offs = k_blk * BN + tl.arange(0, BN)
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)

        if WRITE_DK:
            acc_k = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            for g in tl.static_range(G):
                h = h_kv * G + g
                acc_k += tl.load(
                    dK_hq_ptr
                    + b * sdk_hq_b
                    + h * sdk_hq_h
                    + k_offs[:, None].to(tl.int64) * sdk_hq_s
                    + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            acc_k = acc_k * scale
            dk_ptrs = dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :]
            if ADD_INTO_DST:
                acc_k = acc_k + tl.load(dk_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dk_ptrs, acc_k.to(dK_ptr.dtype.element_ty), mask=k_mask[:, None])

        if WRITE_DV:
            acc_v = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            for g in tl.static_range(G):
                h = h_kv * G + g
                acc_v += tl.load(
                    dV_hq_ptr
                    + b * sdv_hq_b
                    + h * sdv_hq_h
                    + k_offs[:, None].to(tl.int64) * sdv_hq_s
                    + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            dv_ptrs = dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :]
            if ADD_INTO_DST:
                acc_v = acc_v + tl.load(dv_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dv_ptrs, acc_v.to(dV_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_dist",
            "extent",
            "sld_b",
            "sld_h",
            "sld_s",
        ],
    )
    def _merge_distant_local_fwd_kernel(
        O_tot_ptr,
        L_tot_ptr,
        O_dist_ptr,
        L_dist_ptr,
        q_idx_ptr,
        S,
        S_dist,
        extent,
        so_b,
        so_s,
        so_h,
        sod_b,
        sod_s,
        sod_h,
        sld_b,
        sld_h,
        sld_s,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """In-place fp32 LogSumExp merge of distant FlashAttention ``(O_dist, L_dist)`` into local ``(O_tot, L_tot)``
        for both dense ``[:, extent:]`` and packed varlen ``q_idx`` layouts."""
        t_blk = tl.program_id(0)
        t_offs = t_blk * BM + tl.arange(0, BM)
        t_mask = t_offs < S_dist
        d_offs = tl.arange(0, HEAD_DIM)

        if IS_VARLEN:
            h = tl.program_id(1).to(tl.int64)
            flat_q = tl.load(q_idx_ptr + t_offs.to(tl.int64), mask=t_mask, other=0).to(tl.int64)
            b = flat_q // S
            q = flat_q % S
            bh = b * H_Q + h
            l_tot_ptrs = L_tot_ptr + bh * S + q
            l_dist_ptrs = L_dist_ptr + h * sld_h + t_offs.to(tl.int64) * sld_s
            o_tot_ptrs = O_tot_ptr + b[:, None] * so_b + h * so_h + q[:, None] * so_s + d_offs[None, :]
            o_dist_ptrs = O_dist_ptr + t_offs[:, None].to(tl.int64) * sod_s + h * sod_h + d_offs[None, :]
        else:
            bh = tl.program_id(1).to(tl.int64)
            b = bh // H_Q
            h = bh % H_Q
            q = extent + t_offs.to(tl.int64)
            l_tot_ptrs = L_tot_ptr + bh * S + q
            l_dist_ptrs = L_dist_ptr + b * sld_b + h * sld_h + t_offs.to(tl.int64) * sld_s
            o_tot_ptrs = O_tot_ptr + b * so_b + h * so_h + q[:, None] * so_s + d_offs[None, :]
            o_dist_ptrs = O_dist_ptr + b * sod_b + h * sod_h + t_offs[:, None].to(tl.int64) * sod_s + d_offs[None, :]

        l_loc = tl.load(l_tot_ptrs, mask=t_mask, other=0.0).to(tl.float32)
        l_dst = tl.load(l_dist_ptrs, mask=t_mask, other=0.0).to(tl.float32)
        l_max = tl.maximum(l_loc, l_dst)
        l_merged = l_max + tl.log(1.0 + tl.exp(-tl.abs(l_loc - l_dst)))
        w_dist = tl.sigmoid(l_dst - l_loc)
        tl.store(l_tot_ptrs, l_merged, mask=t_mask)

        o_loc = tl.load(o_tot_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        o_dst = tl.load(o_dist_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        o_merged = o_loc + w_dist[:, None] * (o_dst - o_loc)
        tl.store(o_tot_ptrs, o_merged.to(O_tot_ptr.dtype.element_ty), mask=t_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "total_dist",
        ],
    )
    def _scatter_add_unique_kernel(
        Dst_ptr,
        Src_ptr,
        idx_ptr,
        S,
        total_dist,
        sd_b,
        sd_s,
        sd_h,
        ss_t,
        ss_h,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Atomic-free bitwise-deterministic fp32 scatter-add from packed ``[T_dist, H, D]`` into ``[B, S, H, D]``
        along strictly unique flat token indices ``idx``."""
        t_blk = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        t_offs = t_blk * BM + tl.arange(0, BM)
        t_mask = t_offs < total_dist
        d_offs = tl.arange(0, HEAD_DIM)

        flat_idx = tl.load(idx_ptr + t_offs.to(tl.int64), mask=t_mask, other=0).to(tl.int64)
        b = flat_idx // S
        s = flat_idx % S
        dst_ptrs = Dst_ptr + b[:, None] * sd_b + h * sd_h + s[:, None] * sd_s + d_offs[None, :]
        src_ptrs = Src_ptr + t_offs[:, None].to(tl.int64) * ss_t + h * ss_h + d_offs[None, :]

        dst_val = tl.load(dst_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        src_val = tl.load(src_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dst_ptrs, (dst_val + src_val).to(Dst_ptr.dtype.element_ty), mask=t_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "E",
            "sr_b",
            "sr_s",
            "sr_h",
            "ss_b",
            "ss_h",
            "ss_s",
        ],
    )
    def _rel_attn_fwd_onchip_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        R_ptr,
        P_rev_ptr,
        sinks_ptr,
        first_key_ptr,
        valid_k_ptr,
        O_ptr,
        L_ptr,
        S,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sr_b,
        sr_s,
        sr_h,
        ss_b,
        ss_h,
        ss_s,
        so_b,
        so_s,
        so_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        USE_TMA: tl.constexpr = False,
        USE_WARP_SPEC: tl.constexpr = False,
        D_REL: tl.constexpr = 16,
    ):
        """Single-pass batched FlashAttention-2 forward with on-chip rank-16 Toeplitz ``R @ P_rev`` contraction
        (zero ``bias_rev`` HBM materialization and zero Q-chunking)."""
        q_blk = tl.num_programs(0) - 1 - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q0 = q_blk * BM
        q_offs = q0 + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        r_base = b * sr_b + h * sr_h
        s_base = b * ss_b + h * ss_h
        o_base = b * so_b + h * so_h
        row_seq_base = b * S

        if USE_TMA:
            k_desc = tl.make_tensor_descriptor(
                K_ptr + k_base, shape=[S, HEAD_DIM], strides=[sk_s, 1], block_shape=[BN, HEAD_DIM]
            )
            v_desc = tl.make_tensor_descriptor(
                V_ptr + v_base, shape=[S, HEAD_DIM], strides=[sv_s, 1], block_shape=[BN, HEAD_DIM]
            )

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)
        sink_i = tl.load(sinks_ptr + s_base + q_offs.to(tl.int64) * ss_s, mask=q_mask, other=0.0).to(tl.float32)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, S)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q0 + BM <= S) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
        rev_base = E - 1 - q_offs[:, None]

        m_i = sink_i * _LOG2E
        l_i = tl.full((BM,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        scale_log2 = scale * _LOG2E

        # 1. Distant KV tiles: zero relative bias.
        if HAS_DISTANT:
            for k0 in range(k_start, near_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                if USE_TMA:
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                else:
                    k = tl.load(
                        K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    v = tl.load(
                        V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                qk_log2 = tl.where(valid, qk_log2, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                m_i = m_new

        # 2a. Near-left boundary tiles.
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk_log2 += r_c[:, None] * p_c
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_new

        # 2b. Near interior unmasked tiles: all pairs valid and 0 <= rev_d < E.
        if not HAS_PAD_MASK:
            if USE_TMA:
                if USE_WARP_SPEC:
                    for k0 in tl.range(full_start, full_end, BN, warp_specialize=True):
                        k = k_desc.load([k0, 0])
                        v = v_desc.load([k0, 0])
                        rev_d = rev_base + (k0 + n_offs)[None, :]
                        qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                        for c in tl.static_range(D_REL):
                            r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                            p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                            qk_log2 += r_c[:, None] * p_c
                        m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                        alpha = tl.exp2(m_i - m_new)
                        p = tl.exp2(qk_log2 - m_new[:, None])
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        acc = acc * alpha[:, None]
                        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                        m_i = m_new
                else:
                    for k0 in range(full_start, full_end, BN):
                        k = k_desc.load([k0, 0])
                        v = v_desc.load([k0, 0])
                        rev_d = rev_base + (k0 + n_offs)[None, :]
                        qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                        for c in tl.static_range(D_REL):
                            r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                            p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                            qk_log2 += r_c[:, None] * p_c
                        m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                        alpha = tl.exp2(m_i - m_new)
                        p = tl.exp2(qk_log2 - m_new[:, None])
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        acc = acc * alpha[:, None]
                        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                        m_i = m_new
            else:
                k_step = tl.cast(BN, tl.int64) * sk_s
                v_step = tl.cast(BN, tl.int64) * sv_s
                k_ptrs = K_ptr + k_base + (full_start + n_offs)[:, None].to(tl.int64) * sk_s + d_offs[None, :]
                v_ptrs = V_ptr + v_base + (full_start + n_offs)[:, None].to(tl.int64) * sv_s + d_offs[None, :]
                rev_d = rev_base + (full_start + n_offs)[None, :]
                for _k0 in range(full_start, full_end, BN):
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                        qk_log2 += r_c[:, None] * p_c
                    m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p = tl.exp2(qk_log2 - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None]
                    acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                    m_i = m_new
                    k_ptrs += k_step
                    v_ptrs += v_step
                    rev_d += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk_log2 += r_c[:, None] * p_c
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_new

        lse = (m_i + tl.log2(l_i)) * _LN2
        out = acc / l_i[:, None]
        tl.store(L_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), lse, mask=q_mask)
        tl.store(
            O_ptr + o_base + q_offs[:, None].to(tl.int64) * so_s + d_offs[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=q_mask[:, None],
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "E",
            "sr_b",
            "sr_s",
            "sr_h",
            "sdr_b",
            "sdr_s",
            "sdr_h",
            "sb_b",
            "sb_s",
            "sb_h",
        ],
    )
    def _rel_attn_bwd_dq_onchip_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        R_ptr,
        P_rev_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        first_key_ptr,
        valid_k_ptr,
        dQ_ptr,
        dR_ptr,
        dBias_rev_ptr,
        S,
        S_chunk,
        q_offset,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sr_b,
        sr_s,
        sr_h,
        sdo_b,
        sdo_s,
        sdo_h,
        sdq_b,
        sdq_s,
        sdq_h,
        sdr_b,
        sdr_s,
        sdr_h,
        sb_b,
        sb_s,
        sb_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        ADD_INTO_DQ: tl.constexpr = False,
        WRITE_DQ: tl.constexpr = True,
        WRITE_DR: tl.constexpr = False,
        WRITE_DBIAS: tl.constexpr = False,
        USE_TMA: tl.constexpr = False,
        D_REL: tl.constexpr = 16,
    ):
        """Atomic-free ``dQ`` + register-accumulated ``dR`` (and optional ``dBias_rev`` for ``dP``) backward using
        on-chip rank-16 Toeplitz ``R @ P_rev`` contraction with zero ``bias_rev`` HBM reads."""
        q_blk = tl.num_programs(0) - 1 - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        q_local_offs = q_local0 + tl.arange(0, BM)
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)
        c_offs = tl.arange(0, D_REL)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        r_base = b * sr_b + h * sr_h
        do_base = b * sdo_b + h * sdo_h
        bias_base = b * sb_b + h * sb_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        if USE_TMA:
            k_desc = tl.make_tensor_descriptor(
                K_ptr + k_base, shape=[S, HEAD_DIM], strides=[sk_s, 1], block_shape=[BN, HEAD_DIM]
            )
            v_desc = tl.make_tensor_descriptor(
                V_ptr + v_base, shape=[S, HEAD_DIM], strides=[sv_s, 1], block_shape=[BN, HEAD_DIM]
            )

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
        delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, q_offset + S_chunk)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q_local0 + BM <= S_chunk) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
        dbias_row_ptrs = dBias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
        rev_base = E - 1 - q_offs[:, None]
        scale_log2 = scale * _LOG2E

        dq = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        dr = tl.zeros((BM, D_REL), dtype=tl.float32)

        # 1. Distant KV tiles: zero relative bias, zero dR, zero dBias_rev.
        if HAS_DISTANT and WRITE_DQ:
            for k0 in range(k_start, near_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                if USE_TMA:
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                else:
                    k = tl.load(
                        K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    v = tl.load(
                        V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)

        # 2a. Near-left boundary tiles.
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk_log2 += r_c[:, None] * p_c
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
            if WRITE_DR:
                ds_bias = tl.where(bias_mask, ds, 0.0)
                for c in tl.static_range(D_REL):
                    p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                    dr_c = tl.sum(ds_bias * p_c, axis=1)
                    dr = tl.where(c_offs[None, :] == c, dr + dr_c[:, None], dr)
            if WRITE_DBIAS:
                tl.store(
                    dbias_row_ptrs + rev_d,
                    ds.to(dBias_rev_ptr.dtype.element_ty),
                    mask=bias_mask,
                    eviction_policy="evict_first",
                )

        # 2b. Near interior unmasked tiles.
        if not HAS_PAD_MASK:
            dbias_ptrs = dbias_row_ptrs + (rev_base + (full_start + n_offs)[None, :])
            if USE_TMA:
                for k0 in range(full_start, full_end, BN):
                    k = k_desc.load([k0, 0])
                    v = v_desc.load([k0, 0])
                    rev_d = rev_base + (k0 + n_offs)[None, :]
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                        qk_log2 += r_c[:, None] * p_c
                    p = tl.exp2(qk_log2 - lse_log2[:, None])
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    if WRITE_DQ:
                        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                    if WRITE_DR:
                        for c in tl.static_range(D_REL):
                            p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                            dr_c = tl.sum(ds * p_c, axis=1)
                            dr = tl.where(c_offs[None, :] == c, dr + dr_c[:, None], dr)
                    if WRITE_DBIAS:
                        tl.store(
                            dbias_ptrs,
                            ds.to(dBias_rev_ptr.dtype.element_ty),
                            eviction_policy="evict_first",
                        )
                        dbias_ptrs += BN
            else:
                k_step = tl.cast(BN, tl.int64) * sk_s
                v_step = tl.cast(BN, tl.int64) * sv_s
                k_ptrs = K_ptr + k_base + (full_start + n_offs)[:, None].to(tl.int64) * sk_s + d_offs[None, :]
                v_ptrs = V_ptr + v_base + (full_start + n_offs)[:, None].to(tl.int64) * sv_s + d_offs[None, :]
                rev_d = rev_base + (full_start + n_offs)[None, :]
                for _k0 in range(full_start, full_end, BN):
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                        qk_log2 += r_c[:, None] * p_c
                    p = tl.exp2(qk_log2 - lse_log2[:, None])
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    if WRITE_DQ:
                        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                    if WRITE_DR:
                        for c in tl.static_range(D_REL):
                            p_c = tl.load(P_rev_ptr + c * E + rev_d).to(tl.float32)
                            dr_c = tl.sum(ds * p_c, axis=1)
                            dr = tl.where(c_offs[None, :] == c, dr + dr_c[:, None], dr)
                    if WRITE_DBIAS:
                        tl.store(
                            dbias_ptrs,
                            ds.to(dBias_rev_ptr.dtype.element_ty),
                            eviction_policy="evict_first",
                        )
                        dbias_ptrs += BN
                    k_ptrs += k_step
                    v_ptrs += v_step
                    rev_d += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk_log2 += r_c[:, None] * p_c
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
            if WRITE_DR:
                ds_bias = tl.where(bias_mask, ds, 0.0)
                for c in tl.static_range(D_REL):
                    p_c = tl.load(P_rev_ptr + c * E + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                    dr_c = tl.sum(ds_bias * p_c, axis=1)
                    dr = tl.where(c_offs[None, :] == c, dr + dr_c[:, None], dr)
            if WRITE_DBIAS:
                tl.store(
                    dbias_row_ptrs + rev_d,
                    ds.to(dBias_rev_ptr.dtype.element_ty),
                    mask=bias_mask,
                    eviction_policy="evict_first",
                )

        if WRITE_DQ:
            dq = dq * scale
            dq_ptrs = dQ_ptr + b * sdq_b + h * sdq_h + q_offs[:, None].to(tl.int64) * sdq_s + d_offs[None, :]
            if ADD_INTO_DQ:
                dq = dq + tl.load(dq_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dq_ptrs, dq.to(dQ_ptr.dtype.element_ty), mask=q_mask[:, None])
        if WRITE_DR:
            dr_ptrs = dR_ptr + b * sdr_b + h * sdr_h + q_offs[:, None].to(tl.int64) * sdr_s + c_offs[None, :]
            tl.store(dr_ptrs, dr.to(dR_ptr.dtype.element_ty), mask=q_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "E",
            "sr_b",
            "sr_s",
            "sr_h",
        ],
    )
    def _rel_attn_bwd_dk_dv_split_q_onchip_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        R_ptr,
        P_rev_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_hq_ptr,
        dV_hq_ptr,
        S,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sr_b,
        sr_s,
        sr_h,
        sdo_b,
        sdo_s,
        sdo_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        WRITE_DK: tl.constexpr = True,
        WRITE_DV: tl.constexpr = True,
        USE_TMA: tl.constexpr = False,
        REORDER: tl.constexpr = False,
        D_REL: tl.constexpr = 16,
    ):
        """Single-pass GQA-parallel ``dK_hq``/``dV_hq`` backward using on-chip rank-16 Toeplitz ``R @ P_rev``
        contraction in transposed ``[BN, BM]`` layout (zero ``bias_rev`` HBM and zero Q-chunking)."""
        if REORDER:
            pid = tl.program_id(0)
            b = tl.program_id(1)
            k_blk = pid // H_Q
            h = pid % H_Q
            bh = b * H_Q + h
        else:
            k_blk = tl.program_id(0)
            bh = tl.program_id(1)
            b = bh // H_Q
            h = bh % H_Q
        b = b.to(tl.int64)
        h = h.to(tl.int64)
        h_kv = h // G

        k0 = k_blk * BN
        n_offs = tl.arange(0, BN)
        k_offs = k0 + n_offs
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        m_offs = tl.arange(0, BM)

        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        q_base = b * sq_b + h * sq_h
        r_base = b * sr_b + h * sr_h
        do_base = b * sdo_b + h * sdo_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        if USE_TMA:
            q_desc = tl.make_tensor_descriptor(
                Q_ptr + q_base, shape=[S, HEAD_DIM], strides=[sq_s, 1], block_shape=[BM, HEAD_DIM]
            )
            do_desc = tl.make_tensor_descriptor(
                dO_ptr + do_base, shape=[S, HEAD_DIM], strides=[sdo_s, 1], block_shape=[BM, HEAD_DIM]
            )

        k = tl.load(
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_active_lo = tl.minimum(k0, S)
        q_active_hi = tl.maximum(tl.minimum(tl.max(last_q, axis=0) + 1, S), q_active_lo)
        has_work = q_active_hi > q_active_lo
        q_start = (q_active_lo // BM) * BM
        q_start = tl.where(has_work, tl.minimum(q_start, q_active_hi), q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + BN - 1 + E)
        q_distant_start = tl.cdiv(tl.maximum(near_q_hi, 0), BM) * BM
        q_distant_start = tl.where(
            has_work, tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi), q_active_hi
        )

        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start = tl.cdiv(tl.maximum(q_full_lo_raw, 0), BM) * BM
            q_full_hi_raw = tl.minimum(tl.minimum(min_last_q + 1, k0 + E), q_distant_start)
            q_full_end_cand = (tl.maximum(q_full_hi_raw, 0) // BM) * BM
            can_unmask = has_work & (k0 + BN <= S) & (q_full_end_cand > q_full_start)
            q_full_start = tl.minimum(q_full_start, q_distant_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_full_start)

        dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        scale_log2 = scale * _LOG2E
        q_step = tl.cast(BM, tl.int64) * sq_s
        do_step = tl.cast(BM, tl.int64) * sdo_s
        r_step = tl.cast(BM, tl.int64) * sr_s

        # 1a. Near-left / diagonal masked Q tiles.
        for q0 in range(q_start, q_full_start, BM):
            q_offs = q0 + m_offs
            q_mask = q_offs < S
            if USE_TMA:
                q = q_desc.load([q0, 0])
                do = do_desc.load([q0, 0])
            else:
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
            lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
            delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

            rev_d_t = (E - 1 - q_offs[None, :]) + k_offs[:, None]
            bias_mask_t = (rev_d_t >= 0) & (rev_d_t < E) & k_mask[:, None] & q_mask[None, :]
            r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
            qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t, mask=bias_mask_t, other=0.0).to(tl.float32)
                qk_t_log2 += p_c_t * r_c[None, :]
            valid_t = (
                (k_offs[:, None] >= first_k[None, :])
                & (k_offs[:, None] <= q_offs[None, :])
                & k_mask[:, None]
                & q_mask[None, :]
            )
            if HAS_PAD_MASK:
                valid_t = valid_t & vk[:, None]
            p_t = tl.where(valid_t, tl.exp2(qk_t_log2 - lse_log2[None, :]), 0.0)
            if WRITE_DV:
                dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
            if WRITE_DK:
                dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        # 1b. Near interior unmasked Q tiles.
        if not HAS_PAD_MASK:
            lse_ptrs = L_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
            delta_ptrs = delta_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
            r_row_ptrs = R_ptr + r_base + (q_full_start + m_offs).to(tl.int64) * sr_s
            rev_d_t = (E - 1 - (q_full_start + m_offs)[None, :]) + k_offs[:, None]
            if USE_TMA:
                for q0 in range(q_full_start, q_full_end, BM):
                    q = q_desc.load([q0, 0])
                    do = do_desc.load([q0, 0])
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t).to(tl.float32)
                        qk_t_log2 += p_c_t * r_c[None, :]
                    p_t = tl.exp2(qk_t_log2 - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    lse_ptrs += BM
                    delta_ptrs += BM
                    r_row_ptrs += r_step
                    rev_d_t -= BM
            else:
                q_ptrs = Q_ptr + q_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sq_s + d_offs[None, :]
                do_ptrs = dO_ptr + do_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sdo_s + d_offs[None, :]
                for _q0 in range(q_full_start, q_full_end, BM):
                    q = tl.load(q_ptrs)
                    do = tl.load(do_ptrs)
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t).to(tl.float32)
                        qk_t_log2 += p_c_t * r_c[None, :]
                    p_t = tl.exp2(qk_t_log2 - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    q_ptrs += q_step
                    do_ptrs += do_step
                    lse_ptrs += BM
                    delta_ptrs += BM
                    r_row_ptrs += r_step
                    rev_d_t -= BM

        # 1c. Near-right boundary Q tiles.
        for q0 in range(q_full_end, q_distant_start, BM):
            q_offs = q0 + m_offs
            q_mask = q_offs < S
            if USE_TMA:
                q = q_desc.load([q0, 0])
                do = do_desc.load([q0, 0])
            else:
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
            lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
            delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

            rev_d_t = (E - 1 - q_offs[None, :]) + k_offs[:, None]
            bias_mask_t = (rev_d_t >= 0) & (rev_d_t < E) & k_mask[:, None] & q_mask[None, :]
            r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
            qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
            for c in tl.static_range(D_REL):
                r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t, mask=bias_mask_t, other=0.0).to(tl.float32)
                qk_t_log2 += p_c_t * r_c[None, :]
            valid_t = (
                (k_offs[:, None] >= first_k[None, :])
                & (k_offs[:, None] <= q_offs[None, :])
                & k_mask[:, None]
                & q_mask[None, :]
            )
            if HAS_PAD_MASK:
                valid_t = valid_t & vk[:, None]
            p_t = tl.where(valid_t, tl.exp2(qk_t_log2 - lse_log2[None, :]), 0.0)
            if WRITE_DV:
                dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
            if WRITE_DK:
                dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        # 2. Distant Q tiles: zero relative bias.
        if HAS_DISTANT:
            for q0 in range(q_distant_start, q_active_hi, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < S
                if USE_TMA:
                    q = q_desc.load([q0, 0])
                    do = do_desc.load([q0, 0])
                else:
                    q = tl.load(
                        Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        if WRITE_DK:
            dk_ptrs = dK_hq_ptr + b * sdk_b + h * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :]
            tl.store(dk_ptrs, dk.to(dK_hq_ptr.dtype.element_ty), mask=k_mask[:, None])
        if WRITE_DV:
            dv_ptrs = dV_hq_ptr + b * sdv_b + h * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :]
            tl.store(dv_ptrs, dv.to(dV_hq_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S",
            "E",
            "sr_b",
            "sr_s",
            "sr_h",
        ],
    )
    def _rel_attn_bwd_dk_dv_onchip_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        R_ptr,
        P_rev_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_ptr,
        dV_ptr,
        S,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sr_b,
        sr_s,
        sr_h,
        sdo_b,
        sdo_s,
        sdo_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        HAS_DISTANT: tl.constexpr = True,
        ADD_INTO_DK_DV: tl.constexpr = False,
        WRITE_DK: tl.constexpr = True,
        WRITE_DV: tl.constexpr = True,
        D_REL: tl.constexpr = 16,
    ):
        """Single-pass atomic-free ``dK``/``dV`` backward reducing across ``G`` query heads per KV head using on-chip
        rank-16 Toeplitz ``R @ P_rev`` contraction (zero ``bias_rev`` HBM and zero Q-chunking)."""
        k_blk = tl.program_id(0)
        bh_kv = tl.program_id(1)
        b = (bh_kv // H_KV).to(tl.int64)
        h_kv = (bh_kv % H_KV).to(tl.int64)

        k0 = k_blk * BN
        n_offs = tl.arange(0, BN)
        k_offs = k0 + n_offs
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        m_offs = tl.arange(0, BM)

        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        row_seq_base = b * S

        k = tl.load(
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_active_lo = tl.minimum(k0, S)
        q_active_hi = tl.maximum(tl.minimum(tl.max(last_q, axis=0) + 1, S), q_active_lo)
        has_work = q_active_hi > q_active_lo
        q_start = (q_active_lo // BM) * BM
        q_start = tl.where(has_work, tl.minimum(q_start, q_active_hi), q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + BN - 1 + E)
        q_distant_start = tl.cdiv(tl.maximum(near_q_hi, 0), BM) * BM
        q_distant_start = tl.where(
            has_work, tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi), q_active_hi
        )

        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start = tl.cdiv(tl.maximum(q_full_lo_raw, 0), BM) * BM
            q_full_hi_raw = tl.minimum(tl.minimum(min_last_q + 1, k0 + E), q_distant_start)
            q_full_end_cand = (tl.maximum(q_full_hi_raw, 0) // BM) * BM
            can_unmask = has_work & (k0 + BN <= S) & (q_full_end_cand > q_full_start)
            q_full_start = tl.minimum(q_full_start, q_distant_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_full_start)

        dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        scale_log2 = scale * _LOG2E
        q_step = tl.cast(BM, tl.int64) * sq_s
        do_step = tl.cast(BM, tl.int64) * sdo_s
        r_step = tl.cast(BM, tl.int64) * sr_s

        for g in range(0, G):
            h = h_kv * G + g
            bh_seq_base = (b * H_Q + h) * S
            q_base = b * sq_b + h * sq_h
            do_base = b * sdo_b + h * sdo_h
            r_base = b * sr_b + h * sr_h

            # 1a. Near-left / diagonal masked Q tiles.
            for q0 in range(q_start, q_full_start, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < S
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                rev_d_t = (E - 1 - q_offs[None, :]) + k_offs[:, None]
                bias_mask_t = (rev_d_t >= 0) & (rev_d_t < E) & k_mask[:, None] & q_mask[None, :]
                r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
                qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                for c in tl.static_range(D_REL):
                    r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                    p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t, mask=bias_mask_t, other=0.0).to(tl.float32)
                    qk_t_log2 += p_c_t * r_c[None, :]
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t_log2 - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

            # 1b. Near interior unmasked Q tiles.
            if not HAS_PAD_MASK:
                q_ptrs = Q_ptr + q_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sq_s + d_offs[None, :]
                do_ptrs = dO_ptr + do_base + (q_full_start + m_offs)[:, None].to(tl.int64) * sdo_s + d_offs[None, :]
                lse_ptrs = L_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
                delta_ptrs = delta_ptr + bh_seq_base + (q_full_start + m_offs).to(tl.int64)
                r_row_ptrs = R_ptr + r_base + (q_full_start + m_offs).to(tl.int64) * sr_s
                rev_d_t = (E - 1 - (q_full_start + m_offs)[None, :]) + k_offs[:, None]
                for _q0 in range(q_full_start, q_full_end, BM):
                    q = tl.load(q_ptrs)
                    do = tl.load(do_ptrs)
                    lse_log2 = tl.load(lse_ptrs) * _LOG2E
                    delta = tl.load(delta_ptrs)
                    qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                    for c in tl.static_range(D_REL):
                        r_c = tl.load(r_row_ptrs + c).to(tl.float32) * _LOG2E
                        p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t).to(tl.float32)
                        qk_t_log2 += p_c_t * r_c[None, :]
                    p_t = tl.exp2(qk_t_log2 - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)
                    q_ptrs += q_step
                    do_ptrs += do_step
                    lse_ptrs += BM
                    delta_ptrs += BM
                    r_row_ptrs += r_step
                    rev_d_t -= BM

            # 1c. Near-right boundary Q tiles.
            for q0 in range(q_full_end, q_distant_start, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < S
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                rev_d_t = (E - 1 - q_offs[None, :]) + k_offs[:, None]
                bias_mask_t = (rev_d_t >= 0) & (rev_d_t < E) & k_mask[:, None] & q_mask[None, :]
                r_row_ptrs = R_ptr + r_base + q_offs.to(tl.int64) * sr_s
                qk_t_log2 = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                for c in tl.static_range(D_REL):
                    r_c = tl.load(r_row_ptrs + c, mask=q_mask, other=0.0).to(tl.float32) * _LOG2E
                    p_c_t = tl.load(P_rev_ptr + c * E + rev_d_t, mask=bias_mask_t, other=0.0).to(tl.float32)
                    qk_t_log2 += p_c_t * r_c[None, :]
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(qk_t_log2 - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

            # 2. Distant Q tiles: zero relative bias.
            if HAS_DISTANT:
                for q0 in range(q_distant_start, q_active_hi, BM):
                    q_offs = q0 + m_offs
                    q_mask = q_offs < S
                    q = tl.load(
                        Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                    delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                    first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                    qk_t = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION)
                    valid_t = (
                        (k_offs[:, None] >= first_k[None, :])
                        & (k_offs[:, None] <= q_offs[None, :])
                        & k_mask[:, None]
                        & q_mask[None, :]
                    )
                    if HAS_PAD_MASK:
                        valid_t = valid_t & vk[:, None]
                    p_t = tl.where(valid_t, tl.exp2(qk_t * scale_log2 - lse_log2[None, :]), 0.0)
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, acc=dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                        dk = tl.dot(ds_t.to(q.dtype), q, acc=dk, input_precision=INPUT_PRECISION)

        if WRITE_DK:
            dk = dk * scale
            dk_ptrs = dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :]
            if ADD_INTO_DK_DV:
                dk = dk + tl.load(dk_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dk_ptrs, dk.to(dK_ptr.dtype.element_ty), mask=k_mask[:, None])
        if WRITE_DV:
            dv_ptrs = dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :]
            if ADD_INTO_DK_DV:
                dv = dv + tl.load(dv_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            tl.store(dv_ptrs, dv.to(dV_ptr.dtype.element_ty), mask=k_mask[:, None])


def _default_rel_attn_profile(dtype: torch.dtype, device: torch.device, head_dim: int = 128) -> _RelAttnProfile:
    if dtype == torch.float32:
        return _RelAttnProfile((32, 32, 4, 2), (32, 32, 4, 2), (32, 32, 4, 2), False)
    major, _ = _device_capability(device)
    if major == 9:
        env_aligned = env_str(_REL_ATTN_ALIGNED_BIAS_ENV, "0").strip().lower()
        use_aligned = env_aligned in ("1", "true", "yes", "on")
        # Hopper's verified tiles avoid a cold search.
        dk_cfg = (64, 64, 4, 3) if head_dim <= 64 else (64, 64, 8, 2)
        return _RelAttnProfile((128, 64, 8, 3), (128, 64, 8, 3), dk_cfg, use_aligned)
    return _RelAttnProfile((64, 64, 4, 2), (64, 64, 4, 2), (64, 64, 4, 2), False)


def _rel_attn_bench_enabled() -> bool:
    """Whether full online Hopper relative-attention tile grid search is opted in via
    ``HALO_INKLING2_REL_ATTN_BENCH=1``."""
    return env_str(_REL_ATTN_BENCH_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _rel_attn_auto_enabled() -> bool:
    """Whether the fast Hopper variant parity+speed gate (TMA, warp specialization, GQA split-Q backward, and
    aligned bias vs the zero-search incumbent) is enabled (default on; opt out via ``HALO_INKLING2_REL_ATTN_AUTO=0``)."""
    return env_str(_REL_ATTN_AUTO_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _rel_attn_parity_ok(got: torch.Tensor, ref: torch.Tensor, *, rtol: float = 2.5e-2, atol: float = 3e-2) -> bool:
    got_f = got.float()
    ref_f = ref.float()
    if not bool(torch.isfinite(got_f).all().item()):
        return False
    diff = (got_f - ref_f).abs()
    return bool((diff <= atol + rtol * ref_f.abs()).all().item())


def _verify_cuda_graph_capture_ok(device: torch.device, fn: Callable[[], None]) -> bool:
    """Verify a Triton candidate captures and replays cleanly under ``torch.cuda.graph`` (guards TMA allocator)."""
    try:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        graph.replay()
        torch.cuda.synchronize(device)
        return True
    except Exception:
        return False


def _select_rel_attn_profile(dtype: torch.dtype, device: torch.device, head_dim: int) -> _RelAttnProfile:
    """Select the fastest parity-verified Hopper relative-attention kernel profile once per
    ``(device, dtype, head_dim)``: compares the zero-search incumbent against Hopper TMA, warp specialization,
    GQA split-Q ``dK/dV`` + deterministic reduction, and 16-byte-aligned 8-residue bias."""
    default = _default_rel_attn_profile(dtype, device, head_dim)
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in _DISTANT_FA_DTYPES
        or os.environ.get("TRITON_INTERPRET", "0") == "1"
    ):
        return default
    major, _ = _device_capability(device)
    if major != 9:
        return default
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    bench_enabled = _rel_attn_bench_enabled()
    auto_enabled = _rel_attn_auto_enabled()
    key = (dev_idx, dtype, head_dim)
    cached = _rel_attn_profile_cache.get(key)
    if cached is not None:
        return cached
    if (not bench_enabled and not auto_enabled) or _is_cuda_graph_capturing():
        if not bench_enabled and not auto_enabled:
            _rel_attn_profile_cache[key] = default
            if key not in _rel_attn_profile_logged:
                _rel_attn_profile_logged.add(key)
                logger.info(
                    f"Inkling 2 relative-attn SM90 zero-search default on (cuda:{dev_idx}, {dtype}, D={head_dim}): "
                    f"fwd={default.fwd_cfg}, bwd_dq={default.dq_cfg}, bwd_dkdv={default.dk_cfg}, "
                    f"aligned_bias={default.use_aligned_bias}."
                )
        return default

    env_aligned = env_str(_REL_ATTN_ALIGNED_BIAS_ENV, "auto").strip().lower()
    env_split_q = env_str(_REL_ATTN_SPLIT_Q_ENV, "auto").strip().lower()
    env_tma = env_str(_REL_ATTN_TMA_ENV, "auto").strip().lower()
    allow_tma = env_tma not in ("0", "false", "no", "off") and _ensure_triton_tma_allocator()
    allow_split_q = env_split_q not in ("0", "false", "no", "off")

    fwd_cands: list[tuple[tuple[int, int, int, int], bool, bool]] = [(default.fwd_cfg, False, False)]
    if bench_enabled:
        for cfg in ((128, 64, 8, 2), (64, 64, 4, 2), (128, 64, 4, 3), (128, 128, 8, 3)):
            if cfg != default.fwd_cfg:
                fwd_cands.append((cfg, False, False))
    if allow_tma:
        # Note: Triton 3.6's warp_specialize=True triggers an MLIR scf.for destruction error
        # on _rel_attn_fwd_kernel; keep only the clean 2D TMA configs here.
        fwd_cands.extend(
            [
                ((128, 64, 8, 3), True, False),
                ((128, 128, 8, 3), True, False),
            ]
        )

    dq_cands: list[tuple[tuple[int, int, int, int], bool]] = [(default.dq_cfg, False)]
    if bench_enabled:
        for cfg in ((64, 64, 4, 3), (128, 64, 4, 3)):
            if cfg != default.dq_cfg:
                dq_cands.append((cfg, False))
    if allow_tma:
        dq_cands.extend([((128, 64, 8, 3), True), ((128, 64, 8, 2), True)])

    dk_cands: list[tuple[tuple[int, int, int, int], bool, bool]] = [(default.dk_cfg, False, False)]
    if default.dk_cfg != (64, 64, 4, 3):
        dk_cands.append(((64, 64, 4, 3), False, False))
    if bench_enabled:
        for cfg in ((64, 64, 8, 2), (64, 64, 4, 3), (128, 64, 8, 2), (64, 128, 4, 3)):
            if (cfg, False, False) not in dk_cands:
                dk_cands.append((cfg, False, False))
    if allow_split_q:
        dk_cands.extend(
            [
                ((64, 64, 4, 3), True, False),
                ((64, 128, 4, 3), True, False),
            ]
        )
        if allow_tma:
            dk_cands.extend(
                [
                    ((64, 64, 4, 3), True, True),
                    ((64, 128, 8, 2), True, True),
                ]
            )

    try:
        # 1. Exact fp32 packed multi-doc parity reference (B=1, H_Q=8, H_KV=2, S=256, E=64).
        pb, ph_q, ph_kv, ps, pe = 1, 8, 2, 256, 64
        pg = ph_q // ph_kv
        pscale = head_dim**-0.5
        pgen = torch.Generator(device="cpu").manual_seed(808)
        pq_base = (torch.randn((pb, ps, ph_q, head_dim), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        pk_base = (torch.randn((pb, ps, ph_kv, head_dim), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        pv_base = (torch.randn((pb, ps, ph_kv, head_dim), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        pr_base = (torch.randn((pb, ps, ph_q, REL_BIAS_DIM), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        pp_base = (torch.randn((REL_BIAS_DIM, pe), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        psink_base = (torch.randn((pb, ps, ph_q), generator=pgen) * 0.2).to(device=device, dtype=dtype)
        pdo_base = (torch.randn((pb, ps, ph_q, head_dim), generator=pgen) * 0.25).to(device=device, dtype=dtype)
        ppos = torch.cat([torch.arange(140), torch.arange(ps - 140)]).unsqueeze(0).to(device=device)
        pfk, plq = _document_bounds(ppos, pe, pb, ps)

        with torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
            q_r = pq_base.transpose(1, 2).float().detach().requires_grad_(True)
            k_r = pk_base.transpose(1, 2).float().detach().requires_grad_(True)
            v_r = pv_base.transpose(1, 2).float().detach().requires_grad_(True)
            r_r = pr_base.float().detach().requires_grad_(True)
            p_r = pp_base.float().detach().requires_grad_(True)
            s_r = psink_base.transpose(1, 2).unsqueeze(-1).float().detach().requires_grad_(True)
            ref_o, ref_lse = _eager_local_window_fwd_and_bwd(q_r, k_r, v_r, r_r, p_r, s_r, pfk, pscale)
            ref_dq_bhsd, ref_dk_bhsd, ref_dv_bhsd, ref_dr = torch.autograd.grad(
                ref_o, (q_r, k_r, v_r, r_r), pdo_base.float()
            )
            ref_dq = ref_dq_bhsd.transpose(1, 2).detach()
            ref_dk = ref_dk_bhsd.transpose(1, 2).detach()
            ref_dv = ref_dv_bhsd.transpose(1, 2).detach()
            ref_dr = ref_dr.detach()
            ref_o = ref_o.detach()
            ref_lse = ref_lse.detach()
            ref_delta = (ref_o * pdo_base.float()).sum(dim=-1).transpose(1, 2).reshape(pb * ph_q, ps).contiguous()

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            pq = pq_base.transpose(1, 2)
            pk = pk_base.transpose(1, 2)
            pv = pv_base.transpose(1, 2)
            psinks_3d = psink_base.transpose(1, 2)
            pp_rev = pp_base.flip(-1).contiguous()
            pp_sh = _cached_p_shifted(pp_rev)
            pbias, _ = _materialize_bias_rev_chunk(pr_base, pp_rev, 0, ps)
            pbias_al, _ = _materialize_bias_aligned_chunk(pr_base, pp_sh, 0, ps)
            pout = torch.empty((pb, ps, ph_q, head_dim), device=device, dtype=dtype)
            plse = torch.empty((pb * ph_q, ps), device=device, dtype=torch.float32)
            pdq = torch.empty_like(pout)
            pdk = torch.empty((pb, ps, ph_kv, head_dim), device=device, dtype=dtype)
            pdv = torch.empty_like(pdk)
            pdk_hq = torch.empty((pb, ps, ph_q, head_dim), device=device, dtype=dtype)
            pdv_hq = torch.empty_like(pdk_hq)
            pdbias = torch.zeros_like(pbias)
            pdbias_al = torch.zeros_like(pbias_al)

            # 2. Live-shape timing tensors (Inkling-2-Mini sliding geometry: H_Q=24, H_KV=8, S=2048, E=1024).
            b_size, h_q, h_kv, seq_len, extent = 1, 24, 8, 2048, MAX_REL_EXTENT
            groups = h_q // h_kv
            scale = head_dim**-0.5
            q = torch.randn((b_size, seq_len, h_q, head_dim), device=device, dtype=dtype).transpose(1, 2)
            k = torch.randn((b_size, seq_len, h_kv, head_dim), device=device, dtype=dtype).transpose(1, 2)
            v = torch.randn((b_size, seq_len, h_kv, head_dim), device=device, dtype=dtype).transpose(1, 2)
            do = torch.randn((b_size, seq_len, h_q, head_dim), device=device, dtype=dtype)
            r = torch.randn((b_size, seq_len, h_q, REL_BIAS_DIM), device=device, dtype=dtype)
            p_rev = torch.randn((REL_BIAS_DIM, extent), device=device, dtype=dtype)
            p_sh = _cached_p_shifted(p_rev)
            sinks_3d = torch.zeros((b_size, h_q, seq_len), device=device, dtype=dtype)
            pos = torch.arange(seq_len, device=device).unsqueeze(0)
            first_k, last_q = _document_bounds(pos, extent, b_size, seq_len)
            out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=dtype)
            lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
            delta = torch.zeros((b_size * h_q, seq_len), device=device, dtype=torch.float32)
            dq_buf = torch.empty_like(out)
            dk_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=dtype)
            dv_buf = torch.empty_like(dk_buf)
            dk_hq_buf = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=dtype)
            dv_hq_buf = torch.empty_like(dk_hq_buf)
            bias_bhsd, _ = _materialize_bias_rev_chunk(r, p_rev, 0, seq_len)
            dbias_bhsd = torch.zeros_like(bias_bhsd)

            def _time_ms(fn: Callable[[], None], iters: int = 3) -> float:
                fn()
                torch.cuda.synchronize(device)
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(iters):
                    fn()
                t1.record()
                torch.cuda.synchronize(device)
                return t0.elapsed_time(t1) / iters

            tma_graph_checked = False
            tma_graph_ok = True

            fwd_notes: list[str] = []
            best_fwd, best_tma_fwd, best_ws_fwd, best_fwd_ms = default.fwd_cfg, False, False, float("inf")
            for cfg, use_tma, use_ws in fwd_cands:
                bm, bn, nw, ns = cfg
                if use_tma and not (
                    tma_graph_ok
                    and _tensor_supports_tma_2d(pk, 0, 1, 2)
                    and _tensor_supports_tma_2d(pv, 0, 1, 2)
                    and _tensor_supports_tma_2d(k, 0, 1, 2)
                    and _tensor_supports_tma_2d(v, 0, 1, 2)
                ):
                    continue
                tag = f"{bm}x{bn}w{nw}s{ns}{'_tma' if use_tma else ''}{'_ws' if use_ws else ''}"
                try:

                    def _probe_fwd(bm=bm, bn=bn, nw=nw, ns=ns, ut=use_tma, uw=use_ws) -> None:
                        _rel_attn_fwd_kernel[(triton.cdiv(ps, bm), pb * ph_q)](
                            pq,
                            pk,
                            pv,
                            pbias,
                            psinks_3d,
                            pfk,
                            pfk,
                            pout,
                            plse,
                            ps,
                            ps,
                            0,
                            pe,
                            pscale,
                            pq.stride(0),
                            pq.stride(1),
                            pq.stride(2),
                            pk.stride(0),
                            pk.stride(1),
                            pk.stride(2),
                            pv.stride(0),
                            pv.stride(1),
                            pv.stride(2),
                            0,
                            pbias.stride(0),
                            pbias.stride(2),
                            pbias.stride(1),
                            psinks_3d.stride(0),
                            psinks_3d.stride(1),
                            psinks_3d.stride(2),
                            pout.stride(0),
                            pout.stride(1),
                            pout.stride(2),
                            H_Q=ph_q,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BM=bm,
                            BN=bn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            ALIGNED_BIAS=False,
                            USE_TMA=ut,
                            USE_WARP_SPEC=uw,
                            num_warps=nw,
                            num_stages=ns,
                        )

                    _probe_fwd()
                    if not (_rel_attn_parity_ok(pout, ref_o) and _rel_attn_parity_ok(plse, ref_lse)):
                        fwd_notes.append(f"{tag}=parity_fail")
                        continue
                    if use_tma and not tma_graph_checked:
                        tma_graph_checked = True
                        tma_graph_ok = _verify_cuda_graph_capture_ok(device, _probe_fwd)
                        if not tma_graph_ok:
                            fwd_notes.append(f"{tag}=graph_fail")
                            continue
                    ms = _time_ms(
                        lambda bm=bm, bn=bn, nw=nw, ns=ns, ut=use_tma, uw=use_ws: _rel_attn_fwd_kernel[
                            (triton.cdiv(seq_len, bm), h_q)
                        ](
                            q,
                            k,
                            v,
                            bias_bhsd,
                            sinks_3d,
                            first_k,
                            first_k,
                            out,
                            lse,
                            seq_len,
                            seq_len,
                            0,
                            extent,
                            scale,
                            q.stride(0),
                            q.stride(1),
                            q.stride(2),
                            k.stride(0),
                            k.stride(1),
                            k.stride(2),
                            v.stride(0),
                            v.stride(1),
                            v.stride(2),
                            0,
                            bias_bhsd.stride(0),
                            bias_bhsd.stride(2),
                            bias_bhsd.stride(1),
                            sinks_3d.stride(0),
                            sinks_3d.stride(1),
                            sinks_3d.stride(2),
                            out.stride(0),
                            out.stride(1),
                            out.stride(2),
                            H_Q=h_q,
                            G=groups,
                            HEAD_DIM=head_dim,
                            BM=bm,
                            BN=bn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            ALIGNED_BIAS=False,
                            USE_TMA=ut,
                            USE_WARP_SPEC=uw,
                            num_warps=nw,
                            num_stages=ns,
                        )
                    )
                    fwd_notes.append(f"{tag}={ms * 1000.0:.1f}us")
                    if ms < best_fwd_ms:
                        best_fwd_ms, best_fwd, best_tma_fwd, best_ws_fwd = ms, cfg, use_tma, use_ws
                except Exception as exc:
                    fwd_notes.append(f"{tag}=err({type(exc).__name__})")
                    continue

            dq_notes: list[str] = []
            best_dq, best_tma_dq, best_dq_ms = default.dq_cfg, False, float("inf")
            for cfg, use_tma in dq_cands:
                bm, bn, nw, ns = cfg
                if use_tma and not (
                    tma_graph_ok
                    and _tensor_supports_tma_2d(pk, 0, 1, 2)
                    and _tensor_supports_tma_2d(pv, 0, 1, 2)
                    and _tensor_supports_tma_2d(k, 0, 1, 2)
                    and _tensor_supports_tma_2d(v, 0, 1, 2)
                ):
                    continue
                tag = f"{bm}x{bn}w{nw}s{ns}{'_tma' if use_tma else ''}"
                try:
                    pdbias.zero_()
                    _rel_attn_bwd_dq_kernel[(triton.cdiv(ps, bm), pb * ph_q)](
                        pq,
                        pk,
                        pv,
                        pdo_base,
                        ref_lse,
                        ref_delta,
                        pbias,
                        pfk,
                        pfk,
                        pdq,
                        pdbias,
                        ps,
                        ps,
                        0,
                        pe,
                        pscale,
                        pq.stride(0),
                        pq.stride(1),
                        pq.stride(2),
                        pk.stride(0),
                        pk.stride(1),
                        pk.stride(2),
                        pv.stride(0),
                        pv.stride(1),
                        pv.stride(2),
                        pdo_base.stride(0),
                        pdo_base.stride(1),
                        pdo_base.stride(2),
                        0,
                        pbias.stride(0),
                        pbias.stride(2),
                        pbias.stride(1),
                        pdq.stride(0),
                        pdq.stride(1),
                        pdq.stride(2),
                        H_Q=ph_q,
                        G=pg,
                        HEAD_DIM=head_dim,
                        BM=bm,
                        BN=bn,
                        HAS_PAD_MASK=False,
                        INPUT_PRECISION="tf32",
                        HAS_DISTANT=False,
                        ADD_INTO_DQ=False,
                        WRITE_DQ=True,
                        WRITE_DBIAS=True,
                        ALIGNED_BIAS=False,
                        USE_TMA=use_tma,
                        num_warps=nw,
                        num_stages=ns,
                    )
                    pdr_got = (
                        torch.mm(pdbias.view(-1, pe), pp_rev.t()).view(pb, ph_q, ps, REL_BIAS_DIM).transpose(1, 2)
                    )
                    if not (_rel_attn_parity_ok(pdq, ref_dq) and _rel_attn_parity_ok(pdr_got, ref_dr)):
                        dq_notes.append(f"{tag}=parity_fail")
                        continue
                    ms = _time_ms(
                        lambda bm=bm, bn=bn, nw=nw, ns=ns, ut=use_tma: _rel_attn_bwd_dq_kernel[
                            (triton.cdiv(seq_len, bm), h_q)
                        ](
                            q,
                            k,
                            v,
                            do,
                            lse,
                            delta,
                            bias_bhsd,
                            first_k,
                            first_k,
                            dq_buf,
                            dbias_bhsd,
                            seq_len,
                            seq_len,
                            0,
                            extent,
                            scale,
                            q.stride(0),
                            q.stride(1),
                            q.stride(2),
                            k.stride(0),
                            k.stride(1),
                            k.stride(2),
                            v.stride(0),
                            v.stride(1),
                            v.stride(2),
                            do.stride(0),
                            do.stride(1),
                            do.stride(2),
                            0,
                            bias_bhsd.stride(0),
                            bias_bhsd.stride(2),
                            bias_bhsd.stride(1),
                            dq_buf.stride(0),
                            dq_buf.stride(1),
                            dq_buf.stride(2),
                            H_Q=h_q,
                            G=groups,
                            HEAD_DIM=head_dim,
                            BM=bm,
                            BN=bn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            ADD_INTO_DQ=False,
                            WRITE_DQ=True,
                            WRITE_DBIAS=True,
                            ALIGNED_BIAS=False,
                            USE_TMA=ut,
                            num_warps=nw,
                            num_stages=ns,
                        )
                    )
                    dq_notes.append(f"{tag}={ms * 1000.0:.1f}us")
                    if ms < best_dq_ms:
                        best_dq_ms, best_dq, best_tma_dq = ms, cfg, use_tma
                except Exception as exc:
                    dq_notes.append(f"{tag}=err({type(exc).__name__})")
                    continue

            dk_notes: list[str] = []
            best_dk = default.dk_cfg
            best_dk_split_cfg = (64, 64, 4, 3)
            best_split_q = False
            best_tma_dk = False
            best_dk_ms = float("inf")
            for cfg, use_split, use_tma in dk_cands:
                bm, bn, nw, ns = cfg
                if use_tma and not (
                    tma_graph_ok
                    and _tensor_supports_tma_2d(pq, 0, 1, 2)
                    and _tensor_supports_tma_2d(pdo_base, 0, 2, 1)
                    and _tensor_supports_tma_2d(q, 0, 1, 2)
                    and _tensor_supports_tma_2d(do, 0, 2, 1)
                ):
                    continue
                tag = f"{'split_' if use_split else 'ser_'}{bm}x{bn}w{nw}s{ns}{'_tma' if use_tma else ''}"
                try:
                    if use_split:
                        _rel_attn_bwd_dk_dv_split_q_kernel[(triton.cdiv(ps, bn), pb * ph_q)](
                            pq,
                            pk,
                            pv,
                            pdo_base,
                            ref_lse,
                            ref_delta,
                            pbias,
                            pfk,
                            plq,
                            pfk,
                            pdk_hq,
                            pdv_hq,
                            ps,
                            0,
                            ps,
                            pe,
                            pscale,
                            pq.stride(0),
                            pq.stride(1),
                            pq.stride(2),
                            pk.stride(0),
                            pk.stride(1),
                            pk.stride(2),
                            pv.stride(0),
                            pv.stride(1),
                            pv.stride(2),
                            pdo_base.stride(0),
                            pdo_base.stride(1),
                            pdo_base.stride(2),
                            0,
                            pbias.stride(0),
                            pbias.stride(2),
                            pbias.stride(1),
                            pdk_hq.stride(0),
                            pdk_hq.stride(1),
                            pdk_hq.stride(2),
                            pdv_hq.stride(0),
                            pdv_hq.stride(1),
                            pdv_hq.stride(2),
                            0,
                            H_Q=ph_q,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BM=bm,
                            BN=bn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ALIGNED_BIAS=False,
                            USE_TMA=use_tma,
                            num_warps=nw,
                            num_stages=ns,
                        )
                        _reduce_gqa_dk_dv_kernel[(triton.cdiv(ps, 64), pb * ph_kv)](
                            pdk_hq,
                            pdv_hq,
                            pdk,
                            pdv,
                            ps,
                            pscale,
                            pdk_hq.stride(0),
                            pdk_hq.stride(1),
                            pdk_hq.stride(2),
                            pdv_hq.stride(0),
                            pdv_hq.stride(1),
                            pdv_hq.stride(2),
                            pdk.stride(0),
                            pdk.stride(1),
                            pdk.stride(2),
                            pdv.stride(0),
                            pdv.stride(1),
                            pdv.stride(2),
                            H_KV=ph_kv,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BN=64,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ADD_INTO_DST=False,
                            num_warps=4,
                        )
                    else:
                        _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(ps, bn), pb * ph_kv)](
                            pq,
                            pk,
                            pv,
                            pdo_base,
                            ref_lse,
                            ref_delta,
                            pbias,
                            pfk,
                            plq,
                            pfk,
                            pdk,
                            pdv,
                            ps,
                            0,
                            ps,
                            pe,
                            pscale,
                            pq.stride(0),
                            pq.stride(1),
                            pq.stride(2),
                            pk.stride(0),
                            pk.stride(1),
                            pk.stride(2),
                            pv.stride(0),
                            pv.stride(1),
                            pv.stride(2),
                            pdo_base.stride(0),
                            pdo_base.stride(1),
                            pdo_base.stride(2),
                            0,
                            pbias.stride(0),
                            pbias.stride(2),
                            pbias.stride(1),
                            pdk.stride(0),
                            pdk.stride(1),
                            pdk.stride(2),
                            pdv.stride(0),
                            pdv.stride(1),
                            pdv.stride(2),
                            0,
                            1,
                            H_Q=ph_q,
                            H_KV=ph_kv,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BM=bm,
                            BN=bn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            ADD_INTO_DK_DV=False,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ALIGNED_BIAS=False,
                            num_warps=nw,
                            num_stages=ns,
                        )
                    if not (_rel_attn_parity_ok(pdk, ref_dk) and _rel_attn_parity_ok(pdv, ref_dv)):
                        dk_notes.append(f"{tag}=parity_fail")
                        continue

                    if use_split:

                        def _run_dk(bm=bm, bn=bn, nw=nw, ns=ns, ut=use_tma) -> None:
                            _rel_attn_bwd_dk_dv_split_q_kernel[(triton.cdiv(seq_len, bn), h_q)](
                                q,
                                k,
                                v,
                                do,
                                lse,
                                delta,
                                bias_bhsd,
                                first_k,
                                last_q,
                                first_k,
                                dk_hq_buf,
                                dv_hq_buf,
                                seq_len,
                                0,
                                seq_len,
                                extent,
                                scale,
                                q.stride(0),
                                q.stride(1),
                                q.stride(2),
                                k.stride(0),
                                k.stride(1),
                                k.stride(2),
                                v.stride(0),
                                v.stride(1),
                                v.stride(2),
                                do.stride(0),
                                do.stride(1),
                                do.stride(2),
                                0,
                                bias_bhsd.stride(0),
                                bias_bhsd.stride(2),
                                bias_bhsd.stride(1),
                                dk_hq_buf.stride(0),
                                dk_hq_buf.stride(1),
                                dk_hq_buf.stride(2),
                                dv_hq_buf.stride(0),
                                dv_hq_buf.stride(1),
                                dv_hq_buf.stride(2),
                                0,
                                H_Q=h_q,
                                G=groups,
                                HEAD_DIM=head_dim,
                                BM=bm,
                                BN=bn,
                                HAS_PAD_MASK=False,
                                INPUT_PRECISION="tf32",
                                HAS_DISTANT=False,
                                WRITE_DK=True,
                                WRITE_DV=True,
                                ALIGNED_BIAS=False,
                                USE_TMA=ut,
                                num_warps=nw,
                                num_stages=ns,
                            )
                            _reduce_gqa_dk_dv_kernel[(triton.cdiv(seq_len, 64), h_kv)](
                                dk_hq_buf,
                                dv_hq_buf,
                                dk_buf,
                                dv_buf,
                                seq_len,
                                scale,
                                dk_hq_buf.stride(0),
                                dk_hq_buf.stride(1),
                                dk_hq_buf.stride(2),
                                dv_hq_buf.stride(0),
                                dv_hq_buf.stride(1),
                                dv_hq_buf.stride(2),
                                dk_buf.stride(0),
                                dk_buf.stride(1),
                                dk_buf.stride(2),
                                dv_buf.stride(0),
                                dv_buf.stride(1),
                                dv_buf.stride(2),
                                H_KV=h_kv,
                                G=groups,
                                HEAD_DIM=head_dim,
                                BN=64,
                                WRITE_DK=True,
                                WRITE_DV=True,
                                ADD_INTO_DST=False,
                                num_warps=4,
                            )

                    else:

                        def _run_dk(bm=bm, bn=bn, nw=nw, ns=ns) -> None:
                            _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, bn), h_kv)](
                                q,
                                k,
                                v,
                                do,
                                lse,
                                delta,
                                bias_bhsd,
                                first_k,
                                last_q,
                                first_k,
                                dk_buf,
                                dv_buf,
                                seq_len,
                                0,
                                seq_len,
                                extent,
                                scale,
                                q.stride(0),
                                q.stride(1),
                                q.stride(2),
                                k.stride(0),
                                k.stride(1),
                                k.stride(2),
                                v.stride(0),
                                v.stride(1),
                                v.stride(2),
                                do.stride(0),
                                do.stride(1),
                                do.stride(2),
                                0,
                                bias_bhsd.stride(0),
                                bias_bhsd.stride(2),
                                bias_bhsd.stride(1),
                                dk_buf.stride(0),
                                dk_buf.stride(1),
                                dk_buf.stride(2),
                                dv_buf.stride(0),
                                dv_buf.stride(1),
                                dv_buf.stride(2),
                                0,
                                1,
                                H_Q=h_q,
                                H_KV=h_kv,
                                G=groups,
                                HEAD_DIM=head_dim,
                                BM=bm,
                                BN=bn,
                                HAS_PAD_MASK=False,
                                INPUT_PRECISION="tf32",
                                HAS_DISTANT=False,
                                ADD_INTO_DK_DV=False,
                                WRITE_DK=True,
                                WRITE_DV=True,
                                ALIGNED_BIAS=False,
                                num_warps=nw,
                                num_stages=ns,
                            )

                    ms = _time_ms(_run_dk)
                    dk_notes.append(f"{tag}={ms * 1000.0:.1f}us")
                    if ms < best_dk_ms:
                        best_dk_ms = ms
                        best_split_q = use_split
                        best_tma_dk = use_tma if use_split else False
                        if use_split:
                            best_dk_split_cfg = cfg
                        else:
                            best_dk = cfg
                except Exception as exc:
                    dk_notes.append(f"{tag}=err({type(exc).__name__})")
                    continue

            use_aligned = False
            al_note = "off"
            if env_aligned in ("1", "true", "yes", "on"):
                use_aligned = True
                al_note = "forced_on"
            elif env_aligned == "auto":
                try:
                    # Parity check aligned_bias on the winning fwd/dq/dk kernels before timing.
                    fbm, fbn, fnw, fns = best_fwd
                    qbm, qbn, qnw, qns = best_dq
                    kbm, kbn, knw, kns = best_dk_split_cfg if best_split_q else best_dk
                    psb_r, psb_b, psb_h, psb_s = (
                        pbias_al.stride(0),
                        pbias_al.stride(1),
                        pbias_al.stride(2),
                        pbias_al.stride(3),
                    )
                    pdbias_al.zero_()
                    _rel_attn_fwd_kernel[(triton.cdiv(ps, fbm), pb * ph_q)](
                        pq,
                        pk,
                        pv,
                        pbias_al,
                        psinks_3d,
                        pfk,
                        pfk,
                        pout,
                        plse,
                        ps,
                        ps,
                        0,
                        pe,
                        pscale,
                        pq.stride(0),
                        pq.stride(1),
                        pq.stride(2),
                        pk.stride(0),
                        pk.stride(1),
                        pk.stride(2),
                        pv.stride(0),
                        pv.stride(1),
                        pv.stride(2),
                        psb_r,
                        psb_b,
                        psb_s,
                        psb_h,
                        psinks_3d.stride(0),
                        psinks_3d.stride(1),
                        psinks_3d.stride(2),
                        pout.stride(0),
                        pout.stride(1),
                        pout.stride(2),
                        H_Q=ph_q,
                        G=pg,
                        HEAD_DIM=head_dim,
                        BM=fbm,
                        BN=fbn,
                        HAS_PAD_MASK=False,
                        INPUT_PRECISION="tf32",
                        HAS_DISTANT=False,
                        ALIGNED_BIAS=True,
                        USE_TMA=best_tma_fwd,
                        USE_WARP_SPEC=best_ws_fwd,
                        num_warps=fnw,
                        num_stages=fns,
                    )
                    _rel_attn_bwd_dq_kernel[(triton.cdiv(ps, qbm), pb * ph_q)](
                        pq,
                        pk,
                        pv,
                        pdo_base,
                        ref_lse,
                        ref_delta,
                        pbias_al,
                        pfk,
                        pfk,
                        pdq,
                        pdbias_al,
                        ps,
                        ps,
                        0,
                        pe,
                        pscale,
                        pq.stride(0),
                        pq.stride(1),
                        pq.stride(2),
                        pk.stride(0),
                        pk.stride(1),
                        pk.stride(2),
                        pv.stride(0),
                        pv.stride(1),
                        pv.stride(2),
                        pdo_base.stride(0),
                        pdo_base.stride(1),
                        pdo_base.stride(2),
                        psb_r,
                        psb_b,
                        psb_s,
                        psb_h,
                        pdq.stride(0),
                        pdq.stride(1),
                        pdq.stride(2),
                        H_Q=ph_q,
                        G=pg,
                        HEAD_DIM=head_dim,
                        BM=qbm,
                        BN=qbn,
                        HAS_PAD_MASK=False,
                        INPUT_PRECISION="tf32",
                        HAS_DISTANT=False,
                        ADD_INTO_DQ=False,
                        WRITE_DQ=True,
                        WRITE_DBIAS=True,
                        ALIGNED_BIAS=True,
                        USE_TMA=best_tma_dq,
                        num_warps=qnw,
                        num_stages=qns,
                    )
                    if best_split_q:
                        _rel_attn_bwd_dk_dv_split_q_kernel[(triton.cdiv(ps, kbn), pb * ph_q)](
                            pq,
                            pk,
                            pv,
                            pdo_base,
                            ref_lse,
                            ref_delta,
                            pbias_al,
                            pfk,
                            plq,
                            pfk,
                            pdk_hq,
                            pdv_hq,
                            ps,
                            0,
                            ps,
                            pe,
                            pscale,
                            pq.stride(0),
                            pq.stride(1),
                            pq.stride(2),
                            pk.stride(0),
                            pk.stride(1),
                            pk.stride(2),
                            pv.stride(0),
                            pv.stride(1),
                            pv.stride(2),
                            pdo_base.stride(0),
                            pdo_base.stride(1),
                            pdo_base.stride(2),
                            psb_r,
                            psb_b,
                            psb_s,
                            psb_h,
                            pdk_hq.stride(0),
                            pdk_hq.stride(1),
                            pdk_hq.stride(2),
                            pdv_hq.stride(0),
                            pdv_hq.stride(1),
                            pdv_hq.stride(2),
                            0,
                            H_Q=ph_q,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BM=kbm,
                            BN=kbn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ALIGNED_BIAS=True,
                            USE_TMA=best_tma_dk,
                            num_warps=knw,
                            num_stages=kns,
                        )
                        _reduce_gqa_dk_dv_kernel[(triton.cdiv(ps, 64), pb * ph_kv)](
                            pdk_hq,
                            pdv_hq,
                            pdk,
                            pdv,
                            ps,
                            pscale,
                            pdk_hq.stride(0),
                            pdk_hq.stride(1),
                            pdk_hq.stride(2),
                            pdv_hq.stride(0),
                            pdv_hq.stride(1),
                            pdv_hq.stride(2),
                            pdk.stride(0),
                            pdk.stride(1),
                            pdk.stride(2),
                            pdv.stride(0),
                            pdv.stride(1),
                            pdv.stride(2),
                            H_KV=ph_kv,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BN=64,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ADD_INTO_DST=False,
                            num_warps=4,
                        )
                    else:
                        _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(ps, kbn), pb * ph_kv)](
                            pq,
                            pk,
                            pv,
                            pdo_base,
                            ref_lse,
                            ref_delta,
                            pbias_al,
                            pfk,
                            plq,
                            pfk,
                            pdk,
                            pdv,
                            ps,
                            0,
                            ps,
                            pe,
                            pscale,
                            pq.stride(0),
                            pq.stride(1),
                            pq.stride(2),
                            pk.stride(0),
                            pk.stride(1),
                            pk.stride(2),
                            pv.stride(0),
                            pv.stride(1),
                            pv.stride(2),
                            pdo_base.stride(0),
                            pdo_base.stride(1),
                            pdo_base.stride(2),
                            psb_r,
                            psb_b,
                            psb_s,
                            psb_h,
                            pdk.stride(0),
                            pdk.stride(1),
                            pdk.stride(2),
                            pdv.stride(0),
                            pdv.stride(1),
                            pdv.stride(2),
                            0,
                            1,
                            H_Q=ph_q,
                            H_KV=ph_kv,
                            G=pg,
                            HEAD_DIM=head_dim,
                            BM=kbm,
                            BN=kbn,
                            HAS_PAD_MASK=False,
                            INPUT_PRECISION="tf32",
                            HAS_DISTANT=False,
                            ADD_INTO_DK_DV=False,
                            WRITE_DK=True,
                            WRITE_DV=True,
                            ALIGNED_BIAS=True,
                            num_warps=knw,
                            num_stages=kns,
                        )
                    pdr_al = (
                        torch.bmm(pdbias_al.view(8, pb * ph_q * (ps // 8), pe + 8), pp_sh.transpose(1, 2))
                        .view(8, pb, ph_q, ps // 8, REL_BIAS_DIM)
                        .permute(1, 3, 0, 2, 4)
                        .reshape(pb, ps, ph_q, REL_BIAS_DIM)
                    )
                    al_ok = (
                        _rel_attn_parity_ok(pout, ref_o)
                        and _rel_attn_parity_ok(pdq, ref_dq)
                        and _rel_attn_parity_ok(pdr_al, ref_dr)
                        and _rel_attn_parity_ok(pdk, ref_dk)
                        and _rel_attn_parity_ok(pdv, ref_dv)
                    )
                    if al_ok:
                        bias_al, _ = _materialize_bias_aligned_chunk(r, p_sh, 0, seq_len)
                        dbias_al = torch.zeros_like(bias_al)
                        p_sh_t = p_sh.transpose(1, 2)
                        p_rev_t_b = p_rev.t()

                        def _run_step(*, aligned: bool) -> None:
                            if aligned:
                                b_t, _ = _materialize_bias_aligned_chunk(r, p_sh, 0, seq_len)
                                sb_r, sb_b, sb_h, sb_s = b_t.stride(0), b_t.stride(1), b_t.stride(2), b_t.stride(3)
                                db_t = dbias_al
                            else:
                                b_t, _ = _materialize_bias_rev_chunk(r, p_rev, 0, seq_len)
                                sb_r, sb_b, sb_h, sb_s = 0, b_t.stride(0), b_t.stride(1), b_t.stride(2)
                                db_t = dbias_bhsd
                            _rel_attn_fwd_kernel[(triton.cdiv(seq_len, fbm), h_q)](
                                q,
                                k,
                                v,
                                b_t,
                                sinks_3d,
                                first_k,
                                first_k,
                                out,
                                lse,
                                seq_len,
                                seq_len,
                                0,
                                extent,
                                scale,
                                q.stride(0),
                                q.stride(1),
                                q.stride(2),
                                k.stride(0),
                                k.stride(1),
                                k.stride(2),
                                v.stride(0),
                                v.stride(1),
                                v.stride(2),
                                sb_r,
                                sb_b,
                                sb_s,
                                sb_h,
                                sinks_3d.stride(0),
                                sinks_3d.stride(1),
                                sinks_3d.stride(2),
                                out.stride(0),
                                out.stride(1),
                                out.stride(2),
                                H_Q=h_q,
                                G=groups,
                                HEAD_DIM=head_dim,
                                BM=fbm,
                                BN=fbn,
                                HAS_PAD_MASK=False,
                                INPUT_PRECISION="tf32",
                                HAS_DISTANT=False,
                                ALIGNED_BIAS=aligned,
                                USE_TMA=best_tma_fwd,
                                USE_WARP_SPEC=best_ws_fwd,
                                num_warps=fnw,
                                num_stages=fns,
                            )
                            _rel_attn_bwd_dq_kernel[(triton.cdiv(seq_len, qbm), h_q)](
                                q,
                                k,
                                v,
                                do,
                                lse,
                                delta,
                                b_t,
                                first_k,
                                first_k,
                                dq_buf,
                                db_t,
                                seq_len,
                                seq_len,
                                0,
                                extent,
                                scale,
                                q.stride(0),
                                q.stride(1),
                                q.stride(2),
                                k.stride(0),
                                k.stride(1),
                                k.stride(2),
                                v.stride(0),
                                v.stride(1),
                                v.stride(2),
                                do.stride(0),
                                do.stride(1),
                                do.stride(2),
                                sb_r,
                                sb_b,
                                sb_s,
                                sb_h,
                                dq_buf.stride(0),
                                dq_buf.stride(1),
                                dq_buf.stride(2),
                                H_Q=h_q,
                                G=groups,
                                HEAD_DIM=head_dim,
                                BM=qbm,
                                BN=qbn,
                                HAS_PAD_MASK=False,
                                INPUT_PRECISION="tf32",
                                HAS_DISTANT=False,
                                ADD_INTO_DQ=False,
                                WRITE_DQ=True,
                                WRITE_DBIAS=True,
                                ALIGNED_BIAS=aligned,
                                USE_TMA=best_tma_dq,
                                num_warps=qnw,
                                num_stages=qns,
                            )
                            if best_split_q:
                                _rel_attn_bwd_dk_dv_split_q_kernel[(triton.cdiv(seq_len, kbn), h_q)](
                                    q,
                                    k,
                                    v,
                                    do,
                                    lse,
                                    delta,
                                    b_t,
                                    first_k,
                                    last_q,
                                    first_k,
                                    dk_hq_buf,
                                    dv_hq_buf,
                                    seq_len,
                                    0,
                                    seq_len,
                                    extent,
                                    scale,
                                    q.stride(0),
                                    q.stride(1),
                                    q.stride(2),
                                    k.stride(0),
                                    k.stride(1),
                                    k.stride(2),
                                    v.stride(0),
                                    v.stride(1),
                                    v.stride(2),
                                    do.stride(0),
                                    do.stride(1),
                                    do.stride(2),
                                    sb_r,
                                    sb_b,
                                    sb_s,
                                    sb_h,
                                    dk_hq_buf.stride(0),
                                    dk_hq_buf.stride(1),
                                    dk_hq_buf.stride(2),
                                    dv_hq_buf.stride(0),
                                    dv_hq_buf.stride(1),
                                    dv_hq_buf.stride(2),
                                    0,
                                    H_Q=h_q,
                                    G=groups,
                                    HEAD_DIM=head_dim,
                                    BM=kbm,
                                    BN=kbn,
                                    HAS_PAD_MASK=False,
                                    INPUT_PRECISION="tf32",
                                    HAS_DISTANT=False,
                                    WRITE_DK=True,
                                    WRITE_DV=True,
                                    ALIGNED_BIAS=aligned,
                                    USE_TMA=best_tma_dk,
                                    num_warps=knw,
                                    num_stages=kns,
                                )
                                _reduce_gqa_dk_dv_kernel[(triton.cdiv(seq_len, 64), h_kv)](
                                    dk_hq_buf,
                                    dv_hq_buf,
                                    dk_buf,
                                    dv_buf,
                                    seq_len,
                                    scale,
                                    dk_hq_buf.stride(0),
                                    dk_hq_buf.stride(1),
                                    dk_hq_buf.stride(2),
                                    dv_hq_buf.stride(0),
                                    dv_hq_buf.stride(1),
                                    dv_hq_buf.stride(2),
                                    dk_buf.stride(0),
                                    dk_buf.stride(1),
                                    dk_buf.stride(2),
                                    dv_buf.stride(0),
                                    dv_buf.stride(1),
                                    dv_buf.stride(2),
                                    H_KV=h_kv,
                                    G=groups,
                                    HEAD_DIM=head_dim,
                                    BN=64,
                                    WRITE_DK=True,
                                    WRITE_DV=True,
                                    ADD_INTO_DST=False,
                                    num_warps=4,
                                )
                            else:
                                _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, kbn), h_kv)](
                                    q,
                                    k,
                                    v,
                                    do,
                                    lse,
                                    delta,
                                    b_t,
                                    first_k,
                                    last_q,
                                    first_k,
                                    dk_buf,
                                    dv_buf,
                                    seq_len,
                                    0,
                                    seq_len,
                                    extent,
                                    scale,
                                    q.stride(0),
                                    q.stride(1),
                                    q.stride(2),
                                    k.stride(0),
                                    k.stride(1),
                                    k.stride(2),
                                    v.stride(0),
                                    v.stride(1),
                                    v.stride(2),
                                    do.stride(0),
                                    do.stride(1),
                                    do.stride(2),
                                    sb_r,
                                    sb_b,
                                    sb_s,
                                    sb_h,
                                    dk_buf.stride(0),
                                    dk_buf.stride(1),
                                    dk_buf.stride(2),
                                    dv_buf.stride(0),
                                    dv_buf.stride(1),
                                    dv_buf.stride(2),
                                    0,
                                    1,
                                    H_Q=h_q,
                                    H_KV=h_kv,
                                    G=groups,
                                    HEAD_DIM=head_dim,
                                    BM=kbm,
                                    BN=kbn,
                                    HAS_PAD_MASK=False,
                                    INPUT_PRECISION="tf32",
                                    HAS_DISTANT=False,
                                    ADD_INTO_DK_DV=False,
                                    WRITE_DK=True,
                                    WRITE_DV=True,
                                    ALIGNED_BIAS=aligned,
                                    num_warps=knw,
                                    num_stages=kns,
                                )
                            if aligned:
                                torch.bmm(db_t.view(8, b_size * h_q * (seq_len // 8), extent + 8), p_sh_t)
                            else:
                                torch.mm(db_t.view(-1, extent), p_rev_t_b)

                        ms_bhsd = _time_ms(lambda: _run_step(aligned=False), iters=3)
                        ms_al = _time_ms(lambda: _run_step(aligned=True), iters=3)
                        use_aligned = ms_al < 0.98 * ms_bhsd
                        al_note = f"aligned={ms_al * 1000.0:.1f}us vs bhsd={ms_bhsd * 1000.0:.1f}us"
                    else:
                        al_note = "parity_fail"
                except Exception as exc:
                    use_aligned = False
                    al_note = f"err({type(exc).__name__})"

            profile = _RelAttnProfile(
                best_fwd,
                best_dq,
                best_dk,
                use_aligned_bias=use_aligned,
                use_tma_fwd=best_tma_fwd,
                use_warp_spec_fwd=best_ws_fwd,
                use_tma_dq=best_tma_dq,
                use_split_q_dkdv=best_split_q,
                use_tma_dkdv=best_tma_dk,
                dk_split_cfg=best_dk_split_cfg,
            )
            detail_msg = (
                f"fwd=[{', '.join(fwd_notes)}] | dq=[{', '.join(dq_notes)}] | "
                f"dkdv=[{', '.join(dk_notes)}] | bias=[{al_note}]"
            )
    except Exception as exc:
        profile = default
        detail_msg = f"fallback({type(exc).__name__}: {exc})"

    _rel_attn_profile_cache[key] = profile
    if key not in _rel_attn_profile_logged:
        _rel_attn_profile_logged.add(key)
        logger.info(
            f"Inkling 2 relative-attn SM90 profile on (cuda:{dev_idx}, {dtype}, D={head_dim}): "
            f"fwd={profile.fwd_cfg}(tma={profile.use_tma_fwd},ws={profile.use_warp_spec_fwd}), "
            f"bwd_dq={profile.dq_cfg}(tma={profile.use_tma_dq}), "
            f"bwd_dkdv={profile.dk_split_cfg if profile.use_split_q_dkdv else profile.dk_cfg}"
            f"(split_q={profile.use_split_q_dkdv},tma={profile.use_tma_dkdv}), "
            f"aligned_bias={profile.use_aligned_bias} [{detail_msg}]."
        )
    return profile


def _fwd_tile_config(dtype: torch.dtype, device: torch.device, head_dim: int = 128) -> tuple[int, int, int, int]:
    return _select_rel_attn_profile(dtype, device, head_dim).fwd_cfg


def _bwd_dq_tile_config(dtype: torch.dtype, device: torch.device, head_dim: int = 128) -> tuple[int, int, int, int]:
    return _select_rel_attn_profile(dtype, device, head_dim).dq_cfg


def _bwd_dkdv_tile_config(dtype: torch.dtype, device: torch.device, head_dim: int = 128) -> tuple[int, int, int, int]:
    return _select_rel_attn_profile(dtype, device, head_dim).dk_cfg


def apply_token_sink_fwd(
    out_nosink: torch.Tensor,
    lse_nosink: torch.Tensor,
    sinks_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact per-token sink rescaling to ``(out_nosink, lse_nosink)`` in fp32 (Triton on CUDA, eager on CPU)."""
    b_size, seq_len, h_q, head_dim = out_nosink.shape
    if (
        triton is not None
        and out_nosink.is_cuda
        and lse_nosink.is_cuda
        and sinks_3d.is_cuda
        and out_nosink.stride(-1) == 1
        and head_dim in SUPPORTED_REL_ATTN_HEAD_DIMS
        and b_size > 0
        and seq_len > 0
    ):
        lse_2d = lse_nosink.reshape(b_size * h_q, seq_len).to(torch.float32).contiguous()
        bm = 64
        _apply_token_sink_fwd_kernel[(triton.cdiv(seq_len, bm), b_size * h_q)](
            out_nosink,
            lse_2d,
            sinks_3d,
            seq_len,
            out_nosink.stride(0),
            out_nosink.stride(1),
            out_nosink.stride(2),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            H_Q=h_q,
            HEAD_DIM=head_dim,
            BM=bm,
            num_warps=4,
        )
        return out_nosink, lse_2d
    return _apply_token_sink_fwd_ref(out_nosink, lse_nosink, sinks_3d)


def _make_cute_local_candidate() -> tuple[_CuteLocalRelAttnBackend | None, str]:
    """Build a CuTeDSL SM90+ ``flash_attn.cute`` local-window relative-bias candidate via runtime introspection.

    Requires ``_flash_attn_fwd`` accepting ``score_mod``, ``aux_tensors``, and ``window_size`` plus ``cutlass.cute``
    for the additive bias ``score_mod`` reading precomputed ``bias_rev`` (clamped to ``[0, E - 1]`` with
    ``pack_gqa=False`` when exposed). Returns ``(candidate, detail)``."""
    try:
        ensure_fa4_kernel_cache_env()
        fa_mod = importlib.import_module("flash_attn.cute.interface")
        cute = importlib.import_module("cutlass.cute")
    except Exception as exc:
        return None, f"import failed: {exc!r}"
    fwd = getattr(fa_mod, "_flash_attn_fwd", None)
    if fwd is None:
        return None, "flash_attn.cute.interface._flash_attn_fwd missing"
    fwd_params = _op_param_names(fwd)
    missing = sorted({"score_mod", "aux_tensors", "window_size"} - fwd_params)
    if missing:
        return None, f"_flash_attn_fwd missing kwargs {missing}"
    has_pack_gqa = "pack_gqa" in fwd_params

    # Precomputed bias_rev has layout [B, H_q, S, E]; dist = q_idx - kv_idx in [0, E - 1] -> col = E - 1 - dist.
    # first_key has layout [B, S] int32 and enforces packed-document isolation inline inside the score_mod.
    @cute.jit
    def _rel_bias_score_mod(tSrS, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        del seqlen_info
        bias_rev = aux_tensors[0]
        first_key = aux_tensors[1]
        extent = bias_rev.shape[3]
        fk = first_key[b, q_idx]
        dist = q_idx - kv_idx
        in_doc = (kv_idx >= fk) & (dist >= 0) & (dist < extent)
        clamped = cute.where(dist < 0, 0, cute.where(dist >= extent, extent - 1, dist))
        col = extent - 1 - clamped
        bias_val = bias_rev[b, h, q_idx, col]
        return cute.where(in_doc, tSrS + bias_val, -float("inf"))

    def _fwd(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias_rev: torch.Tensor,
        first_key: torch.Tensor,
        sinks_3d: torch.Tensor,
        *,
        scaling: float,
        extent: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_bshd = query.transpose(1, 2).contiguous()
        k_bshd = key.transpose(1, 2).contiguous()
        v_bshd = value.transpose(1, 2).contiguous()
        kw: dict[str, object] = {
            "softmax_scale": float(scaling),
            "causal": True,
            "window_size": (int(extent) - 1, 0),
            "score_mod": _rel_bias_score_mod,
            "aux_tensors": [bias_rev, first_key],
            "return_lse": True,
        }
        if has_pack_gqa:
            kw["pack_gqa"] = False
        res = fwd(q_bshd, k_bshd, v_bshd, **kw)
        out_ns, lse_ns = res[0], res[1]
        return apply_token_sink_fwd(out_ns, lse_ns, sinks_3d)

    return _CuteLocalRelAttnBackend(name="flash_attn_cute_score_mod", forward_fn=_fwd, supports_bwd=False), ""


def _probe_cute_local_backend_with_reason(
    cand: _CuteLocalRelAttnBackend,
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
) -> tuple[bool, str]:
    """Live 2-call distinct-buffer GQA 4:1 numerical parity gate (single-doc + packed multi-doc, checking both
    ``O`` and ``LSE``) + latency gate vs Triton ``_rel_attn_fwd_kernel``, returning ``(passed, detail)``."""
    b_size, h_q, h_kv, seq_len, extent = 1, 8, 2, 128, 64
    scale = head_dim**-0.5
    gen = torch.Generator(device="cpu").manual_seed(707)
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            pos_cases = (
                torch.arange(seq_len, device=device).unsqueeze(0),
                torch.cat(
                    [
                        torch.arange(48, device=device),
                        torch.arange(32, device=device),
                        torch.arange(seq_len - 80, device=device),
                    ]
                ).unsqueeze(0),
            )
            for case_idx, pos_ids in enumerate(pos_cases):
                q = (torch.randn((b_size, h_q, seq_len, head_dim), generator=gen) * 0.2).to(device=device, dtype=dtype)
                k = (torch.randn((b_size, h_kv, seq_len, head_dim), generator=gen) * 0.2).to(
                    device=device, dtype=dtype
                )
                v = (torch.randn((b_size, h_kv, seq_len, head_dim), generator=gen) * 0.2).to(
                    device=device, dtype=dtype
                )
                r = (torch.randn((b_size, seq_len, h_q, REL_BIAS_DIM), generator=gen) * 0.2).to(
                    device=device, dtype=dtype
                )
                proj = (torch.randn((REL_BIAS_DIM, extent), generator=gen) * 0.2).to(device=device, dtype=dtype)
                sinks = (torch.randn((b_size, h_q, seq_len, 1), generator=gen) * 0.5).to(device=device, dtype=dtype)
                p_rev = proj.flip(-1).contiguous()
                bias_rev, _ = _materialize_bias_rev_chunk(r, p_rev, 0, seq_len)
                fk_case, _ = _document_bounds(pos_ids, extent, b_size, seq_len)
                got_o, got_lse = cand.forward_fn(
                    q, k, v, bias_rev, fk_case, sinks.squeeze(-1), scaling=scale, extent=extent
                )
                ref_o, ref_lse = _eager_local_window_fwd_and_bwd(q, k, v, r, proj, sinks, fk_case, scale)
                if not (torch.isfinite(got_o).all() and torch.isfinite(got_lse).all()):
                    return False, f"non-finite output on case {case_idx}"
                max_o = float((got_o.float() - ref_o.float()).abs().max().item())
                if max_o > _CUTE_REL_ATTN_PARITY_ATOL:
                    return False, f"O parity fail on case {case_idx} (max_diff={max_o:.4g})"
                max_lse = float((got_lse.float() - ref_lse.float()).abs().max().item())
                if max_lse > _CUTE_REL_ATTN_PARITY_ATOL:
                    return False, f"LSE parity fail on case {case_idx} (max_diff={max_lse:.4g})"

            # Head-to-head latency gate at realistic local window (S=1024, H_q=16, H_kv=4, E=1024).
            if triton is None:
                return True, "parity ok (triton absent)"
            sb, sh_q, sh_kv, s_len, s_ext = 1, 16, 4, 1024, 1024
            q_b = torch.randn((sb, sh_q, s_len, head_dim), device=device, dtype=dtype) * 0.1
            k_b = torch.randn((sb, sh_kv, s_len, head_dim), device=device, dtype=dtype) * 0.1
            v_b = torch.randn((sb, sh_kv, s_len, head_dim), device=device, dtype=dtype) * 0.1
            r_b = torch.randn((sb, s_len, sh_q, REL_BIAS_DIM), device=device, dtype=dtype) * 0.1
            p_b = torch.randn((REL_BIAS_DIM, s_ext), device=device, dtype=dtype) * 0.1
            s_b = torch.zeros((sb, sh_q, s_len), device=device, dtype=dtype)
            bias_b, _ = _materialize_bias_rev_chunk(r_b, p_b, 0, s_len)
            pos_b = torch.arange(s_len, device=device).unsqueeze(0)
            fk_b, _ = _document_bounds(pos_b, s_ext, sb, s_len)
            o_tri = torch.empty((sb, s_len, sh_q, head_dim), device=device, dtype=dtype)
            l_tri = torch.empty((sb * sh_q, s_len), device=device, dtype=torch.float32)
            tag_b = q_b.new_empty(0, dtype=torch.uint8)

            # Warmup both paths once before timing 3 steady-state replays.
            cand.forward_fn(q_b, k_b, v_b, bias_b, fk_b, s_b, scaling=scale, extent=s_ext)
            _launch_local_fwd(
                q_b,
                k_b,
                v_b,
                r_b,
                p_b,
                s_b,
                fk_b,
                None,
                o_tri,
                l_tri,
                tag_b,
                scaling=scale,
                has_distant=False,
                in_recompute=False,
                allow_cute=False,
            )
            torch.cuda.synchronize(device)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(3):
                cand.forward_fn(q_b, k_b, v_b, bias_b, fk_b, s_b, scaling=scale, extent=s_ext)
            t1.record()
            torch.cuda.synchronize(device)
            cute_ms = t0.elapsed_time(t1) / 3.0

            t0.record()
            for _ in range(3):
                _launch_local_fwd(
                    q_b,
                    k_b,
                    v_b,
                    r_b,
                    p_b,
                    s_b,
                    fk_b,
                    None,
                    o_tri,
                    l_tri,
                    tag_b,
                    scaling=scale,
                    has_distant=False,
                    in_recompute=False,
                    allow_cute=False,
                )
            t1.record()
            torch.cuda.synchronize(device)
            tri_ms = t0.elapsed_time(t1) / 3.0
            detail = f"cute={cute_ms * 1000.0:.1f} us vs triton={tri_ms * 1000.0:.1f} us"
            return (cute_ms < 0.95 * tri_ms), detail
    except Exception as exc:
        return False, f"probe exception: {exc!r}"


def _probe_cute_local_backend(
    cand: _CuteLocalRelAttnBackend,
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
) -> bool:
    ok, _ = _probe_cute_local_backend_with_reason(cand, device, dtype, head_dim)
    return ok


def _resolve_cute_local_backend(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
) -> _CuteLocalRelAttnBackend | None:
    """Resolve and cache a parity- & speed-verified CuTeDSL SM90+ local-window RelAttn backend, or ``None``."""
    if not _cute_rel_attn_enabled() or device.type != "cuda" or dtype not in _DISTANT_FA_DTYPES:
        return None
    if head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype, head_dim)
    if key in _cute_local_backend_cache:
        return _cute_local_backend_cache[key]
    if _is_cuda_graph_capturing():
        return None
    sm_major, _ = _device_capability(device)
    chosen: _CuteLocalRelAttnBackend | None = None
    reason = f"sm_major={sm_major} < 9"
    if sm_major >= 9:
        cand, reason = _make_cute_local_candidate()
        if cand is not None:
            ok, reason = _probe_cute_local_backend_with_reason(cand, device, dtype, head_dim)
            if ok:
                chosen = cand
    _cute_local_backend_cache[key] = chosen
    if key not in _cute_local_backend_logged:
        _cute_local_backend_logged.add(key)
        if chosen is not None:
            logger.info(
                f"Inkling 2 local relative-attention CuTeDSL SM90+ enabled via {chosen.name} on "
                f"(cuda:{idx}, {dtype}, D={head_dim}) ({reason})."
            )
        else:
            logger.info(
                f"Inkling 2 local relative-attention CuTeDSL declined on "
                f"(cuda:{idx}, {dtype}, D={head_dim}): {reason}; using Triton local kernel."
            )
    return chosen


def _launch_local_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_key: torch.Tensor,
    valid_k: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    recompute_tag: torch.Tensor,
    *,
    scaling: float,
    has_distant: bool,
    in_recompute: bool,
    is_single_doc: bool = False,
    allow_cute: bool = True,
) -> None:
    b_size, h_q, seq_len, head_dim = query.shape
    if b_size == 0 or seq_len == 0:
        return
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = p_rev.shape[1]
    device = query.device

    profile = _select_rel_attn_profile(query.dtype, device, head_dim)
    bm, bn, num_warps, num_stages = profile.fwd_cfg
    has_pad_mask = valid_k is not None
    vk_arg = valid_k if valid_k is not None else first_key
    input_precision = "ieee" if query.dtype == torch.float32 else "tf32"

    if _toeplitz_onchip_enabled():
        p_rev_c = p_rev if p_rev.is_contiguous() else p_rev.contiguous()
        tma_alloc_ok = _ensure_triton_tma_allocator()
        use_tma_fwd = (
            profile.use_tma_fwd
            and tma_alloc_ok
            and _tensor_supports_tma_2d(key, 0, 1, 2)
            and _tensor_supports_tma_2d(value, 0, 1, 2)
        )
        use_ws_fwd = bool(use_tma_fwd and profile.use_warp_spec_fwd)
        _rel_attn_fwd_onchip_kernel[(triton.cdiv(seq_len, bm), b_size * h_q)](
            query,
            key,
            value,
            relative_states,
            p_rev_c,
            sinks_3d,
            first_key,
            vk_arg,
            out,
            lse,
            seq_len,
            extent,
            float(scaling),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            relative_states.stride(0),
            relative_states.stride(1),
            relative_states.stride(2),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H_Q=h_q,
            G=groups,
            HEAD_DIM=head_dim,
            BM=bm,
            BN=bn,
            HAS_PAD_MASK=has_pad_mask,
            INPUT_PRECISION=input_precision,
            HAS_DISTANT=has_distant,
            USE_TMA=use_tma_fwd,
            USE_WARP_SPEC=use_ws_fwd,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return

    q_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev.element_size(), bm)

    # Optional parity- and speed-verified CuTeDSL SM90+ local forward (single-doc + packed multi-doc via first_key).
    if (
        allow_cute
        and not has_distant
        and not has_pad_mask
        and q_chunk == seq_len
        and query.dtype in _DISTANT_FA_DTYPES
    ):
        cute_backend = _resolve_cute_local_backend(device, query.dtype, head_dim)
        if cute_backend is not None:
            bias_rev, _ = _materialize_bias_rev_chunk(relative_states, p_rev, 0, seq_len)
            out_c, lse_c = cute_backend.forward_fn(
                query, key, value, bias_rev, first_key, sinks_3d, scaling=float(scaling), extent=extent
            )
            out.copy_(out_c)
            lse.copy_(lse_c)
            if (
                in_recompute
                and not _is_cuda_graph_capturing()
                and _has_recompute_bias_headroom(device, bias_rev.nbytes)
            ):
                recompute_tag._recompute_bias_rev = (bias_rev, False)
                if _RECOMPUTE_EPHEMERAL_OBSERVER is not None:
                    _RECOMPUTE_EPHEMERAL_OBSERVER(bias_rev.nbytes)
            return
    use_aligned_base = profile.use_aligned_bias and (extent % 8 == 0) and (q_chunk % 8 == 0)
    p_shifted = _cached_p_shifted(p_rev) if use_aligned_base else None
    tma_alloc_ok = _ensure_triton_tma_allocator()
    use_tma_fwd = (
        profile.use_tma_fwd
        and tma_alloc_ok
        and _tensor_supports_tma_2d(key, 0, 1, 2)
        and _tensor_supports_tma_2d(value, 0, 1, 2)
    )
    use_ws_fwd = bool(use_tma_fwd and profile.use_warp_spec_fwd)

    for q_lo in range(0, seq_len, q_chunk):
        q_hi = min(q_lo + q_chunk, seq_len)
        s_chunk = q_hi - q_lo
        use_aligned = use_aligned_base and (q_lo % 8 == 0) and (s_chunk % 8 == 0)
        if use_aligned:
            assert p_shifted is not None
            bias_t, _ = _materialize_bias_aligned_chunk(relative_states, p_shifted, q_lo, q_hi)
            sb_r, sb_b, sb_h, sb_s = bias_t.stride(0), bias_t.stride(1), bias_t.stride(2), bias_t.stride(3)
        else:
            bias_t, _ = _materialize_bias_rev_chunk(relative_states, p_rev, q_lo, q_hi)
            sb_r, sb_b, sb_h, sb_s = 0, bias_t.stride(0), bias_t.stride(1), bias_t.stride(2)
        grid = (triton.cdiv(s_chunk, bm), b_size * h_q)
        _rel_attn_fwd_kernel[grid](
            query,
            key,
            value,
            bias_t,
            sinks_3d,
            first_key,
            vk_arg,
            out,
            lse,
            seq_len,
            s_chunk,
            q_lo,
            extent,
            float(scaling),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            sb_r,
            sb_b,
            sb_s,
            sb_h,
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H_Q=h_q,
            G=groups,
            HEAD_DIM=head_dim,
            BM=bm,
            BN=bn,
            HAS_PAD_MASK=has_pad_mask,
            INPUT_PRECISION=input_precision,
            HAS_DISTANT=has_distant,
            ALIGNED_BIAS=use_aligned,
            USE_TMA=use_tma_fwd,
            USE_WARP_SPEC=use_ws_fwd,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if (
            q_chunk == seq_len
            and in_recompute
            and not _is_cuda_graph_capturing()
            and _has_recompute_bias_headroom(device, bias_t.nbytes)
        ):
            recompute_tag._recompute_bias_rev = (bias_t, use_aligned)
            if _RECOMPUTE_EPHEMERAL_OBSERVER is not None:
                _RECOMPUTE_EPHEMERAL_OBSERVER(bias_t.nbytes)


def _resolve_dk_dv_dst_args(
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int, int]:
    dk_arg = dk_accum if dk_accum is not None else key
    dv_arg = dv_accum if dv_accum is not None else value
    dk_s0, dk_s1, dk_s2 = (
        (dk_accum.stride(0), dk_accum.stride(1), dk_accum.stride(2))
        if dk_accum is not None
        else (key.stride(0), key.stride(2), key.stride(1))
    )
    dv_s0, dv_s1, dv_s2 = (
        (dv_accum.stride(0), dv_accum.stride(1), dv_accum.stride(2))
        if dv_accum is not None
        else (value.stride(0), value.stride(2), value.stride(1))
    )
    return dk_arg, dv_arg, dk_s0, dk_s1, dk_s2, dv_s0, dv_s1, dv_s2


def _launch_reduce_gqa_dk_dv(
    dk_hq_arg: torch.Tensor,
    dv_hq_arg: torch.Tensor,
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    b_size: int,
    h_kv: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    scaling: float,
    needs_k: bool,
    needs_v: bool,
    add_into_dk_dv: bool,
) -> None:
    dk_arg, dv_arg, dk_s0, dk_s1, dk_s2, dv_s0, dv_s1, dv_s2 = _resolve_dk_dv_dst_args(dk_accum, dv_accum, key, value)
    _reduce_gqa_dk_dv_kernel[(triton.cdiv(seq_len, 64), b_size * h_kv)](
        dk_hq_arg,
        dv_hq_arg,
        dk_arg,
        dv_arg,
        seq_len,
        scaling,
        dk_hq_arg.stride(0),
        dk_hq_arg.stride(1),
        dk_hq_arg.stride(2),
        dv_hq_arg.stride(0),
        dv_hq_arg.stride(1),
        dv_hq_arg.stride(2),
        dk_s0,
        dk_s1,
        dk_s2,
        dv_s0,
        dv_s1,
        dv_s2,
        H_KV=h_kv,
        G=groups,
        HEAD_DIM=head_dim,
        BN=64,
        WRITE_DK=needs_k,
        WRITE_DV=needs_v,
        ADD_INTO_DST=add_into_dk_dv,
        num_warps=4,
    )


def _alloc_dbias_chunk(
    device: torch.device,
    dtype: torch.dtype,
    b_size: int,
    h_q: int,
    s_chunk: int,
    extent: int,
    q_lo: int,
    *,
    use_aligned: bool,
    is_single_doc: bool,
    has_pad_mask: bool,
) -> torch.Tensor:
    if use_aligned:
        m_chunk = s_chunk // 8
        e_pad = extent + 8
        if is_single_doc and not has_pad_mask:
            dbias_t = torch.empty((8, b_size, h_q, m_chunk, e_pad), device=device, dtype=dtype)
            dbias_t[..., :7].zero_()
            dbias_t[..., extent:].zero_()
            zero_m = max(0, min(m_chunk, (extent - 1 - q_lo + 7) // 8))
            if zero_m > 0:
                dbias_t[:, :, :, :zero_m, :].zero_()
            return dbias_t
        return torch.zeros((8, b_size, h_q, m_chunk, e_pad), device=device, dtype=dtype)
    if is_single_doc and not has_pad_mask:
        dbias_t = torch.empty((b_size, h_q, s_chunk, extent), device=device, dtype=dtype)
        zero_rows = max(0, min(s_chunk, extent - 1 - q_lo))
        if zero_rows > 0:
            dbias_t[:, :, :zero_rows, :].zero_()
        return dbias_t
    return torch.zeros((b_size, h_q, s_chunk, extent), device=device, dtype=dtype)


def _launch_local_bwd_onchip_dq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev_c: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    first_key: torch.Tensor,
    vk_arg: torch.Tensor,
    dq_buf: torch.Tensor | None,
    dr: torch.Tensor | None,
    dp_rev_fp32: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    extent: int,
    device: torch.device,
    scaling: float,
    dq_cfg: tuple[int, int, int, int],
    has_pad_mask: bool,
    input_precision: str,
    has_distant: bool,
    add_into_dq: bool,
    is_single_doc: bool,
    needs_q: bool,
    needs_r: bool,
    needs_p: bool,
    run_tma_dq: bool,
) -> None:
    dq_bm, dq_bn, dq_warps, dq_stages = dq_cfg
    dq_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev_c.element_size(), dq_bm) if needs_p else seq_len
    dq_multi = dq_chunk < seq_len
    dq_arg = dq_buf if dq_buf is not None else grad_out
    dr_arg = dr if dr is not None else relative_states
    for q_lo in range(0, seq_len, dq_chunk):
        q_hi = min(q_lo + dq_chunk, seq_len)
        s_chunk = q_hi - q_lo
        dbias_t = (
            _alloc_dbias_chunk(
                device,
                p_rev_c.dtype,
                b_size,
                h_q,
                s_chunk,
                extent,
                q_lo,
                use_aligned=False,
                is_single_doc=is_single_doc,
                has_pad_mask=has_pad_mask,
            )
            if needs_p
            else None
        )
        dbias_arg = dbias_t if dbias_t is not None else p_rev_c
        sb_b, sb_h, sb_s = (
            (dbias_t.stride(0), dbias_t.stride(1), dbias_t.stride(2)) if dbias_t is not None else (0, 0, 0)
        )
        _rel_attn_bwd_dq_onchip_kernel[(triton.cdiv(s_chunk, dq_bm), b_size * h_q)](
            query,
            key,
            value,
            relative_states,
            p_rev_c,
            grad_out,
            lse,
            delta,
            first_key,
            vk_arg,
            dq_arg,
            dr_arg,
            dbias_arg,
            seq_len,
            s_chunk,
            q_lo,
            extent,
            scaling,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            relative_states.stride(0),
            relative_states.stride(1),
            relative_states.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            dq_arg.stride(0),
            dq_arg.stride(1),
            dq_arg.stride(2),
            dr_arg.stride(0),
            dr_arg.stride(1),
            dr_arg.stride(2),
            sb_b,
            sb_s,
            sb_h,
            H_Q=h_q,
            G=groups,
            HEAD_DIM=head_dim,
            BM=dq_bm,
            BN=dq_bn,
            HAS_PAD_MASK=has_pad_mask,
            INPUT_PRECISION=input_precision,
            HAS_DISTANT=has_distant,
            ADD_INTO_DQ=add_into_dq,
            WRITE_DQ=needs_q,
            WRITE_DR=needs_r,
            WRITE_DBIAS=needs_p,
            USE_TMA=run_tma_dq,
            num_warps=dq_warps,
            num_stages=dq_stages,
        )
        if dbias_t is not None:
            assert dp_rev_fp32 is not None
            r_bhs = relative_states[:, q_lo:q_hi, :, :].transpose(1, 2)
            if r_bhs.dtype != p_rev_c.dtype:
                r_bhs = r_bhs.to(p_rev_c.dtype)
            if not r_bhs.is_contiguous():
                r_bhs = r_bhs.contiguous()
            r_t = r_bhs.reshape(-1, REL_BIAS_DIM).t()
            dbias_2d = dbias_t.view(-1, extent)
            if dq_multi:
                dp_rev_fp32.add_(mm_fp32(r_t, dbias_2d))
            else:
                mm_fp32(r_t, dbias_2d, out=dp_rev_fp32)
            del dbias_2d, dbias_t


def _launch_local_bwd_onchip_dkdv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev_c: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    first_key: torch.Tensor,
    last_query: torch.Tensor,
    vk_arg: torch.Tensor,
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    h_kv: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    extent: int,
    device: torch.device,
    scaling: float,
    dk_cfg: tuple[int, int, int, int],
    has_pad_mask: bool,
    input_precision: str,
    has_distant: bool,
    add_into_dk_dv: bool,
    needs_k: bool,
    needs_v: bool,
    use_split_q: bool,
    run_tma_dk: bool,
) -> None:
    dk_bm, dk_bn, dk_warps, dk_stages = dk_cfg
    if use_split_q:
        reorder_dkv = env_flag("HALO_INKLING2_DKV_REORDER_GRID")
        k_blocks = triton.cdiv(seq_len, dk_bn)
        dkv_grid = (k_blocks * h_q, b_size) if reorder_dkv else (k_blocks, b_size * h_q)
        dk_hq = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=key.dtype) if needs_k else None
        dv_hq = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=value.dtype) if needs_v else None
        dk_hq_arg = dk_hq if dk_hq is not None else grad_out
        dv_hq_arg = dv_hq if dv_hq is not None else grad_out
        _rel_attn_bwd_dk_dv_split_q_onchip_kernel[dkv_grid](
            query,
            key,
            value,
            relative_states,
            p_rev_c,
            grad_out,
            lse,
            delta,
            first_key,
            last_query,
            vk_arg,
            dk_hq_arg,
            dv_hq_arg,
            seq_len,
            extent,
            scaling,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            relative_states.stride(0),
            relative_states.stride(1),
            relative_states.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            dk_hq_arg.stride(0),
            dk_hq_arg.stride(1),
            dk_hq_arg.stride(2),
            dv_hq_arg.stride(0),
            dv_hq_arg.stride(1),
            dv_hq_arg.stride(2),
            H_Q=h_q,
            G=groups,
            HEAD_DIM=head_dim,
            BM=dk_bm,
            BN=dk_bn,
            HAS_PAD_MASK=has_pad_mask,
            INPUT_PRECISION=input_precision,
            HAS_DISTANT=has_distant,
            WRITE_DK=needs_k,
            WRITE_DV=needs_v,
            USE_TMA=run_tma_dk,
            REORDER=reorder_dkv,
            num_warps=dk_warps,
            num_stages=dk_stages,
        )
        _launch_reduce_gqa_dk_dv(
            dk_hq_arg,
            dv_hq_arg,
            dk_accum,
            dv_accum,
            key,
            value,
            b_size=b_size,
            h_kv=h_kv,
            groups=groups,
            seq_len=seq_len,
            head_dim=head_dim,
            scaling=scaling,
            needs_k=needs_k,
            needs_v=needs_v,
            add_into_dk_dv=add_into_dk_dv,
        )
        del dk_hq, dv_hq
        return

    dk_arg, dv_arg, dk_s0, dk_s1, dk_s2, dv_s0, dv_s1, dv_s2 = _resolve_dk_dv_dst_args(dk_accum, dv_accum, key, value)
    _rel_attn_bwd_dk_dv_onchip_kernel[(triton.cdiv(seq_len, dk_bn), b_size * h_kv)](
        query,
        key,
        value,
        relative_states,
        p_rev_c,
        grad_out,
        lse,
        delta,
        first_key,
        last_query,
        vk_arg,
        dk_arg,
        dv_arg,
        seq_len,
        extent,
        scaling,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        relative_states.stride(0),
        relative_states.stride(1),
        relative_states.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        dk_s0,
        dk_s1,
        dk_s2,
        dv_s0,
        dv_s1,
        dv_s2,
        H_Q=h_q,
        H_KV=h_kv,
        G=groups,
        HEAD_DIM=head_dim,
        BM=dk_bm,
        BN=dk_bn,
        HAS_PAD_MASK=has_pad_mask,
        INPUT_PRECISION=input_precision,
        HAS_DISTANT=has_distant,
        ADD_INTO_DK_DV=add_into_dk_dv,
        WRITE_DK=needs_k,
        WRITE_DV=needs_v,
        num_warps=dk_warps,
        num_stages=dk_stages,
    )


def _resolve_bwd_bias_chunk(
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    p_shifted: torch.Tensor | None,
    cached_bias_entry: tuple[torch.Tensor, bool] | torch.Tensor | None,
    q_lo: int,
    q_hi: int,
    *,
    multi_chunk: bool,
    use_aligned_base: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
    torch.Tensor | None,
    tuple[int, int, int, int],
    bool,
]:
    s_chunk = q_hi - q_lo
    r_bhs: torch.Tensor | None = None
    r8: torch.Tensor | None = None
    use_aligned = use_aligned_base and (q_lo % 8 == 0) and (s_chunk % 8 == 0)
    consumed_cache = False
    if not multi_chunk and cached_bias_entry is not None:
        if isinstance(cached_bias_entry, tuple):
            bias_t, use_aligned = cached_bias_entry
        else:
            bias_t, use_aligned = cached_bias_entry, False
        consumed_cache = True
        if use_aligned and p_shifted is None:
            p_shifted = _cached_p_shifted(p_rev)
    elif use_aligned:
        assert p_shifted is not None
        bias_t, r8 = _materialize_bias_aligned_chunk(relative_states, p_shifted, q_lo, q_hi)
    else:
        bias_t, r_bhs = _materialize_bias_rev_chunk(relative_states, p_rev, q_lo, q_hi)

    if use_aligned:
        sb = (bias_t.stride(0), bias_t.stride(1), bias_t.stride(2), bias_t.stride(3))
    else:
        sb = (0, bias_t.stride(0), bias_t.stride(1), bias_t.stride(2))
    return bias_t, r_bhs, r8, use_aligned, p_shifted, sb, consumed_cache


def _accumulate_dbias_grads(
    dbias_t: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    p_rev_t: torch.Tensor | None,
    p_shifted: torch.Tensor | None,
    r_bhs: torch.Tensor | None,
    r8: torch.Tensor | None,
    dr: torch.Tensor | None,
    dp_rev_fp32: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    q_lo: int,
    q_hi: int,
    s_chunk: int,
    extent: int,
    use_aligned: bool,
    multi_chunk: bool,
    needs_r: bool,
    needs_p: bool,
) -> None:
    if use_aligned:
        assert p_shifted is not None
        m_chunk = s_chunk // 8
        e_pad = extent + 8
        dbias_3d = dbias_t.view(8, b_size * h_q * m_chunk, e_pad)
        if needs_r:
            assert dr is not None
            dr8 = torch.bmm(dbias_3d, p_shifted.transpose(1, 2))
            dr_chunk = (
                dr8.view(8, b_size, h_q, m_chunk, REL_BIAS_DIM)
                .permute(1, 3, 0, 2, 4)
                .reshape(b_size, s_chunk, h_q, REL_BIAS_DIM)
            )
            dr[:, q_lo:q_hi] = dr_chunk.to(dr.dtype) if dr_chunk.dtype != dr.dtype else dr_chunk
        if needs_p:
            assert dp_rev_fp32 is not None
            if r8 is None:
                r_chunk = relative_states[:, q_lo:q_hi, :, :]
                if r_chunk.dtype != p_shifted.dtype:
                    r_chunk = r_chunk.to(p_shifted.dtype)
                r8 = (
                    r_chunk.view(b_size, m_chunk, 8, h_q, REL_BIAS_DIM)
                    .permute(2, 0, 3, 1, 4)
                    .reshape(8, b_size * h_q * m_chunk, REL_BIAS_DIM)
                    .contiguous()
                )
            for r_idx in range(8):
                shift = (r_idx + 1) & 7
                dp_rev_fp32.add_(mm_fp32(r8[r_idx].t(), dbias_3d[r_idx, :, shift : shift + extent]))
        del dbias_3d
        return

    dbias_2d = dbias_t.view(-1, extent)
    if needs_r:
        assert dr is not None and p_rev_t is not None
        dr_chunk = torch.mm(dbias_2d, p_rev_t).view(b_size, h_q, s_chunk, REL_BIAS_DIM).transpose(1, 2)
        dr[:, q_lo:q_hi] = dr_chunk.to(dr.dtype) if dr_chunk.dtype != dr.dtype else dr_chunk
    if needs_p:
        assert dp_rev_fp32 is not None
        if r_bhs is None:
            r_bhs = relative_states[:, q_lo:q_hi, :, :].transpose(1, 2)
            if r_bhs.dtype != p_rev.dtype:
                r_bhs = r_bhs.to(p_rev.dtype)
            if not r_bhs.is_contiguous():
                r_bhs = r_bhs.contiguous()
        r_t = r_bhs.reshape(-1, REL_BIAS_DIM).t()
        if multi_chunk:
            dp_rev_fp32.add_(mm_fp32(r_t, dbias_2d))
        else:
            mm_fp32(r_t, dbias_2d, out=dp_rev_fp32)
    del dbias_2d


def _launch_local_bwd_dq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    p_rev_t: torch.Tensor | None,
    p_shifted: torch.Tensor | None,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    bias_t: torch.Tensor,
    r_bhs: torch.Tensor | None,
    r8: torch.Tensor | None,
    first_key: torch.Tensor,
    vk_arg: torch.Tensor,
    dq_buf: torch.Tensor | None,
    dr: torch.Tensor | None,
    dp_rev_fp32: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    q_lo: int,
    q_hi: int,
    s_chunk: int,
    extent: int,
    device: torch.device,
    scaling: float,
    sb: tuple[int, int, int, int],
    dq_cfg: tuple[int, int, int, int],
    has_pad_mask: bool,
    input_precision: str,
    has_distant: bool,
    add_into_dq: bool,
    is_single_doc: bool,
    use_aligned: bool,
    multi_chunk: bool,
    needs_q: bool,
    needs_r: bool,
    needs_p: bool,
    needs_dbias: bool,
    run_tma_dq: bool,
) -> None:
    dq_bm, dq_bn, dq_warps, dq_stages = dq_cfg
    sb_r, sb_b, sb_h, sb_s = sb
    dbias_t = (
        _alloc_dbias_chunk(
            device,
            p_rev.dtype,
            b_size,
            h_q,
            s_chunk,
            extent,
            q_lo,
            use_aligned=use_aligned,
            is_single_doc=is_single_doc,
            has_pad_mask=has_pad_mask,
        )
        if needs_dbias
        else None
    )
    dq_arg = dq_buf if dq_buf is not None else grad_out
    dbias_arg = dbias_t if dbias_t is not None else bias_t
    _rel_attn_bwd_dq_kernel[(triton.cdiv(s_chunk, dq_bm), b_size * h_q)](
        query,
        key,
        value,
        grad_out,
        lse,
        delta,
        bias_t,
        first_key,
        vk_arg,
        dq_arg,
        dbias_arg,
        seq_len,
        s_chunk,
        q_lo,
        extent,
        scaling,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        dq_arg.stride(0),
        dq_arg.stride(1),
        dq_arg.stride(2),
        H_Q=h_q,
        G=groups,
        HEAD_DIM=head_dim,
        BM=dq_bm,
        BN=dq_bn,
        HAS_PAD_MASK=has_pad_mask,
        INPUT_PRECISION=input_precision,
        HAS_DISTANT=has_distant,
        ADD_INTO_DQ=add_into_dq,
        WRITE_DQ=needs_q,
        WRITE_DBIAS=needs_dbias,
        ALIGNED_BIAS=use_aligned,
        USE_TMA=run_tma_dq,
        num_warps=dq_warps,
        num_stages=dq_stages,
    )
    if dbias_t is not None:
        _accumulate_dbias_grads(
            dbias_t,
            relative_states,
            p_rev,
            p_rev_t,
            p_shifted,
            r_bhs,
            r8,
            dr,
            dp_rev_fp32,
            b_size=b_size,
            h_q=h_q,
            q_lo=q_lo,
            q_hi=q_hi,
            s_chunk=s_chunk,
            extent=extent,
            use_aligned=use_aligned,
            multi_chunk=multi_chunk,
            needs_r=needs_r,
            needs_p=needs_p,
        )
        del dbias_t


def _launch_local_bwd_dkdv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    bias_t: torch.Tensor,
    first_key: torch.Tensor,
    last_query: torch.Tensor,
    vk_arg: torch.Tensor,
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    dk_hq: torch.Tensor | None,
    dv_hq: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    h_kv: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    q_lo: int,
    q_hi: int,
    extent: int,
    scaling: float,
    sb: tuple[int, int, int, int],
    dk_cfg: tuple[int, int, int, int],
    dkv_grid: tuple[int, int] | None,
    reorder_dkv: bool,
    has_pad_mask: bool,
    input_precision: str,
    has_distant: bool,
    add_into_dk_dv: bool,
    use_aligned: bool,
    use_split_q: bool,
    run_tma_dk: bool,
    needs_k: bool,
    needs_v: bool,
    is_first: bool,
    is_last: bool,
) -> None:
    dk_bm, dk_bn, dk_warps, dk_stages = dk_cfg
    sb_r, sb_b, sb_h, sb_s = sb
    if use_split_q:
        assert dkv_grid is not None
        dk_hq_arg = dk_hq if dk_hq is not None else grad_out
        dv_hq_arg = dv_hq if dv_hq is not None else grad_out
        _rel_attn_bwd_dk_dv_split_q_kernel[dkv_grid](
            query,
            key,
            value,
            grad_out,
            lse,
            delta,
            bias_t,
            first_key,
            last_query,
            vk_arg,
            dk_hq_arg,
            dv_hq_arg,
            seq_len,
            q_lo,
            q_hi,
            extent,
            scaling,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            sb_r,
            sb_b,
            sb_s,
            sb_h,
            dk_hq_arg.stride(0),
            dk_hq_arg.stride(1),
            dk_hq_arg.stride(2),
            dv_hq_arg.stride(0),
            dv_hq_arg.stride(1),
            dv_hq_arg.stride(2),
            int(not is_first),
            H_Q=h_q,
            G=groups,
            HEAD_DIM=head_dim,
            BM=dk_bm,
            BN=dk_bn,
            HAS_PAD_MASK=has_pad_mask,
            INPUT_PRECISION=input_precision,
            HAS_DISTANT=has_distant,
            WRITE_DK=needs_k,
            WRITE_DV=needs_v,
            ALIGNED_BIAS=use_aligned,
            USE_TMA=run_tma_dk,
            REORDER=reorder_dkv,
            num_warps=dk_warps,
            num_stages=dk_stages,
        )
        return

    dk_arg, dv_arg, dk_s0, dk_s1, dk_s2, dv_s0, dv_s1, dv_s2 = _resolve_dk_dv_dst_args(dk_accum, dv_accum, key, value)
    _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, dk_bn), b_size * h_kv)](
        query,
        key,
        value,
        grad_out,
        lse,
        delta,
        bias_t,
        first_key,
        last_query,
        vk_arg,
        dk_arg,
        dv_arg,
        seq_len,
        q_lo,
        q_hi,
        extent,
        scaling,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        sb_r,
        sb_b,
        sb_s,
        sb_h,
        dk_s0,
        dk_s1,
        dk_s2,
        dv_s0,
        dv_s1,
        dv_s2,
        int(not is_first),
        int(is_last),
        H_Q=h_q,
        H_KV=h_kv,
        G=groups,
        HEAD_DIM=head_dim,
        BM=dk_bm,
        BN=dk_bn,
        HAS_PAD_MASK=has_pad_mask,
        INPUT_PRECISION=input_precision,
        HAS_DISTANT=has_distant,
        ADD_INTO_DK_DV=add_into_dk_dv,
        WRITE_DK=needs_k,
        WRITE_DV=needs_v,
        ALIGNED_BIAS=use_aligned,
        num_warps=dk_warps,
        num_stages=dk_stages,
    )


def _launch_local_bwd_materialized(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    first_key: torch.Tensor,
    last_query: torch.Tensor,
    vk_arg: torch.Tensor,
    cached_bias_entry: tuple[torch.Tensor, bool] | torch.Tensor | None,
    dq_buf: torch.Tensor | None,
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    dr: torch.Tensor | None,
    dp_rev_fp32: torch.Tensor | None,
    *,
    b_size: int,
    h_q: int,
    h_kv: int,
    groups: int,
    seq_len: int,
    head_dim: int,
    extent: int,
    device: torch.device,
    scaling: float,
    q_chunk: int,
    multi_chunk: bool,
    dq_cfg: tuple[int, int, int, int],
    dk_eff_cfg: tuple[int, int, int, int],
    has_pad_mask: bool,
    input_precision: str,
    has_distant: bool,
    add_into_dq: bool,
    add_into_dk_dv: bool,
    use_aligned_bias: bool,
    is_single_doc: bool,
    use_split_q: bool,
    run_tma_dq: bool,
    run_tma_dk: bool,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
    needs_r: bool,
    needs_p: bool,
    needs_dbias: bool,
) -> None:
    p_rev_t = p_rev.t() if needs_r else None
    use_aligned_base = use_aligned_bias and (extent % 8 == 0) and (q_chunk % 8 == 0)
    p_shifted = _cached_p_shifted(p_rev) if use_aligned_base else None
    dk_hq: torch.Tensor | None = None
    dv_hq: torch.Tensor | None = None
    dkv_grid: tuple[int, int] | None = None
    reorder_dkv = False
    if use_split_q and (needs_k or needs_v):
        reorder_dkv = env_flag("HALO_INKLING2_DKV_REORDER_GRID")
        k_blocks = triton.cdiv(seq_len, dk_eff_cfg[1])
        dkv_grid = (k_blocks * h_q, b_size) if reorder_dkv else (k_blocks, b_size * h_q)
        hq_k_dtype = torch.float32 if (multi_chunk or key.dtype == torch.float32) else key.dtype
        hq_v_dtype = torch.float32 if (multi_chunk or value.dtype == torch.float32) else value.dtype
        if needs_k:
            dk_hq = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=hq_k_dtype)
        if needs_v:
            dv_hq = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=hq_v_dtype)

    for q_lo in range(0, seq_len, q_chunk):
        q_hi = min(q_lo + q_chunk, seq_len)
        s_chunk = q_hi - q_lo
        is_first = q_lo == 0
        is_last = q_hi == seq_len

        bias_t, r_bhs, r8, use_aligned, p_shifted, sb, consumed_cache = _resolve_bwd_bias_chunk(
            relative_states,
            p_rev,
            p_shifted,
            cached_bias_entry,
            q_lo,
            q_hi,
            multi_chunk=multi_chunk,
            use_aligned_base=use_aligned_base,
        )
        if consumed_cache:
            cached_bias_entry = None

        if needs_q or needs_dbias:
            _launch_local_bwd_dq(
                query,
                key,
                value,
                relative_states,
                p_rev,
                p_rev_t,
                p_shifted,
                grad_out,
                lse,
                delta,
                bias_t,
                r_bhs,
                r8,
                first_key,
                vk_arg,
                dq_buf,
                dr,
                dp_rev_fp32,
                b_size=b_size,
                h_q=h_q,
                groups=groups,
                seq_len=seq_len,
                head_dim=head_dim,
                q_lo=q_lo,
                q_hi=q_hi,
                s_chunk=s_chunk,
                extent=extent,
                device=device,
                scaling=scaling,
                sb=sb,
                dq_cfg=dq_cfg,
                has_pad_mask=has_pad_mask,
                input_precision=input_precision,
                has_distant=has_distant,
                add_into_dq=add_into_dq,
                is_single_doc=is_single_doc,
                use_aligned=use_aligned,
                multi_chunk=multi_chunk,
                needs_q=needs_q,
                needs_r=needs_r,
                needs_p=needs_p,
                needs_dbias=needs_dbias,
                run_tma_dq=run_tma_dq,
            )

        if needs_k or needs_v:
            _launch_local_bwd_dkdv(
                query,
                key,
                value,
                grad_out,
                lse,
                delta,
                bias_t,
                first_key,
                last_query,
                vk_arg,
                dk_accum,
                dv_accum,
                dk_hq,
                dv_hq,
                b_size=b_size,
                h_q=h_q,
                h_kv=h_kv,
                groups=groups,
                seq_len=seq_len,
                head_dim=head_dim,
                q_lo=q_lo,
                q_hi=q_hi,
                extent=extent,
                scaling=scaling,
                sb=sb,
                dk_cfg=dk_eff_cfg,
                dkv_grid=dkv_grid,
                reorder_dkv=reorder_dkv,
                has_pad_mask=has_pad_mask,
                input_precision=input_precision,
                has_distant=has_distant,
                add_into_dk_dv=add_into_dk_dv,
                use_aligned=use_aligned,
                use_split_q=use_split_q,
                run_tma_dk=run_tma_dk,
                needs_k=needs_k,
                needs_v=needs_v,
                is_first=is_first,
                is_last=is_last,
            )
        del bias_t

    if use_split_q and (needs_k or needs_v):
        dk_hq_arg = dk_hq if dk_hq is not None else grad_out
        dv_hq_arg = dv_hq if dv_hq is not None else grad_out
        _launch_reduce_gqa_dk_dv(
            dk_hq_arg,
            dv_hq_arg,
            dk_accum,
            dv_accum,
            key,
            value,
            b_size=b_size,
            h_kv=h_kv,
            groups=groups,
            seq_len=seq_len,
            head_dim=head_dim,
            scaling=scaling,
            needs_k=needs_k,
            needs_v=needs_v,
            add_into_dk_dv=add_into_dk_dv,
        )
        del dk_hq, dv_hq


def _launch_local_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    first_key: torch.Tensor,
    last_query: torch.Tensor,
    valid_k: torch.Tensor | None,
    cached_bias_entry: tuple[torch.Tensor, bool] | torch.Tensor | None,
    dq_buf: torch.Tensor | None,
    dk_accum: torch.Tensor | None,
    dv_accum: torch.Tensor | None,
    dr: torch.Tensor | None,
    dp_rev_fp32: torch.Tensor | None,
    *,
    scaling: float,
    has_distant: bool,
    add_into_dq: bool,
    add_into_dk_dv: bool,
    q_chunk: int,
    dq_cfg: tuple[int, int, int, int],
    dk_cfg: tuple[int, int, int, int],
    use_aligned_bias: bool = False,
    is_single_doc: bool = False,
    use_tma_dq: bool = False,
    use_split_q_dkdv: bool = False,
    use_tma_dkdv: bool = False,
    dk_split_cfg: tuple[int, int, int, int] = (64, 64, 4, 3),
    use_toeplitz_onchip: bool = False,
) -> None:
    b_size, h_q, seq_len, head_dim = query.shape
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = p_rev.shape[1]
    device = query.device
    use_split_q = bool(use_split_q_dkdv and groups > 1)
    dk_eff_cfg = dk_split_cfg if use_split_q else dk_cfg
    has_pad_mask = valid_k is not None
    vk_arg = valid_k if valid_k is not None else first_key
    input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
    multi_chunk = q_chunk < seq_len
    needs_q = dq_buf is not None
    needs_k = dk_accum is not None
    needs_v = dv_accum is not None
    needs_r = dr is not None
    needs_p = dp_rev_fp32 is not None
    needs_dbias = needs_r or needs_p
    tma_alloc_ok = _ensure_triton_tma_allocator()
    run_tma_dq = (
        use_tma_dq
        and tma_alloc_ok
        and _tensor_supports_tma_2d(key, 0, 1, 2)
        and _tensor_supports_tma_2d(value, 0, 1, 2)
    )
    run_tma_dk = (
        use_split_q
        and use_tma_dkdv
        and tma_alloc_ok
        and _tensor_supports_tma_2d(query, 0, 1, 2)
        and _tensor_supports_tma_2d(grad_out, 0, 2, 1)
    )

    if use_toeplitz_onchip:
        p_rev_c = p_rev if p_rev.is_contiguous() else p_rev.contiguous()
        if needs_q or needs_r or needs_p:
            _launch_local_bwd_onchip_dq(
                query,
                key,
                value,
                relative_states,
                p_rev_c,
                grad_out,
                lse,
                delta,
                first_key,
                vk_arg,
                dq_buf,
                dr,
                dp_rev_fp32,
                b_size=b_size,
                h_q=h_q,
                groups=groups,
                seq_len=seq_len,
                head_dim=head_dim,
                extent=extent,
                device=device,
                scaling=scaling,
                dq_cfg=dq_cfg,
                has_pad_mask=has_pad_mask,
                input_precision=input_precision,
                has_distant=has_distant,
                add_into_dq=add_into_dq,
                is_single_doc=is_single_doc,
                needs_q=needs_q,
                needs_r=needs_r,
                needs_p=needs_p,
                run_tma_dq=run_tma_dq,
            )
        if needs_k or needs_v:
            _launch_local_bwd_onchip_dkdv(
                query,
                key,
                value,
                relative_states,
                p_rev_c,
                grad_out,
                lse,
                delta,
                first_key,
                last_query,
                vk_arg,
                dk_accum,
                dv_accum,
                b_size=b_size,
                h_q=h_q,
                h_kv=h_kv,
                groups=groups,
                seq_len=seq_len,
                head_dim=head_dim,
                extent=extent,
                device=device,
                scaling=scaling,
                dk_cfg=dk_eff_cfg,
                has_pad_mask=has_pad_mask,
                input_precision=input_precision,
                has_distant=has_distant,
                add_into_dk_dv=add_into_dk_dv,
                needs_k=needs_k,
                needs_v=needs_v,
                use_split_q=use_split_q,
                run_tma_dk=run_tma_dk,
            )
        return

    _launch_local_bwd_materialized(
        query,
        key,
        value,
        relative_states,
        p_rev,
        grad_out,
        lse,
        delta,
        first_key,
        last_query,
        vk_arg,
        cached_bias_entry,
        dq_buf,
        dk_accum,
        dv_accum,
        dr,
        dp_rev_fp32,
        b_size=b_size,
        h_q=h_q,
        h_kv=h_kv,
        groups=groups,
        seq_len=seq_len,
        head_dim=head_dim,
        extent=extent,
        device=device,
        scaling=scaling,
        q_chunk=q_chunk,
        multi_chunk=multi_chunk,
        dq_cfg=dq_cfg,
        dk_eff_cfg=dk_eff_cfg,
        has_pad_mask=has_pad_mask,
        input_precision=input_precision,
        has_distant=has_distant,
        add_into_dq=add_into_dq,
        add_into_dk_dv=add_into_dk_dv,
        use_aligned_bias=use_aligned_bias,
        is_single_doc=is_single_doc,
        use_split_q=use_split_q,
        run_tma_dq=run_tma_dq,
        run_tma_dk=run_tma_dk,
        needs_q=needs_q,
        needs_k=needs_k,
        needs_v=needs_v,
        needs_r=needs_r,
        needs_p=needs_p,
        needs_dbias=needs_dbias,
    )


def _launch_scatter_add_unique(dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor) -> None:
    _b, seq_len, heads, head_dim = dst.shape
    total_dist = int(idx.numel())
    if total_dist == 0:
        return
    bm = 64
    _scatter_add_unique_kernel[(triton.cdiv(total_dist, bm), heads)](
        dst,
        src,
        idx,
        seq_len,
        total_dist,
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        src.stride(0),
        src.stride(1),
        HEAD_DIM=head_dim,
        BM=bm,
        num_warps=4,
    )


class _Inkling2RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key: torch.Tensor,
        last_query: torch.Tensor,
        valid_k: torch.Tensor | None,
        scaling: float,
        has_distant: bool,
        in_recompute: bool,
        is_single_doc: bool = False,
    ) -> torch.Tensor:
        b_size, h_q, seq_len, head_dim = query.shape
        device = query.device

        query = _ensure_unit_last_stride(query)
        key = _ensure_unit_last_stride(key)
        value = _ensure_unit_last_stride(value)
        relative_states = _ensure_unit_last_stride(relative_states)
        sinks_3d = sinks.squeeze(-1)
        p_rev = _cached_p_rev(proj, relative_states.dtype)

        out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype)
        lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        recompute_tag = query.new_empty(0, dtype=torch.uint8)

        _launch_local_fwd(
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            first_key,
            valid_k,
            out,
            lse,
            recompute_tag,
            scaling=float(scaling),
            has_distant=bool(has_distant),
            in_recompute=bool(in_recompute),
            is_single_doc=bool(is_single_doc),
        )

        ctx.save_for_backward(
            query, key, value, relative_states, p_rev, sinks_3d, out, lse, first_key, last_query, recompute_tag
        )
        ctx.valid_k = valid_k
        ctx.scaling = float(scaling)
        ctx.has_distant = bool(has_distant)
        ctx.is_single_doc = bool(is_single_doc)
        ctx.proj_dtype = proj.dtype
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_q, needs_k, needs_v, needs_r, needs_p, needs_s = ctx.needs_input_grad[:6]
        (
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            out,
            lse,
            first_key,
            last_query,
            recompute_tag,
        ) = ctx.saved_tensors
        cached_bias_rev = getattr(recompute_tag, "_recompute_bias_rev", None)
        if cached_bias_rev is not None:
            recompute_tag._recompute_bias_rev = None
        if not (needs_q or needs_k or needs_v or needs_r or needs_p or needs_s):
            return (None,) * 13

        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        extent = p_rev.shape[1]
        device = query.device

        dq_buf = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype) if needs_q else None
        dk_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=key.dtype) if needs_k else None
        dv_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=value.dtype) if needs_v else None
        dr = (
            torch.empty((b_size, seq_len, h_q, REL_BIAS_DIM), device=device, dtype=relative_states.dtype)
            if needs_r
            else None
        )
        dsink_buf = torch.empty((b_size, seq_len, h_q), device=device, dtype=ctx.sinks_dtype) if needs_s else None
        dp = None

        if b_size == 0 or seq_len == 0:
            if needs_p:
                dp = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=ctx.proj_dtype)
            return (
                None if dq_buf is None else dq_buf.transpose(1, 2),
                None if dk_buf is None else dk_buf.transpose(1, 2),
                None if dv_buf is None else dv_buf.transpose(1, 2),
                dr,
                dp,
                None if dsink_buf is None else dsink_buf.transpose(1, 2).unsqueeze(-1),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        grad_out = _ensure_unit_last_stride(grad_out)
        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)

        delta = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        dsink_arg = dsink_buf if dsink_buf is not None else sinks_3d
        pre_bm = 64
        _rel_attn_bwd_preprocess_kernel[(triton.cdiv(seq_len, pre_bm), b_size * h_q)](
            out,
            grad_out,
            lse,
            sinks_3d,
            delta,
            dsink_arg,
            seq_len,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            dsink_arg.stride(0),
            dsink_arg.stride(1),
            dsink_arg.stride(2),
            H_Q=h_q,
            HEAD_DIM=head_dim,
            BM=pre_bm,
            WRITE_DSINK=needs_s,
            num_warps=4,
        )

        profile = _select_rel_attn_profile(query.dtype, device, head_dim)
        dq_cfg = profile.dq_cfg
        dk_cfg = profile.dk_cfg
        active_dk_bm = profile.dk_split_cfg[0] if (profile.use_split_q_dkdv and h_q > h_kv) else dk_cfg[0]
        use_toeplitz_onchip = _toeplitz_onchip_enabled()
        q_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev.element_size(), max(dq_cfg[0], active_dk_bm))
        multi_chunk = False if use_toeplitz_onchip else (q_chunk < seq_len)

        dk_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_k)
            else dk_buf
        )
        dv_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_v)
            else dv_buf
        )
        dp_rev_fp32 = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=torch.float32) if needs_p else None

        _launch_local_bwd(
            query,
            key,
            value,
            relative_states,
            p_rev,
            grad_out,
            lse,
            delta,
            first_key,
            last_query,
            ctx.valid_k,
            cached_bias_rev,
            dq_buf,
            dk_accum,
            dv_accum,
            dr,
            dp_rev_fp32,
            scaling=ctx.scaling,
            has_distant=ctx.has_distant,
            add_into_dq=False,
            add_into_dk_dv=False,
            q_chunk=q_chunk,
            dq_cfg=dq_cfg,
            dk_cfg=dk_cfg,
            use_aligned_bias=profile.use_aligned_bias,
            is_single_doc=ctx.is_single_doc,
            use_tma_dq=profile.use_tma_dq,
            use_split_q_dkdv=profile.use_split_q_dkdv,
            use_tma_dkdv=profile.use_tma_dkdv,
            dk_split_cfg=profile.dk_split_cfg,
            use_toeplitz_onchip=use_toeplitz_onchip,
        )

        if multi_chunk:
            if dk_buf is not None:
                dk_buf.copy_(dk_accum)
            if dv_buf is not None:
                dv_buf.copy_(dv_accum)
        if dp_rev_fp32 is not None:
            dp = dp_rev_fp32.flip(-1).to(ctx.proj_dtype)

        return (
            None if dq_buf is None else dq_buf.transpose(1, 2),
            None if dk_buf is None else dk_buf.transpose(1, 2),
            None if dv_buf is None else dv_buf.transpose(1, 2),
            dr,
            dp,
            None if dsink_buf is None else dsink_buf.transpose(1, 2).unsqueeze(-1),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _Inkling2DistantPrefixRelativeAttention(torch.autograd.Function):
    """Exact algebraic factorization of Inkling 2 Full Attention: offloads the zero-bias distant causal prefix
    (``k <= q - extent``) to unmodified native FlashAttention-3/4/2, runs our fast local-window Triton kernel with
    ``HAS_DISTANT=False`` on ``[max(doc_start, q - extent + 1), q]`` + sink, merges forward in exact fp32 LogSumExp,
    and executes unmodified native FlashAttention backward directly against the merged global ``(O_tot, LSE_tot)``
    with zero extra saved tensors."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key_local: torch.Tensor,
        last_query_local: torch.Tensor,
        plan: _DistantDocPlan,
        backend: _DistantFlashBackend,
        scaling: float,
        in_recompute: bool,
    ) -> torch.Tensor:
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        extent = proj.shape[1]
        device = query.device

        query = _ensure_unit_last_stride(query)
        key = _ensure_unit_last_stride(key)
        value = _ensure_unit_last_stride(value)
        relative_states = _ensure_unit_last_stride(relative_states)
        sinks_3d = sinks.squeeze(-1)
        p_rev = _cached_p_rev(proj, relative_states.dtype)

        out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype)
        lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        recompute_tag = query.new_empty(0, dtype=torch.uint8)

        _launch_local_fwd(
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            first_key_local,
            None,
            out,
            lse,
            recompute_tag,
            scaling=float(scaling),
            has_distant=False,
            in_recompute=bool(in_recompute),
            is_single_doc=(plan.mode == "dense"),
        )

        merge_bm = 64
        if plan.mode == "dense":
            q_bshd = query.transpose(1, 2)
            k_bshd = key.transpose(1, 2)
            v_bshd = value.transpose(1, 2)
            q_dist = q_bshd[:, extent:]
            k_dist = k_bshd[:, :-extent]
            v_dist = v_bshd[:, :-extent]
            if not q_dist.is_contiguous():
                q_dist = q_dist.contiguous()
            if not k_dist.is_contiguous():
                k_dist = k_dist.contiguous()
            if not v_dist.is_contiguous():
                v_dist = v_dist.contiguous()
            o_dist, lse_dist = backend.forward_fn(
                q_dist,
                k_dist,
                v_dist,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=None,
                max_seqlen_k=None,
                softmax_scale=float(scaling),
            )
            s_dist = seq_len - extent
            _merge_distant_local_fwd_kernel[(triton.cdiv(s_dist, merge_bm), b_size * h_q)](
                out,
                lse,
                o_dist,
                lse_dist,
                first_key_local,
                seq_len,
                s_dist,
                extent,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                o_dist.stride(0),
                o_dist.stride(1),
                o_dist.stride(2),
                lse_dist.stride(0),
                lse_dist.stride(1),
                lse_dist.stride(2),
                H_Q=h_q,
                HEAD_DIM=head_dim,
                BM=merge_bm,
                IS_VARLEN=False,
                num_warps=4,
            )
        elif plan.mode == "varlen":
            assert plan.q_idx is not None and plan.kv_idx is not None and plan.cu_seqlens is not None
            q_dist = query.transpose(1, 2).reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
            k_dist = key.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim).index_select(0, plan.kv_idx)
            v_dist = value.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim).index_select(0, plan.kv_idx)
            o_dist, lse_dist = backend.forward_fn(
                q_dist,
                k_dist,
                v_dist,
                cu_seqlens_q=plan.cu_seqlens,
                cu_seqlens_k=plan.cu_seqlens,
                max_seqlen_q=plan.max_seqlen,
                max_seqlen_k=plan.max_seqlen,
                softmax_scale=float(scaling),
            )
            _merge_distant_local_fwd_kernel[(triton.cdiv(plan.total_dist, merge_bm), h_q)](
                out,
                lse,
                o_dist,
                lse_dist,
                plan.q_idx,
                seq_len,
                plan.total_dist,
                extent,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                0,
                o_dist.stride(0),
                o_dist.stride(1),
                0,
                lse_dist.stride(0),
                lse_dist.stride(1),
                H_Q=h_q,
                HEAD_DIM=head_dim,
                BM=merge_bm,
                IS_VARLEN=True,
                num_warps=4,
            )

        ctx.save_for_backward(
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            out,
            lse,
            first_key_local,
            last_query_local,
            recompute_tag,
        )
        ctx.plan = plan
        ctx.backend = backend
        ctx.scaling = float(scaling)
        ctx.proj_dtype = proj.dtype
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_q, needs_k, needs_v, needs_r, needs_p, needs_s = ctx.needs_input_grad[:6]
        (
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            out,
            lse,
            first_key_local,
            last_query_local,
            recompute_tag,
        ) = ctx.saved_tensors
        cached_bias_rev = getattr(recompute_tag, "_recompute_bias_rev", None)
        if cached_bias_rev is not None:
            recompute_tag._recompute_bias_rev = None
        if not (needs_q or needs_k or needs_v or needs_r or needs_p or needs_s):
            return (None,) * 12

        plan: _DistantDocPlan = ctx.plan
        backend: _DistantFlashBackend = ctx.backend
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        extent = p_rev.shape[1]
        device = query.device

        dq_buf = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype) if needs_q else None
        dk_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=key.dtype) if needs_k else None
        dv_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=value.dtype) if needs_v else None
        dr = (
            torch.empty((b_size, seq_len, h_q, REL_BIAS_DIM), device=device, dtype=relative_states.dtype)
            if needs_r
            else None
        )
        dsink_buf = torch.empty((b_size, seq_len, h_q), device=device, dtype=ctx.sinks_dtype) if needs_s else None
        dp = None

        grad_out = _ensure_unit_last_stride(grad_out)
        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)

        delta = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        dsink_arg = dsink_buf if dsink_buf is not None else sinks_3d
        pre_bm = 64
        _rel_attn_bwd_preprocess_kernel[(triton.cdiv(seq_len, pre_bm), b_size * h_q)](
            out,
            grad_out,
            lse,
            sinks_3d,
            delta,
            dsink_arg,
            seq_len,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            dsink_arg.stride(0),
            dsink_arg.stride(1),
            dsink_arg.stride(2),
            H_Q=h_q,
            HEAD_DIM=head_dim,
            BM=pre_bm,
            WRITE_DSINK=needs_s,
            num_warps=4,
        )

        profile = _select_rel_attn_profile(query.dtype, device, head_dim)
        dq_cfg = profile.dq_cfg
        dk_cfg = profile.dk_cfg
        active_dk_bm = profile.dk_split_cfg[0] if (profile.use_split_q_dkdv and h_q > h_kv) else dk_cfg[0]
        use_toeplitz_onchip = _toeplitz_onchip_enabled()
        q_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev.element_size(), max(dq_cfg[0], active_dk_bm))
        multi_chunk = False if use_toeplitz_onchip else (q_chunk < seq_len)
        deterministic = os.environ.get(_FA_DETERMINISTIC_ENV, "0") == "1"

        dk_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_k)
            else dk_buf
        )
        dv_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_v)
            else dv_buf
        )
        dp_rev_fp32 = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=torch.float32) if needs_p else None

        dq_dist_varlen: torch.Tensor | None = None
        dk_dist_out: torch.Tensor | None = None
        dv_dist_out: torch.Tensor | None = None
        add_into_dq = False
        add_into_dk_dv = False

        if needs_q or needs_k or needs_v:
            if plan.mode == "dense":
                q_bshd = query.transpose(1, 2)
                k_bshd = key.transpose(1, 2)
                v_bshd = value.transpose(1, 2)
                q_dist = q_bshd[:, extent:]
                k_dist = k_bshd[:, :-extent]
                v_dist = v_bshd[:, :-extent]
                o_dist = out[:, extent:]
                do_dist = grad_out[:, extent:]
                if not q_dist.is_contiguous():
                    q_dist = q_dist.contiguous()
                if not k_dist.is_contiguous():
                    k_dist = k_dist.contiguous()
                if not v_dist.is_contiguous():
                    v_dist = v_dist.contiguous()
                if not o_dist.is_contiguous():
                    o_dist = o_dist.contiguous()
                if not do_dist.is_contiguous():
                    do_dist = do_dist.contiguous()
                lse_dist = lse.view(b_size, h_q, seq_len)[:, :, extent:].contiguous()

                if dq_buf is not None and b_size == 1:
                    dq_buf[:, :extent].zero_()
                    dq_dist_in = dq_buf[:, extent:]
                else:
                    dq_dist_in = torch.empty_like(q_dist)
                if dk_buf is not None and b_size == 1 and not multi_chunk:
                    dk_buf[:, -extent:].zero_()
                    dk_dist_in = dk_buf[:, :-extent]
                else:
                    dk_dist_in = torch.empty_like(k_dist)
                if dv_buf is not None and b_size == 1 and not multi_chunk:
                    dv_buf[:, -extent:].zero_()
                    dv_dist_in = dv_buf[:, :-extent]
                else:
                    dv_dist_in = torch.empty_like(v_dist)

                dq_dist, dk_dist, dv_dist = backend.backward_fn(
                    do_dist,
                    q_dist,
                    k_dist,
                    v_dist,
                    o_dist,
                    lse_dist,
                    dq=dq_dist_in,
                    dk=dk_dist_in,
                    dv=dv_dist_in,
                    cu_seqlens_q=None,
                    cu_seqlens_k=None,
                    max_seqlen_q=None,
                    max_seqlen_k=None,
                    softmax_scale=ctx.scaling,
                    deterministic=deterministic,
                )
                if dq_buf is not None:
                    if dq_dist.data_ptr() != dq_buf[:, extent:].data_ptr():
                        dq_buf[:, :extent].zero_()
                        dq_buf[:, extent:].copy_(dq_dist)
                    add_into_dq = True
                if not multi_chunk:
                    if dk_buf is not None and dk_dist.data_ptr() != dk_buf[:, :-extent].data_ptr():
                        dk_buf[:, -extent:].zero_()
                        dk_buf[:, :-extent].copy_(dk_dist)
                    if dv_buf is not None and dv_dist.data_ptr() != dv_buf[:, :-extent].data_ptr():
                        dv_buf[:, -extent:].zero_()
                        dv_buf[:, :-extent].copy_(dv_dist)
                    add_into_dk_dv = bool(needs_k or needs_v)
                else:
                    dk_dist_out = dk_dist if needs_k else None
                    dv_dist_out = dv_dist if needs_v else None
            elif plan.mode == "varlen":
                assert plan.q_idx is not None and plan.kv_idx is not None and plan.cu_seqlens is not None
                q_dist = query.transpose(1, 2).reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
                k_dist = key.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim).index_select(0, plan.kv_idx)
                v_dist = value.transpose(1, 2).reshape(b_size * seq_len, h_kv, head_dim).index_select(0, plan.kv_idx)
                o_dist = out.reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
                do_dist = grad_out.reshape(b_size * seq_len, h_q, head_dim).index_select(0, plan.q_idx)
                b_idx = plan.q_idx // seq_len
                s_idx = plan.q_idx % seq_len
                lse_dist = lse.view(b_size, h_q, seq_len)[b_idx, :, s_idx].transpose(0, 1).contiguous()
                dq_dist, dk_dist, dv_dist = backend.backward_fn(
                    do_dist,
                    q_dist,
                    k_dist,
                    v_dist,
                    o_dist,
                    lse_dist,
                    dq=torch.empty_like(q_dist),
                    dk=torch.empty_like(k_dist),
                    dv=torch.empty_like(v_dist),
                    cu_seqlens_q=plan.cu_seqlens,
                    cu_seqlens_k=plan.cu_seqlens,
                    max_seqlen_q=plan.max_seqlen,
                    max_seqlen_k=plan.max_seqlen,
                    softmax_scale=ctx.scaling,
                    deterministic=deterministic,
                )
                dq_dist_varlen = dq_dist if needs_q else None
                dk_dist_out = dk_dist if needs_k else None
                dv_dist_out = dv_dist if needs_v else None

        _launch_local_bwd(
            query,
            key,
            value,
            relative_states,
            p_rev,
            grad_out,
            lse,
            delta,
            first_key_local,
            last_query_local,
            None,
            cached_bias_rev,
            dq_buf,
            dk_accum,
            dv_accum,
            dr,
            dp_rev_fp32,
            scaling=ctx.scaling,
            has_distant=False,
            add_into_dq=add_into_dq,
            add_into_dk_dv=add_into_dk_dv,
            q_chunk=q_chunk,
            dq_cfg=dq_cfg,
            dk_cfg=dk_cfg,
            use_aligned_bias=profile.use_aligned_bias,
            is_single_doc=(plan.mode == "dense"),
            use_tma_dq=profile.use_tma_dq,
            use_split_q_dkdv=profile.use_split_q_dkdv,
            use_tma_dkdv=profile.use_tma_dkdv,
            dk_split_cfg=profile.dk_split_cfg,
            use_toeplitz_onchip=use_toeplitz_onchip,
        )

        if plan.mode == "varlen":
            assert plan.q_idx is not None and plan.kv_idx is not None
            if dq_buf is not None and dq_dist_varlen is not None:
                _launch_scatter_add_unique(dq_buf, dq_dist_varlen, plan.q_idx)
            if dk_accum is not None and dk_dist_out is not None:
                _launch_scatter_add_unique(dk_accum, dk_dist_out, plan.kv_idx)
            if dv_accum is not None and dv_dist_out is not None:
                _launch_scatter_add_unique(dv_accum, dv_dist_out, plan.kv_idx)
        elif multi_chunk:
            if dk_accum is not None and dk_dist_out is not None:
                dk_accum[:, :-extent].add_(dk_dist_out)
            if dv_accum is not None and dv_dist_out is not None:
                dv_accum[:, :-extent].add_(dv_dist_out)

        if multi_chunk:
            if dk_buf is not None:
                dk_buf.copy_(dk_accum)
            if dv_buf is not None:
                dv_buf.copy_(dv_accum)
        if dp_rev_fp32 is not None:
            dp = dp_rev_fp32.flip(-1).to(ctx.proj_dtype)

        return (
            None if dq_buf is None else dq_buf.transpose(1, 2),
            None if dk_buf is None else dk_buf.transpose(1, 2),
            None if dv_buf is None else dv_buf.transpose(1, 2),
            dr,
            dp,
            None if dsink_buf is None else dsink_buf.transpose(1, 2).unsqueeze(-1),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _apply_distant_plan(
    inputs: tuple[torch.Tensor, ...],
    plan: _DistantDocPlan,
    backend: _DistantFlashBackend | None,
    scaling: float,
    in_recompute: bool,
    is_single_doc: bool,
) -> torch.Tensor:
    if plan.mode == "none":
        return _Inkling2RelativeAttention.apply(*inputs, None, scaling, False, in_recompute, is_single_doc)
    assert backend is not None
    return _Inkling2DistantPrefixRelativeAttention.apply(*inputs, plan, backend, scaling, in_recompute)


def inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Fused batched relative-bias + online-sink attention returning ``[B, Q, H_q, D]`` in ``query.dtype``; offloads
    full-attention zero-bias distant prefixes to native FlashAttention-3/4/2 when validated, with exact Triton and
    eager fallbacks."""
    if not is_supported_relative_attn_call(query, key, value, relative_states, proj, sinks):
        return eager_inkling2_relative_attention(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            scaling,
            position_ids=position_ids,
            attention_mask=attention_mask,
            sliding_window=sliding_window,
        )
    b_size, _, seq_len, _ = query.shape
    extent = proj.shape[1]
    is_single_doc = position_ids is None or get_inkling2_position_restarts(position_ids) is False
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=query.device).unsqueeze(0)
        cache_inkling2_position_restarts(position_ids, False)
    # Checked outside Function.forward because autograd disables grad inside Function.forward.
    in_recompute = (
        torch.is_grad_enabled()
        and any(t.requires_grad for t in (query, key, value, relative_states, proj, sinks))
        and torch._C._current_graph_task_id() != -1
    )

    if sliding_window is None and attention_mask is None and query.dtype in _DISTANT_FA_DTYPES:
        plan = _distant_doc_plan(position_ids, extent, b_size, seq_len)
        backend = None if plan.mode == "none" else _resolve_distant_flash_backend(query.device, query.dtype)
        if plan.mode == "none" or backend is not None:
            first_key, last_query = _document_bounds(position_ids, extent, b_size, seq_len)
            return _apply_distant_plan(
                (query, key, value, relative_states, proj, sinks, first_key, last_query),
                plan,
                backend,
                float(scaling),
                in_recompute,
                is_single_doc,
            )

    first_key, last_query = _document_bounds(position_ids, sliding_window, b_size, seq_len)
    valid_k = _cached_valid_k(attention_mask, query.device)
    has_distant = (sliding_window is None or sliding_window > extent) and (seq_len > extent)
    return _Inkling2RelativeAttention.apply(
        query,
        key,
        value,
        relative_states,
        proj,
        sinks,
        first_key,
        last_query,
        valid_k,
        float(scaling),
        has_distant,
        in_recompute,
        # Partial dBias initialization assumes every in-range relative offset gets a store.
        is_single_doc and (sliding_window is None or sliding_window >= extent),
    )


def prepare_inkling2_full_attention_graph(
    position_ids: torch.Tensor,
    proj: torch.Tensor,
    scaling: float,
    *,
    seq_len: int,
    dtype: torch.dtype,
):
    """Return the exact FA3 launch signature, device descriptors and graph callable, or None."""
    version = inkling2_position_cache_version(position_ids)
    if (
        position_ids.shape != (1, seq_len)
        or dtype not in _DISTANT_FA_DTYPES
        or seq_len <= proj.shape[1]
        or proj.is_inference()
        or version is None
    ):
        return None
    if (
        _cached_document_starts(position_ids, version) is None
        and get_inkling2_position_restarts(position_ids) is not False
    ):
        return None
    extent = proj.shape[1]
    plan = _distant_doc_plan(position_ids, extent, 1, seq_len)
    backend = None if plan.mode == "none" else _resolve_distant_flash_backend(position_ids.device, dtype)
    if plan.mode != "none" and (backend is None or backend.name != "flash_attention_3"):
        return None
    first, last = _document_bounds(position_ids, extent, 1, seq_len)
    tensors = (first, last)
    if plan.mode == "varlen":
        assert plan.q_idx is not None and plan.kv_idx is not None and plan.cu_seqlens is not None
        tensors += (plan.q_idx, plan.kv_idx, plan.cu_seqlens)

    # FA3 specializes its launch to these host sizes. The restart locations themselves are graph input data.
    signature = (
        plan.mode,
        plan.max_seqlen,
        plan.total_dist,
        tuple(t.shape for t in tensors),
        proj.data_ptr(),
        proj._version if not proj.requires_grad else None,
    )
    plan = dataclasses.replace(plan, q_idx=None, kv_idx=None, cu_seqlens=None)

    def run(q, k, v, relative, sinks, first, last, *packed):
        live_plan = (
            dataclasses.replace(plan, q_idx=packed[0], kv_idx=packed[1], cu_seqlens=packed[2]) if packed else plan
        )
        return _apply_distant_plan(
            (q, k, v, relative, proj, sinks, first, last), live_plan, backend, scaling, False, False
        )

    return signature, tensors, run


def warm_inkling2_relative_attn_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    extent: int,
    scaling: float,
    proj_requires_grad: bool = False,
) -> None:
    """Compile the fused relative-bias attention forward/backward kernels (sliding, padded, distant-prefix dense &
    varlen) for ``(dtype, num_heads, num_kv_heads, head_dim)`` on ``device``. Rank-local."""
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in FUSED_REL_ATTN_DTYPES
        or head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS
        or extent > MAX_REL_EXTENT
    ):
        return

    def _run_warm(seq: int, *, window: int | None, has_pad: bool, pos: torch.Tensor | None = None) -> None:
        q = torch.zeros((1, seq, num_heads, head_dim), device=device, dtype=dtype).transpose(1, 2).requires_grad_(True)
        k = (
            torch.zeros((1, seq, num_kv_heads, head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .requires_grad_(True)
        )
        v = (
            torch.zeros((1, seq, num_kv_heads, head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .requires_grad_(True)
        )
        r = torch.zeros((1, seq, num_heads, REL_BIAS_DIM), device=device, dtype=dtype, requires_grad=True)
        p = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=dtype, requires_grad=proj_requires_grad)
        s = (
            torch.zeros((1, seq, num_heads), device=device, dtype=dtype)
            .transpose(1, 2)
            .unsqueeze(-1)
            .requires_grad_(True)
        )
        mask = torch.ones((1, seq), device=device, dtype=torch.long) if has_pad else None
        out = inkling2_relative_attention(
            q, k, v, r, p, s, scaling, position_ids=pos, attention_mask=mask, sliding_window=window
        )
        inputs = [q, k, v, r, s] + ([p] if proj_requires_grad else [])
        torch.autograd.grad(out.sum(), inputs)

    # 1. Local/sliding and padded variants (HAS_DISTANT=False, HAS_PAD_MASK in {False, True}).
    for has_pad in (False, True):
        _run_warm(128, window=extent, has_pad=has_pad)
    # 2. Full-attention distant-prefix variants (dense + packed varlen + padded fallback) when S > extent.
    long_seq = extent + 128
    _run_warm(long_seq, window=None, has_pad=False)
    packed_pos = torch.cat([torch.arange(64, device=device), torch.arange(long_seq - 64, device=device)]).unsqueeze(0)
    _run_warm(long_seq, window=None, has_pad=False, pos=packed_pos)
    _run_warm(long_seq, window=None, has_pad=True)


def bench_rel_attn_cuda(
    *,
    seq_len: int = 4096,
    batch_size: int = 1,
    num_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    extent: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    iters: int = 10,
) -> dict[str, float]:
    """Quick CUDA microbenchmark comparing Triton-only vs distant-prefix FlashAttention hybrid on full and sliding
    Inkling-2 layers (forward + backward ms/call)."""
    device = torch.device("cuda")
    scale = head_dim**-0.5
    q = torch.randn((batch_size, seq_len, num_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
    k = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
    v = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
    r = torch.randn((batch_size, seq_len, num_heads, REL_BIAS_DIM), device=device, dtype=dtype)
    p = torch.randn((REL_BIAS_DIM, extent), device=device, dtype=dtype)
    s = torch.randn((batch_size, seq_len, num_heads), device=device, dtype=dtype).transpose(1, 2).unsqueeze(-1)
    do = torch.randn((batch_size, seq_len, num_heads, head_dim), device=device, dtype=dtype)
    results: dict[str, float] = {}

    def _measure(label: str, window: int | None, disable_fa: bool) -> None:
        prev = env_str(_DISTANT_FA_ENV)
        if disable_fa:
            os.environ[_DISTANT_FA_ENV] = "0"
        elif prev is not None:
            os.environ[_DISTANT_FA_ENV] = prev
        else:
            os.environ.pop(_DISTANT_FA_ENV, None)
        try:
            ql = q.detach().requires_grad_(True)
            kl = k.detach().requires_grad_(True)
            vl = v.detach().requires_grad_(True)
            rl = r.detach().requires_grad_(True)
            sl = s.detach().requires_grad_(True)
            for _ in range(3):
                out = inkling2_relative_attention(ql, kl, vl, rl, p, sl, scale, sliding_window=window)
                torch.autograd.grad(out, (ql, kl, vl, rl, sl), do)
            torch.cuda.synchronize()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t2 = torch.cuda.Event(enable_timing=True)
            fwd_ms = 0.0
            bwd_ms = 0.0
            for _ in range(iters):
                t0.record()
                out = inkling2_relative_attention(ql, kl, vl, rl, p, sl, scale, sliding_window=window)
                t1.record()
                torch.autograd.grad(out, (ql, kl, vl, rl, sl), do)
                t2.record()
                torch.cuda.synchronize()
                fwd_ms += t0.elapsed_time(t1)
                bwd_ms += t1.elapsed_time(t2)
            results[f"{label}_fwd_ms"] = fwd_ms / iters
            results[f"{label}_bwd_ms"] = bwd_ms / iters
        finally:
            if prev is None:
                os.environ.pop(_DISTANT_FA_ENV, None)
            else:
                os.environ[_DISTANT_FA_ENV] = prev

    _measure("sliding_triton", extent, True)
    _measure("full_triton", None, True)
    _measure("full_fa_hybrid", None, False)
    prof = _select_rel_attn_profile(dtype, device, head_dim)
    results["aligned_bias"] = float(prof.use_aligned_bias)
    return results
