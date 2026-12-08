"""Nemotron-H expert GEMMs, their adjoints, and shared-expert overlap."""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import inspect
import logging
import struct
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_str
from halo.kernels.fused_relu2 import fused_relu2_fwd
from halo.kernels.lowp.sm90_fp8_moe import resolve_fp8_projections, sm90_fp8_grouped_mm, warm_sm90_fp8_moe
from halo.log import is_global_main_process

try:
    import triton
    import triton.language as tl

    from halo.kernels.moe_permute import gather_reduce_rows as _gather_reduce_rows
    from halo.kernels.moe_route_sort import sort_routing_by_expert as _sort_routing_by_expert
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _gather_reduce_rows = None
    _sort_routing_by_expert = None

logger = logging.getLogger(__name__)

SONIC_MOE_DTYPES = (torch.bfloat16, torch.float16)
# 16-byte TMA alignment for 2-byte bf16/fp16 operands; narrow LoRA adapters (e.g. rank 32 < 128) stay on CUTLASS's
# small-tile F.grouped_mm path rather than Hopper's 128-wide persistent WGMMA tiles.
QUACK_ALIGN_ELEMENTS = 8
QUACK_MIN_GEMM_DIM = 128
_QUACK_SMALL_M_AVG_THRESHOLD = 128
_SONIC_RELU2_BLOCK_M = 512
_SONIC_RELU2_NUM_WARPS = 4
_SHARED_RELU2_BLOCK = 1024
_SHARED_RELU2_NUM_WARPS = 4
_GATHER_REDUCE_BLOCK_H = 1024
_PAD_ZERO_TAIL_BLOCK_H = 1024
_CU_LPT_POOL_SLOTS = 64
# 64-byte (16 int32) stride between packed cu_seqlens and lpt_perm satisfies TVM FFI's 16-byte tensor alignment
# requirement for every expert count E (including E=16 where E+1=17 int32 = 68 bytes would otherwise misalign).
_CU_LPT_ALIGN_I32 = 16
_CU_LPT_MAX_I32 = 1088
_SCRATCH_BUCKET_ROWS = 256
_QUACK_PROBE_ATOL_BF16 = 5e-2
_QUACK_PROBE_ATOL_FP16 = 2e-3
# Require QuACK presets to match or beat F.grouped_mm within 2% noise margin on live SM90 silicon.
_QUACK_MAX_REGRESSION_RATIO = 1.02
# Minimum token count for 4/4 Split-Sandwich (T/2 >= 256 keeps cuBLAS WGMMA saturated).
_SPLIT_SANDWICH_MIN_TOKENS = 512
# Leave completion headroom when admitting the receive slab and its live-row copies.
_MAX_DEVICE_COUNT_BYTES = 256 * 1024**2
_DEVICE_COUNT_PROGRESS_LANE_BYTES = 32 * 1024**2


class _QuackTileConfig(NamedTuple):
    """Explicit SM90 2-warpgroup tile/cluster configuration for direct ``quack.gemm.gemm`` + ``run_gemm_plan`` replay."""

    name: str
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    pingpong: bool
    is_dynamic_persistent: bool = False
    use_tma_gather: bool = False
    max_swizzle_size: int = 8


# Live-H200-proven SM90 gather_A-legal 2-warpgroup candidates (cluster_n=1, is_dynamic_persistent=False):
# 128x192_pp won BOTH varlen_m and varlen_k live on H200 (192 divides Nemotron hidden_size=2688 = 14*192);
# cooperative 256x{192,160,128} and 128x{256,128}_pp cover small/large M and K shapes with fail-closed per-preset checks.
_SM90_QUACK_DIRECT_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("128x192_pp", 128, 192, 2, 1, True),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x160_coop", 256, 160, 2, 1, False),
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
    _QuackTileConfig("128x256_pp", 128, 256, 2, 1, True),
    _QuackTileConfig("128x128_pp", 128, 128, 2, 1, True),
)

# Pruned SM90 2-warpgroup preset tuples for fallback gemm_interface(config=GemmConfig) paths.
_SM90_VARLEN_M_PRESETS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("2wg_pp_128x192_c2x1", 128, 192, 2, 1, True),
    ("2wg_pp_128x256_c2x1", 128, 256, 2, 1, True),
    ("2wg_pp_128x128_c2x1", 128, 128, 2, 1, True),
    ("2wg_coop_256x192_c2x1", 256, 192, 2, 1, False),
    ("2wg_coop_256x128_c2x1", 256, 128, 2, 1, False),
)
_SM90_VARLEN_K_PRESETS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("2wg_coop_256x128_c2x1", 256, 128, 2, 1, False),
    ("2wg_pp_128x192_c2x1", 128, 192, 2, 1, True),
    ("2wg_coop_256x192_c2x1", 256, 192, 2, 1, False),
    ("2wg_coop_128x256_c2x1", 128, 256, 2, 1, False),
    ("2wg_coop_128x128_c2x1", 128, 128, 2, 1, False),
)


def nemotron_sonic_moe_enabled() -> bool:
    return env_str("HALO_NEMOTRON_SONIC_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


def quack_grouped_mm_enabled() -> bool:
    return env_str("HALO_NEMOTRON_QUACK_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


def split_sandwich_enabled() -> bool:
    return env_str("HALO_NEMOTRON_SPLIT_SANDWICH", "1").strip().lower() not in ("0", "false", "no", "off")


def device_receive_counts_enabled() -> bool:
    """Use DeepEP's GPU prefix sums to avoid the fresh-dispatch CPU count poll when the API supports it."""
    return env_flag("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", True)


def nemotron_defer_dw1_enabled() -> bool:
    """Opt-out switch for deferring Split-Sandwich ``dW1(L)`` into Layer ``L-1``'s ``combine_bwd`` overlap window."""
    return env_str("HALO_NEMOTRON_DEFER_DW1", "1").strip().lower() not in ("0", "false", "no", "off")


_deferred_dw1_tls = threading.local()


def flush_deferred_nemotron_dw1() -> None:
    """Execute any pending cross-layer deferred ``dW1`` computation and accumulate into ``w1.grad``."""
    fn = getattr(_deferred_dw1_tls, "pending", None)
    if fn is not None:
        _deferred_dw1_tls.pending = None
        fn()


def _wait_pipelined_expert_params(param: torch.Tensor) -> None:
    """Fence current CUDA stream against any in-flight step-pipelined expert ``AdamWBF16`` update for ``param``."""
    if not param.is_cuda:
        return
    mod = sys.modules.get("halo.optimizers.adamw_bf16")
    if mod is not None:
        fn = getattr(mod, "wait_pipelined_param_updates", None)
        if fn is not None:
            fn(param)


# ---------------------------------------------------------------------------
# CPU-safe fallbacks when Triton is absent (macOS / CPU-only test hosts)
# ---------------------------------------------------------------------------


def _cpu_gather_reduce_rows(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def _cpu_sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, top_k = experts.shape
    device = experts.device
    flat_e = experts.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_tok = torch.arange(n_rows, device=device, dtype=torch.long).repeat_interleave(top_k)
    valid = (flat_e >= 0) & (flat_e < num_local_experts)
    ve, vw, vtok = flat_e[valid], flat_w[valid], flat_tok[valid]
    order = torch.argsort(ve, stable=True)
    sorted_e = ve[order]
    sorted_w = vw[order]
    sorted_tok = vtok[order]
    n_valid = sorted_e.shape[0]
    offs = torch.bincount(sorted_e, minlength=num_local_experts).cumsum(0, dtype=torch.int32)
    inv_map = torch.full((n_rows, top_k), n_valid, dtype=torch.long, device=device)
    if n_valid > 0:
        tok_order = torch.argsort(sorted_tok, stable=True)
        rp = sorted_tok[tok_order]
        tok_counts = torch.bincount(rp, minlength=n_rows)
        starts = tok_counts.cumsum(0) - tok_counts
        slot = torch.arange(n_valid, device=device, dtype=torch.long) - starts[rp]
        inv_map[rp, slot] = tok_order
    return sorted_tok, sorted_w, sorted_e, offs, inv_map


def _dispatch_gather_reduce_rows(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if _gather_reduce_rows is not None:
        return _gather_reduce_rows(src, inv_map, weight)
    return _cpu_gather_reduce_rows(src, inv_map, weight)


def _dispatch_sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _sort_routing_by_expert is not None:
        return _sort_routing_by_expert(experts, weights, num_local_experts, counts)
    return _cpu_sort_routing_by_expert(experts, weights, num_local_experts, counts)


# ---------------------------------------------------------------------------
# 256-row bucketed single-stream MoE transient scratch arena
# ---------------------------------------------------------------------------


class _MoEScratchArena:
    """Per-device reusable scratch slabs bucketed to multiples of 256 rows for strictly transient, single-stream MoE
    tensors (``a_fwd`` / ``y_exp`` / ``da_unscaled`` / ``du`` / ``a_weighted`` / ``dx_sorted``) that are never escaped
    to autograd or saved across layers. Eliminates ``CUDACachingAllocator`` segment splitting across varying per-layer
    ``N_sorted`` counts."""

    def __init__(self) -> None:
        self._slots: dict[tuple[str, int, torch.dtype, int], torch.Tensor] = {}

    def alloc_2d(
        self, slot_name: str, n_rows: int, width: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if n_rows == 0 or device.type != "cuda" or not torch.cuda.is_available():
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        bucket = ((n_rows + _SCRATCH_BUCKET_ROWS - 1) // _SCRATCH_BUCKET_ROWS) * _SCRATCH_BUCKET_ROWS
        key = (slot_name, dev_idx, dtype, width)
        buf = self._slots.get(key)
        if buf is None or buf.shape[0] < bucket or buf.shape[0] > max(bucket * 3, _SCRATCH_BUCKET_ROWS * 16):
            buf = torch.empty((bucket, width), device=device, dtype=dtype)
            self._slots[key] = buf
        return buf[:n_rows]

    def clear(self) -> None:
        self._slots.clear()


_MOE_SCRATCH_ARENA = _MoEScratchArena()


def clear_moe_scratch_arena() -> None:
    """Flush any pending deferred dW1 referencing arena memory, then release cached transient MoE scratch slabs."""
    flush_deferred_nemotron_dw1()
    _MOE_SCRATCH_ARENA.clear()


# ---------------------------------------------------------------------------
# Hopper SM90 2-warpgroup QuACK capability probe & micro-selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuackCaps:
    """Verified per-(device, dtype) QuACK SM90 2-warpgroup grouped-GEMM & fused-epilogue capabilities."""

    gemm_fn: Callable[..., Any] | None = None
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None
    pass_tuned_false: bool = False
    pass_config: bool = False
    cfg_varlen_m: Any = None
    cfg_varlen_m_small: Any = None
    cfg_varlen_m_gather: Any = None
    cfg_varlen_m_gather_small: Any = None
    cfg_varlen_k: Any = None
    cfg_varlen_k_gather: Any = None
    cfg_names: tuple[str, ...] = ()
    varlen_m_ok: bool = False
    varlen_m_gather_a_ok: bool = False
    varlen_k_gather_a_ok: bool = False
    varlen_k_dw2_view_ok: bool = False
    varlen_k_dw2_tbuf_ok: bool = False
    varlen_k_plain_ok: bool = False
    supports_batch_permute_m: bool = False
    supports_batch_permute_k: bool = False
    zeros_empty_varlen_k: bool = False
    zeros_empty_varlen_k_plain: bool = False
    # Optional runtime-probed fused WGMMA ReLU^2 epilogues (quack.gemm_interface.gemm_act / gemm_dact).
    gemm_act_fn: Callable[..., Any] | None = None
    gemm_act_mode: str = ""
    gemm_act_pass_tuned: bool = False
    gemm_act_supports_bperm: bool = False
    gemm_dact_fn: Callable[..., Any] | None = None
    gemm_dact_mode: str = ""
    gemm_dact_pass_tuned: bool = False
    gemm_dact_supports_bperm: bool = False
    gemm_dact_postact_scaled: bool = True
    gemm_dact_scale_fp32: bool = False
    gemm_dact_pass_out_bufs: bool = False
    # Per-operation SM90 2-WG winners selected on realistic Nemotron EP8 skewed shapes (fc1/fc2/dx2/dx1/dw1/dw2).
    cfg_fc1: Any = None
    cfg_fc2: Any = None
    cfg_dx2: Any = None
    cfg_dx1: Any = None
    cfg_dw1: Any = None
    cfg_dw2: Any = None
    fc1_mode: str = ""
    dx2_mode: str = ""
    bench_summary: str = ""


_DISABLED_QUACK_CAPS = QuackCaps()
_quack_caps_cache: dict[tuple[int, torch.dtype], QuackCaps] = {}
# Symbolic-layout plan cache for direct ``quack.gemm.gemm`` + ``run_gemm_plan`` replay, bypassing
# shape-keyed plan cache misses across dynamic DeepEP token counts.
_quack_direct_plan_cache: dict[tuple[Any, ...], Any] = {}
_quack_direct_loader: Callable[[], tuple[Callable[..., Any], Callable[..., Any]] | None] | None = None
_quack_gemm_loader: Callable[[], Callable[..., Any] | None] | None = None
_quack_config_cls_loader: Callable[[], type | None] | None = None
_quack_act_loader: Callable[[], tuple[Callable[..., Any] | None, Callable[..., Any] | None]] | None = None


def _default_load_quack_direct() -> tuple[Callable[..., Any], Callable[..., Any]] | None:
    try:
        from quack.gemm import gemm as quack_raw_gemm  # noqa: PLC0415 - optional SM90 dep
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan  # noqa: PLC0415 - optional SM90 dep

        return (quack_raw_gemm, quack_run_gemm_plan)
    except Exception:
        return None


def _default_load_quack_gemm() -> Callable[..., Any] | None:
    try:
        from quack.gemm_interface import gemm as quack_gemm  # noqa: PLC0415 - optional SM90 dep

        return quack_gemm
    except Exception:
        return None


def _default_load_quack_config_cls() -> type | None:
    try:
        from quack.gemm_config import GemmConfig  # noqa: PLC0415 - optional SM90 dep

        return GemmConfig
    except Exception:
        return None


def _default_load_quack_act_fns() -> tuple[Callable[..., Any] | None, Callable[..., Any] | None]:
    try:
        import quack.gemm_interface as qgi  # noqa: PLC0415 - optional SM90 dep

        return getattr(qgi, "gemm_act", None), getattr(qgi, "gemm_dact", None)
    except Exception:
        return None, None


def reset_quack_caps_cache() -> None:
    """Clear cached QuACK probe outcomes and symbolic direct plans (intended for tests)."""
    _quack_caps_cache.clear()
    _quack_direct_plan_cache.clear()


def _ensure_16b_aligned(t: torch.Tensor | None) -> torch.Tensor | None:
    """Ensure a 1D QuACK metadata tensor (``cu_seqlens_*``, ``A_idx``, ``batch_idx_permute``) is contiguous and
    16-byte aligned for TVM FFI; zero-copy on already-aligned tensors."""
    if t is None:
        return None
    if t.is_contiguous() and (t.data_ptr() & 15) == 0:
        return t
    return t.contiguous().clone()


def _run_quack_direct_cached(
    cfg: _QuackTileConfig,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
) -> None:
    """Launch QuACK directly via a symbolic-layout-cached ``_GemmPlan`` (``quack.gemm.gemm`` + ``run_gemm_plan``),
    applying explicit SM90 2-warpgroup tile/cluster configs and eliminating dynamic-shape plan cache misses."""
    raw_gemm, run_plan = direct_fns
    cu_seqlens_m = _ensure_16b_aligned(cu_seqlens_m)
    cu_seqlens_k = _ensure_16b_aligned(cu_seqlens_k)
    a_idx = _ensure_16b_aligned(a_idx)
    batch_idx_permute = _ensure_16b_aligned(batch_idx_permute)
    # quack.gemm.gemm expects B in (E, N, K) / (N, total_K) layout (transposed relative to gemm_interface).
    b_nk = b.mT
    varlen_kind = "m" if cu_seqlens_m is not None else "k"
    a_major = "k" if a.stride(-1) == 1 else "m"
    b_major = "k" if b_nk.stride(-1) == 1 else "n"
    d_major = "n" if out.stride(-1) == 1 else "m"
    dev_idx = a.device.index if a.device.index is not None else -1
    sym_key = (
        id(raw_gemm),
        dev_idx,
        a.dtype,
        b_nk.dtype,
        out.dtype,
        varlen_kind,
        a_major,
        b_major,
        d_major,
        a_idx is not None,
        batch_idx_permute is not None,
        cfg,
    )
    plan = _quack_direct_plan_cache.get(sym_key)
    if plan is None:
        plan = raw_gemm(
            a,
            b_nk,
            out,
            None,
            None,
            cfg.tile_m,
            cfg.tile_n,
            cfg.cluster_m,
            cfg.cluster_n,
            1,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=cfg.is_dynamic_persistent,
            max_swizzle_size=cfg.max_swizzle_size,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=a_idx,
            batch_idx_permute=batch_idx_permute,
            use_tma_gather=cfg.use_tma_gather,
        )
        if plan is not None:
            _quack_direct_plan_cache[sym_key] = plan
        return
    run_plan(
        plan,
        a,
        b_nk,
        out,
        None,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=a_idx,
        batch_idx_permute=batch_idx_permute,
    )


def _build_gemm_config(
    config_cls: type | None,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    pingpong: bool,
) -> Any:
    """Construct a ``quack.gemm_config.GemmConfig`` inspecting live dataclass fields for ABI resilience."""
    if config_cls is None:
        return None
    try:
        if dataclasses.is_dataclass(config_cls):
            valid_fields = {f.name for f in dataclasses.fields(config_cls)}
        else:
            valid_fields = set(inspect.signature(config_cls).parameters)
        candidates: dict[str, Any] = {
            "tile_m": tile_m,
            "tile_n": tile_n,
            "cluster_m": cluster_m,
            "cluster_n": cluster_n,
            "pingpong": pingpong,
        }
        kw = {k: v for k, v in candidates.items() if k in valid_fields}
        if not kw:
            return None
        return config_cls(**kw)
    except Exception:
        return None


def _build_preset_configs(
    config_cls: type | None,
    presets: tuple[tuple[str, int, int, int, int, bool], ...],
) -> list[tuple[str, Any]]:
    built: list[tuple[str, Any]] = []
    for name, tm, tn, cm, cn, pp in presets:
        cfg = _build_gemm_config(config_cls, tm, tn, cm, cn, pp)
        if cfg is not None:
            built.append((name, cfg))
    return built


def _grouped_mm_varlen_m_eager(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    total_m = mat_a.shape[0]
    out_n = mat_b.shape[-1]
    if total_m == 0:
        return mat_a.new_empty((0, out_n))
    out = mat_a.new_empty((total_m, out_n))
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(mat_a[start:end], mat_b[e], out=out[start:end])
        start = end
    return out


def _grouped_mm_varlen_k_eager(mat_a_t: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    num_groups = offs.shape[0]
    m_out = mat_a_t.shape[0]
    n_out = mat_b.shape[1]
    out = torch.zeros((num_groups, m_out, n_out), device=mat_a_t.device, dtype=mat_a_t.dtype)
    if mat_b.shape[0] == 0:
        return out
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(mat_a_t[:, start:end], mat_b[start:end, :], out=out[e])
        start = end
    return out


def _call_quack_varlen_m(
    gemm_fn: Callable[..., Any] | None,
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
    pass_tuned_false: bool,
    config: Any = None,
    out: torch.Tensor | None = None,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else a.shape[0]
    if out is None:
        out = torch.empty((total_m, b.shape[-1]), device=a.device, dtype=a.dtype)
    if direct_fns is not None and isinstance(config, _QuackTileConfig):
        _run_quack_direct_cached(
            config,
            a,
            b,
            out,
            cu_seqlens_m=cu_seqlens_m,
            a_idx=a_idx,
            batch_idx_permute=batch_idx_permute,
            direct_fns=direct_fns,
        )
        return out
    assert gemm_fn is not None
    cu_seqlens_m = _ensure_16b_aligned(cu_seqlens_m)
    assert cu_seqlens_m is not None
    a_idx = _ensure_16b_aligned(a_idx)
    batch_idx_permute = _ensure_16b_aligned(batch_idx_permute)
    kw: dict[str, Any] = {"out": out, "cu_seqlens_m": cu_seqlens_m}
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = batch_idx_permute
    if pass_tuned_false:
        kw["tuned"] = False
    if config is not None:
        kw["config"] = config
    gemm_fn(a, b, **kw)
    return out


def _call_quack_varlen_k(
    gemm_fn: Callable[..., Any] | None,
    a_m_major: torch.Tensor,
    b_kn: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
    pass_tuned_false: bool,
    config: Any = None,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> None:
    if direct_fns is not None and isinstance(config, _QuackTileConfig):
        _run_quack_direct_cached(
            config,
            a_m_major,
            b_kn,
            out,
            cu_seqlens_k=cu_seqlens_k,
            a_idx=a_idx,
            batch_idx_permute=batch_idx_permute,
            direct_fns=direct_fns,
        )
        return
    assert gemm_fn is not None
    cu_seqlens_k = _ensure_16b_aligned(cu_seqlens_k)
    assert cu_seqlens_k is not None
    a_idx = _ensure_16b_aligned(a_idx)
    batch_idx_permute = _ensure_16b_aligned(batch_idx_permute)
    kw: dict[str, Any] = {"out": out, "cu_seqlens_k": cu_seqlens_k}
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = batch_idx_permute
    if pass_tuned_false:
        kw["tuned"] = False
    if config is not None:
        kw["config"] = config
    gemm_fn(a_m_major, b_kn, **kw)


def _skewed_bench_counts(num_experts: int, total_rows: int) -> list[int]:
    """Generate a realistic skewed MoE expert count vector (with 1-2 empty experts) aligned to 16."""
    if num_experts <= 1:
        return [max(16, (total_rows // 16) * 16)]
    weights = [1.0 / ((i + 1) ** 1.15) for i in range(num_experts)]
    if num_experts >= 8:
        weights[-1] = 0.0
    if num_experts >= 16:
        weights[-2] = 0.0
    w_sum = sum(weights) or 1.0
    counts = [int((total_rows * w / w_sum) // 16) * 16 for w in weights]
    rem = max(0, total_rows - sum(counts))
    counts[0] += (rem // 16) * 16
    return counts


def _time_cuda_callable_us(fn: Callable[[], Any], device: torch.device, *, warmup: int = 2, iters: int = 3) -> float:
    """Measure median/mean execution time in microseconds via CUDA events (called only during warmup)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for _ in range(iters):
        fn()
    ev_e.record()
    torch.cuda.synchronize(device)
    return float(ev_s.elapsed_time(ev_e) * 1000.0 / max(iters, 1))


def _arbitrate_fused_epilogue(
    epilogue_fn: Callable[[], Any],
    competitor_fn: Callable[[], Any],
    device: torch.device,
    *,
    label: str,
) -> bool:
    """Return ``True`` iff ``epilogue_fn`` matches or beats ``competitor_fn`` on ``device`` (fail-closed)."""
    try:
        ep_us = _time_cuda_callable_us(epilogue_fn, device)
        comp_us = _time_cuda_callable_us(competitor_fn, device)
    except Exception as exc:
        if is_global_main_process():
            logger.info("Nemotron QuACK %s arbitration skipped (%s: %s)", label, type(exc).__name__, exc)
        return False
    keep = ep_us <= comp_us
    if is_global_main_process():
        logger.info(
            "Nemotron QuACK %s arbitration: fused (%.1f us) vs 2-WG+Triton (%.1f us) -> %s",
            label,
            ep_us,
            comp_us,
            "keeping fused epilogue" if keep else "selecting direct 2-WG+Triton",
        )
    return keep


def _select_best_config(
    candidates: list[tuple[str, Any]],
    verify_fn: Callable[[Any], bool],
    bench_fn: Callable[[Any], Any] | None,
    baseline_fn: Callable[[], Any] | None,
    device: torch.device,
) -> tuple[bool, str, Any, float]:
    """Verify candidate configs on 2 distinct buffers and (on CUDA) micro-benchmark all passing presets against
    ``baseline_fn`` so a slower 1-WG or mismatched config can NEVER regress against ``F.grouped_mm``."""
    passing: list[tuple[str, Any]] = []
    for name, cfg in candidates:
        if verify_fn(cfg):
            passing.append((name, cfg))
    if not passing:
        return False, "", None, 0.0
    if device.type != "cuda" or bench_fn is None or baseline_fn is None or not torch.cuda.is_available():
        return True, passing[0][0], passing[0][1], 1.0

    try:
        base_us = _time_cuda_callable_us(baseline_fn, device)
    except Exception:
        return True, passing[0][0], passing[0][1], 1.0

    best_name, best_cfg, best_us = "", None, float("inf")
    for name, cfg in passing:
        try:
            us = _time_cuda_callable_us(lambda c=cfg: bench_fn(c), device)
        except Exception:
            continue
        if us < best_us:
            best_name, best_cfg, best_us = name, cfg, us
    if best_us == float("inf"):
        return False, "", None, 0.0
    if base_us > 0.0 and best_us > base_us * _QUACK_MAX_REGRESSION_RATIO:
        return False, "", None, base_us / best_us
    return True, best_name, best_cfg, (base_us / best_us if best_us > 0.0 else 1.0)


def _invoke_quack_gemm_act(
    act_fn: Callable[..., Any],
    mode: str,
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    config: Any,
    *,
    pass_tuned_false: bool,
    preact_out: torch.Tensor,
    postact_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch verified ``quack.gemm_interface.gemm_act(..., activation='relu_sq')`` returning ``(preact, postact)``."""
    cu_seqlens_m = _ensure_16b_aligned(cu_seqlens_m)
    assert cu_seqlens_m is not None
    a_idx = _ensure_16b_aligned(a_idx)
    lpt_perm = _ensure_16b_aligned(lpt_perm)
    kw: dict[str, Any] = {"activation": "relu_sq", "cu_seqlens_m": cu_seqlens_m}
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if lpt_perm is not None:
        kw["batch_idx_permute"] = lpt_perm
    if pass_tuned_false:
        kw["tuned"] = False
    if config is not None:
        kw["config"] = config
    if mode == "out_pair_store_preact":
        kw["out"] = preact_out
        kw["postact_out"] = postact_out
        kw["store_preact"] = True
        res = act_fn(a, b, **kw)
        if isinstance(res, tuple) and len(res) >= 2:
            return res[0], res[1]
        return preact_out, postact_out
    if mode == "store_preact_return":
        kw["store_preact"] = True
        res = act_fn(a, b, **kw)
        return res[0], res[1]
    raise RuntimeError(f"Unsupported gemm_act mode: {mode}")


def _probe_quack_gemm_act(
    act_fn: Callable[..., Any] | None,
    *,
    a_tok: list[torch.Tensor],
    b_std: list[torch.Tensor],
    offs_list: list[torch.Tensor],
    cu_list: list[torch.Tensor],
    tok_idx_list: list[torch.Tensor],
    tok_idx_long_list: list[torch.Tensor],
    lpt_perm: torch.Tensor | None,
    config: Any,
    atol: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Callable[..., Any] | None, str, bool, bool]:
    """Multi-call distinct-buffer + dynamic-shape parity probe for fused WGMMA ``gemm_act(..., activation='relu_sq')``."""
    if act_fn is None:
        return None, "", False, False
    try:
        params = set(inspect.signature(act_fn).parameters)
    except (TypeError, ValueError):
        return None, "", False, False
    if "activation" not in params or "cu_seqlens_m" not in params or "A_idx" not in params:
        return None, "", False, False
    pass_tuned = "tuned" in params
    pass_cfg = None if isinstance(config, _QuackTileConfig) else (config if "config" in params else None)
    supports_bperm = "batch_idx_permute" in params
    perm = lpt_perm if supports_bperm else None
    modes: list[str] = []
    if "out" in params and "postact_out" in params and "store_preact" in params:
        modes.append("out_pair_store_preact")
    if "store_preact" in params:
        modes.append("store_preact_return")

    n_dim = b_std[0].shape[-1]
    last_reason = "no_supported_mode"
    for mode in modes:
        ok = True
        for i in range(len(a_tok)):
            try:
                total_m = tok_idx_list[i].shape[0]
                pre_buf = torch.empty((total_m, n_dim), device=device, dtype=dtype)
                post_buf = torch.empty((total_m, n_dim), device=device, dtype=dtype)
                pre, post = _invoke_quack_gemm_act(
                    act_fn,
                    mode,
                    a_tok[i],
                    b_std[i],
                    cu_list[i],
                    tok_idx_list[i],
                    perm,
                    pass_cfg,
                    pass_tuned_false=pass_tuned,
                    preact_out=pre_buf,
                    postact_out=post_buf,
                )
                ref_pre = _grouped_mm_varlen_m_eager(
                    a_tok[i].index_select(0, tok_idx_long_list[i]), b_std[i], offs_list[i]
                )
                ref_post = F.relu(ref_pre.float()).square().to(dtype)
                if not (torch.isfinite(pre).all() and torch.isfinite(post).all()):
                    last_reason = f"{mode}[{i}]:nonfinite"
                    ok = False
                    break
                pre_err = (pre.float() - ref_pre.float()).abs().max().item()
                if pre_err > atol:
                    last_reason = f"{mode}[{i}]:pre_err={pre_err:.4f}"
                    ok = False
                    break
                post_err = (post.float() - ref_post.float()).abs().max().item()
                if post_err > atol:
                    last_reason = f"{mode}[{i}]:post_err={post_err:.4f}"
                    ok = False
                    break
            except Exception as exc:
                last_reason = f"{mode}[{i}]:{type(exc).__name__}:{exc}"
                ok = False
                break
        if ok:
            return act_fn, mode, pass_tuned, supports_bperm
    if device.type == "cuda" and is_global_main_process():
        logger.info("Nemotron QuACK gemm_act('relu_sq') probe skipped (%s)", last_reason)
    return None, "", False, False


def _invoke_quack_gemm_dact(
    dact_fn: Callable[..., Any],
    preact_kw: str,
    d_out: torch.Tensor,
    w2_t: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    config: Any,
    *,
    pass_tuned_false: bool,
    need_ds: bool,
    scale_fp32: bool = False,
    postact_scaled: bool = True,
    dx_out: torch.Tensor | None = None,
    postact_out: torch.Tensor | None = None,
    need_aw: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Dispatch verified ``quack.gemm_interface.gemm_dact(..., activation='relu_sq', colvec_scale=..., colvec_reduce=...)``
    returning ``(du, a_weighted, ds)`` directly from Hopper's WGMMA epilogue with zero ``da_unscaled`` HBM traffic."""
    cu_seqlens_m = _ensure_16b_aligned(cu_seqlens_m)
    assert cu_seqlens_m is not None
    a_idx = _ensure_16b_aligned(a_idx)
    lpt_perm = _ensure_16b_aligned(lpt_perm)
    w_scale = weights.float() if (scale_fp32 and weights.dtype != torch.float32) else weights
    kw: dict[str, Any] = {
        preact_kw: u,
        "activation": "relu_sq",
        "cu_seqlens_m": cu_seqlens_m,
        "colvec_scale": w_scale,
        "colvec_reduce": need_ds,
    }
    if dx_out is not None:
        kw["dx_out"] = dx_out
    if postact_out is not None:
        kw["postact_out"] = postact_out
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if lpt_perm is not None:
        kw["batch_idx_permute"] = lpt_perm
    if pass_tuned_false:
        kw["tuned"] = False
    if config is not None:
        kw["config"] = config
    res = dact_fn(d_out, w2_t, **kw)
    if not isinstance(res, tuple) or len(res) < 2:
        raise RuntimeError(f"Unexpected gemm_dact return type: {type(res).__name__}")
    du = res[0]
    a_weighted = res[1]
    if need_aw and not postact_scaled:
        # QuACK's dact epilogue returns unscaled postact = relu(u)^2; apply row routing weights in place.
        w_col = (weights if weights.dtype == a_weighted.dtype else weights.to(a_weighted.dtype)).unsqueeze(1)
        a_weighted = a_weighted.mul_(w_col)
    ds = res[2] if (need_ds and len(res) >= 3) else None
    return du, a_weighted, ds


def _probe_quack_gemm_dact(
    dact_fn: Callable[..., Any] | None,
    *,
    a_tok: list[torch.Tensor],
    b_t_base: list[torch.Tensor],
    u_bufs: list[torch.Tensor],
    weights_list: list[torch.Tensor],
    offs_list: list[torch.Tensor],
    cu_list: list[torch.Tensor],
    tok_idx_list: list[torch.Tensor],
    tok_idx_long_list: list[torch.Tensor],
    lpt_perm: torch.Tensor | None,
    config: Any,
    atol: float,
) -> tuple[Callable[..., Any] | None, str, bool, bool, bool, bool, bool]:
    """Multi-call distinct-buffer + dynamic-shape exact-adjoint parity probe for fused WGMMA ``gemm_dact('relu_sq')``
    verifying all three outputs ``(du, a_weighted, ds)`` across both native/fp32 ``colvec_scale`` dtypes and
    scaled/unscaled ``postact_out`` contracts.

    Returns ``(fn, preact_kw, pass_tuned, supports_bperm, postact_scaled, scale_fp32, pass_out_bufs)``."""
    empty_res = (None, "", False, False, True, False, False)
    if dact_fn is None:
        return empty_res
    device = a_tok[0].device
    try:
        params = set(inspect.signature(dact_fn).parameters)
    except (TypeError, ValueError):
        return empty_res
    required = {"activation", "cu_seqlens_m", "A_idx", "colvec_scale", "colvec_reduce"}
    missing = required - params
    if missing:
        if device.type == "cuda" and is_global_main_process():
            logger.info("Nemotron QuACK gemm_dact('relu_sq') probe skipped (missing params: %s)", sorted(missing))
        return empty_res
    preact_kw = "PreAct" if "PreAct" in params else ("preact" if "preact" in params else "")
    if not preact_kw:
        if device.type == "cuda" and is_global_main_process():
            logger.info("Nemotron QuACK gemm_dact('relu_sq') probe skipped (no PreAct/preact parameter)")
        return empty_res
    pass_tuned = "tuned" in params
    pass_cfg = None if isinstance(config, _QuackTileConfig) else (config if "config" in params else None)
    supports_bperm = "batch_idx_permute" in params
    has_out_buf_params = "dx_out" in params and "postact_out" in params
    perm = lpt_perm if supports_bperm else None

    # Precompute reference (ref_du, ref_aw, ref_a, ref_ds) once across all probe cases.
    refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(len(a_tok)):
        ref_da = _grouped_mm_varlen_m_eager(
            a_tok[i].index_select(0, tok_idx_long_list[i]), b_t_base[i].transpose(1, 2), offs_list[i]
        )
        ref_du, ref_aw, ref_ds = _sonic_relu2_bwd_fused(
            u_bufs[i], ref_da, weights_list[i], need_du=True, need_aw=True, need_ds=True, use_arena=False
        )
        assert ref_du is not None and ref_aw is not None and ref_ds is not None
        ref_a = F.relu(u_bufs[i].float()).square().to(u_bufs[i].dtype)
        refs.append((ref_du, ref_aw, ref_a, ref_ds))

    last_reason = "no_candidate_matched"
    out_buf_modes = (True, False) if has_out_buf_params else (False,)
    for pass_out_bufs in out_buf_modes:
        for scale_fp32 in (False, True):
            # Detect whether gemm_dact returns postact already scaled by colvec_scale or unscaled act(PreAct).
            detected_postact_scaled: bool | None = None
            ok = True
            for i in range(len(a_tok)):
                try:
                    dx_buf = torch.empty_like(u_bufs[i]) if pass_out_bufs else None
                    pa_buf = torch.empty_like(u_bufs[i]) if pass_out_bufs else None
                    du, raw_pa, ds = _invoke_quack_gemm_dact(
                        dact_fn,
                        preact_kw,
                        a_tok[i],
                        b_t_base[i].transpose(1, 2),
                        u_bufs[i],
                        weights_list[i],
                        cu_list[i],
                        tok_idx_list[i],
                        perm,
                        pass_cfg,
                        pass_tuned_false=pass_tuned,
                        need_ds=True,
                        scale_fp32=scale_fp32,
                        postact_scaled=True,
                        dx_out=dx_buf,
                        postact_out=pa_buf,
                        need_aw=True,
                    )
                    if ds is None:
                        last_reason = f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:ds_is_None"
                        ok = False
                        break
                    ref_du, ref_aw, ref_a, ref_ds = refs[i]
                    if not (torch.isfinite(du).all() and torch.isfinite(raw_pa).all() and torch.isfinite(ds).all()):
                        last_reason = f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:nonfinite"
                        ok = False
                        break
                    if not torch.allclose(du.float(), ref_du.float(), rtol=3e-2, atol=atol):
                        du_err = (du.float() - ref_du.float()).abs().max().item()
                        last_reason = f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:du_err={du_err:.4f}"
                        ok = False
                        break
                    ds_atol = max(atol, 0.05 * float(ref_ds.float().abs().mean().item()))
                    if not torch.allclose(ds.float(), ref_ds.float(), rtol=3e-2, atol=ds_atol):
                        ds_err = (ds.float() - ref_ds.float()).abs().max().item()
                        last_reason = f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:ds_err={ds_err:.4f}"
                        ok = False
                        break
                    matches_scaled = torch.allclose(raw_pa.float(), ref_aw.float(), rtol=3e-2, atol=atol)
                    matches_unscaled = torch.allclose(raw_pa.float(), ref_a.float(), rtol=3e-2, atol=atol)
                    if not (matches_scaled or matches_unscaled):
                        aw_err = (raw_pa.float() - ref_aw.float()).abs().max().item()
                        a_err = (raw_pa.float() - ref_a.float()).abs().max().item()
                        last_reason = (
                            f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:"
                            f"pa_err(aw={aw_err:.4f},a={a_err:.4f})"
                        )
                        ok = False
                        break
                    case_scaled = (
                        bool(matches_scaled and not matches_unscaled) if matches_scaled != matches_unscaled else True
                    )
                    if detected_postact_scaled is None:
                        detected_postact_scaled = case_scaled
                    elif detected_postact_scaled != case_scaled:
                        last_reason = (
                            f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:inconsistent_postact_scale"
                        )
                        ok = False
                        break
                except Exception as exc:
                    last_reason = f"out_bufs={pass_out_bufs},fp32_scale={scale_fp32}[{i}]:{type(exc).__name__}:{exc}"
                    ok = False
                    break
            if ok and detected_postact_scaled is not None:
                return (
                    dact_fn,
                    preact_kw,
                    pass_tuned,
                    supports_bperm,
                    detected_postact_scaled,
                    scale_fp32,
                    pass_out_bufs,
                )
    if device.type == "cuda" and is_global_main_process():
        logger.info("Nemotron QuACK gemm_dact('relu_sq') probe skipped (%s)", last_reason)
    return empty_res


@dataclass(frozen=True, slots=True)
class _QuackProbeSetup:
    gemm_fn: Callable[..., Any] | None
    resolved_gemm_fn: Callable[..., Any] | None
    active_direct: tuple[Callable[..., Any], Callable[..., Any]] | None
    use_direct: bool
    config_cls: type | None
    act_fn: Callable[..., Any] | None
    dact_fn: Callable[..., Any] | None
    has_a_idx: bool
    has_bperm: bool
    pass_tuned_false: bool
    pass_config: bool
    m_candidates: list[tuple[str, Any]]
    k_candidates: list[tuple[str, Any]]
    atol: float


@dataclass(frozen=True, slots=True)
class _QuackProbeTensors:
    num_experts: int
    k_dim: int
    n_dim: int
    num_cases: int
    lpt: torch.Tensor
    gen: torch.Generator
    offs_list: list[torch.Tensor]
    cu_list: list[torch.Tensor]
    tok_idx_list: list[torch.Tensor]
    tok_idx_long_list: list[torch.Tensor]
    a_seq: list[torch.Tensor]
    a_tok: list[torch.Tensor]
    b_std: list[torch.Tensor]
    b_t_base: list[torch.Tensor]
    b_k: list[torch.Tensor]


@dataclass(frozen=True, slots=True)
class _QuackBenchTensors:
    offs_lg: torch.Tensor
    cu_lg: torch.Tensor
    lpt_lg: torch.Tensor | None
    offs_sm: torch.Tensor
    cu_sm: torch.Tensor
    lpt_sm: torch.Tensor | None
    idx_lg: torch.Tensor
    idx_lg_long: torch.Tensor
    idx_sm: torch.Tensor
    idx_sm_long: torch.Tensor
    a_lg: torch.Tensor
    a_sm: torch.Tensor
    am_lg: torch.Tensor
    tok: torch.Tensor
    w: torch.Tensor
    w_t: torch.Tensor
    g_lg: torch.Tensor
    u_lg: torch.Tensor
    sw_lg: torch.Tensor
    out_m_lg: torch.Tensor
    out_m_sm: torch.Tensor
    out_m_lg2: torch.Tensor
    out_h_lg: torch.Tensor
    out_k: torch.Tensor
    out_dw2: torch.Tensor


@dataclass(frozen=True, slots=True)
class _VarlenMProbeResult:
    supports_bperm_m: bool
    perm_m: torch.Tensor | None
    varlen_m_ok: bool
    name_m: str
    cfg_m: Any
    cfg_m_small: Any
    varlen_m_gather_a_ok: bool
    name_m_gather: str
    cfg_m_gather: Any
    cfg_m_gather_small: Any
    cfg_fc1: Any
    cfg_fc2: Any
    cfg_dx2: Any
    cfg_dx1: Any
    fc1_mode: str
    dx2_mode: str


@dataclass(frozen=True, slots=True)
class _VarlenKGatherProbeResult:
    supports_bperm_k: bool
    varlen_k_gather_a_ok: bool
    zeros_empty_varlen_k: bool
    varlen_k_dw2_view_ok: bool
    varlen_k_dw2_tbuf_ok: bool
    name_k_gather: str
    cfg_k_gather: Any
    cfg_dw1: Any
    cfg_dw2: Any


def _resolve_quack_probe_candidates(
    gemm_fn: Callable[..., Any] | None,
    *,
    dtype: torch.dtype,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None,
    config_cls: type | None,
    act_fn: Callable[..., Any] | None,
    dact_fn: Callable[..., Any] | None,
    allow_direct_auto: bool,
) -> _QuackProbeSetup | None:
    if direct_fns is None and gemm_fn is None and allow_direct_auto:
        d_loader = _quack_direct_loader if _quack_direct_loader is not None else _default_load_quack_direct
        direct_fns = d_loader()
    if gemm_fn is None:
        loader = _quack_gemm_loader if _quack_gemm_loader is not None else _default_load_quack_gemm
        gemm_fn = loader()
    if direct_fns is None and gemm_fn is None:
        return None

    use_direct = direct_fns is not None
    if use_direct:
        has_a_idx = True
        has_bperm = True
        pass_tuned_false = False
        pass_config = True
        m_candidates: list[tuple[str, Any]] = [(cfg.name, cfg) for cfg in _SM90_QUACK_DIRECT_CANDIDATES]
        k_candidates: list[tuple[str, Any]] = [(cfg.name, cfg) for cfg in _SM90_QUACK_DIRECT_CANDIDATES]
    else:
        assert gemm_fn is not None
        try:
            params = set(inspect.signature(gemm_fn).parameters)
        except (TypeError, ValueError):
            return None
        if "cu_seqlens_m" not in params or "cu_seqlens_k" not in params or "out" not in params:
            return None
        has_a_idx = "A_idx" in params
        has_bperm = "batch_idx_permute" in params
        pass_tuned_false = "tuned" in params
        pass_config = "config" in params
        if config_cls is None and pass_config:
            cfg_loader = (
                _quack_config_cls_loader if _quack_config_cls_loader is not None else _default_load_quack_config_cls
            )
            config_cls = cfg_loader()
        m_candidates = _build_preset_configs(config_cls, _SM90_VARLEN_M_PRESETS) if pass_config else []
        k_candidates = _build_preset_configs(config_cls, _SM90_VARLEN_K_PRESETS) if pass_config else []
        if not m_candidates:
            m_candidates = [("default", None)]
        if not k_candidates:
            k_candidates = [("default", None)]

    atol = _QUACK_PROBE_ATOL_BF16 if dtype == torch.bfloat16 else _QUACK_PROBE_ATOL_FP16
    if act_fn is None and dact_fn is None:
        act_loader = _quack_act_loader if _quack_act_loader is not None else _default_load_quack_act_fns
        act_fn, dact_fn = act_loader()

    active_direct = direct_fns if use_direct else None
    resolved_gemm_fn = gemm_fn if gemm_fn is not None else (direct_fns[0] if direct_fns is not None else None)
    return _QuackProbeSetup(
        gemm_fn=gemm_fn,
        resolved_gemm_fn=resolved_gemm_fn,
        active_direct=active_direct,
        use_direct=use_direct,
        config_cls=config_cls,
        act_fn=act_fn,
        dact_fn=dact_fn,
        has_a_idx=has_a_idx,
        has_bperm=has_bperm,
        pass_tuned_false=pass_tuned_false,
        pass_config=pass_config,
        m_candidates=m_candidates,
        k_candidates=k_candidates,
        atol=atol,
    )


def _build_quack_probe_tensors(device: torch.device, dtype: torch.dtype) -> _QuackProbeTensors:
    # Three cases: calls 0 & 1 share shape (24 -> 48) on distinct buffers to catch stale TMA descriptors;
    # call 2 changes dynamic shape (36 -> 72) to verify symbolic _GemmPlan replay across dynamic DeepEP sizes.
    # Every case keeps two empty experts (0 and 2), >= 128 dims, and wire-padded outer stride.
    num_experts = 4
    k_dim = QUACK_MIN_GEMM_DIM
    wire_k = k_dim + 16
    n_dim = QUACK_MIN_GEMM_DIM
    case_specs = ((24, [0, 16, 0, 32]), (24, [0, 16, 0, 32]), (36, [0, 24, 0, 48]))
    lpt = torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32)

    gen = torch.Generator(device=device)
    gen.manual_seed(17)

    offs_list: list[torch.Tensor] = []
    cu_list: list[torch.Tensor] = []
    tok_idx_list: list[torch.Tensor] = []
    tok_idx_long_list: list[torch.Tensor] = []
    a_seq: list[torch.Tensor] = []
    a_tok: list[torch.Tensor] = []
    b_std: list[torch.Tensor] = []
    b_t_base: list[torch.Tensor] = []
    b_k: list[torch.Tensor] = []
    for n_tokens, counts in case_specs:
        total_m = sum(counts)
        offs_i = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        cu_i = F.pad(offs_i, (1, 0)).to(torch.int32)
        tok_i = ((torch.arange(total_m, device=device, dtype=torch.int32) * 7) % n_tokens).to(torch.int32)
        offs_list.append(offs_i)
        cu_list.append(cu_i)
        tok_idx_list.append(tok_i)
        tok_idx_long_list.append(tok_i.long())
        a_seq.append(torch.randn((total_m, k_dim), device=device, dtype=dtype, generator=gen) * 0.1)
        a_tok.append((torch.randn((n_tokens, wire_k), device=device, dtype=dtype, generator=gen) * 0.1)[:, :k_dim])
        b_std.append(torch.randn((num_experts, k_dim, n_dim), device=device, dtype=dtype, generator=gen) * 0.1)
        b_t_base.append(torch.randn((num_experts, n_dim, k_dim), device=device, dtype=dtype, generator=gen) * 0.1)
        b_k.append(torch.randn((total_m, n_dim), device=device, dtype=dtype, generator=gen) * 0.1)

    return _QuackProbeTensors(
        num_experts=num_experts,
        k_dim=k_dim,
        n_dim=n_dim,
        num_cases=len(case_specs),
        lpt=lpt,
        gen=gen,
        offs_list=offs_list,
        cu_list=cu_list,
        tok_idx_list=tok_idx_list,
        tok_idx_long_list=tok_idx_long_list,
        a_seq=a_seq,
        a_tok=a_tok,
        b_std=b_std,
        b_t_base=b_t_base,
        b_k=b_k,
    )


def _build_quack_bench_tensors(device: torch.device, dtype: torch.dtype) -> _QuackBenchTensors:
    # Optional CUDA micro-benchmark tensors matching realistic skewed Nemotron-3.5-Lightning EP8
    # (E=16, H=2688 wire-padded to 2816, M=1856, n_recv=16384, total_rows=24576 -> spills H200's 50 MiB L2).
    b_e, b_k_dim, b_wire_k, b_n_dim = 16, 2688, 2816, 1856
    b_n_recv = 16384
    counts_lg = _skewed_bench_counts(b_e, 24576)
    counts_sm = _skewed_bench_counts(b_e, b_e * 64)
    b_m_large, b_m_small = sum(counts_lg), sum(counts_sm)
    b_offs_lg = torch.tensor(counts_lg, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    b_cu_lg, b_lpt_lg = _build_cu_and_lpt(b_offs_lg)
    b_offs_sm = torch.tensor(counts_sm, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    b_cu_sm, b_lpt_sm = _build_cu_and_lpt(b_offs_sm)
    b_idx_lg = ((torch.arange(b_m_large, device=device, dtype=torch.int32) * 13) % b_n_recv).to(torch.int32)
    b_idx_sm = ((torch.arange(b_m_small, device=device, dtype=torch.int32) * 13) % 1024).to(torch.int32)
    b_am_lg = torch.empty((b_m_large, b_n_dim), device=device, dtype=dtype).zero_()
    return _QuackBenchTensors(
        offs_lg=b_offs_lg,
        cu_lg=b_cu_lg,
        lpt_lg=b_lpt_lg,
        offs_sm=b_offs_sm,
        cu_sm=b_cu_sm,
        lpt_sm=b_lpt_sm,
        idx_lg=b_idx_lg,
        idx_lg_long=b_idx_lg.long(),
        idx_sm=b_idx_sm,
        idx_sm_long=b_idx_sm.long(),
        a_lg=torch.empty((b_m_large, b_k_dim), device=device, dtype=dtype).zero_(),
        a_sm=torch.empty((b_m_small, b_k_dim), device=device, dtype=dtype).zero_(),
        am_lg=b_am_lg,
        tok=(torch.empty((b_n_recv, b_wire_k), device=device, dtype=dtype).zero_())[:, :b_k_dim],
        w=torch.empty((b_e, b_k_dim, b_n_dim), device=device, dtype=dtype).zero_(),
        w_t=torch.empty((b_e, b_n_dim, b_k_dim), device=device, dtype=dtype).zero_(),
        g_lg=b_am_lg,
        u_lg=torch.empty((b_m_large, b_n_dim), device=device, dtype=dtype).zero_(),
        sw_lg=torch.ones((b_m_large,), device=device, dtype=dtype),
        out_m_lg=torch.empty((b_m_large, b_n_dim), device=device, dtype=dtype),
        out_m_sm=torch.empty((b_m_small, b_n_dim), device=device, dtype=dtype),
        out_m_lg2=torch.empty((b_m_large, b_n_dim), device=device, dtype=dtype),
        out_h_lg=torch.empty((b_m_large, b_k_dim), device=device, dtype=dtype),
        out_k=torch.empty((b_e, b_k_dim, b_n_dim), device=device, dtype=dtype),
        out_dw2=torch.empty((b_e, b_n_dim, b_k_dim), device=device, dtype=dtype),
    )


def _best_verified_quack_time(
    verified: list[tuple[str, Any]],
    run_cfg_fn: Callable[[Any], Any],
    device: torch.device,
) -> tuple[str, Any, float]:
    best_n, best_c, best_t = "", None, float("inf")
    for c_name, c_obj in verified:
        try:
            t_us = _time_cuda_callable_us(lambda c=c_obj: run_cfg_fn(c), device, warmup=2, iters=5)
        except Exception:
            continue
        if t_us < best_t:
            best_n, best_c, best_t = c_name, c_obj, t_us
    return best_n, best_c, best_t


def _quack_probe_pair_check(
    call_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    *,
    num_cases: int,
    atol: float,
    check_empty: bool = False,
) -> bool:
    try:
        for call_id in range(num_cases):
            got, ref = call_fn(call_id)
            if not torch.isfinite(got).all():
                return False
            if (got.float() - ref.float()).abs().max().item() > atol:
                return False
            if check_empty and (torch.count_nonzero(got[0]).item() != 0 or torch.count_nonzero(got[2]).item() != 0):
                return False
        return True
    except Exception:
        return False


def _verify_varlen_m_plain(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    cfg: Any,
    perm: torch.Tensor | None,
) -> bool:
    return _quack_probe_pair_check(
        lambda i: (
            _call_quack_varlen_m(
                setup.gemm_fn,
                tensors.a_seq[i],
                tensors.b_std[i],
                tensors.cu_list[i],
                a_idx=None,
                batch_idx_permute=perm,
                pass_tuned_false=setup.pass_tuned_false,
                config=cfg,
                direct_fns=setup.active_direct,
            ),
            _grouped_mm_varlen_m_eager(tensors.a_seq[i], tensors.b_std[i], tensors.offs_list[i]),
        ),
        num_cases=tensors.num_cases,
        atol=setup.atol,
    ) and _quack_probe_pair_check(
        lambda i: (
            _call_quack_varlen_m(
                setup.gemm_fn,
                tensors.a_seq[i],
                tensors.b_t_base[i].transpose(1, 2),
                tensors.cu_list[i],
                a_idx=None,
                batch_idx_permute=perm,
                pass_tuned_false=setup.pass_tuned_false,
                config=cfg,
                direct_fns=setup.active_direct,
            ),
            _grouped_mm_varlen_m_eager(tensors.a_seq[i], tensors.b_t_base[i].transpose(1, 2), tensors.offs_list[i]),
        ),
        num_cases=tensors.num_cases,
        atol=setup.atol,
    )


def _verify_varlen_m_gather(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    cfg: Any,
    perm: torch.Tensor | None,
) -> bool:
    return _quack_probe_pair_check(
        lambda i: (
            _call_quack_varlen_m(
                setup.gemm_fn,
                tensors.a_tok[i],
                tensors.b_std[i],
                tensors.cu_list[i],
                a_idx=tensors.tok_idx_list[i],
                batch_idx_permute=perm,
                pass_tuned_false=setup.pass_tuned_false,
                config=cfg,
                direct_fns=setup.active_direct,
            ),
            _grouped_mm_varlen_m_eager(
                tensors.a_tok[i].index_select(0, tensors.tok_idx_long_list[i]),
                tensors.b_std[i],
                tensors.offs_list[i],
            ),
        ),
        num_cases=tensors.num_cases,
        atol=setup.atol,
    ) and _quack_probe_pair_check(
        lambda i: (
            _call_quack_varlen_m(
                setup.gemm_fn,
                tensors.a_tok[i],
                tensors.b_t_base[i].transpose(1, 2),
                tensors.cu_list[i],
                a_idx=tensors.tok_idx_list[i],
                batch_idx_permute=perm,
                pass_tuned_false=setup.pass_tuned_false,
                config=cfg,
                direct_fns=setup.active_direct,
            ),
            _grouped_mm_varlen_m_eager(
                tensors.a_tok[i].index_select(0, tensors.tok_idx_long_list[i]),
                tensors.b_t_base[i].transpose(1, 2),
                tensors.offs_list[i],
            ),
        ),
        num_cases=tensors.num_cases,
        atol=setup.atol,
    )


def _arbitrate_gathered_varlen_m(
    label: str,
    b_mat: torch.Tensor,
    setup: _QuackProbeSetup,
    bench: _QuackBenchTensors,
    device: torch.device,
    b_perm_lg: torch.Tensor | None,
    m_gather_verified: list[tuple[str, Any]],
    m_plain_verified: list[tuple[str, Any]],
    bench_tags: list[str],
) -> tuple[str, str, Any]:
    gmm_us = _time_cuda_callable_us(
        lambda: F.grouped_mm(bench.tok.index_select(0, bench.idx_lg_long), b_mat, offs=bench.offs_lg),
        device,
        warmup=2,
        iters=5,
    )
    g_name, g_cfg, g_us = _best_verified_quack_time(
        m_gather_verified,
        lambda c: _call_quack_varlen_m(
            setup.gemm_fn,
            bench.tok,
            b_mat,
            bench.cu_lg,
            a_idx=bench.idx_lg,
            batch_idx_permute=b_perm_lg,
            pass_tuned_false=setup.pass_tuned_false,
            config=c,
            out=bench.out_m_lg,
            direct_fns=setup.active_direct,
        ),
        device,
    )
    p_name, p_cfg, p_us = _best_verified_quack_time(
        m_plain_verified,
        lambda c: _call_quack_varlen_m(
            setup.gemm_fn,
            bench.tok.index_select(0, bench.idx_lg_long),
            b_mat,
            bench.cu_lg,
            a_idx=None,
            batch_idx_permute=b_perm_lg,
            pass_tuned_false=setup.pass_tuned_false,
            config=c,
            out=bench.out_m_lg,
            direct_fns=setup.active_direct,
        ),
        device,
    )
    # Prefer direct gather_A whenever it matches or beats both gathered competitors within noise margin
    # (eliminates 132 MiB transient index_select allocation and HBM round-trip).
    if g_cfg is not None and g_us <= min(p_us, gmm_us) * _QUACK_MAX_REGRESSION_RATIO:
        bench_tags.append(f"{label}=gather:{g_name}({g_us:.0f}us|plain:{p_us:.0f}us|gmm:{gmm_us:.0f}us)")
        return "gather", g_name, g_cfg
    if p_cfg is not None and p_us <= gmm_us * _QUACK_MAX_REGRESSION_RATIO:
        bench_tags.append(f"{label}=plain:{p_name}({p_us:.0f}us|gather:{g_us:.0f}us|gmm:{gmm_us:.0f}us)")
        return "plain", p_name, p_cfg
    bench_tags.append(f"{label}=gmm({gmm_us:.0f}us|gather:{g_us:.0f}us|plain:{p_us:.0f}us)")
    return "grouped_mm", "", None


def _arbitrate_plain_varlen_m(
    label: str,
    b_mat: torch.Tensor,
    setup: _QuackProbeSetup,
    bench: _QuackBenchTensors,
    device: torch.device,
    b_perm_lg: torch.Tensor | None,
    m_plain_verified: list[tuple[str, Any]],
    bench_tags: list[str],
) -> tuple[str, Any]:
    gmm_us = _time_cuda_callable_us(
        lambda: F.grouped_mm(bench.am_lg, b_mat, offs=bench.offs_lg),
        device,
        warmup=2,
        iters=5,
    )
    p_name, p_cfg, p_us = _best_verified_quack_time(
        m_plain_verified,
        lambda c: _call_quack_varlen_m(
            setup.gemm_fn,
            bench.am_lg,
            b_mat,
            bench.cu_lg,
            a_idx=None,
            batch_idx_permute=b_perm_lg,
            pass_tuned_false=setup.pass_tuned_false,
            config=c,
            out=bench.out_h_lg,
            direct_fns=setup.active_direct,
        ),
        device,
    )
    if p_cfg is not None and p_us <= gmm_us * _QUACK_MAX_REGRESSION_RATIO:
        bench_tags.append(f"{label}={p_name}({p_us:.0f}us<gmm:{gmm_us:.0f}us)")
        return p_name, p_cfg
    bench_tags.append(f"{label}=gmm({gmm_us:.0f}us|best:{p_name or 'none'}:{p_us:.0f}us)")
    return "", None


def _probe_varlen_m_configs(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors | None,
    device: torch.device,
    bench_tags: list[str],
) -> _VarlenMProbeResult:
    # 1 & 2. Verify plain and gather_A varlen_m presets once, then arbitrate per-shape on realistic EP8 CUDA shapes.
    supports_bperm_m = False
    if setup.has_bperm:
        supports_bperm_m = any(
            _verify_varlen_m_plain(setup, tensors, cfg, tensors.lpt) for _, cfg in setup.m_candidates
        )
    perm_m = tensors.lpt if supports_bperm_m else None

    m_plain_verified = [
        (name, cfg) for name, cfg in setup.m_candidates if _verify_varlen_m_plain(setup, tensors, cfg, perm_m)
    ]
    m_gather_verified: list[tuple[str, Any]] = []
    if setup.has_a_idx:
        m_gather_verified = [
            (name, cfg) for name, cfg in setup.m_candidates if _verify_varlen_m_gather(setup, tensors, cfg, perm_m)
        ]

    cfg_fc1: Any = None
    cfg_fc2: Any = None
    cfg_dx2: Any = None
    cfg_dx1: Any = None
    fc1_mode = ""
    dx2_mode = ""
    varlen_m_ok = False
    name_m = ""
    cfg_m: Any = None
    cfg_m_small: Any = None
    varlen_m_gather_a_ok = False
    name_m_gather = ""
    cfg_m_gather: Any = None
    cfg_m_gather_small: Any = None

    if bench is None:
        if m_plain_verified:
            varlen_m_ok = True
            name_m, cfg_m = m_plain_verified[0]
            cfg_m_small = cfg_m
            cfg_fc2 = cfg_m
            cfg_dx1 = cfg_m
        if m_gather_verified:
            varlen_m_gather_a_ok = True
            name_m_gather, cfg_m_gather = m_gather_verified[0]
            cfg_m_gather_small = cfg_m_gather
            cfg_fc1 = cfg_m_gather
            cfg_dx2 = cfg_m_gather
    else:
        b_perm_lg = bench.lpt_lg if supports_bperm_m else None
        b_perm_sm = bench.lpt_sm if supports_bperm_m else None

        fc1_mode, name_fc1, cfg_fc1 = _arbitrate_gathered_varlen_m(
            "fc1", bench.w, setup, bench, device, b_perm_lg, m_gather_verified, m_plain_verified, bench_tags
        )
        dx2_mode, name_dx2, cfg_dx2 = _arbitrate_gathered_varlen_m(
            "dx2",
            bench.w_t.transpose(1, 2),
            setup,
            bench,
            device,
            b_perm_lg,
            m_gather_verified,
            m_plain_verified,
            bench_tags,
        )
        name_fc2, cfg_fc2 = _arbitrate_plain_varlen_m(
            "fc2", bench.w_t, setup, bench, device, b_perm_lg, m_plain_verified, bench_tags
        )
        name_dx1, cfg_dx1 = _arbitrate_plain_varlen_m(
            "dx1", bench.w.transpose(1, 2), setup, bench, device, b_perm_lg, m_plain_verified, bench_tags
        )

        if cfg_fc2 is not None:
            varlen_m_ok, name_m, cfg_m = True, name_fc2, cfg_fc2
        elif cfg_dx1 is not None:
            varlen_m_ok, name_m, cfg_m = True, name_dx1, cfg_dx1
        elif fc1_mode == "plain" and cfg_fc1 is not None:
            varlen_m_ok, name_m, cfg_m = True, name_fc1, cfg_fc1
        elif dx2_mode == "plain" and cfg_dx2 is not None:
            varlen_m_ok, name_m, cfg_m = True, name_dx2, cfg_dx2
        cfg_m_small = cfg_m
        if varlen_m_ok:
            ok_sm, _, cfg_sm, _ = _select_best_config(
                m_plain_verified,
                lambda _cfg: True,
                lambda cfg: _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.a_sm,
                    bench.w,
                    bench.cu_sm,
                    a_idx=None,
                    batch_idx_permute=b_perm_sm,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=cfg,
                    out=bench.out_m_sm,
                    direct_fns=setup.active_direct,
                ),
                lambda: F.grouped_mm(bench.a_sm, bench.w, offs=bench.offs_sm),
                device,
            )
            if ok_sm:
                cfg_m_small = cfg_sm

        if fc1_mode == "gather" and cfg_fc1 is not None:
            varlen_m_gather_a_ok, name_m_gather, cfg_m_gather = True, name_fc1, cfg_fc1
        elif dx2_mode == "gather" and cfg_dx2 is not None:
            varlen_m_gather_a_ok, name_m_gather, cfg_m_gather = True, name_dx2, cfg_dx2
        cfg_m_gather_small = cfg_m_gather
        if varlen_m_gather_a_ok:
            ok_gsm, _, cfg_gsm, _ = _select_best_config(
                m_gather_verified,
                lambda _cfg: True,
                lambda cfg: _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.tok,
                    bench.w,
                    bench.cu_sm,
                    a_idx=bench.idx_sm,
                    batch_idx_permute=b_perm_sm,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=cfg,
                    out=bench.out_m_sm,
                    direct_fns=setup.active_direct,
                ),
                lambda: F.grouped_mm(bench.tok.index_select(0, bench.idx_sm_long), bench.w, offs=bench.offs_sm),
                device,
            )
            if ok_gsm:
                cfg_m_gather_small = cfg_gsm

    return _VarlenMProbeResult(
        supports_bperm_m=supports_bperm_m,
        perm_m=perm_m,
        varlen_m_ok=varlen_m_ok,
        name_m=name_m,
        cfg_m=cfg_m,
        cfg_m_small=cfg_m_small,
        varlen_m_gather_a_ok=varlen_m_gather_a_ok,
        name_m_gather=name_m_gather,
        cfg_m_gather=cfg_m_gather,
        cfg_m_gather_small=cfg_m_gather_small,
        cfg_fc1=cfg_fc1,
        cfg_fc2=cfg_fc2,
        cfg_dx2=cfg_dx2,
        cfg_dx1=cfg_dx1,
        fc1_mode=fc1_mode,
        dx2_mode=dx2_mode,
    )


def _test_varlen_k_gather_case(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    device: torch.device,
    dtype: torch.dtype,
    i: int,
    *,
    prefill_zero: bool,
    perm: torch.Tensor | None,
    cfg: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = (
        torch.zeros((tensors.num_experts, tensors.k_dim, tensors.n_dim), device=device, dtype=dtype)
        if prefill_zero
        else torch.full((tensors.num_experts, tensors.k_dim, tensors.n_dim), 99.0, device=device, dtype=dtype)
    )
    _call_quack_varlen_k(
        setup.gemm_fn,
        tensors.a_tok[i].T,
        tensors.b_k[i],
        out,
        tensors.cu_list[i],
        a_idx=tensors.tok_idx_list[i],
        batch_idx_permute=perm,
        pass_tuned_false=setup.pass_tuned_false,
        config=cfg,
        direct_fns=setup.active_direct,
    )
    ref = _grouped_mm_varlen_k_eager(
        tensors.a_tok[i].index_select(0, tensors.tok_idx_long_list[i]).T, tensors.b_k[i], tensors.offs_list[i]
    )
    return out, ref


def _check_varlen_k_dw2_view(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    device: torch.device,
    dtype: torch.dtype,
    perm_k: torch.Tensor | None,
    cfg: Any,
) -> bool:
    def _test_dw2_view(i: int) -> tuple[torch.Tensor, torch.Tensor]:
        dw2 = torch.zeros((tensors.num_experts, tensors.n_dim, tensors.k_dim), device=device, dtype=dtype)
        _call_quack_varlen_k(
            setup.gemm_fn,
            tensors.a_tok[i].T,
            tensors.b_k[i],
            dw2.transpose(1, 2),
            tensors.cu_list[i],
            a_idx=tensors.tok_idx_list[i],
            batch_idx_permute=perm_k,
            pass_tuned_false=setup.pass_tuned_false,
            config=cfg,
            direct_fns=setup.active_direct,
        )
        ref = _grouped_mm_varlen_k_eager(
            tensors.b_k[i].T, tensors.a_tok[i].index_select(0, tensors.tok_idx_long_list[i]), tensors.offs_list[i]
        )
        return dw2, ref

    return _quack_probe_pair_check(_test_dw2_view, num_cases=tensors.num_cases, atol=setup.atol, check_empty=True)


def _check_varlen_k_dw2_tbuf(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    device: torch.device,
    dtype: torch.dtype,
    perm_k: torch.Tensor | None,
    cfg: Any,
) -> bool:
    def _test_dw2_tbuf(i: int) -> tuple[torch.Tensor, torch.Tensor]:
        dw2_t = torch.zeros((tensors.num_experts, tensors.k_dim, tensors.n_dim), device=device, dtype=dtype)
        _call_quack_varlen_k(
            setup.gemm_fn,
            tensors.a_tok[i].T,
            tensors.b_k[i],
            dw2_t,
            tensors.cu_list[i],
            a_idx=tensors.tok_idx_list[i],
            batch_idx_permute=perm_k,
            pass_tuned_false=setup.pass_tuned_false,
            config=cfg,
            direct_fns=setup.active_direct,
        )
        ref = _grouped_mm_varlen_k_eager(
            tensors.b_k[i].T, tensors.a_tok[i].index_select(0, tensors.tok_idx_long_list[i]), tensors.offs_list[i]
        )
        return dw2_t.transpose(1, 2).contiguous(), ref

    return _quack_probe_pair_check(_test_dw2_tbuf, num_cases=tensors.num_cases, atol=setup.atol, check_empty=True)


def _benchmark_varlen_k_gather_cuda(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors,
    device: torch.device,
    dtype: torch.dtype,
    supports_bperm_k: bool,
    perm_k: torch.Tensor | None,
    k_gather_verified: list[tuple[str, Any]],
    bench_tags: list[str],
) -> tuple[bool, bool, str, Any, Any, Any]:
    b_perm_k = bench.lpt_lg if supports_bperm_k else None
    gmm_dw1_us = _time_cuda_callable_us(
        lambda: F.grouped_mm(bench.tok.index_select(0, bench.idx_lg_long).T, bench.g_lg, offs=bench.offs_lg),
        device,
        warmup=2,
        iters=5,
    )
    dw1_name, dw1_cfg, dw1_us = _best_verified_quack_time(
        k_gather_verified,
        lambda c: _call_quack_varlen_k(
            setup.gemm_fn,
            bench.tok.T,
            bench.g_lg,
            bench.out_k,
            bench.cu_lg,
            a_idx=bench.idx_lg,
            batch_idx_permute=b_perm_k,
            pass_tuned_false=setup.pass_tuned_false,
            config=c,
            direct_fns=setup.active_direct,
        ),
        device,
    )
    cfg_dw1: Any = None
    if dw1_cfg is not None and dw1_us <= gmm_dw1_us * _QUACK_MAX_REGRESSION_RATIO:
        cfg_dw1 = dw1_cfg
        bench_tags.append(f"dw1={dw1_name}({dw1_us:.0f}us<gmm:{gmm_dw1_us:.0f}us)")
    else:
        bench_tags.append(f"dw1=gmm({gmm_dw1_us:.0f}us|best:{dw1_name or 'none'}:{dw1_us:.0f}us)")

    dw2_view_candidates = [
        (n, c) for n, c in k_gather_verified if _check_varlen_k_dw2_view(setup, tensors, device, dtype, perm_k, c)
    ]
    gmm_dw2_us = _time_cuda_callable_us(
        lambda: F.grouped_mm(bench.g_lg.T, bench.tok.index_select(0, bench.idx_lg_long), offs=bench.offs_lg),
        device,
        warmup=2,
        iters=5,
    )
    cfg_dw2: Any = None
    varlen_k_dw2_view_ok = False
    if dw2_view_candidates:
        dw2_name, dw2_cfg, dw2_us = _best_verified_quack_time(
            dw2_view_candidates,
            lambda c: _call_quack_varlen_k(
                setup.gemm_fn,
                bench.tok.T,
                bench.g_lg,
                bench.out_dw2.transpose(1, 2),
                bench.cu_lg,
                a_idx=bench.idx_lg,
                batch_idx_permute=b_perm_k,
                pass_tuned_false=setup.pass_tuned_false,
                config=c,
                direct_fns=setup.active_direct,
            ),
            device,
        )
        if dw2_cfg is not None and dw2_us <= gmm_dw2_us * _QUACK_MAX_REGRESSION_RATIO:
            cfg_dw2 = dw2_cfg
            varlen_k_dw2_view_ok = True
            bench_tags.append(f"dw2={dw2_name}({dw2_us:.0f}us<gmm:{gmm_dw2_us:.0f}us)")
        else:
            bench_tags.append(f"dw2=gmm({gmm_dw2_us:.0f}us|best:{dw2_name or 'none'}:{dw2_us:.0f}us)")
    else:
        dw2_name, dw2_cfg, dw2_us = _best_verified_quack_time(
            k_gather_verified,
            lambda c: _call_quack_varlen_k(
                setup.gemm_fn,
                bench.tok.T,
                bench.g_lg,
                bench.out_k,
                bench.cu_lg,
                a_idx=bench.idx_lg,
                batch_idx_permute=b_perm_k,
                pass_tuned_false=setup.pass_tuned_false,
                config=c,
                direct_fns=setup.active_direct,
            ),
            device,
        )
        if dw2_cfg is not None and dw2_us <= gmm_dw2_us * _QUACK_MAX_REGRESSION_RATIO:
            cfg_dw2 = dw2_cfg
            bench_tags.append(f"dw2=tbuf:{dw2_name}({dw2_us:.0f}us<gmm:{gmm_dw2_us:.0f}us)")
        else:
            bench_tags.append(f"dw2=gmm({gmm_dw2_us:.0f}us|best:{dw2_name or 'none'}:{dw2_us:.0f}us)")

    varlen_k_gather_a_ok = False
    name_k_gather = ""
    cfg_k_gather: Any = None
    if cfg_dw1 is not None:
        varlen_k_gather_a_ok, name_k_gather, cfg_k_gather = True, dw1_name, cfg_dw1
    elif cfg_dw2 is not None:
        varlen_k_gather_a_ok, name_k_gather, cfg_k_gather = True, dw2_name, cfg_dw2
    return varlen_k_gather_a_ok, varlen_k_dw2_view_ok, name_k_gather, cfg_k_gather, cfg_dw1, cfg_dw2


def _probe_varlen_k_gather_configs(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors | None,
    device: torch.device,
    dtype: torch.dtype,
    bench_tags: list[str],
) -> _VarlenKGatherProbeResult:
    # 3. Probe varlen_k + A_idx with 2-WG presets individually for dW1 and dW2 (with empty-expert zeroing & view).
    supports_bperm_k = False
    varlen_k_gather_a_ok = False
    zeros_empty_varlen_k = False
    varlen_k_dw2_view_ok = False
    varlen_k_dw2_tbuf_ok = False
    name_k_gather = ""
    cfg_k_gather: Any = None
    cfg_dw1: Any = None
    cfg_dw2: Any = None

    if setup.has_a_idx:
        if setup.has_bperm and any(
            _quack_probe_pair_check(
                lambda i, c=cfg: _test_varlen_k_gather_case(
                    setup, tensors, device, dtype, i, prefill_zero=True, perm=tensors.lpt, cfg=c
                ),
                num_cases=tensors.num_cases,
                atol=setup.atol,
                check_empty=True,
            )
            for _, cfg in setup.k_candidates
        ):
            supports_bperm_k = True
        perm_k = tensors.lpt if supports_bperm_k else None

        k_gather_verified = [
            (name, cfg)
            for name, cfg in setup.k_candidates
            if _quack_probe_pair_check(
                lambda i, c=cfg: _test_varlen_k_gather_case(
                    setup, tensors, device, dtype, i, prefill_zero=True, perm=perm_k, cfg=c
                ),
                num_cases=tensors.num_cases,
                atol=setup.atol,
                check_empty=True,
            )
        ]

        if bench is None:
            if k_gather_verified:
                varlen_k_gather_a_ok = True
                name_k_gather, cfg_k_gather = k_gather_verified[0]
                cfg_dw1 = cfg_k_gather
                cfg_dw2 = cfg_k_gather
        elif k_gather_verified:
            (
                varlen_k_gather_a_ok,
                varlen_k_dw2_view_ok,
                name_k_gather,
                cfg_k_gather,
                cfg_dw1,
                cfg_dw2,
            ) = _benchmark_varlen_k_gather_cuda(
                setup, tensors, bench, device, dtype, supports_bperm_k, perm_k, k_gather_verified, bench_tags
            )

        if varlen_k_gather_a_ok:
            check_cfgs = [c for c in (cfg_dw1, cfg_dw2) if c is not None] or [cfg_k_gather]
            zeros_empty_varlen_k = all(
                _quack_probe_pair_check(
                    lambda i, c=cfg_check: _test_varlen_k_gather_case(
                        setup, tensors, device, dtype, i, prefill_zero=False, perm=perm_k, cfg=c
                    ),
                    num_cases=tensors.num_cases,
                    atol=setup.atol,
                    check_empty=True,
                )
                for cfg_check in check_cfgs
            )
            dw2_probe_cfg = cfg_dw2 if cfg_dw2 is not None else cfg_k_gather
            if not varlen_k_dw2_view_ok:
                varlen_k_dw2_view_ok = _check_varlen_k_dw2_view(setup, tensors, device, dtype, perm_k, dw2_probe_cfg)
            if not varlen_k_dw2_view_ok:
                varlen_k_dw2_tbuf_ok = _check_varlen_k_dw2_tbuf(setup, tensors, device, dtype, perm_k, dw2_probe_cfg)

    return _VarlenKGatherProbeResult(
        supports_bperm_k=supports_bperm_k,
        varlen_k_gather_a_ok=varlen_k_gather_a_ok,
        zeros_empty_varlen_k=zeros_empty_varlen_k,
        varlen_k_dw2_view_ok=varlen_k_dw2_view_ok,
        varlen_k_dw2_tbuf_ok=varlen_k_dw2_tbuf_ok,
        name_k_gather=name_k_gather,
        cfg_k_gather=cfg_k_gather,
        cfg_dw1=cfg_dw1,
        cfg_dw2=cfg_dw2,
    )


def _test_varlen_k_plain_case(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    device: torch.device,
    dtype: torch.dtype,
    i: int,
    *,
    prefill_zero: bool,
    perm: torch.Tensor | None,
    cfg: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = (
        torch.zeros((tensors.num_experts, tensors.k_dim, tensors.n_dim), device=device, dtype=dtype)
        if prefill_zero
        else torch.full((tensors.num_experts, tensors.k_dim, tensors.n_dim), 99.0, device=device, dtype=dtype)
    )
    _call_quack_varlen_k(
        setup.gemm_fn,
        tensors.a_seq[i].T,
        tensors.b_k[i],
        out,
        tensors.cu_list[i],
        a_idx=None,
        batch_idx_permute=perm,
        pass_tuned_false=setup.pass_tuned_false,
        config=cfg,
        direct_fns=setup.active_direct,
    )
    ref = _grouped_mm_varlen_k_eager(tensors.a_seq[i].T, tensors.b_k[i], tensors.offs_list[i])
    return out, ref


def _probe_varlen_k_plain_configs(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors | None,
    device: torch.device,
    dtype: torch.dtype,
    supports_bperm_k: bool,
) -> tuple[bool, bool, bool, str, Any]:
    # 4. Probe plain varlen_k (used by grouped_mm.py backward dW and fallback).
    zeros_empty_varlen_k_plain = False
    perm_k_plain = tensors.lpt if supports_bperm_k else None

    varlen_k_plain_ok, name_k_plain, cfg_k_plain, _ = _select_best_config(
        setup.k_candidates,
        lambda cfg: _quack_probe_pair_check(
            lambda i: _test_varlen_k_plain_case(
                setup, tensors, device, dtype, i, prefill_zero=True, perm=perm_k_plain, cfg=cfg
            ),
            num_cases=tensors.num_cases,
            atol=setup.atol,
            check_empty=True,
        ),
        (
            lambda cfg: _call_quack_varlen_k(
                setup.gemm_fn,
                bench.a_lg.T,
                bench.g_lg,
                bench.out_k,
                bench.cu_lg,
                a_idx=None,
                batch_idx_permute=bench.lpt_lg if supports_bperm_k else None,
                pass_tuned_false=setup.pass_tuned_false,
                config=cfg,
                direct_fns=setup.active_direct,
            )
        )
        if bench is not None
        else None,
        (lambda: F.grouped_mm(bench.a_lg.T, bench.g_lg, offs=bench.offs_lg)) if bench is not None else None,
        device,
    )
    if not varlen_k_plain_ok and perm_k_plain is not None:
        varlen_k_plain_ok, name_k_plain, cfg_k_plain, _ = _select_best_config(
            setup.k_candidates,
            lambda cfg: _quack_probe_pair_check(
                lambda i: _test_varlen_k_plain_case(
                    setup, tensors, device, dtype, i, prefill_zero=True, perm=None, cfg=cfg
                ),
                num_cases=tensors.num_cases,
                atol=setup.atol,
                check_empty=True,
            ),
            (
                lambda cfg: _call_quack_varlen_k(
                    setup.gemm_fn,
                    bench.a_lg.T,
                    bench.g_lg,
                    bench.out_k,
                    bench.cu_lg,
                    a_idx=None,
                    batch_idx_permute=None,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=cfg,
                    direct_fns=setup.active_direct,
                )
            )
            if bench is not None
            else None,
            (lambda: F.grouped_mm(bench.a_lg.T, bench.g_lg, offs=bench.offs_lg)) if bench is not None else None,
            device,
        )
        if varlen_k_plain_ok:
            supports_bperm_k = False
            perm_k_plain = None

    if varlen_k_plain_ok:
        zeros_empty_varlen_k_plain = _quack_probe_pair_check(
            lambda i: _test_varlen_k_plain_case(
                setup, tensors, device, dtype, i, prefill_zero=False, perm=perm_k_plain, cfg=cfg_k_plain
            ),
            num_cases=tensors.num_cases,
            atol=setup.atol,
            check_empty=True,
        )

    return supports_bperm_k, varlen_k_plain_ok, zeros_empty_varlen_k_plain, name_k_plain, cfg_k_plain


def _probe_fused_relu2_act_epilogue(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors | None,
    device: torch.device,
    dtype: torch.dtype,
    vm_res: _VarlenMProbeResult,
) -> tuple[Callable[..., Any] | None, str, bool, bool]:
    if setup.act_fn is None:
        return None, "", False, False
    probed_act_fn, probed_act_mode, probed_act_tuned, probed_act_bperm = _probe_quack_gemm_act(
        setup.act_fn,
        a_tok=tensors.a_tok,
        b_std=tensors.b_std,
        offs_list=tensors.offs_list,
        cu_list=tensors.cu_list,
        tok_idx_list=tensors.tok_idx_list,
        tok_idx_long_list=tensors.tok_idx_long_list,
        lpt_perm=vm_res.perm_m,
        config=vm_res.cfg_m_gather,
        atol=setup.atol,
        device=device,
        dtype=dtype,
    )
    if probed_act_fn is not None and bench is not None:
        act_cfg = None if isinstance(vm_res.cfg_m_gather, _QuackTileConfig) else vm_res.cfg_m_gather
        comp_fn: Callable[[], Any]
        if vm_res.fc1_mode == "gather" and vm_res.cfg_fc1 is not None:
            comp_fn = lambda: fused_relu2_fwd(  # noqa: E731
                _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.tok,
                    bench.w,
                    bench.cu_lg,
                    a_idx=bench.idx_lg,
                    batch_idx_permute=bench.lpt_lg if vm_res.supports_bperm_m else None,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=vm_res.cfg_fc1,
                    out=bench.out_m_lg,
                    direct_fns=setup.active_direct,
                )
            )
        elif vm_res.fc1_mode == "plain" and vm_res.cfg_fc1 is not None:
            comp_fn = lambda: fused_relu2_fwd(  # noqa: E731
                _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.tok.index_select(0, bench.idx_lg_long),
                    bench.w,
                    bench.cu_lg,
                    a_idx=None,
                    batch_idx_permute=bench.lpt_lg if vm_res.supports_bperm_m else None,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=vm_res.cfg_fc1,
                    out=bench.out_m_lg,
                    direct_fns=setup.active_direct,
                )
            )
        else:
            comp_fn = lambda: fused_relu2_fwd(  # noqa: E731
                F.grouped_mm(bench.tok.index_select(0, bench.idx_lg_long), bench.w, offs=bench.offs_lg)
            )
        if not _arbitrate_fused_epilogue(
            lambda: _invoke_quack_gemm_act(
                probed_act_fn,
                probed_act_mode,
                bench.tok,
                bench.w,
                bench.cu_lg,
                bench.idx_lg,
                bench.lpt_lg if (vm_res.supports_bperm_m and probed_act_bperm) else None,
                act_cfg if (not setup.use_direct and setup.pass_config) else None,
                pass_tuned_false=probed_act_tuned,
                preact_out=bench.out_m_lg,
                postact_out=bench.out_m_lg2,
            ),
            comp_fn,
            device,
            label="fc1+relu2",
        ):
            return None, "", False, False
    return probed_act_fn, probed_act_mode, probed_act_tuned, probed_act_bperm


def _probe_fused_relu2_dact_epilogue(
    setup: _QuackProbeSetup,
    tensors: _QuackProbeTensors,
    bench: _QuackBenchTensors | None,
    device: torch.device,
    dtype: torch.dtype,
    vm_res: _VarlenMProbeResult,
) -> tuple[Callable[..., Any] | None, str, bool, bool, bool, bool, bool]:
    if setup.dact_fn is None:
        return None, "", False, False, True, False, False
    probe_w_list = [
        torch.rand((tensors.tok_idx_list[i].shape[0],), device=device, dtype=dtype, generator=tensors.gen) * 0.7 + 0.2
        for i in range(tensors.num_cases)
    ]
    u_probe = [
        torch.randn(
            (tensors.tok_idx_list[i].shape[0], tensors.n_dim), device=device, dtype=dtype, generator=tensors.gen
        )
        * 1.2
        + 0.5
        for i in range(tensors.num_cases)
    ]
    (
        probed_dact_fn,
        probed_dact_mode,
        probed_dact_tuned,
        probed_dact_bperm,
        probed_dact_pa_scaled,
        probed_dact_scale_fp32,
        probed_dact_out_bufs,
    ) = _probe_quack_gemm_dact(
        setup.dact_fn,
        a_tok=[t * 3.0 for t in tensors.a_tok],
        b_t_base=[t * 3.0 for t in tensors.b_t_base],
        u_bufs=u_probe,
        weights_list=probe_w_list,
        offs_list=tensors.offs_list,
        cu_list=tensors.cu_list,
        tok_idx_list=tensors.tok_idx_list,
        tok_idx_long_list=tensors.tok_idx_long_list,
        lpt_perm=vm_res.perm_m,
        config=vm_res.cfg_m_gather,
        atol=setup.atol,
    )
    if probed_dact_fn is not None and bench is not None:
        dact_cfg = None if isinstance(vm_res.cfg_m_gather, _QuackTileConfig) else vm_res.cfg_m_gather
        if vm_res.dx2_mode == "gather" and vm_res.cfg_dx2 is not None:
            dcomp_fn = lambda: _sonic_relu2_bwd_fused(  # noqa: E731
                bench.u_lg,
                _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.tok,
                    bench.w_t.transpose(1, 2),
                    bench.cu_lg,
                    a_idx=bench.idx_lg,
                    batch_idx_permute=bench.lpt_lg if vm_res.supports_bperm_m else None,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=vm_res.cfg_dx2,
                    out=bench.out_m_lg,
                    direct_fns=setup.active_direct,
                ),
                bench.sw_lg,
                need_du=True,
                need_aw=True,
                need_ds=True,
                use_arena=False,
            )
        elif vm_res.dx2_mode == "plain" and vm_res.cfg_dx2 is not None:
            dcomp_fn = lambda: _sonic_relu2_bwd_fused(  # noqa: E731
                bench.u_lg,
                _call_quack_varlen_m(
                    setup.gemm_fn,
                    bench.tok.index_select(0, bench.idx_lg_long),
                    bench.w_t.transpose(1, 2),
                    bench.cu_lg,
                    a_idx=None,
                    batch_idx_permute=bench.lpt_lg if vm_res.supports_bperm_m else None,
                    pass_tuned_false=setup.pass_tuned_false,
                    config=vm_res.cfg_dx2,
                    out=bench.out_m_lg,
                    direct_fns=setup.active_direct,
                ),
                bench.sw_lg,
                need_du=True,
                need_aw=True,
                need_ds=True,
                use_arena=False,
            )
        else:
            dcomp_fn = lambda: _sonic_relu2_bwd_fused(  # noqa: E731
                bench.u_lg,
                F.grouped_mm(
                    bench.tok.index_select(0, bench.idx_lg_long), bench.w_t.transpose(1, 2), offs=bench.offs_lg
                ),
                bench.sw_lg,
                need_du=True,
                need_aw=True,
                need_ds=True,
                use_arena=False,
            )
        if not _arbitrate_fused_epilogue(
            lambda: _invoke_quack_gemm_dact(
                probed_dact_fn,
                probed_dact_mode,
                bench.tok,
                bench.w_t.transpose(1, 2),
                bench.u_lg,
                bench.sw_lg,
                bench.cu_lg,
                bench.idx_lg,
                bench.lpt_lg if (vm_res.supports_bperm_m and probed_dact_bperm) else None,
                dact_cfg if (not setup.use_direct and setup.pass_config) else None,
                pass_tuned_false=probed_dact_tuned,
                need_ds=True,
                scale_fp32=probed_dact_scale_fp32,
                postact_scaled=probed_dact_pa_scaled,
                dx_out=bench.out_m_lg if probed_dact_out_bufs else None,
                postact_out=bench.out_m_lg2 if probed_dact_out_bufs else None,
                need_aw=True,
            ),
            dcomp_fn,
            device,
            label="bwd_dact",
        ):
            return None, "", False, False, True, False, False
    return (
        probed_dact_fn,
        probed_dact_mode,
        probed_dact_tuned,
        probed_dact_bperm,
        probed_dact_pa_scaled,
        probed_dact_scale_fp32,
        probed_dact_out_bufs,
    )


def probe_quack_gemm(
    gemm_fn: Callable[..., Any] | None = None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
    config_cls: type | None = None,
    act_fn: Callable[..., Any] | None = None,
    dact_fn: Callable[..., Any] | None = None,
    _allow_direct_auto: bool = True,
) -> QuackCaps:
    """Three-call distinct-buffer + dynamic-shape + empty-expert + wire-stride capability probe and SM90 2-warpgroup
    config selector.

    Prefers direct ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` symbolic plan replay with explicit SM90 2-warpgroup
    presets (``128x192_pp`` + cooperative/ping-pong tiles) so neither ``varlen_m`` nor ``varlen_k`` falls back to
    untuned 1-warpgroup kernels; falls back seamlessly to ``quack.gemm_interface.gemm`` when direct plan replay is
    unavailable. Benchmarks fused ``gemm_act('relu_sq')`` against direct 2-WG ``gemm + fused_relu2_fwd`` on CUDA and
    always selects the strictly faster verified path.
    """
    setup = _resolve_quack_probe_candidates(
        gemm_fn,
        dtype=dtype,
        direct_fns=direct_fns,
        config_cls=config_cls,
        act_fn=act_fn,
        dact_fn=dact_fn,
        allow_direct_auto=_allow_direct_auto,
    )
    if setup is None:
        return _DISABLED_QUACK_CAPS

    with torch.inference_mode(False), torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        tensors = _build_quack_probe_tensors(device, dtype)
        bench_cuda = device.type == "cuda" and torch.cuda.is_available() and hasattr(F, "grouped_mm")
        bench = _build_quack_bench_tensors(device, dtype) if bench_cuda else None
        bench_tags: list[str] = []

        vm_res = _probe_varlen_m_configs(setup, tensors, bench, device, bench_tags)
        vk_gather = _probe_varlen_k_gather_configs(setup, tensors, bench, device, dtype, bench_tags)
        (
            supports_bperm_k,
            varlen_k_plain_ok,
            zeros_empty_varlen_k_plain,
            name_k_plain,
            cfg_k_plain,
        ) = _probe_varlen_k_plain_configs(setup, tensors, bench, device, dtype, vk_gather.supports_bperm_k)

        # If direct plan replay failed every single mode while gemm_interface is available, fall back cleanly once.
        if (
            setup.use_direct
            and setup.gemm_fn is not None
            and not (
                vm_res.varlen_m_ok
                or vm_res.varlen_m_gather_a_ok
                or vk_gather.varlen_k_gather_a_ok
                or varlen_k_plain_ok
            )
        ):
            return probe_quack_gemm(
                setup.gemm_fn,
                device=device,
                dtype=dtype,
                direct_fns=None,
                config_cls=setup.config_cls,
                act_fn=setup.act_fn,
                dact_fn=setup.dact_fn,
                _allow_direct_auto=False,
            )

        # 5. Probe & empirically arbitrate optional fused WGMMA ReLU^2 forward (gemm_act) & backward (gemm_dact)
        # against direct 2-WG gemm + Triton fused_relu2 so we ALWAYS run whichever is strictly faster on live H200.
        probed_act_fn, probed_act_mode, probed_act_tuned, probed_act_bperm = _probe_fused_relu2_act_epilogue(
            setup, tensors, bench, device, dtype, vm_res
        )
        (
            probed_dact_fn,
            probed_dact_mode,
            probed_dact_tuned,
            probed_dact_bperm,
            probed_dact_pa_scaled,
            probed_dact_scale_fp32,
            probed_dact_out_bufs,
        ) = _probe_fused_relu2_dact_epilogue(setup, tensors, bench, device, dtype, vm_res)

        if not (
            vm_res.varlen_m_ok
            or vm_res.varlen_m_gather_a_ok
            or vk_gather.varlen_k_gather_a_ok
            or varlen_k_plain_ok
            or probed_act_fn is not None
            or probed_dact_fn is not None
        ):
            return _DISABLED_QUACK_CAPS
        return QuackCaps(
            gemm_fn=setup.resolved_gemm_fn,
            direct_fns=setup.active_direct,
            pass_tuned_false=setup.pass_tuned_false,
            pass_config=setup.pass_config,
            cfg_varlen_m=vm_res.cfg_m,
            cfg_varlen_m_small=vm_res.cfg_m_small,
            cfg_varlen_m_gather=vm_res.cfg_m_gather,
            cfg_varlen_m_gather_small=vm_res.cfg_m_gather_small,
            cfg_varlen_k=cfg_k_plain,
            cfg_varlen_k_gather=vk_gather.cfg_k_gather,
            cfg_names=(vm_res.name_m, vm_res.name_m_gather, name_k_plain, vk_gather.name_k_gather),
            varlen_m_ok=vm_res.varlen_m_ok,
            varlen_m_gather_a_ok=vm_res.varlen_m_gather_a_ok,
            varlen_k_gather_a_ok=vk_gather.varlen_k_gather_a_ok,
            varlen_k_dw2_view_ok=vk_gather.varlen_k_dw2_view_ok,
            varlen_k_dw2_tbuf_ok=vk_gather.varlen_k_dw2_tbuf_ok,
            varlen_k_plain_ok=varlen_k_plain_ok,
            supports_batch_permute_m=vm_res.supports_bperm_m,
            supports_batch_permute_k=supports_bperm_k,
            zeros_empty_varlen_k=vk_gather.zeros_empty_varlen_k,
            zeros_empty_varlen_k_plain=zeros_empty_varlen_k_plain,
            gemm_act_fn=probed_act_fn,
            gemm_act_mode=probed_act_mode,
            gemm_act_pass_tuned=probed_act_tuned,
            gemm_act_supports_bperm=probed_act_bperm,
            gemm_dact_fn=probed_dact_fn,
            gemm_dact_mode=probed_dact_mode,
            gemm_dact_pass_tuned=probed_dact_tuned,
            gemm_dact_supports_bperm=probed_dact_bperm,
            gemm_dact_postact_scaled=probed_dact_pa_scaled,
            gemm_dact_scale_fp32=probed_dact_scale_fp32,
            gemm_dact_pass_out_bufs=probed_dact_out_bufs,
            cfg_fc1=vm_res.cfg_fc1,
            cfg_fc2=vm_res.cfg_fc2,
            cfg_dx2=vm_res.cfg_dx2,
            cfg_dx1=vm_res.cfg_dx1,
            cfg_dw1=vk_gather.cfg_dw1,
            cfg_dw2=vk_gather.cfg_dw2,
            fc1_mode=vm_res.fc1_mode,
            dx2_mode=vm_res.dx2_mode,
            bench_summary=" | ".join(bench_tags),
        )


def get_quack_caps(device: torch.device, dtype: torch.dtype) -> QuackCaps:
    """Resolve and cache Hopper SM90 2-warpgroup QuACK grouped-GEMM capabilities for ``(device, dtype)``.

    Explicitly gated to SM90 (``major == 9``): earlier architectures lack WGMMA, and SM100+ keeps native CUTLASS
    ``F.grouped_mm`` to avoid Blackwell varlen-K ragged-TMA speculative-read faults.
    """
    if not quack_grouped_mm_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return _DISABLED_QUACK_CAPS
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    cached = _quack_caps_cache.get(key)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major != 9:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        d_loader = _quack_direct_loader if _quack_direct_loader is not None else _default_load_quack_direct
        direct_fns = d_loader()
        loader = _quack_gemm_loader if _quack_gemm_loader is not None else _default_load_quack_gemm
        gemm_fn = loader()
        if direct_fns is None and gemm_fn is None:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        caps = probe_quack_gemm(gemm_fn, direct_fns=direct_fns, device=torch.device("cuda", dev_idx), dtype=dtype)
    except Exception as exc:
        if is_global_main_process():
            logger.warning(f"QuACK SM90 grouped GEMM probe fell back to grouped_mm ({type(exc).__name__}: {exc})")
        caps = _DISABLED_QUACK_CAPS
    _quack_caps_cache[key] = caps
    if is_global_main_process():
        summary_suffix = f" | {caps.bench_summary}" if caps.bench_summary else ""
        logger.info(
            "Nemotron QuACK SM90 2-WG grouped GEMM (%s, direct=%s): varlen_m=%s gather_m=%s varlen_k=%s gather_k=%s "
            "dw2_view=%s lpt_m=%s lpt_k=%s gemm_act=%s gemm_dact=%s cfgs=%s%s",
            dtype,
            caps.direct_fns is not None,
            caps.varlen_m_ok,
            caps.varlen_m_gather_a_ok,
            caps.varlen_k_plain_ok,
            caps.varlen_k_gather_a_ok,
            caps.varlen_k_dw2_view_ok,
            caps.supports_batch_permute_m,
            caps.supports_batch_permute_k,
            bool(caps.gemm_act_fn),
            bool(caps.gemm_dact_fn),
            caps.cfg_names,
            summary_suffix,
        )
    return caps


_cu_lpt_struct_cache: dict[int, Callable[..., None]] = {}


def _cu_lpt_pack_into(total_i32: int) -> Callable[..., None]:
    packer = _cu_lpt_struct_cache.get(total_i32)
    if packer is None:
        packer = struct.Struct(f"={total_i32}i").pack_into
        _cu_lpt_struct_cache[total_i32] = packer
    return packer


class _CuLptStagingSlot:
    """One reusable pinned int32 staging buffer for ``(cu_seqlens, lpt_perm)``."""

    __slots__ = ("_pinned_mv", "event", "pinned_buf", "used")

    def __init__(self, device: torch.device) -> None:
        del device
        self.pinned_buf = torch.empty(_CU_LPT_MAX_I32, dtype=torch.int32, pin_memory=True)
        self._pinned_mv = memoryview((ctypes.c_byte * (_CU_LPT_MAX_I32 * 4)).from_address(self.pinned_buf.data_ptr()))
        self.event = torch.cuda.Event()
        self.used = False


class _CuLptStagingPool:
    """Per-device ring of tiny pinned+device int32 staging slots (reuse-before-grow)."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._slots: list[_CuLptStagingSlot] = []
        self._cursor = 0

    def acquire(self) -> _CuLptStagingSlot:
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if not slot.used or slot.event.query():
                self._cursor = (idx + 1) % n_slots
                return slot
        if n_slots < _CU_LPT_POOL_SLOTS:
            slot = _CuLptStagingSlot(self._device)
            self._slots.append(slot)
            self._cursor = 0
            return slot
        idx = self._cursor
        slot = self._slots[idx]
        self._cursor = (idx + 1) % n_slots
        if slot.used and not slot.event.query():
            slot.event.synchronize()
        return slot


_cu_lpt_staging_pools: dict[torch.device, _CuLptStagingPool] = {}


def _build_cu_and_lpt(offs_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build ``int32`` ``cu_seqlens`` ``[E + 1]`` and on-device LPT ``batch_idx_permute`` ``[E]`` with zero host syncs
    and zero H2D ``cudaMemcpyAsync`` calls."""
    cu_offs = F.pad(offs_i32, (1, 0))
    if cu_offs.dtype != torch.int32:
        cu_offs = cu_offs.to(torch.int32)
    if offs_i32.shape[0] <= 1:
        return cu_offs, None
    counts = cu_offs[1:] - cu_offs[:-1]
    lpt_perm = torch.argsort(counts, descending=True, stable=True).to(torch.int32)
    return cu_offs, lpt_perm


def _cu_lpt_packed_layout(num_experts: int) -> tuple[int, int, int]:
    """Return ``(cu_len, lpt_off, total_i32)`` with ``lpt_off`` rounded up to a 64-byte (16 int32) boundary so both
    ``dev_packed[:cu_len]`` and ``dev_packed[lpt_off:total_i32]`` satisfy TVM FFI's 16-byte tensor data alignment."""
    cu_len = num_experts + 1
    lpt_off = ((cu_len + _CU_LPT_ALIGN_I32 - 1) // _CU_LPT_ALIGN_I32) * _CU_LPT_ALIGN_I32
    total_i32 = lpt_off + num_experts
    return cu_len, lpt_off, total_i32


def _pack_cu_and_lpt_i32(counts: tuple[int, ...]) -> tuple[list[int], int, int, int]:
    """Pack ``cu_seqlens`` (``[E + 1]``) and stable LPT ``batch_idx_permute`` (``[E]``) into a 64-byte-aligned
    ``int32`` payload list along with ``(cu_len, lpt_off, total_i32)``."""
    num_experts = len(counts)
    cu_len, lpt_off, total_i32 = _cu_lpt_packed_layout(num_experts)
    packed = [0] * total_i32
    running = 0
    for i, c in enumerate(counts):
        running += int(c)
        packed[i + 1] = running
    lpt_vals = sorted(range(num_experts), key=counts.__getitem__, reverse=True)
    packed[lpt_off:total_i32] = lpt_vals
    return packed, cu_len, lpt_off, total_i32


def _build_cu_and_lpt_fast(
    offs_i32: torch.Tensor, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """When host-side per-expert ``counts`` are already known (EP > 1 DeepEP dispatch), compute ``cu_seqlens`` and
    stable LPT ``batch_idx_permute`` on host and upload via one tiny reusable pinned async DMA (replacing 4 GPU ops
    and 5 tensor allocations per layer); otherwise fall back to pure-GPU :func:`_build_cu_and_lpt`.

    Both returned slices start on 64-byte (16 int32) boundaries so TVM FFI's 16-byte alignment check always passes
    regardless of whether ``num_experts + 1`` is a multiple of 4."""
    if counts is None or len(counts) == 0:
        return _build_cu_and_lpt(offs_i32)
    num_experts = len(counts)
    cu_len, lpt_off, total_i32 = _cu_lpt_packed_layout(num_experts)
    device = offs_i32.device
    if (
        device.type != "cuda"
        or total_i32 > _CU_LPT_MAX_I32
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return _build_cu_and_lpt(offs_i32)

    packed, cu_len, lpt_off, total_i32 = _pack_cu_and_lpt_i32(counts)

    pool = _cu_lpt_staging_pools.get(device)
    if pool is None:
        pool = _CuLptStagingPool(device)
        _cu_lpt_staging_pools[device] = pool
    slot = pool.acquire()
    _cu_lpt_pack_into(total_i32)(slot._pinned_mv, 0, *packed)
    # Copy into an independent tiny device buffer so subsequent layers in the same forward never overwrite saved
    # cu_offs/lpt_perm tensors before backward consumes them.
    dev_packed = torch.empty((total_i32,), device=device, dtype=torch.int32)
    dev_packed.copy_(slot.pinned_buf[:total_i32], non_blocking=True)
    slot.event.record(torch.cuda.current_stream(device))
    slot.used = True
    cu_offs = dev_packed[:cu_len]
    lpt_perm = dev_packed[lpt_off:total_i32] if num_experts > 1 else None
    return cu_offs, lpt_perm


def _tma_row_aligned(t: torch.Tensor) -> bool:
    return t.ndim == 2 and t.stride(1) == 1 and (t.stride(0) % QUACK_ALIGN_ELEMENTS == 0)


def _tma_b_aligned(b: torch.Tensor) -> bool:
    if b.ndim != 3:
        return False
    s0, s1, s2 = b.stride()
    if s0 % QUACK_ALIGN_ELEMENTS != 0:
        return False
    if s2 == 1 and s1 % QUACK_ALIGN_ELEMENTS == 0:
        return True
    return s1 == 1 and s2 % QUACK_ALIGN_ELEMENTS == 0


def _quack_dims_eligible(dim1: int, dim2: int) -> bool:
    return (
        dim1 >= QUACK_MIN_GEMM_DIM
        and dim2 >= QUACK_MIN_GEMM_DIM
        and dim1 % QUACK_ALIGN_ELEMENTS == 0
        and dim2 % QUACK_ALIGN_ELEMENTS == 0
    )


def quack_try_varlen_m(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    cu_offs: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    caps: QuackCaps | None = None,
    out: torch.Tensor | None = None,
    cfg_override: Any = None,
) -> torch.Tensor | None:
    """Execute ``A[A_idx] @ B`` (or ``A @ B``) via verified SM90 2-WG QuACK WGMMA when eligible, else ``None``."""
    if not (mat_a.is_cuda and mat_b.is_cuda and mat_a.dtype == mat_b.dtype and mat_a.dtype in SONIC_MOE_DTYPES):
        return None
    if mat_a.ndim != 2 or mat_b.ndim != 3 or offs_i32.ndim != 1:
        return None
    total_m = a_idx_i32.shape[0] if a_idx_i32 is not None else mat_a.shape[0]
    k_dim = mat_a.shape[1]
    n_dim = mat_b.shape[2]
    if total_m == 0:
        return mat_a.new_empty((0, n_dim))
    if not _quack_dims_eligible(k_dim, n_dim) or not _tma_b_aligned(mat_b):
        return None
    resolved = get_quack_caps(mat_a.device, mat_a.dtype) if caps is None else caps
    if resolved.gemm_fn is None:
        return None
    small_m = total_m <= _QUACK_SMALL_M_AVG_THRESHOLD * max(int(offs_i32.shape[0]), 1)
    if a_idx_i32 is not None:
        if not resolved.varlen_m_gather_a_ok and cfg_override is None:
            return None
        cfg = (
            cfg_override
            if cfg_override is not None
            else (resolved.cfg_varlen_m_gather_small if small_m else resolved.cfg_varlen_m_gather)
        )
    else:
        if not resolved.varlen_m_ok and cfg_override is None:
            return None
        cfg = (
            cfg_override
            if cfg_override is not None
            else (resolved.cfg_varlen_m_small if small_m else resolved.cfg_varlen_m)
        )
    if cu_offs is None:
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32)
    a_use = mat_a if _tma_row_aligned(mat_a) else mat_a.contiguous()
    perm = lpt_perm if resolved.supports_batch_permute_m else None
    return _call_quack_varlen_m(
        resolved.gemm_fn,
        a_use,
        mat_b,
        cu_offs,
        a_idx=a_idx_i32,
        batch_idx_permute=perm,
        pass_tuned_false=resolved.pass_tuned_false,
        config=cfg if resolved.pass_config else None,
        out=out,
        direct_fns=resolved.direct_fns,
    )


def _alloc_varlen_k_out(
    shape: tuple[int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    need_zero: bool,
    empty_experts: tuple[int, ...] | None,
) -> torch.Tensor:
    """Allocate ``varlen_k`` weight-grad buffer, zeroing ONLY known empty experts to avoid whole-bank ``FillFunctor``."""
    if not need_zero:
        return torch.empty(shape, device=device, dtype=dtype)
    if empty_experts is not None:
        if not empty_experts:
            return torch.empty(shape, device=device, dtype=dtype)
        if len(empty_experts) < shape[0]:
            out = torch.empty(shape, device=device, dtype=dtype)
            for e in empty_experts:
                out[e].zero_()
            return out
    return torch.zeros(shape, device=device, dtype=dtype)


def quack_try_varlen_k(
    mat_a_m_major: torch.Tensor,
    mat_b_kn: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    cu_offs: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    transpose_out: bool = False,
    may_have_empty: bool = True,
    empty_experts: tuple[int, ...] | None = None,
    caps: QuackCaps | None = None,
    cfg_override: Any = None,
) -> torch.Tensor | None:
    """Execute ``A_m_major[:, A_idx] @ B_kn`` (or its transpose) via verified SM90 2-WG QuACK when eligible."""
    if not (
        mat_a_m_major.is_cuda
        and mat_b_kn.is_cuda
        and mat_a_m_major.dtype == mat_b_kn.dtype
        and mat_a_m_major.dtype in SONIC_MOE_DTYPES
    ):
        return None
    if mat_a_m_major.ndim != 2 or mat_b_kn.ndim != 2 or offs_i32.ndim != 1:
        return None
    num_experts = offs_i32.shape[0]
    m_dim = mat_a_m_major.shape[0]
    n_dim = mat_b_kn.shape[1]
    out_shape = (num_experts, n_dim, m_dim) if transpose_out else (num_experts, m_dim, n_dim)
    if mat_b_kn.shape[0] == 0:
        return mat_b_kn.new_zeros(out_shape)
    if not _quack_dims_eligible(m_dim, n_dim):
        return None
    resolved = get_quack_caps(mat_b_kn.device, mat_b_kn.dtype) if caps is None else caps
    if resolved.gemm_fn is None:
        return None

    if a_idx_i32 is not None:
        if not resolved.varlen_k_gather_a_ok and cfg_override is None:
            return None
        if transpose_out and not (resolved.varlen_k_dw2_view_ok or resolved.varlen_k_dw2_tbuf_ok):
            return None
        need_zero = may_have_empty and not resolved.zeros_empty_varlen_k
        cfg = cfg_override if cfg_override is not None else resolved.cfg_varlen_k_gather
    else:
        if not resolved.varlen_k_plain_ok or transpose_out:
            return None
        need_zero = may_have_empty and not resolved.zeros_empty_varlen_k_plain
        cfg = cfg_override if cfg_override is not None else resolved.cfg_varlen_k

    if cu_offs is None:
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32)
    a_rows = mat_a_m_major.T
    a_use = a_rows.T if _tma_row_aligned(a_rows) else a_rows.contiguous().T
    b_use = mat_b_kn if _tma_row_aligned(mat_b_kn) else mat_b_kn.contiguous()
    perm = lpt_perm if resolved.supports_batch_permute_k else None
    cfg_arg = cfg if resolved.pass_config else None

    if not transpose_out:
        out = _alloc_varlen_k_out(
            (num_experts, m_dim, n_dim),
            device=b_use.device,
            dtype=b_use.dtype,
            need_zero=need_zero,
            empty_experts=empty_experts,
        )
        _call_quack_varlen_k(
            resolved.gemm_fn,
            a_use,
            b_use,
            out,
            cu_offs,
            a_idx=a_idx_i32,
            batch_idx_permute=perm,
            pass_tuned_false=resolved.pass_tuned_false,
            config=cfg_arg,
            direct_fns=resolved.direct_fns,
        )
        return out

    if resolved.varlen_k_dw2_view_ok:
        out = _alloc_varlen_k_out(
            (num_experts, n_dim, m_dim),
            device=b_use.device,
            dtype=b_use.dtype,
            need_zero=need_zero,
            empty_experts=empty_experts,
        )
        _call_quack_varlen_k(
            resolved.gemm_fn,
            a_use,
            b_use,
            out.transpose(1, 2),
            cu_offs,
            a_idx=a_idx_i32,
            batch_idx_permute=perm,
            pass_tuned_false=resolved.pass_tuned_false,
            config=cfg_arg,
            direct_fns=resolved.direct_fns,
        )
        return out

    out_t = _alloc_varlen_k_out(
        (num_experts, m_dim, n_dim),
        device=b_use.device,
        dtype=b_use.dtype,
        need_zero=need_zero,
        empty_experts=empty_experts,
    )
    _call_quack_varlen_k(
        resolved.gemm_fn,
        a_use,
        b_use,
        out_t,
        cu_offs,
        a_idx=a_idx_i32,
        batch_idx_permute=perm,
        pass_tuned_false=resolved.pass_tuned_false,
        config=cfg_arg,
        direct_fns=resolved.direct_fns,
    )
    return out_t.transpose(1, 2).contiguous()


def _sonic_varlen_m_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    scratch_slot: str | None = None,
    op_kind: str = "",
    fp8: bool = False,
) -> torch.Tensor:
    if fp8:
        src = mat_a if sorted_token_idx is None else mat_a.index_select(0, sorted_token_idx)
        return sm90_fp8_grouped_mm(src, mat_b, offs_i32)
    total_m = sorted_token_idx.shape[0] if sorted_token_idx is not None else mat_a.shape[0]
    out_n = mat_b.shape[-1]
    if total_m == 0:
        return mat_a.new_empty((0, out_n))
    out_buf = (
        _MOE_SCRATCH_ARENA.alloc_2d(scratch_slot, total_m, out_n, device=mat_a.device, dtype=mat_a.dtype)
        if scratch_slot is not None
        else None
    )
    if sorted_token_idx is not None:
        mode = caps.fc1_mode if op_kind == "fc1" else (caps.dx2_mode if op_kind == "dx2" else "")
        cfg_op = caps.cfg_fc1 if op_kind == "fc1" else (caps.cfg_dx2 if op_kind == "dx2" else None)
        if mode != "plain" and mode != "grouped_mm":
            out = quack_try_varlen_m(
                mat_a,
                mat_b,
                offs_i32,
                cu_offs=cu_offs,
                lpt_perm=lpt_perm,
                a_idx_i32=a_idx_i32,
                caps=caps,
                out=out_buf,
                cfg_override=cfg_op if mode == "gather" else None,
            )
            if out is not None:
                return out
        src = mat_a.index_select(0, sorted_token_idx)
        if mode != "grouped_mm":
            out_plain = quack_try_varlen_m(
                src,
                mat_b,
                offs_i32,
                cu_offs=cu_offs,
                lpt_perm=lpt_perm,
                a_idx_i32=None,
                caps=caps,
                out=out_buf,
                cfg_override=cfg_op if mode == "plain" else None,
            )
            if out_plain is not None:
                return out_plain
        if src.is_cuda and hasattr(F, "grouped_mm"):
            return F.grouped_mm(src, mat_b, offs=offs_i32)
        return _grouped_mm_varlen_m_eager(src, mat_b, offs_i32)

    cfg_plain = caps.cfg_fc2 if op_kind == "fc2" else (caps.cfg_dx1 if op_kind == "dx1" else None)
    skip_quack = bool(caps.bench_summary) and op_kind in ("fc2", "dx1") and cfg_plain is None
    if not skip_quack:
        out = quack_try_varlen_m(
            mat_a,
            mat_b,
            offs_i32,
            cu_offs=cu_offs,
            lpt_perm=lpt_perm,
            a_idx_i32=None,
            caps=caps,
            out=out_buf,
            cfg_override=cfg_plain,
        )
        if out is not None:
            return out
    if mat_a.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(mat_a, mat_b, offs=offs_i32)
    return _grouped_mm_varlen_m_eager(mat_a, mat_b, offs_i32)


def _sonic_expert_fwd(
    tokens: torch.Tensor,
    w1: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    w2: torch.Tensor,
    fp8: tuple[bool, bool],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the up preactivation and the routed down projection."""
    fp8_fc1, fp8_fc2 = fp8
    total_m = sorted_token_idx.shape[0]
    inter_dim = w1.shape[2]
    if (
        not (fp8_fc1 or fp8_fc2)
        and caps.gemm_act_fn is not None
        and cu_offs is not None
        and a_idx_i32 is not None
        and tokens.is_cuda
        and _quack_dims_eligible(tokens.shape[1], inter_dim)
        and _tma_b_aligned(w1)
    ):
        tok_use = tokens if _tma_row_aligned(tokens) else tokens.contiguous()
        u = torch.empty((total_m, inter_dim), device=tokens.device, dtype=tokens.dtype)
        a_scratch = _MOE_SCRATCH_ARENA.alloc_2d("a_fwd", total_m, inter_dim, device=tokens.device, dtype=tokens.dtype)
        small_m = total_m <= _QUACK_SMALL_M_AVG_THRESHOLD * max(int(offs_i32.shape[0]), 1)
        cfg = caps.cfg_varlen_m_gather_small if small_m else caps.cfg_varlen_m_gather
        cfg_act = None if isinstance(cfg, _QuackTileConfig) else (cfg if caps.pass_config else None)
        u, a = _invoke_quack_gemm_act(
            caps.gemm_act_fn,
            caps.gemm_act_mode,
            tok_use,
            w1,
            cu_offs,
            a_idx_i32,
            lpt_perm if (caps.supports_batch_permute_m and caps.gemm_act_supports_bperm) else None,
            cfg_act,
            pass_tuned_false=caps.gemm_act_pass_tuned,
            preact_out=u,
            postact_out=a_scratch,
        )
    else:
        u = _sonic_varlen_m_gemm(
            tokens,
            w1,
            offs_i32,
            cu_offs,
            lpt_perm,
            caps,
            sorted_token_idx=sorted_token_idx,
            a_idx_i32=a_idx_i32,
            op_kind="fc1",
            fp8=fp8_fc1,
        )
        if fp8_fc2:
            return u, sm90_fp8_grouped_mm(u, w2, offs_i32, relu2=True)
        a = fused_relu2_fwd(u)
    return u, _sonic_varlen_m_gemm(a, w2, offs_i32, cu_offs, lpt_perm, caps, scratch_slot="y_exp", op_kind="fc2")


def _sonic_bwd_da_and_relu2(
    do_c: torch.Tensor,
    w2_c: torch.Tensor,
    u: torch.Tensor,
    sw_out: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    need_du: bool,
    need_aw: bool,
    need_ds: bool,
    ds_dtype: torch.dtype | None = None,
    fp8: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(du, a_weighted, ds)`` via fused WGMMA ``gemm_dact('relu_sq')`` when verified (zero ``da_unscaled``
    HBM round-trip!), else 2-WG ``gemm`` + arena-backed ``_nemotron_sonic_relu2_bwd_kernel``."""
    if not (need_du or need_aw or need_ds):
        return None, None, None
    w2_t = w2_c.transpose(-2, -1)
    if (
        not fp8
        and caps.gemm_dact_fn is not None
        and cu_offs is not None
        and a_idx_i32 is not None
        and do_c.is_cuda
        and (need_du or need_ds)
        and _quack_dims_eligible(do_c.shape[1], w2_t.shape[2])
        and _tma_b_aligned(w2_t)
    ):
        do_use = do_c if _tma_row_aligned(do_c) else do_c.contiguous()
        total_m = sorted_token_idx.shape[0]
        small_m = total_m <= _QUACK_SMALL_M_AVG_THRESHOLD * max(int(offs_i32.shape[0]), 1)
        cfg = caps.cfg_varlen_m_gather_small if small_m else caps.cfg_varlen_m_gather
        cfg_dact = None if isinstance(cfg, _QuackTileConfig) else (cfg if caps.pass_config else None)
        du_buf = (
            _MOE_SCRATCH_ARENA.alloc_2d("du", total_m, u.shape[1], device=u.device, dtype=u.dtype)
            if caps.gemm_dact_pass_out_bufs
            else None
        )
        aw_buf = (
            _MOE_SCRATCH_ARENA.alloc_2d("aw", total_m, u.shape[1], device=u.device, dtype=u.dtype)
            if caps.gemm_dact_pass_out_bufs
            else None
        )
        du, aw, ds = _invoke_quack_gemm_dact(
            caps.gemm_dact_fn,
            caps.gemm_dact_mode,
            do_use,
            w2_t,
            u,
            sw_out,
            cu_offs,
            a_idx_i32,
            lpt_perm if (caps.supports_batch_permute_m and caps.gemm_dact_supports_bperm) else None,
            cfg_dact,
            pass_tuned_false=caps.gemm_dact_pass_tuned,
            need_ds=need_ds,
            scale_fp32=caps.gemm_dact_scale_fp32,
            postact_scaled=caps.gemm_dact_postact_scaled,
            dx_out=du_buf,
            postact_out=aw_buf,
            need_aw=need_aw,
        )
        if need_ds and ds is not None and ds_dtype is not None and ds.dtype != ds_dtype:
            ds = ds.to(ds_dtype)
        return (du if need_du else None), (aw if need_aw else None), (ds if need_ds else None)

    da_unscaled = (
        _sonic_varlen_m_gemm(
            do_c,
            w2_t,
            offs_i32,
            cu_offs,
            lpt_perm,
            caps,
            sorted_token_idx=sorted_token_idx,
            a_idx_i32=a_idx_i32,
            scratch_slot="da",
            op_kind="dx2",
            fp8=fp8,
        )
        if (need_du or need_ds)
        else None
    )
    da_arg = da_unscaled if da_unscaled is not None else u
    du, a_weighted, ds_out = _sonic_relu2_bwd_fused(
        u,
        da_arg,
        sw_out,
        need_du=need_du,
        need_aw=need_aw,
        need_ds=need_ds,
        ds_dtype=ds_dtype,
    )
    del da_unscaled
    return du, a_weighted, ds_out


def _sonic_varlen_k_dw1(
    tokens: torch.Tensor,
    du: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
    empty_experts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    skip_quack_gather = bool(caps.bench_summary) and caps.cfg_dw1 is None
    if not skip_quack_gather:
        out = quack_try_varlen_k(
            tokens.T,
            du,
            offs_i32,
            cu_offs=cu_offs,
            lpt_perm=lpt_perm,
            a_idx_i32=a_idx_i32,
            transpose_out=False,
            may_have_empty=may_have_empty,
            empty_experts=empty_experts,
            caps=caps,
            cfg_override=caps.cfg_dw1,
        )
        if out is not None:
            return out
    x_sorted = tokens.index_select(0, sorted_token_idx)
    out_plain = quack_try_varlen_k(
        x_sorted.T,
        du,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=None,
        transpose_out=False,
        may_have_empty=may_have_empty,
        empty_experts=empty_experts,
        caps=caps,
    )
    if out_plain is not None:
        return out_plain
    if tokens.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(x_sorted.T, du, offs=offs_i32)
    return _grouped_mm_varlen_k_eager(x_sorted.T, du, offs_i32)


def _sonic_varlen_k_dw2(
    a_weighted: torch.Tensor,
    grad_out: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
    empty_experts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    skip_quack_gather = bool(caps.bench_summary) and caps.cfg_dw2 is None
    if not skip_quack_gather:
        out = quack_try_varlen_k(
            grad_out.T,
            a_weighted,
            offs_i32,
            cu_offs=cu_offs,
            lpt_perm=lpt_perm,
            a_idx_i32=a_idx_i32,
            transpose_out=True,
            may_have_empty=may_have_empty,
            empty_experts=empty_experts,
            caps=caps,
            cfg_override=caps.cfg_dw2,
        )
        if out is not None:
            return out
    do_sorted = grad_out.index_select(0, sorted_token_idx)
    out_plain = quack_try_varlen_k(
        a_weighted.T,
        do_sorted,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=None,
        transpose_out=False,
        may_have_empty=may_have_empty,
        empty_experts=empty_experts,
        caps=caps,
    )
    if out_plain is not None:
        return out_plain
    if grad_out.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(a_weighted.T, do_sorted, offs=offs_i32)
    return _grouped_mm_varlen_k_eager(a_weighted.T, do_sorted, offs_i32)


# ---------------------------------------------------------------------------
# Single-pass fused Triton backward kernels for routed & shared ReLU^2
# ---------------------------------------------------------------------------

if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _nemotron_sonic_relu2_bwd_kernel(
        u_ptr,
        da_unscaled_ptr,
        weight_ptr,
        du_ptr,
        a_weighted_ptr,
        ds_ptr,
        n_rows,
        inter_dim,
        WRITE_DU: tl.constexpr,
        WRITE_A_WEIGHTED: tl.constexpr,
        WRITE_DS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused single-pass exact adjoint backward over one sorted row ``i``:
        - Recomputes ``a = relu(u)^2`` quantized to ``u``'s dtype (matching forward ``down_proj`` input).
        - ``ds[i] = sum_m da_unscaled[i, m] * a[i, m]`` in fp32 (exact adjoint, no saved ``expert_out``).
        - ``a_weighted[i, m] = (weight[i] * a[i, m]).to(dtype)`` (input for ``dW2 = a_weighted^T @ dO[tok]``).
        - ``du[i, m] = (where(u <= 0, 0, 2 * u) * (weight[i] * da_unscaled[i, m])).to(dtype)``.
        """
        row = tl.program_id(0).to(tl.int64)
        n_rows_i64 = tl.full((), 0, dtype=tl.int64) + n_rows
        if row >= n_rows_i64:
            return

        w = tl.load(weight_ptr + row).to(tl.float32)
        row_off = row * inter_dim
        ds_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for m0 in range(0, inter_dim, BLOCK_M):
            cols = m0 + tl.arange(0, BLOCK_M)
            mask = cols < inter_dim
            u_val = tl.load(u_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            da_val = tl.load(da_unscaled_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)

            r = tl.where(u_val <= 0.0, 0.0, u_val)
            a_q = (r * r).to(u_ptr.dtype.element_ty).to(tl.float32)

            if WRITE_DS:
                ds_acc = ds_acc + tl.where(mask, da_val * a_q, 0.0)
            if WRITE_A_WEIGHTED:
                aw = (w * a_q).to(a_weighted_ptr.dtype.element_ty)
                tl.store(a_weighted_ptr + row_off + cols, aw, mask=mask)
            if WRITE_DU:
                du = tl.where(u_val <= 0.0, 0.0, (2.0 * r) * (w * da_val)).to(du_ptr.dtype.element_ty)
                tl.store(du_ptr + row_off + cols, du, mask=mask)

        if WRITE_DS:
            tl.store(ds_ptr + row, tl.sum(ds_acc, axis=0))

    @triton.jit(do_not_specialize=["n_elements"])
    def _shared_relu2_bwd_kernel(
        u_ptr,
        da_ptr,
        du_ptr,
        a_out_ptr,
        n_elements,
        WRITE_DU: tl.constexpr,
        WRITE_A: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-pass streaming backward for dense ``shared_experts`` ``ReLU^2``: emits both ``a = relu(u)^2`` (for
        ``dW_down``) and ``du = where(u <= 0, 0, 2 * u * da)`` (for ``dW_up`` and ``dx``) from one read of ``u``."""
        pid = tl.program_id(0).to(tl.int64)
        n_i64 = tl.full((), 0, dtype=tl.int64) + n_elements
        base = pid * BLOCK_SIZE
        offs = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        if base + BLOCK_SIZE <= n_i64:
            u = tl.load(u_ptr + offs).to(tl.float32)
            r = tl.where(u <= 0.0, 0.0, u)
            if WRITE_A:
                tl.store(a_out_ptr + offs, (r * r).to(a_out_ptr.dtype.element_ty))
            if WRITE_DU:
                da = tl.load(da_ptr + offs).to(tl.float32)
                tl.store(du_ptr + offs, tl.where(u <= 0.0, 0.0, (2.0 * r) * da).to(du_ptr.dtype.element_ty))
        else:
            mask = offs < n_i64
            u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.where(u <= 0.0, 0.0, u)
            if WRITE_A:
                tl.store(a_out_ptr + offs, (r * r).to(a_out_ptr.dtype.element_ty), mask=mask)
            if WRITE_DU:
                da = tl.load(da_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(du_ptr + offs, tl.where(u <= 0.0, 0.0, (2.0 * r) * da).to(du_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_src", "hidden", "out_cols"])
    def _nemotron_gather_reduce_padded_kernel(
        src_ptr,
        weight_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        out_cols,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Atomic-free weighted gather-reduce directly into a DeepEP wire-padded ``[n_out, out_cols]`` buffer,
        zeroing ``[hidden:out_cols]`` in the exact same coalesced store to eliminate ``backend._pad`` copies."""
        row = tl.program_id(0).to(tl.int64)
        n_src_i64 = tl.full((), 0, dtype=tl.int64) + n_src
        hidden_i64 = tl.full((), 0, dtype=tl.int64) + hidden
        out_cols_i64 = tl.full((), 0, dtype=tl.int64) + out_cols
        cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        col_in_hidden = cols < hidden_i64
        col_in_out = cols < out_cols_i64
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            valid = src_row < n_src_i64
            vals = tl.load(src_ptr + src_row * hidden_i64 + cols, mask=col_in_hidden & valid, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
            acc += vals
        tl.store(out_ptr + row * out_cols_i64 + cols, acc.to(out_ptr.dtype.element_ty), mask=col_in_out)

    @triton.jit(do_not_specialize=["n_rows", "hidden", "out_cols", "src_row_stride"])
    def _nemotron_pad_hidden_zero_tail_kernel(
        src_ptr,
        out_ptr,
        n_rows,
        hidden,
        out_cols,
        src_row_stride,
        BLOCK_H: tl.constexpr,
    ):
        """Single-pass DeepEP wire-width pad: copies ``src[row, :hidden]`` and zeroes ``[hidden:out_cols]`` in one
        coalesced launch (eliminating separate ``copy_`` + ``zero_`` kernels)."""
        row = tl.program_id(0).to(tl.int64)
        n_rows_i64 = tl.full((), 0, dtype=tl.int64) + n_rows
        if row >= n_rows_i64:
            return
        hidden_i64 = tl.full((), 0, dtype=tl.int64) + hidden
        out_cols_i64 = tl.full((), 0, dtype=tl.int64) + out_cols
        stride_i64 = tl.full((), 0, dtype=tl.int64) + src_row_stride
        cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        col_in_hidden = cols < hidden_i64
        col_in_out = cols < out_cols_i64
        vals = tl.load(src_ptr + row * stride_i64 + cols, mask=col_in_hidden, other=0.0)
        tl.store(out_ptr + row * out_cols_i64 + cols, vals, mask=col_in_out)


def _gather_reduce_rows_padded(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    padded_hidden: int | None = None,
) -> torch.Tensor:
    """Weighted gather-reduce writing directly into ``[n_out, padded_hidden]`` with exact zero tail when
    ``padded_hidden > src.shape[-1]``, eliminating DeepEP ``backend._pad`` copies on ``expert_out`` / ``d_recv_x``."""
    hidden = src.shape[-1]
    if padded_hidden is None or padded_hidden <= hidden:
        return _dispatch_gather_reduce_rows(src, inv_map, weight)
    n_out, top_k = inv_map.shape
    out = torch.empty((n_out, padded_hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    if triton is not None and tl is not None and src.is_cuda:
        src_c = src if src.is_contiguous() else src.contiguous()
        inv_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else src_c
        grid = (n_out, triton.cdiv(padded_hidden, _GATHER_REDUCE_BLOCK_H))
        _nemotron_gather_reduce_padded_kernel[grid](
            src_c,
            w_c,
            inv_c,
            out,
            src_c.shape[0],
            hidden,
            padded_hidden,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            BLOCK_H=_GATHER_REDUCE_BLOCK_H,
        )
        return out
    reduced = _dispatch_gather_reduce_rows(src, inv_map, weight)
    out[:, :hidden].copy_(reduced)
    out[:, hidden:].zero_()
    return out


def _pad_hidden_zero_tail(t: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    """Zero-pad 2D ``[n_rows, hidden]`` tensor to ``[n_rows, padded_hidden]`` in one coalesced Triton pass on CUDA."""
    hidden = t.shape[-1]
    if padded_hidden <= hidden:
        return t if t.is_contiguous() else t.contiguous()
    n_rows = t.shape[0]
    out = t.new_empty((n_rows, padded_hidden))
    if n_rows == 0:
        return out
    if triton is not None and tl is not None and t.is_cuda and t.ndim == 2 and t.stride(-1) == 1:
        grid = (n_rows, triton.cdiv(padded_hidden, _PAD_ZERO_TAIL_BLOCK_H))
        _nemotron_pad_hidden_zero_tail_kernel[grid](
            t,
            out,
            n_rows,
            hidden,
            padded_hidden,
            t.stride(0),
            BLOCK_H=_PAD_ZERO_TAIL_BLOCK_H,
        )
        return out
    out[..., :hidden].copy_(t)
    out[..., hidden:].zero_()
    return out


def _sonic_relu2_bwd_fused(
    u: torch.Tensor,
    da_unscaled: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_du: bool,
    need_aw: bool,
    need_ds: bool,
    use_arena: bool = True,
    ds_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(du, a_weighted, ds)`` in a single Triton pass on CUDA (backed by the 256-row bucketed scratch arena),
    or exact fp32-accumulated eager on CPU."""
    n_rows, inter_dim = u.shape
    target_ds_dtype = weights.dtype if ds_dtype is None else ds_dtype
    if n_rows == 0:
        du = u.new_empty((0, inter_dim)) if need_du else None
        aw = u.new_empty((0, inter_dim)) if need_aw else None
        ds = weights.new_empty((0,), dtype=target_ds_dtype) if need_ds else None
        return du, aw, ds

    if triton is not None and tl is not None and u.is_cuda and u.is_contiguous() and da_unscaled.is_contiguous():
        w_c = weights if weights.is_contiguous() else weights.contiguous()
        if use_arena:
            du = _MOE_SCRATCH_ARENA.alloc_2d("du", n_rows, inter_dim, device=u.device, dtype=u.dtype) if need_du else u
            aw = _MOE_SCRATCH_ARENA.alloc_2d("aw", n_rows, inter_dim, device=u.device, dtype=u.dtype) if need_aw else u
        else:
            du = torch.empty_like(u) if need_du else u
            aw = torch.empty_like(u) if need_aw else u
        ds_f32 = torch.empty((n_rows,), device=u.device, dtype=torch.float32) if need_ds else w_c
        _nemotron_sonic_relu2_bwd_kernel[(n_rows,)](
            u,
            da_unscaled,
            w_c,
            du,
            aw,
            ds_f32,
            n_rows,
            inter_dim,
            WRITE_DU=need_du,
            WRITE_A_WEIGHTED=need_aw,
            WRITE_DS=need_ds,
            BLOCK_M=_SONIC_RELU2_BLOCK_M,
            num_warps=_SONIC_RELU2_NUM_WARPS,
        )
        ds_ret = (ds_f32 if target_ds_dtype == torch.float32 else ds_f32.to(target_ds_dtype)) if need_ds else None
        return (
            du if need_du else None,
            aw if need_aw else None,
            ds_ret,
        )

    u_f32 = u.float()
    da_f32 = da_unscaled.float()
    w_f32 = weights.float().unsqueeze(-1)
    r = F.relu(u_f32)
    a_q = (r * r).to(u.dtype).float()
    du = torch.where(u_f32 <= 0.0, 0.0, (2.0 * r) * (w_f32 * da_f32)).to(u.dtype) if need_du else None
    aw = (w_f32 * a_q).to(u.dtype) if need_aw else None
    ds = (da_f32 * a_q).sum(dim=-1).to(target_ds_dtype) if need_ds else None
    return du, aw, ds


def _shared_relu2_bwd_fused(
    u: torch.Tensor,
    da: torch.Tensor | None,
    *,
    need_du: bool,
    need_a: bool,
    use_arena: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(du, a)`` for dense ``shared_experts`` in one Triton pass on CUDA or exact eager on CPU."""
    n_elements = u.numel()
    if n_elements == 0:
        return (torch.empty_like(u) if need_du else None), (torch.empty_like(u) if need_a else None)
    if (
        triton is not None
        and tl is not None
        and u.is_cuda
        and u.is_contiguous()
        and (da is None or da.is_contiguous())
    ):
        if use_arena and u.ndim == 2:
            du = (
                _MOE_SCRATCH_ARENA.alloc_2d("shared_du", u.shape[0], u.shape[1], device=u.device, dtype=u.dtype)
                if need_du
                else u
            )
            a_out = (
                _MOE_SCRATCH_ARENA.alloc_2d("shared_a", u.shape[0], u.shape[1], device=u.device, dtype=u.dtype)
                if need_a
                else u
            )
        else:
            du = torch.empty_like(u) if need_du else u
            a_out = torch.empty_like(u) if need_a else u
        da_arg = da if da is not None else u
        grid = (triton.cdiv(n_elements, _SHARED_RELU2_BLOCK),)
        _shared_relu2_bwd_kernel[grid](
            u,
            da_arg,
            du,
            a_out,
            n_elements,
            WRITE_DU=need_du,
            WRITE_A=need_a,
            BLOCK_SIZE=_SHARED_RELU2_BLOCK,
            num_warps=_SHARED_RELU2_NUM_WARPS,
        )
        return (du if need_du else None), (a_out if need_a else None)

    u_f32 = u.float()
    r = F.relu(u_f32)
    a_out = (r * r).to(u.dtype) if need_a else None
    du = torch.where(u_f32 <= 0.0, 0.0, (2.0 * r) * da.float()).to(u.dtype) if (need_du and da is not None) else None
    return du, a_out


# ---------------------------------------------------------------------------
# Async DeepEP communication helpers (0 edits to sensitive halo/distributed/**)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferAsyncSpec:
    dispatch_async_kw: str | None
    combine_async_kw: str | None
    dispatch_has_prev: bool
    combine_has_prev: bool
    dispatch_has_alloc_comm: bool
    dispatch_has_cpu_sync: bool
    combine_has_alloc_comm: bool
    layout_async_kw: str | None
    layout_has_prev: bool
    layout_has_alloc_comm: bool
    has_capture: bool

    @property
    def can_async_dispatch(self) -> bool:
        return self.dispatch_async_kw is not None and self.dispatch_has_prev and self.has_capture

    @property
    def can_async_combine(self) -> bool:
        return self.combine_async_kw is not None and self.combine_has_prev and self.has_capture

    @property
    def can_async_layout(self) -> bool:
        return self.layout_async_kw is not None and self.layout_has_prev and self.has_capture


@functools.lru_cache(maxsize=16)
def _inspect_buffer_async_spec(buf_cls: type) -> _BufferAsyncSpec:
    def _params(method_name: str) -> set[str]:
        fn = getattr(buf_cls, method_name, None)
        if fn is None:
            return set()
        try:
            return set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return set()

    def _async_kw(params: set[str]) -> str | None:
        if "async_finish" in params:
            return "async_finish"
        if "async_with_compute_stream" in params:
            return "async_with_compute_stream"
        return None

    dp = _params("dispatch")
    cp = _params("combine")
    lp = _params("get_dispatch_layout")
    return _BufferAsyncSpec(
        dispatch_async_kw=_async_kw(dp),
        combine_async_kw=_async_kw(cp),
        dispatch_has_prev="previous_event" in dp,
        combine_has_prev="previous_event" in cp,
        dispatch_has_alloc_comm="allocate_on_comm_stream" in dp,
        dispatch_has_cpu_sync="do_cpu_sync" in dp,
        combine_has_alloc_comm="allocate_on_comm_stream" in cp,
        layout_async_kw=_async_kw(lp),
        layout_has_prev="previous_event" in lp,
        layout_has_alloc_comm="allocate_on_comm_stream" in lp,
        has_capture=callable(getattr(buf_cls, "capture", None)),
    )


def _wait_deepep_event(event: Any) -> None:
    if event is None:
        return
    wait_fn = getattr(event, "current_stream_wait", None)
    if wait_fn is not None and getattr(event, "event", True) is not None:
        wait_fn()


def _record_on_current_stream(*tensors: Any) -> None:
    stream = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream(t.device)
            t.record_stream(stream)


def _is_elastic_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and hasattr(backend, "_arena")
        and hasattr(backend, "_resolved_num_sms")
        and hasattr(backend, "_pad")
        and hasattr(backend, "_slice")
    )


def _is_legacy_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and not hasattr(backend, "_resolved_num_sms")
        and callable(getattr(backend.buffer, "get_dispatch_layout", None))
    )


def _elastic_async_padded_hidden(dispatcher: Any, allow_async: bool) -> int | None:
    """Return ``backend._padded_hidden`` iff the elastic async combine path needs wire padding and is active, so
    ``_gather_reduce_rows_padded`` writes the padded buffer directly with zero extra copy."""
    if not allow_async or getattr(dispatcher, "_noop", False):
        return None
    backend = getattr(dispatcher, "backend", None)
    if not _is_elastic_backend(backend) or not getattr(backend, "_needs_pad", False):
        return None
    padded = getattr(backend, "_padded_hidden", None)
    if not isinstance(padded, int) or padded <= 0:
        return None
    spec = _inspect_buffer_async_spec(type(backend.buffer))
    if not (spec.can_async_combine and spec.combine_async_kw is not None):
        return None
    return padded


def _pad_for_elastic_wire(backend: Any, t: torch.Tensor) -> torch.Tensor:
    if not getattr(backend, "_needs_pad", False):
        return backend._pad(t)
    padded_hidden = getattr(backend, "_padded_hidden", None)
    if isinstance(padded_hidden, int) and padded_hidden > t.shape[-1]:
        return _pad_hidden_zero_tail(t, padded_hidden)
    return backend._pad(t)


def _counts_from_inclusive_prefix(prefix: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Decode a nondecreasing device-produced expert prefix after its tiny async copy reaches the host."""
    if not prefix:
        raise RuntimeError("DeepEP returned an empty expert receive prefix")
    counts = (
        int(prefix[0]),
        *(int(current) - int(previous) for previous, current in zip(prefix[:-1], prefix[1:], strict=True)),
    )
    if any(count < 0 for count in counts):
        raise RuntimeError(f"DeepEP returned a non-monotonic expert receive prefix: {prefix!r}")
    return counts


@dataclass
class _DeviceCountProgressLane:
    """A dedicated count-copy stream and one receive credit per device."""

    stream: torch.cuda.Stream
    retired: torch.cuda.Event | None = None

    def wait_for_credit(self) -> None:
        if self.retired is not None and not self.retired.query():
            self.retired.synchronize()

    def record_retirement(self) -> None:
        event = torch.cuda.Event(blocking=True)
        event.record(torch.cuda.current_stream(self.stream.device))
        self.retired = event


_device_count_lanes: dict[torch.device, _DeviceCountProgressLane] = {}


def _device_count_credit_bytes(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
) -> int | None:
    """Estimate one dispatch's receive slab from the arena's already-negotiated communicator geometry."""
    backend = getattr(dispatcher, "backend", None)
    arena = getattr(backend, "_arena", None)
    capacity = getattr(arena, "capacity", None)
    if not isinstance(capacity, int) or capacity <= 0:
        return None
    ep_size = getattr(dispatcher, "ep_size", None)
    group = getattr(arena, "group", None)
    group_size = group.size() if callable(getattr(group, "size", None)) else None
    if not isinstance(ep_size, int) or ep_size <= 0 or group_size != ep_size:
        return None
    rows = capacity * ep_size
    top_k = getattr(arena, "num_topk", None)
    hidden = getattr(arena, "padded_hidden", None)
    if not (
        isinstance(hidden, int)
        and hidden >= x.shape[-1]
        and isinstance(top_k, int)
        and 0 < top_k == topk_idx.shape[-1]
    ):
        return None
    # Wire data, top-k IDs/FP32 weights, and (top-k + 2) int32 source fields. Copies share the slab's peak.
    per_row = hidden * x.element_size() + top_k * (topk_idx.element_size() + 4) + 4 * (top_k + 2)
    return 2 * rows * per_row


def _resolve_device_count_experts(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    spec: _BufferAsyncSpec,
) -> int | None:
    """Return the local expert count for a supported device-count dispatch, or None for host counts."""
    backend = getattr(dispatcher, "backend", None)
    if not device_receive_counts_enabled():
        return None
    if not (
        spec.can_async_dispatch
        and spec.dispatch_has_cpu_sync
        and spec.dispatch_has_alloc_comm
        and getattr(getattr(backend, "_d", None), "spans_domains", None) is False
        and getattr(getattr(backend, "buffer", None), "num_scaleout_ranks", None) == 1
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    if (
        len(x.shape) != 2
        or len(topk_idx.shape) != 2
        or topk_idx.shape != topk_weights.shape
        or x.shape[0] != topk_idx.shape[0]
    ):
        return None
    num_sms = getattr(backend, "_resolved_num_sms", None)
    if not isinstance(num_sms, int) or num_sms < 2:
        return None
    credit_bytes = _device_count_credit_bytes(dispatcher, x, topk_idx)
    if credit_bytes is None or credit_bytes + _DEVICE_COUNT_PROGRESS_LANE_BYTES > _MAX_DEVICE_COUNT_BYTES:
        return None
    num_experts = getattr(backend._d, "num_experts", None)
    if not isinstance(num_experts, int) or num_experts <= 0 or num_experts % dispatcher.ep_size:
        return None
    return num_experts // dispatcher.ep_size


@dataclass
class _DeferredReceiveCounts:
    """A tiny asynchronous D2H copy of DeepEP's device receive prefix, resolved after independent compute."""

    host_payload: torch.Tensor
    ready: torch.cuda.Event
    handle: Any
    expected_experts: int
    progress_lane: _DeviceCountProgressLane | None = None

    def resolve(self, *, allocated_rows: int, slots_per_row: int) -> tuple[tuple[int, ...], int]:
        self.ready.synchronize()
        *prefix, num_recv_tokens = self.host_payload.tolist()
        if not 0 <= num_recv_tokens <= allocated_rows:
            raise RuntimeError(f"DeepEP device receive total {num_recv_tokens} is outside the allocated receive slab")
        if len(prefix) != self.expected_experts:
            raise RuntimeError(
                f"DeepEP returned an expert receive prefix with arity {len(prefix)}, expected {self.expected_experts}"
            )
        counts = _counts_from_inclusive_prefix(prefix)
        # Multiple routed slots can share one receive row.
        max_slots = num_recv_tokens * slots_per_row
        if prefix[-1] > max_slots:
            raise RuntimeError(
                f"DeepEP returned an expert receive prefix outside the slot range 0..{max_slots}: {prefix!r}"
            )
        return counts, int(num_recv_tokens)


def _resolve_deferred_receive_rows(
    recv_x: torch.Tensor,
    recv_idx: torch.Tensor,
    recv_w: torch.Tensor,
    recv_counts: _DeferredReceiveCounts,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Resolve a staged prefix and copy only live rows out of the bounded receive slab."""
    metadata = recv_counts.handle.recv_src_metadata
    if recv_idx.ndim != 2 or recv_w.ndim != 2 or recv_idx.shape[1] <= 0 or recv_w.shape[1] != recv_idx.shape[1]:
        raise RuntimeError("DeepEP dispatch returned mismatched top-k operand shapes")
    row_counts = (recv_x.shape[0], recv_idx.shape[0], recv_w.shape[0], metadata.shape[0])
    if len(set(row_counts)) != 1:
        raise RuntimeError(f"DeepEP dispatch returned mismatched receive operand row counts: {row_counts}")
    counts, num_recv_tokens = recv_counts.resolve(allocated_rows=row_counts[0], slots_per_row=recv_idx.shape[1])
    # The slabs were allocated on the communication stream, but these copies run on the compute stream.
    _record_on_current_stream(recv_x, recv_idx, recv_w, metadata)
    recv_counts.handle.recv_src_metadata = metadata[:num_recv_tokens].clone()
    recv_counts.handle.num_recv_tokens = num_recv_tokens
    recv_counts.handle.num_recv_tokens_per_expert_list = list(counts)
    live_x = recv_x[:num_recv_tokens].clone()
    live_idx = recv_idx[:num_recv_tokens].clone()
    live_w = recv_w[:num_recv_tokens].clone()
    if recv_counts.progress_lane is not None:
        recv_counts.progress_lane.record_retirement()
    return live_x, live_idx, live_w, counts


def _stage_device_receive_counts(handle: Any, event: Any, *, expected_experts: int) -> _DeferredReceiveCounts:
    """Copy the exact device prefix asynchronously; callers resolve it after independent work is queued."""
    prefix = getattr(handle, "psum_num_recv_tokens_per_expert", None)
    if not isinstance(prefix, torch.Tensor) or not prefix.is_cuda or prefix.ndim != 1 or prefix.dtype != torch.int32:
        raise RuntimeError("DeepEP dispatch lacks its device expert receive prefix")
    rank_prefix = getattr(handle, "psum_num_recv_tokens_per_scaleup_rank", None)
    if (
        not isinstance(rank_prefix, torch.Tensor)
        or rank_prefix.device != prefix.device
        or rank_prefix.ndim != 1
        or rank_prefix.dtype != prefix.dtype
        or rank_prefix.numel() == 0
    ):
        raise RuntimeError("DeepEP dispatch lacks its device receive total")
    if event is None or getattr(event, "event", None) is None:
        raise RuntimeError("DeepEP dispatch did not return an async completion event")
    lane = _device_count_lanes.get(prefix.device)
    if lane is None:
        # Keep count retirement on one dedicated stream so at most one prefix copy is in flight per device.
        lane = _DeviceCountProgressLane(torch.cuda.Stream(device=prefix.device, priority=-1))
        _device_count_lanes[prefix.device] = lane
    host_payload = torch.empty(prefix.numel() + 1, dtype=prefix.dtype, device="cpu", pin_memory=True)
    ready = torch.cuda.Event(blocking=True)
    with torch.cuda.stream(lane.stream):
        _wait_deepep_event(event)
        _record_on_current_stream(prefix, rank_prefix)
        host_payload[:-1].copy_(prefix, non_blocking=True)
        host_payload[-1:].copy_(rank_prefix[-1:], non_blocking=True)
        ready.record()
    return _DeferredReceiveCounts(host_payload, ready, handle, progress_lane=lane, expected_experts=expected_experts)


def _deepep_dispatch_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    allow_async: bool,
    on_captured: Callable[[], None] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Any,
    tuple[int, ...] | _DeferredReceiveCounts | None,
    Any,
    tuple[Any, ...],
]:
    """Launch DeepEP dispatch asynchronously with ``allocate_on_comm_stream=True`` whenever supported.

    On the existing CPU-count path, ``on_captured`` runs after ``buf.capture()`` and before ``buf.dispatch(...)``.
    On the device-count path, dispatch skips the CPU poll, stages its device prefixes, and then queues the
    callback so independent ``default_stream`` work overlaps the communication stream."""
    if dispatcher._noop:
        return x, topk_idx, topk_weights, None, None, None, ()

    x_c = x if x.is_contiguous() else x.contiguous()
    backend = dispatcher.backend
    idx_dtype = getattr(backend, "topk_idx_dtype", None) or topk_idx.dtype
    idx_c = (
        topk_idx if (topk_idx.dtype == idx_dtype and topk_idx.is_contiguous()) else topk_idx.to(idx_dtype).contiguous()
    )
    w_c = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(dtype=torch.float32).contiguous()
    )

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_x = _pad_for_elastic_wire(backend, x_c)
            prev_evt = buf.capture()
            kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_experts": backend._d.num_experts,
                "num_max_tokens_per_rank": backend._arena.capacity,
                "num_sms": backend._resolved_num_sms,
                "num_qps": getattr(backend, "num_qps", 0),
                "previous_event": prev_evt,
                spec.dispatch_async_kw: True,
            }
            local_experts = _resolve_device_count_experts(dispatcher, x, idx_c, w_c, spec=spec)
            if local_experts is not None:
                lane = _device_count_lanes.get(x.device)
                if lane is not None:
                    lane.wait_for_credit()
                kw["do_cpu_sync"] = False
            elif on_captured is not None and spec.dispatch_has_alloc_comm:
                on_captured()
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            recv_x, recv_idx, recv_w, handle, event = buf.dispatch(padded_x, **kw)
            if local_experts is not None:
                recv_counts = _stage_device_receive_counts(handle, event, expected_experts=local_experts)
                if on_captured is not None:
                    on_captured()
            else:
                recv_counts = tuple(handle.num_recv_tokens_per_expert_list)
            return backend._slice(recv_x), recv_idx, recv_w, handle, recv_counts, event, (x_c, padded_x, idx_c, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            l_kw: dict[str, Any] = {}
            prev_evt = None
            if spec.can_async_layout and spec.layout_async_kw is not None:
                prev_evt = buf.capture()
                if on_captured is not None and spec.layout_has_alloc_comm and spec.dispatch_has_alloc_comm:
                    on_captured()
                l_kw["previous_event"] = prev_evt
                l_kw[spec.layout_async_kw] = True
                if spec.layout_has_alloc_comm:
                    l_kw["allocate_on_comm_stream"] = True
            n_per_rank, n_per_rdma, n_per_expert, is_in_rank, layout_evt = buf.get_dispatch_layout(
                idx_c, backend._d.num_experts, **l_kw
            )
            d_kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_tokens_per_rank": n_per_rank,
                "num_tokens_per_rdma_rank": n_per_rdma,
                "is_token_in_rank": is_in_rank,
                "num_tokens_per_expert": n_per_expert,
                "previous_event": layout_evt if layout_evt is not None else buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                d_kw["allocate_on_comm_stream"] = True
            recv_x, recv_idx, recv_w, recv_counts, handle, event = buf.dispatch(x_c, **d_kw)
            return recv_x, recv_idx, recv_w, handle, tuple(recv_counts), event, (x_c, idx_c, w_c)

    recv_x, recv_idx, recv_w, handle, recv_counts = backend.dispatch_forward(x_c, idx_c, w_c)
    return recv_x, recv_idx, recv_w, handle, recv_counts, None, ()


def _deepep_combine_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
    already_padded: bool = False,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    if dispatcher._noop:
        return x, None, ()

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(dtype=torch.float32).contiguous()
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_x = x_c if already_padded else _pad_for_elastic_wire(backend, x_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": w_c,
                "num_qps": getattr(backend, "num_qps", 0),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(padded_x, **kw)
            return backend._slice(combined_x), event, (x_c, padded_x, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": w_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(x_c, **kw)
            return combined_x, event, (x_c, w_c)

    x_fb = backend._slice(x_c).contiguous() if (already_padded and hasattr(backend, "_slice")) else x_c
    combined_x = backend.combine_forward(x_fb, w_c, handle)
    return combined_x, None, ()


def _deepep_combine_bwd_async(
    dispatcher: Any,
    grad_combined_x: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    if dispatcher._noop:
        return grad_combined_x, None, ()

    g_c = grad_combined_x if grad_combined_x.is_contiguous() else grad_combined_x.contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_g = _pad_for_elastic_wire(backend, g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "num_sms": backend._resolved_num_sms,
                "num_qps": getattr(backend, "num_qps", 0),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, event = buf.dispatch(padded_g, **kw)
            return backend._slice(grad_x), event, (g_c, padded_g)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            kw = {
                "handle": handle,
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, _, event = buf.dispatch(g_c, **kw)
            return grad_x, event, (g_c,)

    grad_x = backend.combine_backward(g_c, handle)
    return grad_x, None, ()


def _deepep_dispatch_bwd_async(
    dispatcher: Any,
    grad_recv_x: torch.Tensor,
    grad_recv_topk_weights: torch.Tensor | None,
    handle: Any,
    *,
    allow_async: bool,
    already_padded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, Any, tuple[Any, ...]]:
    if dispatcher._noop:
        return grad_recv_x, grad_recv_topk_weights, None, ()

    g_c = grad_recv_x if grad_recv_x.is_contiguous() else grad_recv_x.contiguous()
    gw_c = (
        None
        if grad_recv_topk_weights is None
        else (
            grad_recv_topk_weights
            if (grad_recv_topk_weights.dtype == torch.float32 and grad_recv_topk_weights.is_contiguous())
            else grad_recv_topk_weights.to(dtype=torch.float32).contiguous()
        )
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_g = g_c if already_padded else _pad_for_elastic_wire(backend, g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": gw_c,
                "num_qps": getattr(backend, "num_qps", 0),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(padded_g, **kw)
            return backend._slice(grad_x), grad_w, event, (g_c, padded_g, gw_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": gw_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(g_c, **kw)
            return grad_x, grad_w, event, (g_c, gw_c)

    g_fb = backend._slice(g_c).contiguous() if (already_padded and hasattr(backend, "_slice")) else g_c
    grad_x, grad_w = backend.dispatch_backward(g_fb, gw_c, handle)
    return grad_x, grad_w, None, ()


# ---------------------------------------------------------------------------
# Autograd Function 1: Standalone Gateless ReLU^2 SonicMoE (Tier-F / fallback)
# ---------------------------------------------------------------------------


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NULL_CTX = _NullCtx()


def _null_ctx() -> _NullCtx:
    return _NULL_CTX


class _NemotronSonicMoEFunction(torch.autograd.Function):
    """Gateless ``ReLU^2`` expert projections and their backward pass."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs_i32: torch.Tensor,
        output_dtype: torch.dtype,
        may_have_empty: bool,
        empty_experts: tuple[int, ...] | None,
        fp8: tuple[bool, bool],
    ) -> torch.Tensor:
        ctx.fp8 = fp8
        n_sorted = sorted_token_idx.shape[0]
        ctx.output_dtype = output_dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        ctx.weights_dtype = sorted_weights.dtype
        ctx.tokens_dtype = tokens.dtype
        ctx.may_have_empty = may_have_empty
        ctx.empty_experts = empty_experts
        ctx.empty = n_sorted == 0 or tokens.shape[0] == 0

        if ctx.empty:
            ctx.save_for_backward(
                tokens, w1, w2, sorted_weights, sorted_token_idx, inv_map, offs_i32, None, None, None, None
            )
            return torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        tok_c = tokens if tokens.dtype == output_dtype else tokens.to(output_dtype)
        if tok_c.is_cuda and not _tma_row_aligned(tok_c):
            tok_c = tok_c.contiguous()
        _wait_pipelined_expert_params(w1)
        w1_c = w1 if w1.dtype == output_dtype else w1.to(output_dtype)
        w2_c = w2 if w2.dtype == output_dtype else w2.to(output_dtype)
        sw_out = sorted_weights if sorted_weights.dtype == output_dtype else sorted_weights.to(output_dtype)

        caps = get_quack_caps(tok_c.device, output_dtype) if tok_c.is_cuda else _DISABLED_QUACK_CAPS
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32) if caps.gemm_fn is not None else (None, None)
        a_idx_i32 = sorted_token_idx.to(torch.int32) if caps.gemm_fn is not None else None

        with torch.amp.autocast("cuda", enabled=False) if tok_c.is_cuda else _null_ctx():
            u, y_exp = _sonic_expert_fwd(
                tok_c,
                w1_c,
                offs_i32,
                cu_offs,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                a_idx_i32=a_idx_i32,
                w2=w2_c,
                fp8=fp8,
            )
            out = _dispatch_gather_reduce_rows(y_exp, inv_map, sw_out)
            del y_exp

        ctx.save_for_backward(
            tok_c,
            w1_c,
            w2_c,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        flush_deferred_nemotron_dw1()
        need_dx, need_dw1, need_dw2, need_ds = ctx.needs_input_grad[:4]
        (
            tok_c,
            w1_c,
            w2_c,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        ) = ctx.saved_tensors

        if ctx.empty:
            dx = torch.zeros_like(tok_c, dtype=ctx.tokens_dtype) if need_dx else None
            dw1 = torch.zeros(w1_c.shape, device=w1_c.device, dtype=ctx.w1_dtype) if need_dw1 else None
            dw2 = torch.zeros(w2_c.shape, device=w2_c.device, dtype=ctx.w2_dtype) if need_dw2 else None
            ds = torch.zeros_like(sw_out, dtype=ctx.weights_dtype) if need_ds else None
            return dx, dw1, dw2, ds, None, None, None, None, None, None, None

        output_dtype = ctx.output_dtype
        do_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
        if any(s == 0 for s in do_c.stride()) or do_c.stride(-1) != 1 or (do_c.is_cuda and not _tma_row_aligned(do_c)):
            do_c = do_c.contiguous()

        caps = get_quack_caps(do_c.device, output_dtype) if do_c.is_cuda else _DISABLED_QUACK_CAPS
        need_du = need_dx or need_dw1

        with torch.amp.autocast("cuda", enabled=False) if do_c.is_cuda else _null_ctx():
            du, a_weighted, ds_out = _sonic_bwd_da_and_relu2(
                do_c,
                w2_c,
                u,
                sw_out,
                offs_i32,
                cu_offs,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                a_idx_i32=a_idx_i32,
                need_du=need_du,
                need_aw=need_dw2,
                need_ds=need_ds,
                fp8=ctx.fp8[1],
            )

            dw2 = None
            if need_dw2:
                dw2_c = _sonic_varlen_k_dw2(
                    a_weighted,
                    do_c,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    may_have_empty=ctx.may_have_empty,
                    empty_experts=ctx.empty_experts,
                )
                del a_weighted
                dw2 = dw2_c if dw2_c.dtype == ctx.w2_dtype else dw2_c.to(ctx.w2_dtype)

            dw1 = None
            if need_dw1:
                dw1_c = _sonic_varlen_k_dw1(
                    tok_c,
                    du,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    may_have_empty=ctx.may_have_empty,
                    empty_experts=ctx.empty_experts,
                )
                dw1 = dw1_c if dw1_c.dtype == ctx.w1_dtype else dw1_c.to(ctx.w1_dtype)

            dx = None
            if need_dx:
                dx_sorted = _sonic_varlen_m_gemm(
                    du,
                    w1_c.transpose(-2, -1),
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    scratch_slot="dx_sorted",
                    op_kind="dx1",
                    fp8=ctx.fp8[0],
                )
                del du
                dx_c = _dispatch_gather_reduce_rows(dx_sorted, inv_map)
                dx = dx_c if dx_c.dtype == ctx.tokens_dtype else dx_c.to(ctx.tokens_dtype)

            ds = None
            if need_ds:
                ds = ds_out if ds_out.dtype == ctx.weights_dtype else ds_out.to(ctx.weights_dtype)

        return dx, dw1, dw2, ds, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Autograd Function 2: 4/4 Shared-Expert Split-Sandwich DeepEP Overlap
# ---------------------------------------------------------------------------


def _shared_mlp_half_fwd(
    x_half: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    y_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward half of dense ``NemotronHMLP`` (``ReLU^2``, biasless), returning ``(u_half, y_half)`` and freeing
    ``a_half`` immediately. When ``y_out`` is provided, writes directly into ``y_out`` to eliminate merge allocs."""
    u = torch.mm(x_half, w_up.t())
    a = fused_relu2_fwd(u)
    if y_out is not None:
        torch.mm(a, w_down.t(), out=y_out)
        y = y_out
    else:
        y = torch.mm(a, w_down.t())
    del a
    return u, y


def _shared_mlp_half_bwd(
    dy_half: torch.Tensor,
    x_half: torch.Tensor,
    u_half: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    need_dx: bool,
    need_dw_up: bool,
    need_dw_down: bool,
    dw_up_acc: torch.Tensor | None = None,
    dw_down_acc: torch.Tensor | None = None,
    dx_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Backward half of dense ``NemotronHMLP`` (``ReLU^2``, biasless), accumulating weight gradients in-place when
    ``dw_up_acc`` / ``dw_down_acc`` are provided and reusing arena scratch slabs for strictly transient buffers."""
    need_du = need_dx or need_dw_up
    if need_du:
        da = _MOE_SCRATCH_ARENA.alloc_2d(
            "shared_da", dy_half.shape[0], w_down.shape[1], device=dy_half.device, dtype=dy_half.dtype
        )
        torch.mm(dy_half, w_down, out=da)
    else:
        da = None
    du, a = _shared_relu2_bwd_fused(u_half, da, need_du=need_du, need_a=need_dw_down, use_arena=True)
    del da

    dw_down = dw_down_acc
    if need_dw_down and a is not None:
        if dw_down is None:
            dw_down = torch.mm(dy_half.t(), a)
        else:
            torch.addmm(dw_down, dy_half.t(), a, beta=1.0, alpha=1.0, out=dw_down)
    del a

    dw_up = dw_up_acc
    if need_dw_up and du is not None:
        if dw_up is None:
            dw_up = torch.mm(du.t(), x_half)
        else:
            torch.addmm(dw_up, du.t(), x_half, beta=1.0, alpha=1.0, out=dw_up)

    if need_dx and du is not None:
        if dx_out is not None:
            torch.mm(du, w_up, out=dx_out)
            dx = dx_out
        else:
            dx = torch.mm(du, w_up)
    else:
        dx = None
    return dx, dw_up, dw_down


class _NemotronSplitSandwichMoEFunction(torch.autograd.Function):
    """Unified single-node autograd function hiding ALL 4/4 DeepEP collectives behind the token-split dense
    ``shared_experts`` branch using ONLY ``default_stream`` + DeepEP's ``comm_stream`` (zero 3rd stream):

    - Forward:
        1. ``comm_stream``: ``dispatch_async``    || ``default_stream``: ``shared[:T0]``
        2. ``default_stream``: ``SonicMoE_fwd``
        3. ``comm_stream``: ``combine_async``     || ``default_stream``: ``shared[T0:]``
    - Backward (deterministic single-node order — zero NCCL DP grad-sync hook deadlock):
        1. ``comm_stream``: ``combine_bwd_async`` || ``default_stream``: ``shared_bwd[T0:]``
        2. ``default_stream``: ``SonicMoE_bwd_dX + ds``
        3. ``comm_stream``: ``dispatch_bwd_async``|| ``default_stream``: ``SonicMoE_dW2 + dW1 + shared_bwd[:T0]``
    """

    @staticmethod
    def forward(
        ctx,
        normed_flat: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_exp: torch.Tensor,
        w2_exp: torch.Tensor,
        w_shared_up: torch.Tensor,
        w_shared_down: torch.Tensor,
        dispatcher: Any,
        num_local_experts: int,
        ep_size: int,
        output_dtype: torch.dtype,
        allow_async: bool,
        defer_dw1: bool,
        fp8_window: tuple[bool, bool],
    ) -> torch.Tensor:
        x_flat = normed_flat if normed_flat.is_contiguous() else normed_flat.contiguous()
        x_c = x_flat if x_flat.dtype == output_dtype else x_flat.to(output_dtype)
        # If expert weights need a dtype cast, fence any pipelined AdamW update before reading them; otherwise
        # defer the fence until right before _sonic_expert_fwd so AdamW overlaps with dispatch + shared[:T0]!
        fenced_pipe = False
        if w1_exp.dtype != output_dtype or w2_exp.dtype != output_dtype:
            _wait_pipelined_expert_params(w1_exp)
            fenced_pipe = True
        w1_c = w1_exp if w1_exp.dtype == output_dtype else w1_exp.to(output_dtype)
        w2_c = w2_exp if w2_exp.dtype == output_dtype else w2_exp.to(output_dtype)
        wsu_c = w_shared_up if w_shared_up.dtype == output_dtype else w_shared_up.to(output_dtype)
        wsd_c = w_shared_down if w_shared_down.dtype == output_dtype else w_shared_down.to(output_dtype)

        n_tok = x_c.shape[0]
        t0 = n_tok // 2
        x0 = x_c[:t0]
        x1 = x_c[t0:]

        ctx.dispatcher = dispatcher
        ctx.num_local_experts = num_local_experts
        ctx.ep_size = ep_size
        ctx.output_dtype = output_dtype
        ctx.allow_async = allow_async
        ctx.defer_dw1 = bool(defer_dw1)
        ctx.w1_param = w1_exp if defer_dw1 else None
        ctx.x_dtype = normed_flat.dtype
        ctx.w_dtype = topk_weights.dtype
        ctx.w1_dtype = w1_exp.dtype
        ctx.w2_dtype = w2_exp.dtype
        ctx.wsu_dtype = w_shared_up.dtype
        ctx.wsd_dtype = w_shared_down.dtype
        ctx.t0 = t0

        with torch.amp.autocast("cuda", enabled=False) if x_c.is_cuda else _null_ctx():
            # Pre-allocate unified shared-expert output buffer on default_stream so both halves write directly into
            # out[:t0] / out[t0:] and merge with combined_x via a single in-place add_ (zero extra [T, H] alloc).
            out = torch.empty_like(x_c)
            su0_holder: list[torch.Tensor] = []

            def _launch_shared_first_half() -> None:
                su0_local, _ = _shared_mlp_half_fwd(x0, wsu_c, wsd_c, y_out=out[:t0])
                su0_holder.append(su0_local)

            # Dispatch and the first half of the shared experts run on separate streams.
            recv_x, recv_idx, recv_w, handle, recv_counts, disp_evt, _keep_d = _deepep_dispatch_async(
                dispatcher,
                x_c,
                topk_indices,
                topk_weights,
                allow_async=allow_async,
                on_captured=_launch_shared_first_half,
            )
            if su0_holder:
                su0 = su0_holder[0]
            else:
                su0, _ = _shared_mlp_half_fwd(x0, wsu_c, wsd_c, y_out=out[:t0])
            if isinstance(recv_counts, _DeferredReceiveCounts):
                recv_x, recv_idx, recv_w, recv_counts = _resolve_deferred_receive_rows(
                    recv_x, recv_idx, recv_w, recv_counts
                )
            else:
                _wait_deepep_event(disp_evt)
                _record_on_current_stream(recv_x, recv_idx, recv_w)
            del _keep_d

            if ep_size > 1:
                if recv_counts is None or len(recv_counts) != num_local_experts:
                    raise RuntimeError(
                        f"Split-Sandwich SonicMoE at ep_size={ep_size} needs {num_local_experts} per-local-expert "
                        f"receive counts, got {recv_counts!r}."
                    )
                counts: tuple[int, ...] | None = recv_counts
                empty_experts: tuple[int, ...] | None = tuple(e for e, c in enumerate(recv_counts) if c == 0)
                may_have_empty = len(empty_experts) > 0
            else:
                counts = None
                empty_experts = None
                may_have_empty = True

            # Preserve exact _CountingSort backward (dest gather) under a tiny isolated autograd leaf so backward
            # scatters ds back to recv_w's exact top_k layout with zero edits to sensitive moe_route_sort.py.
            # Note: autograd.Function.forward always runs inside no_grad(), so gate on topk_weights.requires_grad.
            if topk_weights.requires_grad:
                with (
                    torch.inference_mode(False),
                    torch.enable_grad(),
                    torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
                ):
                    recv_w_leaf: torch.Tensor | None = recv_w.detach().requires_grad_(True)
                    sorted_token_idx, sorted_weights_graph, _sorted_e, offs_i32, inv_map = (
                        _dispatch_sort_routing_by_expert(recv_idx, recv_w_leaf, num_local_experts, counts)
                    )
            else:
                recv_w_leaf = None
                sorted_token_idx, sorted_weights_graph, _sorted_e, offs_i32, inv_map = (
                    _dispatch_sort_routing_by_expert(recv_idx, recv_w, num_local_experts, counts)
                )

            n_sorted = sorted_token_idx.shape[0]
            is_empty = n_sorted == 0 or recv_x.shape[0] == 0
            ctx.handle = handle
            ctx.may_have_empty = may_have_empty
            ctx.empty_experts = empty_experts
            ctx.empty = is_empty
            # Dispatch already resolved the staged prefix for sort and compaction.
            ctx.fp8 = resolve_fp8_projections(recv_x, w1_c.shape[-1], counts, fp8_window)
            ctx.recv_w_leaf = recv_w_leaf
            ctx.sorted_weights_graph = sorted_weights_graph

            padded_hidden = _elastic_async_padded_hidden(dispatcher, allow_async)
            ctx.padded_hidden = padded_hidden

            if is_empty:
                if not fenced_pipe:
                    _wait_pipelined_expert_params(w1_exp)
                tok_c = recv_x
                sw_det = sorted_weights_graph.detach()
                sw_out = sw_det if sw_det.dtype == output_dtype else sw_det.to(output_dtype)
                u_exp = recv_x.new_empty((0, w1_c.shape[2]))
                cu_offs = None
                lpt_perm = None
                a_idx_i32 = None
                exp_cols = padded_hidden if padded_hidden is not None else recv_x.shape[1]
                expert_out = torch.zeros((recv_x.shape[0], exp_cols), device=recv_x.device, dtype=output_dtype)
            else:
                tok_c = recv_x if recv_x.dtype == output_dtype else recv_x.to(output_dtype)
                if tok_c.is_cuda and not _tma_row_aligned(tok_c):
                    tok_c = tok_c.contiguous()
                sw_det = sorted_weights_graph.detach()
                sw_out = sw_det if sw_det.dtype == output_dtype else sw_det.to(output_dtype)
                caps = get_quack_caps(tok_c.device, output_dtype) if tok_c.is_cuda else _DISABLED_QUACK_CAPS
                cu_offs, lpt_perm = (
                    _build_cu_and_lpt_fast(offs_i32, counts) if caps.gemm_fn is not None else (None, None)
                )
                a_idx_i32 = (
                    (sorted_token_idx if sorted_token_idx.dtype == torch.int32 else sorted_token_idx.to(torch.int32))
                    if caps.gemm_fn is not None
                    else None
                )
                if not fenced_pipe:
                    _wait_pipelined_expert_params(w1_exp)
                u_exp, y_exp = _sonic_expert_fwd(
                    tok_c,
                    w1_c,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    w2=w2_c,
                    fp8=ctx.fp8,
                )
                expert_out = _gather_reduce_rows_padded(y_exp, inv_map, sw_out, padded_hidden=padded_hidden)
                del y_exp

            # Window 2: DeepEP combine_async (22 SMs) || shared_experts[T0:] (110 SMs).
            combined_x, comb_evt, _keep_c = _deepep_combine_async(
                dispatcher,
                expert_out,
                recv_w,
                handle,
                allow_async=allow_async,
                already_padded=padded_hidden is not None,
            )
            su1, _ = _shared_mlp_half_fwd(x1, wsu_c, wsd_c, y_out=out[t0:])
            _wait_deepep_event(comb_evt)
            _record_on_current_stream(combined_x)
            del _keep_c, expert_out

            # Merge into the default_stream output tensor in one kernel so comm_stream's combined_x frees immediately.
            out.add_(combined_x)
            del combined_x

        ctx.save_for_backward(
            x_c,
            tok_c,
            w1_exp,
            w2_exp,
            w_shared_up,
            w_shared_down,
            su0,
            su1,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u_exp,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        )
        return out if out.dtype == normed_flat.dtype else out.to(normed_flat.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_dtw = ctx.needs_input_grad[2]
        need_dw1 = ctx.needs_input_grad[3]
        need_dw2 = ctx.needs_input_grad[4]
        need_dwsu = ctx.needs_input_grad[5]
        need_dwsd = ctx.needs_input_grad[6]

        (
            x_c,
            tok_c,
            w1_exp,
            w2_exp,
            w_shared_up,
            w_shared_down,
            su0,
            su1,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u_exp,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        ) = ctx.saved_tensors
        recv_w_leaf = ctx.recv_w_leaf
        sorted_weights_graph = ctx.sorted_weights_graph
        ctx.recv_w_leaf = None
        ctx.sorted_weights_graph = None

        output_dtype = ctx.output_dtype
        w1_c = w1_exp if w1_exp.dtype == output_dtype else w1_exp.to(output_dtype)
        w2_c = w2_exp if w2_exp.dtype == output_dtype else w2_exp.to(output_dtype)
        wsu_c = w_shared_up if w_shared_up.dtype == output_dtype else w_shared_up.to(output_dtype)
        wsd_c = w_shared_down if w_shared_down.dtype == output_dtype else w_shared_down.to(output_dtype)
        do_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
        if any(s == 0 for s in do_c.stride()) or not do_c.is_contiguous():
            do_c = do_c.contiguous()

        t0 = ctx.t0
        x0, x1 = x_c[:t0], x_c[t0:]
        do0, do1 = do_c[:t0], do_c[t0:]
        allow_async = ctx.allow_async
        dispatcher = ctx.dispatcher
        handle = ctx.handle

        with torch.amp.autocast("cuda", enabled=False) if do_c.is_cuda else _null_ctx():
            dx_s_buf = torch.empty_like(x_c) if need_dx else None
            # Window 3: DeepEP combine_bwd_async (22 SMs) || deferred dW1(L+1) + shared_experts_bwd[T0:] (110 SMs).
            d_expert_out, cb_evt, _keep_cb = _deepep_combine_bwd_async(
                dispatcher, do_c, handle, allow_async=allow_async
            )
            # Execute prior layer's deferred dW1 concurrently with combine_bwd_async BEFORE Layer L touches arena["du"].
            flush_deferred_nemotron_dw1()
            _, dwsu_acc, dwsd_acc = _shared_mlp_half_bwd(
                do1,
                x1,
                su1,
                wsu_c,
                wsd_c,
                need_dx=need_dx,
                need_dw_up=need_dwsu,
                need_dw_down=need_dwsd,
                dx_out=dx_s_buf[t0:] if dx_s_buf is not None else None,
            )
            _wait_deepep_event(cb_evt)
            _record_on_current_stream(d_expert_out)
            del _keep_cb

            # SonicMoE dX + ds phase (produces d_recv_x and d_recv_w so dispatch_bwd_async launches immediately!).
            need_du = need_dx or need_dw1
            padded_hidden = ctx.padded_hidden
            if ctx.empty:
                d_cols = padded_hidden if padded_hidden is not None else tok_c.shape[1]
                d_recv_x = torch.zeros((tok_c.shape[0], d_cols), device=tok_c.device, dtype=output_dtype)
                d_recv_w = torch.zeros_like(recv_w_leaf) if (need_dtw and recv_w_leaf is not None) else None
                du = None
                a_weighted = None
                d_exp_c = d_expert_out
            else:
                d_exp_c = d_expert_out if d_expert_out.dtype == output_dtype else d_expert_out.to(output_dtype)
                if d_exp_c.stride(-1) != 1 or (d_exp_c.is_cuda and not _tma_row_aligned(d_exp_c)):
                    d_exp_c = d_exp_c.contiguous()
                caps = get_quack_caps(d_exp_c.device, output_dtype) if d_exp_c.is_cuda else _DISABLED_QUACK_CAPS
                du, a_weighted, ds_sorted = _sonic_bwd_da_and_relu2(
                    d_exp_c,
                    w2_c,
                    u_exp,
                    sw_out,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    need_du=need_du,
                    need_aw=need_dw2,
                    need_ds=need_dtw,
                    ds_dtype=sorted_weights_graph.dtype,
                    fp8=ctx.fp8[1],
                )

                if need_dx and du is not None:
                    dx_sorted = _sonic_varlen_m_gemm(
                        du,
                        w1_c.transpose(-2, -1),
                        offs_i32,
                        cu_offs,
                        lpt_perm,
                        caps,
                        scratch_slot="dx_sorted",
                        op_kind="dx1",
                        fp8=ctx.fp8[0],
                    )
                    d_recv_x = _gather_reduce_rows_padded(dx_sorted, inv_map, padded_hidden=padded_hidden)
                    del dx_sorted
                else:
                    d_cols = padded_hidden if padded_hidden is not None else tok_c.shape[1]
                    d_recv_x = torch.zeros((tok_c.shape[0], d_cols), device=tok_c.device, dtype=output_dtype)

                d_recv_w = None
                if need_dtw and ds_sorted is not None:
                    ds_grad = (
                        ds_sorted
                        if ds_sorted.dtype == sorted_weights_graph.dtype
                        else ds_sorted.to(sorted_weights_graph.dtype)
                    )
                    with torch.enable_grad():
                        (d_recv_w,) = torch.autograd.grad(
                            sorted_weights_graph,
                            (recv_w_leaf,),
                            ds_grad,
                        )

            # Window 4: DeepEP dispatch_bwd_async (22 SMs) || deferred dW2 + dW1 + shared_experts_bwd[:T0] (110 SMs)!
            dx_routed, d_topk_weights, db_evt, _keep_db = _deepep_dispatch_bwd_async(
                dispatcher,
                d_recv_x,
                d_recv_w,
                handle,
                allow_async=allow_async,
                already_padded=padded_hidden is not None,
            )

            dw2: torch.Tensor | None = None
            dw1: torch.Tensor | None = None
            if ctx.empty:
                if need_dw2:
                    dw2 = torch.zeros(w2_c.shape, device=w2_c.device, dtype=ctx.w2_dtype)
                if need_dw1:
                    dw1 = torch.zeros(w1_c.shape, device=w1_c.device, dtype=ctx.w1_dtype)
            else:
                if need_dw2 and a_weighted is not None:
                    dw2_c = _sonic_varlen_k_dw2(
                        a_weighted,
                        d_exp_c,
                        offs_i32,
                        cu_offs,
                        lpt_perm,
                        caps,
                        sorted_token_idx=sorted_token_idx,
                        a_idx_i32=a_idx_i32,
                        may_have_empty=ctx.may_have_empty,
                        empty_experts=ctx.empty_experts,
                    )
                    del a_weighted
                    dw2 = dw2_c if dw2_c.dtype == ctx.w2_dtype else dw2_c.to(ctx.w2_dtype)
                if need_dw1 and du is not None:
                    w1_param = getattr(ctx, "w1_param", None)
                    ctx.w1_param = None
                    can_defer_now = (
                        bool(getattr(ctx, "defer_dw1", False))
                        and nemotron_defer_dw1_enabled()
                        and allow_async
                        and ctx.ep_size > 1
                        and isinstance(w1_param, torch.nn.Parameter)
                        and w1_param.requires_grad
                        and not (hasattr(w1_param, "_local_tensor") or type(w1_param).__name__ == "DTensor")
                        and not getattr(w1_param, "_backward_hooks", None)
                        and not getattr(w1_param, "_post_accumulate_grad_hooks", None)
                        and getattr(_deferred_dw1_tls, "pending", None) is None
                    )
                    if can_defer_now:
                        # Defer dW1(L) into Layer L-1's combine_bwd Window 3; queue_callback guarantees Layer 0 flushes.
                        _w1_ref = w1_param
                        _tok_ref = tok_c
                        _du_ref = du
                        _offs_ref = offs_i32
                        _cu_ref = cu_offs
                        _lpt_ref = lpt_perm
                        _caps_ref = caps
                        _idx_ref = sorted_token_idx
                        _aidx_ref = a_idx_i32
                        _mhe_ref = ctx.may_have_empty
                        _emp_ref = ctx.empty_experts
                        _w1_dt = ctx.w1_dtype

                        def _run_deferred_dw1() -> None:
                            with (
                                torch.no_grad(),
                                torch.amp.autocast("cuda", enabled=False) if _du_ref.is_cuda else _null_ctx(),
                            ):
                                dw1_c = _sonic_varlen_k_dw1(
                                    _tok_ref,
                                    _du_ref,
                                    _offs_ref,
                                    _cu_ref,
                                    _lpt_ref,
                                    _caps_ref,
                                    sorted_token_idx=_idx_ref,
                                    a_idx_i32=_aidx_ref,
                                    may_have_empty=_mhe_ref,
                                    empty_experts=_emp_ref,
                                )
                                dw1_t = dw1_c if dw1_c.dtype == _w1_dt else dw1_c.to(_w1_dt)
                                if _w1_ref.grad is None:
                                    _w1_ref.grad = dw1_t
                                else:
                                    _w1_ref.grad.add_(dw1_t)

                        _deferred_dw1_tls.pending = _run_deferred_dw1
                        try:
                            torch.autograd.Variable._execution_engine.queue_callback(flush_deferred_nemotron_dw1)
                        except Exception:
                            # If no active backward execution engine, run immediately.
                            flush_deferred_nemotron_dw1()
                        dw1 = None
                    else:
                        dw1_c = _sonic_varlen_k_dw1(
                            tok_c,
                            du,
                            offs_i32,
                            cu_offs,
                            lpt_perm,
                            caps,
                            sorted_token_idx=sorted_token_idx,
                            a_idx_i32=a_idx_i32,
                            may_have_empty=ctx.may_have_empty,
                            empty_experts=ctx.empty_experts,
                        )
                        del du
                        dw1 = dw1_c if dw1_c.dtype == ctx.w1_dtype else dw1_c.to(ctx.w1_dtype)

            _, dwsu_c, dwsd_c = _shared_mlp_half_bwd(
                do0,
                x0,
                su0,
                wsu_c,
                wsd_c,
                need_dx=need_dx,
                need_dw_up=need_dwsu,
                need_dw_down=need_dwsd,
                dw_up_acc=dwsu_acc,
                dw_down_acc=dwsd_acc,
                dx_out=dx_s_buf[:t0] if dx_s_buf is not None else None,
            )

            _wait_deepep_event(db_evt)
            _record_on_current_stream(dx_routed, d_topk_weights)
            del _keep_db

            dx_out: torch.Tensor | None = None
            if need_dx and dx_s_buf is not None:
                dx_s_buf.add_(dx_routed)
                dx_out = dx_s_buf if dx_s_buf.dtype == ctx.x_dtype else dx_s_buf.to(ctx.x_dtype)

            dtw_out = (
                (d_topk_weights if d_topk_weights.dtype == ctx.w_dtype else d_topk_weights.to(ctx.w_dtype))
                if (need_dtw and d_topk_weights is not None)
                else None
            )
            dwsu_out = (
                (dwsu_c if dwsu_c.dtype == ctx.wsu_dtype else dwsu_c.to(ctx.wsu_dtype))
                if (need_dwsu and dwsu_c is not None)
                else None
            )
            dwsd_out = (
                (dwsd_c if dwsd_c.dtype == ctx.wsd_dtype else dwsd_c.to(ctx.wsd_dtype))
                if (need_dwsd and dwsd_c is not None)
                else None
            )

        return dx_out, None, dtw_out, dw1, dw2, dwsu_out, dwsd_out, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Public entry points & warmup
# ---------------------------------------------------------------------------


def nemotron_sonic_moe_grouped(
    tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None,
    ep_size: int = 1,
    fp8_window: tuple[bool, bool] = (False, False),
) -> torch.Tensor:
    """Run grouped gateless ``ReLU^2`` experts without active expert LoRA."""
    if ep_size > 1:
        if recv_counts is None or len(recv_counts) != num_local_experts:
            raise RuntimeError(
                f"nemotron_sonic_moe_grouped at ep_size={ep_size} needs {num_local_experts} per-local-expert "
                f"receive counts, got {recv_counts!r}."
            )
        counts: tuple[int, ...] | None = recv_counts
        empty_experts: tuple[int, ...] | None = tuple(e for e, c in enumerate(recv_counts) if c == 0)
        may_have_empty = len(empty_experts) > 0
    else:
        counts = None
        empty_experts = None
        may_have_empty = True

    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs_i32, inv_map = _dispatch_sort_routing_by_expert(
        experts, weights, num_local_experts, counts
    )
    return _NemotronSonicMoEFunction.apply(
        tokens,
        w1,
        w2,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        offs_i32,
        output_dtype,
        may_have_empty,
        empty_experts,
        resolve_fp8_projections(tokens, w1.shape[-1], counts, fp8_window)
        if output_dtype == torch.bfloat16
        else (False, False),
    )


def nemotron_split_sandwich_moe_forward(
    normed_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_exp: torch.Tensor,
    w2_exp: torch.Tensor,
    w_shared_up: torch.Tensor,
    w_shared_down: torch.Tensor,
    dispatcher: Any,
    num_local_experts: int,
    ep_size: int,
    output_dtype: torch.dtype,
    *,
    allow_async: bool = True,
    defer_dw1: bool = False,
    fp8_window: tuple[bool, bool] = (False, False),
) -> torch.Tensor:
    """4/4 Shared-Expert Split-Sandwich DeepEP + SonicMoE forward/backward (0 sensitive paths, zero 3rd stream)."""
    return _NemotronSplitSandwichMoEFunction.apply(
        normed_flat,
        topk_indices,
        topk_weights,
        w1_exp,
        w2_exp,
        w_shared_up,
        w_shared_down,
        dispatcher,
        num_local_experts,
        ep_size,
        output_dtype,
        allow_async,
        defer_dw1,
        fp8_window,
    )


def warm_nemotron_sonic_moe_kernels(
    device: torch.device,
    *,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    top_k: int,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Probe Hopper SM90 2-WG QuACK configs + fused epilogues and compile both ``_nemotron_sonic_relu2_bwd_kernel``
    and ``_shared_relu2_bwd_kernel`` rank-locally before step 1 so no collective peer stalls on JIT compilation."""
    if device.type != "cuda" or not torch.cuda.is_available() or dtype not in SONIC_MOE_DTYPES:
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.amp.autocast("cuda", enabled=False),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        warm_sm90_fp8_moe(device, dtype, hidden_dim, inter_dim)
        get_quack_caps(device, dtype)
        if triton is not None and tl is not None and inter_dim > 0:
            n_rows = max(1, min(num_experts * 2, 32))
            u = torch.zeros((n_rows, inter_dim), device=device, dtype=dtype)
            da = torch.zeros((n_rows, inter_dim), device=device, dtype=dtype)
            w = torch.zeros((n_rows,), device=device, dtype=dtype)
            for need_du, need_aw, need_ds in (
                (True, True, True),
                (True, True, False),
                (True, False, True),
                (False, True, True),
            ):
                _sonic_relu2_bwd_fused(u, da, w, need_du=need_du, need_aw=need_aw, need_ds=need_ds, use_arena=False)
            for need_du, need_a in ((True, True), (True, False), (False, True)):
                _shared_relu2_bwd_fused(u, da, need_du=need_du, need_a=need_a)
            if hidden_dim > 0 and top_k > 0:
                padded_w = ((hidden_dim + 255) // 256) * 256
                if padded_w > hidden_dim:
                    src_w = torch.zeros((max(2, top_k), hidden_dim), device=device, dtype=dtype)
                    inv_w = torch.zeros((2, top_k), device=device, dtype=torch.long)
                    wt_w = torch.zeros((src_w.shape[0],), device=device, dtype=dtype)
                    _gather_reduce_rows_padded(src_w, inv_w, wt_w, padded_hidden=padded_w)
                    _gather_reduce_rows_padded(src_w, inv_w, None, padded_hidden=padded_w)
                    _pad_hidden_zero_tail(src_w, padded_w)
        if num_experts > 0 and hidden_dim > 0 and inter_dim > 0 and top_k > 0:
            n_tok = max(2, num_experts)
            hidden_w = QUACK_MIN_GEMM_DIM if hidden_dim >= QUACK_MIN_GEMM_DIM else hidden_dim
            inter_w = QUACK_MIN_GEMM_DIM if inter_dim >= QUACK_MIN_GEMM_DIM else inter_dim
            tokens = torch.zeros((n_tok, hidden_w), device=device, dtype=dtype, requires_grad=True)
            w1 = torch.zeros((num_experts, hidden_w, inter_w), device=device, dtype=dtype, requires_grad=True)
            w2 = torch.zeros((num_experts, inter_w, hidden_w), device=device, dtype=dtype, requires_grad=True)
            experts = (torch.arange(n_tok * top_k, device=device, dtype=torch.long) % num_experts).view(n_tok, top_k)
            weights = torch.zeros((n_tok, top_k), device=device, dtype=torch.float32, requires_grad=True)
            out = nemotron_sonic_moe_grouped(
                tokens, w1, w2, experts, weights, num_experts, dtype, recv_counts=None, ep_size=1
            )
            torch.autograd.grad(out, (tokens, w1, w2, weights), torch.zeros_like(out))
    torch.cuda.synchronize(device)
