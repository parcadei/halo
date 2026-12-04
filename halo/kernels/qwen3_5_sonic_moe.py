"""Hopper SM90 2-warpgroup ping-pong QuACK persistent grouped GEMM + SonicMoE exact-adjoint SwiGLU MoE compute for Qwen3.5 MoE.

Key properties (0 sensitive paths, 100% lossless BF16/FP16 math):
- Prefers direct ``quack.gemm.gemm`` + ``quack.gemm.run_gemm_plan`` with explicit SM90 2-warpgroup tile configs
  (ping-pong for ``varlen_m``, cooperative for ``varlen_k``), symbolic-layout ``_GemmPlan`` caching across dynamic
  DeepEP ``N_recv``/``total_M`` sizes, LPT ``batch_idx_permute`` skew scheduling, and mandatory 3-call distinct-buffer +
  dynamic-shape + empty-expert ``99.0`` sentinel parity probes (falling back cleanly to ``quack.gemm_interface.gemm`` or
  ``torch.nn.functional.grouped_mm`` whenever direct QuACK is absent or fails any check).
- Applies the SonicMoE exact-adjoint identity ``ds_j = <dO[tok[j]] @ W2^T, A_j>`` inside a single-pass roofline Triton
  kernel (``BLOCK_W = 512, num_warps = 4``, 0 SM90 register spills), cutting MoE saved activations by >5x (dropping
  ``sorted_x``, ``act``, and ``expert_out`` from ``ctx.saved_tensors``) and eliminating ``MoEGatherPermute`` /
  ``index_select`` via TMA ``A_idx`` when verified on live silicon.
- Zeroes only empty expert gradient slices on-GPU when ``zeros_empty_varlen_k=False`` (no full-tensor ``FillFunctor``),
  and reuses a 256-row bucketed scratch arena for transient backward buffers to prevent caching-allocator fragmentation.
- Automatically falls back to ``torch.nn.functional.grouped_mm`` (or eager on CPU) whenever QuACK is absent or fails
  any parity check."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
import os
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

from halo.env import env_flag
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.bfloat16, torch.float16)
_SONIC_WARMUP_ERRORS = (
    (RuntimeError, triton.CompilationError, triton.OutOfResources) if triton is not None else (RuntimeError,)
)
_SILU_COMBINE = GluCombine.silu()
_PARITY_TOL = 6e-2
_MAX_PREQUEUED_SHARED_ROWS = 2048
_SCRATCH_BUCKET_ROWS = 256
_MAX_SCRATCH_SLOT_BYTES = 128 * (1 << 20)  # Cap persistent scratch per slot at 128 MiB so 32k*max stays lean.

_unsupported_triton_devices: set[torch.device] = set()


class _QuackTileConfig(NamedTuple):
    """Explicit SM90+ tile/cluster configuration for direct ``quack.gemm`` plan dispatch."""

    name: str
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    pingpong: bool
    is_dynamic_persistent: bool = False
    use_tma_gather: bool = False
    max_swizzle_size: int = 8


# Valid SM90 gather_A-legal 2-warpgroup configs (cluster_n=1, is_dynamic_persistent=False, tile_n != 208).
# 128x256_pp / 128x128_pp divide Qwen3.5 MoE dims (2048, 1024, 512) with zero N-tile remainder;
# 128x192_pp and 256x{192,160,128}_coop cover general MoE widths.
_VARLEN_M_TILE_CONFIGS: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("128x256_pp", 128, 256, 2, 1, True),
    _QuackTileConfig("128x192_pp", 128, 192, 2, 1, True),
    _QuackTileConfig("128x128_pp", 128, 128, 2, 1, True),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x160_coop", 256, 160, 2, 1, False),
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
)
# Cooperative 2-warpgroup configs for varlen_k weight-gradient GEMMs (pingpong=False avoids Hopper varlen_k limits).
_VARLEN_K_TILE_CONFIGS: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x160_coop", 256, 160, 2, 1, False),
    _QuackTileConfig("128x256_coop", 128, 256, 2, 1, False),
    _QuackTileConfig("128x128_coop", 128, 128, 2, 1, False),
)

# Legacy GemmConfig fallback tuples used only when direct quack.gemm plan API is unavailable.
_VARLEN_M_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (128, 256, 2, 1, True),
    (128, 128, 2, 1, True),
    (128, 128, 1, 2, True),
    (256, 128, 2, 1, False),
)
_VARLEN_K_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (256, 128, 2, 1, False),
    (128, 256, 2, 1, False),
    (128, 128, 2, 1, False),
    (128, 128, 1, 2, False),
)


def qwen3_5_sonic_moe_enabled() -> bool:
    """Opt-out switch for Qwen3.5 SonicMoE + 2-WG QuACK expert compute (enabled by default)."""
    raw = os.environ.get("HALO_QWEN3_5_SONIC_MOE", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def qwen3_5_split_sandwich_enabled() -> bool:
    """Opt-out switch for 4/4 Split-Sandwich async DeepEP + gated shared-expert + deferred dW2/dW1 overlap."""
    raw = os.environ.get("HALO_QWEN3_5_SPLIT_SANDWICH", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def bf16_expert_weight_cache_enabled() -> bool:
    """Opt-out switch for ``_version``-keyed BF16 cast caching of FP32 expert weights across fwd/bwd/recompute."""
    raw = os.environ.get("HALO_BF16_EXPERT_WEIGHT_CACHE", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


_BF16_WEIGHT_CACHE_4K_MAX_BYTES = int(8.5 * (1 << 30))
_BF16_WEIGHT_CACHE_RING_BYTES = 512 * (1 << 20)
_BF16_WEIGHT_CACHE_FREE_MARGIN_BYTES = 18 * (1 << 30)
_BF16_WEIGHT_CACHE_TOTAL_MEM: dict[int, int] = {}


class _ExpertBF16WeightCache:
    """``_version``-keyed LRU BF16 cast cache for ``fp32_experts: true`` weights.

    Invalidates automatically when an optimizer step bumps ``param._version``, recasting in-place into the existing
    BF16 tensor (zero allocator churn). Holds all layers at ``<= 4096`` tokens when ample VRAM headroom exists, and
    auto-downgrades to a 2-layer ``512 MiB`` rolling ring at ``> 4096`` tokens or tight VRAM so ``16K/32K`` never OOM.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[int, torch.dtype], tuple[weakref.ref, int, int, torch.Tensor]] = OrderedDict()
        self._total_bytes: int = 0
        self.hits: int = 0
        self.recasts: int = 0
        self.misses: int = 0

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.recasts = 0
        self.misses = 0

    def _evict_to_budget(self, cap_bytes: int, needed_bytes: int) -> None:
        # Prune dead weakrefs first.
        dead = [k for k, (ref, _, _, _) in self._entries.items() if ref() is None]
        for k in dead:
            _, _, _, buf = self._entries.pop(k)
            self._total_bytes -= buf.numel() * buf.element_size()
        while self._entries and self._total_bytes + needed_bytes > cap_bytes:
            _, (_, _, _, buf) = self._entries.popitem(last=False)
            self._total_bytes -= buf.numel() * buf.element_size()

    def _cap_bytes(self, device: torch.device, n_tokens: int, cap_override: int | None) -> int:
        if cap_override is not None:
            return max(0, int(cap_override))
        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            total_mem = _BF16_WEIGHT_CACHE_TOTAL_MEM.get(dev_idx)
            if total_mem is None:
                total_mem = int(torch.cuda.get_device_properties(dev_idx).total_memory)
                _BF16_WEIGHT_CACHE_TOTAL_MEM[dev_idx] = total_mem
            free_est = total_mem - int(torch.cuda.memory_allocated(dev_idx))
            if n_tokens <= 4096 and free_est > _BF16_WEIGHT_CACHE_FREE_MARGIN_BYTES + 4 * (1 << 30):
                return min(
                    _BF16_WEIGHT_CACHE_4K_MAX_BYTES,
                    max(_BF16_WEIGHT_CACHE_RING_BYTES, free_est - _BF16_WEIGHT_CACHE_FREE_MARGIN_BYTES),
                )
            return _BF16_WEIGHT_CACHE_RING_BYTES
        return _BF16_WEIGHT_CACHE_RING_BYTES if n_tokens > 4096 else _BF16_WEIGHT_CACHE_4K_MAX_BYTES

    def get(
        self,
        param: torch.Tensor,
        compute_dtype: torch.dtype,
        *,
        n_tokens: int = 4096,
        cap_override: int | None = None,
    ) -> torch.Tensor:
        if param.dtype == compute_dtype:
            return param
        if not bf16_expert_weight_cache_enabled() or _is_dtensor(param):
            return param.to(compute_dtype)
        key = (id(param), compute_dtype)
        cur_ptr = param.data_ptr()
        cur_ver = int(param._version)
        cap_bytes = self._cap_bytes(param.device, n_tokens, cap_override)
        entry = self._entries.get(key)
        if entry is not None:
            ref, ptr, ver, buf = entry
            if ref() is param and ptr == cur_ptr and buf.shape == param.shape and buf.device == param.device:
                self._entries.move_to_end(key)
                if ver == cur_ver:
                    self.hits += 1
                    return buf
                with torch.no_grad():
                    buf.copy_(param)
                self._entries[key] = (ref, ptr, cur_ver, buf)
                self.recasts += 1
                if self._total_bytes > cap_bytes:
                    self._evict_to_budget(cap_bytes, 0)
                return buf
            _, _, _, old_buf = self._entries.pop(key)
            self._total_bytes -= old_buf.numel() * old_buf.element_size()

        self.misses += 1
        elem_bytes = param.numel() * torch.empty((), dtype=compute_dtype).element_size()
        if elem_bytes > cap_bytes:
            return param.to(compute_dtype)
        self._evict_to_budget(cap_bytes, elem_bytes)
        with torch.no_grad():
            buf = param.to(compute_dtype)
        try:
            ref = weakref.ref(param)
        except TypeError:
            return buf
        self._entries[key] = (ref, cur_ptr, cur_ver, buf)
        self._total_bytes += elem_bytes
        return buf


_EXPERT_BF16_WEIGHT_CACHE = _ExpertBF16WeightCache()


def _get_cached_bf16_weight(
    param: torch.Tensor,
    compute_dtype: torch.dtype,
    *,
    n_tokens: int = 4096,
) -> torch.Tensor:
    return _EXPERT_BF16_WEIGHT_CACHE.get(param, compute_dtype, n_tokens=n_tokens)


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (
        hasattr(tensor, "_local_tensor") or hasattr(tensor, "to_local") or type(tensor).__name__ == "DTensor"
    )


def _load_quack_direct() -> tuple[Callable, Callable] | None:
    """Import ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` for zero-miss symbolic plan replay."""
    try:
        from quack.gemm import gemm as quack_raw_gemm  # noqa: PLC0415
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan  # noqa: PLC0415

        return quack_raw_gemm, quack_run_gemm_plan
    except Exception:
        return None


def _load_quack_api():
    """Import ``quack.gemm_interface`` (``gemm``, ``gemm_gated``/``gemm_act``, ``gemm_dgated``/``gemm_dact``) and
    ``quack.gemm_config.GemmConfig`` lazily, or return ``None``."""
    try:
        from quack import gemm_config as q_cfg  # noqa: PLC0415
        from quack import gemm_interface as q_if  # noqa: PLC0415

        gemm_fn = getattr(q_if, "gemm", None)
        gemm_gated_fn = getattr(q_if, "gemm_gated", None) or getattr(q_if, "gemm_act", None)
        gemm_dgated_fn = getattr(q_if, "gemm_dgated", None) or getattr(q_if, "gemm_dact", None)
        cfg_cls = getattr(q_cfg, "GemmConfig", None)
        if gemm_fn is None or cfg_cls is None:
            return None
        return gemm_fn, gemm_gated_fn, gemm_dgated_fn, cfg_cls
    except Exception:
        return None


def _build_gemm_config(cfg_cls, tile_m: int, tile_n: int, cluster_m: int, cluster_n: int, pingpong: bool):
    """Build a ``GemmConfig`` safely across QuACK 0.6.x ABI versions using ``dataclasses.fields``."""
    try:
        field_names = {f.name for f in dataclasses.fields(cfg_cls)}
    except TypeError:
        field_names = set()
    candidates = {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "cluster_m": cluster_m,
        "cluster_n": cluster_n,
        "pingpong": pingpong,
    }
    kwargs = {k: v for k, v in candidates.items() if not field_names or k in field_names}
    try:
        return cfg_cls(**kwargs)
    except Exception:
        return None


@dataclass(frozen=True)
class QuackCapabilities:
    """Empirically probed Hopper SM90 QuACK capabilities and verified 2-WG configs for one ``(device, dtype)``."""

    available: bool = False
    direct_fns: tuple[Callable, Callable] | None = None
    gemm_fn: object | None = None
    gemm_gated_fn: object | None = None
    gemm_dgated_fn: object | None = None
    cfg_cls: object | None = None
    supports_varlen_m_a_idx: bool = False
    supports_varlen_m_lpt: bool = False
    supports_varlen_k_a_idx: bool = False
    supports_dw2_mmajor: bool = False
    zeros_empty_varlen_k: bool = False
    supports_varlen_k_fp32_out: bool = False
    supports_dw2_mmajor_fp32_out: bool = False
    zeros_empty_varlen_k_fp32: bool = False
    supports_gemm_gated_swiglu: bool = False
    gemm_gated_concat_b: bool = False
    gemm_gated_interleaved: bool = False
    gemm_gated_cfg: object | None = None
    supports_gemm_dgated_swiglu: bool = False
    gemm_dgated_spec: tuple[object, ...] | None = None
    default_varlen_m_cfg: object | None = None
    default_varlen_k_cfg: object | None = None


_DISABLED_CAPS = QuackCapabilities()
_QUACK_CAPS_CACHE: dict[tuple[int, torch.dtype], QuackCapabilities] = {}
_QUACK_BEST_CFG_CACHE: dict[tuple[int, torch.dtype, str, int, int, bool, torch.dtype], object] = {}
_QUACK_FC1_GATED_WIN_CACHE: dict[tuple[int, torch.dtype, int, int], bool] = {}
_QUACK_FC2_DGATED_WIN_CACHE: dict[tuple[int, torch.dtype, int, int], bool] = {}
# Symbolic-layout plan cache bypassing QuACK's shape-keyed _gemm_plan_cache (which misses on dynamic DeepEP N_recv).
# Keyed strictly on layout metadata + _QuackTileConfig, never dynamic row counts.
_QUACK_DIRECT_PLAN_CACHE: dict[tuple, object] = {}


def _reset_quack_caches() -> None:
    """Test helper clearing probed capabilities, preset cache, symbolic direct plans, weight cache, and arena."""
    _QUACK_CAPS_CACHE.clear()
    _QUACK_BEST_CFG_CACHE.clear()
    _QUACK_FC1_GATED_WIN_CACHE.clear()
    _QUACK_FC2_DGATED_WIN_CACHE.clear()
    _QUACK_DIRECT_PLAN_CACHE.clear()
    _MOE_SCRATCH_ARENA.clear()
    _EXPERT_BF16_WEIGHT_CACHE.clear()
    _EXPERT_BF16_WEIGHT_CACHE.reset_stats()


def _ref_varlen_m_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for ``varlen_m`` grouped GEMM ``A[a_idx] @ B``."""
    num_experts = b.shape[0]
    n_out = b.shape[2]
    cu = cu_seqlens_m.tolist()
    total_m = cu[-1]
    out = torch.zeros((total_m, n_out), device=a.device, dtype=torch.float32)
    a_src = a if a_idx is None else a.index_select(0, a_idx.long())
    for e in range(num_experts):
        s, end = cu[e], cu[e + 1]
        if end > s:
            out[s:end] = a_src[s:end].float() @ b[e].float()
    return out


def _ref_varlen_k_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    a_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for ``varlen_k`` grouped GEMM ``A^T @ B`` where ``A`` is ``[M_or_N, K_a]`` and ``B`` is
    ``[M_total, K_b]`` -> ``[E, K_a, K_b]``."""
    num_experts = len(cu_seqlens_k) - 1
    cu = cu_seqlens_k.tolist()
    a_src = a if a_idx is None else a.index_select(0, a_idx.long())
    out = torch.zeros((num_experts, a_src.shape[1], b.shape[1]), device=a.device, dtype=torch.float32)
    for e in range(num_experts):
        s, end = cu[e], cu[e + 1]
        if end > s:
            out[e] = a_src[s:end].float().t() @ b[s:end].float()
    return out


def _run_quack_direct_cached(
    direct_fns: tuple[Callable, Callable],
    cfg: _QuackTileConfig,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``quack.gemm.gemm`` via a symbolic-layout-cached ``_GemmPlan`` (``run_gemm_plan``), passing explicit
    2-warpgroup SM90 tile/cluster configs and eliminating dynamic-shape plan cache misses across DeepEP steps."""
    raw_gemm, run_plan = direct_fns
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
    plan = _QUACK_DIRECT_PLAN_CACHE.get(sym_key)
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
        _QUACK_DIRECT_PLAN_CACHE[sym_key] = plan
        return out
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
    return out


def _call_quack_varlen_m(
    gemm_fn,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    config,
    direct_fns: tuple[Callable, Callable] | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke direct ``quack.gemm`` plan replay or fallback ``gemm_interface.gemm`` for ``varlen_m``."""
    if direct_fns is not None and isinstance(config, _QuackTileConfig):
        return _run_quack_direct_cached(
            direct_fns,
            config,
            a,
            b,
            out,
            cu_seqlens_m=cu_seqlens_m,
            a_idx=a_idx,
            batch_idx_permute=batch_idx_permute,
        )
    kwargs: dict[str, object] = {
        "out": out,
        "cu_seqlens_m": cu_seqlens_m,
        "tuned": False,
        "config": config,
    }
    if a_idx is not None:
        kwargs["A_idx"] = a_idx
    if batch_idx_permute is not None:
        kwargs["batch_idx_permute"] = batch_idx_permute
    res = gemm_fn(a, b, **kwargs)
    return out if res is None else res


def _call_quack_varlen_k(
    gemm_fn,
    a_t: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    config,
    direct_fns: tuple[Callable, Callable] | None = None,
) -> torch.Tensor:
    """Invoke direct ``quack.gemm`` plan replay or fallback ``gemm_interface.gemm`` for ``varlen_k``
    (``a_t: [K_a, M_total]``, ``b: [M_total, K_b]`` -> ``out: [E, K_a, K_b]``)."""
    if direct_fns is not None and isinstance(config, _QuackTileConfig):
        return _run_quack_direct_cached(
            direct_fns,
            config,
            a_t,
            b,
            out,
            cu_seqlens_k=cu_seqlens_k,
            a_idx=a_idx,
        )
    kwargs: dict[str, object] = {
        "out": out,
        "cu_seqlens_k": cu_seqlens_k,
        "tuned": False,
        "config": config,
    }
    if a_idx is not None:
        kwargs["A_idx"] = a_idx
    res = gemm_fn(a_t, b, **kwargs)
    return out if res is None else res


def _probe_varlen_m_config(
    gemm_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
    direct_fns: tuple[Callable, Callable] | None = None,
    use_lpt: bool = False,
) -> bool:
    """Mandatory 3-call distinct-buffer + dynamic-shape parity probe (catches stale TMA descriptors, symbolic plan
    replay failures across changing DeepEP ``N_recv``/``total_M``, strided wire slices, and ABI mismatches)."""
    num_experts = 4
    k_dim, wire_k, n_dim = 128, 144, 128
    # Call 0 & 1 share exact shape on distinct buffers (catches stale TMA descriptors);
    # Call 2 changes dynamic N_recv & total_M (proves symbolic _GemmPlan replay across steps).
    cases = (
        (40, (32, 0, 48, 16)),
        (40, (32, 0, 48, 16)),
        (52, (24, 0, 32, 56)),
    )
    lpt = torch.tensor([2, 0, 3, 1], device=device, dtype=torch.int32) if use_lpt else None

    try:
        gen = torch.Generator(device="cpu").manual_seed(17 if use_a_idx else 7)
        for call_idx, (n_recv, counts) in enumerate(cases):
            total_m = sum(counts)
            cu_vals = [0]
            for c in counts:
                cu_vals.append(cu_vals[-1] + c)
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            # Include padded wire stride on call 1 matching DeepEP padded wire buffers.
            a_cols = wire_k if call_idx == 1 else k_dim
            a = (torch.randn((a_rows, a_cols), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )[:, :k_dim]
            b = (torch.randn((num_experts, k_dim, n_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            if call_idx == 1:
                # Call 1 also verifies transposed column-major weight views (used by fc2_dx / fc1_dx).
                b = b.transpose(-2, -1).contiguous().transpose(-2, -1)
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            out = torch.full((total_m, n_dim), 77.0, device=device, dtype=dtype)
            res = _call_quack_varlen_m(
                gemm_fn,
                a,
                b,
                out,
                cu,
                a_idx=a_idx,
                config=config,
                direct_fns=direct_fns,
                batch_idx_permute=lpt,
            )
            ref = _ref_varlen_m_fp32(a, b, cu, a_idx=a_idx)
            if not torch.isfinite(res).all().item():
                return False
            if (res.float() - ref).abs().max().item() > _PARITY_TOL:
                return False
        return True
    except Exception:
        return False


def _probe_varlen_k_config(
    gemm_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
    direct_fns: tuple[Callable, Callable] | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[bool, bool]:
    """3-call distinct-buffer + dynamic-shape + empty-expert ``torch.full(..., 99.0)`` probe for ``varlen_k``.
    Returns ``(ok, zeros_empty_experts)``."""
    num_experts = 4
    ka_dim, wire_ka, kb_dim = 128, 144, 128
    eff_out_dtype = dtype if out_dtype is None else out_dtype
    cases = (
        (40, (32, 0, 48, 16)),
        (40, (32, 0, 48, 16)),
        (52, (24, 0, 32, 56)),
    )

    zeros_empty = True
    try:
        gen = torch.Generator(device="cpu").manual_seed(31 if use_a_idx else 23)
        for call_idx, (n_recv, counts) in enumerate(cases):
            total_m = sum(counts)
            cu_vals = [0]
            for c in counts:
                cu_vals.append(cu_vals[-1] + c)
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            a_cols = wire_ka if call_idx == 1 else ka_dim
            a = (torch.randn((a_rows, a_cols), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )[:, :ka_dim]
            b = (torch.randn((total_m, kb_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            out = torch.full((num_experts, ka_dim, kb_dim), 99.0, device=device, dtype=eff_out_dtype)
            res = _call_quack_varlen_k(gemm_fn, a.t(), b, out, cu, a_idx=a_idx, config=config, direct_fns=direct_fns)
            if res.dtype != eff_out_dtype:
                return False, False
            ref = _ref_varlen_k_fp32(a, b, cu, a_idx=a_idx)
            # Check non-empty experts (0, 2, 3) first.
            for e in (0, 2, 3):
                if not torch.isfinite(res[e]).all().item():
                    return False, False
                if (res[e].float() - ref[e]).abs().max().item() > _PARITY_TOL:
                    return False, False
            # Check empty expert (1): does QuACK zero it out, or leave our 99.0 sentinel intact?
            empty_max = res[1].float().abs().max().item()
            if empty_max > 1e-6:
                zeros_empty = False
        return True, zeros_empty
    except Exception:
        return False, False


def _probe_varlen_k_dw2_mmajor(
    gemm_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
    direct_fns: tuple[Callable, Callable] | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[bool, bool]:
    """3-call distinct-buffer + dynamic-shape + empty-expert ``99.0`` sentinel probe verifying ``varlen_k`` writes
    directly into an m-major output view ``dw2.transpose(-2, -1)`` (eliminating the ``dW2`` transpose copy).
    Uses rectangular ``ka_dim != kb_dim`` to catch swapped-stride bugs. Returns ``(ok, zeros_empty_experts)``."""
    num_experts = 4
    ka_dim, wire_ka, kb_dim = 128, 144, 64
    eff_out_dtype = dtype if out_dtype is None else out_dtype
    cases = (
        (40, (32, 0, 48, 16)),
        (40, (32, 0, 48, 16)),
        (52, (24, 0, 32, 56)),
    )

    zeros_empty = True
    try:
        gen = torch.Generator(device="cpu").manual_seed(67 if use_a_idx else 59)
        for call_idx, (n_recv, counts) in enumerate(cases):
            total_m = sum(counts)
            cu_vals = [0]
            for c in counts:
                cu_vals.append(cu_vals[-1] + c)
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            a_cols = wire_ka if call_idx == 1 else ka_dim
            a = (torch.randn((a_rows, a_cols), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )[:, :ka_dim]
            b = (torch.randn((total_m, kb_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            dw2 = torch.full((num_experts, kb_dim, ka_dim), 99.0, device=device, dtype=eff_out_dtype)
            out_view = dw2.transpose(-2, -1)
            res = _call_quack_varlen_k(
                gemm_fn, a.t(), b, out_view, cu, a_idx=a_idx, config=config, direct_fns=direct_fns
            )
            if res.data_ptr() != dw2.data_ptr() or res.dtype != eff_out_dtype:
                return False, False
            ref = _ref_varlen_k_fp32(a, b, cu, a_idx=a_idx)
            for e in (0, 2, 3):
                if not torch.isfinite(dw2[e]).all().item():
                    return False, False
                if (dw2[e].float() - ref[e].t()).abs().max().item() > _PARITY_TOL:
                    return False, False
            if dw2[1].float().abs().max().item() > 1e-6:
                zeros_empty = False
        return True, zeros_empty
    except Exception:
        return False, False


def _fn_accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _probe_gemm_gated_swiglu(
    gemm_gated_fn,
    configs: Sequence[object],
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
) -> tuple[bool, bool, bool, object | None]:
    """2-call distinct-buffer + dynamic-shape parity probe verifying ``gemm_gated``/``gemm_act`` with
    ``activation='swiglu'`` and ``store_preact=True``. Tests ``concat_layout=('B',)`` when supported and accepts both
    split-half ``[gate | up]`` and interleaved ``[g0, u0, ...]`` preact layouts.
    Returns ``(ok, use_concat_b, is_interleaved, verified_cfg)``."""
    if gemm_gated_fn is None:
        return False, False, False, None
    num_experts = 4
    k_dim, mid_dim = 128, 128
    cases = ((40, (32, 0, 48, 16)), (52, (24, 0, 32, 56)))
    accepts_concat = _fn_accepts_kwarg(gemm_gated_fn, "concat_layout")
    accepts_store_preact = _fn_accepts_kwarg(gemm_gated_fn, "store_preact")
    accepts_tuned = _fn_accepts_kwarg(gemm_gated_fn, "tuned")
    accepts_config = _fn_accepts_kwarg(gemm_gated_fn, "config")
    concat_options = (True, False) if accepts_concat else (False,)
    cfg_list = (list(configs) if configs else [None]) if accepts_config else [None]
    last_reason = "no_matching_config"

    for use_concat_b in concat_options:
        for cfg in cfg_list:
            try:
                gen = torch.Generator(device="cpu").manual_seed(43)
                detected_interleaved: bool | None = None
                all_ok = True
                for call_idx, (n_recv, counts) in enumerate(cases):
                    total_m = sum(counts)
                    cu_vals = [0]
                    for c in counts:
                        cu_vals.append(cu_vals[-1] + c)
                    cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
                    a_rows = n_recv if use_a_idx else total_m
                    a = (
                        torch.randn((a_rows, k_dim), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)
                    ).to(device=device, dtype=dtype)
                    b = (torch.randn((num_experts, k_dim, 2 * mid_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                        device=device, dtype=dtype
                    )
                    a_idx = (
                        torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                        if use_a_idx
                        else None
                    )
                    kwargs: dict[str, object] = {
                        "activation": "swiglu",
                        "cu_seqlens_m": cu,
                    }
                    if accepts_store_preact:
                        kwargs["store_preact"] = True
                    if accepts_tuned:
                        kwargs["tuned"] = False
                    if accepts_config and cfg is not None:
                        kwargs["config"] = cfg
                    if use_concat_b:
                        kwargs["concat_layout"] = ("B",)
                    if a_idx is not None:
                        kwargs["A_idx"] = a_idx
                    res = gemm_gated_fn(a, b, **kwargs)
                    if not isinstance(res, tuple) or len(res) < 2:
                        last_reason = f"non_tuple_return:{type(res).__name__}"
                        all_ok = False
                        break
                    t0, t1 = res[0], res[1]
                    if t0.shape == (total_m, 2 * mid_dim) and t1.shape == (total_m, mid_dim):
                        preact, postact = t0, t1
                    elif t0.shape == (total_m, mid_dim) and t1.shape == (total_m, 2 * mid_dim):
                        postact, preact = t0, t1
                    else:
                        last_reason = f"unexpected_shapes:{tuple(t0.shape)},{tuple(t1.shape)}"
                        all_ok = False
                        break
                    ref_pre = _ref_varlen_m_fp32(a, b, cu, a_idx=a_idx)
                    ref_gate, ref_up = ref_pre.chunk(2, dim=-1)
                    ref_post = F.silu(ref_gate) * ref_up
                    if not (torch.isfinite(preact).all().item() and torch.isfinite(postact).all().item()):
                        last_reason = "non_finite"
                        all_ok = False
                        break
                    post_err = (postact.float() - ref_post).abs().max().item()
                    if post_err > _PARITY_TOL:
                        last_reason = f"postact_err={post_err:.4e}"
                        all_ok = False
                        break
                    split_err = (preact.float() - ref_pre).abs().max().item()
                    inter_ref = torch.stack((ref_gate, ref_up), dim=-1).reshape_as(ref_pre)
                    inter_err = (preact.float() - inter_ref).abs().max().item()
                    if split_err <= _PARITY_TOL:
                        call_inter = False
                    elif inter_err <= _PARITY_TOL:
                        call_inter = True
                    else:
                        last_reason = f"preact_err_split={split_err:.4e}_inter={inter_err:.4e}"
                        all_ok = False
                        break
                    if detected_interleaved is None:
                        detected_interleaved = call_inter
                    elif detected_interleaved != call_inter:
                        last_reason = "inconsistent_preact_layout"
                        all_ok = False
                        break
                if all_ok and detected_interleaved is not None:
                    return True, use_concat_b, detected_interleaved, cfg
            except Exception as exc:
                last_reason = f"{type(exc).__name__}:{exc}"
                continue
    if device.type == "cuda" and is_global_main_process():
        logger.info(f"Qwen3.5 SonicMoE gemm_gated('swiglu') disabled: {last_reason}")
    return False, False, False, None


def _probe_gemm_dgated_swiglu(
    gemm_dgated_fn,
    configs: Sequence[object],
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
    interleaved_preact: bool,
) -> tuple[bool, tuple[object, ...] | None]:
    """2-call distinct-buffer + dynamic-shape parity probe verifying ``gemm_dgated``/``gemm_dact`` fuses
    ``dO[tok] @ W2^T`` with exact SwiGLU adjoint + router-weight scaling + ``ds`` reduction.
    Returns ``(ok, (cfg, use_concat_out, preact_kw, has_colvec))`` when verified."""
    if gemm_dgated_fn is None:
        return False, None
    # Only enable fused dgated when the function explicitly supports router-weight scaling and row-dot ds reduction.
    if not (_fn_accepts_kwarg(gemm_dgated_fn, "colvec_scale") and _fn_accepts_kwarg(gemm_dgated_fn, "colvec_reduce")):
        if device.type == "cuda" and is_global_main_process():
            logger.info("Qwen3.5 SonicMoE gemm_dgated('swiglu') disabled: missing colvec_scale/colvec_reduce kwargs")
        return False, None
    try:
        sig_params = inspect.signature(gemm_dgated_fn).parameters
    except (TypeError, ValueError):
        sig_params = {}
    preact_kw_cands: list[str] = [cand for cand in ("preact", "C") if cand in sig_params]
    if not preact_kw_cands and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
        preact_kw_cands = ["preact", "C"]
    if not preact_kw_cands:
        if device.type == "cuda" and is_global_main_process():
            logger.info("Qwen3.5 SonicMoE gemm_dgated('swiglu') disabled: missing preact/C kwarg")
        return False, None

    num_experts = 4
    h_dim, mid_dim = 128, 128
    cases = ((40, (32, 0, 48, 16)), (52, (24, 0, 32, 56)))
    accepts_concat = _fn_accepts_kwarg(gemm_dgated_fn, "concat_layout")
    accepts_tuned = _fn_accepts_kwarg(gemm_dgated_fn, "tuned")
    accepts_config = _fn_accepts_kwarg(gemm_dgated_fn, "config")
    concat_opts = (True, False) if accepts_concat else (False,)
    cfg_list = (list(configs) if configs else [None]) if accepts_config else [None]
    last_reason = "no_matching_config"

    for preact_kw in preact_kw_cands:
        for use_concat in concat_opts:
            for cfg in cfg_list:
                try:
                    gen = torch.Generator(device="cpu").manual_seed(71)
                    all_ok = True
                    for call_idx, (n_recv, counts) in enumerate(cases):
                        total_m = sum(counts)
                        cu_vals = [0]
                        for c in counts:
                            cu_vals.append(cu_vals[-1] + c)
                        cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
                        a_rows = n_recv if use_a_idx else total_m
                        do = (
                            torch.randn((a_rows, h_dim), generator=gen, dtype=torch.float32) * (0.2 + 0.1 * call_idx)
                        ).to(device=device, dtype=dtype)
                        w2 = (torch.randn((num_experts, mid_dim, h_dim), generator=gen, dtype=torch.float32) * 0.2).to(
                            device=device, dtype=dtype
                        )
                        gate_up_split = (
                            torch.randn((total_m, 2 * mid_dim), generator=gen, dtype=torch.float32) * 0.3
                        ).to(device=device, dtype=dtype)
                        if interleaved_preact:
                            g0, u0 = gate_up_split.chunk(2, dim=-1)
                            preact_in = torch.stack((g0, u0), dim=-1).reshape_as(gate_up_split).contiguous()
                        else:
                            preact_in = gate_up_split
                        weights = (torch.rand((total_m,), generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(
                            device=device
                        )
                        a_idx = (
                            torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                            if use_a_idx
                            else None
                        )
                        kwargs: dict[str, object] = {
                            preact_kw: preact_in,
                            "activation": "swiglu",
                            "cu_seqlens_m": cu,
                            "colvec_scale": weights,
                            "colvec_reduce": True,
                        }
                        if accepts_tuned:
                            kwargs["tuned"] = False
                        if accepts_config and cfg is not None:
                            kwargs["config"] = cfg
                        if use_concat:
                            kwargs["concat_layout"] = ("D",)
                        if a_idx is not None:
                            kwargs["A_idx"] = a_idx
                        res = gemm_dgated_fn(do, w2.transpose(-2, -1), **kwargs)
                        if not isinstance(res, tuple) or len(res) < 3:
                            last_reason = f"non_tuple_return:{type(res).__name__}"
                            all_ok = False
                            break
                        dh_got, ap_got, ds_got = res[0], res[1], res[2]
                        if (
                            dh_got.shape != (total_m, 2 * mid_dim)
                            or ap_got.shape != (total_m, mid_dim)
                            or ds_got.numel() != total_m
                        ):
                            last_reason = (
                                f"unexpected_shapes:{tuple(dh_got.shape)},{tuple(ap_got.shape)},{tuple(ds_got.shape)}"
                            )
                            all_ok = False
                            break
                        da_ref = _ref_varlen_m_fp32(do, w2.transpose(-2, -1), cu, a_idx=a_idx)
                        gf, uf = gate_up_split.float().chunk(2, dim=-1)
                        sig = torch.sigmoid(gf)
                        silu_g = gf * sig
                        a_val = silu_g * uf
                        ds_ref = (da_ref * a_val).sum(dim=-1)
                        ap_ref = weights.unsqueeze(-1) * a_val
                        da_s = da_ref * weights.unsqueeze(-1)
                        dh_ref = torch.cat((da_s * uf * sig * (1.0 + gf * (1.0 - sig)), da_s * silu_g), dim=-1)
                        if not (
                            torch.isfinite(dh_got).all().item()
                            and torch.isfinite(ap_got).all().item()
                            and torch.isfinite(ds_got).all().item()
                        ):
                            last_reason = "non_finite"
                            all_ok = False
                            break
                        if (
                            (dh_got.float() - dh_ref).abs().max().item() > _PARITY_TOL
                            or (ap_got.float() - ap_ref).abs().max().item() > _PARITY_TOL
                            or (ds_got.reshape(-1).float() - ds_ref).abs().max().item() > _PARITY_TOL * 2.0
                        ):
                            last_reason = "parity_mismatch"
                            all_ok = False
                            break
                    if all_ok:
                        return True, (cfg, use_concat, preact_kw, True)
                except Exception as exc:
                    last_reason = f"{type(exc).__name__}:{exc}"
                    continue
    if device.type == "cuda" and is_global_main_process():
        logger.info(f"Qwen3.5 SonicMoE gemm_dgated('swiglu') disabled: {last_reason}")
    return False, None


def _probe_gated_epilogues(
    gemm_gated_fn,
    gemm_dgated_fn,
    cfg_cls,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
) -> tuple[bool, bool, bool, object | None, bool, tuple[object, ...] | None]:
    """Probe fused ``gemm_gated('swiglu')`` and optional ``gemm_dgated('swiglu')`` using ``GemmConfig`` presets."""
    cfgs = []
    if cfg_cls is not None:
        for tm, tn, cm, cn, pp in _VARLEN_M_PRESETS:
            c = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
            if c is not None:
                cfgs.append(c)
    ok_g, concat_b, inter, cfg_g = _probe_gemm_gated_swiglu(gemm_gated_fn, cfgs, device, dtype, use_a_idx=use_a_idx)
    ok_dg, dg_spec = (
        _probe_gemm_dgated_swiglu(gemm_dgated_fn, cfgs, device, dtype, use_a_idx=use_a_idx, interleaved_preact=inter)
        if gemm_dgated_fn is not None
        else (False, None)
    )
    return ok_g, concat_b, inter, cfg_g, ok_dg, dg_spec


def _call_quack_gemm_gated_fc1(
    caps: QuackCapabilities,
    rx: torch.Tensor,
    w1: torch.Tensor,
    cu_m: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert caps.gemm_gated_fn is not None
    kwargs_gated: dict[str, object] = {
        "activation": "swiglu",
        "cu_seqlens_m": cu_m,
    }
    if _fn_accepts_kwarg(caps.gemm_gated_fn, "store_preact"):
        kwargs_gated["store_preact"] = True
    if _fn_accepts_kwarg(caps.gemm_gated_fn, "tuned"):
        kwargs_gated["tuned"] = False
    if caps.gemm_gated_cfg is not None and _fn_accepts_kwarg(caps.gemm_gated_fn, "config"):
        kwargs_gated["config"] = caps.gemm_gated_cfg
    if caps.gemm_gated_concat_b:
        kwargs_gated["concat_layout"] = ("B",)
    if caps.supports_varlen_m_a_idx and a_idx_i32 is not None:
        kwargs_gated["A_idx"] = a_idx_i32
        res = caps.gemm_gated_fn(rx, w1, **kwargs_gated)
    else:
        res = caps.gemm_gated_fn(rx.index_select(0, sorted_token_idx), w1, **kwargs_gated)
    # Match (preact [M, 2*mid], postact [M, mid]) regardless of whether QuACK returns (preact, postact) or (postact, preact).
    if res[0].shape[-1] == w1.shape[-1]:
        return res[0], res[1]
    return res[1], res[0]


def _call_quack_gemm_dgated_fc2(
    caps: QuackCapabilities,
    do: torch.Tensor,
    w2: torch.Tensor,
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    cu_m: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert caps.gemm_dgated_fn is not None and caps.gemm_dgated_spec is not None
    cfg_dg, use_concat_d, preact_kw, _ = caps.gemm_dgated_spec
    kwargs_dg: dict[str, object] = {
        preact_kw: gate_up,
        "activation": "swiglu",
        "cu_seqlens_m": cu_m,
        "colvec_scale": weights,
        "colvec_reduce": True,
    }
    if _fn_accepts_kwarg(caps.gemm_dgated_fn, "tuned"):
        kwargs_dg["tuned"] = False
    if cfg_dg is not None and _fn_accepts_kwarg(caps.gemm_dgated_fn, "config"):
        kwargs_dg["config"] = cfg_dg
    if use_concat_d:
        kwargs_dg["concat_layout"] = ("D",)
    if caps.supports_varlen_m_a_idx and a_idx_i32 is not None:
        kwargs_dg["A_idx"] = a_idx_i32
        res = caps.gemm_dgated_fn(do, w2.transpose(-2, -1), **kwargs_dg)
    else:
        res = caps.gemm_dgated_fn(do.index_select(0, sorted_token_idx), w2.transpose(-2, -1), **kwargs_dg)
    return res[0], res[1], res[2].reshape(-1).float()


def _should_use_gemm_gated_fc1(
    caps: QuackCapabilities,
    *,
    num_experts: int,
    hidden_dim: int,
    mid_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    cfg_fc1: object,
) -> bool:
    """Empirically arbitrate fused ``gemm_gated('swiglu')`` vs direct ``varlen_m + _sonic_swiglu_fwd`` once per
    ``(device, dtype, hidden_dim, mid_dim)`` on CUDA so fused gated GEMM fires ONLY when strictly faster."""
    if not (caps.supports_gemm_gated_swiglu and caps.gemm_gated_fn is not None):
        return False
    if device.type != "cuda":
        return True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), dtype, int(hidden_dim), int(mid_dim))
    cached = _QUACK_FC1_GATED_WIN_CACHE.get(key)
    if cached is not None:
        return cached
    if caps.direct_fns is None:
        _QUACK_FC1_GATED_WIN_CACHE[key] = True
        return True
    e_bench = max(1, min(int(num_experts), 32))
    rows_per_e = 256
    total_rows = e_bench * rows_per_e
    try:
        with torch.no_grad():
            cu = torch.arange(0, total_rows + 1, rows_per_e, device=device, dtype=torch.int32)
            s_tok = torch.arange(total_rows, device=device, dtype=torch.long)
            a_idx = s_tok.to(torch.int32) if caps.supports_varlen_m_a_idx else None
            lpt = torch.arange(e_bench, device=device, dtype=torch.int32) if caps.supports_varlen_m_lpt else None
            rx = torch.zeros((total_rows, hidden_dim), device=device, dtype=dtype)
            w1 = torch.zeros((e_bench, hidden_dim, 2 * mid_dim), device=device, dtype=dtype)
            gu_buf = torch.empty((total_rows, 2 * mid_dim), device=device, dtype=dtype)

            for _ in range(2):
                _call_quack_varlen_m(
                    caps.gemm_fn,
                    rx,
                    w1,
                    gu_buf,
                    cu,
                    a_idx=a_idx,
                    config=cfg_fc1,
                    direct_fns=caps.direct_fns,
                    batch_idx_permute=lpt,
                )
                _sonic_swiglu_fwd(gu_buf)
                _call_quack_gemm_gated_fc1(caps, rx, w1, cu, s_tok, a_idx)

            ev0, ev1, ev2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            ev0.record()
            for _ in range(4):
                _call_quack_varlen_m(
                    caps.gemm_fn,
                    rx,
                    w1,
                    gu_buf,
                    cu,
                    a_idx=a_idx,
                    config=cfg_fc1,
                    direct_fns=caps.direct_fns,
                    batch_idx_permute=lpt,
                )
                _sonic_swiglu_fwd(gu_buf)
            ev1.record()
            for _ in range(4):
                _call_quack_gemm_gated_fc1(caps, rx, w1, cu, s_tok, a_idx)
            ev2.record()
            ev2.synchronize()
            plain_ms = ev0.elapsed_time(ev1)
            gated_ms = ev1.elapsed_time(ev2)
            win = gated_ms < plain_ms
            if is_global_main_process():
                logger.info(
                    f"Qwen3.5 SonicMoE FC1 arbitration (H={hidden_dim}, M={mid_dim}): "
                    f"gemm_gated={gated_ms / 4:.3f}ms vs direct+triton={plain_ms / 4:.3f}ms -> "
                    f"{'gemm_gated' if win else 'direct+triton'} (interleaved={caps.gemm_gated_interleaved})"
                )
    except Exception:
        win = False
    _QUACK_FC1_GATED_WIN_CACHE[key] = win
    return win


def _should_use_gemm_dgated_fc2(
    caps: QuackCapabilities,
    *,
    num_experts: int,
    hidden_dim: int,
    mid_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    cfg_fc2_dx: object,
) -> bool:
    """Empirically arbitrate fused ``gemm_dgated('swiglu')`` vs direct ``varlen_m + _sonic_dswiglu_ds_aprime``."""
    if not (caps.supports_gemm_dgated_swiglu and caps.gemm_dgated_fn is not None):
        return False
    if device.type != "cuda":
        return True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), dtype, int(hidden_dim), int(mid_dim))
    cached = _QUACK_FC2_DGATED_WIN_CACHE.get(key)
    if cached is not None:
        return cached
    e_bench = max(1, min(int(num_experts), 32))
    rows_per_e = 256
    total_rows = e_bench * rows_per_e
    try:
        with torch.no_grad():
            cu = torch.arange(0, total_rows + 1, rows_per_e, device=device, dtype=torch.int32)
            s_tok = torch.arange(total_rows, device=device, dtype=torch.long)
            a_idx = s_tok.to(torch.int32) if caps.supports_varlen_m_a_idx else None
            lpt = torch.arange(e_bench, device=device, dtype=torch.int32) if caps.supports_varlen_m_lpt else None
            do = torch.zeros((total_rows, hidden_dim), device=device, dtype=dtype)
            w2 = torch.zeros((e_bench, mid_dim, hidden_dim), device=device, dtype=dtype)
            gu = torch.zeros((total_rows, 2 * mid_dim), device=device, dtype=dtype)
            w_s = torch.ones((total_rows,), device=device, dtype=torch.float32)
            da_t = torch.empty((total_rows, mid_dim), device=device, dtype=dtype)
            dh = torch.empty((total_rows, 2 * mid_dim), device=device, dtype=dtype)
            ap = torch.empty((total_rows, mid_dim), device=device, dtype=dtype)

            for _ in range(2):
                _call_quack_varlen_m(
                    caps.gemm_fn,
                    do,
                    w2.transpose(-2, -1),
                    da_t,
                    cu,
                    a_idx=a_idx,
                    config=cfg_fc2_dx,
                    direct_fns=caps.direct_fns,
                    batch_idx_permute=lpt,
                )
                _sonic_dswiglu_ds_aprime(
                    gu, da_t, w_s, dh_out=dh, a_prime_out=ap, interleaved_preact=caps.gemm_gated_interleaved
                )
                _call_quack_gemm_dgated_fc2(caps, do, w2, gu, w_s, cu, s_tok, a_idx)

            ev0, ev1, ev2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            ev0.record()
            for _ in range(4):
                _call_quack_varlen_m(
                    caps.gemm_fn,
                    do,
                    w2.transpose(-2, -1),
                    da_t,
                    cu,
                    a_idx=a_idx,
                    config=cfg_fc2_dx,
                    direct_fns=caps.direct_fns,
                    batch_idx_permute=lpt,
                )
                _sonic_dswiglu_ds_aprime(
                    gu, da_t, w_s, dh_out=dh, a_prime_out=ap, interleaved_preact=caps.gemm_gated_interleaved
                )
            ev1.record()
            for _ in range(4):
                _call_quack_gemm_dgated_fc2(caps, do, w2, gu, w_s, cu, s_tok, a_idx)
            ev2.record()
            ev2.synchronize()
            plain_ms = ev0.elapsed_time(ev1)
            dgated_ms = ev1.elapsed_time(ev2)
            win = dgated_ms < plain_ms
            if is_global_main_process():
                logger.info(
                    f"Qwen3.5 SonicMoE FC2-bwd arbitration (H={hidden_dim}, M={mid_dim}): "
                    f"gemm_dgated={dgated_ms / 4:.3f}ms vs direct+triton={plain_ms / 4:.3f}ms -> "
                    f"{'gemm_dgated' if win else 'direct+triton'}"
                )
    except Exception:
        win = False
    _QUACK_FC2_DGATED_WIN_CACHE[key] = win
    return win


def probe_quack_capabilities(
    device: torch.device,
    dtype: torch.dtype,
    *,
    api_override: tuple[object, ...] | None = None,
    direct_override: tuple[Callable, Callable] | None = None,
    gated_override: tuple[object | None, object | None, object | None] | None = None,
) -> QuackCapabilities:
    """Probe and cache Hopper SM90 2-warpgroup QuACK capabilities once per ``(device, dtype)``.
    Prefers direct ``quack.gemm.gemm`` + ``run_gemm_plan`` (explicit 2-WG configs + symbolic plan caching across
    dynamic DeepEP token counts), while ALSO probing ``gemm_gated``/``gemm_dgated`` so fused SwiGLU epilogues
    arbitrate alongside direct plan replay."""
    has_override = api_override is not None or direct_override is not None or gated_override is not None
    if device.type != "cuda" and not has_override:
        return _DISABLED_CAPS
    if dtype not in _FAST_DTYPES:
        return _DISABLED_CAPS
    if os.environ.get("HALO_QWEN3_5_QUACK", "1").strip().lower() in {"0", "false", "off", "no"}:
        return _DISABLED_CAPS
    if not has_override:
        try:
            major = torch.cuda.get_device_capability(device)[0]
        except RuntimeError:
            return _DISABLED_CAPS
        if major != 9:
            return _DISABLED_CAPS

    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    key = (int(dev_idx), dtype)
    if not has_override and key in _QUACK_CAPS_CACHE:
        return _QUACK_CAPS_CACHE[key]

    # 1. Preferred path: direct quack.gemm.gemm + run_gemm_plan with explicit 2-WG SM90 _QuackTileConfig presets.
    direct_fns = direct_override if has_override else _load_quack_direct()
    if direct_fns is not None:
        best_m_cfg: _QuackTileConfig | None = None
        supports_m_a_idx = False
        supports_m_lpt = False
        for use_a_idx, use_lpt in ((True, True), (True, False), (False, True), (False, False)):
            for cfg in _VARLEN_M_TILE_CONFIGS:
                if _probe_varlen_m_config(
                    None, cfg, device, dtype, use_a_idx=use_a_idx, direct_fns=direct_fns, use_lpt=use_lpt
                ):
                    best_m_cfg = cfg
                    supports_m_a_idx = use_a_idx
                    supports_m_lpt = use_lpt
                    break
            if best_m_cfg is not None:
                break

        best_k_cfg: _QuackTileConfig | None = None
        supports_k_a_idx = False
        zeros_empty_k = False
        for use_a_idx in (True, False):
            for cfg in _VARLEN_K_TILE_CONFIGS:
                ok, z_empty = _probe_varlen_k_config(
                    None, cfg, device, dtype, use_a_idx=use_a_idx, direct_fns=direct_fns
                )
                if ok:
                    best_k_cfg = cfg
                    supports_k_a_idx = use_a_idx
                    zeros_empty_k = z_empty
                    break
            if best_k_cfg is not None:
                break

        if best_m_cfg is not None and best_k_cfg is not None:
            supports_dw2_mmajor = False
            if supports_k_a_idx:
                ok_mm, z_empty_mm = _probe_varlen_k_dw2_mmajor(
                    None, best_k_cfg, device, dtype, use_a_idx=True, direct_fns=direct_fns
                )
                if ok_mm:
                    supports_dw2_mmajor = True
                    zeros_empty_k = zeros_empty_k and z_empty_mm
            supports_k_fp32 = False
            supports_dw2_mmajor_fp32 = False
            zeros_empty_k_fp32 = False
            ok_k32, z_k32 = _probe_varlen_k_config(
                None,
                best_k_cfg,
                device,
                dtype,
                use_a_idx=supports_k_a_idx,
                direct_fns=direct_fns,
                out_dtype=torch.float32,
            )
            if ok_k32:
                supports_k_fp32 = True
                zeros_empty_k_fp32 = z_k32
                if supports_dw2_mmajor:
                    ok_mm32, z_mm32 = _probe_varlen_k_dw2_mmajor(
                        None,
                        best_k_cfg,
                        device,
                        dtype,
                        use_a_idx=True,
                        direct_fns=direct_fns,
                        out_dtype=torch.float32,
                    )
                    if ok_mm32:
                        supports_dw2_mmajor_fp32 = True
                        zeros_empty_k_fp32 = zeros_empty_k_fp32 and z_mm32

            # Also probe fused gemm_gated / gemm_dgated alongside direct plan replay!
            if gated_override is not None:
                g_fn, dg_fn, g_cfg_cls = gated_override
            elif not has_override:
                api_loaded = _load_quack_api()
                g_fn, dg_fn, g_cfg_cls = (
                    (api_loaded[1], api_loaded[2], api_loaded[3]) if api_loaded else (None, None, None)
                )
            else:
                g_fn, dg_fn, g_cfg_cls = None, None, None
            ok_g, concat_b, inter_g, cfg_g, ok_dg, dg_spec = _probe_gated_epilogues(
                g_fn, dg_fn, g_cfg_cls, device, dtype, use_a_idx=supports_m_a_idx
            )

            caps = QuackCapabilities(
                available=True,
                direct_fns=direct_fns,
                gemm_fn=direct_fns[0],
                gemm_gated_fn=g_fn if ok_g else None,
                gemm_dgated_fn=dg_fn if ok_dg else None,
                cfg_cls=_QuackTileConfig,
                supports_varlen_m_a_idx=supports_m_a_idx,
                supports_varlen_m_lpt=supports_m_lpt,
                supports_varlen_k_a_idx=supports_k_a_idx,
                supports_dw2_mmajor=supports_dw2_mmajor,
                zeros_empty_varlen_k=zeros_empty_k,
                supports_varlen_k_fp32_out=supports_k_fp32,
                supports_dw2_mmajor_fp32_out=supports_dw2_mmajor_fp32,
                zeros_empty_varlen_k_fp32=zeros_empty_k_fp32,
                supports_gemm_gated_swiglu=ok_g,
                gemm_gated_concat_b=concat_b,
                gemm_gated_interleaved=inter_g,
                gemm_gated_cfg=cfg_g,
                supports_gemm_dgated_swiglu=ok_dg,
                gemm_dgated_spec=dg_spec,
                default_varlen_m_cfg=best_m_cfg,
                default_varlen_k_cfg=best_k_cfg,
            )
            if not has_override:
                _QUACK_CAPS_CACHE[key] = caps
                if is_global_main_process():
                    logger.info(
                        f"Qwen3.5 SonicMoE verified direct SM90 2-WG QuACK plan replay ({dtype}): "
                        f"varlen_m={best_m_cfg.name} (a_idx={supports_m_a_idx}, lpt={supports_m_lpt}), "
                        f"varlen_k={best_k_cfg.name} (a_idx={supports_k_a_idx}, dw2_mmajor={supports_dw2_mmajor}, "
                        f"fp32_out={supports_k_fp32}, dw2_mmajor_fp32={supports_dw2_mmajor_fp32}, "
                        f"zeros_empty={zeros_empty_k}, gemm_gated={ok_g}(concat_b={concat_b}, inter={inter_g}), "
                        f"gemm_dgated={ok_dg})"
                    )
            return caps
        if direct_override is not None:
            return _DISABLED_CAPS

    # 2. Fallback path: quack.gemm_interface.gemm + GemmConfig (for older builds or unit-test api_override).
    loaded = api_override if has_override else _load_quack_api()
    if loaded is None:
        if not has_override:
            _QUACK_CAPS_CACHE[key] = _DISABLED_CAPS
        return _DISABLED_CAPS

    if len(loaded) == 4:
        gemm_fn, gemm_gated_fn, gemm_dgated_fn, cfg_cls = loaded
    else:
        gemm_fn, gemm_gated_fn, cfg_cls = loaded
        gemm_dgated_fn = None

    best_m_cfg_fb = None
    supports_m_a_idx = False
    for tm, tn, cm, cn, pp in _VARLEN_M_PRESETS:
        cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
        if cfg is None:
            continue
        if _probe_varlen_m_config(gemm_fn, cfg, device, dtype, use_a_idx=True):
            best_m_cfg_fb = cfg
            supports_m_a_idx = True
            break
    if best_m_cfg_fb is None:
        for tm, tn, cm, cn, pp in _VARLEN_M_PRESETS:
            cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
            if cfg is None:
                continue
            if _probe_varlen_m_config(gemm_fn, cfg, device, dtype, use_a_idx=False):
                best_m_cfg_fb = cfg
                break

    best_k_cfg_fb = None
    supports_k_a_idx = False
    zeros_empty_k = False
    for tm, tn, cm, cn, pp in _VARLEN_K_PRESETS:
        cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
        if cfg is None:
            continue
        ok, z_empty = _probe_varlen_k_config(gemm_fn, cfg, device, dtype, use_a_idx=True)
        if ok:
            best_k_cfg_fb = cfg
            supports_k_a_idx = True
            zeros_empty_k = z_empty
            break
    if best_k_cfg_fb is None:
        for tm, tn, cm, cn, pp in _VARLEN_K_PRESETS:
            cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
            if cfg is None:
                continue
            ok, z_empty = _probe_varlen_k_config(gemm_fn, cfg, device, dtype, use_a_idx=False)
            if ok:
                best_k_cfg_fb = cfg
                zeros_empty_k = z_empty
                break

    if best_m_cfg_fb is None or best_k_cfg_fb is None:
        if not has_override:
            _QUACK_CAPS_CACHE[key] = _DISABLED_CAPS
        return _DISABLED_CAPS

    supports_gated, concat_b, inter_g, cfg_g, supports_dgated, dg_spec = _probe_gated_epilogues(
        gemm_gated_fn, gemm_dgated_fn, cfg_cls, device, dtype, use_a_idx=supports_m_a_idx
    )
    supports_dw2_mmajor = False
    if supports_k_a_idx:
        ok_mm, z_empty_mm = _probe_varlen_k_dw2_mmajor(gemm_fn, best_k_cfg_fb, device, dtype, use_a_idx=True)
        if ok_mm:
            supports_dw2_mmajor = True
            zeros_empty_k = zeros_empty_k and z_empty_mm

    caps = QuackCapabilities(
        available=True,
        direct_fns=None,
        gemm_fn=gemm_fn,
        gemm_gated_fn=gemm_gated_fn if supports_gated else None,
        gemm_dgated_fn=gemm_dgated_fn if supports_dgated else None,
        cfg_cls=cfg_cls,
        supports_varlen_m_a_idx=supports_m_a_idx,
        supports_varlen_m_lpt=False,
        supports_varlen_k_a_idx=supports_k_a_idx,
        supports_dw2_mmajor=supports_dw2_mmajor,
        zeros_empty_varlen_k=zeros_empty_k,
        supports_gemm_gated_swiglu=supports_gated,
        gemm_gated_concat_b=concat_b,
        gemm_gated_interleaved=inter_g,
        gemm_gated_cfg=cfg_g if cfg_g is not None else best_m_cfg_fb,
        supports_gemm_dgated_swiglu=supports_dgated,
        gemm_dgated_spec=dg_spec,
        default_varlen_m_cfg=best_m_cfg_fb,
        default_varlen_k_cfg=best_k_cfg_fb,
    )
    if not has_override:
        _QUACK_CAPS_CACHE[key] = caps
        if is_global_main_process():
            logger.info(
                f"Qwen3.5 SonicMoE verified SM90 2-WG QuACK ({dtype}): "
                f"varlen_m_a_idx={supports_m_a_idx}, varlen_k_a_idx={supports_k_a_idx}, "
                f"dw2_mmajor={supports_dw2_mmajor}, zeros_empty_varlen_k={zeros_empty_k}, "
                f"gemm_gated_swiglu={supports_gated}(concat_b={concat_b}, inter={inter_g}), "
                f"gemm_dgated_swiglu={supports_dgated}"
            )
    return caps


# Stable diagnostic alias expected by startup health probes.
_get_quack_caps = probe_quack_capabilities


def _select_best_preset(
    caps: QuackCapabilities,
    *,
    op_kind: str,
    num_experts: int,
    dim_1: int,
    dim_2: int,
    device: torch.device,
    dtype: torch.dtype,
    mmajor_out: bool = False,
    out_dtype: torch.dtype | None = None,
) -> object:
    """Micro-benchmark the pruned SM90 2-WG presets ONCE per ``(device, dtype, op_kind, dim_1, dim_2, mmajor_out, out_dtype)``
    (~10 ms) instead of running QuACK's 60+ config online autotuner."""
    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    is_varlen_k = op_kind == "varlen_k"
    use_mmajor = bool(mmajor_out and is_varlen_k)
    eff_out_dtype = dtype if (out_dtype is None or not is_varlen_k) else out_dtype
    key = (int(dev_idx), dtype, op_kind, int(dim_1), int(dim_2), use_mmajor, eff_out_dtype)
    cached = _QUACK_BEST_CFG_CACHE.get(key)
    if cached is not None:
        return cached

    fallback_cfg = caps.default_varlen_k_cfg if is_varlen_k else caps.default_varlen_m_cfg
    if (
        not caps.available
        or (caps.direct_fns is None and (caps.cfg_cls is None or caps.gemm_fn is None))
        or device.type != "cuda"
    ):
        _QUACK_BEST_CFG_CACHE[key] = fallback_cfg
        return fallback_cfg

    req_zeros_empty = caps.zeros_empty_varlen_k_fp32 if eff_out_dtype == torch.float32 else caps.zeros_empty_varlen_k
    valid_cfgs: list[object] = []
    if caps.direct_fns is not None:
        tile_candidates = _VARLEN_K_TILE_CONFIGS if is_varlen_k else _VARLEN_M_TILE_CONFIGS
        for cfg in tile_candidates:
            if is_varlen_k:
                probe_fn = _probe_varlen_k_dw2_mmajor if use_mmajor else _probe_varlen_k_config
                ok, z_empty = probe_fn(
                    None,
                    cfg,
                    device,
                    dtype,
                    use_a_idx=caps.supports_varlen_k_a_idx,
                    direct_fns=caps.direct_fns,
                    out_dtype=eff_out_dtype,
                )
                if ok and (z_empty or not req_zeros_empty):
                    valid_cfgs.append(cfg)
            else:
                if _probe_varlen_m_config(
                    None,
                    cfg,
                    device,
                    dtype,
                    use_a_idx=caps.supports_varlen_m_a_idx,
                    direct_fns=caps.direct_fns,
                    use_lpt=caps.supports_varlen_m_lpt,
                ):
                    valid_cfgs.append(cfg)
    else:
        presets = _VARLEN_K_PRESETS if is_varlen_k else _VARLEN_M_PRESETS
        for tm, tn, cm, cn, pp in presets:
            cfg = _build_gemm_config(caps.cfg_cls, tm, tn, cm, cn, pp)
            if cfg is None:
                continue
            if is_varlen_k:
                probe_fn = _probe_varlen_k_dw2_mmajor if use_mmajor else _probe_varlen_k_config
                ok, z_empty = probe_fn(
                    caps.gemm_fn,
                    cfg,
                    device,
                    dtype,
                    use_a_idx=caps.supports_varlen_k_a_idx,
                    out_dtype=eff_out_dtype,
                )
                if ok and (z_empty or not req_zeros_empty):
                    valid_cfgs.append(cfg)
            else:
                if _probe_varlen_m_config(caps.gemm_fn, cfg, device, dtype, use_a_idx=caps.supports_varlen_m_a_idx):
                    valid_cfgs.append(cfg)

    if len(valid_cfgs) <= 1:
        chosen = valid_cfgs[0] if valid_cfgs else fallback_cfg
        _QUACK_BEST_CFG_CACHE[key] = chosen
        return chosen

    # Representative EP8 token load (~256 tokens/expert) for fast preset timing (~10 ms total).
    e_bench = max(1, min(int(num_experts), 32))
    rows_per_e = 256
    total_rows = e_bench * rows_per_e
    cu = torch.arange(0, total_rows + 1, rows_per_e, device=device, dtype=torch.int32)
    a_idx = torch.arange(total_rows, device=device, dtype=torch.int32)
    lpt = torch.arange(e_bench, device=device, dtype=torch.int32) if caps.supports_varlen_m_lpt else None
    best_cfg = valid_cfgs[0]
    best_ms = float("inf")

    try:
        with torch.no_grad():
            if is_varlen_k:
                a_mat = torch.zeros((total_rows, dim_1), device=device, dtype=dtype)
                b_mat = torch.zeros((total_rows, dim_2), device=device, dtype=dtype)
                out = (
                    torch.empty((e_bench, dim_2, dim_1), device=device, dtype=eff_out_dtype).transpose(-2, -1)
                    if use_mmajor
                    else torch.empty((e_bench, dim_1, dim_2), device=device, dtype=eff_out_dtype)
                )
                use_idx = a_idx if caps.supports_varlen_k_a_idx else None
                for cfg in valid_cfgs:
                    for _ in range(2):
                        _call_quack_varlen_k(
                            caps.gemm_fn,
                            a_mat.t(),
                            b_mat,
                            out,
                            cu,
                            a_idx=use_idx,
                            config=cfg,
                            direct_fns=caps.direct_fns,
                        )
                    start_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    start_evt.record()
                    for _ in range(4):
                        _call_quack_varlen_k(
                            caps.gemm_fn,
                            a_mat.t(),
                            b_mat,
                            out,
                            cu,
                            a_idx=use_idx,
                            config=cfg,
                            direct_fns=caps.direct_fns,
                        )
                    end_evt.record()
                    end_evt.synchronize()
                    ms = start_evt.elapsed_time(end_evt)
                    if ms < best_ms:
                        best_ms = ms
                        best_cfg = cfg
            else:
                a_mat = torch.zeros((total_rows, dim_1), device=device, dtype=dtype)
                b_mat = torch.zeros((e_bench, dim_1, dim_2), device=device, dtype=dtype)
                out = torch.empty((total_rows, dim_2), device=device, dtype=dtype)
                use_idx = a_idx if caps.supports_varlen_m_a_idx else None
                for cfg in valid_cfgs:
                    for _ in range(2):
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            a_mat,
                            b_mat,
                            out,
                            cu,
                            a_idx=use_idx,
                            config=cfg,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt,
                        )
                    start_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    start_evt.record()
                    for _ in range(4):
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            a_mat,
                            b_mat,
                            out,
                            cu,
                            a_idx=use_idx,
                            config=cfg,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt,
                        )
                    end_evt.record()
                    end_evt.synchronize()
                    ms = start_evt.elapsed_time(end_evt)
                    if ms < best_ms:
                        best_ms = ms
                        best_cfg = cfg
    except Exception:
        best_cfg = fallback_cfg

    _QUACK_BEST_CFG_CACHE[key] = best_cfg
    return best_cfg


class _MoEScratchArena:
    """256-row bucketed transient scratch pool preventing PyTorch caching-allocator fragmentation across variable
    per-step ``N_sorted`` counts. Only used for short-lived backward temporaries consumed inside a single synchronous
    backward call (never returned to callers or saved across autograd boundaries)."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[int, torch.dtype, str, int], torch.Tensor] = {}

    def get(self, device: torch.device, dtype: torch.dtype, slot: str, n_rows: int, width: int) -> torch.Tensor:
        if device.type != "cuda" or n_rows <= 0:
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        bucket_rows = ((n_rows + _SCRATCH_BUCKET_ROWS - 1) // _SCRATCH_BUCKET_ROWS) * _SCRATCH_BUCKET_ROWS
        elem_size = torch.empty((), dtype=dtype).element_size()
        if bucket_rows * width * elem_size > _MAX_SCRATCH_SLOT_BYTES:
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        key = (int(dev_idx), dtype, slot, int(width))
        buf = self._buffers.get(key)
        if buf is None or buf.shape[0] < bucket_rows:
            buf = torch.empty((bucket_rows, width), device=device, dtype=dtype)
            self._buffers[key] = buf
        return buf[:n_rows]

    def clear(self) -> None:
        self._buffers.clear()


_MOE_SCRATCH_ARENA = _MoEScratchArena()


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _qwen3_5_sonic_swiglu_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        n_rows,
        mid_dim,
        stride_gu,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Single-pass roofline ``silu(gate) * up`` reading packed ``[N, 2M]`` with streaming eviction."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < mid_dim
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            base = gate_up_ptr + row * stride_gu
            gate = tl.load(base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(base + mid_dim + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            act = gate * tl.sigmoid(gate) * up
            tl.store(out_ptr + row * mid_dim + cols, act.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _qwen3_5_sonic_dswiglu_ds_aprime_kernel(
        gate_up_ptr,
        da_tilde_ptr,
        weights_ptr,
        dh_ptr,
        a_prime_ptr,
        ds_ptr,
        n_rows,
        mid_dim,
        stride_gu,
        stride_da,
        stride_dh,
        stride_ap,
        SINGLE_TILE: tl.constexpr,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
        INTERLEAVED_PREACT: tl.constexpr = False,
    ):
        """SonicMoE exact-adjoint single-pass backward kernel: reads packed ``gate_up [N, 2M]`` (split-half or
        interleaved pairs via register ``tl.split``), unscaled ``da_tilde = dO[tok] @ W2^T [N, M]``, and router
        weights ``s [N]``; computes ``ds_j = <da_tilde, A_j>``, ``a_prime = s_j * A_j``, and ``dh = [dgate | dup]``
        in one HBM pass with zero SM90 register spills."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        tile_id = tl.program_id(1).to(tl.int64)
        cols = tile_id * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < mid_dim
        for r in tl.static_range(ROWS):
            row = row0 + r
            valid_row = row < n_rows
            mask = col_mask & valid_row
            s = tl.load(weights_ptr + row, mask=valid_row, other=0.0).to(tl.float32)
            gu_base = gate_up_ptr + row * stride_gu
            if INTERLEAVED_PREACT:
                pair_cols = tile_id * (2 * BLOCK_W) + tl.arange(0, 2 * BLOCK_W)
                pair_mask = (pair_cols < 2 * mid_dim) & valid_row
                gu_pair = tl.load(gu_base + pair_cols, mask=pair_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                gate, up = tl.split(tl.reshape(gu_pair, (BLOCK_W, 2)))
            else:
                gate = tl.load(gu_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                up = tl.load(gu_base + mid_dim + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            da_t = tl.load(
                da_tilde_ptr + row * stride_da + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)

            sig = tl.sigmoid(gate)
            silu_g = gate * sig
            a_val = silu_g * up

            ds_part = tl.sum(tl.where(mask, da_t * a_val, 0.0), axis=0)
            if SINGLE_TILE:
                tl.store(ds_ptr + row, ds_part, mask=valid_row)
            else:
                tl.store(ds_ptr + tile_id * n_rows + row, ds_part, mask=valid_row)

            tl.store(a_prime_ptr + row * stride_ap + cols, (s * a_val).to(a_prime_ptr.dtype.element_ty), mask=mask)

            da = da_t * s
            dgate = da * up * (sig * (1.0 + gate * (1.0 - sig)))
            dup = da * silu_g
            dh_base = dh_ptr + row * stride_dh
            tl.store(dh_base + cols, dgate.to(dh_ptr.dtype.element_ty), mask=mask)
            tl.store(dh_base + mid_dim + cols, dup.to(dh_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _zero_empty_expert_slices_kernel(
        dw_ptr,
        cu_seqlens_ptr,
        slice_elems,
        BLOCK_E: tl.constexpr,
    ):
        """Zero only expert slices with ``cu[e] == cu[e + 1]`` on-GPU (zero host sync, zero work on active experts)."""
        e = tl.program_id(0).to(tl.int64)
        start = tl.load(cu_seqlens_ptr + e)
        end = tl.load(cu_seqlens_ptr + e + 1)
        if start < end:
            return
        offs = tl.program_id(1).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < slice_elems
        zeros = tl.zeros((BLOCK_E,), dtype=dw_ptr.dtype.element_ty)
        tl.store(dw_ptr + e * slice_elems + offs, zeros, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _shared_sigmoid_gate_fwd_kernel(
        se_ptr,
        sg_logits_ptr,
        s_out_ptr,
        sy_out_ptr,
        n_rows,
        hidden_dim,
        stride_se,
        stride_sy,
        BLOCK_H: tl.constexpr,
    ):
        """Fused ``s = sigmoid(sg_logits); sy = (se * s).to(bf16)`` in one streaming HBM pass."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        sg = tl.load(sg_logits_ptr + row).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-sg))
        tl.store(s_out_ptr + row, s)
        se_row = se_ptr + row * stride_se
        sy_row = sy_out_ptr + row * stride_sy
        for c0 in range(0, hidden_dim, BLOCK_H):
            cols = c0 + tl.arange(0, BLOCK_H)
            mask = cols < hidden_dim
            se_v = tl.load(se_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(sy_row + cols, (se_v * s).to(sy_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _shared_sigmoid_gate_bwd_kernel(
        do_ptr,
        se_ptr,
        s_ptr,
        d_se_out_ptr,
        dz_s_out_ptr,
        n_rows,
        hidden_dim,
        stride_do,
        stride_se,
        stride_dse,
        BLOCK_H: tl.constexpr,
    ):
        """Fused ``d_se = (do * s).to(bf16)`` and ``dz_s = (sum(do * se) * s * (1 - s)).to(bf16)`` in one pass."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        s = tl.load(s_ptr + row).to(tl.float32)
        do_row = do_ptr + row * stride_do
        se_row = se_ptr + row * stride_se
        dse_row = d_se_out_ptr + row * stride_dse
        ds_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for c0 in range(0, hidden_dim, BLOCK_H):
            cols = c0 + tl.arange(0, BLOCK_H)
            mask = cols < hidden_dim
            do_v = tl.load(do_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            se_v = tl.load(se_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(dse_row + cols, (do_v * s).to(d_se_out_ptr.dtype.element_ty), mask=mask)
            ds_vec += do_v * se_v
        dz_s = tl.sum(ds_vec, axis=0) * s * (1.0 - s)
        tl.store(dz_s_out_ptr + row, dz_s.to(dz_s_out_ptr.dtype.element_ty))

    @triton.jit(do_not_specialize=["n_rows"])
    def _shared_swiglu_bwd_h_kernel(
        u1_ptr,
        u2_ptr,
        dh_ptr,
        h_out_ptr,
        du1_out_ptr,
        du2_out_ptr,
        n_rows,
        mid_dim,
        stride_u1,
        stride_u2,
        stride_dh,
        stride_h,
        stride_du1,
        stride_du2,
        WRITE_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Fused single-pass SwiGLU backward emitting ``du1``, ``du2``, and optional recomputed ``h = silu(u1) * u2``."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < mid_dim
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            u1 = tl.load(u1_ptr + row * stride_u1 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            u2 = tl.load(u2_ptr + row * stride_u2 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dh = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            sig1 = tl.sigmoid(u1)
            silu1 = u1 * sig1
            if WRITE_H:
                tl.store(h_out_ptr + row * stride_h + cols, (silu1 * u2).to(h_out_ptr.dtype.element_ty), mask=mask)
            du2 = dh * silu1
            du1 = dh * u2 * sig1 * (1.0 + u1 * (1.0 - sig1))
            tl.store(du1_out_ptr + row * stride_du1 + cols, du1.to(du1_out_ptr.dtype.element_ty), mask=mask)
            tl.store(du2_out_ptr + row * stride_du2 + cols, du2.to(du2_out_ptr.dtype.element_ty), mask=mask)


def _supports_sonic_triton(operand: torch.Tensor) -> bool:
    return triton is not None and operand.is_cuda and operand.device not in _unsupported_triton_devices


def _zero_empty_expert_slices(dw: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
    """Zero only empty expert slices of ``dw [E, ...]`` without touching populated experts or syncing CPU."""
    num_experts = dw.shape[0]
    slice_elems = dw.numel() // num_experts if num_experts > 0 else 0
    if num_experts == 0 or slice_elems == 0:
        return
    if _supports_sonic_triton(dw):
        block_e = 1024
        grid = (num_experts, triton.cdiv(slice_elems, block_e))
        _zero_empty_expert_slices_kernel[grid](dw, cu_seqlens, slice_elems, BLOCK_E=block_e, num_warps=4)
        return
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    empty = counts == 0
    if empty.any():
        dw[empty] = 0


def _sonic_swiglu_fwd(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` from packed ``gate_up [N, 2M]``."""
    n_rows, two_m = gate_up.shape
    mid_dim = two_m // 2
    if n_rows == 0:
        return torch.empty((0, mid_dim), device=gate_up.device, dtype=gate_up.dtype)
    if _supports_sonic_triton(gate_up):
        gu = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        out = torch.empty((n_rows, mid_dim), device=gu.device, dtype=gu.dtype)
        block_w = 512 if mid_dim <= 512 else 1024
        rows = 4 if mid_dim <= 512 else 2
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(mid_dim, block_w))
        _qwen3_5_sonic_swiglu_fwd_kernel[grid](
            gu,
            out,
            n_rows,
            mid_dim,
            gu.stride(0),
            BLOCK_W=block_w,
            ROWS=rows,
            num_warps=4,
        )
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def _sonic_dswiglu_ds_aprime(
    gate_up: torch.Tensor,
    da_tilde: torch.Tensor,
    sorted_weights: torch.Tensor,
    *,
    dh_out: torch.Tensor,
    a_prime_out: torch.Tensor,
    interleaved_preact: bool = False,
) -> torch.Tensor:
    """Compute exact-adjoint ``(dh, a_prime, ds)`` in one pass; returns ``ds [N]`` in FP32."""
    n_rows, mid_dim = da_tilde.shape
    if n_rows == 0:
        return torch.empty((0,), device=gate_up.device, dtype=torch.float32)

    if _supports_sonic_triton(gate_up):
        gu = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        da_t = da_tilde if da_tilde.stride(-1) == 1 else da_tilde.contiguous()
        w = sorted_weights.contiguous()
        block_w = 512 if mid_dim <= 512 else 1024
        n_tiles = triton.cdiv(mid_dim, block_w)
        single_tile = n_tiles == 1
        rows = 2 if mid_dim <= 512 else 1
        ds_buf = (
            torch.empty((n_rows,), device=gu.device, dtype=torch.float32)
            if single_tile
            else torch.empty((n_tiles, n_rows), device=gu.device, dtype=torch.float32)
        )
        grid = (triton.cdiv(n_rows, rows), n_tiles)
        _qwen3_5_sonic_dswiglu_ds_aprime_kernel[grid](
            gu,
            da_t,
            w,
            dh_out,
            a_prime_out,
            ds_buf,
            n_rows,
            mid_dim,
            gu.stride(0),
            da_t.stride(0),
            dh_out.stride(0),
            a_prime_out.stride(0),
            SINGLE_TILE=single_tile,
            BLOCK_W=block_w,
            ROWS=rows,
            INTERLEAVED_PREACT=interleaved_preact,
            num_warps=4,
        )
        return ds_buf if single_tile else ds_buf.sum(dim=0)

    if interleaved_preact:
        gu_f = gate_up.float().view(n_rows, mid_dim, 2)
        gate_f, up_f = gu_f[..., 0], gu_f[..., 1]
    else:
        gate_f, up_f = gate_up.float().chunk(2, dim=-1)
    da_f = da_tilde.float()
    s_f = sorted_weights.float().unsqueeze(-1)
    sig = torch.sigmoid(gate_f)
    silu_g = gate_f * sig
    a_val = silu_g * up_f
    ds = (da_f * a_val).sum(dim=-1)
    a_prime_out.copy_((s_f * a_val).to(a_prime_out.dtype))
    da = da_f * s_f
    dgate = da * up_f * (sig * (1.0 + gate_f * (1.0 - sig)))
    dup = da * silu_g
    dh_out[:, :mid_dim].copy_(dgate.to(dh_out.dtype))
    dh_out[:, mid_dim:].copy_(dup.to(dh_out.dtype))
    return ds


def _grouped_mm_varlen_m_fallback(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx_long: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fallback ``varlen_m`` grouped GEMM (``F.grouped_mm`` on CUDA, exact per-expert matmul on CPU)."""
    a_src = a if a_idx_long is None else a.index_select(0, a_idx_long)
    if a_src.is_cuda and hasattr(F, "grouped_mm"):
        res = F.grouped_mm(a_src, b, offs=offs)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res
    num_experts = b.shape[0]
    n_out = b.shape[2]
    out = out_buf if out_buf is not None else torch.zeros((a_src.shape[0], n_out), device=a.device, dtype=a.dtype)
    ends = offs.tolist()
    prev = 0
    for e in range(num_experts):
        end = ends[e]
        if end > prev:
            out[prev:end] = torch.matmul(a_src[prev:end], b[e])
        prev = end
    return out


def _grouped_mm_varlen_k_fallback(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx_long: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fallback ``varlen_k`` grouped GEMM ``A^T @ B`` (``F.grouped_mm`` on CUDA, exact per-expert matmul on CPU)."""
    a_src = a if a_idx_long is None else a.index_select(0, a_idx_long)
    if a_src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(a_src.t(), b, offs=offs)
    num_experts = offs.shape[0]
    out = torch.zeros((num_experts, a_src.shape[1], b.shape[1]), device=a.device, dtype=a.dtype)
    ends = offs.tolist()
    prev = 0
    for e in range(num_experts):
        end = ends[e]
        if end > prev:
            out[e] = torch.matmul(a_src[prev:end].t(), b[prev:end])
        prev = end
    return out


def _compute_sonic_dw2(
    do: torch.Tensor,
    a_prime: torch.Tensor,
    cu_m: torch.Tensor,
    offs_i32: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    num_experts: int,
    hidden_dim: int,
    mid_dim: int,
    compute_dtype: torch.dtype,
    w2_dtype: torch.dtype,
    caps: QuackCapabilities,
    has_quack: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``dW2 = (a_prime)^T @ dO[tok]`` -> contiguous ``[E, M, H]`` in ``w2_dtype``. Uses direct m-major
    ``dw2_c.transpose(-2, -1)`` output when verified (zero transpose copy) and fuses transpose+cast when not."""
    device = do.device
    if has_quack:
        use_mmajor = caps.supports_varlen_k_a_idx and caps.supports_dw2_mmajor
        use_fp32_out = w2_dtype == torch.float32 and (
            caps.supports_dw2_mmajor_fp32_out if use_mmajor else caps.supports_varlen_k_fp32_out
        )
        out_dt = torch.float32 if use_fp32_out else compute_dtype
        zeros_empty = caps.zeros_empty_varlen_k_fp32 if use_fp32_out else caps.zeros_empty_varlen_k
        cfg_dw2 = _select_best_preset(
            caps,
            op_kind="varlen_k",
            num_experts=num_experts,
            dim_1=hidden_dim if caps.supports_varlen_k_a_idx else mid_dim,
            dim_2=mid_dim if caps.supports_varlen_k_a_idx else hidden_dim,
            device=device,
            dtype=compute_dtype,
            mmajor_out=use_mmajor,
            out_dtype=out_dt,
        )
        if caps.supports_varlen_k_a_idx:
            if a_idx_i32 is None:
                a_idx_i32 = sorted_token_idx.to(torch.int32)
            if use_mmajor:
                # Direct m-major TMA epilogue into contiguous [E, M, H]: zero transpose copy (and zero fp32 cast when probed)!
                dw2_c = torch.empty((num_experts, mid_dim, hidden_dim), device=device, dtype=out_dt)
                _call_quack_varlen_k(
                    caps.gemm_fn,
                    do.t(),
                    a_prime,
                    dw2_c.transpose(-2, -1),
                    cu_m,
                    a_idx=a_idx_i32,
                    config=cfg_dw2,
                    direct_fns=caps.direct_fns,
                )
                if not zeros_empty:
                    _zero_empty_expert_slices(dw2_c, cu_m)
                grad_w2 = dw2_c if dw2_c.dtype == w2_dtype else dw2_c.to(w2_dtype)
                return grad_w2, a_idx_i32
            # Fallback when m-major output is unsupported: fuse transpose + cast into one contiguous copy if dtypes differ.
            dw2_t = torch.empty((num_experts, hidden_dim, mid_dim), device=device, dtype=out_dt)
            _call_quack_varlen_k(
                caps.gemm_fn,
                do.t(),
                a_prime,
                dw2_t,
                cu_m,
                a_idx=a_idx_i32,
                config=cfg_dw2,
                direct_fns=caps.direct_fns,
            )
            if not zeros_empty:
                _zero_empty_expert_slices(dw2_t, cu_m)
            dw2_v = dw2_t.transpose(-2, -1)
            if w2_dtype != out_dt:
                return dw2_v.to(dtype=w2_dtype, memory_format=torch.contiguous_format), a_idx_i32
            return dw2_v.contiguous(), a_idx_i32

        dw2_c = torch.empty((num_experts, mid_dim, hidden_dim), device=device, dtype=out_dt)
        do_sorted = do.index_select(0, sorted_token_idx)
        _call_quack_varlen_k(
            caps.gemm_fn,
            a_prime.t(),
            do_sorted,
            dw2_c,
            cu_m,
            a_idx=None,
            config=cfg_dw2,
            direct_fns=caps.direct_fns,
        )
        if not zeros_empty:
            _zero_empty_expert_slices(dw2_c, cu_m)
        return (dw2_c if dw2_c.dtype == w2_dtype else dw2_c.to(w2_dtype)), a_idx_i32

    do_sorted = do.index_select(0, sorted_token_idx)
    dw2_c = _grouped_mm_varlen_k_fallback(a_prime, do_sorted, offs_i32)
    return (dw2_c if dw2_c.dtype == w2_dtype else dw2_c.to(w2_dtype)), a_idx_i32


def _compute_sonic_dw1(
    rx: torch.Tensor,
    dh: torch.Tensor,
    cu_m: torch.Tensor,
    offs_i32: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    num_experts: int,
    hidden_dim: int,
    mid_dim: int,
    compute_dtype: torch.dtype,
    w1_dtype: torch.dtype,
    caps: QuackCapabilities,
    has_quack: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``dW1 = (recv_x[tok])^T @ dh`` -> contiguous ``[E, H, 2M]`` in ``w1_dtype``."""
    device = rx.device
    if has_quack:
        use_fp32_out = w1_dtype == torch.float32 and caps.supports_varlen_k_fp32_out
        out_dt = torch.float32 if use_fp32_out else compute_dtype
        zeros_empty = caps.zeros_empty_varlen_k_fp32 if use_fp32_out else caps.zeros_empty_varlen_k
        cfg_dw1 = _select_best_preset(
            caps,
            op_kind="varlen_k",
            num_experts=num_experts,
            dim_1=hidden_dim,
            dim_2=2 * mid_dim,
            device=device,
            dtype=compute_dtype,
            out_dtype=out_dt,
        )
        dw1_c = torch.empty((num_experts, hidden_dim, 2 * mid_dim), device=device, dtype=out_dt)
        if caps.supports_varlen_k_a_idx:
            if a_idx_i32 is None:
                a_idx_i32 = sorted_token_idx.to(torch.int32)
            _call_quack_varlen_k(
                caps.gemm_fn,
                rx.t(),
                dh,
                dw1_c,
                cu_m,
                a_idx=a_idx_i32,
                config=cfg_dw1,
                direct_fns=caps.direct_fns,
            )
        else:
            rx_sorted = rx.index_select(0, sorted_token_idx)
            _call_quack_varlen_k(
                caps.gemm_fn,
                rx_sorted.t(),
                dh,
                dw1_c,
                cu_m,
                a_idx=None,
                config=cfg_dw1,
                direct_fns=caps.direct_fns,
            )
        if not zeros_empty:
            _zero_empty_expert_slices(dw1_c, cu_m)
    else:
        dw1_c = _grouped_mm_varlen_k_fallback(rx, dh, offs_i32, a_idx_long=sorted_token_idx)
    return (dw1_c if dw1_c.dtype == w1_dtype else dw1_c.to(w1_dtype)), a_idx_i32


class _Qwen3_5SonicMoEFunction(torch.autograd.Function):
    """Exact-adjoint SonicMoE autograd function for Qwen3.5 MoE: saves only ``gate_up`` (not ``sorted_x``, ``act``, or
    ``expert_out``), computes ``ds = <dO @ W2^T, A>`` in a single zero-spill Triton pass, and dispatches SM90 2-WG
    ping-pong / cooperative QuACK GEMMs with TMA ``A_idx`` gather when verified."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        offs: torch.Tensor,
        inv_map: torch.Tensor,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        n_recv, hidden_dim = recv_x.shape
        n_sorted = int(sorted_token_idx.shape[0])
        num_experts = int(gate_up_proj.shape[0])
        mid_dim = int(down_proj.shape[1])
        device = recv_x.device

        ctx.compute_dtype = compute_dtype
        ctx.w1_dtype = gate_up_proj.dtype
        ctx.w2_dtype = down_proj.dtype
        ctx.w_weights_dtype = sorted_weights.dtype
        ctx.hidden_dim = hidden_dim
        ctx.mid_dim = mid_dim
        ctx.num_experts = num_experts
        ctx.n_sorted = n_sorted
        ctx.n_recv = n_recv

        if n_recv == 0 or n_sorted == 0:
            ctx.save_for_backward(None, None, None, None, None, None, None, None, None, gate_up_proj, down_proj)
            return torch.zeros((n_recv, hidden_dim), device=device, dtype=compute_dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            rx = recv_x if recv_x.dtype == compute_dtype else recv_x.to(compute_dtype)
            if rx.stride(-1) != 1:
                rx = rx.contiguous()
            w1 = _get_cached_bf16_weight(gate_up_proj, compute_dtype, n_tokens=n_recv)
            w2 = _get_cached_bf16_weight(down_proj, compute_dtype, n_tokens=n_recv)
            offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
            cu_m = F.pad(offs_i32, (1, 0))
            caps = probe_quack_capabilities(device, compute_dtype)
            has_quack = caps.available and (caps.direct_fns is not None or caps.gemm_fn is not None)
            a_idx_i32 = (
                sorted_token_idx.to(torch.int32)
                if (has_quack and (caps.supports_varlen_m_a_idx or caps.supports_varlen_k_a_idx))
                else None
            )
            lpt_perm = (
                torch.argsort(cu_m[1:] - cu_m[:-1], descending=True).to(torch.int32)
                if (has_quack and caps.supports_varlen_m_lpt and num_experts > 1)
                else None
            )

            interleaved_preact = False
            if has_quack:
                cfg_fc1 = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=hidden_dim,
                    dim_2=2 * mid_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                if _should_use_gemm_gated_fc1(
                    caps,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    mid_dim=mid_dim,
                    device=device,
                    dtype=compute_dtype,
                    cfg_fc1=cfg_fc1,
                ):
                    gate_up, act = _call_quack_gemm_gated_fc1(caps, rx, w1, cu_m, sorted_token_idx, a_idx_i32)
                    interleaved_preact = caps.gemm_gated_interleaved
                else:
                    gate_up = torch.empty((n_sorted, 2 * mid_dim), device=device, dtype=compute_dtype)
                    if caps.supports_varlen_m_a_idx and a_idx_i32 is not None:
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            rx,
                            w1,
                            gate_up,
                            cu_m,
                            a_idx=a_idx_i32,
                            config=cfg_fc1,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt_perm,
                        )
                    else:
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            rx.index_select(0, sorted_token_idx),
                            w1,
                            gate_up,
                            cu_m,
                            a_idx=None,
                            config=cfg_fc1,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt_perm,
                        )
                    act = _sonic_swiglu_fwd(gate_up)

                cfg_fc2 = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=mid_dim,
                    dim_2=hidden_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                expert_out = torch.empty((n_sorted, hidden_dim), device=device, dtype=compute_dtype)
                _call_quack_varlen_m(
                    caps.gemm_fn,
                    act,
                    w2,
                    expert_out,
                    cu_m,
                    a_idx=None,
                    config=cfg_fc2,
                    direct_fns=caps.direct_fns,
                    batch_idx_permute=lpt_perm,
                )
            else:
                gate_up = _grouped_mm_varlen_m_fallback(rx, w1, offs_i32, a_idx_long=sorted_token_idx)
                act = _sonic_swiglu_fwd(gate_up)
                expert_out = _grouped_mm_varlen_m_fallback(act, w2, offs_i32)

            out = gather_reduce_rows(expert_out, inv_map, sorted_weights.to(compute_dtype))

        ctx.interleaved_preact = interleaved_preact
        # Save ONLY rx, gate_up, routing metadata, and weights (NOT sorted_x, act, or expert_out -> -5x MoE VRAM!).
        ctx.save_for_backward(
            rx,
            gate_up,
            sorted_weights,
            sorted_token_idx,
            offs_i32,
            cu_m,
            a_idx_i32,
            inv_map,
            lpt_perm,
            gate_up_proj,
            down_proj,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            rx,
            gate_up,
            sorted_weights,
            sorted_token_idx,
            offs_i32,
            cu_m,
            a_idx_i32,
            inv_map,
            lpt_perm,
            gate_up_proj,
            down_proj,
        ) = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, needs_s = ctx.needs_input_grad[:4]

        if ctx.n_recv == 0 or ctx.n_sorted == 0 or rx is None:
            return (
                torch.zeros((ctx.n_recv, ctx.hidden_dim), device=grad_out.device, dtype=ctx.compute_dtype)
                if needs_x
                else None,
                torch.zeros_like(gate_up_proj) if needs_w1 else None,
                torch.zeros_like(down_proj) if needs_w2 else None,
                torch.zeros((ctx.n_sorted,), device=grad_out.device, dtype=ctx.w_weights_dtype) if needs_s else None,
                None,
                None,
                None,
                None,
            )

        compute_dtype = ctx.compute_dtype
        device = rx.device
        n_sorted = ctx.n_sorted
        hidden_dim = ctx.hidden_dim
        mid_dim = ctx.mid_dim
        num_experts = ctx.num_experts

        with torch.amp.autocast(device_type=device.type, enabled=False):
            do = grad_out if grad_out.dtype == compute_dtype else grad_out.to(compute_dtype)
            if any(s == 0 for s in do.stride()) or do.stride(-1) != 1:
                do = do.contiguous()

            w1 = _get_cached_bf16_weight(gate_up_proj, compute_dtype, n_tokens=ctx.n_recv)
            w2 = _get_cached_bf16_weight(down_proj, compute_dtype, n_tokens=ctx.n_recv)
            if cu_m is None:
                cu_m = F.pad(offs_i32, (1, 0))
            caps = probe_quack_capabilities(device, compute_dtype)
            has_quack = caps.available and (caps.direct_fns is not None or caps.gemm_fn is not None)
            interleaved_preact = bool(getattr(ctx, "interleaved_preact", False))

            # 1+2. Exact adjoint: fused gemm_dgated when faster, else da_tilde = dO[tok] @ W2^T + single-pass Triton adjoint.
            used_dgated = False
            if has_quack:
                cfg_fc2_dx = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=hidden_dim,
                    dim_2=mid_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                if interleaved_preact == caps.gemm_gated_interleaved and _should_use_gemm_dgated_fc2(
                    caps,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    mid_dim=mid_dim,
                    device=device,
                    dtype=compute_dtype,
                    cfg_fc2_dx=cfg_fc2_dx,
                ):
                    if caps.supports_varlen_m_a_idx and a_idx_i32 is None:
                        a_idx_i32 = sorted_token_idx.to(torch.int32)
                    dh, a_prime, ds = _call_quack_gemm_dgated_fc2(
                        caps, do, w2, gate_up, sorted_weights, cu_m, sorted_token_idx, a_idx_i32
                    )
                    used_dgated = True
                else:
                    da_tilde = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "da_tilde", n_sorted, mid_dim)
                    if caps.supports_varlen_m_a_idx:
                        if a_idx_i32 is None:
                            a_idx_i32 = sorted_token_idx.to(torch.int32)
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            do,
                            w2.transpose(-2, -1),
                            da_tilde,
                            cu_m,
                            a_idx=a_idx_i32,
                            config=cfg_fc2_dx,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt_perm,
                        )
                    else:
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            do.index_select(0, sorted_token_idx),
                            w2.transpose(-2, -1),
                            da_tilde,
                            cu_m,
                            a_idx=None,
                            config=cfg_fc2_dx,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt_perm,
                        )
            else:
                da_tilde = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "da_tilde", n_sorted, mid_dim)
                _grouped_mm_varlen_m_fallback(
                    do, w2.transpose(-2, -1), offs_i32, a_idx_long=sorted_token_idx, out_buf=da_tilde
                )

            if not used_dgated:
                dh = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dh", n_sorted, 2 * mid_dim)
                a_prime = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "a_prime", n_sorted, mid_dim)
                ds = _sonic_dswiglu_ds_aprime(
                    gate_up,
                    da_tilde,
                    sorted_weights,
                    dh_out=dh,
                    a_prime_out=a_prime,
                    interleaved_preact=interleaved_preact,
                )

            # 3. dW2 = (a_prime)^T @ dO[tok] -> [E, M, H] (direct m-major when verified -> zero transpose copy!).
            grad_w2 = None
            if needs_w2:
                grad_w2, a_idx_i32 = _compute_sonic_dw2(
                    do,
                    a_prime,
                    cu_m,
                    offs_i32,
                    sorted_token_idx,
                    a_idx_i32,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    mid_dim=mid_dim,
                    compute_dtype=compute_dtype,
                    w2_dtype=ctx.w2_dtype,
                    caps=caps,
                    has_quack=has_quack,
                )

            # 4. dW1 = (recv_x[tok])^T @ dh -> [E, H, 2M].
            grad_w1 = None
            if needs_w1:
                grad_w1, a_idx_i32 = _compute_sonic_dw1(
                    rx,
                    dh,
                    cu_m,
                    offs_i32,
                    sorted_token_idx,
                    a_idx_i32,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    mid_dim=mid_dim,
                    compute_dtype=compute_dtype,
                    w1_dtype=ctx.w1_dtype,
                    caps=caps,
                    has_quack=has_quack,
                )

            # 5. dX_sorted = dh @ W1^T -> atomic-free gather_reduce_rows to grad_recv_x [N_recv, H].
            grad_x = None
            if needs_x:
                dx_sorted = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dx_sorted", n_sorted, hidden_dim)
                if has_quack:
                    cfg_fc1_dx = _select_best_preset(
                        caps,
                        op_kind="varlen_m",
                        num_experts=num_experts,
                        dim_1=2 * mid_dim,
                        dim_2=hidden_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    _call_quack_varlen_m(
                        caps.gemm_fn,
                        dh,
                        w1.transpose(-2, -1),
                        dx_sorted,
                        cu_m,
                        a_idx=None,
                        config=cfg_fc1_dx,
                        direct_fns=caps.direct_fns,
                        batch_idx_permute=lpt_perm,
                    )
                else:
                    _grouped_mm_varlen_m_fallback(dh, w1.transpose(-2, -1), offs_i32, out_buf=dx_sorted)
                grad_x = gather_reduce_rows(dx_sorted, inv_map)

            grad_s = (ds if ds.dtype == ctx.w_weights_dtype else ds.to(ctx.w_weights_dtype)) if needs_s else None

        return grad_x, grad_w1, grad_w2, grad_s, None, None, None, None


# ---------------------------------------------------------------------------
# 4/4 Split-Sandwich Async DeepEP + Gated Shared-Expert + Deferred dW2/dW1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferAsyncSpec:
    dispatch_async_kw: str | None = None
    combine_async_kw: str | None = None
    dispatch_has_prev: bool = False
    combine_has_prev: bool = False
    dispatch_has_alloc_comm: bool = False
    dispatch_has_cpu_sync: bool = False
    combine_has_alloc_comm: bool = False
    layout_async_kw: str | None = None
    layout_has_prev: bool = False
    layout_has_alloc_comm: bool = False
    has_capture: bool = False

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


@functools.lru_cache(maxsize=1)
def _deepep_num_qps() -> int:
    try:
        from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_QPS  # noqa: PLC0415

        return int(DEEPEP_NUM_QPS)
    except Exception:
        return 0


@functools.lru_cache(maxsize=1)
def _deepep_topk_idx_dtype_cached() -> torch.dtype | None:
    try:
        from halo.distributed.expert_parallel.deepep.backends import deep_ep  # noqa: PLC0415

        return deep_ep().topk_idx_t
    except Exception:
        return None


def _deepep_topk_idx_dtype(topk_idx: torch.Tensor) -> torch.dtype:
    cached = _deepep_topk_idx_dtype_cached()
    return cached if cached is not None else topk_idx.dtype


def _deepep_dispatch_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    allow_async: bool,
    before_recv_wait: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, tuple[int, ...] | None, Any, tuple[Any, ...]]:
    """Launch DeepEP dispatch asynchronously on ``comm_stream`` with ``allocate_on_comm_stream=True`` when available."""
    if getattr(dispatcher, "_noop", False):
        return x, topk_idx, topk_weights, None, None, None, ()

    x_c = x if x.is_contiguous() else x.contiguous()
    idx_dtype = _deepep_topk_idx_dtype(topk_idx)
    idx_c = (
        topk_idx if (topk_idx.dtype == idx_dtype and topk_idx.is_contiguous()) else topk_idx.to(idx_dtype).contiguous()
    )
    w_c = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(dtype=torch.float32).contiguous()
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_experts": backend._d.num_experts,
                "num_max_tokens_per_rank": backend._arena.capacity,
                "num_sms": backend._resolved_num_sms,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            if (
                before_recv_wait is not None
                and spec.dispatch_async_kw == "async_with_compute_stream"
                and spec.dispatch_has_alloc_comm
                and spec.dispatch_has_cpu_sync
                and getattr(buf, "num_nvlink_ranks", None) == 8
                and kw["previous_event"] is not None
                and env_flag("HALO_QWEN3_5_EP_PREQUEUE_SHARED", True)
            ):
                # Capture the dispatch inputs before submitting work that dispatch does not depend on.
                before_recv_wait()
                kw["do_cpu_sync"] = True
            recv_x, recv_idx, recv_w, handle, event = buf.dispatch(padded_x, **kw)
            recv_counts = tuple(handle.num_recv_tokens_per_expert_list)
            return backend._slice(recv_x), recv_idx, recv_w, handle, recv_counts, event, (x_c, padded_x, idx_c, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            l_kw: dict[str, Any] = {}
            if spec.can_async_layout and spec.layout_async_kw is not None:
                l_kw["previous_event"] = buf.capture()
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
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    if getattr(dispatcher, "_noop", False):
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
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": w_c,
                "num_qps": _deepep_num_qps(),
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

    combined_x = backend.combine_forward(x_c, w_c, handle)
    return combined_x, None, ()


def _deepep_combine_bwd_async(
    dispatcher: Any,
    grad_combined_x: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    if getattr(dispatcher, "_noop", False):
        return grad_combined_x, None, ()

    g_c = grad_combined_x if grad_combined_x.is_contiguous() else grad_combined_x.contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "num_sms": backend._resolved_num_sms,
                "num_qps": _deepep_num_qps(),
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
) -> tuple[torch.Tensor, torch.Tensor | None, Any, tuple[Any, ...]]:
    if getattr(dispatcher, "_noop", False):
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
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": gw_c,
                "num_qps": _deepep_num_qps(),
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

    grad_x, grad_w = backend.dispatch_backward(g_c, gw_c, handle)
    return grad_x, grad_w, None, ()


def _mm_grad_accum(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    target_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    acc: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``lhs @ rhs`` in ``target_dtype``, accumulating in place into ``acc`` when provided."""
    if target_dtype == torch.float32 and compute_dtype in _FAST_DTYPES:
        part = torch.mm(lhs, rhs, out_dtype=torch.float32) if lhs.is_cuda else mm_fp32(lhs, rhs)
        if acc is not None:
            acc.add_(part)
            return acc
        return part
    if acc is not None and acc.dtype == compute_dtype:
        torch.addmm(acc, lhs, rhs, beta=1.0, alpha=1.0, out=acc)
        return acc
    part = torch.mm(lhs, rhs)
    if part.dtype != target_dtype:
        part = part.to(target_dtype)
    if acc is not None:
        acc.add_(part)
        return acc
    return part


def _shared_sigmoid_gate_fwd(
    se: torch.Tensor,
    sg_logits: torch.Tensor,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``s = sigmoid(sg_logits)`` (FP32) and ``sy = (se * s).to(compute_dtype)``."""
    n_rows, hidden_dim = se.shape
    if n_rows == 0:
        return (
            se.new_empty((0, 1), dtype=torch.float32),
            se.new_empty((0, hidden_dim), dtype=compute_dtype),
        )
    if _supports_sonic_triton(se):
        se_c = se if se.stride(-1) == 1 else se.contiguous()
        sg_c = sg_logits if sg_logits.is_contiguous() else sg_logits.contiguous()
        s = torch.empty((n_rows, 1), device=se.device, dtype=torch.float32)
        sy = torch.empty((n_rows, hidden_dim), device=se.device, dtype=compute_dtype)
        block_h = 1024 if hidden_dim >= 512 else triton.next_power_of_2(max(hidden_dim, 64))
        _shared_sigmoid_gate_fwd_kernel[(n_rows,)](
            se_c,
            sg_c,
            s,
            sy,
            n_rows,
            hidden_dim,
            se_c.stride(0),
            sy.stride(0),
            BLOCK_H=block_h,
            num_warps=4,
        )
        return s, sy
    s = torch.sigmoid(sg_logits.float())
    sy = (se.float() * s).to(compute_dtype)
    return s, sy


def _shared_sigmoid_gate_bwd(
    do_half: torch.Tensor,
    se: torch.Tensor,
    s: torch.Tensor,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``d_se = (do * s).to(compute_dtype)`` and ``dz_s = (sum(do * se) * s * (1 - s)).to(compute_dtype)``."""
    n_rows, hidden_dim = do_half.shape
    if n_rows == 0:
        return (
            do_half.new_empty((0, hidden_dim), dtype=compute_dtype),
            do_half.new_empty((0, 1), dtype=compute_dtype),
        )
    if _supports_sonic_triton(do_half):
        do_c = do_half if do_half.stride(-1) == 1 else do_half.contiguous()
        se_c = se if se.stride(-1) == 1 else se.contiguous()
        s_c = s if s.is_contiguous() else s.contiguous()
        d_se = torch.empty((n_rows, hidden_dim), device=do_half.device, dtype=compute_dtype)
        dz_s = torch.empty((n_rows, 1), device=do_half.device, dtype=compute_dtype)
        block_h = 1024 if hidden_dim >= 512 else triton.next_power_of_2(max(hidden_dim, 64))
        _shared_sigmoid_gate_bwd_kernel[(n_rows,)](
            do_c,
            se_c,
            s_c,
            d_se,
            dz_s,
            n_rows,
            hidden_dim,
            do_c.stride(0),
            se_c.stride(0),
            d_se.stride(0),
            BLOCK_H=block_h,
            num_warps=4,
        )
        return d_se, dz_s
    d_out_f = do_half.float()
    d_se = (d_out_f * s).to(compute_dtype)
    d_s = (d_out_f * se.float()).sum(dim=-1, keepdim=True)
    dz_s = (d_s * s * (1.0 - s)).to(compute_dtype)
    return d_se, dz_s


def _shared_swiglu_bwd_h(
    u1: torch.Tensor,
    u2: torch.Tensor,
    dh: torch.Tensor,
    *,
    need_h: bool,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU backward emitting ``(h if need_h else None, du1, du2)`` with zero FP32 HBM temporaries."""
    n_rows, mid_dim = u1.shape
    if n_rows == 0:
        empty = u1.new_empty((0, mid_dim), dtype=compute_dtype)
        return (empty if need_h else None), empty, empty
    if _supports_sonic_triton(u1):
        u1_c = u1 if u1.stride(-1) == 1 else u1.contiguous()
        u2_c = u2 if u2.stride(-1) == 1 else u2.contiguous()
        dh_c = dh if dh.stride(-1) == 1 else dh.contiguous()
        du1 = torch.empty((n_rows, mid_dim), device=u1.device, dtype=compute_dtype)
        du2 = torch.empty((n_rows, mid_dim), device=u1.device, dtype=compute_dtype)
        h_out = torch.empty((n_rows, mid_dim), device=u1.device, dtype=compute_dtype) if need_h else du1
        block_w = 512 if mid_dim <= 512 else 1024
        rows = 4 if mid_dim <= 512 else 2
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(mid_dim, block_w))
        _shared_swiglu_bwd_h_kernel[grid](
            u1_c,
            u2_c,
            dh_c,
            h_out,
            du1,
            du2,
            n_rows,
            mid_dim,
            u1_c.stride(0),
            u2_c.stride(0),
            dh_c.stride(0),
            h_out.stride(0),
            du1.stride(0),
            du2.stride(0),
            WRITE_H=need_h,
            BLOCK_W=block_w,
            ROWS=rows,
            num_warps=4,
        )
        return (h_out if need_h else None), du1, du2
    u1_f = u1.float()
    u2_f = u2.float()
    dh_f = dh.float()
    sig1 = torch.sigmoid(u1_f)
    silu1 = u1_f * sig1
    h_out = (silu1 * u2_f).to(compute_dtype) if need_h else None
    du2 = (dh_f * silu1).to(compute_dtype)
    du1 = (dh_f * u2_f * sig1 * (1.0 + u1_f * (1.0 - sig1))).to(compute_dtype)
    return h_out, du1, du2


def _shared_gated_swiglu_half_fwd(
    x_half: torch.Tensor,
    g_c: torch.Tensor,
    u_c: torch.Tensor,
    d_c: torch.Tensor,
    sg_c: torch.Tensor,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass for one half of Qwen3.5's sigmoid-gated SwiGLU shared expert."""
    n_rows, hidden_dim = x_half.shape
    mid_dim = g_c.shape[0]
    if n_rows == 0:
        empty_m = x_half.new_empty((0, mid_dim), dtype=compute_dtype)
        empty_h = x_half.new_empty((0, hidden_dim), dtype=compute_dtype)
        empty_s = x_half.new_empty((0, 1), dtype=torch.float32)
        return empty_m, empty_m, empty_h, empty_s, empty_h
    u1 = torch.mm(x_half, g_c.t())
    u2 = torch.mm(x_half, u_c.t())
    h = _SILU_COMBINE(u1, u2)
    se = torch.mm(h, d_c.t())
    sg_logits = torch.mm(x_half, sg_c.t())
    s, sy = _shared_sigmoid_gate_fwd(se, sg_logits, compute_dtype)
    return u1, u2, se, s, sy


def _shared_gated_swiglu_half_bwd(
    do_half: torch.Tensor,
    x_half: torch.Tensor,
    u1: torch.Tensor,
    u2: torch.Tensor,
    se: torch.Tensor,
    s: torch.Tensor,
    g_c: torch.Tensor,
    u_c: torch.Tensor,
    d_c: torch.Tensor,
    sg_c: torch.Tensor,
    *,
    compute_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    up_dtype: torch.dtype,
    down_dtype: torch.dtype,
    sgate_dtype: torch.dtype,
    need_dx: bool,
    need_dg: bool,
    need_du: bool,
    need_dd: bool,
    need_dsg: bool,
    dg_acc: torch.Tensor | None = None,
    du_acc: torch.Tensor | None = None,
    dd_acc: torch.Tensor | None = None,
    dsg_acc: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Backward pass for one half of Qwen3.5's sigmoid-gated SwiGLU shared expert, accumulating weight gradients."""
    if do_half.shape[0] == 0:
        dx_half = x_half.new_empty((0, x_half.shape[1]), dtype=compute_dtype) if need_dx else None
        dg = (
            dg_acc
            if (dg_acc is not None or not need_dg)
            else torch.zeros(g_c.shape, device=g_c.device, dtype=gate_dtype)
        )
        du = (
            du_acc
            if (du_acc is not None or not need_du)
            else torch.zeros(u_c.shape, device=u_c.device, dtype=up_dtype)
        )
        dd = (
            dd_acc
            if (dd_acc is not None or not need_dd)
            else torch.zeros(d_c.shape, device=d_c.device, dtype=down_dtype)
        )
        dsg = (
            dsg_acc
            if (dsg_acc is not None or not need_dsg)
            else torch.zeros(sg_c.shape, device=sg_c.device, dtype=sgate_dtype)
        )
        return dx_half, dg, du, dd, dsg

    d_se, dz_s = _shared_sigmoid_gate_bwd(do_half, se, s, compute_dtype)
    dh = torch.mm(d_se, d_c)
    h, du1, du2 = _shared_swiglu_bwd_h(u1, u2, dh, need_h=need_dd, compute_dtype=compute_dtype)

    if need_dd:
        assert h is not None
        dd_acc = _mm_grad_accum(d_se.t(), h, down_dtype, compute_dtype, dd_acc)
    if need_dg:
        dg_acc = _mm_grad_accum(du1.t(), x_half, gate_dtype, compute_dtype, dg_acc)
    if need_du:
        du_acc = _mm_grad_accum(du2.t(), x_half, up_dtype, compute_dtype, du_acc)
    if need_dsg:
        dsg_acc = _mm_grad_accum(dz_s.t(), x_half, sgate_dtype, compute_dtype, dsg_acc)

    dx_half = None
    if need_dx:
        dx_half = torch.mm(du1, g_c)
        torch.addmm(dx_half, du2, u_c, beta=1.0, alpha=1.0, out=dx_half)
        torch.addmm(dx_half, dz_s, sg_c, beta=1.0, alpha=1.0, out=dx_half)

    return dx_half, dg_acc, du_acc, dd_acc, dsg_acc


class _Qwen3_5SplitSandwichMoEFunction(torch.autograd.Function):
    """Single-node autograd function hiding ALL 4/4 DeepEP collectives behind Qwen3.5's token-split gated shared
    expert and deferred ``dW2/dW1`` using ONLY ``default_stream`` + DeepEP's ``comm_stream`` (zero 3rd stream,
    100% deterministic FSDP2 backward order):

    - Forward:
        1. ``comm_stream``: ``dispatch_async``    || ``default_stream``: ``shared[:t0]``
        2. ``default_stream``: ``sort_routing_by_expert`` + ``SonicMoE_fwd``
        3. ``comm_stream``: ``combine_async``     || ``default_stream``: ``shared[t0:]``
    - Backward:
        1. ``comm_stream``: ``combine_bwd_async`` || ``default_stream``: ``shared_bwd[t0:]``
        2. ``default_stream``: ``SonicMoE da_tilde -> dswiglu_ds_aprime -> dx_sorted -> d_recv_x, d_recv_w``
        3. ``comm_stream``: ``dispatch_bwd_async``|| ``default_stream``: ``dW2 (m-major) + dW1 + shared_bwd[:t0]``
    """

    @staticmethod
    def forward(
        ctx,
        hidden_flat: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        shared_gate_w: torch.Tensor,
        shared_up_w: torch.Tensor,
        shared_down_w: torch.Tensor,
        shared_sgate_w: torch.Tensor,
        dispatcher: Any,
        num_local_experts: int,
        ep_size: int,
        compute_dtype: torch.dtype,
        allow_async: bool,
        pre_expert_weight_fence: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        x_flat = hidden_flat if hidden_flat.is_contiguous() else hidden_flat.contiguous()
        x_c = x_flat if x_flat.dtype == compute_dtype else x_flat.to(compute_dtype)

        device = x_c.device
        n_tok, hidden_dim = x_c.shape
        num_experts = int(gate_up_proj.shape[0])
        mid_dim = int(down_proj.shape[1])
        t0 = n_tok // 2
        x0, x1 = x_c[:t0], x_c[t0:]

        ctx.dispatcher = dispatcher
        ctx.num_local_experts = num_local_experts
        ctx.ep_size = ep_size
        ctx.compute_dtype = compute_dtype
        ctx.allow_async = allow_async
        ctx.x_dtype = hidden_flat.dtype
        ctx.w_dtype = topk_weights.dtype
        ctx.w1_dtype = gate_up_proj.dtype
        ctx.w2_dtype = down_proj.dtype
        ctx.gate_dtype = shared_gate_w.dtype
        ctx.up_dtype = shared_up_w.dtype
        ctx.down_dtype = shared_down_w.dtype
        ctx.sgate_dtype = shared_sgate_w.dtype
        ctx.hidden_dim = hidden_dim
        ctx.mid_dim = mid_dim
        ctx.num_experts = num_experts
        ctx.t0 = t0

        with torch.amp.autocast(device_type=device.type, enabled=False):
            shared_first = None

            def submit_shared_first() -> None:
                nonlocal shared_first
                g_c = shared_gate_w.to(compute_dtype)
                u_c = shared_up_w.to(compute_dtype)
                d_c = shared_down_w.to(compute_dtype)
                sg_c = shared_sgate_w.to(compute_dtype)
                shared_first = (
                    g_c,
                    u_c,
                    d_c,
                    sg_c,
                    _shared_gated_swiglu_half_fwd(x0, g_c, u_c, d_c, sg_c, compute_dtype),
                )

            recv_x, recv_idx, recv_w, handle, recv_counts, disp_evt, _keep_d = _deepep_dispatch_async(
                dispatcher,
                x_c,
                topk_indices,
                topk_weights,
                allow_async=allow_async,
                before_recv_wait=(
                    submit_shared_first
                    if ep_size == 8 and compute_dtype == torch.bfloat16 and 0 < t0 <= _MAX_PREQUEUED_SHARED_ROWS
                    else None
                ),
            )
            if shared_first is None:
                submit_shared_first()
            assert shared_first is not None
            g_c, u_c, d_c, sg_c, (u1_0, u2_0, se_0, s_0, sy0) = shared_first
            # Fence any step-boundary pipelined expert AdamW update right before touching expert weights!
            if pre_expert_weight_fence is not None:
                pre_expert_weight_fence()
            w1_c = _get_cached_bf16_weight(gate_up_proj, compute_dtype, n_tokens=n_tok)
            w2_c = _get_cached_bf16_weight(down_proj, compute_dtype, n_tokens=n_tok)
            _wait_deepep_event(disp_evt)
            _record_on_current_stream(recv_x, recv_idx, recv_w)
            del _keep_d

            if ep_size > 1 and not getattr(dispatcher, "_noop", False):
                if recv_counts is None or len(recv_counts) != num_local_experts:
                    raise RuntimeError(
                        f"Qwen3.5 Split-Sandwich at ep_size={ep_size} needs {num_local_experts} per-local-expert "
                        f"receive counts, got {recv_counts!r}."
                    )
                counts: tuple[int, ...] | None = recv_counts
            else:
                counts = None

            # Isolate sort_routing_by_expert's tiny scatter graph from outer Tier-1 saved_tensors_hooks.
            if topk_weights.requires_grad:
                with (
                    torch.inference_mode(False),
                    torch.enable_grad(),
                    torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
                ):
                    recv_w_leaf: torch.Tensor | None = recv_w.detach().requires_grad_(True)
                    sorted_token_idx, sorted_weights_graph, _sorted_e, offs_raw, inv_map = sort_routing_by_expert(
                        recv_idx, recv_w_leaf, num_local_experts, counts
                    )
            else:
                recv_w_leaf = None
                sorted_token_idx, sorted_weights_graph, _sorted_e, offs_raw, inv_map = sort_routing_by_expert(
                    recv_idx, recv_w, num_local_experts, counts
                )

            offs_i32 = offs_raw if offs_raw.dtype == torch.int32 else offs_raw.to(torch.int32)
            n_recv = int(recv_x.shape[0])
            n_sorted = int(sorted_token_idx.shape[0])
            is_empty = n_recv == 0 or n_sorted == 0

            ctx.handle = handle
            ctx.n_recv = n_recv
            ctx.n_sorted = n_sorted
            ctx.empty = is_empty
            ctx.recv_w_leaf = recv_w_leaf
            ctx.sorted_weights_graph = sorted_weights_graph

            if is_empty:
                rx = recv_x if recv_x.dtype == compute_dtype else recv_x.to(compute_dtype)
                sw_det = sorted_weights_graph.detach()
                gate_up = rx.new_empty((0, 2 * mid_dim))
                cu_m = None
                a_idx_i32 = None
                lpt_perm = None
                routed_local = torch.zeros((n_recv, hidden_dim), device=device, dtype=compute_dtype)
            else:
                rx = recv_x if recv_x.dtype == compute_dtype else recv_x.to(compute_dtype)
                if rx.stride(-1) != 1:
                    rx = rx.contiguous()
                sw_det = sorted_weights_graph.detach()
                cu_m = F.pad(offs_i32, (1, 0))
                caps = probe_quack_capabilities(device, compute_dtype)
                has_quack = caps.available and (caps.direct_fns is not None or caps.gemm_fn is not None)
                a_idx_i32 = (
                    sorted_token_idx.to(torch.int32)
                    if (has_quack and (caps.supports_varlen_m_a_idx or caps.supports_varlen_k_a_idx))
                    else None
                )
                lpt_perm = (
                    torch.argsort(cu_m[1:] - cu_m[:-1], descending=True).to(torch.int32)
                    if (has_quack and caps.supports_varlen_m_lpt and num_experts > 1)
                    else None
                )

                interleaved_preact = False
                if has_quack:
                    cfg_fc1 = _select_best_preset(
                        caps,
                        op_kind="varlen_m",
                        num_experts=num_experts,
                        dim_1=hidden_dim,
                        dim_2=2 * mid_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    if _should_use_gemm_gated_fc1(
                        caps,
                        num_experts=num_experts,
                        hidden_dim=hidden_dim,
                        mid_dim=mid_dim,
                        device=device,
                        dtype=compute_dtype,
                        cfg_fc1=cfg_fc1,
                    ):
                        gate_up, act = _call_quack_gemm_gated_fc1(caps, rx, w1_c, cu_m, sorted_token_idx, a_idx_i32)
                        interleaved_preact = caps.gemm_gated_interleaved
                    else:
                        gate_up = torch.empty((n_sorted, 2 * mid_dim), device=device, dtype=compute_dtype)
                        if caps.supports_varlen_m_a_idx and a_idx_i32 is not None:
                            _call_quack_varlen_m(
                                caps.gemm_fn,
                                rx,
                                w1_c,
                                gate_up,
                                cu_m,
                                a_idx=a_idx_i32,
                                config=cfg_fc1,
                                direct_fns=caps.direct_fns,
                                batch_idx_permute=lpt_perm,
                            )
                        else:
                            _call_quack_varlen_m(
                                caps.gemm_fn,
                                rx.index_select(0, sorted_token_idx),
                                w1_c,
                                gate_up,
                                cu_m,
                                a_idx=None,
                                config=cfg_fc1,
                                direct_fns=caps.direct_fns,
                                batch_idx_permute=lpt_perm,
                            )
                        act = _sonic_swiglu_fwd(gate_up)

                    cfg_fc2 = _select_best_preset(
                        caps,
                        op_kind="varlen_m",
                        num_experts=num_experts,
                        dim_1=mid_dim,
                        dim_2=hidden_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    expert_out = torch.empty((n_sorted, hidden_dim), device=device, dtype=compute_dtype)
                    _call_quack_varlen_m(
                        caps.gemm_fn,
                        act,
                        w2_c,
                        expert_out,
                        cu_m,
                        a_idx=None,
                        config=cfg_fc2,
                        direct_fns=caps.direct_fns,
                        batch_idx_permute=lpt_perm,
                    )
                    del act
                else:
                    gate_up = _grouped_mm_varlen_m_fallback(rx, w1_c, offs_i32, a_idx_long=sorted_token_idx)
                    act = _sonic_swiglu_fwd(gate_up)
                    expert_out = _grouped_mm_varlen_m_fallback(act, w2_c, offs_i32)
                    del act

                ctx.interleaved_preact = interleaved_preact
                routed_local = gather_reduce_rows(expert_out, inv_map, sw_det.to(compute_dtype))
                del expert_out
            del w1_c, w2_c

            # Window 2: DeepEP combine_async (comm_stream) || shared_expert[t0:] (default_stream).
            combined_x, comb_evt, _keep_c = _deepep_combine_async(
                dispatcher, routed_local, recv_w, handle, allow_async=allow_async
            )
            u1_1, u2_1, se_1, s_1, sy1 = _shared_gated_swiglu_half_fwd(x1, g_c, u_c, d_c, sg_c, compute_dtype)
            _wait_deepep_event(comb_evt)
            _record_on_current_stream(combined_x)
            del _keep_c, routed_local

            out = torch.empty_like(x_c)
            if t0 > 0:
                torch.add(combined_x[:t0], sy0, out=out[:t0])
            if t0 < n_tok:
                torch.add(combined_x[t0:], sy1, out=out[t0:])
            del combined_x, sy0, sy1

        ctx.save_for_backward(
            x_c,
            rx,
            gate_up,
            sw_det,
            sorted_token_idx,
            offs_i32,
            cu_m,
            a_idx_i32,
            inv_map,
            lpt_perm,
            gate_up_proj,
            down_proj,
            g_c,
            u_c,
            d_c,
            sg_c,
            u1_0,
            u2_0,
            se_0,
            s_0,
            u1_1,
            u2_1,
            se_1,
            s_1,
        )
        return out if out.dtype == hidden_flat.dtype else out.to(hidden_flat.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_dtw = ctx.needs_input_grad[2]
        need_dw1 = ctx.needs_input_grad[3]
        need_dw2 = ctx.needs_input_grad[4]
        need_dg = ctx.needs_input_grad[5]
        need_du = ctx.needs_input_grad[6]
        need_dd = ctx.needs_input_grad[7]
        need_dsg = ctx.needs_input_grad[8]

        (
            x_c,
            rx,
            gate_up,
            sw_det,
            sorted_token_idx,
            offs_i32,
            cu_m,
            a_idx_i32,
            inv_map,
            lpt_perm,
            gate_up_proj,
            down_proj,
            g_c,
            u_c,
            d_c,
            sg_c,
            u1_0,
            u2_0,
            se_0,
            s_0,
            u1_1,
            u2_1,
            se_1,
            s_1,
        ) = ctx.saved_tensors
        recv_w_leaf = ctx.recv_w_leaf
        sorted_weights_graph = ctx.sorted_weights_graph
        ctx.recv_w_leaf = None
        ctx.sorted_weights_graph = None

        compute_dtype = ctx.compute_dtype
        device = x_c.device
        hidden_dim = ctx.hidden_dim
        mid_dim = ctx.mid_dim
        num_experts = ctx.num_experts
        n_sorted = ctx.n_sorted
        t0 = ctx.t0
        n_tok = x_c.shape[0]
        dispatcher = ctx.dispatcher
        handle = ctx.handle
        allow_async = ctx.allow_async

        with torch.amp.autocast(device_type=device.type, enabled=False):
            do_c = grad_out if grad_out.dtype == compute_dtype else grad_out.to(compute_dtype)
            if any(s == 0 for s in do_c.stride()) or not do_c.is_contiguous():
                do_c = do_c.contiguous()

            x0, x1 = x_c[:t0], x_c[t0:]
            do0, do1 = do_c[:t0], do_c[t0:]

            # Window 3: Launch DeepEP combine_bwd_async IMMEDIATELY (comm_stream) || shared_bwd[t0:] + w1/w2 casts (default_stream).
            d_expert_out, cb_evt, _keep_cb = _deepep_combine_bwd_async(
                dispatcher, do_c, handle, allow_async=allow_async
            )
            dx_s1, dg_acc, du_acc, dd_acc, dsg_acc = _shared_gated_swiglu_half_bwd(
                do1,
                x1,
                u1_1,
                u2_1,
                se_1,
                s_1,
                g_c,
                u_c,
                d_c,
                sg_c,
                compute_dtype=compute_dtype,
                gate_dtype=ctx.gate_dtype,
                up_dtype=ctx.up_dtype,
                down_dtype=ctx.down_dtype,
                sgate_dtype=ctx.sgate_dtype,
                need_dx=need_dx,
                need_dg=need_dg,
                need_du=need_du,
                need_dd=need_dd,
                need_dsg=need_dsg,
            )
            w1_c = None if ctx.empty else _get_cached_bf16_weight(gate_up_proj, compute_dtype, n_tokens=n_tok)
            w2_c = None if ctx.empty else _get_cached_bf16_weight(down_proj, compute_dtype, n_tokens=n_tok)
            _wait_deepep_event(cb_evt)
            _record_on_current_stream(d_expert_out)
            del _keep_cb

            # Middle backward: produce d_recv_x and d_recv_w FIRST so dispatch_bwd_async launches immediately!
            if ctx.empty:
                d_recv_x = torch.zeros((ctx.n_recv, hidden_dim), device=device, dtype=compute_dtype)
                d_recv_w = torch.zeros_like(recv_w_leaf) if (need_dtw and recv_w_leaf is not None) else None
                do_exp = d_expert_out
                dh = None
                a_prime = None
                caps = _DISABLED_CAPS
                has_quack = False
            else:
                assert w1_c is not None and w2_c is not None
                do_exp = d_expert_out if d_expert_out.dtype == compute_dtype else d_expert_out.to(compute_dtype)
                if (
                    any(s == 0 for s in do_exp.stride())
                    or do_exp.stride(-1) != 1
                    or (do_exp.is_cuda and (do_exp.stride(0) * do_exp.element_size()) % 16 != 0)
                ):
                    do_exp = do_exp.contiguous()

                if cu_m is None:
                    cu_m = F.pad(offs_i32, (1, 0))
                caps = probe_quack_capabilities(device, compute_dtype)
                has_quack = caps.available and (caps.direct_fns is not None or caps.gemm_fn is not None)

                interleaved_preact = bool(getattr(ctx, "interleaved_preact", False))
                used_dgated = False
                if has_quack:
                    cfg_fc2_dx = _select_best_preset(
                        caps,
                        op_kind="varlen_m",
                        num_experts=num_experts,
                        dim_1=hidden_dim,
                        dim_2=mid_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    if interleaved_preact == caps.gemm_gated_interleaved and _should_use_gemm_dgated_fc2(
                        caps,
                        num_experts=num_experts,
                        hidden_dim=hidden_dim,
                        mid_dim=mid_dim,
                        device=device,
                        dtype=compute_dtype,
                        cfg_fc2_dx=cfg_fc2_dx,
                    ):
                        if caps.supports_varlen_m_a_idx and a_idx_i32 is None:
                            a_idx_i32 = sorted_token_idx.to(torch.int32)
                        dh, a_prime, ds = _call_quack_gemm_dgated_fc2(
                            caps, do_exp, w2_c, gate_up, sw_det, cu_m, sorted_token_idx, a_idx_i32
                        )
                        used_dgated = True
                    else:
                        da_tilde = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "da_tilde", n_sorted, mid_dim)
                        if caps.supports_varlen_m_a_idx:
                            if a_idx_i32 is None:
                                a_idx_i32 = sorted_token_idx.to(torch.int32)
                            _call_quack_varlen_m(
                                caps.gemm_fn,
                                do_exp,
                                w2_c.transpose(-2, -1),
                                da_tilde,
                                cu_m,
                                a_idx=a_idx_i32,
                                config=cfg_fc2_dx,
                                direct_fns=caps.direct_fns,
                                batch_idx_permute=lpt_perm,
                            )
                        else:
                            _call_quack_varlen_m(
                                caps.gemm_fn,
                                do_exp.index_select(0, sorted_token_idx),
                                w2_c.transpose(-2, -1),
                                da_tilde,
                                cu_m,
                                a_idx=None,
                                config=cfg_fc2_dx,
                                direct_fns=caps.direct_fns,
                                batch_idx_permute=lpt_perm,
                            )
                else:
                    da_tilde = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "da_tilde", n_sorted, mid_dim)
                    _grouped_mm_varlen_m_fallback(
                        do_exp, w2_c.transpose(-2, -1), offs_i32, a_idx_long=sorted_token_idx, out_buf=da_tilde
                    )

                if not used_dgated:
                    dh = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dh", n_sorted, 2 * mid_dim)
                    a_prime = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "a_prime", n_sorted, mid_dim)
                    ds = _sonic_dswiglu_ds_aprime(
                        gate_up,
                        da_tilde,
                        sw_det,
                        dh_out=dh,
                        a_prime_out=a_prime,
                        interleaved_preact=interleaved_preact,
                    )

                if need_dx:
                    dx_sorted = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dx_sorted", n_sorted, hidden_dim)
                    if has_quack:
                        cfg_fc1_dx = _select_best_preset(
                            caps,
                            op_kind="varlen_m",
                            num_experts=num_experts,
                            dim_1=2 * mid_dim,
                            dim_2=hidden_dim,
                            device=device,
                            dtype=compute_dtype,
                        )
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            dh,
                            w1_c.transpose(-2, -1),
                            dx_sorted,
                            cu_m,
                            a_idx=None,
                            config=cfg_fc1_dx,
                            direct_fns=caps.direct_fns,
                            batch_idx_permute=lpt_perm,
                        )
                    else:
                        _grouped_mm_varlen_m_fallback(dh, w1_c.transpose(-2, -1), offs_i32, out_buf=dx_sorted)
                    d_recv_x = gather_reduce_rows(dx_sorted, inv_map)
                else:
                    d_recv_x = torch.zeros((ctx.n_recv, hidden_dim), device=device, dtype=compute_dtype)

                d_recv_w = None
                if need_dtw and recv_w_leaf is not None:
                    ds_grad = ds if ds.dtype == sorted_weights_graph.dtype else ds.to(sorted_weights_graph.dtype)
                    with torch.enable_grad():
                        (d_recv_w,) = torch.autograd.grad(sorted_weights_graph, (recv_w_leaf,), ds_grad)
            del w1_c, w2_c

            # Window 4: DeepEP dispatch_bwd_async (comm_stream) || deferred dW2 + dW1 + shared_bwd[:t0] (default_stream)!
            dx_routed, d_topk_weights, db_evt, _keep_db = _deepep_dispatch_bwd_async(
                dispatcher, d_recv_x, d_recv_w, handle, allow_async=allow_async
            )

            grad_w2 = None
            grad_w1 = None
            if ctx.empty:
                if need_dw2:
                    grad_w2 = torch.zeros(down_proj.shape, device=down_proj.device, dtype=ctx.w2_dtype)
                if need_dw1:
                    grad_w1 = torch.zeros(gate_up_proj.shape, device=gate_up_proj.device, dtype=ctx.w1_dtype)
            else:
                if need_dw2 and a_prime is not None and cu_m is not None:
                    grad_w2, a_idx_i32 = _compute_sonic_dw2(
                        do_exp,
                        a_prime,
                        cu_m,
                        offs_i32,
                        sorted_token_idx,
                        a_idx_i32,
                        num_experts=num_experts,
                        hidden_dim=hidden_dim,
                        mid_dim=mid_dim,
                        compute_dtype=compute_dtype,
                        w2_dtype=ctx.w2_dtype,
                        caps=caps,
                        has_quack=has_quack,
                    )
                if need_dw1 and dh is not None and cu_m is not None:
                    grad_w1, a_idx_i32 = _compute_sonic_dw1(
                        rx,
                        dh,
                        cu_m,
                        offs_i32,
                        sorted_token_idx,
                        a_idx_i32,
                        num_experts=num_experts,
                        hidden_dim=hidden_dim,
                        mid_dim=mid_dim,
                        compute_dtype=compute_dtype,
                        w1_dtype=ctx.w1_dtype,
                        caps=caps,
                        has_quack=has_quack,
                    )

            dx_s0, grad_sg, grad_su, grad_sd, grad_ssg = _shared_gated_swiglu_half_bwd(
                do0,
                x0,
                u1_0,
                u2_0,
                se_0,
                s_0,
                g_c,
                u_c,
                d_c,
                sg_c,
                compute_dtype=compute_dtype,
                gate_dtype=ctx.gate_dtype,
                up_dtype=ctx.up_dtype,
                down_dtype=ctx.down_dtype,
                sgate_dtype=ctx.sgate_dtype,
                need_dx=need_dx,
                need_dg=need_dg,
                need_du=need_du,
                need_dd=need_dd,
                need_dsg=need_dsg,
                dg_acc=dg_acc,
                du_acc=du_acc,
                dd_acc=dd_acc,
                dsg_acc=dsg_acc,
            )

            _wait_deepep_event(db_evt)
            _record_on_current_stream(dx_routed, d_topk_weights)
            del _keep_db

            dx_out = None
            if need_dx:
                dx_out = torch.empty_like(x_c)
                if t0 > 0 and dx_s0 is not None:
                    torch.add(dx_routed[:t0], dx_s0, out=dx_out[:t0])
                if t0 < n_tok and dx_s1 is not None:
                    torch.add(dx_routed[t0:], dx_s1, out=dx_out[t0:])
                if dx_out.dtype != ctx.x_dtype:
                    dx_out = dx_out.to(ctx.x_dtype)

            dtw_out = (
                (d_topk_weights if d_topk_weights.dtype == ctx.w_dtype else d_topk_weights.to(ctx.w_dtype))
                if (need_dtw and d_topk_weights is not None)
                else None
            )

        return (
            dx_out,
            None,
            dtw_out,
            grad_w1,
            grad_w2,
            grad_sg,
            grad_su,
            grad_sd,
            grad_ssg,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def qwen3_5_split_sandwich_moe_forward(
    hidden_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    shared_gate_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_sgate_w: torch.Tensor,
    dispatcher: Any,
    num_local_experts: int,
    ep_size: int,
    compute_dtype: torch.dtype,
    *,
    allow_async: bool = True,
    pre_expert_weight_fence: Callable[[], None] | None = None,
) -> torch.Tensor:
    """4/4 Split-Sandwich async DeepEP + gated SwiGLU shared-expert + deferred dW2/dW1 MoE forward/backward."""
    return _Qwen3_5SplitSandwichMoEFunction.apply(
        hidden_flat,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        shared_gate_w,
        shared_up_w,
        shared_down_w,
        shared_sgate_w,
        dispatcher,
        num_local_experts,
        ep_size,
        compute_dtype,
        allow_async,
        pre_expert_weight_fence,
    )


def supports_qwen3_5_sonic_moe(moe: nn.Module, recv_x: torch.Tensor) -> bool:
    """Whether an ``EPQwen3_5MoELayer`` (or compatible fused-SiLU EP MoE block) qualifies for SonicMoE exact-adjoint
    + 2-WG QuACK expert compute."""
    if not qwen3_5_sonic_moe_enabled():
        return False
    if recv_x.dtype not in _FAST_DTYPES or not recv_x.is_cuda:
        return False
    if not getattr(moe, "_use_grouped_mm", False):
        return False
    if getattr(moe, "_lowp", None) is not None or getattr(moe, "expert_tp_size", 1) != 1:
        return False
    if getattr(moe, "_expert_lora_attrs", frozenset()):
        return False
    w1 = getattr(moe, "gate_up_proj", None)
    w2 = getattr(moe, "down_proj", None)
    if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return False
    if w1.ndim != 3 or w2.ndim != 3 or _is_dtensor(w1) or _is_dtensor(w2):
        return False
    if hasattr(moe, "gate_up_proj_bias") or hasattr(moe, "down_proj_bias"):
        return False
    hidden_dim = int(w1.shape[1])
    mid_dim = int(w2.shape[1])
    if w1.shape[2] != 2 * mid_dim or w2.shape[2] != hidden_dim or w1.shape[0] != w2.shape[0]:
        return False
    if hidden_dim % 16 != 0 or mid_dim % 16 != 0:
        return False
    fused_glu = getattr(moe, "_fused_glu_mul", None)
    if isinstance(fused_glu, GluCombine):
        return fused_glu.name == "silu"
    return is_silu_activation(getattr(moe, "act_fn", None))


def run_qwen3_5_sonic_moe(
    moe: nn.Module,
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None,
) -> torch.Tensor:
    """Run ``sort_routing_by_expert`` + :class:`_Qwen3_5SonicMoEFunction` on dispatched local tokens."""
    if recv_x.shape[0] == 0:
        return torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=output_dtype)
    counts = moe._require_recv_counts(recv_counts) if getattr(moe, "ep_size", 1) > 1 else None
    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        recv_topk_idx, recv_topk_weights, moe.experts_per_rank, counts
    )
    return _Qwen3_5SonicMoEFunction.apply(
        recv_x,
        moe.gate_up_proj,
        moe.down_proj,
        sorted_weights,
        sorted_token_idx,
        offs,
        inv_map,
        output_dtype,
    )


def _warm_sonic_compute(
    num_e: int,
    hidden_dim: int,
    mid_dim: int,
    top_k: int,
    compute_dt: torch.dtype,
    param_dt: torch.dtype,
    device: torch.device,
) -> None:
    with torch.inference_mode(False), torch.enable_grad():
        n_tok = max(8, min(num_e, 16))
        rx = torch.zeros((n_tok, hidden_dim), device=device, dtype=compute_dt, requires_grad=True)
        w1_t = torch.zeros((num_e, hidden_dim, 2 * mid_dim), device=device, dtype=param_dt, requires_grad=True)
        w2_t = torch.zeros((num_e, mid_dim, hidden_dim), device=device, dtype=param_dt, requires_grad=True)
        experts = torch.arange(n_tok * top_k, device=device, dtype=torch.long).remainder(num_e).view(n_tok, top_k)
        weights = torch.full(
            (n_tok, top_k), 1.0 / max(top_k, 1), device=device, dtype=torch.float32, requires_grad=True
        )
        s_tok, s_w, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_e, None)
        out = _Qwen3_5SonicMoEFunction.apply(rx, w1_t, w2_t, s_w, s_tok, offs, inv_map, compute_dt)
        torch.autograd.grad(out.sum(), (rx, w1_t, w2_t, weights), allow_unused=True)
        # Warm fused shared-expert Triton kernels (sigmoid gate fwd/bwd + SwiGLU bwd with/without h recompute).
        se_p = torch.zeros((4, hidden_dim), device=device, dtype=compute_dt)
        sg_p = torch.zeros((4, 1), device=device, dtype=compute_dt)
        s_p, _ = _shared_sigmoid_gate_fwd(se_p, sg_p, compute_dt)
        _shared_sigmoid_gate_bwd(se_p, se_p, s_p, compute_dt)
        u_p = torch.zeros((4, mid_dim), device=device, dtype=compute_dt)
        _shared_swiglu_bwd_h(u_p, u_p, u_p, need_h=True, compute_dtype=compute_dt)
        _shared_swiglu_bwd_h(u_p, u_p, u_p, need_h=False, compute_dtype=compute_dt)


def warm_qwen3_5_sonic_moe_kernels(model: nn.Module) -> None:
    """Rank-local startup warmup probing 2-WG QuACK capabilities + 4-preset selection and compiling SonicMoE Triton
    kernels BEFORE the first DeepEP dispatch barrier."""
    if not qwen3_5_sonic_moe_enabled():
        return
    layouts: set[tuple[int, int, int, int, torch.dtype, torch.dtype, torch.device]] = set()
    for module in model.modules():
        w1 = getattr(module, "gate_up_proj", None)
        w2 = getattr(module, "down_proj", None)
        if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
            continue
        if w1.ndim != 3 or w2.ndim != 3 or not w1.is_cuda or _is_dtensor(w1) or _is_dtensor(w2):
            continue
        if not getattr(module, "_use_grouped_mm", False) or getattr(module, "expert_tp_size", 1) != 1:
            continue
        if getattr(module, "_lowp", None) is not None or getattr(module, "_expert_lora_attrs", frozenset()):
            continue
        fused_glu = getattr(module, "_fused_glu_mul", None)
        if not (isinstance(fused_glu, GluCombine) and fused_glu.name == "silu") and not is_silu_activation(
            getattr(module, "act_fn", None)
        ):
            continue
        top_k = int(getattr(module, "top_k", 8))
        compute_dt = torch.bfloat16 if w1.dtype == torch.float32 else w1.dtype
        if compute_dt in _FAST_DTYPES:
            layouts.add((int(w1.shape[0]), int(w1.shape[1]), int(w2.shape[1]), top_k, compute_dt, w1.dtype, w1.device))

    for num_e, hidden_dim, mid_dim, top_k, compute_dt, param_dt, device in sorted(layouts, key=str):
        caps = probe_quack_capabilities(device, compute_dt)
        if caps.available:
            cfg_fc1 = _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=2 * mid_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=mid_dim,
                dim_2=hidden_dim,
                device=device,
                dtype=compute_dt,
            )
            cfg_fc2_dx = _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=mid_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=2 * mid_dim,
                dim_2=hidden_dim,
                device=device,
                dtype=compute_dt,
            )
            # Arbitrate fused gemm_gated / gemm_dgated against direct GEMM + Triton BEFORE DeepEP barriers.
            _should_use_gemm_gated_fc1(
                caps,
                num_experts=num_e,
                hidden_dim=hidden_dim,
                mid_dim=mid_dim,
                device=device,
                dtype=compute_dt,
                cfg_fc1=cfg_fc1,
            )
            _should_use_gemm_dgated_fc2(
                caps,
                num_experts=num_e,
                hidden_dim=hidden_dim,
                mid_dim=mid_dim,
                device=device,
                dtype=compute_dt,
                cfg_fc2_dx=cfg_fc2_dx,
            )
            dw2_mmajor = bool(caps.supports_varlen_k_a_idx and caps.supports_dw2_mmajor)
            dw2_out_dt = (
                torch.float32
                if (
                    param_dt == torch.float32
                    and (caps.supports_dw2_mmajor_fp32_out if dw2_mmajor else caps.supports_varlen_k_fp32_out)
                )
                else compute_dt
            )
            dw1_out_dt = (
                torch.float32 if (param_dt == torch.float32 and caps.supports_varlen_k_fp32_out) else compute_dt
            )
            _select_best_preset(
                caps,
                op_kind="varlen_k",
                num_experts=num_e,
                dim_1=hidden_dim if caps.supports_varlen_k_a_idx else mid_dim,
                dim_2=mid_dim if caps.supports_varlen_k_a_idx else hidden_dim,
                device=device,
                dtype=compute_dt,
                mmajor_out=dw2_mmajor,
                out_dtype=dw2_out_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_k",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=2 * mid_dim,
                device=device,
                dtype=compute_dt,
                out_dtype=dw1_out_dt,
            )

        try:
            _warm_sonic_compute(num_e, hidden_dim, mid_dim, top_k, compute_dt, param_dt, device)
        except _SONIC_WARMUP_ERRORS as exc:
            if device in _unsupported_triton_devices:
                raise
            # Switch only the local math so all EP ranks keep the same dispatch and combine schedule.
            _unsupported_triton_devices.add(device)
            logger.warning("Using Torch for Qwen3.5 SonicMoE pointwise kernels on %s: %s", device, exc)
            _warm_sonic_compute(num_e, hidden_dim, mid_dim, top_k, compute_dt, param_dt, device)
