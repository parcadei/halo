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
import threading
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.env import env_flag
from halo.kernels.fused_grad_norm import accumulate_direct_grad_norm_sq, fused_grad_norm_sq
from halo.kernels.gptoss_moe_fused import (
    _BLOCK_H,
    _PERM_NUM_WARPS,
    _gather_reduce_with_bias_kernel,
    _glu_tile,
    _gptoss_glu_bias_fwd_kernel,
)
from halo.kernels.gptoss_quack_epilogue import (
    peek_cached_gptoss_quack_epilogue,
    resolve_gptoss_quack_epilogue,
    run_gptoss_dx2_dswiglu_epilogue,
    run_gptoss_fc1_swiglu_epilogue,
)
from halo.kernels.lowp.sm90_fp8_moe import (
    fused_gptoss_glu_bias_quantize_rowwise_fp8,
    probe_sm90_fp8_grouped_mm,
    resolve_sm90_fp8_moe_projections,
    sm90_fp8_grouped_mm_dx1,
    sm90_fp8_grouped_mm_dx2,
    sm90_fp8_grouped_mm_fc1,
    sm90_fp8_grouped_mm_prequant,
    sm90_fp8_moe_backward_mode,
    sm90_fp8_moe_enabled,
    sm90_fp8_moe_fc2_fast_accum,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert_sonic
from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled
from halo.optimizers.adamw_bf16 import wait_for_pipelined_layer
from halo.runtime.ranks import is_global_main_process

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)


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


class _QuackBackendPlan(NamedTuple):
    """Resolved per-(device, dtype, shape) grouped-GEMM backend plan allowing independent per-op tile/backend
    selection across ``fc1``, ``fc2``, ``dx2``, ``dx1``, ``dw1``, and ``dw2``."""

    mode: str
    varlen_m_cfg: _QuackTileConfig | None
    varlen_k_cfg: _QuackTileConfig | None
    dw2_nmajor: bool = False
    varlen_k_lpt: bool = False
    zeros_empty_varlen_k: bool = False
    supports_add_to_output: bool = False
    cfg_fc1: _QuackTileConfig | None = None
    cfg_fc2: _QuackTileConfig | None = None
    cfg_dx2: _QuackTileConfig | None = None
    cfg_dx1: _QuackTileConfig | None = None
    cfg_fc1_small_m: _QuackTileConfig | None = None
    cfg_fc2_small_m: _QuackTileConfig | None = None
    cfg_dx2_small_m: _QuackTileConfig | None = None
    cfg_dx1_small_m: _QuackTileConfig | None = None
    cfg_dw1: _QuackTileConfig | None = None
    cfg_dw2: _QuackTileConfig | None = None
    fc1_mode: str = ""
    dx2_mode: str = ""


# Valid SM90 gather_A-legal 1/2-warpgroup candidates (cluster_n=1, tile_n <= 208, is_dynamic_persistent=False):
# 128x192/160/128_pp[_c11] are 2-WG ping-pong; 64x192/160/128_1wg_c11 are 1-WG small-M tiles avoiding cluster CTA
# waste at small M; 256x192/160/128_coop are 2-WG cooperative.
# 160 and 192 divide GptOss hidden/intermediate dims (2880, 5760) with zero N-tile remainder.
_SM90_QUACK_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("128x192_pp", 128, 192, 2, 1, True),
    _QuackTileConfig("128x192_pp_c11", 128, 192, 1, 1, True),
    _QuackTileConfig("128x160_pp", 128, 160, 2, 1, True),
    _QuackTileConfig("128x160_pp_c11", 128, 160, 1, 1, True),
    _QuackTileConfig("128x128_pp", 128, 128, 2, 1, True),
    _QuackTileConfig("128x128_pp_c11", 128, 128, 1, 1, True),
    _QuackTileConfig("64x192_1wg_c11", 64, 192, 1, 1, False),
    _QuackTileConfig("64x160_1wg_c11", 64, 160, 1, 1, False),
    _QuackTileConfig("64x128_1wg_c11", 64, 128, 1, 1, False),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x160_coop", 256, 160, 2, 1, False),
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
)
_SM90_QUACK_BY_NAME: dict[str, _QuackTileConfig] = {cfg.name: cfg for cfg in _SM90_QUACK_CANDIDATES}
_QUACK_SMALL_M_ROWS_PER_EXPERT = 64
_QUACK_MAX_REGRESSION_RATIO = 1.00

# Roofline Triton adjoint tiling: 1024 bf16 elems / 128 threads (4 warps) = 8 bf16/thread (LDG.128/STG.128),
# keeping register pressure ~24-40 regs/thread with zero local-memory spilling on hidden/inter=2880 (3 tiles).
_SONIC_BLOCK_W = 1024
_SONIC_BLOCK_W_INTERLEAVED = 512
_SONIC_BLOCK_H = 1024
_SONIC_NUM_WARPS = 4
_SONIC_SPLIT_THRESHOLD = 1024
_SCRATCH_BUCKET_ROWS = 256

# Selective FC1-only gate_up rematerialization thresholds:
# At 16K EP2 a layer's gate_up is ~360-450 MiB (stays saved, 0.0 ms cost).
# At 32K EP2 a layer's gate_up is ~720-860 MiB (24L = ~18-21 GiB), so dropping gate_up and recomputing only FC1
# in backward frees ~18-21 GiB with zero DeepEP communication or attention recomputation.
_REMAT_GATE_UP_BYTES = 576 * 1024 * 1024
_REMAT_LOW_MEM_GATE_UP_BYTES = 256 * 1024 * 1024
_REMAT_LOW_FREE_BYTES = 18 * (1024**3)


def _remat_gate_up_mode() -> str:
    return os.environ.get("HALO_GPTOSS_REMAT_GATE_UP", "auto").strip().lower()


def _should_remat_gate_up(
    n_rows: int,
    two_m: int,
    elem_size: int,
    device: torch.device,
    *,
    effective_free_bytes: int | None = None,
) -> bool:
    """Decide whether to drop ``gate_up`` from autograd saved tensors and recompute only FC1 in backward."""
    mode = _remat_gate_up_mode()
    if mode in ("0", "false", "no", "off"):
        return False
    if n_rows <= 0 or two_m <= 0:
        return False
    if mode in ("1", "true", "yes", "on", "force"):
        return True
    gate_up_bytes = n_rows * two_m * elem_size
    if gate_up_bytes >= _REMAT_GATE_UP_BYTES:
        return True
    if gate_up_bytes >= _REMAT_LOW_MEM_GATE_UP_BYTES:
        if effective_free_bytes is None and device.type == "cuda" and torch.cuda.is_available():
            mem_free, _ = torch.cuda.mem_get_info(device)
            cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            effective_free_bytes = mem_free + cached_free
        if effective_free_bytes is not None and effective_free_bytes < _REMAT_LOW_FREE_BYTES:
            return True
    return False


def _defer_dw1_enabled() -> bool:
    """Whether cross-layer deferred ``dW1(L+1)`` / ``combine_backward_async(L)`` overlap is enabled (default on)."""
    return os.environ.get("HALO_GPTOSS_DEFER_DW1", "1").strip().lower() not in ("0", "false", "no", "off")


class _DeferredDW1Task:
    """Single-layer deferred ``dW1 = X[tok]^T @ dH`` task queued from layer ``L+1`` to overlap with layer ``L``'s
    async DeepEP ``combine_backward`` on the communication stream (zero extra CUDA stream, depth <= 1)."""

    __slots__ = (
        "a_idx_i32",
        "cu_offs",
        "empty_experts",
        "has_empty",
        "hidden_dim",
        "lpt_perm",
        "offs_i32",
        "output_dtype",
        "owner",
        "plan",
        "quack_mode",
        "recv_x",
        "dh",
        "w1",
    )

    def __init__(
        self,
        *,
        w1: torch.Tensor,
        owner: Any,
        recv_x: torch.Tensor,
        dh: torch.Tensor,
        offs_i32: torch.Tensor,
        cu_offs: torch.Tensor,
        a_idx_i32: torch.Tensor,
        hidden_dim: int,
        output_dtype: torch.dtype,
        has_empty: bool,
        empty_experts: tuple[int, ...] | None,
        lpt_perm: torch.Tensor | None,
        quack_mode: str,
        plan: _QuackBackendPlan | None = None,
    ) -> None:
        self.w1 = w1
        self.owner = owner
        self.recv_x = recv_x
        self.dh = dh
        self.offs_i32 = offs_i32
        self.cu_offs = cu_offs
        self.a_idx_i32 = a_idx_i32
        self.hidden_dim = hidden_dim
        self.output_dtype = output_dtype
        self.has_empty = has_empty
        self.empty_experts = empty_experts
        self.lpt_perm = lpt_perm
        self.quack_mode = quack_mode
        self.plan = plan


_deferred_dw1_state = threading.local()
_UNSET = object()


def _can_defer_dw1(
    w1: torch.Tensor,
    n_rows: int,
    two_m: int,
    elem_size: int,
    owner: Any,
    *,
    remat_active: bool | None = None,
) -> bool:
    """Return True when ``w1`` can safely defer its ``dW1`` GEMM by one layer across ``combine_backward_async``."""
    if not _defer_dw1_enabled() or torch.are_deterministic_algorithms_enabled():
        return False
    if not isinstance(w1, torch.nn.Parameter) or not w1.is_leaf or not w1.requires_grad:
        return False
    if getattr(owner, "_allow_deferred_dw1", True) is False:
        return False
    if getattr(w1, "_post_accumulate_grad_hooks", None) or getattr(w1, "_backward_hooks", None):
        return False
    if w1.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if _scratch_arena_enabled():
        return False
    # Under 32K selective remat pressure, do not keep an extra layer's recv_x + dh alive across layer boundaries.
    if remat_active is not None:
        return not remat_active
    return not _should_remat_gate_up(n_rows, two_m, elem_size, w1.device)


def _pop_deferred_dw1() -> _DeferredDW1Task | None:
    task = getattr(_deferred_dw1_state, "task", None)
    if task is not None:
        _deferred_dw1_state.task = None
    return task


def _pop_pending_dw1_norm() -> tuple[Any, torch.Tensor, torch.Tensor] | None:
    pending = getattr(_deferred_dw1_state, "pending_norm", None)
    if pending is not None:
        _deferred_dw1_state.pending_norm = None
    return pending


def _flush_pending_dw1_norm() -> None:
    pending = _pop_pending_dw1_norm()
    if pending is not None:
        prev_owner, prev_w1, prev_dw1 = pending
        _record_partial_expert_norm_sq(prev_owner, ((prev_w1, prev_dw1),), had_prior_grad=False)


def _defer_or_record_dw1_norm_sq(owner: Any, w1: torch.Tensor, dw1: torch.Tensor, *, had_prior_grad: bool) -> None:
    """Coalesce deferred ``dW1(L+1)``'s squared norm into Layer ``L``'s 4-tensor ``dispatch_backward_async`` norm
    launch (removing norm work from ``combine_backward_async`` and halving direct-norm launches)."""
    if owner is None or getattr(owner, "_sonic_norm_step_token", None) is None:
        return
    if getattr(owner, "_sonic_norm_acc", None) is None:
        return
    if had_prior_grad or getattr(owner, "_sonic_norm_failed", False):
        owner._sonic_norm_failed = True
        return
    _flush_pending_dw1_norm()
    _deferred_dw1_state.pending_norm = (owner, w1, dw1)


def _execute_deferred_dw1(task: _DeferredDW1Task) -> None:
    """Compute a deferred ``dW1`` GEMM, accumulate into ``w1.grad`` (grad-accum safe), and queue its L2-warm norm."""
    try:
        dw1, _ = _sonic_expert_backward_dw(
            task.recv_x,  # unused when need_dw2=False
            task.recv_x,
            task.dh,
            task.dh,  # unused when need_dw2=False
            task.offs_i32,
            task.cu_offs,
            task.a_idx_i32,
            hidden_dim=task.hidden_dim,
            output_dtype=task.output_dtype,
            w1_dtype=task.w1.dtype,
            w2_dtype=task.w1.dtype,
            has_empty=task.has_empty,
            empty_experts=task.empty_experts,
            lpt_perm=task.lpt_perm,
            quack_mode=task.quack_mode,
            need_dw1=True,
            need_dw2=False,
            plan=task.plan,
        )
        if dw1 is not None:
            had_prior = task.w1.grad is not None
            if not had_prior:
                task.w1.grad = dw1
            else:
                task.w1.grad.add_(dw1)
            _defer_or_record_dw1_norm_sq(task.owner, task.w1, dw1, had_prior_grad=had_prior)
    finally:
        task.recv_x = None
        task.dh = None


def _flush_deferred_dw1() -> None:
    """Backward-end callback draining Layer 0's final deferred ``dW1`` and pending norm before backward returns."""
    _deferred_dw1_state.callback_registered = False
    task = _pop_deferred_dw1()
    try:
        if task is not None:
            _execute_deferred_dw1(task)
        _flush_pending_dw1_norm()
    except BaseException:
        _pop_pending_dw1_norm()
        raise


def _enqueue_deferred_dw1(task: _DeferredDW1Task) -> None:
    """Queue one layer's ``dW1`` task (depth <= 1) and arm the autograd final-flush callback once per backward."""
    prev = _pop_deferred_dw1()
    if prev is not None:
        _execute_deferred_dw1(prev)
    _deferred_dw1_state.task = task
    if not getattr(_deferred_dw1_state, "callback_registered", False):
        _deferred_dw1_state.callback_registered = True
        torch.autograd.Variable._execution_engine.queue_callback(_flush_deferred_dw1)


def _sonic_roofline_splits(n_rows: int, num_experts: int) -> int:
    """Split count per expert balancing Hopper 132-SM saturation under load skew without excessive partial traffic."""
    if n_rows <= _SONIC_SPLIT_THRESHOLD or num_experts <= 0:
        return 1
    return max(16, min(32, (512 + num_experts - 1) // num_experts))


def _bucket_rows(n_rows: int) -> int:
    """Round dynamic MoE row counts up to a 256-row multiple so caching-allocator segments stay bucketed."""
    if n_rows <= 0:
        return 0
    return ((n_rows + _SCRATCH_BUCKET_ROWS - 1) // _SCRATCH_BUCKET_ROWS) * _SCRATCH_BUCKET_ROWS


def _scratch_arena_enabled() -> bool:
    # Off by default: pinning/growing 6 multi-hundred-MB scratch slabs across steps fragments PyTorch's caching
    # allocator when expandable_segments:True is disabled for DeepEP. Opt-in via HALO_GPTOSS_SCRATCH_ARENA=1.
    return os.environ.get("HALO_GPTOSS_SCRATCH_ARENA", "0").strip().lower() in ("1", "true", "yes", "on")


class _MoEScratchArena:
    """Per-device 256-row bucketed scratch pool for strictly transient forward/backward MoE buffers
    (``gated_fwd``, ``down_out_fwd``, ``da_tilde``, ``dh``, ``a_prime``, ``dx_sorted``) that never escape their
    calling autograd node. Eliminates dynamic ``N_sorted`` caching-allocator fragmentation without CUDA VMM
    (``expandable_segments:True`` breaks DeepEP NVLink IPC)."""

    __slots__ = ("_slots",)

    def __init__(self) -> None:
        self._slots: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}

    def get(self, slot: str, n_rows: int, cols: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if n_rows == 0:
            return torch.empty((0, cols), device=device, dtype=dtype)
        if (
            not _scratch_arena_enabled()
            or device.type != "cuda"
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            return torch.empty((n_rows, cols), device=device, dtype=dtype)
        bucket = _bucket_rows(n_rows)
        key = (slot, dtype, cols)
        buf = self._slots.get(key)
        if buf is None or buf.shape[0] < bucket or buf.device != device:
            buf = torch.empty((bucket, cols), device=device, dtype=dtype)
            self._slots[key] = buf
        return buf[:n_rows]

    def clear(self) -> None:
        self._slots.clear()


_moe_scratch_arenas: dict[int, _MoEScratchArena] = {}


def _get_scratch_arena(device: torch.device) -> _MoEScratchArena:
    dev_idx = device.index if device.index is not None else -1
    arena = _moe_scratch_arenas.get(dev_idx)
    if arena is None:
        arena = _MoEScratchArena()
        _moe_scratch_arenas[dev_idx] = arena
    return arena


def _two_wave_bwd_mode() -> str:
    return os.environ.get("HALO_GPTOSS_TWO_WAVE_BWD", "1").strip().lower()


# Per-(dispatch_group_id, forward_generation) rank-uniform decision cache for 2-wave token-split overlap.
_two_wave_gen_cache: dict[tuple[int, int], bool] = {}

# Cached per-(device_index, dtype[, num_experts, hidden, intermediate]) QuACK capability probe & backend plan:
#   "quack_full"        -> varlen_m/k + A_idx + m-major dW2 view verified on 2 distinct buffers
#   "quack_nmajor_dw2"  -> varlen_m/k + A_idx verified, dW2 written n-major then transposed
#   "grouped_mm"        -> fallback to torch._grouped_mm / eager
_quack_mode_cache: dict[tuple, str] = {}
_quack_plan_cache: dict[tuple, _QuackBackendPlan] = {}
# Symbolic-layout plan cache bypassing QuACK's shape-keyed _gemm_plan_cache (which misses on every
# dynamic DeepEP N_recv / total_M). Keyed strictly on layout metadata, never dynamic row counts.
_quack_direct_plan_cache: dict[tuple, object] = {}
_quack_gemm_fn: Callable | None = None
_quack_direct_fns: tuple[Callable, Callable] | None = None
_quack_direct_checked: bool = False
_deepep_topk_idx_t: torch.dtype | None = None


def _get_deepep_topk_idx_t() -> torch.dtype:
    global _deepep_topk_idx_t
    if _deepep_topk_idx_t is None:
        from halo.distributed.expert_parallel.deepep.backends import deep_ep  # noqa: PLC0415

        _deepep_topk_idx_t = deep_ep().topk_idx_t
    return _deepep_topk_idx_t


def sonic_moe_enabled() -> bool:
    return os.environ.get("HALO_GPTOSS_SONIC_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


def quack_moe_enabled() -> bool:
    return os.environ.get("HALO_GPTOSS_QUACK", "1").strip().lower() not in ("0", "false", "no", "off")


def _quack_config_override() -> str:
    return os.environ.get("HALO_GPTOSS_QUACK_CONFIG", "auto").strip().lower()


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


def _load_quack_direct() -> tuple[Callable, Callable] | None:
    """Load ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` for zero-miss symbolic plan replay."""
    global _quack_direct_fns, _quack_direct_checked
    if _quack_direct_checked:
        return _quack_direct_fns
    _quack_direct_checked = True
    try:
        from quack.gemm import gemm as quack_raw_gemm  # noqa: PLC0415 — optional SM90 dep
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan  # noqa: PLC0415

        _quack_direct_fns = (quack_raw_gemm, quack_run_gemm_plan)
    except Exception:
        _quack_direct_fns = None
    return _quack_direct_fns


def _default_tile_config_for_device(device: torch.device) -> _QuackTileConfig | None:
    cap = torch.cuda.get_device_capability(device)[0]
    if cap == 9:
        return _SM90_QUACK_BY_NAME["128x192_pp"]
    try:
        from quack.gemm_config import default_config as quack_default_config  # noqa: PLC0415

        cfg = quack_default_config(device)
        return _QuackTileConfig(
            f"{cfg.tile_m}x{cfg.tile_n}_{'pp' if cfg.pingpong else 'coop'}",
            int(cfg.tile_m),
            int(cfg.tile_n),
            int(cfg.cluster_m),
            1,  # gather_A requires cluster_n == 1
            bool(cfg.pingpong),
            is_dynamic_persistent=bool(cfg.is_dynamic_persistent),
            use_tma_gather=bool(cfg.use_tma_gather),
            max_swizzle_size=int(cfg.max_swizzle_size),
        )
    except Exception:
        return None


def _run_quack_direct_cached(
    cfg: _QuackTileConfig,
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    A_idx: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
    add_to_output: bool = False,
    direct_fns: tuple[Callable, Callable] | None = None,
) -> None:
    """Launch QuACK directly via a symbolic-layout-cached ``_GemmPlan`` (``run_gemm_plan``), eliminating
    per-call ``gemm_interface`` validation and dynamic-shape ``_gemm_plan_cache`` misses."""
    fns = (
        direct_fns
        if direct_fns is not None
        else (_quack_direct_fns if _quack_direct_checked else _load_quack_direct())
    )
    if fns is None:
        gemm_fn = _load_quack_gemm()
        if gemm_fn is None:
            raise RuntimeError("QuACK is unavailable")
        kwargs = {
            "out": out,
            "cu_seqlens_m": cu_seqlens_m,
            "cu_seqlens_k": cu_seqlens_k,
            "A_idx": A_idx,
            "batch_idx_permute": batch_idx_permute,
            "tuned": False,
        }
        if add_to_output:
            kwargs["add_to_output"] = True
        gemm_fn(A, B, **kwargs)
        return
    raw_gemm, run_plan = fns
    # quack.gemm expects B in (L, N, K) / (N, total_K) layout (transposed relative to gemm_interface).
    B_nk = B.mT
    varlen_kind = "m" if cu_seqlens_m is not None else "k"
    a_major = "k" if A.stride(-1) == 1 else "m"
    b_major = "k" if B_nk.stride(-1) == 1 else "n"
    d_major = "n" if out.stride(-1) == 1 else "m"
    dev_idx = A.device.index if A.device.index is not None else -1
    static_dims = tuple(B_nk.shape) if varlen_kind == "m" else tuple(out.shape)
    sym_key = (
        id(raw_gemm),
        dev_idx,
        A.dtype,
        B_nk.dtype,
        out.dtype,
        varlen_kind,
        static_dims,
        a_major,
        b_major,
        d_major,
        A_idx is not None,
        batch_idx_permute is not None,
        add_to_output,
        cfg,
    )
    plan = _quack_direct_plan_cache.get(sym_key)
    if plan is None:
        extra_kwargs = {"add_to_output": True} if add_to_output else {}
        plan = raw_gemm(
            A,
            B_nk,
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
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            use_tma_gather=cfg.use_tma_gather,
            **extra_kwargs,
        )
        _quack_direct_plan_cache[sym_key] = plan
        return
    run_plan(
        plan,
        A,
        B_nk,
        out,
        None,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
    )


def _make_direct_quack_runner(
    cfg: _QuackTileConfig, *, direct_fns: tuple[Callable, Callable] | None = None
) -> Callable:
    """Wrap ``_run_quack_direct_cached`` in the ``gemm_interface.gemm`` call signature for parity probing."""

    def _runner(
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        out: torch.Tensor,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
        add_to_output: bool = False,
        tuned: bool = False,
    ) -> None:
        del tuned
        _run_quack_direct_cached(
            cfg,
            A,
            B,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            add_to_output=add_to_output,
            direct_fns=direct_fns,
        )

    return _runner


def _ref_varlen_m(
    A: torch.Tensor, B: torch.Tensor, offs: torch.Tensor, A_idx: torch.Tensor | None = None
) -> torch.Tensor:
    if A_idx is not None:
        idx = A_idx if A_idx.dtype in (torch.int32, torch.int64) else A_idx.long()
        src = A.index_select(0, idx)
    else:
        src = A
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
        idx = A_idx if A_idx.dtype in (torch.int32, torch.int64) else A_idx.long()
        src_rows = src_rows.index_select(0, idx)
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
    check_varlen_m: bool = True,
    check_varlen_k: bool = True,
    varlen_k_lpt: bool = False,
) -> str:
    """Multi-call distinct-buffer AND distinct-dynamic-shape parity probe guarding against TVM-FFI stale TMA
    descriptor reuse on call 2+, cached-plan replay across changing ``N_recv``/``total_M``, sparse empty-expert
    zeroing in ``varlen_k``, and m-major output view legality. Returns one of ``"quack_full"``,
    ``"quack_nmajor_dw2"``, or ``"grouped_mm"``."""
    # Include an empty expert (count=0) and wire-padded outer stride (hidden + 16) matching DeepEP's
    # padded wire buffer to prove empty segments never leak garbage and TMA handles strided slices.
    num_experts, hidden, wire_hidden, inter = 3, 128, 144, 128
    # Call 1 & Call 2 share identical shape (24 -> 32) on distinct buffers to catch same-shape stale TMA descriptors;
    # Call 3 changes dynamic shape (36 -> 48) to verify symbolic-layout _GemmPlan replay across dynamic DeepEP sizes.
    specs = ((24, [16, 0, 16]), (24, [16, 0, 16]), (36, [24, 0, 24]))
    lpt = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(17)
    cases = []
    for n_tokens, counts in specs:
        total = sum(counts)
        # Explicit dtype=torch.int32: PyTorch's cumsum(0) promotes int32 -> int64 by default, which QuACK rejects.
        offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
        a_idx = ((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens).to(torch.int32)
        A = (torch.randn((n_tokens, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.5)[:, :hidden]
        B = torch.randn((num_experts, hidden, inter), device=device, dtype=dtype, generator=gen) * 0.5
        G = torch.randn((total, inter), device=device, dtype=dtype, generator=gen) * 0.5
        cases.append((offs, cu_offs, a_idx, A, B, G))
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-3

    try:
        if check_varlen_m:
            # 1. varlen_m + A_idx + batch_idx_permute (k-major and m-major B) across same-shape & dynamic-shape calls.
            for offs, cu_offs, a_idx, A, B, _ in cases:
                total = int(a_idx.shape[0])
                out = torch.empty((total, inter), device=device, dtype=dtype)
                gemm_fn(A, B, out=out, cu_seqlens_m=cu_offs, A_idx=a_idx, batch_idx_permute=lpt, tuned=False)
                ref = _ref_varlen_m(A, B, offs, a_idx)
                if (out.float() - ref.float()).abs().max().item() > tol:
                    return "grouped_mm"
                out_t = torch.empty((total, inter), device=device, dtype=dtype)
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

            # 2. varlen_m without A_idx + batch_idx_permute across distinct buffers and dynamic shapes.
            for offs, cu_offs, _, _, B, G in cases:
                total = int(G.shape[0])
                out = torch.empty((total, hidden), device=device, dtype=dtype)
                gemm_fn(G, B.transpose(-1, -2), out=out, cu_seqlens_m=cu_offs, batch_idx_permute=lpt, tuned=False)
                ref = _ref_varlen_m(G, B.transpose(-1, -2), offs, None)
                if (out.float() - ref.float()).abs().max().item() > tol:
                    return "grouped_mm"

        if not check_varlen_k:
            return "quack_full"

        vk_perm = lpt if varlen_k_lpt else None
        # 3. varlen_k + A_idx into n-major [E, H, M] (dW1 layout), using sparse empty-expert zeroing on
        # pre-poisoned buffers to prove non-empty experts are fully overwritten and empty expert 1 stays exact 0.0.
        for offs, cu_offs, a_idx, A, _, G in cases:
            dw = torch.full((num_experts, hidden, inter), 7.0, device=device, dtype=dtype)
            dw[1].zero_()
            gemm_fn(A.T, G, out=dw, cu_seqlens_k=cu_offs, A_idx=a_idx, batch_idx_permute=vk_perm, tuned=False)
            ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=False)
            if (dw.float() - ref.float()).abs().max().item() > tol or torch.count_nonzero(dw[1]).item() != 0:
                return "grouped_mm"

        # 4. varlen_k + A_idx into m-major view dW2.transpose(-1, -2); fall back to n-major + transpose if rejected.
        try:
            for offs, cu_offs, a_idx, A, _, G in cases:
                dw2 = torch.full((num_experts, inter, hidden), 7.0, device=device, dtype=dtype)
                dw2[1].zero_()
                gemm_fn(
                    A.T,
                    G,
                    out=dw2.transpose(-1, -2),
                    cu_seqlens_k=cu_offs,
                    A_idx=a_idx,
                    batch_idx_permute=vk_perm,
                    tuned=False,
                )
                ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
                if (dw2.float() - ref.float()).abs().max().item() > tol or torch.count_nonzero(dw2[1]).item() != 0:
                    raise RuntimeError("m-major varlen_k parity mismatch")
            return "quack_full"
        except Exception:
            for offs, cu_offs, a_idx, A, _, G in cases:
                dw2_t = torch.full((num_experts, hidden, inter), 7.0, device=device, dtype=dtype)
                dw2_t[1].zero_()
                gemm_fn(A.T, G, out=dw2_t, cu_seqlens_k=cu_offs, A_idx=a_idx, batch_idx_permute=vk_perm, tuned=False)
                ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
                if (dw2_t.transpose(-1, -2).float() - ref.float()).abs().max().item() > tol or torch.count_nonzero(
                    dw2_t[1]
                ).item() != 0:
                    return "grouped_mm"
            return "quack_nmajor_dw2"
    except Exception as exc:
        if is_global_main_process():
            logger.warning(f"QuACK SM90 grouped GEMM probe fell back to grouped_mm ({type(exc).__name__}: {exc})")
        return "grouped_mm"


def _probe_quack_varlen_k_features(
    gemm_fn: Callable,
    *,
    device: torch.device,
    dtype: torch.dtype,
    dw2_nmajor: bool,
    varlen_k_lpt: bool,
) -> tuple[bool, bool]:
    """Probe two optional ``varlen_k`` fast-paths once at startup:
    1. ``zeros_empty_varlen_k``: whether QuACK writes exact 0.0 into empty expert slices without pre-zeroing
       (tested with ``torch.full(..., 99.0)`` and NO manual zeroing of empty expert 1).
    2. ``supports_add_to_output``: whether ``add_to_output=True`` accumulates into non-empty experts AND preserves
       the existing value of empty expert 1 (critical for 2-wave backward where Wave 0 may populate an expert
       that is empty in Wave 1)."""
    num_experts, hidden, wire_hidden, inter = 3, 128, 144, 128
    counts = [16, 0, 16]
    total = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
    lpt = torch.tensor([0, 2, 1], dtype=torch.int32, device=device) if varlen_k_lpt else None
    a_idx = ((torch.arange(total, dtype=torch.int32, device=device) * 7) % 24).to(torch.int32)
    gen = torch.Generator(device=device).manual_seed(29)
    A = (torch.randn((24, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.25)[:, :hidden]
    G = torch.randn((total, inter), device=device, dtype=dtype, generator=gen) * 0.25
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-3

    # Probe 1: zeros_empty_varlen_k on n-major (and m-major when !dw2_nmajor).
    zeros_empty = False
    try:
        dw = torch.full((num_experts, hidden, inter), 99.0, device=device, dtype=dtype)
        gemm_fn(A.T, G, out=dw, cu_seqlens_k=cu_offs, A_idx=a_idx, batch_idx_permute=lpt, tuned=False)
        ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=False)
        ok_n = (dw.float() - ref.float()).abs().max().item() <= tol and torch.count_nonzero(dw[1]).item() == 0
        ok_m = True
        if ok_n and not dw2_nmajor:
            dw2 = torch.full((num_experts, inter, hidden), 99.0, device=device, dtype=dtype)
            gemm_fn(
                A.T,
                G,
                out=dw2.transpose(-1, -2),
                cu_seqlens_k=cu_offs,
                A_idx=a_idx,
                batch_idx_permute=lpt,
                tuned=False,
            )
            ref2 = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
            ok_m = (dw2.float() - ref2.float()).abs().max().item() <= tol and torch.count_nonzero(dw2[1]).item() == 0
        zeros_empty = ok_n and ok_m
    except Exception:
        zeros_empty = False

    # Probe 2: add_to_output=True on two distinct buffers, verifying empty expert 1 preserves its prior value!
    supports_add = False
    try:
        ref = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=False)
        ref2 = _ref_varlen_k(A.T, G, offs, a_idx, transpose_out=True)
        for seed_val in (1.5, -2.25):
            dw_acc = torch.full((num_experts, hidden, inter), seed_val, device=device, dtype=dtype)
            gemm_fn(
                A.T,
                G,
                out=dw_acc,
                cu_seqlens_k=cu_offs,
                A_idx=a_idx,
                batch_idx_permute=lpt,
                add_to_output=True,
                tuned=False,
            )
            want = torch.full_like(ref, seed_val) + ref
            if (dw_acc.float() - want.float()).abs().max().item() > tol:
                raise RuntimeError("add_to_output n-major mismatch")
            if not dw2_nmajor:
                dw2_acc = torch.full((num_experts, inter, hidden), seed_val, device=device, dtype=dtype)
                gemm_fn(
                    A.T,
                    G,
                    out=dw2_acc.transpose(-1, -2),
                    cu_seqlens_k=cu_offs,
                    A_idx=a_idx,
                    batch_idx_permute=lpt,
                    add_to_output=True,
                    tuned=False,
                )
                want2 = torch.full_like(ref2, seed_val) + ref2
                if (dw2_acc.float() - want2.float()).abs().max().item() > tol:
                    raise RuntimeError("add_to_output m-major mismatch")
        supports_add = True
    except Exception:
        supports_add = False

    return zeros_empty, supports_add


def _skewed_bench_counts(num_experts: int, total_rows: int) -> list[int]:
    """Generate a realistic skewed MoE expert count vector (load_max ~5x with ~1-2 empty experts) aligned to 16."""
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


def _time_cuda_callable_us(fn: Callable, *, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters


def _best_quack_cfg_time(
    candidates: list[_QuackTileConfig],
    run_cfg_fn: Callable[[_QuackTileConfig], None],
    *,
    warmup: int = 2,
    iters: int = 5,
) -> tuple[_QuackTileConfig | None, float]:
    best_cfg: _QuackTileConfig | None = None
    best_us = float("inf")
    for cfg in candidates:
        try:
            t_us = _time_cuda_callable_us(lambda c=cfg: run_cfg_fn(c), warmup=warmup, iters=iters)
        except Exception:
            continue
        if t_us < best_us:
            best_cfg, best_us = cfg, t_us
    return best_cfg, best_us


def _arbitrate_quack_per_op(
    device: torch.device,
    dtype: torch.dtype,
    vm_verified: list[_QuackTileConfig],
    vk_verified: list[tuple[_QuackTileConfig, str]],
    direct_fns: tuple[Callable, Callable],
    *,
    num_experts: int,
    hidden: int,
    intermediate: int,
) -> tuple[
    str,
    _QuackTileConfig | None,
    _QuackTileConfig | None,
    str,
    _QuackTileConfig | None,
    _QuackTileConfig | None,
    dict[str, _QuackTileConfig | None],
    _QuackTileConfig | None,
    _QuackTileConfig | None,
    bool,
    str,
]:
    """Per-operation 3-way tile arbitration across all 6 GPT-OSS MoE GEMM shapes (``fc1``, ``fc2``, ``dx2``, ``dx1``,
    ``dw1``, ``dw2``) on realistic skewed counts. Temporary benchmark buffers stay strictly within this scope."""
    e_bench = max(2, min(num_experts, 32))
    h_bench = max(128, (hidden // 16) * 16)
    m_bench = max(128, (intermediate // 16) * 16)
    two_m_bench = 2 * m_bench
    wire_bench = ((h_bench + 255) // 256) * 256
    n_recv = 4096
    counts = _skewed_bench_counts(e_bench, n_recv * 4)
    total_rows = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
    lpt = torch.argsort(torch.tensor(counts, dtype=torch.int32, device=device), descending=True, stable=True).to(
        torch.int32
    )
    a_idx_i32 = ((torch.arange(total_rows, dtype=torch.int32, device=device) * 13) % n_recv).to(torch.int32)
    a_idx_i64 = a_idx_i32.long()
    x_wire = torch.randn((n_recv, wire_bench), device=device, dtype=dtype) * 0.02
    x_slice = x_wire[:, :h_bench]
    w1 = torch.randn((e_bench, h_bench, two_m_bench), device=device, dtype=dtype) * 0.02
    w2 = torch.randn((e_bench, m_bench, h_bench), device=device, dtype=dtype) * 0.02
    act = torch.randn((total_rows, m_bench), device=device, dtype=dtype) * 0.02
    dh = torch.randn((total_rows, two_m_bench), device=device, dtype=dtype) * 0.02
    out_2m = torch.empty((total_rows, two_m_bench), device=device, dtype=dtype)
    out_m = torch.empty((total_rows, m_bench), device=device, dtype=dtype)
    out_h = torch.empty((total_rows, h_bench), device=device, dtype=dtype)
    out_dw1 = torch.empty((e_bench, h_bench, two_m_bench), device=device, dtype=dtype)
    out_dw2 = torch.empty((e_bench, m_bench, h_bench), device=device, dtype=dtype)
    out_dw2_t = torch.empty((e_bench, h_bench, m_bench), device=device, dtype=dtype)
    tags: list[str] = []

    def _arb_gathered_vm(label: str, b_mat: torch.Tensor, dst: torch.Tensor) -> tuple[str, _QuackTileConfig | None]:
        try:
            gmm_us = _time_cuda_callable_us(
                lambda: F.grouped_mm(x_slice.index_select(0, a_idx_i64), b_mat, offs=offs), warmup=2, iters=5
            )
        except Exception:
            gmm_us = float("inf")
        g_cfg, g_us = _best_quack_cfg_time(
            vm_verified,
            lambda c: _run_quack_direct_cached(
                c,
                x_slice,
                b_mat,
                dst,
                cu_seqlens_m=cu_offs,
                A_idx=a_idx_i32,
                batch_idx_permute=lpt,
                direct_fns=direct_fns,
            ),
        )
        p_cfg, p_us = _best_quack_cfg_time(
            vm_verified,
            lambda c: _run_quack_direct_cached(
                c,
                x_slice.index_select(0, a_idx_i64),
                b_mat,
                dst,
                cu_seqlens_m=cu_offs,
                A_idx=None,
                batch_idx_permute=lpt,
                direct_fns=direct_fns,
            ),
        )
        if g_cfg is not None and g_us <= min(p_us, gmm_us) * _QUACK_MAX_REGRESSION_RATIO:
            tags.append(f"{label}=gather:{g_cfg.name}({g_us:.0f}us|plain:{p_us:.0f}us|gmm:{gmm_us:.0f}us)")
            return "gather", g_cfg
        if p_cfg is not None and p_us <= gmm_us * _QUACK_MAX_REGRESSION_RATIO:
            tags.append(f"{label}=plain:{p_cfg.name}({p_us:.0f}us|gather:{g_us:.0f}us|gmm:{gmm_us:.0f}us)")
            return "plain", p_cfg
        tags.append(f"{label}=gmm({gmm_us:.0f}us|gather:{g_us:.0f}us|plain:{p_us:.0f}us)")
        return "grouped_mm", None

    def _arb_plain_vm(
        label: str, a_mat: torch.Tensor, b_mat: torch.Tensor, dst: torch.Tensor
    ) -> _QuackTileConfig | None:
        try:
            gmm_us = _time_cuda_callable_us(lambda: F.grouped_mm(a_mat, b_mat, offs=offs), warmup=2, iters=5)
        except Exception:
            gmm_us = float("inf")
        p_cfg, p_us = _best_quack_cfg_time(
            vm_verified,
            lambda c: _run_quack_direct_cached(
                c, a_mat, b_mat, dst, cu_seqlens_m=cu_offs, A_idx=None, batch_idx_permute=lpt, direct_fns=direct_fns
            ),
        )
        if p_cfg is not None and p_us <= gmm_us * _QUACK_MAX_REGRESSION_RATIO:
            tags.append(f"{label}={p_cfg.name}({p_us:.0f}us|gmm:{gmm_us:.0f}us)")
            return p_cfg
        tags.append(f"{label}=gmm({gmm_us:.0f}us|best:{p_cfg.name if p_cfg else 'none'}:{p_us:.0f}us)")
        return None

    fc1_mode, cfg_fc1 = _arb_gathered_vm("fc1", w1, out_2m)
    dx2_mode, cfg_dx2 = _arb_gathered_vm("dx2", w2.transpose(-1, -2), out_m)
    cfg_fc2 = _arb_plain_vm("fc2", act, w2, out_h)
    cfg_dx1 = _arb_plain_vm("dx1", dh, w1.transpose(-1, -2), out_h)

    # Tune small-M (mean <= 64 rows/expert) 1-CTA cluster=(1,1) configs for 1K/2K/4K batch=1 regimes.
    small_m_cfgs: dict[str, _QuackTileConfig | None] = {}
    small_m_pool = [c for c in vm_verified if c.cluster_m == 1 and c.cluster_n == 1 and c.tile_m <= 128]
    if small_m_pool and any(c is not None for c in (cfg_fc1, cfg_fc2, cfg_dx2, cfg_dx1)):
        counts_sm = _skewed_bench_counts(e_bench, e_bench * 48)
        total_rows_sm = sum(counts_sm)
        if 0 < total_rows_sm <= total_rows:
            offs_sm = torch.tensor(counts_sm, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
            cu_sm = F.pad(offs_sm, (1, 0)).to(torch.int32)
            lpt_sm = torch.argsort(
                torch.tensor(counts_sm, dtype=torch.int32, device=device), descending=True, stable=True
            ).to(torch.int32)
            a_idx_sm_i32 = ((torch.arange(total_rows_sm, dtype=torch.int32, device=device) * 13) % n_recv).to(
                torch.int32
            )
            a_idx_sm_i64 = a_idx_sm_i32.long()

            def _arb_small_m(
                label: str,
                base_cfg: _QuackTileConfig | None,
                op_mode: str,
                a_mat_sm: torch.Tensor,
                b_mat: torch.Tensor,
                dst_sm: torch.Tensor,
                *,
                gathered_op: bool,
            ) -> None:
                if base_cfg is None or op_mode == "grouped_mm":
                    return
                cands = small_m_pool if base_cfg in small_m_pool else [base_cfg, *small_m_pool]
                use_gather = gathered_op and op_mode == "gather"
                if use_gather:
                    best_sm, best_us = _best_quack_cfg_time(
                        cands,
                        lambda c: _run_quack_direct_cached(
                            c,
                            a_mat_sm,
                            b_mat,
                            dst_sm,
                            cu_seqlens_m=cu_sm,
                            A_idx=a_idx_sm_i32,
                            batch_idx_permute=lpt_sm,
                            direct_fns=direct_fns,
                        ),
                    )
                elif gathered_op:
                    best_sm, best_us = _best_quack_cfg_time(
                        cands,
                        lambda c: _run_quack_direct_cached(
                            c,
                            a_mat_sm.index_select(0, a_idx_sm_i64),
                            b_mat,
                            dst_sm,
                            cu_seqlens_m=cu_sm,
                            A_idx=None,
                            batch_idx_permute=lpt_sm,
                            direct_fns=direct_fns,
                        ),
                    )
                else:
                    best_sm, best_us = _best_quack_cfg_time(
                        cands,
                        lambda c: _run_quack_direct_cached(
                            c,
                            a_mat_sm,
                            b_mat,
                            dst_sm,
                            cu_seqlens_m=cu_sm,
                            A_idx=None,
                            batch_idx_permute=lpt_sm,
                            direct_fns=direct_fns,
                        ),
                    )
                if best_sm is not None:
                    small_m_cfgs[label] = best_sm
                    if best_sm != base_cfg:
                        tags.append(f"{label}_sm={best_sm.name}({best_us:.0f}us)")

            _arb_small_m("fc1", cfg_fc1, fc1_mode, x_slice, w1, out_2m[:total_rows_sm], gathered_op=True)
            _arb_small_m(
                "dx2", cfg_dx2, dx2_mode, x_slice, w2.transpose(-1, -2), out_m[:total_rows_sm], gathered_op=True
            )
            _arb_small_m("fc2", cfg_fc2, "plain", act[:total_rows_sm], w2, out_h[:total_rows_sm], gathered_op=False)
            _arb_small_m(
                "dx1",
                cfg_dx1,
                "plain",
                dh[:total_rows_sm],
                w1.transpose(-1, -2),
                out_h[:total_rows_sm],
                gathered_op=False,
            )

    vk_all_cfgs = [cfg for cfg, _ in vk_verified]
    vk_full_cfgs = [cfg for cfg, mode in vk_verified if mode == "quack_full"]
    try:
        gmm_dw1_us = _time_cuda_callable_us(
            lambda: F.grouped_mm(x_slice.index_select(0, a_idx_i64).T, dh, offs=offs), warmup=2, iters=5
        )
    except Exception:
        gmm_dw1_us = float("inf")
    dw1_cfg, dw1_us = _best_quack_cfg_time(
        vk_all_cfgs,
        lambda c: _run_quack_direct_cached(
            c,
            x_slice.T,
            dh,
            out_dw1,
            cu_seqlens_k=cu_offs,
            A_idx=a_idx_i32,
            batch_idx_permute=None,
            direct_fns=direct_fns,
        ),
    )
    if dw1_cfg is not None and dw1_us <= gmm_dw1_us * _QUACK_MAX_REGRESSION_RATIO:
        cfg_dw1: _QuackTileConfig | None = dw1_cfg
        tags.append(f"dw1={dw1_cfg.name}({dw1_us:.0f}us|gmm:{gmm_dw1_us:.0f}us)")
    else:
        cfg_dw1 = None
        tags.append(f"dw1=gmm({gmm_dw1_us:.0f}us|best:{dw1_cfg.name if dw1_cfg else 'none'}:{dw1_us:.0f}us)")

    try:
        gmm_dw2_us = _time_cuda_callable_us(
            lambda: F.grouped_mm(act.T, x_slice.index_select(0, a_idx_i64), offs=offs), warmup=2, iters=5
        )
    except Exception:
        gmm_dw2_us = float("inf")
    dw2_nmajor = False
    if vk_full_cfgs:
        dw2_cfg, dw2_us = _best_quack_cfg_time(
            vk_full_cfgs,
            lambda c: _run_quack_direct_cached(
                c,
                x_slice.T,
                act,
                out_dw2.transpose(-1, -2),
                cu_seqlens_k=cu_offs,
                A_idx=a_idx_i32,
                batch_idx_permute=None,
                direct_fns=direct_fns,
            ),
        )
        if dw2_cfg is not None and dw2_us <= gmm_dw2_us * _QUACK_MAX_REGRESSION_RATIO:
            cfg_dw2: _QuackTileConfig | None = dw2_cfg
            tags.append(f"dw2={dw2_cfg.name}({dw2_us:.0f}us|gmm:{gmm_dw2_us:.0f}us)")
        else:
            cfg_dw2 = None
            tags.append(f"dw2=gmm({gmm_dw2_us:.0f}us|best:{dw2_cfg.name if dw2_cfg else 'none'}:{dw2_us:.0f}us)")
    else:
        dw2_nmajor = True
        dw2_cfg, dw2_us = _best_quack_cfg_time(
            vk_all_cfgs,
            lambda c: (
                _run_quack_direct_cached(
                    c,
                    x_slice.T,
                    act,
                    out_dw2_t,
                    cu_seqlens_k=cu_offs,
                    A_idx=a_idx_i32,
                    batch_idx_permute=None,
                    direct_fns=direct_fns,
                ),
                out_dw2_t.transpose(-1, -2).contiguous(),
            ),
        )
        if dw2_cfg is not None and dw2_us <= gmm_dw2_us * _QUACK_MAX_REGRESSION_RATIO:
            cfg_dw2 = dw2_cfg
            tags.append(f"dw2=nmajor:{dw2_cfg.name}({dw2_us:.0f}us|gmm:{gmm_dw2_us:.0f}us)")
        else:
            cfg_dw2 = None
            tags.append(f"dw2=gmm({gmm_dw2_us:.0f}us|best:{dw2_cfg.name if dw2_cfg else 'none'}:{dw2_us:.0f}us)")

    return (
        fc1_mode,
        cfg_fc1,
        cfg_fc2,
        dx2_mode,
        cfg_dx2,
        cfg_dx1,
        small_m_cfgs,
        cfg_dw1,
        cfg_dw2,
        dw2_nmajor,
        ", ".join(tags),
    )


def _select_best_quack_plan(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int = 16,
    hidden: int = 2880,
    intermediate: int = 2880,
) -> tuple[_QuackBackendPlan, str]:
    """Verify SM90 Cooperative/Ping-Pong QuACK tile configs and arbitrate all 6 GPT-OSS MoE GEMM operations
    (``fc1``, ``fc2``, ``dx2``, ``dx1``, ``dw1``, ``dw2``) independently against ``torch._grouped_mm``."""
    override = _quack_config_override()
    if override == "grouped_mm":
        return _QuackBackendPlan("grouped_mm", None, None), "override=grouped_mm"

    direct_fns = _load_quack_direct()
    cap_major = torch.cuda.get_device_capability(device)[0]
    if cap_major == 9:
        if override != "auto" and override in _SM90_QUACK_BY_NAME:
            candidates = (_SM90_QUACK_BY_NAME[override],)
        else:
            candidates = _SM90_QUACK_CANDIDATES
    else:
        cfg = _default_tile_config_for_device(device)
        if cfg is None:
            return _QuackBackendPlan("grouped_mm", None, None), "no QuACK default tile for this device"
        candidates = (cfg,)

    # Single explicit config or missing direct API: skip benchmark and verify directly.
    if direct_fns is None or len(candidates) == 1:
        cfg = candidates[0]
        runner = (
            _make_direct_quack_runner(cfg, direct_fns=direct_fns) if direct_fns is not None else _load_quack_gemm()
        )
        if runner is None:
            return _QuackBackendPlan("grouped_mm", None, None), "quack unavailable"
        mode = verify_quack_distinct_buffer_parity(runner, device=device, dtype=dtype, varlen_k_lpt=False)
        if mode == "grouped_mm":
            return _QuackBackendPlan("grouped_mm", None, None), f"{cfg.name} failed parity"
        vk_lpt = (
            direct_fns is not None
            and verify_quack_distinct_buffer_parity(
                runner, device=device, dtype=dtype, check_varlen_m=False, check_varlen_k=True, varlen_k_lpt=True
            )
            != "grouped_mm"
        )
        dw2_nmajor = mode == "quack_nmajor_dw2"
        zeros_empty, supports_add = _probe_quack_varlen_k_features(
            runner, device=device, dtype=dtype, dw2_nmajor=dw2_nmajor, varlen_k_lpt=vk_lpt
        )
        direct_cfg = cfg if direct_fns is not None else None
        plan = _QuackBackendPlan(
            mode,
            direct_cfg,
            direct_cfg,
            dw2_nmajor=dw2_nmajor,
            varlen_k_lpt=vk_lpt,
            zeros_empty_varlen_k=zeros_empty,
            supports_add_to_output=supports_add,
        )
        return (
            plan,
            f"varlen_m={cfg.name}, varlen_k={cfg.name}, direct={direct_fns is not None}, "
            f"vk_lpt={vk_lpt}, zeros_empty={zeros_empty}, add_out={supports_add}",
        )

    # Verify each candidate once on tiny distinct-buffer/dynamic-shape parity checks before timing real shapes.
    vm_verified: list[_QuackTileConfig] = []
    vk_verified: list[tuple[_QuackTileConfig, str]] = []
    for cfg in candidates:
        runner = _make_direct_quack_runner(cfg, direct_fns=direct_fns)
        if (
            verify_quack_distinct_buffer_parity(
                runner, device=device, dtype=dtype, check_varlen_m=True, check_varlen_k=False
            )
            != "grouped_mm"
        ):
            vm_verified.append(cfg)
        if cfg.tile_m >= 128:
            vk_mode = verify_quack_distinct_buffer_parity(
                runner, device=device, dtype=dtype, check_varlen_m=False, check_varlen_k=True, varlen_k_lpt=False
            )
            if vk_mode != "grouped_mm":
                vk_verified.append((cfg, vk_mode))

    if not vm_verified and not vk_verified:
        return _QuackBackendPlan("grouped_mm", None, None), "all SM90 QuACK candidates failed parity"

    (
        fc1_mode,
        cfg_fc1,
        cfg_fc2,
        dx2_mode,
        cfg_dx2,
        cfg_dx1,
        small_m_cfgs,
        cfg_dw1,
        cfg_dw2,
        dw2_nmajor,
        op_summary,
    ) = _arbitrate_quack_per_op(
        device,
        dtype,
        vm_verified,
        vk_verified,
        direct_fns,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
    )

    best_vm_cfg = cfg_fc1 or cfg_fc2 or cfg_dx2 or cfg_dx1
    best_vk_cfg = cfg_dw1 or cfg_dw2
    vk_winners = tuple(dict.fromkeys(c for c in (cfg_dw1, cfg_dw2) if c is not None))
    vk_lpt = False
    zeros_empty = False
    supports_add = False
    if vk_winners:
        vk_mode_by_cfg = dict(vk_verified)
        vk_lpt = all(
            verify_quack_distinct_buffer_parity(
                _make_direct_quack_runner(c, direct_fns=direct_fns),
                device=device,
                dtype=dtype,
                check_varlen_m=False,
                check_varlen_k=True,
                varlen_k_lpt=True,
            )
            == vk_mode_by_cfg.get(c, "quack_full")
            for c in vk_winners
        )
        feat_results = [
            _probe_quack_varlen_k_features(
                _make_direct_quack_runner(c, direct_fns=direct_fns),
                device=device,
                dtype=dtype,
                dw2_nmajor=dw2_nmajor if c is cfg_dw2 else False,
                varlen_k_lpt=vk_lpt,
            )
            for c in vk_winners
        ]
        zeros_empty = all(z for z, _ in feat_results)
        supports_add = all(a for _, a in feat_results)

    if best_vm_cfg is None and best_vk_cfg is None:
        mode = "grouped_mm"
    elif dw2_nmajor:
        mode = "quack_nmajor_dw2"
    else:
        mode = "quack_full"

    summary = (
        f"{op_summary}; vk_lpt={vk_lpt}, zeros_empty={zeros_empty}, add_out={supports_add}, direct_plan_cache=True"
    )
    return (
        _QuackBackendPlan(
            mode,
            best_vm_cfg,
            best_vk_cfg,
            dw2_nmajor=dw2_nmajor,
            varlen_k_lpt=vk_lpt,
            zeros_empty_varlen_k=zeros_empty,
            supports_add_to_output=supports_add,
            cfg_fc1=cfg_fc1,
            cfg_fc2=cfg_fc2,
            cfg_dx2=cfg_dx2,
            cfg_dx1=cfg_dx1,
            cfg_fc1_small_m=small_m_cfgs.get("fc1"),
            cfg_fc2_small_m=small_m_cfgs.get("fc2"),
            cfg_dx2_small_m=small_m_cfgs.get("dx2"),
            cfg_dx1_small_m=small_m_cfgs.get("dx1"),
            cfg_dw1=cfg_dw1,
            cfg_dw2=cfg_dw2,
            fc1_mode=fc1_mode,
            dx2_mode=dx2_mode,
        ),
        summary,
    )


def _lookup_quack_plan(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int | None = None,
    hidden: int | None = None,
    intermediate: int | None = None,
) -> _QuackBackendPlan | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if num_experts is not None and hidden is not None and intermediate is not None:
        plan = _quack_plan_cache.get((dev_idx, dtype, num_experts, hidden, intermediate))
        if plan is not None:
            return plan
    return _quack_plan_cache.get((dev_idx, dtype))


def resolve_quack_mode(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int = 16,
    hidden: int = 2880,
    intermediate: int = 2880,
) -> str:
    """Resolve and cache the QuACK grouped-GEMM capability and fastest verified per-op tile plan."""
    if not quack_moe_enabled() or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return "grouped_mm"
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    shape_key = (dev_idx, dtype, num_experts, hidden, intermediate)
    base_key = (dev_idx, dtype)
    cached = _quack_mode_cache.get(shape_key)
    if cached is not None:
        return cached
    if torch.cuda.get_device_capability(dev_idx)[0] < 9:
        plan = _QuackBackendPlan("grouped_mm", None, None)
        _quack_mode_cache[shape_key] = _quack_mode_cache[base_key] = "grouped_mm"
        _quack_plan_cache[shape_key] = _quack_plan_cache[base_key] = plan
        return "grouped_mm"
    if _load_quack_direct() is None and _load_quack_gemm() is None:
        plan = _QuackBackendPlan("grouped_mm", None, None)
        _quack_mode_cache[shape_key] = _quack_mode_cache[base_key] = "grouped_mm"
        _quack_plan_cache[shape_key] = _quack_plan_cache[base_key] = plan
        return "grouped_mm"
    plan, summary = _select_best_quack_plan(
        torch.device("cuda", dev_idx), dtype, num_experts=num_experts, hidden=hidden, intermediate=intermediate
    )
    _quack_plan_cache[shape_key] = _quack_plan_cache[base_key] = plan
    _quack_mode_cache[shape_key] = _quack_mode_cache[base_key] = plan.mode
    if is_global_main_process():
        logger.info(f"GptOss SonicMoE grouped GEMM backend on {dtype}: {plan.mode} ({summary})")
    return plan.mode


def build_lpt_schedule(
    counts: tuple[int, ...] | None,
    offs_i32: torch.Tensor,
    device: torch.device,
    *,
    cu_offs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Longest-Processing-Time-First expert permutation ``[E]`` (int32) computed 100% on-device (zero host-to-device
    ``cudaMemcpyAsync``) and whether any expert is empty."""
    del device
    if cu_offs is not None:
        cnt = cu_offs[1:] - cu_offs[:-1]
    else:
        prev = F.pad(offs_i32[:-1], (1, 0))
        cnt = offs_i32 - prev
    order_t = torch.argsort(cnt, descending=True, stable=True).to(torch.int32)
    has_empty = any(c == 0 for c in counts) if counts is not None else True
    return order_t, has_empty


def _empty_expert_indices(counts: tuple[int, ...] | None) -> tuple[int, ...] | None:
    """Return tuple of local expert indices with 0 received tokens (``None`` when counts are unknown)."""
    if counts is None:
        return None
    return tuple(idx for idx, count in enumerate(counts) if count == 0)


def _alloc_varlen_k_output(
    shape: tuple[int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    empty_experts: tuple[int, ...] | None,
    has_empty_expert: bool,
    zeros_empty_varlen_k: bool = False,
) -> torch.Tensor:
    """Allocate ``varlen_k`` output: pure ``torch.empty`` when QuACK natively zeroes empty experts, else sparse
    per-empty-expert ``zero_()`` (eliminating 94-100% of ``FillFunctor`` HBM traffic on skewed EP)."""
    if zeros_empty_varlen_k:
        return torch.empty(shape, device=device, dtype=dtype)
    if empty_experts is not None:
        out = torch.empty(shape, device=device, dtype=dtype)
        for e in empty_experts:
            out[e].zero_()
        return out
    if has_empty_expert:
        return torch.zeros(shape, device=device, dtype=dtype)
    return torch.empty(shape, device=device, dtype=dtype)


def _resolve_varlen_m_op(
    plan: _QuackBackendPlan | None,
    op_kind: str,
    *,
    total_m: int | None = None,
    num_experts: int | None = None,
) -> tuple[str, _QuackTileConfig | None]:
    """Return ``(dispatch_mode, tile_cfg)`` for a ``varlen_m`` op (``fc1``/``fc2``/``dx2``/``dx1``),
    routing ``total_m <= 64 * E_local`` to small-M cluster=(1,1) tiles with zero host sync."""
    if plan is None:
        return "default", None
    use_small_m = (
        total_m is not None
        and num_experts is not None
        and num_experts > 0
        and total_m <= _QUACK_SMALL_M_ROWS_PER_EXPERT * num_experts
    )
    has_per_op = bool(plan.fc1_mode or plan.dx2_mode)
    if has_per_op:
        if op_kind == "fc1":
            cfg = (
                plan.cfg_fc1_small_m
                if (use_small_m and plan.cfg_fc1 is not None and plan.cfg_fc1_small_m is not None)
                else plan.cfg_fc1
            )
            return plan.fc1_mode, cfg
        if op_kind == "dx2":
            cfg = (
                plan.cfg_dx2_small_m
                if (use_small_m and plan.cfg_dx2 is not None and plan.cfg_dx2_small_m is not None)
                else plan.cfg_dx2
            )
            return plan.dx2_mode, cfg
        if op_kind == "fc2":
            cfg = (
                plan.cfg_fc2_small_m
                if (use_small_m and plan.cfg_fc2 is not None and plan.cfg_fc2_small_m is not None)
                else plan.cfg_fc2
            )
            return ("plain", cfg) if cfg is not None else ("grouped_mm", None)
        if op_kind == "dx1":
            cfg = (
                plan.cfg_dx1_small_m
                if (use_small_m and plan.cfg_dx1 is not None and plan.cfg_dx1_small_m is not None)
                else plan.cfg_dx1
            )
            return ("plain", cfg) if cfg is not None else ("grouped_mm", None)
    if plan.varlen_m_cfg is None:
        return "grouped_mm", None
    return "default", plan.varlen_m_cfg


def _resolve_varlen_k_op(plan: _QuackBackendPlan | None, op_kind: str) -> tuple[bool, _QuackTileConfig | None]:
    """Return ``(force_grouped_mm, tile_cfg)`` for a ``varlen_k`` op (``dw1``/``dw2``)."""
    if plan is None:
        return False, None
    has_per_op = bool(plan.fc1_mode or plan.dx2_mode)
    if has_per_op:
        if op_kind == "dw1":
            return (plan.cfg_dw1 is None), plan.cfg_dw1
        if op_kind == "dw2":
            return (plan.cfg_dw2 is None), plan.cfg_dw2
    if plan.varlen_k_cfg is None:
        return True, None
    return False, plan.varlen_k_cfg


def sonic_varlen_m_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    *,
    A_idx_i32: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    mode: str = "grouped_mm",
    out: torch.Tensor | None = None,
    plan: _QuackBackendPlan | None = None,
    op_kind: str = "",
) -> torch.Tensor:
    """Compute grouped ``A[A_idx] @ B`` with cached-plan QuACK SM90 persistent WGMMA + gather_A when active,
    else ``grouped_mm``. Writes into ``out`` when provided."""
    total_m = A_idx_i32.shape[0] if A_idx_i32 is not None else A.shape[0]
    out_n = B.shape[-1]
    if total_m == 0:
        return out if out is not None else A.new_empty((0, out_n))
    if mode.startswith("quack") and cu_offs is not None and A.is_cuda:
        if plan is None:
            plan = _lookup_quack_plan(A.device, A.dtype)
        op_mode, op_cfg = _resolve_varlen_m_op(
            plan,
            op_kind,
            total_m=total_m,
            num_experts=int(offs_i32.shape[0]),
        )
        if op_mode == "grouped_mm":
            res = _ref_varlen_m(A, B, offs_i32, A_idx_i32)
            if out is not None:
                out.copy_(res)
                return out
            return res
        a_src = A
        a_idx_use = A_idx_i32
        if op_mode == "plain" and a_idx_use is not None:
            idx = a_idx_use if a_idx_use.dtype in (torch.int32, torch.int64) else a_idx_use.long()
            a_src = a_src.index_select(0, idx)
            a_idx_use = None
        align_elems = max(1, 16 // max(1, a_src.element_size()))
        if (
            a_src.stride(-1) != 1
            or (a_src.ndim == 2 and (a_src.stride(0) < a_src.shape[1] or a_src.stride(0) % align_elems != 0))
            or (a_src.numel() > 0 and a_src.data_ptr() % 16 != 0)
        ):
            a_src = a_src.contiguous()
        cu_m = cu_offs if cu_offs.dtype is torch.int32 else cu_offs.to(torch.int32)
        a_idx = (
            None if a_idx_use is None else (a_idx_use if a_idx_use.dtype is torch.int32 else a_idx_use.to(torch.int32))
        )
        perm = None if lpt_perm is None else (lpt_perm if lpt_perm.dtype is torch.int32 else lpt_perm.to(torch.int32))
        dst = out if out is not None else torch.empty((total_m, out_n), device=a_src.device, dtype=a_src.dtype)
        direct = _quack_direct_fns if _quack_direct_checked else _load_quack_direct()
        if op_cfg is not None and direct is not None:
            _run_quack_direct_cached(
                op_cfg,
                a_src,
                B,
                dst,
                cu_seqlens_m=cu_m,
                A_idx=a_idx,
                batch_idx_permute=perm,
                direct_fns=direct,
            )
            return dst
        gemm_fn = _load_quack_gemm()
        if gemm_fn is not None:
            gemm_fn(
                a_src,
                B,
                out=dst,
                cu_seqlens_m=cu_m,
                A_idx=a_idx,
                batch_idx_permute=perm,
                tuned=False,
            )
            return dst
    res = _ref_varlen_m(A, B, offs_i32, A_idx_i32)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _uses_dw2_strided_add(mode: str, dtype: torch.dtype) -> bool:
    return mode == "quack_nmajor_dw2" and dtype is torch.bfloat16 and env_flag("HALO_GPTOSS_DW2_STRIDED_ADD", False)


def sonic_varlen_k_gemm(
    A_m_major: torch.Tensor,
    B_kn: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    *,
    A_idx_i32: torch.Tensor | None,
    transpose_out: bool,
    has_empty_expert: bool,
    empty_experts: tuple[int, ...] | None = None,
    lpt_perm: torch.Tensor | None = None,
    mode: str = "grouped_mm",
    accum_into: torch.Tensor | None = None,
    plan: _QuackBackendPlan | None = None,
    op_kind: str = "",
) -> torch.Tensor:
    """Compute grouped weight gradient ``A_m_major[:, A_idx] @ B_kn`` (or its transpose for ``dW2``).
    When ``accum_into`` is provided, accumulates in-place (via QuACK ``add_to_output=True`` when verified,
    else ``accum_into.add_(delta)``) to avoid allocating a second ``dW`` buffer in 2-wave backward."""
    num_experts = offs_i32.shape[0]
    m_dim = A_m_major.shape[0]
    n_dim = B_kn.shape[-1]
    out_shape = (num_experts, n_dim, m_dim) if transpose_out else (num_experts, m_dim, n_dim)
    if B_kn.shape[0] == 0:
        return accum_into if accum_into is not None else B_kn.new_zeros(out_shape)
    if mode.startswith("quack") and cu_offs is not None and A_m_major.is_cuda:
        if plan is None:
            plan = _lookup_quack_plan(B_kn.device, B_kn.dtype)
        force_gmm, op_cfg = _resolve_varlen_k_op(plan, op_kind)
        if force_gmm:
            delta = _ref_varlen_k(A_m_major, B_kn, offs_i32, A_idx_i32, transpose_out=transpose_out)
            if accum_into is not None:
                accum_into.add_(delta)
                return accum_into
            return delta
        if A_m_major.stride(-2) != 1:
            A_m_major = A_m_major.T.contiguous().T
        if B_kn.stride(-1) != 1:
            B_kn = B_kn.contiguous()
        cu_k = cu_offs if cu_offs.dtype is torch.int32 else cu_offs.to(torch.int32)
        a_idx = (
            None if A_idx_i32 is None else (A_idx_i32 if A_idx_i32.dtype is torch.int32 else A_idx_i32.to(torch.int32))
        )
        direct = _quack_direct_fns if _quack_direct_checked else _load_quack_direct()
        use_direct = op_cfg is not None and direct is not None
        zeros_empty = bool(plan.zeros_empty_varlen_k) if plan is not None else False
        can_add_in_place = (
            accum_into is not None
            and accum_into.dtype == B_kn.dtype
            and accum_into.is_contiguous()
            and plan is not None
            and plan.supports_add_to_output
            and (not transpose_out or (mode == "quack_full" and not plan.dw2_nmajor))
        )
        vk_perm = (
            lpt_perm
            if (
                use_direct
                and plan is not None
                and plan.varlen_k_lpt
                and lpt_perm is not None
                and lpt_perm.dtype is torch.int32
            )
            else None
        )
        if use_direct:
            cfg = op_cfg
            if can_add_in_place and accum_into is not None:
                target = accum_into.transpose(-1, -2) if transpose_out else accum_into
                _run_quack_direct_cached(
                    cfg,
                    A_m_major,
                    B_kn,
                    target,
                    cu_seqlens_k=cu_k,
                    A_idx=a_idx,
                    batch_idx_permute=vk_perm,
                    add_to_output=True,
                    direct_fns=direct,
                )
                return accum_into
            if not transpose_out:
                out = _alloc_varlen_k_output(
                    (num_experts, m_dim, n_dim),
                    device=B_kn.device,
                    dtype=B_kn.dtype,
                    empty_experts=empty_experts,
                    has_empty_expert=has_empty_expert,
                    zeros_empty_varlen_k=zeros_empty,
                )
                _run_quack_direct_cached(
                    cfg,
                    A_m_major,
                    B_kn,
                    out,
                    cu_seqlens_k=cu_k,
                    A_idx=a_idx,
                    batch_idx_permute=vk_perm,
                    direct_fns=direct,
                )
                if accum_into is not None:
                    accum_into.add_(out)
                    return accum_into
                return out
            if mode == "quack_full" and not plan.dw2_nmajor:
                out = _alloc_varlen_k_output(
                    (num_experts, n_dim, m_dim),
                    device=B_kn.device,
                    dtype=B_kn.dtype,
                    empty_experts=empty_experts,
                    has_empty_expert=has_empty_expert,
                    zeros_empty_varlen_k=zeros_empty,
                )
                _run_quack_direct_cached(
                    cfg,
                    A_m_major,
                    B_kn,
                    out.transpose(-1, -2),
                    cu_seqlens_k=cu_k,
                    A_idx=a_idx,
                    batch_idx_permute=vk_perm,
                    direct_fns=direct,
                )
                if accum_into is not None:
                    accum_into.add_(out)
                    return accum_into
                return out
            out_t = _alloc_varlen_k_output(
                (num_experts, m_dim, n_dim),
                device=B_kn.device,
                dtype=B_kn.dtype,
                empty_experts=empty_experts,
                has_empty_expert=has_empty_expert,
                zeros_empty_varlen_k=zeros_empty,
            )
            _run_quack_direct_cached(
                cfg,
                A_m_major,
                B_kn,
                out_t,
                cu_seqlens_k=cu_k,
                A_idx=a_idx,
                batch_idx_permute=vk_perm,
                direct_fns=direct,
            )
            res = out_t.transpose(-1, -2)
            add_strided = (
                op_kind == "dw2"
                and accum_into is not None
                and accum_into.dtype == out_t.dtype
                and accum_into.is_contiguous()
                and _uses_dw2_strided_add(mode, out_t.dtype)
            )
            # Add the BF16-rounded GEMM result without writing a second, transposed gradient slab.
            if not add_strided:
                res = res.contiguous()
            if accum_into is not None:
                accum_into.add_(res)
                return accum_into
            return res

        gemm_fn = _load_quack_gemm()
        if gemm_fn is not None:
            if not transpose_out:
                out = _alloc_varlen_k_output(
                    (num_experts, m_dim, n_dim),
                    device=B_kn.device,
                    dtype=B_kn.dtype,
                    empty_experts=empty_experts,
                    has_empty_expert=has_empty_expert,
                    zeros_empty_varlen_k=zeros_empty,
                )
                gemm_fn(A_m_major, B_kn, out=out, cu_seqlens_k=cu_k, A_idx=a_idx, tuned=False)
                if accum_into is not None:
                    accum_into.add_(out)
                    return accum_into
                return out
            if mode == "quack_full":
                out = _alloc_varlen_k_output(
                    (num_experts, n_dim, m_dim),
                    device=B_kn.device,
                    dtype=B_kn.dtype,
                    empty_experts=empty_experts,
                    has_empty_expert=has_empty_expert,
                    zeros_empty_varlen_k=zeros_empty,
                )
                gemm_fn(
                    A_m_major,
                    B_kn,
                    out=out.transpose(-1, -2),
                    cu_seqlens_k=cu_k,
                    A_idx=a_idx,
                    tuned=False,
                )
                if accum_into is not None:
                    accum_into.add_(out)
                    return accum_into
                return out
            out_t = _alloc_varlen_k_output(
                (num_experts, m_dim, n_dim),
                device=B_kn.device,
                dtype=B_kn.dtype,
                empty_experts=empty_experts,
                has_empty_expert=has_empty_expert,
                zeros_empty_varlen_k=zeros_empty,
            )
            gemm_fn(A_m_major, B_kn, out=out_t, cu_seqlens_k=cu_k, A_idx=a_idx, tuned=False)
            res = out_t.transpose(-1, -2).contiguous()
            if accum_into is not None:
                accum_into.add_(res)
                return accum_into
            return res
    delta = _ref_varlen_k(A_m_major, B_kn, offs_i32, A_idx_i32, transpose_out=transpose_out)
    if accum_into is not None:
        accum_into.add_(delta)
        return accum_into
    return delta


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "grad_out_stride", "num_splits"])
    def _sonic_db2_and_ds_bias_kernel(
        grad_out_ptr,
        bias_ptr,
        offs_ptr,
        weight_ptr,
        token_idx_ptr,
        partial_ds_bias_ptr,
        dbias_out_ptr,
        n_rows,
        num_experts,
        hidden,
        grad_out_stride,
        num_splits,
        WRITE_DB2: tl.constexpr,
        WRITE_DS_BIAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Roofline tiled zero-``grad_expert`` pass computing ``d_b2[e, h] = sum_{i in e} s_i * dO[tok(i), h]``
        and ``partial_ds_bias[tile_h, i] = <dO[tok(i), tile_h], b2[e, tile_h]>`` at ``BLOCK_H=1024, num_warps=4``
        (8 bf16/thread LDG.128, ~24 regs/thread, 0 local-memory spills on hidden=2880)."""
        e = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_s = tl.program_id(2)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = pid_h * BLOCK_H + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), 8), BLOCK_H)
        mask = cols < hidden
        cols_i64 = cols.to(tl.int64)
        e_i64 = e.to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        hidden_i64 = tl.cast(hidden, tl.int64)
        go_stride_i64 = tl.cast(grad_out_stride, tl.int64)
        ds_row_base = pid_h.to(tl.int64) * n_rows_i64

        if WRITE_DS_BIAS:
            b = tl.load(
                bias_ptr + e_i64 * hidden_i64 + cols_i64, mask=mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)

        acc_db = tl.zeros((BLOCK_H,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            grad = tl.load(
                grad_out_ptr + token * go_stride_i64 + cols_i64,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if WRITE_DB2:
                w = tl.load(weight_ptr + row, eviction_policy="evict_last").to(tl.float32)
                acc_db += (grad * w).to(grad_out_ptr.dtype.element_ty).to(tl.float32)
            if WRITE_DS_BIAS:
                tl.store(partial_ds_bias_ptr + ds_row_base + row, tl.sum(grad * b, axis=0))

        if WRITE_DB2:
            out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
            tl.store(
                dbias_out_ptr + out_row * hidden_i64 + cols_i64,
                acc_db.to(dbias_out_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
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
        PREACT_HAS_BIAS: tl.constexpr = False,
    ):
        """Roofline SonicMoE exact adjoint epilogue (``BLOCK_W=1024, num_warps=4``, 8 bf16/thread LDG.128/STG.128):
        recomputes ``A_i = GLU(H_i + b_1)`` in registers, computes ``ds_partial[tile, i] = <dA_tilde_i, A_i>``,
        emits ``A'_i = s_i * A_i`` for ``dW2``, computes ``dH_i = dGLU(s_i * dA_tilde_i, H_i + b_1)``, and
        accumulates deterministic split-segment ``d_b1``."""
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

        cols = pid_w * BLOCK_W + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_W), 8), BLOCK_W)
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

        if HAS_BIAS and not PREACT_HAS_BIAS:
            gb = tl.load(
                gate_bias_ptr + e_i64 * sgb + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            ub = tl.load(
                up_bias_ptr + e_i64 * sub + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)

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
            if HAS_BIAS and not PREACT_HAS_BIAS:
                gate = gate + gb
                up = up + ub
                if CAST_BF16:
                    gate = gate.to(tl.bfloat16).to(tl.float32)
                    up = up.to(tl.bfloat16).to(tl.float32)

            da_tilde = tl.load(
                da_tilde_ptr + row * width_i64 + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            s = tl.load(weight_ptr + row, eviction_policy="evict_last").to(tl.float32)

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
            tl.store(a_prime_ptr + row * width_i64 + cols_i64, a_prime, mask=col_mask, eviction_policy="evict_first")

            da = da_tilde * s
            dglu = sig + gate_c * alpha * sig * (1.0 - sig)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(gate <= limit, 1.0, 0.0)
            dgate_out = (da * (up_c + 1.0) * dglu * gate_in).to(dgate_ptr.dtype.element_ty)
            dup_out = (da * glu * up_in).to(dup_ptr.dtype.element_ty)
            tl.store(dgate_ptr + row * sdg + cols_i64, dgate_out, mask=col_mask, eviction_policy="evict_first")
            tl.store(dup_ptr + row * sdu + cols_i64, dup_out, mask=col_mask, eviction_policy="evict_first")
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

    @triton.jit(do_not_specialize=["n_rows"])
    def _gptoss_glu_bias_fwd_interleaved_kernel(
        gu_ptr,
        bias_ptr,
        eids_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gu,
        stride_b,
        alpha,
        limit,
        HAS_BIAS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_W: tl.constexpr,
        ALIGNED_WIDTH: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Coalesced LDG.128 forward clamped-SwiGLU + bias for interleaved ``[g0, u0, ...]`` ``gate_up``."""
        row = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1)
        cols = pid_w * BLOCK_W + tl.max_contiguous(tl.arange(0, BLOCK_W), BLOCK_W)
        col_mask = cols < width
        pair_cols = pid_w * (2 * BLOCK_W) + tl.max_contiguous(
            tl.multiple_of(tl.arange(0, 2 * BLOCK_W), 8), 2 * BLOCK_W
        )
        pair_mask = pair_cols < (2 * width)
        out_row = row * tl.cast(width, tl.int64)
        if ALIGNED_WIDTH:
            col_mask = tl.max_constancy(col_mask, 8)
            pair_mask = tl.max_constancy(pair_mask, 8)
            out_row = tl.multiple_of(out_row, 8)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        gu_pair = tl.load(
            gu_ptr + row * tl.cast(stride_gu, tl.int64) + pair_cols.to(tl.int64),
            mask=pair_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if HAS_BIAS:
            e = tl.load(eids_ptr + row).to(tl.int64)
            b_pair = tl.load(
                bias_ptr + e * tl.cast(stride_b, tl.int64) + pair_cols.to(tl.int64),
                mask=pair_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            gu_pair = gu_pair + b_pair
            if CAST_BF16:
                gu_pair = gu_pair.to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(tl.reshape(gu_pair, (BLOCK_W, 2)))
        gate_c = tl.minimum(gate, limit)
        up_c = tl.minimum(tl.maximum(up, -limit), limit)
        out = (up_c + 1.0) * (gate_c * tl.sigmoid(gate_c * alpha))
        tl.store(
            out_ptr + out_row + cols.to(tl.int64),
            out.to(out_ptr.dtype.element_ty),
            mask=col_mask,
            eviction_policy="evict_first",
        )

    @triton.jit(do_not_specialize=["n_rows", "num_splits"])
    def _sonic_dglu_ds_aprime_db1_interleaved_kernel(
        gu_ptr,
        b1_ptr,
        offs_ptr,
        da_tilde_ptr,
        weight_ptr,
        dh_ptr,
        a_prime_ptr,
        partial_ds_ptr,
        db1_out_ptr,
        n_rows,
        num_experts,
        width,
        stride_gu,
        stride_b1,
        stride_dh,
        stride_db1_out,
        alpha,
        limit,
        num_splits,
        HAS_BIAS: tl.constexpr,
        WRITE_DB1: tl.constexpr,
        WRITE_DS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        PREACT_HAS_BIAS: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Coalesced LDG.128/STG.128 exact adjoint epilogue for interleaved ``[g0, u0, ...]`` ``gate_up``."""
        e = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_s = tl.program_id(2)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = pid_w * BLOCK_W + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_W), 8), BLOCK_W)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        pair_cols = pid_w * (2 * BLOCK_W) + tl.max_contiguous(
            tl.multiple_of(tl.arange(0, 2 * BLOCK_W), 8), 2 * BLOCK_W
        )
        pair_mask = pair_cols < (2 * width)
        pair_cols_i64 = pair_cols.to(tl.int64)

        e_i64 = e.to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        width_i64 = tl.cast(width, tl.int64)
        sgu = tl.cast(stride_gu, tl.int64)
        sb1 = tl.cast(stride_b1, tl.int64)
        sdh = tl.cast(stride_dh, tl.int64)
        sdb1 = tl.cast(stride_db1_out, tl.int64)
        ds_row_base = pid_w.to(tl.int64) * n_rows_i64

        if HAS_BIAS and not PREACT_HAS_BIAS:
            b1_pair = tl.load(
                b1_ptr + e_i64 * sb1 + pair_cols_i64, mask=pair_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)

        acc_gb = tl.zeros((BLOCK_W,), dtype=tl.float32)
        acc_ub = tl.zeros((BLOCK_W,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            gu_pair = tl.load(
                gu_ptr + row * sgu + pair_cols_i64, mask=pair_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if HAS_BIAS and not PREACT_HAS_BIAS:
                gu_pair = gu_pair + b1_pair
                if CAST_BF16:
                    gu_pair = gu_pair.to(tl.bfloat16).to(tl.float32)
            gate, up = tl.split(tl.reshape(gu_pair, (BLOCK_W, 2)))

            da_tilde = tl.load(
                da_tilde_ptr + row * width_i64 + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            s = tl.load(weight_ptr + row, eviction_policy="evict_last").to(tl.float32)

            gate_c = tl.minimum(gate, limit)
            up_c = tl.minimum(tl.maximum(up, -limit), limit)
            sig = tl.sigmoid(gate_c * alpha)
            glu = gate_c * sig
            act = (up_c + 1.0) * glu
            act_q = act.to(a_prime_ptr.dtype.element_ty).to(tl.float32)

            if WRITE_DS:
                tl.store(partial_ds_ptr + ds_row_base + row, tl.sum(da_tilde * act_q, axis=0))

            a_prime = (act_q * s).to(a_prime_ptr.dtype.element_ty)
            tl.store(a_prime_ptr + row * width_i64 + cols_i64, a_prime, mask=col_mask, eviction_policy="evict_first")

            da = da_tilde * s
            dglu = sig + gate_c * alpha * sig * (1.0 - sig)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(gate <= limit, 1.0, 0.0)
            dgate_out = (da * (up_c + 1.0) * dglu * gate_in).to(dh_ptr.dtype.element_ty)
            dup_out = (da * glu * up_in).to(dh_ptr.dtype.element_ty)
            dh_pair = tl.interleave(dgate_out, dup_out)
            tl.store(dh_ptr + row * sdh + pair_cols_i64, dh_pair, mask=pair_mask, eviction_policy="evict_first")
            if WRITE_DB1:
                acc_gb += dgate_out.to(tl.float32)
                acc_ub += dup_out.to(tl.float32)

        if WRITE_DB1:
            out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
            db_pair = tl.interleave(acc_gb.to(db1_out_ptr.dtype.element_ty), acc_ub.to(db1_out_ptr.dtype.element_ty))
            tl.store(
                db1_out_ptr + out_row * sdb1 + pair_cols_i64, db_pair, mask=pair_mask, eviction_policy="evict_first"
            )

    @triton.jit(do_not_specialize=["n_slots", "n_valid"])
    def _gather_grad_weights_kernel(
        grad_sw_ptr,
        dest_ptr,
        out_ptr,
        n_slots,
        n_valid,
        BLOCK: tl.constexpr,
    ):
        """Fused zero-pad gather for routing weight gradients: ``out[i] = grad_sw[dest[i]] if dest[i] < n_valid else 0``
        (eliminates ``F.pad`` allocation/copy and supports compact int32 ``dest`` directly)."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_slots
        idx = tl.load(dest_ptr + offs, mask=mask, other=n_valid).to(tl.int64)
        valid = mask & (idx < n_valid)
        val = tl.load(grad_sw_ptr + idx, mask=valid, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, val, mask=mask)

    @triton.jit(do_not_specialize=["n_slots", "n_valid", "n_tiles"])
    def _gather_reduce_grad_weights_kernel(
        partial_ds_ptr,
        dest_ptr,
        out_ptr,
        n_slots,
        n_valid,
        n_tiles,
        BLOCK: tl.constexpr,
    ):
        """Fused ``shared_partial_ds.sum(dim=0)`` + zero-pad ``dest`` gather into ``[N_recv, top_k]`` fp32.
        Eliminates the standalone ``sum(dim=0)`` kernel launch and ``[N_sorted]`` buffer before
        ``dispatch_backward_async`` while reading the small L2-resident ``[n_tiles, n_valid]`` partial slab."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_slots
        n_valid_i64 = tl.cast(n_valid, tl.int64)
        idx = tl.load(dest_ptr + offs, mask=mask, other=n_valid).to(tl.int64)
        valid = mask & (idx < n_valid_i64)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        ptr_off = idx
        for _ in range(0, n_tiles):
            acc += tl.load(partial_ds_ptr + ptr_off, mask=valid, other=0.0).to(tl.float32)
            ptr_off += n_valid_i64
        tl.store(out_ptr + offs, acc, mask=mask)

    @triton.jit(do_not_specialize=["num_splits", "total_elems"])
    def _reduce_splits_to_dtype_kernel(
        partial_ptr,
        out_ptr,
        num_splits,
        total_elems,
        BLOCK: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Deterministic fp32 split reduction with fused target-dtype store (eliminates intermediate fp32 tensor and
        ``aten::to`` cast after ``_sonic_db2_and_ds_bias`` / ``_sonic_dglu_ds_aprime_db1``)."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elems
        stride = tl.cast(total_elems, tl.int64)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        for s in range(0, num_splits):
            acc += tl.load(partial_ptr + s * stride + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _reduce_splits_to_dtype(partial: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Reduce ``partial [num_splits, *shape]`` in deterministic fp32 and emit ``[*shape]`` directly in ``out_dtype``."""
    out_shape = partial.shape[1:]
    num_splits = int(partial.shape[0])
    total_elems = int(partial[0].numel())
    if triton is None or not partial.is_cuda or total_elems == 0:
        res = partial.sum(dim=0)
        return res if res.dtype is out_dtype else res.to(out_dtype)
    out = torch.empty(out_shape, device=partial.device, dtype=out_dtype)
    use_pdl = triton_pdl_enabled(partial.device)
    _reduce_splits_to_dtype_kernel[(triton.cdiv(total_elems, 1024),)](
        partial,
        out,
        num_splits,
        total_elems,
        BLOCK=1024,
        num_warps=4,
        USE_PDL=use_pdl,
        **pdl_launch_kwargs(use_pdl),
    )
    return out


def _sonic_glu_bias_fwd(
    gate_up: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    eids: torch.Tensor,
    alpha: float,
    limit: float,
    cast_bf16: bool,
    *,
    out: torch.Tensor | None = None,
    interleaved: bool = False,
) -> torch.Tensor:
    n_rows, two_m = gate_up.shape
    width = two_m // 2
    if n_rows == 0:
        return out if out is not None else gate_up.new_empty((0, width))
    has_bias = gate_up_bias is not None
    if triton is None or not gate_up.is_cuda:
        if interleaved:
            gate = gate_up[:, ::2]
            up = gate_up[:, 1::2]
            if has_bias:
                b = gate_up_bias.index_select(0, eids)
                gate = gate + b[:, ::2]
                up = up + b[:, 1::2]
        else:
            gate = gate_up[:, :width]
            up = gate_up[:, width:]
            if has_bias:
                b = gate_up_bias.index_select(0, eids)
                gate = gate + b[:, :width]
                up = up + b[:, width:]
        gate_c = gate.float().clamp(max=limit)
        up_c = up.float().clamp(min=-limit, max=limit)
        res = ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gate_up.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    dst = out if out is not None else torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    if interleaved:
        block_w = _SONIC_BLOCK_W_INTERLEAVED
        use_pdl = triton_pdl_enabled(gate_up.device)
        _gptoss_glu_bias_fwd_interleaved_kernel[(n_rows, triton.cdiv(width, block_w))](
            gate_up,
            gate_up_bias if has_bias else gate_up,
            eids,
            dst,
            n_rows,
            width,
            gate_up.stride(0),
            gate_up_bias.stride(0) if has_bias else 0,
            alpha,
            limit,
            HAS_BIAS=has_bias,
            CAST_BF16=cast_bf16,
            BLOCK_W=block_w,
            ALIGNED_WIDTH=width % 8 == 0,
            num_warps=_SONIC_NUM_WARPS,
            USE_PDL=use_pdl,
            **pdl_launch_kwargs(use_pdl),
        )
        return dst
    grid, tile = _glu_tile(n_rows, width)
    gb_ptr = gate_up_bias[:, :width] if has_bias else gate_up
    ub_ptr = gate_up_bias[:, width:] if has_bias else gate_up
    _gptoss_glu_bias_fwd_kernel[grid](
        gate_up[:, :width],
        gate_up[:, width:],
        gb_ptr,
        ub_ptr,
        eids,
        dst,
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
    return dst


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
    if not dx_sorted.is_contiguous():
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


def _finalize_deferred_bias(
    grad_or_partial: torch.Tensor | None, target_dtype: torch.dtype | None
) -> torch.Tensor | None:
    """Finalize a split-partial ``[num_splits, num_experts, width]`` fp32 bias buffer into ``target_dtype``, or
    pass through an already-reduced 2D gradient unchanged."""
    if grad_or_partial is not None and grad_or_partial.ndim == 3 and target_dtype is not None:
        return _reduce_splits_to_dtype(grad_or_partial, target_dtype)
    return grad_or_partial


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
    partial_ds_bias_out: torch.Tensor | None = None,
    defer_split_reduce: bool = False,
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

    if triton is None or not grad_out.is_cuda:
        go_slice = grad_out[:, :hidden]
        gathered = go_slice.index_select(0, sorted_token_idx.long())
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
    num_splits = _sonic_roofline_splits(n_sorted, num_experts)
    n_h_tiles = triton.cdiv(hidden, _SONIC_BLOCK_H)
    if need_ds_bias:
        partial_ds_bias = (
            partial_ds_bias_out
            if partial_ds_bias_out is not None
            else torch.empty((n_h_tiles, n_sorted), device=grad_out.device, dtype=torch.float32)
        )
    else:
        partial_ds_bias = weights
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
    _sonic_db2_and_ds_bias_kernel[(num_experts, n_h_tiles, num_splits)](
        grad_out,
        down_bias if has_bias else grad_out,
        offs_i32,
        weights,
        sorted_token_idx,
        partial_ds_bias,
        db2_out,
        n_sorted,
        num_experts,
        hidden,
        grad_out.stride(0),
        num_splits,
        WRITE_DB2=need_db2,
        WRITE_DS_BIAS=need_ds_bias,
        BLOCK_H=_SONIC_BLOCK_H,
        num_warps=_SONIC_NUM_WARPS,
    )
    if need_db2 and num_splits > 1:
        db2 = partial if defer_split_reduce else _reduce_splits_to_dtype(partial, down_bias.dtype)
    if not need_ds_bias:
        return db2, None
    if partial_ds_bias_out is not None:
        return db2, partial_ds_bias
    ds_bias = partial_ds_bias[0] if n_h_tiles == 1 else partial_ds_bias.sum(dim=0)
    return db2, ds_bias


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
    dh_out: torch.Tensor | None = None,
    a_prime_out: torch.Tensor | None = None,
    shared_partial_ds: torch.Tensor | None = None,
    partial_ds_row_offset: int = 0,
    defer_split_reduce: bool = False,
    defer_ds_reduce: bool = False,
    interleaved: bool = False,
    preact_has_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_rows, two_m = gate_up.shape
    width = two_m // 2
    num_experts = offs_i32.shape[0]
    has_bias = gate_up_bias is not None
    if n_rows == 0:
        dh = dh_out if dh_out is not None else gate_up.new_empty((0, two_m))
        a_prime = a_prime_out if a_prime_out is not None else gate_up.new_empty((0, width))
        db1 = (
            torch.zeros((num_experts, two_m), device=gate_up.device, dtype=gate_up_bias.dtype)
            if (has_bias and need_db1)
            else None
        )
        ds = torch.empty((0,), device=gate_up.device, dtype=weights.dtype) if need_ds else None
        return dh, a_prime, db1, ds

    if triton is None or not gate_up.is_cuda:
        if interleaved:
            gate = gate_up[:, ::2].float()
            up = gate_up[:, 1::2].float()
            if has_bias and not preact_has_bias:
                b = gate_up_bias.index_select(0, sorted_expert_ids).float()
                gate = gate + b[:, ::2]
                up = up + b[:, 1::2]
                if cast_bf16:
                    gate = gate.bfloat16().float()
                    up = up.bfloat16().float()
        else:
            gate = gate_up[:, :width].float()
            up = gate_up[:, width:].float()
            if has_bias and not preact_has_bias:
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
                ds_f = ds_f + (ds_bias.sum(dim=0) if ds_bias.ndim == 2 else ds_bias)
            ds = ds_f.to(weights.dtype)
        da = da_tilde.float() * s.unsqueeze(-1)
        dglu = sig + gate_c * alpha * sig * (1.0 - sig)
        dgate = (da * (up_c + 1.0) * dglu * (gate <= limit).to(da.dtype)).to(gate_up.dtype)
        dup = (da * glu * ((up >= -limit) & (up <= limit)).to(da.dtype)).to(gate_up.dtype)
        dh = torch.stack((dgate, dup), dim=-1).flatten(-2, -1) if interleaved else torch.cat((dgate, dup), dim=-1)
        if dh_out is not None:
            dh_out.copy_(dh)
            dh = dh_out
        if a_prime_out is not None:
            a_prime_out.copy_(a_prime)
            a_prime = a_prime_out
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

    dh = dh_out if dh_out is not None else torch.empty((n_rows, two_m), device=gate_up.device, dtype=gate_up.dtype)
    a_prime = (
        a_prime_out
        if a_prime_out is not None
        else torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    )
    block_w = _SONIC_BLOCK_W_INTERLEAVED if interleaved else _SONIC_BLOCK_W
    n_col_tiles = triton.cdiv(width, block_w)
    num_splits = _sonic_roofline_splits(n_rows, num_experts)
    grid = (num_experts, n_col_tiles, num_splits)
    if need_ds:
        if shared_partial_ds is not None and shared_partial_ds.shape[0] - partial_ds_row_offset == n_col_tiles:
            partial_ds_write = shared_partial_ds[partial_ds_row_offset:]
        else:
            shared_partial_ds = None
            partial_ds_write = torch.empty((n_col_tiles, n_rows), device=gate_up.device, dtype=torch.float32)
    else:
        partial_ds_write = weights
    write_db1 = has_bias and need_db1
    if write_db1:
        if num_splits == 1:
            db1 = torch.empty((num_experts, two_m), device=gate_up.device, dtype=gate_up_bias.dtype)
            db1_out_2d = db1
        else:
            partial_db1 = torch.empty((num_splits, num_experts, two_m), device=gate_up.device, dtype=torch.float32)
            db1_out_2d = partial_db1.view(num_splits * num_experts, two_m)
    else:
        db1 = None
        db1_out_2d = dh

    if interleaved:
        use_pdl = triton_pdl_enabled(gate_up.device)
        _sonic_dglu_ds_aprime_db1_interleaved_kernel[grid](
            gate_up,
            gate_up_bias if has_bias else gate_up,
            offs_i32,
            da_tilde,
            weights,
            dh,
            a_prime,
            partial_ds_write,
            db1_out_2d,
            n_rows,
            num_experts,
            width,
            gate_up.stride(0),
            gate_up_bias.stride(0) if has_bias else 0,
            dh.stride(0),
            db1_out_2d.stride(0),
            alpha,
            limit,
            num_splits,
            HAS_BIAS=has_bias,
            WRITE_DB1=write_db1,
            WRITE_DS=need_ds,
            CAST_BF16=cast_bf16,
            PREACT_HAS_BIAS=preact_has_bias,
            BLOCK_W=block_w,
            num_warps=_SONIC_NUM_WARPS,
            USE_PDL=use_pdl,
            **pdl_launch_kwargs(use_pdl),
        )
    else:
        dgb_out, dub_out = db1_out_2d[:, :width], db1_out_2d[:, width:]
        out_stride = db1_out_2d.stride(0)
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
            partial_ds_write,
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
            BLOCK_W=block_w,
            PREACT_HAS_BIAS=preact_has_bias,
            num_warps=_SONIC_NUM_WARPS,
        )
    if write_db1 and num_splits > 1:
        db1 = partial_db1 if defer_split_reduce else _reduce_splits_to_dtype(partial_db1, gate_up_bias.dtype)
    ds = None
    if need_ds:
        if shared_partial_ds is not None:
            if defer_ds_reduce and shared_partial_ds.shape[0] > 1:
                return dh, a_prime, db1, shared_partial_ds
            ds_f = shared_partial_ds[0] if shared_partial_ds.shape[0] == 1 else shared_partial_ds.sum(dim=0)
        else:
            ds_f = partial_ds_write[0] if n_col_tiles == 1 else partial_ds_write.sum(dim=0)
            if ds_bias is not None:
                ds_f = ds_f + (ds_bias.sum(dim=0) if ds_bias.ndim == 2 else ds_bias)
        ds = ds_f if ds_f.dtype == weights.dtype else ds_f.to(weights.dtype)
    return dh, a_prime, db1, ds


def _record_partial_expert_norm_sq(
    owner,
    pairs: tuple[tuple[torch.Tensor, torch.Tensor | None], ...] | list[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    had_prior_grad: bool = False,
) -> None:
    """Accumulate L2-warm squared norms for a subset of ``owner``'s expert gradients into the shared zero-H2D device
    accumulator (supports both full-layer capture and split ``dW2/db`` + cross-layer deferred ``dW1`` capture)."""
    if owner is None:
        return
    token = getattr(owner, "_sonic_norm_step_token", None)
    if token is None:
        return
    acc = getattr(owner, "_sonic_norm_acc", None)
    if acc is None:
        return
    if getattr(owner, "_sonic_norm_failed", False):
        return
    if had_prior_grad:
        owner._sonic_norm_failed = True
        return
    seen_ids = getattr(owner, "_sonic_norm_seen_ids", None)
    if seen_ids is None:
        seen_ids = set()
        owner._sonic_norm_seen_ids = seen_ids
    shards: list[torch.Tensor] = []
    for param, grad in pairs:
        if grad is None:
            continue
        pid = id(param)
        if pid in seen_ids:
            owner._sonic_norm_failed = True
            return
        seen_ids.add(pid)
        shards.append(grad)
    if shards:
        accumulate_direct_grad_norm_sq(shards, acc)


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
    if owner is None:
        _flush_pending_dw1_norm()
        return
    token = getattr(owner, "_sonic_norm_step_token", None)
    if token is None:
        _flush_pending_dw1_norm()
        return
    pairs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w1, dw1), (w2, dw2)]
    if b1 is not None:
        pairs.append((b1, db1))
    if b2 is not None:
        pairs.append((b2, db2))
    # Only safe when no gradient was accumulated from an earlier microbatch on any of these parameters.
    has_prior = any(grad is not None and param.grad is not None for param, grad in pairs)
    if getattr(owner, "_sonic_norm_acc", None) is not None:
        pending_norm = _pop_pending_dw1_norm()
        extra_shards: list[torch.Tensor] = []
        if pending_norm is not None:
            prev_owner, prev_w1, prev_dw1 = pending_norm
            if (
                getattr(prev_owner, "_sonic_norm_acc", None) is owner._sonic_norm_acc
                and not getattr(prev_owner, "_sonic_norm_failed", False)
                and not getattr(owner, "_sonic_norm_failed", False)
                and not has_prior
            ):
                prev_seen = getattr(prev_owner, "_sonic_norm_seen_ids", None)
                if prev_seen is None:
                    prev_seen = set()
                    prev_owner._sonic_norm_seen_ids = prev_seen
                pid_prev = id(prev_w1)
                if pid_prev in prev_seen:
                    prev_owner._sonic_norm_failed = True
                else:
                    prev_seen.add(pid_prev)
                    extra_shards.append(prev_dw1)
            else:
                _record_partial_expert_norm_sq(prev_owner, ((prev_w1, prev_dw1),), had_prior_grad=False)
        if extra_shards:
            # Merge prev_dw1 with this layer's (dw2, db1, db2) into one 4-tensor direct-norm launch.
            acc = owner._sonic_norm_acc
            seen_ids = getattr(owner, "_sonic_norm_seen_ids", None)
            if seen_ids is None:
                seen_ids = set()
                owner._sonic_norm_seen_ids = seen_ids
            shards = list(extra_shards)
            for param, grad in pairs:
                if grad is None:
                    continue
                pid = id(param)
                if pid in seen_ids:
                    owner._sonic_norm_failed = True
                    accumulate_direct_grad_norm_sq(extra_shards, acc)
                    return
                seen_ids.add(pid)
                shards.append(grad)
            accumulate_direct_grad_norm_sq(shards, acc)
            return
        _record_partial_expert_norm_sq(owner, pairs, had_prior_grad=has_prior)
        return
    _flush_pending_dw1_norm()
    if has_prior:
        owner._sonic_norm_sq_record = None
        return
    shards = [grad for _, grad in pairs if grad is not None]
    param_ids = tuple(id(param) for param, grad in pairs if grad is not None)
    if not shards:
        owner._sonic_norm_sq_record = None
        return
    norm_sq = fused_grad_norm_sq(shards, device=shards[0].device)
    owner._sonic_norm_sq_record = (token, param_ids, norm_sq)


def _resolve_sonic_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    *,
    has_bias: bool,
    bias_dtype: torch.dtype | None,
    num_experts: int,
    hidden: int,
    intermediate: int,
    alpha: float,
    limit: float,
    interleaved: bool,
    quack_mode: str,
    plan: _QuackBackendPlan | None,
    n_sorted: int,
):
    """Resolve M-bucketed QuACK SM90 SwiGLU epilogues gated head-to-head against the real unfused baseline."""
    if not (quack_mode.startswith("quack") and device.type == "cuda" and interleaved):
        return None
    hit, cached_bundle = peek_cached_gptoss_quack_epilogue(
        device,
        dtype,
        has_bias=has_bias,
        bias_dtype=bias_dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        alpha=alpha,
        limit=limit,
        interleaved=interleaved,
        n_sorted=n_sorted,
    )
    if hit:
        return cached_bundle
    cast_bf16_b1 = dtype == torch.bfloat16 and (not has_bias or bias_dtype == torch.bfloat16)

    def _fc1_baseline(bx, bw1, bb1, boffs, bcu, bidx, beids):
        gu = sonic_varlen_m_gemm(bx, bw1, boffs, bcu, A_idx_i32=bidx, mode=quack_mode, plan=plan, op_kind="fc1")
        return _sonic_glu_bias_fwd(gu, bb1, beids, alpha, limit, cast_bf16_b1, interleaved=True)

    def _dx2_baseline(bg, bw2, bpre, bb1, bscore, boffs, bcu, bidx, beids):
        da = sonic_varlen_m_gemm(bg, bw2.mT, boffs, bcu, A_idx_i32=bidx, mode=quack_mode, plan=plan, op_kind="dx2")
        return _sonic_dglu_ds_aprime_db1(
            bpre,
            bb1,
            da,
            bscore,
            None,
            beids,
            boffs,
            alpha,
            limit,
            cast_bf16_b1,
            need_db1=has_bias,
            need_ds=True,
            interleaved=True,
            preact_has_bias=False,
        )

    return resolve_gptoss_quack_epilogue(
        device,
        dtype,
        has_bias=has_bias,
        bias_dtype=bias_dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        alpha=alpha,
        limit=limit,
        interleaved=interleaved,
        n_sorted=n_sorted,
        fc1_baseline_fn=_fc1_baseline,
        dx2_baseline_fn=_dx2_baseline,
    )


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
    *,
    cu_offs: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    interleaved: bool = False,
    remat_gate_up: bool = False,
    plan: _QuackBackendPlan | None = None,
    epi_bundle: Any = _UNSET,
    owner: Any = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    bool,
    tuple[int, ...] | None,
    bool,
]:
    """Run SonicMoE forward returning ``(out, gate_up_or_none, cu_offs, lpt_perm, a_idx_i32, has_empty,
    empty_experts, preact_has_bias)`` without retaining ``sorted_tokens``, ``gated``, or ``down_out``."""
    x_slice = recv_x[:, :hidden_dim]
    if x_slice.dtype is not output_dtype:
        x_slice = x_slice.to(output_dtype)
    w1_c = w1 if w1.dtype is output_dtype else w1.to(output_dtype)
    w2_c = w2 if w2.dtype is output_dtype else w2.to(output_dtype)
    offs_i32 = offs_i32 if offs_i32.dtype is torch.int32 else offs_i32.to(torch.int32)
    if cu_offs is None:
        cu_offs = F.pad(offs_i32, (1, 0))
        if cu_offs.dtype is not torch.int32:
            cu_offs = cu_offs.to(torch.int32)
    elif cu_offs.dtype is not torch.int32:
        cu_offs = cu_offs.to(torch.int32)
    empty_experts = _empty_expert_indices(counts)
    has_empty = (len(empty_experts) > 0) if empty_experts is not None else True
    if quack_mode.startswith("quack"):
        if lpt_perm is None:
            lpt_perm, _ = build_lpt_schedule(counts, offs_i32, recv_x.device, cu_offs=cu_offs)
    else:
        lpt_perm = None
    a_idx_i32 = sorted_token_idx if sorted_token_idx.dtype is torch.int32 else sorted_token_idx.to(torch.int32)

    arena = _get_scratch_arena(recv_x.device) if _scratch_arena_enabled() else None
    n_sorted = int(a_idx_i32.shape[0])
    width = w2_c.shape[1]
    num_experts = int(w1_c.shape[0])
    if plan is None and quack_mode.startswith("quack") and recv_x.is_cuda:
        plan = _lookup_quack_plan(
            recv_x.device,
            output_dtype,
            num_experts=num_experts,
            hidden=hidden_dim,
            intermediate=width,
        )
    if epi_bundle is _UNSET:
        epi_bundle = _resolve_sonic_quack_epilogue(
            recv_x.device,
            output_dtype,
            has_bias=b1 is not None,
            bias_dtype=b1.dtype if b1 is not None else None,
            num_experts=num_experts,
            hidden=hidden_dim,
            intermediate=width,
            alpha=alpha,
            limit=limit,
            interleaved=interleaved,
            quack_mode=quack_mode,
            plan=plan,
            n_sorted=n_sorted,
        )

    use_fp8_fc1, use_fp8_fc2 = resolve_sm90_fp8_moe_projections(
        owner, n_sorted, num_experts, hidden_dim, width, device=x_slice.device, dtype=output_dtype
    )
    gated_buf = (
        arena.get("gated_fwd", n_sorted, width, device=x_slice.device, dtype=output_dtype)
        if arena and not use_fp8_fc2
        else None
    )
    use_fused_fc1 = epi_bundle is not None and not use_fp8_fc1 and not use_fp8_fc2
    preact_has_bias = False
    gated = None
    if use_fp8_fc1:
        gate_up = sm90_fp8_grouped_mm_fc1(x_slice, w1_c, offs_i32, a_idx=a_idx_i32, out_dtype=output_dtype)
    elif use_fused_fc1 and remat_gate_up and epi_bundle.fwd_no_d is not None:
        gate_up, gated = run_gptoss_fc1_swiglu_epilogue(
            epi_bundle.fwd_no_d,
            x_slice,
            w1_c,
            b1,
            cu_offs,
            a_idx_i32,
            store_preact=False,
            postact_out=gated_buf,
        )
    elif use_fused_fc1 and epi_bundle.fwd_store_d is not None:
        gate_up, gated = run_gptoss_fc1_swiglu_epilogue(
            epi_bundle.fwd_store_d,
            x_slice,
            w1_c,
            b1,
            cu_offs,
            a_idx_i32,
            store_preact=True,
            postact_out=gated_buf,
        )
        preact_has_bias = not remat_gate_up and b1 is not None
    else:
        gate_up = sonic_varlen_m_gemm(
            x_slice,
            w1_c,
            offs_i32,
            cu_offs,
            A_idx_i32=a_idx_i32,
            lpt_perm=lpt_perm,
            mode=quack_mode,
            plan=plan,
            op_kind="fc1",
        )

    if use_fp8_fc2:
        act_fp8, act_scale = fused_gptoss_glu_bias_quantize_rowwise_fp8(
            gate_up, b1, sorted_expert_ids, alpha, limit, interleaved=interleaved
        )
        down_out = sm90_fp8_grouped_mm_prequant(
            act_fp8, act_scale, w2_c, offs_i32, out_dtype=output_dtype, use_fast_accum=sm90_fp8_moe_fc2_fast_accum()
        )
        del act_fp8, act_scale
    else:
        if gated is None:
            cast_bf16_b1 = gate_up.dtype == torch.bfloat16 and (b1 is None or b1.dtype == torch.bfloat16)
            gated = _sonic_glu_bias_fwd(
                gate_up,
                b1,
                sorted_expert_ids,
                alpha,
                limit,
                cast_bf16_b1,
                out=gated_buf,
                interleaved=interleaved,
            )

        down_buf = (
            arena.get("down_out_fwd", n_sorted, hidden_dim, device=gated.device, dtype=gated.dtype) if arena else None
        )
        down_out = sonic_varlen_m_gemm(
            gated,
            w2_c,
            offs_i32,
            cu_offs,
            A_idx_i32=None,
            lpt_perm=lpt_perm,
            mode=quack_mode,
            out=down_buf,
            plan=plan,
            op_kind="fc2",
        )
        del gated
    if remat_gate_up:
        gate_up = None
    cast_bf16_b2 = down_out.dtype == torch.bfloat16 and (b2 is None or b2.dtype == torch.bfloat16)
    out = _sonic_unpermute_fwd(down_out, b2, sorted_weights, sorted_expert_ids, inv_map, wire_hidden, cast_bf16_b2)
    del down_out
    return out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty, empty_experts, preact_has_bias


def _sonic_expert_backward_dx_and_db(
    grad_out: torch.Tensor,
    recv_x: torch.Tensor,
    gate_up: torch.Tensor | None,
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
    slot_suffix: str = "",
    defer_bias_reduce: bool = False,
    defer_ds_reduce: bool = False,
    interleaved: bool = False,
    preact_has_bias: bool = False,
    plan: _QuackBackendPlan | None = None,
    epi_bundle: Any = _UNSET,
    owner: Any = None,
) -> tuple[
    torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    """Compute ``(dx_recv, grad_sorted_weights, dh, a_prime, db1, db2)`` FIRST so ``dispatch_backward_async``
    can launch ahead of ``dW2`` and ``dW1``. Rematerializes ``gate_up`` (FC1 only, zero comm) when dropped in forward."""
    go_c = grad_out if grad_out.dtype is output_dtype else grad_out.to(output_dtype)
    w1_c = w1 if w1.dtype is output_dtype else w1.to(output_dtype)
    w2_c = w2 if w2.dtype is output_dtype else w2.to(output_dtype)
    n_sorted = int(a_idx_i32.shape[0])
    num_experts = int(w1_c.shape[0])
    two_m = int(w1_c.shape[-1])
    width = two_m // 2
    arena = _get_scratch_arena(go_c.device) if _scratch_arena_enabled() else None
    if plan is None and quack_mode.startswith("quack") and go_c.is_cuda:
        plan = _lookup_quack_plan(
            go_c.device,
            output_dtype,
            num_experts=num_experts,
            hidden=hidden_dim,
            intermediate=width,
        )
    if epi_bundle is _UNSET:
        epi_bundle = _resolve_sonic_quack_epilogue(
            go_c.device,
            output_dtype,
            has_bias=b1 is not None,
            bias_dtype=b1.dtype if b1 is not None else None,
            num_experts=num_experts,
            hidden=hidden_dim,
            intermediate=width,
            alpha=alpha,
            limit=limit,
            interleaved=interleaved,
            quack_mode=quack_mode,
            plan=plan,
            n_sorted=n_sorted,
        )

    use_fp8_fc1, use_fp8_fc2 = resolve_sm90_fp8_moe_projections(
        owner, n_sorted, num_experts, hidden_dim, width, device=go_c.device, dtype=output_dtype
    )
    use_fp8_dgrad = (use_fp8_fc1 or use_fp8_fc2) and sm90_fp8_moe_backward_mode() == "dgrad"
    use_fp8_dx2 = use_fp8_fc2 and use_fp8_dgrad

    # Selective FC1-only rematerialization (zero comm, zero attention recompute) when forward dropped gate_up.
    if gate_up is None:
        x_slice = recv_x[:, :hidden_dim]
        if x_slice.dtype != output_dtype:
            x_slice = x_slice.to(output_dtype)
        if use_fp8_fc1:
            gate_up = sm90_fp8_grouped_mm_fc1(x_slice, w1_c, offs_i32, a_idx=a_idx_i32, out_dtype=output_dtype)
            preact_has_bias = False
        elif (
            not use_fp8_fc2
            and epi_bundle is not None
            and epi_bundle.fwd_store_d is not None
            and epi_bundle.bwd_dx2 is not None
            and b1 is not None
        ):
            gate_up, _ = run_gptoss_fc1_swiglu_epilogue(
                epi_bundle.fwd_store_d,
                x_slice,
                w1_c,
                b1,
                cu_offs,
                a_idx_i32,
                store_preact=True,
            )
            preact_has_bias = True
        else:
            gate_up = sonic_varlen_m_gemm(
                x_slice,
                w1_c,
                offs_i32,
                cu_offs,
                A_idx_i32=a_idx_i32,
                lpt_perm=lpt_perm,
                mode=quack_mode,
                plan=plan,
                op_kind="fc1",
            )
            preact_has_bias = False

    dh_buf = (
        arena.get(f"dh{slot_suffix}", n_sorted, two_m, device=gate_up.device, dtype=gate_up.dtype) if arena else None
    )
    a_prime_buf = (
        arena.get(f"a_prime{slot_suffix}", n_sorted, width, device=gate_up.device, dtype=gate_up.dtype)
        if arena
        else None
    )

    use_fused_bwd_epi = (
        (not use_fp8_dx2)
        and epi_bundle is not None
        and epi_bundle.bwd_dx2 is not None
        and (b1 is None or preact_has_bias)
    )
    if use_fused_bwd_epi:
        # Fused SM90 WGMMA dX2 + clamped dSwiGLU + A' + dscore + db1 (eliminates da_tilde HBM trip + Triton dGLU).
        dh, a_prime, ds_act, db1_raw = run_gptoss_dx2_dswiglu_epilogue(
            epi_bundle.bwd_dx2,
            go_c[:, :hidden_dim],
            w2_c,
            gate_up,
            sorted_weights,
            cu_offs,
            a_idx_i32,
            b1_dtype=b1.dtype if b1 is not None else None,
            dh_out=dh_buf,
            a_prime_out=a_prime_buf,
        )
        db1 = db1_raw if need_db1 else None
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
            partial_ds_bias_out=None,
            defer_split_reduce=defer_bias_reduce,
        )
        grad_sorted_w = None
        if need_ds:
            ds_total = (ds_act + ds_bias) if ds_bias is not None else ds_act
            grad_sorted_w = ds_total if ds_total.dtype == sorted_weights.dtype else ds_total.to(sorted_weights.dtype)
    else:
        # B1: unscaled dA_tilde = dO[tok(i)] @ W2^T (zero grad_expert buffer).
        if use_fp8_dx2:
            da_tilde = sm90_fp8_grouped_mm_dx2(
                go_c[:, :hidden_dim],
                w2_c,
                offs_i32,
                a_idx=a_idx_i32,
                out_dtype=output_dtype,
                use_fast_accum=sm90_fp8_moe_fc2_fast_accum(),
            )
        else:
            da_buf = (
                arena.get(f"da_tilde{slot_suffix}", n_sorted, width, device=go_c.device, dtype=go_c.dtype)
                if arena
                else None
            )
            da_tilde = sonic_varlen_m_gemm(
                go_c[:, :hidden_dim],
                w2_c.transpose(-1, -2),
                offs_i32,
                cu_offs,
                A_idx_i32=a_idx_i32,
                lpt_perm=lpt_perm,
                mode=quack_mode,
                out=da_buf,
                plan=plan,
                op_kind="dx2",
            )

        shared_partial_ds: torch.Tensor | None = None
        partial_ds_bias_out: torch.Tensor | None = None
        partial_ds_offset = 0
        if triton is not None and go_c.is_cuda and need_ds and n_sorted > 0:
            n_h_tiles = triton.cdiv(hidden_dim, _SONIC_BLOCK_H) if b2 is not None else 0
            block_w = _SONIC_BLOCK_W_INTERLEAVED if interleaved else _SONIC_BLOCK_W
            n_col_tiles = triton.cdiv(width, block_w)
            shared_partial_ds = torch.empty(
                (n_h_tiles + n_col_tiles, n_sorted), device=go_c.device, dtype=torch.float32
            )
            if n_h_tiles > 0:
                partial_ds_bias_out = shared_partial_ds[:n_h_tiles]
                partial_ds_offset = n_h_tiles

        # B2: d_b2 + partial_ds_bias = <dO[tok(i)], b2[e]> (tiled BLOCK_H=1024, num_warps=4, 0 spills).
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
            partial_ds_bias_out=partial_ds_bias_out,
            defer_split_reduce=defer_bias_reduce,
        )
        # B3: fused recompute A + ds + A' = s*A + dH + d_b1 (LDG.128/STG.128).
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
            dh_out=dh_buf,
            a_prime_out=a_prime_buf,
            shared_partial_ds=shared_partial_ds,
            partial_ds_row_offset=partial_ds_offset,
            defer_split_reduce=defer_bias_reduce,
            defer_ds_reduce=defer_ds_reduce,
            interleaved=interleaved,
            preact_has_bias=preact_has_bias,
        )
        del da_tilde, ds_bias, shared_partial_ds

    # B4: dX_sorted = dH @ W1^T -> atomic-free gather_reduce(inv_map).
    dx_recv = None
    if need_dx:
        if use_fp8_fc1 and use_fp8_dgrad:
            dx_sorted = sm90_fp8_grouped_mm_dx1(dh, w1_c, offs_i32, out_dtype=dh.dtype)
        else:
            dx_sorted_buf = (
                arena.get(f"dx_sorted{slot_suffix}", n_sorted, hidden_dim, device=dh.device, dtype=dh.dtype)
                if arena
                else None
            )
            dx_sorted = sonic_varlen_m_gemm(
                dh,
                w1_c.transpose(-1, -2),
                offs_i32,
                cu_offs,
                A_idx_i32=None,
                lpt_perm=lpt_perm,
                mode=quack_mode,
                out=dx_sorted_buf,
                plan=plan,
                op_kind="dx1",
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
    empty_experts: tuple[int, ...] | None = None,
    lpt_perm: torch.Tensor | None = None,
    quack_mode: str,
    need_dw1: bool,
    need_dw2: bool,
    accum_dw1: torch.Tensor | None = None,
    accum_dw2: torch.Tensor | None = None,
    plan: _QuackBackendPlan | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Deferred weight gradients ``dW2 = (A')^T @ dO[tok]`` and ``dW1 = X[tok]^T @ dH``, designed to execute on
    the compute stream concurrently with async DeepEP ``dispatch_backward``."""
    if plan is None and quack_mode.startswith("quack") and recv_x.is_cuda:
        intermediate = int(dh.shape[1]) // 2
        plan = _lookup_quack_plan(
            recv_x.device,
            output_dtype,
            num_experts=int(offs_i32.shape[0]),
            hidden=hidden_dim,
            intermediate=intermediate,
        )
    dw2 = accum_dw2
    if need_dw2:
        go_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
        in_place_w2 = accum_dw2 if (accum_dw2 is not None and accum_dw2.dtype == output_dtype) else None
        dw2_part = sonic_varlen_k_gemm(
            go_c[:, :hidden_dim].T,
            a_prime,
            offs_i32,
            cu_offs,
            A_idx_i32=a_idx_i32,
            transpose_out=True,
            has_empty_expert=has_empty,
            empty_experts=empty_experts,
            lpt_perm=lpt_perm,
            mode=quack_mode,
            accum_into=in_place_w2,
            plan=plan,
            op_kind="dw2",
        )
        if in_place_w2 is not None:
            dw2 = dw2_part
        elif accum_dw2 is not None:
            accum_dw2.add_(dw2_part if dw2_part.dtype == w2_dtype else dw2_part.to(w2_dtype))
            dw2 = accum_dw2
        else:
            dw2 = dw2_part if dw2_part.dtype == w2_dtype else dw2_part.to(w2_dtype)
    dw1 = accum_dw1
    if need_dw1:
        x_c = recv_x[:, :hidden_dim]
        if x_c.dtype != output_dtype:
            x_c = x_c.to(output_dtype)
        in_place_w1 = accum_dw1 if (accum_dw1 is not None and accum_dw1.dtype == output_dtype) else None
        dw1_part = sonic_varlen_k_gemm(
            x_c.T,
            dh,
            offs_i32,
            cu_offs,
            A_idx_i32=a_idx_i32,
            transpose_out=False,
            has_empty_expert=has_empty,
            empty_experts=empty_experts,
            lpt_perm=lpt_perm,
            mode=quack_mode,
            accum_into=in_place_w1,
            plan=plan,
            op_kind="dw1",
        )
        if in_place_w1 is not None:
            dw1 = dw1_part
        elif accum_dw1 is not None:
            accum_dw1.add_(dw1_part if dw1_part.dtype == w1_dtype else dw1_part.to(w1_dtype))
            dw1 = accum_dw1
        else:
            dw1 = dw1_part if dw1_part.dtype == w1_dtype else dw1_part.to(w1_dtype)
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
        interleaved: bool = False,
    ) -> torch.Tensor:
        if owner is not None:
            wait_for_pipelined_layer(owner)
        wire_hidden = recv_x.shape[-1]
        n_sorted = int(sorted_token_idx.shape[0])
        num_experts = int(w1.shape[0])
        width = int(w2.shape[1])
        remat = _should_remat_gate_up(n_sorted, int(w1.shape[-1]), output_dtype.itemsize, recv_x.device)
        plan = (
            _lookup_quack_plan(
                recv_x.device,
                output_dtype,
                num_experts=num_experts,
                hidden=hidden_dim,
                intermediate=width,
            )
            if (quack_mode.startswith("quack") and recv_x.is_cuda)
            else None
        )
        epi_bundle = _resolve_sonic_quack_epilogue(
            recv_x.device,
            output_dtype,
            has_bias=b1 is not None,
            bias_dtype=b1.dtype if b1 is not None else None,
            num_experts=num_experts,
            hidden=hidden_dim,
            intermediate=width,
            alpha=alpha,
            limit=limit,
            interleaved=interleaved,
            quack_mode=quack_mode,
            plan=plan,
            n_sorted=n_sorted,
        )
        out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty, empty_experts, preact_has_bias = (
            _sonic_expert_forward_body(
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
                interleaved=interleaved,
                remat_gate_up=remat,
                plan=plan,
                epi_bundle=epi_bundle,
                owner=owner,
            )
        )
        ctx.hidden_dim = hidden_dim
        ctx.wire_hidden = wire_hidden
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.output_dtype = output_dtype
        ctx.quack_mode = quack_mode
        ctx.has_empty = has_empty
        ctx.empty_experts = empty_experts
        ctx.owner = owner
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.interleaved = interleaved
        ctx.preact_has_bias = preact_has_bias
        ctx.plan = plan
        ctx.epi_bundle = epi_bundle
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
            interleaved=ctx.interleaved,
            preact_has_bias=ctx.preact_has_bias,
            plan=ctx.plan,
            epi_bundle=ctx.epi_bundle,
            owner=ctx.owner,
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
            empty_experts=ctx.empty_experts,
            lpt_perm=lpt_perm,
            quack_mode=ctx.quack_mode,
            need_dw1=need[2],
            need_dw2=need[3],
            plan=ctx.plan,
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
            None,
        )


def _record_comm_outputs(*tensors: torch.Tensor | None) -> None:
    """Record the compute stream on tensors allocated on DeepEP's communication stream so PyTorch's caching
    allocator can reclaim them cleanly without cross-stream hazard or segment stalls."""
    stream = None
    for t in tensors:
        if t is not None and t.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream(t.device)
            t.record_stream(stream)


def _resolve_two_wave_backward(
    dispatcher,
    num_tokens: int,
    top_k: int,
    experts_per_rank: int,
    ep_size: int,
    device: torch.device,
) -> bool:
    """Rank-uniform gating for 4/4 Dual-Chunk (Split-Sandwich) DeepEP <-> SonicMoE overlap strictly on 2 streams
    (``default_stream`` + DeepEP ``comm_stream``).

    On small EP groups (e.g. EP2 with ``E_local=16`` and 796 MB/layer weights), splitting into 2 waves doubles
    expert weight HBM reads while halving per-wave rows/expert into the weight-BW-bound regime under skew.
    Automatic 2-wave therefore activates only when ``ep_size >= 8`` (4x smaller per-rank weights and larger
    8-GPU all-to-all latency) AND ``(T * top_k) // E_local >= 2048`` (``>= 1024`` mean rows/expert per half-wave,
    i.e. ``T >= 2048`` on EP8). Caches a single MIN consensus per ``(dispatch_group, forward_generation)``."""
    mode = _two_wave_bwd_mode()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode != "force" and ep_size < 8:
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    if not hasattr(dispatcher.backend, "combine_backward_async"):
        return False
    if mode == "force":
        return num_tokens >= 2
    threshold_tokens = max(2048, (2048 * max(experts_per_rank, 1) + max(top_k, 1) - 1) // max(top_k, 1))
    group = getattr(dispatcher, "dispatch_group", None)
    if group is None or not dist.is_available() or not dist.is_initialized():
        return num_tokens >= threshold_tokens
    gid = id(group)
    cached_cap = capacity_scope.lookup(gid, top_k)
    if cached_cap is not None and cached_cap < threshold_tokens:
        return False
    gen = capacity_scope.generation
    cache_key = (gid, gen)
    cached_decision = _two_wave_gen_cache.get(cache_key)
    if cached_decision is not None:
        return cached_decision
    if len(_two_wave_gen_cache) > 64:
        _two_wave_gen_cache.clear()
    min_tok = torch.tensor([num_tokens], device=device, dtype=torch.int64)
    dist.all_reduce(min_tok, op=dist.ReduceOp.MIN, group=group)
    decision = int(min_tok.item()) >= threshold_tokens
    _two_wave_gen_cache[cache_key] = decision
    return decision


def _pack_grad_recv_weights(
    grad_sw: torch.Tensor | None, dest: torch.Tensor, recv_weights_shape: tuple[int, ...]
) -> torch.Tensor | None:
    """Gather ``grad_sw`` (1D ``[N_sorted]`` or deferred 2D ``[n_tiles, N_sorted]`` partial slab) back into
    ``[N_recv, top_k]`` fp32 without ``F.pad`` allocation/copy."""
    if grad_sw is None:
        return None
    n_slots = int(dest.numel())
    if n_slots == 0:
        return torch.empty(recv_weights_shape, device=grad_sw.device, dtype=torch.float32)
    if triton is not None and grad_sw.is_cuda:
        grad_sw_c = grad_sw if grad_sw.is_contiguous() else grad_sw.contiguous()
        dest_c = dest if dest.is_contiguous() else dest.contiguous()
        out = torch.empty(recv_weights_shape, device=grad_sw_c.device, dtype=torch.float32)
        if grad_sw_c.ndim == 2:
            _gather_reduce_grad_weights_kernel[(triton.cdiv(n_slots, 1024),)](
                grad_sw_c,
                dest_c,
                out,
                n_slots,
                int(grad_sw_c.shape[1]),
                int(grad_sw_c.shape[0]),
                BLOCK=1024,
                num_warps=4,
            )
            return out
        _gather_grad_weights_kernel[(triton.cdiv(n_slots, 1024),)](
            grad_sw_c,
            dest_c,
            out,
            n_slots,
            int(grad_sw_c.shape[0]),
            BLOCK=1024,
            num_warps=4,
        )
        return out
    grad_sw_1d = grad_sw.sum(dim=0) if grad_sw.ndim == 2 else grad_sw
    grad_sw_f32 = grad_sw_1d if grad_sw_1d.dtype is torch.float32 else grad_sw_1d.to(torch.float32)
    dest_idx = dest if dest.dtype is torch.long else dest.long()
    out = F.pad(grad_sw_f32, (0, 1)).gather(0, dest_idx).view(recv_weights_shape)
    return out if out.is_contiguous() else out.contiguous()


def _run_sonic_wave_compute(
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    handle,
    counts: tuple[int, ...],
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    owner,
    output_dtype: torch.dtype,
    quack_mode: str,
    *,
    interleaved: bool = False,
):
    """Run route-sort + SonicMoE forward body on one dispatched wave, returning ``(expert_out, meta, saved)``.
    Synchronizes any step-boundary pipelined expert AdamW update for ``owner`` right after dispatch and before
    reading expert weights."""
    wait_for_pipelined_layer(owner)
    sorted_token_idx, sorted_weights, sorted_expert_ids, offs_i32, cu_offs_s, lpt_s, inv_map, dest = (
        sort_routing_by_expert_sonic(recv_topk_idx, recv_topk_weights, owner.experts_per_rank, counts)
    )
    wire_hidden = recv_x.shape[-1]
    n_sorted = int(sorted_token_idx.shape[0])
    num_experts = int(w1.shape[0])
    width = int(w2.shape[1])
    remat = _should_remat_gate_up(n_sorted, int(w1.shape[-1]), output_dtype.itemsize, recv_x.device)
    plan = (
        _lookup_quack_plan(
            recv_x.device,
            output_dtype,
            num_experts=num_experts,
            hidden=owner.hidden_dim,
            intermediate=width,
        )
        if (quack_mode.startswith("quack") and recv_x.is_cuda)
        else None
    )
    epi_bundle = _resolve_sonic_quack_epilogue(
        recv_x.device,
        output_dtype,
        has_bias=b1 is not None,
        bias_dtype=b1.dtype if b1 is not None else None,
        num_experts=num_experts,
        hidden=owner.hidden_dim,
        intermediate=width,
        alpha=owner._gptoss_alpha,
        limit=owner._gptoss_limit,
        interleaved=interleaved,
        quack_mode=quack_mode,
        plan=plan,
        n_sorted=n_sorted,
    )
    expert_out, gate_up, cu_offs, lpt_perm, a_idx_i32, has_empty, empty_experts, preact_has_bias = (
        _sonic_expert_forward_body(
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
            cu_offs=cu_offs_s,
            lpt_perm=lpt_s if quack_mode.startswith("quack") else None,
            interleaved=interleaved,
            remat_gate_up=remat,
            plan=plan,
            epi_bundle=epi_bundle,
            owner=owner,
        )
    )
    meta = (
        handle,
        recv_topk_weights.shape,
        wire_hidden,
        has_empty,
        empty_experts,
        preact_has_bias,
        plan,
        epi_bundle,
    )
    tensors = (
        recv_x,
        gate_up,
        sorted_weights,
        sorted_token_idx,
        sorted_expert_ids,
        offs_i32,
        cu_offs,
        lpt_perm,
        a_idx_i32,
        inv_map,
        dest,
    )
    return expert_out, meta, tensors


def _run_sonic_dispatch_compute_combine_wave(
    x_wave: torch.Tensor,
    topk_idx_wave: torch.Tensor,
    topk_w_wave: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    owner,
    output_dtype: torch.dtype,
    quack_mode: str,
    keep_wire: bool,
    *,
    interleaved: bool = False,
):
    dispatcher = owner.dispatcher
    with owner._perf("ep.dispatch"):
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
            x_wave, topk_idx_wave, topk_w_wave, keep_wire_width=keep_wire
        )
    counts = owner._require_recv_counts(recv_counts)
    with owner._perf("ep.expert_compute"):
        expert_out, meta, tensors = _run_sonic_wave_compute(
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            handle,
            counts,
            w1,
            w2,
            b1,
            b2,
            owner,
            output_dtype,
            quack_mode,
            interleaved=interleaved,
        )
    with owner._perf("ep.combine"):
        combine_w = (
            recv_topk_weights
            if (recv_topk_weights.dtype is torch.float32 and recv_topk_weights.is_contiguous())
            else recv_topk_weights.to(dtype=torch.float32).contiguous()
        )
        out_c = expert_out if expert_out.is_contiguous() else expert_out.contiguous()
        combined = dispatcher.backend.combine_forward(out_c, combine_w, handle)
    del expert_out, out_c
    return combined, meta, tensors


class EPGptOssSonicDispatchComputeCombine(torch.autograd.Function):
    """Single-node ``DeepEP dispatch -> SonicMoE exact-adjoint experts -> DeepEP combine`` autograd function.

    - **1-wave mode** (EP2 all sequence lengths, EP8 short sequences): overlaps Layer ``L``'s async DeepEP
      ``combine_backward`` with Layer ``L+1``'s deferred ``dW1`` GEMM, and overlaps Layer ``L``'s async DeepEP
      ``dispatch_backward`` with Layer ``L``'s ``dW2`` + bias reductions + L2-warm norm strictly on 2 streams.
    - **2-wave Dual-Chunk (4/4 Split-Sandwich) mode** (EP8 ``T >= 2048``): strictly on ``default_stream`` + DeepEP
      ``comm_stream``, overlapping forward/backward waves with in-place ``dW`` accumulation.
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
        interleaved: bool = False,
    ) -> torch.Tensor:
        dispatcher = owner.dispatcher
        x_contig = flat_x if flat_x.is_contiguous() else flat_x.contiguous()
        topk_idx = experts if experts.is_contiguous() else experts.contiguous()
        if topk_idx.is_cuda:
            idx_t = _get_deepep_topk_idx_t()
            if topk_idx.dtype is not idx_t:
                topk_idx = topk_idx.to(idx_t)
        if weights.dtype is not torch.float32:
            topk_w = weights.to(dtype=torch.float32)
            if not topk_w.is_contiguous():
                topk_w = topk_w.contiguous()
        else:
            topk_w = weights if weights.is_contiguous() else weights.contiguous()

        dispatcher._ensure_buffer(x_contig.shape[0], topk_idx.shape[1])
        keep_wire = dispatcher.needs_wire_pad
        if owner.ep_size < 8 and _two_wave_bwd_mode() != "force":
            two_wave = False
        else:
            is_comm_timer = getattr(owner._perf, "__name__", "") == "time_phase" or (
                getattr(getattr(owner._perf, "__self__", None), "__class__", None).__name__ == "EPSpanTimer"
            )
            two_wave = (not is_comm_timer) and _resolve_two_wave_backward(
                dispatcher,
                x_contig.shape[0],
                topk_idx.shape[1],
                owner.experts_per_rank,
                owner.ep_size,
                x_contig.device,
            )

        ctx.owner = owner
        ctx.input_dtype = flat_x.dtype
        ctx.weights_dtype = weights.dtype
        ctx.output_dtype = output_dtype
        ctx.quack_mode = quack_mode
        ctx.keep_wire = keep_wire
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.two_wave = two_wave
        ctx.interleaved = interleaved

        if not two_wave:
            combined, meta, wave_tensors = _run_sonic_dispatch_compute_combine_wave(
                x_contig,
                topk_idx,
                topk_w,
                w1,
                w2,
                b1,
                b2,
                owner,
                output_dtype,
                quack_mode,
                keep_wire,
                interleaved=interleaved,
            )
            handle, recv_w_shape, wire_hidden, has_empty, empty_experts, preact_has_bias, plan, epi_bundle = meta
            ctx.handle = handle
            ctx.recv_weights_shape = recv_w_shape
            ctx.wire_hidden = wire_hidden
            ctx.has_empty = has_empty
            ctx.empty_experts = empty_experts
            ctx.preact_has_bias = preact_has_bias
            ctx.plan = plan
            ctx.epi_bundle = epi_bundle
            ctx.save_for_backward(w1, w2, b1, b2, *wave_tensors)
            return combined

        # 2-Wave Dual-Chunk Forward Pipeline (strictly default_stream + DeepEP comm_stream, 0 extra streams).
        mid = x_contig.shape[0] // 2
        ctx.split_mid = mid
        x0, x1 = x_contig[:mid], x_contig[mid:]
        idx0, idx1 = topk_idx[:mid], topk_idx[mid:]
        w0, w1_t = topk_w[:mid], topk_w[mid:]
        backend = dispatcher.backend
        use_async_fwd = hasattr(backend, "dispatch_forward_async") and hasattr(backend, "combine_forward_async")

        # Stage F1: sync dispatch_forward(0) on half tokens [0:mid].
        with owner._perf("ep.dispatch"):
            recv_x0, ridx0, rw0, handle0, rcounts0 = backend.dispatch_forward(x0, idx0, w0, keep_wire_width=keep_wire)
        counts0 = owner._require_recv_counts(rcounts0)

        wave0 = None

        def enqueue_wave0() -> None:
            nonlocal wave0
            with owner._perf("ep.expert_compute"):
                wave0 = _run_sonic_wave_compute(
                    recv_x0,
                    ridx0,
                    rw0,
                    handle0,
                    counts0,
                    w1,
                    w2,
                    b1,
                    b2,
                    owner,
                    output_dtype,
                    quack_mode,
                    interleaved=interleaved,
                )

        if use_async_fwd:
            enqueue_first = (
                owner.ep_size == 8
                and getattr(dispatcher, "spans_domains", None) is False
                and output_dtype is torch.bfloat16
                and env_flag("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS", False)
            )
            recv_x1, ridx1, rw1, handle1, rcounts1, d1_evt, d1_keep = backend.dispatch_forward_async(
                x1,
                idx1,
                w1_t,
                keep_wire_width=keep_wire,
                **({"enqueue_before_wait": enqueue_wave0} if enqueue_first else {}),
            )
        else:
            d1_evt, d1_keep = None, ()
        try:
            if wave0 is None:
                enqueue_wave0()
        finally:
            if d1_evt is not None:
                d1_evt.current_stream_wait(release_handle=True)
                _record_comm_outputs(recv_x1, ridx1, rw1)
            del d1_keep
        out0, meta0, t0 = wave0
        del wave0

        if not use_async_fwd:
            with owner._perf("ep.dispatch"):
                recv_x1, ridx1, rw1, handle1, rcounts1 = backend.dispatch_forward(
                    x1, idx1, w1_t, keep_wire_width=keep_wire
                )
        counts1 = owner._require_recv_counts(rcounts1)

        # Stage F3: launch combine_forward_async(0) FIRST on comm_stream, then run Wave 1 compute on default_stream.
        cw0 = rw0 if (rw0.dtype is torch.float32 and rw0.is_contiguous()) else rw0.to(dtype=torch.float32).contiguous()
        out0_c = out0 if out0.is_contiguous() else out0.contiguous()
        if use_async_fwd:
            comb0, c0_evt, c0_keep = backend.combine_forward_async(out0_c, cw0, handle0)
        else:
            with owner._perf("ep.combine"):
                comb0 = backend.combine_forward(out0_c, cw0, handle0)
            c0_evt, c0_keep = None, ()
        try:
            with owner._perf("ep.expert_compute"):
                out1, meta1, t1 = _run_sonic_wave_compute(
                    recv_x1,
                    ridx1,
                    rw1,
                    handle1,
                    counts1,
                    w1,
                    w2,
                    b1,
                    b2,
                    owner,
                    output_dtype,
                    quack_mode,
                    interleaved=interleaved,
                )
        finally:
            if c0_evt is not None:
                c0_evt.current_stream_wait(release_handle=True)
                _record_comm_outputs(comb0)
            del c0_keep, out0, out0_c

        # Stage F4: sync combine_forward(1) tail on half tokens [mid:T].
        cw1 = rw1 if (rw1.dtype is torch.float32 and rw1.is_contiguous()) else rw1.to(dtype=torch.float32).contiguous()
        out1_c = out1 if out1.is_contiguous() else out1.contiguous()
        with owner._perf("ep.combine"):
            comb1 = backend.combine_forward(out1_c, cw1, handle1)
        del out1, out1_c

        ctx.wave_metas = (meta0, meta1)
        ctx.save_for_backward(w1, w2, b1, b2, *t0, *t1)
        combined = torch.cat((comb0, comb1), dim=0)
        del comb0, comb1
        return combined

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor):
        owner = ctx.owner
        backend = owner.dispatcher.backend
        need = ctx.needs_input_grad
        need_dx = need[0]
        need_ds = need[2]
        need_dw1 = need[3]
        need_dw2 = need[4]
        need_db1 = ctx.has_b1 and need[5]
        need_db2 = ctx.has_b2 and need[6]

        if not ctx.two_wave:
            (
                w1,
                w2,
                b1,
                b2,
                recv_x,
                gate_up,
                sorted_weights,
                sorted_token_idx,
                sorted_expert_ids,
                offs_i32,
                cu_offs,
                lpt_perm,
                a_idx_i32,
                inv_map,
                dest,
            ) = ctx.saved_tensors

            gc_contig = grad_combined if grad_combined.is_contiguous() else grad_combined.contiguous()
            pending_dw1 = _pop_deferred_dw1()
            if pending_dw1 is not None and hasattr(backend, "combine_backward_async"):
                # Overlap Layer L's async DeepEP combine_backward on comm_stream with Layer L+1's deferred dW1 GEMM
                # on default_stream (zero extra CUDA stream; hides combine_bwd + FSDP2 ReduceScatter).
                gc_pad = backend._pad(gc_contig) if hasattr(backend, "_pad") else gc_contig
                grad_out, cb_evt = backend.combine_backward_async(gc_pad, ctx.handle, keep_wire_width=ctx.keep_wire)
                try:
                    _execute_deferred_dw1(pending_dw1)
                finally:
                    if cb_evt is not None:
                        cb_evt.current_stream_wait(release_handle=True)
                        _record_comm_outputs(grad_out)
                    del gc_pad
            else:
                if pending_dw1 is not None:
                    _execute_deferred_dw1(pending_dw1)
                grad_out = backend.combine_backward(gc_contig, ctx.handle, keep_wire_width=ctx.keep_wire)
            if grad_out.dtype != ctx.output_dtype:
                grad_out = grad_out.to(ctx.output_dtype)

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
                need_db1=need_db1,
                need_db2=need_db2,
                defer_bias_reduce=True,
                defer_ds_reduce=True,
                interleaved=ctx.interleaved,
                preact_has_bias=ctx.preact_has_bias,
                plan=ctx.plan,
                epi_bundle=ctx.epi_bundle,
                owner=owner,
            )

            grad_recv_w = _pack_grad_recv_weights(grad_sw, dest, ctx.recv_weights_shape) if need_ds else None
            del grad_sw

            defer_dw1 = need_dw1 and _can_defer_dw1(
                w1,
                int(a_idx_i32.shape[0]),
                int(w1.shape[-1]),
                ctx.output_dtype.itemsize,
                owner,
                remat_active=gate_up is None,
            )

            # Launch async DeepEP dispatch_backward FIRST, then run dW2 (+ dW1 if not deferred) + bias reduces +
            # L2-warm norm on compute stream. When defer_dw1 is active, dW2 hides dispatch_backward(L) and dW1(L)
            # is deferred one layer to hide combine_backward(L-1) (final Layer 0 flushed via autograd queue_callback).
            dx_contig = dx_recv if dx_recv.is_contiguous() else dx_recv.contiguous()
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
                    empty_experts=ctx.empty_experts,
                    lpt_perm=lpt_perm,
                    quack_mode=ctx.quack_mode,
                    need_dw1=need_dw1 and not defer_dw1,
                    need_dw2=need_dw2,
                    plan=ctx.plan,
                )
                del a_prime, grad_out
                db1 = _finalize_deferred_bias(db1, b1.dtype if b1 is not None else None)
                db2 = _finalize_deferred_bias(db2, b2.dtype if b2 is not None else None)
                if defer_dw1:
                    _record_layer_expert_norm_sq(owner, w1, w2, b1, b2, None, dw2, db1, db2)
                    _enqueue_deferred_dw1(
                        _DeferredDW1Task(
                            w1=w1,
                            owner=owner,
                            recv_x=recv_x,
                            dh=dh,
                            offs_i32=offs_i32,
                            cu_offs=cu_offs,
                            a_idx_i32=a_idx_i32,
                            hidden_dim=owner.hidden_dim,
                            output_dtype=ctx.output_dtype,
                            has_empty=ctx.has_empty,
                            empty_experts=ctx.empty_experts,
                            lpt_perm=lpt_perm,
                            quack_mode=ctx.quack_mode,
                            plan=ctx.plan,
                        )
                    )
                else:
                    del dh
                    _record_layer_expert_norm_sq(owner, w1, w2, b1, b2, dw1, dw2, db1, db2)
            finally:
                if overlap_evt is not None:
                    overlap_evt.current_stream_wait(release_handle=True)
                    _record_comm_outputs(grad_x, grad_w)
                del dx_recv, dx_contig, grad_recv_w

            if grad_x.dtype != ctx.input_dtype:
                grad_x = grad_x.to(ctx.input_dtype)
            if grad_w is not None and grad_w.dtype != ctx.weights_dtype:
                grad_w = grad_w.to(ctx.weights_dtype)

            return (
                grad_x if need_dx else None,
                None,
                grad_w if need_ds else None,
                None if defer_dw1 else dw1,
                dw2,
                db1,
                db2,
                None,
                None,
                None,
                None,
            )

        # Drain any pending deferred dW1 before entering the 2-wave backward pipeline.
        pending_dw1 = _pop_deferred_dw1()
        if pending_dw1 is not None:
            _execute_deferred_dw1(pending_dw1)

        # 2-Wave Dual-Chunk Backward Pipeline: hides combine_bwd(1) behind dX(0), dispatch_bwd(0) behind
        # dX(1) + dW(0), and dispatch_bwd(1) behind dW(1) with in-place dW accumulation (0 extra dW memory)
        # and explicit input keepalive across every async DeepEP collective.
        saved = ctx.saved_tensors
        w1, w2, b1, b2 = saved[:4]
        (
            recv_x0,
            gate_up0,
            sw0,
            tok_idx0,
            eids0,
            offs0,
            cu_offs0,
            lpt0,
            a_idx0,
            inv_map0,
            dest0,
        ) = saved[4:15]
        (
            recv_x1,
            gate_up1,
            sw1,
            tok_idx1,
            eids1,
            offs1,
            cu_offs1,
            lpt1,
            a_idx1,
            inv_map1,
            dest1,
        ) = saved[15:26]
        (
            (handle0, rw_shape0, wh0, has_empty0, empty0, pre_bias0, plan0, epi0),
            (handle1, rw_shape1, wh1, has_empty1, empty1, pre_bias1, plan1, epi1),
        ) = ctx.wave_metas
        mid = ctx.split_mid
        gc_contig = grad_combined if grad_combined.is_contiguous() else grad_combined.contiguous()
        g0, g1 = gc_contig[:mid], gc_contig[mid:]

        # Stage B1: sync combine_backward(0).
        grad_out0 = backend.combine_backward(g0, handle0, keep_wire_width=ctx.keep_wire)
        if grad_out0.dtype != ctx.output_dtype:
            grad_out0 = grad_out0.to(ctx.output_dtype)

        # Stage B2: pre-pad g1 so padded tensor stays alive through cb1_evt wait, launch combine_backward_async(1)
        # FIRST on comm_stream, then run Wave 0 dX/db on default_stream.
        g1_pad = backend._pad(g1) if hasattr(backend, "_pad") else g1
        grad_out1, cb1_evt = backend.combine_backward_async(g1_pad, handle1, keep_wire_width=ctx.keep_wire)
        try:
            dx0, grad_sw0, dh0, a_prime0, db1_0, db2_0 = _sonic_expert_backward_dx_and_db(
                grad_out0,
                recv_x0,
                gate_up0,
                sw0,
                w1,
                w2,
                b1,
                b2,
                tok_idx0,
                eids0,
                offs0,
                cu_offs0,
                lpt0,
                a_idx0,
                inv_map0,
                hidden_dim=owner.hidden_dim,
                wire_hidden=wh0,
                alpha=owner._gptoss_alpha,
                limit=owner._gptoss_limit,
                output_dtype=ctx.output_dtype,
                quack_mode=ctx.quack_mode,
                need_dx=True,
                need_ds=need_ds,
                need_db1=need_db1,
                need_db2=need_db2,
                slot_suffix="_0",
                defer_ds_reduce=True,
                interleaved=ctx.interleaved,
                preact_has_bias=pre_bias0,
                plan=plan0,
                epi_bundle=epi0,
                owner=owner,
            )
            grad_rw0 = _pack_grad_recv_weights(grad_sw0, dest0, rw_shape0) if need_ds else None
            del grad_sw0
            dx0_contig = dx0 if dx0.is_contiguous() else dx0.contiguous()
        finally:
            if cb1_evt is not None:
                cb1_evt.current_stream_wait(release_handle=True)
                _record_comm_outputs(grad_out1)
            del g0, g1, g1_pad
        if grad_out1.dtype != ctx.output_dtype:
            grad_out1 = grad_out1.to(ctx.output_dtype)

        # Stage B3: launch dispatch_backward_async(0) FIRST on comm_stream, run Wave 1 dX/db + Wave 0 dW on compute.
        grad_x0, grad_w0, db0_evt = backend.dispatch_backward_async(dx0_contig, grad_rw0, handle0)
        try:
            dx1, grad_sw1, dh1, a_prime1, db1_1, db2_1 = _sonic_expert_backward_dx_and_db(
                grad_out1,
                recv_x1,
                gate_up1,
                sw1,
                w1,
                w2,
                b1,
                b2,
                tok_idx1,
                eids1,
                offs1,
                cu_offs1,
                lpt1,
                a_idx1,
                inv_map1,
                hidden_dim=owner.hidden_dim,
                wire_hidden=wh1,
                alpha=owner._gptoss_alpha,
                limit=owner._gptoss_limit,
                output_dtype=ctx.output_dtype,
                quack_mode=ctx.quack_mode,
                need_dx=True,
                need_ds=need_ds,
                need_db1=need_db1,
                need_db2=need_db2,
                slot_suffix="_1",
                defer_ds_reduce=True,
                interleaved=ctx.interleaved,
                preact_has_bias=pre_bias1,
                plan=plan1,
                epi_bundle=epi1,
                owner=owner,
            )
            grad_rw1 = _pack_grad_recv_weights(grad_sw1, dest1, rw_shape1) if need_ds else None
            del grad_sw1
            dx1_contig = dx1 if dx1.is_contiguous() else dx1.contiguous()
            dw1, dw2 = _sonic_expert_backward_dw(
                grad_out0,
                recv_x0,
                dh0,
                a_prime0,
                offs0,
                cu_offs0,
                a_idx0,
                hidden_dim=owner.hidden_dim,
                output_dtype=ctx.output_dtype,
                w1_dtype=w1.dtype,
                w2_dtype=w2.dtype,
                has_empty=has_empty0,
                empty_experts=empty0,
                lpt_perm=lpt0,
                quack_mode=ctx.quack_mode,
                need_dw1=need_dw1,
                need_dw2=need_dw2,
                plan=plan0,
            )
            del grad_out0, dh0, a_prime0
        finally:
            if db0_evt is not None:
                db0_evt.current_stream_wait(release_handle=True)
                _record_comm_outputs(grad_x0, grad_w0)
            del dx0, dx0_contig, grad_rw0

        # Stage B4: launch dispatch_backward_async(1) FIRST on comm_stream, accumulate Wave 1 dW in-place into dw1/dw2.
        grad_x1, grad_w1, db1_evt = backend.dispatch_backward_async(dx1_contig, grad_rw1, handle1)
        try:
            dw1, dw2 = _sonic_expert_backward_dw(
                grad_out1,
                recv_x1,
                dh1,
                a_prime1,
                offs1,
                cu_offs1,
                a_idx1,
                hidden_dim=owner.hidden_dim,
                output_dtype=ctx.output_dtype,
                w1_dtype=w1.dtype,
                w2_dtype=w2.dtype,
                has_empty=has_empty1,
                empty_experts=empty1,
                lpt_perm=lpt1,
                quack_mode=ctx.quack_mode,
                need_dw1=need_dw1,
                need_dw2=need_dw2,
                accum_dw1=dw1,
                accum_dw2=dw2,
                plan=plan1,
            )
            del grad_out1, dh1, a_prime1
            db1 = (db1_0 + db1_1) if (db1_0 is not None and db1_1 is not None) else (db1_0 or db1_1)
            db2 = (db2_0 + db2_1) if (db2_0 is not None and db2_1 is not None) else (db2_0 or db2_1)
            _record_layer_expert_norm_sq(owner, w1, w2, b1, b2, dw1, dw2, db1, db2)
        finally:
            if db1_evt is not None:
                db1_evt.current_stream_wait(release_handle=True)
                _record_comm_outputs(grad_x1, grad_w1)
            del dx1, dx1_contig, grad_rw1

        grad_x = torch.cat((grad_x0, grad_x1), dim=0)
        del grad_x0, grad_x1
        if grad_x.dtype != ctx.input_dtype:
            grad_x = grad_x.to(ctx.input_dtype)
        grad_w = None
        if need_ds and grad_w0 is not None and grad_w1 is not None:
            grad_w = torch.cat((grad_w0, grad_w1), dim=0)
            del grad_w0, grad_w1
            if grad_w.dtype != ctx.weights_dtype:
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
    interleaved: bool = False,
) -> str:
    """Pre-compile QuACK SM90 + fused epilogue + SonicMoE Triton adjoint kernels before the first DeepEP barrier."""
    if device.type != "cuda":
        return "grouped_mm"
    mode = resolve_quack_mode(device, dtype, num_experts=num_experts, hidden=hidden, intermediate=intermediate)
    num_tokens = max(1, num_tokens)
    if _uses_dw2_strided_add(mode, dtype):
        # Load ATen's strided add kernel before the first overlapped backward.
        delta = torch.zeros((2, 8, 16), device=device, dtype=dtype)
        torch.zeros((2, 16, 8), device=device, dtype=dtype).add_(delta.transpose(-1, -2))
    b_dtype = dtype if bias_dtype is None else bias_dtype
    if mode.startswith("quack") and interleaved:
        warm_plan = _lookup_quack_plan(
            device, dtype, num_experts=num_experts, hidden=hidden, intermediate=intermediate
        )
        _resolve_sonic_quack_epilogue(
            device,
            dtype,
            has_bias=has_gate_up_bias,
            bias_dtype=b_dtype if has_gate_up_bias else None,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            alpha=alpha,
            limit=limit,
            interleaved=True,
            quack_mode=mode,
            plan=warm_plan,
            n_sorted=num_tokens * max(top_k, 1),
        )
    # Warm the fused SonicMoE route-sort variant (WRITE_SONIC_META=True, int32 token_idx, int32 dest).
    sort_routing_by_expert_sonic(
        torch.zeros((num_tokens, top_k), dtype=torch.long, device=device),
        torch.zeros((num_tokens, top_k), dtype=torch.float32, device=device),
        num_experts,
        (num_tokens * top_k,) + (0,) * (num_experts - 1),
    )
    rows_per_expert = max(1, (num_tokens + num_experts - 1) // max(num_experts, 1))
    rows = rows_per_expert * num_experts
    sorted_token_idx = torch.arange(rows, device=device) % num_tokens
    sorted_token_idx_i32 = sorted_token_idx.to(torch.int32)
    inv_map = torch.full((num_tokens, top_k), rows, dtype=torch.long, device=device)
    if top_k > 0:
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
    with torch.no_grad():
        if triton_pdl_enabled(device) and interleaved and b1 is None:
            gate_up = recv_x.new_zeros((rows, 2 * intermediate))
            _sonic_glu_bias_fwd(gate_up, None, eids, alpha, limit, dtype == torch.bfloat16, interleaved=True)
        if sm90_fp8_moe_enabled() and hidden % 16 == 0 and intermediate % 16 == 0:
            x_slice = recv_x[:, :hidden]
            dgrad = sm90_fp8_moe_backward_mode() == "dgrad"
            if probe_sm90_fp8_grouped_mm(device, dtype):
                gate_up = sm90_fp8_grouped_mm_fc1(
                    x_slice, w1, offs, a_idx=sorted_token_idx_i32, out_dtype=dtype, use_weight_cache=False
                )
                if dgrad:
                    sm90_fp8_grouped_mm_dx1(gate_up, w1, offs, out_dtype=dtype, use_weight_cache=False)
                del gate_up
            fc2_fast_accum = sm90_fp8_moe_fc2_fast_accum()
            if probe_sm90_fp8_grouped_mm(device, dtype, use_fast_accum=fc2_fast_accum):
                gate_up = recv_x.new_zeros((rows, 2 * intermediate))
                act_fp8, act_scale = fused_gptoss_glu_bias_quantize_rowwise_fp8(
                    gate_up, b1, eids, alpha, limit, interleaved=interleaved
                )
                sm90_fp8_grouped_mm_prequant(
                    act_fp8,
                    act_scale,
                    w2,
                    offs,
                    out_dtype=dtype,
                    use_fast_accum=fc2_fast_accum,
                    use_weight_cache=False,
                )
                del gate_up, act_fp8, act_scale
                if dgrad:
                    sm90_fp8_grouped_mm_dx2(
                        x_slice,
                        w2,
                        offs,
                        a_idx=sorted_token_idx_i32,
                        out_dtype=dtype,
                        use_fast_accum=fc2_fast_accum,
                        use_weight_cache=False,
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
        interleaved,
    )
    grad_inputs = [t for t in (recv_x, sw, w1, w2, b1, b2) if t is not None]
    torch.autograd.grad(out.sum(), grad_inputs)

    # Pre-compile direct zero-H2D norm accumulator + fp32 split-partial variants ahead of the first DeepEP barrier.
    if triton is not None:
        norm_acc = torch.zeros((), device=device, dtype=torch.float32)
        norm_shards = [w1.detach(), w2.detach()]
        if b1 is not None:
            norm_shards.append(b1.detach())
        if b2 is not None:
            norm_shards.append(b2.detach())
        accumulate_direct_grad_norm_sq(norm_shards, norm_acc)
        # Warm fused weight-grad gather (1D + 2D deferred partial slab, int32 and int64 dest) and split-partial reduction.
        sw_d = sw.detach()
        sw_2d = torch.zeros((2, rows), device=device, dtype=torch.float32)
        for dest_dt in (torch.int32, torch.long):
            dest_d = torch.zeros((num_tokens * top_k,), device=device, dtype=dest_dt)
            _pack_grad_recv_weights(sw_d, dest_d, (num_tokens, top_k))
            _pack_grad_recv_weights(sw_2d, dest_d, (num_tokens, top_k))
        if has_down_bias or has_gate_up_bias:
            _reduce_splits_to_dtype(torch.zeros((2, num_experts, hidden), device=device, dtype=torch.float32), b_dtype)
        if has_down_bias:
            n_h_tiles = triton.cdiv(hidden, _SONIC_BLOCK_H)
            go_d = torch.zeros((num_tokens, wire_hidden), device=device, dtype=dtype)
            b2_d = torch.zeros((num_experts, hidden), device=device, dtype=b_dtype)
            p_ds_d = torch.empty((n_h_tiles, rows), device=device, dtype=torch.float32)
            p_db2_f32 = torch.empty((1, num_experts, hidden), device=device, dtype=torch.float32)
            p_db2_b = torch.empty((num_experts, hidden), device=device, dtype=b_dtype)
            for db2_buf, tok_idx in (
                (p_db2_f32, sorted_token_idx_i32),
                (p_db2_f32, sorted_token_idx),
                (p_db2_b, sorted_token_idx_i32),
            ):
                _sonic_db2_and_ds_bias_kernel[(num_experts, n_h_tiles, 1)](
                    go_d,
                    b2_d,
                    offs,
                    sw.detach(),
                    tok_idx,
                    p_ds_d,
                    db2_buf,
                    rows,
                    num_experts,
                    hidden,
                    go_d.stride(0),
                    1,
                    WRITE_DB2=True,
                    WRITE_DS_BIAS=True,
                    BLOCK_H=_SONIC_BLOCK_H,
                    num_warps=_SONIC_NUM_WARPS,
                )
        if has_gate_up_bias:
            gu_d = torch.zeros((rows, 2 * intermediate), device=device, dtype=dtype)
            b1_d = torch.zeros((num_experts, 2 * intermediate), device=device, dtype=b_dtype)
            da_d = torch.zeros((rows, intermediate), device=device, dtype=dtype)
            dh_d = torch.empty_like(gu_d)
            ap_d = torch.empty_like(da_d)
            p_db1 = torch.empty((1, num_experts, 2 * intermediate), device=device, dtype=torch.float32).view(
                num_experts, 2 * intermediate
            )
            if interleaved:
                block_w = _SONIC_BLOCK_W_INTERLEAVED
                n_tiles = triton.cdiv(intermediate, block_w)
                p_ds = torch.empty((n_tiles, rows), device=device, dtype=torch.float32)
                _sonic_glu_bias_fwd(
                    gu_d,
                    b1_d,
                    eids,
                    alpha,
                    limit,
                    dtype == torch.bfloat16 and b_dtype == torch.bfloat16,
                    interleaved=True,
                )
                use_pdl = triton_pdl_enabled(device)
                _sonic_dglu_ds_aprime_db1_interleaved_kernel[(num_experts, n_tiles, 1)](
                    gu_d,
                    b1_d,
                    offs,
                    da_d,
                    sw.detach(),
                    dh_d,
                    ap_d,
                    p_ds,
                    p_db1,
                    rows,
                    num_experts,
                    intermediate,
                    gu_d.stride(0),
                    b1_d.stride(0),
                    dh_d.stride(0),
                    p_db1.stride(0),
                    alpha,
                    limit,
                    1,
                    HAS_BIAS=True,
                    WRITE_DB1=True,
                    WRITE_DS=True,
                    CAST_BF16=(dtype == torch.bfloat16 and b_dtype == torch.bfloat16),
                    PREACT_HAS_BIAS=False,
                    BLOCK_W=block_w,
                    num_warps=_SONIC_NUM_WARPS,
                    USE_PDL=use_pdl,
                    **pdl_launch_kwargs(use_pdl),
                )
            else:
                n_tiles = triton.cdiv(intermediate, _SONIC_BLOCK_W)
                p_ds = torch.empty((n_tiles, rows), device=device, dtype=torch.float32)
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
