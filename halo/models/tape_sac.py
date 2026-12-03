"""OOM-proof 0-sensitive-path selective activation checkpointing (TapeSAC): two-step steady-state VRAM calibration,
single world-uniform ``all_reduce(MAX)`` consensus across FSDP2/EP ranks, deterministic 4-tier Pareto knapsack
(Tier-0 uncheckpointed + saved GDN state, Tier-1 ``saved_tensors_hooks`` cheap-op eviction, Tier-2 sub-block MLP/MoE
checkpointing preserving ``RecomputeScope``, Tier-F stock whole-layer checkpointing), and variable-sequence guards."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint
from accelerate.state import GradientState

from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Four-tier Pareto policy ladder (ascending recompute, descending activation VRAM).
TIER_0 = 0  # Uncheckpointed, zero hook overhead, GDN save_h=True
TIER_1 = 1  # Outer uncheckpointed + TapeSACRegion cheap-op saved_tensors_hooks eviction
TIER_2 = 2  # Token mixer uncheckpointed; MLP/MoE sub-block checkpointed via scoped _gradient_checkpointing_func
TIER_F = 3  # Full stock whole-layer GradientCheckpointingLayer checkpointing (0 extra bytes)

# Stricter than Halo's own planner (0.85 dense / 0.75 EP) plus an absolute headroom floor.
DENSE_BUDGET_FRACTION = 0.80
EP_BUDGET_FRACTION = 0.72
MIN_HEADROOM_BYTES = 8 * (1 << 30)  # 8 GiB
MIN_HEADROOM_FRACTION = 0.12
EXTRA_SAFETY_MARGIN = 1.12
EMERGENCY_ALLOC_FRACTION = 0.86
RESERVED_RATIO_SCALE = 10**6
TOKEN_RESCALE_TOLERANCE = 1.05

# Layer kinds for per-type calibration and FLOP/launch-per-byte ranking.
KIND_GDN = "gdn"
KIND_FULL_ATTN = "full_attn"
KIND_DENSE = "dense"
_ALL_KINDS = (KIND_GDN, KIND_FULL_ATTN, KIND_DENSE)

# Conservative activation share retained by each tier relative to full net layer recompute bytes.
_TIER_2_MIXER_SHARE = {
    KIND_GDN: 0.52,
    KIND_FULL_ATTN: 0.48,
    KIND_DENSE: 0.40,
}
_TIER_1_RETAIN_SHARE = {
    KIND_GDN: 0.82,
    KIND_FULL_ATTN: 0.78,
    KIND_DENSE: 0.72,
}

# Relative recompute-time gain weights (GDN highest due to launch + recurrence elimination).
_TIER_2_GAIN = {
    KIND_GDN: 1.65,
    KIND_FULL_ATTN: 1.20,
    KIND_DENSE: 0.85,
}
_TIER_1_GAIN = {
    KIND_GDN: 2.25,
    KIND_FULL_ATTN: 1.75,
    KIND_DENSE: 1.65,
}
_TIER_0_EXTRA_GAIN_WITH_H = 0.75
_TIER_0_EXTRA_GAIN_NO_H = 0.12

_local = threading.local()


def _env_disabled() -> bool:
    raw = os.environ.get("HALO_TAPE_SAC", "1").strip().lower()
    return raw in {"0", "false", "off", "no"}


def _env_budget_fraction() -> float | None:
    raw = os.environ.get("HALO_TAPE_SAC_BUDGET_FRAC", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if 0.25 <= val <= 0.95 else None


def _should_sync_gradients() -> bool:
    try:
        return bool(GradientState().sync_gradients)
    except Exception:
        return True


def _layer_kind(layer: nn.Module) -> str:
    block_type = getattr(layer, "block_type", None)
    if block_type == "linear_attention" or hasattr(layer, "linear_attn"):
        return KIND_GDN
    if block_type == "full_attention":
        return KIND_FULL_ATTN
    return KIND_DENSE


def _layer_gdn_h_bytes(layer: nn.Module, batch_size: int, seq_len: int, chunk_size: int = 64) -> int:
    """Compact BF16 chunk-state ``h`` bytes ``[NT, HV, K, V] * 2`` for a GDN layer, or 0 for non-GDN layers."""
    gdn = getattr(layer, "linear_attn", None)
    if gdn is None:
        return 0
    hv = getattr(gdn, "num_v_heads", None)
    hk_dim = getattr(gdn, "head_k_dim", None)
    hv_dim = getattr(gdn, "head_v_dim", None)
    if not (isinstance(hv, int) and isinstance(hk_dim, int) and isinstance(hv_dim, int)):
        return 0
    # Add small slack (+4 chunks) for packed multi-document partial chunks.
    nt = batch_size * ((seq_len + chunk_size - 1) // chunk_size + 4)
    return nt * hv * hk_dim * hv_dim * 2


def _has_ep_moe_layers(layers: Sequence[nn.Module]) -> bool:
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        ep_cfg = getattr(mlp, "ep_config", None)
        if ep_cfg is not None and getattr(ep_cfg, "ep_group_size", 1) > 1:
            return True
    return False


def _checkpoint_uses_offload(fn: Callable | None) -> bool:
    seen: set[int] = set()
    cur = fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = getattr(cur, "__name__", "")
        if "offload" in name or "save_on_cpu" in name:
            return True
        kw = getattr(cur, "keywords", None)
        if isinstance(kw, dict) and kw.get("offload"):
            return True
        cur = getattr(cur, "__wrapped__", None) or getattr(cur, "func", None)
    return False


def _checkpoint_has_halo_probe(fn: Callable | None) -> bool:
    seen: set[int] = set()
    cur = fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, "__name__", "") == "measuring":
            return True
        cur = getattr(cur, "__wrapped__", None)
    return False


@dataclass(frozen=True)
class MemoryReader:
    """Host-side allocator and device memory reader (injectable for deterministic CPU tests)."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    total_bytes: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max(0, (total - free) - torch.cuda.memory_reserved())


def _cuda_total_bytes() -> int:
    _, total = torch.cuda.mem_get_info()
    return int(total)


CUDA_MEMORY_READER = MemoryReader(
    allocated=torch.cuda.memory_allocated,
    peak=torch.cuda.max_memory_allocated,
    reserved_peak=torch.cuda.max_memory_reserved,
    reset_peak=torch.cuda.reset_peak_memory_stats,
    non_torch=_cuda_non_torch_bytes,
    total_bytes=_cuda_total_bytes,
)


@dataclass(frozen=True)
class CalibrationSnapshot:
    """World-agreed steady-state Step-2 memory readings (bytes)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    reserved_peak: int
    non_torch_bytes: int
    total_device_bytes: int
    layer_input_bytes: int
    recompute_bytes_by_kind: dict[str, int]
    cal_tokens: int
    variable_seqlen: bool = False


@dataclass(frozen=True)
class TapeSACPlan:
    """Per-call tier assignment and GDN state-save flags from the Pareto knapsack."""

    tiers: tuple[int, ...]
    save_gdn_h: tuple[bool, ...]
    predicted_peak: int
    budget_alloc: int
    extra_bytes: int


class _ReplayRecipe:
    __slots__ = ("tensor_ref", "recompute_fn", "deps", "numel", "dtype", "device", "data_ptr")

    def __init__(self, tensor: torch.Tensor, recompute_fn: Callable[..., torch.Tensor], deps: tuple[object, ...]):
        self.tensor_ref = weakref.ref(tensor)
        self.recompute_fn = recompute_fn
        self.deps = deps
        self.numel = tensor.numel()
        self.dtype = tensor.dtype
        self.device = tensor.device
        self.data_ptr = tensor.data_ptr()


class _ReplayToken:
    __slots__ = ("recompute_fn", "deps", "saved_shape")

    def __init__(self, recompute_fn: Callable[..., torch.Tensor], deps: tuple[object, ...], saved_shape: torch.Size):
        self.recompute_fn = recompute_fn
        self.deps = deps
        self.saved_shape = saved_shape


class TapeSACRegion:
    """Thread-local ``saved_tensors_hooks`` scope for Tier-1 Pareto eviction of explicitly registered cheap-op
    activations (e.g., RMSNorm / SwiGLU outputs whose inputs are already saved). Keyed by contiguous storage pointer
    and element count so downstream reshaped views (e.g. ``F.linear`` saving ``x.view(-1, D)``) are evicted cleanly
    and replayed with their exact saved view shape; all recipe references clear on ``__exit__``."""

    __slots__ = ("_recipes", "_hooks_cm", "_prev_region")

    def __init__(self) -> None:
        self._recipes: dict[tuple[int, int, torch.dtype], _ReplayRecipe] = {}
        self._hooks_cm = None
        self._prev_region: TapeSACRegion | None = None

    def register(
        self,
        output: torch.Tensor,
        recompute_fn: Callable[..., torch.Tensor],
        deps: tuple[object, ...],
    ) -> None:
        if output.requires_grad and output.numel() > 0 and output.is_contiguous():
            key = (output.data_ptr(), output.numel(), output.dtype)
            self._recipes[key] = _ReplayRecipe(output, recompute_fn, deps)

    def _pack(self, tensor: torch.Tensor):
        if not tensor.is_contiguous() or tensor.numel() <= 0:
            return tensor
        key = (tensor.data_ptr(), tensor.numel(), tensor.dtype)
        recipe = self._recipes.get(key)
        if recipe is None:
            return tensor
        orig = recipe.tensor_ref()
        if (
            orig is not None
            and orig.data_ptr() == recipe.data_ptr
            and tensor.device == recipe.device
            and tensor.numel() == recipe.numel
        ):
            return _ReplayToken(recipe.recompute_fn, recipe.deps, tensor.shape)
        return tensor

    @staticmethod
    def _unpack(packed):
        if isinstance(packed, _ReplayToken):
            with torch.no_grad():
                recomputed = packed.recompute_fn(*packed.deps)
                return recomputed if recomputed.shape == packed.saved_shape else recomputed.reshape(packed.saved_shape)
        return packed

    def __enter__(self) -> TapeSACRegion:
        self._prev_region = getattr(_local, "region", None)
        _local.region = self
        self._hooks_cm = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._hooks_cm.__enter__()
        return self

    def __exit__(self, *exc_info) -> bool:
        try:
            if self._hooks_cm is not None:
                self._hooks_cm.__exit__(*exc_info)
        finally:
            self._hooks_cm = None
            self._recipes.clear()
            _local.region = self._prev_region
            self._prev_region = None
        return False


def active_tape_sac_region() -> TapeSACRegion | None:
    """Currently active Tier-1 :class:`TapeSACRegion` on this thread, or ``None``."""
    return getattr(_local, "region", None)


def register_tape_sac_replay(
    output: torch.Tensor,
    recompute_fn: Callable[..., torch.Tensor],
    deps: tuple[object, ...],
) -> None:
    """Register a deterministic cheap-op replay recipe when executing inside a Tier-1 :class:`TapeSACRegion`."""
    region = getattr(_local, "region", None)
    if region is not None:
        region.register(output, recompute_fn, deps)


def current_layer_sac_state() -> tuple[int, bool]:
    """``(tier, save_gdn_h)`` for the currently executing decoder layer on this thread (defaults to ``(TIER_F, False)``)."""
    state = getattr(_local, "layer_state", None)
    return state if state is not None else (TIER_F, False)


@contextlib.contextmanager
def _layer_sac_context(tier: int, save_gdn_h: bool):
    prev = getattr(_local, "layer_state", None)
    _local.layer_state = (tier, save_gdn_h)
    try:
        yield
    finally:
        _local.layer_state = prev


def compute_budget_alloc_bytes(
    snapshot: CalibrationSnapshot,
    *,
    is_ep: bool,
    budget_fraction_override: float | None = None,
) -> int:
    """Safe allocator-byte ceiling net of non-torch memory, fragmentation ratio, and absolute headroom floor."""
    total = snapshot.total_device_bytes
    if total <= 0:
        return 0
    frac = (
        budget_fraction_override
        if budget_fraction_override is not None
        else (EP_BUDGET_FRACTION if is_ep else DENSE_BUDGET_FRACTION)
    )
    min_headroom = max(MIN_HEADROOM_BYTES, int(total * MIN_HEADROOM_FRACTION))
    max_device_share = min(int(total * frac), max(0, total - min_headroom))
    device_share = max(0, max_device_share - max(0, snapshot.non_torch_bytes))
    peak = max(snapshot.peak, 1)
    reserved_peak = max(snapshot.reserved_peak, peak)
    return (device_share * peak) // reserved_peak


def solve_tape_sac_policy(
    snapshot: CalibrationSnapshot,
    layer_kinds: Sequence[str],
    gdn_h_bytes: Sequence[int],
    *,
    is_ep: bool,
    allow_tier_2: Sequence[bool] | None = None,
    budget_fraction_override: float | None = None,
    token_scale: float = 1.0,
) -> TapeSACPlan:
    """Deterministic Pareto-optimal continuous knapsack across ``TIER_F -> TIER_2 -> TIER_1 -> TIER_0``."""
    num_calls = len(layer_kinds)
    budget_alloc = compute_budget_alloc_bytes(snapshot, is_ep=is_ep, budget_fraction_override=budget_fraction_override)
    base_active_peak = max(snapshot.head_phase_peak, snapshot.backward_peak)
    if num_calls == 0 or snapshot.peak > budget_alloc or base_active_peak >= budget_alloc:
        return TapeSACPlan(
            tiers=(TIER_F,) * num_calls,
            save_gdn_h=(False,) * num_calls,
            predicted_peak=max(snapshot.peak, base_active_peak),
            budget_alloc=budget_alloc,
            extra_bytes=0,
        )

    avail_raw = budget_alloc - base_active_peak
    # Apply conservative 1.12x safety cushion to extra activation budget.
    avail_extra = int(avail_raw / EXTRA_SAFETY_MARGIN)
    scale = max(float(token_scale), 1.0)
    # Extra quadratic slack when a dynamic micro-batch is longer than calibration.
    attn_extra_scale = scale * scale if scale > 1.0 else 1.0

    # Build ordered upgrade steps (tier, save_h, total_cost, total_gain) per layer.
    ladders: list[list[tuple[int, bool, int, float]]] = []
    for idx, kind in enumerate(layer_kinds):
        recomp = snapshot.recompute_bytes_by_kind.get(kind, 0)
        if recomp <= 0:
            recomp = max(snapshot.recompute_bytes_by_kind.values(), default=0)
        net_bytes = max(0, recomp - snapshot.layer_input_bytes)
        kind_scale = attn_extra_scale if kind == KIND_FULL_ATTN else scale
        scaled_net = int(net_bytes * kind_scale)
        h_bytes = int(gdn_h_bytes[idx] * scale) if idx < len(gdn_h_bytes) else 0

        steps: list[tuple[int, bool, int, float]] = [(TIER_F, False, 0, 0.0)]
        can_t2 = allow_tier_2[idx] if allow_tier_2 is not None else True
        if can_t2:
            c2 = int(scaled_net * _TIER_2_MIXER_SHARE.get(kind, 0.45))
            g2 = _TIER_2_GAIN.get(kind, 1.0)
            steps.append((TIER_2, False, c2, g2))
        c1 = int(scaled_net * _TIER_1_RETAIN_SHARE.get(kind, 0.78))
        g1 = _TIER_1_GAIN.get(kind, 1.7)
        # Keep costs strictly non-decreasing along the ladder.
        if c1 < steps[-1][2]:
            c1 = steps[-1][2]
        steps.append((TIER_1, False, c1, g1))
        save_h = h_bytes > 0
        c0 = scaled_net + h_bytes
        g0 = g1 + (_TIER_0_EXTRA_GAIN_WITH_H if save_h else _TIER_0_EXTRA_GAIN_NO_H)
        if c0 < steps[-1][2]:
            c0 = steps[-1][2]
        steps.append((TIER_0, save_h, c0, g0))
        ladders.append(steps)

    # Greedy upper-convex-hull marginal gain-per-byte upgrades (O(L * 4), 100% deterministic across ranks).
    cur_pos = [0] * num_calls
    used_bytes = 0

    while True:
        best_idx = -1
        best_next_pos = -1
        best_ratio = -1.0
        best_delta_cost = 0
        for idx in range(num_calls):
            pos = cur_pos[idx]
            ladder = ladders[idx]
            if pos + 1 >= len(ladder):
                continue
            _, _, cur_c, cur_g = ladder[pos]
            # Evaluate every higher rung on the ladder (captures convex-hull jumps over dominated rungs).
            for nxt in range(pos + 1, len(ladder)):
                _, _, nxt_c, nxt_g = ladder[nxt]
                dc = nxt_c - cur_c
                dg = nxt_g - cur_g
                if dg <= 0.0 or used_bytes + dc > avail_extra:
                    continue
                ratio = dg / max(dc, 1)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_idx = idx
                    best_next_pos = nxt
                    best_delta_cost = dc
        if best_idx < 0:
            break
        cur_pos[best_idx] = best_next_pos
        used_bytes += best_delta_cost

    tiers = tuple(ladders[i][cur_pos[i]][0] for i in range(num_calls))
    save_h_flags = tuple(ladders[i][cur_pos[i]][1] for i in range(num_calls))
    padded_extra = int(used_bytes * EXTRA_SAFETY_MARGIN)
    predicted_peak = max(snapshot.peak, base_active_peak + padded_extra)
    return TapeSACPlan(
        tiers=tiers,
        save_gdn_h=save_h_flags,
        predicted_peak=predicted_peak,
        budget_alloc=budget_alloc,
        extra_bytes=padded_extra,
    )


def _world_consensus_snapshot(
    local: CalibrationSnapshot,
    *,
    max_tokens_seen: int,
    min_tokens_seen: int,
    device: torch.device,
) -> CalibrationSnapshot:
    """One world-uniform ``all_reduce(MAX)`` across all ranks so FSDP2/EP ranks pick an identical plan."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return CalibrationSnapshot(
            peak=local.peak,
            head_phase_peak=local.head_phase_peak,
            backward_peak=local.backward_peak,
            reserved_peak=local.reserved_peak,
            non_torch_bytes=local.non_torch_bytes,
            total_device_bytes=local.total_device_bytes,
            layer_input_bytes=local.layer_input_bytes,
            recompute_bytes_by_kind=dict(local.recompute_bytes_by_kind),
            cal_tokens=max_tokens_seen,
            variable_seqlen=(max_tokens_seen != min_tokens_seen),
        )

    ratio_fp = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    vec = torch.tensor(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            ratio_fp,
            local.non_torch_bytes,
            -local.total_device_bytes,
            -local.layer_input_bytes,
            local.recompute_bytes_by_kind.get(KIND_GDN, 0),
            local.recompute_bytes_by_kind.get(KIND_FULL_ATTN, 0),
            local.recompute_bytes_by_kind.get(KIND_DENSE, 0),
            max_tokens_seen,
            -min_tokens_seen,
        ],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    vals = [int(v) for v in vec.tolist()]
    w_peak = vals[0]
    w_head = vals[1]
    w_bwd = vals[2]
    w_ratio = vals[3]
    w_non_torch = vals[4]
    w_total = -vals[5]
    w_input = -vals[6]
    w_recomp = {
        KIND_GDN: vals[7],
        KIND_FULL_ATTN: vals[8],
        KIND_DENSE: vals[9],
    }
    w_max_tok = vals[10]
    w_min_tok = -vals[11]
    w_reserved = (w_peak * w_ratio + RESERVED_RATIO_SCALE - 1) // RESERVED_RATIO_SCALE
    return CalibrationSnapshot(
        peak=w_peak,
        head_phase_peak=w_head,
        backward_peak=w_bwd,
        reserved_peak=max(w_reserved, w_peak),
        non_torch_bytes=w_non_torch,
        total_device_bytes=w_total,
        layer_input_bytes=w_input,
        recompute_bytes_by_kind=w_recomp,
        cal_tokens=w_max_tok,
        variable_seqlen=(w_max_tok != w_min_tok),
    )


class TapeSACController:
    """Per-backbone stateful controller managing 2-step calibration, world consensus, and per-layer tier execution."""

    def __init__(
        self,
        *,
        reader: MemoryReader = CUDA_MEMORY_READER,
        budget_fraction_override: float | None = None,
        allow_cpu_for_test: bool = False,
    ) -> None:
        self._reader = reader
        self._budget_fraction_override = (
            budget_fraction_override if budget_fraction_override is not None else _env_budget_fraction()
        )
        self._allow_cpu_for_test = allow_cpu_for_test

        self.disabled: bool = _env_disabled()
        self.calibrated: bool = False
        self.plan: TapeSACPlan | None = None
        self.snapshot: CalibrationSnapshot | None = None

        self._checked_eligibility: bool = False
        self._sync_steps_done: int = 0
        self._pending_sync_step_hook: bool = False
        self._calibrating: bool = False
        self._is_ep: bool = False
        self._layer_kinds: tuple[str, ...] = ()
        self._allow_tier_2: tuple[bool, ...] = ()

        # Step-2 live probe accumulators.
        self._probe_orig_funcs: dict[nn.Module, Callable] = {}
        self._probe_early_stop = None
        self._probe_in_bwd: bool = False
        self._probe_head_peak: int = 0
        self._probe_bwd_peak: int = 0
        self._probe_min_input_bytes: int | None = None
        self._probe_recomp_by_kind: dict[str, int] = dict.fromkeys(_ALL_KINDS, 0)
        self._max_tokens_seen: int = 0
        self._min_tokens_seen: int = 0
        self._cal_batch_size: int = 1
        self._cal_seq_len: int = 1
        self._variable_seqlen: bool = False
        self._active_layer_specs: dict[int, tuple[int, int, bool]] = {}
        self._active_layers_ref: Sequence[nn.Module] = ()
        self._active_saved_flags: list[bool] = []
        self._active_emergency_limit: int = 0

    def _check_eligibility(
        self,
        backbone: nn.Module,
        layers: Sequence[nn.Module],
        hidden_states: torch.Tensor,
    ) -> bool:
        if self.disabled:
            return False
        if not layers:
            return False
        if not self._allow_cpu_for_test and (not hidden_states.is_cuda or hidden_states.device.type != "cuda"):
            return False
        if torch.compiler.is_compiling():
            return False
        if getattr(backbone, "_halo_pp_stage", None) is not None:
            return False
        cfg_layers = getattr(getattr(backbone, "config", None), "num_hidden_layers", None)
        if isinstance(cfg_layers, int) and cfg_layers > 0 and len(layers) != cfg_layers:
            return False
        # Require all layers to start with gradient_checkpointing=True (respects GC=off, every_n_layers>1, or other
        # policies), valid checkpoint funcs, no CPU offload, and no Halo StepMemoryProbe already attached.
        for layer in layers:
            if isinstance(layer, nn.Identity):
                return False
            if not getattr(layer, "gradient_checkpointing", False):
                return False
            ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if ckpt_fn is None or _checkpoint_uses_offload(ckpt_fn) or _checkpoint_has_halo_probe(ckpt_fn):
                return False
        return True

    def _start_step2_probe(self, layers: Sequence[nn.Module]) -> None:
        self._calibrating = True
        self._probe_in_bwd = False
        self._probe_head_peak = 0
        self._probe_bwd_peak = 0
        self._probe_min_input_bytes = None
        self._probe_recomp_by_kind = dict.fromkeys(_ALL_KINDS, 0)
        self._probe_orig_funcs = {}
        self._reader.reset_peak()
        self._probe_early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._probe_early_stop.__enter__()

        for layer in layers:
            orig_ckpt = layer._gradient_checkpointing_func
            kind = _layer_kind(layer)
            self._probe_orig_funcs[layer] = orig_ckpt
            layer._gradient_checkpointing_func = self._wrap_probe_checkpoint(orig_ckpt, kind)

    def _wrap_probe_checkpoint(self, checkpoint_fn: Callable, kind: str) -> Callable:
        @functools.wraps(checkpoint_fn)
        def _probed(function: Callable, *args, **kwargs):
            return checkpoint_fn(functools.partial(self._measure_call, function, kind), *args, **kwargs)

        return _probed

    def _measure_call(self, function: Callable, kind: str, *args, **kwargs):
        if not in_backward_pass():
            self._probe_in_bwd = False
            if args and isinstance(args[0], torch.Tensor):
                nbytes = args[0].untyped_storage().nbytes()
                if self._probe_min_input_bytes is None or nbytes < self._probe_min_input_bytes:
                    self._probe_min_input_bytes = nbytes
            return function(*args, **kwargs)

        if not self._probe_in_bwd:
            self._probe_head_peak = max(self._probe_head_peak, self._reader.peak())
            self._probe_in_bwd = True
        start = self._reader.allocated()
        out = function(*args, **kwargs)
        delta = max(0, self._reader.allocated() - start)
        if delta > self._probe_recomp_by_kind[kind]:
            self._probe_recomp_by_kind[kind] = delta
        return out

    def _restore_step2_probe(self) -> None:
        for layer, orig_ckpt in self._probe_orig_funcs.items():
            layer._gradient_checkpointing_func = orig_ckpt
        self._probe_orig_funcs.clear()
        if self._probe_early_stop is not None:
            self._probe_early_stop.__exit__(None, None, None)
            self._probe_early_stop = None
        self._calibrating = False

    def _finalize_calibration(
        self,
        layers: Sequence[nn.Module],
        hidden_states: torch.Tensor,
    ) -> None:
        if self._calibrating:
            self._restore_step2_probe()
        self.calibrated = True

        peak = self._reader.peak()
        reserved_peak = self._reader.reserved_peak()
        non_torch = self._reader.non_torch()
        total_bytes = self._reader.total_bytes()
        bwd_peak = self._probe_bwd_peak if self._probe_bwd_peak > 0 else peak
        head_peak = self._probe_head_peak if self._probe_head_peak > 0 else min(peak, bwd_peak)
        input_bytes = self._probe_min_input_bytes or 0

        if not any(v > 0 for v in self._probe_recomp_by_kind.values()):
            # No checkpointed layer recomputed during Step 2 — stay safely at Tier-F.
            self.disabled = True
            return

        local = CalibrationSnapshot(
            peak=peak,
            head_phase_peak=head_peak,
            backward_peak=bwd_peak,
            reserved_peak=max(reserved_peak, peak),
            non_torch_bytes=max(0, non_torch),
            total_device_bytes=total_bytes,
            layer_input_bytes=input_bytes,
            recompute_bytes_by_kind=dict(self._probe_recomp_by_kind),
            cal_tokens=self._max_tokens_seen,
            variable_seqlen=(self._max_tokens_seen != self._min_tokens_seen),
        )
        world = _world_consensus_snapshot(
            local,
            max_tokens_seen=self._max_tokens_seen,
            min_tokens_seen=self._min_tokens_seen,
            device=hidden_states.device,
        )
        self.snapshot = world
        self._variable_seqlen = world.variable_seqlen

        gdn_h_bytes = tuple(_layer_gdn_h_bytes(layer, self._cal_batch_size, self._cal_seq_len) for layer in layers)
        self.plan = solve_tape_sac_policy(
            world,
            self._layer_kinds,
            gdn_h_bytes,
            is_ep=self._is_ep,
            allow_tier_2=self._allow_tier_2,
            budget_fraction_override=self._budget_fraction_override,
            token_scale=1.0,
        )
        if is_global_main_process():
            gib = float(1 << 30)
            counts = {t: self.plan.tiers.count(t) for t in (TIER_0, TIER_1, TIER_2, TIER_F)}
            n_save_h = sum(self.plan.save_gdn_h)
            logger.info(
                f"TapeSAC calibrated ({len(layers)} layers, ep={self._is_ep}, varlen={self._variable_seqlen}): "
                f"T0={counts[TIER_0]}, T1={counts[TIER_1]}, T2={counts[TIER_2]}, TF={counts[TIER_F]}, "
                f"save_gdn_h={n_save_h} | pred_peak={self.plan.predicted_peak / gib:.2f} GiB <= "
                f"budget={self.plan.budget_alloc / gib:.2f} GiB (step2 peak={world.peak / gib:.2f} GiB, "
                f"res={world.reserved_peak / gib:.2f} GiB, non_torch={world.non_torch_bytes / gib:.2f} GiB)."
            )

    def _resolve_active_plan(
        self,
        layers: Sequence[nn.Module],
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> TapeSACPlan:
        assert self.plan is not None and self.snapshot is not None
        cur_tokens = batch_size * seq_len
        cal_tokens = max(self.snapshot.cal_tokens, 1)

        if self._variable_seqlen and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            t_vec = torch.tensor([cur_tokens], dtype=torch.int64, device=device)
            dist.all_reduce(t_vec, op=dist.ReduceOp.MAX)
            eff_tokens = int(t_vec.item())
        else:
            eff_tokens = cur_tokens

        if eff_tokens <= int(cal_tokens * TOKEN_RESCALE_TOLERANCE):
            return self.plan

        # Dynamic step-down for unexpectedly longer micro-batches (always rank-uniform under variable_seqlen).
        token_scale = eff_tokens / float(cal_tokens)
        gdn_h_bytes = tuple(_layer_gdn_h_bytes(layer, batch_size, seq_len) for layer in layers)
        return solve_tape_sac_policy(
            self.snapshot,
            self._layer_kinds,
            gdn_h_bytes,
            is_ep=self._is_ep,
            allow_tier_2=self._allow_tier_2,
            budget_fraction_override=self._budget_fraction_override,
            token_scale=token_scale,
        )

    def run_layers(
        self,
        backbone: nn.Module,
        layers: Sequence[nn.Module],
        hidden_states: torch.Tensor,
        invoke_layer: Callable[[int, nn.Module, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Execute ``layers`` under TapeSAC (2-step calibration at Tier-F, then Pareto selective tiers). Always
        restores every ``layer.gradient_checkpointing`` flag in a ``finally`` block."""
        # Passive pass-through for eval, inference, no-grad reference forwards, or disabled runs.
        if self.disabled or not backbone.training or not torch.is_grad_enabled():
            for idx, layer in enumerate(layers):
                hidden_states = invoke_layer(idx, layer, hidden_states)
            return hidden_states

        if not self._checked_eligibility:
            self._checked_eligibility = True
            if not self._check_eligibility(backbone, layers, hidden_states):
                self.disabled = True
                for idx, layer in enumerate(layers):
                    hidden_states = invoke_layer(idx, layer, hidden_states)
                return hidden_states
            self._is_ep = _has_ep_moe_layers(layers)
            self._layer_kinds = tuple(_layer_kind(layer) for layer in layers)
            self._allow_tier_2 = tuple(
                hasattr(layer, "mlp") and hasattr(layer, "post_attention_layernorm") for layer in layers
            )

        batch_size = int(hidden_states.shape[0])
        seq_len = int(hidden_states.shape[1]) if hidden_states.ndim >= 2 else 1
        cur_tokens = batch_size * seq_len
        if self._max_tokens_seen == 0:
            self._max_tokens_seen = cur_tokens
            self._min_tokens_seen = cur_tokens
        else:
            if cur_tokens > self._max_tokens_seen:
                self._max_tokens_seen = cur_tokens
            if cur_tokens < self._min_tokens_seen:
                self._min_tokens_seen = cur_tokens

        # Step 1 (sync_steps_done == 0): full Tier-F warmup (optimizer states allocate after Step 1 backward).
        # Step 2 (sync_steps_done == 1): full Tier-F steady-state calibration probe.
        if not self.calibrated:
            if self._sync_steps_done == 1 and not self._calibrating:
                self._cal_batch_size = batch_size
                self._cal_seq_len = seq_len
                self._start_step2_probe(layers)
            elif self._sync_steps_done >= 2:
                self._finalize_calibration(layers, hidden_states)

        if self.disabled or not self.calibrated or self.plan is None:
            for idx, layer in enumerate(layers):
                with _layer_sac_context(TIER_F, False):
                    hidden_states = invoke_layer(idx, layer, hidden_states)
            # Track completed optimizer steps using the final sync micro-batch's backward end (queue_callback runs
            # strictly AFTER every layer recompute and AccumulateGrad hook, and strictly BEFORE optimizer.step()).
            if not self.disabled and not self.calibrated and _should_sync_gradients() and hidden_states.requires_grad:
                was_calibrating = self._calibrating
                queued = [False]

                def _on_backward_end() -> None:
                    if was_calibrating:
                        self._probe_bwd_peak = max(self._probe_bwd_peak, self._reader.peak())
                        self._restore_step2_probe()
                    self._sync_steps_done += 1

                def _on_output_grad(_grad: torch.Tensor):
                    if not queued[0]:
                        queued[0] = True
                        torch.autograd.Variable._execution_engine.queue_callback(_on_backward_end)
                    return _grad

                hidden_states.register_hook(_on_output_grad)
            return hidden_states

        # Step >= 3: execute under the calibrated world-agreed Pareto tier plan.
        # If external code disabled GC on all layers mid-run, respect it cleanly.
        if not any(getattr(layer, "gradient_checkpointing", False) for layer in layers):
            for idx, layer in enumerate(layers):
                hidden_states = invoke_layer(idx, layer, hidden_states)
            return hidden_states

        active_plan = self._resolve_active_plan(layers, batch_size, seq_len, hidden_states.device)
        single_rank = not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1
        emergency_limit = (
            int(self.snapshot.total_device_bytes * EMERGENCY_ALLOC_FRACTION)
            if (single_rank and self.snapshot is not None and self.snapshot.total_device_bytes > 0)
            else 0
        )

        saved_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
        try:
            for idx, layer in enumerate(layers):
                tier = active_plan.tiers[idx]
                save_h = active_plan.save_gdn_h[idx]
                if emergency_limit > 0 and tier != TIER_F and self._reader.allocated() > emergency_limit:
                    tier = TIER_F
                    save_h = False

                if tier == TIER_F or not saved_flags[idx]:
                    layer.gradient_checkpointing = saved_flags[idx]
                    with _layer_sac_context(TIER_F, False):
                        hidden_states = invoke_layer(idx, layer, hidden_states)
                elif tier == TIER_1:
                    layer.gradient_checkpointing = False
                    with _layer_sac_context(TIER_1, save_h), TapeSACRegion():
                        hidden_states = invoke_layer(idx, layer, hidden_states)
                else:
                    # TIER_0 (fully uncheckpointed) or TIER_2 (token mixer uncheckpointed, MLP/MoE sub-block ckpt).
                    layer.gradient_checkpointing = False
                    with _layer_sac_context(tier, save_h):
                        hidden_states = invoke_layer(idx, layer, hidden_states)
        finally:
            for layer, orig_flag in zip(layers, saved_flags, strict=True):
                layer.gradient_checkpointing = orig_flag
        return hidden_states

    def run_backbone_forward(
        self,
        backbone: nn.Module,
        layers: Sequence[nn.Module],
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        call_orig: Callable[[], object],
        extract_output_tensor: Callable[[object], torch.Tensor | None],
    ):
        """Wrap an unmodified HuggingFace ``TextModel.forward`` with TapeSAC without duplicating mask/RoPE/cache
        logic. Sets per-layer ``gradient_checkpointing`` flags before ``call_orig()``, exposes per-layer
        ``(tier, save_gdn_h)`` via :func:`layer_sac_context`, and always restores flags in ``finally``."""
        if self.disabled or not backbone.training or not torch.is_grad_enabled():
            return call_orig()

        if not self._checked_eligibility:
            self._checked_eligibility = True
            probe_tensor = torch.empty((0,), device=device)
            if not self._check_eligibility(backbone, layers, probe_tensor):
                self.disabled = True
                return call_orig()
            self._is_ep = _has_ep_moe_layers(layers)
            self._layer_kinds = tuple(_layer_kind(layer) for layer in layers)
            self._allow_tier_2 = tuple(
                hasattr(layer, "mlp") and hasattr(layer, "post_attention_layernorm") for layer in layers
            )

        cur_tokens = batch_size * seq_len
        if self._max_tokens_seen == 0:
            self._max_tokens_seen = cur_tokens
            self._min_tokens_seen = cur_tokens
        else:
            if cur_tokens > self._max_tokens_seen:
                self._max_tokens_seen = cur_tokens
            if cur_tokens < self._min_tokens_seen:
                self._min_tokens_seen = cur_tokens

        if not self.calibrated:
            if self._sync_steps_done == 1 and not self._calibrating:
                self._cal_batch_size = batch_size
                self._cal_seq_len = seq_len
                self._start_step2_probe(layers)
            elif self._sync_steps_done >= 2:
                self._finalize_calibration(layers, torch.empty((0,), device=device))

        if self.disabled or not self.calibrated or self.plan is None:
            outputs = call_orig()
            out_tensor = extract_output_tensor(outputs)
            if (
                not self.disabled
                and not self.calibrated
                and _should_sync_gradients()
                and out_tensor is not None
                and out_tensor.requires_grad
            ):
                was_calibrating = self._calibrating
                queued = [False]

                def _on_backward_end() -> None:
                    if was_calibrating:
                        self._probe_bwd_peak = max(self._probe_bwd_peak, self._reader.peak())
                        self._restore_step2_probe()
                    self._sync_steps_done += 1

                def _on_output_grad(_grad: torch.Tensor):
                    if not queued[0]:
                        queued[0] = True
                        torch.autograd.Variable._execution_engine.queue_callback(_on_backward_end)
                    return _grad

                out_tensor.register_hook(_on_output_grad)
            return outputs

        # Respect external mid-run GC disable cleanly.
        if not any(getattr(layer, "gradient_checkpointing", False) for layer in layers):
            return call_orig()

        active_plan = self._resolve_active_plan(layers, batch_size, seq_len, device)
        single_rank = not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1
        emergency_limit = (
            int(self.snapshot.total_device_bytes * EMERGENCY_ALLOC_FRACTION)
            if (single_rank and self.snapshot is not None and self.snapshot.total_device_bytes > 0)
            else 0
        )

        saved_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
        specs: dict[int, tuple[int, int, bool]] = {}
        for idx, layer in enumerate(layers):
            tier = active_plan.tiers[idx]
            save_h = active_plan.save_gdn_h[idx]
            if tier == TIER_F or not saved_flags[idx]:
                layer.gradient_checkpointing = saved_flags[idx]
                specs[id(layer)] = (idx, TIER_F, False)
            else:
                layer.gradient_checkpointing = False
                specs[id(layer)] = (idx, tier, save_h)

        prev_ctrl = getattr(_local, "active_controller", None)
        self._active_layer_specs = specs
        self._active_layers_ref = layers
        self._active_saved_flags = saved_flags
        self._active_emergency_limit = emergency_limit
        _local.active_controller = self
        try:
            return call_orig()
        finally:
            _local.active_controller = prev_ctrl
            self._active_layer_specs = {}
            self._active_layers_ref = ()
            self._active_saved_flags = []
            self._active_emergency_limit = 0
            for layer, orig_flag in zip(layers, saved_flags, strict=True):
                layer.gradient_checkpointing = orig_flag

    def maybe_trip_emergency_brake(self, finished_idx: int) -> None:
        """On single-GPU runs, re-enable Tier-F for remaining layers if live allocator exceeds 86% of total VRAM."""
        limit = self._active_emergency_limit
        if limit <= 0 or self._reader.allocated() <= limit:
            return
        layers = self._active_layers_ref
        saved = self._active_saved_flags
        for j in range(finished_idx + 1, len(layers)):
            layers[j].gradient_checkpointing = saved[j]
            self._active_layer_specs[id(layers[j])] = (j, TIER_F, False)


@contextlib.contextmanager
def layer_sac_context(layer: nn.Module):
    """Context manager for patched ``DecoderLayer.forward`` yielding ``(tier, save_gdn_h)`` and managing Tier-1
    :class:`TapeSACRegion` plus single-GPU emergency brake checks."""
    ctrl: TapeSACController | None = getattr(_local, "active_controller", None)
    if ctrl is None:
        yield TIER_F, False
        return
    spec = ctrl._active_layer_specs.get(id(layer))
    if spec is None:
        yield TIER_F, False
        return
    idx, tier, save_h = spec
    with _layer_sac_context(tier, save_h):
        if tier == TIER_1:
            with TapeSACRegion():
                try:
                    yield tier, save_h
                finally:
                    ctrl.maybe_trip_emergency_brake(idx)
        else:
            try:
                yield tier, save_h
            finally:
                ctrl.maybe_trip_emergency_brake(idx)


def get_or_create_tape_sac_controller(backbone: nn.Module) -> TapeSACController:
    ctrl = getattr(backbone, "_halo_tape_sac_controller", None)
    if ctrl is None:
        ctrl = TapeSACController()
        backbone._halo_tape_sac_controller = ctrl
    return ctrl


def is_active_all_tier_0(layers: Sequence[nn.Module]) -> bool:
    """Whether the current backbone forward runs every layer in ``layers`` fully uncheckpointed (Tier-0):
    either TapeSAC has assigned ``TIER_0`` to every layer, or no TapeSAC controller is active and no layer has
    ``gradient_checkpointing=True``."""
    if not layers:
        return False
    ctrl: TapeSACController | None = getattr(_local, "active_controller", None)
    if ctrl is not None:
        specs = ctrl._active_layer_specs
        if len(specs) != len(layers):
            return False
        for layer in layers:
            spec = specs.get(id(layer))
            if spec is None or spec[1] != TIER_0:
                return False
        return True
    return not any(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)


def can_subblock_checkpoint(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer._gradient_checkpointing_func`` can safely wrap an inner MLP/MoE sub-block (preserves
    ``RecomputeScope`` and satisfies reentrant input-grad requirements)."""
    ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
    if ckpt_fn is None:
        return False
    return bool(hidden_states.requires_grad) or _declares_non_reentrant(ckpt_fn)
