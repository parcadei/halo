"""Memory-budgeted Pareto selective activation checkpointing (TapeSAC) for decoder-layer stacks.

Replaces uniform whole-layer activation checkpointing with a per-layer 4-tier Pareto policy calibrated from live
allocator readings on step 2, agreed across all ranks via a single MAX all-reduce, and dynamically rescaled on every
micro-batch for sequence-length growth or delayed optimizer-state allocation:

- ``TIER_0``: uncheckpointed layer (zero recompute, zero replay).
- ``TIER_1``: uncheckpointed layer with ``torch.autograd.graph.saved_tensors_hooks`` evicting low arithmetic-intensity
  elementwise/norm/RoPE/SwiGLU/dropout-copy intermediates while retaining high-FLOP/byte base GEMM and FlashAttention
  outputs (zero base GEMM or attention recomputation).
- ``TIER_2``: uncheckpointed attention (under ``TIER_1`` eviction) with checkpointed MLP sub-block via the layer's
  scoped ``_gradient_checkpointing_func`` (preserving EP recompute scopes).
- ``TIER_F``: full whole-layer checkpointing (zero extra VRAM; mandatory auto-fallback whenever headroom is tight).

Every forward restores all ``layer.gradient_checkpointing`` flags and checkpoint wrappers in ``finally:`` so external
inspectors, callbacks, and checkpointing re-enables always observe clean state.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

try:
    from halo.models.introspection.module_tree import (
        backbone_with_layers as _backbone_with_layers,
    )
    from halo.models.introspection.module_tree import (
        decoder_layers as _decoder_layers,
    )
    from halo.models.introspection.unwrapping import base_transformers_model as _base_transformers_model
except ImportError:  # pragma: no cover - minimal CPU hosts without PEFT
    _backbone_with_layers = None
    _decoder_layers = None
    _base_transformers_model = None

logger = logging.getLogger(__name__)

# Device budget caps: 0.85 dense matches ``halo.models.gradient_checkpointing_plan.DENSE_BUDGET_FRACTION`` while
# EP stays conservatively at 0.72 to absorb dropless routing hot-rank variance.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.72
# Hard safety floor of untouched device VRAM (prevents OOM on tight layouts such as 816B MoE on 268 GiB B300).
MIN_FREE_HEADROOM_BYTES = 12 * 1024**3
MIN_FREE_HEADROOM_FRACTION = 0.10
# Dense allocator fragmentation reserve: live H200 measurements with expandable_segments show ~0.3% steady-state
# fragmentation (0.33 GiB at 107.27 GiB reserved); reserve 1.0% plus any excess Step-2 slack beyond 10% of peak.
DENSE_FRAG_MARGIN_FRACTION = 0.01
DENSE_CACHE_ABSORB_FRACTION = 0.10
# Conservative credit on dry-run measured evictable bytes to absorb transient replay scratch and allocator rounding.
EVICTION_CREDIT_FACTOR = 0.95
# Single-GPU host-only emergency brake: if live allocated bytes exceed this fraction during forward, downgrade
# remaining layers to Tier-F immediately (leaves >15 GiB untouched on 140 GiB H200).
SINGLE_GPU_EMERGENCY_FRACTION = 0.89
# Fixed-point scale for the int64 world reduction of reserved / allocated ratio (matches gradient_checkpointing_plan).
RESERVED_RATIO_SCALE = 10**6
# Calibration runs on forward #2 after step 1 warmup and lazy optimizer state initialization.
CALIBRATION_STEP = 2

# Default Pareto work fractions per layer (used to construct the upper convex hull across Tier-F/2/1/0).
# Dense FFN (H=6656, I=19968) puts ~24% of forward work in attention+FA and ~74% in MLP; Tier-1 replay costs ~3%.
DEFAULT_DENSE_ATTN_WORK_FRAC = 0.24
DEFAULT_EP_ATTN_WORK_FRAC = 0.35
DEFAULT_TIER1_WORK_FRAC = 0.97

_ENV_VAR = "HALO_TAPE_SAC"
_CONTROLLER_ATTR = "_halo_tape_sac_controller"
_TIER_ATTR = "_halo_tape_sac_tier"

_tls = threading.local()


class LayerTier(IntEnum):
    """Per-layer selective checkpointing tier ordered from least to most recompute."""

    TIER_0 = 0  # Full uncheckpointed (0 recompute, 0 replay)
    TIER_1 = 1  # Uncheckpointed + saved_tensors_hooks eviction of <10 FLOP/B intermediates
    TIER_2 = 2  # Attention uncheckpointed (Tier-1) + MLP sub-block checkpointed
    TIER_F = 3  # Full whole-layer checkpointing (+0 extra VRAM)


@dataclass(frozen=True)
class MemoryReader:
    """Host-side allocator probes (zero CUDA sync during forward/backward; one ``mem_get_info`` at calibration)."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    total_device_bytes: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max(0, (total - free) - torch.cuda.memory_reserved())


def _cuda_total_device_bytes() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)


CUDA_MEMORY = MemoryReader(
    allocated=torch.cuda.memory_allocated,
    peak=torch.cuda.max_memory_allocated,
    reserved_peak=torch.cuda.max_memory_reserved,
    reset_peak=torch.cuda.reset_peak_memory_stats,
    non_torch=_cuda_non_torch_bytes,
    total_device_bytes=_cuda_total_device_bytes,
)


@dataclass(frozen=True)
class CalibrationReading:
    """World-reduced memory profile of one fully checkpointed (Tier-F) training step."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_t0_bytes: int
    layer_t1_bytes: int
    layer_t2_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    base_alloc_bytes: int
    cal_tokens: int
    total_device_bytes: int


@dataclass(frozen=True)
class TapeSACPlan:
    """Resolved per-layer tier assignment and predicted memory envelope."""

    tiers: tuple[LayerTier, ...]
    predicted_peak_bytes: int
    budget_bytes: int
    extra_bytes: int
    counts: tuple[int, int, int, int]  # (n_tier0, n_tier1, n_tier2, n_tierF)


def tape_sac_env_enabled() -> bool:
    """Whether ``HALO_TAPE_SAC`` permits TapeSAC (enabled by default; set ``0``/``false``/``off`` to disable)."""
    raw = os.environ.get(_ENV_VAR, "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def active_tape_sac_region() -> TapeSACRegion | None:
    """Return the innermost active :class:`TapeSACRegion` on the current thread, or ``None``."""
    stack: list[TapeSACRegion] | None = getattr(_tls, "region_stack", None)
    return stack[-1] if stack else None


def active_calibration_probe() -> _LayerCalibrationContext | None:
    """Return the active dry-run calibration context on the current thread during Step 2 recompute, or ``None``."""
    return getattr(_tls, "cal_context", None)


def active_tape_sac_controller() -> TapeSACController | None:
    """Return the active :class:`TapeSACController` on the current thread during a training forward, or ``None``."""
    return getattr(_tls, "active_controller", None)


def _tensor_storage_key(tensor: torch.Tensor) -> tuple[int, int, torch.dtype]:
    """Identify a tensor's backing storage allocation by ``(storage_data_ptr, storage_nbytes, dtype)``."""
    storage = tensor.untyped_storage()
    return (int(storage.data_ptr()), int(storage.nbytes()), tensor.dtype)


class _TensorHandle:
    """Reference to an input captured by a replay recipe: either a direct kept tensor or a chained parent recipe."""

    __slots__ = (
        "_tensor",
        "_recipe",
        "_output_idx",
        "_shape",
        "_stride",
        "_offset",
        "is_recipe",
        "is_free_to_capture",
    )

    def __init__(
        self,
        *,
        tensor: torch.Tensor | None = None,
        recipe: _ReplayRecipe | None = None,
        output_idx: int = 0,
        shape: tuple[int, ...] = (),
        stride: tuple[int, ...] = (),
        offset: int = 0,
        is_free_to_capture: bool = False,
    ) -> None:
        self._tensor = tensor
        self._recipe = recipe
        self._output_idx = output_idx
        self._shape = shape
        self._stride = stride
        self._offset = offset
        self.is_recipe = recipe is not None
        self.is_free_to_capture = is_free_to_capture or (recipe is not None)

    def mark_packed(self) -> None:
        if self._recipe is not None:
            self._recipe.mark_packed()

    def materialize(self) -> torch.Tensor:
        if self._recipe is None:
            assert self._tensor is not None
            return self._tensor
        base = self._recipe.materialize(self._output_idx)
        return _reapply_view(base, self._shape, self._stride, self._offset)


def _reapply_view(
    base: torch.Tensor,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    storage_offset: int,
) -> torch.Tensor:
    """Return a view over ``base``'s storage matching the exact ``(shape, stride, storage_offset)`` saved in forward."""
    if base.shape == shape and base.stride() == stride and base.storage_offset() == storage_offset:
        return base
    return torch.as_strided(base, shape, stride, storage_offset)


class _ReplayRecipe:
    """Lazy, refcounted replay thunk producing one or more evicted tensors during backward unpack.

    ``mark_packed()`` counts every autograd saved-tensor consumer (including transitive child recipes), so paired
    outputs (e.g. ``(mid_2d, ffn_in)`` or ``(q, k)``) compute exactly once in backward and release their cached result
    immediately after the final consumer unpacks. Repeated backward passes under ``retain_graph=True`` transparently
    re-materialize when the cache is empty.
    """

    __slots__ = (
        "_fn",
        "_deps",
        "_expected_specs",
        "_expected_uses",
        "_uses_left",
        "_cache",
    )

    def __init__(
        self,
        fn: Callable[[], torch.Tensor | tuple[torch.Tensor, ...]],
        deps: tuple[_TensorHandle, ...],
        expected_specs: tuple[tuple[tuple[int, ...], tuple[int, ...], int, int, torch.dtype], ...],
    ) -> None:
        self._fn = fn
        self._deps = deps
        self._expected_specs = expected_specs
        self._expected_uses = 0
        self._uses_left = 0
        self._cache: tuple[torch.Tensor, ...] | None = None

    def mark_packed(self) -> None:
        self._expected_uses += 1
        if self._expected_uses == 1:
            for dep in self._deps:
                dep.mark_packed()

    def materialize(self, output_idx: int) -> torch.Tensor:
        if self._cache is None:
            with torch.no_grad():
                raw = self._fn()
            outputs = raw if isinstance(raw, tuple) else (raw,)
            if len(outputs) != len(self._expected_specs):
                raise RuntimeError(
                    f"TapeSAC replay recipe returned {len(outputs)} outputs, expected {len(self._expected_specs)}."
                )
            for idx, (out, spec) in enumerate(zip(outputs, self._expected_specs, strict=True)):
                exp_shape, exp_stride, exp_offset, exp_nbytes, exp_dtype = spec
                if (
                    out.dtype != exp_dtype
                    or out.shape != exp_shape
                    or out.stride() != exp_stride
                    or out.storage_offset() != exp_offset
                    or out.untyped_storage().nbytes() != exp_nbytes
                ):
                    raise RuntimeError(
                        f"TapeSAC replay output {idx} layout mismatch: got "
                        f"(shape={tuple(out.shape)}, stride={out.stride()}, offset={out.storage_offset()}, "
                        f"nbytes={out.untyped_storage().nbytes()}, dtype={out.dtype}), expected "
                        f"(shape={exp_shape}, stride={exp_stride}, offset={exp_offset}, "
                        f"nbytes={exp_nbytes}, dtype={exp_dtype})."
                    )
            self._cache = outputs
            self._uses_left = max(self._expected_uses, 1)

        result = self._cache[output_idx]
        self._uses_left -= 1
        if self._uses_left <= 0:
            self._cache = None
        return result


class _PackedToken:
    """Lightweight placeholder returned by ``TapeSACRegion._pack`` in place of an evicted saved tensor."""

    __slots__ = ("recipe", "output_idx", "shape", "stride", "offset")

    def __init__(
        self,
        recipe: _ReplayRecipe,
        output_idx: int,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        offset: int,
    ) -> None:
        self.recipe = recipe
        self.output_idx = output_idx
        self.shape = shape
        self.stride = stride
        self.offset = offset


class TapeSACRegion:
    """Per-layer ``torch.autograd.graph.saved_tensors_hooks`` context that evicts registered low-FLOP/B intermediates.

    Zero-ABA guarantee: every registered tensor is pinned in ``_live_refs`` until ``__exit__`` (the end of this single
    layer's forward) and cleared immediately on exit, so no backing storage pointer can be recycled into an unrelated
    allocation while ``_pack`` is matching tensors, and zero extra memory survives past layer exit.

    When ``dry_run=True`` (Step 2 calibration), ``_pack`` never evicts tensors — it returns every tensor unmodified
    while accumulating the unique byte size of all registered storages that would be evicted in Tier-1.
    """

    def __init__(self, *, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.evict_enabled = not dry_run
        self._registry: dict[tuple[int, int, torch.dtype], tuple[_ReplayRecipe | None, int]] = {}
        self._kept_keys: set[tuple[int, int, torch.dtype]] = set()
        self._live_refs: list[torch.Tensor] = []
        self._evicted_storages: set[int] = set()
        self.evictable_bytes: int = 0
        self.evicted_count: int = 0
        self._hooks: torch.autograd.graph.saved_tensors_hooks | None = None

    def mark_kept(self, tensor: torch.Tensor) -> None:
        """Mark ``tensor``'s storage as already retained in VRAM (e.g. layer input residual)."""
        if tensor.numel() == 0:
            return
        self._kept_keys.add(_tensor_storage_key(tensor))
        self._live_refs.append(tensor)

    def capture(self, tensor: torch.Tensor) -> _TensorHandle:
        """Capture ``tensor`` for a downstream recipe: chains onto its registered recipe if one exists, otherwise
        captures the raw tensor directly."""
        if tensor.numel() > 0:
            key = _tensor_storage_key(tensor)
            entry = self._registry.get(key)
            if entry is not None:
                recipe, output_idx = entry
                if recipe is not None:
                    return _TensorHandle(
                        recipe=recipe,
                        output_idx=output_idx,
                        shape=tuple(tensor.shape),
                        stride=tensor.stride(),
                        offset=int(tensor.storage_offset()),
                        is_free_to_capture=True,
                    )
                # Dry-run registered tensor: still counts as evictable so single-branch LoRA dropout children are priced.
                return _TensorHandle(tensor=tensor.detach(), is_free_to_capture=True)
            if key in self._kept_keys:
                return _TensorHandle(tensor=tensor.detach(), is_free_to_capture=True)
        return _TensorHandle(tensor=tensor.detach(), is_free_to_capture=False)

    def register(
        self,
        tensor: torch.Tensor,
        fn: Callable[[], torch.Tensor] | None,
        *,
        deps: tuple[_TensorHandle, ...] = (),
    ) -> None:
        """Register a single freshly-allocated tensor as evictable via ``fn``."""
        self.register_many((tensor,), fn, deps=deps)

    def register_many(
        self,
        tensors: tuple[torch.Tensor, ...],
        fn: Callable[[], torch.Tensor | tuple[torch.Tensor, ...]] | None,
        *,
        deps: tuple[_TensorHandle, ...] = (),
    ) -> None:
        """Register one or more freshly-allocated tensors sharing one paired replay function ``fn``."""
        if not tensors:
            return
        specs: list[tuple[tuple[int, ...], tuple[int, ...], int, int, torch.dtype]] = []
        keys: list[tuple[int, int, torch.dtype]] = []
        for t in tensors:
            if t.numel() == 0 or t.storage_offset() != 0:
                return
            storage_nbytes = int(t.untyped_storage().nbytes())
            if storage_nbytes != t.numel() * t.element_size():
                return
            key = (int(t.untyped_storage().data_ptr()), storage_nbytes, t.dtype)
            # Never overwrite an already-kept storage (e.g. alias of layer input).
            if key in self._kept_keys:
                return
            keys.append(key)
            specs.append((tuple(t.shape), t.stride(), int(t.storage_offset()), storage_nbytes, t.dtype))

        recipe = None if (self.dry_run or fn is None) else _ReplayRecipe(fn, deps, tuple(specs))
        for idx, (t, key) in enumerate(zip(tensors, keys, strict=True)):
            self._registry[key] = (recipe, idx)
            self._live_refs.append(t)

    def _pack(self, tensor: torch.Tensor) -> Any:
        if tensor.numel() == 0:
            return tensor
        key = _tensor_storage_key(tensor)
        entry = self._registry.get(key)
        if entry is None:
            return tensor
        recipe, output_idx = entry
        storage_ptr = key[0]
        if storage_ptr not in self._evicted_storages:
            self._evicted_storages.add(storage_ptr)
            self.evictable_bytes += key[1]
        self.evicted_count += 1
        if self.dry_run or recipe is None:
            return tensor
        recipe.mark_packed()
        return _PackedToken(
            recipe=recipe,
            output_idx=output_idx,
            shape=tuple(tensor.shape),
            stride=tensor.stride(),
            offset=int(tensor.storage_offset()),
        )

    @staticmethod
    def _unpack(packed: Any) -> torch.Tensor:
        if isinstance(packed, _PackedToken):
            base = packed.recipe.materialize(packed.output_idx)
            return _reapply_view(base, packed.shape, packed.stride, packed.offset)
        return packed

    def is_registered(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor``'s storage is registered as evictable in this region."""
        return tensor.numel() > 0 and _tensor_storage_key(tensor) in self._registry

    def record_dry_run_saved(self, tensor: torch.Tensor) -> None:
        """Account for a registered tensor saved by autograd during ``dry_run=True`` calibration without installing
        a nested ``saved_tensors_hooks`` that would override ``torch.utils.checkpoint``'s recomputation hook."""
        if not self.dry_run or tensor.numel() == 0:
            return
        key = _tensor_storage_key(tensor)
        storage_ptr = key[0]
        if storage_ptr not in self._evicted_storages:
            self._evicted_storages.add(storage_ptr)
            self.evictable_bytes += key[1]
        self.evicted_count += 1

    def __enter__(self) -> TapeSACRegion:
        stack = getattr(_tls, "region_stack", None)
        if stack is None:
            stack = _tls.region_stack = []
        stack.append(self)
        if not self.dry_run:
            self._hooks = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
            self._hooks.__enter__()
        return self

    def end_subblock(self) -> None:
        """Release completed sub-block tensor pins and registry entries while retaining ``_kept_keys`` (e.g. layer
        residual) and already-created ``_PackedToken`` recipes. Frees Attention's evicted tensors before MLP runs."""
        self._live_refs.clear()
        self._registry.clear()
        self._evicted_storages.clear()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            if self._hooks is not None:
                self._hooks.__exit__(exc_type, exc_val, exc_tb)
                self._hooks = None
        finally:
            stack = getattr(_tls, "region_stack", None)
            if stack and stack[-1] is self:
                stack.pop()
            # Release all live tensor pins and lookup tables immediately so evicted storages free now.
            self._live_refs.clear()
            self._registry.clear()
            self._kept_keys.clear()
        return False


class _LayerCalibrationContext:
    """Thread-local probe attached to a layer's recompute during Step 2 to measure Attention vs full-layer bytes."""

    __slots__ = ("reader", "start_alloc", "region", "attn_end_alloc", "attn_evictable_bytes")

    def __init__(self, reader: MemoryReader, start_alloc: int) -> None:
        self.reader = reader
        self.start_alloc = start_alloc
        self.region = TapeSACRegion(dry_run=True)
        self.attn_end_alloc: int | None = None
        self.attn_evictable_bytes: int = 0

    def mark_attention_end(self) -> None:
        self.region.end_subblock()
        self.attn_end_alloc = self.reader.allocated()
        self.attn_evictable_bytes = self.region.evictable_bytes


def tape_sac_budget_bytes(reading: CalibrationReading, *, is_ep: bool) -> int:
    """Allocated-memory budget net of non-torch memory and allocator fragmentation, respecting both the
    ``budget_frac`` ceiling and the ``max(12 GiB, 10%)`` untouched-headroom floor."""
    budget_frac = EP_BUDGET_FRACTION if is_ep else DENSE_BUDGET_FRACTION
    min_headroom = max(MIN_FREE_HEADROOM_BYTES, int(reading.total_device_bytes * MIN_FREE_HEADROOM_FRACTION))
    device_cap = min(int(reading.total_device_bytes * budget_frac), reading.total_device_bytes - min_headroom)
    device_share = max(0, device_cap - reading.non_torch_bytes)
    if device_share == 0 or reading.peak <= 0:
        return 0
    if is_ep:
        return device_share * reading.peak // max(reading.reserved_peak, reading.peak)
    # Dense runs reuse Step-2 warmup cache blocks before growing reserved segments (live H200: 0.33 GiB steady-state
    # slack at 107.27 GiB reserved vs 2.16 GiB at 63.89 GiB Step-2); reserve 1% plus any pathological >10% slack.
    raw_slack = max(0, reading.reserved_peak - reading.peak)
    excess_slack = max(0, raw_slack - int(reading.peak * DENSE_CACHE_ABSORB_FRACTION))
    frag_margin = int(device_share * DENSE_FRAG_MARGIN_FRACTION) + excess_slack
    return max(0, device_share - frag_margin)


def world_reduce_calibration(local: CalibrationReading) -> CalibrationReading:
    """COLLECTIVE (one MAX all-reduce): combine per-rank calibration readings so every rank computes an identical plan.

    ``layer_input_bytes`` and ``total_device_bytes`` take the world MIN (via negation); peaks, layer activation deltas,
    non-torch bytes, reserved-to-allocated ratio, base allocation, and token count take the world MAX.
    """
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    reduced = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_t0_bytes,
            local.layer_t1_bytes,
            local.layer_t2_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
            local.base_alloc_bytes,
            local.cal_tokens,
            -local.total_device_bytes,
        ]
    )
    peak = reduced[0]
    world_ratio = reduced[7]
    reserved_peak = max(peak, -(-peak * world_ratio // RESERVED_RATIO_SCALE))
    return CalibrationReading(
        peak=peak,
        head_phase_peak=reduced[1],
        backward_peak=reduced[2],
        layer_t0_bytes=reduced[3],
        layer_t1_bytes=reduced[4],
        layer_t2_bytes=reduced[5],
        layer_input_bytes=-reduced[6],
        reserved_peak=reserved_peak,
        non_torch_bytes=reduced[8],
        base_alloc_bytes=reduced[9],
        cal_tokens=reduced[10],
        total_device_bytes=-reduced[11],
    )


def resolve_tape_sac_plan(
    reading: CalibrationReading,
    num_layers: int,
    *,
    is_ep: bool,
    allow_tier2: bool = True,
    attn_work_frac: float | None = None,
) -> TapeSACPlan:
    """Solve the 4-tier Pareto memory-budgeted allocation across ``num_layers`` decoder layers.

    Higher tiers (``TIER_0`` / ``TIER_1`` / ``TIER_2``) are assigned to **later** layer indices (``num_layers - 1``
    downward) and ``TIER_F`` to **earlier** indices (``0`` upward), because backward executes ``L-1 -> 0`` and frees
    uncheckpointed layer activations before any ``TIER_F`` layer allocates recompute scratch.
    """
    if num_layers <= 0:
        return TapeSACPlan(
            tiers=(), predicted_peak_bytes=reading.peak, budget_bytes=0, extra_bytes=0, counts=(0, 0, 0, 0)
        )

    budget_bytes = tape_sac_budget_bytes(reading, is_ep=is_ep)
    baseline_peak = max(reading.head_phase_peak, reading.backward_peak, reading.peak)
    extra_budget = max(0, budget_bytes - baseline_peak)

    delta_t0 = max(0, reading.layer_t0_bytes - reading.layer_input_bytes)
    delta_t1 = max(0, min(reading.layer_t1_bytes, reading.layer_t0_bytes) - reading.layer_input_bytes)
    delta_t2 = max(0, min(reading.layer_t2_bytes, reading.layer_t1_bytes) - reading.layer_input_bytes)

    if extra_budget == 0 or delta_t0 == 0:
        tiers = (LayerTier.TIER_F,) * num_layers
        return TapeSACPlan(
            tiers=tiers,
            predicted_peak_bytes=baseline_peak,
            budget_bytes=budget_bytes,
            extra_bytes=0,
            counts=(0, 0, 0, num_layers),
        )

    v_attn = (
        attn_work_frac
        if attn_work_frac is not None
        else (DEFAULT_EP_ATTN_WORK_FRAC if is_ep else DEFAULT_DENSE_ATTN_WORK_FRAC)
    )
    v_t1 = DEFAULT_TIER1_WORK_FRAC

    # Check whether Tier-2 lies strictly above the (F -> 1) chord on the (bytes, work_saved) upper convex hull.
    use_t2_first = allow_tier2 and delta_t2 > 0 and delta_t2 < delta_t1 and (v_attn * delta_t1) > (v_t1 * delta_t2)

    n0 = 0
    n1 = 0
    n2 = 0
    nf = num_layers
    rem = extra_budget

    if use_t2_first:
        # Phase 1: F -> 2 (highest work_saved per byte, e.g. wide-MoE / attention-heavy).
        move_f2 = min(nf, rem // delta_t2)
        nf -= move_f2
        n2 += move_f2
        rem -= move_f2 * delta_t2

        # Phase 2: 2 -> 1 (upgrade MLP to Tier-1 if budget remains).
        step_21 = delta_t1 - delta_t2
        if n2 > 0 and step_21 > 0:
            move_21 = min(n2, rem // step_21)
            n2 -= move_21
            n1 += move_21
            rem -= move_21 * step_21
    else:
        # Phase 1: F -> 1 (highest work_saved per byte on dense transformers: eliminates 100% of Base GEMM & FA3).
        move_f1 = min(nf, rem // delta_t1) if delta_t1 > 0 else nf
        nf -= move_f1
        n1 += move_f1
        rem -= move_f1 * delta_t1

        # Phase 2: opportunistic remainder F -> 2 when leftover budget cannot afford another full Tier-1 layer.
        if allow_tier2 and nf > 0 and delta_t2 > 0 and delta_t2 < delta_t1:
            move_f2 = min(nf, rem // delta_t2)
            nf -= move_f2
            n2 += move_f2
            rem -= move_f2 * delta_t2

    # Phase 3: once every layer is at least Tier-1 (zero whole-layer or MLP recomputes in backward), promote
    # Tier-1 -> Tier-0 with remaining headroom, crediting the backward recompute spike eliminated at nf == n2 == 0
    # (matching ``halo.models.gradient_checkpointing_plan.predict_peak``).
    step_10 = delta_t0 - delta_t1
    if n1 > 0 and nf == 0 and n2 == 0:
        zero_recompute_base = max(reading.head_phase_peak, reading.backward_peak - reading.layer_t0_bytes)
        zero_recompute_rem = max(0, budget_bytes - zero_recompute_base - n1 * delta_t1)
        if step_10 == 0:
            n0 += n1
            n1 = 0
        elif step_10 > 0:
            move_10 = min(n1, zero_recompute_rem // step_10)
            n1 -= move_10
            n0 += move_10

    extra_used = n0 * delta_t0 + n1 * delta_t1 + n2 * delta_t2
    if nf == 0 and n2 == 0:
        predicted_peak = max(
            reading.head_phase_peak + extra_used,
            reading.backward_peak + extra_used - reading.layer_t0_bytes,
            reading.peak,
        )
    else:
        predicted_peak = baseline_peak + extra_used
    # Place Tier-F on early layers (0..nf-1) and higher tiers on later layers (nf..num_layers-1).
    tiers = (LayerTier.TIER_F,) * nf + (LayerTier.TIER_2,) * n2 + (LayerTier.TIER_1,) * n1 + (LayerTier.TIER_0,) * n0
    return TapeSACPlan(
        tiers=tiers,
        predicted_peak_bytes=predicted_peak,
        budget_bytes=budget_bytes,
        extra_bytes=extra_used,
        counts=(n0, n1, n2, nf),
    )


def rescale_reading_for_step(
    reading: CalibrationReading,
    *,
    cur_tokens: int,
    cur_base_alloc: int,
) -> CalibrationReading:
    """Adjust a calibrated reading for micro-batch token-count changes or delayed base-memory growth (e.g. AdamW
    optimizer states allocated after ``gradient_accumulation_steps > 1``)."""
    token_ratio = max(0.25, cur_tokens / max(reading.cal_tokens, 1))
    cal_act_overhead = max(0, reading.peak - reading.base_alloc_bytes)
    extra_seq_overhead = int(math.ceil(max(0.0, token_ratio - 1.0) * cal_act_overhead))
    base_growth = max(0, cur_base_alloc - reading.base_alloc_bytes)
    shift = base_growth + extra_seq_overhead

    eff_peak = reading.peak + shift
    eff_head = reading.head_phase_peak + shift
    eff_bwd = reading.backward_peak + shift
    reserved_num = max(reading.reserved_peak, reading.peak)
    eff_reserved = max(eff_peak, -(-eff_peak * reserved_num // max(reading.peak, 1)))

    return CalibrationReading(
        peak=eff_peak,
        head_phase_peak=eff_head,
        backward_peak=eff_bwd,
        layer_t0_bytes=int(math.ceil(reading.layer_t0_bytes * token_ratio)),
        layer_t1_bytes=int(math.ceil(reading.layer_t1_bytes * token_ratio)),
        layer_t2_bytes=int(math.ceil(reading.layer_t2_bytes * token_ratio)),
        layer_input_bytes=int(math.ceil(reading.layer_input_bytes * token_ratio)),
        reserved_peak=eff_reserved,
        non_torch_bytes=reading.non_torch_bytes,
        base_alloc_bytes=cur_base_alloc,
        cal_tokens=cur_tokens,
        total_device_bytes=reading.total_device_bytes,
    )


def _detect_is_ep(layers: list[nn.Module]) -> bool:
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        ep_cfg = getattr(mlp, "ep_config", None)
        if ep_cfg is not None and getattr(ep_cfg, "ep_group_size", 1) > 1:
            return True
        if getattr(mlp, "ep_size", 1) > 1:
            return True
    return False


def _detect_offload_or_external_probe(layers: list[nn.Module]) -> str | None:
    """Detect activation offloading or ``StepMemoryProbe`` (``gradient_checkpointing_plan: auto``) on any layer."""
    for layer in layers:
        fn = getattr(layer, "_gradient_checkpointing_func", None)
        if fn is None:
            continue
        cur = fn
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            qual = getattr(cur, "__qualname__", "")
            if "StepMemoryProbe." in qual:
                return "StepMemoryProbe is active (gradient_checkpointing_plan: auto)"
            kw = getattr(cur, "keywords", None)
            if isinstance(kw, dict) and kw.get("context_fn") is not None:
                # Offload installs ``save_on_cpu`` via ``context_fn``.
                return "activation offload context_fn is active"
            cur = getattr(cur, "__wrapped__", None) or getattr(cur, "func", None)
    return None


def _expected_num_hidden_layers(model: nn.Module) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    n = getattr(text_cfg, "num_hidden_layers", None)
    return int(n) if isinstance(n, int) and n > 0 else None


def _extract_decoder_layers(model: nn.Module) -> list[GradientCheckpointingLayer]:
    if _backbone_with_layers is not None and _decoder_layers is not None and _base_transformers_model is not None:
        backbone = _backbone_with_layers(_base_transformers_model(model))
        raw = _decoder_layers(backbone) if backbone is not None else None
    else:
        candidate: Any = model
        seen: set[int] = set()
        raw = None
        while candidate is not None and id(candidate) not in seen:
            seen.add(id(candidate))
            for attr in ("layers", "h", "layer"):
                found = getattr(candidate, attr, None)
                if found is not None:
                    raw = found
                    break
            if raw is not None:
                break
            candidate = (
                getattr(candidate, "language_model", None)
                or getattr(candidate, "model", None)
                or getattr(candidate, "transformer", None)
                or getattr(candidate, "base_model", None)
            )
    if raw is None:
        return []
    layers = list(raw)
    return layers if layers and all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def infer_batch_tokens(
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> int:
    """Infer total tokens ``B * S`` in the current micro-batch without touching device data."""
    if input_ids is not None and input_ids.ndim >= 2:
        return int(input_ids.shape[0] * input_ids.shape[1])
    if inputs_embeds is not None and inputs_embeds.ndim >= 2:
        return int(inputs_embeds.shape[0] * inputs_embeds.shape[1])
    return 0


def layer_tape_sac_tier(layer: nn.Module) -> LayerTier:
    """Return the active :class:`LayerTier` for ``layer`` during the current forward (defaults to ``TIER_F``)."""
    return getattr(layer, _TIER_ATTR, LayerTier.TIER_F)


def can_checkpoint_subblock(layer: nn.Module, tensor_arg: torch.Tensor) -> bool:
    """Whether ``layer._gradient_checkpointing_func`` can safely checkpoint a sub-block given ``tensor_arg``."""
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if ckpt is None or not torch.is_grad_enabled():
        return False
    if tensor_arg.requires_grad:
        return True
    return _declares_non_reentrant(ckpt)


class TapeSACController:
    """Per-model stateful controller managing Step 1 warmup, Step 2 calibration, and Step 3+ Pareto tier execution."""

    def __init__(
        self,
        model: nn.Module,
        *,
        reader: MemoryReader | None = None,
        allow_tier2: bool = True,
        attn_work_frac: float | None = None,
    ) -> None:
        self._model = model
        self._reader: MemoryReader = reader if reader is not None else CUDA_MEMORY
        self._custom_reader = reader is not None
        self._allow_tier2 = allow_tier2
        self._attn_work_frac = attn_work_frac

        self._disabled_reason: str | None = None
        self._step_count: int = 0
        self._calibrated: bool = False
        self._cal_reading: CalibrationReading | None = None
        self._base_plan: TapeSACPlan | None = None
        self._is_ep: bool = False
        self._num_layers: int = 0

        # Active Step 2 calibration state (captured during Backward #2, finalized at start of Forward #3).
        self._cal_active: bool = False
        self._cal_base_alloc: int = 0
        self._cal_tokens: int = 0
        self._cal_head_phase_peak: int = 0
        self._cal_backward_peak: int = 0
        self._cal_layer_input_bytes: int = 0
        self._cal_in_recompute: bool = False
        self._cal_t0_samples: list[int] = []
        self._cal_t1_samples: list[int] = []
        self._cal_t2_samples: list[int] = []
        self._cal_probed_mlp_types: set[type] = set()

        # Single-GPU runtime emergency brake state for the current forward.
        self._active_layers: list[GradientCheckpointingLayer] = []
        self._emergency_triggered: bool = False

    @property
    def disabled_reason(self) -> str | None:
        return self._disabled_reason

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_reading(self) -> CalibrationReading | None:
        return self._cal_reading

    @property
    def base_plan(self) -> TapeSACPlan | None:
        return self._base_plan

    def _check_eligibility(self, layers: list[GradientCheckpointingLayer]) -> str | None:
        if not tape_sac_env_enabled():
            return f"{_ENV_VAR}=0"
        if torch._dynamo.is_compiling():
            return "torch.compile active"
        if not self._custom_reader and not torch.cuda.is_available():
            return "non-CUDA host"
        if not layers:
            return "no GradientCheckpointingLayer stack"
        if not all(layer.gradient_checkpointing for layer in layers):
            return "non-uniform or disabled gradient_checkpointing (respecting explicit policy)"
        expected_layers = _expected_num_hidden_layers(self._model)
        if expected_layers is not None and len(layers) != expected_layers:
            return f"pipeline stage subset ({len(layers)}/{expected_layers} layers)"
        ext_reason = _detect_offload_or_external_probe(layers)
        if ext_reason is not None:
            return ext_reason
        return None

    def _finalize_calibration(self, layers: list[GradientCheckpointingLayer]) -> None:
        """Complete Step 2 calibration at the start of Forward #3 using live full-step peaks and world consensus."""
        self._cal_active = False
        if not self._cal_t0_samples:
            # Backward never recomputed any layer (e.g. forward-only pass); retry calibration on the next grad step.
            self._step_count = CALIBRATION_STEP - 1
            return

        peak = self._reader.peak()
        reserved_peak = self._reader.reserved_peak()
        non_torch = self._reader.non_torch()
        total_bytes = self._reader.total_device_bytes()

        layer_t0 = max(self._cal_t0_samples)
        layer_t1 = max(self._cal_t1_samples) if self._cal_t1_samples else layer_t0
        layer_t2 = max(self._cal_t2_samples) if self._cal_t2_samples else layer_t1
        head_peak = self._cal_head_phase_peak if self._cal_head_phase_peak > 0 else peak
        bwd_peak = max(self._cal_backward_peak, head_peak) if self._cal_backward_peak > 0 else peak

        local_reading = CalibrationReading(
            peak=max(peak, head_peak, bwd_peak),
            head_phase_peak=head_peak,
            backward_peak=min(bwd_peak, max(peak, head_peak, bwd_peak)),
            layer_t0_bytes=layer_t0,
            layer_t1_bytes=max(self._cal_layer_input_bytes, min(layer_t1, layer_t0)),
            layer_t2_bytes=max(self._cal_layer_input_bytes, min(layer_t2, layer_t1, layer_t0)),
            layer_input_bytes=self._cal_layer_input_bytes,
            reserved_peak=max(reserved_peak, peak),
            non_torch_bytes=max(0, non_torch),
            base_alloc_bytes=self._cal_base_alloc,
            cal_tokens=max(self._cal_tokens, 1),
            total_device_bytes=total_bytes,
        )
        world_reading = world_reduce_calibration(local_reading)
        self._cal_reading = world_reading
        self._is_ep = _detect_is_ep(layers)
        self._num_layers = len(layers)
        self._base_plan = resolve_tape_sac_plan(
            world_reading,
            self._num_layers,
            is_ep=self._is_ep,
            allow_tier2=self._allow_tier2,
            attn_work_frac=self._attn_work_frac,
        )
        self._calibrated = True

        if is_global_main_process():
            n0, n1, n2, nf = self._base_plan.counts
            gib = 1024.0**3
            mib = 1024.0**2
            logger.info(
                "TapeSAC calibrated (%dL, ep=%s, tokens=%d): base_peak=%.2fGiB (res=%.2fGiB, non_torch=%.2fGiB) "
                "budget=%.2fGiB | layer T0=%.1fMiB T1=%.1fMiB T2=%.1fMiB in=%.1fMiB | "
                "plan T0=%d T1=%d T2=%d TF=%d (pred=%.2fGiB / %.1fGiB)",
                self._num_layers,
                self._is_ep,
                world_reading.cal_tokens,
                world_reading.peak / gib,
                world_reading.reserved_peak / gib,
                world_reading.non_torch_bytes / gib,
                self._base_plan.budget_bytes / gib,
                world_reading.layer_t0_bytes / mib,
                world_reading.layer_t1_bytes / mib,
                world_reading.layer_t2_bytes / mib,
                world_reading.layer_input_bytes / mib,
                n0,
                n1,
                n2,
                nf,
                self._base_plan.predicted_peak_bytes / gib,
                world_reading.total_device_bytes / gib,
            )

    def _wrap_calibration_checkpoint(self, layer: GradientCheckpointingLayer, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure_layer_call, layer, function), *args, **kwargs)

        return measuring

    def _measure_layer_call(self, layer: GradientCheckpointingLayer, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._cal_in_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._cal_layer_input_bytes = max(self._cal_layer_input_bytes, int(args[0].untyped_storage().nbytes()))
            return function(*args, **kwargs)

        if not self._cal_in_recompute:
            self._cal_head_phase_peak = max(self._cal_head_phase_peak, self._reader.peak())
            self._cal_in_recompute = True

        mlp_type = type(getattr(layer, "mlp", None))
        run_dry_probe = mlp_type not in self._cal_probed_mlp_types
        if run_dry_probe:
            self._cal_probed_mlp_types.add(mlp_type)

        start = self._reader.allocated()
        if run_dry_probe:
            probe_ctx = _LayerCalibrationContext(self._reader, start)
            prev_ctx = getattr(_tls, "cal_context", None)
            _tls.cal_context = probe_ctx
            try:
                output = function(*args, **kwargs)
            finally:
                _tls.cal_context = prev_ctx
            t0 = max(0, self._reader.allocated() - start)
            evict_t1 = int(EVICTION_CREDIT_FACTOR * probe_ctx.region.evictable_bytes)
            t1 = max(self._cal_layer_input_bytes, t0 - evict_t1)
            if probe_ctx.attn_end_alloc is not None:
                attn_raw = max(0, probe_ctx.attn_end_alloc - start)
                attn_evict = int(EVICTION_CREDIT_FACTOR * probe_ctx.attn_evictable_bytes)
                t2 = max(self._cal_layer_input_bytes, attn_raw - attn_evict + self._cal_layer_input_bytes)
            else:
                t2 = t1
            self._cal_t0_samples.append(t0)
            self._cal_t1_samples.append(t1)
            self._cal_t2_samples.append(min(t2, t1))
        else:
            output = function(*args, **kwargs)
            t0 = max(0, self._reader.allocated() - start)
            self._cal_t0_samples.append(t0)

        self._cal_backward_peak = max(self._cal_backward_peak, self._reader.peak())
        return output

    def maybe_trigger_emergency_brake(self, current_layer: nn.Module) -> LayerTier:
        """Single-GPU host-only OOM guard: if live allocated VRAM crosses ``SINGLE_GPU_EMERGENCY_FRACTION``,
        immediately force all subsequent layers in this forward to Tier-F and downgrade the current layer."""
        cur_tier = layer_tape_sac_tier(current_layer)
        if is_multi_rank_run() or cur_tier == LayerTier.TIER_F or self._cal_reading is None:
            return cur_tier
        limit = int(self._cal_reading.total_device_bytes * SINGLE_GPU_EMERGENCY_FRACTION)
        if self._reader.allocated() <= limit:
            return cur_tier

        self._emergency_triggered = True
        found = False
        for layer in self._active_layers:
            if layer is current_layer:
                found = True
                continue
            if found:
                layer.gradient_checkpointing = True
                setattr(layer, _TIER_ATTR, LayerTier.TIER_F)
        # Downgrade current layer: Tier-0 -> Tier-1 (or Tier-2 if allowed), Tier-1 -> Tier-2.
        if self._allow_tier2 and cur_tier in (LayerTier.TIER_0, LayerTier.TIER_1):
            setattr(current_layer, _TIER_ATTR, LayerTier.TIER_2)
            return LayerTier.TIER_2
        if cur_tier == LayerTier.TIER_0:
            setattr(current_layer, _TIER_ATTR, LayerTier.TIER_1)
            return LayerTier.TIER_1
        return cur_tier

    @contextlib.contextmanager
    def step_context(
        self,
        *,
        tokens: int,
        is_multimodal: bool = False,
    ) -> Iterator[TapeSACPlan | None]:
        """Configure per-layer TapeSAC tiers for one training forward and unconditionally restore all flags on exit."""
        if not self._model.training or not torch.is_grad_enabled() or self._disabled_reason is not None:
            yield None
            return

        layers = _extract_decoder_layers(self._model)
        ineligible = self._check_eligibility(layers)
        if ineligible is not None:
            # Permanent opt-out for static reasons; per-call dynamic disable for non-uniform flags or compile.
            if ineligible.startswith(_ENV_VAR) or "pipeline" in ineligible or "StepMemoryProbe" in ineligible:
                self._disabled_reason = ineligible
            yield None
            return

        # If Step 2 calibration ran on the previous step, finalize it now (after Backward #2 and Optimizer Step #2).
        if self._cal_active:
            self._finalize_calibration(layers)

        if not self._calibrated:
            if is_multi_rank_run():
                if rank_max([int(is_multimodal)])[0] != 0:
                    yield None
                    return
            elif is_multimodal:
                yield None
                return

            self._step_count += 1
            # Step 1: Tier-F warmup (lazy optimizer init and allocator stabilization).
            if self._step_count < CALIBRATION_STEP:
                yield None
                return

            # Step 2 (or retry if Step 2 had no backward): live Tier-F calibration with early-stop off.
            self._cal_active = True
            self._cal_base_alloc = self._reader.allocated()
            self._cal_tokens = max(tokens, 1)
            self._cal_head_phase_peak = 0
            self._cal_backward_peak = 0
            self._cal_layer_input_bytes = 0
            self._cal_in_recompute = False
            self._cal_t0_samples.clear()
            self._cal_t1_samples.clear()
            self._cal_t2_samples.clear()
            self._cal_probed_mlp_types.clear()
            self._reader.reset_peak()

            orig_ckpts = {layer: layer._gradient_checkpointing_func for layer in layers}
            for layer, orig in orig_ckpts.items():
                layer._gradient_checkpointing_func = self._wrap_calibration_checkpoint(layer, orig)
            try:
                with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                    yield None
            finally:
                for layer, orig in orig_ckpts.items():
                    layer._gradient_checkpointing_func = orig
            return

        # Step 3+: execute Pareto tier plan (with one single world-uniform collective for tokens/alloc/multimodal).
        self._step_count += 1
        assert self._cal_reading is not None and self._base_plan is not None
        cur_tokens = max(tokens, 1)
        cur_base_alloc = self._reader.allocated()
        if is_multi_rank_run():
            world_tokens, world_base_alloc, world_mm = rank_max([cur_tokens, cur_base_alloc, int(is_multimodal)])
            if world_mm != 0:
                yield None
                return
        else:
            if is_multimodal:
                yield None
                return
            world_tokens, world_base_alloc = cur_tokens, cur_base_alloc

        if world_tokens == self._cal_reading.cal_tokens and world_base_alloc <= self._cal_reading.base_alloc_bytes:
            step_plan = self._base_plan
        else:
            eff_reading = rescale_reading_for_step(
                self._cal_reading,
                cur_tokens=world_tokens,
                cur_base_alloc=world_base_alloc,
            )
            step_plan = resolve_tape_sac_plan(
                eff_reading,
                len(layers),
                is_ep=self._is_ep,
                allow_tier2=self._allow_tier2,
                attn_work_frac=self._attn_work_frac,
            )

        # Fast exit when the plan keeps every layer on Tier-F (e.g. tight 816B B300 or batch=max): zero mutation!
        if step_plan.counts[3] == len(layers):
            yield step_plan
            return

        orig_flags = [layer.gradient_checkpointing for layer in layers]
        self._active_layers = layers
        self._emergency_triggered = False
        prev_ctrl = getattr(_tls, "active_controller", None)
        _tls.active_controller = self
        try:
            for layer, tier in zip(layers, step_plan.tiers, strict=True):
                setattr(layer, _TIER_ATTR, tier)
                # Tier-0/1/2 bypass outer whole-layer checkpointing; Tier-2 checkpoints its MLP sub-block internally.
                layer.gradient_checkpointing = tier == LayerTier.TIER_F
            yield step_plan
        finally:
            _tls.active_controller = prev_ctrl
            self._active_layers = []
            for layer, orig_flag in zip(layers, orig_flags, strict=True):
                layer.gradient_checkpointing = orig_flag
                setattr(layer, _TIER_ATTR, LayerTier.TIER_F)


def get_tape_sac_controller(
    model: nn.Module,
    *,
    reader: MemoryReader | None = None,
    allow_tier2: bool = True,
    attn_work_frac: float | None = None,
) -> TapeSACController:
    """Return (or lazily attach) the :class:`TapeSACController` for ``model``."""
    ctrl = getattr(model, _CONTROLLER_ATTR, None)
    if isinstance(ctrl, TapeSACController):
        return ctrl
    ctrl = TapeSACController(model, reader=reader, allow_tier2=allow_tier2, attn_work_frac=attn_work_frac)
    setattr(model, _CONTROLLER_ATTR, ctrl)
    return ctrl
