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
import torch.nn as nn
import torch.utils.checkpoint
from accelerate.state import GradientState

from halo.env import env_str
from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Four-tier Pareto policy ladder (ascending recompute, descending activation VRAM).
TIER_0 = 0  # Uncheckpointed, zero hook overhead, GDN save_h=True
TIER_1 = 1  # Outer uncheckpointed + TapeSACRegion cheap-op saved_tensors_hooks eviction
TIER_2 = 2  # Token mixer uncheckpointed; MLP/MoE sub-block checkpointed via scoped _gradient_checkpointing_func
TIER_F = 3  # Full stock whole-layer GradientCheckpointingLayer checkpointing (0 extra bytes)

# Additive-fragmentation VRAM ceilings plus an absolute headroom floor.
DENSE_BUDGET_FRACTION = 0.86
EP_BUDGET_FRACTION = 0.84
MIN_HEADROOM_BYTES = 10 * (1 << 30)  # 10 GiB
MIN_HEADROOM_FRACTION = 0.09
MAX_FRAG_OVERHEAD_FRACTION = 0.18
EXTRA_SAFETY_MARGIN = 1.12
EMERGENCY_ALLOC_FRACTION = 0.88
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
_all_reduce_max: Callable[[torch.Tensor], None] | None = None


def register_tape_sac_all_reduce_max(reduce: Callable[[torch.Tensor], None]) -> None:
    """Supply the in-place world MAX collective used by distributed calibration."""
    global _all_reduce_max
    _all_reduce_max = reduce


def _require_all_reduce_max() -> Callable[[torch.Tensor], None]:
    if _all_reduce_max is None:
        raise RuntimeError("TapeSAC requires register_tape_sac_all_reduce_max before multi-rank training.")
    return _all_reduce_max


def _env_disabled() -> bool:
    raw = env_str("HALO_TAPE_SAC", "1").strip().lower()
    return raw in {"0", "false", "off", "no"}


def _env_offload_enabled() -> bool:
    raw = env_str("HALO_TAPESAC_OFFLOAD", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


_HOST_OFFLOAD_RAM_FRACTION = 0.25
_MAX_HOST_OFFLOAD_BYTES_PER_RANK = 32 * (1 << 30)  # 32 GiB hard cap per rank.


def _read_host_mem_available_bytes() -> int:
    """Read Linux ``/proc/meminfo`` ``MemAvailable`` in bytes (returns 0 safely off Linux or on read failure)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return 0
    return 0


def compute_host_offload_cap_bytes(mem_available_bytes: int | None = None, local_world_size: int | None = None) -> int:
    """Per-rank pinned host offload budget: ``min(25% * MemAvailable / local_world_size, 32 GiB)``."""
    if not _env_offload_enabled():
        return 0
    avail = _read_host_mem_available_bytes() if mem_available_bytes is None else int(mem_available_bytes)
    if avail <= 0:
        return 0
    if local_world_size is None:
        try:
            local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
        except ValueError:
            local_world = 1
    else:
        local_world = max(1, int(local_world_size))
    per_rank = int(avail * _HOST_OFFLOAD_RAM_FRACTION) // local_world
    return min(per_rank, _MAX_HOST_OFFLOAD_BYTES_PER_RANK)


def _env_budget_fraction() -> float | None:
    raw = env_str("HALO_TAPE_SAC_BUDGET_FRAC", "").strip()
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
    host_offload_cap_bytes: int = 0


@dataclass(frozen=True)
class TapeSACPlan:
    """Per-call tier assignment and GDN state-save/offload flags from the Pareto knapsack."""

    tiers: tuple[int, ...]
    save_gdn_h: tuple[bool, ...]
    predicted_peak: int
    budget_alloc: int
    extra_bytes: int
    offload_gdn_h: tuple[bool, ...] = ()


class _OffloadedGdnHHandle:
    """Lightweight handle for one GDN layer's chunk-state ``h`` offloaded to the pre-allocated pinned host slab."""

    __slots__ = (
        "layer_idx",
        "ring_slot",
        "host_view",
        "shape",
        "dtype",
        "device",
        "nbytes",
        "d2h_done_evt",
        "h2d_done_evt",
        "gpu_view",
        "prev_layer_idx",
        "prefetched",
        "unpacked",
        "__weakref__",
    )

    def __init__(
        self,
        *,
        layer_idx: int,
        ring_slot: int,
        host_view: torch.Tensor,
        shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        nbytes: int,
        d2h_done_evt,
        prev_layer_idx: int | None,
    ) -> None:
        self.layer_idx = layer_idx
        self.ring_slot = ring_slot
        self.host_view = host_view
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.nbytes = nbytes
        self.d2h_done_evt = d2h_done_evt
        self.h2d_done_evt = None
        self.gpu_view: torch.Tensor | None = None
        self.prev_layer_idx = prev_layer_idx
        self.prefetched = False
        self.unpacked = False


class _PinnedGdnOffloadPool:
    """Bounded pre-allocated pinned-host slab + 2-slot GPU staging ring + 1-layer-ahead async DMA prefetch pool for
    GDN ``saved_h`` tensors. Allocates ONE flat pinned ``uint8`` slab (never calling ``pin_memory()`` inside steps)
    and synchronizes strictly via non-blocking ``cudaEvent``s on dedicated ``_d2h_stream`` / ``_h2d_stream``."""

    def __init__(self, *, max_host_bytes: int, allow_cpu_for_test: bool = False) -> None:
        self._max_host_bytes = max(0, int(max_host_bytes))
        self._allow_cpu_for_test = allow_cpu_for_test
        self._host_slab: torch.Tensor | None = None
        self._d2h_stream = None
        self._h2d_stream = None
        self._gpu_ring: list[torch.Tensor | None] = [None, None]
        self._ring_free_evts: list[object | None] = [None, None]
        # WeakValueDictionary tracks handles strictly for the lifetime of autograd ctx.offload_handle:
        # if a forward output is discarded without calling backward(), handles GC cleanly with zero leak,
        # and unlike weakref.finalize(output_tensor) it NEVER fires prematurely after compacted CE drops hidden_states!
        self._step_handles: weakref.WeakValueDictionary[int, _OffloadedGdnHHandle] = weakref.WeakValueDictionary()
        self._step_order: list[int] = []
        self._step_cursor_bytes: int = 0
        self._step_busy: bool = False
        self._step_gen: int = 0

    def _ensure_streams(self, device: torch.device) -> None:
        if device.type == "cuda" and self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._h2d_stream = torch.cuda.Stream(device=device)

    def _ensure_host_slab(self, needed_bytes: int, device: torch.device) -> bool:
        if needed_bytes <= 0 or needed_bytes > self._max_host_bytes:
            return False
        if self._host_slab is not None and self._host_slab.numel() >= needed_bytes:
            return True
        if self._step_handles:
            # Never reallocate while an older handle holds a slice of the slab.
            return False
        alloc_bytes = min(self._max_host_bytes, needed_bytes)
        use_pin = device.type == "cuda" and torch.cuda.is_available() and not self._allow_cpu_for_test
        try:
            self._host_slab = torch.empty((alloc_bytes,), dtype=torch.uint8, pin_memory=use_pin)
            return True
        except Exception:
            self._host_slab = None
            return False

    def _ensure_ring_slot(self, slot: int, nbytes: int, device: torch.device) -> torch.Tensor:
        buf = self._gpu_ring[slot]
        if buf is None or buf.device != device or buf.numel() < nbytes:
            buf = torch.empty((nbytes,), device=device, dtype=torch.uint8)
            self._gpu_ring[slot] = buf
            self._ring_free_evts[slot] = None
        return buf

    def begin_step(self, expected_total_bytes: int, device: torch.device) -> bool:
        """Prepare the slab for a new forward pass; returns False if an earlier forward's handles are still live."""
        if self._step_handles:
            self._step_busy = True
            return False
        self._step_busy = False
        self._step_gen += 1
        self._step_order.clear()
        self._step_cursor_bytes = 0
        if expected_total_bytes > 0:
            return self._ensure_host_slab(expected_total_bytes, device)
        return self._host_slab is not None

    def _clear_if_gen(self, gen: int) -> None:
        if self._step_gen == gen:
            self.clear_step()

    def attach_output_guard(self, output_tensor: torch.Tensor | None) -> None:
        """Arm 1-layer-ahead backward prefetch of the final offloaded GDN layer via a grad_fn backward hook."""
        if output_tensor is None or not output_tensor.requires_grad:
            return
        gen = self._step_gen
        prefetched = [False]

        def _prefetch_last_on_bwd(_grad: torch.Tensor):
            if not prefetched[0] and self._step_gen == gen:
                prefetched[0] = True
                self.prefetch_last()
            return _grad

        output_tensor.register_hook(_prefetch_last_on_bwd)

    def pack_gdn_h(self, layer_idx: int, h_tensor: torch.Tensor) -> _OffloadedGdnHHandle | None:
        """Launch async D2H copy of ``h_tensor`` into the pre-allocated pinned slab and return its handle."""
        if self._step_busy or self._host_slab is None:
            return None
        h_c = h_tensor if h_tensor.is_contiguous() else h_tensor.contiguous()
        nbytes = int(h_c.numel() * h_c.element_size())
        if nbytes <= 0:
            return None
        # Align each slice to 256 bytes for optimal PCIe DMA burst alignment.
        aligned_off = ((self._step_cursor_bytes + 255) // 256) * 256
        if aligned_off + nbytes > self._host_slab.numel():
            return None

        host_slice_u8 = self._host_slab[aligned_off : aligned_off + nbytes]
        host_view = host_slice_u8.view(h_c.dtype).view(h_c.shape)
        self._step_cursor_bytes = aligned_off + nbytes

        device = h_c.device
        d2h_done_evt = None
        if device.type == "cuda" and not self._allow_cpu_for_test:
            self._ensure_streams(device)
            compute_stream = torch.cuda.current_stream(device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(compute_stream)
            self._d2h_stream.wait_event(ready_evt)
            with torch.cuda.stream(self._d2h_stream):
                host_view.copy_(h_c, non_blocking=True)
            d2h_done_evt = torch.cuda.Event()
            d2h_done_evt.record(self._d2h_stream)
            h_c.record_stream(self._d2h_stream)
        else:
            host_view.copy_(h_c)

        prev_idx = self._step_order[-1] if self._step_order else None
        ring_slot = len(self._step_order) & 1
        handle = _OffloadedGdnHHandle(
            layer_idx=layer_idx,
            ring_slot=ring_slot,
            host_view=host_view,
            shape=h_c.shape,
            dtype=h_c.dtype,
            device=device,
            nbytes=nbytes,
            d2h_done_evt=d2h_done_evt,
            prev_layer_idx=prev_idx,
        )
        self._step_handles[layer_idx] = handle
        self._step_order.append(layer_idx)
        return handle

    def _prefetch_handle(self, handle: _OffloadedGdnHHandle) -> None:
        """Issue non-blocking H2D copy for ``handle`` directly into its 2-slot GPU staging ring slot."""
        if handle.prefetched or handle.unpacked:
            return
        handle.prefetched = True
        slot = handle.ring_slot
        buf_u8 = self._ensure_ring_slot(slot, handle.nbytes, handle.device)
        gpu_view = buf_u8[: handle.nbytes].view(handle.dtype).view(handle.shape)
        if handle.device.type == "cuda" and not self._allow_cpu_for_test:
            self._ensure_streams(handle.device)
            if handle.d2h_done_evt is not None:
                self._h2d_stream.wait_event(handle.d2h_done_evt)
            free_evt = self._ring_free_evts[slot]
            if free_evt is not None:
                self._h2d_stream.wait_event(free_evt)
            with torch.cuda.stream(self._h2d_stream):
                gpu_view.copy_(handle.host_view, non_blocking=True)
            h2d_evt = torch.cuda.Event()
            h2d_evt.record(self._h2d_stream)
            handle.h2d_done_evt = h2d_evt
        else:
            gpu_view.copy_(handle.host_view)
        handle.gpu_view = gpu_view

    def prefetch_layer(self, layer_idx: int | None) -> None:
        """Issue non-blocking H2D copy for ``layer_idx`` into its 2-slot GPU staging ring slot."""
        if layer_idx is None:
            return
        handle = self._step_handles.get(layer_idx)
        if handle is not None:
            self._prefetch_handle(handle)

    def prefetch_last(self) -> None:
        """Prefetch the last offloaded GDN layer upon backbone backward entry (hides H2D behind final norm/attn)."""
        if self._step_order:
            self.prefetch_layer(self._step_order[-1])

    def unpack_gdn_h(self, handle: _OffloadedGdnHHandle) -> tuple[torch.Tensor, Callable[[], None]]:
        """Await H2D completion for ``handle``, kick off 1-layer-ahead prefetch for ``handle.prev_layer_idx``,
        and return ``(h_gpu, release_slot_fn)``. Always recovers via direct H2D copy if not pre-staged."""
        if handle.gpu_view is None:
            self._prefetch_handle(handle)
        if handle.device.type == "cuda" and not self._allow_cpu_for_test:
            compute_stream = torch.cuda.current_stream(handle.device)
            if handle.h2d_done_evt is not None:
                compute_stream.wait_event(handle.h2d_done_evt)
            elif handle.d2h_done_evt is not None:
                compute_stream.wait_event(handle.d2h_done_evt)
        # Immediately overlap next-earlier GDN layer's H2D copy into the opposite ring slot!
        if handle.prev_layer_idx is not None:
            self.prefetch_layer(handle.prev_layer_idx)

        handle.unpacked = True
        if self._step_handles.get(handle.layer_idx) is handle:
            self._step_handles.pop(handle.layer_idx, None)
        if not self._step_handles:
            self._step_order.clear()
            self._step_cursor_bytes = 0

        gpu_view = handle.gpu_view
        handle.gpu_view = None
        if gpu_view is None:
            # Crash-proof fallback if a handle was already unpacked or bypassed the ring.
            fallback = handle.host_view.to(device=handle.device, dtype=handle.dtype)
            return fallback, (lambda: None)

        slot = handle.ring_slot
        device = handle.device
        released = [False]

        def _release_slot() -> None:
            if released[0]:
                return
            released[0] = True
            if device.type == "cuda" and not self._allow_cpu_for_test:
                evt = torch.cuda.Event()
                evt.record(torch.cuda.current_stream(device))
                self._ring_free_evts[slot] = evt

        return gpu_view, _release_slot

    def clear_step(self) -> None:
        self._step_handles.clear()
        self._step_order.clear()
        self._step_cursor_bytes = 0
        self._step_busy = False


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


def current_layer_sac_offload() -> tuple[bool, _PinnedGdnOffloadPool | None, int]:
    """``(offload_gdn_h, offload_pool, layer_idx)`` for the currently executing decoder layer on this thread."""
    off = getattr(_local, "layer_offload", None)
    return off if off is not None else (False, None, -1)


@contextlib.contextmanager
def _layer_sac_context(
    tier: int,
    save_gdn_h: bool,
    *,
    offload_gdn_h: bool = False,
    offload_pool: _PinnedGdnOffloadPool | None = None,
    layer_idx: int = -1,
):
    prev = getattr(_local, "layer_state", None)
    prev_off = getattr(_local, "layer_offload", None)
    _local.layer_state = (tier, save_gdn_h)
    _local.layer_offload = (offload_gdn_h, offload_pool, layer_idx)
    try:
        yield
    finally:
        _local.layer_state = prev
        _local.layer_offload = prev_off


def compute_budget_alloc_bytes(
    snapshot: CalibrationSnapshot,
    *,
    is_ep: bool,
    budget_fraction_override: float | None = None,
) -> int:
    """Safe allocator-byte ceiling net of non-torch memory, additive fragmentation overhead, and headroom floor."""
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
    usable_reserved = max(0, max_device_share - max(0, snapshot.non_torch_bytes))
    base_peak = max(snapshot.peak, snapshot.head_phase_peak, snapshot.backward_peak, 1)
    reserved_peak = max(snapshot.reserved_peak, base_peak)
    frag_overhead = min(max(0, reserved_peak - base_peak), int(total * MAX_FRAG_OVERHEAD_FRACTION))
    return max(0, usable_reserved - frag_overhead)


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
    base_active_peak = max(snapshot.peak, snapshot.head_phase_peak, snapshot.backward_peak)
    if num_calls == 0 or base_active_peak >= budget_alloc:
        return TapeSACPlan(
            tiers=(TIER_F,) * num_calls,
            save_gdn_h=(False,) * num_calls,
            predicted_peak=max(snapshot.peak, base_active_peak),
            budget_alloc=budget_alloc,
            extra_bytes=0,
            offload_gdn_h=(False,) * num_calls,
        )

    avail_raw = budget_alloc - base_active_peak
    # Apply conservative 1.12x safety cushion to extra activation budget.
    avail_extra = int(avail_raw / EXTRA_SAFETY_MARGIN)
    scale = max(float(token_scale), 1.0)
    # Extra quadratic slack when a dynamic micro-batch is longer than calibration.
    attn_extra_scale = scale * scale if scale > 1.0 else 1.0

    def _run_knapsack(
        budget_extra: int,
        *,
        offload_gdn_free: bool,
        host_cap_bytes: int,
    ) -> tuple[tuple[int, ...], tuple[bool, ...], tuple[bool, ...], int, float]:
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
            can_offload_layer = offload_gdn_free and kind == KIND_GDN and h_bytes > 0

            steps: list[tuple[int, bool, int, float]] = [(TIER_F, False, 0, 0.0)]
            can_t2 = allow_tier_2[idx] if allow_tier_2 is not None else True
            if can_t2:
                c2 = int(scaled_net * _TIER_2_MIXER_SHARE.get(kind, 0.45))
                g2 = _TIER_2_GAIN.get(kind, 1.0)
                steps.append((TIER_2, False, c2, g2))
            c1 = int(scaled_net * _TIER_1_RETAIN_SHARE.get(kind, 0.78))
            g1 = _TIER_1_GAIN.get(kind, 1.7)
            if c1 < steps[-1][2]:
                c1 = steps[-1][2]
            steps.append((TIER_1, False, c1, g1))
            save_h_in_hbm = h_bytes > 0 and not can_offload_layer
            c0 = scaled_net + (h_bytes if save_h_in_hbm else 0)
            g0 = g1 + (_TIER_0_EXTRA_GAIN_WITH_H if save_h_in_hbm else _TIER_0_EXTRA_GAIN_NO_H)
            if c0 < steps[-1][2]:
                c0 = steps[-1][2]
            steps.append((TIER_0, save_h_in_hbm, c0, g0))
            ladders.append(steps)

        cur_pos = [0] * num_calls
        used = 0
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
                for nxt in range(pos + 1, len(ladder)):
                    _, _, nxt_c, nxt_g = ladder[nxt]
                    dc = nxt_c - cur_c
                    dg = nxt_g - cur_g
                    if dg <= 0.0 or used + dc > budget_extra:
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
            used += best_delta_cost

        tiers_r = tuple(ladders[i][cur_pos[i]][0] for i in range(num_calls))
        save_h_r = [ladders[i][cur_pos[i]][1] for i in range(num_calls)]
        offload_r = [False] * num_calls
        total_gain = sum(ladders[i][cur_pos[i]][3] for i in range(num_calls))

        if offload_gdn_free and host_cap_bytes > 0:
            used_host = 0
            for i in range(num_calls):
                if layer_kinds[i] != KIND_GDN or tiers_r[i] == TIER_F or save_h_r[i]:
                    continue
                h_b = int(gdn_h_bytes[i] * scale) if i < len(gdn_h_bytes) else 0
                if h_b <= 0:
                    continue
                aligned_h = ((h_b + 255) // 256) * 256
                if used_host + aligned_h <= host_cap_bytes:
                    save_h_r[i] = True
                    offload_r[i] = True
                    used_host += aligned_h
                    # TIER_0 already counted _TIER_0_EXTRA_GAIN_NO_H; never double-count gain over GPU-resident
                    # save_h, and subtract a tiny PCIe tie-break penalty so GPU-resident save_h always wins when
                    # HBM has room.
                    delta_gain = (
                        (_TIER_0_EXTRA_GAIN_WITH_H - _TIER_0_EXTRA_GAIN_NO_H)
                        if tiers_r[i] == TIER_0
                        else _TIER_0_EXTRA_GAIN_WITH_H
                    )
                    total_gain += delta_gain - 1e-3

        return tiers_r, tuple(save_h_r), tuple(offload_r), used, total_gain

    # Plan A: pure HBM knapsack (zero PCIe traffic when everything fits HBM).
    tiers, save_h_flags, offload_h_flags, used_bytes, best_gain = _run_knapsack(
        avail_extra, offload_gdn_free=False, host_cap_bytes=0
    )

    # Plan B: reserve one shared 2-slot GPU staging ring and offload only GDN saved_h states that do not fit HBM.
    # Adopted strictly when it yields higher total recompute gain (e.g. tight 8k/16k/32k/max EP8 regimes), and any
    # leftover GPU slack promotes offloaded layers back to GPU-resident HBM so PCIe traffic is strictly minimal.
    host_cap = snapshot.host_offload_cap_bytes if _env_offload_enabled() else 0
    gdn_h_sizes = [
        int(gdn_h_bytes[i] * scale)
        for i in range(num_calls)
        if layer_kinds[i] == KIND_GDN and i < len(gdn_h_bytes) and gdn_h_bytes[i] > 0
    ]
    all_t0_with_h = all(t == TIER_0 for t in tiers) and all(
        save_h_flags[i]
        for i in range(num_calls)
        if layer_kinds[i] == KIND_GDN and i < len(gdn_h_bytes) and gdn_h_bytes[i] > 0
    )
    if host_cap > 0 and gdn_h_sizes and not all_t0_with_h:
        ring_bytes = 2 * max(gdn_h_sizes)
        if avail_extra >= ring_bytes:
            t_b, sh_b, off_b, used_b, gain_b = _run_knapsack(
                avail_extra - ring_bytes, offload_gdn_free=True, host_cap_bytes=host_cap
            )
            if any(off_b) and gain_b > best_gain + 1e-6:
                off_b_list = list(off_b)
                slack = max(0, (avail_extra - ring_bytes) - used_b)
                for i in range(num_calls):
                    if not off_b_list[i]:
                        continue
                    h_b = int(gdn_h_bytes[i] * scale) if i < len(gdn_h_bytes) else 0
                    if 0 < h_b <= slack:
                        off_b_list[i] = False
                        used_b += h_b
                        slack -= h_b
                if any(off_b_list):
                    tiers = t_b
                    save_h_flags = sh_b
                    offload_h_flags = tuple(off_b_list)
                    used_bytes = used_b + ring_bytes
                else:
                    tiers = t_b
                    save_h_flags = sh_b
                    offload_h_flags = (False,) * num_calls
                    used_bytes = used_b

    padded_extra = int(used_bytes * EXTRA_SAFETY_MARGIN)
    predicted_peak = max(snapshot.peak, base_active_peak + padded_extra)
    return TapeSACPlan(
        tiers=tiers,
        save_gdn_h=save_h_flags,
        predicted_peak=predicted_peak,
        budget_alloc=budget_alloc,
        extra_bytes=padded_extra,
        offload_gdn_h=offload_h_flags,
    )


def _world_consensus_snapshot(
    local: CalibrationSnapshot,
    *,
    max_tokens_seen: int,
    min_tokens_seen: int,
    device: torch.device,
) -> CalibrationSnapshot:
    """One world-uniform ``all_reduce(MAX)`` across all ranks so FSDP2/EP ranks pick an identical plan."""
    if not is_multi_rank_run():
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
            host_offload_cap_bytes=local.host_offload_cap_bytes,
        )

    local_base = max(local.peak, local.head_phase_peak, local.backward_peak, 1)
    local_frag = max(0, local.reserved_peak - local_base)
    vec = torch.tensor(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local_frag,
            local.non_torch_bytes,
            -local.total_device_bytes,
            -local.layer_input_bytes,
            local.recompute_bytes_by_kind.get(KIND_GDN, 0),
            local.recompute_bytes_by_kind.get(KIND_FULL_ATTN, 0),
            local.recompute_bytes_by_kind.get(KIND_DENSE, 0),
            max_tokens_seen,
            -min_tokens_seen,
            -local.host_offload_cap_bytes,
        ],
        dtype=torch.int64,
        device=device,
    )
    _require_all_reduce_max()(vec)
    vals = [int(v) for v in vec.tolist()]
    w_peak = vals[0]
    w_head = vals[1]
    w_bwd = vals[2]
    w_frag = vals[3]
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
    w_host_cap = -vals[12]
    w_base = max(w_peak, w_head, w_bwd)
    w_reserved = w_base + max(0, w_frag)
    return CalibrationSnapshot(
        peak=w_peak,
        head_phase_peak=w_head,
        backward_peak=w_bwd,
        reserved_peak=max(w_reserved, w_base),
        non_torch_bytes=w_non_torch,
        total_device_bytes=w_total,
        layer_input_bytes=w_input,
        recompute_bytes_by_kind=w_recomp,
        cal_tokens=w_max_tok,
        variable_seqlen=(w_max_tok != w_min_tok),
        host_offload_cap_bytes=max(0, w_host_cap),
    )


class TapeSACController:
    """Per-backbone stateful controller managing 2-step calibration, world consensus, and per-layer tier execution."""

    def __init__(
        self,
        *,
        reader: MemoryReader = CUDA_MEMORY_READER,
        budget_fraction_override: float | None = None,
        host_offload_cap_override: int | None = None,
        allow_cpu_for_test: bool = False,
    ) -> None:
        self._reader = reader
        self._budget_fraction_override = (
            budget_fraction_override if budget_fraction_override is not None else _env_budget_fraction()
        )
        self._host_offload_cap_override = host_offload_cap_override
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
        self._probe_reserved_peak: int = 0
        self._probe_min_input_bytes: int | None = None
        self._probe_recomp_by_kind: dict[str, int] = dict.fromkeys(_ALL_KINDS, 0)
        self._max_tokens_seen: int = 0
        self._min_tokens_seen: int = 0
        self._cal_batch_size: int = 1
        self._cal_seq_len: int = 1
        self._variable_seqlen: bool = False
        self._active_layer_specs: dict[int, tuple[int, int, bool, bool]] = {}
        self._active_layers_ref: Sequence[nn.Module] = ()
        self._active_saved_flags: list[bool] = []
        self._active_emergency_limit: int = 0
        self._offload_pool: _PinnedGdnOffloadPool | None = None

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
        self._probe_reserved_peak = 0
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
            self._probe_reserved_peak = max(self._probe_reserved_peak, self._reader.reserved_peak())
            self._probe_in_bwd = True
        start = self._reader.allocated()
        out = function(*args, **kwargs)
        delta = max(0, self._reader.allocated() - start)
        self._probe_reserved_peak = max(self._probe_reserved_peak, self._reader.reserved_peak())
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

        raw_peak = self._reader.peak()
        bwd_peak = max(self._probe_bwd_peak, raw_peak) if self._probe_bwd_peak > 0 else raw_peak
        head_peak = self._probe_head_peak if self._probe_head_peak > 0 else min(raw_peak, bwd_peak)
        peak = max(raw_peak, head_peak, bwd_peak)
        reserved_peak = max(self._reader.reserved_peak(), self._probe_reserved_peak, peak)
        non_torch = self._reader.non_torch()
        total_bytes = self._reader.total_bytes()
        input_bytes = self._probe_min_input_bytes or 0

        if not any(v > 0 for v in self._probe_recomp_by_kind.values()):
            # No checkpointed layer recomputed during Step 2 — stay safely at Tier-F.
            self.disabled = True
            return

        local_host_cap = (
            int(self._host_offload_cap_override)
            if self._host_offload_cap_override is not None
            else compute_host_offload_cap_bytes()
        )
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
            host_offload_cap_bytes=local_host_cap,
        )
        world = _world_consensus_snapshot(
            local,
            max_tokens_seen=self._max_tokens_seen,
            min_tokens_seen=self._min_tokens_seen,
            device=hidden_states.device,
        )
        self.snapshot = world
        self._variable_seqlen = world.variable_seqlen
        if world.host_offload_cap_bytes > 0:
            self._offload_pool = _PinnedGdnOffloadPool(
                max_host_bytes=world.host_offload_cap_bytes,
                allow_cpu_for_test=self._allow_cpu_for_test,
            )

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
            n_offload_h = sum(self.plan.offload_gdn_h)
            logger.info(
                f"TapeSAC calibrated ({len(layers)} layers, ep={self._is_ep}, varlen={self._variable_seqlen}): "
                f"T0={counts[TIER_0]}, T1={counts[TIER_1]}, T2={counts[TIER_2]}, TF={counts[TIER_F]}, "
                f"save_gdn_h={n_save_h} (offload_h={n_offload_h}) | pred_peak={self.plan.predicted_peak / gib:.2f} GiB <= "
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

        if self._variable_seqlen and is_multi_rank_run():
            token_count = torch.tensor([cur_tokens], dtype=torch.int64, device=device)
            _require_all_reduce_max()(token_count)
            eff_tokens = int(token_count.item())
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
                        self._probe_reserved_peak = max(self._probe_reserved_peak, self._reader.reserved_peak())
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
        single_rank = not is_multi_rank_run()
        emergency_limit = (
            int(self.snapshot.total_device_bytes * EMERGENCY_ALLOC_FRACTION)
            if (single_rank and self.snapshot is not None and self.snapshot.total_device_bytes > 0)
            else 0
        )

        saved_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
        raw_offload = getattr(active_plan, "offload_gdn_h", ())
        offload_flags = raw_offload if len(raw_offload) == len(layers) else (False,) * len(layers)
        pool_ready = False
        if self._offload_pool is not None and any(offload_flags):
            est_total = sum(
                ((_layer_gdn_h_bytes(layers[i], batch_size, seq_len) + 255) // 256) * 256
                for i in range(len(layers))
                if offload_flags[i] and saved_flags[i]
            )
            pool_ready = self._offload_pool.begin_step(est_total, hidden_states.device)
        try:
            for idx, layer in enumerate(layers):
                tier = active_plan.tiers[idx]
                save_h = active_plan.save_gdn_h[idx]
                offload_h = bool(offload_flags[idx] and pool_ready)
                if emergency_limit > 0 and tier != TIER_F and self._reader.allocated() > emergency_limit:
                    tier = TIER_F
                    save_h = False
                    offload_h = False

                if tier == TIER_F or not saved_flags[idx]:
                    layer.gradient_checkpointing = saved_flags[idx]
                    with _layer_sac_context(TIER_F, False):
                        hidden_states = invoke_layer(idx, layer, hidden_states)
                elif tier == TIER_1:
                    layer.gradient_checkpointing = False
                    eff_save_h = save_h if (not offload_flags[idx] or offload_h) else False
                    with (
                        _layer_sac_context(
                            TIER_1,
                            eff_save_h,
                            offload_gdn_h=offload_h,
                            offload_pool=(self._offload_pool if offload_h else None),
                            layer_idx=idx,
                        ),
                        TapeSACRegion(),
                    ):
                        hidden_states = invoke_layer(idx, layer, hidden_states)
                else:
                    # TIER_0 (fully uncheckpointed) or TIER_2 (token mixer uncheckpointed, MLP/MoE sub-block ckpt).
                    layer.gradient_checkpointing = False
                    eff_save_h = save_h if (not offload_flags[idx] or offload_h) else False
                    with _layer_sac_context(
                        tier,
                        eff_save_h,
                        offload_gdn_h=offload_h,
                        offload_pool=(self._offload_pool if offload_h else None),
                        layer_idx=idx,
                    ):
                        hidden_states = invoke_layer(idx, layer, hidden_states)
            if pool_ready and self._offload_pool is not None:
                self._offload_pool.attach_output_guard(hidden_states)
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
                        self._probe_reserved_peak = max(self._probe_reserved_peak, self._reader.reserved_peak())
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
        single_rank = not is_multi_rank_run()
        emergency_limit = (
            int(self.snapshot.total_device_bytes * EMERGENCY_ALLOC_FRACTION)
            if (single_rank and self.snapshot is not None and self.snapshot.total_device_bytes > 0)
            else 0
        )

        saved_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
        raw_offload = getattr(active_plan, "offload_gdn_h", ())
        offload_flags = raw_offload if len(raw_offload) == len(layers) else (False,) * len(layers)
        pool_ready = False
        if self._offload_pool is not None and any(offload_flags):
            est_total = sum(
                ((_layer_gdn_h_bytes(layers[i], batch_size, seq_len) + 255) // 256) * 256
                for i in range(len(layers))
                if offload_flags[i] and saved_flags[i]
            )
            pool_ready = self._offload_pool.begin_step(est_total, device)

        specs: dict[int, tuple[int, int, bool, bool]] = {}
        for idx, layer in enumerate(layers):
            tier = active_plan.tiers[idx]
            save_h = active_plan.save_gdn_h[idx]
            offload_h = bool(offload_flags[idx] and pool_ready)
            if tier == TIER_F or not saved_flags[idx]:
                layer.gradient_checkpointing = saved_flags[idx]
                specs[id(layer)] = (idx, TIER_F, False, False)
            else:
                layer.gradient_checkpointing = False
                # If host pool could not accept this step's offload, fall back to save_h=False (zero extra HBM).
                eff_save_h = save_h if (not offload_flags[idx] or offload_h) else False
                specs[id(layer)] = (idx, tier, eff_save_h, offload_h)

        prev_ctrl = getattr(_local, "active_controller", None)
        self._active_layer_specs = specs
        self._active_layers_ref = layers
        self._active_saved_flags = saved_flags
        self._active_emergency_limit = emergency_limit
        _local.active_controller = self
        try:
            outputs = call_orig()
            if pool_ready and self._offload_pool is not None:
                self._offload_pool.attach_output_guard(extract_output_tensor(outputs))
            return outputs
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
            self._active_layer_specs[id(layers[j])] = (j, TIER_F, False, False)


@contextlib.contextmanager
def layer_sac_context(layer: nn.Module):
    """Context manager for patched ``DecoderLayer.forward`` yielding ``(tier, save_gdn_h)`` and managing Tier-1
    :class:`TapeSACRegion`, PCIe Gen5 GDN ``saved_h`` offload context, plus single-GPU emergency brake checks."""
    ctrl: TapeSACController | None = getattr(_local, "active_controller", None)
    if ctrl is None:
        yield TIER_F, False
        return
    spec = ctrl._active_layer_specs.get(id(layer))
    if spec is None:
        yield TIER_F, False
        return
    idx, tier, save_h, offload_h = spec
    pool = ctrl._offload_pool if offload_h else None
    with _layer_sac_context(tier, save_h, offload_gdn_h=offload_h, offload_pool=pool, layer_idx=idx):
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
