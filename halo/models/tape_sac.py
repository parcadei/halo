"""Loop-aware activation checkpointing and host offload for Inkling 2."""

from __future__ import annotations

import contextlib
import functools
import importlib
import logging
import os
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

from halo.env import env_str
from halo.kernels.inkling2_relative_attn import set_recompute_ephemeral_observer
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

TIER_0 = 0
TIER_OFFLOAD = 1
TIER_2 = 2
TIER_F = 3

TAPE_SAC_ENV = "HALO_TAPE_SAC"
TAPE_SAC_OFFLOAD_ENV = "HALO_TAPE_SAC_OFFLOAD"

# Budget caps and safety floors (EP keeps tighter headroom for routing skew; single-GPU dense safely utilizes up to
# 89% HBM while preserving >= 11% / >= 10 GiB headroom alongside bounded max_in_flight=2 D2H backpressure).
DENSE_BUDGET_FRACTION = 0.89
EP_BUDGET_FRACTION = 0.72
MIN_HEADROOM_BYTES = 10 << 30
MIN_HEADROOM_FRACTION = 0.11
EMERGENCY_BRAKE_FRACTION = 0.92
# When static CUDA graphs are replaying, tolerate their static pool overhead as long as >= 10 GiB stays physically free.
EMERGENCY_BRAKE_MIN_FREE_BYTES = 10 << 30
FRAGMENTATION_SAFETY_FACTOR = 1.05
# Trigger dynamic re-solve whenever a step's token count exceeds the calibrated step by more than 5%.
TOKEN_GROWTH_TOLERANCE = 1.05

# PCIe async double-buffered Tier-Offload caps: bounded host pinned slab + 85% compute-slack requirement.
OFFLOAD_HOST_FRACTION = 0.30
OFFLOAD_MAX_HOST_BYTES = 64 << 30
OFFLOAD_SLACK_FRACTION = 0.85
# Bound in-flight D2H transfers to 2 layers ahead so CUDACachingAllocator reclaims record_stream blocks promptly
# on 16k/32k runs without ever stalling PCIe overlap.
OFFLOAD_MAX_IN_FLIGHT_D2H = 2
_OFFLOAD_ALIGN = 4096
_pcie_bw_cache: dict[int, float] = {}

# Relative recompute-cost weights when timing is unavailable: full-attention layers carry heavier attention recompute.
_FULL_LAYER_TIER0_GAIN = 1.65
_FULL_LAYER_TIER2_GAIN = 1.05
_SLIDING_LAYER_TIER0_GAIN = 1.00
_SLIDING_LAYER_TIER2_GAIN = 0.42

_local = threading.local()
_tape_sac_reduction: Callable[[torch.Tensor, Literal["min", "max"]], None] | None = None


def configure_tape_sac_reduction(reduce: Callable[[torch.Tensor, Literal["min", "max"]], None]) -> None:
    """Supply the in-place min/max reduction for distributed TapeSAC."""
    global _tape_sac_reduction
    _tape_sac_reduction = reduce


def _reduce_across_ranks(payload: torch.Tensor, operation: Literal["min", "max"]) -> None:
    if _tape_sac_reduction is None:
        raise RuntimeError("Distributed TapeSAC requires configure_tape_sac_reduction before calibration.")
    _tape_sac_reduction(payload, operation)


def _ctx_stack() -> list[TapeSACStepContext]:
    stack = getattr(_local, "tape_sac_stack", None)
    if stack is None:
        stack = _local.tape_sac_stack = []
    return stack


def active_tape_sac_context() -> TapeSACStepContext | None:
    stack = _ctx_stack()
    return stack[-1] if stack else None


def note_recompute_ephemeral_bytes(nbytes: int) -> None:
    """Record bytes attached to a recompute-only ephemeral cache during the active calibration recompute."""
    bucket = getattr(_local, "recompute_ephemeral_bucket", None)
    if bucket is not None and nbytes > 0:
        bucket[0] += int(nbytes)


def current_recompute_ephemeral_bytes() -> int:
    """Return ephemeral recompute-cache bytes recorded so far in the active calibration recompute."""
    bucket = getattr(_local, "recompute_ephemeral_bucket", None)
    return bucket[0] if bucket is not None else 0


def active_mlp_calibration_recorder() -> Callable[[int], None] | None:
    """Return the active calibration callback for recording MoE/MLP saved activation delta, or ``None``."""
    return getattr(_local, "mlp_calib_recorder", None)


def note_sonic_offload_candidate_bytes(nbytes: int) -> None:
    """Record bytes of an offloadable SonicMoE ``gate_up`` buffer during Step 2 calibration."""
    recorder = getattr(_local, "sonic_offload_bytes_recorder", None)
    if recorder is not None and nbytes > 0:
        recorder(int(nbytes))


def active_sonic_offload_session() -> _OffloadSession | None:
    """Return the active :class:`_OffloadSession` when the current layer runs at ``TIER_OFFLOAD``, else ``None``."""
    return getattr(_local, "sonic_offload_session", None)


def tape_sac_offload_enabled() -> bool:
    """Opt-out switch for slack-bounded PCIe ``TIER_OFFLOAD`` (enabled by default)."""
    return env_str(TAPE_SAC_OFFLOAD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _detect_host_offload_budget_bytes(*, allow_cpu_for_testing: bool = False) -> int:
    """Return per-rank pinned host memory budget: ``min(0.30 * MemAvailable / local_world_size, 64 GiB)``."""
    if not tape_sac_offload_enabled():
        return 0
    max_cap = OFFLOAD_MAX_HOST_BYTES
    raw_gb = env_str("HALO_TAPE_SAC_OFFLOAD_MAX_GB", "").strip()
    if raw_gb:
        with contextlib.suppress(ValueError):
            max_cap = max(0, int(float(raw_gb) * (1 << 30)))
    if max_cap <= 0:
        return 0
    try:
        local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local_world = 1
    with contextlib.suppress(OSError), open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                avail_kib = int(line.split()[1])
                avail_bytes = avail_kib * 1024
                return int(min(avail_bytes * OFFLOAD_HOST_FRACTION / local_world, max_cap))
    return min(1 << 30, max_cap) if allow_cpu_for_testing else 0


def _measure_pcie_bandwidth_bps(device: torch.device) -> float:
    """Measure sustained pinned PCIe D2H/H2D bandwidth (bytes/sec) once per CUDA device via a 32 MiB probe."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _pcie_bw_cache.get(dev_idx)
    if cached is not None:
        return cached
    probe_bytes = 32 << 20
    try:
        host_buf = torch.empty((probe_bytes,), dtype=torch.uint8, pin_memory=True)
        gpu_buf = torch.empty((probe_bytes,), dtype=torch.uint8, device=device)
        stream = torch.cuda.current_stream(device)
        # Warmup once in each direction.
        host_buf.copy_(gpu_buf, non_blocking=True)
        gpu_buf.copy_(host_buf, non_blocking=True)
        stream.synchronize()

        n_iters = 3
        s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record(stream)
        for _ in range(n_iters):
            host_buf.copy_(gpu_buf, non_blocking=True)
        e0.record(stream)

        s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s1.record(stream)
        for _ in range(n_iters):
            gpu_buf.copy_(host_buf, non_blocking=True)
        e1.record(stream)
        stream.synchronize()

        d2h_ms = max(1e-3, float(s0.elapsed_time(e0)) / n_iters)
        h2d_ms = max(1e-3, float(s1.elapsed_time(e1)) / n_iters)
        bps = min(probe_bytes / (d2h_ms * 1e-3), probe_bytes / (h2d_ms * 1e-3))
        del host_buf, gpu_buf
    except Exception:
        bps = 0.0
    _pcie_bw_cache[dev_idx] = bps
    return bps


class _OffloadHandle:
    """Tracks one offloaded SonicMoE ``gate_up`` activation across forward D2H and backward H2D."""

    __slots__ = (
        "session",
        "slot_idx",
        "host_view",
        "shape",
        "dtype",
        "nbytes",
        "d2h_done_evt",
        "h2d_done_evt",
        "gpu_view",
        "h2d_started",
    )

    def __init__(
        self,
        session: _OffloadSession,
        slot_idx: int,
        host_view: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        nbytes: int,
        d2h_done_evt: torch.cuda.Event | None,
    ) -> None:
        self.session = session
        self.slot_idx = slot_idx
        self.host_view = host_view
        self.shape = shape
        self.dtype = dtype
        self.nbytes = nbytes
        self.d2h_done_evt = d2h_done_evt
        self.h2d_done_evt: torch.cuda.Event | None = None
        self.gpu_view: torch.Tensor | None = None
        self.h2d_started = False

    def prepare_backward(self) -> None:
        """Ensure this slot's H2D is started and kick off 1-layer-ahead prefetch for ``slot_idx - 1``."""
        self.session.wait_and_prefetch_prev(self)

    def wait_for_gpu(self) -> torch.Tensor:
        """Wait for this slot's H2D completion on the current stream and return the GPU staging view."""
        return self.session.materialize(self)

    def release_staging(self) -> None:
        """Record staging-ring free event on the current stream once backward finishes reading ``gate_up``."""
        self.session.release(self)


def _aligned_slot_bytes(nbytes: int) -> int:
    return ((nbytes + _OFFLOAD_ALIGN - 1) // _OFFLOAD_ALIGN) * _OFFLOAD_ALIGN


def _offload_slot_bytes(nbytes: int) -> int:
    return _aligned_slot_bytes(int(nbytes * FRAGMENTATION_SAFETY_FACTOR))


class _PinnedHostOffloadPool:
    """Reusable flat pinned host slab + 2-slot GPU staging ring + dedicated full-duplex D2H/H2D streams."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self._host_slab: torch.Tensor | None = None
        self._staging_gpu: torch.Tensor | None = None
        self._slot_bytes: int = 0
        self._max_slots: int = 0
        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        self._ring_free_evts: list[torch.cuda.Event | None] = [None, None]
        self._slot_h2d_done_evts: list[torch.cuda.Event | None] = []
        self._in_flight: bool = False
        self._session_gen: int = 0

    def _clear_in_flight(self, gen: int) -> None:
        if self._session_gen == gen:
            self._in_flight = False

    def has_capacity(self, n_slots: int, slot_bytes: int) -> bool:
        return self._host_slab is not None and n_slots <= self._max_slots and slot_bytes <= self._slot_bytes

    def ensure_capacity(self, n_slots: int, slot_bytes: int, host_budget_bytes: int) -> bool:
        if n_slots <= 0 or slot_bytes <= 0:
            return False
        aligned = _aligned_slot_bytes(slot_bytes)
        if n_slots * aligned > host_budget_bytes:
            return False
        if self.has_capacity(n_slots, aligned):
            return True
        if self.is_cuda:
            if self._d2h_stream is not None:
                self._d2h_stream.synchronize()
            if self._h2d_stream is not None:
                self._h2d_stream.synchronize()
            if self._d2h_stream is None:
                self._d2h_stream = torch.cuda.Stream(device=self.device)
            if self._h2d_stream is None:
                self._h2d_stream = torch.cuda.Stream(device=self.device)
        # Publish the pair only after both allocations succeed, so a failed resize leaves a usable pool.
        host_slab = torch.empty((n_slots, aligned), dtype=torch.uint8, pin_memory=self.is_cuda)
        self._staging_gpu = torch.empty((2, aligned), dtype=torch.uint8, device=self.device)
        self._host_slab = host_slab
        self._slot_bytes = aligned
        self._max_slots = n_slots
        self._ring_free_evts = [None, None]
        self._slot_h2d_done_evts = [None] * n_slots
        return True


class _OffloadSession:
    """Per-forward/backward double-buffered async offload ledger over a :class:`_PinnedHostOffloadPool`."""

    def __init__(self, pool: _PinnedHostOffloadPool, *, max_in_flight_d2h: int = OFFLOAD_MAX_IN_FLIGHT_D2H) -> None:
        self.pool = pool
        self.handles: list[_OffloadHandle] = []
        self._max_in_flight_d2h: int = max(1, int(max_in_flight_d2h))
        self._in_flight_d2h_evts: list[torch.cuda.Event] = []
        pool._session_gen += 1
        self._gen = pool._session_gen
        weakref.finalize(self, pool._clear_in_flight, self._gen)

    def enqueue_d2h(self, tensor: torch.Tensor) -> _OffloadHandle | None:
        pool = self.pool
        if pool._host_slab is None or pool._staging_gpu is None:
            return None
        if not tensor.is_contiguous():
            return None
        nbytes = int(tensor.nbytes)
        slot_idx = len(self.handles)
        if nbytes <= 0 or nbytes > pool._slot_bytes or slot_idx >= pool._max_slots:
            return None
        shape = tuple(tensor.shape)
        dtype = tensor.dtype
        host_view = pool._host_slab[slot_idx, :nbytes].view(dtype).view(shape)
        d2h_done_evt: torch.cuda.Event | None = None
        if pool.is_cuda:
            assert pool._d2h_stream is not None
            # Drain oldest in-flight D2H transfer before queueing a 3rd so record_stream HBM blocks are freed promptly.
            while len(self._in_flight_d2h_evts) >= self._max_in_flight_d2h:
                oldest_evt = self._in_flight_d2h_evts.pop(0)
                if not oldest_evt.query():
                    oldest_evt.synchronize()
            cur_stream = torch.cuda.current_stream(pool.device)
            fwd_ready = torch.cuda.Event()
            fwd_ready.record(cur_stream)
            pool._d2h_stream.wait_event(fwd_ready)
            prev_h2d = pool._slot_h2d_done_evts[slot_idx]
            if prev_h2d is not None:
                pool._d2h_stream.wait_event(prev_h2d)
            with torch.cuda.stream(pool._d2h_stream):
                host_view.copy_(tensor, non_blocking=True)
            tensor.record_stream(pool._d2h_stream)
            d2h_done_evt = torch.cuda.Event()
            d2h_done_evt.record(pool._d2h_stream)
            self._in_flight_d2h_evts.append(d2h_done_evt)
        else:
            host_view.copy_(tensor.detach())
        handle = _OffloadHandle(self, slot_idx, host_view, shape, dtype, nbytes, d2h_done_evt)
        self.handles.append(handle)
        pool._in_flight = True
        return handle

    def prefetch_h2d(self, slot_idx: int) -> None:
        if slot_idx < 0 or slot_idx >= len(self.handles):
            return
        handle = self.handles[slot_idx]
        if handle.h2d_started:
            return
        handle.h2d_started = True
        pool = self.pool
        assert pool._staging_gpu is not None
        ring_idx = slot_idx & 1
        gpu_view = pool._staging_gpu[ring_idx, : handle.nbytes].view(handle.dtype).view(handle.shape)
        if pool.is_cuda:
            assert pool._h2d_stream is not None
            ring_evt = pool._ring_free_evts[ring_idx]
            if ring_evt is not None:
                pool._h2d_stream.wait_event(ring_evt)
            if handle.d2h_done_evt is not None:
                pool._h2d_stream.wait_event(handle.d2h_done_evt)
            with torch.cuda.stream(pool._h2d_stream):
                gpu_view.copy_(handle.host_view, non_blocking=True)
            h2d_done_evt = torch.cuda.Event()
            h2d_done_evt.record(pool._h2d_stream)
            handle.h2d_done_evt = h2d_done_evt
            pool._slot_h2d_done_evts[slot_idx] = h2d_done_evt
        else:
            gpu_view.copy_(handle.host_view)
        handle.gpu_view = gpu_view

    def wait_and_prefetch_prev(self, handle: _OffloadHandle) -> None:
        self.prefetch_h2d(handle.slot_idx)
        self.prefetch_h2d(handle.slot_idx - 1)

    def materialize(self, handle: _OffloadHandle) -> torch.Tensor:
        if not handle.h2d_started:
            self.prefetch_h2d(handle.slot_idx)
        if self.pool.is_cuda and handle.h2d_done_evt is not None:
            torch.cuda.current_stream(self.pool.device).wait_event(handle.h2d_done_evt)
        assert handle.gpu_view is not None
        return handle.gpu_view

    def release(self, handle: _OffloadHandle) -> None:
        pool = self.pool
        if pool.is_cuda:
            free_evt = torch.cuda.Event()
            free_evt.record(torch.cuda.current_stream(pool.device))
            pool._ring_free_evts[handle.slot_idx & 1] = free_evt
        handle.gpu_view = None
        handle.d2h_done_evt = None
        handle.h2d_done_evt = None
        if handle.slot_idx == 0:
            self._in_flight_d2h_evts.clear()
            pool._clear_in_flight(self._gen)


def _install_ephemeral_observers() -> None:
    set_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)
    with contextlib.suppress(ImportError):
        fb = importlib.import_module("halo.kernels.lowp.frozen_bank")
        fb.set_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)
    with contextlib.suppress(ImportError):
        sm = importlib.import_module("halo.kernels.inkling2_sonic_moe")
        sm.set_sonic_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)
        if hasattr(sm, "set_sonic_offload_bytes_observer"):
            sm.set_sonic_offload_bytes_observer(note_sonic_offload_candidate_bytes)
        if hasattr(sm, "set_sonic_offload_session_getter"):
            sm.set_sonic_offload_session_getter(active_sonic_offload_session)


def _is_standard_checkpoint_func(ckpt_fn: Callable | None) -> bool:
    """Return ``True`` iff ``ckpt_fn`` wraps ``torch.utils.checkpoint.checkpoint`` directly (not CPU offload)."""
    if ckpt_fn is None:
        return False
    cur = ckpt_fn
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if cur is torch_checkpoint.checkpoint:
            return True
        if isinstance(cur, functools.partial):
            cur = cur.func
            continue
        wrapped = getattr(cur, "__wrapped__", None)
        if wrapped is not None:
            cur = wrapped
            continue
        break
    return False


def compute_available_budget_bytes(
    *,
    total_mem: int,
    peak_alloc: int,
    peak_reserved: int,
    non_torch_bytes: int,
    is_ep: bool,
) -> int:
    """Compute conservative extra VRAM budget available for uncheckpointed activations above the Tier-F baseline."""
    if total_mem <= 0:
        return 0
    budget_frac = EP_BUDGET_FRACTION if is_ep else DENSE_BUDGET_FRACTION
    min_headroom = max(MIN_HEADROOM_BYTES, int(total_mem * MIN_HEADROOM_FRACTION))
    usable_cap = min(int(total_mem * budget_frac), max(0, total_mem - min_headroom))
    effective_base = max(peak_alloc, peak_reserved) + max(0, non_torch_bytes)
    return max(0, usable_cap - effective_base)


def _solve_no_offload_plan(
    costs0: list[int],
    costs2: list[int],
    gains0: list[float],
    gains2: list[float],
    can_t2: list[bool],
    budget_bytes: int,
) -> tuple[list[int], float]:
    n = len(costs0)
    tiers = [TIER_F] * n
    remaining = int(budget_bytes)
    total_gain = 0.0

    pending: dict[int, list[tuple[int, int, float]]] = {}
    for i in range(n):
        c0 = costs0[i]
        g0 = gains0[i]
        c2 = costs2[i]
        g2 = gains2[i]
        if can_t2[i] and 0 < c2 < c0 and g2 > 0.0 and (g2 / c2) > (g0 / max(c0, 1)):
            stages = [(TIER_2, c2, g2)]
            if g0 > g2:
                stages.append((TIER_0, c0 - c2, g0 - g2))
            pending[i] = stages
        else:
            pending[i] = [(TIER_0, c0, g0)]

    while pending and remaining > 0:
        best_idx = -1
        best_key: tuple[float, float, int] | None = None
        for i, stages in pending.items():
            _target_tier, delta_c, delta_g = stages[0]
            if delta_c > remaining:
                continue
            density = float("inf") if delta_c == 0 else delta_g / delta_c
            key = (density, delta_g, -i)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = i
        if best_idx < 0:
            break
        target_tier, delta_c, delta_g = pending[best_idx].pop(0)
        tiers[best_idx] = target_tier
        remaining -= delta_c
        total_gain += delta_g
        if not pending[best_idx]:
            del pending[best_idx]

    return tiers, total_gain


def _solve_with_offload_plan(
    costs0: list[int],
    costs2: list[int],
    gains0: list[float],
    gains2: list[float],
    can_t2: list[bool],
    off_bytes: list[int],
    can_offload: list[bool],
    budget_bytes: int,
    host_budget_bytes: int,
) -> tuple[list[int], float] | None:
    n = len(costs0)
    eligible_sizes = [off_bytes[i] for i in range(n) if can_offload[i] and 0 < off_bytes[i] < costs0[i]]
    if not eligible_sizes or host_budget_bytes <= 0:
        return None
    aligned_slot = _offload_slot_bytes(max(eligible_sizes))
    staging_cost = 2 * aligned_slot
    if staging_cost >= budget_bytes:
        return None

    tiers = [TIER_F] * n
    rem_gpu = int(budget_bytes - staging_cost)
    rem_host = int(host_budget_bytes)
    total_gain = 0.0

    # Each stage is (target_tier, delta_gpu, delta_gain, delta_host).
    pending: dict[int, list[tuple[int, int, float, int]]] = {}
    for i in range(n):
        c0 = costs0[i]
        g0 = gains0[i]
        c2 = costs2[i]
        g2 = gains2[i]
        if can_offload[i] and 0 < off_bytes[i] < c0:
            c_off = max(0, c0 - off_bytes[i])
            if can_t2[i] and 0 < c2 < c_off and g2 > 0.0 and (g2 / c2) > (g0 / max(c_off, 1)):
                stages: list[tuple[int, int, float, int]] = [(TIER_2, c2, g2, 0)]
                if g0 > g2:
                    stages.append((TIER_OFFLOAD, c_off - c2, g0 - g2, aligned_slot))
                pending[i] = stages
            else:
                pending[i] = [(TIER_OFFLOAD, c_off, g0, aligned_slot)]
        elif can_t2[i] and 0 < c2 < c0 and g2 > 0.0 and (g2 / c2) > (g0 / max(c0, 1)):
            stages = [(TIER_2, c2, g2, 0)]
            if g0 > g2:
                stages.append((TIER_0, c0 - c2, g0 - g2, 0))
            pending[i] = stages
        else:
            pending[i] = [(TIER_0, c0, g0, 0)]

    while pending and rem_gpu > 0:
        best_idx = -1
        best_key: tuple[float, float, int] | None = None
        for i, stages in pending.items():
            target_tier, delta_gpu, delta_g, delta_host = stages[0]
            if delta_gpu > rem_gpu or delta_host > rem_host:
                continue
            density = float("inf") if delta_gpu == 0 else delta_g / delta_gpu
            key = (density, delta_g, -i)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = i
        if best_idx < 0:
            # If host budget blocked remaining TIER_OFFLOAD candidates, downgrade their pending option to TIER_0/TIER_2.
            downgraded = False
            for i in list(pending):
                target_tier, _dg, _g, delta_host = pending[i][0]
                if target_tier == TIER_OFFLOAD and delta_host > rem_host:
                    cur_t = tiers[i]
                    cur_c = costs2[i] if cur_t == TIER_2 else 0
                    cur_g = gains2[i] if cur_t == TIER_2 else 0.0
                    if cur_t == TIER_F and can_t2[i] and 0 < costs2[i] < costs0[i] and gains2[i] > 0.0:
                        next_stages = [(TIER_2, costs2[i], gains2[i], 0)]
                        if gains0[i] > gains2[i]:
                            next_stages.append((TIER_0, costs0[i] - costs2[i], gains0[i] - gains2[i], 0))
                        pending[i] = next_stages
                    elif gains0[i] > cur_g:
                        pending[i] = [(TIER_0, costs0[i] - cur_c, gains0[i] - cur_g, 0)]
                    else:
                        del pending[i]
                    downgraded = True
            if not downgraded:
                break
            continue
        target_tier, delta_gpu, delta_g, delta_host = pending[best_idx].pop(0)
        tiers[best_idx] = target_tier
        rem_gpu -= delta_gpu
        rem_host -= delta_host
        total_gain += delta_g
        if not pending[best_idx]:
            del pending[best_idx]

    # Use any leftover GPU budget to promote TIER_OFFLOAD calls to TIER_0 (minimizing PCIe traffic).
    for i in range(n):
        if tiers[i] == TIER_OFFLOAD and off_bytes[i] <= rem_gpu:
            tiers[i] = TIER_0
            rem_gpu -= off_bytes[i]
            rem_host += aligned_slot

    if TIER_OFFLOAD not in tiers:
        return None
    return tiers, total_gain


def solve_tape_sac_tiers(
    tier0_bytes: Sequence[int],
    tier2_bytes: Sequence[int],
    tier0_gain: Sequence[float],
    tier2_gain: Sequence[float],
    budget_bytes: int,
    *,
    allow_tier2: Sequence[bool] | None = None,
    offload_bytes: Sequence[int] | None = None,
    allow_offload: Sequence[bool] | None = None,
    host_budget_bytes: int = 0,
) -> tuple[int, ...]:
    """Deterministic Pareto knapsack mapping each layer invocation to ``TIER_0``, ``TIER_OFFLOAD``, ``TIER_2``, or
    ``TIER_F`` without exceeding ``budget_bytes`` (or ``host_budget_bytes`` for offloaded slots)."""
    n = len(tier0_bytes)
    if n == 0:
        return ()
    if budget_bytes <= 0:
        return (TIER_F,) * n

    costs0 = [max(0, int(c)) for c in tier0_bytes]
    if sum(costs0) <= budget_bytes:
        return (TIER_0,) * n

    costs2 = [max(0, min(int(c2), c0)) for c2, c0 in zip(tier2_bytes, costs0, strict=True)]
    gains0 = [float(g) for g in tier0_gain]
    gains2 = [float(g) for g in tier2_gain]
    can_t2 = [True] * n if allow_tier2 is None else [bool(flag) for flag in allow_tier2]

    base_tiers, base_gain = _solve_no_offload_plan(costs0, costs2, gains0, gains2, can_t2, budget_bytes)

    if offload_bytes is not None and host_budget_bytes > 0:
        off_b = [max(0, min(int(ob), c0)) for ob, c0 in zip(offload_bytes, costs0, strict=True)]
        can_off = (
            [ob > 0 for ob in off_b]
            if allow_offload is None
            else [bool(f) and ob > 0 for f, ob in zip(allow_offload, off_b, strict=True)]
        )
        off_plan = _solve_with_offload_plan(
            costs0, costs2, gains0, gains2, can_t2, off_b, can_off, budget_bytes, host_budget_bytes
        )
        if off_plan is not None and off_plan[1] > base_gain + 1e-9:
            return tuple(off_plan[0])

    return tuple(base_tiers)


def _layer_is_full_attention(layer: nn.Module) -> bool:
    attn_type = getattr(layer, "attention_type", None)
    if attn_type == "full_attention":
        return True
    return "Full" in type(layer).__name__


@dataclass
class _CallMeasurement:
    is_full: bool
    allow_tier2: bool
    tier0_bytes: int = 0
    mlp_bytes: int = 0
    offload_bytes: int = 0
    recompute_ms: float = 0.0
    measured: bool = False
    timing_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None


class TapeSACStepContext:
    """Per-forward execution context dispatching each decoder-layer invocation to its assigned tier."""

    __slots__ = (
        "controller",
        "tiers",
        "is_calibrating",
        "emergency_active",
        "_call_idx",
        "_device",
        "_total_mem",
        "_offload_session",
        "_graph_captured_bytes",
        "_graph_extra_bytes",
    )

    def __init__(
        self,
        controller: TapeSACController,
        tiers: tuple[int, ...] | None,
        *,
        is_calibrating: bool,
        device: torch.device,
        total_mem: int,
        offload_session: _OffloadSession | None = None,
        graph_captured_bytes: int = 0,
        graph_extra_bytes: int = 0,
    ):
        self.controller = controller
        self.tiers = tiers
        self.is_calibrating = is_calibrating
        self.emergency_active = False
        self._call_idx = 0
        self._device = device
        self._total_mem = total_mem
        self._offload_session = offload_session
        self._graph_captured_bytes = max(0, int(graph_captured_bytes))
        self._graph_extra_bytes = max(0, int(graph_extra_bytes))

    @property
    def active_call_idx(self) -> int:
        return self._call_idx - 1

    @property
    def all_uncheckpointed(self) -> bool:
        """True iff every layer invocation runs at pure ``TIER_0`` (never ``TIER_OFFLOAD``, ``TIER_2``, or
        ``TIER_F``), ensuring static CUDA Graph capture never crowds VRAM on offload/checkpointed long-context runs."""
        return (
            not self.is_calibrating
            and self.tiers is not None
            and len(self.tiers) > 0
            and all(t == TIER_0 for t in self.tiers)
        )

    def __enter__(self) -> TapeSACStepContext:
        _ctx_stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _ctx_stack().pop()
        return False

    def run_layer(self, layer: nn.Module, super_call: Callable, args: tuple, kwargs: dict):
        # Never interfere with nested recomputes inside backward or non-checkpointed layers.
        if in_backward_pass() or not getattr(layer, "gradient_checkpointing", False):
            return super_call(layer, *args, **kwargs)

        call_idx = self._call_idx
        self._call_idx += 1

        if self.is_calibrating:
            return self.controller._run_calibrated_tier_f(call_idx, layer, super_call, args, kwargs)

        tier = self.tiers[call_idx] if (self.tiers is not None and call_idx < len(self.tiers)) else TIER_F
        if tier != TIER_F and self._device.type == "cuda" and self.controller._single_rank and self._total_mem > 0:
            trigger_brake = self.emergency_active
            if not trigger_brake:
                cur_alloc = int(torch.cuda.memory_allocated(self._device))
                # Subtract pinned CUDA-graph activation pool bytes (which replace eager activations rather than
                # adding to them) when checking the fraction threshold while still enforcing the hard physical floor.
                eff_alloc = (
                    max(0, cur_alloc - self._graph_captured_bytes) + self._graph_extra_bytes
                    if self._graph_captured_bytes > 0
                    else cur_alloc
                )
                trigger_brake = (
                    eff_alloc > int(self._total_mem * EMERGENCY_BRAKE_FRACTION)
                    and (self._total_mem - cur_alloc) < EMERGENCY_BRAKE_MIN_FREE_BYTES
                )
            if trigger_brake:
                if not self.emergency_active:
                    self.emergency_active = True
                    self.controller._log_emergency_brake(call_idx)
                tier = TIER_F

        if tier == TIER_F:
            return super_call(layer, *args, **kwargs)

        orig_gc = layer.gradient_checkpointing
        orig_t2 = getattr(layer, "_tape_sac_checkpoint_mlp", False)
        prev_offload = getattr(_local, "sonic_offload_session", None)
        layer.gradient_checkpointing = False
        layer._tape_sac_checkpoint_mlp = tier == TIER_2
        if tier == TIER_OFFLOAD and self._offload_session is not None:
            _local.sonic_offload_session = self._offload_session
        else:
            _local.sonic_offload_session = None
        try:
            return super_call(layer, *args, **kwargs)
        finally:
            _local.sonic_offload_session = prev_offload
            layer.gradient_checkpointing = orig_gc
            layer._tape_sac_checkpoint_mlp = orig_t2


class TapeSACController:
    """Per-backbone dynamic selective activation checkpointing controller."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        allow_cpu_for_testing: bool = False,
        manual_tiers: Sequence[int] | None = None,
    ):
        self._backbone_ref = weakref.ref(backbone)
        self._allow_cpu_for_testing = allow_cpu_for_testing
        self._manual_tiers: tuple[int, ...] | None = tuple(manual_tiers) if manual_tiers is not None else None
        self._phase = "active" if self._manual_tiers is not None else "warmup"
        self._opt_steps = 0
        self._probe_param_ref: weakref.ref[torch.nn.Parameter] | None = None
        self._last_param_version: int | None = None
        self._calib_started = False
        self._calib_tokens = 0
        self._calib_device: torch.device | None = None
        self._calib_records: list[_CallMeasurement] = []
        self._base_tiers: tuple[int, ...] | None = self._manual_tiers
        self._cal_budget_bytes = 0
        self._cal_tier0_bytes: tuple[int, ...] = ()
        self._cal_tier2_bytes: tuple[int, ...] = ()
        self._cal_tier0_gain: tuple[float, ...] = ()
        self._cal_tier2_gain: tuple[float, ...] = ()
        self._cal_allow_tier2: tuple[bool, ...] = ()
        self._cal_offload_bytes: tuple[int, ...] = ()
        self._cal_allow_offload: tuple[bool, ...] = ()
        self._cal_host_budget_bytes: int = 0
        self._cal_step_act_bytes = 0
        self._total_mem = 0
        self._single_rank = True
        self._emergency_logged = False
        self._offload_pool: _PinnedHostOffloadPool | None = None
        _install_ephemeral_observers()

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def active_tiers(self) -> tuple[int, ...] | None:
        return self._base_tiers

    def _find_probe_param(self, backbone: nn.Module) -> torch.nn.Parameter | None:
        if self._probe_param_ref is not None:
            param = self._probe_param_ref()
            if param is not None and param.requires_grad:
                return param
        for param in backbone.parameters():
            if param.requires_grad:
                self._probe_param_ref = weakref.ref(param)
                return param
        return None

    def _poll_optimizer_step(self, backbone: nn.Module) -> None:
        param = self._find_probe_param(backbone)
        if param is None:
            return
        cur_ver = param._version
        if self._last_param_version is None:
            self._last_param_version = cur_ver
        elif cur_ver != self._last_param_version:
            self._opt_steps += 1
            self._last_param_version = cur_ver

    def _is_eligible(self, backbone: nn.Module, hidden: torch.Tensor, cache: object) -> bool:
        if env_str(TAPE_SAC_ENV, "1") == "0":
            return False
        if not backbone.training or not torch.is_grad_enabled() or cache is not None:
            return False
        if torch.compiler.is_compiling():
            return False
        if not hidden.is_cuda and not self._allow_cpu_for_testing:
            return False
        layers = getattr(backbone, "layers", None)
        if not layers:
            return False
        expected_layers = getattr(getattr(backbone, "config", None), "num_hidden_layers", len(layers))
        if len(layers) != expected_layers:
            return False
        return all(
            getattr(layer, "gradient_checkpointing", False)
            and _is_standard_checkpoint_func(getattr(layer, "_gradient_checkpointing_func", None))
            for layer in layers
        )

    def _log_emergency_brake(self, call_idx: int) -> None:
        if not self._emergency_logged:
            self._emergency_logged = True
            logger.warning(
                f"TapeSAC emergency VRAM brake engaged at layer invocation {call_idx}: "
                "falling back to Tier-F for remaining invocations in this step."
            )

    def _run_calibrated_tier_f(
        self,
        call_idx: int,
        layer: nn.Module,
        super_call: Callable,
        args: tuple,
        kwargs: dict,
    ):
        while len(self._calib_records) <= call_idx:
            self._calib_records.append(
                _CallMeasurement(
                    is_full=_layer_is_full_attention(layer),
                    allow_tier2=hasattr(layer, "mlp")
                    and getattr(layer, "_gradient_checkpointing_func", None) is not None,
                )
            )
        rec = self._calib_records[call_idx]
        rec.is_full = _layer_is_full_attention(layer)
        rec.allow_tier2 = hasattr(layer, "mlp") and getattr(layer, "_gradient_checkpointing_func", None) is not None

        orig_ckpt = layer._gradient_checkpointing_func

        @functools.wraps(orig_ckpt)
        def _measured_ckpt(fn, *c_args, **c_kwargs):
            def _measured_fn(*f_args, **f_kwargs):
                if in_backward_pass():
                    return self._measure_recompute(call_idx, fn, f_args, f_kwargs)
                return fn(*f_args, **f_kwargs)

            return orig_ckpt(_measured_fn, *c_args, **c_kwargs)

        layer._gradient_checkpointing_func = _measured_ckpt
        try:
            return super_call(layer, *args, **kwargs)
        finally:
            layer._gradient_checkpointing_func = orig_ckpt

    def _measure_recompute(self, call_idx: int, fn: Callable, f_args: tuple, f_kwargs: dict):
        device = self._calib_device
        if device is None or device.type != "cuda":
            return fn(*f_args, **f_kwargs)

        rec = self._calib_records[call_idx]
        bucket = [0]
        mlp_delta = [0]
        sonic_offload = [0]
        prev_bucket = getattr(_local, "recompute_ephemeral_bucket", None)
        prev_mlp_rec = getattr(_local, "mlp_calib_recorder", None)
        prev_off_rec = getattr(_local, "sonic_offload_bytes_recorder", None)

        def _record_mlp(delta_bytes: int) -> None:
            if delta_bytes > 0:
                mlp_delta[0] += int(delta_bytes)

        def _record_sonic_offload(nbytes: int) -> None:
            if nbytes > sonic_offload[0]:
                sonic_offload[0] = int(nbytes)

        _local.recompute_ephemeral_bucket = bucket
        _local.mlp_calib_recorder = _record_mlp
        _local.sonic_offload_bytes_recorder = _record_sonic_offload
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream(device)
        alloc_before = torch.cuda.memory_allocated(device)
        start_evt.record(stream)
        try:
            out = fn(*f_args, **f_kwargs)
        finally:
            end_evt.record(stream)
            alloc_after = torch.cuda.memory_allocated(device)
            _local.recompute_ephemeral_bucket = prev_bucket
            _local.mlp_calib_recorder = prev_mlp_rec
            _local.sonic_offload_bytes_recorder = prev_off_rec

        if rec.timing_events is None:
            rec.timing_events = []
        rec.timing_events.append((start_evt, end_evt))
        raw_delta = max(0, alloc_after - alloc_before)
        true_tier0 = max(0, raw_delta - bucket[0])
        # Keep the max across gradient-accumulation microbatches in Step 2 so the plan is conservative.
        rec.tier0_bytes = max(rec.tier0_bytes, true_tier0)
        rec.mlp_bytes = max(rec.mlp_bytes, min(mlp_delta[0], rec.tier0_bytes))
        rec.offload_bytes = max(rec.offload_bytes, min(sonic_offload[0], rec.tier0_bytes))
        rec.measured = True
        return out

    def _finalize_calibration(self, device: torch.device) -> None:
        if not self._calib_records or device.type != "cuda":
            self._phase = "disabled"
            return

        is_dist = is_multi_rank_run()
        self._single_rank = not is_dist
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        cur_reserved = int(torch.cuda.memory_reserved(device))
        free_mem, total_mem = torch.cuda.mem_get_info(device)
        non_torch = max(0, int(total_mem) - int(free_mem) - cur_reserved)
        self._total_mem = int(total_mem)

        n_calls = len(self._calib_records)
        measured_vals = [r.tier0_bytes for r in self._calib_records if r.measured and r.tier0_bytes > 0]
        fallback_layer = max(measured_vals) if measured_vals else (256 << 20)

        # Resolve per-call forward recompute timings once via a single device synchronize.
        has_events = any(rec.timing_events for rec in self._calib_records)
        if has_events:
            torch.cuda.synchronize(device)
            for rec in self._calib_records:
                if rec.timing_events:
                    ms_vals = [float(s.elapsed_time(e)) for s, e in rec.timing_events]
                    rec.recompute_ms = min(ms_vals) if ms_vals else 0.0
                    rec.timing_events = None

        tier0_list: list[int] = []
        tier2_list: list[int] = []
        offload_list: list[int] = []
        gain0_list: list[float] = []
        gain2_list: list[float] = []
        allow_t2_list: list[bool] = []
        for rec in self._calib_records:
            raw_t0 = rec.tier0_bytes if (rec.measured and rec.tier0_bytes > 0) else fallback_layer
            safe_t0 = int(raw_t0 * FRAGMENTATION_SAFETY_FACTOR)
            if rec.allow_tier2 and rec.mlp_bytes > 0:
                raw_t2 = max(0, raw_t0 - rec.mlp_bytes)
                safe_t2 = int(raw_t2 * FRAGMENTATION_SAFETY_FACTOR)
            else:
                safe_t2 = safe_t0
            tier0_list.append(safe_t0)
            tier2_list.append(min(safe_t2, safe_t0))
            offload_list.append(min(max(0, rec.offload_bytes), safe_t0))
            gain0_list.append(_FULL_LAYER_TIER0_GAIN if rec.is_full else _SLIDING_LAYER_TIER0_GAIN)
            gain2_list.append(_FULL_LAYER_TIER2_GAIN if rec.is_full else _SLIDING_LAYER_TIER2_GAIN)
            allow_t2_list.append(rec.allow_tier2 and safe_t2 < safe_t0)

        local_budget = compute_available_budget_bytes(
            total_mem=int(total_mem),
            peak_alloc=peak_alloc,
            peak_reserved=peak_reserved,
            non_torch_bytes=non_torch,
            is_ep=is_dist,
        )
        cal_tokens = self._calib_tokens
        host_budget = _detect_host_offload_budget_bytes(allow_cpu_for_testing=self._allow_cpu_for_testing)
        need_offload_probe = host_budget > 0 and any(ob > 0 for ob in offload_list) and sum(tier0_list) > local_budget
        pcie_bps = _measure_pcie_bandwidth_bps(device) if need_offload_probe else 0.0
        allow_offload_flags = [
            int(
                pcie_bps > 0.0
                and ob > 0
                and ob < safe_t0
                and ob <= host_budget
                and rec.recompute_ms > 0.0
                and (ob / pcie_bps) <= OFFLOAD_SLACK_FRACTION * (rec.recompute_ms * 1e-3)
            )
            for rec, ob, safe_t0 in zip(self._calib_records, offload_list, tier0_list, strict=True)
        ]

        if is_dist:
            # Synchronize worst-case per-call costs and minimum budget across all ranks so every rank runs the exact
            # same tier vector (zero EP/FSDP collective divergence).
            min_payload = torch.tensor(
                [local_budget, host_budget, *allow_offload_flags],
                dtype=torch.int64,
                device=device,
            )
            _reduce_across_ranks(min_payload, "min")
            min_vals = min_payload.tolist()
            local_budget = int(min_vals[0])
            host_budget = int(min_vals[1])
            allow_offload_flags = [int(v) for v in min_vals[2 : 2 + n_calls]]

            max_payload = torch.tensor(
                [cal_tokens, *tier0_list, *tier2_list, *offload_list],
                dtype=torch.int64,
                device=device,
            )
            _reduce_across_ranks(max_payload, "max")
            vals = max_payload.tolist()
            cal_tokens = int(vals[0])
            tier0_list = [int(v) for v in vals[1 : 1 + n_calls]]
            tier2_list = [min(int(v2), tier0_list[idx]) for idx, v2 in enumerate(vals[1 + n_calls : 1 + 2 * n_calls])]
            offload_list = [
                min(int(vo), tier0_list[idx]) for idx, vo in enumerate(vals[1 + 2 * n_calls : 1 + 3 * n_calls])
            ]

        self._cal_budget_bytes = local_budget
        self._calib_tokens = max(1, cal_tokens)
        self._cal_tier0_bytes = tuple(tier0_list)
        self._cal_tier2_bytes = tuple(tier2_list)
        self._cal_offload_bytes = tuple(offload_list)
        self._cal_allow_offload = tuple(bool(f) for f in allow_offload_flags)
        self._cal_host_budget_bytes = host_budget
        self._cal_tier0_gain = tuple(gain0_list)
        self._cal_tier2_gain = tuple(gain2_list)
        self._cal_allow_tier2 = tuple(allow_t2_list)
        self._cal_step_act_bytes = max(0, peak_alloc - int(torch.cuda.memory_allocated(device)))

        self._base_tiers = solve_tape_sac_tiers(
            self._cal_tier0_bytes,
            self._cal_tier2_bytes,
            self._cal_tier0_gain,
            self._cal_tier2_gain,
            self._cal_budget_bytes,
            allow_tier2=self._cal_allow_tier2,
            offload_bytes=self._cal_offload_bytes,
            allow_offload=self._cal_allow_offload,
            host_budget_bytes=self._cal_host_budget_bytes,
        )
        self._phase = "active"

        if not is_dist or is_global_main_process():
            n_t0 = sum(1 for t in self._base_tiers if t == TIER_0)
            n_to = sum(1 for t in self._base_tiers if t == TIER_OFFLOAD)
            n_t2 = sum(1 for t in self._base_tiers if t == TIER_2)
            n_tf = sum(1 for t in self._base_tiers if t == TIER_F)
            offload_msg = (
                f", pcie={pcie_bps / (1 << 30):.1f} GiB/s, host_cap={host_budget / (1 << 30):.1f} GiB"
                if n_to > 0
                else ""
            )
            logger.info(
                f"TapeSAC calibrated on {n_calls} layer calls (tokens={self._calib_tokens}): "
                f"peak_alloc={peak_alloc / (1 << 30):.2f} GiB, budget={local_budget / (1 << 30):.2f} GiB, "
                f"est_tier0={sum(tier0_list) / (1 << 30):.2f} GiB{offload_msg} -> "
                f"{n_t0} Tier-0, {n_to} Tier-Offload, {n_t2} Tier-2, {n_tf} Tier-F"
            )

    def _begin_offload_session(
        self,
        step_tiers: tuple[int, ...],
        device: torch.device,
        cur_tokens: int,
    ) -> _OffloadSession | None:
        n_offload = step_tiers.count(TIER_OFFLOAD)
        if self._offload_pool is None or self._offload_pool.device != device:
            self._offload_pool = _PinnedHostOffloadPool(device)
        if self._cal_offload_bytes:
            largest = max(ob for t, ob in zip(step_tiers, self._cal_offload_bytes, strict=True) if t == TIER_OFFLOAD)
            # A reused plan already covers token growth up to the replan threshold.
            if cur_tokens > int(self._calib_tokens * TOKEN_GROWTH_TOLERANCE):
                largest = int(largest * (cur_tokens / self._calib_tokens))
            max_slot = _offload_slot_bytes(largest)
            host_cap = self._cal_host_budget_bytes
        else:
            # Manual TIER_OFFLOAD mode (e.g., unit tests): allocate a bounded pool per device.
            host_cap = _detect_host_offload_budget_bytes(allow_cpu_for_testing=self._allow_cpu_for_testing)
            max_slot = min(max(1 << 20, cur_tokens * 4096), host_cap // n_offload)
        resizing = not self._single_rank and not self._offload_pool.has_capacity(n_offload, max_slot)
        try:
            ready = self._offload_pool.ensure_capacity(n_offload, max_slot, host_cap)
        except torch.OutOfMemoryError:
            ready = False
        if resizing:
            # Agree only on allocation, not every reuse. Keep pool dimensions identical on all ranks.
            allocated = torch.tensor([ready], dtype=torch.int64, device=device)
            _reduce_across_ranks(allocated, "min")
            if not allocated.item():
                self._offload_pool = None
                return None
        return _OffloadSession(self._offload_pool) if ready else None

    def _tiers_for_tokens(
        self,
        cur_tokens: int,
        *,
        graph_extra_bytes: int = 0,
        allow_offload: bool = True,
    ) -> tuple[int, ...]:
        if self._manual_tiers is not None:
            if not allow_offload:
                return tuple(TIER_F if t == TIER_OFFLOAD else t for t in self._manual_tiers)
            return self._manual_tiers
        assert self._base_tiers is not None
        if allow_offload and cur_tokens <= int(self._calib_tokens * TOKEN_GROWTH_TOLERANCE):
            return self._base_tiers
        ratio = max(1.0, cur_tokens / max(self._calib_tokens, 1))
        scaled_t0 = [int(c * ratio) for c in self._cal_tier0_bytes]
        scaled_t2 = [int(c * ratio) for c in self._cal_tier2_bytes]
        scaled_off = [int(c * ratio) for c in self._cal_offload_bytes]
        extra_base = int((ratio - 1.0) * self._cal_step_act_bytes) + max(0, int(graph_extra_bytes))
        eff_budget = max(0, self._cal_budget_bytes - extra_base)
        return solve_tape_sac_tiers(
            scaled_t0,
            scaled_t2,
            self._cal_tier0_gain,
            self._cal_tier2_gain,
            eff_budget,
            allow_tier2=self._cal_allow_tier2,
            offload_bytes=scaled_off if scaled_off else None,
            allow_offload=self._cal_allow_offload if self._cal_allow_offload else None,
            host_budget_bytes=self._cal_host_budget_bytes if allow_offload else 0,
        )

    def begin_forward(
        self,
        backbone: nn.Module,
        hidden: torch.Tensor,
        *,
        cache: object = None,
        graph_captured_bytes: int = 0,
        graph_extra_bytes: int = 0,
    ) -> TapeSACStepContext | None:
        """Open a per-forward TapeSAC context when eligible, or return ``None`` for zero-overhead pass-through.

        ``graph_captured_bytes`` and ``graph_extra_bytes`` carry pinned CUDA-graph pool sizes so Step-4+ emergency
        checks and dynamic rescaling never double-count captured activations."""
        if not self._is_eligible(backbone, hidden, cache):
            return None

        device = hidden.device
        cur_tokens = int(hidden.shape[0] * hidden.shape[1]) if hidden.ndim >= 2 else int(hidden.numel())

        if self._manual_tiers is None:
            self._poll_optimizer_step(backbone)

        if self._phase == "disabled":
            return None

        if self._phase == "warmup":
            if self._opt_steps >= 1:
                self._phase = "calibrating"
                self._calib_started = True
                self._calib_tokens = cur_tokens
                self._calib_device = device
                self._calib_records.clear()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                return TapeSACStepContext(
                    self,
                    None,
                    is_calibrating=True,
                    device=device,
                    total_mem=0,
                )
            return None

        if self._phase == "calibrating":
            if self._opt_steps >= 2:
                self._finalize_calibration(device)
            else:
                # Additional gradient-accumulation microbatch within Step 2: stay in Tier-F calibration.
                self._calib_tokens = max(self._calib_tokens, cur_tokens)
                return TapeSACStepContext(
                    self,
                    None,
                    is_calibrating=True,
                    device=device,
                    total_mem=0,
                )

        if self._phase == "active" and self._base_tiers is not None:
            busy = self._offload_pool is not None and self._offload_pool._in_flight
            retained_staging = (
                int(self._offload_pool._staging_gpu.nbytes)
                if self._offload_pool is not None and self._offload_pool._staging_gpu is not None
                else 0
            )
            if not self._single_rank:
                bounds = torch.tensor(
                    [cur_tokens, graph_extra_bytes, self._cal_step_act_bytes, busy, retained_staging],
                    dtype=torch.int64,
                    device=device,
                )
                _reduce_across_ranks(bounds, "max")
                cur_tokens, graph_extra_bytes, self._cal_step_act_bytes, busy, retained_staging = bounds.tolist()
            step_tiers = self._tiers_for_tokens(cur_tokens, graph_extra_bytes=graph_extra_bytes)
            off_sess = None
            if TIER_OFFLOAD in step_tiers:
                if not busy:
                    off_sess = self._begin_offload_session(step_tiers, device, cur_tokens)
                if off_sess is None:
                    logger.warning("TapeSAC offload unavailable; replanning without host slots.")
                    step_tiers = self._tiers_for_tokens(
                        cur_tokens,
                        graph_extra_bytes=graph_extra_bytes + retained_staging,
                        allow_offload=False,
                    )
            return TapeSACStepContext(
                self,
                step_tiers,
                is_calibrating=False,
                device=device,
                total_mem=self._total_mem,
                offload_session=off_sess,
                graph_captured_bytes=graph_captured_bytes,
                graph_extra_bytes=graph_extra_bytes,
            )

        return None


def get_or_create_tape_sac_controller(backbone: nn.Module) -> TapeSACController:
    controller = getattr(backbone, "_halo_tape_sac_controller", None)
    if controller is None:
        controller = TapeSACController(backbone)
        backbone._halo_tape_sac_controller = controller
    return controller
