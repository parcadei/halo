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

import bisect
import contextlib
import functools
import inspect
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.bf16_archive import BF16Archive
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
# Conservative credit on dry-run measured evictable and offloaded bytes to absorb transient replay scratch and rounding.
EVICTION_CREDIT_FACTOR = 0.95
OFFLOAD_CREDIT_FACTOR = 0.95
# 256-byte sub-tensor alignment inside packed per-layer host/GPU offload slots (keeps 128-bit CUDA/Triton loads aligned).
OFFLOAD_ALIGN_BYTES = 256
# Single-GPU host-only emergency brake: if live allocated bytes exceed this fraction during forward, downgrade
# remaining layers to Tier-F immediately (leaves >15 GiB untouched on 140 GiB H200).
SINGLE_GPU_EMERGENCY_FRACTION = 0.89
# Steady-state VRAM ceiling when Tier-0 static CUDA Graphs are already captured (leaves >= max(12 GiB, 10%) free).
GRAPH_STEADY_STATE_FRACTION = 0.90
# Min floor for byte-bounded in-flight async D2H offload backpressure so CUDACachingAllocator reclaims record_stream
# blocks promptly without growing memory_reserved even when a layer offloads multiple large tensors.
MIN_IN_FLIGHT_D2H_BYTES = 2 * 1024**3
# Fixed-point scale for the int64 world reduction of reserved / allocated ratio (matches gradient_checkpointing_plan).
RESERVED_RATIO_SCALE = 10**6
# Calibration runs on forward #2 after step 1 warmup and lazy optimizer state initialization.
CALIBRATION_STEP = 2

# Default Pareto work fractions per layer (used to construct the upper convex hull across Tier-F/2/Offload/1/0).
# Dense FFN (H=6656, I=19968) puts ~24% of forward work in attention+FA and ~74% in MLP; Tier-1 replay costs ~3%,
# and PCIe Gen5 slack-bounded full-T1 offload costs ~3% extra slack margin so HBM Tier-1 is always preferred when fit.
DEFAULT_DENSE_ATTN_WORK_FRAC = 0.24
DEFAULT_EP_ATTN_WORK_FRAC = 0.35
DEFAULT_TIER1_WORK_FRAC = 0.97
DEFAULT_TIER1_OFFLOAD_WORK_FRAC = 0.94

# Bounded host pinned offload slab policy: compute available host RAM from BOTH Linux cgroup v2/v1 container limits
# and /proc/meminfo MemAvailable, subtract a 28 GiB OS/PyTorch/Arrow/model-load reserve, cap to 70% / local_world_size
# and <=160 GiB per rank so container cgroup limits never trigger Linux OOMKiller while still unlocking deep offload.
HOST_OFFLOAD_RESERVE_BYTES = 28 * 1024**3
HOST_OFFLOAD_MEM_FRACTION = 0.70
MAX_HOST_OFFLOAD_BYTES_PER_RANK = 160 * 1024**3
_CGROUP_UNLIMITED_SENTINEL = 1 << 60

_ENV_VAR = "HALO_TAPE_SAC"
_OFFLOAD_ENV_VAR = "HALO_TAPE_SAC_OFFLOAD"
_LAMINAR_DP_ENV_VAR = "HALO_TAPE_SAC_LAMINAR_DP"
_INVERTED_TIER2_ENV_VAR = "HALO_MUSE_GLIMMER_INVERTED_TIER2"
_SLIDING_FIRST_ENV_VAR = "HALO_TAPE_SAC_SLIDING_FIRST"
_CONTROLLER_ATTR = "_halo_tape_sac_controller"
_TIER_ATTR = "_halo_tape_sac_tier"
_OFFLOAD_SLOT_ATTR = "_halo_tape_sac_offload_slot"

_tls = threading.local()


class LayerTier(IntEnum):
    """Per-layer selective checkpointing tier ordered from least to most recompute."""

    TIER_0 = 0  # Full uncheckpointed (0 recompute, 0 replay)
    TIER_1 = 1  # Uncheckpointed + saved_tensors_hooks eviction of <10 FLOP/B intermediates
    TIER_2 = 2  # Attention uncheckpointed (Tier-1) + MLP sub-block checkpointed
    TIER_F = 3  # Full whole-layer checkpointing (+0 extra VRAM)
    TIER_1_OFFLOAD = 4  # Tier-1 + slack-bounded async PCIe pinned-host offload of large MLP tensor (e.g. gate_up)


def _read_int_file(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        if val < 0 or val >= _CGROUP_UNLIMITED_SENTINEL:
            return None
        return val
    except (OSError, ValueError):
        return None


def _read_cgroup_available_bytes(
    cgroup_root: str = "/sys/fs/cgroup",
    self_cgroup_path: str = "/proc/self/cgroup",
) -> int | None:
    """Return remaining container memory headroom from Linux cgroup v2 (walking ancestor slices) or v1, or ``None``."""
    # cgroup v2: /sys/fs/cgroup/memory.max - memory.current plus every ancestor slice in /proc/self/cgroup.
    v2_dirs = [cgroup_root]
    try:
        with open(self_cgroup_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "" and parts[2].startswith("/"):
                    segs = [seg for seg in parts[2].split("/") if seg]
                    for depth in range(1, len(segs) + 1):
                        v2_dirs.append(os.path.join(cgroup_root, *segs[:depth]))
    except OSError:
        pass

    best_avail: int | None = None
    for cg_dir in v2_dirs:
        limit = _read_int_file(os.path.join(cg_dir, "memory.max"))
        current = _read_int_file(os.path.join(cg_dir, "memory.current"))
        if limit is not None and current is not None:
            avail = max(0, limit - current)
            best_avail = avail if best_avail is None else min(best_avail, avail)

    if best_avail is not None:
        return best_avail

    # cgroup v1 fallback: memory/memory.limit_in_bytes - memory/memory.usage_in_bytes.
    v1_limit = _read_int_file(os.path.join(cgroup_root, "memory", "memory.limit_in_bytes"))
    v1_usage = _read_int_file(os.path.join(cgroup_root, "memory", "memory.usage_in_bytes"))
    if v1_limit is not None and v1_usage is not None:
        return max(0, v1_limit - v1_usage)
    return None


def _read_proc_mem_available_bytes(meminfo_path: str = "/proc/meminfo") -> int:
    """Read Linux ``/proc/meminfo`` ``MemAvailable`` in bytes, falling back to ``os.sysconf`` when available."""
    try:
        with open(meminfo_path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        avphys = int(os.sysconf("SC_AVPHYS_PAGES"))
        if page_size > 0 and avphys > 0:
            return page_size * avphys
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def _default_host_offload_budget_bytes(
    *,
    cgroup_root: str = "/sys/fs/cgroup",
    meminfo_path: str = "/proc/meminfo",
) -> int:
    """Container-safe per-rank pinned host offload budget derived from ``min(cgroup_avail, MemAvailable)`` minus a
    hard 28 GiB headroom reserve, scaled by 0.70 / ``LOCAL_WORLD_SIZE`` and capped at ``MAX_HOST_OFFLOAD_BYTES_PER_RANK``."""
    cgroup_avail = _read_cgroup_available_bytes(cgroup_root)
    if cgroup_avail is not None and cgroup_avail <= 0:
        return 0
    mem_avail = _read_proc_mem_available_bytes(meminfo_path)
    candidates = [v for v in (cgroup_avail, mem_avail if mem_avail > 0 else None) if v is not None]
    if not candidates:
        return 0
    avail_host = min(candidates)
    usable = max(0, avail_host - HOST_OFFLOAD_RESERVE_BYTES)
    if usable <= 0:
        return 0
    try:
        local_ws = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local_ws = 1
    per_rank = int(usable * HOST_OFFLOAD_MEM_FRACTION) // local_ws
    return max(0, min(per_rank, MAX_HOST_OFFLOAD_BYTES_PER_RANK))


@dataclass(frozen=True)
class MemoryReader:
    """Host-side allocator probes (zero CUDA sync during forward/backward; one ``mem_get_info`` at calibration)."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    total_device_bytes: Callable[[], int]
    host_offload_budget: Callable[[], int] = _default_host_offload_budget_bytes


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
    layer_offload_bytes: int = 0
    host_offload_budget_bytes: int = 0


@dataclass(frozen=True)
class TapeSACPlan:
    """Resolved per-layer tier assignment and predicted memory envelope."""

    tiers: tuple[LayerTier, ...]
    predicted_peak_bytes: int
    budget_bytes: int
    extra_bytes: int
    counts: tuple[int, int, int, int]  # (n_tier0, n_tier1, n_tier2, n_tierF)
    n_offload: int = 0
    offload_slot_bytes: int = 0


class _OffloadDeadlineLedger:
    """Spend the plan's spare HBM on the offloads with the least backward lead."""

    def __init__(self, plan: TapeSACPlan, layers: list[GradientCheckpointingLayer], graph_bytes: int) -> None:
        positions = [idx for idx, tier in enumerate(plan.tiers) if tier == LayerTier.TIER_1_OFFLOAD]
        self.first_slot = len(positions) - 1
        self.prefetch_at: dict[int, int] = {}
        windows = []
        for slot, reader in enumerate(positions):
            if slot == self.first_slot:
                windows.append(len(layers) - 1 - reader)
                continue
            # The preceding decoder output fires after the previous user of this ring buffer has finished.
            launch = positions[slot + 2] - 1 if slot + 2 < len(positions) else positions[-1]
            self.prefetch_at[id(layers[launch])] = slot
            windows.append(launch - reader)

        spare = max(0, plan.budget_bytes - plan.predicted_peak_bytes - graph_bytes)
        self.retention: dict[int, int] = {}
        for slot in sorted(range(len(positions)), key=lambda slot: (windows[slot], -slot)):
            credit = min(spare, plan.offload_slot_bytes)
            if not credit:
                break
            self.retention[slot] = credit
            spare -= credit


def tape_sac_env_enabled() -> bool:
    """Whether ``HALO_TAPE_SAC`` permits TapeSAC (enabled by default; set ``0``/``false``/``off`` to disable)."""
    raw = os.environ.get(_ENV_VAR, "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def tape_sac_offload_env_enabled() -> bool:
    """Whether ``HALO_TAPE_SAC_OFFLOAD`` permits PCIe pinned-host ``TIER_1_OFFLOAD`` (enabled by default)."""
    raw = os.environ.get(_OFFLOAD_ENV_VAR, "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def tape_sac_laminar_dp_env_enabled() -> bool:
    """Whether ``HALO_TAPE_SAC_LAMINAR_DP`` enables the exact laminar LIFO DP planner (disabled by default)."""
    return env_flag(_LAMINAR_DP_ENV_VAR, default=False)


def muse_glimmer_inverted_tier2_env_enabled() -> bool:
    """Whether ``HALO_MUSE_GLIMMER_INVERTED_TIER2`` inverts ``TIER_2`` to checkpoint Attention and retain MLP."""
    return env_flag(_INVERTED_TIER2_ENV_VAR, default=False)


def _tier2_profile(
    reading: CalibrationReading,
    *,
    delta_t1: int,
    v_attn: float,
    v_t1: float,
    inverted_tier2: bool,
) -> tuple[int, float]:
    """Return ``(delta_t2_bytes, work_saved_frac)`` for standard or attention-checkpointed inverted ``TIER_2``."""
    delta_t2_attn = max(0, min(reading.layer_t2_bytes, reading.layer_t1_bytes) - reading.layer_input_bytes)
    if inverted_tier2:
        # Inverted Tier-2 checkpoints Attention (freeing delta_t2_attn) and retains MLP under Tier-1 eviction
        # (plus one layer-input residual saved at the Attention checkpoint boundary).
        delta_t2 = (
            min(delta_t1, max(0, delta_t1 - delta_t2_attn) + reading.layer_input_bytes)
            if delta_t2_attn > 0
            else delta_t1
        )
        return delta_t2, max(0.0, v_t1 - v_attn)
    return delta_t2_attn, v_attn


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


def _align_up_offload(nbytes: int) -> int:
    return ((nbytes + OFFLOAD_ALIGN_BYTES - 1) // OFFLOAD_ALIGN_BYTES) * OFFLOAD_ALIGN_BYTES


class _PinnedHostOffloadPool:
    """Pre-allocated bounded pinned host slab + 2-slot double-buffered GPU staging ring for multi-tensor ``TIER_1_OFFLOAD``.

    Packs all offloaded tensors of layer ``slot_id`` contiguously (256B-aligned) inside ``slab[slot_id]`` so forward
    streams each tensor asynchronously D2H under byte-bounded backpressure and backward prefetches the entire layer
    back to GPU in ONE single contiguous PCIe Gen5 H2D burst. Works synchronously on CPU for deterministic tests."""

    def __init__(self) -> None:
        self._device: torch.device | None = None
        self._slab: torch.Tensor | None = None
        self._slab_bytes: int = 0
        self._archive_bounce: list[torch.Tensor] = []
        self._archive_copies: list[Any] = [None, None]
        self._slot_bytes: int = 0
        self._num_slots: int = 0
        self._staging_gpu: list[torch.Tensor] = []
        self._offload_stream: Any = None
        self._prefetch_stream: Any = None
        self._d2h_events: list[Any] = []
        self._h2d_events: list[Any] = []
        self._slot_free_events: list[Any] = []
        self._in_flight_d2h: list[tuple[Any, int]] = []
        self._in_flight_d2h_bytes: int = 0
        self._slot_records: dict[int, list[_OffloadedRecord]] = {}
        self._slot_used_bytes: dict[int, int] = {}
        self._slot_prefetched: set[int] = set()

    @property
    def slab_alloc_count(self) -> int:
        return getattr(self, "_alloc_count", 0)

    def ensure_capacity(self, *, num_slots: int, slot_bytes: int, device: torch.device, archive: bool = False) -> None:
        """Reserve host storage and two raw GPU staging slots for the step."""
        if num_slots <= 0 or slot_bytes <= 0:
            self.release_staging()
            return
        aligned_slot = _align_up_offload(slot_bytes)
        total_bytes = num_slots * aligned_slot
        is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._wait_for_archive_copy(0)
        self._wait_for_archive_copy(1)
        if archive:
            self._slab = None
            self._slab_bytes = 0
            if not self._archive_bounce or self._archive_bounce[0].numel() != aligned_slot or self._device != device:
                self._archive_bounce.clear()
                self._archive_bounce = [
                    torch.empty(aligned_slot, dtype=torch.uint8, pin_memory=is_cuda) for _ in range(2)
                ]
        else:
            self._archive_bounce.clear()
        if not archive and (self._slab is None or self._slab_bytes < total_bytes or self._device != device):
            self._slab = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=is_cuda)
            self._slab_bytes = total_bytes
            self._alloc_count = getattr(self, "_alloc_count", 0) + 1
        if (
            len(self._staging_gpu) != 2
            or self._staging_gpu[0].numel() < aligned_slot
            or self._staging_gpu[0].device != device
        ):
            self._staging_gpu = [torch.empty(aligned_slot, dtype=torch.uint8, device=device) for _ in range(2)]
        if is_cuda and (self._device != device or self._offload_stream is None):
            with torch.cuda.device(device):
                self._offload_stream = torch.cuda.Stream(device=device)
                self._prefetch_stream = torch.cuda.Stream(device=device)
                self._slot_free_events = [torch.cuda.Event(), torch.cuda.Event()]
                self._d2h_events = []
                self._h2d_events = []
        if is_cuda and len(self._d2h_events) < num_slots:
            with torch.cuda.device(device):
                while len(self._d2h_events) < num_slots:
                    self._d2h_events.append(torch.cuda.Event())
                    self._h2d_events.append(torch.cuda.Event())
        self._device = device
        self._slot_bytes = aligned_slot
        self._num_slots = num_slots

    def release_staging(self) -> None:
        """Drop transient GPU staging buffers when a step has zero offload layers."""
        self._wait_for_archive_copy(0)
        self._wait_for_archive_copy(1)
        self._archive_bounce.clear()
        self._staging_gpu.clear()
        self._in_flight_d2h.clear()
        self._in_flight_d2h_bytes = 0
        self._slot_records.clear()
        self._slot_used_bytes.clear()
        self._slot_prefetched.clear()

    def begin_step(self) -> None:
        self._slot_records.clear()
        self._slot_used_bytes.clear()
        self._slot_prefetched.clear()
        self._in_flight_d2h.clear()
        self._in_flight_d2h_bytes = 0
        if self._device is not None and self._device.type == "cuda" and self._slot_free_events:
            stream = torch.cuda.current_stream(self._device)
            for evt in self._slot_free_events:
                evt.record(stream)

    def host_sub_slice(self, slot_id: int, sub_offset: int, nbytes: int) -> torch.Tensor:
        assert self._slab is not None and 0 <= slot_id < self._num_slots
        assert sub_offset >= 0 and sub_offset + nbytes <= self._slot_bytes
        start = slot_id * self._slot_bytes + sub_offset
        return self._slab[start : start + nbytes]

    def _wait_for_archive_copy(self, ring_idx: int) -> None:
        if (event := self._archive_copies[ring_idx]) is not None:
            event.synchronize()
            self._archive_copies[ring_idx] = None

    def launch_d2h(
        self, slot_id: int, sub_offset: int, tensor: torch.Tensor, expected_nbytes: int
    ) -> torch.Tensor | bytes | BF16Archive:
        """Save a contiguous root tensor in the raw slab or encode it on the host."""
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes != expected_nbytes:
            raise RuntimeError(
                f"TapeSAC offload size mismatch for slot {slot_id}: tensor has {nbytes} B, expected {expected_nbytes} B."
            )
        src_u8 = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        if self._archive_bounce:
            self._wait_for_archive_copy(0)
            raw = self._archive_bounce[0][:nbytes]
            raw.copy_(src_u8)
            if tensor.dtype == torch.bfloat16:
                return BF16Archive.pack(raw.numpy())
            return raw.numpy().tobytes()
        host_dst = self.host_sub_slice(slot_id, sub_offset, nbytes)
        if tensor.is_cuda and self._offload_stream is not None:
            # Byte-bounded in-flight D2H backpressure: keeps <=2 full layer payloads in flight so CUDACachingAllocator
            # reclaims record_stream blocks promptly even when 1 layer offloads 4-5 distinct tensors.
            max_in_flight_bytes = max(2 * self._slot_bytes, MIN_IN_FLIGHT_D2H_BYTES)
            while self._in_flight_d2h and self._in_flight_d2h[0][0].query():
                _, freed_b = self._in_flight_d2h.pop(0)
                self._in_flight_d2h_bytes = max(0, self._in_flight_d2h_bytes - freed_b)
            while self._in_flight_d2h and (self._in_flight_d2h_bytes + nbytes > max_in_flight_bytes):
                oldest_evt, oldest_b = self._in_flight_d2h.pop(0)
                oldest_evt.synchronize()
                self._in_flight_d2h_bytes = max(0, self._in_flight_d2h_bytes - oldest_b)
            compute_stream = torch.cuda.current_stream(tensor.device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(compute_stream)
            done_evt = torch.cuda.Event()
            offload_stream = self._offload_stream
            offload_stream.wait_event(ready_evt)
            with torch.cuda.stream(offload_stream):
                host_dst.copy_(src_u8, non_blocking=True)
                done_evt.record(offload_stream)
                self._d2h_events[slot_id].record(offload_stream)
            tensor.record_stream(offload_stream)
            self._in_flight_d2h.append((done_evt, nbytes))
            self._in_flight_d2h_bytes += nbytes
        else:
            host_dst.copy_(src_u8)
        return host_dst

    def register_record(self, slot_id: int, record: _OffloadedRecord) -> None:
        self._slot_records.setdefault(slot_id, []).append(record)
        end = _align_up_offload(record.sub_offset + record.nbytes)
        if end > self._slot_used_bytes.get(slot_id, 0):
            self._slot_used_bytes[slot_id] = min(end, self._slot_bytes)

    def mark_ring_slot_free(self, ring_idx: int) -> None:
        """Record on ``compute_stream`` that backward finished all reads of ``staging_gpu[ring_idx]``."""
        if self._device is not None and self._device.type == "cuda" and self._slot_free_events:
            self._slot_free_events[ring_idx & 1].record(torch.cuda.current_stream(self._device))

    def prefetch_slot(self, slot_id: int, *, release_previous: bool = False) -> None:
        """Launch ONE contiguous non-blocking H2D DMA burst for all offloaded tensors in layer ``slot_id``."""
        if slot_id in self._slot_prefetched:
            return
        records = self._slot_records.get(slot_id)
        used_bytes = self._slot_used_bytes.get(slot_id, 0)
        if not records or used_bytes <= 0:
            return
        ring_idx = slot_id & 1
        if release_previous:
            self.mark_ring_slot_free(ring_idx)
        if self._archive_bounce:
            self._wait_for_archive_copy(ring_idx)
            host_src = self._archive_bounce[ring_idx][:used_bytes]
            for rec in records:
                dst = memoryview(host_src.numpy())[rec.sub_offset : rec.sub_offset + rec.nbytes]
                if isinstance(rec.host_payload, BF16Archive):
                    rec.host_payload.unpack_into(dst)
                else:
                    assert isinstance(rec.host_payload, bytes)
                    dst[:] = rec.host_payload
        else:
            host_src = self.host_sub_slice(slot_id, 0, used_bytes)
        dst_u8 = self._staging_gpu[ring_idx][:used_bytes]
        dev = records[0].device
        if dev.type == "cuda" and self._prefetch_stream is not None:
            pf_stream = self._prefetch_stream
            if not self._archive_bounce:
                pf_stream.wait_event(self._d2h_events[slot_id])
            pf_stream.wait_event(self._slot_free_events[ring_idx])
            with torch.cuda.stream(pf_stream):
                dst_u8.copy_(host_src, non_blocking=True)
                self._h2d_events[slot_id].record(pf_stream)
            if self._archive_bounce:
                self._archive_copies[ring_idx] = self._h2d_events[slot_id]
        else:
            dst_u8.copy_(host_src)
        for rec in records:
            sub_u8 = dst_u8[rec.sub_offset : rec.sub_offset + rec.nbytes]
            typed_view = sub_u8.view(rec.dtype)
            # ``as_strided`` takes an absolute element offset into ``_staging_gpu[ring_idx]``'s backing storage,
            # NOT a relative offset from ``typed_view``; preserve ``typed_view.storage_offset()``!
            rec.gpu_view = typed_view.as_strided(rec.shape, rec.stride, int(typed_view.storage_offset()))
            rec.prefetched = True
        self._slot_prefetched.add(slot_id)

    def materialize_slot(self, record: _OffloadedRecord) -> torch.Tensor:
        """Wait on the layer's H2D event (0.0 ms when prefetched 1 layer ahead) and return this tensor's GPU view."""
        if not record.prefetched:
            self.prefetch_slot(record.slot_id)
        assert record.gpu_view is not None
        if record.device.type == "cuda" and self._prefetch_stream is not None:
            torch.cuda.current_stream(record.device).wait_event(self._h2d_events[record.slot_id])
        return record.gpu_view


class _OffloadedRecord:
    """Shared handle for one offloaded sub-tensor packed at ``sub_offset`` inside layer ``slot_id``."""

    __slots__ = (
        "pool",
        "slot_id",
        "sub_offset",
        "shape",
        "stride",
        "dtype",
        "nbytes",
        "device",
        "host_payload",
        "gpu_view",
        "prefetched",
    )

    def __init__(
        self,
        pool: _PinnedHostOffloadPool,
        slot_id: int,
        sub_offset: int,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        dtype: torch.dtype,
        nbytes: int,
        device: torch.device,
    ) -> None:
        self.pool = pool
        self.slot_id = slot_id
        self.sub_offset = sub_offset
        self.shape = shape
        self.stride = stride
        self.dtype = dtype
        self.nbytes = nbytes
        self.device = device
        self.host_payload: torch.Tensor | bytes | BF16Archive | None = None
        self.gpu_view: torch.Tensor | None = None
        self.prefetched: bool = False

    def ensure_d2h_launched(self, root_tensor: torch.Tensor | None) -> None:
        if self.host_payload is None:
            assert root_tensor is not None
            self.host_payload = self.pool.launch_d2h(self.slot_id, self.sub_offset, root_tensor, self.nbytes)
            self.pool.register_record(self.slot_id, self)

    def materialize(self) -> torch.Tensor:
        return self.pool.materialize_slot(self)


class _OffloadToken:
    """Lightweight placeholder returned by ``TapeSACRegion._pack`` for an offloaded saved tensor."""

    __slots__ = ("record", "shape", "stride", "offset")

    def __init__(
        self,
        record: _OffloadedRecord,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        offset: int,
    ) -> None:
        self.record = record
        self.shape = shape
        self.stride = stride
        self.offset = offset


class _TensorHandle:
    """Reference to an input captured by a replay recipe: a kept tensor, a chained recipe, or an offloaded record."""

    __slots__ = (
        "_tensor",
        "_recipe",
        "_offload_record",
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
        offload_record: _OffloadedRecord | None = None,
        output_idx: int = 0,
        shape: tuple[int, ...] = (),
        stride: tuple[int, ...] = (),
        offset: int = 0,
        is_free_to_capture: bool = False,
    ) -> None:
        self._tensor = tensor
        self._recipe = recipe
        self._offload_record = offload_record
        self._output_idx = output_idx
        self._shape = shape
        self._stride = stride
        self._offset = offset
        self.is_recipe = recipe is not None
        self.is_free_to_capture = is_free_to_capture or (recipe is not None) or (offload_record is not None)

    def mark_packed(self) -> None:
        if self._recipe is not None:
            self._recipe.mark_packed()

    def materialize(self) -> torch.Tensor:
        if self._offload_record is not None:
            base = self._offload_record.materialize()
            return _reapply_view(base, self._shape, self._stride, self._offset)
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
    """Return a view over ``base``'s storage matching ``(shape, stride, storage_offset)`` relative to ``base``'s start."""
    if base.shape == shape and base.stride() == stride and storage_offset == 0:
        return base
    return torch.as_strided(base, shape, stride, int(base.storage_offset()) + storage_offset)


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

    def __init__(
        self,
        *,
        dry_run: bool = False,
        offload_pool: _PinnedHostOffloadPool | None = None,
        offload_slot_id: int = -1,
        retain_offload_bytes: int = 0,
    ) -> None:
        self.dry_run = dry_run
        self.evict_enabled = not dry_run
        self._offload_pool = offload_pool
        self._offload_slot_id = offload_slot_id
        self._offload_budget = offload_pool._slot_bytes if offload_pool is not None else 0
        self._retain_offload_bytes = retain_offload_bytes
        self._retained_offload_refs: list[torch.Tensor] = []
        self._offload_cursor: int = 0
        self._auto_offload_min_bytes: int = 0
        self._registry: dict[tuple[int, int, torch.dtype], tuple[_ReplayRecipe | None, int]] = {}
        self._offload_registry: dict[tuple[int, int, torch.dtype], tuple[_OffloadedRecord, torch.Tensor | None]] = {}
        self._kept_keys: set[tuple[int, int, torch.dtype]] = set()
        self._live_refs: list[torch.Tensor] = []
        self._evicted_storages: set[int] = set()
        self._offload_storages: set[int] = set()
        self.evictable_bytes: int = 0
        self.offloadable_bytes: int = 0
        self.evicted_count: int = 0
        self._hooks: torch.autograd.graph.saved_tensors_hooks | None = None

    def mark_kept(self, tensor: torch.Tensor) -> None:
        """Mark ``tensor``'s storage as already retained in VRAM (e.g. layer input residual)."""
        if tensor.numel() == 0:
            return
        self._kept_keys.add(_tensor_storage_key(tensor))
        self._live_refs.append(tensor)

    @contextlib.contextmanager
    def auto_offload_large(self, *, min_bytes: int) -> Iterator[None]:
        """While active inside ``TIER_1_OFFLOAD``, automatically offload any newly-created large contiguous saved
        tensor >= ``min_bytes`` (e.g. FlashAttention ``attn_out`` saved before returning to caller)."""
        if self.dry_run or self._offload_pool is None or self._offload_slot_id < 0 or min_bytes <= 0:
            yield
            return
        prev = self._auto_offload_min_bytes
        self._auto_offload_min_bytes = int(min_bytes)
        try:
            yield
        finally:
            self._auto_offload_min_bytes = prev

    def register_offload(self, tensor: torch.Tensor) -> None:
        """Mark a large contiguous intermediate (e.g. ``qkvg``, ``attn_raw``, ``o_proj``, ``gate_up``, ``down_proj``)
        as eligible for packed multi-tensor PCIe pinned-host offload. In ``dry_run`` (Step-2 calibration), accumulates
        aligned byte size without offloading; in ``TIER_1_OFFLOAD``, packs sub-tensors sequentially inside the layer's
        pinned slot so backward prefetches the whole layer in one contiguous H2D burst."""
        if tensor.numel() == 0 or not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return
        storage_nbytes = int(tensor.untyped_storage().nbytes())
        if storage_nbytes != tensor.numel() * tensor.element_size():
            return
        key = (int(tensor.untyped_storage().data_ptr()), storage_nbytes, tensor.dtype)
        if key in self._kept_keys or key in self._offload_registry:
            return
        aligned_nbytes = _align_up_offload(storage_nbytes)
        if self.dry_run:
            if key[0] not in self._offload_storages:
                self._offload_storages.add(key[0])
                self.offloadable_bytes += aligned_nbytes
            return
        if self._offload_pool is None or self._offload_slot_id < 0:
            return
        if aligned_nbytes > self._offload_budget:
            return
        # Retaining a tensor must not admit copies the original slot could not fit.
        self._offload_budget -= aligned_nbytes
        if aligned_nbytes <= self._retain_offload_bytes and key not in self._registry:
            self._retain_offload_bytes -= aligned_nbytes
            self._kept_keys.add(key)
            # Keep the storage key live even across end_subblock().
            self._retained_offload_refs.append(tensor)
            return
        record = _OffloadedRecord(
            pool=self._offload_pool,
            slot_id=self._offload_slot_id,
            sub_offset=self._offload_cursor,
            shape=tuple(tensor.shape),
            stride=tensor.stride(),
            dtype=tensor.dtype,
            nbytes=storage_nbytes,
            device=tensor.device,
        )
        self._offload_cursor += aligned_nbytes
        self._offload_registry[key] = (record, tensor)
        self._live_refs.append(tensor)

    def capture(self, tensor: torch.Tensor) -> _TensorHandle:
        """Capture ``tensor`` for a downstream recipe: chains onto its registered recipe or offload record if one
        exists, otherwise captures the raw tensor directly."""
        if tensor.numel() > 0:
            key = _tensor_storage_key(tensor)
            offload_entry = self._offload_registry.get(key)
            if offload_entry is not None:
                offload_rec, root_tensor = offload_entry
                offload_rec.ensure_d2h_launched(root_tensor)
                return _TensorHandle(
                    offload_record=offload_rec,
                    shape=tuple(tensor.shape),
                    stride=tensor.stride(),
                    offset=int(tensor.storage_offset()),
                    is_free_to_capture=True,
                )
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
        if (
            self._auto_offload_min_bytes > 0
            and key not in self._offload_registry
            and key not in self._registry
            and key not in self._kept_keys
            and key[1] >= self._auto_offload_min_bytes
            and tensor.is_contiguous()
            and tensor.storage_offset() == 0
            and key[1] == tensor.numel() * tensor.element_size()
        ):
            self.register_offload(tensor)
        offload_entry = self._offload_registry.get(key)
        if offload_entry is not None:
            offload_rec, root_tensor = offload_entry
            offload_rec.ensure_d2h_launched(root_tensor)
            return _OffloadToken(
                record=offload_rec,
                shape=tuple(tensor.shape),
                stride=tensor.stride(),
                offset=int(tensor.storage_offset()),
            )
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
        if isinstance(packed, _OffloadToken):
            base = packed.record.materialize()
            return _reapply_view(base, packed.shape, packed.stride, packed.offset)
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
        residual) and already-created ``_PackedToken`` recipes. Frees Attention's evicted and already-launched
        offloaded tensors before MLP allocates ``gate_up``."""
        self._live_refs.clear()
        self._registry.clear()
        self._evicted_storages.clear()
        for key, (rec, root_tensor) in list(self._offload_registry.items()):
            if rec.host_payload is not None and root_tensor is not None:
                self._offload_registry[key] = (rec, None)

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            if self._hooks is not None:
                self._hooks.__exit__(exc_type, exc_val, exc_tb)
                self._hooks = None
        finally:
            stack = getattr(_tls, "region_stack", None)
            if stack and stack[-1] is self:
                stack.pop()
            # Release all live tensor pins and lookup tables immediately so evicted/offloaded storages free now.
            self._live_refs.clear()
            self._registry.clear()
            self._offload_registry.clear()
            self._kept_keys.clear()
            self._retained_offload_refs.clear()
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
            local.layer_offload_bytes,
            -local.host_offload_budget_bytes,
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
        layer_offload_bytes=reduced[12],
        host_offload_budget_bytes=-reduced[13],
    )


# Maximum retained Pareto frontier states per layer in heterogeneous 3D DP before conservative ceiling bucketing.
_LAMINAR_DP_MAX_FRONTIER = 128
_LAMINAR_DP_COST_EPS = 1e-12


@dataclass(frozen=True)
class LaminarLayerCost:
    """Per-layer activation footprint and overhead profile for laminar LIFO DP tier planning."""

    vram_bytes: int
    host_bytes: int
    recompute_cost: float
    offload_cost: float
    keep_cost: float = 0.0
    offload_vram_bytes: int = 0
    recompute_vram_bytes: int = 0
    keep_tier: LayerTier = LayerTier.TIER_0
    offload_tier: LayerTier = LayerTier.TIER_1_OFFLOAD
    recompute_tier: LayerTier = LayerTier.TIER_F
    extra_tiers: tuple[tuple[LayerTier, int, int, float], ...] = ()


@dataclass(frozen=True)
class LaminarDPResult:
    """Resolved per-layer tier assignment from the laminar LIFO tree-knapsack DP planner."""

    tiers: tuple[LayerTier, ...]
    total_cost: float
    vram_bytes: int
    host_bytes: int
    feasible: bool
    states_evaluated: int


def _normalize_laminar_layer_options(
    spec: LaminarLayerCost | tuple[int, int, float, float],
) -> tuple[LayerTier, tuple[tuple[LayerTier, int, int, float], ...]]:
    """Convert a layer cost spec into ``(fallback_tier, ((tier, vram, host, cost), ...))``."""
    if isinstance(spec, LaminarLayerCost):
        recompute_tier = spec.recompute_tier
        raw_options: list[tuple[LayerTier, int, int, float]] = [
            (spec.keep_tier, max(0, int(spec.vram_bytes)), 0, float(spec.keep_cost)),
            (
                spec.offload_tier,
                max(0, int(spec.offload_vram_bytes)),
                max(0, int(spec.host_bytes)),
                float(spec.offload_cost),
            ),
            (recompute_tier, max(0, int(spec.recompute_vram_bytes)), 0, float(spec.recompute_cost)),
        ]
        for tier, vram, host, cost in spec.extra_tiers:
            raw_options.append((tier, max(0, int(vram)), max(0, int(host)), float(cost)))
    else:
        vram_bytes, host_bytes, recompute_cost, offload_cost = spec
        recompute_tier = LayerTier.TIER_F
        raw_options = [
            (LayerTier.TIER_0, max(0, int(vram_bytes)), 0, 0.0),
            (LayerTier.TIER_1_OFFLOAD, 0, max(0, int(host_bytes)), float(offload_cost)),
            (LayerTier.TIER_F, 0, 0, float(recompute_cost)),
        ]

    # Deduplicate identical (tier, vram, host) options deterministically, keeping minimum cost.
    best_by_key: dict[tuple[LayerTier, int, int], float] = {}
    for tier, vram, host, cost in raw_options:
        if cost < 0.0 or not math.isfinite(cost):
            raise ValueError(f"Layer tier cost must be finite and non-negative, got {cost!r}.")
        key = (tier, vram, host)
        prev = best_by_key.get(key)
        if prev is None or cost < prev:
            best_by_key[key] = cost

    options = tuple((tier, vram, host, cost) for (tier, vram, host), cost in best_by_key.items())
    return recompute_tier, options


def _pareto_prune_3d(
    candidates: list[tuple[int, int, float, int, int, int, int]],
) -> list[tuple[int, int, float, int, int, int, int]]:
    """Exact 3D Pareto pruning over ``(v_key, h_key, cost)`` in ``O(K log K)``.

    State ``(v1, h1, c1)`` dominates ``(v2, h2, c2)`` iff ``v1 <= v2``, ``h1 <= h2``, and ``c1 <= c2``.
    """
    if len(candidates) <= 1:
        return candidates

    candidates.sort()
    kept: list[tuple[int, int, float, int, int, int, int]] = []
    frontier_h: list[int] = []
    frontier_c: list[float] = []
    bisect_right = bisect.bisect_right
    bisect_left = bisect.bisect_left

    for item in candidates:
        h_key = item[1]
        cost = item[2]
        idx = bisect_right(frontier_h, h_key) - 1
        if idx >= 0 and frontier_c[idx] <= cost + _LAMINAR_DP_COST_EPS:
            continue
        kept.append(item)
        pos = bisect_left(frontier_h, h_key)
        end = pos
        n_frontier = len(frontier_h)
        while end < n_frontier and frontier_c[end] >= cost - _LAMINAR_DP_COST_EPS:
            end += 1
        frontier_h[pos:end] = [h_key]
        frontier_c[pos:end] = [cost]

    return kept


def _solve_homogeneous_laminar_dp(
    num_layers: int,
    options: tuple[tuple[LayerTier, int, int, float], ...],
    fallback_tier: LayerTier,
    vram_budget_bytes: int,
    host_budget_bytes: int,
) -> LaminarDPResult:
    """Exact fast path for homogeneous decoder stacks with at most one host-offload tier."""
    v_opts = [(tier, vram, cost) for tier, vram, host, cost in options if host == 0]
    h_opts = [(tier, vram, host, cost) for tier, vram, host, cost in options if host > 0]
    h_opt = h_opts[0] if h_opts else None

    # Closed-form O(N) path when HBM has at most two tiers (e.g. keep_vram vs recompute).
    if len(v_opts) <= 2:
        max_off = 0
        if h_opt is not None:
            _, v_off, h_off, _ = h_opt
            max_off = min(num_layers, host_budget_bytes // h_off)
            if v_off > 0:
                max_off = min(max_off, vram_budget_bytes // v_off)

        best_key: tuple[float, int, int] | None = None
        best_counts: tuple[tuple[LayerTier, int], ...] = ()
        states_eval = 0

        for n_off in range(max_off + 1):
            rem_n = num_layers - n_off
            v_off_used = n_off * h_opt[1] if h_opt is not None else 0
            h_off_used = n_off * h_opt[2] if h_opt is not None else 0
            c_off_used = n_off * h_opt[3] if h_opt is not None else 0.0
            v_rem = vram_budget_bytes - v_off_used

            if rem_n == 0:
                states_eval += 1
                cand_key = (c_off_used, v_off_used, h_off_used)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_counts = ((h_opt[0], n_off),) if h_opt is not None and n_off > 0 else ()
                continue

            if not v_opts:
                continue

            if len(v_opts) == 1:
                t_a, v_a, c_a = v_opts[0]
                if rem_n * v_a <= v_rem:
                    states_eval += 1
                    cand_key = (c_off_used + rem_n * c_a, v_off_used + rem_n * v_a, h_off_used)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_counts = (
                            ((t_a, rem_n), (h_opt[0], n_off)) if h_opt is not None and n_off > 0 else ((t_a, rem_n),)
                        )
                continue

            # Two HBM options: order so v_lo <= v_hi.
            (t_lo, v_lo, c_lo), (t_hi, v_hi, c_hi) = sorted(v_opts, key=lambda o: (o[1], o[2]))
            if rem_n * v_lo > v_rem:
                continue
            dv = v_hi - v_lo
            max_hi = rem_n if dv == 0 else min(rem_n, (v_rem - rem_n * v_lo) // dv)
            # Linear objective over n_hi in [0, max_hi] attains its minimum at an endpoint.
            for n_hi in (0, max_hi):
                n_lo = rem_n - n_hi
                states_eval += 1
                tot_v = v_off_used + n_lo * v_lo + n_hi * v_hi
                tot_c = c_off_used + n_lo * c_lo + n_hi * c_hi
                cand_key = (tot_c, tot_v, h_off_used)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    parts: list[tuple[LayerTier, int]] = []
                    if n_lo > 0:
                        parts.append((t_lo, n_lo))
                    if h_opt is not None and n_off > 0:
                        parts.append((h_opt[0], n_off))
                    if n_hi > 0:
                        parts.append((t_hi, n_hi))
                    best_counts = tuple(parts)

        if best_key is None:
            return LaminarDPResult(
                tiers=(fallback_tier,) * num_layers,
                total_cost=math.inf,
                vram_bytes=0,
                host_bytes=0,
                feasible=False,
                states_evaluated=states_eval,
            )
        tiers_out: list[LayerTier] = []
        for tier, count in best_counts:
            tiers_out.extend([tier] * count)
        return LaminarDPResult(
            tiers=tuple(tiers_out),
            total_cost=best_key[0],
            vram_bytes=best_key[1],
            host_bytes=best_key[2],
            feasible=True,
            states_evaluated=states_eval,
        )

    # Exact 2D (vram, cost) Pareto frontier over HBM-only options, then combine with n_off via binary search.
    zero_counts = (0,) * len(v_opts)
    frontiers: list[list[tuple[int, float, tuple[int, ...]]]] = [[(0, 0.0, zero_counts)]]
    frontier_vs: list[list[int]] = [[0]]
    states_eval = 1

    for _ in range(num_layers):
        prev = frontiers[-1]
        best_by_v: dict[int, tuple[float, tuple[int, ...]]] = {}
        for v, cost, counts in prev:
            for opt_i, (_, dv, dc) in enumerate(v_opts):
                nv = v + dv
                if nv <= vram_budget_bytes:
                    nc = cost + dc
                    existing = best_by_v.get(nv)
                    if existing is None or nc < existing[0] - _LAMINAR_DP_COST_EPS:
                        best_by_v[nv] = (nc, counts[:opt_i] + (counts[opt_i] + 1,) + counts[opt_i + 1 :])
        states_eval += len(best_by_v)
        kept: list[tuple[int, float, tuple[int, ...]]] = []
        kept_v: list[int] = []
        best_c = math.inf
        for nv in sorted(best_by_v):
            nc, new_counts = best_by_v[nv]
            if nc < best_c - _LAMINAR_DP_COST_EPS:
                best_c = nc
                kept.append((nv, nc, new_counts))
                kept_v.append(nv)
        frontiers.append(kept)
        frontier_vs.append(kept_v)

    best_key = None
    best_hbm_counts: tuple[int, ...] = zero_counts
    best_n_off = 0

    if h_opt is None:
        if frontiers[num_layers]:
            v_hbm, c_hbm, counts = frontiers[num_layers][-1]
            best_key = (c_hbm, v_hbm, 0)
            best_hbm_counts = counts
    else:
        _, v_off, h_off, c_off = h_opt
        max_off = min(num_layers, host_budget_bytes // h_off)
        if v_off > 0:
            max_off = min(max_off, vram_budget_bytes // v_off)
        for n_off in range(max_off + 1):
            v_rem = vram_budget_bytes - n_off * v_off
            rem_n = num_layers - n_off
            f_v = frontier_vs[rem_n]
            if not f_v:
                continue
            idx = bisect.bisect_right(f_v, v_rem) - 1
            if idx < 0:
                continue
            v_hbm, c_hbm, counts = frontiers[rem_n][idx]
            cand_key = (c_hbm + n_off * c_off, v_hbm + n_off * v_off, n_off * h_off)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_hbm_counts = counts
                best_n_off = n_off

    if best_key is None:
        return LaminarDPResult(
            tiers=(fallback_tier,) * num_layers,
            total_cost=math.inf,
            vram_bytes=0,
            host_bytes=0,
            feasible=False,
            states_evaluated=states_eval,
        )

    tiers_out = []
    for (tier, _, _), count in zip(v_opts, best_hbm_counts, strict=True):
        if count > 0:
            tiers_out.extend([tier] * count)
    if h_opt is not None and best_n_off > 0:
        tiers_out.extend([h_opt[0]] * best_n_off)

    return LaminarDPResult(
        tiers=tuple(tiers_out),
        total_cost=best_key[0],
        vram_bytes=best_key[1],
        host_bytes=best_key[2],
        feasible=True,
        states_evaluated=states_eval,
    )


def _solve_laminar_tier_dp(
    layers: Sequence[LaminarLayerCost | tuple[int, int, float, float]],
    vram_budget_bytes: int,
    host_budget_bytes: int,
    *,
    max_frontier_states: int = _LAMINAR_DP_MAX_FRONTIER,
) -> LaminarDPResult:
    """Solve the exact minimum-overhead laminar LIFO tier assignment under VRAM and host-pinned budgets.

    Each decoder layer ``0 .. N-1`` is pushed onto the activation tape in forward and popped in LIFO order
    during backward, so live VRAM and host-pinned bytes accumulate across all ``N`` nested layers while
    latency/recompute overheads sum additively.

    Exact 3D Pareto pruning over ``(cum_vram, cum_host, total_cost)`` discards strictly dominated prefixes
    without losing optimality. For homogeneous stacks, an exact count/2D-frontier fast path runs in sub-ms;
    for large heterogeneous stacks, conservative ceiling bucketing activates only if the exact frontier
    exceeds ``max_frontier_states`` while always checking exact unquantized bytes against the budgets.
    """
    n_layers = len(layers)
    if n_layers == 0:
        return LaminarDPResult(
            tiers=(),
            total_cost=0.0,
            vram_bytes=0,
            host_bytes=0,
            feasible=True,
            states_evaluated=1,
        )

    normalized = [_normalize_laminar_layer_options(spec) for spec in layers]
    fallback_tiers = tuple(item[0] for item in normalized)
    layer_options = [item[1] for item in normalized]

    if vram_budget_bytes < 0 or host_budget_bytes < 0:
        return LaminarDPResult(
            tiers=fallback_tiers,
            total_cost=math.inf,
            vram_bytes=0,
            host_bytes=0,
            feasible=False,
            states_evaluated=0,
        )

    # Homogeneous fast path: identical layer profiles with at most one host-offload option.
    first_opts = layer_options[0]
    if all(opts == first_opts for opts in layer_options) and sum(1 for opt in first_opts if opt[2] > 0) <= 1:
        return _solve_homogeneous_laminar_dp(
            n_layers,
            first_opts,
            fallback_tiers[0],
            vram_budget_bytes,
            host_budget_bytes,
        )

    # Suffix maximum resource bounds for exact slack clamping: any prefix whose usage plus the maximum
    # possible suffix usage still fits inside the budget cannot overflow and collapses to key 0.
    rem_v = [0] * (n_layers + 1)
    rem_h = [0] * (n_layers + 1)
    for i in range(n_layers - 1, -1, -1):
        rem_v[i] = rem_v[i + 1] + max(opt[1] for opt in layer_options[i])
        rem_h[i] = rem_h[i + 1] + max(opt[2] for opt in layer_options[i])

    # State tuple: (v_key, h_key, total_cost, prev_idx, chosen_tier_int, true_vram, true_host)
    frontier: list[tuple[int, int, float, int, int, int, int]] = [(0, 0, 0.0, -1, int(fallback_tiers[0]), 0, 0)]
    tables: list[list[tuple[int, int, float, int, int, int, int]]] = []
    states_eval = 1
    v_unit = 1
    h_unit = 1

    for i, opts in enumerate(layer_options):
        int_opts = [(int(tier), dv, dh, dc) for tier, dv, dh, dc in opts]
        slack_v = vram_budget_bytes - rem_v[i + 1]
        slack_h = host_budget_bytes - rem_h[i + 1]
        candidates: list[tuple[int, int, float, int, int, int, int]] = []
        append = candidates.append

        if v_unit == 1 and h_unit == 1:
            for prev_idx, state in enumerate(frontier):
                cur_cost = state[2]
                true_v = state[5]
                true_h = state[6]
                for tier_int, dv, dh, dc in int_opts:
                    nv = true_v + dv
                    if nv > vram_budget_bytes:
                        continue
                    nh = true_h + dh
                    if nh > host_budget_bytes:
                        continue
                    vk = 0 if nv <= slack_v else nv
                    hk = 0 if nh <= slack_h else nh
                    append((vk, hk, cur_cost + dc, prev_idx, tier_int, nv, nh))
        else:
            for prev_idx, state in enumerate(frontier):
                cur_cost = state[2]
                true_v = state[5]
                true_h = state[6]
                for tier_int, dv, dh, dc in int_opts:
                    nv = true_v + dv
                    if nv > vram_budget_bytes:
                        continue
                    nh = true_h + dh
                    if nh > host_budget_bytes:
                        continue
                    vk = 0 if nv <= slack_v else ((nv + v_unit - 1) // v_unit) * v_unit
                    hk = 0 if nh <= slack_h else ((nh + h_unit - 1) // h_unit) * h_unit
                    append((vk, hk, cur_cost + dc, prev_idx, tier_int, nv, nh))

        states_eval += len(candidates)
        if not candidates:
            return LaminarDPResult(
                tiers=fallback_tiers,
                total_cost=math.inf,
                vram_bytes=0,
                host_bytes=0,
                feasible=False,
                states_evaluated=states_eval,
            )

        kept = _pareto_prune_3d(candidates)
        if max_frontier_states > 0 and len(kept) > max_frontier_states:
            v_unit = max(v_unit * 2, max(1, vram_budget_bytes // 16))
            h_unit = max(h_unit * 2, max(1, host_budget_bytes // 16))
            re_cands = [
                (
                    0 if st[5] <= slack_v else ((st[5] + v_unit - 1) // v_unit) * v_unit,
                    0 if st[6] <= slack_h else ((st[6] + h_unit - 1) // h_unit) * h_unit,
                    st[2],
                    st[3],
                    st[4],
                    st[5],
                    st[6],
                )
                for st in kept
            ]
            kept = _pareto_prune_3d(re_cands)

        frontier = kept
        tables.append(frontier)

    best_idx = min(range(len(frontier)), key=lambda idx: (frontier[idx][2], frontier[idx][5], frontier[idx][6]))
    best_state = frontier[best_idx]

    tiers_rev: list[LayerTier] = []
    ptr = best_idx
    for tbl in reversed(tables):
        st = tbl[ptr]
        tiers_rev.append(LayerTier(st[4]))
        ptr = st[3]
    tiers_rev.reverse()

    dp_result = LaminarDPResult(
        tiers=tuple(tiers_rev),
        total_cost=best_state[2],
        vram_bytes=best_state[5],
        host_bytes=best_state[6],
        feasible=True,
        states_evaluated=states_eval,
    )

    # When conservative ceiling bucketing activated on a large heterogeneous stack, verify that
    # a fast greedy pass cannot improve on the bucketed DP solution.
    if v_unit > 1 or h_unit > 1:
        greedy_tiers = list(fallback_tiers)
        # Start from the minimum-resource option per layer, then greedily upgrade by cost saved per byte.
        base_opts = [min(opts, key=lambda o: (o[1], o[2], o[3])) for opts in layer_options]
        g_v = sum(o[1] for o in base_opts)
        g_h = sum(o[2] for o in base_opts)
        if g_v <= vram_budget_bytes and g_h <= host_budget_bytes:
            chosen = list(base_opts)
            # Phase 1: upgrade using VRAM-only options ranked by cost saved per extra VRAM byte.
            v_upgrades: list[tuple[float, int, tuple[LayerTier, int, int, float]]] = []
            for idx_l, opts in enumerate(layer_options):
                cur = chosen[idx_l]
                for opt in opts:
                    dv = opt[1] - cur[1]
                    if opt[2] == cur[2] and dv > 0 and opt[3] < cur[3]:
                        v_upgrades.append(((cur[3] - opt[3]) / dv, idx_l, opt))
            v_upgrades.sort(key=lambda item: (-item[0], item[1]))
            for _, idx_l, opt in v_upgrades:
                cur = chosen[idx_l]
                dv = opt[1] - cur[1]
                if opt[3] < cur[3] and g_v + dv <= vram_budget_bytes:
                    chosen[idx_l] = opt
                    g_v += dv
            # Phase 2: upgrade remaining layers using host-offload options ranked by cost saved per extra host byte.
            h_upgrades: list[tuple[float, int, tuple[LayerTier, int, int, float]]] = []
            for idx_l, opts in enumerate(layer_options):
                cur = chosen[idx_l]
                for opt in opts:
                    dh = opt[2] - cur[2]
                    if dh > 0 and opt[3] < cur[3]:
                        h_upgrades.append(((cur[3] - opt[3]) / dh, idx_l, opt))
            h_upgrades.sort(key=lambda item: (-item[0], item[1]))
            for _, idx_l, opt in h_upgrades:
                cur = chosen[idx_l]
                dv = opt[1] - cur[1]
                dh = opt[2] - cur[2]
                if opt[3] < cur[3] and g_v + dv <= vram_budget_bytes and g_h + dh <= host_budget_bytes:
                    chosen[idx_l] = opt
                    g_v += dv
                    g_h += dh
            g_cost = sum(o[3] for o in chosen)
            greedy_tiers = [o[0] for o in chosen]
            if (g_cost, g_v, g_h) < (dp_result.total_cost, dp_result.vram_bytes, dp_result.host_bytes):
                return LaminarDPResult(
                    tiers=tuple(greedy_tiers),
                    total_cost=g_cost,
                    vram_bytes=g_v,
                    host_bytes=g_h,
                    feasible=True,
                    states_evaluated=states_eval,
                )

    return dp_result


def _resolve_tape_sac_plan_laminar_dp(
    reading: CalibrationReading,
    num_layers: int,
    *,
    is_ep: bool,
    allow_tier2: bool = True,
    attn_work_frac: float | None = None,
) -> TapeSACPlan:
    """Resolve the TapeSAC tier plan using exact laminar LIFO DP over VRAM and host-pinned budgets."""
    budget_bytes = tape_sac_budget_bytes(reading, is_ep=is_ep)
    baseline_peak = max(reading.head_phase_peak, reading.backward_peak, reading.peak)
    extra_budget = max(0, budget_bytes - baseline_peak)

    delta_t0 = max(0, reading.layer_t0_bytes - reading.layer_input_bytes)
    delta_t1 = max(0, min(reading.layer_t1_bytes, reading.layer_t0_bytes) - reading.layer_input_bytes)

    if extra_budget == 0 or delta_t0 == 0:
        return TapeSACPlan(
            tiers=(LayerTier.TIER_F,) * num_layers,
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
    v_off = DEFAULT_TIER1_OFFLOAD_WORK_FRAC
    delta_t2, v_t2 = _tier2_profile(
        reading,
        delta_t1=delta_t1,
        v_attn=v_attn,
        v_t1=v_t1,
        inverted_tier2=muse_glimmer_inverted_tier2_env_enabled(),
    )

    cost_t0 = 0.0
    cost_t1 = max(0.0, 1.0 - v_t1)
    cost_t2 = max(0.0, 1.0 - v_t2)
    cost_off = max(0.0, 1.0 - v_off)
    cost_tf = 1.0

    offload_slot_bytes = max(0, reading.layer_offload_bytes)
    offload_credit = min(delta_t1, int(OFFLOAD_CREDIT_FACTOR * offload_slot_bytes))
    delta_t1_off = max(0, delta_t1 - offload_credit)
    staging_overhead = 2 * offload_slot_bytes
    offload_eligible = (
        tape_sac_offload_env_enabled()
        and offload_slot_bytes > 0
        and offload_credit > 0
        and delta_t1_off < delta_t1
        and reading.host_offload_budget_bytes >= offload_slot_bytes
    )

    zero_recompute_base = max(reading.head_phase_peak, reading.backward_peak - reading.layer_t0_bytes)
    zero_recompute_budget = max(0, budget_bytes - zero_recompute_base)

    def _build_plan(
        dp_res: LaminarDPResult,
        *,
        staging: int,
        slot_bytes: int,
    ) -> tuple[float, TapeSACPlan] | None:
        if not dp_res.feasible:
            return None
        n0 = sum(1 for t in dp_res.tiers if t == LayerTier.TIER_0)
        n1 = sum(1 for t in dp_res.tiers if t == LayerTier.TIER_1)
        n2 = sum(1 for t in dp_res.tiers if t == LayerTier.TIER_2)
        nf = sum(1 for t in dp_res.tiers if t == LayerTier.TIER_F)
        n_off = sum(1 for t in dp_res.tiers if t == LayerTier.TIER_1_OFFLOAD)
        if staging > 0 and n_off == 0:
            return None
        extra_used = (staging if n_off > 0 else 0) + dp_res.vram_bytes
        if nf == 0 and n2 == 0:
            pred_peak = max(
                reading.head_phase_peak + extra_used,
                reading.backward_peak + extra_used - reading.layer_t0_bytes,
                reading.peak,
            )
        else:
            pred_peak = baseline_peak + extra_used
        if pred_peak > budget_bytes:
            return None
        if n_off > 0 and n_off * slot_bytes > reading.host_offload_budget_bytes:
            return None
        # Place Tier-F on early layers and higher tiers on later layers for LIFO backward scratch freeing.
        ordered_tiers = (
            (LayerTier.TIER_F,) * nf
            + (LayerTier.TIER_2,) * n2
            + (LayerTier.TIER_1_OFFLOAD,) * n_off
            + (LayerTier.TIER_1,) * n1
            + (LayerTier.TIER_0,) * n0
        )
        plan = TapeSACPlan(
            tiers=ordered_tiers,
            predicted_peak_bytes=pred_peak,
            budget_bytes=budget_bytes,
            extra_bytes=extra_used,
            counts=(n0, n1, n2, nf),
            n_offload=n_off,
            offload_slot_bytes=slot_bytes if n_off > 0 else 0,
        )
        return dp_res.total_cost, plan

    hbm_extra: list[tuple[LayerTier, int, int, float]] = []
    if delta_t1 < delta_t0:
        hbm_extra.append((LayerTier.TIER_1, delta_t1, 0, cost_t1))
    if allow_tier2 and delta_t2 > 0 and delta_t2 < delta_t1:
        hbm_extra.append((LayerTier.TIER_2, delta_t2, 0, cost_t2))

    # 1. HBM-only candidates (standard and zero-recompute regimes).
    hbm_spec = LaminarLayerCost(
        vram_bytes=delta_t0,
        host_bytes=0,
        recompute_cost=cost_tf,
        offload_cost=cost_tf,
        keep_cost=cost_t0,
        offload_tier=LayerTier.TIER_F,
        extra_tiers=tuple(hbm_extra),
    )
    hbm_candidates: list[tuple[float, TapeSACPlan]] = []
    cand = _build_plan(
        _solve_laminar_tier_dp([hbm_spec] * num_layers, extra_budget, 0),
        staging=0,
        slot_bytes=0,
    )
    if cand is not None:
        hbm_candidates.append(cand)

    if zero_recompute_budget > 0:
        zr_hbm_spec = LaminarLayerCost(
            vram_bytes=delta_t0,
            host_bytes=0,
            recompute_cost=cost_t1,
            offload_cost=cost_t1,
            keep_cost=cost_t0,
            offload_vram_bytes=delta_t1,
            recompute_vram_bytes=delta_t1,
            offload_tier=LayerTier.TIER_1,
            recompute_tier=LayerTier.TIER_1,
        )
        zr_cand = _build_plan(
            _solve_laminar_tier_dp([zr_hbm_spec] * num_layers, zero_recompute_budget, 0),
            staging=0,
            slot_bytes=0,
        )
        if zr_cand is not None:
            hbm_candidates.append(zr_cand)

    best_hbm = (
        min(hbm_candidates, key=lambda item: (item[0], item[1].predicted_peak_bytes)) if hbm_candidates else None
    )

    # 2. Offload-enabled candidates (only preferred if strictly beating HBM by > 1e-6, matching greedy policy).
    best_off: tuple[float, TapeSACPlan] | None = None
    if offload_eligible:
        off_candidates: list[tuple[float, TapeSACPlan]] = []
        if extra_budget > staging_overhead:
            off_spec = LaminarLayerCost(
                vram_bytes=delta_t0,
                host_bytes=offload_slot_bytes,
                recompute_cost=cost_tf,
                offload_cost=cost_off,
                keep_cost=cost_t0,
                offload_vram_bytes=delta_t1_off,
                extra_tiers=tuple(hbm_extra),
            )
            off_cand = _build_plan(
                _solve_laminar_tier_dp(
                    [off_spec] * num_layers,
                    extra_budget - staging_overhead,
                    reading.host_offload_budget_bytes,
                ),
                staging=staging_overhead,
                slot_bytes=offload_slot_bytes,
            )
            if off_cand is not None:
                off_candidates.append(off_cand)

        if zero_recompute_budget > staging_overhead:
            zr_off_spec = LaminarLayerCost(
                vram_bytes=delta_t0,
                host_bytes=offload_slot_bytes,
                recompute_cost=cost_t1,
                offload_cost=cost_off,
                keep_cost=cost_t0,
                offload_vram_bytes=delta_t1_off,
                recompute_vram_bytes=delta_t1,
                recompute_tier=LayerTier.TIER_1,
            )
            zr_off_cand = _build_plan(
                _solve_laminar_tier_dp(
                    [zr_off_spec] * num_layers,
                    zero_recompute_budget - staging_overhead,
                    reading.host_offload_budget_bytes,
                ),
                staging=staging_overhead,
                slot_bytes=offload_slot_bytes,
            )
            if zr_off_cand is not None:
                off_candidates.append(zr_off_cand)

        if off_candidates:
            best_off = min(off_candidates, key=lambda item: (item[0], item[1].predicted_peak_bytes))

    if best_off is not None and (best_hbm is None or best_off[0] < best_hbm[0] - 1e-6):
        return best_off[1]
    if best_hbm is not None:
        return best_hbm[1]

    return TapeSACPlan(
        tiers=(LayerTier.TIER_F,) * num_layers,
        predicted_peak_bytes=baseline_peak,
        budget_bytes=budget_bytes,
        extra_bytes=0,
        counts=(0, 0, 0, num_layers),
    )


def _resolve_tape_sac_plan(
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

    if tape_sac_laminar_dp_env_enabled():
        return _resolve_tape_sac_plan_laminar_dp(
            reading,
            num_layers,
            is_ep=is_ep,
            allow_tier2=allow_tier2,
            attn_work_frac=attn_work_frac,
        )

    budget_bytes = tape_sac_budget_bytes(reading, is_ep=is_ep)
    baseline_peak = max(reading.head_phase_peak, reading.backward_peak, reading.peak)
    extra_budget = max(0, budget_bytes - baseline_peak)

    delta_t0 = max(0, reading.layer_t0_bytes - reading.layer_input_bytes)
    delta_t1 = max(0, min(reading.layer_t1_bytes, reading.layer_t0_bytes) - reading.layer_input_bytes)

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
    delta_t2, v_t2 = _tier2_profile(
        reading,
        delta_t1=delta_t1,
        v_attn=v_attn,
        v_t1=v_t1,
        inverted_tier2=muse_glimmer_inverted_tier2_env_enabled(),
    )

    # Check whether Tier-2 lies strictly above the (F -> 1) chord on the (bytes, work_saved) upper convex hull.
    use_t2_first = allow_tier2 and delta_t2 > 0 and delta_t2 < delta_t1 and (v_t2 * delta_t1) > (v_t1 * delta_t2)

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
    hbm_plan = TapeSACPlan(
        tiers=tiers,
        predicted_peak_bytes=predicted_peak,
        budget_bytes=budget_bytes,
        extra_bytes=extra_used,
        counts=(n0, n1, n2, nf),
    )

    # Slack-bounded PCIe Gen5 Full-T1 Tier-Offload: only considered when HBM alone cannot avoid recompute (nf > 0 or
    # n2 > 0) and both host pinned budget and HBM staging headroom (2 * offload_slot_bytes) exist.
    offload_slot_bytes = max(0, reading.layer_offload_bytes)
    offload_credit = min(delta_t1, int(OFFLOAD_CREDIT_FACTOR * offload_slot_bytes))
    delta_t1_off = max(0, delta_t1 - offload_credit)
    staging_overhead = 2 * offload_slot_bytes
    if (
        (nf > 0 or n2 > 0)
        and tape_sac_offload_env_enabled()
        and offload_slot_bytes > 0
        and offload_credit > 0
        and delta_t1_off < delta_t1
        and reading.host_offload_budget_bytes >= offload_slot_bytes
        and extra_budget > staging_overhead
    ):
        max_host_layers = reading.host_offload_budget_bytes // offload_slot_bytes
        rem_o = extra_budget - staging_overhead
        n_off = (
            min(num_layers, max_host_layers, rem_o // delta_t1_off)
            if delta_t1_off > 0
            else min(num_layers, max_host_layers)
        )
        rem_o -= n_off * delta_t1_off
        nf_o = num_layers - n_off
        n1_o = 0
        n2_o = 0

        # Fill any leftover layers not covered by host budget with HBM Tier-1 / Tier-2.
        if nf_o > 0 and delta_t1 > 0 and rem_o >= delta_t1:
            move_f1 = min(nf_o, rem_o // delta_t1)
            nf_o -= move_f1
            n1_o += move_f1
            rem_o -= move_f1 * delta_t1
        if allow_tier2 and nf_o > 0 and delta_t2 > 0 and delta_t2 < delta_t1 and rem_o >= delta_t2:
            move_f2 = min(nf_o, rem_o // delta_t2)
            nf_o -= move_f2
            n2_o += move_f2
            rem_o -= move_f2 * delta_t2
        # If every layer avoids recompute (nf_o == n2_o == 0), upgrade Tier-Offload -> HBM Tier-1 with spare headroom.
        upgrade_step = delta_t1 - delta_t1_off
        if nf_o == 0 and n2_o == 0 and n_off > 0 and upgrade_step > 0:
            zero_recomp_base = max(reading.head_phase_peak, reading.backward_peak - reading.layer_t0_bytes)
            used_base = staging_overhead + n_off * delta_t1_off + n1_o * delta_t1
            spare = max(0, budget_bytes - zero_recomp_base - used_base)
            upgrade = min(n_off, spare // upgrade_step)
            n_off -= upgrade
            n1_o += upgrade

        if n_off > 0:
            v_off = DEFAULT_TIER1_OFFLOAD_WORK_FRAC
            w_hbm = n0 * 1.0 + n1 * v_t1 + n2 * v_t2
            w_off = n1_o * v_t1 + n_off * v_off + n2_o * v_t2
            if w_off > w_hbm + 1e-6:
                extra_o = staging_overhead + n1_o * delta_t1 + n_off * delta_t1_off + n2_o * delta_t2
                if nf_o == 0 and n2_o == 0:
                    pred_o = max(
                        reading.head_phase_peak + extra_o,
                        reading.backward_peak + extra_o - reading.layer_t0_bytes,
                        reading.peak,
                    )
                else:
                    pred_o = baseline_peak + extra_o
                tiers_o = (
                    (LayerTier.TIER_F,) * nf_o
                    + (LayerTier.TIER_2,) * n2_o
                    + (LayerTier.TIER_1_OFFLOAD,) * n_off
                    + (LayerTier.TIER_1,) * n1_o
                )
                return TapeSACPlan(
                    tiers=tiers_o,
                    predicted_peak_bytes=pred_o,
                    budget_bytes=budget_bytes,
                    extra_bytes=extra_o,
                    counts=(0, n1_o, n2_o, nf_o),
                    n_offload=n_off,
                    offload_slot_bytes=offload_slot_bytes,
                )

    return hbm_plan


def resolve_tape_sac_plan(
    reading: CalibrationReading,
    num_layers: int,
    *,
    is_ep: bool,
    allow_tier2: bool = True,
    attn_work_frac: float | None = None,
    is_sliding: Sequence[bool] | None = None,
) -> TapeSACPlan:
    """Plan within the calibrated memory budget, optionally preferring sliding layers for whole-layer recompute."""
    if is_sliding is not None and len(is_sliding) != max(num_layers, 0):
        raise ValueError("is_sliding must have one entry per decoder layer")
    plan = _resolve_tape_sac_plan(
        reading, num_layers, is_ep=is_ep, allow_tier2=allow_tier2, attn_work_frac=attn_work_frac
    )
    if is_sliding is None or not 0 < plan.counts[3] < num_layers or not any(is_sliding) or all(is_sliding):
        return plan

    order = sorted(range(num_layers), key=lambda index: not is_sliding[index])
    tiers = list(plan.tiers)
    for tier, index in zip(plan.tiers, order, strict=True):
        tiers[index] = tier
    return replace(plan, tiers=tuple(tiers))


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
        layer_offload_bytes=int(math.ceil(reading.layer_offload_bytes * token_ratio)),
        host_offload_budget_bytes=reading.host_offload_budget_bytes,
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


def _sliding_attention_mask(layers: Sequence[nn.Module]) -> tuple[bool, ...]:
    return tuple(getattr(getattr(layer, "self_attn", None), "sliding_window", None) is not None for layer in layers)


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


def layer_tape_sac_offload_slot(layer: nn.Module) -> int:
    """Return the pinned-host offload slot index for ``layer``, or ``-1`` when not offloading."""
    return int(getattr(layer, _OFFLOAD_SLOT_ATTR, -1))


def can_checkpoint_subblock(layer: nn.Module, tensor_arg: torch.Tensor) -> bool:
    """Whether ``layer._gradient_checkpointing_func`` can safely checkpoint a sub-block given ``tensor_arg``."""
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if ckpt is None or not torch.is_grad_enabled():
        return False
    if tensor_arg.requires_grad:
        return True
    return _declares_non_reentrant(ckpt)


def _run_attn_subblock(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    post_attn_add_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    attn_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor:
    residual = hidden_states
    x_norm = layer.input_layernorm(residual)
    attn_out, _ = layer.self_attn(
        hidden_states=x_norm,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **(attn_kwargs or {}),
    )
    if post_attn_add_fn is not None:
        return post_attn_add_fn(layer.post_attention_layernorm, residual, attn_out)
    return residual + layer.post_attention_layernorm(attn_out)


def _run_mlp_subblock(
    layer: nn.Module,
    residual: torch.Tensor,
    *,
    post_ffn_add_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    hidden_states = layer.pre_feedforward_layernorm(residual)
    hidden_states = layer.mlp(hidden_states)
    if post_ffn_add_fn is not None:
        return post_ffn_add_fn(layer.post_feedforward_layernorm, residual, hidden_states)
    return residual + layer.post_feedforward_layernorm(hidden_states)


def run_tier2_subblock_forward(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inverted: bool = False,
    post_norm_add_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    register_norm_recipe_fn: Callable[[TapeSACRegion, nn.Module, torch.Tensor, torch.Tensor], None] | None = None,
    **kwargs,
) -> torch.Tensor:
    """Execute a 4-norm decoder layer under ``LayerTier.TIER_2``.

    When ``inverted=False`` (default), Attention runs uncheckpointed under ``TapeSACRegion`` eviction and the MLP
    sub-block is checkpointed. When ``inverted=True``, Attention is checkpointed and the MLP sub-block runs
    uncheckpointed under ``TapeSACRegion`` eviction to avoid recomputing frozen-base MLP GEMMs.
    """
    if inverted:
        attn_fn = functools.partial(
            _run_attn_subblock,
            layer,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            post_attn_add_fn=post_norm_add_fn,
            attn_kwargs=kwargs,
        )
        if cache is None and can_checkpoint_subblock(layer, hidden_states):
            residual = layer._gradient_checkpointing_func(attn_fn, hidden_states)
        else:
            residual = attn_fn(hidden_states)
        with TapeSACRegion(dry_run=False) as region:
            region.mark_kept(residual)
            x_mlp = layer.pre_feedforward_layernorm(residual)
            if register_norm_recipe_fn is not None:
                register_norm_recipe_fn(region, layer.pre_feedforward_layernorm, residual, x_mlp)
            mlp_out = layer.mlp(x_mlp)
            region.register_offload(mlp_out)
            if post_norm_add_fn is not None:
                return post_norm_add_fn(layer.post_feedforward_layernorm, residual, mlp_out)
            return residual + layer.post_feedforward_layernorm(mlp_out)

    with TapeSACRegion(dry_run=False) as region:
        residual = hidden_states
        region.mark_kept(residual)
        x_norm = layer.input_layernorm(residual)
        if register_norm_recipe_fn is not None:
            register_norm_recipe_fn(region, layer.input_layernorm, residual, x_norm)
        attn_out, _ = layer.self_attn(
            hidden_states=x_norm,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        region.end_subblock()
        if post_norm_add_fn is not None:
            residual = post_norm_add_fn(layer.post_attention_layernorm, residual, attn_out)
        else:
            residual = residual + layer.post_attention_layernorm(attn_out)
    mlp_fn = functools.partial(_run_mlp_subblock, layer, post_ffn_add_fn=post_norm_add_fn)
    if can_checkpoint_subblock(layer, residual):
        return layer._gradient_checkpointing_func(mlp_fn, residual)
    return mlp_fn(residual)


def _supports_offload_reordering(layers: list[GradientCheckpointingLayer]) -> bool:
    for layer in layers:
        checkpoint = inspect.unwrap(layer._gradient_checkpointing_func)
        if (
            not isinstance(checkpoint, functools.partial)
            or checkpoint.func is not torch.utils.checkpoint.checkpoint
            or checkpoint.keywords.get("use_reentrant") is not False
            or not checkpoint.keywords.get("preserve_rng_state", True)
            or "context_fn" in checkpoint.keywords
        ):
            return False
    return True


def _prioritize_offloaded_layers(
    plan: TapeSACPlan, layers: list[GradientCheckpointingLayer], priority: Callable[[nn.Module], bool]
) -> TapeSACPlan:
    if plan.counts[3] == 0:
        return plan
    preferred = [priority(layer) for layer in layers]
    donors = (
        index for index, tier in enumerate(plan.tiers) if tier == LayerTier.TIER_1_OFFLOAD and not preferred[index]
    )
    tiers = list(plan.tiers)
    # Plans with whole-layer recompute already budget its peak on top of all retained activations.
    for index, tier in enumerate(plan.tiers):
        if tier == LayerTier.TIER_F and preferred[index]:
            donor = next(donors, None)
            if donor is None:
                break
            tiers[index], tiers[donor] = tiers[donor], tiers[index]
    return replace(plan, tiers=tuple(tiers))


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
        self._is_sliding: tuple[bool, ...] | None = None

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
        self._cal_offload_samples: list[int] = []
        self._cal_probed_mlp_types: set[type] = set()

        # Single-GPU runtime emergency brake and pinned-host offload coordinator state.
        self._active_layers: list[GradientCheckpointingLayer] = []
        self._emergency_triggered: bool = False
        self._active_graph_extra_bytes: int = 0
        self._offload_pool = _PinnedHostOffloadPool()
        self._offload_lead_layer_id: int = -1
        self._offload_last_slot_id: int = -1
        self._offload_slack_bytes: int | None = None
        self._offload_deadlines: _OffloadDeadlineLedger | None = None

    @property
    def offload_pool(self) -> _PinnedHostOffloadPool:
        return self._offload_pool

    @property
    def active_layers(self) -> list[GradientCheckpointingLayer]:
        return self._active_layers

    def open_layer_region(self, layer: nn.Module) -> TapeSACRegion:
        """Create a :class:`TapeSACRegion` configured for ``layer``'s active tier (``TIER_1`` or ``TIER_1_OFFLOAD``)."""
        slot_id = layer_tape_sac_offload_slot(layer)
        if layer_tape_sac_tier(layer) == LayerTier.TIER_1_OFFLOAD and slot_id >= 0:
            if self._offload_deadlines is not None:
                retain = self._offload_deadlines.retention.get(slot_id, 0)
            else:
                retain = (self._offload_slack_bytes or 0) if slot_id == self._offload_last_slot_id else 0
            return TapeSACRegion(
                offload_pool=self._offload_pool,
                offload_slot_id=slot_id,
                retain_offload_bytes=retain,
            )
        return TapeSACRegion(dry_run=False)

    def attach_offload_backward_hook(self, layer: nn.Module, output: torch.Tensor) -> None:
        """Register a lightweight 1-layer-ahead backward prefetch hook on ``output`` when ``TIER_1_OFFLOAD`` is active."""
        if not output.requires_grad or self._offload_last_slot_id < 0:
            return
        pool = self._offload_pool
        slot_id = layer_tape_sac_offload_slot(layer)
        if (deadlines := self._offload_deadlines) is not None:
            if slot_id == deadlines.first_slot:
                pool.prefetch_slot(slot_id)
            ahead = deadlines.prefetch_at.get(id(layer), -1)
            if slot_id >= 0 or ahead >= 0:
                last = deadlines.first_slot

                def _on_deadline_bwd(_grad):
                    for slot in (slot_id, ahead):
                        if slot >= 0:
                            pool.prefetch_slot(slot, release_previous=slot + 2 <= last)
                    return None

                output.register_hook(_on_deadline_bwd)
            return
        if layer_tape_sac_tier(layer) == LayerTier.TIER_2:
            return
        if slot_id >= 0:
            last_slot = self._offload_last_slot_id
            if slot_id == last_slot and self._offload_slack_bytes is not None:
                pool.prefetch_slot(slot_id)

            def _on_offload_layer_bwd(_grad, _s=slot_id, _last=last_slot, _p=pool):
                # Layer (_s + 1)'s backward has now completely enqueued on compute_stream -> release its ring slot.
                if _s < _last:
                    _p.mark_ring_slot_free((_s + 1) & 1)
                _p.prefetch_slot(_s)
                if _s > 0:
                    _p.prefetch_slot(_s - 1)
                return None

            output.register_hook(_on_offload_layer_bwd)
        elif id(layer) == self._offload_lead_layer_id:
            last_slot = self._offload_last_slot_id

            def _on_lead_layer_bwd(_grad, _last=last_slot, _p=pool):
                _p.prefetch_slot(_last)
                return None

            output.register_hook(_on_lead_layer_bwd)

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
        layer_offload = max(self._cal_offload_samples) if self._cal_offload_samples else 0
        host_offload_budget = max(0, int(self._reader.host_offload_budget()))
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
            layer_offload_bytes=layer_offload,
            host_offload_budget_bytes=host_offload_budget,
        )
        world_reading = world_reduce_calibration(local_reading)
        self._cal_reading = world_reading
        self._is_ep = _detect_is_ep(layers)
        self._num_layers = len(layers)
        self._is_sliding = _sliding_attention_mask(layers) if env_flag(_SLIDING_FIRST_ENV_VAR, default=False) else None
        self._base_plan = resolve_tape_sac_plan(
            world_reading,
            self._num_layers,
            is_ep=self._is_ep,
            allow_tier2=self._allow_tier2,
            attn_work_frac=self._attn_work_frac,
            is_sliding=self._is_sliding,
        )
        self._calibrated = True

        if is_global_main_process():
            n0, n1, n2, nf = self._base_plan.counts
            n_off = self._base_plan.n_offload
            gib = 1024.0**3
            mib = 1024.0**2
            logger.info(
                "TapeSAC calibrated (%dL, ep=%s, tokens=%d): base_peak=%.2fGiB (res=%.2fGiB, non_torch=%.2fGiB) "
                "budget=%.2fGiB | layer T0=%.1fMiB T1=%.1fMiB T2=%.1fMiB off=%.1fMiB in=%.1fMiB | "
                "plan T0=%d T1=%d TOff=%d T2=%d TF=%d (pred=%.2fGiB / %.1fGiB, host_cap=%.1fGiB)",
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
                world_reading.layer_offload_bytes / mib,
                world_reading.layer_input_bytes / mib,
                n0,
                n1,
                n_off,
                n2,
                nf,
                self._base_plan.predicted_peak_bytes / gib,
                world_reading.total_device_bytes / gib,
                world_reading.host_offload_budget_bytes / gib,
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
            if probe_ctx.region.offloadable_bytes > 0:
                self._cal_offload_samples.append(probe_ctx.region.offloadable_bytes)
        else:
            output = function(*args, **kwargs)
            t0 = max(0, self._reader.allocated() - start)
            self._cal_t0_samples.append(t0)

        self._cal_backward_peak = max(self._cal_backward_peak, self._reader.peak())
        return output

    def maybe_trigger_emergency_brake(self, current_layer: nn.Module) -> LayerTier:
        """Single-GPU host-only OOM guard: if live allocated VRAM crosses ``SINGLE_GPU_EMERGENCY_FRACTION``
        (plus active static CUDA Graph buffer allowance, capped at 92% of device VRAM), immediately force all
        subsequent layers in this forward to Tier-F and downgrade the current layer."""
        cur_tier = layer_tape_sac_tier(current_layer)
        if is_multi_rank_run() or cur_tier == LayerTier.TIER_F or self._cal_reading is None:
            return cur_tier
        total = self._cal_reading.total_device_bytes
        base_limit = int(total * SINGLE_GPU_EMERGENCY_FRACTION)
        limit = (
            min(int(total * 0.92), base_limit + self._active_graph_extra_bytes)
            if self._active_graph_extra_bytes > 0
            else base_limit
        )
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
                setattr(layer, _OFFLOAD_SLOT_ATTR, -1)
        # Downgrade current layer: Tier-0/1/1-Offload -> Tier-2 if allowed, else Tier-1.
        if self._allow_tier2 and cur_tier in (LayerTier.TIER_0, LayerTier.TIER_1, LayerTier.TIER_1_OFFLOAD):
            setattr(current_layer, _TIER_ATTR, LayerTier.TIER_2)
            setattr(current_layer, _OFFLOAD_SLOT_ATTR, -1)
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
        graph_captured_bytes: int = 0,
        graph_extra_bytes: int = 0,
        offload_priority: Callable[[nn.Module], bool] | None = None,
        offload_deadlines: bool = False,
        bf16_archive: bool = False,
    ) -> Iterator[TapeSACPlan | None]:
        """Configure per-layer TapeSAC tiers for one training forward and unconditionally restore all flags on exit.

        ``graph_captured_bytes`` subtracts device bytes already pinned inside a captured ``StaticBlockGraphRunner``
        memory pool (which replace eager per-layer activations rather than adding to them) so Step-4+ planning never
        double-counts captured activations and oscillates with graph capture.

        On a single rank, ``offload_priority`` enables tuning an existing host-offload plan. It identifies layers
        whose whole-layer recompute costs more than that of other layers in the same stack.
        With that tuning active, ``offload_deadlines`` schedules copies before their backward readers.
        ``bf16_archive`` permits host-side encoding when the raw plan leaves space for pinned bounce buffers.
        """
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
            self._cal_offload_samples.clear()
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
        pinned_graph_bytes = max(0, int(graph_captured_bytes))
        extra_graph_bytes = max(0, int(graph_extra_bytes))
        cur_base_alloc = max(0, self._reader.allocated() - pinned_graph_bytes)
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

        keep_base_plan = world_tokens == self._cal_reading.cal_tokens and (
            world_base_alloc <= self._cal_reading.base_alloc_bytes
        )
        if not keep_base_plan and pinned_graph_bytes > 0 and world_tokens == self._cal_reading.cal_tokens:
            # When Tier-0 static graphs are already captured, tolerate small steady-state allocator/extra-buffer
            # variance so long as projected peak stays within 90% of VRAM and >= MIN_FREE_HEADROOM_BYTES free.
            total = self._cal_reading.total_device_bytes
            min_headroom = max(MIN_FREE_HEADROOM_BYTES, int(total * MIN_FREE_HEADROOM_FRACTION))
            safe_graph_ceiling = min(int(total * GRAPH_STEADY_STATE_FRACTION), total - min_headroom)
            delta_non_graph = max(0, world_base_alloc - self._cal_reading.base_alloc_bytes)
            projected_graph_peak = self._base_plan.predicted_peak_bytes + delta_non_graph + extra_graph_bytes
            keep_base_plan = projected_graph_peak <= safe_graph_ceiling

        if keep_base_plan:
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
                is_sliding=self._is_sliding,
            )

        # Fast exit when the plan keeps every layer on Tier-F (e.g. tight 816B B300 or batch=max): zero mutation!
        if step_plan.counts[3] == len(layers) and step_plan.n_offload == 0:
            self._offload_pool.release_staging()
            yield step_plan
            return

        orig_flags = [layer.gradient_checkpointing for layer in layers]
        self._active_layers = layers
        self._emergency_triggered = False
        self._active_graph_extra_bytes = extra_graph_bytes
        self._offload_lead_layer_id = -1
        self._offload_last_slot_id = -1

        if step_plan.n_offload > 0 and step_plan.offload_slot_bytes > 0:
            layer_dev = next((p.device for p in layers[0].parameters()), torch.device("cpu"))
            # Keep the raw payload allowance plus two pinned slots and room for frame metadata.
            archive = (
                bf16_archive
                and not is_multi_rank_run()
                and (step_plan.n_offload + 3) * _align_up_offload(step_plan.offload_slot_bytes)
                <= self._cal_reading.host_offload_budget_bytes
            )
            try:
                self._offload_pool.ensure_capacity(
                    num_slots=step_plan.n_offload,
                    slot_bytes=step_plan.offload_slot_bytes,
                    device=layer_dev,
                    archive=archive,
                )
                self._offload_pool.begin_step()
            except Exception as exc:
                self._offload_pool.release_staging()
                if is_global_main_process():
                    logger.warning(
                        "TapeSAC pinned-host offload allocation failed (%s: %s); falling back to HBM-only plan.",
                        type(exc).__name__,
                        exc,
                    )
                self._cal_reading = CalibrationReading(
                    **{**self._cal_reading.__dict__, "host_offload_budget_bytes": 0}
                )
                self._base_plan = resolve_tape_sac_plan(
                    self._cal_reading,
                    len(layers),
                    is_ep=self._is_ep,
                    allow_tier2=self._allow_tier2,
                    attn_work_frac=self._attn_work_frac,
                    is_sliding=self._is_sliding,
                )
                eff_fallback = rescale_reading_for_step(
                    self._cal_reading,
                    cur_tokens=world_tokens,
                    cur_base_alloc=world_base_alloc,
                )
                step_plan = resolve_tape_sac_plan(
                    eff_fallback,
                    len(layers),
                    is_ep=self._is_ep,
                    allow_tier2=self._allow_tier2,
                    attn_work_frac=self._attn_work_frac,
                    is_sliding=self._is_sliding,
                )
                if step_plan.counts[3] == len(layers):
                    self._active_layers = []
                    yield step_plan
                    return
        else:
            self._offload_pool.release_staging()

        if offload_priority is not None and step_plan.n_offload > 0 and not is_multi_rank_run():
            can_reorder = (offload_deadlines or step_plan.counts[3] > 0) and _supports_offload_reordering(layers)
            if can_reorder:
                step_plan = _prioritize_offloaded_layers(step_plan, layers, offload_priority)
            if offload_deadlines and can_reorder:
                self._offload_deadlines = _OffloadDeadlineLedger(step_plan, layers, extra_graph_bytes)
            else:
                self._offload_slack_bytes = max(0, step_plan.budget_bytes - step_plan.predicted_peak_bytes)

        prev_ctrl = getattr(_tls, "active_controller", None)
        _tls.active_controller = self
        try:
            next_slot = 0
            last_offload_idx = -1
            for idx, (layer, tier) in enumerate(zip(layers, step_plan.tiers, strict=True)):
                setattr(layer, _TIER_ATTR, tier)
                if tier == LayerTier.TIER_1_OFFLOAD:
                    setattr(layer, _OFFLOAD_SLOT_ATTR, next_slot)
                    next_slot += 1
                    last_offload_idx = idx
                else:
                    setattr(layer, _OFFLOAD_SLOT_ATTR, -1)
                # Tier-0/1/1-Offload/2 bypass outer whole-layer checkpointing; Tier-2 checkpoints MLP internally.
                layer.gradient_checkpointing = tier == LayerTier.TIER_F
            self._offload_last_slot_id = next_slot - 1
            if last_offload_idx >= 0 and last_offload_idx + 1 < len(layers):
                self._offload_lead_layer_id = id(layers[last_offload_idx + 1])
            yield step_plan
        finally:
            _tls.active_controller = prev_ctrl
            self._active_layers = []
            self._active_graph_extra_bytes = 0
            self._offload_slack_bytes = None
            self._offload_deadlines = None
            for layer, orig_flag in zip(layers, orig_flags, strict=True):
                layer.gradient_checkpointing = orig_flag
                setattr(layer, _TIER_ATTR, LayerTier.TIER_F)
                setattr(layer, _OFFLOAD_SLOT_ATTR, -1)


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
