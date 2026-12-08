"""Selective activation checkpointing and host offload for Gemma 4 decoder layers."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass, scoped_checkpoint_func
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Tier encodings (stored on each decoder layer as ``_halo_tape_sac_tier`` during forward).
TIER_0 = 0  # Full uncheckpointed in HBM (0 recompute, 0 PCIe)
TIER_1 = 1  # Checkpoint dense MLP only (0 DeepEP / MoE / FA3 recompute)
TIER_2 = 2  # Checkpoint MoE branch via scoped _gradient_checkpointing_func (0 attention / dense MLP recompute)
TIER_F = 3  # Full whole-layer checkpointing (+0 B extra VRAM)
TIER_OFFLOAD = 4  # Uncheckpointed + slack-bounded async PCIe Gen5 pinned-host activation offload (0 recompute)

TAPE_SAC_TIER_ATTR = "_halo_tape_sac_tier"
_CONTROLLER_ATTR = "_halo_tape_sac_controller"
_OFFLOAD_ENGINE_ATTR = "_halo_tape_sac_offload_engine"
_LAYER_IDX_ATTR = "_halo_tape_sac_layer_idx"

# Hard safety limits (additive-fragmentation ceiling + absolute headroom floor to absorb dropless EP routing skew).
EP_BUDGET_FRACTION = 0.82
DENSE_BUDGET_FRACTION = 0.86
DEFENSIVE_GC_OFF_FRACTION = 0.82
MIN_HEADROOM_BYTES = 10 * (1024**3)
MIN_HEADROOM_FRACTION = 0.10
MAX_FRAG_OVERHEAD_FRACTION = 0.18
DEFENSIVE_MIN_HEADROOM_FRACTION = 0.12

# Conservative per-tier HBM activation ratios relative to a full uncheckpointed layer.
_SONIC_MOE_CREDIT_RATIO = 0.85
_TIER_1_BYTE_RATIO = 0.78  # Dense MLP checkpointed (reduces saved activations by ~22%)
_TIER_2_BYTE_RATIO = 0.50  # Routed MoE sub-block checkpointed (reduces saved activations by ~50%)
_TIER_OFFLOAD_HBM_RATIO = 0.20  # Large activations offloaded to pinned host RAM (leaves ~20% metadata/small tensors)
_TIER_OFFLOAD_HOST_RATIO = 0.80  # Fraction of layer activations moved to pinned host RAM
_TAPE_SAC_HBM_BUCKETS = 2048
_SLIDING_WINDOW_TOKENS = 1024
_GLOBAL_TO_SLIDING_HEAD_WIDTH = 512 / 256

# PCIe Gen5 offload guardrails.
_OFFLOAD_MAX_HOST_BYTES_PER_RANK = 48 * (1024**3)
_OFFLOAD_HOST_MEM_FRACTION = 0.25
_OFFLOAD_PCIE_SLACK_FRACTION = 0.85
# Sustained bidirectional PCIe bandwidth fraction under concurrent NVLink/HBM training load.
_OFFLOAD_EFFECTIVE_BW_FACTOR = 0.75
# Physics upper bound on steady-state per-layer forward recompute time for sparse MoE layers (~14 ms/layer at 16K
# on H200) so Step-1 cold-JIT probe latency never tricks the crossover into enabling PCIe offload over recompute.
_SPARSE_MOE_RECOMPUTE_SEC_PER_TOK = 1.0e-6
_OFFLOAD_MIN_TENSOR_BYTES = 1024 * 1024  # 1 MiB threshold keeps small routing metadata on GPU
_OFFLOAD_MAX_INFLIGHT_LAYERS = 2  # Cap in-flight D2H record_stream HBM blocks to <= 2 layers (<= ~4.5 GiB)
_OFFLOAD_MAX_INFLIGHT_BYTES = 5 * (1024**3)  # Drop to 1 in-flight layer when per-layer offload >= ~2.5 GiB (e.g. 32K)
_OFFLOAD_SLAB_BUCKET_BYTES = 16 * (
    1024**2
)  # 16 MiB slab buckets guarantee 100% reuse across variable-length MoE shapes
_PCIE_PROBE_BYTES = 32 * (1024**2)  # 32 MiB one-shot PCIe BW probe
_DEFENSIVE_FREE_FLOOR_BYTES = 8 * (1024**3)
_DEFENSIVE_BASE_DRIFT_BYTES = 1 * (1024**3)
_DEFENSIVE_MAX_PRE_OPT_RECHECKS = 8

_pcie_bw_cache: dict[int, float] = {}
_tape_sac_rank_max: Callable[[list[int], torch.device], list[int]] | None = None
_MEMAVAILABLE_RE = re.compile(r"^MemAvailable:\s+(\d+)\s+kB", re.MULTILINE)


def tape_sac_enabled() -> bool:
    """Opt-out switch for Gemma 4 TapeSAC (on by default)."""
    return env_flag("HALO_TAPE_SAC", True)


def tape_sac_offload_enabled() -> bool:
    """Opt-out switch for slack-bounded PCIe Gen5 pinned-host activation offload (on by default)."""
    return env_flag("HALO_TAPE_SAC_OFFLOAD", True)


def _read_host_mem_available_bytes() -> int:
    """Read ``MemAvailable`` from Linux ``/proc/meminfo`` (returns 0 gracefully on unsupported OSes)."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return 0
    match = _MEMAVAILABLE_RE.search(text)
    if not match:
        return 0
    return int(match.group(1)) * 1024


def compute_host_offload_budget_bytes(
    *,
    mem_available_bytes: int | None = None,
    local_world_size: int | None = None,
) -> int:
    """Per-rank pinned host memory cap: ``min(0.25 * MemAvailable / local_world_size, 48 GiB)``."""
    if not tape_sac_offload_enabled():
        return 0
    avail = _read_host_mem_available_bytes() if mem_available_bytes is None else int(mem_available_bytes)
    if avail <= 0:
        return 0
    if local_world_size is None:
        try:
            local_world_size = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
        except ValueError:
            local_world_size = 1
    per_rank = int((avail * _OFFLOAD_HOST_MEM_FRACTION) // max(1, local_world_size))
    return min(per_rank, _OFFLOAD_MAX_HOST_BYTES_PER_RANK)


def measure_pcie_bandwidth_bps(device: torch.device) -> float:
    """Measure conservative unidirectional pinned PCIe BW (bytes/sec) via a one-shot 32 MiB CUDA-event probe."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _pcie_bw_cache.get(idx)
    if cached is not None:
        return cached
    try:
        n_elem = _PCIE_PROBE_BYTES // 2
        host_buf = torch.empty(n_elem, dtype=torch.bfloat16, pin_memory=True)
        dev_buf = torch.empty(n_elem, dtype=torch.bfloat16, device=device)
        # Warmup once before timing.
        host_buf.copy_(dev_buf, non_blocking=True)
        dev_buf.copy_(host_buf, non_blocking=True)
        torch.cuda.synchronize(device)

        d2h_times: list[float] = []
        h2d_times: list[float] = []
        for _ in range(3):
            s0 = torch.cuda.Event(enable_timing=True)
            e0 = torch.cuda.Event(enable_timing=True)
            s0.record()
            host_buf.copy_(dev_buf, non_blocking=True)
            e0.record()
            e0.synchronize()
            d2h_times.append(max(1e-6, float(s0.elapsed_time(e0)) / 1000.0))

            s1 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            s1.record()
            dev_buf.copy_(host_buf, non_blocking=True)
            e1.record()
            e1.synchronize()
            h2d_times.append(max(1e-6, float(s1.elapsed_time(e1)) / 1000.0))

        del host_buf, dev_buf
        d2h_bps = _PCIE_PROBE_BYTES / sorted(d2h_times)[1]
        h2d_bps = _PCIE_PROBE_BYTES / sorted(h2d_times)[1]
        bw = min(d2h_bps, h2d_bps)
    except Exception:
        bw = 0.0
    _pcie_bw_cache[idx] = bw
    return bw


def pcie_offload_slack_ok(
    *,
    layer_offload_bytes: int,
    pcie_bw_bps: float,
    layer_fwd_sec: float,
    layer_delta_bytes: int | None = None,
    est_layer_recompute_sec: float | None = None,
) -> bool:
    """Return True iff PCIe offload BOTH hides inside forward slack AND beats layer recompute physics.

    Enforces two physical inequalities:
      1. Unidirectional forward hide: ``layer_offload_bytes / pcie_bw_bps <= 0.85 * layer_fwd_sec``.
      2. Round-trip physics crossover: ``2 * delta_bytes / effective_pcie_bw < est_layer_recompute_sec``,
         where ``effective_pcie_bw = 0.75 * pcie_bw_bps``. Sparse MoE layers with large activation
         ``delta_bytes`` (~3 GiB/layer at 16K) and fast active recompute (~14 ms) fail inequality (2)
         and stay on pure ``TIER_0 + TIER_F`` instead of stalling on PCIe.
    """
    if layer_offload_bytes <= 0 or pcie_bw_bps <= 0.0 or layer_fwd_sec <= 0.0:
        return False
    unidir_sec = float(layer_offload_bytes) / float(pcie_bw_bps)
    if unidir_sec > (_OFFLOAD_PCIE_SLACK_FRACTION * layer_fwd_sec):
        return False
    delta_b = layer_delta_bytes if (layer_delta_bytes is not None and layer_delta_bytes > 0) else layer_offload_bytes
    effective_bw = float(pcie_bw_bps) * _OFFLOAD_EFFECTIVE_BW_FACTOR
    round_trip_sec = (2.0 * float(delta_b)) / effective_bw
    recompute_sec = (
        float(est_layer_recompute_sec)
        if (est_layer_recompute_sec is not None and est_layer_recompute_sec > 0.0)
        else float(layer_fwd_sec)
    )
    return round_trip_sec < recompute_sec


class _OffloadEntry:
    """One offloaded activation tensor with async D2H/H2D synchronization events."""

    __slots__ = (
        "d2h_evt",
        "device",
        "dtype",
        "gpu_tensor",
        "h2d_evt",
        "host_buf",
        "host_slab",
        "layer_idx",
        "nbytes",
        "prefetched",
        "shape",
        "slab_bytes",
    )

    def __init__(
        self,
        *,
        layer_idx: int,
        host_buf: torch.Tensor,
        host_slab: torch.Tensor,
        slab_bytes: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        nbytes: int,
        d2h_evt: Any,
    ) -> None:
        self.layer_idx = layer_idx
        self.host_buf = host_buf
        self.host_slab = host_slab
        self.slab_bytes = slab_bytes
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.nbytes = nbytes
        self.d2h_evt = d2h_evt
        self.h2d_evt: Any = None
        self.gpu_tensor: torch.Tensor | None = None
        self.prefetched: bool = False


class _OffloadToken:
    """Lightweight handle stored by PyTorch autograd instead of the large GPU activation tensor."""

    __slots__ = ("entry",)

    def __init__(self, entry: _OffloadEntry) -> None:
        self.entry = entry


def _safe_storage_data_ptr(t: Any) -> int | None:
    """Return the local untyped storage pointer for ``t``, or ``None`` for invalid/meta/empty storage.

    FSDP2 wraps parameters as ``DTensor`` subclasses whose outer Python storage raises
    ``RuntimeError: Attempted to access the data pointer on an invalid python storage.`` on direct
    ``.untyped_storage().data_ptr()`` access; unwrap ``_local_tensor`` / ``to_local()`` first and catch
    ``RuntimeError`` for freed or meta storages.
    """
    if not isinstance(t, torch.Tensor):
        return None
    for _ in range(4):
        local = getattr(t, "_local_tensor", None)
        if isinstance(local, torch.Tensor) and local is not t:
            t = local
            continue
        to_local = getattr(t, "to_local", None)
        if callable(to_local):
            try:
                unwrapped = to_local()
            except Exception:
                return None
            if isinstance(unwrapped, torch.Tensor) and unwrapped is not t:
                t = unwrapped
                continue
        break
    if not isinstance(t, torch.Tensor) or t.layout is not torch.strided or t.device.type == "meta" or t.numel() <= 0:
        return None
    try:
        ptr = int(t.untyped_storage().data_ptr())
    except RuntimeError:
        return None
    return ptr if ptr != 0 else None


class ActivationOffloadEngine:
    """Double-buffered async PCIe Gen5 pinned-host activation offloader with 1-layer backward lookahead prefetch.

    Streams (``_d2h_stream`` and ``_h2d_stream``) are allocated lazily ONLY when a ``TIER_OFFLOAD`` layer actually
    executes on CUDA, ensuring zero extra CUDA streams or pinned memory when all layers fit in HBM.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        host_budget_bytes: int,
        min_tensor_bytes: int = _OFFLOAD_MIN_TENSOR_BYTES,
    ) -> None:
        self.device = device
        self.host_budget_bytes = max(0, int(host_budget_bytes))
        self.min_tensor_bytes = max(1, int(min_tensor_bytes))
        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        # Bucketed 1D pinned uint8 slabs keyed by bucket_bytes so dynamic-length MoE tensors (recv_x, gate_up)
        # achieve 100% slab reuse across Steps 3..N with zero cudaHostAlloc / cudaFreeHost stalls.
        self._pinned_free: dict[int, list[torch.Tensor]] = {}
        self._pinned_allocated_bytes: int = 0
        self._step_bytes_in_flight: int = 0
        self._layer_entries: dict[int, list[_OffloadEntry]] = {}
        self._prefetched_layers: set[int] = set()
        self._param_storage_ptrs: set[int] = set()
        self._inflight_d2h_events: deque[Any] = deque()
        self._max_inflight_d2h: int = _OFFLOAD_MAX_INFLIGHT_LAYERS
        self._d2h_backpressure_syncs: int = 0

    def configure_inflight_limit(self, layer_offload_bytes: int) -> None:
        """Bound in-flight D2H pipeline depth so pinned ``record_stream`` HBM stays within safe headroom."""
        if layer_offload_bytes <= 0:
            self._max_inflight_d2h = _OFFLOAD_MAX_INFLIGHT_LAYERS
            return
        max_layers = _OFFLOAD_MAX_INFLIGHT_BYTES // layer_offload_bytes
        self._max_inflight_d2h = max(1, min(_OFFLOAD_MAX_INFLIGHT_LAYERS, int(max_layers)))

    def _ensure_streams(self) -> None:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return
        if self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream(device=self.device)
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream(device=self.device)

    def begin_step(self, model: nn.Module) -> None:
        """Recycle completed host slabs from the prior step and snapshot parameter storage pointers."""
        # Wait for any leftover in-flight D2H/H2D transfers (e.g. if a prior forward aborted before backward)
        # before recycling pinned host slabs into ``_pinned_free``.
        while self._inflight_d2h_events:
            evt = self._inflight_d2h_events.popleft()
            if evt is not None:
                evt.synchronize()
        for entries in self._layer_entries.values():
            for entry in entries:
                if entry.h2d_evt is not None and entry.gpu_tensor is not None:
                    entry.h2d_evt.synchronize()
                entry.gpu_tensor = None
                entry.h2d_evt = None
                entry.d2h_evt = None
                self._pinned_free.setdefault(entry.slab_bytes, []).append(entry.host_slab)
        self._layer_entries.clear()
        self._prefetched_layers.clear()
        self._step_bytes_in_flight = 0
        ptrs: set[int] = set()
        for p in model.parameters():
            ptr = _safe_storage_data_ptr(p)
            if ptr is not None:
                ptrs.add(ptr)
        for b in model.buffers():
            ptr = _safe_storage_data_ptr(b)
            if ptr is not None:
                ptrs.add(ptr)
        self._param_storage_ptrs = ptrs

    @staticmethod
    def _bucket_slab_bytes(nbytes: int) -> int:
        if nbytes <= _OFFLOAD_SLAB_BUCKET_BYTES:
            # Fine 1 MiB buckets for smaller activations (<= 16 MiB) to avoid wasting pinned host budget.
            unit = 1024 * 1024
            return ((nbytes + unit - 1) // unit) * unit
        return ((nbytes + _OFFLOAD_SLAB_BUCKET_BYTES - 1) // _OFFLOAD_SLAB_BUCKET_BYTES) * _OFFLOAD_SLAB_BUCKET_BYTES

    def _acquire_host_buf(
        self, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        bucket = self._bucket_slab_bytes(nbytes)
        free_list = self._pinned_free.get(bucket)
        if free_list:
            slab = free_list.pop()
            return slab[:nbytes].view(dtype).view(shape), slab, bucket
        # Also allow reusing a slightly larger free slab (within 1.5x) before allocating fresh pinned RAM.
        best_bucket: int | None = None
        max_reuse = int(bucket * 1.5)
        for cand_bucket, cand_list in self._pinned_free.items():
            if cand_list and bucket <= cand_bucket <= max_reuse and (best_bucket is None or cand_bucket < best_bucket):
                best_bucket = cand_bucket
        if best_bucket is not None:
            slab = self._pinned_free[best_bucket].pop()
            return slab[:nbytes].view(dtype).view(shape), slab, best_bucket
        if self._pinned_allocated_bytes + bucket > self.host_budget_bytes:
            # Drop unused pooled slabs of mismatched sizes before giving up on budget.
            for other_bucket in list(self._pinned_free):
                slabs = self._pinned_free.pop(other_bucket)
                self._pinned_allocated_bytes = max(0, self._pinned_allocated_bytes - other_bucket * len(slabs))
            if self._pinned_allocated_bytes + bucket > self.host_budget_bytes:
                return None
        use_pin = self.device.type == "cuda" and torch.cuda.is_available()
        slab = torch.empty(bucket, dtype=torch.uint8, pin_memory=use_pin)
        self._pinned_allocated_bytes += bucket
        return slab[:nbytes].view(dtype).view(shape), slab, bucket

    def _prefetch_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx in self._prefetched_layers:
            return
        entries = self._layer_entries.get(layer_idx)
        if not entries:
            return
        self._prefetched_layers.add(layer_idx)
        for entry in entries:
            self._ensure_entry_prefetched(entry)

    def _ensure_entry_prefetched(self, entry: _OffloadEntry) -> None:
        if entry.prefetched and entry.gpu_tensor is not None:
            return
        if entry.device.type == "cuda" and torch.cuda.is_available():
            self._ensure_streams()
            assert self._h2d_stream is not None
            if entry.d2h_evt is not None:
                self._h2d_stream.wait_event(entry.d2h_evt)
            with torch.cuda.stream(self._h2d_stream):
                gpu_t = torch.empty(entry.shape, dtype=entry.dtype, device=entry.device)
                gpu_t.copy_(entry.host_buf, non_blocking=True)
                h2d_evt = torch.cuda.Event()
                h2d_evt.record(self._h2d_stream)
            entry.gpu_tensor = gpu_t
            entry.h2d_evt = h2d_evt
            entry.prefetched = True
        else:
            entry.gpu_tensor = entry.host_buf.to(device=entry.device, copy=True)
            entry.h2d_evt = None
            entry.prefetched = True

    def _enforce_d2h_backpressure(self) -> None:
        """Bound in-flight D2H transfers to ``_max_inflight_d2h`` (default 2 layers) so CPU never races ahead pinning
        dozens of ``record_stream(_d2h_stream)`` HBM blocks inside ``CUDACachingAllocator``."""
        while len(self._inflight_d2h_events) >= self._max_inflight_d2h:
            oldest_evt = self._inflight_d2h_events.popleft()
            if oldest_evt is not None:
                oldest_evt.synchronize()
                self._d2h_backpressure_syncs += 1

    @contextlib.contextmanager
    def layer_context(self, layer_idx: int, layer: nn.Module | None = None):
        """Scope ``saved_tensors_hooks`` around a ``TIER_OFFLOAD`` layer's forward pass."""
        if self.host_budget_bytes <= 0:
            yield
            return

        self._enforce_d2h_backpressure()
        layer_cuda_queued = [False]
        # Under FSDP2, ``layer`` parameters are unsharded into fresh temporary buffers right before ``layer.forward``;
        # snapshot those live per-layer storage pointers too so unsharded weight views are never offloaded.
        layer_param_ptrs: set[int] = set()
        if layer is not None:
            for p in layer.parameters():
                ptr = _safe_storage_data_ptr(p)
                if ptr is not None:
                    layer_param_ptrs.add(ptr)
            for b in layer.buffers():
                ptr = _safe_storage_data_ptr(b)
                if ptr is not None:
                    layer_param_ptrs.add(ptr)

        def _pack(tensor: torch.Tensor):
            if (
                type(tensor) is not torch.Tensor
                or hasattr(tensor, "_local_tensor")
                or hasattr(tensor, "to_local")
                or tensor.layout is not torch.strided
                or tensor.is_nested
                or tensor.is_quantized
                or tensor.is_conj()
                or tensor.is_neg()
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                return tensor
            if tensor.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return tensor
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes < self.min_tensor_bytes or self._step_bytes_in_flight + nbytes > self.host_budget_bytes:
                return tensor
            storage_ptr = _safe_storage_data_ptr(tensor)
            if storage_ptr is None or storage_ptr in self._param_storage_ptrs or storage_ptr in layer_param_ptrs:
                return tensor
            acquired = self._acquire_host_buf(tuple(tensor.shape), tensor.dtype, nbytes)
            if acquired is None:
                return tensor
            host_buf, host_slab, slab_bytes = acquired

            if tensor.is_cuda and torch.cuda.is_available():
                self._ensure_streams()
                assert self._d2h_stream is not None
                cur_stream = torch.cuda.current_stream(tensor.device)
                self._d2h_stream.wait_stream(cur_stream)
                tensor.record_stream(self._d2h_stream)
                with torch.cuda.stream(self._d2h_stream):
                    host_buf.copy_(tensor, non_blocking=True)
                    d2h_evt = torch.cuda.Event()
                    d2h_evt.record(self._d2h_stream)
                layer_cuda_queued[0] = True
            else:
                host_buf.copy_(tensor)
                d2h_evt = None

            self._step_bytes_in_flight += nbytes
            entry = _OffloadEntry(
                layer_idx=layer_idx,
                host_buf=host_buf,
                host_slab=host_slab,
                slab_bytes=slab_bytes,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                device=tensor.device,
                nbytes=nbytes,
                d2h_evt=d2h_evt,
            )
            self._layer_entries.setdefault(layer_idx, []).append(entry)
            return _OffloadToken(entry)

        def _unpack(packed: Any) -> torch.Tensor:
            if not isinstance(packed, _OffloadToken):
                return packed
            entry = packed.entry
            # Trigger 1-layer lookahead H2D prefetch for layer l-1 while layer l computes backward.
            self._prefetch_layer(entry.layer_idx - 1)
            self._ensure_entry_prefetched(entry)
            gpu_t = entry.gpu_tensor
            assert gpu_t is not None
            if entry.device.type == "cuda" and torch.cuda.is_available():
                cur_stream = torch.cuda.current_stream(entry.device)
                if entry.h2d_evt is not None:
                    cur_stream.wait_event(entry.h2d_evt)
                gpu_t.record_stream(cur_stream)
            # Release engine's GPU reference immediately so autograd frees HBM as soon as this node finishes.
            entry.gpu_tensor = None
            entry.h2d_evt = None
            entry.prefetched = False
            return gpu_t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            try:
                yield
            finally:
                if layer_cuda_queued[0] and self._d2h_stream is not None:
                    layer_evt = torch.cuda.Event()
                    layer_evt.record(self._d2h_stream)
                    self._inflight_d2h_events.append(layer_evt)


@dataclass(frozen=True)
class TapeSACCalibration:
    """World-agreed calibration snapshot measured after Step 2 (full Tier-F checkpointing)."""

    total_device_bytes: int
    peak_alloc_bytes: int
    peak_reserved_bytes: int
    non_torch_bytes: int
    layer_delta_bytes: int
    cal_tokens: int
    ep_group_size: int
    sonic_moe_active: bool
    offload_host_budget_bytes: int = 0
    offload_pcie_ok: bool = False


def compute_available_budget_bytes(
    *,
    total_device_bytes: int,
    peak_alloc_bytes: int,
    peak_reserved_bytes: int,
    non_torch_bytes: int,
    ep_group_size: int,
) -> int:
    """Maximum safe additional allocated bytes respecting the fraction cap (``<= 0.82`` EP / ``<= 0.86`` dense),
    absolute headroom floor (``>= max(10 GiB, 10%)``), and bounded additive allocator fragmentation overhead."""
    if total_device_bytes <= 0 or peak_alloc_bytes <= 0:
        return 0
    budget_frac = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    min_headroom = max(MIN_HEADROOM_BYTES, int(total_device_bytes * MIN_HEADROOM_FRACTION))
    max_device_use = min(int(total_device_bytes * budget_frac), total_device_bytes - min_headroom)
    if max_device_use <= non_torch_bytes:
        return 0
    usable_reserved = max_device_use - non_torch_bytes
    frag_overhead = min(
        max(0, peak_reserved_bytes - peak_alloc_bytes),
        int(total_device_bytes * MAX_FRAG_OVERHEAD_FRACTION),
    )
    usable_alloc = max(0, usable_reserved - frag_overhead)
    return max(0, usable_alloc - peak_alloc_bytes)


def _solve_mixed_tape_sac_tiers(
    is_sliding: tuple[bool, ...],
    avail: int,
    hbm_costs: tuple[int, int, int, int],
    max_offloads: int,
    global_attention_cost: float,
) -> tuple[int, ...]:
    """Minimize modeled recompute under the rounded HBM and exact host caps."""
    bucket_bytes = max(1, (avail + _TAPE_SAC_HBM_BUCKETS - 2) // (_TAPE_SAC_HBM_BUCKETS - 1))
    budget = avail // bucket_bytes
    impossible = budget + 1
    t0, t1, t2, offload = (min(impossible, (cost + bucket_bytes - 1) // bucket_bytes) for cost in hbm_costs)
    num_layers = len(is_sliding)
    # Costs are in relative units per token: dense MLP (1), routed MoE (3), sliding attention (1).
    dense, moe, sliding_attention = 1, 3, 1
    sliding_full = dense + moe + sliding_attention

    # Pareto DP: minimum HBM to retain n non-offloaded layers at each recompute allowance.
    min_hbm = np.full((num_layers + 1, moe * num_layers + 1), impossible, dtype=np.int32)
    min_hbm[0] = 0
    for n in range(1, num_layers + 1):
        prev = min_hbm[n - 1]
        row = min_hbm[n]
        np.minimum(t0 + prev, impossible, out=row)
        np.minimum(row[dense:], t1 + prev[:-dense], out=row[dense:])
        np.minimum(row[moe:], t2 + prev[:-moe], out=row[moe:])

    # For fixed retention counts only Tier-F recomputes attention, so retain global layers first.
    offloads = np.arange(min(num_layers, max_offloads, budget // offload) + 1)
    resident = np.arange(num_layers + 1)
    retained = resident[:, None] + offloads
    remaining = budget - offload * offloads
    # Each row is nonincreasing in its allowance, so feasible allowances form a suffix.
    fits = np.count_nonzero(min_hbm[:, None, :] <= remaining[None, :, None], axis=2)
    recompute = min_hbm.shape[1] - fits
    num_global = num_layers - sum(is_sliding)
    scores = recompute + (num_layers - retained) * sliding_full
    scores = scores + np.maximum(0, num_global - retained) * (global_attention_cost - sliding_attention)
    scores[(fits == 0) | (retained > num_layers)] = np.inf

    ordered = sorted(range(num_layers - 1, -1, -1), key=is_sliding.__getitem__)
    tier_order = (TIER_F, TIER_2, TIER_1, TIER_OFFLOAD, TIER_0)
    best = ()
    for n, o in np.argwhere(scores == scores.min()).tolist():
        plan = [0] * num_layers
        hbm, penalty = int(remaining[o]), int(recompute[n, o])
        for idx in sorted(ordered[: n + o], reverse=True):
            if n and t0 + min_hbm[n - 1, penalty] <= hbm:
                rank, cost, loss = 4, t0, 0
            elif o:
                plan[idx] = 3
                o -= 1
                continue
            elif penalty >= dense and t1 + min_hbm[n - 1, penalty - dense] <= hbm:
                rank, cost, loss = 2, t1, dense
            else:
                rank, cost, loss = 1, t2, moe
            plan[idx] = rank
            n -= 1
            hbm -= cost
            penalty -= loss
        best = max(best, tuple(reversed(plan)))
    return tuple(tier_order[rank] for rank in reversed(best))


def solve_tape_sac_tiers(
    num_layers: int,
    cal: TapeSACCalibration,
    *,
    token_scale: float = 1.0,
    is_sliding: tuple[bool, ...] | None = None,
) -> tuple[int, ...]:
    """Assign activation tiers within the calibrated budgets, breaking ties back-to-front."""
    if num_layers <= 0:
        return ()
    if is_sliding is not None and len(is_sliding) != num_layers:
        raise ValueError("is_sliding must have one entry per decoder layer")
    avail = compute_available_budget_bytes(
        total_device_bytes=cal.total_device_bytes,
        peak_alloc_bytes=cal.peak_alloc_bytes,
        peak_reserved_bytes=cal.peak_reserved_bytes,
        non_torch_bytes=cal.non_torch_bytes,
        ep_group_size=cal.ep_group_size,
    )
    scale = max(1.0, float(token_scale))
    eff_t0 = int(cal.layer_delta_bytes * (_SONIC_MOE_CREDIT_RATIO if cal.sonic_moe_active else 1.0))
    cost_t0 = int(eff_t0 * scale)
    if avail <= 0 or cost_t0 <= 0:
        return (TIER_F,) * num_layers

    cost_t1 = max(1, int(cost_t0 * _TIER_1_BYTE_RATIO))
    cost_t2 = max(1, int(cost_t0 * _TIER_2_BYTE_RATIO))
    cost_off_hbm = max(1, int(cost_t0 * _TIER_OFFLOAD_HBM_RATIO))
    cost_off_host = max(1, int(cost_t0 * _TIER_OFFLOAD_HOST_RATIO))
    can_offload = cal.offload_pcie_ok and cal.offload_host_budget_bytes >= cost_off_host

    min_upgrade_cost = min(cost_t2, cost_off_hbm) if can_offload else cost_t2
    if avail < min_upgrade_cost:
        return (TIER_F,) * num_layers
    if avail >= num_layers * cost_t0:
        return (TIER_0,) * num_layers

    if is_sliding is not None and any(is_sliding) and not all(is_sliding):
        # Divide both by the common linear token factor: quadratic global work leaves one factor of scale.
        global_attention_cost = (
            _GLOBAL_TO_SLIDING_HEAD_WIDTH * scale * max(1.0, cal.cal_tokens / (2 * _SLIDING_WINDOW_TOKENS))
        )
        return _solve_mixed_tape_sac_tiers(
            is_sliding,
            avail,
            (cost_t0, cost_t1, cost_t2, cost_off_hbm),
            cal.offload_host_budget_bytes // cost_off_host if can_offload else 0,
            global_attention_cost,
        )

    tiers = [TIER_F] * num_layers
    rem = avail
    rem_host = cal.offload_host_budget_bytes if can_offload else 0

    if can_offload:
        # Pareto-optimal when HBM cannot hold all layers at TIER_0: TIER_OFFLOAD yields 0 recompute at 1/5th the HBM
        # cost (slack-bounded PCIe Gen5 hides transfer behind compute), so maximize 0-recompute layers first.
        for idx in range(num_layers - 1, -1, -1):
            if rem >= cost_off_hbm and rem_host >= cost_off_host:
                tiers[idx] = TIER_OFFLOAD
                rem -= cost_off_hbm
                rem_host -= cost_off_host
        # Promote TIER_OFFLOAD -> TIER_0 with leftover HBM (frees host RAM and eliminates PCIe traffic).
        delta_0_off = max(0, cost_t0 - cost_off_hbm)
        for idx in range(num_layers - 1, -1, -1):
            if tiers[idx] == TIER_OFFLOAD and rem >= delta_0_off:
                tiers[idx] = TIER_0
                rem -= delta_0_off
                rem_host += cost_off_host

    # Phase 1: F -> T1 (eliminates DeepEP + MoE + FA3 recompute on any remaining TIER_F layers).
    for idx in range(num_layers - 1, -1, -1):
        if tiers[idx] == TIER_F and rem >= cost_t1:
            tiers[idx] = TIER_1
            rem -= cost_t1

    # Phase 2: T1 -> T0 (eliminates dense MLP recompute with remaining HBM budget).
    delta_01 = max(0, cost_t0 - cost_t1)
    if delta_01 == 0:
        for idx in range(num_layers):
            if tiers[idx] == TIER_1:
                tiers[idx] = TIER_0
    else:
        for idx in range(num_layers - 1, -1, -1):
            if tiers[idx] == TIER_1 and rem >= delta_01:
                tiers[idx] = TIER_0
                rem -= delta_01

    # Phase 3: F -> T2 for any layers still at Tier-F that fit under Tier-2.
    for idx in range(num_layers - 1, -1, -1):
        if tiers[idx] == TIER_F and rem >= cost_t2:
            tiers[idx] = TIER_2
            rem -= cost_t2

    return tuple(tiers)


def solve_defensive_gc_off_tiers(
    num_layers: int,
    *,
    start_layer: int,
    predicted_peak_bytes: int,
    safe_cap_bytes: int,
    layer_delta_bytes: int,
    offload_host_budget_bytes: int,
    offload_pcie_ok: bool,
) -> tuple[int, ...]:
    """Plan defensive tiers across ranks when ``gradient_checkpointing=False`` is predicted to OOM.

    Layers ``0 .. start_layer - 1`` have already run uncheckpointed (``TIER_0``). For remaining layers
    ``start_layer .. num_layers - 1``, maximizes zero-recompute layers under the HBM ceiling using two-pass
    escalation:
      1. Assigns ``TIER_OFFLOAD`` up to the host RAM & PCIe slack gates (accounting for 1 in-flight pipeline layer
         of transient HBM so ``record_stream`` / lookahead prefetch never pushes peak past ``safe_cap_bytes``).
      2. Pass 2A: If excess HBM remains, converts remaining ``TIER_0`` layers to scoped ``TIER_F`` FIRST (saving
         ~92% layer HBM per layer without destroying existing ``TIER_OFFLOAD`` layers).
      3. Pass 2B: ONLY if every remaining layer is already non-``TIER_0`` and excess still exceeds zero, escalates
         ``TIER_OFFLOAD`` layers to ``TIER_F`` until safe.
    Places tiers contiguously as ``[TIER_F..., TIER_OFFLOAD..., TIER_0...]`` across ``start_layer .. num_layers - 1``
    so late ``TIER_0`` layers drain forward D2H before ``lm_head`` and free HBM first in backward before contiguous
    ``TIER_OFFLOAD`` 1-layer lookahead H2D prefetch begins.
    """
    if num_layers <= 0:
        return ()
    start = max(0, min(int(start_layer), num_layers))
    avail_layers = num_layers - start
    base_excess = predicted_peak_bytes - safe_cap_bytes
    if base_excess <= 0 or layer_delta_bytes <= 0 or avail_layers <= 0:
        return (TIER_0,) * num_layers

    offload_save = max(1, int(layer_delta_bytes * _TIER_OFFLOAD_HOST_RATIO))
    ckpt_save = max(1, int(layer_delta_bytes * 0.92))
    max_host_layers = (
        (offload_host_budget_bytes // offload_save)
        if (offload_pcie_ok and offload_host_budget_bytes >= offload_save)
        else 0
    )

    # Baseline all-TIER_F fallback count (0 offload layers, 0 pipeline overhead).
    tf_only = min(avail_layers, (base_excess + ckpt_save - 1) // ckpt_save)
    best_tf = tf_only
    best_toff = 0

    # When PCIe offload is eligible, account for 1 in-flight offload layer of pipeline HBM reserve and maximize
    # zero-recompute layers (minimum TIER_F, breaking ties by maximum TIER_0 / fewest PCIe transfers).
    if max_host_layers > 0:
        # Try offloading k layers (k >= 1): reserve 1 in-flight offload buffer in HBM alongside net savings.
        effective_excess = base_excess + offload_save
        k_cap = min(avail_layers, max_host_layers)
        # First take as many TIER_OFFLOAD layers as needed (up to k_cap), then Pass 2A converts remaining TIER_0 -> TIER_F.
        n_toff = min(k_cap, (effective_excess + offload_save - 1) // offload_save)
        rem_excess = effective_excess - n_toff * offload_save
        rem_t0 = avail_layers - n_toff
        n_tf = 0
        # Pass 2A: convert remaining TIER_0 -> TIER_F first (each saves full ckpt_save).
        if rem_excess > 0 and rem_t0 > 0:
            take_tf = min(rem_t0, (rem_excess + ckpt_save - 1) // ckpt_save)
            n_tf += take_tf
            rem_excess -= take_tf * ckpt_save
        # Pass 2B: only if ALL remaining layers are already non-TIER_0 and excess > 0, escalate TIER_OFFLOAD -> TIER_F.
        if rem_excess > 0 and n_toff > 0:
            extra_save = max(1, ckpt_save - offload_save)
            escalate = min(n_toff, (rem_excess + extra_save - 1) // extra_save)
            n_toff -= escalate
            n_tf += escalate
            rem_excess -= escalate * extra_save
        # Only adopt offload plan when it strictly reduces recomputed TIER_F layers vs pure TIER_F.
        if n_toff > 0 and n_tf < best_tf:
            best_tf = n_tf
            best_toff = n_toff

    best_t0 = avail_layers - best_tf - best_toff
    tiers = [TIER_0] * start + [TIER_F] * best_tf + [TIER_OFFLOAD] * best_toff + [TIER_0] * best_t0
    return tuple(tiers)


def _find_gemma4_gc_layers(model: nn.Module) -> list[GradientCheckpointingLayer]:
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    if not layers or not all(isinstance(layer, GradientCheckpointingLayer) for layer in layers):
        return []
    return layers


def _resolve_token_count(input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None) -> int:
    if isinstance(input_ids, torch.Tensor) and input_ids.ndim >= 2:
        return int(input_ids.shape[0] * input_ids.shape[1])
    if isinstance(inputs_embeds, torch.Tensor) and inputs_embeds.ndim >= 2:
        return int(inputs_embeds.shape[0] * inputs_embeds.shape[1])
    return 0


def set_tape_sac_rank_max(rank_max: Callable[[list[int], torch.device], list[int]]) -> None:
    """Supply the world MAX collective used to agree on activation budget inputs."""
    global _tape_sac_rank_max
    _tape_sac_rank_max = rank_max


def _world_max_int64(values: list[int], device: torch.device) -> list[int]:
    if not is_multi_rank_run():
        return values
    if _tape_sac_rank_max is None:
        raise RuntimeError(
            "TapeSAC needs a rank MAX collective for multi-rank training. Load through Halo's parallel loader."
        )
    return _tape_sac_rank_max(values, device)


def _infer_ep_and_sonic(layers: list[GradientCheckpointingLayer]) -> tuple[int, bool]:
    ep_size = 1
    sonic_eligible = False
    for layer in layers:
        experts = getattr(layer, "experts", None)
        if experts is None:
            continue
        ep_size = max(ep_size, int(getattr(experts, "ep_size", 1)))
        if (
            getattr(experts, "_use_grouped_mm", False)
            and getattr(experts, "_lowp", None) is None
            and not getattr(experts, "_expert_lora_attrs", ())
            and getattr(experts, "expert_tp_size", 1) == 1
            and hasattr(experts, "gate_up_proj")
            and hasattr(experts, "down_proj")
            and getattr(experts.gate_up_proj, "dtype", None) == torch.bfloat16
        ):
            sonic_eligible = True
    return ep_size, sonic_eligible


def _ensure_layer_scoped_checkpoint_func(layer: GradientCheckpointingLayer) -> None:
    """Install a ``RecomputeScope``-wrapped non-reentrant checkpoint func on a GC-off layer before engaging TIER_F."""
    cur = getattr(layer, "_gradient_checkpointing_func", None)
    if cur is None:
        base_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        layer._gradient_checkpointing_func = scoped_checkpoint_func(base_fn)
    elif not getattr(cur, "_ep_scoped", False):
        layer._gradient_checkpointing_func = scoped_checkpoint_func(cur)


class TapeSACController:
    """Per-model stateful controller managing GC-on 5-tier calibration AND defensive GC-off OOM prevention."""

    def __init__(
        self,
        model: nn.Module,
        layers: list[GradientCheckpointingLayer],
        *,
        device: torch.device,
        ep_group_size: int,
        sonic_moe_active: bool,
        gc_originally_on: bool = True,
    ) -> None:
        self.model = model
        self.layers = layers
        self.device = device
        self.ep_group_size = ep_group_size
        self.sonic_moe_active = sonic_moe_active
        self.gc_originally_on = gc_originally_on
        self.is_sliding = tuple(
            getattr(getattr(layer, "self_attn", None), "sliding_window", None) is not None for layer in layers
        )

        for idx, layer in enumerate(self.layers):
            setattr(layer, _LAYER_IDX_ATTR, idx)

        self._offload_engine: ActivationOffloadEngine | None = None
        self._host_budget_bytes: int = compute_host_offload_budget_bytes()

        # GC-On lifecycle: "warmup" (Step 1) -> "calibrate" (Step 2) -> "active" (Step 3+).
        # GC-Off lifecycle: "defensive_monitor" (checks Step 1 Layer 2; inert on 4k, activates offload/SAC on 16k+!).
        self.phase: str = "warmup" if gc_originally_on else "defensive_monitor"
        self.calibration: TapeSACCalibration | None = None
        default_tier = TIER_F if gc_originally_on else TIER_0
        self.base_tiers: tuple[int, ...] = (default_tier,) * len(layers)

        self._warmup_backward_done = False
        self._cal_backward_done = False
        self._cal_tokens = 0
        self._sample_input_bytes = 0
        self._sample_layer_delta_bytes = 0
        self._sample_layer_fwd_sec = 0.0
        self._sample_layer = self.layers[len(self.layers) // 2]
        self._orig_sample_ckpt = getattr(self._sample_layer, "_gradient_checkpointing_func", None)

        # Defensive GC-off tracking (world-uniform lockstep re-check after Step-1 optimizer-state allocation).
        self._max_safe_tokens: int = 0
        self._defensive_forwards_seen: int = 0
        self._defensive_post_opt_settled: bool = False
        self._defensive_step1_start_alloc: int = 0
        self._defensive_plans_by_tokens: dict[int, tuple[int, ...]] = {}
        self._defensive_layer_delta_by_tokens: dict[int, tuple[int, bool, int]] = {}
        self._defensive_probe_l0_mem: int = 0
        self._defensive_probe_l0_time: float = 0.0
        self._defensive_cur_tokens: int = 0

        if gc_originally_on:
            self._install_sample_probe()

    def _get_offload_engine(self) -> ActivationOffloadEngine:
        if self._offload_engine is None:
            self._offload_engine = ActivationOffloadEngine(
                self.device,
                host_budget_bytes=self._host_budget_bytes,
            )
            for layer in self.layers:
                setattr(layer, _OFFLOAD_ENGINE_ATTR, self._offload_engine)
        return self._offload_engine

    def _install_sample_probe(self) -> None:
        orig_ckpt = self._orig_sample_ckpt
        if orig_ckpt is None:
            return

        @functools.wraps(orig_ckpt)
        def _measuring(function: Any, *args: Any, **kwargs: Any) -> Any:
            def _wrapped(*call_args: Any, **call_kwargs: Any) -> Any:
                if not in_backward_pass():
                    if self.phase == "calibrate":
                        inp = call_args[0] if call_args else call_kwargs.get("hidden_states")
                        if isinstance(inp, torch.Tensor):
                            self._sample_input_bytes = inp.numel() * inp.element_size()
                        t0 = time.perf_counter()
                        try:
                            return function(*call_args, **call_kwargs)
                        finally:
                            self._sample_layer_fwd_sec = max(self._sample_layer_fwd_sec, time.perf_counter() - t0)
                    return function(*call_args, **call_kwargs)
                if self.phase == "warmup":
                    self._warmup_backward_done = True
                    return function(*call_args, **call_kwargs)
                if self.phase == "calibrate":
                    start = torch.cuda.memory_allocated(self.device)
                    try:
                        return function(*call_args, **call_kwargs)
                    finally:
                        end = torch.cuda.memory_allocated(self.device)
                        delta = max(0, (end - start) - self._sample_input_bytes)
                        if delta > self._sample_layer_delta_bytes:
                            self._sample_layer_delta_bytes = delta
                        self._cal_backward_done = True
                return function(*call_args, **call_kwargs)

            return orig_ckpt(_wrapped, *args, **kwargs)

        self._sample_layer._gradient_checkpointing_func = _measuring

    def _remove_sample_probe(self) -> None:
        if self._orig_sample_ckpt is not None:
            self._sample_layer._gradient_checkpointing_func = self._orig_sample_ckpt
            self._orig_sample_ckpt = None

    def _commit_calibration(self) -> None:
        self._remove_sample_probe()
        peak_alloc = int(torch.cuda.max_memory_allocated(self.device))
        peak_res = int(torch.cuda.max_memory_reserved(self.device))
        free_cuda, total_cuda = torch.cuda.mem_get_info(self.device)
        cur_res = int(torch.cuda.memory_reserved(self.device))
        non_torch = max(0, int(total_cuda - free_cuda) - cur_res)
        local_delta = int(self._sample_layer_delta_bytes)
        cal_tokens = max(1, int(self._cal_tokens))
        host_budget = int(self._host_budget_bytes)

        # Measure PCIe BW once ONLY if host offload budget is available.
        pcie_ok_local = 0
        if host_budget > 0 and local_delta > 0 and self._sample_layer_fwd_sec > 0.0:
            bw = measure_pcie_bandwidth_bps(self.device)
            offload_bytes = int(local_delta * _TIER_OFFLOAD_HOST_RATIO)
            est_recompute = self._sample_layer_fwd_sec
            if self.sonic_moe_active and cal_tokens > 0:
                est_recompute = min(est_recompute, max(0.002, cal_tokens * _SPARSE_MOE_RECOMPUTE_SEC_PER_TOK))
            pcie_ok_local = int(
                pcie_offload_slack_ok(
                    layer_offload_bytes=offload_bytes,
                    pcie_bw_bps=bw,
                    layer_fwd_sec=self._sample_layer_fwd_sec,
                    layer_delta_bytes=local_delta,
                    est_layer_recompute_sec=est_recompute,
                )
            )

        # One world-uniform MAX collective (negated values compute MIN across ranks).
        world_vals = _world_max_int64(
            [
                peak_alloc,
                peak_res,
                non_torch,
                local_delta,
                -int(total_cuda),
                cal_tokens,
                -host_budget,
                -pcie_ok_local,
            ],
            self.device,
        )
        (
            w_peak_alloc,
            w_peak_res,
            w_non_torch,
            w_delta,
            neg_min_total,
            w_cal_tokens,
            neg_min_host,
            neg_min_pcie_ok,
        ) = world_vals
        w_total = max(0, -neg_min_total)
        w_host_budget = max(0, -neg_min_host)
        w_pcie_ok = (-neg_min_pcie_ok) > 0

        self.calibration = TapeSACCalibration(
            total_device_bytes=w_total,
            peak_alloc_bytes=w_peak_alloc,
            peak_reserved_bytes=w_peak_res,
            non_torch_bytes=w_non_torch,
            layer_delta_bytes=w_delta,
            cal_tokens=max(1, w_cal_tokens),
            ep_group_size=self.ep_group_size,
            sonic_moe_active=self.sonic_moe_active,
            offload_host_budget_bytes=w_host_budget,
            offload_pcie_ok=w_pcie_ok,
        )
        self.base_tiers = solve_tape_sac_tiers(
            len(self.layers), self.calibration, token_scale=1.0, is_sliding=self.is_sliding
        )
        self.phase = "active"

        if is_global_main_process():
            counts = {t: self.base_tiers.count(t) for t in (TIER_0, TIER_OFFLOAD, TIER_1, TIER_2, TIER_F)}
            avail = compute_available_budget_bytes(
                total_device_bytes=w_total,
                peak_alloc_bytes=w_peak_alloc,
                peak_reserved_bytes=w_peak_res,
                non_torch_bytes=w_non_torch,
                ep_group_size=self.ep_group_size,
            )
            logger.info(
                "Gemma4 TapeSAC calibrated (layers=%d, ep=%d, cal_tokens=%d, peak=%.2f GiB, avail=%.2f GiB, "
                "layer_delta=%.1f MiB, offload_host=%.1f GiB, pcie_ok=%s, tiers=T0:%d/TOFF:%d/T1:%d/T2:%d/TF:%d)",
                len(self.layers),
                self.ep_group_size,
                self.calibration.cal_tokens,
                w_peak_alloc / (1024**3),
                avail / (1024**3),
                w_delta / (1024**2),
                w_host_budget / (1024**3),
                w_pcie_ok,
                counts[TIER_0],
                counts[TIER_OFFLOAD],
                counts[TIER_1],
                counts[TIER_2],
                counts[TIER_F],
            )

    def resolve_step_tiers(self, cur_tokens: int) -> tuple[int, ...]:
        """Advance GC-on calibration state and return this forward step's world-uniform per-layer tiers."""
        if not self.gc_originally_on:
            if cur_tokens > 0 and cur_tokens <= self._max_safe_tokens:
                return (TIER_0,) * len(self.layers)
            cached = self._defensive_plans_by_tokens.get(cur_tokens)
            if cached is not None:
                return cached
            return (TIER_0,) * len(self.layers)

        if self.phase == "warmup":
            if self._warmup_backward_done:
                self.phase = "calibrate"
                self._cal_tokens = max(self._cal_tokens, cur_tokens)
                torch.cuda.reset_peak_memory_stats(self.device)
            return (TIER_F,) * len(self.layers)

        if self.phase == "calibrate":
            self._cal_tokens = max(self._cal_tokens, cur_tokens)
            if self._cal_backward_done:
                self._commit_calibration()
            else:
                return (TIER_F,) * len(self.layers)

        assert self.calibration is not None
        world_tokens = _world_max_int64([cur_tokens], self.device)[0]
        if world_tokens <= 0:
            world_tokens = self.calibration.cal_tokens
        if world_tokens > int(self.calibration.cal_tokens * 1.05):
            scale = world_tokens / float(self.calibration.cal_tokens)
            return solve_tape_sac_tiers(
                len(self.layers), self.calibration, token_scale=scale, is_sliding=self.is_sliding
            )
        return self.base_tiers

    def _apply_tiers(self, tiers: tuple[int, ...], *, start_idx: int = 0, layer_delta_bytes: int = 0) -> None:
        has_offload = any(t == TIER_OFFLOAD for t in tiers[start_idx:])
        if has_offload:
            engine = self._get_offload_engine()
            if layer_delta_bytes > 0:
                engine.configure_inflight_limit(int(layer_delta_bytes * _TIER_OFFLOAD_HOST_RATIO))
            if start_idx == 0:
                engine.begin_step(self.model)
        for idx in range(start_idx, len(self.layers)):
            layer = self.layers[idx]
            tier = tiers[idx]
            setattr(layer, TAPE_SAC_TIER_ATTR, tier)
            if tier in (TIER_F, TIER_2):
                _ensure_layer_scoped_checkpoint_func(layer)
            layer.gradient_checkpointing = tier == TIER_F

    @contextlib.contextmanager
    def _defensive_gc_off_step_context(self, cur_tokens: int):
        """Zero-overhead defensive monitor for ``gradient_checkpointing=False`` runs.

        Monitors BOTH Step-1 Layer-2 activation growth AND live pre-step VRAM at the start of every step (catching
        the +50+ GiB HBM jump right after Step 1's optimizer lazily allocates ``exp_avg``/``exp_avg_sq``):
          - On ``1k/4k/8k`` (fits comfortably even after optimizer states exist), latches ``_max_safe_tokens`` with
            its post-optimizer baseline and runs with 0 hooks, 0 collectives, and 0 streams on Steps 3+.
          - On ``16k``/``32k``/``batch=max``, engages ``TIER_OFFLOAD`` (bounded to 2 in-flight D2H layers) + scoped
            ``TIER_F`` BEFORE forward OOMs (both mid-Step-1 if Step 1 alone would OOM, and pre-Step-2 immediately
            after optimizer states materialize!).
        """
        num_layers = len(self.layers)
        self._defensive_forwards_seen += 1

        # Fast path 1 (world-uniform settled): 0 collectives, 0 mem_get_info, 0 hooks, 0 overhead on Steps 3+!
        if self._defensive_post_opt_settled and cur_tokens > 0 and cur_tokens <= self._max_safe_tokens:
            yield
            return

        # Fast path 2 (world-uniform settled cached plan): 0 collectives, applies steady defensive tiers pre-step.
        cached_plan = self._defensive_plans_by_tokens.get(cur_tokens)
        if self._defensive_post_opt_settled and cached_plan is not None:
            cached_delta_info = self._defensive_layer_delta_by_tokens.get(cur_tokens)
            cached_delta = cached_delta_info[0] if cached_delta_info is not None else 0
            try:
                self._apply_tiers(cached_plan, start_idx=0, layer_delta_bytes=cached_delta)
                yield
            finally:
                for layer in self.layers:
                    setattr(layer, TAPE_SAC_TIER_ATTR, TIER_0)
                    layer.gradient_checkpointing = False
            return

        step_start_alloc = int(torch.cuda.memory_allocated(self.device))
        delta_info = self._defensive_layer_delta_by_tokens.get(cur_tokens)

        # Fast path 3 (Lockstep Pre-Step Post-Optimizer Re-evaluation): ALL ranks enter together whenever
        # Step 1 already measured exact layer_delta and post-optimizer HBM has not yet settled.
        # Every rank joins _world_max_int64 unconditionally (zero per-rank HBM branching before collective!).
        if not self._defensive_post_opt_settled and delta_info is not None and delta_info[0] > 0:
            step_start_res = int(torch.cuda.memory_reserved(self.device))
            free_cuda_start, total_cuda_start = torch.cuda.mem_get_info(self.device)
            cached_unused_start = max(0, step_start_res - step_start_alloc)
            avail_for_acts_start = int(free_cuda_start) + cached_unused_start
            non_torch_start = max(0, int(total_cuda_start - free_cuda_start) - step_start_res)

            w_delta, w_pcie_ok, w_host_budget = delta_info
            head_margin = max(_DEFENSIVE_FREE_FLOOR_BYTES, int(total_cuda_start * 0.06))
            pred_peak = step_start_alloc + num_layers * w_delta + head_margin
            w_vals = _world_max_int64(
                [
                    step_start_alloc,
                    pred_peak,
                    non_torch_start,
                    -int(total_cuda_start),
                    -avail_for_acts_start,
                    cur_tokens,
                ],
                self.device,
            )
            w_start_alloc, w_pred_peak, w_non_torch, neg_min_total, neg_min_avail, w_tokens = w_vals
            w_total = max(0, -neg_min_total)
            w_min_avail = max(0, -neg_min_avail)
            min_headroom = max(MIN_HEADROOM_BYTES, int(w_total * DEFENSIVE_MIN_HEADROOM_FRACTION))
            safe_cap = max(0, min(int(w_total * DEFENSIVE_GC_OFF_FRACTION), w_total - min_headroom) - w_non_torch)
            needed_avail = num_layers * w_delta + _DEFENSIVE_FREE_FLOOR_BYTES

            # Settle identically across all ranks once optimizer states materialize or max pre-opt rechecks elapse.
            if (
                w_start_alloc > self._defensive_step1_start_alloc + _DEFENSIVE_BASE_DRIFT_BYTES
                or self._defensive_forwards_seen >= _DEFENSIVE_MAX_PRE_OPT_RECHECKS
            ):
                self._defensive_post_opt_settled = True

            if w_pred_peak <= safe_cap and w_min_avail >= needed_avail:
                self._max_safe_tokens = max(self._max_safe_tokens, w_tokens)
                yield
                return

            # Compute effective excess from BOTH safe_cap and live free+cached deficit.
            avail_deficit = max(0, needed_avail - w_min_avail)
            effective_pred = max(w_pred_peak, safe_cap + avail_deficit)
            steady_tiers = solve_defensive_gc_off_tiers(
                num_layers,
                start_layer=0,
                predicted_peak_bytes=effective_pred,
                safe_cap_bytes=safe_cap,
                layer_delta_bytes=w_delta,
                offload_host_budget_bytes=w_host_budget,
                offload_pcie_ok=w_pcie_ok,
            )
            self._defensive_plans_by_tokens[cur_tokens] = steady_tiers
            if w_tokens != cur_tokens:
                self._defensive_plans_by_tokens[w_tokens] = steady_tiers
            min_unsafe = min(cur_tokens, w_tokens) if w_tokens > 0 else cur_tokens
            if self._max_safe_tokens >= min_unsafe:
                self._max_safe_tokens = max(0, min_unsafe - 1)

            if is_global_main_process():
                counts = {t: steady_tiers.count(t) for t in (TIER_0, TIER_OFFLOAD, TIER_1, TIER_2, TIER_F)}
                logger.info(
                    "Gemma4 TapeSAC defensive GC-off activated pre-step (tokens=%d, base_alloc=%.2f GiB, "
                    "avail=%.2f GiB, pred_peak=%.2f GiB, safe=%.2f GiB, delta=%.1f MiB/layer, "
                    "offload_host=%.1f GiB, pcie_ok=%s, tiers=T0:%d/TOFF:%d/TF:%d)",
                    w_tokens,
                    w_start_alloc / (1024**3),
                    w_min_avail / (1024**3),
                    effective_pred / (1024**3),
                    safe_cap / (1024**3),
                    w_delta / (1024**2),
                    w_host_budget / (1024**3),
                    w_pcie_ok,
                    counts[TIER_0],
                    counts[TIER_OFFLOAD],
                    counts[TIER_F],
                )

            try:
                self._apply_tiers(steady_tiers, start_idx=0, layer_delta_bytes=w_delta)
                yield
            finally:
                for layer in self.layers:
                    setattr(layer, TAPE_SAC_TIER_ATTR, TIER_0)
                    layer.gradient_checkpointing = False
            return

        # Probe Step 1 (or newly grown token length) at Layer 0 and Layer probe_idx = min(2, L - 1).
        probe_idx = min(2, num_layers - 1)
        if probe_idx <= 0:
            yield
            return

        self._defensive_cur_tokens = cur_tokens
        handles: list[Any] = []
        triggered_mid_step = [False]

        def _on_layer0_pre(_mod: nn.Module, _inp: Any) -> None:
            if in_backward_pass():
                return
            self._defensive_probe_l0_mem = int(torch.cuda.memory_allocated(self.device))
            self._defensive_probe_l0_time = time.perf_counter()

        def _on_probe_layer_post(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            if in_backward_pass():
                return
            mem_now = int(torch.cuda.memory_allocated(self.device))
            elapsed = max(1e-6, time.perf_counter() - self._defensive_probe_l0_time)
            delta_per_layer = max(0, (mem_now - self._defensive_probe_l0_mem) // probe_idx)
            layer_fwd_sec = elapsed / float(probe_idx)

            free_cuda, total_cuda = torch.cuda.mem_get_info(self.device)
            cur_res = int(torch.cuda.memory_reserved(self.device))
            non_torch = max(0, int(total_cuda - free_cuda) - cur_res)
            head_margin = max(_DEFENSIVE_FREE_FLOOR_BYTES, int(total_cuda * 0.06))
            pred_peak = mem_now + (num_layers - probe_idx) * delta_per_layer + head_margin

            host_budget = int(self._host_budget_bytes)
            pcie_ok_local = 0
            if host_budget > 0 and delta_per_layer > 0:
                bw = measure_pcie_bandwidth_bps(self.device)
                est_recompute = layer_fwd_sec
                if self.sonic_moe_active and cur_tokens > 0:
                    est_recompute = min(est_recompute, max(0.002, cur_tokens * _SPARSE_MOE_RECOMPUTE_SEC_PER_TOK))
                pcie_ok_local = int(
                    pcie_offload_slack_ok(
                        layer_offload_bytes=int(delta_per_layer * _TIER_OFFLOAD_HOST_RATIO),
                        pcie_bw_bps=bw,
                        layer_fwd_sec=layer_fwd_sec,
                        layer_delta_bytes=delta_per_layer,
                        est_layer_recompute_sec=est_recompute,
                    )
                )

            w_vals = _world_max_int64(
                [
                    step_start_alloc,
                    pred_peak,
                    delta_per_layer,
                    non_torch,
                    -int(total_cuda),
                    cur_tokens,
                    -host_budget,
                    -pcie_ok_local,
                ],
                self.device,
            )
            w_start_alloc, w_pred_peak, w_delta, w_non_torch, neg_min_total, w_tokens, neg_min_host, neg_min_pcie = (
                w_vals
            )
            w_total = max(0, -neg_min_total)
            w_host_budget = max(0, -neg_min_host)
            w_pcie_ok = (-neg_min_pcie) > 0

            if self._defensive_step1_start_alloc == 0:
                self._defensive_step1_start_alloc = w_start_alloc

            # Always record per-layer activation delta so Step 2 can immediately re-check after optimizer allocation.
            if w_delta > 0:
                self._defensive_layer_delta_by_tokens[cur_tokens] = (w_delta, w_pcie_ok, w_host_budget)
                if w_tokens != cur_tokens:
                    self._defensive_layer_delta_by_tokens[w_tokens] = (w_delta, w_pcie_ok, w_host_budget)

            min_headroom = max(MIN_HEADROOM_BYTES, int(w_total * DEFENSIVE_MIN_HEADROOM_FRACTION))
            safe_cap = max(0, min(int(w_total * DEFENSIVE_GC_OFF_FRACTION), w_total - min_headroom) - w_non_torch)

            if w_pred_peak <= safe_cap:
                self._max_safe_tokens = max(self._max_safe_tokens, w_tokens)
                return

            # Predicted OOM on GC-off run! Engage TIER_OFFLOAD + scoped TIER_F on remaining layers BEFORE OOM!
            step1_tiers = solve_defensive_gc_off_tiers(
                num_layers,
                start_layer=probe_idx,
                predicted_peak_bytes=w_pred_peak,
                safe_cap_bytes=safe_cap,
                layer_delta_bytes=w_delta,
                offload_host_budget_bytes=w_host_budget,
                offload_pcie_ok=w_pcie_ok,
            )
            steady_tiers = solve_defensive_gc_off_tiers(
                num_layers,
                start_layer=0,
                predicted_peak_bytes=w_pred_peak,
                safe_cap_bytes=safe_cap,
                layer_delta_bytes=w_delta,
                offload_host_budget_bytes=w_host_budget,
                offload_pcie_ok=w_pcie_ok,
            )
            self._defensive_plans_by_tokens[cur_tokens] = steady_tiers
            if w_tokens != cur_tokens:
                self._defensive_plans_by_tokens[w_tokens] = steady_tiers

            triggered_mid_step[0] = True
            if any(t == TIER_OFFLOAD for t in step1_tiers[probe_idx:]):
                engine = self._get_offload_engine()
                engine.configure_inflight_limit(int(w_delta * _TIER_OFFLOAD_HOST_RATIO))
                engine.begin_step(self.model)
            self._apply_tiers(step1_tiers, start_idx=probe_idx, layer_delta_bytes=w_delta)

            if is_global_main_process():
                counts = {t: steady_tiers.count(t) for t in (TIER_0, TIER_OFFLOAD, TIER_1, TIER_2, TIER_F)}
                logger.info(
                    "Gemma4 TapeSAC defensive GC-off activated (tokens=%d, pred_peak=%.2f GiB > safe=%.2f GiB, "
                    "delta=%.1f MiB/layer, offload_host=%.1f GiB, pcie_ok=%s, steady=T0:%d/TOFF:%d/TF:%d)",
                    w_tokens,
                    w_pred_peak / (1024**3),
                    safe_cap / (1024**3),
                    w_delta / (1024**2),
                    w_host_budget / (1024**3),
                    w_pcie_ok,
                    counts[TIER_0],
                    counts[TIER_OFFLOAD],
                    counts[TIER_F],
                )

        handles.append(self.layers[0].register_forward_pre_hook(_on_layer0_pre))
        # Post-hook on layer (probe_idx - 1) so layers[probe_idx..L-1] receive their defensive tier BEFORE entering __call__.
        handles.append(self.layers[probe_idx - 1].register_forward_hook(_on_probe_layer_post))
        try:
            yield
        finally:
            for h in handles:
                h.remove()
            if triggered_mid_step[0]:
                for layer in self.layers:
                    setattr(layer, TAPE_SAC_TIER_ATTR, TIER_0)
                    layer.gradient_checkpointing = False

    @contextlib.contextmanager
    def step_context(self, cur_tokens: int):
        """Apply this step's TapeSAC tiers during forward and restore every layer to its original GC state on exit."""
        if not self.gc_originally_on:
            with self._defensive_gc_off_step_context(cur_tokens):
                yield
            return

        tiers = self.resolve_step_tiers(cur_tokens)
        if all(t == TIER_F for t in tiers):
            yield
            return
        cal_delta = self.calibration.layer_delta_bytes if self.calibration is not None else 0
        try:
            self._apply_tiers(tiers, start_idx=0, layer_delta_bytes=cal_delta)
            yield
        finally:
            for layer in self.layers:
                setattr(layer, TAPE_SAC_TIER_ATTR, TIER_F)
                layer.gradient_checkpointing = True


def _get_or_init_controller(model: nn.Module) -> TapeSACController | None:
    existing = getattr(model, _CONTROLLER_ATTR, None)
    if existing is not None:
        return None if existing is False else existing
    if not tape_sac_enabled() or not torch.cuda.is_available() or torch.compiler.is_compiling():
        return None
    layers = _find_gemma4_gc_layers(model)
    if not layers:
        setattr(model, _CONTROLLER_ATTR, False)
        return None

    gc_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
    all_on = all(gc_flags)
    all_off = not any(gc_flags)
    if not (all_on or all_off):
        # Respect explicit mixed every_n_layers user policies.
        setattr(model, _CONTROLLER_ATTR, False)
        return None

    # Refuse pipeline-parallel split models where this rank owns a subset of decoder layers.
    expected_layers = get_config_field(getattr(model, "config", None), "num_hidden_layers")
    if isinstance(expected_layers, int) and expected_layers > 0 and len(layers) != expected_layers:
        setattr(model, _CONTROLLER_ATTR, False)
        return None

    if all_on and getattr(layers[len(layers) // 2], "_gradient_checkpointing_func", None) is None:
        setattr(model, _CONTROLLER_ATTR, False)
        return None

    first_param = next((p for p in layers[0].parameters() if p.is_cuda), None)
    if first_param is None:
        return None
    ep_size, sonic_active = _infer_ep_and_sonic(layers)
    controller = TapeSACController(
        model,
        layers,
        device=first_param.device,
        ep_group_size=ep_size,
        sonic_moe_active=sonic_active,
        gc_originally_on=all_on,
    )
    setattr(model, _CONTROLLER_ATTR, controller)
    return controller


@contextlib.contextmanager
def tape_sac_step_context(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
):
    """Context manager wrapping Gemma 4 forward passes; 0-cost no-op during eval, ``no_grad``, or safe GC-off."""
    if not (model.training and torch.is_grad_enabled()) or torch.compiler.is_compiling():
        yield
        return
    controller = _get_or_init_controller(model)
    if controller is None:
        yield
        return
    cur_tokens = _resolve_token_count(input_ids, inputs_embeds)
    with controller.step_context(cur_tokens):
        yield


@contextlib.contextmanager
def tape_sac_layer_context(layer: nn.Module):
    """Per-layer activation offload hook context; zero-overhead no-op unless layer is assigned ``TIER_OFFLOAD``."""
    if getattr(layer, TAPE_SAC_TIER_ATTR, TIER_0) != TIER_OFFLOAD or not torch.is_grad_enabled():
        yield
        return
    engine = getattr(layer, _OFFLOAD_ENGINE_ATTR, None)
    if engine is None:
        yield
        return
    layer_idx = int(getattr(layer, _LAYER_IDX_ATTR, 0))
    with engine.layer_context(layer_idx, layer=layer):
        yield


__all__ = [
    "ActivationOffloadEngine",
    "DEFENSIVE_GC_OFF_FRACTION",
    "DENSE_BUDGET_FRACTION",
    "MAX_FRAG_OVERHEAD_FRACTION",
    "MIN_HEADROOM_BYTES",
    "MIN_HEADROOM_FRACTION",
    "TAPE_SAC_TIER_ATTR",
    "TIER_0",
    "TIER_1",
    "TIER_2",
    "TIER_F",
    "TIER_OFFLOAD",
    "TapeSACCalibration",
    "TapeSACController",
    "compute_available_budget_bytes",
    "compute_host_offload_budget_bytes",
    "measure_pcie_bandwidth_bps",
    "pcie_offload_slack_ok",
    "solve_defensive_gc_off_tiers",
    "solve_tape_sac_tiers",
    "tape_sac_enabled",
    "tape_sac_layer_context",
    "tape_sac_offload_enabled",
    "tape_sac_step_context",
]
