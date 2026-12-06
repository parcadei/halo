"""Memory-budgeted selective activation checkpointing (TapeSAC) with live steady-state calibration, world-uniform
rank consensus, and exact cheap-op saved-tensor replay.

Why this exists:
- Whole-layer gradient checkpointing recomputes every layer even when tens of GiB of HBM sit idle.
- Flipping ``layer.gradient_checkpointing`` inside the model backbone's forward loop (and restoring the original
  flags in ``finally``) leaves Halo's sensitive checkpointing/trainer modules untouched, keeps ``RecomputeScope``
  intact on any layer remaining at Tier-F, and guarantees identical policy decisions across all FSDP2/EP ranks via
  one world-wide ``all_reduce(MAX)``.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.ranks import get_local_world_size, is_global_main_process

try:
    from accelerate.state import GradientState as _GradientState
except ImportError:
    _GradientState = None  # type: ignore[assignment]

try:
    from halo.distributed.mesh import MeshDim as _MeshDim
    from halo.distributed.mesh import has_mesh_dim as _has_mesh_dim
except ImportError:
    _MeshDim = None  # type: ignore[assignment]
    _has_mesh_dim = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Tier constants:
#   TIER_0       = full uncheckpointed (0 recompute)
#   TIER_1       = uncheckpointed + cheap-op saved-tensor replay eviction
#   TIER_OFFLOAD = uncheckpointed + slack-bounded PCIe Gen5 async double-buffered offload of largest layer activation
#   TIER_F       = full-layer gradient checkpointing (keeping RecomputeScope intact)
TIER_0 = 0
TIER_1 = 1
TIER_OFFLOAD = 2
TIER_F = 3

# Stricter than Halo's static planner (0.75 EP / 0.85 dense) to preserve a dropless-EP skew cushion.
EP_BUDGET_FRACTION = 0.72
DENSE_BUDGET_FRACTION = 0.80
MIN_HEADROOM_BYTES = 8 * 1024**3
MIN_HEADROOM_FRACTION = 0.12
EMERGENCY_ALLOC_FRACTION = 0.86

# Fixed-point scale for encoding reserved/allocated ratio inside the int64 world reduction.
_RATIO_SCALE = 10**6

# Slack-bounded PCIe Gen5 offload constants (0 exposed stall + Linux OOM-killer safe pinned RAM cap).
_OFFLOAD_SLACK_FRACTION = 0.85
_OFFLOAD_MIN_BYTES = 8 * 1024**2
_OFFLOAD_HOST_RAM_FRACTION = 0.25
_OFFLOAD_HOST_CAP_BYTES = 32 * 1024**3
_OFFLOAD_PROBE_BYTES = 16 * 1024**2
_OFFLOAD_BYTES_RATIO: dict[str, float] = {
    "linear_attention": 0.42,
    "moe": 0.45,
    "full_attention": 0.40,
    "mlp": 0.45,
}

# Conservative Tier-1 activation retention factors (after evicting norm / ReLU^2 outputs) and replay compute factors.
_BLOCK_TYPES = ("linear_attention", "full_attention", "moe", "mlp")
_HYBRID_BLOCK_TYPES = frozenset(("linear_attention", "full_attention", "moe"))
_TIER1_BYTES_RATIO: dict[str, float] = {
    "linear_attention": 0.90,
    "full_attention": 0.90,
    "moe": 0.80,
    "mlp": 0.78,
}
_TIER1_SPEED_RATIO: dict[str, float] = {
    "linear_attention": 0.97,
    "full_attention": 0.97,
    "moe": 0.96,
    "mlp": 0.95,
}
_DEFAULT_BLOCK_US: dict[str, int] = {
    "linear_attention": 450,
    "full_attention": 300,
    "moe": 500,
    "mlp": 250,
}

_replay_tls = threading.local()


def tape_sac_enabled() -> bool:
    """Whether dynamic TapeSAC is enabled (default on; ``HALO_TAPE_SAC=0`` disables)."""
    return env_flag("HALO_TAPE_SAC", True)


def tape_sac_offload_enabled() -> bool:
    """Whether slack-bounded PCIe Gen5 ``TIER_OFFLOAD`` is enabled (default on; ``HALO_TAPE_SAC_OFFLOAD=0`` disables)."""
    return env_flag("HALO_TAPE_SAC_OFFLOAD", True)


def _read_host_pinned_budget_bytes() -> int:
    """Per-rank pinned host RAM cap: ``min(25% MemAvailable / local_world_size, 32 GiB)`` from ``/proc/meminfo``."""
    try:
        mem_avail_kb = 0
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                    break
        if mem_avail_kb <= 0:
            return 0
        local_ws = max(1, int(get_local_world_size()))
        per_rank = int((mem_avail_kb * 1024) * _OFFLOAD_HOST_RAM_FRACTION) // local_ws
        return min(per_rank, _OFFLOAD_HOST_CAP_BYTES)
    except Exception:
        return 0


def _measure_pcie_bw_bytes_per_ms(device: torch.device) -> int:
    """One-shot 16 MiB pinned D2H+H2D bandwidth probe (<1 ms) returning conservative bytes/ms, or 0 if unavailable."""
    if not tape_sac_offload_enabled() or device.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        with torch.inference_mode(False), torch.no_grad():
            host = torch.empty(_OFFLOAD_PROBE_BYTES, dtype=torch.uint8, pin_memory=True)
            dev = torch.empty(_OFFLOAD_PROBE_BYTES, dtype=torch.uint8, device=device)
            host.copy_(dev, non_blocking=True)
            dev.copy_(host, non_blocking=True)
            torch.cuda.synchronize(device)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            host.copy_(dev, non_blocking=True)
            dev.copy_(host, non_blocking=True)
            ev_e.record()
            torch.cuda.synchronize(device)
            ms = float(ev_s.elapsed_time(ev_e))
            if ms <= 0.0:
                return 0
            return max(1, int((2 * _OFFLOAD_PROBE_BYTES) / ms))
    except Exception:
        return 0


def _should_sync_gradients() -> bool:
    """True on the final gradient-accumulation micro-step (or when Accelerate's GradientState is absent)."""
    if _GradientState is None:
        return True
    try:
        return bool(_GradientState().sync_gradients)
    except Exception:
        return True


def _is_pp_enabled(model_layers: Sequence[nn.Module], config: Any) -> bool:
    """Detect pipeline parallelism via layer-count mismatch or active PP mesh dim."""
    num_hidden = getattr(config, "num_hidden_layers", None)
    if isinstance(num_hidden, int) and num_hidden > 0 and len(model_layers) != num_hidden:
        return True
    if _has_mesh_dim is not None and _MeshDim is not None:
        try:
            if _has_mesh_dim(_MeshDim.PP):
                return True
        except Exception:
            pass
    return False


def _is_ep_model(layers: Sequence[nn.Module]) -> bool:
    """Whether any layer holds an Expert-Parallel MoE module with ``ep_size > 1``."""
    for layer in layers:
        mixer = getattr(layer, "mixer", None)
        if mixer is None:
            continue
        ep_cfg = getattr(mixer, "ep_config", None)
        if ep_cfg is not None and getattr(ep_cfg, "ep_size", 1) > 1:
            return True
        if getattr(mixer, "ep_size", 1) > 1:
            return True
    return False


def _has_external_checkpoint_wrapper(layers: Sequence[nn.Module]) -> bool:
    """Detect Halo's built-in ``StepMemoryProbe`` or activation offload wrappers so TapeSAC never fights them."""
    for layer in layers:
        fn = getattr(layer, "_gradient_checkpointing_func", None)
        seen: set[int] = set()
        while fn is not None and id(fn) not in seen:
            seen.add(id(fn))
            qual = getattr(fn, "__qualname__", "") or ""
            name = getattr(fn, "__name__", "") or ""
            if "StepMemoryProbe" in qual or "offload" in qual.lower() or "offload" in name.lower():
                return True
            if getattr(fn, "keywords", None) and fn.keywords.get("offload"):
                return True
            fn = getattr(fn, "__wrapped__", None) or getattr(fn, "func", None)
    return False


def _block_type_of(layer: nn.Module) -> str:
    bt = getattr(layer, "block_type", None)
    if bt in _BLOCK_TYPES:
        return str(bt)
    mixer_name = type(getattr(layer, "mixer", None)).__name__.lower()
    if "mamba" in mixer_name or "linear" in mixer_name:
        return "linear_attention"
    if "attn" in mixer_name or "attention" in mixer_name:
        return "full_attention"
    if "moe" in mixer_name:
        return "moe"
    return "mlp"


# ---------------------------------------------------------------------------
# Tier-1 saved-tensor replay hooks (cheap elementwise/norm eviction)
# ---------------------------------------------------------------------------


class _ReplayToken:
    __slots__ = ("fn", "args")

    def __init__(self, fn: Callable[..., torch.Tensor], args: tuple[Any, ...]):
        self.fn = fn
        self.args = args


def _replay_stack() -> list[dict[int, _ReplayToken]]:
    stack = getattr(_replay_tls, "stack", None)
    if stack is None:
        stack = _replay_tls.stack = []
    return stack


def register_tape_sac_replay(tensor: torch.Tensor, fn: Callable[..., torch.Tensor], args: tuple[Any, ...]) -> None:
    """Register a zero-extra-byte replay recipe for ``tensor`` when executing inside an active Tier-1 region."""
    stack = _replay_stack()
    if stack and torch.is_grad_enabled() and isinstance(tensor, torch.Tensor):
        stack[-1][id(tensor)] = _ReplayToken(fn, args)


def replay_rms_norm(x: torch.Tensor, norm_module: nn.Module, eps: float) -> torch.Tensor:
    """Recompute ``NemotronHRMSNorm`` using the module's live (FSDP2-unsharded) weight during backward unpack."""
    weight = norm_module.weight
    shape = (x.shape[-1],)
    with torch.no_grad():
        if weight.dtype == x.dtype:
            return F.rms_norm(x, shape, weight, eps)
        if not weight.requires_grad and x.dtype in (torch.bfloat16, torch.float16):
            return F.rms_norm(x, shape, weight.to(x.dtype), eps)
        return F.rms_norm(x.float(), shape, weight.float(), eps).type_as(x)


@contextlib.contextmanager
def tape_sac_tier1_region():
    """Active Tier-1 ``saved_tensors_hooks`` region that evicts registered cheap-FLOP activations on pack and
    recomputes them deterministically on backward unpack."""
    registry: dict[int, _ReplayToken] = {}
    stack = _replay_stack()
    stack.append(registry)

    def _pack(tensor: torch.Tensor):
        token = registry.get(id(tensor))
        return token if token is not None else tensor

    def _unpack(packed):
        if isinstance(packed, _ReplayToken):
            return packed.fn(*packed.args)
        return packed

    try:
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield
    finally:
        stack.pop()
        registry.clear()


# ---------------------------------------------------------------------------
# Slack-bounded PCIe Gen5 async double-buffered Tier-Offload engine
# ---------------------------------------------------------------------------


class _OffloadHandle:
    """Lightweight handle returned by ``saved_tensors_hooks`` representing one offloaded activation tensor."""

    __slots__ = (
        "seq_pos",
        "layer_idx",
        "shape",
        "dtype",
        "nbytes",
        "host_buf",
        "d2h_done",
        "h2d_done",
        "prefetched_slot",
        "prefetched_buf",
    )

    def __init__(
        self,
        seq_pos: int,
        layer_idx: int,
        shape: torch.Size,
        dtype: torch.dtype,
        nbytes: int,
        host_buf: torch.Tensor,
        d2h_done: Any,
    ) -> None:
        self.seq_pos = seq_pos
        self.layer_idx = layer_idx
        self.shape = shape
        self.dtype = dtype
        self.nbytes = nbytes
        self.host_buf = host_buf
        self.d2h_done = d2h_done
        self.h2d_done: Any = None
        self.prefetched_slot: int = -1
        self.prefetched_buf: torch.Tensor | None = None


class TapeSACOffloadEngine:
    """Per-backbone double-buffered PCIe Gen5 activation offload engine:
    - Offloads at most ONE large layer-local activation tensor per ``TIER_OFFLOAD`` layer strictly within its
      computed PCIe slack cap (``<= 0.85 * fwd_ms * pcie_bw``).
    - Reuses per-layer pinned host byte buffers bounded by ``host_budget_bytes``.
    - Uses a 2-slot GPU prefetch ring with 1-layer backward lookahead and ``weakref`` liveness guards so no ring slot
      can ever be overwritten while a returned view is still referenced."""

    def __init__(self, device: torch.device, host_budget_bytes: int) -> None:
        self.device = device
        self.host_budget_bytes = max(0, int(host_budget_bytes))
        self._is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._d2h_stream = torch.cuda.Stream(device=device) if self._is_cuda else None
        self._h2d_stream = torch.cuda.Stream(device=device) if self._is_cuda else None
        self._host_slabs: dict[int, torch.Tensor] = {}
        self._gpu_ring: list[torch.Tensor | None] = [None, None]
        self._ring_free_evt: list[Any] = [None, None]
        self._ring_refs: list[weakref.ref | None] = [None, None]
        self._handles: list[_OffloadHandle] = []
        self._used_host_bytes: int = 0

    def reset_step(self) -> None:
        self._handles.clear()
        self._used_host_bytes = 0
        self._ring_refs = [None, None]

    def _acquire_host_slab(self, layer_idx: int, nbytes: int) -> torch.Tensor | None:
        if self._used_host_bytes + nbytes > self.host_budget_bytes:
            return None
        slab = self._host_slabs.get(layer_idx)
        if slab is None or slab.numel() < nbytes:
            other_bytes = sum(t.numel() for k, t in self._host_slabs.items() if k != layer_idx)
            if other_bytes + nbytes > self.host_budget_bytes:
                return None
            slab = torch.empty(nbytes, dtype=torch.uint8, pin_memory=self._is_cuda)
            self._host_slabs[layer_idx] = slab
        self._used_host_bytes += nbytes
        return slab[:nbytes]

    def _start_prefetch(self, handle: _OffloadHandle) -> None:
        if handle.prefetched_buf is not None:
            return
        slot = handle.seq_pos % 2
        if not self._is_cuda:
            buf = torch.empty(handle.nbytes, dtype=torch.uint8, device=self.device)
            buf.copy_(handle.host_buf)
            handle.prefetched_slot = -1
            handle.prefetched_buf = buf
            return

        prev_ref = self._ring_refs[slot]
        can_reuse_ring = prev_ref is None or prev_ref() is None
        if can_reuse_ring:
            ring_buf = self._gpu_ring[slot]
            if ring_buf is None or ring_buf.numel() < handle.nbytes:
                ring_buf = torch.empty(handle.nbytes, dtype=torch.uint8, device=self.device)
                self._gpu_ring[slot] = ring_buf
            dst = ring_buf[: handle.nbytes]
            used_slot = slot
        else:
            dst = torch.empty(handle.nbytes, dtype=torch.uint8, device=self.device)
            used_slot = -1

        assert self._h2d_stream is not None
        with torch.cuda.stream(self._h2d_stream):
            if handle.d2h_done is not None:
                self._h2d_stream.wait_event(handle.d2h_done)
            if used_slot >= 0 and self._ring_free_evt[used_slot] is not None:
                self._h2d_stream.wait_event(self._ring_free_evt[used_slot])
            dst.copy_(handle.host_buf, non_blocking=True)
            h2d_done = torch.cuda.Event()
            h2d_done.record(self._h2d_stream)
        handle.prefetched_slot = used_slot
        handle.prefetched_buf = dst
        handle.h2d_done = h2d_done

    @contextlib.contextmanager
    def layer_region(self, layer_idx: int, max_offload_bytes: int, min_offload_bytes: int = _OFFLOAD_MIN_BYTES):
        """Enter a ``TIER_OFFLOAD`` region for ``layer_idx``, offloading at most one large layer-local activation
        tensor within ``[min_offload_bytes, max_offload_bytes]``."""
        offloaded = [False]

        def _pack(tensor: torch.Tensor):
            if offloaded[0] or not isinstance(tensor, torch.Tensor) or isinstance(tensor, nn.Parameter):
                return tensor
            if tensor.device != self.device or not tensor.is_contiguous() or tensor.storage_offset() != 0:
                return tensor
            nbytes = int(tensor.numel() * tensor.element_size())
            if nbytes < min_offload_bytes or nbytes > max_offload_bytes:
                return tensor
            if int(tensor.untyped_storage().nbytes()) != nbytes:
                return tensor
            host_buf = self._acquire_host_slab(layer_idx, nbytes)
            if host_buf is None:
                return tensor

            raw_u8 = tensor.detach().view(torch.uint8).reshape(nbytes)
            d2h_done = None
            if self._is_cuda:
                assert self._d2h_stream is not None
                cur = torch.cuda.current_stream(self.device)
                fwd_ready = torch.cuda.Event()
                fwd_ready.record(cur)
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(fwd_ready)
                    host_buf.copy_(raw_u8, non_blocking=True)
                    d2h_done = torch.cuda.Event()
                    d2h_done.record(self._d2h_stream)
                tensor.record_stream(self._d2h_stream)
            else:
                host_buf.copy_(raw_u8)

            offloaded[0] = True
            handle = _OffloadHandle(
                seq_pos=len(self._handles),
                layer_idx=layer_idx,
                shape=tensor.shape,
                dtype=tensor.dtype,
                nbytes=nbytes,
                host_buf=host_buf,
                d2h_done=d2h_done,
            )
            self._handles.append(handle)
            return handle

        def _unpack(packed):
            if not isinstance(packed, _OffloadHandle):
                return packed
            handle = packed
            if handle.prefetched_buf is None:
                self._start_prefetch(handle)

            if self._is_cuda:
                cur = torch.cuda.current_stream(self.device)
                if handle.h2d_done is not None:
                    cur.wait_event(handle.h2d_done)
                prev_pos = handle.seq_pos - 1
                if prev_pos >= 0:
                    prev_handle = self._handles[prev_pos]
                    prev_slot = prev_pos % 2
                    ev_free = torch.cuda.Event()
                    ev_free.record(cur)
                    self._ring_free_evt[prev_slot] = ev_free
                    self._start_prefetch(prev_handle)
            elif handle.seq_pos > 0:
                self._start_prefetch(self._handles[handle.seq_pos - 1])

            buf = handle.prefetched_buf
            assert buf is not None
            restored = buf.view(handle.dtype).view(handle.shape)
            if self._is_cuda:
                buf.record_stream(torch.cuda.current_stream(self.device))
                if handle.prefetched_slot >= 0:
                    self._ring_refs[handle.prefetched_slot] = weakref.ref(restored)
            handle.prefetched_buf = None
            handle.d2h_done = None
            handle.h2d_done = None
            return restored

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield


# ---------------------------------------------------------------------------
# Calibration data & deterministic Pareto knapsack solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TapeSACCalibration:
    """World-agreed steady-state memory, compute, and PCIe DMA profile measured on Step 2 (all layers at Tier-F)."""

    peak_alloc: int
    head_phase_peak: int
    reserved_peak: int
    non_torch_bytes: int
    total_device_bytes: int
    layer_input_bytes: int
    cal_tokens: int
    is_ep: bool
    recompute_bytes_by_type: dict[str, int]
    fwd_us_by_type: dict[str, int]
    pcie_bw_bytes_per_ms: int = 0
    host_pinned_budget_bytes: int = 0
    laminar_dp: bool = False


def available_activation_budget(cal: TapeSACCalibration) -> int:
    """Maximum additional allocated bytes permitted above Step 2's baseline peak, respecting both the fractional
    budget cap (0.72 EP / 0.80 dense), the absolute headroom floor (``max(8 GiB, 12%)``), non-torch buffers, and
    the observed allocator reserved-to-allocated fragmentation ratio."""
    frac = EP_BUDGET_FRACTION if cal.is_ep else DENSE_BUDGET_FRACTION
    floor = max(MIN_HEADROOM_BYTES, int(cal.total_device_bytes * MIN_HEADROOM_FRACTION))
    device_cap = min(int(cal.total_device_bytes * frac), cal.total_device_bytes - floor)
    device_share = max(0, device_cap - cal.non_torch_bytes)
    denom = max(cal.reserved_peak, cal.peak_alloc, 1)
    budget_alloc = (device_share * cal.peak_alloc) // denom
    baseline = max(cal.peak_alloc, cal.head_phase_peak)
    return max(0, budget_alloc - baseline)


@functools.lru_cache(maxsize=8)
def _solve_heterogeneous_tiers(
    prices: tuple[tuple[int, int, int, int], ...], budget: int
) -> tuple[tuple[int, ...], int]:
    """Maximize saved microseconds within the byte budget across nested tiers."""
    frontier: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}
    for bytes_t0, bytes_t1, us_t0, us_t1 in prices:
        next_states: dict[int, tuple[int, tuple[int, ...]]] = {}
        for used, (saved, plan) in frontier.items():
            for tier, cost, gain in ((TIER_0, bytes_t0, us_t0), (TIER_1, bytes_t1, us_t1), (TIER_F, 0, 0)):
                extra = used + cost
                value = saved + gain
                if extra <= budget and value > next_states.get(extra, (-1, ()))[0]:
                    next_states[extra] = (value, (*plan, tier))

        # A cheaper prefix saving as much time can take every suffix the dearer prefix can.
        frontier = {}
        best_saved = -1
        for extra, state in sorted(next_states.items()):
            if state[0] > best_saved:
                frontier[extra] = state
                best_saved = state[0]
    used = next(reversed(frontier))
    return frontier[used][1], used


def solve_tape_sac_policy(
    cal: TapeSACCalibration,
    layer_types: Sequence[str],
    *,
    current_tokens: int | None = None,
    emergency_fallback: bool = False,
) -> tuple[tuple[int, ...], int]:
    """Deterministic tier assignment under the calibrated activation budget.
    Returns ``(tiers, predicted_extra_bytes)``."""
    n_layers = len(layer_types)
    if emergency_fallback or n_layers == 0:
        return (TIER_F,) * n_layers, 0

    avail = available_activation_budget(cal)
    if avail <= 0:
        return (TIER_F,) * n_layers, 0

    # Linearly rescale extra activation bytes when a micro-batch carries more tokens than calibrated Step 2.
    cal_tok = max(cal.cal_tokens, 1)
    cur_tok = cal_tok if current_tokens is None else max(current_tokens, 1)
    scale = (
        (cur_tok / cal_tok) * 1.05
        if cur_tok > int(cal_tok * 1.05)
        else (cur_tok / cal_tok if cur_tok > cal_tok else 1.0)
    )

    bytes_t0: list[int] = []
    bytes_t1: list[int] = []
    us_t0: list[int] = []
    us_t1: list[int] = []
    for bt in layer_types:
        raw_delta = cal.recompute_bytes_by_type.get(bt, 0)
        net_delta = max(0, raw_delta - cal.layer_input_bytes)
        b0 = int(net_delta * scale)
        b1 = int(b0 * _TIER1_BYTES_RATIO.get(bt, 0.85))
        t0 = max(1, cal.fwd_us_by_type.get(bt, _DEFAULT_BLOCK_US.get(bt, 300)))
        t1 = max(1, int(t0 * _TIER1_SPEED_RATIO.get(bt, 0.96)))
        bytes_t0.append(b0)
        bytes_t1.append(b1)
        us_t0.append(t0)
        us_t1.append(t1)

    total_t0 = sum(bytes_t0)
    if total_t0 <= avail:
        return (TIER_0,) * n_layers, total_t0

    if cal.laminar_dp and set(layer_types) == _HYBRID_BLOCK_TYPES:
        plan, used = _solve_heterogeneous_tiers(tuple(zip(bytes_t0, bytes_t1, us_t0, us_t1, strict=True)), avail)
        tiers = list(plan)
    else:
        tiers = [TIER_F] * n_layers
        used = 0

        # Stage 1: Promote Tier-F -> Tier-1 in descending compute-saved-per-byte order (deterministic tie-break on index).
        order_t1 = sorted(
            range(n_layers),
            key=lambda i: (us_t1[i] / max(bytes_t1[i], 1), -i),
            reverse=True,
        )
        for i in order_t1:
            if used + bytes_t1[i] <= avail:
                tiers[i] = TIER_1
                used += bytes_t1[i]

        # Stage 2: With remaining headroom, promote Tier-1 -> Tier-0 to drop replay overhead.
        order_t0 = sorted(
            (i for i in range(n_layers) if tiers[i] == TIER_1),
            key=lambda i: ((us_t0[i] - us_t1[i]) / max(bytes_t0[i] - bytes_t1[i], 1), -i),
            reverse=True,
        )
        for i in order_t0:
            extra = bytes_t0[i] - bytes_t1[i]
            if used + extra <= avail:
                tiers[i] = TIER_0
                used += extra

    # Stage 3: Promote remaining Tier-F layers to slack-bounded PCIe Gen5 TIER_OFFLOAD when DMA fits strictly
    # inside 85% of layer compute time and both HBM (residual + 2-slot ring) and host pinned RAM stay in budget.
    # When Tier-1 already consumed the HBM budget, also consider converting eligible Tier-1 layers to Tier-Offload
    # (freeing bytes_t1 - residual_hbm per layer, amortizing the 2-slot ring across all offloaded layers) and commit
    # ONLY when doing so strictly reduces the count of recomputed Tier-F layers within both HBM and host budgets.
    if (
        tape_sac_offload_enabled()
        and cal.pcie_bw_bytes_per_ms > 0
        and cal.host_pinned_budget_bytes > 0
        and any(t == TIER_F for t in tiers)
    ):

        def _offload_spec(idx: int) -> tuple[int, int] | None:
            bt = layer_types[idx]
            offload_b = int(bytes_t0[idx] * _OFFLOAD_BYTES_RATIO.get(bt, 0.45))
            if offload_b < _OFFLOAD_MIN_BYTES:
                return None
            fwd_ms = us_t0[idx] / 1000.0
            dma_ms = offload_b / cal.pcie_bw_bytes_per_ms
            if dma_ms > _OFFLOAD_SLACK_FRACTION * fwd_ms:
                return None
            return offload_b, bytes_t0[idx] - offload_b

        cand_tiers = list(tiers)
        cand_used = used
        used_host = 0
        ring_reserved = 0
        max_offload_seen = 0

        # Pass 3a: Directly promote any Tier-F layers that already fit in leftover HBM.
        for i in sorted(
            (idx for idx in range(n_layers) if cand_tiers[idx] == TIER_F),
            key=lambda idx: (us_t0[idx] / max(bytes_t0[idx], 1), -idx),
            reverse=True,
        ):
            spec = _offload_spec(i)
            if spec is None:
                continue
            offload_b, residual_hbm = spec
            new_max = max(max_offload_seen, offload_b)
            ring_growth = 2 * new_max - ring_reserved
            if (
                cand_used + residual_hbm + ring_growth <= avail
                and used_host + offload_b <= cal.host_pinned_budget_bytes
            ):
                cand_tiers[i] = TIER_OFFLOAD
                cand_used += residual_hbm + ring_growth
                used_host += offload_b
                max_offload_seen = new_max
                ring_reserved = 2 * new_max

        # Pass 3b: If Tier-F layers still remain, offload largest eligible Tier-1/Tier-0 layers whose offload frees
        # net HBM (cur_hbm > residual_hbm) and spend the freed HBM promoting additional Tier-F layers.
        if any(t == TIER_F for t in cand_tiers):
            donors = sorted(
                (idx for idx in range(n_layers) if cand_tiers[idx] in (TIER_1, TIER_0)),
                key=lambda idx: (
                    (bytes_t0[idx] if cand_tiers[idx] == TIER_0 else bytes_t1[idx])
                    - (_offload_spec(idx)[1] if _offload_spec(idx) is not None else bytes_t0[idx]),
                    -idx,
                ),
                reverse=True,
            )
            tf_targets = sorted(
                (idx for idx in range(n_layers) if cand_tiers[idx] == TIER_F),
                key=lambda idx: (us_t0[idx] / max(bytes_t0[idx], 1), -idx),
                reverse=True,
            )
            # Trial plan: convert eligible donors to free HBM, then greedily promote Tier-F targets.
            trial_tiers = list(cand_tiers)
            trial_used = cand_used
            trial_host = used_host
            trial_max = max_offload_seen
            trial_ring = ring_reserved
            for d in donors:
                spec = _offload_spec(d)
                if spec is None:
                    continue
                offload_b, residual_hbm = spec
                cur_b = bytes_t0[d] if trial_tiers[d] == TIER_0 else bytes_t1[d]
                if residual_hbm >= cur_b:
                    continue
                if trial_host + offload_b > cal.host_pinned_budget_bytes:
                    continue
                new_max = max(trial_max, offload_b)
                ring_growth = 2 * new_max - trial_ring
                trial_tiers[d] = TIER_OFFLOAD
                trial_used = trial_used - cur_b + residual_hbm + ring_growth
                trial_host += offload_b
                trial_max = new_max
                trial_ring = 2 * new_max

                # Immediately attempt promoting waiting Tier-F targets whenever HBM headroom is available.
                for t_idx in tf_targets:
                    if trial_tiers[t_idx] != TIER_F:
                        continue
                    t_spec = _offload_spec(t_idx)
                    if t_spec is None:
                        continue
                    t_off, t_res = t_spec
                    t_new_max = max(trial_max, t_off)
                    t_ring_growth = 2 * t_new_max - trial_ring
                    if (
                        trial_used + t_res + t_ring_growth <= avail
                        and trial_host + t_off <= cal.host_pinned_budget_bytes
                    ):
                        trial_tiers[t_idx] = TIER_OFFLOAD
                        trial_used += t_res + t_ring_growth
                        trial_host += t_off
                        trial_max = t_new_max
                        trial_ring = 2 * t_new_max
                        # Snapshot immediately if this strictly improves Tier-F count within budget.
                        if trial_used <= avail and trial_tiers.count(TIER_F) < cand_tiers.count(TIER_F):
                            cand_tiers = list(trial_tiers)
                            cand_used = trial_used

        if cand_tiers.count(TIER_F) < tiers.count(TIER_F) and cand_used <= avail:
            tiers = cand_tiers
            used = cand_used

    return tuple(tiers), used


def reduce_calibration_across_ranks(
    local: TapeSACCalibration,
    device: torch.device,
) -> TapeSACCalibration:
    """COLLECTIVE (one int64 ``all_reduce(MAX)``); agree prices and reject mismatched solver modes."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return local

    ratio_fp = -(-local.reserved_peak * _RATIO_SCALE // max(local.peak_alloc, 1))
    vec = torch.tensor(
        [
            local.peak_alloc,
            local.head_phase_peak,
            ratio_fp,
            local.non_torch_bytes,
            -local.total_device_bytes,
            -local.layer_input_bytes,
            local.cal_tokens,
            *(local.recompute_bytes_by_type.get(bt, 0) for bt in _BLOCK_TYPES),
            *(local.fwd_us_by_type.get(bt, _DEFAULT_BLOCK_US[bt]) for bt in _BLOCK_TYPES),
            -local.pcie_bw_bytes_per_ms,
            -local.host_pinned_budget_bytes,
            int(local.laminar_dp),
            -int(local.laminar_dp),
        ],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    vals = vec.tolist()
    peak_alloc = int(vals[0])
    head_phase_peak = int(vals[1])
    world_ratio = int(vals[2])
    non_torch = int(vals[3])
    total_device = -int(vals[4])
    layer_input = -int(vals[5])
    cal_tokens = int(vals[6])
    recompute_map = {bt: int(vals[7 + idx]) for idx, bt in enumerate(_BLOCK_TYPES)}
    us_map = {bt: int(vals[11 + idx]) for idx, bt in enumerate(_BLOCK_TYPES)}
    pcie_bw = max(0, -int(vals[15]))
    host_budget = max(0, -int(vals[16]))
    if vals[17] != -vals[18]:
        raise ValueError("HALO_TAPE_SAC_LAMINAR_DP must be set uniformly across ranks")
    reserved_peak = -(-peak_alloc * world_ratio // _RATIO_SCALE)
    return TapeSACCalibration(
        peak_alloc=peak_alloc,
        head_phase_peak=head_phase_peak,
        reserved_peak=reserved_peak,
        non_torch_bytes=non_torch,
        total_device_bytes=total_device,
        layer_input_bytes=layer_input,
        cal_tokens=cal_tokens,
        is_ep=local.is_ep,
        recompute_bytes_by_type=recompute_map,
        fwd_us_by_type=us_map,
        pcie_bw_bytes_per_ms=pcie_bw,
        host_pinned_budget_bytes=host_budget,
        laminar_dp=bool(vals[17]),
    )


def world_step_guard(
    current_tokens: int,
    allocated_bytes: int,
    total_device_bytes: int,
    device: torch.device,
    *,
    local_force_fallback: bool = False,
) -> tuple[int, bool]:
    """COLLECTIVE (16-byte ``all_reduce(MAX)`` when ``world_size > 1``) returning ``(world_max_tokens, emergency)``
    so variable-length micro-batches, concurrent in-flight forwards, and live allocator emergency brakes never diverge
    across ranks."""
    emergency = (
        1 if (local_force_fallback or allocated_bytes > int(total_device_bytes * EMERGENCY_ALLOC_FRACTION)) else 0
    )
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return current_tokens, bool(emergency)
    vec = torch.tensor([current_tokens, emergency], dtype=torch.int64, device=device)
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    world_tokens, world_emergency = vec.tolist()
    return int(world_tokens), bool(world_emergency)


# ---------------------------------------------------------------------------
# Live TapeSAC controller bound to a backbone module
# ---------------------------------------------------------------------------


class _Step2Probe:
    """Temporary Step-2 probe wrapping each layer's ``_gradient_checkpointing_func`` to record exact per-block-type
    recompute activation bytes and forward duration, leaving ``_ep_scoped`` and ``__wrapped__`` intact."""

    def __init__(self, layers: Sequence[nn.Module], device: torch.device):
        self.device = device
        self.head_phase_peak = 0
        self.layer_input_bytes: int | None = None
        self.recompute_by_type: dict[str, int] = dict.fromkeys(_BLOCK_TYPES, 0)
        self._in_bwd = False
        self._orig_funcs: dict[nn.Module, Callable] = {}
        self._events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self._timed_types: set[str] = set()

        for layer in layers:
            fn = getattr(layer, "_gradient_checkpointing_func", None)
            if fn is None:
                continue
            self._orig_funcs[layer] = fn
            bt = _block_type_of(layer)
            layer._gradient_checkpointing_func = self._wrap(fn, bt)

        self._early_stop = (
            torch.utils.checkpoint.set_checkpoint_early_stop(False)
            if hasattr(torch.utils.checkpoint, "set_checkpoint_early_stop")
            else None
        )
        if self._early_stop is not None:
            self._early_stop.__enter__()
        torch.cuda.reset_peak_memory_stats(device)

    def _wrap(self, checkpoint_fn: Callable, block_type: str) -> Callable:
        @functools.wraps(checkpoint_fn)
        def wrapped(function: Callable, *args, **kwargs):
            return checkpoint_fn(functools.partial(self._run, function, block_type), *args, **kwargs)

        return wrapped

    def _run(self, function: Callable, block_type: str, *args, **kwargs):
        if not in_backward_pass():
            self._in_bwd = False
            if args and isinstance(args[0], torch.Tensor):
                nbytes = int(args[0].untyped_storage().nbytes())
                if self.layer_input_bytes is None or nbytes < self.layer_input_bytes:
                    self.layer_input_bytes = nbytes
            if block_type not in self._timed_types:
                self._timed_types.add(block_type)
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                out = function(*args, **kwargs)
                ev_end.record()
                self._events[block_type] = (ev_start, ev_end)
                return out
            return function(*args, **kwargs)

        if not self._in_bwd:
            self.head_phase_peak = max(self.head_phase_peak, int(torch.cuda.max_memory_allocated(self.device)))
            self._in_bwd = True
        start_alloc = int(torch.cuda.memory_allocated(self.device))
        out = function(*args, **kwargs)
        delta = max(0, int(torch.cuda.memory_allocated(self.device)) - start_alloc)
        if delta > self.recompute_by_type.get(block_type, 0):
            self.recompute_by_type[block_type] = delta
        return out

    def finalize(self, cal_tokens: int, is_ep: bool) -> TapeSACCalibration | None:
        for layer, orig_fn in self._orig_funcs.items():
            layer._gradient_checkpointing_func = orig_fn
        self._orig_funcs.clear()
        if self._early_stop is not None:
            self._early_stop.__exit__(None, None, None)
            self._early_stop = None

        if not any(self.recompute_by_type.values()):
            return None

        peak_alloc = int(torch.cuda.max_memory_allocated(self.device))
        reserved_peak = int(torch.cuda.max_memory_reserved(self.device))
        free_cuda, total_cuda = torch.cuda.mem_get_info(self.device)
        non_torch = max(0, (int(total_cuda) - int(free_cuda)) - int(torch.cuda.memory_reserved(self.device)))

        fwd_us: dict[str, int] = dict(_DEFAULT_BLOCK_US)
        for bt, (ev_s, ev_e) in self._events.items():
            try:
                if ev_e.query():
                    fwd_us[bt] = max(1, int(ev_s.elapsed_time(ev_e) * 1000.0))
            except Exception:
                pass
        self._events.clear()

        pcie_bw = _measure_pcie_bw_bytes_per_ms(self.device)
        host_budget = _read_host_pinned_budget_bytes() if pcie_bw > 0 else 0

        return TapeSACCalibration(
            peak_alloc=peak_alloc,
            head_phase_peak=self.head_phase_peak or peak_alloc,
            reserved_peak=reserved_peak,
            non_torch_bytes=non_torch,
            total_device_bytes=int(total_cuda),
            layer_input_bytes=self.layer_input_bytes or 0,
            cal_tokens=cal_tokens,
            is_ep=is_ep,
            recompute_bytes_by_type=dict(self.recompute_by_type),
            fwd_us_by_type=fwd_us,
            pcie_bw_bytes_per_ms=pcie_bw,
            host_pinned_budget_bytes=host_budget,
            laminar_dp=env_flag("HALO_TAPE_SAC_LAMINAR_DP"),
        )


class TapeSACController:
    """Per-backbone TapeSAC state machine:
    - Optimizer step 1: warmup at Tier-F (optimizer moments & JIT kernels allocate).
    - Optimizer step 2: steady-state calibration at Tier-F via ``_Step2Probe``.
    - Optimizer step >= 3: world-agreed Pareto tier policy with per-step dynamic ``N_tok`` + OOM brake.
    """

    def __init__(self, layers: Sequence[nn.Module], config: Any):
        self.layers = list(layers)
        self.config = config
        self.layer_types = tuple(_block_type_of(layer) for layer in self.layers)
        self.is_ep = _is_ep_model(self.layers)
        self._disabled = False
        self._opt_step = 0
        self._prev_synced = True
        self._in_flight = 0
        self._probe: _Step2Probe | None = None
        self._probe_tokens = 0
        self._calibration: TapeSACCalibration | None = None
        self._base_policy: tuple[int, ...] | None = None
        self._offload_engine: TapeSACOffloadEngine | None = None
        self._logged_policy = False

    def _check_eligible(
        self, hidden_states: torch.Tensor, *, training: bool, use_cache: bool | None, cache: Any
    ) -> bool:
        if self._disabled or not tape_sac_enabled():
            return False
        if not training or not torch.is_grad_enabled() or use_cache or cache is not None:
            return False
        if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_cuda:
            return False
        if torch.compiler.is_compiling():
            return False
        if len(self.layers) < 2:
            self._disabled = True
            return False
        if not all(isinstance(layer, GradientCheckpointingLayer) for layer in self.layers):
            self._disabled = True
            return False
        if not all(bool(getattr(layer, "gradient_checkpointing", False)) for layer in self.layers):
            # Respect explicit gradient_checkpointing=False or every_n_layers > 1 policies without latching permanently.
            return False
        if _is_pp_enabled(self.layers, self.config) or _has_external_checkpoint_wrapper(self.layers):
            self._disabled = True
            return False
        return True

    def _advance_opt_step(self) -> int:
        """Increment optimizer-step counter on each new step (handles ``gradient_accumulation_steps > 1`` cleanly)."""
        synced = _should_sync_gradients()
        if self._opt_step == 0 or self._prev_synced:
            self._opt_step += 1
        self._prev_synced = synced
        return self._opt_step

    def _finish_probe(self, device: torch.device) -> None:
        probe = self._probe
        self._probe = None
        if probe is None:
            return
        local_cal = probe.finalize(self._probe_tokens, self.is_ep)
        if local_cal is None:
            self._disabled = True
            return
        world_cal = reduce_calibration_across_ranks(local_cal, device)
        self._calibration = world_cal
        policy, extra = solve_tape_sac_policy(world_cal, self.layer_types)
        self._base_policy = policy
        if not self._logged_policy and is_global_main_process():
            self._logged_policy = True
            t0 = sum(1 for t in policy if t == TIER_0)
            t1 = sum(1 for t in policy if t == TIER_1)
            toff = sum(1 for t in policy if t == TIER_OFFLOAD)
            tf = sum(1 for t in policy if t == TIER_F)
            gib = 1024**3
            logger.info(
                "TapeSAC calibrated on step 2 (ep=%s, N_tok=%d): peak=%.2f GiB, res=%.2f GiB, avail=+%.2f GiB, "
                "pcie=%.1f GB/s -> policy: %d Tier-0, %d Tier-1, %d Tier-Offload, %d Tier-F (+%.2f GiB predicted)",
                world_cal.is_ep,
                world_cal.cal_tokens,
                world_cal.peak_alloc / gib,
                world_cal.reserved_peak / gib,
                available_activation_budget(world_cal) / gib,
                world_cal.pcie_bw_bytes_per_ms / 1e6,
                t0,
                t1,
                toff,
                tf,
                extra / gib,
            )

    def track_in_flight(self, output_tensor: torch.Tensor | None) -> None:
        """Mark an active forward graph until its backward runs or Python frees ``output_tensor``."""
        if not isinstance(output_tensor, torch.Tensor) or not output_tensor.requires_grad:
            return
        self._in_flight += 1
        released = [False]

        def _release_once(*_args):
            if not released[0]:
                released[0] = True
                self._in_flight = max(0, self._in_flight - 1)

        output_tensor.register_hook(_release_once)
        weakref.finalize(output_tensor, _release_once)

    @contextlib.contextmanager
    def step_context(
        self,
        token_tensor: torch.Tensor | None,
        *,
        training: bool,
        use_cache: bool | None,
        cache: Any,
    ):
        """Yields ``per_layer_tiers`` (tuple of ``TIER_0``/``TIER_1``/``TIER_F`` or ``None`` when dormant).
        Mutates ``layer.gradient_checkpointing`` ONLY inside the context and restores every flag in ``finally``."""
        if token_tensor is None or not self._check_eligible(
            token_tensor, training=training, use_cache=use_cache, cache=cache
        ):
            yield None
            return

        device = token_tensor.device
        current_tokens = int(token_tensor.shape[0] * token_tensor.shape[1]) if token_tensor.ndim >= 2 else 1
        step = self._advance_opt_step()

        # Finalize Step 2 probe at the start of Step 3 (after Step 2 backward + optimizer.step() completed).
        if step >= 3 and self._probe is not None:
            self._finish_probe(device)

        if step == 1:
            yield None
            return

        if step == 2:
            if self._probe is None:
                self._probe = _Step2Probe(self.layers, device)
                self._probe_tokens = current_tokens
            else:
                self._probe_tokens = max(self._probe_tokens, current_tokens)
            yield None
            return

        cal = self._calibration
        if cal is None:
            yield None
            return

        # Fold concurrent in-flight forwards (e.g. paired DPO) into the world-agreed emergency flag so ranks never diverge.
        world_tokens, emergency = world_step_guard(
            current_tokens,
            int(torch.cuda.memory_allocated(device)),
            cal.total_device_bytes,
            device,
            local_force_fallback=self._in_flight > 0,
        )
        if not emergency and world_tokens <= cal.cal_tokens and self._base_policy is not None:
            tiers = self._base_policy
        else:
            tiers, _ = solve_tape_sac_policy(
                cal,
                self.layer_types,
                current_tokens=world_tokens,
                emergency_fallback=emergency,
            )

        if all(t == TIER_F for t in tiers):
            yield None
            return

        has_offload = any(t == TIER_OFFLOAD for t in tiers)
        offload_engine: TapeSACOffloadEngine | None = None
        if has_offload and cal.host_pinned_budget_bytes > 0 and cal.pcie_bw_bytes_per_ms > 0:
            if self._offload_engine is None:
                self._offload_engine = TapeSACOffloadEngine(device, cal.host_pinned_budget_bytes)
            offload_engine = self._offload_engine
            offload_engine.reset_step()

        orig_flags = [bool(layer.gradient_checkpointing) for layer in self.layers]
        try:
            for idx, (layer, tier) in enumerate(zip(self.layers, tiers, strict=True)):
                layer.gradient_checkpointing = tier == TIER_F
                layer._halo_tape_sac_tier = tier
                if tier == TIER_OFFLOAD and offload_engine is not None:
                    bt = self.layer_types[idx]
                    fwd_ms = max(1, cal.fwd_us_by_type.get(bt, _DEFAULT_BLOCK_US.get(bt, 300))) / 1000.0
                    slack_cap = int(_OFFLOAD_SLACK_FRACTION * fwd_ms * cal.pcie_bw_bytes_per_ms)
                    layer._halo_tape_sac_offload = (offload_engine, idx, slack_cap)
                else:
                    layer._halo_tape_sac_offload = None
            yield tiers
        finally:
            for layer, orig in zip(self.layers, orig_flags, strict=True):
                layer.gradient_checkpointing = orig
                layer._halo_tape_sac_tier = TIER_F
                layer._halo_tape_sac_offload = None
