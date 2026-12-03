"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
# Additive-fragmentation ceiling for automatic continuous TapeSAC relaxation on EP/CP runs: leaves
# >= max(10 GiB, 9%) headroom and subtracts observed allocator fragmentation (capped at 18% of total VRAM)
# rather than scaling total device memory multiplicatively by peak/reserved_peak.
AUTO_TAPESAC_EP_BUDGET_FRACTION = 0.84
AUTO_TAPESAC_DENSE_BUDGET_FRACTION = 0.86
AUTO_TAPESAC_MIN_HEADROOM_BYTES = 10 * 2**30
AUTO_TAPESAC_MIN_HEADROOM_FRACTION = 0.09
AUTO_TAPESAC_MAX_FRAG_OVERHEAD_FRACTION = 0.18
# PCIe Gen5 Tier-0.5 activation offload bounds: cap pinned host RAM at 25% of per-rank MemAvailable (<= 32 GiB),
# only offload tensors >= 1 MiB, keep at most 2 layers prefetched in GPU VRAM, and require DMA <= 85% of layer time.
OFFLOAD_HOST_RAM_FRACTION = 0.25
OFFLOAD_MAX_HOST_BYTES_PER_RANK = 32 * 2**30
OFFLOAD_MIN_TENSOR_BYTES = 1 * 2**20
OFFLOAD_PREFETCH_RING_LAYERS = 2
OFFLOAD_PARETO_COMPUTE_FRACTION = 0.85
OFFLOAD_PROBE_BYTES = 32 * 2**20
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


def plan_budget_bytes_for_fraction(step: StepMemory, total_device_bytes: int, fraction: float) -> int:
    """Device budget for an explicit ``fraction`` subject to a ``>= max(10 GiB, 9%)`` headroom floor (when
    ``total_device_bytes`` is a real GPU size > 10 GiB), net of non-torch memory and additive allocator fragmentation
    overhead (``min(reserved_peak - base_peak, 0.18 * total_device_bytes)``)."""
    if total_device_bytes <= 0:
        return 0
    headroom = int(total_device_bytes * AUTO_TAPESAC_MIN_HEADROOM_FRACTION)
    if total_device_bytes > AUTO_TAPESAC_MIN_HEADROOM_BYTES:
        headroom = max(headroom, AUTO_TAPESAC_MIN_HEADROOM_BYTES)
    capped_total = min(int(total_device_bytes * fraction), max(0, total_device_bytes - headroom))
    usable_reserved = max(0, capped_total - max(0, step.non_torch_bytes))
    base_peak = max(step.peak, step.head_phase_peak, step.backward_peak, 1)
    reserved_peak = max(step.reserved_peak, base_peak)
    frag_overhead = min(
        max(0, reserved_peak - base_peak),
        int(total_device_bytes * AUTO_TAPESAC_MAX_FRAG_OVERHEAD_FRACTION),
    )
    return max(0, usable_reserved - frag_overhead)


def continuous_checkpoint_indices(num_layers: int, checkpointed_count: int) -> set[int]:
    """Return ``checkpointed_count`` evenly spaced layer indices in ``0 .. num_layers - 1``."""
    if checkpointed_count <= 0 or num_layers <= 0:
        return set()
    if checkpointed_count >= num_layers:
        return set(range(num_layers))
    return {(i * num_layers) // checkpointed_count for i in range(checkpointed_count)}


def predict_continuous_peak(
    step: StepMemory,
    num_layers: int,
    checkpointed_count: int,
    *,
    seq_scale: float = 1.0,
    moe_only: bool = False,
    mlp_recompute_bytes: int = 0,
) -> int:
    """Predict peak allocated bytes for checkpointing ``checkpointed_count`` out of ``num_layers`` layers,
    optionally scaling activations by ``seq_scale = max(1, max_tokens / measured_tokens)`` and supporting
    selective MoE-only checkpointing (keeping attention uncheckpointed under Ulysses CP)."""
    scale = max(1.0, float(seq_scale))
    scaled_recompute = int(math.ceil(step.layer_recompute_bytes * scale))
    worst_step_growth = max(0, scaled_recompute - step.layer_recompute_bytes)
    uncheckpointed = max(0, num_layers - checkpointed_count)
    if moe_only and mlp_recompute_bytes > step.layer_input_bytes:
        scaled_mlp = int(math.ceil(mlp_recompute_bytes * scale))
        scaled_attn = max(0, scaled_recompute - scaled_mlp)
        extra = uncheckpointed * max(0, scaled_recompute - step.layer_input_bytes) + checkpointed_count * scaled_attn
        head_phase = step.head_phase_peak + worst_step_growth + extra
        backward = step.backward_peak + worst_step_growth + extra
        return max(head_phase, backward, step.peak)
    extra = uncheckpointed * max(0, scaled_recompute - step.layer_input_bytes)
    head_phase = step.head_phase_peak + worst_step_growth + extra
    backward = step.backward_peak + worst_step_growth + extra - (scaled_recompute if checkpointed_count == 0 else 0)
    return max(head_phase, backward, step.peak)


def resolve_continuous_policy(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    *,
    seq_scale: float = 1.0,
    allow_moe_only: bool = False,
    mlp_recompute_bytes: int = 0,
) -> tuple[int, bool, int]:
    """Pick the minimum-recompute continuous policy ``(checkpointed_count, moe_only, predicted_peak)`` fitting
    ``budget_bytes``. Tries zero checkpointing first, then selective MoE-only checkpointing (preserving Ulysses
    attention without redundant all-to-all recomputes) when ``allow_moe_only`` has a valid MLP reading, and finally
    continuous full-layer checkpointing ``1 .. num_layers``."""
    zero_peak = predict_continuous_peak(step, num_layers, 0, seq_scale=seq_scale)
    if zero_peak <= budget_bytes:
        return 0, False, zero_peak
    if allow_moe_only and mlp_recompute_bytes > step.layer_input_bytes:
        for count in range(1, num_layers + 1):
            pred = predict_continuous_peak(
                step,
                num_layers,
                count,
                seq_scale=seq_scale,
                moe_only=True,
                mlp_recompute_bytes=mlp_recompute_bytes,
            )
            if pred <= budget_bytes:
                return count, True, pred
    for count in range(1, num_layers + 1):
        pred = predict_continuous_peak(step, num_layers, count, seq_scale=seq_scale)
        if pred <= budget_bytes or count == num_layers:
            return count, False, pred
    return num_layers, False, predict_continuous_peak(step, num_layers, num_layers, seq_scale=seq_scale)


def _restore_selective_mlp_checkpoint(layer: GradientCheckpointingLayer) -> None:
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "_auto_tapesac_orig_forward"):
        mlp.forward = mlp._auto_tapesac_orig_forward
        delattr(mlp, "_auto_tapesac_orig_forward")


def _install_selective_mlp_checkpoint(layer: GradientCheckpointingLayer) -> bool:
    mlp = getattr(layer, "mlp", None)
    ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
    if mlp is None or ckpt_fn is None:
        return False
    orig_forward = mlp.forward

    @functools.wraps(orig_forward)
    def _checkpointed_mlp_forward(*args, **kwargs):
        if mlp.training and torch.is_grad_enabled():
            fn = layer._gradient_checkpointing_func
            if (
                args
                and isinstance(args[0], torch.Tensor)
                and not args[0].requires_grad
                and any(p.requires_grad for p in mlp.parameters())
            ):
                args = (args[0].detach().requires_grad_(), *args[1:])
            return fn(orig_forward, *args, **kwargs)
        return orig_forward(*args, **kwargs)

    mlp._auto_tapesac_orig_forward = orig_forward
    mlp.forward = _checkpointed_mlp_forward
    return True


def apply_continuous_checkpointing_policy(
    model: torch.nn.Module, checkpointed_count: int, *, moe_only: bool = False
) -> int:
    """Apply a continuous ``0 .. L`` checkpointing policy (full-layer or MoE-only) while keeping each layer's
    installed scoped checkpoint function intact. Returns the count of checkpointed layers/MLPs."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    indices = continuous_checkpoint_indices(len(layers), checkpointed_count)
    for layer in layers:
        _restore_selective_mlp_checkpoint(layer)
    if not moe_only:
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index in indices
        return sum(layer.gradient_checkpointing for layer in layers)
    applied = 0
    for index, layer in enumerate(layers):
        if index in indices and _install_selective_mlp_checkpoint(layer):
            layer.gradient_checkpointing = False
            applied += 1
        else:
            layer.gradient_checkpointing = index in indices
            if layer.gradient_checkpointing:
                applied += 1
    return applied


def tapesac_offload_enabled() -> bool:
    """Opt-out switch for PCIe async double-buffered ``TIER_OFFLOAD`` inside Auto-TapeSAC."""
    return os.environ.get("HALO_TAPESAC_OFFLOAD", "1").strip().lower() not in ("0", "false", "no", "off")


def available_host_offload_bytes(local_world_size: int = 1, *, meminfo_path: str = "/proc/meminfo") -> int:
    """Per-rank pinned host RAM ceiling: ``min(0.25 * MemAvailable / local_world_size, 32 GiB)``."""
    avail_bytes = 0
    try:
        with open(meminfo_path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_bytes = int(parts[1]) * 1024
                    break
    except OSError:
        return 0
    if avail_bytes <= 0:
        return 0
    per_rank = int(avail_bytes * OFFLOAD_HOST_RAM_FRACTION) // max(int(local_world_size), 1)
    return min(per_rank, OFFLOAD_MAX_HOST_BYTES_PER_RANK)


def measure_pcie_dma_bytes_per_ms(
    device: torch.device | None = None, *, probe_bytes: int = OFFLOAD_PROBE_BYTES
) -> float:
    """Measure bidirectional pinned D2H/H2D PCIe DMA throughput (bytes/ms) once via a 32 MiB probe."""
    if not torch.cuda.is_available():
        return 0.0
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return 0.0
    try:
        n_elems = max(1, probe_bytes // 4)
        gpu_buf = torch.empty(n_elems, dtype=torch.float32, device=dev)
        host_buf = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
        # Warmup once.
        host_buf.copy_(gpu_buf, non_blocking=True)
        gpu_buf.copy_(host_buf, non_blocking=True)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        host_buf.copy_(gpu_buf, non_blocking=True)
        gpu_buf.copy_(host_buf, non_blocking=True)
        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms <= 0.0:
            return 0.0
        # Return one-way effective bytes/ms (2 * probe_bytes moved in elapsed_ms -> probe_bytes / (elapsed_ms / 2)).
        return (2.0 * n_elems * 4) / elapsed_ms
    except Exception:
        return 0.0


def predict_offload_gpu_peak(
    step: StepMemory,
    num_layers: int,
    checkpointed_count: int,
    offload_count: int,
    *,
    seq_scale: float = 1.0,
) -> int:
    """Predicted GPU peak when ``offload_count`` layers move their saved activations to pinned host RAM via a
    2-slot GPU prefetch ring while ``checkpointed_count`` remain recomputed and the rest stay resident (Tier-0)."""
    scale = max(1.0, float(seq_scale))
    scaled_layer = int(math.ceil(step.layer_recompute_bytes * scale))
    worst_step_growth = max(0, scaled_layer - step.layer_recompute_bytes)
    resident = max(0, num_layers - checkpointed_count - offload_count)
    # Offloaded layers keep at most OFFLOAD_PREFETCH_RING_LAYERS (2) active staging slots in GPU VRAM.
    gpu_staging = min(offload_count, OFFLOAD_PREFETCH_RING_LAYERS) * scaled_layer
    extra = resident * max(0, scaled_layer - step.layer_input_bytes) + gpu_staging
    head_phase = step.head_phase_peak + worst_step_growth + extra
    backward = step.backward_peak + worst_step_growth + extra - (scaled_layer if checkpointed_count == 0 else 0)
    return max(head_phase, backward, step.peak)


def resolve_offload_count(
    step: StepMemory,
    num_layers: int,
    checkpointed_count: int,
    gpu_budget_bytes: int,
    *,
    host_budget_bytes: int,
    pcie_bw_bytes_per_ms: float,
    layer_fwd_ms: float,
    seq_scale: float = 1.0,
) -> tuple[int, int, int]:
    """Upgrade up to ``checkpointed_count`` recomputed layers to PCIe async ``TIER_OFFLOAD`` when:
    1. Measured PCIe DMA time for one layer fits under ``85%`` of measured layer compute time (Pareto gate).
    2. Pinned host RAM budget fits the offloaded layers' saved activations.
    3. GPU VRAM budget fits the 2-slot double-buffered GPU prefetch ring.

    Returns ``(remaining_checkpointed, offload_count, predicted_gpu_peak)``."""
    if checkpointed_count <= 0 or host_budget_bytes <= 0 or pcie_bw_bytes_per_ms <= 0.0 or layer_fwd_ms <= 0.0:
        return (
            checkpointed_count,
            0,
            predict_continuous_peak(step, num_layers, checkpointed_count, seq_scale=seq_scale),
        )
    scale = max(1.0, float(seq_scale))
    scaled_layer = max(1, int(math.ceil(step.layer_recompute_bytes * scale)))
    dma_ms = scaled_layer / pcie_bw_bytes_per_ms
    if dma_ms > OFFLOAD_PARETO_COMPUTE_FRACTION * layer_fwd_ms:
        return (
            checkpointed_count,
            0,
            predict_continuous_peak(step, num_layers, checkpointed_count, seq_scale=seq_scale),
        )
    max_by_host = min(checkpointed_count, host_budget_bytes // scaled_layer)
    if max_by_host <= 0:
        return (
            checkpointed_count,
            0,
            predict_continuous_peak(step, num_layers, checkpointed_count, seq_scale=seq_scale),
        )
    # Try offloading as many checkpointed layers as fit inside the GPU budget with the 2-slot prefetch ring.
    for offload_count in range(max_by_host, 0, -1):
        remaining = checkpointed_count - offload_count
        pred = predict_offload_gpu_peak(step, num_layers, remaining, offload_count, seq_scale=seq_scale)
        if pred <= gpu_budget_bytes:
            return remaining, offload_count, pred
    return checkpointed_count, 0, predict_continuous_peak(step, num_layers, checkpointed_count, seq_scale=seq_scale)


class _OffloadHandle:
    """Pinned host copy + completion events for one offloaded saved activation tensor."""

    __slots__ = (
        "d2h_event",
        "device",
        "dtype",
        "h2d_event",
        "host_buf",
        "layer_idx",
        "prefetched_gpu",
        "shape",
    )

    def __init__(
        self,
        host_buf: torch.Tensor,
        d2h_event,
        device: torch.device,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        layer_idx: int,
    ) -> None:
        self.host_buf = host_buf
        self.d2h_event = d2h_event
        self.h2d_event = None
        self.prefetched_gpu: torch.Tensor | None = None
        self.device = device
        self.shape = shape
        self.dtype = dtype
        self.layer_idx = layer_idx


class LayerActivationOffloadManager:
    """Async double-buffered PCIe ``TIER_OFFLOAD`` engine backed by dedicated D2H/H2D streams, reusable pinned host
    buffers (capped by ``host_budget_bytes``), and a 2-layer GPU prefetch ring."""

    def __init__(
        self,
        offload_layer_indices: Sequence[int],
        *,
        host_budget_bytes: int,
        min_tensor_bytes: int = OFFLOAD_MIN_TENSOR_BYTES,
        allow_cpu_for_test: bool = False,
    ) -> None:
        self.offload_layers: tuple[int, ...] = tuple(sorted(set(offload_layer_indices)))
        self._prev_offload_layer: dict[int, int] = {
            self.offload_layers[i]: self.offload_layers[i - 1] for i in range(1, len(self.offload_layers))
        }
        self.host_budget_bytes = max(0, int(host_budget_bytes))
        self.min_tensor_bytes = max(0, int(min_tensor_bytes))
        self._allow_cpu_for_test = allow_cpu_for_test
        self._host_pools: dict[tuple[int, int], torch.Tensor] = {}
        self._host_bytes_allocated = 0
        self._layer_handles: dict[int, list[_OffloadHandle]] = {}
        self._prefetched_layers: list[int] = []
        self._d2h_stream = None
        self._h2d_stream = None
        self._layer_slot_cursor: dict[int, int] = {}

    def _ensure_streams(self, device: torch.device) -> None:
        if device.type != "cuda" or self._d2h_stream is not None:
            return
        with torch.cuda.device(device):
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._h2d_stream = torch.cuda.Stream(device=device)

    def _acquire_host_buffer(self, layer_idx: int, slot_idx: int, tensor: torch.Tensor) -> torch.Tensor | None:
        key = (layer_idx, slot_idx)
        nbytes = tensor.numel() * tensor.element_size()
        existing = self._host_pools.get(key)
        if existing is not None and existing.dtype == tensor.dtype and existing.numel() >= tensor.numel():
            return existing[: tensor.numel()].view(tensor.shape)
        old_bytes = (existing.numel() * existing.element_size()) if existing is not None else 0
        if self._host_bytes_allocated - old_bytes + nbytes > self.host_budget_bytes:
            return None
        pin = tensor.is_cuda and torch.cuda.is_available()
        buf = torch.empty(tensor.numel(), dtype=tensor.dtype, pin_memory=pin)
        self._host_pools[key] = buf
        self._host_bytes_allocated = self._host_bytes_allocated - old_bytes + nbytes
        return buf.view(tensor.shape)

    def begin_layer_forward(self, layer_idx: int) -> None:
        self._layer_slot_cursor[layer_idx] = 0
        self._layer_handles[layer_idx] = []
        if layer_idx in self._prefetched_layers:
            self._prefetched_layers.remove(layer_idx)

    def clear_step(self) -> None:
        """Drop per-step handle references while retaining reusable pinned host slabs across steps."""
        self._layer_handles.clear()
        self._prefetched_layers.clear()
        self._layer_slot_cursor.clear()

    def _prefetch_layer(self, layer_idx: int) -> None:
        if layer_idx in self._prefetched_layers:
            return
        if len(self._prefetched_layers) >= OFFLOAD_PREFETCH_RING_LAYERS:
            return
        handles = self._layer_handles.get(layer_idx)
        if not handles:
            return
        self._prefetched_layers.append(layer_idx)
        for h in handles:
            if h.prefetched_gpu is not None:
                continue
            if h.device.type == "cuda" and self._h2d_stream is not None:
                with torch.cuda.stream(self._h2d_stream):
                    if h.d2h_event is not None:
                        self._h2d_stream.wait_event(h.d2h_event)
                    gpu_buf = torch.empty(h.shape, dtype=h.dtype, device=h.device)
                    gpu_buf.copy_(h.host_buf, non_blocking=True)
                    h2d_evt = torch.cuda.Event()
                    h2d_evt.record(self._h2d_stream)
                    h.prefetched_gpu = gpu_buf
                    h.h2d_event = h2d_evt
            else:
                h.prefetched_gpu = h.host_buf.to(device=h.device, dtype=h.dtype)

    def make_hooks(self, layer_idx: int, param_ptrs: frozenset[int]):
        def pack(tensor: torch.Tensor):
            if not isinstance(tensor, torch.Tensor):
                return tensor
            if not tensor.is_cuda and not self._allow_cpu_for_test:
                return tensor
            if isinstance(tensor, torch.nn.Parameter):
                return tensor
            base = getattr(tensor, "_base", None)
            if isinstance(base, torch.nn.Parameter):
                return tensor
            if tensor.data_ptr() in param_ptrs:
                return tensor
            if tensor.numel() * tensor.element_size() < self.min_tensor_bytes:
                return tensor
            if not tensor.is_contiguous():
                return tensor

            slot_idx = self._layer_slot_cursor.get(layer_idx, 0)
            self._layer_slot_cursor[layer_idx] = slot_idx + 1
            host_buf = self._acquire_host_buffer(layer_idx, slot_idx, tensor)
            if host_buf is None:
                return tensor

            device = tensor.device
            if device.type == "cuda":
                self._ensure_streams(device)
                cur_stream = torch.cuda.current_stream(device)
                ready_evt = torch.cuda.Event()
                ready_evt.record(cur_stream)
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(ready_evt)
                    host_buf.copy_(tensor, non_blocking=True)
                    tensor.record_stream(self._d2h_stream)
                    d2h_evt = torch.cuda.Event()
                    d2h_evt.record(self._d2h_stream)
                handle = _OffloadHandle(host_buf, d2h_evt, device, tuple(tensor.shape), tensor.dtype, layer_idx)
            else:
                host_buf.copy_(tensor)
                handle = _OffloadHandle(host_buf, None, device, tuple(tensor.shape), tensor.dtype, layer_idx)
            self._layer_handles.setdefault(layer_idx, []).append(handle)
            return handle

        def unpack(packed):
            if not isinstance(packed, _OffloadHandle):
                return packed
            prev_layer = self._prev_offload_layer.get(packed.layer_idx)
            if prev_layer is not None:
                self._prefetch_layer(prev_layer)
            if packed.prefetched_gpu is not None:
                gpu_buf = packed.prefetched_gpu
                packed.prefetched_gpu = None
                if packed.device.type == "cuda":
                    cur_stream = torch.cuda.current_stream(packed.device)
                    if packed.h2d_event is not None:
                        cur_stream.wait_event(packed.h2d_event)
                    gpu_buf.record_stream(cur_stream)
                if packed.layer_idx in self._prefetched_layers:
                    remaining = self._layer_handles.get(packed.layer_idx, ())
                    if all(h.prefetched_gpu is None for h in remaining):
                        self._prefetched_layers.remove(packed.layer_idx)
                return gpu_buf
            if packed.device.type == "cuda":
                self._ensure_streams(packed.device)
                cur_stream = torch.cuda.current_stream(packed.device)
                with torch.cuda.stream(self._h2d_stream):
                    if packed.d2h_event is not None:
                        self._h2d_stream.wait_event(packed.d2h_event)
                    gpu_buf = torch.empty(packed.shape, dtype=packed.dtype, device=packed.device)
                    gpu_buf.copy_(packed.host_buf, non_blocking=True)
                    h2d_evt = torch.cuda.Event()
                    h2d_evt.record(self._h2d_stream)
                cur_stream.wait_event(h2d_evt)
                gpu_buf.record_stream(cur_stream)
                return gpu_buf
            return packed.host_buf.to(device=packed.device, dtype=packed.dtype)

        return pack, unpack


def _restore_layer_activation_offload(layer: GradientCheckpointingLayer) -> None:
    if hasattr(layer, "_auto_tapesac_offload_orig_forward"):
        layer.forward = layer._auto_tapesac_offload_orig_forward
        delattr(layer, "_auto_tapesac_offload_orig_forward")


def apply_offload_checkpointing_policy(
    model: torch.nn.Module,
    checkpointed_count: int,
    offload_count: int,
    *,
    host_budget_bytes: int,
    moe_only: bool = False,
    min_tensor_bytes: int = OFFLOAD_MIN_TENSOR_BYTES,
    allow_cpu_for_test: bool = False,
) -> tuple[int, LayerActivationOffloadManager | None]:
    """Apply a combined continuous checkpointing + PCIe ``TIER_OFFLOAD`` policy:
    - ``checkpointed_count`` layers remain recomputed (full-layer or MoE-only).
    - ``offload_count`` layers run Tier-0.5 (``gradient_checkpointing=False``, saved activations offloaded async
      over PCIe into pinned host RAM with 2-layer backward H2D prefetch).
    - Remaining ``L - checkpointed_count - offload_count`` layers stay Tier-0 (resident on GPU)."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for layer in layers:
        _restore_layer_activation_offload(layer)
    total_managed = min(len(layers), checkpointed_count + offload_count)
    ckpt_indices = continuous_checkpoint_indices(len(layers), checkpointed_count)
    # Assign offload to the earliest non-checkpointed slots among the total_managed evenly-spaced indices.
    managed_indices = continuous_checkpoint_indices(len(layers), total_managed)
    offload_candidates = sorted(managed_indices - ckpt_indices)
    if len(offload_candidates) < offload_count:
        extra = [i for i in range(len(layers)) if i not in ckpt_indices and i not in offload_candidates]
        offload_candidates.extend(extra[: offload_count - len(offload_candidates)])
    offload_indices = sorted(offload_candidates[:offload_count])

    applied_ckpt = apply_continuous_checkpointing_policy(model, checkpointed_count, moe_only=moe_only)
    if not offload_indices or host_budget_bytes <= 0:
        return applied_ckpt, None

    manager = LayerActivationOffloadManager(
        offload_indices,
        host_budget_bytes=host_budget_bytes,
        min_tensor_bytes=min_tensor_bytes,
        allow_cpu_for_test=allow_cpu_for_test,
    )
    for idx in offload_indices:
        layer = layers[idx]
        layer.gradient_checkpointing = False
        orig_forward = layer.forward

        @functools.wraps(orig_forward)
        def _offloaded_forward(*args, _layer=layer, _idx=idx, _orig=orig_forward, **kwargs):
            if _layer.training and torch.is_grad_enabled():
                manager.begin_layer_forward(_idx)
                param_ptrs = frozenset(p.data_ptr() for p in _layer.parameters())
                pack_fn, unpack_fn = manager.make_hooks(_idx, param_ptrs)
                with torch.autograd.graph.saved_tensors_hooks(pack_fn, unpack_fn):
                    return _orig(*args, **kwargs)
            return _orig(*args, **kwargs)

        layer._auto_tapesac_offload_orig_forward = orig_forward
        layer.forward = _offloaded_forward

    return applied_ckpt, manager
