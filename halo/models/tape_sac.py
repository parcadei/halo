"""OOM-proof 0-sensitive-path 4-tier selective activation checkpointing (TapeSAC) planner for Gemma 4.

When a run enables whole-layer gradient checkpointing across all decoder layers, ``TapeSACController`` calibrates on
Steps 1-2 (at full checkpointing, ``+0 B`` extra memory), synchronizes telemetry across all ranks via one
``dist.all_reduce(MAX)`` collective, and solves a deterministic 4-tier Pareto knapsack under a strict VRAM budget
(``<= 0.72`` total device memory for EP, ``<= 0.80`` for dense, with a ``>= max(10 GiB, 14%)`` headroom floor):

  - ``TIER_0``: Full uncheckpointed layer (``0`` recompute; unlocks SonicMoE + QuACK + async DeepEP).
  - ``TIER_1``: Sub-block checkpoint dense ``mlp`` only (``use_reentrant=False``; ``0`` DeepEP/MoE/FA3 recompute).
  - ``TIER_2``: Sub-block checkpoint routed ``experts`` via the layer's scoped ``_gradient_checkpointing_func``
                (keeps ``RecomputeScope`` DeepEP replay intact; ``0`` attention/dense-MLP recompute).
  - ``TIER_F``: Full whole-layer checkpointing (stock Halo path, ``+0 B`` extra memory).

If ``gradient_checkpointing`` is already ``False`` or non-uniform (explicit ``every_n_layers``), or on tight long
context (``16k``/``32k``/``batch=max``), the controller stays inert / at ``TIER_F`` with zero OOM risk.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tier encodings (stored on each decoder layer as ``_halo_tape_sac_tier`` during forward).
TIER_0 = 0  # Full uncheckpointed (0 recompute)
TIER_1 = 1  # Checkpoint dense MLP only (0 DeepEP / MoE / FA3 recompute)
TIER_2 = 2  # Checkpoint MoE branch via scoped _gradient_checkpointing_func (0 attention / dense MLP recompute)
TIER_F = 3  # Full whole-layer checkpointing (+0 B extra VRAM)

TAPE_SAC_TIER_ATTR = "_halo_tape_sac_tier"
_CONTROLLER_ATTR = "_halo_tape_sac_controller"

# Hard safety limits (stricter than Halo's static planner to absorb dropless EP routing skew).
EP_BUDGET_FRACTION = 0.72
DENSE_BUDGET_FRACTION = 0.80
MIN_HEADROOM_BYTES = 10 * (1024**3)
MIN_HEADROOM_FRACTION = 0.14

# Conservative per-tier activation ratios relative to a full uncheckpointed layer.
# On Gemma 4, SonicMoE drops sorted_tokens/gated/down_out (~35-45% of MoE layer activations); we cap the credit at
# 0.85x so EP skew cannot push peaks past the budget.
_SONIC_MOE_CREDIT_RATIO = 0.85
_TIER_1_BYTE_RATIO = 0.78  # Dense MLP checkpointed (reduces saved activations by ~22%)
_TIER_2_BYTE_RATIO = 0.50  # Routed MoE sub-block checkpointed (reduces saved activations by ~50%)


def tape_sac_enabled() -> bool:
    """Opt-out switch for Gemma 4 TapeSAC (on by default; inert when GC is disabled)."""
    return env_flag("HALO_TAPE_SAC", True)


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


def compute_available_budget_bytes(
    *,
    total_device_bytes: int,
    peak_alloc_bytes: int,
    peak_reserved_bytes: int,
    non_torch_bytes: int,
    ep_group_size: int,
) -> int:
    """Maximum safe additional allocated bytes respecting BOTH the fraction cap (``<= 0.72`` EP / ``<= 0.80`` dense)
    AND the absolute headroom floor (``>= max(10 GiB, 14%)``), scaled by the observed allocator fragmentation ratio."""
    if total_device_bytes <= 0 or peak_alloc_bytes <= 0:
        return 0
    budget_frac = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    min_headroom = max(MIN_HEADROOM_BYTES, int(total_device_bytes * MIN_HEADROOM_FRACTION))
    max_device_use = min(int(total_device_bytes * budget_frac), total_device_bytes - min_headroom)
    if max_device_use <= non_torch_bytes:
        return 0
    usable_reserved = max_device_use - non_torch_bytes
    denom = max(peak_reserved_bytes, peak_alloc_bytes, 1)
    usable_alloc = (usable_reserved * peak_alloc_bytes) // denom
    return max(0, usable_alloc - peak_alloc_bytes)


def solve_tape_sac_tiers(
    num_layers: int,
    cal: TapeSACCalibration,
    *,
    token_scale: float = 1.0,
) -> tuple[int, ...]:
    """Deterministic 4-tier Pareto knapsack assigning ``TIER_0 / TIER_1 / TIER_2 / TIER_F`` per layer.

    Upgrades layers back-to-front (higher layer indices free activations earlier in backward):
      1. ``TIER_F -> TIER_1`` (highest recompute-saved / byte: eliminates 100% of DeepEP + MoE + FA3 recompute).
      2. ``TIER_1 -> TIER_0`` (eliminates dense MLP recompute as well).
      3. ``TIER_F -> TIER_2`` for any remaining layers (eliminates attention + dense MLP recompute).
    """
    if num_layers <= 0:
        return ()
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
    if avail < cost_t2:
        return (TIER_F,) * num_layers

    tiers = [TIER_F] * num_layers
    rem = avail

    # Phase 1: F -> T1 (eliminates DeepEP + MoE + FA3 recompute first).
    for idx in range(num_layers - 1, -1, -1):
        if rem >= cost_t1:
            tiers[idx] = TIER_1
            rem -= cost_t1
        else:
            break

    # Phase 2: T1 -> T0 (eliminates dense MLP recompute with remaining budget).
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


def _world_max_int64(values: list[int], device: torch.device) -> list[int]:
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return values
    vec = torch.tensor(values, dtype=torch.int64, device=device)
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    return [int(v) for v in vec.tolist()]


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


class TapeSACController:
    """Per-model stateful controller managing Step-1 warmup, Step-2 calibration, world-uniform consensus, and
    per-step dynamic sequence-length tier rescaling."""

    def __init__(
        self,
        model: nn.Module,
        layers: list[GradientCheckpointingLayer],
        *,
        device: torch.device,
        ep_group_size: int,
        sonic_moe_active: bool,
    ) -> None:
        self.model = model
        self.layers = layers
        self.device = device
        self.ep_group_size = ep_group_size
        self.sonic_moe_active = sonic_moe_active

        # Lifecycle: "warmup" (Step 1) -> "calibrate" (Step 2) -> "active" (Step 3+).
        self.phase: str = "warmup"
        self.calibration: TapeSACCalibration | None = None
        self.base_tiers: tuple[int, ...] = (TIER_F,) * len(layers)

        self._warmup_backward_done = False
        self._cal_backward_done = False
        self._cal_tokens = 0
        self._sample_input_bytes = 0
        self._sample_layer_delta_bytes = 0
        self._sample_layer = self.layers[len(self.layers) // 2]
        self._orig_sample_ckpt = getattr(self._sample_layer, "_gradient_checkpointing_func", None)
        self._install_sample_probe()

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

        # One world-uniform MAX collective so every EP/DP rank solves the exact same tier assignment.
        world_vals = _world_max_int64(
            [peak_alloc, peak_res, non_torch, local_delta, -int(total_cuda), cal_tokens],
            self.device,
        )
        w_peak_alloc, w_peak_res, w_non_torch, w_delta, neg_min_total, w_cal_tokens = world_vals
        w_total = max(0, -neg_min_total)

        self.calibration = TapeSACCalibration(
            total_device_bytes=w_total,
            peak_alloc_bytes=w_peak_alloc,
            peak_reserved_bytes=w_peak_res,
            non_torch_bytes=w_non_torch,
            layer_delta_bytes=w_delta,
            cal_tokens=max(1, w_cal_tokens),
            ep_group_size=self.ep_group_size,
            sonic_moe_active=self.sonic_moe_active,
        )
        self.base_tiers = solve_tape_sac_tiers(len(self.layers), self.calibration, token_scale=1.0)
        self.phase = "active"

        if is_global_main_process():
            counts = {t: self.base_tiers.count(t) for t in (TIER_0, TIER_1, TIER_2, TIER_F)}
            avail = compute_available_budget_bytes(
                total_device_bytes=w_total,
                peak_alloc_bytes=w_peak_alloc,
                peak_reserved_bytes=w_peak_res,
                non_torch_bytes=w_non_torch,
                ep_group_size=self.ep_group_size,
            )
            logger.info(
                "Gemma4 TapeSAC calibrated (layers=%d, ep=%d, cal_tokens=%d, peak=%.2f GiB, avail=%.2f GiB, "
                "layer_delta=%.1f MiB, tiers=T0:%d/T1:%d/T2:%d/TF:%d)",
                len(self.layers),
                self.ep_group_size,
                self.calibration.cal_tokens,
                w_peak_alloc / (1024**3),
                avail / (1024**3),
                w_delta / (1024**2),
                counts[TIER_0],
                counts[TIER_1],
                counts[TIER_2],
                counts[TIER_F],
            )

    def resolve_step_tiers(self, cur_tokens: int) -> tuple[int, ...]:
        """Advance calibration state and return this forward step's world-uniform per-layer tiers."""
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
            return solve_tape_sac_tiers(len(self.layers), self.calibration, token_scale=scale)
        return self.base_tiers

    @contextlib.contextmanager
    def step_context(self, cur_tokens: int):
        """Apply this step's TapeSAC tiers during forward and restore every layer to ``TIER_F`` on exit."""
        tiers = self.resolve_step_tiers(cur_tokens)
        if all(t == TIER_F for t in tiers):
            yield
            return
        try:
            for layer, tier in zip(self.layers, tiers, strict=True):
                setattr(layer, TAPE_SAC_TIER_ATTR, tier)
                layer.gradient_checkpointing = tier == TIER_F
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
    # Activate ONLY when ALL layers uniformly start at gradient_checkpointing=True (respects GC=False and
    # explicit every_n_layers policies).
    if not all(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers):
        setattr(model, _CONTROLLER_ATTR, False)
        return None
    # Refuse pipeline-parallel split models where this rank owns a subset of decoder layers.
    expected_layers = get_config_field(getattr(model, "config", None), "num_hidden_layers")
    if isinstance(expected_layers, int) and expected_layers > 0 and len(layers) != expected_layers:
        setattr(model, _CONTROLLER_ATTR, False)
        return None
    # Require checkpoint functions installed on CUDA layers.
    if getattr(layers[len(layers) // 2], "_gradient_checkpointing_func", None) is None:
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
    """Context manager wrapping Gemma 4 forward passes; 0-cost no-op during eval, ``no_grad``, or when GC is off."""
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


__all__ = [
    "DENSE_BUDGET_FRACTION",
    "EP_BUDGET_FRACTION",
    "MIN_HEADROOM_BYTES",
    "MIN_HEADROOM_FRACTION",
    "TAPE_SAC_TIER_ATTR",
    "TIER_0",
    "TIER_1",
    "TIER_2",
    "TIER_F",
    "TapeSACCalibration",
    "TapeSACController",
    "compute_available_budget_bytes",
    "solve_tape_sac_tiers",
    "tape_sac_enabled",
    "tape_sac_step_context",
]
