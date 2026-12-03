"""Loop-aware selective activation checkpointing (TapeSAC) for Inkling 2 and Inkling-2-Mini.

Assigns each decoder-layer invocation (including all looped passes) one of three execution tiers:
- ``TIER_0``: uncheckpointed layer (zero forward recompute),
- ``TIER_2``: attention, short convolutions, residuals, and message gates uncheckpointed; only the MoE/MLP sub-block
  checkpointed through the layer's existing scoped checkpoint function,
- ``TIER_F``: whole-layer activation checkpointing (baseline).

Step 1 (warmup) and Step 2 (steady-state live calibration after the first optimizer step allocates optimizer states)
run at 100% ``TIER_F``. During Step 2's backward recompute, exact per-invocation activation footprints are measured
host-side (subtracting ephemeral recompute-only caches), reconciled across ranks via a single collective when
distributed, and fed into a deterministic Pareto solver bounded by conservative VRAM headroom. Subsequent steps
automatically tighten tiers if sequence length grows or live single-GPU usage nears the emergency threshold.
"""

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

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

from halo.kernels.inkling2_relative_attn import set_recompute_ephemeral_observer
from halo.models.gradient_checkpointing import in_backward_pass

logger = logging.getLogger(__name__)

TIER_0 = 0
TIER_2 = 2
TIER_F = 3

TAPE_SAC_ENV = "HALO_TAPE_SAC"

# Budget caps and safety floors (more conservative than static layer plans to absorb looped passes and EP routing skew).
DENSE_BUDGET_FRACTION = 0.80
EP_BUDGET_FRACTION = 0.72
MIN_HEADROOM_BYTES = 8 << 30
MIN_HEADROOM_FRACTION = 0.12
EMERGENCY_BRAKE_FRACTION = 0.86
FRAGMENTATION_SAFETY_FACTOR = 1.05
# Trigger dynamic re-solve whenever a step's token count exceeds the calibrated step by more than 5%.
TOKEN_GROWTH_TOLERANCE = 1.05

# Relative recompute-cost weights when timing is unavailable: full-attention layers carry heavier attention recompute.
_FULL_LAYER_TIER0_GAIN = 1.65
_FULL_LAYER_TIER2_GAIN = 1.05
_SLIDING_LAYER_TIER0_GAIN = 1.00
_SLIDING_LAYER_TIER2_GAIN = 0.42

_local = threading.local()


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


def _install_ephemeral_observers() -> None:
    set_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)
    with contextlib.suppress(ImportError):
        fb = importlib.import_module("halo.kernels.lowp.frozen_bank")
        fb.set_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)
    with contextlib.suppress(ImportError):
        sm = importlib.import_module("halo.kernels.inkling2_sonic_moe")
        sm.set_sonic_recompute_ephemeral_observer(note_recompute_ephemeral_bytes)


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


def solve_tape_sac_tiers(
    tier0_bytes: Sequence[int],
    tier2_bytes: Sequence[int],
    tier0_gain: Sequence[float],
    tier2_gain: Sequence[float],
    budget_bytes: int,
    *,
    allow_tier2: Sequence[bool] | None = None,
) -> tuple[int, ...]:
    """Deterministic Pareto knapsack mapping each layer invocation to ``TIER_0``, ``TIER_2``, or ``TIER_F``
    without exceeding ``budget_bytes``."""
    n = len(tier0_bytes)
    if n == 0:
        return ()
    if budget_bytes <= 0:
        return (TIER_F,) * n

    costs0 = [max(0, int(c)) for c in tier0_bytes]
    if sum(costs0) <= budget_bytes:
        return (TIER_0,) * n

    costs2 = [max(0, min(int(c2), c0)) for c2, c0 in zip(tier2_bytes, costs0, strict=True)]
    can_t2 = [True] * n if allow_tier2 is None else [bool(flag) for flag in allow_tier2]
    tiers = [TIER_F] * n
    remaining = int(budget_bytes)

    # Build deterministic Pareto upgrade stages per invocation:
    # either [F->2, 2->0] when Tier-2 has strictly higher gain/byte than direct F->0, else [F->0].
    pending: dict[int, list[tuple[int, int, float]]] = {}
    for i in range(n):
        c0 = costs0[i]
        g0 = float(tier0_gain[i])
        c2 = costs2[i]
        g2 = float(tier2_gain[i])
        if can_t2[i] and 0 < c2 < c0 and g2 > 0.0 and (g2 / c2) > (g0 / max(c0, 1)):
            stages = [(TIER_2, c2, g2)]
            if g0 > g2:
                stages.append((TIER_0, c0 - c2, g0 - g2))
            pending[i] = stages
        else:
            pending[i] = [(TIER_0, c0, g0)]

    # Iteratively apply the highest-density feasible next stage (ties broken deterministically by -gain, then index).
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
        target_tier, delta_c, _delta_g = pending[best_idx].pop(0)
        tiers[best_idx] = target_tier
        remaining -= delta_c
        if not pending[best_idx]:
            del pending[best_idx]

    return tuple(tiers)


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
    measured: bool = False


class TapeSACStepContext:
    """Per-forward execution context dispatching each decoder-layer invocation to its assigned tier."""

    __slots__ = ("controller", "tiers", "is_calibrating", "emergency_active", "_call_idx", "_device", "_total_mem")

    def __init__(
        self,
        controller: TapeSACController,
        tiers: tuple[int, ...] | None,
        *,
        is_calibrating: bool,
        device: torch.device,
        total_mem: int,
    ):
        self.controller = controller
        self.tiers = tiers
        self.is_calibrating = is_calibrating
        self.emergency_active = False
        self._call_idx = 0
        self._device = device
        self._total_mem = total_mem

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
        if (
            tier != TIER_F
            and self._device.type == "cuda"
            and self.controller._single_rank
            and self._total_mem > 0
            and (
                self.emergency_active
                or torch.cuda.memory_allocated(self._device) > int(self._total_mem * EMERGENCY_BRAKE_FRACTION)
            )
        ):
            if not self.emergency_active:
                self.emergency_active = True
                self.controller._log_emergency_brake(call_idx)
            tier = TIER_F

        if tier == TIER_F:
            return super_call(layer, *args, **kwargs)

        orig_gc = layer.gradient_checkpointing
        orig_t2 = getattr(layer, "_tape_sac_checkpoint_mlp", False)
        layer.gradient_checkpointing = False
        layer._tape_sac_checkpoint_mlp = tier == TIER_2
        try:
            return super_call(layer, *args, **kwargs)
        finally:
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
        self._cal_step_act_bytes = 0
        self._total_mem = 0
        self._single_rank = True
        self._emergency_logged = False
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
        if os.environ.get(TAPE_SAC_ENV, "1") == "0":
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

    def _is_distributed(self) -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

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
        prev_bucket = getattr(_local, "recompute_ephemeral_bucket", None)
        prev_mlp_rec = getattr(_local, "mlp_calib_recorder", None)

        def _record_mlp(delta_bytes: int) -> None:
            if delta_bytes > 0:
                mlp_delta[0] += int(delta_bytes)

        _local.recompute_ephemeral_bucket = bucket
        _local.mlp_calib_recorder = _record_mlp
        alloc_before = torch.cuda.memory_allocated(device)
        try:
            out = fn(*f_args, **f_kwargs)
        finally:
            alloc_after = torch.cuda.memory_allocated(device)
            _local.recompute_ephemeral_bucket = prev_bucket
            _local.mlp_calib_recorder = prev_mlp_rec

        raw_delta = max(0, alloc_after - alloc_before)
        true_tier0 = max(0, raw_delta - bucket[0])
        # Keep the max across gradient-accumulation microbatches in Step 2 so the plan is conservative.
        rec.tier0_bytes = max(rec.tier0_bytes, true_tier0)
        rec.mlp_bytes = max(rec.mlp_bytes, min(mlp_delta[0], rec.tier0_bytes))
        rec.measured = True
        return out

    def _finalize_calibration(self, device: torch.device) -> None:
        if not self._calib_records or device.type != "cuda":
            self._phase = "disabled"
            return

        is_dist = self._is_distributed()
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

        tier0_list: list[int] = []
        tier2_list: list[int] = []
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

        if is_dist:
            # Synchronize worst-case per-call costs and minimum budget across all ranks so every rank runs the exact
            # same tier vector (zero EP/FSDP collective divergence).
            budget_t = torch.tensor([local_budget], dtype=torch.int64, device=device)
            dist.all_reduce(budget_t, op=dist.ReduceOp.MIN)
            local_budget = int(budget_t.item())

            max_payload = torch.tensor(
                [cal_tokens, *tier0_list, *tier2_list],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(max_payload, op=dist.ReduceOp.MAX)
            vals = max_payload.tolist()
            cal_tokens = int(vals[0])
            tier0_list = [int(v) for v in vals[1 : 1 + n_calls]]
            tier2_list = [min(int(v2), tier0_list[idx]) for idx, v2 in enumerate(vals[1 + n_calls : 1 + 2 * n_calls])]

        self._cal_budget_bytes = local_budget
        self._calib_tokens = max(1, cal_tokens)
        self._cal_tier0_bytes = tuple(tier0_list)
        self._cal_tier2_bytes = tuple(tier2_list)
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
        )
        self._phase = "active"

        if not is_dist or dist.get_rank() == 0:
            n_t0 = sum(1 for t in self._base_tiers if t == TIER_0)
            n_t2 = sum(1 for t in self._base_tiers if t == TIER_2)
            n_tf = sum(1 for t in self._base_tiers if t == TIER_F)
            logger.info(
                f"TapeSAC calibrated on {n_calls} layer calls (tokens={self._calib_tokens}): "
                f"peak_alloc={peak_alloc / (1 << 30):.2f} GiB, budget={local_budget / (1 << 30):.2f} GiB, "
                f"est_tier0={sum(tier0_list) / (1 << 30):.2f} GiB -> "
                f"{n_t0} Tier-0, {n_t2} Tier-2, {n_tf} Tier-F"
            )

    def _tiers_for_tokens(self, cur_tokens: int, device: torch.device) -> tuple[int, ...]:
        if self._manual_tiers is not None:
            return self._manual_tiers
        assert self._base_tiers is not None
        if self._is_distributed():
            tok_t = torch.tensor([cur_tokens], dtype=torch.int64, device=device)
            dist.all_reduce(tok_t, op=dist.ReduceOp.MAX)
            cur_tokens = int(tok_t.item())
        if cur_tokens <= int(self._calib_tokens * TOKEN_GROWTH_TOLERANCE):
            return self._base_tiers
        ratio = cur_tokens / max(self._calib_tokens, 1)
        scaled_t0 = [int(c * ratio) for c in self._cal_tier0_bytes]
        scaled_t2 = [int(c * ratio) for c in self._cal_tier2_bytes]
        extra_base = int((ratio - 1.0) * self._cal_step_act_bytes)
        eff_budget = max(0, self._cal_budget_bytes - extra_base)
        return solve_tape_sac_tiers(
            scaled_t0,
            scaled_t2,
            self._cal_tier0_gain,
            self._cal_tier2_gain,
            eff_budget,
            allow_tier2=self._cal_allow_tier2,
        )

    def begin_forward(
        self,
        backbone: nn.Module,
        hidden: torch.Tensor,
        *,
        cache: object = None,
    ) -> TapeSACStepContext | None:
        """Open a per-forward TapeSAC context when eligible, or return ``None`` for zero-overhead pass-through."""
        if not self._is_eligible(backbone, hidden, cache):
            return None

        device = hidden.device
        cur_tokens = int(hidden.shape[0] * hidden.shape[1]) if hidden.ndim >= 2 else int(hidden.numel())

        if self._manual_tiers is not None:
            return TapeSACStepContext(
                self,
                self._manual_tiers,
                is_calibrating=False,
                device=device,
                total_mem=self._total_mem,
            )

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
            step_tiers = self._tiers_for_tokens(cur_tokens, device)
            return TapeSACStepContext(
                self,
                step_tiers,
                is_calibrating=False,
                device=device,
                total_mem=self._total_mem,
            )

        return None


def get_or_create_tape_sac_controller(backbone: nn.Module) -> TapeSACController:
    controller = getattr(backbone, "_halo_tape_sac_controller", None)
    if controller is None:
        controller = TapeSACController(backbone)
        backbone._halo_tape_sac_controller = controller
    return controller
