"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_str, parse_flag
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    AUTO_TAPESAC_DENSE_BUDGET_FRACTION,
    AUTO_TAPESAC_EP_BUDGET_FRACTION,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_continuous_checkpointing_policy,
    apply_offload_checkpointing_policy,
    available_host_offload_bytes,
    candidate_policies,
    fingerprint_mismatches,
    measure_pcie_dma_bytes_per_ms,
    plan_budget_bytes,
    plan_budget_bytes_for_fraction,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_continuous_policy,
    resolve_offload_count,
    resolve_policy,
    tapesac_offload_enabled,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.modality import config_declares_multimodality
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, get_local_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader, *, track_mlp: bool = False):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._pre_opt_peak = 0
        self._reserved_peak = 0
        self._recompute: list[int] = []
        self._mlp_recompute: list[int] = []
        self._mlp_start_stack: list[int] = []
        self._mlp_hook_handles = []
        self._layer_fwd_ms: list[float] = []
        self._layer_fwd_events: list[tuple[Any, Any]] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        layers = plan_layers(model)
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        if track_mlp:
            for layer in layers:
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    self._mlp_hook_handles.append(mlp.register_forward_pre_hook(self._mlp_pre_hook))
                    self._mlp_hook_handles.append(mlp.register_forward_hook(self._mlp_post_hook))
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    @property
    def mlp_recompute_bytes(self) -> int:
        return max(self._mlp_recompute, default=0)

    @property
    def layer_fwd_ms(self) -> float:
        if not self._layer_fwd_ms:
            return 0.0
        return sum(self._layer_fwd_ms) / len(self._layer_fwd_ms)

    def _mlp_pre_hook(self, _module, _args) -> None:
        if in_backward_pass():
            self._mlp_start_stack.append(self._reader.allocated())

    def _mlp_post_hook(self, _module, _args, _output) -> None:
        if in_backward_pass() and self._mlp_start_stack:
            start = self._mlp_start_stack.pop()
            delta = self._reader.allocated() - start
            if delta > 0:
                self._mlp_recompute.append(delta)

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = max(self._pre_opt_peak, self._head_phase_peak, self._reader.peak())
        self._reserved_peak = max(self._reserved_peak, self._reader.reserved_peak())

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        for handle in self._mlp_hook_handles:
            handle.remove()
        self._mlp_hook_handles.clear()
        self._early_stop.__exit__(None, None, None)
        if self._layer_fwd_events:
            torch.cuda.synchronize()
            self._layer_fwd_ms.extend(s.elapsed_time(e) for s, e in self._layer_fwd_events)
            self._layer_fwd_events.clear()
        if not self._recompute:
            return None
        raw_peak = self._reader.peak()
        bwd_peak = (
            max(self._backward_peak, self._head_phase_peak, self._pre_opt_peak)
            if self._backward_peak is not None
            else max(raw_peak, self._head_phase_peak, self._pre_opt_peak)
        )
        peak = max(raw_peak, self._head_phase_peak, bwd_peak)
        reserved_peak = max(self._reader.reserved_peak(), self._reserved_peak, peak)
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=bwd_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=reserved_peak,
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            first_tensor = args[0] if (args and isinstance(args[0], torch.Tensor)) else None
            if first_tensor is not None:
                self._layer_input = first_tensor.untyped_storage().nbytes()
            if first_tensor is not None and first_tensor.is_cuda:
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                out = function(*args, **kwargs)
                end_evt.record()
                self._layer_fwd_events.append((start_evt, end_evt))
                return out
            t0 = time.perf_counter()
            out = function(*args, **kwargs)
            self._layer_fwd_ms.append((time.perf_counter() - t0) * 1000.0)
            return out
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._reserved_peak = max(self._reserved_peak, self._reader.reserved_peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        self._pre_opt_peak = max(self._pre_opt_peak, self._reader.peak())
        self._reserved_peak = max(self._reserved_peak, self._reader.reserved_peak())
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def step_memory_across_ranks_additive(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: takes world MIN of ``layer_input_bytes`` and world MAX of peaks, recompute bytes,
    non-torch bytes, and additive allocator fragmentation ``max(0, reserved_peak - base_peak)``."""
    local_base = max(local.peak, local.head_phase_peak, local.backward_peak, 1)
    local_frag = max(0, local.reserved_peak - local_base)
    peak, head, backward, recompute, neg_input, world_frag, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            local_frag,
            local.non_torch_bytes,
        ]
    )
    world_base = max(peak, head, backward)
    reserved = world_base + max(0, world_frag)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks_additive(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


class AutoTapeSACCallback(TrainerCallback):
    """Automatic memory-budgeted continuous activation checkpointing (``0 .. L`` layers, plus MoE-only selective
    checkpointing under Ulysses CP) for EP/CP runs with ``gradient_checkpointing=True`` and no explicit plan.

    Measures steady-state step :data:`MEASURE_STEP`, scales per-layer activation cost by ``max_tokens / step2_tokens``
    for OOM safety on variable-length batches, agrees a world-uniform policy under the 84% EP additive-fragmentation
    budget ceiling, and applies it from step 3 onward.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        total_device_bytes: int,
        ep_group_size: int,
        max_micro_tokens: int | None,
        allow_moe_only: bool,
        reader: MemoryReader = CUDA_MEMORY,
        allow_offload: bool | None = None,
        host_offload_budget_bytes: int | None = None,
        pcie_bw_bytes_per_ms: float | None = None,
    ):
        self.num_layers = num_layers
        self.total_device_bytes = total_device_bytes
        self.ep_group_size = ep_group_size
        self.max_micro_tokens = max_micro_tokens
        self.allow_moe_only = allow_moe_only
        self.reader = reader
        self.allow_offload = tapesac_offload_enabled() if allow_offload is None else bool(allow_offload)
        self._host_offload_budget_override = host_offload_budget_bytes
        self._pcie_bw_override = pcie_bw_bytes_per_ms
        self.resolved_policy: tuple[int, bool] | None = None
        self.resolved_offload_count: int = 0
        self._offload_manager = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._measured_micro_tokens = 0
        self._done = False

    def observe_inputs(self, inputs: dict | None) -> None:
        if self._probe is None or not isinstance(inputs, dict):
            return
        ids = inputs.get("input_ids")
        if isinstance(ids, torch.Tensor):
            self._measured_micro_tokens = max(self._measured_micro_tokens, int(ids.numel()))
            return
        embeds = inputs.get("inputs_embeds")
        if isinstance(embeds, torch.Tensor) and embeds.ndim >= 2:
            self._measured_micro_tokens = max(self._measured_micro_tokens, int(embeds.shape[0] * embeds.shape[1]))

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if self._done:
            return
        self._steps_begun += 1
        if self._steps_begun == MEASURE_STEP and model is not None:
            self._measured_micro_tokens = 0
            self._probe = StepMemoryProbe(model, self.reader, track_mlp=self.allow_moe_only)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._offload_manager is not None:
            self._offload_manager.clear_step()
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        reading = probe.close()
        mlp_bytes = probe.mlp_recompute_bytes
        local_layer_fwd_ms = probe.layer_fwd_ms
        self._done = True

        # Every rank must have measured recomputation; if GC was disabled externally, keep current flags intact.
        if rank_min([1 if reading is not None else 0])[0] == 0:
            return
        world = step_memory_across_ranks_additive(reading)
        world_mlp = rank_max([mlp_bytes])[0] if self.allow_moe_only else 0
        world_min_tokens = rank_min([self._measured_micro_tokens])[0]
        if self.max_micro_tokens is not None and self.max_micro_tokens > 0 and world_min_tokens > 0:
            seq_scale = max(1.0, self.max_micro_tokens / world_min_tokens)
        else:
            seq_scale = 1.0

        fraction = AUTO_TAPESAC_EP_BUDGET_FRACTION if self.ep_group_size > 1 else AUTO_TAPESAC_DENSE_BUDGET_FRACTION
        budget = plan_budget_bytes_for_fraction(world, self.total_device_bytes, fraction)
        checkpointed, moe_only, predicted = resolve_continuous_policy(
            world,
            self.num_layers,
            budget,
            seq_scale=seq_scale,
            allow_moe_only=self.allow_moe_only,
            mlp_recompute_bytes=world_mlp,
        )

        offload_count = 0
        world_host_budget = 0
        if self.allow_offload and checkpointed > 0:
            local_host_budget = (
                self._host_offload_budget_override
                if self._host_offload_budget_override is not None
                else available_host_offload_bytes(get_local_world_size())
            )
            local_pcie_bw = (
                self._pcie_bw_override if self._pcie_bw_override is not None else measure_pcie_dma_bytes_per_ms()
            )
            # Reduce host RAM, PCIe BW (KiB/ms), and layer compute time (us) with world MIN for rank-uniform choice.
            world_host_budget, world_bw_kib_ms, world_layer_us = rank_min(
                [int(local_host_budget), int(local_pcie_bw // 1024), int(local_layer_fwd_ms * 1000.0)]
            )
            full_ckpt = (
                checkpointed
                if not moe_only
                else resolve_continuous_policy(
                    world, self.num_layers, budget, seq_scale=seq_scale, allow_moe_only=False
                )[0]
            )
            off_rem, off_cnt, off_pred = resolve_offload_count(
                world,
                self.num_layers,
                full_ckpt,
                budget,
                host_budget_bytes=world_host_budget,
                pcie_bw_bytes_per_ms=float(world_bw_kib_ms) * 1024.0,
                layer_fwd_ms=float(world_layer_us) / 1000.0,
                seq_scale=seq_scale,
            )
            # Upgrade to PCIe TIER_OFFLOAD when it eliminates all recompute (dominating moe-only too) or reduces
            # full-layer recomputation.
            if off_cnt > 0 and (not moe_only or off_rem == 0):
                checkpointed, offload_count, moe_only, predicted = off_rem, off_cnt, False, off_pred

        reject_divergent_settings(
            {"checkpointed": checkpointed, "moe_only": moe_only, "offload_count": offload_count},
            "The automatic continuous checkpointing policy",
            "Set HALO_ADAPTIVE_GC=0 to keep static full gradient checkpointing.",
        )
        self.resolved_policy = (checkpointed, moe_only)
        self.resolved_offload_count = offload_count
        if offload_count > 0:
            _, self._offload_manager = apply_offload_checkpointing_policy(
                model,
                checkpointed,
                offload_count,
                host_budget_bytes=world_host_budget,
                moe_only=moe_only,
            )
        else:
            apply_continuous_checkpointing_policy(model, checkpointed, moe_only=moe_only)
        if is_global_main_process():
            gib = 2**30
            mode_label = (
                f"tier-offload={offload_count}" if offload_count > 0 else ("moe-only" if moe_only else "full-layer")
            )
            logger.info(
                f"Auto-TapeSAC at step {state.global_step}: checkpointing {checkpointed}/{self.num_layers} layers "
                f"({mode_label}, seq_scale={seq_scale:.2f}x), predicted peak {predicted / gib:.2f} GiB vs "
                f"{budget / gib:.2f} GiB budget ({fraction:.0%} ceiling; measured full-GC peak "
                f"{world.peak / gib:.2f} GiB, layer {world.layer_recompute_bytes / gib:.3f} GiB)."
            )


def maybe_build_auto_tapesac_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    existing_callbacks: list | tuple = (),
    max_row_length: int | None = None,
) -> AutoTapeSACCallback | None:
    """COLLECTIVE when eligible. Build :class:`AutoTapeSACCallback` on CUDA EP/CP runs with
    ``gradient_checkpointing=True`` and no explicit plan or ``every_n_layers`` override."""
    if parse_flag(env_str("HALO_ADAPTIVE_GC", "1")) is False:
        return None
    if not torch.cuda.is_available():
        return None
    if training_config is None or not bool(getattr(training_config, "gradient_checkpointing", False)):
        return None
    if any(isinstance(cb, (GradientCheckpointingPlanCallback, AutoTapeSACCallback)) for cb in existing_callbacks):
        return None
    gc_kwargs = getattr(training_config, "gradient_checkpointing_kwargs", None) or {}
    if "every_n_layers" in gc_kwargs or bool(gc_kwargs.get("offload", False)):
        return None
    if not (parallelism_config.has_ep_group or parallelism_config.is_cp_mode or parallelism_config.needs_ep_layers):
        return None
    if (
        parallelism_config.pp_size > 1
        or bool(getattr(training_config, "torch_compile", False))
        or bool(getattr(training_config, "auto_find_batch_size", False))
        or getattr(trainer_cls, "SYNCS_TO_EXTERNAL_GENERATOR", False)
    ):
        return None
    model_config = getattr(model, "config", None)
    if model_config is None or is_looped(model_config) or config_declares_multimodality(model_config):
        return None
    layers = plan_layers(model)
    if not layers:
        return None
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    batch_size = int(getattr(training_config, "per_device_train_batch_size", 1) or 1)
    max_micro_tokens = max_row_length * batch_size if max_row_length is not None and max_row_length > 0 else None
    output_router_logits = bool(getattr(model_config, "output_router_logits", False))
    allow_moe_only = (
        parallelism_config.is_cp_mode
        and parallelism_config.has_ep_group
        and not parallelism_config.fsdp_reshard_after_forward
        and not output_router_logits
        and all(getattr(layer, "mlp", None) is not None for layer in layers)
    )
    # Enforce the strict 2-stream allocator law under DeepEP (where expandable_segments:True is off): extra PCIe
    # offload streams are disabled on EP runs unless explicitly forced via HALO_TAPESAC_OFFLOAD=force.
    offload_env = env_str("HALO_TAPESAC_OFFLOAD", "1").strip().lower()
    allow_offload = offload_env == "force" if parallelism_config.ep_group_size > 1 else tapesac_offload_enabled()
    return AutoTapeSACCallback(
        num_layers=len(layers),
        total_device_bytes=total_device_bytes,
        ep_group_size=parallelism_config.ep_group_size,
        max_micro_tokens=max_micro_tokens,
        allow_moe_only=allow_moe_only,
        allow_offload=allow_offload,
    )
