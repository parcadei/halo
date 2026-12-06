"""Fused gradient norms and deferred expert gradient scaling for Qwen training."""

import functools
import threading
from typing import Any

import torch
import torch.nn as nn

import halo.trainers.parallelism.grad_clipping as grad_clipping_mod
import halo.trainers.parallelism.grad_sync as grad_sync_mod
from halo.distributed.expert_parallel.moe_layer.layer import flush_coalesced_ep_allreduce
from halo.env import env_flag
from halo.kernels.fused_grad_norm import fused_grad_norm_enabled, fused_grad_norm_sq
from halo.models.introspection.config_access import config_model_types

_FUSED_GRAD_NORM_ATTR = "_halo_qwen3_5_fused_grad_norm"
_DEFER_EXPERT_DIV_ATTR = "_halo_qwen3_5_defer_expert_div"
_grad_norm_tls = threading.local()


def _defer_expert_divide_enabled() -> bool:
    """Opt-out switch for folding single-group EP expert ``grad.div_(world_size)`` into ``AdamWBF16``."""
    return env_flag("HALO_DEFER_EXPERT_DIVIDE", True)


def _is_qwen3_or_qwen3_5_model(model: nn.Module) -> bool:
    model_types = set(config_model_types(getattr(model, "config", None)))
    return "qwen3" in model_types or any(mt.startswith("qwen3_5") for mt in model_types)


def _has_external_pre_optimizer_step_callback(trainer: Any) -> bool:
    """True if a non-Halo TrainerCallback overrides ``on_pre_optimizer_step`` and may inspect expert ``param.grad``."""
    handler = getattr(trainer, "callback_handler", None)
    if handler is None:
        return False
    try:
        from transformers import TrainerCallback  # noqa: PLC0415
    except ImportError:
        return True
    for cb in getattr(handler, "callbacks", ()):
        cls = type(cb)
        if cls.on_pre_optimizer_step is not TrainerCallback.on_pre_optimizer_step and not cls.__module__.startswith(
            "halo."
        ):
            return True
    return False


def _qwen3_5_deferrable_expert_optimizer(
    trainer: Any, ep_cfg: Any, expert_params: list[nn.Parameter], expert_divisor: int
) -> Any | None:
    """Return the underlying ``AdamWBF16`` optimizer when single-group Qwen3/Qwen3.5 EP expert grad division can be
    folded bit-exactly into the optimizer launch and fp32 global norm scaling, else ``None``."""
    if not _defer_expert_divide_enabled():
        return None
    if not getattr(trainer, "_qwen3_5_defer_expert_divide_active", False):
        return None
    if getattr(trainer, "_materializing_optimizer_state", False):
        return None
    if expert_divisor <= 1 or (expert_divisor & (expert_divisor - 1)) != 0:
        return None
    if getattr(ep_cfg, "expert_lora", None) is not None:
        return None
    if not expert_params:
        return None
    top_model_fn = getattr(trainer, "_top_level_model", None)
    top_model = top_model_fn() if callable(top_model_fn) else getattr(trainer, "model", None)
    if top_model is None or not _is_qwen3_or_qwen3_5_model(top_model):
        return None
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if optimizer is None or not hasattr(optimizer, "defer_grad_divisor"):
        return None
    if _has_external_pre_optimizer_step_callback(trainer):
        return None
    for param in expert_params:
        if getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None):
            return None
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not all(id(p) in owned for p in expert_params):
        return None
    return optimizer


def install_qwen_gradients() -> bool:
    """Install fused gradient norms and defer eligible Qwen expert gradient division."""
    changed = False

    if not getattr(grad_clipping_mod.local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, False):
        orig_local_grad_norm_sq = grad_clipping_mod.local_grad_norm_sq

        @functools.wraps(orig_local_grad_norm_sq)
        def _qwen3_5_local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
            res = (
                fused_grad_norm_sq(shards, device=device)
                if fused_grad_norm_enabled()
                else orig_local_grad_norm_sq(shards, device=device)
            )
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] == id(shards):
                return res * pending[1]
            return res

        setattr(_qwen3_5_local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, True)
        grad_clipping_mod.local_grad_norm_sq = _qwen3_5_local_grad_norm_sq
        changed = True

    clip_mixin = getattr(grad_clipping_mod, "GradientClippingMixin", None)
    sync_mixin = getattr(grad_sync_mod, "GradientSyncMixin", None)
    if (
        clip_mixin is not None
        and sync_mixin is not None
        and not getattr(sync_mixin._run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, False)
    ):
        orig_global_norm_clip = clip_mixin._global_norm_clip
        orig_bucket_grad_shards = clip_mixin._bucket_grad_shards
        orig_compute_global_grad_norm = clip_mixin._compute_global_grad_norm
        orig_run_deferred_grad_sweep = sync_mixin._run_deferred_grad_sweep
        require_ep_config = grad_sync_mod.require_ep_config
        claim_optimizer_step = grad_sync_mod.claim_optimizer_step

        @functools.wraps(orig_global_norm_clip)
        def _patched_global_norm_clip(self, path: str, sync, *, defer_to_optimizer: bool):
            def _flush_ar() -> None:
                top_fn = getattr(self, "_top_level_model", None)
                top = top_fn() if callable(top_fn) else getattr(self, "model", None)
                if isinstance(top, nn.Module):
                    flush_coalesced_ep_allreduce(top)

            if not defer_to_optimizer:

                def _wrapped_sync_plain(params: list) -> None:
                    _flush_ar()
                    sync(params)

                return orig_global_norm_clip(self, path, _wrapped_sync_plain, defer_to_optimizer=False)

            def _wrapped_sync(params: list) -> None:
                _flush_ar()
                can_defer = _defer_expert_divide_enabled() and self._grad_scale_deferring_optimizer(params) is not None
                self._qwen3_5_defer_expert_divide_active = can_defer
                try:
                    sync(params)
                finally:
                    self._qwen3_5_defer_expert_divide_active = False

            return orig_global_norm_clip(self, path, _wrapped_sync, defer_to_optimizer=True)

        @functools.wraps(orig_run_deferred_grad_sweep)
        def _patched_run_deferred_grad_sweep(self) -> None:
            if not getattr(self, "_qwen3_5_defer_expert_divide_active", False):
                return orig_run_deferred_grad_sweep(self)
            ep_cfg = require_ep_config(self._ep_config)
            if not ep_cfg.runs_post_backward_sweep or ep_cfg.sweep_reduces_across_replicas:
                return orig_run_deferred_grad_sweep(self)
            expert_params, _, _ = self._classify_deferred_params(ep_cfg)
            expert_divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
            present = [param for param in expert_params if param.grad is not None]
            deferred_opt = _qwen3_5_deferrable_expert_optimizer(self, ep_cfg, present, expert_divisor)
            if deferred_opt is None:
                return orig_run_deferred_grad_sweep(self)
            if not claim_optimizer_step(self, "_deferred_sweep_last_step"):
                raise RuntimeError(
                    f"_run_deferred_grad_sweep ran twice at global_step={self.state.global_step}: the expert "
                    f"SUM/world_size leg is not idempotent — a second pass halves every expert gradient."
                )
            deferred_opt.defer_grad_divisor(present, float(expert_divisor))
            self._qwen3_5_deferred_expert_divisor = (self.state, self.state.global_step, float(expert_divisor))

        @functools.wraps(orig_bucket_grad_shards)
        def _patched_bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
            buckets = orig_bucket_grad_shards(self, params)
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] is None:
                pending[0] = id(buckets["expert"])
            return buckets

        @functools.wraps(orig_compute_global_grad_norm)
        def _patched_compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
            deferred_div = getattr(self, "_qwen3_5_deferred_expert_divisor", None)
            self._qwen3_5_deferred_expert_divisor = None
            state = getattr(self, "state", None)
            if (
                deferred_div is None
                or state is None
                or deferred_div[0] is not state
                or deferred_div[1] != state.global_step
            ):
                return orig_compute_global_grad_norm(self, params)
            inv = 1.0 / deferred_div[2]
            prev = getattr(_grad_norm_tls, "deferred_expert", None)
            _grad_norm_tls.deferred_expert = [None, inv * inv]
            try:
                return orig_compute_global_grad_norm(self, params)
            finally:
                _grad_norm_tls.deferred_expert = prev

        setattr(_patched_global_norm_clip, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_bucket_grad_shards, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_compute_global_grad_norm, _DEFER_EXPERT_DIV_ATTR, True)
        clip_mixin._global_norm_clip = _patched_global_norm_clip
        clip_mixin._bucket_grad_shards = _patched_bucket_grad_shards
        clip_mixin._compute_global_grad_norm = _patched_compute_global_grad_norm
        sync_mixin._run_deferred_grad_sweep = _patched_run_deferred_grad_sweep
        changed = True

    return changed
