"""Fences for optimizer updates attached to expert layers."""

from __future__ import annotations

import weakref

import torch


def flush_pipelined_optimizer(opt_ref: weakref.ref) -> None:
    opt = opt_ref()
    if opt is not None:
        opt.flush_pipelined_steps()


def wait_pipelined_expert_module(module: torch.nn.Module) -> None:
    """Fence ``current_stream`` on any in-flight step-boundary pipelined expert AdamW update for ``module``."""
    info = getattr(module, "_halo_pipelined_opt", None)
    if info is None:
        return
    opt_ref, stage_idx = info
    opt = opt_ref()
    if opt is not None:
        opt.wait_pipelined_layer(stage_idx)


def flush_model_pipelined_optimizers(model: torch.nn.Module) -> None:
    """Drain every in-flight step-boundary pipelined expert AdamW update attached to ``model``."""
    refs = getattr(model, "_halo_pipelined_opt_refs", None)
    if not refs:
        return
    for opt_ref in refs:
        flush_pipelined_optimizer(opt_ref)
