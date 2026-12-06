"""Model-side fences and controls for pipelined expert weight updates."""

import weakref

import torch

EXPERT_OPT_PIPELINE_ATTR = "_halo_step_pipelined_expert_opt"
MODEL_OPT_PIPELINE_ATTR = "_halo_model_expert_opt_pipeline"


def wait_pipelined_expert_layer(layer: torch.nn.Module, *, sync_host: bool = False) -> bool:
    """Fence the current stream on Layer ``k``'s pipelined expert AdamW update before MoE reads its weights."""
    entry = getattr(layer, EXPERT_OPT_PIPELINE_ATTR, None)
    if entry is None:
        return False
    opt_ref, layer_idx = entry
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is None:
        return False
    return bool(opt.wait_pipelined_layer(layer_idx, sync_host=sync_host))


def flush_model_expert_pipeline(model: torch.nn.Module, *, sync_host: bool = False) -> int:
    """Synchronize all pending pipelined expert AdamW updates attached to ``model`` (0-cost no-op if idle)."""
    opt_ref = getattr(model, MODEL_OPT_PIPELINE_ATTR, None)
    if opt_ref is None:
        return 0
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is None:
        return 0
    return int(opt.flush_pipelined_steps(sync_host=sync_host))


def set_model_expert_pipeline_enabled(model: torch.nn.Module, enabled: bool) -> None:
    """Toggle step-boundary pipelining on the optimizer attached to ``model`` (e.g. off for >8K-token runs)."""
    opt_ref = getattr(model, MODEL_OPT_PIPELINE_ATTR, None)
    if opt_ref is None:
        return
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is not None:
        opt._pipeline_step_allowed = bool(enabled)
