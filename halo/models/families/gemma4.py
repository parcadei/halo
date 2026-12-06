"""Toolkit patches for Gemma 4: fused decoder-layer fork/merge norms, fused attention QKV + Q/K/V-norm+RoPE,
4/4 dense-MLP split-sandwich DeepEP overlap (zero 3rd side stream), valid-token compacted softcapped linear
cross-entropy, and rank-local warm-up."""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.fused_grad_norm import fused_grad_norm_enabled, fused_grad_norm_sq, warm_fused_grad_norm_kernels
from halo.kernels.gemma4_ops import (
    FUSED_GEMMA4_DTYPES,
    gemma4_post_attn_fork_norm,
    gemma4_post_ffn_merge_norm_scale,
    gemma4_qk_norm_rope,
    gemma4_router_topk_softmax_scale,
    warm_gemma4_op_kernels,
)
from halo.kernels.gemma4_sonic_moe import (
    SONIC_MOE_DTYPES,
    gemma4_fused_dense_mlp,
    gemma4_parallel_ffn_forward,
    gemma4_sonic_ep_moe_forward,
    is_gelu_tanh_activation,
    sonic_moe_enabled,
    warm_gemma4_sonic_moe_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.sm90_fp8 import try_sm90_rowwise_fp8_geglu_mlp
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    fused_softcap_linear_cross_entropy,
    warm_softcap_cross_entropy_kernels,
)
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, prefers_fa3_bshd_sliding
from halo.models.cuda_graph_blocks import (
    active_static_graph_runner,
    get_or_create_static_graph_runner,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.tape_sac import (
    TAPE_SAC_TIER_ATTR,
    TIER_0,
    TIER_1,
    TIER_2,
    tape_sac_layer_context,
    tape_sac_step_context,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

try:
    from halo.optimizers.adamw_bf16 import (
        flush_model_expert_pipeline,
        set_model_expert_pipeline_enabled,
        wait_pipelined_expert_layer,
    )
except ImportError:

    def flush_model_expert_pipeline(_model: nn.Module, *, sync_host: bool = False) -> int:
        return 0

    def set_model_expert_pipeline_enabled(_model: nn.Module, _enabled: bool) -> None:
        return None

    def wait_pipelined_expert_layer(_layer: nn.Module, *, sync_host: bool = False) -> bool:
        return False


try:
    import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
except ImportError:
    gemma4_modeling = None

logger = logging.getLogger(__name__)

# Run-scoped stamp written by Liger dispatch on model.config; absent when use_liger_kernel=False.
_LIGER_APPLIED_CONFIG_ATTR = "_halo_liger_applied_config"
_FUSED_HEAD_ATTR = "_halo_gemma4_fused_head"
_FUSED_LAYER_ATTR = "_halo_gemma4_fused_layer"
_FUSED_ATTN_ATTR = "_halo_gemma4_fused_attn"
_FUSED_GRAD_NORM_ATTR = "_halo_gemma4_fused_grad_norm"
_DEFER_EXPERT_DIV_ATTR = "_halo_gemma4_defer_expert_div"
_DEFAULT_VOCAB_SIZE = 262144
_DEFAULT_HIDDEN_SIZE = 2816
_DEFAULT_HEAD_DIMS = (256, 512)

_grad_norm_tls = threading.local()


def _defer_expert_divide_enabled() -> bool:
    """Opt-out switch for folding power-of-two single-group EP expert grad division into AdamWBF16."""
    return env_flag("HALO_DEFER_EXPERT_DIVIDE", True)


class _ValidCountSlot:
    """One pinned 8-byte int64 staging slot + completion event for zero-stall async valid-token readback."""

    __slots__ = ("host_count", "ready", "recorded")

    def __init__(self) -> None:
        self.host_count = torch.empty((), dtype=torch.int64, pin_memory=True)
        self.ready = torch.cuda.Event()
        self.recorded = False


class _ValidCountRing:
    """Per-device ring of 4 pinned scalar slots so pre-backbone D2H count copies never stall the step boundary."""

    _SLOTS = 4

    def __init__(self) -> None:
        self._slots = [_ValidCountSlot() for _ in range(self._SLOTS)]
        self._next = 0

    def acquire(self) -> _ValidCountSlot:
        # Scan all bounded slots starting at _next for an already-completed slot before synchronizing.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._next + offset) % n_slots
            slot = self._slots[idx]
            if not slot.recorded or slot.ready.query():
                self._next = (idx + 1) % n_slots
                return slot
        slot = self._slots[self._next]
        self._next = (self._next + 1) % n_slots
        if slot.recorded and not slot.ready.query():
            slot.ready.synchronize()
        return slot


_valid_count_rings: dict[int, _ValidCountRing] = {}


def _valid_count_ring_for(device: torch.device) -> _ValidCountRing:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ring = _valid_count_rings.get(idx)
    if ring is None:
        ring = _ValidCountRing()
        _valid_count_rings[idx] = ring
    return ring


class _PendingValidCompaction:
    """Deferred valid-token compaction: queues an 8-byte async D2H count before ``self.model(...)`` and resolves it
    afterward via ``torch.nonzero_static`` with zero pre-backbone ``cudaStreamSynchronize`` stall."""

    __slots__ = ("valid_mask", "total_rows", "slot")

    def __init__(self, valid_mask: torch.Tensor, total_rows: int, slot: _ValidCountSlot) -> None:
        self.valid_mask = valid_mask
        self.total_rows = total_rows
        self.slot = slot

    def resolve(self) -> torch.Tensor | None:
        if self.slot.recorded and not self.slot.ready.query():
            self.slot.ready.synchronize()
        num_valid = int(self.slot.host_count.item())
        if num_valid >= self.total_rows:
            return None
        if num_valid <= 0:
            return torch.empty((0,), dtype=torch.long, device=self.valid_mask.device)
        return torch.nonzero_static(self.valid_mask, size=num_valid).squeeze(-1)


_CONDITIONAL_GEN_FORWARD_PARAMS = (
    "self",
    "input_ids",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "attention_mask",
    "input_features_mask",
    "position_ids",
    "image_position_ids",
    "video_position_ids",
    "num_frames_per_video",
    "cache",
    "mm_token_type_ids",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "per_layer_inputs",
    "mm_encoder_outputs",
    "kwargs",
)

_CAUSAL_LM_FORWARD_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "per_layer_inputs",
    "kwargs",
)

_DECODER_LAYER_FORWARD_PARAMS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)

_TEXT_ATTN_FORWARD_PARAMS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "shared_kv_states",
    "cache",
    "kwargs",
)

_LOSS_ONLY_KWARGS = ("num_items_in_batch", "skip_logits", "return_token_accuracy", "use_token_scaling", "return_dict")


def _has_no_hooks(module: nn.Module) -> bool:
    return (
        not module._forward_pre_hooks
        and not module._forward_hooks
        and not module._backward_pre_hooks
        and not module._backward_hooks
    )


def _is_plain_gemma4_rms_norm(module: nn.Module | None, *, with_scale: bool) -> bool:
    if module is None or gemma4_modeling is None:
        return False
    rms_cls = getattr(gemma4_modeling, "Gemma4RMSNorm", None)
    if rms_cls is not None and not isinstance(module, rms_cls):
        return False
    if getattr(module, "with_scale", True) is not with_scale or not _has_no_hooks(module):
        return False
    if not hasattr(module, "eps"):
        return False
    if with_scale:
        weight = getattr(module, "weight", None)
        if weight is None or hasattr(weight, "to_local"):
            return False
    return True


def _apply_plain_gemma4_rms_norm(norm: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Call native ``F.rms_norm`` directly on plain Gemma 4 scaled RMSNorm modules, bypassing Python module dispatch
    and matching ``native_rms_norm_forward`` (Gemma fp32 normalize + fp32 weight multiply, zero offset)."""
    if _is_plain_gemma4_rms_norm(norm, with_scale=True) and "forward" not in norm.__dict__:
        weight = norm.weight
        shape = (hidden_states.shape[-1],)
        if weight.dtype == hidden_states.dtype:
            return F.rms_norm(hidden_states, shape, weight, norm.eps)
        return F.rms_norm(hidden_states.float(), shape, weight.float(), norm.eps).type_as(hidden_states)
    return norm(hidden_states)


def _is_sonic_ep_moe_eligible(experts: nn.Module | None, hidden_states: torch.Tensor) -> bool:
    """Check whether ``experts`` is a plain bf16 grouped-GEMM ``EPGemma4MoELayer`` eligible for SonicMoE exact-adjoint
    compute and async DeepEP overlap (no LoRA, no lowp, no ETP, no routing capture/replay, no GC recompute scope)."""
    if (
        not sonic_moe_enabled()
        or experts is None
        or hidden_states.dtype not in SONIC_MOE_DTYPES
        or "forward" in experts.__dict__
        or not _has_no_hooks(experts)
        or not getattr(experts, "_use_grouped_mm", False)
        or getattr(experts, "_lowp", None) is not None
        or bool(getattr(experts, "_expert_lora_attrs", ()))
        or getattr(experts, "expert_tp_size", 1) != 1
        or bool(getattr(experts, "_capture_routing", False))
        or getattr(experts, "_forced_topk_indices", None) is not None
        or getattr(experts, "dispatcher", None) is None
    ):
        return False
    if active_recompute_scope() is not None:
        return False
    if getattr(experts, "training", False) and getattr(experts, "ep_size", 1) > 1 and in_backward_pass():
        return False
    num_local = getattr(experts, "experts_per_rank", None)
    gate_up = getattr(experts, "gate_up_proj", None)
    down = getattr(experts, "down_proj", None)
    if (
        not isinstance(num_local, int)
        or num_local <= 0
        or not isinstance(gate_up, torch.Tensor)
        or not isinstance(down, torch.Tensor)
        or gate_up.ndim != 3
        or down.ndim != 3
        or gate_up.dtype != hidden_states.dtype
        or down.dtype != hidden_states.dtype
        or hasattr(gate_up, "to_local")
        or hasattr(down, "to_local")
        or gate_up.shape[0] != num_local
        or down.shape[0] != num_local
        or gate_up.shape[1] != hidden_states.shape[-1]
        or down.shape[2] != hidden_states.shape[-1]
        or gate_up.shape[2] != 2 * down.shape[1]
    ):
        return False
    is_gelu = getattr(experts, "_halo_sonic_gelu_tanh", None)
    if is_gelu is None:
        is_gelu = is_gelu_tanh_activation(getattr(experts, "act_fn", None))
        experts._halo_sonic_gelu_tanh = is_gelu
    return bool(is_gelu)


def _is_fused_fork_eligible(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    if (
        not getattr(layer, "enable_moe_block", False)
        or hidden_states.dtype not in FUSED_GEMMA4_DTYPES
        or not _is_plain_gemma4_rms_norm(getattr(layer, "post_attention_layernorm", None), with_scale=True)
        or not _is_plain_gemma4_rms_norm(getattr(layer, "pre_feedforward_layernorm", None), with_scale=True)
        or not _is_plain_gemma4_rms_norm(getattr(layer, "pre_feedforward_layernorm_2", None), with_scale=True)
    ):
        return False
    router = getattr(layer, "router", None)
    router_cls = getattr(gemma4_modeling, "Gemma4TextRouter", None) if gemma4_modeling is not None else None
    if (
        router is None
        or (router_cls is not None and type(router) is not router_cls)
        or "forward" in router.__dict__
        or not _has_no_hooks(router)
        or not _is_plain_gemma4_rms_norm(getattr(router, "norm", None), with_scale=False)
    ):
        return False
    scale = getattr(router, "scale", None)
    per_expert_scale = getattr(router, "per_expert_scale", None)
    if (
        scale is None
        or per_expert_scale is None
        or hasattr(scale, "to_local")
        or hasattr(per_expert_scale, "to_local")
        or scale.dtype != hidden_states.dtype
    ):
        return False
    return layer.pre_feedforward_layernorm.eps == layer.pre_feedforward_layernorm_2.eps == router.norm.eps


def _is_fused_merge_eligible(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    if (
        not getattr(layer, "enable_moe_block", False)
        or bool(getattr(layer, "hidden_size_per_layer_input", 0))
        or hidden_states.dtype not in FUSED_GEMMA4_DTYPES
        or not _is_plain_gemma4_rms_norm(getattr(layer, "post_feedforward_layernorm_1", None), with_scale=True)
        or not _is_plain_gemma4_rms_norm(getattr(layer, "post_feedforward_layernorm_2", None), with_scale=True)
        or not _is_plain_gemma4_rms_norm(getattr(layer, "post_feedforward_layernorm", None), with_scale=True)
    ):
        return False
    layer_scalar = getattr(layer, "layer_scalar", None)
    return layer_scalar is not None and not hasattr(layer_scalar, "to_local") and layer_scalar.numel() == 1


def _is_plain_no_bias_linear(module: nn.Module | None, dtype: torch.dtype) -> bool:
    if (
        type(module) is not nn.Linear
        or "forward" in module.__dict__
        or module.bias is not None
        or not _has_no_hooks(module)
    ):
        return False
    weight = getattr(module, "weight", None)
    return isinstance(weight, torch.Tensor) and not hasattr(weight, "to_local") and weight.dtype == dtype


def _is_plain_gemma4_mlp(mlp: nn.Module | None, hidden_states: torch.Tensor) -> bool:
    """Check whether ``mlp`` is a plain bias-free GeGLU-tanh Gemma4 dense MLP (no hooks, no LoRA, no DTensor,
    no per-MLP FSDP unshard wrapper)."""
    if (
        mlp is None
        or hidden_states.dtype not in FUSED_GEMMA4_DTYPES
        or "forward" in mlp.__dict__
        or hasattr(mlp, "unshard")
        or not _has_no_hooks(mlp)
    ):
        return False
    dtype = hidden_states.dtype
    if not (
        _is_plain_no_bias_linear(getattr(mlp, "gate_proj", None), dtype)
        and _is_plain_no_bias_linear(getattr(mlp, "up_proj", None), dtype)
        and _is_plain_no_bias_linear(getattr(mlp, "down_proj", None), dtype)
    ):
        return False
    is_gelu = getattr(mlp, "_halo_fused_gelu_tanh", None)
    if is_gelu is None:
        is_gelu = is_gelu_tanh_activation(getattr(mlp, "act_fn", None))
        mlp._halo_fused_gelu_tanh = is_gelu
    return bool(is_gelu)


def _is_fused_qkv_eligible(attn: nn.Module, hidden_states: torch.Tensor, *, k_eq_v: bool) -> bool:
    """Check whether ``q_proj``, ``k_proj``, and optional ``v_proj`` are plain bias-free linears matching dtype."""
    dtype = hidden_states.dtype
    if not (
        _is_plain_no_bias_linear(getattr(attn, "q_proj", None), dtype)
        and _is_plain_no_bias_linear(getattr(attn, "k_proj", None), dtype)
    ):
        return False
    return k_eq_v or _is_plain_no_bias_linear(getattr(attn, "v_proj", None), dtype)


class _FusedQKVLinearFunction(torch.autograd.Function):
    """Single-node autograd projection for shared-input ``(Q, K[, V])`` linear layers.

    Saves ``hidden_states`` once instead of 3x, eliminates 2 Python autograd nodes per layer, and accumulates
    ``d_x = dQ @ W_q + dK @ W_k + dV @ W_v`` in-place via ``torch.addmm_`` with zero weight-concat copies.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1]).contiguous()
        q = torch.mm(x_flat, w_q.T).view(*orig_shape[:-1], w_q.shape[0])
        k = torch.mm(x_flat, w_k.T).view(*orig_shape[:-1], w_k.shape[0])
        v = torch.mm(x_flat, w_v.T).view(*orig_shape[:-1], w_v.shape[0]) if w_v is not None else None
        ctx.save_for_backward(x_flat, w_q, w_k, w_v)
        ctx.orig_shape = orig_shape
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor | None, dk: torch.Tensor | None, dv: torch.Tensor | None):
        x_flat, w_q, w_k, w_v = ctx.saved_tensors
        needs_x, needs_wq, needs_wk, needs_wv = ctx.needs_input_grad
        dq_f = dq.reshape(-1, w_q.shape[0]).contiguous() if dq is not None else None
        dk_f = dk.reshape(-1, w_k.shape[0]).contiguous() if dk is not None else None
        dv_f = dv.reshape(-1, w_v.shape[0]).contiguous() if (w_v is not None and dv is not None) else None

        d_x = None
        if needs_x:
            if dq_f is not None:
                d_x = torch.mm(dq_f, w_q)
            if dk_f is not None:
                if d_x is None:
                    d_x = torch.mm(dk_f, w_k)
                else:
                    d_x.addmm_(dk_f, w_k)
            if dv_f is not None and w_v is not None:
                if d_x is None:
                    d_x = torch.mm(dv_f, w_v)
                else:
                    d_x.addmm_(dv_f, w_v)
            if d_x is None:
                d_x = torch.zeros_like(x_flat)
            d_x = d_x.view(ctx.orig_shape)

        d_wq = torch.mm(dq_f.T, x_flat) if (needs_wq and dq_f is not None) else None
        d_wk = torch.mm(dk_f.T, x_flat) if (needs_wk and dk_f is not None) else None
        d_wv = torch.mm(dv_f.T, x_flat) if (needs_wv and dv_f is not None) else None
        return d_x, d_wq, d_wk, d_wv


def _is_fused_qk_rope_eligible(attn: nn.Module, hidden_states: torch.Tensor) -> bool:
    if (
        hidden_states.dtype not in FUSED_GEMMA4_DTYPES
        or attn.head_dim % 2 != 0
        or not _is_plain_gemma4_rms_norm(getattr(attn, "q_norm", None), with_scale=True)
    ):
        return False
    if getattr(attn, "is_kv_shared_layer", False):
        return True
    if not _is_plain_gemma4_rms_norm(getattr(attn, "k_norm", None), with_scale=True):
        return False
    if not _is_plain_gemma4_rms_norm(getattr(attn, "v_norm", None), with_scale=False):
        return False
    return not (attn.v_proj is None and attn.k_norm.eps != attn.v_norm.eps)


def _uses_fused_softcap_ce(
    model: nn.Module,
    *,
    labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    use_cache: bool | None,
    cache,
    kwargs: dict,
) -> bool:
    config = getattr(model, "config", None)
    applied = getattr(config, _LIGER_APPLIED_CONFIG_ATTR, None)
    if (
        not isinstance(applied, dict)
        or not (applied.get("cross_entropy") or applied.get("fused_linear_cross_entropy"))
        or not model.training
        or not torch.is_grad_enabled()
        or labels is None
        or kwargs.get("shift_labels") is not None
        or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
        or bool(use_cache)
        or cache is not None
        or kwargs.get("skip_logits") is False
        or bool(kwargs.get("use_token_scaling"))
        or hasattr(model, "_loss_function")
    ):
        return False
    config_return_dict = getattr(config, "return_dict", True)
    passed_return_dict = kwargs.get("return_dict")
    effective_return_dict = config_return_dict if passed_return_dict is None else bool(passed_return_dict)
    if not effective_return_dict:
        return False
    head = getattr(model, "lm_head", None)
    if (
        type(head) is not nn.Linear
        or "forward" in head.__dict__
        or head.bias is not None
        or hasattr(head.weight, "to_local")
        or not _has_no_hooks(head)
    ):
        return False
    if head.weight.dtype not in FUSED_CE_DTYPES:
        return False
    dev_type = head.weight.device.type
    return not (
        dev_type in ("cuda", "cpu")
        and torch.is_autocast_enabled(dev_type)
        and torch.get_autocast_dtype(dev_type) not in FUSED_CE_DTYPES
    )


def _prepare_valid_token_indices(
    labels: torch.Tensor, vocab_size: int
) -> torch.Tensor | _PendingValidCompaction | None:
    """Pre-backbone compaction handle for valid shifted labels; ``None`` when all rows are valid or ineligible.
    On CUDA, queues an 8-byte async D2H valid count before the backbone (never blocking on the previous step's
    optimizer kernel) and resolves via ``torch.nonzero_static`` after the backbone completes."""
    if torch.compiler.is_compiling() or labels.device.type == "meta" or labels.ndim != 2 or labels.shape[1] <= 1:
        return None
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = (shift_labels != LABEL_IGNORE_INDEX) & (shift_labels >= 0) & (shift_labels < vocab_size)
    if labels.is_cuda and torch.cuda.is_available() and hasattr(torch, "nonzero_static"):
        slot = _valid_count_ring_for(labels.device).acquire()
        valid_count = valid_mask.sum(dtype=torch.int64)
        slot.host_count.copy_(valid_count, non_blocking=True)
        slot.ready.record(torch.cuda.current_stream(labels.device))
        slot.recorded = True
        return _PendingValidCompaction(valid_mask, shift_labels.numel(), slot)
    valid_idx = torch.nonzero(valid_mask, as_tuple=True)[0]
    if valid_idx.numel() == shift_labels.numel():
        return None
    return valid_idx


def _score_hidden_or_fallback(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    num_items_in_batch,
    loss_kwargs: dict,
    *,
    valid_idx: torch.Tensor | _PendingValidCompaction | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(loss, logits, token_accuracy)`` from fused chunked CE or an in-frame unfused fallback if the
    backbone returned unexpected sequence length or dtype."""
    softcap = get_config_field(model.config, "final_logit_softcapping")
    if hidden_states.shape[:2] == labels.shape[:2] and hidden_states.dtype in FUSED_CE_DTYPES:
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        resolved_idx = valid_idx.resolve() if isinstance(valid_idx, _PendingValidCompaction) else valid_idx
        if resolved_idx is not None:
            idx = (
                resolved_idx.to(device=shift_hidden.device)
                if resolved_idx.device != shift_hidden.device
                else resolved_idx
            )
            shift_hidden = shift_hidden.index_select(0, idx)
            shift_labels = shift_labels.index_select(0, idx)
        loss, token_accuracy = fused_softcap_linear_cross_entropy(
            shift_hidden,
            model.lm_head.weight,
            shift_labels,
            softcap=softcap,
            ignore_index=LABEL_IGNORE_INDEX,
            num_items_in_batch=num_items_in_batch,
        )
        return loss, None, token_accuracy
    logits = model.lm_head(hidden_states)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    vocab_size = get_config_field(model.config, "vocab_size", logits.shape[-1])
    loss = model.loss_function(logits, labels, vocab_size, **loss_kwargs)
    return loss, logits, None


_PIPELINE_FLUSH_MAX_TOKENS = 8192


def _prepare_expert_pipeline_for_forward(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
) -> None:
    """Drain any pending step-pipelined expert updates before eval/no_grad or tight long-context (>8K) steps,
    and disable ``opt_stream`` deferral for >8K-token runs so their CachingAllocator pool stays unified."""
    if not (model.training and torch.is_grad_enabled()):
        flush_model_expert_pipeline(model, sync_host=False)
        return
    ref = inputs_embeds if isinstance(inputs_embeds, torch.Tensor) else input_ids
    if (
        isinstance(ref, torch.Tensor)
        and ref.ndim >= 2
        and int(ref.shape[0]) * int(ref.shape[1]) > _PIPELINE_FLUSH_MAX_TOKENS
    ):
        set_model_expert_pipeline_enabled(model, False)
        flush_model_expert_pipeline(model, sync_host=False)
    else:
        set_model_expert_pipeline_enabled(model, True)


def _static_graph_step_context(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    cache: Any,
    use_cache: bool | None,
):
    """Enter per-step StaticBlockGraphRunner scope when training on CUDA with all layers at TIER_0 and no KV cache."""
    if not (model.training and torch.is_grad_enabled()) or bool(use_cache) or cache is not None:
        return contextlib.nullcontext(None)
    ref_tensor = inputs_embeds if isinstance(inputs_embeds, torch.Tensor) else input_ids
    if not isinstance(ref_tensor, torch.Tensor) or ref_tensor.ndim < 2 or not ref_tensor.is_cuda:
        return contextlib.nullcontext(None)
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    if not layers:
        return contextlib.nullcontext(None)
    all_tier_0 = all(
        not bool(getattr(layer, "gradient_checkpointing", False))
        and getattr(layer, TAPE_SAC_TIER_ATTR, TIER_0) == TIER_0
        for layer in layers
    )
    if not all_tier_0:
        return contextlib.nullcontext(None)
    runner = get_or_create_static_graph_runner(model)
    if runner.will_capture_next_step:
        # Ensure opt_stream is completely quiescent during the one-shot Step-2 CUDA Graph capture step.
        flush_model_expert_pipeline(model, sync_host=True)
    return runner.step_scope(
        layers,
        batch_size=int(ref_tensor.shape[0]),
        seq_len=int(ref_tensor.shape[1]),
        device=ref_tensor.device,
        all_tier_0=all_tier_0,
    )


def _patch_conditional_generation(cls: type) -> bool:
    if getattr(cls.forward, _FUSED_HEAD_ATTR, False):
        return False
    verify_upstream_parameters(cls.forward, _CONDITIONAL_GEN_FORWARD_PARAMS, "apply_gemma4_patches")
    original_forward = cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        _prepare_expert_pipeline_for_forward(self, input_ids=input_ids, inputs_embeds=inputs_embeds)
        with (
            tape_sac_step_context(self, input_ids=input_ids, inputs_embeds=inputs_embeds),
            _static_graph_step_context(
                self, input_ids=input_ids, inputs_embeds=inputs_embeds, cache=cache, use_cache=use_cache
            ) as graph_runner,
        ):
            if not _uses_fused_softcap_ce(
                self, labels=labels, logits_to_keep=logits_to_keep, use_cache=use_cache, cache=cache, kwargs=kwargs
            ):
                out = original_forward(
                    self,
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    input_features=input_features,
                    attention_mask=attention_mask,
                    input_features_mask=input_features_mask,
                    position_ids=position_ids,
                    image_position_ids=image_position_ids,
                    video_position_ids=video_position_ids,
                    num_frames_per_video=num_frames_per_video,
                    cache=cache,
                    mm_token_type_ids=mm_token_type_ids,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    per_layer_inputs=per_layer_inputs,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **kwargs,
                )
                if graph_runner is not None:
                    graph_runner.track_step_output(getattr(out, "loss", None) or getattr(out, "logits", None))
                return out

            # Compute valid-token compaction indices before the backbone runs to avoid draining the stream afterwards.
            valid_idx = _prepare_valid_token_indices(labels, self.lm_head.out_features)
            num_items_in_batch = kwargs.get("num_items_in_batch")
            model_kwargs = {k: v for k, v in kwargs.items() if k not in _LOSS_ONLY_KWARGS}
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                per_layer_inputs=per_layer_inputs,
                labels=labels,
                use_cache=use_cache,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                mm_encoder_outputs=mm_encoder_outputs,
                logits_to_keep=logits_to_keep,
                return_dict=True,
                **model_kwargs,
            )
            loss, logits, token_accuracy = _score_hidden_or_fallback(
                self, outputs.last_hidden_state, labels, num_items_in_batch, kwargs, valid_idx=valid_idx
            )
            if graph_runner is not None:
                graph_runner.track_step_output(loss if loss is not None else outputs.last_hidden_state)
            out = gemma4_modeling.Gemma4CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=getattr(outputs, "cache", None),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
                image_outputs=getattr(outputs, "image_outputs", None),
                shared_kv_states=getattr(outputs, "shared_kv_states", None),
                router_logits=getattr(outputs, "router_logits", None),
            )
            if token_accuracy is not None:
                object.__setattr__(out, "token_accuracy", token_accuracy)
            return out

    setattr(forward, _FUSED_HEAD_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _patch_causal_lm(cls: type) -> bool:
    if getattr(cls.forward, _FUSED_HEAD_ATTR, False):
        return False
    verify_upstream_parameters(cls.forward, _CAUSAL_LM_FORWARD_PARAMS, "apply_gemma4_patches")
    original_forward = cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs=None,
        **kwargs,
    ):
        _prepare_expert_pipeline_for_forward(self, input_ids=input_ids, inputs_embeds=inputs_embeds)
        with (
            tape_sac_step_context(self, input_ids=input_ids, inputs_embeds=inputs_embeds),
            _static_graph_step_context(
                self, input_ids=input_ids, inputs_embeds=inputs_embeds, cache=cache, use_cache=use_cache
            ) as graph_runner,
        ):
            if not _uses_fused_softcap_ce(
                self, labels=labels, logits_to_keep=logits_to_keep, use_cache=use_cache, cache=cache, kwargs=kwargs
            ):
                out = original_forward(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    per_layer_inputs=per_layer_inputs,
                    **kwargs,
                )
                if graph_runner is not None:
                    graph_runner.track_step_output(getattr(out, "loss", None) or getattr(out, "logits", None))
                return out

            valid_idx = _prepare_valid_token_indices(labels, self.lm_head.out_features)
            num_items_in_batch = kwargs.get("num_items_in_batch")
            model_kwargs = {k: v for k, v in kwargs.items() if k not in _LOSS_ONLY_KWARGS}
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                per_layer_inputs=per_layer_inputs,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                return_dict=True,
                **model_kwargs,
            )
            loss, logits, token_accuracy = _score_hidden_or_fallback(
                self, outputs.last_hidden_state, labels, num_items_in_batch, kwargs, valid_idx=valid_idx
            )
            if graph_runner is not None:
                graph_runner.track_step_output(loss if loss is not None else outputs.last_hidden_state)
            out = gemma4_modeling.Gemma4CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=getattr(outputs, "cache", None),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
                shared_kv_states=getattr(outputs, "shared_kv_states", None),
                router_logits=getattr(outputs, "router_logits", None),
            )
            if token_accuracy is not None:
                object.__setattr__(out, "token_accuracy", token_accuracy)
            return out

    setattr(forward, _FUSED_HEAD_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _patch_decoder_layer(cls: type) -> bool:
    if getattr(cls.forward, _FUSED_LAYER_ATTR, False):
        return False
    verify_upstream_parameters(cls.forward, _DECODER_LAYER_FORWARD_PARAMS, "apply_gemma4_patches")
    original_forward = cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not getattr(self, "enable_moe_block", False):
            wait_pipelined_expert_layer(self)
            return original_forward(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        with tape_sac_layer_context(self):
            residual = hidden_states
            attn_in = _apply_plain_gemma4_rms_norm(self.input_layernorm, hidden_states)
            attn_out, _ = self.self_attn(
                hidden_states=attn_in,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

            use_fused_fork = residual.dtype == attn_out.dtype and _is_fused_fork_eligible(self, attn_out)
            graph_runner = active_static_graph_runner()
            layer_idx = graph_runner.layer_index(self) if graph_runner is not None else None
            precomputed_moe: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if (
                use_fused_fork
                and graph_runner is not None
                and layer_idx is not None
                and _is_plain_no_bias_linear(getattr(self.router, "proj", None), residual.dtype)
            ):
                eps_post_attn = self.post_attention_layernorm.eps
                eps_mid = self.pre_feedforward_layernorm.eps
                root_size = self.router.scalar_root_size
                top_k_experts = self.router.config.top_k_experts

                def _slot_b_fn(
                    res_in: torch.Tensor,
                    att_in: torch.Tensor,
                    w_post: torch.Tensor,
                    w_ffn1: torch.Tensor,
                    w_ffn2: torch.Tensor,
                    w_rscale: torch.Tensor,
                    w_rproj: torch.Tensor,
                    w_pes: torch.Tensor,
                ):
                    rm, f1, f2, rin = gemma4_post_attn_fork_norm(
                        res_in,
                        att_in,
                        w_post,
                        w_ffn1,
                        w_ffn2,
                        w_rscale,
                        scalar_root_size=root_size,
                        eps_post_attn=eps_post_attn,
                        eps_mid=eps_mid,
                    )
                    scores = F.linear(rin.view(-1, rin.shape[-1]), w_rproj)
                    tk_w, tk_idx = gemma4_router_topk_softmax_scale(scores, w_pes, top_k=top_k_experts)
                    return rm, f1, f2, tk_w, tk_idx

                res_mid, ffn1_in, ffn2_in, top_k_weights, top_k_index = graph_runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_b",
                    fn=_slot_b_fn,
                    user_inputs=(residual, attn_out),
                    live_params=(
                        self.post_attention_layernorm.weight,
                        self.pre_feedforward_layernorm.weight,
                        self.pre_feedforward_layernorm_2.weight,
                        self.router.scale,
                        self.router.proj.weight,
                        self.router.per_expert_scale,
                    ),
                    submodules=(
                        self.post_attention_layernorm,
                        self.pre_feedforward_layernorm,
                        self.pre_feedforward_layernorm_2,
                        self.router,
                        self.router.proj,
                    ),
                    single_output=False,
                )
                router_in = None
                precomputed_moe = (ffn2_in.view(-1, ffn2_in.shape[-1]), top_k_index, top_k_weights)
            elif use_fused_fork:
                res_mid, ffn1_in, ffn2_in, router_in = gemma4_post_attn_fork_norm(
                    residual,
                    attn_out,
                    self.post_attention_layernorm.weight,
                    self.pre_feedforward_layernorm.weight,
                    self.pre_feedforward_layernorm_2.weight,
                    self.router.scale,
                    scalar_root_size=self.router.scalar_root_size,
                    eps_post_attn=self.post_attention_layernorm.eps,
                    eps_mid=self.pre_feedforward_layernorm.eps,
                )
            else:
                res_mid = residual + self.post_attention_layernorm(attn_out)
                ffn1_in = self.pre_feedforward_layernorm(res_mid)
                ffn2_in = None
                router_in = None

            def _prepare_moe_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                if precomputed_moe is not None:
                    return precomputed_moe
                if use_fused_fork and router_in is not None and ffn2_in is not None:
                    router_flat = router_in.view(-1, router_in.shape[-1])
                    expert_scores = self.router.proj(router_flat)
                    tk_w, tk_idx = gemma4_router_topk_softmax_scale(
                        expert_scores,
                        self.router.per_expert_scale,
                        top_k=self.router.config.top_k_experts,
                    )
                    experts_in = ffn2_in.view(-1, ffn2_in.shape[-1])
                else:
                    flat = res_mid.reshape(-1, res_mid.shape[-1])
                    _, tk_w, tk_idx = self.router(flat)
                    experts_in = self.pre_feedforward_layernorm_2(flat)
                return experts_in, tk_idx, tk_w

            sac_tier = getattr(self, TAPE_SAC_TIER_ATTR, TIER_0)
            plain_mlp = _is_plain_gemma4_mlp(getattr(self, "mlp", None), res_mid)
            raw_layer_idx = getattr(self, "layer_idx", None)
            mlp_layer_idx = raw_layer_idx if isinstance(raw_layer_idx, int) else layer_idx
            mlp_num_layers = get_config_field(getattr(self, "config", None), "num_hidden_layers")

            def _run_mlp(inp: torch.Tensor) -> torch.Tensor:
                if sac_tier == TIER_1 and torch.is_grad_enabled() and inp.requires_grad:
                    return torch.utils.checkpoint.checkpoint(self.mlp, inp, use_reentrant=False)
                if plain_mlp:
                    fp8_out = try_sm90_rowwise_fp8_geglu_mlp(
                        self.mlp.gate_proj,
                        self.mlp.up_proj,
                        self.mlp.down_proj,
                        inp,
                        layer_idx=mlp_layer_idx,
                        num_layers=mlp_num_layers,
                    )
                    if fp8_out is not None:
                        return fp8_out
                    return gemma4_fused_dense_mlp(
                        inp, self.mlp.gate_proj.weight, self.mlp.up_proj.weight, self.mlp.down_proj.weight
                    )
                return self.mlp(inp)

            if (
                sac_tier == TIER_2
                and torch.is_grad_enabled()
                and hasattr(self, "_gradient_checkpointing_func")
                and res_mid.requires_grad
            ):
                # TapeSAC Tier-2: keep attention + dense MLP uncheckpointed while checkpointing ONLY the routed MoE
                # sub-block through the layer's already-scoped checkpoint function (preserving RecomputeScope).
                mlp_out = _run_mlp(ffn1_in)
                experts_in, top_k_index, top_k_weights = _prepare_moe_inputs()

                def _moe_subblock(inp: torch.Tensor, w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                    wait_pipelined_expert_layer(self)
                    return self.experts(inp, idx, w).reshape(res_mid.shape)

                moe_out = self._gradient_checkpointing_func(_moe_subblock, experts_in, top_k_weights, top_k_index)
            elif _is_sonic_ep_moe_eligible(getattr(self, "experts", None), res_mid):
                experts_in, top_k_index, top_k_weights = _prepare_moe_inputs()
                # 4/4 Dense-MLP Split-Sandwich DeepEP overlap strictly on default_stream + comm_stream (0 extra streams):
                # hides dispatch_fwd, combine_fwd, combine_bwd, and dispatch_bwd while dropping ~18 GiB 3rd-stream pool!
                use_split_sandwich = (
                    plain_mlp and sac_tier != TIER_1 and not getattr(self.experts.dispatcher, "_noop", True)
                )
                if use_split_sandwich:
                    moe_flat, mlp_flat = gemma4_parallel_ffn_forward(
                        self.mlp,
                        self.experts,
                        ffn1_in,
                        experts_in,
                        top_k_index,
                        top_k_weights,
                        layer_idx=mlp_layer_idx,
                        num_layers=mlp_num_layers,
                        pre_expert_gemm_hook=lambda _lyr=self: wait_pipelined_expert_layer(_lyr),
                    )
                    moe_out = moe_flat.reshape(res_mid.shape)
                    mlp_out = mlp_flat.reshape(res_mid.shape)
                else:
                    mlp_out = _run_mlp(ffn1_in)
                    wait_pipelined_expert_layer(self)
                    moe_flat, _ = gemma4_sonic_ep_moe_forward(
                        self.experts,
                        experts_in,
                        top_k_index,
                        top_k_weights,
                        layer_idx=mlp_layer_idx,
                        num_layers=mlp_num_layers,
                    )
                    moe_out = moe_flat.reshape(res_mid.shape)
            else:
                mlp_out = _run_mlp(ffn1_in)
                experts_in, top_k_index, top_k_weights = _prepare_moe_inputs()
                wait_pipelined_expert_layer(self)
                moe_out = self.experts(experts_in, top_k_index, top_k_weights).reshape(res_mid.shape)

            if (
                mlp_out.dtype == res_mid.dtype
                and moe_out.dtype == res_mid.dtype
                and _is_fused_merge_eligible(self, res_mid)
            ):
                if graph_runner is not None and layer_idx is not None:
                    eps1 = self.post_feedforward_layernorm_1.eps
                    eps2 = self.post_feedforward_layernorm_2.eps
                    eps_post = self.post_feedforward_layernorm.eps

                    def _slot_d_fn(
                        rm_in: torch.Tensor,
                        h1_in: torch.Tensor,
                        h2_in: torch.Tensor,
                        w1_in: torch.Tensor,
                        w2_in: torch.Tensor,
                        wp_in: torch.Tensor,
                        sc_in: torch.Tensor,
                    ) -> torch.Tensor:
                        return gemma4_post_ffn_merge_norm_scale(
                            rm_in,
                            h1_in,
                            h2_in,
                            w1_in,
                            w2_in,
                            wp_in,
                            sc_in,
                            eps1=eps1,
                            eps2=eps2,
                            eps_post=eps_post,
                        )

                    return graph_runner.run_or_capture(
                        layer_idx=layer_idx,
                        slot_name="slot_d",
                        fn=_slot_d_fn,
                        user_inputs=(res_mid, mlp_out, moe_out),
                        live_params=(
                            self.post_feedforward_layernorm_1.weight,
                            self.post_feedforward_layernorm_2.weight,
                            self.post_feedforward_layernorm.weight,
                            self.layer_scalar,
                        ),
                        submodules=(
                            self.post_feedforward_layernorm_1,
                            self.post_feedforward_layernorm_2,
                            self.post_feedforward_layernorm,
                        ),
                        single_output=True,
                    )
                return gemma4_post_ffn_merge_norm_scale(
                    res_mid,
                    mlp_out,
                    moe_out,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    eps1=self.post_feedforward_layernorm_1.eps,
                    eps2=self.post_feedforward_layernorm_2.eps,
                    eps_post=self.post_feedforward_layernorm.eps,
                )

            hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)
            hidden_states_2 = self.post_feedforward_layernorm_2(moe_out)
            hidden_states = self.post_feedforward_layernorm(hidden_states_1 + hidden_states_2)
            hidden_states = res_mid + hidden_states

            if self.hidden_size_per_layer_input:
                ple_residual = hidden_states
                hidden_states = self.per_layer_input_gate(hidden_states)
                hidden_states = self.act_fn(hidden_states)
                hidden_states = hidden_states * per_layer_input
                hidden_states = self.per_layer_projection(hidden_states)
                hidden_states = self.post_per_layer_input_norm(hidden_states)
                hidden_states = ple_residual + hidden_states

            return (hidden_states * self.layer_scalar).to(hidden_states.dtype)

    setattr(forward, _FUSED_LAYER_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _patch_text_attention(cls: type) -> bool:
    if getattr(cls.forward, _FUSED_ATTN_ATTR, False):
        return False
    verify_upstream_parameters(cls.forward, _TEXT_ATTN_FORWARD_PARAMS, "apply_gemma4_patches")
    original_forward = cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None,
        shared_kv_states,
        cache=None,
        **kwargs,
    ):
        if not _is_fused_qk_rope_eligible(self, hidden_states):
            return original_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        if self.is_kv_shared_layer:
            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            use_bshd = (
                cache is None
                and getattr(self.config, "_attn_implementation", None) == SDPA_FLEX_SLIDING
                and prefers_fa3_bshd_sliding(
                    attention_mask,
                    self.sliding_window,
                    self.head_dim,
                    q_raw.dtype,
                    q_raw.device,
                )
            )
            query_states, _, _ = gemma4_qk_norm_rope(
                q_raw,
                None,
                None,
                self.q_norm.weight,
                None,
                cos,
                sin,
                k_eq_v=False,
                eps_q=self.q_norm.eps,
                bshd_output=use_bshd,
            )
            key_states, value_states = shared_kv_states[self.layer_type]
        else:
            k_eq_v = self.v_proj is None
            use_bshd = (
                cache is None
                and getattr(self.config, "_attn_implementation", None) == SDPA_FLEX_SLIDING
                and prefers_fa3_bshd_sliding(
                    attention_mask,
                    self.sliding_window,
                    self.head_dim,
                    hidden_states.dtype,
                    hidden_states.device,
                )
            )
            fused_qkv = _is_fused_qkv_eligible(self, hidden_states, k_eq_v=k_eq_v)
            graph_runner = active_static_graph_runner()
            attn_layer_idx = getattr(self, "layer_idx", None)
            if fused_qkv and cache is None and graph_runner is not None and isinstance(attn_layer_idx, int):
                eps_q = self.q_norm.eps
                eps_k = self.k_norm.eps
                eps_v = self.v_norm.eps

                if k_eq_v:

                    def _slot_a_keqv(
                        x_in: torch.Tensor,
                        c_in: torch.Tensor,
                        s_in: torch.Tensor,
                        wq: torch.Tensor,
                        wk: torch.Tensor,
                        wqn: torch.Tensor,
                        wkn: torch.Tensor,
                    ):
                        qp, kp, _ = _FusedQKVLinearFunction.apply(x_in, wq, wk, None)
                        return gemma4_qk_norm_rope(
                            qp.view(hidden_shape),
                            kp.view(hidden_shape),
                            None,
                            wqn,
                            wkn,
                            c_in,
                            s_in,
                            k_eq_v=True,
                            eps_q=eps_q,
                            eps_k=eps_k,
                            eps_v=eps_v,
                            bshd_output=use_bshd,
                        )

                    query_states, key_states, value_states = graph_runner.run_or_capture(
                        layer_idx=attn_layer_idx,
                        slot_name="slot_a",
                        fn=_slot_a_keqv,
                        user_inputs=(hidden_states, cos, sin),
                        live_params=(
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.q_norm.weight,
                            self.k_norm.weight,
                        ),
                        submodules=(self.q_proj, self.k_proj, self.q_norm, self.k_norm, self.v_norm),
                        single_output=False,
                    )
                else:

                    def _slot_a_qkv(
                        x_in: torch.Tensor,
                        c_in: torch.Tensor,
                        s_in: torch.Tensor,
                        wq: torch.Tensor,
                        wk: torch.Tensor,
                        wv: torch.Tensor,
                        wqn: torch.Tensor,
                        wkn: torch.Tensor,
                    ):
                        qp, kp, vp = _FusedQKVLinearFunction.apply(x_in, wq, wk, wv)
                        return gemma4_qk_norm_rope(
                            qp.view(hidden_shape),
                            kp.view(hidden_shape),
                            vp.view(hidden_shape),
                            wqn,
                            wkn,
                            c_in,
                            s_in,
                            k_eq_v=False,
                            eps_q=eps_q,
                            eps_k=eps_k,
                            eps_v=eps_v,
                            bshd_output=use_bshd,
                        )

                    query_states, key_states, value_states = graph_runner.run_or_capture(
                        layer_idx=attn_layer_idx,
                        slot_name="slot_a",
                        fn=_slot_a_qkv,
                        user_inputs=(hidden_states, cos, sin),
                        live_params=(
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.q_norm.weight,
                            self.k_norm.weight,
                        ),
                        submodules=(self.q_proj, self.k_proj, self.v_proj, self.q_norm, self.k_norm, self.v_norm),
                        single_output=False,
                    )
            else:
                if fused_qkv:
                    q_proj_out, k_proj_out, v_proj_out = _FusedQKVLinearFunction.apply(
                        hidden_states,
                        self.q_proj.weight,
                        self.k_proj.weight,
                        None if k_eq_v else self.v_proj.weight,
                    )
                    q_raw = q_proj_out.view(hidden_shape)
                    k_raw = k_proj_out.view(hidden_shape)
                    v_raw = None if k_eq_v else v_proj_out.view(hidden_shape)
                else:
                    q_raw = self.q_proj(hidden_states).view(hidden_shape)
                    k_raw = self.k_proj(hidden_states).view(hidden_shape)
                    v_raw = None if k_eq_v else self.v_proj(hidden_states).view(hidden_shape)
                query_states, key_states, value_states = gemma4_qk_norm_rope(
                    q_raw,
                    k_raw,
                    v_raw,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos,
                    sin,
                    k_eq_v=k_eq_v,
                    eps_q=self.q_norm.eps,
                    eps_k=self.k_norm.eps,
                    eps_v=self.v_norm.eps,
                    bshd_output=use_bshd,
                )
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, gemma4_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _FUSED_ATTN_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _is_gemma4_model(model: nn.Module) -> bool:
    if model_type_matches(getattr(model, "config", None), "gemma4"):
        return True
    if gemma4_modeling is not None:
        return isinstance(model, (gemma4_modeling.Gemma4ForConditionalGeneration, gemma4_modeling.Gemma4ForCausalLM))
    return False


def _collect_gemma4_head_dims(model: nn.Module) -> tuple[int, ...]:
    dims = sorted(
        {
            module.head_dim
            for module in model.modules()
            if hasattr(module, "head_dim") and hasattr(module, "q_norm") and isinstance(module.head_dim, int)
        }
    )
    return tuple(dims) if dims else _DEFAULT_HEAD_DIMS


def _collect_gemma4_sonic_moe_shapes(model: nn.Module) -> tuple[tuple[int, int, int, int], ...]:
    """Collect distinct ``(hidden_size, intermediate_size, num_local_experts, top_k)`` tuples for EP MoE modules."""
    config = getattr(model, "config", None)
    default_top_k = get_config_field(config, "top_k_experts", 8)
    shapes: set[tuple[int, int, int, int]] = set()
    for module in model.modules():
        if (
            getattr(module, "dispatcher", None) is None
            or not getattr(module, "_use_grouped_mm", False)
            or not hasattr(module, "gate_up_proj")
            or not hasattr(module, "down_proj")
        ):
            continue
        down = module.down_proj
        num_local = getattr(module, "experts_per_rank", None)
        if not isinstance(down, torch.Tensor) or down.ndim != 3 or not isinstance(num_local, int) or num_local <= 0:
            continue
        top_k = getattr(module, "top_k", default_top_k)
        if isinstance(top_k, int) and top_k > 0:
            shapes.add((int(down.shape[2]), int(down.shape[1]), int(num_local), int(top_k)))
    return tuple(sorted(shapes))


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local Triton warm-up on CUDA bf16 (plus head weight dtype if fp32), even while weights sit on CPU."""
    if not _is_gemma4_model(model) or not torch.cuda.is_available():
        return
    head = getattr(model, "lm_head", None)
    if isinstance(head, nn.Linear) and head.weight.device.type == "cuda":
        device = head.weight.device
    else:
        device = torch.device("cuda", torch.cuda.current_device())
    config = getattr(model, "config", None)
    vocab_size = (
        head.out_features
        if isinstance(head, nn.Linear)
        else get_config_field(config, "vocab_size", _DEFAULT_VOCAB_SIZE)
    )
    hidden_size = (
        head.in_features
        if isinstance(head, nn.Linear)
        else get_config_field(config, "hidden_size", _DEFAULT_HIDDEN_SIZE)
    )
    head_dims = _collect_gemma4_head_dims(model)
    softcap = get_config_field(config, "final_logit_softcapping")
    dtypes = [torch.bfloat16]
    if isinstance(head, nn.Linear) and head.weight.dtype in FUSED_CE_DTYPES and head.weight.dtype not in dtypes:
        dtypes.append(head.weight.dtype)
    for dtype in dtypes:
        warm_softcap_cross_entropy_kernels(device, dtype, vocab_size=vocab_size, softcap=softcap)
        warm_gemma4_op_kernels(device, dtype, hidden_size=hidden_size, head_dims=head_dims)
    warm_fused_grad_norm_kernels(device)
    for moe_h, moe_m, moe_e, moe_k in _collect_gemma4_sonic_moe_shapes(model):
        warm_gemma4_sonic_moe_kernels(
            device,
            torch.bfloat16,
            hidden_size=moe_h,
            intermediate_size=moe_m,
            num_local_experts=moe_e,
            top_k=moe_k,
        )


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


def _gemma4_deferrable_expert_optimizer(
    trainer: Any, ep_cfg: Any, expert_params: list[nn.Parameter], expert_divisor: int
) -> Any | None:
    """Return the underlying ``AdamWBF16`` optimizer when single-group Gemma 4 EP expert grad division can be
    folded bit-exactly into the optimizer launch and fp32 global norm scaling, else ``None``."""
    if not _defer_expert_divide_enabled():
        return None
    if not getattr(trainer, "_gemma4_defer_expert_divide_active", False):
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
    if top_model is None or not _is_gemma4_model(top_model):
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


def _patch_grad_norm_and_expert_divide() -> bool:
    """Install idempotent 0-sensitive-path hooks for fused Triton ``local_grad_norm_sq`` (replaces hundreds of
    ``multi_tensor_apply_kernel`` launches with ~2-3 fused launches) and Gemma 4 single-group EP power-of-two
    deferred expert gradient division (eliminating the full-expert-HBM ``grad.div_(divisor)`` pass)."""
    try:
        import halo.trainers.parallelism.grad_clipping as grad_clipping_mod  # noqa: PLC0415
        import halo.trainers.parallelism.grad_sync as grad_sync_mod  # noqa: PLC0415
    except ImportError:
        return False

    changed = False

    if not getattr(grad_clipping_mod.local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, False):
        orig_local_grad_norm_sq = grad_clipping_mod.local_grad_norm_sq

        @functools.wraps(orig_local_grad_norm_sq)
        def _gemma4_local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
            res = (
                fused_grad_norm_sq(shards, device=device)
                if fused_grad_norm_enabled()
                else orig_local_grad_norm_sq(shards, device=device)
            )
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] == id(shards):
                return res * pending[1]
            return res

        setattr(_gemma4_local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, True)
        grad_clipping_mod.local_grad_norm_sq = _gemma4_local_grad_norm_sq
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
            if not defer_to_optimizer:
                return orig_global_norm_clip(self, path, sync, defer_to_optimizer=False)

            def _wrapped_sync(params: list) -> None:
                can_defer = _defer_expert_divide_enabled() and self._grad_scale_deferring_optimizer(params) is not None
                self._gemma4_defer_expert_divide_active = can_defer
                try:
                    sync(params)
                finally:
                    self._gemma4_defer_expert_divide_active = False

            return orig_global_norm_clip(self, path, _wrapped_sync, defer_to_optimizer=True)

        @functools.wraps(orig_run_deferred_grad_sweep)
        def _patched_run_deferred_grad_sweep(self) -> None:
            if not getattr(self, "_gemma4_defer_expert_divide_active", False):
                return orig_run_deferred_grad_sweep(self)
            ep_cfg = require_ep_config(self._ep_config)
            if not ep_cfg.runs_post_backward_sweep or ep_cfg.sweep_reduces_across_replicas:
                return orig_run_deferred_grad_sweep(self)
            expert_params, _, _ = self._classify_deferred_params(ep_cfg)
            expert_divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
            present = [param for param in expert_params if param.grad is not None]
            deferred_opt = _gemma4_deferrable_expert_optimizer(self, ep_cfg, present, expert_divisor)
            if deferred_opt is None:
                return orig_run_deferred_grad_sweep(self)
            if not claim_optimizer_step(self, "_deferred_sweep_last_step"):
                raise RuntimeError(
                    f"_run_deferred_grad_sweep ran twice at global_step={self.state.global_step}: the expert "
                    f"SUM/world_size leg is not idempotent — a second pass halves every expert gradient."
                )
            deferred_opt.defer_grad_divisor(present, float(expert_divisor))
            self._gemma4_deferred_expert_divisor = (self.state, self.state.global_step, float(expert_divisor))

        @functools.wraps(orig_bucket_grad_shards)
        def _patched_bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
            buckets = orig_bucket_grad_shards(self, params)
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] is None:
                pending[0] = id(buckets["expert"])
            return buckets

        @functools.wraps(orig_compute_global_grad_norm)
        def _patched_compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
            deferred_div = getattr(self, "_gemma4_deferred_expert_divisor", None)
            self._gemma4_deferred_expert_divisor = None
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


def apply_gemma4_patches() -> None:
    """Patch Gemma 4 head, decoder layer, and text attention forwards and register rank-local kernel warm-up."""
    if gemma4_modeling is None:
        raise RuntimeError("transformers.models.gemma4.modeling_gemma4 is not available in this transformers release.")
    patched = _patch_conditional_generation(gemma4_modeling.Gemma4ForConditionalGeneration)
    patched |= _patch_causal_lm(gemma4_modeling.Gemma4ForCausalLM)
    if hasattr(gemma4_modeling, "Gemma4TextDecoderLayer"):
        patched |= _patch_decoder_layer(gemma4_modeling.Gemma4TextDecoderLayer)
    if hasattr(gemma4_modeling, "Gemma4TextAttention"):
        patched |= _patch_text_attention(gemma4_modeling.Gemma4TextAttention)
    patched |= _patch_grad_norm_and_expert_divide()
    register_kernel_warmup(warm_gemma4_kernels)
    if patched and is_global_main_process():
        logger.info("Patched Gemma 4 heads, decoder layer, text attention, and fused grad norm/clip hooks")
