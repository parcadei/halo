"""Toolkit patches for Gemma 4: fused chunked softcapped linear cross-entropy on ``Gemma4ForConditionalGeneration`` and
``Gemma4ForCausalLM`` training forwards, with rank-local Triton kernel warm-up."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    fused_softcap_linear_cross_entropy,
    warm_softcap_cross_entropy_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

try:
    import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
except ImportError:
    gemma4_modeling = None

logger = logging.getLogger(__name__)

# Run-scoped stamp written by Liger dispatch on model.config; absent when use_liger_kernel=False.
_LIGER_APPLIED_CONFIG_ATTR = "_halo_liger_applied_config"
_FUSED_HEAD_ATTR = "_halo_gemma4_fused_head"
_DEFAULT_VOCAB_SIZE = 262144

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

_LOSS_ONLY_KWARGS = ("num_items_in_batch", "skip_logits", "return_token_accuracy", "use_token_scaling", "return_dict")


def _can_use_fused_softcap_ce(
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
        or bool(head._forward_pre_hooks)
        or bool(head._forward_hooks)
        or bool(head._backward_pre_hooks)
        or bool(head._backward_hooks)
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


def _score_hidden_or_fallback(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    num_items_in_batch,
    loss_kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(loss, logits, token_accuracy)`` from fused chunked CE or an in-frame unfused fallback if the
    backbone returned unexpected sequence length or dtype."""
    softcap = get_config_field(model.config, "final_logit_softcapping")
    if hidden_states.shape[:2] == labels.shape[:2] and hidden_states.dtype in FUSED_CE_DTYPES:
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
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
        if not _can_use_fused_softcap_ce(
            self, labels=labels, logits_to_keep=logits_to_keep, use_cache=use_cache, cache=cache, kwargs=kwargs
        ):
            return original_forward(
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
            self, outputs.last_hidden_state, labels, num_items_in_batch, kwargs
        )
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
        if not _can_use_fused_softcap_ce(
            self, labels=labels, logits_to_keep=logits_to_keep, use_cache=use_cache, cache=cache, kwargs=kwargs
        ):
            return original_forward(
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
            self, outputs.last_hidden_state, labels, num_items_in_batch, kwargs
        )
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


def _is_gemma4_model(model: nn.Module) -> bool:
    if model_type_matches(getattr(model, "config", None), "gemma4"):
        return True
    if gemma4_modeling is not None:
        return isinstance(model, (gemma4_modeling.Gemma4ForConditionalGeneration, gemma4_modeling.Gemma4ForCausalLM))
    return False


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local Triton CE warm-up on CUDA bf16 (plus head weight dtype if fp32), even while weights sit on CPU."""
    if not _is_gemma4_model(model) or not torch.cuda.is_available():
        return
    head = getattr(model, "lm_head", None)
    if isinstance(head, nn.Linear) and head.weight.device.type == "cuda":
        device = head.weight.device
    else:
        device = torch.device("cuda", torch.cuda.current_device())
    vocab_size = (
        head.out_features
        if isinstance(head, nn.Linear)
        else get_config_field(getattr(model, "config", None), "vocab_size", _DEFAULT_VOCAB_SIZE)
    )
    softcap = get_config_field(getattr(model, "config", None), "final_logit_softcapping")
    dtypes = [torch.bfloat16]
    if isinstance(head, nn.Linear) and head.weight.dtype in FUSED_CE_DTYPES and head.weight.dtype not in dtypes:
        dtypes.append(head.weight.dtype)
    for dtype in dtypes:
        warm_softcap_cross_entropy_kernels(device, dtype, vocab_size=vocab_size, softcap=softcap)


def apply_gemma4_patches() -> None:
    """Patch Gemma 4 head forwards to use chunked fused softcap cross-entropy and register its kernel warm-up."""
    if gemma4_modeling is None:
        raise RuntimeError("transformers.models.gemma4.modeling_gemma4 is not available in this transformers release.")
    patched = _patch_conditional_generation(gemma4_modeling.Gemma4ForConditionalGeneration)
    patched |= _patch_causal_lm(gemma4_modeling.Gemma4ForCausalLM)
    register_kernel_warmup(warm_gemma4_kernels)
    if patched and is_global_main_process():
        logger.info("Patched Gemma4ForConditionalGeneration and Gemma4ForCausalLM with chunked softcap cross-entropy")
