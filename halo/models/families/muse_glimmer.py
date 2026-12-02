"""Muse Glimmer CUDA kernel patches: centered RMSNorm (with post-sublayer residual fusion), native F.rms_norm,
fused SwiGLU, out-of-place Triton RoPE, strided sigmoid attention gating, and big-chunk softcapped linear
cross-entropy. CPU and fp64 calls delegate straight to upstream transformers."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_ops import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    fused_rope,
    fused_sigmoid_mul,
    warm_centered_rms_norm_kernels,
    warm_rope_and_sigmoid_mul_kernels,
)
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    can_fuse_lm_head,
    fused_softcap_linear_cross_entropy,
    shift_causal_labels,
    warm_softcap_cross_entropy_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_fused"
_SILU_ATTR = "_halo_muse_glimmer_is_silu"
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SILU_COMBINE = GluCombine.silu()


def _can_fuse_centered_norm_add(norm: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> bool:
    return (
        isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and "forward" not in norm.__dict__
        and not norm._forward_pre_hooks
        and not norm._forward_hooks
        and not norm._backward_pre_hooks
        and not norm._backward_hooks
        and not hasattr(norm.weight, "to_local")
        and hidden_states.is_cuda
        and residual.is_cuda
        and residual.device == hidden_states.device
        and residual.shape == hidden_states.shape
        and hidden_states.dtype == residual.dtype
        and hidden_states.dtype in _FUSED_DTYPES
    )


def _build_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not hidden_states.is_cuda or hidden_states.dtype not in _FUSED_DTYPES:
            return upstream(self, hidden_states)
        weight = self.weight if self.with_scale else None
        if weight is not None and hasattr(weight, "to_local"):
            return upstream(self, hidden_states)
        shape = (hidden_states.shape[-1],)
        if weight is not None and weight.dtype != hidden_states.dtype:
            return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
        return F.rms_norm(hidden_states, shape, weight, self.eps)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_centered_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dtype not in _FUSED_DTYPES or hasattr(self.weight, "to_local"):
            return upstream(self, x)
        return centered_rms_norm(x, self.weight, self.eps, add_in_weight_dtype=False)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_mlp_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dtype not in _FUSED_DTYPES:
            return upstream(self, x)
        is_silu = getattr(self, _SILU_ATTR, None)
        if is_silu is None:
            is_silu = is_silu_activation(self.act_fn)
            setattr(self, _SILU_ATTR, is_silu)
        if not is_silu:
            return upstream(self, x)
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if hasattr(gate, "to_local") or hasattr(up, "to_local"):
            return self.down_proj(self.act_fn(gate) * up)
        return self.down_proj(_SILU_COMBINE(gate, up))

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_rope_wrapper(upstream):
    @functools.wraps(upstream)
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        if (
            not q.is_cuda
            or not k.is_cuda
            or not cos.is_cuda
            or not sin.is_cuda
            or k.device != q.device
            or cos.device != q.device
            or sin.device != q.device
            or q.dtype not in _FUSED_DTYPES
            or k.dtype != q.dtype
            or cos.dtype not in _FUSED_DTYPES
            or sin.dtype not in _FUSED_DTYPES
            or unsqueeze_dim != 1
            or q.ndim != 4
            or k.ndim != 4
            or cos.ndim != 3
            or sin.ndim != 3
            or k.shape[0] != q.shape[0]
            or k.shape[2] != q.shape[2]
            or k.shape[3] != q.shape[3]
            or cos.shape[0] not in (1, q.shape[0])
            or sin.shape[0] not in (1, q.shape[0])
            or cos.shape[1] not in (1, q.shape[2])
            or sin.shape[1] not in (1, q.shape[2])
            or cos.shape[2] != q.shape[3]
            or sin.shape[2] != q.shape[3]
            or hasattr(q, "to_local")
            or hasattr(k, "to_local")
            or cos.requires_grad
            or sin.requires_grad
        ):
            return upstream(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        return fused_rope(q, k, cos, sin)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def _build_attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not hidden_states.is_cuda or hidden_states.dtype not in _FUSED_DTYPES:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states = self.qk_norm(query_states) * self.qk_scale_factor
        key_states = self.qk_norm(key_states)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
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

        gate_logits = self.gate_proj(hidden_states)
        if (
            attn_output.is_cuda
            and attn_output.dtype in _FUSED_DTYPES
            and gate_logits.dtype == attn_output.dtype
            and not hasattr(attn_output, "to_local")
            and not hasattr(gate_logits, "to_local")
        ):
            attn_output = fused_sigmoid_mul(attn_output, gate_logits)
        else:
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate_logits)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_decoder_layer_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not hidden_states.is_cuda or hidden_states.dtype not in _FUSED_DTYPES:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        post_attn_norm = self.post_attention_layernorm
        if _can_fuse_centered_norm_add(post_attn_norm, residual, hidden_states):
            hidden_states = centered_rms_norm_residual_add(
                residual, hidden_states, post_attn_norm.weight, post_attn_norm.eps, add_in_weight_dtype=False
            )
        else:
            hidden_states = residual + post_attn_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        post_ffn_norm = self.post_feedforward_layernorm
        if _can_fuse_centered_norm_add(post_ffn_norm, residual, hidden_states):
            hidden_states = centered_rms_norm_residual_add(
                residual, hidden_states, post_ffn_norm.weight, post_ffn_norm.eps, add_in_weight_dtype=False
            )
        else:
            hidden_states = residual + post_ffn_norm(hidden_states)
        return hidden_states

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_conditional_generation_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not can_fuse_lm_head(
            self,
            labels=labels,
            use_cache=use_cache,
            cache=cache,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
            inputs_embeds=inputs_embeds,
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        model_kwargs = dict(kwargs)
        num_items_in_batch = model_kwargs.pop("num_items_in_batch", None)
        ignore_index = model_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)
        shift_labels = model_kwargs.pop("shift_labels", None)
        model_kwargs.pop("return_dict", None)
        model_kwargs.pop("return_token_accuracy", None)
        model_kwargs.pop("skip_logits", None)
        model_kwargs.pop("use_token_scaling", None)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **model_kwargs,
        )

        hidden_states = outputs.last_hidden_state
        text_cfg = self.config.text_config
        bad_autocast = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") not in FUSED_CE_DTYPES
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype not in FUSED_CE_DTYPES
            or bad_autocast
            or hasattr(hidden_states, "to_local")
        ):
            logits = self.lm_head(hidden_states)
            if text_cfg.output_multiplier is not None:
                logits = logits * text_cfg.output_multiplier
            if text_cfg.final_logit_softcapping is not None:
                logits = torch.tanh(logits / text_cfg.final_logit_softcapping) * text_cfg.final_logit_softcapping
            loss = self.loss_function(logits, labels, text_cfg.vocab_size, **kwargs)
            return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
            )

        if shift_labels is None:
            shift_labels = shift_causal_labels(labels, ignore_index=ignore_index)
        shift_labels = shift_labels.to(hidden_states.device)
        loss, token_accuracy = fused_softcap_linear_cross_entropy(
            hidden_states,
            self.lm_head.weight,
            shift_labels,
            logit_scale=text_cfg.output_multiplier,
            softcap=text_cfg.final_logit_softcapping,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
        )
        result = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result["token_accuracy"] = token_accuracy
        return result

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile all Muse Glimmer Triton kernels at load time from actual module layouts. Rank-local."""
    if not torch.cuda.is_available():
        return
    layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
    if not layers:
        return

    default_device = torch.device("cuda", torch.cuda.current_device())
    norm_layouts: set[tuple] = set()
    attn_layouts: set[tuple] = set()
    mlp_layouts: set[tuple] = set()
    for layer in layers:
        for norm in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.pre_feedforward_layernorm,
            layer.post_feedforward_layernorm,
        ):
            w = _local_tensor(norm.weight)
            if w.dtype in _FUSED_DTYPES:
                dev = w.device if w.device.type == "cuda" else default_device
                norm_layouts.add((dev, w.dtype, w.shape[-1], norm.eps))
        attn = layer.self_attn
        if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
            q_w = _local_tensor(attn.q_proj.weight)
            k_w = _local_tensor(attn.k_proj.weight)
            if q_w.dtype in _FUSED_DTYPES:
                dev = q_w.device if q_w.device.type == "cuda" else default_device
                num_q_heads = q_w.shape[0] // attn.head_dim
                num_kv_heads = k_w.shape[0] // attn.head_dim
                for dtype in {q_w.dtype, torch.bfloat16}:
                    attn_layouts.add((dev, dtype, num_q_heads, num_kv_heads, attn.head_dim))
        mlp = layer.mlp
        if hasattr(mlp, "gate_proj"):
            g_w = _local_tensor(mlp.gate_proj.weight)
            if g_w.dtype in _FUSED_DTYPES:
                dev = g_w.device if g_w.device.type == "cuda" else default_device
                for dtype in {g_w.dtype, torch.bfloat16}:
                    mlp_layouts.add((dev, dtype, g_w.shape[0]))

    for device, w_dtype, hidden_size, eps in sorted(norm_layouts, key=str):
        for act_dtype, weight_dtype in sorted(
            {(w_dtype, w_dtype), (torch.bfloat16, w_dtype), (torch.bfloat16, torch.bfloat16)}, key=str
        ):
            warm_centered_rms_norm_kernels(
                device, act_dtype, weight_dtype, hidden_size, eps, add_in_weight_dtype=False, with_residual_add=True
            )
    for device, dtype, num_q_heads, num_kv_heads, head_dim in sorted(attn_layouts, key=str):
        warm_rope_and_sigmoid_mul_kernels(device, dtype, num_q_heads, num_kv_heads, head_dim)
    if fused_glu_enabled():
        for device, dtype, width in sorted(mlp_layouts, key=str):
            g = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
            u = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
            out = _SILU_COMBINE(g, u)
            torch.autograd.grad(out, (g, u), torch.ones_like(out))

    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration):
            lm_w = module.lm_head.weight
            if lm_w.dtype in FUSED_CE_DTYPES and not hasattr(lm_w, "to_local"):
                dev = lm_w.device if lm_w.device.type == "cuda" else default_device
                text_cfg = module.config.text_config
                for dtype in sorted({lm_w.dtype, torch.bfloat16} & set(FUSED_CE_DTYPES), key=str):
                    warm_softcap_cross_entropy_kernels(
                        dev,
                        dtype,
                        lm_w.shape[0],
                        logit_scale=text_cfg.output_multiplier,
                        softcap=text_cfg.final_logit_softcapping,
                    )
            break


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer's CUDA kernel patches and load-time warmup. Idempotent."""
    rms_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    centered_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    head_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration

    if getattr(head_cls.forward, _PATCHED_ATTR, False):
        register_kernel_warmup(warm_muse_glimmer_kernels)
        return

    patch = "apply_muse_glimmer_patches"
    verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(centered_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        modeling_muse_glimmer.apply_rotary_pos_emb, ("q", "k", "cos", "sin", "unsqueeze_dim"), patch
    )
    verify_upstream_parameters(
        attn_cls.forward, ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"), patch
    )
    verify_upstream_parameters(
        layer_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        head_cls.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        patch,
    )

    patch_layer_forward(rms_cls, _build_rms_norm_forward(rms_cls.forward))
    patch_layer_forward(centered_cls, _build_centered_rms_norm_forward(centered_cls.forward))
    patch_layer_forward(mlp_cls, _build_mlp_forward(mlp_cls.forward))
    modeling_muse_glimmer.apply_rotary_pos_emb = _build_rope_wrapper(modeling_muse_glimmer.apply_rotary_pos_emb)
    patch_layer_forward(attn_cls, _build_attention_forward(attn_cls.forward))
    patch_layer_forward(layer_cls, _build_decoder_layer_forward(layer_cls.forward))
    patch_layer_forward(head_cls, _build_conditional_generation_forward(head_cls.forward))
    register_kernel_warmup(warm_muse_glimmer_kernels)
    if is_global_main_process():
        logger.info("Patched Muse Glimmer text norms, MLP, RoPE, attention gating, and fused softcap LM head")
