"""Muse Spark's residual-gate fp32 precision fix and CUDA kernel patches: centered and input-scaled RMSNorms,
fused residual gate, out-of-place Triton RoPE, strided post-o_norm sigmoid gating, and big-chunk softcapped
linear cross-entropy. CPU and fp64 calls keep upstream precision bit for bit."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from transformers.models.muse_spark import modeling_muse_spark

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_ops import (
    centered_rms_norm,
    fused_residual_gate,
    fused_rope,
    fused_sigmoid_mul,
    input_scaled_rms_norm,
    warm_centered_rms_norm_kernels,
    warm_input_scaled_rms_norm_kernels,
    warm_residual_gate_kernels,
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

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward

_PATCHED_ATTR = "_halo_muse_spark_fused"
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use on CPU/fp64, and a single fused Triton kernel on CUDA."""
    if (
        residual.is_cuda
        and hidden_states.is_cuda
        and residual.dtype in _FUSED_DTYPES
        and hidden_states.dtype == residual.dtype
        and not hasattr(self.gate, "to_local")
    ):
        return fused_residual_gate(residual, hidden_states, self.gate, self.temperature, self.eps)
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def _build_centered_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dtype not in _FUSED_DTYPES or hasattr(self.weight, "to_local"):
            return upstream(self, x)
        return centered_rms_norm(x, self.weight, self.eps, add_in_weight_dtype=True)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_input_scaled_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dtype not in _FUSED_DTYPES or hasattr(self.weight, "to_local"):
            return upstream(self, x)
        return input_scaled_rms_norm(x, self.weight, self.eps)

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
            query_states, key_states = modeling_muse_spark.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = modeling_muse_spark.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_spark.eager_attention_forward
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

        # Spark runs per-head weightless o_norm BEFORE the sigmoid output gate.
        attn_output = self.o_norm(attn_output)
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
        input_values: torch.Tensor | None = None,
        input_values_mask: torch.Tensor | None = None,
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
                input_values=input_values,
                input_values_mask=input_values_mask,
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
            input_values=input_values,
            input_values_mask=input_values_mask,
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
            return modeling_muse_spark.MuseSparkCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                router_logits=outputs.router_logits,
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
        result = modeling_muse_spark.MuseSparkCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            router_logits=outputs.router_logits,
        )
        result["token_accuracy"] = token_accuracy
        return result

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def warm_muse_spark_kernels(model: nn.Module) -> None:
    """Compile all Muse Spark Triton kernels at load time from actual module layouts. Rank-local."""
    if not torch.cuda.is_available():
        return
    default_device = torch.device("cuda", torch.cuda.current_device())
    centered_layouts: set[tuple] = set()
    scaled_layouts: set[tuple] = set()
    gate_layouts: set[tuple] = set()
    attn_layouts: set[tuple] = set()
    head_layout: tuple | None = None

    for module in model.modules():
        if isinstance(module, modeling_muse_spark.MuseSparkTextCenteredRMSNorm):
            w = _local_tensor(module.weight)
            if w.dtype in _FUSED_DTYPES:
                dev = w.device if w.device.type == "cuda" else default_device
                centered_layouts.add((dev, w.dtype, w.shape[-1], module.eps))
        elif isinstance(module, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm):
            w = _local_tensor(module.weight)
            if w.dtype in _FUSED_DTYPES:
                dev = w.device if w.device.type == "cuda" else default_device
                scaled_layouts.add((dev, w.dtype, w.shape[-1], module.eps))
        elif isinstance(module, modeling_muse_spark.MuseSparkResidualGate):
            g = _local_tensor(module.gate)
            if g.dtype in _FUSED_DTYPES:
                dev = g.device if g.device.type == "cuda" else default_device
                gate_layouts.add((dev, g.dtype, g.shape[-1], module.temperature, module.eps))
        elif (
            isinstance(module, modeling_muse_spark.MuseSparkTextAttention)
            and hasattr(module, "q_proj")
            and hasattr(module, "k_proj")
        ):
            q_w = _local_tensor(module.q_proj.weight)
            k_w = _local_tensor(module.k_proj.weight)
            if q_w.dtype in _FUSED_DTYPES:
                dev = q_w.device if q_w.device.type == "cuda" else default_device
                num_q_heads = q_w.shape[0] // module.head_dim
                num_kv_heads = k_w.shape[0] // module.head_dim
                attn_layouts.add((dev, q_w.dtype, num_q_heads, num_kv_heads, module.head_dim))
        elif isinstance(module, modeling_muse_spark.MuseSparkForConditionalGeneration) and head_layout is None:
            lm_w = module.lm_head.weight
            if lm_w.dtype in FUSED_CE_DTYPES and not hasattr(lm_w, "to_local"):
                dev = lm_w.device if lm_w.device.type == "cuda" else default_device
                text_cfg = module.config.text_config
                head_layout = (
                    dev,
                    lm_w.dtype,
                    lm_w.shape[0],
                    text_cfg.output_multiplier,
                    text_cfg.final_logit_softcapping,
                )

    if not (centered_layouts or scaled_layouts or gate_layouts or attn_layouts or head_layout):
        return

    # Infer stream activation dtype from attention weights and skip unreachable (fp32_act, bf16_weight) pairs.
    stream_dtype = next((layout[1] for layout in sorted(attn_layouts, key=str)), None)

    def _param_dtype_pairs(param_dtype: torch.dtype) -> list[tuple[torch.dtype, torch.dtype]]:
        pairs = {(torch.bfloat16, param_dtype), (torch.bfloat16, torch.bfloat16)}
        if stream_dtype is None or stream_dtype != torch.bfloat16:
            pairs.add((param_dtype, param_dtype))
        return sorted(pairs, key=str)

    for device, w_dtype, hidden_size, eps in sorted(centered_layouts, key=str):
        for act_dtype, weight_dtype in _param_dtype_pairs(w_dtype):
            warm_centered_rms_norm_kernels(
                device,
                act_dtype,
                weight_dtype,
                hidden_size,
                eps,
                add_in_weight_dtype=True,
                with_residual_add=False,
            )
    for device, w_dtype, hidden_size, eps in sorted(scaled_layouts, key=str):
        for act_dtype, weight_dtype in _param_dtype_pairs(w_dtype):
            warm_input_scaled_rms_norm_kernels(device, act_dtype, weight_dtype, hidden_size, eps)
    for device, gate_dtype, hidden_size, temperature, eps in sorted(gate_layouts, key=str):
        for act_dtype, g_dtype in _param_dtype_pairs(gate_dtype):
            warm_residual_gate_kernels(device, act_dtype, g_dtype, hidden_size, temperature, eps)
    for device, dtype, num_q_heads, num_kv_heads, head_dim in sorted(attn_layouts, key=str):
        for act_dtype in sorted({dtype, torch.bfloat16}, key=str):
            warm_rope_and_sigmoid_mul_kernels(device, act_dtype, num_q_heads, num_kv_heads, head_dim)
    if head_layout is not None:
        device, dtype, vocab_size, logit_scale, softcap = head_layout
        for act_dtype in sorted({dtype, torch.bfloat16} & set(FUSED_CE_DTYPES), key=str):
            warm_softcap_cross_entropy_kernels(device, act_dtype, vocab_size, logit_scale=logit_scale, softcap=softcap)


def apply_muse_spark_patches() -> None:
    """Install Muse Spark's residual-gate fp32 fix, CUDA kernel patches, and load-time warmup. Idempotent."""
    gate_cls = modeling_muse_spark.MuseSparkResidualGate
    centered_cls = modeling_muse_spark.MuseSparkTextCenteredRMSNorm
    scaled_cls = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm
    attn_cls = modeling_muse_spark.MuseSparkTextAttention
    head_cls = modeling_muse_spark.MuseSparkForConditionalGeneration

    if gate_cls.forward is _residual_gate_forward and getattr(head_cls.forward, _PATCHED_ATTR, False):
        register_kernel_warmup(warm_muse_spark_kernels)
        return

    patch = "apply_muse_spark_patches"
    if gate_cls.forward is not _residual_gate_forward:
        verify_upstream_parameters(gate_cls.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        patch_layer_forward(gate_cls, _residual_gate_forward)

    if not getattr(head_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(centered_cls.forward, ("self", "x"), patch)
        verify_upstream_parameters(scaled_cls.forward, ("self", "x"), patch)
        verify_upstream_parameters(
            modeling_muse_spark.apply_rotary_pos_emb, ("q", "k", "cos", "sin", "unsqueeze_dim"), patch
        )
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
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
                "input_values",
                "input_values_mask",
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
        patch_layer_forward(centered_cls, _build_centered_rms_norm_forward(centered_cls.forward))
        patch_layer_forward(scaled_cls, _build_input_scaled_rms_norm_forward(scaled_cls.forward))
        modeling_muse_spark.apply_rotary_pos_emb = _build_rope_wrapper(modeling_muse_spark.apply_rotary_pos_emb)
        patch_layer_forward(attn_cls, _build_attention_forward(attn_cls.forward))
        patch_layer_forward(head_cls, _build_conditional_generation_forward(head_cls.forward))
        if is_global_main_process():
            logger.info("Patched Muse Spark norms, residual gate, RoPE, attention gating, and fused softcap LM head")

    register_kernel_warmup(warm_muse_spark_kernels)
