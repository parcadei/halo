"""Muse Spark's residual-gate fp32 precision fix and CUDA kernel patches: centered and input-scaled RMSNorms,
fused residual-gate mega-fusions, zero-copy QK-norm/scale/RoPE, zero-cast LoRA linear, fused per-head o_norm +
sigmoid gating, and compacted big-chunk softcapped linear cross-entropy. CPU and fp64 calls keep upstream precision."""

from __future__ import annotations

import functools
import logging
import math

import torch
import torch.nn as nn
from transformers.models.muse_spark import modeling_muse_spark

from halo.kernels.checkpoint_regions import active_tape_sac_region
from halo.kernels.fused_lora import (
    fused_lora_linear,
    is_fusable_lora_linear,
    try_fused_packed_lora_linear,
    warm_fused_lora_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_ops import (
    centered_rms_norm,
    fused_qk_norm_scale_rope,
    fused_residual_gate,
    fused_rms_norm_sigmoid_mul,
    fused_rope,
    fused_sigmoid_mul,
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    rms_norm_residual_gate_and_centered_norm,
    warm_centered_rms_norm_kernels,
    warm_input_scaled_rms_norm_kernels,
    warm_qk_norm_scale_rope_kernels,
    warm_residual_gate_kernels,
    warm_rms_norm_sigmoid_mul_kernels,
    warm_rope_and_sigmoid_mul_kernels,
    warm_spark_decoder_layer_fused_kernels,
)
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    can_fuse_lm_head,
    fused_softcap_linear_cross_entropy,
    resolve_valid_label_indices,
    shift_causal_labels,
    warm_softcap_cross_entropy_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.tape_sac import (
    LayerTier,
    TapeSACRegion,
    active_calibration_probe,
    active_tape_sac_controller,
    can_checkpoint_subblock,
    get_tape_sac_controller,
    infer_batch_tokens,
    layer_tape_sac_tier,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward

_PATCHED_ATTR = "_halo_muse_spark_fused"
_PACKED_QKVG_ATTR = "_halo_packed_qkvg_base"
_PACKED_QKV_ATTR = "_halo_packed_qkv_base"
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_QK_ROPE_DIM = 512


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _proj_weight(module: nn.Module) -> torch.Tensor:
    base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
    return _local_tensor(base.weight)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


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


def _supports_fused_qk_norm_scale_rope(
    attn: nn.Module,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> bool:
    qk_norm = getattr(attn, "qk_norm", None)
    if (
        not isinstance(qk_norm, modeling_muse_spark.MuseSparkRMSNorm)
        or qk_norm.with_scale
        or "forward" in qk_norm.__dict__
        or _has_hooks(qk_norm)
    ):
        return False
    if (
        not q_bshd.is_cuda
        or not k_bshd.is_cuda
        or k_bshd.device != q_bshd.device
        or q_bshd.dtype not in _FUSED_DTYPES
        or k_bshd.dtype != q_bshd.dtype
        or q_bshd.ndim != 4
        or k_bshd.ndim != 4
        or k_bshd.shape[0] != q_bshd.shape[0]
        or k_bshd.shape[1] != q_bshd.shape[1]
        or k_bshd.shape[3] != q_bshd.shape[3]
        or q_bshd.shape[3] % 2 != 0
        or not 0 < q_bshd.shape[3] <= _MAX_QK_ROPE_DIM
        or hasattr(q_bshd, "to_local")
        or hasattr(k_bshd, "to_local")
    ):
        return False
    if position_embeddings is None:
        return True
    cos, sin = position_embeddings
    return (
        cos.is_cuda
        and sin.is_cuda
        and cos.device == q_bshd.device
        and sin.device == q_bshd.device
        and cos.dtype in _FUSED_DTYPES
        and sin.dtype in _FUSED_DTYPES
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[0] in (1, q_bshd.shape[0])
        and sin.shape[0] in (1, q_bshd.shape[0])
        and cos.shape[1] in (1, q_bshd.shape[1])
        and sin.shape[1] in (1, q_bshd.shape[1])
        and cos.shape[2] == q_bshd.shape[3]
        and sin.shape[2] == q_bshd.shape[3]
        and not cos.requires_grad
        and not sin.requires_grad
        and not hasattr(cos, "to_local")
        and not hasattr(sin, "to_local")
    )


def _supports_fused_o_norm_sigmoid_mul(
    o_norm: nn.Module, attn_output: torch.Tensor, gate_logits: torch.Tensor
) -> bool:
    return (
        isinstance(o_norm, modeling_muse_spark.MuseSparkRMSNorm)
        and not o_norm.with_scale
        and "forward" not in o_norm.__dict__
        and not _has_hooks(o_norm)
        and attn_output.is_cuda
        and gate_logits.is_cuda
        and gate_logits.device == attn_output.device
        and attn_output.dtype in _FUSED_DTYPES
        and gate_logits.dtype == attn_output.dtype
        and attn_output.ndim == 4
        and attn_output.stride(-1) == 1
        and 0 < attn_output.shape[-1] <= _MAX_QK_ROPE_DIM
        and attn_output.shape[0] * attn_output.shape[1] == math.prod(gate_logits.shape[:-1])
        and attn_output.shape[2] * attn_output.shape[3] == gate_logits.shape[-1]
        and not hasattr(attn_output, "to_local")
        and not hasattr(gate_logits, "to_local")
    )


def _supports_spark_attn_post_fuse(
    post_norm: nn.Module,
    gate: nn.Module,
    pre_norm: nn.Module,
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
) -> bool:
    return (
        isinstance(post_norm, modeling_muse_spark.MuseSparkRMSNorm)
        and not post_norm.with_scale
        and isinstance(gate, modeling_muse_spark.MuseSparkResidualGate)
        and type(gate).forward is _residual_gate_forward
        and isinstance(pre_norm, modeling_muse_spark.MuseSparkTextCenteredRMSNorm)
        and "forward" not in post_norm.__dict__
        and "forward" not in gate.__dict__
        and "forward" not in pre_norm.__dict__
        and not _has_hooks(post_norm)
        and not _has_hooks(gate)
        and not _has_hooks(pre_norm)
        and not hasattr(gate.gate, "to_local")
        and not hasattr(pre_norm.weight, "to_local")
        and not hasattr(residual, "to_local")
        and not hasattr(hidden_states, "to_local")
        and residual.is_cuda
        and hidden_states.is_cuda
        and residual.device == hidden_states.device
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.dtype in _FUSED_DTYPES
        and gate.gate.dtype in _FUSED_DTYPES
        and pre_norm.weight.dtype in _FUSED_DTYPES
    )


def _supports_spark_ffn_post_fuse(
    post_norm: nn.Module,
    gate: nn.Module,
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
) -> bool:
    return (
        isinstance(post_norm, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm)
        and isinstance(gate, modeling_muse_spark.MuseSparkResidualGate)
        and type(gate).forward is _residual_gate_forward
        and "forward" not in post_norm.__dict__
        and "forward" not in gate.__dict__
        and not _has_hooks(post_norm)
        and not _has_hooks(gate)
        and not hasattr(post_norm.weight, "to_local")
        and not hasattr(gate.gate, "to_local")
        and not hasattr(residual, "to_local")
        and not hasattr(hidden_states, "to_local")
        and residual.is_cuda
        and hidden_states.is_cuda
        and residual.device == hidden_states.device
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.dtype in _FUSED_DTYPES
        and post_norm.weight.dtype in _FUSED_DTYPES
        and gate.gate.dtype in _FUSED_DTYPES
    )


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

        packed_qkvg = try_fused_packed_lora_linear(
            self, _PACKED_QKVG_ATTR, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj), hidden_states
        )
        if packed_qkvg is not None:
            q_flat, k_flat, v_flat, gate_logits = packed_qkvg
            q_bshd = q_flat.view(hidden_shape)
            k_bshd = k_flat.view(hidden_shape)
            value_states = v_flat.view(hidden_shape).transpose(1, 2)
        else:
            packed_qkv = (
                try_fused_packed_lora_linear(
                    self, _PACKED_QKV_ATTR, (self.q_proj, self.k_proj, self.v_proj), hidden_states
                )
                if is_fusable_lora_linear(self.q_proj, hidden_states)
                else None
            )
            if packed_qkv is not None:
                q_flat, k_flat, v_flat = packed_qkv
                q_bshd = q_flat.view(hidden_shape)
                k_bshd = k_flat.view(hidden_shape)
                value_states = v_flat.view(hidden_shape).transpose(1, 2)
            else:
                q_bshd = fused_lora_linear(self.q_proj, hidden_states).view(hidden_shape)
                k_bshd = fused_lora_linear(self.k_proj, hidden_states).view(hidden_shape)
                value_states = fused_lora_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)
            gate_logits = None

        if _supports_fused_qk_norm_scale_rope(self, q_bshd, k_bshd, position_embeddings):
            cos, sin = position_embeddings if position_embeddings is not None else (None, None)
            query_states, key_states = fused_qk_norm_scale_rope(
                q_bshd, k_bshd, cos, sin, self.qk_scale_factor, self.qk_norm.eps
            )
            region = active_tape_sac_region()
            if region is not None and cache is None:
                if region.dry_run:
                    region.register_many((query_states, key_states), None)
                    region.record_dry_run_saved(query_states)
                    region.record_dry_run_saved(key_states)
                else:
                    qb_ref = q_bshd.detach()
                    kb_ref = k_bshd.detach()
                    cos_ref = None if cos is None else cos.detach()
                    sin_ref = None if sin is None else sin.detach()
                    qk_scale = self.qk_scale_factor
                    qk_eps = self.qk_norm.eps
                    region.register_many(
                        (query_states, key_states),
                        lambda qb=qb_ref, kb=kb_ref, c=cos_ref, s=sin_ref, sc=qk_scale, ep=qk_eps: (
                            fused_qk_norm_scale_rope(qb, kb, c, s, sc, ep)
                        ),
                    )
        else:
            query_states = self.qk_norm(q_bshd.transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k_bshd.transpose(1, 2))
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

        if gate_logits is None:
            gate_logits = fused_lora_linear(self.gate_proj, hidden_states)
        if _supports_fused_o_norm_sigmoid_mul(self.o_norm, attn_output, gate_logits):
            attn_raw = attn_output
            attn_output = fused_rms_norm_sigmoid_mul(attn_raw, gate_logits, self.o_norm.eps)
            region = active_tape_sac_region()
            if region is not None:
                if region.dry_run:
                    region.register(attn_output, None)
                else:
                    ao_ref = attn_raw.detach()
                    gl_ref = gate_logits.detach()
                    o_eps = float(self.o_norm.eps)
                    region.register(
                        attn_output, lambda a=ao_ref, g=gl_ref, ep=o_eps: fused_rms_norm_sigmoid_mul(a, g, ep)
                    )
        else:
            attn_output = self.o_norm(attn_output)
            if (
                attn_output.is_cuda
                and attn_output.dtype in _FUSED_DTYPES
                and gate_logits.dtype == attn_output.dtype
                and not hasattr(attn_output, "to_local")
                and not hasattr(gate_logits, "to_local")
            ):
                attn_raw = attn_output
                attn_output = fused_sigmoid_mul(attn_raw, gate_logits)
                region = active_tape_sac_region()
                if region is not None:
                    if region.dry_run:
                        region.register(attn_output, None)
                    else:
                        ao_ref = attn_raw.detach()
                        gl_ref = gate_logits.detach()
                        region.register(attn_output, lambda a=ao_ref, g=gl_ref: fused_sigmoid_mul(a, g))
            else:
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = attn_output * torch.sigmoid(gate_logits)
        attn_output = fused_lora_linear(self.o_proj, attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _register_spark_centered_norm_recipe(
    region: TapeSACRegion,
    norm: nn.Module,
    x_in: torch.Tensor,
    x_out: torch.Tensor,
) -> None:
    if not (
        isinstance(norm, modeling_muse_spark.MuseSparkTextCenteredRMSNorm)
        and "forward" not in norm.__dict__
        and not _has_hooks(norm)
        and not hasattr(norm.weight, "to_local")
        and x_in.is_cuda
        and x_in.dtype in _FUSED_DTYPES
        and norm.weight.dtype in _FUSED_DTYPES
    ):
        return
    if region.dry_run:
        region.register(x_out, None)
        return
    x_handle = region.capture(x_in)
    w_ref = norm.weight.detach()
    eps = float(norm.eps)
    region.register(
        x_out,
        lambda xh=x_handle, w=w_ref, e=eps: centered_rms_norm(xh.materialize(), w, e, add_in_weight_dtype=True),
        deps=(x_handle,),
    )


def _run_spark_mlp_subblock(layer: nn.Module, residual: torch.Tensor) -> torch.Tensor:
    hidden_states = layer.pre_feedforward_layernorm(residual)
    hidden_states = layer.mlp(hidden_states)
    post_ffn_norm = layer.post_feedforward_layernorm
    ffn_gate = layer.post_feedforward_residual_gate
    if _supports_spark_ffn_post_fuse(post_ffn_norm, ffn_gate, residual, hidden_states):
        return input_scaled_rms_norm_residual_gate(
            residual,
            hidden_states,
            post_ffn_norm.weight,
            ffn_gate.gate,
            post_ffn_norm.eps,
            ffn_gate.temperature,
            ffn_gate.eps,
        )
    hidden_states = post_ffn_norm(hidden_states)
    return ffn_gate(residual, hidden_states)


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

        cal_ctx = active_calibration_probe()
        tier = layer_tape_sac_tier(self)
        ctrl = active_tape_sac_controller()
        if cal_ctx is None and ctrl is not None and tier != LayerTier.TIER_F:
            tier = ctrl.maybe_trigger_emergency_brake(self)

        # Tier-2: Attention uncheckpointed under Tier-1 eviction; MLP/MoE sub-block checkpointed via scoped checkpoint
        # (preserving EP RecomputeScope around ``self.mlp``).
        if cal_ctx is None and tier == LayerTier.TIER_2 and self.training and torch.is_grad_enabled():
            with TapeSACRegion(dry_run=False) as region:
                residual = hidden_states
                region.mark_kept(residual)
                x_norm = self.input_layernorm(residual)
                _register_spark_centered_norm_recipe(region, self.input_layernorm, residual, x_norm)
                attn_out, _ = self.self_attn(
                    hidden_states=x_norm,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                region.end_subblock()
                attn_normed = self.post_attention_layernorm(attn_out)
                residual = self.post_attention_residual_gate(residual, attn_normed)
            if can_checkpoint_subblock(self, residual):
                return self._gradient_checkpointing_func(functools.partial(_run_spark_mlp_subblock, self), residual)
            return _run_spark_mlp_subblock(self, residual)

        # Tier-1 (active eviction) or Step 2 dry-run calibration probe.
        region_ctx: TapeSACRegion | None = None
        if cal_ctx is not None:
            region_ctx = cal_ctx.region
        elif tier == LayerTier.TIER_1 and self.training and torch.is_grad_enabled():
            region_ctx = TapeSACRegion(dry_run=False)

        if region_ctx is not None:
            with region_ctx as region:
                residual = hidden_states
                region.mark_kept(residual)
                hidden_states = self.input_layernorm(residual)
                _register_spark_centered_norm_recipe(region, self.input_layernorm, residual, hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                if cal_ctx is not None:
                    cal_ctx.mark_attention_end()
                else:
                    region.end_subblock()
                post_attn_norm = self.post_attention_layernorm
                attn_gate = self.post_attention_residual_gate
                pre_ffn_norm = self.pre_feedforward_layernorm
                if _supports_spark_attn_post_fuse(post_attn_norm, attn_gate, pre_ffn_norm, residual, hidden_states):
                    residual, hidden_states = rms_norm_residual_gate_and_centered_norm(
                        residual,
                        hidden_states,
                        attn_gate.gate,
                        pre_ffn_norm.weight,
                        post_attn_norm.eps,
                        attn_gate.temperature,
                        attn_gate.eps,
                        pre_ffn_norm.eps,
                    )
                else:
                    hidden_states = post_attn_norm(hidden_states)
                    hidden_states = attn_gate(residual, hidden_states)
                    residual = hidden_states
                    hidden_states = pre_ffn_norm(hidden_states)
                    _register_spark_centered_norm_recipe(region, pre_ffn_norm, residual, hidden_states)

                hidden_states = self.mlp(hidden_states)
                post_ffn_norm = self.post_feedforward_layernorm
                ffn_gate = self.post_feedforward_residual_gate
                if _supports_spark_ffn_post_fuse(post_ffn_norm, ffn_gate, residual, hidden_states):
                    hidden_states = input_scaled_rms_norm_residual_gate(
                        residual,
                        hidden_states,
                        post_ffn_norm.weight,
                        ffn_gate.gate,
                        post_ffn_norm.eps,
                        ffn_gate.temperature,
                        ffn_gate.eps,
                    )
                else:
                    hidden_states = post_ffn_norm(hidden_states)
                    hidden_states = ffn_gate(residual, hidden_states)
                return hidden_states

        # Tier-0 (plain uncheckpointed) or Tier-F (outer GradientCheckpointingLayer checkpoints whole layer).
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
        attn_gate = self.post_attention_residual_gate
        pre_ffn_norm = self.pre_feedforward_layernorm
        if _supports_spark_attn_post_fuse(post_attn_norm, attn_gate, pre_ffn_norm, residual, hidden_states):
            residual, hidden_states = rms_norm_residual_gate_and_centered_norm(
                residual,
                hidden_states,
                attn_gate.gate,
                pre_ffn_norm.weight,
                post_attn_norm.eps,
                attn_gate.temperature,
                attn_gate.eps,
                pre_ffn_norm.eps,
            )
        else:
            hidden_states = post_attn_norm(hidden_states)
            hidden_states = attn_gate(residual, hidden_states)
            residual = hidden_states
            hidden_states = pre_ffn_norm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        post_ffn_norm = self.post_feedforward_layernorm
        ffn_gate = self.post_feedforward_residual_gate
        if _supports_spark_ffn_post_fuse(post_ffn_norm, ffn_gate, residual, hidden_states):
            hidden_states = input_scaled_rms_norm_residual_gate(
                residual,
                hidden_states,
                post_ffn_norm.weight,
                ffn_gate.gate,
                post_ffn_norm.eps,
                ffn_gate.temperature,
                ffn_gate.eps,
            )
        else:
            hidden_states = post_ffn_norm(hidden_states)
            hidden_states = ffn_gate(residual, hidden_states)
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
        valid_label_indices = kwargs.pop("valid_label_indices", None)
        tokens = infer_batch_tokens(input_ids, inputs_embeds)
        is_multimodal = (
            pixel_values is not None
            or pixel_values_videos is not None
            or input_values is not None
            or mm_encoder_outputs is not None
        )
        tape_sac = get_tape_sac_controller(self)
        if not can_fuse_lm_head(
            self,
            labels=labels,
            use_cache=use_cache,
            cache=cache,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
            inputs_embeds=inputs_embeds,
        ):
            with tape_sac.step_context(tokens=tokens, is_multimodal=is_multimodal):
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

        # Compact masked tokens before the backbone so CUDA nonzero does not drain a deep decoder queue.
        if shift_labels is None:
            shift_labels = shift_causal_labels(labels, ignore_index=ignore_index)
            if (
                valid_label_indices is not None
                and ignore_index == LABEL_IGNORE_INDEX
                and isinstance(valid_label_indices, torch.Tensor)
                and valid_label_indices.ndim == 1
                and valid_label_indices.dtype == torch.int64
            ):
                valid_idx = None if valid_label_indices.shape[0] == shift_labels.numel() else valid_label_indices
            else:
                valid_idx = resolve_valid_label_indices(shift_labels, ignore_index=ignore_index)
        else:
            valid_idx = resolve_valid_label_indices(shift_labels, ignore_index=ignore_index)

        with tape_sac.step_context(tokens=tokens, is_multimodal=is_multimodal):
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

        shift_labels = shift_labels.to(hidden_states.device)
        if valid_idx is not None:
            valid_idx = valid_idx.to(hidden_states.device)
        loss, token_accuracy = fused_softcap_linear_cross_entropy(
            hidden_states,
            self.lm_head.weight,
            shift_labels,
            logit_scale=text_cfg.output_multiplier,
            softcap=text_cfg.final_logit_softcapping,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            valid_idx=valid_idx,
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
    layer_fuse_layouts: set[tuple] = set()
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
        elif isinstance(module, modeling_muse_spark.MuseSparkTextDecoderLayer):
            w = _local_tensor(module.pre_feedforward_layernorm.weight)
            g = _local_tensor(module.post_attention_residual_gate.gate)
            if w.dtype in _FUSED_DTYPES and g.dtype in _FUSED_DTYPES:
                dev = w.device if w.device.type == "cuda" else default_device
                layer_fuse_layouts.add(
                    (
                        dev,
                        w.dtype,
                        g.dtype,
                        w.shape[-1],
                        float(module.post_attention_layernorm.eps),
                        float(module.pre_feedforward_layernorm.eps),
                        float(module.post_attention_residual_gate.temperature),
                        float(module.post_attention_residual_gate.eps),
                    )
                )
        elif (
            isinstance(module, modeling_muse_spark.MuseSparkTextAttention)
            and hasattr(module, "q_proj")
            and hasattr(module, "k_proj")
        ):
            q_w = _proj_weight(module.q_proj)
            k_w = _proj_weight(module.k_proj)
            if q_w.dtype in _FUSED_DTYPES:
                dev = q_w.device if q_w.device.type == "cuda" else default_device
                num_q_heads = q_w.shape[0] // module.head_dim
                num_kv_heads = k_w.shape[0] // module.head_dim
                qk_eps = float(getattr(module.qk_norm, "eps", 1e-6))
                o_eps = float(getattr(module.o_norm, "eps", 1e-6))
                qk_scale = float(getattr(module, "qk_scale_factor", 1.0))
                attn_layouts.add((dev, q_w.dtype, num_q_heads, num_kv_heads, module.head_dim, qk_scale, qk_eps, o_eps))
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

    if not (centered_layouts or scaled_layouts or gate_layouts or layer_fuse_layouts or attn_layouts or head_layout):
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
    for device, w_dtype, g_dtype, hidden_size, post_eps, pre_eps, temperature, gate_eps in sorted(
        layer_fuse_layouts, key=str
    ):
        gate_dtypes = sorted({dt for _, dt in _param_dtype_pairs(g_dtype)}, key=str)
        for act_dtype, weight_dtype in _param_dtype_pairs(w_dtype):
            for gate_dt in gate_dtypes:
                warm_spark_decoder_layer_fused_kernels(
                    device, act_dtype, weight_dtype, gate_dt, hidden_size, post_eps, pre_eps, temperature, gate_eps
                )
    lora_warm_targets: set[tuple[torch.device, torch.dtype]] = set()
    for device, dtype, num_q_heads, num_kv_heads, head_dim, qk_scale, qk_eps, o_eps in sorted(attn_layouts, key=str):
        for act_dtype in sorted({dtype, torch.bfloat16}, key=str):
            warm_qk_norm_scale_rope_kernels(device, act_dtype, num_q_heads, num_kv_heads, head_dim, qk_scale, qk_eps)
            warm_rms_norm_sigmoid_mul_kernels(device, act_dtype, num_q_heads, head_dim, o_eps)
            warm_rope_and_sigmoid_mul_kernels(device, act_dtype, num_q_heads, num_kv_heads, head_dim)
            lora_warm_targets.add((device, act_dtype))
    for device, act_dtype in sorted(lora_warm_targets, key=str):
        warm_fused_lora_kernels(device, act_dtype, ranks=(32, 64), branch_counts=(1, 2, 3, 4))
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
    layer_cls = modeling_muse_spark.MuseSparkTextDecoderLayer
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
        patch_layer_forward(layer_cls, _build_decoder_layer_forward(layer_cls.forward))
        patch_layer_forward(head_cls, _build_conditional_generation_forward(head_cls.forward))
        head_cls._accepts_valid_label_indices = True
        if is_global_main_process():
            logger.info(
                "Patched Muse Spark norms, residual gates, QK-RoPE, LoRA, o_norm gating, and fused softcap LM head"
            )

    register_kernel_warmup(warm_muse_spark_kernels)
