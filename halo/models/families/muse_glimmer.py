"""Muse Glimmer CUDA kernel patches: centered RMSNorm (with post-sublayer residual + pre-FFN norm fusion), native
F.rms_norm, zero-copy QK-norm/scale/RoPE, fused SwiGLU, zero-cast LoRA linear, strided sigmoid attention gating, and
compacted big-chunk softcapped linear cross-entropy. CPU and fp64 calls delegate straight to upstream transformers."""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention as fa_integrations
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.checkpoint_regions import active_tape_sac_region
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.fused_lora import (
    fused_lora_linear,
    is_fusable_lora_linear,
    try_fused_packed_lora_linear,
    warm_fused_lora_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.sm90_fp8_lora import stamp_decoder_layer_indices
from halo.kernels.muse_ops import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_and_norm,
    fused_qk_norm_scale_rope,
    fused_rope,
    fused_sigmoid_mul,
    warm_centered_rms_norm_kernels,
    warm_qk_norm_scale_rope_kernels,
    warm_rope_and_sigmoid_mul_kernels,
)
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    can_fuse_lm_head,
    fused_softcap_linear_cross_entropy,
    resolve_valid_label_indices,
    shift_causal_labels,
    warm_softcap_cross_entropy_kernels,
)
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.cuda_graph_blocks import (
    active_static_graph_runner,
    get_or_create_static_graph_runner,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.tape_sac import (
    LayerTier,
    TapeSACRegion,
    active_calibration_probe,
    active_tape_sac_controller,
    get_tape_sac_controller,
    infer_batch_tokens,
    layer_tape_sac_tier,
    muse_glimmer_inverted_tier2_env_enabled,
    run_tier2_subblock_forward,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_fused"
_SILU_ATTR = "_halo_muse_glimmer_is_silu"
_PACKED_MLP_ATTR = "_halo_packed_mlp_base"
_PACKED_QKVG_ATTR = "_halo_packed_qkvg_base"
_PACKED_QKV_ATTR = "_halo_packed_qkv_base"
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_QK_ROPE_DIM = 512
_SILU_COMBINE = GluCombine.silu()


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def _supports_centered_norm_add(norm: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> bool:
    return (
        isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and "forward" not in norm.__dict__
        and not _has_hooks(norm)
        and not hasattr(norm.weight, "to_local")
        and not hasattr(residual, "to_local")
        and not hasattr(hidden_states, "to_local")
        and hidden_states.is_cuda
        and residual.is_cuda
        and residual.device == hidden_states.device
        and residual.shape == hidden_states.shape
        and hidden_states.dtype == residual.dtype
        and hidden_states.dtype in _FUSED_DTYPES
        and norm.weight.dtype in _FUSED_DTYPES
    )


def _supports_centered_norm_add_and_norm(
    post_norm: nn.Module, pre_norm: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor
) -> bool:
    return _supports_centered_norm_add(post_norm, residual, hidden_states) and (
        isinstance(pre_norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and "forward" not in pre_norm.__dict__
        and not _has_hooks(pre_norm)
        and not hasattr(pre_norm.weight, "to_local")
        and pre_norm.weight.dtype in _FUSED_DTYPES
    )


def _supports_fused_qk_norm_scale_rope(
    attn: nn.Module,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> bool:
    qk_norm = getattr(attn, "qk_norm", None)
    if (
        not isinstance(qk_norm, modeling_muse_glimmer.MuseGlimmerRMSNorm)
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
        gate_up = try_fused_packed_lora_linear(
            self, _PACKED_MLP_ATTR, (self.gate_proj, self.up_proj), x, return_packed=True
        )
        if gate_up is not None:
            region = active_tape_sac_region()
            if region is not None:
                region.register_offload(gate_up)
            down_in = _SILU_COMBINE.packed(gate_up)
            if region is not None:
                if region.dry_run:
                    region.register(down_in, None)
                else:
                    gu_handle = region.capture(gate_up)
                    region.register(
                        down_in,
                        lambda gh=gu_handle: _SILU_COMBINE.packed(gh.materialize()),
                        deps=(gu_handle,),
                    )
            return fused_lora_linear(self.down_proj, down_in)
        gate = fused_lora_linear(self.gate_proj, x)
        up = fused_lora_linear(self.up_proj, x)
        if hasattr(gate, "to_local") or hasattr(up, "to_local"):
            return fused_lora_linear(self.down_proj, self.act_fn(gate) * up)
        down_in = _SILU_COMBINE(gate, up)
        region = active_tape_sac_region()
        if region is not None:
            if region.dry_run:
                region.register(down_in, None)
            else:
                g_ref = gate.detach()
                u_ref = up.detach()
                region.register(down_in, lambda g=g_ref, u=u_ref: _SILU_COMBINE(g, u))
        return fused_lora_linear(self.down_proj, down_in)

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

        region = active_tape_sac_region()
        if region is not None:
            packed_qkvg_raw = try_fused_packed_lora_linear(
                self,
                _PACKED_QKVG_ATTR,
                (self.q_proj, self.k_proj, self.v_proj, self.gate_proj),
                hidden_states,
                return_packed=True,
            )
            if packed_qkvg_raw is not None:
                region.register_offload(packed_qkvg_raw)
                q_w = _proj_weight(self.q_proj).shape[0]
                k_w = _proj_weight(self.k_proj).shape[0]
                v_w = _proj_weight(self.v_proj).shape[0]
                g_w = _proj_weight(self.gate_proj).shape[0]
                packed_qkvg = packed_qkvg_raw.split((q_w, k_w, v_w, g_w), dim=-1)
            else:
                packed_qkvg = None
        else:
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
                    qb_handle = region.capture(q_bshd)
                    kb_handle = region.capture(k_bshd)
                    cos_ref = None if cos is None else cos.detach()
                    sin_ref = None if sin is None else sin.detach()
                    qk_scale = self.qk_scale_factor
                    qk_eps = self.qk_norm.eps
                    region.register_many(
                        (query_states, key_states),
                        lambda qb=qb_handle, kb=kb_handle, c=cos_ref, s=sin_ref, sc=qk_scale, ep=qk_eps: (
                            fused_qk_norm_scale_rope(qb.materialize(), kb.materialize(), c, s, sc, ep)
                        ),
                        deps=(qb_handle, kb_handle),
                    )
        else:
            query_states = self.qk_norm(q_bshd.transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k_bshd.transpose(1, 2))
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )

        fa_region = active_tape_sac_region()
        min_attn_offload = (
            q_bshd.numel() * q_bshd.element_size() // 2 if (fa_region is not None and cache is None) else 0
        )
        if fa_region is not None and min_attn_offload > 0 and not fa_region.dry_run:
            with fa_region.auto_offload_large(min_bytes=min_attn_offload):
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
        else:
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
            if fa_region is not None and fa_region.dry_run and cache is None:
                fa_region.register_offload(attn_output)

        if gate_logits is None:
            gate_logits = fused_lora_linear(self.gate_proj, hidden_states)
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
                    ao_handle = region.capture(attn_raw)
                    gl_handle = region.capture(gate_logits)
                    region.register(
                        attn_output,
                        lambda a=ao_handle, g=gl_handle: fused_sigmoid_mul(a.materialize(), g.materialize()),
                        deps=(ao_handle, gl_handle),
                    )
        else:
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate_logits)
        attn_output = fused_lora_linear(self.o_proj, attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _register_glimmer_centered_norm_recipe(
    region: TapeSACRegion,
    norm: nn.Module,
    x_in: torch.Tensor,
    x_out: torch.Tensor,
) -> None:
    if not (
        isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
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
        lambda xh=x_handle, w=w_ref, e=eps: centered_rms_norm(xh.materialize(), w, e, add_in_weight_dtype=False),
        deps=(x_handle,),
    )


def _glimmer_post_norm_residual_add(
    norm: nn.Module, residual: torch.Tensor, sublayer_out: torch.Tensor
) -> torch.Tensor:
    if _supports_centered_norm_add(norm, residual, sublayer_out):
        return centered_rms_norm_residual_add(residual, sublayer_out, norm.weight, norm.eps, add_in_weight_dtype=False)
    return residual + norm(sublayer_out)


def _can_use_glimmer_graph_split(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    cache,
    kwargs: dict,
) -> bool:
    if (
        cache is not None
        or kwargs.get("output_attentions", False)
        or not layer.training
        or not torch.is_grad_enabled()
        or not hidden_states.is_cuda
        or hidden_states.dtype not in _FUSED_DTYPES
        or hasattr(hidden_states, "to_local")
        or _has_hooks(layer)
        or _has_hooks(layer.self_attn)
        or _has_hooks(layer.mlp)
        or "forward" in layer.self_attn.__dict__
        or not getattr(type(layer.self_attn).forward, _PATCHED_ATTR, False)
    ):
        return False
    attn = layer.self_attn
    qk_norm = getattr(attn, "qk_norm", None)
    if (
        not isinstance(qk_norm, modeling_muse_glimmer.MuseGlimmerRMSNorm)
        or qk_norm.with_scale
        or "forward" in qk_norm.__dict__
        or _has_hooks(qk_norm)
        or attn.head_dim <= 0
        or attn.head_dim > _MAX_QK_ROPE_DIM
        or attn.head_dim % 2 != 0
    ):
        return False
    if position_embeddings is None:
        return True
    cos, sin = position_embeddings
    return (
        cos.is_cuda
        and sin.is_cuda
        and cos.device == hidden_states.device
        and sin.device == hidden_states.device
        and cos.dtype in _FUSED_DTYPES
        and sin.dtype in _FUSED_DTYPES
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[0] in (1, hidden_states.shape[0])
        and sin.shape[0] in (1, hidden_states.shape[0])
        and cos.shape[1] in (1, hidden_states.shape[1])
        and sin.shape[1] in (1, hidden_states.shape[1])
        and cos.shape[2] == attn.head_dim
        and sin.shape[2] == attn.head_dim
        and not cos.requires_grad
        and not sin.requires_grad
        and not hasattr(cos, "to_local")
        and not hasattr(sin, "to_local")
    )


def _run_glimmer_attn_pre(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-shape Subgraph A: ``input_layernorm -> packed QKVG-LoRA -> fused QK-norm/scale/(RoPE|NoPE)``."""
    x_norm = layer.input_layernorm(hidden_states)
    attn = layer.self_attn
    input_shape = x_norm.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    packed_qkvg = try_fused_packed_lora_linear(
        attn, _PACKED_QKVG_ATTR, (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj), x_norm
    )
    if packed_qkvg is not None:
        q_flat, k_flat, v_flat, gate_logits = packed_qkvg
    else:
        packed_qkv = (
            try_fused_packed_lora_linear(attn, _PACKED_QKV_ATTR, (attn.q_proj, attn.k_proj, attn.v_proj), x_norm)
            if is_fusable_lora_linear(attn.q_proj, x_norm)
            else None
        )
        if packed_qkv is not None:
            q_flat, k_flat, v_flat = packed_qkv
        else:
            q_flat = fused_lora_linear(attn.q_proj, x_norm)
            k_flat = fused_lora_linear(attn.k_proj, x_norm)
            v_flat = fused_lora_linear(attn.v_proj, x_norm)
        gate_logits = fused_lora_linear(attn.gate_proj, x_norm)
    q_bshd = q_flat.view(hidden_shape)
    k_bshd = k_flat.view(hidden_shape)
    value_states = v_flat.view(hidden_shape).transpose(1, 2)
    query_states, key_states = fused_qk_norm_scale_rope(
        q_bshd, k_bshd, cos, sin, attn.qk_scale_factor, attn.qk_norm.eps
    )
    return query_states, key_states, value_states, gate_logits


def _run_glimmer_attention_core(
    attn: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
) -> torch.Tensor:
    """Dynamic FlashAttention seam outside static CUDA Graphs (preserves variable per-batch ``cu_seqlens``)."""
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, _ = attention_interface(
        attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=attn.attention_dropout if attn.training else 0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        **kwargs,
    )
    return attn_output


def _run_glimmer_post_attn_mlp(
    layer: nn.Module,
    residual: torch.Tensor,
    attn_output: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Static-shape Subgraph B: ``sigmoid_gate -> o_proj -> res_add_norm -> MLP -> res_add_norm``."""
    attn = layer.self_attn
    if (
        attn_output.is_cuda
        and attn_output.dtype in _FUSED_DTYPES
        and gate_logits.dtype == attn_output.dtype
        and not hasattr(attn_output, "to_local")
        and not hasattr(gate_logits, "to_local")
    ):
        attn_gated = fused_sigmoid_mul(attn_output, gate_logits)
    else:
        attn_gated = attn_output.reshape(*residual.shape[:-1], -1).contiguous() * torch.sigmoid(gate_logits)
    hidden_states = fused_lora_linear(attn.o_proj, attn_gated)
    post_attn_norm = layer.post_attention_layernorm
    pre_ffn_norm = layer.pre_feedforward_layernorm
    if _supports_centered_norm_add_and_norm(post_attn_norm, pre_ffn_norm, residual, hidden_states):
        residual, hidden_states = centered_rms_norm_residual_add_and_norm(
            residual,
            hidden_states,
            post_attn_norm.weight,
            post_attn_norm.eps,
            pre_ffn_norm.weight,
            pre_ffn_norm.eps,
            add_in_weight_dtype=False,
        )
    else:
        if _supports_centered_norm_add(post_attn_norm, residual, hidden_states):
            hidden_states = centered_rms_norm_residual_add(
                residual, hidden_states, post_attn_norm.weight, post_attn_norm.eps, add_in_weight_dtype=False
            )
        else:
            hidden_states = residual + post_attn_norm(hidden_states)
        residual = hidden_states
        hidden_states = pre_ffn_norm(hidden_states)

    hidden_states = layer.mlp(hidden_states)
    post_ffn_norm = layer.post_feedforward_layernorm
    if _supports_centered_norm_add(post_ffn_norm, residual, hidden_states):
        return centered_rms_norm_residual_add(
            residual, hidden_states, post_ffn_norm.weight, post_ffn_norm.eps, add_in_weight_dtype=False
        )
    return residual + post_ffn_norm(hidden_states)


_FLASH_GRAPH_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_USE_TOP_LEFT_MASK = bool(getattr(fa_integrations, "_use_top_left_mask", False))


def _run_glimmer_direct_bshd_fa(
    attn: nn.Module,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
) -> torch.Tensor:
    """Direct dense/sliding BSHD FlashAttention dispatch with zero ``cu_seqlens`` or host syncs for full-layer
    CUDA Graph capture across Muse Glimmer's 3:1 sliding-window and full-attention layers."""
    dropout = attn.attention_dropout if attn.training else 0.0
    target_dtype = fa_integrations.get_target_dtype(q_bshd, attn)
    return flash_utils._flash_attention_forward(
        q_bshd,
        k_bshd,
        v_bshd,
        None,
        query_length=q_bshd.shape[1],
        is_causal=getattr(attn, "is_causal", True),
        dropout=dropout,
        softmax_scale=attn.scaling,
        sliding_window=getattr(attn, "sliding_window", None),
        softcap=None,
        use_top_left_mask=_USE_TOP_LEFT_MASK,
        target_dtype=target_dtype,
        attn_implementation=attn.config._attn_implementation,
        layer_idx=getattr(attn, "layer_idx", None),
    )


def _run_glimmer_full_layer_dense_fa(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    """Full ``MuseGlimmerDecoderLayer`` path capturing pre-attn, dense/sliding FA3, and post-attn+MLP in one graph."""
    q_bhsd, k_bhsd, v_bhsd, gate_logits = _run_glimmer_attn_pre(layer, hidden_states, cos, sin)
    attn_out = _run_glimmer_direct_bshd_fa(
        layer.self_attn,
        q_bhsd.transpose(1, 2),
        k_bhsd.transpose(1, 2),
        v_bhsd.transpose(1, 2),
    )
    return _run_glimmer_post_attn_mlp(layer, hidden_states, attn_out, gate_logits)


def _build_glimmer_graph_layer_fns(layer: nn.Module, has_rope: bool):
    attn = layer.self_attn
    if has_rope:

        def _fn_a(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
            return _run_glimmer_attn_pre(layer, x, cos, sin)
    else:

        def _fn_a(x: torch.Tensor):
            return _run_glimmer_attn_pre(layer, x, None, None)

    def _fn_b(residual: torch.Tensor, attn_out: torch.Tensor, gate_logits: torch.Tensor):
        return _run_glimmer_post_attn_mlp(layer, residual, attn_out, gate_logits)

    mods_a = (layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
    mods_b = (
        attn.o_proj,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.mlp,
        layer.post_feedforward_layernorm,
    )
    return _fn_a, mods_a, _fn_b, mods_b


def _build_glimmer_full_graph_layer_fn(layer: nn.Module, has_rope: bool):
    attn = layer.self_attn
    if has_rope:

        def _fn_full(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            return _run_glimmer_full_layer_dense_fa(layer, x, cos, sin)
    else:

        def _fn_full(x: torch.Tensor) -> torch.Tensor:
            return _run_glimmer_full_layer_dense_fa(layer, x, None, None)

    mods_full = (
        layer.input_layernorm,
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.gate_proj,
        attn.o_proj,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.mlp,
        layer.post_feedforward_layernorm,
    )
    return _fn_full, mods_full


def _is_single_row_unpadded_varlen(
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    kwargs: dict,
) -> bool:
    """Zero-sync detector for single-row unpadded collator outputs (``single_row_varlen_kwargs`` / single-doc
    flattening): those collators already verified all-ones ``attention_mask`` and zero position restarts on CPU before
    emitting shared ``cu_seq_lens_q is cu_seq_lens_k`` of length 2 with Python-int ``max_length_q == seq_len``."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if not (
        batch_size == 1
        and seq_len > 0
        and isinstance(cu_q, torch.Tensor)
        and cu_q.ndim == 1
        and cu_q.numel() == 2
        and (cu_k is None or cu_k is cu_q)
        and type(max_q) is int
        and max_q == seq_len
        and (max_k is None or (type(max_k) is int and max_k == seq_len))
    ):
        return False
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.ndim != 2
            or attention_mask.shape != (1, seq_len)
        ):
            return False
        if not attention_mask.is_cuda and not bool((attention_mask != 0).all()):
            return False
    if position_ids is not None:
        if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2 or position_ids.shape != (1, seq_len):
            return False
        if not position_ids.is_cuda and seq_len > 1 and bool((position_ids[:, 1:] == 0).any()):
            return False
    return True


def _uses_long_global_attention(layer: nn.Module, *, seq_len: int) -> bool:
    attn = layer.self_attn
    window = getattr(attn.config, "sliding_window", None)
    return window is not None and seq_len > window and attn.sliding_window is None


def _is_glimmer_uniform_causal_batch(
    layers: Sequence[nn.Module],
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    kwargs: dict,
) -> bool:
    """Whether a ``MuseGlimmer`` batch is strictly uniform causal (no padding zeros, no multi-document resets, no
    tree-attn/softcap/s_aux/dropout) so dense/sliding FlashAttention can be captured inside full-layer graphs."""
    if (
        batch_size <= 0
        or seq_len <= 0
        or not layers
        or TREE_ATTENTION_KEY in kwargs
        or kwargs.get("output_attentions", False)
        or kwargs.get("s_aux") is not None
        or kwargs.get("softcap") is not None
        or kwargs.get("is_causal") is False
    ):
        return False
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            return False
        impl = getattr(getattr(attn, "config", None), "_attn_implementation", None)
        sw = getattr(attn, "sliding_window", None)
        if (
            impl not in _FLASH_GRAPH_IMPLS
            or not getattr(attn, "is_causal", True)
            or (attn.training and float(getattr(attn, "attention_dropout", 0.0)) != 0.0)
            or (sw is not None and (not isinstance(sw, int) or sw <= 0))
            or _has_hooks(layer)
            or _has_hooks(attn)
            or _has_hooks(layer.mlp)
            or "forward" in attn.__dict__
            or not getattr(type(attn).forward, _PATCHED_ATTR, False)
        ):
            return False

    if _is_single_row_unpadded_varlen(batch_size, seq_len, attention_mask, position_ids, kwargs):
        return True

    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")

    # Collect device-side boolean checks so arbitrary CUDA batches pay at most ONE 1-byte sync before backbone forward.
    device_checks: list[torch.Tensor] = []

    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.ndim != 2
            or attention_mask.shape != (batch_size, seq_len)
        ):
            return False
        device_checks.append((attention_mask != 0).all())

    if cu_q is not None or cu_k is not None:
        if cu_q is None:
            return False
        if not isinstance(cu_q, torch.Tensor) or cu_q.ndim != 1 or cu_q.numel() != batch_size + 1:
            return False
        if cu_k is not None and (
            not isinstance(cu_k, torch.Tensor) or cu_k.ndim != 1 or cu_k.numel() != batch_size + 1
        ):
            return False
        for m_val in (kwargs.get("max_length_q"), kwargs.get("max_length_k")):
            if m_val is None:
                continue
            if isinstance(m_val, torch.Tensor):
                device_checks.append((m_val == seq_len).all())
            elif int(m_val) != seq_len:
                return False
        expected = torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=cu_q.device, dtype=cu_q.dtype)
        device_checks.append((cu_q == expected).all())
        if cu_k is not None and cu_k is not cu_q:
            expected_k = (
                expected
                if (cu_k.device == expected.device and cu_k.dtype == expected.dtype)
                else torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=cu_k.device, dtype=cu_k.dtype)
            )
            device_checks.append((cu_k == expected_k).all())

    if position_ids is not None:
        if (
            not isinstance(position_ids, torch.Tensor)
            or position_ids.ndim != 2
            or position_ids.shape[-1] != seq_len
            or position_ids.shape[0] not in (1, batch_size)
        ):
            return False
        device_checks.append((position_ids[:, 0] == 0).all())
        if seq_len > 1:
            device_checks.append((position_ids[:, 1:] == position_ids[:, :-1] + 1).all())

    if device_checks:
        by_device: dict[torch.device, list[torch.Tensor]] = {}
        for chk in device_checks:
            by_device.setdefault(chk.device, []).append(chk.reshape(()))
        for chks in by_device.values():
            combined = chks[0] if len(chks) == 1 else torch.stack(chks).all()
            if not bool(combined.item()):
                return False

    return True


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

        # Tier-2: sub-block selective checkpointing (MLP-checkpointed by default, or Attention-checkpointed when
        # ``HALO_MUSE_GLIMMER_INVERTED_TIER2=1``).
        if cal_ctx is None and tier == LayerTier.TIER_2 and self.training and torch.is_grad_enabled():
            output = run_tier2_subblock_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inverted=muse_glimmer_inverted_tier2_env_enabled(),
                post_norm_add_fn=_glimmer_post_norm_residual_add,
                register_norm_recipe_fn=_register_glimmer_centered_norm_recipe,
                **kwargs,
            )
            if ctrl is not None:
                ctrl.attach_offload_backward_hook(self, output)
            return output

        # Tier-1 / Tier-1-Offload (active eviction + optional async gate_up offload) or Step 2 dry-run calibration.
        region_ctx: TapeSACRegion | None = None
        if cal_ctx is not None:
            region_ctx = cal_ctx.region
        elif tier in (LayerTier.TIER_1, LayerTier.TIER_1_OFFLOAD) and self.training and torch.is_grad_enabled():
            region_ctx = ctrl.open_layer_region(self) if ctrl is not None else TapeSACRegion(dry_run=False)

        if region_ctx is not None:
            with region_ctx as region:
                residual = hidden_states
                region.mark_kept(residual)
                hidden_states = self.input_layernorm(residual)
                _register_glimmer_centered_norm_recipe(region, self.input_layernorm, residual, hidden_states)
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
                region.register_offload(hidden_states)
                post_attn_norm = self.post_attention_layernorm
                pre_ffn_norm = self.pre_feedforward_layernorm
                if _supports_centered_norm_add_and_norm(post_attn_norm, pre_ffn_norm, residual, hidden_states):
                    residual, hidden_states = centered_rms_norm_residual_add_and_norm(
                        residual,
                        hidden_states,
                        post_attn_norm.weight,
                        post_attn_norm.eps,
                        pre_ffn_norm.weight,
                        pre_ffn_norm.eps,
                        add_in_weight_dtype=False,
                    )
                else:
                    if _supports_centered_norm_add(post_attn_norm, residual, hidden_states):
                        hidden_states = centered_rms_norm_residual_add(
                            residual,
                            hidden_states,
                            post_attn_norm.weight,
                            post_attn_norm.eps,
                            add_in_weight_dtype=False,
                        )
                    else:
                        hidden_states = residual + post_attn_norm(hidden_states)
                    residual = hidden_states
                    hidden_states = pre_ffn_norm(hidden_states)
                    _register_glimmer_centered_norm_recipe(region, pre_ffn_norm, residual, hidden_states)

                hidden_states = self.mlp(hidden_states)
                region.register_offload(hidden_states)
                post_ffn_norm = self.post_feedforward_layernorm
                if _supports_centered_norm_add(post_ffn_norm, residual, hidden_states):
                    hidden_states = centered_rms_norm_residual_add(
                        residual, hidden_states, post_ffn_norm.weight, post_ffn_norm.eps, add_in_weight_dtype=False
                    )
                else:
                    hidden_states = residual + post_ffn_norm(hidden_states)
            if ctrl is not None and cal_ctx is None:
                ctrl.attach_offload_backward_hook(self, hidden_states)
            return hidden_states

        # Tier-0 static-shape CUDA Graph path: monolithic 1-fwd+1-bwd full-backbone graph (when uniform causal and
        # <=4096 tokens), else per-layer full-layer chained graphs, else split Subgraph A -> eager FA -> Subgraph B.
        runner = active_static_graph_runner()
        if runner is not None and tier == LayerTier.TIER_0 and cal_ctx is None:
            layer_idx = runner.layer_index(self)
            if runner.is_replaying and layer_idx is not None and runner.is_monolithic_replaying:
                if layer_idx > 0 and runner.monolithic_step_active:
                    return hidden_states
                if (
                    layer_idx == 0
                    and (attention_mask is None or attention_mask.ndim == 2)
                    and _can_use_glimmer_graph_split(self, hidden_states, position_embeddings, cache, kwargs)
                ):
                    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
                    if runner.can_replay_monolithic(hidden_states, cos, sin):
                        return runner.replay_monolithic(hidden_states, cos, sin)
            if _can_use_glimmer_graph_split(self, hidden_states, position_embeddings, cache, kwargs):
                cos, sin = position_embeddings if position_embeddings is not None else (None, None)
                if runner.is_replaying and layer_idx is not None:
                    if (
                        runner.is_full_layer_replaying
                        and (attention_mask is None or attention_mask.ndim == 2)
                        and runner.can_replay_full_layer(layer_idx, hidden_states, cos, sin)
                    ):
                        return runner.replay_full_layer(layer_idx, hidden_states, cos, sin)
                    if runner.can_replay_layer(layer_idx, hidden_states, cos, sin):
                        fa_kwargs = dict(kwargs)
                        if position_ids is not None and "position_ids" not in fa_kwargs:
                            fa_kwargs["position_ids"] = position_ids
                        q, k, v, gate_logits = runner.replay_subgraph_a(layer_idx, hidden_states, cos, sin)
                        attn_out = _run_glimmer_attention_core(self.self_attn, q, k, v, attention_mask, **fa_kwargs)
                        return runner.replay_subgraph_b(layer_idx, hidden_states, attn_out, gate_logits)
                if runner.is_observing and layer_idx is not None:
                    fa_kwargs = dict(kwargs)
                    if position_ids is not None and "position_ids" not in fa_kwargs:
                        fa_kwargs["position_ids"] = position_ids
                    q, k, v, gate_logits = _run_glimmer_attn_pre(self, hidden_states, cos, sin)
                    attn_out = _run_glimmer_attention_core(self.self_attn, q, k, v, attention_mask, **fa_kwargs)
                    runner.record_observation(
                        layer_idx,
                        hidden_states=hidden_states,
                        cos=cos,
                        sin=sin,
                        attn_out=attn_out,
                        gate_logits=gate_logits,
                    )
                    return _run_glimmer_post_attn_mlp(self, hidden_states, attn_out, gate_logits)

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
        pre_ffn_norm = self.pre_feedforward_layernorm
        if _supports_centered_norm_add_and_norm(post_attn_norm, pre_ffn_norm, residual, hidden_states):
            residual, hidden_states = centered_rms_norm_residual_add_and_norm(
                residual,
                hidden_states,
                post_attn_norm.weight,
                post_attn_norm.eps,
                pre_ffn_norm.weight,
                pre_ffn_norm.eps,
                add_in_weight_dtype=False,
            )
        else:
            if _supports_centered_norm_add(post_attn_norm, residual, hidden_states):
                hidden_states = centered_rms_norm_residual_add(
                    residual, hidden_states, post_attn_norm.weight, post_attn_norm.eps, add_in_weight_dtype=False
                )
            else:
                hidden_states = residual + post_attn_norm(hidden_states)
            residual = hidden_states
            hidden_states = pre_ffn_norm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        post_ffn_norm = self.post_feedforward_layernorm
        if _supports_centered_norm_add(post_ffn_norm, residual, hidden_states):
            hidden_states = centered_rms_norm_residual_add(
                residual, hidden_states, post_ffn_norm.weight, post_ffn_norm.eps, add_in_weight_dtype=False
            )
        else:
            hidden_states = residual + post_ffn_norm(hidden_states)
        if ctrl is not None and cal_ctx is None:
            ctrl.attach_offload_backward_hook(self, hidden_states)
        return hidden_states

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _stamp_muse_glimmer_layer_indices(model: nn.Module) -> None:
    """Stamp ``(_halo_layer_idx, _halo_num_layers)`` once onto each decoder layer and its dense projection owners
    so interior-layer FP8 LoRA protection ``[2, N-3]`` works without mutating upstream module signatures."""
    lm = getattr(model, "language_model", None)
    layers = getattr(lm, "layers", None) if lm is not None else getattr(model, "layers", None)
    if not layers:
        layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
    stamp_decoder_layer_indices(model, layers=layers)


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
        valid_label_indices = kwargs.pop("valid_label_indices", None)
        _stamp_muse_glimmer_layer_indices(self.model)
        tokens = infer_batch_tokens(input_ids, inputs_embeds)
        is_multimodal = pixel_values is not None or pixel_values_videos is not None or mm_encoder_outputs is not None
        tape_sac = get_tape_sac_controller(self)
        existing_runner = getattr(self.model, "_halo_static_graph_runner", None)
        graph_captured_bytes = existing_runner.captured_pool_bytes if existing_runner is not None else 0
        graph_extra_bytes = existing_runner.captured_extra_bytes if existing_runner is not None else 0
        if not can_fuse_lm_head(
            self,
            labels=labels,
            use_cache=use_cache,
            cache=cache,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
            inputs_embeds=inputs_embeds,
        ):
            with tape_sac.step_context(
                tokens=tokens,
                is_multimodal=is_multimodal,
                graph_captured_bytes=graph_captured_bytes,
                graph_extra_bytes=graph_extra_bytes,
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

        src = inputs_embeds if inputs_embeds is not None else input_ids
        text_cfg = self.config.text_config
        offload_priority = None
        offload_eligible = (
            not is_multimodal
            and src is not None
            and src.ndim >= 2
            and (valid_idx is None or valid_idx.numel() > 0)
            and TREE_ATTENTION_KEY not in model_kwargs
            and not model_kwargs.get("output_attentions", False)
            and self.lm_head.weight.dtype == torch.bfloat16
            and (inputs_embeds is None or inputs_embeds.dtype == torch.bfloat16)
            and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
            and text_cfg._attn_implementation in _FLASH_GRAPH_IMPLS
        )
        if offload_eligible and env_flag("HALO_MUSE_GLIMMER_OFFLOAD_TUNING", default=False):
            offload_priority = functools.partial(_uses_long_global_attention, seq_len=src.shape[1])
        with tape_sac.step_context(
            tokens=tokens,
            is_multimodal=is_multimodal,
            graph_captured_bytes=graph_captured_bytes,
            graph_extra_bytes=graph_extra_bytes,
            offload_priority=offload_priority,
            offload_deadlines=offload_priority is not None
            and env_flag("HALO_MUSE_GLIMMER_OFFLOAD_DEADLINES", default=False),
            bf16_archive=offload_eligible and env_flag("HALO_MUSE_GLIMMER_BF16_ARCHIVE", default=False),
        ) as step_plan:
            active_layers = tape_sac.active_layers
            all_tier_0 = bool(
                step_plan is not None
                and active_layers
                and step_plan.counts[0] == len(active_layers)
                and step_plan.n_offload == 0
            )
            if (
                all_tier_0
                and not is_multimodal
                and cache is None
                and not use_cache
                and src is not None
                and src.ndim >= 2
            ):
                runner = get_or_create_static_graph_runner(self.model)
                layer_dev = next((p.device for p in active_layers[0].parameters()), src.device)
                bsz, slen = int(src.shape[0]), int(src.shape[1])
                full_eligible = _is_glimmer_uniform_causal_batch(
                    active_layers, bsz, slen, attention_mask, position_ids, model_kwargs
                )
                wants_hidden_states = bool(
                    model_kwargs.get("output_hidden_states", False)
                    or getattr(self.config, "output_hidden_states", False)
                    or getattr(getattr(self.config, "text_config", None), "output_hidden_states", False)
                )
                with runner.step_scope(
                    active_layers,
                    batch_size=bsz,
                    seq_len=slen,
                    device=layer_dev,
                    all_tier_0=True,
                    build_layer_fns=_build_glimmer_graph_layer_fns,
                    predicted_peak_bytes=step_plan.predicted_peak_bytes if step_plan is not None else 0,
                    full_layer_eligible=full_eligible,
                    monolithic_eligible=full_eligible and not wants_hidden_states,
                    build_full_layer_fn=_build_glimmer_full_graph_layer_fn,
                ) as active_runner:
                    outputs = self.model(
                        input_ids=input_ids,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        pixel_values_videos=pixel_values_videos,
                        video_grid_thw=video_grid_thw,
                        # Verified uniform causal batches have no padding zeros; omitting 2D all-ones attention_mask
                        # eliminates transformers' ``flash_attention_mask`` per-step ``attention_mask.all()`` D2H sync.
                        attention_mask=None if full_eligible else attention_mask,
                        position_ids=position_ids,
                        cache=cache,
                        inputs_embeds=inputs_embeds,
                        use_cache=use_cache,
                        mm_encoder_outputs=mm_encoder_outputs,
                        return_dict=True,
                        **model_kwargs,
                    )
                    if active_runner is not None:
                        active_runner.track_step_output(outputs.last_hidden_state)
            else:
                if existing_runner is not None and existing_runner.is_captured:
                    # Latch signature as abandoned when TapeSAC explicitly demoted it out of all_tier_0 so it
                    # never re-captures and ping-pongs on subsequent steps.
                    existing_runner.invalidate(abandon_sig=bool(step_plan is not None and not all_tier_0))
                drop_trivial_mask = (
                    not is_multimodal
                    and cache is None
                    and not use_cache
                    and src is not None
                    and src.ndim >= 2
                    and _is_single_row_unpadded_varlen(
                        int(src.shape[0]), int(src.shape[1]), attention_mask, position_ids, model_kwargs
                    )
                )
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    attention_mask=None if drop_trivial_mask else attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    mm_encoder_outputs=mm_encoder_outputs,
                    return_dict=True,
                    **model_kwargs,
                )

        hidden_states = outputs.last_hidden_state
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


def _proj_weight(module: nn.Module) -> torch.Tensor:
    base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
    return _local_tensor(base.weight)


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile all Muse Glimmer Triton kernels at load time from actual module layouts. Rank-local."""
    _stamp_muse_glimmer_layer_indices(model)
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
            q_w = _proj_weight(attn.q_proj)
            k_w = _proj_weight(attn.k_proj)
            if q_w.dtype in _FUSED_DTYPES:
                dev = q_w.device if q_w.device.type == "cuda" else default_device
                num_q_heads = q_w.shape[0] // attn.head_dim
                num_kv_heads = k_w.shape[0] // attn.head_dim
                qk_eps = float(getattr(attn.qk_norm, "eps", 1e-6))
                qk_scale = float(getattr(attn, "qk_scale_factor", 1.0))
                for dtype in {q_w.dtype, torch.bfloat16}:
                    attn_layouts.add((dev, dtype, num_q_heads, num_kv_heads, attn.head_dim, qk_scale, qk_eps))
        mlp = layer.mlp
        if hasattr(mlp, "gate_proj"):
            g_w = _proj_weight(mlp.gate_proj)
            if g_w.dtype in _FUSED_DTYPES:
                dev = g_w.device if g_w.device.type == "cuda" else default_device
                for dtype in {g_w.dtype, torch.bfloat16}:
                    mlp_layouts.add((dev, dtype, g_w.shape[0]))

    for device, w_dtype, hidden_size, eps in sorted(norm_layouts, key=str):
        for act_dtype, weight_dtype in sorted(
            {(w_dtype, w_dtype), (torch.bfloat16, w_dtype), (torch.bfloat16, torch.bfloat16)}, key=str
        ):
            warm_centered_rms_norm_kernels(
                device,
                act_dtype,
                weight_dtype,
                hidden_size,
                eps,
                add_in_weight_dtype=False,
                with_residual_add=True,
                with_residual_add_and_norm=True,
            )
    lora_warm_targets: set[tuple[torch.device, torch.dtype]] = set()
    for device, dtype, num_q_heads, num_kv_heads, head_dim, qk_scale, qk_eps in sorted(attn_layouts, key=str):
        warm_qk_norm_scale_rope_kernels(device, dtype, num_q_heads, num_kv_heads, head_dim, qk_scale, qk_eps)
        warm_rope_and_sigmoid_mul_kernels(device, dtype, num_q_heads, num_kv_heads, head_dim)
        lora_warm_targets.add((device, dtype))
    lora_ranks_found: set[int] = set()
    for module in model.modules():
        lora_a = getattr(module, "lora_A", None)
        if isinstance(lora_a, nn.ModuleDict):
            for adapter in lora_a.values():
                w = getattr(adapter, "weight", None)
                if isinstance(w, torch.Tensor) and w.ndim == 2 and w.shape[0] > 0:
                    lora_ranks_found.add(int(w.shape[0]))
    warm_ranks = tuple(sorted(lora_ranks_found | {16})) if lora_ranks_found else (16, 32, 64)
    for device, dtype in sorted(lora_warm_targets, key=str):
        warm_fused_lora_kernels(device, dtype, ranks=warm_ranks, branch_counts=(1, 2, 3))
    if fused_glu_enabled():
        for device, dtype, width in sorted(mlp_layouts, key=str):
            g = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
            u = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
            out = _SILU_COMBINE(g, u)
            torch.autograd.grad(out, (g, u), torch.ones_like(out))
            gu = torch.zeros((2, 2 * width), device=device, dtype=dtype, requires_grad=True)
            out_p = _SILU_COMBINE.packed(gu)
            torch.autograd.grad(out_p, (gu,), torch.ones_like(out_p))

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
    head_cls._accepts_valid_label_indices = True
    register_kernel_warmup(warm_muse_glimmer_kernels)
    if is_global_main_process():
        logger.info("Patched Muse Glimmer text norms, MLP, QK-RoPE, LoRA, attention gating, and fused softcap LM head")
