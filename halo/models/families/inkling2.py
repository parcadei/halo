"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: router and message gates at the
run dtype, factored relative-bias attention, fused Triton short convolutions, norms, gates, attention residuals,
softcapped SwiGLU, valid-row compacted softcapped LM head, and fused/batched LoRA projections."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import logging
import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.autograd.function import once_differentiable
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32
from halo.kernels.inkling2_norms_gates import (
    FUSED_NORM_GATE_DTYPES,
    MAX_FUSED_L2_CLIP_DIM,
    inkling2_add_cast,
    inkling2_batched_qkv_message_gate_norm,
    inkling2_dual_rmsnorm_concat,
    inkling2_l2_clip,
    inkling2_message_gate_mix,
    inkling2_message_gate_mix_rmsnorm,
    inkling2_rmsnorm_cast,
    inkling2_sigmoid_mul,
    supports_inkling2_norms_gates,
    warm_inkling2_norms_gates_kernels,
)
from halo.kernels.inkling2_packed_lora import (
    _is_exact_pow2,
    get_or_pack_qkv_message_gate_weights,
    try_fused_packed_frozen_linear,
)
from halo.kernels.inkling2_relative_attn import (
    FUSED_REL_ATTN_DTYPES,
    MAX_REL_EXTENT,
    REL_BIAS_DIM,
    RelativePositionBiasFactors,
    cache_inkling2_document_starts,
    cache_inkling2_position_restarts,
    get_inkling2_position_restarts,
    inkling2_full_attention_graphs_enabled,
    inkling2_position_cache_version,
    inkling2_relative_attention,
    is_supported_relative_attn_call,
    prepare_inkling2_full_attention_graph,
    supports_inkling2_relative_attn,
)
from halo.kernels.inkling2_residual import (
    FUSED_RESIDUAL_DTYPES,
    MAX_FUSED_RESIDUAL_BLOCKS,
    inkling2_attention_residual,
    inkling2_attention_residual_history_scope,
    supports_inkling2_residual,
    warm_inkling2_residual_kernels,
)
from halo.kernels.inkling2_short_conv import (
    FUSED_SHORT_CONV_DTYPES,
    MAX_FUSED_CONV_KERNEL,
    MAX_FUSED_DYNAMIC_HEAD_DIM,
    SHORT_CONV_NORM_L2_CLIP,
    SHORT_CONV_NORM_RMSNORM,
    inkling2_dynamic_short_convolution,
    inkling2_short_convolution,
    inkling2_short_convolution_norm,
    supports_inkling2_short_conv,
    warm_inkling2_short_conv_kernels,
)
from halo.kernels.inkling2_sonic_moe import (
    SONIC_MOE_DTYPES,
    inkling2_sonic_moe_enabled,
    inkling2_sonic_moe_experts,
    supports_inkling2_sonic_moe,
    warm_inkling2_sonic_moe_kernels,
)
from halo.kernels.inkling2_swiglu import (
    FUSED_SWIGLU_DTYPES,
    inkling2_softcapped_swiglu,
    supports_inkling2_swiglu,
    warm_inkling2_swiglu_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.sm90_fp8_lora import try_sm90_fp8_frozen_lora_linear
from halo.kernels.lowp.sm90_fp8_moe import (
    FrozenExpertFp8,
    eligible_projections,
    meets_wave_occupancy_gate,
    resolve_frozen_expert_fp8,
    run_with_fp8_experts,
    sm90_fp8_moe_enabled,
)
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    SoftcapCESlab,
    softcap_linear_cross_entropy,
    supports_softcap_cross_entropy,
    warm_softcap_ce_kernels,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.cuda_graph_blocks import (
    INKLING2_SEAM_MAX_TOKENS,
    CallObservation,
    Inkling2SeamGraph,
    MonolithicBackboneSignature,
    MonolithicBuildPlan,
    active_inkling2_graph_runner,
    get_or_create_inkling2_graph_runner,
    get_or_create_inkling2_monolithic_runner,
    monolithic_cuda_graphs_enabled,
    static_cuda_graphs_enabled,
    unique_trainable_params,
)
from halo.models.gradient_checkpointing import in_backward_pass, patch_layer_forward, scoped_checkpoint_func
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.tape_sac import (
    active_mlp_calibration_recorder,
    active_tape_sac_context,
    current_recompute_ephemeral_bytes,
    get_or_create_tape_sac_controller,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:
    _PeftLoraLinear = None

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Convolution taps that cross a document start, keyed by kernel size on position_ids.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_HALF_LORA_DTYPES = (torch.bfloat16, torch.float16)
_FAST_LORA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_RMS_NORM_CLASSES = (
    inkling2_modeling.Inkling2RMSNorm,
    inkling2_loop_modeling.Inkling2LoopRMSNorm,
)
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)
_NAMED_ATTN_KWARGS = frozenset(
    {
        "hidden_states",
        "key_hidden_states",
        "value_hidden_states",
        "attention_mask",
        "relative_distance",
        "conv_mask",
        "cache",
        "cache_offset",
    }
)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


class _RouterLinearFP32Out(torch.autograd.Function):
    """Half-precision Tensor-Core router GEMM with exact fp32 accumulation and fp32 output logits.

    Avoids materializing fp32 copies of ``hidden_states`` and ``weight`` and keeps forward/backward off slow
    CUDA-core ``sm80_xmma_gemm_f32f32`` while matching ``F.linear(flat.float(), weight.float())`` in fp32 output."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        logits = torch.mm(flat, weight.t(), out_dtype=torch.float32)
        ctx.save_for_backward(flat if weight.requires_grad else None, weight if flat.requires_grad else None)
        ctx.weight_dtype = weight.dtype
        return logits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logits: torch.Tensor):
        flat, weight = ctx.saved_tensors
        d_flat = None
        if ctx.needs_input_grad[0]:
            d_flat = torch.mm(grad_logits.to(weight.dtype), weight)
        d_weight = None
        if ctx.needs_input_grad[1]:
            d_weight = mm_fp32(grad_logits.t(), flat)
            if d_weight.dtype != ctx.weight_dtype:
                d_weight = d_weight.to(ctx.weight_dtype)
        return d_flat, d_weight


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use. On aligned CUDA
    bf16/fp16 tensors, uses Tensor-Core ``out_dtype=float32`` GEMMs instead of fp32 CUDA-core GEMMs."""
    weight = self.weight
    flat_in = hidden_states.reshape(-1, self.hidden_dim)
    if (
        flat_in.is_cuda
        and weight.is_cuda
        and flat_in.shape[0] > 0
        and flat_in.dtype in _HALF_LORA_DTYPES
        and weight.dtype == flat_in.dtype
        and flat_in.shape[1] % GEMM_ALIGNMENT == 0
        and weight.shape[0] % GEMM_ALIGNMENT == 0
        and type(weight) in (torch.Tensor, nn.Parameter)
        and not hasattr(flat_in, "to_local")
        and not hasattr(weight, "to_local")
    ):
        logits = _RouterLinearFP32Out.apply(flat_in, weight)
    else:
        logits = F.linear(flat_in.float(), weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _supports_fused_attention_residual(
    module: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> bool:
    return (
        supports_inkling2_residual()
        and block_states.is_cuda
        and partial_block_states.is_cuda
        and partial_block_states.device == block_states.device
        and queries.device == block_states.device
        and block_states.dtype in FUSED_RESIDUAL_DTYPES
        and partial_block_states.dtype in FUSED_RESIDUAL_DTYPES
        and queries.dtype in FUSED_RESIDUAL_DTYPES
        and block_states.shape[-2] + 1 <= MAX_FUSED_RESIDUAL_BLOCKS
        and queries.shape[0] <= MAX_FUSED_RESIDUAL_BLOCKS
        and getattr(module.norm, "weight", None) is None
        and hasattr(module.norm, "eps")
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: fused Triton kernel on CUDA bf16/fp16/fp32 (zero
    materialized ``[B, S, K+1, H]`` fp32 stack), else exact eager matmuls on CPU or fp64."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if _supports_fused_attention_residual(self, block_states, partial_block_states, queries):
        return inkling2_attention_residual(block_states, partial_block_states, queries, float(self.norm.eps)).unbind(
            -2
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA bf16/fp16/fp32, fuses the dual RMSNorm +
    concat (reusing ``norm(hidden_states)`` across ``q/k/v_message_gate`` when shared) and the dual-``tanh`` mix
    epilogue, avoiding fp32 input copies and intermediate gate allocations."""
    down_dtype = self.down_proj.weight.dtype
    if (
        supports_inkling2_norms_gates()
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.device == message.device
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and message.dtype in FUSED_NORM_GATE_DTYPES
        and down_dtype in FUSED_NORM_GATE_DTYPES
        and hidden_states.shape == message.shape
        and getattr(self.norm, "weight", None) is None
        and hasattr(self.norm, "eps")
        and not _has_hooks(self.norm)
    ):
        eps = float(self.norm.eps)
        prenormed_hidden: torch.Tensor | None = None
        shared_cache = getattr(self, "_shared_hidden_norm", None)
        if shared_cache is not None:
            cache_key = (eps, down_dtype)
            entry = shared_cache.get(cache_key)
            if entry is not None and entry[0] is hidden_states:
                prenormed_hidden = entry[1]
            else:
                prenormed_hidden = inkling2_rmsnorm_cast(hidden_states, None, eps, down_dtype)
                shared_cache[cache_key] = (hidden_states, prenormed_hidden)

        gate_hidden_states = inkling2_dual_rmsnorm_concat(
            hidden_states, message, eps, down_dtype, prenormed_hidden=prenormed_hidden
        )
        gate_hidden_states = self.down_proj(gate_hidden_states)
        f_dtype = self.forget_gate_proj.weight.dtype
        m_dtype = self.message_gate_proj.weight.dtype
        if f_dtype == m_dtype:
            gate_up_in = gate_hidden_states if gate_hidden_states.dtype == f_dtype else gate_hidden_states.to(f_dtype)
            packed = try_fused_packed_frozen_linear(
                self,
                "_packed_gate_up_cache",
                gate_up_in,
                (self.forget_gate_proj, self.message_gate_proj),
            )
            if packed is not None:
                forget_logits, message_logits = packed
            else:
                forget_logits = self.forget_gate_proj(gate_up_in)
                message_logits = self.message_gate_proj(gate_up_in)
        else:
            forget_logits = self.forget_gate_proj(gate_hidden_states.to(f_dtype))
            message_logits = self.message_gate_proj(gate_hidden_states.to(m_dtype))
        fused_out_norm = getattr(self, "_fused_out_norm", None)
        if (
            forget_logits.is_cuda
            and message_logits.is_cuda
            and forget_logits.dtype in FUSED_NORM_GATE_DTYPES
            and message_logits.dtype in FUSED_NORM_GATE_DTYPES
        ):
            if fused_out_norm is not None:
                norm_weight, norm_eps, out_dtype = fused_out_norm
                return inkling2_message_gate_mix_rmsnorm(
                    hidden_states, message, forget_logits, message_logits, norm_weight, norm_eps, out_dtype
                )
            return inkling2_message_gate_mix(hidden_states, message, forget_logits, message_logits)
        mixed = (1 - torch.tanh(forget_logits.float())) * hidden_states.float() + torch.tanh(
            message_logits.float()
        ) * message.float()
        if fused_out_norm is not None:
            norm_weight, norm_eps, out_dtype = fused_out_norm
            return inkling2_rmsnorm_cast(mixed, norm_weight, norm_eps, out_dtype)
        return mixed

    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(down_dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    mixed = (1 - forget_gate) * hidden_states + message_gate * message
    fused_out_norm = getattr(self, "_fused_out_norm", None)
    if fused_out_norm is not None:
        norm_weight, norm_eps, out_dtype = fused_out_norm
        return inkling2_rmsnorm_cast(mixed, norm_weight, norm_eps, out_dtype)
    return mixed


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, fused on CUDA bf16/fp16/fp32 and eager on CPU or fp64."""
    queries = self.query[loop_layer_idx]
    if _supports_fused_attention_residual(self, block_states, partial_block_states, queries):
        return inkling2_attention_residual(block_states, partial_block_states, queries, float(self.norm.eps))
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _unweighted_rms_norm_forward(upstream):
    """Native ``F.rms_norm`` for bf16/fp16/fp32 (bit-exact to upstream); keeps upstream fp32-cast path for fp64."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dtype != torch.float64:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        return upstream(self, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    """Single-pass Triton ``L2Clip`` on CUDA bf16/fp16/fp32; eager fallback off CUDA or on unsupported shapes."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            supports_inkling2_norms_gates()
            and hidden_states.is_cuda
            and hidden_states.ndim == 4
            and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
            and 1 <= hidden_states.shape[-1] <= MAX_FUSED_L2_CLIP_DIM
        ):
            return inkling2_l2_clip(hidden_states, float(self.threshold))
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """Single-pass Triton ``ScaledL2Clip`` on CUDA bf16/fp16/fp32; eager fallback off CUDA or on DTensor/fp64."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        scale = self.scale
        if (
            supports_inkling2_norms_gates()
            and hidden_states.is_cuda
            and scale.is_cuda
            and scale.device == hidden_states.device
            and hidden_states.ndim == 4
            and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
            and scale.dtype in FUSED_NORM_GATE_DTYPES
            and not hasattr(scale, "to_local")
            and scale.shape == hidden_states.shape[-2:]
            and 1 <= hidden_states.shape[-1] <= MAX_FUSED_L2_CLIP_DIM
        ):
            return inkling2_l2_clip(hidden_states, float(self.threshold), scale=scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """Single-pass Triton ``LogScaledL2Clip`` on CUDA bf16/fp16/fp32; eager fallback off CUDA or with sub-hooks."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        if (
            supports_inkling2_norms_gates()
            and hidden_states.is_cuda
            and scale.is_cuda
            and position_ids is not None
            and position_ids.is_cuda
            and scale.device == hidden_states.device
            and hidden_states.ndim == 4
            and position_ids.ndim == 2
            and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
            and scale.dtype in FUSED_NORM_GATE_DTYPES
            and not hasattr(scale, "to_local")
            and scale.shape == hidden_states.shape[-2:]
            and 1 <= hidden_states.shape[-1] <= MAX_FUSED_L2_CLIP_DIM
            and not _has_hooks(self.l2_clip)
            and not _has_hooks(self.log_scale)
        ):
            return inkling2_l2_clip(
                hidden_states,
                float(self.l2_clip.threshold),
                scale=scale,
                position_ids=position_ids,
                log_scaling_alpha=float(self.log_scale.log_scaling_alpha),
                log_scaling_n_floor=float(self.log_scale.log_scaling_n_floor),
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _gated_output_projection_forward(upstream):
    """Fused Triton ``attn_output * sigmoid(gate_proj(hidden_states))`` feeding ``self.linear``."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            supports_inkling2_norms_gates()
            and attn_output.is_cuda
            and hidden_states.is_cuda
            and attn_output.device == hidden_states.device
            and attn_output.dtype in FUSED_NORM_GATE_DTYPES
        ):
            gate_logits = self.gate_proj(hidden_states)
            if (
                gate_logits.is_cuda
                and gate_logits.dtype in FUSED_NORM_GATE_DTYPES
                and gate_logits.shape == attn_output.shape
            ):
                return self.linear(inkling2_sigmoid_mul(attn_output, gate_logits))
            gate = torch.sigmoid(gate_logits.float())
            return self.linear((attn_output.float() * gate).to(attn_output.dtype))
        return upstream(self, attn_output, hidden_states)

    return forward


def _softcapped_swiglu_forward(upstream):
    """Zero-copy strided Triton softcapped SwiGLU on CUDA bf16/fp16/fp32; eager fallback on CPU or fp64."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate_mod = getattr(self, "gate_softcap", None)
        up_mod = getattr(self, "up_softcap", None)
        gate_cap = getattr(gate_mod, "softcap", None)
        up_cap = getattr(up_mod, "softcap", None)
        if (
            supports_inkling2_swiglu()
            and gate_cap is not None
            and up_cap is not None
            and gate_cap > 0
            and up_cap > 0
            and not getattr(gate_mod, "_forward_pre_hooks", None)
            and not getattr(gate_mod, "_forward_hooks", None)
            and not getattr(up_mod, "_forward_pre_hooks", None)
            and not getattr(up_mod, "_forward_hooks", None)
            and gate.is_cuda
            and up.is_cuda
            and gate.device == up.device
            and gate.dtype == up.dtype
            and gate.dtype in FUSED_SWIGLU_DTYPES
            and gate.shape == up.shape
        ):
            return inkling2_softcapped_swiglu(gate, up, float(gate_cap), float(up_cap))
        return upstream(self, gate, up)

    return forward


class _FusedBaseAddLoraB(torch.autograd.Function):
    """Fuses ``F.linear(x, base_w) + scaling * F.linear(h, lora_b_w)`` via in-place ``addmm_`` on the base GEMM
    output, eliminating the ``[T, N]`` LoRA temporary and elementwise add while skipping saving ``x`` when ``base_w``
    is frozen."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        h: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        x_shape = x.shape
        h_shape = h.shape
        x_2d = x.reshape(-1, x_shape[-1])
        h_2d = h.reshape(-1, h_shape[-1])
        lora_b_compute = lora_b_w if lora_b_w.dtype == base_w.dtype else lora_b_w.to(base_w.dtype)
        out = torch.mm(x_2d, base_w.t())
        out.addmm_(h_2d, lora_b_compute.t(), alpha=scaling)
        ctx.save_for_backward(x_2d if base_w.requires_grad else None, base_w, h_2d, lora_b_compute)
        ctx.x_shape = x_shape
        ctx.h_shape = h_shape
        ctx.scaling = scaling
        ctx.lora_b_dtype = lora_b_w.dtype
        return out.view(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_w, h_2d, lora_b_compute = ctx.saved_tensors
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_out_2d.dtype != base_w.dtype:
            grad_out_2d = grad_out_2d.to(base_w.dtype)

        dx = torch.mm(grad_out_2d, base_w).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
        d_base_w = torch.mm(grad_out_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        dh = (
            torch.mm(grad_out_2d, lora_b_compute).mul_(ctx.scaling).view(ctx.h_shape)
            if ctx.needs_input_grad[2]
            else None
        )
        d_lora_b_w = None
        if ctx.needs_input_grad[3]:
            if ctx.lora_b_dtype == torch.float32 and base_w.dtype in _HALF_LORA_DTYPES:
                d_lora_b_w = mm_fp32(grad_out_2d.t(), h_2d).mul_(ctx.scaling)
            else:
                d_lora_b_w = torch.mm(grad_out_2d.t(), h_2d).mul_(ctx.scaling)
                if d_lora_b_w.dtype != ctx.lora_b_dtype:
                    d_lora_b_w = d_lora_b_w.to(ctx.lora_b_dtype)
        return dx, d_base_w, dh, d_lora_b_w, None


class _FusedLoraLinear(torch.autograd.Function):
    """Fuses ``lora_A``, ``base``, and ``lora_B`` into one autograd Function: uses in-place ``addmm_`` in forward for
    ``base + scaling * lora_B(h)`` and in-place ``addmm_`` in backward for ``dx = grad @ base + dh @ lora_A``,
    eliminating temporary ``dx_lora`` allocations, bf16 elementwise adds, and ``ToCopyBackward0`` adapter casts."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        cached_ab: tuple[torch.Tensor, torch.Tensor, bool] | None = None,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        if cached_ab is not None:
            lora_a_compute, lora_b_eff, b_prescaled = cached_ab
        else:
            lora_a_compute = lora_a_w if lora_a_w.dtype == base_w.dtype else lora_a_w.to(base_w.dtype)
            lora_b_eff = lora_b_w if lora_b_w.dtype == base_w.dtype else lora_b_w.to(base_w.dtype)
            b_prescaled = False
        h_2d = torch.mm(x_2d, lora_a_compute.t())
        out = torch.mm(x_2d, base_w.t())
        if b_prescaled:
            out.addmm_(h_2d, lora_b_eff.t())
        else:
            out.addmm_(h_2d, lora_b_eff.t(), alpha=scaling)
        need_x = base_w.requires_grad or lora_a_w.requires_grad
        ctx.save_for_backward(x_2d if need_x else None, base_w, h_2d, lora_a_compute, lora_b_eff)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        ctx.b_prescaled = b_prescaled
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        return out.view(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_w, h_2d, lora_a_compute, lora_b_eff = ctx.saved_tensors
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_out_2d.dtype != base_w.dtype:
            grad_out_2d = grad_out_2d.to(base_w.dtype)

        dh_2d = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            dh_2d = torch.mm(grad_out_2d, lora_b_eff)
            if not ctx.b_prescaled and ctx.scaling != 1.0:
                dh_2d.mul_(ctx.scaling)
        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.mm(grad_out_2d, base_w)
            dx_2d.addmm_(dh_2d, lora_a_compute)
            dx = dx_2d.view(ctx.x_shape)
        d_base_w = torch.mm(grad_out_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        d_lora_a_w = None
        if ctx.needs_input_grad[2]:
            if ctx.lora_a_dtype == torch.float32 and base_w.dtype in _HALF_LORA_DTYPES:
                d_lora_a_w = mm_fp32(dh_2d.t(), x_2d)
            else:
                d_lora_a_w = torch.mm(dh_2d.t(), x_2d)
                if d_lora_a_w.dtype != ctx.lora_a_dtype:
                    d_lora_a_w = d_lora_a_w.to(ctx.lora_a_dtype)
        d_lora_b_w = None
        if ctx.needs_input_grad[3]:
            if ctx.lora_b_dtype == torch.float32 and base_w.dtype in _HALF_LORA_DTYPES:
                d_lora_b_w = mm_fp32(grad_out_2d.t(), h_2d)
                if ctx.scaling != 1.0:
                    d_lora_b_w.mul_(ctx.scaling)
            else:
                d_lora_b_w = torch.mm(grad_out_2d.t(), h_2d)
                if ctx.scaling != 1.0:
                    d_lora_b_w.mul_(ctx.scaling)
                if d_lora_b_w.dtype != ctx.lora_b_dtype:
                    d_lora_b_w = d_lora_b_w.to(ctx.lora_b_dtype)
        return dx, d_base_w, d_lora_a_w, d_lora_b_w, None, None


class _FusedBatchedLoraA(torch.autograd.Function):
    """Batched ``lora_A`` projection across projections sharing ``x``, eliminating ``ToCopyBackward0``,
    ``CatBackward0``, and ``SplitWithSizesBackward0`` while computing fp32-accumulated ``d_lora_A`` in one GEMM."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *lora_a_weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        compute_dtype = x.dtype
        weights_a = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in lora_a_weights]
        ranks = tuple(w.shape[0] for w in weights_a)
        w_cat = torch.cat(weights_a, dim=0)
        h_cat = F.linear(x, w_cat)
        need_x = any(w.requires_grad for w in lora_a_weights)
        ctx.save_for_backward(x.reshape(-1, x.shape[-1]) if need_x else None, w_cat)
        ctx.x_shape = x.shape
        ctx.ranks = ranks
        ctx.weight_dtypes = tuple(w.dtype for w in lora_a_weights)
        return h_cat.split(ranks, dim=-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_hs: torch.Tensor):
        x_2d, w_cat = ctx.saved_tensors
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[1:]
        if not needs_x and not any(needs_ws):
            return (None,) * (1 + len(needs_ws))

        n_rows = math.prod(ctx.x_shape[:-1])
        dh_parts = []
        for dh, rank in zip(grad_hs, ctx.ranks, strict=True):
            if dh is None:
                dh_parts.append(w_cat.new_zeros((n_rows, rank)))
            else:
                dh_2d = dh.reshape(n_rows, rank)
                if dh_2d.dtype != w_cat.dtype:
                    dh_2d = dh_2d.to(w_cat.dtype)
                dh_parts.append(dh_2d)
        dh_cat = torch.cat(dh_parts, dim=-1)

        dx = torch.mm(dh_cat, w_cat).view(ctx.x_shape) if needs_x else None
        if not any(needs_ws):
            return (dx,) + (None,) * len(needs_ws)

        wants_fp32 = w_cat.dtype in _HALF_LORA_DTYPES and any(
            need and dt == torch.float32 for need, dt in zip(needs_ws, ctx.weight_dtypes, strict=True)
        )
        dw_cat = mm_fp32(dh_cat.t(), x_2d) if wants_fp32 else torch.mm(dh_cat.t(), x_2d)
        dw_splits = dw_cat.split(ctx.ranks, dim=0)
        dw_out = tuple(
            None if not need else (dw if dw.dtype == dt else dw.to(dt))
            for need, dw, dt in zip(needs_ws, dw_splits, ctx.weight_dtypes, strict=True)
        )
        return (dx, *dw_out)


def _extract_fast_lora(
    module: nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, lora_a_w, lora_b_w, scaling)`` when ``module`` is an unmerged single-adapter plain LoRA
    linear eligible for zero-copy ``addmm_`` fusion, else ``None``."""
    if x.numel() == 0 or x.ndim < 2 or x.dtype not in _FAST_LORA_DTYPES:
        return None
    if x.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(x.device.type):
        return None
    if getattr(module, "merged", True) or getattr(module, "disable_adapters", True):
        return None
    if getattr(module, "merged_adapters", None):
        return None
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    if lora_a_map is None or lora_b_map is None or adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    if getattr(module, "lora_variant", {}).get(adapter) is not None:
        return None
    if getattr(module, "use_dora", {}).get(adapter, False):
        return None
    get_base = getattr(module, "get_base_layer", None)
    if get_base is None:
        return None
    base_layer = get_base()
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout_map = getattr(module, "lora_dropout", None)
    dropout = dropout_map[adapter] if dropout_map is not None and adapter in dropout_map else None
    scaling = getattr(module, "scaling", {}).get(adapter)
    if (
        type(base_layer) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or "forward" in base_layer.__dict__
        or "forward" in lora_a.__dict__
        or "forward" in lora_b.__dict__
        or base_layer.bias is not None
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(base_layer)
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
        or not isinstance(scaling, (int, float))
    ):
        return None
    if dropout is not None:
        if _has_hooks(dropout):
            return None
        if not (isinstance(dropout, nn.Identity) or (isinstance(dropout, nn.Dropout) and dropout.p == 0.0)):
            return None

    base_w = base_layer.weight
    lora_a_w = lora_a.weight
    lora_b_w = lora_b.weight
    if hasattr(base_w, "to_local") or hasattr(lora_a_w, "to_local") or hasattr(lora_b_w, "to_local"):
        return None
    if base_w.device != x.device or lora_a_w.device != x.device or lora_b_w.device != x.device:
        return None
    if base_w.dtype != x.dtype or base_w.shape[1] != x.shape[-1] or lora_a_w.shape[1] != x.shape[-1]:
        return None
    if lora_a_w.dtype != lora_b_w.dtype:
        return None
    if lora_a_w.dtype != x.dtype and not (
        # On CUDA bf16/fp16 with fp32 adapter masters (single-GPU runs without FSDP2 weight cast), cast the small
        # adapter weights to the activation dtype instead of upcasting the full [T, H] activation to fp32.
        x.is_cuda
        and x.dtype in _HALF_LORA_DTYPES
        and lora_a_w.dtype == torch.float32
        and getattr(module, "cast_input_dtype_enabled", True)
    ):
        return None
    return base_w, lora_a_w, lora_b_w, float(scaling)


def _cached_single_lora_compute(
    module: nn.Module,
    compute_dtype: torch.dtype,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Version-keyed compute-dtype cache for single LoRA linears (e.g., ``o_proj.linear``), avoiding repeated
    fp32->bf16 casts across looped passes and folding exact power-of-2 scalings into ``lora_B``."""
    key = (
        compute_dtype,
        lora_a_w.device,
        lora_a_w.data_ptr(),
        lora_a_w._version,
        lora_b_w.data_ptr(),
        lora_b_w._version,
        scaling,
    )
    cached = getattr(module, "_fast_lora_ab_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with torch.no_grad():
        a_det = lora_a_w.detach()
        b_det = lora_b_w.detach()
        a_c = a_det if a_det.dtype == compute_dtype else a_det.to(compute_dtype)
        b_c = b_det if b_det.dtype == compute_dtype else b_det.to(compute_dtype)
        if _is_exact_pow2(scaling):
            b_eff = b_c if scaling == 1.0 else b_c * scaling
            entry = (a_c, b_eff, True)
        else:
            entry = (a_c, b_c, False)
    module._fast_lora_ab_cache = (key, entry)
    return entry


def fused_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Run ``module(x)`` via fused ``_FusedLoraLinear`` (or ``_FusedBaseAddLoraB`` using any precomputed batched
    ``lora_A`` state attached to ``module``) when eligible; returns ``None`` if ``module`` should fall back to stock
    PEFT."""
    batched = getattr(module, "_batched_lora_h", None)
    if batched is not None and batched[0] is x:
        module._batched_lora_h = None
        _, h, base_w, lora_b_w, scaling = batched
        return _FusedBaseAddLoraB.apply(x, base_w, h, lora_b_w, scaling)
    extracted = _extract_fast_lora(module, x)
    if extracted is None:
        return None
    base_w, lora_a_w, lora_b_w, scaling = extracted
    try:
        capturing = x.is_cuda and bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        capturing = False
    cached_ab = None if capturing else _cached_single_lora_compute(module, base_w.dtype, lora_a_w, lora_b_w, scaling)
    fp8_out = try_sm90_fp8_frozen_lora_linear(
        module,
        x,
        base_w,
        lora_a_w,
        lora_b_w,
        scaling,
        cached_ab,
        layer_idx=getattr(module, "_halo_layer_idx", None),
        num_layers=getattr(module, "_halo_num_layers", None),
    )
    if fp8_out is not None:
        return fp8_out
    return _FusedLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling, cached_ab)


def _peft_lora_linear_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not args and not kwargs:
            out = fused_lora_linear(self, x)
            if out is not None:
                return out
        return upstream(self, x, *args, **kwargs)

    forward._inkling2_fused_lora = True
    return forward


def _patch_peft_lora_linear() -> None:
    if _PeftLoraLinear is None or getattr(_PeftLoraLinear.forward, "_inkling2_fused_lora", False):
        return
    patch_layer_forward(_PeftLoraLinear, _peft_lora_linear_forward(_PeftLoraLinear.forward))


def _can_run_packed_attention(
    module: nn.Module,
    relative_distance: torch.Tensor | None,
    cache,
    extra_kwargs: dict,
) -> bool:
    if (
        not isinstance(module, _ATTENTION_CLASSES)
        or cache is not None
        or relative_distance is None
        or "position_ids" not in extra_kwargs
    ):
        return False
    for sub in (
        module.q_proj,
        module.k_proj,
        module.v_proj,
        module.o_proj,
        module.relative_position_bias,
        module.sink_proj,
        module.o_proj.gate_proj,
    ):
        if _has_hooks(sub) or "forward" in sub.__dict__:
            return False
    return True


def _try_fused_sconv_norm(
    proj: nn.Module,
    raw_states: torch.Tensor,
    conv_mask: torch.Tensor | None,
    extra_kwargs: dict,
) -> torch.Tensor | None:
    """Fuse ``proj.sconv`` (static ``ShortConvolution``) + ``proj.norm`` (parameter-free ``L2Clip`` or
    ``UnweightedRMSNorm``) + ``[B, H_kv, S, D]`` layout directly in one Triton pass; returns ``None`` if ineligible."""
    if (
        extra_kwargs.get("seq_idx") is not None
        or not supports_inkling2_short_conv()
        or not raw_states.is_cuda
        or raw_states.ndim != 3
        or raw_states.dtype not in FUSED_SHORT_CONV_DTYPES
    ):
        return None
    sconv = proj.sconv
    norm = proj.norm
    if (
        not isinstance(sconv, _SHORT_CONV_CLASSES)
        or _has_hooks(sconv)
        or "forward" in sconv.__dict__
        or _has_hooks(sconv.conv1d)
        or sconv.conv1d.bias is not None
        or not sconv.conv1d.weight.is_cuda
        or sconv.conv1d.weight.device != raw_states.device
        or sconv.conv1d.weight.dtype not in FUSED_SHORT_CONV_DTYPES
        or hasattr(sconv.conv1d.weight, "to_local")
        or not (1 <= sconv.conv_kernel_size <= MAX_FUSED_CONV_KERNEL)
        or _has_hooks(norm)
        or "forward" in norm.__dict__
    ):
        return None
    head_dim = int(proj.head_dim)
    if head_dim <= 0 or head_dim > MAX_FUSED_DYNAMIC_HEAD_DIM or raw_states.shape[-1] % head_dim != 0:
        return None
    if isinstance(norm, _L2_CLIP_CLASSES):
        norm_mode = SHORT_CONV_NORM_L2_CLIP
        norm_param = float(norm.threshold)
    elif isinstance(norm, _UNWEIGHTED_RMS_NORM_CLASSES):
        norm_mode = SHORT_CONV_NORM_RMSNORM
        norm_param = float(norm.eps)
    else:
        return None
    _taps, pos = _resolve_sconv_pos_ids(sconv, raw_states)
    return inkling2_short_convolution_norm(
        raw_states,
        sconv.conv1d.weight.squeeze(1),
        head_dim=head_dim,
        norm_mode=norm_mode,
        norm_param=norm_param,
        conv_mask=conv_mask,
        position_ids=pos,
        transpose_bhsd=True,
    )


def _project_kv_packed(
    proj: nn.Module,
    kv_in: torch.Tensor,
    cache_attr: str,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    extra_kwargs: dict,
) -> torch.Tensor:
    """Run ``KeyValueProjection`` uncached, packing ``(linear, sconv.weight_proj)`` on dynamic short-conv layers and
    fusing ``sconv + norm + transpose`` on static short-conv sliding layers."""
    sconv = proj.sconv
    if (
        isinstance(sconv, _DYNAMIC_SHORT_CONV_CLASSES)
        and not _has_hooks(sconv)
        and "forward" not in sconv.__dict__
        and not _has_hooks(sconv.weight_proj)
    ):
        packed_kv = try_fused_packed_frozen_linear(proj, cache_attr, kv_in, (proj.linear, sconv.weight_proj))
        if packed_kv is not None:
            kv_raw, dyn_w = packed_kv
            sconv._precomputed_dynamic_weights = (kv_in, dyn_w)
            try:
                kv_conv = sconv(
                    kv_raw, kv_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
                )
            finally:
                sconv._precomputed_dynamic_weights = None
            return proj.norm(kv_conv.view(*kv_in.shape[:-1], -1, proj.head_dim)).transpose(1, 2)
    elif isinstance(sconv, _SHORT_CONV_CLASSES) and not _has_hooks(proj.linear):
        kv_raw = proj.linear(kv_in)
        fused_kv = _try_fused_sconv_norm(proj, kv_raw, conv_mask, extra_kwargs)
        if fused_kv is not None:
            return fused_kv
        kv_conv = sconv(kv_raw, kv_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs)
        return proj.norm(kv_conv.view(*kv_in.shape[:-1], -1, proj.head_dim)).transpose(1, 2)
    return proj(kv_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs)


def _run_packed_attention_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden: torch.Tensor | None,
    value_hidden: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    extra_kwargs: dict,
    *,
    is_sliding: bool,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """0-VRAM packed frozen-base attention forward: fuses ``(gate, q, r, sink[, k, v])`` sharing ``hidden_states``
    into one wide base GEMM + batched LoRA with zero-copy strided slices feeding ``L2Clip``, ``ShortConv``,
    ``SigmoidMul``, and ``RelativeAttention``; returns ``None`` to fall back when any weight is ineligible."""
    key_in = hidden_states if (is_sliding and key_hidden is None) else key_hidden
    val_in = hidden_states if (is_sliding and value_hidden is None) else value_hidden
    if key_in is None or val_in is None:
        return None
    share_kv = (key_in is hidden_states) and (val_in is hidden_states)

    q_prefix: tuple[nn.Module, ...] = (
        self.o_proj.gate_proj,
        self.q_proj.linear,
        self.relative_position_bias.linear,
        self.sink_proj,
    )
    if is_sliding:
        pack_all = (*q_prefix, self.k_proj.linear, self.v_proj.linear)
        active = pack_all if share_kv else q_prefix
        packed = try_fused_packed_frozen_linear(
            self, "_packed_attn_q_cache", hidden_states, active, pack_modules=pack_all
        )
    else:
        packed = try_fused_packed_frozen_linear(self, "_packed_attn_q_cache", hidden_states, q_prefix)
    if packed is None:
        return None

    if is_sliding and share_kv:
        gate_raw, q_raw, r_raw, sink_raw, k_raw, v_raw = packed
    else:
        gate_raw, q_raw, r_raw, sink_raw = packed
        k_raw = v_raw = None

    position_ids = extra_kwargs["position_ids"]
    input_shape = hidden_states.shape[:-1]

    query_states = self.q_proj.norm(q_raw.view(*input_shape, -1, self.q_proj.head_dim), position_ids).transpose(1, 2)

    if k_raw is not None and v_raw is not None:
        key_states = _try_fused_sconv_norm(self.k_proj, k_raw, conv_mask, extra_kwargs)
        if key_states is None:
            k_conv = self.k_proj.sconv(
                k_raw, key_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )
            key_states = self.k_proj.norm(k_conv.view(*input_shape, -1, self.k_proj.head_dim)).transpose(1, 2)
        value_states = _try_fused_sconv_norm(self.v_proj, v_raw, conv_mask, extra_kwargs)
        if value_states is None:
            v_conv = self.v_proj.sconv(
                v_raw, val_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )
            value_states = self.v_proj.norm(v_conv.view(*input_shape, -1, self.v_proj.head_dim)).transpose(1, 2)
    else:
        key_states = _project_kv_packed(self.k_proj, key_in, "_packed_kv_cache", conv_mask, cache_offset, extra_kwargs)
        value_states = _project_kv_packed(
            self.v_proj, val_in, "_packed_kv_cache", conv_mask, cache_offset, extra_kwargs
        )

    rpb = self.relative_position_bias
    r_states = rpb.norm(r_raw.view(*input_shape, rpb.num_heads, -1), position_ids)
    q_len, kv_len = relative_distance.shape[-2:]
    if getattr(rpb, "emits_compact_logits", False) and q_len == kv_len:
        if (
            supports_inkling2_relative_attn()
            and r_states.is_cuda
            and rpb.proj.is_cuda
            and r_states.device == rpb.proj.device
            and r_states.dtype in FUSED_REL_ATTN_DTYPES
            and rpb.proj.dtype in FUSED_REL_ATTN_DTYPES
            and r_states.ndim == 4
            and r_states.shape[-1] == REL_BIAS_DIM
            and not hasattr(rpb.proj, "to_local")
            and rpb.proj.shape == (REL_BIAS_DIM, rpb.rel_extent)
            and 1 <= rpb.rel_extent <= MAX_REL_EXTENT
        ):
            position_bias = RelativePositionBiasFactors(relative_states=r_states, proj=rpb.proj)
        else:
            position_bias = (r_states @ rpb.proj).transpose(1, 2)
    else:
        rel_dist = relative_distance
        if rel_dist.stride() == (0, 0):
            positions = torch.arange(q_len, device=rel_dist.device)
            rel_dist = positions[:, None] - positions[None, :]
        rel_logits = (r_states @ rpb.proj).transpose(1, 2)
        gather_index = rel_dist.clamp(0, rpb.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        position_bias = rel_logits.gather(-1, gather_index).masked_fill(
            (rel_dist < 0) | (rel_dist >= rpb.rel_extent), 0.0
        )

    sinks = sink_raw.transpose(1, 2).unsqueeze(-1)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, inkling2_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        position_bias=position_bias,
        sinks=sinks,
        **extra_kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if (
        supports_inkling2_norms_gates()
        and attn_output.is_cuda
        and gate_raw.is_cuda
        and attn_output.device == gate_raw.device
        and attn_output.dtype in FUSED_NORM_GATE_DTYPES
        and gate_raw.dtype in FUSED_NORM_GATE_DTYPES
        and gate_raw.shape == attn_output.shape
    ):
        gated = inkling2_sigmoid_mul(attn_output, gate_raw)
    else:
        gated = (attn_output.float() * torch.sigmoid(gate_raw.float())).to(attn_output.dtype)
    return self.o_proj.linear(gated), attn_weights


def _batched_attention_lora_forward(upstream, *, is_sliding: bool):
    """Uncached attention fast path: packs sibling frozen-base projections sharing ``hidden_states`` (and ``k/v``
    with dynamic short-conv ``weight_proj`` on full layers) into 0-VRAM wide GEMMs + batched LoRA, falling back to
    batched ``lora_A`` + ``upstream`` whenever any base weight is trainable, hooked, DTensor, or cached."""
    signature = inspect.signature(upstream)
    param_names = tuple(name for name in signature.parameters if name != "self")
    hidden_idx = param_names.index("hidden_states")
    key_idx = param_names.index("key_hidden_states")
    value_idx = param_names.index("value_hidden_states")
    attn_mask_idx = param_names.index("attention_mask")
    rel_dist_idx = param_names.index("relative_distance")
    conv_mask_idx = param_names.index("conv_mask")
    cache_idx = param_names.index("cache")
    cache_offset_idx = param_names.index("cache_offset")

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        hidden_states = args[hidden_idx] if len(args) > hidden_idx else kwargs.get("hidden_states")
        if hidden_states is None:
            return upstream(self, *args, **kwargs)
        key_hidden = args[key_idx] if len(args) > key_idx else kwargs.get("key_hidden_states")
        value_hidden = args[value_idx] if len(args) > value_idx else kwargs.get("value_hidden_states")
        cache = args[cache_idx] if len(args) > cache_idx else kwargs.get("cache")
        relative_distance = args[rel_dist_idx] if len(args) > rel_dist_idx else kwargs.get("relative_distance")

        if cache is None and relative_distance is not None and "position_ids" in kwargs:
            extra_kwargs = {k: v for k, v in kwargs.items() if k not in _NAMED_ATTN_KWARGS}
            if _can_run_packed_attention(self, relative_distance, cache, extra_kwargs):
                attention_mask = args[attn_mask_idx] if len(args) > attn_mask_idx else kwargs.get("attention_mask")
                conv_mask = args[conv_mask_idx] if len(args) > conv_mask_idx else kwargs.get("conv_mask")
                cache_offset = (
                    args[cache_offset_idx] if len(args) > cache_offset_idx else kwargs.get("cache_offset", 0)
                )
                packed_result = _run_packed_attention_forward(
                    self,
                    hidden_states,
                    key_hidden,
                    value_hidden,
                    attention_mask,
                    relative_distance,
                    conv_mask,
                    cache_offset,
                    extra_kwargs,
                    is_sliding=is_sliding,
                )
                if packed_result is not None:
                    return packed_result

        candidates: list[nn.Module] = [self.q_proj.linear, self.relative_position_bias.linear]
        if (is_sliding and key_hidden is None) or key_hidden is hidden_states:
            candidates.append(self.k_proj.linear)
        if (is_sliding and value_hidden is None) or value_hidden is hidden_states:
            candidates.append(self.v_proj.linear)

        eligible: list[tuple[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
        for mod in candidates:
            extracted = _extract_fast_lora(mod, hidden_states)
            if extracted is not None:
                base_w, lora_a_w, lora_b_w, scaling = extracted
                eligible.append((mod, base_w, lora_a_w, lora_b_w, scaling))

        if len(eligible) < 2:
            return upstream(self, *args, **kwargs)

        splits = _FusedBatchedLoraA.apply(hidden_states, *(item[2] for item in eligible))
        for (mod, base_w, _, lora_b_w, scaling), h_part in zip(eligible, splits, strict=True):
            mod._batched_lora_h = (hidden_states, h_part, base_w, lora_b_w, scaling)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for mod, *_ in eligible:
                mod._batched_lora_h = None

    return forward


_HEAD_ONLY_KWARGS = frozenset(
    {
        "labels",
        "shift_labels",
        "logits_to_keep",
        "num_items_in_batch",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
    }
)
_OUTPUT_PASSTHROUGH_FIELDS = (
    "cache",
    "past_key_values",
    "hidden_states",
    "attentions",
    "image_outputs",
    "video_outputs",
    "router_logits",
)


def _resolve_fused_lm_head_softcap(
    model: nn.Module,
    labels: torch.Tensor | None,
    logits_to_keep: object,
    return_dict: bool | None,
    kwargs: dict,
) -> float | None:
    """Return positive ``final_logit_softcapping`` when this call may take the fused LM head, else ``None``."""
    if not supports_softcap_cross_entropy():
        return None
    if labels is None or not model.training or not torch.is_grad_enabled():
        return None
    if not (isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool) and logits_to_keep == 0):
        return None
    effective_return_dict = getattr(model.config, "return_dict", True) if return_dict is None else return_dict
    if effective_return_dict is False:
        return None
    if not kwargs.get("skip_logits", True):
        return None
    if kwargs.get("shift_labels") is not None or kwargs.get("use_token_scaling", False):
        return None
    text_cfg = getattr(model.config, "text_config", model.config)
    wants_router_logits = kwargs.get("output_router_logits")
    if wants_router_logits is None:
        wants_router_logits = getattr(text_cfg, "output_router_logits", False)
    if wants_router_logits:
        return None
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is None or softcap <= 0:
        return None
    lm_head = getattr(model, "lm_head", None)
    if (
        type(lm_head) is not nn.Linear
        or "forward" in lm_head.__dict__
        or hasattr(lm_head.weight, "to_local")
        or lm_head.bias is not None
        or lm_head._forward_pre_hooks
        or lm_head._forward_hooks
        or not lm_head.weight.is_cuda
        or lm_head.weight.dtype not in FUSED_CE_DTYPES
    ):
        return None
    return float(softcap)


def _prefetch_batch_metadata(
    labels: torch.Tensor,
    attention_mask: object,
    position_ids: object,
) -> torch.Tensor | None:
    """Stage unpadded-mask and restart metadata, and return the shifted loss's compact row indices if needed."""
    device = labels.device
    valid = (labels[:, 1:] != LABEL_IGNORE_INDEX).flatten()
    stage_descriptors = inkling2_full_attention_graphs_enabled()
    flags: list[torch.Tensor] = [valid.all()]
    mask_idx = -1
    if (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.device == device
        and getattr(attention_mask, _MASK_ALL_ONES_ATTR, None) is None
    ):
        mask_idx = len(flags)
        flags.append((attention_mask != 0).all())
    pos_idx = -1
    restart_flags = None
    if (
        isinstance(position_ids, torch.Tensor)
        and position_ids.device == device
        and inkling2_position_cache_version(position_ids) is not None
    ):
        if stage_descriptors and position_ids.ndim == 2:
            restart_flags = (position_ids[:, 1:] == 0).flatten()
        elif get_inkling2_position_restarts(position_ids) is None:
            pos_idx = len(flags)
            flags.append((position_ids[..., 1:] == 0).any())

    metadata = torch.stack(flags)
    if stage_descriptors:
        fields = (metadata, valid) if restart_flags is None else (metadata, valid, restart_flags)
        metadata = torch.cat(fields).cpu()
    vals = metadata[: len(flags)].tolist()
    if mask_idx >= 0:
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(attention_mask, _MASK_ALL_ONES_ATTR, bool(vals[mask_idx]))
    if pos_idx >= 0:
        cache_inkling2_position_restarts(position_ids, bool(vals[pos_idx]))
    elif restart_flags is not None:
        assert isinstance(position_ids, torch.Tensor)
        cache_inkling2_document_starts(position_ids, metadata[len(flags) + valid.numel() :].tolist())
    if vals[0]:
        return None
    if stage_descriptors:
        return metadata[len(flags) : len(flags) + valid.numel()].nonzero().flatten().to(device, non_blocking=True)
    return valid.nonzero().flatten()


def _try_softcap_head_graph(
    lm_head: nn.Linear,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    softcap: float,
    vocab: int,
    valid_idx: torch.Tensor | None,
    num_items: int | torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    weight = lm_head.weight
    n_rows = hidden.shape[1] - 1 if valid_idx is None else valid_idx.numel()
    if (
        not env_flag("HALO_INKLING2_SOFTCAP_HEAD_GRAPHS", default=False)
        or not static_cuda_graphs_enabled()
        or not torch.is_grad_enabled()
        or is_multi_rank_run()
        or weight.requires_grad
        or weight.is_inference()
        or weight.dtype != torch.bfloat16
        or hidden.device.type != "cuda"
        or hidden.dtype != torch.bfloat16
        or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16)
        or not hidden.requires_grad
        or hidden.is_leaf
        or hidden.retains_grad
        or not hidden.is_contiguous()
        or not weight.is_contiguous()
        or labels.device != hidden.device
        or labels.ndim != 2
        or labels.shape != hidden.shape[:2]
        or hidden.shape[0] != 1
        or hidden.shape[1] > INKLING2_SEAM_MAX_TOKENS
        or n_rows <= 0
        or vocab <= 0
    ):
        return None
    denominator = num_items
    if isinstance(denominator, torch.Tensor):
        if denominator.device != hidden.device or denominator.ndim != 0 or denominator.requires_grad:
            return None
    elif denominator is not None:
        denominator = torch.full((), float(denominator), device=hidden.device, dtype=torch.float32)
    inputs = (hidden, labels)
    if valid_idx is not None:
        inputs += (valid_idx,)
    if denominator is not None:
        inputs += (denominator,)

    graph = getattr(lm_head, "_halo_inkling2_head_graph", None)
    if graph is None:
        graph = Inkling2SeamGraph("softcap head", single_output=False)
        lm_head._halo_inkling2_head_graph = graph
    compact = valid_idx is not None
    explicit_denom = denominator is not None
    signature = (weight.data_ptr(), weight._version, vocab, softcap, n_rows, compact, explicit_denom)
    slab = None

    def run(head_input: torch.Tensor, targets: torch.Tensor, *metadata: torch.Tensor):
        nonlocal slab
        if slab is None:
            slab = SoftcapCESlab(
                device=head_input.device,
                dtype=head_input.dtype,
                hidden_dim=head_input.shape[-1],
                vocab_size=vocab,
                n_rows=n_rows,
            )
        return softcap_linear_cross_entropy(
            head_input,
            weight,
            targets,
            softcap,
            vocab_size=vocab,
            num_items_in_batch=metadata[-1] if explicit_denom else None,
            valid_idx=metadata[0] if compact else None,
            slab=slab,
        )

    return graph.try_run(signature, run, inputs, extra_bytes=weight.nbytes + 4 * hidden.nbytes)


def _conditional_generation_forward(upstream, output_cls):
    """Big-chunk softcapped LM head with pre-backbone valid-row compaction during CUDA training with labels;
    delegates every other call to ``upstream``."""
    signature = inspect.signature(upstream)
    param_names = tuple(name for name in signature.parameters if name != "self")
    output_fields = {field.name for field in dataclasses.fields(output_cls)}

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if args:
            call_kwargs = dict(zip(param_names, args, strict=False))
            call_kwargs.update(kwargs)
        else:
            call_kwargs = kwargs

        labels = call_kwargs.get("labels")
        logits_to_keep = call_kwargs.get("logits_to_keep", 0)
        return_dict = call_kwargs.get("return_dict")
        softcap = _resolve_fused_lm_head_softcap(self, labels, logits_to_keep, return_dict, call_kwargs)
        if softcap is None:
            return upstream(self, *args, **kwargs)

        valid_idx: torch.Tensor | None = None
        if labels.ndim == 2 and labels.shape[1] > 1 and labels.is_cuda:
            valid_idx = _prefetch_batch_metadata(
                labels,
                call_kwargs.get("attention_mask"),
                call_kwargs.get("position_ids"),
            )

        model_kwargs = {k: v for k, v in call_kwargs.items() if k not in _HEAD_ONLY_KWARGS}
        model_kwargs["return_dict"] = True
        outputs = self.model(**model_kwargs)
        hidden_states = outputs.last_hidden_state

        text_cfg = getattr(self.config, "text_config", self.config)
        unpadded = getattr(text_cfg, "unpadded_vocab_size", None)
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype not in FUSED_CE_DTYPES
            or hidden_states.ndim != 3
            or labels.shape != hidden_states.shape[:2]
        ):
            logits = self.lm_head(hidden_states)
            if unpadded is not None and unpadded < logits.shape[-1]:
                logits = logits[..., :unpadded]
            logits = torch.tanh(logits.float() / softcap) * softcap
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=logits.shape[-1],
                num_items_in_batch=call_kwargs.get("num_items_in_batch"),
            )
            out_kwargs = {"loss": loss, "logits": logits}
            for field_name in _OUTPUT_PASSTHROUGH_FIELDS:
                if field_name in output_fields:
                    out_kwargs[field_name] = getattr(outputs, field_name, None)
            return output_cls(**out_kwargs)

        weight = self.lm_head.weight
        logical_vocab = weight.shape[0]
        if unpadded is not None and unpadded < weight.shape[0]:
            logical_vocab = int(unpadded)

        num_items = call_kwargs.get("num_items_in_batch")
        head_out = _try_softcap_head_graph(
            self.lm_head, hidden_states, labels, softcap, logical_vocab, valid_idx, num_items
        )
        if head_out is None:
            head_out = softcap_linear_cross_entropy(
                hidden_states,
                weight,
                labels,
                softcap,
                vocab_size=logical_vocab,
                num_items_in_batch=num_items,
                valid_idx=valid_idx,
            )
        loss, token_accuracy = head_out
        out_kwargs = {"loss": loss, "logits": None}
        for field_name in _OUTPUT_PASSTHROUGH_FIELDS:
            if field_name in output_fields:
                out_kwargs[field_name] = getattr(outputs, field_name, None)
        out = output_cls(**out_kwargs)
        # Bypass ModelOutput.__setattr__ so to_tuple() stays unpolluted while getattr(..., "token_accuracy") works.
        object.__setattr__(out, "token_accuracy", token_accuracy)
        return out

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, returns the unexpanded ``RelativePositionBiasFactors(relative_states, proj)``
    carrier on supported CUDA calls (avoiding the 64x ``[B, H, Q, 1024]`` expansion) and compact logits elsewhere."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if (
            supports_inkling2_relative_attn()
            and relative_states.is_cuda
            and self.proj.is_cuda
            and relative_states.device == self.proj.device
            and relative_states.dtype in FUSED_REL_ATTN_DTYPES
            and self.proj.dtype in FUSED_REL_ATTN_DTYPES
            and relative_states.ndim == 4
            and relative_states.shape[-1] == REL_BIAS_DIM
            and not hasattr(self.proj, "to_local")
            and self.proj.shape == (REL_BIAS_DIM, self.rel_extent)
            and 1 <= self.rel_extent <= MAX_REL_EXTENT
        ):
            return RelativePositionBiasFactors(relative_states=relative_states, proj=self.proj)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _rms_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    return float(eps)


def _is_fusable_rms_norm(norm: nn.Module, device: torch.device) -> bool:
    if not isinstance(norm, _RMS_NORM_CLASSES):
        return False
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 1
        and weight.is_cuda
        and weight.device == device
        and weight.dtype in FUSED_NORM_GATE_DTYPES
        and not hasattr(weight, "to_local")
        and getattr(norm, "with_scale", True)
        and not _has_hooks(norm)
        and (getattr(norm, "variance_epsilon", None) is not None or getattr(norm, "eps", None) is not None)
    )


def _is_fusable_residual(res: nn.Module | None, device: torch.device, *, num_queries: int) -> bool:
    if res is None:
        return True
    if not isinstance(res, _RESIDUAL_CLASSES) or "forward" in res.__dict__:
        return False
    query = getattr(res, "query", None)
    norm = getattr(res, "norm", None)
    return (
        isinstance(query, torch.Tensor)
        and query.is_cuda
        and query.device == device
        and query.dtype in FUSED_RESIDUAL_DTYPES
        and not hasattr(query, "to_local")
        and not _has_hooks(res)
        and norm is not None
        and getattr(norm, "weight", None) is None
        and hasattr(norm, "eps")
        and not _has_hooks(norm)
        and num_queries <= MAX_FUSED_RESIDUAL_BLOCKS
    )


def _is_fusable_message_gate(gate: nn.Module, device: torch.device) -> bool:
    if not isinstance(gate, inkling2_loop_modeling.Inkling2LoopMessageGate) or "forward" in gate.__dict__:
        return False
    norm = getattr(gate, "norm", None)
    down_proj = getattr(gate, "down_proj", None)
    down_w = getattr(down_proj, "weight", None)
    return (
        norm is not None
        and getattr(norm, "weight", None) is None
        and hasattr(norm, "eps")
        and not _has_hooks(gate)
        and not _has_hooks(norm)
        and isinstance(down_w, torch.Tensor)
        and down_w.is_cuda
        and down_w.device == device
        and down_w.dtype in FUSED_NORM_GATE_DTYPES
    )


def _can_run_fused_decoder_layer(
    self: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    *,
    is_full: bool,
    is_loop: bool,
) -> bool:
    if not (
        supports_inkling2_residual()
        and supports_inkling2_norms_gates()
        and isinstance(hidden_states, torch.Tensor)
        and isinstance(block_states, torch.Tensor)
        and hidden_states.is_cuda
        and block_states.is_cuda
        and hidden_states.device == block_states.device
        and hidden_states.dtype in FUSED_RESIDUAL_DTYPES
        and block_states.dtype in FUSED_RESIDUAL_DTYPES
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and hidden_states.ndim >= 2
        and block_states.ndim == hidden_states.ndim + 1
        and block_states.shape[-2] + 1 <= MAX_FUSED_RESIDUAL_BLOCKS
        and (not self.is_block_boundary or block_states.shape[-2] + 2 <= MAX_FUSED_RESIDUAL_BLOCKS)
    ):
        return False
    device = hidden_states.device
    if not _is_fusable_residual(self.attention_input, device, num_queries=3 if is_full else 1):
        return False
    if not _is_fusable_residual(self.mlp_input, device, num_queries=1):
        return False
    if not _is_fusable_rms_norm(self.post_attention_layernorm, device):
        return False
    if is_full:
        if not (
            _is_fusable_rms_norm(self.q_input_layernorm, device)
            and _is_fusable_rms_norm(self.k_input_layernorm, device)
            and _is_fusable_rms_norm(self.v_input_layernorm, device)
        ):
            return False
    else:
        if not _is_fusable_rms_norm(self.input_layernorm, device):
            return False
    return not (
        is_loop
        and messages is not None
        and not (
            isinstance(messages, torch.Tensor)
            and messages.is_cuda
            and messages.device == device
            and messages.dtype in FUSED_NORM_GATE_DTYPES
            and messages.ndim == hidden_states.ndim + 1
            and messages.shape[-2] == 4
            and _is_fusable_message_gate(self.q_message_gate, device)
            and _is_fusable_message_gate(self.k_message_gate, device)
            and _is_fusable_message_gate(self.v_message_gate, device)
            and _is_fusable_message_gate(self.mlp_message_gate, device)
        )
    )


def _stacked_qkv_norm_weights(layer: nn.Module, q_ln: nn.Module, k_ln: nn.Module, v_ln: nn.Module) -> torch.Tensor:
    """Return stacked ``[3, H]`` norm weights for full-attention layers, cached by ``(data_ptr, _version)`` when all
    three norm weights are frozen (or grad is disabled) and live-stacked when trainable."""
    wq, wk, wv = q_ln.weight, k_ln.weight, v_ln.weight
    if torch.is_grad_enabled() and (wq.requires_grad or wk.requires_grad or wv.requires_grad):
        return torch.stack([wq, wk, wv], dim=0)
    key = (
        wq.device,
        wq.dtype,
        wq.data_ptr(),
        wq._version,
        wk.data_ptr(),
        wk._version,
        wv.data_ptr(),
        wv._version,
    )
    cached = getattr(layer, "_stacked_qkv_ln_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with torch.no_grad():
        stacked = torch.stack([wq.detach(), wk.detach(), wv.detach()], dim=0)
    layer._stacked_qkv_ln_cache = (key, stacked)
    return stacked


def _try_run_batched_qkv_message_gate(
    layer: nn.Module,
    h_in: torch.Tensor,
    messages: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
    *,
    shared_h: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run ``(q_message_gate, k_message_gate, v_message_gate)`` + output RMSNorm in one 3-way batched autograd
    Function when all 9 gate linears are plain frozen weights and share ``norm.eps``; else ``None`` to fall back."""
    q_mg, k_mg, v_mg = layer.q_message_gate, layer.k_message_gate, layer.v_message_gate
    gate_eps = float(q_mg.norm.eps)
    if float(k_mg.norm.eps) != gate_eps or float(v_mg.norm.eps) != gate_eps:
        return None
    hidden = messages.shape[-1]
    if hidden > 4096:
        return None
    packed = get_or_pack_qkv_message_gate_weights(layer, (q_mg, k_mg, v_mg), hidden, messages.device)
    if packed is None:
        return None
    down_w, up_w = packed
    out_3 = inkling2_batched_qkv_message_gate_norm(
        h_in,
        messages[..., :3, :],
        norm_weight,
        down_w,
        up_w,
        gate_eps,
        norm_eps,
        out_dtype,
        shared_h=shared_h,
    )
    return out_3.unbind(0)


def _try_run_inkling2_sonic_moe(
    mlp: nn.Module,
    mlp_in: torch.Tensor,
    fp8: tuple[FrozenExpertFp8 | None, FrozenExpertFp8 | None] = (None, None),
) -> torch.Tensor | None:
    """Intercept ``EPInkling2MoELayer`` / ``EPInkling2LoopMoELayer`` through Inkling 2's SonicMoE exact adjoint engine
    (0 sensitive paths, ~71% lower MoE activation VRAM, SM90+ QuACK persistent WGMMA) when all safety invariants hold;
    returns ``None`` to fall back to ``mlp(mlp_in)``."""
    if not (
        inkling2_sonic_moe_enabled()
        and supports_inkling2_sonic_moe()
        and mlp_in.is_cuda
        and mlp_in.dtype in SONIC_MOE_DTYPES
        and hasattr(mlp, "dispatcher")
        and getattr(mlp, "_use_grouped_mm", False)
        and getattr(mlp, "_lowp", None) is None
        and not getattr(mlp, "_expert_lora_attrs", None)
        and getattr(mlp, "expert_tp_size", 0) == 1
        and not getattr(mlp, "_capture_routing", False)
        and not getattr(mlp, "fp32_experts", False)
        and getattr(mlp, "gate_up_proj_bias", None) is None
        and getattr(mlp, "down_proj_bias", None) is None
        and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != mlp_in.dtype)
        and not _has_hooks(mlp)
        and "forward" not in mlp.__dict__
    ):
        return None
    shared_attr = getattr(mlp, "_shared_expert_attr", None)
    if shared_attr and getattr(mlp, shared_attr, None) is not None:
        return None
    gate = getattr(mlp, "gate", None)
    act_fn = getattr(mlp, "act_fn", None)
    if gate is None or act_fn is None or _has_hooks(gate) or _has_hooks(act_fn):
        return None
    gate_softcap = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
    up_softcap = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
    if gate_softcap is None or up_softcap is None or gate_softcap <= 0 or up_softcap <= 0:
        return None

    has_banks = bool(getattr(mlp, "has_frozen_banks", False))
    w1_param: torch.Tensor | None = None
    w2_param: torch.Tensor | None = None
    w1_bank = None
    w2_bank = None
    if has_banks:
        w1_bank = mlp.build_frozen_bank("gate_up_proj")
        w2_bank = mlp.build_frozen_bank("down_proj")
    else:
        w1_param = getattr(mlp, "gate_up_proj", None)
        w2_param = getattr(mlp, "down_proj", None)
        if not (
            isinstance(w1_param, torch.Tensor)
            and isinstance(w2_param, torch.Tensor)
            and w1_param.is_cuda
            and w2_param.is_cuda
            and w1_param.device == mlp_in.device
            and w2_param.device == mlp_in.device
            and w1_param.dtype in _FAST_LORA_DTYPES
            and w2_param.dtype in _FAST_LORA_DTYPES
            and not hasattr(w1_param, "to_local")
            and not hasattr(w2_param, "to_local")
        ):
            return None

    orig_shape = mlp_in.shape
    flat = mlp_in.reshape(-1, orig_shape[-1])
    topk_indices, topk_weights = mlp._route_hidden_states(flat)
    topk_indices = topk_indices.long()
    topk_weights = topk_weights.float()

    mlp._warm_expert_kernels(flat.device, mlp_in.dtype, flat.shape[-1], topk_indices.shape[1])
    mlp._record_expert_load(topk_indices)

    if mlp.ep_size > 1:
        flat = mlp._rank_uniform_dispatch_input(flat, topk_weights)
        with mlp._perf("ep.dispatch"):
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = mlp.dispatcher.dispatch(
                flat, topk_indices, topk_weights, owner=mlp
            )
        with mlp._perf("ep.expert_compute"):
            output = inkling2_sonic_moe_experts(
                recv_x,
                recv_topk_idx,
                recv_topk_weights,
                experts_per_rank=mlp.experts_per_rank,
                gate_cap=float(gate_softcap),
                up_cap=float(up_softcap),
                w1_param=w1_param,
                w2_param=w2_param,
                w1_bank=w1_bank,
                w2_bank=w2_bank,
                recv_counts=recv_counts,
                fp8=fp8,
            )
        with mlp._perf("ep.combine"):
            combined = mlp.dispatcher.combine(output, recv_topk_weights, handle, owner=mlp)
        return combined.view(*orig_shape)

    with mlp._perf("ep.expert_compute"):
        out = inkling2_sonic_moe_experts(
            flat,
            topk_indices,
            topk_weights,
            experts_per_rank=mlp.experts_per_rank,
            gate_cap=float(gate_softcap),
            up_cap=float(up_softcap),
            w1_param=w1_param,
            w2_param=w2_param,
            w1_bank=w1_bank,
            w2_bank=w2_bank,
            recv_counts=None,
            fp8=fp8,
        )
    return out.view(*orig_shape)


def _run_inkling2_fp8_mlp(layer: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    mlp = layer.mlp
    if not (
        x.is_cuda and x.dtype == torch.bfloat16
        and getattr(mlp, "_use_grouped_mm", False)
        and getattr(mlp, "expert_tp_size", 0) == 1
        and getattr(mlp, "_lowp", None) is None
        and (mlp.ep_size > 1 or meets_wave_occupancy_gate(x.numel() // x.shape[-1] * mlp.top_k))
    ):
        return None
    fc1, fc2 = eligible_projections(
        getattr(layer, "_halo_layer_idx", None), getattr(layer, "_halo_num_layers", None)
    )
    if not (fc1 or fc2):
        return None
    banked = mlp.has_frozen_banks
    sources = {}
    packed = {}
    for name, eligible in (("gate_up_proj", fc1), ("down_proj", fc2)):
        if not eligible or getattr(mlp, f"{name}_bias", None) is not None:
            continue
        bank = mlp.build_frozen_bank(name) if banked else None
        weight = getattr(mlp, name, None) if getattr(mlp, "_lowp_weight_cacheable", False) else None
        projection = resolve_frozen_expert_fp8(weight, bank, x.dtype)
        if projection is not None:
            packed[name] = projection
            sources[id(bank.data if bank is not None else weight)] = projection
    if packed:
        sonic = _try_run_inkling2_sonic_moe(mlp, x, (packed.get("gate_up_proj"), packed.get("down_proj")))
        if sonic is not None:
            return sonic
        return run_with_fp8_experts(mlp, x, sources)
    return None


def _run_layer_mlp(layer: nn.Module, mlp_in: torch.Tensor) -> torch.Tensor:
    """Run ``layer.mlp(mlp_in)`` via SonicMoE when eligible, with optional TapeSAC Tier-2 sub-block checkpointing and
    calibration measurement."""

    def _exec_mlp(x: torch.Tensor) -> torch.Tensor:
        if sm90_fp8_moe_enabled():
            fp8 = _run_inkling2_fp8_mlp(layer, x)
            if fp8 is not None:
                return fp8
        sonic = _try_run_inkling2_sonic_moe(layer.mlp, x)
        if sonic is not None:
            return sonic
        return layer.mlp(x)

    if getattr(layer, "_tape_sac_checkpoint_mlp", False) and layer.training and torch.is_grad_enabled():
        ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
        if ckpt_fn is not None:
            if mlp_in.requires_grad:
                return ckpt_fn(_exec_mlp, mlp_in)
            if any(p.requires_grad for p in layer.mlp.parameters()):
                return ckpt_fn(_exec_mlp, mlp_in.detach().requires_grad_())
    mlp_rec = active_mlp_calibration_recorder()
    if mlp_rec is not None and mlp_in.is_cuda:
        ephem_before = current_recompute_ephemeral_bytes()
        alloc_before = torch.cuda.memory_allocated(mlp_in.device)
        out = _exec_mlp(mlp_in)
        alloc_after = torch.cuda.memory_allocated(mlp_in.device)
        ephem_after = current_recompute_ephemeral_bytes()
        mlp_rec(max(0, (alloc_after - alloc_before) - (ephem_after - ephem_before)))
        return out
    return _exec_mlp(mlp_in)


_MASK_ALL_ONES_ATTR = "_inkling2_mask_all_ones"


def _attention_mask_is_unpadded(attention_mask: object) -> bool:
    """True when ``attention_mask`` imposes zero padding (``None``, dict of ``None``s, or an all-nonzero tensor,
    cached once per batch tensor so steady-state replays incur zero host syncs)."""
    if attention_mask is None:
        return True
    if isinstance(attention_mask, dict):
        return all(v is None for v in attention_mask.values())
    if isinstance(attention_mask, torch.Tensor):
        cached = getattr(attention_mask, _MASK_ALL_ONES_ATTR, None)
        if isinstance(cached, bool):
            return cached
        all_ones = bool((attention_mask != 0).all().item())
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(attention_mask, _MASK_ALL_ONES_ATTR, all_ones)
        return all_ones
    return False


def _monolithic_call_skip_reason(attention_mask: object, kwargs: dict) -> str | None:
    """Return ``None`` if this backbone call's top-level kwargs are eligible for monolithic CUDA Graph execution,
    otherwise a concise diagnostic string."""
    if not monolithic_cuda_graphs_enabled():
        return "disabled via HALO_MONOLITHIC_CUDA_GRAPHS=0 or HALO_STATIC_CUDA_GRAPHS=0"
    if not _attention_mask_is_unpadded(attention_mask):
        return f"padded attention_mask ({type(attention_mask).__name__})"
    if kwargs.get("seq_idx") is not None:
        return "seq_idx!=None"
    if kwargs.get("output_hidden_states", False):
        return "output_hidden_states=True"
    if kwargs.get("output_attentions", False):
        return "output_attentions=True"
    if kwargs.get("output_router_logits", False):
        return "output_router_logits=True"
    if kwargs.get("return_dict", True) is False:
        return "return_dict=False"
    return None


def _replace_call_arg(
    args: tuple,
    kwargs: dict,
    idx: int,
    name: str,
    value: object,
) -> tuple[tuple, dict]:
    if idx >= 0 and len(args) > idx:
        return (*args[:idx], value, *args[idx + 1 :]), kwargs
    return args, {**kwargs, name: value}


def _stamp_inkling2_layer_indices(text_model: nn.Module) -> None:
    """Stamp ``(_halo_layer_idx, _halo_num_layers)`` once onto each decoder layer and its dense projection owners
    so interior-layer FP8 LoRA protection ``[2, N-3]`` works without mutating upstream module signatures."""
    layers = getattr(text_model, "layers", None)
    if not layers:
        return
    num_layers = len(layers)
    if getattr(text_model, "_halo_stamped_num_layers", None) == num_layers:
        return
    for idx, layer in enumerate(layers):
        targets: list[nn.Module] = [layer]
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            targets.append(attn)
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias"):
                proj = getattr(attn, proj_name, None)
                if proj is not None:
                    targets.append(proj)
                    lin = getattr(proj, "linear", None)
                    if lin is not None:
                        targets.append(lin)
        for gate_name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            mg = getattr(layer, gate_name, None)
            if mg is not None:
                targets.append(mg)
        for target in targets:
            target._halo_layer_idx = idx
            target._halo_num_layers = num_layers
    text_model._halo_stamped_num_layers = num_layers


def _text_model_tape_sac_forward(upstream):
    """Wrap ``Inkling2TextModel.forward`` / ``Inkling2LoopTextModel.forward`` with the per-backbone TapeSAC
    context plus monolithic / piecewise static CUDA Graph execution; forces ``use_cache=False`` only when TapeSAC
    is actively uncheckpointing a training forward."""
    sig = inspect.signature(upstream)
    param_names = tuple(name for name in sig.parameters if name != "self")
    input_ids_idx = param_names.index("input_ids") if "input_ids" in param_names else -1
    attn_mask_idx = param_names.index("attention_mask") if "attention_mask" in param_names else -1
    pos_ids_idx = param_names.index("position_ids") if "position_ids" in param_names else -1
    cache_idx = param_names.index("cache") if "cache" in param_names else -1
    embeds_idx = param_names.index("inputs_embeds") if "inputs_embeds" in param_names else -1
    use_cache_idx = param_names.index("use_cache") if "use_cache" in param_names else -1

    def _run_uncheckpointed_with_graphs(
        self: nn.Module,
        args: tuple,
        kwargs: dict,
        *,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        probe: torch.Tensor,
        layers,
    ):
        attention_mask = (
            args[attn_mask_idx] if (attn_mask_idx >= 0 and len(args) > attn_mask_idx) else kwargs.get("attention_mask")
        )
        position_ids = (
            args[pos_ids_idx] if (pos_ids_idx >= 0 and len(args) > pos_ids_idx) else kwargs.get("position_ids")
        )
        mono_skip_reason = _monolithic_call_skip_reason(attention_mask, kwargs)
        fb_args, fb_kwargs = args, kwargs
        mono_runner = get_or_create_inkling2_monolithic_runner(self)
        if mono_skip_reason is not None:
            mono_runner._log_skip_once(mono_skip_reason)
        else:
            mono_eligible_env = (
                not mono_runner._disabled
                and not mono_runner._failed
                and (mono_runner._allow_cpu_for_test or (probe.is_cuda and torch.cuda.is_available()))
            )
            if mono_eligible_env:
                embeds = inputs_embeds if isinstance(inputs_embeds, torch.Tensor) else self.embed_tokens(input_ids)
                if isinstance(position_ids, torch.Tensor):
                    pos_ids = position_ids
                else:
                    pos_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
                    cache_inkling2_position_restarts(pos_ids, False)
                mono_out = mono_runner.try_run_backbone(
                    self,
                    embeds,
                    pos_ids,
                    all_uncheckpointed=True,
                    plan_meta_fn=lambda bb, sl, _cpu=mono_runner._allow_cpu_for_test: _plan_inkling2_monolithic_meta(
                        bb, sl, embeds.dtype, embeds.device, allow_cpu_for_test=_cpu
                    ),
                    build_plan_fn=lambda bb, s, sp, nc, _cpu=mono_runner._allow_cpu_for_test: (
                        _build_inkling2_monolithic_plan(bb, s, sp, nc, allow_cpu_for_test=_cpu)
                    ),
                )
                if mono_out is not None:
                    return MoeModelOutputWithPast(last_hidden_state=mono_out, cache=None)
                # Avoid re-running self.embed_tokens on fallback when we already embedded input_ids.
                if not isinstance(inputs_embeds, torch.Tensor):
                    fb_args, fb_kwargs = _replace_call_arg(fb_args, fb_kwargs, input_ids_idx, "input_ids", None)
                    fb_args, fb_kwargs = _replace_call_arg(fb_args, fb_kwargs, embeds_idx, "inputs_embeds", embeds)
                if mono_runner.is_observing_pending(embeds, pos_ids):
                    return upstream(self, *fb_args, **fb_kwargs)

        runner = get_or_create_inkling2_graph_runner(self)
        with runner.step_scope(
            layers,
            batch_size=int(probe.shape[0]),
            seq_len=int(probe.shape[1]),
            device=probe.device,
            all_uncheckpointed=True,
            build_call_pieces=_build_inkling2_call_pieces,
        ) as active_runner:
            out = upstream(self, *fb_args, **fb_kwargs)
            if active_runner is not None and active_runner.is_replaying:
                last_h = getattr(out, "last_hidden_state", out[0] if isinstance(out, tuple) and out else None)
                if isinstance(last_h, torch.Tensor):
                    active_runner.track_step_output(last_h)
            return out

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        _stamp_inkling2_layer_indices(self)
        if not self.training or not torch.is_grad_enabled():
            return upstream(self, *args, **kwargs)
        cache = args[cache_idx] if (cache_idx >= 0 and len(args) > cache_idx) else kwargs.get("cache")
        if cache is None:
            cache = kwargs.get("past_key_values")
        if cache is not None:
            return upstream(self, *args, **kwargs)
        inputs_embeds = (
            args[embeds_idx] if (embeds_idx >= 0 and len(args) > embeds_idx) else kwargs.get("inputs_embeds")
        )
        input_ids = (
            args[input_ids_idx] if (input_ids_idx >= 0 and len(args) > input_ids_idx) else kwargs.get("input_ids")
        )
        probe = inputs_embeds if isinstance(inputs_embeds, torch.Tensor) else input_ids
        if not isinstance(probe, torch.Tensor):
            return upstream(self, *args, **kwargs)
        existing_mono = getattr(self, "_halo_inkling2_monolithic_runner", None)
        existing_runner = getattr(self, "_halo_inkling2_graph_runner", None)
        graph_captured_bytes = (existing_mono.captured_pool_bytes if existing_mono is not None else 0) + (
            existing_runner.captured_pool_bytes if existing_runner is not None else 0
        )
        graph_extra_bytes = (existing_mono.captured_extra_bytes if existing_mono is not None else 0) + (
            existing_runner.captured_extra_bytes if existing_runner is not None else 0
        )
        ctx = get_or_create_tape_sac_controller(self).begin_forward(
            self,
            probe,
            cache=cache,
            graph_captured_bytes=graph_captured_bytes,
            graph_extra_bytes=graph_extra_bytes,
        )
        layers = getattr(self, "layers", None)
        if ctx is None:
            all_uncheckpointed = bool(layers) and all(
                not getattr(layer, "gradient_checkpointing", False) for layer in layers
            )
            if all_uncheckpointed and probe.ndim >= 2:
                return _run_uncheckpointed_with_graphs(
                    self,
                    args,
                    kwargs,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    probe=probe,
                    layers=layers,
                )
            return upstream(self, *args, **kwargs)
        # Prevent DynamicCache allocation when TapeSAC temporarily disables layer.gradient_checkpointing.
        if use_cache_idx >= 0 and len(args) > use_cache_idx:
            args = (*args[:use_cache_idx], False, *args[use_cache_idx + 1 :])
        else:
            kwargs = {**kwargs, "use_cache": False}
        with ctx:
            if ctx.all_uncheckpointed and layers and probe.ndim >= 2:
                return _run_uncheckpointed_with_graphs(
                    self,
                    args,
                    kwargs,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    probe=probe,
                    layers=layers,
                )
            if not ctx.all_uncheckpointed:
                released = False
                if existing_mono is not None and existing_mono.is_captured:
                    existing_mono.invalidate(abandon=True)
                    released = True
                if existing_runner is not None and existing_runner.is_captured:
                    existing_runner.invalidate(abandon=True)
                    released = True
                if released and probe.is_cuda:
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
            return upstream(self, *args, **kwargs)

    forward._halo_tape_sac_wrapped = True
    return forward


def _install_tape_sac_layer_call(layer_cls: type) -> None:
    if getattr(layer_cls.__call__, "_halo_tape_sac_call", False):
        return
    parent_call = layer_cls.__call__

    @functools.wraps(parent_call)
    def _tape_sac_call(self, *args, **kwargs):
        ctx = active_tape_sac_context()
        if ctx is None or not self.training or not torch.is_grad_enabled():
            return parent_call(self, *args, **kwargs)
        return ctx.run_layer(self, parent_call, args, kwargs)

    _tape_sac_call._halo_tape_sac_call = True
    layer_cls.__call__ = _tape_sac_call


def _piecewise_ineligibility_reason(
    self: nn.Module,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache,
    cache_offset: int,
    extra_kwargs: dict,
) -> str | None:
    """Return ``None`` iff this decoder-layer invocation can execute through the 3-piece static CUDA Graph
    decomposition (Piece A pre-attention -> eager relative/FA3 attention -> Piece B post-attention/pre-MLP -> eager
    MLP -> Piece C post-MLP), otherwise a short diagnostic string.

    Note: ``cache_offset`` is unused whenever ``cache is None`` (e.g. Inkling2Loop passes 2..N pass non-zero
    ``cache_offset`` during uncached training)."""
    del cache_offset
    if cache is not None:
        return "cache!=None"
    if attention_mask is not None:
        return "attention_mask!=None"
    if conv_mask is not None:
        return "conv_mask!=None"
    if relative_distance is None:
        return "relative_distance=None"
    if relative_distance.shape[-2] != relative_distance.shape[-1]:
        return f"non-square relative_distance {tuple(relative_distance.shape)}"
    if "position_ids" not in extra_kwargs:
        return "missing position_ids"
    if extra_kwargs.get("seq_idx") is not None:
        return "seq_idx!=None"
    if not supports_inkling2_relative_attn():
        return "relative_attn unavailable"
    if not supports_inkling2_short_conv():
        return "short_conv unavailable"
    attn = self.self_attn
    if not _can_run_packed_attention(attn, relative_distance, None, extra_kwargs):
        return "packed_attention ineligible"
    if _has_hooks(attn):
        return "self_attn hook"
    if _has_hooks(self.post_attention_convolution):
        return "post_attn_conv hook"
    if _has_hooks(self.post_mlp_convolution):
        return "post_mlp_conv hook"
    if attn.config._attn_implementation != INKLING2_RELATIVE_FLEX:
        return f"attn_impl={attn.config._attn_implementation!r}"
    if attn.training and attn.attention_dropout:
        return "attention_dropout>0"
    rpb = attn.relative_position_bias
    if not (
        getattr(rpb, "emits_compact_logits", False)
        and rpb.proj.is_cuda
        and rpb.proj.dtype in FUSED_REL_ATTN_DTYPES
        and not hasattr(rpb.proj, "to_local")
        and rpb.proj.shape == (REL_BIAS_DIM, rpb.rel_extent)
        and 1 <= rpb.rel_extent <= MAX_REL_EXTENT
    ):
        return "rpb ineligible"
    return None


def _can_use_piecewise_decoder_layer(
    self: nn.Module,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache,
    cache_offset: int,
    extra_kwargs: dict,
) -> bool:
    """Whether this decoder-layer invocation can execute through the 3-piece static CUDA Graph decomposition."""
    return (
        _piecewise_ineligibility_reason(
            self, attention_mask, relative_distance, conv_mask, cache, cache_offset, extra_kwargs
        )
        is None
    )


def _layer_pre_attn_piece(
    self: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    position_ids: torch.Tensor,
    *,
    is_full: bool,
    is_loop: bool,
    allow_unpacked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Piece A: AttnRes + QKV MessageGate + InputRMSNorm + packed QKVR/KV LoRA + L2Clip + ShortConv+Norm."""
    dtype = hidden_states.dtype
    hidden_size = hidden_states.shape[-1]
    attn = self.self_attn
    is_sliding = not is_full

    prev_k_pos = getattr(attn.k_proj.sconv, "document_positions", None)
    prev_v_pos = getattr(attn.v_proj.sconv, "document_positions", None)
    attn.k_proj.sconv.document_positions = position_ids
    attn.v_proj.sconv.document_positions = position_ids
    shared_gates = (
        (self.q_message_gate, self.k_message_gate, self.v_message_gate)
        if isinstance(self, inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer)
        else ()
    )
    prev_shared = tuple(getattr(g, "_shared_hidden_norm", None) for g in shared_gates)
    if shared_gates:
        shared_cache: dict[tuple[float, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        for g in shared_gates:
            g._shared_hidden_norm = shared_cache

    try:
        if is_sliding:
            in_ln = self.input_layernorm
            in_eps = _rms_eps(in_ln)
            if is_loop and messages is not None:
                if self.attention_input is not None:
                    attn_h = inkling2_attention_residual(
                        block_states,
                        hidden_states,
                        self.attention_input.query.view(1, hidden_size),
                        float(self.attention_input.norm.eps),
                    ).squeeze(-2)
                else:
                    attn_h = hidden_states
                batched_qkv = _try_run_batched_qkv_message_gate(
                    self, attn_h, messages, in_ln.weight, in_eps, dtype, shared_h=True
                )
                if batched_qkv is not None:
                    q_in, k_in, v_in = batched_qkv
                else:
                    query_message, key_message, value_message = messages[..., :3, :].unbind(-2)
                    fused_norm_spec = (in_ln.weight, in_eps, dtype)
                    self.q_message_gate._fused_out_norm = fused_norm_spec
                    self.k_message_gate._fused_out_norm = fused_norm_spec
                    self.v_message_gate._fused_out_norm = fused_norm_spec
                    try:
                        q_in = self.q_message_gate(attn_h, query_message)
                        k_in = self.k_message_gate(attn_h, key_message)
                        v_in = self.v_message_gate(attn_h, value_message)
                    finally:
                        self.q_message_gate._fused_out_norm = None
                        self.k_message_gate._fused_out_norm = None
                        self.v_message_gate._fused_out_norm = None
            else:
                if self.attention_input is not None:
                    q_in = inkling2_attention_residual(
                        block_states,
                        hidden_states,
                        self.attention_input.query.view(1, hidden_size),
                        float(self.attention_input.norm.eps),
                        norm_weights=in_ln.weight.unsqueeze(0),
                        norm_eps=in_eps,
                        out_dtype=dtype,
                    ).squeeze(-2)
                else:
                    q_in = inkling2_rmsnorm_cast(hidden_states, in_ln.weight, in_eps, dtype)
                k_in = v_in = q_in
        else:
            q_ln, k_ln, v_ln = self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm
            q_eps, k_eps, v_eps = _rms_eps(q_ln), _rms_eps(k_ln), _rms_eps(v_ln)
            if is_loop and messages is not None:
                if self.attention_input is not None:
                    qkv_h = inkling2_attention_residual(
                        block_states,
                        hidden_states,
                        self.attention_input.query.view(3, hidden_size),
                        float(self.attention_input.norm.eps),
                        q_first=True,
                    )
                else:
                    qkv_h = None
                batched_qkv = None
                if q_eps == k_eps == v_eps and q_ln.weight.dtype == k_ln.weight.dtype == v_ln.weight.dtype:
                    stacked_ln = _stacked_qkv_norm_weights(self, q_ln, k_ln, v_ln)
                    batched_qkv = _try_run_batched_qkv_message_gate(
                        self,
                        qkv_h if qkv_h is not None else hidden_states,
                        messages,
                        stacked_ln,
                        q_eps,
                        dtype,
                        shared_h=(qkv_h is None),
                    )
                if batched_qkv is not None:
                    q_in, k_in, v_in = batched_qkv
                else:
                    query_message, key_message, value_message = messages[..., :3, :].unbind(-2)
                    if qkv_h is not None:
                        q_h, k_h, v_h = qkv_h.unbind(0)
                    else:
                        q_h = k_h = v_h = hidden_states
                    self.q_message_gate._fused_out_norm = (q_ln.weight, q_eps, dtype)
                    self.k_message_gate._fused_out_norm = (k_ln.weight, k_eps, dtype)
                    self.v_message_gate._fused_out_norm = (v_ln.weight, v_eps, dtype)
                    try:
                        q_in = self.q_message_gate(q_h, query_message)
                        k_in = self.k_message_gate(k_h, key_message)
                        v_in = self.v_message_gate(v_h, value_message)
                    finally:
                        self.q_message_gate._fused_out_norm = None
                        self.k_message_gate._fused_out_norm = None
                        self.v_message_gate._fused_out_norm = None
            else:
                if self.attention_input is not None:
                    if q_eps == k_eps == v_eps and q_ln.weight.dtype == k_ln.weight.dtype == v_ln.weight.dtype:
                        q_in, k_in, v_in = inkling2_attention_residual(
                            block_states,
                            hidden_states,
                            self.attention_input.query.view(3, hidden_size),
                            float(self.attention_input.norm.eps),
                            norm_weights=_stacked_qkv_norm_weights(self, q_ln, k_ln, v_ln),
                            norm_eps=q_eps,
                            out_dtype=dtype,
                            q_first=True,
                        ).unbind(0)
                    else:
                        q_h, k_h, v_h = inkling2_attention_residual(
                            block_states,
                            hidden_states,
                            self.attention_input.query.view(3, hidden_size),
                            float(self.attention_input.norm.eps),
                            q_first=True,
                        ).unbind(0)
                        q_in = inkling2_rmsnorm_cast(q_h, q_ln.weight, q_eps, dtype)
                        k_in = inkling2_rmsnorm_cast(k_h, k_ln.weight, k_eps, dtype)
                        v_in = inkling2_rmsnorm_cast(v_h, v_ln.weight, v_eps, dtype)
                else:
                    q_in = inkling2_rmsnorm_cast(hidden_states, q_ln.weight, q_eps, dtype)
                    k_in = inkling2_rmsnorm_cast(hidden_states, k_ln.weight, k_eps, dtype)
                    v_in = inkling2_rmsnorm_cast(hidden_states, v_ln.weight, v_eps, dtype)

        share_kv = (k_in is q_in) and (v_in is q_in)
        q_prefix: tuple[nn.Module, ...] = (
            attn.o_proj.gate_proj,
            attn.q_proj.linear,
            attn.relative_position_bias.linear,
            attn.sink_proj,
        )
        if is_sliding:
            pack_all = (*q_prefix, attn.k_proj.linear, attn.v_proj.linear)
            active = pack_all if share_kv else q_prefix
            packed = try_fused_packed_frozen_linear(attn, "_packed_attn_q_cache", q_in, active, pack_modules=pack_all)
        else:
            packed = try_fused_packed_frozen_linear(attn, "_packed_attn_q_cache", q_in, q_prefix)
        if packed is None:
            if not allow_unpacked:
                return None
            gate_raw = attn.o_proj.gate_proj(q_in)
            q_raw = attn.q_proj.linear(q_in)
            r_raw = attn.relative_position_bias.linear(q_in)
            sink_raw = attn.sink_proj(q_in)
            k_raw = v_raw = None
        elif is_sliding and share_kv:
            gate_raw, q_raw, r_raw, sink_raw, k_raw, v_raw = packed
        else:
            gate_raw, q_raw, r_raw, sink_raw = packed
            k_raw = v_raw = None

        input_shape = q_in.shape[:-1]
        pos_kwargs = {"position_ids": position_ids}
        query_states = attn.q_proj.norm(q_raw.view(*input_shape, -1, attn.q_proj.head_dim), position_ids).transpose(
            1, 2
        )
        if k_raw is not None and v_raw is not None:
            key_states = _try_fused_sconv_norm(attn.k_proj, k_raw, None, pos_kwargs)
            if key_states is None:
                k_conv = attn.k_proj.sconv(k_raw, k_in, cache=None, conv_mask=None, cache_offset=0, **pos_kwargs)
                key_states = attn.k_proj.norm(k_conv.view(*input_shape, -1, attn.k_proj.head_dim)).transpose(1, 2)
            value_states = _try_fused_sconv_norm(attn.v_proj, v_raw, None, pos_kwargs)
            if value_states is None:
                v_conv = attn.v_proj.sconv(v_raw, v_in, cache=None, conv_mask=None, cache_offset=0, **pos_kwargs)
                value_states = attn.v_proj.norm(v_conv.view(*input_shape, -1, attn.v_proj.head_dim)).transpose(1, 2)
        else:
            key_states = _project_kv_packed(attn.k_proj, k_in, "_packed_kv_cache", None, 0, pos_kwargs)
            value_states = _project_kv_packed(attn.v_proj, v_in, "_packed_kv_cache", None, 0, pos_kwargs)

        rpb = attn.relative_position_bias
        r_states = rpb.norm(r_raw.view(*input_shape, rpb.num_heads, -1), position_ids)
        sinks = sink_raw.transpose(1, 2).unsqueeze(-1)
        return gate_raw, query_states, key_states, value_states, r_states, sinks
    finally:
        attn.k_proj.sconv.document_positions = prev_k_pos
        attn.v_proj.sconv.document_positions = prev_v_pos
        for g, prev in zip(shared_gates, prev_shared, strict=True):
            g._shared_hidden_norm = prev


def _layer_post_attn_piece(
    self: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    gate_raw: torch.Tensor,
    attn_output: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    is_loop: bool,
    return_bs_next: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Piece B: SigmoidMul + O-LoRA + post-attn ShortConv + block-boundary/add_cast + MLP AttnRes + MLP MessageGate."""
    dtype = hidden_states.dtype
    hidden_size = hidden_states.shape[-1]
    input_shape = hidden_states.shape[:-1]
    prev_pos = getattr(self.post_attention_convolution, "document_positions", None)
    self.post_attention_convolution.document_positions = position_ids
    try:
        attn_flat = attn_output.reshape(*input_shape, -1).contiguous()
        if (
            supports_inkling2_norms_gates()
            and attn_flat.is_cuda
            and gate_raw.is_cuda
            and attn_flat.device == gate_raw.device
            and attn_flat.dtype in FUSED_NORM_GATE_DTYPES
            and gate_raw.dtype in FUSED_NORM_GATE_DTYPES
            and gate_raw.shape == attn_flat.shape
        ):
            gated = inkling2_sigmoid_mul(attn_flat, gate_raw)
        else:
            gated = (attn_flat.float() * torch.sigmoid(gate_raw.float())).to(attn_flat.dtype)
        o_out = self.self_attn.o_proj.linear(gated)
        if is_loop:
            post_conv = self.post_attention_convolution(
                o_out, cache=None, conv_mask=None, cache_offset=0, position_ids=position_ids
            )
        else:
            post_conv = self.post_attention_convolution(o_out, cache=None, conv_mask=None, position_ids=position_ids)

        if self.is_block_boundary:
            residual = post_conv
            hidden_for_mlp = post_conv
            bs_mlp = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        else:
            residual = hidden_for_mlp = inkling2_add_cast(hidden_states, post_conv, torch.float32)
            bs_mlp = block_states

        post_ln = self.post_attention_layernorm
        post_eps = _rms_eps(post_ln)
        if is_loop and messages is not None:
            mlp_h = inkling2_attention_residual(
                bs_mlp,
                hidden_for_mlp,
                self.mlp_input.query.view(1, hidden_size),
                float(self.mlp_input.norm.eps),
            ).squeeze(-2)
            self.mlp_message_gate._fused_out_norm = (post_ln.weight, post_eps, dtype)
            try:
                mlp_in = self.mlp_message_gate(mlp_h, messages[..., 3, :])
            finally:
                self.mlp_message_gate._fused_out_norm = None
        else:
            mlp_in = inkling2_attention_residual(
                bs_mlp,
                hidden_for_mlp,
                self.mlp_input.query.view(1, hidden_size),
                float(self.mlp_input.norm.eps),
                norm_weights=post_ln.weight.unsqueeze(0),
                norm_eps=post_eps,
                out_dtype=dtype,
            ).squeeze(-2)
        if return_bs_next:
            return mlp_in, residual, bs_mlp
        return mlp_in, residual
    finally:
        self.post_attention_convolution.document_positions = prev_pos


def _layer_post_mlp_piece(
    self: nn.Module,
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    is_loop: bool,
) -> torch.Tensor:
    """Piece C: post-MLP ShortConv + mixed-dtype residual add."""
    prev_pos = getattr(self.post_mlp_convolution, "document_positions", None)
    self.post_mlp_convolution.document_positions = position_ids
    try:
        if is_loop:
            post_mlp = self.post_mlp_convolution(
                mlp_out, cache=None, conv_mask=None, cache_offset=0, position_ids=position_ids
            )
        else:
            post_mlp = self.post_mlp_convolution(mlp_out, cache=None, conv_mask=None, position_ids=position_ids)
        return inkling2_add_cast(residual, post_mlp, out_dtype)
    finally:
        self.post_mlp_convolution.document_positions = prev_pos


def _build_inkling2_call_pieces(
    layer: nn.Module,
    obs: CallObservation,
) -> (
    tuple[
        Callable[..., tuple[torch.Tensor, ...]],
        tuple[nn.Parameter, ...],
        Callable[..., tuple[torch.Tensor, torch.Tensor]],
        tuple[nn.Parameter, ...],
        Callable[..., torch.Tensor],
        tuple[nn.Parameter, ...],
    ]
    | None
):
    """Build captured piece callables and verify 100% trainable-parameter coverage for one Inkling 2 invocation."""
    attn = layer.self_attn
    rpb = attn.relative_position_bias

    mods_a: list[nn.Module | None] = [
        layer.attention_input,
        attn.o_proj.gate_proj,
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.sink_proj,
        rpb.linear,
        rpb.norm,
    ]
    if obs.is_full:
        mods_a.extend([layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm])
    else:
        mods_a.append(layer.input_layernorm)
    if obs.is_loop and obs.has_messages:
        mods_a.extend([layer.q_message_gate, layer.k_message_gate, layer.v_message_gate])

    mods_b: list[nn.Module | None] = [
        attn.o_proj.linear,
        layer.post_attention_convolution,
        layer.mlp_input,
        layer.post_attention_layernorm,
    ]
    if obs.is_loop and obs.has_messages:
        mods_b.append(layer.mlp_message_gate)

    mods_c: list[nn.Module | None] = [layer.post_mlp_convolution]

    params_a = unique_trainable_params(mods_a)
    params_b = unique_trainable_params(mods_b)
    params_c = unique_trainable_params(mods_c)

    # Verify every trainable parameter on this layer belongs to Pieces A/B/C or Eager Seams 1/2 (fail-closed).
    covered_ids = {id(p) for p in (*params_a, *params_b, *params_c)}
    covered_ids.add(id(rpb.proj))
    if hasattr(layer, "mlp"):
        for p in layer.mlp.parameters():
            covered_ids.add(id(p))
    if obs.is_loop and not obs.has_messages:
        for mg_name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            mg = getattr(layer, mg_name, None)
            if mg is not None:
                for p in mg.parameters():
                    covered_ids.add(id(p))
    for p_name, p in layer.named_parameters():
        if p.requires_grad and id(p) not in covered_ids:
            logger.info(
                f"Inkling2StaticGraphRunner call_idx={obs.call_idx} skipped: uncovered trainable param '{p_name}'"
            )
            return None

    is_full = obs.is_full
    is_loop = obs.is_loop
    out_dtype = obs.x_dtype

    if obs.has_messages:

        def fn_a(h: torch.Tensor, bs: torch.Tensor, msg: torch.Tensor, pos: torch.Tensor):
            res = _layer_pre_attn_piece(layer, h, bs, msg, pos, is_full=is_full, is_loop=is_loop)
            if res is None:
                raise RuntimeError("Packed pre-attention piece became ineligible during CUDA graph capture.")
            return res

        def fn_b(
            h: torch.Tensor,
            bs: torch.Tensor,
            msg: torch.Tensor,
            gate: torch.Tensor,
            attn_out: torch.Tensor,
            pos: torch.Tensor,
        ):
            return _layer_post_attn_piece(layer, h, bs, msg, gate, attn_out, pos, is_loop=is_loop)

    else:

        def fn_a(h: torch.Tensor, bs: torch.Tensor, pos: torch.Tensor):
            res = _layer_pre_attn_piece(layer, h, bs, None, pos, is_full=is_full, is_loop=is_loop)
            if res is None:
                raise RuntimeError("Packed pre-attention piece became ineligible during CUDA graph capture.")
            return res

        def fn_b(h: torch.Tensor, bs: torch.Tensor, gate: torch.Tensor, attn_out: torch.Tensor, pos: torch.Tensor):
            return _layer_post_attn_piece(layer, h, bs, None, gate, attn_out, pos, is_loop=is_loop)

    def fn_c(res: torch.Tensor, mlp_out: torch.Tensor, pos: torch.Tensor):
        return _layer_post_mlp_piece(layer, res, mlp_out, pos, out_dtype=out_dtype, is_loop=is_loop)

    return fn_a, params_a, fn_b, params_b, fn_c, params_c


@dataclasses.dataclass(frozen=True)
class _BackboneStepOp:
    """One deterministic decoder-layer invocation inside an unrolled Inkling 2 / Inkling-2-Mini backbone schedule."""

    call_idx: int
    layer: nn.Module
    is_full: bool
    is_loop: bool
    has_messages: bool
    loop_layer_idx: int
    is_block_boundary: bool
    save_pre_loop_after: bool
    restart_loop_before: bool
    rel_extent: int
    k_blocks_in: int
    pre_k_blocks: int
    prev_k_blocks: int


_FULL_PLAIN_LAYER_CLASSES = (
    inkling2_modeling.Inkling2FullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
)
_SLIDING_PLAIN_LAYER_CLASSES = (
    inkling2_modeling.Inkling2SlidingDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer,
)


def _classify_inkling2_layer(layer: nn.Module) -> tuple[bool, bool] | None:
    """Return ``(is_full, is_loop)`` for supported Inkling 2 decoder layer classes, else ``None``."""
    if isinstance(layer, inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer):
        return True, True
    if isinstance(layer, inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer):
        return False, True
    if isinstance(layer, _FULL_PLAIN_LAYER_CLASSES):
        return True, False
    if isinstance(layer, _SLIDING_PLAIN_LAYER_CLASSES):
        return False, False
    return None


def _build_inkling2_backbone_schedule(
    backbone: nn.Module,
) -> tuple[tuple[_BackboneStepOp, ...], bool, int, int] | None:
    """Unroll ``Inkling2TextModel`` / ``Inkling2LoopTextModel`` into its exact deterministic call sequence, returning
    ``(ops, save_pre_loop_at_start, num_pre_loop_blocks, final_k_blocks)`` or ``None`` if unsupported."""
    layers = getattr(backbone, "layers", None)
    if not layers:
        return None
    if isinstance(backbone, inkling2_loop_modeling.Inkling2LoopTextModel):
        cfg = backbone.config
        loop_start = int(cfg.loop_layer_index_start)
        loop_end = int(cfg.loop_layer_index_end)
        loop_num_passes = int(cfg.loop_num_passes)
        if not (0 <= loop_start <= loop_end <= len(layers) and loop_num_passes >= 1):
            return None
        is_loop_model = True
    elif isinstance(backbone, inkling2_modeling.Inkling2TextModel):
        loop_start = len(layers)
        loop_end = len(layers)
        loop_num_passes = 1
        is_loop_model = False
    else:
        return None

    ops: list[_BackboneStepOp] = []
    k_bs = 0
    pre_k = 0
    save_pre_loop_at_start = is_loop_model and loop_start == 0 and loop_num_passes > 1

    def _emit(
        layer: nn.Module,
        *,
        has_messages: bool,
        loop_layer_idx: int,
        save_after: bool,
        restart_before: bool,
        prev_k: int,
    ) -> bool:
        nonlocal k_bs
        cls_flags = _classify_inkling2_layer(layer)
        if cls_flags is None:
            return False
        is_full, is_loop = cls_flags
        if has_messages and not is_loop:
            return False
        attn = getattr(layer, "self_attn", None)
        rpb = getattr(attn, "relative_position_bias", None)
        if attn is None or rpb is None:
            return False
        rel_extent = int(getattr(rpb, "rel_extent", 0))
        if not (1 <= rel_extent <= MAX_REL_EXTENT):
            return False
        is_boundary = bool(getattr(layer, "is_block_boundary", False))
        if k_bs + 1 > MAX_FUSED_RESIDUAL_BLOCKS or (is_boundary and k_bs + 2 > MAX_FUSED_RESIDUAL_BLOCKS):
            return False
        if has_messages and prev_k + 1 > MAX_FUSED_RESIDUAL_BLOCKS:
            return False
        ops.append(
            _BackboneStepOp(
                call_idx=len(ops),
                layer=layer,
                is_full=is_full,
                is_loop=is_loop,
                has_messages=has_messages,
                loop_layer_idx=loop_layer_idx,
                is_block_boundary=is_boundary,
                save_pre_loop_after=save_after,
                restart_loop_before=restart_before,
                rel_extent=rel_extent,
                k_blocks_in=k_bs,
                pre_k_blocks=pre_k,
                prev_k_blocks=prev_k,
            )
        )
        if is_boundary:
            k_bs += 1
        return True

    # Pre-loop layers (or all layers for non-loop Inkling2TextModel).
    for i, layer in enumerate(layers[:loop_start]):
        save_after = is_loop_model and (i == loop_start - 1) and loop_num_passes > 1
        if not _emit(
            layer,
            has_messages=False,
            loop_layer_idx=-1,
            save_after=save_after,
            restart_before=False,
            prev_k=0,
        ):
            return None
    pre_k = k_bs

    if is_loop_model:
        # Pass 1 over looped layers (no messages yet).
        for loop_layer_idx, layer in enumerate(layers[loop_start:loop_end]):
            if not _emit(
                layer,
                has_messages=False,
                loop_layer_idx=loop_layer_idx,
                save_after=False,
                restart_before=False,
                prev_k=0,
            ):
                return None
        # Passes 2..N restart from pre-loop state and receive messages from the previous pass.
        for _pass_idx in range(1, loop_num_passes):
            prev_k = max(0, k_bs - (pre_k + 1))
            k_bs = pre_k
            for loop_layer_idx, layer in enumerate(layers[loop_start:loop_end]):
                if not _emit(
                    layer,
                    has_messages=True,
                    loop_layer_idx=loop_layer_idx,
                    save_after=False,
                    restart_before=(loop_layer_idx == 0),
                    prev_k=prev_k,
                ):
                    return None
        # Post-loop layers.
        for layer in layers[loop_end:]:
            if not _emit(
                layer,
                has_messages=False,
                loop_layer_idx=-1,
                save_after=False,
                restart_before=False,
                prev_k=0,
            ):
                return None

    if k_bs + 1 > MAX_FUSED_RESIDUAL_BLOCKS:
        return None
    return tuple(ops), save_pre_loop_at_start, pre_k, k_bs


def _monolithic_sonic_moe_ineligibility_reason(
    mlp: nn.Module, x_dtype: torch.dtype, device: torch.device
) -> str | None:
    """Return ``None`` iff ``mlp`` runs strictly through single-GPU static-shape SonicMoE with warmed kernels and
    materialized router load counters, otherwise a concise diagnostic reason."""
    if not inkling2_sonic_moe_enabled():
        return "HALO_INKLING2_SONIC_MOE=0"
    if not supports_inkling2_sonic_moe():
        return "supports_inkling2_sonic_moe=False"
    if x_dtype not in SONIC_MOE_DTYPES:
        return f"unsupported SonicMoE dtype {x_dtype}"
    if not hasattr(mlp, "dispatcher"):
        return f"non-EP mlp ({type(mlp).__name__})"
    if getattr(mlp, "ep_size", 0) != 1:
        return f"ep_size={getattr(mlp, 'ep_size', 0)} != 1"
    if not getattr(mlp, "_use_grouped_mm", False):
        return "_use_grouped_mm=False"
    if getattr(mlp, "_lowp", None) is not None:
        return f"_lowp={getattr(mlp, '_lowp', None)!r}"
    if getattr(mlp, "_expert_lora_attrs", None):
        return "expert LoRA active"
    if getattr(mlp, "expert_tp_size", 0) != 1:
        return f"expert_tp_size={getattr(mlp, 'expert_tp_size', 0)} != 1"
    if getattr(mlp, "_capture_routing", False):
        return "_capture_routing=True"
    if getattr(mlp, "fp32_experts", False):
        return "fp32_experts=True"
    if getattr(mlp, "gate_up_proj_bias", None) is not None or getattr(mlp, "down_proj_bias", None) is not None:
        return "expert bias present"
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x_dtype:
        return f"autocast dtype {torch.get_autocast_dtype('cuda')} != {x_dtype}"
    if _has_hooks(mlp) or "forward" in mlp.__dict__:
        return "mlp hook or forward override"
    if not bool(getattr(mlp, "_expert_kernels_warmed", False)):
        return "_expert_kernels_warmed=False"
    if getattr(mlp, "balancing_biases", None) is not None and not isinstance(
        getattr(mlp, "expert_load_counter", None), torch.Tensor
    ):
        return "expert_load_counter not materialized"
    shared_attr = getattr(mlp, "_shared_expert_attr", None)
    if shared_attr and getattr(mlp, shared_attr, None) is not None:
        return f"shared expert {shared_attr} present"
    gate = getattr(mlp, "gate", None)
    act_fn = getattr(mlp, "act_fn", None)
    if gate is None or act_fn is None or _has_hooks(gate) or _has_hooks(act_fn):
        return "mlp gate/act_fn missing or hooked"
    gate_softcap = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
    up_softcap = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
    if gate_softcap is None or up_softcap is None or gate_softcap <= 0 or up_softcap <= 0:
        return "missing positive SwiGLU softcap"
    if bool(getattr(mlp, "has_frozen_banks", False)):
        return None
    w1_param = getattr(mlp, "gate_up_proj", None)
    w2_param = getattr(mlp, "down_proj", None)
    if not (
        isinstance(w1_param, torch.Tensor)
        and isinstance(w2_param, torch.Tensor)
        and w1_param.is_cuda
        and w2_param.is_cuda
        and w1_param.device == device
        and w2_param.device == device
        and w1_param.dtype in _FAST_LORA_DTYPES
        and w2_param.dtype in _FAST_LORA_DTYPES
        and not hasattr(w1_param, "to_local")
        and not hasattr(w2_param, "to_local")
    ):
        return "expert weights non-CUDA/unsupported dtype/DTensor"
    return None


def _is_monolithic_sonic_moe_eligible(mlp: nn.Module, x_dtype: torch.dtype, device: torch.device) -> bool:
    return _monolithic_sonic_moe_ineligibility_reason(mlp, x_dtype, device) is None


def _check_monolithic_backbone_with_reason(
    backbone: nn.Module,
    x_dtype: torch.dtype,
    device: torch.device,
    *,
    allow_cpu_for_test: bool = False,
) -> tuple[tuple[tuple[_BackboneStepOp, ...], bool, int, int] | None, str]:
    """Validate full-backbone monolithic / full-seam-chained capture eligibility, returning ``(schedule, '')`` or
    ``(None, exact_reason)`` for clear rank-0 diagnostics."""
    sched = _build_inkling2_backbone_schedule(backbone)
    if sched is None:
        return None, f"unsupported backbone schedule ({type(backbone).__name__})"
    ops, save_pre_loop_at_start, num_pre_loop_blocks, final_k_blocks = sched
    is_cuda = device.type == "cuda"
    if not is_cuda and not allow_cpu_for_test:
        return None, f"non-CUDA device ({device})"
    if is_cuda and not (
        supports_inkling2_relative_attn()
        and supports_inkling2_short_conv()
        and supports_inkling2_residual()
        and supports_inkling2_norms_gates()
        and x_dtype in FUSED_RESIDUAL_DTYPES
        and x_dtype in FUSED_NORM_GATE_DTYPES
    ):
        return None, f"fused Inkling2 kernels unavailable for {x_dtype}"

    final_input = getattr(backbone, "final_input", None)
    final_norm = getattr(backbone, "norm", None)
    if final_input is None or final_norm is None or _has_hooks(final_input) or _has_hooks(final_norm):
        return None, "final_input or norm missing/hooked"
    if is_cuda and not (
        _is_fusable_residual(final_input, device, num_queries=1) and _is_fusable_rms_norm(final_norm, device)
    ):
        return None, "final_input or norm not fusable on CUDA"

    needs_messages = any(op.has_messages for op in ops)
    if needs_messages:
        msg_in = getattr(backbone, "message_input", None)
        if msg_in is None or _has_hooks(msg_in):
            return None, "message_input missing/hooked"
        if is_cuda:
            msg_norm = getattr(msg_in, "norm", None)
            msg_q = getattr(msg_in, "query", None)
            if not (
                isinstance(msg_q, torch.Tensor)
                and msg_q.is_cuda
                and msg_q.device == device
                and msg_q.dtype in FUSED_RESIDUAL_DTYPES
                and not hasattr(msg_q, "to_local")
                and msg_norm is not None
                and getattr(msg_norm, "weight", None) is None
                and hasattr(msg_norm, "eps")
                and not _has_hooks(msg_norm)
            ):
                return None, "message_input not fusable on CUDA"

    checked_layers: set[int] = set()
    for op in ops:
        layer = op.layer
        lid = id(layer)
        is_full = op.is_full
        if lid not in checked_layers:
            checked_layers.add(lid)
            attn = layer.self_attn
            rpb = attn.relative_position_bias
            if (
                not isinstance(attn, _ATTENTION_CLASSES)
                or _has_hooks(layer)
                or _has_hooks(attn)
                or _has_hooks(layer.post_attention_convolution)
                or _has_hooks(layer.post_mlp_convolution)
                or (attn.training and attn.attention_dropout)
                or rpb.proj.shape != (REL_BIAS_DIM, rpb.rel_extent)
            ):
                return None, f"call[{op.call_idx}] attention/conv hooked or unsupported rpb shape"
            for sub in (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.o_proj,
                attn.relative_position_bias,
                attn.sink_proj,
                attn.o_proj.gate_proj,
            ):
                if _has_hooks(sub) or "forward" in sub.__dict__:
                    return None, f"call[{op.call_idx}] attention submodule hooked or forward overridden"
            if is_cuda:
                if attn.config._attn_implementation != INKLING2_RELATIVE_FLEX:
                    return None, f"call[{op.call_idx}] attn_impl={attn.config._attn_implementation!r}"
                if (
                    not rpb.proj.is_cuda
                    or rpb.proj.device != device
                    or rpb.proj.dtype not in FUSED_REL_ATTN_DTYPES
                    or hasattr(rpb.proj, "to_local")
                ):
                    return None, f"call[{op.call_idx}] rpb.proj ineligible ({rpb.proj.device}, {rpb.proj.dtype})"
                if not _is_fusable_residual(layer.attention_input, device, num_queries=3 if is_full else 1):
                    return None, f"call[{op.call_idx}] attention_input not fusable"
                if not _is_fusable_residual(layer.mlp_input, device, num_queries=1):
                    return None, f"call[{op.call_idx}] mlp_input not fusable"
                if not _is_fusable_rms_norm(layer.post_attention_layernorm, device):
                    return None, f"call[{op.call_idx}] post_attention_layernorm not fusable"
                if is_full:
                    if not (
                        _is_fusable_rms_norm(layer.q_input_layernorm, device)
                        and _is_fusable_rms_norm(layer.k_input_layernorm, device)
                        and _is_fusable_rms_norm(layer.v_input_layernorm, device)
                    ):
                        return None, f"call[{op.call_idx}] q/k/v_input_layernorm not fusable"
                elif not _is_fusable_rms_norm(layer.input_layernorm, device):
                    return None, f"call[{op.call_idx}] input_layernorm not fusable"
                mlp_reason = _monolithic_sonic_moe_ineligibility_reason(layer.mlp, x_dtype, device)
                if mlp_reason is not None:
                    return None, f"call[{op.call_idx}] mlp ineligible: {mlp_reason}"
        if (
            op.has_messages
            and is_cuda
            and not (
                _is_fusable_message_gate(layer.q_message_gate, device)
                and _is_fusable_message_gate(layer.k_message_gate, device)
                and _is_fusable_message_gate(layer.v_message_gate, device)
                and _is_fusable_message_gate(layer.mlp_message_gate, device)
            )
        ):
            return None, f"call[{op.call_idx}] message_gate not fusable"

    return (ops, save_pre_loop_at_start, num_pre_loop_blocks, final_k_blocks), ""


def _can_run_monolithic_backbone(
    backbone: nn.Module,
    x_dtype: torch.dtype,
    device: torch.device,
    *,
    allow_cpu_for_test: bool = False,
) -> tuple[tuple[_BackboneStepOp, ...], bool, int, int] | None:
    sched, _ = _check_monolithic_backbone_with_reason(backbone, x_dtype, device, allow_cpu_for_test=allow_cpu_for_test)
    return sched


def _plan_inkling2_monolithic_meta(
    backbone: nn.Module,
    seq_len: int,
    x_dtype: torch.dtype,
    device: torch.device,
    *,
    allow_cpu_for_test: bool = False,
) -> tuple[int, int, int] | tuple[None, str]:
    """Return ``(num_calls, max_compressible_sliding_calls, num_full_attn_seams)`` for VRAM headroom solving, or
    ``(None, exact_reason)`` when ineligible."""
    sched, reason = _check_monolithic_backbone_with_reason(
        backbone, x_dtype, device, allow_cpu_for_test=allow_cpu_for_test
    )
    if sched is None:
        return None, reason
    ops, _, _, _ = sched
    n_seams = sum(1 for op in ops if op.is_full and seq_len > op.rel_extent)
    max_compressible = sum(1 for op in ops if not op.is_full)
    return len(ops), max_compressible, n_seams


def _build_inkling2_monolithic_plan(
    backbone: nn.Module,
    sig: MonolithicBackboneSignature,
    shared_pos_ids: torch.Tensor,
    n_compress: int,
    *,
    allow_cpu_for_test: bool = False,
) -> MonolithicBuildPlan | None:
    """Construct the exact monolithic (1 segment, 0 seams) or full-seam-chained (``F + 1`` segments, ``F`` seams)
    CUDA Graph plan with zero-copy carry links, optional In-Graph Selective Pool Compression on the cheapest sliding
    calls, and fail-closed 100% trainable-parameter coverage verification."""
    sched = _can_run_monolithic_backbone(backbone, sig.x_dtype, sig.device, allow_cpu_for_test=allow_cpu_for_test)
    if sched is None:
        return None
    ops, save_pre_loop_at_start, num_pre_loop_blocks, _final_k_blocks = sched
    seam_indices = tuple(i for i, op in enumerate(ops) if op.is_full and sig.seq_len > op.rel_extent)
    n_seams = len(seam_indices)

    # Choose the cheapest non-seam sliding calls (non-message calls first) for optional in-graph pool compression.
    sliding_candidates = sorted(
        (op.call_idx for op in ops if not op.is_full),
        key=lambda idx: (int(ops[idx].has_messages), idx),
    )
    compress_calls = tuple(sorted(sliding_candidates[: max(0, int(n_compress))]))
    compress_set = frozenset(compress_calls)

    # Exact liveness flags at every full-attention seam: zero dead carries, zero missing carries.
    seam_flags: list[tuple[bool, bool, bool]] = []
    for p in seam_indices:
        op_p = ops[p]
        has_msg = op_p.has_messages
        pre_already_saved = save_pre_loop_at_start or any(ops[j].save_pre_loop_after for j in range(p))
        will_restart_after = any(ops[j].restart_loop_before for j in range(p + 1, len(ops)))
        need_pre = pre_already_saved and will_restart_after
        need_prev = False
        if op_p.has_messages:
            for j in range(p + 1, len(ops)):
                if ops[j].restart_loop_before or not ops[j].has_messages:
                    break
                need_prev = True
                break
        seam_flags.append((has_msg, need_pre, need_prev))

    ckpt_fn = scoped_checkpoint_func(functools.partial(torch_checkpoint.checkpoint, use_reentrant=False))
    out_dtype = sig.x_dtype
    hidden_size = sig.hidden_size
    device = sig.device
    use_fused_final = (
        device.type == "cuda"
        and _is_fusable_residual(backbone.final_input, device, num_queries=1)
        and _is_fusable_rms_norm(backbone.norm, device)
    )

    def _run_non_seam_op(
        op: _BackboneStepOp,
        h_in: torch.Tensor,
        bs_in: torch.Tensor,
        msg_in: torch.Tensor | None,
        pos: torch.Tensor,
        *,
        need_bs_next: bool,
    ):
        pre = _layer_pre_attn_piece(
            op.layer, h_in, bs_in, msg_in, pos, is_full=op.is_full, is_loop=op.is_loop, allow_unpacked=True
        )
        if pre is None:
            raise RuntimeError("Pre-attention piece became ineligible during monolithic CUDA graph capture.")
        gate_raw, q_s, k_s, v_s, r_s, sinks = pre
        attn = op.layer.self_attn
        attn_out = inkling2_relative_attention(
            q_s,
            k_s,
            v_s,
            r_s,
            attn.relative_position_bias.proj,
            sinks,
            attn.scaling,
            position_ids=pos,
            attention_mask=None,
            sliding_window=attn.sliding_window,
        )
        if need_bs_next:
            mlp_in, residual, bs_next = _layer_post_attn_piece(
                op.layer,
                h_in,
                bs_in,
                msg_in,
                gate_raw,
                attn_out,
                pos,
                is_loop=op.is_loop,
                return_bs_next=True,
            )
            mlp_out = _run_layer_mlp(op.layer, mlp_in)
            new_h = _layer_post_mlp_piece(op.layer, residual, mlp_out, pos, out_dtype=out_dtype, is_loop=op.is_loop)
            return new_h, bs_next
        mlp_in, residual = _layer_post_attn_piece(
            op.layer, h_in, bs_in, msg_in, gate_raw, attn_out, pos, is_loop=op.is_loop, return_bs_next=False
        )
        mlp_out = _run_layer_mlp(op.layer, mlp_in)
        return _layer_post_mlp_piece(op.layer, residual, mlp_out, pos, out_dtype=out_dtype, is_loop=op.is_loop)

    def _pre_attn_mods(op: _BackboneStepOp) -> list[nn.Module | None]:
        layer = op.layer
        attn = layer.self_attn
        rpb = attn.relative_position_bias
        mods: list[nn.Module | None] = [
            layer.attention_input,
            attn.o_proj.gate_proj,
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.sink_proj,
            rpb.linear,
            rpb.norm,
        ]
        if op.is_full:
            mods.extend([layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm])
        else:
            mods.append(layer.input_layernorm)
        if op.is_loop and op.has_messages:
            mods.extend([layer.q_message_gate, layer.k_message_gate, layer.v_message_gate])
        return mods

    def _post_attn_mods(op: _BackboneStepOp) -> list[nn.Module | None]:
        layer = op.layer
        mods: list[nn.Module | None] = [
            layer.self_attn.o_proj.linear,
            layer.post_attention_convolution,
            layer.mlp_input,
            layer.post_attention_layernorm,
            layer.mlp,
            layer.post_mlp_convolution,
        ]
        if op.is_loop and op.has_messages:
            mods.append(layer.mlp_message_gate)
        return mods

    specs: list[
        tuple[
            Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
            tuple[torch.Tensor, ...],
            tuple[nn.Parameter, ...],
            bool,
        ]
    ] = []
    fwd_input_links: dict[int, tuple[tuple[int, int, int], ...]] = {}
    seam_runners: list[Callable[[torch.Tensor], Callable[..., torch.Tensor]]] = []
    seam_carry_counts: list[int] = []
    all_covered_ids: set[int] = set()
    any_upstream_grad = sig.x_requires_grad

    for seg_idx in range(n_seams + 1):
        start_seam_pos = seam_indices[seg_idx - 1] if seg_idx > 0 else None
        end_seam_pos = seam_indices[seg_idx] if seg_idx < n_seams else None
        start_flags = seam_flags[seg_idx - 1] if seg_idx > 0 else (False, False, False)
        end_flags = seam_flags[seg_idx] if seg_idx < n_seams else (False, False, False)

        mid_lo = 0 if start_seam_pos is None else start_seam_pos + 1
        mid_hi = len(ops) if end_seam_pos is None else end_seam_pos
        mid_ops = ops[mid_lo:mid_hi]
        start_op = ops[start_seam_pos] if start_seam_pos is not None else None
        end_op = ops[end_seam_pos] if end_seam_pos is not None else None
        is_last = end_op is None

        seg_mods: list[nn.Module | None] = []
        if start_op is not None:
            seg_mods.extend(_post_attn_mods(start_op))
        for op in mid_ops:
            if op.has_messages:
                seg_mods.append(backbone.message_input)
            seg_mods.append(op.layer)
        if end_op is not None:
            if end_op.has_messages:
                seg_mods.append(backbone.message_input)
            seg_mods.extend(_pre_attn_mods(end_op))
        if is_last:
            seg_mods.extend([backbone.final_input, backbone.norm])

        seg_params = unique_trainable_params(seg_mods)
        for p in seg_params:
            all_covered_ids.add(id(p))

        # Build base dummy user inputs for this segment (carry inputs on seg_idx > 0 are zero-copy linked to seg_idx - 1).
        if seg_idx == 0:
            x_dummy = torch.zeros(
                (sig.batch_size, sig.seq_len, hidden_size),
                device=device,
                dtype=out_dtype,
                requires_grad=sig.x_requires_grad,
            )
            base_inputs: tuple[torch.Tensor, ...] = (x_dummy, shared_pos_ids)
        else:
            assert start_op is not None
            s_has_msg, s_need_pre, s_need_prev = start_flags
            attn_s = start_op.layer.self_attn
            gate_mod = attn_s.o_proj.gate_proj
            gate_base = gate_mod.get_base_layer() if hasattr(gate_mod, "get_base_layer") else gate_mod
            gate_width = int(gate_base.out_features)
            head_dim = int(attn_s.q_proj.head_dim)
            if gate_width % head_dim != 0:
                return None
            num_heads = gate_width // head_dim
            seam_proj = attn_s.relative_position_bias.proj
            attn_out_req = any_upstream_grad or bool(seam_proj.requires_grad)

            carry_dummies: list[torch.Tensor] = [
                torch.zeros(
                    (sig.batch_size, sig.seq_len, gate_width),
                    device=device,
                    dtype=out_dtype,
                    requires_grad=any_upstream_grad,
                ),
                torch.zeros(
                    (sig.batch_size, sig.seq_len, hidden_size),
                    device=device,
                    dtype=out_dtype,
                    requires_grad=any_upstream_grad,
                ),
                torch.zeros(
                    (sig.batch_size, sig.seq_len, start_op.k_blocks_in, hidden_size),
                    device=device,
                    dtype=out_dtype,
                    requires_grad=(any_upstream_grad and start_op.k_blocks_in > 0),
                ),
            ]
            if s_has_msg:
                carry_dummies.append(
                    torch.zeros(
                        (sig.batch_size, sig.seq_len, 4, hidden_size),
                        device=device,
                        dtype=torch.float32,
                        requires_grad=any_upstream_grad,
                    )
                )
            if s_need_pre:
                carry_dummies.append(
                    torch.zeros(
                        (sig.batch_size, sig.seq_len, hidden_size),
                        device=device,
                        dtype=out_dtype,
                        requires_grad=any_upstream_grad,
                    )
                )
                carry_dummies.append(
                    torch.zeros(
                        (sig.batch_size, sig.seq_len, start_op.pre_k_blocks, hidden_size),
                        device=device,
                        dtype=out_dtype,
                        requires_grad=(any_upstream_grad and start_op.pre_k_blocks > 0),
                    )
                )
            if s_need_prev:
                carry_dummies.append(
                    torch.zeros(
                        (sig.batch_size, sig.seq_len, start_op.prev_k_blocks, hidden_size),
                        device=device,
                        dtype=out_dtype,
                        requires_grad=(any_upstream_grad and start_op.prev_k_blocks > 0),
                    )
                )
                carry_dummies.append(
                    torch.zeros(
                        (sig.batch_size, sig.seq_len, hidden_size),
                        device=device,
                        dtype=out_dtype,
                        requires_grad=any_upstream_grad,
                    )
                )
            attn_out_dummy = torch.zeros(
                (sig.batch_size, sig.seq_len, num_heads, head_dim),
                device=device,
                dtype=out_dtype,
                requires_grad=attn_out_req,
            )
            base_inputs = (attn_out_dummy, *carry_dummies, shared_pos_ids)
            n_carry_in = len(carry_dummies)
            fwd_input_links[seg_idx] = tuple((1 + c_i, seg_idx - 1, 5 + c_i) for c_i in range(n_carry_in))

        if seg_params:
            any_upstream_grad = True
        if end_op is not None:
            end_attn = end_op.layer.self_attn
            end_proj = end_attn.relative_position_bias.proj
            all_covered_ids.add(id(end_proj))
            if end_proj.requires_grad:
                any_upstream_grad = True

            def _make_seam_runner(
                _proj: torch.Tensor = end_proj,
                _scaling: float = float(end_attn.scaling),
            ) -> Callable[[torch.Tensor], Callable[..., torch.Tensor]]:
                graph = Inkling2SeamGraph("full attention")
                params = (_proj,) if _proj.requires_grad else ()

                def _prepare(live_pos: torch.Tensor) -> Callable[..., torch.Tensor]:
                    prepared = (
                        prepare_inkling2_full_attention_graph(
                            live_pos, _proj, _scaling, seq_len=sig.seq_len, dtype=out_dtype
                        )
                        if live_pos.is_cuda
                        and sig.seq_len <= INKLING2_SEAM_MAX_TOKENS
                        and inkling2_full_attention_graphs_enabled()
                        else None
                    )

                    def _seam(q_s, k_s, v_s, r_s, sinks) -> torch.Tensor:
                        if (
                            prepared is not None
                            and q_s.dtype == out_dtype
                            and is_supported_relative_attn_call(q_s, k_s, v_s, r_s, _proj, sinks)
                        ):
                            signature, metadata, graph_fn = prepared
                            args = (q_s, k_s, v_s, r_s, sinks)
                            captured = graph.try_run(signature, graph_fn, args + metadata, params, linked=len(args))
                            if isinstance(captured, torch.Tensor):
                                return captured
                        return inkling2_relative_attention(
                            q_s, k_s, v_s, r_s, _proj, sinks, _scaling, position_ids=live_pos
                        )

                    return _seam

                return _prepare

            seam_runners.append(_make_seam_runner())
            e_has_msg, e_need_pre, e_need_prev = end_flags
            seam_carry_counts.append(3 + int(e_has_msg) + 2 * int(e_need_pre) + 2 * int(e_need_prev))

        def _make_seg_fn(
            _seg_idx: int = seg_idx,
            _start_op: _BackboneStepOp | None = start_op,
            _mid_ops: tuple[_BackboneStepOp, ...] = mid_ops,
            _end_op: _BackboneStepOp | None = end_op,
            _start_flags: tuple[bool, bool, bool] = start_flags,
            _end_flags: tuple[bool, bool, bool] = end_flags,
            _is_last: bool = is_last,
        ) -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]:
            s_has_msg, s_need_pre, s_need_prev = _start_flags
            e_has_msg, e_need_pre, e_need_prev = _end_flags

            @inkling2_attention_residual_history_scope(enabled=device.type == "cuda" and not compress_calls)
            def _fn(*seg_args: torch.Tensor):
                pos = seg_args[-1]
                pre_h: torch.Tensor | None = None
                pre_bs: torch.Tensor | None = None
                prev_bs: torch.Tensor | None = None
                prev_h: torch.Tensor | None = None

                if _seg_idx == 0:
                    h = seg_args[0]
                    bs = h.new_zeros(*h.shape[:-1], 0, h.shape[-1])
                    if save_pre_loop_at_start:
                        pre_h, pre_bs = h, bs
                else:
                    assert _start_op is not None
                    attn_out = seg_args[0]
                    gate_raw = seg_args[1]
                    h = seg_args[2]
                    bs = seg_args[3]
                    cursor = 4
                    msg_s: torch.Tensor | None = None
                    if s_has_msg:
                        msg_s = seg_args[cursor]
                        cursor += 1
                    if s_need_pre:
                        pre_h = seg_args[cursor]
                        pre_bs = seg_args[cursor + 1]
                        cursor += 2
                    if s_need_prev:
                        prev_bs = seg_args[cursor]
                        prev_h = seg_args[cursor + 1]
                        cursor += 2
                    mlp_in, residual, bs_next = _layer_post_attn_piece(
                        _start_op.layer,
                        h,
                        bs,
                        msg_s,
                        gate_raw,
                        attn_out,
                        pos,
                        is_loop=_start_op.is_loop,
                        return_bs_next=True,
                    )
                    mlp_out = _run_layer_mlp(_start_op.layer, mlp_in)
                    h = _layer_post_mlp_piece(
                        _start_op.layer, residual, mlp_out, pos, out_dtype=out_dtype, is_loop=_start_op.is_loop
                    )
                    bs = bs_next
                    if _start_op.save_pre_loop_after:
                        pre_h, pre_bs = h, bs

                for op in _mid_ops:
                    if op.restart_loop_before:
                        assert pre_h is not None and pre_bs is not None
                        prev_bs = bs[..., num_pre_loop_blocks + 1 :, :]
                        prev_h = h
                        h, bs = pre_h, pre_bs
                    msg: torch.Tensor | None = None
                    if op.has_messages:
                        assert prev_bs is not None and prev_h is not None
                        msg = backbone.message_input(prev_bs, prev_h, op.loop_layer_idx)
                    if op.call_idx in compress_set:
                        if msg is not None:
                            new_h = ckpt_fn(
                                lambda h_t, bs_t, msg_t, _op=op, _pos=pos: _run_non_seam_op(
                                    _op, h_t, bs_t, msg_t, _pos, need_bs_next=False
                                ),
                                h,
                                bs,
                                msg,
                            )
                        else:
                            new_h = ckpt_fn(
                                lambda h_t, bs_t, _op=op, _pos=pos: _run_non_seam_op(
                                    _op, h_t, bs_t, None, _pos, need_bs_next=False
                                ),
                                h,
                                bs,
                            )
                        if op.is_block_boundary:
                            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                        h = new_h
                    else:
                        h, bs = _run_non_seam_op(op, h, bs, msg, pos, need_bs_next=True)
                    if op.save_pre_loop_after:
                        pre_h, pre_bs = h, bs

                if _end_op is not None:
                    if _end_op.restart_loop_before:
                        assert pre_h is not None and pre_bs is not None
                        prev_bs = bs[..., num_pre_loop_blocks + 1 :, :]
                        prev_h = h
                        h, bs = pre_h, pre_bs
                    msg_e: torch.Tensor | None = None
                    if _end_op.has_messages:
                        assert prev_bs is not None and prev_h is not None
                        msg_e = backbone.message_input(prev_bs, prev_h, _end_op.loop_layer_idx)
                    pre_e = _layer_pre_attn_piece(
                        _end_op.layer,
                        h,
                        bs,
                        msg_e,
                        pos,
                        is_full=_end_op.is_full,
                        is_loop=_end_op.is_loop,
                        allow_unpacked=True,
                    )
                    if pre_e is None:
                        raise RuntimeError("Pre-attention piece became ineligible at monolithic seam.")
                    gate_e, q_e, k_e, v_e, r_e, sinks_e = pre_e
                    outs: list[torch.Tensor] = [q_e, k_e, v_e, r_e, sinks_e, gate_e, h, bs]
                    if e_has_msg:
                        assert msg_e is not None
                        outs.append(msg_e)
                    if e_need_pre:
                        assert pre_h is not None and pre_bs is not None
                        outs.extend([pre_h, pre_bs])
                    if e_need_prev:
                        assert prev_bs is not None and prev_h is not None
                        outs.extend([prev_bs, prev_h])
                    return tuple(outs)

                assert _is_last
                if use_fused_final:
                    return inkling2_attention_residual(
                        bs,
                        h,
                        backbone.final_input.query.view(1, hidden_size),
                        float(backbone.final_input.norm.eps),
                        norm_weights=backbone.norm.weight.unsqueeze(0),
                        norm_eps=_rms_eps(backbone.norm),
                        out_dtype=out_dtype,
                    ).squeeze(-2)
                final_h = backbone.final_input(bs, h)[0]
                return backbone.norm(final_h).to(out_dtype)

            return _fn

        specs.append((_make_seg_fn(), base_inputs, seg_params, is_last))

    # Fail-closed 100% trainable-parameter coverage check across layers, message_input, final_input, and norm.
    has_any_messages = any(op.has_messages for op in ops)
    check_roots: list[tuple[str, nn.Module]] = [(f"layers[{i}]", lyr) for i, lyr in enumerate(backbone.layers)]
    if has_any_messages and getattr(backbone, "message_input", None) is not None:
        check_roots.append(("message_input", backbone.message_input))
    check_roots.append(("final_input", backbone.final_input))
    check_roots.append(("norm", backbone.norm))
    if not has_any_messages:
        for lyr in backbone.layers:
            for mg_name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mg = getattr(lyr, mg_name, None)
                if mg is not None:
                    for p in mg.parameters():
                        all_covered_ids.add(id(p))
    for root_name, root_mod in check_roots:
        for p_name, p in root_mod.named_parameters():
            if p.requires_grad and id(p) not in all_covered_ids:
                logger.info(
                    f"Inkling2MonolithicBackboneRunner skipped: uncovered trainable param '{root_name}.{p_name}'"
                )
                return None

    return MonolithicBuildPlan(
        specs=tuple(specs),
        fwd_input_links=fwd_input_links,
        seam_runners=tuple(seam_runners),
        seam_carry_counts=tuple(seam_carry_counts),
        num_calls=len(ops),
        compressed_calls=compress_calls,
        extra_bytes=0,
    )


def _run_fused_decoder_layer(
    self: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache,
    cache_offset: int,
    kwargs: dict,
    *,
    is_full: bool,
    is_loop: bool,
) -> torch.Tensor:
    """Uncached CUDA fast path for Inkling 2 decoder layers: fuses AttnRes + Gemma-mode RMSNorm + cast directly to the
    run dtype (and MessageGate mix + RMSNorm + cast on looped passes), passes one shared bf16 ``q_in`` on pass-1
    sliding loop layers so ``_batched_attention_lora_forward`` batches all 4 ``q/k/v/r`` LoRA_A GEMMs, fuses the
    mixed-dtype post-attention and post-MLP residual additions, and dispatches through piecewise static CUDA Graphs
    when active."""
    runner = active_inkling2_graph_runner()
    if runner is not None and not in_backward_pass():
        call_idx = runner.next_call_idx()
        ineligible_reason = _piecewise_ineligibility_reason(
            self, attention_mask, relative_distance, conv_mask, cache, cache_offset, kwargs
        )
        if ineligible_reason is None:
            position_ids = kwargs["position_ids"]
            attn = self.self_attn
            rpb = attn.relative_position_bias
            if runner.is_replaying and runner.can_replay_call(
                call_idx,
                self,
                is_full=is_full,
                is_loop=is_loop,
                hidden_states=hidden_states,
                block_states=block_states,
                messages=messages,
                position_ids=position_ids,
            ):
                gate_raw, q_s, k_s, v_s, r_s, sinks = runner.replay_piece_a(
                    call_idx, hidden_states, block_states, messages, position_ids
                )
                attn_out = inkling2_relative_attention(
                    q_s,
                    k_s,
                    v_s,
                    r_s,
                    rpb.proj,
                    sinks,
                    attn.scaling,
                    position_ids=position_ids,
                    attention_mask=None,
                    sliding_window=attn.sliding_window,
                )
                if runner.can_replay_piece_b(call_idx, gate_raw, attn_out):
                    mlp_in, residual = runner.replay_piece_b(
                        call_idx, hidden_states, block_states, messages, gate_raw, attn_out, position_ids
                    )
                else:
                    mlp_in, residual = _layer_post_attn_piece(
                        self, hidden_states, block_states, messages, gate_raw, attn_out, position_ids, is_loop=is_loop
                    )
                mlp_out = _run_layer_mlp(self, mlp_in)
                if runner.can_replay_piece_c(call_idx, residual, mlp_out):
                    return runner.replay_piece_c(call_idx, residual, mlp_out, position_ids)
                return _layer_post_mlp_piece(
                    self, residual, mlp_out, position_ids, out_dtype=hidden_states.dtype, is_loop=is_loop
                )
            if runner.is_observing:
                pre = _layer_pre_attn_piece(
                    self, hidden_states, block_states, messages, position_ids, is_full=is_full, is_loop=is_loop
                )
                if pre is not None and is_supported_relative_attn_call(
                    pre[1], pre[2], pre[3], pre[4], rpb.proj, pre[5]
                ):
                    gate_raw, q_s, k_s, v_s, r_s, sinks = pre
                    attn_out = inkling2_relative_attention(
                        q_s,
                        k_s,
                        v_s,
                        r_s,
                        rpb.proj,
                        sinks,
                        attn.scaling,
                        position_ids=position_ids,
                        attention_mask=None,
                        sliding_window=attn.sliding_window,
                    )
                    mlp_in, residual = _layer_post_attn_piece(
                        self, hidden_states, block_states, messages, gate_raw, attn_out, position_ids, is_loop=is_loop
                    )
                    mlp_out = _run_layer_mlp(self, mlp_in)
                    next_hidden = _layer_post_mlp_piece(
                        self, residual, mlp_out, position_ids, out_dtype=hidden_states.dtype, is_loop=is_loop
                    )
                    runner.record_call_observation(
                        call_idx,
                        self,
                        is_full=is_full,
                        is_loop=is_loop,
                        hidden_states=hidden_states,
                        block_states=block_states,
                        messages=messages,
                        gate_raw=gate_raw,
                        attn_out=attn_out,
                        residual=residual,
                        mlp_out=mlp_out,
                        position_ids=position_ids,
                    )
                    return next_hidden
                runner.record_eager_call(
                    call_idx,
                    "pre_piece_none" if pre is None else "unsupported_relative_attn",
                )
        else:
            runner.record_eager_call(call_idx, ineligible_reason)

    dtype = hidden_states.dtype
    block_residual = hidden_states
    hidden_size = hidden_states.shape[-1]

    if not is_full:
        in_ln = self.input_layernorm
        in_eps = _rms_eps(in_ln)
        if is_loop and messages is not None:
            if self.attention_input is not None:
                attn_h = inkling2_attention_residual(
                    block_states,
                    hidden_states,
                    self.attention_input.query.view(1, hidden_size),
                    float(self.attention_input.norm.eps),
                ).squeeze(-2)
            else:
                attn_h = hidden_states
            mlp_message = messages[..., 3, :]
            batched_qkv = _try_run_batched_qkv_message_gate(
                self, attn_h, messages, in_ln.weight, in_eps, dtype, shared_h=True
            )
            if batched_qkv is not None:
                q_in, k_in, v_in = batched_qkv
            else:
                query_message, key_message, value_message = messages[..., :3, :].unbind(-2)
                fused_norm_spec = (in_ln.weight, in_eps, dtype)
                self.q_message_gate._fused_out_norm = fused_norm_spec
                self.k_message_gate._fused_out_norm = fused_norm_spec
                self.v_message_gate._fused_out_norm = fused_norm_spec
                try:
                    q_in = self.q_message_gate(attn_h, query_message)
                    k_in = self.k_message_gate(attn_h, key_message)
                    v_in = self.v_message_gate(attn_h, value_message)
                finally:
                    self.q_message_gate._fused_out_norm = None
                    self.k_message_gate._fused_out_norm = None
                    self.v_message_gate._fused_out_norm = None
        else:
            if self.attention_input is not None:
                q_in = inkling2_attention_residual(
                    block_states,
                    hidden_states,
                    self.attention_input.query.view(1, hidden_size),
                    float(self.attention_input.norm.eps),
                    norm_weights=in_ln.weight.unsqueeze(0),
                    norm_eps=in_eps,
                    out_dtype=dtype,
                ).squeeze(-2)
            else:
                q_in = inkling2_rmsnorm_cast(hidden_states, in_ln.weight, in_eps, dtype)
            k_in = v_in = q_in

        if is_loop:
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **kwargs,
            )
    else:
        q_ln, k_ln, v_ln = self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm
        q_eps, k_eps, v_eps = _rms_eps(q_ln), _rms_eps(k_ln), _rms_eps(v_ln)
        if is_loop and messages is not None:
            mlp_message = messages[..., 3, :]
            if self.attention_input is not None:
                qkv_h = inkling2_attention_residual(
                    block_states,
                    hidden_states,
                    self.attention_input.query.view(3, hidden_size),
                    float(self.attention_input.norm.eps),
                    q_first=True,
                )
            else:
                qkv_h = None
            batched_qkv = None
            if q_eps == k_eps == v_eps and q_ln.weight.dtype == k_ln.weight.dtype == v_ln.weight.dtype:
                stacked_ln = _stacked_qkv_norm_weights(self, q_ln, k_ln, v_ln)
                batched_qkv = _try_run_batched_qkv_message_gate(
                    self,
                    qkv_h if qkv_h is not None else hidden_states,
                    messages,
                    stacked_ln,
                    q_eps,
                    dtype,
                    shared_h=(qkv_h is None),
                )
            if batched_qkv is not None:
                q_in, k_in, v_in = batched_qkv
            else:
                query_message, key_message, value_message = messages[..., :3, :].unbind(-2)
                if qkv_h is not None:
                    q_h, k_h, v_h = qkv_h.unbind(0)
                else:
                    q_h = k_h = v_h = hidden_states
                self.q_message_gate._fused_out_norm = (q_ln.weight, q_eps, dtype)
                self.k_message_gate._fused_out_norm = (k_ln.weight, k_eps, dtype)
                self.v_message_gate._fused_out_norm = (v_ln.weight, v_eps, dtype)
                try:
                    q_in = self.q_message_gate(q_h, query_message)
                    k_in = self.k_message_gate(k_h, key_message)
                    v_in = self.v_message_gate(v_h, value_message)
                finally:
                    self.q_message_gate._fused_out_norm = None
                    self.k_message_gate._fused_out_norm = None
                    self.v_message_gate._fused_out_norm = None
        else:
            if self.attention_input is not None:
                if q_eps == k_eps == v_eps and q_ln.weight.dtype == k_ln.weight.dtype == v_ln.weight.dtype:
                    q_in, k_in, v_in = inkling2_attention_residual(
                        block_states,
                        hidden_states,
                        self.attention_input.query.view(3, hidden_size),
                        float(self.attention_input.norm.eps),
                        norm_weights=_stacked_qkv_norm_weights(self, q_ln, k_ln, v_ln),
                        norm_eps=q_eps,
                        out_dtype=dtype,
                        q_first=True,
                    ).unbind(0)
                else:
                    q_h, k_h, v_h = inkling2_attention_residual(
                        block_states,
                        hidden_states,
                        self.attention_input.query.view(3, hidden_size),
                        float(self.attention_input.norm.eps),
                        q_first=True,
                    ).unbind(0)
                    q_in = inkling2_rmsnorm_cast(q_h, q_ln.weight, q_eps, dtype)
                    k_in = inkling2_rmsnorm_cast(k_h, k_ln.weight, k_eps, dtype)
                    v_in = inkling2_rmsnorm_cast(v_h, v_ln.weight, v_eps, dtype)
            else:
                q_in = inkling2_rmsnorm_cast(hidden_states, q_ln.weight, q_eps, dtype)
                k_in = inkling2_rmsnorm_cast(hidden_states, k_ln.weight, k_eps, dtype)
                v_in = inkling2_rmsnorm_cast(hidden_states, v_ln.weight, v_eps, dtype)

        if is_loop:
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **kwargs,
            )

    if is_loop:
        hidden_states = self.post_attention_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    else:
        hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    if self.is_block_boundary:
        residual = hidden_states
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = inkling2_add_cast(block_residual, hidden_states, torch.float32)

    post_ln = self.post_attention_layernorm
    post_eps = _rms_eps(post_ln)
    if is_loop and messages is not None:
        mlp_h = inkling2_attention_residual(
            block_states,
            hidden_states,
            self.mlp_input.query.view(1, hidden_size),
            float(self.mlp_input.norm.eps),
        ).squeeze(-2)
        self.mlp_message_gate._fused_out_norm = (post_ln.weight, post_eps, dtype)
        try:
            mlp_in = self.mlp_message_gate(mlp_h, mlp_message)
        finally:
            self.mlp_message_gate._fused_out_norm = None
    else:
        mlp_in = inkling2_attention_residual(
            block_states,
            hidden_states,
            self.mlp_input.query.view(1, hidden_size),
            float(self.mlp_input.norm.eps),
            norm_weights=post_ln.weight.unsqueeze(0),
            norm_eps=post_eps,
            out_dtype=dtype,
        ).squeeze(-2)

    hidden_states = _run_layer_mlp(self, mlp_in)
    if is_loop:
        hidden_states = self.post_mlp_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    else:
        hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    return inkling2_add_cast(residual, hidden_states, dtype)


def _decoder_layer_forward(upstream, *, is_full: bool, is_loop: bool):
    """Sets per-call context on the layer's patched submodules (compact relative logits, short-conv ``position_ids``,
    shared ``norm(hidden_states)`` cache on sliding loop layers) and dispatches uncached CUDA calls through the fused
    AttnRes+RMSNorm / MessageGate+RMSNorm / mixed-dtype residual fast path while falling back verbatim to ``upstream``
    for cached decode, CPU, fp64, DTensor, or hooked submodules."""

    def _run_with_scope(
        self,
        hidden_states,
        block_states,
        messages,
        attention_mask,
        relative_distance,
        conv_mask,
        cache,
        cache_offset,
        extra_kwargs,
    ):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = extra_kwargs.get("position_ids") if cache is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        shared_gates = (
            (self.q_message_gate, self.k_message_gate, self.v_message_gate)
            if isinstance(self, inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer)
            else ()
        )
        if shared_gates:
            shared_norm_cache: dict[tuple[float, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
            for gate in shared_gates:
                gate._shared_hidden_norm = shared_norm_cache
        use_fused = cache is None and _can_run_fused_decoder_layer(
            self, hidden_states, block_states, messages, is_full=is_full, is_loop=is_loop
        )
        # On the non-fused fallback path (e.g., CPU or fp64), honor TapeSAC Tier-2 by temporarily checkpointing self.mlp.
        mlp_orig_call = None
        mlp_mod = None
        if (
            not use_fused
            and getattr(self, "_tape_sac_checkpoint_mlp", False)
            and self.training
            and torch.is_grad_enabled()
        ):
            ckpt_fn = getattr(self, "_gradient_checkpointing_func", None)
            if ckpt_fn is not None and hasattr(self, "mlp"):
                mlp_mod = self.mlp
                mlp_orig_call = mlp_mod.__dict__.get("forward")
                base_mlp_fwd = mlp_mod.forward

                def _tier2_mlp_fwd(mlp_in, _ckpt=ckpt_fn, _base=base_mlp_fwd, _m=mlp_mod):
                    if mlp_in.requires_grad:
                        return _ckpt(_base, mlp_in)
                    if any(p.requires_grad for p in _m.parameters()):
                        return _ckpt(_base, mlp_in.detach().requires_grad_())
                    return _base(mlp_in)

                mlp_mod.__dict__["forward"] = _tier2_mlp_fwd
        try:
            if use_fused:
                return _run_fused_decoder_layer(
                    self,
                    hidden_states,
                    block_states,
                    messages,
                    attention_mask,
                    relative_distance,
                    conv_mask,
                    cache,
                    cache_offset,
                    extra_kwargs,
                    is_full=is_full,
                    is_loop=is_loop,
                )
            if is_loop:
                return upstream(
                    self,
                    hidden_states,
                    block_states,
                    messages=messages,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **extra_kwargs,
                )
            return upstream(
                self,
                hidden_states,
                block_states,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **extra_kwargs,
            )
        finally:
            if mlp_mod is not None:
                if mlp_orig_call is None:
                    mlp_mod.__dict__.pop("forward", None)
                else:
                    mlp_mod.__dict__["forward"] = mlp_orig_call
            for convolution in convolutions:
                convolution.document_positions = None
            for gate in shared_gates:
                gate._shared_hidden_norm = None

    if is_loop:

        @takes_legacy_cache_names
        @functools.wraps(upstream)
        def forward(
            self,
            hidden_states,
            block_states,
            messages=None,
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            cache_offset=0,
            **kwargs,
        ):
            return _run_with_scope(
                self,
                hidden_states,
                block_states,
                messages,
                attention_mask,
                relative_distance,
                conv_mask,
                cache,
                cache_offset,
                kwargs,
            )

        return forward

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states,
        block_states,
        attention_mask=None,
        relative_distance=None,
        conv_mask=None,
        cache=None,
        **kwargs,
    ):
        return _run_with_scope(
            self,
            hidden_states,
            block_states,
            None,
            attention_mask,
            relative_distance,
            conv_mask,
            cache,
            0,
            kwargs,
        )

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    version = inkling2_position_cache_version(position_ids)
    cache = None
    if version is not None:
        entry = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
        if entry is None or entry[0] != version:
            entry = (version, {})
            setattr(position_ids, _CROSSING_TAPS_ATTR, entry)
        cache = entry[1]
        if kernel_size in cache:
            return cache[kernel_size]
    positions = position_ids[0]
    index = torch.arange(positions.shape[0], device=positions.device)
    taps = []
    for lag in range(1, kernel_size):
        tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
        if tokens.numel():
            taps.append((lag, tokens))
    result = tuple(taps)
    if cache is not None:
        cache[kernel_size] = result
    return result


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = get_inkling2_position_restarts(position_ids)
    if restarts is None:
        restarts = positions_restart(position_ids)
        cache_inkling2_position_restarts(position_ids, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _resolve_sconv_pos_ids(
    convolution: nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[tuple[tuple[int, torch.Tensor], ...], torch.Tensor | None]:
    """Return ``(crossing_taps, pos_ids_for_triton)``, bypassing host-syncing ``crossing_taps`` on CUDA when
    ``document_positions`` is a CUDA-graph static buffer marked ``_halo_graph_force_pos`` so the captured kernel
    handles restarts on GPU."""
    positions = getattr(convolution, "document_positions", None)
    if positions is not None and hidden_states.is_cuda and getattr(positions, "_halo_graph_force_pos", False):
        return (), positions
    taps = _layer_crossing_taps(convolution, hidden_states)
    return taps, (positions if taps else None)


def _short_convolution_forward(upstream):
    """Fused single-pass Triton causal short convolution on uncached CUDA bf16/fp16/fp32 (with inline packed
    ``position_ids`` isolation); falls back to upstream or crossing-tap subtraction off CUDA or with a cache."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is not None:
            taps, pos = (), None
        else:
            taps, pos = _resolve_sconv_pos_ids(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and supports_inkling2_short_conv()
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype in FUSED_SHORT_CONV_DTYPES
            and self.conv1d.bias is None
            and self.conv1d.weight.is_cuda
            and self.conv1d.weight.device == hidden_states.device
            and self.conv1d.weight.dtype in FUSED_SHORT_CONV_DTYPES
            and not hasattr(self.conv1d.weight, "to_local")
            and not _has_hooks(self.conv1d)
            and 1 <= self.conv_kernel_size <= MAX_FUSED_CONV_KERNEL
        ):
            weight = self.conv1d.weight.squeeze(1)
            return inkling2_short_convolution(hidden_states, weight, conv_mask=conv_mask, position_ids=pos)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused single-pass Triton dynamic causal short convolution on uncached CUDA bf16/fp16/fp32 (eliminating the 4x
    fp32 ``unfold`` materialization, with inline packed ``position_ids`` isolation); falls back off CUDA or with a
    cache."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        precomputed = getattr(self, "_precomputed_dynamic_weights", None)
        precomputed_w: torch.Tensor | None = None
        if precomputed is not None and precomputed[0] is dynamic_input:
            self._precomputed_dynamic_weights = None
            precomputed_w = precomputed[1]
        if cache is not None:
            taps, pos = (), None
        else:
            taps, pos = _resolve_sconv_pos_ids(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and supports_inkling2_short_conv()
            and hidden_states.is_cuda
            and dynamic_input.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype in FUSED_SHORT_CONV_DTYPES
            and self.static_weight.is_cuda
            and self.static_weight.device == hidden_states.device
            and self.static_weight.dtype in FUSED_SHORT_CONV_DTYPES
            and not hasattr(self.static_weight, "to_local")
            and 1 <= self.conv_kernel_size <= MAX_FUSED_CONV_KERNEL
        ):
            dynamic_weights = precomputed_w if precomputed_w is not None else self.weight_proj(dynamic_input)
            if dynamic_weights.is_cuda and dynamic_weights.dtype in FUSED_SHORT_CONV_DTYPES:
                return inkling2_dynamic_short_convolution(
                    hidden_states, self.static_weight, dynamic_weights, conv_mask=conv_mask, position_ids=pos
                )
        if not taps and precomputed_w is None:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = (precomputed_w if precomputed_w is not None else self.weight_proj(dynamic_input)).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        if taps:
            # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
            positions = self.document_positions[0]
            reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
            weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        if (seq_idx := kwargs.get("seq_idx")) is not None:
            seq_idx = seq_idx.to(windows.device)
            context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
            window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
            windows = windows * (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "kwargs",
)
_LOOP_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "messages",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
    "kwargs",
)
_SLIDING_ATTENTION_PARAMETERS = (
    "self",
    "hidden_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "key_hidden_states",
    "value_hidden_states",
    "cache_offset",
    "kwargs",
)
_FULL_ATTENTION_PARAMETERS = (
    "self",
    "hidden_states",
    "key_hidden_states",
    "value_hidden_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
    "kwargs",
)
_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
_SWIGLU_CLASSES = (
    inkling2_modeling.Inkling2SoftcappedSwiGLU,
    inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
)
_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYNAMIC_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)
_L2_CLIP_CLASSES = (
    inkling2_modeling.Inkling2L2Clip,
    inkling2_loop_modeling.Inkling2LoopL2Clip,
)
_UNWEIGHTED_RMS_NORM_CLASSES = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
)
_L2_CLIP_SCALED_CLASSES = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_HEADED_MODEL_CLASSES = (
    inkling2_modeling.Inkling2ForConditionalGeneration,
    inkling2_modeling.Inkling2ForCausalLM,
    inkling2_loop_modeling.Inkling2LoopForConditionalGeneration,
    inkling2_loop_modeling.Inkling2LoopForCausalLM,
)


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile this rank's Inkling 2 Triton kernels (attention residuals, short convolutions, norms & gates,
    softcapped SwiGLU, softcapped LM head) on tiny synthetic CUDA inputs so no kernel compiles mid-step. Rank-local,
    zero collectives."""
    if not torch.cuda.is_available():
        return
    residual_groups: dict[tuple[torch.device, torch.dtype, int, float], set[int]] = {}
    head_specs: set[tuple[torch.device, torch.dtype, int, float]] = set()
    run_dtype_by_device: dict[torch.device, torch.dtype] = {}
    conv_specs: set[tuple[torch.device, torch.dtype, int, int | None, int | None, bool]] = set()
    l2_dims_by_device: dict[torch.device, set[int]] = {}
    scale_grad_by_device: dict[torch.device, bool] = {}
    norm_weight_grad_by_device: dict[torch.device, bool] = {}
    hidden_by_device: dict[torch.device, set[int]] = {}
    has_message_gate_by_device: dict[torch.device, bool] = {}
    has_swiglu = False
    max_blocks = 8

    text_cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    num_layers = getattr(text_cfg, "num_hidden_layers", None)
    layers_per_block = getattr(text_cfg, "n_layers_per_attn_res_block", None)
    if isinstance(num_layers, int) and isinstance(layers_per_block, int) and layers_per_block > 0:
        max_blocks = max(1, (num_layers + layers_per_block - 1) // layers_per_block)

    for module in model.modules():
        if isinstance(module, _RESIDUAL_CLASSES) and module.query.is_cuda:
            device = module.query.device
            hidden = module.query.shape[-1]
            hidden_by_device.setdefault(device, set()).add(int(hidden))
            if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
                q_count = module.query.shape[1]
            else:
                q_count = module.query.numel() // hidden
            key = (device, module.query.dtype, hidden, float(module.norm.eps))
            residual_groups.setdefault(key, set()).add(q_count)
        elif isinstance(module, _RMS_NORM_CLASSES) and module.weight.is_cuda:
            device = module.weight.device
            hidden_by_device.setdefault(device, set()).add(int(module.weight.shape[-1]))
            if module.weight.requires_grad:
                norm_weight_grad_by_device[device] = True
        elif isinstance(module, _SWIGLU_CLASSES):
            has_swiglu = True
        elif isinstance(module, _ATTENTION_CLASSES):
            for kv_proj in (getattr(module, "k_proj", None), getattr(module, "v_proj", None)):
                sconv = getattr(kv_proj, "sconv", None)
                if isinstance(sconv, _SHORT_CONV_CLASSES) and sconv.conv1d.weight.is_cuda:
                    conv_specs.add(
                        (
                            sconv.conv1d.weight.device,
                            sconv.conv1d.weight.dtype,
                            int(sconv.conv_kernel_size),
                            None,
                            int(kv_proj.head_dim),
                            bool(sconv.conv1d.weight.requires_grad),
                        )
                    )
        elif isinstance(module, _SHORT_CONV_CLASSES) and module.conv1d.weight.is_cuda:
            device = module.conv1d.weight.device
            conv_specs.add(
                (
                    device,
                    module.conv1d.weight.dtype,
                    int(module.conv_kernel_size),
                    None,
                    None,
                    bool(module.conv1d.weight.requires_grad),
                )
            )
        elif isinstance(module, _DYNAMIC_SHORT_CONV_CLASSES) and module.static_weight.is_cuda:
            device = module.static_weight.device
            head_dim = module.static_weight.shape[1] // module.num_heads
            conv_specs.add(
                (
                    device,
                    module.static_weight.dtype,
                    int(module.conv_kernel_size),
                    int(module.num_heads),
                    int(head_dim),
                    bool(module.static_weight.requires_grad),
                )
            )
        elif isinstance(module, _L2_CLIP_SCALED_CLASSES) and module.scale.is_cuda:
            device = module.scale.device
            l2_dims_by_device.setdefault(device, set()).add(int(module.scale.shape[-1]))
            if module.scale.requires_grad:
                scale_grad_by_device[device] = True
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate) and module.down_proj.weight.is_cuda:
            has_message_gate_by_device[module.down_proj.weight.device] = True
        elif isinstance(module, _HEADED_MODEL_CLASSES):
            lm_head = getattr(module, "lm_head", None)
            mod_text_cfg = getattr(module.config, "text_config", module.config)
            softcap = getattr(mod_text_cfg, "final_logit_softcapping", None)
            if (
                type(lm_head) is nn.Linear
                and lm_head.bias is None
                and lm_head.weight.is_cuda
                and softcap is not None
                and softcap > 0
            ):
                unpadded = getattr(mod_text_cfg, "unpadded_vocab_size", None)
                vocab = min(lm_head.out_features, unpadded) if unpadded is not None else lm_head.out_features
                head_specs.add((lm_head.weight.device, lm_head.weight.dtype, vocab, float(softcap)))
        elif isinstance(module, nn.Linear) and module.weight.is_cuda and module.weight.dtype in FUSED_RESIDUAL_DTYPES:
            device = module.weight.device
            if device not in run_dtype_by_device or module.weight.dtype in (torch.bfloat16, torch.float16):
                run_dtype_by_device[device] = module.weight.dtype

    for (device, q_dtype, hidden, eps), q_counts in sorted(residual_groups.items(), key=str):
        if q_dtype not in FUSED_RESIDUAL_DTYPES:
            continue
        run_dtype = run_dtype_by_device.get(device, q_dtype)
        # block_states are always cast to run_dtype between decoder layers; partial_state is fp32 or run_dtype.
        partial_dtypes = (torch.float32, run_dtype) if run_dtype != torch.float32 else (torch.float32,)
        q_dtypes = (
            (q_dtype, torch.bfloat16) if q_dtype == torch.float32 and run_dtype == torch.bfloat16 else (q_dtype,)
        )
        for partial_dtype in partial_dtypes:
            for warm_q_dtype in q_dtypes:
                # Runtime save_d_scaled collapses LoRA/full-SFT bwd_dx into one binary; needs_query_grad=True warms both.
                warm_inkling2_residual_kernels(
                    device,
                    run_dtype,
                    partial_dtype,
                    warm_q_dtype,
                    hidden,
                    eps,
                    max_blocks=max_blocks,
                    query_counts=tuple(sorted(q_counts)),
                    needs_query_grad=True,
                    norm_weight_dtype=run_dtype,
                    needs_norm_weight_grad=norm_weight_grad_by_device.get(device, False),
                )

    for device, weight_dtype, kernel_size, num_heads, head_dim, weight_grad in sorted(conv_specs, key=str):
        run_dtype = run_dtype_by_device.get(device, torch.bfloat16)
        for warm_w_dtype in sorted({weight_dtype, run_dtype}, key=str):
            warm_inkling2_short_conv_kernels(
                device,
                run_dtype,
                warm_w_dtype,
                kernel_size=kernel_size,
                num_heads=num_heads,
                head_dim=head_dim,
                weight_requires_grad=weight_grad,
            )

    norm_devices = set(l2_dims_by_device) | set(has_message_gate_by_device) | set(hidden_by_device)
    for device in sorted(norm_devices, key=str):
        run_dtype = run_dtype_by_device.get(device, torch.bfloat16)
        dims = tuple(sorted(l2_dims_by_device.get(device, {16, 128})))
        hiddens = sorted(hidden_by_device.get(device, {2304}))
        for hidden_size in hiddens:
            warm_inkling2_norms_gates_kernels(
                device,
                run_dtype,
                head_dims=dims,
                hidden_size=hidden_size,
                has_message_gate=has_message_gate_by_device.get(device, False),
                scale_requires_grad=scale_grad_by_device.get(device, False),
                norm_weight_requires_grad=norm_weight_grad_by_device.get(device, False),
            )

    if has_swiglu:
        for device, run_dtype in sorted(run_dtype_by_device.items(), key=str):
            warm_inkling2_swiglu_kernels(device, run_dtype)
            warm_inkling2_sonic_moe_kernels(
                device, run_dtype, fp8_width=getattr(text_cfg, "moe_intermediate_size", None)
            )

    for device, weight_dtype, vocab, softcap in sorted(head_specs, key=str):
        warm_dtypes = {weight_dtype}
        if device in run_dtype_by_device:
            warm_dtypes.add(run_dtype_by_device[device])
        for dtype in sorted(warm_dtypes, key=str):
            warm_softcap_ce_kernels(device, dtype, vocab, softcap)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
        "sliding_attention": cls("SlidingAttention").forward,
        "full_attention": cls("FullAttention").forward,
        "conditional_generation": cls("ForConditionalGeneration").forward,
        "causal_lm": cls("ForCausalLM").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        upstream["sliding_attention"], _SLIDING_ATTENTION_PARAMETERS, "_batched_attention_lora_forward"
    )
    verify_upstream_parameters(
        upstream["full_attention"], _FULL_ATTENTION_PARAMETERS, "_batched_attention_lora_forward"
    )

    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward(upstream["softcapped_swiglu"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    patch_layer_forward(
        cls("SlidingAttention"), _batched_attention_lora_forward(upstream["sliding_attention"], is_sliding=True)
    )
    patch_layer_forward(
        cls("FullAttention"), _batched_attention_lora_forward(upstream["full_attention"], is_sliding=False)
    )
    output_cls = getattr(modeling, f"{prefix}CausalLMOutputWithPast", CausalLMOutputWithPast)
    patch_layer_forward(
        cls("ForConditionalGeneration"),
        _conditional_generation_forward(upstream["conditional_generation"], output_cls),
    )
    patch_layer_forward(
        cls("ForCausalLM"),
        _conditional_generation_forward(upstream["causal_lm"], output_cls),
    )
    text_model_cls = cls("TextModel")
    if not getattr(text_model_cls.forward, "_halo_tape_sac_wrapped", False):
        patch_layer_forward(text_model_cls, _text_model_tape_sac_forward(text_model_cls.forward))
    for name in decoder_layers:
        layer = cls(name)
        is_full = "Full" in name
        is_loop = "Loop" in name
        expected_params = _LOOP_DECODER_LAYER_PARAMETERS if is_loop else _DECODER_LAYER_PARAMETERS
        verify_upstream_parameters(layer.forward, expected_params, f"_decoder_layer_forward({name})")
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward, is_full=is_full, is_loop=is_loop))
        _install_tape_sac_layer_call(layer)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    _patch_peft_lora_linear()
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    register_kernel_warmup(warm_inkling2_kernels)
