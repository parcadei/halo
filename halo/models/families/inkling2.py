"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, compact relative logits, document-isolated short convolutions, fused Triton block/message
attention residuals, strided softcapped SwiGLU, and a big-chunk softcapped LM head."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels.inkling2_residual import (
    FUSED_RESIDUAL_DTYPES,
    MAX_FUSED_RESIDUAL_BLOCKS,
    inkling2_attention_residual,
    supports_inkling2_residual,
    warm_inkling2_residual_kernels,
)
from halo.kernels.inkling2_swiglu import (
    FUSED_SWIGLU_DTYPES,
    inkling2_softcapped_swiglu,
    supports_inkling2_swiglu,
    warm_inkling2_swiglu_kernels,
)
from halo.kernels.softcap_cross_entropy import (
    FUSED_CE_DTYPES,
    aligned_vocab_stride,
    softcap_linear_cross_entropy,
    supports_softcap_cross_entropy,
    warm_softcap_ce_kernels,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _can_use_fused_attention_residual(
    module: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> bool:
    return (
        supports_inkling2_residual()
        and block_states.is_cuda
        and partial_block_states.is_cuda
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
    if _can_use_fused_attention_residual(self, block_states, partial_block_states, queries):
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
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, fused on CUDA bf16/fp16/fp32 and eager on CPU or fp64."""
    queries = self.query[loop_layer_idx]
    if _can_use_fused_attention_residual(self, block_states, partial_block_states, queries):
        return inkling2_attention_residual(block_states, partial_block_states, queries, float(self.norm.eps))
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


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
    "image_hidden_states",
    "router_logits",
)


def _can_use_fused_lm_head_pre(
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


def _conditional_generation_forward(upstream, output_cls):
    """Big-chunk softcapped LM head during CUDA training with labels; delegates every other call to ``upstream``."""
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
        softcap = _can_use_fused_lm_head_pre(self, labels, logits_to_keep, return_dict, call_kwargs)
        if softcap is None:
            return upstream(self, *args, **kwargs)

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
            gemm_rows = min(aligned_vocab_stride(logical_vocab), weight.shape[0])
            weight = weight[:gemm_rows]

        loss, token_accuracy = softcap_linear_cross_entropy(
            hidden_states,
            weight,
            labels,
            softcap,
            vocab_size=logical_vocab,
            num_items_in_batch=call_kwargs.get("num_items_in_batch"),
        )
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
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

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
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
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


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
_SWIGLU_CLASSES = (
    inkling2_modeling.Inkling2SoftcappedSwiGLU,
    inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
)
_CONDITIONAL_GEN_CLASSES = (
    inkling2_modeling.Inkling2ForConditionalGeneration,
    inkling2_loop_modeling.Inkling2LoopForConditionalGeneration,
)


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile this rank's Inkling 2 Triton kernels (attention residuals, softcapped SwiGLU, softcapped LM head) on
    tiny synthetic CUDA inputs so no kernel compiles mid-step. Rank-local, zero collectives."""
    if not torch.cuda.is_available():
        return
    default_device = torch.device("cuda", torch.cuda.current_device())
    residual_groups: dict[tuple[torch.device, torch.dtype, int, float], set[int]] = {}
    head_specs: set[tuple[torch.device, torch.dtype, int, float]] = set()
    run_dtype_by_device: dict[torch.device, torch.dtype] = {}
    has_swiglu = False
    max_blocks = 8

    text_cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    num_layers = getattr(text_cfg, "num_hidden_layers", None)
    layers_per_block = getattr(text_cfg, "n_layers_per_attn_res_block", None)
    if isinstance(num_layers, int) and isinstance(layers_per_block, int) and layers_per_block > 0:
        max_blocks = max(1, (num_layers + layers_per_block - 1) // layers_per_block)

    for module in model.modules():
        if isinstance(module, _RESIDUAL_CLASSES):
            device = module.query.device if module.query.is_cuda else default_device
            hidden = module.query.shape[-1]
            if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
                q_count = module.query.shape[1]
            else:
                q_count = module.query.numel() // hidden
            key = (device, module.query.dtype, hidden, float(module.norm.eps))
            residual_groups.setdefault(key, set()).add(q_count)
        elif isinstance(module, _SWIGLU_CLASSES):
            has_swiglu = True
        elif isinstance(module, _CONDITIONAL_GEN_CLASSES):
            lm_head = getattr(module, "lm_head", None)
            mod_text_cfg = getattr(module.config, "text_config", module.config)
            softcap = getattr(mod_text_cfg, "final_logit_softcapping", None)
            if type(lm_head) is nn.Linear and lm_head.bias is None and softcap is not None and softcap > 0:
                device = lm_head.weight.device if lm_head.weight.is_cuda else default_device
                unpadded = getattr(mod_text_cfg, "unpadded_vocab_size", None)
                vocab = min(lm_head.out_features, unpadded) if unpadded is not None else lm_head.out_features
                head_specs.add((device, lm_head.weight.dtype, vocab, float(softcap)))
        elif isinstance(module, nn.Linear) and module.weight.dtype in FUSED_RESIDUAL_DTYPES:
            device = module.weight.device if module.weight.is_cuda else default_device
            if device not in run_dtype_by_device or module.weight.dtype in (torch.bfloat16, torch.float16):
                run_dtype_by_device[device] = module.weight.dtype

    for (device, q_dtype, hidden, eps), q_counts in sorted(residual_groups.items(), key=str):
        if q_dtype not in FUSED_RESIDUAL_DTYPES:
            continue
        run_dtype = run_dtype_by_device.get(device, q_dtype)
        bs_dtypes = (run_dtype, torch.float32) if run_dtype != torch.float32 else (torch.float32, torch.bfloat16)
        partial_dtypes = (torch.float32, run_dtype) if run_dtype != torch.float32 else (torch.float32, torch.bfloat16)
        for bs_dtype in bs_dtypes:
            for partial_dtype in partial_dtypes:
                # Warm both LoRA (frozen query) and full-SFT (trainable query) backward specializations.
                for needs_dq in (False, True):
                    warm_inkling2_residual_kernels(
                        device,
                        bs_dtype,
                        partial_dtype,
                        q_dtype,
                        hidden,
                        eps,
                        max_blocks=max_blocks,
                        query_counts=tuple(sorted(q_counts)),
                        needs_query_grad=needs_dq,
                    )

    if has_swiglu:
        for device, run_dtype in sorted(run_dtype_by_device.items(), key=str):
            warm_dtypes = {run_dtype, torch.bfloat16}
            for dtype in sorted(warm_dtypes, key=str):
                warm_inkling2_swiglu_kernels(device, dtype)

    for device, weight_dtype, vocab, softcap in sorted(head_specs, key=str):
        warm_dtypes = {weight_dtype, torch.bfloat16}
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
        "conditional_generation": cls("ForConditionalGeneration").forward,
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
    output_cls = getattr(modeling, f"{prefix}CausalLMOutputWithPast", CausalLMOutputWithPast)
    patch_layer_forward(
        cls("ForConditionalGeneration"),
        _conditional_generation_forward(upstream["conditional_generation"], output_cls),
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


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
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    register_kernel_warmup(warm_inkling2_kernels)
