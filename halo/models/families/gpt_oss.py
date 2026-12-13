"""Aux-loss-aware fused linear cross-entropy with valid-row compaction for ``GptOssForCausalLM``. Installed through
family patches so ``LIGER_FAMILY_SPECS`` stays unchanged while avoiding the full ``[B*S, 201088]`` logits plane."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import modeling_flash_attention_utils as _flash_utils
from transformers.integrations.flash_attention import (
    _use_top_left_mask,
    flash_attention_forward,
    get_target_dtype,
)
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

from halo.env import env_str, parse_flag
from halo.kernels.fused_add_rmsnorm import fused_add_rmsnorm
from halo.kernels.gptoss_linear_ce import big_chunk_linear_cross_entropy_sum
from halo.kernels.gptoss_rope import apply_gptoss_half_rope_qk
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.cuda_graph_blocks import (
    active_static_graph_runner,
    get_or_create_static_graph_runner,
    static_cuda_graphs_enabled,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Matches ``halo.model_loading.liger.dispatch.LIGER_APPLIED_CONFIG_ATTR`` without an upward import.
_LIGER_APPLIED_CONFIG_ATTR = "_halo_liger_applied_config"
_ZERO_TRANSPOSE_FLASH_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_VALID_COUNT_RING_SLOTS = 4

# Captured before ``apply_gpt_oss_patches`` rebinds ``GptOssForCausalLM/Model/DecoderLayer/Attention.forward``.
UPSTREAM_GPT_OSS_CAUSAL_LM_FORWARD = modeling_gpt_oss.GptOssForCausalLM.forward
UPSTREAM_GPT_OSS_MODEL_FORWARD = modeling_gpt_oss.GptOssModel.forward
UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD = modeling_gpt_oss.GptOssDecoderLayer.forward
UPSTREAM_GPT_OSS_ATTENTION_FORWARD = modeling_gpt_oss.GptOssAttention.forward


class _ValidCountSlot:
    """One reusable 8-byte pinned host scalar + completion event for zero-stall pre-forward valid-token counting."""

    __slots__ = ("event", "pinned", "used")

    def __init__(self) -> None:
        self.pinned = torch.empty((), dtype=torch.int64, pin_memory=True)
        self.event = torch.cuda.Event()
        self.used = False


class _ValidCountRing:
    __slots__ = ("_cursor", "_slots")

    def __init__(self) -> None:
        self._slots: list[_ValidCountSlot] = []
        self._cursor = 0

    def acquire(self) -> _ValidCountSlot:
        # Reuse any already-completed slot BEFORE growing so cudaHostAlloc never stalls Steps 2..N.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if not slot.used or slot.event.query():
                self._cursor = (idx + 1) % n_slots
                return slot
        if n_slots < _VALID_COUNT_RING_SLOTS:
            slot = _ValidCountSlot()
            self._slots.append(slot)
            self._cursor = 0
            return slot
        slot = self._slots[self._cursor]
        self._cursor = (self._cursor + 1) % n_slots
        if slot.used and not slot.event.query():
            slot.event.synchronize()
        return slot


_valid_count_rings: dict[torch.device, _ValidCountRing] = {}


def _start_async_valid_count(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    ignore_index: int,
) -> tuple[torch.Tensor, _ValidCountSlot] | None:
    """Queue the supervised-token count and its 8-byte pinned D2H copy BEFORE the backbone layers launch so it
    completes in the first ~10 us while CPU submits layers 0..N-1, eliminating the end-of-forward ``torch.nonzero``
    host sync stall."""
    if shift_labels is not None:
        target_slice = shift_labels.reshape(-1)
    elif labels is not None and labels.ndim >= 2 and labels.size(1) > 1:
        target_slice = labels[:, 1:].reshape(-1)
    else:
        return None
    if not target_slice.is_cuda or target_slice.numel() == 0:
        return None
    device = target_slice.device
    ring = _valid_count_rings.get(device)
    if ring is None:
        ring = _ValidCountRing()
        _valid_count_rings[device] = ring
    slot = ring.acquire()
    valid_mask = target_slice != ignore_index
    count_gpu = valid_mask.sum(dtype=torch.int64)
    slot.pinned.copy_(count_gpu, non_blocking=True)
    slot.event.record(torch.cuda.current_stream(device))
    slot.used = True
    return valid_mask, slot


def _finish_async_valid_count(handle: tuple[torch.Tensor, _ValidCountSlot] | None) -> tuple[torch.Tensor, int] | None:
    if handle is None:
        return None
    valid_mask, slot = handle
    slot.event.synchronize()
    return valid_mask, int(slot.pinned.item())


def compute_gpt_oss_aux_loss(
    gate_logits: tuple[torch.Tensor, ...] | None,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Batched algebraic equivalent of ``load_balancing_loss_func``: concatenates uniform per-layer router logits into
    one ``[L * N, E]`` pass (4 ops instead of ``24 * 6`` per-layer ops) with identical loss and router gradients."""
    if gate_logits is None or not isinstance(gate_logits, tuple) or len(gate_logits) == 0:
        return load_balancing_loss_func(gate_logits, num_experts, top_k, attention_mask)
    first = gate_logits[0]
    if not isinstance(first, torch.Tensor) or first.ndim != 2 or first.shape[1] != num_experts:
        return load_balancing_loss_func(gate_logits, num_experts, top_k, attention_mask)
    device = first.device
    shape0 = first.shape
    if not all(isinstance(g, torch.Tensor) and g.device == device and g.shape == shape0 for g in gate_logits):
        return load_balancing_loss_func(gate_logits, num_experts, top_k, attention_mask)

    num_layers = len(gate_logits)
    stacked = gate_logits[0] if num_layers == 1 else torch.cat(gate_logits, dim=0)
    routing_weights = F.softmax(stacked, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    if attention_mask is None:
        histc_dtype = torch.float32 if device.type in ("cpu", "mps") else torch.int32
        tokens_per_expert_sum = torch.histc(
            selected_experts.reshape(-1).to(histc_dtype), bins=num_experts, min=0, max=num_experts
        ).to(torch.float32)
        router_prob_sum = routing_weights.sum(dim=0, dtype=torch.float32)
        total_rows: torch.Tensor | float = float(stacked.shape[0])
    else:
        flat_mask = attention_mask.reshape(-1).to(device=device, dtype=torch.float32)
        if flat_mask.numel() != shape0[0]:
            return load_balancing_loss_func(gate_logits, num_experts, top_k, attention_mask)
        # Broadcast over layers instead of launching a mask copy, keeping the zero-count guard launch-neutral.
        mask = flat_mask.unsqueeze(-1)
        mask_topk = mask.expand(num_layers, -1, top_k).reshape(-1)
        tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=device).scatter_add_(
            0, selected_experts.reshape(-1), mask_topk
        )
        weights = routing_weights.float().view(num_layers, -1, num_experts)
        router_prob_sum = (weights * mask).sum(dim=(0, 1))
        total_rows = flat_mask.sum().clamp_min_(1) * float(num_layers)

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


def compute_compacted_flce_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
    precomputed_valid: tuple[torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacted big-chunk linear cross-entropy over supervised (non-``ignore_index``) positions with zero backward
    host sync. Uses Triton online-softmax CE on CUDA and chunked fp32 CE off CUDA. When ``precomputed_valid`` supplies
    ``(valid_mask, num_valid)`` from before the backbone ran, uses ``torch.nonzero_static`` for zero forward sync."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("compute_compacted_flce_loss requires labels or shift_labels")
        if hidden_states.size(1) <= 1 or labels.size(1) <= 1:
            flat_hidden = hidden_states[:, :0, :].flatten(0, 1)
            flat_targets = labels.new_empty((0,), dtype=torch.long)
        else:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
            flat_targets = labels[:, 1:].reshape(-1)
    else:
        flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
        flat_targets = shift_labels.reshape(-1)

    total_rows = flat_targets.numel()
    valid_idx: torch.Tensor | None = None
    if precomputed_valid is not None and precomputed_valid[0].numel() == total_rows:
        valid_mask, num_valid = precomputed_valid
    else:
        valid_idx = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
        num_valid = valid_idx.numel()
        valid_mask = None

    if num_valid == 0:
        # Graph-connected zero so FSDP2/DDP backward hooks on lm_head and backbone still fire.
        zero_loss = (flat_hidden.sum() * 0.0).float() + (lm_head_weight.sum() * 0.0).float()
        accuracy = torch.zeros((), device=hidden_states.device, dtype=torch.float32) if return_token_accuracy else None
        return zero_loss, accuracy

    if num_valid == total_rows:
        compact_hidden = flat_hidden.contiguous()
        compact_targets = flat_targets.contiguous()
    else:
        if valid_idx is None:
            valid_idx = torch.nonzero_static(valid_mask, size=num_valid).squeeze(-1)
        compact_hidden = flat_hidden.index_select(0, valid_idx)
        compact_targets = flat_targets.index_select(0, valid_idx)

    ce_sum, predicted = big_chunk_linear_cross_entropy_sum(
        compact_hidden,
        lm_head_weight,
        compact_targets,
        ignore_index=ignore_index,
        want_predicted=return_token_accuracy,
        chunk_rows=chunk_rows,
    )

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.to(device=ce_sum.device, dtype=torch.float32).clamp(min=1.0)
        else:
            denom = float(max(num_items_in_batch, 1))
        loss = ce_sum.float() / denom
    else:
        loss = ce_sum.float() / float(num_valid)

    token_accuracy = None
    if return_token_accuracy and predicted is not None:
        token_accuracy = (predicted == compact_targets).float().mean()
    return loss, token_accuracy


def _uses_fused_ce(
    model: nn.Module,
    *,
    has_labels: bool,
    logits_to_keep: int | torch.Tensor,
    skip_logits: bool | None,
    use_token_scaling: bool,
    label_smoothing: float,
    return_dict: bool | None,
) -> bool:
    """Whether ``GptOssForCausalLM.forward`` should engage aux-loss-aware compacted FLCE instead of materializing full
    ``[B, S, vocab]`` logits."""
    if not has_labels or skip_logits is False:
        return False
    if return_dict is False or (return_dict is None and not getattr(model.config, "use_return_dict", True)):
        return False
    if not (model.training or skip_logits is True):
        return False
    if getattr(model.config, _LIGER_APPLIED_CONFIG_ATTR, None) is None and skip_logits is not True:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    if use_token_scaling or label_smoothing != 0.0:
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head.bias is not None:
        return False
    # Replicated lm_head (plain tensor) qualifies under selective attention-only TP; DTensor-sharded head does not.
    if getattr(head.weight, "device_mesh", None) is not None:
        return False
    return bool(head.weight.is_cuda)


def _gpt_oss_causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    output_router_logits: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    skip_logits: bool | None = None,
    **kwargs,
):
    shift_labels = kwargs.get("shift_labels")
    has_labels = labels is not None or shift_labels is not None
    use_token_scaling = bool(kwargs.get("use_token_scaling", False))
    label_smoothing = float(kwargs.get("label_smoothing", 0.0))
    return_dict = kwargs.get("return_dict")

    if not _uses_fused_ce(
        self,
        has_labels=has_labels,
        logits_to_keep=logits_to_keep,
        skip_logits=skip_logits,
        use_token_scaling=use_token_scaling,
        label_smoothing=label_smoothing,
        return_dict=return_dict,
    ) or (
        shift_labels is None
        and labels is not None
        and input_ids is not None
        and labels.shape[:2] != input_ids.shape[:2]
    ):
        # Drop FLCE-only kwargs that upstream GptOssForCausalLM.forward / loss_function do not expect.
        passthrough = {k: v for k, v in kwargs.items() if k not in ("return_token_accuracy", "use_token_scaling")}
        return UPSTREAM_GPT_OSS_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            logits_to_keep=logits_to_keep,
            **passthrough,
        )

    shift_labels = kwargs.pop("shift_labels", None)
    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    ignore_index = int(kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
    return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
    kwargs.pop("use_token_scaling", None)
    kwargs.pop("label_smoothing", None)
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")

    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )
    # Launch the 8-byte valid-token count BEFORE the 24 backbone layers so its D2H completes long before lm_head.
    valid_count_handle = _start_async_valid_count(labels, shift_labels, ignore_index)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_router_logits=output_router_logits,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    precomputed_valid = _finish_async_valid_count(valid_count_handle)
    loss, token_accuracy = compute_compacted_flce_loss(
        hidden_states,
        self.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        return_token_accuracy=return_token_accuracy,
        precomputed_valid=precomputed_valid,
    )

    aux_loss = None
    if output_router_logits:
        aux_loss = compute_gpt_oss_aux_loss(
            outputs.router_logits,
            self.num_experts,
            self.num_experts_per_tok,
            attention_mask,
        )
        aux_term = aux_loss.to(loss.device) if torch.is_tensor(aux_loss) else aux_loss
        loss = loss + self.router_aux_loss_coef * aux_term

    out = MoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )
    if token_accuracy is not None:
        out["token_accuracy"] = token_accuracy
    return out


def _uses_zero_transpose_flash_attn(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cache,
    kwargs: dict,
) -> bool:
    """Whether ``GptOssAttention.forward`` can stay in contiguous ``[B, S, H, D]`` across QKV projection, fused
    half-width RoPE, and FlashAttention (eliminating 4 full-tensor transpose copies per layer fwd+bwd)."""
    if cache is not None or kwargs.get("output_attentions", False):
        return False
    if not hidden_states.is_cuda:
        return False
    impl = getattr(attn.config, "_attn_implementation", None)
    if impl not in _ZERO_TRANSPOSE_FLASH_IMPLS:
        return False
    # Respect TreeAttentionRegistry / PositionIdsInjectingRegistry or user-replaced attention interfaces.
    return modeling_gpt_oss.ALL_ATTENTION_FUNCTIONS.get_interface(impl, None) is flash_attention_forward


def _run_gpt_oss_flash_attention(
    attn: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    input_shape: tuple[int, ...],
    kwargs: dict,
) -> torch.Tensor:
    """Execute variable-length FlashAttention on contiguous ``[B, S, H, D]`` Q/K/V and return flattened
    ``[B, S, H * D]`` attention output ready for ``o_proj``."""
    if any(dim == 0 for dim in query_states.shape):
        raise ValueError(
            "Tensor query has shape with a zero dimension.\n"
            "FlashAttention does not support inputs with dim=0.\n"
            "Please check your input shapes or use SDPA instead."
        )

    head_dim, v_head_dim = query_states.shape[-1], value_states.shape[-1]
    if v_head_dim != head_dim:
        value_states = F.pad(value_states, [0, head_dim - v_head_dim])

    target_dtype = get_target_dtype(query_states, attn)
    attn_kwargs = dict(kwargs)
    is_causal = attn_kwargs.pop("is_causal", None)
    is_causal = is_causal if is_causal is not None else attn.is_causal
    s_aux = attn.sinks
    # When reset_sinks neutralized and froze sinks (filled with dtype.min, contributing exp(-3.38e38) == 0.0),
    # pass s_aux=None so FlashAttention dispatches to its sinkless fast-path kernel on every layer.
    if (
        s_aux is not None
        and not s_aux.requires_grad
        and getattr(attn.config, "_halo_sinks_reset", False) is True
        and getattr(attn.config, "_attn_implementation", None) in _ZERO_TRANSPOSE_FLASH_IMPLS
    ):
        s_aux_arg = None
    else:
        s_aux_arg = (
            (s_aux if s_aux.dtype == query_states.dtype else s_aux.to(query_states.dtype))
            if s_aux is not None
            else None
        )

    attn_output = _flash_utils._flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length=query_states.shape[1],
        is_causal=is_causal,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        softmax_scale=attn.scaling,
        sliding_window=attn.sliding_window,
        use_top_left_mask=_use_top_left_mask,
        target_dtype=target_dtype,
        attn_implementation=attn.config._attn_implementation,
        layer_idx=attn.layer_idx if hasattr(attn, "layer_idx") else None,
        s_aux=s_aux_arg,
        **attn_kwargs,
    )
    if v_head_dim != head_dim:
        attn_output = attn_output[..., :v_head_dim]

    attn_output = attn_output.reshape(*input_shape, -1)
    if not attn_output.is_contiguous():
        attn_output = attn_output.contiguous()
    return attn_output


def _build_gpt_oss_layer_graph_fns(layer: nn.Module):
    """Build static-shape Subgraph A (input_layernorm -> QKV -> half-RoPE) and Subgraph B
    (o_proj -> residual + post_attention_layernorm) for one ``GptOssDecoderLayer``."""
    attn = layer.self_attn
    head_dim = attn.head_dim

    def _subgraph_a(
        hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = layer.input_layernorm(hidden_states)
        hidden_shape = (*normed.shape[:-1], -1, head_dim)
        q = attn.q_proj(normed).view(hidden_shape)
        k = attn.k_proj(normed).view(hidden_shape)
        v = attn.v_proj(normed).view(hidden_shape)
        q, k = apply_gptoss_half_rope_qk(q, k, cos, sin)
        return q, k, v

    def _subgraph_b(residual: torch.Tensor, attn_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o_out = attn.o_proj(attn_out)
        res_post_attn = residual + o_out
        normed_post_attn = layer.post_attention_layernorm(res_post_attn)
        return res_post_attn, normed_post_attn

    mods_a = (layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj)
    mods_b = (attn.o_proj, layer.post_attention_layernorm)
    return _subgraph_a, mods_a, _subgraph_b, mods_b


def _gpt_oss_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
):
    effective_cache = kwargs["past_key_values"] if cache is None and "past_key_values" in kwargs else cache

    eligible_top = (
        static_cuda_graphs_enabled()
        and self.training
        and torch.is_grad_enabled()
        and effective_cache is None
        and not bool(use_cache)
        and not bool(kwargs.get("output_attentions", False))
        and not bool(kwargs.get("output_hidden_states", False))
        and active_recompute_scope() is None
        and not in_backward_pass()
        and len(self.layers) > 0
        and all(
            not getattr(layer, "gradient_checkpointing", False)
            and type(layer.self_attn) is modeling_gpt_oss.GptOssAttention
            for layer in self.layers
        )
    )
    if not eligible_top:
        return UPSTREAM_GPT_OSS_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    probe_tensor = inputs_embeds if inputs_embeds is not None else input_ids
    if probe_tensor is None or probe_tensor.ndim < 2:
        return UPSTREAM_GPT_OSS_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    batch_size, seq_len = int(probe_tensor.shape[0]), int(probe_tensor.shape[1])
    device = probe_tensor.device
    runner = get_or_create_static_graph_runner(self)
    with runner.step_scope(
        self.layers,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        all_tier_0=True,
        build_layer_fns=_build_gpt_oss_layer_graph_fns,
    ) as active_runner:
        out = UPSTREAM_GPT_OSS_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        if active_runner is not None and active_runner.is_replaying:
            last_hidden = getattr(out, "last_hidden_state", None)
            if isinstance(last_hidden, torch.Tensor):
                active_runner.track_step_output(last_hidden)
        return out


def _fused_add_rmsnorm_enabled() -> bool:
    return parse_flag(env_str("HALO_GPTOSS_FUSED_ADD_RMSNORM", "1")) is not False


def _can_use_fused_add_rmsnorm(norm: nn.Module, hidden_states: torch.Tensor) -> bool:
    """True when ``post_attention_layernorm`` is a plain unhooked CUDA ``GptOssRMSNorm``/``LigerRMSNorm`` whose
    weight is unsharded (valid inside FSDP2-unsharded decoder layers, EP2/EP8, and Ulysses EP8-CP8)."""
    if not hidden_states.is_cuda:
        return False
    if not (
        isinstance(norm, modeling_gpt_oss.GptOssRMSNorm) or type(norm).__name__ in ("GptOssRMSNorm", "LigerRMSNorm")
    ):
        return False
    if float(getattr(norm, "offset", 0.0)) != 0.0 or not getattr(norm, "with_scale", True):
        return False
    if (
        getattr(norm, "_forward_pre_hooks", None)
        or getattr(norm, "_forward_hooks", None)
        or getattr(norm, "_backward_pre_hooks", None)
        or getattr(norm, "_backward_hooks", None)
    ):
        return False
    if hasattr(norm, "_get_fsdp_state"):
        return False
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda or hasattr(weight, "_local_tensor"):
        return False
    return (
        weight.ndim == 1
        and hidden_states.ndim >= 2
        and hidden_states.shape[-1] == weight.shape[0]
        and (hasattr(norm, "variance_epsilon") or hasattr(norm, "eps"))
    )


def _gpt_oss_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    if not hasattr(self.mlp, "_halo_layer_idx"):
        attn = getattr(self, "self_attn", None)
        if attn is not None and hasattr(attn, "layer_idx"):
            self.mlp._halo_layer_idx = int(attn.layer_idx)
            cfg = getattr(attn, "config", None)
            if cfg is not None and hasattr(cfg, "num_hidden_layers"):
                self.mlp._halo_num_layers = int(cfg.num_hidden_layers)
    runner = active_static_graph_runner()
    layer_idx = runner.layer_index(self) if runner is not None else None
    if (
        runner is not None
        and layer_idx is not None
        and position_embeddings is not None
        and not bool(use_cache)
        and type(self.self_attn) is modeling_gpt_oss.GptOssAttention
        and _uses_zero_transpose_flash_attn(self.self_attn, hidden_states, cache, kwargs)
    ):
        cos, sin = position_embeddings
        input_shape = hidden_states.shape[:-1]
        if runner.is_replaying and runner.can_replay_layer(layer_idx, hidden_states, cos, sin):
            q, k, v = runner.replay_subgraph_a(layer_idx, hidden_states, cos, sin)
            attn_out = _run_gpt_oss_flash_attention(self.self_attn, q, k, v, attention_mask, input_shape, kwargs)
            res_post_attn, normed_post_attn = runner.replay_subgraph_b(layer_idx, hidden_states, attn_out)
            mlp_out, _ = self.mlp(normed_post_attn)
            return res_post_attn + mlp_out
        if runner.is_observing:
            fn_a, _, fn_b, _ = _build_gpt_oss_layer_graph_fns(self)
            q, k, v = fn_a(hidden_states, cos, sin)
            attn_out = _run_gpt_oss_flash_attention(self.self_attn, q, k, v, attention_mask, input_shape, kwargs)
            runner.record_observation(
                layer_idx,
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                attn_out=attn_out,
            )
            res_post_attn, normed_post_attn = fn_b(hidden_states, attn_out)
            mlp_out, _ = self.mlp(normed_post_attn)
            return res_post_attn + mlp_out

    if (
        cache is None
        and kwargs.get("past_key_values") is None
        and not bool(use_cache)
        and not bool(kwargs.get("output_attentions", False))
        and _fused_add_rmsnorm_enabled()
        and _can_use_fused_add_rmsnorm(self.post_attention_layernorm, hidden_states)
    ):
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        post_norm = self.post_attention_layernorm
        eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
        residual, normed_post_attn = fused_add_rmsnorm(residual, attn_out, post_norm.weight, eps=eps)
        mlp_out, _ = self.mlp(normed_post_attn)
        return residual + mlp_out

    return UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD(
        self,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )


def _gpt_oss_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    if not _uses_zero_transpose_flash_attn(self, hidden_states, cache, kwargs):
        return UPSTREAM_GPT_OSS_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_proj(hidden_states).view(hidden_shape)
    key_states = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    cos, sin = position_embeddings
    query_states, key_states = apply_gptoss_half_rope_qk(query_states, key_states, cos, sin)

    attn_output = _run_gpt_oss_flash_attention(
        self, query_states, key_states, value_states, attention_mask, input_shape, kwargs
    )
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def apply_gpt_oss_patches() -> None:
    """Install aux-loss-aware compacted FLCE on ``GptOssForCausalLM.forward``, static-shape subgraph CUDA Graphs
    on ``GptOssModel.forward`` / ``GptOssDecoderLayer.forward``, and zero-transpose fused RoPE on
    ``GptOssAttention.forward``. Idempotent."""
    causal_lm = modeling_gpt_oss.GptOssForCausalLM
    if causal_lm.forward is not _gpt_oss_causal_lm_forward:
        verify_upstream_parameters(
            UPSTREAM_GPT_OSS_CAUSAL_LM_FORWARD,
            (
                "self",
                "input_ids",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "labels",
                "use_cache",
                "output_router_logits",
                "logits_to_keep",
                "kwargs",
            ),
            "_gpt_oss_causal_lm_forward",
        )
        causal_lm.forward = _gpt_oss_causal_lm_forward
        if is_global_main_process():
            logger.info("Installed aux-loss-aware compacted FLCE on GptOssForCausalLM.forward")

    model_cls = modeling_gpt_oss.GptOssModel
    if model_cls.forward is not _gpt_oss_model_forward:
        verify_upstream_parameters(
            UPSTREAM_GPT_OSS_MODEL_FORWARD,
            (
                "self",
                "input_ids",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "use_cache",
                "kwargs",
            ),
            "_gpt_oss_model_forward",
        )
        model_cls.forward = _gpt_oss_model_forward

    layer_cls = modeling_gpt_oss.GptOssDecoderLayer
    if getattr(layer_cls.forward, "__wrapped__", None) is not _gpt_oss_decoder_layer_forward:
        verify_upstream_parameters(
            UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD,
            (
                "self",
                "hidden_states",
                "attention_mask",
                "position_ids",
                "cache",
                "use_cache",
                "position_embeddings",
                "kwargs",
            ),
            "_gpt_oss_decoder_layer_forward",
        )
        patch_layer_forward(layer_cls, _gpt_oss_decoder_layer_forward)
        if is_global_main_process():
            logger.info("Installed Tier-0 static-shape subgraph CUDA Graph hooks on GptOssModel/GptOssDecoderLayer")

    attn_cls = modeling_gpt_oss.GptOssAttention
    if attn_cls.forward is not _gpt_oss_attention_forward:
        verify_upstream_parameters(
            UPSTREAM_GPT_OSS_ATTENTION_FORWARD,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_gpt_oss_attention_forward",
        )
        attn_cls.forward = _gpt_oss_attention_forward
        if is_global_main_process():
            logger.info("Installed zero-transpose fused half-width RoPE on GptOssAttention.forward")
