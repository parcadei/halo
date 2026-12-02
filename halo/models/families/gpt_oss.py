"""Aux-loss-aware fused linear cross-entropy with valid-row compaction for ``GptOssForCausalLM``. Installed through
family patches so ``LIGER_FAMILY_SPECS`` stays unchanged while avoiding the full ``[B*S, 201088]`` logits plane."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

try:
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy as _liger_flce
except ImportError:
    _liger_flce = None

logger = logging.getLogger(__name__)

# Matches ``halo.model_loading.liger.dispatch.LIGER_APPLIED_CONFIG_ATTR`` without an upward import.
_LIGER_APPLIED_CONFIG_ATTR = "_halo_liger_applied_config"

# Chunk width for the pure-torch fallback used only in off-CUDA unit tests of the compacted loss path.
_CPU_CHUNK_ROWS = 1024

# Captured before ``apply_gpt_oss_patches`` rebinds ``GptOssForCausalLM.forward``.
UPSTREAM_GPT_OSS_CAUSAL_LM_FORWARD = modeling_gpt_oss.GptOssForCausalLM.forward


def _unpack_liger_flce_result(result, *, want_predicted: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalize ``liger_fused_linear_cross_entropy`` returns across liger-kernel versions."""
    if hasattr(result, "loss"):
        return result.loss, (getattr(result, "predicted_tokens", None) if want_predicted else None)
    if isinstance(result, tuple):
        return result[0], (result[1] if want_predicted and len(result) > 1 else None)
    return result, None


def _chunked_torch_ce_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    want_predicted: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked fp32 cross-entropy sum for CPU/off-Liger verification matching Liger's reduction semantics."""
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    predicted_chunks: list[torch.Tensor] = []
    for start in range(0, hidden.size(0), _CPU_CHUNK_ROWS):
        end = start + _CPU_CHUNK_ROWS
        chunk_logits = F.linear(hidden[start:end], weight).float()
        total_loss = total_loss + F.cross_entropy(
            chunk_logits, targets[start:end], ignore_index=ignore_index, reduction="sum"
        )
        if want_predicted:
            predicted_chunks.append(chunk_logits.argmax(dim=-1))
    predicted = torch.cat(predicted_chunks, dim=0) if want_predicted else None
    return total_loss, predicted


def compute_compacted_flce_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacted fused linear cross-entropy over supervised (non-``ignore_index``) positions with zero host sync inside
    the kernel. Uses Liger on CUDA and chunked fp32 CE off CUDA."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("compute_compacted_flce_loss requires labels or shift_labels")
        if hidden_states.size(1) <= 1 or labels.size(1) <= 1:
            flat_hidden = hidden_states.new_empty((0, hidden_states.size(-1)))
            flat_targets = labels.new_empty((0,), dtype=torch.long)
        else:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
            flat_targets = labels[:, 1:].reshape(-1)
    else:
        flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
        flat_targets = shift_labels.reshape(-1)

    total_rows = flat_targets.numel()
    valid_idx = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
    num_valid = valid_idx.numel()

    if num_valid == 0:
        # Graph-connected zero so FSDP2/DDP backward hooks on lm_head and backbone still fire.
        zero_loss = (flat_hidden.sum() * 0.0).float() + (lm_head_weight.sum() * 0.0).float()
        accuracy = torch.zeros((), device=hidden_states.device, dtype=torch.float32) if return_token_accuracy else None
        return zero_loss, accuracy

    if num_valid == total_rows:
        compact_hidden = flat_hidden.contiguous()
        compact_targets = flat_targets.contiguous()
    else:
        compact_hidden = flat_hidden.index_select(0, valid_idx)
        compact_targets = flat_targets.index_select(0, valid_idx)

    if _liger_flce is not None and compact_hidden.is_cuda and lm_head_weight.is_cuda:
        result = _liger_flce(
            compact_hidden,
            lm_head_weight,
            compact_targets,
            None,
            ignore_index=ignore_index,
            reduction="sum",
            accum_dtype=torch.float32,
            return_predicted_tokens=return_token_accuracy,
        )
        ce_sum, predicted = _unpack_liger_flce_result(result, want_predicted=return_token_accuracy)
    else:
        ce_sum, predicted = _chunked_torch_ce_sum(
            compact_hidden,
            lm_head_weight,
            compact_targets,
            ignore_index=ignore_index,
            want_predicted=return_token_accuracy,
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
    return bool(head.weight.is_cuda and _liger_flce is not None)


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
    loss, token_accuracy = compute_compacted_flce_loss(
        hidden_states,
        self.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        return_token_accuracy=return_token_accuracy,
    )

    aux_loss = None
    if output_router_logits:
        aux_loss = load_balancing_loss_func(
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


def apply_gpt_oss_patches() -> None:
    """Install aux-loss-aware compacted FLCE on ``GptOssForCausalLM.forward``. Idempotent."""
    causal_lm = modeling_gpt_oss.GptOssForCausalLM
    if causal_lm.forward is _gpt_oss_causal_lm_forward:
        return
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
