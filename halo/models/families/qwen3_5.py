"""Runtime optimizations for Qwen3.5 (dense and MoE) and Qwen3: compacted fused linear cross-entropy, fused GDN
gate/cumsum/beta-sigmoid with memoized chunk indices, single-pass zero-centered and native RMSNorm rebinding, fused
partial-RoPE and gated attention output, and zero-cast bf16 LoRA linear projections."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import math
from types import ModuleType

import peft.tuners.lora.layer as peft_lora_layer
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen3_5_modeling
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qwen3_5_moe_modeling
from fla.ops.common import gate as fla_common_gate
from fla.ops.gated_delta_rule import chunk as fla_gdn_chunk
from fla.ops.gated_delta_rule import gate as fla_gdn_gate
from fla.ops.utils import index as fla_index
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from torch.autograd.function import once_differentiable
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeCausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.compacted_ce import compacted_linear_cross_entropy, warm_compacted_ce_kernels
from halo.kernels.fla_launch import (
    patch_fla_l2norm_nb,
    uses_fla_l2norm_fixed_nb,
    warm_fla_l2norm_layout,
)
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.partial_rope import gated_attn_output, partial_rope
from halo.kernels.zero_centered_rmsnorm import zero_centered_rmsnorm
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import config_model_types, text_config
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GDN_CHUNK_SIZE = 64
_RCP_LN2 = 1.0 / math.log(2.0)
_GDN_PASSTHROUGH_KWARGS = ("scale", "state_v_first", "cu_seqlens_cpu", "chunk_indices", "cp_context", "chunk_size")
_LORA_FAST_DTYPES = (torch.bfloat16, torch.float16)
_ZERO_CENTERED_NORM_NAMES = frozenset({"LigerRMSNormForQwen3Next", "Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"})
_QWEN3_LLAMA_NORM_NAMES = frozenset({"Qwen3RMSNorm"})
_QWEN3_5_ATTN_NAMES = frozenset({"Qwen3_5Attention", "Qwen3_5MoeAttention"})
_TRITON_WARM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_patched_families: set[str] = set()
_gdn_chunk_indices = TensorMemo(lambda cu: fla_index.prepare_chunk_indices(cu, _GDN_CHUNK_SIZE))


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (hasattr(tensor, "_local_tensor") or type(tensor).__name__ == "DTensor")


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None))


def _fla_gdn_fusion_support() -> tuple[bool, bool, bool]:
    """``(supports_gate, supports_beta_sigmoid, supports_chunk_indices)`` verified from fla's signatures."""
    fn_params = inspect.signature(fla_gdn_chunk.ChunkGatedDeltaRuleFunction.forward).parameters
    chunk_params = inspect.signature(fla_gdn_chunk.chunk_gated_delta_rule).parameters
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in chunk_params.values())
    supports_gate = {"use_gate_in_kernel", "A_log", "dt_bias"} <= set(fn_params) and (
        has_kwargs or {"use_gate_in_kernel", "A_log", "dt_bias"} <= set(chunk_params)
    )
    supports_beta = "use_beta_sigmoid_in_kernel" in fn_params and (
        "use_beta_sigmoid_in_kernel" in chunk_params or has_kwargs
    )
    supports_chunk_idx = "chunk_indices" in fn_params and ("chunk_indices" in chunk_params or has_kwargs)
    return supports_gate, supports_beta, supports_chunk_idx


def _prepare_compacted_targets(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat shifted labels and valid-row compaction indices + targets."""
    if shift_labels is None:
        assert labels is not None
        shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    else:
        shifted = shift_labels.contiguous()
    shift_labels_1d = shifted.reshape(-1)
    valid_idx = torch.nonzero(shift_labels_1d != ignore_index, as_tuple=False).squeeze(-1)
    valid_targets = shift_labels_1d.index_select(0, valid_idx)
    return shift_labels_1d, valid_idx, valid_targets


def _supports_compacted_flce(
    model: nn.Module,
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    output_router_logits: bool,
    logits_to_keep: int | torch.Tensor,
    skip_logits: bool | None,
    return_dict: bool | None,
) -> bool:
    """Whether a training forward qualifies for compacted fused linear cross-entropy."""
    if not model.training or (labels is None and shift_labels is None):
        return False
    if output_router_logits or skip_logits is False or return_dict is False:
        return False
    if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    if getattr(model, "_halo_cp_active", False):
        return False
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear) or type(lm_head).forward is not nn.Linear.forward:
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    weight = getattr(lm_head, "weight", None)
    if weight is None or not weight.is_cuda or _is_dtensor(weight):
        return False
    return not _has_forward_hooks(lm_head)


def _compute_compacted_flce(
    lm_head_weight: torch.Tensor,
    hidden_states: torch.Tensor,
    valid_idx: torch.Tensor,
    valid_targets: torch.Tensor,
    *,
    ignore_index: int,
    num_items_in_batch: int | torch.Tensor | None,
    return_token_accuracy: bool,
    use_token_scaling: bool,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run big-chunk compacted linear cross-entropy on valid hidden rows only (<= 512 MiB transient logits, skipping
    weight grads when ``lm_head_weight`` is frozen), delegating DFT ``use_token_scaling=True`` to Liger FLCE."""
    hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1])

    if valid_idx.numel() == 0:
        lm_weight = (
            lm_head_weight if lm_head_weight.dtype == hidden_flat.dtype else lm_head_weight.to(hidden_flat.dtype)
        )
        zero_loss = (hidden_flat[:1] @ lm_weight[:1].t()).sum().float() * 0.0
        zero_acc = torch.zeros((), device=hidden_flat.device, dtype=torch.float32) if return_token_accuracy else None
        return zero_loss, zero_acc

    idx = valid_idx if valid_idx.device == hidden_flat.device else valid_idx.to(hidden_flat.device)
    targets = (
        valid_targets
        if valid_targets.device == hidden_flat.device and valid_targets.dtype == torch.long
        else valid_targets.to(device=hidden_flat.device, dtype=torch.long)
    )
    valid_hidden = hidden_flat if valid_idx.numel() == hidden_flat.shape[0] else hidden_flat.index_select(0, idx)

    if use_token_scaling:
        lm_weight = (
            lm_head_weight if lm_head_weight.dtype == hidden_flat.dtype else lm_head_weight.to(hidden_flat.dtype)
        )
        ce_result = liger_fused_linear_cross_entropy(
            valid_hidden,
            lm_weight,
            targets,
            bias=None,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            reduction="sum",
            accum_dtype=torch.float32,
            use_token_scaling=True,
            return_token_accuracy=return_token_accuracy,
        )
        loss_sum, _, token_accuracy, _ = unpack_cross_entropy_result(ce_result)
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
                if torch.is_tensor(num_items_in_batch)
                else num_items_in_batch
            )
            loss = loss_sum / denom
        else:
            loss = loss_sum / targets.numel()
        return loss, token_accuracy

    return compacted_linear_cross_entropy(
        valid_hidden,
        lm_head_weight,
        targets,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        label_smoothing=label_smoothing,
        return_token_accuracy=return_token_accuracy,
    )


def _output_cache_kwargs(output_cls: type, outputs) -> dict[str, object]:
    field = "cache" if "cache" in getattr(output_cls, "__dataclass_fields__", ()) else "past_key_values"
    return {field: getattr(outputs, "cache", getattr(outputs, "past_key_values", None))}


def _build_qwen3_5_moe_cg_forward(orig_forward):
    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        skip_logits = kwargs.get("skip_logits")
        return_dict = kwargs.get("return_dict")
        effective_router = (
            output_router_logits
            if output_router_logits is not None
            else bool(getattr(text_config(self.config), "output_router_logits", False))
        )
        if not _supports_compacted_flce(
            self,
            labels=labels,
            shift_labels=shift_labels,
            output_router_logits=bool(effective_router),
            logits_to_keep=logits_to_keep,
            skip_logits=skip_logits,
            return_dict=return_dict,
        ):
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        call_kwargs = dict(kwargs)
        shift_labels = call_kwargs.pop("shift_labels", None)
        call_kwargs.pop("skip_logits", None)
        num_items_in_batch = call_kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(call_kwargs.pop("return_token_accuracy", True))
        use_token_scaling = bool(call_kwargs.pop("use_token_scaling", False))
        ignore_index = int(call_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
        label_smoothing = float(call_kwargs.pop("label_smoothing", 0.0))

        is_vlm_skip = pixel_values is not None or pixel_values_videos is not None or mm_encoder_outputs is not None
        target_src = shift_labels if shift_labels is not None else labels
        shift_labels_1d = valid_idx = valid_targets = None
        if not is_vlm_skip and target_src is not None and target_src.is_cuda:
            shift_labels_1d, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            mm_encoder_outputs=mm_encoder_outputs,
            output_router_logits=False,
            **call_kwargs,
        )

        hidden_states = outputs[0]
        if valid_idx is None:
            shift_labels_1d, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)

        if not hidden_states.is_cuda or hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0] != len(
            shift_labels_1d
        ):
            logits = self.lm_head(hidden_states)
            loss_kw = {}
            if num_items_in_batch is not None:
                loss_kw["num_items_in_batch"] = num_items_in_batch
            if shift_labels is not None:
                loss_kw["shift_labels"] = shift_labels
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **loss_kw
            )
            return qwen3_5_moe_modeling.Qwen3_5MoeCausalLMOutputWithPast(
                loss=loss,
                aux_loss=None,
                logits=logits,
                **_output_cache_kwargs(qwen3_5_moe_modeling.Qwen3_5MoeCausalLMOutputWithPast, outputs),
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
                router_logits=outputs.router_logits,
            )

        loss, token_accuracy = _compute_compacted_flce(
            self.lm_head.weight,
            hidden_states,
            valid_idx,
            valid_targets,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
            use_token_scaling=use_token_scaling,
            label_smoothing=label_smoothing,
        )
        result = qwen3_5_moe_modeling.Qwen3_5MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            logits=None,
            **_output_cache_kwargs(qwen3_5_moe_modeling.Qwen3_5MoeCausalLMOutputWithPast, outputs),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        if token_accuracy is not None:
            result["token_accuracy"] = token_accuracy
        return result

    forward._halo_compacted_flce = True
    return forward


def _run_causal_lm_flce(
    self,
    *,
    is_moe: bool,
    input_ids: torch.LongTensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    inputs_embeds: torch.Tensor | None,
    labels: torch.LongTensor | None,
    use_cache: bool | None,
    kwargs: dict,
):
    call_kwargs = dict(kwargs)
    shift_labels = call_kwargs.pop("shift_labels", None)
    call_kwargs.pop("skip_logits", None)
    call_kwargs.pop("output_router_logits", None)
    num_items_in_batch = call_kwargs.pop("num_items_in_batch", None)
    return_token_accuracy = bool(call_kwargs.pop("return_token_accuracy", True))
    use_token_scaling = bool(call_kwargs.pop("use_token_scaling", False))
    ignore_index = int(call_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
    label_smoothing = float(call_kwargs.pop("label_smoothing", 0.0))

    target_src = shift_labels if shift_labels is not None else labels
    shift_labels_1d = valid_idx = valid_targets = None
    if target_src is not None and target_src.is_cuda:
        shift_labels_1d, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)

    model_kwargs = dict(call_kwargs)
    if is_moe:
        model_kwargs["output_router_logits"] = False
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **model_kwargs,
    )

    hidden_states = outputs.last_hidden_state
    if valid_idx is None:
        shift_labels_1d, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)

    if not hidden_states.is_cuda or hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0] != len(
        shift_labels_1d
    ):
        logits = self.lm_head(hidden_states)
        loss_kw = {}
        if num_items_in_batch is not None:
            loss_kw["num_items_in_batch"] = num_items_in_batch
        if shift_labels is not None:
            loss_kw["shift_labels"] = shift_labels
        vocab_size = getattr(self, "vocab_size", self.config.vocab_size)
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=vocab_size, **loss_kw)
        if is_moe:
            return MoeCausalLMOutputWithPast(
                loss=loss,
                aux_loss=None,
                logits=logits,
                **_output_cache_kwargs(MoeCausalLMOutputWithPast, outputs),
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                router_logits=outputs.router_logits,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            **_output_cache_kwargs(CausalLMOutputWithPast, outputs),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    loss, token_accuracy = _compute_compacted_flce(
        self.lm_head.weight,
        hidden_states,
        valid_idx,
        valid_targets,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=return_token_accuracy,
        use_token_scaling=use_token_scaling,
        label_smoothing=label_smoothing,
    )
    if is_moe:
        result = MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            logits=None,
            **_output_cache_kwargs(MoeCausalLMOutputWithPast, outputs),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
    else:
        result = CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            **_output_cache_kwargs(CausalLMOutputWithPast, outputs),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    if token_accuracy is not None:
        result["token_accuracy"] = token_accuracy
    return result


def _build_qwen3_5_moe_causal_lm_forward(orig_forward):
    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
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
        **kwargs,
    ):
        effective_router = (
            output_router_logits
            if output_router_logits is not None
            else bool(getattr(self.config, "output_router_logits", False))
        )
        if not _supports_compacted_flce(
            self,
            labels=labels,
            shift_labels=kwargs.get("shift_labels"),
            output_router_logits=bool(effective_router),
            logits_to_keep=logits_to_keep,
            skip_logits=kwargs.get("skip_logits"),
            return_dict=kwargs.get("return_dict"),
        ):
            return orig_forward(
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
                **kwargs,
            )
        return _run_causal_lm_flce(
            self,
            is_moe=True,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            kwargs=kwargs,
        )

    forward._halo_compacted_flce = True
    return forward


def _build_qwen3_causal_lm_forward(orig_forward):
    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if not _supports_compacted_flce(
            self,
            labels=labels,
            shift_labels=kwargs.get("shift_labels"),
            output_router_logits=bool(kwargs.get("output_router_logits", False)),
            logits_to_keep=logits_to_keep,
            skip_logits=kwargs.get("skip_logits"),
            return_dict=kwargs.get("return_dict"),
        ):
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        return _run_causal_lm_flce(
            self,
            is_moe=False,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            kwargs=kwargs,
        )

    forward._halo_compacted_flce = True
    return forward


def _build_fused_gdn_forward(modeling_module: ModuleType, orig_forward):
    """Fused CUDA ``GatedDeltaNet.forward`` calling ``fla``'s ``chunk_gated_delta_rule`` directly with
    ``use_gate_in_kernel=True``, ``use_beta_sigmoid_in_kernel=True``, and ``TensorMemo``-cached ``chunk_indices``;
    CPU, cached decode, and tree attention stay on ``orig_forward``."""
    supports_gate, supports_beta, supports_chunk_idx = _fla_gdn_fusion_support()

    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        if (
            not hidden_states.is_cuda
            or cache is not None
            or TREE_ATTENTION_KEY in kwargs
            or _is_dtensor(self.A_log)
            or _is_dtensor(self.dt_bias)
        ):
            return orig_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        hidden_states = modeling_module.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mixed_qkv = modeling_module.causal_conv1d_fn(
            mixed_qkv,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            activation=self.activation,
            **kwargs,
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        cu_seqlens = kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens"))
        gdn_kwargs: dict[str, object] = {
            key: kwargs[key] for key in _GDN_PASSTHROUGH_KWARGS if kwargs.get(key) is not None
        }
        chunk_size = gdn_kwargs.get("chunk_size", _GDN_CHUNK_SIZE)
        if (
            cu_seqlens is not None
            and supports_chunk_idx
            and "chunk_indices" not in gdn_kwargs
            and chunk_size == _GDN_CHUNK_SIZE
        ):
            gdn_kwargs["chunk_indices"] = _gdn_chunk_indices(cu_seqlens)

        if supports_gate:
            g_arg = a
            gdn_kwargs["use_gate_in_kernel"] = True
            gdn_kwargs["A_log"] = self.A_log
            gdn_kwargs["dt_bias"] = self.dt_bias
        else:
            g_arg = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if supports_beta:
            beta_arg = b
            gdn_kwargs["use_beta_sigmoid_in_kernel"] = True
        else:
            beta_arg = b.sigmoid()

        # Call fla directly: transformers' hub-kernel wrapper strips **kwargs keys (use_gate_in_kernel, A_log, dt_bias).
        core_attn_out, _ = fla_gdn_chunk.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g_arg,
            beta=beta_arg,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            **gdn_kwargs,
        )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    return forward


def _build_fused_qwen3_5_attn_forward(modeling_module: ModuleType, orig_forward):
    """Fused full-attention forward keeping ``gate`` as an uncopied strided view and applying single-pass
    ``partial_rope`` and ``gated_attn_output``."""

    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = modeling_module.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_module.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = gated_attn_output(attn_output, gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


class _FusedLoraLinearFunction(torch.autograd.Function):
    """Zero-cast low-precision LoRA linear: runs low-rank matmuls and dropout in the activation dtype, reuses the cast
    adapter weights in backward, writes fp32 adapter gradients via ``mm_fp32``, and folds ``dx_base + dx_lora`` into a
    single cuBLAS ``addmm`` epilogue."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_bias: torch.Tensor | None,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = base_w.shape[0]
        n_rows = x.numel() // in_features if in_features else 0

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.has_bias = base_bias is not None
        ctx.bias_dtype = None if base_bias is None else base_bias.dtype
        ctx.wa_dtype = w_a.dtype
        ctx.wb_dtype = w_b.dtype
        ctx.wa_shape = w_a.shape
        ctx.wb_shape = w_b.shape
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, None, base_w, None, None)
            return torch.empty((*orig_shape[:-1], out_features), device=x.device, dtype=x.dtype)

        device_type = x.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            x_2d = x.reshape(n_rows, in_features)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            w_a_c = w_a if w_a.dtype == x_2d.dtype else w_a.to(x_2d.dtype)
            w_b_c = w_b if w_b.dtype == x_2d.dtype else w_b.to(x_2d.dtype)
            if base_bias is None:
                out = torch.mm(x_2d, base_w.t())
            else:
                bias_c = base_bias if base_bias.dtype == x_2d.dtype else base_bias.to(x_2d.dtype)
                out = torch.addmm(bias_c, x_2d, base_w.t())

            use_dropout = training and dropout_p > 0.0
            drop_mask: torch.Tensor | None = None
            if use_dropout:
                if x_2d.is_cuda:
                    x_drop, drop_mask = torch._fused_dropout(x_2d, 1.0 - dropout_p)
                else:
                    x_drop, drop_mask = torch.native_dropout(x_2d, dropout_p, True)
            else:
                x_drop = x_2d

            h = torch.mm(x_drop, w_a_c.t())
            torch.addmm(out, h, w_b_c.t(), beta=1.0, alpha=scaling, out=out)

        need_x, need_bw, _, need_wa, need_wb = ctx.needs_input_grad[:5]
        save_x = x_2d if need_bw else None
        save_xd = x_drop if need_wa else None
        save_h = h if need_wb else None
        save_mask = drop_mask if (use_dropout and need_x) else None
        save_wa_c = w_a_c if need_x else None
        save_wb_c = w_b_c if (need_wa or need_x) else None
        ctx.save_for_backward(save_x, save_xd, save_h, save_mask, base_w, save_wa_c, save_wb_c)
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_x, need_bw, need_bb, need_wa, need_wb = ctx.needs_input_grad[:5]
        x_2d, xd_2d, h, drop_mask, base_w, w_a_c, w_b_c = ctx.saved_tensors
        if ctx.empty:
            grad_x = torch.zeros(ctx.orig_shape, device=grad_out.device, dtype=ctx.x_dtype) if need_x else None
            grad_bw = torch.zeros_like(base_w) if need_bw else None
            grad_bb = (
                torch.zeros((base_w.shape[0],), device=grad_out.device, dtype=ctx.bias_dtype)
                if (ctx.has_bias and need_bb)
                else None
            )
            grad_wa = torch.zeros(ctx.wa_shape, device=grad_out.device, dtype=ctx.wa_dtype) if need_wa else None
            grad_wb = torch.zeros(ctx.wb_shape, device=grad_out.device, dtype=ctx.wb_dtype) if need_wb else None
            return grad_x, grad_bw, grad_bb, grad_wa, grad_wb, None, None, None

        device_type = grad_out.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            dy = grad_out.reshape(-1, base_w.shape[0])
            if dy.dtype != base_w.dtype:
                dy = dy.to(base_w.dtype)
            if not dy.is_contiguous():
                dy = dy.contiguous()

            scaling = ctx.scaling
            grad_wb: torch.Tensor | None = None
            if need_wb:
                if ctx.wb_dtype == torch.float32 and dy.dtype != torch.float32:
                    gwb = mm_fp32(dy.t(), h)
                else:
                    gwb = torch.mm(dy.t(), h)
                if scaling != 1.0:
                    gwb.mul_(scaling)
                grad_wb = gwb if gwb.dtype == ctx.wb_dtype else gwb.to(ctx.wb_dtype)

            dh = torch.mm(dy, w_b_c) if (need_wa or need_x) else None

            grad_wa: torch.Tensor | None = None
            if need_wa:
                if ctx.wa_dtype == torch.float32 and dy.dtype != torch.float32:
                    gwa = mm_fp32(dh.t(), xd_2d)
                else:
                    gwa = torch.mm(dh.t(), xd_2d)
                if scaling != 1.0:
                    gwa.mul_(scaling)
                grad_wa = gwa if gwa.dtype == ctx.wa_dtype else gwa.to(ctx.wa_dtype)

            grad_x: torch.Tensor | None = None
            if need_x:
                if drop_mask is not None:
                    d_x_lora = torch.mm(dh, w_a_c)
                    scale = scaling / (1.0 - ctx.dropout_p)
                    if dy.is_cuda:
                        d_x_2d = torch._masked_scale(d_x_lora, drop_mask, scale)
                    else:
                        d_x_2d = (d_x_lora.float() * drop_mask.to(torch.float32) * scale).to(dy.dtype)
                    torch.addmm(d_x_2d, dy, base_w, beta=1.0, alpha=1.0, out=d_x_2d)
                else:
                    d_x_2d = torch.mm(dy, base_w)
                    torch.addmm(d_x_2d, dh, w_a_c, beta=1.0, alpha=scaling, out=d_x_2d)
                grad_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

            grad_bw: torch.Tensor | None = None
            if need_bw:
                gbw = torch.mm(dy.t(), x_2d)
                grad_bw = gbw if gbw.dtype == base_w.dtype else gbw.to(base_w.dtype)

            grad_bb: torch.Tensor | None = None
            if ctx.has_bias and need_bb:
                gbb = dy.sum(dim=0)
                grad_bb = gbb if gbb.dtype == ctx.bias_dtype else gbb.to(ctx.bias_dtype)

        return grad_x, grad_bw, grad_bb, grad_wa, grad_wb, None, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Zero-cast bf16/fp16 LoRA linear: runs fused dropout inside autograd when ``training`` and ``dropout_p > 0``
    and fuses ``base_out + scaling * (x_drop @ A^T @ B^T)`` and backward ``dx_base + dx_lora`` in place via
    ``torch.addmm``."""
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"fused_lora_linear requires dropout_p in [0, 1), got {dropout_p}")
    return _FusedLoraLinearFunction.apply(
        x,
        base_weight,
        base_bias,
        lora_a_weight,
        lora_b_weight,
        float(scaling),
        float(dropout_p),
        bool(training),
    )


def _has_any_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _resolve_fused_peft_linear(
    layer: nn.Module, x: torch.Tensor, args: tuple, kwargs: dict
) -> tuple[nn.Linear, nn.Linear, nn.Linear, float, float] | None:
    if not x.is_cuda or x.dtype not in _LORA_FAST_DTYPES or args or kwargs:
        return None
    if getattr(layer, "disable_adapters", False) or getattr(layer, "merged", False):
        return None
    if getattr(layer, "fan_in_fan_out", False) or _has_any_hooks(layer):
        return None
    active = getattr(layer, "active_adapters", ())
    if len(active) != 1:
        return None
    adapter = active[0]
    lora_a_map = getattr(layer, "lora_A", None)
    lora_b_map = getattr(layer, "lora_B", None)
    if not lora_a_map or not lora_b_map or adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    lora_variant = getattr(layer, "lora_variant", None)
    if lora_variant and adapter in lora_variant:
        return None
    lora_mag = getattr(layer, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return None
    base = layer.get_base_layer()
    if not isinstance(base, nn.Linear) or type(base).forward is not nn.Linear.forward:
        return None
    if not base.weight.is_cuda or base.weight.dtype != x.dtype or _is_dtensor(base.weight):
        return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if _is_dtensor(lora_a.weight) or _is_dtensor(lora_b.weight):
        return None
    if _has_any_hooks(base) or _has_any_hooks(lora_a) or _has_any_hooks(lora_b):
        return None
    dropout = layer.lora_dropout[adapter]
    if isinstance(dropout, nn.Identity):
        dropout_p = 0.0
    elif isinstance(dropout, nn.Dropout):
        dropout_p = float(dropout.p)
        if not 0.0 <= dropout_p < 1.0:
            return None
    else:
        return None
    if _has_any_hooks(dropout):
        return None
    return base, lora_a, lora_b, float(layer.scaling[adapter]), dropout_p


def _supports_fused_peft_linear(layer: nn.Module, x: torch.Tensor, args: tuple, kwargs: dict) -> bool:
    return _resolve_fused_peft_linear(layer, x, args, kwargs) is not None


def _build_fused_peft_lora_forward(orig_forward):
    @functools.wraps(orig_forward)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        resolved = _resolve_fused_peft_linear(self, x, args, kwargs)
        if resolved is None:
            return orig_forward(self, x, *args, **kwargs)
        base, lora_a, lora_b, scaling, dropout_p = resolved
        return _FusedLoraLinearFunction.apply(
            x,
            base.weight,
            base.bias,
            lora_a.weight,
            lora_b.weight,
            scaling,
            dropout_p,
            bool(self.training),
        )

    return forward


def _zero_centered_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    return zero_centered_rmsnorm(hidden_states, self.weight, float(eps))


def _native_llama_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    weight = self.weight
    if weight.dtype == hidden_states.dtype:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, float(eps))
    if not weight.requires_grad:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight.to(hidden_states.dtype), float(eps))
    normed = F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, float(eps))
    return (weight * normed).to(hidden_states.dtype)


def _is_zero_centered_norm_instance(module: nn.Module) -> bool:
    name = type(module).__name__
    if name in _ZERO_CENTERED_NORM_NAMES:
        return True
    return (
        name == "LigerRMSNorm"
        and getattr(module, "offset", 0.0) == 1.0
        and getattr(module, "casting_mode", None) == "gemma"
        and getattr(module, "elementwise_affine", True)
    )


def _is_qwen3_llama_norm_instance(module: nn.Module) -> bool:
    name = type(module).__name__
    if name in _QWEN3_LLAMA_NORM_NAMES:
        return True
    return (
        name == "LigerRMSNorm"
        and getattr(module, "offset", 0.0) == 0.0
        and getattr(module, "casting_mode", None) == "llama"
        and getattr(module, "elementwise_affine", True)
    )


def _is_rebindable_norm(module: nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1 or not weight.is_cuda:
        return False
    if _is_dtensor(weight) or _has_forward_hooks(module):
        return False
    return getattr(module, "variance_epsilon", None) is not None or getattr(module, "eps", None) is not None


def _ensure_post_liger_compacted_flce(model: nn.Module) -> None:
    """Re-install compacted FLCE on CausalLM/CG classes if Liger replaced ``forward`` after ``apply_family_patches``."""
    for cls, builder in (
        (qwen3_modeling.Qwen3ForCausalLM, _build_qwen3_causal_lm_forward),
        (qwen3_5_moe_modeling.Qwen3_5MoeForConditionalGeneration, _build_qwen3_5_moe_cg_forward),
        (qwen3_5_moe_modeling.Qwen3_5MoeForCausalLM, _build_qwen3_5_moe_causal_lm_forward),
    ):
        if isinstance(model, cls) and not getattr(cls.forward, "_halo_compacted_flce", False):
            patch_layer_forward(cls, builder(cls.forward))


def rebind_qwen3_5_and_qwen3_norms(model: nn.Module) -> tuple[int, int]:
    """Post-load norm rebinding running after Liger and ``from_pretrained``: rebinds Qwen3.5 zero-centered RMSNorms
    to single-pass Triton :func:`zero_centered_rmsnorm`, rebinds Qwen3 / Qwen3.5 llama-mode RMSNorms (both HF and
    ``LigerRMSNorm``) to single-pass C++ ``F.rms_norm``, and restores compacted FLCE if Liger overwrote ``forward``.
    Returns ``(zero_centered_count, native_llama_count)``."""
    _ensure_post_liger_compacted_flce(model)
    model_types = set(config_model_types(getattr(model, "config", None)))
    is_qwen3_5 = any(mt.startswith("qwen3_5") for mt in model_types)
    is_qwen3 = "qwen3" in model_types
    zero_centered = 0
    native_llama = 0
    for module in model.modules():
        if not _is_rebindable_norm(module):
            continue
        if _is_zero_centered_norm_instance(module) and (
            is_qwen3_5 or type(module).__name__ in _ZERO_CENTERED_NORM_NAMES
        ):
            module.forward = functools.partial(_zero_centered_rmsnorm_forward, module)
            zero_centered += 1
        elif (is_qwen3 or is_qwen3_5) and _is_qwen3_llama_norm_instance(module):
            module.forward = functools.partial(_native_llama_rmsnorm_forward, module)
            native_llama += 1
    if (zero_centered or native_llama) and is_global_main_process():
        logger.info(
            f"Rebound norms post-load: {zero_centered} zero-centered Triton RMSNorm(s), "
            f"{native_llama} native F.rms_norm(s)"
        )
    return zero_centered, native_llama


def _warm_gdn_gate_and_beta(
    num_v_heads: int, dtype: torch.dtype, gate_param_dtype: torch.dtype, device: torch.device
) -> None:
    """Compile fla's fused GDN gate+cumsum (dense/varlen, RCP_LN2 scale), gate backward, and beta sigmoid fwd+bwd."""
    g_raw = torch.zeros((1, _GDN_CHUNK_SIZE, num_v_heads), device=device, dtype=dtype)
    a_log = torch.zeros((num_v_heads,), device=device, dtype=gate_param_dtype)
    dt_bias = torch.ones((num_v_heads,), device=device, dtype=gate_param_dtype)
    cu = torch.tensor([0, _GDN_CHUNK_SIZE], device=device, dtype=torch.int64)
    ci = fla_index.prepare_chunk_indices(cu, _GDN_CHUNK_SIZE)
    for bounds, indices in ((None, None), (cu, ci)):
        out = fla_gdn_gate.gdn_gate_chunk_cumsum(
            g=g_raw,
            A_log=a_log,
            chunk_size=_GDN_CHUNK_SIZE,
            scale=_RCP_LN2,
            dt_bias=dt_bias,
            cu_seqlens=bounds,
            chunk_indices=indices,
        )
        fla_gdn_gate.gdn_gate_bwd(g=g_raw, A_log=a_log, dt_bias=dt_bias, dyg=out)
    b_raw = torch.zeros((1, _GDN_CHUNK_SIZE, num_v_heads), device=device, dtype=dtype, requires_grad=True)
    beta = fla_common_gate.fused_beta_sigmoid(b_raw, scale=1.0)
    beta.sum().backward()


def _warm_zero_centered_norm(dim: int, x_dtype: torch.dtype, w_dtype: torch.dtype, device: torch.device) -> None:
    x = torch.zeros((4, dim), device=device, dtype=x_dtype, requires_grad=True)
    w = torch.zeros((dim,), device=device, dtype=w_dtype, requires_grad=True)
    zero_centered_rmsnorm(x, w, 1e-6).sum().backward()


def _warm_partial_rope_and_gate(head_dim: int, rotary_dim: int, dtype: torch.dtype, device: torch.device) -> None:
    q = torch.zeros((1, 2, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, 1, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 4, rotary_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 4, rotary_dim), device=device, dtype=dtype)
    qo, ko = partial_rope(q, k, cos, sin, unsqueeze_dim=1)
    (qo.sum() + ko.sum()).backward()

    attn_out = torch.zeros((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    gate_buf = torch.zeros((1, 4, 2, head_dim * 2), device=device, dtype=dtype, requires_grad=True)
    _, gate = torch.chunk(gate_buf, 2, dim=-1)
    gated_attn_output(attn_out, gate).sum().backward()


def warm_qwen3_5_kernels(model: nn.Module) -> None:
    """Rank-local warmup of fused GDN gate/beta/L2Norm (with constant-NB patched on CUDA GDN models), single-pass
    zero-centered RMSNorm, and partial-RoPE / gated attention output kernels so no step compiles mid-run."""
    gdn_gate_layouts: set[tuple[int, torch.dtype, torch.dtype, torch.device]] = set()
    l2norm_layouts: set[tuple[int, torch.device]] = set()
    norm_layouts: set[tuple[int, torch.dtype, torch.dtype, torch.device]] = set()
    attn_layouts: set[tuple[int, int, torch.dtype, torch.device]] = set()

    text_cfg = text_config(getattr(model, "config", None))
    rope_params = getattr(text_cfg, "rope_parameters", None) or {}
    partial_factor = float(rope_params.get("partial_rotary_factor", 1.0))

    for module in model.modules():
        if hasattr(module, "head_k_dim") and hasattr(module, "num_v_heads") and hasattr(module, "A_log"):
            params = list(module.parameters())
            if params and params[0].device.type == "cuda":
                device = params[0].device
                dtype = next(
                    (p.dtype for p in params if p.ndim >= 2 and p.dtype in _TRITON_WARM_DTYPES), torch.bfloat16
                )
                gate_dtype = module.A_log.dtype if module.A_log.dtype in _TRITON_WARM_DTYPES else torch.float32
                l2norm_layouts.add((int(module.head_k_dim), device))
                gdn_gate_layouts.add((int(module.num_v_heads), dtype, gate_dtype, device))
                if dtype == torch.float32 or gate_dtype == torch.float32:
                    gdn_gate_layouts.add((int(module.num_v_heads), torch.bfloat16, gate_dtype, device))
                    gdn_gate_layouts.add((int(module.num_v_heads), torch.bfloat16, torch.bfloat16, device))

        if _is_rebindable_norm(module) and _is_zero_centered_norm_instance(module):
            w = module.weight
            dim = int(w.shape[0])
            norm_layouts.add((dim, w.dtype, w.dtype, w.device))
            if w.dtype == torch.float32:
                norm_layouts.add((dim, torch.bfloat16, torch.float32, w.device))
                norm_layouts.add((dim, torch.bfloat16, torch.bfloat16, w.device))

        if type(module).__name__ in _QWEN3_5_ATTN_NAMES:
            q_proj = getattr(module, "q_proj", None)
            w = getattr(q_proj, "weight", None)
            if isinstance(w, torch.Tensor) and w.is_cuda:
                head_dim = int(module.head_dim)
                rotary_dim = int(head_dim * partial_factor)
                if rotary_dim > 0 and rotary_dim % 2 == 0:
                    attn_layouts.add((head_dim, rotary_dim, w.dtype, w.device))
                    if w.dtype == torch.float32:
                        attn_layouts.add((head_dim, rotary_dim, torch.bfloat16, w.device))

    if l2norm_layouts:
        patch_fla_l2norm_nb()
        if not uses_fla_l2norm_fixed_nb():
            for width, device in sorted(l2norm_layouts, key=str):
                warm_fla_l2norm_layout(width, device)

    for num_v_heads, dtype, gate_dtype, device in sorted(gdn_gate_layouts, key=str):
        _warm_gdn_gate_and_beta(num_v_heads, dtype, gate_dtype, device)

    for dim, x_dtype, w_dtype, device in sorted(norm_layouts, key=str):
        _warm_zero_centered_norm(dim, x_dtype, w_dtype, device)

    for head_dim, rotary_dim, dtype, device in sorted(attn_layouts, key=str):
        _warm_partial_rope_and_gate(head_dim, rotary_dim, dtype, device)

    model_types = set(config_model_types(getattr(model, "config", None)))
    if "qwen3" in model_types or any(mt.startswith("qwen3_5") for mt in model_types):
        lm_head = getattr(model, "lm_head", None)
        w = getattr(lm_head, "weight", None)
        if isinstance(lm_head, nn.Linear) and isinstance(w, torch.Tensor) and w.is_cuda and not _is_dtensor(w):
            ce_dtypes = {torch.bfloat16} if w.dtype == torch.float32 else {w.dtype}
            if w.dtype == torch.float32:
                ce_dtypes.add(torch.float32)
            for ce_dtype in sorted(ce_dtypes, key=str):
                warm_compacted_ce_kernels(w.device, ce_dtype, vocab_size=int(w.shape[0]))


def apply_qwen3_5_patches() -> None:
    """Install Qwen3.5 (dense and MoE) runtime patches: compacted FLCE on MoE heads, fused GDN gate/beta/memo,
    single-pass partial-RoPE, and fused strided gated attention output. Idempotent."""
    if "qwen3_5" in _patched_families:
        return
    patch_layer_forward(
        qwen3_5_moe_modeling.Qwen3_5MoeForConditionalGeneration,
        _build_qwen3_5_moe_cg_forward(qwen3_5_moe_modeling.Qwen3_5MoeForConditionalGeneration.forward),
    )
    patch_layer_forward(
        qwen3_5_moe_modeling.Qwen3_5MoeForCausalLM,
        _build_qwen3_5_moe_causal_lm_forward(qwen3_5_moe_modeling.Qwen3_5MoeForCausalLM.forward),
    )
    patch_layer_forward(
        qwen3_5_moe_modeling.Qwen3_5MoeGatedDeltaNet,
        _build_fused_gdn_forward(qwen3_5_moe_modeling, qwen3_5_moe_modeling.Qwen3_5MoeGatedDeltaNet.forward),
    )
    patch_layer_forward(
        qwen3_5_modeling.Qwen3_5GatedDeltaNet,
        _build_fused_gdn_forward(qwen3_5_modeling, qwen3_5_modeling.Qwen3_5GatedDeltaNet.forward),
    )
    qwen3_5_moe_modeling.apply_rotary_pos_emb = partial_rope
    qwen3_5_modeling.apply_rotary_pos_emb = partial_rope
    patch_layer_forward(
        qwen3_5_moe_modeling.Qwen3_5MoeAttention,
        _build_fused_qwen3_5_attn_forward(qwen3_5_moe_modeling, qwen3_5_moe_modeling.Qwen3_5MoeAttention.forward),
    )
    patch_layer_forward(
        qwen3_5_modeling.Qwen3_5Attention,
        _build_fused_qwen3_5_attn_forward(qwen3_5_modeling, qwen3_5_modeling.Qwen3_5Attention.forward),
    )
    _patched_families.add("qwen3_5")
    if is_global_main_process():
        logger.info("Patched Qwen3.5 (compacted FLCE, fused GDN gate/beta/memo, partial RoPE, gated attn output)")


def apply_qwen3_patches() -> None:
    """Install Qwen3 runtime patches: compacted FLCE on ``Qwen3ForCausalLM`` and zero-cast bf16 ``fused_lora_linear``
    on PEFT LoRA linear projections. Idempotent."""
    if "qwen3" in _patched_families:
        return
    patch_layer_forward(
        qwen3_modeling.Qwen3ForCausalLM,
        _build_qwen3_causal_lm_forward(qwen3_modeling.Qwen3ForCausalLM.forward),
    )
    patch_layer_forward(
        peft_lora_layer.Linear,
        _build_fused_peft_lora_forward(peft_lora_layer.Linear.forward),
    )
    _patched_families.add("qwen3")
    if is_global_main_process():
        logger.info("Patched Qwen3 (compacted FLCE, zero-cast bf16 fused LoRA linear)")
