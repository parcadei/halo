"""Runtime optimizations for Qwen3.5 (dense and MoE) and Qwen3: compacted fused linear cross-entropy, fused GDN
gate/cumsum/beta-sigmoid with memoized chunk indices and single-pass QKV split, Hopper-verified FA3 dispatch on
head_dim=256, single-pass zero-centered and native RMSNorm rebinding, fused partial-RoPE and gated attention output,
zero-extra-VRAM packed frozen-base LoRA linear, and full-SFT fused shared-input linear groups."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import math
import os
import threading
from types import ModuleType
from typing import Any

import peft.tuners.lora.layer as peft_lora_layer
import torch
import torch.distributed as dist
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
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention as fa_integrations
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeCausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.distributed.expert_parallel.moe_layer.grad_sync import should_sync_gradients
from halo.distributed.expert_parallel.moe_layer.layer import _SHARED_OVERLAP_ENABLED
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.compacted_ce import (
    compacted_linear_cross_entropy,
    run_static_compacted_ce,
    warm_compacted_ce_kernels,
)
from halo.kernels.dense_swiglu_quack_epilogue import (
    try_fused_dense_swiglu_mlp,
    warm_dense_swiglu_quack_epilogue,
)
from halo.kernels.fla_launch import (
    patch_fla_l2norm_nb,
    uses_fla_l2norm_fixed_nb,
    warm_fla_l2norm_layout,
)
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.fused_add_rmsnorm import fused_add_rmsnorm, warm_fused_add_rmsnorm_kernels
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.fused_grad_norm import (
    fused_grad_norm_enabled,
    fused_grad_norm_sq,
    warm_fused_grad_norm_kernels,
)
from halo.kernels.fused_qkv_qk_rope import fused_qkv_qk_norm_rope, warm_fused_qkv_qk_norm_rope_kernels
from halo.kernels.gdn_ops import split_qkv_contiguous, warm_gdn_ops_kernels
from halo.kernels.gdn_persistent import (
    persistent_gated_delta_rule,
    supports_persistent_gdn,
    warm_persistent_gdn_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.sm90_fp8 import try_sm90_rowwise_fp8_swiglu_mlp
from halo.kernels.packed_lora import (
    _FusedSingleLoraLinear,
    fused_single_lora_linear,
    try_fused_multi_linear,
    try_fused_packed_lora_linear,
    warm_packed_lora_kernels,
)
from halo.kernels.partial_rope import gated_attn_output, partial_rope
from halo.kernels.qwen3_5_sonic_moe import (
    qwen3_5_split_sandwich_enabled,
    qwen3_5_split_sandwich_moe_forward,
    run_qwen3_5_sonic_moe,
    supports_qwen3_5_sonic_moe,
    warm_qwen3_5_sonic_moe_kernels,
)
from halo.kernels.zero_centered_rmsnorm import zero_centered_rmsnorm
from halo.models.attention.packed_position_ids import get_stashed_position_ids
from halo.models.attention.selection import (
    _flash_build_imports,
    flash_attention_deterministic,
    flash_kernel,
)
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.causal_batch import (
    CAUSAL_BATCH_KEY,
    causal_batch_metadata_enabled,
    is_uniform_causal_layout,
    resolve_causal_targets,
)
from halo.models.cuda_graph_blocks import (
    active_static_graph_runner,
    backbone_cuda_graph_enabled,
    get_or_create_backbone_graph_runner,
    get_or_create_monolithic_graph_runner,
    get_or_create_static_graph_runner,
    has_only_input_require_grads_hook,
    monolithic_cuda_graph_enabled,
    monolithic_cuda_graph_max_tokens,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.introspection.config_access import config_model_types, text_config
from halo.models.tape_sac import (
    TIER_2,
    active_tape_sac_region,
    can_subblock_checkpoint,
    current_layer_sac_offload,
    current_layer_sac_state,
    get_or_create_tape_sac_controller,
    is_active_all_tier_0,
    layer_sac_context,
    register_tape_sac_replay,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.optimizers.adamw_bf16 import flush_model_pipelined_optimizers, wait_pipelined_expert_module
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GDN_CHUNK_SIZE = 64
_RCP_LN2 = 1.0 / math.log(2.0)
_GDN_PASSTHROUGH_KWARGS = ("scale", "state_v_first", "cu_seqlens_cpu", "chunk_indices", "cp_context", "chunk_size")
_LORA_FAST_DTYPES = (torch.bfloat16, torch.float16)
_ZERO_CENTERED_NORM_NAMES = frozenset({"LigerRMSNormForQwen3Next", "Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"})
_QWEN3_LLAMA_NORM_NAMES = frozenset({"Qwen3RMSNorm"})
_QWEN3_5_ATTN_NAMES = frozenset({"Qwen3_5Attention", "Qwen3_5MoeAttention"})
_SWIGLU_MLP_NAMES = frozenset({"LigerSwiGLUMLP", "LigerQwen3MoeSwiGLUMLP", "Qwen3MLP", "Qwen3_5MLP", "Qwen3_5MoeMLP"})
_TRITON_WARM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SILU_COMBINE = GluCombine.silu()
_USE_TOP_LEFT_MASK = flash_utils.flash_attn_supports_top_left_mask()
_HOPPER_FA3_MAX_ERR = 2.5e-2
_HOPPER_FA3_VERIFIED: dict[tuple[int, torch.dtype, int], bool] = {}
_SHARED_OVERLAP_STREAMS: dict[int, torch.cuda.Stream] = {}
_SHARED_READY_EVENTS: dict[int, torch.cuda.Event] = {}

_FusedLoraLinearFunction = _FusedSingleLoraLinear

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
        kwargs.pop(CAUSAL_BATCH_KEY, None)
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


def _log_monolithic_decline_once(model: nn.Module, reason: str) -> None:
    if getattr(model, "_halo_monolithic_decline_logged", False):
        return
    model._halo_monolithic_decline_logged = True
    if is_global_main_process():
        logger.info(f"MonolithicFullIterGraphRunner declined for Qwen3: {reason}")


def _try_run_monolithic_qwen3_step(
    model: nn.Module,
    *,
    input_ids: torch.LongTensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    inputs_embeds: torch.Tensor | None,
    labels: torch.LongTensor | None,
    shift_labels: torch.Tensor | None,
    use_cache: bool | None,
    num_items_in_batch,
    return_token_accuracy: bool,
    use_token_scaling: bool,
    ignore_index: int,
    label_smoothing: float,
    call_kwargs: dict,
    precomputed_shifted: torch.Tensor | None = None,
    causal_metadata: object | None = None,
):
    """Run an entire single-GPU Qwen3 causal-LM step through 2 monolithic CUDA graphs (``Fwd+CE``, ``Bwd``) when
    eligible (plain uniform causal batch, ``B*S <= 4096``, frozen embed & lm_head, all Tier-0, zero hooks), or return
    ``None`` to fall back seamlessly to chained layer graphs / eager."""
    if not monolithic_cuda_graph_enabled() or not model.training or not torch.is_grad_enabled():
        return None
    runner = get_or_create_monolithic_graph_runner(model)
    if runner._disabled or runner._failed:
        return None
    if input_ids is None or inputs_embeds is not None or cache is not None or bool(use_cache):
        return None
    if not input_ids.is_cuda or input_ids.ndim != 2:
        return None
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz <= 0 or seq_len <= 0 or (bsz * seq_len) > monolithic_cuda_graph_max_tokens():
        return None
    if label_smoothing != 0.0 or use_token_scaling:
        _log_monolithic_decline_once(
            model, f"label_smoothing={label_smoothing}, use_token_scaling={use_token_scaling}"
        )
        return None
    if call_kwargs.get("output_hidden_states", False) or call_kwargs.get("output_attentions", False):
        return None

    target_src = shift_labels if shift_labels is not None else labels
    if target_src is None or target_src.numel() != input_ids.numel():
        return None
    if shift_labels is None and labels is not None and tuple(labels.shape) != tuple(input_ids.shape):
        return None

    backbone = getattr(model, "model", None)
    if not isinstance(backbone, qwen3_modeling.Qwen3Model) or getattr(backbone, "has_sliding_layers", False):
        return None
    layers = list(getattr(backbone, "layers", ()))
    if not layers or not _supports_qwen3_static_graphs(layers):
        _log_monolithic_decline_once(model, "layers_not_static_graph_eligible")
        return None

    # Check TapeSAC Tier-0 eligibility BEFORE any GPU sync (e.g. _is_plain_uniform_causal_batch) so Steps 1-2
    # calibration and checkpointed regimes pay zero extra host-device syncs.
    ctrl = get_or_create_tape_sac_controller(backbone)
    if ctrl.calibrated:
        all_t0 = bool(
            ctrl.plan is not None and len(ctrl.plan.tiers) == len(layers) and all(t == 0 for t in ctrl.plan.tiers)
        )
    elif getattr(backbone, "gradient_checkpointing", False) or any(
        bool(getattr(ly, "gradient_checkpointing", False)) for ly in layers
    ):
        all_t0 = False
    else:
        all_t0 = True
    if not all_t0:
        if runner.is_captured:
            runner.invalidate(abandon_current=True)
        return None

    embed_tokens = getattr(backbone, "embed_tokens", None)
    rotary_emb = getattr(backbone, "rotary_emb", None)
    final_norm = getattr(backbone, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if (
        not isinstance(embed_tokens, nn.Embedding)
        or embed_tokens.weight.requires_grad
        or not has_only_input_require_grads_hook(embed_tokens)
        or not isinstance(lm_head, nn.Linear)
        or lm_head.bias is not None
        or lm_head.weight.requires_grad
        or _has_any_hooks(lm_head)
        or rotary_emb is None
        or final_norm is None
        or _has_any_hooks(rotary_emb)
        or _has_any_hooks(final_norm)
    ):
        reasons = []
        if not isinstance(embed_tokens, nn.Embedding) or embed_tokens.weight.requires_grad:
            reasons.append("embed_trainable_or_non_embedding")
        elif not has_only_input_require_grads_hook(embed_tokens):
            reasons.append("embed_non_trivial_hooks")
        if not isinstance(lm_head, nn.Linear) or lm_head.bias is not None or lm_head.weight.requires_grad:
            reasons.append("lm_head_trainable_or_bias")
        elif _has_any_hooks(lm_head):
            reasons.append("lm_head_hooks")
        if rotary_emb is None or final_norm is None or _has_any_hooks(rotary_emb) or _has_any_hooks(final_norm):
            reasons.append("rotary_or_norm_hooks")
        _log_monolithic_decline_once(model, ",".join(reasons) or "module_guard")
        runner._disabled = True
        return None

    probe_t = embed_tokens.weight.new_empty((1,))
    for ly in layers:
        if not _can_use_direct_bshd_fa_for_qwen3(ly.self_attn, probe_t, None, call_kwargs):
            _log_monolithic_decline_once(model, "attn_not_direct_bshd_fa")
            return None

    if not _is_plain_uniform_causal_batch(
        layers, bsz, seq_len, attention_mask, position_ids, call_kwargs, causal_metadata=causal_metadata
    ):
        _log_monolithic_decline_once(model, "batch_not_plain_uniform_causal")
        return None

    out = runner.try_run_step(
        layers=layers,
        embed_tokens=embed_tokens,
        rotary_emb=rotary_emb,
        final_norm=final_norm,
        lm_head=lm_head,
        input_ids=input_ids,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=return_token_accuracy,
        all_tier_0=all_t0,
        tape_sac_calibrated=bool(ctrl.calibrated),
        run_full_layer_fn=_run_qwen3_full_layer_dense_fa,
        run_static_ce_fn=run_static_compacted_ce,
        precomputed_shifted=precomputed_shifted,
    )
    if out is None:
        return None
    loss, token_accuracy = out
    result = CausalLMOutputWithPast(
        loss=loss,
        logits=None,
        hidden_states=None,
        attentions=None,
    )
    if token_accuracy is not None:
        result["token_accuracy"] = token_accuracy
    return result


def _log_backbone_decline_once(model: nn.Module, reason: str) -> None:
    if getattr(model, "_halo_backbone_decline_logged", False):
        return
    model._halo_backbone_decline_logged = True
    if is_global_main_process():
        logger.info(f"BackboneGraphRunner declined for Qwen3: {reason}")


def _try_run_backbone_qwen3_step(
    model: nn.Module,
    *,
    input_ids: torch.LongTensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    inputs_embeds: torch.Tensor | None,
    labels: torch.LongTensor | None,
    shift_labels: torch.Tensor | None,
    use_cache: bool | None,
    call_kwargs: dict,
    causal_metadata: object | None = None,
) -> torch.Tensor | None:
    """Run the Qwen3 backbone (``embed -> L full layers -> final_norm``) through 2 CUDA graphs (Fwd, Bwd), leaving
    compacted cross-entropy eager outside the graph (supports full-SFT, ``B*S > 4096``, ``label_smoothing > 0``, and
    ``use_token_scaling=True``)."""
    if not backbone_cuda_graph_enabled() or not model.training or not torch.is_grad_enabled():
        return None
    runner = get_or_create_backbone_graph_runner(model)
    if runner._disabled or runner._failed:
        return None
    if input_ids is None or inputs_embeds is not None or cache is not None or bool(use_cache):
        return None
    if not input_ids.is_cuda or input_ids.ndim != 2:
        return None
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz <= 0 or seq_len <= 0:
        return None
    if call_kwargs.get("output_hidden_states", False) or call_kwargs.get("output_attentions", False):
        return None

    target_src = shift_labels if shift_labels is not None else labels
    if target_src is None or target_src.numel() != input_ids.numel():
        return None

    backbone = getattr(model, "model", None)
    if not isinstance(backbone, qwen3_modeling.Qwen3Model) or getattr(backbone, "has_sliding_layers", False):
        return None
    layers = list(getattr(backbone, "layers", ()))
    if not layers or not _supports_qwen3_static_graphs(layers):
        _log_backbone_decline_once(model, "layers_not_static_graph_eligible")
        return None

    ctrl = get_or_create_tape_sac_controller(backbone)
    if ctrl.calibrated:
        all_t0 = bool(
            ctrl.plan is not None and len(ctrl.plan.tiers) == len(layers) and all(t == 0 for t in ctrl.plan.tiers)
        )
    elif getattr(backbone, "gradient_checkpointing", False) or any(
        bool(getattr(ly, "gradient_checkpointing", False)) for ly in layers
    ):
        all_t0 = False
    else:
        all_t0 = True
    if not all_t0:
        if runner.is_captured:
            runner.invalidate(abandon_current=True)
        return None

    embed_tokens = getattr(backbone, "embed_tokens", None)
    rotary_emb = getattr(backbone, "rotary_emb", None)
    final_norm = getattr(backbone, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if (
        not isinstance(embed_tokens, nn.Embedding)
        or not has_only_input_require_grads_hook(embed_tokens)
        or not isinstance(lm_head, nn.Linear)
        or lm_head.bias is not None
        or rotary_emb is None
        or final_norm is None
        or _has_any_hooks(rotary_emb)
        or _has_any_hooks(final_norm)
    ):
        _log_backbone_decline_once(model, "module_guard")
        runner._disabled = True
        return None

    probe_t = embed_tokens.weight.new_empty((1,))
    for ly in layers:
        if not _can_use_direct_bshd_fa_for_qwen3(ly.self_attn, probe_t, None, call_kwargs):
            _log_backbone_decline_once(model, "attn_not_direct_bshd_fa")
            return None

    if not _is_plain_uniform_causal_batch(
        layers, bsz, seq_len, attention_mask, position_ids, call_kwargs, causal_metadata=causal_metadata
    ):
        _log_backbone_decline_once(model, "batch_not_plain_uniform_causal")
        return None

    embed_w = embed_tokens.weight
    tied_embed_weight = (
        embed_w
        if (embed_w.requires_grad and (embed_w is lm_head.weight or embed_w.data_ptr() == lm_head.weight.data_ptr()))
        else None
    )
    return runner.try_run_backbone(
        layers=layers,
        embed_tokens=embed_tokens,
        rotary_emb=rotary_emb,
        final_norm=final_norm,
        input_ids=input_ids,
        tied_embed_weight=tied_embed_weight,
        all_tier_0=all_t0,
        tape_sac_calibrated=bool(ctrl.calibrated),
        run_full_layer_fn=_run_qwen3_full_layer_dense_fa,
    )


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

    metadata = call_kwargs.pop(CAUSAL_BATCH_KEY, None)
    active_metadata = metadata if (not is_moe and metadata is not None and causal_batch_metadata_enabled()) else None
    targets = None
    if active_metadata is not None and shift_labels is None and inputs_embeds is None:
        targets = resolve_causal_targets(active_metadata, labels, input_ids, ignore_index)

    if not is_moe:
        monolithic = _try_run_monolithic_qwen3_step(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            shift_labels=shift_labels,
            use_cache=use_cache,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
            use_token_scaling=use_token_scaling,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            call_kwargs=call_kwargs,
            precomputed_shifted=targets[0] if targets is not None else None,
            causal_metadata=active_metadata,
        )
        if monolithic is not None:
            return monolithic

    target_src = shift_labels if shift_labels is not None else labels
    shift_labels_1d = valid_idx = valid_targets = None
    if targets is not None:
        shifted, valid_idx = targets
        shift_labels_1d = shifted.flatten()
        valid_targets = shift_labels_1d.index_select(0, valid_idx)
    elif target_src is not None and target_src.is_cuda:
        shift_labels_1d, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)

    backbone_hidden = None
    if not is_moe:
        backbone_hidden = _try_run_backbone_qwen3_step(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            shift_labels=shift_labels,
            use_cache=use_cache,
            call_kwargs=call_kwargs,
            causal_metadata=active_metadata,
        )

    if backbone_hidden is not None:
        hidden_states = backbone_hidden
        outputs = None
    else:
        if is_moe:
            call_kwargs["output_router_logits"] = False
        if active_metadata is not None and getattr(type(self.model).forward, "_halo_causal_batch_metadata", False):
            call_kwargs[CAUSAL_BATCH_KEY] = active_metadata
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **call_kwargs,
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
            assert outputs is not None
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
            **(_output_cache_kwargs(CausalLMOutputWithPast, outputs) if outputs is not None else {}),
            hidden_states=outputs.hidden_states if outputs is not None else None,
            attentions=outputs.attentions if outputs is not None else None,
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
        assert outputs is not None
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
            **(_output_cache_kwargs(CausalLMOutputWithPast, outputs) if outputs is not None else {}),
            hidden_states=outputs.hidden_states if outputs is not None else None,
            attentions=outputs.attentions if outputs is not None else None,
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
        kwargs.pop(CAUSAL_BATCH_KEY, None)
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
            kwargs.pop(CAUSAL_BATCH_KEY, None)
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
    forward._halo_causal_batch_metadata = True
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

        projs = (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
        projected = try_fused_packed_lora_linear(
            self, "_halo_packed_gdn_in_proj", projs, hidden_states, contiguous_outputs=True
        )
        if projected is None:
            projected = try_fused_multi_linear(projs, hidden_states)
        if projected is not None:
            mixed_qkv_raw, z_raw, b, a = projected
        else:
            mixed_qkv_raw = self.in_proj_qkv(hidden_states)
            z_raw = self.in_proj_z(hidden_states)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

        mixed_qkv = mixed_qkv_raw.transpose(1, 2)
        z = z_raw.reshape(batch_size, seq_len, -1, self.head_v_dim)

        mixed_qkv = modeling_module.causal_conv1d_fn(
            mixed_qkv,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            activation=self.activation,
            **kwargs,
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)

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

        use_persistent = os.environ.get("HALO_GDN_PERSISTENT", "1").strip().lower() not in {
            "0",
            "false",
            "off",
        } and supports_persistent_gdn(
            mixed_qkv,
            a,
            b,
            self.A_log,
            self.dt_bias,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            chunk_size=int(chunk_size),
            state_v_first=bool(gdn_kwargs.get("state_v_first", False)),
            allow_neg_eigval=bool(kwargs.get("allow_neg_eigval", False)),
            cp_context=gdn_kwargs.get("cp_context"),
        )
        if use_persistent:
            _, save_h = current_layer_sac_state()
            offload_h, offload_pool, offload_layer_idx = current_layer_sac_offload()
            core_attn_out = persistent_gated_delta_rule(
                mixed_qkv,
                a,
                b,
                self.A_log,
                self.dt_bias,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                scale=gdn_kwargs.get("scale"),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=gdn_kwargs.get("cu_seqlens_cpu"),
                chunk_indices=gdn_kwargs.get("chunk_indices"),
                save_h=save_h,
                offload_pool=(offload_pool if offload_h else None),
                offload_layer_idx=offload_layer_idx,
            )
        else:
            query, key, value = split_qkv_contiguous(
                mixed_qkv, self.key_dim, self.value_dim, self.head_k_dim, self.head_v_dim
            )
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


def _reference_varlen_causal_attn_fp32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: tuple[int, ...], scale: float
) -> torch.Tensor:
    """Exact fp32 segmented causal GQA reference for the Hopper FA3 live verification probe."""
    hq, hk = q.shape[1], k.shape[1]
    rep = hq // hk
    outs: list[torch.Tensor] = []
    off = 0
    for seg_len in lengths:
        qs = q[off : off + seg_len].float().transpose(0, 1)
        ks = k[off : off + seg_len].float().transpose(0, 1).repeat_interleave(rep, dim=0)
        vs = v[off : off + seg_len].float().transpose(0, 1).repeat_interleave(rep, dim=0)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
        causal = torch.ones((seg_len, seg_len), device=q.device, dtype=torch.bool).tril()
        probs = scores.masked_fill(~causal.unsqueeze(0), float("-inf")).softmax(dim=-1)
        outs.append(torch.matmul(probs, vs).transpose(0, 1))
        off += seg_len
    return torch.cat(outs, dim=0)


def _probe_hopper_fa3(head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Verify on live Hopper silicon that installed ``flash_attention_3`` executes varlen causal fwd+bwd at
    ``head_dim`` and matches an fp32 reference within tight bf16 tolerance before allowing FA2->FA3 dispatch."""
    if device.type != "cuda" or dtype not in _LORA_FAST_DTYPES or not 0 < head_dim <= 256:
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(head_dim), dtype, int(dev_idx))
    cached = _HOPPER_FA3_VERIFIED.get(key)
    if cached is not None:
        return cached
    if not is_hopper_gpu() or not _flash_build_imports("flash_attention_3"):
        _HOPPER_FA3_VERIFIED[key] = False
        return False

    lengths = (10, 6)
    total_s = sum(lengths)
    hq, hk = 4, 2
    scale = head_dim**-0.5
    ok = False
    try:
        fa3_varlen = flash_kernel("flash_attention_3", varlen=True)
        with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
            gen = torch.Generator(device="cpu").manual_seed(0)
            q_base = (torch.randn((total_s, hq, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(
                device=device, dtype=dtype
            )
            k_base = (torch.randn((total_s, hk, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(
                device=device, dtype=dtype
            )
            v_base = (torch.randn((total_s, hk, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(
                device=device, dtype=dtype
            )
            dout = (torch.randn((total_s, hq, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(
                device=device, dtype=dtype
            )
            cu = torch.tensor([0, lengths[0], total_s], device=device, dtype=torch.int32)

            q_fa3 = q_base.clone().detach().requires_grad_(True)
            k_fa3 = k_base.clone().detach().requires_grad_(True)
            v_fa3 = v_base.clone().detach().requires_grad_(True)
            out_fa3 = fa3_varlen(
                q_fa3,
                k_fa3,
                v_fa3,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max(lengths),
                max_seqlen_k=max(lengths),
                causal=True,
                softmax_scale=scale,
            )
            if isinstance(out_fa3, tuple):
                out_fa3 = out_fa3[0]
            out_fa3.backward(dout)

            q_ref = q_base.clone().detach().float().requires_grad_(True)
            k_ref = k_base.clone().detach().float().requires_grad_(True)
            v_ref = v_base.clone().detach().float().requires_grad_(True)
            out_ref = _reference_varlen_causal_attn_fp32(q_ref, k_ref, v_ref, lengths, scale)
            out_ref.backward(dout.float())

            pairs = (
                (out_fa3, out_ref),
                (q_fa3.grad, q_ref.grad),
                (k_fa3.grad, k_ref.grad),
                (v_fa3.grad, v_ref.grad),
            )
            ok = all(
                got is not None
                and torch.isfinite(got).all().item()
                and (got.float() - ref.float()).abs().max().item() <= _HOPPER_FA3_MAX_ERR
                for got, ref in pairs
            )
    except Exception as exc:
        if is_global_main_process():
            logger.warning(
                f"Hopper FA3 head_dim={head_dim} ({dtype}) probe failed ({type(exc).__name__}: {exc}); "
                "keeping flash_attention_2."
            )
        ok = False

    _HOPPER_FA3_VERIFIED[key] = ok
    if ok and is_global_main_process():
        logger.info(
            f"Verified Hopper flash_attention_3 for head_dim={head_dim} ({dtype}) varlen fwd+bwd; "
            "routing Qwen3.5 full-attention layers to FA3."
        )
    return ok


def _can_use_hopper_fa3_for_qwen3_5(
    module: nn.Module,
    hidden_states: torch.Tensor,
    cache,
    dropout: float,
    kwargs: dict,
) -> bool:
    if (
        getattr(module.config, "_attn_implementation", None) != "flash_attention_2"
        or cache is not None
        or dropout != 0.0
        or not hidden_states.is_cuda
        or hidden_states.device.type != "cuda"
        or hidden_states.dtype not in _LORA_FAST_DTYPES
        or hidden_states.numel() == 0
        or TREE_ATTENTION_KEY in kwargs
        or flash_attention_deterministic()
        or kwargs.get("s_aux") is not None
        or kwargs.get("softcap") is not None
        or kwargs.get("sliding_window") is not None
        or kwargs.get("output_attentions", False)
    ):
        return False
    return _probe_hopper_fa3(int(module.head_dim), hidden_states.dtype, hidden_states.device)


def _build_fused_qwen3_5_attn_forward(modeling_module: ModuleType, orig_forward):
    """Fused full-attention forward with packed LoRA / multi-linear QKV projections, uncopied strided ``gate``,
    single-pass ``partial_rope`` and ``gated_attn_output``, and Hopper-verified FA3 dispatch in contiguous BSHD."""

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

        projs = (self.q_proj, self.k_proj, self.v_proj)
        projected = try_fused_packed_lora_linear(
            self, "_halo_packed_qkv", projs, hidden_states, contiguous_outputs=True
        )
        if projected is None:
            projected = try_fused_multi_linear(projs, hidden_states)
        if projected is not None:
            q_raw, k_raw, v_raw = projected
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)

        query_states, gate = torch.chunk(q_raw.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        query_bshd = self.q_norm(query_states.view(hidden_shape))
        key_bshd = self.k_norm(k_raw.view(hidden_shape))
        value_bshd = v_raw.view(hidden_shape)

        cos, sin = position_embeddings
        dropout = 0.0 if not self.training else self.attention_dropout
        if _can_use_hopper_fa3_for_qwen3_5(self, hidden_states, cache, dropout, kwargs):
            # Stay contiguous in [B, S, H, D] for Hopper TMA FA3 — avoids transpose(1, 2) round-trips.
            query_bshd, key_bshd = partial_rope(query_bshd, key_bshd, cos, sin, unsqueeze_dim=2)
            fa3_kwargs = dict(kwargs)
            is_causal = fa3_kwargs.pop("is_causal", None)
            if is_causal is None:
                is_causal = self.is_causal
            for key in ("dropout", "softmax_scale", "use_top_left_mask", "target_dtype", "attn_implementation"):
                fa3_kwargs.pop(key, None)
            fa3_kwargs.pop("query_length", None)
            attn_output = flash_utils._flash_attention_forward(
                query_bshd,
                key_bshd,
                value_bshd,
                attention_mask,
                query_length=query_bshd.shape[1],
                is_causal=is_causal,
                dropout=0.0,
                softmax_scale=self.scaling,
                use_top_left_mask=_USE_TOP_LEFT_MASK,
                target_dtype=None,
                attn_implementation="flash_attention_3",
                layer_idx=getattr(self, "layer_idx", None),
                **fa3_kwargs,
            )
            attn_weights = None
        else:
            query_states = query_bshd.transpose(1, 2)
            key_states = key_bshd.transpose(1, 2)
            value_states = value_bshd.transpose(1, 2)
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
                dropout=dropout,
                scaling=self.scaling,
                **kwargs,
            )

        attn_output = gated_attn_output(attn_output, gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def _linear_out_features(proj: nn.Module) -> int:
    base = proj.get_base_layer() if hasattr(proj, "get_base_layer") else proj
    return int(base.out_features)


def _norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = module.eps
    return float(eps)


def _can_use_fused_qwen3_norm(module: nn.Module) -> bool:
    return _is_rebindable_norm(module) and _is_qwen3_llama_norm_instance(module)


def _can_use_fused_qwen3_5_norm(module: nn.Module) -> bool:
    return _is_rebindable_norm(module) and _is_zero_centered_norm_instance(module)


def _can_use_direct_bshd_fa_for_qwen3(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cache,
    kwargs: dict,
) -> bool:
    """Whether ``Qwen3Attention`` can call ``flash_utils._flash_attention_forward`` directly in contiguous BSHD
    without BHSD/BSHD transpose round-trips, preserving custom attention registries and tree-attention semantics."""
    if (
        cache is not None
        or not hidden_states.is_cuda
        or hidden_states.device.type != "cuda"
        or hidden_states.numel() == 0
        or TREE_ATTENTION_KEY in kwargs
        or kwargs.get("output_attentions", False)
    ):
        return False
    impl = getattr(getattr(attn, "config", None), "_attn_implementation", None)
    if impl not in ("flash_attention_2", "flash_attention_3", "flash_attention_4"):
        return False
    iface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(impl, None)
    return iface is not None and inspect.unwrap(iface) is fa_integrations.flash_attention_forward


def _can_use_fused_qwen3_qkv_qk_rope(
    attn: nn.Module,
    packed_qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[int, int, int] | None:
    if (
        not packed_qkv.is_cuda
        or packed_qkv.device.type != "cuda"
        or packed_qkv.dtype not in _LORA_FAST_DTYPES
        or packed_qkv.ndim != 3
        or packed_qkv.numel() == 0
    ):
        return None
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    if q_norm is None or k_norm is None:
        return None
    if not (_can_use_fused_qwen3_norm(q_norm) and _can_use_fused_qwen3_norm(k_norm)):
        return None
    head_dim = int(attn.head_dim)
    if head_dim <= 0 or (head_dim & 1) != 0:
        return None
    q_dim = _linear_out_features(attn.q_proj)
    k_dim = _linear_out_features(attn.k_proj)
    v_dim = _linear_out_features(attn.v_proj)
    if k_dim != v_dim or q_dim % head_dim != 0 or k_dim % head_dim != 0:
        return None
    if q_dim + 2 * k_dim != packed_qkv.shape[-1]:
        return None
    if (
        not cos.is_cuda
        or not sin.is_cuda
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape[-1] != head_dim
        or sin.shape[-1] != head_dim
        or cos.shape[1] != packed_qkv.shape[1]
        or sin.shape[1] != packed_qkv.shape[1]
        or cos.shape[0] not in (1, packed_qkv.shape[0])
        or sin.shape[0] not in (1, packed_qkv.shape[0])
    ):
        return None
    return q_dim // head_dim, k_dim // head_dim, head_dim


def _run_qwen3_qkv_qk_rope_bshd(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Qwen3 ``(q_bshd, k_bshd, v_bshd)`` directly in contiguous ``[B, S, H, D]`` layout, fusing
    ``PackedQKV -> Q/K RMSNorm + Full RoPE + V`` in one Triton pass for both packed LoRA and full-SFT projections."""
    projs = (attn.q_proj, attn.k_proj, attn.v_proj)
    packed_qkv = try_fused_packed_lora_linear(attn, "_halo_packed_qkv", projs, hidden_states, return_packed=True)
    if packed_qkv is None:
        packed_qkv = try_fused_multi_linear(projs, hidden_states, return_packed=True)
    if packed_qkv is not None:
        dims = _can_use_fused_qwen3_qkv_qk_rope(attn, packed_qkv, cos, sin)
        if dims is not None:
            num_q_heads, num_kv_heads, head_dim = dims
            return fused_qkv_qk_norm_rope(
                packed_qkv,
                attn.q_norm.weight,
                attn.k_norm.weight,
                cos,
                sin,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_eps=_norm_eps(attn.q_norm),
                k_eps=_norm_eps(attn.k_norm),
            )
        q_dim = _linear_out_features(attn.q_proj)
        k_dim = _linear_out_features(attn.k_proj)
        v_dim = _linear_out_features(attn.v_proj)
        q_raw, k_raw, v_raw = packed_qkv.split((q_dim, k_dim, v_dim), dim=-1)
    else:
        q_raw = attn.q_proj(hidden_states)
        k_raw = attn.k_proj(hidden_states)
        v_raw = attn.v_proj(hidden_states)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q_bhsd = attn.q_norm(q_raw.reshape(hidden_shape)).transpose(1, 2)
    k_bhsd = attn.k_norm(k_raw.reshape(hidden_shape)).transpose(1, 2)
    q_bhsd, k_bhsd = qwen3_modeling.apply_rotary_pos_emb(q_bhsd, k_bhsd, cos, sin)
    return (
        q_bhsd.transpose(1, 2).contiguous(),
        k_bhsd.transpose(1, 2).contiguous(),
        v_raw.reshape(hidden_shape).contiguous(),
    )


def _run_qwen3_direct_bshd_fa(
    attn: nn.Module,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
) -> torch.Tensor:
    """Direct BSHD FlashAttention dispatch matching ``transformers.integrations.flash_attention_forward`` without
    BHSD/BSHD transpose round-trips."""
    fa_kwargs = dict(kwargs)
    if "position_ids" not in fa_kwargs:
        stashed_pos = get_stashed_position_ids(attn)
        if stashed_pos is not None:
            fa_kwargs["position_ids"] = stashed_pos
    is_causal = fa_kwargs.pop("is_causal", None)
    if is_causal is None:
        is_causal = attn.is_causal
    sliding_window = fa_kwargs.pop("sliding_window", getattr(attn, "sliding_window", None))
    softcap = fa_kwargs.pop("softcap", None)
    s_aux = fa_kwargs.pop("s_aux", None)
    for key in (
        "dropout",
        "softmax_scale",
        "use_top_left_mask",
        "target_dtype",
        "attn_implementation",
        "query_length",
        "layer_idx",
    ):
        fa_kwargs.pop(key, None)
    dropout = 0.0 if not attn.training else attn.attention_dropout
    target_dtype = fa_integrations.get_target_dtype(q_bshd, attn)
    return flash_utils._flash_attention_forward(
        q_bshd,
        k_bshd,
        v_bshd,
        attention_mask,
        query_length=q_bshd.shape[1],
        is_causal=is_causal,
        dropout=dropout,
        softmax_scale=attn.scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        use_top_left_mask=_USE_TOP_LEFT_MASK,
        target_dtype=target_dtype,
        attn_implementation=attn.config._attn_implementation,
        layer_idx=getattr(attn, "layer_idx", None),
        s_aux=(s_aux.to(q_bshd.dtype) if s_aux is not None else None),
        **fa_kwargs,
    )


def _run_qwen3_attn_pre(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subgraph A for ``Qwen3DecoderLayer``: ``input_layernorm -> QKV + QK-RMSNorm + RoPE`` in contiguous BSHD."""
    normed = layer.input_layernorm(hidden_states)
    return _run_qwen3_qkv_qk_rope_bshd(layer.self_attn, normed, cos, sin)


def _run_qwen3_post_attn_mlp(
    layer: nn.Module,
    residual: torch.Tensor,
    attn_output: torch.Tensor,
) -> torch.Tensor:
    """Subgraph B for ``Qwen3DecoderLayer``: ``o_proj -> fused_add_rmsnorm -> SwiGLU MLP -> residual_add``."""
    input_shape = residual.shape[:-1]
    o_in = attn_output.reshape(*input_shape, -1)
    if not o_in.is_contiguous():
        o_in = o_in.contiguous()
    o_out = layer.self_attn.o_proj(o_in)
    post_norm = layer.post_attention_layernorm
    if residual.is_cuda and residual.dtype in _LORA_FAST_DTYPES and _can_use_fused_qwen3_norm(post_norm):
        residual2, normed = fused_add_rmsnorm(
            residual, o_out, post_norm.weight, _norm_eps(post_norm), zero_centered=False
        )
    else:
        residual2 = residual + o_out
        normed = post_norm(residual2)
    mlp_out = layer.mlp(normed)
    return residual2 + mlp_out


def _run_qwen3_full_layer_dense_fa(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Full ``Qwen3DecoderLayer`` dense causal path (``input_layernorm -> QKV+QK-Norm+RoPE -> dense causal FA ->
    o_proj -> fused_add_rmsnorm -> SwiGLU MLP -> residual_add``) with zero host syncs for full-layer CUDA Graphs."""
    q_bshd, k_bshd, v_bshd = _run_qwen3_attn_pre(layer, hidden_states, cos, sin)
    attn_out = _run_qwen3_direct_bshd_fa(
        layer.self_attn,
        q_bshd,
        k_bshd,
        v_bshd,
        None,
        position_ids=None,
    )
    return _run_qwen3_post_attn_mlp(layer, hidden_states, attn_out)


def _build_qwen3_graph_layer_fns(layer: nn.Module):
    attn = layer.self_attn
    mods_a = (layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj, attn.q_norm, attn.k_norm)
    mods_b = (attn.o_proj, layer.post_attention_layernorm, layer.mlp)
    return (
        functools.partial(_run_qwen3_attn_pre, layer),
        mods_a,
        functools.partial(_run_qwen3_post_attn_mlp, layer),
        mods_b,
    )


def _build_qwen3_full_graph_layer_fn(layer: nn.Module):
    attn = layer.self_attn
    mods_full = (
        layer.input_layernorm,
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.q_norm,
        attn.k_norm,
        attn.o_proj,
        layer.post_attention_layernorm,
        layer.mlp,
    )
    return functools.partial(_run_qwen3_full_layer_dense_fa, layer), mods_full


def _is_plain_uniform_causal_batch(
    layers: list[nn.Module],
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    kwargs: dict,
    *,
    causal_metadata: object | None = None,
) -> bool:
    """Whether a ``Qwen3Model`` batch is strictly uniform dense causal (no padding zeros, no document resets, no
    sliding-window/softcap/s_aux/dropout/tree-attn) so dense FlashAttention can be captured inside full-layer graphs."""
    if (
        batch_size <= 0
        or seq_len <= 0
        or TREE_ATTENTION_KEY in kwargs
        or kwargs.get("output_attentions", False)
        or kwargs.get("s_aux") is not None
        or kwargs.get("softcap") is not None
        or kwargs.get("sliding_window") is not None
        or kwargs.get("is_causal") is False
    ):
        return False
    for layer in layers:
        attn = layer.self_attn
        if (
            not getattr(attn, "is_causal", True)
            or getattr(attn, "sliding_window", None) is not None
            or (attn.training and float(getattr(attn, "attention_dropout", 0.0)) != 0.0)
        ):
            return False

    batch = dict(kwargs, attention_mask=attention_mask, position_ids=position_ids)
    if causal_metadata is not None:
        batch[CAUSAL_BATCH_KEY] = causal_metadata
    return is_uniform_causal_layout(batch, batch_size, seq_len)


def _supports_qwen3_static_graphs(layers: list[nn.Module]) -> bool:
    for layer in layers:
        if type(layer) is not qwen3_modeling.Qwen3DecoderLayer:
            return False
        attn = getattr(layer, "self_attn", None)
        if type(attn) is not qwen3_modeling.Qwen3Attention or "forward" in attn.__dict__:
            return False
        mods_a = (layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj, attn.q_norm, attn.k_norm)
        mods_b = (attn.o_proj, layer.post_attention_layernorm, layer.mlp)
        ids_a = {id(p) for m in mods_a for p in m.parameters()}
        ids_b = {id(p) for m in mods_b for p in m.parameters()}
        all_ids = {id(p) for p in layer.parameters()}
        if not ids_a.isdisjoint(ids_b) or (ids_a | ids_b) != all_ids:
            return False
    return True


def _can_use_qwen3_layer_split_path(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    cache,
    kwargs: dict,
) -> bool:
    if position_embeddings is None or cache is not None:
        return False
    attn = layer.self_attn
    if type(attn) is not qwen3_modeling.Qwen3Attention or "forward" in attn.__dict__ or _has_any_hooks(attn):
        return False
    return _can_use_direct_bshd_fa_for_qwen3(attn, hidden_states, cache, kwargs)


def _build_fused_qwen3_attn_forward(orig_forward):
    """Fused ``Qwen3Attention.forward`` using packed frozen-base LoRA QKV -> single-pass QK-RMSNorm+RoPE -> direct
    contiguous BSHD FlashAttention when eligible (zero split/transpose/cat overhead), preserving Liger RoPE, sliding
    window, custom attention registries, and cache semantics."""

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
        cos, sin = position_embeddings
        if _can_use_direct_bshd_fa_for_qwen3(self, hidden_states, cache, kwargs):
            q_bshd, k_bshd, v_bshd = _run_qwen3_qkv_qk_rope_bshd(self, hidden_states, cos, sin)
            attn_output = _run_qwen3_direct_bshd_fa(self, q_bshd, k_bshd, v_bshd, attention_mask, **kwargs)
            o_in = attn_output.reshape(*input_shape, -1)
            if not o_in.is_contiguous():
                o_in = o_in.contiguous()
            return self.o_proj(o_in), None

        hidden_shape = (*input_shape, -1, self.head_dim)
        projs = (self.q_proj, self.k_proj, self.v_proj)
        projected = try_fused_packed_lora_linear(
            self, "_halo_packed_qkv", projs, hidden_states, contiguous_outputs=True
        )
        if projected is None:
            projected = try_fused_multi_linear(projs, hidden_states)
        if projected is not None:
            q_raw, k_raw, v_raw = projected
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)

        query_states = self.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
        value_states = v_raw.view(hidden_shape).transpose(1, 2)

        query_states, key_states = qwen3_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, qwen3_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=getattr(self, "sliding_window", None),
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def _fused_swiglu_mlp_forward(
    self,
    x: torch.Tensor,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
) -> torch.Tensor:
    """Packed frozen-base LoRA Gate+Up feeding ``GluCombine.silu().packed`` (zero split/cat copies), opt-in SM90
    rowwise FP8 dense SwiGLU MLP on interior layers, SM90 dense QuACK EVT SwiGLU MLP (dropping saved ``act [T, I]``),
    or full-SFT shared-input multi-linear Gate+Up feeding ``GluCombine.silu()``; registers Tier-1 TapeSAC replay when
    active."""
    projs = (self.gate_proj, self.up_proj)
    packed_gu = try_fused_packed_lora_linear(self, "_halo_packed_gate_up", projs, x, return_packed=True)
    if packed_gu is not None:
        act = _SILU_COMBINE.packed(packed_gu)
        if active_tape_sac_region() is not None:
            register_tape_sac_replay(act, _SILU_COMBINE.packed, (packed_gu,))
        return self.down_proj(act)
    fp8_out = try_sm90_rowwise_fp8_swiglu_mlp(
        self.gate_proj,
        self.up_proj,
        self.down_proj,
        x,
        layer_idx=getattr(self, "_halo_layer_idx", None) if layer_idx is None else layer_idx,
        num_layers=getattr(self, "_halo_num_layers", None) if num_layers is None else num_layers,
    )
    if fp8_out is not None:
        return fp8_out
    dense_out = try_fused_dense_swiglu_mlp(self.gate_proj, self.up_proj, self.down_proj, x)
    if dense_out is not None:
        return dense_out
    multi_gu = try_fused_multi_linear(projs, x)
    if multi_gu is not None:
        gate, up = multi_gu
    else:
        gate, up = self.gate_proj(x), self.up_proj(x)
    act = _SILU_COMBINE(gate, up)
    if active_tape_sac_region() is not None:
        register_tape_sac_replay(act, _SILU_COMBINE, (gate, up))
    return self.down_proj(act)


def _build_fused_swiglu_mlp_forward(orig_forward):
    @functools.wraps(orig_forward)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act_fn = getattr(self, "act_fn", None)
        if act_fn is not None and not is_silu_activation(act_fn):
            return orig_forward(self, x)
        return _fused_swiglu_mlp_forward(self, x)

    return forward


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
    """Zero-cast bf16/fp16 LoRA linear using 1-bit dropout and fused cuBLAS epilogues."""
    return fused_single_lora_linear(
        x,
        base_weight,
        base_bias,
        lora_a_weight,
        lora_b_weight,
        scaling=scaling,
        dropout_p=dropout_p,
        training=training,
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
        return fused_single_lora_linear(
            x,
            base.weight,
            base.bias,
            lora_a.weight,
            lora_b.weight,
            scaling,
            dropout_p,
            bool(self.training),
        )

    forward._halo_fused_peft_lora = True
    return forward


def _zero_centered_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    eps_f = float(eps)
    out = zero_centered_rmsnorm(hidden_states, self.weight, eps_f)
    if active_tape_sac_region() is not None:
        register_tape_sac_replay(out, zero_centered_rmsnorm, (hidden_states, self.weight, eps_f))
    return out


def _native_llama_rmsnorm_eval(hidden_states: torch.Tensor, weight: torch.Tensor, eps_f: float) -> torch.Tensor:
    if weight.dtype == hidden_states.dtype:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, eps_f)
    if not weight.requires_grad:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight.to(hidden_states.dtype), eps_f)
    normed = F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps_f)
    return (weight * normed).to(hidden_states.dtype)


def _native_llama_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    eps_f = float(eps)
    out = _native_llama_rmsnorm_eval(hidden_states, self.weight, eps_f)
    if active_tape_sac_region() is not None:
        register_tape_sac_replay(out, _native_llama_rmsnorm_eval, (hidden_states, self.weight, eps_f))
    return out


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


def _is_rebindable_swiglu_mlp(module: nn.Module) -> bool:
    name = type(module).__name__
    if name not in _SWIGLU_MLP_NAMES or _has_forward_hooks(module):
        return False
    if not (hasattr(module, "gate_proj") and hasattr(module, "up_proj") and hasattr(module, "down_proj")):
        return False
    if name == "LigerSwiGLUMLP":
        return True
    act_fn = getattr(module, "act_fn", None)
    return act_fn is not None and is_silu_activation(act_fn)


def rebind_qwen3_5_and_qwen3_norms(model: nn.Module) -> tuple[int, int]:
    """Post-load norm and MLP rebinding running after Liger and ``from_pretrained``: rebinds Qwen3.5 zero-centered
    RMSNorms to single-pass Triton :func:`zero_centered_rmsnorm`, rebinds Qwen3 / Qwen3.5 llama-mode RMSNorms (both
    HF and ``LigerRMSNorm``) to single-pass C++ ``F.rms_norm``, rebinds Qwen3 / Qwen3.5 SiLU MLPs (including
    ``LigerSwiGLUMLP`` and MoE shared experts) to packed-LoRA / multi-linear fused SwiGLU, and restores compacted
    FLCE if Liger overwrote ``forward``. Returns ``(zero_centered_count, native_llama_count)``."""
    _ensure_post_liger_compacted_flce(model)
    model_types = set(config_model_types(getattr(model, "config", None)))
    is_qwen3_5 = any(mt.startswith("qwen3_5") for mt in model_types)
    is_qwen3 = "qwen3" in model_types
    zero_centered = 0
    native_llama = 0
    swiglu_mlps = 0
    for module in model.modules():
        if is_qwen3 or is_qwen3_5:
            layers = getattr(module, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                n_layers = len(layers)
                for idx, layer in enumerate(layers):
                    mlp = getattr(layer, "mlp", None)
                    if mlp is not None and _is_rebindable_swiglu_mlp(mlp):
                        mlp._halo_layer_idx = idx
                        mlp._halo_num_layers = n_layers
        if (is_qwen3 or is_qwen3_5) and _is_rebindable_swiglu_mlp(module):
            module.forward = functools.partial(_fused_swiglu_mlp_forward, module)
            swiglu_mlps += 1
            continue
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
    if (zero_centered or native_llama or swiglu_mlps) and is_global_main_process():
        logger.info(
            f"Rebound norms/MLPs post-load: {zero_centered} zero-centered Triton RMSNorm(s), "
            f"{native_llama} native F.rms_norm(s), {swiglu_mlps} packed/fused SwiGLU MLP(s)"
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

    q2 = torch.zeros((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    k2 = torch.zeros((1, 4, 1, head_dim), device=device, dtype=dtype, requires_grad=True)
    qo2, ko2 = partial_rope(q2, k2, cos, sin, unsqueeze_dim=2)
    (qo2.sum() + ko2.sum()).backward()

    attn_out = torch.zeros((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    gate_buf = torch.zeros((1, 4, 2, head_dim * 2), device=device, dtype=dtype, requires_grad=True)
    _, gate = torch.chunk(gate_buf, 2, dim=-1)
    gated_attn_output(attn_out, gate).sum().backward()


def warm_qwen3_5_kernels(model: nn.Module) -> None:
    """Rank-local warmup of fused GDN gate/beta/L2Norm/split/GQA-sum (with constant-NB patched on CUDA GDN models),
    single-pass zero-centered RMSNorm, partial-RoPE / gated attention output, Hopper FA3 parity probe, and packed
    LoRA 1-bit dropout / split kernels so no step compiles mid-run."""
    gdn_gate_layouts: set[tuple[int, torch.dtype, torch.dtype, torch.device]] = set()
    gdn_ops_layouts: set[tuple[int, int, int, int, torch.dtype, torch.device]] = set()
    l2norm_layouts: set[tuple[int, torch.device]] = set()
    norm_layouts: set[tuple[int, torch.dtype, torch.dtype, torch.device]] = set()
    attn_layouts: set[tuple[int, int, torch.dtype, torch.device]] = set()
    fa3_probe_layouts: set[tuple[int, torch.dtype, torch.device]] = set()
    lora_warm_targets: set[tuple[torch.device, torch.dtype]] = set()
    lora_ranks_by_key: dict[tuple[torch.device, torch.dtype], set[int]] = {}
    split3_dims_by_key: dict[tuple[torch.device, torch.dtype], set[tuple[int, int, int]]] = {}
    add_norm_layouts: set[tuple[int, torch.dtype, torch.dtype, bool, bool, torch.device]] = set()
    qkv_rope_layouts: set[tuple[int, int, int, torch.dtype, torch.dtype, bool, torch.device]] = set()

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
                if hasattr(module, "key_dim") and hasattr(module, "value_dim") and hasattr(module, "head_v_dim"):
                    gdn_ops_layouts.add(
                        (
                            int(module.key_dim),
                            int(module.value_dim),
                            int(module.head_k_dim),
                            int(module.head_v_dim),
                            dtype,
                            device,
                        )
                    )
                    if dtype == torch.float32:
                        gdn_ops_layouts.add(
                            (
                                int(module.key_dim),
                                int(module.value_dim),
                                int(module.head_k_dim),
                                int(module.head_v_dim),
                                torch.bfloat16,
                                device,
                            )
                        )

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
                if w.device.type == "cuda":
                    probe_dt = torch.bfloat16 if w.dtype == torch.float32 else w.dtype
                    if probe_dt in _LORA_FAST_DTYPES:
                        fa3_probe_layouts.add((head_dim, probe_dt, w.device))

        lora_a_map = getattr(module, "lora_A", None)
        if isinstance(lora_a_map, nn.ModuleDict):
            for adapter_mod in lora_a_map.values():
                aw = getattr(adapter_mod, "weight", None)
                if isinstance(aw, torch.Tensor) and aw.is_cuda and aw.ndim == 2:
                    warm_dt = torch.bfloat16 if aw.dtype == torch.float32 else aw.dtype
                    if warm_dt in _TRITON_WARM_DTYPES:
                        lora_ranks_by_key.setdefault((aw.device, warm_dt), set()).add(int(aw.shape[0]))

        post_norm = getattr(module, "post_attention_layernorm", None)
        if isinstance(post_norm, nn.Module) and _is_rebindable_norm(post_norm):
            w = post_norm.weight
            zc = _is_zero_centered_norm_instance(post_norm)
            if zc or _is_qwen3_llama_norm_instance(post_norm):
                x_dt = torch.bfloat16 if w.dtype == torch.float32 else w.dtype
                if x_dt in _LORA_FAST_DTYPES:
                    add_norm_layouts.add((int(w.shape[0]), x_dt, w.dtype, zc, bool(w.requires_grad), w.device))

        if type(module).__name__ == "Qwen3Attention":
            q_norm = getattr(module, "q_norm", None)
            k_norm = getattr(module, "k_norm", None)
            if (
                isinstance(q_norm, nn.Module)
                and isinstance(k_norm, nn.Module)
                and _can_use_fused_qwen3_norm(q_norm)
                and _can_use_fused_qwen3_norm(k_norm)
            ):
                qw = q_norm.weight
                x_dt = torch.bfloat16 if qw.dtype == torch.float32 else qw.dtype
                hd = int(module.head_dim)
                if x_dt in _LORA_FAST_DTYPES and hd > 0 and (hd & 1) == 0:
                    q_dim = _linear_out_features(module.q_proj)
                    k_dim = _linear_out_features(module.k_proj)
                    if q_dim % hd == 0 and k_dim % hd == 0:
                        qkv_rope_layouts.add(
                            (
                                q_dim // hd,
                                k_dim // hd,
                                hd,
                                x_dt,
                                qw.dtype,
                                bool(qw.requires_grad or k_norm.weight.requires_grad),
                                qw.device,
                            )
                        )

        if type(module).__name__ in ("Qwen3Attention", *_QWEN3_5_ATTN_NAMES):
            q_w = getattr(getattr(module, "q_proj", None), "weight", None)
            k_w = getattr(getattr(module, "k_proj", None), "weight", None)
            v_w = getattr(getattr(module, "v_proj", None), "weight", None)
            if (
                isinstance(q_w, torch.Tensor)
                and isinstance(k_w, torch.Tensor)
                and isinstance(v_w, torch.Tensor)
                and q_w.device.type == "cuda"
                and q_w.ndim == 2
                and k_w.ndim == 2
                and v_w.ndim == 2
            ):
                warm_dt = torch.bfloat16 if q_w.dtype == torch.float32 else q_w.dtype
                if warm_dt in _TRITON_WARM_DTYPES:
                    key = (q_w.device, warm_dt)
                    lora_warm_targets.add(key)
                    split3_dims_by_key.setdefault(key, set()).add(
                        (int(q_w.shape[0]), int(k_w.shape[0]), int(v_w.shape[0]))
                    )

    if l2norm_layouts:
        patch_fla_l2norm_nb()
        if not uses_fla_l2norm_fixed_nb():
            for width, device in sorted(l2norm_layouts, key=str):
                warm_fla_l2norm_layout(width, device)

    for num_v_heads, dtype, gate_dtype, device in sorted(gdn_gate_layouts, key=str):
        _warm_gdn_gate_and_beta(num_v_heads, dtype, gate_dtype, device)

    for key_dim, value_dim, head_k_dim, head_v_dim, dtype, device in sorted(gdn_ops_layouts, key=str):
        warm_gdn_ops_kernels(
            key_dim=key_dim,
            value_dim=value_dim,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            dtype=dtype,
            device=device,
        )
        gate_dts = {gd for _, dt, gd, dev in gdn_gate_layouts if dev == device and dt == dtype} or {torch.float32}
        for gate_dt in sorted(gate_dts, key=str):
            warm_persistent_gdn_kernels(
                key_dim=key_dim,
                value_dim=value_dim,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                dtype=dtype,
                gate_dtype=gate_dt,
                device=device,
            )

    for dim, x_dtype, w_dtype, device in sorted(norm_layouts, key=str):
        _warm_zero_centered_norm(dim, x_dtype, w_dtype, device)

    for dim, x_dtype, w_dtype, zc, w_rg, device in sorted(add_norm_layouts, key=str):
        warm_fused_add_rmsnorm_kernels(
            dim=dim,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            device=device,
            zero_centered=zc,
            weight_requires_grad=w_rg,
        )

    for nqh, nkvh, hd, x_dtype, w_dtype, w_rg, device in sorted(qkv_rope_layouts, key=str):
        warm_fused_qkv_qk_norm_rope_kernels(
            num_q_heads=nqh,
            num_kv_heads=nkvh,
            head_dim=hd,
            dtype=x_dtype,
            w_dtype=w_dtype,
            device=device,
            weight_requires_grad=w_rg,
        )

    for head_dim, rotary_dim, dtype, device in sorted(attn_layouts, key=str):
        _warm_partial_rope_and_gate(head_dim, rotary_dim, dtype, device)

    for head_dim, dtype, device in sorted(fa3_probe_layouts, key=str):
        _probe_hopper_fa3(head_dim, dtype, device)

    model_types = set(config_model_types(getattr(model, "config", None)))
    for device, dtype in sorted(lora_warm_targets, key=str):
        warm_packed_lora_kernels(
            device,
            dtype,
            branch_counts=(1, 2, 3, 4),
            split3_dims=tuple(sorted(split3_dims_by_key.get((device, dtype), ()))),
            lora_ranks=tuple(sorted(lora_ranks_by_key.get((device, dtype), ()))),
            fused_dx_width=getattr(text_cfg, "hidden_size", None) if "qwen3" in model_types else None,
        )
        # Warm packed and unpacked SwiGLU Triton kernels for both <=1024 and >1024 tile buckets.
        if dtype in _LORA_FAST_DTYPES:
            for glu_w in (128, 1088):
                probe_gu = torch.zeros((4, 2 * glu_w), device=device, dtype=dtype, requires_grad=True)
                _SILU_COMBINE.packed(probe_gu).sum().backward()
                probe_g = torch.zeros((4, glu_w), device=device, dtype=dtype, requires_grad=True)
                probe_u = torch.zeros((4, glu_w), device=device, dtype=dtype, requires_grad=True)
                _SILU_COMBINE(probe_g, probe_u).sum().backward()

    if "qwen3" in model_types or any(mt.startswith("qwen3_5") for mt in model_types):
        lm_head = getattr(model, "lm_head", None)
        w = getattr(lm_head, "weight", None)
        if isinstance(lm_head, nn.Linear) and isinstance(w, torch.Tensor) and w.is_cuda and not _is_dtensor(w):
            ce_dtypes = {torch.bfloat16} if w.dtype == torch.float32 else {w.dtype}
            if w.dtype == torch.float32:
                ce_dtypes.add(torch.float32)
            for ce_dtype in sorted(ce_dtypes, key=str):
                warm_compacted_ce_kernels(w.device, ce_dtype, vocab_size=int(w.shape[0]))
        cuda_dev = next((p.device for p in model.parameters() if p.is_cuda), None)
        if cuda_dev is not None:
            warm_fused_grad_norm_kernels(cuda_dev)
        dense_swiglu_layouts: set[tuple[int, int, torch.dtype, torch.device]] = set()
        for mod in model.modules():
            gp = getattr(mod, "gate_proj", None)
            up = getattr(mod, "up_proj", None)
            dp = getattr(mod, "down_proj", None)
            if (
                type(gp) is nn.Linear
                and type(up) is nn.Linear
                and type(dp) is nn.Linear
                and gp.bias is None
                and up.bias is None
                and dp.bias is None
                and gp.weight.is_cuda
                and not _is_dtensor(gp.weight)
                and gp.weight.ndim == 2
                and up.weight.shape == gp.weight.shape
                and dp.weight.shape == (gp.weight.shape[1], gp.weight.shape[0])
            ):
                act_fn = getattr(mod, "act_fn", None)
                if act_fn is None or is_silu_activation(act_fn):
                    warm_dt = torch.bfloat16 if gp.weight.dtype == torch.float32 else gp.weight.dtype
                    if warm_dt in _LORA_FAST_DTYPES:
                        dense_swiglu_layouts.add(
                            (int(gp.weight.shape[1]), int(gp.weight.shape[0]), warm_dt, gp.weight.device)
                        )
        for hidden_dim, inter_dim, warm_dt, dev in sorted(dense_swiglu_layouts, key=str):
            warm_dense_swiglu_quack_epilogue(hidden_dim, inter_dim, warm_dt, dev)
        warm_qwen3_5_sonic_moe_kernels(model)


def _shared_mm_grad(
    lhs: torch.Tensor, rhs: torch.Tensor, target_dtype: torch.dtype, compute_dtype: torch.dtype
) -> torch.Tensor:
    if target_dtype == torch.float32 and compute_dtype in _LORA_FAST_DTYPES:
        if lhs.is_cuda:
            return torch.mm(lhs, rhs, out_dtype=torch.float32)
        return mm_fp32(lhs, rhs)
    out = torch.mm(lhs, rhs)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def _compute_shared_expert_range_fwd(
    x_slice: torch.Tensor,
    g_c: torch.Tensor,
    u_c: torch.Tensor,
    d_c: torch.Tensor,
    sg_c: torch.Tensor,
    compute_dtype: torch.dtype,
    u1_out: torch.Tensor,
    u2_out: torch.Tensor,
    se_out: torch.Tensor,
    s_out: torch.Tensor,
    out_2d_out: torch.Tensor,
) -> None:
    """Compute Qwen3.5 gated shared-expert forward into preallocated slices (zero ``torch.cat`` copies)."""
    torch.mm(x_slice, g_c.t(), out=u1_out)
    torch.mm(x_slice, u_c.t(), out=u2_out)
    h = _SILU_COMBINE(u1_out, u2_out)
    torch.mm(h, d_c.t(), out=se_out)
    s_vals = torch.sigmoid(torch.mm(x_slice, sg_c.t()).float())
    s_out.copy_(s_vals)
    out_2d_out.copy_((se_out.float() * s_vals).to(compute_dtype))


def _launch_shared_expert_first_half(
    hidden_states: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    sgate_w: torch.Tensor,
    *,
    n0: int,
    side_stream,
    ready_event,
):
    """Pre-allocate full shared-expert forward buffers and launch the first ``n0`` rows on ``side_stream`` so
    ``<= 64`` CTAs overlap DeepEP ``dispatch`` without starving 22-SM NVLink collectives."""
    n_rows = hidden_states.numel() // hidden_states.shape[-1]
    hidden_dim = hidden_states.shape[-1]
    mid_dim = gate_w.shape[0]
    compute_dtype = hidden_states.dtype
    device = hidden_states.device

    def _run():
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            x_2d = hidden_states.reshape(n_rows, hidden_dim).contiguous()
            g_c = gate_w if gate_w.dtype == compute_dtype else gate_w.to(compute_dtype)
            u_c = up_w if up_w.dtype == compute_dtype else up_w.to(compute_dtype)
            d_c = down_w if down_w.dtype == compute_dtype else down_w.to(compute_dtype)
            sg_c = sgate_w if sgate_w.dtype == compute_dtype else sgate_w.to(compute_dtype)
            u1 = torch.empty((n_rows, mid_dim), device=device, dtype=compute_dtype)
            u2 = torch.empty((n_rows, mid_dim), device=device, dtype=compute_dtype)
            se = torch.empty((n_rows, hidden_dim), device=device, dtype=compute_dtype)
            s = torch.empty((n_rows, 1), device=device, dtype=torch.float32)
            out_2d = torch.empty((n_rows, hidden_dim), device=device, dtype=compute_dtype)
            _compute_shared_expert_range_fwd(
                x_2d[:n0], g_c, u_c, d_c, sg_c, compute_dtype, u1[:n0], u2[:n0], se[:n0], s[:n0], out_2d[:n0]
            )
            return n0, x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d

    if side_stream is not None and device.type == "cuda":
        if ready_event is not None:
            side_stream.wait_event(ready_event)
        else:
            side_stream.wait_stream(torch.cuda.current_stream(device))
        hidden_states.record_stream(side_stream)
        with torch.cuda.stream(side_stream):
            return _run()
    return _run()


class _FusedOverlapSharedExpertFunction(torch.autograd.Function):
    """Deadlock-free dual-stream Split-Sandwich Qwen3.5 shared-expert op: optionally finishes the second slice
    ``[n0:]`` on ``side_stream`` overlapping DeepEP ``combine`` (after ``[:n0]`` overlapped ``dispatch``), returns
    the output on the default stream with strictly higher ``sequence_nr`` than the routed branch, and executes
    backward strictly on the default stream BEFORE ``DeepEPCombineBackward`` so NCCL ``all_reduce`` order is 100%
    rank-uniform."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate_w: torch.Tensor,
        up_w: torch.Tensor,
        down_w: torch.Tensor,
        sgate_w: torch.Tensor,
        side_stream,
        ready_event,
        precomputed_half0=None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        n_rows = hidden_states.numel() // hidden_dim if hidden_dim else 0
        compute_dtype = hidden_states.dtype
        device = hidden_states.device

        ctx.orig_shape = orig_shape
        ctx.compute_dtype = compute_dtype
        ctx.gate_dtype = gate_w.dtype
        ctx.up_dtype = up_w.dtype
        ctx.down_dtype = down_w.dtype
        ctx.sgate_dtype = sgate_w.dtype
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, None, None, gate_w, up_w, down_w, sgate_w)
            return torch.empty_like(hidden_states)

        def _compute_fwd():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                if precomputed_half0 is not None:
                    n0, x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d = precomputed_half0
                    if n0 < n_rows:
                        _compute_shared_expert_range_fwd(
                            x_2d[n0:],
                            g_c,
                            u_c,
                            d_c,
                            sg_c,
                            compute_dtype,
                            u1[n0:],
                            u2[n0:],
                            se[n0:],
                            s[n0:],
                            out_2d[n0:],
                        )
                    return x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d
                x_2d = hidden_states.reshape(n_rows, hidden_dim).contiguous()
                g_c = gate_w if gate_w.dtype == compute_dtype else gate_w.to(compute_dtype)
                u_c = up_w if up_w.dtype == compute_dtype else up_w.to(compute_dtype)
                d_c = down_w if down_w.dtype == compute_dtype else down_w.to(compute_dtype)
                sg_c = sgate_w if sgate_w.dtype == compute_dtype else sgate_w.to(compute_dtype)
                mid_dim = g_c.shape[0]
                u1 = torch.empty((n_rows, mid_dim), device=device, dtype=compute_dtype)
                u2 = torch.empty((n_rows, mid_dim), device=device, dtype=compute_dtype)
                se = torch.empty((n_rows, hidden_dim), device=device, dtype=compute_dtype)
                s = torch.empty((n_rows, 1), device=device, dtype=torch.float32)
                out_2d = torch.empty((n_rows, hidden_dim), device=device, dtype=compute_dtype)
                _compute_shared_expert_range_fwd(x_2d, g_c, u_c, d_c, sg_c, compute_dtype, u1, u2, se, s, out_2d)
                return x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d

        if side_stream is not None and device.type == "cuda":
            current = torch.cuda.current_stream(device)
            if precomputed_half0 is None:
                if ready_event is not None:
                    side_stream.wait_event(ready_event)
                else:
                    side_stream.wait_stream(current)
                hidden_states.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d = _compute_fwd()
            current.wait_stream(side_stream)
            for tensor in (x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d):
                tensor.record_stream(current)
        else:
            x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c, out_2d = _compute_fwd()

        ctx.save_for_backward(x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, u1, u2, se, s, g_c, u_c, d_c, sg_c = ctx.saved_tensors
        needs_x, needs_g, needs_u, needs_d, needs_sg = ctx.needs_input_grad[:5]

        if ctx.empty:
            return (
                torch.zeros(ctx.orig_shape, device=grad_out.device, dtype=ctx.compute_dtype) if needs_x else None,
                torch.zeros(g_c.shape, device=g_c.device, dtype=ctx.gate_dtype) if needs_g else None,
                torch.zeros(u_c.shape, device=u_c.device, dtype=ctx.up_dtype) if needs_u else None,
                torch.zeros(d_c.shape, device=d_c.device, dtype=ctx.down_dtype) if needs_d else None,
                torch.zeros(sg_c.shape, device=sg_c.device, dtype=ctx.sgate_dtype) if needs_sg else None,
                None,
                None,
                None,
            )

        compute_dtype = ctx.compute_dtype
        hidden_dim = ctx.orig_shape[-1]
        n_rows = grad_out.numel() // hidden_dim

        with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
            d_out_2d = grad_out.reshape(n_rows, hidden_dim).contiguous()
            if d_out_2d.dtype != compute_dtype:
                d_out_2d = d_out_2d.to(compute_dtype)

            d_out_f = d_out_2d.float()
            d_se = (d_out_f * s).to(compute_dtype)
            d_s = (d_out_f * se.float()).sum(dim=-1, keepdim=True)
            dz_s = (d_s * s * (1.0 - s)).to(compute_dtype)

            u1_f = u1.float()
            u2_f = u2.float()
            sig1 = torch.sigmoid(u1_f)
            silu1 = u1_f * sig1

            d_down_w = None
            if needs_d:
                h = (silu1 * u2_f).to(compute_dtype)
                d_down_w = _shared_mm_grad(d_se.t(), h, ctx.down_dtype, compute_dtype)

            dh = torch.mm(d_se, d_c).float()
            du2 = (dh * silu1).to(compute_dtype)
            du1 = (dh * u2_f * sig1 * (1.0 + u1_f * (1.0 - sig1))).to(compute_dtype)

            d_gate_w = _shared_mm_grad(du1.t(), x_2d, ctx.gate_dtype, compute_dtype) if needs_g else None
            d_up_w = _shared_mm_grad(du2.t(), x_2d, ctx.up_dtype, compute_dtype) if needs_u else None
            d_sg_w = _shared_mm_grad(dz_s.t(), x_2d, ctx.sgate_dtype, compute_dtype) if needs_sg else None

            d_x = None
            if needs_x:
                d_x_2d = torch.mm(du1, g_c)
                torch.addmm(d_x_2d, du2, u_c, beta=1.0, alpha=1.0, out=d_x_2d)
                torch.addmm(d_x_2d, dz_s, sg_c, beta=1.0, alpha=1.0, out=d_x_2d)
                d_x = d_x_2d.view(ctx.orig_shape)

        return d_x, d_gate_w, d_up_w, d_down_w, d_sg_w, None, None, None


def _resolve_shared_expert_linear_weights(
    moe: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Resolve plain bias-free SiLU ``shared_expert.{gate,up,down}_proj`` + ``shared_expert_gate`` weights for
    :class:`_FusedOverlapSharedExpertFunction`."""
    se = getattr(moe, "shared_expert", None)
    sg = getattr(moe, "shared_expert_gate", None)
    if se is None or sg is None or _has_any_hooks(se) or _has_any_hooks(sg):
        return None
    if type(sg) is not nn.Linear or sg.bias is not None:
        return None
    act_fn = getattr(se, "act_fn", None)
    if act_fn is not None and not is_silu_activation(act_fn):
        return None
    gp = getattr(se, "gate_proj", None)
    up = getattr(se, "up_proj", None)
    dp = getattr(se, "down_proj", None)
    if (
        type(gp) is not nn.Linear
        or type(up) is not nn.Linear
        or type(dp) is not nn.Linear
        or gp.bias is not None
        or up.bias is not None
        or dp.bias is not None
        or _has_any_hooks(gp)
        or _has_any_hooks(up)
        or _has_any_hooks(dp)
    ):
        return None
    weights = (gp.weight, up.weight, dp.weight, sg.weight)
    if any(_is_dtensor(w) for w in weights):
        return None
    return weights


def _run_qwen3_5_routed_dispatch_compute_combine(
    moe: nn.Module,
    flat: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    input_dtype: torch.dtype,
) -> torch.Tensor:
    """Run DeepEP dispatch -> SonicMoE exact-adjoint 2-WG QuACK expert compute -> DeepEP combine, preserving
    ``RecomputeScope``, ``_record_expert_load``, ``_capture_routing``, and ``_rank_uniform_dispatch_input``."""
    if not supports_qwen3_5_sonic_moe(moe, flat):
        wait_pipelined_expert_module(moe)
        return moe._dispatch_compute_combine(flat, experts, weights, input_dtype)

    moe._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
    moe._record_expert_load(experts)
    if getattr(moe, "_capture_routing", False):
        moe._captured_routing_chunks.append(experts.detach().to(torch.int16))

    flat = moe._rank_uniform_dispatch_input(flat, weights)

    with moe._perf("ep.dispatch"):
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = moe.dispatcher.dispatch(
            flat, experts, weights, owner=moe
        )

    wait_pipelined_expert_module(moe)
    with moe._perf("ep.expert_compute"):
        output = run_qwen3_5_sonic_moe(
            moe, recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
        )

    with moe._perf("ep.combine"):
        return moe.dispatcher.combine(output, recv_topk_weights, handle, owner=moe)


def _run_qwen3_5_ep_moe_overlap(moe: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """SonicMoE exact-adjoint + deadlock-free Split-Sandwich Shared-Expert + DeepEP dual-stream overlap for
    ``EPQwen3_5MoELayer``: overlaps ``shared_expert[:n0]`` (``n0 <= 2048`` so ``<= 64`` CTAs never starve 22-SM
    DeepEP dispatch) with ``dispatch``, runs SonicMoE 2-WG QuACK on all 132 SMs, and overlaps ``shared_expert[n0:]``
    with ``combine`` while guaranteeing strictly rank-uniform default-stream backward order."""
    if not hidden_states.is_cuda or not isinstance(moe, EPSharedExpertsMoELayerBase) or _has_any_hooks(moe):
        wait_pipelined_expert_module(moe)
        out = moe(hidden_states)
        return out[0] if isinstance(out, tuple) else out

    shared_mod = getattr(moe, moe._shared_expert_attr, None)
    orig_shape = hidden_states.shape
    flat = hidden_states.view(-1, orig_shape[-1])
    n_rows = int(flat.shape[0])
    resolved_w = _resolve_shared_expert_linear_weights(moe) if shared_mod is not None else None

    # Preferred zero-3rd-stream path on uncheckpointed EP MoE layers: hide ALL 4/4 DeepEP collectives behind
    # token-split gated shared-expert forward/backward + deferred dW2/dW1 on default_stream + comm_stream.
    if (
        not _SHARED_OVERLAP_ENABLED
        and qwen3_5_split_sandwich_enabled()
        and getattr(moe, "ep_size", 1) > 1
        and resolved_w is not None
        and n_rows >= 64
        and supports_qwen3_5_sonic_moe(moe, flat)
        and getattr(moe, "dispatcher", None) is not None
        and active_recompute_scope() is None
        and not (moe.training and in_backward_pass())
        and not getattr(moe, "_capture_routing", False)
        and all(w.device == hidden_states.device for w in resolved_w)
        and callable(getattr(moe, "_route_hidden_states", None))
        and callable(getattr(moe, "_warm_expert_kernels", None))
        and callable(getattr(moe, "_record_expert_load", None))
        and callable(getattr(moe, "_rank_uniform_dispatch_input", None))
    ):
        gate_w, up_w, down_w, sgate_w = resolved_w
        topk_indices, topk_weights = moe._route_hidden_states(flat)
        experts_long = topk_indices if topk_indices.dtype == torch.long else topk_indices.long()
        weights_fp32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
        moe._warm_expert_kernels(flat.device, hidden_states.dtype, flat.shape[-1], experts_long.shape[1])
        moe._record_expert_load(experts_long)
        flat_in = moe._rank_uniform_dispatch_input(flat, weights_fp32)
        dispatcher = moe.dispatcher
        if not getattr(dispatcher, "_noop", False) and callable(getattr(dispatcher, "_ensure_buffer", None)):
            dispatcher._ensure_buffer(flat_in.shape[0], experts_long.shape[1])
        fence = functools.partial(wait_pipelined_expert_module, moe) if hasattr(moe, "_halo_pipelined_opt") else None
        out_flat = qwen3_5_split_sandwich_moe_forward(
            flat_in,
            experts_long,
            weights_fp32,
            moe.gate_up_proj,
            moe.down_proj,
            gate_w,
            up_w,
            down_w,
            sgate_w,
            dispatcher,
            int(moe.experts_per_rank),
            int(moe.ep_size),
            hidden_states.dtype,
            allow_async=True,
            pre_expert_weight_fence=fence,
        )
        return out_flat.view(*orig_shape)

    use_dual_stream = (
        not _SHARED_OVERLAP_ENABLED
        and os.environ.get("HALO_EP_SHARED_DUAL_STREAM", "1").strip().lower() not in {"0", "false", "off"}
        and getattr(moe, "ep_size", 1) > 1
        and shared_mod is not None
    )

    if not use_dual_stream:
        if not supports_qwen3_5_sonic_moe(moe, hidden_states):
            wait_pipelined_expert_module(moe)
            out = moe(hidden_states)
            return out[0] if isinstance(out, tuple) else out
        topk_indices, topk_weights = moe._route_hidden_states(flat)
        routed = _run_qwen3_5_routed_dispatch_compute_combine(
            moe, flat, topk_indices.long(), topk_weights.float(), hidden_states.dtype
        ).view(*orig_shape)
        if shared_mod is None:
            return routed
        return routed + moe._shared_expert_output(hidden_states)

    device = hidden_states.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    side = _SHARED_OVERLAP_STREAMS.get(dev_idx)
    if side is None:
        side = torch.cuda.Stream(device=dev_idx)
        _SHARED_OVERLAP_STREAMS[dev_idx] = side
    ready_event = _SHARED_READY_EVENTS.get(dev_idx)
    if ready_event is None:
        ready_event = torch.cuda.Event()
        _SHARED_READY_EVENTS[dev_idx] = ready_event

    current = torch.cuda.current_stream(device)
    ready_event.record(current)

    split_sandwich_ok = (
        resolved_w is not None
        and n_rows >= 512
        and os.environ.get("HALO_EP_SHARED_SPLIT_SANDWICH", "1").strip().lower() not in {"0", "false", "off"}
    )

    precomputed_half0 = None
    if split_sandwich_ok:
        assert resolved_w is not None
        gate_w, up_w, down_w, sgate_w = resolved_w
        n0 = min(n_rows // 2, 2048)
        precomputed_half0 = _launch_shared_expert_first_half(
            hidden_states,
            gate_w,
            up_w,
            down_w,
            sgate_w,
            n0=n0,
            side_stream=side,
            ready_event=ready_event,
        )

    try:
        topk_indices, topk_weights = moe._route_hidden_states(flat)
        routed = _run_qwen3_5_routed_dispatch_compute_combine(
            moe, flat, topk_indices.long(), topk_weights.float(), hidden_states.dtype
        ).view(*orig_shape)
    except BaseException:
        if precomputed_half0 is not None:
            current.wait_stream(side)
        raise

    if resolved_w is not None:
        gate_w, up_w, down_w, sgate_w = resolved_w
        shared = _FusedOverlapSharedExpertFunction.apply(
            hidden_states, gate_w, up_w, down_w, sgate_w, side, ready_event, precomputed_half0
        )
        return routed + shared

    ep_cfg = getattr(moe, "ep_config", None)
    has_sync_race = bool(
        moe.training
        and torch.is_grad_enabled()
        and ep_cfg is not None
        and getattr(ep_cfg, "uses_backward_grad_hooks", False)
        and getattr(ep_cfg, "has_grad_sync_peers", False)
        and should_sync_gradients()
    )

    if not has_sync_race:
        side.wait_event(ready_event)
        hidden_states.record_stream(side)
        with torch.cuda.stream(side):
            shared = moe._shared_expert_output(hidden_states)
        current.wait_stream(side)
        shared.record_stream(current)
        return routed + shared

    # Fallback when shared expert has custom hooks/biases/LoRA on a sync micro-step: safe serial order.
    return routed + moe._shared_expert_output(hidden_states)


_DP_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}


def _coalesced_ep_allreduce_enabled() -> bool:
    """Opt-out switch for coalescing per-param EP replicated-param AllReduce hooks into 4-layer async buckets."""
    return env_flag("HALO_COALESCED_EP_ALLREDUCE", True)


def _get_dp_comm_stream(device: torch.device) -> torch.cuda.Stream | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _DP_COMM_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _DP_COMM_STREAMS[dev_idx] = stream
    return stream


class _CoalescedEPGradAllReduceCoordinator:
    """Coalesce per-parameter EP replicated-param (router + shared expert) post-accumulate grad hooks into
    reverse-layer-ordered async ``AllReduce`` buckets on a dedicated ``dp_comm_stream``, preserving exact
    ``SUM / divisor`` FP32/BF16 semantics and deterministic rank-uniform collective enqueue order."""

    def __init__(
        self,
        buckets: list[tuple[nn.Parameter, ...]],
        *,
        divisor: int,
        group: Any,
        fp32: bool,
        all_reduce_fn=None,
    ) -> None:
        self.buckets = tuple(buckets)
        self.divisor = int(divisor)
        self.group = group
        self.fp32 = bool(fp32)
        self._all_reduce_fn = dist.all_reduce if all_reduce_fn is None else all_reduce_fn
        self._ready: list[set[int]] = [set() for _ in self.buckets]
        self._next_bucket: int = 0
        self._callback_queued: bool = False
        self._inflight: list[tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, Any, Any, torch.device]] = []
        self.launch_count: int = 0

    def _launch_bucket(self, b_idx: int, *, only_present: bool = False) -> None:
        params = self.buckets[b_idx]
        grads = [p.grad for p in params if p.grad is not None] if only_present else [p.grad for p in params]
        grads = [g for g in grads if g is not None]
        if not grads:
            return
        device = grads[0].device
        comm_stream = _get_dp_comm_stream(device)
        if comm_stream is not None:
            current = torch.cuda.current_stream(device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(current)
            comm_stream.wait_event(ready_evt)
            for g in grads:
                g.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                flat = (
                    grads[0].reshape(-1)
                    if (len(grads) == 1 and grads[0].is_contiguous())
                    else torch.cat([g.reshape(-1) for g in grads])
                )
                buf = flat.float() if (self.fp32 and flat.dtype != torch.float32) else flat
                work = self._all_reduce_fn(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
            self._inflight.append((grads, flat, buf, work, comm_stream, device))
        else:
            flat = (
                grads[0].reshape(-1)
                if (len(grads) == 1 and grads[0].is_contiguous())
                else torch.cat([g.reshape(-1) for g in grads])
            )
            buf = flat.float() if (self.fp32 and flat.dtype != torch.float32) else flat
            work = self._all_reduce_fn(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
            self._inflight.append((grads, flat, buf, work, None, device))
        self.launch_count += 1

    def on_param_grad(self, b_idx: int, param: nn.Parameter) -> None:
        if param.grad is None or not should_sync_gradients():
            return
        if not self._callback_queued:
            self._callback_queued = True
            with contextlib.suppress(Exception):
                torch.autograd.Variable._execution_engine.queue_callback(self.flush)
        self._ready[b_idx].add(id(param))
        while self._next_bucket < len(self.buckets) and len(self._ready[self._next_bucket]) == len(
            self.buckets[self._next_bucket]
        ):
            self._launch_bucket(self._next_bucket)
            self._next_bucket += 1

    def flush(self) -> None:
        # Launch any partially-filled remaining buckets in strict monotonic bucket order so all ranks match.
        while self._next_bucket < len(self.buckets):
            if self._ready[self._next_bucket]:
                self._launch_bucket(self._next_bucket, only_present=True)
            self._next_bucket += 1

        if self._inflight:
            for grads, flat, buf, work, comm_stream, device in self._inflight:
                if comm_stream is not None:
                    with torch.cuda.stream(comm_stream):
                        if work is not None:
                            work.wait()
                        if self.divisor > 1:
                            buf.div_(self.divisor)
                        if buf is not flat:
                            flat.copy_(buf)
                        if not (len(grads) == 1 and grads[0].is_contiguous()):
                            off = 0
                            for g in grads:
                                n = g.numel()
                                g.copy_(flat[off : off + n].view_as(g))
                                off += n
                        done_evt = torch.cuda.Event()
                        done_evt.record(comm_stream)
                    torch.cuda.current_stream(device).wait_event(done_evt)
                    for g in grads:
                        g.record_stream(torch.cuda.current_stream(device))
                else:
                    if work is not None:
                        work.wait()
                    if self.divisor > 1:
                        buf.div_(self.divisor)
                    if buf is not flat:
                        flat.copy_(buf)
                    if not (len(grads) == 1 and grads[0].is_contiguous()):
                        off = 0
                        for g in grads:
                            n = g.numel()
                            g.copy_(flat[off : off + n].view_as(g))
                            off += n
            self._inflight.clear()

        for s in self._ready:
            s.clear()
        self._next_bucket = 0
        self._callback_queued = False


def install_coalesced_ep_allreduce(
    backbone: nn.Module,
    *,
    layers_per_bucket: int = 4,
    all_reduce_fn=None,
) -> _CoalescedEPGradAllReduceCoordinator | None:
    """Replace per-parameter EP replicated-param sync hooks on ``backbone`` with reverse-layer-ordered
    ``layers_per_bucket`` async AllReduce buckets on ``dp_comm_stream``. Idempotent."""
    existing = getattr(backbone, "_halo_coalesced_ep_ar", None)
    if existing is not None:
        return existing
    if not _coalesced_ep_allreduce_enabled():
        return None
    layers = getattr(backbone, "layers", None)
    if not layers:
        return None

    ep_moes: list[nn.Module] = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "ep_config") or not hasattr(mlp, "_dp_averaged_named_params"):
            continue
        ep_cfg = mlp.ep_config
        if not (getattr(ep_cfg, "uses_backward_grad_hooks", False) and getattr(ep_cfg, "has_grad_sync_peers", False)):
            continue
        if not getattr(mlp, "_grad_sync_hooks", None):
            continue
        ep_moes.append(mlp)

    if len(ep_moes) < max(2, layers_per_bucket):
        return None

    ref_cfg = ep_moes[0].ep_config
    ref_key = (ref_cfg.dp_scope_group, int(ref_cfg.stage_world_size), bool(ref_cfg.fp32_grad_reduce))
    for moe in ep_moes[1:]:
        cfg = moe.ep_config
        if (cfg.dp_scope_group, int(cfg.stage_world_size), bool(cfg.fp32_grad_reduce)) != ref_key:
            return None

    # Build deterministic reverse-layer buckets (backward executes L-1 -> 0), sub-grouped by (dtype, device).
    rev_moes = list(reversed(ep_moes))
    buckets: list[tuple[nn.Parameter, ...]] = []
    param_to_moe: dict[int, nn.Module] = {}
    for start in range(0, len(rev_moes), layers_per_bucket):
        chunk_moes = rev_moes[start : start + layers_per_bucket]
        by_key: dict[tuple[torch.dtype, torch.device], list[nn.Parameter]] = {}
        seen_ids: set[int] = set()
        for moe in chunk_moes:
            for _name, p in moe._dp_averaged_named_params():
                if not p.requires_grad or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                by_key.setdefault((p.dtype, p.device), []).append(p)
                param_to_moe[id(p)] = moe
        for _, grp_params in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            if grp_params:
                buckets.append(tuple(grp_params))

    if not buckets:
        return None

    # Remove per-param synchronous hooks and replace with coalesced async bucket hooks.
    old_count = 0
    for moe in ep_moes:
        old_count += len(moe._grad_sync_hooks)
        for handle in moe._grad_sync_hooks:
            handle.remove()
        moe._grad_sync_hooks.clear()

    coord = _CoalescedEPGradAllReduceCoordinator(
        buckets,
        divisor=ref_key[1],
        group=ref_key[0],
        fp32=ref_key[2],
        all_reduce_fn=all_reduce_fn,
    )
    for b_idx, b_params in enumerate(buckets):
        for p in b_params:
            hook_handle = p.register_post_accumulate_grad_hook(functools.partial(coord.on_param_grad, b_idx))
            param_to_moe[id(p)]._grad_sync_hooks.append(hook_handle)

    backbone._halo_coalesced_ep_ar = coord
    if is_global_main_process():
        logger.info(
            f"Coalesced {old_count} EP replicated-param sync AllReduce hooks into {len(buckets)} "
            f"async {layers_per_bucket}-layer buckets (divisor={ref_key[1]}, fp32={ref_key[2]})"
        )
    return coord


def flush_coalesced_ep_allreduce(model: nn.Module) -> None:
    """Flush any in-flight coalesced EP replicated-param AllReduce coordinator attached under ``model``."""
    for mod in model.modules():
        coord = getattr(mod, "_halo_coalesced_ep_ar", None)
        if coord is not None:
            coord.flush()


def _extract_backbone_hidden(outputs) -> torch.Tensor | None:
    lhs = getattr(outputs, "last_hidden_state", None)
    if isinstance(lhs, torch.Tensor):
        return lhs
    if isinstance(outputs, tuple) and outputs and isinstance(outputs[0], torch.Tensor):
        return outputs[0]
    return None


def _build_tape_sac_text_model_forward(orig_forward):
    """Wrap a HuggingFace ``TextModel.forward`` with :class:`TapeSACController` without duplicating mask/RoPE/cache
    code. No-ops cleanly during eval, inference, cached decode, or when disabled."""

    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        causal_metadata = kwargs.pop(CAUSAL_BATCH_KEY, None)

        def _call_orig():
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if not self.training or not torch.is_grad_enabled() or cache is not None or use_cache:
            flush_model_pipelined_optimizers(self)
            for layer in getattr(self, "layers", ()):
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    wait_pipelined_expert_module(mlp)
            return _call_orig()

        if not getattr(self, "_halo_coalesced_ep_ar_checked", False):
            self._halo_coalesced_ep_ar_checked = True
            install_coalesced_ep_allreduce(self)

        src = inputs_embeds if inputs_embeds is not None else input_ids
        if src is None or src.ndim < 2:
            return _call_orig()

        num_layers = getattr(getattr(self, "config", None), "num_hidden_layers", len(self.layers))
        layers = list(self.layers[:num_layers])
        if not layers:
            return _call_orig()

        device = (
            inputs_embeds.device
            if inputs_embeds is not None
            else (
                self.embed_tokens.weight.device
                if hasattr(self, "embed_tokens") and hasattr(self.embed_tokens, "weight")
                else src.device
            )
        )
        batch_size = int(src.shape[0])
        seq_len = int(src.shape[1])
        is_qwen3_backbone = isinstance(self, qwen3_modeling.Qwen3Model)

        def _call_with_static_graphs():
            if not is_qwen3_backbone or not _supports_qwen3_static_graphs(layers):
                return _call_orig()
            runner = get_or_create_static_graph_runner(self)
            all_t0 = is_active_all_tier_0(layers)
            full_eligible = all_t0 and _is_plain_uniform_causal_batch(
                layers,
                batch_size,
                seq_len,
                attention_mask,
                position_ids,
                kwargs,
                causal_metadata=causal_metadata,
            )
            with runner.step_scope(
                layers,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
                all_tier_0=all_t0,
                build_layer_fns=_build_qwen3_graph_layer_fns,
                full_layer_eligible=full_eligible,
                build_full_layer_fn=_build_qwen3_full_graph_layer_fn,
            ) as active_runner:
                out = _call_orig()
                if active_runner is not None:
                    active_runner.track_step_output(_extract_backbone_hidden(out))
                return out

        ctrl = get_or_create_tape_sac_controller(self)
        return ctrl.run_backbone_forward(
            self,
            layers,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            call_orig=_call_with_static_graphs,
            extract_output_tensor=_extract_backbone_hidden,
        )

    forward._halo_causal_batch_metadata = True
    return forward


def _build_qwen3_5_decoder_layer_forward(orig_forward, *, is_moe: bool):
    """Decoder-layer wrapper supporting TapeSAC (Tier-0/1/2/F, preserving ``RecomputeScope`` via
    ``self._gradient_checkpointing_func`` on Tier-2 MLP/MoE sub-blocks) and deadlock-free EP shared-expert overlap."""

    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        with layer_sac_context(self) as (tier, _save_h):
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

            if self.block_type == "linear_attention":
                hidden_states = self.linear_attn(
                    hidden_states=hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            else:
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )

            if (
                tier == TIER_2
                and self.training
                and torch.is_grad_enabled()
                and can_subblock_checkpoint(self, hidden_states)
            ):
                hidden_states = residual + hidden_states
                residual = hidden_states

                def _run_mlp(h: torch.Tensor) -> torch.Tensor:
                    normed = self.post_attention_layernorm(h)
                    if is_moe:
                        return _run_qwen3_5_ep_moe_overlap(self.mlp, normed)
                    out = self.mlp(normed)
                    return out[0] if isinstance(out, tuple) else out

                mlp_out = self._gradient_checkpointing_func(_run_mlp, hidden_states)
            else:
                post_norm = self.post_attention_layernorm
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype in _LORA_FAST_DTYPES
                    and _can_use_fused_qwen3_5_norm(post_norm)
                ):
                    residual, normed = fused_add_rmsnorm(
                        residual, hidden_states, post_norm.weight, _norm_eps(post_norm), zero_centered=True
                    )
                else:
                    residual = residual + hidden_states
                    normed = post_norm(residual)
                if is_moe:
                    mlp_out = _run_qwen3_5_ep_moe_overlap(self.mlp, normed)
                else:
                    out = self.mlp(normed)
                    mlp_out = out[0] if isinstance(out, tuple) else out

            return residual + mlp_out

    forward._halo_tape_sac_layer = True
    return forward


def _build_qwen3_decoder_layer_forward(orig_forward):
    """``Qwen3DecoderLayer`` wrapper supporting TapeSAC Tier-0/1/2/F, fused QKV+QK-Norm+RoPE + direct BSHD
    FlashAttention + fused residual-add RMSNorm, and Tier-0 static-shape CUDA Graph subgraph replay."""

    @takes_legacy_cache_names
    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        with layer_sac_context(self) as (tier, _save_h):
            if tier != TIER_2 and _can_use_qwen3_layer_split_path(
                self, hidden_states, position_embeddings, cache, kwargs
            ):
                assert position_embeddings is not None
                cos, sin = position_embeddings
                runner = active_static_graph_runner()
                fa_kwargs = dict(kwargs)
                if position_ids is not None and "position_ids" not in fa_kwargs:
                    fa_kwargs["position_ids"] = position_ids
                if runner is not None and runner.is_replaying:
                    layer_idx = runner.layer_index(self)
                    if layer_idx is not None:
                        if (
                            runner.is_full_layer_replaying
                            and (attention_mask is None or attention_mask.ndim == 2)
                            and runner.can_replay_full_layer(layer_idx, hidden_states, cos, sin)
                        ):
                            return runner.replay_full_layer(layer_idx, hidden_states, cos, sin)
                        if runner.can_replay_layer(layer_idx, hidden_states, cos, sin):
                            q_bshd, k_bshd, v_bshd = runner.replay_subgraph_a(layer_idx, hidden_states, cos, sin)
                            attn_out = _run_qwen3_direct_bshd_fa(
                                self.self_attn, q_bshd, k_bshd, v_bshd, attention_mask, **fa_kwargs
                            )
                            return runner.replay_subgraph_b(layer_idx, hidden_states, attn_out)

                q_bshd, k_bshd, v_bshd = _run_qwen3_attn_pre(self, hidden_states, cos, sin)
                attn_out = _run_qwen3_direct_bshd_fa(
                    self.self_attn, q_bshd, k_bshd, v_bshd, attention_mask, **fa_kwargs
                )
                if runner is not None and runner.is_observing:
                    layer_idx = runner.layer_index(self)
                    if layer_idx is not None:
                        runner.record_observation(
                            layer_idx,
                            hidden_states=hidden_states,
                            cos=cos,
                            sin=sin,
                            attn_out=attn_out,
                        )
                return _run_qwen3_post_attn_mlp(self, hidden_states, attn_out)

            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            if (
                tier == TIER_2
                and self.training
                and torch.is_grad_enabled()
                and can_subblock_checkpoint(self, hidden_states)
            ):
                hidden_states = residual + hidden_states
                residual = hidden_states

                def _run_mlp(h: torch.Tensor) -> torch.Tensor:
                    return self.mlp(self.post_attention_layernorm(h))

                mlp_out = self._gradient_checkpointing_func(_run_mlp, hidden_states)
            else:
                post_norm = self.post_attention_layernorm
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype in _LORA_FAST_DTYPES
                    and _can_use_fused_qwen3_norm(post_norm)
                ):
                    residual, normed = fused_add_rmsnorm(
                        residual, hidden_states, post_norm.weight, _norm_eps(post_norm), zero_centered=False
                    )
                else:
                    residual = residual + hidden_states
                    normed = post_norm(residual)
                mlp_out = self.mlp(normed)

            return residual + mlp_out

    forward._halo_tape_sac_layer = True
    return forward


_FUSED_GRAD_NORM_ATTR = "_halo_qwen3_5_fused_grad_norm"
_DEFER_EXPERT_DIV_ATTR = "_halo_qwen3_5_defer_expert_div"
_grad_norm_tls = threading.local()


def _defer_expert_divide_enabled() -> bool:
    """Opt-out switch for folding single-group EP expert ``grad.div_(world_size)`` into ``AdamWBF16``."""
    return env_flag("HALO_DEFER_EXPERT_DIVIDE", True)


def _is_qwen3_or_qwen3_5_model(model: nn.Module) -> bool:
    model_types = set(config_model_types(getattr(model, "config", None)))
    return "qwen3" in model_types or any(mt.startswith("qwen3_5") for mt in model_types)


def _has_external_pre_optimizer_step_callback(trainer: Any) -> bool:
    """True if a non-Halo TrainerCallback overrides ``on_pre_optimizer_step`` and may inspect expert ``param.grad``."""
    handler = getattr(trainer, "callback_handler", None)
    if handler is None:
        return False
    try:
        from transformers import TrainerCallback  # noqa: PLC0415
    except ImportError:
        return True
    for cb in getattr(handler, "callbacks", ()):
        cls = type(cb)
        if cls.on_pre_optimizer_step is not TrainerCallback.on_pre_optimizer_step and not cls.__module__.startswith(
            "halo."
        ):
            return True
    return False


def _qwen3_5_deferrable_expert_optimizer(
    trainer: Any, ep_cfg: Any, expert_params: list[nn.Parameter], expert_divisor: int
) -> Any | None:
    """Return the underlying ``AdamWBF16`` optimizer when single-group Qwen3/Qwen3.5 EP expert grad division can be
    folded bit-exactly into the optimizer launch and fp32 global norm scaling, else ``None``."""
    if not _defer_expert_divide_enabled():
        return None
    if not getattr(trainer, "_qwen3_5_defer_expert_divide_active", False):
        return None
    if getattr(trainer, "_materializing_optimizer_state", False):
        return None
    if expert_divisor <= 1 or (expert_divisor & (expert_divisor - 1)) != 0:
        return None
    if getattr(ep_cfg, "expert_lora", None) is not None:
        return None
    if not expert_params:
        return None
    top_model_fn = getattr(trainer, "_top_level_model", None)
    top_model = top_model_fn() if callable(top_model_fn) else getattr(trainer, "model", None)
    if top_model is None or not _is_qwen3_or_qwen3_5_model(top_model):
        return None
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if optimizer is None or not hasattr(optimizer, "defer_grad_divisor"):
        return None
    if _has_external_pre_optimizer_step_callback(trainer):
        return None
    for param in expert_params:
        if getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None):
            return None
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not all(id(p) in owned for p in expert_params):
        return None
    return optimizer


def _patch_grad_norm_and_expert_divide() -> bool:
    """Install idempotent 0-sensitive-path hooks for fused Triton ``local_grad_norm_sq`` (replaces hundreds of
    ``multi_tensor_apply_kernel`` launches with ~2-3 fused launches) and single-group EP power-of-two deferred
    expert gradient division (eliminating the full-expert-HBM ``grad.div_(divisor)`` pass)."""
    try:
        import halo.trainers.parallelism.grad_clipping as grad_clipping_mod  # noqa: PLC0415
        import halo.trainers.parallelism.grad_sync as grad_sync_mod  # noqa: PLC0415
    except ImportError:
        return False

    changed = False

    if not getattr(grad_clipping_mod.local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, False):
        orig_local_grad_norm_sq = grad_clipping_mod.local_grad_norm_sq

        @functools.wraps(orig_local_grad_norm_sq)
        def _qwen3_5_local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
            res = (
                fused_grad_norm_sq(shards, device=device)
                if fused_grad_norm_enabled()
                else orig_local_grad_norm_sq(shards, device=device)
            )
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] == id(shards):
                return res * pending[1]
            return res

        setattr(_qwen3_5_local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, True)
        grad_clipping_mod.local_grad_norm_sq = _qwen3_5_local_grad_norm_sq
        changed = True

    clip_mixin = getattr(grad_clipping_mod, "GradientClippingMixin", None)
    sync_mixin = getattr(grad_sync_mod, "GradientSyncMixin", None)
    if (
        clip_mixin is not None
        and sync_mixin is not None
        and not getattr(sync_mixin._run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, False)
    ):
        orig_global_norm_clip = clip_mixin._global_norm_clip
        orig_bucket_grad_shards = clip_mixin._bucket_grad_shards
        orig_compute_global_grad_norm = clip_mixin._compute_global_grad_norm
        orig_run_deferred_grad_sweep = sync_mixin._run_deferred_grad_sweep
        require_ep_config = grad_sync_mod.require_ep_config
        claim_optimizer_step = grad_sync_mod.claim_optimizer_step

        @functools.wraps(orig_global_norm_clip)
        def _patched_global_norm_clip(self, path: str, sync, *, defer_to_optimizer: bool):
            def _flush_ar() -> None:
                top_fn = getattr(self, "_top_level_model", None)
                top = top_fn() if callable(top_fn) else getattr(self, "model", None)
                if isinstance(top, nn.Module):
                    flush_coalesced_ep_allreduce(top)

            if not defer_to_optimizer:

                def _wrapped_sync_plain(params: list) -> None:
                    _flush_ar()
                    sync(params)

                return orig_global_norm_clip(self, path, _wrapped_sync_plain, defer_to_optimizer=False)

            def _wrapped_sync(params: list) -> None:
                _flush_ar()
                can_defer = _defer_expert_divide_enabled() and self._grad_scale_deferring_optimizer(params) is not None
                self._qwen3_5_defer_expert_divide_active = can_defer
                try:
                    sync(params)
                finally:
                    self._qwen3_5_defer_expert_divide_active = False

            return orig_global_norm_clip(self, path, _wrapped_sync, defer_to_optimizer=True)

        @functools.wraps(orig_run_deferred_grad_sweep)
        def _patched_run_deferred_grad_sweep(self) -> None:
            if not getattr(self, "_qwen3_5_defer_expert_divide_active", False):
                return orig_run_deferred_grad_sweep(self)
            ep_cfg = require_ep_config(self._ep_config)
            if not ep_cfg.runs_post_backward_sweep or ep_cfg.sweep_reduces_across_replicas:
                return orig_run_deferred_grad_sweep(self)
            expert_params, _, _ = self._classify_deferred_params(ep_cfg)
            expert_divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
            present = [param for param in expert_params if param.grad is not None]
            deferred_opt = _qwen3_5_deferrable_expert_optimizer(self, ep_cfg, present, expert_divisor)
            if deferred_opt is None:
                return orig_run_deferred_grad_sweep(self)
            if not claim_optimizer_step(self, "_deferred_sweep_last_step"):
                raise RuntimeError(
                    f"_run_deferred_grad_sweep ran twice at global_step={self.state.global_step}: the expert "
                    f"SUM/world_size leg is not idempotent — a second pass halves every expert gradient."
                )
            deferred_opt.defer_grad_divisor(present, float(expert_divisor))
            self._qwen3_5_deferred_expert_divisor = (self.state, self.state.global_step, float(expert_divisor))

        @functools.wraps(orig_bucket_grad_shards)
        def _patched_bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
            buckets = orig_bucket_grad_shards(self, params)
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] is None:
                pending[0] = id(buckets["expert"])
            return buckets

        @functools.wraps(orig_compute_global_grad_norm)
        def _patched_compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
            deferred_div = getattr(self, "_qwen3_5_deferred_expert_divisor", None)
            self._qwen3_5_deferred_expert_divisor = None
            state = getattr(self, "state", None)
            if (
                deferred_div is None
                or state is None
                or deferred_div[0] is not state
                or deferred_div[1] != state.global_step
            ):
                return orig_compute_global_grad_norm(self, params)
            inv = 1.0 / deferred_div[2]
            prev = getattr(_grad_norm_tls, "deferred_expert", None)
            _grad_norm_tls.deferred_expert = [None, inv * inv]
            try:
                return orig_compute_global_grad_norm(self, params)
            finally:
                _grad_norm_tls.deferred_expert = prev

        setattr(_patched_global_norm_clip, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_bucket_grad_shards, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_compute_global_grad_norm, _DEFER_EXPERT_DIV_ATTR, True)
        clip_mixin._global_norm_clip = _patched_global_norm_clip
        clip_mixin._bucket_grad_shards = _patched_bucket_grad_shards
        clip_mixin._compute_global_grad_norm = _patched_compute_global_grad_norm
        sync_mixin._run_deferred_grad_sweep = _patched_run_deferred_grad_sweep
        changed = True

    return changed


def apply_qwen3_5_patches() -> None:
    """Install Qwen3.5 (dense and MoE) runtime patches: compacted FLCE on MoE heads, persistent fused GDN with
    saved-state toggle, single-pass partial-RoPE, Hopper-verified FA3 dispatch, fused strided gated attention output,
    packed LoRA / multi-linear projections, 0-sensitive-path TapeSAC, and deadlock-free EP shared-expert overlap."""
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
        qwen3_5_moe_modeling.Qwen3_5MoeTextModel,
        _build_tape_sac_text_model_forward(qwen3_5_moe_modeling.Qwen3_5MoeTextModel.forward),
    )
    patch_layer_forward(
        qwen3_5_modeling.Qwen3_5TextModel,
        _build_tape_sac_text_model_forward(qwen3_5_modeling.Qwen3_5TextModel.forward),
    )
    patch_layer_forward(
        qwen3_5_moe_modeling.Qwen3_5MoeDecoderLayer,
        _build_qwen3_5_decoder_layer_forward(qwen3_5_moe_modeling.Qwen3_5MoeDecoderLayer.forward, is_moe=True),
    )
    patch_layer_forward(
        qwen3_5_modeling.Qwen3_5DecoderLayer,
        _build_qwen3_5_decoder_layer_forward(qwen3_5_modeling.Qwen3_5DecoderLayer.forward, is_moe=False),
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
    if not getattr(peft_lora_layer.Linear.forward, "_halo_fused_peft_lora", False):
        patch_layer_forward(
            peft_lora_layer.Linear,
            _build_fused_peft_lora_forward(peft_lora_layer.Linear.forward),
        )
    _patch_grad_norm_and_expert_divide()
    _patched_families.add("qwen3_5")
    if is_global_main_process():
        logger.info(
            "Patched Qwen3.5 (compacted FLCE, persistent GDN, partial RoPE, Hopper FA3 probe, "
            "gated attn output, packed/multi-linear projections, TapeSAC, 4/4 Split-Sandwich EP overlap, "
            "fused grad norm/clip hooks)"
        )


def apply_qwen3_patches() -> None:
    """Install Qwen3 runtime patches: compacted FLCE on ``Qwen3ForCausalLM``, packed frozen-base LoRA / multi-linear
    QKV and SwiGLU MLP projections, zero-cast 1-bit-dropout single LoRA linear, and 0-sensitive-path TapeSAC."""
    if "qwen3" in _patched_families:
        return
    patch_layer_forward(
        qwen3_modeling.Qwen3ForCausalLM,
        _build_qwen3_causal_lm_forward(qwen3_modeling.Qwen3ForCausalLM.forward),
    )
    patch_layer_forward(
        qwen3_modeling.Qwen3Model,
        _build_tape_sac_text_model_forward(qwen3_modeling.Qwen3Model.forward),
    )
    patch_layer_forward(
        qwen3_modeling.Qwen3DecoderLayer,
        _build_qwen3_decoder_layer_forward(qwen3_modeling.Qwen3DecoderLayer.forward),
    )
    patch_layer_forward(
        qwen3_modeling.Qwen3Attention,
        _build_fused_qwen3_attn_forward(qwen3_modeling.Qwen3Attention.forward),
    )
    patch_layer_forward(
        qwen3_modeling.Qwen3MLP,
        _build_fused_swiglu_mlp_forward(qwen3_modeling.Qwen3MLP.forward),
    )
    if not getattr(peft_lora_layer.Linear.forward, "_halo_fused_peft_lora", False):
        patch_layer_forward(
            peft_lora_layer.Linear,
            _build_fused_peft_lora_forward(peft_lora_layer.Linear.forward),
        )
    _patch_grad_norm_and_expert_divide()
    _patched_families.add("qwen3")
    if is_global_main_process():
        logger.info(
            "Patched Qwen3 (compacted FLCE, packed LoRA QKV + SwiGLU, 1-bit LoRA linear, TapeSAC, "
            "fused grad norm/clip hooks)"
        )
