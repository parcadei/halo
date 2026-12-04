"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.compacted_ce import FUSED_CE_DTYPES, compacted_linear_cross_entropy
from halo.kernels.lce_targets import (
    LCE_LABELS_SHAPE_KEY,
    LCE_VALID_INDICES_KEY,
    LCE_VALID_TARGETS_KEY,
    compact_lce_targets,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse, and so test monkeypatches of
# ``LigerForCausalLMLoss`` still take precedence over the big-chunk compacted CUDA fast path.
_TORCH_CROSS_ENTROPY = F.cross_entropy
_ORIG_LIGER_FOR_CAUSAL_LM_LOSS = LigerForCausalLMLoss


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (hasattr(tensor, "_local_tensor") or type(tensor).__name__ == "DTensor")


def _prepare_compacted_targets(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    ignore_index: int,
    valid_indices: torch.Tensor | None = None,
    valid_targets: torch.Tensor | None = None,
    labels_shape: tuple[int, ...] | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Return the total label rows and the indices and targets kept by compaction."""
    source = shift_labels if shift_labels is not None else labels
    assert source is not None
    if (
        shift_labels is None
        and ignore_index == LABEL_IGNORE_INDEX
        and (labels_shape is None or labels_shape == tuple(source.shape))
        and isinstance(valid_indices, torch.Tensor)
        and isinstance(valid_targets, torch.Tensor)
        and valid_indices.ndim == 1
        and valid_indices.shape == valid_targets.shape
        and valid_indices.dtype == valid_targets.dtype == torch.long
        and valid_indices.device == valid_targets.device == source.device
        and valid_indices.numel() <= source.numel()
    ):
        return source.numel(), valid_indices, valid_targets
    indices, targets = compact_lce_targets(source, shift=shift_labels is None, ignore_index=ignore_index)
    return source.numel(), indices, targets


def _can_use_compacted_ce(model: nn.Module, kwargs: dict) -> bool:
    """Whether ``_fused_causal_lm_loss`` qualifies for big-chunk compacted linear cross-entropy on CUDA."""
    if LigerForCausalLMLoss is not _ORIG_LIGER_FOR_CAUSAL_LM_LOSS:
        return False
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear) or type(lm_head).forward is not nn.Linear.forward:
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    if getattr(lm_head, "_forward_hooks", None) or getattr(lm_head, "_forward_pre_hooks", None):
        return False
    weight = getattr(lm_head, "weight", None)
    if type(weight) not in (torch.Tensor, nn.Parameter) or not weight.is_cuda or _is_dtensor(weight):
        return False
    if weight.dtype not in FUSED_CE_DTYPES:
        return False
    if kwargs.get("use_token_scaling", False) or kwargs.get("return_z_loss", False):
        return False
    if kwargs.get("return_cross_entropy_activation", False) or kwargs.get("return_predicted_tokens", False):
        return False
    if float(kwargs.get("lse_square_scale", 0.0) or 0.0) != 0.0:
        return False
    if kwargs.get("ce_weight") is not None or kwargs.get("weight") is not None or kwargs.get("softcap") is not None:
        return False
    label_smoothing = float(kwargs.get("label_smoothing", 0.0) or 0.0)
    return 0.0 <= label_smoothing < 1.0


def _compacted_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    return_token_accuracy: bool = False,
    compacted: tuple[int, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Run big-chunk compacted linear cross-entropy over non-ignored shifted targets, returning ``None`` on length
    mismatch so the caller can fall back cleanly."""
    if compacted is None:
        total_rows, valid_idx, valid_targets = _prepare_compacted_targets(labels, shift_labels, ignore_index)
    else:
        total_rows, valid_idx, valid_targets = compacted
    hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if hidden_flat.shape[0] != total_rows:
        return None
    idx = valid_idx if valid_idx.device == hidden_flat.device else valid_idx.to(hidden_flat.device)
    targets = (
        valid_targets
        if valid_targets.device == hidden_flat.device and valid_targets.dtype == torch.long
        else valid_targets.to(device=hidden_flat.device, dtype=torch.long)
    )
    valid_hidden = hidden_flat if idx.numel() == hidden_flat.shape[0] else hidden_flat.index_select(0, idx)
    return compacted_linear_cross_entropy(
        valid_hidden,
        lm_head_weight,
        targets,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        label_smoothing=label_smoothing,
        return_token_accuracy=return_token_accuracy,
    )


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    compacted: tuple[int, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel. On CUDA, big-chunk compacted linear cross-entropy reproduces the same objective in <= 512 MiB
    # chunks after compacting out ignored tokens and skips d_weight when lm_head.weight is frozen.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    if (
        _can_use_compacted_ce(model, kwargs)
        and fused_hidden_states.is_cuda
        and fused_hidden_states.dtype in FUSED_CE_DTYPES
    ):
        compacted_result = _compacted_causal_lm_loss(
            fused_hidden_states,
            model.lm_head.weight,
            labels,
            shift_labels,
            ignore_index=int(kwargs.get("ignore_index", LABEL_IGNORE_INDEX)),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            label_smoothing=float(kwargs.get("label_smoothing", 0.0) or 0.0),
            return_token_accuracy=bool(kwargs.get("return_token_accuracy", False)),
            compacted=compacted,
        )
        if compacted_result is not None:
            return compacted_result
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        lce_valid_indices = kwargs.pop(LCE_VALID_INDICES_KEY, None)
        lce_valid_targets = kwargs.pop(LCE_VALID_TARGETS_KEY, None)
        lce_labels_shape = kwargs.pop(LCE_LABELS_SHAPE_KEY, None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag
        # Compute valid-row compaction indices before the backbone runs so torch.nonzero does not drain a full forward
        # pipeline on CUDA.
        compacted = None
        if (
            skip_logits
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and _can_use_compacted_ce(self, kwargs)
        ):
            target_src = shift_labels if shift_labels is not None else labels
            if target_src is not None and target_src.is_cuda:
                compacted = _prepare_compacted_targets(
                    labels,
                    shift_labels,
                    int(kwargs.get("ignore_index", LABEL_IGNORE_INDEX)),
                    valid_indices=lce_valid_indices,
                    valid_targets=lce_valid_targets,
                    labels_shape=lce_labels_shape,
                )

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, compacted=compacted
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    lce_forward._halo_lce_target_metadata = True
    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
