"""CPU-prepared targets and attention layout for single-device causal SFT."""

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

CAUSAL_BATCH_KEY = "halo_causal_batch"
_LAYOUT_FIELDS = ("attention_mask", "position_ids", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def causal_batch_metadata_enabled() -> bool:
    return env_flag("HALO_CAUSAL_BATCH_METADATA")


def causal_layout_signature(batch: Mapping) -> str:
    """Describe the shape of the attention inputs without reading any tensor values."""
    fields = []
    for key in _LAYOUT_FIELDS:
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            fields.append((tuple(value.shape), value.dtype))
        elif value is None or type(value) is int:
            fields.append(value)
        else:
            return ""
    return repr(tuple(fields))


def has_unmodified_causal_layout(batch: Mapping) -> bool:
    """Whether the transferred attention inputs have not been edited in place."""
    return all(
        not isinstance(field, torch.Tensor) or not field.is_cuda or (not field.is_inference() and field._version == 0)
        for field in (batch.get(key) for key in _LAYOUT_FIELDS)
    )


def is_uniform_causal_layout(batch: Mapping, batch_size: int, seq_len: int) -> bool:
    """Test the mask and segment values against the dense causal graph's layout."""
    mask, positions, cu_q, cu_k, max_q, max_k = (batch.get(key) for key in _LAYOUT_FIELDS)
    checks = []
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.shape != (batch_size, seq_len):
            return False
        checks.append((mask != 0).all())
    if cu_q is not None or cu_k is not None:
        if cu_q is None:
            return False
        for maximum in (max_q, max_k):
            if isinstance(maximum, torch.Tensor):
                checks.append((maximum == seq_len).all())
            elif maximum is not None and int(maximum) != seq_len:
                return False
        for offsets in (cu_q, None if cu_k is cu_q else cu_k):
            if offsets is not None:
                if not isinstance(offsets, torch.Tensor) or offsets.shape != (batch_size + 1,):
                    return False
                expected = torch.arange(
                    0, (batch_size + 1) * seq_len, seq_len, device=offsets.device, dtype=offsets.dtype
                )
                checks.append((offsets == expected).all())
    if positions is not None:
        if not isinstance(positions, torch.Tensor) or positions.shape not in ((1, seq_len), (batch_size, seq_len)):
            return False
        checks.extend(((positions[:, 0] == 0).all(), (positions[:, 1:] == positions[:, :-1] + 1).all()))
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for check in checks:
        by_device.setdefault(check.device, []).append(check)
    return all(bool(group[0] if len(group) == 1 else torch.stack(group).all()) for group in by_device.values())


class CausalBatchCollator:
    """Attach metadata after padding and masking for SFT inputs that only move devices after collation."""

    def __init__(self, inner):
        self.inner = inner

    @property
    def required_dataset_columns(self) -> tuple[str, ...]:
        return getattr(self.inner, "required_dataset_columns", ())

    def __call__(self, features):
        batch = self.inner(features)
        labels = batch.get("labels")
        input_ids = batch.get("input_ids")
        if (
            not isinstance(labels, torch.Tensor)
            or labels.device.type != "cpu"
            or labels.dtype != torch.long
            or labels.is_inference()
            or labels.ndim != 2
            or not all(labels.shape)
            or not isinstance(input_ids, torch.Tensor)
            or labels.shape != input_ids.shape
            or batch.get("shift_labels") is not None
            or any(
                isinstance(batch.get(key), torch.Tensor) and batch[key].device.type != "cpu" for key in _LAYOUT_FIELDS
            )
        ):
            return batch
        shifted = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous()
        valid_idx = (shifted.flatten() != LABEL_IGNORE_INDEX).nonzero().flatten()
        batch[CAUSAL_BATCH_KEY] = {
            "shifted": shifted,
            "valid_idx": valid_idx,
            "labels_version": labels._version,
            "layout": causal_layout_signature(batch),
            "uniform": is_uniform_causal_layout(batch, *labels.shape),
        }
        return batch


def resolve_causal_targets(
    metadata: object, labels: torch.Tensor | None, input_ids: torch.Tensor | None, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use collator metadata only when the live label geometry still matches."""
    if (
        not isinstance(metadata, dict)
        or not isinstance(labels, torch.Tensor)
        or not isinstance(input_ids, torch.Tensor)
        or labels.ndim != 2
        or not all(labels.shape)
        or labels.shape != input_ids.shape
        or labels.dtype != torch.long
        or labels.device != input_ids.device
        or labels.is_inference()
        or ignore_index != LABEL_IGNORE_INDEX
    ):
        return None
    expected_version = 0 if labels.is_cuda else metadata.get("labels_version")
    if type(expected_version) is not int or labels._version != expected_version:
        return None
    shifted, valid_idx = metadata.get("shifted"), metadata.get("valid_idx")
    if (
        not isinstance(shifted, torch.Tensor)
        or not isinstance(valid_idx, torch.Tensor)
        or shifted.device != labels.device
        or valid_idx.device != labels.device
        or shifted.shape != labels.shape
        or valid_idx.ndim != 1
        or valid_idx.numel() > labels.numel() - labels.shape[0]
        or shifted.dtype != labels.dtype
        or valid_idx.dtype != torch.long
        or not shifted.is_contiguous()
        or not valid_idx.is_contiguous()
    ):
        return None
    return shifted, valid_idx


def build_causal_device_header(
    batch_size: int, seq_len: int, ignore_index: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate aligned, fixed-address views for positions, masked targets, denominator and replay seed."""
    tokens = batch_size * seq_len
    aligned_tokens = tokens + tokens % 2
    header = torch.empty(2 * aligned_tokens + 4, device=device, dtype=torch.long)
    positions, targets, denom, seed = header.split((aligned_tokens, aligned_tokens, 2, 2))
    pos_ids = positions[:tokens].view(batch_size, seq_len).copy_(torch.arange(seq_len, device=device))
    shifted = targets[:tokens].zero_()
    shifted.view(batch_size, seq_len)[:, -1].fill_(ignore_index)
    return pos_ids, shifted, denom.view(torch.float32)[0].fill_(-1), seed[0].fill_(1)
