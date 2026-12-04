"""CPU-built supervision metadata for the fused causal-LM head."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from halo.kernels.lce_targets import (
    LCE_LABELS_SHAPE_KEY,
    LCE_VALID_INDICES_KEY,
    LCE_VALID_TARGETS_KEY,
    compact_lce_targets,
)


def add_lce_target_metadata(batch: dict[str, Any]) -> dict[str, Any]:
    """Add CPU-built compacted target rows to a labelled, padded batch; leave other batches unchanged."""
    labels = batch.get("labels")
    if (
        not isinstance(labels, torch.Tensor)
        or labels.ndim != 2
        or labels.dtype != torch.long
        or labels.device.type != "cpu"
    ):
        return batch

    valid_indices, valid_targets = compact_lce_targets(labels)
    batch[LCE_VALID_INDICES_KEY] = valid_indices
    batch[LCE_VALID_TARGETS_KEY] = valid_targets
    batch[LCE_LABELS_SHAPE_KEY] = tuple(labels.shape)
    return batch


class LCELabelMetadataCollator:
    """Delegate collation, then attach compacted loss targets while they are still on the host."""

    def __init__(self, collator: Callable[[Sequence[Any]], dict[str, Any]]):
        self.collator = collator

    def __call__(self, features: Sequence[Any]) -> dict[str, Any]:
        return add_lce_target_metadata(self.collator(features))

    def __getattr__(self, name: str) -> Any:
        try:
            collator = object.__getattribute__(self, "collator")
        except AttributeError as error:
            raise AttributeError(name) from error
        return getattr(collator, name)
