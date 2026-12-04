"""CPU-built supervision metadata for the fused causal-LM head."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from time import monotonic
from typing import Any, NamedTuple

import torch

from halo.env import env_flag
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


class StagedBatch(NamedTuple):
    batch: dict[str, Any]
    tensors: tuple[torch.Tensor, ...]
    ready: torch.cuda.Event


class PinnedBatchStaging:
    """Two byte-bounded host slots for a rank-local loader that owns device placement."""

    def __init__(self, device: torch.device, slot_bytes: int):
        if slot_bytes <= 0:
            raise ValueError("slot_bytes must be positive")
        self.device = device
        self.misses: Counter[str] = Counter()
        self._slots: list[tuple[torch.Tensor, torch.cuda.Event | None]] = []
        if env_flag("HALO_LCE_PINNED_BATCH_STAGING") and device.type == "cuda" and torch.cuda.is_available():
            self._stream = torch.cuda.Stream(device=device)
            self.device = self._stream.device
            self._slots = [(torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True), None) for _ in range(2)]

    @torch.no_grad()
    def stage(self, batch: dict[str, Any], *, ready_by: float) -> StagedBatch | None:
        """Enqueue before a monotonic deadline or return None for the caller's stock transfer."""
        if not self._slots:
            return None
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                return None
        if not monotonic() < ready_by:
            self.misses["deadline"] += 1
            return None

        slot = next((i for i, (_, event) in enumerate(self._slots) if event is None or event.query()), None)
        if slot is None:
            self.misses["busy"] += 1
            return None
        host, _ = self._slots[slot]
        views: dict[int, tuple[torch.Tensor, int, int]] = {}
        used = 0
        for value in batch.values():
            if not isinstance(value, torch.Tensor):
                if (
                    value is None
                    or type(value) in (int, bool)
                    or (type(value) is tuple and all(type(item) is int for item in value))
                ):
                    continue
                self.misses["layout"] += 1
                return None
            if (
                type(value) is not torch.Tensor
                or value.device.type != "cpu"
                or value.layout is not torch.strided
                or not value.is_contiguous()
                or value.is_quantized
                or value.has_names()
                or value.is_conj()
                or value.is_neg()
                or value.ndim == 0
                or value.requires_grad
            ):
                self.misses["layout"] += 1
                return None
            if id(value) not in views:
                width = value.element_size()
                start = (used + width - 1) // width * width
                used = start + value.nbytes
                views[id(value)] = (value, start, used)
        if used > host.numel():
            self.misses["capacity"] += 1
            return None
        if not views:
            return None

        pinned = {}
        for identity, (value, start, end) in views.items():
            tensor = host[start:end].view(value.dtype).view(value.shape)
            tensor.copy_(value)
            pinned[identity] = tensor
        if not monotonic() < ready_by:
            self.misses["deadline"] += 1
            return None

        try:
            with torch.cuda.stream(self._stream):
                ready = torch.cuda.Event()
                device_tensors = {
                    identity: tensor.to(self.device, non_blocking=True) for identity, tensor in pinned.items()
                }
                ready.record(self._stream)
        except RuntimeError:
            # Without a recorded event, this pool cannot tell when the copy stops reading the slot.
            self._slots.pop(slot)
            raise
        self._slots[slot] = (host, ready)
        output = {key: device_tensors.get(id(value), value) for key, value in batch.items()}
        return StagedBatch(output, tuple(device_tensors.values()), ready)

    def consume(self, staged: StagedBatch) -> dict[str, Any]:
        """Hand off to the current consumer stream without blocking the host."""
        batch, tensors, ready = staged
        consumer = torch.cuda.current_stream(self.device)
        if not ready.query():
            self.misses["consumer_wait"] += 1
        consumer.wait_event(ready)
        for tensor in tensors:
            tensor.record_stream(consumer)
        return batch
