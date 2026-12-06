"""A tensor-identity cache for versioned derived weights."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class WeightVersionCache:
    """Keyed by tensor identity plus a caller fingerprint, for values derived once per optimizer step. A ``weakref``
    finalizer evicts a collected weight's entry, so its reused ``id`` never serves a stale hit."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref, tuple, object]] = {}

    def get(self, weight: torch.Tensor, fingerprint: tuple) -> object | None:
        entry = self._entries.get(id(weight))
        if entry is None:
            return None
        ref, cached_fingerprint, value = entry
        if ref() is not weight or cached_fingerprint != fingerprint:
            return None
        return value

    def put(self, weight: torch.Tensor, fingerprint: tuple, value: object) -> None:
        wid = id(weight)
        entries = self._entries
        ref = weakref.ref(weight, lambda _ref, wid=wid: entries.pop(wid, None))
        entries[wid] = (ref, fingerprint, value)

    def __len__(self) -> int:
        return len(self._entries)
