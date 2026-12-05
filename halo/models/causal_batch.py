"""CPU-prepared targets and live attention layout checks for causal SFT."""

import weakref
from collections.abc import Mapping

import torch
from torch.nn import functional as F

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

CAUSAL_BATCH_KEY = "halo_causal_batch"
_SEAL_KEY = "_seal"
_LAYOUT_SEAL_KEY = "_layout_seal"
_LAYOUT_FIELDS = ("attention_mask", "position_ids", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _sig(t: torch.Tensor):
    return (t._version, t.shape, t.stride(), t.data_ptr())


def _all_layout_fields_on_cpu(batch: Mapping) -> bool:
    for key in _LAYOUT_FIELDS:
        val = batch.get(key)
        if isinstance(val, torch.Tensor):
            if val.device.type != "cpu" or val.is_inference():
                return False
        elif val is not None and type(val) is not int:
            return False
    return True


class _CausalTargetSeal:
    def __init__(self, *ts: torch.Tensor):
        self._e = tuple((weakref.ref(t), _sig(t)) for t in ts)

    def matches(self, *ts: torch.Tensor) -> bool:
        return all(r() is t and _sig(t) == s for (r, s), t in zip(self._e, ts, strict=True))

    def __reduce__(self):
        return (type(None), ())


class _CausalLayoutSeal:
    def __init__(self, batch_size: int, seq_len: int, uniform: bool, batch: Mapping):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.uniform = uniform
        entries = []
        for key in _LAYOUT_FIELDS:
            val = batch.get(key)
            if isinstance(val, torch.Tensor):
                entries.append((key, True, weakref.ref(val), _sig(val)))
            else:
                entries.append((key, False, None, val))
        self._entries = tuple(entries)

    def matches(self, batch: Mapping, batch_size: int, seq_len: int) -> bool:
        if batch_size != self.batch_size or seq_len != self.seq_len:
            return False
        for key, is_tensor, ref, expected in self._entries:
            cur = batch.get(key)
            if is_tensor:
                if (
                    not isinstance(cur, torch.Tensor)
                    or cur.is_inference()
                    or ref is None
                    or ref() is not cur
                    or _sig(cur) != expected
                ):
                    return False
            elif isinstance(cur, torch.Tensor) or type(cur) is not type(expected) or cur != expected:
                return False
        return True

    def __reduce__(self):
        return (type(None), ())


def _to_device(v, dev, nb: bool):
    if isinstance(v, torch.Tensor):
        return v.to(dev, non_blocking=nb)
    if isinstance(v, Mapping):
        return {k: _to_device(x, dev, nb) for k, x in v.items()}
    return type(v)(_to_device(x, dev, nb) for x in v) if isinstance(v, (tuple, list)) else v


class _CausalBatch(dict):
    def to(self, device, non_blocking: bool = False):
        lbl, ids, meta = self.get("labels"), self.get("input_ids"), self.get(CAUSAL_BATCH_KEY)
        on_cpu = isinstance(lbl, torch.Tensor) and lbl.device.type == "cpu"
        ok = on_cpu and self.get("shift_labels") is None and resolve_causal_targets(meta, lbl, ids, LABEL_IGNORE_INDEX)
        layout_ok = (
            on_cpu
            and isinstance(meta, dict)
            and lbl.ndim == 2
            and all(lbl.shape)
            and _all_layout_fields_on_cpu(self)
        )
        uniform_layout = is_uniform_causal_layout(self, int(lbl.shape[0]), int(lbl.shape[1])) if layout_ok else None
        moved = _CausalBatch({k: _to_device(v, device, non_blocking) for k, v in self.items()})
        if isinstance(m := moved.get(CAUSAL_BATCH_KEY), dict):
            if ok:
                lbl_m = moved["labels"]
                m["labels_version"] = lbl_m._version
                m[_SEAL_KEY] = _CausalTargetSeal(lbl_m, m["shifted"], m["valid_idx"])
            elif on_cpu or moved.get("labels") is not lbl:
                m.pop(_SEAL_KEY, None)
            if uniform_layout is not None:
                m[_LAYOUT_SEAL_KEY] = _CausalLayoutSeal(int(lbl.shape[0]), int(lbl.shape[1]), uniform_layout, moved)
            elif on_cpu or any(moved.get(k) is not self.get(k) for k in _LAYOUT_FIELDS):
                m.pop(_LAYOUT_SEAL_KEY, None)
        return moved


def causal_batch_metadata_enabled() -> bool:
    return env_flag("HALO_CAUSAL_BATCH_METADATA", default=True)


def is_uniform_causal_layout(batch: Mapping, batch_size: int, seq_len: int) -> bool:
    """Test the mask and segment values against the dense causal graph's layout."""
    if (
        isinstance(meta := batch.get(CAUSAL_BATCH_KEY), dict)
        and isinstance(seal := meta.get(_LAYOUT_SEAL_KEY), _CausalLayoutSeal)
        and seal.matches(batch, batch_size, seq_len)
    ):
        return seal.uniform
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
        ):
            return batch
        shifted = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous()
        valid_idx = (shifted.flatten() != LABEL_IGNORE_INDEX).nonzero().flatten()
        meta = {
            "shifted": shifted,
            "valid_idx": valid_idx,
            "labels_version": labels._version,
            _SEAL_KEY: _CausalTargetSeal(labels, shifted, valid_idx),
        }
        if _all_layout_fields_on_cpu(batch):
            batch_size, seq_len = int(labels.shape[0]), int(labels.shape[1])
            uniform_layout = is_uniform_causal_layout(batch, batch_size, seq_len)
            meta[_LAYOUT_SEAL_KEY] = _CausalLayoutSeal(batch_size, seq_len, uniform_layout, batch)
        batch[CAUSAL_BATCH_KEY] = meta
        return _CausalBatch(batch)


def resolve_causal_targets(
    metadata: object, labels: torch.Tensor | None, input_ids: torch.Tensor | None, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use collator metadata only when it matches the live next-token supervision."""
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
    expected_version = 0 if (labels.is_cuda or labels.is_pinned()) else metadata.get("labels_version")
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
    if isinstance(seal := metadata.get(_SEAL_KEY), _CausalTargetSeal) and seal.matches(labels, shifted, valid_idx):
        return shifted, valid_idx
    if not torch.equal(shifted[:, :-1], labels[:, 1:]) or not bool((shifted[:, -1] == ignore_index).all()):
        return None
    # Compare the full index set before any gather, including order, bounds and completeness.
    expected_idx = (shifted.flatten() != ignore_index).nonzero().flatten()
    if not torch.equal(valid_idx, expected_idx):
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
