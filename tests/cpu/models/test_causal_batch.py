"""Collator metadata and the fixed buffer used by causal graph replay."""

import pickle

import pytest
import torch
from accelerate.utils.operations import send_to_device
from torch.nn import functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.causal_batch import (
    CAUSAL_BATCH_KEY,
    CausalBatchCollator,
    build_causal_device_header,
    causal_batch_metadata_enabled,
    is_uniform_causal_layout,
    resolve_causal_targets,
)


@pytest.mark.parametrize(
    ("shape", "layout", "uniform"),
    [((1, 4096), "dense", True), ((2, 17), "padded", False), ((1, 17), "packed", False), ((2, 1), "dense", True)],
)
def test_collated_targets_match_causal_shift(shape, layout, uniform):
    batch_size, seq_len = shape
    ids = torch.arange(batch_size * seq_len).reshape(shape)
    labels = ids.clone()
    labels[:, ::3] = LABEL_IGNORE_INDEX
    attention_mask = torch.ones_like(ids)
    positions = torch.arange(seq_len).expand(shape).clone()
    offsets = torch.arange(0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32)
    if layout == "padded":
        attention_mask[:, -3:] = 0
        labels[:, -3:] = LABEL_IGNORE_INDEX
    if layout == "packed":
        positions[:, 9:] -= 9
        offsets = torch.tensor([0, 9, seq_len], dtype=torch.int32)
        labels[:, 9] = LABEL_IGNORE_INDEX

    source = {
        "labels": labels,
        "input_ids": ids,
        "attention_mask": attention_mask,
        "position_ids": positions,
        "cu_seq_lens_q": offsets,
        "cu_seq_lens_k": offsets,
    }
    with torch.no_grad():
        batch = CausalBatchCollator(lambda _: source.copy())([])
    metadata = batch[CAUSAL_BATCH_KEY]
    assert is_uniform_causal_layout(batch, *shape) is uniform
    shifted, indices = resolve_causal_targets(metadata, labels, ids, LABEL_IGNORE_INDEX)
    expected = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].flatten()
    torch.testing.assert_close(shifted.flatten(), expected, rtol=0, atol=0)
    torch.testing.assert_close(shifted.flatten()[indices], expected[expected != LABEL_IGNORE_INDEX], rtol=0, atol=0)
    assert not shifted.requires_grad and not indices.requires_grad


def test_target_metadata_refuses_changed_shape_dtype_or_ignore_index():
    labels = torch.full((1, 13), LABEL_IGNORE_INDEX, dtype=torch.long)
    collator = CausalBatchCollator(lambda _: {"labels": labels, "input_ids": labels.clone()})
    metadata = collator([])[CAUSAL_BATCH_KEY]
    assert resolve_causal_targets(metadata, labels, labels, LABEL_IGNORE_INDEX)[1].numel() == 0
    assert resolve_causal_targets(metadata, labels[:, :-1], labels[:, :-1], LABEL_IGNORE_INDEX) is None
    assert resolve_causal_targets(metadata, labels, labels, -1) is None
    for invalid in (
        dict(metadata, shifted=labels.float()),
        dict(metadata, shifted=labels.flatten()),
        dict(metadata, valid_idx=torch.zeros((1, 1), dtype=torch.long)),
        dict(metadata, valid_idx=torch.arange(labels.numel())),
        dict(metadata, valid_idx=torch.empty(0, dtype=torch.int32)),
        dict(metadata, shifted=torch.empty_like(labels, device="meta")),
    ):
        assert resolve_causal_targets(invalid, labels, labels, LABEL_IGNORE_INDEX) is None
    labels[0, 5] = 1
    assert resolve_causal_targets(metadata, labels, labels, LABEL_IGNORE_INDEX) is None


def test_targets_reject_same_shape_all_ignored_replacement():
    ids = torch.arange(17).view(1, -1)
    batch = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": ids.clone()})([])
    replacement = torch.full_like(batch["labels"], LABEL_IGNORE_INDEX)
    assert resolve_causal_targets(batch[CAUSAL_BATCH_KEY], replacement, ids, LABEL_IGNORE_INDEX) is None


@pytest.mark.parametrize("bad_index", [-1, 17, 1])
def test_targets_reject_out_of_bounds_or_duplicate_indices(bad_index):
    ids = torch.arange(17).view(1, -1)
    labels = ids.clone()
    metadata = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": labels})([])[CAUSAL_BATCH_KEY]
    metadata["valid_idx"][0] = bad_index
    assert resolve_causal_targets(metadata, labels, ids, LABEL_IGNORE_INDEX) is None


def test_device_header_reuses_addresses_for_changing_loss_masks():
    with torch.no_grad():
        header = build_causal_device_header(1, 17, LABEL_IGNORE_INDEX, torch.device("cpu"))
        positions, targets, denom, seed = header
        addresses = [tensor.data_ptr() for tensor in header]
        assert len({tensor.untyped_storage().data_ptr() for tensor in header}) == 1
        assert all(ptr % 16 == 0 for ptr in addresses)
        assert denom.item() == -1 and seed.item() == 1

        for labels in (torch.arange(17).view(1, -1), torch.full((1, 17), LABEL_IGNORE_INDEX)):
            metadata = CausalBatchCollator(lambda _: {"input_ids": labels, "labels": labels})([])[CAUSAL_BATCH_KEY]
            targets.view_as(labels).copy_(metadata["shifted"])
            seed.add_(1)
            assert [tensor.data_ptr() for tensor in header] == addresses
            torch.testing.assert_close(targets[:-1], labels[0, 1:], rtol=0, atol=0)
            assert targets[-1] == LABEL_IGNORE_INDEX
            torch.testing.assert_close(positions, torch.arange(17).view_as(positions), rtol=0, atol=0)


def test_fast_path_skips_sync_validation_for_collated_and_transferred_batches(monkeypatch):
    ids = torch.arange(34).view(2, 17)
    labels = ids.clone()
    labels[:, ::4] = LABEL_IGNORE_INDEX
    batch = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": labels})([])

    # Simulate CPU->CUDA transfer producing fresh tensor objects on device.
    orig_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: orig_to(self, *a, **kw).clone())
    moved = send_to_device(batch, torch.device("cpu"))
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
    assert moved["labels"] is not batch["labels"]

    # Simulate DataLoader worker IPC (pickle drops weakref seal) followed by transfer.
    unpickled = pickle.loads(pickle.dumps(batch))
    transferred_ipc = send_to_device(unpickled, torch.device("cpu"))

    def _forbid(*_args, **_kwargs):
        raise AssertionError("synchronizing validation should be skipped on sealed fast path")

    monkeypatch.setattr(torch, "equal", _forbid)
    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid)

    for candidate in (batch, moved, transferred_ipc):
        resolved = resolve_causal_targets(
            candidate[CAUSAL_BATCH_KEY], candidate["labels"], candidate["input_ids"], LABEL_IGNORE_INDEX
        )
        assert resolved is not None
        shifted, valid_idx = resolved
        expected = F.pad(candidate["labels"], (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:]
        assert shifted.shape == expected.shape and valid_idx.numel() == int((expected != LABEL_IGNORE_INDEX).sum())


def test_fast_path_falls_back_on_foreign_mutated_replaced_or_sliced_tensors(monkeypatch):
    ids = torch.arange(34).view(2, 17)
    labels = torch.where(ids % 5 == 0, LABEL_IGNORE_INDEX, ids)  # _version == 0 so replacements reach seal check
    batch = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": labels})([])
    meta = batch[CAUSAL_BATCH_KEY]

    real_equal = torch.equal
    calls = 0

    def _spy_equal(a, b):
        nonlocal calls
        calls += 1
        return real_equal(a, b)

    monkeypatch.setattr(torch, "equal", _spy_equal)

    # Foreign dict (no seal) and forged seal must fall back to full validation.
    foreign = {"shifted": meta["shifted"], "valid_idx": meta["valid_idx"], "labels_version": meta["labels_version"]}
    assert resolve_causal_targets(foreign, labels, ids, LABEL_IGNORE_INDEX) is not None
    assert calls > 0

    calls = 0
    forged = dict(meta, _seal=object())
    assert resolve_causal_targets(forged, labels, ids, LABEL_IGNORE_INDEX) is not None
    assert calls > 0

    # Replaced, reordered, and view tensors must fall back and reject mismatched labels.
    for bad_labels in (labels.flip(0), labels.flip(1), torch.full_like(labels, LABEL_IGNORE_INDEX)):
        calls = 0
        assert resolve_causal_targets(meta, bad_labels, ids, LABEL_IGNORE_INDEX) is None
        assert calls > 0

    calls = 0
    assert resolve_causal_targets(meta, labels.view_as(labels), ids, LABEL_IGNORE_INDEX) is not None
    assert calls > 0

    # Mutated shifted / valid_idx in place must fall back and reject.
    lbl_s = labels.clone()
    meta_s = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": lbl_s})([])[CAUSAL_BATCH_KEY]
    meta_s["shifted"][0, 0] = 999
    calls = 0
    assert resolve_causal_targets(meta_s, lbl_s, ids, LABEL_IGNORE_INDEX) is None
    assert calls > 0

    lbl_v = labels.clone()
    meta_v = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": lbl_v})([])[CAUSAL_BATCH_KEY]
    meta_v["valid_idx"][0] = 999
    calls = 0
    assert resolve_causal_targets(meta_v, lbl_v, ids, LABEL_IGNORE_INDEX) is None
    assert calls > 0

    # Storage swap without changing Python object identity must reject.
    swap_labels = ids.clone()
    swap_meta = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": swap_labels})([])[CAUSAL_BATCH_KEY]
    other = torch.full_like(swap_labels, LABEL_IGNORE_INDEX)
    swap_labels.set_(other.untyped_storage(), 0, swap_labels.shape, swap_labels.stride())
    assert resolve_causal_targets(swap_meta, swap_labels, ids, LABEL_IGNORE_INDEX) is None

    # Pre-transfer CPU mutation must prevent sealing during batch.to().
    tampered = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": ids.clone()})([])
    tampered["labels"][0, 1] = 999
    moved_tampered = send_to_device(tampered, torch.device("cpu"))
    assert "_seal" not in moved_tampered[CAUSAL_BATCH_KEY]
    assert (
        resolve_causal_targets(
            moved_tampered[CAUSAL_BATCH_KEY], moved_tampered["labels"], moved_tampered["input_ids"], LABEL_IGNORE_INDEX
        )
        is None
    )


def test_causal_batch_metadata_defaults_enabled(monkeypatch):
    monkeypatch.delenv("HALO_CAUSAL_BATCH_METADATA", raising=False)
    assert causal_batch_metadata_enabled() is True
    monkeypatch.setenv("HALO_CAUSAL_BATCH_METADATA", "0")
    assert causal_batch_metadata_enabled() is False
    monkeypatch.setenv("HALO_CAUSAL_BATCH_METADATA", "1")
    assert causal_batch_metadata_enabled() is True


@pytest.mark.parametrize("padded", [False, True])
def test_layout_seal_skips_sync_for_collated_transferred_and_ipc_batches(monkeypatch, padded):
    ids = torch.arange(34).view(2, 17)
    labels = ids.clone()
    mask = torch.ones_like(ids)
    if padded:
        mask[:, -2:] = 0
    positions = torch.arange(17).expand(2, 17).clone()
    batch = CausalBatchCollator(
        lambda _: {"input_ids": ids, "labels": labels, "attention_mask": mask, "position_ids": positions}
    )([])

    orig_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: orig_to(self, *a, **kw).clone())
    moved = send_to_device(batch, torch.device("cpu"))
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
    assert moved["attention_mask"] is not batch["attention_mask"]

    unpickled = pickle.loads(pickle.dumps(batch))
    transferred_ipc = send_to_device(unpickled, torch.device("cpu"))

    def _forbid(*_args, **_kwargs):
        raise AssertionError("live layout reduction should be skipped on sealed fast path")

    monkeypatch.setattr(torch, "stack", _forbid)
    monkeypatch.setattr(torch.Tensor, "all", _forbid)

    for candidate in (batch, moved, transferred_ipc):
        assert is_uniform_causal_layout(candidate, 2, 17) is (not padded)


def test_layout_seal_falls_back_on_mutation_replacement_or_pre_transfer_edit():
    ids = torch.arange(34).view(2, 17)
    labels = ids.clone()
    mask = torch.ones_like(ids)
    batch = CausalBatchCollator(lambda _: {"input_ids": ids, "labels": labels, "attention_mask": mask})([])
    assert is_uniform_causal_layout(batch, 2, 17) is True

    # In-place mutation invalidates the layout seal and falls back to live evaluation.
    batch["attention_mask"][0, -1] = 0
    assert is_uniform_causal_layout(batch, 2, 17) is False

    # Pre-transfer CPU mutation is re-evaluated on CPU before sealing the transferred batch.
    moved = send_to_device(batch, torch.device("cpu"))
    assert is_uniform_causal_layout(moved, 2, 17) is False

    # Replacing or adding a layout field falls back to live evaluation.
    fresh = CausalBatchCollator(
        lambda _: {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}
    )([])
    replaced = dict(fresh, attention_mask=torch.zeros_like(ids))
    assert is_uniform_causal_layout(replaced, 2, 17) is False

    packed_pos = torch.arange(17).view(1, 17).clone()
    packed_pos[0, 8:] -= 8
    added = dict(fresh, position_ids=packed_pos)
    assert is_uniform_causal_layout(added, 2, 17) is False

    # Forged seal falls back to live evaluation.
    forged = dict(fresh)
    forged[CAUSAL_BATCH_KEY] = dict(fresh[CAUSAL_BATCH_KEY], _layout_seal=object())
    assert is_uniform_causal_layout(forged, 2, 17) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
