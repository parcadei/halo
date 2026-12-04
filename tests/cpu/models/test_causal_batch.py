"""Collator metadata and the fixed buffer used by causal graph replay."""

import pytest
import torch
from torch.nn import functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.causal_batch import (
    CAUSAL_BATCH_KEY,
    CausalBatchCollator,
    build_causal_device_header,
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
