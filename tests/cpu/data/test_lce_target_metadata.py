"""CPU supervision metadata for the fused causal-LM head."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.data.collators import target_metadata
from halo.data.collators.target_metadata import (
    LCE_VALID_INDICES_KEY,
    LCE_VALID_TARGETS_KEY,
    LCELabelMetadataCollator,
    PinnedBatchStaging,
    add_lce_target_metadata,
)


def test_lce_target_metadata_matches_shifted_labels():
    batch = {"labels": torch.tensor([[-100, 11, -100, 13], [17, -100, 19, -100]])}

    add_lce_target_metadata(batch)

    assert batch[LCE_VALID_INDICES_KEY].tolist() == [0, 2, 5]
    assert batch[LCE_VALID_TARGETS_KEY].tolist() == [11, 13, 19]


def test_lce_target_metadata_collator_delegates_and_preserves_other_batches():
    sentinel = {"input_ids": torch.tensor([[1, 2]])}
    collator = LCELabelMetadataCollator(lambda features: sentinel)

    assert collator([{"input_ids": [1, 2]}]) is sentinel
    untouched = add_lce_target_metadata({"input_ids": torch.tensor([[1, 2]])})
    assert set(untouched) == {"input_ids"}
    torch.testing.assert_close(untouched["input_ids"], torch.tensor([[1, 2]]))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_lce_metadata_preserves_loss_and_gradients(dtype):
    labels = torch.tensor([[1, -100, 3, 4], [5, 6, -100, -100]])
    batch = add_lce_target_metadata({"labels": labels})
    generator = torch.Generator().manual_seed(11)
    eager = torch.randn(labels.numel(), 8, generator=generator, dtype=dtype).requires_grad_()
    compact = eager.detach().clone().requires_grad_()
    shifted = torch.tensor([-100, 3, 4, -100, 6, -100, -100, -100])
    # A cross-rank denominator can exceed the number of locally supervised rows.
    eager_loss = F.cross_entropy(eager.float(), shifted, reduction="sum") / 10
    compact_loss = (
        F.cross_entropy(compact[batch[LCE_VALID_INDICES_KEY]].float(), batch[LCE_VALID_TARGETS_KEY], reduction="sum")
        / 10
    )

    torch.testing.assert_close(compact_loss, eager_loss)
    torch.testing.assert_close(
        torch.autograd.grad(compact_loss, compact)[0], torch.autograd.grad(eager_loss, eager)[0]
    )


def test_lce_target_metadata_keeps_empty_supervision():
    batch = add_lce_target_metadata({"labels": torch.full((2, 1), -100)})

    assert batch[LCE_VALID_INDICES_KEY].numel() == batch[LCE_VALID_TARGETS_KEY].numel() == 0


def test_pinned_batch_staging_is_opt_in_and_skips_cpu(monkeypatch):
    monkeypatch.delenv("HALO_LCE_PINNED_BATCH_STAGING", raising=False)
    assert PinnedBatchStaging(torch.device("cuda"), 256).stage({}, ready_by=1) is None
    monkeypatch.setenv("HALO_LCE_PINNED_BATCH_STAGING", "1")
    assert PinnedBatchStaging(torch.device("cpu"), 256).stage({}, ready_by=1) is None


def test_pinned_batch_staging_guards_deadline_and_slot_retirement(monkeypatch):
    class Event:
        done = False

        def query(self):
            return self.done

        def record(self, stream):
            assert stream is copy_stream

    device = torch.device("cuda:1")
    copy_stream = SimpleNamespace(device=device)
    waits, recorded = [], []
    consumer = SimpleNamespace(wait_event=waits.append)
    empty = torch.empty
    monkeypatch.setenv("HALO_LCE_PINNED_BATCH_STAGING", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: copy_stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: consumer)
    monkeypatch.setattr(torch, "empty", lambda size, *, dtype, pin_memory: empty(size, dtype=dtype))

    def copy_to_device(host, destination, *, non_blocking):
        assert destination == device and non_blocking
        assert not torch.is_grad_enabled()
        return host.clone()

    monkeypatch.setattr(torch.Tensor, "to", copy_to_device)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded.append((tensor, stream)))
    monkeypatch.setattr(target_metadata, "monotonic", lambda: 1)
    staging = PinnedBatchStaging(device, 8192)
    labels = torch.arange(513).view(3, 171)
    batch = add_lce_target_metadata(
        {"mask": torch.ones_like(labels, dtype=torch.bool), "labels": labels, "alias": labels}
    )
    # Two labels/targets arrays of this width plus labels exceed the slot budget.
    assert staging.stage(batch, ready_by=2) is None
    batch = add_lce_target_metadata({"mask": batch["mask"], "labels": labels.masked_fill(labels > 64, -100)})
    batch["alias"] = batch["labels"]
    assert staging.stage(batch, ready_by=1) is None
    assert staging.stage({"nested": [labels]}, ready_by=2) is None
    assert staging.stage({"labels": labels.T}, ready_by=2) is None

    times = iter((1, 2))
    monkeypatch.setattr(target_metadata, "monotonic", lambda: next(times))
    assert staging.stage(batch, ready_by=2) is None
    monkeypatch.setattr(target_metadata, "monotonic", lambda: 1)
    first = staging.stage(batch, ready_by=2)
    second = staging.stage(batch, ready_by=2)
    assert first is not None and second is not None
    assert staging.stage(batch, ready_by=2) is None
    result = staging.consume(first)
    assert waits == [first.ready]
    assert len(recorded) == 4
    assert all(
        tensor is expected and stream is consumer
        for (tensor, stream), expected in zip(recorded, first.tensors, strict=True)
    )
    assert result["labels"] is result["alias"]
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(result[key], value)
        else:
            assert result[key] == value

    first.ready.done = True
    empty_targets = add_lce_target_metadata({"labels": torch.full((2, 1), -100)})
    reused = staging.stage(empty_targets, ready_by=2)
    assert reused is not None and reused.ready is not first.ready
    assert reused.batch[LCE_VALID_TARGETS_KEY].numel() == 0
    assert staging.misses == {"capacity": 1, "deadline": 2, "layout": 2, "busy": 1, "consumer_wait": 1}
