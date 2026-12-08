"""CPU supervision metadata for the fused causal-LM head."""

import pytest
import torch
import torch.nn.functional as F

from halo.data.collators.target_metadata import (
    LCELabelMetadataCollator,
    add_lce_target_metadata,
)
from halo.kernels.lce_targets import (
    LCE_VALID_INDICES_KEY,
    LCE_VALID_TARGETS_KEY,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
