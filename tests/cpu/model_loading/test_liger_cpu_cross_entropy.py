"""The ``liger_cross_entropy`` CPU fallback (``halo/model_loading/liger/cross_entropy.py``): Liger's kernel is
Triton/CUDA-only, so CPU falls back to torch."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lce_targets import compact_lce_targets
from halo.model_loading.liger.cross_entropy import _prepare_compacted_targets, liger_cross_entropy


def test_cpu_tensors_fall_back_to_torch():
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    target = torch.randint(0, 10, (4,))
    loss = liger_cross_entropy(logits, target)
    assert torch.allclose(loss, F.cross_entropy(logits.detach(), target))
    loss.backward()  # The fallback keeps the autograd path intact.
    assert logits.grad is not None


def test_precomputed_cpu_target_rows_bypass_dynamic_compaction(monkeypatch):
    labels = torch.tensor([[-100, 11, -100, 13], [17, -100, 19, -100]])
    valid_indices, valid_targets = compact_lce_targets(labels)

    def unexpected_nonzero(*args, **kwargs):
        raise AssertionError("precomputed target rows must not discover the shape again")

    monkeypatch.setattr(torch, "nonzero", unexpected_nonzero)
    total_rows, actual_indices, actual_targets = _prepare_compacted_targets(
        labels, None, -100, valid_indices=valid_indices, valid_targets=valid_targets
    )

    assert total_rows == 8
    torch.testing.assert_close(actual_indices, torch.tensor([0, 2, 5]))
    torch.testing.assert_close(actual_targets, torch.tensor([11, 13, 19]))


def test_explicit_shift_and_ignore_index_use_the_fallback():
    labels = torch.tensor([[1, 2, 3]])
    indices, targets = compact_lce_targets(labels)
    shifted = torch.tensor([[4, -1, 5]])
    total_rows, actual_indices, actual_targets = _prepare_compacted_targets(labels, shifted, -1, indices, targets)

    assert total_rows == 3
    assert actual_indices.tolist() == [0, 2]
    assert actual_targets.tolist() == [4, 5]


def test_mismatched_labels_shape_recomputes_compacted_targets():
    full_labels = torch.tensor([[-100, 11, -100, 13], [17, -100, 19, -100]])
    indices, targets = compact_lce_targets(full_labels)
    sliced_labels = full_labels[:1]
    total_rows, actual_indices, actual_targets = _prepare_compacted_targets(
        sliced_labels,
        None,
        -100,
        valid_indices=indices,
        valid_targets=targets,
        labels_shape=tuple(full_labels.shape),
    )

    assert total_rows == 4
    assert actual_indices.tolist() == [0, 2]
    assert actual_targets.tolist() == [11, 13]


@pytest.mark.parametrize(
    ("change", "expected_indices", "expected_targets"),
    [
        ("mask_all", [], []),
        ("out_of_bounds", [0, 2], [11, 13]),
        ("negative", [0, 2], [11, 13]),
        ("duplicate", [0, 2], [11, 13]),
        ("target_edit", [0, 2], [11, 29]),
        ("same_shape_replacement", [1], [19]),
    ],
)
def test_precomputed_targets_must_match_live_labels(change, expected_indices, expected_targets):
    labels = torch.tensor([[-100, 11, -100, 13]])
    indices, targets = compact_lce_targets(labels)
    shape = tuple(labels.shape)
    if change == "mask_all":
        labels.fill_(-100)
    elif change == "out_of_bounds":
        indices[-1] = labels.numel()
    elif change == "negative":
        indices[0] = -1
    elif change == "duplicate":
        indices[-1] = indices[0]
        targets[-1] = targets[0]
    elif change == "target_edit":
        labels[0, -1] = 29
    else:
        labels = torch.tensor([[-100, -100, 19, -100]])

    rows, actual_indices, actual_targets = _prepare_compacted_targets(labels, None, -100, indices, targets, shape)

    assert rows == labels.numel()
    assert actual_indices.tolist() == expected_indices
    assert actual_targets.tolist() == expected_targets


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
