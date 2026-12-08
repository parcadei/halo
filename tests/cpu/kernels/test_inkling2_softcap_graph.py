"""Frozen-head scratch parity with the ordinary softcapped cross-entropy."""

import pytest
import torch

from halo.kernels.softcap_cross_entropy import SoftcapCESlab, softcap_linear_cross_entropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("valid_rows", [0, 1, 5])
@pytest.mark.parametrize("tensor_denom", [False, True])
def test_frozen_head_slab_preserves_loss_accuracy_and_hidden_grad(dtype, valid_rows, tensor_denom):
    torch.manual_seed(37)
    hidden = (torch.randn(1, 6, 16) * 30).to(dtype)
    weight = torch.randn(25, 16).to(dtype)
    weight[1].copy_(weight[0])
    weight[19:].fill_(100)
    labels = torch.tensor([[0, 0, 1, 18, 3, 11]])
    labels[:, 1 + valid_rows :] = -100
    idx = torch.arange(valid_rows) if valid_rows < 5 else None
    denom = torch.tensor(7) if tensor_denom else 7
    slab = SoftcapCESlab(device=hidden.device, dtype=dtype, hidden_dim=16, vocab_size=19, n_rows=valid_rows)

    def run(scratch):
        x = hidden.detach().clone().requires_grad_(True)
        loss, accuracy = softcap_linear_cross_entropy(
            x, weight, labels, 2.0, vocab_size=19, valid_idx=idx, num_items_in_batch=denom, slab=scratch
        )
        grad = torch.autograd.grad(0.5 * loss, x)[0]
        return loss, accuracy, grad

    for _ in range(2):
        for got, expected in zip(run(slab), run(None), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_slab_declines_trainable_head_and_mismatched_compaction():
    torch.manual_seed(41)
    hidden = torch.randn(1, 5, 16, requires_grad=True)
    weight = torch.randn(25, 16, requires_grad=True)
    labels = torch.zeros(1, 5, dtype=torch.long)
    slab = SoftcapCESlab(device=hidden.device, dtype=hidden.dtype, hidden_dim=16, vocab_size=19, n_rows=4)

    loss, _ = softcap_linear_cross_entropy(hidden, weight, labels, 3.0, vocab_size=19, slab=slab)
    assert not slab._busy
    expected, _ = softcap_linear_cross_entropy(hidden, weight, labels, 3.0, vocab_size=19)
    torch.testing.assert_close(
        torch.autograd.grad(loss, (hidden, weight)), torch.autograd.grad(expected, (hidden, weight)), rtol=0, atol=0
    )

    labels[:, 1] = -100
    idx = torch.tensor([1, 2, 3])
    loss, _ = softcap_linear_cross_entropy(
        hidden, weight.detach(), labels, 3.0, vocab_size=19, valid_idx=idx, slab=slab
    )
    assert not slab._busy
    expected, _ = softcap_linear_cross_entropy(hidden, weight.detach(), labels, 3.0, vocab_size=19, valid_idx=idx)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)


def test_logits_slab_reuses_the_same_storage_across_chunks():
    torch.manual_seed(43)
    hidden = torch.randn(1, 2051, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(25, 8, dtype=hidden.dtype)
    labels = torch.randint(0, 19, (1, 2051))
    slab = SoftcapCESlab(device=hidden.device, dtype=hidden.dtype, hidden_dim=8, vocab_size=19, n_rows=2050)

    assert slab.logits.shape[0] < slab.n_rows
    actual = softcap_linear_cross_entropy(hidden, weight, labels, 2.0, vocab_size=19, slab=slab)
    expected = softcap_linear_cross_entropy(hidden, weight, labels, 2.0, vocab_size=19)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual[0], hidden), torch.autograd.grad(expected[0], hidden), rtol=0, atol=0
    )


def test_retained_backward_survives_a_second_forward_on_the_same_slab():
    torch.manual_seed(47)
    first = torch.randn(1, 16, 8, requires_grad=True)
    second = torch.randn_like(first, requires_grad=True)
    weight = torch.randn(19, 8)
    labels = torch.randint(0, 19, (1, 16))
    slab = SoftcapCESlab(device=first.device, dtype=first.dtype, hidden_dim=8, vocab_size=19, n_rows=15)

    first_loss, _ = softcap_linear_cross_entropy(first, weight, labels, 2.0, slab=slab)
    first_loss.backward(retain_graph=True)
    first_grad = first.grad.clone()
    first.grad = None

    second_loss, _ = softcap_linear_cross_entropy(second, weight, labels, 2.0, slab=slab)
    first_loss.backward()
    assert slab._busy
    second_loss.backward()
    torch.testing.assert_close(first.grad, first_grad, rtol=0, atol=0)
    expected, _ = softcap_linear_cross_entropy(second, weight, labels, 2.0)
    torch.testing.assert_close(second.grad, torch.autograd.grad(expected, second)[0], rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
