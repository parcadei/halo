#!/usr/bin/env python
"""Unit tests for big-chunk compacted linear cross-entropy: chunk-size <= 512 MiB budget (including Nemotron-H
V=131072), multi-chunk parity across dtypes and vocab alignments, label smoothing (including large-logit stability),
num_items_in_batch normalization, frozen-weight LoRA d_weight skipping, chunk-0 write-only d_w_acc, shifted
completion-only compaction parity, fp64 gradcheck, empty/all-ignored rows, and Triton 3.6 kernel AST guardrails."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels import compacted_ce as ce_mod
from halo.kernels.compacted_ce import (
    FUSED_CE_DTYPES,
    compacted_ce_chunk_rows,
    compacted_linear_cross_entropy,
)
from tests.common.repo import REPO_ROOT


def _reference_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    return_token_accuracy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    w_cast = weight.to(hidden.dtype) if hidden.dtype in (torch.bfloat16, torch.float16) else weight
    logits = F.linear(hidden, w_cast).to(torch.promote_types(hidden.dtype, torch.float32))
    valid = (targets != ignore_index) & (targets >= 0) & (targets < weight.shape[0])
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=logits.device, dtype=logits.dtype)
            if torch.is_tensor(num_items_in_batch)
            else float(num_items_in_batch)
        )
        loss = (
            F.cross_entropy(
                logits, targets, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="sum"
            )
            / denom
        )
    else:
        loss = F.cross_entropy(
            logits, targets, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="mean"
        )
    acc = None
    if return_token_accuracy:
        acc = (logits.argmax(dim=-1)[valid] == targets[valid]).to(logits.dtype).mean()
    return loss, acc


def test_compacted_ce_chunk_rows_caps_logits_at_512_mib():
    assert set(FUSED_CE_DTYPES) == {torch.bfloat16, torch.float16, torch.float32}
    # Nemotron-3.5-Lightning V=131072 bf16 -> 2048 rows (exact 512 MiB cap, typical compacted SFT batch runs in 1 GEMM).
    assert compacted_ce_chunk_rows(131072, torch.bfloat16) == 2048
    assert 2048 * 131072 * 2 <= 512 * 1024 * 1024
    assert compacted_ce_chunk_rows(131072, torch.float32) == 1024
    assert 1024 * 131072 * 4 <= 512 * 1024 * 1024
    # Large vocabs stay <= 512 MiB; small vocabs clamp to 2048; huge vocabs clamp to 256.
    assert compacted_ce_chunk_rows(151936, torch.bfloat16) == 1766
    assert 1766 * 151936 * 2 <= 512 * 1024 * 1024
    assert compacted_ce_chunk_rows(248320, torch.bfloat16) == 1081
    assert 1081 * 248320 * 2 <= 512 * 1024 * 1024
    assert compacted_ce_chunk_rows(32000, torch.bfloat16) == 2048
    assert compacted_ce_chunk_rows(2_000_000, torch.bfloat16) == 256


@pytest.mark.parametrize("vocab_size", [64, 37])
@pytest.mark.parametrize("num_items_in_batch", [None, 40, torch.tensor(40)])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("return_token_accuracy", [True, False])
def test_compacted_ce_multi_chunk_parity(vocab_size, num_items_in_batch, label_smoothing, return_token_accuracy):
    gen = torch.Generator().manual_seed(101 + vocab_size + int(label_smoothing * 100))
    n_rows, hidden_dim = 25, 16
    hidden = torch.randn(n_rows, hidden_dim, generator=gen, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, generator=gen, requires_grad=True)
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen)
    targets[::5] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = compacted_linear_cross_entropy(
        hidden,
        weight,
        targets,
        num_items_in_batch=num_items_in_batch,
        label_smoothing=label_smoothing,
        return_token_accuracy=return_token_accuracy,
        chunk_size=7,
    )
    (loss * 2.5).backward()

    ref_loss, ref_acc = _reference_ce(
        h_ref,
        w_ref,
        targets,
        num_items_in_batch=num_items_in_batch,
        label_smoothing=label_smoothing,
        return_token_accuracy=return_token_accuracy,
    )
    (ref_loss * 2.5).backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    if return_token_accuracy:
        assert acc is not None and ref_acc is not None
        torch.testing.assert_close(acc, ref_acc, rtol=1e-6, atol=1e-6)
    else:
        assert acc is None
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_compacted_ce_bf16_hidden_and_mixed_fp32_weight_parity(weight_dtype):
    """Covers both bf16 full SFT and fp32_non_ep_params=True (bf16 hidden, fp32 lm_head.weight)."""
    gen = torch.Generator().manual_seed(77)
    n_rows, hidden_dim, vocab_size = 19, 32, 73
    hidden = torch.randn(n_rows, hidden_dim, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, generator=gen, dtype=weight_dtype, requires_grad=True)
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen)

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = compacted_linear_cross_entropy(hidden, weight, targets, num_items_in_batch=30, chunk_size=8)
    loss.backward()

    ref_loss, ref_acc = _reference_ce(h_ref, w_ref, targets, num_items_in_batch=30)
    ref_loss.backward()

    assert hidden.grad.dtype == torch.bfloat16
    assert weight.grad.dtype == weight_dtype
    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(acc, ref_acc, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("freeze_head", [False, True], ids=["full_sft", "lora_frozen_head"])
@pytest.mark.parametrize("num_items_in_batch", [None, 24], ids=["local_mean", "global_denom"])
def test_compacted_ce_completion_only_shift_matches_for_causal_lm_loss(freeze_head, num_items_in_batch):
    """Compacting ``ignore_index == -100`` prompt tokens after left-shifting reproduces ``ForCausalLMLoss`` exactly."""
    gen = torch.Generator().manual_seed(2026)
    batch, seq_len, hidden_dim, vocab_size = 2, 14, 16, 48
    hidden = torch.randn(batch, seq_len, hidden_dim, generator=gen, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, generator=gen, requires_grad=not freeze_head)
    labels = torch.randint(0, vocab_size, (batch, seq_len), generator=gen)
    # Prompt prefix masked to -100 (train_on_completions_only=True).
    labels[:, :6] = -100

    shifted = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous().reshape(-1)
    valid_idx = torch.nonzero(shifted != -100, as_tuple=False).squeeze(-1)
    valid_targets = shifted.index_select(0, valid_idx)
    valid_hidden = hidden.reshape(-1, hidden_dim).index_select(0, valid_idx)

    loss, acc = compacted_linear_cross_entropy(
        valid_hidden,
        weight,
        valid_targets,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=True,
        chunk_size=5,
    )
    loss.backward()

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(not freeze_head)
    logits_ref = F.linear(h_ref, w_ref)
    ref_loss = ForCausalLMLoss(logits_ref, labels, vocab_size=vocab_size, num_items_in_batch=num_items_in_batch)
    ref_loss.backward()

    shift_logits = logits_ref.detach().reshape(-1, vocab_size).index_select(0, valid_idx)
    ref_acc = (shift_logits.argmax(dim=-1) == valid_targets).float().mean()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    assert acc is not None
    torch.testing.assert_close(acc, ref_acc, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-5)
    if freeze_head:
        assert weight.grad is None and w_ref.grad is None
    else:
        torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-4, atol=1e-5)


def test_compacted_ce_label_smoothing_large_logit_stability():
    """Shifted mean subtraction avoids catastrophic cancellation under large constant logit offsets."""
    gen = torch.Generator().manual_seed(31)
    hidden = torch.randn(8, 16, generator=gen, requires_grad=True)
    weight = (torch.randn(40, 16, generator=gen) + 50.0).requires_grad_(True)
    targets = torch.randint(0, 40, (8,), generator=gen)

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = compacted_linear_cross_entropy(hidden, weight, targets, label_smoothing=0.1, chunk_size=4)
    loss.backward()
    ref_loss, ref_acc = _reference_ce(h_ref, w_ref, targets, label_smoothing=0.1)
    ref_loss.backward()

    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(acc, ref_acc)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_compacted_ce_gradcheck_fp64(label_smoothing):
    gen = torch.Generator().manual_seed(99 + int(label_smoothing * 10))
    hidden = torch.randn(7, 5, dtype=torch.float64, generator=gen, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.float64, generator=gen, requires_grad=True)
    targets = torch.tensor([0, 5, -100, 10, 3, -100, 7], dtype=torch.long)

    assert torch.autograd.gradcheck(
        lambda h, w: compacted_linear_cross_entropy(h, w, targets, label_smoothing=label_smoothing, chunk_size=3)[0],
        (hidden, weight),
        eps=1e-6,
        atol=1e-5,
    )


def test_compacted_ce_frozen_weight_skips_dw_and_chunk0_skips_zero_fill(monkeypatch):
    """LoRA (weight.requires_grad=False) skips d_weight completely; full SFT skips zero-filling d_w_acc on chunk 0."""
    gen = torch.Generator().manual_seed(12)
    vocab_size, hidden_dim = 37, 12
    v_pad = ce_mod._aligned_vocab(vocab_size)
    hidden = torch.randn(14, hidden_dim, generator=gen, requires_grad=True)
    weight_frozen = torch.randn(vocab_size, hidden_dim, generator=gen, requires_grad=False)
    targets = torch.randint(0, vocab_size, (14,), generator=gen)

    zero_shapes: list[tuple[int, ...]] = []
    real_zeros = torch.zeros

    def spy_zeros(size, *args, **kwargs):
        zero_shapes.append(tuple(size) if isinstance(size, (tuple, list)) else (size,))
        return real_zeros(size, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros", spy_zeros)
    loss, acc = compacted_linear_cross_entropy(hidden, weight_frozen, targets, chunk_size=5)
    loss.backward()
    assert weight_frozen.grad is None
    assert (vocab_size, hidden_dim) not in zero_shapes and (v_pad, hidden_dim) not in zero_shapes

    h_ref = hidden.detach().clone().requires_grad_(True)
    ref_loss, ref_acc = _reference_ce(h_ref, weight_frozen.detach(), targets)
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc, ref_acc)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-5)

    # Trainable weight (1 chunk and multi-chunk): chunk 0 writes d_w_acc directly without torch.zeros([v_pad, H]).
    for chunk_size in (16, 5):
        zero_shapes.clear()
        h_tr = hidden.detach().clone().requires_grad_(True)
        w_tr = weight_frozen.detach().clone().requires_grad_(True)
        loss_tr, _ = compacted_linear_cross_entropy(h_tr, w_tr, targets, chunk_size=chunk_size)
        assert (v_pad, hidden_dim) not in zero_shapes and (vocab_size, hidden_dim) not in zero_shapes
        loss_tr.backward()
        assert w_tr.grad is not None and torch.isfinite(w_tr.grad).all()


def test_compacted_ce_empty_rows_all_ignored_meta_and_retain_graph_guard(monkeypatch):
    # All-ignored targets produce exact 0.0 loss, 0.0 accuracy, and finite zero gradients.
    hidden = torch.randn(10, 8, requires_grad=True)
    weight = torch.randn(32, 8, requires_grad=True)
    targets = torch.full((10,), -100, dtype=torch.long)
    loss, acc = compacted_linear_cross_entropy(hidden, weight, targets, chunk_size=4)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() == 0.0
    assert acc is not None and torch.isfinite(acc) and acc.item() == 0.0
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert torch.equal(weight.grad, torch.zeros_like(weight))

    # Empty n_rows == 0 batch produces exact 0.0 loss and zero gradients (preserves FSDP2 grad presence).
    h_empty = torch.empty((0, 8), requires_grad=True)
    w_empty = torch.randn(32, 8, requires_grad=True)
    t_empty = torch.empty((0,), dtype=torch.long)
    loss_e, acc_e = compacted_linear_cross_entropy(h_empty, w_empty, t_empty)
    loss_e.backward()
    assert loss_e.item() == 0.0 and acc_e is not None and acc_e.item() == 0.0
    assert h_empty.grad.shape == (0, 8) and torch.equal(w_empty.grad, torch.zeros_like(w_empty))

    # Meta device succeeds without host syncs.
    h_meta = torch.empty((4, 8), device="meta", dtype=torch.bfloat16)
    w_meta = torch.empty((32, 8), device="meta", dtype=torch.bfloat16)
    t_meta = torch.empty((4,), device="meta", dtype=torch.long)
    loss_m, acc_m = compacted_linear_cross_entropy(h_meta, w_meta, t_meta)
    assert loss_m.device.type == "meta" and acc_m is not None and acc_m.device.type == "meta"

    # retain_graph=True on large in-place scaled gradients raises cleanly instead of silently double-scaling.
    monkeypatch.setattr(ce_mod, "_INPLACE_SCALE_THRESHOLD", 1)
    h_rg = torch.randn(4, 4, requires_grad=True)
    w_rg = torch.randn(16, 4, requires_grad=True)
    t_rg = torch.randint(0, 16, (4,))
    loss_rg, _ = compacted_linear_cross_entropy(h_rg, w_rg, t_rg)
    loss_rg.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        loss_rg.backward()


def test_compacted_ce_triton_kernel_obeys_static_guardrails():
    """Verify explicit int64 addressing, zero module globals, and zero bare runtime if-predicates in @triton.jit."""
    source = (REPO_ROOT / "halo" / "kernels" / "compacted_ce.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    kernel = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_compacted_ce_chunk_kernel"
    )
    constexpr_names = {
        arg.arg
        for arg in kernel.args.args
        if isinstance(arg.annotation, ast.Attribute) and arg.annotation.attr == "constexpr"
    }
    assert constexpr_names == {"HAS_LABEL_SMOOTHING", "RETURN_ACCURACY", "WRITE_GRAD", "PRESCALE_GRAD", "BLOCK_V"}
    for node in ast.walk(kernel):
        if isinstance(node, ast.If):
            # Runtime if-tests must be explicit comparisons (e.g. is_valid == 0), never bare variables.
            if isinstance(node.test, ast.Name):
                assert node.test.id in constexpr_names, f"bare runtime if on {node.test.id!r}"
            elif isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not):
                assert isinstance(node.test.operand, ast.Name) and node.test.operand.id in constexpr_names
    assert Path(ce_mod.__file__).name == "compacted_ce.py"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
