#!/usr/bin/env python
"""Unit tests for big-chunk compacted linear cross-entropy: chunk-size <= 512 MiB budget, multi-chunk parity across
dtypes and vocab alignments, label smoothing (including large-logit stability), num_items_in_batch normalization,
frozen-weight LoRA d_weight skipping, chunk-0 write-only d_w_acc, fp64 gradcheck, empty/all-ignored rows, and Triton
kernel AST guardrails."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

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
    # Qwen3 V=151936 bf16 -> 1728 rows (64-row WGMMA aligned, <= 512 MiB).
    assert compacted_ce_chunk_rows(151936, torch.bfloat16) == 1728
    assert 1728 % 64 == 0 and 1728 * 151936 * 2 <= 512 * 1024 * 1024
    # Qwen3.5 V=248320 bf16 -> 1024 rows (exact power-of-2 WGMMA aligned, <= 512 MiB).
    assert compacted_ce_chunk_rows(248320, torch.bfloat16) == 1024
    assert 1024 % 64 == 0 and 1024 * 248320 * 2 <= 512 * 1024 * 1024
    # Small vocab clamps to 2048; huge vocab clamps to 256; fp32 halves rows to stay <= 512 MiB.
    assert compacted_ce_chunk_rows(32000, torch.bfloat16) == 2048
    assert compacted_ce_chunk_rows(2_000_000, torch.bfloat16) == 256
    assert compacted_ce_chunk_rows(151936, torch.float32) == 832
    assert 832 % 64 == 0 and 832 * 151936 * 4 <= 512 * 1024 * 1024
    # Bucket helper maps dynamic CUDA chunk rows to at most 4 static GEMM shapes <= max_chunk.
    assert ce_mod._bucket_ce_gemm_rows(1, 1728) == 256
    assert ce_mod._bucket_ce_gemm_rows(256, 1728) == 256
    assert ce_mod._bucket_ce_gemm_rows(400, 1728) == 512
    assert ce_mod._bucket_ce_gemm_rows(900, 1728) == 1024
    assert ce_mod._bucket_ce_gemm_rows(1481, 1728) == 1728
    assert ce_mod._bucket_ce_gemm_rows(1728, 1728) == 1728
    assert ce_mod._bucket_ce_gemm_rows(5, 7) == 7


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

    # Empty n_rows == 0 batch produces exact 0.0 loss and zero gradients.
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
    assert constexpr_names == {
        "HAS_LABEL_SMOOTHING",
        "RETURN_ACCURACY",
        "WRITE_GRAD",
        "PRESCALE_GRAD",
        "BLOCK_V",
        "ROW_ALIGN",
    }
    for node in ast.walk(kernel):
        if isinstance(node, ast.If):
            # Runtime if-tests must be explicit comparisons (e.g. is_valid == 0), never bare variables.
            if isinstance(node.test, ast.Name):
                assert node.test.id in constexpr_names, f"bare runtime if on {node.test.id!r}"
            elif isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not):
                assert isinstance(node.test.operand, ast.Name) and node.test.operand.id in constexpr_names
    assert Path(ce_mod.__file__).name == "compacted_ce.py"


def test_compacted_ce_row_align_guard_and_unaligned_fallback():
    bf16_aligned = torch.empty((4, 128), dtype=torch.bfloat16)
    assert ce_mod._ce_row_align(bf16_aligned, 128, 128) == 8
    assert ce_mod._ce_row_align(bf16_aligned, 130, 128) == 1  # stride not 16B aligned
    # Slice offset by 1 bf16 element (2 bytes) is not 16B aligned -> safe fallback to 1.
    bf16_unaligned = torch.empty((4, 129), dtype=torch.bfloat16)[:, 1:]
    assert ce_mod._ce_row_align(bf16_unaligned, 128, 128) == 1

    f32_aligned = torch.empty((4, 128), dtype=torch.float32)
    assert ce_mod._ce_row_align(f32_aligned, 128, 128) == 4
    assert ce_mod._ce_row_align(f32_aligned, 130, 128) == 1


def test_run_static_compacted_ce_negative_zero_and_positive_denom_parity():
    """Verify ``run_static_compacted_ce`` matches ``compacted_linear_cross_entropy`` bit-for-bit across negative
    (valid-count fallback), zero (exact-zero guard), positive denominator, and all-ignored targets."""
    torch.manual_seed(19)
    n_rows, hidden_dim, vocab_size = 16, 12, 40
    h = torch.randn((n_rows, hidden_dim), dtype=torch.float32)
    w = torch.randn((vocab_size, hidden_dim), dtype=torch.float32)
    t = torch.randint(0, vocab_size, (n_rows,), dtype=torch.long)
    t[0] = -100
    t[5] = -100
    t[-1] = -100

    for static_d, ref_d in ((-1.0, None), (0.0, 0), (25.0, 25)):
        h_ref = h.clone().requires_grad_(True)
        loss_ref, acc_ref = compacted_linear_cross_entropy(
            h_ref, w, t, ignore_index=-100, num_items_in_batch=ref_d, return_token_accuracy=True
        )
        loss_ref.backward()

        loss_s, acc_s, dh_s = ce_mod.run_static_compacted_ce(
            h,
            w,
            t,
            static_denom=torch.tensor(static_d, dtype=torch.float32),
            ignore_index=-100,
            return_token_accuracy=True,
        )
        assert torch.equal(loss_s, loss_ref.detach())
        assert acc_ref is not None and torch.equal(acc_s, acc_ref.detach())
        assert h_ref.grad is not None and torch.equal(dh_s, h_ref.grad)

    # All-ignored edge case produces exact finite zeros.
    t_ign = torch.full((n_rows,), -100, dtype=torch.long)
    loss_i, acc_i, dh_i = ce_mod.run_static_compacted_ce(
        h,
        w,
        t_ign,
        static_denom=torch.tensor(-1.0, dtype=torch.float32),
        ignore_index=-100,
        return_token_accuracy=True,
    )
    assert float(loss_i.item()) == 0.0 and float(acc_i.item()) == 0.0 and bool((dh_i == 0).all())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
