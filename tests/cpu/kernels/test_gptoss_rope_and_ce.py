"""Unit tests for GPT-OSS half-width RoPE vectorization/broadcasting, linear CE alignment guards, and flag defaults."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels import gptoss_linear_ce
from halo.kernels.gptoss_linear_ce import _ce_align_elems, big_chunk_linear_cross_entropy_sum
from halo.kernels.gptoss_rope import (
    _normalize_cos_sin,
    _rotate_split_halves_torch,
    apply_gptoss_half_rope_qk,
)

try:
    from halo.kernels.gptoss_sonic_moe import _uses_dw2_strided_add, gptoss_sonic_moe_enabled
except ImportError:
    _uses_dw2_strided_add = None
    gptoss_sonic_moe_enabled = None


def test_ce_align_elems_gates_on_128bit_alignment_and_contiguity():
    aligned_bf16 = torch.empty((4, 64), dtype=torch.bfloat16)
    expected_bf16 = 8 if (aligned_bf16.data_ptr() % 16) == 0 else 1
    assert _ce_align_elems(aligned_bf16) == expected_bf16

    aligned_fp32 = torch.empty((4, 64), dtype=torch.float32)
    expected_fp32 = 4 if (aligned_fp32.data_ptr() % 16) == 0 else 1
    assert _ce_align_elems(aligned_fp32) == expected_fp32

    unaligned_vocab = torch.empty((4, 37), dtype=torch.bfloat16)
    assert _ce_align_elems(unaligned_vocab) == 1

    non_contiguous = torch.empty((64, 4), dtype=torch.bfloat16).t()
    assert _ce_align_elems(non_contiguous) == 1

    # Offset by 1 bf16 element (2 bytes) breaks 16-byte base alignment -> safe fallback to 1.
    shifted = torch.empty((4, 65), dtype=torch.bfloat16)[:, 1:]
    assert _ce_align_elems(shifted) == 1


@pytest.mark.parametrize(("size", "alignment"), [(4104, 8), (4103, 1)])
def test_ce_scale_mask_groups_only_aligned_tails(monkeypatch, size, alignment):
    launch = MagicMock()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(gptoss_linear_ce, "triton", MagicMock())
    monkeypatch.setattr(gptoss_linear_ce, "triton_pdl_enabled", lambda _: False)
    monkeypatch.setattr(gptoss_linear_ce, "_inplace_scale_by_fp32_scalar_kernel", launch, raising=False)

    grad = torch.empty(size, dtype=torch.bfloat16)
    assert gptoss_linear_ce._scale_tensor_inplace_fp32(grad, torch.tensor(0.5)) is grad
    assert launch.__getitem__.return_value.call_args.kwargs["ALIGN_ELEMS"] == alignment


@pytest.mark.parametrize("vocab_size", [64, 37])
def test_big_chunk_linear_ce_parity_aligned_and_unaligned(vocab_size: int):
    torch.manual_seed(17)
    n_rows, hidden = 9, 16
    h0 = torch.randn(n_rows, hidden, dtype=torch.float32)
    w0 = torch.randn(vocab_size, hidden, dtype=torch.float32)
    targets = torch.randint(0, vocab_size, (n_rows,), dtype=torch.long)
    targets[2] = -100
    targets[7] = -100

    h_got = h0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    loss_got, pred_got = big_chunk_linear_cross_entropy_sum(
        h_got, w_got, targets, ignore_index=-100, want_predicted=True, chunk_rows=4
    )
    (loss_got * 0.25).backward()

    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    logits_ref = h_ref @ w_ref.t()
    loss_ref = F.cross_entropy(logits_ref, targets, ignore_index=-100, reduction="sum")
    (loss_ref * 0.25).backward()

    torch.testing.assert_close(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_got.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    expected_pred = torch.where(targets != -100, logits_ref.argmax(dim=-1), torch.full_like(targets, -1))
    assert torch.equal(pred_got, expected_pred)


def test_normalize_cos_sin_zero_copy_broadcast():
    batch, seq, half_dim = 4, 16, 32
    cos_b1 = torch.randn(1, seq, 1, half_dim)
    sin_b1 = torch.randn(1, seq, 1, half_dim)
    cos_2d, sin_2d, broadcast = _normalize_cos_sin(cos_b1, sin_b1, batch, seq, half_dim)
    assert broadcast is True
    assert cos_2d.shape == (seq, half_dim)
    assert sin_2d.shape == (seq, half_dim)
    assert cos_2d.data_ptr() == cos_b1.data_ptr()
    assert sin_2d.data_ptr() == sin_b1.data_ptr()

    cos_full = torch.randn(batch, seq, 1, half_dim)
    sin_full = torch.randn(batch, seq, 1, half_dim)
    cos_2d_f, sin_2d_f, broadcast_f = _normalize_cos_sin(cos_full, sin_full, batch, seq, half_dim)
    assert broadcast_f is False
    assert cos_2d_f.shape == (batch * seq, half_dim)
    assert cos_2d_f.data_ptr() == cos_full.data_ptr()
    assert sin_2d_f.data_ptr() == sin_full.data_ptr()


@pytest.mark.parametrize("n_qh,n_kh", [(16, 2), (5, 2)])
@pytest.mark.parametrize("cos_batch", [1, 3])
def test_half_rope_qk_fwd_bwd_parity(n_qh: int, n_kh: int, cos_batch: int):
    torch.manual_seed(23)
    batch, seq, head_dim = 3, 11, 64
    q0 = torch.randn(batch, seq, n_qh, head_dim)
    k0 = torch.randn(batch, seq, n_kh, head_dim)
    cos = torch.randn(cos_batch, seq, 1, head_dim // 2)
    sin = torch.randn(cos_batch, seq, 1, head_dim // 2)
    gq = torch.randn_like(q0)
    gk = torch.randn_like(k0)

    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    oq, ok = apply_gptoss_half_rope_qk(q, k, cos, sin)
    ((oq * gq).sum() + (ok * gk).sum()).backward()

    rq = q0.clone().requires_grad_(True)
    rk = k0.clone().requires_grad_(True)
    roq = _rotate_split_halves_torch(rq, cos, sin, backward=False)
    rok = _rotate_split_halves_torch(rk, cos, sin, backward=False)
    ((roq * gq).sum() + (rok * gk).sum()).backward()

    torch.testing.assert_close(oq, roq, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ok, rok, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(q.grad, rq.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k.grad, rk.grad, atol=1e-6, rtol=1e-6)


def test_default_env_flag_hygiene(monkeypatch):
    for name in (
        "HALO_ADAMW_STABLE_LAUNCH_PLAN",
        "HALO_GPTOSS_DW2_STRIDED_ADD",
        "HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS",
        "HALO_GPTOSS_SONIC_MOE",
    ):
        monkeypatch.delenv(name, raising=False)

    assert env_flag("HALO_ADAMW_STABLE_LAUNCH_PLAN") is False
    assert env_flag("HALO_GPTOSS_DW2_STRIDED_ADD", False) is False
    assert env_flag("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS", False) is False
    if _uses_dw2_strided_add is not None and gptoss_sonic_moe_enabled is not None:
        assert _uses_dw2_strided_add("quack_nmajor_dw2", torch.bfloat16) is False
        assert gptoss_sonic_moe_enabled() is True
