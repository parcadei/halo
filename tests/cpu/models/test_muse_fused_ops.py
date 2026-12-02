#!/usr/bin/env python
"""CPU parity, edge-case, guard, and pass-through tests for the Muse Glimmer and Muse Spark fused ops:
centered RMSNorm (both Glimmer fp32 and Spark weight-dtype offset modes), centered RMSNorm + residual add,
Spark input-scaled RMSNorm, Spark residual gate, out-of-place RoPE with batch broadcasting, strided sigmoid
gating, and big-chunk softcapped linear cross-entropy."""

from __future__ import annotations

import copy
import importlib
import importlib.util
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_ops import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    fused_residual_gate,
    fused_rope,
    fused_sigmoid_mul,
    input_scaled_rms_norm,
)
from halo.kernels.softcap_cross_entropy import (
    can_fuse_lm_head,
    choose_chunk_size,
    fused_softcap_linear_cross_entropy,
    shift_causal_labels,
)


class _FakeCudaParameter(nn.Parameter):
    """Parameter subclass that reports ``is_cuda=True`` on CPU hosts so every ``can_fuse_lm_head`` guard branch runs."""

    @property
    def is_cuda(self) -> bool:
        return True


class _FakeDTensorParameter(_FakeCudaParameter):
    """Duck-typed DTensor stand-in exposing ``to_local`` without importing ``torch.distributed``."""

    def to_local(self) -> torch.Tensor:
        return self.data


def _rotate_half_ref(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _centered_rms_norm_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, add_in_weight_dtype: bool
) -> torch.Tensor:
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + weight).float() if add_in_weight_dtype else (1.0 + weight.float())
    return (normed * scale).type_as(x)


def _input_scaled_rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    scaled = (x.float() * (1.0 + weight).float()).type_as(x).float()
    normed = scaled * torch.rsqrt(scaled.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.type_as(x)


def _residual_gate_ref(
    residual: torch.Tensor, hidden_states: torch.Tensor, gate: torch.Tensor, temperature: float, eps: float
) -> torch.Tensor:
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def _softcap_ce_ref(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    shift_labels: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden_states, weight).float()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    flat_logits = logits.reshape(-1, weight.shape[0])
    flat_targets = shift_labels.reshape(-1)
    valid = flat_targets != ignore_index
    valid_count = valid.sum()
    if valid_count == 0:
        loss = hidden_states.sum() * 0.0
        acc = torch.zeros((), dtype=torch.float32)
        return loss, acc
    if num_items_in_batch is not None:
        loss = (
            F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index, reduction="sum") / num_items_in_batch
        )
    else:
        loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index, reduction="mean")
    preds = flat_logits.argmax(dim=-1)
    acc = ((preds == flat_targets) & valid).sum().float() / valid_count.float()
    return loss, acc


# --- Centered RMSNorm & Residual Add ---------------------------------------------------------------------------------


@pytest.mark.parametrize("add_in_weight_dtype", [False, True], ids=["glimmer_fp32_add", "spark_weight_dtype_add"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_w", "frozen_w"])
def test_centered_rms_norm_forward_and_backward_match_reference(add_in_weight_dtype, dtype, train_weight):
    torch.manual_seed(0)
    x_ref = torch.randn(3, 7, 64, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(64, dtype=dtype) * 0.25).detach().requires_grad_(train_weight)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_weight)
    dy = torch.randn_like(x_ref)

    y_ref = _centered_rms_norm_ref(x_ref, w_ref, 1e-6, add_in_weight_dtype=add_in_weight_dtype)
    y_got = centered_rms_norm(x_got, w_got, 1e-6, add_in_weight_dtype=add_in_weight_dtype)
    assert torch.equal(y_got, y_ref)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None


def test_centered_rms_norm_separates_glimmer_and_spark_bf16_weight_offset():
    """Anti-vacuity: ``1.0 + w`` in bf16 rounds small weights away while fp32 keeps them."""
    torch.manual_seed(1)
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    # Magnitude ~2^-9: rounds to 1.0 in bf16 (1 + 2^-9 -> 1.0) while shifting 1.0 + w in fp32.
    w = torch.full((32,), 2.0**-9, dtype=torch.bfloat16)
    glimmer = centered_rms_norm(x, w, 1e-6, add_in_weight_dtype=False)
    spark = centered_rms_norm(x, w, 1e-6, add_in_weight_dtype=True)
    assert torch.equal(glimmer, _centered_rms_norm_ref(x, w, 1e-6, add_in_weight_dtype=False))
    assert torch.equal(spark, _centered_rms_norm_ref(x, w, 1e-6, add_in_weight_dtype=True))
    assert not torch.equal(glimmer, spark)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_w", "frozen_w"])
def test_centered_rms_norm_residual_add_forward_and_backward_match_reference(dtype, train_weight):
    torch.manual_seed(2)
    res_ref = torch.randn(2, 9, 48, dtype=dtype, requires_grad=True)
    x_ref = torch.randn(2, 9, 48, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(48, dtype=dtype) * 0.2).detach().requires_grad_(train_weight)
    res_got = res_ref.detach().clone().requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_weight)
    dy = torch.randn_like(x_ref)

    y_ref = res_ref + _centered_rms_norm_ref(x_ref, w_ref, 1e-5, add_in_weight_dtype=False)
    y_got = centered_rms_norm_residual_add(res_got, x_got, w_got, 1e-5, add_in_weight_dtype=False)
    assert torch.equal(y_got, y_ref)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(res_got.grad, res_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None


# --- Spark Input-Scaled RMSNorm --------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_w", "frozen_w"])
def test_input_scaled_rms_norm_forward_and_backward_match_reference(dtype, train_weight):
    torch.manual_seed(3)
    x_ref = torch.randn(4, 11, 64, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(64, dtype=dtype) * 0.3).detach().requires_grad_(train_weight)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_weight)
    dy = torch.randn_like(x_ref)

    y_ref = _input_scaled_rms_norm_ref(x_ref, w_ref, 1e-5)
    y_got = input_scaled_rms_norm(x_got, w_got, 1e-5)
    assert torch.equal(y_got, y_ref)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None


# --- Spark Residual Gate ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16], ids=["gate_fp32", "gate_bf16"])
@pytest.mark.parametrize("train_gate", [True, False], ids=["trainable_gate", "frozen_gate"])
def test_fused_residual_gate_forward_and_backward_cover_clamped_and_extreme_regimes(dtype, gate_dtype, train_gate):
    """Covers unclamped logits, clamped radicand (``v < eps`` at large positive gate), and large negative gate."""
    torch.manual_seed(4)
    res_ref = torch.randn(3, 8, 48, dtype=dtype, requires_grad=True)
    hid_ref = torch.randn(3, 8, 48, dtype=dtype, requires_grad=True)
    gate_vals = torch.cat(
        [
            torch.randn(16, dtype=torch.float32) * 2.0,
            torch.full((16,), 20.0, dtype=torch.float32),  # triggers radicand < eps clamp
            torch.full((16,), -20.0, dtype=torch.float32),  # saturating negative tail
        ]
    ).to(gate_dtype)
    gate_ref = gate_vals.clone().detach().requires_grad_(train_gate)

    res_got = res_ref.detach().clone().requires_grad_(True)
    hid_got = hid_ref.detach().clone().requires_grad_(True)
    gate_got = gate_ref.detach().clone().requires_grad_(train_gate)
    dy = torch.randn_like(res_ref)

    temperature, eps = 1.5, 1e-3
    y_ref = _residual_gate_ref(res_ref, hid_ref, gate_ref, temperature, eps)
    y_got = fused_residual_gate(res_got, hid_got, gate_got, temperature, eps)
    assert torch.equal(y_got, y_ref)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 and gate_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(res_got.grad, res_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(hid_got.grad, hid_ref.grad, atol=atol, rtol=rtol)
    if train_gate:
        torch.testing.assert_close(gate_got.grad, gate_ref.grad, atol=atol, rtol=rtol)
    else:
        assert gate_got.grad is None


def test_fused_residual_gate_frozen_gate_skips_saving_activations():
    """When ``gate`` is frozen (LoRA), backward does not pin ``residual`` or ``hidden_states``."""
    torch.manual_seed(42)
    res = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    hid = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    frozen_gate = torch.randn(64, dtype=torch.float32, requires_grad=False)

    saved: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(tuple(t.shape)), t)[1], lambda t: t):
        out = fused_residual_gate(res, hid, frozen_gate, 1.0, 1e-3)
    assert saved == [(64,)]
    out.sum().backward()
    assert res.grad is not None and hid.grad is not None and frozen_gate.grad is None

    trainable_gate = frozen_gate.detach().clone().requires_grad_(True)
    saved_train: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_train.append(tuple(t.shape)), t)[1], lambda t: t):
        out_train = fused_residual_gate(res, hid, trainable_gate, 1.0, 1e-3)
    assert (32, 64) in saved_train and (64,) in saved_train
    out_train.sum().backward()
    assert trainable_gate.grad is not None


# --- Out-of-place RoPE -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cos_batch", [1, 3], ids=["broadcast_b1", "per_row_b3"])
@pytest.mark.parametrize("head_dim", [64, 128], ids=["spark_d64", "glimmer_d128"])
def test_fused_rope_out_of_place_strided_and_broadcast_backward(cos_batch, head_dim):
    torch.manual_seed(5)
    batch, seq_len, num_q_heads, num_kv_heads = 3, 13, 8, 2
    # Non-contiguous [B, H, S, D] layout from linear(x).view(B, S, H, D).transpose(1, 2).
    q_base = torch.randn(batch, seq_len, num_q_heads, head_dim, dtype=torch.float32)
    k_base = torch.randn(batch, seq_len, num_kv_heads, head_dim, dtype=torch.float32)
    q_ref = q_base.clone().transpose(1, 2).detach().requires_grad_(True)
    k_ref = k_base.clone().transpose(1, 2).detach().requires_grad_(True)
    q_got = q_base.clone().transpose(1, 2).detach().requires_grad_(True)
    k_got = k_base.clone().transpose(1, 2).detach().requires_grad_(True)
    q_before = q_got.detach().clone()
    k_before = k_got.detach().clone()

    angles = torch.randn(cos_batch, seq_len, head_dim // 2)
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = emb.cos(), emb.sin()

    q_out_ref = (q_ref * cos.unsqueeze(1)) + (_rotate_half_ref(q_ref) * sin.unsqueeze(1))
    k_out_ref = (k_ref * cos.unsqueeze(1)) + (_rotate_half_ref(k_ref) * sin.unsqueeze(1))
    q_out_got, k_out_got = fused_rope(q_got, k_got, cos, sin)

    # Inputs must never be mutated in place.
    assert torch.equal(q_got.detach(), q_before)
    assert torch.equal(k_got.detach(), k_before)
    assert q_out_got.data_ptr() != q_got.data_ptr()
    assert k_out_got.data_ptr() != k_got.data_ptr()
    torch.testing.assert_close(q_out_got, q_out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out_got, k_out_ref, atol=1e-5, rtol=1e-5)

    dq_up = torch.randn_like(q_out_ref)
    dk_up = torch.randn_like(k_out_ref)
    (q_out_ref * dq_up).sum().add((k_out_ref * dk_up).sum()).backward()
    (q_out_got * dq_up).sum().add((k_out_got * dk_up).sum()).backward()
    torch.testing.assert_close(q_got.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_got.grad, k_ref.grad, atol=1e-5, rtol=1e-5)


# --- Fused Sigmoid Mul -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("strided_4d", [False, True], ids=["contiguous", "strided_4d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_sigmoid_mul_forward_and_backward_match_reference(strided_4d, dtype):
    torch.manual_seed(6)
    batch, seq_len, num_heads, head_dim = 2, 11, 6, 32
    if strided_4d:
        base_ref = torch.randn(batch, num_heads, seq_len, head_dim, dtype=dtype, requires_grad=True)
        base_got = base_ref.detach().clone().requires_grad_(True)
        attn_ref = base_ref.transpose(1, 2)
        attn_got = base_got.transpose(1, 2)
        assert not attn_got.is_contiguous()
    else:
        base_ref = torch.randn(batch, seq_len, num_heads, head_dim, dtype=dtype, requires_grad=True)
        base_got = base_ref.detach().clone().requires_grad_(True)
        attn_ref, attn_got = base_ref, base_got

    gate_ref = torch.randn(batch, seq_len, num_heads * head_dim, dtype=dtype, requires_grad=True)
    gate_got = gate_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(gate_ref)

    y_ref = attn_ref.reshape(batch, seq_len, -1).contiguous() * torch.sigmoid(gate_ref)
    y_got = fused_sigmoid_mul(attn_got, gate_got)
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_got, y_ref, atol=atol, rtol=rtol)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    torch.testing.assert_close(base_got.grad, base_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gate_got.grad, gate_ref.grad, atol=atol, rtol=rtol)


# --- Big-Chunk Softcap Linear Cross-Entropy --------------------------------------------------------------------------


def test_choose_chunk_size_matches_big_chunk_policy():
    assert choose_chunk_size(4096, 202_048) == 1024
    assert choose_chunk_size(4096, 262_144) == 1024
    assert choose_chunk_size(4096, 152_064) == 2048
    assert choose_chunk_size(4096, 500_000) == 512
    assert choose_chunk_size(128, 202_048) == 128
    assert choose_chunk_size(0, 202_048) == 0
    assert choose_chunk_size(4096, 202_048, needs_w_grad=True) == 2048
    assert choose_chunk_size(4096, 262_144, needs_w_grad=True) == 2048
    assert choose_chunk_size(1024, 202_048, needs_w_grad=True) == 1024


@pytest.mark.parametrize(
    ("logit_scale", "softcap"),
    [(0.196, 20.0), (0.1768, None), (None, 30.0), (None, None)],
    ids=["scale_and_softcap", "scale_only", "softcap_only", "plain_ce"],
)
@pytest.mark.parametrize(
    "num_items_in_batch", [None, 24, torch.tensor(24.0)], ids=["mean", "int_denom", "tensor_denom"]
)
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_head", "frozen_head_lora"])
def test_softcap_linear_cross_entropy_multi_chunk_parity(logit_scale, softcap, num_items_in_batch, train_weight):
    torch.manual_seed(7)
    batch, seq_len, hidden_dim, vocab_size = 2, 15, 32, 97
    h_ref = torch.randn(batch, seq_len, hidden_dim, dtype=torch.float32, requires_grad=True)
    w_ref = (torch.randn(vocab_size, hidden_dim, dtype=torch.float32) * 0.2).detach().requires_grad_(train_weight)
    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_weight)

    labels = torch.randint(0, vocab_size, (batch, seq_len))
    labels[:, :3] = LABEL_IGNORE_INDEX
    shift_labels = shift_causal_labels(labels)

    loss_ref, acc_ref = _softcap_ce_ref(
        h_ref,
        w_ref,
        shift_labels,
        logit_scale=logit_scale,
        softcap=softcap,
        num_items_in_batch=num_items_in_batch,
    )
    # chunk_size=8 splits 30 tokens into 4 chunks [8, 8, 8, 6], exercising ragged tail chunking.
    loss_got, acc_got = fused_softcap_linear_cross_entropy(
        h_got,
        w_got,
        shift_labels,
        logit_scale=logit_scale,
        softcap=softcap,
        num_items_in_batch=num_items_in_batch,
        chunk_size=8,
    )

    torch.testing.assert_close(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_got, acc_ref, atol=1e-6, rtol=1e-6)

    loss_ref.backward()
    loss_got.backward()
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    else:
        assert w_got.grad is None


def test_softcap_linear_cross_entropy_bf16_matches_reference_without_underflow():
    torch.manual_seed(8)
    h_ref = torch.randn(2, 17, 32, dtype=torch.bfloat16, requires_grad=True)
    w_ref = (torch.randn(128, 32, dtype=torch.bfloat16) * 0.2).detach().requires_grad_(True)
    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    shift_labels = shift_causal_labels(torch.randint(0, 128, (2, 17)))

    loss_ref, acc_ref = _softcap_ce_ref(
        h_ref, w_ref, shift_labels, logit_scale=0.196, softcap=20.0, num_items_in_batch=None
    )
    loss_got, acc_got = fused_softcap_linear_cross_entropy(
        h_got, w_got, shift_labels, logit_scale=0.196, softcap=20.0, chunk_size=10
    )
    torch.testing.assert_close(loss_got, loss_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(acc_got, acc_ref, atol=1e-6, rtol=1e-6)

    loss_ref.backward()
    loss_got.backward()
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w_got.grad, w_ref.grad, atol=2e-2, rtol=2e-2)


def test_softcap_linear_cross_entropy_all_ignored_returns_zero_without_nan():
    torch.manual_seed(9)
    h = torch.randn(2, 8, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    all_ignored = torch.full((2, 8), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, acc = fused_softcap_linear_cross_entropy(h, w, all_ignored, logit_scale=0.196, softcap=20.0, chunk_size=4)
    assert loss.item() == 0.0 and torch.isfinite(loss)
    assert acc.item() == 0.0 and torch.isfinite(acc)
    loss.backward()
    assert h.grad is not None and torch.equal(h.grad, torch.zeros_like(h))
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))


def test_softcap_linear_cross_entropy_frozen_head_skips_weight_grad_allocation(monkeypatch):
    """When ``weight.requires_grad=False`` (LoRA), no ``[V, H]`` fp32 accumulator is allocated."""
    torch.manual_seed(10)
    vocab_size, hidden_dim = 64, 16
    h = torch.randn(2, 6, hidden_dim, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=False)
    labels = torch.randint(0, vocab_size, (2, 6))

    allocated_shapes: list[tuple[int, ...]] = []
    real_zeros = torch.zeros

    def spy_zeros(*args, **kwargs):
        out = real_zeros(*args, **kwargs)
        allocated_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch, "zeros", spy_zeros)
    loss, _ = fused_softcap_linear_cross_entropy(h, w, labels, logit_scale=0.196, softcap=20.0, chunk_size=4)
    loss.backward()
    assert (vocab_size, hidden_dim) not in allocated_shapes
    assert w.grad is None and h.grad is not None


def test_softcap_linear_cross_entropy_rejects_second_backward_with_retain_graph():
    torch.manual_seed(12)
    h = torch.randn(2, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(32, 16, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 32, (2, 6))
    loss, _ = fused_softcap_linear_cross_entropy(h, w, labels, logit_scale=0.196, softcap=20.0, chunk_size=4)
    loss.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        loss.backward()


# --- Fused Head Guards -----------------------------------------------------------------------------------------------


def _mock_fusable_model() -> nn.Module:
    model = nn.Module()
    model.config = SimpleNamespace(return_dict=True)
    lm_head = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    lm_head.weight = _FakeCudaParameter(lm_head.weight.data)
    model.lm_head = lm_head
    model.train()
    return model


def test_can_fuse_lm_head_accepts_clean_cuda_head_and_rejects_every_unsafe_case(monkeypatch):
    labels = torch.zeros(2, 4, dtype=torch.long)

    def _check(model, **overrides) -> bool:
        params = {
            "labels": labels,
            "use_cache": False,
            "cache": None,
            "logits_to_keep": 0,
            "kwargs": {},
            "inputs_embeds": None,
        }
        params.update(overrides)
        return can_fuse_lm_head(model, **params)

    # Positive baseline.
    assert _check(_mock_fusable_model()) is True

    # Labels / training / grad / cache / logits_to_keep / return_dict / loss kwargs guards.
    assert _check(_mock_fusable_model(), labels=None) is False
    eval_model = _mock_fusable_model().eval()
    assert _check(eval_model) is False
    with torch.no_grad():
        assert _check(_mock_fusable_model()) is False
    assert _check(_mock_fusable_model(), use_cache=True) is False
    assert _check(_mock_fusable_model(), cache=object()) is False
    assert _check(_mock_fusable_model(), logits_to_keep=1) is False
    assert _check(_mock_fusable_model(), logits_to_keep=torch.tensor([0, 1])) is False
    assert _check(_mock_fusable_model(), kwargs={"return_dict": False}) is False
    no_dict_model = _mock_fusable_model()
    no_dict_model.config.return_dict = False
    assert _check(no_dict_model) is False
    assert _check(_mock_fusable_model(), kwargs={"skip_logits": False}) is False
    assert _check(_mock_fusable_model(), kwargs={"use_token_scaling": True}) is False

    # Custom loss_function override.
    custom_loss_model = _mock_fusable_model()
    custom_loss_model._loss_function = lambda *a, **kw: None
    assert _check(custom_loss_model) is False

    # CPU weight, fp16 weight, and fp64 weight stay on the unfused path.
    cpu_model = _mock_fusable_model()
    cpu_model.lm_head.weight = nn.Parameter(torch.randn(32, 16))
    assert _check(cpu_model) is False
    fp16_model = _mock_fusable_model()
    fp16_model.lm_head.weight = _FakeCudaParameter(torch.randn(32, 16, dtype=torch.float16))
    assert _check(fp16_model) is False
    fp64_model = _mock_fusable_model()
    fp64_model.lm_head.weight = _FakeCudaParameter(torch.randn(32, 16, dtype=torch.float64))
    assert _check(fp64_model) is False

    # FP16 CUDA autocast stays on the unfused path (prevents fp16 subnormal probability drift).
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type="cuda": device_type == "cuda")
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type="cuda": torch.float16)
    assert _check(_mock_fusable_model()) is False
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type="cuda": torch.bfloat16)
    assert _check(_mock_fusable_model()) is True
    monkeypatch.undo()

    # Biased lm_head.
    biased_model = _mock_fusable_model()
    biased_model.lm_head.bias = _FakeCudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    assert _check(biased_model) is False

    # Non-nn.Linear lm_head (e.g. PEFT LoRA wrapper).
    class _WrappedLinear(nn.Linear):
        pass

    wrapped_model = _mock_fusable_model()
    wrapped_head = _WrappedLinear(16, 32, bias=False, dtype=torch.bfloat16)
    wrapped_head.weight = _FakeCudaParameter(wrapped_head.weight.data)
    wrapped_model.lm_head = wrapped_head
    assert _check(wrapped_model) is False

    # TP2 instance forward patch (``"forward" in lm_head.__dict__``).
    tp_fwd_model = _mock_fusable_model()
    tp_fwd_model.lm_head.forward = lambda x: x
    assert _check(tp_fwd_model) is False

    # TP2 / forward or backward hook on lm_head.
    hooked_model = _mock_fusable_model()
    hooked_model.lm_head.register_forward_pre_hook(lambda _m, inp: inp)
    assert _check(hooked_model) is False
    bwd_hooked_model = _mock_fusable_model()
    bwd_hooked_model.lm_head.register_full_backward_hook(lambda _m, gi, go: None)
    assert _check(bwd_hooked_model) is False

    # DTensor duck-type (``hasattr(weight, "to_local")``).
    dtensor_model = _mock_fusable_model()
    dtensor_model.lm_head.weight = _FakeDTensorParameter(dtensor_model.lm_head.weight.data)
    assert _check(dtensor_model) is False


def test_empty_batch_edge_cases_across_all_ops():
    h = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    w = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    assert centered_rms_norm(h, w, 1e-6).shape == (0, 16)
    assert centered_rms_norm_residual_add(h, h, w, 1e-6).shape == (0, 16)
    assert input_scaled_rms_norm(h, w, 1e-6).shape == (0, 16)
    assert fused_residual_gate(h, h, w, 1.0, 1e-3).shape == (0, 16)

    q = torch.empty((0, 4, 5, 16), dtype=torch.float32, requires_grad=True)
    k = torch.empty((0, 2, 5, 16), dtype=torch.float32, requires_grad=True)
    cos = torch.empty((0, 5, 16), dtype=torch.float32)
    sin = torch.empty((0, 5, 16), dtype=torch.float32)
    qo, ko = fused_rope(q, k, cos, sin)
    assert qo.shape == q.shape and ko.shape == k.shape

    a = torch.empty((0, 5, 4, 16), dtype=torch.float32, requires_grad=True)
    g = torch.empty((0, 5, 64), dtype=torch.float32, requires_grad=True)
    assert fused_sigmoid_mul(a, g).shape == (0, 5, 64)

    lm_w = torch.randn((32, 16), dtype=torch.float32, requires_grad=True)
    labels = torch.empty((0,), dtype=torch.long)
    loss, acc = fused_softcap_linear_cross_entropy(h, lm_w, labels, logit_scale=0.196, softcap=20.0)
    assert loss.item() == 0.0 and acc.item() == 0.0
    loss.backward()
    assert h.grad is not None and h.grad.shape == h.shape
    assert lm_w.grad is not None and torch.equal(lm_w.grad, torch.zeros_like(lm_w))


# --- CPU Pass-Through Preservation (runs when transformers >= 5.24 ships Muse models) --------------------------------


def test_cpu_patches_preserve_bit_exact_upstream_outputs():
    """On CPU, patched Muse Glimmer and Muse Spark modules delegate straight to upstream transformers."""
    if importlib.util.find_spec("transformers.models.muse_glimmer") is None:
        pytest.skip("installed transformers build does not ship muse_glimmer / muse_spark")
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed on this host")

    modeling_muse_glimmer = importlib.import_module("transformers.models.muse_glimmer.modeling_muse_glimmer")
    modeling_muse_spark = importlib.import_module("transformers.models.muse_spark.modeling_muse_spark")
    muse_glimmer_family = importlib.import_module("halo.models.families.muse_glimmer")
    muse_spark_family = importlib.import_module("halo.models.families.muse_spark")

    torch.manual_seed(11)
    glimmer_norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(32, eps=1e-6).to(torch.bfloat16)
    glimmer_norm.weight.data.normal_(std=0.2)
    spark_norm = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm(32, eps=1e-6).to(torch.bfloat16)
    spark_norm.weight.data.normal_(std=0.2)
    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)

    glimmer_ref = copy.deepcopy(glimmer_norm)(x)
    spark_ref = copy.deepcopy(spark_norm)(x)

    muse_glimmer_family.apply_muse_glimmer_patches()
    muse_spark_family.apply_muse_spark_patches()

    assert torch.equal(glimmer_norm(x), glimmer_ref)
    assert torch.equal(spark_norm(x), spark_ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
