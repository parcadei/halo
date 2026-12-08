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
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import fused_lora, softcap_cross_entropy
from halo.kernels.fused_lora import (
    fused_lora_linear,
    fused_packed_lora_linear,
    is_fusable_lora_linear,
    try_fused_packed_lora_linear,
    warm_fused_lora_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_ops import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_and_norm,
    fused_qk_norm_scale_rope,
    fused_residual_gate,
    fused_rms_norm_sigmoid_mul,
    fused_rope,
    fused_sigmoid_mul,
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    rms_norm_residual_gate_and_centered_norm,
)
from halo.kernels.softcap_cross_entropy import (
    can_fuse_lm_head,
    choose_chunk_size,
    fused_softcap_linear_cross_entropy,
    resolve_valid_label_indices,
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
        loss = flat_logits.sum() * 0.0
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


@pytest.mark.parametrize(("rows", "expected_policy"), [(64, ""), (65, "evict_first")])
def test_softcap_ce_selects_streaming_policy_only_for_large_chunks(monkeypatch, rows, expected_policy):
    kernel = MagicMock()
    monkeypatch.setattr(softcap_cross_entropy, "_chunk_softcap_ce_kernel", kernel, raising=False)
    logits = torch.empty((rows, 262144), dtype=torch.bfloat16, device="meta")
    targets = torch.zeros(rows, dtype=torch.long)
    losses = torch.zeros(rows)
    correct = torch.zeros(rows, dtype=torch.int32)
    valid = torch.zeros_like(correct)

    softcap_cross_entropy._chunk_softcap_ce_triton(
        logits, targets, losses, correct, valid, logit_scale=0.196, softcap=20.0, ignore_index=-100, write_grad=True
    )

    kernel.__getitem__.assert_called_once_with((rows,))
    assert kernel.__getitem__.return_value.call_args.kwargs["LOGITS_EVICTION"] == expected_policy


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
    mid_e, ffn_e = centered_rms_norm_residual_add_and_norm(h, h, w, 1e-6, w, 1e-6)
    assert mid_e.shape == (0, 16) and ffn_e.shape == (0, 16)
    assert input_scaled_rms_norm(h, w, 1e-6).shape == (0, 16)
    assert fused_residual_gate(h, h, w, 1.0, 1e-3).shape == (0, 16)
    s_mid_e, s_ffn_e = rms_norm_residual_gate_and_centered_norm(h, h, w, w, 1e-6, 1.0, 1e-3, 1e-6)
    assert s_mid_e.shape == (0, 16) and s_ffn_e.shape == (0, 16)
    assert input_scaled_rms_norm_residual_gate(h, h, w, w, 1e-6, 1.0, 1e-3).shape == (0, 16)

    q = torch.empty((0, 4, 5, 16), dtype=torch.float32, requires_grad=True)
    k = torch.empty((0, 2, 5, 16), dtype=torch.float32, requires_grad=True)
    cos = torch.empty((0, 5, 16), dtype=torch.float32)
    sin = torch.empty((0, 5, 16), dtype=torch.float32)
    qo, ko = fused_rope(q, k, cos, sin)
    assert qo.shape == q.shape and ko.shape == k.shape

    q_bshd = torch.empty((0, 5, 4, 16), dtype=torch.float32, requires_grad=True)
    k_bshd = torch.empty((0, 5, 2, 16), dtype=torch.float32, requires_grad=True)
    qo2, ko2 = fused_qk_norm_scale_rope(q_bshd, k_bshd, cos, sin, 1.5, 1e-6)
    assert qo2.shape == (0, 4, 5, 16) and ko2.shape == (0, 2, 5, 16)
    qo3, ko3 = fused_qk_norm_scale_rope(q_bshd, k_bshd, None, None, 1.5, 1e-6)
    assert qo3.shape == (0, 4, 5, 16) and ko3.shape == (0, 2, 5, 16)

    a = torch.empty((0, 5, 4, 16), dtype=torch.float32, requires_grad=True)
    g = torch.empty((0, 5, 64), dtype=torch.float32, requires_grad=True)
    assert fused_sigmoid_mul(a, g).shape == (0, 5, 64)
    assert fused_rms_norm_sigmoid_mul(a, g, 1e-6).shape == (0, 5, 64)

    lm_w = torch.randn((32, 16), dtype=torch.float32, requires_grad=True)
    labels = torch.empty((0,), dtype=torch.long)
    loss, acc = fused_softcap_linear_cross_entropy(h, lm_w, labels, logit_scale=0.196, softcap=20.0)
    assert loss.item() == 0.0 and acc.item() == 0.0
    loss.backward()
    assert h.grad is not None and h.grad.shape == h.shape
    assert lm_w.grad is not None and torch.equal(lm_w.grad, torch.zeros_like(lm_w))


# --- Zero-Cast Fused LoRA Linear -------------------------------------------------------------------------------------


class _MockLoraLinear(nn.Module):
    """Minimal PEFT ``LoraLinear`` stand-in with stock PEFT forward semantics for CPU autograd and guard tests."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        scaling: float = 2.0,
        dropout_p: float = 0.0,
        base_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        bias: bool = False,
        adapter: str = "default",
    ):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=bias, dtype=base_dtype)
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        a = nn.Linear(in_features, rank, bias=False, dtype=lora_dtype)
        b = nn.Linear(rank, out_features, bias=False, dtype=lora_dtype)
        nn.init.normal_(a.weight, std=0.1)
        nn.init.normal_(b.weight, std=0.1)
        self.lora_A = nn.ModuleDict({adapter: a})
        self.lora_B = nn.ModuleDict({adapter: b})
        self.lora_dropout = nn.ModuleDict({adapter: nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()})
        self.scaling = {adapter: scaling}
        self.active_adapters = [adapter]
        self.merged = False
        self.merged_adapters: list[str] = []
        self.disable_adapters = False
        self.lora_variant: dict = {}
        self.lora_magnitude_vector = nn.ModuleDict()
        self.fan_in_fan_out = False
        self.fallback_calls = 0

    def get_base_layer(self) -> nn.Module:
        return self.base_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.fallback_calls += 1
        result = self.base_layer(x)
        out_dtype = result.dtype
        if self.disable_adapters or self.merged:
            return result
        for adapter in self.active_adapters:
            a = self.lora_A[adapter]
            b = self.lora_B[adapter]
            drop = self.lora_dropout[adapter]
            x_cast = x.to(a.weight.dtype)
            result = result + b(a(drop(x_cast))) * self.scaling[adapter]
        return result.to(out_dtype)


@pytest.mark.parametrize(
    ("base_dtype", "lora_dtype", "has_bias", "scaling"),
    [
        (torch.bfloat16, torch.float32, False, 2.0),
        (torch.bfloat16, torch.bfloat16, True, 0.5),
        (torch.float32, torch.float32, False, 1.5),
    ],
    ids=["bf16_base_fp32_lora", "bf16_all_biased_rslora", "fp32_all"],
)
def test_fused_lora_linear_parity_dropout_zero(monkeypatch, base_dtype, lora_dtype, has_bias, scaling):
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(20)
    mod_ref = _MockLoraLinear(
        32, 48, rank=8, scaling=scaling, dropout_p=0.0, base_dtype=base_dtype, lora_dtype=lora_dtype, bias=has_bias
    )
    mod_got = copy.deepcopy(mod_ref)
    x_ref = torch.randn(2, 7, 32, dtype=base_dtype, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 7, 48, dtype=base_dtype)

    assert is_fusable_lora_linear(mod_got, x_got)
    y_ref = mod_ref(x_ref)
    y_got = fused_lora_linear(mod_got, x_got)
    assert mod_got.fallback_calls == 0

    atol, rtol = (1e-5, 1e-5) if base_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_got, y_ref, atol=atol, rtol=rtol)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        mod_got.lora_A["default"].weight.grad, mod_ref.lora_A["default"].weight.grad, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        mod_got.lora_B["default"].weight.grad, mod_ref.lora_B["default"].weight.grad, atol=atol, rtol=rtol
    )
    assert mod_got.base_layer.weight.grad is None


@pytest.mark.parametrize("dropout_p", [0.05, 0.25], ids=["p005", "p025"])
def test_fused_lora_linear_dropout_backward_exact_mask_and_eval_mode(monkeypatch, dropout_p):
    """Dropout backward uses the explicit saved mask (never ``x_drop == 0``), distinguishing genuine zeros from
    dropped entries, and eval mode disables dropout."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(21)
    mod = _MockLoraLinear(
        24, 32, rank=4, scaling=1.75, dropout_p=dropout_p, base_dtype=torch.float32, lora_dtype=torch.float32
    )

    # Plant exact 0.0 entries in x; if backward inferred mask from x_drop == 0 it would zero kept-zero gradients.
    x_got = torch.randn(3, 5, 24, dtype=torch.float32)
    x_got[..., 0] = 0.0
    x_got.requires_grad_(True)
    x_ref = x_got.detach().clone().requires_grad_(True)
    mod_ref = copy.deepcopy(mod)
    dy = torch.randn(3, 5, 32, dtype=torch.float32)

    # Capture exact random draw by seeding identically before fused and manual mask reference.
    keep_p = 1.0 - dropout_p
    torch.manual_seed(99)
    y_got = fused_lora_linear(mod, x_got)
    assert mod.fallback_calls == 0

    torch.manual_seed(99)
    mask = (torch.rand(15, 24, dtype=torch.float32) < keep_p).to(torch.uint8).view(3, 5, 24)
    x_drop_ref = x_ref * mask.float() * (1.0 / keep_p)
    y_ref = mod_ref.base_layer(x_ref) + mod_ref.lora_B["default"](mod_ref.lora_A["default"](x_drop_ref)) * 1.75

    torch.testing.assert_close(y_got, y_ref, atol=1e-5, rtol=1e-5)
    (y_got * dy).sum().backward()
    (y_ref * dy).sum().backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        mod.lora_A["default"].weight.grad, mod_ref.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        mod.lora_B["default"].weight.grad, mod_ref.lora_B["default"].weight.grad, atol=1e-5, rtol=1e-5
    )

    # Verify eval mode skips dropout completely.
    mod.eval()
    mod_ref.eval()
    y_eval_got = fused_lora_linear(mod, x_got.detach())
    y_eval_ref = mod_ref(x_ref.detach())
    torch.testing.assert_close(y_eval_got, y_eval_ref, atol=1e-5, rtol=1e-5)


def test_fused_lora_linear_shared_input_projections_and_empty_batch(monkeypatch):
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(22)
    gate_ref = _MockLoraLinear(
        16, 24, rank=4, scaling=2.0, dropout_p=0.0, base_dtype=torch.bfloat16, lora_dtype=torch.float32
    )
    up_ref = _MockLoraLinear(
        16, 24, rank=4, scaling=2.0, dropout_p=0.0, base_dtype=torch.bfloat16, lora_dtype=torch.float32
    )
    gate_got, up_got = copy.deepcopy(gate_ref), copy.deepcopy(up_ref)

    x_ref = torch.randn(2, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 6, 24, dtype=torch.bfloat16)

    out_ref = F.silu(gate_ref(x_ref)) * up_ref(x_ref)
    out_got = F.silu(fused_lora_linear(gate_got, x_got)) * fused_lora_linear(up_got, x_got)
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    (out_ref * dy).sum().backward()
    (out_got * dy).sum().backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=3e-2, rtol=3e-2)

    # Empty batch M=0.
    x_empty = torch.empty((0, 6, 16), dtype=torch.bfloat16, requires_grad=True)
    gate_empty = copy.deepcopy(gate_ref)
    out_empty = fused_lora_linear(gate_empty, x_empty)
    assert out_empty.shape == (0, 6, 24)
    out_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == x_empty.shape
    assert torch.equal(gate_empty.lora_A["default"].weight.grad, torch.zeros_like(gate_empty.lora_A["default"].weight))
    assert torch.equal(gate_empty.lora_B["default"].weight.grad, torch.zeros_like(gate_empty.lora_B["default"].weight))


def test_fused_lora_linear_rejects_every_unsafe_case_and_falls_back(monkeypatch):
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)

    def _fresh(**kwargs) -> _MockLoraLinear:
        return _MockLoraLinear(16, 24, rank=4, base_dtype=torch.bfloat16, lora_dtype=torch.float32, **kwargs)

    # Positive baseline.
    ok = _fresh()
    assert is_fusable_lora_linear(ok, x) is True

    # Plain nn.Linear falls through.
    plain = nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
    assert is_fusable_lora_linear(plain, x) is False
    assert torch.equal(fused_lora_linear(plain, x), plain(x))

    # Disabled / merged / multi-adapter / variant / magnitude / fan_in_fan_out.
    for mutate in (
        lambda m: setattr(m, "disable_adapters", True),
        lambda m: setattr(m, "merged", True),
        lambda m: setattr(m, "active_adapters", ["default", "second"]),
        lambda m: m.lora_variant.__setitem__("default", object()),
        lambda m: m.lora_magnitude_vector.__setitem__("default", nn.Identity()),
        lambda m: setattr(m, "fan_in_fan_out", True),
        lambda m: m.base_layer.weight.requires_grad_(True),
        lambda m: setattr(m.lora_B["default"], "bias", nn.Parameter(torch.zeros(24))),
        lambda m: m.register_forward_pre_hook(lambda _m, inp: inp),
        lambda m: m.base_layer.register_forward_hook(lambda _m, _i, out: out),
        lambda m: m.lora_A["default"].register_full_backward_hook(lambda _m, gi, go: None),
        lambda m: m.lora_B["default"].register_forward_pre_hook(lambda _m, inp: inp),
        lambda m: m.lora_dropout["default"].register_forward_hook(lambda _m, _i, out: out),
    ):
        m = _fresh()
        mutate(m)
        assert is_fusable_lora_linear(m, x) is False

    # DTensor on base / lora_A / lora_B.
    for attr in ("base", "a", "b"):
        m = _fresh()
        if attr == "base":
            m.base_layer.weight = _FakeDTensorParameter(m.base_layer.weight.data, requires_grad=False)
        elif attr == "a":
            m.lora_A["default"].weight = _FakeDTensorParameter(m.lora_A["default"].weight.data)
        else:
            m.lora_B["default"].weight = _FakeDTensorParameter(m.lora_B["default"].weight.data)
        assert is_fusable_lora_linear(m, x) is False

    # Fallback invokes module.forward transparently.
    disabled = _fresh()
    disabled.disable_adapters = True
    out = fused_lora_linear(disabled, x)
    assert disabled.fallback_calls == 1
    assert torch.equal(out, disabled.base_layer(x))


def test_fused_lora_fast_cache_invalidates_on_every_mutation(monkeypatch):
    """After populating ``_halo_lora_fast_cache`` on a valid call, mutating any adapter flag, weight, bias, or hook
    immediately invalidates the cache and falls back."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)

    for mutate in (
        lambda m: setattr(m, "disable_adapters", True),
        lambda m: setattr(m, "merged", True),
        lambda m: setattr(m, "active_adapters", ["default", "second"]),
        lambda m: m.merged_adapters.append("default"),
        lambda m: m.lora_variant.__setitem__("default", object()),
        lambda m: m.lora_magnitude_vector.__setitem__("default", nn.Identity()),
        lambda m: setattr(m, "fan_in_fan_out", True),
        lambda m: m.base_layer.weight.requires_grad_(True),
        lambda m: setattr(m.lora_B["default"], "bias", nn.Parameter(torch.zeros(24))),
        lambda m: setattr(m, "base_layer", nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)),
        lambda m: m.register_forward_pre_hook(lambda _m, inp: inp),
        lambda m: m.base_layer.register_forward_hook(lambda _m, _i, out: out),
        lambda m: m.lora_A["default"].register_full_backward_hook(lambda _m, gi, go: None),
        lambda m: m.lora_B["default"].register_forward_pre_hook(lambda _m, inp: inp),
        lambda m: m.lora_dropout["default"].register_forward_hook(lambda _m, _i, out: out),
        lambda m: setattr(
            m.base_layer, "weight", _FakeDTensorParameter(m.base_layer.weight.data, requires_grad=False)
        ),
    ):
        m = _MockLoraLinear(16, 24, rank=4, base_dtype=torch.bfloat16, lora_dtype=torch.float32)
        assert is_fusable_lora_linear(m, x) is True
        assert getattr(m, fused_lora._FAST_CACHE_ATTR, None) is not None
        mutate(m)
        assert is_fusable_lora_linear(m, x) is False


# --- Packed Multi-Projection LoRA (Zero-Extra-VRAM Storage Views, QKV+Gate, Gate+Up, Philox Dropout) -----------------


@pytest.mark.parametrize(
    ("base_dtype", "lora_dtype", "has_bias", "scaling"),
    [
        (torch.bfloat16, torch.float32, False, 2.0),
        (torch.bfloat16, torch.bfloat16, True, 0.5),
        (torch.float32, torch.float32, False, 1.5),
    ],
    ids=["bf16_base_fp32_lora", "bf16_all_biased", "fp32_all"],
)
def test_packed_gate_up_lora_parity_zero_extra_storage_and_state_dict(
    monkeypatch, base_dtype, lora_dtype, has_bias, scaling
):
    """Packing ``[W_gate; W_up]`` shares one contiguous storage (0 extra base storage bytes), preserves exact
    ``state_dict`` keys/values, skips cache duplication on ``deepcopy``, and matches unpacked SwiGLU fwd+bwd."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(30)

    owner_ref = nn.Module()
    owner_ref.gate_proj = _MockLoraLinear(
        32, 48, rank=8, scaling=scaling, dropout_p=0.0, base_dtype=base_dtype, lora_dtype=lora_dtype, bias=has_bias
    )
    owner_ref.up_proj = _MockLoraLinear(
        32, 48, rank=8, scaling=scaling, dropout_p=0.0, base_dtype=base_dtype, lora_dtype=lora_dtype, bias=has_bias
    )
    owner_got = copy.deepcopy(owner_ref)
    state_before = {k: v.clone() for k, v in owner_got.state_dict().items()}

    x_ref = torch.randn(2, 7, 32, dtype=base_dtype, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 7, 48, dtype=base_dtype)

    gate_ref = owner_ref.gate_proj(x_ref)
    up_ref = owner_ref.up_proj(x_ref)
    out_ref = F.silu(gate_ref) * up_ref

    gate_up = try_fused_packed_lora_linear(
        owner_got, "_test_mlp_pack", (owner_got.gate_proj, owner_got.up_proj), x_got, return_packed=True
    )
    assert gate_up is not None
    assert gate_up.shape == (2, 7, 96)
    assert owner_got.gate_proj.fallback_calls == 0 and owner_got.up_proj.fallback_calls == 0

    # Zero-extra-storage view invariant: both base weights point into the single packed storage buffer.
    cache = owner_got._test_mlp_pack
    assert isinstance(cache, fused_lora._PackedBaseCache)
    packed_storage = cache.packed_w.untyped_storage().data_ptr()
    assert owner_got.gate_proj.base_layer.weight.untyped_storage().data_ptr() == packed_storage
    assert owner_got.up_proj.base_layer.weight.untyped_storage().data_ptr() == packed_storage
    assert (
        cache.packed_w.untyped_storage().nbytes()
        == (owner_ref.gate_proj.base_layer.weight.numel() + owner_ref.up_proj.base_layer.weight.numel())
        * owner_ref.gate_proj.base_layer.weight.element_size()
    )

    # Exact state_dict parity (keys, shapes, dtypes, and bit-exact values).
    state_after = owner_got.state_dict()
    assert set(state_after.keys()) == set(state_before.keys())
    for k, v_before in state_before.items():
        assert torch.equal(state_after[k], v_before), f"state_dict mismatch at {k}"

    # deepcopy drops cache cleanly without duplicating packed storage.
    owner_copy = copy.deepcopy(owner_got)
    assert owner_copy._test_mlp_pack is None

    # Forward + backward numerical parity through split-half SiLU*up.
    g_half, u_half = gate_up.chunk(2, dim=-1)
    out_got = F.silu(g_half) * u_half
    atol, rtol = (1e-5, 1e-5) if base_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(out_got, out_ref, atol=atol, rtol=rtol)

    (out_ref * dy).sum().backward()
    (out_got * dy).sum().backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    for name in ("gate_proj", "up_proj"):
        m_got = getattr(owner_got, name)
        m_ref = getattr(owner_ref, name)
        torch.testing.assert_close(
            m_got.lora_A["default"].weight.grad, m_ref.lora_A["default"].weight.grad, atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            m_got.lora_B["default"].weight.grad, m_ref.lora_B["default"].weight.grad, atol=atol, rtol=rtol
        )
        assert m_got.base_layer.weight.grad is None

    # Cache invalidates and repacks cleanly if a base weight is replaced.
    old_ptr = owner_got.gate_proj.base_layer.weight.data_ptr()
    owner_got.gate_proj.base_layer.weight.data = torch.randn_like(owner_got.gate_proj.base_layer.weight)
    assert owner_got.gate_proj.base_layer.weight.data_ptr() != old_ptr
    repacked = try_fused_packed_lora_linear(
        owner_got, "_test_mlp_pack", (owner_got.gate_proj, owner_got.up_proj), x_got.detach(), return_packed=True
    )
    assert repacked is not None
    assert owner_got._test_mlp_pack.packed_w.untyped_storage().data_ptr() == (
        owner_got.gate_proj.base_layer.weight.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("gate_is_lora", [False, True], ids=["glimmer_hybrid_qkvg", "spark_all_lora_qkvg"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_packed_qkv_gate_lora_and_strided_downstream_ops_parity(monkeypatch, gate_is_lora, dtype):
    """4-way packed ``(q, k, v, gate)`` handles both hybrid (3 LoRA + 1 plain frozen linear, Glimmer layout) and
    4-LoRA (Spark layout), feeds zero-copy strided views directly into ``fused_qk_norm_scale_rope`` and
    ``fused_sigmoid_mul`` / ``fused_rms_norm_sigmoid_mul``, and matches unpacked fwd+bwd grads."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(31)
    batch, seq_len, hidden, num_q_heads, num_kv_heads, head_dim = 2, 7, 32, 4, 2, 16
    q_dim, kv_dim = num_q_heads * head_dim, num_kv_heads * head_dim

    owner_ref = nn.Module()
    owner_ref.q_proj = _MockLoraLinear(hidden, q_dim, rank=8, scaling=2.0, base_dtype=dtype, lora_dtype=torch.float32)
    owner_ref.k_proj = _MockLoraLinear(hidden, kv_dim, rank=8, scaling=2.0, base_dtype=dtype, lora_dtype=torch.float32)
    owner_ref.v_proj = _MockLoraLinear(hidden, kv_dim, rank=8, scaling=2.0, base_dtype=dtype, lora_dtype=torch.float32)
    if gate_is_lora:
        owner_ref.gate_proj = _MockLoraLinear(
            hidden, q_dim, rank=8, scaling=2.0, base_dtype=dtype, lora_dtype=torch.float32
        )
    else:
        owner_ref.gate_proj = nn.Linear(hidden, q_dim, bias=False, dtype=dtype)
        owner_ref.gate_proj.weight.requires_grad_(False)
    owner_got = copy.deepcopy(owner_ref)

    x_ref = torch.randn(batch, seq_len, hidden, dtype=dtype, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    angles = torch.randn(1, seq_len, head_dim // 2)
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)

    # Unpacked reference.
    q_ref = owner_ref.q_proj(x_ref).view(batch, seq_len, num_q_heads, head_dim)
    k_ref = owner_ref.k_proj(x_ref).view(batch, seq_len, num_kv_heads, head_dim)
    v_ref = owner_ref.v_proj(x_ref).view(batch, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    g_ref = owner_ref.gate_proj(x_ref)
    qo_ref, ko_ref = fused_qk_norm_scale_rope(q_ref, k_ref, cos, sin, 1.5, 1e-6)
    sm_ref = fused_sigmoid_mul(qo_ref.transpose(1, 2), g_ref)
    onsm_ref = fused_rms_norm_sigmoid_mul(qo_ref.transpose(1, 2), g_ref, 1e-6)

    # Packed 4-way QKVG.
    packed_out = try_fused_packed_lora_linear(
        owner_got,
        "_test_qkvg",
        (owner_got.q_proj, owner_got.k_proj, owner_got.v_proj, owner_got.gate_proj),
        x_got,
    )
    assert packed_out is not None
    q_flat, k_flat, v_flat, g_got = packed_out
    # Zero-copy output views share one packed output storage.
    out_storage = q_flat.untyped_storage().data_ptr()
    assert k_flat.untyped_storage().data_ptr() == out_storage
    assert v_flat.untyped_storage().data_ptr() == out_storage
    assert g_got.untyped_storage().data_ptr() == out_storage
    # Zero-copy base weight views share one packed base storage.
    w_storage = owner_got._test_qkvg.packed_w.untyped_storage().data_ptr()
    for mod in (owner_got.q_proj, owner_got.k_proj, owner_got.v_proj, owner_got.gate_proj):
        base = mod.base_layer if hasattr(mod, "base_layer") else mod
        assert base.weight.untyped_storage().data_ptr() == w_storage

    q_got = q_flat.view(batch, seq_len, num_q_heads, head_dim)
    k_got = k_flat.view(batch, seq_len, num_kv_heads, head_dim)
    v_got = v_flat.view(batch, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    qo_got, ko_got = fused_qk_norm_scale_rope(q_got, k_got, cos, sin, 1.5, 1e-6)
    sm_got = fused_sigmoid_mul(qo_got.transpose(1, 2), g_got)
    onsm_got = fused_rms_norm_sigmoid_mul(qo_got.transpose(1, 2), g_got, 1e-6)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(qo_got, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko_got, ko_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(v_got, v_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(sm_got, sm_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(onsm_got, onsm_ref, atol=atol, rtol=rtol)

    dq, dk, dv, dsm, donsm = (
        torch.randn_like(qo_ref) * 0.25,
        torch.randn_like(ko_ref) * 0.25,
        torch.randn_like(v_ref) * 0.25,
        torch.randn_like(sm_ref) * 0.25,
        torch.randn_like(onsm_ref) * 0.25,
    )
    (
        (qo_ref * dq).sum()
        + (ko_ref * dk).sum()
        + (v_ref * dv).sum()
        + (sm_ref * dsm).sum()
        + (onsm_ref * donsm).sum()
    ).backward()
    (
        (qo_got * dq).sum()
        + (ko_got * dk).sum()
        + (v_got * dv).sum()
        + (sm_got * dsm).sum()
        + (onsm_got * donsm).sum()
    ).backward()

    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    for name in ("q_proj", "k_proj", "v_proj", *(["gate_proj"] if gate_is_lora else [])):
        m_got, m_ref = getattr(owner_got, name), getattr(owner_ref, name)
        grad_atol = 1e-5 if dtype == torch.float32 else 6e-2
        torch.testing.assert_close(
            m_got.lora_A["default"].weight.grad, m_ref.lora_A["default"].weight.grad, atol=grad_atol, rtol=rtol
        )
        torch.testing.assert_close(
            m_got.lora_B["default"].weight.grad, m_ref.lora_B["default"].weight.grad, atol=grad_atol, rtol=rtol
        )


def test_packed_lora_partial_grads_empty_batch_and_safety_fallbacks(monkeypatch):
    """Packed LoRA handles partial ``None`` branch grads, empty batches, differing ranks, and safely rejects plain
    non-PEFT groups, trainable FSDP2 weights, DTensors, and hooked modules without repacking weights."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(32)

    # Differing ranks + partial None grad (only branch 0 receives gradient).
    owner = nn.Module()
    m0 = _MockLoraLinear(16, 20, rank=4, scaling=1.5, base_dtype=torch.float32, lora_dtype=torch.float32)
    m1 = _MockLoraLinear(16, 12, rank=8, scaling=0.5, base_dtype=torch.float32, lora_dtype=torch.float32)
    m0_ref, m1_ref = copy.deepcopy(m0), copy.deepcopy(m1)
    x_got = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    x_ref = x_got.detach().clone().requires_grad_(True)

    y0_got, y1_got = fused_packed_lora_linear(owner, "_p", (m0, m1), x_got)
    y0_ref, _ = m0_ref(x_ref), m1_ref(x_ref)
    dy0 = torch.randn_like(y0_ref)
    (y0_got * dy0).sum().backward()
    (y0_ref * dy0).sum().backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        m0.lora_A["default"].weight.grad, m0_ref.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.equal(m1.lora_A["default"].weight.grad, torch.zeros_like(m1.lora_A["default"].weight))

    # Empty batch M=0 for both return_packed=True and return_packed=False.
    x_empty = torch.empty((0, 4, 16), dtype=torch.float32, requires_grad=True)
    m0e, m1e = copy.deepcopy(m0_ref), copy.deepcopy(m1_ref)
    o_packed = try_fused_packed_lora_linear(nn.Module(), "_pe", (m0e, m1e), x_empty, return_packed=True)
    assert o_packed is not None and o_packed.shape == (0, 4, 32)
    o_packed.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == x_empty.shape
    assert torch.equal(m0e.lora_A["default"].weight.grad, torch.zeros_like(m0e.lora_A["default"].weight))

    # Plain frozen non-PEFT group (no LoRA member) -> returns None and never mutates storage!
    p0 = nn.Linear(16, 12, bias=False)
    p1 = nn.Linear(16, 12, bias=False)
    p0.weight.requires_grad_(False)
    p1.weight.requires_grad_(False)
    ptr0, ptr1 = p0.weight.data_ptr(), p1.weight.data_ptr()
    assert try_fused_packed_lora_linear(nn.Module(), "_plain", (p0, p1), x_ref.detach()) is None
    assert p0.weight.data_ptr() == ptr0 and p1.weight.data_ptr() == ptr1

    # Trainable base weight (full-SFT) or DTensor -> returns None cleanly.
    t0 = _MockLoraLinear(16, 12, rank=4, base_dtype=torch.float32, lora_dtype=torch.float32)
    t1 = _MockLoraLinear(16, 12, rank=4, base_dtype=torch.float32, lora_dtype=torch.float32)
    t1.base_layer.weight.requires_grad_(True)
    assert try_fused_packed_lora_linear(nn.Module(), "_train", (t0, t1), x_ref.detach()) is None

    d0 = _MockLoraLinear(16, 12, rank=4, base_dtype=torch.float32, lora_dtype=torch.float32)
    d1 = _MockLoraLinear(16, 12, rank=4, base_dtype=torch.float32, lora_dtype=torch.float32)
    d1.base_layer.weight = _FakeDTensorParameter(d1.base_layer.weight.data, requires_grad=False)
    assert try_fused_packed_lora_linear(nn.Module(), "_dtensor", (d0, d1), x_ref.detach()) is None


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("dropout_p", [0.0, 0.1], ids=["p0", "p01"])
def test_packed_lora_checkpoint_recompute_determinism(monkeypatch, use_reentrant, dropout_p):
    """Both ``use_reentrant=False`` and ``use_reentrant=True`` activation checkpointing produce finite, exact
    gradients matching uncheckpointed execution for packed LoRA."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(33)
    owner_ref = nn.Module()
    owner_ref.g = _MockLoraLinear(
        16, 20, rank=4, scaling=2.0, dropout_p=dropout_p, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_ref.u = _MockLoraLinear(
        16, 20, rank=4, scaling=2.0, dropout_p=dropout_p, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_ck = copy.deepcopy(owner_ref)
    x_ref = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    x_ck = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 5, 20, dtype=torch.float32)

    def _block(owner, inp):
        gu = fused_packed_lora_linear(owner, "_ck_mlp", (owner.g, owner.u), inp, return_packed=True)
        g, u = gu.chunk(2, dim=-1)
        return F.silu(g) * u

    torch.manual_seed(777)
    y_ref = _block(owner_ref, x_ref)
    (y_ref * dy).sum().backward()

    torch.manual_seed(777)
    y_ck = torch.utils.checkpoint.checkpoint(lambda inp: _block(owner_ck, inp), x_ck, use_reentrant=use_reentrant)
    (y_ck * dy).sum().backward()

    torch.testing.assert_close(y_ck, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_ck.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        owner_ck.g.lora_A["default"].weight.grad, owner_ref.g.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        owner_ck.u.lora_B["default"].weight.grad, owner_ref.u.lora_B["default"].weight.grad, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("dropout_p", [0.0, 0.25], ids=["p0", "p025"])
def test_fused_and_packed_lora_finite_diff_gradcheck(monkeypatch, dropout_p):
    """Finite-difference gradient check (fixed seed, with planted exact 0.0 entries in ``x``) confirms exact analytical
    derivatives for ``dX``, ``dW_A``, and ``dW_B`` in both single and packed LoRA paths."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(34)

    x0 = torch.randn(3, 6, dtype=torch.float32)
    x0[:, 0] = 0.0  # genuine zeros must keep exact nonzero gradients when not dropped
    base_w0 = torch.randn(5, 6, dtype=torch.float32)
    base_w1 = torch.randn(4, 6, dtype=torch.float32)
    packed_w = torch.cat((base_w0, base_w1), dim=0)
    a0 = torch.randn(3, 6, dtype=torch.float32)
    b0 = torch.randn(5, 3, dtype=torch.float32)
    a1 = torch.randn(3, 6, dtype=torch.float32)
    b1 = torch.randn(4, 3, dtype=torch.float32)
    dy_single = torch.randn(3, 5, dtype=torch.float32)
    dy_packed = torch.randn(3, 9, dtype=torch.float32)
    eps = 1e-3

    # Single _FusedLoraLinear finite-diff check.
    def _single_loss(x_t, a_t, b_t):
        torch.manual_seed(1234)
        out = fused_lora._FusedLoraLinear.apply(x_t, base_w0, None, a_t, b_t, 1.5, dropout_p, True, torch.float32)
        return (out * dy_single).sum()

    x_s, a_s, b_s = x0.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    _single_loss(x_s, a_s, b_s).backward()
    for param, grad, name in ((x_s, x_s.grad, "x"), (a_s, a_s.grad, "a"), (b_s, b_s.grad, "b")):
        num_grad = torch.zeros_like(param)
        with torch.no_grad():
            for idx in range(param.numel()):
                flat = param.detach().clone().view(-1)
                flat[idx] += eps
                p_plus = flat.view_as(param)
                flat2 = param.detach().clone().view(-1)
                flat2[idx] -= eps
                p_minus = flat2.view_as(param)
                if name == "x":
                    diff = (_single_loss(p_plus, a0, b0) - _single_loss(p_minus, a0, b0)) / (2 * eps)
                elif name == "a":
                    diff = (_single_loss(x0, p_plus, b0) - _single_loss(x0, p_minus, b0)) / (2 * eps)
                else:
                    diff = (_single_loss(x0, a0, p_plus) - _single_loss(x0, a0, p_minus)) / (2 * eps)
                num_grad.view(-1)[idx] = diff
        torch.testing.assert_close(grad, num_grad, atol=2e-3, rtol=2e-3)

    # Packed _FusedPackedLinearGroup finite-diff check.
    lora_meta = ((0, 5, 1.5, dropout_p, True), (5, 4, 0.75, dropout_p, True))

    def _packed_loss(x_t, a0_t, b0_t, a1_t, b1_t):
        torch.manual_seed(5678)
        out = fused_lora._FusedPackedLinearGroup.apply(
            x_t, packed_w, None, (5, 4), lora_meta, torch.float32, True, a0_t, b0_t, a1_t, b1_t
        )
        return (out * dy_packed).sum()

    xp = x0.clone().requires_grad_(True)
    a0p, b0p = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    a1p, b1p = a1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
    _packed_loss(xp, a0p, b0p, a1p, b1p).backward()
    for param, grad, slot in ((xp, xp.grad, 0), (a0p, a0p.grad, 1), (b0p, b0p.grad, 2), (a1p, a1p.grad, 3)):
        num_grad = torch.zeros_like(param)
        with torch.no_grad():
            base_args = [x0, a0, b0, a1, b1]
            for idx in range(param.numel()):
                args_p = list(base_args)
                args_m = list(base_args)
                fp = param.detach().clone().view(-1)
                fp[idx] += eps
                fm = param.detach().clone().view(-1)
                fm[idx] -= eps
                args_p[slot] = fp.view_as(param)
                args_m[slot] = fm.view_as(param)
                num_grad.view(-1)[idx] = (_packed_loss(*args_p) - _packed_loss(*args_m)) / (2 * eps)
        torch.testing.assert_close(grad, num_grad, atol=2e-3, rtol=2e-3)


def test_centered_rms_norm_residual_add_and_packed_lora_zero_memset_hot_path(monkeypatch):
    """Hot-path forward+backward of ``centered_rms_norm_residual_add`` and ``fused_packed_lora_linear`` (with non-empty
    inputs and all branch grads present) perform zero ``torch.zeros`` / ``torch.zeros_like`` allocations."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(35)

    res = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    x = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, dtype=torch.float32, requires_grad=False)
    owner = nn.Module()
    g = _MockLoraLinear(32, 24, rank=4, scaling=2.0, dropout_p=0.0, base_dtype=torch.float32, lora_dtype=torch.float32)
    u = _MockLoraLinear(32, 24, rank=4, scaling=2.0, dropout_p=0.0, base_dtype=torch.float32, lora_dtype=torch.float32)
    # Pre-pack once outside spy window.
    _ = try_fused_packed_lora_linear(owner, "_zm", (g, u), x.detach(), return_packed=True)

    zeros_calls: list[str] = []
    real_zeros = torch.zeros
    real_zeros_like = torch.zeros_like

    def spy_zeros(*args, **kwargs):
        zeros_calls.append("zeros")
        return real_zeros(*args, **kwargs)

    def spy_zeros_like(*args, **kwargs):
        zeros_calls.append("zeros_like")
        return real_zeros_like(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", spy_zeros)
    monkeypatch.setattr(torch, "zeros_like", spy_zeros_like)

    y_norm = centered_rms_norm_residual_add(res, x, w, 1e-6, add_in_weight_dtype=False)
    y_norm.sum().backward()
    gu = try_fused_packed_lora_linear(owner, "_zm", (g, u), x, return_packed=True)
    assert gu is not None
    gu.sum().backward()
    assert zeros_calls == []


def test_fused_lora_grad_beta0_alpha_scaling_nan_safe(monkeypatch):
    """``_mm_lora_grad`` and ``_bmm_lora_grad`` fold ``alpha=scaling`` into BLAS ``beta=0`` epilogues and never leak
    NaN/Inf from uninitialized output buffers across fp32, bf16, and mixed bf16->fp32 dtypes."""
    torch.manual_seed(36)
    real_empty = torch.empty

    def _nan_empty(*size, **kwargs):
        out = real_empty(*size, **kwargs)
        if out.is_floating_point():
            out.fill_(float("nan"))
        return out

    monkeypatch.setattr(torch, "empty", _nan_empty)

    for compute_dt, target_dt, atol, rtol in (
        (torch.float32, torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, torch.bfloat16, 2e-2, 2e-2),
        (torch.bfloat16, torch.float32, 2e-2, 2e-2),
    ):
        lhs = torch.randn(8, 12, dtype=compute_dt)
        rhs = torch.randn(12, 16, dtype=compute_dt)
        got = fused_lora._mm_lora_grad(lhs, rhs, 2.5, target_dt, compute_dt)
        ref = (lhs.float() @ rhs.float() * 2.5).to(target_dt)
        assert got.dtype == target_dt and torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

        b_lhs = torch.randn(3, 8, 12, dtype=compute_dt)
        b_rhs = torch.randn(3, 12, 16, dtype=compute_dt)
        b_got = fused_lora._bmm_lora_grad(b_lhs, b_rhs, 2.5, target_dt, compute_dt)
        b_ref = (torch.bmm(b_lhs.float(), b_rhs.float()) * 2.5).to(target_dt)
        assert b_got.dtype == target_dt and torch.isfinite(b_got).all()
        torch.testing.assert_close(b_got, b_ref, atol=atol, rtol=rtol)


def test_fused_lora_no_grad_fast_path_and_mixed_dropout_4branch_parity(monkeypatch):
    """No-grad calls bypass ``autograd.Function`` while preserving exact RNG/numerical parity, mixed dropout+nodrop
    packed groups match finite-diff gradients, and 4-branch all-LoRA packed groups (Spark QKV+Gate) match reference."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(37)

    # No-grad fast path matches eval output exactly and never invokes _FusedLoraLinear.apply.
    mod = _MockLoraLinear(
        16, 24, rank=4, scaling=2.0, dropout_p=0.1, base_dtype=torch.bfloat16, lora_dtype=torch.float32
    )
    mod.eval()
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    ref_eval = mod(x)
    with torch.no_grad():
        got_nograd = fused_lora_linear(mod, x)
    assert got_nograd.grad_fn is None
    torch.testing.assert_close(got_nograd, ref_eval, atol=2e-2, rtol=2e-2)

    # Forward->backward cast reuse: fp32 LoRA weights are cast to bf16 once in forward and saved directly in bf16
    # so backward never repeats fp32->bf16 weight casts.
    mod.train()
    saved_dtypes: list[tuple[tuple[int, ...], torch.dtype]] = []
    x_cast = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_dtypes.append((tuple(t.shape), t.dtype)), t)[1], lambda t: t
    ):
        y_cast = fused_lora_linear(mod, x_cast)
    assert ((4, 16), torch.bfloat16) in saved_dtypes
    assert ((24, 4), torch.bfloat16) in saved_dtypes
    assert ((4, 16), torch.float32) not in saved_dtypes
    assert ((24, 4), torch.float32) not in saved_dtypes
    y_cast.sum().backward()
    assert mod.lora_A["default"].weight.grad is not None and mod.lora_A["default"].weight.grad.dtype == torch.float32
    assert mod.lora_B["default"].weight.grad is not None and mod.lora_B["default"].weight.grad.dtype == torch.float32

    # 4-branch all-LoRA packed group with dropout=0.15 + scaling=2.0 (Spark QKV+Gate layout) under both checkpoint modes.
    owner_ref = nn.Module()
    owner_ref.q = _MockLoraLinear(
        16, 16, rank=4, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_ref.k = _MockLoraLinear(
        16, 8, rank=4, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_ref.v = _MockLoraLinear(
        16, 8, rank=4, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_ref.g = _MockLoraLinear(
        16, 16, rank=4, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    x_ref = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(2, 4, 48, dtype=torch.float32)

    torch.manual_seed(808)
    y_ref = fused_packed_lora_linear(
        owner_ref, "_p4", (owner_ref.q, owner_ref.k, owner_ref.v, owner_ref.g), x_ref, return_packed=True
    )
    (y_ref * dy).sum().backward()

    for use_reentrant in (False, True):
        owner_ck = copy.deepcopy(owner_ref)
        for p in owner_ck.parameters():
            p.grad = None
        x_ck = x_ref.detach().clone().requires_grad_(True)
        torch.manual_seed(808)
        y_ck = torch.utils.checkpoint.checkpoint(
            lambda inp: fused_packed_lora_linear(
                owner_ck, "_p4", (owner_ck.q, owner_ck.k, owner_ck.v, owner_ck.g), inp, return_packed=True
            ),
            x_ck,
            use_reentrant=use_reentrant,
        )
        (y_ck * dy).sum().backward()
        torch.testing.assert_close(y_ck, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x_ck.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        for name in ("q", "k", "v", "g"):
            torch.testing.assert_close(
                getattr(owner_ck, name).lora_A["default"].weight.grad,
                getattr(owner_ref, name).lora_A["default"].weight.grad,
                atol=1e-5,
                rtol=1e-5,
            )

    # Mixed dropout_p=0.0 + dropout_p=0.2 in one packed group: finite-diff check.
    m_nodrop = _MockLoraLinear(
        6, 5, rank=3, scaling=1.5, dropout_p=0.0, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    m_drop = _MockLoraLinear(
        6, 4, rank=3, scaling=0.75, dropout_p=0.2, base_dtype=torch.float32, lora_dtype=torch.float32
    )
    owner_mix = nn.Module()
    owner_mix.m0, owner_mix.m1 = m_nodrop, m_drop
    x0 = torch.randn(3, 6, dtype=torch.float32)
    x0[:, 0] = 0.0
    dy_mix = torch.randn(3, 9, dtype=torch.float32)
    # Pre-pack once outside gradcheck.
    _ = try_fused_packed_lora_linear(owner_mix, "_mix", (owner_mix.m0, owner_mix.m1), x0, return_packed=True)

    def _mix_loss(xt):
        torch.manual_seed(909)
        out = try_fused_packed_lora_linear(owner_mix, "_mix", (owner_mix.m0, owner_mix.m1), xt, return_packed=True)
        assert out is not None
        return (out * dy_mix).sum()

    xm = x0.clone().requires_grad_(True)
    _mix_loss(xm).backward()
    num_gx = torch.zeros_like(xm)
    eps = 1e-3
    with torch.no_grad():
        for idx in range(x0.numel()):
            fp, fm = x0.clone().view(-1), x0.clone().view(-1)
            fp[idx] += eps
            fm[idx] -= eps
            num_gx.view(-1)[idx] = (_mix_loss(fp.view_as(x0)) - _mix_loss(fm.view_as(x0))) / (2 * eps)
    torch.testing.assert_close(xm.grad, num_gx, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 1-bit dropout & masked_scale_add kernels")
@pytest.mark.parametrize(
    ("n_rows", "in_features", "rank", "n_branches", "dtype"),
    [
        (71, 137, 24, 1, torch.float32),
        (128, 1088, 64, 2, torch.float32),
        (256, 512, 32, 3, torch.bfloat16),
        (192, 256, 32, 4, torch.bfloat16),
        (128, 1088, 64, 2, torch.bfloat16),
    ],
    ids=["tail_1b_fp32", "aligned_2b_fp32", "qkv_3b_r32_bf16", "spark_4b_r32_bf16", "mlp_2b_r64_bf16"],
)
def test_cuda_1bit_dropout_and_masked_scale_add_exact_parity_and_adjoint(
    monkeypatch, n_rows, in_features, rank, n_branches, dtype
):
    """On CUDA, Wave 2D 1-bit pure-bandwidth dropout + cuBLAS batched GEMMs + 1-bit ``masked_scale_add`` never call
    ``torch._fused_dropout`` / ``torch._masked_scale`` on ``p in [1e-3, 0.999]``, match bit-identical masks across
    fwd/dW_A/dX (including genuine zeros), match no-mask Pass 1 outputs, and pass opt-in fused 1-bit dX parity."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    device = torch.device("cuda")
    torch.manual_seed(40)

    def _forbid(*_a, **_k):
        raise AssertionError("1-bit pure-bandwidth Triton path must not invoke torch._fused_dropout / _masked_scale")

    monkeypatch.setattr(torch, "_fused_dropout", _forbid)
    monkeypatch.setattr(torch, "_masked_scale", _forbid)

    x_2d = torch.randn(n_rows, in_features, device=device, dtype=dtype)
    x_2d[:, 0] = 0.0  # genuine zeros must keep exact gradients when bitmask bit is 1
    seeds = [101 + 17 * i for i in range(n_branches)]
    drop_ps = [0.25] * n_branches
    scalings = [1.5 + 0.25 * i for i in range(n_branches)]
    eff_scales = [sc / (1.0 - p) for sc, p in zip(scalings, drop_ps, strict=True)]
    a_list = [torch.randn(rank, in_features, device=device, dtype=dtype) * 0.1 for _ in range(n_branches)]
    dh_list = [torch.randn(n_rows, rank, device=device, dtype=dtype) * 0.1 for _ in range(n_branches)]

    # Pass-1 (need_mask=False) and Pass-2 (need_mask=True) with identical seeds produce bit-exact x_drop_batched.
    x_drop_nomask, bm_none = fused_lora._triton_multi_branch_dropout_fwd(x_2d, drop_ps, need_mask=False, seeds=seeds)
    assert bm_none is None
    x_drop_b, bm_b = fused_lora._triton_multi_branch_dropout_fwd(x_2d, drop_ps, need_mask=True, seeds=seeds)
    assert bm_b is not None
    assert torch.equal(x_drop_nomask, x_drop_b)

    # Forward LoRA-A + backward dW_A + backward dX_lora via cuBLAS + 1-bit masked_scale_add.
    a_b = torch.stack(a_list, dim=0)
    dh_b = torch.stack(dh_list, dim=0)
    h_b = torch.bmm(x_drop_b, a_b.transpose(1, 2))
    da_list = [
        fused_lora._mm_lora_grad(dh_list[b].t(), x_drop_b[b], scalings[b], dtype, dtype) for b in range(n_branches)
    ]
    dx_lora_b = torch.bmm(dh_b, a_b)
    dx_base = torch.randn_like(x_2d)
    dx_tot = dx_base.clone()
    fused_lora._triton_multi_branch_masked_scale_add_1bit(dx_tot, dx_lora_b, bm_b, eff_scales)
    dx_lora = dx_tot.float() - dx_base.float()

    # Adjoint identity #1: <dX_lora, x_2d> == sum_b scaling_b * <dH_b, h_b>.
    lhs_x = (dx_lora * x_2d.float()).sum()
    rhs_x = sum(sc * (dh_list[b].float() * h_b[b].float()).sum() for b, sc in enumerate(scalings))
    atol, rtol = (1e-3, 1e-4) if dtype == torch.float32 else (5e-1, 3e-2)
    torch.testing.assert_close(lhs_x, rhs_x, atol=atol, rtol=rtol)

    # Adjoint identity #2: <dW_A_b, A_b> == scaling_b * <dH_b, h_b>.
    for b in range(n_branches):
        lhs_a = (da_list[b].float() * a_list[b].float()).sum()
        rhs_a = scalings[b] * (dh_list[b].float() * h_b[b].float()).sum()
        torch.testing.assert_close(lhs_a, rhs_a, atol=atol, rtol=rtol)

    # Adjoint identity #3 with a fresh random direction v (verifies genuine zeros at x[:, 0] == 0 share bitmask!).
    v = torch.randn_like(x_2d)
    v_drop_b, _ = fused_lora._triton_multi_branch_dropout_fwd(v, drop_ps, need_mask=False, seeds=seeds)
    hv_b = torch.bmm(v_drop_b, a_b.transpose(1, 2))
    lhs_v = (dx_lora * v.float()).sum()
    rhs_v = sum(sc * (dh_list[b].float() * hv_b[b].float()).sum() for b, sc in enumerate(scalings))
    torch.testing.assert_close(lhs_v, rhs_v, atol=atol, rtol=rtol)

    # Verify u8 masked_scale_add kernel against unpacked 1-bit mask reference.
    numel = n_rows * in_features
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    u8_mask = ((bm_b.unsqueeze(-1) >> shifts) & 1).reshape(n_branches, -1)[:, :numel].contiguous()
    dx_u8 = dx_base.clone()
    fused_lora._triton_multi_branch_masked_scale_add_u8(dx_u8, dx_lora_b, u8_mask, eff_scales)
    torch.testing.assert_close(
        dx_u8, dx_tot, atol=1e-5 if dtype == torch.float32 else 1e-2, rtol=1e-5 if dtype == torch.float32 else 1e-2
    )

    # Verify opt-in zero-Philox fused 1-bit dX kernel on K % 8 == 0 shapes.
    if in_features % 8 == 0:
        dx_fused = dx_base.clone()
        fused_lora._triton_fused_1bit_lora_dx_add_group(dx_fused, dh_list, a_list, bm_b, eff_scales)
        torch.testing.assert_close(
            dx_fused,
            dx_tot,
            atol=2e-3 if dtype == torch.float32 else 3e-2,
            rtol=2e-3 if dtype == torch.float32 else 3e-2,
        )

    # End-to-end autograd + warm_fused_lora_kernels + both checkpoint modes smoke on CUDA.
    warm_fused_lora_kernels(device, dtype, ranks=(rank,), branch_counts=(n_branches,))
    owner = nn.Module()
    mods = tuple(
        _MockLoraLinear(
            in_features, 32, rank=rank, scaling=2.0, dropout_p=0.05, base_dtype=dtype, lora_dtype=dtype
        ).to(device)
        for _ in range(max(2, n_branches))
    )
    x_in = torch.randn(1, n_rows, in_features, device=device, dtype=dtype, requires_grad=True)
    y_packed = try_fused_packed_lora_linear(owner, "_cuda_pack", mods, x_in, return_packed=True)
    assert y_packed is not None
    y_packed.sum().backward()
    assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
    for m in mods:
        assert m.lora_A["default"].weight.grad is not None and torch.isfinite(m.lora_A["default"].weight.grad).all()
        assert m.lora_B["default"].weight.grad is not None and torch.isfinite(m.lora_B["default"].weight.grad).all()


# --- Softcap Linear CE v2 (Headroom Chunking, Valid-Row Compaction, Zero-Fill-Free d_w) ------------------------------


def test_choose_chunk_size_headroom_policy():
    gib = 1024 * 1024 * 1024
    # Generous VRAM headroom selects C=4096 when 4096 * V * 2 <= 2.2 GiB.
    assert choose_chunk_size(8192, 202_048, elem_bytes=2, available_bytes=20 * gib) == 4096
    assert choose_chunk_size(8192, 262_144, elem_bytes=2, available_bytes=20 * gib) == 4096
    # fp32 logits (4 B/slot): 4096 * 202k * 4 = 3.08 GiB > 2.2 GiB, so selects C=2048.
    assert choose_chunk_size(8192, 202_048, elem_bytes=4, available_bytes=20 * gib) == 2048
    # Tight VRAM (Spark EP8 regime: ~2-3 GiB free) stays on safe 1024/2048 chunks.
    assert choose_chunk_size(4096, 262_144, needs_w_grad=True, elem_bytes=2, available_bytes=3 * gib) == 2048
    assert choose_chunk_size(4096, 262_144, needs_w_grad=False, elem_bytes=2, available_bytes=2 * gib) == 1024
    # Very tight VRAM (<1 GiB free) scales down to 512 instead of OOMing.
    assert choose_chunk_size(4096, 262_144, needs_w_grad=True, elem_bytes=2, available_bytes=800 * 1024 * 1024) == 512


@pytest.mark.parametrize(
    "mask_mode", ["none", "partial_unaligned", "all_masked"], ids=["0pct", "40pct_unaligned", "100pct"]
)
@pytest.mark.parametrize("chunk_size", [64, 8], ids=["single_chunk", "multi_chunk"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_w", "frozen_w"])
def test_softcap_linear_cross_entropy_valid_row_compaction_parity(mask_mode, chunk_size, dtype, train_weight):
    torch.manual_seed(23)
    batch, seq_len, hidden_dim, vocab_size = 2, 15, 32, 97  # 30 total rows
    h_ref = torch.randn(batch, seq_len, hidden_dim, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(vocab_size, hidden_dim, dtype=dtype) * 0.2).detach().requires_grad_(train_weight)
    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_weight)

    shift_labels = torch.randint(0, vocab_size, (batch, seq_len))
    if mask_mode == "partial_unaligned":
        # Mask 13 of 30 rows -> 17 valid rows (not divisible by 8 -> exercises +7 Tensor Core alignment padding).
        flat = shift_labels.reshape(-1)
        flat[[0, 2, 5, 7, 9, 11, 13, 14, 18, 21, 24, 27, 29]] = LABEL_IGNORE_INDEX
    elif mask_mode == "all_masked":
        shift_labels.fill_(LABEL_IGNORE_INDEX)

    valid_idx = resolve_valid_label_indices(shift_labels)
    if mask_mode == "none":
        assert valid_idx is None
    elif mask_mode == "all_masked":
        assert valid_idx is not None and valid_idx.numel() == 0
    else:
        assert valid_idx is not None and valid_idx.numel() == 17

    loss_ref, acc_ref = _softcap_ce_ref(
        h_ref, w_ref, shift_labels, logit_scale=0.196, softcap=20.0, num_items_in_batch=None
    )
    loss_got, acc_got = fused_softcap_linear_cross_entropy(
        h_got,
        w_got,
        shift_labels,
        logit_scale=0.196,
        softcap=20.0,
        chunk_size=chunk_size,
        valid_idx=valid_idx,
    )

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(loss_got, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(acc_got, acc_ref, atol=1e-6, rtol=1e-6)

    loss_ref.backward()
    loss_got.backward()
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=atol, rtol=rtol)
    if mask_mode != "none":
        ignored = (shift_labels == LABEL_IGNORE_INDEX).unsqueeze(-1).expand_as(h_got.grad)
        assert torch.equal(h_got.grad[ignored], torch.zeros_like(h_got.grad[ignored]))
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None


def test_softcap_linear_cross_entropy_skips_zero_fill_and_single_chunk_fp32_buffer(monkeypatch):
    """Multi-chunk trainable head allocates ``d_w_fp32`` with ``torch.empty`` (never ``torch.zeros``), and
    single-chunk trainable head skips ``d_w_fp32`` allocation altogether when ``weight.dtype == compute_dtype``."""
    torch.manual_seed(24)
    vocab_size, hidden_dim = 64, 16
    labels = torch.randint(0, vocab_size, (2, 6))

    zeros_shapes: list[tuple[int, ...]] = []
    empty_fp32_shapes: list[tuple[int, ...]] = []
    real_zeros = torch.zeros
    real_empty = torch.empty

    def spy_zeros(*args, **kwargs):
        out = real_zeros(*args, **kwargs)
        zeros_shapes.append(tuple(out.shape))
        return out

    def spy_empty(*args, **kwargs):
        out = real_empty(*args, **kwargs)
        if out.dtype == torch.float32:
            empty_fp32_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch, "zeros", spy_zeros)
    monkeypatch.setattr(torch, "empty", spy_empty)

    # Single-chunk bf16 trainable head: neither zeros nor empty (V, H) fp32 buffer is allocated.
    h1 = torch.randn(2, 6, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    loss1, _ = fused_softcap_linear_cross_entropy(h1, w1, labels, logit_scale=0.196, softcap=20.0, chunk_size=32)
    loss1.backward()
    assert (vocab_size, hidden_dim) not in zeros_shapes
    assert (vocab_size, hidden_dim) not in empty_fp32_shapes
    assert w1.grad is not None

    # Multi-chunk bf16 trainable head: allocates (V, H) fp32 via empty, never via zeros.
    zeros_shapes.clear()
    empty_fp32_shapes.clear()
    h2 = torch.randn(2, 6, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    loss2, _ = fused_softcap_linear_cross_entropy(h2, w2, labels, logit_scale=0.196, softcap=20.0, chunk_size=4)
    loss2.backward()
    assert (vocab_size, hidden_dim) not in zeros_shapes
    assert (vocab_size, hidden_dim) in empty_fp32_shapes
    assert w2.grad is not None


# --- Zero-Copy QK-Norm + Scale + Optional RoPE -----------------------------------------------------------------------


def _qk_norm_scale_rope_ref(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2)
    q = (q.float() * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(q)
    q = (q.float() * qk_scale).type_as(q)
    k = (k.float() * torch.rsqrt(k.float().pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(k)
    if cos is not None and sin is not None:
        q = (q * cos.unsqueeze(1)) + (_rotate_half_ref(q) * sin.unsqueeze(1))
        k = (k * cos.unsqueeze(1)) + (_rotate_half_ref(k) * sin.unsqueeze(1))
    return q, k


@pytest.mark.parametrize("has_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("cos_batch", [1, 3], ids=["b1", "b3"])
@pytest.mark.parametrize("head_dim", [64, 128], ids=["d64", "d128"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_qk_norm_scale_rope_forward_and_backward_match_reference(has_rope, cos_batch, head_dim, dtype):
    torch.manual_seed(25)
    batch, seq_len, num_q_heads, num_kv_heads = 3, 9, 8, 2
    q_ref = torch.randn(batch, seq_len, num_q_heads, head_dim, dtype=dtype, requires_grad=True)
    k_ref = torch.randn(batch, seq_len, num_kv_heads, head_dim, dtype=dtype, requires_grad=True)
    q_got = q_ref.detach().clone().requires_grad_(True)
    k_got = k_ref.detach().clone().requires_grad_(True)

    if has_rope:
        angles = torch.randn(cos_batch, seq_len, head_dim // 2)
        emb = torch.cat((angles, angles), dim=-1)
        cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    else:
        cos = sin = None

    qk_scale, eps = 1.414, 1e-6
    qo_ref, ko_ref = _qk_norm_scale_rope_ref(q_ref, k_ref, cos, sin, qk_scale, eps)
    qo_got, ko_got = fused_qk_norm_scale_rope(q_got, k_got, cos, sin, qk_scale, eps)
    assert qo_got.shape == (batch, num_q_heads, seq_len, head_dim)
    assert ko_got.shape == (batch, num_kv_heads, seq_len, head_dim)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(qo_got, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko_got, ko_ref, atol=atol, rtol=rtol)

    dq_up = torch.randn_like(qo_ref)
    dk_up = torch.randn_like(ko_ref)
    (qo_ref * dq_up).sum().add((ko_ref * dk_up).sum()).backward()
    (qo_got * dq_up).sum().add((ko_got * dk_up).sum()).backward()
    torch.testing.assert_close(q_got.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_got.grad, k_ref.grad, atol=atol, rtol=rtol)


# --- Spark Fused o_norm + Sigmoid Mul --------------------------------------------------------------------------------


@pytest.mark.parametrize("strided_4d", [False, True], ids=["contiguous", "strided_4d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_rms_norm_sigmoid_mul_forward_and_backward_match_reference(strided_4d, dtype):
    torch.manual_seed(26)
    batch, seq_len, num_heads, head_dim = 2, 9, 8, 64
    if strided_4d:
        base_ref = torch.randn(batch, num_heads, seq_len, head_dim, dtype=dtype, requires_grad=True)
        base_got = base_ref.detach().clone().requires_grad_(True)
        attn_ref, attn_got = base_ref.transpose(1, 2), base_got.transpose(1, 2)
    else:
        base_ref = torch.randn(batch, seq_len, num_heads, head_dim, dtype=dtype, requires_grad=True)
        base_got = base_ref.detach().clone().requires_grad_(True)
        attn_ref, attn_got = base_ref, base_got

    gate_ref = torch.randn(batch, seq_len, num_heads * head_dim, dtype=dtype, requires_grad=True)
    gate_got = gate_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(gate_ref)
    eps = 1e-6

    a_norm_ref = (attn_ref.float() * torch.rsqrt(attn_ref.float().pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(
        attn_ref
    )
    y_ref = a_norm_ref.reshape(batch, seq_len, -1).contiguous() * torch.sigmoid(gate_ref)
    y_got = fused_rms_norm_sigmoid_mul(attn_got, gate_got, eps)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_got, y_ref, atol=atol, rtol=rtol)

    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    torch.testing.assert_close(base_got.grad, base_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gate_got.grad, gate_ref.grad, atol=atol, rtol=rtol)


# --- Glimmer 2-Output Centered Norm + Residual Add + Pre-FFN Norm ----------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("train_weight", [True, False], ids=["trainable_w", "frozen_w"])
@pytest.mark.parametrize("grad_mode", ["both", "ffn_only", "mid_only"])
def test_centered_rms_norm_residual_add_and_norm_forward_and_backward_match_reference(dtype, train_weight, grad_mode):
    torch.manual_seed(27)
    res_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    x_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    w1_ref = (torch.randn(48, dtype=dtype) * 0.2).detach().requires_grad_(train_weight)
    w2_ref = (torch.randn(48, dtype=dtype) * 0.2).detach().requires_grad_(train_weight)

    res_got = res_ref.detach().clone().requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w1_got = w1_ref.detach().clone().requires_grad_(train_weight)
    w2_got = w2_ref.detach().clone().requires_grad_(train_weight)

    mid_ref = res_ref + _centered_rms_norm_ref(x_ref, w1_ref, 1e-5, add_in_weight_dtype=False)
    ffn_ref = _centered_rms_norm_ref(mid_ref, w2_ref, 1e-6, add_in_weight_dtype=False)
    mid_got, ffn_got = centered_rms_norm_residual_add_and_norm(
        res_got, x_got, w1_got, 1e-5, w2_got, 1e-6, add_in_weight_dtype=False
    )
    assert torch.equal(mid_got, mid_ref)
    assert torch.equal(ffn_got, ffn_ref)

    d_mid = torch.randn_like(mid_ref)
    d_ffn = torch.randn_like(ffn_ref)
    if grad_mode == "both":
        loss_ref = (mid_ref * d_mid).sum() + (ffn_ref * d_ffn).sum()
        loss_got = (mid_got * d_mid).sum() + (ffn_got * d_ffn).sum()
    elif grad_mode == "ffn_only":
        loss_ref = (ffn_ref * d_ffn).sum()
        loss_got = (ffn_got * d_ffn).sum()
    else:
        loss_ref = (mid_ref * d_mid).sum()
        loss_got = (mid_got * d_mid).sum()
    loss_ref.backward()
    loss_got.backward()

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(res_got.grad, res_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w1_got.grad, w1_ref.grad, atol=atol, rtol=rtol)
        if grad_mode == "mid_only":
            assert torch.equal(w2_got.grad, torch.zeros_like(w2_got))
        else:
            torch.testing.assert_close(w2_got.grad, w2_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w1_got.grad is None and w2_got.grad is None


# --- Spark 3-in-1 & 2-in-1 Decoder Layer Norm + Residual Gate Mega-Fusions -------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16], ids=["gate_fp32", "gate_bf16"])
@pytest.mark.parametrize("train_params", [True, False], ids=["trainable", "frozen_lora"])
def test_spark_rms_norm_residual_gate_and_centered_norm_parity(dtype, gate_dtype, train_params):
    torch.manual_seed(28)
    res_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    x_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    gate_vals = torch.cat([torch.randn(16) * 2.0, torch.full((16,), 20.0), torch.full((16,), -20.0)]).to(gate_dtype)
    gate_ref = gate_vals.clone().detach().requires_grad_(train_params)
    w2_ref = (torch.randn(48, dtype=dtype) * 0.2).detach().requires_grad_(train_params)

    res_got = res_ref.detach().clone().requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    gate_got = gate_ref.detach().clone().requires_grad_(train_params)
    w2_got = w2_ref.detach().clone().requires_grad_(train_params)

    post_eps, temp, gate_eps, pre_eps = 1e-5, 1.5, 1e-3, 1e-6
    normed_ref = (x_ref.float() * torch.rsqrt(x_ref.float().pow(2).mean(dim=-1, keepdim=True) + post_eps)).type_as(
        x_ref
    )
    mid_ref = _residual_gate_ref(res_ref, normed_ref, gate_ref, temp, gate_eps)
    ffn_ref = _centered_rms_norm_ref(mid_ref, w2_ref, pre_eps, add_in_weight_dtype=True)

    saved: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(tuple(t.shape)), t)[1], lambda t: t):
        mid_got, ffn_got = rms_norm_residual_gate_and_centered_norm(
            res_got, x_got, gate_got, w2_got, post_eps, temp, gate_eps, pre_eps
        )
    assert torch.equal(mid_got, mid_ref)
    assert torch.equal(ffn_got, ffn_ref)
    if not train_params:
        # Frozen gate must NOT pin res_2d (only x_2d and mid_2d have shape (14, 48)).
        assert saved.count((14, 48)) == 2

    d_mid = torch.randn_like(mid_ref)
    d_ffn = torch.randn_like(ffn_ref)
    ((mid_ref * d_mid).sum() + (ffn_ref * d_ffn).sum()).backward()
    ((mid_got * d_mid).sum() + (ffn_got * d_ffn).sum()).backward()

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 and gate_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(res_got.grad, res_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_params:
        torch.testing.assert_close(gate_got.grad, gate_ref.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(w2_got.grad, w2_ref.grad, atol=atol, rtol=rtol)
    else:
        assert gate_got.grad is None and w2_got.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16], ids=["gate_fp32", "gate_bf16"])
@pytest.mark.parametrize("train_params", [True, False], ids=["trainable", "frozen_lora"])
def test_spark_input_scaled_rms_norm_residual_gate_parity(dtype, gate_dtype, train_params):
    torch.manual_seed(29)
    res_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    x_ref = torch.randn(2, 7, 48, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(48, dtype=dtype) * 0.25).detach().requires_grad_(train_params)
    gate_vals = torch.cat([torch.randn(16) * 2.0, torch.full((16,), 20.0), torch.full((16,), -20.0)]).to(gate_dtype)
    gate_ref = gate_vals.clone().detach().requires_grad_(train_params)

    res_got = res_ref.detach().clone().requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_params)
    gate_got = gate_ref.detach().clone().requires_grad_(train_params)

    norm_eps, temp, gate_eps = 1e-5, 1.5, 1e-3
    normed_ref = _input_scaled_rms_norm_ref(x_ref, w_ref, norm_eps)
    out_ref = _residual_gate_ref(res_ref, normed_ref, gate_ref, temp, gate_eps)

    saved: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(tuple(t.shape)), t)[1], lambda t: t):
        out_got = input_scaled_rms_norm_residual_gate(res_got, x_got, w_got, gate_got, norm_eps, temp, gate_eps)
    assert torch.equal(out_got, out_ref)
    if not train_params:
        # Frozen gate must NOT pin res_2d (only x_2d has shape (14, 48)).
        assert saved.count((14, 48)) == 1

    dy = torch.randn_like(out_ref)
    (out_ref * dy).sum().backward()
    (out_got * dy).sum().backward()

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 and gate_dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(res_got.grad, res_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    if train_params:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(gate_got.grad, gate_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None and gate_got.grad is None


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


def test_triton_apply_bitmask_scale_matches_dropout_fwd_bit_exact_cuda():
    """On CUDA, zero-Philox ``_triton_apply_bitmask_scale`` reconstructs ``_triton_multi_branch_dropout_fwd``
    bit-for-bit across 1..4 branches, aligned/odd tails, and uniform/heterogeneous dropout probabilities."""
    if not torch.cuda.is_available() or fused_lora.triton is None:
        pytest.skip("CUDA + Triton required")
    device = torch.device("cuda")
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for n_b in (1, 2, 3, 4):
            for shape in ((7, 19), (16, 64), (32, 130)):
                for ps in ([0.05] * n_b, [0.05 + 0.04 * k for k in range(n_b)]):
                    torch.manual_seed(200 + n_b)
                    x = torch.randn(*shape, device=device, dtype=dtype)
                    x_drop_b, bm_b = fused_lora._triton_multi_branch_dropout_fwd(x, ps, need_mask=True)
                    assert bm_b is not None
                    replayed = fused_lora._triton_apply_bitmask_scale(x, bm_b, tuple(ps))
                    assert torch.equal(replayed, x_drop_b)


def test_softcap_available_cuda_bytes_caches_mem_get_info(monkeypatch):
    """``_available_cuda_bytes`` queries ``mem_get_info`` once when headroom is ample and refreshes when tight."""
    sce = softcap_cross_entropy

    monkeypatch.setattr(sce, "_cuda_mem_baseline", {})
    calls = 0
    state = {"alloc": 100 * 1024**3, "res": 102 * 1024**3, "total": 140 * 1024**3, "non_torch": 1 * 1024**3}

    def _fake_mem_get_info(device=None):
        nonlocal calls
        calls += 1
        free = state["total"] - state["res"] - state["non_torch"]
        return (free, state["total"])

    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: state["alloc"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: state["res"])

    dev = torch.device("cuda:0")
    avail1 = sce._available_cuda_bytes(dev)
    assert calls == 1
    assert avail1 == 39 * 1024**3

    # Repeated calls with ample headroom MUST NOT touch cudaMemGetInfo again.
    state["alloc"] = 115 * 1024**3
    avail2 = sce._available_cuda_bytes(dev)
    assert calls == 1
    assert avail2 == 24 * 1024**3

    # Tight headroom (<6.2 GiB) triggers a fresh driver check.
    state["alloc"] = 136 * 1024**3
    state["res"] = 137 * 1024**3
    avail3 = sce._available_cuda_bytes(dev)
    assert calls == 2
    assert avail3 == 3 * 1024**3


def test_packed_lora_zero_stack_partial_needs_a_and_no_dx(monkeypatch):
    """Exercises zero-stack ``a_b`` / ``dh_b`` backward across partial ``needs_a`` and ``needs_x=False``."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    for needs_x in (True, False):
        for freeze_second_a in (False, True):
            torch.manual_seed(42)
            owner = nn.Module()
            m0 = _MockLoraLinear(
                24, 32, rank=8, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
            )
            m1 = _MockLoraLinear(
                24, 32, rank=8, scaling=2.0, dropout_p=0.15, base_dtype=torch.float32, lora_dtype=torch.float32
            )
            if freeze_second_a:
                m1.lora_A["default"].weight.requires_grad_(False)
            ref0, ref1 = copy.deepcopy(m0), copy.deepcopy(m1)

            x = torch.randn(2, 5, 24, dtype=torch.float32, requires_grad=needs_x)
            x_ref = x.detach().clone().requires_grad_(needs_x)
            dy = torch.randn(2, 5, 64, dtype=torch.float32)

            torch.manual_seed(777)
            y_got = try_fused_packed_lora_linear(owner, "_p", (m0, m1), x, return_packed=True)
            assert y_got is not None
            (y_got * dy).sum().backward()

            torch.manual_seed(777)
            y0 = fused_lora_linear(ref0, x_ref)
            y1 = fused_lora_linear(ref1, x_ref)
            y_ref = torch.cat([y0, y1], dim=-1)
            (y_ref * dy).sum().backward()

            torch.testing.assert_close(y_got, y_ref, atol=1e-5, rtol=1e-5)
            if needs_x:
                torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                m0.lora_A["default"].weight.grad, ref0.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                m0.lora_B["default"].weight.grad, ref0.lora_B["default"].weight.grad, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                m1.lora_B["default"].weight.grad, ref1.lora_B["default"].weight.grad, atol=1e-5, rtol=1e-5
            )
            if freeze_second_a:
                assert m1.lora_A["default"].weight.grad is None
            else:
                torch.testing.assert_close(
                    m1.lora_A["default"].weight.grad, ref1.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
                )


def test_lora_graph_seed_context_and_zero_drop_guards(monkeypatch):
    """GPU-scalar Philox seed context yields distinct branch salts per call and restores thread-local state on exit;
    ``HALO_LORA_ZERO_DROP`` env switches and shape/rank/dtype eligibility guards behave deterministically."""
    fl = fused_lora
    seed_t = torch.ones((), dtype=torch.int64)
    assert fl._next_graph_seed_and_salts(2, torch.device("cpu")) == (None, None)
    with fl.lora_graph_seed_context(seed_t, base_salt=123):
        g1, s1 = fl._next_graph_seed_and_salts(3, torch.device("cpu"))
        g2, s2 = fl._next_graph_seed_and_salts(3, torch.device("cpu"))
        assert g1 is seed_t and g2 is seed_t
        assert s1 is not None and s2 is not None
        assert len(set(s1 + s2)) == 6
        # Mismatched device returns None without corrupting salt state.
        assert fl._next_graph_seed_and_salts(1, torch.device("meta")) == (None, None)
    assert fl._next_graph_seed_and_salts(2, torch.device("cpu")) == (None, None)

    x_cpu = torch.zeros((16, 64), dtype=torch.bfloat16)
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)
    assert fl._lora_zero_drop_env_mode() == "0"
    assert fl._select_lora_dropout_strategy(x_cpu, 64, 3) == (False, False)
    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "0")
    assert fl._select_lora_dropout_strategy(x_cpu, 64, 3) == (False, False)
    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "1")
    assert fl._select_lora_dropout_strategy(x_cpu, 64, 3) == (True, True)
    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "dx_only")
    assert fl._select_lora_dropout_strategy(x_cpu, 64, 3) == (False, True)
    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "auto")
    assert fl._select_lora_dropout_strategy(x_cpu, 64, 3) == (False, False)
    assert fl._pad_rank_tc(8) == 16 and fl._pad_rank_tc(16) == 16 and fl._pad_rank_tc(48) == 64


def test_zero_drop_fused_philox_lora_kernels_match_reference_on_cuda():
    """Verify bit-identical 1-bit masks and BF16-accurate ``(h, dA, dX)`` parity for ``_fused_philox_lora_a_fwd``,
    ``_fused_1bit_lora_da_bwd``, and ``_fused_1bit_lora_dx_add_group`` (both host-seed and GPU-seed paths)."""
    fl = fused_lora
    if not torch.cuda.is_available() or fl.triton is None:
        pytest.skip("CUDA + Triton required for GPU zero-HBM-drop fused Philox LoRA parity test.")

    device = torch.device("cuda")
    torch.manual_seed(17)
    for n_rows, in_features, rank, n_b in ((64, 128, 16, 1), (96, 192, 64, 3), (32, 128, 32, 2)):
        x = torch.randn((n_rows, in_features), device=device, dtype=torch.bfloat16)
        a_b = torch.randn((n_b, rank, in_features), device=device, dtype=torch.bfloat16) * 0.05
        dh_b = torch.randn((n_b, n_rows, rank), device=device, dtype=torch.bfloat16) * 0.05
        dx_init = torch.randn((n_rows, in_features), device=device, dtype=torch.bfloat16)
        ps = [0.05] * n_b
        scales = [2.0] * n_b
        effs = [s / (1.0 - p) for s, p in zip(scales, ps, strict=True)]
        seeds = [101 + 37 * i for i in range(n_b)]

        # 1. Bit-identical 1-bit masks between 1D dropout kernel and 2D fused Philox LoRA-A kernel.
        xd_ref, bm_ref = fl._triton_multi_branch_dropout_fwd(x, ps, need_mask=True, seeds=seeds)
        h_got, bm_got = fl._triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True, seeds=seeds)
        assert bm_ref is not None and bm_got is not None
        assert torch.equal(bm_got, bm_ref), f"bitmask mismatch for {(n_rows, in_features, rank, n_b)}"

        # 2. Exact FP64 reference match for h, dA, and dX.
        h_ref = torch.bmm(xd_ref.float(), a_b.float().transpose(1, 2)).to(torch.bfloat16)
        torch.testing.assert_close(h_got, h_ref, atol=2e-2, rtol=2e-2)

        da_got = fl._triton_fused_1bit_lora_da_bwd(x, dh_b, bm_got, effs, torch.bfloat16)
        da_ref = (torch.bmm(dh_b.float().transpose(1, 2), xd_ref.float()) * 2.0).to(torch.bfloat16)
        torch.testing.assert_close(da_got, da_ref, atol=2e-2, rtol=2e-2)

        dx_got = dx_init.clone()
        fl._triton_fused_1bit_lora_dx_add_group(dx_got, dh_b, a_b, bm_got, effs)
        dx_ref = dx_init.clone()
        dxl_ref = torch.bmm(dh_b, a_b)
        fl._triton_multi_branch_masked_scale_add_1bit(dx_ref, dxl_ref, bm_ref, effs)
        torch.testing.assert_close(dx_got, dx_ref, atol=2e-2, rtol=2e-2)

        # 3. GPU-scalar seed produces distinct masks as seed increments on GPU.
        gpu_seed = torch.tensor(1, device=device, dtype=torch.int64)
        _, bm_s1 = fl._triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True, gpu_seed=gpu_seed)
        gpu_seed.add_(1)
        _, bm_s2 = fl._triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True, gpu_seed=gpu_seed)
        assert bm_s1 is not None and bm_s2 is not None and not torch.equal(bm_s1, bm_s2)


def test_sparse_complement_lora_geom_skip_and_algebra_exact_parity():
    """Geometric-Skip mask matches exact Bernoulli(p) drop statistics across odd/aligned widths, and the
    Sparse-Complement algebraic identity matches direct masked autograd (forward, dX, dA, dB) plus float64
    finite-difference ``gradcheck``."""
    fl = fused_lora

    # 1. Geometric-Skip distribution, determinism, and edge shapes (K=1, 7, 17, 64, 1024).
    for p in (0.05, 0.15):
        m_a = fl._sc_lora_geom_drop_mask_cpu(128, 1024, p, seed=42)
        m_b = fl._sc_lora_geom_drop_mask_cpu(128, 1024, p, seed=42)
        m_c = fl._sc_lora_geom_drop_mask_cpu(128, 1024, p, seed=43)
        assert torch.equal(m_a, m_b)
        assert not torch.equal(m_a, m_c)
        emp_p = float(m_a.float().mean().item())
        std_err = (p * (1.0 - p) / m_a.numel()) ** 0.5
        assert abs(emp_p - p) < 4.5 * std_err, f"drop rate {emp_p:.5f} drifted from p={p}"
    assert not fl._sc_lora_geom_drop_mask_cpu(8, 32, 0.0, seed=1).any()
    for k_edge in (1, 7, 17, 64):
        m_edge = fl._sc_lora_geom_drop_mask_cpu(5, k_edge, 0.15, seed=99 + k_edge)
        assert m_edge.shape == (5, k_edge) and m_edge.dtype == torch.bool

    # 2. Exact forward + backward (dX, dA, dB) parity vs direct masked autograd across B=1,2,3 and fp32/bf16.
    torch.manual_seed(71)
    for n_b in (1, 2, 3):
        for p in (0.05, 0.15):
            for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 4e-2, 4e-2)):
                n_rows, in_f, out_f, rank = 24, 64, 32, 8
                x = torch.randn((n_rows, in_f), dtype=dtype)
                x[:, 0] = 0.0  # genuine zeros must keep exact nonzero gradients where keep=1
                base_ws = [torch.randn((out_f, in_f), dtype=dtype) * 0.1 for _ in range(n_b)]
                a_list = [torch.randn((rank, in_f), dtype=dtype) * 0.1 for _ in range(n_b)]
                b_list = [torch.randn((out_f, rank), dtype=dtype) * 0.1 for _ in range(n_b)]
                dy_list = [torch.randn((n_rows, out_f), dtype=dtype) * 0.1 for _ in range(n_b)]
                scalings = [1.5 + 0.25 * j for j in range(n_b)]
                drop_ps = [p] * n_b
                masks_bar = [fl._sc_lora_geom_drop_mask_cpu(n_rows, in_f, p, seed=300 + 19 * j) for j in range(n_b)]

                out_sc, dx_sc, da_sc, db_sc = fl._sc_lora_algebra_ref(
                    x,
                    a_list,
                    b_list,
                    dy_list,
                    base_ws[0] if n_b == 1 else torch.stack(base_ws, dim=0),
                    scalings,
                    drop_ps,
                    masks_bar,
                )

                # Direct masked reference via PyTorch autograd in FP32.
                x_ref = x.float().detach().clone().requires_grad_(True)
                a_refs = [a.float().detach().clone().requires_grad_(True) for a in a_list]
                b_refs = [b.float().detach().clone().requires_grad_(True) for b in b_list]
                loss = torch.zeros((), dtype=torch.float32)
                for j in range(n_b):
                    keep_f = (~masks_bar[j]).to(torch.float32) * (1.0 / (1.0 - p))
                    y_j = F.linear(x_ref, base_ws[j].float()) + scalings[j] * F.linear(
                        F.linear(x_ref * keep_f, a_refs[j]), b_refs[j]
                    )
                    torch.testing.assert_close(out_sc[j].float(), y_j, atol=atol, rtol=rtol)
                    loss = loss + (y_j * dy_list[j].float()).sum()
                loss.backward()
                torch.testing.assert_close(dx_sc.float(), x_ref.grad, atol=atol, rtol=rtol)
                for j in range(n_b):
                    torch.testing.assert_close(da_sc[j].float(), a_refs[j].grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(db_sc[j].float(), b_refs[j].grad, atol=atol, rtol=rtol)

    # 3. Float64 finite-difference gradcheck on the exact Sparse-Complement identity.
    torch.manual_seed(73)
    m_bar = fl._sc_lora_geom_drop_mask_cpu(6, 10, 0.15, seed=901).to(torch.float64)
    q = 1.0 / (1.0 - 0.15)
    scale = 1.75
    w_base = torch.randn((5, 10), dtype=torch.float64)
    x64 = torch.randn((6, 10), dtype=torch.float64, requires_grad=True)
    a64 = torch.randn((4, 10), dtype=torch.float64, requires_grad=True)
    b64 = torch.randn((5, 4), dtype=torch.float64, requires_grad=True)

    def _sc_identity(xt, at, bt):
        h = (xt @ at.t() - (m_bar * xt) @ at.t()) * q
        return xt @ w_base.t() + scale * (h @ bt.t())

    assert torch.autograd.gradcheck(_sc_identity, (x64, a64, b64), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_sparse_complement_lora_gating_and_env_switches(monkeypatch):
    """``_can_use_sparse_complement_lora`` gates strictly on ``p in [1e-4, 0.15]``, ``1 <= B <= 4``, ``1 <= R <= 128``,
    non-deterministic mode, ``HALO_LORA_SPARSE_COMPLEMENT``, and ``HALO_LORA_ZERO_DROP`` override."""
    fl = fused_lora

    class _FakeCudaTensor:
        def __init__(self, shape=(16, 64), dtype=torch.bfloat16, is_cuda=True):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = is_cuda

    monkeypatch.setattr(fl, "triton", object())
    monkeypatch.delenv("HALO_LORA_SPARSE_COMPLEMENT", raising=False)
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)

    x_ok = _FakeCudaTensor()
    # Sparse-Complement LoRA is opt-in only by default (HALO_LORA_SPARSE_COMPLEMENT=0).
    assert fl.sparse_complement_lora_enabled() is False
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05], rank=64, n_branches=1) is False

    monkeypatch.setenv("HALO_LORA_SPARSE_COMPLEMENT", "1")
    assert fl.sparse_complement_lora_enabled() is True
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05, 0.05], rank=64, n_branches=2) is True
    assert fl._can_use_sparse_complement_lora(x_ok, [0.15], rank=128, n_branches=1) is True
    assert fl._can_use_sparse_complement_lora(x_ok, [0.16], rank=64, n_branches=1) is False
    assert fl._can_use_sparse_complement_lora(x_ok, [0.0], rank=64, n_branches=1) is False
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05], rank=129, n_branches=1) is False
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05] * 5, rank=64, n_branches=5) is False
    assert fl._can_use_sparse_complement_lora(_FakeCudaTensor(is_cuda=False), [0.05], rank=64, n_branches=1) is False

    monkeypatch.setenv("HALO_LORA_SPARSE_COMPLEMENT", "0")
    assert fl.sparse_complement_lora_enabled() is False
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05], rank=64, n_branches=1) is False

    monkeypatch.setenv("HALO_LORA_SPARSE_COMPLEMENT", "1")
    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "1")
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05], rank=64, n_branches=1) is False

    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert fl._can_use_sparse_complement_lora(x_ok, [0.05], rank=64, n_branches=1) is False


def test_softcap_available_cuda_bytes_steady_tight_cache_and_capture_guard(monkeypatch):
    """Steady-state tight VRAM skips redundant ``cudaMemGetInfo`` calls until ``alloc`` shifts by >=128 MiB, and
    CUDA graph capture never invokes driver-level ``cudaMemGetInfo``."""
    sce = softcap_cross_entropy
    monkeypatch.setattr(sce, "_cuda_mem_baseline", {})
    calls = 0
    capturing = [False]
    state = {"alloc": 136 * 1024**3, "res": 137 * 1024**3, "total": 140 * 1024**3, "non_torch": 1 * 1024**3}

    def _fake_mem_get_info(device=None):
        nonlocal calls
        assert not capturing[0], "must never call cudaMemGetInfo while stream is capturing"
        calls += 1
        return (state["total"] - state["res"] - state["non_torch"], state["total"])

    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: state["alloc"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: state["res"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])

    dev = torch.device("cuda:0")
    avail1 = sce._available_cuda_bytes(dev)
    assert calls == 1 and avail1 == 3 * 1024**3

    # Steady tight VRAM (<128 MiB delta) MUST reuse cached non-torch baseline (zero extra cudaMemGetInfo sync!).
    state["alloc"] += 32 * 1024**2
    _ = sce._available_cuda_bytes(dev)
    assert calls == 1

    # Significant alloc shift (>=128 MiB) while tight DOES refresh baseline.
    state["alloc"] += 256 * 1024**2
    _ = sce._available_cuda_bytes(dev)
    assert calls == 2

    # During CUDA graph capture, even a huge tight shift MUST NOT call cudaMemGetInfo.
    capturing[0] = True
    state["alloc"] += 512 * 1024**2
    avail_cap = sce._available_cuda_bytes(dev)
    assert calls == 2 and avail_cap >= 0


def test_sparse_complement_lora_cuda_kernels_match_reference_and_adjoint(monkeypatch):
    """On CUDA, Triton Sparse-Complement LoRA kernels satisfy exact fwd/dA/dX adjoint identities, match GPU-seed
    progression, and pass end-to-end single + packed autograd with zero saved dropout bitmasks."""
    fl = fused_lora
    if not torch.cuda.is_available() or fl.triton is None:
        pytest.skip("CUDA + Triton required for Sparse-Complement LoRA kernel verification.")

    monkeypatch.setenv("HALO_LORA_SPARSE_COMPLEMENT", "1")
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)
    monkeypatch.setattr(fl, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    device = torch.device("cuda")
    torch.manual_seed(88)

    for n_rows, in_f, rank, n_b in ((64, 256, 32, 1), (96, 512, 64, 2), (128, 384, 64, 3)):
        x = torch.randn((n_rows, in_f), device=device, dtype=torch.bfloat16)
        x[:, 0] = 0.0
        a_list = [torch.randn((rank, in_f), device=device, dtype=torch.bfloat16) * 0.05 for _ in range(n_b)]
        dh_list = [torch.randn((n_rows, rank), device=device, dtype=torch.bfloat16) * 0.05 for _ in range(n_b)]
        a_t_cat = torch.cat(a_list, dim=0).t().contiguous()
        dh_cat = torch.cat(dh_list, dim=1).contiguous()
        dx_init = torch.randn((n_rows, in_f), device=device, dtype=torch.bfloat16)
        ps = [0.05] * n_b
        scales = [2.0] * n_b
        effs = [s / (1.0 - p) for s, p in zip(scales, ps, strict=True)]
        seeds = [211 + 41 * i for i in range(n_b)]

        h_b, _, _ = fl._triton_sc_lora_fwd(x, a_t_cat, ps, rank=rank, seeds=seeds)
        da_list = fl._triton_sc_lora_da_bwd(
            x, dh_cat, ps, effs, seeds, None, rank=rank, target_dtypes=[torch.bfloat16] * n_b
        )
        dx_got = dx_init.clone()
        fl._triton_sc_lora_dx_bwd(dx_got, dh_cat, a_t_cat, ps, effs, seeds, None, rank=rank)
        dx_lora = dx_got.float() - dx_init.float()

        # Adjoint #1: <dX_lora, v> == sum_b s_b * <dH_b, h_b(v)> on an independent direction v (proves exact mask match!).
        v = torch.randn_like(x)
        hv_b, _, _ = fl._triton_sc_lora_fwd(v, a_t_cat, ps, rank=rank, seeds=seeds)
        lhs_v = (dx_lora * v.float()).sum()
        rhs_v = sum(sc * (dh_list[b].float() * hv_b[b].float()).sum() for b, sc in enumerate(scales))
        torch.testing.assert_close(lhs_v, rhs_v, atol=5e-1, rtol=3e-2)

        # Adjoint #2: <dA_b, A_b> == s_b * <dH_b, h_b(x)>.
        for b in range(n_b):
            da_b = da_list[b]
            assert da_b is not None
            lhs_a = (da_b.float() * a_list[b].float()).sum()
            rhs_a = scales[b] * (dh_list[b].float() * h_b[b].float()).sum()
            torch.testing.assert_close(lhs_a, rhs_a, atol=5e-1, rtol=3e-2)

        # GPU-scalar seed progression yields distinct dropout outputs without CPU sync.
        gpu_seed = torch.tensor(5, device=device, dtype=torch.int64)
        h_g1, _, _ = fl._triton_sc_lora_fwd(x, a_t_cat, ps, rank=rank, seeds=seeds, gpu_seed=gpu_seed)
        gpu_seed.add_(1)
        h_g2, _, _ = fl._triton_sc_lora_fwd(x, a_t_cat, ps, rank=rank, seeds=seeds, gpu_seed=gpu_seed)
        assert not torch.equal(h_g1[0], h_g2[0])

    # End-to-end autograd + warm_fused_lora_kernels smoke with SC-LoRA active.
    warm_fused_lora_kernels(device, torch.bfloat16, ranks=(32, 64), branch_counts=(1, 2, 3))
    owner = nn.Module()
    mods = tuple(
        _MockLoraLinear(
            256, 64, rank=64, scaling=2.0, dropout_p=0.05, base_dtype=torch.bfloat16, lora_dtype=torch.bfloat16
        ).to(device)
        for _ in range(3)
    )
    x_in = torch.randn((1, 64, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    y_out = try_fused_packed_lora_linear(owner, "_sc_e2e", mods, x_in, return_packed=True)
    assert y_out is not None
    y_out.sum().backward()
    assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
    for m in mods:
        assert m.lora_A["default"].weight.grad is not None and torch.isfinite(m.lora_A["default"].weight.grad).all()
        assert m.lora_B["default"].weight.grad is not None and torch.isfinite(m.lora_B["default"].weight.grad).all()


def test_tc_regmask_lora_gating_reference_gradcheck_and_autogate_cpu(monkeypatch):
    """Coalesced Tensor-Core Register-Mask LoRA gating, pure-PyTorch reference + float64 gradcheck, split-factor
    invariants, and empirical parity + CUDA-event auto-selector safety gate behave deterministically on CPU."""
    fl = fused_lora

    class _FakeCudaTensor:
        def __init__(self, shape=(64, 256), dtype=torch.bfloat16, is_cuda=True):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = is_cuda

    # 1. Eligibility & env switch hierarchy.
    monkeypatch.setattr(fl, "triton", object())
    monkeypatch.delenv("HALO_LORA_TC_REGMASK", raising=False)
    monkeypatch.delenv("HALO_LORA_SPARSE_COMPLEMENT", raising=False)
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)
    x_bf16 = _FakeCudaTensor()
    assert fl.tc_regmask_lora_enabled() is True
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05, 0.05, 0.05], rank=64, n_branches=3) is True
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.25], rank=16, n_branches=1) is True
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.0], rank=16, n_branches=1) is False
    assert fl._can_use_tc_regmask_lora(_FakeCudaTensor(dtype=torch.float32), [0.05], rank=16, n_branches=1) is False
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05], rank=129, n_branches=1) is False
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05] * 5, rank=16, n_branches=5) is False

    monkeypatch.setenv("HALO_LORA_TC_REGMASK", "0")
    assert fl.tc_regmask_lora_enabled() is False
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05], rank=16, n_branches=1) is False

    monkeypatch.setenv("HALO_LORA_TC_REGMASK", "1")
    monkeypatch.setenv("HALO_LORA_SPARSE_COMPLEMENT", "1")
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05], rank=16, n_branches=1) is False
    monkeypatch.delenv("HALO_LORA_SPARSE_COMPLEMENT", raising=False)

    monkeypatch.setenv("HALO_LORA_ZERO_DROP", "1")
    assert fl._can_use_tc_regmask_lora(x_bf16, [0.05], rank=16, n_branches=1) is False
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)

    # 2. Split-K / Split-M factor invariants (powers of 2, bounded, saturates to 1 when outer tiles suffice).
    assert fl._tc_regmask_split_factor(64, 104, target_ctas=128, max_split=8) == 2
    assert fl._tc_regmask_split_factor(16, 104, target_ctas=128, max_split=8) == 8
    assert fl._tc_regmask_split_factor(128, 104, target_ctas=128, max_split=8) == 1
    assert fl._tc_regmask_split_factor(104, 64, target_ctas=256, max_split=4) == 4
    assert fl._tc_regmask_split_factor(1, 2, target_ctas=128, max_split=8) == 1

    # 3. Exact reference parity vs direct PyTorch autograd + float64 finite-difference gradcheck.
    torch.manual_seed(91)
    for n_b in (1, 2, 3, 4):
        for p in (0.05, 0.25):
            for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 4e-2, 4e-2)):
                n_rows, in_f, rank = 24, 64, 8
                x = torch.randn((n_rows, in_f), dtype=dtype)
                x[:, 0] = 0.0
                a_b = torch.randn((n_b, rank, in_f), dtype=dtype) * 0.1
                dh_b = torch.randn((n_b, n_rows, rank), dtype=dtype) * 0.1
                dx_init = torch.randn((n_rows, in_f), dtype=dtype)
                keep_masks = torch.rand((n_b, n_rows, in_f)) >= p
                ps = [p] * n_b
                scales = [1.5 + 0.2 * b for b in range(n_b)]

                h_got, da_got, dx_got = fl._tc_regmask_lora_ref(x, a_b, dh_b, dx_init, ps, scales, keep_masks)
                x_r = x.float().detach().clone().requires_grad_(True)
                a_r = a_b.float().detach().clone().requires_grad_(True)
                loss = torch.zeros((), dtype=torch.float32)
                for b in range(n_b):
                    h_r = ((x_r * keep_masks[b].float()) @ a_r[b].t()) * (1.0 / (1.0 - p))
                    torch.testing.assert_close(h_got[b].float(), h_r, atol=atol, rtol=rtol)
                    loss = loss + scales[b] * (h_r * dh_b[b].float()).sum()
                loss.backward()
                torch.testing.assert_close(da_got.float(), a_r.grad, atol=atol, rtol=rtol)
                torch.testing.assert_close(dx_got.float() - dx_init.float(), x_r.grad, atol=atol, rtol=rtol)

    x64 = torch.randn((6, 10), dtype=torch.float64, requires_grad=True)
    a64 = torch.randn((4, 10), dtype=torch.float64, requires_grad=True)
    km64 = (torch.rand((6, 10)) >= 0.15).to(torch.float64)
    assert torch.autograd.gradcheck(
        lambda xt, at: ((xt * km64) @ at.t()) * (1.0 / 0.85), (x64, a64), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 4. Empirical safety gate: selects True only when parity holds AND tc < w6; rejects on slower timing or bad parity.
    monkeypatch.setattr(fl, "_tc_regmask_decision_cache", {})
    fake_cuda = torch.device("cuda", 0)
    real_empty = torch.empty
    real_randn = torch.randn

    def _cpu_empty(*size, device=None, **kw):
        return real_empty(*size, device="cpu" if device == fake_cuda else device, **kw)

    def _cpu_randn(*size, device=None, **kw):
        return real_randn(*size, device="cpu" if device == fake_cuda else device, **kw)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch, "randn", _cpu_randn)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (100 * 1024**3, 140 * 1024**3))
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])

    corrupt_dx = [False]

    def _mock_mask(shape, salt):
        g = torch.Generator(device="cpu").manual_seed(salt)
        return torch.rand(shape, generator=g) >= 0.05

    def _mock_tc_fwd(x_2d, a_b, drop_ps, *, seed_salt=None, gpu_seed=None):
        salt = 1337 if seed_salt is None else seed_salt
        km = _mock_mask((a_b.shape[0], *x_2d.shape), salt)
        h_b, _, _ = fl._tc_regmask_lora_ref(
            x_2d,
            a_b,
            torch.zeros((a_b.shape[0], x_2d.shape[0], a_b.shape[1]), dtype=x_2d.dtype),
            x_2d,
            drop_ps,
            [1.0] * a_b.shape[0],
            km,
        )
        return h_b, salt, gpu_seed

    def _mock_tc_da(x_2d, dh_b, drop_ps, eff_scales, out_dtype, *, seed_salt, gpu_seed=None):
        km = _mock_mask((dh_b.shape[0], *x_2d.shape), seed_salt)
        scales = [es * (1.0 - p) for es, p in zip(eff_scales, drop_ps, strict=True)]
        _, da_b, _ = fl._tc_regmask_lora_ref(
            x_2d,
            torch.zeros((dh_b.shape[0], dh_b.shape[2], x_2d.shape[1]), dtype=x_2d.dtype),
            dh_b,
            x_2d,
            drop_ps,
            scales,
            km,
        )
        return da_b.to(out_dtype)

    def _mock_tc_dx(dx, dh_b, a_b, drop_ps, eff_scales, *, seed_salt, gpu_seed=None):
        km = _mock_mask((a_b.shape[0], *dx.shape), seed_salt)
        scales = [es * (1.0 - p) for es, p in zip(eff_scales, drop_ps, strict=True)]
        _, _, dx_new = fl._tc_regmask_lora_ref(dx, a_b, dh_b, dx, drop_ps, scales, km)
        if corrupt_dx[0]:
            dx_new = dx_new + 10.0
        dx.copy_(dx_new)

    monkeypatch.setattr(fl, "_triton_tc_regmask_lora_fwd", _mock_tc_fwd)
    monkeypatch.setattr(fl, "_triton_tc_regmask_lora_da_bwd", _mock_tc_da)
    monkeypatch.setattr(fl, "_triton_tc_regmask_lora_dx_bwd", _mock_tc_dx)
    timings = iter([0.12, 0.34, 0.40, 0.30])
    monkeypatch.setattr(fl, "_time_cuda_ms", lambda _fn, **_k: next(timings))

    # Case A: parity holds AND tc (0.12ms) < w6 (0.34ms) -> selects True and caches.
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 16, 3, probe_rows=32, probe_k=64) is True
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 16, 3, probe_rows=32, probe_k=64) is True

    # Case B: parity holds BUT tc (0.40ms) >= w6 (0.30ms) -> selects False (never regresses!).
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 64, 1, probe_rows=32, probe_k=64) is False

    # Case C: corrupted parity -> selects False without running timing benchmark!
    corrupt_dx[0] = True
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 64, 2, probe_rows=32, probe_k=64) is False

    # Case D: stream capturing -> immediately returns False without benchmarking.
    corrupt_dx[0] = False
    capturing[0] = True
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 32, 2, probe_rows=32, probe_k=64) is False

    # Case E: explicit HALO_LORA_TC_REGMASK=force returns True even without benchmarking.
    monkeypatch.setenv("HALO_LORA_TC_REGMASK", "force")
    assert fl._select_tc_regmask_lora(fake_cuda, torch.bfloat16, 32, 2, probe_rows=32, probe_k=64) is True


def test_tc_regmask_lora_cuda_kernels_match_reference_adjoint_and_autogate(monkeypatch):
    """On CUDA, Coalesced Tensor-Core Register-Mask LoRA kernels satisfy exact fwd/dA/dX adjoint identities across
    aligned and odd shapes (B=1..4, R=16..64), advance masks cleanly under GPU-scalar seeds, pass end-to-end single +
    packed autograd (including partial ``needs_a`` and ``needs_x=False``), and run ``warm_fused_lora_kernels`` cleanly."""
    fl = fused_lora
    if not torch.cuda.is_available() or fl.triton is None:
        pytest.skip("CUDA + Triton required for TC-RegMask LoRA kernel verification.")

    monkeypatch.setenv("HALO_LORA_TC_REGMASK", "force")
    monkeypatch.delenv("HALO_LORA_SPARSE_COMPLEMENT", raising=False)
    monkeypatch.delenv("HALO_LORA_ZERO_DROP", raising=False)
    monkeypatch.setattr(fl, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    device = torch.device("cuda")
    torch.manual_seed(93)

    for n_rows, in_f, rank, n_b in (
        (64, 256, 16, 1),
        (128, 512, 32, 2),
        (256, 768, 64, 3),
        (96, 192, 64, 4),
        (71, 137, 24, 3),
    ):
        x = torch.randn((n_rows, in_f), device=device, dtype=torch.bfloat16)
        x[:, 0] = 0.0
        a_b = torch.randn((n_b, rank, in_f), device=device, dtype=torch.bfloat16) * 0.05
        dh_b = torch.randn((n_b, n_rows, rank), device=device, dtype=torch.bfloat16) * 0.05
        dx_init = torch.randn((n_rows, in_f), device=device, dtype=torch.bfloat16)
        ps = [0.05 + 0.03 * b for b in range(n_b)]
        scales = [1.5 + 0.25 * b for b in range(n_b)]
        effs = [sc / (1.0 - p) for sc, p in zip(scales, ps, strict=True)]

        h_x, salt, _ = fl._triton_tc_regmask_lora_fwd(x, a_b, ps, seed_salt=404 + n_b)
        da_b = fl._triton_tc_regmask_lora_da_bwd(x, dh_b, ps, effs, torch.bfloat16, seed_salt=salt)
        dx_got = dx_init.clone()
        fl._triton_tc_regmask_lora_dx_bwd(dx_got, dh_b, a_b, ps, effs, seed_salt=salt)
        dx_lora = dx_got.float() - dx_init.float()

        # Adjoint #1 on fresh direction v: proves Fwd and dX use bit-identical Philox masks!
        v = torch.randn_like(x)
        h_v, _, _ = fl._triton_tc_regmask_lora_fwd(v, a_b, ps, seed_salt=salt)
        lhs_v = (dx_lora * v.float()).sum()
        rhs_v = sum(sc * (dh_b[b].float() * h_v[b].float()).sum() for b, sc in enumerate(scales))
        torch.testing.assert_close(lhs_v, rhs_v, atol=5e-1, rtol=3e-2)

        # Adjoint #2: proves Fwd and dA use bit-identical Philox masks!
        for b in range(n_b):
            lhs_a = (da_b[b].float() * a_b[b].float()).sum()
            rhs_a = scales[b] * (dh_b[b].float() * h_x[b].float()).sum()
            torch.testing.assert_close(lhs_a, rhs_a, atol=5e-1, rtol=3e-2)

        # GPU-scalar seed progression changes masks cleanly while staying bit-exact across fwd/dA/dX for a fixed seed.
        gpu_seed = torch.tensor(11, device=device, dtype=torch.int64)
        h_g1, g_salt, _ = fl._triton_tc_regmask_lora_fwd(x, a_b, ps, seed_salt=707, gpu_seed=gpu_seed)
        da_g1 = fl._triton_tc_regmask_lora_da_bwd(
            x, dh_b, ps, effs, torch.bfloat16, seed_salt=g_salt, gpu_seed=gpu_seed
        )
        torch.testing.assert_close(
            (da_g1[0].float() * a_b[0].float()).sum(),
            scales[0] * (dh_b[0].float() * h_g1[0].float()).sum(),
            atol=5e-1,
            rtol=3e-2,
        )
        gpu_seed.add_(1)
        h_g2, _, _ = fl._triton_tc_regmask_lora_fwd(x, a_b, ps, seed_salt=707, gpu_seed=gpu_seed)
        assert not torch.equal(h_g1[0], h_g2[0])

    # End-to-end single + packed autograd (including partial needs_a and needs_x=False).
    single = _MockLoraLinear(
        256, 128, rank=16, scaling=2.0, dropout_p=0.05, base_dtype=torch.bfloat16, lora_dtype=torch.bfloat16
    ).to(device)
    x_s = torch.randn((1, 64, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    y_s = fused_lora_linear(single, x_s)
    y_s.sum().backward()
    assert x_s.grad is not None and torch.isfinite(x_s.grad).all()
    assert (
        single.lora_A["default"].weight.grad is not None and torch.isfinite(single.lora_A["default"].weight.grad).all()
    )

    for needs_x in (True, False):
        owner = nn.Module()
        mods = tuple(
            _MockLoraLinear(
                256, 64, rank=16, scaling=2.0, dropout_p=0.05, base_dtype=torch.bfloat16, lora_dtype=torch.bfloat16
            ).to(device)
            for _ in range(3)
        )
        mods[1].lora_A["default"].weight.requires_grad_(False)
        x_in = torch.randn((1, 64, 256), device=device, dtype=torch.bfloat16, requires_grad=needs_x)
        y_out = try_fused_packed_lora_linear(owner, "_tc_e2e", mods, x_in, return_packed=True)
        assert y_out is not None
        y_out.sum().backward()
        if needs_x:
            assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
        assert (
            mods[0].lora_A["default"].weight.grad is not None
            and torch.isfinite(mods[0].lora_A["default"].weight.grad).all()
        )
        assert mods[1].lora_A["default"].weight.grad is None
        assert (
            mods[2].lora_A["default"].weight.grad is not None
            and torch.isfinite(mods[2].lora_A["default"].weight.grad).all()
        )

    # Live head-to-head safety gate + warmup smoke (auto mode).
    monkeypatch.setenv("HALO_LORA_TC_REGMASK", "1")
    monkeypatch.setattr(fl, "_tc_regmask_decision_cache", {})
    warm_fused_lora_kernels(device, torch.bfloat16, ranks=(16,), branch_counts=(1, 3))
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    assert (dev_idx, torch.bfloat16, 16, 3) in fl._tc_regmask_decision_cache


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
