#!/usr/bin/env python
"""Unit tests for Qwen3.5 / Qwen3 runtime optimizations: single-pass zero-centered RMSNorm, single-pass partial RoPE,
fused strided gated attention output, zero-cast bf16 fused LoRA linear, compacted fused linear cross-entropy with KTO
bypass, fused GDN gate/beta/memo dispatch, post-load norm rebinding, and kernel warmup."""

from __future__ import annotations

import functools
import inspect
import math
import types

import peft.tuners.lora.layer as peft_lora_layer
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from transformers import TrainerCallback
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3 import configuration_qwen3 as qwen3_cfg
from transformers.models.qwen3 import modeling_qwen3 as qwen3_modeling

import halo.trainers.parallelism.grad_clipping as gc_mod
import halo.trainers.parallelism.grad_sync as gs_mod
from halo.distributed.expert_parallel.moe_layer import grad_sync as ep_grad_sync
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.kernels.partial_rope import (
    _supports_triton_gated_attn,
    _supports_triton_partial_rope,
    gated_attn_output,
    gated_attn_output_eager,
    partial_rope,
    partial_rope_eager,
)
from halo.kernels.zero_centered_rmsnorm import (
    _row_view_stride,
    zero_centered_rmsnorm,
    zero_centered_rmsnorm_eager,
)
from halo.models.attention.packed_position_ids import PositionIdsInjectingRegistry
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.families import qwen3_5
from halo.models.families.qwen3_5 import (
    _RCP_LN2,
    _build_fused_gdn_forward,
    _build_fused_peft_lora_forward,
    _build_qwen3_5_moe_causal_lm_forward,
    _build_qwen3_5_moe_cg_forward,
    _build_qwen3_causal_lm_forward,
    _compute_compacted_flce,
    _prepare_compacted_targets,
    _supports_compacted_flce,
    _supports_fused_peft_linear,
    fused_lora_linear,
    rebind_qwen3_5_and_qwen3_norms,
    warm_qwen3_5_kernels,
)
from halo.models.gradient_checkpointing import RecomputeScope, _stack
from halo.models.moe.router_logits import honors_router_logits_flag
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import qwen_gradients
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "QWEN35_KERNELS_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.zero_centered_rmsnorm import zero_centered_rmsnorm_eager, zero_centered_rmsnorm_triton
from halo.kernels.partial_rope import (
    gated_attn_output_eager,
    gated_attn_output_triton,
    partial_rope_eager,
    partial_rope_triton,
)

findings = []
torch.manual_seed(0)

# 1. Zero-centered RMSNorm: power-of-two, non-power-of-two, strided chunk view, partial grads, empty batch.
for label, shape, strided, req_x, req_w in [
    ("d64_contig", (5, 64), False, True, True),
    ("d256_strided", (2, 4, 3, 256), True, True, True),
    ("d768_nonpow2", (7, 768), False, True, True),
    ("d128_frozen_w", (4, 128), False, True, False),
    ("d128_frozen_x", (4, 128), False, False, True),
    ("d64_empty", (0, 64), False, True, True),
]:
    if strided:
        base = torch.randn(*shape[:-1], shape[-1] * 2, dtype=torch.float32)
        x_raw, _ = torch.chunk(base, 2, dim=-1)
    else:
        x_raw = torch.randn(*shape, dtype=torch.float32)
    w_raw = torch.randn(shape[-1], dtype=torch.float32)
    dy = torch.randn(*shape, dtype=torch.float32)

    x_t = x_raw.clone().detach().requires_grad_(req_x)
    w_t = w_raw.clone().detach().requires_grad_(req_w)
    y_t = zero_centered_rmsnorm_triton(x_t, w_t, 1e-6)
    (y_t * dy).sum().backward()

    x_r = x_raw.clone().detach().requires_grad_(req_x)
    w_r = w_raw.clone().detach().requires_grad_(req_w)
    y_r = zero_centered_rmsnorm_eager(x_r, w_r, 1e-6)
    (y_r * dy).sum().backward()

    for name, got, ref in [("y", y_t, y_r), ("dx", x_t.grad, x_r.grad), ("dw", w_t.grad, w_r.grad)]:
        if ref is None:
            if got is not None:
                findings.append(f"rmsnorm {{label}} {{name}} expected None")
            continue
        if got is None or not torch.allclose(got, ref, rtol=1e-4, atol=1e-4):
            err = float("inf") if got is None else (got - ref).abs().max().item()
            findings.append(f"rmsnorm {{label}} {{name}} max_err={{err:.2e}}")

# 2. Partial RoPE: partial (rot=64, D=256), full (rot=64, D=64), unsqueeze_dim=1 and 2, broadcast cos/sin, transposed.
for label, b, s, hq, hk, head_dim, rot_dim, udim, bcast_cos, transposed in [
    ("partial_256_u1", 2, 5, 4, 2, 256, 64, 1, False, True),
    ("partial_256_u2_bcast", 2, 5, 4, 2, 256, 64, 2, True, False),
    ("full_64_u1", 1, 7, 3, 1, 64, 64, 1, False, False),
    ("partial_nonpow2_192", 1, 3, 2, 2, 192, 48, 1, True, True),
]:
    q_base = (
        torch.randn(b, s, hq, head_dim).transpose(1, 2)
        if (udim == 1 and transposed)
        else (torch.randn(b, hq, s, head_dim) if udim == 1 else torch.randn(b, s, hq, head_dim))
    )
    k_base = (
        torch.randn(b, s, hk, head_dim).transpose(1, 2)
        if (udim == 1 and transposed)
        else (torch.randn(b, hk, s, head_dim) if udim == 1 else torch.randn(b, s, hk, head_dim))
    )
    cos = torch.randn(1 if bcast_cos else b, s, rot_dim)
    sin = torch.randn(1 if bcast_cos else b, s, rot_dim)
    dq_out = torch.randn_like(q_base)
    dk_out = torch.randn_like(k_base)

    q_t = q_base.clone().detach().requires_grad_(True)
    k_t = k_base.clone().detach().requires_grad_(True)
    qo_t, ko_t = partial_rope_triton(q_t, k_t, cos, sin, unsqueeze_dim=udim)
    ((qo_t * dq_out).sum() + (ko_t * dk_out).sum()).backward()

    q_r = q_base.clone().detach().requires_grad_(True)
    k_r = k_base.clone().detach().requires_grad_(True)
    qo_r, ko_r = partial_rope_eager(q_r, k_r, cos, sin, unsqueeze_dim=udim)
    ((qo_r * dq_out).sum() + (ko_r * dk_out).sum()).backward()

    for name, got, ref in [("qo", qo_t, qo_r), ("ko", ko_t, ko_r), ("dq", q_t.grad, q_r.grad), ("dk", k_t.grad, k_r.grad)]:
        if not torch.allclose(got, ref, rtol=1e-4, atol=1e-4):
            findings.append(f"partial_rope {{label}} {{name}} max_err={{(got - ref).abs().max().item():.2e}}")

# 3. Gated attention output: strided gate from chunk(..., 2, dim=-1), partial grads, empty batch.
for label, shape, req_a, req_g in [
    ("strided_gate_256", (2, 5, 4, 256), True, True),
    ("strided_gate_da_only", (1, 4, 2, 128), True, False),
    ("strided_gate_dg_only", (1, 4, 2, 128), False, True),
    ("strided_gate_empty", (0, 4, 2, 64), True, True),
]:
    b, s, h, d = shape
    a_raw = torch.randn(b, s, h, d)
    qg = torch.randn(b, s, h, d * 2)
    _, g_raw = torch.chunk(qg, 2, dim=-1)
    dy = torch.randn(b, s, h * d)

    a_t = a_raw.clone().detach().requires_grad_(req_a)
    qg_t = qg.clone().detach().requires_grad_(req_g)
    _, g_t = torch.chunk(qg_t, 2, dim=-1)
    y_t = gated_attn_output_triton(a_t, g_t)
    (y_t * dy).sum().backward()

    a_r = a_raw.clone().detach().requires_grad_(req_a)
    qg_r = qg.clone().detach().requires_grad_(req_g)
    _, g_r = torch.chunk(qg_r, 2, dim=-1)
    y_r = gated_attn_output_eager(a_r, g_r)
    (y_r * dy).sum().backward()

    for name, got, ref in [("y", y_t, y_r), ("da", a_t.grad, a_r.grad), ("dqg", qg_t.grad, qg_r.grad)]:
        if ref is None:
            if got is not None:
                findings.append(f"gated_attn {{label}} {{name}} expected None")
            continue
        if got is None or not torch.allclose(got, ref, rtol=1e-4, atol=1e-4):
            err = float("inf") if got is None else (got - ref).abs().max().item()
            findings.append(f"gated_attn {{label}} {{name}} max_err={{err:.2e}}")

print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


class _FakeDTensor(torch.Tensor):
    @property
    def _local_tensor(self) -> torch.Tensor:
        return self


def _as_fake_cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_FakeCudaTensor)


def _reference_zero_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).type_as(x)


@pytest.mark.parametrize(
    ("x_dtype", "w_dtype"),
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_zero_centered_rmsnorm_eager_matches_reference_and_preserves_strided_views(x_dtype, w_dtype):
    torch.manual_seed(7)
    base = torch.randn(2, 5, 4, 128, dtype=x_dtype)
    x_view, _ = torch.chunk(base, 2, dim=-1)
    view_out, stride_row = _row_view_stride(x_view)
    assert view_out.data_ptr() == x_view.data_ptr()
    assert stride_row == 128

    non_uniform = torch.randn(2, 5, 4, 64, dtype=x_dtype).transpose(1, 2)
    copied, copied_stride = _row_view_stride(non_uniform)
    assert copied.is_contiguous() and copied_stride == 64

    x = x_view.clone().detach().requires_grad_(True)
    w = torch.randn(64, dtype=w_dtype, requires_grad=True)
    y = zero_centered_rmsnorm(x, w, eps=1e-6)
    y_ref = _reference_zero_centered_rmsnorm(x.detach().requires_grad_(True), w.detach().requires_grad_(True), 1e-6)
    assert y.dtype == x_dtype
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-5)

    # 1D and empty inputs stay valid.
    x1 = torch.randn(64, dtype=x_dtype)
    torch.testing.assert_close(
        zero_centered_rmsnorm_eager(x1, w.detach(), 1e-6), _reference_zero_centered_rmsnorm(x1, w.detach(), 1e-6)
    )
    empty = torch.empty((0, 64), dtype=x_dtype)
    assert zero_centered_rmsnorm(empty, w.detach(), 1e-6).shape == (0, 64)


def test_partial_rope_and_gated_attn_output_eager_parity_and_guards():
    torch.manual_seed(11)
    q = torch.randn(2, 4, 6, 256, requires_grad=True)
    k = torch.randn(2, 2, 6, 256, requires_grad=True)
    cos = torch.randn(1, 6, 64)
    sin = torch.randn(1, 6, 64)

    qo, ko = partial_rope(q, k, cos, sin, unsqueeze_dim=1)
    qo_ref, ko_ref = partial_rope_eager(q, k, cos, sin, unsqueeze_dim=1)
    torch.testing.assert_close(qo, qo_ref)
    torch.testing.assert_close(ko, ko_ref)
    # Pass-through tail 64..256 must be untouched.
    torch.testing.assert_close(qo[..., 64:], q[..., 64:])
    torch.testing.assert_close(ko[..., 64:], k[..., 64:])

    # CPU tensors never qualify for Triton dispatch; odd rotary_dim or requires_grad cos/sin are rejected even on CUDA.
    assert not _supports_triton_partial_rope(q, k, cos, sin, 1)
    assert _supports_triton_partial_rope(
        _as_fake_cuda(q.detach()), _as_fake_cuda(k.detach()), _as_fake_cuda(cos), _as_fake_cuda(sin), 1
    )
    assert not _supports_triton_partial_rope(
        _as_fake_cuda(q.detach()),
        _as_fake_cuda(k.detach()),
        _as_fake_cuda(torch.randn(1, 6, 63)),
        _as_fake_cuda(torch.randn(1, 6, 63)),
        1,
    )
    assert not _supports_triton_partial_rope(
        _as_fake_cuda(q.detach()),
        _as_fake_cuda(k.detach()),
        _as_fake_cuda(cos.clone().requires_grad_(True)),
        _as_fake_cuda(sin),
        1,
    )

    attn_out = torch.randn(2, 6, 4, 256, requires_grad=True)
    qg = torch.randn(2, 6, 4, 512, requires_grad=True)
    _, gate = torch.chunk(qg, 2, dim=-1)
    y = gated_attn_output(attn_out, gate)
    y_ref = gated_attn_output_eager(attn_out, gate)
    torch.testing.assert_close(y, y_ref)
    assert y.shape == (2, 6, 1024)
    # 3D flattened attn_output also reshapes cleanly to gate's 4D shape.
    torch.testing.assert_close(gated_attn_output(attn_out.reshape(2, 6, 1024), gate), y_ref)
    assert not _supports_triton_gated_attn(attn_out, gate)
    assert _supports_triton_gated_attn(_as_fake_cuda(attn_out.detach()), _as_fake_cuda(gate.detach()))


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("base_requires_grad", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
def test_fused_lora_linear_matches_reference_fwd_and_bwd_with_bf16_act_and_fp32_adapters(
    with_bias, base_requires_grad, dropout_p
):
    torch.manual_seed(17)
    batch, seq, in_f, out_f, rank = 2, 7, 128, 96, 64
    scaling = 128.0 / rank

    x0 = torch.randn(batch, seq, in_f, dtype=torch.bfloat16)
    base_w0 = torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.05
    base_b0 = torch.randn(out_f, dtype=torch.bfloat16) * 0.05 if with_bias else None
    wa0 = torch.randn(rank, in_f, dtype=torch.float32) * 0.05
    wb0 = torch.randn(out_f, rank, dtype=torch.float32) * 0.05
    dy = torch.randn(batch, seq, out_f, dtype=torch.bfloat16)

    x_f = x0.clone().requires_grad_(True)
    bw_f = base_w0.clone().requires_grad_(base_requires_grad)
    bb_f = None if base_b0 is None else base_b0.clone().requires_grad_(base_requires_grad)
    wa_f = wa0.clone().requires_grad_(True)
    wb_f = wb0.clone().requires_grad_(True)
    torch.manual_seed(99)
    y_f = fused_lora_linear(x_f, bw_f, bb_f, wa_f, wb_f, scaling, dropout_p=dropout_p, training=True)
    (y_f * dy).sum().backward()

    x_r = x0.clone().requires_grad_(True)
    bw_r = base_w0.clone().requires_grad_(base_requires_grad)
    bb_r = None if base_b0 is None else base_b0.clone().requires_grad_(base_requires_grad)
    wa_r = wa0.clone().requires_grad_(True)
    wb_r = wb0.clone().requires_grad_(True)
    torch.manual_seed(99)
    xd_r = F.dropout(x_r, p=dropout_p, training=True) if dropout_p > 0.0 else x_r
    y_r = F.linear(x_r, bw_r, bb_r) + F.linear(F.linear(xd_r, wa_r.to(x_r.dtype)), wb_r.to(x_r.dtype)) * scaling
    (y_r * dy).sum().backward()

    assert y_f.dtype == torch.bfloat16
    assert wa_f.grad.dtype == torch.float32 and wb_f.grad.dtype == torch.float32
    torch.testing.assert_close(y_f, y_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(wa_f.grad, wa_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(wb_f.grad, wb_r.grad, rtol=3e-2, atol=3e-2)
    if base_requires_grad:
        torch.testing.assert_close(bw_f.grad, bw_r.grad, rtol=3e-2, atol=3e-2)
        if with_bias:
            torch.testing.assert_close(bb_f.grad, bb_r.grad, rtol=3e-2, atol=3e-2)
    else:
        assert bw_f.grad is None and (bb_f is None or bb_f.grad is None)


def test_fused_lora_linear_empty_batch_and_peft_dispatch_guards():
    x_empty = torch.empty((0, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    bw = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    bb = torch.randn(16, dtype=torch.float32, requires_grad=True)
    wa = torch.randn(8, 32, dtype=torch.float32, requires_grad=True)
    wb = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
    out = fused_lora_linear(x_empty, bw, bb, wa, wb, scaling=2.0, dropout_p=0.1, training=True)
    assert out.shape == (0, 4, 16)
    out.sum().backward()
    assert bb.grad is not None and bb.grad.dtype == torch.float32 and (bb.grad == 0).all()

    class _FakePeftLinear(nn.Module):
        def __init__(self, *, cuda: bool = True):
            super().__init__()
            self.base_layer = nn.Linear(16, 12, bias=False, dtype=torch.bfloat16)
            if cuda:
                self.base_layer.weight = nn.Parameter(_as_fake_cuda(self.base_layer.weight.detach()))
            self.lora_A = nn.ModuleDict({"default": nn.Linear(16, 4, bias=False, dtype=torch.float32)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 12, bias=False, dtype=torch.float32)})
            self.lora_dropout = nn.ModuleDict({"default": nn.Identity()})
            self.scaling = {"default": 2.0}
            self.active_adapters = ["default"]
            self.disable_adapters = False
            self.merged = False
            self.fan_in_fan_out = False
            self.lora_variant = {}

        def get_base_layer(self):
            return self.base_layer

    layer = _FakePeftLinear(cuda=True)
    x_cuda = _as_fake_cuda(torch.randn(2, 3, 16, dtype=torch.bfloat16))
    assert _supports_fused_peft_linear(layer, x_cuda, (), {})
    assert not _supports_fused_peft_linear(layer, torch.randn(2, 3, 16, dtype=torch.bfloat16), (), {})
    assert not _supports_fused_peft_linear(layer, _as_fake_cuda(torch.randn(2, 3, 16, dtype=torch.float32)), (), {})

    layer.disable_adapters = True
    assert not _supports_fused_peft_linear(layer, x_cuda, (), {})
    layer.disable_adapters = False
    layer.active_adapters = ["default", "extra"]
    assert not _supports_fused_peft_linear(layer, x_cuda, (), {})
    layer.active_adapters = ["default"]
    layer.base_layer.weight = nn.Parameter(
        _as_fake_cuda(torch.randn(12, 16, dtype=torch.bfloat16)).as_subclass(_FakeDTensor)
    )
    assert not _supports_fused_peft_linear(layer, x_cuda, (), {})

    fallback_calls = []
    wrapped = _build_fused_peft_lora_forward(lambda self, x, *a, **kw: fallback_calls.append(x) or "orig")
    assert wrapped(layer, torch.randn(2, 3, 16, dtype=torch.bfloat16)) == "orig"
    assert len(fallback_calls) == 1

    # dropout_p >= 1.0 is rejected cleanly.
    layer_bad_drop = _FakePeftLinear(cuda=True)
    layer_bad_drop.lora_dropout["default"] = nn.Dropout(p=1.0)
    assert not _supports_fused_peft_linear(layer_bad_drop, x_cuda, (), {})
    with pytest.raises(ValueError, match="dropout_p"):
        fused_lora_linear(x_empty, bw, bb, wa, wb, scaling=1.0, dropout_p=1.0, training=True)

    # When base_w is frozen and lora_a does not need grad, neither x nor x_drop is saved for backward.
    saved_args: list[tuple] = []
    real_save = qwen3_5._FusedLoraLinearFunction.forward

    def _trace_forward(ctx, *args):
        orig_save = ctx.save_for_backward

        def _spy_save(*tensors):
            saved_args.append(tensors)
            return orig_save(*tensors)

        ctx.save_for_backward = _spy_save
        return real_save(ctx, *args)

    x_tr = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    bw_f = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=False)
    wa_f = torch.randn(8, 32, dtype=torch.float32, requires_grad=False)
    wb_t = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
    orig_fwd = qwen3_5._FusedLoraLinearFunction.forward
    qwen3_5._FusedLoraLinearFunction.forward = staticmethod(_trace_forward)
    try:
        y = fused_lora_linear(x_tr, bw_f, None, wa_f, wb_t, scaling=2.0, dropout_p=0.0, training=True)
        y.sum().backward()
    finally:
        qwen3_5._FusedLoraLinearFunction.forward = orig_fwd
    assert len(saved_args) == 1
    assert saved_args[0][0] is None and saved_args[0][1] is None
    assert x_tr.grad is not None and wb_t.grad is not None and wa_f.grad is None and bw_f.grad is None


def _fake_liger_flce(
    valid_hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias=None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    accum_dtype=None,
    use_token_scaling: bool = False,
    return_token_accuracy: bool = False,
):
    assert bias is None
    assert valid_hidden.dtype == lm_weight.dtype
    assert (targets != ignore_index).all(), "compacted FLCE must skip all ignored rows"
    logits = F.linear(valid_hidden, lm_weight).float()
    loss = F.cross_entropy(
        logits, targets, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction=reduction
    )
    acc = (logits.argmax(dim=-1) == targets).float().mean() if return_token_accuracy else None
    return types.SimpleNamespace(loss=loss, z_loss=None, token_accuracy=acc, predicted_tokens=None)


@pytest.mark.parametrize("num_items_in_batch", [None, 20, torch.tensor(20)])
def test_compacted_flce_matches_full_cross_entropy_exactly_and_skips_masked_rows(monkeypatch, num_items_in_batch):
    seen_shapes = []
    real_compacted = qwen3_5.compacted_linear_cross_entropy

    def recording_ce(valid_hidden, lm_weight, targets, **kw):
        seen_shapes.append((tuple(valid_hidden.shape), valid_hidden.dtype, lm_weight.dtype, tuple(targets.shape)))
        return real_compacted(valid_hidden, lm_weight, targets, **kw)

    monkeypatch.setattr(qwen3_5, "compacted_linear_cross_entropy", recording_ce)

    torch.manual_seed(23)
    batch, seq, hidden_dim, vocab = 2, 10, 32, 128
    hidden = torch.randn(batch, seq, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    # fp32 lm_head weight as under fp32_non_ep_params=True.
    lm_w = torch.randn(vocab, hidden_dim, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (batch, seq))
    labels[:, :5] = -100  # 50% prompt masking

    _, valid_idx, valid_targets = _prepare_compacted_targets(labels, None, -100)
    expected_valid = (F.pad(labels, (0, 1), value=-100)[..., 1:] != -100).sum().item()
    assert valid_idx.numel() == expected_valid == 10

    loss, acc = _compute_compacted_flce(
        lm_w,
        hidden,
        valid_idx,
        valid_targets,
        ignore_index=-100,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=True,
        use_token_scaling=False,
        label_smoothing=0.0,
    )
    loss.backward()

    # Exact reference on full logits with matching bf16 weight cast.
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = lm_w.detach().clone().requires_grad_(True)
    shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
    logits_ref = F.linear(h_ref, w_ref.to(h_ref.dtype)).float().reshape(-1, vocab)
    if num_items_in_batch is not None:
        denom = num_items_in_batch.item() if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss_ref = F.cross_entropy(logits_ref, shift_labels, ignore_index=-100, reduction="sum") / denom
    else:
        loss_ref = F.cross_entropy(logits_ref, shift_labels, ignore_index=-100, reduction="mean")
    loss_ref.backward()

    mask = shift_labels != -100
    acc_ref = (logits_ref.argmax(dim=-1)[mask] == shift_labels[mask]).float().mean()
    assert seen_shapes == [((expected_valid, hidden_dim), torch.bfloat16, torch.float32, (expected_valid,))]
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(acc, acc_ref, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(lm_w.grad, w_ref.grad, rtol=3e-2, atol=3e-2)

    # DFT (use_token_scaling=True) delegates cleanly to Liger FLCE.
    dft_calls = []
    monkeypatch.setattr(
        qwen3_5,
        "liger_fused_linear_cross_entropy",
        lambda vh, lw, tgt, **kw: dft_calls.append(kw["use_token_scaling"]) or _fake_liger_flce(vh, lw, tgt, **kw),
    )
    monkeypatch.setattr(
        qwen3_5,
        "unpack_cross_entropy_result",
        lambda out: (out.loss, out.z_loss, out.token_accuracy, out.predicted_tokens),
    )
    _compute_compacted_flce(
        lm_w.detach().clone().requires_grad_(True),
        hidden.detach().clone().requires_grad_(True),
        valid_idx,
        valid_targets,
        ignore_index=-100,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=True,
        use_token_scaling=True,
        label_smoothing=0.0,
    )
    assert dft_calls == [True]


@pytest.mark.parametrize("value", [1.0, torch.finfo(torch.bfloat16).max, float("inf")])
def test_compacted_flce_handles_all_ignored_labels_cleanly(value):
    hidden = torch.full((2, 4, 16), value, dtype=torch.bfloat16, requires_grad=True)
    lm_w = torch.full((32, 16), value, dtype=torch.float32, requires_grad=True)
    labels = torch.full((2, 4), -100, dtype=torch.long)
    _, valid_idx, valid_targets = _prepare_compacted_targets(labels, None, -100)
    assert valid_idx.numel() == 0
    loss, acc = _compute_compacted_flce(
        lm_w,
        hidden,
        valid_idx,
        valid_targets,
        ignore_index=-100,
        num_items_in_batch=None,
        return_token_accuracy=True,
        use_token_scaling=False,
        label_smoothing=0.0,
    )
    assert torch.isfinite(loss) and loss.item() == 0.0
    assert acc is not None and acc.item() == 0.0
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all() and (hidden.grad == 0).all()
    assert lm_w.grad is not None and torch.isfinite(lm_w.grad).all() and (lm_w.grad == 0).all()


def test_compacted_flce_bypass_gates_pre_backbone_order_and_router_signatures(monkeypatch):
    class _StubModel(nn.Module):
        def __init__(self, *, bias: bool = False):
            super().__init__()
            self.config = types.SimpleNamespace(
                vocab_size=32,
                output_router_logits=False,
                text_config=types.SimpleNamespace(vocab_size=32, output_router_logits=False),
            )
            self.lm_head = nn.Linear(16, 32, bias=bias)
            self.lm_head.weight = nn.Parameter(_as_fake_cuda(self.lm_head.weight.detach()))
            self.events: list[str] = []

        def model(self, **kwargs):
            self.events.append("backbone")
            b, s = kwargs["input_ids"].shape
            h = _as_fake_cuda(torch.randn(b, s, 16, requires_grad=True))
            return BaseModelOutputWithPast(last_hidden_state=h)

    m = _StubModel()
    labels = _as_fake_cuda(torch.randint(0, 32, (2, 6)))
    assert _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )
    # KTO bypass (labels=None).
    assert not _supports_compacted_flce(
        m,
        labels=None,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )
    # Router logits, skip_logits=False, return_dict=False, logits_to_keep!=0, eval, CP, bias, hooks, DTensor.
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=True,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=False,
        return_dict=None,
    )
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=False,
    )
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=1,
        skip_logits=None,
        return_dict=None,
    )
    m.eval()
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )
    m.train()
    m._halo_cp_active = True
    assert not _supports_compacted_flce(
        m,
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )
    m._halo_cp_active = False
    assert not _supports_compacted_flce(
        _StubModel(bias=True),
        labels=labels,
        shift_labels=None,
        output_router_logits=False,
        logits_to_keep=0,
        skip_logits=None,
        return_dict=None,
    )

    # Verify pre-backbone compaction order and logits=None + token_accuracy on Qwen3ForCausalLM wrapper.
    real_prepare = qwen3_5._prepare_compacted_targets

    def traced_prepare(lbl, shift_lbl, ig):
        m.events.append("prepare_targets")
        return real_prepare(lbl, shift_lbl, ig)

    monkeypatch.setattr(qwen3_5, "_prepare_compacted_targets", traced_prepare)
    monkeypatch.setattr(qwen3_5, "liger_fused_linear_cross_entropy", _fake_liger_flce)
    monkeypatch.setattr(
        qwen3_5,
        "unpack_cross_entropy_result",
        lambda out: (out.loss, out.z_loss, out.token_accuracy, out.predicted_tokens),
    )

    orig_calls = []

    def orig_qwen3_fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kw,
    ):
        orig_calls.append(labels)
        return "orig"

    def orig_moe_fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        logits_to_keep=0,
        **kw,
    ):
        assert qwen3_5.CAUSAL_BATCH_KEY not in kw
        return "orig_moe"

    def orig_cg_fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        output_router_logits=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kw,
    ):
        assert qwen3_5.CAUSAL_BATCH_KEY not in kw
        return "orig_cg"

    patched_q3 = _build_qwen3_causal_lm_forward(orig_qwen3_fwd)
    patched_moe = _build_qwen3_5_moe_causal_lm_forward(orig_moe_fwd)
    patched_cg = _build_qwen3_5_moe_cg_forward(orig_cg_fwd)

    # Signature parity for honors_router_logits_flag.
    def _wrap_module(fwd):
        return type("_M", (nn.Module,), {"forward": fwd})()

    assert not honors_router_logits_flag(_wrap_module(patched_q3))
    assert honors_router_logits_flag(_wrap_module(patched_moe))
    assert honors_router_logits_flag(_wrap_module(patched_cg))

    # Text training call prepares compacted targets BEFORE backbone runs and returns logits=None + token_accuracy.
    out = patched_q3(m, input_ids=torch.zeros((2, 6), dtype=torch.long), labels=labels)
    assert m.events == ["prepare_targets", "backbone"]
    assert out.logits is None and out.loss is not None and out["token_accuracy"] is not None

    # KTO call (labels=None) bypasses FLCE cleanly.
    assert patched_q3(m, input_ids=torch.zeros((2, 6), dtype=torch.long), labels=None) == "orig"
    assert orig_calls == [None]
    assert patched_moe(m, labels=None, **{qwen3_5.CAUSAL_BATCH_KEY: object()}) == "orig_moe"
    assert patched_cg(m, labels=None, **{qwen3_5.CAUSAL_BATCH_KEY: object()}) == "orig_cg"


def test_fused_gdn_forward_passes_gate_beta_memo_and_bypasses_cpu_cache_and_tree(monkeypatch):
    gdn_calls: list[dict] = []
    idx_calls: list[torch.Tensor] = []

    def fake_chunk_gdn(q, k, v, **kw):
        gdn_calls.append({"q": q, "k": k, "v": v, **kw})
        return torch.zeros_like(v), None

    def fake_prepare_idx(cu, chunk_size):
        idx_calls.append(cu)
        return torch.tensor([[0, 0]], dtype=torch.long)

    monkeypatch.setattr(qwen3_5, "_fla_gdn_fusion_support", lambda: (True, True, True))
    monkeypatch.setattr(qwen3_5.fla_gdn_chunk, "chunk_gated_delta_rule", fake_chunk_gdn)
    monkeypatch.setattr(qwen3_5.fla_index, "prepare_chunk_indices", fake_prepare_idx)
    qwen3_5._gdn_chunk_indices._key = None
    qwen3_5._gdn_chunk_indices._source = None
    qwen3_5._gdn_chunk_indices._value = None

    fake_modeling = types.SimpleNamespace(
        apply_mask_to_padding_states=lambda h, m: h,
        causal_conv1d_fn=lambda x, w, b, activation=None, **kw: x,
    )
    fallback_calls: list[str] = []

    def orig_gdn(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        fallback_calls.append("orig")
        return hidden_states

    fused_fwd = _build_fused_gdn_forward(fake_modeling, orig_gdn)

    class _FakeGDNLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_k_dim = 4
            self.head_v_dim = 4
            self.key_dim = 8
            self.value_dim = 8
            self.activation = "silu"
            self.conv1d = nn.Conv1d(24, 24, kernel_size=2, groups=24, bias=False)
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.ones(2))
            self.in_proj_qkv = lambda h: _as_fake_cuda(torch.zeros(*h.shape[:-1], 24))
            self.in_proj_z = lambda h: _as_fake_cuda(torch.zeros(*h.shape[:-1], 8))
            self.in_proj_b = lambda h: _as_fake_cuda(torch.full((*h.shape[:-1], 2), 0.25))
            self.in_proj_a = lambda h: _as_fake_cuda(torch.full((*h.shape[:-1], 2), 0.5))
            self.norm = lambda x, z: x
            self.out_proj = lambda x: x

    layer = _FakeGDNLayer()
    x_cpu = torch.zeros((1, 8, 16))
    x_cuda = _as_fake_cuda(x_cpu.clone())
    cu1 = torch.tensor([0, 8], dtype=torch.long)

    # CPU, cache, legacy cache_params, and tree attention all fall back to orig_forward.
    fused_fwd(layer, x_cpu)
    fused_fwd(layer, x_cuda, cache=object())
    fused_fwd(layer, x_cuda, cache_params=object())
    fused_fwd(layer, x_cuda, **{TREE_ATTENTION_KEY: {}})
    assert len(fallback_calls) == 4 and not gdn_calls

    # Two CUDA calls with identical cu_seqlens pass fused gate/beta directly to fla and memoize chunk_indices once.
    fused_fwd(layer, x_cuda, cu_seq_lens_q=cu1, max_length_q=8)
    fused_fwd(layer, x_cuda, cu_seq_lens_q=cu1, max_length_q=8)
    assert len(gdn_calls) == 2
    assert len(idx_calls) == 1
    call = gdn_calls[0]
    assert call["use_gate_in_kernel"] is True and call["A_log"] is layer.A_log and call["dt_bias"] is layer.dt_bias
    assert call["use_beta_sigmoid_in_kernel"] is True
    assert call["q"].is_contiguous() and call["k"].is_contiguous() and call["v"].is_contiguous()
    assert torch.allclose(call["g"], torch.full((1, 8, 2), 0.5))
    assert torch.allclose(call["beta"], torch.full((1, 8, 2), 0.25))
    assert "max_length_q" not in call and call["chunk_indices"].tolist() == [[0, 0]]

    # New cu_seqlens tensor invalidates memo.
    cu2 = torch.tensor([0, 4, 8], dtype=torch.long)
    fused_fwd(layer, x_cuda, cu_seq_lens_q=cu2)
    assert len(idx_calls) == 2


def test_post_load_norm_rebinding_and_qwen3_5_kernel_warmup(monkeypatch):
    class LigerRMSNormForQwen3Next(nn.Module):
        def __init__(self, dim: int, cuda: bool = True):
            super().__init__()
            w = torch.zeros(dim)
            self.weight = nn.Parameter(_as_fake_cuda(w) if cuda else w)
            self.variance_epsilon = 1e-6

    class Qwen3_5MoeRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(_as_fake_cuda(torch.zeros(dim)))
            self.eps = 1e-6

    class Qwen3RMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(_as_fake_cuda(torch.ones(dim)))
            self.variance_epsilon = 1e-6

    class LigerRMSNorm(nn.Module):
        def __init__(self, dim: int, casting_mode: str = "llama", offset: float = 0.0):
            super().__init__()
            self.weight = nn.Parameter(_as_fake_cuda(torch.ones(dim)))
            self.variance_epsilon = 1e-6
            self.casting_mode = casting_mode
            self.offset = offset
            self.elementwise_affine = True

    class _FakeQwen3_5Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen3_5_moe")
            self.n1 = LigerRMSNormForQwen3Next(32, cuda=True)
            self.n2 = Qwen3_5MoeRMSNorm(32)
            self.n_cpu = LigerRMSNormForQwen3Next(32, cuda=False)
            self.n_hooked = LigerRMSNormForQwen3Next(32, cuda=True)
            self.n_hooked.register_forward_hook(lambda mod, inp, out: out)
            self.n_llama = LigerRMSNorm(32, casting_mode="llama", offset=0.0)
            self.n_non_llama = LigerRMSNorm(32, casting_mode="none", offset=0.0)

    m35 = _FakeQwen3_5Model()
    zc_count, llama_count = rebind_qwen3_5_and_qwen3_norms(m35)
    assert (zc_count, llama_count) == (2, 1)
    assert "forward" in m35.n1.__dict__ and "forward" in m35.n2.__dict__
    assert "forward" not in m35.n_cpu.__dict__ and "forward" not in m35.n_hooked.__dict__
    assert "forward" in m35.n_llama.__dict__ and "forward" not in m35.n_non_llama.__dict__

    class _FakeQwen3Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen3")
            self.n_hf = Qwen3RMSNorm(32)
            self.n_liger = LigerRMSNorm(32, casting_mode="llama", offset=0.0)
            self.n_bad_offset = LigerRMSNorm(32, casting_mode="llama", offset=0.5)

    m3 = _FakeQwen3Model()
    zc_count, llama_count = rebind_qwen3_5_and_qwen3_norms(m3)
    assert (zc_count, llama_count) == (0, 2)
    assert "forward" in m3.n_hf.__dict__
    assert "forward" in m3.n_liger.__dict__
    assert "forward" not in m3.n_bad_offset.__dict__
    x = torch.randn(2, 4, 32)
    ref_llama = F.rms_norm(x, (32,), m3.n_hf.weight, 1e-6)
    torch.testing.assert_close(m3.n_hf(x), ref_llama)
    torch.testing.assert_close(m3.n_liger(x), ref_llama)

    # Warmup scans GDN, zero-centered norm, Qwen3.5 attention, and lm_head CE layouts on CUDA and skips CPU models.
    events: list[tuple] = []
    monkeypatch.setattr(qwen3_5, "patch_fla_l2norm_nb", lambda: events.append(("patch_nb",)))
    monkeypatch.setattr(qwen3_5, "uses_fla_l2norm_fixed_nb", lambda: False)
    monkeypatch.setattr(qwen3_5, "warm_fla_l2norm_layout", lambda w, d: events.append(("l2norm", w)))
    monkeypatch.setattr(
        qwen3_5, "_warm_gdn_gate_and_beta", lambda hv, dt, gdt, dev: events.append(("gdn_gate", hv, dt, gdt))
    )
    monkeypatch.setattr(
        qwen3_5, "_warm_zero_centered_norm", lambda dim, xd, wd, dev: events.append(("zc_norm", dim, xd, wd))
    )
    monkeypatch.setattr(
        qwen3_5, "_warm_partial_rope_and_gate", lambda hd, rd, dt, dev: events.append(("rope_gate", hd, rd, dt))
    )
    monkeypatch.setattr(
        qwen3_5, "warm_compacted_ce_kernels", lambda dev, dt, vocab_size=0: events.append(("ce", dt, vocab_size))
    )

    # CPU-only model is a no-op.
    warm_qwen3_5_kernels(nn.Linear(4, 4))
    assert events == []

    class Qwen3_5MoeAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 256
            self.q_proj = types.SimpleNamespace(weight=_as_fake_cuda(torch.zeros(16, 16, dtype=torch.bfloat16)))

        def parameters(self, recurse=True):
            return iter([])

    class _FakeWarmGDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_k_dim = 128
            self.num_v_heads = 32
            self.A_log = types.SimpleNamespace(dtype=torch.float32)

        def parameters(self, recurse=True):
            return iter(
                [
                    types.SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32, ndim=1),
                    types.SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32, ndim=2),
                ]
            )

    class _FakeWarmModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                model_type="qwen3_5_moe",
                rope_parameters={"partial_rotary_factor": 0.25},
            )
            self.gdn = _FakeWarmGDN()
            self.norm = LigerRMSNormForQwen3Next(256, cuda=True)
            self.attn = Qwen3_5MoeAttention()
            self.lm_head = nn.Linear(16, 128, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = nn.Parameter(_as_fake_cuda(self.lm_head.weight.detach()))

    # Check _warm_gdn_gate_and_beta passes RCP_LN2 scale by inspecting its constant.
    assert abs(_RCP_LN2 - 1.0 / math.log(2.0)) < 1e-12
    warm_qwen3_5_kernels(_FakeWarmModel())
    assert ("patch_nb",) in events
    assert ("l2norm", 128) in events
    assert ("gdn_gate", 32, torch.bfloat16, torch.float32) in events
    assert ("gdn_gate", 32, torch.bfloat16, torch.bfloat16) in events
    assert ("zc_norm", 256, torch.bfloat16, torch.float32) in events
    assert ("rope_gate", 256, 64, torch.bfloat16) in events
    assert ("ce", torch.bfloat16, 128) in events


def test_triton_rmsnorm_partial_rope_and_gated_attn_match_eager_interpreted():
    pytest.importorskip("triton")
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


def test_hopper_fa3_dispatch_guards_and_contiguous_bshd_path(monkeypatch):
    fa3_calls: list[dict] = []
    rope_udims: list[int] = []
    fa2_calls: list[str] = []

    def fake_flash_fwd(q, k, v, attention_mask, **kw):
        fa3_calls.append(
            {"q_contig": q.is_contiguous(), "k_contig": k.is_contiguous(), "v_contig": v.is_contiguous(), **kw}
        )
        return torch.zeros_like(q)

    def fake_partial_rope(q, k, cos, sin, unsqueeze_dim=1):
        rope_udims.append(unsqueeze_dim)
        return q, k

    def fake_fa2_iface(module, q, k, v, mask, **kw):
        fa2_calls.append(module.config._attn_implementation)
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1], q.shape[3], dtype=q.dtype), None

    class _FakeQwen3_5Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(_attn_implementation="flash_attention_2")
            self.layer_idx = 3
            self.head_dim = 16
            self.scaling = 16**-0.5
            self.attention_dropout = 0.0
            self.is_causal = True
            self.q_proj = nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            self.q_norm = lambda x: x.contiguous()
            self.k_norm = lambda x: x.contiguous()

    fake_modeling = types.SimpleNamespace(
        apply_rotary_pos_emb=fake_partial_rope,
        eager_attention_forward=fake_fa2_iface,
    )
    fused_attn_fwd = qwen3_5._build_fused_qwen3_5_attn_forward(fake_modeling, lambda *a, **kw: None)
    monkeypatch.setattr(qwen3_5, "partial_rope", fake_partial_rope)
    monkeypatch.setattr(qwen3_5.flash_utils, "_flash_attention_forward", fake_flash_fwd)
    monkeypatch.setattr(qwen3_5.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda impl, default: fake_fa2_iface)

    attn = _FakeQwen3_5Attn()
    x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    cos = torch.ones(1, 4, 8, dtype=torch.bfloat16)
    sin = torch.zeros(1, 4, 8, dtype=torch.bfloat16)

    # 1. When Hopper FA3 gate allows dispatch, routes through contiguous BSHD partial_rope(unsqueeze_dim=2) -> FA3.
    monkeypatch.setattr(qwen3_5, "_can_use_hopper_fa3_for_qwen3_5", lambda *a, **kw: True)
    out, weights = fused_attn_fwd(attn, x, (cos, sin), None, cu_seq_lens_q=torch.tensor([0, 4], dtype=torch.int32))
    assert out.shape == (1, 4, 16) and weights is None
    assert rope_udims == [2]
    assert len(fa3_calls) == 1 and fa3_calls[0]["attn_implementation"] == "flash_attention_3"
    assert fa3_calls[0]["q_contig"] and fa3_calls[0]["k_contig"] and fa3_calls[0]["v_contig"]
    assert not fa2_calls

    # 2. When gate refuses (non-Hopper / deterministic / cache / dropout / tree / unverified), falls back to FA2.
    monkeypatch.setattr(qwen3_5, "_can_use_hopper_fa3_for_qwen3_5", lambda *a, **kw: False)
    out2, _ = fused_attn_fwd(attn, x, (cos, sin), None)
    assert out2.shape == (1, 4, 16) and len(fa2_calls) == 1 and fa2_calls[0] == "flash_attention_2"

    # 3. Guard matrix on real _can_use_hopper_fa3_for_qwen3_5 (CPU tensors always refused).
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, object(), 0.0, {})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.1, {})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {TREE_ATTENTION_KEY: {}})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {"softcap": 50.0})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {"sliding_window": 128})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {"s_aux": torch.zeros(2)})
    assert not qwen3_5._can_use_hopper_fa3_for_qwen3_5(attn, x, None, 0.0, {"output_attentions": True})


def test_rebind_swiglu_mlps_and_qwen3_attention_packed_lora_integration(monkeypatch):
    def _wrap_lora(linear: nn.Linear) -> peft_lora_layer.Linear:
        linear.weight.requires_grad_(False)
        cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0)
        mod = peft_lora_layer.Linear(linear, adapter_name="default", config=cfg, r=4, lora_alpha=8, lora_dropout=0.0)
        with torch.no_grad():
            mod.lora_A["default"].weight.normal_(0.0, 0.1)
            mod.lora_B["default"].weight.normal_(0.0, 0.1)
        return mod

    class LigerSwiGLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(16, 32, bias=False)
            self.up_proj = nn.Linear(16, 32, bias=False)
            self.down_proj = nn.Linear(32, 16, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class Qwen3_5MoeMLP(nn.Module):
        def __init__(self, act_fn):
            super().__init__()
            self.gate_proj = nn.Linear(16, 24, bias=False)
            self.up_proj = nn.Linear(16, 24, bias=False)
            self.down_proj = nn.Linear(24, 16, bias=False)
            self.act_fn = act_fn

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen3")
            self.mlp_liger = LigerSwiGLUMLP()
            self.mlp_silu = Qwen3_5MoeMLP(nn.SiLU())
            self.mlp_gelu = Qwen3_5MoeMLP(nn.GELU())
            self.mlp_hooked = LigerSwiGLUMLP()
            self.mlp_hooked.register_forward_hook(lambda m, inp, out: out)

    m = _Model()
    rebind_qwen3_5_and_qwen3_norms(m)
    assert "forward" in m.mlp_liger.__dict__
    assert "forward" in m.mlp_silu.__dict__
    assert "forward" not in m.mlp_gelu.__dict__
    assert "forward" not in m.mlp_hooked.__dict__

    # Simulate PEFT wrapping AFTER finalize_loaded_model -> rebound forward survives and packs frozen base weights.
    m.mlp_liger.gate_proj = _wrap_lora(m.mlp_liger.gate_proj)
    m.mlp_liger.up_proj = _wrap_lora(m.mlp_liger.up_proj)
    m.mlp_liger.down_proj = _wrap_lora(m.mlp_liger.down_proj)
    x = torch.randn(2, 4, 16, requires_grad=True)
    y = m.mlp_liger(x)
    y.sum().backward()
    assert getattr(m.mlp_liger, "_halo_packed_gate_up", None) is not None
    assert (
        m.mlp_liger.gate_proj.get_base_layer().weight.untyped_storage().data_ptr()
        == m.mlp_liger.up_proj.get_base_layer().weight.untyped_storage().data_ptr()
    )

    # Verify Qwen3Attention patched forward uses packed QKV LoRA and calls qwen3_modeling.apply_rotary_pos_emb.
    rope_seen: list[str] = []
    monkeypatch.setattr(
        qwen3_5.qwen3_modeling,
        "apply_rotary_pos_emb",
        lambda q, k, cos, sin: (rope_seen.append("called") or q, k),
    )
    monkeypatch.setattr(
        qwen3_5.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default: lambda mod, q, k, v, mask, **kw: (q.transpose(1, 2).contiguous(), None),
    )

    class _FakeQwen3Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(_attn_implementation="eager")
            self.layer_idx = 0
            self.head_dim = 8
            self.scaling = 8**-0.5
            self.attention_dropout = 0.0
            self.sliding_window = None
            self.q_proj = _wrap_lora(nn.Linear(16, 16, bias=False))
            self.k_proj = _wrap_lora(nn.Linear(16, 8, bias=False))
            self.v_proj = _wrap_lora(nn.Linear(16, 8, bias=False))
            self.o_proj = _wrap_lora(nn.Linear(16, 16, bias=False))
            self.q_norm = lambda t: t
            self.k_norm = lambda t: t

    q3_attn = _FakeQwen3Attn()
    q3_fwd = qwen3_5._build_fused_qwen3_attn_forward(lambda *a, **kw: None)
    out, _ = q3_fwd(
        q3_attn, torch.randn(1, 3, 16, requires_grad=True), (torch.ones(1, 3, 8), torch.zeros(1, 3, 8)), None
    )
    assert out.shape == (1, 3, 16)
    assert rope_seen == ["called"]
    assert getattr(q3_attn, "_halo_packed_qkv", None) is not None


@pytest.mark.parametrize("act_dtype,w_dtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)])
def test_fused_overlap_shared_expert_matches_reference_and_preserves_deadlock_free_backward_order(act_dtype, w_dtype):
    torch.manual_seed(77)
    bsz, seq, dim, inter = 2, 6, 32, 24
    x0 = torch.randn(bsz, seq, dim, dtype=act_dtype) * 0.5
    gw0 = torch.randn(inter, dim, dtype=w_dtype) * 0.1
    uw0 = torch.randn(inter, dim, dtype=w_dtype) * 0.1
    dw0 = torch.randn(dim, inter, dtype=w_dtype) * 0.1
    sg0 = torch.randn(1, dim, dtype=w_dtype) * 0.1
    dy = torch.randn(bsz, seq, dim, dtype=act_dtype) * 0.5

    x_f = x0.clone().requires_grad_(True)
    gw_f, uw_f, dw_f, sg_f = (t.clone().requires_grad_(True) for t in (gw0, uw0, dw0, sg0))
    y_f = qwen3_5._FusedOverlapSharedExpertFunction.apply(x_f, gw_f, uw_f, dw_f, sg_f, None, None)
    (y_f * dy).sum().backward()

    x_r = x0.clone().requires_grad_(True)
    gw_r, uw_r, dw_r, sg_r = (t.clone().requires_grad_(True) for t in (gw0, uw0, dw0, sg0))
    u1_r = F.linear(x_r, gw_r.to(act_dtype))
    u2_r = F.linear(x_r, uw_r.to(act_dtype))
    se_r = F.linear(F.silu(u1_r) * u2_r, dw_r.to(act_dtype))
    y_r = (se_r.float() * torch.sigmoid(F.linear(x_r, sg_r.to(act_dtype)).float())).to(act_dtype)
    (y_r * dy).sum().backward()

    tol = 2e-2 if act_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y_f, y_r, rtol=tol, atol=tol)
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gw_f.grad, gw_r.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(uw_f.grad, uw_r.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(dw_f.grad, dw_r.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(sg_f.grad, sg_r.grad, rtol=tol, atol=tol)
    assert gw_f.grad.dtype == w_dtype and dw_f.grad.dtype == w_dtype and sg_f.grad.dtype == w_dtype

    # Empty batch check.
    x_empty = torch.empty((0, seq, dim), dtype=act_dtype, requires_grad=True)
    y_empty = qwen3_5._FusedOverlapSharedExpertFunction.apply(x_empty, gw0, uw0, dw0, sg0, None, None)
    assert y_empty.shape == (0, seq, dim)

    # Deadlock-free Case B backward ordering: shared_bwd + shared AccumulateGrad MUST run strictly BEFORE routed
    # DeepEP combine_bwd + router AccumulateGrad (guaranteed by sequence_nr(shared) > sequence_nr(routed)).
    events: list[str] = []
    w_router = torch.randn(dim, dim, requires_grad=True)
    w_router.register_post_accumulate_grad_hook(lambda _p: events.append("acc_router"))
    gw_ord = gw0.float().clone().requires_grad_(True)
    uw_ord = uw0.float().clone().requires_grad_(True)
    dw_ord = dw0.float().clone().requires_grad_(True)
    sg_ord = sg0.float().clone().requires_grad_(True)
    sg_ord.register_post_accumulate_grad_hook(lambda _p: events.append("acc_shared"))

    class _FakeCombine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t.clone()

        @staticmethod
        def backward(ctx, g):
            events.append("combine_bwd")
            return g

    x_ord = x0.float().clone().requires_grad_(True)
    routed = _FakeCombine.apply(F.linear(x_ord, w_router))
    shared = qwen3_5._FusedOverlapSharedExpertFunction.apply(x_ord, gw_ord, uw_ord, dw_ord, sg_ord, None, None)
    (routed + shared).sum().backward()
    assert events.index("acc_shared") < events.index("combine_bwd") < events.index("acc_router"), events


def test_liger_qwen3_moe_swiglu_rebind_and_decoder_layer_patches():
    class LigerQwen3MoeSwiGLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 12, bias=False)
            self.up_proj = nn.Linear(8, 12, bias=False)
            self.down_proj = nn.Linear(12, 8, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen3_5_moe")
            self.shared_expert = LigerQwen3MoeSwiGLUMLP()

    m = _Wrap()
    assert qwen3_5._is_rebindable_swiglu_mlp(m.shared_expert)
    qwen3_5.rebind_qwen3_5_and_qwen3_norms(m)
    assert isinstance(m.shared_expert.forward, functools.partial)
    assert m.shared_expert.forward.func is qwen3_5._fused_swiglu_mlp_forward


def test_qwen3_split_subgraphs_parity_and_static_graph_guards(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(77)
    cfg = qwen3_cfg.Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
    )
    cfg._attn_implementation = "eager"
    layer = qwen3_modeling.Qwen3DecoderLayer(cfg, layer_idx=0)
    assert qwen3_5._supports_qwen3_static_graphs([layer])

    # Custom extra parameter on layer must fail _supports_qwen3_static_graphs cleanly.
    layer_extra = qwen3_modeling.Qwen3DecoderLayer(cfg, layer_idx=0)
    layer_extra.extra_p = nn.Parameter(torch.zeros(1))
    assert not qwen3_5._supports_qwen3_static_graphs([layer_extra])

    # Parity of _run_qwen3_attn_pre + eager attention + _run_qwen3_post_attn_mlp vs stock Qwen3DecoderLayer.
    bsz, seq_len = 2, 7
    x0 = torch.randn(bsz, seq_len, 32)
    angles = torch.randn(1, seq_len, 4)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

    x_ref = x0.clone().requires_grad_(True)
    y_ref = layer(x_ref, position_embeddings=(cos, sin))
    y_ref.sum().backward()
    ref_grads = {n: p.grad.clone() for n, p in layer.named_parameters()}
    x_ref_grad = x_ref.grad.clone()

    layer.zero_grad(set_to_none=True)
    x_got = x0.clone().requires_grad_(True)
    q_bshd, k_bshd, v_bshd = qwen3_5._run_qwen3_attn_pre(layer, x_got, cos, sin)
    attn_out, _ = qwen3_modeling.eager_attention_forward(
        layer.self_attn,
        q_bshd.transpose(1, 2),
        k_bshd.transpose(1, 2),
        v_bshd.transpose(1, 2),
        attention_mask=None,
        scaling=layer.self_attn.scaling,
    )
    y_got = qwen3_5._run_qwen3_post_attn_mlp(layer, x_got, attn_out)
    y_got.sum().backward()

    torch.testing.assert_close(y_got, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_got.grad, x_ref_grad, atol=1e-5, rtol=1e-5)
    for n, p in layer.named_parameters():
        torch.testing.assert_close(p.grad, ref_grads[n], atol=1e-5, rtol=1e-5)

    # _can_use_direct_bshd_fa_for_qwen3 rejects CPU, eager, tree attention, and custom monkeypatched registries.
    assert not qwen3_5._can_use_direct_bshd_fa_for_qwen3(layer.self_attn, x0, None, {})
    assert not qwen3_5._can_use_direct_bshd_fa_for_qwen3(layer.self_attn, x0, None, {TREE_ATTENTION_KEY: object()})
    # Wrapped PositionIdsInjectingRegistry unwraps cleanly to transformers.integrations.flash_attention_forward.
    wrapped_reg = PositionIdsInjectingRegistry(qwen3_modeling.ALL_ATTENTION_FUNCTIONS)
    monkeypatch.setattr(qwen3_modeling, "ALL_ATTENTION_FUNCTIONS", wrapped_reg)
    iface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface("flash_attention_2", None)
    assert inspect.unwrap(iface) is qwen3_5.fa_integrations.flash_attention_forward


def test_is_plain_uniform_causal_batch_and_split_sandwich_shared_expert_parity():
    cfg = qwen3_cfg.Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
    )
    layers = [qwen3_modeling.Qwen3DecoderLayer(cfg, layer_idx=i) for i in range(2)]

    # Accepts plain causal: None mask, all-ones 2D mask, monotonic 0..S-1 position_ids, uniform cu_seq_lens_q.
    assert qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, None, None, {})
    assert qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, torch.ones((2, 8), dtype=torch.long), None, {})
    mono_pos = torch.arange(8, dtype=torch.long).unsqueeze(0).expand(2, 8)
    assert qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, None, mono_pos, {})
    cu_uniform = torch.tensor([0, 8, 16], dtype=torch.int32)
    assert qwen3_5._is_plain_uniform_causal_batch(
        layers, 2, 8, None, mono_pos, {"cu_seq_lens_q": cu_uniform, "max_length_q": 8}
    )
    # Distinct cloned cu_seq_lens_q / cu_seq_lens_k (produced by Trainer._prepare_inputs .to(device) per key) + 2D ones.
    cu_q_1 = torch.tensor([0, 8], dtype=torch.int32)
    cu_k_1 = cu_q_1.clone()
    assert cu_q_1 is not cu_k_1
    assert qwen3_5._is_plain_uniform_causal_batch(
        layers,
        1,
        8,
        torch.ones((1, 8), dtype=torch.long),
        None,
        {"cu_seq_lens_q": cu_q_1, "cu_seq_lens_k": cu_k_1, "max_length_q": 8, "max_length_k": torch.tensor(8)},
    )
    # Rejects distinct cu_seq_lens_k with mismatched boundaries or mismatched tensor max_length_k.
    assert not qwen3_5._is_plain_uniform_causal_batch(
        layers,
        1,
        8,
        None,
        None,
        {"cu_seq_lens_q": cu_q_1, "cu_seq_lens_k": torch.tensor([0, 7], dtype=torch.int32), "max_length_q": 8},
    )
    assert not qwen3_5._is_plain_uniform_causal_batch(
        layers,
        1,
        8,
        None,
        None,
        {"cu_seq_lens_q": cu_q_1, "cu_seq_lens_k": cu_k_1, "max_length_k": torch.tensor(7)},
    )

    # Rejects padding zeros, packed doc resets, non-uniform cu_seq_lens_q, tree attention, sliding window, dropout.
    padded_mask = torch.ones((2, 8), dtype=torch.long)
    padded_mask[1, 7] = 0
    assert not qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, padded_mask, None, {})
    packed_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)
    assert not qwen3_5._is_plain_uniform_causal_batch(layers, 1, 8, None, packed_pos, {})
    cu_packed = torch.tensor([0, 5, 8], dtype=torch.int32)
    assert not qwen3_5._is_plain_uniform_causal_batch(layers, 1, 8, None, None, {"cu_seq_lens_q": cu_packed})
    assert not qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, None, None, {TREE_ATTENTION_KEY: object()})
    assert not qwen3_5._is_plain_uniform_causal_batch(layers, 2, 8, None, None, {"sliding_window": 4})

    # Split-Sandwich Shared-Expert parity (precomputed first half [:n0] + second half [n0:]) vs eager reference!
    torch.manual_seed(91)
    bsz, seq, dim, inter = 2, 10, 32, 24
    x0 = torch.randn(bsz, seq, dim, dtype=torch.bfloat16) * 0.4
    gw0 = torch.randn(inter, dim, dtype=torch.float32) * 0.1
    uw0 = torch.randn(inter, dim, dtype=torch.float32) * 0.1
    dw0 = torch.randn(dim, inter, dtype=torch.float32) * 0.1
    sg0 = torch.randn(1, dim, dtype=torch.float32) * 0.1
    dy = torch.randn(bsz, seq, dim, dtype=torch.bfloat16) * 0.4

    x_s = x0.clone().requires_grad_(True)
    gw_s, uw_s, dw_s, sg_s = (t.clone().requires_grad_(True) for t in (gw0, uw0, dw0, sg0))
    half0 = qwen3_5._launch_shared_expert_first_half(
        x_s, gw_s, uw_s, dw_s, sg_s, n0=9, side_stream=None, ready_event=None
    )
    y_s = qwen3_5._FusedOverlapSharedExpertFunction.apply(x_s, gw_s, uw_s, dw_s, sg_s, None, None, half0)
    (y_s * dy).sum().backward()

    x_r = x0.clone().requires_grad_(True)
    gw_r, uw_r, dw_r, sg_r = (t.clone().requires_grad_(True) for t in (gw0, uw0, dw0, sg0))
    y_r = qwen3_5._FusedOverlapSharedExpertFunction.apply(x_r, gw_r, uw_r, dw_r, sg_r, None, None, None)
    (y_r * dy).sum().backward()

    torch.testing.assert_close(y_s, y_r, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(x_s.grad, x_r.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(gw_s.grad, gw_r.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(uw_s.grad, uw_r.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(dw_s.grad, dw_r.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(sg_s.grad, sg_r.grad, atol=1e-3, rtol=1e-3)


def test_patch_grad_norm_and_expert_divide_hooks_and_guards(monkeypatch: pytest.MonkeyPatch):
    # Ensure hooks are installed idempotently.
    qwen_gradients.install_qwen_gradients()
    assert getattr(gc_mod.local_grad_norm_sq, qwen_gradients._FUSED_GRAD_NORM_ATTR, False)
    assert getattr(gs_mod.GradientSyncMixin._run_deferred_grad_sweep, qwen_gradients._DEFER_EXPERT_DIV_ATTR, False)

    torch.manual_seed(101)
    p_exp = nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_dense = nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_exp.grad = torch.randn(32, dtype=torch.float32)
    p_dense.grad = torch.randn(32, dtype=torch.float32)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen3_5_moe")
            self.p_exp = p_exp
            self.p_dense = p_dense

    model = _DummyModel()
    opt = AdamWBF16(
        [{"params": [p_exp, p_dense], "param_names": ["e", "d"], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8}],
        use_triton=False,
    )
    ep_cfg = types.SimpleNamespace(
        runs_post_backward_sweep=True,
        sweep_reduces_across_replicas=False,
        stage_world_size=8,
        expert_tp_size=1,
        expert_lora=None,
        dispatch_ep_group=None,
    )

    class _DummyTrainer(gc_mod.GradientClippingMixin, gs_mod.GradientSyncMixin):
        def __init__(self):
            self.model = model
            self.optimizer = opt
            self._ep_config = ep_cfg
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._pp_chain_group = None
            self._pp_stage_group = None
            self.state = types.SimpleNamespace(global_step=1)
            self.callback_handler = types.SimpleNamespace(callbacks=[])
            self._qwen3_5_defer_expert_divide_active = True

        def _top_level_model(self):
            return self.model

        def _get_sharded_expert_param_ids(self):
            return {id(p_exp)}

        def _tp_sharded_plain_param_ids(self):
            return set()

        def _classify_deferred_params(self, _cfg):
            return [p_exp], [], []

    trainer = _DummyTrainer()
    # Eligible single-group EP=8 defers divisor to AdamWBF16 and scales only expert norm^2 by (1/8)^2!
    assert qwen_gradients._qwen3_5_deferrable_expert_optimizer(trainer, ep_cfg, [p_exp], 8) is opt
    # Non-power-of-two divisor (6) or external pre-optimizer callback must refuse cleanly!
    assert qwen_gradients._qwen3_5_deferrable_expert_optimizer(trainer, ep_cfg, [p_exp], 6) is None

    class _ExtCb(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            return control

    trainer.callback_handler.callbacks = [_ExtCb()]
    assert qwen_gradients._qwen3_5_deferrable_expert_optimizer(trainer, ep_cfg, [p_exp], 8) is None
    trainer.callback_handler.callbacks = []

    monkeypatch.setattr(gc_mod, "current_device", lambda: torch.device("cpu"))
    raw_exp_grad = p_exp.grad.clone()
    trainer._run_deferred_grad_sweep()
    # Expert grad was NOT modified in place; divisor=8 was deferred to optimizer!
    assert torch.equal(p_exp.grad, raw_exp_grad)
    assert opt._grad_divisors == {id(p_exp): 8.0}

    # Global norm with deferred expert divisor MUST match eager (grad / 8) global norm!
    got_norm = trainer._compute_global_grad_norm([p_exp, p_dense])
    expected_norm = torch.sqrt((raw_exp_grad / 8.0).pow(2).sum() + p_dense.grad.pow(2).sum())
    torch.testing.assert_close(got_norm, expected_norm, atol=1e-5, rtol=1e-5)


def test_run_qwen3_5_ep_moe_overlap_uses_split_sandwich_only_outside_recompute_scope(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    class _MockEPMoE(EPSharedExpertsMoELayerBase):
        _shared_expert_attr = "shared_expert"

        def __init__(self):
            nn.Module.__init__(self)
            self.ep_size = 8
            self.experts_per_rank = 4
            self.expert_tp_size = 1
            self._use_grouped_mm = True
            self._lowp = None
            self._expert_lora_attrs = frozenset()
            self._fused_glu_mul = qwen3_5.GluCombine.silu()
            self.gate_up_proj = nn.Parameter(torch.zeros((4, 32, 32), dtype=torch.bfloat16))
            self.down_proj = nn.Parameter(torch.zeros((4, 16, 32), dtype=torch.bfloat16))
            self.shared_expert = nn.Module()
            self.shared_expert.gate_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            self.shared_expert.up_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            self.shared_expert.down_proj = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
            self.shared_expert.act_fn = nn.SiLU()
            self.shared_expert_gate = nn.Linear(32, 1, bias=False, dtype=torch.bfloat16)
            self.dispatcher = types.SimpleNamespace(_noop=False, _ensure_buffer=lambda n, k: calls.append("ensure"))
            self._capture_routing = False

        def _route_hidden_states(self, flat):
            return torch.zeros((flat.shape[0], 2), dtype=torch.long), torch.full((flat.shape[0], 2), 0.5)

        def _warm_expert_kernels(self, *_a):
            calls.append("warm")

        def _record_expert_load(self, *_a):
            calls.append("load")

        def _rank_uniform_dispatch_input(self, flat, _w):
            return flat

        def _shared_expert_output(self, h):
            return torch.zeros_like(h)

    moe = _MockEPMoE()
    x = _as_fake_cuda(torch.zeros((1, 64, 32), dtype=torch.bfloat16))
    monkeypatch.setattr(_MockEPMoE, "shared_overlap_enabled", False)
    monkeypatch.setattr(qwen3_5, "supports_qwen3_5_sonic_moe", lambda m, f: True)
    monkeypatch.setattr(
        qwen3_5,
        "qwen3_5_split_sandwich_moe_forward",
        lambda flat_in, *_a, **_kw: calls.append("split_sandwich") or torch.zeros_like(flat_in),
    )
    monkeypatch.setattr(
        qwen3_5,
        "_run_qwen3_5_routed_dispatch_compute_combine",
        lambda m, flat, *_a, **_kw: calls.append("fallback_routed") or torch.zeros_like(flat),
    )

    # Outside RecomputeScope (Tier-0 / Tier-1): activates 4/4 Split-Sandwich!
    out1 = qwen3_5._run_qwen3_5_ep_moe_overlap(moe, x)
    assert out1.shape == (1, 64, 32)
    assert calls == ["warm", "load", "ensure", "split_sandwich"]

    # Inside RecomputeScope (Tier-F / Tier-2): MUST bypass Split-Sandwich cleanly so RecomputeScope replay works!
    calls.clear()
    monkeypatch.setenv("HALO_EP_SHARED_DUAL_STREAM", "0")
    scope_stack = _stack()
    scope_stack.append(RecomputeScope())
    try:
        out2 = qwen3_5._run_qwen3_5_ep_moe_overlap(moe, x)
    finally:
        scope_stack.pop()
    assert out2.shape == (1, 64, 32)
    assert calls == ["fallback_routed"]


def test_coalesced_ep_allreduce_bucketing_monotonic_order_and_exact_parity(monkeypatch: pytest.MonkeyPatch):
    """Verify ``install_coalesced_ep_allreduce`` replaces per-param hooks with reverse-layer 4-layer async buckets,
    preserves strict monotonic collective enqueue order even under out-of-order grad arrival, respects
    ``should_sync_gradients()=False``, and produces exact ``SUM / divisor`` parity across FP32 & BF16 params."""
    monkeypatch.setenv("HALO_COALESCED_EP_ALLREDUCE", "1")
    sync_flag = [True]
    monkeypatch.setattr(ep_grad_sync, "should_sync_gradients", lambda: sync_flag[0])

    removed_old: list[int] = []

    class _DummyHandle:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def remove(self) -> None:
            removed_old.append(self._idx)

    ep_cfg = types.SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        dp_scope_group="mock_group",
        stage_world_size=8,
        fp32_grad_reduce=True,
    )

    class _MockMoE(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.ep_config = ep_cfg
            self.gate = nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
            self.shared_g = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
            self.shared_u = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
            self.shared_d = nn.Parameter(torch.randn(8, 4, dtype=torch.bfloat16))
            self._grad_sync_hooks = [_DummyHandle(layer_idx * 4 + k) for k in range(4)]

        def _dp_averaged_named_params(self):
            return [
                ("gate", self.gate),
                ("shared_g", self.shared_g),
                ("shared_u", self.shared_u),
                ("shared_d", self.shared_d),
            ]

    class _MockLayer(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.mlp = _MockMoE(layer_idx)

    class _MockBackbone(nn.Module):
        def __init__(self, n_layers: int = 8) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MockLayer(i) for i in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for ly in self.layers:
                m = ly.mlp
                h = h + (h @ m.gate.t()) @ m.gate + (h.bfloat16() @ m.shared_g.t()).float() @ m.shared_g.float()
                h = h + (h.bfloat16() @ m.shared_u.t()).float() @ m.shared_u.float()
                h = h + (h.bfloat16() @ m.shared_d).float() @ m.shared_d.float().t()
            return h

    backbone = _MockBackbone(8)
    ar_calls: list[tuple[int, torch.dtype]] = []

    def _mock_all_reduce(flat_buf: torch.Tensor, op, group, async_op=True):
        assert group == "mock_group"
        assert async_op is True
        ar_calls.append((int(flat_buf.numel()), flat_buf.dtype))
        # Simulate 8 ranks holding identical gradients -> SUM multiplies by 8; coordinator divides by 8 -> exact identity!
        flat_buf.mul_(4.0)  # net scale = 4/8 = 0.5x so we verify exact scaling!
        return types.SimpleNamespace(wait=lambda: None)

    coord = ep_grad_sync.install_coalesced_ep_allreduce(backbone, layers_per_bucket=4, all_reduce_fn=_mock_all_reduce)
    assert coord is not None
    assert len(removed_old) == 32
    # 8 layers / 4 layers per bucket = 2 chunks × 2 dtypes (bf16 + fp32) = 4 coalesced buckets (down from 32 hooks!).
    assert len(coord.buckets) == 4

    # 1. Non-sync microstep (should_sync_gradients()=False): ZERO AllReduce calls!
    sync_flag[0] = False
    x = torch.randn(2, 8)
    backbone(x).sum().backward()
    ep_grad_sync.flush_coalesced_ep_allreduce(backbone)
    assert len(ar_calls) == 0
    ref_grads = [p.grad.clone() for ly in backbone.layers for _, p in ly.mlp._dp_averaged_named_params()]
    for ly in backbone.layers:
        for _, p in ly.mlp._dp_averaged_named_params():
            p.grad = None

    # 2. Sync microstep: all 32 params coalesced into 4 FP32 AllReduce calls with exact 4/8 = 0.5x scaling!
    sync_flag[0] = True
    backbone(x).sum().backward()
    ep_grad_sync.flush_coalesced_ep_allreduce(backbone)
    assert len(ar_calls) == 4
    assert all(dt == torch.float32 for _, dt in ar_calls)
    for ref_g, (_, p) in zip(
        ref_grads, [item for ly in backbone.layers for item in ly.mlp._dp_averaged_named_params()], strict=True
    ):
        assert p.grad is not None
        torch.testing.assert_close(p.grad.float(), ref_g.float() * 0.5, rtol=1e-2, atol=1e-2)

    # 3. Verify strict monotonic bucket order even if bucket 1 finishes before bucket 0!
    ar_order: list[int] = []

    def _tracking_ar(flat_buf: torch.Tensor, op, group, async_op=True):
        ar_order.append(int(flat_buf.numel()))
        return types.SimpleNamespace(wait=lambda: None)

    coord._all_reduce_fn = _tracking_ar
    # Manually fire bucket 1 params first, then bucket 0 params -> bucket 1 MUST wait until bucket 0 launches!
    b0_params = coord.buckets[0]
    b1_params = coord.buckets[1]
    for p in b1_params:
        p.grad = torch.ones_like(p)
        coord.on_param_grad(1, p)
    assert len(ar_order) == 0  # blocked on bucket 0!
    for p in b0_params:
        p.grad = torch.ones_like(p)
        coord.on_param_grad(0, p)
    # Now BOTH bucket 0 and bucket 1 launched in exact order [b0, b1]!
    assert len(ar_order) == 2
    assert ar_order == [sum(p.numel() for p in b0_params), sum(p.numel() for p in b1_params)]
    coord.flush()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
