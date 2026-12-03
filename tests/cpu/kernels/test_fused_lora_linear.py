#!/usr/bin/env python
"""Forward/backward parity, gradcheck, dropout, and strict guard tests for zero-cast BF16 ``fused_lora_linear``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fused_lora_linear import _FusedLoRALinear, fused_lora_linear, fused_lora_linear_supported

_SEED = 2026


def _reference_bf16_lora(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    out = F.linear(x, base_weight, base_bias)
    w_a = weight_a.to(x.dtype)
    w_b = weight_b.to(x.dtype)
    delta = F.linear(F.linear(x, w_a), w_b) * scaling
    return out + delta


@pytest.mark.parametrize("shape", [(4, 32), (2, 7, 32), (0, 32)], ids=["2d", "3d", "empty_rows"])
@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["bf16_adapter", "fp32_adapter"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["no_bias", "with_bias"])
@pytest.mark.parametrize("scaling", [0.0, 1.0, 2.0], ids=["scale0", "scale1", "scale2"])
def test_fused_lora_linear_matches_reference_fwd_and_bwd(shape, adapter_dtype, has_bias, scaling):
    gen = torch.Generator().manual_seed(_SEED + len(shape) + int(has_bias))
    in_features, out_features, rank = shape[-1], 48, 8

    x0 = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
    base_w = torch.randn(out_features, in_features, generator=gen, dtype=torch.bfloat16)
    base_b = torch.randn(out_features, generator=gen, dtype=torch.bfloat16) if has_bias else None
    wa0 = (torch.randn(rank, in_features, generator=gen) * 0.1).to(adapter_dtype)
    wb0 = (torch.randn(out_features, rank, generator=gen) * 0.1).to(adapter_dtype)

    x_f = x0.clone().requires_grad_(True)
    wa_f = wa0.clone().requires_grad_(True)
    wb_f = wb0.clone().requires_grad_(True)
    y_f = fused_lora_linear(x_f, base_w, base_b, wa_f, wb_f, scaling, dropout_p=0.0, training=True)

    x_r = x0.clone().requires_grad_(True)
    wa_r = wa0.clone().requires_grad_(True)
    wb_r = wb0.clone().requires_grad_(True)
    y_r = _reference_bf16_lora(x_r, base_w, base_b, wa_r, wb_r, scaling)

    assert y_f.shape == y_r.shape and y_f.dtype == torch.bfloat16
    torch.testing.assert_close(y_f, y_r, rtol=2e-2, atol=2e-2)

    grad_out = torch.randn(y_f.shape, generator=gen, dtype=torch.bfloat16)
    y_f.backward(grad_out)
    y_r.backward(grad_out)

    assert x_f.grad.dtype == torch.bfloat16
    assert wa_f.grad.dtype == adapter_dtype
    assert wb_f.grad.dtype == adapter_dtype
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wa_f.grad, wa_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wb_f.grad, wb_r.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dropout_p", [0.0, 0.25], ids=["no_dropout", "dropout_0.25"])
def test_fused_lora_linear_passes_float64_gradcheck(dropout_p):
    gen = torch.Generator().manual_seed(_SEED + 17)
    x = torch.randn(2, 5, 6, generator=gen, dtype=torch.float64, requires_grad=True)
    base_w = torch.randn(8, 6, generator=gen, dtype=torch.float64)
    base_b = torch.randn(8, generator=gen, dtype=torch.float64)
    w_a = torch.randn(3, 6, generator=gen, dtype=torch.float64, requires_grad=True)
    w_b = torch.randn(8, 3, generator=gen, dtype=torch.float64, requires_grad=True)

    def fn(x_i, wa_i, wb_i):
        # Fix the RNG draw per eval so finite differences probe the exact same dropout mask.
        torch.manual_seed(_SEED + 55)
        return _FusedLoRALinear.apply(x_i, base_w, base_b, wa_i, wb_i, 1.5, dropout_p, True)

    assert torch.autograd.gradcheck(fn, (x, w_a, w_b), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_fused_lora_linear_partial_needs_input_grad_and_eval_dropout():
    gen = torch.Generator().manual_seed(_SEED + 33)
    x = torch.randn(3, 16, generator=gen, dtype=torch.bfloat16)  # frozen input (e.g., first layer)
    base_w = torch.randn(24, 16, generator=gen, dtype=torch.bfloat16)
    w_a = torch.randn(4, 16, generator=gen, dtype=torch.float32, requires_grad=True)
    w_b = torch.randn(24, 4, generator=gen, dtype=torch.float32, requires_grad=True)

    # training=False ignores dropout_p completely and matches exact deterministic reference.
    y = fused_lora_linear(x, base_w, None, w_a, w_b, 2.0, dropout_p=0.5, training=False)
    y_ref = _reference_bf16_lora(x, base_w, None, w_a.detach(), w_b.detach(), 2.0)
    torch.testing.assert_close(y, y_ref, rtol=2e-2, atol=2e-2)

    y.sum().backward()
    assert x.grad is None
    assert w_a.grad is not None and w_a.grad.isfinite().all()
    assert w_b.grad is not None and w_b.grad.isfinite().all()


def test_fused_lora_linear_supported_enforces_strict_guards():
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    base_w = torch.zeros(32, 16, dtype=torch.bfloat16)
    base_b = torch.zeros(32, dtype=torch.bfloat16)
    w_a = torch.zeros(4, 16, dtype=torch.float32, requires_grad=True)
    w_b = torch.zeros(32, 4, dtype=torch.bfloat16, requires_grad=True)

    assert fused_lora_linear_supported(x, base_w, base_b, w_a, w_b, 2.0, 0.0) is True
    assert fused_lora_linear_supported(x, base_w, None, w_a, w_b, 2.0, 0.1) is True

    # Frozen base weight and bias are strictly required.
    assert fused_lora_linear_supported(x, base_w.clone().requires_grad_(True), None, w_a, w_b, 2.0) is False
    assert fused_lora_linear_supported(x, base_w, base_b.clone().requires_grad_(True), w_a, w_b, 2.0) is False
    # Non-bf16 activations or base weights are refused.
    assert fused_lora_linear_supported(x.float(), base_w.float(), None, w_a, w_b, 2.0) is False
    assert fused_lora_linear_supported(x, base_w.float(), None, w_a, w_b, 2.0) is False
    # Tensor subclasses (e.g., DTensor) are refused.

    class _FakeDTensor(torch.Tensor):
        pass

    assert fused_lora_linear_supported(x, base_w.as_subclass(_FakeDTensor), None, w_a, w_b, 2.0) is False
    assert fused_lora_linear_supported(x, base_w, None, w_a.as_subclass(_FakeDTensor), w_b, 2.0) is False
    # Invalid dropout or shapes are refused.
    assert fused_lora_linear_supported(x, base_w, None, w_a, w_b, 2.0, 1.0) is False
    assert fused_lora_linear_supported(x, base_w, None, w_a, w_b, 2.0, -0.1) is False
    assert fused_lora_linear_supported(x[:, :8], base_w, None, w_a, w_b, 2.0) is False
    assert fused_lora_linear_supported(x, base_w, None, w_a, w_b, torch.tensor(2.0)) is False

    with pytest.raises(ValueError, match="frozen bf16 base weights"):
        fused_lora_linear(x, base_w.clone().requires_grad_(True), None, w_a, w_b, 2.0)


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["bf16_adapter", "fp32_adapter"])
def test_fused_lora_linear_dropout_training_matches_reference_fwd_and_bwd(adapter_dtype):
    """Training dropout matches ``torch.native_dropout`` forward and folds ``dx_base + dx_lora`` accurately."""
    gen = torch.Generator().manual_seed(_SEED + 71)
    x0 = torch.randn(2, 9, 32, generator=gen, dtype=torch.bfloat16)
    base_w = torch.randn(48, 32, generator=gen, dtype=torch.bfloat16)
    base_b = torch.randn(48, generator=gen, dtype=torch.bfloat16)
    wa0 = (torch.randn(8, 32, generator=gen) * 0.1).to(adapter_dtype)
    wb0 = (torch.randn(48, 8, generator=gen) * 0.1).to(adapter_dtype)
    grad_out = torch.randn(2, 9, 48, generator=gen, dtype=torch.bfloat16)
    scaling, dropout_p = 2.0, 0.25

    x_f = x0.clone().requires_grad_(True)
    wa_f = wa0.clone().requires_grad_(True)
    wb_f = wb0.clone().requires_grad_(True)
    torch.manual_seed(_SEED + 99)
    y_f = fused_lora_linear(x_f, base_w, base_b, wa_f, wb_f, scaling, dropout_p=dropout_p, training=True)
    y_f.backward(grad_out)

    x_r = x0.clone().requires_grad_(True)
    wa_r = wa0.clone().requires_grad_(True)
    wb_r = wb0.clone().requires_grad_(True)
    torch.manual_seed(_SEED + 99)
    x_drop, _ = torch.native_dropout(x_r.reshape(-1, 32), dropout_p, True)
    y_r = (
        F.linear(x_r.reshape(-1, 32), base_w, base_b)
        + F.linear(F.linear(x_drop, wa_r.to(torch.bfloat16)), wb_r.to(torch.bfloat16)) * scaling
    ).view_as(y_f)
    y_r.backward(grad_out)

    torch.testing.assert_close(y_f, y_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wa_f.grad, wa_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wb_f.grad, wb_r.grad, rtol=2e-2, atol=2e-2)


def test_fused_lora_linear_reuses_cast_adapter_weights_and_handles_non_contiguous():
    """Backward reuses the bf16 cast adapter weights saved from forward and handles non-contiguous tensors."""
    gen = torch.Generator().manual_seed(_SEED + 109)
    x_raw = torch.randn(3, 32, 6, generator=gen, dtype=torch.bfloat16).transpose(1, 2)
    assert not x_raw.is_contiguous()
    base_w = torch.randn(48, 32, generator=gen, dtype=torch.bfloat16)
    wa = (torch.randn(8, 32, generator=gen) * 0.1).to(torch.float32).requires_grad_(True)
    wb = (torch.randn(48, 8, generator=gen) * 0.1).to(torch.float32).requires_grad_(True)
    x_f = x_raw.clone().requires_grad_(True)

    y_f = fused_lora_linear(x_f, base_w, None, wa, wb, 2.0, dropout_p=0.0, training=True, _validated=True)
    # Autograd node saves cast bf16 w_a_c and w_b_c rather than raw fp32 adapter weights.
    saved = y_f.grad_fn.saved_tensors
    saved_wa, saved_wb = saved[4], saved[5]
    assert saved_wa.dtype == torch.bfloat16 and saved_wb.dtype == torch.bfloat16

    grad_out = torch.randn(3, 48, 6, generator=gen, dtype=torch.bfloat16).transpose(1, 2)
    assert not grad_out.is_contiguous()
    y_f.backward(grad_out)

    x_r = x_raw.clone().requires_grad_(True)
    wa_r = wa.detach().clone().requires_grad_(True)
    wb_r = wb.detach().clone().requires_grad_(True)
    y_r = _reference_bf16_lora(x_r, base_w, None, wa_r, wb_r, 2.0)
    y_r.backward(grad_out)

    torch.testing.assert_close(y_f, y_r, rtol=2e-2, atol=2e-2)
    assert wa.grad.dtype == torch.float32 and wb.grad.dtype == torch.float32
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wa.grad, wa_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(wb.grad, wb_r.grad, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
