#!/usr/bin/env python
"""Unit tests for GatedDeltaNet data-movement kernels: single-pass ``split_qkv_contiguous`` (fwd + bwd) and fused
GQA group-sum-and-cast ``gqa_sum_qk_to_dtype``, including interpreted Triton execution."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.gdn_ops import (
    _qkv_row_align,
    _supports_triton_gqa_sum_qk,
    _supports_triton_split_qkv,
    _uniform_row_stride,
    gqa_sum_qk_to_dtype,
    gqa_sum_qk_to_dtype_eager,
    split_qkv_contiguous,
    split_qkv_contiguous_eager,
)
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "GDN_OPS_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.gdn_ops import (
    gqa_sum_qk_to_dtype_eager,
    gqa_sum_qk_to_dtype_triton,
    split_qkv_contiguous_eager,
    split_qkv_contiguous_triton,
)

findings = []
torch.manual_seed(0)

# 1. split_qkv_contiguous: aligned, non-pow2, strided channel-last transpose, partial grads, empty sequence.
for label, shape, kd, vd, hkd, hvd, transposed, active_grads in [
    ("pow2_aligned", (2, 5, 256), 64, 128, 16, 16, False, (True, True, True)),
    ("nonpow2_odd", (1, 7, 304), 96, 112, 16, 16, False, (True, True, True)),
    ("conv1d_transposed", (2, 6, 192), 48, 96, 16, 16, True, (True, True, True)),
    ("partial_dq_only", (1, 5, 160), 48, 64, 16, 16, False, (True, False, False)),
    ("partial_dv_only", (1, 5, 160), 48, 64, 16, 16, False, (False, False, True)),
    ("empty_seq", (1, 0, 256), 64, 128, 16, 16, False, (True, True, True)),
    ("unaligned_stride", (2, 4, 20), 6, 8, 2, 4, False, (True, True, True)),
]:
    b, s, total = shape
    if transposed:
        base = torch.randn(b, total, s, dtype=torch.float32).transpose(1, 2)
    else:
        base = torch.randn(b, s, total, dtype=torch.float32)

    x_t = base.clone().detach().requires_grad_(True)
    qt, kt, vt = split_qkv_contiguous_triton(x_t, kd, vd, hkd, hvd)
    if not (qt.is_contiguous() and kt.is_contiguous() and vt.is_contiguous()):
        findings.append(f"split {{label}} non-contiguous output")

    x_r = base.clone().detach().requires_grad_(True)
    qr, kr, vr = split_qkv_contiguous_eager(x_r, kd, vd, hkd, hvd)

    for name, got, ref in [("q", qt, qr), ("k", kt, kr), ("v", vt, vr)]:
        if not torch.equal(got, ref):
            findings.append(f"split {{label}} {{name}} max_err={{(got - ref).abs().max().item():.2e}}")

    dq = torch.randn_like(qt) if active_grads[0] else None
    dk = torch.randn_like(kt) if active_grads[1] else None
    dv = torch.randn_like(vt) if active_grads[2] else None
    loss_t = sum((t * g).sum() for t, g in ((qt, dq), (kt, dk), (vt, dv)) if g is not None)
    loss_r = sum((t * g).sum() for t, g in ((qr, dq), (kr, dk), (vr, dv)) if g is not None)
    loss_t.backward()
    loss_r.backward()
    if not torch.allclose(x_t.grad, x_r.grad, rtol=1e-5, atol=1e-5):
        findings.append(f"split {{label}} dx max_err={{(x_t.grad - x_r.grad).abs().max().item():.2e}}")

# 2. gqa_sum_qk_to_dtype: group=2/4, pow2 and non-pow2 key_dim, bf16 and fp32, empty sequence.
for label, b, length, heads, group, kdim, dtype in [
    ("g2_d128_bf16", 1, 7, 4, 2, 128, torch.bfloat16),
    ("g4_d96_fp32", 2, 5, 3, 4, 96, torch.float32),
    ("g2_empty_bf16", 1, 0, 4, 2, 64, torch.bfloat16),
]:
    dq_buf = torch.randn(b, length, heads * group, kdim, dtype=dtype)
    dk_buf = torch.randn(b, length, heads * group, kdim, dtype=dtype)
    dq_t, dk_t = gqa_sum_qk_to_dtype_triton(dq_buf, dk_buf, heads, group, dtype, dtype)
    dq_r, dk_r = gqa_sum_qk_to_dtype_eager(dq_buf, dk_buf, heads, group, dtype, dtype)
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    for name, got, ref in [("dq", dq_t, dq_r), ("dk", dk_t, dk_r)]:
        if got.dtype != ref.dtype or got.shape != ref.shape or not torch.allclose(got.float(), ref.float(), rtol=tol, atol=tol):
            err = (got.float() - ref.float()).abs().max().item() if got.numel() else 0.0
            findings.append(f"gqa {{label}} {{name}} max_err={{err:.2e}}")

print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


class _FakeDTensor(torch.Tensor):
    @property
    def _local_tensor(self) -> torch.Tensor:
        return self


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("shape", "key_dim", "value_dim", "head_k_dim", "head_v_dim", "transposed"),
    [
        ((2, 6, 256), 64, 128, 16, 16, False),
        ((1, 7, 304), 96, 112, 16, 16, False),
        ((2, 5, 192), 48, 96, 16, 16, True),
        ((1, 0, 256), 64, 128, 16, 16, False),
    ],
)
def test_split_qkv_contiguous_eager_parity_fwd_and_bwd(
    dtype, shape, key_dim, value_dim, head_k_dim, head_v_dim, transposed
):
    torch.manual_seed(17)
    b, s, total = shape
    if transposed:
        base = torch.randn(b, total, s, dtype=dtype).transpose(1, 2)
    else:
        base = torch.randn(b, s, total, dtype=dtype)

    x_got = base.clone().detach().requires_grad_(True)
    qg, kg, vg = split_qkv_contiguous(x_got, key_dim, value_dim, head_k_dim, head_v_dim)
    assert qg.is_contiguous() and kg.is_contiguous() and vg.is_contiguous()
    assert qg.shape == (b, s, key_dim // head_k_dim, head_k_dim)
    assert kg.shape == (b, s, key_dim // head_k_dim, head_k_dim)
    assert vg.shape == (b, s, value_dim // head_v_dim, head_v_dim)

    x_ref = base.clone().detach().requires_grad_(True)
    qr, kr, vr = split_qkv_contiguous_eager(x_ref, key_dim, value_dim, head_k_dim, head_v_dim)
    assert torch.equal(qg, qr) and torch.equal(kg, kr) and torch.equal(vg, vr)

    dq = torch.randn_like(qg)
    dk = torch.randn_like(kg)
    dv = torch.randn_like(vg)
    ((qg * dq).sum() + (kg * dk).sum() + (vg * dv).sum()).backward()
    ((qr * dq).sum() + (kr * dk).sum() + (vr * dv).sum()).backward()
    torch.testing.assert_close(x_got.grad, x_ref.grad)


def test_split_qkv_contiguous_and_gqa_guards():
    x_cpu = torch.randn(2, 4, 256, dtype=torch.bfloat16)
    assert not _supports_triton_split_qkv(x_cpu, 64, 128, 16, 16)
    assert not _supports_triton_split_qkv(x_cpu.as_subclass(_FakeDTensor), 64, 128, 16, 16)
    assert not _supports_triton_split_qkv(x_cpu, 64, 120, 16, 16)
    assert not _supports_triton_split_qkv(x_cpu, 64, 128, 15, 16)

    # Uniform row stride preserves strided views without copying.
    wide = torch.randn(2, 4, 128)
    left, _ = torch.chunk(wide, 2, dim=-1)
    view, stride = _uniform_row_stride(left)
    assert view.data_ptr() == left.data_ptr() and stride == 128

    # GQA sum parity & guards.
    torch.manual_seed(23)
    for group in (2, 4):
        dq_buf = torch.randn(2, 5, 4 * group, 64, dtype=torch.bfloat16)
        dk_buf = torch.randn(2, 5, 4 * group, 64, dtype=torch.bfloat16)
        assert not _supports_triton_gqa_sum_qk(dq_buf, dk_buf, group, torch.bfloat16, torch.bfloat16)
        dq, dk = gqa_sum_qk_to_dtype(dq_buf, dk_buf, 4, group, torch.bfloat16, torch.bfloat16)
        dq_ref, dk_ref = gqa_sum_qk_to_dtype_eager(dq_buf, dk_buf, 4, group, torch.bfloat16, torch.bfloat16)
        assert torch.equal(dq, dq_ref) and torch.equal(dk, dk_ref)


def test_gdn_ops_triton_kernels_match_eager_interpreted():
    pytest.importorskip("triton")
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


def test_qkv_row_align_guards_16b_and_unaligned_fallback():
    x_bf16 = torch.empty((4, 256), dtype=torch.bfloat16)
    x_fp32 = torch.empty((4, 256), dtype=torch.float32)
    if x_bf16.data_ptr() % 16 == 0:
        assert _qkv_row_align((x_bf16,), (256, 64, 128), 1024) == 8
        assert _qkv_row_align((x_bf16,), (256, 62, 128), 1024) == 1
        assert _qkv_row_align((x_bf16[:, 1:],), (256, 64, 128), 1024) == 1
    if x_fp32.data_ptr() % 16 == 0:
        assert _qkv_row_align((x_fp32,), (256, 64, 128), 1024) == 4
        assert _qkv_row_align((x_fp32,), (256, 62, 128), 1024) == 1
        assert _qkv_row_align((x_fp32[:, 1:],), (256, 64, 128), 1024) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
