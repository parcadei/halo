"""CPU, static-AST, and Triton-interpreted tests for ``halo.kernels.fused_qkv_qk_rope``."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling

from halo.kernels.fused_qkv_qk_rope import (
    _FusedQkvQkNormRopeFunction,
    _supports_triton_fused_qkv_qk_rope,
    fused_qkv_qk_norm_rope,
    warm_fused_qkv_qk_norm_rope_kernels,
)
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "FUSED_QKV_ROPE_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_qkv_qk_rope import fused_qkv_qk_norm_rope_eager, fused_qkv_qk_norm_rope_triton

findings = []
torch.manual_seed(202)
bsz, seq_len, hq, hk, hd = 2, 7, 4, 2, 64
total_d = (hq + 2 * hk) * hd
for broadcast_cos in (False, True):
    for w_rg in (False, True):
        packed0 = torch.randn(bsz, seq_len, total_d, dtype=torch.bfloat16)
        qw0 = torch.randn(hd, dtype=torch.float32) * 0.4 + 1.0
        kw0 = torch.randn(hd, dtype=torch.float32) * 0.4 + 1.0
        cos_b = 1 if broadcast_cos else bsz
        angles = torch.randn(cos_b, seq_len, hd // 2, dtype=torch.float32)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(torch.bfloat16)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(torch.bfloat16)
        dq = torch.randn(bsz, seq_len, hq, hd, dtype=torch.bfloat16)
        dk = torch.randn(bsz, seq_len, hk, hd, dtype=torch.bfloat16)
        dv = torch.randn(bsz, seq_len, hk, hd, dtype=torch.bfloat16)

        p_ref = packed0.clone().requires_grad_(True)
        qw_ref = qw0.clone().requires_grad_(w_rg)
        kw_ref = kw0.clone().requires_grad_(w_rg)
        q_ref, k_ref, v_ref = fused_qkv_qk_norm_rope_eager(
            p_ref, qw_ref, kw_ref, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
        )
        (q_ref * dq).sum().add((k_ref * dk).sum()).add((v_ref * dv).sum()).backward()

        p_tri = packed0.clone().requires_grad_(True)
        qw_tri = qw0.clone().requires_grad_(w_rg)
        kw_tri = kw0.clone().requires_grad_(w_rg)
        q_tri, k_tri, v_tri = fused_qkv_qk_norm_rope_triton(
            p_tri, qw_tri, kw_tri, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
        )
        (q_tri * dq).sum().add((k_tri * dk).sum()).add((v_tri * dv).sum()).backward()

        tag = f"bc={{broadcast_cos}},w_rg={{w_rg}}"
        for name, got, ref, tol in (
            ("q", q_tri, q_ref, 3e-2),
            ("k", k_tri, k_ref, 3e-2),
            ("v", v_tri, v_ref, 2e-2),
            ("dp", p_tri.grad, p_ref.grad, 4e-2),
        ):
            if not torch.allclose(got.float(), ref.float(), atol=tol, rtol=tol):
                err = (got.float() - ref.float()).abs().max().item()
                findings.append(f"{{tag}} {{name}} err={{err:.2e}}")
        if w_rg:
            for name, got, ref in (("dqw", qw_tri.grad, qw_ref.grad), ("dkw", kw_tri.grad, kw_ref.grad)):
                if not torch.allclose(got.float(), ref.float(), atol=6e-2, rtol=6e-2):
                    err = (got.float() - ref.float()).abs().max().item()
                    findings.append(f"{{tag}} {{name}} err={{err:.2e}}")
        elif qw_tri.grad is not None or kw_tri.grad is not None:
            findings.append(f"{{tag}} unexpected norm weight grad")
print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


def _hf_qwen3_reference(
    packed_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = packed_qkv.shape
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    q_raw, k_raw, v_raw = packed_qkv.split((q_dim, kv_dim, kv_dim), dim=-1)

    q_h = q_raw.reshape(bsz, seq_len, num_q_heads, head_dim)
    k_h = k_raw.reshape(bsz, seq_len, num_kv_heads, head_dim)
    v_h = v_raw.reshape(bsz, seq_len, num_kv_heads, head_dim)

    def _norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * w.float()).to(x.dtype)

    q_bhsd = _norm(q_h, q_weight, q_eps).transpose(1, 2)
    k_bhsd = _norm(k_h, k_weight, k_eps).transpose(1, 2)
    q_rot, k_rot = qwen3_modeling.apply_rotary_pos_emb(q_bhsd, k_bhsd, cos, sin)
    return q_rot.transpose(1, 2).contiguous(), k_rot.transpose(1, 2).contiguous(), v_h.contiguous()


@pytest.mark.parametrize("broadcast_cos", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_requires_grad", [False, True])
def test_fused_qkv_qk_norm_rope_matches_hf_qwen3(
    broadcast_cos: bool,
    dtype: torch.dtype,
    w_dtype: torch.dtype,
    w_requires_grad: bool,
) -> None:
    torch.manual_seed(101)
    bsz, seq_len, hq, hk, hd = 2, 13, 8, 4, 64
    total_d = (hq + 2 * hk) * hd
    packed0 = torch.randn(bsz, seq_len, total_d, dtype=dtype)
    qw0 = torch.randn(hd, dtype=w_dtype) * 0.5 + 1.0
    kw0 = torch.randn(hd, dtype=w_dtype) * 0.5 + 1.0
    cos_b = 1 if broadcast_cos else bsz
    angles = torch.randn(cos_b, seq_len, hd // 2, dtype=torch.float32)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)

    dq = torch.randn(bsz, seq_len, hq, hd, dtype=dtype)
    dk = torch.randn(bsz, seq_len, hk, hd, dtype=dtype)
    dv = torch.randn(bsz, seq_len, hk, hd, dtype=dtype)

    p_ref = packed0.clone().requires_grad_(True)
    qw_ref = qw0.clone().requires_grad_(w_requires_grad)
    kw_ref = kw0.clone().requires_grad_(w_requires_grad)
    q_ref, k_ref, v_ref = _hf_qwen3_reference(
        p_ref, qw_ref, kw_ref, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
    )
    (q_ref * dq).sum().add((k_ref * dk).sum()).add((v_ref * dv).sum()).backward()

    p_got = packed0.clone().requires_grad_(True)
    qw_got = qw0.clone().requires_grad_(w_requires_grad)
    kw_got = kw0.clone().requires_grad_(w_requires_grad)
    q_got, k_got, v_got = fused_qkv_qk_norm_rope(
        p_got, qw_got, kw_got, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
    )
    (q_got * dq).sum().add((k_got * dk).sum()).add((v_got * dv).sum()).backward()

    atol = 3e-2 if (dtype == torch.bfloat16 or w_dtype == torch.bfloat16) else 1e-5
    torch.testing.assert_close(q_got, q_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(k_got, k_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(v_got, v_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(p_got.grad, p_ref.grad, atol=atol, rtol=atol)
    if w_requires_grad:
        torch.testing.assert_close(qw_got.grad, qw_ref.grad, atol=atol, rtol=atol)
        torch.testing.assert_close(kw_got.grad, kw_ref.grad, atol=atol, rtol=atol)
    else:
        assert qw_got.grad is None
        assert kw_got.grad is None


def test_fused_qkv_qk_norm_rope_partial_grads_strided_and_guards() -> None:
    torch.manual_seed(7)
    bsz, seq_len, hq, hk, hd = 2, 9, 4, 2, 32
    total_d = (hq + 2 * hk) * hd
    packed0 = torch.randn(bsz, seq_len, total_d)
    qw0 = torch.ones(hd)
    kw0 = torch.ones(hd)
    angles = torch.randn(bsz, seq_len, hd // 2)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

    # Differentiate only Q with a non-contiguous BHSD-transposed upstream gradient.
    p_got = packed0.clone().requires_grad_(True)
    q_got, k_got, v_got = fused_qkv_qk_norm_rope(
        p_got, qw0, kw0, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
    )
    dq_strided = torch.randn(bsz, hq, seq_len, hd).transpose(1, 2)
    assert not dq_strided.is_contiguous()
    q_got.backward(dq_strided)

    p_ref = packed0.clone().requires_grad_(True)
    q_ref, _, _ = _hf_qwen3_reference(p_ref, qw0, kw0, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd)
    q_ref.backward(dq_strided)
    torch.testing.assert_close(p_got.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    # CPU/odd-head_dim guards and CPU warmup no-op.
    assert not _supports_triton_fused_qkv_qk_rope(
        packed0, qw0, kw0, cos, sin, num_q_heads=hq, num_kv_heads=hk, head_dim=hd
    )
    warm_fused_qkv_qk_norm_rope_kernels(hq, hk, hd, torch.bfloat16, torch.bfloat16, torch.device("cpu"))


def test_fused_qkv_qk_norm_rope_triton_ast_guardrails() -> None:
    src = Path(inspect.getsourcefile(_FusedQkvQkNormRopeFunction)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    jit_funcs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            (isinstance(d, ast.Attribute) and d.attr == "jit")
            or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            for d in node.decorator_list
        )
    ]
    assert len(jit_funcs) == 3
    for fn in jit_funcs:
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                loop_var = node.target.id
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "to"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == loop_var
                    ):
                        raise AssertionError(f"Triton 3.6 forbidden loop_var.to() in {fn.name}")


def test_fused_qkv_qk_norm_rope_triton_interpreted_parity() -> None:
    pytest.importorskip("triton")
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
