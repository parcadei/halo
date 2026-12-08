"""CPU, static-AST, and Triton-interpreted tests for ``halo.kernels.fused_add_rmsnorm``."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from halo.kernels.fused_add_rmsnorm import (
    _FusedAddRMSNormFunction,
    _supports_triton_fused_add_rmsnorm,
    fused_add_rmsnorm,
    warm_fused_add_rmsnorm_kernels,
)
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "FUSED_ADD_RMSNORM_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_add_rmsnorm import fused_add_rmsnorm_eager, fused_add_rmsnorm_triton

findings = []
torch.manual_seed(42)
for zero_centered in (False, True):
    for w_rg in (False, True):
        res0 = torch.randn(2, 5, 48, dtype=torch.bfloat16)
        delta0 = torch.randn(2, 5, 48, dtype=torch.bfloat16)
        w0 = torch.randn(48, dtype=torch.float32) * 0.3
        gh = torch.randn_like(res0)
        gy = torch.randn_like(res0)

        r_ref = res0.clone().requires_grad_(True)
        d_ref = delta0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(w_rg)
        h_ref, y_ref = fused_add_rmsnorm_eager(r_ref, d_ref, w_ref, 1e-6, zero_centered=zero_centered)
        (h_ref * gh + y_ref * gy).sum().backward()

        r_tri = res0.clone().requires_grad_(True)
        d_tri = delta0.clone().requires_grad_(True)
        w_tri = w0.clone().requires_grad_(w_rg)
        h_tri, y_tri = fused_add_rmsnorm_triton(r_tri, d_tri, w_tri, 1e-6, zero_centered=zero_centered)
        (h_tri * gh + y_tri * gy).sum().backward()

        tag = f"zc={{zero_centered}},w_rg={{w_rg}}"
        for name, got, ref, tol in (
            ("h", h_tri, h_ref, 2e-2),
            ("y", y_tri, y_ref, 2e-2),
            ("dr", r_tri.grad, r_ref.grad, 3e-2),
            ("dd", d_tri.grad, d_ref.grad, 3e-2),
        ):
            if not torch.allclose(got.float(), ref.float(), atol=tol, rtol=tol):
                err = (got.float() - ref.float()).abs().max().item()
                findings.append(f"{{tag}} {{name}} err={{err:.2e}}")
        if w_rg:
            if not torch.allclose(w_tri.grad.float(), w_ref.grad.float(), atol=5e-2, rtol=5e-2):
                err = (w_tri.grad.float() - w_ref.grad.float()).abs().max().item()
                findings.append(f"{{tag}} dw err={{err:.2e}}")
        elif w_tri.grad is not None:
            findings.append(f"{{tag}} unexpected dw")
print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


def _reference_add_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = residual + delta
    h_f = h.float()
    rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    w_scale = (1.0 + weight.float()) if zero_centered else weight.float()
    y = (h_f * rstd * w_scale).to(h.dtype)
    return h, y


@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_requires_grad", [False, True])
def test_fused_add_rmsnorm_eager_fwd_bwd_parity(
    zero_centered: bool,
    dtype: torch.dtype,
    w_dtype: torch.dtype,
    w_requires_grad: bool,
) -> None:
    torch.manual_seed(17)
    res0 = torch.randn(2, 11, 64, dtype=dtype)
    delta0 = torch.randn(2, 11, 64, dtype=dtype)
    w0 = torch.randn(64, dtype=w_dtype) * 0.25
    gh = torch.randn_like(res0)
    gy = torch.randn_like(res0)

    r_ref = res0.clone().requires_grad_(True)
    d_ref = delta0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(w_requires_grad)
    h_ref, y_ref = _reference_add_rmsnorm(r_ref, d_ref, w_ref, 1e-6, zero_centered)
    (h_ref * gh + y_ref * gy).sum().backward()

    r_got = res0.clone().requires_grad_(True)
    d_got = delta0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(w_requires_grad)
    h_got, y_got = fused_add_rmsnorm(r_got, d_got, w_got, 1e-6, zero_centered=zero_centered)
    (h_got * gh + y_got * gy).sum().backward()

    atol = 2e-2 if (dtype == torch.bfloat16 or w_dtype == torch.bfloat16) else 1e-5
    torch.testing.assert_close(h_got, h_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(y_got, y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(r_got.grad, r_ref.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(d_got.grad, d_ref.grad, atol=atol, rtol=atol)
    if w_requires_grad:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=atol)
    else:
        assert w_got.grad is None


@pytest.mark.parametrize("grad_mode", ["only_y", "only_h"])
@pytest.mark.parametrize("zero_centered", [False, True])
def test_fused_add_rmsnorm_partial_grads_and_empty_input(grad_mode: str, zero_centered: bool) -> None:
    torch.manual_seed(3)
    res = torch.randn(1, 7, 32, requires_grad=True)
    delta = torch.randn(1, 7, 32, requires_grad=True)
    w = torch.randn(32, requires_grad=True)

    res_ref = res.detach().clone().requires_grad_(True)
    delta_ref = delta.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    h, y = fused_add_rmsnorm(res, delta, w, 1e-6, zero_centered=zero_centered)
    h_ref, y_ref = _reference_add_rmsnorm(res_ref, delta_ref, w_ref, 1e-6, zero_centered)

    if grad_mode == "only_y":
        y.sum().backward()
        y_ref.sum().backward()
    else:
        h.sum().backward()
        h_ref.sum().backward()

    torch.testing.assert_close(res.grad, res_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(delta.grad, delta_ref.grad, atol=1e-5, rtol=1e-5)
    if grad_mode == "only_y":
        torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    else:
        assert w.grad is None or torch.all(w.grad == 0)

    # Empty batch must not fail and must preserve shapes.
    er = torch.empty((0, 32), requires_grad=True)
    ed = torch.empty((0, 32), requires_grad=True)
    ew = torch.ones((32,), requires_grad=True)
    eh, ey = fused_add_rmsnorm(er, ed, ew, 1e-6, zero_centered=zero_centered)
    assert eh.shape == (0, 32) and ey.shape == (0, 32)
    (eh.sum() + ey.sum()).backward()
    assert er.grad is not None and er.grad.shape == (0, 32)


def test_fused_add_rmsnorm_guards_and_cpu_warmup_noop() -> None:
    x = torch.randn(2, 4, 32)
    w = torch.ones(32)
    assert not _supports_triton_fused_add_rmsnorm(x, x, w)
    # CPU warmup must be a safe no-op.
    warm_fused_add_rmsnorm_kernels(32, torch.bfloat16, torch.bfloat16, torch.device("cpu"))


def test_fused_add_rmsnorm_triton_ast_guardrails() -> None:
    src = Path(inspect.getsourcefile(_FusedAddRMSNormFunction)).read_text(encoding="utf-8")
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


def test_fused_add_rmsnorm_triton_interpreted_parity() -> None:
    pytest.importorskip("triton")
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
