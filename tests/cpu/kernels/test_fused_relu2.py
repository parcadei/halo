#!/usr/bin/env python
"""Parity, autograd, edge-case, dispatch-guard and static-safety tests for single-pass Triton ``ReLU^2``."""

from __future__ import annotations

import ast

import pytest
import torch
from transformers.activations import ReLUSquaredActivation

from halo.kernels import fused_relu2 as relu2_mod
from halo.kernels.fused_relu2 import (
    FusedReLUSquaredActivation,
    fused_relu2,
    fused_relu2_eager,
    fused_relu2_supported,
)
from tests.common.repo import REPO_ROOT

_SEED = 2026


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64], ids=["bf16", "fp32", "fp64"])
@pytest.mark.parametrize(
    "shape",
    [(1,), (17,), (3, 1025), (7, 1856), (2, 5, 3712)],
    ids=["single", "odd_1d", "multi_block_2d", "routed_width", "shared_3d"],
)
def test_fused_relu2_matches_upstream_relu_squared_fwd_and_bwd(dtype, shape):
    gen = torch.Generator().manual_seed(_SEED + sum(shape))
    base = torch.randn(shape, generator=gen, dtype=dtype)
    flat = base.view(-1)
    flat[0] = 0.0
    if flat.numel() > 1:
        flat[1] = -0.0
    if flat.numel() > 2:
        flat[2] = -4.25
    if flat.numel() > 3:
        flat[3] = 3.75

    x_fused = base.clone().requires_grad_(True)
    x_ref = base.clone().requires_grad_(True)
    y_fused = FusedReLUSquaredActivation()(x_fused)
    y_ref = ReLUSquaredActivation()(x_ref)

    assert y_fused.dtype == dtype and y_fused.shape == shape
    assert torch.equal(y_fused, y_ref)

    dout = torch.randn(shape, generator=gen, dtype=dtype)
    y_fused.backward(dout)
    y_ref.backward(dout)
    assert torch.equal(x_fused.grad, x_ref.grad)


def test_fused_relu2_formula_matches_bf16_rounding_including_zeros_negatives_and_nan():
    """Verify the exact fp32 kernel math (``where(x <= 0, 0, x)^2`` and ``where(x <= 0, 0, 2*x*dout)``) matches
    ``ReLUSquaredActivation`` bit-for-bit in bf16, including ``-0.0``, zeros, negatives, and ``NaN`` propagation."""
    gen = torch.Generator().manual_seed(_SEED + 99)
    x = torch.randn(2049, generator=gen, dtype=torch.bfloat16)
    x[0], x[1], x[2], x[3], x[4] = 0.0, -0.0, -7.5, 1e-4, float("nan")
    dout = torch.randn(2049, generator=gen, dtype=torch.bfloat16)

    x_ref = x.clone().requires_grad_(True)
    y_ref = ReLUSquaredActivation()(x_ref)
    y_ref.backward(dout)

    x_f32 = x.float()
    r = torch.where(x_f32 <= 0.0, 0.0, x_f32)
    y_kernel = (r * r).to(torch.bfloat16)
    dx_kernel = torch.where(x_f32 <= 0.0, 0.0, (2.0 * x_f32) * dout.float()).to(torch.bfloat16)

    assert torch.equal(y_kernel.isnan(), y_ref.isnan())
    assert torch.equal(y_kernel.nan_to_num(0.0), y_ref.nan_to_num(0.0))
    assert torch.equal(dx_kernel.isnan(), x_ref.grad.isnan())
    assert torch.equal(dx_kernel.nan_to_num(0.0), x_ref.grad.nan_to_num(0.0))


def test_fused_relu2_passes_finite_difference_gradcheck():
    gen = torch.Generator().manual_seed(_SEED + 7)
    x = torch.randn(3, 7, generator=gen, dtype=torch.float64)
    # Keep samples away from the non-differentiable corner at 0 so finite differences stay well-posed.
    x = torch.where(x.abs() < 0.1, x.sign().clamp_min(1.0) * 0.25, x).requires_grad_(True)
    assert torch.autograd.gradcheck(fused_relu2_eager, (x,), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_fused_relu2_handles_non_contiguous_empty_and_no_grad_inputs():
    x_nc = torch.randn(5, 9, dtype=torch.bfloat16).t().requires_grad_(True)
    assert not x_nc.is_contiguous()
    y_nc = fused_relu2(x_nc)
    y_ref = ReLUSquaredActivation()(x_nc.detach().clone().requires_grad_(True))
    assert torch.equal(y_nc, y_ref)

    x_empty = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    y_empty = FusedReLUSquaredActivation()(x_empty)
    assert y_empty.shape == (0, 16) and y_empty.dtype == torch.bfloat16
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (0, 16)

    with torch.no_grad():
        x_ng = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float32)
        assert torch.equal(fused_relu2(x_ng), torch.tensor([0.0, 0.0, 9.0]))


def test_fused_relu2_supported_guards(monkeypatch):
    monkeypatch.setattr(relu2_mod, "triton", object())
    monkeypatch.setattr(relu2_mod, "tl", object())

    class _FakeCudaSubclass(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    sub = torch.zeros((16,), dtype=torch.bfloat16).as_subclass(_FakeCudaSubclass)
    assert fused_relu2_supported(sub) is False

    # CPU tensor is always rejected.
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.bfloat16)) is False

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.bfloat16)) is True
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.float16)) is True
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.float32)) is True
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.float64)) is False
    assert fused_relu2_supported(torch.zeros((16,), dtype=torch.int32)) is False
    assert fused_relu2_supported(torch.empty((0, 16), dtype=torch.bfloat16)) is False
    assert fused_relu2_supported(torch.zeros((4, 8), dtype=torch.bfloat16).t()) is False


def test_fused_relu2_triton_kernels_satisfy_static_safety_invariants():
    source = (REPO_ROOT / "halo/kernels/fused_relu2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    banned_attrs = {"make_block_ptr", "atomic_add", "trans"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tl":
            assert node.attr not in banned_attrs, f"fused_relu2.py:{node.lineno} calls banned tl.{node.attr}"

    jit_kernels = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "jit":
                jit_kernels += 1
                param_names = {arg.arg for arg in node.args.args}
                for kw in dec.keywords:
                    if kw.arg in ("do_not_specialize", "do_not_specialize_on_alignment") and isinstance(
                        kw.value, ast.List
                    ):
                        names = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)]
                        unknown = set(names) - param_names
                        assert not unknown, f"{node.name} lists unknown {kw.arg}: {unknown}"
                constexpr = {
                    arg.arg
                    for arg in node.args.args
                    if ast.unparse(arg.annotation or ast.Constant(None)) == "tl.constexpr"
                }
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If):
                        assert isinstance(sub.test, ast.Compare) or (
                            isinstance(sub.test, ast.Name) and sub.test.id in constexpr
                        ), f"{node.name}:{sub.lineno} non-compare, non-constexpr if predicate"
    assert jit_kernels == 2


@pytest.mark.parametrize(("module", "kernel_count"), [("fused_relu2", 2), ("nemotron_gated_norm", 3)])
def test_pdl_kernels_wait_before_global_io(module, kernel_count):
    tree = ast.parse((REPO_ROOT / "halo/kernels" / f"{module}.py").read_text(encoding="utf-8"))
    kernels = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or not any(arg.arg == "USE_PDL" for arg in node.args.args):
            continue
        kernels += 1
        calls = {(ast.unparse(call.func), call.lineno) for call in ast.walk(node) if isinstance(call, ast.Call)}
        (wait,) = [line for name, line in calls if name == "tl.extra.cuda.gdc_wait"]
        assert all(wait < line for name, line in calls if name in {"tl.load", "tl.store"})
    assert kernels == kernel_count


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
