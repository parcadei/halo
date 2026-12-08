"""CPU unit tests for Hopper Triton PDL gating and dense SwiGLU QuACK EVT parity & memory contract."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import dense_swiglu_quack_epilogue as evt
from halo.kernels import pdl


@pytest.fixture(autouse=True)
def _reset_caches():
    pdl.clear_pdl_cache()
    evt.clear_dense_swiglu_quack_cache()
    yield
    pdl.clear_pdl_cache()
    evt.clear_dense_swiglu_quack_cache()


def test_pdl_disabled_on_cpu_and_kwargs_contract():
    assert pdl.triton_pdl_enabled(torch.device("cpu")) is False
    assert pdl.pdl_launch_kwargs(False) == {}
    assert pdl.pdl_launch_kwargs(True) == {"launch_pdl": True}


def test_pdl_env_disable_and_triton_interpret(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
    monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: False)
    monkeypatch.setattr(pdl, "_probe_pdl_launch", lambda _dev: True)

    monkeypatch.setenv("HALO_TRITON_PDL", "0")
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is True


def test_pdl_fails_closed_on_sm80_missing_intrinsics_probe_error_and_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: False)
    monkeypatch.setattr(pdl, "_probe_pdl_launch", lambda _dev: True)

    # Pre-SM90 GPU
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

    # Missing Triton PDL intrinsics
    pdl.clear_pdl_cache()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: False)
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

    # Active CUDA graph capture before probe must fail closed without poisoning cache
    pdl.clear_pdl_cache()
    monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
    monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: True)
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False
    monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: False)
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is True

    # Probe failure fails closed and caches False
    pdl.clear_pdl_cache()
    monkeypatch.setattr(pdl, "_probe_pdl_launch", lambda _dev: False)
    assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False


def test_dense_swiglu_evt_fail_closed_guards(monkeypatch):
    assert evt.dense_swiglu_quack_evt_enabled() is True
    monkeypatch.setenv("HALO_DENSE_SWIGLU_QUACK_EVT", "0")
    assert evt.dense_swiglu_quack_evt_enabled() is False
    monkeypatch.delenv("HALO_DENSE_SWIGLU_QUACK_EVT", raising=False)

    assert evt.supports_dense_swiglu_quack_evt(torch.device("cpu"), torch.bfloat16) is False
    assert evt.supports_dense_swiglu_quack_evt(torch.device("cpu"), torch.float32) is False

    gate_proj = nn.Linear(32, 64, bias=False)
    up_proj = nn.Linear(32, 64, bias=False)
    down_proj = nn.Linear(64, 32, bias=False)
    x = torch.randn(4, 32)
    assert evt.try_fused_dense_swiglu_mlp(gate_proj, up_proj, down_proj, x) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(12, 32), (2, 7, 32)])
@pytest.mark.parametrize("train_down", [True, False])
def test_dense_swiglu_mlp_fwd_bwd_parity(dtype, shape, train_down):
    torch.manual_seed(42)
    hidden = shape[-1]
    inter = 48

    x_ref = (torch.randn(shape, dtype=torch.float32) * 0.5).to(dtype).detach().requires_grad_(True)
    wg_ref = (torch.randn(inter, hidden, dtype=torch.float32) * 0.25).to(dtype).detach().requires_grad_(True)
    wu_ref = (torch.randn(inter, hidden, dtype=torch.float32) * 0.25).to(dtype).detach().requires_grad_(True)
    wd_ref = (torch.randn(hidden, inter, dtype=torch.float32) * 0.25).to(dtype).detach().requires_grad_(train_down)

    x_got = x_ref.detach().clone().requires_grad_(True)
    wg_got = wg_ref.detach().clone().requires_grad_(True)
    wu_got = wu_ref.detach().clone().requires_grad_(True)
    wd_got = wd_ref.detach().clone().requires_grad_(train_down)

    # Reference PyTorch SwiGLU MLP
    gate_ref = F.linear(x_ref, wg_ref)
    up_ref = F.linear(x_ref, wu_ref)
    out_ref = F.linear(F.silu(gate_ref) * up_ref, wd_ref)

    # Fused dense SwiGLU MLP (fallback path on CPU with bundle=None)
    out_got = evt.fused_dense_swiglu_mlp(x_got, wg_got, wu_got, wd_got, bundle=None)

    grad_out = (torch.randn_like(out_ref, dtype=torch.float32) * 0.5).to(dtype)
    out_ref.backward(grad_out)
    out_got.backward(grad_out)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2

    torch.testing.assert_close(out_got, out_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(wg_got.grad, wg_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(wu_got.grad, wu_ref.grad, rtol=rtol, atol=atol)
    if train_down:
        torch.testing.assert_close(wd_got.grad, wd_ref.grad, rtol=rtol, atol=atol)
    else:
        assert wd_got.grad is None


def test_dense_swiglu_mlp_drops_act_from_saved_tensors():
    """Verify the zero-extra-memory contract: ``act [T, I]`` is NOT saved in autograd ctx."""
    torch.manual_seed(7)
    t_rows, hidden, inter = 16, 32, 64
    x = torch.randn(t_rows, hidden, requires_grad=True)
    wg = torch.randn(inter, hidden, requires_grad=True)
    wu = torch.randn(inter, hidden, requires_grad=True)
    wd = torch.randn(hidden, inter, requires_grad=True)

    saved_shapes: list[tuple[int, ...]] = []

    def _pack(t: torch.Tensor):
        saved_shapes.append(tuple(t.shape))
        return t

    def _unpack(t: torch.Tensor):
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = evt.fused_dense_swiglu_mlp(x, wg, wu, wd, bundle=None)

    # Exactly (x_2d, gate, up, w_gate, w_up, w_down): only TWO [T, I] tensors (gate & up), NOT three!
    assert len(saved_shapes) == 6
    ti_tensors = [s for s in saved_shapes if s == (t_rows, inter)]
    assert len(ti_tensors) == 2

    out.sum().backward()
    assert x.grad is not None and wg.grad is not None and wu.grad is not None and wd.grad is not None


def test_dense_swiglu_mlp_empty_and_no_grad():
    hidden, inter = 32, 64
    wg = torch.randn(inter, hidden, requires_grad=True)
    wu = torch.randn(inter, hidden, requires_grad=True)
    wd = torch.randn(hidden, inter, requires_grad=True)

    # Empty batch
    x_empty = torch.empty((0, hidden), requires_grad=True)
    y_empty = evt.fused_dense_swiglu_mlp(x_empty, wg, wu, wd, bundle=None)
    assert y_empty.shape == (0, hidden)
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (0, hidden)

    # No-grad path
    x_ng = torch.randn(5, hidden)
    with torch.no_grad():
        y_ng = evt.fused_dense_swiglu_mlp(x_ng, wg, wu, wd, bundle=None)
        ref_ng = F.linear(F.silu(F.linear(x_ng, wg)) * F.linear(x_ng, wu), wd)
    torch.testing.assert_close(y_ng, ref_ng, rtol=1e-5, atol=1e-5)


def test_pdl_wired_in_four_hot_triton_kernels():
    """Verify all 4 hot Triton kernel files wire ``USE_PDL: tl.constexpr = False``, ``gdc_wait``,
    ``gdc_launch_dependents``, and ``pdl_launch_kwargs``."""
    repo_root = Path(__file__).resolve().parents[3]
    kernel_files = (
        repo_root / "halo/kernels/fused_add_rmsnorm.py",
        repo_root / "halo/kernels/fused_qkv_qk_rope.py",
        repo_root / "halo/kernels/fused_glu.py",
        repo_root / "halo/kernels/zero_centered_rmsnorm.py",
    )
    for path in kernel_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        assert "USE_PDL: tl.constexpr = False" in src, f"Missing USE_PDL constexpr default in {path.name}"
        assert "tl.extra.cuda.gdc_wait()" in src, f"Missing gdc_wait in {path.name}"
        assert "tl.extra.cuda.gdc_launch_dependents()" in src, f"Missing gdc_launch_dependents in {path.name}"
        assert "pdl_launch_kwargs" in src, f"Missing pdl_launch_kwargs in {path.name}"
        # Guardrail: ensure no Triton 3.6 forbidden loop_var.to() pattern inside @triton.jit functions.
        for node in ast.walk(tree):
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
                        pytest.fail(f"Forbidden Triton 3.6 {loop_var}.to() in {path.name}:{sub.lineno}")


def test_pdl_intrinsics_check_handles_mock_tl(monkeypatch):
    fake_tl = SimpleNamespace(
        extra=SimpleNamespace(cuda=SimpleNamespace(gdc_wait=object(), gdc_launch_dependents=object()))
    )
    monkeypatch.setattr(pdl, "triton", object())
    monkeypatch.setattr(pdl, "tl", fake_tl)
    assert pdl._has_pdl_intrinsics() is True

    fake_tl_missing = SimpleNamespace(extra=SimpleNamespace(cuda=SimpleNamespace()))
    monkeypatch.setattr(pdl, "tl", fake_tl_missing)
    assert pdl._has_pdl_intrinsics() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
