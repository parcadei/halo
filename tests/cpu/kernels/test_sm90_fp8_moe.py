"""CPU checks for the Nemotron FP8 policy and custom adjoint."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import nemotron_sonic_moe
from halo.kernels.lowp import sm90_fp8_moe as fp8

pytestmark = pytest.mark.cpu


def test_default_switch_and_layer_windows(monkeypatch):
    for name in (
        "HALO_SM90_FP8_MOE",
        "HALO_SM90_FP8_MOE_FC1_EDGE_LAYERS",
        "HALO_SM90_FP8_MOE_FC2_EDGE_LAYERS",
    ):
        monkeypatch.delenv(name, raising=False)

    assert fp8.sm90_fp8_moe_enabled()
    assert [i for i in range(23) if fp8.fp8_projection_window(i, 23)[0]] == list(range(2, 21))
    assert [i for i in range(23) if fp8.fp8_projection_window(i, 23)[1]] == list(range(5, 18))

    monkeypatch.setenv("HALO_SM90_FP8_MOE", "0")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC1_EDGE_LAYERS", "1")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_EDGE_LAYERS", "-1")
    assert not fp8.sm90_fp8_moe_enabled()
    assert fp8.fp8_projection_window(0, 23) == (False, True)
    assert fp8.fp8_projection_window(1, 23) == (True, True)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [(None, False), ((), False), ((8064, 128), True), ((8063, 128), False), ((8065, 127), False)],
)
def test_occupancy_checks_both_boundaries(counts, expected):
    assert fp8.meets_fp8_occupancy(counts) is expected


def test_cpu_relu2_quantization_matches_bf16_activation():
    x = torch.tensor([[1.0, -4, 0.25, 0.75], [0, -1, -2, 0], [0.003, 0.11, 0.7, 1.43]], dtype=torch.bfloat16)
    actual_q, actual_scale = fp8.quantize_fp8_rows(x, relu2=True)
    activation = x.relu().square().float()
    max_values = activation.amax(-1)
    scale = torch.where(max_values == 0, 1.0, max_values / 448)
    expected_q = (activation * scale.reciprocal()[:, None]).to(torch.float8_e4m3fn)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_scale, scale)


def test_capture_cannot_run_probe_or_inspect_device_counts(monkeypatch):
    device = torch.device("cuda", 0)
    x = SimpleNamespace(device=device, dtype=torch.bfloat16, shape=(8192, 16))

    def unexpected(*args, **kwargs):
        pytest.fail("selection must not launch a probe or inspect CUDA data")

    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    monkeypatch.setattr(fp8, "triton", object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected)
    monkeypatch.setattr(fp8, "sm90_fp8_grouped_mm", unexpected)

    assert not fp8.warm_sm90_fp8_moe(device, torch.bfloat16, 16, 32)
    assert fp8.resolve_fp8_projections(x, 32, (4096, 4096), (True, True)) == (False, False)
    monkeypatch.setitem(fp8._probe_results, (device, 16, 32), True)
    assert fp8.resolve_fp8_projections(x, 32, None, (True, True)) == (False, False)
    assert fp8.resolve_fp8_projections(x, 32, (4096, 4096), (False, True)) == (False, True)


def test_failed_startup_probe_disables_the_geometry(monkeypatch, caplog):
    device = torch.device("cuda", 0)
    randn, tensor = torch.randn, torch.tensor
    attempts = []

    def unsupported(*args, **kwargs):
        attempts.append(None)
        raise RuntimeError("grouped FP8 kernel unavailable")

    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    monkeypatch.setattr(fp8, "_probe_results", {})
    monkeypatch.setattr(fp8, "triton", SimpleNamespace(CompilationError=RuntimeError))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "Generator", lambda **_: SimpleNamespace(manual_seed=lambda _seed: None))
    monkeypatch.setattr(torch, "randn", lambda shape, *, dtype, **_: randn(shape, dtype=dtype))
    monkeypatch.setattr(torch, "tensor", lambda data, *, dtype, **_: tensor(data, dtype=dtype))
    monkeypatch.setattr(fp8, "sm90_fp8_grouped_mm", unsupported)

    assert not fp8.warm_sm90_fp8_moe(device, torch.bfloat16, 16, 32)
    assert not fp8.warm_sm90_fp8_moe(device, torch.bfloat16, 16, 32)
    assert len(attempts) == 1
    assert "using BF16" in caplog.text


def _dequantized_rows(x):
    x = x.float()
    scale = (x.abs().amax(dim=-1, keepdim=True) / 448).clamp_min(1e-12)
    return (x * scale.reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


def _reference_fp8_mm(a, b):
    return (_dequantized_rows(a) @ _dequantized_rows(b.T).T).to(torch.bfloat16)


@pytest.mark.parametrize("window", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("split_sandwich", [False, True])
def test_sonic_forward_and_adjoint_keep_weight_matmuls_in_bf16(monkeypatch, window, split_sandwich):
    gen = torch.Generator().manual_seed(51)
    x = torch.randn((8192, 16), generator=gen, dtype=torch.bfloat16).requires_grad_()
    w1 = torch.randn((2, 16, 32), generator=gen, dtype=torch.bfloat16).requires_grad_()
    w2 = torch.randn((2, 32, 16), generator=gen, dtype=torch.bfloat16).requires_grad_()
    grad = torch.randn(x.shape, generator=gen, dtype=x.dtype)
    routes = torch.arange(x.shape[0]).remainder(2).view(-1, 1)
    router_weights = torch.full(routes.shape, 0.5, dtype=torch.bfloat16)
    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    monkeypatch.setitem(fp8._probe_results, (x.device, 16, 32), True)

    counts = (4096, 4096)
    if split_sandwich:
        backend = SimpleNamespace(
            dispatch_forward=lambda x, idx, w: (x, idx, w, None, counts),
            combine_forward=lambda x, _w, _handle: x,
            combine_backward=lambda grad, _handle: grad,
            dispatch_backward=lambda dx, dw, _handle: (dx, dw),
        )
        shared_weights = torch.zeros((16, 16), dtype=x.dtype)
        output = nemotron_sonic_moe.nemotron_split_sandwich_moe_forward(
            x,
            routes,
            router_weights,
            w1,
            w2,
            shared_weights,
            shared_weights,
            SimpleNamespace(_noop=False, backend=backend),
            2,
            2,
            x.dtype,
            allow_async=False,
            fp8_window=window,
        )
    else:
        output = nemotron_sonic_moe.nemotron_sonic_moe_grouped(
            x, w1, w2, routes, router_weights, 2, x.dtype, recv_counts=counts, ep_size=2, fp8_window=window
        )
    dx, dw1, dw2 = torch.autograd.grad(output, (x, w1, w2), grad)
    fc1 = _reference_fp8_mm if window[0] else torch.mm
    fc2 = _reference_fp8_mm if window[1] else torch.mm
    with torch.no_grad():
        for expert in range(2):
            rows = slice(expert, None, 2)
            expert_x, expert_grad = x[rows].contiguous(), grad[rows].contiguous()
            pre = fc1(expert_x, w1[expert])
            act = pre.relu().square()
            da = fc2(expert_grad, w2[expert].T)
            du = (pre.float().relu() * da.float()).to(x.dtype)

            assert torch.equal(output[rows], fc2(act, w2[expert]) * 0.5)
            assert torch.equal(dx[rows], fc1(du, w1[expert].T))
            assert torch.equal(dw1[expert], expert_x.T @ du)
            assert torch.equal(dw2[expert], (act * 0.5).T @ expert_grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
