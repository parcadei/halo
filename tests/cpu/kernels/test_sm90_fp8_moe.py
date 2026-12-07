"""CPU coverage for Gemma 4 FP8 grouped projections."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import sm90_fp8_moe as fp8


@pytest.mark.parametrize(
    ("index", "layers", "expected"),
    [
        (None, 30, (False, False)),
        (2, None, (False, False)),
        (1, 30, (False, False)),
        (2, 30, (True, False)),
        (5, 30, (True, False)),
        (6, 30, (True, True)),
        (23, 30, (True, True)),
        (24, 30, (True, False)),
        (27, 30, (True, False)),
        (28, 30, (False, False)),
    ],
)
def test_projection_window(index, layers, expected):
    assert fp8.gemma4_fp8_projection_window(index, layers) == expected


def test_occupancy_requires_both_thresholds():
    assert not fp8.meets_sm90_fp8_occupancy(None)
    assert not fp8.meets_sm90_fp8_occupancy((4096, 4095))
    assert not fp8.meets_sm90_fp8_occupancy((8065, 127))
    assert fp8.meets_sm90_fp8_occupancy((8064, 128))
    assert fp8.meets_sm90_fp8_occupancy((128,) * 64)


def test_fp8_is_opt_in_on_supported_geometry(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(fp8, "triton", object())
    monkeypatch.setattr(torch, "_scaled_grouped_mm", object(), raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    assert not fp8._supports_geometry(device, torch.bfloat16, 2816, 704)
    monkeypatch.setenv("HALO_SM90_FP8_MOE", "0")
    assert not fp8._supports_geometry(device, torch.bfloat16, 2816, 704)
    monkeypatch.setenv("HALO_SM90_FP8_MOE", "1")
    assert fp8._supports_geometry(device, torch.bfloat16, 2816, 704)
    assert not fp8._supports_geometry(device, torch.bfloat16, 2816, 768)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    assert not fp8._supports_geometry(device, torch.bfloat16, 2816, 704)


def test_dispatch_requires_successful_startup(monkeypatch):
    x = torch.empty((1, 32), dtype=torch.bfloat16)
    counts = (4096, 4096)
    window = (True, False)
    monkeypatch.setenv("HALO_SM90_FP8_MOE", "1")
    assert not fp8.warm_gemma4_fp8_grouped_mm(x.device, x.dtype, 32, 704)
    assert fp8.resolve_gemma4_fp8_projections(x, 704, counts, window) == (False, False)
    monkeypatch.setattr(fp8, "_warmup_results", {(x.device, 32, 704): True})
    assert fp8.resolve_gemma4_fp8_projections(x, 704, counts, window) == (True, False)
    assert fp8.resolve_gemma4_fp8_projections(x, 512, counts, window) == (False, False)
    assert fp8.resolve_gemma4_fp8_projections(x, 704, None, window) == (False, False)


def test_grouped_geglu_and_dgrad_with_empty_expert():
    rng = torch.Generator().manual_seed(33)
    x = torch.randn(7, 32, generator=rng).bfloat16()
    w1 = (torch.randn(3, 32, 1408, generator=rng) * 0.1).bfloat16()
    w2 = (torch.randn(3, 704, 32, generator=rng) * 0.1).bfloat16()
    indices = torch.tensor((4, 0, 3, 1, 6, 2, 3), dtype=torch.int32)
    offs = torch.tensor((3, 3, 7), dtype=torch.int32)

    def reference(x, weights):
        return torch.cat((x[:3].float() @ weights[0].float(), x[3:].float() @ weights[2].float()))

    def assert_close(got, expected):
        assert got.dtype == torch.bfloat16
        assert (got.float() - expected).norm() / expected.norm() < 0.06

    gather = x[indices.long()]
    gate_up = fp8.sm90_fp8_grouped_mm(x, w1, offs, indices=indices)
    assert_close(gate_up, reference(gather, w1))
    gate, up = gate_up.float().chunk(2, dim=-1)
    out = fp8.sm90_fp8_grouped_mm(gate_up, w2, offs, geglu=True)
    assert_close(out, reference(F.gelu(gate, approximate="tanh") * up, w2))
    da = fp8.sm90_fp8_grouped_mm(x, w2, offs, indices=indices, transpose=True)
    assert_close(da, reference(gather, w2.transpose(1, 2)))
    dx = fp8.sm90_fp8_grouped_mm(gate_up, w1, offs, transpose=True)
    assert_close(dx, reference(gate_up, w1.transpose(1, 2)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
