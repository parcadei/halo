"""Dispatch, cache invalidation, and frozen-input gradients for grouped FP8 experts."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import inkling2_sonic_moe as sonic
from halo.kernels.lowp import sm90_fp8_moe as fp8
from halo.kernels.lowp.weight_cache import WeightVersionCache


def test_layer_windows_and_wave_gate(monkeypatch):
    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    assert not fp8.sm90_fp8_moe_enabled()
    monkeypatch.setenv("HALO_SM90_FP8_MOE", "1")
    assert fp8.sm90_fp8_moe_enabled()
    assert [i for i in range(24) if fp8.eligible_projections(i, 24)[0]] == list(range(2, 22))
    assert [i for i in range(24) if fp8.eligible_projections(i, 24)[1]] == list(range(6, 18))
    assert fp8.eligible_projections(None, 24) == (False, False)
    assert fp8.eligible_projections(1, 2) == (False, False)
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC1_KEEP_FIRST", "0")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC1_KEEP_LAST", "0")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_KEEP_FIRST", "1")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_KEEP_LAST", "2")
    assert [fp8.eligible_projections(i, 4) for i in range(4)] == [
        (True, False),
        (True, True),
        (True, False),
        (True, False),
    ]
    monkeypatch.delenv("HALO_SM90_FP8_MOE_MIN_TOKENS", raising=False)
    assert not fp8.meets_wave_occupancy_gate(8191)
    assert fp8.meets_wave_occupancy_gate(8192)
    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_TOKENS", "16")
    assert fp8.meets_wave_occupancy_gate(16)
    assert not fp8.meets_wave_occupancy_gate(15)
    assert not fp8.supports_sm90_fp8_moe(torch.device("cpu"), torch.bfloat16)


def test_probe_skips_capture_and_latches_failure(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(fp8, "_probe_results", {})
    monkeypatch.setattr(fp8, "supports_sm90_fp8_moe", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    state = {"calls": 0}

    def fail(*args, **kwargs):
        state["calls"] += 1
        raise RuntimeError("unavailable")

    monkeypatch.setattr(torch, "Generator", fail)
    assert not fp8.probe_sm90_fp8_grouped_mm(device, torch.bfloat16)
    assert state["calls"] == 0
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not fp8.probe_sm90_fp8_grouped_mm(device, torch.bfloat16)
    assert not fp8.probe_sm90_fp8_grouped_mm(device, torch.bfloat16)
    assert state["calls"] == 1


def test_bank_cache_tracks_packed_data_and_sidecars(monkeypatch):
    monkeypatch.setattr(fp8, "_weight_cache", WeightVersionCache())
    monkeypatch.setattr(fp8, "supports_sm90_fp8_moe", lambda *_: True)
    monkeypatch.setattr(fp8, "probe_sm90_fp8_grouped_mm", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(fp8.FrozenExpertFp8, "project", lambda *args, **kwargs: None)
    weight = torch.ones(2, 32, 16, dtype=torch.bfloat16)
    data, scales, global_scale = weight.clone(), torch.ones(2, 32), torch.ones(2)

    def bank():
        return SimpleNamespace(
            data=data,
            scales=scales,
            global_scale=global_scale,
            quant_format="nvfp4",
            in_features=16,
            out_features=32,
            dequantize_linear=lambda: weight,
        )

    cached = fp8.resolve_frozen_expert_fp8(None, bank(), weight.dtype)
    assert cached is not None
    assert cached.forward_rhs[0].shape == (2, 16, 32)
    assert cached.backward_rhs[0].shape == (2, 32, 16)
    assert fp8.resolve_frozen_expert_fp8(None, bank(), weight.dtype) is cached
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fp8.resolve_frozen_expert_fp8(None, bank(), weight.dtype) is cached
    scales.add_(1)
    assert fp8.resolve_frozen_expert_fp8(None, bank(), weight.dtype) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert fp8.resolve_frozen_expert_fp8(None, bank(), weight.dtype) is not cached
    assert fp8.resolve_frozen_expert_fp8(torch.empty(2, 15, 16), None, weight.dtype) is None
    assert fp8.resolve_frozen_expert_fp8(weight.requires_grad_(), None, weight.dtype) is None


def test_frozen_projection_leaves_adapter_gemms_and_gradients_unquantized(monkeypatch):
    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_TOKENS", "1")
    calls = []

    def grouped(a, b, sa, sb, *, offs, out_dtype, use_fast_accum):
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert a.stride(-1) == b.stride(-2) == 1
        assert use_fast_accum and out_dtype == torch.bfloat16
        calls.append((a.shape[-1], b.shape[-1]))
        lhs = a.float() * sa[:, None]
        rhs = b.float() * sb[:, None, :]
        return torch.cat((lhs[:2] @ rhs[0], lhs[2:] @ rhs[2])).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_grouped_mm", grouped, raising=False)
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(5, 16, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    w = torch.randn(3, 32, 16, dtype=x.dtype, generator=gen)
    a = torch.randn(16, 4, dtype=x.dtype, generator=gen, requires_grad=True)
    b = torch.randn(4, 32, dtype=x.dtype, generator=gen, requires_grad=True)
    offs = torch.tensor([2, 2, 5], dtype=torch.int32)
    packed = fp8.FrozenExpertFp8(fp8._quantize_experts(w), fp8._quantize_experts(w.transpose(1, 2)))

    def projection(tokens):
        base = fp8.try_fp8_expert_projection(tokens, w, offs)
        assert base is not None
        assert fp8.try_fp8_expert_projection(tokens, a, offs) is None
        return base + (tokens @ a @ b)

    out = fp8.run_with_fp8_experts(projection, x, {id(w): packed})
    grad = torch.randn(out.shape, dtype=x.dtype, generator=gen)
    dx, da, db = torch.autograd.grad(out, (x, a, b), grad)
    assert calls == [(16, 32), (32, 16)]
    dx_lora, da_lora, db_lora = torch.autograd.grad(x @ a @ b, (x, a, b), grad)
    torch.testing.assert_close(da, da_lora, atol=0, rtol=0)
    torch.testing.assert_close(db, db_lora, atol=0, rtol=0)
    torch.testing.assert_close(dx, dx_lora + packed.project(grad, offs, backward=True), atol=0, rtol=0)
    assert fp8.try_fp8_expert_projection(x, w, offs) is None


@pytest.mark.parametrize(("use_fc1", "use_fc2"), [(True, False), (False, True), (True, True)])
def test_sonic_uses_the_same_selected_projections_in_backward(monkeypatch, use_fc1, use_fc2):
    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_TOKENS", "3")
    monkeypatch.setattr(sonic, "_sort_routing_by_expert", None)
    monkeypatch.setattr(sonic, "_gather_reduce_rows", None)
    monkeypatch.setattr(sonic, "_softcapped_swiglu_fp8", sonic._softcapped_swiglu_packed_fwd)
    calls = []

    class Projection:
        def __init__(self, name, weight):
            self.name = name
            self.weight = weight

        def project(self, x, offs, *, backward=False):
            calls.append((self.name, backward))
            w = self.weight.transpose(1, 2) if backward else self.weight
            return sonic.grouped_mm_varlen_m(x, w, offs)

    gen = torch.Generator().manual_seed(12)
    x = torch.randn(3, 16, generator=gen, requires_grad=True)
    w1 = torch.randn(2, 16, 32, generator=gen)
    w2 = torch.randn(2, 16, 16, generator=gen)
    idx = torch.tensor([[1], [0], [1]])
    scores = torch.tensor([[0.4], [0.7], [0.9]], requires_grad=True)
    packed = (Projection("fc1", w1) if use_fc1 else None, Projection("fc2", w2) if use_fc2 else None)

    def run(fp8_weights):
        out = sonic.inkling2_sonic_moe_experts(
            x,
            idx,
            scores,
            experts_per_rank=2,
            gate_cap=4.0,
            up_cap=25.0,
            w1_param=w1,
            w2_param=w2,
            fp8=fp8_weights,
        )
        return out, torch.autograd.grad(out.sum(), (x, scores))

    baseline, base_grads = run((None, None))
    out, grads = run(packed)
    torch.testing.assert_close(out, baseline)
    for grad, expected in zip(grads, base_grads, strict=True):
        torch.testing.assert_close(grad, expected)
    names = [name for name, enabled in (("fc1", use_fc1), ("fc2", use_fc2)) if enabled]
    assert calls == [(name, False) for name in names] + [(name, True) for name in reversed(names)]

    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_TOKENS", "4")
    calls.clear()
    run(packed)
    assert not calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
