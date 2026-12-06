"""CPU unit tests for Hopper SM90 rowwise FP8 dense SwiGLU and GeGLU-tanh MLPs."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp import sm90_fp8


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.float().norm().item()
    if denom == 0.0:
        return got.float().norm().item()
    return (got.float() - ref.float()).norm().item() / denom


def test_default_off_leaves_bf16_path_untouched(monkeypatch):
    monkeypatch.delenv("HALO_SM90_ROWWISE_FP8", raising=False)
    assert sm90_fp8.sm90_rowwise_fp8_enabled() is False

    gate = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    up = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    down = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    x = torch.randn(16, 32, dtype=torch.bfloat16)

    # Even if SM90 support is mocked True and min_tokens is met, default-off returns None.
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", "16")
    monkeypatch.setattr(sm90_fp8, "supports_sm90_rowwise_fp8", lambda _dev, _dt: True)
    assert sm90_fp8.try_sm90_rowwise_fp8_swiglu_mlp(gate, up, down, x, layer_idx=4, num_layers=12) is None
    assert sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x, layer_idx=4, num_layers=12) is None


def test_layer_protection_excludes_ends_and_missing_metadata(monkeypatch):
    num_layers = 12
    protected = {0, 1, num_layers - 2, num_layers - 1}
    for idx in range(num_layers):
        expected = idx not in protected
        assert sm90_fp8.is_eligible_mlp_layer(idx, num_layers) is expected

    # Small models (<= 4 layers) protect every layer.
    for n in (0, 1, 2, 3, 4):
        for idx in range(max(n, 1)):
            assert sm90_fp8.is_eligible_mlp_layer(idx, n) is False

    # Missing layer metadata fails closed.
    assert sm90_fp8.is_eligible_mlp_layer(None, 12) is False
    assert sm90_fp8.is_eligible_mlp_layer(4, None) is False
    assert sm90_fp8.is_eligible_mlp_layer(None, None) is False

    # Dispatch respects layer protection even when enabled and SM90 is mocked.
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8", "1")
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", "16")
    monkeypatch.setattr(sm90_fp8, "supports_sm90_rowwise_fp8", lambda _dev, _dt: True)
    gate = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    up = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    down = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    x = torch.randn(16, 32, dtype=torch.bfloat16)

    for idx in (0, 1, 10, 11):
        assert sm90_fp8.try_sm90_rowwise_fp8_swiglu_mlp(gate, up, down, x, layer_idx=idx, num_layers=12) is None
        assert sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x, layer_idx=idx, num_layers=12) is None

    # Interior layer dispatches cleanly for both SwiGLU and GeGLU-tanh.
    out_sw = sm90_fp8.try_sm90_rowwise_fp8_swiglu_mlp(gate, up, down, x, layer_idx=2, num_layers=12)
    out_ge = sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x, layer_idx=2, num_layers=12)
    assert out_sw is not None and out_sw.shape == x.shape and out_sw.dtype == torch.bfloat16
    assert out_ge is not None and out_ge.shape == x.shape and out_ge.dtype == torch.bfloat16


def test_min_tokens_gate_defaults_to_8192_and_respects_env_override(monkeypatch):
    monkeypatch.delenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", raising=False)
    assert sm90_fp8.sm90_rowwise_fp8_min_tokens() == 8192

    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8", "1")
    monkeypatch.setattr(sm90_fp8, "supports_sm90_rowwise_fp8", lambda _dev, _dt: True)
    gate = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    up = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    down = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)

    # Default min_tokens=8192 keeps T=4096 on fast cuBLAS + PDL.
    x_small = torch.randn(4096, 16, dtype=torch.bfloat16)
    assert sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x_small, layer_idx=4, num_layers=12) is None

    # T=8192 meets the default threshold and dispatches.
    x_large = torch.randn(8192, 16, dtype=torch.bfloat16)
    out_large = sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x_large, layer_idx=4, num_layers=12)
    assert out_large is not None
    assert out_large.shape == x_large.shape and out_large.dtype == torch.bfloat16

    # Explicit override lowers/raises the gate cleanly.
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", "32")
    assert sm90_fp8.sm90_rowwise_fp8_min_tokens() == 32
    assert (
        sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(
            gate, up, down, torch.randn(16, 16, dtype=torch.bfloat16), layer_idx=4, num_layers=12
        )
        is None
    )
    out_32 = sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(
        gate, up, down, torch.randn(32, 16, dtype=torch.bfloat16), layer_idx=4, num_layers=12
    )
    assert out_32 is not None and out_32.shape == (32, 16)


def test_fast_accum_default_true_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_SM90_ROWWISE_FP8_FAST_ACCUM", raising=False)
    assert sm90_fp8.sm90_rowwise_fp8_fast_accum() is True

    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_FAST_ACCUM", "0")
    assert sm90_fp8.sm90_rowwise_fp8_fast_accum() is False

    seen_flags: list[bool] = []
    orig_scaled_mm = sm90_fp8._scaled_mm_rowwise

    def _spy_scaled_mm(*args, **kwargs):
        seen_flags.append(bool(kwargs.get("use_fast_accum", True)))
        return orig_scaled_mm(*args, **kwargs)

    monkeypatch.setattr(sm90_fp8, "_scaled_mm_rowwise", _spy_scaled_mm)
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8", "1")
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", "16")
    monkeypatch.setattr(sm90_fp8, "supports_sm90_rowwise_fp8", lambda _dev, _dt: True)

    gate = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    up = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    down = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    x = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)

    # Default: use_fast_accum=True across all 3 forward + 6 backward FP8 GEMMs.
    monkeypatch.delenv("HALO_SM90_ROWWISE_FP8_FAST_ACCUM", raising=False)
    seen_flags.clear()
    out = sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x, layer_idx=4, num_layers=12)
    assert out is not None
    out.sum().backward()
    assert len(seen_flags) == 9 and all(seen_flags)

    # Opt-out: use_fast_accum=False across all 9 FP8 GEMMs.
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_FAST_ACCUM", "0")
    seen_flags.clear()
    out2 = sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x, layer_idx=4, num_layers=12)
    assert out2 is not None
    out2.sum().backward()
    assert len(seen_flags) == 9 and not any(seen_flags)


def test_fail_closed_guards_for_hardware_bias_and_alignment(monkeypatch):
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8", "1")
    monkeypatch.setenv("HALO_SM90_ROWWISE_FP8_MIN_TOKENS", "16")
    assert sm90_fp8.supports_sm90_rowwise_fp8(torch.device("cpu"), torch.bfloat16) is False
    assert sm90_fp8.supports_sm90_rowwise_fp8(torch.device("cpu"), torch.float32) is False

    monkeypatch.setattr(sm90_fp8, "supports_sm90_rowwise_fp8", lambda _dev, _dt: True)
    gate = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    up = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    down = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)

    # Unaligned token count (not divisible by 16) fails closed.
    x_unaligned = torch.randn(10, 32, dtype=torch.bfloat16)
    assert sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate, up, down, x_unaligned, layer_idx=4, num_layers=12) is None

    # Linear with bias fails closed.
    gate_bias = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    assert sm90_fp8.try_sm90_rowwise_fp8_geglu_mlp(gate_bias, up, down, x, layer_idx=4, num_layers=12) is None


@pytest.mark.parametrize("act_kind", ["swiglu", "geglu_tanh"])
def test_fused_glu_quantize_rowwise_and_colwise_fp8_matches_reference(act_kind):
    torch.manual_seed(17)
    gate = torch.randn(16, 64, dtype=torch.bfloat16)
    up = torch.randn(16, 64, dtype=torch.bfloat16)
    gate[0].zero_()
    up[:, 0].zero_()
    gate[3, 5] = 20.0
    up[3, 5] = 50.0

    if act_kind == "geglu_tanh":
        act_ref = F.gelu(gate.float(), approximate="tanh") * up.float()
        row_fn = sm90_fp8.fused_geglu_tanh_quantize_rowwise_fp8
        col_fn = sm90_fp8.fused_geglu_tanh_colwise_quantize_fp8
    else:
        act_ref = F.silu(gate.float()) * up.float()
        row_fn = sm90_fp8.fused_swiglu_quantize_rowwise_fp8
        col_fn = sm90_fp8.fused_swiglu_colwise_quantize_fp8

    q_ref, s_ref = sm90_fp8.quantize_rowwise_fp8(act_ref)
    q_got, s_got = row_fn(gate, up)
    assert q_got.dtype == torch.float8_e4m3fn and s_got.dtype == torch.float32
    assert torch.equal(q_got, q_ref)
    assert torch.equal(s_got, s_ref)

    qt_ref, st_ref = sm90_fp8.quantize_rowwise_fp8(act_ref.t().contiguous())
    qt_got, st_got = col_fn(gate, up)
    assert qt_got.dtype == torch.float8_e4m3fn and st_got.dtype == torch.float32
    assert qt_got.shape == (64, 16) and st_got.shape == (64, 1)
    assert torch.equal(qt_got, qt_ref)
    assert torch.equal(st_got, st_ref)


def test_quantize_rowwise_fp8_transposed_view_matches_contiguous():
    torch.manual_seed(29)
    x = torch.randn(32, 64, dtype=torch.bfloat16)
    q_view, s_view = sm90_fp8.quantize_rowwise_fp8(x.t())
    q_contig, s_contig = sm90_fp8.quantize_rowwise_fp8(x.t().contiguous())
    assert q_view.shape == (64, 32) and s_view.shape == (64, 1)
    assert torch.equal(q_view, q_contig)
    assert torch.equal(s_view, s_contig)


def test_rowwise_fp8_quantize_edge_cases_no_nan_or_inf():
    torch.manual_seed(7)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    x[0].zero_()  # all-zero row
    x[1].fill_(1e-30)  # subnormal / underflow row
    x[2] = torch.randn(64, dtype=torch.float32).mul(1e-7).to(torch.bfloat16)  # tiny gradient-scale row
    x[3] = torch.randn(64, dtype=torch.float32).mul(1e3).to(torch.bfloat16)  # large outlier row
    x[4, 0] = 1e4  # single-element spike outlier

    q, scale = sm90_fp8.quantize_rowwise_fp8(x)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32
    assert q.shape == x.shape
    assert scale.shape == (x.shape[0], 1)

    deq = q.float() * scale
    assert torch.isfinite(scale).all() and (scale > 0).all()
    assert torch.isfinite(deq).all()
    assert torch.equal(deq[0], torch.zeros_like(deq[0]))
    assert _rel_l2(deq[3], x[3]) < 0.05


@pytest.mark.parametrize("act_kind", ["swiglu", "geglu_tanh"])
@pytest.mark.parametrize("bwd_mode", ["fp8", "dgrad", "bf16"])
@pytest.mark.parametrize("shape", [(32, 64), (2, 16, 64)])
@pytest.mark.parametrize("train_down", [True, False])
def test_rowwise_fp8_glu_mlp_fwd_bwd_bounded_error(act_kind, bwd_mode, shape, train_down):
    torch.manual_seed(123)
    hidden = shape[-1]
    inter = 128

    x_ref = (torch.randn(shape, dtype=torch.float32) * 0.5).to(torch.bfloat16).detach().requires_grad_(True)
    wg_ref = (torch.randn(inter, hidden, dtype=torch.float32) * 0.1).to(torch.bfloat16).detach().requires_grad_(True)
    wu_ref = (torch.randn(inter, hidden, dtype=torch.float32) * 0.1).to(torch.bfloat16).detach().requires_grad_(True)
    wd_ref = (
        (torch.randn(hidden, inter, dtype=torch.float32) * 0.1).to(torch.bfloat16).detach().requires_grad_(train_down)
    )

    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    wg_fp8 = wg_ref.detach().clone().requires_grad_(True)
    wu_fp8 = wu_ref.detach().clone().requires_grad_(True)
    wd_fp8 = wd_ref.detach().clone().requires_grad_(train_down)

    gate_ref = F.linear(x_ref, wg_ref)
    up_ref = F.linear(x_ref, wu_ref)
    if act_kind == "geglu_tanh":
        act_ref = F.gelu(gate_ref.float(), approximate="tanh") * up_ref.float()
        out_fp8 = sm90_fp8.sm90_rowwise_fp8_geglu_mlp(x_fp8, wg_fp8, wu_fp8, wd_fp8, bwd_mode=bwd_mode)
    else:
        act_ref = F.silu(gate_ref.float()) * up_ref.float()
        out_fp8 = sm90_fp8.sm90_rowwise_fp8_swiglu_mlp(x_fp8, wg_fp8, wu_fp8, wd_fp8, bwd_mode=bwd_mode)
    out_ref = F.linear(act_ref.to(torch.bfloat16), wd_ref)

    grad_out = (torch.randn_like(out_ref, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    out_ref.backward(grad_out)
    out_fp8.backward(grad_out)

    assert torch.isfinite(out_fp8).all()
    assert _rel_l2(out_fp8, out_ref) < 0.08
    assert F.cosine_similarity(out_fp8.float().flatten(), out_ref.float().flatten(), dim=0).item() > 0.995
    assert _rel_l2(x_fp8.grad, x_ref.grad) < 0.08
    assert F.cosine_similarity(x_fp8.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item() > 0.995
    assert _rel_l2(wg_fp8.grad, wg_ref.grad) < 0.08
    assert _rel_l2(wu_fp8.grad, wu_ref.grad) < 0.08
    if train_down:
        assert _rel_l2(wd_fp8.grad, wd_ref.grad) < 0.08
    else:
        assert wd_fp8.grad is None


@pytest.mark.parametrize("act_kind", ["swiglu", "geglu_tanh"])
def test_end_to_end_protected_stack_loss_drift_under_half_percent(act_kind):
    """6-layer pre-RMSNorm residual MLP + CE head with layers [0, 1, 4, 5] in BF16 and [2, 3] in rowwise FP8."""
    torch.manual_seed(2026)
    num_layers, tokens, hidden, inter, vocab = 6, 32, 64, 128, 64
    in_scale = hidden**-0.5
    down_scale = (2 * num_layers * inter) ** -0.5

    x0 = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    targets = torch.randint(0, vocab, (tokens,))
    lm_head = torch.randn(vocab, hidden, dtype=torch.bfloat16) * in_scale

    weights = [
        (
            torch.randn(inter, hidden, dtype=torch.bfloat16) * in_scale,
            torch.randn(inter, hidden, dtype=torch.bfloat16) * in_scale,
            torch.randn(hidden, inter, dtype=torch.bfloat16) * down_scale,
        )
        for _ in range(num_layers)
    ]

    def _act_fn(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        if act_kind == "geglu_tanh":
            return (F.gelu(g.float(), approximate="tanh") * u.float()).to(torch.bfloat16)
        return (F.silu(g.float()) * u.float()).to(torch.bfloat16)

    fp8_mlp = sm90_fp8.sm90_rowwise_fp8_geglu_mlp if act_kind == "geglu_tanh" else sm90_fp8.sm90_rowwise_fp8_swiglu_mlp

    h_ref = x0.clone()
    h_fp8 = x0.clone()
    for idx, (wg, wu, wd) in enumerate(weights):
        n_ref = F.rms_norm(h_ref, (hidden,))
        h_ref = h_ref + F.linear(_act_fn(F.linear(n_ref, wg), F.linear(n_ref, wu)), wd)

        n_fp8 = F.rms_norm(h_fp8, (hidden,))
        if sm90_fp8.is_eligible_mlp_layer(idx, num_layers):
            delta = fp8_mlp(n_fp8, wg, wu, wd)
        else:
            delta = F.linear(_act_fn(F.linear(n_fp8, wg), F.linear(n_fp8, wu)), wd)
        h_fp8 = h_fp8 + delta

    loss_ref = F.cross_entropy(F.linear(F.rms_norm(h_ref, (hidden,)), lm_head).float(), targets)
    loss_fp8 = F.cross_entropy(F.linear(F.rms_norm(h_fp8, (hidden,)), lm_head).float(), targets)
    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / abs(loss_ref.item())
    assert rel_loss_drift < 0.005, f"Relative CE loss drift {rel_loss_drift:.6f} exceeded 0.5%"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
