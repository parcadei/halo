"""CPU unit tests for Hopper SM90 pre-quantized frozen-base Fast-Accum FP8 LoRA."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp import sm90_fp8_lora as mod
from halo.models.families.inkling2 import _stamp_inkling2_layer_indices


def test_env_defaults_are_fail_closed_and_fast_accum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_SM90_FP8_LORA", raising=False)
    monkeypatch.delenv("HALO_SM90_FP8_LORA_FAST_ACCUM", raising=False)
    monkeypatch.delenv("HALO_SM90_FP8_LORA_BWD", raising=False)
    monkeypatch.delenv("HALO_SM90_FP8_LORA_MIN_TOKENS", raising=False)

    assert mod.sm90_fp8_lora_enabled() is False
    assert mod.sm90_fp8_lora_fast_accum() is True
    assert mod.sm90_fp8_lora_backward_mode() == "fp8"
    assert mod.sm90_fp8_lora_min_tokens() == mod.DEFAULT_MIN_TOKENS

    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_FAST_ACCUM", "0")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_BWD", "bf16")
    assert mod.sm90_fp8_lora_enabled() is True
    assert mod.sm90_fp8_lora_fast_accum() is False
    assert mod.sm90_fp8_lora_backward_mode() == "bf16"


def test_interior_layer_protection_fail_closed() -> None:
    assert mod.is_eligible_lora_layer(None, 24) is False
    assert mod.is_eligible_lora_layer(5, None) is False
    assert mod.is_eligible_lora_layer(2, 0) is False
    assert mod.is_eligible_lora_layer(2, 4) is False

    eligible = [i for i in range(24) if mod.is_eligible_lora_layer(i, 24)]
    assert eligible == list(range(2, 22))
    for protected in (0, 1, 22, 23):
        assert mod.is_eligible_lora_layer(protected, 24) is False


def test_frozen_weight_prequantization_caches_once_and_invalidates(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = nn.Module()
    base_w = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16), requires_grad=False)

    quant_calls = 0
    orig_quant = mod.quantize_rowwise_fp8

    def _counting_quant(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal quant_calls
        quant_calls += 1
        return orig_quant(t)

    monkeypatch.setattr(mod, "quantize_rowwise_fp8", _counting_quant)

    # First call quantizes row + col once (2 quant calls total).
    first = mod.get_or_quantize_frozen_weight(owner, base_w, need_col=True)
    assert first is not None
    assert quant_calls == 2
    assert first.w_fp8_row.dtype == torch.float8_e4m3fn
    assert first.w_fp8_col is not None and first.w_fp8_col.dtype == torch.float8_e4m3fn
    assert first.scale_row.shape == (64, 1)
    assert first.scale_col is not None and first.scale_col.shape == (64, 1)

    # Second call hits cache with zero extra quantizations.
    second = mod.get_or_quantize_frozen_weight(owner, base_w, need_col=True)
    assert second is first
    assert quant_calls == 2

    # Prefix view (e.g. 4-way vs 6-way packed base sharing data_ptr) caches distinctly by shape.
    prefix_view = base_w[:32]
    prefix_entry = mod.get_or_quantize_frozen_weight(owner, prefix_view, need_col=True)
    assert prefix_entry is not None and prefix_entry is not first
    assert prefix_entry.w_fp8_row.shape == (32, 64)
    assert quant_calls == 4
    assert mod.get_or_quantize_frozen_weight(owner, base_w, need_col=True) is first
    assert mod.get_or_quantize_frozen_weight(owner, prefix_view, need_col=True) is prefix_entry
    assert quant_calls == 4

    # In-place mutation increments _version and triggers re-quantization.
    with torch.no_grad():
        base_w.mul_(1.0)
    refreshed = mod.get_or_quantize_frozen_weight(owner, base_w, need_col=True)
    assert refreshed is not None and refreshed is not first
    assert quant_calls == 6

    # Deepcopy drops cached FP8 buffers cleanly.
    copied = copy.deepcopy(owner)
    assert getattr(copied, mod._FROZEN_FP8_CACHE_ATTR, None) is None

    # Trainable base weight is strictly refused.
    trainable_w = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16), requires_grad=True)
    assert mod.get_or_quantize_frozen_weight(owner, trainable_w, need_col=True) is None


def test_cuda_graph_capture_hit_allowed_miss_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = nn.Module()
    w_warm = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16), requires_grad=False)
    w_cold = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16), requires_grad=False)

    warm_entry = mod.get_or_quantize_frozen_weight(owner, w_warm, need_col=True)
    assert warm_entry is not None

    monkeypatch.setattr(mod, "_is_cuda_graph_capturing", lambda _dev: True)
    # Warm cache hit succeeds with zero allocations during capture.
    assert mod.get_or_quantize_frozen_weight(owner, w_warm, need_col=True) is warm_entry
    # Cold cache miss fails closed to None during capture.
    assert mod.get_or_quantize_frozen_weight(owner, w_cold, need_col=True) is None


def test_single_lora_linear_fast_accum_flag_and_tight_fwd_bwd_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(42)
    t_len, hidden, out_dim, rank = 64, 128, 128, 16
    scaling = 2.0

    x_ref = torch.randn(2, t_len // 2, hidden, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    base_w = nn.Parameter(torch.randn(out_dim, hidden, dtype=torch.bfloat16) * (hidden**-0.5), requires_grad=False)
    lora_a_ref = nn.Parameter(torch.randn(rank, hidden, dtype=torch.float32) * 0.05)
    lora_b_ref = nn.Parameter(torch.randn(out_dim, rank, dtype=torch.float32) * 0.05)
    lora_a_fp8 = nn.Parameter(lora_a_ref.detach().clone())
    lora_b_fp8 = nn.Parameter(lora_b_ref.detach().clone())

    # Reference exact BF16 forward + backward.
    y_ref = F.linear(x_ref, base_w) + scaling * F.linear(
        F.linear(x_ref, lora_a_ref.to(torch.bfloat16)), lora_b_ref.to(torch.bfloat16)
    )
    target = torch.randn_like(y_ref)
    loss_ref = F.mse_loss(y_ref.float(), target.float())
    loss_ref.backward()

    # Spy on _scaled_mm_rowwise to assert use_fast_accum=True in both fwd and bwd.
    fast_accum_seen: list[bool] = []
    orig_scaled_mm = mod._scaled_mm_rowwise

    def _spy_scaled_mm(*args, **kwargs):
        fast_accum_seen.append(bool(kwargs.get("use_fast_accum", False)))
        return orig_scaled_mm(*args, **kwargs)

    monkeypatch.setattr(mod, "_scaled_mm_rowwise", _spy_scaled_mm)

    owner = nn.Module()
    y_fp8 = mod.sm90_fp8_frozen_lora_linear(
        owner,
        x_fp8,
        base_w,
        lora_a_fp8,
        lora_b_fp8,
        scaling,
        bwd_mode="fp8",
        use_fast_accum=True,
    )
    loss_fp8 = F.mse_loss(y_fp8.float(), target.float())
    loss_fp8.backward()

    assert fast_accum_seen == [True, True]

    # Strict < 0.5% relative loss drift.
    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss_drift < 0.005, f"loss drift too large: {rel_loss_drift:.6f}"

    # Tight forward & gradient cosine similarity (> 0.995).
    for name, a, b in (
        ("y", y_fp8, y_ref),
        ("dx", x_fp8.grad, x_ref.grad),
        ("dA", lora_a_fp8.grad, lora_a_ref.grad),
        ("dB", lora_b_fp8.grad, lora_b_ref.grad),
    ):
        assert a is not None and b is not None
        cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
        assert cos > 0.995, f"{name} cosine similarity too low: {cos:.6f}"


def test_packed_frozen_linear_group_fwd_bwd_parity_full_and_partial() -> None:
    torch.manual_seed(7)
    t_len, hidden = 48, 128
    out_widths = (128, 64, 32)
    total_out = sum(out_widths)
    lora_slots = (0, 2)
    ranks = (16, 8)
    scalings = (2.0, 1.0)

    x_ref = torch.randn(1, t_len, hidden, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    packed_w = nn.Parameter(torch.randn(total_out, hidden, dtype=torch.bfloat16) * (hidden**-0.5), requires_grad=False)

    a_ref = [nn.Parameter(torch.randn(r, hidden, dtype=torch.float32) * 0.05) for r in ranks]
    b_ref = [
        nn.Parameter(torch.randn(out_widths[s], r, dtype=torch.float32) * 0.05)
        for s, r in zip(lora_slots, ranks, strict=True)
    ]
    a_fp8 = [nn.Parameter(p.detach().clone()) for p in a_ref]
    b_fp8 = [nn.Parameter(p.detach().clone()) for p in b_ref]

    # Reference exact BF16 forward + backward.
    base_outs = F.linear(x_ref, packed_w).split(out_widths, dim=-1)
    ref_outs = list(base_outs)
    for idx, slot in enumerate(lora_slots):
        ref_outs[slot] = ref_outs[slot] + scalings[idx] * F.linear(
            F.linear(x_ref, a_ref[idx].to(torch.bfloat16)), b_ref[idx].to(torch.bfloat16)
        )
    targets = [torch.randn_like(o) for o in ref_outs]
    loss_ref = sum(F.mse_loss(o.float(), t.float()) for o, t in zip(ref_outs, targets, strict=True))
    loss_ref.backward()

    owner = nn.Module()
    fp8_outs = mod.sm90_fp8_packed_frozen_linear_group(
        owner,
        x_fp8,
        packed_w,
        out_widths,
        lora_slots,
        scalings,
        None,
        *a_fp8,
        *b_fp8,
        bwd_mode="fp8",
        use_fast_accum=True,
    )
    loss_fp8 = sum(F.mse_loss(o.float(), t.float()) for o, t in zip(fp8_outs, targets, strict=True))
    loss_fp8.backward()

    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss_drift < 0.005, f"packed loss drift too large: {rel_loss_drift:.6f}"
    assert x_fp8.grad is not None and x_ref.grad is not None
    cos_dx = F.cosine_similarity(x_fp8.grad.float().reshape(-1), x_ref.grad.float().reshape(-1), dim=0).item()
    assert cos_dx > 0.995, f"packed dx cosine too low: {cos_dx:.6f}"
    for idx in range(len(lora_slots)):
        assert a_fp8[idx].grad is not None and a_ref[idx].grad is not None
        assert b_fp8[idx].grad is not None and b_ref[idx].grad is not None
        cos_a = F.cosine_similarity(a_fp8[idx].grad.reshape(-1), a_ref[idx].grad.reshape(-1), dim=0).item()
        cos_b = F.cosine_similarity(b_fp8[idx].grad.reshape(-1), b_ref[idx].grad.reshape(-1), dim=0).item()
        assert cos_a > 0.995 and cos_b > 0.995

    # Partial gradient (middle output unused -> None grad) falls back cleanly in backward without crashing.
    x_part = x_ref.detach().clone().requires_grad_(True)
    part_outs = mod.sm90_fp8_packed_frozen_linear_group(
        owner,
        x_part,
        packed_w,
        out_widths,
        lora_slots,
        scalings,
        None,
        *[nn.Parameter(p.detach().clone()) for p in a_ref],
        *[nn.Parameter(p.detach().clone()) for p in b_ref],
        bwd_mode="fp8",
        use_fast_accum=True,
    )
    (part_outs[0].float().pow(2).mean() + part_outs[2].float().pow(2).mean()).backward()
    assert x_part.grad is not None and torch.isfinite(x_part.grad).all()


def test_stamp_inkling2_layer_indices_protects_boundary_layers() -> None:
    def _make_layer() -> nn.Module:
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias"):
            proj = nn.Module()
            proj.linear = nn.Linear(16, 16, bias=False)
            setattr(layer.self_attn, name, proj)
        layer.mlp_message_gate = nn.Module()
        return layer

    text_model = SimpleNamespace(layers=nn.ModuleList([_make_layer() for _ in range(8)]))
    _stamp_inkling2_layer_indices(text_model)  # type: ignore[arg-type]

    for idx, layer in enumerate(text_model.layers):
        for target in (layer, layer.self_attn, layer.self_attn.o_proj.linear, layer.mlp_message_gate):
            assert target._halo_layer_idx == idx
            assert target._halo_num_layers == 8
        expected = 2 <= idx < 6
        assert (
            mod.is_eligible_lora_layer(layer.self_attn._halo_layer_idx, layer.self_attn._halo_num_layers) is expected
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
