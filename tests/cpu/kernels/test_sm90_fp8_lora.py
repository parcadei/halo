"""CPU unit tests for Hopper SM90 pre-quantized frozen-base Fast-Accum FP8 LoRA."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels import fused_lora
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.lowp import sm90_fp8_lora as mod
from halo.models.tape_sac import CalibrationReading, LayerTier, resolve_tape_sac_plan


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
    assert mod.is_eligible_lora_layer(None, 48) is False
    assert mod.is_eligible_lora_layer(5, None) is False
    assert mod.is_eligible_lora_layer(2, 0) is False
    assert mod.is_eligible_lora_layer(2, 4) is False

    eligible = [i for i in range(48) if mod.is_eligible_lora_layer(i, 48)]
    assert eligible == list(range(2, 46))
    for protected in (0, 1, 46, 47):
        assert mod.is_eligible_lora_layer(protected, 48) is False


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

    # Prefix view sharing data_ptr caches distinctly by shape.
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

    y_ref = F.linear(x_ref, base_w) + scaling * F.linear(
        F.linear(x_ref, lora_a_ref.to(torch.bfloat16)), lora_b_ref.to(torch.bfloat16)
    )
    target = torch.randn_like(y_ref)
    loss_ref = F.mse_loss(y_ref.float(), target.float())
    loss_ref.backward()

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

    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss_drift < 0.005, f"loss drift too large: {rel_loss_drift:.6f}"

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


def _make_peft_lora_linear(in_dim: int, out_dim: int, rank: int = 16, alpha: int = 32) -> PeftLoraLinear:
    base = nn.Linear(in_dim, out_dim, bias=False, dtype=torch.bfloat16)
    base.weight.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0)
    lora = PeftLoraLinear(base, adapter_name="default", config=cfg, r=rank, lora_alpha=alpha, lora_dropout=0.0)
    with torch.no_grad():
        lora.lora_A["default"].weight.normal_(0.0, 0.05)
        lora.lora_B["default"].weight.normal_(0.0, 0.05)
    return lora


def test_fused_lora_dispatch_default_off_and_opt_in_fp8_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(123)
    hidden, out_dim = 128, 128
    lora_ref = _make_peft_lora_linear(hidden, out_dim)
    lora_fp8 = copy.deepcopy(lora_ref)
    lora_fp8._halo_layer_idx = 5
    lora_fp8._halo_num_layers = 24

    x_ref = torch.randn(2, 32, hidden, dtype=torch.bfloat16, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)

    # Default off: HALO_SM90_FP8_LORA unset -> exact BF16 path, zero FP8 cache created.
    monkeypatch.delenv("HALO_SM90_FP8_LORA", raising=False)
    y_ref = fused_lora.fused_lora_linear(lora_ref, x_ref)
    y_off = fused_lora.fused_lora_linear(lora_fp8, x_off)
    assert torch.equal(y_ref, y_off)
    assert getattr(lora_fp8, mod._FROZEN_FP8_CACHE_ATTR, None) is None

    target = torch.randn_like(y_ref)
    loss_ref = F.mse_loss(y_ref.float(), target.float())
    loss_ref.backward()

    # Opt-in on interior layer (with CPU SM90 predicate patched for unit testing).
    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_MIN_TOKENS", "32")
    monkeypatch.setattr(mod, "supports_sm90_fp8_lora", lambda _dev, dt: dt == torch.bfloat16)

    y_fp8 = fused_lora.fused_lora_linear(lora_fp8, x_fp8)
    loss_fp8 = F.mse_loss(y_fp8.float(), target.float())
    loss_fp8.backward()

    assert getattr(lora_fp8, mod._FROZEN_FP8_CACHE_ATTR, None) is not None
    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss_drift < 0.005, f"fused_lora_linear loss drift too large: {rel_loss_drift:.6f}"
    for name, a, b in (
        ("dx", x_fp8.grad, x_ref.grad),
        ("dA", lora_fp8.lora_A["default"].weight.grad, lora_ref.lora_A["default"].weight.grad),
        ("dB", lora_fp8.lora_B["default"].weight.grad, lora_ref.lora_B["default"].weight.grad),
    ):
        assert a is not None and b is not None
        cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
        assert cos > 0.995, f"fused_lora_linear {name} cosine too low: {cos:.6f}"

    # Boundary layer (idx=1 of 24) stays exact BF16 even when HALO_SM90_FP8_LORA=1.
    lora_boundary = copy.deepcopy(lora_ref)
    lora_boundary._halo_layer_idx = 1
    lora_boundary._halo_num_layers = 24
    y_boundary = fused_lora.fused_lora_linear(lora_boundary, x_ref.detach())
    assert torch.equal(y_boundary, y_ref.detach())
    assert getattr(lora_boundary, mod._FROZEN_FP8_CACHE_ATTR, None) is None


def test_fused_packed_lora_dispatch_opt_in_fp8_mixed_lora_and_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(99)
    hidden = 128
    q_ref = _make_peft_lora_linear(hidden, 128)
    k_ref = _make_peft_lora_linear(hidden, 64)
    gate_ref = nn.Linear(hidden, 64, bias=False, dtype=torch.bfloat16)
    gate_ref.weight.requires_grad_(False)

    owner_ref = nn.Module()
    owner_fp8 = nn.Module()
    owner_fp8._halo_layer_idx = 4
    owner_fp8._halo_num_layers = 24
    q_fp8 = copy.deepcopy(q_ref)
    k_fp8 = copy.deepcopy(k_ref)
    gate_fp8 = copy.deepcopy(gate_ref)

    x_ref = torch.randn(2, 32, hidden, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)

    monkeypatch.delenv("HALO_SM90_FP8_LORA", raising=False)
    ref_packed = fused_lora.try_fused_packed_lora_linear(
        owner_ref, "_packed", (q_ref, k_ref, gate_ref), x_ref, return_packed=True
    )
    assert isinstance(ref_packed, torch.Tensor)
    target = torch.randn_like(ref_packed)
    loss_ref = F.mse_loss(ref_packed.float(), target.float())
    loss_ref.backward()

    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_MIN_TOKENS", "32")
    monkeypatch.setattr(mod, "supports_sm90_fp8_lora", lambda _dev, dt: dt == torch.bfloat16)

    fp8_packed = fused_lora.try_fused_packed_lora_linear(
        owner_fp8, "_packed", (q_fp8, k_fp8, gate_fp8), x_fp8, return_packed=True
    )
    assert isinstance(fp8_packed, torch.Tensor)
    loss_fp8 = F.mse_loss(fp8_packed.float(), target.float())
    loss_fp8.backward()

    assert getattr(owner_fp8, mod._FROZEN_FP8_CACHE_ATTR, None) is not None
    rel_loss_drift = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss_drift < 0.005, f"packed loss drift too large: {rel_loss_drift:.6f}"
    assert x_fp8.grad is not None and x_ref.grad is not None
    cos_dx = F.cosine_similarity(x_fp8.grad.float().reshape(-1), x_ref.grad.float().reshape(-1), dim=0).item()
    assert cos_dx > 0.995, f"packed dx cosine too low: {cos_dx:.6f}"
    for m_fp8, m_ref in ((q_fp8, q_ref), (k_fp8, k_ref)):
        for attr in ("lora_A", "lora_B"):
            g_fp8 = getattr(m_fp8, attr)["default"].weight.grad
            g_ref = getattr(m_ref, attr)["default"].weight.grad
            assert g_fp8 is not None and g_ref is not None
            cos = F.cosine_similarity(g_fp8.float().reshape(-1), g_ref.float().reshape(-1), dim=0).item()
            assert cos > 0.995


def test_stamp_muse_glimmer_layer_indices_protects_boundary_layers() -> None:
    def _make_layer() -> nn.Module:
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
            setattr(layer.self_attn, name, nn.Linear(16, 16, bias=False))
        layer.mlp = nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, nn.Linear(16, 16, bias=False))
        return layer

    language_model = SimpleNamespace(layers=nn.ModuleList([_make_layer() for _ in range(8)]))
    model = SimpleNamespace(language_model=language_model)
    assert mod.stamp_decoder_layer_indices(model) == 8

    for idx, layer in enumerate(language_model.layers):
        for target in (
            layer,
            layer.self_attn,
            layer.self_attn.q_proj,
            layer.self_attn.o_proj,
            layer.self_attn.gate_proj,
            layer.mlp,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            assert target._halo_layer_idx == idx
            assert target._halo_num_layers == 8
        expected = 2 <= idx < 6
        assert (
            mod.is_eligible_lora_layer(layer.self_attn._halo_layer_idx, layer.self_attn._halo_num_layers) is expected
        )
        assert mod.is_eligible_lora_layer(layer.mlp._halo_layer_idx, layer.mlp._halo_num_layers) is expected


def test_single_copy_keeps_exact_state_dict_and_eager_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    lora = _make_peft_lora_linear(128, 256)
    lora._halo_layer_idx, lora._halo_num_layers = 2, 6
    weight = lora.base_layer.weight.detach().clone()
    x = torch.randn(17, 128, dtype=torch.bfloat16)
    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_SINGLE_COPY", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_MIN_TOKENS", "0")
    monkeypatch.setitem(mod.blockwise_probe_cache, x.device, False)
    original = lora.base_layer.weight
    fused_lora.fused_lora_linear(lora, x)
    assert lora.base_layer.weight is original

    monkeypatch.setitem(mod.blockwise_probe_cache, x.device, True)
    fused_lora.fused_lora_linear(lora, x)
    offloaded = lora.base_layer.weight
    assert mod.is_offloaded_fp8_lora_weight(offloaded)
    assert isinstance(offloaded, nn.Parameter) and not offloaded.requires_grad
    assert (offloaded.shape, offloaded.dtype, offloaded.device) == (weight.shape, weight.dtype, weight.device)
    assert torch.equal(lora.state_dict()["base_layer.weight"], weight)
    assert torch.equal(lora.base_layer(x), F.linear(x, weight))

    checkpoint = lora.state_dict()
    updated = weight + 1
    checkpoint["base_layer.weight"] = updated
    lora.load_state_dict(checkpoint)
    actual = fused_lora.fused_lora_linear(lora, x)
    ref = _make_peft_lora_linear(128, 256)
    ref._halo_layer_idx, ref._halo_num_layers = 2, 6
    ref.load_state_dict(checkpoint)
    torch.testing.assert_close(actual, fused_lora.fused_lora_linear(ref, x), rtol=0, atol=0)
    assert torch.equal(lora.state_dict()["base_layer.weight"], updated)


def test_blockwise_transpose_and_bucketed_activation_scratch() -> None:
    w = torch.arange(256 * 384, dtype=torch.float32).view(256, 384).remainder(67).bfloat16()
    q, scales = mod._quantize_block_weight(w)
    assert scales.shape == (2, 3)
    scratch = mod._Fp8Scratch()
    wt = scratch.transpose_weight(q)
    assert wt.shape == (384, 256) and wt.stride() == (256, 1)
    assert wt.t().stride() == (1, 256)
    assert torch.equal(wt.view(torch.uint8), q.view(torch.uint8).t())
    assert scratch.transpose_weight(q).data_ptr() == wt.data_ptr()
    a, s = scratch.rows(w, 32, 0)
    b, _ = scratch.rows(w, 240, 0)
    other, _ = scratch.rows(w, 32, 1)
    assert a.data_ptr() == b.data_ptr() != other.data_ptr()
    assert s.shape == (32, 3) and s.stride() == (1, 32)


def test_single_copy_packed_group_reuses_plan_when_a_branch_is_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = nn.Module()
    owner._halo_layer_idx, owner._halo_num_layers = 2, 6
    lora = _make_peft_lora_linear(128, 128)
    plain = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    weights = tuple(layer.weight.detach().clone() for layer in (lora.base_layer, plain))
    x = torch.ones(17, 128, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_SINGLE_COPY", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_MIN_TOKENS", "0")
    monkeypatch.setitem(mod.blockwise_probe_cache, x.device, True)

    first = fused_lora.try_fused_packed_lora_linear(owner, "_packed", (lora, plain), x)
    assert first is not None
    assert [p.size(-1) for p in first] == [128, 256]
    first[1].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is None for p in lora.parameters() if p.requires_grad)
    assert torch.equal(lora.state_dict()["base_layer.weight"], weights[0])
    assert torch.equal(plain.state_dict()["weight"], weights[1])

    def unexpected_quantization(_weight):
        pytest.fail("a repeated packed projection must reuse its single-copy weight")

    monkeypatch.setattr(mod, "_quantize_block_weight", unexpected_quantization)
    second = fused_lora.try_fused_packed_lora_linear(owner, "_packed", (lora, plain), x)
    assert second is not None
    for actual, expected in zip(second, first, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pad_svd_reduces_residual_and_slices_trainable_grads(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(12)
    rank, width = 16, 128
    lora = _make_peft_lora_linear(width, width, rank=rank)
    lora.lora_A["default"].float()
    lora.lora_B["default"].float()
    lora._halo_layer_idx, lora._halo_num_layers = 0, 6
    layer = lora.base_layer
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(-0.7, 0.9, width, dtype=torch.bfloat16).expand_as(layer.weight))
    x = torch.randint(0, 2, (17, width)).mul_(2).sub_(1).bfloat16().requires_grad_()
    a, b = lora.lora_A["default"].weight, lora.lora_B["default"].weight
    scale = lora.scaling["default"]
    weights = tuple((name, param.shape) for name, param in lora.named_parameters() if param.requires_grad)
    monkeypatch.setenv("HALO_SM90_FP8_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_PAD_SVD", "1")
    monkeypatch.setenv("HALO_SM90_FP8_LORA_MIN_TOKENS", "0")
    monkeypatch.setitem(mod.blockwise_probe_cache, x.device, True)

    actual = fused_lora.fused_lora_linear(lora, x)
    q, scales = mod._quantize_block_weight(layer.weight)
    plain_fp8 = mod._blockwise_mm(x.detach(), q, scales)
    target = F.linear(x, layer.weight)
    adapter = F.linear(F.linear(x, a.bfloat16()), b.bfloat16()) * scale
    assert (actual - adapter - target).float().norm() < (plain_fp8 - target).float().norm() * 0.5
    dy = torch.randn_like(actual)
    actual.backward(dy)
    expect_da = mm_fp32((dy @ b.bfloat16()).t(), x.detach()) * scale
    expect_db = mm_fp32(dy.t(), x.detach() @ a.bfloat16().t()) * scale
    torch.testing.assert_close(a.grad, expect_da, rtol=0, atol=0)
    torch.testing.assert_close(b.grad, expect_db, rtol=0, atol=0)
    assert tuple((name, param.shape) for name, param in lora.named_parameters() if param.requires_grad) == weights


@pytest.mark.parametrize("laminar", ["0", "1"])
def test_tape_sac_places_whole_layer_recompute_on_sliding_layers(
    monkeypatch: pytest.MonkeyPatch, laminar: str
) -> None:
    monkeypatch.setenv("HALO_TAPE_SAC_LAMINAR_DP", laminar)
    gib = 1024**3
    reading = CalibrationReading(
        peak=66 * gib,
        head_phase_peak=66 * gib,
        backward_peak=66 * gib,
        layer_t0_bytes=4 * gib,
        layer_t1_bytes=2 * gib,
        layer_t2_bytes=gib,
        layer_input_bytes=gib // 5,
        reserved_peak=70 * gib,
        non_torch_bytes=3 * gib,
        base_alloc_bytes=59 * gib,
        cal_tokens=16384,
        total_device_bytes=141 * gib,
    )
    sliding = tuple(i % 4 != 0 for i in range(52))
    baseline = resolve_tape_sac_plan(reading, len(sliding), is_ep=False)
    planned = resolve_tape_sac_plan(reading, len(sliding), is_ep=False, is_sliding=sliding)
    nf = baseline.counts[-1]
    assert 0 < nf < len(sliding)
    expected = sorted(range(len(sliding)), key=lambda i: not sliding[i])[:nf]
    assert {i for i, tier in enumerate(planned.tiers) if tier == LayerTier.TIER_F} == set(expected)
    assert planned.counts == baseline.counts
    assert planned.predicted_peak_bytes <= planned.budget_bytes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
