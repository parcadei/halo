"""CPU unit tests for Hopper SM90 fast-accum rowwise FP8 grouped MoE kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import sm90_fp8_moe


def _ref_gptoss_swiglu(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    expert_ids: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    interleaved: bool = True,
) -> torch.Tensor:
    gu = gate_up.float()
    if bias is not None:
        gu = gu + bias.index_select(0, expert_ids.long()).float()
    if interleaved:
        g = gu[..., ::2]
        u = gu[..., 1::2]
    else:
        g, u = gu.chunk(2, dim=-1)
    g_c = g.clamp(max=limit)
    u_c = u.clamp(min=-limit, max=limit)
    return g_c * torch.sigmoid(alpha * g_c) * (u_c + 1.0)


def _ref_moe_ffn(
    x_sorted: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    offs: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    interleaved: bool = True,
) -> torch.Tensor:
    n_rows = int(x_sorted.shape[0])
    gate_up = torch.empty((n_rows, w1.shape[-1]), dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            gate_up[start:end] = x_sorted[start:end].float() @ w1[e].float()
        start = end
    act = _ref_gptoss_swiglu(gate_up, b1, expert_ids, alpha=alpha, limit=limit, interleaved=interleaved)
    out = torch.empty((n_rows, w2.shape[-1]), dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = act[start:end] @ w2[e].float()
        start = end
    return out


def test_env_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HALO_SM90_FP8_MOE",
        "HALO_SM90_FP8_MOE_FAST_ACCUM",
        "HALO_SM90_FP8_MOE_FC2_FAST_ACCUM",
        "HALO_SM90_FP8_MOE_BWD",
        "HALO_SM90_FP8_MOE_MIN_TOKENS",
        "HALO_SM90_FP8_MOE_MIN_ROWS_PER_EXPERT",
    ):
        monkeypatch.delenv(var, raising=False)

    assert sm90_fp8_moe.sm90_fp8_moe_enabled() is False
    assert sm90_fp8_moe.sm90_fp8_moe_fast_accum() is True
    assert sm90_fp8_moe.sm90_fp8_moe_fc2_fast_accum() is True
    assert sm90_fp8_moe.sm90_fp8_moe_backward_mode() == "dgrad"
    assert sm90_fp8_moe.sm90_fp8_moe_min_tokens() == 8192
    assert sm90_fp8_moe.sm90_fp8_moe_min_rows_per_expert() == 128

    monkeypatch.setenv("HALO_SM90_FP8_MOE", "1")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FAST_ACCUM", "0")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_BWD", "bf16")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_TOKENS", "4096")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_MIN_ROWS_PER_EXPERT", "64")

    assert sm90_fp8_moe.sm90_fp8_moe_enabled() is True
    assert sm90_fp8_moe.sm90_fp8_moe_fast_accum() is False
    assert sm90_fp8_moe.sm90_fp8_moe_fc2_fast_accum() is False
    assert sm90_fp8_moe.sm90_fp8_moe_backward_mode() == "bf16"
    assert sm90_fp8_moe.sm90_fp8_moe_min_tokens() == 4096
    assert sm90_fp8_moe.sm90_fp8_moe_min_rows_per_expert() == 64

    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "1")
    assert sm90_fp8_moe.sm90_fp8_moe_fc2_fast_accum() is True
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FAST_ACCUM", "1")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "0")
    assert sm90_fp8_moe.sm90_fp8_moe_fc2_fast_accum() is False

    monkeypatch.setenv("HALO_SM90_FP8_MOE_BWD", "invalid_mode")
    assert sm90_fp8_moe.sm90_fp8_moe_backward_mode() == "dgrad"


@pytest.mark.parametrize(
    ("projection", "eligible", "keep"),
    [
        ("FC1", sm90_fp8_moe.is_eligible_moe_fc1_layer, 2),
        ("FC2", sm90_fp8_moe.is_eligible_moe_fc2_layer, 6),
    ],
)
def test_projection_layer_protection(monkeypatch: pytest.MonkeyPatch, projection, eligible, keep) -> None:
    first = f"HALO_SM90_FP8_MOE_{projection}_KEEP_FIRST"
    last = f"HALO_SM90_FP8_MOE_{projection}_KEEP_LAST"
    monkeypatch.delenv(first, raising=False)
    monkeypatch.delenv(last, raising=False)

    for num_layers in (24, 36):
        assert [idx for idx in range(num_layers) if eligible(idx, num_layers)] == list(range(keep, num_layers - keep))
    for args in ((None, 24), (4, None), (0, 0), (-1, 24), (24, 24), (keep, 2 * keep)):
        assert not eligible(*args)

    monkeypatch.setenv(first, "1")
    monkeypatch.setenv(last, "3")
    assert [idx for idx in range(8) if eligible(idx, 8)] == [1, 2, 3, 4]
    monkeypatch.setenv(first, "0")
    monkeypatch.setenv(last, "0")
    assert eligible(0, 1)
    assert not eligible(-1, 1)
    assert not eligible(1, 1)


def test_wave_occupancy_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_SM90_FP8_MOE_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_SM90_FP8_MOE_MIN_ROWS_PER_EXPERT", raising=False)

    # 16 local experts (EP2 on 32-expert GPT-OSS): 8192 rows -> 512/expert -> PASS.
    assert sm90_fp8_moe.meets_wave_occupancy_gate(8192, 16) is True
    assert sm90_fp8_moe.meets_wave_occupancy_gate(16384, 16) is True
    # Below total token floor -> REJECT.
    assert sm90_fp8_moe.meets_wave_occupancy_gate(4096, 16) is False
    # Above total token floor but below 128 rows/expert (e.g., 128 experts * 128 = 16384) -> REJECT.
    assert sm90_fp8_moe.meets_wave_occupancy_gate(8192, 128) is False
    assert sm90_fp8_moe.meets_wave_occupancy_gate(16384, 128) is True
    # Zero / negative inputs -> REJECT.
    assert sm90_fp8_moe.meets_wave_occupancy_gate(0, 16) is False
    assert sm90_fp8_moe.meets_wave_occupancy_gate(8192, 0) is False


def test_fused_gather_quantize_wire_padded() -> None:
    torch.manual_seed(7)
    n_recv, hidden, wire_hidden, total_m = 32, 64, 80, 48
    recv_x = torch.randn((n_recv, wire_hidden), dtype=torch.bfloat16)
    x_slice = recv_x[:, :hidden]
    a_idx = torch.randint(0, n_recv, (total_m,), dtype=torch.int32)

    q, scale = sm90_fp8_moe.fused_gather_quantize_rowwise_fp8(x_slice, a_idx)
    assert q.shape == (total_m, hidden)
    assert q.dtype == torch.float8_e4m3fn
    assert q.is_contiguous()
    assert scale.shape == (total_m,)
    assert scale.dtype == torch.float32

    deq = q.float() * scale.unsqueeze(-1)
    ref = x_slice.index_select(0, a_idx.long()).float()
    rel_err = (deq - ref).norm() / ref.norm().clamp_min(1e-6)
    assert float(rel_err.item()) < 0.035

    # Empty input.
    q0, s0 = sm90_fp8_moe.fused_gather_quantize_rowwise_fp8(x_slice, torch.empty((0,), dtype=torch.int32))
    assert q0.shape == (0, hidden) and s0.shape == (0,)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("with_bias", [True, False])
def test_fused_gptoss_glu_bias_quantize_fp8(interleaved: bool, with_bias: bool) -> None:
    torch.manual_seed(11)
    num_experts, rows, inter = 4, 64, 48
    # Scale by 4.0 to exercise clamp boundaries (|x| > 7.0).
    gate_up = torch.randn((rows, 2 * inter), dtype=torch.bfloat16) * 4.0
    bias = torch.randn((num_experts, 2 * inter), dtype=torch.bfloat16) * 1.5 if with_bias else None
    expert_ids = torch.arange(rows, dtype=torch.int64) % num_experts

    q, scale = sm90_fp8_moe.fused_gptoss_glu_bias_quantize_rowwise_fp8(
        gate_up, bias, expert_ids, alpha=1.702, limit=7.0, interleaved=interleaved
    )
    assert q.shape == (rows, inter)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.shape == (rows,)
    assert scale.dtype == torch.float32

    deq = q.float() * scale.unsqueeze(-1)
    ref = _ref_gptoss_swiglu(gate_up, bias, expert_ids, alpha=1.702, limit=7.0, interleaved=interleaved)
    rel_err = (deq - ref).norm() / ref.norm().clamp_min(1e-6)
    assert float(rel_err.item()) < 0.035


def test_weight_quantize_layout_and_cache_invalidation() -> None:
    torch.manual_seed(19)
    w = torch.randn((4, 64, 128), dtype=torch.bfloat16)

    q_col1, s_col1 = sm90_fp8_moe.quantize_experts_colwise_fp8(w, use_cache=True)
    q_col2, s_col2 = sm90_fp8_moe.quantize_experts_colwise_fp8(w, use_cache=True)
    assert q_col1 is q_col2 and s_col1 is s_col2
    assert q_col1.shape == (4, 64, 128)
    assert q_col1.stride(-2) == 1 and q_col1.stride(-1) == 64
    assert s_col1.shape == (4, 128)

    # In-place optimizer step invalidates cache via _version.
    with torch.no_grad():
        w.add_(0.25)
    q_col3, s_col3 = sm90_fp8_moe.quantize_experts_colwise_fp8(w, use_cache=True)
    assert q_col3 is not q_col1

    q_row1, s_row1 = sm90_fp8_moe.quantize_experts_rowwise_fp8(w, use_cache=True)
    assert q_row1.shape == (4, 128, 64)
    assert q_row1.stride(-2) == 1 and q_row1.stride(-1) == 128
    assert s_row1.shape == (4, 64)


@pytest.mark.parametrize("bwd_mode", ["dgrad", "bf16"])
@pytest.mark.parametrize("interleaved", [True, False])
def test_sm90_fp8_moe_ffn_fwd_bwd_loss_drift(bwd_mode: str, interleaved: bool) -> None:
    torch.manual_seed(42)
    counts = [24, 0, 32, 20]
    total_m = sum(counts)
    num_experts, hidden, inter = len(counts), 64, 64
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    expert_ids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int64), torch.tensor(counts))

    x_base = (torch.randn((total_m, hidden), dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w1_base = (torch.randn((num_experts, hidden, 2 * inter), dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w2_base = (torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    b1_base = (torch.randn((num_experts, 2 * inter), dtype=torch.bfloat16) * 0.1).requires_grad_(True)

    x_fp8 = x_base.detach().clone().requires_grad_(True)
    w1_fp8 = w1_base.detach().clone().requires_grad_(True)
    w2_fp8 = w2_base.detach().clone().requires_grad_(True)
    b1_fp8 = b1_base.detach().clone().requires_grad_(True)

    target = torch.randn((total_m, hidden), dtype=torch.float32) * 0.25

    out_ref = _ref_moe_ffn(x_base, w1_base, w2_base, b1_base, offs, expert_ids, interleaved=interleaved)
    loss_ref = F.mse_loss(out_ref, target)
    loss_ref.backward()

    out_fp8 = sm90_fp8_moe.sm90_fp8_moe_ffn(
        x_fp8, w1_fp8, w2_fp8, b1_fp8, offs, expert_ids, interleaved=interleaved, bwd_mode=bwd_mode
    )
    loss_fp8 = F.mse_loss(out_fp8.float(), target)
    loss_fp8.backward()

    rel_loss_drift = abs(float(loss_fp8.item()) - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-6)
    assert rel_loss_drift < 0.005, f"loss drift {rel_loss_drift:.5f} exceeded 0.5% bound"

    # Empty expert (index 1) must have exact zero gradients.
    assert w1_fp8.grad is not None and torch.count_nonzero(w1_fp8.grad[1]).item() == 0
    assert w2_fp8.grad is not None and torch.count_nonzero(w2_fp8.grad[1]).item() == 0
    assert b1_fp8.grad is not None and torch.count_nonzero(b1_fp8.grad[1]).item() == 0

    for name, g_fp8, g_ref in (
        ("dx", x_fp8.grad, x_base.grad),
        ("dw1", w1_fp8.grad, w1_base.grad),
        ("dw2", w2_fp8.grad, w2_base.grad),
        ("db1", b1_fp8.grad, b1_base.grad),
    ):
        assert g_fp8 is not None and g_ref is not None
        cos = float(F.cosine_similarity(g_fp8.float().reshape(1, -1), g_ref.float().reshape(1, -1)).item())
        assert cos > 0.99, f"{name} cosine similarity too low: {cos:.5f}"


def test_resolve_fp8_projections(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = SimpleNamespace(_halo_layer_idx=8, _halo_num_layers=24)

    def resolve(layer=owner, rows=16384, hidden=2880):
        return sm90_fp8_moe.resolve_sm90_fp8_moe_projections(
            layer, rows, 16, hidden, 2880, device=torch.device("cpu"), dtype=torch.bfloat16
        )

    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    assert resolve() == (False, False)
    monkeypatch.setenv("HALO_SM90_FP8_MOE", "1")
    assert resolve() == (False, False)

    def probe(device, dtype, *, use_fast_accum=None):
        return use_fast_accum is not False

    monkeypatch.setattr(sm90_fp8_moe, "probe_sm90_fp8_grouped_mm", probe)
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "1")
    assert resolve() == (True, True)
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "0")
    assert resolve() == (True, False)
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "1")
    assert resolve(rows=2048) == (False, False)
    assert resolve(hidden=2884) == (False, False)
    assert resolve(None) == (False, False)
    assert resolve(SimpleNamespace()) == (False, False)
    for layer_idx, expected in ((1, (False, False)), (5, (True, False)), (6, (True, True)), (18, (True, False))):
        owner._halo_layer_idx = layer_idx
        assert resolve() == expected

    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC1_KEEP_FIRST", "10")
    owner._halo_layer_idx = 8
    assert resolve() == (False, True)


@pytest.mark.parametrize(
    ("use_fc1", "use_fc2", "remat"), [(True, False, True), (True, True, False), (False, True, True)]
)
def test_sonic_moe_wiring_default_off_and_fp8_parity(monkeypatch: pytest.MonkeyPatch, use_fc1, use_fc2, remat) -> None:
    pytest.importorskip("triton")
    from halo.distributed.expert_parallel.families import gptoss_sonic_moe  # noqa: PLC0415
    from halo.kernels.moe_route_sort import sort_routing_by_expert  # noqa: PLC0415

    torch.manual_seed(73)
    n_tokens, hidden, wire_hidden, inter, num_experts, top_k = 16, 64, 64, 64, 4, 2
    recv_x = torch.randn((n_tokens, wire_hidden), dtype=torch.bfloat16) * 0.5
    w1 = torch.randn((num_experts, hidden, 2 * inter), dtype=torch.bfloat16) * 0.2
    w2 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.2
    b1 = torch.randn((num_experts, 2 * inter), dtype=torch.bfloat16) * 0.1
    b2 = torch.randn((num_experts, hidden), dtype=torch.bfloat16) * 0.1
    experts = torch.tensor([[e % num_experts, (e + 1) % num_experts] for e in range(n_tokens)], dtype=torch.long)
    weights = torch.full((n_tokens, top_k), 0.5, dtype=torch.float32)

    sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_experts, None
    )
    owner = SimpleNamespace(_halo_layer_idx=5, _halo_num_layers=24)

    # 1. Default OFF: exact BF16 SonicMoE path runs untouched.
    monkeypatch.delenv("HALO_SM90_FP8_MOE", raising=False)
    out_bf16, gu_bf16, cu_offs, lpt, a_idx, _, _, pre_has_bias = gptoss_sonic_moe._sonic_expert_forward_body(
        recv_x,
        sorted_weights,
        w1,
        w2,
        b1,
        b2,
        sorted_token_idx,
        sorted_expert_ids,
        offs,
        inv_map,
        None,
        hidden,
        wire_hidden,
        1.702,
        7.0,
        torch.bfloat16,
        "grouped_mm",
        interleaved=True,
        owner=owner,
    )
    grad_out = torch.randn_like(out_bf16) * 0.25
    dx_bf16, _, _, _, _, _ = gptoss_sonic_moe._sonic_expert_backward_dx_and_db(
        grad_out,
        recv_x,
        gu_bf16,
        sorted_weights,
        w1,
        w2,
        b1,
        b2,
        sorted_token_idx,
        sorted_expert_ids,
        offs,
        cu_offs,
        lpt,
        a_idx,
        inv_map,
        hidden_dim=hidden,
        wire_hidden=wire_hidden,
        alpha=1.702,
        limit=7.0,
        output_dtype=torch.bfloat16,
        quack_mode="grouped_mm",
        need_dx=True,
        need_ds=True,
        need_db1=True,
        need_db2=True,
        interleaved=True,
        preact_has_bias=pre_has_bias,
        owner=owner,
    )

    # 2. Force FP8 MoE path active on CPU simulation and verify tight fwd+bwd parity.
    monkeypatch.setattr(
        gptoss_sonic_moe, "resolve_sm90_fp8_moe_projections", lambda *args, **kwargs: (use_fc1, use_fc2)
    )
    monkeypatch.setenv("HALO_SM90_FP8_MOE_BWD", "dgrad")
    monkeypatch.setenv("HALO_SM90_FP8_MOE_FC2_FAST_ACCUM", "0")
    calls = []

    def track(name, op):
        def launch(*args, **kwargs):
            calls.append((name, kwargs.get("use_fast_accum")))
            return op(*args, **kwargs)

        return launch

    for name in ("fc1", "prequant", "dx2", "dx1"):
        attr = f"sm90_fp8_grouped_mm_{name}"
        monkeypatch.setattr(gptoss_sonic_moe, attr, track(name, getattr(gptoss_sonic_moe, attr)))
    out_fp8, gu_fp8, cu_offs2, lpt2, a_idx2, _, _, pre_has_bias2 = gptoss_sonic_moe._sonic_expert_forward_body(
        recv_x,
        sorted_weights,
        w1,
        w2,
        b1,
        b2,
        sorted_token_idx,
        sorted_expert_ids,
        offs,
        inv_map,
        None,
        hidden,
        wire_hidden,
        1.702,
        7.0,
        torch.bfloat16,
        "grouped_mm",
        interleaved=True,
        remat_gate_up=remat,
        owner=owner,
    )
    dx_fp8, _, _, _, _, _ = gptoss_sonic_moe._sonic_expert_backward_dx_and_db(
        grad_out,
        recv_x,
        gu_fp8,
        sorted_weights,
        w1,
        w2,
        b1,
        b2,
        sorted_token_idx,
        sorted_expert_ids,
        offs,
        cu_offs2,
        lpt2,
        a_idx2,
        inv_map,
        hidden_dim=hidden,
        wire_hidden=wire_hidden,
        alpha=1.702,
        limit=7.0,
        output_dtype=torch.bfloat16,
        quack_mode="grouped_mm",
        need_dx=True,
        need_ds=True,
        need_db1=True,
        need_db2=True,
        interleaved=True,
        preact_has_bias=pre_has_bias2,
        owner=owner,
    )

    assert pre_has_bias2 is False
    assert (gu_fp8 is None) == remat
    assert calls.count(("fc1", None)) == int(use_fc1) * (1 + int(remat))
    assert calls.count(("dx1", None)) == int(use_fc1)
    assert calls.count(("prequant", False)) == int(use_fc2)
    assert calls.count(("dx2", False)) == int(use_fc2)
    assert len(calls) == int(use_fc1) * (2 + int(remat)) + int(use_fc2) * 2
    target = torch.randn_like(out_bf16, dtype=torch.float32) * 0.25
    loss_bf16 = float(F.mse_loss(out_bf16.float(), target).item())
    loss_fp8 = float(F.mse_loss(out_fp8.float(), target).item())
    assert abs(loss_fp8 - loss_bf16) / max(abs(loss_bf16), 1e-6) < 0.005
    assert dx_fp8 is not None and dx_bf16 is not None
    cos_dx = float(F.cosine_similarity(dx_fp8.float().reshape(1, -1), dx_bf16.float().reshape(1, -1)).item())
    assert cos_dx > 0.99


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
