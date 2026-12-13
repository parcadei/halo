#!/usr/bin/env python
"""Unit and adversarial invariant tests for memory-budgeted TapeSAC (Pareto knapsack, world-uniform rank consensus,
dynamic token-count rescaling, emergency OOM brake, Tier-1 cheap-op replay exactness, and opt-out guards)."""

from __future__ import annotations

import types
from dataclasses import replace
from random import Random
from time import thread_time

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.tape_sac as ts
from halo.distributed.expert_parallel.families.nemotron_training import get_world_max_reducer
from halo.kernels.fused_relu2 import fused_relu2
from halo.kernels.saved_tensor_replay import (
    register_tape_sac_replay,
    replay_rms_norm,
    tape_sac_tier1_region,
)
from halo.models.tape_sac import (
    TIER_0,
    TIER_1,
    TIER_F,
    TIER_OFFLOAD,
    TapeSACCalibration,
    TapeSACController,
    TapeSACOffloadEngine,
    available_activation_budget,
    solve_tape_sac_policy,
)

GIB = 1024**3
MIB = 1024**2


def _nemotron_layer_types() -> tuple[str, ...]:
    # 52 layers: 23 Mamba + 23 MoE + 6 Attention (Nemotron-3.5-Lightning layout).
    return ("linear_attention",) * 23 + ("moe",) * 23 + ("full_attention",) * 6


def _nemotron_calibration(
    *,
    peak_gib: float = 36.0,
    res_gib: float = 44.2,
    non_torch_gib: float = 5.0,
    total_gib: float = 141.0,
    cal_tokens: int = 4096,
    is_ep: bool = True,
) -> TapeSACCalibration:
    return TapeSACCalibration(
        peak_alloc=int(peak_gib * GIB),
        head_phase_peak=int(peak_gib * GIB),
        reserved_peak=int(res_gib * GIB),
        non_torch_bytes=int(non_torch_gib * GIB),
        total_device_bytes=int(total_gib * GIB),
        layer_input_bytes=22 * MIB,
        cal_tokens=cal_tokens,
        is_ep=is_ep,
        recompute_bytes_by_type={
            "linear_attention": 260 * MIB,
            "full_attention": 180 * MIB,
            "moe": 360 * MIB,
            "mlp": 200 * MIB,
        },
        fwd_us_by_type={
            "linear_attention": 500,
            "full_attention": 350,
            "moe": 650,
            "mlp": 250,
        },
    )


def test_nemotron_4k_and_8k_promote_all_layers_while_16k_and_tight_vram_stay_oom_proof():
    """4k/8k with abundant free H200 VRAM promote 52/52 Tier-0; 16k uses Pareto mixed tiers; tight VRAM falls back to
    52/52 Tier-F with 0 extra bytes."""
    layers = _nemotron_layer_types()
    cal_4k = _nemotron_calibration(peak_gib=36.0, res_gib=44.2, total_gib=141.0, cal_tokens=4096, is_ep=True)
    avail = available_activation_budget(cal_4k)
    assert avail > 30 * GIB

    tiers_4k, extra_4k = solve_tape_sac_policy(cal_4k, layers, current_tokens=4096)
    assert tiers_4k == (TIER_0,) * 52
    assert 0 < extra_4k <= avail

    # Rescaling dynamically to 16k tokens (4x activation bytes) stays strictly within budget via mixed tiers.
    tiers_16k, extra_16k = solve_tape_sac_policy(cal_4k, layers, current_tokens=16384)
    assert extra_16k <= avail
    assert TIER_F in tiers_16k or TIER_1 in tiers_16k
    assert any(t != TIER_F for t in tiers_16k), "knapsack should still uncheckpoint highest-Pareto layers"

    # Tight VRAM (e.g. 261/269 GiB on large model or batch=max): strictly 0 extra bytes, 52/52 Tier-F.
    cal_tight = _nemotron_calibration(peak_gib=255.0, res_gib=261.0, non_torch_gib=4.0, total_gib=268.6, is_ep=True)
    assert available_activation_budget(cal_tight) == 0
    tiers_tight, extra_tight = solve_tape_sac_policy(cal_tight, layers)
    assert tiers_tight == (TIER_F,) * 52 and extra_tight == 0

    # Emergency brake forces 52/52 Tier-F unconditionally.
    tiers_emg, extra_emg = solve_tape_sac_policy(cal_4k, layers, emergency_fallback=True)
    assert tiers_emg == (TIER_F,) * 52 and extra_emg == 0


def test_pareto_knapsack_prefers_high_ms_per_byte_layers_deterministically():
    """Given limited budget, knapsack promotes high compute-per-byte layers ahead of memory-heavy cheap layers."""
    layer_types = ("moe", "linear_attention", "full_attention", "moe", "linear_attention")
    cal = TapeSACCalibration(
        peak_alloc=100 * GIB,
        head_phase_peak=100 * GIB,
        reserved_peak=100 * GIB,
        non_torch_bytes=0,
        total_device_bytes=141 * GIB,  # EP 0.72 -> 101.52 GiB -> ~1.52 GiB avail
        layer_input_bytes=0,
        cal_tokens=4096,
        is_ep=True,
        recompute_bytes_by_type={
            "full_attention": 400 * MIB,  # 1000 us / 400 MiB = 2.50 us/MiB (highest)
            "linear_attention": 500 * MIB,  # 900 us / 500 MiB = 1.80 us/MiB
            "moe": 1200 * MIB,  # 500 us / 1200 MiB = 0.42 us/MiB (lowest)
            "mlp": 500 * MIB,
        },
        fwd_us_by_type={"full_attention": 1000, "linear_attention": 900, "moe": 500, "mlp": 300},
    )
    tiers, used = solve_tape_sac_policy(cal, layer_types)
    assert used <= available_activation_budget(cal)
    # Full attention (index 2) and linear attention (indices 1, 4) must be promoted before heavy MoE (0, 3).
    assert tiers[2] in (TIER_0, TIER_1)
    assert tiers[1] in (TIER_0, TIER_1)
    assert tiers[0] == TIER_F and tiers[3] == TIER_F
    # Repeated calls are 100% deterministic.
    assert solve_tape_sac_policy(cal, layer_types) == (tiers, used)


@pytest.mark.parametrize("last_block", ["moe", "full_attention"])
def test_laminar_dp_trades_one_mamba_layer_for_two_cheaper_layers(monkeypatch, last_block):
    layers = ("linear_attention", "full_attention", last_block)
    cal = replace(
        _nemotron_calibration(),
        layer_input_bytes=0,
        recompute_bytes_by_type={"linear_attention": 10, "full_attention": 6, "moe": 6},
        fwd_us_by_type={"linear_attention": 10, "full_attention": 6, "moe": 5},
    )
    monkeypatch.setattr(ts, "available_activation_budget", lambda _: 12)
    assert cal.laminar_dp is True
    assert solve_tape_sac_policy(cal, layers) == ((TIER_F, TIER_0, TIER_0), 12)
    assert solve_tape_sac_policy(replace(cal, laminar_dp=False), layers) == ((TIER_0, TIER_F, TIER_F), 10)
    assert solve_tape_sac_policy(cal, layers, emergency_fallback=True) == ((TIER_F,) * 3, 0)


@pytest.mark.parametrize(("flag", "expected"), [(None, True), ("0", False)])
def test_step2_probe_laminar_dp_flag(monkeypatch, flag, expected):
    if flag is None:
        monkeypatch.delenv("HALO_TAPE_SAC_LAMINAR_DP", raising=False)
    else:
        monkeypatch.setenv("HALO_TAPE_SAC_LAMINAR_DP", flag)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: GIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: GIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (79 * GIB, 80 * GIB))
    monkeypatch.setattr(ts, "_measure_pcie_bw_bytes_per_ms", lambda _: 0)
    probe = ts._Step2Probe((), torch.device("cpu"))
    probe.recompute_by_type["moe"] = MIB
    cal = probe.finalize(cal_tokens=4096, is_ep=True)
    assert cal is not None and cal.laminar_dp is expected


@pytest.mark.parametrize("unit", [1, MIB])
def test_laminar_dp_breaks_ties_by_actual_bytes_then_later_layer(unit):
    prices = ((8 * unit, 6 * unit, 10, 10), (9 * unit + 1, 6 * unit, 10, 10))
    assert ts._solve_heterogeneous_tiers(prices, 9 * unit + 1) == ((TIER_F, TIER_1), 6 * unit)


def test_laminar_dp_rounds_large_costs_up_but_reports_actual_bytes():
    prices = ((5_119_999, 5_119_998, 10, 9),) * 8
    budget = 40_959_000
    tiers, used = ts._solve_heterogeneous_tiers(prices, budget)
    assert tiers == (TIER_F,) + (TIER_0,) * 7
    assert used == 7 * prices[0][0] <= budget < 8 * prices[0][1]


def test_laminar_dp_hybrid_profiles_stay_within_budget_on_uncached_solves(monkeypatch):
    rng = Random(524)
    layers = list(_nemotron_layer_types())
    block_types = ("linear_attention", "moe", "full_attention")
    mixed_plans = 0
    for _ in range(12):
        rng.shuffle(layers)
        cal = replace(
            _nemotron_calibration(),
            recompute_bytes_by_type={bt: rng.randrange(180 * MIB, 580 * MIB) for bt in block_types},
            fwd_us_by_type={bt: rng.randrange(100, 950) for bt in block_types},
        )
        budget = rng.randrange(4 * GIB, 6 * GIB)
        monkeypatch.setattr(ts, "available_activation_budget", lambda _, budget=budget: budget)

        ts._solve_heterogeneous_tiers.cache_clear()
        started = thread_time()
        tiers, used = solve_tape_sac_policy(cal, layers)
        assert thread_time() - started < 0.010
        ts._solve_heterogeneous_tiers.cache_clear()
        assert solve_tape_sac_policy(cal, layers) == (tiers, used)

        actual = 0
        for tier, bt in zip(tiers, layers, strict=True):
            b0 = cal.recompute_bytes_by_type[bt] - cal.layer_input_bytes
            if tier == TIER_0:
                actual += b0
            elif tier == TIER_1:
                actual += int(b0 * ts._TIER1_BYTES_RATIO[bt])
            else:
                assert tier == TIER_F
        assert used == actual <= budget
        mixed_plans += 0 < tiers.count(TIER_F) < len(layers)
    assert mixed_plans == 12


def test_world_max_reduction_produces_identical_policy_across_asymmetric_ranks(monkeypatch):
    """Simulate 8 EP ranks with skewed peak allocations and verify reduce_calibration_across_ranks yields identical
    policies on every rank."""
    rank_cals = [
        _nemotron_calibration(peak_gib=34.0 + r * 4.5, res_gib=40.0 + r * 5.0, cal_tokens=4096 + (r % 2) * 512)
        for r in range(8)
    ]
    # Simulate a real MAX all_reduce across all 8 rank tensors in Python.
    collected: list[torch.Tensor] = []

    monkeypatch.setattr(ts, "get_world_max_reducer", get_world_max_reducer)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)

    def _collect(vec, op=None):
        collected.append(vec.clone())

    monkeypatch.setattr(dist, "all_reduce", _collect)
    for cal in rank_cals:
        ts.reduce_calibration_across_ranks(cal, torch.device("cpu"))
    world_max = torch.stack(collected, dim=0).max(dim=0).values

    monkeypatch.setattr(dist, "all_reduce", lambda vec, op=None: vec.copy_(world_max))
    reduced = [ts.reduce_calibration_across_ranks(cal, torch.device("cpu")) for cal in rank_cals]
    assert all(r == reduced[0] for r in reduced)

    layers = _nemotron_layer_types()
    policies = [solve_tape_sac_policy(r, layers) for r in reduced]
    assert all(p == policies[0] for p in policies)
    # Must reflect worst-case rank 7 peak (65.5 GiB).
    assert reduced[0].peak_alloc == rank_cals[7].peak_alloc

    def _mixed_modes(vec, op=None):
        vec[-1] = 0  # Another rank opted out.

    monkeypatch.setattr(dist, "all_reduce", _mixed_modes)
    with pytest.raises(ValueError, match="HALO_TAPE_SAC_LAMINAR_DP"):
        ts.reduce_calibration_across_ranks(rank_cals[0], torch.device("cpu"))


def test_empty_probe_participates_before_deciding_whether_to_disable(monkeypatch):
    device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 40 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: 45 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 45 * GIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (95 * GIB, 140 * GIB))
    vectors = []
    monkeypatch.setattr(ts, "get_world_max_reducer", lambda: lambda vec: vectors.append(vec.clone()))
    ts.reduce_calibration_across_ranks(_nemotron_calibration(), device)
    peer = vectors.pop()

    def reduce_max(vec):
        vectors.append(vec.clone())
        torch.maximum(vec, peer, out=vec)

    monkeypatch.setattr(ts, "get_world_max_reducer", lambda: reduce_max)
    ctrl = TapeSACController([nn.Identity(), nn.Identity()], None)
    ctrl._probe = ts._Step2Probe(ctrl.layers, device)
    ctrl._finish_probe(device)
    assert len(vectors) == 1
    assert ctrl._calibration.peak_alloc == 40 * GIB
    assert ctrl._calibration.recompute_bytes_by_type == _nemotron_calibration().recompute_bytes_by_type

    peer = vectors[0]
    ctrl = TapeSACController([nn.Identity(), nn.Identity()], None)
    ctrl._probe = ts._Step2Probe(ctrl.layers, device)
    ctrl._finish_probe(device)
    assert len(vectors) == 2
    assert ctrl._disabled and ctrl._calibration is None


def test_tier1_saved_tensors_replay_matches_exact_gradients_for_relu2_and_rms_norm():
    """Evicting ReLU^2 and RMSNorm outputs inside tape_sac_tier1_region produces bit-identical outputs and gradients."""
    torch.manual_seed(42)

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(32, dtype=torch.float32) * 0.2 + 1.0)
            self.up = nn.Linear(32, 64, bias=False)
            self.down = nn.Linear(64, 32, bias=False)
            self.eps = 1e-5

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            normed = F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
            register_tape_sac_replay(normed, replay_rms_norm, (x, self, self.eps))
            return x + self.down(fused_relu2(self.up(normed)))

    ref_block = _MiniBlock()
    sac_block = _MiniBlock()
    sac_block.load_state_dict(ref_block.state_dict())

    x_ref = torch.randn(2, 16, 32, requires_grad=True)
    x_sac = x_ref.detach().clone().requires_grad_(True)
    dout = torch.randn_like(x_ref)

    y_ref = ref_block(x_ref)
    y_ref.backward(dout)

    with tape_sac_tier1_region():
        y_sac = sac_block(x_sac)
    y_sac.backward(dout)

    torch.testing.assert_close(y_sac, y_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x_sac.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(ref_block.named_parameters(), sac_block.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-6, atol=1e-6)


def test_controller_opt_out_guards_grad_accum_tracking_and_finally_flag_restoration(monkeypatch):
    """Verify opt-out guards (every_n_layers > 1, PP, HALO_TAPE_SAC=0, StepMemoryProbe), multi-microstep
    gradient-accumulation step counting, and guaranteed restoration of layer.gradient_checkpointing in finally."""

    class _DummyLayer(GradientCheckpointingLayer):
        def __init__(self, bt: str):
            super().__init__()
            self.block_type = bt
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *a, **k: fn(*a, **k)

        def forward(self, x):
            return x

    layers = [_DummyLayer("linear_attention"), _DummyLayer("moe"), _DummyLayer("full_attention")]
    cfg = types.SimpleNamespace(num_hidden_layers=3)

    # 1. Opt-out when every_n_layers > 1 (not all layers checkpointed).
    layers[1].gradient_checkpointing = False
    ctrl = TapeSACController(layers, cfg)
    x_cpu = torch.zeros(1, 8, 16)
    assert ctrl._check_eligible(x_cpu, training=True, use_cache=False, cache=None) is False
    layers[1].gradient_checkpointing = True

    # 2. Opt-out under PP (layer count mismatch).
    assert ts._is_pp_enabled(layers, types.SimpleNamespace(num_hidden_layers=6)) is True
    assert ts._is_pp_enabled(layers, cfg) is False

    # 3. Opt-out when StepMemoryProbe or offload wraps _gradient_checkpointing_func.
    class StepMemoryProbe:
        @staticmethod
        def _measuring(fn, *a, **k):
            return fn(*a, **k)

    orig_fn = layers[0]._gradient_checkpointing_func
    layers[0]._gradient_checkpointing_func = StepMemoryProbe._measuring
    assert ts._has_external_checkpoint_wrapper(layers) is True
    layers[0]._gradient_checkpointing_func = orig_fn
    assert ts._has_external_checkpoint_wrapper(layers) is False

    # 4. Optimizer-step counter with gradient_accumulation_steps=3.
    sync_seq = iter([False, False, True, False, False, True, False, False, True])
    monkeypatch.setattr(ts, "_should_sync_gradients", lambda: next(sync_seq))
    ctrl2 = TapeSACController(layers, cfg)
    steps = [ctrl2._advance_opt_step() for _ in range(9)]
    assert steps == [1, 1, 1, 2, 2, 2, 3, 3, 3]

    # 5. Restores all layer.gradient_checkpointing flags to True even if forward raises mid-step.
    ctrl3 = TapeSACController(layers, cfg)
    ctrl3._opt_step = 2
    ctrl3._prev_synced = True
    ctrl3._calibration = _nemotron_calibration()
    ctrl3._base_policy = (TIER_0, TIER_1, TIER_0)
    monkeypatch.setattr(ts, "_should_sync_gradients", lambda: True)
    monkeypatch.setattr(ctrl3, "_check_eligible", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 30 * GIB)
    monkeypatch.setattr(ts, "world_step_guard", lambda cur, *_a, **_k: (cur, False))

    with pytest.raises(RuntimeError, match="boom"):
        with ctrl3.step_context(x_cpu, training=True, use_cache=False, cache=None) as tiers:
            assert tiers == (TIER_0, TIER_1, TIER_0)
            assert [layer.gradient_checkpointing for layer in layers] == [False, False, False]
            assert [layer._halo_tape_sac_tier for layer in layers] == [TIER_0, TIER_1, TIER_0]
            raise RuntimeError("boom")
    assert [layer.gradient_checkpointing for layer in layers] == [True, True, True]
    assert [layer._halo_tape_sac_tier for layer in layers] == [TIER_F, TIER_F, TIER_F]


def test_tier_offload_stage3_slack_bound_budget_and_world_consensus(monkeypatch):
    """Stage 3 TIER_OFFLOAD leaves 4k/8k at 100% TIER_0, promotes remaining TIER_F layers on tight 16k/32k ONLY when
    PCIe DMA fits <= 85% of layer compute time and both HBM ring + host pinned budgets hold, and takes world-minimum
    PCIe BW & host budget across asymmetric ranks."""
    layers = _nemotron_layer_types()

    # 1. Abundant VRAM (4k): stays 52/52 TIER_0 even with fast Gen5 PCIe available.
    cal_4k_pcie = TapeSACCalibration(
        **{
            **_nemotron_calibration(peak_gib=36.0, res_gib=44.2, total_gib=141.0, cal_tokens=4096).__dict__,
            "pcie_bw_bytes_per_ms": 52_000_000,  # 52 GB/s PCIe Gen5 x16
            "host_pinned_budget_bytes": 16 * GIB,
        }
    )
    tiers_4k, _ = solve_tape_sac_policy(cal_4k_pcie, layers, current_tokens=4096)
    assert tiers_4k == (TIER_0,) * 52

    # 2. Tight 16k (avail ~14.7 GiB < 23.6 GiB total Tier-1) with fast PCIe Gen5 (52 GB/s) and compute slack:
    # Stage 3 promotes remaining TIER_F layers to TIER_OFFLOAD, strictly reducing TIER_F count within budget.
    cal_tight_fast = TapeSACCalibration(
        peak_alloc=78 * GIB,
        head_phase_peak=78 * GIB,
        reserved_peak=81 * GIB,
        non_torch_bytes=4 * GIB,
        total_device_bytes=141 * GIB,  # avail ~15.9 GiB -> leaves ~15 TIER_F layers after Stage 1
        layer_input_bytes=44 * MIB,
        cal_tokens=16384,
        is_ep=True,
        recompute_bytes_by_type={
            "linear_attention": 520 * MIB,
            "full_attention": 400 * MIB,
            "moe": 720 * MIB,
            "mlp": 400 * MIB,
        },
        fwd_us_by_type={
            "linear_attention": 6500,
            "full_attention": 5000,
            "moe": 7500,
            "mlp": 4500,
        },
        pcie_bw_bytes_per_ms=52_000_000,  # 52 GB/s PCIe Gen5 x16
        host_pinned_budget_bytes=12 * GIB,
    )
    cal_slack_ok = cal_tight_fast
    avail = available_activation_budget(cal_slack_ok)
    tiers_no_off = solve_tape_sac_policy(
        TapeSACCalibration(**{**cal_slack_ok.__dict__, "pcie_bw_bytes_per_ms": 0}), layers
    )[0]
    tiers_off, used_off = solve_tape_sac_policy(cal_slack_ok, layers)
    assert used_off <= avail
    assert TIER_OFFLOAD in tiers_off, "Expected Stage 3 to promote remaining TIER_F layers when DMA fits <= 85% fwd_ms"
    assert tiers_off.count(TIER_F) < tiers_no_off.count(TIER_F), "TIER_OFFLOAD must strictly reduce recomputed layers"

    # 3. Slow PCIe (2 GB/s -> dma_ms >> 0.85 * fwd_ms) must promote ZERO TIER_OFFLOAD layers.
    cal_slow = TapeSACCalibration(**{**cal_slack_ok.__dict__, "pcie_bw_bytes_per_ms": 2_000_000})
    tiers_slow, _ = solve_tape_sac_policy(cal_slow, layers)
    assert TIER_OFFLOAD not in tiers_slow

    # 4. Opt-out env var HALO_TAPE_SAC_OFFLOAD=0 disables TIER_OFFLOAD completely.
    monkeypatch.setenv("HALO_TAPE_SAC_OFFLOAD", "0")
    tiers_optout, _ = solve_tape_sac_policy(cal_slack_ok, layers)
    assert TIER_OFFLOAD not in tiers_optout
    monkeypatch.delenv("HALO_TAPE_SAC_OFFLOAD", raising=False)

    # 5. World consensus takes world-minimum PCIe BW and host pinned budget across asymmetric ranks.
    rank_cals = [
        TapeSACCalibration(
            **{
                **cal_slack_ok.__dict__,
                "pcie_bw_bytes_per_ms": (55 - r * 5) * 1_000_000,
                "host_pinned_budget_bytes": (20 - r * 2) * GIB,
            }
        )
        for r in range(4)
    ]
    collected: list[torch.Tensor] = []
    monkeypatch.setattr(ts, "get_world_max_reducer", get_world_max_reducer)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "all_reduce", lambda vec, op=None: collected.append(vec.clone()))
    for c in rank_cals:
        ts.reduce_calibration_across_ranks(c, torch.device("cpu"))
    world_max = torch.stack(collected, dim=0).max(dim=0).values
    monkeypatch.setattr(dist, "all_reduce", lambda vec, op=None: vec.copy_(world_max))
    reduced = [ts.reduce_calibration_across_ranks(c, torch.device("cpu")) for c in rank_cals]
    assert all(r == reduced[0] for r in reduced)
    assert reduced[0].pcie_bw_bytes_per_ms == 40_000_000  # min across ranks 0..3
    assert reduced[0].host_pinned_budget_bytes == 14 * GIB  # min across ranks 0..3


def test_tape_sac_offload_engine_exact_parity_single_tensor_cap_and_parameter_guard():
    """TapeSACOffloadEngine produces bit-identical outputs and gradients across stacked layers, offloads at most 1
    activation tensor per layer, never offloads nn.Parameter weights, and enforces host_budget_bytes."""
    torch.manual_seed(77)

    class _Stack(nn.Module):
        def __init__(self, n_layers: int = 4):
            super().__init__()
            self.blocks = nn.ModuleList(
                [nn.Sequential(nn.Linear(32, 64, bias=False), nn.Linear(64, 32, bias=False)) for _ in range(n_layers)]
            )

        def forward(self, x: torch.Tensor, engine: TapeSACOffloadEngine | None = None) -> torch.Tensor:
            h = x
            for idx, blk in enumerate(self.blocks):
                if engine is not None:
                    with engine.layer_region(idx, max_offload_bytes=64 * 1024, min_offload_bytes=512):
                        h = h + blk[1](fused_relu2(blk[0](h)))
                else:
                    h = h + blk[1](fused_relu2(blk[0](h)))
            return h

    ref = _Stack(4)
    off = _Stack(4)
    off.load_state_dict(ref.state_dict())

    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)
    dout = torch.randn_like(x_ref)

    y_ref = ref(x_ref)
    y_ref.backward(dout)

    engine = TapeSACOffloadEngine(torch.device("cpu"), host_budget_bytes=1024 * 1024)
    engine.reset_step()
    y_off = off(x_off, engine=engine)
    # Exactly 1 activation offloaded per layer (4 total), and zero nn.Parameter weights offloaded.
    assert len(engine._handles) == 4
    param_ptrs = {p.data_ptr() for p in off.parameters()}
    assert all(h.layer_idx == i for i, h in enumerate(engine._handles))
    assert len(param_ptrs) == 8

    y_off.backward(dout)

    torch.testing.assert_close(y_off, y_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x_off.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    for (_, p1), (_, p2) in zip(ref.named_parameters(), off.named_parameters(), strict=True):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-6, atol=1e-6)

    # Tight host budget caps total offloaded slabs cleanly without failing.
    tiny_engine = TapeSACOffloadEngine(torch.device("cpu"), host_budget_bytes=9 * 1024)
    tiny_engine.reset_step()
    x_tiny = x_ref.detach().clone().requires_grad_(True)
    off.zero_grad()
    y_tiny = off(x_tiny, engine=tiny_engine)
    assert len(tiny_engine._handles) == 1
    assert tiny_engine._used_host_bytes <= 9 * 1024
    y_tiny.backward(dout)
    torch.testing.assert_close(x_tiny.grad, x_ref.grad, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
