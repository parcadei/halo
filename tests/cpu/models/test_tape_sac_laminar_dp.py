#!/usr/bin/env python
"""CPU verification tests for the exact laminar LIFO tree-knapsack DP planner in :mod:`halo.models.tape_sac`."""

from __future__ import annotations

import itertools
import math
import time

import pytest

from halo.models.tape_sac import (
    CalibrationReading,
    LaminarLayerCost,
    LayerTier,
    _solve_laminar_tier_dp,
    resolve_tape_sac_plan,
    tape_sac_laminar_dp_env_enabled,
)

GIB = 1024**3
MIB = 1024**2


def _brute_force_3tier(
    layers: list[tuple[int, int, float, float]],
    vram_budget: int,
    host_budget: int,
) -> tuple[float, int, int, tuple[LayerTier, ...]]:
    """Exhaustive 3^N oracle over {TIER_0 (keep VRAM), TIER_1_OFFLOAD (host), TIER_F (recompute)}."""
    options = (LayerTier.TIER_0, LayerTier.TIER_1_OFFLOAD, LayerTier.TIER_F)
    best: tuple[float, int, int, tuple[LayerTier, ...]] | None = None
    for combo in itertools.product(options, repeat=len(layers)):
        v_used = 0
        h_used = 0
        cost = 0.0
        for (v_l, h_l, c_rec, c_off), tier in zip(layers, combo, strict=True):
            if tier == LayerTier.TIER_0:
                v_used += v_l
            elif tier == LayerTier.TIER_1_OFFLOAD:
                h_used += h_l
                cost += c_off
            else:
                cost += c_rec
        if v_used <= vram_budget and h_used <= host_budget:
            cand = (cost, v_used, h_used, combo)
            if best is None or cand[:3] < best[:3]:
                best = cand
    assert best is not None
    return best


def _greedy_3tier(
    layers: list[tuple[int, int, float, float]],
    vram_budget: int,
    host_budget: int,
) -> tuple[float, int, int, tuple[LayerTier, ...]]:
    """Value-per-byte greedy baseline that assigns VRAM first, then host offload, then recompute."""
    n = len(layers)
    tiers = [LayerTier.TIER_F] * n
    rem_v = vram_budget
    rem_h = host_budget

    # Greedy phase 1: rank by recompute cost saved per VRAM byte.
    vram_order = sorted(range(n), key=lambda i: layers[i][2] / max(layers[i][0], 1), reverse=True)
    for i in vram_order:
        v_l = layers[i][0]
        if v_l <= rem_v:
            tiers[i] = LayerTier.TIER_0
            rem_v -= v_l

    # Greedy phase 2: rank remaining layers by recompute savings over offload per host byte.
    host_order = sorted(
        (i for i in range(n) if tiers[i] == LayerTier.TIER_F),
        key=lambda i: (layers[i][2] - layers[i][3]) / max(layers[i][1], 1),
        reverse=True,
    )
    for i in host_order:
        h_l = layers[i][1]
        if layers[i][3] < layers[i][2] and h_l <= rem_h:
            tiers[i] = LayerTier.TIER_1_OFFLOAD
            rem_h -= h_l

    v_used = sum(layers[i][0] for i in range(n) if tiers[i] == LayerTier.TIER_0)
    h_used = sum(layers[i][1] for i in range(n) if tiers[i] == LayerTier.TIER_1_OFFLOAD)
    cost = sum(
        0.0 if tiers[i] == LayerTier.TIER_0 else layers[i][3] if tiers[i] == LayerTier.TIER_1_OFFLOAD else layers[i][2]
        for i in range(n)
    )
    return cost, v_used, h_used, tuple(tiers)


def test_laminar_dp_matches_exhaustive_brute_force_on_heterogeneous_8_layers():
    """Exact DP must match exhaustive 3^8 brute force and strictly beat greedy on knapsack-trap layers."""
    # Heterogeneous 8-layer stack (hybrid global/sliding + dense/MoE footprints) where greedy's
    # highest-ratio item blocks two better-fitting layers under tight coupled VRAM + host budgets.
    layers = [
        (600 * MIB, 600 * MIB, 6.2, 0.90),  # High ratio, large footprint (knapsack trap)
        (400 * MIB, 400 * MIB, 4.0, 0.35),
        (400 * MIB, 400 * MIB, 4.0, 0.35),
        (550 * MIB, 300 * MIB, 5.1, 0.45),
        (350 * MIB, 500 * MIB, 3.6, 0.40),
        (300 * MIB, 300 * MIB, 3.0, 0.25),
        (450 * MIB, 450 * MIB, 4.3, 0.38),
        (250 * MIB, 250 * MIB, 2.4, 0.20),
    ]
    vram_budget = 800 * MIB
    host_budget = 900 * MIB

    dp_res = _solve_laminar_tier_dp(layers, vram_budget, host_budget)
    bf_cost, bf_v, bf_h, _ = _brute_force_3tier(layers, vram_budget, host_budget)
    greedy_cost, greedy_v, greedy_h, _ = _greedy_3tier(layers, vram_budget, host_budget)

    assert dp_res.feasible
    assert dp_res.vram_bytes <= vram_budget
    assert dp_res.host_bytes <= host_budget
    assert math.isclose(dp_res.total_cost, bf_cost, rel_tol=0.0, abs_tol=1e-9)
    assert dp_res.vram_bytes == bf_v
    assert dp_res.host_bytes == bf_h
    assert greedy_v <= vram_budget and greedy_h <= host_budget
    assert dp_res.total_cost < greedy_cost - 1e-6

    # Verify exactness across a sweep of tighter and looser budgets on the same heterogeneous stack.
    for v_cap, h_cap in (
        (0, 0),
        (500 * MIB, 0),
        (0, 850 * MIB),
        (1200 * MIB, 1100 * MIB),
        (4000 * MIB, 4000 * MIB),
    ):
        res = _solve_laminar_tier_dp(layers, v_cap, h_cap)
        exp_cost, exp_v, exp_h, _ = _brute_force_3tier(layers, v_cap, h_cap)
        assert res.feasible
        assert res.vram_bytes <= v_cap
        assert res.host_bytes <= h_cap
        assert math.isclose(res.total_cost, exp_cost, rel_tol=0.0, abs_tol=1e-9)
        assert (res.vram_bytes, res.host_bytes) == (exp_v, exp_h)


def test_laminar_dp_strict_vram_and_host_budget_satisfaction_and_fallback():
    """Budgets are never violated; infeasible or negative budgets fall back cleanly to recompute."""
    layers = [
        LaminarLayerCost(
            vram_bytes=512 * MIB,
            host_bytes=512 * MIB,
            recompute_cost=1.0,
            offload_cost=0.08,
            offload_vram_bytes=128 * MIB,
        )
        for _ in range(6)
    ]

    # Zero budgets -> every layer falls back to TIER_F with 0 VRAM / 0 host.
    res_zero = _solve_laminar_tier_dp(layers, vram_budget_bytes=0, host_budget_bytes=0)
    assert res_zero.feasible
    assert res_zero.tiers == (LayerTier.TIER_F,) * 6
    assert res_zero.vram_bytes == 0
    assert res_zero.host_bytes == 0

    # Negative budget -> infeasible fallback to all TIER_F.
    res_neg = _solve_laminar_tier_dp(layers, vram_budget_bytes=-1, host_budget_bytes=GIB)
    assert not res_neg.feasible
    assert res_neg.tiers == (LayerTier.TIER_F,) * 6

    # Infeasible when even the fallback recompute tier requires more VRAM than budget.
    infeasible_layers = [
        LaminarLayerCost(
            vram_bytes=400 * MIB,
            host_bytes=400 * MIB,
            recompute_cost=0.5,
            offload_cost=0.1,
            offload_vram_bytes=200 * MIB,
            recompute_vram_bytes=200 * MIB,
            recompute_tier=LayerTier.TIER_2,
        )
        for _ in range(4)
    ]
    res_inf = _solve_laminar_tier_dp(infeasible_layers, vram_budget_bytes=500 * MIB, host_budget_bytes=2 * GIB)
    assert not res_inf.feasible
    assert res_inf.tiers == (LayerTier.TIER_2,) * 4
    assert res_inf.vram_bytes == 0
    assert res_inf.host_bytes == 0


def test_laminar_dp_deterministic_and_fast_on_48_layers():
    """Planner must be deterministic and run in <5 ms on 48 layers (homogeneous and heterogeneous)."""
    # 1. 48-layer homogeneous stack.
    hom_layers = [(512 * MIB, 512 * MIB, 1.0, 0.06)] * 48
    v_budget = 12 * GIB
    h_budget = 10 * GIB

    hom_first = _solve_laminar_tier_dp(hom_layers, v_budget, h_budget)
    hom_times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        cur = _solve_laminar_tier_dp(hom_layers, v_budget, h_budget)
        hom_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert cur == hom_first
    assert hom_first.feasible
    assert hom_first.vram_bytes <= v_budget
    assert hom_first.host_bytes <= h_budget
    assert min(hom_times_ms) < 5.0

    # 2. 48-layer heterogeneous 4-type hybrid stack (sliding/global x dense/MoE).
    layer_types = [
        (400 * MIB, 400 * MIB, 0.85, 0.05),
        (900 * MIB, 900 * MIB, 1.95, 0.11),
        (600 * MIB, 600 * MIB, 1.40, 0.08),
        (1100 * MIB, 1100 * MIB, 2.55, 0.14),
    ]
    het_layers = [layer_types[i % 4] for i in range(48)]
    het_v_budget = 14 * GIB
    het_h_budget = 12 * GIB

    het_first = _solve_laminar_tier_dp(het_layers, het_v_budget, het_h_budget)
    het_times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        cur = _solve_laminar_tier_dp(het_layers, het_v_budget, het_h_budget)
        het_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert cur == het_first
    assert het_first.feasible
    assert het_first.vram_bytes <= het_v_budget
    assert het_first.host_bytes <= het_h_budget
    assert min(het_times_ms) < 5.0


def test_laminar_dp_env_flag_default_off_preserves_greedy_behavior(monkeypatch):
    """HALO_TAPE_SAC_LAMINAR_DP defaults to False and leaves greedy resolve_tape_sac_plan untouched."""
    reading = CalibrationReading(
        peak=52 * GIB,
        head_phase_peak=50 * GIB,
        backward_peak=52 * GIB,
        layer_t0_bytes=2200 * MIB,
        layer_t1_bytes=1500 * MIB,
        layer_t2_bytes=450 * MIB,
        layer_input_bytes=100 * MIB,
        reserved_peak=54 * GIB,
        non_torch_bytes=2 * GIB,
        base_alloc_bytes=40 * GIB,
        cal_tokens=8192,
        total_device_bytes=140 * GIB,
        layer_offload_bytes=1100 * MIB,
        host_offload_budget_bytes=48 * GIB,
    )

    monkeypatch.delenv("HALO_TAPE_SAC_LAMINAR_DP", raising=False)
    assert not tape_sac_laminar_dp_env_enabled()
    plan_default = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)

    monkeypatch.setenv("HALO_TAPE_SAC_LAMINAR_DP", "0")
    assert not tape_sac_laminar_dp_env_enabled()
    plan_zero = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    assert plan_zero == plan_default

    monkeypatch.setenv("HALO_TAPE_SAC_LAMINAR_DP", "1")
    assert tape_sac_laminar_dp_env_enabled()
    plan_dp = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)

    assert len(plan_dp.tiers) == 52
    assert sum(plan_dp.counts) + plan_dp.n_offload == 52
    assert plan_dp.predicted_peak_bytes <= plan_dp.budget_bytes
    assert plan_dp.n_offload * plan_dp.offload_slot_bytes <= reading.host_offload_budget_bytes
    # DP should never be worse than greedy in total work saved.
    work_greedy = plan_default.counts[0] * 1.0 + plan_default.counts[1] * 0.97 + plan_default.n_offload * 0.94
    work_dp = plan_dp.counts[0] * 1.0 + plan_dp.counts[1] * 0.97 + plan_dp.n_offload * 0.94
    assert work_dp >= work_greedy - 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
