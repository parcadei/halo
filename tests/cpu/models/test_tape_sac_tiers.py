"""Budget and optimality checks for Gemma 4 activation tier planning."""

from itertools import product
from timeit import repeat

import pytest

from halo.models.tape_sac import (
    EP_BUDGET_FRACTION,
    TIER_0,
    TIER_1,
    TIER_2,
    TIER_F,
    TIER_OFFLOAD,
    TapeSACCalibration,
    compute_available_budget_bytes,
    solve_tape_sac_tiers,
)

_GEMMA4_LAYERS = (True, True, True, True, True, False) * 5
_TIER_ORDER = (TIER_F, TIER_2, TIER_1, TIER_OFFLOAD, TIER_0)


def _calibration(avail: int, activation_bytes: int, host: int = 0) -> TapeSACCalibration:
    total = 160 * 1024**3
    peak = int(total * EP_BUDGET_FRACTION) - avail
    return TapeSACCalibration(total, peak, peak, 0, activation_bytes, 4096, 2, False, host, True)


@pytest.mark.parametrize("scale", [2, 4, 8], ids=["8k", "16k", "32k"])
@pytest.mark.parametrize("regime", ["zero", "tight", "offload", "full"])
def test_mixed_tiers_respect_hbm_and_host_budgets(scale, regime):
    activation_bytes = 513 * 1024**2 + 17
    t0 = activation_bytes * scale
    hbm_cost = {TIER_F: 0, TIER_2: int(t0 * 0.50), TIER_1: int(t0 * 0.78), TIER_OFFLOAD: int(t0 * 0.20), TIER_0: t0}
    host_cost = int(t0 * 0.80)
    avail, host = {
        "zero": (0, host_cost * 10),
        "tight": (2 * t0, 0),
        "offload": (hbm_cost[TIER_OFFLOAD] * 3 - 1, host_cost * 2 - 1),
        "full": (30 * t0, host_cost * 10),
    }[regime]
    cal = _calibration(avail, activation_bytes, host)
    assert (
        compute_available_budget_bytes(
            total_device_bytes=cal.total_device_bytes,
            peak_alloc_bytes=cal.peak_alloc_bytes,
            peak_reserved_bytes=cal.peak_reserved_bytes,
            non_torch_bytes=cal.non_torch_bytes,
            ep_group_size=cal.ep_group_size,
        )
        == avail
    )
    tiers = solve_tape_sac_tiers(30, cal, token_scale=scale, is_sliding=_GEMMA4_LAYERS)
    assert sum(hbm_cost[tier] for tier in tiers) <= avail
    assert tiers.count(TIER_OFFLOAD) * host_cost <= host
    if regime == "zero":
        assert tiers == (TIER_F,) * 30
    elif regime == "full":
        assert tiers == (TIER_0,) * 30
    else:
        assert all(tier == TIER_F for tier, sliding in zip(tiers, _GEMMA4_LAYERS, strict=True) if sliding)
        if regime == "offload":
            assert tiers[29] == TIER_OFFLOAD
            assert tiers.count(TIER_OFFLOAD) == 1
        else:
            assert tiers[29] in (TIER_0, TIER_1)
            assert tiers[5] == TIER_F


@pytest.mark.parametrize("host", [0, 7, 8, 24])
def test_mixed_tiers_match_exhaustive_search(host):
    is_sliding = (False, True, False, True)
    hbm = {TIER_F: 0, TIER_2: 5, TIER_1: 7, TIER_OFFLOAD: 2, TIER_0: 10}
    plans = list(product(_TIER_ORDER, repeat=len(is_sliding)))

    def rank(plan):
        loss = {TIER_0: 0, TIER_OFFLOAD: 0, TIER_1: 1, TIER_2: 3}
        recompute = sum(
            (5 if sliding else 8) if tier == TIER_F else loss[tier]
            for tier, sliding in zip(plan, is_sliding, strict=True)
        )
        return recompute, tuple(-_TIER_ORDER.index(tier) for tier in reversed(plan))

    for avail in range(41):
        expected = min(
            (
                plan
                for plan in plans
                if sum(hbm[tier] for tier in plan) <= avail and 8 * plan.count(TIER_OFFLOAD) <= host
            ),
            key=rank,
        )
        assert solve_tape_sac_tiers(4, _calibration(avail, 10, host), is_sliding=is_sliding) == expected


def test_mixed_tiers_are_deterministic_and_fast():
    cal = _calibration(45 * 1024**3, 513 * 1024**2 + 17, 48 * 1024**3)

    def solve():
        return solve_tape_sac_tiers(30, cal, token_scale=4, is_sliding=_GEMMA4_LAYERS)

    expected = solve()
    assert TIER_OFFLOAD in expected
    assert all(solve() == expected for _ in range(10))
    assert min(repeat(solve, repeat=3, number=20)) / 20 < 0.005


@pytest.mark.parametrize("sliding", [True, False])
def test_uniform_layer_types_keep_the_legacy_plan(sliding):
    cal = _calibration(14 * 1024**3, 513 * 1024**2 + 17, 4 * 1024**3)
    assert solve_tape_sac_tiers(30, cal, is_sliding=(sliding,) * 30) == solve_tape_sac_tiers(30, cal)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
