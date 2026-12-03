"""CPU tests for ``AdamWBF16`` packed staging pool, cached SR param indexing, and uniform-hparam fast path."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

pytest.importorskip("triton")

from halo.optimizers import adamw_bf16  # noqa: E402
from halo.optimizers import stochastic_rounding as sr  # noqa: E402


def test_staging_byte_layout_and_cached_sr_index() -> None:
    for k in (1, 2, 3, 7, 16, 63, 255, 256, 257):
        idx_bytes, hp_off, hp_end = adamw_bf16._staging_byte_layout(k)
        assert idx_bytes == adamw_bf16._INDEX_ROWS * k * 8
        assert hp_off >= idx_bytes
        assert hp_off % 16 == 0
        assert hp_end == hp_off + adamw_bf16._HPARAM_ROWS * k * 4

    for name in ("model.layers.0.self_attn.q_proj.lora_A.default.weight", "lm_head.weight", "norm.weight"):
        assert adamw_bf16._cached_sr_param_index(name) == sr.sr_param_index(name)


def test_launch_tables_uniform_fast_path_matches_general_path_bit_for_bit() -> None:
    torch.manual_seed(0)
    hp_a = (0.9, 0.999, 1e-3 / 0.1, 0.0316, 1e-8, 0.999, 0.1, 0.001)
    hp_b = (0.95, 0.99, 2e-3 / 0.05, 0.1, 1e-7, 0.998, 0.05, 0.01)

    updates = []
    for i in range(6):
        p = torch.randn(32 + i * 8, dtype=torch.bfloat16)
        g = torch.randn_like(p)
        ea = torch.zeros_like(p)
        easq = torch.zeros_like(p)
        tensors = (p, g, ea, easq)
        updates.append(
            adamw_bf16._FusedUpdate(
                param=p,
                tensors=tensors,
                hparams=hp_a,
                seed=100 + i,
                divisible=adamw_bf16._divisibility(tensors),
            )
        )

    idx_u, hp_u, total_u = adamw_bf16._launch_tables(updates)
    mixed = [*updates[:-1], updates[-1]._replace(hparams=hp_b)]
    idx_m, hp_m, total_m = adamw_bf16._launch_tables(mixed)

    assert total_u == total_m
    assert torch.equal(idx_u, idx_m)
    assert torch.equal(hp_u[:, :-1], hp_m[:, :-1])


def test_launch_staging_pool_reuses_bounded_slots_and_syncs_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_calls = 0

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded = False

        def record(self, _stream=None) -> None:
            self.recorded = True

        def query(self) -> bool:
            return False

        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    first_slots = []
    for _ in range(adamw_bf16._STAGING_POOL_SLOTS):
        slot = pool.acquire(8)
        slot.used = True
        first_slots.append(slot)
    assert len(pool._slots) == adamw_bf16._STAGING_POOL_SLOTS
    assert sync_calls == 0

    reused = pool.acquire(8)
    assert reused is first_slots[0]
    assert sync_calls == 1


def test_launch_staging_pool_reuses_completed_slots_before_allocating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin_allocs = 0

    class _DoneEvent:
        def record(self, _stream=None) -> None:
            pass

        def query(self) -> bool:
            return True

        def synchronize(self) -> None:
            raise AssertionError("completed slot must never synchronize")

    real_empty = torch.empty

    def _counting_empty(*args, **kwargs):
        nonlocal pin_allocs
        if kwargs.pop("pin_memory", False):
            pin_allocs += 1
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _counting_empty)
    monkeypatch.setattr(torch.cuda, "Event", _DoneEvent)

    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    first = pool.acquire(256)
    first.used = True
    assert pin_allocs == 1

    # Steps 2..20: finished slot must be reused immediately with ZERO additional pin_memory allocations.
    for _ in range(19):
        slot = pool.acquire(256)
        assert slot is first
        slot.used = True
    assert len(pool._slots) == 1
    assert pin_allocs == 1


def test_adamw_bf16_step_uses_cached_group_hparams_across_steps() -> None:
    torch.manual_seed(7)
    lin_bf16 = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    lin_fp32 = nn.Linear(16, 16, bias=False, dtype=torch.float32)

    opt = adamw_bf16.AdamWBF16(
        [
            {
                "params": [lin_bf16.weight, lin_fp32.weight],
                "param_names": ["bf16.weight", "fp32.weight"],
                "lr": 1e-3,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.01,
            }
        ],
        use_triton=False,
    )
    w_bf16_0 = lin_bf16.weight.detach().clone()
    w_fp32_0 = lin_fp32.weight.detach().clone()
    for _ in range(2):
        lin_bf16.weight.grad = torch.ones_like(lin_bf16.weight)
        lin_fp32.weight.grad = torch.ones_like(lin_fp32.weight)
        opt.step()

    assert not torch.equal(lin_bf16.weight, w_bf16_0)
    assert not torch.equal(lin_fp32.weight, w_fp32_0)
    assert opt.state[lin_bf16.weight]["step"] == 2
    assert opt.state[lin_fp32.weight]["step"] == 2
