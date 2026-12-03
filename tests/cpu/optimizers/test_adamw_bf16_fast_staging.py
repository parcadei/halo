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


def test_defer_grad_divisor_matches_inplace_division_bit_for_bit_and_clears_properly() -> None:
    torch.manual_seed(19)
    p_bf16_ref = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p_fp32_ref = nn.Parameter(torch.randn(64, dtype=torch.float32))
    p_bf16_def = nn.Parameter(p_bf16_ref.detach().clone())
    p_fp32_def = nn.Parameter(p_fp32_ref.detach().clone())

    def _make_opt(pb, pf):
        return adamw_bf16.AdamWBF16(
            [
                {
                    "params": [pb, pf],
                    "param_names": ["expert.w_bf16", "expert.w_fp32"],
                    "lr": 1e-3,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "weight_decay": 0.01,
                }
            ],
            use_triton=False,
        )

    opt_ref = _make_opt(p_bf16_ref, p_fp32_ref)
    opt_def = _make_opt(p_bf16_def, p_fp32_def)

    g_bf16 = torch.randn(64, dtype=torch.bfloat16)
    g_fp32 = torch.randn(64, dtype=torch.float32)
    clip_scale = torch.tensor(0.5, dtype=torch.float32)

    # Reference: eager in-place grad.div_(8.0) + deferred clip scale.
    p_bf16_ref.grad = g_bf16.clone().div_(8.0)
    p_fp32_ref.grad = g_fp32.clone().div_(8.0)
    opt_ref.defer_grad_scale(clip_scale)
    opt_ref.step()

    # Deferred: zero in-place div, folded into optimizer launch scale.
    p_bf16_def.grad = g_bf16.clone()
    p_fp32_def.grad = g_fp32.clone()
    opt_def.defer_grad_divisor([p_bf16_def, p_fp32_def], 8.0)
    opt_def.defer_grad_scale(clip_scale)
    opt_def.step()

    assert torch.equal(p_bf16_def, p_bf16_ref)
    assert torch.equal(p_fp32_def, p_fp32_ref)
    assert not opt_def._grad_divisors

    # zero_grad must discard any unused deferred divisor cleanly.
    opt_def.defer_grad_divisor([p_bf16_def], 8.0)
    assert len(opt_def._grad_divisors) == 1
    opt_def.zero_grad()
    assert not opt_def._grad_divisors


def test_static_chunk_layout_refreshes_and_invalidates_matching_fresh_launch_tables() -> None:
    torch.manual_seed(29)
    hp1 = (0.9, 0.999, 1e-3 / 0.1, 0.0316, 1e-8, 0.999, 0.1, 0.001)
    hp2 = (0.9, 0.999, 1e-3 / 0.19, 0.0447, 1e-8, 0.999, 0.1, 0.001)
    params = [torch.randn(32 + i * 16, dtype=torch.bfloat16) for i in range(4)]
    eas = [torch.zeros_like(p) for p in params]
    easqs = [torch.zeros_like(p) for p in params]

    def _make_updates(grads, hp, seed_base):
        out = []
        for i, (p, g, ea, easq) in enumerate(zip(params, grads, eas, easqs, strict=True)):
            tensors = (p, g, ea, easq)
            out.append(adamw_bf16._FusedUpdate(p, tensors, hp, seed_base + i, adamw_bf16._divisibility(tensors)))
        return out

    cache: dict[tuple, adamw_bf16._StaticChunkLayout] = {}
    u1 = _make_updates([torch.randn_like(p) for p in params], hp1, 10)
    idx1, hp_t1, progs1 = adamw_bf16._resolve_chunk_tables(u1, cache, ("k", 0), torch.device("cpu"))
    ref_idx1, ref_hp1, ref_progs1 = adamw_bf16._launch_tables(u1)
    assert progs1 == ref_progs1 and torch.equal(idx1, ref_idx1) and torch.equal(hp_t1, ref_hp1)
    cached_obj = cache[("k", 0)]

    # Step 2: fresh grad tensors + updated LR hparams -> refreshes cached layout in place, matching fresh build bit-for-bit!
    u2 = _make_updates([torch.randn_like(p) for p in params], hp2, 20)
    idx2, hp_t2, progs2 = adamw_bf16._resolve_chunk_tables(u2, cache, ("k", 0), torch.device("cpu"))
    ref_idx2, ref_hp2, ref_progs2 = adamw_bf16._launch_tables(u2)
    assert cache[("k", 0)] is cached_obj
    assert progs2 == ref_progs2 and torch.equal(idx2, ref_idx2) and torch.equal(hp_t2, ref_hp2)

    # Step 3: parameter list shrinks -> cleanly invalidates and rebuilds layout!
    u3 = u2[:-1]
    idx3, hp_t3, progs3 = adamw_bf16._resolve_chunk_tables(u3, cache, ("k", 0), torch.device("cpu"))
    ref_idx3, ref_hp3, ref_progs3 = adamw_bf16._launch_tables(u3)
    assert cache[("k", 0)] is not cached_obj
    assert progs3 == ref_progs3 and torch.equal(idx3, ref_idx3) and torch.equal(hp_t3, ref_hp3)


def test_static_chunk_layout_zero_alloc_packed_bytearray_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Steady-state uniform-hparam ``try_refresh`` must pack seeds, grad offsets, and hparams directly into the
    16-byte-aligned bytearray buffer with ZERO ``torch.tensor`` allocations."""
    torch.manual_seed(41)
    hp1 = (0.9, 0.999, 1e-3 / 0.1, 0.0316, 1e-8, 0.999, 0.1, 0.001)
    hp2 = (0.9, 0.999, 1e-3 / 0.19, 0.0447, 1e-8, 0.999, 0.1, 0.001)
    params = [torch.randn(32 + i * 16, dtype=torch.bfloat16) for i in range(5)]
    eas = [torch.zeros_like(p) for p in params]
    easqs = [torch.zeros_like(p) for p in params]

    def _make_updates(grads, hp, seed_base):
        out = []
        for i, (p, g, ea, easq) in enumerate(zip(params, grads, eas, easqs, strict=True)):
            tensors = (p, g, ea, easq)
            out.append(adamw_bf16._FusedUpdate(p, tensors, hp, seed_base + i, adamw_bf16._divisibility(tensors)))
        return out

    u1 = _make_updates([torch.randn_like(p) for p in params], hp1, 100)
    idx1, hp_t1, progs1 = adamw_bf16._launch_tables(u1)
    layout = adamw_bf16._StaticChunkLayout(u1, idx1, hp_t1, progs1)

    idx_bytes, hp_off, hp_end = adamw_bf16._staging_byte_layout(len(params))
    assert layout.packed.dtype == torch.uint8 and layout.packed.numel() == hp_end
    assert torch.equal(layout.packed[:idx_bytes].view(torch.int64).view(adamw_bf16._INDEX_ROWS, len(params)), idx1)
    assert torch.equal(
        layout.packed[hp_off:hp_end].view(torch.float32).view(adamw_bf16._HPARAM_ROWS, len(params)), hp_t1
    )

    # Count torch.tensor allocations during steady-state refresh (must be 0!).
    alloc_calls = 0
    orig_tensor = torch.tensor

    def _counting_tensor(*args, **kwargs):
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_tensor(*args, **kwargs)

    u2 = _make_updates([torch.randn_like(p) for p in params], hp2, 200)
    monkeypatch.setattr(torch, "tensor", _counting_tensor)
    refreshed = layout.try_refresh(u2)
    monkeypatch.setattr(torch, "tensor", orig_tensor)

    assert alloc_calls == 0
    assert refreshed is not None
    got_idx, got_hp, got_progs, got_packed = refreshed
    ref_idx2, ref_hp2, ref_progs2 = adamw_bf16._launch_tables(u2)
    assert got_progs == ref_progs2
    assert got_packed is layout.packed
    assert torch.equal(got_idx, ref_idx2)
    assert torch.equal(got_hp, ref_hp2)
    assert torch.equal(got_packed[:idx_bytes].view(torch.int64).view(adamw_bf16._INDEX_ROWS, len(params)), ref_idx2)
    assert torch.equal(
        got_packed[hp_off:hp_end].view(torch.float32).view(adamw_bf16._HPARAM_ROWS, len(params)), ref_hp2
    )
