"""CPU tests for ``AdamWBF16`` packed staging pool, cached SR param indexing, and uniform-hparam fast path."""

from __future__ import annotations

import types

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


def test_launch_plan_reuses_device_geometry_and_refreshes_dynamic_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Event:
        ready = False

        def query(self) -> bool:
            return self.ready

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    p = torch.zeros(17 * adamw_bf16._PER_PROGRAM + 1, dtype=torch.bfloat16)
    moments = torch.zeros_like(p), torch.zeros_like(p)
    hp = (0.9, 0.999, 0.001, 0.05, 1e-8, 1.0, 0.1, 0.001)
    tensors = (p, torch.ones_like(p), *moments)
    first = adamw_bf16._FusedUpdate(p, tensors, hp, 17, adamw_bf16._divisibility(tensors))
    second_tensors = tuple(torch.zeros_like(t) for t in tensors)
    second = adamw_bf16._FusedUpdate(
        second_tensors[0], second_tensors, (*hp[:7], 0.002), 19, adamw_bf16._divisibility(second_tensors)
    )
    updates = [first, second]
    index, hparams, programs = adamw_bf16._launch_tables(updates)
    layout = adamw_bf16._StaticChunkLayout(updates, index, hparams, programs)
    # More than 32 programs, even though the launch has only two parameter rows.
    assert programs == sum((u.param.numel() + adamw_bf16._PER_PROGRAM - 1) // adamw_bf16._PER_PROGRAM for u in updates)

    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    slot = pool.acquire(len(updates))
    slot.stage_packed(layout.packed, len(updates), reuse_plan=True)
    slot.used = True
    spare = pool.acquire(len(updates), packed_plan=layout.packed)
    assert spare is not slot
    slot.event.ready = True
    assert pool.acquire(len(updates)) is slot
    assert pool.acquire(len(updates), packed_plan=layout.packed) is slot
    full_bytes = layout.packed.numel()
    copied = []
    copy = torch.Tensor.copy_

    def track_copy(dst, src, **kwargs):
        if dst.untyped_storage().data_ptr() == slot.dev_raw.data_ptr():
            copied.append(dst.numel())
        return copy(dst, src, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", track_copy)
    fresh = [first._replace(seed=31, tensors=(p, torch.full_like(p, 2), *moments)), second]
    assert layout.try_refresh(fresh) is not None
    slot.stage_packed(layout.packed, len(updates), reuse_plan=True)
    assert copied == [full_bytes - adamw_bf16._ROW_SEED.value * len(updates) * 8]
    assert torch.equal(slot.dev_raw[:full_bytes], layout.packed)

    new_plan = layout.packed.clone()
    new_plan[0] ^= 1
    slot.stage_packed(new_plan, len(updates), reuse_plan=True)
    slot.stage_packed(new_plan, len(updates), reuse_plan=False)
    assert copied[-2:] == [full_bytes, full_bytes]
    assert torch.equal(slot.dev_raw[:full_bytes], new_plan)


def test_step_pipelined_expert_adamw_5step_bit_exact_and_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """5-step bit-exact parity of Step-Boundary Layer-Pipelined Expert AdamW against serial AdamWBF16, including
    per-layer forward waits, ``zero_grad(set_to_none=True/False)``, ``state_dict()`` flush, deferred clip scale +
    divisor, and dynamic LR schedule."""
    monkeypatch.setenv("HALO_STEP_PIPE_EXPERT_ADAMW", "1")
    torch.manual_seed(137)

    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(8, 16, dtype=torch.float32))
            self.down_proj = torch.nn.Parameter(torch.randn(8, 16, dtype=torch.float32))
            self.attn_w = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))

    class _ToyModel(torch.nn.Module):
        def __init__(self, n_layers: int = 5) -> None:
            super().__init__()
            self.embed = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.bfloat16))
            self.layers = torch.nn.ModuleList([_ToyLayer() for _ in range(n_layers)])

    m_ref = _ToyModel(5)
    m_pipe = _ToyModel(5)
    with torch.no_grad():
        for p_ref, p_pipe in zip(m_ref.parameters(), m_pipe.parameters(), strict=True):
            p_pipe.copy_(p_ref)

    def _named_groups(model: torch.nn.Module):
        named = list(model.named_parameters())
        return [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}]

    opt_ref = adamw_bf16.AdamWBF16(_named_groups(m_ref), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
    opt_pipe = adamw_bf16.AdamWBF16(_named_groups(m_pipe), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
    opt_pipe.register_pipelined_expert_layers(
        [[ly.gate_up_proj, ly.down_proj] for ly in m_pipe.layers],
        modules=list(m_pipe.layers),
    )

    lrs = [1e-3, 1.2e-3, 0.9e-3, 0.7e-3, 0.5e-3]
    for step_idx, lr in enumerate(lrs):
        for g in opt_ref.param_groups:
            g["lr"] = lr
        for g in opt_pipe.param_groups:
            g["lr"] = lr

        # Assign identical synthetic gradients across both models.
        for p_ref, p_pipe in zip(m_ref.parameters(), m_pipe.parameters(), strict=True):
            grad = torch.randn_like(p_ref)
            p_ref.grad = grad.clone()
            p_pipe.grad = grad.clone()

        clip = torch.tensor(0.5 if step_idx % 2 == 0 else 1.0, dtype=torch.float32)
        exp_ref = [p for ly in m_ref.layers for p in (ly.gate_up_proj, ly.down_proj)]
        exp_pipe = [p for ly in m_pipe.layers for p in (ly.gate_up_proj, ly.down_proj)]
        opt_ref.defer_grad_divisor(exp_ref, 8.0)
        opt_pipe.defer_grad_divisor(exp_pipe, 8.0)
        opt_ref.defer_grad_scale(clip)
        opt_pipe.defer_grad_scale(clip)

        opt_ref.step()
        opt_pipe.step()

        # Layer 0 + embed + attn are updated synchronously immediately; stages 1..4 remain pending!
        assert torch.equal(m_pipe.embed, m_ref.embed)
        assert torch.equal(m_pipe.layers[0].gate_up_proj, m_ref.layers[0].gate_up_proj)
        assert torch.equal(m_pipe.layers[0].down_proj, m_ref.layers[0].down_proj)
        for ly_r, ly_p in zip(m_ref.layers, m_pipe.layers, strict=True):
            assert torch.equal(ly_p.attn_w, ly_r.attn_w)
        assert opt_pipe.has_pending_pipelined_steps()

        if step_idx in (0, 2):
            # zero_grad(set_to_none=True) clears p.grad without losing pending stage grads!
            opt_ref.zero_grad(set_to_none=True)
            opt_pipe.zero_grad(set_to_none=True)
            assert opt_pipe.has_pending_pipelined_steps()
            assert m_pipe.layers[2].gate_up_proj.grad is None
            # Simulate next-step forward touching layers 0..4 in order!
            for idx, ly in enumerate(m_pipe.layers):
                adamw_bf16.wait_pipelined_expert_module(ly)
                assert torch.equal(ly.gate_up_proj, m_ref.layers[idx].gate_up_proj)
                assert torch.equal(ly.down_proj, m_ref.layers[idx].down_proj)
            assert not opt_pipe.has_pending_pipelined_steps()
        elif step_idx == 1:
            # zero_grad(set_to_none=False) MUST flush pending stages before zeroing buffers in-place!
            opt_ref.zero_grad(set_to_none=False)
            opt_pipe.zero_grad(set_to_none=False)
            assert not opt_pipe.has_pending_pipelined_steps()
            for p_ref, p_pipe in zip(m_ref.parameters(), m_pipe.parameters(), strict=True):
                assert torch.equal(p_pipe, p_ref)
        elif step_idx == 3:
            # state_dict() MUST flush pending stages before serializing!
            sd_pipe = opt_pipe.state_dict()
            sd_ref = opt_ref.state_dict()
            assert not opt_pipe.has_pending_pipelined_steps()
            assert len(sd_pipe["state"]) == len(sd_ref["state"])
            opt_ref.zero_grad(set_to_none=True)
            opt_pipe.zero_grad(set_to_none=True)
        else:
            # settle_step(skipped=False) MUST flush all pending stages!
            opt_pipe.settle_step(False)
            assert not opt_pipe.has_pending_pipelined_steps()

    # Final 5-step bit-exact check across ALL weights and optimizer moment states!
    for p_ref, p_pipe in zip(m_ref.parameters(), m_pipe.parameters(), strict=True):
        assert torch.equal(p_pipe, p_ref)
        st_r = opt_ref.state[p_ref]
        st_p = opt_pipe.state[p_pipe]
        assert st_p["step"] == st_r["step"] == 5
        assert torch.equal(st_p["exp_avg"], st_r["exp_avg"])
        assert torch.equal(st_p["exp_avg_sq"], st_r["exp_avg_sq"])


def test_adamw_captured_chunk_guard_and_zero_alloc_host_pack() -> None:
    """Verify ``_CapturedAdamChunk`` pointer/flag guards, pinned host ring cycling, and bit-exact staging copy."""
    torch.manual_seed(55)
    hp = (0.9, 0.999, 1e-3 / 0.1, 0.0316, 1e-8, 0.999, 0.1, 0.001)
    params = [torch.randn(32 + i * 16, dtype=torch.bfloat16) for i in range(4)]
    grads = [torch.randn_like(p) for p in params]
    eas = [torch.zeros_like(p) for p in params]
    easqs = [torch.zeros_like(p) for p in params]
    updates = [
        adamw_bf16._FusedUpdate(p, (p, g, ea, easq), hp, 10 + i, adamw_bf16._divisibility((p, g, ea, easq)))
        for i, (p, g, ea, easq) in enumerate(zip(params, grads, eas, easqs, strict=True))
    ]
    idx, hp_t, progs = adamw_bf16._launch_tables(updates)
    layout = adamw_bf16._StaticChunkLayout(updates, idx, hp_t, progs)
    idx_bytes, hp_off, hp_end = adamw_bf16._staging_byte_layout(len(updates))
    scale_t = torch.tensor(0.5, dtype=torch.float32)
    skip_t = torch.tensor(False, dtype=torch.bool)
    chunk = adamw_bf16._CapturedAdamChunk(
        kind="bf16",
        launch_key=("k",),
        cache_key=("c", 0),
        updates=updates,
        device=torch.device("cpu"),
        eff_scale=None,
        skip=None,
    )
    assert chunk.matches("bf16", ("k",), ("c", 0), updates, None, None)
    assert not chunk.matches("fp32", ("k",), ("c", 0), updates, None, None)
    assert not chunk.matches("bf16", ("k",), ("c", 0), updates, scale_t, None)
    assert not chunk.matches("bf16", ("k",), ("c", 0), updates, None, skip_t)

    # Refresh with new seeds & hparams on the SAME tensor pointers across >ring-size steps -> bit-exact every step!
    hp2 = (0.9, 0.999, 2e-3 / 0.19, 0.0447, 1e-8, 0.999, 0.1, 0.001)
    seen_slots: list[int] = []
    for step_k in range(adamw_bf16._CAPTURED_PINNED_RING + 2):
        updates2 = [
            adamw_bf16._FusedUpdate(
                p, (p, g, ea, easq), hp2, 90 + step_k * 10 + i, adamw_bf16._divisibility((p, g, ea, easq))
            )
            for i, (p, g, ea, easq) in enumerate(zip(params, grads, eas, easqs, strict=True))
        ]
        assert chunk.matches("bf16", ("k",), ("c", 0), updates2, None, None)
        refreshed = layout.try_refresh(updates2)
        assert refreshed is not None
        r_idx, r_hp, _, r_packed = refreshed
        pinned = chunk.stage_to_device(r_idx, r_hp, r_packed, None, None)
        seen_slots.append(pinned.data_ptr())
        ref_idx2, ref_hp2, _ = adamw_bf16._launch_tables(updates2)
        assert torch.equal(
            chunk.dev_raw[:idx_bytes].view(torch.int64).view(adamw_bf16._INDEX_ROWS, len(updates)), ref_idx2
        )
        assert torch.equal(
            chunk.dev_raw[hp_off:hp_end].view(torch.float32).view(adamw_bf16._HPARAM_ROWS, len(updates)), ref_hp2
        )
    # Distinct ring slots used across the first _CAPTURED_PINNED_RING calls, wrapping deterministically after!
    assert len(set(seen_slots[: adamw_bf16._CAPTURED_PINNED_RING])) == adamw_bf16._CAPTURED_PINNED_RING
    assert seen_slots[adamw_bf16._CAPTURED_PINNED_RING] == seen_slots[0]

    # Fresh grad allocation changes data_ptr -> guard MUST reject replay!
    grads_new = [g.clone() for g in grads]
    updates_bad = [
        adamw_bf16._FusedUpdate(p, (p, g, ea, easq), hp2, 90 + i, adamw_bf16._divisibility((p, g, ea, easq)))
        for i, (p, g, ea, easq) in enumerate(zip(params, grads_new, eas, easqs, strict=True))
    ]
    assert not chunk.matches("bf16", ("k",), ("c", 0), updates_bad, None, None)


def test_adamw_captured_graph_top_of_step_fast_replay_bit_exact_and_guards() -> None:
    """Verify ``_CapturedAdamGraph`` top-of-step zero-alloc ctypes fast replay writes bit-exact BF16 SR seeds and
    dynamic LR-scheduled hparams into ``dev_raw`` while bumping step counters, param versions, and guarding pointers."""
    torch.manual_seed(88)
    n_active = 12
    params = [torch.nn.Parameter(torch.randn(32 + i * 8, dtype=torch.bfloat16)) for i in range(n_active)]
    unused_p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    names = [f"layers.{i // 2}.lora_{'A' if i % 2 == 0 else 'B'}.weight" for i in range(n_active)]
    for p in params:
        p.grad = torch.randn_like(p)
    unused_p.grad = None

    groups = [
        {
            "params": params[:6] + [unused_p],
            "param_names": names[:6] + ["unused.weight"],
            "lr": 1e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
        {
            "params": params[6:],
            "param_names": names[6:],
            "lr": 2e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0,
        },
    ]
    state_map: dict[torch.Tensor, dict] = {}
    for p in [*params, unused_p]:
        state_map[p] = {"step": 2, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    def _build_ref_updates(step_num: int, lrs: tuple[float, float]) -> list[adamw_bf16._FusedUpdate]:
        out: list[adamw_bf16._FusedUpdate] = []
        mix = adamw_bf16._splitmix64(adamw_bf16._SR_KEY ^ step_num)
        for idx_p, (p, nm) in enumerate(zip(params, names, strict=True)):
            g_idx = 0 if idx_p < 6 else 1
            lr = lrs[g_idx]
            wd = 0.01 if g_idx == 0 else 0.0
            b1, b2, eps = 0.9, 0.999, 1e-8
            hp = (
                b1,
                b2,
                lr / (1.0 - b1**step_num),
                (1.0 - b2**step_num) ** 0.5,
                eps,
                1.0 - lr * wd,
                1.0 - b1,
                1.0 - b2,
            )
            seed = adamw_bf16._splitmix64(mix ^ adamw_bf16._cached_sr_param_index(nm)) & adamw_bf16._SR_SEED_MASK
            st = state_map[p]
            assert p.grad is not None
            ts = (p, p.grad, st["exp_avg"], st["exp_avg_sq"])
            out.append(adamw_bf16._FusedUpdate(p, ts, hp, seed, adamw_bf16._divisibility(ts)))
        return out

    init_updates = _build_ref_updates(2, (1e-4, 2e-4))
    init_idx, init_hp, _ = adamw_bf16._launch_tables(init_updates)
    replays = [0]

    class _MockGraph:
        def replay(self) -> None:
            replays[0] += 1

    scale_buf = torch.empty((), dtype=torch.float32)
    skip_buf = torch.empty((), dtype=torch.bool)
    chunk = adamw_bf16._CapturedAdamChunk(
        kind="bf16",
        launch_key=("k",),
        cache_key=("c", 0),
        updates=init_updates,
        device=torch.device("cpu"),
        eff_scale=scale_buf,
        skip=skip_buf,
        group_indices=tuple(0 if i < 6 else 1 for i in range(n_active)),
        states=tuple(state_map[p] for p in params),
        param_indices=tuple(adamw_bf16._cached_sr_param_index(nm) for nm in names),
        shared_static_scale=scale_buf,
        shared_static_skip=skip_buf,
    )
    chunk.stage_to_device(init_idx, init_hp, None, torch.tensor(1.0), torch.tensor(False))

    ptr_guards = tuple(
        (
            u.param,
            state_map[u.param],
            u.tensors[2],
            u.tensors[3],
            u.tensors[0].data_ptr(),
            u.tensors[1].data_ptr(),
            u.tensors[2].data_ptr(),
            u.tensors[3].data_ptr(),
        )
        for u in init_updates
    )
    cap_graph = adamw_bf16._CapturedAdamGraph(
        device=torch.device("cpu"),
        graph=_MockGraph(),
        chunks=(chunk,),
        all_params=list(params),
        all_group_states=tuple(state_map[p] for p in [*params[:6], unused_p, *params[6:]]),
        no_grad_params=(unused_p,),
        ptr_guards=ptr_guards,
        num_groups=2,
        total_params=n_active + 1,
        static_scale=scale_buf,
        static_skip=skip_buf,
    )

    idx_bytes, hp_off, hp_end = adamw_bf16._staging_byte_layout(n_active)
    for step_num, (lr0, lr1, scale_v) in ((3, (1.5e-4, 2.5e-4, 0.75)), (4, (0.8e-4, 1.2e-4, 1.0))):
        groups[0]["lr"] = lr0
        groups[1]["lr"] = lr1
        g_scale = torch.tensor(scale_v, dtype=torch.float32)
        g_skip = torch.tensor(False, dtype=torch.bool)
        assert cap_graph.matches(groups, state_map, g_scale, g_skip)
        v_before = [p._version for p in params]
        cap_graph.fast_replay(groups, g_scale, g_skip)
        assert replays[0] == step_num - 2
        assert all(state_map[p]["step"] == step_num for p in [*params, unused_p])
        assert all(p._version == vb + 1 for p, vb in zip(params, v_before, strict=True))
        assert float(scale_buf.item()) == scale_v
        ref_idx, ref_hp, _ = adamw_bf16._launch_tables(_build_ref_updates(step_num, (lr0, lr1)))
        assert torch.equal(chunk.dev_raw[:idx_bytes].view(torch.int64).view(adamw_bf16._INDEX_ROWS, n_active), ref_idx)
        assert torch.equal(
            chunk.dev_raw[hp_off:hp_end].view(torch.float32).view(adamw_bf16._HPARAM_ROWS, n_active), ref_hp
        )

    # Guards MUST reject missing scale/skip, newly populated unused grad, or changed grad address!
    assert not cap_graph.matches(groups, state_map, None, torch.tensor(False))
    assert not cap_graph.matches(groups, state_map, torch.tensor(1.0), None)
    unused_p.grad = torch.ones_like(unused_p)
    assert not cap_graph.matches(groups, state_map, torch.tensor(1.0), torch.tensor(False))
    unused_p.grad = None
    params[0].grad = params[0].grad.clone()
    assert not cap_graph.matches(groups, state_map, torch.tensor(1.0), torch.tensor(False))


def test_adamw_bf16_optimizer_from_args_ep_pipelining_and_state_dict_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """``adamw_bf16_optimizer_from_args`` on a multi-layer EP8 MoE model (Qwen3.5-35B-A3B layout) must arm
    step-boundary pipelining via ``nn.Module.register_state_dict_pre_hook`` and drain pending stages on
    ``model.state_dict()``."""
    monkeypatch.setenv("HALO_STEP_PIPE_EXPERT_ADAMW", "1")
    torch.manual_seed(2026)

    class _EPQwen3_5MoEStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ep_size = 8
            self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 8, 16, dtype=torch.float32))
            self.down_proj = torch.nn.Parameter(torch.randn(4, 8, 8, dtype=torch.float32))

    class _Qwen3_5EP8ModelStub(torch.nn.Module):
        def __init__(self, num_layers: int = 3) -> None:
            super().__init__()
            self.embed = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
            self.layers = torch.nn.ModuleList([_EPQwen3_5MoEStub() for _ in range(num_layers)])

    model = _Qwen3_5EP8ModelStub(num_layers=3)
    args = types.SimpleNamespace(
        learning_rate=1.0e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1.0e-8,
        weight_decay=0.0,
    )
    opt = adamw_bf16.adamw_bf16_optimizer_from_args(model, args, decay_parameters=[])
    assert len(opt._pipe_param_to_stage) == 4  # L1 + L2 (2 expert params each); L0 stays synchronous
    assert not hasattr(model.layers[0], "_halo_pipelined_opt")
    assert hasattr(model.layers[1], "_halo_pipelined_opt")
    assert hasattr(model.layers[2], "_halo_pipelined_opt")

    # Snapshot L1/L2 weights, run a step, verify L1/L2 stay deferred until model.state_dict() triggers the pre-hook.
    l0_before = model.layers[0].gate_up_proj.detach().clone()
    l1_before = model.layers[1].gate_up_proj.detach().clone()
    l2_before = model.layers[2].down_proj.detach().clone()
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()

    assert not torch.equal(model.layers[0].gate_up_proj, l0_before)
    assert opt.has_pending_pipelined_steps()
    assert torch.equal(model.layers[1].gate_up_proj, l1_before)
    assert torch.equal(model.layers[2].down_proj, l2_before)

    sd = model.state_dict()
    assert not opt.has_pending_pipelined_steps()
    assert not torch.equal(sd["layers.1.gate_up_proj"], l1_before)
    assert not torch.equal(sd["layers.2.down_proj"], l2_before)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
