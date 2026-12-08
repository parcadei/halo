"""Unit tests for Wave 6 fused grad_norm, AdamWBF16 staging/chunk cache/deferred divisor, and Nemotron-H hooks."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from halo.kernels.fused_grad_norm import (
    _ELEMS_PER_PROGRAM,
    _build_norm_index_table,
    _NormStagingPool,
    fused_grad_norm_sq,
)


def test_fused_grad_norm_index_table_offsets_and_rejections():
    """``_build_norm_index_table`` builds exact element offsets (including negative offsets), counts CTA programs,
    and routes empty or non-contiguous shards to the fallback list."""
    buf = torch.zeros(2 * _ELEMS_PER_PROGRAM + 1024, dtype=torch.bfloat16)
    t_mid = buf[512 : 512 + _ELEMS_PER_PROGRAM + 7]
    t_before = buf[16:144]
    t_empty = torch.empty(0, dtype=torch.bfloat16)
    t_strided = buf[0:64:2]

    index, total_programs, accepted, rejected = _build_norm_index_table([t_mid, t_before, t_empty, t_strided])
    assert accepted == [t_mid, t_before]
    assert rejected == [t_empty, t_strided]
    assert total_programs == 3
    rows = index.tolist()
    assert rows[0] == [0, 2]
    assert rows[1] == [t_mid.numel(), t_before.numel()]
    assert rows[2][0] == 0 and rows[2][1] < 0
    base = t_mid.data_ptr()
    assert base + rows[2][1] * t_before.element_size() == t_before.data_ptr()


def test_norm_staging_pool_reuses_completed_slot_before_growing(monkeypatch):
    """``_NormStagingPool.acquire`` reuses completed slots BEFORE growing so ``pin_memory()`` never stalls Steps 2+."""
    import halo.kernels.fused_grad_norm as fgn  # noqa: PLC0415

    created: list[object] = []

    class _FakeEvent:
        def __init__(self) -> None:
            self.done = True

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.done = True

    class _FakeSlot:
        def __init__(self, _dev: torch.device) -> None:
            self.event = _FakeEvent()
            self.used = False
            created.append(self)

    monkeypatch.setattr(fgn, "_NormStagingSlot", _FakeSlot)
    pool = _NormStagingPool(torch.device("cpu"))
    s0 = pool.acquire()
    s0.used = True
    s0.event.done = True
    s1 = pool.acquire()
    assert s1 is s0 and len(created) == 1
    s0.event.done = False
    s2 = pool.acquire()
    assert s2 is not s0 and len(created) == 2


def test_fused_grad_norm_sq_matches_foreach_on_cpu_mixed_dtypes():
    """``fused_grad_norm_sq`` matches PyTorch ``_foreach_norm`` squared sum across empty, bf16, fp32, and strided."""
    torch.manual_seed(42)
    dev = torch.device("cpu")
    assert fused_grad_norm_sq([], device=dev).item() == 0.0

    shards = [
        torch.randn(137, dtype=torch.bfloat16),
        torch.randn(512, dtype=torch.float32),
        torch.randn(8, 16, dtype=torch.bfloat16).t(),
    ]
    got = fused_grad_norm_sq(shards, device=dev)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    ref = torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(dev)
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_nemotron_deferred_expert_divide_hooks_parity_and_safety_guards(monkeypatch):
    """Nemotron-H 0-sensitive-path hooks fold power-of-two single-group EP expert division into AdamWBF16, scale
    ONLY the expert bucket's squared norm by ``(1/divisor)^2``, and fail closed on every opt-out condition."""
    pytest.importorskip("peft")
    import halo.trainers.parallelism.grad_clipping as gc_mod  # noqa: PLC0415
    import halo.trainers.parallelism.grad_sync as gs_mod  # noqa: PLC0415
    from halo.trainers.parallelism.nemotron_gradients import install_nemotron_gradient_hooks  # noqa: PLC0415

    install_nemotron_gradient_hooks()
    monkeypatch.setattr(gc_mod, "current_device", lambda: torch.device("cpu"))

    class _MockOpt:
        def __init__(self, params: list[nn.Parameter]) -> None:
            self.param_groups = [{"params": list(params)}]
            self.deferred_scale: torch.Tensor | None = None
            self.deferred_divisors: list[tuple[list[nn.Parameter], float]] = []

        def defer_grad_scale(self, scale: torch.Tensor) -> None:
            self.deferred_scale = scale

        def defer_grad_divisor(self, params, divisor: float) -> None:
            self.deferred_divisors.append((list(params), float(divisor)))

    class _MockModel(nn.Module):
        def __init__(self, model_type: str = "nemotron_h") -> None:
            super().__init__()
            self.config = types.SimpleNamespace(model_type=model_type)
            self.w_exp = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
            self.w_dense = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))

    class _MockTrainer(gc_mod.GradientClippingMixin, gs_mod.GradientSyncMixin):
        def __init__(
            self,
            model: _MockModel,
            *,
            stage_world_size: int = 8,
            expert_tp_size: int = 1,
            expert_lora=None,
            callbacks=(),
        ) -> None:
            self.model = model
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._pp_chain_group = None
            self.state = types.SimpleNamespace(global_step=0)
            self._ep_config = types.SimpleNamespace(
                runs_post_backward_sweep=True,
                sweep_reduces_across_replicas=False,
                stage_world_size=stage_world_size,
                expert_tp_size=expert_tp_size,
                fp32_grad_reduce=False,
                expert_replica_group=None,
                expert_tp_group=None,
                dispatch_ep_group=None,
                expert_lora=expert_lora,
            )
            self.optimizer = _MockOpt(list(model.parameters()))
            self.callback_handler = types.SimpleNamespace(callbacks=list(callbacks))

        def _top_level_model(self) -> nn.Module:
            return self.model

        def _get_sharded_expert_param_ids(self) -> set[int]:
            return {id(self.model.w_exp)}

        def _get_ep_param_ids(self) -> set[int]:
            return {id(self.model.w_exp)}

        def _tp_sharded_plain_param_ids(self) -> set[int]:
            return set()

    torch.manual_seed(77)
    g_exp_orig = (torch.randn(4, 8, dtype=torch.bfloat16) * 4.0).clone()
    g_dense_orig = (torch.randn(4, 8, dtype=torch.bfloat16) * 2.0).clone()

    # 1. Happy path: Nemotron-H EP8 single-group power-of-two divisor=8 defers division & scales expert norm^2 by 1/64.
    m = _MockModel("nemotron_h")
    m.w_exp.grad = g_exp_orig.clone()
    m.w_dense.grad = g_dense_orig.clone()
    trainer = _MockTrainer(m, stage_world_size=8)
    clip_fn = trainer._global_norm_clip(
        "Expert-parallel", lambda _p: trainer._run_deferred_grad_sweep(), defer_to_optimizer=True
    )
    got_norm = clip_fn(list(m.parameters()), max_norm=1.0)

    # Expert grad MUST stay undivided in place; optimizer receives defer_grad_divisor([w_exp], 8.0) and clip scale.
    assert torch.equal(m.w_exp.grad, g_exp_orig)
    assert trainer.optimizer.deferred_divisors == [([m.w_exp], 8.0)]
    assert trainer.optimizer.deferred_scale is not None

    ref_exp_sq = (g_exp_orig.div(8).float().pow(2)).sum()
    ref_dense_sq = (g_dense_orig.float().pow(2)).sum()
    ref_norm = (ref_exp_sq + ref_dense_sq).sqrt()
    assert torch.allclose(got_norm, ref_norm, rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        trainer.optimizer.deferred_scale, gc_mod.clip_coefficient(1.0, ref_norm), rtol=1e-5, atol=1e-5
    )

    # 2. Opt-out guard: non-power-of-two divisor (6) falls back to eager grad.div_(6).
    m_np2 = _MockModel("nemotron_h")
    m_np2.w_exp.grad = g_exp_orig.clone()
    m_np2.w_dense.grad = g_dense_orig.clone()
    t_np2 = _MockTrainer(m_np2, stage_world_size=6)
    clip_np2 = t_np2._global_norm_clip(
        "Expert-parallel", lambda _p: t_np2._run_deferred_grad_sweep(), defer_to_optimizer=True
    )
    clip_np2(list(m_np2.parameters()), max_norm=1.0)
    assert t_np2.optimizer.deferred_divisors == []
    assert torch.equal(m_np2.w_exp.grad, g_exp_orig.div(6))

    # 3. Opt-out guard: non-Nemotron model falls back to eager grad.div_(8).
    m_other = _MockModel("llama")
    m_other.w_exp.grad = g_exp_orig.clone()
    m_other.w_dense.grad = g_dense_orig.clone()
    t_other = _MockTrainer(m_other, stage_world_size=8)
    clip_other = t_other._global_norm_clip(
        "Expert-parallel", lambda _p: t_other._run_deferred_grad_sweep(), defer_to_optimizer=True
    )
    clip_other(list(m_other.parameters()), max_norm=1.0)
    assert t_other.optimizer.deferred_divisors == []
    assert torch.equal(m_other.w_exp.grad, g_exp_orig.div(8))

    # 4. Opt-out guard: active expert_lora falls back cleanly.
    m_lora = _MockModel("nemotron_h")
    m_lora.w_exp.grad = g_exp_orig.clone()
    m_lora.w_dense.grad = g_dense_orig.clone()
    t_lora = _MockTrainer(m_lora, stage_world_size=8, expert_lora=object())
    clip_lora = t_lora._global_norm_clip(
        "Expert-parallel", lambda _p: t_lora._run_deferred_grad_sweep(), defer_to_optimizer=True
    )
    clip_lora(list(m_lora.parameters()), max_norm=1.0)
    assert t_lora.optimizer.deferred_divisors == []
    assert torch.equal(m_lora.w_exp.grad, g_exp_orig.div(8))

    # 5. Opt-out guard: HALO_DEFER_EXPERT_DIVIDE=0 falls back cleanly.
    monkeypatch.setenv("HALO_DEFER_EXPERT_DIVIDE", "0")
    m_off = _MockModel("nemotron_h")
    m_off.w_exp.grad = g_exp_orig.clone()
    m_off.w_dense.grad = g_dense_orig.clone()
    t_off = _MockTrainer(m_off, stage_world_size=8)
    clip_off = t_off._global_norm_clip(
        "Expert-parallel", lambda _p: t_off._run_deferred_grad_sweep(), defer_to_optimizer=True
    )
    clip_off(list(m_off.parameters()), max_norm=1.0)
    assert t_off.optimizer.deferred_divisors == []
    assert torch.equal(m_off.w_exp.grad, g_exp_orig.div(8))


def test_adamw_bf16_deferred_divisor_bit_exact_and_staging_pool_reuse(monkeypatch):
    """Verify ``AdamWBF16.defer_grad_divisor`` bit-exact parity vs eager ``grad.div_(8)``, ``zero_grad`` clearing,
    ``_LaunchStagingPool.acquire`` reuse-before-grow, and ``_StaticChunkLayout.try_refresh``."""
    pytest.importorskip("triton")
    from halo.optimizers import adamw_bf16 as ab  # noqa: PLC0415

    torch.manual_seed(99)
    p_ref = nn.Parameter(torch.randn(128, dtype=torch.bfloat16))
    p_def = nn.Parameter(p_ref.detach().clone())
    g_raw = (torch.randn(128, dtype=torch.bfloat16) * 8.0).clone()
    clip = torch.tensor(0.375, dtype=torch.float32)

    opt_ref = ab.AdamWBF16([("w", p_ref)], lr=1e-2, use_triton=False)
    opt_def = ab.AdamWBF16([("w", p_def)], lr=1e-2, use_triton=False)

    p_ref.grad = g_raw.clone().div_(8)
    opt_ref.defer_grad_scale(clip)
    opt_ref.step()

    p_def.grad = g_raw.clone()
    opt_def.defer_grad_divisor([p_def], 8.0)
    opt_def.defer_grad_scale(clip)
    opt_def.step()

    assert torch.equal(p_def, p_ref), "Power-of-two deferred expert divisor must be bit-exact in bf16"
    assert torch.equal(opt_def.state[p_def]["exp_avg"], opt_ref.state[p_ref]["exp_avg"])
    assert torch.equal(opt_def.state[p_def]["exp_avg_sq"], opt_ref.state[p_ref]["exp_avg_sq"])

    # zero_grad clears any stale deferred divisor.
    opt_def.defer_grad_divisor([p_def], 8.0)
    assert opt_def._grad_divisors
    opt_def.zero_grad()
    assert not opt_def._grad_divisors

    # _LaunchStagingPool reuses completed slot before growing.
    created: list[object] = []

    class _FakeEvent:
        def __init__(self) -> None:
            self.done = True

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.done = True

    class _FakeSlot:
        def __init__(self, _dev: torch.device, cap: int) -> None:
            self.capacity = cap
            self.event = _FakeEvent()
            self.used = False
            created.append(self)

    monkeypatch.setattr(ab, "_LaunchStagingSlot", _FakeSlot)
    pool = ab._LaunchStagingPool(torch.device("cpu"))
    s0 = pool.acquire(16)
    s0.used = True
    s0.event.done = True
    s1 = pool.acquire(16)
    assert s1 is s0 and len(created) == 1
    s0.event.done = False
    s2 = pool.acquire(16)
    assert s2 is not s0 and len(created) == 2

    # _StaticChunkLayout refreshes new grad addresses & seeds in place and invalidates on param-ptr change.
    pa = torch.zeros(32, dtype=torch.bfloat16)
    ea = torch.zeros(32, dtype=torch.bfloat16)
    easq = torch.zeros(32, dtype=torch.bfloat16)
    g1 = torch.zeros(32, dtype=torch.bfloat16)
    g2 = torch.zeros(32, dtype=torch.bfloat16)
    hp1 = (0.9, 0.999, 0.1, 0.2, 1e-8, 0.99, 0.1, 0.001)
    hp2 = (0.9, 0.999, 0.05, 0.3, 1e-8, 0.99, 0.1, 0.001)
    u1 = ab._FusedUpdate(pa, (pa, g1, ea, easq), hp1, 11, ab._divisibility((pa, g1, ea, easq)))
    u2 = ab._FusedUpdate(pa, (pa, g2, ea, easq), hp2, 22, ab._divisibility((pa, g2, ea, easq)))
    idx, hparams, n_prog = ab._launch_tables([u1])
    layout = ab._StaticChunkLayout([u1], idx, hparams, n_prog, reuse_dynamic=True)
    refreshed = layout.try_refresh([u2], reuse_dynamic=True)
    assert refreshed is not None
    idx2, hp_t2, n_prog2, _ = refreshed
    assert n_prog2 == n_prog
    assert idx2[ab._ROW_SEED.value, 0].item() == 22
    assert torch.allclose(hp_t2[:, 0], torch.tensor(hp2, dtype=torch.float32))
    # Invalidates when parameter storage changes.
    pb = torch.zeros(32, dtype=torch.bfloat16)
    u_bad = ab._FusedUpdate(pa, (pb, g2, ea, easq), hp2, 22, ab._divisibility((pb, g2, ea, easq)))
    assert layout.try_refresh([u_bad], reuse_dynamic=True) is None

    # Packed launch table layout keeps BOTH index and hparam slices 16-byte aligned for odd & even tensor counts.
    for k in (1, 2, 3, 5, 15, 16, 17, 255, 256):
        idx_i64, hp_off_i64, hp_i64, total_i64 = ab._packed_i64_layout(k)
        packed = torch.empty(total_i64, dtype=torch.int64)
        idx_view = packed[:idx_i64]
        hp_view = packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
        assert idx_view.data_ptr() % 16 == 0, f"k={k}: index view misaligned"
        assert hp_view.data_ptr() % 16 == 0, f"k={k}: hparams view misaligned"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
