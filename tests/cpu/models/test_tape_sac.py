#!/usr/bin/env python
"""Adversarial unit tests for 0-sensitive-path TapeSAC: EP/dense budget ceilings and headroom floors, 4-tier Pareto
knapsack transitions (abundant -> medium -> tight -> OOM-proof Tier-F), exact forward/backward gradient equivalence
across Tier-0/1/2/F (both use_reentrant=True and False), Tier-1 saved_tensors_hooks eviction proof, Tier-2
RecomputeScope preservation, 3-step live calibration with grad_accum, opt-out guards, variable-seqlen dynamic
step-down, and single-GPU emergency brake."""

from __future__ import annotations

import functools
import gc
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from halo.models.tape_sac import (
    KIND_DENSE,
    KIND_FULL_ATTN,
    KIND_GDN,
    TIER_0,
    TIER_1,
    TIER_2,
    TIER_F,
    CalibrationSnapshot,
    MemoryReader,
    TapeSACController,
    TapeSACRegion,
    _PinnedGdnOffloadPool,
    _ReplayToken,
    can_subblock_checkpoint,
    compute_budget_alloc_bytes,
    compute_host_offload_cap_bytes,
    is_active_all_tier_0,
    layer_sac_context,
    register_tape_sac_replay,
    solve_tape_sac_policy,
)

GIB = 1 << 30
MIB = 1 << 20


def test_budget_and_knapsack_tiers_across_vram_regimes():
    # 1. Qwen3-4B LoRA 1xH200 (141 GiB total, ~10 GiB alloc -> ALL 36 layers Tier-0).
    snap_q3_4b = CalibrationSnapshot(
        peak=10 * GIB,
        head_phase_peak=9 * GIB,
        backward_peak=10 * GIB,
        reserved_peak=12 * GIB,
        non_torch_bytes=2 * GIB,
        total_device_bytes=140 * GIB,
        layer_input_bytes=16 * MIB,
        recompute_bytes_by_kind={KIND_DENSE: 260 * MIB},
        cal_tokens=4096,
    )
    plan_q3 = solve_tape_sac_policy(snap_q3_4b, [KIND_DENSE] * 36, [0] * 36, is_ep=False)
    assert all(t == TIER_0 for t in plan_q3.tiers)
    assert plan_q3.predicted_peak <= plan_q3.budget_alloc

    # 2. Qwen3.5-35B-A3B EP8 4k (140 GiB total, 71.6 GiB alloc, 82.6 GiB res -> EP 0.84 additive cap).
    kinds_q35 = [KIND_GDN if (i + 1) % 4 != 0 else KIND_FULL_ATTN for i in range(40)]
    h_bytes_4k = [64 * MIB if k == KIND_GDN else 0 for k in kinds_q35]
    snap_q35_4k = CalibrationSnapshot(
        peak=int(71.6 * GIB),
        head_phase_peak=int(67.0 * GIB),
        backward_peak=int(70.0 * GIB),
        reserved_peak=int(82.6 * GIB),
        non_torch_bytes=3 * GIB,
        total_device_bytes=140 * GIB,
        layer_input_bytes=16 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 280 * MIB, KIND_FULL_ATTN: 220 * MIB},
        cal_tokens=4096,
    )
    plan_4k = solve_tape_sac_policy(snap_q35_4k, kinds_q35, h_bytes_4k, is_ep=True)
    assert plan_4k.budget_alloc < int(0.84 * 140 * GIB)
    assert plan_4k.predicted_peak <= plan_4k.budget_alloc
    assert sum(t != TIER_F for t in plan_4k.tiers) >= 35
    assert sum(plan_4k.save_gdn_h) > 0

    # 3. Medium/tight 8k-16k EP8: knapsack mixes Tier-2 (token mixer unckpt, MoE ckpt) and never exceeds budget.
    snap_q35_16k = CalibrationSnapshot(
        peak=int(88.0 * GIB),
        head_phase_peak=int(86.0 * GIB),
        backward_peak=int(88.0 * GIB),
        reserved_peak=int(96.0 * GIB),
        non_torch_bytes=3 * GIB,
        total_device_bytes=140 * GIB,
        layer_input_bytes=64 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 960 * MIB, KIND_FULL_ATTN: 800 * MIB},
        cal_tokens=16384,
    )
    h_bytes_16k = [256 * MIB if k == KIND_GDN else 0 for k in kinds_q35]
    plan_16k = solve_tape_sac_policy(snap_q35_16k, kinds_q35, h_bytes_16k, is_ep=True)
    assert plan_16k.predicted_peak <= plan_16k.budget_alloc
    assert TIER_2 in plan_16k.tiers
    # GDN layers rank ahead of dense/lower-gain upgrades under constrained budget.
    gdn_upgraded = sum(t != TIER_F for t, k in zip(plan_16k.tiers, kinds_q35, strict=True) if k == KIND_GDN)
    assert gdn_upgraded > 0

    # 4. Ultra-tight VRAM (Muse-Spark / batch=max): ALL Tier-F, 0 extra bytes, 0 OOM.
    snap_tight = CalibrationSnapshot(
        peak=260 * GIB,
        head_phase_peak=255 * GIB,
        backward_peak=260 * GIB,
        reserved_peak=265 * GIB,
        non_torch_bytes=3 * GIB,
        total_device_bytes=268 * GIB,
        layer_input_bytes=64 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 512 * MIB, KIND_FULL_ATTN: 512 * MIB},
        cal_tokens=4096,
    )
    plan_tight = solve_tape_sac_policy(snap_tight, kinds_q35, h_bytes_4k, is_ep=True)
    assert all(t == TIER_F for t in plan_tight.tiers)
    assert all(not sh for sh in plan_tight.save_gdn_h)
    assert plan_tight.extra_bytes == 0

    # 5. Absolute headroom floor (max(10 GiB, 9%)) overrides a permissive custom budget_fraction_override.
    snap_small_gpu = CalibrationSnapshot(
        peak=10 * GIB,
        head_phase_peak=10 * GIB,
        backward_peak=10 * GIB,
        reserved_peak=10 * GIB,
        non_torch_bytes=0,
        total_device_bytes=24 * GIB,
        layer_input_bytes=0,
        recompute_bytes_by_kind={KIND_DENSE: 100 * MIB},
        cal_tokens=1024,
    )
    # 0.90 * 24 = 21.6 GiB, but 24 - 10 GiB min headroom = 14 GiB strictly caps it.
    assert compute_budget_alloc_bytes(snap_small_gpu, is_ep=False, budget_fraction_override=0.90) == 14 * GIB


def test_tier1_tape_sac_region_actually_evicts_and_replays_bit_identically():
    torch.manual_seed(7)
    x = torch.randn(2, 16, 32, requires_grad=True)
    w_norm = torch.ones(32, requires_grad=True)
    w_proj = torch.randn(32, 32, requires_grad=True)

    def _rmsnorm(inp, weight, eps):
        return F.rms_norm(inp, (inp.shape[-1],), weight, eps)

    # Reference without TapeSACRegion.
    x_ref = x.detach().clone().requires_grad_(True)
    wn_ref = w_norm.detach().clone().requires_grad_(True)
    wp_ref = w_proj.detach().clone().requires_grad_(True)
    y_ref = F.linear(_rmsnorm(x_ref, wn_ref, 1e-6), wp_ref)
    (y_ref * y_ref).sum().backward()

    # Under TapeSACRegion: spy on _pack/_unpack to prove _ReplayToken eviction + exact replay.
    packed_tokens: list[object] = []
    unpacked_count = [0]

    class _SpyRegion(TapeSACRegion):
        def _pack(self, t):
            res = super()._pack(t)
            if isinstance(res, _ReplayToken):
                packed_tokens.append(res)
            return res

        @staticmethod
        def _unpack(p):
            if isinstance(p, _ReplayToken):
                unpacked_count[0] += 1
            return TapeSACRegion._unpack(p)

    region = _SpyRegion()

    with region:
        normed = _rmsnorm(x, w_norm, 1e-6)
        register_tape_sac_replay(normed, _rmsnorm, (x, w_norm, 1e-6))
        y = F.linear(normed, w_proj)

    # Recipes cleared immediately on exit (no strong-ref leak).
    assert len(region._recipes) == 0
    assert len(packed_tokens) >= 1

    (y * y).sum().backward()
    assert unpacked_count[0] >= 1

    torch.testing.assert_close(y, y_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(w_norm.grad, wn_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(w_proj.grad, wp_ref.grad, rtol=1e-6, atol=1e-6)


class _ToySACLayer(GradientCheckpointingLayer):
    def __init__(self, dim: int, block_type: str = "linear_attention"):
        super().__init__()
        self.block_type = block_type
        self.input_layernorm = nn.RMSNorm(dim, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=1e-6)
        self.mixer = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2, bias=False), nn.SiLU(), nn.Linear(dim * 2, dim, bias=False))
        self.mixer_calls = 0
        self.mlp_calls = 0
        self.mlp_scopes: list[tuple[bool, bool]] = []
        self.on_forward = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.on_forward is not None:
            self.on_forward()
        with layer_sac_context(self) as (tier, _save_h):
            residual = hidden_states
            normed1 = F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.input_layernorm.weight, 1e-6)
            register_tape_sac_replay(
                normed1,
                lambda h, w: F.rms_norm(h, (h.shape[-1],), w, 1e-6),
                (hidden_states, self.input_layernorm.weight),
            )
            self.mixer_calls += 1
            hidden_states = residual + self.mixer(normed1)

            residual = hidden_states

            def _run_mlp(h: torch.Tensor) -> torch.Tensor:
                self.mlp_calls += 1
                scope = active_recompute_scope()
                if scope is not None:
                    slot = scope.slot(self, "moe_replay")
                    self.mlp_scopes.append((True, scope.is_recompute))
                    if not scope.is_recompute:
                        slot["token"] = "saved_in_pass1"
                    else:
                        assert slot["token"] == "saved_in_pass1"
                else:
                    self.mlp_scopes.append((False, False))
                n2 = F.rms_norm(h, (h.shape[-1],), self.post_attention_layernorm.weight, 1e-6)
                return self.mlp(n2)

            if (
                tier == TIER_2
                and self.training
                and torch.is_grad_enabled()
                and can_subblock_checkpoint(self, hidden_states)
            ):
                mlp_out = self._gradient_checkpointing_func(_run_mlp, hidden_states)
            else:
                mlp_out = _run_mlp(hidden_states)
            return residual + mlp_out


class _ToyBackbone(nn.Module):
    def __init__(self, num_layers: int, dim: int, *, use_reentrant: bool):
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=num_layers)
        self.layers = nn.ModuleList([_ToySACLayer(dim) for _ in range(num_layers)])
        ckpt_fn = scoped_checkpoint_func(
            functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
        )
        for layer in self.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = ckpt_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_all_four_tiers_match_gradients_and_tier2_preserves_recompute_scope(use_reentrant):
    torch.manual_seed(23)
    dim = 16
    base_model = _ToyBackbone(4, dim, use_reentrant=use_reentrant)
    x0 = torch.randn(2, 8, dim)
    dy = torch.randn(2, 8, dim)

    # Reference: all Tier-F (stock gradient checkpointing).
    ref_model = _ToyBackbone(4, dim, use_reentrant=use_reentrant)
    ref_model.load_state_dict(base_model.state_dict())
    x_ref = x0.clone().requires_grad_(True)
    y_ref = ref_model(x_ref)
    (y_ref * dy).sum().backward()
    ref_grads = {name: p.grad.clone() for name, p in ref_model.named_parameters()}

    # Assign each layer a distinct tier: [TIER_0, TIER_1, TIER_2, TIER_F].
    sac_model = _ToyBackbone(4, dim, use_reentrant=use_reentrant)
    sac_model.load_state_dict(base_model.state_dict())
    ctrl = TapeSACController(allow_cpu_for_test=True)
    ctrl._checked_eligibility = True
    ctrl.calibrated = True
    ctrl._is_ep = False
    ctrl._layer_kinds = (KIND_GDN,) * 4
    ctrl._allow_tier_2 = (True,) * 4
    ctrl.snapshot = CalibrationSnapshot(
        peak=10 * GIB,
        head_phase_peak=10 * GIB,
        backward_peak=10 * GIB,
        reserved_peak=10 * GIB,
        non_torch_bytes=0,
        total_device_bytes=140 * GIB,
        layer_input_bytes=0,
        recompute_bytes_by_kind={KIND_GDN: 100 * MIB},
        cal_tokens=16,
    )
    ctrl.plan = solve_tape_sac_policy(ctrl.snapshot, ctrl._layer_kinds, [0] * 4, is_ep=False)
    # Override plan to exercise all 4 tiers simultaneously.
    ctrl.plan = types.SimpleNamespace(
        tiers=(TIER_0, TIER_1, TIER_2, TIER_F),
        save_gdn_h=(True, False, False, False),
        predicted_peak=11 * GIB,
        budget_alloc=100 * GIB,
        extra_bytes=1 * GIB,
    )

    x_sac = x0.clone().requires_grad_(True)
    y_sac = ctrl.run_backbone_forward(
        sac_model,
        list(sac_model.layers),
        batch_size=2,
        seq_len=8,
        device=x_sac.device,
        call_orig=lambda: sac_model(x_sac),
        extract_output_tensor=lambda out: out,
    )
    # Flags MUST be restored to True immediately after forward returns.
    assert all(layer.gradient_checkpointing for layer in sac_model.layers)

    (y_sac * dy).sum().backward()

    torch.testing.assert_close(y_sac, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_sac.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for name, p in sac_model.named_parameters():
        torch.testing.assert_close(p.grad, ref_grads[name], rtol=1e-5, atol=1e-5)

    # Verify exact recompute counts per tier:
    # Layer 0 (TIER_0): mixer=1, mlp=1, no scope
    assert sac_model.layers[0].mixer_calls == 1 and sac_model.layers[0].mlp_calls == 1
    assert sac_model.layers[0].mlp_scopes == [(False, False)]
    # Layer 1 (TIER_1): mixer=1, mlp=1, no scope
    assert sac_model.layers[1].mixer_calls == 1 and sac_model.layers[1].mlp_calls == 1
    assert sac_model.layers[1].mlp_scopes == [(False, False)]
    # Layer 2 (TIER_2): mixer=1 (UNCHECKPOINTED!), mlp=2 (CHECKPOINTED with RecomputeScope pass1 + pass2!)
    assert sac_model.layers[2].mixer_calls == 1 and sac_model.layers[2].mlp_calls == 2
    assert sac_model.layers[2].mlp_scopes == [(True, False), (True, True)]
    # Layer 3 (TIER_F): mixer=2, mlp=2, both inside RecomputeScope!
    assert sac_model.layers[3].mixer_calls == 2 and sac_model.layers[3].mlp_calls == 2
    assert sac_model.layers[3].mlp_scopes == [(True, False), (True, True)]


def test_two_step_calibration_with_grad_accum_variable_seqlen_and_emergency_brake(monkeypatch):
    torch.manual_seed(31)
    model = _ToyBackbone(4, 16, use_reentrant=True)

    # Fake allocator that increments allocated memory during backward recompute.
    state = {"alloc": 40 * GIB, "peak": 40 * GIB, "res": 44 * GIB, "total": 140 * GIB}

    def _alloc():
        return state["alloc"]

    def _peak():
        return state["peak"]

    def _res():
        return state["res"]

    def _reset():
        state["peak"] = state["alloc"]

    reader = MemoryReader(
        allocated=_alloc,
        peak=_peak,
        reserved_peak=_res,
        reset_peak=_reset,
        non_torch=lambda: 2 * GIB,
        total_bytes=lambda: state["total"],
    )

    # Bump fake allocator inside the layer body (keeping GradientCheckpointingLayer's wrapper intact!).
    def _on_fwd():
        if torch._C._current_graph_task_id() != -1:
            state["alloc"] += 200 * MIB
            state["peak"] = max(state["peak"], state["alloc"])

    for layer in model.layers:
        layer.on_forward = _on_fwd

    sync_flag = [False]
    monkeypatch.setattr("halo.models.tape_sac._should_sync_gradients", lambda: sync_flag[0])

    ctrl = TapeSACController(reader=reader, allow_cpu_for_test=True)

    def _step(seq_len: int, sync: bool):
        sync_flag[0] = sync
        x = torch.randn(1, seq_len, 16, requires_grad=True)
        out = ctrl.run_backbone_forward(
            model,
            list(model.layers),
            batch_size=1,
            seq_len=seq_len,
            device=x.device,
            call_orig=lambda: model(x),
            extract_output_tensor=lambda o: o,
        )
        out.sum().backward()

    # Step 1: 2 grad_accum micro-batches (sync=False then sync=True) -> stays Tier-F.
    _step(8, sync=False)
    assert ctrl._sync_steps_done == 0 and not ctrl.calibrated
    _step(8, sync=True)
    assert ctrl._sync_steps_done == 1 and not ctrl.calibrated

    # Step 2: calibration probe runs at Tier-F, queue_callback restores probe AFTER recomputes!
    state["alloc"] = 40 * GIB
    _step(8, sync=False)
    assert ctrl._calibrating and ctrl._sync_steps_done == 1
    _step(8, sync=True)
    assert not ctrl._calibrating and ctrl._sync_steps_done == 2
    assert ctrl._probe_recomp_by_kind[KIND_GDN] >= 200 * MIB

    # Step 3: calibration finalizes before layers run -> upgrades all 4 layers to Tier-0!
    state["alloc"] = 40 * GIB
    for layer in model.layers:
        layer.mixer_calls = 0
    _step(8, sync=True)
    assert ctrl.calibrated and ctrl.plan is not None
    assert all(t == TIER_0 for t in ctrl.plan.tiers)
    assert all(layer.mixer_calls == 1 for layer in model.layers)
    assert all(layer.gradient_checkpointing for layer in model.layers)

    # Step 4a: moderate sequence length spike (200x) -> partially steps down tiers while staying in budget!
    for layer in model.layers:
        layer.mixer_calls = 0
    _step(1600, sync=True)
    assert any(layer.mixer_calls == 2 for layer in model.layers)

    # Step 4b: huge sudden sequence length spike (1000x longer) -> dynamically steps down ALL layers to Tier-F!
    for layer in model.layers:
        layer.mixer_calls = 0
    _step(8000, sync=True)
    assert all(layer.mixer_calls == 2 for layer in model.layers)

    # Step 5: single-GPU emergency brake (>86% live alloc mid-forward) flips remaining layers to Tier-F!
    state["alloc"] = int(0.90 * state["total"])
    for layer in model.layers:
        layer.mixer_calls = 0
    _step(8, sync=True)
    # Layer 0 runs Tier-0, trips brake on exit -> layers 1, 2, 3 immediately run Tier-F (2 calls each)!
    assert model.layers[0].mixer_calls == 1
    assert all(model.layers[i].mixer_calls == 2 for i in (1, 2, 3))
    assert all(layer.gradient_checkpointing for layer in model.layers)


def test_tape_sac_opt_out_guards(monkeypatch):
    # 1. HALO_TAPE_SAC=0 disables immediately.
    monkeypatch.setenv("HALO_TAPE_SAC", "0")
    assert TapeSACController(allow_cpu_for_test=True).disabled
    monkeypatch.delenv("HALO_TAPE_SAC", raising=False)

    # 2. Explicit every_n_layers > 1 (non-uniform initial GC flags) -> stands down.
    m = _ToyBackbone(4, 8, use_reentrant=True)
    m.layers[1].gradient_checkpointing = False
    ctrl = TapeSACController(allow_cpu_for_test=True)
    x = torch.randn(1, 4, 8, requires_grad=True)
    ctrl.run_backbone_forward(
        m,
        list(m.layers),
        batch_size=1,
        seq_len=4,
        device=x.device,
        call_orig=lambda: m(x),
        extract_output_tensor=lambda o: o,
    )
    assert ctrl.disabled

    # 3. Pipeline parallelism (len(layers) != num_hidden_layers) -> stands down.
    m_pp = _ToyBackbone(4, 8, use_reentrant=True)
    m_pp.config.num_hidden_layers = 8
    ctrl_pp = TapeSACController(allow_cpu_for_test=True)
    ctrl_pp.run_backbone_forward(
        m_pp,
        list(m_pp.layers),
        batch_size=1,
        seq_len=4,
        device=x.device,
        call_orig=lambda: m_pp(x),
        extract_output_tensor=lambda o: o,
    )
    assert ctrl_pp.disabled

    # 4. Halo's StepMemoryProbe already attached ('measuring' wrapper) -> stands down.
    m_probe = _ToyBackbone(2, 8, use_reentrant=True)
    orig_ckpt = m_probe.layers[0]._gradient_checkpointing_func

    def measuring(fn, *a, **kw):
        return orig_ckpt(fn, *a, **kw)

    m_probe.layers[0]._gradient_checkpointing_func = measuring
    ctrl_probe = TapeSACController(allow_cpu_for_test=True)
    ctrl_probe.run_backbone_forward(
        m_probe,
        list(m_probe.layers),
        batch_size=1,
        seq_len=4,
        device=x.device,
        call_orig=lambda: m_probe(x),
        extract_output_tensor=lambda o: o,
    )
    assert ctrl_probe.disabled


def test_is_active_all_tier_0_tracks_active_controller_and_plain_uncheckpointed_layers():
    m = _ToyBackbone(3, 8, use_reentrant=False)
    layers = list(m.layers)
    # With no active TapeSAC controller, reflects whether all layers are uncheckpointed.
    assert not is_active_all_tier_0(layers)
    for layer in layers:
        layer.gradient_checkpointing = False
    assert is_active_all_tier_0(layers)

    # Inside an active TapeSAC controller, reflects exact assigned tier specs.
    for layer in layers:
        layer.gradient_checkpointing = True
    ctrl = TapeSACController(allow_cpu_for_test=True)
    ctrl._checked_eligibility = True
    ctrl.calibrated = True
    ctrl._is_ep = False
    ctrl._layer_kinds = (KIND_GDN,) * 3
    ctrl._allow_tier_2 = (True,) * 3
    ctrl.snapshot = CalibrationSnapshot(
        peak=10 * GIB,
        head_phase_peak=10 * GIB,
        backward_peak=10 * GIB,
        reserved_peak=10 * GIB,
        non_torch_bytes=0,
        total_device_bytes=140 * GIB,
        layer_input_bytes=0,
        recompute_bytes_by_kind={KIND_GDN: 100 * MIB},
        cal_tokens=8,
    )
    observed: list[bool] = []
    for tiers in ((TIER_0, TIER_0, TIER_0), (TIER_0, TIER_1, TIER_0)):
        ctrl.plan = types.SimpleNamespace(
            tiers=tiers,
            save_gdn_h=(True, True, True),
            predicted_peak=11 * GIB,
            budget_alloc=100 * GIB,
            extra_bytes=1 * GIB,
        )
        x = torch.randn(1, 8, 8, requires_grad=True)

        def _call():
            observed.append(is_active_all_tier_0(layers))
            return m(x)

        ctrl.run_backbone_forward(
            m,
            layers,
            batch_size=1,
            seq_len=8,
            device=x.device,
            call_orig=_call,
            extract_output_tensor=lambda o: o,
        )
    assert observed == [True, False]


def test_gdn_offload_knapsack_assignment_host_cap_and_pool_roundtrip(monkeypatch):
    # 1. Host cap calculation enforces 25% / local_world_size and 32 GiB hard ceiling + env opt-out.
    assert compute_host_offload_cap_bytes(mem_available_bytes=256 * GIB, local_world_size=8) == 8 * GIB
    assert compute_host_offload_cap_bytes(mem_available_bytes=2048 * GIB, local_world_size=1) == 32 * GIB
    monkeypatch.setenv("HALO_TAPESAC_OFFLOAD", "0")
    assert compute_host_offload_cap_bytes(mem_available_bytes=256 * GIB, local_world_size=1) == 0
    monkeypatch.delenv("HALO_TAPESAC_OFFLOAD", raising=False)

    # 2. Tight EP8 VRAM: GDN layers land at TIER_2/TIER_1 with save_h=False in HBM; host_offload_cap upgrades them
    # to save_gdn_h=True, offload_gdn_h=True while staying strictly within budget_alloc (2-slot GPU ring included!).
    kinds = [KIND_GDN, KIND_GDN, KIND_GDN, KIND_FULL_ATTN] * 4  # 12 GDN + 4 FullAttn
    h_bytes = [256 * MIB if k == KIND_GDN else 0 for k in kinds]
    snap_no_offload = CalibrationSnapshot(
        peak=98 * GIB,
        head_phase_peak=98 * GIB,
        backward_peak=98 * GIB,
        reserved_peak=100 * GIB,
        non_torch_bytes=2 * GIB,
        total_device_bytes=140 * GIB,
        layer_input_bytes=16 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 1200 * MIB, KIND_FULL_ATTN: 900 * MIB},
        cal_tokens=8192,
        host_offload_cap_bytes=0,
    )
    plan_no = solve_tape_sac_policy(snap_no_offload, kinds, h_bytes, is_ep=True)
    assert not any(plan_no.offload_gdn_h)
    unckpt_gdn_without_h = [
        i for i, k in enumerate(kinds) if k == KIND_GDN and plan_no.tiers[i] != TIER_F and not plan_no.save_gdn_h[i]
    ]
    assert len(unckpt_gdn_without_h) > 0

    snap_with_offload = CalibrationSnapshot(
        peak=snap_no_offload.peak,
        head_phase_peak=snap_no_offload.head_phase_peak,
        backward_peak=snap_no_offload.backward_peak,
        reserved_peak=snap_no_offload.reserved_peak,
        non_torch_bytes=snap_no_offload.non_torch_bytes,
        total_device_bytes=snap_no_offload.total_device_bytes,
        layer_input_bytes=snap_no_offload.layer_input_bytes,
        recompute_bytes_by_kind=snap_no_offload.recompute_bytes_by_kind,
        cal_tokens=snap_no_offload.cal_tokens,
        host_offload_cap_bytes=16 * GIB,
    )
    plan_yes = solve_tape_sac_policy(snap_with_offload, kinds, h_bytes, is_ep=True)
    assert plan_yes.predicted_peak <= plan_yes.budget_alloc
    assert sum(plan_yes.offload_gdn_h) > 0
    for i in unckpt_gdn_without_h:
        assert plan_yes.save_gdn_h[i]

    # Env opt-out disables offload even when host_offload_cap_bytes > 0.
    monkeypatch.setenv("HALO_TAPESAC_OFFLOAD", "0")
    plan_optout = solve_tape_sac_policy(snap_with_offload, kinds, h_bytes, is_ep=True)
    assert not any(plan_optout.offload_gdn_h)
    monkeypatch.delenv("HALO_TAPESAC_OFFLOAD", raising=False)

    # 3. _PinnedGdnOffloadPool exact multi-layer pack -> prefetch_last -> reverse unpack roundtrip + DPO busy guard.
    pool = _PinnedGdnOffloadPool(max_host_bytes=4 * MIB, allow_cpu_for_test=True)
    assert pool.begin_step(4 * 4096, torch.device("cpu"))
    originals = {idx: torch.randn((2, 4, 8, 8), dtype=torch.bfloat16) for idx in (0, 1, 2, 4)}
    handles = {}
    for idx, tensor in originals.items():
        h = pool.pack_gdn_h(idx, tensor)
        assert h is not None
        handles[idx] = h

    # Overlapping second forward while handles live MUST refuse cleanly (DPO multi-forward safety!).
    assert not pool.begin_step(4 * 4096, torch.device("cpu"))
    assert pool.pack_gdn_h(99, originals[0]) is None

    # Prefetch last layer (layer 4) and unpack strictly in reverse order (4 -> 2 -> 1 -> 0).
    pool.prefetch_last()
    assert handles[4].prefetched is True
    for idx in (4, 2, 1, 0):
        recovered, release = pool.unpack_gdn_h(handles[idx])
        torch.testing.assert_close(recovered, originals[idx], atol=0.0, rtol=0.0)
        release()
    assert len(pool._step_handles) == 0
    # Next step succeeds cleanly after backward drained all handles!
    assert pool.begin_step(4 * 4096, torch.device("cpu"))


def test_step2_external_peak_reset_and_ep8_additive_budget_uncheckpoint_layers(monkeypatch):
    # 1. Exact live 8xH200 EP8 telemetry (139.8 GiB total, 72.01 GiB bwd peak, 83.05 GiB reserved, 2.62 GiB non-torch):
    # additive fragmentation budget leaves ~103.8 GiB alloc ceiling (+28.3 GiB extra) -> uncheckpoints >=38/40 layers!
    kinds_40 = [KIND_GDN if (i + 1) % 4 != 0 else KIND_FULL_ATTN for i in range(40)]
    h_bytes_40 = [64 * MIB if k == KIND_GDN else 0 for k in kinds_40]
    snap_live_ep8 = CalibrationSnapshot(
        peak=int(72.01 * GIB),
        head_phase_peak=int(67.32 * GIB),
        backward_peak=int(72.01 * GIB),
        reserved_peak=int(83.05 * GIB),
        non_torch_bytes=int(2.62 * GIB),
        total_device_bytes=int(139.8 * GIB),
        layer_input_bytes=16 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 480 * MIB, KIND_FULL_ATTN: 380 * MIB},
        cal_tokens=4096,
    )
    budget = compute_budget_alloc_bytes(snap_live_ep8, is_ep=True)
    assert 102 * GIB <= budget <= 106 * GIB
    plan = solve_tape_sac_policy(snap_live_ep8, kinds_40, h_bytes_40, is_ep=True)
    assert plan.predicted_peak <= plan.budget_alloc
    assert sum(t != TIER_F for t in plan.tiers) >= 38
    assert sum(plan.save_gdn_h) > 0

    # 2. Simulate EfficiencyMetricsCallback calling reset_peak_memory_stats() AFTER Step 2 backward BEFORE Step 3:
    # _finalize_calibration must preserve Step 2's recorded bwd_peak and reserved_peak rather than dropping to resting!
    torch.manual_seed(41)
    model = _ToyBackbone(4, 16, use_reentrant=True)
    state = {"alloc": 55 * GIB, "peak": 55 * GIB, "res": 83 * GIB, "total": int(139.8 * GIB)}

    reader = MemoryReader(
        allocated=lambda: state["alloc"],
        peak=lambda: state["peak"],
        reserved_peak=lambda: state["res"],
        reset_peak=lambda: state.__setitem__("peak", state["alloc"]),
        non_torch=lambda: int(2.62 * GIB),
        total_bytes=lambda: state["total"],
    )

    def _on_fwd():
        if torch._C._current_graph_task_id() != -1:
            state["alloc"] += 400 * MIB
            state["peak"] = max(state["peak"], int(72.01 * GIB))
            state["res"] = max(state["res"], int(83.05 * GIB))

    for layer in model.layers:
        layer.on_forward = _on_fwd

    monkeypatch.setattr("halo.models.tape_sac._should_sync_gradients", lambda: True)
    ctrl = TapeSACController(reader=reader, allow_cpu_for_test=True)

    def _run_step():
        x = torch.randn(1, 8, 16, requires_grad=True)
        out = ctrl.run_backbone_forward(
            model,
            list(model.layers),
            batch_size=1,
            seq_len=8,
            device=x.device,
            call_orig=lambda: model(x),
            extract_output_tensor=lambda o: o,
        )
        out.sum().backward()

    # Step 1 (warmup) + Step 2 (calibration probe).
    _run_step()
    state["alloc"] = 55 * GIB
    _run_step()
    assert ctrl._sync_steps_done == 2
    assert ctrl._probe_bwd_peak >= int(72.01 * GIB)
    assert ctrl._probe_reserved_peak >= int(83.05 * GIB)

    # External callback resets peak stats to resting memory BEFORE Step 3 enters _finalize_calibration!
    state["alloc"] = int(55.73 * GIB)
    state["peak"] = int(55.73 * GIB)
    state["res"] = int(56.0 * GIB)
    for layer in model.layers:
        layer.mixer_calls = 0
    _run_step()

    assert ctrl.calibrated and ctrl.snapshot is not None and ctrl.plan is not None
    assert ctrl.snapshot.peak >= int(72.01 * GIB)
    assert ctrl.snapshot.reserved_peak >= int(83.05 * GIB)
    assert all(t == TIER_0 for t in ctrl.plan.tiers)
    assert all(layer.mixer_calls == 1 for layer in model.layers)


def test_offload_pool_survives_output_gc_missing_prefetch_and_discarded_forward():
    # 1. Exact compacted-CE scenario: output_tensor is GC'd BEFORE backward enters, yet handles stay alive on autograd
    # ctx and unpack_gdn_h succeeds cleanly BOTH with prefetch AND without prefetch (never raising AssertionError!).
    pool = _PinnedGdnOffloadPool(max_host_bytes=4 * MIB, allow_cpu_for_test=True)
    assert pool.begin_step(4 * 4096, torch.device("cpu"))
    originals = {idx: torch.randn((2, 4, 8, 8), dtype=torch.bfloat16) for idx in (0, 1, 2)}
    handles = {idx: pool.pack_gdn_h(idx, t) for idx, t in originals.items()}
    assert all(h is not None for h in handles.values())

    x = torch.randn(4, 4, requires_grad=True)
    output_tensor = x * 2.0
    pool.attach_output_guard(output_tensor)
    # Compacted CE drops the backbone's output_tensor wrapper while keeping only downstream loss alive.
    loss = output_tensor.sum()
    del output_tensor
    gc.collect()
    assert len(pool._step_handles) == 3

    # Unpack WITHOUT calling prefetch_last() first -> must lazily H2D-copy and recover bit-identically!
    for idx in (2, 1, 0):
        recovered, release = pool.unpack_gdn_h(handles[idx])
        torch.testing.assert_close(recovered, originals[idx], atol=0.0, rtol=0.0)
        release()
    assert len(pool._step_handles) == 0
    del loss

    # 2. Even if clear_step() was called externally before unpack_gdn_h (missing from _step_handles), unpack_gdn_h
    # MUST still recover via direct handle prefetch / fallback copy without AssertionError!
    assert pool.begin_step(4 * 4096, torch.device("cpu"))
    h_orphan = pool.pack_gdn_h(5, originals[0])
    assert h_orphan is not None
    pool.clear_step()
    recovered_orphan, release_orphan = pool.unpack_gdn_h(h_orphan)
    torch.testing.assert_close(recovered_orphan, originals[0], atol=0.0, rtol=0.0)
    release_orphan()

    # 3. Discarded forward (loss dropped without calling backward): WeakValueDictionary releases handles on GC so the
    # next forward's begin_step() succeeds with zero leak!
    assert pool.begin_step(4 * 4096, torch.device("cpu"))
    discarded = pool.pack_gdn_h(7, originals[1])
    assert discarded is not None and len(pool._step_handles) == 1
    assert not pool.begin_step(4 * 4096, torch.device("cpu"))
    del discarded
    gc.collect()
    assert len(pool._step_handles) == 0
    assert pool.begin_step(4 * 4096, torch.device("cpu"))


def test_tape_sac_prefers_gpu_resident_gdn_h_when_hbm_fits_and_offloads_only_when_tight():
    kinds_40 = [KIND_GDN if (i + 1) % 4 != 0 else KIND_FULL_ATTN for i in range(40)]
    h_bytes_4k = [64 * MIB if k == KIND_GDN else 0 for k in kinds_40]

    # 1. Live 8xH200 4096x1 telemetry WITH 32 GiB host_offload_cap_bytes available:
    # all 40 layers + all 30 GDN h states fit comfortably inside 103.7 GiB budget -> MUST pick offload_h=0!
    snap_4k = CalibrationSnapshot(
        peak=int(72.02 * GIB),
        head_phase_peak=int(67.3 * GIB),
        backward_peak=int(72.02 * GIB),
        reserved_peak=int(83.15 * GIB),
        non_torch_bytes=int(2.59 * GIB),
        total_device_bytes=int(139.8 * GIB),
        layer_input_bytes=16 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 450 * MIB, KIND_FULL_ATTN: 360 * MIB},
        cal_tokens=4096,
        host_offload_cap_bytes=32 * GIB,
    )
    plan_4k = solve_tape_sac_policy(snap_4k, kinds_40, h_bytes_4k, is_ep=True)
    assert all(t == TIER_0 for t in plan_4k.tiers)
    assert sum(plan_4k.save_gdn_h) == 30
    assert sum(plan_4k.offload_gdn_h) == 0
    assert plan_4k.predicted_peak <= plan_4k.budget_alloc

    # 2. Tight 16k regime where 30x256 MiB GDN h does NOT fit in GPU HBM alongside layer activations:
    # MUST activate PCIe offload strictly to recover save_gdn_h without exceeding budget!
    h_bytes_16k = [256 * MIB if k == KIND_GDN else 0 for k in kinds_40]
    snap_16k_no = CalibrationSnapshot(
        peak=int(84.0 * GIB),
        head_phase_peak=int(82.0 * GIB),
        backward_peak=int(84.0 * GIB),
        reserved_peak=int(93.0 * GIB),
        non_torch_bytes=int(2.6 * GIB),
        total_device_bytes=int(139.8 * GIB),
        layer_input_bytes=64 * MIB,
        recompute_bytes_by_kind={KIND_GDN: 960 * MIB, KIND_FULL_ATTN: 800 * MIB},
        cal_tokens=16384,
        host_offload_cap_bytes=0,
    )
    snap_16k_yes = CalibrationSnapshot(
        peak=snap_16k_no.peak,
        head_phase_peak=snap_16k_no.head_phase_peak,
        backward_peak=snap_16k_no.backward_peak,
        reserved_peak=snap_16k_no.reserved_peak,
        non_torch_bytes=snap_16k_no.non_torch_bytes,
        total_device_bytes=snap_16k_no.total_device_bytes,
        layer_input_bytes=snap_16k_no.layer_input_bytes,
        recompute_bytes_by_kind=snap_16k_no.recompute_bytes_by_kind,
        cal_tokens=snap_16k_no.cal_tokens,
        host_offload_cap_bytes=32 * GIB,
    )
    plan_16k_no = solve_tape_sac_policy(snap_16k_no, kinds_40, h_bytes_16k, is_ep=True)
    plan_16k_yes = solve_tape_sac_policy(snap_16k_yes, kinds_40, h_bytes_16k, is_ep=True)
    assert plan_16k_yes.predicted_peak <= plan_16k_yes.budget_alloc
    assert sum(plan_16k_yes.offload_gdn_h) > 0
    assert sum(plan_16k_yes.save_gdn_h) > sum(plan_16k_no.save_gdn_h)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
