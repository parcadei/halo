#!/usr/bin/env python
"""CPU parity, budget solver, consensus, safety-brake, and multi-tier autograd tests for TapeSAC
(:mod:`halo.models.tape_sac`)."""

from __future__ import annotations

import functools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels import fused_lora
from halo.kernels.checkpoint_regions import active_tape_sac_region
from halo.kernels.fused_lora import (
    _apply_dropout_group_fwd,
    _replay_masked_dropout_group,
    fused_lora_linear,
    try_fused_packed_lora_linear,
)
from halo.kernels.muse_ops import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_and_norm,
    fused_qk_norm_scale_rope,
    fused_rms_norm_sigmoid_mul,
    fused_sigmoid_mul,
    input_scaled_rms_norm_residual_gate,
    rms_norm_residual_gate_and_centered_norm,
)
from halo.models import tape_sac
from halo.models.gradient_checkpointing import (
    active_recompute_scope,
    install_recompute_scopes,
)
from halo.models.tape_sac import (
    CalibrationReading,
    LayerTier,
    MemoryReader,
    TapeSACController,
    TapeSACRegion,
    active_calibration_probe,
    active_tape_sac_controller,
    can_checkpoint_subblock,
    configure_tape_sac_rank_max,
    layer_tape_sac_tier,
    rescale_reading_for_step,
    resolve_tape_sac_plan,
    tape_sac_budget_bytes,
    world_reduce_calibration,
)

GIB = 1024**3
MIB = 1024**2


def _packed_silu_glu(gate_up: torch.Tensor) -> torch.Tensor:
    g, u = gate_up.chunk(2, dim=-1)
    return (F.silu(g.float()) * u.float()).to(gate_up.dtype)


class _MockLoraLinear(nn.Module):
    """Minimal PEFT ``LoraLinear`` stand-in for CPU multi-tier gradient parity tests."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        scaling: float = 2.0,
        dropout_p: float = 0.0,
        dtype: torch.dtype = torch.float32,
        bias: bool = False,
        adapter: str = "default",
    ) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        a = nn.Linear(in_features, rank, bias=False, dtype=dtype)
        b = nn.Linear(rank, out_features, bias=False, dtype=dtype)
        nn.init.normal_(a.weight, std=0.05)
        nn.init.normal_(b.weight, std=0.05)
        self.lora_A = nn.ModuleDict({adapter: a})
        self.lora_B = nn.ModuleDict({adapter: b})
        self.lora_dropout = nn.ModuleDict({adapter: nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()})
        self.scaling = {adapter: scaling}
        self.active_adapters = [adapter]
        self.merged = False
        self.merged_adapters: list[str] = []
        self.disable_adapters = False
        self.lora_variant: dict = {}
        self.lora_magnitude_vector = nn.ModuleDict()
        self.fan_in_fan_out = False

    def get_base_layer(self) -> nn.Module:
        return self.base_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        for adapter in self.active_adapters:
            a = self.lora_A[adapter]
            b = self.lora_B[adapter]
            drop = self.lora_dropout[adapter]
            out = out + b(a(drop(x))) * self.scaling[adapter]
        return out


def _make_lora_linear(
    in_features: int,
    out_features: int,
    *,
    rank: int,
    dropout_p: float,
    dtype: torch.dtype,
    bias: bool = False,
) -> nn.Module:
    return _MockLoraLinear(in_features, out_features, rank=rank, dropout_p=dropout_p, dtype=dtype, bias=bias)


def _make_glimmer_reading(
    *,
    seq_scale: float = 1.0,
    peak_gib: float = 61.87,
    reserved_gib: float = 64.76,
    non_torch_gib: float = 3.0,
    total_gib: float = 141.0,
    base_alloc_gib: float = 59.0,
) -> CalibrationReading:
    """Realistic H200 141 GiB 30B dense LoRA calibration profile (``seq_scale=1.0`` matches 4096x1)."""
    return CalibrationReading(
        peak=int(peak_gib * GIB),
        head_phase_peak=int(peak_gib * GIB),
        backward_peak=int(peak_gib * GIB),
        layer_t0_bytes=int(1134.5 * MIB * seq_scale),
        layer_t1_bytes=int(627.2 * MIB * seq_scale),  # 1134.5 - 0.95 * 534.0
        layer_t2_bytes=int(230.0 * MIB * seq_scale),
        layer_input_bytes=int(52.0 * MIB * seq_scale),
        reserved_peak=int(reserved_gib * GIB),
        non_torch_bytes=int(non_torch_gib * GIB),
        base_alloc_bytes=int(base_alloc_gib * GIB),
        cal_tokens=int(4096 * seq_scale),
        total_device_bytes=int(total_gib * GIB),
    )


# --- 1. Pareto 4-Tier Budget Solver Tests ----------------------------------------------------------------------------


def test_pareto_plan_1k_promotes_all_layers_to_tier0():
    reading = _make_glimmer_reading(seq_scale=0.25, peak_gib=60.5, reserved_gib=63.0)
    plan = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    assert plan.counts == (52, 0, 0, 0)
    assert all(t == LayerTier.TIER_0 for t in plan.tiers)
    assert plan.predicted_peak_bytes <= plan.budget_bytes


def test_pareto_plan_4k_glimmer_promotes_all_52_layers_to_tier0_on_h200():
    """Exact live H200 139.8 GiB calibration profile promotes all 52/52 layers to Tier-0 with >22 GiB headroom."""
    reading = _make_glimmer_reading(
        seq_scale=1.0,
        peak_gib=61.73,
        reserved_gib=63.89,
        non_torch_gib=0.73,
        total_gib=139.8,
    )
    plan = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    assert plan.counts == (52, 0, 0, 0)
    assert plan.predicted_peak_bytes <= plan.budget_bytes
    assert reading.total_device_bytes - plan.predicted_peak_bytes >= 22 * GIB


def test_pareto_plan_4k_glimmer_mixed_t0_t1_puts_tier0_on_later_layers():
    """Under tighter VRAM (128 GiB), TapeSAC puts 0 layers in Tier-F and assigns Tier-0 strictly to later layers."""
    reading = _make_glimmer_reading(seq_scale=1.0, total_gib=128.0)
    plan = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    n0, n1, n2, nf = plan.counts
    assert nf == 0
    assert n2 == 0
    assert n1 > 0 and n0 > 0
    assert n0 + n1 == 52
    assert plan.predicted_peak_bytes <= plan.budget_bytes
    # Later layers get Tier-0 so they free first in backward; earlier layers get Tier-1.
    assert plan.tiers[:n1] == (LayerTier.TIER_1,) * n1
    assert plan.tiers[n1:] == (LayerTier.TIER_0,) * n0


def test_pareto_plan_8k_and_16k_mix_tiers_with_tierf_on_earliest_layers():
    for seq_scale in (2.0, 4.0):
        reading = _make_glimmer_reading(seq_scale=seq_scale, peak_gib=62.5 + seq_scale, reserved_gib=65.5 + seq_scale)
        plan = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
        n0, n1, n2, nf = plan.counts
        assert n0 == 0
        assert nf > 0
        assert n1 > 0
        assert plan.predicted_peak_bytes <= plan.budget_bytes
        # Verify monotonic reverse-layer ordering: TIER_F (3) >= TIER_2 (2) >= TIER_1 (1) >= TIER_0 (0).
        for idx in range(len(plan.tiers) - 1):
            assert plan.tiers[idx] >= plan.tiers[idx + 1]


def test_pareto_plan_tight_spark_816b_b300_falls_back_100pct_tierf():
    """Muse-Spark-816B EP8 on B300 (260.9/268.6 GiB) MUST stay 100% Tier-F with +0 extra bytes."""
    reading = CalibrationReading(
        peak=int(260.9 * GIB),
        head_phase_peak=int(260.9 * GIB),
        backward_peak=int(260.9 * GIB),
        layer_t0_bytes=int(1800 * MIB),
        layer_t1_bytes=int(1100 * MIB),
        layer_t2_bytes=int(260 * MIB),
        layer_input_bytes=int(64 * MIB),
        reserved_peak=int(263.5 * GIB),
        non_torch_bytes=int(4.0 * GIB),
        base_alloc_bytes=int(256.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(268.6 * GIB),
    )
    plan = resolve_tape_sac_plan(reading, num_layers=64, is_ep=True)
    assert plan.counts == (0, 0, 0, 64)
    assert plan.extra_bytes == 0
    assert all(t == LayerTier.TIER_F for t in plan.tiers)


def test_pareto_plan_wide_moe_prefers_tier2_first_on_convex_hull():
    """When Attention Tier-2 has strictly higher work_saved/byte than full Tier-1 (wide MoE), Tier-2 wins first."""
    reading = CalibrationReading(
        peak=int(100.0 * GIB),
        head_phase_peak=int(100.0 * GIB),
        backward_peak=int(100.0 * GIB),
        layer_t0_bytes=int(2400 * MIB),
        layer_t1_bytes=int(2000 * MIB),  # huge MoE MLP saved bytes -> delta_t1 = 1950 MiB
        layer_t2_bytes=int(250 * MIB),  # tiny Attention saved bytes -> delta_t2 = 200 MiB (9.75x smaller!)
        layer_input_bytes=int(50 * MIB),
        reserved_peak=int(102.0 * GIB),
        non_torch_bytes=int(4.0 * GIB),
        base_alloc_bytes=int(96.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(180.0 * GIB),  # 0.72 * 180 = 129.6 GiB -> ~22 GiB extra budget
    )
    plan = resolve_tape_sac_plan(reading, num_layers=40, is_ep=True)
    n0, n1, n2, nf = plan.counts
    assert nf == 0
    assert n2 > 0
    assert plan.predicted_peak_bytes <= plan.budget_bytes


def test_budget_enforces_min_12gib_headroom_floor_on_small_gpu():
    """On a 24 GiB GPU, 12 GiB headroom floor (12 GiB cap) is stricter than 0.85 * 24 GiB (20.4 GiB)."""
    reading = CalibrationReading(
        peak=int(10.0 * GIB),
        head_phase_peak=int(10.0 * GIB),
        backward_peak=int(10.0 * GIB),
        layer_t0_bytes=int(500 * MIB),
        layer_t1_bytes=int(300 * MIB),
        layer_t2_bytes=int(150 * MIB),
        layer_input_bytes=int(32 * MIB),
        reserved_peak=int(10.0 * GIB),
        non_torch_bytes=int(1.0 * GIB),
        base_alloc_bytes=int(9.0 * GIB),
        cal_tokens=2048,
        total_device_bytes=int(24.0 * GIB),
    )
    budget = tape_sac_budget_bytes(reading, is_ep=False)
    # device_share = (24 - 12) - 1 = 11 GiB, minus 1% dense frag margin.
    expected = int(11.0 * GIB) - int(int(11.0 * GIB) * tape_sac.DENSE_FRAG_MARGIN_FRACTION)
    assert budget == expected


# --- 2. Dynamic Micro-Batch Rescaling & Multi-Rank Consensus ---------------------------------------------------------


def test_dynamic_rescaling_steps_down_on_4k_to_16k_seqlen_growth():
    cal = _make_glimmer_reading(seq_scale=1.0)
    plan_4k = resolve_tape_sac_plan(cal, num_layers=52, is_ep=False)
    assert plan_4k.counts[3] == 0  # 0 Tier-F at 4k

    eff_16k = rescale_reading_for_step(cal, cur_tokens=16384, cur_base_alloc=cal.base_alloc_bytes)
    plan_16k = resolve_tape_sac_plan(eff_16k, num_layers=52, is_ep=False)
    assert plan_16k.counts[0] == 0
    assert plan_16k.counts[3] > 0  # automatically stepped down to include Tier-F
    assert plan_16k.predicted_peak_bytes <= plan_16k.budget_bytes


def test_dynamic_rescaling_handles_delayed_optimizer_state_allocation():
    cal = _make_glimmer_reading(seq_scale=1.0)
    plan_before = resolve_tape_sac_plan(cal, num_layers=52, is_ep=False)
    assert plan_before.counts[3] == 0

    # Simulate grad_accum > 1 where AdamW moments allocate +58 GiB on Optimizer Step 2.
    eff_after = rescale_reading_for_step(cal, cur_tokens=4096, cur_base_alloc=cal.base_alloc_bytes + int(58 * GIB))
    plan_after = resolve_tape_sac_plan(eff_after, num_layers=52, is_ep=False)
    assert plan_after.counts == (0, 0, 0, 52)
    assert plan_after.extra_bytes == 0


def test_world_reduce_calibration_takes_conservative_extrema():
    r0 = _make_glimmer_reading(peak_gib=58.0, reserved_gib=60.0, non_torch_gib=2.0, total_gib=141.0)
    r1 = _make_glimmer_reading(peak_gib=64.0, reserved_gib=70.0, non_torch_gib=4.0, total_gib=140.0)
    r0 = CalibrationReading(
        **{**r0.__dict__, "layer_offload_bytes": int(0.3 * GIB), "host_offload_budget_bytes": int(96 * GIB)}
    )
    r1 = CalibrationReading(
        **{**r1.__dict__, "layer_offload_bytes": int(0.4 * GIB), "host_offload_budget_bytes": int(64 * GIB)}
    )

    def _fake_rank_max(values: list[int], group=None) -> list[int]:
        # Simulate MAX across r0 (already in values) and r1.
        r1_ratio = -(-r1.reserved_peak * tape_sac.RESERVED_RATIO_SCALE // max(r1.peak, 1))
        r1_vec = [
            r1.peak,
            r1.head_phase_peak,
            r1.backward_peak,
            r1.layer_t0_bytes,
            r1.layer_t1_bytes,
            r1.layer_t2_bytes,
            -r1.layer_input_bytes,
            r1_ratio,
            r1.non_torch_bytes,
            r1.base_alloc_bytes,
            r1.cal_tokens,
            -r1.total_device_bytes,
            r1.layer_offload_bytes,
            -r1.host_offload_budget_bytes,
        ]
        return [max(a, b) for a, b in zip(values, r1_vec, strict=True)]

    reduced = world_reduce_calibration(r0, _fake_rank_max)
    assert reduced.peak == r1.peak
    assert reduced.non_torch_bytes == r1.non_torch_bytes
    assert reduced.total_device_bytes == r1.total_device_bytes
    assert reduced.reserved_peak >= r1.reserved_peak
    assert reduced.layer_offload_bytes == r1.layer_offload_bytes
    assert reduced.host_offload_budget_bytes == r1.host_offload_budget_bytes


# --- 3. TapeSACRegion Mechanics: Chained, Paired Refcount, Views, Anti-ABA -------------------------------------------


def test_tape_sac_region_paired_recipe_runs_once_and_supports_retain_graph():
    torch.manual_seed(0)
    res = torch.randn(2, 8, 32, requires_grad=True)
    o_out = torch.randn(2, 8, 32, requires_grad=True)
    w1 = nn.Parameter(torch.randn(32) * 0.1)
    w2 = nn.Parameter(torch.randn(32) * 0.1)

    calls = 0

    class _Consumer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(a, b)
            return a * 1.25 + b * 0.75

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            a, b = ctx.saved_tensors
            return grad_out * 1.25 + b * 0.0, grad_out * 0.75 + a * 0.0

    # Reference without TapeSACRegion.
    mid_ref, ffn_ref = centered_rms_norm_residual_add_and_norm(res, o_out, w1, 1e-6, w2, 1e-6)
    loss_ref = _Consumer.apply(mid_ref, ffn_ref).sum()
    g_ref = torch.autograd.grad(loss_ref, (res, o_out, w1, w2))

    # Active TapeSACRegion: wrap paired recipe and count materializations.
    with TapeSACRegion(dry_run=False) as region:
        region.mark_kept(res)
        mid, ffn = centered_rms_norm_residual_add_and_norm(res, o_out, w1, 1e-6, w2, 1e-6)
        # Spy on the registered paired recipe's _fn.
        mid_key = tape_sac._tensor_storage_key(mid)
        recipe = region._registry[mid_key][0]
        assert recipe is not None
        orig_fn = recipe._fn

        def _counting_fn():
            nonlocal calls
            calls += 1
            return orig_fn()

        recipe._fn = _counting_fn
        out = _Consumer.apply(mid, ffn)
        assert region.evictable_bytes == mid.untyped_storage().nbytes() + ffn.untyped_storage().nbytes()

    assert recipe._expected_uses == 3  # mid saved by norm + mid saved by Consumer + ffn saved by Consumer
    g1 = torch.autograd.grad(out.sum(), (res, o_out, w1, w2), retain_graph=True)
    assert calls == 1
    assert recipe._cache is None  # cache freed immediately after final consumer unpacked
    for got, exp in zip(g1, g_ref, strict=True):
        torch.testing.assert_close(got, exp, atol=1e-6, rtol=1e-6)

    # Second backward under retain_graph=True cleanly re-materializes once more.
    g2 = torch.autograd.grad(out.sum(), (res, o_out, w1, w2))
    assert calls == 2
    assert recipe._cache is None
    for got, exp in zip(g2, g_ref, strict=True):
        torch.testing.assert_close(got, exp, atol=1e-6, rtol=1e-6)


def test_tape_sac_region_evicts_transposed_and_reshaped_views_and_prevents_aba():
    """Matches FlashAttention's ``q_out.transpose(1, 2).reshape(-1, H, D)`` view and pins storage to prevent ABA."""
    torch.manual_seed(1)
    q_bshd = torch.randn(2, 6, 4, 16, requires_grad=True)
    k_bshd = torch.randn(2, 6, 2, 16, requires_grad=True)
    cos = torch.randn(1, 6, 16)
    sin = torch.randn(1, 6, 16)

    class _FakeFA(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            q_flat = q.transpose(1, 2).reshape(-1, q.shape[1], q.shape[3])
            k_flat = k.transpose(1, 2).reshape(-1, k.shape[1], k.shape[3])
            ctx.save_for_backward(q_flat, k_flat)
            return q_flat.sum(dim=-1) + k_flat.sum(dim=-1).repeat_interleave(2, dim=-1)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            q_flat, k_flat = ctx.saved_tensors
            assert q_flat.is_contiguous() and k_flat.is_contiguous()
            dq = (grad_out.unsqueeze(-1) * (q_flat * 0.0 + 1.0)).reshape(2, 6, 4, 16).transpose(1, 2)
            dk = (
                (grad_out.reshape(12, 2, 2).sum(dim=-1).unsqueeze(-1) * (k_flat * 0.0 + 1.0))
                .reshape(2, 6, 2, 16)
                .transpose(1, 2)
            )
            return dq, dk

    def _triton_layout_qk(qb: torch.Tensor, kb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Match CUDA Triton _FusedQKNormScaleRope output layout: contiguous [B, S, H, D] viewed as [B, H, S, D].
        q_raw, k_raw = fused_qk_norm_scale_rope(qb, kb, cos, sin, 1.25, 1e-6)
        return q_raw.transpose(1, 2).contiguous().transpose(1, 2), k_raw.transpose(1, 2).contiguous().transpose(1, 2)

    q_ref, k_ref = _triton_layout_qk(q_bshd, k_bshd)
    g_ref = torch.autograd.grad(_FakeFA.apply(q_ref, k_ref).sum(), (q_bshd, k_bshd))

    with TapeSACRegion(dry_run=False) as region:
        # Allocate and register a temporary tensor that immediately goes out of local scope; _live_refs pins it.
        temp = torch.randn(16, 16)
        temp_ptr = temp.untyped_storage().data_ptr()
        region.register(temp, lambda: torch.zeros(16, 16))
        del temp
        fresh = torch.randn(16, 16)
        assert fresh.untyped_storage().data_ptr() != temp_ptr

        q_out, k_out = _triton_layout_qk(q_bshd, k_bshd)
        qb_ref, kb_ref = q_bshd.detach(), k_bshd.detach()
        region.register_many(
            (q_out, k_out),
            lambda qb=qb_ref, kb=kb_ref: _triton_layout_qk(qb, kb),
        )
        out = _FakeFA.apply(q_out, k_out)
        assert region.evictable_bytes == q_out.untyped_storage().nbytes() + k_out.untyped_storage().nbytes()

    g_got = torch.autograd.grad(out.sum(), (q_bshd, k_bshd))
    for got, exp in zip(g_got, g_ref, strict=True):
        torch.testing.assert_close(got, exp, atol=1e-5, rtol=1e-5)


# --- 4. Multi-Layer Glimmer & Spark 4-Tier Gradient Parity & Controller E2E Tests ------------------------------------


class _MiniGlimmerLayer(GradientCheckpointingLayer):
    """Mini Muse Glimmer decoder layer using exact fused ops + LoRA + TapeSAC 4-tier dispatch (runs on CPU)."""

    def __init__(self, hidden: int, inter: int, heads: int, kv_heads: int, rank: int, dropout_p: float, dtype):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.eps = 1e-6
        self.qk_scale = 1.25
        self.in_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.post_attn_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.pre_ffn_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.post_ffn_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)

        self.q_proj = _make_lora_linear(hidden, heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.k_proj = _make_lora_linear(hidden, kv_heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.v_proj = _make_lora_linear(hidden, kv_heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.gate_proj = _make_lora_linear(hidden, heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.o_proj = _make_lora_linear(heads * self.head_dim, hidden, rank=rank, dropout_p=dropout_p, dtype=dtype)

        self.mlp = nn.Module()
        self.mlp.gate_proj = _make_lora_linear(hidden, inter, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.mlp.up_proj = _make_lora_linear(hidden, inter, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.mlp.down_proj = _make_lora_linear(inter, hidden, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.last_evicted_bytes = 0

    def _run_attn(self, x_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x_norm.shape
        packed = try_fused_packed_lora_linear(
            self, "_packed_qkvg", (self.q_proj, self.k_proj, self.v_proj, self.gate_proj), x_norm
        )
        assert packed is not None
        q_flat, k_flat, v_flat, gate_logits = packed
        q_bshd = q_flat.view(bsz, seq, self.heads, self.head_dim)
        k_bshd = k_flat.view(bsz, seq, self.kv_heads, self.head_dim)
        v = v_flat.view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = fused_qk_norm_scale_rope(q_bshd, k_bshd, cos, sin, self.qk_scale, self.eps)
        region = active_tape_sac_region()
        if region is not None:
            if region.dry_run:
                region.register_many((q, k), None)
                region.record_dry_run_saved(q)
            else:
                qb, kb = q_bshd.detach(), k_bshd.detach()
                region.register_many(
                    (q, k), lambda a=qb, b=kb: fused_qk_norm_scale_rope(a, b, cos, sin, self.qk_scale, self.eps)
                )
        k_rep = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v_rep = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True).transpose(1, 2)
        o_in = fused_sigmoid_mul(attn_out, gate_logits)
        if region is not None:
            if region.dry_run:
                region.register(o_in, None)
            else:
                ao, gl = attn_out.detach(), gate_logits.detach()
                region.register(o_in, lambda a=ao, g=gl: fused_sigmoid_mul(a, g))
        return fused_lora_linear(self.o_proj, o_in)

    def _run_mlp(self, ffn_in: torch.Tensor) -> torch.Tensor:
        gate_up = try_fused_packed_lora_linear(
            self.mlp, "_packed_mlp", (self.mlp.gate_proj, self.mlp.up_proj), ffn_in, return_packed=True
        )
        assert gate_up is not None
        down_in = _packed_silu_glu(gate_up)
        region = active_tape_sac_region()
        if region is not None:
            if region.dry_run:
                region.register(down_in, None)
            else:
                gu = gate_up.detach()
                region.register(down_in, lambda g=gu: _packed_silu_glu(g))
        return fused_lora_linear(self.mlp.down_proj, down_in)

    def _run_mlp_subblock(self, residual: torch.Tensor) -> torch.Tensor:
        ffn_in = centered_rms_norm(residual, self.pre_ffn_w, self.eps, add_in_weight_dtype=False)
        mlp_out = self._run_mlp(ffn_in)
        return centered_rms_norm_residual_add(residual, mlp_out, self.post_ffn_w, self.eps, add_in_weight_dtype=False)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cal_ctx = active_calibration_probe()
        tier = layer_tape_sac_tier(self)
        ctrl = active_tape_sac_controller()
        if cal_ctx is None and ctrl is not None and tier != LayerTier.TIER_F:
            tier = ctrl.maybe_trigger_emergency_brake(self)

        if cal_ctx is None and tier == LayerTier.TIER_2 and self.training and torch.is_grad_enabled():
            with TapeSACRegion(dry_run=False) as region:
                residual = hidden_states
                region.mark_kept(residual)
                x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=False)
                xh = region.capture(residual)
                region.register(
                    x_norm, lambda h=xh: centered_rms_norm(h.materialize(), self.in_w.detach(), self.eps), deps=(xh,)
                )
                attn_out = self._run_attn(x_norm, cos, sin)
                region.end_subblock()
                residual = centered_rms_norm_residual_add(residual, attn_out, self.post_attn_w, self.eps)
                self.last_evicted_bytes = region.evictable_bytes
            if can_checkpoint_subblock(self, residual):
                return self._gradient_checkpointing_func(self._run_mlp_subblock, residual)
            return self._run_mlp_subblock(residual)

        region_ctx = (
            cal_ctx.region
            if cal_ctx is not None
            else (
                TapeSACRegion(dry_run=False)
                if (tier == LayerTier.TIER_1 and self.training and torch.is_grad_enabled())
                else None
            )
        )
        if region_ctx is not None:
            with region_ctx as region:
                residual = hidden_states
                region.mark_kept(residual)
                x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=False)
                if region.dry_run:
                    region.register(x_norm, None)
                else:
                    xh = region.capture(residual)
                    region.register(
                        x_norm,
                        lambda h=xh: centered_rms_norm(h.materialize(), self.in_w.detach(), self.eps),
                        deps=(xh,),
                    )
                attn_out = self._run_attn(x_norm, cos, sin)
                if cal_ctx is not None:
                    cal_ctx.mark_attention_end()
                else:
                    region.end_subblock()
                residual, ffn_in = centered_rms_norm_residual_add_and_norm(
                    residual, attn_out, self.post_attn_w, self.eps, self.pre_ffn_w, self.eps
                )
                mlp_out = self._run_mlp(ffn_in)
                out = centered_rms_norm_residual_add(residual, mlp_out, self.post_ffn_w, self.eps)
                self.last_evicted_bytes = region.evictable_bytes
                return out

        residual = hidden_states
        x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=False)
        attn_out = self._run_attn(x_norm, cos, sin)
        residual, ffn_in = centered_rms_norm_residual_add_and_norm(
            residual, attn_out, self.post_attn_w, self.eps, self.pre_ffn_w, self.eps
        )
        mlp_out = self._run_mlp(ffn_in)
        self.last_evicted_bytes = 0
        return centered_rms_norm_residual_add(residual, mlp_out, self.post_ffn_w, self.eps)


class _MiniSparkLayer(GradientCheckpointingLayer):
    """Mini Muse Spark decoder layer exercising ``rms_norm_residual_gate_and_centered_norm``,
    ``fused_rms_norm_sigmoid_mul``, ``input_scaled_rms_norm_residual_gate``, and ``RecomputeScope``."""

    def __init__(self, hidden: int, inter: int, heads: int, kv_heads: int, rank: int, dropout_p: float, dtype):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.eps = 1e-6
        self.temp = 1.0
        self.in_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.attn_gate = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.pre_ffn_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.post_ffn_w = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)
        self.ffn_gate = nn.Parameter(torch.randn(hidden, dtype=dtype) * 0.05)

        self.q_proj = _make_lora_linear(hidden, heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.k_proj = _make_lora_linear(hidden, kv_heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.v_proj = _make_lora_linear(hidden, kv_heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.gate_proj = _make_lora_linear(hidden, heads * self.head_dim, rank=rank, dropout_p=dropout_p, dtype=dtype)
        self.o_proj = _make_lora_linear(heads * self.head_dim, hidden, rank=rank, dropout_p=dropout_p, dtype=dtype)

        self.mlp = nn.Sequential(
            _make_lora_linear(hidden, inter, rank=rank, dropout_p=dropout_p, dtype=dtype),
            nn.SiLU(),
            _make_lora_linear(inter, hidden, rank=rank, dropout_p=dropout_p, dtype=dtype),
        )
        self.scope_events: list[tuple[bool, bool]] = []

    def _run_attn(self, x_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x_norm.shape
        packed = try_fused_packed_lora_linear(
            self, "_packed_qkvg", (self.q_proj, self.k_proj, self.v_proj, self.gate_proj), x_norm
        )
        assert packed is not None
        q_flat, k_flat, v_flat, gate_logits = packed
        q, k = fused_qk_norm_scale_rope(
            q_flat.view(bsz, seq, self.heads, self.head_dim),
            k_flat.view(bsz, seq, self.kv_heads, self.head_dim),
            cos,
            sin,
            1.0,
            self.eps,
        )
        v = v_flat.view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.heads // self.kv_heads, dim=1),
            v.repeat_interleave(self.heads // self.kv_heads, dim=1),
            is_causal=True,
        ).transpose(1, 2)
        o_in = fused_rms_norm_sigmoid_mul(attn_out, gate_logits, self.eps)
        region = active_tape_sac_region()
        if region is not None:
            ao, gl = attn_out.detach(), gate_logits.detach()
            region.register(
                o_in, None if region.dry_run else (lambda a=ao, g=gl: fused_rms_norm_sigmoid_mul(a, g, self.eps))
            )
        return fused_lora_linear(self.o_proj, o_in)

    def _run_mlp_subblock(self, residual: torch.Tensor) -> torch.Tensor:
        scope = active_recompute_scope()
        if scope is not None:
            self.scope_events.append((scope.grad_enabled, scope.is_recompute))
            slot = scope.slot(self, "ep_mock")
            if not scope.is_recompute:
                slot["token"] = 42
            else:
                assert slot["token"] == 42
        ffn_in = centered_rms_norm(residual, self.pre_ffn_w, self.eps, add_in_weight_dtype=True)
        mlp_out = self.mlp(ffn_in)
        return input_scaled_rms_norm_residual_gate(
            residual, mlp_out, self.post_ffn_w, self.ffn_gate, self.eps, self.temp, self.eps
        )

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        tier = layer_tape_sac_tier(self)
        if tier == LayerTier.TIER_2 and self.training and torch.is_grad_enabled():
            with TapeSACRegion(dry_run=False) as region:
                residual = hidden_states
                region.mark_kept(residual)
                x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=True)
                xh = region.capture(residual)
                region.register(
                    x_norm,
                    lambda h=xh: centered_rms_norm(
                        h.materialize(), self.in_w.detach(), self.eps, add_in_weight_dtype=True
                    ),
                    deps=(xh,),
                )
                attn_out = self._run_attn(x_norm, cos, sin)
                region.end_subblock()
                normed = F.rms_norm(attn_out.float(), (attn_out.shape[-1],), None, self.eps).to(attn_out.dtype)
                w = self.attn_gate.float() / self.temp
                beta = torch.sigmoid(w)
                alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
                residual = (alpha * residual.float() + beta * normed.float()).to(residual.dtype)
            if can_checkpoint_subblock(self, residual):
                return self._gradient_checkpointing_func(self._run_mlp_subblock, residual)
            return self._run_mlp_subblock(residual)

        if tier == LayerTier.TIER_1 and self.training and torch.is_grad_enabled():
            with TapeSACRegion(dry_run=False) as region:
                residual = hidden_states
                region.mark_kept(residual)
                x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=True)
                xh = region.capture(residual)
                region.register(
                    x_norm,
                    lambda h=xh: centered_rms_norm(
                        h.materialize(), self.in_w.detach(), self.eps, add_in_weight_dtype=True
                    ),
                    deps=(xh,),
                )
                attn_out = self._run_attn(x_norm, cos, sin)
                region.end_subblock()
                residual, ffn_in = rms_norm_residual_gate_and_centered_norm(
                    residual, attn_out, self.attn_gate, self.pre_ffn_w, self.eps, self.temp, self.eps, self.eps
                )
                mlp_out = self.mlp(ffn_in)
                return input_scaled_rms_norm_residual_gate(
                    residual, mlp_out, self.post_ffn_w, self.ffn_gate, self.eps, self.temp, self.eps
                )

        residual = hidden_states
        x_norm = centered_rms_norm(residual, self.in_w, self.eps, add_in_weight_dtype=True)
        attn_out = self._run_attn(x_norm, cos, sin)
        residual, ffn_in = rms_norm_residual_gate_and_centered_norm(
            residual, attn_out, self.attn_gate, self.pre_ffn_w, self.eps, self.temp, self.eps, self.eps
        )
        mlp_out = self.mlp(ffn_in)
        return input_scaled_rms_norm_residual_gate(
            residual, mlp_out, self.post_ffn_w, self.ffn_gate, self.eps, self.temp, self.eps
        )


class _MiniBackboneModel(nn.Module):
    def __init__(self, layers: list[GradientCheckpointingLayer], *, num_hidden_layers: int | None = None):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=num_hidden_layers or len(layers)))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h, cos, sin)
        return h


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("dropout_p", [0.0, 0.15], ids=["drop0", "drop15"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_glimmer_four_tier_gradient_parity_and_eviction(monkeypatch, use_reentrant, dropout_p, dtype):
    """Tier-0, Tier-1, Tier-2, and Tier-F MUST match outputs and all trainable gradients (even with dropout > 0)."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(7)
    base_layers = [_MiniGlimmerLayer(32, 48, 4, 2, rank=8, dropout_p=dropout_p, dtype=dtype) for _ in range(3)]
    base_model = _MiniBackboneModel(base_layers)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    x0 = torch.randn(2, 6, 32, dtype=dtype)
    cos = torch.randn(1, 6, 8, dtype=dtype)
    sin = torch.randn(1, 6, 8, dtype=dtype)
    grad_out = torch.randn(2, 6, 32, dtype=dtype)

    results: dict[LayerTier, tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]] = {}
    for tier in (LayerTier.TIER_F, LayerTier.TIER_2, LayerTier.TIER_1, LayerTier.TIER_0):
        layers = [_MiniGlimmerLayer(32, 48, 4, 2, rank=8, dropout_p=dropout_p, dtype=dtype) for _ in range(3)]
        model = _MiniBackboneModel(layers)
        model.load_state_dict(base_state)
        ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
        for layer in layers:
            layer._gradient_checkpointing_func = ckpt_fn
            layer.gradient_checkpointing = tier == LayerTier.TIER_F
            setattr(layer, tape_sac._TIER_ATTR, tier)
        install_recompute_scopes(model)

        torch.manual_seed(12345)
        x = x0.detach().clone().requires_grad_(True)
        out = model(x, cos, sin)
        out.backward(grad_out)

        if tier == LayerTier.TIER_1:
            # Verify genuine eviction happened on every layer (norms, q/k, o_in, mid_2d, down_in, and x_drops).
            for layer in layers:
                assert layer.last_evicted_bytes > 0
        if tier == LayerTier.TIER_2:
            for layer in layers:
                assert layer.last_evicted_bytes > 0

        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        results[tier] = (out.detach().clone(), x.grad.detach().clone(), grads)

    ref_out, ref_dx, ref_grads = results[LayerTier.TIER_F]
    for tier in (LayerTier.TIER_2, LayerTier.TIER_1, LayerTier.TIER_0):
        got_out, got_dx, got_grads = results[tier]
        if tier in (LayerTier.TIER_0, LayerTier.TIER_1):
            # Tier-0 and Tier-1 run the exact same fused graph and must match Tier-F bit-for-bit (even in bf16!).
            torch.testing.assert_close(got_out, ref_out, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(got_dx, ref_dx, atol=1e-6, rtol=1e-6)
            assert set(got_grads) == set(ref_grads)
            for name in ref_grads:
                torch.testing.assert_close(
                    got_grads[name], ref_grads[name], atol=1e-6, rtol=1e-6, msg=f"{tier}:{name}"
                )
        elif dtype == torch.float32:
            torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got_dx, ref_dx, atol=1e-5, rtol=1e-5)
            for name in ref_grads:
                torch.testing.assert_close(
                    got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=f"{tier}:{name}"
                )
        else:
            # Tier-2 splits post_attn_norm + pre_ffn_norm at the MLP checkpoint boundary; outputs match bit-for-bit and
            # bf16 gradients match within ~1-2 bf16 ULPs (relative L2 < 2.5%).
            torch.testing.assert_close(got_out, ref_out, atol=1e-6, rtol=1e-6)
            rel_l2 = (got_dx.float() - ref_dx.float()).norm() / ref_dx.float().norm().clamp_min(1e-6)
            assert rel_l2 < 2.5e-2
            for name in ref_grads:
                g_rel = (got_grads[name].float() - ref_grads[name].float()).norm() / ref_grads[
                    name
                ].float().norm().clamp_min(1e-6)
                assert g_rel < 2.5e-2, f"{tier}:{name} rel_l2={g_rel:.4f}"


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_spark_four_tier_parity_and_tier2_recompute_scope_intact(monkeypatch, use_reentrant):
    """Spark Tier-0/1/2/F match gradients and Tier-2 preserves ``RecomputeScope`` around ``self.mlp``."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(11)
    base_layers = [_MiniSparkLayer(32, 48, 4, 2, rank=8, dropout_p=0.1, dtype=torch.float32) for _ in range(2)]
    base_model = _MiniBackboneModel(base_layers)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    x0 = torch.randn(2, 5, 32)
    cos = torch.randn(1, 5, 8)
    sin = torch.randn(1, 5, 8)
    grad_out = torch.randn(2, 5, 32)

    results = {}
    for tier in (LayerTier.TIER_F, LayerTier.TIER_2, LayerTier.TIER_1, LayerTier.TIER_0):
        layers = [_MiniSparkLayer(32, 48, 4, 2, rank=8, dropout_p=0.1, dtype=torch.float32) for _ in range(2)]
        model = _MiniBackboneModel(layers)
        model.load_state_dict(base_state)
        ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
        for layer in layers:
            layer._gradient_checkpointing_func = ckpt_fn
            layer.gradient_checkpointing = tier == LayerTier.TIER_F
            setattr(layer, tape_sac._TIER_ATTR, tier)
        install_recompute_scopes(model)

        torch.manual_seed(999)
        x = x0.detach().clone().requires_grad_(True)
        out = model(x, cos, sin)
        out.backward(grad_out)

        if tier == LayerTier.TIER_2:
            # Each layer's Tier-2 MLP checkpoint MUST run Pass 1 (is_recompute=False) + Pass 2 (is_recompute=True).
            for layer in layers:
                assert layer.scope_events == [(True, False), (True, True)]

        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        results[tier] = (out.detach().clone(), x.grad.detach().clone(), grads)

    ref_out, ref_dx, ref_grads = results[LayerTier.TIER_F]
    for tier in (LayerTier.TIER_2, LayerTier.TIER_1, LayerTier.TIER_0):
        got_out, got_dx, got_grads = results[tier]
        torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_dx, ref_dx, atol=1e-5, rtol=1e-5)
        for name in ref_grads:
            torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=f"{tier}:{name}")


# --- 5. Full Controller Lifecycle, Opt-Outs, Exception Safety, and Emergency Brake -----------------------------------


def _make_mock_reader(
    *, alloc_fn, peak_gib=61.0, reserved_gib=64.0, non_torch_gib=3.0, total_gib=141.0
) -> MemoryReader:
    return MemoryReader(
        allocated=alloc_fn,
        peak=lambda: int(peak_gib * GIB),
        reserved_peak=lambda: int(reserved_gib * GIB),
        reset_peak=lambda: None,
        non_torch=lambda: int(non_torch_gib * GIB),
        total_device_bytes=lambda: int(total_gib * GIB),
    )


def test_controller_3step_calibration_restores_flags_and_triggers_emergency_brake(monkeypatch):
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(21)
    layers = [_MiniGlimmerLayer(32, 48, 4, 2, rank=8, dropout_p=0.1, dtype=torch.float32) for _ in range(4)]
    model = _MiniBackboneModel(layers)
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for layer in layers:
        layer._gradient_checkpointing_func = ckpt_fn
        layer.gradient_checkpointing = True
    install_recompute_scopes(model)

    # Simulate allocator growing during layer recompute so Step 2 records realistic non-zero T0/T1/T2 deltas.
    alloc_state = {"val": int(59.0 * GIB), "spike_at_layer": False}

    def _alloc() -> int:
        if alloc_state["spike_at_layer"]:
            return int(128.0 * GIB)  # > 0.89 * 141 GiB = 125.49 GiB -> triggers emergency brake!
        alloc_state["val"] += int(200 * MIB)
        return alloc_state["val"]

    reader = _make_mock_reader(alloc_fn=_alloc)
    ctrl = TapeSACController(model, reader=reader)
    x = torch.randn(2, 8, 32, requires_grad=True)
    cos = torch.randn(1, 8, 8)
    sin = torch.randn(1, 8, 8)

    # Step 1 (warmup): Tier-F.
    with ctrl.step_context(tokens=16) as plan1:
        assert plan1 is None
        assert all(layer.gradient_checkpointing for layer in layers)
        model(x, cos, sin).sum().backward()

    # Step 2 (calibration): Tier-F with live probe, checkpoint funcs restored in finally.
    orig_funcs = [layer._gradient_checkpointing_func for layer in layers]
    with ctrl.step_context(tokens=16) as plan2:
        assert plan2 is None
        out2 = model(x, cos, sin)
    assert [layer._gradient_checkpointing_func for layer in layers] == orig_funcs
    out2.sum().backward()

    # Step 3: finalized calibration -> active Pareto tiers, then all flags restored in finally!
    alloc_state["val"] = int(59.0 * GIB)
    with ctrl.step_context(tokens=16) as plan3:
        assert ctrl.calibrated
        assert plan3 is not None
        assert plan3.counts[3] == 0  # plenty of headroom -> all 4 layers relaxed from Tier-F
        assert any(not layer.gradient_checkpointing for layer in layers)
        model(x, cos, sin).sum().backward()
    # Flags MUST be restored to True immediately after step_context exits.
    assert all(layer.gradient_checkpointing for layer in layers)
    assert all(layer_tape_sac_tier(layer) == LayerTier.TIER_F for layer in layers)

    # Step 4 with sudden mid-forward VRAM spike above 0.86 * total: emergency brake downgrades remaining layers.
    alloc_state["val"] = int(59.0 * GIB)
    with ctrl.step_context(tokens=16) as plan4:
        assert plan4 is not None
        # Trigger spike right before layers execute.
        alloc_state["spike_at_layer"] = True
        model(x, cos, sin).sum().backward()
        assert ctrl._emergency_triggered
        # Remaining layers after layer 0 were flipped back to gradient_checkpointing=True during forward!
        assert all(layer.gradient_checkpointing for layer in layers[1:])
    # And still restored cleanly after exit.
    assert all(layer.gradient_checkpointing for layer in layers)


def test_controller_opt_outs_and_exception_flag_restoration(monkeypatch):
    layers = [_MiniGlimmerLayer(16, 24, 2, 2, rank=4, dropout_p=0.0, dtype=torch.float32) for _ in range(2)]
    model = _MiniBackboneModel(layers, num_hidden_layers=2)
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for layer in layers:
        layer._gradient_checkpointing_func = ckpt_fn
        layer.gradient_checkpointing = True

    reader = _make_mock_reader(alloc_fn=lambda: int(50.0 * GIB))

    # 1. HALO_TAPE_SAC=0 opt-out.
    monkeypatch.setenv("HALO_TAPE_SAC", "0")
    ctrl_env = TapeSACController(model, reader=reader)
    with ctrl_env.step_context(tokens=16) as plan:
        assert plan is None
        assert ctrl_env.disabled_reason == "HALO_TAPE_SAC=0"
    monkeypatch.delenv("HALO_TAPE_SAC")

    # 2. Non-uniform gradient_checkpointing (e.g. every_n_layers=2) opt-out.
    layers[1].gradient_checkpointing = False
    ctrl_nu = TapeSACController(model, reader=reader)
    with ctrl_nu.step_context(tokens=16) as plan:
        assert plan is None
        assert layers[0].gradient_checkpointing and not layers[1].gradient_checkpointing
    layers[1].gradient_checkpointing = True

    # 3. Pipeline-parallel stage subset (2 local layers of 8 total) opt-out.
    pp_model = _MiniBackboneModel(layers, num_hidden_layers=8)
    ctrl_pp = TapeSACController(pp_model, reader=reader)
    with ctrl_pp.step_context(tokens=16) as plan:
        assert plan is None
        assert ctrl_pp.disabled_reason is not None and "pipeline" in ctrl_pp.disabled_reason

    # 4. Offload context_fn opt-out.
    layers[0]._gradient_checkpointing_func = functools.partial(
        torch.utils.checkpoint.checkpoint, use_reentrant=False, context_fn=lambda: None
    )
    ctrl_off = TapeSACController(model, reader=reader)
    with ctrl_off.step_context(tokens=16) as plan:
        assert plan is None
    layers[0]._gradient_checkpointing_func = ckpt_fn

    # 5. Eval / no_grad never advances step counter or mutates flags.
    ctrl_eval = TapeSACController(model, reader=reader)
    with torch.no_grad(), ctrl_eval.step_context(tokens=16, offload_deadlines=True, bf16_archive=True) as plan:
        assert plan is None
    assert ctrl_eval._step_count == 0

    # 6. Exception mid-forward restores every layer.gradient_checkpointing flag unconditionally.
    ctrl_exc = TapeSACController(model, reader=reader)
    ctrl_exc._calibrated = True
    ctrl_exc._cal_reading = _make_glimmer_reading()
    ctrl_exc._base_plan = resolve_tape_sac_plan(ctrl_exc._cal_reading, 2, is_ep=False)
    with pytest.raises(RuntimeError, match="boom"):
        with ctrl_exc.step_context(tokens=4096):
            assert not layers[0].gradient_checkpointing
            raise RuntimeError("boom")
    assert all(layer.gradient_checkpointing for layer in layers)
    assert all(layer_tape_sac_tier(layer) == LayerTier.TIER_F for layer in layers)


def test_replay_masked_dropout_group_bit_exact_cpu():
    """Zero-Philox mask replay matches ``_apply_dropout_group_fwd`` bit-for-bit across 1..4 branches & odd tails."""
    for n_b in (1, 2, 3, 4):
        for shape in ((7, 19), (16, 64)):
            torch.manual_seed(100 + n_b)
            x = torch.randn(*shape, dtype=torch.bfloat16)
            ps = [0.05 + 0.03 * k for k in range(n_b)]
            x_drop_b, mask_b, is_bm = _apply_dropout_group_fwd(x, ps, need_mask=True)
            assert mask_b is not None
            replayed = _replay_masked_dropout_group(x, mask_b, tuple(ps), is_bitmask=is_bm, compute_dtype=x.dtype)
            assert torch.equal(replayed, x_drop_b)


@pytest.mark.parametrize("dropout_p", [0.0, 0.15], ids=["drop0", "drop15"])
def test_dry_run_evictable_bytes_matches_active_eviction_bytes(monkeypatch, dropout_p):
    """Step 2 dry-run calibration MUST price the exact same evictable storages as active Tier-1 eviction."""
    monkeypatch.setattr(fused_lora, "_LORA_LINEAR_TYPES", (_MockLoraLinear,))
    torch.manual_seed(31)
    layer = _MiniGlimmerLayer(32, 48, 4, 2, rank=8, dropout_p=dropout_p, dtype=torch.float32)
    x = torch.randn(2, 6, 32, requires_grad=True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)

    # Active Tier-1 eviction measurement.
    setattr(layer, tape_sac._TIER_ATTR, LayerTier.TIER_1)
    torch.manual_seed(77)
    _ = layer(x, cos, sin)
    active_bytes = layer.last_evicted_bytes
    assert active_bytes > 0

    # Dry-run calibration measurement (no saved_tensors_hooks installed).
    setattr(layer, tape_sac._TIER_ATTR, LayerTier.TIER_F)
    probe_ctx = tape_sac._LayerCalibrationContext(_make_mock_reader(alloc_fn=lambda: 0), 0)
    prev = getattr(tape_sac._tls, "cal_context", None)
    tape_sac._tls.cal_context = probe_ctx
    try:
        torch.manual_seed(77)
        _ = layer(x, cos, sin)
    finally:
        tape_sac._tls.cal_context = prev
    dry_bytes = probe_ctx.region.evictable_bytes
    # Dry-run matches active eviction on every layer intermediate (excluding SDPA's internal copy of q/k on CPU).
    assert dry_bytes == active_bytes


def test_controller_multi_rank_multimodal_consensus_and_step_memory_probe_opt_out(monkeypatch):
    """Multi-rank step_context keeps all ranks in lockstep on multimodal batches with 1 collective, and yields to
    ``StepMemoryProbe`` (``gradient_checkpointing_plan: auto``)."""
    layers = [_MiniGlimmerLayer(16, 24, 2, 2, rank=4, dropout_p=0.0, dtype=torch.float32) for _ in range(2)]
    model = _MiniBackboneModel(layers, num_hidden_layers=2)
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for layer in layers:
        layer._gradient_checkpointing_func = ckpt_fn
        layer.gradient_checkpointing = True

    reader = _make_mock_reader(alloc_fn=lambda: int(50.0 * GIB))
    ctrl = TapeSACController(model, reader=reader)
    ctrl._calibrated = True
    ctrl._cal_reading = _make_glimmer_reading()
    ctrl._base_plan = resolve_tape_sac_plan(ctrl._cal_reading, 2, is_ep=False)

    collective_calls: list[list[int]] = []

    def _fake_rank_max(values: list[int], group=None) -> list[int]:
        collective_calls.append(list(values))
        # Simulate another rank having is_multimodal=1 while local rank has is_multimodal=0.
        out = list(values)
        out[-1] = 1
        return out

    monkeypatch.setattr(tape_sac, "is_multi_rank_run", lambda: True)
    with pytest.raises(RuntimeError, match="configure_tape_sac_rank_max"):
        with ctrl.step_context(tokens=4096):
            pass
    model.config.model_type = "muse_glimmer"
    configure_tape_sac_rank_max(model, _fake_rank_max)

    with ctrl.step_context(tokens=4096, is_multimodal=False) as plan:
        assert plan is None
        assert all(layer.gradient_checkpointing for layer in layers)
    # Exactly ONE 3-int collective ([tokens, base_alloc, is_multimodal]) on Step 3+.
    assert len(collective_calls) == 1
    assert len(collective_calls[0]) == 3

    # StepMemoryProbe detection yields cleanly.
    def _fake_probe(fn, *a, **kw):
        return ckpt_fn(fn, *a, **kw)

    _fake_probe.__qualname__ = "StepMemoryProbe._measuring.<locals>.measuring"
    layers[0]._gradient_checkpointing_func = _fake_probe
    ctrl_probe = TapeSACController(model, reader=reader)
    with ctrl_probe.step_context(tokens=4096) as plan2:
        assert plan2 is None
        assert ctrl_probe.disabled_reason is not None and "StepMemoryProbe" in ctrl_probe.disabled_reason


def test_resolve_plan_tier1_offload_slack_budget_and_opt_out(monkeypatch):
    """Slack-bounded PCIe Gen5 ``TIER_1_OFFLOAD`` skips offload when HBM already fits (4k), promotes all 52 layers
    at 8k within strict HBM+host bounds, caps cleanly at 32k/tight-VRAM, and honors ``HALO_TAPE_SAC_OFFLOAD=0``."""
    # 1. 4k Muse-Glimmer-30B: already fits 52/52 Tier-0 in HBM -> MUST NOT offload (n_offload == 0).
    cal_4k = CalibrationReading(
        peak=int(61.9 * GIB),
        head_phase_peak=int(61.9 * GIB),
        backward_peak=int(63.9 * GIB),
        layer_t0_bytes=int(1090.0 * MIB),
        layer_t1_bytes=int(640.0 * MIB),
        layer_t2_bytes=int(310.0 * MIB),
        layer_input_bytes=int(52.0 * MIB),
        reserved_peak=int(64.0 * GIB),
        non_torch_bytes=int(1.0 * GIB),
        base_alloc_bytes=int(58.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(139.8 * GIB),
        layer_offload_bytes=int(312.0 * MIB),
        host_offload_budget_bytes=int(64.0 * GIB),
    )
    plan_4k = resolve_tape_sac_plan(cal_4k, num_layers=52, is_ep=False)
    assert plan_4k.n_offload == 0
    assert plan_4k.counts == (52, 0, 0, 0)

    # 2. 8k Muse-Glimmer-30B: HBM Tier-1 alone forces Tier-F recompute; offloading gate_up (624 MiB) lets all 52
    # layers avoid recompute while staying strictly inside HBM budget (including 2*slot staging) and host RAM cap!
    cal_8k = rescale_reading_for_step(cal_4k, cur_tokens=8192, cur_base_alloc=cal_4k.base_alloc_bytes)
    assert cal_8k.layer_offload_bytes == int(624.0 * MIB)
    assert cal_8k.host_offload_budget_bytes == int(64.0 * GIB)
    plan_8k = resolve_tape_sac_plan(cal_8k, num_layers=52, is_ep=False)
    assert plan_8k.n_offload > 0
    assert plan_8k.counts[3] == 0 and plan_8k.counts[2] == 0
    assert plan_8k.predicted_peak_bytes <= plan_8k.budget_bytes
    assert plan_8k.n_offload * plan_8k.offload_slot_bytes <= cal_8k.host_offload_budget_bytes

    # 3. 32k with tight host cap (16 GiB): respects host cap AND HBM budget simultaneously!
    cal_32k_tight_host = CalibrationReading(
        **{
            **rescale_reading_for_step(cal_4k, cur_tokens=32768, cur_base_alloc=cal_4k.base_alloc_bytes).__dict__,
            "host_offload_budget_bytes": int(16.0 * GIB),
        }
    )
    plan_32k = resolve_tape_sac_plan(cal_32k_tight_host, num_layers=52, is_ep=False)
    assert plan_32k.predicted_peak_bytes <= plan_32k.budget_bytes
    assert plan_32k.n_offload * plan_32k.offload_slot_bytes <= int(16.0 * GIB)

    # 4. Tight 816B EP8 B300 (<8 GiB free -> extra_budget == 0): MUST keep 0 offload and 100% Tier-F.
    cal_spark = CalibrationReading(
        peak=int(260.9 * GIB),
        head_phase_peak=int(260.9 * GIB),
        backward_peak=int(261.5 * GIB),
        layer_t0_bytes=int(1800.0 * MIB),
        layer_t1_bytes=int(1200.0 * MIB),
        layer_t2_bytes=int(450.0 * MIB),
        layer_input_bytes=int(64.0 * MIB),
        reserved_peak=int(264.0 * GIB),
        non_torch_bytes=int(2.0 * GIB),
        base_alloc_bytes=int(255.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(268.6 * GIB),
        layer_offload_bytes=int(600.0 * MIB),
        host_offload_budget_bytes=int(64.0 * GIB),
    )
    plan_spark = resolve_tape_sac_plan(cal_spark, num_layers=64, is_ep=True)
    assert plan_spark.n_offload == 0
    assert plan_spark.counts == (0, 0, 0, 64)

    # 5. HALO_TAPE_SAC_OFFLOAD=0 disables Tier-Offload cleanly.
    monkeypatch.setenv("HALO_TAPE_SAC_OFFLOAD", "0")
    plan_8k_disabled = resolve_tape_sac_plan(cal_8k, num_layers=52, is_ep=False)
    assert plan_8k_disabled.n_offload == 0
    assert all(t != LayerTier.TIER_1_OFFLOAD for t in plan_8k_disabled.tiers)


def test_tier1_offload_region_bitwise_parity_and_single_slab_reuse():
    """End-to-end ``TIER_1_OFFLOAD`` forward+backward across 3 consecutive steps produces bitwise-identical outputs
    and gradients to eager while reusing ONE pre-allocated host slab with zero per-step reallocation."""
    torch.manual_seed(13)
    w_gu = nn.Parameter(torch.randn(32, 16))
    w_down = nn.Parameter(torch.randn(16, 16))

    pool = tape_sac._PinnedHostOffloadPool()
    slot_bytes = 2 * 6 * 32 * 4  # [B=2, S=6, 2*I=32] fp32
    pool.ensure_capacity(num_slots=3, slot_bytes=slot_bytes, device=torch.device("cpu"))

    for step in range(3):
        x_ref = torch.randn(2, 6, 16, requires_grad=True)
        x_off = x_ref.detach().clone().requires_grad_(True)
        w_gu_ref = nn.Parameter(w_gu.detach().clone())
        w_down_ref = nn.Parameter(w_down.detach().clone())
        w_gu_off = nn.Parameter(w_gu.detach().clone())
        w_down_off = nn.Parameter(w_down.detach().clone())

        # Eager reference across 3 layers.
        h_ref = x_ref
        for _ in range(3):
            gu = F.linear(h_ref, w_gu_ref)
            g, u = gu.chunk(2, dim=-1)
            h_ref = h_ref + F.linear(F.silu(g) * u, w_down_ref)
        h_ref.pow(2).mean().backward()

        # TIER_1_OFFLOAD path offloading gate_up AND chaining down_in replay onto gu_handle!
        pool.begin_step()
        h_off = x_off
        for slot_id in range(3):
            with TapeSACRegion(dry_run=False, offload_pool=pool, offload_slot_id=slot_id) as region:
                gu = F.linear(h_off, w_gu_off)
                region.register_offload(gu)
                g, u = gu.chunk(2, dim=-1)
                down_in = F.silu(g) * u
                gu_handle = region.capture(gu)
                region.register(
                    down_in,
                    lambda gh=gu_handle: F.silu(gh.materialize().chunk(2, dim=-1)[0])
                    * gh.materialize().chunk(2, dim=-1)[1],
                    deps=(gu_handle,),
                )
                h_off = h_off + F.linear(down_in, w_down_off)

            def _bwd_hook(_grad, _s=slot_id):
                pool.prefetch_slot(_s)
                if _s > 0:
                    pool.prefetch_slot(_s - 1)
                return None

            h_off.register_hook(_bwd_hook)
        h_off.pow(2).mean().backward()

        assert torch.equal(h_off, h_ref), f"step {step} output mismatch"
        assert torch.equal(x_off.grad, x_ref.grad), f"step {step} dx mismatch"
        assert torch.equal(w_gu_off.grad, w_gu_ref.grad), f"step {step} d_w_gu mismatch"
        assert torch.equal(w_down_off.grad, w_down_ref.grad), f"step {step} d_w_down mismatch"

    # Single slab allocation across all 3 steps (zero per-step host reallocation).
    assert pool.slab_alloc_count == 1


def test_step_context_subtracts_graph_captured_bytes_and_tolerates_graph_extra_headroom():
    """Exact H200 4096x1 closed-loop regression test: when StaticBlockGraphRunner captures 52 layers into a private
    CUDA graph pool (+57.7 GiB allocated, +2.73 GiB static extra), ``step_context(graph_captured_bytes=...)`` must NOT
    double-count the graph pool or demote out of 52/52 Tier-0, while still demoting on genuine non-graph OOM risk."""

    class _DummyLayer(GradientCheckpointingLayer):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.gradient_checkpointing = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DummyModel(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer() for _ in range(n_layers)])

    model = _DummyModel(52)
    live_alloc = [int(58.0 * GIB)]
    reader = MemoryReader(
        allocated=lambda: live_alloc[0],
        peak=lambda: live_alloc[0],
        reserved_peak=lambda: int(live_alloc[0] * 1.03),
        reset_peak=lambda: None,
        non_torch=lambda: int(0.73 * GIB),
        total_device_bytes=lambda: int(139.8 * GIB),
        host_offload_budget=lambda: int(96.0 * GIB),
    )
    ctrl = TapeSACController(model, reader=reader)
    # Seed calibrated reading matching live H200 4096x1 (pred=116.67 GiB <= budget=116.92 GiB, T0=52).
    cal = CalibrationReading(
        peak=int(61.73 * GIB),
        head_phase_peak=int(61.73 * GIB),
        backward_peak=int(61.73 * GIB),
        layer_t0_bytes=int(1138.7 * 1024**2),
        layer_t1_bytes=int(631.4 * 1024**2),
        layer_t2_bytes=int(232.3 * 1024**2),
        layer_input_bytes=int(52.0 * 1024**2),
        reserved_peak=int(64.40 * GIB),
        non_torch_bytes=int(0.73 * GIB),
        base_alloc_bytes=int(58.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(139.8 * GIB),
        layer_offload_bytes=int(312.0 * 1024**2),
        host_offload_budget_bytes=int(96.0 * GIB),
    )
    ctrl._calibrated = True
    ctrl._cal_reading = cal
    ctrl._num_layers = 52
    ctrl._base_plan = resolve_tape_sac_plan(cal, num_layers=52, is_ep=False)
    assert ctrl._base_plan.counts == (52, 0, 0, 0)

    graph_pool = int(57.7 * GIB)
    graph_extra = int(2.73 * GIB)

    # 1. After graph capture, allocated() jumps to 115.7 GiB. Passing graph_captured_bytes keeps 52/52 Tier-0!
    live_alloc[0] = int(58.0 * GIB) + graph_pool
    with ctrl.step_context(
        tokens=4096,
        graph_captured_bytes=graph_pool,
        graph_extra_bytes=graph_extra,
        offload_priority=lambda _: pytest.fail("an all-Tier-0 plan must not inspect offload priorities"),
        offload_deadlines=True,
        bf16_archive=True,
    ) as plan_steady:
        assert plan_steady is not None
        assert plan_steady.counts == (52, 0, 0, 0)
        assert ctrl.offload_pool.slab_alloc_count == 0
        # Emergency brake allows graph_extra_bytes headroom (120 GiB < 0.89*139.8 + 2.73 = 127.15 GiB).
        live_alloc[0] = int(120.0 * GIB)
        assert ctrl.maybe_trigger_emergency_brake(model.layers[0]) == LayerTier.TIER_0
        # Genuine OOM spike (>92% of 139.8 = 128.6 GiB) STILL fires the emergency brake!
        live_alloc[0] = int(130.0 * GIB)
        assert ctrl.maybe_trigger_emergency_brake(model.layers[0]) == LayerTier.TIER_2

    # 2. Small +1.0 GiB non-graph jitter stays locked at 52/52 Tier-0 (116.67 + 1.0 + 2.73 = 120.4 <= 125.8 GiB).
    live_alloc[0] = int(59.0 * GIB) + graph_pool
    with ctrl.step_context(tokens=4096, graph_captured_bytes=graph_pool, graph_extra_bytes=graph_extra) as plan_jitter:
        assert plan_jitter is not None
        assert plan_jitter.counts == (52, 0, 0, 0)

    # 3. Large +15 GiB genuine non-graph allocation growth exceeds 90% ceiling -> safely demotes out of Tier-0!
    live_alloc[0] = int(73.0 * GIB) + graph_pool
    with ctrl.step_context(tokens=4096, graph_captured_bytes=graph_pool, graph_extra_bytes=graph_extra) as plan_spike:
        assert plan_spike is not None
        assert plan_spike.counts[0] < 52


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("preserve_rng", [False, True])
@pytest.mark.parametrize(
    "deadlines, archive, spare_host_slots", [(False, False, 3), (True, False, 3), (True, True, 3), (True, True, 2)]
)
def test_offload_tuning_keeps_priority_layers_and_exact_backward(
    dtype, preserve_rng, deadlines, archive, spare_host_slots
):
    class OffloadLayer(GradientCheckpointingLayer):
        def __init__(self, priority):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 16, dtype=dtype) / 4)
            self.priority = priority
            self.calls = 0
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = functools.partial(
                torch.utils.checkpoint.checkpoint, use_reentrant=False, preserve_rng_state=preserve_rng
            )

        def forward(self, x, cos, sin):
            self.calls += 1
            ctrl = active_tape_sac_controller()
            if ctrl is not None and layer_tape_sac_tier(self) == LayerTier.TIER_1_OFFLOAD:
                with ctrl.open_layer_region(self) as region:
                    out = self.project(x, region)
            else:
                out = self.project(x, None)
            if ctrl is not None:
                ctrl.attach_offload_backward_hook(self, out)
            return out

        def project(self, x, region):
            packed = F.dropout(F.linear(x, self.weight), p=0.2)
            if region is not None:
                region.register_offload(packed)
            feature = packed[:, 2:8]
            if region is not None:
                region.end_subblock()
                with region.auto_offload_large(min_bytes=1):
                    feature = feature.square()
            else:
                feature = feature.square()
            other = packed + 1
            overflow = packed - 1
            if region is not None:
                region.register_offload(other)
                region.register_offload(overflow)
            return x + feature.sum(dim=-1, keepdim=True) / 16 + other.square() / 32 + overflow.square() / 32

    torch.manual_seed(77)
    layers = [OffloadLayer(priority=index in (0, 4)) for index in range(6)]
    model = _MiniBackboneModel(layers)
    install_recompute_scopes(model)
    ctrl = TapeSACController(model, reader=_make_mock_reader(alloc_fn=lambda: 0))
    whole, off, resident = LayerTier.TIER_F, LayerTier.TIER_1_OFFLOAD, LayerTier.TIER_1
    ctrl._calibrated = True
    slot_bytes = 2 * tape_sac.OFFLOAD_ALIGN_BYTES
    ctrl._cal_reading = replace(_make_glimmer_reading(), host_offload_budget_bytes=(3 + spare_host_slots) * slot_bytes)
    ctrl._base_plan = tape_sac.TapeSACPlan(
        tiers=(whole, off, off, resident, off, whole),
        predicted_peak_bytes=4096,
        budget_bytes=4096 + tape_sac.OFFLOAD_ALIGN_BYTES,
        extra_bytes=2048,
        counts=(0, 1, 0, 2),
        n_offload=3,
        offload_slot_bytes=slot_bytes,
    )
    expected_tiers = (off, whole, off, resident, off, whole) if preserve_rng else ctrl._base_plan.tiers
    x0 = torch.randn(2, 16, dtype=dtype)

    def run(priority):
        torch.manual_seed(123)
        model.zero_grad(set_to_none=True)
        for layer in layers:
            layer.calls = 0
        x = x0.clone().requires_grad_()
        with ctrl.step_context(
            tokens=4096,
            offload_priority=priority,
            offload_deadlines=deadlines,
            bf16_archive=archive and priority is not None,
        ) as plan:
            if priority is None:
                assert plan is ctrl._base_plan
            else:
                assert plan.tiers == expected_tiers
            out = model(x, None, None)
            archived = archive and priority is not None and spare_host_slots == 3
            assert bool(ctrl.offload_pool._archive_bounce) == archived
            assert (ctrl.offload_pool._slab is None) == archived
            latest_slot = plan.n_offload - 1
            assert ctrl.offload_pool._slot_prefetched == (set() if priority is None else {latest_slot})
        assert len(ctrl.offload_pool._slot_records[latest_slot]) == (2 if priority is None else 1)
        assert ctrl.offload_pool._slot_used_bytes[latest_slot] == (
            plan.offload_slot_bytes if priority is None else tape_sac.OFFLOAD_ALIGN_BYTES
        )
        out.sum().backward()
        assert all(layer.gradient_checkpointing for layer in layers)
        return (out, x.grad, *(p.grad for p in model.parameters()), torch.get_rng_state()), layers[0].calls

    baseline, reference_calls = run(None)
    tuned, tuned_calls = run(lambda layer: layer.priority)
    assert reference_calls == 2
    assert tuned_calls == (1 if preserve_rng else 2)
    for got, expected in zip(tuned, baseline, strict=True):
        assert torch.equal(got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_offload_deadlines_reserve_hbm_for_the_shortest_window():
    off, resident = LayerTier.TIER_1_OFFLOAD, LayerTier.TIER_1
    layers = [nn.Identity() for _ in range(8)]
    slot_bytes = tape_sac.OFFLOAD_ALIGN_BYTES
    plan = tape_sac.TapeSACPlan(
        tiers=(off, resident, off, resident, off, resident, resident, resident),
        predicted_peak_bytes=4096,
        budget_bytes=4096 + 2 * slot_bytes,
        extra_bytes=2048,
        counts=(0, 5, 0, 0),
        n_offload=3,
        offload_slot_bytes=slot_bytes,
    )
    ledger = tape_sac._OffloadDeadlineLedger(plan, layers, graph_bytes=slot_bytes)
    assert ledger.first_slot == 2
    assert ledger.prefetch_at == {id(layers[3]): 0, id(layers[4]): 1}
    # Slot 1 gets two layers of lead; slot 2 gets three forward layers before backward.
    assert ledger.retention == {1: slot_bytes}


def test_tier1_offload_multi_tensor_packed_slot_views_auto_offload_and_chaining_bitwise_parity():
    """Full-T1 multi-tensor packed-slot ``TIER_1_OFFLOAD`` packs 5 distinct large tensors per layer into ONE 256-byte
    aligned slot (including split views with non-zero ``storage_offset``, ``auto_offload_large``, ``end_subblock``,
    and chained recipes), preserves bitwise-exact output + gradient parity across 3 steps, matches dry-run byte
    accounting, and reuses ONE host slab with zero per-step reallocation."""
    torch.manual_seed(97)
    w_qkvg = nn.Parameter(torch.randn(48, 16))
    w_o = nn.Parameter(torch.randn(16, 16))
    w_gu = nn.Parameter(torch.randn(32, 16))
    w_down = nn.Parameter(torch.randn(16, 16))
    w_post_attn = torch.randn(16)
    w_pre_ffn = torch.randn(16)
    w_post_ffn = torch.randn(16)

    class _InnerAttnLike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, v: torch.Tensor):
            raw = torch.tanh(q + v)
            ctx.save_for_backward(raw)
            return raw

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (raw,) = ctx.saved_tensors
            dt = grad_out * (1.0 - raw * raw)
            return dt, dt

    def _run_layer(h: torch.Tensor, wq, wo, wgu, wdn, region: TapeSACRegion | None) -> torch.Tensor:
        residual = h
        if region is not None:
            region.mark_kept(residual)
        # 1. Packed QKVG with non-zero storage_offset split views + chained recipe.
        qkvg = F.linear(h, wq)
        if region is not None:
            region.register_offload(qkvg)
        q, k, v, g = qkvg.split((16, 8, 8, 16), dim=-1)
        k_exp = torch.cat((k, v), dim=-1)
        q_norm = F.silu(q) * (k_exp * 0.25)
        if region is not None:
            qh, kh, vh = region.capture(q), region.capture(k), region.capture(v)
            region.register(
                q_norm,
                lambda _q=qh, _k=kh, _v=vh: F.silu(_q.materialize())
                * (torch.cat((_k.materialize(), _v.materialize()), dim=-1) * 0.25),
                deps=(qh, kh, vh),
            )
        # 2. Inner op saved tensor automatically offloaded via auto_offload_large.
        if region is not None:
            with region.auto_offload_large(min_bytes=128):
                attn_raw = _InnerAttnLike.apply(q_norm, k_exp)
            if region.dry_run:
                region.register_offload(attn_raw)
            region.end_subblock()
        else:
            attn_raw = _InnerAttnLike.apply(q_norm, k_exp)
        gated = attn_raw * torch.sigmoid(g)
        if region is not None:
            ah, gh = region.capture(attn_raw), region.capture(g)
            region.register(
                gated,
                lambda _a=ah, _g=gh: _a.materialize() * torch.sigmoid(_g.materialize()),
                deps=(ah, gh),
            )
        # 3. o_proj_out offloaded + real centered_rms_norm_residual_add_and_norm chaining onto offload handle!
        o_out = F.linear(gated, wo)
        if region is not None:
            region.register_offload(o_out)
        mid, ffn_in = centered_rms_norm_residual_add_and_norm(
            residual, o_out, w_post_attn, 1e-6, w_pre_ffn, 1e-6, add_in_weight_dtype=False
        )
        # 4. gate_up offloaded + chained SwiGLU recipe.
        gu = F.linear(ffn_in, wgu)
        if region is not None:
            region.register_offload(gu)
        g_m, u_m = gu.chunk(2, dim=-1)
        down_in = F.silu(g_m) * u_m
        if region is not None:
            guh = region.capture(gu)
            region.register(
                down_in,
                lambda _gu=guh: F.silu(_gu.materialize().chunk(2, dim=-1)[0]) * _gu.materialize().chunk(2, dim=-1)[1],
                deps=(guh,),
            )
        # 5. down_proj_out offloaded + real centered_rms_norm_residual_add!
        d_out = F.linear(down_in, wdn)
        if region is not None:
            region.register_offload(d_out)
        return centered_rms_norm_residual_add(mid, d_out, w_post_ffn, 1e-6, add_in_weight_dtype=False)

    # Dry-run calibration measures aligned total bytes across all 5 offloaded sub-tensors per layer.
    x_cal = torch.randn(2, 6, 16, requires_grad=True)
    with TapeSACRegion(dry_run=True) as dry_region:
        _ = _run_layer(x_cal, w_qkvg, w_o, w_gu, w_down, dry_region)
    expected_slot_bytes = sum(tape_sac._align_up_offload(2 * 6 * width * 4) for width in (48, 16, 16, 32, 16))
    assert dry_region.offloadable_bytes == expected_slot_bytes

    pool = tape_sac._PinnedHostOffloadPool()
    pool.ensure_capacity(num_slots=3, slot_bytes=dry_region.offloadable_bytes, device=torch.device("cpu"))

    for step in range(3):
        x_ref = torch.randn(2, 6, 16, requires_grad=True)
        x_off = x_ref.detach().clone().requires_grad_(True)
        params_ref = [nn.Parameter(p.detach().clone()) for p in (w_qkvg, w_o, w_gu, w_down)]
        params_off = [nn.Parameter(p.detach().clone()) for p in (w_qkvg, w_o, w_gu, w_down)]

        h_ref = x_ref
        for _ in range(3):
            h_ref = _run_layer(h_ref, *params_ref, None)
        h_ref.pow(2).mean().backward()

        pool.begin_step()
        h_off = x_off
        for slot_id in range(3):
            with TapeSACRegion(dry_run=False, offload_pool=pool, offload_slot_id=slot_id) as region:
                h_off = _run_layer(h_off, *params_off, region)
            assert len(pool._slot_records[slot_id]) == 5

            def _bwd_hook(_grad, _s=slot_id):
                pool.prefetch_slot(_s)
                if _s > 0:
                    pool.prefetch_slot(_s - 1)
                return None

            h_off.register_hook(_bwd_hook)
        h_off.pow(2).mean().backward()

        assert torch.equal(h_off, h_ref), f"step {step} output mismatch"
        assert torch.equal(x_off.grad, x_ref.grad), f"step {step} dx mismatch"
        for idx, (po, pr) in enumerate(zip(params_off, params_ref, strict=True)):
            assert torch.equal(po.grad, pr.grad), f"step {step} param {idx} grad mismatch"

    assert pool.slab_alloc_count == 1
    assert tape_sac._align_up_offload(13) == 256
    assert tape_sac._align_up_offload(256) == 256
    assert tape_sac._align_up_offload(257) == 512


def test_resolve_plan_full_t1_offload_16k_zero_recompute_32k_and_batch_max_h200():
    """With Full-T1 5-tensor offload (~624 MiB/layer @ 4k), H200 16k reaches 52/52 zero-recompute (TF == 0) even
    under a 96 GiB host cap, 32k offloads >=25 layers within both HBM and 160 GiB host caps, and batch=max (4096x2)
    hits 52/52 zero-recompute strictly inside budget."""
    cal_4k = CalibrationReading(
        peak=int(61.9 * GIB),
        head_phase_peak=int(61.9 * GIB),
        backward_peak=int(63.9 * GIB),
        layer_t0_bytes=int(1139.0 * MIB),
        layer_t1_bytes=int(631.0 * MIB),
        layer_t2_bytes=int(232.0 * MIB),
        layer_input_bytes=int(52.0 * MIB),
        reserved_peak=int(64.4 * GIB),
        non_torch_bytes=int(0.8 * GIB),
        base_alloc_bytes=int(58.0 * GIB),
        cal_tokens=4096,
        total_device_bytes=int(139.8 * GIB),
        layer_offload_bytes=int(624.0 * MIB),
        host_offload_budget_bytes=int(160.0 * GIB),
    )

    # 1. 16k with both 96 GiB and 160 GiB host caps -> 52/52 zero-recompute (TF == 0, T2 == 0).
    for host_gib in (96.0, 160.0):
        cal_16k = CalibrationReading(
            **{
                **rescale_reading_for_step(cal_4k, cur_tokens=16384, cur_base_alloc=cal_4k.base_alloc_bytes).__dict__,
                "host_offload_budget_bytes": int(host_gib * GIB),
            }
        )
        plan_16k = resolve_tape_sac_plan(cal_16k, num_layers=52, is_ep=False)
        assert plan_16k.counts[3] == 0 and plan_16k.counts[2] == 0, (host_gib, plan_16k.counts)
        assert plan_16k.n_offload > 0
        assert plan_16k.predicted_peak_bytes <= plan_16k.budget_bytes
        assert plan_16k.n_offload * plan_16k.offload_slot_bytes <= int(host_gib * GIB)

    # 2. 32k with 160 GiB host cap -> >=25 offloaded layers, strictly inside HBM + host budgets.
    cal_32k = rescale_reading_for_step(cal_4k, cur_tokens=32768, cur_base_alloc=cal_4k.base_alloc_bytes)
    plan_32k = resolve_tape_sac_plan(cal_32k, num_layers=52, is_ep=False)
    assert plan_32k.n_offload >= 25, plan_32k
    assert plan_32k.predicted_peak_bytes <= plan_32k.budget_bytes
    assert plan_32k.n_offload * plan_32k.offload_slot_bytes <= cal_32k.host_offload_budget_bytes

    # 3. batch=max (4096x2 = 8192 tokens) -> 52/52 zero-recompute strictly inside budget.
    cal_8k = rescale_reading_for_step(cal_4k, cur_tokens=8192, cur_base_alloc=cal_4k.base_alloc_bytes)
    plan_8k = resolve_tape_sac_plan(cal_8k, num_layers=52, is_ep=False)
    assert plan_8k.counts[3] == 0 and plan_8k.counts[2] == 0
    assert plan_8k.predicted_peak_bytes <= plan_8k.budget_bytes


def test_host_offload_budget_respects_cgroup_v2_and_v1_container_limits(tmp_path, monkeypatch):
    """Host pinned offload budget clamps to Linux cgroup v2/v1 container limits minus the 28 GiB reserve (never
    trusting bare-metal ``/proc/meminfo`` over a smaller container cap), handles ``max``/sentinel limits, and divides
    cleanly by ``LOCAL_WORLD_SIZE``."""
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    # Simulate bare-metal host with 1 TiB MemAvailable in /proc/meminfo.
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal:       {1024 * 1024 * 1024} kB\nMemAvailable:   {1024 * 1024 * 1024} kB\n", encoding="utf-8"
    )

    # 1. cgroup v2: 128 GiB container with 24 GiB currently used -> avail=104 GiB -> (104-28)*0.70 = 53.2 GiB (<60 GiB!).
    cg_v2 = tmp_path / "cg_v2"
    cg_v2.mkdir()
    (cg_v2 / "memory.max").write_text(str(128 * GIB), encoding="utf-8")
    (cg_v2 / "memory.current").write_text(str(24 * GIB), encoding="utf-8")
    cap_v2 = tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v2), meminfo_path=str(meminfo))
    expected_v2 = int((104 * GIB - 28 * GIB) * 0.70)
    assert cap_v2 == expected_v2
    assert 50 * GIB <= cap_v2 <= 60 * GIB

    # 2. Tight cgroup v2 (avail 20 GiB <= 28 GiB reserve) -> 0 GiB (never triggers OOMKiller!).
    (cg_v2 / "memory.current").write_text(str(108 * GIB), encoding="utf-8")
    assert tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v2), meminfo_path=str(meminfo)) == 0

    # 3. Unconstrained cgroup v2 ('max') on large host -> respects 160 GiB per-rank cap and LOCAL_WORLD_SIZE.
    (cg_v2 / "memory.max").write_text("max\n", encoding="utf-8")
    (cg_v2 / "memory.current").write_text(str(20 * GIB), encoding="utf-8")
    cap_unlim = tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v2), meminfo_path=str(meminfo))
    assert cap_unlim == tape_sac.MAX_HOST_OFFLOAD_BYTES_PER_RANK

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    cap_8rank = tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v2), meminfo_path=str(meminfo))
    expected_8rank = int((1024 * GIB - 28 * GIB) * 0.70) // 8
    assert cap_8rank == expected_8rank

    # 4. cgroup v1 fallback: 128 GiB limit with 20 GiB used -> (108-28)*0.70 = 56 GiB.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    cg_v1 = tmp_path / "cg_v1"
    (cg_v1 / "memory").mkdir(parents=True)
    (cg_v1 / "memory" / "memory.limit_in_bytes").write_text(str(128 * GIB), encoding="utf-8")
    (cg_v1 / "memory" / "memory.usage_in_bytes").write_text(str(20 * GIB), encoding="utf-8")
    cap_v1 = tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v1), meminfo_path=str(meminfo))
    assert cap_v1 == int((108 * GIB - 28 * GIB) * 0.70)

    # 5. cgroup v1 sentinel (>= 2^60) ignored -> falls back cleanly to MemAvailable.
    (cg_v1 / "memory" / "memory.limit_in_bytes").write_text(str((1 << 63) - 4096), encoding="utf-8")
    assert (
        tape_sac._default_host_offload_budget_bytes(cgroup_root=str(cg_v1), meminfo_path=str(meminfo))
        == tape_sac.MAX_HOST_OFFLOAD_BYTES_PER_RANK
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
