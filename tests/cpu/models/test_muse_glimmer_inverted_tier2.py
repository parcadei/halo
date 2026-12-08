#!/usr/bin/env python
"""CPU verification tests for inverted Attention-checkpointed TIER_2 in Muse Glimmer and TapeSAC Laminar DP."""

from __future__ import annotations

import copy
import functools

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from halo.models.tape_sac import (
    CalibrationReading,
    LayerTier,
    _tier2_profile,
    muse_glimmer_inverted_tier2_env_enabled,
    resolve_tape_sac_plan,
    run_tier2_subblock_forward,
)

GIB = 1024**3
MIB = 1024**2


class _FrozenBaseLoRALinear(nn.Module):
    """Linear layer with frozen base weight and trainable LoRA A/B adapters."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.normal_(self.lora_a.weight, std=0.1)
        nn.init.normal_(self.lora_b.weight, std=0.1)
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


class _SimpleRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.weight.requires_grad_(False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * (1.0 + self.weight)


class _CountingLoRAAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4, rank: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = _FrozenBaseLoRALinear(hidden_size, hidden_size, rank=rank)
        self.k_proj = _FrozenBaseLoRALinear(hidden_size, hidden_size, rank=rank)
        self.v_proj = _FrozenBaseLoRALinear(hidden_size, hidden_size, rank=rank)
        self.o_proj = _FrozenBaseLoRALinear(hidden_size, hidden_size, rank=rank)
        self.call_count = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        del position_embeddings, attention_mask, position_ids, cache, kwargs
        self.call_count += 1
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out), None


class _CountingLoRAMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, rank: int = 4) -> None:
        super().__init__()
        self.gate_proj = _FrozenBaseLoRALinear(hidden_size, intermediate_size, rank=rank)
        self.up_proj = _FrozenBaseLoRALinear(hidden_size, intermediate_size, rank=rank)
        self.down_proj = _FrozenBaseLoRALinear(intermediate_size, hidden_size, rank=rank)
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticGlimmerDecoderLayer(nn.Module):
    """Minimal Muse Glimmer decoder layer with frozen base weights, LoRA adapters, and 4 layernorms."""

    def __init__(self, hidden_size: int = 32, intermediate_size: int = 64, num_heads: int = 4, rank: int = 4) -> None:
        super().__init__()
        self.input_layernorm = _SimpleRMSNorm(hidden_size)
        self.self_attn = _CountingLoRAAttention(hidden_size, num_heads=num_heads, rank=rank)
        self.post_attention_layernorm = _SimpleRMSNorm(hidden_size)
        self.pre_feedforward_layernorm = _SimpleRMSNorm(hidden_size)
        self.mlp = _CountingLoRAMLP(hidden_size, intermediate_size, rank=rank)
        self.post_feedforward_layernorm = _SimpleRMSNorm(hidden_size)
        self._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

    def forward_uncheckpointed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        attn_out, _ = self.self_attn(self.input_layernorm(residual))
        residual = residual + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp(self.pre_feedforward_layernorm(residual))
        return residual + self.post_feedforward_layernorm(mlp_out)


def _run_step(
    layer: _SyntheticGlimmerDecoderLayer,
    x_data: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    mode: str,
    input_requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
    layer.zero_grad(set_to_none=True)
    layer.self_attn.call_count = 0
    layer.mlp.call_count = 0
    x = x_data.detach().clone().requires_grad_(input_requires_grad)
    if mode == "ref":
        out = layer.forward_uncheckpointed(x)
    elif mode == "std_tier2":
        out = run_tier2_subblock_forward(layer, x, inverted=False)
    elif mode == "inv_tier2":
        out = run_tier2_subblock_forward(layer, x, inverted=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    out.backward(grad_out)
    param_grads = {
        name: param.grad.detach().clone()
        for name, param in layer.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    x_grad = x.grad.detach().clone() if x.grad is not None else None
    return out.detach().clone(), x_grad, param_grads


def test_inverted_tier2_exact_fwd_bwd_parity_and_call_counts():
    """Inverted TIER_2 matches reference & standard TIER_2 exactly while calling MLP once and Attention twice."""
    torch.manual_seed(42)
    base_layer = _SyntheticGlimmerDecoderLayer(hidden_size=32, intermediate_size=64, num_heads=4, rank=4)
    layer_ref = copy.deepcopy(base_layer)
    layer_std = copy.deepcopy(base_layer)
    layer_inv = copy.deepcopy(base_layer)

    x_data = torch.randn(2, 16, 32, dtype=torch.float32)
    grad_out = torch.randn_like(x_data)

    out_ref, xgrad_ref, grads_ref = _run_step(layer_ref, x_data, grad_out, mode="ref")
    out_std, xgrad_std, grads_std = _run_step(layer_std, x_data, grad_out, mode="std_tier2")
    out_inv, xgrad_inv, grads_inv = _run_step(layer_inv, x_data, grad_out, mode="inv_tier2")

    # 1. Exact call-count proof: standard TIER_2 recomputes MLP (2x), inverted TIER_2 recomputes ONLY Attention (2x).
    assert layer_ref.self_attn.call_count == 1
    assert layer_ref.mlp.call_count == 1

    assert layer_std.self_attn.call_count == 1
    assert layer_std.mlp.call_count == 2

    assert layer_inv.self_attn.call_count == 2
    assert layer_inv.mlp.call_count == 1

    # 2. Forward output parity.
    assert torch.allclose(out_std, out_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(out_inv, out_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(out_inv, out_std, atol=1e-6, rtol=1e-5)

    # 3. Input gradient parity.
    assert xgrad_ref is not None and xgrad_std is not None and xgrad_inv is not None
    assert torch.allclose(xgrad_std, xgrad_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(xgrad_inv, xgrad_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(xgrad_inv, xgrad_std, atol=1e-6, rtol=1e-5)

    # 4. Every trainable LoRA parameter receives identical non-zero gradients (zero dropped grads).
    trainable_names = {name for name, p in base_layer.named_parameters() if p.requires_grad}
    assert len(trainable_names) == 14  # 7 LoRA projections x (lora_a, lora_b)
    assert set(grads_ref.keys()) == trainable_names
    assert set(grads_std.keys()) == trainable_names
    assert set(grads_inv.keys()) == trainable_names
    for name in sorted(trainable_names):
        assert grads_inv[name].abs().max().item() > 0.0, f"Dropped gradient for {name}"
        assert torch.allclose(grads_inv[name], grads_ref[name], atol=1e-6, rtol=1e-5), f"Ref mismatch on {name}"
        assert torch.allclose(grads_inv[name], grads_std[name], atol=1e-6, rtol=1e-5), f"Std mismatch on {name}"


def test_inverted_tier2_frozen_input_embedding_boundary_zero_dropped_grads():
    """Layer-0 frozen-embedding boundary (hidden_states.requires_grad=False) still propagates all LoRA grads."""
    torch.manual_seed(7)
    layer_ref = _SyntheticGlimmerDecoderLayer(hidden_size=32, intermediate_size=64, num_heads=4, rank=4)
    layer_inv = copy.deepcopy(layer_ref)

    x_data = torch.randn(2, 12, 32, dtype=torch.float32)
    grad_out = torch.randn_like(x_data)

    out_ref, xgrad_ref, grads_ref = _run_step(layer_ref, x_data, grad_out, mode="ref", input_requires_grad=False)
    out_inv, xgrad_inv, grads_inv = _run_step(layer_inv, x_data, grad_out, mode="inv_tier2", input_requires_grad=False)

    assert xgrad_ref is None and xgrad_inv is None
    assert layer_inv.self_attn.call_count == 2
    assert layer_inv.mlp.call_count == 1
    assert torch.allclose(out_inv, out_ref, atol=1e-6, rtol=1e-5)
    assert set(grads_inv.keys()) == set(grads_ref.keys())
    for name in sorted(grads_ref):
        assert grads_inv[name].abs().max().item() > 0.0
        assert torch.allclose(grads_inv[name], grads_ref[name], atol=1e-6, rtol=1e-5)


def test_inverted_tier2_flag_default_off_and_laminar_dp_cost_bytes(monkeypatch):
    """Flag defaults to False (incumbent unchanged); when enabled, Laminar DP prices cheap Attention-only recompute."""
    # Realistic 52-layer dense LoRA calibration where Attention activations are ~350 MiB and MLP ~450 MiB,
    # under an HBM budget where full TIER_1 does not fit on all layers (offload disabled to isolate TIER_2).
    reading = CalibrationReading(
        peak=64 * GIB,
        head_phase_peak=62 * GIB,
        backward_peak=64 * GIB,
        layer_t0_bytes=1250 * MIB,
        layer_t1_bytes=850 * MIB,  # delta_t1 = 800 MiB (350 MiB Attn + 450 MiB MLP)
        layer_t2_bytes=400 * MIB,  # delta_t2_attn = 350 MiB
        layer_input_bytes=50 * MIB,
        reserved_peak=66 * GIB,
        non_torch_bytes=2 * GIB,
        base_alloc_bytes=56 * GIB,
        cal_tokens=8192,
        total_device_bytes=110 * GIB,
        layer_offload_bytes=0,
        host_offload_budget_bytes=0,
    )

    monkeypatch.setenv("HALO_TAPE_SAC_OFFLOAD", "0")
    monkeypatch.setenv("HALO_TAPE_SAC_LAMINAR_DP", "1")
    monkeypatch.delenv("HALO_MUSE_GLIMMER_INVERTED_TIER2", raising=False)
    assert not muse_glimmer_inverted_tier2_env_enabled()

    plan_default = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_INVERTED_TIER2", "0")
    assert not muse_glimmer_inverted_tier2_env_enabled()
    plan_zero = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)
    assert plan_zero == plan_default

    # Verify _tier2_profile reflects MLP-retained bytes & low Attention-only recompute cost when inverted.
    delta_t1 = reading.layer_t1_bytes - reading.layer_input_bytes
    d_std, v_std = _tier2_profile(reading, delta_t1=delta_t1, v_attn=0.24, v_t1=0.97, inverted_tier2=False)
    d_inv, v_inv = _tier2_profile(reading, delta_t1=delta_t1, v_attn=0.24, v_t1=0.97, inverted_tier2=True)
    assert d_std == 350 * MIB
    assert d_inv == 500 * MIB  # 450 MiB MLP + 50 MiB Attn checkpoint boundary (< 800 MiB delta_t1)
    assert v_std == pytest.approx(0.24)
    assert v_inv == pytest.approx(0.73)  # Saves 73% of layer work (all MLP GEMMs), recomputing only 24% Attention

    # With HALO_MUSE_GLIMMER_INVERTED_TIER2=1, Laminar DP adopts inverted TIER_2 within budget and beats standard cost.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_INVERTED_TIER2", "1")
    assert muse_glimmer_inverted_tier2_env_enabled()
    plan_inv = resolve_tape_sac_plan(reading, num_layers=52, is_ep=False)

    assert len(plan_inv.tiers) == 52
    assert plan_inv.predicted_peak_bytes <= plan_inv.budget_bytes
    assert plan_inv.counts[2] > 0  # Selects inverted TIER_2 layers
    assert LayerTier.TIER_2 in plan_inv.tiers

    # Compare total recompute cost under the respective TIER_2 cost models.
    def _recompute_cost(plan, v_t2: float) -> float:
        n0, n1, n2, nf = plan.counts
        return n0 * 0.0 + n1 * (1.0 - 0.97) + n2 * (1.0 - v_t2) + nf * 1.0

    cost_std = _recompute_cost(plan_default, v_std)
    cost_inv = _recompute_cost(plan_inv, v_inv)
    assert cost_inv < cost_std - 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
