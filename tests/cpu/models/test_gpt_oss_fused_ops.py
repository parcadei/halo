#!/usr/bin/env python
"""Unit tests for GptOss Phase A/B optimizations: fused MoE bias+GLU/unpermute/wire-pad, aux-loss-aware compacted
FLCE, single-pass sink-rescaled attention, half-width RoPE, TP2 QKV grad-sum coalescing, DeepEP combine GC drop,
and deferred single-group EP expert gradient division."""

from __future__ import annotations

import ast
import copy
import functools
import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from transformers import GptOssConfig, GptOssForCausalLM, TrainerCallback
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention as fa_integ
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

try:
    from halo.optimizers import adamw_bf16
    from halo.optimizers.adamw_bf16 import (
        _BLOCKS_PER_PROGRAM,
        AdamWBF16,
        _cached_param_index,
        _fused_update,
        _launch_tables,
        _select_pipeline_start_idx,
        _StaticChunkLayout,
        flush_all_pipelined_optimizers,
        wait_for_pipelined_layer,
    )
except ImportError:
    adamw_bf16 = None
    _BLOCKS_PER_PROGRAM = None
    AdamWBF16 = None
    _cached_param_index = None
    _fused_update = None
    _launch_tables = None
    _select_pipeline_start_idx = None
    _StaticChunkLayout = None
    flush_all_pipelined_optimizers = None
    wait_for_pipelined_layer = None

from halo.callbacks import gradient_checkpointing_plan as gc_plan_cb
from halo.callbacks.gradient_checkpointing_plan import (
    AutoTapeSACCallback,
    MemoryReader,
    StepMemoryProbe,
    step_memory_across_ranks_additive,
)
from halo.callbacks.model_flops import _is_expert_param
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.checkpoint.tools.ep_shard_merge import group_expert_weights
from halo.distributed.context_parallel.families import GptOssUlyssesAttention
from halo.distributed.expert_parallel import config as ep_cfg_mod
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.families import gptoss_sonic_moe
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.gptoss_sonic_moe import (
    GptOssSonicExpertFFN,
    _ref_varlen_k,
    _ref_varlen_m,
    build_lpt_schedule,
    verify_quack_distinct_buffer_parity,
)
from halo.distributed.expert_parallel.moe_layer import grad_sync as moe_grad_sync
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.fsdp import (
    EP_LAYERS_PER_UNIT,
    EP_UNIT_MAX_BYTES,
    LAYERS_PER_UNIT,
    IdentityParamSet,
    _configure_zero2_forward_prefetch,
    _layer_units,
    layers_per_shard_group,
)
from halo.distributed.tensor_parallel import local_linears, parallelize_attention
from halo.kernels import fused_grad_norm
from halo.kernels import gptoss_quack_epilogue as qe
from halo.kernels.fused_add_rmsnorm import fused_add_rmsnorm, fused_add_rmsnorm_eager
from halo.kernels.fused_grad_norm import _build_norm_index_table, accumulate_direct_grad_norm_sq, fused_grad_norm_sq
from halo.kernels.gptoss_linear_ce import (
    CP_HEAD_CHUNK_BUDGET_BYTES,
    _scale_tensor_inplace_fp32,
    big_chunk_ce_rows,
    big_chunk_linear_cross_entropy_sum,
)
from halo.kernels.gptoss_moe_fused import (
    GptOssFusedGluBiasPacked,
    GptOssFusedGluBiasSplit,
    GptOssGatherPermute,
    GptOssWeightedUnpermuteBias,
    _seg_num_splits,
    pad_last_dim_zero,
    segmented_sum_by_offs,
)
from halo.kernels.gptoss_rope import apply_gptoss_half_rope_qk
from halo.kernels.gptoss_sink_rescale import sink_rescale_fwd, sink_rescale_grad_s
from halo.kernels.moe_route_sort import sort_routing_by_expert_sonic, sort_routing_by_expert_with_dest
from halo.models import cuda_graph_blocks
from halo.models import gradient_checkpointing_plan as gc_plan
from halo.models.attention.gpt_oss_sinks import _wrap_hopper_flash_entry
from halo.models.families import gpt_oss as gpt_oss_family
from halo.models.families.gpt_oss import (
    UPSTREAM_GPT_OSS_ATTENTION_FORWARD,
    apply_gpt_oss_patches,
    compute_compacted_flce_loss,
    compute_gpt_oss_aux_loss,
)
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    AUTO_TAPESAC_DENSE_BUDGET_FRACTION,
    AUTO_TAPESAC_EP_BUDGET_FRACTION,
    AUTO_TAPESAC_MAX_FRAG_OVERHEAD_FRACTION,
    CHECKPOINTING_OFF,
    StepMemory,
    apply_continuous_checkpointing_policy,
    checkpointed_layer_count,
    continuous_checkpoint_indices,
    plan_budget_bytes_for_fraction,
    predict_continuous_peak,
    predict_peak,
    resolve_continuous_policy,
)
from halo.models.moe.expert_layout import to_hub_expert_tensors
from halo.models.moe.family_specs import GPT_OSS
from halo.optimizers.stochastic_rounding import sr_param_index
from halo.trainers.parallelism import grad_clipping as gc_mod
from halo.trainers.parallelism import grad_sync as trainer_grad_sync
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.distributed import fake_process_group_mesh
from tests.common.repo import REPO_ROOT


def _tiny_gptoss_config(**overrides) -> GptOssConfig:
    defaults = {
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "vocab_size": 64,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "full_attention"],
        "output_router_logits": True,
        "router_aux_loss_coef": 0.05,
    }
    defaults.update(overrides)
    if "layer_types" not in overrides:
        n_layers = defaults["num_hidden_layers"]
        defaults["layer_types"] = [("sliding_attention" if i % 2 == 0 else "full_attention") for i in range(n_layers)]
    return GptOssConfig(**defaults)


def _reference_gptoss_glu(gate: torch.Tensor, up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0):
    gate_c = gate.clamp(max=limit)
    up_c = up.clamp(min=-limit, max=limit)
    return (up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))


# ---------------------------------------------------------------------------
# 1. Fused GptOss MoE GLU + bias + segmented d_bias + weighted unpermute + wire padding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("bias_mode", ["trainable", "frozen", "none"])
def test_gptoss_fused_glu_bias_packed_matches_reference_with_empty_experts(dtype, bias_mode):
    torch.manual_seed(7)
    num_experts, width = 5, 24
    # Experts 1 and 4 are intentionally empty to verify exact 0.0 d_bias emission.
    counts = [6, 0, 9, 4, 0]
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    eids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.long), torch.tensor(counts))
    n_rows = int(offs[-1].item())

    raw_gu = (torch.randn(n_rows, 2 * width) * 5.0).to(dtype)
    raw_bias = (torch.randn(num_experts, 2 * width) * 1.5).to(dtype) if bias_mode != "none" else None
    cotangent = torch.randn(n_rows, width).to(dtype)

    gu = raw_gu.clone().requires_grad_(True)
    bias = None if raw_bias is None else raw_bias.clone().requires_grad_(bias_mode == "trainable")
    out = GptOssFusedGluBiasPacked.apply(gu, bias, eids, offs, 1.702, 7.0)
    out.backward(cotangent)

    ref_gu = raw_gu.clone().requires_grad_(True)
    ref_bias = None if raw_bias is None else raw_bias.clone().requires_grad_(bias_mode == "trainable")
    ref_in = ref_gu + ref_bias.index_select(0, eids) if ref_bias is not None else ref_gu
    ref_gate, ref_up = ref_in.chunk(2, dim=-1)
    ref_out = _reference_gptoss_glu(ref_gate.float(), ref_up.float()).to(dtype)
    ref_out.backward(cotangent)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(gu.grad, ref_gu.grad, rtol=rtol, atol=atol)
    if bias_mode == "trainable":
        assert bias.grad is not None
        torch.testing.assert_close(bias.grad, ref_bias.grad, rtol=rtol, atol=atol)
        assert torch.count_nonzero(bias.grad[1]) == 0 and torch.count_nonzero(bias.grad[4]) == 0
    elif bias_mode == "frozen":
        assert bias.grad is None


def test_gptoss_fused_glu_bias_split_matches_reference():
    torch.manual_seed(11)
    num_experts, width = 4, 16
    counts = [5, 0, 7, 3]
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    eids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.long), torch.tensor(counts))
    n_rows = int(offs[-1].item())

    g0 = torch.randn(n_rows, width) * 4.0
    u0 = torch.randn(n_rows, width) * 4.0
    gb0 = torch.randn(num_experts, width)
    ub0 = torch.randn(num_experts, width)
    cotangent = torch.randn(n_rows, width)

    g, u = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    gb, ub = gb0.clone().requires_grad_(True), ub0.clone().requires_grad_(True)
    out = GptOssFusedGluBiasSplit.apply(g, u, gb, ub, eids, offs, 1.702, 7.0)
    out.backward(cotangent)

    rg, ru = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    rgb, rub = gb0.clone().requires_grad_(True), ub0.clone().requires_grad_(True)
    ref_out = _reference_gptoss_glu(rg + rgb.index_select(0, eids), ru + rub.index_select(0, eids))
    ref_out.backward(cotangent)

    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g.grad, rg.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(u.grad, ru.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gb.grad, rgb.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ub.grad, rub.grad, rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(gb.grad[1]) == 0 and torch.count_nonzero(ub.grad[1]) == 0


@pytest.mark.parametrize("wire_hidden", [24, 32], ids=["exact", "padded_tail"])
@pytest.mark.parametrize("has_bias", [True, False], ids=["with_bias", "no_bias"])
@pytest.mark.parametrize("weight_grad", [True, False], ids=["weight_grad", "frozen_weight"])
def test_gptoss_weighted_unpermute_bias_and_wire_padding_parity(wire_hidden, has_bias, weight_grad):
    torch.manual_seed(19)
    n_tokens, top_k, num_experts, hidden = 10, 2, 4, 24
    assignments = torch.randint(0, num_experts, (n_tokens, top_k))
    # Force expert 2 to be empty.
    assignments = torch.where(assignments == 2, torch.zeros_like(assignments), assignments)
    raw_weights = F.softmax(torch.randn(n_tokens, top_k), dim=-1)

    flat_e = assignments.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_eids = flat_e[order]
    sorted_tok = order // top_k
    sorted_w0 = raw_weights.reshape(-1)[order]
    counts = torch.bincount(sorted_eids, minlength=num_experts)
    offs = counts.to(torch.int32).cumsum(0)
    n_sorted = sorted_tok.numel()

    inv_map = torch.full((n_tokens, top_k), n_sorted, dtype=torch.long)
    seen = [0] * n_tokens
    for j, tok in enumerate(sorted_tok.tolist()):
        inv_map[tok, seen[tok]] = j
        seen[tok] += 1

    down0 = torch.randn(n_sorted, hidden)
    bias0 = torch.randn(num_experts, hidden) if has_bias else None
    cotangent = torch.randn(n_tokens, wire_hidden)
    # Put non-zero garbage in the padded tail to prove backward ignores cols >= hidden.
    if wire_hidden > hidden:
        cotangent[:, hidden:] = 1234.5

    down = down0.clone().requires_grad_(True)
    bias = None if bias0 is None else bias0.clone().requires_grad_(True)
    w = sorted_w0.clone().requires_grad_(weight_grad)
    out = GptOssWeightedUnpermuteBias.apply(down, bias, w, sorted_tok, sorted_eids, offs, inv_map, wire_hidden)
    out.backward(cotangent)

    r_down = down0.clone().requires_grad_(True)
    r_bias = None if bias0 is None else bias0.clone().requires_grad_(True)
    r_w = sorted_w0.clone().requires_grad_(weight_grad)
    y = r_down if r_bias is None else r_down + r_bias.index_select(0, sorted_eids)
    ref_out = torch.zeros(n_tokens, hidden)
    ref_out.index_add_(0, sorted_tok, y * r_w.unsqueeze(-1))
    ref_out.backward(cotangent[:, :hidden])

    assert out.shape == (n_tokens, wire_hidden)
    torch.testing.assert_close(out[:, :hidden], ref_out, rtol=1e-5, atol=1e-5)
    if wire_hidden > hidden:
        assert torch.count_nonzero(out[:, hidden:]) == 0
    torch.testing.assert_close(down.grad, r_down.grad, rtol=1e-5, atol=1e-5)
    if has_bias:
        torch.testing.assert_close(bias.grad, r_bias.grad, rtol=1e-5, atol=1e-5)
        assert torch.count_nonzero(bias.grad[2]) == 0
    if weight_grad:
        torch.testing.assert_close(w.grad, r_w.grad, rtol=1e-5, atol=1e-5)
    else:
        assert w.grad is None


def test_gptoss_gather_permute_wire_padding_and_segmented_sum_empty():
    torch.manual_seed(23)
    n_tokens, top_k, hidden, wire_hidden = 8, 2, 20, 32
    sorted_tok = torch.tensor([0, 2, 2, 5, 7, 1, 3, 6], dtype=torch.long)
    n_sorted = sorted_tok.numel()
    inv_map = torch.full((n_tokens, top_k), n_sorted, dtype=torch.long)
    seen = [0] * n_tokens
    for j, tok in enumerate(sorted_tok.tolist()):
        inv_map[tok, seen[tok]] = j
        seen[tok] += 1

    wire_in = torch.randn(n_tokens, wire_hidden)
    wire_in[:, hidden:] = 99.0
    cotangent = torch.randn(n_sorted, hidden)

    x = wire_in.clone().requires_grad_(True)
    gathered = GptOssGatherPermute.apply(x, sorted_tok, inv_map, hidden)
    gathered.backward(cotangent)

    rx = wire_in[:, :hidden].clone().requires_grad_(True)
    ref = rx.index_select(0, sorted_tok)
    ref.backward(cotangent)

    torch.testing.assert_close(gathered, ref, rtol=0, atol=0)
    assert x.grad.shape == (n_tokens, wire_hidden)
    torch.testing.assert_close(x.grad[:, :hidden], rx.grad, rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(x.grad[:, hidden:]) == 0

    empty = segmented_sum_by_offs(torch.empty(0, 8), torch.zeros(3, dtype=torch.int32))
    assert empty.shape == (3, 8) and torch.count_nonzero(empty) == 0


def test_gather_expert_tensors_unpacks_packed_gmm_to_exact_hub_interleaving():
    torch.manual_seed(29)
    experts, hidden, inter = 4, 16, 12
    orig_gu = torch.randn(experts, hidden, 2 * inter)
    orig_gb = torch.randn(experts, 2 * inter)
    orig_down = torch.randn(experts, inter, hidden)
    orig_db = torch.randn(experts, hidden)

    packed_gu = torch.cat((orig_gu[..., ::2], orig_gu[..., 1::2]), dim=-1).contiguous()
    packed_gb = torch.cat((orig_gb[..., ::2], orig_gb[..., 1::2]), dim=-1).contiguous()

    stub = SimpleNamespace(
        ep_config=SimpleNamespace(process_group=None, dispatch_ep_group=None, ep_size=1),
        expert_tp_size=1,
        expert_tp_group=None,
        EXPERT_TP_SHARD_DIMS=EPGatherMixin.EXPERT_TP_SHARD_DIMS,
    )
    gathered = EPGatherMixin.gather_expert_tensors(
        stub,
        {
            "gate_up_proj_gmm": packed_gu,
            "gate_up_proj_gmm_bias": packed_gb,
            "down_proj": orig_down,
            "down_proj_bias": orig_db,
        },
    )
    assert {
        "gate_proj_gmm",
        "up_proj_gmm",
        "gate_proj_gmm_bias",
        "up_proj_gmm_bias",
        "down_proj",
        "down_proj_bias",
    } == set(gathered)
    hub = to_hub_expert_tensors(GPT_OSS.expert_layout, gathered, device="cpu")
    assert torch.equal(hub["experts.gate_up_proj"], orig_gu)
    assert torch.equal(hub["experts.gate_up_proj_bias"], orig_gb)
    assert torch.equal(hub["experts.down_proj"], orig_down)
    assert torch.equal(hub["experts.down_proj_bias"], orig_db)

    assert _is_expert_param("model.layers.0.mlp.gate_up_proj_gmm")
    assert _is_expert_param("model.layers.0.mlp.gate_up_proj_gmm_bias")
    groups, non_expert = group_expert_weights(
        {"model.layers.0.mlp.gate_up_proj_gmm": 1, "model.layers.0.mlp.gate_up_proj_gmm_bias": 2}
    )
    assert not non_expert and set(groups["model.layers.0.mlp"]) == {"gate_up_proj_gmm", "gate_up_proj_gmm_bias"}


# ---------------------------------------------------------------------------
# 2. DeepEP zero-copy pad skip + pure-add GC slot["combined"] drop
# ---------------------------------------------------------------------------


def test_deepep_pad_passes_through_pre_padded_wire_width_without_copy():
    backend = _ElasticBackend(SimpleNamespace(hidden_dim=2880))
    pre_padded = torch.randn(7, 3072, dtype=torch.bfloat16)
    assert backend._pad(pre_padded) is pre_padded
    unpadded = torch.randn(7, 2880, dtype=torch.bfloat16)
    padded = backend._pad(unpadded)
    assert padded.shape == (7, 3072) and torch.equal(padded[:, :2880], unpadded)
    assert torch.count_nonzero(padded[:, 2880:]) == 0


def test_deepep_combine_drops_gc_cache_only_on_pure_add_owner():
    class _FakeBackend:
        wire_hidden = 16
        needs_wire_pad = False

        def combine_forward(self, x, topk_weights, handle):
            return x * 2.0

        def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
            return grad_combined_x * 2.0

    disp = object.__new__(DeepEPDispatcher)
    disp._noop = False
    disp.hidden_dim = 16
    disp.backend = _FakeBackend()

    pure_owner = SimpleNamespace(_pure_add_combine_recompute=True)
    norm_owner = SimpleNamespace()
    x = torch.randn(4, 16, requires_grad=True)
    w = torch.ones(4, 2)

    scope = RecomputeScope()
    with scope:
        out_pure = disp.combine(x, w, object(), owner=pure_owner)
        out_norm = disp.combine(x, w, object(), owner=norm_owner)
    assert scope._slots[(id(pure_owner), "combine")][0]["combined"] is None
    assert scope._slots[(id(pure_owner), "combine")][0]["combined_meta"] == (
        out_pure.shape,
        out_pure.dtype,
        out_pure.device,
    )
    assert torch.equal(scope._slots[(id(norm_owner), "combine")][0]["combined"], out_norm.detach())

    with scope:
        replay_pure = disp.combine(x, w, object(), owner=pure_owner)
        replay_norm = disp.combine(x, w, object(), owner=norm_owner)
    assert replay_pure.shape == out_pure.shape and torch.count_nonzero(replay_pure) == 0
    assert torch.equal(replay_norm, out_norm.detach())


# ---------------------------------------------------------------------------
# 3. Aux-loss-aware compacted FLCE on GptOssForCausalLM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["partial_ignore", "all_valid", "all_ignore", "shift_labels"])
@pytest.mark.parametrize("use_num_items", [False, True], ids=["mean", "num_items"])
def test_compacted_flce_loss_matches_standard_ce_autograd(case, use_num_items):
    torch.manual_seed(31)
    batch, seq, hidden, vocab = 2, 12, 16, 40
    h0 = torch.randn(batch, seq, hidden)
    w0 = torch.randn(vocab, hidden) * 0.2
    labels = torch.randint(0, vocab, (batch, seq))
    if case == "partial_ignore":
        labels[:, :5] = -100
        labels[1, -2:] = -100
    elif case == "all_ignore":
        labels.fill_(-100)

    shift_labels = None
    if case == "shift_labels":
        shift_labels = F.pad(labels, (0, 1), value=-100)[:, 1:].contiguous()
        labels_arg = None
    else:
        labels_arg = labels

    valid_count = int(((shift_labels if shift_labels is not None else labels[:, 1:]) != -100).sum().item())
    num_items = torch.tensor(max(valid_count + 3, 1)) if use_num_items else None

    h = h0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    loss, acc = compute_compacted_flce_loss(
        h,
        w,
        labels=labels_arg,
        shift_labels=shift_labels,
        num_items_in_batch=num_items,
        return_token_accuracy=True,
    )
    loss.backward()

    rh = h0.clone().requires_grad_(True)
    rw = w0.clone().requires_grad_(True)
    logits = F.linear(rh, rw).float()
    if shift_labels is not None:
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = shift_labels.reshape(-1)
    else:
        flat_logits = logits[:, :-1, :].reshape(-1, vocab)
        flat_targets = labels[:, 1:].reshape(-1)
    if valid_count == 0:
        ref_loss = (flat_logits.sum() * 0.0) + (rw.sum() * 0.0)
        ref_acc = torch.zeros(())
    else:
        ce_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100, reduction="sum")
        ref_loss = ce_sum / (num_items.float() if num_items is not None else float(valid_count))
        valid_mask = flat_targets != -100
        ref_acc = (flat_logits.argmax(dim=-1)[valid_mask] == flat_targets[valid_mask]).float().mean()
    ref_loss.backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc, ref_acc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h.grad, rh.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w.grad, rw.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seq", [0, 1])
def test_compacted_flce_without_next_token_keeps_both_gradients(seq):
    hidden = torch.ones(2, seq, 4, requires_grad=True)
    weight = torch.ones(8, 4, requires_grad=True)
    loss, accuracy = compute_compacted_flce_loss(
        hidden, weight, labels=torch.zeros(2, seq, dtype=torch.long), return_token_accuracy=True
    )
    loss.backward()
    assert loss == 0 and accuracy == 0
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_gpt_oss_causal_lm_patch_computes_aux_loss_and_skips_logits(monkeypatch):
    apply_gpt_oss_patches()
    torch.manual_seed(37)
    cfg = _tiny_gptoss_config()
    model = GptOssForCausalLM(cfg)
    ref_model = copy.deepcopy(model)
    model.train()
    ref_model.train()

    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    labels = ids.clone()
    labels[:, :4] = -100
    mask = torch.ones_like(ids)

    # Without Liger stamp, non-Liger callers still receive full logits.
    non_liger_out = ref_model(input_ids=ids, attention_mask=mask, labels=labels, output_router_logits=True)
    assert non_liger_out.logits is not None and non_liger_out.aux_loss is not None
    non_liger_out.loss.backward()

    # With Liger stamp and forced FLCE eligibility on CPU, verify logits=None + exact loss/aux_loss/grads.
    model.config._halo_liger_applied_config = {"rms_norm": True, "cross_entropy": True}
    monkeypatch.setattr(gpt_oss_family, "_uses_fused_ce", lambda *a, **k: True)
    fused_out = model(
        input_ids=ids, attention_mask=mask, labels=labels, output_router_logits=True, return_token_accuracy=True
    )
    assert fused_out.logits is None
    assert fused_out.aux_loss is not None
    assert fused_out.get("token_accuracy") is not None
    torch.testing.assert_close(fused_out.aux_loss, non_liger_out.aux_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_out.loss, non_liger_out.loss, rtol=1e-5, atol=1e-5)
    fused_out.loss.backward()
    for (name, p), (_, rp) in zip(model.named_parameters(), ref_model.named_parameters(), strict=True):
        if rp.grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, rp.grad, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Single-pass sink-rescaled attention math, -inf guard, and FA wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["dense", "varlen"])
def test_sink_rescale_exact_forward_backward_and_neg_inf_guard(layout):
    torch.manual_seed(41)
    batch, seq, heads, dim = (2, 8, 4, 16) if layout == "dense" else (1, 10, 4, 16)
    scale = dim**-0.5

    q0 = torch.randn(batch, seq, heads, dim)
    k0 = torch.randn(batch, seq, heads, dim)
    v0 = torch.randn(batch, seq, heads, dim)
    s0 = torch.randn(heads) * 1.5
    cotangent = torch.randn(batch, seq, heads, dim)

    # Exact reference: attention with an extra sink column [scores, s_h] and zero value.
    rq, rk, rv = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    rs = s0.clone().requires_grad_(True)
    scores = torch.einsum("bshd,bthd->bhst", rq, rk) * scale
    causal_mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.view(1, 1, seq, seq), float("-inf"))
    sink_col = rs.view(1, heads, 1, 1).expand(batch, heads, seq, 1)
    full_probs = F.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
    ref_out = torch.einsum("bhst,bthd->bshd", full_probs, rv)
    ref_out.backward(cotangent)

    # Mock FlashAttnFunc implementing exact sinkless forward + exact FlashAttention backward formula.
    class _MockFlashFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, softmax_scale, causal):
            if q.ndim == 3:
                q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            else:
                q4, k4, v4 = q, k, v
            sc = torch.einsum("bshd,bthd->bhst", q4, k4) * softmax_scale
            if causal:
                m = torch.triu(torch.ones(q4.shape[1], k4.shape[1], dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(m.view(1, 1, q4.shape[1], k4.shape[1]), float("-inf"))
            lse = torch.logsumexp(sc, dim=-1).float()
            p = torch.exp(sc - lse.unsqueeze(-1))
            out4 = torch.einsum("bhst,bthd->bshd", p, v4)
            out = out4.squeeze(0) if q.ndim == 3 else out4
            lse_ret = lse.squeeze(0) if q.ndim == 3 else lse
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.save_for_backward(q, k, v, out, lse_ret)
            return out

        @staticmethod
        def backward(ctx, dout):
            q, k, v, out, lse = ctx.saved_tensors
            is_varlen = q.ndim == 3
            q4, k4, v4 = (q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)) if is_varlen else (q, k, v)
            out4, dout4 = (out.unsqueeze(0), dout.unsqueeze(0)) if is_varlen else (out, dout)
            lse3 = lse.unsqueeze(0) if is_varlen else lse
            sc = torch.einsum("bshd,bthd->bhst", q4, k4) * ctx.softmax_scale
            if ctx.causal:
                m = torch.triu(torch.ones(q4.shape[1], k4.shape[1], dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(m.view(1, 1, q4.shape[1], k4.shape[1]), float("-inf"))
            p = torch.exp(sc - lse3.unsqueeze(-1))
            dv4 = torch.einsum("bhst,bshd->bthd", p, dout4)
            dp = torch.einsum("bshd,bthd->bhst", dout4, v4)
            d_vec = (dout4 * out4).sum(dim=-1).transpose(1, 2).unsqueeze(-1)
            da = p * (dp - d_vec)
            dq4 = torch.einsum("bhst,bthd->bshd", da, k4) * ctx.softmax_scale
            dk4 = torch.einsum("bhst,bshd->bthd", da, q4) * ctx.softmax_scale
            if is_varlen:
                return dq4.squeeze(0), dk4.squeeze(0), dv4.squeeze(0), None, None
            return dq4, dk4, dv4, None, None

    def _mock_entry(q, k, v, softmax_scale=None, causal=False):
        scale_val = q.shape[-1] ** (-0.5) if softmax_scale is None else softmax_scale
        return _MockFlashFunc.apply(q, k, v, scale_val, causal)

    wrapped = _wrap_hopper_flash_entry(_mock_entry, _MockFlashFunc)
    assert wrapped is not None and "s_aux" in inspect.signature(wrapped).parameters

    q = (q0.squeeze(0) if layout == "varlen" else q0).clone().requires_grad_(True)
    k = (k0.squeeze(0) if layout == "varlen" else k0).clone().requires_grad_(True)
    v = (v0.squeeze(0) if layout == "varlen" else v0).clone().requires_grad_(True)
    s = s0.clone().requires_grad_(True)
    out = wrapped(q, k, v, softmax_scale=scale, causal=True, s_aux=s)
    out.backward(cotangent.squeeze(0) if layout == "varlen" else cotangent)

    out_4d = out.unsqueeze(0) if layout == "varlen" else out
    torch.testing.assert_close(out_4d, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.grad.unsqueeze(0) if layout == "varlen" else q.grad, rq.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k.grad.unsqueeze(0) if layout == "varlen" else k.grad, rk.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v.grad.unsqueeze(0) if layout == "varlen" else v.grad, rv.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s.grad, rs.grad, rtol=1e-5, atol=1e-5)

    # -inf LSE row guard: even if raw O contains NaN on an empty/masked row, O_sink = 0, lse_sink = s, ds finite.
    nan_o = torch.full((1, 2, heads, dim), float("nan"))
    neg_inf_lse = torch.full((1, heads, 2), float("-inf"), dtype=torch.float32)
    o_sink, lse_sink = sink_rescale_fwd(nan_o, neg_inf_lse, s0)
    assert torch.isfinite(o_sink).all() and torch.count_nonzero(o_sink) == 0
    torch.testing.assert_close(lse_sink, s0.view(1, heads, 1).expand_as(lse_sink))
    ds_empty = sink_rescale_grad_s(torch.ones_like(o_sink), o_sink, lse_sink, s0)
    assert torch.isfinite(ds_empty).all() and torch.count_nonzero(ds_empty) == 0


# ---------------------------------------------------------------------------
# 5. Half-width RoPE (Q + K fused) fwd/bwd parity
# ---------------------------------------------------------------------------


def test_gptoss_half_width_rope_qk_matches_split_halves_autograd():
    torch.manual_seed(43)
    batch, seq, n_qh, n_kh, head_dim = 2, 16, 8, 2, 16
    q0 = torch.randn(batch, seq, n_qh, head_dim)
    k0 = torch.randn(batch, seq, n_kh, head_dim)
    cos = torch.randn(batch, seq, 1, head_dim // 2)
    sin = torch.randn(batch, seq, 1, head_dim // 2)
    gq, gk = torch.randn_like(q0), torch.randn_like(k0)

    q, k = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    oq, ok = apply_gptoss_half_rope_qk(q, k, cos, sin)
    (oq * gq).sum().add((ok * gk).sum()).backward()

    rq, rk = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    roq = GptOssUlyssesAttention._rotate_split_halves(rq, cos, sin)
    rok = GptOssUlyssesAttention._rotate_split_halves(rk, cos, sin)
    (roq * gq).sum().add((rok * gk).sum()).backward()

    torch.testing.assert_close(oq, roq, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ok, rok, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(q.grad, rq.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(k.grad, rk.grad, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. TP2 QKV single SumGradAcrossGroup coalescing equivalence
# ---------------------------------------------------------------------------


def test_tp2_gptoss_qkv_uses_single_sum_grad_across_group(monkeypatch):
    torch.manual_seed(47)
    cfg = _tiny_gptoss_config(num_hidden_layers=1)
    model = GptOssForCausalLM(cfg)
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.sinks.normal_(0.0, 0.25)
    ref_attn = copy.deepcopy(attn)

    calls: list[int] = []

    class _CountingSumGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, group):
            calls.append(1)
            return x

        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0, None

    with fake_process_group_mesh(rank=0, world_size=2) as tp_mesh:
        # FakeProcessGroup scatters are no-ops, leaving default src_data_rank=0 receive buffers uninitialized (NaN).
        monkeypatch.setattr(
            local_linears,
            "distribute_tensor",
            functools.partial(local_linears.distribute_tensor, src_data_rank=None),
        )
        parallelize_attention._parallelize_or_raise(
            attn, tp_mesh, parallelize_attention._attention_tp_plan(attn), "gptoss"
        )
        # Reference: standard per-projection SumGradAcrossGroup (3 calls).
        for name, style in parallelize_attention._attention_tp_plan(ref_attn).items():
            local_linears.shard_linear(getattr(ref_attn, name), style, tp_mesh, name=name, sum_input_grad=True)
        # Match parallelize_attention's head-sharded sinks slice on both modules.
        local_heads = cfg.num_attention_heads // 2
        attn.sinks = nn.Parameter(attn.sinks.detach()[:local_heads].clone())
        ref_attn.sinks = nn.Parameter(ref_attn.sinks.detach()[:local_heads].clone())

        monkeypatch.setattr(local_linears, "SumGradAcrossGroup", _CountingSumGrad)
        monkeypatch.setattr(
            local_linears,
            "SumAcrossGroup",
            type(
                "_NoopSum",
                (torch.autograd.Function,),
                {"forward": staticmethod(lambda ctx, x, g: x), "backward": staticmethod(lambda ctx, g: (g, None))},
            ),
        )

        x0 = torch.randn(2, 6, cfg.hidden_size)
        cos = torch.ones(2, 6, cfg.head_dim // 2)
        sin = torch.zeros(2, 6, cfg.head_dim // 2)

        x = x0.clone().requires_grad_(True)
        calls.clear()
        out, _ = attn(hidden_states=x, position_embeddings=(cos, sin), attention_mask=None)
        out.sum().backward()
        assert len(calls) == 1, f"Expected 1 coalesced SumGradAcrossGroup call, got {len(calls)}"

        rx = x0.clone().requires_grad_(True)
        calls.clear()
        ref_out, _ = ref_attn(hidden_states=rx, position_embeddings=(cos, sin), attention_mask=None)
        ref_out.sum().backward()
        assert len(calls) == 3

        assert torch.isfinite(out).all() and torch.isfinite(ref_out).all()
        assert torch.isfinite(x.grad).all() and torch.isfinite(rx.grad).all()
        torch.testing.assert_close(out, ref_out, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(x.grad, rx.grad, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Deferred single-group EP expert gradient division + AdamWBF16 bit-exactness
# ---------------------------------------------------------------------------


@pytest.mark.skipif(AdamWBF16 is None, reason="triton not installed on host")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("with_clip_scale", [False, True], ids=["no_clip", "with_clip"])
def test_adamw_bf16_deferred_grad_divisor_is_bit_exact(dtype, with_clip_scale):
    torch.manual_seed(53)
    divisor = 8.0
    p_exp0 = torch.randn(32, dtype=dtype)
    p_den0 = torch.randn(32, dtype=dtype)
    g_exp0 = (torch.randn(32) * 3.0).to(dtype)
    g_den0 = (torch.randn(32) * 3.0).to(dtype)
    clip = torch.tensor(0.37, dtype=torch.float32) if with_clip_scale else None

    # Deferred path: expert grad left un-divided, divisor folded into AdamWBF16.
    p_exp = nn.Parameter(p_exp0.clone())
    p_den = nn.Parameter(p_den0.clone())
    p_exp.grad = g_exp0.clone()
    p_den.grad = g_den0.clone()
    opt = AdamWBF16([("expert", p_exp), ("dense", p_den)], lr=1e-2, use_triton=False)
    opt.defer_grad_divisor([p_exp], divisor)
    if clip is not None:
        opt.defer_grad_scale(clip)
    opt.step()

    # Reference path: in-place grad.div_(divisor), then AdamWBF16 with optional clip scale.
    rp_exp = nn.Parameter(p_exp0.clone())
    rp_den = nn.Parameter(p_den0.clone())
    rp_exp.grad = g_exp0.clone()
    rp_den.grad = g_den0.clone()
    rp_exp.grad.div_(divisor)
    ref_opt = AdamWBF16([("expert", rp_exp), ("dense", rp_den)], lr=1e-2, use_triton=False)
    if clip is not None:
        ref_opt.defer_grad_scale(clip)
    ref_opt.step()

    assert torch.equal(p_exp.detach(), rp_exp.detach())
    assert torch.equal(p_den.detach(), rp_den.detach())
    assert torch.equal(opt.state[p_exp]["exp_avg"], ref_opt.state[rp_exp]["exp_avg"])
    assert torch.equal(opt.state[p_exp]["exp_avg_sq"], ref_opt.state[rp_exp]["exp_avg_sq"])


@pytest.mark.skipif(AdamWBF16 is None, reason="triton not installed on host")
def test_grad_sync_and_clipping_defer_expert_divide_and_scale_norm():
    class _Host(GradientSyncMixin, GradientClippingMixin):
        def __init__(self, expert: nn.Parameter, dense: nn.Parameter, optimizer, callbacks=()):
            self.model = nn.Module()
            self.model.expert = expert
            self.model.dense = dense
            self.optimizer = optimizer
            self.state = SimpleNamespace(global_step=3)
            self._ep_config = SimpleNamespace(
                sweep_reduces_across_replicas=False,
                runs_post_backward_sweep=True,
                expert_replica_group=None,
                stage_world_size=8,
                expert_tp_size=1,
                dispatch_ep_group=None,
                fp32_grad_reduce=False,
                expert_lora=None,
            )
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._pp_chain_group = None
            self.callback_handler = SimpleNamespace(callbacks=list(callbacks))

        def _top_level_model(self):
            return self.model

        def _get_sharded_expert_param_ids(self):
            return {id(self.model.expert)}

        def _get_ep_param_ids(self):
            return {id(self.model.expert)}

        def _tp_sharded_plain_param_ids(self):
            return set()

    torch.manual_seed(59)
    exp_p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    den_p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    exp_g = (torch.randn(16) * 4.0).to(torch.bfloat16)
    den_g = (torch.randn(16) * 2.0).to(torch.bfloat16)
    exp_p.grad = exp_g.clone()
    den_p.grad = den_g.clone()

    opt = AdamWBF16([("expert", exp_p), ("dense", den_p)], lr=1e-2, use_triton=False)
    host = _Host(exp_p, den_p, opt)
    host._defer_expert_divide_active = True
    host._run_deferred_grad_sweep()
    host._defer_expert_divide_active = False

    # Expert grad stayed un-divided in place, and divisor was handed to optimizer.
    assert torch.equal(exp_p.grad, exp_g)
    assert opt._grad_divisors == {id(exp_p): 8.0}

    norm = host._compute_global_grad_norm([exp_p, den_p])
    expected_norm = math.sqrt(float((exp_g.float() / 8.0).pow(2).sum().item() + den_g.float().pow(2).sum().item()))
    torch.testing.assert_close(norm.cpu(), torch.tensor(expected_norm), rtol=1e-5, atol=1e-5)

    # External callback overriding on_pre_optimizer_step blocks deferral and divides in place.
    class _ExternalRecorder(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            return control

    exp_p2 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    den_p2 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    exp_p2.grad = exp_g.clone()
    den_p2.grad = den_g.clone()
    opt2 = AdamWBF16([("expert", exp_p2), ("dense", den_p2)], lr=1e-2, use_triton=False)
    host2 = _Host(exp_p2, den_p2, opt2, callbacks=[_ExternalRecorder()])
    host2._defer_expert_divide_active = True
    host2._run_deferred_grad_sweep()
    host2._defer_expert_divide_active = False
    assert opt2._grad_divisors == {}
    assert torch.equal(exp_p2.grad, exp_g / 8.0)


# ---------------------------------------------------------------------------
# 8. Big-chunk linear cross-entropy & fused multi-tensor grad norm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("chunk_rows", [None, 3, 7], ids=["auto_single", "chunk3", "chunk7"])
@pytest.mark.parametrize("grad_scale", [1.0, 0.25], ids=["scale1", "scale025"])
def test_big_chunk_linear_ce_parity_single_and_multi_chunk(dtype, chunk_rows, grad_scale):
    torch.manual_seed(61)
    n_rows, hidden_dim, vocab = 19, 24, 48
    h0 = (torch.randn(n_rows, hidden_dim) * 0.5).to(dtype)
    w0 = (torch.randn(vocab, hidden_dim) * 0.2).to(dtype)
    targets = torch.randint(0, vocab, (n_rows,))
    targets[::4] = -100

    h = h0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    loss, pred = big_chunk_linear_cross_entropy_sum(
        h, w, targets, ignore_index=-100, want_predicted=True, chunk_rows=chunk_rows
    )
    (loss * grad_scale).backward()

    rh = h0.clone().requires_grad_(True)
    rw = w0.clone().requires_grad_(True)
    logits = F.linear(rh, rw).float()
    ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
    (ref_loss * grad_scale).backward()

    tol = (1e-5, 1e-5) if dtype is torch.float32 else (2e-2, 2e-2)
    assert loss.dtype is torch.float32 and loss.shape == ()
    torch.testing.assert_close(loss, ref_loss, rtol=tol[0], atol=tol[1])
    supervised = targets != -100
    assert torch.equal(pred[supervised], logits.argmax(dim=-1)[supervised])
    assert torch.all(pred[~supervised] == -1)
    assert h.grad.dtype is dtype and w.grad.dtype is dtype
    torch.testing.assert_close(h.grad.float(), rh.grad.float(), rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(w.grad.float(), rw.grad.float(), rtol=tol[0], atol=tol[1])


def test_big_chunk_linear_ce_edge_cases_and_budget_sizing():
    torch.manual_seed(67)
    assert big_chunk_ce_rows(201088, torch.bfloat16) == 4096
    assert big_chunk_ce_rows(201088, torch.bfloat16, budget_bytes=CP_HEAD_CHUNK_BUDGET_BYTES) == 2048

    hidden_dim, vocab = 16, 32
    w0 = torch.randn(vocab, hidden_dim) * 0.2

    # Empty batch: graph-connected zero loss and exact zero-shaped grads.
    h_empty = torch.empty((0, hidden_dim), requires_grad=True)
    w_empty = w0.clone().requires_grad_(True)
    t_empty = torch.empty((0,), dtype=torch.long)
    loss_e, pred_e = big_chunk_linear_cross_entropy_sum(h_empty, w_empty, t_empty, want_predicted=True)
    loss_e.backward()
    assert loss_e.item() == 0.0 and pred_e.numel() == 0
    assert h_empty.grad.shape == (0, hidden_dim) and torch.count_nonzero(w_empty.grad) == 0

    # All-ignored rows: zero loss, -1 predictions, zero grads.
    h_ign = torch.randn(6, hidden_dim, requires_grad=True)
    w_ign = w0.clone().requires_grad_(True)
    t_ign = torch.full((6,), -100, dtype=torch.long)
    loss_i, pred_i = big_chunk_linear_cross_entropy_sum(h_ign, w_ign, t_ign, want_predicted=True, chunk_rows=2)
    loss_i.backward()
    assert loss_i.item() == 0.0 and torch.all(pred_i == -1)
    assert torch.count_nonzero(h_ign.grad) == 0 and torch.count_nonzero(w_ign.grad) == 0

    # Frozen head / frozen hidden / no_grad eval.
    h_base = torch.randn(8, hidden_dim)
    targets = torch.randint(0, vocab, (8,))
    h_f = h_base.clone().requires_grad_(True)
    w_frozen = w0.clone().requires_grad_(False)
    loss_fh, _ = big_chunk_linear_cross_entropy_sum(h_f, w_frozen, targets, chunk_rows=3)
    loss_fh.backward()
    assert h_f.grad is not None and w_frozen.grad is None

    h_frozen = h_base.clone().requires_grad_(False)
    w_f = w0.clone().requires_grad_(True)
    loss_fw, _ = big_chunk_linear_cross_entropy_sum(h_frozen, w_f, targets, chunk_rows=3)
    loss_fw.backward()
    assert h_frozen.grad is None and w_f.grad is not None

    with torch.no_grad():
        eval_loss, eval_pred = big_chunk_linear_cross_entropy_sum(
            h_base, w0, targets, want_predicted=True, chunk_rows=3
        )
        assert not eval_loss.requires_grad
        torch.testing.assert_close(eval_loss, loss_fh.detach(), rtol=1e-6, atol=1e-6)
        assert torch.equal(eval_pred, F.linear(h_base, w0).argmax(dim=-1))

    # Mixed dtype: bf16 hidden + fp32 weight keeps each input's gradient dtype.
    h_mix = h_base.to(torch.bfloat16).requires_grad_(True)
    w_mix = w0.clone().requires_grad_(True)
    loss_m, _ = big_chunk_linear_cross_entropy_sum(h_mix, w_mix, targets, chunk_rows=3)
    loss_m.backward()
    assert h_mix.grad.dtype is torch.bfloat16 and w_mix.grad.dtype is torch.float32


def test_fused_grad_norm_table_and_invariants():
    torch.manual_seed(71)
    t_empty = torch.empty((0,), dtype=torch.bfloat16)
    t_noncontig = torch.randn(4, 6, dtype=torch.bfloat16).t()
    t_a = torch.randn(1024, dtype=torch.bfloat16)
    t_b = torch.randn(300_000, dtype=torch.bfloat16)

    index, total_programs, accepted, rejected = _build_norm_index_table([t_empty, t_noncontig, t_a, t_b])
    assert len(accepted) == 2 and len(rejected) == 2
    assert index.shape == (3, 2)
    assert index[0].tolist() == [0, 1]
    assert index[1].tolist() == [1024, 300_000]
    assert total_programs == 3

    # Empty, mixed dtypes/layouts, NaN, and Inf preservation match per-tensor fp32 squared norms.
    assert fused_grad_norm_sq([], device="cpu").item() == 0.0
    shards = [t_a, t_noncontig, torch.randn(16, dtype=torch.float32)]
    got = fused_grad_norm_sq(shards, device="cpu")
    want = sum(s.norm(dtype=torch.float32) ** 2 for s in shards)
    assert got.dtype is torch.float32 and got.shape == ()
    torch.testing.assert_close(got, want, rtol=1e-6, atol=0)

    nan_shard = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    assert torch.isnan(fused_grad_norm_sq([t_a, nan_shard], device="cpu"))
    inf_shard = torch.tensor([1.0, float("inf")], dtype=torch.bfloat16)
    assert torch.isinf(fused_grad_norm_sq([t_a, inf_shard], device="cpu"))


# ---------------------------------------------------------------------------
# 9. Static Triton 3.6.0 / int64 stride safety checks on new kernel files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "halo/kernels/gptoss_moe_fused.py",
        "halo/distributed/expert_parallel/families/gptoss_sonic_moe.py",
        "halo/kernels/gptoss_sink_rescale.py",
        "halo/kernels/gptoss_rope.py",
        "halo/kernels/gptoss_linear_ce.py",
        "halo/kernels/fused_grad_norm.py",
    ],
)
def test_new_triton_kernels_obey_int64_indexing_and_explicit_predicates(rel_path):
    source = (Path(REPO_ROOT) / rel_path).read_text(encoding="utf-8")
    assert ".to(tl.int64)" in source, f"{rel_path} must use int64 row indexing"
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in node.decorator_list):
            constexpr_names = {
                arg.arg
                for arg in node.args.args
                if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation)
            }
            for sub in ast.walk(node):
                if isinstance(sub, ast.If) and isinstance(sub.test, ast.Name):
                    assert sub.test.id in constexpr_names, (
                        f"{rel_path}:{sub.lineno} uses bare runtime `if {sub.test.id}:` inside @triton.jit"
                    )


# ---------------------------------------------------------------------------
# 10. Adaptive segmented splits, fused wire pad, zero-sync FLCE, batched aux
#     loss, zero-transpose attention, contiguous MoE metrics, FSDP2 EP units
# ---------------------------------------------------------------------------


def test_seg_num_splits_and_pad_last_dim_zero_contracts():
    assert _seg_num_splits(512, 16) == 1
    assert _seg_num_splits(1024, 16) == 1
    assert _seg_num_splits(16384, 0) == 1
    assert _seg_num_splits(16384, 16) == 32
    assert _seg_num_splits(16384, 4) == 64
    assert _seg_num_splits(16384, 64) == 16

    torch.manual_seed(73)
    x = torch.randn(5, 20, dtype=torch.bfloat16)
    assert pad_last_dim_zero(x, 20) is x
    padded = pad_last_dim_zero(x, 32)
    assert padded.shape == (5, 32) and padded.dtype is torch.bfloat16
    assert torch.equal(padded[:, :20], x)
    assert torch.count_nonzero(padded[:, 20:]) == 0

    # Non-contiguous 3D input and empty input.
    x3 = torch.randn(2, 6, 24)[:, ::2, :18]
    p3 = pad_last_dim_zero(x3, 32)
    assert p3.shape == (2, 3, 32) and torch.equal(p3[..., :18], x3) and torch.count_nonzero(p3[..., 18:]) == 0
    empty = torch.empty((0, 20), dtype=torch.bfloat16)
    p_empty = pad_last_dim_zero(empty, 32)
    assert p_empty.shape == (0, 32) and p_empty.dtype is torch.bfloat16


@pytest.mark.parametrize("wire_hidden", [24, 32], ids=["exact", "padded_tail"])
def test_gptoss_weighted_unpermute_fp32_weights_bf16_experts_and_empty_rows(wire_hidden):
    torch.manual_seed(79)
    n_tokens, top_k, num_experts, hidden = 9, 2, 4, 24
    assignments = torch.randint(0, num_experts, (n_tokens, top_k))
    assignments = torch.where(assignments == 1, torch.zeros_like(assignments), assignments)
    raw_weights = F.softmax(torch.randn(n_tokens, top_k), dim=-1)

    flat_e = assignments.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_eids = flat_e[order]
    sorted_tok = order // top_k
    sorted_w0 = raw_weights.reshape(-1)[order].to(torch.float32)
    counts = torch.bincount(sorted_eids, minlength=num_experts)
    offs = counts.to(torch.int32).cumsum(0)
    n_sorted = sorted_tok.numel()
    inv_map = torch.full((n_tokens, top_k), n_sorted, dtype=torch.long)
    seen = [0] * n_tokens
    for j, tok in enumerate(sorted_tok.tolist()):
        inv_map[tok, seen[tok]] = j
        seen[tok] += 1

    down0 = torch.randn(n_sorted, hidden, dtype=torch.bfloat16)
    bias0 = torch.randn(num_experts, hidden, dtype=torch.bfloat16)
    cotangent = torch.randn(n_tokens, wire_hidden, dtype=torch.bfloat16)
    if wire_hidden > hidden:
        cotangent[:, hidden:] = 777.0

    down = down0.clone().requires_grad_(True)
    bias = bias0.clone().requires_grad_(True)
    w = sorted_w0.clone().requires_grad_(True)
    out = GptOssWeightedUnpermuteBias.apply(down, bias, w, sorted_tok, sorted_eids, offs, inv_map, wire_hidden)
    out.backward(cotangent)

    r_down = down0.clone().requires_grad_(True)
    r_bias = bias0.clone().requires_grad_(True)
    r_w = sorted_w0.clone().requires_grad_(True)
    y = (r_down + r_bias.index_select(0, sorted_eids)).float() * r_w.unsqueeze(-1)
    ref_out = torch.zeros(n_tokens, hidden, dtype=torch.float32)
    ref_out.index_add_(0, sorted_tok, y)
    ref_out = ref_out.to(torch.bfloat16)
    ref_out.backward(cotangent[:, :hidden])

    assert out.dtype is torch.bfloat16 and w.grad.dtype is torch.float32
    torch.testing.assert_close(out[:, :hidden], ref_out, rtol=2e-2, atol=2e-2)
    if wire_hidden > hidden:
        assert torch.count_nonzero(out[:, hidden:]) == 0
    torch.testing.assert_close(down.grad, r_down.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bias.grad, r_bias.grad, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(bias.grad[1]) == 0
    torch.testing.assert_close(w.grad, r_w.grad, rtol=2e-2, atol=2e-2)

    # Empty n_sorted == 0 paths across all three fused autograd functions emit exact zero d_bias.
    zero_offs = torch.zeros(num_experts, dtype=torch.int32)
    empty_eids = torch.empty((0,), dtype=torch.long)
    empty_tok = torch.empty((0,), dtype=torch.long)
    empty_inv = torch.empty((0, top_k), dtype=torch.long)
    e_down = torch.empty((0, hidden), dtype=torch.bfloat16, requires_grad=True)
    e_bias = bias0.clone().requires_grad_(True)
    e_w = torch.empty((0,), dtype=torch.float32, requires_grad=True)
    e_out = GptOssWeightedUnpermuteBias.apply(e_down, e_bias, e_w, empty_tok, empty_eids, zero_offs, empty_inv, hidden)
    e_out.backward(torch.empty_like(e_out))
    assert e_bias.grad.shape == bias0.shape and torch.count_nonzero(e_bias.grad) == 0

    # Split GLU with only one trainable bias.
    g = torch.randn(4, 16, requires_grad=True)
    u = torch.randn(4, 16, requires_grad=True)
    gb = torch.randn(2, 16, requires_grad=True)
    ub = torch.randn(2, 16, requires_grad=False)
    o_split = GptOssFusedGluBiasSplit.apply(
        g, u, gb, ub, torch.tensor([0, 0, 1, 1]), torch.tensor([2, 4], dtype=torch.int32), 1.702, 7.0
    )
    o_split.sum().backward()
    assert gb.grad is not None and ub.grad is None


@pytest.mark.parametrize("case", ["partial_ignore", "all_valid", "all_ignore", "shift_labels"])
def test_compacted_flce_precomputed_valid_avoids_nonzero_and_matches_exactly(case, monkeypatch):
    torch.manual_seed(83)
    batch, seq, hidden, vocab = 2, 10, 16, 32
    h0 = torch.randn(batch, seq, hidden)
    w0 = torch.randn(vocab, hidden) * 0.2
    labels = torch.randint(0, vocab, (batch, seq))
    if case == "partial_ignore":
        labels[:, :4] = -100
    elif case == "all_ignore":
        labels.fill_(-100)
    shift_labels = F.pad(labels, (0, 1), value=-100)[:, 1:].contiguous() if case == "shift_labels" else None
    labels_arg = None if shift_labels is not None else labels

    rh, rw = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ref_loss, ref_acc = compute_compacted_flce_loss(
        rh, rw, labels=labels_arg, shift_labels=shift_labels, return_token_accuracy=True
    )
    ref_loss.backward()

    target_flat = (shift_labels if shift_labels is not None else labels[:, 1:]).reshape(-1)
    valid_mask = target_flat != -100
    num_valid = int(valid_mask.sum().item())

    def _forbid_nonzero(*_a, **_k):
        raise AssertionError("precomputed_valid path must not call blocking torch.nonzero")

    monkeypatch.setattr(torch, "nonzero", _forbid_nonzero)
    h, w = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    loss, acc = compute_compacted_flce_loss(
        h,
        w,
        labels=labels_arg,
        shift_labels=shift_labels,
        return_token_accuracy=True,
        precomputed_valid=(valid_mask, num_valid),
    )
    loss.backward()

    assert torch.equal(loss, ref_loss)
    assert torch.equal(acc, ref_acc)
    assert torch.equal(h.grad, rh.grad)
    assert torch.equal(w.grad, rw.grad)


@pytest.mark.parametrize("mask_mode", ["none", "all_ones", "partial"])
@pytest.mark.parametrize("num_layers", [1, 4], ids=["1layer", "4layers"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_compute_gpt_oss_aux_loss_matches_upstream_loss_and_router_grads(mask_mode, num_layers, dtype):
    torch.manual_seed(89)
    batch, seq, num_experts, top_k = 2, 12, 8, 2
    raw = [torch.randn(batch * seq, num_experts, dtype=dtype) for _ in range(num_layers)]
    if mask_mode == "none":
        attn_mask = None
    elif mask_mode == "all_ones":
        attn_mask = torch.ones((batch, seq), dtype=torch.long)
    else:
        attn_mask = torch.ones((batch, seq), dtype=torch.long)
        attn_mask[0, -4:] = 0
        attn_mask[1, :3] = 0

    fast_logits = tuple(t.clone().requires_grad_(True) for t in raw)
    ref_logits = tuple(t.clone().requires_grad_(True) for t in raw)

    fast_loss = compute_gpt_oss_aux_loss(fast_logits, num_experts, top_k, attn_mask)
    ref_loss = load_balancing_loss_func(ref_logits, num_experts, top_k, attn_mask)
    fast_loss.backward()
    ref_loss.backward()

    tol = 1e-5 if dtype is torch.float32 else 2e-2
    torch.testing.assert_close(fast_loss, ref_loss, rtol=tol, atol=tol)
    for fg, rg in zip(fast_logits, ref_logits, strict=True):
        torch.testing.assert_close(fg.grad, rg.grad, rtol=tol, atol=tol)

    # None falls back to upstream sentinel 0.
    assert compute_gpt_oss_aux_loss(None, num_experts, top_k, None) == 0


def test_gpt_oss_aux_loss_fully_masked_has_zero_router_gradients():
    logits = tuple(torch.ones(6, 4, requires_grad=True) for _ in range(2))
    loss = compute_gpt_oss_aux_loss(logits, num_experts=4, top_k=2, attention_mask=torch.zeros(2, 3))
    loss.backward()
    assert loss == 0
    for layer in logits:
        torch.testing.assert_close(layer.grad, torch.zeros_like(layer))


def test_zero_transpose_gpt_oss_attention_forward_parity_and_registry_fallback(monkeypatch):
    apply_gpt_oss_patches()
    torch.manual_seed(97)
    cfg = _tiny_gptoss_config(num_hidden_layers=1)
    model = GptOssForCausalLM(cfg)
    cfg._attn_implementation = "flash_attention_3"
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.sinks.normal_(0.0, 0.3)
    ref_attn = copy.deepcopy(attn)

    def _mock_flash_core(q, k, v, attention_mask, query_length, is_causal, softmax_scale, s_aux=None, **_kw):
        # Exact [B, S, H, D] GQA causal + sink attention matching flash_attention_forward layout.
        n_rep = q.shape[2] // k.shape[2]
        k_exp = k.repeat_interleave(n_rep, dim=2)
        v_exp = v.repeat_interleave(n_rep, dim=2)
        scores = torch.einsum("bshd,bthd->bhst", q, k_exp) * softmax_scale
        if is_causal:
            causal = torch.triu(torch.ones(query_length, k.shape[1], dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.view(1, 1, query_length, k.shape[1]), float("-inf"))
        if s_aux is not None:
            sink = s_aux.view(1, q.shape[2], 1, 1).expand(q.shape[0], q.shape[2], query_length, 1)
            probs = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        else:
            probs = F.softmax(scores, dim=-1)
        return torch.einsum("bhst,bthd->bshd", probs, v_exp)

    monkeypatch.setattr(flash_utils, "_flash_attention_forward", _mock_flash_core)
    # 3D [B, S, D//2] cos/sin matching HuggingFace GptOssRotaryEmbedding output.
    x0 = torch.randn(2, 8, cfg.hidden_size)
    cos = torch.randn(2, 8, cfg.head_dim // 2)
    sin = torch.randn(2, 8, cfg.head_dim // 2)
    cotangent = torch.randn(2, 8, cfg.hidden_size)

    # Verify fallback checks BEFORE forcing fast path on CPU.
    assert not gpt_oss_family._uses_zero_transpose_flash_attn(attn, x0, None, {})
    assert not gpt_oss_family._uses_zero_transpose_flash_attn(attn, x0, object(), {})
    assert not gpt_oss_family._uses_zero_transpose_flash_attn(attn, x0, None, {"output_attentions": True})

    # Verify wrapped registry disables fast path even if tensor were CUDA.
    fake_cuda_x = SimpleNamespace(is_cuda=True)
    orig_reg = modeling_gpt_oss.ALL_ATTENTION_FUNCTIONS
    monkeypatch.setattr(
        modeling_gpt_oss, "ALL_ATTENTION_FUNCTIONS", SimpleNamespace(get_interface=lambda *_a, **_k: (lambda *a: a))
    )
    assert not gpt_oss_family._uses_zero_transpose_flash_attn(attn, fake_cuda_x, None, {})
    monkeypatch.setattr(modeling_gpt_oss, "ALL_ATTENTION_FUNCTIONS", orig_reg)

    # Force zero-transpose path on CPU and compare against upstream forward + backward.
    monkeypatch.setattr(gpt_oss_family, "_uses_zero_transpose_flash_attn", lambda *_a, **_k: True)
    x = x0.clone().requires_grad_(True)
    out, _ = attn(hidden_states=x, position_embeddings=(cos, sin), attention_mask=None)
    out.backward(cotangent)

    # Upstream path expects flash_attention_forward to invoke _flash_attention_forward; patch its binding too.
    monkeypatch.setattr(fa_integ, "_flash_attention_forward", _mock_flash_core)
    rx = x0.clone().requires_grad_(True)
    ref_out, _ = UPSTREAM_GPT_OSS_ATTENTION_FORWARD(
        ref_attn, hidden_states=rx, position_embeddings=(cos, sin), attention_mask=None
    )
    ref_out.backward(cotangent)

    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, rx.grad, rtol=1e-5, atol=1e-5)
    for (name, p), (_, rp) in zip(attn.named_parameters(), ref_attn.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, rp.grad, rtol=1e-5, atol=1e-5, msg=name)


def test_moe_metrics_contiguous_buffer_parity_and_fallback():
    torch.manual_seed(101)
    num_layers, num_experts, top_k = 4, 8, 2

    cb_fast = MoEMetricsCallback(topk=top_k, log_every_n_steps=1)
    cb_ref = MoEMetricsCallback(topk=top_k, log_every_n_steps=1)
    cb_fast._counters = [None] * num_layers
    cb_ref._counters = [torch.zeros(num_experts, dtype=torch.float32) for _ in range(num_layers)]

    for step in range(1, 4):
        for _micro in range(2):
            for layer_idx in range(num_layers):
                idx = torch.randint(0, num_experts, (16, top_k))
                cb_fast._accumulate_into_slot(layer_idx, idx, num_experts, None)
                cb_ref._accumulate_into_slot(layer_idx, idx, num_experts, None)
        assert cb_fast._counter_buf is not None
        assert all(c._base is cb_fast._counter_buf for c in cb_fast._counters)
        assert cb_ref._counter_buf is None

        state = SimpleNamespace(global_step=step)
        cb_fast.on_step_end(None, state, None)
        cb_ref.on_step_end(None, state, None)
        assert cb_fast._pending == cb_ref._pending
        assert all(torch.count_nonzero(c) == 0 for c in cb_fast._counters)
        for fast_rc, ref_rc in zip(cb_fast._run_counts, cb_ref._run_counts, strict=True):
            assert torch.equal(fast_rc, ref_rc)

    # Replacing a single counter with a different width invalidates the contiguous buffer cleanly.
    cb_fast._counters[0] = torch.ones(num_experts + 2, dtype=torch.float32)
    assert cb_fast._contiguous_counter_matrix() is None
    cb_fast._accumulate_into_slot(0, torch.tensor([[0, 1]]), num_experts + 2, None)
    assert cb_fast._counter_buf is None and cb_fast._counters[0][0].item() == 2.0


def test_fsdp2_ep_coalesced_layer_units_and_byte_cap():
    assert layers_per_shard_group(False, has_ignored_params=False) == LAYERS_PER_UNIT
    assert layers_per_shard_group(False, has_ignored_params=True) == EP_LAYERS_PER_UNIT
    assert layers_per_shard_group(True, has_ignored_params=True) == 1

    # 24 homogeneous layers, each 16 KiB -> packs into 4 units of 6 when byte cap allows.
    layers = [nn.Linear(64, 64, bias=False) for _ in range(24)]
    splits = [[] for _ in layers]
    left_out = [IdentityParamSet() for _ in layers]
    layer_bytes = 64 * 64 * 4  # 16384 B

    units_full = _layer_units(layers, splits, left_out, EP_LAYERS_PER_UNIT, max_unit_bytes=layer_bytes * 6)
    assert units_full == [list(range(i, i + 6)) for i in range(0, 24, 6)]

    # Tight byte cap (2.5 layers) splits every 2 layers despite EP_LAYERS_PER_UNIT=6.
    units_capped = _layer_units(layers, splits, left_out, EP_LAYERS_PER_UNIT, max_unit_bytes=int(layer_bytes * 2.5))
    assert units_capped == [list(range(i, i + 2)) for i in range(0, 24, 2)]

    # Mixed dtype still opens a new unit at the dtype boundary.
    layers[3] = layers[3].to(torch.bfloat16)
    units_mixed = _layer_units(
        layers[:8], splits[:8], left_out[:8], EP_LAYERS_PER_UNIT, max_unit_bytes=layer_bytes * 6
    )
    assert units_mixed == [[0, 1, 2], [3], [4, 5, 6, 7]]


@pytest.mark.skipif(AdamWBF16 is None, reason="triton not installed on host")
def test_adamw_bf16_state_dict_has_no_internal_cache_keys():
    p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p.grad = torch.randn(16, dtype=torch.bfloat16)
    opt = AdamWBF16([("model.layers.0.weight", p)], lr=1e-3, use_triton=False)
    opt.step()
    assert set(opt.state[p].keys()) == {"step", "exp_avg", "exp_avg_sq"}
    assert _cached_param_index("model.layers.0.weight") == sr_param_index("model.layers.0.weight")


# ---------------------------------------------------------------------------
# 11. SonicMoE exact adjoint backward, QuACK 2-call TMA guard, deferred-dW
#     async DeepEP overlap, expert norm overlap, FSDP2 prefetch, Auto-TapeSAC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("bias_mode", ["trainable", "frozen", "none"])
@pytest.mark.parametrize("wire_hidden", [24, 32], ids=["exact", "padded_tail"])
def test_sonic_moe_expert_ffn_exact_adjoint_parity_and_empty_experts(dtype, bias_mode, wire_hidden):
    torch.manual_seed(113)
    n_tokens, top_k, num_experts, hidden, inter = 12, 2, 4, 24, 20
    # Force experts 1 and 3 to be empty (skewed routing) to prove exact zero weight/bias gradients.
    assignments = torch.randint(0, num_experts, (n_tokens, top_k))
    assignments = torch.where((assignments == 1) | (assignments == 3), torch.zeros_like(assignments), assignments)
    raw_weights = F.softmax(torch.randn(n_tokens, top_k), dim=-1).to(torch.float32)

    flat_e = assignments.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_eids = flat_e[order]
    sorted_tok = order // top_k
    sorted_w0 = raw_weights.reshape(-1)[order]
    counts_t = torch.bincount(sorted_eids, minlength=num_experts)
    counts = tuple(int(c) for c in counts_t.tolist())
    offs = counts_t.to(torch.int32).cumsum(0)
    n_sorted = sorted_tok.numel()
    inv_map = torch.full((n_tokens, top_k), n_sorted, dtype=torch.long)
    seen = [0] * n_tokens
    for j, tok in enumerate(sorted_tok.tolist()):
        inv_map[tok, seen[tok]] = j
        seen[tok] += 1

    # Keep inputs strictly away from the exact clamp boundary (+-7.0) where PyTorch >=2.14 differs from <=2.12.
    x0 = (torch.randn(n_tokens, wire_hidden) * 0.4).to(dtype)
    if wire_hidden > hidden:
        x0[:, hidden:] = 123.0
    w1_0 = (torch.randn(num_experts, hidden, 2 * inter) * 0.25).to(dtype)
    w2_0 = (torch.randn(num_experts, inter, hidden) * 0.25).to(dtype)
    b1_0 = (torch.randn(num_experts, 2 * inter) * 0.2).to(dtype) if bias_mode != "none" else None
    b2_0 = (torch.randn(num_experts, hidden) * 0.2).to(dtype) if bias_mode != "none" else None
    cotangent = (torch.randn(n_tokens, wire_hidden) * 0.5).to(dtype)
    if wire_hidden > hidden:
        cotangent[:, hidden:] = 777.0

    x = x0.clone().requires_grad_(True)
    sw = sorted_w0.clone().requires_grad_(True)
    w1 = w1_0.clone().requires_grad_(True)
    w2 = w2_0.clone().requires_grad_(True)
    b1 = None if b1_0 is None else b1_0.clone().requires_grad_(bias_mode == "trainable")
    b2 = None if b2_0 is None else b2_0.clone().requires_grad_(bias_mode == "trainable")

    out = GptOssSonicExpertFFN.apply(
        x,
        sw,
        w1,
        w2,
        b1,
        b2,
        sorted_tok,
        sorted_eids,
        offs,
        inv_map,
        counts,
        hidden,
        1.702,
        7.0,
        dtype,
        "grouped_mm",
        None,
    )
    out.backward(cotangent)

    # Exact eager reference.
    rx = x0[:, :hidden].clone().requires_grad_(True)
    rsw = sorted_w0.clone().requires_grad_(True)
    rw1 = w1_0.clone().requires_grad_(True)
    rw2 = w2_0.clone().requires_grad_(True)
    rb1 = None if b1_0 is None else b1_0.clone().requires_grad_(bias_mode == "trainable")
    rb2 = None if b2_0 is None else b2_0.clone().requires_grad_(bias_mode == "trainable")

    sorted_x = rx.index_select(0, sorted_tok)
    ref_gu = torch.empty((n_sorted, 2 * inter), dtype=dtype)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            ref_gu[start:end] = sorted_x[start:end] @ rw1[e]
        start = end
    if rb1 is not None:
        ref_gu = ref_gu + rb1.index_select(0, sorted_eids)
    rg, ru = ref_gu.chunk(2, dim=-1)
    ref_act = _reference_gptoss_glu(rg.float(), ru.float()).to(dtype)
    ref_down = torch.empty((n_sorted, hidden), dtype=dtype)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            ref_down[start:end] = ref_act[start:end] @ rw2[e]
        start = end
    if rb2 is not None:
        ref_down = ref_down + rb2.index_select(0, sorted_eids)
    ref_out = torch.zeros((n_tokens, hidden), dtype=torch.float32)
    ref_out.index_add_(0, sorted_tok, ref_down.float() * rsw.unsqueeze(-1))
    ref_out = ref_out.to(dtype)
    ref_out.backward(cotangent[:, :hidden])

    atol = 1e-4 if dtype is torch.float32 else 3e-2
    rtol = 1e-4 if dtype is torch.float32 else 3e-2
    assert out.shape == (n_tokens, wire_hidden)
    torch.testing.assert_close(out[:, :hidden], ref_out, rtol=rtol, atol=atol)
    if wire_hidden > hidden:
        assert torch.count_nonzero(out[:, hidden:]) == 0
        assert torch.count_nonzero(x.grad[:, hidden:]) == 0
    torch.testing.assert_close(x.grad[:, :hidden], rx.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(sw.grad, rsw.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(w1.grad, rw1.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(w2.grad, rw2.grad, rtol=rtol, atol=atol)
    for empty_e in (1, 3):
        assert torch.count_nonzero(w1.grad[empty_e]) == 0
        assert torch.count_nonzero(w2.grad[empty_e]) == 0
    if bias_mode == "trainable":
        torch.testing.assert_close(b1.grad, rb1.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(b2.grad, rb2.grad, rtol=rtol, atol=atol)
        for empty_e in (1, 3):
            assert torch.count_nonzero(b1.grad[empty_e]) == 0
            assert torch.count_nonzero(b2.grad[empty_e]) == 0
    elif bias_mode == "frozen":
        assert b1.grad is None and b2.grad is None

    # Empty n_rows == 0 path must return zero weight/bias gradients cleanly.
    ex = torch.empty((0, wire_hidden), dtype=dtype, requires_grad=True)
    esw = torch.empty((0,), dtype=torch.float32, requires_grad=True)
    ew1 = w1_0.clone().requires_grad_(True)
    ew2 = w2_0.clone().requires_grad_(True)
    eb1 = None if b1_0 is None else b1_0.clone().requires_grad_(True)
    eb2 = None if b2_0 is None else b2_0.clone().requires_grad_(True)
    eout = GptOssSonicExpertFFN.apply(
        ex,
        esw,
        ew1,
        ew2,
        eb1,
        eb2,
        torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        torch.zeros(num_experts, dtype=torch.int32),
        torch.empty((0, top_k), dtype=torch.long),
        (0,) * num_experts,
        hidden,
        1.702,
        7.0,
        dtype,
        "grouped_mm",
        None,
    )
    eout.backward(torch.empty_like(eout))
    assert torch.count_nonzero(ew1.grad) == 0 and torch.count_nonzero(ew2.grad) == 0
    if eb1 is not None:
        assert torch.count_nonzero(eb1.grad) == 0 and torch.count_nonzero(eb2.grad) == 0


def test_sonic_moe_ep_dispatch_compute_combine_async_deferred_dw_order_and_parity(monkeypatch):
    torch.manual_seed(127)
    cfg = _tiny_gptoss_config(num_hidden_layers=1, hidden_size=24, intermediate_size=16, num_local_experts=4)
    model = GptOssForCausalLM(cfg)
    orig_mlp = model.model.layers[0].mlp
    # Construct a local-only EPGptOssMoELayer with grouped_mm layout, then attach a mock ep_size=2 backend.
    monkeypatch.setattr(ep_cfg_mod, "supports_grouped_mm", lambda: True)
    ep_cfg = EPConfig(
        1,
        stage_world_size=1,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        use_grouped_gemm=True,
    )
    ep_cfg.finalize_expert_assignment(4)
    layer = EPGptOssMoELayer(orig_mlp, ep_cfg)
    ref_layer = copy.deepcopy(layer)

    events: list[str] = []

    class _MockEvent:
        def current_stream_wait(self, release_handle: bool = False):
            assert release_handle is True
            events.append("wait_event")

    class _MockAsyncBackend:
        wire_hidden = 32
        needs_wire_pad = True

        def dispatch_forward(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
            counts = tuple(int((topk_idx == e).sum().item()) for e in range(4))
            recv_x = pad_last_dim_zero(x, self.wire_hidden) if keep_wire_width else x
            return recv_x, topk_idx, topk_weights, {"n": x.shape[0]}, counts

        def combine_forward(self, x, topk_weights, handle):
            return x[:, :24]

        def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
            return pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x

        def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
            events.append("dispatch_backward_async")
            return grad_recv_x[:, :24], grad_recv_topk_weights, _MockEvent()

    layer.ep_size = 2
    layer.dispatcher._noop = False
    layer.dispatcher.backend = _MockAsyncBackend()
    layer.dispatcher._ensure_buffer = lambda *_a, **_k: None

    orig_vk = gptoss_sonic_moe.sonic_varlen_k_gemm

    def _spy_vk(*args, **kwargs):
        events.append("dw")
        return orig_vk(*args, **kwargs)

    monkeypatch.setattr(gptoss_sonic_moe, "sonic_varlen_k_gemm", _spy_vk)

    # Prove EPGptOssSonicDispatchComputeCombine forward + backward performs ZERO nested torch.autograd.grad
    # calls and ZERO host-to-device torch.tensor(...) allocations in build_lpt_schedule.
    def _forbid_nested_autograd(*_a, **_k):
        raise AssertionError("EPGptOssSonicDispatchComputeCombine must not call nested torch.autograd.grad")

    def _forbid_host_tensor(*_a, **_k):
        raise AssertionError("SonicMoE forward/backward must stay 100% on-device with zero torch.tensor H2D copies")

    x0 = torch.randn(2, 6, 24) * 0.4
    cotangent = torch.randn(2, 6, 24) * 0.5

    # Disable cross-layer dW1 deferral here to assert the intra-layer dispatch_bwd_async || (dW2 + dW1) order
    # and legacy per-layer norm record; cross-layer dW1 deferral + shared norm acc are verified in dedicated tests.
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "0")
    x = x0.clone().requires_grad_(True)
    layer._sonic_norm_step_token = 42
    layer._sonic_norm_sq_record = None
    # Warm up first outside the guards (warmup legitimately builds synthetic tensors and runs autograd.grad).
    layer._warm_expert_kernels(x.device, x.dtype, 24, 2)
    monkeypatch.setattr(torch.autograd, "grad", _forbid_nested_autograd)
    monkeypatch.setattr(gptoss_sonic_moe.torch, "tensor", _forbid_host_tensor)
    out, logits = layer(x)
    out.backward(cotangent)
    monkeypatch.undo()

    # Exact deferred-dW async overlap order: dispatch_backward_async -> dW2 -> dW1 -> wait_event!
    assert events == ["dispatch_backward_async", "dw", "dw", "wait_event"]
    assert layer._sonic_norm_sq_record is not None
    rec_token, rec_ids, rec_norm_sq = layer._sonic_norm_sq_record
    assert rec_token == 42

    # Compare against ep_size=1 reference (uses GptOssSonicExpertFFN with identical weights).
    rx = x0.clone().requires_grad_(True)
    ref_out, ref_logits = ref_layer(rx)
    ref_out.backward(cotangent)

    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(logits, ref_logits, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, rx.grad, rtol=1e-5, atol=1e-5)
    for (name, p), (_, rp) in zip(layer.named_parameters(), ref_layer.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, rp.grad, rtol=1e-5, atol=1e-5, msg=name)

    # Verify recorded L2-warm expert norm matches exact sum of expert squared norms.
    expected_expert_params = [p for _, p in layer.expert_named_params() if p.grad is not None]
    assert set(rec_ids) == {id(p) for p in expected_expert_params}
    expected_norm_sq = sum(p.grad.float().pow(2).sum() for p in expected_expert_params)
    torch.testing.assert_close(rec_norm_sq, expected_norm_sq, rtol=1e-5, atol=1e-6)


def test_verify_quack_distinct_buffer_parity_catches_stale_tma_and_empty_expert_leaks():
    def _healthy_gemm(
        A, B, *, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, tuned=False
    ):
        # Enforce QuACK TVM-FFI's strict int32 contract on all varlen / scheduler metadata tensors.
        if cu_seqlens_m is not None:
            assert cu_seqlens_m.dtype is torch.int32, f"cu_seqlens_m must be int32, got {cu_seqlens_m.dtype}"
        if cu_seqlens_k is not None:
            assert cu_seqlens_k.dtype is torch.int32, f"cu_seqlens_k must be int32, got {cu_seqlens_k.dtype}"
        if A_idx is not None:
            assert A_idx.dtype is torch.int32, f"A_idx must be int32, got {A_idx.dtype}"
        if batch_idx_permute is not None:
            assert batch_idx_permute.dtype is torch.int32, (
                f"batch_idx_permute must be int32, got {batch_idx_permute.dtype}"
            )
        if cu_seqlens_m is not None:
            out.copy_(_ref_varlen_m(A, B, cu_seqlens_m[1:], A_idx))
        else:
            out.copy_(_ref_varlen_k(A, B, cu_seqlens_k[1:], A_idx, transpose_out=False))

    assert (
        verify_quack_distinct_buffer_parity(_healthy_gemm, device=torch.device("cpu"), dtype=torch.float32)
        == "quack_full"
    )

    def _nmajor_only_gemm(
        A, B, *, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, tuned=False
    ):
        if out.stride(-1) != 1:
            raise RuntimeError("m-major output unsupported")
        _healthy_gemm(
            A,
            B,
            out=out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )

    assert (
        verify_quack_distinct_buffer_parity(_nmajor_only_gemm, device=torch.device("cpu"), dtype=torch.float32)
        == "quack_nmajor_dw2"
    )

    # Simulate TVM-FFI stale TMA descriptor bug: call 2 with the same shape silently reads call 1's buffer A1!
    stale_cache: dict[tuple, torch.Tensor] = {}

    def _stale_tma_gemm(
        A, B, *, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, tuned=False
    ):
        key = (tuple(A.shape), tuple(B.shape), cu_seqlens_m is not None, A_idx is not None)
        cached_a = stale_cache.setdefault(key, A.clone())
        _healthy_gemm(
            cached_a,
            B,
            out=out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )

    assert (
        verify_quack_distinct_buffer_parity(_stale_tma_gemm, device=torch.device("cpu"), dtype=torch.float32)
        == "grouped_mm"
    )

    # Simulate empty-expert leakage in varlen_k (writes non-zero into empty expert 1).
    def _leaky_empty_gemm(
        A, B, *, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, tuned=False
    ):
        _healthy_gemm(
            A,
            B,
            out=out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )
        if cu_seqlens_k is not None:
            out[1].fill_(0.5)

    assert (
        verify_quack_distinct_buffer_parity(_leaky_empty_gemm, device=torch.device("cpu"), dtype=torch.float32)
        == "grouped_mm"
    )

    # LPT schedule puts heaviest experts first and detects empty experts accurately.
    offs = torch.tensor([2, 2, 10, 14], dtype=torch.int32)
    lpt, has_empty = build_lpt_schedule((2, 0, 8, 4), offs, torch.device("cpu"))
    assert lpt.tolist() == [2, 3, 0, 1] and has_empty is True
    lpt2, has_empty2 = build_lpt_schedule((3, 5, 1), torch.tensor([3, 8, 9], dtype=torch.int32), torch.device("cpu"))
    assert lpt2.tolist() == [1, 0, 2] and has_empty2 is False


def test_elastic_backend_dispatch_backward_async_flags_and_env_killswitch(monkeypatch):
    calls: list[dict] = []
    fake_evt = object()
    captured_evt = object()

    class _FakeBuffer:
        def capture(self):
            return captured_evt

        def combine(self, x, **kwargs):
            calls.append(kwargs)
            return x, kwargs.get("topk_weights"), fake_evt

    backend = _ElasticBackend(SimpleNamespace(hidden_dim=2880))
    backend._arena = SimpleNamespace(buffer=_FakeBuffer())
    grad_recv = torch.zeros(4, 3072, dtype=torch.bfloat16)
    grad_w = torch.zeros(4, 4, dtype=torch.float32)

    monkeypatch.setenv("HALO_EP_ASYNC_BACKWARD", "1")
    gx, gw, evt = backend.dispatch_backward_async(grad_recv, grad_w, "handle")
    assert gx.shape == (4, 2880) and gw is grad_w and evt is fake_evt
    assert calls[-1]["previous_event"] is captured_evt
    assert calls[-1]["async_with_compute_stream"] is True
    assert calls[-1]["allocate_on_comm_stream"] is True

    monkeypatch.setenv("HALO_EP_ASYNC_BACKWARD", "0")
    gx2, gw2, evt2 = backend.dispatch_backward_async(grad_recv, grad_w, "handle")
    assert gx2.shape == (4, 2880) and evt2 is None and "async_with_compute_stream" not in calls[-1]


def test_backward_overlapped_expert_norm_sq_skips_expert_scan_and_enforces_safety_guards(monkeypatch):
    torch.manual_seed(131)
    p_exp1 = nn.Parameter(torch.randn(8, 8))
    p_exp2 = nn.Parameter(torch.randn(8, 4))
    p_other = nn.Parameter(torch.randn(6, 6))
    p_exp1.grad = torch.randn_like(p_exp1)
    p_exp2.grad = torch.randn_like(p_exp2)
    p_other.grad = torch.randn_like(p_other)
    params = [p_exp1, p_exp2, p_other]

    layer = SimpleNamespace(
        _sonic_norm_step_token=99,
        _sonic_norm_sq_record=(
            99,
            (id(p_exp1), id(p_exp2)),
            p_exp1.grad.float().pow(2).sum() + p_exp2.grad.float().pow(2).sum(),
        ),
    )

    class _StubTrainer(GradientClippingMixin):
        def __init__(self, *, grad_accum=1, callbacks=(), deferred_div=None):
            self.args = SimpleNamespace(gradient_accumulation_steps=grad_accum)
            self.state = SimpleNamespace(global_step=3)
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._pp_chain_group = None
            self._ep_config = SimpleNamespace(
                sweep_reduces_across_replicas=False,
                expert_tp_size=1,
                expert_tp_group=None,
                dispatch_ep_group=None,
            )
            self._deferred_expert_grad_divisor = (self.state, 3, deferred_div) if deferred_div is not None else None
            self.callback_handler = SimpleNamespace(callbacks=list(callbacks))
            self._active_sonic_norm_token = 99

        def _ep_layers(self):
            return [layer]

        def _get_sharded_expert_param_ids(self):
            return {id(p_exp1), id(p_exp2)}

        def _tp_sharded_plain_param_ids(self):
            return set()

    scanned_buckets: list[int] = []
    orig_norm = gc_mod.local_grad_norm_sq

    def _spy_norm(shards, *, device):
        scanned_buckets.append(len(shards))
        return orig_norm(shards, device=device)

    monkeypatch.setattr(gc_mod, "local_grad_norm_sq", _spy_norm)
    monkeypatch.setattr(gc_mod, "current_device", lambda: torch.device("cpu"))

    # Happy path with deferred divisor 2.0: skips expert scan and matches exact global norm.
    trainer = _StubTrainer(deferred_div=2.0)
    got_norm = trainer._compute_global_grad_norm(params)
    expected = (
        p_other.grad.float().pow(2).sum()
        + 0.25 * (p_exp1.grad.float().pow(2).sum() + p_exp2.grad.float().pow(2).sum())
    ).sqrt()
    torch.testing.assert_close(got_norm, expected, rtol=1e-6, atol=1e-6)
    # Expert bucket had 2 shards and was NOT passed to local_grad_norm_sq (only "other" had 1 shard).
    assert 2 not in scanned_buckets

    # Safety guard 1: grad_accum > 1 rejects cache and scans expert bucket.
    layer._sonic_norm_step_token = 99
    layer._sonic_norm_sq_record = (99, (id(p_exp1), id(p_exp2)), torch.tensor(99999.0))
    scanned_buckets.clear()
    t_ga = _StubTrainer(grad_accum=2)
    got_ga = t_ga._compute_global_grad_norm(params)
    assert 2 in scanned_buckets
    exact_unscaled = (
        p_other.grad.float().pow(2).sum() + p_exp1.grad.float().pow(2).sum() + p_exp2.grad.float().pow(2).sum()
    ).sqrt()
    torch.testing.assert_close(got_ga, exact_unscaled, rtol=1e-6, atol=1e-6)

    # Safety guard 2: external on_pre_optimizer_step callback rejects cache.
    class _ExternalCb(TrainerCallback):
        __module__ = "external_user_pkg.hooks"

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            pass

    layer._sonic_norm_step_token = 99
    layer._sonic_norm_sq_record = (99, (id(p_exp1), id(p_exp2)), torch.tensor(99999.0))
    scanned_buckets.clear()
    t_ext = _StubTrainer(callbacks=[_ExternalCb()])
    got_ext = t_ext._compute_global_grad_norm(params)
    assert 2 in scanned_buckets
    torch.testing.assert_close(got_ext, exact_unscaled, rtol=1e-6, atol=1e-6)


def test_fsdp2_zero2_explicit_forward_prefetch_chain():
    class _FakeFSDP(nn.Module, FSDPModule):
        def __new__(cls, *_args, **_kwargs):
            return nn.Module.__new__(cls)

        def __init__(self, state):
            super().__init__()
            self._state = state
            self.prefetched: list[nn.Module] = []

        def _get_fsdp_state(self):
            return self._state

        def set_modules_to_forward_prefetch(self, modules):
            self.prefetched = list(modules)

    def _mk(has_group: bool = True):
        return _FakeFSDP(SimpleNamespace(_fsdp_param_group=object() if has_group else None))

    root, backbone = _mk(), _mk()
    u0, r0, u1, u2 = _mk(), _mk(), _mk(), _mk()
    empty_group = _mk(has_group=False)

    _configure_zero2_forward_prefetch(root, backbone, [[u0, r0, empty_group], [u1], [u2]])
    assert root.prefetched == [backbone]
    assert backbone.prefetched == [u0, r0]
    assert u0.prefetched == [u1]
    assert u1.prefetched == [u2]
    assert u2.prefetched == []


def test_auto_tapesac_continuous_solver_seq_scaling_moe_only_and_bitwise_grads():
    # Continuous indices: monotonic sizes 0..24 and evenly spaced.
    for k in range(25):
        idx = continuous_checkpoint_indices(24, k)
        assert len(idx) == k
        assert idx <= set(range(24))
    assert continuous_checkpoint_indices(24, 12) == set(range(0, 24, 2))

    # Exact byte match with discrete predict_peak at seq_scale=1.0.
    step = StepMemory(
        peak=25_000,
        head_phase_peak=22_000,
        backward_peak=24_000,
        layer_recompute_bytes=500,
        layer_input_bytes=50,
        reserved_peak=26_000,
        non_torch_bytes=1_000,
    )
    for k in (CHECKPOINTING_OFF, 8, 4, 3, 2, 1):
        assert predict_continuous_peak(step, 24, checkpointed_layer_count(24, k)) == predict_peak(step, 24, k)

    # Massive free headroom (16k ep8-cp8 shape): resolves to 0/24 checkpointed layers!
    budget_plenty = plan_budget_bytes_for_fraction(step, 141_000, AUTO_TAPESAC_EP_BUDGET_FRACTION)
    assert resolve_continuous_policy(step, 24, budget_plenty, seq_scale=1.0)[:2] == (0, False)

    # Tight budget with allow_moe_only=True selects selective MoE-only checkpointing (0 attention recomputes).
    tight_budget = 29_000
    k_moe, is_moe, pred_moe = resolve_continuous_policy(
        step, 24, tight_budget, seq_scale=1.0, allow_moe_only=True, mlp_recompute_bytes=350
    )
    assert is_moe is True and 1 <= k_moe <= 24 and pred_moe <= tight_budget

    # Unpacked seq_scale=4.0 forces conservative increase in checkpointed count (OOM-proof).
    k_scaled, _, _ = resolve_continuous_policy(step, 24, 38_000, seq_scale=4.0)
    k_unscaled, _, _ = resolve_continuous_policy(step, 24, 38_000, seq_scale=1.0)
    assert k_scaled > k_unscaled

    # Extreme batch=max tight budget falls back cleanly to 24/24 full checkpointing (OOM-proof).
    assert resolve_continuous_policy(step, 24, 1_000, seq_scale=1.0, allow_moe_only=True, mlp_recompute_bytes=350)[
        :2
    ] == (
        24,
        False,
    )

    # Headroom floor enforces >= 10 GiB on a 24 GiB GPU even when fraction=0.80 (14 GiB cap, not 19.2 GiB).
    gib = 2**30
    real_step = StepMemory(
        peak=8 * gib,
        head_phase_peak=7 * gib,
        backward_peak=8 * gib,
        layer_recompute_bytes=100 * 2**20,
        layer_input_bytes=10 * 2**20,
        reserved_peak=8 * gib,
        non_torch_bytes=0,
    )
    assert plan_budget_bytes_for_fraction(real_step, 24 * gib, 0.80) == 14 * gib
    assert plan_budget_bytes_for_fraction(real_step, 140 * gib, AUTO_TAPESAC_EP_BUDGET_FRACTION) == int(
        140 * gib * AUTO_TAPESAC_EP_BUDGET_FRACTION
    )

    # Bitwise gradient parity of continuous full-layer AND MoE-only checkpointing on GptOssForCausalLM!
    torch.manual_seed(139)
    cfg = _tiny_gptoss_config(num_hidden_layers=4, output_router_logits=False, router_aux_loss_coef=0.0)
    model = GptOssForCausalLM(cfg).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()

    ref = copy.deepcopy(model)
    ids = torch.randint(0, cfg.vocab_size, (1, 12), generator=torch.Generator().manual_seed(3))

    def _run_grads(m):
        m.zero_grad(set_to_none=True)
        loss = m(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.item(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    ref_loss, ref_grads = _run_grads(ref)
    for count, moe_only in ((0, False), (2, False), (2, True), (4, True)):
        applied = apply_continuous_checkpointing_policy(model, count, moe_only=moe_only)
        assert applied == count
        loss, grads = _run_grads(model)
        assert loss == ref_loss
        for name, rg in ref_grads.items():
            assert torch.equal(grads[name], rg), (count, moe_only, name)

    # Full callback lifecycle: step 1 warmup -> step 2 StepMemoryProbe(track_mlp=True) -> step 3 relaxed flags.
    cur_mem = [10_000]
    peak_mem = [10_000]

    def _reset():
        peak_mem[0] = cur_mem[0]

    def _alloc_reader():
        cur_mem[0] += 100
        peak_mem[0] = max(peak_mem[0], cur_mem[0])
        return cur_mem[0]

    reader = MemoryReader(_alloc_reader, lambda: peak_mem[0], lambda: peak_mem[0], _reset, lambda: 0)
    apply_continuous_checkpointing_policy(model, 4, moe_only=False)
    cb = AutoTapeSACCallback(
        num_layers=4,
        total_device_bytes=10**9,
        ep_group_size=8,
        max_micro_tokens=12,
        allow_moe_only=True,
        reader=reader,
    )
    state = SimpleNamespace(global_step=1)
    # Step 1: no probe
    cb.on_step_begin(None, state, None, model=model)
    cb.on_step_end(None, state, None, model=model)
    assert cb.resolved_policy is None
    # Step 2: probe measures recompute + MLP delta and relaxes to 0/4
    state.global_step = 2
    cb.on_step_begin(None, state, None, model=model)
    cb.observe_inputs({"input_ids": ids})
    _run_grads(model)
    cb.on_pre_optimizer_step(None, state, None)
    cb.on_step_end(None, state, None, model=model)
    assert cb.resolved_policy == (0, False)
    assert not any(layer.gradient_checkpointing for layer in model.model.layers)


def test_coalesced_router_allreduce_defers_hook_into_one_bucketed_sweep(monkeypatch):
    hook_calls: list[torch.Tensor] = []
    bucket_calls: list[tuple[int, object, int]] = []

    monkeypatch.setattr(moe_grad_sync, "build_dp_average_grad_hook", lambda _cfg: lambda p: hook_calls.append(p.grad))
    monkeypatch.setattr(
        trainer_grad_sync, "agree_grad_presence", lambda params, _g: [p for p in params if p.grad is not None]
    )
    monkeypatch.setattr(
        trainer_grad_sync,
        "reduce_grads_bucketed",
        lambda grads, *, op, divisor=1, group=None, fp32=False: bucket_calls.append((len(grads), op, divisor)),
    )

    class _MiniEPLayer(moe_grad_sync.EPGradSyncMixin, nn.Module):
        def __init__(self, ep_cfg):
            super().__init__()
            self.ep_config = ep_cfg
            self._grad_sync_hooks = []
            self.router = nn.Linear(8, 4)
            self._defer_dp_average_to_sweep = False
            self._install_gradient_sync_hooks()

        def _live_router_module(self):
            return self.router

        def replicated_named_params(self):
            return []

    ep_cfg = SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        runs_post_backward_sweep=True,
        sweep_reduces_across_replicas=False,
        stage_world_size=2,
        expert_tp_size=1,
        expert_replica_group=None,
        dp_scope_group="dp_group",
        fp32_grad_reduce=False,
        expert_lora=None,
    )
    layers = [_MiniEPLayer(ep_cfg) for _ in range(3)]
    x = torch.randn(4, 8)

    # Standalone (flag False): per-param hook fires during backward (6 calls for 3 layers x weight+bias).
    sum(layer.router(x).sum() for layer in layers).backward()
    assert len(hook_calls) == 6

    # Trainer-deferred (flag True): 0 per-param hook calls during backward, 1 single bucketed AllReduce in sweep!
    hook_calls.clear()
    for layer in layers:
        layer.zero_grad(set_to_none=True)
        layer._defer_dp_average_to_sweep = True
    sum(layer.router(x).sum() for layer in layers).backward()
    assert len(hook_calls) == 0

    class _SweepStub(GradientSyncMixin):
        def __init__(self):
            self._ep_config = ep_cfg
            self.state = SimpleNamespace(global_step=1)
            self._defer_expert_divide_active = False

        def _ep_layers(self):
            return layers

        def _classify_deferred_params(self, _cfg):
            return [], [], []

    _SweepStub()._run_deferred_grad_sweep()
    assert len(bucket_calls) == 1
    assert bucket_calls[0][0] == 6 and bucket_calls[0][2] == 2


def test_sonic_kernel_restored_fast_tile_and_split_schedule():
    assert gptoss_sonic_moe._SONIC_BLOCK_W == 1024
    assert gptoss_sonic_moe._SONIC_BLOCK_H == 1024
    assert gptoss_sonic_moe._SONIC_NUM_WARPS == 4
    assert gptoss_sonic_moe._sonic_roofline_splits(16384, 16) == 32
    assert gptoss_sonic_moe._sonic_roofline_splits(16384, 4) == 32
    assert gptoss_sonic_moe._sonic_roofline_splits(512, 16) == 1
    assert not hasattr(gptoss_sonic_moe, "_SONIC_MAX_SPLITS")
    assert set(gptoss_sonic_moe._SM90_QUACK_BY_NAME) == {
        "128x192_pp",
        "128x192_pp_c11",
        "128x160_pp",
        "128x160_pp_c11",
        "128x128_pp",
        "128x128_pp_c11",
        "64x192_1wg_c11",
        "64x160_1wg_c11",
        "64x128_1wg_c11",
        "256x192_coop",
        "256x160_coop",
        "256x128_coop",
    }
    assert gptoss_sonic_moe._QUACK_MAX_REGRESSION_RATIO == 1.00
    src = inspect.getsource(gptoss_sonic_moe)
    assert 'eviction_policy="evict_first"' in src
    assert "tl.max_contiguous" in src


def test_sort_routing_by_expert_sonic_parity_and_dtypes():
    gen = torch.Generator().manual_seed(42)
    n_tokens, top_k, n_local = 12, 4, 6
    # Include out-of-range -1 slots, empty experts (1 and 5), and tied counts (experts 2 and 3).
    experts = torch.tensor(
        [
            [2, 3, 0, -1],
            [2, 3, 4, -1],
            [2, 3, -1, -1],
            [2, 3, 0, -1],
            [2, 3, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.long,
    )
    weights = torch.randn((n_tokens, top_k), dtype=torch.float32, generator=gen)
    counts = (2, 0, 5, 5, 1, 0)

    ref_tok, ref_w, ref_e, ref_offs, ref_inv, ref_dest = sort_routing_by_expert_with_dest(
        experts, weights, n_local, counts
    )
    tok, w, eid, offs, cu_offs, lpt_perm, inv_map, dest = sort_routing_by_expert_sonic(
        experts, weights, n_local, counts
    )

    assert tok.dtype is torch.int32
    assert dest.dtype is torch.int32
    assert cu_offs.dtype is torch.int32
    assert lpt_perm.dtype is torch.int32
    assert torch.equal(tok.long(), ref_tok)
    assert torch.equal(w, ref_w)
    assert torch.equal(eid, ref_e)
    assert torch.equal(offs, ref_offs)
    assert torch.equal(inv_map, ref_inv)
    assert torch.equal(dest, ref_dest.to(torch.int32))
    assert cu_offs[0].item() == 0 and torch.equal(cu_offs[1:], offs)
    assert lpt_perm.tolist() == [2, 3, 0, 4, 1, 5]

    # Verify _pack_grad_recv_weights matches F.pad(...).gather(...) with int32 dest & non-local -1 slots.
    grad_sw = torch.randn_like(w)
    got_gw = gptoss_sonic_moe._pack_grad_recv_weights(grad_sw, dest, weights.shape)
    ref_gw = F.pad(grad_sw, (0, 1)).gather(0, ref_dest.long()).view(weights.shape)
    assert got_gw is not None and got_gw.dtype is torch.float32
    torch.testing.assert_close(got_gw, ref_gw, rtol=0.0, atol=0.0)

    # Verify the Triton _scan_kernel signed-int64 LPT packing identity across edge cases (ties, >65536, E=1, padding).
    for totals_list, e_pad in (
        ([2, 0, 5, 5, 1, 0], 8),
        ([0, 0, 0, 0], 4),
        ([100000, 100000, 75000, 0, 12], 8),
        ([42], 1),
    ):
        n_loc = len(totals_list)
        totals = torch.tensor(totals_list + [0] * (e_pad - n_loc), dtype=torch.int32)
        e = torch.arange(e_pad, dtype=torch.int64)
        in_local = e < n_loc
        sentinel = (1 << 60) | e
        key = torch.where(in_local, (-(totals.to(torch.int64)) << 16) | e, sentinel)
        got = (torch.sort(key).values[:n_loc] & 0xFFFF).to(torch.int32)
        expected = torch.argsort(totals[:n_loc], descending=True, stable=True).to(torch.int32)
        assert torch.equal(got, expected)


def test_quack_direct_plan_cache_reuses_plan_across_dynamic_shapes():
    raw_calls: list[tuple] = []
    replay_calls: list[tuple] = []

    def _fake_raw_gemm(A, B_nk, D, C, sem, tm, tn, cm, cn, ck, **kwargs):
        assert C is None and sem is None and ck == 1
        raw_calls.append((tuple(A.shape), tuple(B_nk.shape), tuple(D.shape), tm, tn, cm, cn, kwargs["pingpong"]))
        _exec_fake(A, B_nk, D, **kwargs)
        return ("plan", tm, tn, kwargs["pingpong"])

    def _fake_run_plan(plan, A, B_nk, D, C, **kwargs):
        assert C is None
        replay_calls.append((plan, tuple(A.shape), tuple(B_nk.shape), tuple(D.shape)))
        _exec_fake(A, B_nk, D, **kwargs)

    def _exec_fake(A, B_nk, D, **kwargs):
        cu_m = kwargs.get("cu_seqlens_m")
        cu_k = kwargs.get("cu_seqlens_k")
        a_idx = kwargs.get("A_idx")
        if cu_m is not None:
            D.copy_(_ref_varlen_m(A, B_nk.mT, cu_m[1:], a_idx))
        else:
            # Mimic QuACK varlen_k: skip empty experts (leave pre-zeroed empty slices untouched).
            offs_list = cu_k[1:].tolist()
            src_rows = A.T.index_select(0, a_idx.long()) if a_idx is not None else A.T
            b_kn = B_nk.mT
            start = 0
            for e, end in enumerate(offs_list):
                if end > start:
                    torch.mm(src_rows[start:end].T, b_kn[start:end], out=D[e])
                start = end

    cfg = gptoss_sonic_moe._QuackTileConfig("256x160_coop", 256, 160, 2, 1, False)
    direct_fns = (_fake_raw_gemm, _fake_run_plan)
    runner = gptoss_sonic_moe._make_direct_quack_runner(cfg, direct_fns=direct_fns)

    # 3-call parity probe (2 same-shape distinct buffers + 1 different dynamic shape) must pass AND reuse plans!
    mode = verify_quack_distinct_buffer_parity(
        runner, device=torch.device("cpu"), dtype=torch.float32, varlen_k_lpt=True
    )
    assert mode == "quack_full"
    # 5 symbolic layouts across probe (varlen_m A_idx b_n, varlen_m A_idx b_k, varlen_m no-A_idx, varlen_k n-maj,
    # varlen_k m-maj) -> each compiles ONCE (5 raw_calls) and replays TWICE (10 replay_calls, incl. dynamic shape!).
    assert len(raw_calls) == 5
    assert len(replay_calls) == 10
    assert any(shape_a[0] == 36 or shape_a[1] == 36 for _, shape_a, _, _ in replay_calls)


def test_varlen_k_sparse_empty_expert_zeroing(monkeypatch):
    zeros_calls: list[tuple] = []
    orig_zeros = torch.zeros

    def _spy_zeros(*args, **kwargs):
        zeros_calls.append(args)
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _spy_zeros)

    # Sparse empty experts: allocates torch.empty (0 torch.zeros calls) and zeroes ONLY experts 1 and 3.
    out = gptoss_sonic_moe._alloc_varlen_k_output(
        (4, 16, 32),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        empty_experts=(1, 3),
        has_empty_expert=True,
    )
    assert len(zeros_calls) == 0
    assert torch.count_nonzero(out[1]).item() == 0
    assert torch.count_nonzero(out[3]).item() == 0

    # No empty experts: 0 torch.zeros calls.
    gptoss_sonic_moe._alloc_varlen_k_output(
        (4, 16, 32),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        empty_experts=(),
        has_empty_expert=False,
    )
    assert len(zeros_calls) == 0

    # Unknown counts (ep_size == 1): safe full-tensor torch.zeros fallback.
    out_unknown = gptoss_sonic_moe._alloc_varlen_k_output(
        (4, 16, 32),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        empty_experts=None,
        has_empty_expert=True,
    )
    assert len(zeros_calls) == 1
    assert torch.count_nonzero(out_unknown).item() == 0


def test_adamw_bf16_hoisted_step_and_packed_tables_with_deferred_divisor():
    if AdamWBF16 is None:
        pytest.skip("AdamWBF16 requires triton")

    torch.manual_seed(7)
    p1 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    p1_ref = nn.Parameter(p1.detach().clone())
    p2_ref = nn.Parameter(p2.detach().clone())
    p1_ref.grad = (p1.grad.float() * 0.5 * 0.25).to(torch.bfloat16)
    p2_ref.grad = (p2.grad.float() * 0.25).to(torch.bfloat16)

    opt = AdamWBF16(
        [{"params": [p1, p2], "param_names": ["a", "b"], "weight_decay": 0.01}],
        lr=1e-3,
        use_triton=False,
    )
    opt_ref = AdamWBF16(
        [{"params": [p1_ref, p2_ref], "param_names": ["a", "b"], "weight_decay": 0.01}],
        lr=1e-3,
        use_triton=False,
    )
    opt.defer_grad_divisor([p1], 2.0)
    opt.defer_grad_scale(torch.tensor(0.25, dtype=torch.float32))
    opt.step()
    opt_ref.step()
    torch.testing.assert_close(p1.float(), p1_ref.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(p2.float(), p2_ref.float(), rtol=1e-2, atol=1e-2)

    # Verify _launch_tables shared-hparams fast-path matches heterogeneous-hparams path identically.
    group = opt.param_groups[0]
    u1 = _fused_update(p1, "a", opt.state[p1], group)
    u2_same = _fused_update(p2, "b", opt.state[p2], group)
    u2_shared = u2_same._replace(hparams=u1.hparams)
    idx_a, hp_a, np_a = _launch_tables([u1, u2_shared])
    idx_b, hp_b, np_b = _launch_tables([u1, u2_same])
    assert np_a == np_b
    assert torch.equal(idx_a, idx_b)
    assert torch.equal(hp_a, hp_b)


def test_quack_varlen_k_zeros_empty_and_add_to_output_probes():
    def _make_fake(zero_empty_on_write: bool, zero_empty_on_add: bool):
        def _fake(A, B, *, out, cu_seqlens_k=None, A_idx=None, add_to_output=False, **_kwargs):
            offs_list = cu_seqlens_k[1:].tolist()
            src_rows = A.T.index_select(0, A_idx.long()) if A_idx is not None else A.T
            start = 0
            for e, end in enumerate(offs_list):
                if end > start:
                    prod = torch.mm(src_rows[start:end].T, B[start:end])
                    if add_to_output:
                        out[e].add_(prod)
                    else:
                        out[e].copy_(prod)
                elif (add_to_output and zero_empty_on_add) or (not add_to_output and zero_empty_on_write):
                    out[e].zero_()
                start = end

        return _fake

    # Case 1: natively zeroes empty experts on overwrite AND preserves empty experts on add_to_output=True.
    z1, a1 = gptoss_sonic_moe._probe_quack_varlen_k_features(
        _make_fake(zero_empty_on_write=True, zero_empty_on_add=False),
        device=torch.device("cpu"),
        dtype=torch.float32,
        dw2_nmajor=False,
        varlen_k_lpt=False,
    )
    assert z1 is True and a1 is True

    # Case 2: does NOT zero empty experts on overwrite, and clobbers empty experts on add_to_output=True -> rejected!
    z2, a2 = gptoss_sonic_moe._probe_quack_varlen_k_features(
        _make_fake(zero_empty_on_write=False, zero_empty_on_add=True),
        device=torch.device("cpu"),
        dtype=torch.float32,
        dw2_nmajor=False,
        varlen_k_lpt=False,
    )
    assert z2 is False and a2 is False

    # When zeros_empty_varlen_k=True, _alloc_varlen_k_output skips even sparse per-expert zeroing.
    out_fast = gptoss_sonic_moe._alloc_varlen_k_output(
        (3, 8, 8),
        device=torch.device("cpu"),
        dtype=torch.float32,
        empty_experts=(1,),
        has_empty_expert=True,
        zeros_empty_varlen_k=True,
    )
    assert out_fast.shape == (3, 8, 8)


def test_moe_scratch_arena_256_row_bucketing(monkeypatch):
    # Off by default so multi-hundred-MB scratch slabs never pin/fragment PyTorch's caching allocator under DeepEP.
    monkeypatch.delenv("HALO_GPTOSS_SCRATCH_ARENA", raising=False)
    assert gptoss_sonic_moe._scratch_arena_enabled() is False
    monkeypatch.setenv("HALO_GPTOSS_SCRATCH_ARENA", "1")
    assert gptoss_sonic_moe._scratch_arena_enabled() is True
    assert gptoss_sonic_moe._bucket_rows(0) == 0
    assert gptoss_sonic_moe._bucket_rows(1) == 256
    assert gptoss_sonic_moe._bucket_rows(256) == 256
    assert gptoss_sonic_moe._bucket_rows(257) == 512
    arena = gptoss_sonic_moe._MoEScratchArena()
    buf = arena.get("da_tilde", 300, 16, device=torch.device("cpu"), dtype=torch.float32)
    assert buf.shape == (300, 16)
    empty_buf = arena.get("da_tilde", 0, 16, device=torch.device("cpu"), dtype=torch.float32)
    assert empty_buf.shape == (0, 16)


def test_two_wave_dual_chunk_overlap_gating_and_exact_parity(monkeypatch):
    class _FakeEvt:
        def __init__(self, log: list[str], tag: str) -> None:
            self._log = log
            self._tag = tag

        def current_stream_wait(self, *, release_handle: bool = True) -> None:
            assert release_handle is True
            self._log.append(f"wait:{self._tag}")

    class _FakeBackend:
        def __init__(self, num_experts: int) -> None:
            self.num_experts = num_experts
            self.events: list[str] = []
            self.dispatch_fwd_async_calls = 0
            self.combine_fwd_async_calls = 0
            self.combine_bwd_async_calls = 0
            self.dispatch_bwd_async_calls = 0

        def dispatch_forward(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
            del keep_wire_width
            self.events.append("dispatch_fwd")
            counts = tuple(int((topk_idx == e).sum().item()) for e in range(self.num_experts))
            return x.clone(), topk_idx.clone(), topk_weights.clone(), ("h", x.shape[0]), counts

        def dispatch_forward_async(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
            del keep_wire_width
            self.dispatch_fwd_async_calls += 1
            self.events.append("dispatch_fwd_async")
            counts = tuple(int((topk_idx == e).sum().item()) for e in range(self.num_experts))
            return (
                x.clone(),
                topk_idx.clone(),
                topk_weights.clone(),
                ("h_async", x.shape[0]),
                counts,
                _FakeEvt(self.events, "d1"),
                (x, topk_idx, topk_weights),
            )

        def combine_forward(self, x, topk_weights, handle):
            del topk_weights, handle
            self.events.append("combine_fwd")
            return x.clone()

        def combine_forward_async(self, x, topk_weights, handle):
            del topk_weights, handle
            self.combine_fwd_async_calls += 1
            self.events.append("combine_fwd_async")
            return x.clone(), _FakeEvt(self.events, "c0"), (x,)

        def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
            del handle, keep_wire_width
            self.events.append("combine_bwd")
            return grad_combined_x.clone()

        def combine_backward_async(self, grad_combined_x, handle, *, keep_wire_width=False):
            del handle, keep_wire_width
            self.combine_bwd_async_calls += 1
            self.events.append("combine_bwd_async")
            return grad_combined_x.clone(), _FakeEvt(self.events, "cb1")

        def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
            del handle
            self.dispatch_bwd_async_calls += 1
            self.events.append("dispatch_bwd_async")
            return (
                grad_recv_x.clone(),
                (None if grad_recv_topk_weights is None else grad_recv_topk_weights.clone()),
                _FakeEvt(self.events, f"db{self.dispatch_bwd_async_calls}"),
            )

    class _FakeDispatcher:
        def __init__(self, num_experts: int) -> None:
            self.backend = _FakeBackend(num_experts)
            self.needs_wire_pad = False
            self.dispatch_group = None

        def _ensure_buffer(self, _n, _k) -> None:
            return None

    class _FakeOwner:
        def __init__(self, num_experts: int, hidden: int, ep_size: int) -> None:
            self.dispatcher = _FakeDispatcher(num_experts)
            self.experts_per_rank = num_experts
            self.hidden_dim = hidden
            self.ep_size = ep_size
            self._gptoss_alpha = 1.702
            self._gptoss_limit = 7.0

        def _perf(self, _name: str):
            class _NoopCtx:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            return _NoopCtx()

        def _require_recv_counts(self, counts):
            return counts

    # Verify roofline gating thresholds: weight-BW-bound EP2/EP4 stay 1-wave (avoids doubling W1/W2 reads and
    # DeepEP launch overhead), EP8 activates 2-wave at T >= 2048, and HALO_GPTOSS_TWO_WAVE_BWD=force overrides.
    monkeypatch.setenv("HALO_GPTOSS_TWO_WAVE_BWD", "1")
    d_ep2 = _FakeDispatcher(16)
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 1024, 4, 16, 2, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 2048, 4, 16, 2, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 4096, 4, 16, 2, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 8192, 4, 16, 2, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 16384, 4, 16, 2, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 4096, 4, 8, 4, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 256, 4, 4, 8, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 512, 4, 4, 8, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 1024, 4, 4, 8, torch.device("cpu")) is False
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 2048, 4, 4, 8, torch.device("cpu")) is True
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 4096, 4, 4, 8, torch.device("cpu")) is True
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 8192, 4, 4, 8, torch.device("cpu")) is True
    monkeypatch.setenv("HALO_GPTOSS_TWO_WAVE_BWD", "force")
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 4096, 4, 16, 2, torch.device("cpu")) is True
    monkeypatch.setenv("HALO_GPTOSS_TWO_WAVE_BWD", "0")
    assert gptoss_sonic_moe._resolve_two_wave_backward(d_ep2, 8192, 4, 4, 8, torch.device("cpu")) is False

    # Verify exact forward + backward numerical parity AND 4/4 async ordering between 1-wave and 2-wave (with empty
    # experts in Wave 1!).
    torch.manual_seed(13)
    num_tokens, top_k, num_experts, hidden, inter = 16, 2, 4, 16, 12
    x0 = torch.randn(num_tokens, hidden, dtype=torch.float32)
    experts_w0 = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 1], [2, 3], [1, 2], [0, 3]], dtype=torch.long)
    experts_w1 = torch.tensor([[0, 2]] * 8, dtype=torch.long)
    experts = torch.cat((experts_w0, experts_w1), dim=0)
    w_raw = torch.softmax(torch.randn(num_tokens, top_k, dtype=torch.float32), dim=-1)
    w1_base = torch.randn(num_experts, hidden, 2 * inter) * 0.2
    w2_base = torch.randn(num_experts, inter, hidden) * 0.2
    b1_base = torch.randn(num_experts, 2 * inter) * 0.1
    b2_base = torch.randn(num_experts, hidden) * 0.1
    grad_out = torch.randn(num_tokens, hidden)

    def _run_mode(env_val: str):
        monkeypatch.setenv("HALO_GPTOSS_TWO_WAVE_BWD", env_val)
        owner = _FakeOwner(num_experts, hidden, ep_size=2)
        x = x0.clone().requires_grad_(True)
        sw = w_raw.clone().requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        b1 = b1_base.clone().requires_grad_(True)
        b2 = b2_base.clone().requires_grad_(True)
        out = gptoss_sonic_moe.EPGptOssSonicDispatchComputeCombine.apply(
            x, experts, sw, w1, w2, b1, b2, owner, torch.float32, "grouped_mm"
        )
        out.backward(grad_out)
        return out.detach(), (x.grad, sw.grad, w1.grad, w2.grad, b1.grad, b2.grad), owner.dispatcher.backend

    out_1w, grads_1w, be_1w = _run_mode("0")
    out_2w, grads_2w, be_2w = _run_mode("force")
    assert be_1w.dispatch_fwd_async_calls == 0 and be_1w.combine_fwd_async_calls == 0
    assert be_1w.combine_bwd_async_calls == 0 and be_1w.dispatch_bwd_async_calls == 1
    assert be_2w.dispatch_fwd_async_calls == 1 and be_2w.combine_fwd_async_calls == 1
    assert be_2w.combine_bwd_async_calls == 1 and be_2w.dispatch_bwd_async_calls == 2
    assert be_2w.events == [
        "dispatch_fwd",
        "dispatch_fwd_async",
        "wait:d1",
        "combine_fwd_async",
        "wait:c0",
        "combine_fwd",
        "combine_bwd",
        "combine_bwd_async",
        "wait:cb1",
        "dispatch_bwd_async",
        "wait:db1",
        "dispatch_bwd_async",
        "wait:db2",
    ]
    torch.testing.assert_close(out_2w, out_1w, rtol=1e-5, atol=1e-5)
    for g2, g1 in zip(grads_2w, grads_1w, strict=True):
        torch.testing.assert_close(g2, g1, rtol=1e-5, atol=1e-5)


def test_fsdp2_ep_6_layer_units_and_deepep_async_ops(monkeypatch):
    assert EP_LAYERS_PER_UNIT == 6
    assert EP_UNIT_MAX_BYTES == 256 * 1024 * 1024

    # 24 layers fit cleanly in 4 units of 6 (or 6 units of 4 under 256 MiB cap on 53 MiB/layer GPT-OSS-20B).
    layers = [nn.Linear(64, 64, bias=False) for _ in range(24)]
    splits = [[] for _ in layers]
    left_out = [IdentityParamSet() for _ in layers]
    units = _layer_units(layers, splits, left_out, EP_LAYERS_PER_UNIT, max_unit_bytes=64 * 64 * 4 * 6)
    assert units == [list(range(0, 6)), list(range(6, 12)), list(range(12, 18)), list(range(18, 24))]

    # _ElasticBackend._resolve_num_sms caps intranode EP2 at 12, keeps EP8 & cross-domain uncapped, and
    # pads BEFORE buffer.capture() across all 4 async DeepEP ops with input keepalive.
    class _StubHandle:
        num_recv_tokens_per_expert_list = [2, 2]

    class _StubBuf:
        def __init__(self):
            self.order = []
            self.dispatch_calls = []
            self.combine_calls = []

        def get_theoretical_num_sms(self, _e, _k):
            return 22

        def capture(self):
            self.order.append("capture")
            return "prev_evt"

        def dispatch(self, x, **kwargs):
            self.order.append("dispatch")
            self.dispatch_calls.append(kwargs)
            return x, kwargs.get("topk_idx"), kwargs.get("topk_weights"), _StubHandle(), "done_evt"

        def combine(self, x, **kwargs):
            self.order.append("combine")
            self.combine_calls.append(kwargs)
            return x, kwargs.get("topk_weights"), "done_evt"

    def _make_be(ep_size: int, spans_domains: bool):
        disp = SimpleNamespace(hidden_dim=2880, num_experts=32, ep_size=ep_size, spans_domains=spans_domains)
        be = _ElasticBackend(disp)
        be._arena = SimpleNamespace(buffer=_StubBuf(), capacity=128)
        be._resolved_num_sms = be._resolve_num_sms(4)
        orig_pad = be._pad

        def _tracked_pad(t):
            be.buffer.order.append("pad")
            return orig_pad(t)

        be._pad = _tracked_pad
        return be

    be_ep2_intra = _make_be(ep_size=2, spans_domains=False)
    be_ep2_inter = _make_be(ep_size=2, spans_domains=True)
    be_ep8_intra = _make_be(ep_size=8, spans_domains=False)
    assert be_ep2_intra._resolved_num_sms == 12
    assert be_ep2_inter._resolved_num_sms == 22
    assert be_ep8_intra._resolved_num_sms == 22

    # Forward async dispatch & combine: pad MUST run BEFORE capture(), keepalive preserves padded_x, and killswitch works.
    monkeypatch.setenv("HALO_EP_ASYNC_FORWARD", "1")
    x_in = torch.zeros(4, 2880)
    idx_in = torch.zeros(4, 4, dtype=torch.long)
    w_in = torch.ones(4, 4, dtype=torch.float32)
    be_ep2_intra.buffer.order.clear()
    rx, _, _, h, rcnt, d_evt, d_keep = be_ep2_intra.dispatch_forward_async(x_in, idx_in, w_in, keep_wire_width=True)
    assert rx.shape == (4, 3072) and rcnt == (2, 2) and d_evt == "done_evt" and len(d_keep) == 4
    assert d_keep[1].shape == (4, 3072)
    assert be_ep2_intra.buffer.order == ["pad", "capture", "dispatch"]
    assert be_ep2_intra.buffer.dispatch_calls[-1]["async_with_compute_stream"] is True
    assert be_ep2_intra.buffer.dispatch_calls[-1]["allocate_on_comm_stream"] is True

    be_ep2_intra.buffer.order.clear()
    cx, c_evt, c_keep = be_ep2_intra.combine_forward_async(rx, w_in, h)
    assert cx.shape == (4, 2880) and c_evt == "done_evt" and len(c_keep) == 3
    assert be_ep2_intra.buffer.order == ["pad", "capture", "combine"]
    assert be_ep2_intra.buffer.combine_calls[-1]["async_with_compute_stream"] is True
    assert be_ep2_intra.buffer.combine_calls[-1]["allocate_on_comm_stream"] is True

    monkeypatch.setenv("HALO_EP_ASYNC_FORWARD", "0")
    _, _, _, _, _, d_evt_sync, d_keep_sync = be_ep2_intra.dispatch_forward_async(x_in, idx_in, w_in)
    _, c_evt_sync, c_keep_sync = be_ep2_intra.combine_forward_async(rx, w_in, h)
    assert d_evt_sync is None and d_keep_sync == ()
    assert c_evt_sync is None and c_keep_sync == ()

    # Backward async combine_backward & dispatch_backward: pad runs BEFORE capture() and respects killswitch.
    monkeypatch.setenv("HALO_EP_ASYNC_BACKWARD", "1")
    be_ep2_intra.buffer.order.clear()
    g_out, evt = be_ep2_intra.combine_backward_async(torch.zeros(4, 2880), h)
    assert g_out.shape == (4, 2880) and evt == "done_evt"
    assert be_ep2_intra.buffer.order == ["pad", "capture", "dispatch"]
    assert be_ep2_intra.buffer.dispatch_calls[-1]["async_with_compute_stream"] is True
    assert be_ep2_intra.buffer.dispatch_calls[-1]["allocate_on_comm_stream"] is True
    monkeypatch.setenv("HALO_EP_ASYNC_BACKWARD", "0")
    _, evt_sync = be_ep2_intra.combine_backward_async(torch.zeros(4, 2880), h)
    assert evt_sync is None


def test_adamw_bf16_blocks_32_and_static_chunk_layout_cache():
    if AdamWBF16 is None:
        pytest.skip("AdamWBF16 requires triton")
    assert _BLOCKS_PER_PROGRAM == 32

    p1 = nn.Parameter(torch.randn(128, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    ea1, easq1 = torch.zeros_like(p1), torch.zeros_like(p1)
    ea2, easq2 = torch.zeros_like(p2), torch.zeros_like(p2)
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    st1 = {"step": 1, "exp_avg": ea1, "exp_avg_sq": easq1}
    st2 = {"step": 1, "exp_avg": ea2, "exp_avg_sq": easq2}
    u_step1 = [_fused_update(p1, "p1", st1, group), _fused_update(p2, "p2", st2, group)]
    idx1, hp1, np1 = _launch_tables(u_step1)
    layout = _StaticChunkLayout(u_step1, idx1.clone(), hp1.clone(), np1)

    # Step 2: allocate fresh grads at DIFFERENT addresses & bump step -> layout refreshes in place matching fresh tables!
    st1["step"] = 2
    st2["step"] = 2
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    u_step2 = [_fused_update(p1, "p1", st1, group), _fused_update(p2, "p2", st2, group)]
    ref_idx2, ref_hp2, ref_np2 = _launch_tables(u_step2)
    got = layout.try_refresh(u_step2)
    assert got is not None
    got_idx2, got_hp2, got_np2 = got
    assert got_np2 == ref_np2
    assert torch.equal(got_idx2, ref_idx2)
    assert torch.equal(got_hp2, ref_hp2)

    # Moved parameter pointer cleanly invalidates cached layout.
    p3 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p3.grad = torch.randn_like(p3)
    st3 = {"step": 2, "exp_avg": ea2, "exp_avg_sq": easq2}
    assert layout.try_refresh([u_step2[0], _fused_update(p3, "p2", st3, group)]) is None


def test_static_block_graph_runner_guards_and_gpt_oss_patching(monkeypatch):
    # Leaf-module hook / DTensor checks.
    lin = nn.Linear(8, 8)
    assert cuda_graph_blocks._leaf_modules_graph_eligible([lin], allow_cpu=True) is True
    handle = lin.register_forward_hook(lambda _m, _i, o: o)
    assert cuda_graph_blocks._leaf_modules_graph_eligible([lin], allow_cpu=True) is False
    handle.remove()

    # Layer parameter pointer guard detects parameter replacement.
    guards = cuda_graph_blocks._layer_param_guards([lin])
    assert cuda_graph_blocks._validate_layer_param_guards([lin], guards) is True
    lin.weight = nn.Parameter(lin.weight.detach().clone())
    assert cuda_graph_blocks._validate_layer_param_guards([lin], guards) is False

    # Warmup skip + grad-accum guard (skips microstep 2 of step 1 when p.grad is non-None).
    layer = nn.Linear(8, 8)
    runner = cuda_graph_blocks.StaticBlockGraphRunner(allow_cpu_for_test=True, warmup_steps=1)

    def _builder(m):
        return (lambda x, c, s: (x, x, x), (m,), lambda r, a: (r, a), (m,))

    with runner.step_scope(
        [layer], batch_size=1, seq_len=4, device=torch.device("cpu"), all_tier_0=True, build_layer_fns=_builder
    ) as r1:
        assert r1 is None  # step 1 warmup
    layer.weight.grad = torch.zeros_like(layer.weight)
    with runner.step_scope(
        [layer], batch_size=1, seq_len=4, device=torch.device("cpu"), all_tier_0=True, build_layer_fns=_builder
    ) as r_ga:
        assert r_ga is None  # skipped while step-1 grad is still accumulated!
    layer.weight.grad = None
    with runner.step_scope(
        [layer], batch_size=1, seq_len=4, device=torch.device("cpu"), all_tier_0=True, build_layer_fns=_builder
    ) as r2:
        assert r2 is runner and runner.is_observing is True
    assert runner.is_observing is False

    # FSDP2-wrapped layers are immediately rejected and disable StaticBlockGraphRunner without ever entering capture.
    fsdp_layer = nn.Linear(8, 8)
    fsdp_layer.__class__ = type("FSDPLinear", (FSDPModule, nn.Linear), {"_get_fsdp_state": lambda self: None})
    assert cuda_graph_blocks._is_single_gpu_plain_model([fsdp_layer], allow_cpu=True) is False
    fsdp_runner = cuda_graph_blocks.StaticBlockGraphRunner(allow_cpu_for_test=True, warmup_steps=0)
    with fsdp_runner.step_scope(
        [fsdp_layer], batch_size=1, seq_len=4, device=torch.device("cpu"), all_tier_0=True, build_layer_fns=_builder
    ) as r_fsdp:
        assert r_fsdp is None
    assert fsdp_runner._disabled is True and fsdp_runner.is_observing is False

    # Multi-stream PCIe offload stays off on EP runs by default (strict 2-stream allocator law), opt-in via force.
    class _StubGcLayer(gc_plan.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(4, 4)

        def forward(self, x):
            return self.mlp(x)

    stub_model = nn.Module()
    stub_model.config = SimpleNamespace(model_type="gpt_oss", output_router_logits=False)
    stub_model.layers = nn.ModuleList([_StubGcLayer()])
    stub_cfg = SimpleNamespace(
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={},
        torch_compile=False,
        auto_find_batch_size=False,
        per_device_train_batch_size=1,
    )
    stub_par_ep = SimpleNamespace(
        has_ep_group=True,
        is_cp_mode=False,
        needs_ep_layers=True,
        pp_size=1,
        ep_group_size=2,
        fsdp_reshard_after_forward=False,
    )
    stub_par_cp = SimpleNamespace(
        has_ep_group=False,
        is_cp_mode=True,
        needs_ep_layers=False,
        pp_size=1,
        ep_group_size=1,
        fsdp_reshard_after_forward=False,
    )
    stub_trainer = SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(total_memory=140 * 2**30))
    monkeypatch.setattr(gc_plan_cb, "rank_min", lambda vals: vals)
    monkeypatch.delenv("HALO_TAPESAC_OFFLOAD", raising=False)
    cb_ep = gc_plan_cb.maybe_build_auto_tapesac_callback(stub_cfg, stub_model, stub_par_ep, stub_trainer)
    cb_cp = gc_plan_cb.maybe_build_auto_tapesac_callback(stub_cfg, stub_model, stub_par_cp, stub_trainer)
    assert cb_ep is not None and cb_ep.allow_offload is False
    assert cb_cp is not None and cb_cp.allow_offload is True
    monkeypatch.setenv("HALO_TAPESAC_OFFLOAD", "force")
    cb_ep_force = gc_plan_cb.maybe_build_auto_tapesac_callback(stub_cfg, stub_model, stub_par_ep, stub_trainer)
    assert cb_ep_force is not None and cb_ep_force.allow_offload is True
    monkeypatch.delenv("HALO_TAPESAC_OFFLOAD", raising=False)

    # apply_gpt_oss_patches installs model + decoder layer + attention patches idempotently.
    monkeypatch.setattr(
        modeling_gpt_oss.GptOssForCausalLM, "forward", gpt_oss_family.UPSTREAM_GPT_OSS_CAUSAL_LM_FORWARD
    )
    monkeypatch.setattr(modeling_gpt_oss.GptOssModel, "forward", gpt_oss_family.UPSTREAM_GPT_OSS_MODEL_FORWARD)
    monkeypatch.setattr(
        modeling_gpt_oss.GptOssDecoderLayer, "forward", gpt_oss_family.UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD
    )
    monkeypatch.setattr(modeling_gpt_oss.GptOssAttention, "forward", UPSTREAM_GPT_OSS_ATTENTION_FORWARD)
    apply_gpt_oss_patches()
    assert modeling_gpt_oss.GptOssModel.forward is gpt_oss_family._gpt_oss_model_forward
    assert getattr(modeling_gpt_oss.GptOssDecoderLayer.forward, "__wrapped__", None) is (
        gpt_oss_family._gpt_oss_decoder_layer_forward
    )
    apply_gpt_oss_patches()  # idempotent


def test_tapesac_pcie_tier_offload_ram_cap_pareto_and_exact_roundtrip(tmp_path):
    # 1. /proc/meminfo 25% per-rank cap and 32 GiB hard ceiling.
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       1048576000 kB\nMemAvailable:   524288000 kB\n", encoding="utf-8")
    # 500 GiB available -> 25% = 125 GiB / 8 ranks = 15.625 GiB (under 32 GiB cap).
    avail_8 = gc_plan.available_host_offload_bytes(8, meminfo_path=str(meminfo))
    assert avail_8 == int(500 * 2**30 * 0.25) // 8
    # 1 rank -> 125 GiB capped at 32 GiB.
    assert gc_plan.available_host_offload_bytes(1, meminfo_path=str(meminfo)) == 32 * 2**30
    assert gc_plan.available_host_offload_bytes(1, meminfo_path=str(tmp_path / "missing")) == 0

    # 2. PCIe Gen5 Pareto gate: accepts 45 MB/ms (dma=5.5ms <= 0.85*20ms), rejects slow 5 MB/ms (dma=50ms > 17ms).
    gib = 2**30
    step = gc_plan.StepMemory(
        peak=40 * gib,
        head_phase_peak=40 * gib,
        backward_peak=40 * gib,
        layer_recompute_bytes=250 * 2**20,
        layer_input_bytes=10 * 2**20,
        reserved_peak=42 * gib,
        non_torch_bytes=2 * gib,
    )
    rem_fast, off_fast, _ = gc_plan.resolve_offload_count(
        step,
        num_layers=24,
        checkpointed_count=16,
        gpu_budget_bytes=45 * gib,
        host_budget_bytes=16 * gib,
        pcie_bw_bytes_per_ms=45 * 2**20,
        layer_fwd_ms=20.0,
    )
    assert off_fast == 16 and rem_fast == 0

    rem_slow, off_slow, _ = gc_plan.resolve_offload_count(
        step,
        num_layers=24,
        checkpointed_count=16,
        gpu_budget_bytes=45 * gib,
        host_budget_bytes=16 * gib,
        pcie_bw_bytes_per_ms=5 * 2**20,
        layer_fwd_ms=20.0,
    )
    assert off_slow == 0 and rem_slow == 16

    # 3. End-to-end saved_tensors_hooks pack/unpack exact forward+backward gradient parity on a 4-layer model.
    class _ToyBlock(GradientCheckpointingLayer):
        def __init__(self, dim: int):
            super().__init__()
            self.w1 = nn.Linear(dim, dim * 2)
            self.w2 = nn.Linear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.w2(F.silu(self.w1(x)))

    class _ToyModel(nn.Module):
        def __init__(self, dim: int = 32):
            super().__init__()
            self.layers = nn.ModuleList([_ToyBlock(dim) for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(99)
    m_ref = _ToyModel(32)
    m_off = copy.deepcopy(m_ref)
    for layer in m_off.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

    applied_ckpt, mgr = gc_plan.apply_offload_checkpointing_policy(
        m_off,
        checkpointed_count=1,
        offload_count=3,
        host_budget_bytes=10 * 2**20,
        min_tensor_bytes=64,
        allow_cpu_for_test=True,
    )
    assert applied_ckpt == 1 and mgr is not None
    assert len(mgr.offload_layers) == 3

    x_ref = torch.randn(4, 16, 32, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)
    loss_ref = (m_ref(x_ref) ** 2).sum()
    loss_ref.backward()
    loss_off = (m_off(x_off) ** 2).sum()
    loss_off.backward()

    assert mgr._host_bytes_allocated > 0  # Actually offloaded activations (and skipped nn.Parameters)!
    torch.testing.assert_close(loss_off, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_off.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for p_o, p_r in zip(m_off.parameters(), m_ref.parameters(), strict=True):
        torch.testing.assert_close(p_o.grad, p_r.grad, rtol=1e-5, atol=1e-5)
    mgr.clear_step()
    assert mgr._layer_handles == {}


def test_quack_per_op_plan_routing_and_shape_keyed_lookup(monkeypatch):
    """Per-op 3-way QuACK tile routing honors independent fc1/fc2/dx2/dx1/dw1/dw2 plans, grouped_mm fallback,
    legacy single-config plans, and shape-keyed cache lookup."""
    c_fc1 = gptoss_sonic_moe._SM90_QUACK_BY_NAME["128x192_pp"]
    c_fc2 = gptoss_sonic_moe._SM90_QUACK_BY_NAME["128x160_pp"]
    c_dx2 = gptoss_sonic_moe._SM90_QUACK_BY_NAME["256x160_coop"]
    c_dw1 = gptoss_sonic_moe._SM90_QUACK_BY_NAME["128x128_pp"]

    plan = gptoss_sonic_moe._QuackBackendPlan(
        mode="quack_full",
        varlen_m_cfg=c_fc1,
        varlen_k_cfg=c_dw1,
        cfg_fc1=c_fc1,
        cfg_fc2=c_fc2,
        cfg_dx2=c_dx2,
        cfg_dx1=None,
        cfg_dw1=c_dw1,
        cfg_dw2=None,
        fc1_mode="gather",
        dx2_mode="plain",
    )
    assert gptoss_sonic_moe._resolve_varlen_m_op(plan, "fc1") == ("gather", c_fc1)
    assert gptoss_sonic_moe._resolve_varlen_m_op(plan, "dx2") == ("plain", c_dx2)
    assert gptoss_sonic_moe._resolve_varlen_m_op(plan, "fc2") == ("plain", c_fc2)
    assert gptoss_sonic_moe._resolve_varlen_m_op(plan, "dx1") == ("grouped_mm", None)
    assert gptoss_sonic_moe._resolve_varlen_k_op(plan, "dw1") == (False, c_dw1)
    assert gptoss_sonic_moe._resolve_varlen_k_op(plan, "dw2") == (True, None)

    # Explicit grouped_mm override on a gathered op forces grouped_mm even though varlen_m_cfg is set.
    plan_gmm = plan._replace(fc1_mode="grouped_mm", cfg_fc1=None)
    assert gptoss_sonic_moe._resolve_varlen_m_op(plan_gmm, "fc1") == ("grouped_mm", None)

    # Legacy single-config plan (per-op fields default to None / "") still routes through varlen_m_cfg/varlen_k_cfg.
    legacy = gptoss_sonic_moe._QuackBackendPlan("quack_full", c_fc1, c_dw1)
    assert gptoss_sonic_moe._resolve_varlen_m_op(legacy, "fc1") == ("default", c_fc1)
    assert gptoss_sonic_moe._resolve_varlen_m_op(legacy, "fc2") == ("default", c_fc1)
    assert gptoss_sonic_moe._resolve_varlen_k_op(legacy, "dw2") == (False, c_dw1)

    # Shape-keyed cache lookup prefers exact (dev_idx, dtype, E, H, M) over (dev_idx, dtype) fallback.
    fake_cache: dict[tuple, object] = {
        (0, torch.bfloat16): legacy,
        (0, torch.bfloat16, 16, 2880, 2880): plan,
    }
    monkeypatch.setattr(gptoss_sonic_moe, "_quack_plan_cache", fake_cache)
    assert (
        gptoss_sonic_moe._lookup_quack_plan(
            torch.device("cuda", 0), torch.bfloat16, num_experts=16, hidden=2880, intermediate=2880
        )
        is plan
    )
    assert (
        gptoss_sonic_moe._lookup_quack_plan(
            torch.device("cuda", 0), torch.bfloat16, num_experts=4, hidden=2880, intermediate=2880
        )
        is legacy
    )
    assert (
        gptoss_sonic_moe._lookup_quack_plan(
            torch.device("cuda", 1), torch.bfloat16, num_experts=16, hidden=2880, intermediate=2880
        )
        is None
    )


def test_one_wave_deferred_bias_reduction_exact_parity():
    """Deferring db1/db2 split reductions into the dispatch_backward overlap window matches eager backward exactly."""
    torch.manual_seed(31)
    n_tok, top_k, n_exp, hidden, inter = 16, 2, 5, 16, 12
    # Expert 3 intentionally receives 0 tokens.
    experts = torch.tensor(
        [[0, 1], [1, 2], [2, 4], [0, 4]] * 4,
        dtype=torch.long,
    )
    scores = torch.softmax(torch.randn(n_tok, top_k), dim=-1)
    x = torch.randn(n_tok, hidden)
    d_out = torch.randn(n_tok, hidden)
    w1 = torch.randn(n_exp, hidden, 2 * inter) * 0.2
    w2 = torch.randn(n_exp, inter, hidden) * 0.2
    b1 = torch.randn(n_exp, 2 * inter) * 0.1
    b2 = torch.randn(n_exp, hidden) * 0.1

    counts = tuple(int((experts == e).sum().item()) for e in range(n_exp))
    sorted_tok, sorted_w, sorted_exp, offs, cu_offs, lpt, inv_map, _ = gptoss_sonic_moe.sort_routing_by_expert_sonic(
        experts, scores, n_exp, counts
    )
    _, gate_up, cu_offs, lpt, a_idx, _, _, _ = gptoss_sonic_moe._sonic_expert_forward_body(
        x,
        sorted_w,
        w1,
        w2,
        b1,
        b2,
        sorted_tok,
        sorted_exp,
        offs,
        inv_map,
        counts,
        hidden,
        hidden,
        1.702,
        7.0,
        x.dtype,
        "grouped_mm",
        cu_offs=cu_offs,
        lpt_perm=lpt,
    )
    dx_e, ds_e, act_e, dh_e, db1_e, db2_e = gptoss_sonic_moe._sonic_expert_backward_dx_and_db(
        d_out,
        x,
        gate_up,
        sorted_w,
        w1,
        w2,
        b1,
        b2,
        sorted_tok,
        sorted_exp,
        offs,
        cu_offs,
        lpt,
        a_idx,
        inv_map,
        hidden_dim=hidden,
        wire_hidden=hidden,
        alpha=1.702,
        limit=7.0,
        output_dtype=x.dtype,
        quack_mode="grouped_mm",
        need_dx=True,
        need_ds=True,
        need_db1=True,
        need_db2=True,
        defer_bias_reduce=False,
    )
    dx_d, ds_d, act_d, dh_d, db1_raw, db2_raw = gptoss_sonic_moe._sonic_expert_backward_dx_and_db(
        d_out,
        x,
        gate_up,
        sorted_w,
        w1,
        w2,
        b1,
        b2,
        sorted_tok,
        sorted_exp,
        offs,
        cu_offs,
        lpt,
        a_idx,
        inv_map,
        hidden_dim=hidden,
        wire_hidden=hidden,
        alpha=1.702,
        limit=7.0,
        output_dtype=x.dtype,
        quack_mode="grouped_mm",
        need_dx=True,
        need_ds=True,
        need_db1=True,
        need_db2=True,
        defer_bias_reduce=True,
    )
    db1_d = gptoss_sonic_moe._finalize_deferred_bias(db1_raw, b1.dtype)
    db2_d = gptoss_sonic_moe._finalize_deferred_bias(db2_raw, b2.dtype)
    for got, ref in (
        (dx_d, dx_e),
        (ds_d, ds_e),
        (act_d, act_e),
        (dh_d, dh_e),
        (db1_d, db1_e),
        (db2_d, db2_e),
    ):
        assert torch.equal(got, ref)
    assert torch.all(db1_d[3] == 0) and torch.all(db2_d[3] == 0)
    # Also verify 3D partial-split reduction in _finalize_deferred_bias directly.
    partials = torch.randn(4, n_exp, hidden, dtype=torch.float32)
    reduced = gptoss_sonic_moe._finalize_deferred_bias(partials, torch.bfloat16)
    assert reduced.dtype == torch.bfloat16
    assert torch.equal(reduced, partials.sum(dim=0).to(torch.bfloat16))
    assert gptoss_sonic_moe._finalize_deferred_bias(None, torch.bfloat16) is None


def test_adamw_bf16_staging_pool_reuse_first_and_sm90_streaming_dispatch(monkeypatch):
    """_LaunchStagingPool reuses completed slots before allocating new pinned buffers, enforces 16B alignment,
    records completion events even on launch exceptions, and dispatches SM90 streaming kernel cleanly."""
    if adamw_bf16 is None:
        pytest.skip("triton / adamw_bf16 unavailable")

    for k in (1, 2, 7, 15, 256):
        idx_i64, hp_off_i64, hp_i64, total_i64 = adamw_bf16._packed_i64_layout(k)
        assert idx_i64 == 7 * k
        assert hp_off_i64 >= idx_i64 and hp_off_i64 % 2 == 0  # 16-byte aligned start for fp32 hparams
        assert hp_i64 == 4 * k
        assert total_i64 == hp_off_i64 + hp_i64

    alloc_count = 0

    class _FakeEvent:
        def __init__(self, ready: bool = True):
            self.ready = ready
            self.sync_calls = 0
            self.recorded = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.sync_calls += 1
            self.ready = True

        def record(self, _stream=None) -> None:
            self.recorded += 1

    class _FakeSlot:
        def __init__(self, _device, capacity: int):
            nonlocal alloc_count
            alloc_count += 1
            self.capacity = capacity
            self.event = _FakeEvent(ready=True)
            self.used = False
            self.in_flight = False

    monkeypatch.setattr(adamw_bf16, "_LaunchStagingSlot", _FakeSlot)
    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    fake_stream = object()

    # Acquire slot 0, finish & mark ready -> next acquire reuses slot 0 without allocating a second slot!
    s0 = pool.acquire(16)
    assert s0.in_flight is True
    adamw_bf16._finish_staging_slot(s0, torch.device("cpu"), stream=fake_stream)
    assert s0.used is True and s0.in_flight is False
    s0_again = pool.acquire(16)
    assert s0_again is s0 and alloc_count == 1
    adamw_bf16._finish_staging_slot(s0_again, torch.device("cpu"), stream=fake_stream)

    # While slot 0 is pending GPU completion (not ready), acquiring grows to slot 1.
    s0.event.ready = False
    s1 = pool.acquire(16)
    assert s1 is not s0 and alloc_count == 2
    adamw_bf16._finish_staging_slot(s1, torch.device("cpu"), stream=fake_stream)
    s1.event.ready = False

    # Completing slot 0 lets the next acquire immediately reuse slot 0 rather than growing to slot 2.
    s0.event.ready = True
    s_reused = pool.acquire(16)
    assert s_reused is s0 and alloc_count == 2
    adamw_bf16._finish_staging_slot(s_reused, torch.device("cpu"), stream=fake_stream)

    # Growing beyond existing capacity reallocates in place without exceeding pool slots.
    s_big = pool.acquire(512)
    assert s_big.capacity == 512 and alloc_count == 3
    adamw_bf16._finish_staging_slot(s_big, torch.device("cpu"), stream=fake_stream)

    # Verify _fused_adam_bf16_step records slot completion in finally even if _launch_fused raises.
    finished: list[object] = []
    sentinel_slot = _FakeSlot(torch.device("cpu"), 256)
    monkeypatch.setattr(
        adamw_bf16,
        "_resolve_chunk_tables",
        lambda updates, cache, key, dev: (torch.zeros(7, 1, dtype=torch.int64), torch.zeros(8, 1), 1),
    )
    monkeypatch.setattr(adamw_bf16, "_stage_launch_tables", lambda dev, idx, hp: (idx, hp, sentinel_slot))
    monkeypatch.setattr(adamw_bf16, "_finish_staging_slot", lambda slot, dev: finished.append(slot))
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _dev: 256)
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    p = torch.zeros(16, dtype=torch.bfloat16)
    upd = adamw_bf16._FusedUpdate(p, (p, p, p, p), (0.9, 0.999, 1e-3, 1.0, 1e-8, 1.0, 0.1, 0.001), 0, (True,) * 5)
    with pytest.raises(RuntimeError, match="boom"):
        adamw_bf16._fused_adam_bf16_step([upd], None, None, layout_cache={}, cache_key=("k",))
    assert finished == [sentinel_slot]

    # Verify _launch_fused routes to _adam_bf16_sr_streaming_kernel with NO_TAIL on SM90 unless _adam_bf16_sr_kernel
    # is monkeypatched.
    monkeypatch.undo()
    stream_calls: list[dict] = []
    orig_calls: list[dict] = []

    class _CaptureKernel:
        def __init__(self, sink: list[dict]):
            self.sink = sink

        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                self.sink.append({"grid": grid, **kwargs})

            return _run

    monkeypatch.setattr(adamw_bf16, "_use_streaming_bf16_kernel", lambda _dev: True)
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_streaming_kernel", _CaptureKernel(stream_calls))
    p_aligned = torch.zeros(adamw_bf16.SR_BLOCK_SIZE, dtype=torch.bfloat16)
    upd_aligned = adamw_bf16._FusedUpdate(
        p_aligned, (p_aligned,) * 4, (0.9, 0.999, 1e-3, 1.0, 1e-8, 1.0, 0.1, 0.001), 0, (True,) * 5
    )
    adamw_bf16._launch_fused(
        [upd_aligned], torch.zeros(7, 1, dtype=torch.int64), torch.zeros(8, 1), 1, None, None, 256
    )
    assert len(stream_calls) == 1 and stream_calls[0]["NO_TAIL"] is True

    p_odd = torch.zeros(adamw_bf16.SR_BLOCK_SIZE + 7, dtype=torch.bfloat16)
    upd_odd = adamw_bf16._FusedUpdate(
        p_odd, (p_odd,) * 4, (0.9, 0.999, 1e-3, 1.0, 1e-8, 1.0, 0.1, 0.001), 0, (False, True, True, True, True)
    )
    adamw_bf16._launch_fused([upd_odd], torch.zeros(7, 1, dtype=torch.int64), torch.zeros(8, 1), 1, None, None, 256)
    assert len(stream_calls) == 2 and stream_calls[1]["NO_TAIL"] is False

    # Monkeypatching _adam_bf16_sr_kernel bypasses the streaming fast path so launcher tests intercept it directly.
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _CaptureKernel(orig_calls))
    adamw_bf16._launch_fused(
        [upd_aligned], torch.zeros(7, 1, dtype=torch.int64), torch.zeros(8, 1), 1, None, None, 256
    )
    assert len(stream_calls) == 2 and len(orig_calls) == 1


def test_norm_staging_pool_and_valid_count_ring_reuse_first(monkeypatch):
    """Both _NormStagingPool and _ValidCountRing reuse completed slots before calling pin_memory()."""
    norm_allocs = 0
    ring_allocs = 0

    class _Evt:
        def __init__(self):
            self.ready = True
            self.syncs = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.syncs += 1
            self.ready = True

    class _FakeNormSlot:
        def __init__(self, _dev):
            nonlocal norm_allocs
            norm_allocs += 1
            self.event = _Evt()
            self.used = False

    class _FakeValidSlot:
        def __init__(self):
            nonlocal ring_allocs
            ring_allocs += 1
            self.event = _Evt()
            self.used = False

    monkeypatch.setattr(fused_grad_norm, "_NormStagingSlot", _FakeNormSlot)
    npool = fused_grad_norm._NormStagingPool(torch.device("cpu"))
    n0 = npool.acquire()
    n0.used = True
    assert npool.acquire() is n0 and norm_allocs == 1
    n0.event.ready = False
    n1 = npool.acquire()
    assert n1 is not n0 and norm_allocs == 2
    n0.event.ready = True
    assert npool.acquire() is n0 and norm_allocs == 2

    monkeypatch.setattr(gpt_oss_family, "_ValidCountSlot", _FakeValidSlot)
    vring = gpt_oss_family._ValidCountRing()
    v0 = vring.acquire()
    v0.used = True
    assert vring.acquire() is v0 and ring_allocs == 1
    v0.event.ready = False
    v1 = vring.acquire()
    assert v1 is not v0 and ring_allocs == 2
    v0.event.ready = True
    assert vring.acquire() is v0 and ring_allocs == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("weight_grad", [True, False], ids=["w_grad", "w_frozen"])
def test_fused_add_rmsnorm_parity_and_decoder_layer_guards(dtype, weight_grad, monkeypatch):
    """fused_add_rmsnorm matches GptOssRMSNorm(residual + delta) in forward+backward and _can_use_fused_add_rmsnorm
    rejects hooked/FSDP2/DTensor/non-zero-offset norms."""
    torch.manual_seed(77)
    b, s, d = 2, 11, 64
    norm = modeling_gpt_oss.GptOssRMSNorm(d, eps=1e-5).to(dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(d, dtype=dtype) * 0.5 + 1.0)
    norm.weight.requires_grad_(weight_grad)

    r_ref = torch.randn(b, s, d, dtype=dtype, requires_grad=True)
    d_ref = torch.randn(b, s, d, dtype=dtype, requires_grad=True)
    r_got = r_ref.detach().clone().requires_grad_(True)
    d_got = d_ref.detach().clone().requires_grad_(True)
    w_got = norm.weight.detach().clone().requires_grad_(weight_grad)

    h_ref = r_ref + d_ref
    y_ref = norm(h_ref)
    h_got, y_got = fused_add_rmsnorm(r_got, d_got, w_got, eps=norm.variance_epsilon)
    h_eag, y_eag = fused_add_rmsnorm_eager(r_got.detach(), d_got.detach(), w_got.detach(), eps=norm.variance_epsilon)
    assert torch.equal(h_got, h_ref) and torch.equal(h_got, h_eag)
    assert torch.equal(y_got, y_ref) and torch.equal(y_got, y_eag)

    gh = torch.randn_like(h_ref)
    gy = torch.randn_like(y_ref)
    (h_ref * gh + y_ref * gy).sum().backward()
    (h_got * gh + y_got * gy).sum().backward()
    atol = 1e-6 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(r_got.grad, r_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(d_got.grad, d_ref.grad, atol=atol, rtol=rtol)
    if weight_grad:
        torch.testing.assert_close(w_got.grad, norm.weight.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None

    # Guard checks: CPU tensor -> False; hooked / FSDP2 / DTensor / offset!=0 -> False; plain CUDA-like -> True.
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm, r_got) is False

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_x = torch.randn(b, s, d, dtype=dtype).as_subclass(_FakeCudaTensor)
    fake_w = torch.randn(d, dtype=dtype).as_subclass(_FakeCudaTensor)
    norm_fake = modeling_gpt_oss.GptOssRMSNorm(d, eps=1e-5)
    norm_fake._parameters["weight"] = nn.Parameter(fake_w)
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is True

    # Non-zero offset rejected.
    norm_fake.offset = 1.0
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is False
    norm_fake.offset = 0.0

    # FSDP2-wrapped norm rejected.
    norm_fake._get_fsdp_state = lambda: object()
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is False
    delattr(norm_fake, "_get_fsdp_state")

    # Hooked norm rejected.
    hook = norm_fake.register_forward_hook(lambda m, i, o: o)
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is False
    hook.remove()

    # DTensor weight rejected.
    norm_fake.weight._local_tensor = torch.empty(1)
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is False
    delattr(norm_fake.weight, "_local_tensor")
    assert gpt_oss_family._can_use_fused_add_rmsnorm(norm_fake, fake_x) is True

    # Verify _gpt_oss_decoder_layer_forward mid-layer fusion matches UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD exactly.
    if dtype == torch.float32 and weight_grad:
        torch.manual_seed(19)
        cfg = _tiny_gptoss_config(num_hidden_layers=1)
        layer = modeling_gpt_oss.GptOssDecoderLayer(cfg, layer_idx=0)
        x_in = torch.randn(1, 6, cfg.hidden_size, requires_grad=True)
        cos = torch.ones(1, 6, cfg.head_dim // 2)
        sin = torch.zeros(1, 6, cfg.head_dim // 2)
        ref_out = gpt_oss_family.UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD(
            layer, hidden_states=x_in, position_embeddings=(cos, sin)
        )
        fused_calls = []
        orig_fused = gpt_oss_family.fused_add_rmsnorm

        def _spy_fused(r, delta, w, eps=1e-5):
            fused_calls.append(eps)
            return orig_fused(r, delta, w, eps=eps)

        monkeypatch.setattr(gpt_oss_family, "_can_use_fused_add_rmsnorm", lambda n, h: True)
        monkeypatch.setattr(gpt_oss_family, "fused_add_rmsnorm", _spy_fused)
        got_out = gpt_oss_family._gpt_oss_decoder_layer_forward(
            layer, hidden_states=x_in, position_embeddings=(cos, sin)
        )
        assert len(fused_calls) == 1
        torch.testing.assert_close(got_out, ref_out, atol=1e-6, rtol=1e-5)


def test_gpt_oss_flash_attention_sinkless_fast_path_on_reset_sinks(monkeypatch):
    """_run_gpt_oss_flash_attention passes s_aux=None on FA3/FA2 when reset_sinks neutralized and froze sinks,
    while preserving s_aux for live frozen or trainable sinks."""
    seen_s_aux: list[object] = []

    def _fake_flash_forward(q, k, v, *args, **kwargs):
        seen_s_aux.append(kwargs.get("s_aux"))
        return q.clone()

    monkeypatch.setattr(gpt_oss_family._flash_utils, "_flash_attention_forward", _fake_flash_forward)

    cfg = _tiny_gptoss_config(num_hidden_layers=1)
    cfg._attn_implementation = "flash_attention_3"
    attn = modeling_gpt_oss.GptOssAttention(cfg, layer_idx=0)
    q = torch.randn(1, 4, cfg.num_attention_heads, cfg.head_dim)
    k = torch.randn(1, 4, cfg.num_key_value_heads, cfg.head_dim)
    v = torch.randn(1, 4, cfg.num_key_value_heads, cfg.head_dim)

    # Case 1: reset_sinks neutralized + frozen -> s_aux=None fast path.
    cfg._halo_sinks_reset = True
    attn.sinks.requires_grad_(False)
    gpt_oss_family._run_gpt_oss_flash_attention(attn, q, k, v, None, (1, 4), {})
    assert seen_s_aux[-1] is None

    # Case 2: live frozen sinks (_halo_sinks_reset=False) -> preserves s_aux tensor.
    cfg._halo_sinks_reset = False
    gpt_oss_family._run_gpt_oss_flash_attention(attn, q, k, v, None, (1, 4), {})
    assert isinstance(seen_s_aux[-1], torch.Tensor)

    # Case 3: trainable sinks even if flag were stale -> preserves s_aux tensor.
    cfg._halo_sinks_reset = True
    attn.sinks.requires_grad_(True)
    gpt_oss_family._run_gpt_oss_flash_attention(attn, q, k, v, None, (1, 4), {})
    assert isinstance(seen_s_aux[-1], torch.Tensor)


def test_linear_ce_inplace_fp32_scalar_scale_parity():
    """In-place fp32-scalar scaling and @once_differentiable chunked linear CE match exact eager CE."""
    torch.manual_seed(47)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(17, 33, dtype=dtype)
        scale = torch.tensor(0.375, dtype=torch.float32)
        expected = (x.float() * scale).to(dtype)
        got = _scale_tensor_inplace_fp32(x.clone(), scale)
        torch.testing.assert_close(got, expected, atol=1e-6 if dtype == torch.float32 else 1e-2, rtol=1e-5)

    n, h, v = 32, 24, 64
    hidden_ref = torch.randn(n, h, requires_grad=True)
    weight_ref = torch.randn(v, h, requires_grad=True)
    targets = torch.randint(0, v, (n,))
    targets[0] = -100
    targets[7] = -100
    loss_ref = F.cross_entropy(hidden_ref @ weight_ref.t(), targets, ignore_index=-100, reduction="sum")
    (loss_ref * 0.25).backward()

    hidden_got = hidden_ref.detach().clone().requires_grad_(True)
    weight_got = weight_ref.detach().clone().requires_grad_(True)
    loss_got, _ = big_chunk_linear_cross_entropy_sum(hidden_got, weight_got, targets, chunk_rows=16)
    (loss_got * 0.25).backward()
    torch.testing.assert_close(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden_got.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight_got.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_auto_tapesac_additive_fragmentation_budget_and_probe_preservation():
    """Additive fragmentation recovers real H200 ep8-cp8 VRAM budget without sacrificing headroom, and StepMemoryProbe
    preserves Step-2 peak/reserved_peak across external peak resets while keeping optimizer peak out of backward_peak."""
    gib = 2**30
    assert AUTO_TAPESAC_EP_BUDGET_FRACTION == 0.84
    assert AUTO_TAPESAC_DENSE_BUDGET_FRACTION == 0.86
    assert AUTO_TAPESAC_MAX_FRAG_OVERHEAD_FRACTION == 0.18

    # Realistic H200 ep8-cp8 16k-64k reading: peak=36 GiB, reserved=56 GiB, non_torch=4 GiB, total=140 GiB.
    # Multiplicative scaling gave only ~62.2 GiB; additive fragmentation yields 140*0.84 - 4 - 20 = 93.6 GiB.
    ep8_step = StepMemory(
        peak=36 * gib,
        head_phase_peak=35 * gib,
        backward_peak=36 * gib,
        layer_recompute_bytes=2 * gib,
        layer_input_bytes=64 * 2**20,
        reserved_peak=56 * gib,
        non_torch_bytes=4 * gib,
    )
    budget = plan_budget_bytes_for_fraction(ep8_step, 140 * gib, AUTO_TAPESAC_EP_BUDGET_FRACTION)
    expected = int(140 * gib * 0.84) - 4 * gib - 20 * gib
    assert budget == expected
    assert resolve_continuous_policy(ep8_step, 24, budget, seq_scale=1.0)[:2] == (0, False)

    # Extreme transient slab fragmentation (50 GiB delta) is capped at 18% of device VRAM (25.2 GiB on 140 GiB).
    frag_step = StepMemory(
        peak=36 * gib,
        head_phase_peak=35 * gib,
        backward_peak=36 * gib,
        layer_recompute_bytes=1 * gib,
        layer_input_bytes=64 * 2**20,
        reserved_peak=86 * gib,
        non_torch_bytes=4 * gib,
    )
    capped_budget = plan_budget_bytes_for_fraction(frag_step, 140 * gib, AUTO_TAPESAC_EP_BUDGET_FRACTION)
    assert capped_budget == int(140 * gib * 0.84) - 4 * gib - int(140 * gib * 0.18)

    # Tight EP2 16k reading (peak=102.5 GiB, reserved=121.1 GiB) stays safely 24/24 full GC.
    tight_step = StepMemory(
        peak=int(102.5 * gib),
        head_phase_peak=int(101 * gib),
        backward_peak=int(102.5 * gib),
        layer_recompute_bytes=2 * gib,
        layer_input_bytes=64 * 2**20,
        reserved_peak=int(121.1 * gib),
        non_torch_bytes=4 * gib,
    )
    tight_budget = plan_budget_bytes_for_fraction(tight_step, 140 * gib, AUTO_TAPESAC_EP_BUDGET_FRACTION)
    assert resolve_continuous_policy(tight_step, 24, tight_budget, seq_scale=1.0)[:2] == (24, False)

    # Single-rank additive world consensus preserves exact peak + additive fragmentation delta.
    world = step_memory_across_ranks_additive(ep8_step)
    assert world == ep8_step

    # StepMemoryProbe preserves Step-2 peak/backward_peak/reserved_peak even if another callback resets peak stats
    # after mark_backward_end(), while preserving reading.peak > reading.backward_peak when optimizer peak is higher.
    class _ToyLayer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    class _ToyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_ToyLayer(), _ToyLayer()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = _ToyBackbone()
    for layer in model.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

    mem = {"cur": 1000, "peak": 1000, "res_peak": 5000}

    def _alloc():
        mem["cur"] += 100
        mem["peak"] = max(mem["peak"], mem["cur"])
        mem["res_peak"] = max(mem["res_peak"], mem["cur"] + 4000)
        return mem["cur"]

    def _reset():
        mem["peak"] = mem["cur"]
        mem["res_peak"] = mem["cur"]

    reader = MemoryReader(_alloc, lambda: mem["peak"], lambda: mem["res_peak"], _reset, lambda: 250)
    probe = StepMemoryProbe(model, reader)
    x = torch.randn(2, 8, requires_grad=True)
    model(x).sum().backward()
    probe.mark_backward_end()
    bwd_peak_before_reset = mem["peak"]
    res_peak_before_reset = mem["res_peak"]
    # Simulate an external callback calling torch.cuda.reset_peak_memory_stats() before on_step_end!
    mem["cur"] = 200
    _reset()
    reading = probe.close()
    assert reading is not None
    assert reading.backward_peak >= bwd_peak_before_reset
    assert reading.peak >= bwd_peak_before_reset
    assert reading.reserved_peak >= res_peak_before_reset

    # Now verify optimizer peak > backward peak keeps backward_peak strictly below peak.
    mem = {"cur": 1000, "peak": 1000, "res_peak": 2000}
    probe2 = StepMemoryProbe(model, reader)
    model(torch.randn(2, 8, requires_grad=True)).sum().backward()
    probe2.mark_backward_end()
    bwd_p2 = mem["peak"]
    mem["peak"] = bwd_p2 + 50_000
    mem["res_peak"] = bwd_p2 + 60_000
    reading2 = probe2.close()
    assert reading2 is not None
    assert reading2.backward_peak == bwd_p2
    assert reading2.peak == bwd_p2 + 50_000
    assert reading2.peak > reading2.backward_peak
    assert reading2.reserved_peak == bwd_p2 + 60_000


def test_adamw_bf16_step_boundary_pipelined_5step_exact_parity_and_flush_guards():
    """Step-boundary layer-pipelined expert AdamWBF16 matches synchronous AdamWBF16 bit-for-bit across 5 steps
    with deferred grad scale/divisor, zero_grad(set_to_none=True/False), per-layer wait, state_dict auto-flush,
    and VRAM-headroom tiering."""
    assert AdamWBF16 is not None
    gib = 1024**3
    # VRAM tiering: uninitialized moments -> sync; high headroom -> pipeline 1..L-1; mid -> upper half; tight -> sync.
    assert _select_pipeline_start_idx(24, 60 * gib, 9 * gib, any_uninitialized=True) is None
    assert _select_pipeline_start_idx(1, 60 * gib, 1 * gib, any_uninitialized=False) is None
    assert _select_pipeline_start_idx(24, 60 * gib, 9 * gib, any_uninitialized=False) == 1
    assert _select_pipeline_start_idx(24, 22 * gib, 9 * gib, any_uninitialized=False) == 12
    assert _select_pipeline_start_idx(24, 10 * gib, 9 * gib, any_uninitialized=False) is None

    torch.manual_seed(2026)

    def _build_model_and_opt(pipelined: bool):
        dense = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
        layers = [nn.Module() for _ in range(4)]
        params_ref = [dense]
        names_ref = ["embed.weight"]
        layer_entries = []
        for idx, layer in enumerate(layers):
            w1 = nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
            w2 = nn.Parameter(torch.randn(4, 16, 16, dtype=torch.bfloat16))
            b1 = nn.Parameter(torch.randn(4, 32, dtype=torch.float32))
            layer.w1 = w1
            layer.w2 = w2
            layer.b1 = b1
            params_ref.extend([w1, w2, b1])
            names_ref.extend([f"layers.{idx}.w1", f"layers.{idx}.w2", f"layers.{idx}.b1"])
            layer_entries.append((layer, [w1, w2, b1]))
        opt = AdamWBF16(
            [{"params": params_ref, "param_names": names_ref}],
            lr=1e-2,
            betas=(0.9, 0.99),
            eps=1e-8,
            weight_decay=0.05,
            use_triton=False,
        )
        if pipelined:
            assert opt.configure_pipelined_expert_layers(layer_entries, enabled=True) == 4
            opt._defer_eager_for_test = True
        return dense, layers, params_ref, opt

    d_ref, layers_ref, p_ref, opt_ref = _build_model_and_opt(False)
    d_pipe, layers_pipe, p_pipe, opt_pipe = _build_model_and_opt(True)
    with torch.no_grad():
        for pr, pp in zip(p_ref, p_pipe, strict=True):
            pp.copy_(pr)

    gen = torch.Generator().manual_seed(77)
    for step_idx in range(5):
        # Before forward of steps 2 and 3, layers 1..3 are pending until wait_for_pipelined_layer(layer);
        # before step 4, step 3's state_dict() already auto-flushed them.
        if step_idx in (2, 3):
            assert len(opt_pipe._pending_pipe_layers) == 3
            assert not wait_for_pipelined_layer(layers_pipe[0])  # Layer 0 stepped synchronously
            for k in range(1, 4):
                assert wait_for_pipelined_layer(layers_pipe[k]) is True
                assert wait_for_pipelined_layer(layers_pipe[k]) is False
            assert len(opt_pipe._pending_pipe_layers) == 0
        elif step_idx == 4:
            assert len(opt_pipe._pending_pipe_layers) == 0

        for pr, pp in zip(p_ref, p_pipe, strict=True):
            g = torch.randn(pr.shape, dtype=pr.dtype, generator=gen) * 0.3
            pr.grad = g.clone()
            pp.grad = g.clone()

        clip_scale = torch.tensor(0.5 if step_idx % 2 == 0 else 1.0, dtype=torch.float32)
        opt_ref.defer_grad_scale(clip_scale)
        opt_pipe.defer_grad_scale(clip_scale)
        opt_ref.defer_grad_divisor([p for l in layers_ref for p in (l.w1, l.w2, l.b1)], 2.0)
        opt_pipe.defer_grad_divisor([p for l in layers_pipe for p in (l.w1, l.w2, l.b1)], 2.0)

        opt_ref.step()
        opt_pipe.step()

        # Exercise both set_to_none=True and set_to_none=False right after step while pipelined updates are in flight.
        set_to_none = (step_idx % 2) == 0
        opt_ref.zero_grad(set_to_none=set_to_none)
        opt_pipe.zero_grad(set_to_none=set_to_none)

        if step_idx == 0:
            # Step 1 allocates moments synchronously: zero pending pipelined layers.
            assert len(opt_pipe._pending_pipe_layers) == 0
        else:
            assert len(opt_pipe._pending_pipe_layers) == 3

        # On step 3, verify state_dict() auto-flushes all pending layers and matches reference bit-for-bit.
        if step_idx == 3:
            sd_pipe = opt_pipe.state_dict()
            sd_ref = opt_ref.state_dict()
            assert len(opt_pipe._pending_pipe_layers) == 0
            for idx_k in sd_ref["state"]:
                assert sd_pipe["state"][idx_k]["step"] == sd_ref["state"][idx_k]["step"]
                assert torch.equal(sd_pipe["state"][idx_k]["exp_avg"], sd_ref["state"][idx_k]["exp_avg"])
                assert torch.equal(sd_pipe["state"][idx_k]["exp_avg_sq"], sd_ref["state"][idx_k]["exp_avg_sq"])
            # Re-check weights after flush.
            for pr, pp in zip(p_ref, p_pipe, strict=True):
                assert torch.equal(pp.data, pr.data)

    # Final global flush (mirrors gather_and_send_weights / on_train_end / save_model).
    assert flush_all_pipelined_optimizers() == 3
    assert flush_all_pipelined_optimizers() == 0
    for pr, pp in zip(p_ref, p_pipe, strict=True):
        assert torch.equal(pp.data, pr.data)
    for pr, pp in zip(p_ref, p_pipe, strict=True):
        assert torch.equal(opt_pipe.state[pp]["exp_avg"], opt_ref.state[pr]["exp_avg"])
        assert torch.equal(opt_pipe.state[pp]["exp_avg_sq"], opt_ref.state[pr]["exp_avg_sq"])


def test_zero_h2d_direct_grad_norm_and_shared_accumulator_clip_parity():
    """accumulate_direct_grad_norm_sq matches fused_grad_norm_sq across mixed dtypes, and the shared 1-scalar
    accumulator integrates cleanly with split partial/deferred recording and fail-closed clip guards."""
    torch.manual_seed(303)
    t_bf16_a = torch.randn(4, 32, 64, dtype=torch.bfloat16)
    t_bf16_b = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    t_fp32_c = torch.randn(4, 64, dtype=torch.float32)
    t_fp32_d = torch.randn(4, 32, dtype=torch.float32)

    acc = torch.zeros((), dtype=torch.float32)
    accumulate_direct_grad_norm_sq([t_bf16_a, t_bf16_b], acc)
    accumulate_direct_grad_norm_sq([t_fp32_c, t_fp32_d], acc)
    ref = fused_grad_norm_sq([t_bf16_a, t_bf16_b, t_fp32_c, t_fp32_d], device=torch.device("cpu"))
    torch.testing.assert_close(acc, ref, rtol=1e-5, atol=1e-5)

    # Verify split-layer recording (dW2+db1+db2 then deferred dW1) passes _try_cached_expert_norm_sq.
    w1 = nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
    w2 = nn.Parameter(torch.randn(4, 16, 16, dtype=torch.bfloat16))
    b1 = nn.Parameter(torch.randn(4, 32, dtype=torch.bfloat16))
    b2 = nn.Parameter(torch.randn(4, 16, dtype=torch.bfloat16))
    w1.grad = torch.randn_like(w1)
    w2.grad = torch.randn_like(w2)
    b1.grad = torch.randn_like(b1)
    b2.grad = torch.randn_like(b2)

    shared_acc = torch.zeros((), dtype=torch.float32)
    layer = SimpleNamespace(
        _sonic_norm_step_token=9,
        _sonic_norm_acc=shared_acc,
        _sonic_norm_seen_ids=set(),
        _sonic_norm_failed=False,
        _sonic_norm_sq_record=None,
    )
    gptoss_sonic_moe._record_partial_expert_norm_sq(
        layer, ((w2, w2.grad), (b1, b1.grad), (b2, b2.grad)), had_prior_grad=False
    )
    gptoss_sonic_moe._record_partial_expert_norm_sq(layer, ((w1, w1.grad),), had_prior_grad=False)

    trainer = SimpleNamespace(
        _active_sonic_norm_token=9,
        _sonic_norm_acc=shared_acc,
        _ep_config=SimpleNamespace(sweep_reduces_across_replicas=False, expert_tp_size=1),
        args=SimpleNamespace(gradient_accumulation_steps=1),
        callback_handler=None,
        _ep_layers=lambda: [layer],
    )
    params = [w1, w2, b1, b2]
    expert_ids = {id(p) for p in params}
    got = GradientClippingMixin._try_cached_expert_norm_sq(trainer, params, expert_ids, torch.device("cpu"))
    assert got is not None
    expected = fused_grad_norm_sq([p.grad for p in params], device=torch.device("cpu"))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    # Prior accumulated grad (grad_accum > 1) must mark layer failed and return None (fail-closed).
    shared_acc.zero_()
    layer._sonic_norm_step_token = 10
    layer._sonic_norm_acc = shared_acc
    layer._sonic_norm_seen_ids = set()
    layer._sonic_norm_failed = False
    trainer._active_sonic_norm_token = 10
    gptoss_sonic_moe._record_partial_expert_norm_sq(layer, ((w1, w1.grad),), had_prior_grad=True)
    assert layer._sonic_norm_failed is True
    assert GradientClippingMixin._try_cached_expert_norm_sq(trainer, params, expert_ids, torch.device("cpu")) is None


def test_quack_epilogue_interleaved_clamp_boundary_parity_and_guards(monkeypatch):
    """Interleaved SwiGLU+bias forward and dSwiGLU adjoint backward references match GptOssSonicExpertFFN
    (interleaved=True) across clamp saturation (|x| > 7.0, |y| > 7.0), empty experts, and bias/no-bias, while
    supports_gptoss_quack_epilogue rejects non-default alpha/limit, packed layout, and opt-out env cleanly."""
    assert not qe.supports_gptoss_quack_epilogue(torch.device("cpu"), torch.bfloat16, 1.702, 7.0, interleaved=True)
    assert not qe.supports_gptoss_quack_epilogue(torch.device("cuda"), torch.bfloat16, 1.5, 7.0, interleaved=True)
    assert not qe.supports_gptoss_quack_epilogue(torch.device("cuda"), torch.bfloat16, 1.702, 5.0, interleaved=True)
    assert not qe.supports_gptoss_quack_epilogue(torch.device("cuda"), torch.bfloat16, 1.702, 7.0, interleaved=False)
    monkeypatch.delenv("HALO_GPTOSS_QUACK_EPILOGUE", raising=False)
    assert not qe.quack_epilogue_enabled()
    monkeypatch.setenv("HALO_GPTOSS_QUACK_EPILOGUE", "0")
    assert not qe.quack_epilogue_enabled()
    monkeypatch.setenv("HALO_GPTOSS_QUACK_EPILOGUE", "1")
    assert qe.quack_epilogue_enabled()
    monkeypatch.setenv("HALO_GPTOSS_QUACK_EPILOGUE", "force")
    assert qe.quack_epilogue_enabled()
    monkeypatch.delenv("HALO_GPTOSS_QUACK_EPILOGUE", raising=False)

    torch.manual_seed(509)
    n_tokens, num_experts, hidden, inter, top_k = 10, 4, 24, 16, 2
    # Expert 1 is intentionally empty (count == 0).
    experts = torch.tensor(
        [[0, 2], [2, 3], [0, 3], [3, 2], [0, 2], [2, 0], [3, 0], [2, 3], [0, 3], [3, 2]],
        dtype=torch.long,
    )
    scores = torch.softmax(torch.randn(n_tokens, top_k), dim=-1)
    counts = tuple(int((experts == e).sum().item()) for e in range(num_experts))
    sorted_tok, sorted_w, sorted_eids, offs, cu_offs, _lpt, inv_map, _dest = (
        gptoss_sonic_moe.sort_routing_by_expert_sonic(experts, scores, num_experts, counts)
    )
    # Large input/bias magnitudes deliberately push gate and up well past +/-7.0 clamp limits.
    x0 = torch.randn(n_tokens, hidden) * 3.0
    w1_0 = torch.randn(num_experts, hidden, 2 * inter) * 0.8
    w2_0 = torch.randn(num_experts, inter, hidden) * 0.4
    b1_0 = torch.randn(num_experts, 2 * inter) * 2.5
    b2_0 = torch.randn(num_experts, hidden) * 0.5
    cotangent = torch.randn(n_tokens, hidden) * 0.7

    for has_bias in (True, False):
        x = x0.clone().requires_grad_(True)
        sw = sorted_w.clone().requires_grad_(True)
        w1 = w1_0.clone().requires_grad_(True)
        w2 = w2_0.clone().requires_grad_(True)
        b1 = b1_0.clone().requires_grad_(True) if has_bias else None
        b2 = b2_0.clone().requires_grad_(True) if has_bias else None

        out = GptOssSonicExpertFFN.apply(
            x,
            sw,
            w1,
            w2,
            b1,
            b2,
            sorted_tok,
            sorted_eids,
            offs,
            inv_map,
            counts,
            hidden,
            1.702,
            7.0,
            torch.float32,
            "grouped_mm",
            None,
            True,
        )
        out.backward(cotangent)

        # Verify against standalone interleaved epilogue reference helpers (including preact_has_bias=True).
        src = x0.index_select(0, sorted_tok.long())
        raw_gu = torch.empty((sorted_tok.shape[0], 2 * inter), dtype=torch.float32)
        start = 0
        for e, end in enumerate(offs.tolist()):
            if end > start:
                raw_gu[start:end] = src[start:end] @ w1_0[e]
            start = end
        pre_q, post_ref = qe._ref_gptoss_swiglu_oai_interleaved(raw_gu, b1_0 if has_bias else None, offs)
        dh_ref, ap_ref, ds_act_ref, db1_ref = qe._ref_gptoss_dswiglu_oai_interleaved(
            cotangent, w2_0, pre_q, sorted_w, offs, sorted_tok, has_bias=has_bias
        )
        # Also verify _sonic_dglu_ds_aprime_db1 with preact_has_bias=True matches exactly without double-adding bias.
        da_tilde = torch.empty((sorted_tok.shape[0], inter), dtype=torch.float32)
        g_rows = cotangent.index_select(0, sorted_tok.long())
        start = 0
        for e, end in enumerate(offs.tolist()):
            if end > start:
                da_tilde[start:end] = g_rows[start:end] @ w2_0[e].T
            start = end
        dh_pre, ap_pre, db1_pre, ds_pre = gptoss_sonic_moe._sonic_dglu_ds_aprime_db1(
            pre_q,
            b1_0 if has_bias else None,
            da_tilde,
            sorted_w,
            None,
            sorted_eids,
            offs,
            1.702,
            7.0,
            False,
            need_db1=has_bias,
            need_ds=True,
            interleaved=True,
            preact_has_bias=has_bias,
        )
        torch.testing.assert_close(dh_pre, dh_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ap_pre, ap_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ds_pre, ds_act_ref, rtol=1e-5, atol=1e-5)
        if has_bias:
            torch.testing.assert_close(db1_pre, db1_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(b1.grad, db1_ref, rtol=1e-5, atol=1e-5)
            assert torch.count_nonzero(b1.grad[1]) == 0
        assert torch.count_nonzero(w1.grad[1]) == 0
        assert torch.count_nonzero(w2.grad[1]) == 0


def test_cross_layer_deferred_dw1_overlap_order_grad_accum_and_hook_guards(monkeypatch):
    """Cross-layer deferred dW1(L+1) overlaps inside combine_backward_async(L), flushes Layer 0 via autograd
    queue_callback, matches synchronous gradients bit-for-bit across grad_accum=2 and empty experts, populates
    shared L2-warm norm accumulator, and auto-disables when a param hook is attached."""
    torch.manual_seed(613)
    cfg = _tiny_gptoss_config(num_hidden_layers=2, hidden_size=24, intermediate_size=16, num_local_experts=4)
    model = GptOssForCausalLM(cfg)
    monkeypatch.setattr(ep_cfg_mod, "supports_grouped_mm", lambda: True)
    ep_cfg = EPConfig(1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False, use_grouped_gemm=True)
    ep_cfg.finalize_expert_assignment(4)
    layers_def = [EPGptOssMoELayer(model.model.layers[i].mlp, ep_cfg) for i in range(2)]
    layers_ref = [copy.deepcopy(l) for l in layers_def]

    events: list[str] = []

    class _NamedEvent:
        def __init__(self, label: str):
            self.label = label

        def current_stream_wait(self, release_handle: bool = False):
            assert release_handle is True
            events.append(self.label)

    def _attach_mock_backend(layer_list, record_events: bool):
        for idx, lyr in enumerate(layer_list):

            class _Backend:
                wire_hidden = 32
                needs_wire_pad = True

                def __init__(self, layer_idx: int):
                    self.layer_idx = layer_idx

                def dispatch_forward(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
                    counts = tuple(int((topk_idx == e).sum().item()) for e in range(4))
                    recv_x = pad_last_dim_zero(x, self.wire_hidden) if keep_wire_width else x
                    return recv_x, topk_idx, topk_weights, {"n": x.shape[0]}, counts

                def combine_forward(self, x, topk_weights, handle):
                    return x[:, :24]

                def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
                    if record_events:
                        events.append(f"combine_bwd_sync_L{self.layer_idx}")
                    return pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x

                def combine_backward_async(self, grad_combined_x, handle, *, keep_wire_width=False):
                    if record_events:
                        events.append(f"combine_bwd_async_L{self.layer_idx}")
                    out = pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x
                    return out, _NamedEvent(f"wait_combine_L{self.layer_idx}") if record_events else None

                def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
                    if record_events:
                        events.append(f"dispatch_bwd_async_L{self.layer_idx}")
                    evt = _NamedEvent(f"wait_dispatch_L{self.layer_idx}") if record_events else None
                    return grad_recv_x[:, :24], grad_recv_topk_weights, evt

            lyr.ep_size = 2
            lyr.dispatcher._noop = False
            lyr.dispatcher.backend = _Backend(idx)
            lyr.dispatcher._ensure_buffer = lambda *_a, **_k: None

    _attach_mock_backend(layers_def, record_events=True)
    _attach_mock_backend(layers_ref, record_events=False)

    orig_vk = gptoss_sonic_moe.sonic_varlen_k_gemm

    def _spy_vk(*args, **kwargs):
        op_kind = kwargs.get("op_kind", "dw")
        events.append(op_kind)
        return orig_vk(*args, **kwargs)

    # Run 1: single microbatch with shared zero-H2D norm accumulator + verify exact overlap ordering!
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
    monkeypatch.setattr(gptoss_sonic_moe, "sonic_varlen_k_gemm", _spy_vk)
    shared_acc = torch.zeros((), dtype=torch.float32)
    for lyr in layers_def:
        lyr._sonic_norm_step_token = 77
        lyr._sonic_norm_acc = shared_acc
        lyr._sonic_norm_seen_ids = set()
        lyr._sonic_norm_failed = False

    x0 = torch.randn(2, 6, 24) * 0.4
    cot0 = torch.randn(2, 6, 24) * 0.5
    x_def = x0.clone().requires_grad_(True)
    h_def, _ = layers_def[0](x_def)
    y_def, _ = layers_def[1](h_def)
    y_def.backward(cot0)

    # Exact cross-layer overlap schedule:
    # L1: combine_bwd_sync -> dispatch_bwd_async -> dw2 -> wait_dispatch
    # L0: combine_bwd_async -> dw1 (from L1!) -> wait_combine -> dispatch_bwd_async -> dw2 -> wait_dispatch
    # queue_callback: dw1 (from L0!)
    assert events == [
        "combine_bwd_sync_L1",
        "dispatch_bwd_async_L1",
        "dw2",
        "wait_dispatch_L1",
        "combine_bwd_async_L0",
        "dw1",
        "wait_combine_L0",
        "dispatch_bwd_async_L0",
        "dw2",
        "wait_dispatch_L0",
        "dw1",
    ]
    assert getattr(gptoss_sonic_moe._deferred_dw1_state, "task", None) is None

    # Compare against HALO_GPTOSS_DEFER_DW1=0 reference.
    monkeypatch.setattr(gptoss_sonic_moe, "sonic_varlen_k_gemm", orig_vk)
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "0")
    x_ref = x0.clone().requires_grad_(True)
    h_ref, _ = layers_ref[0](x_ref)
    y_ref, _ = layers_ref[1](h_ref)
    y_ref.backward(cot0)

    torch.testing.assert_close(y_def, y_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_def.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    all_expert_params = []
    for l_def, l_ref in zip(layers_def, layers_ref, strict=True):
        for (name, p_d), (_, p_r) in zip(l_def.named_parameters(), l_ref.named_parameters(), strict=True):
            torch.testing.assert_close(p_d.grad, p_r.grad, rtol=1e-6, atol=1e-6, msg=name)
        all_expert_params.extend([p for _, p in l_def.expert_named_params() if p.grad is not None])
    expected_norm_sq = sum(p.grad.float().pow(2).sum() for p in all_expert_params)
    torch.testing.assert_close(shared_acc, expected_norm_sq, rtol=1e-5, atol=1e-6)
    all_seen = set().union(*(lyr._sonic_norm_seen_ids for lyr in layers_def))
    assert all_seen == {id(p) for p in all_expert_params}

    # Run 2: grad_accum=2 second microbatch accumulates identically into existing w1.grad!
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
    x1 = torch.randn(2, 6, 24) * 0.3
    cot1 = torch.randn(2, 6, 24) * 0.4
    xd2 = x1.clone().requires_grad_(True)
    hd2, _ = layers_def[0](xd2)
    yd2, _ = layers_def[1](hd2)
    yd2.backward(cot1)

    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "0")
    xr2 = x1.clone().requires_grad_(True)
    hr2, _ = layers_ref[0](xr2)
    yr2, _ = layers_ref[1](hr2)
    yr2.backward(cot1)
    for l_def, l_ref in zip(layers_def, layers_ref, strict=True):
        for (name, p_d), (_, p_r) in zip(l_def.named_parameters(), l_ref.named_parameters(), strict=True):
            torch.testing.assert_close(p_d.grad, p_r.grad, rtol=1e-5, atol=1e-5, msg=f"ga2 {name}")

    # Guard: attaching a post-accumulate-grad hook on w1 disables deferral automatically.
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
    hook_handle = layers_def[1].gate_up_proj.register_post_accumulate_grad_hook(lambda _p: None)
    try:
        assert not gptoss_sonic_moe._can_defer_dw1(layers_def[1].gate_up_proj, 64, 32, 2, layers_def[1])
    finally:
        hook_handle.remove()
    assert gptoss_sonic_moe._can_defer_dw1(layers_def[1].gate_up_proj, 64, 32, 2, layers_def[1])


def test_selective_gate_up_remat_thresholds_and_exact_parity(monkeypatch):
    """Selective FC1-only gate_up rematerialization stays off for 1K-16K EP2 shapes (~22-450 MiB/layer),
    triggers automatically at 32K EP2 (~720 MiB/layer) or low free VRAM, drops gate_up from autograd saved_tensors,
    and produces identical forward outputs and backward gradients on both 1-wave and GptOssSonicExpertFFN."""
    gib = 1024**3
    cpu = torch.device("cpu")
    monkeypatch.delenv("HALO_GPTOSS_REMAT_GATE_UP", raising=False)

    # 16K EP2: 32768 rows * 5760 cols * 2 B = 360 MiB -> stays saved when headroom >= 18 GiB, remats when tight.
    assert not gptoss_sonic_moe._should_remat_gate_up(32768, 5760, 2, cpu, effective_free_bytes=35 * gib)
    assert gptoss_sonic_moe._should_remat_gate_up(32768, 5760, 2, cpu, effective_free_bytes=12 * gib)
    # 32K EP2: 65536 rows * 5760 cols * 2 B = 720 MiB >= 576 MiB -> always remats (frees ~18-21 GiB across 24L).
    assert gptoss_sonic_moe._should_remat_gate_up(65536, 5760, 2, cpu, effective_free_bytes=60 * gib)
    # 4K / 8K EP2: 8192 / 16384 rows -> never remats automatically.
    assert not gptoss_sonic_moe._should_remat_gate_up(16384, 5760, 2, cpu, effective_free_bytes=8 * gib)

    torch.manual_seed(719)
    n_tokens, num_experts, hidden, inter, top_k = 10, 4, 24, 16, 2
    experts = torch.tensor(
        [[0, 2], [2, 3], [0, 3], [3, 2], [0, 2], [2, 0], [3, 0], [2, 3], [0, 3], [3, 2]],
        dtype=torch.long,
    )
    scores = torch.softmax(torch.randn(n_tokens, top_k), dim=-1)
    counts = tuple(int((experts == e).sum().item()) for e in range(num_experts))
    sorted_tok, sorted_w, sorted_eids, offs, _cu, _lpt, inv_map, _dest = gptoss_sonic_moe.sort_routing_by_expert_sonic(
        experts, scores, num_experts, counts
    )
    x0 = torch.randn(n_tokens, hidden) * 0.5
    w1_0 = torch.randn(num_experts, hidden, 2 * inter) * 0.4
    w2_0 = torch.randn(num_experts, inter, hidden) * 0.4
    b1_0 = torch.randn(num_experts, 2 * inter) * 0.2
    b2_0 = torch.randn(num_experts, hidden) * 0.2
    cot = torch.randn(n_tokens, hidden) * 0.5

    for interleaved in (True, False):
        saved_gate_up_flags: list[bool] = []
        orig_fwd = gptoss_sonic_moe._sonic_expert_forward_body

        def _spy_fwd(*args, **kwargs):
            res = orig_fwd(*args, **kwargs)
            saved_gate_up_flags.append(res[1] is not None)
            return res

        monkeypatch.setattr(gptoss_sonic_moe, "_sonic_expert_forward_body", _spy_fwd)

        # Saved gate_up baseline.
        monkeypatch.setenv("HALO_GPTOSS_REMAT_GATE_UP", "0")
        xr = x0.clone().requires_grad_(True)
        swr = sorted_w.clone().requires_grad_(True)
        w1r = w1_0.clone().requires_grad_(True)
        w2r = w2_0.clone().requires_grad_(True)
        b1r = b1_0.clone().requires_grad_(True)
        b2r = b2_0.clone().requires_grad_(True)
        out_r = GptOssSonicExpertFFN.apply(
            xr,
            swr,
            w1r,
            w2r,
            b1r,
            b2r,
            sorted_tok,
            sorted_eids,
            offs,
            inv_map,
            counts,
            hidden,
            1.702,
            7.0,
            torch.float32,
            "grouped_mm",
            None,
            interleaved,
        )
        out_r.backward(cot)

        # Rematerialized gate_up (gate_up dropped -> None in saved_tensors).
        monkeypatch.setenv("HALO_GPTOSS_REMAT_GATE_UP", "1")
        xm = x0.clone().requires_grad_(True)
        swm = sorted_w.clone().requires_grad_(True)
        w1m = w1_0.clone().requires_grad_(True)
        w2m = w2_0.clone().requires_grad_(True)
        b1m = b1_0.clone().requires_grad_(True)
        b2m = b2_0.clone().requires_grad_(True)
        out_m = GptOssSonicExpertFFN.apply(
            xm,
            swm,
            w1m,
            w2m,
            b1m,
            b2m,
            sorted_tok,
            sorted_eids,
            offs,
            inv_map,
            counts,
            hidden,
            1.702,
            7.0,
            torch.float32,
            "grouped_mm",
            None,
            interleaved,
        )
        out_m.backward(cot)
        monkeypatch.setattr(gptoss_sonic_moe, "_sonic_expert_forward_body", orig_fwd)

        assert saved_gate_up_flags == [True, False]
        torch.testing.assert_close(out_m, out_r, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(xm.grad, xr.grad, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(swm.grad, swr.grad, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(w1m.grad, w1r.grad, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(w2m.grad, w2r.grad, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(b1m.grad, b1r.grad, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(b2m.grad, b2r.grad, rtol=1e-6, atol=1e-6)


def test_launch_staging_pool_isolates_inflight_pipelined_slots_and_reuses_after_finish(monkeypatch):
    """Back-to-back pre-staging across 24 pipelined layers MUST acquire 24 distinct slots (zero cross-layer
    table overwrite), grow rather than alias if all slots are in-flight, release cleanly on abort, and reuse
    completed slots on subsequent steps with zero extra allocations."""
    if adamw_bf16 is None:
        pytest.skip("triton unavailable")
    adamw_mod = adamw_bf16

    class _FakeEvent:
        def __init__(self):
            self.recorded = False
            self.done = False
            self.stream = None

        def record(self, stream=None):
            self.recorded = True
            self.stream = stream

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    created_slots: list[object] = []

    class _FakeSlot:
        def __init__(self, device, capacity: int):
            self.capacity = capacity
            idx_i64, hp_off_i64, hp_i64, total_i64 = adamw_mod._packed_i64_layout(capacity)
            self.pinned_packed = torch.zeros(total_i64, dtype=torch.int64)
            self.dev_packed = torch.zeros(total_i64, dtype=torch.int64)
            self.pinned_index = self.pinned_packed[:idx_i64]
            self.pinned_hparams = self.pinned_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
            self.dev_index = self.dev_packed[:idx_i64]
            self.dev_hparams = self.dev_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
            self.event = _FakeEvent()
            self.used = False
            self.in_flight = False
            created_slots.append(self)

    monkeypatch.setattr(adamw_mod, "_LaunchStagingSlot", _FakeSlot)
    monkeypatch.setattr(adamw_mod, "_STAGING_POOL_SLOTS", 24)
    dev = torch.device("cpu")
    pool = adamw_mod._LaunchStagingPool(dev)

    # Step 2 simulation: pre-stage 24 layers back-to-back BEFORE any _finish_staging_slot call.
    k = 4
    idx_i64, _, _, _ = adamw_mod._packed_i64_layout(k)
    step2_slots = []
    for layer_id in range(24):
        slot = pool.acquire(k)
        assert slot.in_flight is True
        slot.dev_packed[:idx_i64].fill_(1000 + layer_id)
        step2_slots.append(slot)

    # All 24 in-flight slots MUST be distinct objects and preserve their exact per-layer tables.
    assert len({id(s) for s in step2_slots}) == 24
    for layer_id, slot in enumerate(step2_slots):
        assert int(slot.dev_packed[0].item()) == 1000 + layer_id

    # Overflow past _STAGING_POOL_SLOTS while all 24 remain in-flight MUST grow rather than alias!
    overflow_slot = pool.acquire(k)
    assert overflow_slot.in_flight is True
    assert id(overflow_slot) not in {id(s) for s in step2_slots}
    # Abort unwind clears in_flight without marking used=True.
    adamw_mod._release_aborted_staging_slot(overflow_slot)
    assert overflow_slot.in_flight is False
    assert overflow_slot.used is False

    # Finish all 24 slots on a mock optimizer stream, then complete their events.
    fake_opt_stream = object()
    for slot in step2_slots:
        adamw_mod._finish_staging_slot(slot, dev, stream=fake_opt_stream)
        assert slot.used is True
        assert slot.in_flight is False
        assert slot.event.stream is fake_opt_stream
        slot.event.done = True

    # Step 3 simulation: re-acquire 24 slots simultaneously -> ZERO new allocations and still 24 distinct slots!
    count_before = len(created_slots)
    step3_slots = [pool.acquire(k) for _ in range(24)]
    assert len(created_slots) == count_before
    assert len({id(s) for s in step3_slots}) == 24
    for slot in step3_slots:
        adamw_mod._finish_staging_slot(slot, dev, stream=fake_opt_stream)


def test_gptoss_quack_epilogue_probe_ulp_parity_dynamic_shapes_and_skip_diagnostics(monkeypatch):
    """Startup probes for fc1_fwd and dx2_bwd verify ULP-aware bf16 parity across clamp boundaries, changing
    stride(0), 4x dynamic total_M expansion, and empty experts, while rejecting unclamped/corrupted outputs and
    recording concise skip reasons."""
    qepi = qe

    @dataclass(frozen=True)
    class _FakeCfg:
        tile_m: int
        tile_n: int
        cluster_m: int
        cluster_n: int
        pingpong: bool
        max_swizzle_size: int = 8
        use_tma_gather: bool = False

    class _FakeEvt:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            pass

        def elapsed_time(self, _other):
            return 0.25

    observed_fwd_shapes: list[tuple[int, int]] = []
    observed_bwd_shapes: list[tuple[int, int]] = []
    inject_mode = {"kind": "healthy"}

    class _FakeFwdMod:
        def gemm(self, A, B, D, C, *, epi_args, tile_M, tile_N, cluster_M, cluster_N, pingpong, **kwargs):
            return ("fwd", tile_M, tile_N, cluster_M, D is not None)

    class _FakeBwdMod:
        def _alloc_sinks(self, epi, lead, width, cfg, device, is_bwd, *, num_seqs):
            sinks = {
                "dscore": torch.zeros((lead[0], 1), device=device, dtype=torch.float32),
                "dbias_g": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
                "dbias_u": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
            }
            epi.update(sinks)
            return sinks

        def _finalize_sink(self, name, sink, cu_offs, plan):
            return sink.squeeze(-1) if name == "dscore" else sink

        def gemm(self, A, B, D, C, *, epi_args, tile_M, tile_N, cluster_M, cluster_N, pingpong, **kwargs):
            return ("bwd", tile_M, tile_N, cluster_M)

    def _fake_run_plan(plan, A, B, D, C, epi_vals, *, cu_seqlens_m, A_idx=None):
        offs = cu_seqlens_m[1:]
        total = int(offs[-1].item())
        if plan[0] == "fwd":
            observed_fwd_shapes.append((total, int(A.stride(0))))
            src = A.index_select(0, A_idx.long()) if A_idx is not None else A
            raw = torch.empty((total, B.shape[-1]), device=A.device, dtype=torch.float32)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    raw[start:end] = src[start:end].float() @ B[e].float()
                start = end
            limit = 1e6 if inject_mode["kind"] == "unclamped" else 7.0
            pre_q, post = qepi._ref_gptoss_swiglu_oai_interleaved(
                raw, epi_vals.get("bias"), offs, limit=limit, target_dtype=A.dtype
            )
            if D is not None:
                D.copy_(pre_q)
            epi_vals["postact"].copy_(post)
            return

        observed_bwd_shapes.append((total, int(A.stride(0))))
        dh, ap, ds, db1 = qepi._ref_gptoss_dswiglu_oai_interleaved(
            A, B, C, epi_vals["score"], offs, A_idx, has_bias="dbias_g" in epi_vals
        )
        D.copy_(dh)
        epi_vals["postact"].copy_(ap)
        epi_vals["dscore"][:, 0].copy_(ds)
        if "dbias_g" in epi_vals and db1 is not None:
            epi_vals["dbias_g"].copy_(db1[..., ::2])
            epi_vals["dbias_u"].copy_(db1[..., 1::2])
            if inject_mode["kind"] == "empty_leak":
                epi_vals["dbias_g"][1].fill_(0.5)

    monkeypatch.setattr(qepi, "_GemmConfig", _FakeCfg)
    monkeypatch.setattr(qepi, "_run_gemm_epi_plan", _fake_run_plan)
    monkeypatch.setattr(qepi, "gptoss_swiglu_oai_bias_mod", _FakeFwdMod())
    monkeypatch.setattr(qepi, "gptoss_swiglu_oai_bias_nod_mod", _FakeFwdMod())
    monkeypatch.setattr(qepi, "gptoss_dswiglu_oai_moe_mod", _FakeBwdMod())
    monkeypatch.setattr(qepi, "_SM90_EPI_TILE_SPECS", (("128x192_1x1_pp", 128, 192, 1, 1, True),))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvt)

    cpu = torch.device("cpu")
    fwd_reasons: list[str] = []
    op_fwd = qepi._build_and_probe_fwd_op(
        has_bias=True,
        store_d=True,
        use_gather_a=True,
        device=cpu,
        dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_experts=2,
        hidden=128,
        intermediate=128,
        skip_reasons=fwd_reasons,
    )
    assert op_fwd is not None and not fwd_reasons
    # Verify probe exercised strided (144), contiguous (128), and 4x dynamic total_M (32 -> 128)!
    assert (32, 144) in observed_fwd_shapes
    assert (32, 128) in observed_fwd_shapes
    assert (128, 144) in observed_fwd_shapes

    op_nod = qepi._build_and_probe_fwd_op(
        has_bias=True,
        store_d=False,
        use_gather_a=True,
        device=cpu,
        dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_experts=2,
        hidden=128,
        intermediate=128,
    )
    assert op_nod is not None and op_nod.store_d is False

    bwd_reasons: list[str] = []
    op_bwd = qepi._build_and_probe_bwd_op(
        has_bias=True,
        use_gather_a=True,
        device=cpu,
        dtype=torch.bfloat16,
        num_experts=2,
        hidden=128,
        intermediate=128,
        skip_reasons=bwd_reasons,
    )
    assert op_bwd is not None and not bwd_reasons
    assert (32, 144) in observed_bwd_shapes
    assert (32, 128) in observed_bwd_shapes
    assert (128, 144) in observed_bwd_shapes

    # Unclamped forward activation MUST fail parity and report diagnostic reason.
    inject_mode["kind"] = "unclamped"
    bad_fwd_reasons: list[str] = []
    assert (
        qepi._build_and_probe_fwd_op(
            has_bias=True,
            store_d=True,
            use_gather_a=True,
            device=cpu,
            dtype=torch.bfloat16,
            bias_dtype=torch.bfloat16,
            num_experts=2,
            hidden=128,
            intermediate=128,
            skip_reasons=bad_fwd_reasons,
        )
        is None
    )
    assert bad_fwd_reasons and "postact" in bad_fwd_reasons[0]

    # Empty-expert db1 leakage MUST fail parity and report diagnostic reason.
    inject_mode["kind"] = "empty_leak"
    bad_bwd_reasons: list[str] = []
    assert (
        qepi._build_and_probe_bwd_op(
            has_bias=True,
            use_gather_a=True,
            device=cpu,
            dtype=torch.bfloat16,
            num_experts=2,
            hidden=128,
            intermediate=128,
            skip_reasons=bad_bwd_reasons,
        )
        is None
    )
    assert bad_bwd_reasons and "empty_expert_db1" in bad_bwd_reasons[0]


def test_multistep_pipelined_adamw_deferred_dw1_and_shared_norm_three_step_parity(monkeypatch):
    """Full 3-step loop (Step 1 sync -> Step 2 pipelined -> Step 3 pipelined) combining step-boundary pipelined
    AdamWBF16, cross-layer deferred dW1, and shared zero-H2D norm accumulation matches the synchronous baseline
    across all 3 steps with zero dangling deferred tasks or stale pending layers."""
    if AdamWBF16 is None or flush_all_pipelined_optimizers is None:
        pytest.skip("triton unavailable")

    torch.manual_seed(907)
    cfg = _tiny_gptoss_config(num_hidden_layers=3, hidden_size=24, intermediate_size=16, num_local_experts=4)
    model = GptOssForCausalLM(cfg)
    monkeypatch.setattr(ep_cfg_mod, "supports_grouped_mm", lambda: True)
    ep_cfg = EPConfig(1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False, use_grouped_gemm=True)
    ep_cfg.finalize_expert_assignment(4)
    layers_opt = [EPGptOssMoELayer(model.model.layers[i].mlp, ep_cfg) for i in range(3)]
    layers_ref = [copy.deepcopy(lyr) for lyr in layers_opt]

    # Guard check: opt-in scratch arena must disable deferred dW1 to prevent buffer aliasing.
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
    monkeypatch.setenv("HALO_GPTOSS_SCRATCH_ARENA", "1")
    assert not gptoss_sonic_moe._can_defer_dw1(layers_opt[1].gate_up_proj, 64, 32, 2, layers_opt[1])
    monkeypatch.setenv("HALO_GPTOSS_SCRATCH_ARENA", "0")

    def _attach_backend(layer_list):
        for lyr in layer_list:

            class _Backend:
                wire_hidden = 32
                needs_wire_pad = True

                def dispatch_forward(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
                    counts = tuple(int((topk_idx == e).sum().item()) for e in range(4))
                    recv_x = pad_last_dim_zero(x, self.wire_hidden) if keep_wire_width else x
                    return recv_x, topk_idx, topk_weights, {"n": x.shape[0]}, counts

                def combine_forward(self, x, topk_weights, handle):
                    return x[:, :24]

                def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
                    return pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x

                def combine_backward_async(self, grad_combined_x, handle, *, keep_wire_width=False):
                    out = pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x
                    return out, None

                def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
                    return grad_recv_x[:, :24], grad_recv_topk_weights, None

            lyr.ep_size = 2
            lyr.dispatcher._noop = False
            lyr.dispatcher.backend = _Backend()
            lyr.dispatcher._ensure_buffer = lambda *_a, **_k: None

    _attach_backend(layers_opt)
    _attach_backend(layers_ref)

    def _make_opt(layer_list, *, pipelined: bool):
        named = [(f"l{i}.{n}", p) for i, lyr in enumerate(layer_list) for n, p in lyr.named_parameters()]
        opt = AdamWBF16(
            [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}],
            lr=1e-2,
            weight_decay=0.01,
            use_triton=False,
        )
        if pipelined:
            opt._defer_eager_for_test = True
            entries = [(lyr, [p for _, p in lyr.expert_named_params()]) for lyr in layer_list]
            assert opt.configure_pipelined_expert_layers(entries, enabled=True) == 3
        return opt

    opt_pipe = _make_opt(layers_opt, pipelined=True)
    opt_ref = _make_opt(layers_ref, pipelined=False)

    step_inputs = [torch.randn(2, 6, 24) * 0.4 for _ in range(3)]
    step_cots = [torch.randn(2, 6, 24) * 0.5 for _ in range(3)]

    for step_idx in range(3):
        # Optimized path: pipelined AdamW + deferred dW1 + shared norm accumulator.
        monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
        shared_acc = torch.zeros((), dtype=torch.float32)
        for lyr in layers_opt:
            lyr._sonic_norm_step_token = 100 + step_idx
            lyr._sonic_norm_acc = shared_acc
            lyr._sonic_norm_seen_ids = set()
            lyr._sonic_norm_failed = False
        h = step_inputs[step_idx].clone().requires_grad_(True)
        for lyr in layers_opt:
            h, _ = lyr(h)
        out_opt = h
        out_opt.backward(step_cots[step_idx])
        assert getattr(gptoss_sonic_moe._deferred_dw1_state, "task", None) is None
        # Verify shared norm accumulator equals exact sum of expert squared norms at every step.
        exp_params = [p for lyr in layers_opt for _, p in lyr.expert_named_params() if p.grad is not None]
        expected_sq = sum(p.grad.float().pow(2).sum() for p in exp_params)
        torch.testing.assert_close(shared_acc, expected_sq, rtol=1e-5, atol=1e-6)
        opt_pipe.step()
        opt_pipe.zero_grad(set_to_none=True)
        # Step 1 (step_idx == 0) initializes moments synchronously; Steps 2 & 3 leave layers 1..2 pending!
        if step_idx == 0:
            assert len(opt_pipe._pending_pipe_layers) == 0
        else:
            assert len(opt_pipe._pending_pipe_layers) == 2

        # Reference path: synchronous AdamW + non-deferred dW1.
        monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "0")
        hr = step_inputs[step_idx].clone().requires_grad_(True)
        for lyr in layers_ref:
            hr, _ = lyr(hr)
        out_ref = hr
        out_ref.backward(step_cots[step_idx])
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-5, msg=f"step {step_idx} out")

    # Flush remaining pending layers from Step 3 and verify exact parameter parity across all 3 layers!
    assert flush_all_pipelined_optimizers() == 2
    assert len(opt_pipe._pending_pipe_layers) == 0
    for i, (l_opt, l_ref) in enumerate(zip(layers_opt, layers_ref, strict=True)):
        for (name, p_o), (_, p_r) in zip(l_opt.named_parameters(), l_ref.named_parameters(), strict=True):
            torch.testing.assert_close(p_o, p_r, rtol=1e-5, atol=1e-5, msg=f"L{i}.{name}")


def test_quack_epilogue_runners_normalize_noncontiguous_inputs_and_preserve_wire_slice_zero_copy(monkeypatch):
    """Both run_gptoss_fc1_swiglu_epilogue and run_gptoss_dx2_dswiglu_epilogue must satisfy QuACK TVM-FFI's
    stride(1)==1 & 16B alignment contract for expanded/transposed/broadcast/unaligned inputs and non-contiguous
    outputs/metadata, while keeping wire-padded slices (e.g. stride=(144, 1)) zero-copy."""
    captured: list[dict[str, object]] = []

    class _FakeBwdMod:
        def _alloc_sinks(self, epi, lead, width, cfg, device, is_bwd, *, num_seqs):
            sinks = {
                "dscore": torch.zeros((lead[0], 1), device=device, dtype=torch.float32),
                "dbias_g": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
                "dbias_u": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
            }
            epi.update(sinks)
            return sinks

        def _finalize_sink(self, name, sink, cu_offs, plan):
            assert cu_offs.dtype is torch.int32 and cu_offs.is_contiguous()
            return sink.squeeze(-1) if name == "dscore" else sink

    def _strict_run_plan(plan, A, B, D, C, epi_vals, *, cu_seqlens_m, A_idx=None):
        align_elems = max(1, 16 // max(1, A.element_size()))
        assert A.ndim == 2
        assert A.stride(1) == 1, f"mA.strides[1] must be 1, got {A.stride()}"
        assert A.stride(0) >= A.shape[1] and A.stride(0) % align_elems == 0, f"bad mA.stride(0): {A.stride()}"
        assert cu_seqlens_m.dtype is torch.int32 and cu_seqlens_m.is_contiguous()
        if A_idx is not None:
            assert A_idx.dtype is torch.int32 and A_idx.is_contiguous()
        if D is not None:
            assert D.is_contiguous()
        if C is not None:
            assert C.is_contiguous()
        assert epi_vals["postact"].is_contiguous()
        if "bias" in epi_vals and epi_vals["bias"] is not None:
            assert epi_vals["bias"].is_contiguous()
        if "score" in epi_vals:
            assert epi_vals["score"].dtype is torch.float32 and epi_vals["score"].is_contiguous()
        captured.append({"plan": plan, "A": A, "B": B, "D": D, "C": C})
        if D is not None:
            D.fill_(1.5)
        epi_vals["postact"].fill_(2.5)
        if "dscore" in epi_vals:
            epi_vals["dscore"].fill_(0.25)
            epi_vals["dbias_g"].fill_(0.5)
            epi_vals["dbias_u"].fill_(-0.5)

    monkeypatch.setattr(qe, "_run_gemm_epi_plan", _strict_run_plan)

    n_tokens, n_sorted, num_experts, hidden, inter = 8, 12, 2, 128, 64
    cu_i64 = torch.tensor([0, 6, 12], dtype=torch.int64)
    idx_noncontig = torch.arange(2 * n_sorted, dtype=torch.int64)[::2] % n_tokens
    w1_nc = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16).transpose(1, 2)
    b1_nc = torch.randn(2 * inter, num_experts, dtype=torch.bfloat16).t()
    w2_nc = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16).transpose(1, 2)
    preact_nc = torch.randn(2 * inter, n_sorted, dtype=torch.bfloat16).t()
    sw_nc = torch.rand(2 * n_sorted, dtype=torch.bfloat16)[::2]

    bad_a_cases = [
        # Exact out.sum().backward() expanded scalar grad: stride == (0, 0)!
        torch.ones((), dtype=torch.bfloat16).expand(n_tokens, hidden),
        # Column-major / transposed view: stride == (1, n_tokens).
        torch.randn(hidden, n_tokens, dtype=torch.bfloat16).t(),
        # Row-broadcast view: stride == (0, 1).
        torch.randn(1, hidden, dtype=torch.bfloat16).expand(n_tokens, hidden),
        # Unaligned row stride (130 % 8 != 0).
        torch.randn(n_tokens, hidden + 2, dtype=torch.bfloat16)[:, :hidden],
    ]

    for use_gather in (True, False):
        fwd_op = qe._ResolvedEpiOp(
            mod=None,
            plan="fwd",
            config=None,
            config_name="test",
            b_kn=True,
            use_gather_a=use_gather,
            has_bias=True,
            store_d=True,
            median_us=1.0,
        )
        bwd_op = qe._ResolvedEpiOp(
            mod=_FakeBwdMod(),
            plan="bwd",
            config=None,
            config_name="test",
            b_kn=False,
            use_gather_a=use_gather,
            has_bias=True,
            store_d=True,
            median_us=1.0,
        )
        for bad_a in bad_a_cases:
            pre_out_nc = torch.zeros(2 * inter, n_sorted, dtype=torch.bfloat16).t()
            post_out_nc = torch.zeros(inter, n_sorted, dtype=torch.bfloat16).t()
            d_out, p_out = qe.run_gptoss_fc1_swiglu_epilogue(
                fwd_op,
                bad_a,
                w1_nc,
                b1_nc,
                cu_i64,
                idx_noncontig,
                store_preact=True,
                preact_out=pre_out_nc,
                postact_out=post_out_nc,
            )
            assert d_out is pre_out_nc and float(pre_out_nc.min().item()) == 1.5
            assert p_out is post_out_nc and float(post_out_nc.min().item()) == 2.5

            dh_out_nc = torch.zeros(2 * inter, n_sorted, dtype=torch.bfloat16).t()
            ap_out_nc = torch.zeros(inter, n_sorted, dtype=torch.bfloat16).t()
            dh, ap, ds, db1 = qe.run_gptoss_dx2_dswiglu_epilogue(
                bwd_op,
                bad_a,
                w2_nc,
                preact_nc,
                sw_nc,
                cu_i64,
                idx_noncontig,
                b1_dtype=torch.bfloat16,
                dh_out=dh_out_nc,
                a_prime_out=ap_out_nc,
            )
            assert dh is dh_out_nc and float(dh_out_nc.min().item()) == 1.5
            assert ap is ap_out_nc and float(ap_out_nc.min().item()) == 2.5
            assert ds.shape == (n_sorted,) and db1 is not None and db1.shape == (num_experts, 2 * inter)

    # Valid wire-padded slice (stride=(144, 1), 144 % 8 == 0) MUST stay zero-copy under gather_A=True!
    wire_buf = torch.randn(n_tokens, hidden + 16, dtype=torch.bfloat16)
    wire_slice = wire_buf[:, :hidden]
    captured.clear()
    fwd_gather_op = qe._ResolvedEpiOp(
        mod=None,
        plan="fwd",
        config=None,
        config_name="test",
        b_kn=True,
        use_gather_a=True,
        has_bias=False,
        store_d=True,
        median_us=1.0,
    )
    qe.run_gptoss_fc1_swiglu_epilogue(
        fwd_gather_op,
        wire_slice,
        w1_nc.contiguous(),
        None,
        cu_i64.to(torch.int32),
        idx_noncontig.to(torch.int32).contiguous(),
        store_preact=True,
    )
    assert captured[-1]["A"].data_ptr() == wire_slice.data_ptr()
    assert captured[-1]["A"].stride() == (hidden + 16, 1)


def test_adamw_bf16_pipeline_vram_guard_uses_peak_allocated_to_protect_32k_ceiling():
    """Step-pipelined AdamW must evaluate headroom against max_memory_allocated (peak forward/backward),
    keeping 4K/8K/16K EP2 fully pipelined while keeping 32K near the VRAM ceiling synchronous."""
    if adamw_bf16 is None or _select_pipeline_start_idx is None:
        pytest.skip("triton unavailable")
    gib = 1024**3
    pipe_grad = int(8.9 * gib)
    # 134 GiB available to PyTorch (139.8 GiB H200 minus ~5.8 GiB DeepEP/NCCL/CUDA context).
    # At step() time activations are freed so cur_allocated drops to 82 GiB (mem_free=32, reserved=102).
    mem_free, mem_reserved, cur_alloc = 32 * gib, 102 * gib, 82 * gib

    # 4K / 8K / 16K EP2: peak_allocated = 82 / 92 / 104 GiB -> plenty of headroom -> full pipelining (start=1).
    for peak_gib in (82, 92, 104):
        eff_free = adamw_bf16._effective_pipeline_free_bytes(mem_free, mem_reserved, cur_alloc, peak_gib * gib)
        assert _select_pipeline_start_idx(24, eff_free, pipe_grad, any_uninitialized=False) == 1

    # Borderline headroom (peak=114 GiB -> 20 GiB free): narrows to upper-half pipelining (start=12).
    eff_mid = adamw_bf16._effective_pipeline_free_bytes(mem_free, mem_reserved, cur_alloc, 114 * gib)
    assert _select_pipeline_start_idx(24, eff_mid, pipe_grad, any_uninitialized=False) == 12

    # 32K EP2: peak_allocated=122 GiB (only 12 GiB free at peak even though step() trough looks like 52 GiB free!)
    # -> MUST return None (clean synchronous, avoiding cross-stream CachingAllocator fragmentation).
    eff_32k = adamw_bf16._effective_pipeline_free_bytes(mem_free, mem_reserved, cur_alloc, 122 * gib)
    assert eff_32k == 12 * gib
    assert _select_pipeline_start_idx(24, eff_32k, pipe_grad, any_uninitialized=False) is None


def test_quack_epilogue_m_bucket_selection_fail_closed_and_plan_reuse(monkeypatch):
    """M-bucketed SM90 QuACK epilogue selection must reuse parity-verified plans across buckets without re-JIT,
    include wide cooperative tiles in _SM90_EPI_TILE_SPECS, time sink finalization inside backward benchmarking,
    and fail closed to unfused whenever the fastest epilogue does not beat 0.97x the unfused baseline."""
    # Bucket boundaries map dynamic sorted-token counts onto stable benchmark buckets.
    assert qe._quack_epilogue_m_bucket(256) == 2048
    assert qe._quack_epilogue_m_bucket(3072) == 2048
    assert qe._quack_epilogue_m_bucket(3073) == 4096
    assert qe._quack_epilogue_m_bucket(4096) == 4096
    assert qe._quack_epilogue_m_bucket(6144) == 4096
    assert qe._quack_epilogue_m_bucket(6145) == 8192
    assert qe._quack_epilogue_m_bucket(12288) == 8192
    assert qe._quack_epilogue_m_bucket(12289) == 16384
    assert qe._quack_epilogue_m_bucket(24576) == 16384
    assert qe._quack_epilogue_m_bucket(24577) == 32768
    assert qe._quack_epilogue_m_bucket(65536) == 32768

    # Tile table uses proven SM90 ping-pong tiles satisfying acc_pair & gather_A contracts (no coop hang risk).
    assert all(spec[5] for spec in qe._SM90_EPI_TILE_SPECS)
    for _name, _tm, tn, _cm, cn, _pp in qe._SM90_EPI_TILE_SPECS:
        assert tn % 32 == 0 and cn == 1

    monkeypatch.setattr(qe, "_verified_fwd_cache", {})
    monkeypatch.setattr(qe, "_verified_bwd_cache", {})
    monkeypatch.setattr(qe, "_epilogue_bundle_cache", {})
    monkeypatch.setattr(qe, "_epilogue_logged", set())
    monkeypatch.setattr(qe, "supports_gptoss_quack_epilogue", lambda *_a, **_k: True)
    monkeypatch.setenv("HALO_GPTOSS_QUACK_EPILOGUE", "1")

    sink_events: list[str] = []

    class _FakeMod:
        def _alloc_sinks(self, epi, lead, width, cfg, device, is_bwd, *, num_seqs):
            sink_events.append("alloc")
            sinks = {
                "dscore": torch.zeros((lead[0], 1), device=device, dtype=torch.float32),
                "dbias_g": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
                "dbias_u": torch.zeros((num_seqs, width), device=device, dtype=torch.float32),
            }
            epi.update(sinks)
            return sinks

        def _finalize_sink(self, name, sink, cu_offs, plan):
            sink_events.append(f"fin:{name}")
            return sink.squeeze(-1) if name == "dscore" else sink

    verify_calls = {"fwd_d": 0, "fwd_nod": 0, "bwd": 0}
    last_call: list[tuple[str, int]] = []

    def _fake_verify_fwd(*, has_bias, store_d, use_gather_a, device, dtype, bias_dtype, skip_reasons=None):
        verify_calls["fwd_d" if store_d else "fwd_nod"] += 1
        return (
            qe._VerifiedEpiCandidate(
                mod=_FakeMod(),
                plan="fwd:128x128_pp",
                config=None,
                config_name="128x128_pp",
                b_kn=True,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=store_d,
            ),
            qe._VerifiedEpiCandidate(
                mod=_FakeMod(),
                plan="fwd:256x192_coop",
                config=None,
                config_name="256x192_coop",
                b_kn=True,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=store_d,
            ),
        )

    def _fake_verify_bwd(*, has_bias, use_gather_a, device, dtype, skip_reasons=None):
        verify_calls["bwd"] += 1
        return (
            qe._VerifiedEpiCandidate(
                mod=_FakeMod(),
                plan="bwd:128x128_pp",
                config=None,
                config_name="128x128_pp",
                b_kn=False,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=True,
            ),
            qe._VerifiedEpiCandidate(
                mod=_FakeMod(),
                plan="bwd:256x192_coop",
                config=None,
                config_name="256x192_coop",
                b_kn=False,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=True,
            ),
        )

    def _fake_run_plan(plan, A, B, D, C, epi_vals, *, cu_seqlens_m, A_idx=None):
        last_call.append((str(plan), int(cu_seqlens_m[-1].item())))

    timings_us: dict[tuple[str, int], float] = {
        # Small M (4096): ping-pong epilogue beats unfused baseline by > 3% -> ACTIVE.
        ("fwd:128x128_pp", 4096): 220.0,
        ("fwd:256x192_coop", 4096): 260.0,
        ("base:fc1", 4096): 290.0,
        ("bwd:128x128_pp", 4096): 330.0,
        ("bwd:256x192_coop", 4096): 355.0,
        ("base:dx2", 4096): 370.0,
        # Large M (16384): even wide cooperative tile does not beat 0.97x unfused -> FAIL-CLOSED.
        ("fwd:128x128_pp", 16384): 1080.0,
        ("fwd:256x192_coop", 16384): 930.0,
        ("base:fc1", 16384): 920.0,
        ("bwd:128x128_pp", 16384): 755.0,
        ("bwd:256x192_coop", 16384): 660.0,
        ("base:dx2", 16384): 650.0,
    }

    def _fake_time(device, fn, *, warmup=2, iters=5):
        last_call.clear()
        fn()
        assert last_call, "benchmark callback did not invoke target op"
        return timings_us[last_call[-1]]

    def _fc1_base(bx, bw1, bb1, boffs, bcu, bidx, beids):
        last_call.append(("base:fc1", int(bcu[-1].item())))

    def _dx2_base(bg, bw2, bpre, bb1, bscore, boffs, bcu, bidx, beids):
        last_call.append(("base:dx2", int(bcu[-1].item())))

    monkeypatch.setattr(qe, "_verify_fwd_candidates", _fake_verify_fwd)
    monkeypatch.setattr(qe, "_verify_bwd_candidates", _fake_verify_bwd)
    monkeypatch.setattr(qe, "_run_gemm_epi_plan", _fake_run_plan)
    monkeypatch.setattr(qe, "_time_cuda_median_us", _fake_time)

    common_kw = {
        "has_bias": True,
        "bias_dtype": torch.bfloat16,
        "num_experts": 4,
        "hidden": 64,
        "intermediate": 32,
        "alpha": 1.702,
        "limit": 7.0,
        "interleaved": True,
        "fc1_baseline_fn": _fc1_base,
        "dx2_baseline_fn": _dx2_base,
    }

    # Small M bucket (4096): both fc1_fwd and dx2_bwd win >3% over baseline and activate 128x128_pp.
    b_small = qe.resolve_gptoss_quack_epilogue(torch.device("cpu"), torch.bfloat16, n_sorted=4096, **common_kw)
    assert b_small is not None and b_small.m_bucket == 4096
    assert b_small.fwd_store_d is not None and b_small.fwd_store_d.config_name == "128x128_pp"
    assert b_small.bwd_dx2 is not None and b_small.bwd_dx2.config_name == "128x128_pp"
    # Backward timing MUST include sink alloc + dscore/dbias_g/dbias_u finalization.
    assert {"alloc", "fin:dscore", "fin:dbias_g", "fin:dbias_u"} <= set(sink_events)

    # Large M bucket (16384): both ops fail closed (None) AND reuse cached verified candidates (ZERO re-JIT!).
    b_large = qe.resolve_gptoss_quack_epilogue(torch.device("cpu"), torch.bfloat16, n_sorted=16384, **common_kw)
    assert b_large is None
    assert verify_calls == {"fwd_d": 1, "fwd_nod": 1, "bwd": 1}

    # Explicit force override bypasses the speed gate and picks the fastest tile (256x192_coop) at M=16384.
    qe._epilogue_bundle_cache.clear()
    monkeypatch.setenv("HALO_GPTOSS_QUACK_EPILOGUE", "force")
    b_forced = qe.resolve_gptoss_quack_epilogue(torch.device("cpu"), torch.bfloat16, n_sorted=16384, **common_kw)
    assert b_forced is not None and b_forced.m_bucket == 16384
    assert b_forced.fwd_store_d is not None and b_forced.fwd_store_d.config_name == "256x192_coop"
    assert b_forced.bwd_dx2 is not None and b_forced.bwd_dx2.config_name == "256x192_coop"
    assert verify_calls == {"fwd_d": 1, "fwd_nod": 1, "bwd": 1}


def test_adamw_bf16_5bucket_packed_dma_and_sm_capped_persistent_dispatch(monkeypatch):
    """Pipelined AdamWBF16 must coalesce 23 layers into 5 forward-order buckets, pack multi-chunk launch tables with
    16-byte alignment in one DMA slot, cap pipelined CTAs via persistent grid-stride kernels covering every logical
    pid exactly once, and synchronize/clear all sibling layer keys once per bucket."""
    if adamw_bf16 is None or AdamWBF16 is None or _StaticChunkLayout is None:
        pytest.skip("triton unavailable")

    # 1. Forward-order exponential bucket coalescing: 23 layers (1..23) -> 5 buckets.
    assert adamw_bf16._build_pipeline_layer_buckets(range(1, 24)) == [
        (1, 2),
        (3, 4, 5, 6),
        (7, 8, 9, 10),
        (11, 12, 13, 14, 15, 16),
        (17, 18, 19, 20, 21, 22, 23),
    ]
    assert adamw_bf16._build_pipeline_layer_buckets([]) == []
    assert adamw_bf16._build_pipeline_layer_buckets([1]) == [(1,)]
    assert adamw_bf16._build_pipeline_layer_buckets(range(12, 24)) == [
        (12, 13),
        (14, 15, 16, 17),
        (18, 19, 20, 21),
        (22, 23),
    ]

    # 2. Pipeline CTA cap defaults to 0 (uncapped full-grid HBM3e saturation) with explicit env override.
    monkeypatch.delenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", raising=False)
    assert adamw_bf16._pipe_max_programs(torch.device("cpu")) == 0
    monkeypatch.setenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", "0")
    assert adamw_bf16._pipe_max_programs(torch.device("cpu")) == 0
    monkeypatch.setenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", "36")
    assert adamw_bf16._pipe_max_programs(torch.device("cpu")) == 36

    # 3. _StaticChunkLayout struct.pack_into refresh + 16-byte-aligned multi-chunk _stage_packed_chunks packing.
    torch.manual_seed(808)
    group_a = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    group_b = {"lr": 2e-3, "betas": (0.9, 0.95), "eps": 1e-6, "weight_decay": 0.05}
    pack_inputs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    expected_tables: list[tuple[torch.Tensor, torch.Tensor]] = []
    for chunk_i, k in enumerate((1, 2, 3, 4, 5)):
        params = [nn.Parameter(torch.randn(16 * (j + 1), dtype=torch.bfloat16)) for j in range(k)]
        states = [{"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)} for p in params]
        for p in params:
            p.grad = torch.randn_like(p)
        # Mix shared-hparam and heterogeneous-hparam chunks.
        groups = [group_a if (chunk_i % 2 == 0 or j % 2 == 0) else group_b for j in range(k)]
        upds1 = [
            _fused_update(p, f"c{chunk_i}.p{j}", st, g)
            for j, (p, st, g) in enumerate(zip(params, states, groups, strict=True))
        ]
        idx1, hp1, np1 = _launch_tables(upds1)
        layout = _StaticChunkLayout(upds1, idx1, hp1, np1)
        # Step 2: fresh grad allocations, incremented step/seeds, updated lr -> try_refresh must match _launch_tables bit-for-bit!
        g2_a = {**group_a, "lr": 5e-4}
        g2_b = {**group_b, "lr": 7e-4}
        for p, st in zip(params, states, strict=True):
            st["step"] = 2
            p.grad = torch.randn_like(p)
        groups2 = [g2_a if (chunk_i % 2 == 0 or j % 2 == 0) else g2_b for j in range(k)]
        upds2 = [
            _fused_update(p, f"c{chunk_i}.p{j}", st, g)
            for j, (p, st, g) in enumerate(zip(params, states, groups2, strict=True))
        ]
        ref_idx2, ref_hp2, ref_np2 = _launch_tables(upds2)
        refreshed = layout.try_refresh(upds2)
        assert refreshed is not None
        got_idx2, got_hp2, got_np2 = refreshed
        assert got_np2 == ref_np2
        assert torch.equal(got_idx2, ref_idx2)
        assert torch.equal(got_hp2, ref_hp2)
        pack_inputs.append((k, got_idx2, got_hp2, layout.packed if chunk_i % 2 == 0 else None))
        expected_tables.append((ref_idx2, ref_hp2))

    # Exercise the real CUDA multi-chunk packing path using a CPU-backed fake staging pool on device="cuda:0".
    fake_cuda = torch.device("cuda", 0)
    acquired_slots: list[object] = []

    class _FakeSlot:
        def __init__(self, cap: int):
            _, _, _, total_i64 = adamw_bf16._packed_i64_layout(cap)
            self.capacity = cap
            self.pinned_packed = torch.empty(total_i64, dtype=torch.int64)
            self.dev_packed = torch.empty(total_i64, dtype=torch.int64)
            self.in_flight = True
            self.used = False
            self.event = SimpleNamespace(record=lambda *_a, **_k: None, query=lambda: True)

    class _FakePool:
        def acquire(self, needed: int):
            slot = _FakeSlot(needed)
            acquired_slots.append(slot)
            return slot

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(adamw_bf16, "_staging_pools", {fake_cuda: _FakePool()})

    views, slot = adamw_bf16._stage_packed_chunks(fake_cuda, pack_inputs)
    assert len(acquired_slots) == 1 and slot is acquired_slots[0] and slot.in_flight is True
    assert len(views) == len(expected_tables)
    for (dev_idx, dev_hp), (exp_idx, exp_hp) in zip(views, expected_tables, strict=True):
        assert dev_idx.data_ptr() % 16 == 0, f"unaligned index ptr: {dev_idx.data_ptr()}"
        assert dev_hp.data_ptr() % 16 == 0, f"unaligned hparam ptr: {dev_hp.data_ptr()}"
        assert torch.equal(dev_idx, exp_idx)
        assert torch.equal(dev_hp, exp_hp)
    # Abort unwind safety: bad chunk shape clears slot.in_flight instead of leaking an in-flight slot.
    bad_idx = torch.zeros((2, 2), dtype=torch.int64)
    with pytest.raises(RuntimeError):
        adamw_bf16._stage_packed_chunks(fake_cuda, [(3, bad_idx, expected_tables[2][1], None)])
    assert acquired_slots[-1].in_flight is False

    # 4. Capped launcher routing & persistent grid-stride logical-pid coverage invariant.
    launch_log: list[tuple[str, tuple[int, ...], int]] = []

    def _make_kernel_spy(tag: str):
        class _Spy:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    # total_programs is arg index 7 for capped kernels.
                    total_p = int(args[7]) if len(args) > 7 and isinstance(args[7], int) else -1
                    launch_log.append((tag, tuple(grid), total_p))

                return _call

        return _Spy()

    p0 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p0.grad = torch.randn_like(p0)
    u_bf16 = _fused_update(
        p0, "p0", {"step": 1, "exp_avg": torch.zeros_like(p0), "exp_avg_sq": torch.zeros_like(p0)}, group_a
    )
    idx_b, hp_b, _ = _launch_tables([u_bf16])
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_streaming_capped_kernel", _make_kernel_spy("bf16_stream_cap"))
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_capped_kernel", _make_kernel_spy("bf16_cap"))
    monkeypatch.setattr(adamw_bf16, "_adam_fp32_capped_kernel", _make_kernel_spy("fp32_cap"))
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda *_a, **_k: launch_log.append(("bf16_uncap", (), 0)))
    monkeypatch.setattr(adamw_bf16, "_launch_fused_fp32", lambda *_a, **_k: launch_log.append(("fp32_uncap", (), 0)))

    monkeypatch.setattr(adamw_bf16, "_use_streaming_bf16_kernel", lambda _d: True)
    adamw_bf16._launch_fused_capped([u_bf16], idx_b, hp_b, 200, 44, None, None, 256)
    assert launch_log[-1] == ("bf16_stream_cap", (44,), 200)
    monkeypatch.setattr(adamw_bf16, "_use_streaming_bf16_kernel", lambda _d: False)
    adamw_bf16._launch_fused_capped([u_bf16], idx_b, hp_b, 200, 44, None, None, 256)
    assert launch_log[-1] == ("bf16_cap", (44,), 200)
    # Below cap or cap == 0 falls back cleanly to uncapped launcher.
    adamw_bf16._launch_fused_capped([u_bf16], idx_b, hp_b, 32, 44, None, None, 256)
    assert launch_log[-1][0] == "bf16_uncap"
    adamw_bf16._launch_fused_capped([u_bf16], idx_b, hp_b, 200, 0, None, None, 256)
    assert launch_log[-1][0] == "bf16_uncap"

    pf = nn.Parameter(torch.randn(64, dtype=torch.float32))
    pf.grad = torch.randn_like(pf)
    u_f32 = adamw_bf16._fused_fp32_update(
        pf, {"step": 1, "exp_avg": torch.zeros_like(pf), "exp_avg_sq": torch.zeros_like(pf)}, group_a
    )
    idx_f, hp_f, _ = _launch_tables([u_f32])
    adamw_bf16._launch_fused_fp32_capped([u_f32], idx_f, hp_f, 150, 44, None, None, 256)
    assert launch_log[-1] == ("fp32_cap", (44,), 150)
    adamw_bf16._launch_fused_fp32_capped([u_f32], idx_f, hp_f, 40, 44, None, None, 256)
    assert launch_log[-1][0] == "fp32_uncap"

    # Persistent grid-stride coverage invariant: every logical pid in [0, total) visited once, no gaps or duplicates.
    for total_progs in (45, 88, 133, 4096):
        visited = [pid for cta in range(44) for pid in range(cta, total_progs, 44)]
        assert len(visited) == total_progs and set(visited) == set(range(total_progs))

    # 5. wait_for_layer waits ONCE per coalesced bucket and pops all sibling layer keys.
    opt = AdamWBF16([{"params": [p0], "param_names": ["p0"]}], lr=1e-3, use_triton=False)
    waited_events: list[object] = []
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _d: SimpleNamespace(wait_event=lambda ev: waited_events.append(ev)),
    )
    keys = [object() for _ in range(4)]
    sib_ids = tuple(id(k) for k in keys)
    fake_evt = object()
    entry = adamw_bf16._PendingPipelinedLayer(
        device=fake_cuda, event=fake_evt, refs=(p0.grad,), sibling_key_ids=sib_ids
    )
    for kid in sib_ids:
        opt._pending_pipe_layers[kid] = entry
    assert opt.wait_for_layer(keys[0]) is True
    assert waited_events == [fake_evt]
    assert entry.refs == ()
    assert not opt._pending_pipe_layers
    for sib in keys[1:]:
        assert opt.wait_for_layer(sib) is False
    assert len(waited_events) == 1


def test_deferred_dw1_coalesces_direct_norm_launches_and_matches_exact_sum(monkeypatch):
    """Cross-layer deferred dW1 must defer Layer L+1's dW1 squared norm out of combine_backward_async(L) and merge it
    into Layer L's 4-tensor dispatch_backward_async(L) direct-norm launch (halving launches from 2*L to L+1)."""
    torch.manual_seed(809)
    monkeypatch.setattr(ep_cfg_mod, "supports_grouped_mm", lambda: True)
    cfg = _tiny_gptoss_config(num_hidden_layers=4, hidden_size=24, intermediate_size=16, num_local_experts=4)
    model = GptOssForCausalLM(cfg)
    ep_cfg = EPConfig(
        1,
        stage_world_size=1,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        use_grouped_gemm=True,
    )
    ep_cfg.finalize_expert_assignment(4)
    layers = [EPGptOssMoELayer(model.model.layers[i].mlp, ep_cfg) for i in range(4)]

    state = {"in_combine_bwd": False}
    for lyr in layers:

        class _SpyBackend:
            wire_hidden = 32
            needs_wire_pad = True

            def dispatch_forward(self, x, topk_idx, topk_weights, *, keep_wire_width=False):
                counts = tuple(int((topk_idx == e).sum().item()) for e in range(4))
                recv_x = pad_last_dim_zero(x, self.wire_hidden) if keep_wire_width else x
                return recv_x, topk_idx, topk_weights, {"n": x.shape[0]}, counts

            def combine_forward(self, x, topk_weights, handle):
                return x[:, :24]

            def combine_backward(self, grad_combined_x, handle, *, keep_wire_width=False):
                return pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x

            def combine_backward_async(self, grad_combined_x, handle, *, keep_wire_width=False):
                state["in_combine_bwd"] = True
                out = pad_last_dim_zero(grad_combined_x, self.wire_hidden) if keep_wire_width else grad_combined_x

                class _CbEvt:
                    def current_stream_wait(self, release_handle: bool = False):
                        state["in_combine_bwd"] = False

                return out, _CbEvt()

            def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
                return grad_recv_x[:, :24], grad_recv_topk_weights, None

        lyr.ep_size = 2
        lyr.dispatcher._noop = False
        lyr.dispatcher.backend = _SpyBackend()
        lyr.dispatcher._ensure_buffer = lambda *_a, **_k: None

    norm_calls: list[tuple[int, bool]] = []
    orig_accum = gptoss_sonic_moe.accumulate_direct_grad_norm_sq

    def _spy_accum(shards, acc):
        norm_calls.append((len(shards), bool(state["in_combine_bwd"])))
        return orig_accum(shards, acc)

    monkeypatch.setattr(gptoss_sonic_moe, "accumulate_direct_grad_norm_sq", _spy_accum)
    monkeypatch.setenv("HALO_GPTOSS_DEFER_DW1", "1")
    monkeypatch.setenv("HALO_GPTOSS_SCRATCH_ARENA", "0")

    shared_acc = torch.zeros((), dtype=torch.float32)
    for lyr in layers:
        lyr._sonic_norm_step_token = 77
        lyr._sonic_norm_acc = shared_acc
        lyr._sonic_norm_seen_ids = set()
        lyr._sonic_norm_failed = False

    h = (torch.randn(2, 6, 24) * 0.4).requires_grad_(True)
    for lyr in layers:
        h, _ = lyr(h)
    h.backward(torch.randn(2, 6, 24) * 0.5)

    # 4 layers -> 4 + 1 = 5 launches (3 for L3, merged 4-tensor for L2/L1/L0, final 1 for L0's dW1),
    # and ZERO direct-norm launches inside combine_backward_async!
    assert norm_calls == [(3, False), (4, False), (4, False), (4, False), (1, False)]
    assert getattr(gptoss_sonic_moe._deferred_dw1_state, "task", None) is None
    assert getattr(gptoss_sonic_moe._deferred_dw1_state, "pending_norm", None) is None

    exp_params = [p for lyr in layers for _, p in lyr.expert_named_params() if p.grad is not None]
    assert len(exp_params) == 16
    all_seen = set().union(*(lyr._sonic_norm_seen_ids for lyr in layers))
    assert all_seen == {id(p) for p in exp_params}
    assert all(not lyr._sonic_norm_failed for lyr in layers)
    expected_sq = sum(p.grad.float().pow(2).sum() for p in exp_params)
    torch.testing.assert_close(shared_acc, expected_sq, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
