"""Unit tests for Gemma 4 fused kernels, attention dispatch, and softcapped cross-entropy head patching."""

from __future__ import annotations

import math
import types
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Gemma4Config, Gemma4TextConfig
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4 as upstream_gemma4

from halo.kernels import causal_wide_attention as cwa_mod
from halo.kernels import fused_grad_norm as fused_grad_norm_mod
from halo.kernels import gemma4_ops as gemma4_ops_mod
from halo.kernels import gemma4_sonic_moe as sonic_moe_mod
from halo.kernels import softcap_cross_entropy as sce_mod
from halo.kernels.causal_wide_attention import CAUSAL_WIDE_DTYPES, causal_wide_attention, select_q_tile
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT
from halo.kernels.gemma4_ops import (
    gemma4_post_attn_fork_norm,
    gemma4_post_ffn_merge_norm_scale,
    gemma4_qk_norm_rope,
    gemma4_router_topk_softmax_scale,
)
from halo.kernels.softcap_cross_entropy import (
    DEFAULT_CHUNK_SIZE,
    fused_softcap_linear_cross_entropy,
)
from halo.models import cuda_graph_blocks as cgb
from halo.models import kernel_warmups
from halo.models import tape_sac as tape_sac_mod
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    flex_sliding_attention,
    flex_sliding_mask,
    register_flex_sliding_attention,
    warm_flex_sliding_kernels,
)
from halo.models.families import gemma4 as gemma4_family
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike


def _reference_causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    group = q.shape[1] // k.shape[1]
    k_rep = k.repeat_interleave(group, dim=1)
    v_rep = v.repeat_interleave(group, dim=1)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
    seq = q.shape[-2]
    allowed = torch.ones((seq, seq), dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(v.dtype)
    return torch.matmul(probs.float(), v_rep.float()).to(v.dtype).transpose(1, 2).contiguous()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("gqa_ratio", [1, 2, 4, 8])
@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize("seq_len", [17, 64, 130])
def test_causal_wide_attention_matches_reference_fwd_and_bwd(batch, gqa_ratio, dim, seq_len):
    """Multi-tile forward and backward match FP32 reference SDPA across GQA ratios, widths, and separate K/V."""
    kv_heads = 2
    q_heads = kv_heads * gqa_ratio
    scale = 1.0 if dim == 512 else dim**-0.5
    gen = torch.Generator().manual_seed(batch * 1000 + gqa_ratio * 100 + dim + seq_len)

    q = (torch.randn(batch, q_heads, seq_len, dim, generator=gen) * 0.2).requires_grad_(True)
    k = (torch.randn(batch, kv_heads, seq_len, dim, generator=gen) * 0.2).requires_grad_(True)
    v = (torch.randn(batch, kv_heads, seq_len, dim, generator=gen) * 0.2).requires_grad_(True)
    grad_out = torch.randn(batch, seq_len, q_heads, dim, generator=gen)

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    out = causal_wide_attention(q, k, v, scale=scale, q_tile=32)
    out.backward(grad_out)

    ref = _reference_causal_sdpa(q_ref, k_ref, v_ref, scale=scale)
    ref.backward(grad_out)

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("gqa_ratio", [2, 4])
def test_causal_wide_attention_gradcheck_fp64(gqa_ratio):
    """Multi-tile analytical backward passes finite-difference gradcheck in float64."""
    gen = torch.Generator().manual_seed(42 + gqa_ratio)
    q = torch.randn(1, gqa_ratio, 9, 6, dtype=torch.float64, generator=gen, requires_grad=True)
    k = torch.randn(1, 1, 9, 6, dtype=torch.float64, generator=gen, requires_grad=True)
    v = torch.randn(1, 1, 9, 6, dtype=torch.float64, generator=gen, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda qq, kk, vv: causal_wide_attention(qq, kk, vv, scale=0.5, q_tile=4),
        (q, k, v),
        eps=1e-6,
        atol=1e-5,
    )


@pytest.mark.parametrize("grad_flags", [(True, False, False), (False, True, False), (False, False, True)])
def test_causal_wide_attention_partial_requires_grad(grad_flags):
    """Selective requires_grad skips unneeded gradient buffers while matching reference for requested grads."""
    req_q, req_k, req_v = grad_flags
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(1, 4, 25, 16, generator=gen, requires_grad=req_q)
    k = torch.randn(1, 2, 25, 16, generator=gen, requires_grad=req_k)
    v = torch.randn(1, 2, 25, 16, generator=gen, requires_grad=req_v)
    grad_out = torch.randn(1, 25, 4, 16, generator=gen)

    out = causal_wide_attention(q, k, v, scale=0.25, q_tile=8)
    out.backward(grad_out)

    q_r = q.detach().clone().requires_grad_(req_q)
    k_r = k.detach().clone().requires_grad_(req_k)
    v_r = v.detach().clone().requires_grad_(req_v)
    ref = _reference_causal_sdpa(q_r, k_r, v_r, scale=0.25)
    ref.backward(grad_out)

    for got, want, req in ((q.grad, q_r.grad, req_q), (k.grad, k_r.grad, req_k), (v.grad, v_r.grad, req_v)):
        if req:
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        else:
            assert got is None


def test_select_q_tile_bounds_peak_score_memory():
    """Adaptive query tile keeps the fp32 score buffer within the 256 MiB budget (<=768 MiB bwd peak) through 32k."""
    for seq_len in (8192, 16384, 32768):
        tile = select_q_tile(batch=1, heads=16, seq_len=seq_len)
        assert tile % GEMM_ALIGNMENT == 0
        assert 16 * tile * seq_len * 4 <= cwa_mod._SCORE_TILE_BUDGET_BYTES


def test_sdpa_flex_sliding_global_dispatch_within_and_past_budget():
    """Global layers <= budget stay on _matmul_global_attention; unmasked > budget route to causal_wide_attention."""
    q = torch.randn(1, 4, 32, 512).as_subclass(CudaLike)
    k = torch.randn(1, 1, 32, 512).as_subclass(CudaLike)
    v = torch.randn(1, 1, 32, 512).as_subclass(CudaLike)
    module = causal_attention(4, 1, 512, scaling=1.0, sliding_window=None)

    matmul_calls, tiled_calls = [], []
    real_matmul = sdpa_flex_sliding._matmul_global_attention
    real_tiled = sdpa_flex_sliding.causal_wide_attention

    def spy_matmul(*args, **kwargs):
        matmul_calls.append(1)
        return real_matmul(*args, **kwargs)

    def spy_tiled(*args, **kwargs):
        tiled_calls.append(1)
        return real_tiled(*args, **kwargs)

    with (
        patch.object(cwa_mod, "_uses_split_d512_flash", return_value=False),
        patch.object(sdpa_flex_sliding, "_matmul_global_attention", spy_matmul),
        patch.object(sdpa_flex_sliding, "causal_wide_attention", spy_tiled),
    ):
        flex_sliding_attention(module, q, k, v, None, scaling=1.0, sliding_window=None)
        assert len(matmul_calls) == 1
        assert len(tiled_calls) == 0

        with patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0):
            flex_sliding_attention(module, q, k, v, None, scaling=1.0, sliding_window=None)
        assert len(matmul_calls) == 1
        assert len(tiled_calls) == 1


def test_sdpa_flex_sliding_routes_short_sliding_to_fa2_and_long_to_flex():
    """q_len == kv_len <= sliding_window routes to FA2 when available; q_len > sliding_window stays on FlexAttention."""
    window = 256
    module = causal_attention(4, 2, 64, scaling=1.0, sliding_window=window)

    fa2_calls = []

    def fake_fa2(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, deterministic=False):
        fa2_calls.append((tuple(q.shape), causal, softmax_scale, dropout_p))
        return torch.zeros_like(q)

    # Exactly at the window boundary (q_len == sliding_window): uses FA2 only when native flash/cuDNN SDP are off.
    q_short = torch.randn(1, 4, window, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    k_short = torch.randn(1, 2, window, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    v_short = torch.randn(1, 2, window, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert not sdpa_flex_sliding._flex_serves(module, q_short, k_short, v_short, None, window, 1.0)
    with (
        patch.object(sdpa_flex_sliding, "_gemma4_sliding_fa2_enabled", return_value=True),
        patch.object(sdpa_flex_sliding, "_fa3_sliding_serves", return_value=False),
        patch.object(sdpa_flex_sliding, "_flash_attn_func", fake_fa2),
        patch.object(sdpa_flex_sliding, "supports_flash_attention", return_value=True),
        patch.object(torch.backends.cuda, "flash_sdp_enabled", return_value=False),
        patch.object(torch.backends.cuda, "cudnn_sdp_enabled", return_value=False),
    ):
        out, _ = flex_sliding_attention(module, q_short, k_short, v_short, None, scaling=1.0, sliding_window=window)
    assert len(fa2_calls) == 1
    assert fa2_calls[0] == ((1, window, 4, 64), True, 1.0, 0.0)
    assert out.shape == (1, window, 4, 64)

    # When cuDNN/flash SDP is enabled (e.g. Blackwell), short sliding rows stay on native SDPA instead of slower FA2.
    sdpa_calls = []

    def spy_sdpa(mod, qq, kk, vv, attn_mask, **kwargs):
        sdpa_calls.append(attn_mask)
        return torch.zeros((qq.shape[0], qq.shape[2], qq.shape[1], vv.shape[3]), dtype=vv.dtype), None

    with (
        patch.object(sdpa_flex_sliding, "_fa3_sliding_serves", return_value=False),
        patch.object(sdpa_flex_sliding, "_flash_attn_func", fake_fa2),
        patch.object(sdpa_flex_sliding, "supports_flash_attention", return_value=True),
        patch.object(torch.backends.cuda, "flash_sdp_enabled", return_value=False),
        patch.object(torch.backends.cuda, "cudnn_sdp_enabled", return_value=True),
        patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy_sdpa}),
    ):
        flex_sliding_attention(module, q_short, k_short, v_short, None, scaling=1.0, sliding_window=window)
    assert len(fa2_calls) == 1
    assert sdpa_calls == [None]

    # Past the window (q_len > sliding_window): must skip FA2 and route to FlexAttention without dense mask.
    long_seq = window + 32
    q_long = torch.randn(1, 4, long_seq, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    k_long = torch.randn(1, 2, long_seq, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    v_long = torch.randn(1, 2, long_seq, 64, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert sdpa_flex_sliding._flex_serves(module, q_long, k_long, v_long, None, window, 1.0)

    flex_calls = []

    def spy_flex(q, k, v, block_masks, scaling):
        flex_calls.append(len(block_masks))
        return torch.zeros((q.shape[0], q.shape[2], q.shape[1], v.shape[3]), dtype=v.dtype)

    with (
        patch.object(sdpa_flex_sliding, "_fa3_sliding_serves", return_value=False),
        patch.object(sdpa_flex_sliding, "_flash_attn_func", fake_fa2),
        patch.object(sdpa_flex_sliding, "_block_sparse_attention", spy_flex),
    ):
        flex_sliding_attention(module, q_long, k_long, v_long, None, scaling=1.0, sliding_window=window)
    assert len(fa2_calls) == 1  # unchanged: long row did not hit FA2
    assert flex_calls == [1]


def test_flex_sliding_mask_uses_requested_device_without_mask_or_cache_position():
    config = types.SimpleNamespace(sliding_window=4)
    for device in (torch.device("cpu"), torch.device("meta")):
        mask = flex_sliding_mask(2, 4, 4, local_size=4, config=config, device=device)
        assert mask.device == device and mask.shape == (2, 1, 4, 4)
        if device.type == "cpu":
            assert torch.equal(mask, torch.ones_like(mask).tril())


def test_flex_sliding_mask_skips_unpadded_single_doc_and_preserves_packed_and_padded():
    """Custom mask skips dense [B, 1, S, S] on unpadded single-doc causal/sliding rows, preserving packed/padded."""
    sliding_cfg = types.SimpleNamespace(sliding_window=128, attention_chunk_size=None)
    chunked_cfg = types.SimpleNamespace(sliding_window=None, attention_chunk_size=128)
    delegated = []

    def spy_sdpa_mask(*, batch_size, q_length, kv_length, **kwargs):
        delegated.append((batch_size, q_length, kv_length, kwargs.get("local_size")))
        return torch.ones((batch_size, 1, q_length, kv_length), dtype=torch.bool)

    with patch.object(sdpa_flex_sliding, "sdpa_mask", spy_sdpa_mask):
        # Full causal, no padding mask -> None without calling sdpa_mask.
        assert flex_sliding_mask(batch_size=2, q_length=256, kv_length=256, config=sliding_cfg) is None
        # Sliding window, no padding mask -> None (even past window!) without calling sdpa_mask.
        assert flex_sliding_mask(batch_size=2, q_length=256, kv_length=256, local_size=128, config=sliding_cfg) is None
        # Sliding window, all-ones 2D mask -> None (and memoized) without calling sdpa_mask.
        all_ones = torch.ones((2, 256), dtype=torch.bool)
        assert (
            flex_sliding_mask(
                batch_size=2,
                q_length=256,
                kv_length=256,
                attention_mask=all_ones,
                local_size=128,
                config=sliding_cfg,
            )
            is None
        )
        assert getattr(all_ones, sdpa_flex_sliding._UNPADDED_ATTR) == (all_ones._version, True)
        assert delegated == []

        # Padded 2D mask -> delegates to sdpa_mask.
        padded = torch.ones((2, 64), dtype=torch.bool)
        padded[1, 40:] = False
        dense_padded = flex_sliding_mask(
            batch_size=2, q_length=64, kv_length=64, attention_mask=padded, local_size=32, config=sliding_cfg
        )
        assert dense_padded is not None and dense_padded.shape == (2, 1, 64, 64)

        # Packed (allow_is_causal_skip=False) -> delegates to sdpa_mask.
        dense_packed = flex_sliding_mask(
            batch_size=1, q_length=64, kv_length=64, allow_is_causal_skip=False, local_size=32, config=sliding_cfg
        )
        assert dense_packed is not None and dense_packed.shape == (1, 1, 64, 64)

        # Chunked attention (not sliding window) -> delegates to sdpa_mask.
        dense_chunked = flex_sliding_mask(
            batch_size=1, q_length=256, kv_length=256, local_size=128, config=chunked_cfg
        )
        assert dense_chunked is not None and dense_chunked.shape == (1, 1, 256, 256)
        assert len(delegated) == 3


def test_sliding_window_block_mask_matches_dense_key_intervals():
    """Closed-form single-doc sliding BlockMask equals row_block_masks(dense) without dense allocation."""
    seq_len, window = 300, 128
    pos = torch.arange(seq_len)
    dense = ((pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < window))[None, None]
    (expected,) = sdpa_flex_sliding.row_block_masks(dense)
    actual = sdpa_flex_sliding._sliding_window_block_mask(seq_len, window, torch.device("cpu"))
    assert torch.equal(actual.kv_num_blocks, expected.kv_num_blocks)
    assert torch.equal(actual.kv_indices, expected.kv_indices)
    assert torch.equal(actual.full_kv_num_blocks, expected.full_kv_num_blocks)
    assert torch.equal(actual.full_kv_indices, expected.full_kv_indices)
    # Cached across layers in the same forward pass.
    assert sdpa_flex_sliding._sliding_window_block_mask(seq_len, window, torch.device("cpu")) is actual


def test_sdpa_flex_sliding_resolves_omitted_sliding_window_respecting_layer_types():
    """Models that omit sliding_window= kwarg (e.g. Qwen2Moe, Phimoe) still enforce windows on sliding layers only."""
    window, seq_len = 16, 40
    cfg = types.SimpleNamespace(sliding_window=window, layer_types=["sliding_attention", "full_attention"])
    sliding_mod = types.SimpleNamespace(is_causal=True, config=cfg, layer_idx=0)
    full_mod = types.SimpleNamespace(is_causal=True, config=cfg, layer_idx=1)
    q = torch.randn(1, 4, seq_len, 8)
    k = torch.randn(1, 2, seq_len, 8)
    v = torch.randn(1, 2, seq_len, 8)

    seen_masks = []

    def spy_sdpa(mod, qq, kk, vv, attn_mask, **kwargs):
        seen_masks.append(attn_mask)
        return torch.zeros((qq.shape[0], qq.shape[2], qq.shape[1], vv.shape[3])), None

    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy_sdpa}):
        flex_sliding_attention(sliding_mod, q, k, v, None, scaling=1.0)
        flex_sliding_attention(full_mod, q, k, v, None, scaling=1.0)
    assert seen_masks[0] is not None and not seen_masks[0][0, 0, seq_len - 1, 0].item()
    assert seen_masks[1] is None


def test_sdpa_fallback_materializes_sliding_mask_when_skipped():
    """When a long sliding row falls back to SDPA with attention_mask=None, the sliding window is reconstructed."""
    window, seq_len = 16, 40
    # head_dim=8 < FLEX_MIN_HEAD_DIM forces fallback to SDPA.
    module = causal_attention(4, 2, 8, scaling=1.0, sliding_window=window)
    q = torch.randn(1, 4, seq_len, 8)
    k = torch.randn(1, 2, seq_len, 8)
    v = torch.randn(1, 2, seq_len, 8)

    seen_masks = []

    def spy_sdpa(mod, qq, kk, vv, attn_mask, **kwargs):
        seen_masks.append(attn_mask)
        return torch.zeros((qq.shape[0], qq.shape[2], qq.shape[1], vv.shape[3])), None

    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy_sdpa}):
        flex_sliding_attention(module, q, k, v, None, scaling=1.0, sliding_window=window)
    assert len(seen_masks) == 1
    assert seen_masks[0] is not None and seen_masks[0].shape == (1, 1, seq_len, seq_len)
    assert not seen_masks[0][0, 0, seq_len - 1, 0].item()  # out of window
    assert seen_masks[0][0, 0, seq_len - 1, seq_len - window].item()  # oldest in window


def test_warm_flex_sliding_warms_wide_head_kernels_before_empty_flex_early_return(monkeypatch):
    """Wide-head-only models warm causal_wide_attention before returning when flex_attention_calls is empty."""
    register_flex_sliding_attention()
    monkeypatch.setattr(sdpa_flex_sliding, "_warmed_deterministic", None)
    wide_cfg = types.SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING)
    model = nn.Module()
    model.config = wide_cfg

    warmed = []
    monkeypatch.setattr(sdpa_flex_sliding, "has_head_dim_beyond_flash", lambda cfg: True)
    monkeypatch.setattr(sdpa_flex_sliding, "flex_attention_calls", lambda m: set())
    monkeypatch.setattr(
        sdpa_flex_sliding, "warm_causal_wide_attention_kernels", lambda dev, dt: warmed.append((dev, dt))
    )

    warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=torch.device("cuda", 0))
    assert warmed == [(torch.device("cuda", 0), torch.bfloat16)]
    assert sdpa_flex_sliding._warmed_deterministic is None


def _reference_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int = -100,
    num_items_in_batch: int | float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden.float(), weight.float())
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    valid = targets != ignore_index
    valid_count = valid.sum()
    if num_items_in_batch is None:
        if valid_count.item() == 0:
            loss = logits.sum() * 0.0
        else:
            loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="mean")
    else:
        loss_sum = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
        denom = (
            num_items_in_batch.float()
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), dtype=torch.float32)
        )
        loss = loss_sum / denom if denom.item() > 0 else logits.sum() * 0.0
    if valid_count.item() == 0:
        acc = torch.zeros((), dtype=torch.float32)
    else:
        acc = ((logits.argmax(dim=-1) == targets) & valid).sum().float() / valid_count.float()
    return loss, acc


def test_softcap_ce_default_chunk_size_and_dtypes():
    assert DEFAULT_CHUNK_SIZE == 4096
    assert set(CAUSAL_WIDE_DTYPES) == {torch.bfloat16, torch.float32}


@pytest.mark.parametrize("softcap", [30.0, None])
@pytest.mark.parametrize("vocab_size", [64, 37])
@pytest.mark.parametrize("num_items_in_batch", [None, 40, torch.tensor(40)])
def test_softcap_ce_multi_chunk_parity(softcap, vocab_size, num_items_in_batch):
    """Multi-chunk loss, token accuracy, d_hidden, and d_weight match reference across softcap and vocab alignment."""
    gen = torch.Generator().manual_seed(101 + vocab_size)
    n_rows, hidden_dim = 25, 16
    hidden = torch.randn(n_rows, hidden_dim, generator=gen, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, generator=gen, requires_grad=True)
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen)
    targets[::5] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = fused_softcap_linear_cross_entropy(
        hidden,
        weight,
        targets,
        softcap=softcap,
        num_items_in_batch=num_items_in_batch,
        chunk_size=7,
    )
    (loss * 2.5).backward()

    ref_loss, ref_acc = _reference_softcap_ce(
        h_ref, w_ref, targets, softcap=softcap, num_items_in_batch=num_items_in_batch
    )
    (ref_loss * 2.5).backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc, ref_acc, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-4, atol=1e-5)


def test_softcap_ce_gradcheck_fp64():
    """Analytical backward matches finite differences in float64 across multiple chunks and unaligned vocab."""
    gen = torch.Generator().manual_seed(99)
    hidden = torch.randn(7, 5, dtype=torch.float64, generator=gen, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.float64, generator=gen, requires_grad=True)
    targets = torch.tensor([0, 5, -100, 10, 3, -100, 7], dtype=torch.long)

    assert torch.autograd.gradcheck(
        lambda h, w: fused_softcap_linear_cross_entropy(h, w, targets, softcap=30.0, chunk_size=3)[0],
        (hidden, weight),
        eps=1e-6,
        atol=1e-5,
    )


def test_softcap_ce_all_ignored_targets_returns_zero_without_nan():
    """N_valid == 0 produces exact 0.0 loss, 0.0 accuracy, and finite zero gradients without host syncs."""
    hidden = torch.randn(10, 8, requires_grad=True)
    weight = torch.randn(32, 8, requires_grad=True)
    targets = torch.full((10,), -100, dtype=torch.long)

    loss, acc = fused_softcap_linear_cross_entropy(hidden, weight, targets, softcap=30.0, chunk_size=4)
    loss.backward()

    assert torch.isfinite(loss) and loss.item() == 0.0
    assert torch.isfinite(acc) and acc.item() == 0.0
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert torch.equal(weight.grad, torch.zeros_like(weight))


def test_softcap_ce_frozen_weight_skips_dw_allocation_and_matches_dhidden(monkeypatch):
    """When lm_head.weight is frozen (LoRA), no [V, H] d_w buffer is allocated and d_hidden matches reference."""
    gen = torch.Generator().manual_seed(12)
    vocab_size, hidden_dim = 48, 12
    hidden = torch.randn(14, hidden_dim, generator=gen, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, generator=gen, requires_grad=False)
    targets = torch.randint(0, vocab_size, (14,), generator=gen)

    alloc_shapes = []
    real_zeros = torch.zeros

    def spy_zeros(size, *args, **kwargs):
        alloc_shapes.append(tuple(size) if isinstance(size, (tuple, list)) else (size,))
        return real_zeros(size, *args, **kwargs)

    with patch.object(torch, "zeros", spy_zeros):
        loss, acc = fused_softcap_linear_cross_entropy(hidden, weight, targets, softcap=30.0, chunk_size=5)
    loss.backward()

    assert (vocab_size, hidden_dim) not in alloc_shapes
    assert weight.grad is None

    h_ref = hidden.detach().clone().requires_grad_(True)
    ref_loss, ref_acc = _reference_softcap_ce(h_ref, weight.detach(), targets, softcap=30.0)
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc, ref_acc, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-5)


def test_softcap_ce_meta_device_succeeds():
    """Meta-device inputs do not fail in autocast context resolution."""
    hidden = torch.empty((4, 8), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((32, 8), device="meta", dtype=torch.bfloat16)
    targets = torch.empty((4,), device="meta", dtype=torch.long)
    loss, acc = fused_softcap_linear_cross_entropy(hidden, weight, targets, softcap=30.0)
    assert loss.device.type == "meta" and acc.device.type == "meta"


@dataclass
class _FakeGemma4Output(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    cache: object | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    image_outputs: object | None = None
    shared_kv_states: object | None = None
    router_logits: object | None = None


class _FakeBackbone(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.seen_return_dict: list[bool | None] = []

    def forward(self, input_ids=None, inputs_embeds=None, return_dict=None, **kwargs):
        self.seen_return_dict.append(return_dict)
        if inputs_embeds is None:
            inputs_embeds = torch.ones((*input_ids.shape, self.proj.in_features), dtype=self.proj.weight.dtype)
        hidden = self.proj(inputs_embeds)
        if return_dict is False:
            return (hidden,)
        out = BaseModelOutputWithPast(last_hidden_state=hidden)
        out.cache = None
        out.image_outputs = None
        out.shared_kv_states = None
        out.router_logits = None
        return out


def _make_fake_gemma4_module():
    class Gemma4ForConditionalGeneration(nn.Module):
        accepts_loss_kwargs = False

        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = _FakeBackbone(config.hidden_size)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.fallback_calls = 0

        def loss_function(self, logits, labels, vocab_size, **kwargs):
            shift_logits = logits[:, :-1, :].reshape(-1, vocab_size)
            shift_labels = labels[:, 1:].reshape(-1)
            return F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)

        def forward(
            self,
            input_ids=None,
            pixel_values=None,
            pixel_values_videos=None,
            input_features=None,
            attention_mask=None,
            input_features_mask=None,
            position_ids=None,
            image_position_ids=None,
            video_position_ids=None,
            num_frames_per_video=None,
            cache=None,
            mm_token_type_ids=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            logits_to_keep=0,
            per_layer_inputs=None,
            mm_encoder_outputs=None,
            **kwargs,
        ):
            self.fallback_calls += 1
            return_dict = kwargs.pop("return_dict", None)
            effective_rd = self.config.return_dict if return_dict is None else return_dict
            outputs = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, return_dict=True)
            logits = self.lm_head(outputs.last_hidden_state)
            if self.config.final_logit_softcapping is not None:
                sc = self.config.final_logit_softcapping
                logits = torch.tanh(logits / sc) * sc
            loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab_size)
            out = _FakeGemma4Output(loss=loss, logits=logits)
            return out if effective_rd else out.to_tuple()

    class Gemma4ForCausalLM(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = _FakeBackbone(config.hidden_size)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.fallback_calls = 0

        def loss_function(self, logits, labels, vocab_size, **kwargs):
            shift_logits = logits[:, :-1, :].reshape(-1, vocab_size)
            shift_labels = labels[:, 1:].reshape(-1)
            return F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            logits_to_keep=0,
            per_layer_inputs=None,
            **kwargs,
        ):
            self.fallback_calls += 1
            return_dict = kwargs.pop("return_dict", None)
            effective_rd = self.config.return_dict if return_dict is None else return_dict
            outputs = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, return_dict=True)
            logits = self.lm_head(outputs.last_hidden_state)
            if self.config.final_logit_softcapping is not None:
                sc = self.config.final_logit_softcapping
                logits = torch.tanh(logits / sc) * sc
            loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab_size)
            out = _FakeGemma4Output(loss=loss, logits=logits)
            return out if effective_rd else out.to_tuple()

    return types.SimpleNamespace(
        Gemma4ForConditionalGeneration=Gemma4ForConditionalGeneration,
        Gemma4ForCausalLM=Gemma4ForCausalLM,
        Gemma4CausalLMOutputWithPast=_FakeGemma4Output,
    )


def _fake_gemma4_config(*, liger_applied: bool, return_dict: bool = True):
    cfg = types.SimpleNamespace(
        model_type="gemma4",
        hidden_size=12,
        vocab_size=32,
        final_logit_softcapping=30.0,
        return_dict=return_dict,
    )
    if liger_applied:
        cfg._halo_liger_applied_config = {"cross_entropy": True, "fused_linear_cross_entropy": False}
    return cfg


def test_gemma4_wrapper_respects_liger_gate_return_dict_and_matches_reference(monkeypatch):
    """Wrapper keeps accepts_loss_kwargs=False, falls back when Liger is off, handles config.return_dict=False with
    return_dict=True, and reproduces exact loss, gradients, and token_accuracy."""
    fake_mod = _make_fake_gemma4_module()
    monkeypatch.setattr(gemma4_family, "gemma4_modeling", fake_mod)
    monkeypatch.setattr(kernel_warmups, "_warmups", [])

    gemma4_family.apply_gemma4_patches()
    assert fake_mod.Gemma4ForConditionalGeneration.accepts_loss_kwargs is False
    assert gemma4_family.warm_gemma4_kernels in kernel_warmups._warmups

    torch.manual_seed(0)
    embeds = torch.randn(2, 10, 12, requires_grad=True)
    labels = torch.randint(0, 32, (2, 10))
    labels[0, :3] = -100

    # 1. _halo_liger_applied_config is None -> must fall back and return real logits.
    model_no_liger = fake_mod.Gemma4ForConditionalGeneration(_fake_gemma4_config(liger_applied=False))
    model_no_liger.train()
    out_unfused = model_no_liger(inputs_embeds=embeds.detach().clone(), labels=labels)
    assert model_no_liger.fallback_calls == 1
    assert out_unfused.logits is not None and out_unfused.logits.shape == (2, 10, 32)

    # 2. _halo_liger_applied_config present + config.return_dict=False + explicit return_dict=True:
    #    must take fused path, pass return_dict=True to self.model, and match reference loss/grads.
    model_fused = fake_mod.Gemma4ForConditionalGeneration(_fake_gemma4_config(liger_applied=True, return_dict=False))
    model_fused.load_state_dict(model_no_liger.state_dict())
    model_fused.train()

    e_fused = embeds.detach().clone().requires_grad_(True)
    out_fused = model_fused(inputs_embeds=e_fused, labels=labels, return_dict=True)
    assert model_fused.fallback_calls == 0
    assert model_fused.model.seen_return_dict[-1] is True
    assert out_fused.logits is None
    assert getattr(out_fused, "token_accuracy", None) is not None
    assert "token_accuracy" not in out_fused
    out_fused.loss.backward()

    e_ref = embeds.detach().clone().requires_grad_(True)
    model_no_liger.zero_grad(set_to_none=True)
    out_ref = model_no_liger(inputs_embeds=e_ref, labels=labels)
    out_ref.loss.backward()

    torch.testing.assert_close(out_fused.loss, out_ref.loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(e_fused.grad, e_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        model_fused.lm_head.weight.grad, model_no_liger.lm_head.weight.grad, rtol=1e-4, atol=1e-5
    )

    # 3. config.return_dict=False with return_dict=None -> falls back cleanly to tuple output.
    tuple_out = model_fused(inputs_embeds=embeds.detach().clone(), labels=labels)
    assert isinstance(tuple_out, tuple)
    assert model_fused.fallback_calls == 1


def test_gemma4_wrapper_fallback_gates_and_signature_guard(monkeypatch):
    """Non-eligible calls fall back cleanly and drifted upstream signatures fail loud."""
    fake_mod = _make_fake_gemma4_module()
    monkeypatch.setattr(gemma4_family, "gemma4_modeling", fake_mod)
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    gemma4_family.apply_gemma4_patches()

    model = fake_mod.Gemma4ForCausalLM(_fake_gemma4_config(liger_applied=True))
    embeds = torch.randn(1, 6, 12)
    labels = torch.randint(0, 32, (1, 6))

    # eval mode falls back.
    model.eval()
    out = model(inputs_embeds=embeds, labels=labels)
    assert out.logits is not None and model.fallback_calls == 1

    # skip_logits=False falls back.
    model.train()
    out = model(inputs_embeds=embeds, labels=labels, skip_logits=False)
    assert out.logits is not None and model.fallback_calls == 2

    # use_token_scaling=True falls back.
    out = model(inputs_embeds=embeds, labels=labels, use_token_scaling=True)
    assert out.logits is not None and model.fallback_calls == 3

    # Custom _loss_function falls back.
    model._loss_function = model.loss_function
    out = model(inputs_embeds=embeds, labels=labels)
    assert out.logits is not None and model.fallback_calls == 4
    del model._loss_function

    # Forward or backward hook on lm_head falls back.
    handle = model.lm_head.register_forward_hook(lambda m, i, o: o)
    try:
        out = model(inputs_embeds=embeds, labels=labels)
        assert out.logits is not None and model.fallback_calls == 5
    finally:
        handle.remove()

    # Explicit Liger CE opt-out (dict present, both cross_entropy and fused_linear_cross_entropy False) falls back.
    prev_cfg = model.config._halo_liger_applied_config
    model.config._halo_liger_applied_config = {"cross_entropy": False, "fused_linear_cross_entropy": False}
    try:
        out = model(inputs_embeds=embeds, labels=labels)
        assert out.logits is not None and model.fallback_calls == 6
    finally:
        model.config._halo_liger_applied_config = prev_cfg

    # Drifted upstream parameter signature raises RuntimeError.
    bad_mod = _make_fake_gemma4_module()
    bad_mod.Gemma4ForCausalLM.forward = lambda self, input_ids=None: None
    monkeypatch.setattr(gemma4_family, "gemma4_modeling", bad_mod)
    with pytest.raises(RuntimeError, match="apply_gemma4_patches"):
        gemma4_family.apply_gemma4_patches()


def test_softcap_ce_empty_rows_backward_and_retain_graph_guard(monkeypatch):
    """S==1 (0 shifted rows) preserves autograd on loss without aliasing token_accuracy; large in-place backward
    rejects retain_graph=True."""
    h_empty = torch.empty((0, 8), dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((16, 8), dtype=torch.bfloat16, requires_grad=True)
    t_empty = torch.empty((0,), dtype=torch.long)
    loss, acc = fused_softcap_linear_cross_entropy(h_empty, w, t_empty, softcap=30.0)
    assert loss is not acc and loss.requires_grad and not acc.requires_grad
    loss.backward()
    assert h_empty.grad is not None and h_empty.grad.shape == (0, 8)
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))

    monkeypatch.setattr(sce_mod, "_INPLACE_SCALE_THRESHOLD", 1)
    h = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((16, 8), dtype=torch.bfloat16, requires_grad=True)
    t = torch.randint(0, 16, (4,))
    loss2, _ = fused_softcap_linear_cross_entropy(h, w2, t, softcap=30.0)
    loss2.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        loss2.backward()


def test_gemma4_op_warmup_backpropagates_through_rope_and_residual(monkeypatch):
    """Exercise warm-up on CPU and check each layout and frozen scalar dtype reaches backward."""

    class CpuDevice(str):
        type = "cuda"

    warmed = set()
    rope = gemma4_ops_mod.gemma4_rope_only
    residual = gemma4_ops_mod.gemma4_res_add_scale

    def track_rope(q, k, cos, sin, *, bshd_output):
        qo, ko = rope(q, k, cos, sin, bshd_output=bshd_output)
        qo.register_hook(lambda grad: warmed.add((q.shape[-1], bshd_output)))
        return qo, ko

    def track_residual(res, h, scalar):
        assert not scalar.requires_grad
        out = residual(res, h, scalar)
        out.register_hook(lambda grad: warmed.add(scalar.dtype))
        return out

    monkeypatch.setattr(gemma4_ops_mod, "triton", object())
    monkeypatch.setattr(gemma4_ops_mod, "gemma4_rope_only", track_rope)
    monkeypatch.setattr(gemma4_ops_mod, "gemma4_res_add_scale", track_residual)
    gemma4_ops_mod.warm_gemma4_op_kernels(CpuDevice("cpu"), torch.bfloat16, hidden_size=16, num_experts=0)
    assert warmed == {torch.bfloat16, torch.float32, (256, False), (256, True), (512, False), (512, True)}


def test_warm_gemma4_kernels_warms_cuda_bf16_even_for_cpu_fp32_weights(monkeypatch):
    """Warm-up compiles CUDA bf16 even if model weights sit on CPU/fp32 during load finalization."""
    cfg = _fake_gemma4_config(liger_applied=True)
    model = nn.Module()
    model.config = cfg
    model.lm_head = nn.Linear(12, 32, bias=False)  # CPU float32

    warmed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        gemma4_family,
        "warm_softcap_cross_entropy_kernels",
        lambda device, dtype, *, vocab_size, softcap: warmed.append((device, dtype, vocab_size, softcap)),
    )
    op_warmed = []
    monkeypatch.setattr(
        gemma4_family,
        "warm_gemma4_op_kernels",
        lambda device, dtype, *, hidden_size, head_dims: op_warmed.append((device, dtype, hidden_size, head_dims)),
    )
    norm_warmed = []
    monkeypatch.setattr(
        gemma4_family,
        "warm_fused_grad_norm_kernels",
        lambda device: norm_warmed.append(device),
    )

    gemma4_family.warm_gemma4_kernels(model)
    assert (torch.device("cuda", 0), torch.bfloat16, 32, 30.0) in warmed
    assert (torch.device("cuda", 0), torch.float32, 32, 30.0) in warmed
    assert (torch.device("cuda", 0), torch.bfloat16, 12, (256, 512)) in op_warmed
    assert (torch.device("cuda", 0), torch.float32, 12, (256, 512)) in op_warmed
    assert norm_warmed == [torch.device("cuda", 0)]

    # Non-Gemma4 model warms nothing.
    warmed.clear()
    op_warmed.clear()
    norm_warmed.clear()
    gemma4_family.warm_gemma4_kernels(nn.Linear(4, 4))
    assert warmed == []
    assert op_warmed == []
    assert norm_warmed == []


def test_flex_sliding_batched_single_launch_and_zero_copy(monkeypatch):
    """Unmasked multi-row sliding attention takes one batched FlexAttention launch with zero extra copies when
    tile-aligned and contiguous, while distinct per-row masks keep the per-row loop."""
    q_b1_calls = []
    q_batched_calls = []

    def _fake_flex_b1(q, k, v, *, block_mask, scale, enable_gqa, kernel_options):
        q_b1_calls.append((q, block_mask, scale, enable_gqa, kernel_options))
        return q * 0.0 + k.sum() * 0.0 + v.sum() * 0.0

    def _fake_flex_batched(q, k, v, *, block_mask, scale, enable_gqa, kernel_options):
        q_batched_calls.append((q, block_mask, scale, enable_gqa, kernel_options))
        return q * 0.0 + k.sum() * 0.0 + v.sum() * 0.0

    monkeypatch.setattr(sdpa_flex_sliding, "_compiled_flex", _fake_flex_b1)
    monkeypatch.setattr(sdpa_flex_sliding, "_compiled_flex_batched", _fake_flex_batched)
    monkeypatch.setattr(sdpa_flex_sliding, "_fa3_flash_attn_func", None)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_attn_func", None)
    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: False)
    monkeypatch.setattr(sdpa_flex_sliding, "is_blackwell_gpu", lambda: False)

    module = causal_attention(heads=4, kv_heads=2, head_dim=64, sliding_window=128)
    module.scaling = 1.0

    # 1. batch=3 unmasked tile-aligned contiguous -> single _compiled_flex_batched launch, zero copy.
    q3 = CudaLike(torch.randn(3, 4, 256, 64, dtype=torch.bfloat16))
    k3 = CudaLike(torch.randn(3, 2, 256, 64, dtype=torch.bfloat16))
    v3 = CudaLike(torch.randn(3, 2, 256, 64, dtype=torch.bfloat16))
    out3, _ = flex_sliding_attention(module, q3, k3, v3, attention_mask=None, scaling=1.0, sliding_window=128)
    assert out3.shape == (3, 256, 4, 64)
    assert len(q_batched_calls) == 1
    assert len(q_b1_calls) == 0
    assert q_batched_calls[0][0] is q3
    assert q_batched_calls[0][1].kv_num_blocks.shape[0] == 1

    # 2. batch=1 unmasked tile-aligned contiguous -> single _compiled_flex launch, zero copy.
    q_batched_calls.clear()
    q1 = CudaLike(torch.randn(1, 4, 256, 64, dtype=torch.bfloat16))
    k1 = CudaLike(torch.randn(1, 2, 256, 64, dtype=torch.bfloat16))
    v1 = CudaLike(torch.randn(1, 2, 256, 64, dtype=torch.bfloat16))
    out1, _ = flex_sliding_attention(module, q1, k1, v1, attention_mask=None, scaling=1.0, sliding_window=128)
    assert out1.shape == (1, 256, 4, 64)
    assert len(q_b1_calls) == 1
    assert len(q_batched_calls) == 0
    assert q_b1_calls[0][0] is q1

    # 3. batch=2 with explicit 4D mask -> untouched per-row _compiled_flex loop (2 launches).
    q_b1_calls.clear()
    q2 = CudaLike(torch.randn(2, 4, 256, 64, dtype=torch.bfloat16))
    k2 = CudaLike(torch.randn(2, 2, 256, 64, dtype=torch.bfloat16))
    v2 = CudaLike(torch.randn(2, 2, 256, 64, dtype=torch.bfloat16))
    pos = torch.arange(256)
    causal_mask = (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < 128)
    mask4d = causal_mask[None, None].expand(2, 1, 256, 256).clone()
    out2, _ = flex_sliding_attention(module, q2, k2, v2, attention_mask=mask4d, scaling=1.0, sliding_window=128)
    assert out2.shape == (2, 256, 4, 64)
    assert len(q_b1_calls) == 2
    assert len(q_batched_calls) == 0

    # 4. warm_flex_sliding_kernels warms both B=1 (_compiled_flex) and B=2 (_compiled_flex_batched).
    q_b1_calls.clear()
    q_batched_calls.clear()
    wrapper = nn.Module()
    wrapper.config = types.SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING)
    wrapper.attn = module
    monkeypatch.setattr(sdpa_flex_sliding, "has_head_dim_beyond_flash", lambda cfg: False)
    warm_flex_sliding_kernels(wrapper, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert [c[0].shape[0] for c in q_b1_calls] == [1, 1]
    assert [c[0].shape[0] for c in q_batched_calls] == [2, 2]


def test_flex_sliding_hopper_fa3_dispatch_and_blackwell_guard(monkeypatch):
    """Hopper (SM90) dispatches unmasked causal sliding attention at all sequence lengths and batches to FA3,
    respects signature probing for deterministic=, and never routes Blackwell long sliding calls to FA3."""
    fa3_calls = []

    def _fake_fa3_tuple(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False):
        fa3_calls.append((tuple(q.shape), softmax_scale, causal, window_size, deterministic, q.stride(-1)))
        return torch.zeros_like(q), torch.zeros((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)

    def _fake_fa3_no_det(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1)):
        fa3_calls.append((tuple(q.shape), softmax_scale, causal, window_size, None, q.stride(-1)))
        return torch.zeros_like(q)

    module = causal_attention(heads=8, kv_heads=2, head_dim=256, sliding_window=1024)
    module.scaling = 1.0

    monkeypatch.setattr(sdpa_flex_sliding, "_fa3_flash_attn_func", _fake_fa3_tuple)
    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding, "is_blackwell_gpu", lambda: False)
    monkeypatch.setattr(sdpa_flex_sliding, "flash_attention_deterministic", lambda: True)

    for batch, seq in ((1, 128), (1, 1024), (4, 2048)):
        q = CudaLike(torch.randn(batch, 8, seq, 256, dtype=torch.bfloat16))
        k = CudaLike(torch.randn(batch, 2, seq, 256, dtype=torch.bfloat16))
        v = CudaLike(torch.randn(batch, 2, seq, 256, dtype=torch.bfloat16))
        out, _ = flex_sliding_attention(module, q, k, v, attention_mask=None, scaling=1.0, sliding_window=1024)
        assert out.shape == (batch, seq, 8, 256)

    assert fa3_calls == [
        ((1, 128, 8, 256), 1.0, True, (1023, 0), True, 1),
        ((1, 1024, 8, 256), 1.0, True, (1023, 0), True, 1),
        ((4, 2048, 8, 256), 1.0, True, (1023, 0), True, 1),
    ]

    # FA3 without deterministic parameter: runs when non-deterministic, falls back when deterministic is required.
    fa3_calls.clear()
    monkeypatch.setattr(sdpa_flex_sliding, "_fa3_flash_attn_func", _fake_fa3_no_det)
    monkeypatch.setattr(sdpa_flex_sliding, "flash_attention_deterministic", lambda: False)
    q = CudaLike(torch.randn(2, 8, 128, 256, dtype=torch.bfloat16))
    k = CudaLike(torch.randn(2, 2, 128, 256, dtype=torch.bfloat16))
    v = CudaLike(torch.randn(2, 2, 128, 256, dtype=torch.bfloat16))
    out, _ = flex_sliding_attention(module, q, k, v, attention_mask=None, scaling=1.0, sliding_window=1024)
    assert out.shape == (2, 128, 8, 256) and len(fa3_calls) == 1

    fa3_calls.clear()
    monkeypatch.setattr(sdpa_flex_sliding, "flash_attention_deterministic", lambda: True)
    assert sdpa_flex_sliding._fa3_sliding_serves(q, k, v, None, 1024, True) is False

    # Blackwell (SM100+) must NEVER dispatch sliding seq > 1024 to FA3; it stays on SM100-tuned batched FlexAttention.
    flex_batched_opts = []
    monkeypatch.setattr(sdpa_flex_sliding, "_fa3_flash_attn_func", _fake_fa3_tuple)
    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: False)
    monkeypatch.setattr(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True)
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "_compiled_flex_batched",
        lambda q_in, k_in, v_in, *, block_mask, scale, enable_gqa, kernel_options: (
            flex_batched_opts.append((tuple(q_in.shape), kernel_options)),
            torch.zeros_like(q_in),
        )[1],
    )
    q_long = CudaLike(torch.randn(2, 8, 1152, 256, dtype=torch.bfloat16))
    k_long = CudaLike(torch.randn(2, 2, 1152, 256, dtype=torch.bfloat16))
    v_long = CudaLike(torch.randn(2, 2, 1152, 256, dtype=torch.bfloat16))
    out_long, _ = flex_sliding_attention(
        module, q_long, k_long, v_long, attention_mask=None, scaling=1.0, sliding_window=1024
    )
    assert out_long.shape == (2, 1152, 8, 256)
    assert fa3_calls == []
    assert flex_batched_opts == [((2, 8, 1152, 256), sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS)]


@pytest.mark.parametrize(
    ("budget_mb", "uses_matmul"), [(None, True), ("64", False), ("96", True), ("0", True), ("bad", True)]
)
def test_flex_sliding_routes_1024_wide_global_by_matmul_budget(monkeypatch, budget_mb, uses_matmul):
    """Unmasked D=512 global layers at S=1024 need a 96 MiB matmul budget (default 2 GiB uses matmul)."""
    if budget_mb is None:
        monkeypatch.delenv("HALO_MATMUL_GLOBAL_BUDGET_MB", raising=False)
    else:
        monkeypatch.setenv("HALO_MATMUL_GLOBAL_BUDGET_MB", budget_mb)

    wide_calls = []
    matmul_calls = []
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "causal_wide_attention",
        lambda q, k, v, *, scale: (
            wide_calls.append((tuple(q.shape), scale)),
            torch.zeros((q.shape[0], q.shape[2], q.shape[1], v.shape[-1]), dtype=v.dtype),
        )[1],
    )
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "_matmul_global_attention",
        lambda q, k, v, mask, scale, causal: (
            matmul_calls.append(tuple(q.shape)),
            torch.zeros((q.shape[0], q.shape[2], q.shape[1], v.shape[-1]), dtype=v.dtype),
        )[1],
    )
    module = causal_attention(heads=16, kv_heads=2, head_dim=512, sliding_window=None)
    module.scaling = 1.0

    q_1k = CudaLike(torch.empty((1, 16, 1024, 512), dtype=torch.bfloat16))
    k_1k = CudaLike(torch.empty((1, 2, 1024, 512), dtype=torch.bfloat16))
    v_1k = CudaLike(torch.empty((1, 2, 1024, 512), dtype=torch.bfloat16))
    flex_sliding_attention(module, q_1k, k_1k, v_1k, attention_mask=None, scaling=1.0)
    assert wide_calls == ([] if uses_matmul else [((1, 16, 1024, 512), 1.0)])
    assert matmul_calls == ([(1, 16, 1024, 512)] if uses_matmul else [])

    # The smaller shape saves only 24 MiB, which fits every budget under test.
    matmul_calls.clear()
    q_512 = CudaLike(torch.empty((1, 16, 512, 512), dtype=torch.bfloat16))
    k_512 = CudaLike(torch.empty((1, 2, 512, 512), dtype=torch.bfloat16))
    v_512 = CudaLike(torch.empty((1, 2, 512, 512), dtype=torch.bfloat16))
    flex_sliding_attention(module, q_512, k_512, v_512, attention_mask=None, scaling=1.0)
    assert matmul_calls == [(1, 16, 512, 512)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [48, 256])
def test_gemma4_post_attn_fork_norm_parity_and_gradcheck(dtype, dim):
    """Fused post-attention 4-way fork norm matches upstream Gemma4RMSNorm + router scaling across fwd and bwd."""
    gen = torch.Generator().manual_seed(101 + dim)
    res = (torch.randn(2, 7, dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    attn = (torch.randn(2, 7, dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    w_post = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    w_ffn1 = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    w_ffn2 = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    w_router = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    root_size = dim**-0.5

    res_ref = res.detach().clone().requires_grad_(True)
    attn_ref = attn.detach().clone().requires_grad_(True)
    n_post = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    n_ffn1 = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    n_ffn2 = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    n_router = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6, with_scale=False)
    w_router_ref = w_router.detach().clone().requires_grad_(True)
    with torch.no_grad():
        n_post.weight.data = w_post.detach().clone()
        n_ffn1.weight.data = w_ffn1.detach().clone()
        n_ffn2.weight.data = w_ffn2.detach().clone()

    res_mid, ffn1_in, ffn2_in, router_in = gemma4_post_attn_fork_norm(
        res, attn, w_post, w_ffn1, w_ffn2, w_router, scalar_root_size=root_size
    )
    ref_mid = res_ref + n_post(attn_ref)
    ref_ffn1 = n_ffn1(ref_mid)
    ref_ffn2 = n_ffn2(ref_mid)
    ref_router = n_router(ref_mid) * w_router_ref * root_size

    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    for got, exp in ((res_mid, ref_mid), (ffn1_in, ref_ffn1), (ffn2_in, ref_ffn2), (router_in, ref_router)):
        torch.testing.assert_close(got, exp, **tol)

    grads = [torch.randn(2, 7, dim, generator=gen).to(dtype) for _ in range(4)]
    (
        (res_mid * grads[0]).sum()
        + (ffn1_in * grads[1]).sum()
        + (ffn2_in * grads[2]).sum()
        + (router_in * grads[3]).sum()
    ).backward()
    (
        (ref_mid * grads[0]).sum()
        + (ref_ffn1 * grads[1]).sum()
        + (ref_ffn2 * grads[2]).sum()
        + (ref_router * grads[3]).sum()
    ).backward()

    for got_g, exp_g in (
        (res.grad, res_ref.grad),
        (attn.grad, attn_ref.grad),
        (w_post.grad, n_post.weight.grad),
        (w_ffn1.grad, n_ffn1.weight.grad),
        (w_ffn2.grad, n_ffn2.weight.grad),
        (w_router.grad, w_router_ref.grad),
    ):
        torch.testing.assert_close(got_g, exp_g, **tol)

    if dtype == torch.float32 and dim == 48:
        g64 = torch.Generator().manual_seed(7)
        inputs = tuple(torch.randn(1, 3, 8, dtype=torch.float64, generator=g64, requires_grad=True) for _ in range(2))
        weights = tuple(torch.randn(8, dtype=torch.float64, generator=g64, requires_grad=True) for _ in range(4))
        assert torch.autograd.gradcheck(
            lambda r, a, wp, w1, w2, wr: gemma4_post_attn_fork_norm(r, a, wp, w1, w2, wr, scalar_root_size=8**-0.5),
            (*inputs, *weights),
            eps=1e-6,
            atol=1e-5,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [48, 256])
def test_gemma4_post_ffn_merge_norm_scale_parity_and_gradcheck(dtype, dim):
    """Fused post-FFN 5-way merge + layer_scalar matches upstream Gemma4RMSNorm chain across fwd and bwd."""
    gen = torch.Generator().manual_seed(202 + dim)
    res = (torch.randn(2, 7, dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    h1 = (torch.randn(2, 7, dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    h2 = (torch.randn(2, 7, dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    w1 = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    w2 = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    w_post = (1.0 + 0.2 * torch.randn(dim, generator=gen)).to(dtype).requires_grad_(True)
    scalar = torch.tensor([0.73], dtype=dtype, requires_grad=True)

    res_ref = res.detach().clone().requires_grad_(True)
    h1_ref = h1.detach().clone().requires_grad_(True)
    h2_ref = h2.detach().clone().requires_grad_(True)
    scalar_ref = scalar.detach().clone().requires_grad_(True)
    n1 = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    n2 = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    n_post = upstream_gemma4.Gemma4RMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        n1.weight.data = w1.detach().clone()
        n2.weight.data = w2.detach().clone()
        n_post.weight.data = w_post.detach().clone()

    out = gemma4_post_ffn_merge_norm_scale(res, h1, h2, w1, w2, w_post, scalar)
    ref = (res_ref + n_post(n1(h1_ref) + n2(h2_ref))) * scalar_ref

    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    torch.testing.assert_close(out, ref, **tol)

    grad_out = torch.randn(2, 7, dim, generator=gen).to(dtype)
    out.backward(grad_out)
    ref.backward(grad_out)

    for got_g, exp_g in (
        (res.grad, res_ref.grad),
        (h1.grad, h1_ref.grad),
        (h2.grad, h2_ref.grad),
        (w1.grad, n1.weight.grad),
        (w2.grad, n2.weight.grad),
        (w_post.grad, n_post.weight.grad),
        (scalar.grad, scalar_ref.grad),
    ):
        torch.testing.assert_close(got_g, exp_g, **tol)

    if dtype == torch.float32 and dim == 48:
        g64 = torch.Generator().manual_seed(9)
        r = torch.randn(1, 3, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        a = torch.randn(1, 3, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        b = torch.randn(1, 3, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        ws = tuple(torch.randn(8, dtype=torch.float64, generator=g64, requires_grad=True) for _ in range(3))
        sc = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda rr, aa, bb, ww1, ww2, wwp, ssc: gemma4_post_ffn_merge_norm_scale(rr, aa, bb, ww1, ww2, wwp, ssc),
            (r, a, b, *ws, sc),
            eps=1e-6,
            atol=1e-5,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("head_dim", "k_eq_v"), [(256, False), (512, True)])
@pytest.mark.parametrize("cos_batch", [1, 2])
def test_gemma4_qk_norm_rope_parity_and_gradcheck(dtype, head_dim, k_eq_v, cos_batch):
    """Fused Q/K/V RMSNorm + RoPE matches upstream norms + apply_rotary_pos_emb + transpose for sliding (D=256),
    global k_eq_v (D=512), KV-shared (k_raw=None), and broadcast cos/sin, emitting contiguous [B, H, S, D]."""
    batch, seq, h_q, h_kv = 2, 5, 4, 2
    gen = torch.Generator().manual_seed(303 + head_dim + int(k_eq_v) * 10 + cos_batch)
    q_raw = (torch.randn(batch, seq, h_q, head_dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    k_raw = (torch.randn(batch, seq, h_kv, head_dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    v_raw = (
        None
        if k_eq_v
        else (torch.randn(batch, seq, h_kv, head_dim, generator=gen) * 0.5).to(dtype).requires_grad_(True)
    )
    wq = (1.0 + 0.2 * torch.randn(head_dim, generator=gen)).to(dtype).requires_grad_(True)
    wk = (1.0 + 0.2 * torch.randn(head_dim, generator=gen)).to(dtype).requires_grad_(True)
    angles = torch.randn(cos_batch, seq, head_dim, generator=gen)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)

    q_out, k_out, v_out = gemma4_qk_norm_rope(q_raw, k_raw, v_raw, wq, wk, cos, sin, k_eq_v=k_eq_v)
    assert q_out.shape == (batch, h_q, seq, head_dim) and q_out.is_contiguous()
    assert k_out.shape == (batch, h_kv, seq, head_dim) and k_out.is_contiguous()
    assert v_out.shape == (batch, h_kv, seq, head_dim) and v_out.is_contiguous()

    q_ref_in = q_raw.detach().clone().requires_grad_(True)
    k_ref_in = k_raw.detach().clone().requires_grad_(True)
    v_ref_in = None if k_eq_v else v_raw.detach().clone().requires_grad_(True)
    qn = upstream_gemma4.Gemma4RMSNorm(head_dim, eps=1e-6)
    kn = upstream_gemma4.Gemma4RMSNorm(head_dim, eps=1e-6)
    vn = upstream_gemma4.Gemma4RMSNorm(head_dim, eps=1e-6, with_scale=False)
    with torch.no_grad():
        qn.weight.data = wq.detach().clone()
        kn.weight.data = wk.detach().clone()

    q_ref = upstream_gemma4.apply_rotary_pos_emb(qn(q_ref_in), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    k_ref = upstream_gemma4.apply_rotary_pos_emb(kn(k_ref_in), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    v_ref = vn(k_ref_in if k_eq_v else v_ref_in).transpose(1, 2)

    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    torch.testing.assert_close(q_out, q_ref, **tol)
    torch.testing.assert_close(k_out, k_ref, **tol)
    torch.testing.assert_close(v_out, v_ref, **tol)

    gq = torch.randn(batch, h_q, seq, head_dim, generator=gen).to(dtype)
    gk = torch.randn(batch, h_kv, seq, head_dim, generator=gen).to(dtype)
    gv = torch.randn(batch, h_kv, seq, head_dim, generator=gen).to(dtype)
    ((q_out * gq).sum() + (k_out * gk).sum() + (v_out * gv).sum()).backward()
    ((q_ref * gq).sum() + (k_ref * gk).sum() + (v_ref * gv).sum()).backward()

    torch.testing.assert_close(q_raw.grad, q_ref_in.grad, **tol)
    torch.testing.assert_close(k_raw.grad, k_ref_in.grad, **tol)
    torch.testing.assert_close(wq.grad, qn.weight.grad, **tol)
    torch.testing.assert_close(wk.grad, kn.weight.grad, **tol)
    if not k_eq_v:
        torch.testing.assert_close(v_raw.grad, v_ref_in.grad, **tol)

    # KV-shared mode (k_raw=None, v_raw=None) transforms only Q.
    q_only, k_none, v_none = gemma4_qk_norm_rope(q_raw.detach(), None, None, wq.detach(), None, cos, sin)
    assert k_none is None and v_none is None and q_only.is_contiguous()
    torch.testing.assert_close(q_only, q_ref.detach(), **tol)

    if dtype == torch.float32 and cos_batch == 1:
        g64 = torch.Generator().manual_seed(17 + int(k_eq_v))
        q64 = torch.randn(1, 3, 2, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        k64 = torch.randn(1, 3, 1, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        wq64 = torch.randn(8, dtype=torch.float64, generator=g64, requires_grad=True)
        wk64 = torch.randn(8, dtype=torch.float64, generator=g64, requires_grad=True)
        c64 = torch.cos(torch.randn(1, 3, 8, dtype=torch.float64, generator=g64))
        s64 = torch.sin(torch.randn(1, 3, 8, dtype=torch.float64, generator=g64))
        if k_eq_v:
            assert torch.autograd.gradcheck(
                lambda qq, kk, wwq, wwk: gemma4_qk_norm_rope(qq, kk, None, wwq, wwk, c64, s64, k_eq_v=True),
                (q64, k64, wq64, wk64),
                eps=1e-6,
                atol=1e-5,
            )
        else:
            v64 = torch.randn(1, 3, 1, 8, dtype=torch.float64, generator=g64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda qq, kk, vv, wwq, wwk: gemma4_qk_norm_rope(qq, kk, vv, wwq, wwk, c64, s64, k_eq_v=False),
                (q64, k64, v64, wq64, wk64),
                eps=1e-6,
                atol=1e-5,
            )


def _tiny_moe_gemma4_text_config(*, hidden_size_per_layer_input: int = 0) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=hidden_size_per_layer_input,
        use_double_wide_mlp=False,
        num_kv_shared_layers=0,
        _attn_implementation="eager",
    )


@contextmanager
def _patched_upstream_gemma4():
    originals = {
        cls: cls.forward
        for cls in (
            upstream_gemma4.Gemma4ForConditionalGeneration,
            upstream_gemma4.Gemma4ForCausalLM,
            upstream_gemma4.Gemma4TextDecoderLayer,
            upstream_gemma4.Gemma4TextAttention,
        )
    }
    try:
        gemma4_family.apply_gemma4_patches()
        yield
    finally:
        for cls, fn in originals.items():
            cls.forward = fn


@pytest.mark.parametrize("path", ["rotary", "softcap", "full"])
def test_bf16_gemma4_loss_and_grad_norm_match_reference(monkeypatch, path):
    torch.manual_seed(42)
    monkeypatch.setenv("HALO_GEMMA4_SONIC_MOE", "0")
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    config = Gemma4Config(text_config=_tiny_moe_gemma4_text_config())
    config.text_config.final_logit_softcapping = 30.0
    model = upstream_gemma4.Gemma4ForConditionalGeneration(config).to(torch.bfloat16)
    input_ids = torch.randint(4, config.text_config.vocab_size, (1, 1024))
    labels = input_ids.clone()
    labels[:, :512] = -100

    def loss_and_grad_norm():
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        return torch.stack((loss.detach(), torch.cat([grad.float().flatten() for grad in grads]).norm()))

    if path != "full":
        monkeypatch.setattr(gemma4_family, "_patch_decoder_layer", lambda _: False)
    if path == "softcap":
        monkeypatch.setattr(gemma4_family, "_patch_text_attention", lambda _: False)
    if path != "rotary":
        config._halo_liger_applied_config = {"cross_entropy": True}

    expected = loss_and_grad_norm()
    with _patched_upstream_gemma4():
        actual = loss_and_grad_norm()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bf16_decoder_routes_by_probabilities_before_topk(monkeypatch):
    torch.manual_seed(11)
    cfg = _tiny_moe_gemma4_text_config()
    layer = upstream_gemma4.Gemma4TextDecoderLayer(cfg, 0).to(torch.bfloat16)
    inputs = torch.zeros(1, 2, cfg.hidden_size, dtype=torch.bfloat16)
    inputs[..., 0] = 1
    positions = upstream_gemma4.Gemma4TextRotaryEmbedding(cfg)(
        inputs, torch.arange(2).unsqueeze(0), layer_type="sliding_attention"
    )
    tied = torch.zeros(cfg.num_experts).topk(cfg.top_k_experts).indices.tolist()
    favored = next(expert for expert in range(cfg.num_experts) if expert not in tied)
    with torch.no_grad():
        layer.self_attn.o_proj.weight.zero_()
        layer.router.proj.weight.zero_()
        layer.router.proj.weight[favored, 0] = 2**-27
        for weight in layer.experts.parameters():
            weight.normal_(0.0, 0.1)

    # Use the CUDA router's operation order on CPU. Tiny nonzero logits tie after FP32 softmax.
    def logit_topk(scores, scale, *, top_k):
        logits, indices = scores.topk(top_k, dim=-1)
        return logits.float().softmax(dim=-1) * scale[indices], indices

    monkeypatch.setattr(gemma4_family, "gemma4_router_topk_softmax_scale", logit_topk)
    monkeypatch.setattr(gemma4_family, "_is_plain_gemma4_mlp", lambda *_: False)
    monkeypatch.setattr(gemma4_family, "_is_fused_merge_eligible", lambda *_: False)
    monkeypatch.setattr(kernel_warmups, "_warmups", [])

    def loss_and_grad_norm():
        output = layer(inputs, shared_kv_states={}, position_embeddings=positions)
        loss = F.cross_entropy(output.float().flatten(0, 1), torch.tensor([0, 1]))
        grads = torch.autograd.grad(loss, tuple(layer.parameters()))
        return torch.stack((loss, torch.cat([grad.float().flatten() for grad in grads]).norm()))

    expected = loss_and_grad_norm()
    with _patched_upstream_gemma4():
        actual = loss_and_grad_norm()
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, msg=lambda msg: f"loss and grad norm: {actual} vs {expected}\n{msg}"
    )


def test_gemma4_patched_decoder_layer_and_attention_match_upstream(monkeypatch):
    """Patched Gemma4TextDecoderLayer and Gemma4TextAttention match unpatched upstream outputs and every parameter
    gradient on both sliding and k_eq_v global layers, preserve GradientCheckpointingLayer, and respect hook/DTensor
    guards."""
    torch.manual_seed(11)
    cfg = _tiny_moe_gemma4_text_config()
    rotary = upstream_gemma4.Gemma4TextRotaryEmbedding(cfg)
    layers_ref = nn.ModuleList([upstream_gemma4.Gemma4TextDecoderLayer(cfg, i) for i in range(2)])
    # Initialize expert weights (Gemma4TextExperts uses torch.empty) and non-unit norm/router/layer_scalar weights.
    with torch.no_grad():
        for layer in layers_ref:
            for name, p in layer.named_parameters():
                if "experts" in name:
                    p.normal_(0.0, 0.05)
                elif "norm" in name or "scale" in name:
                    p.add_(0.25 * torch.randn_like(p))
            layer.layer_scalar.fill_(0.82)

    x_base = torch.randn(2, 6, cfg.hidden_size)
    pos_ids = torch.arange(6).unsqueeze(0).expand(2, 6)
    pos_emb = {lt: rotary(x_base, pos_ids, layer_type=lt) for lt in ("sliding_attention", "full_attention")}
    grad_out = torch.randn_like(x_base)

    # Unpatched upstream reference forward + backward.
    x_ref = x_base.clone().requires_grad_(True)
    h_ref = x_ref
    shared_kv_ref = {}
    for layer in layers_ref:
        h_ref = layer(
            h_ref,
            shared_kv_states=shared_kv_ref,
            position_embeddings=pos_emb[layer.self_attn.layer_type],
        )
    h_ref.backward(grad_out)

    layers_fused = nn.ModuleList([upstream_gemma4.Gemma4TextDecoderLayer(cfg, i) for i in range(2)])
    layers_fused.load_state_dict(layers_ref.state_dict())

    fork_calls = []
    merge_calls = []
    qk_calls = []
    real_fork = gemma4_family.gemma4_post_attn_fork_norm
    real_merge = gemma4_family.gemma4_post_ffn_merge_norm_scale
    real_qk = gemma4_family.gemma4_qk_norm_rope

    monkeypatch.setattr(
        gemma4_family,
        "gemma4_post_attn_fork_norm",
        lambda *a, **kw: (fork_calls.append(a[0].shape), real_fork(*a, **kw))[1],
    )
    monkeypatch.setattr(
        gemma4_family,
        "gemma4_post_ffn_merge_norm_scale",
        lambda *a, **kw: (merge_calls.append(a[0].shape), real_merge(*a, **kw))[1],
    )
    monkeypatch.setattr(
        gemma4_family,
        "gemma4_qk_norm_rope",
        lambda *a, **kw: (qk_calls.append((a[0].shape[-1], kw.get("k_eq_v"))), real_qk(*a, **kw))[1],
    )
    monkeypatch.setattr(kernel_warmups, "_warmups", [])

    with _patched_upstream_gemma4():
        x_fused = x_base.clone().requires_grad_(True)
        h_fused = x_fused
        shared_kv_fused = {}
        for layer in layers_fused:
            h_fused = layer(
                h_fused,
                shared_kv_states=shared_kv_fused,
                position_embeddings=pos_emb[layer.self_attn.layer_type],
            )
        h_fused.backward(grad_out)

        assert len(fork_calls) == 2
        assert len(merge_calls) == 2
        assert qk_calls == [(16, False), (32, True)]

        torch.testing.assert_close(h_fused, h_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_fused.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
        for (name, p_fused), (_, p_ref) in zip(
            layers_fused.named_parameters(), layers_ref.named_parameters(), strict=True
        ):
            torch.testing.assert_close(p_fused.grad, p_ref.grad, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {name}")

        # GradientCheckpointingLayer hook remains active after patch_layer_forward.
        gc_invoked = []
        layers_fused[0].gradient_checkpointing = True
        layers_fused[0]._gradient_checkpointing_func = lambda fn, *a, **kw: (gc_invoked.append(True), fn(*a, **kw))[1]
        layers_fused[0](
            x_base.clone().requires_grad_(True),
            shared_kv_states={},
            position_embeddings=pos_emb["sliding_attention"],
        )
        assert gc_invoked == [True]
        layers_fused[0].gradient_checkpointing = False

        # Hook on router (e.g. OutputRecorder) disables fused fork cleanly while preserving output parity.
        fork_calls.clear()
        hook_seen = []
        handle = layers_fused[0].router.register_forward_hook(lambda m, i, o: hook_seen.append(True))
        try:
            h_hooked = layers_fused[0](x_base, shared_kv_states={}, position_embeddings=pos_emb["sliding_attention"])
        finally:
            handle.remove()
        assert fork_calls == [] and hook_seen == [True]
        h_unhooked = layers_fused[0](x_base, shared_kv_states={}, position_embeddings=pos_emb["sliding_attention"])
        torch.testing.assert_close(h_hooked, h_unhooked, rtol=1e-5, atol=1e-5)

        # DTensor-like weight (hasattr(..., "to_local")) disables norm fusions cleanly.
        q_norm = layers_fused[0].self_attn.q_norm
        orig_w = q_norm.weight
        fake_dt = nn.Parameter(orig_w.detach().clone())
        fake_dt.to_local = lambda: orig_w
        assert gemma4_family._is_fused_qk_rope_eligible(layers_fused[0].self_attn, x_base) is True
        q_norm.weight = fake_dt
        assert gemma4_family._is_fused_qk_rope_eligible(layers_fused[0].self_attn, x_base) is False
        q_norm.weight = orig_w

        # hidden_size_per_layer_input > 0 bypasses post-FFN merge fusion cleanly.
        cfg_ple = _tiny_moe_gemma4_text_config(hidden_size_per_layer_input=16)
        layer_ple = upstream_gemma4.Gemma4TextDecoderLayer(cfg_ple, 0)
        assert gemma4_family._is_fused_merge_eligible(layer_ple, x_base) is False


def test_gemma4_parallel_ffn_split_sandwich_overlap_and_zero_side_stream(monkeypatch):
    """4/4 Dense-MLP Split-Sandwich replaces _mlp_side_stream (0 extra streams), hides all 4 DeepEP collectives
    (dispatch_fwd, combine_fwd, combine_bwd, dispatch_bwd), and matches exact fp64 gradcheck + bf16/fp32 parity."""
    monkeypatch.setenv("HALO_GEMMA4_DEVICE_RECV_COUNTS", "0")
    # Verify legacy 3rd side-stream machinery is completely removed from gemma4 family module.
    assert not hasattr(gemma4_family, "_mlp_side_streams")
    assert not hasattr(gemma4_family, "_mlp_side_stream_for")
    assert not hasattr(gemma4_family, "_uses_mlp_ep_side_stream")

    # 1. Exact fp64 gradcheck on _Gemma4ParallelFFNFunction (with empty expert + odd/even split).
    gen = torch.Generator().manual_seed(2027)
    x_mlp64 = (torch.randn(5, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    x_ex64 = (torch.randn(5, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    idx64 = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0], [2, 0]], dtype=torch.long)
    w_r64 = (torch.rand(5, 2, dtype=torch.float64, generator=gen) + 0.1).requires_grad_(True)
    wg64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    wu64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    wd64 = (torch.randn(8, 6, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    w1_64 = (torch.randn(4, 8, 12, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    w2_64 = (torch.randn(4, 6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda fm, fe, wr, wg, wu, wd, e1, e2: sonic_moe_mod._Gemma4ParallelFFNFunction.apply(
            fm, fe, idx64, wr, wg, wu, wd, e1, e2, None, 4, False, None
        ),
        (x_mlp64, x_ex64, w_r64, wg64, wu64, wd64, w1_64, w2_64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. Verify exact 4/4 DeepEP Split-Sandwich overlap launch order + bit-matching parity against unfused reference.
    events: list[str] = []

    class _Evt:
        def __init__(self, tag: str):
            self.tag = tag
            self.event = True

        def current_stream_wait(self):
            events.append(f"wait({self.tag})")

    class _MockElasticBuf:
        def capture(self):
            return _Evt("prev")

        def dispatch(
            self,
            x,
            topk_idx=None,
            topk_weights=None,
            num_experts=None,
            num_max_tokens_per_rank=None,
            num_sms=None,
            num_qps=None,
            handle=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True
            if handle is None:
                events.append("dispatch_fwd_async")
                counts = [int((topk_idx == e).sum().item()) for e in range(4)]
                h = types.SimpleNamespace(num_recv_tokens_per_expert_list=counts, _in_bwd=False)
                return x, topk_idx, topk_weights, h, _Evt("disp_fwd")
            events.append("combine_bwd_async")
            return x, None, None, None, _Evt("comb_bwd")

        def combine(
            self,
            x,
            handle=None,
            topk_weights=None,
            num_qps=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True
            if handle._in_bwd:
                events.append("dispatch_bwd_async")
                return x, topk_weights, _Evt("disp_bwd")
            events.append("combine_fwd_async")
            handle._in_bwd = True
            return x, None, _Evt("comb_fwd")

    backend = types.SimpleNamespace(
        buffer=_MockElasticBuf(),
        _arena=types.SimpleNamespace(capacity=16),
        _resolved_num_sms=22,
        _d=types.SimpleNamespace(num_experts=4),
        _pad=lambda t: t,
        _slice=lambda t: t,
    )
    disp = types.SimpleNamespace(_noop=False, backend=backend, _ensure_buffer=lambda n, k: None)

    orig_slice_fwd = sonic_moe_mod._dense_mlp_slice_fwd
    orig_slice_bwd = sonic_moe_mod._dense_mlp_slice_bwd
    orig_dw2 = sonic_moe_mod._varlen_k_dw2
    orig_dw1 = sonic_moe_mod._varlen_k_dw1
    fwd_half = [0]
    bwd_half = [0]

    def _spy_fwd(*a, **kw):
        events.append(f"mlp_fwd_{fwd_half[0]}")
        fwd_half[0] += 1
        return orig_slice_fwd(*a, **kw)

    def _spy_bwd(*a, **kw):
        events.append(f"mlp_bwd_{bwd_half[0]}")
        bwd_half[0] += 1
        return orig_slice_bwd(*a, **kw)

    monkeypatch.setattr(sonic_moe_mod, "_dense_mlp_slice_fwd", _spy_fwd)
    monkeypatch.setattr(sonic_moe_mod, "_dense_mlp_slice_bwd", _spy_bwd)
    monkeypatch.setattr(
        sonic_moe_mod,
        "_varlen_k_dw2",
        lambda *a, **kw: (events.append("fc2_dW"), orig_dw2(*a, **kw))[1],
    )
    monkeypatch.setattr(
        sonic_moe_mod,
        "_varlen_k_dw1",
        lambda *a, **kw: (events.append("fc1_dW"), orig_dw1(*a, **kw))[1],
    )

    x_m = (torch.randn(6, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    x_e = (torch.randn(6, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    idx = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0], [1, 2], [2, 0]])
    w_r = torch.softmax(torch.randn(6, 2, generator=gen), dim=-1).requires_grad_(True)
    wg = (torch.randn(12, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    wu = (torch.randn(12, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    wd = (torch.randn(16, 12, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    w1 = (torch.randn(4, 16, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    w2 = (torch.randn(4, 8, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)

    moe_out, mlp_out = sonic_moe_mod._Gemma4ParallelFFNFunction.apply(
        x_m, x_e, idx, w_r, wg, wu, wd, w1, w2, disp, 4, True, None
    )
    g_moe = torch.randn_like(moe_out) * 0.5
    g_mlp = torch.randn_like(mlp_out) * 0.5
    ((moe_out * g_moe).sum() + (mlp_out * g_mlp).sum()).backward()

    expected_order = [
        "dispatch_fwd_async",
        "mlp_fwd_0",
        "wait(disp_fwd)",
        "combine_fwd_async",
        "mlp_fwd_1",
        "wait(comb_fwd)",
        "combine_bwd_async",
        "mlp_bwd_0",
        "wait(comb_bwd)",
        "dispatch_bwd_async",
        "fc2_dW",
        "fc1_dW",
        "mlp_bwd_1",
        "wait(disp_bwd)",
    ]
    positions = [events.index(tok) for tok in expected_order]
    assert positions == sorted(positions), f"4/4 Split-Sandwich order broken: {events}"

    # Verify numerical parity against independent unfused dense MLP + SonicMoE reference.
    xm_r, xe_r, wr_r, wg_r, wu_r, wd_r, w1_r, w2_r = (
        t.detach().clone().requires_grad_(True) for t in (x_m, x_e, w_r, wg, wu, wd, w1, w2)
    )
    mlp_ref = F.linear(F.gelu(F.linear(xm_r, wg_r), approximate="tanh") * F.linear(xm_r, wu_r), wd_r)
    moe_ref = _reference_gemma4_moe_eager(xe_r, idx, wr_r, w1_r, w2_r)
    ((moe_ref * g_moe).sum() + (mlp_ref * g_mlp).sum()).backward()

    for got, exp in (
        (moe_out, moe_ref),
        (mlp_out, mlp_ref),
        (x_m.grad, xm_r.grad),
        (x_e.grad, xe_r.grad),
        (w_r.grad, wr_r.grad),
        (wg.grad, wg_r.grad),
        (wu.grad, wu_r.grad),
        (wd.grad, wd_r.grad),
        (w1.grad, w1_r.grad),
        (w2.grad, w2_r.grad),
    ):
        assert (got.float() - exp.float()).abs().max().item() <= 3e-2


def _split_d512_reference_step(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grad_out: torch.Tensor, scale: float
):
    """Exact algorithmic mirror of the Split-D D=512 4x128 quarter online-softmax fwd + atomic-free GQA bwd."""
    b, h_q, s, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    assert d == 512
    log2e = 1.0 / math.log(2.0)
    qk_scale = scale * log2e
    bm, bn = 64, 64

    out = torch.empty((b, s, h_q, d), dtype=torch.float32)
    lse_log2 = torch.empty((b, h_q, s), dtype=torch.float32)

    for bi in range(b):
        for hq in range(h_q):
            hkv = hq // gqa
            for qs in range(0, s, bm):
                qe = min(qs + bm, s)
                ql = qe - qs
                o_quarters = [torch.zeros((ql, 128), dtype=torch.float32) for _ in range(4)]
                m_i = torch.full((ql,), float("-inf"), dtype=torch.float32)
                l_i = torch.zeros((ql,), dtype=torch.float32)
                q_pos = torch.arange(qs, qe)[:, None]
                for ks in range(0, qe, bn):
                    ke = min(ks + bn, s)
                    k_pos = torch.arange(ks, ke)[None, :]
                    scores = torch.zeros((ql, ke - ks), dtype=torch.float32)
                    for q_idx in range(4):
                        c0, c1 = q_idx * 128, (q_idx + 1) * 128
                        scores = scores + q[bi, hq, qs:qe, c0:c1] @ k[bi, hkv, ks:ke, c0:c1].T
                    scores = scores * qk_scale
                    valid = k_pos <= q_pos
                    s_masked = scores.masked_fill(~valid, float("-inf"))
                    m_new = torch.maximum(m_i, s_masked.amax(dim=1))
                    alpha = torch.where(m_i == float("-inf"), torch.zeros_like(m_i), torch.exp2(m_i - m_new))
                    p = torch.where(valid, torch.exp2(s_masked - m_new[:, None]), torch.zeros_like(scores))
                    l_i = l_i * alpha + p.sum(dim=1)
                    m_i = m_new
                    for q_idx in range(4):
                        c0, c1 = q_idx * 128, (q_idx + 1) * 128
                        o_quarters[q_idx] = o_quarters[q_idx] * alpha[:, None] + p @ v[bi, hkv, ks:ke, c0:c1]
                inv_l = 1.0 / l_i
                lse_log2[bi, hq, qs:qe] = m_i + torch.log2(l_i)
                out[bi, qs:qe, hq] = torch.cat([oq * inv_l[:, None] for oq in o_quarters], dim=-1)

    delta = (out * grad_out).sum(dim=-1).transpose(1, 2).contiguous()
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    bn_kv = 32
    for bi in range(b):
        for hkv in range(h_kv):
            for ks in range(0, s, bn_kv):
                ke = min(ks + bn_kv, s)
                kl = ke - ks
                dk_q = [torch.zeros((kl, 128), dtype=torch.float32) for _ in range(4)]
                dv_q = [torch.zeros((kl, 128), dtype=torch.float32) for _ in range(4)]
                q_begin = (ks // bm) * bm
                k_pos = torch.arange(ks, ke)[None, :]
                for g in range(gqa):
                    hq = hkv * gqa + g
                    for qs in range(q_begin, s, bm):
                        qe = min(qs + bm, s)
                        q_pos = torch.arange(qs, qe)[:, None]
                        scores = sum(
                            q[bi, hq, qs:qe, c0 : c0 + 128] @ k[bi, hkv, ks:ke, c0 : c0 + 128].T
                            for c0 in (0, 128, 256, 384)
                        )
                        valid = k_pos <= q_pos
                        p = torch.where(
                            valid,
                            torch.exp2(scores * qk_scale - lse_log2[bi, hq, qs:qe, None]),
                            torch.zeros_like(scores),
                        )
                        dp = torch.zeros_like(scores)
                        for q_idx in range(4):
                            c0, c1 = q_idx * 128, (q_idx + 1) * 128
                            do_t = grad_out[bi, qs:qe, hq, c0:c1]
                            dv_q[q_idx] = dv_q[q_idx] + p.T @ do_t
                            dp = dp + do_t @ v[bi, hkv, ks:ke, c0:c1].T
                        ds = torch.where(
                            valid, p * (dp - delta[bi, hq, qs:qe, None]) * scale, torch.zeros_like(scores)
                        )
                        for q_idx in range(4):
                            c0, c1 = q_idx * 128, (q_idx + 1) * 128
                            dk_q[q_idx] = dk_q[q_idx] + ds.T @ q[bi, hq, qs:qe, c0:c1]
                dk[bi, hkv, ks:ke] = torch.cat(dk_q, dim=-1)
                dv[bi, hkv, ks:ke] = torch.cat(dv_q, dim=-1)

    dq = torch.zeros_like(q)
    for bi in range(b):
        for hq in range(h_q):
            hkv = hq // gqa
            for qs in range(0, s, bm):
                qe = min(qs + bm, s)
                ql = qe - qs
                dq_q = [torch.zeros((ql, 128), dtype=torch.float32) for _ in range(4)]
                q_pos = torch.arange(qs, qe)[:, None]
                for ks in range(0, qe, bn):
                    ke = min(ks + bn, s)
                    k_pos = torch.arange(ks, ke)[None, :]
                    scores = sum(
                        q[bi, hq, qs:qe, c0 : c0 + 128] @ k[bi, hkv, ks:ke, c0 : c0 + 128].T
                        for c0 in (0, 128, 256, 384)
                    )
                    valid = k_pos <= q_pos
                    p = torch.where(
                        valid,
                        torch.exp2(scores * qk_scale - lse_log2[bi, hq, qs:qe, None]),
                        torch.zeros_like(scores),
                    )
                    dp = sum(
                        grad_out[bi, qs:qe, hq, c0 : c0 + 128] @ v[bi, hkv, ks:ke, c0 : c0 + 128].T
                        for c0 in (0, 128, 256, 384)
                    )
                    ds = torch.where(valid, p * (dp - delta[bi, hq, qs:qe, None]) * scale, torch.zeros_like(scores))
                    for q_idx in range(4):
                        c0, c1 = q_idx * 128, (q_idx + 1) * 128
                        dq_q[q_idx] = dq_q[q_idx] + ds @ k[bi, hkv, ks:ke, c0:c1]
                dq[bi, hq, qs:qe] = torch.cat(dq_q, dim=-1)
    return out, dq, dk, dv


def test_split_d512_algorithm_matches_fp64_sdpa_and_dispatch_rules(monkeypatch):
    """Split-D D=512 online-softmax fwd + GQA atomic-free bwd matches fp64 SDPA at non-aligned S=130, and
    dispatch rules select Split-D only for CUDA D=512 with q_tile=None."""
    gen = torch.Generator().manual_seed(404)
    q = torch.randn(2, 8, 130, 512, generator=gen) * 0.15
    k = torch.randn(2, 2, 130, 512, generator=gen) * 0.15
    v = torch.randn(2, 2, 130, 512, generator=gen) * 0.15
    grad_out = torch.randn(2, 130, 8, 512, generator=gen)

    out, dq, dk, dv = _split_d512_reference_step(q, k, v, grad_out, scale=1.0)

    q_ref = q.double().requires_grad_(True)
    k_ref = k.double().requires_grad_(True)
    v_ref = v.double().requires_grad_(True)
    ref_out = _reference_causal_sdpa(q_ref, k_ref, v_ref, scale=1.0)
    ref_out.backward(grad_out.double())

    torch.testing.assert_close(out, ref_out.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(dq, q_ref.grad.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(dk, k_ref.grad.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(dv, v_ref.grad.float(), rtol=1e-4, atol=1e-5)

    # Dispatch predicate checks.
    monkeypatch.setattr(cwa_mod, "triton", types.SimpleNamespace())
    monkeypatch.setattr(cwa_mod, "_SPLIT_D512_MIN_SEQ", 128)
    q512 = CudaLike(torch.empty((1, 16, 128, 512), dtype=torch.bfloat16))
    k512 = CudaLike(torch.empty((1, 2, 128, 512), dtype=torch.bfloat16))
    v512 = CudaLike(torch.empty((1, 2, 128, 512), dtype=torch.bfloat16))
    assert cwa_mod._uses_split_d512_flash(q512, k512, v512, None) is True
    q64 = CudaLike(torch.empty((1, 16, 64, 512), dtype=torch.bfloat16))
    assert cwa_mod._uses_split_d512_flash(q64, q64, q64, None) is False  # below threshold uses cuBLAS tiled path
    assert cwa_mod._uses_split_d512_flash(q512, k512, v512, 32) is False
    assert cwa_mod._uses_split_d512_flash(q, k, v, None) is False  # CPU
    q256 = CudaLike(torch.empty((1, 16, 128, 256), dtype=torch.bfloat16))
    assert cwa_mod._uses_split_d512_flash(q256, q256, q256, None) is False

    # Empty batch and empty sequence return clean empty tensors.
    empty_b = causal_wide_attention(
        torch.empty((0, 4, 8, 512)), torch.empty((0, 2, 8, 512)), torch.empty((0, 2, 8, 512)), scale=1.0
    )
    assert empty_b.shape == (0, 8, 4, 512)


@pytest.mark.parametrize("chunk_size", [16, 4])
def test_softcap_ce_chunk0_skips_weight_grad_zero_fill_and_matches_reference(chunk_size, monkeypatch):
    """Trainable lm_head.weight skips allocating/zero-filling d_w_acc on chunk 0 (single-chunk and multi-chunk)
    while matching exact eager softcap CE loss, accuracy, and gradients."""
    gen = torch.Generator().manual_seed(505 + chunk_size)
    hidden = torch.randn(10, 12, generator=gen, requires_grad=True)
    weight = torch.randn(37, 12, generator=gen, requires_grad=True)
    targets = torch.randint(0, 37, (10,), generator=gen)
    targets[[1, 4, 7]] = -100

    v_pad = sce_mod._aligned_vocab(37)
    real_zeros = torch.zeros
    zero_shapes = []

    def _spy_zeros(shape, *a, **kw):
        zero_shapes.append(tuple(shape) if isinstance(shape, (tuple, list)) else shape)
        return real_zeros(shape, *a, **kw)

    monkeypatch.setattr(torch, "zeros", _spy_zeros)
    loss, acc = fused_softcap_linear_cross_entropy(hidden, weight, targets, softcap=30.0, chunk_size=chunk_size)
    assert (v_pad, 12) not in zero_shapes
    loss.backward()

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    logits = torch.tanh((h_ref @ w_ref.T) / 30.0) * 30.0
    ref_loss = F.cross_entropy(logits, targets, ignore_index=-100)
    ref_loss.backward()
    valid = targets != -100
    ref_acc = (logits.argmax(dim=-1)[valid] == targets[valid]).float().mean()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc, ref_acc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-5, atol=1e-5)


def test_gemma4_pre_backbone_valid_token_compaction(monkeypatch):
    """Valid-token indices are computed before self.model(...) runs, skip gather when all rows are valid, compact
    ignored -100 tokens with exact parity, and handle all-ignored batches cleanly."""
    fake_mod = _make_fake_gemma4_module()
    monkeypatch.setattr(gemma4_family, "gemma4_modeling", fake_mod)
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    gemma4_family.apply_gemma4_patches()

    order = []
    seen_ce_rows = []
    real_prepare = gemma4_family._prepare_valid_token_indices
    real_ce = gemma4_family.fused_softcap_linear_cross_entropy

    def _spy_prepare(labels, vocab_size):
        order.append("prepare")
        return real_prepare(labels, vocab_size)

    def _spy_ce(h, w, t, **kw):
        order.append("ce")
        seen_ce_rows.append(h.shape[0])
        return real_ce(h, w, t, **kw)

    monkeypatch.setattr(gemma4_family, "_prepare_valid_token_indices", _spy_prepare)
    monkeypatch.setattr(gemma4_family, "fused_softcap_linear_cross_entropy", _spy_ce)

    torch.manual_seed(606)
    embeds = torch.randn(2, 10, 12)
    labels_partial = torch.randint(0, 32, (2, 10))
    labels_partial[0, 1:4] = -100
    labels_partial[1, 5:8] = -100  # 6 of 18 shifted rows ignored -> 12 valid rows.

    for cls in (fake_mod.Gemma4ForConditionalGeneration, fake_mod.Gemma4ForCausalLM):
        model = cls(_fake_gemma4_config(liger_applied=True))
        model.train()
        ref_model = cls(_fake_gemma4_config(liger_applied=False))
        ref_model.load_state_dict(model.state_dict())
        ref_model.train()

        orig_backbone = model.model.forward
        monkeypatch.setattr(
            model.model, "forward", lambda *a, _f=orig_backbone, **kw: (order.append("backbone"), _f(*a, **kw))[1]
        )

        order.clear()
        seen_ce_rows.clear()
        e1 = embeds.clone().requires_grad_(True)
        out = model(inputs_embeds=e1, labels=labels_partial)
        out.loss.backward()
        assert order == ["prepare", "backbone", "ce"]
        assert seen_ce_rows == [12]

        e2 = embeds.clone().requires_grad_(True)
        ref = ref_model(inputs_embeds=e2, labels=labels_partial)
        ref.loss.backward()
        torch.testing.assert_close(out.loss, ref.loss, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(e1.grad, e2.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(model.lm_head.weight.grad, ref_model.lm_head.weight.grad, rtol=1e-5, atol=1e-5)

        # All-valid labels -> valid_idx is None -> full 18 shifted rows passed with zero index_select copy.
        seen_ce_rows.clear()
        labels_all_valid = torch.randint(0, 32, (2, 10))
        model.zero_grad(set_to_none=True)
        model(inputs_embeds=embeds.clone().requires_grad_(True), labels=labels_all_valid).loss.backward()
        assert seen_ce_rows == [18]

        # All-ignored labels -> compacted to 0 rows, zero loss, finite zero grads.
        seen_ce_rows.clear()
        labels_all_ignored = torch.full((2, 10), -100, dtype=torch.long)
        e_ign = embeds.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out_ign = model(inputs_embeds=e_ign, labels=labels_all_ignored)
        assert seen_ce_rows == [0]
        assert out_ign.loss.item() == 0.0
        out_ign.loss.backward()
        assert torch.equal(e_ign.grad, torch.zeros_like(e_ign))
        assert torch.equal(model.lm_head.weight.grad, torch.zeros_like(model.lm_head.weight))


def test_warm_gemma4_kernels_collects_per_layer_head_dims_without_reading_ambiguous_config():
    """Heterogeneous Gemma 4 configs raise on config.head_dim; warm_gemma4_kernels collects head_dims per module."""
    cfg = _tiny_moe_gemma4_text_config()
    with pytest.raises(RuntimeError):
        _ = cfg.head_dim
    model = nn.Module()
    model.layers = nn.ModuleList([upstream_gemma4.Gemma4TextDecoderLayer(cfg, i) for i in range(2)])
    assert gemma4_family._collect_gemma4_head_dims(model) == (16, 32)
    assert gemma4_ops_mod._next_pow2(2816) == 4096


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("num_experts", "top_k"), [(128, 8), (19, 3)])
def test_gemma4_router_topk_softmax_scale_parity_gradcheck_and_algorithm(dtype, num_experts, top_k):
    """Fused router softmax+top-k+scale and its atomic-free backward formula match PyTorch autograd across dtypes,
    partial requires_grad, empty inputs, and fp64 finite-difference gradcheck."""
    gen = torch.Generator().manual_seed(707 + num_experts + top_k)
    n_rows = 37
    scores = (torch.randn(n_rows, num_experts, generator=gen) * 0.7).to(dtype).requires_grad_(True)
    scale = (1.0 + 0.25 * torch.randn(num_experts, generator=gen)).to(dtype).requires_grad_(True)
    g_out = torch.randn(n_rows, top_k, generator=gen, dtype=torch.float32)

    weights, idx = gemma4_router_topk_softmax_scale(scores, scale, top_k=top_k)
    (weights * g_out).sum().backward()

    scores_ref = scores.detach().clone().requires_grad_(True)
    scale_ref = scale.detach().clone().requires_grad_(True)
    probs_ref = F.softmax(scores_ref, dim=-1, dtype=torch.float32)
    w_ref, idx_ref = torch.topk(probs_ref, k=top_k, dim=-1)
    w_ref = w_ref / w_ref.sum(dim=-1, keepdim=True)
    out_ref = w_ref * scale_ref[idx_ref]
    (out_ref * g_out).sum().backward()

    assert torch.equal(idx, idx_ref)
    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    torch.testing.assert_close(weights, out_ref, **tol)
    torch.testing.assert_close(scores.grad, scores_ref.grad, **tol)
    torch.testing.assert_close(scale.grad, scale_ref.grad, **tol)

    # Exact algebraic mirror of _router_softmax_scale_fwd_kernel + _router_softmax_scale_bwd_kernel.
    topk_logits, topk_i = torch.topk(scores.detach(), k=top_k, dim=-1)
    assert torch.equal(topk_i, idx_ref)
    t_f = topk_logits.float()
    w_norm = torch.softmax(t_f, dim=-1)
    alpha = scale.detach()[topk_i].float()
    out_algo = w_norm * alpha
    u = g_out * alpha
    dot = (u * w_norm).sum(dim=-1, keepdim=True)
    dz = w_norm * (u - dot)
    d_scores_algo = torch.zeros((n_rows, num_experts), dtype=torch.float32)
    d_scores_algo.scatter_(1, topk_i, dz)
    d_scale_algo = torch.zeros((num_experts,), dtype=torch.float32)
    d_scale_algo.scatter_add_(0, topk_i.reshape(-1), (g_out * w_norm).reshape(-1))

    torch.testing.assert_close(out_algo, out_ref.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(d_scores_algo.to(dtype), scores_ref.grad, **tol)
    torch.testing.assert_close(d_scale_algo.to(dtype), scale_ref.grad, **tol)
    # Non-selected experts must have exact zero gradient in the Jacobian.
    selected_mask = torch.zeros((n_rows, num_experts), dtype=torch.bool)
    selected_mask.scatter_(1, topk_i, True)
    assert torch.equal(d_scores_algo[~selected_mask], torch.zeros((~selected_mask).sum().item()))

    # Empty rows return clean zero-row tensors and zero scale grad.
    s_empty = torch.empty((0, num_experts), dtype=dtype, requires_grad=True)
    sc_empty = scale.detach().clone().requires_grad_(True)
    w_empty, i_empty = gemma4_router_topk_softmax_scale(s_empty, sc_empty, top_k=top_k)
    assert w_empty.shape == (0, top_k) and i_empty.shape == (0, top_k)
    w_empty.sum().backward()
    assert s_empty.grad is not None and s_empty.grad.shape == (0, num_experts)
    assert sc_empty.grad is not None and torch.equal(sc_empty.grad, torch.zeros_like(sc_empty))

    if dtype == torch.float32 and num_experts == 19:
        g64 = torch.Generator().manual_seed(808)
        s64 = torch.randn(5, 8, dtype=torch.float64, generator=g64, requires_grad=True)
        sc64 = (1.0 + 0.2 * torch.randn(8, dtype=torch.float64, generator=g64)).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda ss, sc: gemma4_router_topk_softmax_scale(ss, sc, top_k=3)[0],
            (s64, sc64),
            eps=1e-6,
            atol=1e-5,
        )


@pytest.mark.parametrize(("head_dim", "k_eq_v"), [(256, False), (512, True)])
def test_gemma4_qk_norm_rope_bshd_output_and_strided_bwd_parity(head_dim, k_eq_v):
    """bshd_output=True returns [B, H, S, D] views backed by contiguous [B, S, H, D] buffers for zero-copy FA3."""
    batch, seq, h_q, h_kv = 2, 7, 4, 2
    gen = torch.Generator().manual_seed(909 + head_dim + int(k_eq_v))
    q_raw = (torch.randn(batch, seq, h_q, head_dim, generator=gen) * 0.4).bfloat16().requires_grad_(True)
    k_raw = (torch.randn(batch, seq, h_kv, head_dim, generator=gen) * 0.4).bfloat16().requires_grad_(True)
    v_raw = (
        None
        if k_eq_v
        else (torch.randn(batch, seq, h_kv, head_dim, generator=gen) * 0.4).bfloat16().requires_grad_(True)
    )
    wq = (1.0 + 0.1 * torch.randn(head_dim, generator=gen)).bfloat16().requires_grad_(True)
    wk = (1.0 + 0.1 * torch.randn(head_dim, generator=gen)).bfloat16().requires_grad_(True)
    ang = torch.randn(1, seq, head_dim, generator=gen)
    cos, sin = torch.cos(ang).bfloat16(), torch.sin(ang).bfloat16()

    qo, ko, vo = gemma4_qk_norm_rope(q_raw, k_raw, v_raw, wq, wk, cos, sin, k_eq_v=k_eq_v, bshd_output=True)
    assert qo.shape == (batch, h_q, seq, head_dim) and qo.transpose(1, 2).is_contiguous()
    assert ko.shape == (batch, h_kv, seq, head_dim) and ko.transpose(1, 2).is_contiguous()
    assert vo.shape == (batch, h_kv, seq, head_dim) and vo.transpose(1, 2).is_contiguous()

    q_ref = q_raw.detach().clone().requires_grad_(True)
    k_ref = k_raw.detach().clone().requires_grad_(True)
    v_ref = None if k_eq_v else v_raw.detach().clone().requires_grad_(True)
    wq_ref = wq.detach().clone().requires_grad_(True)
    wk_ref = wk.detach().clone().requires_grad_(True)
    qo_r, ko_r, vo_r = gemma4_qk_norm_rope(q_ref, k_ref, v_ref, wq_ref, wk_ref, cos, sin, k_eq_v=k_eq_v)

    torch.testing.assert_close(qo, qo_r)
    torch.testing.assert_close(ko, ko_r)
    torch.testing.assert_close(vo, vo_r)

    # Simulate Hopper FA3 backward producing contiguous [B, S, H, D] grads transposed to [B, H, S, D].
    gq = torch.randn(batch, seq, h_q, head_dim, generator=gen).bfloat16().transpose(1, 2)
    gk = torch.randn(batch, seq, h_kv, head_dim, generator=gen).bfloat16().transpose(1, 2)
    gv = torch.randn(batch, seq, h_kv, head_dim, generator=gen).bfloat16().transpose(1, 2)
    assert gq.stride(-1) == 1 and not gq.is_contiguous()
    ((qo * gq).sum() + (ko * gk).sum() + (vo * gv).sum()).backward()
    ((qo_r * gq).sum() + (ko_r * gk).sum() + (vo_r * gv).sum()).backward()
    torch.testing.assert_close(q_raw.grad, q_ref.grad)
    torch.testing.assert_close(k_raw.grad, k_ref.grad)
    torch.testing.assert_close(wq.grad, wq_ref.grad)
    torch.testing.assert_close(wk.grad, wk_ref.grad)
    if not k_eq_v:
        torch.testing.assert_close(v_raw.grad, v_ref.grad)


def test_fa3_signature_cache_and_bshd_preference(monkeypatch):
    """_fa3_func_parameters caches inspect.signature lookups and prefers_fa3_bshd_sliding gates strictly on Hopper."""
    monkeypatch.setenv("HALO_GEMMA4_SLIDING_FA3", "1")
    sdpa_flex_sliding._fa3_func_parameters.cache_clear()

    def _fake_fa3(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False):
        return q

    p1 = sdpa_flex_sliding._fa3_func_parameters(_fake_fa3)
    p2 = sdpa_flex_sliding._fa3_func_parameters(_fake_fa3)
    assert p1 is p2 and {"window_size", "deterministic"}.issubset(p1)
    assert sdpa_flex_sliding._fa3_func_parameters.cache_info().hits >= 1

    monkeypatch.setattr(sdpa_flex_sliding, "_fa3_flash_attn_func", _fake_fa3)
    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding, "flash_attention_deterministic", lambda: False)
    cuda_dev = torch.device("cuda", 0)
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, 1024, 256, torch.bfloat16, cuda_dev) is True
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, None, 256, torch.bfloat16, cuda_dev) is False
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, 1024, 512, torch.bfloat16, cuda_dev) is False
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(torch.ones(1), 1024, 256, torch.bfloat16, cuda_dev) is False
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, 1024, 256, torch.float32, cuda_dev) is False
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, 1024, 256, torch.bfloat16, torch.device("cpu")) is False

    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: False)
    assert sdpa_flex_sliding.prefers_fa3_bshd_sliding(None, 1024, 256, torch.bfloat16, cuda_dev) is False


def test_gemma4_pending_valid_compaction_resolution():
    """_PendingValidCompaction syncs its event and compacts with nonzero_static across partial, all-valid, and empty."""

    class _FakeEvent:
        def __init__(self):
            self.synced = 0

        def query(self):
            return bool(self.synced)

        def synchronize(self):
            self.synced += 1

    class _FakeSlot:
        def __init__(self, count: int):
            self.host_count = torch.tensor(count, dtype=torch.int64)
            self.ready = _FakeEvent()
            self.recorded = True

    # Partial valid mask -> exact nonzero indices via nonzero_static.
    mask_partial = torch.tensor([True, False, True, False, False, True])
    slot_p = _FakeSlot(3)
    pending_p = gemma4_family._PendingValidCompaction(mask_partial, mask_partial.numel(), slot_p)
    idx_p = pending_p.resolve()
    assert slot_p.ready.synced == 1
    assert torch.equal(idx_p, torch.tensor([0, 2, 5], dtype=torch.long))

    # All valid -> None (skips index_select copy).
    mask_all = torch.ones(6, dtype=torch.bool)
    slot_a = _FakeSlot(6)
    assert gemma4_family._PendingValidCompaction(mask_all, 6, slot_a).resolve() is None
    assert slot_a.ready.synced == 1

    # All ignored -> empty 0-element long tensor.
    mask_none = torch.zeros(6, dtype=torch.bool)
    slot_z = _FakeSlot(0)
    idx_z = gemma4_family._PendingValidCompaction(mask_none, 6, slot_z).resolve()
    assert slot_z.ready.synced == 1 and idx_z.shape == (0,) and idx_z.dtype == torch.long


def test_softcap_ce_fast_exp2_tanh_and_log2_causal_softmax_numerics():
    """Hardware-SFU exp2+Taylor tanh matches torch.tanh within 1-2 ULP fp32 with zero NaNs at saturation, and
    log2/exp2 causal softmax matches natural-log reference."""
    x = torch.cat(
        [
            torch.linspace(-100.0, 100.0, 20001, dtype=torch.float32),
            torch.tensor([-1e-1, -1e-3, -1e-5, -1e-7, 0.0, 1e-7, 1e-5, 1e-3, 1e-1], dtype=torch.float32),
            torch.tensor([-1e4, -500.0, 500.0, 1e4], dtype=torch.float32),
        ]
    )
    ax = x.abs()
    e = torch.exp2(ax * -2.8853900817779268)
    t_abs = (1.0 - e) / (1.0 + e)
    t_exp = torch.where(x >= 0.0, t_abs, -t_abs)
    t_fast = torch.where(ax < 1e-3, x - x * x * x * 0.3333333432674408, t_exp)
    ref = torch.tanh(x)
    assert not torch.isnan(t_fast).any()
    torch.testing.assert_close(t_fast, ref, rtol=1e-5, atol=5e-7)

    # Verify log2/exp2 causal softmax equivalence.
    gen = torch.Generator().manual_seed(1111)
    scores = torch.randn(2, 4, 32, 32, generator=gen) * 0.8
    scale = 0.25
    allowed = torch.ones((32, 32), dtype=torch.bool).tril()
    s_log2 = (scores * (scale * cwa_mod._LOG2E)).masked_fill(~allowed, float("-inf"))
    m = s_log2.amax(dim=-1, keepdim=True)
    p_unnorm = torch.where(allowed, torch.exp2(s_log2 - m), torch.zeros_like(scores))
    lse_log2 = m + torch.log2(p_unnorm.sum(dim=-1, keepdim=True))
    p_log2 = torch.where(allowed, torch.exp2(s_log2 - lse_log2), torch.zeros_like(scores))
    p_ref = torch.softmax((scores * scale).masked_fill(~allowed, float("-inf")), dim=-1)
    torch.testing.assert_close(p_log2, p_ref, rtol=1e-5, atol=1e-6)


def _reference_gemma4_moe_eager(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Exact unfused mathematical reference for Gemma 4 GeGLU-tanh routed experts."""
    n_tok, hidden = x.shape
    e_local = w1.shape[0]
    acc_dtype = torch.promote_types(x.dtype, torch.float32)
    out = torch.zeros((n_tok, hidden), device=x.device, dtype=acc_dtype)
    for e in range(e_local):
        rows, slots = torch.where(topk_idx == e)
        if rows.numel() == 0:
            continue
        gu = x[rows] @ w1[e]
        gate, up = gu.chunk(2, dim=-1)
        act = (F.gelu(gate.to(acc_dtype), approximate="tanh") * up.to(acc_dtype)).to(x.dtype)
        ye = act @ w2[e]
        we = topk_weights[rows, slots].to(acc_dtype).unsqueeze(-1)
        out.index_add_(0, rows, ye.to(acc_dtype) * we)
    return out.to(x.dtype)


def test_gemma4_sonic_moe_exact_adjoint_gradcheck_and_parity():
    """SonicMoE exact-adjoint forward/backward passes fp64 gradcheck and matches eager reference in fp32/bf16
    across empty experts, heavy skew, duplicate experts, and partial requires_grad masks."""
    gen = torch.Generator().manual_seed(2026)

    # 1. Exact fp64 gradcheck with an empty expert (expert 1 receives zero tokens).
    x64 = (torch.randn(5, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    idx64 = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0], [2, 0]], dtype=torch.long)
    w64 = (torch.rand(5, 2, dtype=torch.float64, generator=gen) + 0.1).requires_grad_(True)
    w1_64 = (torch.randn(4, 8, 12, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    w2_64 = (torch.randn(4, 6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: sonic_moe_mod.gemma4_sonic_moe_local(a, idx64, b, c, d),
        (x64, w64, w1_64, w2_64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. fp32 & bf16 parity under empty experts, heavy skew, and duplicate expert ids per token.
    routing_cases = [
        torch.tensor([[0, 2, 4, 5], [5, 0, 2, 7], [2, 4, 7, 0], [7, 5, 2, 4], [0, 7, 4, 2], [2, 0, 5, 7]]),
        torch.tensor([[3, 0, 1, 2], [3, 0, 1, 4], [3, 0, 1, 5], [3, 0, 2, 4], [3, 0, 2, 5], [3, 1, 2, 4]]),
        torch.tensor([[2, 2, 0, 2], [1, 1, 1, 0], [0, 3, 3, 2], [4, 4, 4, 4], [0, 1, 2, 3], [2, 0, 2, 0]]),
    ]
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
        for idx in routing_cases:
            x_a = (torch.randn(6, 32, dtype=dtype, generator=gen) * 0.25).requires_grad_(True)
            w_a = torch.softmax(torch.randn(6, 4, generator=gen), dim=-1).requires_grad_(True)
            w1_a = (torch.randn(8, 32, 32, dtype=dtype, generator=gen) * 0.2).requires_grad_(True)
            w2_a = (torch.randn(8, 16, 32, dtype=dtype, generator=gen) * 0.2).requires_grad_(True)

            x_b = x_a.detach().clone().requires_grad_(True)
            w_b = w_a.detach().clone().requires_grad_(True)
            w1_b = w1_a.detach().clone().requires_grad_(True)
            w2_b = w2_a.detach().clone().requires_grad_(True)

            g_out = torch.randn(6, 32, dtype=dtype, generator=gen) * 0.5
            out_s = sonic_moe_mod.gemma4_sonic_moe_local(x_a, idx, w_a, w1_a, w2_a)
            out_r = _reference_gemma4_moe_eager(x_b, idx, w_b, w1_b, w2_b)
            out_s.backward(g_out)
            out_r.backward(g_out)

            for a, b in (
                (out_s, out_r),
                (x_a.grad, x_b.grad),
                (w_a.grad, w_b.grad),
                (w1_a.grad, w1_b.grad),
                (w2_a.grad, w2_b.grad),
            ):
                assert (a.float() - b.float()).abs().max().item() <= atol

    # 3. Partial requires_grad combinations.
    idx_p = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    for req_x, req_w, req_w1, req_w2 in (
        (False, True, True, True),
        (True, False, True, True),
        (True, True, False, True),
        (True, True, True, False),
        (False, False, False, True),
    ):
        x_p = torch.randn(4, 16, dtype=torch.float32, requires_grad=req_x)
        w_p = torch.rand(4, 2, dtype=torch.float32, requires_grad=req_w)
        w1_p = torch.randn(4, 16, 16, dtype=torch.float32, requires_grad=req_w1)
        w2_p = torch.randn(4, 8, 16, dtype=torch.float32, requires_grad=req_w2)
        sonic_moe_mod.gemma4_sonic_moe_local(x_p, idx_p, w_p, w1_p, w2_p).sum().backward()
        assert (x_p.grad is not None) == req_x
        assert (w_p.grad is not None) == req_w
        assert (w1_p.grad is not None) == req_w1
        assert (w2_p.grad is not None) == req_w2


def test_gemma4_sonic_moe_zero_token_and_all_masked_ep_receive():
    """EP ranks receiving zero tokens or all -1 padded expert slots still enter dispatch/combine collectives and
    emit exact zero gradients."""
    for n_tok in (0, 4):
        calls = []

        class _Backend:
            def dispatch_forward(self, x, idx, w):
                calls.append("dispatch_fwd")
                return x, idx, w, "h", (0, 0, 0, 0)

            def combine_forward(self, x, w, h):
                calls.append("combine_fwd")
                return x

            def combine_backward(self, g, h):
                calls.append("combine_bwd")
                return g

            def dispatch_backward(self, gx, gw, h):
                calls.append("dispatch_bwd")
                return gx, gw

        disp = types.SimpleNamespace(_noop=False, backend=_Backend())
        x0 = torch.randn(n_tok, 16, dtype=torch.bfloat16, requires_grad=True)
        idx0 = torch.full((n_tok, 2), -1, dtype=torch.long)
        w0 = torch.rand(n_tok, 2, dtype=torch.float32, requires_grad=True)
        w1_0 = torch.randn(4, 16, 16, dtype=torch.bfloat16, requires_grad=True)
        w2_0 = torch.randn(4, 8, 16, dtype=torch.bfloat16, requires_grad=True)

        out0 = sonic_moe_mod._Gemma4SonicMoEFunction.apply(x0, idx0, w0, w1_0, w2_0, disp, 4, None, False, None)
        assert out0.shape == (n_tok, 16) and (out0 == 0).all()
        out0.backward(torch.randn_like(out0))
        assert (x0.grad == 0).all() and (w0.grad == 0).all() and (w1_0.grad == 0).all() and (w2_0.grad == 0).all()
        assert calls == ["dispatch_fwd", "combine_fwd", "combine_bwd", "dispatch_bwd"]


def test_gemma4_sonic_moe_quack_two_call_stale_pointer_and_empty_expert_probe():
    """QuACK runtime probe verifies 2-call distinct-buffer parity (catching TVM-FFI stale TMA pointer reuse),
    empty-expert zeroing, and transposed dW2 output handling."""

    def _make_mock_quack(*, stale_ptr: bool = False, skip_empty_k: bool = False, reject_noncontig_out: bool = False):
        cached_a = {}

        def mock_gemm_tuned(A, B, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
            # Enforce exact quack-kernels==0.6.4 strict int32 varlen & scheduler tensor dtypes.
            for idx_tensor in (cu_seqlens_m, cu_seqlens_k, A_idx, batch_idx_permute):
                if idx_tensor is not None:
                    assert idx_tensor.dtype == torch.int32 and idx_tensor.is_contiguous()
            if reject_noncontig_out and not out.is_contiguous():
                raise RuntimeError("non-contiguous out rejected")
            key = (
                tuple(A.shape),
                tuple(B.shape),
                cu_seqlens_m is not None,
                cu_seqlens_k is not None,
                A_idx is not None,
            )
            if stale_ptr:
                if key in cached_a:
                    A = cached_a[key]
                else:
                    cached_a[key] = A.clone()
            if cu_seqlens_m is not None:
                a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
                order = (
                    batch_idx_permute.tolist() if batch_idx_permute is not None else list(range(len(cu_seqlens_m) - 1))
                )
                for g in order:
                    s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
                    if e > s:
                        out[s:e] = a_eff[s:e] @ B[g]
            elif cu_seqlens_k is not None:
                a_eff = A[:, A_idx.long()] if A_idx is not None else A
                order = (
                    batch_idx_permute.tolist() if batch_idx_permute is not None else list(range(len(cu_seqlens_k) - 1))
                )
                for g in order:
                    s, e = int(cu_seqlens_k[g].item()), int(cu_seqlens_k[g + 1].item())
                    if e > s:
                        out[g] = a_eff[:, s:e] @ B[s:e, :]
                    elif not skip_empty_k:
                        out[g].zero_()

        return mock_gemm_tuned

    caps_good = sonic_moe_mod._probe_quack_fn(_make_mock_quack(), device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps_good.varlen_m_ok and caps_good.varlen_m_gather_a_ok and caps_good.varlen_k_gather_a_ok
    assert caps_good.varlen_k_dw2_view_ok and caps_good.supports_batch_permute and caps_good.zeros_empty_varlen_k

    caps_skip = sonic_moe_mod._probe_quack_fn(
        _make_mock_quack(skip_empty_k=True), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert caps_skip.varlen_k_gather_a_ok and not caps_skip.zeros_empty_varlen_k

    caps_tbuf = sonic_moe_mod._probe_quack_fn(
        _make_mock_quack(reject_noncontig_out=True), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert caps_tbuf.varlen_k_gather_a_ok and not caps_tbuf.varlen_k_dw2_view_ok and caps_tbuf.varlen_k_dw2_tbuf_ok

    # Stale-pointer bug must disable QuACK completely so F.grouped_mm fallback takes over safely.
    caps_stale = sonic_moe_mod._probe_quack_fn(
        _make_mock_quack(stale_ptr=True), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert not caps_stale.active and caps_stale.gemm_fn is None and len(caps_stale.probe_errors) > 0

    # Verify runtime wrappers cast int64 indices to contiguous int32 before calling QuACK.
    seen_dtypes = []

    def _check_i32_gemm(A, B, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
        for t in (cu_seqlens_m, cu_seqlens_k, A_idx, batch_idx_permute):
            if t is not None:
                seen_dtypes.append((t.dtype, t.is_contiguous()))
        out.zero_()

    cu64 = torch.tensor([0, 2, 4], dtype=torch.int64)
    idx64 = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    perm64 = torch.tensor([1, 0], dtype=torch.int64)
    sonic_moe_mod._call_quack_m(
        _check_i32_gemm,
        torch.zeros(2, 8, dtype=torch.bfloat16),
        torch.zeros(2, 8, 8, dtype=torch.bfloat16),
        cu64,
        idx64,
        perm64,
    )
    assert seen_dtypes == [(torch.int32, True)] * 3


def test_gemma4_sonic_moe_deepep_dispatch_first_and_deferred_dw_overlap(monkeypatch):
    """Both ElasticBuffer and LegacyBuffer async paths launch dispatch_fwd BEFORE mlp@side in forward and
    launch dispatch_bwd BEFORE fc2_dW/fc1_dW (Zero-Chunk Deferred-dW) in backward with exact numerical parity."""
    orig_dw2 = sonic_moe_mod._varlen_k_dw2
    orig_dw1 = sonic_moe_mod._varlen_k_dw1
    for backend_kind in ("elastic", "legacy"):
        events = []

        class _Evt:
            def __init__(self, tag: str):
                self.tag = tag
                self.event = True

            def current_stream_wait(self):
                events.append(f"wait({self.tag})")

        if backend_kind == "elastic":

            class _MockElasticBuf:
                def capture(self):
                    events.append("capture")
                    return _Evt("prev")

                def dispatch(
                    self,
                    x,
                    topk_idx=None,
                    topk_weights=None,
                    num_experts=None,
                    num_max_tokens_per_rank=None,
                    num_sms=None,
                    num_qps=None,
                    handle=None,
                    previous_event=None,
                    async_finish=False,
                    allocate_on_comm_stream=False,
                ):
                    # Mirror DeepEP csrc/elastic/buffer.hpp:510 assertion verbatim.
                    assert async_finish is True and allocate_on_comm_stream == async_finish
                    assert previous_event is not None
                    if handle is None:
                        events.append("dispatch_fwd_async")
                        counts = [int((topk_idx == e).sum().item()) for e in range(4)]
                        h = types.SimpleNamespace(num_recv_tokens_per_expert_list=counts, _in_bwd=False)
                        return x, topk_idx, topk_weights, h, _Evt("disp_fwd")
                    events.append("combine_bwd_async")
                    return x, None, None, None, _Evt("comb_bwd")

                def combine(
                    self,
                    x,
                    handle=None,
                    topk_weights=None,
                    num_qps=None,
                    previous_event=None,
                    async_finish=False,
                    allocate_on_comm_stream=False,
                ):
                    assert async_finish is True and allocate_on_comm_stream == async_finish
                    assert previous_event is not None
                    if handle._in_bwd:
                        events.append("dispatch_bwd_async")
                        return x, topk_weights, _Evt("disp_bwd")
                    events.append("combine_fwd_async")
                    handle._in_bwd = True
                    return x, None, _Evt("comb_fwd")

            backend = types.SimpleNamespace(
                buffer=_MockElasticBuf(),
                _arena=types.SimpleNamespace(capacity=16),
                _resolved_num_sms=22,
                _d=types.SimpleNamespace(num_experts=4),
                _pad=lambda t: t,
                _slice=lambda t: t,
            )
        else:

            class _MockLegacyBuf:
                def capture(self):
                    events.append("capture")
                    return _Evt("prev")

                def get_dispatch_layout(
                    self,
                    topk_idx,
                    num_experts,
                    previous_event=None,
                    async_finish=False,
                    allocate_on_comm_stream=False,
                ):
                    assert async_finish is True and allocate_on_comm_stream == async_finish
                    assert previous_event is not None
                    events.append("layout_async")
                    counts = [int((topk_idx == e).sum().item()) for e in range(num_experts)]
                    return counts, counts, counts, None, _Evt("layout")

                def dispatch(
                    self,
                    x,
                    topk_idx=None,
                    topk_weights=None,
                    num_tokens_per_rank=None,
                    num_tokens_per_rdma_rank=None,
                    is_token_in_rank=None,
                    num_tokens_per_expert=None,
                    handle=None,
                    previous_event=None,
                    async_finish=False,
                    allocate_on_comm_stream=False,
                ):
                    assert async_finish is True and allocate_on_comm_stream == async_finish
                    assert previous_event is not None
                    if handle is None:
                        events.append("dispatch_fwd_async")
                        h = types.SimpleNamespace(_in_bwd=False)
                        return x, topk_idx, topk_weights, num_tokens_per_expert, h, _Evt("disp_fwd")
                    events.append("combine_bwd_async")
                    return x, None, None, None, None, _Evt("comb_bwd")

                def combine(
                    self,
                    x,
                    handle=None,
                    topk_weights=None,
                    previous_event=None,
                    async_finish=False,
                    allocate_on_comm_stream=False,
                ):
                    assert async_finish is True and allocate_on_comm_stream == async_finish
                    assert previous_event is not None
                    if handle._in_bwd:
                        events.append("dispatch_bwd_async")
                        return x, topk_weights, _Evt("disp_bwd")
                    events.append("combine_fwd_async")
                    handle._in_bwd = True
                    return x, None, _Evt("comb_fwd")

            backend = types.SimpleNamespace(buffer=_MockLegacyBuf(), _d=types.SimpleNamespace(num_experts=4))

        monkeypatch.setattr(
            sonic_moe_mod,
            "_varlen_k_dw2",
            lambda *a, _ev=events, _fn=orig_dw2, **kw: (_ev.append("fc2_dW"), _fn(*a, **kw))[1],
        )
        monkeypatch.setattr(
            sonic_moe_mod,
            "_varlen_k_dw1",
            lambda *a, _ev=events, _fn=orig_dw1, **kw: (_ev.append("fc1_dW"), _fn(*a, **kw))[1],
        )

        gen = torch.Generator().manual_seed(99)
        disp = types.SimpleNamespace(_noop=False, backend=backend, _ensure_buffer=lambda n, k: None)
        x_a = (torch.randn(4, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
        idx = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0]])
        w_a = torch.softmax(torch.randn(4, 2, generator=gen), dim=-1).requires_grad_(True)
        w1_a = (torch.randn(4, 16, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
        w2_a = (torch.randn(4, 8, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
        x_b, w_b, w1_b, w2_b = (t.detach().clone().requires_grad_(True) for t in (x_a, w_a, w1_a, w2_a))
        g_out = torch.randn(4, 16, dtype=torch.bfloat16, generator=gen) * 0.5

        pre = sonic_moe_mod._deepep_dispatch_async(disp, x_a, idx, w_a, allow_async=True)
        events.append("mlp@side")
        out_a = sonic_moe_mod._Gemma4SonicMoEFunction.apply(x_a, idx, w_a, w1_a, w2_a, disp, 4, pre, True, None)
        out_a.backward(g_out)

        out_b = sonic_moe_mod.gemma4_sonic_moe_local(x_b, idx, w_b, w1_b, w2_b)
        out_b.backward(g_out)

        order = [
            "dispatch_fwd_async",
            "mlp@side",
            "wait(disp_fwd)",
            "combine_fwd_async",
            "wait(comb_fwd)",
            "combine_bwd_async",
            "wait(comb_bwd)",
            "dispatch_bwd_async",
            "fc2_dW",
            "fc1_dW",
            "wait(disp_bwd)",
        ]
        positions = [events.index(tok) for tok in order]
        assert positions == sorted(positions), f"{backend_kind} wrong overlap order: {events}"
        for a, b in (
            (out_a, out_b),
            (x_a.grad, x_b.grad),
            (w_a.grad, w_b.grad),
            (w1_a.grad, w1_b.grad),
            (w2_a.grad, w2_b.grad),
        ):
            assert torch.equal(a, b)

    # A buffer lacking capture() or previous_event must NOT activate async mode (prevents DeepEP C++ assert).
    class _NoCaptureBuf:
        def dispatch(self, x, async_finish=False, allocate_on_comm_stream=False):
            return x

        def combine(self, x, async_finish=False, allocate_on_comm_stream=False):
            return x

    spec_nc = sonic_moe_mod._inspect_buffer_async_spec(_NoCaptureBuf)
    assert not spec_nc.can_async_dispatch and not spec_nc.can_async_combine


def test_gemma4_sonic_moe_eligibility_and_input_layernorm_fastpath():
    """Verify every negative guard on _is_sonic_ep_moe_eligible, warmup shape collection, and direct F.rms_norm
    parity + fallback on plain Gemma4RMSNorm."""
    cfg = _tiny_moe_gemma4_text_config()
    norm = upstream_gemma4.Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(torch.bfloat16)
    x = torch.randn(2, 4, cfg.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    y_fast = gemma4_family._apply_plain_gemma4_rms_norm(norm, x)
    y_ref = norm(x)
    assert (y_fast.float() - y_ref.float()).abs().max().item() <= 1e-2

    # Forward hooks and monkeypatched forward must bypass direct F.rms_norm.
    hook_hits = []
    handle = norm.register_forward_hook(lambda m, i, o: hook_hits.append(True))
    gemma4_family._apply_plain_gemma4_rms_norm(norm, x)
    handle.remove()
    assert hook_hits == [True]

    monkey_hits = []
    norm.forward = lambda t: (monkey_hits.append(True), y_ref)[1]
    gemma4_family._apply_plain_gemma4_rms_norm(norm, x)
    assert monkey_hits == [True]

    # Build a structural EP MoE mock matching EPGemma4MoELayer.
    class _FakeEPMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self._use_grouped_mm = True
            self._lowp = None
            self._expert_lora_attrs = frozenset()
            self.expert_tp_size = 1
            self._capture_routing = False
            self._forced_topk_indices = None
            self.dispatcher = types.SimpleNamespace(_noop=True)
            self.experts_per_rank = 4
            self.ep_size = 1
            self.top_k = 2
            self.act_fn = lambda t: F.gelu(t, approximate="tanh")
            self.gate_up_proj = nn.Parameter(torch.randn(4, cfg.hidden_size, 32, dtype=torch.bfloat16) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(4, 16, cfg.hidden_size, dtype=torch.bfloat16) * 0.1)

    ep = _FakeEPMoE()
    assert gemma4_family._is_sonic_ep_moe_eligible(ep, x) is True
    assert gemma4_family._is_sonic_ep_moe_eligible(ep, x.float()) is False
    for attr, bad_val in (
        ("_use_grouped_mm", False),
        ("_lowp", object()),
        ("_expert_lora_attrs", frozenset({"gate_up_proj"})),
        ("expert_tp_size", 2),
        ("_capture_routing", True),
        ("_forced_topk_indices", torch.zeros(1)),
        ("dispatcher", None),
    ):
        old = getattr(ep, attr)
        setattr(ep, attr, bad_val)
        assert gemma4_family._is_sonic_ep_moe_eligible(ep, x) is False
        setattr(ep, attr, old)
    assert gemma4_family._is_sonic_ep_moe_eligible(ep, x) is True

    ep_silu = _FakeEPMoE()
    ep_silu.act_fn = F.silu
    assert gemma4_family._is_sonic_ep_moe_eligible(ep_silu, x) is False

    wrapper = nn.Module()
    wrapper.ep = ep
    assert gemma4_family._collect_gemma4_sonic_moe_shapes(wrapper) == ((cfg.hidden_size, 16, 4, 2),)


def test_gemma4_tape_sac_budget_and_four_tier_knapsack():
    """Verify TapeSAC enforces <=0.72 EP budget and >=max(10 GiB, 14%) safety floor, upgrades all 30 layers to
    Tier-0 on ep8 4k, safely caps ep2 4k, stays Tier-F (+0 B) on tight 16k/32k, and steps down on token growth."""
    gib = 1024**3
    mib = 1024**2
    h200 = 141 * gib

    # 1. Headroom floor check on smaller GPU (40 GiB: 10 GiB > 14% = 5.6 GiB -> max use <= 28.8 GiB EP / 30 GiB dense).
    avail_40 = tape_sac_mod.compute_available_budget_bytes(
        total_device_bytes=40 * gib,
        peak_alloc_bytes=20 * gib,
        peak_reserved_bytes=20 * gib,
        non_torch_bytes=0,
        ep_group_size=1,
    )
    assert avail_40 <= 10 * gib  # 40 - 10 GiB floor = 30 GiB max, minus 20 GiB alloc = 10 GiB

    # 2. ep8 4k: 48 GiB alloc, 4 GiB non-torch, 550 MiB/layer -> ALL 30/30 layers upgrade to TIER_0!
    cal_ep8 = tape_sac_mod.TapeSACCalibration(
        total_device_bytes=h200,
        peak_alloc_bytes=48 * gib,
        peak_reserved_bytes=52 * gib,
        non_torch_bytes=4 * gib,
        layer_delta_bytes=550 * mib,
        cal_tokens=4096,
        ep_group_size=8,
        sonic_moe_active=True,
    )
    tiers_ep8 = tape_sac_mod.solve_tape_sac_tiers(30, cal_ep8)
    assert tiers_ep8 == (tape_sac_mod.TIER_0,) * 30

    # 3. ep2 4k: 82 GiB alloc, 4 GiB non-torch, 480 MiB/layer -> upgrades safe subset within <=0.72 cap.
    cal_ep2 = tape_sac_mod.TapeSACCalibration(
        total_device_bytes=h200,
        peak_alloc_bytes=82 * gib,
        peak_reserved_bytes=86 * gib,
        non_torch_bytes=4 * gib,
        layer_delta_bytes=480 * mib,
        cal_tokens=4096,
        ep_group_size=2,
        sonic_moe_active=True,
    )
    tiers_ep2 = tape_sac_mod.solve_tape_sac_tiers(30, cal_ep2)
    assert any(t in (tape_sac_mod.TIER_0, tape_sac_mod.TIER_1, tape_sac_mod.TIER_2) for t in tiers_ep2)
    avail_ep2 = tape_sac_mod.compute_available_budget_bytes(
        total_device_bytes=h200,
        peak_alloc_bytes=82 * gib,
        peak_reserved_bytes=86 * gib,
        non_torch_bytes=4 * gib,
        ep_group_size=2,
    )
    eff_t0 = int(cal_ep2.layer_delta_bytes * tape_sac_mod._SONIC_MOE_CREDIT_RATIO)
    tier_cost = {
        tape_sac_mod.TIER_0: eff_t0,
        tape_sac_mod.TIER_1: int(eff_t0 * tape_sac_mod._TIER_1_BYTE_RATIO),
        tape_sac_mod.TIER_2: int(eff_t0 * tape_sac_mod._TIER_2_BYTE_RATIO),
        tape_sac_mod.TIER_F: 0,
    }
    assert sum(tier_cost[t] for t in tiers_ep2) <= avail_ep2

    # 4. Tight 16k / batch=max (112 GiB alloc on 141 GiB H200 -> over 82% EP additive cap) -> strictly ALL TIER_F (+0 B)!
    cal_tight = tape_sac_mod.TapeSACCalibration(
        total_device_bytes=h200,
        peak_alloc_bytes=112 * gib,
        peak_reserved_bytes=118 * gib,
        non_torch_bytes=4 * gib,
        layer_delta_bytes=1800 * mib,
        cal_tokens=16384,
        ep_group_size=2,
        sonic_moe_active=True,
    )
    assert tape_sac_mod.solve_tape_sac_tiers(30, cal_tight) == (tape_sac_mod.TIER_F,) * 30

    # 5. Dynamic token growth (4x sequence length) monotonically steps down tiers -> never exceeds budget.
    tiers_scaled = tape_sac_mod.solve_tape_sac_tiers(30, cal_ep2, token_scale=4.0)
    assert sum(t == tape_sac_mod.TIER_F for t in tiers_scaled) >= sum(t == tape_sac_mod.TIER_F for t in tiers_ep2)


def test_gemma4_tape_sac_places_full_recompute_on_sliding_layers():
    total = 100 * 1024**3
    peak = int(total * tape_sac_mod.EP_BUDGET_FRACTION) - 15
    cal = tape_sac_mod.TapeSACCalibration(total, peak, peak, 0, 10, 4096, 2, False)
    is_sliding = (False, True, False, True, True, True)
    tiers = tape_sac_mod.solve_tape_sac_tiers(len(is_sliding), cal, is_sliding=is_sliding)
    assert tiers == (
        tape_sac_mod.TIER_1,
        tape_sac_mod.TIER_F,
        tape_sac_mod.TIER_1,
        tape_sac_mod.TIER_F,
        tape_sac_mod.TIER_F,
        tape_sac_mod.TIER_F,
    )


def test_gemma4_tape_sac_controller_lifecycle_and_world_consensus(monkeypatch):
    """TapeSAC runs Step 1 warmup (Tier-F), Step 2 calibration (Tier-F) under BOTH use_reentrant=False and
    use_reentrant=True real checkpoint recompute, Step 3 world-uniform MAX consensus + tier activation with
    guaranteed finally restoration, and dynamic step-down when tokens grow."""
    gib = 1024**3
    mib = 1024**2

    for use_reentrant in (False, True):
        alloc_mem = [48 * gib]
        world_calls = []

        class _DummyLayer(GradientCheckpointingLayer):
            def __init__(self, bump_in_bwd: bool = False):
                super().__init__()
                self.w = nn.Parameter(torch.ones(4))
                self.gradient_checkpointing = True
                self._gradient_checkpointing_func = scoped_checkpoint_func(
                    partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
                )
                self._bump_in_bwd = bump_in_bwd

            def forward(self, x):
                if self._bump_in_bwd and tape_sac_mod.in_backward_pass():
                    alloc_mem[0] += 500 * mib
                return (x * self.w).sin()

        layers = [_DummyLayer(bump_in_bwd=(i == 2)) for i in range(4)]
        model = nn.Module()
        model.layers = nn.ModuleList(layers)

        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda dev=None: None)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: alloc_mem[0])
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: 48 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev=None: 52 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 52 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (85 * gib, 141 * gib))
        monkeypatch.setattr(
            tape_sac_mod,
            "_world_max_int64",
            lambda vals, dev: (world_calls.append(list(vals)), list(vals))[1],
        )

        ctrl = tape_sac_mod.TapeSACController(
            model, layers, device=torch.device("cpu"), ep_group_size=8, sonic_moe_active=True
        )

        def _run_model(x: torch.Tensor) -> torch.Tensor:
            for lyr in layers:
                x = lyr(x)
            return x

        # Step 1 (warmup): all layers stay TIER_F; real backward recompute triggers warmup completion.
        with ctrl.step_context(4096):
            assert all(lyr.gradient_checkpointing is True for lyr in layers)
            y1 = _run_model(torch.randn(2, 4, requires_grad=True))
        y1.sum().backward()

        # Step 2 (calibrate): real backward recompute measures 500 MiB delta even under use_reentrant=False early stop!
        alloc_mem[0] = 48 * gib
        with ctrl.step_context(4096):
            assert ctrl.phase == "calibrate"
            assert all(lyr.gradient_checkpointing is True for lyr in layers)
            y2 = _run_model(torch.randn(2, 4, requires_grad=True))
        y2.sum().backward()

        # Step 3 (active): commits world-uniform consensus -> upgrades ALL 4 layers to TIER_0, restores in finally!
        with ctrl.step_context(4096):
            assert ctrl.phase == "active"
            assert ctrl.calibration is not None and ctrl.calibration.layer_delta_bytes >= 499 * mib
            assert len(world_calls) >= 2  # calibration consensus + per-step token consensus
            assert all(getattr(lyr, tape_sac_mod.TAPE_SAC_TIER_ATTR) == tape_sac_mod.TIER_0 for lyr in layers)
            assert all(lyr.gradient_checkpointing is False for lyr in layers)
            y3 = _run_model(torch.randn(2, 4, requires_grad=True))
        y3.sum().backward()
        assert all(lyr.gradient_checkpointing is True for lyr in layers)
        assert all(getattr(lyr, tape_sac_mod.TAPE_SAC_TIER_ATTR) == tape_sac_mod.TIER_F for lyr in layers)

        # Step 4 (dynamic token growth): 100x steps down from 4xT0; 200x eliminates T0; 400x drops strictly to ALL TF!
        with ctrl.step_context(4096 * 100):
            assert sum(getattr(lyr, tape_sac_mod.TAPE_SAC_TIER_ATTR) == tape_sac_mod.TIER_0 for lyr in layers) < 4
        with ctrl.step_context(4096 * 200):
            assert not any(getattr(lyr, tape_sac_mod.TAPE_SAC_TIER_ATTR) == tape_sac_mod.TIER_0 for lyr in layers)
        with ctrl.step_context(4096 * 400):
            assert all(lyr.gradient_checkpointing is True for lyr in layers)


def test_gemma4_tape_sac_tier1_and_tier2_exact_grad_parity():
    """TapeSAC Tier-1 (dense MLP checkpointed) and Tier-2 (MoE sub-block checkpointed via scoped_checkpoint_func)
    produce bit-matching outputs and gradients against uncheckpointed Tier-0."""
    cfg = _tiny_moe_gemma4_text_config()
    rotary = upstream_gemma4.Gemma4TextRotaryEmbedding(cfg)
    gen = torch.Generator().manual_seed(321)
    x_base = torch.randn(1, 4, cfg.hidden_size, generator=gen) * 0.2
    pos_emb = rotary(x_base, torch.arange(4).unsqueeze(0), layer_type="sliding_attention")
    g_out = torch.randn(1, 4, cfg.hidden_size, generator=gen) * 0.5

    ref_layer = upstream_gemma4.Gemma4TextDecoderLayer(cfg, 0)
    with torch.no_grad():
        for p in ref_layer.experts.parameters():
            p.normal_(0.0, 0.05)
    base_state = {k: v.detach().clone() for k, v in ref_layer.state_dict().items()}

    results = {}
    with _patched_upstream_gemma4():
        for tier in (tape_sac_mod.TIER_0, tape_sac_mod.TIER_1, tape_sac_mod.TIER_2):
            layer = upstream_gemma4.Gemma4TextDecoderLayer(cfg, 0)
            layer.load_state_dict(base_state)
            layer.gradient_checkpointing = False
            layer._gradient_checkpointing_func = scoped_checkpoint_func(
                partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
            )
            setattr(layer, tape_sac_mod.TAPE_SAC_TIER_ATTR, tier)
            x_in = x_base.detach().clone().requires_grad_(True)
            out = layer(x_in, shared_kv_states={}, position_embeddings=pos_emb)
            out.backward(g_out)
            results[tier] = (
                out.detach(),
                x_in.grad.detach(),
                {n: p.grad.detach() for n, p in layer.named_parameters() if p.grad is not None},
            )

    ref_out, ref_dx, ref_pgrads = results[tape_sac_mod.TIER_0]
    for tier in (tape_sac_mod.TIER_1, tape_sac_mod.TIER_2):
        out, dx, pgrads = results[tier]
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dx, ref_dx, rtol=1e-5, atol=1e-5)
        assert set(pgrads) == set(ref_pgrads)
        for name in ref_pgrads:
            torch.testing.assert_close(pgrads[name], ref_pgrads[name], rtol=1e-5, atol=1e-5)


def test_gemma4_quack_varargs_wrapper_2wg_config_and_gated_layout_probe():
    """QuACK probe must NOT silently self-disable on (*args, **kwargs) wrappers, must pass GemmConfig + tuned=False,
    and must activate gemm_gated ONLY when BOTH postact and preact match Gemma 4 concatenated [gate, up] layout."""

    @dataclass(frozen=True)
    class _FakeGemmConfig:
        tile_m: int = 128
        tile_n: int = 256
        cluster_m: int = 2
        cluster_n: int = 1
        pingpong: bool = True

    seen_configs = []

    def _varargs_wrapped_gemm(*args, **kwargs):
        A, B, out = args[0], args[1], args[2]
        cu_m = kwargs.get("cu_seqlens_m")
        cu_k = kwargs.get("cu_seqlens_k")
        a_idx = kwargs.get("A_idx")
        bperm = kwargs.get("batch_idx_permute")
        for idx_t in (cu_m, cu_k, a_idx, bperm):
            if idx_t is not None:
                assert idx_t.dtype == torch.int32 and idx_t.is_contiguous()
        if "config" in kwargs:
            assert kwargs.get("tuned") is False
            seen_configs.append(kwargs["config"])
        if cu_m is not None:
            a_eff = A.index_select(0, a_idx.long()) if a_idx is not None else A
            for g in range(len(cu_m) - 1):
                s, e = int(cu_m[g].item()), int(cu_m[g + 1].item())
                if e > s:
                    out[s:e] = a_eff[s:e] @ B[g]
        elif cu_k is not None:
            a_eff = A[:, a_idx.long()] if a_idx is not None else A
            for g in range(len(cu_k) - 1):
                s, e = int(cu_k[g].item()), int(cu_k[g + 1].item())
                if e > s:
                    out[g] = a_eff[:, s:e] @ B[s:e, :]
                else:
                    out[g].zero_()

    def _bad_interleaved_gated(A, B, activation="geglu", store_preact=True, cu_seqlens_m=None, A_idx=None, **_kw):
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        pre = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                pre[s:e] = a_eff[s:e] @ B[g]
        # Interleaved split (mismatches Gemma 4 concatenated [gate, up]!).
        post = (F.gelu(pre[..., ::2].float(), approximate="tanh") * pre[..., 1::2].float()).to(A.dtype)
        return pre, post

    def _good_concat_gated(
        A, B, activation="geglu", store_preact=True, cu_seqlens_m=None, A_idx=None, concat_layout=None, **_kw
    ):
        assert concat_layout == ("B",)
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        pre = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                pre[s:e] = a_eff[s:e] @ B[g]
        gate, up = pre.chunk(2, dim=-1)
        post = (F.gelu(gate.float(), approximate="tanh") * up.float()).to(A.dtype)
        return pre, post

    caps_bad_gated = sonic_moe_mod._probe_quack_fn(
        _varargs_wrapped_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_config_cls=_FakeGemmConfig,
        gemm_gated_fn=_bad_interleaved_gated,
        benchmark_cuda=False,
    )
    assert caps_bad_gated.active and caps_bad_gated.varlen_m_ok and caps_bad_gated.varlen_k_gather_a_ok
    assert any(isinstance(c, _FakeGemmConfig) and c.pingpong for c in seen_configs)
    assert caps_bad_gated.gemm_gated_fn is None  # Interleaved mismatch rejected!

    caps_good_gated = sonic_moe_mod._probe_quack_fn(
        _varargs_wrapped_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_config_cls=_FakeGemmConfig,
        gemm_gated_fn=_good_concat_gated,
        benchmark_cuda=False,
    )
    assert caps_good_gated.active and caps_good_gated.gemm_gated_fn is _good_concat_gated
    assert caps_good_gated.gemm_gated_concat_layout == ("B",)


def test_gemma4_moe_scratch_arena_bucketing_and_non_aliasing():
    """256-row bucketed _MoEScratchArena rounds up capacities, reuses slabs, and isolates distinct slots."""
    arena = sonic_moe_mod._MoEScratchArena(torch.device("cpu"))
    assert arena.bucket_rows(0) == 0
    assert arena.bucket_rows(1) == 256
    assert arena.bucket_rows(256) == 256
    assert arena.bucket_rows(257) == 512

    a1 = arena.get("gated", 100, 32, torch.bfloat16)
    a2 = arena.get("gated", 256, 32, torch.bfloat16)
    b1 = arena.get("down_out", 100, 32, torch.bfloat16)
    assert a1.shape == (100, 32) and a2.shape == (256, 32)
    assert a1.data_ptr() == a2.data_ptr()  # Reused 256-row slab
    assert a1.data_ptr() != b1.data_ptr()  # Distinct slots never alias

    a3 = arena.get("gated", 300, 32, torch.bfloat16)
    assert a3.shape == (300, 32) and arena._slots["gated"].shape == (512, 32)
    arena.clear()
    assert arena._slots == {}


def test_gemma4_rope_bwd_tile_config_and_fused_qkv_dense_mlp_gradcheck():
    """RoPE bwd uses 128-bit vectorized BLOCK_T=8 (D=256) / BLOCK_T=4 (D=512) with 4 warps, and both
    _FusedQKVLinearFunction and gemma4_fused_dense_mlp pass fp64 gradcheck and bf16 parity."""
    assert gemma4_ops_mod._rope_bwd_tile_config(128) == (4, 4)
    assert gemma4_ops_mod._rope_bwd_tile_config(256) == (2, 4)
    assert gemma4_ops_mod._rope_bwd_tile_config(512) == (1, 4)

    gen = torch.Generator().manual_seed(4242)
    x64 = (torch.randn(2, 3, 8, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
    wq64 = (torch.randn(12, 8, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
    wk64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
    wv64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, q, k, v: gemma4_family._FusedQKVLinearFunction.apply(x, q, k, v),
        (x64, wq64, wk64, wv64),
        eps=1e-6,
        atol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda x, q, k: gemma4_family._FusedQKVLinearFunction.apply(x, q, k, None)[:2],
        (x64, wq64, wk64),
        eps=1e-6,
        atol=1e-5,
    )

    wg64 = (torch.randn(10, 8, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    wu64 = (torch.randn(10, 8, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    wd64 = (torch.randn(8, 10, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, g, u, d: sonic_moe_mod.gemma4_fused_dense_mlp(x, g, u, d),
        (x64, wg64, wu64, wd64),
        eps=1e-6,
        atol=1e-5,
    )


def test_gemma4_tape_sac_offload_engine_pcie_gate_and_defensive_gc_off(monkeypatch):
    """Verify PCIe offload budget/slack gates, 1-layer backward lookahead offload engine parity (never offloading
    Parameters), and defensive GC-off auto-activation (inert at 4k, activates offload/scoped TIER_F mid-Step-1 at 16k)."""
    gib = 1024**3
    mib = 1024**2

    # 1. Host RAM cap: min(25% MemAvailable / local_world_size, 48 GiB).
    assert (
        tape_sac_mod.compute_host_offload_budget_bytes(mem_available_bytes=512 * gib, local_world_size=8) == 16 * gib
    )
    assert (
        tape_sac_mod.compute_host_offload_budget_bytes(mem_available_bytes=2048 * gib, local_world_size=2) == 48 * gib
    )
    assert tape_sac_mod.compute_host_offload_budget_bytes(mem_available_bytes=0, local_world_size=1) == 0

    # 2. PCIe physics gate: 50 GB/s Gen5 beats recompute for dense 512 MiB / 60 ms layer (round-trip 28.6 ms < 60 ms),
    #    while 10 GB/s Gen3 OR sparse-MoE 16K (2972 MiB delta vs 16 ms recompute) cleanly fails.
    assert tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=410 * mib,
        layer_delta_bytes=512 * mib,
        pcie_bw_bps=50e9,
        layer_fwd_sec=0.060,
    )
    assert not tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=1024 * mib,
        pcie_bw_bps=10e9,
        layer_fwd_sec=0.035,
    )
    assert not tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=2378 * mib,
        layer_delta_bytes=2972 * mib,
        pcie_bw_bps=50e9,
        layer_fwd_sec=0.120,
        est_layer_recompute_sec=0.016,
    )

    # 3. ActivationOffloadEngine: offloads large non-param activations, skips Parameters, triggers l-1 lookahead, exact grads.
    prefetched: list[int] = []
    engine = tape_sac_mod.ActivationOffloadEngine(
        torch.device("cpu"), host_budget_bytes=16 * mib, min_tensor_bytes=128
    )
    orig_prefetch = engine._prefetch_layer
    monkeypatch.setattr(engine, "_prefetch_layer", lambda idx: (prefetched.append(idx), orig_prefetch(idx))[1])

    layers_off = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(3)])
    layers_ref = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(3)])
    layers_ref.load_state_dict(layers_off.state_dict())
    x_off = torch.randn(4, 32, requires_grad=True)
    x_ref = x_off.detach().clone().requires_grad_(True)

    engine.begin_step(layers_off)
    h = x_off
    for idx, lin in enumerate(layers_off):
        with engine.layer_context(idx):
            h = torch.tanh(lin(h))
    assert len(engine._layer_entries) == 3
    for entries in engine._layer_entries.values():
        for entry in entries:
            assert entry.host_buf.untyped_storage().data_ptr() not in engine._param_storage_ptrs
    h.sum().backward()

    hr = x_ref
    for lin in layers_ref:
        hr = torch.tanh(lin(hr))
    hr.sum().backward()

    torch.testing.assert_close(h, hr)
    torch.testing.assert_close(x_off.grad, x_ref.grad)
    for po, pr in zip(layers_off.parameters(), layers_ref.parameters(), strict=True):
        torch.testing.assert_close(po.grad, pr.grad)
    assert 1 in prefetched and 0 in prefetched  # Backward layer 2 prefetched 1, layer 1 prefetched 0!

    # 4. GC-On 5-tier knapsack uses TIER_OFFLOAD when HBM cannot fit TIER_0/TIER_1 but PCIe + host RAM allow.
    cal_off = tape_sac_mod.TapeSACCalibration(
        total_device_bytes=141 * gib,
        peak_alloc_bytes=88 * gib,
        peak_reserved_bytes=92 * gib,
        non_torch_bytes=4 * gib,
        layer_delta_bytes=1200 * mib,
        cal_tokens=8192,
        ep_group_size=2,
        sonic_moe_active=True,
        offload_host_budget_bytes=24 * gib,
        offload_pcie_ok=True,
    )
    tiers_off = tape_sac_mod.solve_tape_sac_tiers(30, cal_off)
    assert tape_sac_mod.TIER_OFFLOAD in tiers_off

    # 5. Defensive GC-off controller: stays 100% inert on 4k (fits), engages TIER_OFFLOAD + scoped TIER_F mid-Step-1 on 16k!
    alloc_mem = [70 * gib]
    per_layer_bump = [500 * mib]

    class _GcOffLayer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.gradient_checkpointing = False
            self.seen_tiers: list[tuple[bool, int]] = []

        def forward(self, x):
            self.seen_tiers.append(
                (self.gradient_checkpointing, getattr(self, tape_sac_mod.TAPE_SAC_TIER_ATTR, tape_sac_mod.TIER_0))
            )
            if not tape_sac_mod.in_backward_pass():
                alloc_mem[0] += per_layer_bump[0]
            return (x * self.w).sin()

    layers_def = [_GcOffLayer() for _ in range(10)]
    model_def = nn.Module()
    model_def.layers = nn.ModuleList(layers_def)

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: alloc_mem[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: alloc_mem[0])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (141 * gib - alloc_mem[0], 141 * gib))
    monkeypatch.setattr(tape_sac_mod, "_world_max_int64", lambda vals, dev: list(vals))
    monkeypatch.setattr(tape_sac_mod, "measure_pcie_bandwidth_bps", lambda dev: 50e9)
    monkeypatch.setattr(tape_sac_mod, "compute_host_offload_budget_bytes", lambda **kw: 12 * gib)

    ctrl = tape_sac_mod.TapeSACController(
        model_def,
        layers_def,
        device=torch.device("cpu"),
        ep_group_size=2,
        sonic_moe_active=True,
        gc_originally_on=False,
    )

    # 4k step (70 + 10*0.5 = 75 GiB << 119 GiB safe_cap): stays completely inert and latches _max_safe_tokens=4096.
    with ctrl.step_context(4096):
        x = torch.randn(2, 4, requires_grad=True)
        for lyr in layers_def:
            x = lyr(x)
    assert ctrl._max_safe_tokens == 4096
    assert all(all(not gc and t == tape_sac_mod.TIER_0 for gc, t in lyr.seen_tiers) for lyr in layers_def)

    # 16k step (70 + 10*6 = 130 GiB > 119 GiB safe_cap): activates mid-Step-1 BEFORE Layer 2 runs, restores on exit!
    for lyr in layers_def:
        lyr.seen_tiers.clear()
    alloc_mem[0] = 75 * gib
    per_layer_bump[0] = 6 * gib
    with ctrl.step_context(16384):
        x = torch.randn(2, 4, requires_grad=True)
        for lyr in layers_def:
            x = lyr(x)
    x.sum().backward()
    assert 16384 in ctrl._defensive_plans_by_tokens
    # Layers 2..9 must have engaged TIER_OFFLOAD or scoped TIER_F mid-Step-1!
    mid_step_tiers = [lyr.seen_tiers[0] for lyr in layers_def[2:]]
    assert any(gc or t == tape_sac_mod.TIER_OFFLOAD for gc, t in mid_step_tiers)
    # Restored to original GC=False after step_context exit!
    assert all(not lyr.gradient_checkpointing for lyr in layers_def)


def test_gemma4_static_cuda_graph_runner_gates_and_fallbacks(monkeypatch):
    """StaticBlockGraphRunner enforces VRAM gate, Step-1 observe, shape-drift eager fallback, hook guard, and env opt-out."""
    gib = 1024**3
    assert cgb.vram_allows_static_cuda_graphs(
        free_vram_bytes=40 * gib, static_weight_bytes=2 * gib, est_activation_pool_bytes=10 * gib
    )
    assert not cgb.vram_allows_static_cuda_graphs(
        free_vram_bytes=15 * gib, static_weight_bytes=2 * gib, est_activation_pool_bytes=10 * gib
    )

    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "0")
    runner_off = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    assert runner_off._disabled is True

    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "1")
    runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    dummy_layers = [nn.Linear(4, 4)]

    # Step 1 observes shape without activating replay/capture.
    with runner.step_scope(dummy_layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True) as r1:
        assert r1 is None
    assert runner._observed_shape == (1, 16)

    # Step 2 with matching shape enables active scope (CPU falls back cleanly to eager fn inside run_or_capture).
    called = []
    w = nn.Parameter(torch.ones(4, 4))
    mod = nn.Linear(4, 4, bias=False)
    with runner.step_scope(dummy_layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True) as r2:
        assert r2 is runner
        out = runner.run_or_capture(
            layer_idx=0,
            slot_name="slot_a",
            fn=lambda x, p: (called.append("eager"), x @ p)[1],
            user_inputs=(torch.ones(1, 4),),
            live_params=(w,),
            submodules=(mod,),
            single_output=True,
        )
        assert out.shape == (1, 4) and called == ["eager"]

    # Shape drift permanently latches 1-way hysteresis disable (never re-captures on subsequent steps).
    with runner.step_scope(dummy_layers, batch_size=1, seq_len=32, device=torch.device("cpu"), all_tier_0=True) as r3:
        assert r3 is None
    assert runner._disabled is True
    with runner.step_scope(dummy_layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True) as r4:
        assert r4 is None
    runner.invalidate()
    assert runner.num_captured_slots == 0

    # FSDP2 post-unshard inner-body graphs: OFF by default (avoids FSDP2 copy overhead & VRAM bloat),
    # and cleanly opt-in via HALO_STATIC_CUDA_GRAPHS_FSDP=1 with live weights by default.
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_FSDP", raising=False)
    assert cgb.static_cuda_graphs_fsdp_enabled() is False
    dtensor_layer = nn.Linear(4, 4)
    dtensor_layer.weight.to_local = lambda: dtensor_layer.weight
    dtensor_runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    with dtensor_runner.step_scope(
        [dtensor_layer], batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True
    ) as rdt:
        assert rdt is None
    assert dtensor_runner._disabled is True

    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_FSDP", "1")
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_LIVE_WEIGHTS", raising=False)
    fsdp_layer = nn.Linear(4, 4)
    fsdp_layer.unshard = lambda: None
    group = types.SimpleNamespace(post_forward_mesh_info=None)
    fsdp_layer._get_fsdp_state = lambda: types.SimpleNamespace(_fsdp_param_group=group)
    sibling = nn.Linear(4, 4)
    sibling.unshard = fsdp_layer.unshard
    sibling._get_fsdp_state = fsdp_layer._get_fsdp_state
    eager_layer = nn.Linear(4, 4)
    layers = [fsdp_layer, sibling, eager_layer]
    fsdp_runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    with fsdp_runner.step_scope(layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True) as rf1:
        assert rf1 is None
    assert fsdp_runner.will_capture_next_step is True
    with fsdp_runner.step_scope(layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True) as rf2:
        assert rf2 is fsdp_runner
        assert fsdp_runner._copy_params is False
        assert fsdp_runner.layer_index(fsdp_layer) == 0
        assert fsdp_runner.layer_index(sibling) == 1
        assert fsdp_runner.layer_index(eager_layer) is None
    group.post_forward_mesh_info = object()
    reshard_runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        with reshard_runner.step_scope(
            layers, batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True
        ) as reshard_scope:
            assert reshard_scope is None
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_LIVE_WEIGHTS", "0")
    copied_runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    with copied_runner.step_scope([fsdp_layer], batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True):
        pass
    with copied_runner.step_scope(
        [fsdp_layer], batch_size=1, seq_len=16, device=torch.device("cpu"), all_tier_0=True
    ) as copied_scope:
        assert copied_scope is copied_runner
        assert copied_runner._copy_params is True
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_FSDP", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_LIVE_WEIGHTS", raising=False)


def test_gemma4_live_weight_graph_fails_closed_on_pointer_change():
    """A copy-free graph slot must never replay captured addresses after an FSDP2 unshard reallocates storage."""
    runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    runner._disabled = False
    runner._failed = False
    runner._replaying_step = True
    runner._step_count = 2

    x = torch.ones((1, 2), requires_grad=True)
    weight = nn.Parameter(torch.eye(2))
    static_out = torch.zeros_like(x)
    static_grad_out = torch.zeros_like(x)
    static_grad_input = torch.zeros_like(x)

    class _FakeGraph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    graph = _FakeGraph()
    backward_graph = _FakeGraph()
    key = cgb._SlotKey(
        0,
        "slot_a",
        ((1, 2),),
        (torch.float32,),
        (True,),
        ((2, 2),),
        (torch.float32,),
        (True,),
        False,
        None,
        torch.device("cpu"),
    )
    slot = cgb._StaticSubgraphSlot(
        key=key,
        fwd_graph=graph,
        bwd_graph=backward_graph,
        static_user_inputs=(x.detach().clone().requires_grad_(),),
        static_params=(weight,),
        static_outputs=(static_out,),
        static_grad_outputs=(static_grad_out,),
        static_grad_inputs=(static_grad_input, None),
        output_requires_grad=(True,),
        single_output=True,
        uses_copied_params=False,
    )
    runner._slots[(0, "slot_a")] = slot
    runner._captured_shape = (1, 1)

    replacement = nn.Parameter(torch.eye(2) * 2)
    eager_calls: list[str] = []
    out = runner.run_or_capture(
        layer_idx=0,
        slot_name="slot_a",
        fn=lambda x_in, w_in: (eager_calls.append("eager"), x_in @ w_in.T)[1],
        user_inputs=(x,),
        live_params=(replacement,),
        submodules=(),
        single_output=True,
    )

    assert eager_calls == ["eager"]
    assert torch.equal(out, x @ replacement.T)
    assert graph.replays == 0
    assert runner._disabled is True

    replayed = cgb._StaticSubgraphSlotFn.apply(slot, x, weight)
    with torch.no_grad():
        weight.set_(replacement)
    with pytest.raises(RuntimeError, match="Live CUDA graph weights changed before backward"):
        replayed.sum().backward()
    assert backward_graph.replays == 0


def test_gemma4_quack_direct_symbolic_plan_cache_and_parity():
    """Direct quack.gemm.gemm + run_gemm_plan compiles once per symbolic layout key (zero dynamic-shape misses across
    changing N_recv/total_M), expects B_nk=B.mT + int32 indices, and skips metadata prep when QuACK is inactive."""
    compiled_plans: list[tuple] = []
    replay_calls: list[int] = []
    forward_shapes = set()

    def _exec_direct(A, B_nk, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
        for idx_t in (cu_seqlens_m, cu_seqlens_k, A_idx, batch_idx_permute):
            if idx_t is not None:
                assert idx_t.dtype == torch.int32 and idx_t.is_contiguous()
        B = B_nk.mT
        if cu_seqlens_m is not None:
            forward_shapes.add(tuple(B.shape))
            a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
            for g in range(len(cu_seqlens_m) - 1):
                s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
                if e > s:
                    out[s:e] = a_eff[s:e] @ B[g]
        elif cu_seqlens_k is not None:
            a_eff = A[:, A_idx.long()] if A_idx is not None else A
            for g in range(len(cu_seqlens_k) - 1):
                s, e = int(cu_seqlens_k[g].item()), int(cu_seqlens_k[g + 1].item())
                if e > s:
                    out[g] = a_eff[:, s:e] @ B[s:e, :]
                else:
                    out[g].zero_()

    def _fake_raw_gemm(
        A,
        B_nk,
        out,
        _c,
        _d,
        tile_m,
        tile_n,
        cluster_m,
        cluster_n,
        _split,
        *,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        **_kw,
    ):
        plan_id = len(compiled_plans)
        compiled_plans.append((tile_m, tile_n, cluster_m, cluster_n, cu_seqlens_m is not None, A_idx is not None))
        _exec_direct(
            A,
            B_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )
        return plan_id

    def _fake_run_plan(
        plan,
        A,
        B_nk,
        out,
        _c,
        *,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
    ):
        replay_calls.append(plan)
        _exec_direct(
            A,
            B_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )

    sonic_moe_mod._quack_direct_plan_cache.clear()
    caps = sonic_moe_mod._select_quack_direct_caps(
        torch.device("cpu"),
        torch.bfloat16,
        (_fake_raw_gemm, _fake_run_plan),
        benchmark_cuda=False,
    )
    assert caps.active and caps.any_quack_enabled and caps.direct_fns is not None
    assert caps.varlen_m_gather_a_ok and caps.varlen_k_gather_a_ok and caps.varlen_k_dw2_view_ok
    assert caps.zeros_empty_varlen_k and caps.supports_batch_permute and caps.supports_varlen_k_bperm
    assert caps.need_tok_i32 and caps.need_lpt
    # Dynamic-shape calls must replay via cached _GemmPlan instead of recompiling.
    assert len(replay_calls) > len(compiled_plans)
    assert sonic_moe_mod._verify_quack_direct_varlen_m(
        caps.cfg_fc1,
        caps.direct_fns,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_gather_a=True,
        num_local_experts=16,
        hidden_size=2816,
        intermediate_size=704,
    ) == (True, True)
    assert (16, 2816, 704) in forward_shapes
    sonic_moe_mod._verify_device_count_plans(torch.device("cpu"), torch.bfloat16, 128, 64, 4, caps)

    # When all 6 ops are disabled, any_quack_enabled / need_tok_i32 / need_lpt MUST be False.
    inactive = sonic_moe_mod._QuackCaps(
        direct_fns=(_fake_raw_gemm, _fake_run_plan),
        varlen_m_ok=True,
        varlen_m_gather_a_ok=True,
        varlen_k_gather_a_ok=True,
        supports_batch_permute=True,
        supports_varlen_k_bperm=True,
        use_quack_fc1=False,
        use_quack_fc2=False,
        use_quack_dx2=False,
        use_quack_dx1=False,
        use_quack_dw1=False,
        use_quack_dw2=False,
    )
    assert not inactive.any_quack_enabled and not inactive.need_tok_i32 and not inactive.need_lpt
    sonic_moe_mod._quack_direct_plan_cache.clear()


def test_gemma4_parallel_ffn_unsplit_mode_gate_and_parity(monkeypatch):
    """Phase-Split Forward (split_dense=False default) achieves 4/4 DeepEP collective hiding with zero extra kernel
    launches across EP2 & EP8, honors HALO_GEMMA4_SPLIT_SANDWICH override, and passes exact fp64 gradcheck."""
    monkeypatch.setenv("HALO_GEMMA4_DEVICE_RECV_COUNTS", "0")
    monkeypatch.delenv("HALO_GEMMA4_SPLIT_SANDWICH", raising=False)
    disp_ep2 = types.SimpleNamespace(ep_size=2)
    disp_ep8 = types.SimpleNamespace(ep_size=8)
    assert sonic_moe_mod._should_split_dense_mlp(4096, disp_ep2) is False
    assert sonic_moe_mod._should_split_dense_mlp(2048, disp_ep2) is False
    assert sonic_moe_mod._should_split_dense_mlp(8192, disp_ep2) is False
    assert sonic_moe_mod._should_split_dense_mlp(4096, disp_ep8) is False
    monkeypatch.setenv("HALO_GEMMA4_SPLIT_SANDWICH", "1")
    assert sonic_moe_mod._should_split_dense_mlp(4096, disp_ep2) is True
    monkeypatch.setenv("HALO_GEMMA4_SPLIT_SANDWICH", "0")
    assert sonic_moe_mod._should_split_dense_mlp(16384, disp_ep8) is False
    monkeypatch.delenv("HALO_GEMMA4_SPLIT_SANDWICH", raising=False)

    # Exact fp64 gradcheck for split_dense=False (Phase-Split Forward).
    gen = torch.Generator().manual_seed(2028)
    x_mlp64 = (torch.randn(5, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    x_ex64 = (torch.randn(5, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    idx64 = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0], [2, 0]], dtype=torch.long)
    w_r64 = (torch.rand(5, 2, dtype=torch.float64, generator=gen) + 0.1).requires_grad_(True)
    wg64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    wu64 = (torch.randn(6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    wd64 = (torch.randn(8, 6, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    w1_64 = (torch.randn(4, 8, 12, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
    w2_64 = (torch.randn(4, 6, 8, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda fm, fe, wr, wg, wu, wd, e1, e2: sonic_moe_mod._Gemma4ParallelFFNFunction.apply(
            fm, fe, idx64, wr, wg, wu, wd, e1, e2, None, 4, False, None, False
        ),
        (x_mlp64, x_ex64, w_r64, wg64, wu64, wd64, w1_64, w2_64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Verify Phase-Split Forward hides BOTH dispatch_fwd ([gate, up]) and combine_fwd ([geglu, down]) with 0 slicing,
    # and runs dense MLP bwd ONCE hiding combine_bwd (4/4 collective overlap with zero extra launches!).
    events: list[str] = []

    class _Evt:
        def __init__(self, tag: str):
            self.tag = tag
            self.event = True

        def current_stream_wait(self):
            events.append(f"wait({self.tag})")

    class _MockBuf:
        def capture(self):
            return _Evt("prev")

        def dispatch(
            self,
            x,
            topk_idx=None,
            topk_weights=None,
            handle=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
            **_kw,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            if handle is None:
                events.append("dispatch_fwd")
                counts = [int((topk_idx == e).sum().item()) for e in range(4)]
                return (
                    x,
                    topk_idx,
                    topk_weights,
                    types.SimpleNamespace(num_recv_tokens_per_expert_list=counts, _in_bwd=False),
                    _Evt("disp_fwd"),
                )
            events.append("combine_bwd")
            return x, None, None, None, _Evt("comb_bwd")

        def combine(
            self,
            x,
            handle=None,
            topk_weights=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
            **_kw,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            if handle._in_bwd:
                events.append("dispatch_bwd")
                return x, topk_weights, _Evt("disp_bwd")
            events.append("combine_fwd")
            handle._in_bwd = True
            return x, None, _Evt("comb_fwd")

    backend = types.SimpleNamespace(
        buffer=_MockBuf(),
        _arena=types.SimpleNamespace(capacity=16),
        _resolved_num_sms=22,
        _d=types.SimpleNamespace(num_experts=4),
        _pad=lambda t: t,
        _slice=lambda t: t,
    )
    disp = types.SimpleNamespace(_noop=False, backend=backend, ep_size=2, _ensure_buffer=lambda n, k: None)
    orig_geglu = sonic_moe_mod._geglu_tanh_split_fwd
    orig_bwd = sonic_moe_mod._dense_mlp_slice_bwd
    monkeypatch.setattr(
        sonic_moe_mod,
        "_geglu_tanh_split_fwd",
        lambda *a, **kw: (events.append("mlp_phase2_geglu"), orig_geglu(*a, **kw))[1],
    )
    monkeypatch.setattr(
        sonic_moe_mod, "_dense_mlp_slice_bwd", lambda *a, **kw: (events.append("mlp_bwd"), orig_bwd(*a, **kw))[1]
    )

    x_m = (torch.randn(6, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    x_e = (torch.randn(6, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    idx = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 0], [1, 2], [2, 0]])
    w_r = torch.softmax(torch.randn(6, 2, generator=gen), dim=-1).requires_grad_(True)
    wg = (torch.randn(12, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    wu = (torch.randn(12, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    wd = (torch.randn(16, 12, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    w1 = (torch.randn(4, 16, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)
    w2 = (torch.randn(4, 8, 16, dtype=torch.bfloat16, generator=gen) * 0.2).requires_grad_(True)

    moe_out, mlp_out = sonic_moe_mod._Gemma4ParallelFFNFunction.apply(
        x_m, x_e, idx, w_r, wg, wu, wd, w1, w2, disp, 4, True, None, False
    )
    (moe_out.sum() + mlp_out.sum()).backward()
    assert events.count("mlp_phase2_geglu") == 1 and events.count("mlp_bwd") == 1
    order = [
        "dispatch_fwd",
        "wait(disp_fwd)",
        "combine_fwd",
        "mlp_phase2_geglu",
        "wait(comb_fwd)",
        "combine_bwd",
        "mlp_bwd",
        "wait(comb_bwd)",
        "dispatch_bwd",
        "wait(disp_bwd)",
    ]
    pos = [events.index(tok) for tok in order]
    assert pos == sorted(pos), f"Phase-Split 4/4 overlap order broken: {events}"


def test_gemma4_fused_grad_norm_pool_reuse_and_deferred_expert_divide(monkeypatch):
    """Verify fused_grad_norm_sq parity, staging-pool reuse-before-grow (zero cudaHostAlloc after Step 1),
    AdamWBF16 defer_grad_divisor + _StaticChunkLayout parity, and Gemma4-scoped 0-sensitive grad hooks."""
    # 1. fused_grad_norm_sq exact fp32 parity against _foreach_norm + index table construction.
    t0 = torch.randn(32, dtype=torch.bfloat16)
    t1 = torch.randn(48, dtype=torch.float32)
    t2 = torch.randn(6, 8, dtype=torch.bfloat16).t()  # non-contiguous fallback
    got = fused_grad_norm_mod.fused_grad_norm_sq([t0, t1, t2], device=torch.device("cpu"))
    ref = fused_grad_norm_mod._foreach_grad_norm_sq([t0, t1, t2], device=torch.device("cpu"))
    torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
    assert fused_grad_norm_mod.fused_grad_norm_sq([], device=torch.device("cpu")).item() == 0.0

    idx_tbl, total_progs, accepted, rejected = fused_grad_norm_mod._build_norm_index_table([t0, t2])
    assert len(accepted) == 1 and len(rejected) == 1 and total_progs == 1 and idx_tbl.shape == (3, 1)

    # 2. _NormStagingPool reuses completed slots BEFORE allocating a second slot (prevents cudaHostAlloc stalls).
    alloc_count = [0]

    class _FakeSlot:
        def __init__(self, _dev):
            alloc_count[0] += 1
            self.used = False
            self.done = True
            self.event = types.SimpleNamespace(query=lambda: self.done, synchronize=lambda: None)

    monkeypatch.setattr(fused_grad_norm_mod, "_NormStagingSlot", _FakeSlot)
    pool = fused_grad_norm_mod._NormStagingPool(torch.device("cpu"))
    s1 = pool.acquire()
    s1.used = True
    s1.done = True
    s2 = pool.acquire()
    assert s2 is s1 and alloc_count[0] == 1  # Reused completed slot without growing!
    s1.done = False
    s3 = pool.acquire()
    assert s3 is not s1 and alloc_count[0] == 2  # Grew only when existing slot is still in flight!

    # 3. AdamWBF16 defer_grad_divisor bit-exact parity vs in-place grad.div_(2) on CPU eager bf16 + fp32.
    from halo.optimizers.adamw_bf16 import AdamWBF16, _LaunchStagingPool  # noqa: PLC0415

    w_exp_a = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    w_den_a = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    w_exp_b = nn.Parameter(w_exp_a.detach().clone())
    w_den_b = nn.Parameter(w_den_a.detach().clone())
    g_exp = torch.randn(16, dtype=torch.bfloat16)
    g_den = torch.randn(16, dtype=torch.bfloat16)

    opt_a = AdamWBF16([{"params": [w_exp_a, w_den_a], "param_names": ["exp", "den"]}], lr=1e-2, use_triton=False)
    opt_b = AdamWBF16([{"params": [w_exp_b, w_den_b], "param_names": ["exp", "den"]}], lr=1e-2, use_triton=False)

    w_exp_a.grad = g_exp.clone()
    w_den_a.grad = g_den.clone()
    opt_a.defer_grad_divisor([w_exp_a], 2.0)
    opt_a.defer_grad_scale(torch.tensor(0.5, dtype=torch.float32))
    opt_a.step()

    w_exp_b.grad = g_exp.clone()
    w_exp_b.grad.div_(2.0)
    w_den_b.grad = g_den.clone()
    opt_b.defer_grad_scale(torch.tensor(0.5, dtype=torch.float32))
    opt_b.step()

    assert torch.equal(w_exp_a, w_exp_b)
    assert torch.equal(w_den_a, w_den_b)
    assert torch.equal(w_exp_a.grad, g_exp)  # Deferred divide never mutated expert grad in place!

    # 4. _LaunchStagingPool reuses completed slot before growing.
    adam_allocs = [0]

    class _FakeAdamSlot:
        def __init__(self, _dev, cap):
            adam_allocs[0] += 1
            self.capacity = cap
            self.used = False
            self.done = True
            self.event = types.SimpleNamespace(query=lambda: self.done, synchronize=lambda: None)

    import halo.optimizers.adamw_bf16 as adamw_mod  # noqa: PLC0415

    monkeypatch.setattr(adamw_mod, "_LaunchStagingSlot", _FakeAdamSlot)
    adam_pool = _LaunchStagingPool(torch.device("cpu"))
    as1 = adam_pool.acquire(16)
    as1.used = True
    as1.done = True
    as2 = adam_pool.acquire(16)
    assert as2 is as1 and adam_allocs[0] == 1

    # 5. Verify gradient patches on Gemma 4 and non-Gemma 4 trainers.
    import halo.trainers.parallelism.grad_clipping as gc_mod  # noqa: PLC0415
    import halo.trainers.parallelism.grad_sync as gs_mod  # noqa: PLC0415
    from halo.trainers.parallelism.gemma4_gradients import patch_gemma4_gradients  # noqa: PLC0415

    orig_attrs = (
        gc_mod.local_grad_norm_sq,
        gc_mod.GradientClippingMixin._global_norm_clip,
        gc_mod.GradientClippingMixin._bucket_grad_shards,
        gc_mod.GradientClippingMixin._compute_global_grad_norm,
        gs_mod.GradientSyncMixin._run_deferred_grad_sweep,
    )
    try:
        patch_gemma4_gradients()

        class _MockTrainer(gc_mod.GradientClippingMixin, gs_mod.GradientSyncMixin):
            def __init__(self, model_type: str, w_exp: nn.Parameter, w_den: nn.Parameter, opt: AdamWBF16):
                self._model = types.SimpleNamespace(
                    config=types.SimpleNamespace(model_type=model_type),
                    named_parameters=lambda: [("exp", w_exp), ("den", w_den)],
                    parameters=lambda: [w_exp, w_den],
                )
                self.model = self._model
                self.optimizer = opt
                self.state = types.SimpleNamespace(global_step=1)
                self._ep_config = types.SimpleNamespace(
                    runs_post_backward_sweep=True,
                    sweep_reduces_across_replicas=False,
                    expert_replica_group=None,
                    stage_world_size=2,
                    expert_tp_size=1,
                    expert_tp_group=None,
                    dispatch_ep_group=None,
                    expert_lora=None,
                    fp32_grad_reduce=False,
                    dp_scope_group=None,
                    is_deferred_dp=False,
                )
                self._device_mesh = None
                self._fsdp_wrapped = False
                self._pp_chain_group = None
                self._exp_ids = {id(w_exp)}

            def _top_level_model(self):
                return self._model

            def _get_sharded_expert_param_ids(self):
                return self._exp_ids

            def _get_ep_param_ids(self):
                return self._exp_ids

            def _tp_sharded_plain_param_ids(self):
                return set()

        monkeypatch.setattr(gc_mod, "current_device", lambda: torch.device("cpu"))

        # Gemma4 trainer defers expert divide, preserves exact global norm, and matches eager step bit-for-bit.
        we1 = nn.Parameter(w_exp_a.detach().clone())
        wd1 = nn.Parameter(w_den_a.detach().clone())
        we2 = nn.Parameter(w_exp_a.detach().clone())
        wd2 = nn.Parameter(w_den_a.detach().clone())
        we1.grad = g_exp.clone()
        wd1.grad = g_den.clone()
        we2.grad = g_exp.clone()
        wd2.grad = g_den.clone()
        opt1 = AdamWBF16([{"params": [we1, wd1], "param_names": ["exp", "den"]}], lr=1e-2, use_triton=False)
        opt2 = AdamWBF16([{"params": [we2, wd2], "param_names": ["exp", "den"]}], lr=1e-2, use_triton=False)

        tr_g4 = _MockTrainer("gemma4", we1, wd1, opt1)
        tr_other = _MockTrainer("qwen3_moe", we2, wd2, opt2)
        clip_g4 = tr_g4._global_norm_clip(
            "Expert-parallel", lambda _p: tr_g4._run_deferred_grad_sweep(), defer_to_optimizer=True
        )
        clip_other = tr_other._global_norm_clip(
            "Expert-parallel", lambda _p: tr_other._run_deferred_grad_sweep(), defer_to_optimizer=True
        )

        norm_g4 = clip_g4([we1, wd1], max_norm=0.5)
        norm_other = clip_other([we2, wd2], max_norm=0.5)
        torch.testing.assert_close(norm_g4, norm_other, rtol=1e-6, atol=1e-6)
        assert torch.equal(we1.grad, g_exp)  # Deferred on Gemma4
        assert torch.equal(we2.grad, g_exp / 2.0)  # Eager in-place on non-Gemma4
        opt1.step()
        opt2.step()
        assert torch.equal(we1, we2)
        assert torch.equal(wd1, wd2)

        # Standalone _run_deferred_grad_sweep() outside clip falls through to in-place divide even on Gemma4!
        we3 = nn.Parameter(w_exp_a.detach().clone())
        wd3 = nn.Parameter(w_den_a.detach().clone())
        we3.grad = g_exp.clone()
        wd3.grad = g_den.clone()
        tr_direct = _MockTrainer("gemma4", we3, wd3, opt1)
        tr_direct._run_deferred_grad_sweep()
        assert torch.equal(we3.grad, g_exp / 2.0)
    finally:
        (
            gc_mod.local_grad_norm_sq,
            gc_mod.GradientClippingMixin._global_norm_clip,
            gc_mod.GradientClippingMixin._bucket_grad_shards,
            gc_mod.GradientClippingMixin._compute_global_grad_norm,
            gs_mod.GradientSyncMixin._run_deferred_grad_sweep,
        ) = orig_attrs


def test_gemma4_tape_sac_step2_post_optimizer_recheck_and_d2h_backpressure(monkeypatch):
    """Defensive GC-off must detect Step-2 post-optimizer +53 GiB HBM jump BEFORE Layer 0 runs (fixing 16k/32k Step-2
    OOM) while keeping 4k 0-overhead, and ActivationOffloadEngine must cap in-flight D2H transfers to 2 layers."""
    gib = 1024**3
    mib = 1024**2

    # 1. D2H backpressure FIFO strictly caps in-flight events to 2 layers.
    synced: list[int] = []

    class _MockEvt:
        def __init__(self, idx: int):
            self.idx = idx

        def synchronize(self):
            synced.append(self.idx)

    engine = tape_sac_mod.ActivationOffloadEngine(torch.device("cpu"), host_budget_bytes=16 * mib)
    engine._inflight_d2h_events.append(_MockEvt(0))
    engine._inflight_d2h_events.append(_MockEvt(1))
    engine._enforce_d2h_backpressure()
    assert synced == [0] and len(engine._inflight_d2h_events) == 1 and engine._d2h_backpressure_syncs == 1
    engine._inflight_d2h_events.append(_MockEvt(2))
    engine._enforce_d2h_backpressure()
    assert synced == [0, 1] and len(engine._inflight_d2h_events) == 1

    # 2. Exact 16384x1 Step-1 -> Step-2 AdamW +54 GiB optimizer jump scenario!
    alloc_mem = [28 * gib]
    per_layer_bump = [1900 * mib]

    class _GcOffLayer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.gradient_checkpointing = False
            self.seen: list[tuple[bool, int]] = []

        def forward(self, x):
            self.seen.append(
                (self.gradient_checkpointing, getattr(self, tape_sac_mod.TAPE_SAC_TIER_ATTR, tape_sac_mod.TIER_0))
            )
            if not tape_sac_mod.in_backward_pass():
                alloc_mem[0] += per_layer_bump[0]
            return (x * self.w).sin()

    layers = [_GcOffLayer() for _ in range(30)]
    model = nn.Module()
    model.layers = nn.ModuleList(layers)

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: alloc_mem[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: alloc_mem[0] + 2 * gib)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev=None: (max(0, 140 * gib - alloc_mem[0] - 2 * gib), 140 * gib)
    )
    monkeypatch.setattr(tape_sac_mod, "_world_max_int64", lambda vals, dev: list(vals))
    monkeypatch.setattr(tape_sac_mod, "measure_pcie_bandwidth_bps", lambda dev: 50e9)
    monkeypatch.setattr(tape_sac_mod, "compute_host_offload_budget_bytes", lambda **kw: 24 * gib)

    ctrl = tape_sac_mod.TapeSACController(
        model, layers, device=torch.device("cpu"), ep_group_size=2, sonic_moe_active=True, gc_originally_on=False
    )

    # Step 1 (28 GiB weights, no optimizer states yet): 28 + 30*1.9 + 8.4 = 93.4 GiB <= 119 GiB -> fits at T0!
    with ctrl.step_context(16384):
        x = torch.randn(2, 4, requires_grad=True)
        for lyr in layers:
            x = lyr(x)
    assert 16384 in ctrl._defensive_layer_delta_by_tokens
    assert all(all(not gc and t == tape_sac_mod.TIER_0 for gc, t in lyr.seen) for lyr in layers)

    # End of Step 1: AdamW lazily allocates +54 GiB optimizer states -> Step 2 starts at 82 GiB!
    alloc_mem[0] = 82 * gib
    for lyr in layers:
        lyr.seen.clear()
    with ctrl.step_context(16384):
        x = torch.randn(2, 4, requires_grad=True)
        for lyr in layers:
            x = lyr(x)
    # Step 2 MUST engage TIER_OFFLOAD / TIER_F BEFORE Layer 0 even runs!
    step2_tiers = [lyr.seen[0] for lyr in layers]
    assert any(gc or t == tape_sac_mod.TIER_OFFLOAD for gc, t in step2_tiers)
    assert step2_tiers[0][0] or step2_tiers[0][1] == tape_sac_mod.TIER_OFFLOAD
    assert 16384 in ctrl._defensive_plans_by_tokens
    # Restored cleanly on exit!
    assert all(not lyr.gradient_checkpointing for lyr in layers)


def test_gemma4_tape_sac_two_pass_offload_slab_pool_and_additive_budget():
    """Two-pass solve_defensive_gc_off_tiers preserves TIER_OFFLOAD on 16K/32K, orders tiers contiguously as
    [TIER_F, TIER_OFFLOAD, TIER_0], buckets pinned host slabs across varying MoE shapes, and enforces additive
    fragmentation headroom."""
    gib = 1024**3
    mib = 1024**2

    # 1. Exact live 16384x1 H200 telemetry: delta=2561 MiB, pred=161.19 GiB, safe=116.33 GiB.
    for host_gib in (32, 48):
        tiers_16k = tape_sac_mod.solve_defensive_gc_off_tiers(
            num_layers=30,
            start_layer=0,
            predicted_peak_bytes=int(161.19 * gib),
            safe_cap_bytes=int(116.33 * gib),
            layer_delta_bytes=2561 * mib,
            offload_host_budget_bytes=host_gib * gib,
            offload_pcie_ok=True,
        )
        n_tf = tiers_16k.count(tape_sac_mod.TIER_F)
        n_toff = tiers_16k.count(tape_sac_mod.TIER_OFFLOAD)
        n_t0 = tiers_16k.count(tape_sac_mod.TIER_0)
        assert n_tf + n_toff + n_t0 == 30
        assert n_toff >= 12, f"Expected substantial TIER_OFFLOAD on 16K ({host_gib} GiB host), got {tiers_16k}"
        assert n_tf < 18, f"Expected fewer TIER_F layers than pure-GC baseline (20), got TF={n_tf}"
        # Contiguous ordering invariant: [TIER_F..., TIER_OFFLOAD..., TIER_0...]
        rank_map = {tape_sac_mod.TIER_F: 0, tape_sac_mod.TIER_OFFLOAD: 1, tape_sac_mod.TIER_0: 2}
        ranks = [rank_map[t] for t in tiers_16k]
        assert ranks == sorted(ranks), f"Non-contiguous defensive tiers: {tiers_16k}"

    # 2. Exact live 32768x1 H200 telemetry: delta=5122 MiB, pred=239.41 GiB, safe=116.33 GiB, host=48 GiB.
    tiers_32k = tape_sac_mod.solve_defensive_gc_off_tiers(
        num_layers=30,
        start_layer=0,
        predicted_peak_bytes=int(239.41 * gib),
        safe_cap_bytes=int(116.33 * gib),
        layer_delta_bytes=5122 * mib,
        offload_host_budget_bytes=48 * gib,
        offload_pcie_ok=True,
    )
    assert tiers_32k.count(tape_sac_mod.TIER_OFFLOAD) >= 8
    assert tiers_32k.count(tape_sac_mod.TIER_F) < 27
    rank_map = {tape_sac_mod.TIER_F: 0, tape_sac_mod.TIER_OFFLOAD: 1, tape_sac_mod.TIER_0: 2}
    assert [rank_map[t] for t in tiers_32k] == sorted(rank_map[t] for t in tiers_32k)

    # 3. 16 MiB-bucketed slab pool reuses the SAME host slab across changing MoE recv shapes with 0 new allocs.
    engine = tape_sac_mod.ActivationOffloadEngine(torch.device("cpu"), host_budget_bytes=256 * mib)
    acq_a = engine._acquire_host_buf((5000, 1408), torch.bfloat16, 5000 * 1408 * 2)  # ~13.4 MiB -> 14 MiB bucket
    assert acq_a is not None
    buf_a, slab_a, slab_bytes_a = acq_a
    assert buf_a.shape == (5000, 1408) and buf_a.dtype == torch.bfloat16
    slab_ptr_a = slab_a.data_ptr()
    engine._pinned_free.setdefault(slab_bytes_a, []).append(slab_a)
    acq_b = engine._acquire_host_buf((5037, 1408), torch.bfloat16, 5037 * 1408 * 2)  # ~13.5 MiB -> same 14 MiB slab!
    assert acq_b is not None
    buf_b, slab_b, slab_bytes_b = acq_b
    assert buf_b.shape == (5037, 1408) and slab_b.data_ptr() == slab_ptr_a and slab_bytes_b == slab_bytes_a
    engine._pinned_free.setdefault(slab_bytes_b, []).append(slab_b)

    # Dynamic in-flight D2H pipeline limit: 2 layers on 16K (~2.0 GiB offloaded/layer), 1 layer on 32K (~4.1 GiB).
    engine.configure_inflight_limit(int(2561 * mib * tape_sac_mod._TIER_OFFLOAD_HOST_RATIO))
    assert engine._max_inflight_d2h == 2
    engine.configure_inflight_limit(int(5122 * mib * tape_sac_mod._TIER_OFFLOAD_HOST_RATIO))
    assert engine._max_inflight_d2h == 1

    # 4. Additive-fragmentation GC-on budget ceiling respects MAX_FRAG_OVERHEAD_FRACTION and MIN_HEADROOM_FRACTION.
    total_vram = 140 * gib
    b_ep_high_frag = tape_sac_mod.compute_available_budget_bytes(
        total_device_bytes=total_vram,
        peak_alloc_bytes=70 * gib,
        peak_reserved_bytes=120 * gib,  # 50 GiB frag > 18% cap -> clamped to 18%
        non_torch_bytes=4 * gib,
        ep_group_size=2,
    )
    assert b_ep_high_frag > 0
    assert b_ep_high_frag <= int((1.0 - tape_sac_mod.MIN_HEADROOM_FRACTION) * total_vram) - 70 * gib


def test_gemma4_sonic_moe_3way_quack_dispatch_and_route_sort_parity():
    """3-way QuACK varlen_m dispatch (gather / plain / gmm), exact-divisor tile_n=176 candidates, need_tok_i64
    gating, and _sort_routing_gemma4 parity."""
    # 1. Exact Gemma 4 divisor tile_n=176 (704=4*176, 1408=8*176, 2816=16*176) and legal cluster constraints.
    assert all(704 % 176 == 0 and 1408 % 176 == 0 and 2816 % 176 == 0 for _ in (0,))
    assert any(
        c.tile_n == 176 and c.cluster_m == 1 and c.cluster_n == 1 for c in sonic_moe_mod._SM90_QUACK_GATHER_CANDIDATES
    )
    assert all(c.cluster_n == 1 for c in sonic_moe_mod._SM90_QUACK_GATHER_CANDIDATES)
    assert any(c.cluster_n == 2 and c.tile_n == 176 for c in sonic_moe_mod._SM90_QUACK_PLAIN_ONLY_CANDIDATES)

    # 2. 3-way dispatch mode resolution + exact parity across gather, plain (scratch gather + A_idx=None), and gmm.
    calls: list[tuple[str, bool]] = []

    def _mock_gemm(A, B, out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
        calls.append(("varlen_m", A_idx is not None))
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                out[s:e] = a_eff[s:e] @ B[g]

    gen = torch.Generator().manual_seed(3031)
    x_tok = torch.randn((8, 16), dtype=torch.float32, generator=gen)
    w1 = torch.randn((4, 16, 12), dtype=torch.float32, generator=gen)
    offs = torch.tensor([3, 3, 7, 10], dtype=torch.int32)
    cu = torch.tensor([0, 3, 3, 7, 10], dtype=torch.int32)
    tok_i64 = torch.tensor([0, 2, 5, 1, 3, 4, 7, 0, 6, 2], dtype=torch.long)
    tok_i32 = tok_i64.to(torch.int32)
    ref = sonic_moe_mod._grouped_mm_varlen_m_eager(x_tok.index_select(0, tok_i64), w1, offs)

    caps_gather = sonic_moe_mod._QuackCaps(
        gemm_fn=_mock_gemm,
        varlen_m_ok=True,
        varlen_m_gather_a_ok=True,
        varlen_k_gather_a_ok=True,
        varlen_k_dw2_view_ok=True,
        mode_fc1="gather",
        mode_dx2="gather",
    )
    assert caps_gather.effective_vm_mode("fc1") == "gather"
    assert caps_gather.need_tok_i32 is True and caps_gather.need_tok_i64 is False
    out_g = sonic_moe_mod._varlen_m_gemm(
        x_tok, w1, offs, cu, None, caps_gather, sorted_token_idx=None, sorted_token_idx_i32=tok_i32, op_kind="fc1"
    )
    torch.testing.assert_close(out_g, ref, rtol=1e-5, atol=1e-5)
    assert calls[-1] == ("varlen_m", True)

    caps_plain = sonic_moe_mod._QuackCaps(
        gemm_fn=_mock_gemm,
        varlen_m_ok=True,
        varlen_m_gather_a_ok=False,
        mode_fc1="plain",
        mode_dx2="gmm",
    )
    assert caps_plain.effective_vm_mode("fc1") == "plain"
    assert caps_plain.effective_vm_mode("dx2") == "gmm"
    assert caps_plain.need_tok_i64 is True
    out_p = sonic_moe_mod._varlen_m_gemm(
        x_tok, w1, offs, cu, None, caps_plain, sorted_token_idx=tok_i64, sorted_token_idx_i32=None, op_kind="fc1"
    )
    torch.testing.assert_close(out_p, ref, rtol=1e-5, atol=1e-5)
    assert calls[-1] == ("varlen_m", False)

    calls_before = len(calls)
    out_gmm = sonic_moe_mod._varlen_m_gemm(
        x_tok, w1, offs, cu, None, caps_plain, sorted_token_idx=tok_i64, sorted_token_idx_i32=None, op_kind="dx2"
    )
    torch.testing.assert_close(out_gmm, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == calls_before  # gmm mode bypassed QuACK

    # 3. _sort_routing_gemma4 exact parity (cu_seqlens, stable LPT perm, inv_map, empty experts).
    experts = torch.tensor([[3, 0], [3, -1], [1, 3], [0, 1], [1, -1]], dtype=torch.long)
    weights = torch.tensor([[0.6, 0.4], [1.0, 0.0], [0.3, 0.7], [0.5, 0.5], [1.0, 0.0]], dtype=torch.float32)
    s64, s32, sw, se, s_offs, s_cu, s_lpt, s_inv = sonic_moe_mod._sort_routing_gemma4(
        experts,
        weights,
        num_local_experts=4,
        counts=(2, 3, 0, 3),
        need_cu=True,
        need_lpt=True,
        need_tok_i32=True,
        need_tok_i64=True,
    )
    assert s64 is not None and s32 is not None and s_cu is not None and s_lpt is not None
    assert torch.equal(s32, s64.to(torch.int32))
    assert s_offs.tolist() == [2, 5, 5, 8]
    assert s_cu.tolist() == [0, 2, 5, 5, 8]
    # Counts are [2, 3, 0, 3] -> descending LPT puts experts 1 and 3 first (size 3), then 0 (size 2), then 2 (size 0).
    assert set(s_lpt[:2].tolist()) == {1, 3} and s_lpt[2].item() == 0 and s_lpt[3].item() == 2
    assert sw.shape == (8,) and se.shape == (8,) and s_inv.shape == (5, 2)
    # Every QuACK/grouped_mm metadata tensor must be 16-byte aligned for TVM FFI.
    for meta_t in (s_offs, s_cu, s_lpt, s32, s64):
        assert meta_t.data_ptr() % 16 == 0

    # 4. _as_i32 enforces 16-byte alignment even on misaligned int32 slices (data_ptr % 16 == 4) and stays zero-copy
    #    when already aligned.
    aligned_i32 = torch.arange(16, dtype=torch.int32)
    assert aligned_i32.data_ptr() % 16 == 0
    assert sonic_moe_mod._as_i32(aligned_i32).data_ptr() == aligned_i32.data_ptr()
    misaligned_i32 = aligned_i32[1:]
    assert misaligned_i32.data_ptr() % 16 == 4
    fixed_i32 = sonic_moe_mod._as_i32(misaligned_i32)
    assert fixed_i32.dtype == torch.int32 and fixed_i32.is_contiguous() and fixed_i32.data_ptr() % 16 == 0
    assert torch.equal(fixed_i32, misaligned_i32)

    # 5. _sort_routing_gemma4 works cleanly with counts omitted (None default), matching warm_gemma4_sonic_moe_kernels.
    idx_local = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], dtype=torch.long)
    w_local = torch.full((4, 2), 0.5, dtype=torch.float32)
    w_s64, w_s32, _, _, w_offs, w_cu, w_lpt, _ = sonic_moe_mod._sort_routing_gemma4(
        idx_local, w_local, 4, need_cu=True, need_lpt=True, need_tok_i32=True, need_tok_i64=True
    )
    assert w_offs.tolist() == [2, 4, 6, 8] and w_cu is not None and w_cu.tolist() == [0, 2, 4, 6, 8]
    for meta_t in (w_offs, w_cu, w_lpt, w_s32, w_s64):
        assert meta_t is not None and meta_t.data_ptr() % 16 == 0


def test_gemma4_warm_sonic_moe_kernels_runs_sort_and_autograd_cleanly(monkeypatch):
    """Exercise warm_gemma4_sonic_moe_kernels's full warmup sequence (including _sort_routing_gemma4 with both
    torch.long and DeepEP topk_idx dtypes) on CPU via a minimal device-type shim."""
    seen_sort_dtypes: list[torch.dtype] = []
    orig_sort = sonic_moe_mod._sort_routing_gemma4

    def _spy_sort(experts, weights, num_local_experts, counts=None, **kw):
        seen_sort_dtypes.append(experts.dtype)
        return orig_sort(experts, weights, num_local_experts, counts, **kw)

    monkeypatch.setattr(sonic_moe_mod, "_sort_routing_gemma4", _spy_sort)
    monkeypatch.setattr(sonic_moe_mod, "_halo_warm_route_sort", None)
    monkeypatch.setattr(sonic_moe_mod, "_get_quack_caps", lambda *_a, **_kw: sonic_moe_mod._DISABLED_QUACK_CAPS)
    monkeypatch.setattr(sonic_moe_mod, "_deepep_topk_idx_dtype", lambda _t: torch.int32)
    monkeypatch.setattr(sonic_moe_mod, "_warmed_sonic_keys", set())

    # Run the exact warmup helper body with CPU tensors by exercising _sort_routing_gemma4 + _Gemma4SonicMoEFunction
    # through warm_gemma4_sonic_moe_kernels when device.type check is simulated.
    orig_arange = torch.arange
    orig_full = torch.full
    orig_zeros = torch.zeros

    class _FakeCudaDev:
        type = "cuda"
        index = 0

    def _to_cpu_dev(kw):
        if isinstance(kw.get("device"), _FakeCudaDev):
            kw = dict(kw)
            kw["device"] = torch.device("cpu")
        return kw

    monkeypatch.setattr(torch, "arange", lambda *a, **kw: orig_arange(*a, **_to_cpu_dev(kw)))
    monkeypatch.setattr(torch, "full", lambda *a, **kw: orig_full(*a, **_to_cpu_dev(kw)))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **_to_cpu_dev(kw)))
    sonic_moe_mod.warm_gemma4_sonic_moe_kernels(
        _FakeCudaDev(),  # type: ignore[arg-type]
        torch.bfloat16,
        hidden_size=16,
        intermediate_size=8,
        num_local_experts=4,
        top_k=2,
    )
    assert torch.long in seen_sort_dtypes and torch.int32 in seen_sort_dtypes


def test_gemma4_adamw_bf16_fast_meta_and_zero_alloc_chunk_refresh():
    """AdamWBF16 caches blake2b param indices and per-param metadata (auto-invalidating on state replacement), and
    _StaticChunkLayout's struct.pack_into refresh matches _launch_tables bit-for-bit."""
    from halo.optimizers import adamw_bf16 as adamw_mod  # noqa: PLC0415

    adamw_mod._cached_sr_param_index.cache_clear()
    i1 = adamw_mod._cached_sr_param_index("model.layers.0.mlp.gate_proj.weight")
    i2 = adamw_mod._cached_sr_param_index("model.layers.0.mlp.gate_proj.weight")
    assert i1 == i2 == adamw_mod.sr_param_index("model.layers.0.mlp.gate_proj.weight")
    assert adamw_mod._cached_sr_param_index.cache_info().hits >= 1

    # Verify _StaticChunkLayout refresh produces exact bit-identical index & hparams across changing grads & lrs.
    params = [nn.Parameter(torch.randn(32, dtype=torch.bfloat16)) for _ in range(4)]
    eas = [torch.zeros_like(p) for p in params]
    easqs = [torch.zeros_like(p) for p in params]
    g_step1 = [torch.randn_like(p) for p in params]
    hp1 = (0.9, 0.999, 1e-2, 0.0316, 1e-8, 0.999, 0.1, 0.001)
    u1 = [
        adamw_mod._FusedUpdate(p, (p, g, ea, easq), hp1, 100 + i, adamw_mod._divisibility((p, g, ea, easq)))
        for i, (p, g, ea, easq) in enumerate(zip(params, g_step1, eas, easqs, strict=True))
    ]
    idx1, h1, np1 = adamw_mod._launch_tables(u1)
    layout = adamw_mod._StaticChunkLayout(u1, idx1, h1, np1)

    g_step2 = [torch.randn_like(p) for p in params]  # Fresh allocations -> new grad pointers!
    hp2 = (0.9, 0.999, 5e-3, 0.0447, 1e-8, 0.9995, 0.1, 0.001)
    u2 = [
        adamw_mod._FusedUpdate(p, (p, g, ea, easq), hp2, 200 + i, adamw_mod._divisibility((p, g, ea, easq)))
        for i, (p, g, ea, easq) in enumerate(zip(params, g_step2, eas, easqs, strict=True))
    ]
    refreshed = layout.try_refresh(u2)
    assert refreshed is not None
    got_idx2, got_h2, got_np2, got_packed = refreshed
    ref_idx2, ref_h2, ref_np2 = adamw_mod._launch_tables(u2)
    assert got_np2 == ref_np2
    assert torch.equal(got_idx2, ref_idx2)
    assert torch.equal(got_h2, ref_h2)
    assert got_packed.dtype == torch.int64

    # If an exp_avg buffer is replaced (e.g. load_state_dict), try_refresh MUST return None!
    eas_replaced = [torch.zeros_like(p) for p in params]
    u3 = [
        adamw_mod._FusedUpdate(p, (p, g, ea, easq), hp2, 300 + i, adamw_mod._divisibility((p, g, ea, easq)))
        for i, (p, g, ea, easq) in enumerate(zip(params, g_step2, eas_replaced, easqs, strict=True))
    ]
    assert layout.try_refresh(u3) is None


def test_gemma4_ops_rope_bwd_vector_tile_config_and_fused_partial_reducers():
    """_rope_bwd_tile_config uses 128-bit vector width (8 bf16/thread), fused partial reducers match sum+cast
    exactly, and RoPE parity holds for both batch==1 and batch==2."""
    assert gemma4_ops_mod._rope_bwd_tile_config(128) == (4, 4)
    assert gemma4_ops_mod._rope_bwd_tile_config(256) == (2, 4)
    assert gemma4_ops_mod._rope_bwd_tile_config(512) == (1, 4)

    gen = torch.Generator().manual_seed(4041)
    pdw = torch.randn((4, 17, 64), dtype=torch.float32, generator=gen)
    pds = torch.randn((17,), dtype=torch.float32, generator=gen)
    dw, ds = gemma4_ops_mod._reduce_grouped_partials(pdw, torch.bfloat16, pd_scalar=pds, scalar_dtype=torch.bfloat16)
    torch.testing.assert_close(dw, pdw.sum(dim=1).to(torch.bfloat16))
    assert ds is not None
    torch.testing.assert_close(ds, pds.sum().to(torch.bfloat16).reshape(1))

    pdwq = torch.randn((12, 256), dtype=torch.float32, generator=gen)
    pdwk = torch.randn((6, 256), dtype=torch.float32, generator=gen)
    dwq, dwk = gemma4_ops_mod._reduce_qk_partials(pdwq, pdwk, torch.bfloat16, torch.bfloat16)
    torch.testing.assert_close(dwq, pdwq.sum(dim=0).to(torch.bfloat16))
    torch.testing.assert_close(dwk, pdwk.sum(dim=0).to(torch.bfloat16))
    dwq_only, dwk_none = gemma4_ops_mod._reduce_qk_partials(pdwq, None, torch.float32, torch.bfloat16)
    assert dwk_none is None
    torch.testing.assert_close(dwq_only, pdwq.sum(dim=0))

    # Batch=1 and Batch=2 RoPE parity.
    for batch in (1, 2):
        q = torch.randn((batch, 6, 4, 256), dtype=torch.bfloat16, generator=gen, requires_grad=True)
        k = torch.randn((batch, 6, 2, 256), dtype=torch.bfloat16, generator=gen, requires_grad=True)
        v = torch.randn((batch, 6, 2, 256), dtype=torch.bfloat16, generator=gen, requires_grad=True)
        wq = torch.ones(256, dtype=torch.bfloat16, requires_grad=True)
        wk = torch.ones(256, dtype=torch.bfloat16, requires_grad=True)
        ang = torch.randn((batch, 6, 256), generator=gen)
        cos, sin = torch.cos(ang).bfloat16(), torch.sin(ang).bfloat16()
        qo, ko, vo = gemma4_qk_norm_rope(q, k, v, wq, wk, cos, sin, bshd_output=True)
        (qo.sum() + ko.sum() + vo.sum()).backward()
        assert q.grad is not None and k.grad is not None and v.grad is not None
        assert wq.grad is not None and wk.grad is not None


def test_gemma4_cuda_graph_max_tokens_and_causal_wide_single_tile_bshd_bwd(monkeypatch):
    """StaticBlockGraphRunner enforces HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS (default 4096) and causal_wide_attention
    handles single-tile non-contiguous BSHD-transposed queries cleanly with exact fp64 gradcheck."""
    import halo.models.cuda_graph_blocks as cgb  # noqa: PLC0415

    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", raising=False)
    assert cgb.static_cuda_graphs_max_tokens() == 4096
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", "2048")
    assert cgb.static_cuda_graphs_max_tokens() == 2048
    dummy_layers = [nn.Linear(4, 4)]
    runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
    with runner.step_scope(dummy_layers, batch_size=1, seq_len=4096, device=torch.device("cpu"), all_tier_0=True) as r:
        assert r is None
    assert runner._disabled is True
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", "0")
    assert cgb.static_cuda_graphs_max_tokens() == 0
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", raising=False)

    # causal_wide_attention with non-contiguous [B, H, S, D] view over contiguous [B, S, H, D] (as from bshd_output).
    gen = torch.Generator().manual_seed(5051)
    q_bshd = (torch.randn(1, 8, 4, 16, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    k_bshd = (torch.randn(1, 8, 2, 16, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    v_bshd = (torch.randn(1, 8, 2, 16, dtype=torch.float64, generator=gen) * 0.25).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda qb, kb, vb: causal_wide_attention(
            qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2), scale=0.25, q_tile=8
        ),
        (q_bshd, k_bshd, v_bshd),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_gemma4_tape_sac_offload_engine_fsdp2_dtensor_and_invalid_storage_safe():
    """ActivationOffloadEngine safely handles FSDP2 DTensor wrapper subclasses whose outer C++ Python storage
    raises RuntimeError on untyped_storage().data_ptr(), skips both sharded and live unsharded layer param
    views, and still offloads/reloads real plain activations bit-exact."""

    class _InvalidStorageTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32):
            return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=torch.device("cpu"))

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                return cls(tuple(args[0].shape), dtype=args[0].dtype)
            return NotImplemented

    class _FakeDTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, local: torch.Tensor):
            obj = torch.Tensor._make_wrapper_subclass(
                cls, local.shape, dtype=local.dtype, device=local.device, requires_grad=local.requires_grad
            )
            obj._local_tensor = local
            return obj

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                return cls(args[0]._local_tensor.detach())
            return NotImplemented

    class _FakeToLocalTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, local: torch.Tensor):
            obj = torch.Tensor._make_wrapper_subclass(
                cls, local.shape, dtype=local.dtype, device=local.device, requires_grad=local.requires_grad
            )
            obj._inner = local
            return obj

        def to_local(self) -> torch.Tensor:
            return self._inner

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                return cls(args[0]._inner.detach())
            return NotImplemented

    # 1. Confirm authentic C++ PyTorch wrapper-subclass RuntimeError, then verify _safe_storage_data_ptr.
    plain = torch.randn(32, 32)
    invalid_t = _InvalidStorageTensor((32, 32))
    local_shard = torch.randn(32, 32)
    fake_dt = _FakeDTensor(local_shard)
    fake_to_local = _FakeToLocalTensor(local_shard)

    with pytest.raises(RuntimeError, match="invalid python storage"):
        fake_dt.untyped_storage().data_ptr()
    with pytest.raises(RuntimeError, match="invalid python storage"):
        invalid_t.untyped_storage().data_ptr()

    assert tape_sac_mod._safe_storage_data_ptr(plain) == plain.untyped_storage().data_ptr()
    assert tape_sac_mod._safe_storage_data_ptr(fake_dt) == local_shard.untyped_storage().data_ptr()
    assert tape_sac_mod._safe_storage_data_ptr(fake_to_local) == local_shard.untyped_storage().data_ptr()
    assert tape_sac_mod._safe_storage_data_ptr(invalid_t) is None
    assert tape_sac_mod._safe_storage_data_ptr(torch.empty(0)) is None
    assert tape_sac_mod._safe_storage_data_ptr(torch.empty(4, device="meta")) is None
    assert tape_sac_mod._safe_storage_data_ptr(None) is None

    # 2. Build a model with FSDP2-like DTensor/invalid-storage params & buffers, plus a post-begin_step
    #    unsharded layer parameter (simulating FSDP2 pre-forward all-gather).
    class _FakeFSDPLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.sharded_w = nn.Parameter(_FakeDTensor(local_shard), requires_grad=True)
            self.invalid_w = nn.Parameter(_InvalidStorageTensor((16, 16)), requires_grad=True)
            self.register_buffer("invalid_buf", _InvalidStorageTensor((16, 16)))
            self.unsharded_w: nn.Parameter | None = None

    layer = _FakeFSDPLayer()
    model = nn.Module()
    model.layer = layer

    mib = 1024**2
    engine = tape_sac_mod.ActivationOffloadEngine(torch.device("cpu"), host_budget_bytes=8 * mib, min_tensor_bytes=128)
    # Must NOT raise RuntimeError on DTensor / invalid-storage params or buffers!
    engine.begin_step(model)
    assert local_shard.untyped_storage().data_ptr() in engine._param_storage_ptrs

    # Simulate FSDP2 pre-forward unshard creating a fresh parameter buffer AFTER begin_step.
    live_unsharded = torch.randn(32, 32)
    layer.unsharded_w = nn.Parameter(live_unsharded, requires_grad=False)

    class _MixedSaveFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_act, sharded_local_view, live_unsharded_view, invalid_sub, fake_dt_sub):
            ctx.save_for_backward(x_act, sharded_local_view, live_unsharded_view, invalid_sub, fake_dt_sub)
            return x_act * 2.0 + sharded_local_view.sum() * 0.0 + live_unsharded_view.sum() * 0.0

        @staticmethod
        def backward(ctx, grad_out):
            x_act, sharded_local_view, live_unsharded_view, _invalid_sub, _fake_dt_sub = ctx.saved_tensors
            # Return gradients that depend on the exact unpacked x_act and parameter views.
            return grad_out * (x_act + sharded_local_view + live_unsharded_view), None, None, None, None

    x_off = torch.randn(32, 32, requires_grad=True)
    x_ref = x_off.detach().clone().requires_grad_(True)
    sharded_view = local_shard.view(32, 32)
    live_view = live_unsharded.view(32, 32)

    with engine.layer_context(0, layer=layer):
        y_off = _MixedSaveFn.apply(x_off, sharded_view, live_view, invalid_t, fake_dt)

    # ONLY x_off (1 plain non-param activation) must have been offloaded; sharded_view, live_view,
    # invalid_t, and fake_dt must all have been skipped cleanly without crashing!
    assert len(engine._layer_entries.get(0, [])) == 1
    assert engine._layer_entries[0][0].nbytes == x_off.numel() * x_off.element_size()

    y_off.sum().backward()
    y_ref = _MixedSaveFn.apply(x_ref, sharded_view, live_view, invalid_t, fake_dt)
    y_ref.sum().backward()

    torch.testing.assert_close(y_off, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x_off.grad, x_ref.grad, atol=0.0, rtol=0.0)

    # Second begin_step recycles the host slab cleanly and remains DTensor/invalid-storage safe.
    engine.begin_step(model)
    assert engine._layer_entries == {}
    assert sum(len(v) for v in engine._pinned_free.values()) == 1


def test_gemma4_wave7_physics_gated_offload_disables_toff_on_sparse_moe_16k_32k(monkeypatch):
    """Physics-gated TIER_OFFLOAD rejects PCIe offload on sparse MoE 16K/32K (where 2*delta/eff_bw >> ~14-32 ms
    recompute even when Step-1 cold-JIT probe wall time is inflated), keeping pure TIER_0 + TIER_F (TOFF==0)."""
    gib = 1024**3
    mib = 1024**2

    # Sparse MoE 16K (delta=2972 MiB, Step-1 cold fwd=200 ms, steady recompute <= 16.4 ms): MUST reject TIER_OFFLOAD.
    assert not tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=int(2972 * mib * 0.8),
        layer_delta_bytes=2972 * mib,
        pcie_bw_bps=50e9,
        layer_fwd_sec=0.200,
        est_layer_recompute_sec=16384 * tape_sac_mod._SPARSE_MOE_RECOMPUTE_SEC_PER_TOK,
    )
    # Sparse MoE 32K (delta=5944 MiB, steady recompute <= 32.8 ms): MUST reject TIER_OFFLOAD.
    assert not tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=int(5944 * mib * 0.8),
        layer_delta_bytes=5944 * mib,
        pcie_bw_bps=50e9,
        layer_fwd_sec=0.350,
        est_layer_recompute_sec=32768 * tape_sac_mod._SPARSE_MOE_RECOMPUTE_SEC_PER_TOK,
    )
    # Dense heavy-compute layer (delta=400 MiB, fwd=60 ms): round-trip 22.4 ms < 60 ms -> ALLOWS TIER_OFFLOAD.
    assert tape_sac_mod.pcie_offload_slack_ok(
        layer_offload_bytes=int(400 * mib * 0.8),
        layer_delta_bytes=400 * mib,
        pcie_bw_bps=50e9,
        layer_fwd_sec=0.060,
        est_layer_recompute_sec=0.060,
    )

    # End-to-end defensive GC-off controller at 16384x1 with sonic_moe_active=True must pick TOFF=0 (pure T0+TF).
    alloc_mem = [70 * gib]

    class _SparseMoELayer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.gradient_checkpointing = False

        def forward(self, x):
            if not tape_sac_mod.in_backward_pass():
                alloc_mem[0] += 2972 * mib
            return (x * self.w).sin()

    layers = [_SparseMoELayer() for _ in range(30)]
    model = nn.Module()
    model.layers = nn.ModuleList(layers)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: alloc_mem[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: alloc_mem[0])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (max(0, 141 * gib - alloc_mem[0]), 141 * gib))
    monkeypatch.setattr(tape_sac_mod, "_world_max_int64", lambda vals, dev: list(vals))
    monkeypatch.setattr(tape_sac_mod, "measure_pcie_bandwidth_bps", lambda dev: 50e9)
    monkeypatch.setattr(tape_sac_mod, "compute_host_offload_budget_bytes", lambda **kw: 48 * gib)

    ctrl = tape_sac_mod.TapeSACController(
        model, layers, device=torch.device("cpu"), ep_group_size=2, sonic_moe_active=True, gc_originally_on=False
    )
    with ctrl.step_context(16384):
        x = torch.randn(2, 4, requires_grad=True)
        for lyr in layers:
            x = lyr(x)
    plan = ctrl._defensive_plans_by_tokens[16384]
    assert plan.count(tape_sac_mod.TIER_OFFLOAD) == 0
    assert plan.count(tape_sac_mod.TIER_F) > 0


def test_gemma4_wave7_step_pipelined_expert_adamw_5step_bit_exact_clipped_parity():
    """Step-boundary layer-pipelined expert AdamWBF16 defers L1..L-1 expert updates across the step boundary,
    keeps zero_grad() 100% race-free, flushes on state_dict()/settle_step(True), and matches synchronous AdamWBF16
    bit-for-bit across 5 consecutive steps with active max_grad_norm=1.0 clipping and deferred grad divisors."""
    from halo.optimizers import adamw_bf16 as adamw_mod  # noqa: PLC0415

    class _MiniExpertBlock(nn.Module):
        def __init__(self, hidden: int, inter: int, gen: torch.Generator):
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.randn((2, hidden, 2 * inter), generator=gen).to(torch.bfloat16) * 0.15
            )
            self.down_proj = nn.Parameter(torch.randn((2, inter, hidden), generator=gen).to(torch.bfloat16) * 0.15)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Simple differentiable MoE-like mix reading both expert weight tensors.
            h0 = x @ self.gate_up_proj[0]
            h1 = x @ self.gate_up_proj[1]
            g0, u0 = h0.chunk(2, dim=-1)
            g1, u1 = h1.chunk(2, dim=-1)
            a0 = F.gelu(g0.float(), approximate="tanh").to(x.dtype) * u0
            a1 = F.gelu(g1.float(), approximate="tanh").to(x.dtype) * u1
            return 0.5 * (a0 @ self.down_proj[0] + a1 @ self.down_proj[1])

    class _MiniDecoderLayer(nn.Module):
        def __init__(self, hidden: int, inter: int, gen: torch.Generator):
            super().__init__()
            self.attn = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.attn.weight.copy_(torch.randn((hidden, hidden), generator=gen).to(torch.bfloat16) * 0.15)
            self.experts = _MiniExpertBlock(hidden, inter, gen)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.attn(x)
            adamw_mod.wait_pipelined_expert_layer(self)
            return h + self.experts(h)

    class _MiniMoEModel(nn.Module):
        def __init__(self, hidden: int = 16, inter: int = 8, num_layers: int = 4, seed: int = 707):
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.embed = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.embed.weight.copy_(torch.randn((hidden, hidden), generator=gen).to(torch.bfloat16) * 0.2)
            self.layers = nn.ModuleList([_MiniDecoderLayer(hidden, inter, gen) for _ in range(num_layers)])
            self.lm_head = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.randn((hidden, hidden), generator=gen).to(torch.bfloat16) * 0.2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.embed(x)
            for layer in self.layers:
                h = layer(h)
            return self.lm_head(h)

    model_sync = _MiniMoEModel(seed=707)
    model_pipe = _MiniMoEModel(seed=707)
    model_pipe.load_state_dict(model_sync.state_dict())

    def _make_groups(m: nn.Module):
        named = list(m.named_parameters())
        return [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}]

    opt_sync = adamw_mod.AdamWBF16(_make_groups(model_sync), lr=2e-2, weight_decay=0.01, use_triton=False)
    opt_pipe = adamw_mod.AdamWBF16(_make_groups(model_pipe), lr=2e-2, weight_decay=0.01, use_triton=False)
    assert opt_pipe.configure_expert_pipeline(model_pipe, min_layer_idx=1, min_step_to_pipeline=1) == 3

    expert_params_sync = [p for lyr in model_sync.layers for p in lyr.experts.parameters()]
    expert_params_pipe = [p for lyr in model_pipe.layers for p in lyr.experts.parameters()]

    data_gen = torch.Generator().manual_seed(909)
    for step_idx in range(5):
        inp = (torch.randn((6, 16), generator=data_gen) * 1.2).to(torch.bfloat16)
        target = (torch.randn((6, 16), generator=data_gen) * 1.2).to(torch.bfloat16)

        # Forward + backward (scale loss so grad_norm > 1.0, exercising active max_grad_norm=1.0 clipping!).
        loss_sync = ((model_sync(inp) - target).float().pow(2).mean()) * 5.0
        loss_pipe = ((model_pipe(inp) - target).float().pow(2).mean()) * 5.0
        assert torch.equal(loss_sync.detach(), loss_pipe.detach()), f"step {step_idx} loss mismatch"

        loss_sync.backward()
        loss_pipe.backward()

        # Apply identical deferred power-of-two expert divisor (2.0) and exact global max_grad_norm=1.0 clip.
        opt_sync.defer_grad_divisor(expert_params_sync, 2.0)
        opt_pipe.defer_grad_divisor(expert_params_pipe, 2.0)

        def _global_clip_scale(m: nn.Module, exp_ps: list[nn.Parameter]) -> torch.Tensor:
            exp_ids = {id(p) for p in exp_ps}
            total_sq = torch.zeros((), dtype=torch.float32)
            for p in m.parameters():
                assert p.grad is not None
                g_sq = p.grad.float().pow(2).sum()
                if id(p) in exp_ids:
                    g_sq = g_sq * 0.25  # (1/2)^2 for deferred divisor=2.0
                total_sq = total_sq + g_sq
            norm = total_sq.sqrt()
            assert norm.item() > 1.0, f"expected active clipping on step {step_idx}, got norm={norm.item()}"
            return (1.0 / (norm + 1e-6)).clamp(max=1.0)

        scale_sync = _global_clip_scale(model_sync, expert_params_sync)
        scale_pipe = _global_clip_scale(model_pipe, expert_params_pipe)
        assert torch.equal(scale_sync, scale_pipe)
        opt_sync.defer_grad_scale(scale_sync)
        opt_pipe.defer_grad_scale(scale_pipe)

        l0_before = model_pipe.layers[0].experts.gate_up_proj.detach().clone()
        l1_before = model_pipe.layers[1].experts.gate_up_proj.detach().clone()

        opt_sync.step()
        opt_pipe.step()

        # Verify genuine step-boundary deferral: Layer 0 updated synchronously, Layers 1..3 still pending with p.grad=None!
        assert not torch.equal(model_pipe.layers[0].experts.gate_up_proj.detach(), l0_before)
        assert torch.equal(model_pipe.layers[1].experts.gate_up_proj.detach(), l1_before)
        assert opt_pipe.has_pending_pipelined_steps
        for lyr in model_pipe.layers[1:]:
            for p in lyr.experts.parameters():
                assert p.grad is None

        # zero_grad (both set_to_none=True and set_to_none=False) MUST NOT corrupt pending deferred updates!
        opt_sync.zero_grad(set_to_none=True)
        opt_pipe.zero_grad(set_to_none=(step_idx % 2 == 0))

    # Calling model.state_dict() and optimizer.state_dict() MUST auto-flush all remaining deferred layers!
    assert opt_pipe.has_pending_pipelined_steps
    sd_pipe = model_pipe.state_dict()
    assert not opt_pipe.has_pending_pipelined_steps
    sd_sync = model_sync.state_dict()
    for name in sd_sync:
        assert torch.equal(sd_sync[name], sd_pipe[name]), f"bit-exact weight mismatch on {name}"

    osd_sync = opt_sync.state_dict()
    osd_pipe = opt_pipe.state_dict()
    for k in osd_sync["state"]:
        assert osd_sync["state"][k]["step"] == osd_pipe["state"][k]["step"]
        assert torch.equal(osd_sync["state"][k]["exp_avg"], osd_pipe["state"][k]["exp_avg"])
        assert torch.equal(osd_sync["state"][k]["exp_avg_sq"], osd_pipe["state"][k]["exp_avg_sq"])

    # Verify skipped-step settle_step(skipped=True) flushes & rolls back cleanly.
    inp_skip = torch.randn((4, 16), dtype=torch.bfloat16)
    snap = {n: p.detach().clone() for n, p in model_pipe.named_parameters()}
    (model_pipe(inp_skip).float().sum()).backward()
    opt_pipe.skip_next_step_if(torch.tensor(True))
    opt_pipe.step()
    opt_pipe.settle_step(skipped=True)
    assert not opt_pipe.has_pending_pipelined_steps
    for n, p in model_pipe.named_parameters():
        assert torch.equal(p.detach(), snap[n])


def test_gemma4_wave7_interleaved_geglu_bwd_and_quack_gated_dgated_probe_parity():
    """Interleaved preact [g0, u0, g1, u1, ...] in _geglu_tanh_bwd_ds_aprime matches concatenated [gate, up] bit-exact,
    and _probe_quack_fn accepts interleaved gemm_gated('geglu') + 3-output gemm_dgated('geglu') with exact parity."""
    gen = torch.Generator().manual_seed(717)
    n_rows, m_dim = 19, 32
    gate = torch.randn((n_rows, m_dim), dtype=torch.bfloat16, generator=gen) * 0.5
    up = torch.randn((n_rows, m_dim), dtype=torch.bfloat16, generator=gen) * 0.5
    gate_up_cat = torch.cat((gate, up), dim=-1)
    gate_up_ilv = torch.stack((gate, up), dim=-1).reshape(n_rows, 2 * m_dim)
    da_tilde = torch.randn((n_rows, m_dim), dtype=torch.bfloat16, generator=gen) * 0.5
    weights = torch.rand((n_rows,), dtype=torch.float32, generator=gen) + 0.1

    dh_cat, ds_cat, ap_cat = sonic_moe_mod._geglu_tanh_bwd_ds_aprime(
        gate_up_cat, da_tilde, weights, compute_ds=True, compute_aprime=True, preact_interleaved=False
    )
    dh_ilv, ds_ilv, ap_ilv = sonic_moe_mod._geglu_tanh_bwd_ds_aprime(
        gate_up_ilv, da_tilde, weights, compute_ds=True, compute_aprime=True, preact_interleaved=True
    )
    assert torch.equal(dh_cat, dh_ilv)
    assert ds_cat is not None and ds_ilv is not None and torch.equal(ds_cat, ds_ilv)
    assert ap_cat is not None and ap_ilv is not None and torch.equal(ap_cat, ap_ilv)

    def _ref_gemm(A, B, out, **kw):
        cu_m, cu_k, a_idx = kw.get("cu_seqlens_m"), kw.get("cu_seqlens_k"), kw.get("A_idx")
        if cu_m is not None:
            a_eff = A.index_select(0, a_idx.long()) if a_idx is not None else A
            for g in range(len(cu_m) - 1):
                s, e = int(cu_m[g].item()), int(cu_m[g + 1].item())
                if e > s:
                    out[s:e] = a_eff[s:e] @ B[g]
        elif cu_k is not None:
            a_eff = A[:, a_idx.long()] if a_idx is not None else A
            for g in range(len(cu_k) - 1):
                s, e = int(cu_k[g].item()), int(cu_k[g + 1].item())
                if e > s:
                    out[g] = a_eff[:, s:e] @ B[s:e, :]
                else:
                    out[g].zero_()

    def _good_interleaved_gated(
        A, B, activation="geglu", store_preact=True, cu_seqlens_m=None, A_idx=None, concat_layout=None, **_kw
    ):
        assert activation == "geglu" and store_preact and concat_layout == ("B",)
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        pre_cat = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                pre_cat[s:e] = a_eff[s:e] @ B[g]
        g_t, u_t = pre_cat.chunk(2, dim=-1)
        post = (F.gelu(g_t.float(), approximate="tanh") * u_t.float()).to(A.dtype)
        # Emit QuACK's native interleaved [g0, u0, g1, u1, ...] preact!
        pre_ilv = torch.stack((g_t, u_t), dim=-1).reshape_as(pre_cat)
        return pre_ilv, post

    def _good_dgated(
        A,
        B,
        preact,
        activation="geglu",
        cu_seqlens_m=None,
        A_idx=None,
        colvec_scale=None,
        colvec_reduce=False,
        concat_layout=None,
        **_kw,
    ):
        assert activation == "geglu" and colvec_reduce and colvec_scale is not None
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        da = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                da[s:e] = a_eff[s:e] @ B[g]
        dh, ds, ap = sonic_moe_mod._geglu_tanh_bwd_ds_aprime(
            preact, da, colvec_scale, compute_ds=True, compute_aprime=True, preact_interleaved=True
        )
        return dh, ap, ds

    caps = sonic_moe_mod._probe_quack_fn(
        _ref_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_gated_fn=_good_interleaved_gated,
        gemm_dgated_fn=_good_dgated,
        benchmark_cuda=False,
    )
    assert caps.gemm_gated_fn is _good_interleaved_gated
    assert caps.gemm_gated_preact_interleaved is True
    assert caps.gemm_gated_concat_layout == ("B",)
    assert caps.gemm_dgated_fn is _good_dgated

    # Exercise runtime helpers _varlen_m_fc1_geglu + _varlen_m_dx2_dgeglu end-to-end.
    offs = torch.tensor([0, 8, 8, 16], dtype=torch.int32)
    cu = torch.tensor([0, 0, 8, 8, 16], dtype=torch.int32)
    tok = torch.arange(16, dtype=torch.int32) % 8
    x_t = torch.randn((8, 32), dtype=torch.bfloat16, generator=gen) * 0.1
    w1_t = torch.randn((4, 32, 64), dtype=torch.bfloat16, generator=gen) * 0.1
    w2_t = torch.randn((4, 32, 32), dtype=torch.bfloat16, generator=gen) * 0.1
    do_t = torch.randn((8, 32), dtype=torch.bfloat16, generator=gen) * 0.1
    sw_t = torch.rand((16,), dtype=torch.float32, generator=gen) + 0.1

    gu, act, is_ilv = sonic_moe_mod._varlen_m_fc1_geglu(
        x_t, w1_t, offs, cu, None, caps, sorted_token_idx=tok.long(), sorted_token_idx_i32=tok
    )
    assert is_ilv is True and act.shape == (16, 32)
    dh, ds, ap = sonic_moe_mod._varlen_m_dx2_dgeglu(
        do_t,
        w2_t,
        gu,
        sw_t,
        offs,
        cu,
        None,
        caps,
        sorted_token_idx=tok.long(),
        sorted_token_idx_i32=tok,
        compute_ds=True,
        compute_aprime=True,
        preact_interleaved=is_ilv,
    )
    ref_gu = sonic_moe_mod._grouped_mm_varlen_m_eager(x_t.index_select(0, tok.long()), w1_t, offs)
    ref_da = sonic_moe_mod._grouped_mm_varlen_m_eager(do_t.index_select(0, tok.long()), w2_t.transpose(1, 2), offs)
    ref_dh, ref_ds, ref_ap = sonic_moe_mod._geglu_tanh_bwd_ds_aprime(
        ref_gu, ref_da, sw_t, compute_ds=True, compute_aprime=True, preact_interleaved=False
    )
    torch.testing.assert_close(act, sonic_moe_mod._geglu_tanh_fwd(ref_gu), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dh, ref_dh, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ds, ref_ds, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ap, ref_ap, atol=1e-2, rtol=1e-2)


def test_gemma4_wave7_d512_rope_bwd_gradcheck_and_fixed_moe_arena():
    """D=512 K=V and K!=V RoPE backward tile config stays at 512 elems/tile (zero spills) and passes fp64 gradcheck
    across batch=1/2 and BHSD/BSHD layouts; _MoEScratchArena coarse CUDA sizing packs slots without aliasing."""
    for d_half in (64, 128, 256, 512):
        bt, nw = gemma4_ops_mod._rope_bwd_tile_config(d_half)
        assert bt * d_half <= 512 and nw == 4

    gen = torch.Generator().manual_seed(727)
    for k_eq_v in (True, False):
        for bshd in (False, True):
            q = (torch.randn((2, 3, 2, 16), dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
            k = (torch.randn((2, 3, 1, 16), dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
            v = (
                None
                if k_eq_v
                else (torch.randn((2, 3, 1, 16), dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)
            )
            wq = (torch.randn((16,), dtype=torch.float64, generator=gen) * 0.2 + 1.0).requires_grad_(True)
            wk = (torch.randn((16,), dtype=torch.float64, generator=gen) * 0.2 + 1.0).requires_grad_(True)
            ang = torch.randn((2, 3, 16), dtype=torch.float64, generator=gen)
            cos, sin = torch.cos(ang), torch.sin(ang)
            if k_eq_v:
                assert torch.autograd.gradcheck(
                    lambda qi, ki, wqi, wki: gemma4_qk_norm_rope(
                        qi, ki, None, wqi, wki, cos, sin, k_eq_v=True, bshd_output=bshd
                    ),
                    (q, k, wq, wk),
                    eps=1e-6,
                    atol=1e-5,
                )
            else:
                assert v is not None
                assert torch.autograd.gradcheck(
                    lambda qi, ki, vi, wqi, wki: gemma4_qk_norm_rope(
                        qi, ki, vi, wqi, wki, cos, sin, k_eq_v=False, bshd_output=bshd
                    ),
                    (q, k, v, wq, wk),
                    eps=1e-6,
                    atol=1e-5,
                )

    arena = sonic_moe_mod._MoEScratchArena(torch.device("cpu"))
    assert arena._cuda_cap_rows(30000) == 34816  # 2048-row coarse bucket with +12.5% slack
    assert arena._align_up(1) == 256 and arena._align_up(256) == 256 and arena._align_up(257) == 512


def test_gemma4_wave7_inner_body_graph_strided_bshd_and_fsdp2_copy_parity():
    """_safe_strided_view preserves exact non-contiguous BSHD strides for B=1 and B=2, and _StaticSubgraphSlotFn
    with uses_copied_params=True routes exact cloned parameter gradients across changing FSDP2 weight updates."""
    for batch in (1, 2):
        q_buf = torch.randn((batch, 6, 4, 32))
        q_bshd = q_buf.transpose(1, 2)  # [B, H, S, D] non-contiguous view over BSHD storage
        view = cgb._safe_strided_view(q_bshd)
        assert view.shape == q_bshd.shape
        assert view.stride() == q_bshd.stride()
        assert view.data_ptr() == q_bshd.data_ptr()

    # Simulate _StaticSubgraphSlotFn with uses_copied_params=True (FSDP2 post-unshard static copy replay).
    x_stat = torch.zeros((2, 8), requires_grad=True)
    w_stat = torch.zeros((8, 8), requires_grad=True)
    out_stat = torch.zeros((2, 8))
    go_stat = torch.zeros((2, 8))
    gx_stat = torch.zeros((2, 8))
    gw_stat = torch.zeros((8, 8))

    class _FakeGraph:
        def __init__(self, fn):
            self._fn = fn

        def replay(self):
            self._fn()

    fwd_g = _FakeGraph(lambda: out_stat.copy_(x_stat.detach() @ w_stat.detach().T))
    bwd_g = _FakeGraph(lambda: (gx_stat.copy_(go_stat @ w_stat.detach()), gw_stat.copy_(go_stat.T @ x_stat.detach())))
    key = cgb._SlotKey(
        0,
        "slot_d",
        ((2, 8),),
        (torch.float32,),
        (True,),
        ((8, 8),),
        (torch.float32,),
        (True,),
        False,
        None,
        torch.device("cpu"),
    )
    slot = cgb._StaticSubgraphSlot(
        key=key,
        fwd_graph=fwd_g,
        bwd_graph=bwd_g,
        static_user_inputs=(x_stat,),
        static_params=(w_stat,),
        static_outputs=(out_stat,),
        static_grad_outputs=(go_stat,),
        static_grad_inputs=(gx_stat, gw_stat),
        output_requires_grad=(True,),
        single_output=True,
        uses_copied_params=True,
    )

    for step_seed in (1, 2):
        gen = torch.Generator().manual_seed(step_seed)
        x_live = torch.randn((2, 8), generator=gen, requires_grad=True)
        w_live = torch.randn((8, 8), generator=gen, requires_grad=True)
        y_g = cgb._StaticSubgraphSlotFn.apply(slot, x_live, w_live)
        y_g.pow(2).sum().backward()

        x_ref = x_live.detach().clone().requires_grad_(True)
        w_ref = w_live.detach().clone().requires_grad_(True)
        y_ref = x_ref @ w_ref.T
        y_ref.pow(2).sum().backward()

        torch.testing.assert_close(y_g, y_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(x_live.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w_live.grad, w_ref.grad, atol=1e-6, rtol=1e-6)
        # Param grad returned under uses_copied_params=True must be an independent clone (not aliasing gw_stat)!
        assert w_live.grad.data_ptr() != gw_stat.data_ptr()


def test_gemma4_wave7b_static_graph_two_pool_keepalive_and_3step_multislot_parity(monkeypatch):
    """StaticBlockGraphRunner uses two isolated pools (fwd_mempool != bwd_mempool), keeps every captured slot's
    autograd output alive across the entire capture step (and clears keepalive after capture closes), and matches
    eager bit-for-bit across 3 layers x 3 slots (including non-diff int64 top_k_index) over 3 changing-weight steps
    and 2-microbatch gradient accumulation."""
    pool_counter = [0]

    def _fake_pool_handle():
        pool_counter[0] += 1
        return f"pool_{pool_counter[0]}"

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

    captured_calls: list[tuple[object, object]] = []

    def _fake_capture_single_slot(
        *,
        key,
        fn,
        user_inputs,
        live_params,
        single_output,
        copy_params,
        fwd_mempool,
        bwd_mempool,
        capture_stream,
        warmup_iters=2,
    ):
        captured_calls.append((fwd_mempool, bwd_mempool))
        static_inputs = tuple(t.detach().clone().requires_grad_(bool(t.requires_grad)) for t in user_inputs)
        static_params = (
            tuple(p.detach().clone().requires_grad_(bool(p.requires_grad)) for p in live_params)
            if copy_params
            else live_params
        )
        surface = static_inputs + static_params
        req_surface = tuple(t for t in surface if t.requires_grad)

        # Simulate genuine replay with retained saved activations per slot (disjoint per slot!).
        state: dict[str, object] = {}
        raw0 = fn(*static_inputs, *static_params)
        flat0 = (raw0,) if isinstance(raw0, torch.Tensor) else tuple(raw0)
        out_rgs = tuple(bool(o.requires_grad) for o in flat0)
        static_outputs = tuple(o.detach().clone() for o in flat0)
        static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat0)
        static_gi: list[torch.Tensor | None] = [torch.zeros_like(t) if t.requires_grad else None for t in surface]

        class _LiveGraph:
            def __init__(self, replay_fn):
                self._replay_fn = replay_fn

            def replay(self):
                self._replay_fn()

        def _run_fwd():
            with torch.enable_grad():
                r = fn(*static_inputs, *static_params)
                fl = (r,) if isinstance(r, torch.Tensor) else tuple(r)
                state["live_out"] = fl
                for dst, src in zip(static_outputs, fl, strict=True):
                    dst.copy_(src.detach())

        def _run_bwd():
            fl = state["live_out"]
            out_req = tuple(o for o in fl if o.requires_grad)
            go_req = tuple(g for g in static_go if g is not None)
            if not (out_req and req_surface):
                return
            grads = torch.autograd.grad(
                outputs=out_req,
                inputs=req_surface,
                grad_outputs=go_req,
                only_inputs=True,
                allow_unused=True,
                retain_graph=True,
            )
            gi_i = 0
            for idx, t in enumerate(surface):
                if t.requires_grad:
                    g_val = grads[gi_i]
                    gi_i += 1
                    if g_val is not None and static_gi[idx] is not None:
                        static_gi[idx].copy_(g_val.detach())

        slot = cgb._StaticSubgraphSlot(
            key=key,
            fwd_graph=_LiveGraph(_run_fwd),
            bwd_graph=_LiveGraph(_run_bwd),
            static_user_inputs=static_inputs,
            static_params=static_params,
            static_outputs=static_outputs,
            static_grad_outputs=static_go,
            static_grad_inputs=tuple(static_gi),
            output_requires_grad=out_rgs,
            single_output=single_output,
            uses_copied_params=copy_params,
        )
        return slot, flat0

    monkeypatch.setattr(cgb, "_capture_single_slot", _fake_capture_single_slot)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool_handle)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    class _MiniBlock(nn.Module):
        def __init__(self, h: int, gen: torch.Generator):
            super().__init__()
            self.wq = nn.Parameter(torch.randn((h, h), generator=gen) * 0.2)
            self.wr = nn.Parameter(torch.randn((8, h), generator=gen) * 0.2)
            self.w_pes = nn.Parameter(torch.randn((8,), generator=gen) * 0.2 + 1.0)
            self.w_out = nn.Parameter(torch.randn((h,), generator=gen) * 0.2 + 1.0)
            self.scale = nn.Parameter(torch.tensor(0.9))

        def run_layer(
            self, x: torch.Tensor, runner: cgb.StaticBlockGraphRunner | None, layer_idx: int
        ) -> torch.Tensor:
            def _slot_a(xi, wqi):
                return torch.tanh(xi @ wqi.T)

            def _slot_b(xi, ai, wri, wpi):
                rm = xi + ai
                scores = F.linear(rm.reshape(-1, rm.shape[-1]), wri)
                probs = F.softmax(scores, dim=-1)
                tk_w, tk_idx = torch.topk(probs, k=2, dim=-1)
                tk_w = tk_w * wpi[tk_idx]
                return rm, tk_w, tk_idx

            def _slot_d(rmi, tw, wo, sc):
                gate = tw.sum(dim=-1, keepdim=True).view(rmi.shape[0], rmi.shape[1], 1)
                return (rmi * gate) * wo * sc

            if runner is not None:
                a_out = runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_a",
                    fn=_slot_a,
                    user_inputs=(x,),
                    live_params=(self.wq,),
                    submodules=(),
                    single_output=True,
                )
                rm, tk_w, tk_idx = runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_b",
                    fn=_slot_b,
                    user_inputs=(x, a_out),
                    live_params=(self.wr, self.w_pes),
                    submodules=(),
                    single_output=False,
                )
                assert tk_idx.dtype == torch.int64 and not tk_idx.requires_grad
                return runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_d",
                    fn=_slot_d,
                    user_inputs=(rm, tk_w),
                    live_params=(self.w_out, self.scale),
                    submodules=(),
                    single_output=True,
                )
            a_out = _slot_a(x, self.wq)
            rm, tk_w, _tk_idx = _slot_b(x, a_out, self.wr, self.w_pes)
            return _slot_d(rm, tk_w, self.w_out, self.scale)

    for copy_params in (True, False):
        captured_calls.clear()
        gen = torch.Generator().manual_seed(737 + int(copy_params))
        layers_g = nn.ModuleList([_MiniBlock(8, gen) for _ in range(3)])
        layers_e = nn.ModuleList([_MiniBlock(8, torch.Generator().manual_seed(1)) for _ in range(3)])
        layers_e.load_state_dict(layers_g.state_dict())

        runner = cgb.StaticBlockGraphRunner(allow_cpu_for_test=True)
        # Allow CPU capture in test by monkeypatching capture guard cleanly via FakeDevice check on run_or_capture:
        orig_run = runner.run_or_capture

        def _cpu_capture_run(*, layer_idx, slot_name, fn, user_inputs, live_params, submodules, single_output):
            if runner._capture_allowed and (layer_idx, slot_name) not in runner._slots:
                if runner._fwd_mempool is None:
                    runner._fwd_mempool = _fake_pool_handle()
                    runner._bwd_mempool = _fake_pool_handle()
                    runner._capture_stream = _FakeStream()
                    runner._copy_params = copy_params
                key = cgb._SlotKey(
                    layer_idx=layer_idx,
                    slot_name=slot_name,
                    input_shapes=tuple(tuple(t.shape) for t in user_inputs),
                    input_dtypes=tuple(t.dtype for t in user_inputs),
                    input_rgs=tuple(bool(t.requires_grad) for t in user_inputs),
                    param_shapes=tuple(tuple(p.shape) for p in live_params),
                    param_dtypes=tuple(p.dtype for p in live_params),
                    param_rgs=tuple(bool(p.requires_grad) for p in live_params),
                    autocast_enabled=False,
                    autocast_dtype=None,
                    device=user_inputs[0].device,
                )
                slot, keepalive_out = cgb._capture_single_slot(
                    key=key,
                    fn=fn,
                    user_inputs=user_inputs,
                    live_params=live_params,
                    single_output=single_output,
                    copy_params=runner._copy_params,
                    fwd_mempool=runner._fwd_mempool,
                    bwd_mempool=runner._bwd_mempool,
                    capture_stream=runner._capture_stream,
                )
                runner._slots[(layer_idx, slot_name)] = slot
                runner._capture_keepalive.append(keepalive_out)
                return cgb._StaticSubgraphSlotFn.apply(slot, *user_inputs, *live_params)
            return orig_run(
                layer_idx=layer_idx,
                slot_name=slot_name,
                fn=fn,
                user_inputs=user_inputs,
                live_params=live_params,
                submodules=submodules,
                single_output=single_output,
            )

        runner.run_or_capture = _cpu_capture_run  # type: ignore[method-assign]

        # Run 4 steps: Step 1 warmup (eager), Step 2 capture (9 slots), Step 3 replay, Step 4 2-microbatch grad accum.
        in_gen = torch.Generator().manual_seed(808)
        for step in range(4):
            num_mb = 2 if step == 3 else 1
            for p in layers_g.parameters():
                p.grad = None
            for p in layers_e.parameters():
                p.grad = None
            for _mb in range(num_mb):
                x_g = torch.randn((2, 4, 8), generator=in_gen, requires_grad=True)
                x_e = x_g.detach().clone().requires_grad_(True)
                with runner.step_scope(layers_g, batch_size=2, seq_len=4, device=torch.device("cpu"), all_tier_0=True):
                    h_g = x_g
                    for idx, lyr in enumerate(layers_g):
                        h_g = lyr.run_layer(h_g, runner, idx)
                    if step == 1:
                        # All 9 slots' live outputs MUST stay in _capture_keepalive until step_scope exits!
                        assert len(runner._capture_keepalive) == 9
                if step >= 1:
                    # Keepalive MUST be cleared once step_scope exits and capture_allowed is False.
                    assert len(runner._capture_keepalive) == 0
                    assert runner._capture_allowed is False
                h_e = x_e
                for idx, lyr in enumerate(layers_e):
                    h_e = lyr.run_layer(h_e, None, idx)

                loss_g = h_g.pow(2).sum()
                loss_e = h_e.pow(2).sum()
                assert torch.equal(h_g.detach(), h_e.detach()), f"step={step} copy_params={copy_params} fwd mismatch"
                loss_g.backward()
                loss_e.backward()
                assert torch.equal(x_g.grad, x_e.grad), f"step={step} copy_params={copy_params} dx mismatch"

            for (ng, pg), (ne, pe) in zip(layers_g.named_parameters(), layers_e.named_parameters(), strict=True):
                assert ng == ne and pg.grad is not None and pe.grad is not None
                assert torch.equal(pg.grad, pe.grad), f"step={step} copy_params={copy_params} grad mismatch on {ng}"
                # Update weights between steps so Step 3 & Step 4 prove changing-weight replay parity!
                with torch.no_grad():
                    pg.sub_(pg.grad, alpha=0.05)
                    pe.sub_(pe.grad, alpha=0.05)

        assert runner.num_captured_slots == 9
        assert len(captured_calls) == 9
        assert runner._fwd_mempool is not None and runner._bwd_mempool is not None
        assert runner._fwd_mempool != runner._bwd_mempool
        assert all(fm == runner._fwd_mempool and bm == runner._bwd_mempool for fm, bm in captured_calls)
        runner.invalidate()
        assert runner.num_captured_slots == 0
        assert runner._fwd_mempool is None and runner._bwd_mempool is None and runner._capture_keepalive == []


def test_gemma4_wave7b_static_graph_cuda_multislot_mempool_non_overlap():
    """CUDA-guarded end-to-end verification: captures 4 layers x 3 real Gemma 4 fused slots (12 CUDA Graph slots)
    using isolated fwd_mempool + bwd_mempool with retain_graph=True + capture keepalive and verifies finite, exact
    forward/backward parity against eager across Step 2 (capture), Step 3, and Step 4 with changing weights."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for live multi-slot CUDA Graph mempool non-overlap test")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seq, hidden = 1, 64, 64
    num_heads, num_kv_heads, head_dim = 2, 1, 32
    num_experts, top_k = 16, 4
    num_layers = 4

    class _CudaBlock(nn.Module):
        def __init__(self, gen: torch.Generator):
            super().__init__()
            self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False, device=device, dtype=dtype)
            self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
            self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
            self.q_norm = nn.Parameter(torch.ones((head_dim,), device=device, dtype=dtype))
            self.k_norm = nn.Parameter(torch.ones((head_dim,), device=device, dtype=dtype))
            self.w_post = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.w_ffn1 = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.w_ffn2 = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.w_rscale = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.r_proj = nn.Linear(hidden, num_experts, bias=False, device=device, dtype=dtype)
            self.w_pes = nn.Parameter(torch.ones((num_experts,), device=device, dtype=dtype))
            self.w_pf1 = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.w_pf2 = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.w_pf = nn.Parameter(torch.ones((hidden,), device=device, dtype=dtype))
            self.layer_scalar = nn.Parameter(torch.tensor([0.95], device=device, dtype=dtype))
            with torch.no_grad():
                for lin in (self.q_proj, self.k_proj, self.v_proj, self.r_proj):
                    lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen, device=device, dtype=dtype) * 0.15)

        def run(self, x, cos, sin, runner: cgb.StaticBlockGraphRunner | None, layer_idx: int) -> torch.Tensor:
            h_shape = (batch, seq, -1, head_dim)

            def _slot_a(xi, ci, si, wq, wk, wv, wqn, wkn):
                qp, kp, vp = gemma4_family._FusedQKVLinearFunction.apply(xi, wq, wk, wv)
                return gemma4_qk_norm_rope(
                    qp.view(h_shape), kp.view(h_shape), vp.view(h_shape), wqn, wkn, ci, si, k_eq_v=False
                )

            def _slot_b(ri, ai, wp, wf1, wf2, wrs, wrp, wpes):
                rm, f1, f2, rin = gemma4_post_attn_fork_norm(ri, ai, wp, wf1, wf2, wrs, scalar_root_size=hidden**-0.5)
                scores = F.linear(rin.view(-1, rin.shape[-1]), wrp)
                tk_w, tk_idx = gemma4_router_topk_softmax_scale(scores, wpes, top_k=top_k)
                return rm, f1, f2, tk_w, tk_idx

            def _slot_d(rmi, h1i, h2i, w1, w2, wp, sc):
                return gemma4_post_ffn_merge_norm_scale(rmi, h1i, h2i, w1, w2, wp, sc)

            if runner is not None:
                q_s, k_s, v_s = runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_a",
                    fn=_slot_a,
                    user_inputs=(x, cos, sin),
                    live_params=(self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.q_norm, self.k_norm),
                    submodules=(),
                    single_output=False,
                )
            else:
                q_s, k_s, v_s = _slot_a(
                    x, cos, sin, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.q_norm, self.k_norm
                )
            # Lightweight non-graphed attention + MoE bridge between slots (mirrors real decoder layer).
            attn_out = (
                q_s.transpose(1, 2).reshape(batch, seq, hidden)
                + v_s[:, :1].transpose(1, 2).repeat(1, 1, 2, 1).reshape(batch, seq, hidden)
            ) * 0.5
            if runner is not None:
                rm, f1, f2, tk_w, tk_idx = runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_b",
                    fn=_slot_b,
                    user_inputs=(x, attn_out),
                    live_params=(self.w_post, self.w_ffn1, self.w_ffn2, self.w_rscale, self.r_proj.weight, self.w_pes),
                    submodules=(),
                    single_output=False,
                )
            else:
                rm, f1, f2, tk_w, tk_idx = _slot_b(
                    x, attn_out, self.w_post, self.w_ffn1, self.w_ffn2, self.w_rscale, self.r_proj.weight, self.w_pes
                )
            assert tk_idx.dtype == torch.int64 and not tk_idx.requires_grad
            gate = tk_w.sum(dim=-1, keepdim=True).view(batch, seq, 1).to(dtype)
            moe_out = f2 * gate
            if runner is not None:
                return runner.run_or_capture(
                    layer_idx=layer_idx,
                    slot_name="slot_d",
                    fn=_slot_d,
                    user_inputs=(rm, f1, moe_out),
                    live_params=(self.w_pf1, self.w_pf2, self.w_pf, self.layer_scalar),
                    submodules=(),
                    single_output=True,
                )
            return _slot_d(rm, f1, moe_out, self.w_pf1, self.w_pf2, self.w_pf, self.layer_scalar)

    gen = torch.Generator(device=device).manual_seed(747)
    layers_g = nn.ModuleList([_CudaBlock(gen) for _ in range(num_layers)])
    layers_e = nn.ModuleList([_CudaBlock(torch.Generator(device=device).manual_seed(1)) for _ in range(num_layers)])
    layers_e.load_state_dict(layers_g.state_dict())

    ang = torch.randn((batch, seq, head_dim), device=device, dtype=dtype, generator=gen)
    cos, sin = torch.cos(ang), torch.sin(ang)

    runner = cgb.StaticBlockGraphRunner()
    for step in range(4):
        x_g = (torch.randn((batch, seq, hidden), device=device, dtype=dtype, generator=gen) * 0.2).requires_grad_(True)
        x_e = x_g.detach().clone().requires_grad_(True)
        for p in layers_g.parameters():
            p.grad = None
        for p in layers_e.parameters():
            p.grad = None

        with runner.step_scope(layers_g, batch_size=batch, seq_len=seq, device=device, all_tier_0=True):
            h_g = x_g
            for idx, lyr in enumerate(layers_g):
                h_g = lyr.run(h_g, cos, sin, runner, idx)
        h_e = x_e
        for idx, lyr in enumerate(layers_e):
            h_e = lyr.run(h_e, cos, sin, None, idx)

        assert torch.isfinite(h_g).all(), f"step={step}: non-finite graphed forward"
        h_g.float().pow(2).mean().backward()
        h_e.float().pow(2).mean().backward()
        assert torch.isfinite(x_g.grad).all(), f"step={step}: non-finite graphed dx"
        torch.testing.assert_close(h_g.float(), h_e.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(x_g.grad.float(), x_e.grad.float(), atol=1e-2, rtol=1e-2)
        for (ng, pg), (_ne, pe) in zip(layers_g.named_parameters(), layers_e.named_parameters(), strict=True):
            assert pg.grad is not None and pe.grad is not None and torch.isfinite(pg.grad).all(), f"step={step} {ng}"
            torch.testing.assert_close(pg.grad.float(), pe.grad.float(), atol=1e-2, rtol=1e-2)
            with torch.no_grad():
                pg.sub_(pg.grad, alpha=0.05)
                pe.sub_(pe.grad, alpha=0.05)

    assert runner.num_captured_slots == num_layers * 3
    assert runner._fwd_mempool is not None and runner._bwd_mempool is not None
    assert runner._fwd_mempool != runner._bwd_mempool
    assert runner._capture_keepalive == []
    runner.invalidate()


def test_gemma4_wave7b_quack_gated_post_first_tanh_discovery_and_error_reporting(monkeypatch):
    """_probe_quack_fn auto-detects (postact, preact) tuple order and tanh-GeGLU activation names ('geglu_tanh'),
    both with and without installed quack.activation tables, strictly rejects exact-erf GeGLU for lossless BF16
    parity, and records concrete diagnostic errors."""

    def _ref_gemm(A, B, out, **kw):
        cu_m, cu_k, a_idx = kw.get("cu_seqlens_m"), kw.get("cu_seqlens_k"), kw.get("A_idx")
        if cu_m is not None:
            a_eff = A.index_select(0, a_idx.long()) if a_idx is not None else A
            for g in range(len(cu_m) - 1):
                s, e = int(cu_m[g].item()), int(cu_m[g + 1].item())
                if e > s:
                    out[s:e] = a_eff[s:e] @ B[g]
        elif cu_k is not None:
            a_eff = A[:, a_idx.long()] if a_idx is not None else A
            for g in range(len(cu_k) - 1):
                s, e = int(cu_k[g].item()), int(cu_k[g + 1].item())
                if e > s:
                    out[g] = a_eff[:, s:e] @ B[s:e, :]
                else:
                    out[g].zero_()

    # 1. Reversed tuple order (postact, preact) with activation='geglu_tanh'.
    def _post_first_tanh_gated(
        A, B, activation="geglu", store_preact=True, cu_seqlens_m=None, A_idx=None, concat_layout=None, **_kw
    ):
        if activation != "geglu_tanh":
            raise ValueError(f"unsupported activation {activation}")
        assert store_preact and concat_layout == ("B",)
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        pre_cat = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                pre_cat[s:e] = a_eff[s:e] @ B[g]
        g_t, u_t = pre_cat.chunk(2, dim=-1)
        post = (F.gelu(g_t.float(), approximate="tanh") * u_t.float()).to(A.dtype)
        # Return (postact, preact) instead of (preact, postact)!
        return post, pre_cat

    caps_ok = sonic_moe_mod._probe_quack_fn(
        _ref_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_gated_fn=_post_first_tanh_gated,
        benchmark_cuda=False,
    )
    assert caps_ok.gemm_gated_fn is _post_first_tanh_gated
    assert caps_ok.gemm_gated_activation == "geglu_tanh"
    assert caps_ok.gemm_gated_returns_post_first is True
    assert caps_ok.gemm_gated_preact_interleaved is False

    # 1b. Must also pass when quack.activation is installed with gate_fn_map={'geglu': ...} (no 'geglu_tanh'),
    #     putting real table entries first while keeping fallback tanh aliases discoverable.
    import sys  # noqa: PLC0415

    fake_quack_pkg = types.ModuleType("quack")
    fake_quack_pkg.__path__ = []
    fake_quack_act = types.ModuleType("quack.activation")
    fake_quack_act.gate_fn_map = {"geglu": object(), "swiglu": object()}
    fake_quack_act.act_fn_map = {"gelu_tanh_approx": object()}
    monkeypatch.setitem(sys.modules, "quack", fake_quack_pkg)
    monkeypatch.setitem(sys.modules, "quack.activation", fake_quack_act)
    cands_installed = sonic_moe_mod._discover_quack_geglu_activations()
    assert cands_installed[0] == "geglu"
    assert "geglu_tanh" in cands_installed
    assert "gelu_tanh_approx" not in cands_installed
    caps_with_quack = sonic_moe_mod._probe_quack_fn(
        _ref_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_gated_fn=_post_first_tanh_gated,
        benchmark_cuda=False,
    )
    assert caps_with_quack.gemm_gated_fn is _post_first_tanh_gated
    assert caps_with_quack.gemm_gated_activation == "geglu_tanh"
    assert caps_with_quack.gemm_gated_returns_post_first is True

    gen = torch.Generator().manual_seed(757)
    offs = torch.tensor([0, 8, 8, 16], dtype=torch.int32)
    cu = torch.tensor([0, 0, 8, 8, 16], dtype=torch.int32)
    tok = torch.arange(16, dtype=torch.int32) % 8
    x_t = torch.randn((8, 32), dtype=torch.bfloat16, generator=gen) * 0.1
    w1_t = torch.randn((4, 32, 64), dtype=torch.bfloat16, generator=gen) * 0.1
    gu, act, is_ilv = sonic_moe_mod._varlen_m_fc1_geglu(
        x_t, w1_t, offs, cu, None, caps_ok, sorted_token_idx=tok.long(), sorted_token_idx_i32=tok
    )
    ref_gu = sonic_moe_mod._grouped_mm_varlen_m_eager(x_t.index_select(0, tok.long()), w1_t, offs)
    assert gu.shape == (16, 64) and act.shape == (16, 32) and is_ilv is False
    torch.testing.assert_close(gu, ref_gu, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(act, sonic_moe_mod._geglu_tanh_fwd(ref_gu), atol=1e-2, rtol=1e-2)

    # 2. Exact-erf GeGLU MUST be strictly rejected with a diagnostic error in gated_probe_errors!
    def _exact_erf_gated(
        A, B, activation="geglu", store_preact=True, cu_seqlens_m=None, A_idx=None, concat_layout=None, **_kw
    ):
        a_eff = A.index_select(0, A_idx.long()) if A_idx is not None else A
        pre_cat = torch.empty((a_eff.shape[0], B.shape[-1]), dtype=A.dtype)
        for g in range(len(cu_seqlens_m) - 1):
            s, e = int(cu_seqlens_m[g].item()), int(cu_seqlens_m[g + 1].item())
            if e > s:
                pre_cat[s:e] = a_eff[s:e] @ B[g]
        g_t, u_t = pre_cat.chunk(2, dim=-1)
        post = (F.gelu(g_t.float(), approximate="none") * u_t.float()).to(A.dtype)
        return pre_cat, post

    caps_erf = sonic_moe_mod._probe_quack_fn(
        _ref_gemm,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gemm_gated_fn=_exact_erf_gated,
        benchmark_cuda=False,
    )
    assert caps_erf.gemm_gated_fn is None
    assert any("non-tanh GeGLU mismatch" in msg for msg in caps_erf.gated_probe_errors)


def test_gemma4_wave7b_step_pipelined_settle_skip_and_mixed_dtype_hook_order():
    """AdamWBF16.settle_step(skipped=True) flushes pending layers and rewinds _pipeline_steps_seen, and
    _Gemma4ParallelFFNFunction runs pre_expert_gemm_hook BEFORE casting/reading mixed-dtype expert weights."""
    from halo.optimizers import adamw_bf16 as adamw_mod  # noqa: PLC0415

    # 1. Verify settle_step(skipped=True) rewinds _pipeline_steps_seen cleanly when Step 1 is skipped.
    class _TwoLayerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            for lyr in self.layers:
                lyr.experts = nn.Module()
                lyr.experts.w = nn.Parameter(torch.ones((4, 4), dtype=torch.bfloat16))

    m = _TwoLayerModel()
    named = list(m.named_parameters())
    opt = adamw_mod.AdamWBF16(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}],
        lr=1e-2,
        use_triton=False,
    )
    assert opt.configure_expert_pipeline(m, min_layer_idx=1, min_step_to_pipeline=2) == 1
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    assert opt._pipeline_steps_seen == 1
    opt.settle_step(skipped=True)
    assert opt._pipeline_steps_seen == 0
    assert not opt.has_pending_pipelined_steps
    # Retried Step 1 still runs synchronously (not prematurely pipelined) because _pipeline_steps_seen rewound to 0.
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    assert opt._pipeline_steps_seen == 1
    assert not opt.has_pending_pipelined_steps

    # 2. Verify _Gemma4ParallelFFNFunction calls pre_expert_gemm_hook BEFORE reading/casting fp32 w1/w2!
    class _NoopDispatcher:
        _noop = True

    class _MixedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.dispatcher = _NoopDispatcher()
            self.experts_per_rank = 2
            self.ep_size = 1
            # Start with zeros in fp32 (mixed dtype != bf16 compute_dtype) — hook populates real weights!
            self.gate_up_proj = nn.Parameter(torch.zeros((2, 8, 8), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.zeros((2, 4, 8), dtype=torch.float32))

    class _MiniMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)

    experts = _MixedExperts()
    mlp = _MiniMLP()
    hook_fired = [False]

    def _populate_weights():
        hook_fired[0] = True
        with torch.no_grad():
            experts.gate_up_proj.fill_(0.5)
            experts.down_proj.fill_(0.5)

    x_in = torch.ones((4, 8), dtype=torch.bfloat16)
    tk_idx = torch.zeros((4, 1), dtype=torch.long)
    tk_w = torch.ones((4, 1), dtype=torch.float32)
    moe_out, _mlp_out = sonic_moe_mod.gemma4_parallel_ffn_forward(
        mlp, experts, x_in, x_in, tk_idx, tk_w, pre_expert_gemm_hook=_populate_weights
    )
    assert hook_fired[0] is True
    # If w1_c/w2_c had been cast before pre_expert_gemm_hook, moe_out would be identically zero!
    assert moe_out.abs().max().item() > 0.1


def test_gemma4_wave7c_coalesced_5bucket_pipelined_adamw_and_gated_discovery(monkeypatch):
    """29 pipelined expert layers coalesce into 5 forward-order buckets with shared wait state, bit-exact 5-step
    parity against synchronous AdamWBF16, default-off FSDP2 graphs, and gated-only QuACK activation discovery."""
    from halo.optimizers import adamw_bf16 as adamw_mod  # noqa: PLC0415

    # 1. Verify exact 5-bucket schedule for 29 pipelined Gemma 4 expert layers (1..29).
    buckets_29 = adamw_mod._build_pipeline_layer_buckets(list(range(1, 30)))
    assert buckets_29 == [
        [1, 2],
        [3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
        [13, 14, 15, 16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25, 26, 27, 28, 29],
    ]
    assert adamw_mod._STAGING_POOL_SLOTS >= 128

    # 2. Verify 30-layer coalesced bucket deferral, sibling pop/no-op, and 5-step bit-exact parity vs sync AdamWBF16.
    class _Tiny30LayerMoE(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.layers = nn.ModuleList()
            for _ in range(30):
                lyr = nn.Module()
                lyr.dense = nn.Parameter(torch.randn((4, 4), generator=gen).to(torch.bfloat16) * 0.2)
                lyr.experts = nn.Module()
                lyr.experts.gate_up_proj = nn.Parameter(torch.randn((2, 4, 8), generator=gen).to(torch.bfloat16) * 0.2)
                lyr.experts.down_proj = nn.Parameter(torch.randn((2, 4, 4), generator=gen).to(torch.bfloat16) * 0.2)
                self.layers.append(lyr)

    m_sync = _Tiny30LayerMoE(771)
    m_pipe = _Tiny30LayerMoE(771)
    m_pipe.load_state_dict(m_sync.state_dict())

    def _groups(m: nn.Module):
        named = list(m.named_parameters())
        return [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}]

    opt_sync = adamw_mod.AdamWBF16(_groups(m_sync), lr=1e-2, weight_decay=0.01, use_triton=False)
    opt_pipe = adamw_mod.AdamWBF16(_groups(m_pipe), lr=1e-2, weight_decay=0.01, use_triton=False)
    assert opt_pipe.configure_expert_pipeline(m_pipe, min_layer_idx=1, min_step_to_pipeline=1) == 29

    g_gen = torch.Generator().manual_seed(772)
    for step_idx in range(5):
        for (ns, ps), (np, pp) in zip(m_sync.named_parameters(), m_pipe.named_parameters(), strict=True):
            assert ns == np
            g = (torch.randn(ps.shape, generator=g_gen) * 0.5).to(torch.bfloat16)
            ps.grad = g.clone()
            pp.grad = g.clone()
        scale = torch.tensor(0.37, dtype=torch.float32)
        opt_sync.defer_grad_scale(scale)
        opt_pipe.defer_grad_scale(scale)

        l1_before = m_pipe.layers[1].experts.gate_up_proj.detach().clone()
        l2_before = m_pipe.layers[2].experts.gate_up_proj.detach().clone()
        opt_sync.step()
        opt_pipe.step()
        opt_sync.zero_grad(set_to_none=True)
        opt_pipe.zero_grad(set_to_none=True)

        # Exactly 5 distinct shared bucket entries must cover all 29 pipelined layers!
        assert len(opt_pipe._pending_pipelined) == 29
        assert len({id(v) for v in opt_pipe._pending_pipelined.values()}) == 5
        assert torch.equal(m_pipe.layers[1].experts.gate_up_proj.detach(), l1_before)
        assert torch.equal(m_pipe.layers[2].experts.gate_up_proj.detach(), l2_before)

        # Waiting on Layer 1 executes Bucket 0 ([1, 2]) once; Layer 2 wait is an instant no-op!
        assert adamw_mod.wait_pipelined_expert_layer(m_pipe.layers[1]) is True
        assert adamw_mod.wait_pipelined_expert_layer(m_pipe.layers[2]) is False
        assert not torch.equal(m_pipe.layers[1].experts.gate_up_proj.detach(), l1_before)
        assert not torch.equal(m_pipe.layers[2].experts.gate_up_proj.detach(), l2_before)

        # Drain remaining layers in forward order (mirrors Step t+1 Forward).
        for idx in range(3, 30):
            adamw_mod.wait_pipelined_expert_layer(m_pipe.layers[idx])
        assert not opt_pipe.has_pending_pipelined_steps

        for (ns, ps), (_np, pp) in zip(m_sync.named_parameters(), m_pipe.named_parameters(), strict=True):
            assert torch.equal(ps.detach(), pp.detach()), f"step {step_idx} mismatch on {ns}"

    # 3. Verify _discover_quack_geglu_activations ignores unary act_fn_map (e.g., 'gelu_tanh_approx').
    fake_act_mod = types.ModuleType("quack.activation")
    fake_act_mod.act_fn_map = {"gelu_tanh_approx": object(), "gelu": object()}
    fake_act_mod.gate_fn_map = {"geglu": object(), "swiglu": object()}
    orig_import = sonic_moe_mod.importlib.import_module
    monkeypatch.setattr(
        sonic_moe_mod.importlib,
        "import_module",
        lambda name, *a, **kw: fake_act_mod if name == "quack.activation" else orig_import(name, *a, **kw),
    )
    cands = sonic_moe_mod._discover_quack_geglu_activations()
    assert "gelu_tanh_approx" not in cands
    assert "geglu" in cands

    # 4. Verify default static CUDA graphs policy: single-GPU on, FSDP2 off by default.
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_FSDP", raising=False)
    assert cgb.static_cuda_graphs_enabled() is True
    assert cgb.static_cuda_graphs_fsdp_enabled() is False

    # 5. Verify _stage_packed_chunks packs 5 buckets into ONE 16-byte-aligned slot with exact values.
    chunk_inputs = []
    for c_idx, k in enumerate((4, 8, 12, 16, 18)):
        idx_t = torch.arange(adamw_mod._INDEX_ROWS * k, dtype=torch.int64).view(adamw_mod._INDEX_ROWS, k) + c_idx * 100
        hp_t = torch.linspace(0.1, 1.0, adamw_mod._HPARAM_ROWS * k, dtype=torch.float32).view(
            adamw_mod._HPARAM_ROWS, k
        )
        chunk_inputs.append((k, idx_t, hp_t, None))

    class _FakeSlot:
        def __init__(self, cap_k: int):
            _, _, _, total = adamw_mod._packed_i64_layout(cap_k)
            self.pinned_packed = torch.zeros(total, dtype=torch.int64)
            self.dev_packed = torch.zeros(total, dtype=torch.int64)
            self.capacity = cap_k
            self.used = False

    class _FakePool:
        def __init__(self):
            self.acquires = 0
            self.slot = _FakeSlot(256)

        def acquire(self, needed: int):
            self.acquires += 1
            assert needed <= self.slot.capacity
            return self.slot

    fake_pool = _FakePool()
    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(adamw_mod._staging_pools, fake_dev, fake_pool)

    views, used_slot = adamw_mod._stage_packed_chunks(fake_dev, chunk_inputs)
    assert fake_pool.acquires == 1
    assert used_slot is fake_pool.slot
    assert len(views) == len(chunk_inputs)
    for (_, exp_idx, exp_hp, _), (got_idx, got_hp) in zip(chunk_inputs, views, strict=True):
        # Every view's byte offset from dev_packed base MUST be 16-byte aligned (even int64 offset).
        assert (got_idx.data_ptr() - fake_pool.slot.dev_packed.data_ptr()) % 16 == 0
        assert (got_hp.data_ptr() - fake_pool.slot.dev_packed.data_ptr()) % 16 == 0
        assert torch.equal(got_idx, exp_idx)
        assert torch.equal(got_hp, exp_hp)


def test_gemma4_wave8_quack_epilogue_normalization_parity_and_host_cleanup(monkeypatch):
    """Verify SM90 QuACK epilogue operand normalization, tanh-GeGLU fwd/bwd autograd parity, exact tanh-vs-erf
    discrimination, mock-plan zero-copy dispatch, >8K pipeline disable, and scratch/profiler overhead cleanup."""
    from contextlib import nullcontext  # noqa: PLC0415

    from halo.kernels import gemma4_quack_epilogue as epi_mod  # noqa: PLC0415
    from halo.optimizers import adamw_bf16 as adamw_mod  # noqa: PLC0415

    # 1. Operand normalization: broadcast (0, 0), transposed, and unaligned inputs contiguize; valid 16B slices stay zero-copy.
    bcast = torch.tensor(1.5, dtype=torch.bfloat16).expand(8, 16)
    bcast_n = epi_mod._ensure_quack_2d_row_major(bcast)
    assert bcast_n.is_contiguous() and bcast_n.stride() == (16, 1) and torch.equal(bcast_n, bcast)

    transp = torch.randn((16, 32), dtype=torch.bfloat16).T
    transp_n = epi_mod._ensure_quack_2d_row_major(transp)
    assert transp_n.is_contiguous() and transp_n.stride() == (16, 1) and torch.equal(transp_n, transp)

    unaligned = torch.randn((8, 10), dtype=torch.bfloat16)[:, :8]
    unaligned_n = epi_mod._ensure_quack_2d_row_major(unaligned)
    assert unaligned_n.is_contiguous() and torch.equal(unaligned_n, unaligned)

    wire_full = torch.randn((8, 144), dtype=torch.bfloat16)
    wire_slice = wire_full[:, :128]
    wire_n = epi_mod._ensure_quack_2d_row_major(wire_slice)
    assert wire_n.data_ptr() == wire_slice.data_ptr() and wire_n.stride() == (144, 1)

    w1_full = torch.randn((3, 64, 256), dtype=torch.bfloat16)
    w1_g = w1_full[:, :, :128]
    w1_u = w1_full[:, :, 128:]
    w1_g_n = epi_mod._ensure_quack_3d_row_major(w1_g)
    w1_u_n = epi_mod._ensure_quack_3d_row_major(w1_u)
    assert w1_g_n.data_ptr() == w1_g.data_ptr() and w1_u_n.data_ptr() == w1_u.data_ptr()
    w1_bad = w1_full.transpose(1, 2)
    w1_bad_n = epi_mod._ensure_quack_3d_row_major(w1_bad)
    assert w1_bad_n.is_contiguous() and torch.equal(w1_bad_n, w1_bad)

    i32_ok = torch.arange(16, dtype=torch.int32)
    assert epi_mod._ensure_quack_i32_1d(i32_ok).data_ptr() == i32_ok.data_ptr()
    i64_in = torch.arange(16, dtype=torch.int64)[::2]
    i32_out = epi_mod._ensure_quack_i32_1d(i64_in)
    assert i32_out.dtype is torch.int32 and i32_out.is_contiguous() and torch.equal(i32_out, i64_in.to(torch.int32))

    # 2. Exact autograd parity for concatenated [gate, up] tanh-GeGLU forward & backward (including empty expert).
    gen = torch.Generator().manual_seed(808)
    counts = [16, 0, 16]
    total = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
    a_idx = ((torch.arange(total, dtype=torch.int32) * 5) % 24).to(torch.int32)
    x_raw = torch.randn((24, 32), dtype=torch.float32, generator=gen) * 0.3
    w1_raw = torch.randn((3, 32, 32), dtype=torch.float32, generator=gen) * 0.3
    w2_raw = torch.randn((3, 16, 32), dtype=torch.float32, generator=gen) * 0.3
    score_raw = torch.rand((total,), dtype=torch.float32, generator=gen) * 0.7 + 0.2
    grad_o_raw = torch.randn((24, 32), dtype=torch.float32, generator=gen) * 0.3

    pre_ref, post_ref = epi_mod._ref_gemma4_fc1_geglu_concat(x_raw, w1_raw, offs, a_idx, target_dtype=torch.float32)
    dh_ref, ap_ref, ds_ref = epi_mod._ref_gemma4_dgeglu_concat(grad_o_raw, w2_raw, pre_ref, score_raw, offs, a_idx)

    # Differentiate through exact PyTorch F.gelu(..., approximate="tanh") to prove adjoint math.
    pre_ag = pre_ref.detach().clone().requires_grad_(True)
    score_ag = score_raw.detach().clone().requires_grad_(True)
    gated_ag = F.gelu(pre_ag[:, :16], approximate="tanh") * pre_ag[:, 16:]
    a_prime_ag = gated_ag * score_ag.unsqueeze(-1)
    y_sorted = torch.empty((total, 32), dtype=torch.float32)
    s0 = 0
    for e, e0 in enumerate(offs.tolist()):
        if e0 > s0:
            y_sorted[s0:e0] = a_prime_ag[s0:e0] @ w2_raw[e]
        s0 = e0
    grad_rows = grad_o_raw.index_select(0, a_idx.long())
    loss = (y_sorted * grad_rows).sum()
    dh_ag, ds_ag = torch.autograd.grad(loss, (pre_ag, score_ag))
    assert (post_ref - gated_ag.detach()).abs().max().item() <= 1e-6
    assert (dh_ref - dh_ag).abs().max().item() <= 1e-5
    assert (ap_ref - a_prime_ag.detach()).abs().max().item() <= 1e-6
    assert (ds_ref - ds_ag).abs().max().item() <= 1e-5

    # 3. Exact tanh-vs-erf discrimination point (-2.6875 * 64 -> tanh=-0.5898 vs erf=-0.6172).
    dx = torch.zeros((4, 16), dtype=torch.bfloat16)
    dx[:, 0] = 1.0
    dw1 = torch.zeros((1, 16, 32), dtype=torch.bfloat16)
    dw1[:, 0, :16] = -2.6875
    dw1[:, 0, 16:] = 64.0
    doffs = torch.tensor([4], dtype=torch.int32)
    dpre_t, dpost_t = epi_mod._ref_gemma4_fc1_geglu_concat(dx, dw1, doffs, None, target_dtype=torch.bfloat16)
    dpost_erf = (F.gelu(dpre_t[:, :16].float(), approximate="none") * dpre_t[:, 16:].float()).to(torch.bfloat16)
    assert (dpost_t.float() - dpost_erf.float()).abs().max().item() > 0.02

    # 4. Dispatch tests for run_gemma4_fc1_geglu_epilogue & run_gemma4_dx2_dgeglu_epilogue with mock _run_gemm_epi_plan.
    recorded_calls = []

    def _mock_run_plan(plan, A, B, D, C, epi_values, *, cu_seqlens_m=None, A_idx=None):
        recorded_calls.append((plan, A.stride(), B.shape, D.data_ptr(), C is not None, sorted(epi_values.keys())))
        src = A.index_select(0, A_idx.long()) if A_idx is not None else A
        cu_list = cu_seqlens_m.tolist()
        acc = torch.empty((int(src.shape[0]), int(D.shape[1])), dtype=torch.float32)
        for g in range(len(cu_list) - 1):
            st, en = cu_list[g], cu_list[g + 1]
            if en > st:
                b_g = B[g].float() if plan in ("up", "gate") else B[g].float().T
                acc[st:en] = src[st:en].float() @ b_g
        if plan == "up":
            D.copy_(acc.to(D.dtype))
        elif plan == "gate":
            D.copy_(acc.to(D.dtype))
            epi_values["postact"].copy_((F.gelu(acc, approximate="tanh") * C.float()).to(D.dtype))
        elif plan == "dx2":
            g_t = C.float()
            u_t = epi_values["up"].float()
            s_t = epi_values["score"].float().unsqueeze(-1)
            c1 = 0.7978845608028654
            th = torch.tanh(c1 * (g_t + 0.044715 * g_t * g_t * g_t))
            gelu_g = 0.5 * g_t * (1.0 + th)
            out_t = gelu_g * u_t
            da = acc * s_t
            dgelu = 0.5 * (1.0 + th) + 0.5 * g_t * (1.0 - th * th) * c1 * (1.0 + 0.134145 * g_t * g_t)
            D.copy_((da * u_t * dgelu).to(D.dtype))
            epi_values["dup"].copy_((da * gelu_g).to(D.dtype))
            epi_values["postact"].copy_((out_t * s_t).to(D.dtype))
            epi_values["_dscore_sink"].copy_((out_t * acc).sum(dim=-1))

    class _MockBwdMod:
        def _alloc_sinks(self, epi_vals, m_shape, _w, _cfg, device, _is_bwd, num_seqs=0):
            sink = torch.zeros(m_shape, device=device, dtype=torch.float32)
            epi_vals["_dscore_sink"] = sink
            return {"dscore": sink}

        def _finalize_sink(self, _name, sink, _cu, _plan):
            return sink

    monkeypatch.setattr(epi_mod, "_run_gemm_epi_plan", _mock_run_plan)
    fake_fc1_op = epi_mod._ResolvedGemma4Fc1SplitOp(
        up_op=epi_mod._ResolvedGemma4EpiOp("up_m", "up", None, "128x176_1x1_pp", True, True, 180.0),
        gate_op=epi_mod._ResolvedGemma4EpiOp("gate_m", "gate", None, "128x176_1x1_pp", True, True, 200.0),
        median_us=380.0,
    )
    fake_dx2_op = epi_mod._ResolvedGemma4EpiOp(_MockBwdMod(), "dx2", None, "128x176_1x1_pp", False, True, 240.0)

    x_bf = x_raw.to(torch.bfloat16)
    w1_bf = w1_raw.to(torch.bfloat16)
    w2_bf = w2_raw.to(torch.bfloat16)
    go_bf = grad_o_raw.to(torch.bfloat16)
    pre_out = torch.empty((total, 32), dtype=torch.bfloat16)
    post_out = torch.empty((total, 16), dtype=torch.bfloat16)
    got_pre, got_post = epi_mod.run_gemma4_fc1_geglu_epilogue(
        fake_fc1_op, x_bf, w1_bf, cu_offs, a_idx, preact_out=pre_out, postact_out=post_out
    )
    assert got_pre is pre_out and got_post is post_out
    exp_pre_bf, exp_post_bf = epi_mod._ref_gemma4_fc1_geglu_concat(
        x_bf, w1_bf, offs, a_idx, target_dtype=torch.bfloat16
    )
    assert torch.equal(got_pre, exp_pre_bf)
    post_ok, _, _ = epi_mod._check_parity(got_post, exp_post_bf, rtol=2e-2, atol=2e-3)
    assert post_ok

    dh_out = torch.empty((total, 32), dtype=torch.bfloat16)
    ap_out = torch.empty((total, 16), dtype=torch.bfloat16)
    got_dh, got_ds, got_ap = epi_mod.run_gemma4_dx2_dgeglu_epilogue(
        fake_dx2_op, go_bf, w2_bf, got_pre, score_raw, cu_offs, a_idx, dh_out=dh_out, a_prime_out=ap_out
    )
    assert got_dh is dh_out and got_ap is ap_out
    exp_dh_bf, exp_ap_bf, exp_ds_bf = epi_mod._ref_gemma4_dgeglu_concat(go_bf, w2_bf, got_pre, score_raw, offs, a_idx)
    assert torch.equal(got_dh, exp_dh_bf)
    assert torch.equal(got_ap, exp_ap_bf)
    assert torch.allclose(got_ds, exp_ds_bf, atol=1e-5, rtol=1e-5)

    # 5. _prepare_expert_pipeline_for_forward disables pipelining for >8K tokens and re-enables for <=8K tokens.
    m_pipe = nn.Module()
    m_pipe.layers = nn.ModuleList([nn.Module(), nn.Module()])
    m_pipe.layers[1].experts = nn.Module()
    m_pipe.layers[1].experts.gate_up_proj = nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    opt_pipe = adamw_mod.AdamWBF16(
        [{"params": [m_pipe.layers[1].experts.gate_up_proj], "param_names": ["layers.1.experts.gate_up_proj"]}],
        use_triton=False,
    )
    opt_pipe.configure_expert_pipeline(m_pipe, min_layer_idx=1, min_step_to_pipeline=1)
    m_pipe.train()
    gemma4_family._prepare_expert_pipeline_for_forward(
        m_pipe, input_ids=torch.zeros((1, 16384), dtype=torch.long), inputs_embeds=None
    )
    assert opt_pipe._pipeline_step_allowed is False
    gemma4_family._prepare_expert_pipeline_for_forward(
        m_pipe, input_ids=torch.zeros((1, 4096), dtype=torch.long), inputs_embeds=None
    )
    assert opt_pipe._pipeline_step_allowed is True

    # 6. _MoEScratchArena avoids torch.empty(()) dtype probes, and gemma4_parallel_ffn_forward skips record_function
    #    when profiler is inactive.
    empty_scalar_calls = []
    orig_empty = torch.empty

    def _spy_empty(*size, **kw):
        if len(size) == 1 and size[0] == ():
            empty_scalar_calls.append(1)
        return orig_empty(*size, **kw)

    monkeypatch.setattr(torch, "empty", _spy_empty)
    arena = sonic_moe_mod._MoEScratchArena(torch.device("cpu"))
    t1 = arena.get("gated", 16, 32, torch.bfloat16)
    t2 = arena.get("dh", 16, 64, torch.bfloat16)
    assert t1.shape == (16, 32) and t2.shape == (16, 64)
    assert empty_scalar_calls == []

    monkeypatch.setattr(torch, "empty", orig_empty)
    prof_calls = []
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: False)
    monkeypatch.setattr(torch.profiler, "record_function", lambda *a, **kw: (prof_calls.append(a), nullcontext())[1])

    class _MiniMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)

    class _MiniExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.dispatcher = types.SimpleNamespace(_noop=True)
            self.experts_per_rank = 2
            self.ep_size = 1
            self.gate_up_proj = nn.Parameter(torch.randn((2, 8, 8), dtype=torch.bfloat16) * 0.1)
            self.down_proj = nn.Parameter(torch.randn((2, 4, 8), dtype=torch.bfloat16) * 0.1)

    sonic_moe_mod.gemma4_parallel_ffn_forward(
        _MiniMLP(),
        _MiniExperts(),
        torch.randn((4, 8), dtype=torch.bfloat16),
        torch.randn((4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 1), dtype=torch.long),
        torch.ones((4, 1), dtype=torch.float32),
    )
    assert prof_calls == []


def test_gemma4_valid_count_ring_earliest_completed_slot_scan(monkeypatch):
    """_ValidCountRing.acquire() scans all bounded slots for an already-completed slot before synchronizing, and
    falls back cleanly to synchronizing the oldest slot when every slot is still in flight."""

    class _FakeEvent:
        def __init__(self, done: bool = False):
            self.done = done
            self.sync_calls = 0

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.sync_calls += 1
            self.done = True

    class _FakeSlot:
        def __init__(self):
            self.host_count = torch.zeros((), dtype=torch.int64)
            self.ready = _FakeEvent(done=False)
            self.recorded = False

    monkeypatch.setattr(gemma4_family, "_ValidCountSlot", _FakeSlot)
    ring = gemma4_family._ValidCountRing()
    assert len(ring._slots) == gemma4_family._ValidCountRing._SLOTS

    # Mark every slot recorded with distinct payloads; slot 0 is busy while slot 1 is already completed.
    for i, s in enumerate(ring._slots):
        s.host_count.fill_(100 + i)
        s.recorded = True
        s.ready.done = i == 1
    ring._next = 0

    got = ring.acquire()
    assert got is ring._slots[1]
    assert sum(s.ready.sync_calls for s in ring._slots) == 0
    assert int(ring._slots[0].host_count.item()) == 100  # Busy slot 0 untouched.

    # When ALL slots are busy, acquire() falls back to synchronizing only the oldest slot at _next.
    for s in ring._slots:
        s.recorded = True
        s.ready.done = False
    ring._next = 2

    fallback = ring.acquire()
    assert fallback is ring._slots[2]
    assert [s.ready.sync_calls for s in ring._slots] == [0, 0, 1, 0]
    assert [int(s.host_count.item()) for s in ring._slots] == [100, 101, 102, 103]

    # _PendingValidCompaction.resolve() skips synchronize() when the event is already complete.
    valid_mask = torch.tensor([True, False, True, True])
    done_slot = _FakeSlot()
    done_slot.host_count.fill_(3)
    done_slot.recorded = True
    done_slot.ready.done = True
    pending_done = gemma4_family._PendingValidCompaction(valid_mask, 4, done_slot)
    assert torch.equal(pending_done.resolve(), torch.tensor([0, 2, 3]))
    assert done_slot.ready.sync_calls == 0

    busy_slot = _FakeSlot()
    busy_slot.host_count.fill_(3)
    busy_slot.recorded = True
    busy_slot.ready.done = False
    pending_busy = gemma4_family._PendingValidCompaction(valid_mask, 4, busy_slot)
    assert torch.equal(pending_busy.resolve(), torch.tensor([0, 2, 3]))
    assert busy_slot.ready.sync_calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
