"""Unit tests for Gemma 4 fused kernels, attention dispatch, and softcapped cross-entropy head patching."""

from __future__ import annotations

import types
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels import causal_wide_attention as cwa_mod
from halo.kernels import softcap_cross_entropy as sce_mod
from halo.kernels.causal_wide_attention import CAUSAL_WIDE_DTYPES, causal_wide_attention, select_q_tile
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT
from halo.kernels.softcap_cross_entropy import (
    DEFAULT_CHUNK_SIZE,
    fused_softcap_linear_cross_entropy,
)
from halo.models import kernel_warmups
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    flex_sliding_attention,
    flex_sliding_mask,
    register_flex_sliding_attention,
    warm_flex_sliding_kernels,
)
from halo.models.families import gemma4 as gemma4_family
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
        patch.object(sdpa_flex_sliding, "_flash_attn_func", fake_fa2),
        patch.object(sdpa_flex_sliding, "_block_sparse_attention", spy_flex),
    ):
        flex_sliding_attention(module, q_long, k_long, v_long, None, scaling=1.0, sliding_window=window)
    assert len(fa2_calls) == 1  # unchanged: long row did not hit FA2
    assert flex_calls == [1]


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

    gemma4_family.warm_gemma4_kernels(model)
    assert (torch.device("cuda", 0), torch.bfloat16, 32, 30.0) in warmed
    assert (torch.device("cuda", 0), torch.float32, 32, 30.0) in warmed

    # Non-Gemma4 model warms nothing.
    warmed.clear()
    gemma4_family.warm_gemma4_kernels(nn.Linear(4, 4))
    assert warmed == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
