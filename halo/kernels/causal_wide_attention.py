"""Tiled causal wide-head attention with GQA-stacked fp32 score matmuls and Triton online causal softmax for both
forward and backward, avoiding dense ``[B, H, S, S]`` masks and score saves past the global matmul budget."""

from __future__ import annotations

import contextlib

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32, to_autocast_dtype, wide_dtype

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments without Triton use the eager tiled reference path.
    triton = None
    tl = None

# Dtypes accepted on the CUDA Triton fast path; float16 stays off to avoid softmax/score underflow or overflow.
CAUSAL_WIDE_DTYPES = (torch.bfloat16, torch.float32)

# Target byte budget for one tile's fp32 score matrix [B * H_q, Q_tile, S]: backward holds scores (fp32), d_p (fp32),
# probs (bf16), and d_scores (bf16) simultaneously (~3x), so 256 MiB keeps true backward workspace <= 768 MiB through
# 32k context while keeping G * Q_tile large enough (1024-2048 rows) to saturate tensor cores.
_SCORE_TILE_BUDGET_BYTES = 256 * 2**20
_MAX_Q_TILE = 1024
_FWD_BLOCK_K = 1024
_BWD_BLOCK_K = 512


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def select_q_tile(batch: int, heads: int, seq_len: int, q_tile: int | None = None) -> int:
    """Adaptive query tile size keeping the peak fp32 score tile within ``_SCORE_TILE_BUDGET_BYTES``."""
    if seq_len <= 0:
        return GEMM_ALIGNMENT
    if q_tile is not None:
        if q_tile < 1:
            raise ValueError(f"q_tile must be >= 1, got {q_tile}")
        return min(q_tile, seq_len)
    max_elements = _SCORE_TILE_BUDGET_BYTES // 4
    denom = max(1, batch * heads * seq_len)
    raw = max_elements // denom
    aligned = (raw // GEMM_ALIGNMENT) * GEMM_ALIGNMENT
    chosen = max(GEMM_ALIGNMENT, min(aligned, _MAX_Q_TILE))
    return min(chosen, seq_len)


if triton is not None:

    @triton.jit(
        do_not_specialize=["q_len", "q_start", "k_end", "seq_len"],
        do_not_specialize_on_alignment=["scores_ptr", "probs_ptr", "lse_ptr"],
    )
    def _causal_softmax_fwd_kernel(
        scores_ptr,
        probs_ptr,
        lse_ptr,
        q_len,
        q_start,
        k_end,
        seq_len,
        scale,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        bh_q = row // q_len
        local_q = row % q_len
        q_idx = q_start + local_q
        valid_keys = q_idx + 1
        row_base = row * k_end

        max_val = -float("inf")
        sum_exp = 0.0
        for k_off in range(0, valid_keys, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            in_valid = cols < valid_keys
            s = tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0).to(tl.float32) * scale
            s_masked = tl.where(in_valid, s, -float("inf"))
            block_max = tl.max(s_masked, axis=0)
            new_max = tl.maximum(max_val, block_max)
            rescale = tl.where(max_val == -float("inf"), 0.0, tl.exp(max_val - new_max))
            sum_exp = sum_exp * rescale + tl.sum(
                tl.where(in_valid, tl.exp(tl.where(in_valid, s_masked - new_max, -float("inf"))), 0.0),
                axis=0,
            )
            max_val = new_max

        lse = max_val + tl.log(sum_exp)
        tl.store(lse_ptr + bh_q * seq_len + q_idx, lse)

        for k_off in range(0, k_end, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            in_row = cols < k_end
            in_valid = cols < valid_keys
            s = tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0).to(tl.float32) * scale
            p = tl.where(in_valid, tl.exp(tl.where(in_valid, s - lse, -float("inf"))), 0.0)
            tl.store(probs_ptr + row_base + cols, p.to(probs_ptr.dtype.element_ty), mask=in_row)

    @triton.jit(
        do_not_specialize=["q_len", "q_start", "k_end", "seq_len"],
        do_not_specialize_on_alignment=[
            "scores_ptr",
            "lse_ptr",
            "d_p_ptr",
            "delta_ptr",
            "probs_ptr",
            "d_scores_ptr",
        ],
    )
    def _causal_softmax_bwd_kernel(
        scores_ptr,
        lse_ptr,
        d_p_ptr,
        delta_ptr,
        probs_ptr,
        d_scores_ptr,
        q_len,
        q_start,
        k_end,
        seq_len,
        scale,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
        in_row = cols < k_end
        bh_q = row // q_len
        local_q = row % q_len
        q_idx = q_start + local_q
        in_valid = in_row & (cols <= q_idx)
        offsets = row * k_end + cols

        scores = tl.load(scores_ptr + offsets, mask=in_valid, other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + bh_q * seq_len + q_idx).to(tl.float32)
        probs = tl.where(in_valid, tl.exp(tl.where(in_valid, scores * scale - lse, -float("inf"))), 0.0)
        if probs_ptr is not None:
            tl.store(probs_ptr + offsets, probs.to(probs_ptr.dtype.element_ty), mask=in_row)
        if d_scores_ptr is not None:
            d_p = tl.load(d_p_ptr + offsets, mask=in_valid, other=0.0).to(tl.float32)
            delta = tl.load(delta_ptr + bh_q * seq_len + q_idx).to(tl.float32)
            d_scores = tl.where(in_valid, probs * (d_p - delta) * scale, 0.0)
            tl.store(d_scores_ptr + offsets, d_scores.to(d_scores_ptr.dtype.element_ty), mask=in_row)


def _causal_softmax_fwd_tile(
    scores: torch.Tensor,
    lse: torch.Tensor,
    q_len: int,
    q_start: int,
    k_end: int,
    seq_len: int,
    scale: float,
    out_dtype: torch.dtype,
    use_triton: bool,
) -> torch.Tensor:
    """Causal softmax over ``scores`` ``[B * H_kv, G * q_len, k_end]`` writing fp32 ``lse`` and returning ``probs``."""
    if use_triton:
        probs = (
            scores if out_dtype == scores.dtype else torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        )
        n_rows = scores.shape[0] * scores.shape[1]
        _causal_softmax_fwd_kernel[(n_rows,)](
            scores,
            probs,
            lse,
            q_len,
            q_start,
            k_end,
            seq_len,
            scale,
            BLOCK_K=_FWD_BLOCK_K,
            num_warps=8,
        )
        return probs

    batch, heads, _ = lse.shape
    scores_4d = scores.view(batch, heads, q_len, k_end) * scale
    q_pos = torch.arange(q_start, q_start + q_len, device=scores.device)
    k_pos = torch.arange(k_end, device=scores.device)
    allowed = k_pos[None, :] <= q_pos[:, None]
    masked = scores_4d.masked_fill(~allowed, float("-inf"))
    tile_lse = torch.logsumexp(masked, dim=-1)
    lse[:, :, q_start : q_start + q_len] = tile_lse
    probs = torch.exp(masked - tile_lse.unsqueeze(-1)).masked_fill(~allowed, 0.0)
    return probs.to(out_dtype).view_as(scores)


def _causal_softmax_bwd_tile(
    scores: torch.Tensor,
    lse: torch.Tensor,
    d_p: torch.Tensor | None,
    delta: torch.Tensor | None,
    q_len: int,
    q_start: int,
    k_end: int,
    seq_len: int,
    scale: float,
    writes_probs: bool,
    out_dtype: torch.dtype,
    use_triton: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Recompute causal ``probs`` and ``d_scores`` from a tile's fp32 ``scores`` and optional ``d_p``."""
    writes_d_scores = d_p is not None
    if use_triton:
        probs = (
            (scores if out_dtype == scores.dtype else torch.empty(scores.shape, dtype=out_dtype, device=scores.device))
            if writes_probs
            else None
        )
        d_scores = (
            (d_p if out_dtype == d_p.dtype else torch.empty(d_p.shape, dtype=out_dtype, device=d_p.device))
            if writes_d_scores
            else None
        )
        n_rows = scores.shape[0] * scores.shape[1]
        grid = (n_rows, triton.cdiv(k_end, _BWD_BLOCK_K))
        _causal_softmax_bwd_kernel[grid](
            scores,
            lse,
            d_p,
            delta,
            probs,
            d_scores,
            q_len,
            q_start,
            k_end,
            seq_len,
            scale,
            BLOCK_K=_BWD_BLOCK_K,
        )
        return probs, d_scores

    batch, heads, _ = lse.shape
    q_pos = torch.arange(q_start, q_start + q_len, device=scores.device)
    k_pos = torch.arange(k_end, device=scores.device)
    allowed = k_pos[None, :] <= q_pos[:, None]
    tile_lse = lse[:, :, q_start : q_start + q_len].unsqueeze(-1)
    scores_4d = scores.view(batch, heads, q_len, k_end)
    probs_wide = torch.exp((scores_4d * scale - tile_lse).masked_fill(~allowed, float("-inf")))
    probs = probs_wide.to(out_dtype).view_as(scores) if writes_probs else None
    d_scores = None
    if writes_d_scores:
        tile_delta = delta[:, :, q_start : q_start + q_len].unsqueeze(-1)
        d_p_4d = d_p.view(batch, heads, q_len, k_end)
        d_scores = (probs_wide * (d_p_4d - tile_delta) * scale).masked_fill(~allowed, 0.0).to(out_dtype).view_as(d_p)
    return probs, d_scores


def _forward_tile(
    q_tile_3d: torch.Tensor,
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    lse: torch.Tensor,
    q_len: int,
    q_start: int,
    k_end: int,
    seq_len: int,
    scale: float,
    use_triton: bool,
) -> torch.Tensor:
    """Own frame so the tile's fp32 scores are freed before the next tile allocates."""
    scores = bmm_fp32(q_tile_3d, k_slice.transpose(1, 2))
    probs = _causal_softmax_fwd_tile(scores, lse, q_len, q_start, k_end, seq_len, scale, v_slice.dtype, use_triton)
    del scores
    return torch.bmm(probs, v_slice)


def _backward_tile_softmax(
    q_tile_3d: torch.Tensor,
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    dout_tile_3d: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor | None,
    q_len: int,
    q_start: int,
    k_end: int,
    seq_len: int,
    scale: float,
    needs_scores_grad: bool,
    needs_value_grad: bool,
    use_triton: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Own frame so fp32 ``scores`` and ``d_p`` are freed before the ``dQ``/``dK``/``dV`` GEMMs run."""
    scores = bmm_fp32(q_tile_3d, k_slice.transpose(1, 2))
    d_p = bmm_fp32(dout_tile_3d, v_slice.transpose(1, 2)) if needs_scores_grad else None
    return _causal_softmax_bwd_tile(
        scores,
        lse,
        d_p,
        delta,
        q_len,
        q_start,
        k_end,
        seq_len,
        scale,
        needs_value_grad,
        q_tile_3d.dtype,
        use_triton,
    )


class _CausalWideAttention(torch.autograd.Function):
    """Tiled causal GQA attention without dense masks or saved score matrices."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, tile_size: int):
        batch, heads, seq_len, dim = query.shape
        kv_heads = key.shape[1]
        v_dim = value.shape[-1]
        group = heads // kv_heads
        bk = batch * kv_heads
        wide = wide_dtype(query.dtype)
        use_triton = triton is not None and query.device.type == "cuda" and query.dtype in CAUSAL_WIDE_DTYPES

        out = torch.empty((batch, seq_len, heads, v_dim), dtype=value.dtype, device=value.device)
        lse = torch.empty((batch, heads, seq_len), dtype=wide, device=query.device)
        k_flat = key.contiguous().view(bk, seq_len, dim)
        v_flat = value.contiguous().view(bk, seq_len, v_dim)

        with _autocast_off(query.device):
            for q_start in range(0, seq_len, tile_size):
                q_end = min(q_start + tile_size, seq_len)
                q_len = q_end - q_start
                q_tile_3d = query[:, :, q_start:q_end, :].contiguous().view(bk, group * q_len, dim)
                out_tile = _forward_tile(
                    q_tile_3d,
                    k_flat[:, :q_end, :],
                    v_flat[:, :q_end, :],
                    lse,
                    q_len,
                    q_start,
                    q_end,
                    seq_len,
                    scale,
                    use_triton,
                )
                out[:, q_start:q_end] = out_tile.view(batch, heads, q_len, v_dim).transpose(1, 2)

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, k_flat, v_flat, out, lse)
            ctx.scale = scale
            ctx.tile_size = tile_size
            ctx.kv_heads = kv_heads
            ctx.use_triton = use_triton
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, k_flat, v_flat, out, lse = ctx.saved_tensors
        batch, heads, seq_len, dim = query.shape
        kv_heads = ctx.kv_heads
        v_dim = v_flat.shape[-1]
        group = heads // kv_heads
        bk = batch * kv_heads
        wide = wide_dtype(query.dtype)
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        needs_scores_grad = needs_q or needs_k

        d_query = torch.empty_like(query) if needs_q else None
        d_k_flat = torch.zeros((bk, seq_len, dim), dtype=wide, device=k_flat.device) if needs_k else None
        d_v_flat = torch.zeros((bk, seq_len, v_dim), dtype=wide, device=v_flat.device) if needs_v else None

        with _autocast_off(query.device):
            grad_out = grad_out.to(out.dtype)
            delta = (
                (grad_out.to(wide) * out.to(wide)).sum(dim=-1).transpose(1, 2).contiguous()
                if needs_scores_grad
                else None
            )
            for q_start in range(0, seq_len, ctx.tile_size):
                q_end = min(q_start + ctx.tile_size, seq_len)
                q_len = q_end - q_start
                q_tile_3d = query[:, :, q_start:q_end, :].contiguous().view(bk, group * q_len, dim)
                dout_tile_3d = grad_out[:, q_start:q_end].transpose(1, 2).contiguous().view(bk, group * q_len, v_dim)
                k_slice = k_flat[:, :q_end, :]
                v_slice = v_flat[:, :q_end, :]
                probs, d_scores = _backward_tile_softmax(
                    q_tile_3d,
                    k_slice,
                    v_slice,
                    dout_tile_3d,
                    lse,
                    delta,
                    q_len,
                    q_start,
                    q_end,
                    seq_len,
                    ctx.scale,
                    needs_scores_grad,
                    needs_v,
                    ctx.use_triton,
                )
                if d_query is not None:
                    d_query[:, :, q_start:q_end, :] = (
                        bmm_fp32(d_scores, k_slice).to(query.dtype).view(batch, heads, q_len, dim)
                    )
                if d_k_flat is not None:
                    bmm_fp32(d_scores.transpose(1, 2), q_tile_3d, out=d_k_flat[:, :q_end, :])
                if d_v_flat is not None:
                    bmm_fp32(probs.transpose(1, 2), dout_tile_3d, out=d_v_flat[:, :q_end, :])

        d_key = None if d_k_flat is None else d_k_flat.to(k_flat.dtype).view(batch, kv_heads, seq_len, dim)
        d_value = None if d_v_flat is None else d_v_flat.to(v_flat.dtype).view(batch, kv_heads, seq_len, v_dim)
        return d_query, d_key, d_value, None, None


def causal_wide_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    q_tile: int | None = None,
) -> torch.Tensor:
    """Causal self-attention over ``[B, H_q, S, D]`` ``query`` and ``[B, H_kv, S, D]`` separate ``key`` / ``value``
    tensors, returning ``[B, S, H_q, D_v]``. Tiles both forward and backward with fp32 scores and zero KV repeat."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"causal_wide_attention expects 4D [B, H, S, D] inputs, got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    batch, heads, seq_len, dim = query.shape
    if key.shape[0] != batch or value.shape[0] != batch or key.shape[2] != seq_len or value.shape[2] != seq_len:
        raise ValueError(
            f"causal_wide_attention requires matching batch and sequence lengths, got "
            f"query={tuple(query.shape)}, key={tuple(key.shape)}, value={tuple(value.shape)}"
        )
    if key.shape[1] != value.shape[1] or heads % key.shape[1] != 0 or key.shape[3] != dim:
        raise ValueError(
            f"causal_wide_attention requires compatible GQA head counts and key width, got "
            f"query={tuple(query.shape)}, key={tuple(key.shape)}, value={tuple(value.shape)}"
        )
    if seq_len == 0:
        return query.new_empty((batch, 0, heads, value.shape[-1]))
    if query.device.type in ("cuda", "cpu"):
        query, key, value = to_autocast_dtype(query, key, value)
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError(
            f"causal_wide_attention requires matching query/key/value dtypes, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}"
        )
    tile_size = select_q_tile(batch, heads, seq_len, q_tile=q_tile)
    return _CausalWideAttention.apply(query, key, value, float(scale), tile_size)


def warm_causal_wide_attention_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and all three backward variants of the causal wide-head softmax kernels rank-locally."""
    if triton is None or device.type != "cuda" or dtype not in CAUSAL_WIDE_DTYPES:
        return
    side = GEMM_ALIGNMENT
    scores = torch.zeros((1, side, side), device=device, dtype=torch.float32)
    lse = torch.zeros((1, 1, side), device=device, dtype=torch.float32)
    d_p = torch.zeros_like(scores)
    delta = torch.zeros_like(lse)
    _causal_softmax_fwd_tile(scores, lse, side, 0, side, side, 1.0, dtype, True)
    _causal_softmax_bwd_tile(scores, lse, d_p, delta, side, 0, side, side, 1.0, True, dtype, True)
    _causal_softmax_bwd_tile(scores, lse, d_p, delta, side, 0, side, side, 1.0, False, dtype, True)
    _causal_softmax_bwd_tile(scores, lse, None, None, side, 0, side, side, 1.0, True, dtype, True)
