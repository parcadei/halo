"""Tiled causal wide-head attention and Split-D FlashAttention for ultra-long CUDA sequences at width 512."""

from __future__ import annotations

import contextlib
import math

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

# Target byte budget for one fallback tile's fp32 score matrix [B * H_q, Q_tile, S].
_SCORE_TILE_BUDGET_BYTES = 256 * 2**20
_MAX_Q_TILE = 1024
_FWD_BLOCK_K = 1024

# Split-D FlashAttention constants for D=512 global layers (4 quarters x 128).
# Below 65536 tokens, cuBLAS WGMMA tiled attention (_CausalWideAttention) keeps peak score memory <= 256 MiB and
# runs ~15-20x faster on Hopper than register-heavy Split-D Triton; reserve Split-D for ultra-long sequences >= 65536.
_SPLIT_D = 512
_SPLIT_Q = 128
_SPLIT_D512_MIN_SEQ = 65536
_LOG2E = 1.0 / math.log(2.0)


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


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


def _uses_split_d512_flash(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, q_tile: int | None) -> bool:
    return (
        triton is not None
        and q_tile is None
        and query.is_cuda
        and query.dtype in CAUSAL_WIDE_DTYPES
        and query.shape[2] >= _SPLIT_D512_MIN_SEQ
        and query.shape[-1] == _SPLIT_D
        and key.shape[-1] == _SPLIT_D
        and value.shape[-1] == _SPLIT_D
    )


if triton is not None:

    @triton.jit(
        do_not_specialize=["batch", "seq_len", "num_q_heads", "num_kv_heads", "gqa_group"],
        do_not_specialize_on_alignment=["q_ptr", "k_ptr", "v_ptr", "o_ptr", "lse_ptr"],
    )
    def _split_d512_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        batch,
        seq_len,
        num_q_heads,
        num_kv_heads,
        gqa_group,
        qk_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Online-softmax causal FlashAttention-2 for ``D=512`` split into four 128-wide quarters so SMEM stays
        <= 64 KiB and registers stay < 200/thread with zero ``O(S^2)`` HBM traffic."""
        zero64 = tl.full((), 0, tl.int64)
        q_start = tl.program_id(0) * BLOCK_M
        bh_q = zero64 + tl.program_id(1)
        batch64 = zero64 + batch
        hq64 = zero64 + num_q_heads
        hkv64 = zero64 + num_kv_heads
        gqa64 = zero64 + gqa_group
        seq64 = zero64 + seq_len
        if bh_q >= batch64 * hq64:
            return
        b = bh_q // hq64
        h_q = bh_q % hq64
        h_kv = h_q // gqa64
        bh_kv = b * hkv64 + h_kv

        q_offs = q_start + tl.arange(0, BLOCK_M)
        q_mask = q_offs < seq_len
        q_offs64 = q_offs.to(tl.int64)
        q_head_base = bh_q * seq64 * 512
        kv_head_base = bh_kv * seq64 * 512

        o0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        d_lane = tl.arange(0, 128)
        causal_end = tl.minimum(q_start + BLOCK_M, seq_len)

        for k_start in range(0, causal_end, BLOCK_N):
            k_offs = k_start + tl.arange(0, BLOCK_N)
            k_mask = k_offs < seq_len
            k_offs64 = k_offs.to(tl.int64)

            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for d_off in tl.range(0, 512, 128, num_stages=INNER_STAGES):
                d_cols = d_off + d_lane
                q_tile = tl.load(
                    q_ptr + q_head_base + q_offs64[:, None] * 512 + d_cols[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                k_tile = tl.load(
                    k_ptr + kv_head_base + k_offs64[:, None] * 512 + d_cols[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                if IS_FP32:
                    s = tl.dot(q_tile, tl.trans(k_tile), acc=s, input_precision="ieee")
                else:
                    s = tl.dot(q_tile, tl.trans(k_tile), acc=s)

            s = s * qk_scale
            valid = (k_offs[None, :] <= q_offs[:, None]) & k_mask[None, :] & q_mask[:, None]
            s_masked = tl.where(valid, s, -float("inf"))
            m_ij = tl.max(s_masked, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(
                m_i == -float("inf"),
                0.0,
                tl.exp2(tl.where(m_i == -float("inf"), -float("inf"), m_i - m_new)),
            )
            p = tl.where(valid, tl.exp2(tl.where(valid, s_masked - m_new[:, None], -float("inf"))), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            p_cast = p.to(v_ptr.dtype.element_ty)
            o0 = o0 * alpha[:, None]
            v0 = tl.load(
                v_ptr + kv_head_base + k_offs64[:, None] * 512 + d_lane[None, :], mask=k_mask[:, None], other=0.0
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                o0 = tl.dot(p_cast, v0, acc=o0, input_precision="ieee")
            else:
                o0 = tl.dot(p_cast, v0, acc=o0)

            o1 = o1 * alpha[:, None]
            v1 = tl.load(
                v_ptr + kv_head_base + k_offs64[:, None] * 512 + (128 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                o1 = tl.dot(p_cast, v1, acc=o1, input_precision="ieee")
            else:
                o1 = tl.dot(p_cast, v1, acc=o1)

            o2 = o2 * alpha[:, None]
            v2 = tl.load(
                v_ptr + kv_head_base + k_offs64[:, None] * 512 + (256 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                o2 = tl.dot(p_cast, v2, acc=o2, input_precision="ieee")
            else:
                o2 = tl.dot(p_cast, v2, acc=o2)

            o3 = o3 * alpha[:, None]
            v3 = tl.load(
                v_ptr + kv_head_base + k_offs64[:, None] * 512 + (384 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                o3 = tl.dot(p_cast, v3, acc=o3, input_precision="ieee")
            else:
                o3 = tl.dot(p_cast, v3, acc=o3)

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse_log2 = m_i + tl.log2(tl.where(l_i > 0.0, l_i, 1.0))
        tl.store(lse_ptr + bh_q * seq64 + q_offs64, lse_log2, mask=q_mask)

        # Write directly in [B, S, H_q, 512] layout so no output transpose copy is needed.
        o_base = (b * seq64 * hq64 + h_q) * 512
        o_row_ptrs = o_ptr + o_base + q_offs64[:, None] * (hq64 * 512)
        out_ty = o_ptr.dtype.element_ty
        tl.store(o_row_ptrs + d_lane[None, :], (o0 * inv_l[:, None]).to(out_ty), mask=q_mask[:, None])
        tl.store(o_row_ptrs + (128 + d_lane)[None, :], (o1 * inv_l[:, None]).to(out_ty), mask=q_mask[:, None])
        tl.store(o_row_ptrs + (256 + d_lane)[None, :], (o2 * inv_l[:, None]).to(out_ty), mask=q_mask[:, None])
        tl.store(o_row_ptrs + (384 + d_lane)[None, :], (o3 * inv_l[:, None]).to(out_ty), mask=q_mask[:, None])

    @triton.jit(do_not_specialize=["batch", "seq_len", "num_q_heads"])
    def _bwd_preprocess_delta_kernel(
        o_ptr,
        do_ptr,
        delta_ptr,
        batch,
        seq_len,
        num_q_heads,
        dim,
        D_ALIGNED: tl.constexpr,
        EXACT_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Compute ``delta[b, h_q, s] = sum_d(dO[b, s, h_q, d] * O[b, s, h_q, d])`` without fp32 [B, S, H, D]."""
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        hq64 = zero64 + num_q_heads
        seq64 = zero64 + seq_len
        total_rows = (zero64 + batch) * seq64 * hq64
        if row >= total_rows:
            return
        t = row // hq64
        h_q = row % hq64
        b = t // seq64
        s = t % seq64

        if D_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            d_h = tl.multiple_of(dim, 16)
        else:
            d_h = dim
        d64 = zero64 + d_h
        offs = tl.arange(0, BLOCK_D)
        base = row * d64 + offs
        if EXACT_D:
            o_val = tl.load(o_ptr + base).to(tl.float32)
            do_val = tl.load(do_ptr + base).to(tl.float32)
        else:
            d_mask = offs < dim
            o_val = tl.load(o_ptr + base, mask=d_mask, other=0.0).to(tl.float32)
            do_val = tl.load(do_ptr + base, mask=d_mask, other=0.0).to(tl.float32)
        delta = tl.sum(o_val * do_val, axis=0)
        tl.store(delta_ptr + (b * hq64 + h_q) * seq64 + s, delta)

    @triton.jit(
        do_not_specialize=["batch", "seq_len", "num_q_heads", "num_kv_heads", "gqa_group", "write_dk", "write_dv"],
        do_not_specialize_on_alignment=[
            "q_ptr",
            "k_ptr",
            "v_ptr",
            "do_ptr",
            "lse_ptr",
            "delta_ptr",
            "dk_ptr",
            "dv_ptr",
        ],
    )
    def _split_d512_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        batch,
        seq_len,
        num_q_heads,
        num_kv_heads,
        gqa_group,
        scale,
        qk_scale,
        write_dk,
        write_dv,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Atomic-free GQA-aware dK/dV backward: one CTA per (KV-block, b, h_kv) loops over all ``G`` query heads."""
        zero64 = tl.full((), 0, tl.int64)
        k_start = tl.program_id(0) * BLOCK_N
        bh_kv = zero64 + tl.program_id(1)
        batch64 = zero64 + batch
        hq64 = zero64 + num_q_heads
        hkv64 = zero64 + num_kv_heads
        gqa64 = zero64 + gqa_group
        seq64 = zero64 + seq_len
        if bh_kv >= batch64 * hkv64:
            return
        b = bh_kv // hkv64
        h_kv = bh_kv % hkv64
        kv_head_base = bh_kv * seq64 * 512

        k_offs = k_start + tl.arange(0, BLOCK_N)
        k_mask = k_offs < seq_len
        k_offs64 = k_offs.to(tl.int64)
        d_lane = tl.arange(0, 128)

        dk0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk2 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk3 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)

        dv0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv2 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv3 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)

        q_begin = (k_start // BLOCK_M) * BLOCK_M
        in_ty = q_ptr.dtype.element_ty

        for g in range(0, gqa_group):
            h_q = h_kv * gqa64 + (zero64 + g)
            bh_q = b * hq64 + h_q
            q_head_base = bh_q * seq64 * 512
            do_base = (b * seq64 * hq64 + h_q) * 512

            for q_start in range(q_begin, seq_len, BLOCK_M):
                q_offs = q_start + tl.arange(0, BLOCK_M)
                q_mask = q_offs < seq_len
                q_offs64 = q_offs.to(tl.int64)

                s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for d_off in tl.range(0, 512, 128, num_stages=INNER_STAGES):
                    d_cols = d_off + d_lane
                    q_tile = tl.load(
                        q_ptr + q_head_base + q_offs64[:, None] * 512 + d_cols[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    k_tile = tl.load(
                        k_ptr + kv_head_base + k_offs64[:, None] * 512 + d_cols[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:
                        s = tl.dot(q_tile, tl.trans(k_tile), acc=s, input_precision="ieee")
                    else:
                        s = tl.dot(q_tile, tl.trans(k_tile), acc=s)

                lse_log2 = tl.load(lse_ptr + bh_q * seq64 + q_offs64, mask=q_mask, other=0.0)
                valid = (k_offs[None, :] <= q_offs[:, None]) & q_mask[:, None] & k_mask[None, :]
                p = tl.where(valid, tl.exp2(tl.where(valid, s * qk_scale - lse_log2[:, None], -float("inf"))), 0.0)
                p_t = tl.trans(p.to(in_ty))

                do_row_ptrs = do_ptr + do_base + q_offs64[:, None] * (hq64 * 512)
                dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                # Load each dO quarter once to feed both dV += P^T @ dO and dP += dO @ V^T.
                do0 = tl.load(do_row_ptrs + d_lane[None, :], mask=q_mask[:, None], other=0.0)
                if write_dv != 0:
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dv0 = tl.dot(p_t, do0, acc=dv0, input_precision="ieee")
                    else:
                        dv0 = tl.dot(p_t, do0, acc=dv0)
                if write_dk != 0:
                    v0 = tl.load(
                        v_ptr + kv_head_base + k_offs64[:, None] * 512 + d_lane[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dp = tl.dot(do0, tl.trans(v0), acc=dp, input_precision="ieee")
                    else:
                        dp = tl.dot(do0, tl.trans(v0), acc=dp)

                do1 = tl.load(do_row_ptrs + (128 + d_lane)[None, :], mask=q_mask[:, None], other=0.0)
                if write_dv != 0:
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dv1 = tl.dot(p_t, do1, acc=dv1, input_precision="ieee")
                    else:
                        dv1 = tl.dot(p_t, do1, acc=dv1)
                if write_dk != 0:
                    v1 = tl.load(
                        v_ptr + kv_head_base + k_offs64[:, None] * 512 + (128 + d_lane)[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dp = tl.dot(do1, tl.trans(v1), acc=dp, input_precision="ieee")
                    else:
                        dp = tl.dot(do1, tl.trans(v1), acc=dp)

                do2 = tl.load(do_row_ptrs + (256 + d_lane)[None, :], mask=q_mask[:, None], other=0.0)
                if write_dv != 0:
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dv2 = tl.dot(p_t, do2, acc=dv2, input_precision="ieee")
                    else:
                        dv2 = tl.dot(p_t, do2, acc=dv2)
                if write_dk != 0:
                    v2 = tl.load(
                        v_ptr + kv_head_base + k_offs64[:, None] * 512 + (256 + d_lane)[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dp = tl.dot(do2, tl.trans(v2), acc=dp, input_precision="ieee")
                    else:
                        dp = tl.dot(do2, tl.trans(v2), acc=dp)

                do3 = tl.load(do_row_ptrs + (384 + d_lane)[None, :], mask=q_mask[:, None], other=0.0)
                if write_dv != 0:
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dv3 = tl.dot(p_t, do3, acc=dv3, input_precision="ieee")
                    else:
                        dv3 = tl.dot(p_t, do3, acc=dv3)
                if write_dk != 0:
                    v3 = tl.load(
                        v_ptr + kv_head_base + k_offs64[:, None] * 512 + (384 + d_lane)[None, :],
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dp = tl.dot(do3, tl.trans(v3), acc=dp, input_precision="ieee")
                    else:
                        dp = tl.dot(do3, tl.trans(v3), acc=dp)

                    delta = tl.load(delta_ptr + bh_q * seq64 + q_offs64, mask=q_mask, other=0.0)
                    ds = tl.where(valid, p * (dp - delta[:, None]) * scale, 0.0)
                    ds_t = tl.trans(ds.to(in_ty))

                    q0 = tl.load(
                        q_ptr + q_head_base + q_offs64[:, None] * 512 + d_lane[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dk0 = tl.dot(ds_t, q0, acc=dk0, input_precision="ieee")
                    else:
                        dk0 = tl.dot(ds_t, q0, acc=dk0)

                    q1 = tl.load(
                        q_ptr + q_head_base + q_offs64[:, None] * 512 + (128 + d_lane)[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dk1 = tl.dot(ds_t, q1, acc=dk1, input_precision="ieee")
                    else:
                        dk1 = tl.dot(ds_t, q1, acc=dk1)

                    q2 = tl.load(
                        q_ptr + q_head_base + q_offs64[:, None] * 512 + (256 + d_lane)[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dk2 = tl.dot(ds_t, q2, acc=dk2, input_precision="ieee")
                    else:
                        dk2 = tl.dot(ds_t, q2, acc=dk2)

                    q3 = tl.load(
                        q_ptr + q_head_base + q_offs64[:, None] * 512 + (384 + d_lane)[None, :],
                        mask=q_mask[:, None],
                        other=0.0,
                    )
                    if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                        dk3 = tl.dot(ds_t, q3, acc=dk3, input_precision="ieee")
                    else:
                        dk3 = tl.dot(ds_t, q3, acc=dk3)

        if write_dk != 0:
            dk_ty = dk_ptr.dtype.element_ty
            dk_row_ptrs = dk_ptr + kv_head_base + k_offs64[:, None] * 512
            tl.store(dk_row_ptrs + d_lane[None, :], dk0.to(dk_ty), mask=k_mask[:, None])
            tl.store(dk_row_ptrs + (128 + d_lane)[None, :], dk1.to(dk_ty), mask=k_mask[:, None])
            tl.store(dk_row_ptrs + (256 + d_lane)[None, :], dk2.to(dk_ty), mask=k_mask[:, None])
            tl.store(dk_row_ptrs + (384 + d_lane)[None, :], dk3.to(dk_ty), mask=k_mask[:, None])

        if write_dv != 0:
            dv_ty = dv_ptr.dtype.element_ty
            dv_row_ptrs = dv_ptr + kv_head_base + k_offs64[:, None] * 512
            tl.store(dv_row_ptrs + d_lane[None, :], dv0.to(dv_ty), mask=k_mask[:, None])
            tl.store(dv_row_ptrs + (128 + d_lane)[None, :], dv1.to(dv_ty), mask=k_mask[:, None])
            tl.store(dv_row_ptrs + (256 + d_lane)[None, :], dv2.to(dv_ty), mask=k_mask[:, None])
            tl.store(dv_row_ptrs + (384 + d_lane)[None, :], dv3.to(dv_ty), mask=k_mask[:, None])

    @triton.jit(
        do_not_specialize=["batch", "seq_len", "num_q_heads", "num_kv_heads", "gqa_group"],
        do_not_specialize_on_alignment=["q_ptr", "k_ptr", "v_ptr", "do_ptr", "lse_ptr", "delta_ptr", "dq_ptr"],
    )
    def _split_d512_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        batch,
        seq_len,
        num_q_heads,
        num_kv_heads,
        gqa_group,
        scale,
        qk_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Atomic-free dQ backward: one CTA per (Q-block, b, h_q) looping over causal KV blocks."""
        zero64 = tl.full((), 0, tl.int64)
        q_start = tl.program_id(0) * BLOCK_M
        bh_q = zero64 + tl.program_id(1)
        batch64 = zero64 + batch
        hq64 = zero64 + num_q_heads
        hkv64 = zero64 + num_kv_heads
        gqa64 = zero64 + gqa_group
        seq64 = zero64 + seq_len
        if bh_q >= batch64 * hq64:
            return
        b = bh_q // hq64
        h_q = bh_q % hq64
        h_kv = h_q // gqa64
        bh_kv = b * hkv64 + h_kv

        q_offs = q_start + tl.arange(0, BLOCK_M)
        q_mask = q_offs < seq_len
        q_offs64 = q_offs.to(tl.int64)
        q_head_base = bh_q * seq64 * 512
        kv_head_base = bh_kv * seq64 * 512
        do_base = (b * seq64 * hq64 + h_q) * 512
        do_row_ptrs = do_ptr + do_base + q_offs64[:, None] * (hq64 * 512)

        lse_log2 = tl.load(lse_ptr + bh_q * seq64 + q_offs64, mask=q_mask, other=0.0)
        delta = tl.load(delta_ptr + bh_q * seq64 + q_offs64, mask=q_mask, other=0.0)

        dq0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq2 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq3 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        d_lane = tl.arange(0, 128)
        causal_end = tl.minimum(q_start + BLOCK_M, seq_len)
        in_ty = k_ptr.dtype.element_ty

        for k_start in range(0, causal_end, BLOCK_N):
            k_offs = k_start + tl.arange(0, BLOCK_N)
            k_mask = k_offs < seq_len
            k_offs64 = k_offs.to(tl.int64)

            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for d_off in tl.range(0, 512, 128, num_stages=INNER_STAGES):
                d_cols = d_off + d_lane
                q_tile = tl.load(
                    q_ptr + q_head_base + q_offs64[:, None] * 512 + d_cols[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                k_tile = tl.load(
                    k_ptr + kv_head_base + k_offs64[:, None] * 512 + d_cols[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                if IS_FP32:
                    s = tl.dot(q_tile, tl.trans(k_tile), acc=s, input_precision="ieee")
                else:
                    s = tl.dot(q_tile, tl.trans(k_tile), acc=s)

            valid = (k_offs[None, :] <= q_offs[:, None]) & q_mask[:, None] & k_mask[None, :]
            p = tl.where(valid, tl.exp2(tl.where(valid, s * qk_scale - lse_log2[:, None], -float("inf"))), 0.0)

            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for d_off in tl.range(0, 512, 128, num_stages=INNER_STAGES):
                d_cols = d_off + d_lane
                do_tile = tl.load(do_row_ptrs + d_cols[None, :], mask=q_mask[:, None], other=0.0)
                v_tile = tl.load(
                    v_ptr + kv_head_base + k_offs64[:, None] * 512 + d_cols[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                if IS_FP32:
                    dp = tl.dot(do_tile, tl.trans(v_tile), acc=dp, input_precision="ieee")
                else:
                    dp = tl.dot(do_tile, tl.trans(v_tile), acc=dp)

            ds = tl.where(valid, p * (dp - delta[:, None]) * scale, 0.0).to(in_ty)

            k0 = tl.load(
                k_ptr + kv_head_base + k_offs64[:, None] * 512 + d_lane[None, :], mask=k_mask[:, None], other=0.0
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                dq0 = tl.dot(ds, k0, acc=dq0, input_precision="ieee")
            else:
                dq0 = tl.dot(ds, k0, acc=dq0)

            k1 = tl.load(
                k_ptr + kv_head_base + k_offs64[:, None] * 512 + (128 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                dq1 = tl.dot(ds, k1, acc=dq1, input_precision="ieee")
            else:
                dq1 = tl.dot(ds, k1, acc=dq1)

            k2 = tl.load(
                k_ptr + kv_head_base + k_offs64[:, None] * 512 + (256 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                dq2 = tl.dot(ds, k2, acc=dq2, input_precision="ieee")
            else:
                dq2 = tl.dot(ds, k2, acc=dq2)

            k3 = tl.load(
                k_ptr + kv_head_base + k_offs64[:, None] * 512 + (384 + d_lane)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            if IS_FP32:  # noqa: SIM108 - Triton constexpr branch pruning
                dq3 = tl.dot(ds, k3, acc=dq3, input_precision="ieee")
            else:
                dq3 = tl.dot(ds, k3, acc=dq3)

        dq_ty = dq_ptr.dtype.element_ty
        dq_row_ptrs = dq_ptr + q_head_base + q_offs64[:, None] * 512
        tl.store(dq_row_ptrs + d_lane[None, :], dq0.to(dq_ty), mask=q_mask[:, None])
        tl.store(dq_row_ptrs + (128 + d_lane)[None, :], dq1.to(dq_ty), mask=q_mask[:, None])
        tl.store(dq_row_ptrs + (256 + d_lane)[None, :], dq2.to(dq_ty), mask=q_mask[:, None])
        tl.store(dq_row_ptrs + (384 + d_lane)[None, :], dq3.to(dq_ty), mask=q_mask[:, None])

    @triton.jit(do_not_specialize=["q_len", "q_start", "k_end", "seq_len", "scale"])
    def _causal_softmax_fwd_kernel(
        scores_ptr,
        probs_ptr,
        lse_ptr,
        q_len,
        q_start,
        k_end,
        seq_len,
        scale,
        LOG2E: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        K_ALIGNED: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        q_len64 = zero64 + q_len
        if K_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            k_end_h = tl.multiple_of(k_end, 16)
        else:
            k_end_h = k_end
        k_end64 = zero64 + k_end_h
        local_q = row % q_len64
        q_idx = (zero64 + q_start) + local_q
        valid_keys = q_idx + 1
        row_base = row * k_end64

        max_val = -float("inf")
        sum_exp = 0.0
        for k_off in range(0, valid_keys, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            in_valid = cols < valid_keys
            s = (
                tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                * scale
            )
            s_masked = tl.where(in_valid, s, -float("inf"))
            block_max = tl.max(s_masked, axis=0)
            new_max = tl.maximum(max_val, block_max)
            rescale = tl.where(
                max_val == -float("inf"),
                0.0,
                tl.exp2(tl.where(max_val == -float("inf"), -float("inf"), (max_val - new_max) * LOG2E)),
            )
            sum_exp = sum_exp * rescale + tl.sum(
                tl.where(in_valid, tl.exp2(tl.where(in_valid, (s_masked - new_max) * LOG2E, -float("inf"))), 0.0),
                axis=0,
            )
            max_val = new_max

        log_sum = tl.log(sum_exp)
        if SAVE_LSE:
            bh = row // q_len64
            # Keep LSE centered so adding a large row maximum cannot round away the normalizer.
            tl.store(lse_ptr + 2 * bh * seq_len + q_idx, max_val, eviction_policy="evict_last")
            tl.store(lse_ptr + (2 * bh + 1) * seq_len + q_idx, log_sum, eviction_policy="evict_last")

        zeros = tl.zeros((BLOCK_K,), dtype=probs_ptr.dtype.element_ty)
        for k_off in range(0, k_end, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            in_row = cols < k_end
            if (zero64 + k_off) >= valid_keys:
                tl.store(probs_ptr + row_base + cols, zeros, mask=in_row, eviction_policy="evict_first")
            else:
                in_valid = cols < valid_keys
                s = (
                    tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    * scale
                )
                p = tl.exp(tl.where(in_valid, (s - max_val) - log_sum, -float("inf")))
                tl.store(
                    probs_ptr + row_base + cols,
                    p.to(probs_ptr.dtype.element_ty),
                    mask=in_row,
                    eviction_policy="evict_first",
                )

    @triton.jit(do_not_specialize=["q_len", "q_start", "k_end", "seq_len", "scale"])
    def _causal_softmax_bwd_kernel(
        scores_ptr,
        lse_ptr,
        d_p_ptr,
        probs_ptr,
        d_scores_ptr,
        q_len,
        q_start,
        k_end,
        seq_len,
        scale,
        UNIT_SCALE: tl.constexpr,
        WRITE_PROBS: tl.constexpr,
        K_ALIGNED: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q_idx = q_start + row % q_len
        valid_keys = q_idx + 1
        if K_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            row_base = row * tl.multiple_of(k_end, 16)
        else:
            row_base = row * k_end
        bh = row // q_len
        max_val = tl.load(lse_ptr + 2 * bh * seq_len + q_idx, eviction_policy="evict_last")
        log_sum = tl.load(lse_ptr + (2 * bh + 1) * seq_len + q_idx, eviction_policy="evict_last")
        lanes = tl.arange(0, BLOCK_K)
        partial_dot = tl.zeros((BLOCK_K,), tl.float32)
        for k_off in range(0, valid_keys, BLOCK_K):
            cols = k_off + lanes
            in_valid = cols < valid_keys
            score = tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0)
            if not UNIT_SCALE:
                score *= scale
            p = tl.exp(tl.where(in_valid, (score - max_val) - log_sum, -float("inf")))
            d_p = tl.load(d_p_ptr + row_base + cols, mask=in_valid, other=0.0).to(tl.float32)
            partial_dot += d_p * p
        row_dot = tl.sum(partial_dot, axis=0)

        for k_off in range(0, k_end, BLOCK_K):
            cols = k_off + lanes
            if k_off < valid_keys:
                in_valid = cols < valid_keys
                score = tl.load(scores_ptr + row_base + cols, mask=in_valid, other=0.0, eviction_policy="evict_first")
                if not UNIT_SCALE:
                    score *= scale
                p = tl.exp(tl.where(in_valid, (score - max_val) - log_sum, -float("inf")))
                d_p = tl.load(d_p_ptr + row_base + cols, mask=in_valid, other=0.0).to(tl.float32)
                d_scores = p * (d_p - row_dot)
                if not UNIT_SCALE:
                    d_scores *= scale
                d_scores = tl.where(in_valid, d_scores, 0.0)
            else:
                p = tl.zeros((BLOCK_K,), tl.float32)
                d_scores = tl.zeros((BLOCK_K,), tl.float32)
            if WRITE_PROBS:
                tl.store(probs_ptr + row_base + cols, p.to(probs_ptr.dtype.element_ty), mask=cols < k_end)
            tl.store(d_scores_ptr + row_base + cols, d_scores.to(d_scores_ptr.dtype.element_ty), mask=cols < k_end)


class _SplitD512FlashAttention(torch.autograd.Function):
    """Fused 3-kernel Split-D ``D=512`` Triton FlashAttention-2 with zero ``O(S^2)`` HBM allocations."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float):
        batch, heads, seq_len, _ = query.shape
        kv_heads = key.shape[1]
        gqa_group = heads // kv_heads
        is_fp32 = query.dtype == torch.float32
        block_m = 32 if is_fp32 else 64
        block_n = 32 if is_fp32 else 64
        inner_stages = 1 if is_fp32 else 2

        q_c = query if query.is_contiguous() else query.contiguous()
        k_c = key if key.is_contiguous() else key.contiguous()
        v_c = value if value.is_contiguous() else value.contiguous()
        out = torch.empty((batch, seq_len, heads, _SPLIT_D), dtype=v_c.dtype, device=v_c.device)
        lse = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=q_c.device)

        with _autocast_off(q_c.device):
            grid = (triton.cdiv(seq_len, block_m), batch * heads)
            _split_d512_fwd_kernel[grid](
                q_c,
                k_c,
                v_c,
                out,
                lse,
                batch,
                seq_len,
                heads,
                kv_heads,
                gqa_group,
                float(scale) * _LOG2E,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                INNER_STAGES=inner_stages,
                IS_FP32=is_fp32,
                num_warps=8,
                num_stages=1,
            )

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q_c, k_c, v_c, out, lse)
            ctx.scale = float(scale)
            ctx.kv_heads = kv_heads
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, out, lse = ctx.saved_tensors
        batch, heads, seq_len, _ = q_c.shape
        kv_heads = ctx.kv_heads
        gqa_group = heads // kv_heads
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        if not (needs_q or needs_k or needs_v):
            return None, None, None, None

        is_fp32 = q_c.dtype == torch.float32
        inner_stages = 1 if is_fp32 else 2
        qk_scale = ctx.scale * _LOG2E

        with _autocast_off(q_c.device):
            do_c = grad_out.to(out.dtype).contiguous()
            delta = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=q_c.device)
            if needs_q or needs_k:
                _bwd_preprocess_delta_kernel[(batch * seq_len * heads,)](
                    out,
                    do_c,
                    delta,
                    batch,
                    seq_len,
                    heads,
                    _SPLIT_D,
                    D_ALIGNED=True,
                    EXACT_D=True,
                    BLOCK_D=_SPLIT_D,
                    num_warps=4,
                )

            d_key = torch.empty_like(k_c) if needs_k else None
            d_value = torch.empty_like(v_c) if needs_v else None
            if needs_k or needs_v:
                bm_kv = 32 if is_fp32 else 64
                bn_kv = 32
                grid_kv = (triton.cdiv(seq_len, bn_kv), batch * kv_heads)
                _split_d512_bwd_dkdv_kernel[grid_kv](
                    q_c,
                    k_c,
                    v_c,
                    do_c,
                    lse,
                    delta,
                    d_key if d_key is not None else k_c,
                    d_value if d_value is not None else v_c,
                    batch,
                    seq_len,
                    heads,
                    kv_heads,
                    gqa_group,
                    ctx.scale,
                    qk_scale,
                    1 if needs_k else 0,
                    1 if needs_v else 0,
                    BLOCK_M=bm_kv,
                    BLOCK_N=bn_kv,
                    INNER_STAGES=inner_stages,
                    IS_FP32=is_fp32,
                    num_warps=8,
                    num_stages=1,
                )

            d_query = torch.empty_like(q_c) if needs_q else None
            if needs_q:
                bm_q = 32 if is_fp32 else 64
                bn_q = 32 if is_fp32 else 64
                grid_q = (triton.cdiv(seq_len, bm_q), batch * heads)
                _split_d512_bwd_dq_kernel[grid_q](
                    q_c,
                    k_c,
                    v_c,
                    do_c,
                    lse,
                    delta,
                    d_query,
                    batch,
                    seq_len,
                    heads,
                    kv_heads,
                    gqa_group,
                    ctx.scale,
                    qk_scale,
                    BLOCK_M=bm_q,
                    BLOCK_N=bn_q,
                    INNER_STAGES=inner_stages,
                    IS_FP32=is_fp32,
                    num_warps=8,
                    num_stages=1,
                )

        return d_query, d_key, d_value, None


def _causal_softmax_tile(
    scores: torch.Tensor,
    q_len: int,
    q_start: int,
    scale: float,
    out_dtype: torch.dtype,
    lse: torch.Tensor | None,
    *,
    save_lse: bool,
) -> torch.Tensor:
    """Normalize a causal score tile, optionally rounding the completed probabilities to the GEMM dtype."""
    k_end = scores.shape[-1]
    if lse is not None:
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
            lse.shape[-1],
            scale,
            LOG2E=_LOG2E,
            SAVE_LSE=save_lse,
            K_ALIGNED=(k_end % 16 == 0),
            BLOCK_K=_FWD_BLOCK_K,
            num_warps=8,
        )
        return probs

    q_pos = torch.arange(q_start, q_start + q_len, device=scores.device)
    k_pos = torch.arange(k_end, device=scores.device)
    scores.mul_(scale).view(-1, q_len, k_end).masked_fill_(k_pos[None, :] > q_pos[:, None], -float("inf"))
    return torch.softmax(scores, dim=-1).to(out_dtype)


def _causal_softmax_bwd_tile(
    scores: torch.Tensor,
    lse: torch.Tensor,
    d_p: torch.Tensor,
    q_len: int,
    q_start: int,
    scale: float,
    write_probs: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return optional value GEMM probabilities and overwrite the rounded GEMM gradient with score gradients."""
    k_end = scores.shape[-1]
    probs = torch.empty_like(d_p) if write_probs else None
    _causal_softmax_bwd_kernel[(scores.shape[0] * scores.shape[1],)](
        scores,
        lse,
        d_p,
        probs if probs is not None else d_p,
        d_p,
        q_len,
        q_start,
        k_end,
        lse.shape[-1],
        scale,
        UNIT_SCALE=(scale == 1.0),
        WRITE_PROBS=write_probs,
        K_ALIGNED=(k_end % 16 == 0),
        BLOCK_K=_FWD_BLOCK_K,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return probs, d_p


class _CausalWideAttention(torch.autograd.Function):
    """Tiled causal GQA attention without dense masks or saved score matrices."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, tile_size: int):
        batch, heads, seq_len, dim = query.shape
        kv_heads = key.shape[1]
        v_dim = value.shape[-1]
        group = heads // kv_heads
        bk = batch * kv_heads
        use_triton = triton is not None and query.device.type == "cuda" and query.dtype in CAUSAL_WIDE_DTYPES

        out = torch.empty((batch, seq_len, heads, v_dim), dtype=value.dtype, device=value.device)
        lse = torch.empty((batch, heads, 2, seq_len), dtype=torch.float32, device=query.device) if use_triton else None
        k_flat = key.contiguous().view(bk, seq_len, dim)
        v_flat = value.contiguous().view(bk, seq_len, v_dim)

        save_lse = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        with _autocast_off(query.device):
            for q_start in range(0, seq_len, tile_size):
                q_end = min(q_start + tile_size, seq_len)
                q_len = q_end - q_start
                q_slice = query if (q_start == 0 and q_end == seq_len) else query[:, :, q_start:q_end, :]
                q_tile_3d = (q_slice if q_slice.is_contiguous() else q_slice.contiguous()).view(bk, group * q_len, dim)
                scores = bmm_fp32(q_tile_3d, k_flat[:, :q_end, :].transpose(1, 2))
                probs = _causal_softmax_tile(scores, q_len, q_start, scale, value.dtype, lse, save_lse=save_lse)
                del scores
                out_tile = torch.bmm(probs, v_flat[:, :q_end, :])
                del probs
                out[:, q_start:q_end] = out_tile.view(batch, heads, q_len, v_dim).transpose(1, 2)

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, k_flat, v_flat, lse)
            ctx.scale = scale
            ctx.tile_size = tile_size
            ctx.kv_heads = kv_heads
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, k_flat, v_flat, lse = ctx.saved_tensors
        batch, heads, seq_len, dim = query.shape
        kv_heads = ctx.kv_heads
        v_dim = v_flat.shape[-1]
        group = heads // kv_heads
        bk = batch * kv_heads
        wide = wide_dtype(query.dtype)
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        needs_scores_grad = needs_q or needs_k

        d_query = (
            torch.empty((batch, heads, seq_len, dim), dtype=query.dtype, device=query.device) if needs_q else None
        )
        d_k_flat = torch.zeros((bk, seq_len, dim), dtype=wide, device=k_flat.device) if needs_k else None
        d_v_flat = torch.zeros((bk, seq_len, v_dim), dtype=wide, device=v_flat.device) if needs_v else None

        with _autocast_off(query.device):
            grad_out = grad_out.to(v_flat.dtype)
            direct_bf16_dq = query.is_cuda and query.dtype == torch.bfloat16
            for q_start in range(0, seq_len, ctx.tile_size):
                q_end = min(q_start + ctx.tile_size, seq_len)
                q_len = q_end - q_start
                q_slice = query if (q_start == 0 and q_end == seq_len) else query[:, :, q_start:q_end, :]
                q_tile_3d = (q_slice if q_slice.is_contiguous() else q_slice.contiguous()).view(bk, group * q_len, dim)
                dout_tile_3d = grad_out[:, q_start:q_end].transpose(1, 2).contiguous().view(bk, group * q_len, v_dim)
                k_slice = k_flat[:, :q_end, :]
                v_slice = v_flat[:, :q_end, :]
                scores = bmm_fp32(q_tile_3d, k_slice.transpose(1, 2))
                if needs_scores_grad and lse is not None:
                    d_p = torch.bmm(dout_tile_3d, v_slice.transpose(1, 2))
                    probs, d_scores = _causal_softmax_bwd_tile(scores, lse, d_p, q_len, q_start, ctx.scale, needs_v)
                    del d_p
                else:
                    prob_dtype = wide if needs_scores_grad else v_slice.dtype
                    probs = _causal_softmax_tile(scores, q_len, q_start, ctx.scale, prob_dtype, lse, save_lse=False)
                    if needs_scores_grad:
                        # The value GEMM gradient rounds before softmax backward.
                        d_p = torch.bmm(dout_tile_3d, v_slice.transpose(1, 2)).to(wide)
                        d_scores = torch.ops.aten._softmax_backward_data(d_p, probs, -1, wide)
                        del d_p
                        d_scores = d_scores.mul_(ctx.scale).to(query.dtype)
                del scores
                if d_query is not None:
                    if direct_bf16_dq:
                        if q_start == 0 and q_end == seq_len:
                            torch.bmm(d_scores, k_slice, out=d_query.view(bk, group * q_len, dim))
                        else:
                            d_query[:, :, q_start:q_end, :] = torch.bmm(d_scores, k_slice).view(
                                batch, heads, q_len, dim
                            )
                    else:
                        d_query[:, :, q_start:q_end, :] = (
                            bmm_fp32(d_scores, k_slice).to(query.dtype).view(batch, heads, q_len, dim)
                        )
                if d_k_flat is not None:
                    bmm_fp32(d_scores.transpose(1, 2), q_tile_3d, out=d_k_flat[:, :q_end, :])
                if d_v_flat is not None:
                    bmm_fp32(probs.to(v_flat.dtype).transpose(1, 2), dout_tile_3d, out=d_v_flat[:, :q_end, :])
                del probs
                if needs_scores_grad:
                    del d_scores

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
    tensors, returning ``[B, S, H_q, D_v]``. Uses Split-D FlashAttention for ultra-long CUDA sequences at width 512."""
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
    if batch == 0 or seq_len == 0:
        return query.new_empty((batch, seq_len, heads, value.shape[-1]))
    if query.device.type in ("cuda", "cpu"):
        query, key, value = to_autocast_dtype(query, key, value)
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError(
            f"causal_wide_attention requires matching query/key/value dtypes, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}"
        )
    if _uses_split_d512_flash(query, key, value, q_tile):
        return _SplitD512FlashAttention.apply(query, key, value, float(scale))
    tile_size = select_q_tile(batch, heads, seq_len, q_tile=q_tile)
    return _CausalWideAttention.apply(query, key, value, float(scale), tile_size)


def warm_causal_wide_attention_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the tiled causal softmax forward and backward and the Split-D delta kernels."""
    if triton is None or device.type != "cuda" or dtype not in CAUSAL_WIDE_DTYPES:
        return
    for side in (16, 17):
        scores = torch.zeros((1, side, side), device=device, dtype=torch.float32)
        lse = torch.empty((1, 1, 2, side), device=device, dtype=torch.float32)
        for save_lse in (False, True):
            _causal_softmax_tile(scores, side, 0, 1.0, dtype, lse, save_lse=save_lse)
        for scale in (1.0, 0.5):
            for write_probs in (True, False):
                d_p = torch.zeros(scores.shape, device=device, dtype=dtype)
                _causal_softmax_bwd_tile(scores, lse, d_p, side, 0, scale, write_probs)
    out_w = torch.zeros((1, 4, 1, _SPLIT_D), device=device, dtype=dtype)
    delta_w = torch.empty((1, 1, 4), device=device, dtype=torch.float32)
    _bwd_preprocess_delta_kernel[(4,)](
        out_w,
        out_w,
        delta_w,
        1,
        4,
        1,
        _SPLIT_D,
        D_ALIGNED=True,
        EXACT_D=True,
        BLOCK_D=_SPLIT_D,
        num_warps=4,
    )
