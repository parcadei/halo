"""Fused single-launch Triton half-width RoPE kernel for GptOss Q and K tensors (forward and backward)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_ROWS_PER_PROGRAM = 16
_ROPE_NUM_WARPS = 4


def _rotate_split_halves_torch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backward: bool = False
) -> torch.Tensor:
    if cos.ndim == x.ndim - 1:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    first_half, second_half = x.chunk(2, dim=-1)
    if backward:
        first_ = first_half * cos + second_half * sin
        second_ = second_half * cos - first_half * sin
    else:
        first_ = first_half * cos - second_half * sin
        second_ = second_half * cos + first_half * sin
    return torch.cat((first_, second_), dim=-1)


if triton is not None:

    @triton.jit(do_not_specialize=["total_rows", "seq_len"])
    def _gptoss_half_rope_qk_gqa_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        out_q_ptr,
        out_k_ptr,
        total_rows,
        seq_len,
        N_Q_HEADS: tl.constexpr,
        N_K_HEADS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        ROWS: tl.constexpr,
        BROADCAST_BATCH: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        """Vectorized 128-bit fused Q+K half-width RoPE processing 1 KV head + its ``GQA_GROUP`` Q heads per CTA,
        loading ``cos``/``sin`` once per GQA group and indexing ``row % seq_len`` when ``BROADCAST_BATCH`` is set."""
        HEAD_DIM: tl.constexpr = 2 * HALF_D
        Q_ROW_STRIDE: tl.constexpr = N_Q_HEADS * HEAD_DIM
        K_ROW_STRIDE: tl.constexpr = N_K_HEADS * HEAD_DIM
        HEAD_ALIGN: tl.constexpr = HEAD_DIM & -HEAD_DIM
        CS_ROW_ALIGN: tl.constexpr = HALF_D & -HALF_D

        row_offs = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
        pid_kv = tl.program_id(1).to(tl.int64)

        total_i64 = tl.cast(total_rows, tl.int64)
        row_mask = row_offs < total_i64
        d_offs = tl.max_contiguous(tl.arange(0, BLOCK_HALF_D), BLOCK_HALF_D)
        d_i64 = d_offs.to(tl.int64)
        mask = row_mask[:, None] & (d_offs[None, :] < HALF_D)

        cs_rows = (row_offs % tl.cast(seq_len, tl.int64)) if BROADCAST_BATCH else row_offs
        cs_row_base = cs_rows * HALF_D
        if CS_ROW_ALIGN > 1:
            cs_row_base = tl.multiple_of(cs_row_base, CS_ROW_ALIGN)
        cs_off = cs_row_base[:, None] + d_i64[None, :]
        c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)

        k_row_off = row_offs * K_ROW_STRIDE + pid_kv * HEAD_DIM
        if HEAD_ALIGN > 1:
            k_row_off = tl.multiple_of(k_row_off, HEAD_ALIGN)
        k_base = k_row_off[:, None] + d_i64[None, :]
        k1 = tl.load(k_ptr + k_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        k2 = tl.load(k_ptr + k_base + HALF_D, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        k_dtype = out_k_ptr.dtype.element_ty
        if BACKWARD:
            yk1 = (k1 * c).to(k_dtype).to(tl.float32) + (k2 * s).to(k_dtype).to(tl.float32)
            yk2 = (k2 * c).to(k_dtype).to(tl.float32) - (k1 * s).to(k_dtype).to(tl.float32)
        else:
            yk1 = (k1 * c).to(k_dtype).to(tl.float32) - (k2 * s).to(k_dtype).to(tl.float32)
            yk2 = (k2 * c).to(k_dtype).to(tl.float32) + (k1 * s).to(k_dtype).to(tl.float32)
        tl.store(out_k_ptr + k_base, yk1.to(k_dtype), mask=mask, eviction_policy="evict_first")
        tl.store(out_k_ptr + k_base + HALF_D, yk2.to(k_dtype), mask=mask, eviction_policy="evict_first")

        q_dtype = out_q_ptr.dtype.element_ty
        q_row_base = row_offs * Q_ROW_STRIDE + pid_kv * (GQA_GROUP * HEAD_DIM)
        for g in tl.static_range(0, GQA_GROUP):
            q_row_off = q_row_base + g * HEAD_DIM
            if HEAD_ALIGN > 1:
                q_row_off = tl.multiple_of(q_row_off, HEAD_ALIGN)
            q_base = q_row_off[:, None] + d_i64[None, :]
            q1 = tl.load(q_ptr + q_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            q2 = tl.load(q_ptr + q_base + HALF_D, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if BACKWARD:
                yq1 = (q1 * c).to(q_dtype).to(tl.float32) + (q2 * s).to(q_dtype).to(tl.float32)
                yq2 = (q2 * c).to(q_dtype).to(tl.float32) - (q1 * s).to(q_dtype).to(tl.float32)
            else:
                yq1 = (q1 * c).to(q_dtype).to(tl.float32) - (q2 * s).to(q_dtype).to(tl.float32)
                yq2 = (q2 * c).to(q_dtype).to(tl.float32) + (q1 * s).to(q_dtype).to(tl.float32)
            tl.store(out_q_ptr + q_base, yq1.to(q_dtype), mask=mask, eviction_policy="evict_first")
            tl.store(out_q_ptr + q_base + HALF_D, yq2.to(q_dtype), mask=mask, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["total_rows", "seq_len"])
    def _gptoss_half_rope_qk_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        out_q_ptr,
        out_k_ptr,
        total_rows,
        seq_len,
        N_Q_HEADS: tl.constexpr,
        N_K_HEADS: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        ROWS: tl.constexpr,
        BROADCAST_BATCH: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        """Vectorized per-head fallback when ``N_Q_HEADS`` is not a multiple of ``N_K_HEADS``."""
        HEAD_DIM: tl.constexpr = 2 * HALF_D
        Q_ROW_STRIDE: tl.constexpr = N_Q_HEADS * HEAD_DIM
        K_ROW_STRIDE: tl.constexpr = N_K_HEADS * HEAD_DIM
        HEAD_ALIGN: tl.constexpr = HEAD_DIM & -HEAD_DIM
        CS_ROW_ALIGN: tl.constexpr = HALF_D & -HALF_D

        row_offs = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
        pid_h = tl.program_id(1)

        total_i64 = tl.cast(total_rows, tl.int64)
        row_mask = row_offs < total_i64
        d_offs = tl.max_contiguous(tl.arange(0, BLOCK_HALF_D), BLOCK_HALF_D)
        d_i64 = d_offs.to(tl.int64)
        mask = row_mask[:, None] & (d_offs[None, :] < HALF_D)

        cs_rows = (row_offs % tl.cast(seq_len, tl.int64)) if BROADCAST_BATCH else row_offs
        cs_row_base = cs_rows * HALF_D
        if CS_ROW_ALIGN > 1:
            cs_row_base = tl.multiple_of(cs_row_base, CS_ROW_ALIGN)
        cs_off = cs_row_base[:, None] + d_i64[None, :]
        c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)

        if pid_h < N_Q_HEADS:
            head_idx = pid_h.to(tl.int64)
            row_off = row_offs * Q_ROW_STRIDE + head_idx * HEAD_DIM
            if HEAD_ALIGN > 1:
                row_off = tl.multiple_of(row_off, HEAD_ALIGN)
            base = row_off[:, None] + d_i64[None, :]
            x1 = tl.load(q_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(q_ptr + base + HALF_D, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            q_dtype = out_q_ptr.dtype.element_ty
            if BACKWARD:
                y1 = (x1 * c).to(q_dtype).to(tl.float32) + (x2 * s).to(q_dtype).to(tl.float32)
                y2 = (x2 * c).to(q_dtype).to(tl.float32) - (x1 * s).to(q_dtype).to(tl.float32)
            else:
                y1 = (x1 * c).to(q_dtype).to(tl.float32) - (x2 * s).to(q_dtype).to(tl.float32)
                y2 = (x2 * c).to(q_dtype).to(tl.float32) + (x1 * s).to(q_dtype).to(tl.float32)
            tl.store(out_q_ptr + base, y1.to(q_dtype), mask=mask, eviction_policy="evict_first")
            tl.store(out_q_ptr + base + HALF_D, y2.to(q_dtype), mask=mask, eviction_policy="evict_first")
        else:
            head_idx = (pid_h - N_Q_HEADS).to(tl.int64)
            row_off = row_offs * K_ROW_STRIDE + head_idx * HEAD_DIM
            if HEAD_ALIGN > 1:
                row_off = tl.multiple_of(row_off, HEAD_ALIGN)
            base = row_off[:, None] + d_i64[None, :]
            x1 = tl.load(k_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(k_ptr + base + HALF_D, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            k_dtype = out_k_ptr.dtype.element_ty
            if BACKWARD:
                y1 = (x1 * c).to(k_dtype).to(tl.float32) + (x2 * s).to(k_dtype).to(tl.float32)
                y2 = (x2 * c).to(k_dtype).to(tl.float32) - (x1 * s).to(k_dtype).to(tl.float32)
            else:
                y1 = (x1 * c).to(k_dtype).to(tl.float32) - (x2 * s).to(k_dtype).to(tl.float32)
                y2 = (x2 * c).to(k_dtype).to(tl.float32) + (x1 * s).to(k_dtype).to(tl.float32)
            tl.store(out_k_ptr + base, y1.to(k_dtype), mask=mask, eviction_policy="evict_first")
            tl.store(out_k_ptr + base + HALF_D, y2.to(k_dtype), mask=mask, eviction_policy="evict_first")


def _normalize_cos_sin(
    cos: torch.Tensor, sin: torch.Tensor, batch: int, seq: int, half_dim: int
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Normalize ``cos``/``sin`` to 2D contiguous tensors without expanding batch-broadcast ``[1, S, ...]`` tables."""
    if cos.ndim == 4:
        cos_3d = cos.squeeze(2)
    elif cos.ndim == 2:
        cos_3d = cos.unsqueeze(0)
    else:
        cos_3d = cos

    if sin.ndim == 4:
        sin_3d = sin.squeeze(2)
    elif sin.ndim == 2:
        sin_3d = sin.unsqueeze(0)
    else:
        sin_3d = sin

    if cos_3d.shape[0] == 1 and sin_3d.shape[0] == 1 and batch > 1:
        cos_2d = cos_3d.reshape(seq, half_dim)
        sin_2d = sin_3d.reshape(seq, half_dim)
        if not cos_2d.is_contiguous():
            cos_2d = cos_2d.contiguous()
        if not sin_2d.is_contiguous():
            sin_2d = sin_2d.contiguous()
        return cos_2d, sin_2d, True

    if cos_3d.shape[0] == 1 and batch > 1:
        cos_3d = cos_3d.expand(batch, seq, half_dim)
    if sin_3d.shape[0] == 1 and batch > 1:
        sin_3d = sin_3d.expand(batch, seq, half_dim)
    cos_2d = cos_3d.reshape(batch * seq, half_dim)
    sin_2d = sin_3d.reshape(batch * seq, half_dim)
    if not cos_2d.is_contiguous():
        cos_2d = cos_2d.contiguous()
    if not sin_2d.is_contiguous():
        sin_2d = sin_2d.contiguous()
    return cos_2d, sin_2d, False


def _launch_half_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    *,
    broadcast_batch: bool,
    backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, n_qh, head_dim = q.shape
    n_kh = k.shape[2]
    half_dim = head_dim // 2
    total_rows = batch * seq
    out_q = torch.empty((batch, seq, n_qh, head_dim), device=q.device, dtype=q.dtype)
    out_k = torch.empty((batch, seq, n_kh, head_dim), device=k.device, dtype=k.dtype)
    if total_rows == 0 or half_dim == 0:
        return out_q, out_k
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    q_3d = q_c.view(total_rows, n_qh, head_dim)
    k_3d = k_c.view(total_rows, n_kh, head_dim)
    oq_3d = out_q.view(total_rows, n_qh, head_dim)
    ok_3d = out_k.view(total_rows, n_kh, head_dim)
    block_half = triton.next_power_of_2(half_dim)
    row_blocks = triton.cdiv(total_rows, _ROWS_PER_PROGRAM)
    if n_kh > 0 and n_qh > 0 and (n_qh % n_kh) == 0:
        grid = (row_blocks, n_kh)
        _gptoss_half_rope_qk_gqa_kernel[grid](
            q_3d,
            k_3d,
            cos_2d,
            sin_2d,
            oq_3d,
            ok_3d,
            total_rows,
            seq,
            N_Q_HEADS=n_qh,
            N_K_HEADS=n_kh,
            GQA_GROUP=n_qh // n_kh,
            HALF_D=half_dim,
            BLOCK_HALF_D=block_half,
            ROWS=_ROWS_PER_PROGRAM,
            BROADCAST_BATCH=broadcast_batch,
            BACKWARD=backward,
            num_warps=_ROPE_NUM_WARPS,
        )
    else:
        grid = (row_blocks, n_qh + n_kh)
        _gptoss_half_rope_qk_kernel[grid](
            q_3d,
            k_3d,
            cos_2d,
            sin_2d,
            oq_3d,
            ok_3d,
            total_rows,
            seq,
            N_Q_HEADS=n_qh,
            N_K_HEADS=n_kh,
            HALF_D=half_dim,
            BLOCK_HALF_D=block_half,
            ROWS=_ROWS_PER_PROGRAM,
            BROADCAST_BATCH=broadcast_batch,
            BACKWARD=backward,
            num_warps=_ROPE_NUM_WARPS,
        )
    return out_q, out_k


class _GptOssHalfWidthRoPEQK(torch.autograd.Function):
    """Fused half-width RoPE over Q and K in one Triton launch per pass (exact torch fallback off CUDA)."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        batch, seq, _, head_dim = q.shape
        half_dim = head_dim // 2
        if triton is None or not (q.is_cuda and k.is_cuda):
            ctx.use_triton = False
            ctx.save_for_backward(cos, sin)
            return _rotate_split_halves_torch(q, cos, sin, backward=False), _rotate_split_halves_torch(
                k, cos, sin, backward=False
            )
        cos_2d, sin_2d, broadcast_batch = _normalize_cos_sin(cos, sin, batch, seq, half_dim)
        ctx.use_triton = True
        ctx.broadcast_batch = broadcast_batch
        ctx.save_for_backward(cos_2d, sin_2d)
        return _launch_half_rope_qk(q, k, cos_2d, sin_2d, broadcast_batch=broadcast_batch, backward=False)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos_saved, sin_saved = ctx.saved_tensors
        if not ctx.use_triton:
            dq = _rotate_split_halves_torch(grad_q, cos_saved, sin_saved, backward=True)
            dk = _rotate_split_halves_torch(grad_k, cos_saved, sin_saved, backward=True)
            return dq, dk, None, None
        dq, dk = _launch_half_rope_qk(
            grad_q, grad_k, cos_saved, sin_saved, broadcast_batch=ctx.broadcast_batch, backward=True
        )
        return dq, dk, None, None


def apply_gptoss_half_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply GptOss split-halves RoPE to ``q [B, S, Hq, D]`` and ``k [B, S, Hkv, D]`` in a single fused launch."""
    return _GptOssHalfWidthRoPEQK.apply(q, k, cos, sin)
