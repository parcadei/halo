"""Fused single-launch Triton half-width RoPE kernel for GptOss Q and K tensors (forward and backward)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_ROWS_PER_PROGRAM = 4


def _rotate_split_halves_torch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backward: bool = False
) -> torch.Tensor:
    first_half, second_half = x.chunk(2, dim=-1)
    if backward:
        first_ = first_half * cos + second_half * sin
        second_ = second_half * cos - first_half * sin
    else:
        first_ = first_half * cos - second_half * sin
        second_ = second_half * cos + first_half * sin
    return torch.cat((first_, second_), dim=-1)


if triton is not None:

    @triton.jit(do_not_specialize=["total_rows"])
    def _gptoss_half_rope_qk_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        out_q_ptr,
        out_k_ptr,
        total_rows,
        n_q_heads,
        half_dim,
        stride_q_row,
        stride_q_head,
        stride_k_row,
        stride_k_head,
        stride_cs_row,
        stride_oq_row,
        stride_oq_head,
        stride_ok_row,
        stride_ok_head,
        BACKWARD: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Rotate both Q and K in one launch; ``pid_h < n_q_heads`` updates Q, ``pid_h >= n_q_heads`` updates K."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        pid_h = tl.program_id(1)

        total_i64 = tl.cast(total_rows, tl.int64)
        half_i64 = tl.cast(half_dim, tl.int64)
        d_offs = tl.arange(0, BLOCK_HALF_D)
        d_mask = d_offs < half_dim
        d_i64 = d_offs.to(tl.int64)
        scs_r = tl.cast(stride_cs_row, tl.int64)

        if pid_h < n_q_heads:
            head_idx = pid_h.to(tl.int64)
            sq_r = tl.cast(stride_q_row, tl.int64)
            sq_h = tl.cast(stride_q_head, tl.int64)
            soq_r = tl.cast(stride_oq_row, tl.int64)
            soq_h = tl.cast(stride_oq_head, tl.int64)
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = d_mask & (row < total_i64)
                cs_off = row * scs_r + d_i64
                c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
                s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
                in_base = row * sq_r + head_idx * sq_h
                out_base = row * soq_r + head_idx * soq_h
                x1 = tl.load(q_ptr + in_base + d_i64, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(q_ptr + in_base + half_i64 + d_i64, mask=mask, other=0.0).to(tl.float32)
                if BACKWARD:
                    y1 = x1 * c + x2 * s
                    y2 = x2 * c - x1 * s
                else:
                    y1 = x1 * c - x2 * s
                    y2 = x2 * c + x1 * s
                tl.store(out_q_ptr + out_base + d_i64, y1.to(out_q_ptr.dtype.element_ty), mask=mask)
                tl.store(out_q_ptr + out_base + half_i64 + d_i64, y2.to(out_q_ptr.dtype.element_ty), mask=mask)
        else:
            head_idx = (pid_h - n_q_heads).to(tl.int64)
            sk_r = tl.cast(stride_k_row, tl.int64)
            sk_h = tl.cast(stride_k_head, tl.int64)
            sok_r = tl.cast(stride_ok_row, tl.int64)
            sok_h = tl.cast(stride_ok_head, tl.int64)
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = d_mask & (row < total_i64)
                cs_off = row * scs_r + d_i64
                c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
                s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
                in_base = row * sk_r + head_idx * sk_h
                out_base = row * sok_r + head_idx * sok_h
                x1 = tl.load(k_ptr + in_base + d_i64, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(k_ptr + in_base + half_i64 + d_i64, mask=mask, other=0.0).to(tl.float32)
                if BACKWARD:
                    y1 = x1 * c + x2 * s
                    y2 = x2 * c - x1 * s
                else:
                    y1 = x1 * c - x2 * s
                    y2 = x2 * c + x1 * s
                tl.store(out_k_ptr + out_base + d_i64, y1.to(out_k_ptr.dtype.element_ty), mask=mask)
                tl.store(out_k_ptr + out_base + half_i64 + d_i64, y2.to(out_k_ptr.dtype.element_ty), mask=mask)


def _normalize_cos_sin(
    cos: torch.Tensor, sin: torch.Tensor, batch: int, seq: int, half_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize ``[B, S, 1, half_d]`` or ``[B, S, half_d]`` to contiguous ``[B * S, half_d]``."""
    cos_3d = cos.squeeze(2) if cos.ndim == 4 else cos
    sin_3d = sin.squeeze(2) if sin.ndim == 4 else sin
    if cos_3d.shape[0] == 1 and batch > 1:
        cos_3d = cos_3d.expand(batch, seq, half_dim)
        sin_3d = sin_3d.expand(batch, seq, half_dim)
    return cos_3d.reshape(batch * seq, half_dim).contiguous(), sin_3d.reshape(batch * seq, half_dim).contiguous()


def _launch_half_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos_2d: torch.Tensor, sin_2d: torch.Tensor, *, backward: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, n_qh, head_dim = q.shape
    n_kh = k.shape[2]
    half_dim = head_dim // 2
    total_rows = batch * seq
    out_q = torch.empty((batch, seq, n_qh, head_dim), device=q.device, dtype=q.dtype)
    out_k = torch.empty((batch, seq, n_kh, head_dim), device=k.device, dtype=k.dtype)
    if total_rows == 0:
        return out_q, out_k
    q_3d = q.contiguous().view(total_rows, n_qh, head_dim)
    k_3d = k.contiguous().view(total_rows, n_kh, head_dim)
    oq_3d = out_q.view(total_rows, n_qh, head_dim)
    ok_3d = out_k.view(total_rows, n_kh, head_dim)
    block_half = triton.next_power_of_2(half_dim)
    grid = (triton.cdiv(total_rows, _ROWS_PER_PROGRAM), n_qh + n_kh)
    _gptoss_half_rope_qk_kernel[grid](
        q_3d,
        k_3d,
        cos_2d,
        sin_2d,
        oq_3d,
        ok_3d,
        total_rows,
        n_qh,
        half_dim,
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        cos_2d.stride(0),
        oq_3d.stride(0),
        oq_3d.stride(1),
        ok_3d.stride(0),
        ok_3d.stride(1),
        BACKWARD=backward,
        BLOCK_HALF_D=block_half,
        ROWS=_ROWS_PER_PROGRAM,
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
        cos_2d, sin_2d = _normalize_cos_sin(cos, sin, batch, seq, half_dim)
        ctx.use_triton = True
        ctx.save_for_backward(cos_2d, sin_2d)
        return _launch_half_rope_qk(q, k, cos_2d, sin_2d, backward=False)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos_saved, sin_saved = ctx.saved_tensors
        if not ctx.use_triton:
            dq = _rotate_split_halves_torch(grad_q, cos_saved, sin_saved, backward=True)
            dk = _rotate_split_halves_torch(grad_k, cos_saved, sin_saved, backward=True)
            return dq, dk, None, None
        dq, dk = _launch_half_rope_qk(grad_q, grad_k, cos_saved, sin_saved, backward=True)
        return dq, dk, None, None


def apply_gptoss_half_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply GptOss split-halves RoPE to ``q [B, S, Hq, D]`` and ``k [B, S, Hkv, D]`` in a single fused launch."""
    return _GptOssHalfWidthRoPEQK.apply(q, k, cos, sin)
