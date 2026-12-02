"""Fused strided Triton kernels for Inkling 2's block and message attention residuals: unweighted RMSNorm, softmax
over depth, and weighted sum in fp32 registers with no materialized ``[B, S, K+1, H]`` fp32 stack, plus
deterministic two-stage query gradients and an eager fallback off CUDA."""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

MAX_FUSED_RESIDUAL_BLOCKS = 16
FUSED_RESIDUAL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Deterministic two-stage query-grad reduction bounds: at most 128 partials (~9 MiB at Q=4, H=4608).
_DQ_MAX_TILES = 128
_DQ_MIN_ROWS_PER_TILE = 64
_K0_BLOCK_H = 512


def supports_inkling2_residual() -> bool:
    """Whether the Triton backend for the fused attention residual is importable."""
    return triton is not None


def _can_use_triton(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
) -> bool:
    return (
        triton is not None
        and block_states.is_cuda
        and partial_state.is_cuda
        and queries.device == block_states.device
        and block_states.dtype in FUSED_RESIDUAL_DTYPES
        and partial_state.dtype in FUSED_RESIDUAL_DTYPES
        and queries.dtype in FUSED_RESIDUAL_DTYPES
        and block_states.shape[-2] + 1 <= MAX_FUSED_RESIDUAL_BLOCKS
        and queries.shape[0] <= MAX_FUSED_RESIDUAL_BLOCKS
    )


def _eager_attention_residual(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact fp32 reference: unweighted RMSNorm over stacked blocks + partial, then softmax over depth."""
    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).float()
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = stacked * rstd
    hidden_size = normed.shape[-1]
    q = queries.float().view(-1, hidden_size)
    weights = (normed @ q.t() * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _normalize_strided_layout(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int, int, int]:
    """Return ``(bs, partial, B, S, stride_bs_b, stride_bs_s, stride_bs_k, stride_p_b, stride_p_s)`` without copying
    unit-last-stride 3D/4D inputs."""
    hidden = partial_state.shape[-1]
    k_blocks = block_states.shape[-2]
    if k_blocks > 0 and block_states.stride(-1) != 1:
        block_states = block_states.contiguous()
    if partial_state.stride(-1) != 1:
        partial_state = partial_state.contiguous()

    if partial_state.ndim == 3:
        b_size, s_size = partial_state.shape[0], partial_state.shape[1]
        bs_b = block_states.stride(0) if k_blocks > 0 else 0
        bs_s = block_states.stride(1) if k_blocks > 0 else 0
        bs_k = block_states.stride(2) if k_blocks > 0 else 0
        return (
            block_states,
            partial_state,
            b_size,
            s_size,
            bs_b,
            bs_s,
            bs_k,
            partial_state.stride(0),
            partial_state.stride(1),
        )
    if partial_state.ndim == 2:
        s_size = partial_state.shape[0]
        bs_s = block_states.stride(0) if k_blocks > 0 else 0
        bs_k = block_states.stride(1) if k_blocks > 0 else 0
        return (
            block_states,
            partial_state,
            1,
            s_size,
            0,
            bs_s,
            bs_k,
            0,
            partial_state.stride(0),
        )
    n_rows = math.prod(partial_state.shape[:-1])
    bs_flat = block_states.contiguous().reshape(1, n_rows, k_blocks, hidden)
    p_flat = partial_state.contiguous().reshape(1, n_rows, hidden)
    return (
        bs_flat,
        p_flat,
        1,
        n_rows,
        bs_flat.stride(0),
        bs_flat.stride(1),
        bs_flat.stride(2),
        p_flat.stride(0),
        p_flat.stride(1),
    )


def _block_h_for_m(m_pad: int) -> int:
    return 256 if m_pad <= 8 else 128


if triton is not None:

    @triton.jit(
        do_not_specialize=["S", "Q", "H", "stride_p_b", "stride_p_s"],
        do_not_specialize_on_alignment=["p_ptr"],
    )
    def _k0_rmsnorm_fwd_kernel(
        p_ptr,
        out_ptr,
        rstd_ptr,
        S,
        Q,
        H,
        stride_p_b,
        stride_p_s,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        """K == 0 fast path: unweighted RMSNorm of ``partial_state`` broadcast to all ``Q`` output slots in fp32."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        p_base = b * stride_p_b + s * stride_p_s

        sq_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            x = tl.load(p_ptr + p_base + h_offs, mask=h_offs < H, other=0.0).to(tl.float32)
            sq_sum += x * x
        rstd = tl.rsqrt(tl.sum(sq_sum, axis=0) / H + eps)
        tl.store(rstd_ptr + n, rstd)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            u = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32) * rstd
            for qi in range(0, Q):
                tl.store(out_ptr + n * Q * H + qi * H + h_offs, u, mask=h_mask)

    @triton.jit(
        do_not_specialize=["S", "Q", "H", "stride_p_b", "stride_p_s"],
        do_not_specialize_on_alignment=["p_ptr"],
    )
    def _k0_rmsnorm_bwd_kernel(
        p_ptr,
        grad_out_ptr,
        rstd_ptr,
        d_p_ptr,
        S,
        Q,
        H,
        stride_p_b,
        stride_p_s,
        BLOCK_H: tl.constexpr,
    ):
        """K == 0 backward: sum ``grad_out`` across ``Q`` and backpropagate through unweighted RMSNorm."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        p_base = b * stride_p_b + s * stride_p_s
        rstd = tl.load(rstd_ptr + n)

        dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            x = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            du = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for qi in range(0, Q):
                du += tl.load(grad_out_ptr + n * Q * H + qi * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dot_acc += du * x
        coeff = (rstd * rstd * rstd) * (tl.sum(dot_acc, axis=0) / H)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            x = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            du = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for qi in range(0, Q):
                du += tl.load(grad_out_ptr + n * Q * H + qi * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dx = du * rstd - coeff * x
            tl.store(d_p_ptr + n * H + h_offs, dx.to(d_p_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(
        do_not_specialize=[
            "S",
            "K",
            "Q",
            "H",
            "stride_bs_b",
            "stride_bs_s",
            "stride_bs_k",
            "stride_p_b",
            "stride_p_s",
        ],
        do_not_specialize_on_alignment=["bs_ptr", "p_ptr"],
    )
    def _attn_res_fwd_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        out_ptr,
        rstd_ptr,
        weights_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        eps,
        inv_sqrt_h,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """One token row: fused RMSNorm + attention logits + softmax over depth + weighted sum in fp32."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        q_idx = tl.arange(0, Q_PAD)
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K

        sq_sum = tl.zeros((M_PAD,), dtype=tl.float32)
        dot_qx = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            bs_mask = is_bs[:, None] & h_mask[None, :]
            x_bs = tl.load(
                bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
                mask=bs_mask,
                other=0.0,
            ).to(tl.float32)
            x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            x = tl.where(is_p[:, None], x_p[None, :], x_bs)
            sq_sum += tl.sum(x * x, axis=1)
            for qi in tl.static_range(Q_PAD):
                q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                d_qi = tl.sum(x * q_row[None, :], axis=1)
                dot_qx += tl.where(q_idx[None, :] == qi, d_qi[:, None], 0.0)

        rstd = tl.where(m_valid, tl.rsqrt(sq_sum / H + eps), 0.0)
        tl.store(rstd_ptr + n * m_total + m_idx, rstd, mask=m_valid)

        logits = dot_qx * rstd[:, None] * inv_sqrt_h
        logits = tl.where(m_valid[:, None], logits, float("-inf"))
        max_l = tl.max(logits, axis=0)
        exp_l = tl.where(m_valid[:, None], tl.exp(logits - max_l[None, :]), 0.0)
        sum_exp = tl.sum(exp_l, axis=0)
        w = exp_l / sum_exp[None, :]

        w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
        tl.store(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], w, mask=w_mask)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            bs_mask = is_bs[:, None] & h_mask[None, :]
            x_bs = tl.load(
                bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
                mask=bs_mask,
                other=0.0,
            ).to(tl.float32)
            x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            u = tl.where(is_p[:, None], x_p[None, :], x_bs) * rstd[:, None]
            for qi in tl.static_range(Q_PAD):
                w_qi = tl.sum(tl.where(q_idx[None, :] == qi, w, 0.0), axis=1)
                y_qi = tl.sum(u * w_qi[:, None], axis=0)
                tl.store(out_ptr + n * Q * H + qi * H + h_offs, y_qi, mask=(qi < Q) & h_mask)

    @triton.jit(
        do_not_specialize=[
            "S",
            "K",
            "Q",
            "H",
            "stride_bs_b",
            "stride_bs_s",
            "stride_bs_k",
            "stride_p_b",
            "stride_p_s",
            "save_d_scaled",
            "write_dbs",
            "write_dp",
        ],
        do_not_specialize_on_alignment=["bs_ptr", "p_ptr", "d_bs_ptr", "d_p_ptr"],
    )
    def _attn_res_bwd_dx_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        grad_out_ptr,
        rstd_ptr,
        weights_ptr,
        d_bs_ptr,
        d_p_ptr,
        d_scaled_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        inv_sqrt_h,
        save_d_scaled,
        write_dbs,
        write_dp,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """One token row backward: writes ``d_block_states``, ``d_partial``, and optionally ``d_scaled``."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        q_idx = tl.arange(0, Q_PAD)
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K

        rstd = tl.load(rstd_ptr + n * m_total + m_idx, mask=m_valid, other=0.0)
        w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
        w = tl.load(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], mask=w_mask, other=0.0)

        dot_gx = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
        dot_qx = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            bs_mask = is_bs[:, None] & h_mask[None, :]
            x_bs = tl.load(
                bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
                mask=bs_mask,
                other=0.0,
            ).to(tl.float32)
            x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            x = tl.where(is_p[:, None], x_p[None, :], x_bs)
            for qi in tl.static_range(Q_PAD):
                g_row = tl.load(grad_out_ptr + n * Q * H + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(
                    tl.float32
                )
                q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                dg_qi = tl.sum(x * g_row[None, :], axis=1)
                dq_qi = tl.sum(x * q_row[None, :], axis=1)
                is_q = q_idx[None, :] == qi
                dot_gx += tl.where(is_q, dg_qi[:, None], 0.0)
                dot_qx += tl.where(is_q, dq_qi[:, None], 0.0)

        dw = dot_gx * rstd[:, None]
        c_q = tl.sum(w * dw, axis=0)
        d_scores = w * (dw - c_q[None, :])
        d_scores_scaled = d_scores * inv_sqrt_h

        if save_d_scaled != 0:
            tl.store(
                d_scaled_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :],
                d_scores_scaled * rstd[:, None],
                mask=w_mask,
            )

        if (write_dbs != 0) | (write_dp != 0):
            dot_dux = tl.sum(w * dot_gx + d_scores_scaled * dot_qx, axis=1)
            coeff = (rstd * rstd * rstd) * (dot_dux / H)
            rstd_p = tl.sum(tl.where(is_p, rstd, 0.0), axis=0)
            coeff_p = tl.sum(tl.where(is_p, coeff, 0.0), axis=0)
            w_p = tl.sum(tl.where(is_p[:, None], w, 0.0), axis=0)
            ds_p = tl.sum(tl.where(is_p[:, None], d_scores_scaled, 0.0), axis=0)

            for h0 in range(0, H, BLOCK_H):
                h_offs = h0 + tl.arange(0, BLOCK_H)
                h_mask = h_offs < H
                bs_mask = is_bs[:, None] & h_mask[None, :]
                x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)

                if write_dbs != 0:
                    x_bs = tl.load(
                        bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
                        mask=bs_mask,
                        other=0.0,
                    ).to(tl.float32)
                    du_bs = tl.zeros((M_PAD, BLOCK_H), dtype=tl.float32)
                    du_p = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for qi in tl.static_range(Q_PAD):
                        g_row = tl.load(
                            grad_out_ptr + n * Q * H + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                        ).to(tl.float32)
                        q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                        is_q = q_idx[None, :] == qi
                        w_qi = tl.sum(tl.where(is_q, w, 0.0), axis=1)
                        ds_qi = tl.sum(tl.where(is_q, d_scores_scaled, 0.0), axis=1)
                        du_bs += w_qi[:, None] * g_row[None, :] + ds_qi[:, None] * q_row[None, :]
                        if write_dp != 0:
                            w_p_qi = tl.sum(tl.where(q_idx == qi, w_p, 0.0), axis=0)
                            ds_p_qi = tl.sum(tl.where(q_idx == qi, ds_p, 0.0), axis=0)
                            du_p += w_p_qi * g_row + ds_p_qi * q_row
                    dx_bs = du_bs * rstd[:, None] - coeff[:, None] * x_bs
                    tl.store(
                        d_bs_ptr + n * K * H + m_idx[:, None].to(tl.int64) * H + h_offs[None, :],
                        dx_bs.to(d_bs_ptr.dtype.element_ty),
                        mask=bs_mask,
                    )
                    if write_dp != 0:
                        dx_p = du_p * rstd_p - coeff_p * x_p
                        tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)
                elif write_dp != 0:
                    du_p = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for qi in tl.static_range(Q_PAD):
                        g_row = tl.load(
                            grad_out_ptr + n * Q * H + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                        ).to(tl.float32)
                        q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                        w_p_qi = tl.sum(tl.where(q_idx == qi, w_p, 0.0), axis=0)
                        ds_p_qi = tl.sum(tl.where(q_idx == qi, ds_p, 0.0), axis=0)
                        du_p += w_p_qi * g_row + ds_p_qi * q_row
                    dx_p = du_p * rstd_p - coeff_p * x_p
                    tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(
        do_not_specialize=[
            "N",
            "S",
            "K",
            "Q",
            "H",
            "rows_per_tile",
            "stride_bs_b",
            "stride_bs_s",
            "stride_bs_k",
            "stride_p_b",
            "stride_p_s",
        ],
        do_not_specialize_on_alignment=["bs_ptr", "p_ptr"],
    )
    def _attn_res_bwd_dq_partial_kernel(
        bs_ptr,
        p_ptr,
        d_scaled_ptr,
        dq_partial_ptr,
        N,
        S,
        K,
        Q,
        H,
        rows_per_tile,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Stage-1 deterministic ``d_query`` reduction: each tile sums its slice of token rows with no atomics."""
        tid = tl.program_id(0).to(tl.int64)
        h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        q_idx = tl.arange(0, Q_PAD)
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K
        bs_mask = is_bs[:, None] & h_mask[None, :]
        w_mask = m_valid[:, None] & (q_idx[None, :] < Q)

        n_start = tl.program_id(0) * rows_per_tile
        n_end = tl.minimum(n_start + rows_per_tile, N)
        acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)

        for n_i in range(n_start, n_end):
            n = tl.cast(n_i, tl.int64)
            b = n // S
            s = n % S
            bs_base = b * stride_bs_b + s * stride_bs_s
            p_base = b * stride_p_b + s * stride_p_s

            x_bs = tl.load(
                bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
                mask=bs_mask,
                other=0.0,
            ).to(tl.float32)
            x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            x = tl.where(is_p[:, None], x_p[None, :], x_bs)
            ds = tl.load(d_scaled_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], mask=w_mask, other=0.0)
            for qi in tl.static_range(Q_PAD):
                ds_qi = tl.sum(tl.where(q_idx[None, :] == qi, ds, 0.0), axis=1)
                contrib = tl.sum(ds_qi[:, None] * x, axis=0)
                acc += tl.where((q_idx == qi)[:, None], contrib[None, :], 0.0)

        out_mask = (q_idx[:, None] < Q) & h_mask[None, :]
        tl.store(dq_partial_ptr + tid * Q * H + q_idx[:, None].to(tl.int64) * H + h_offs[None, :], acc, mask=out_mask)


class _Inkling2AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_state: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        leading = partial_state.shape[:-1]
        hidden = partial_state.shape[-1]
        k_blocks = block_states.shape[-2]
        q_count = queries.shape[0]
        queries = queries.contiguous()

        bs, partial, b_size, s_size, bs_b, bs_s, bs_k, p_b, p_s = _normalize_strided_layout(
            block_states, partial_state
        )
        n_rows = b_size * s_size
        out = torch.empty((*leading, q_count, hidden), device=partial_state.device, dtype=torch.float32)

        ctx.bs_shape = block_states.shape
        ctx.bs_dtype = block_states.dtype
        ctx.p_shape = partial_state.shape
        ctx.p_dtype = partial_state.dtype
        ctx.q_dtype = queries.dtype
        ctx.s_size = s_size
        ctx.k_blocks = k_blocks
        ctx.q_count = q_count
        ctx.hidden = hidden
        ctx.strides = (bs_b, bs_s, bs_k, p_b, p_s)

        if n_rows == 0:
            ctx.save_for_backward(bs, partial, queries)
            return out

        if k_blocks == 0:
            rstd = torch.empty((n_rows,), device=partial.device, dtype=torch.float32)
            _k0_rmsnorm_fwd_kernel[(n_rows,)](
                partial,
                out,
                rstd,
                s_size,
                q_count,
                hidden,
                p_b,
                p_s,
                eps,
                BLOCK_H=_K0_BLOCK_H,
                num_warps=4,
            )
            ctx.save_for_backward(partial, queries, rstd)
            return out

        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))
        block_h = _block_h_for_m(m_pad)
        rstd = torch.empty((n_rows, m_total), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32)
        _attn_res_fwd_kernel[(n_rows,)](
            bs,
            partial,
            queries,
            out,
            rstd,
            weights,
            s_size,
            k_blocks,
            q_count,
            hidden,
            bs_b,
            bs_s,
            bs_k,
            p_b,
            p_s,
            eps,
            hidden**-0.5,
            M_PAD=m_pad,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(bs, partial, queries, rstd, weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_dbs, needs_dp, needs_dq = ctx.needs_input_grad[:3]
        if not (needs_dbs or needs_dp or needs_dq):
            return None, None, None, None

        k_blocks = ctx.k_blocks
        q_count = ctx.q_count
        hidden = ctx.hidden
        s_size = ctx.s_size
        bs_b, bs_s, bs_k, p_b, p_s = ctx.strides
        n_rows = math.prod(ctx.p_shape[:-1])

        if n_rows == 0:
            d_bs = torch.empty(ctx.bs_shape, device=grad_out.device, dtype=ctx.bs_dtype) if needs_dbs else None
            d_p = torch.empty(ctx.p_shape, device=grad_out.device, dtype=ctx.p_dtype) if needs_dp else None
            d_q = torch.zeros((q_count, hidden), device=grad_out.device, dtype=ctx.q_dtype) if needs_dq else None
            return d_bs, d_p, d_q, None

        grad_out = grad_out.float().contiguous()

        if k_blocks == 0:
            partial, queries, rstd = ctx.saved_tensors
            d_bs = torch.empty(ctx.bs_shape, device=partial.device, dtype=ctx.bs_dtype) if needs_dbs else None
            d_q = torch.zeros_like(queries) if needs_dq else None
            d_p = None
            if needs_dp:
                d_p = torch.empty(ctx.p_shape, device=partial.device, dtype=ctx.p_dtype)
                _k0_rmsnorm_bwd_kernel[(n_rows,)](
                    partial,
                    grad_out,
                    rstd,
                    d_p,
                    s_size,
                    q_count,
                    hidden,
                    p_b,
                    p_s,
                    BLOCK_H=_K0_BLOCK_H,
                    num_warps=4,
                )
            return d_bs, d_p, d_q, None

        bs, partial, queries, rstd, weights = ctx.saved_tensors
        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))
        block_h = _block_h_for_m(m_pad)

        d_bs = torch.empty(ctx.bs_shape, device=bs.device, dtype=ctx.bs_dtype) if needs_dbs else None
        d_p = torch.empty(ctx.p_shape, device=partial.device, dtype=ctx.p_dtype) if needs_dp else None
        d_scaled = (
            torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32) if needs_dq else None
        )

        _attn_res_bwd_dx_kernel[(n_rows,)](
            bs,
            partial,
            queries,
            grad_out,
            rstd,
            weights,
            d_bs if d_bs is not None else bs,
            d_p if d_p is not None else partial,
            d_scaled if d_scaled is not None else rstd,
            s_size,
            k_blocks,
            q_count,
            hidden,
            bs_b,
            bs_s,
            bs_k,
            p_b,
            p_s,
            hidden**-0.5,
            int(needs_dq),
            int(needs_dbs),
            int(needs_dp),
            M_PAD=m_pad,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            num_warps=4,
        )

        d_q = None
        if needs_dq:
            num_tiles = min(max(1, triton.cdiv(n_rows, _DQ_MIN_ROWS_PER_TILE)), _DQ_MAX_TILES)
            rows_per_tile = triton.cdiv(n_rows, num_tiles)
            dq_partial = torch.empty((num_tiles, q_count, hidden), device=queries.device, dtype=torch.float32)
            _attn_res_bwd_dq_partial_kernel[(num_tiles, triton.cdiv(hidden, block_h))](
                bs,
                partial,
                d_scaled,
                dq_partial,
                n_rows,
                s_size,
                k_blocks,
                q_count,
                hidden,
                rows_per_tile,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                num_warps=4,
            )
            d_q = dq_partial.sum(dim=0).to(ctx.q_dtype)

        return d_bs, d_p, d_q, None


def inkling2_attention_residual(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``[B, S, Q, H]`` fp32 attention residual over ``block_states`` ``[B, S, K, H]`` and ``partial_state``
    ``[B, S, H]`` with ``queries`` ``[Q, H]`` and unweighted RMSNorm ``eps``."""
    if _can_use_triton(block_states, partial_state, queries):
        return _Inkling2AttentionResidual.apply(block_states, partial_state, queries, float(eps))
    return _eager_attention_residual(block_states, partial_state, queries, float(eps))


def warm_inkling2_residual_kernels(
    device: torch.device,
    bs_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    query_dtype: torch.dtype,
    hidden_size: int,
    eps: float,
    *,
    max_blocks: int,
    query_counts: tuple[int, ...],
    needs_query_grad: bool,
) -> None:
    """Compile every block-count and query-count variant this rank's Inkling 2 residual layers run. Rank-local."""
    if triton is None or device.type != "cuda":
        return
    # Representative K values hitting K=0 plus each power-of-2 M_PAD up to max_blocks + 1.
    m_cap = min(max_blocks + 1, MAX_FUSED_RESIDUAL_BLOCKS)
    sample_ks = [0]
    m_pad = 2
    while m_pad <= triton.next_power_of_2(max(m_cap, 2)) and m_pad <= MAX_FUSED_RESIDUAL_BLOCKS:
        k_val = min(m_pad - 1, max_blocks)
        if k_val >= 1 and k_val not in sample_ks:
            sample_ks.append(k_val)
        m_pad *= 2
    seen_q_pads: set[int] = set()
    sample_qs: list[int] = []
    for q_val in query_counts:
        q_pad = max(1, triton.next_power_of_2(q_val))
        if q_pad not in seen_q_pads and q_val <= MAX_FUSED_RESIDUAL_BLOCKS:
            seen_q_pads.add(q_pad)
            sample_qs.append(q_val)
    for k_val in sample_ks:
        for q_val in sample_qs:
            bs = torch.zeros((1, 2, k_val, hidden_size), device=device, dtype=bs_dtype, requires_grad=True)
            partial = torch.zeros((1, 2, hidden_size), device=device, dtype=partial_dtype, requires_grad=True)
            queries = torch.zeros(
                (q_val, hidden_size), device=device, dtype=query_dtype, requires_grad=needs_query_grad
            )
            out = inkling2_attention_residual(bs, partial, queries, eps)
            inputs = (bs, partial, queries) if needs_query_grad else (bs, partial)
            torch.autograd.grad(out.sum(), inputs)
