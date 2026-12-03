"""Fused strided Triton kernels for Inkling 2's block and message attention residuals: single-pass register-resident
RMSNorm + softmax over depth + weighted sum (+ optional fused Gemma-mode RMSNorm + cast) when ``M_PAD * next_pow2(H) <=
8192``, zero-spill L1-cached 1D-accumulator tiled kernels (+ optional fused Gemma-mode RMSNorm + cast) for wider
blocks/widths up to ``K+1 <= 16``, deterministic two-stage query gradients, and an exact eager fallback off CUDA."""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.inkling2_norms_gates import eager_rmsnorm_cast, inkling2_rmsnorm_cast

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
_SINGLE_PASS_MAX_M = 4
_SINGLE_PASS_MAX_H = 4096
# Keep register-resident [M_PAD, BLOCK_H] single-pass working set <= 8192 floats (<= 32 regs/thread at 8 warps),
# routing wider (M_PAD, H) pairs (such as M_PAD >= 4 at H=2304 where BLOCK_H pads to 4096) to the zero-spill
# L1-cached 1D-accumulator tiled kernels.
_SINGLE_PASS_MAX_ELEMENTS = 8192


def supports_inkling2_residual() -> bool:
    """Whether the Triton backend for the fused attention residual is importable."""
    return triton is not None


def _uses_triton(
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


def _can_single_pass(m_pad: int, hidden: int) -> bool:
    if m_pad > _SINGLE_PASS_MAX_M or not (1 <= hidden <= _SINGLE_PASS_MAX_H):
        return False
    block_h = 16 if hidden <= 16 else 1 << (hidden - 1).bit_length()
    return m_pad * block_h <= _SINGLE_PASS_MAX_ELEMENTS


def _eager_attention_residual(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact fp32/fp64 reference: unweighted RMSNorm over stacked blocks + partial, then softmax over depth."""
    compute_dtype = torch.promote_types(
        torch.promote_types(block_states.dtype, partial_state.dtype),
        torch.promote_types(queries.dtype, torch.float32),
    )
    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).to(compute_dtype)
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = stacked * rstd
    hidden_size = normed.shape[-1]
    q = queries.to(compute_dtype).view(-1, hidden_size)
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


def _tiled_block_h_for_m(m_pad: int) -> int:
    # 256 divides Inkling 2 hidden widths (2304 = 9*256, 4608 = 18*256) with zero dead lanes and <= 16 regs/thread
    # for x at M_PAD <= 8, num_warps=4 (128 threads), keeping the full token row hot in L1 across passes.
    return 256 if m_pad <= 8 else 128


if triton is not None:

    @triton.jit(
        do_not_specialize=["S", "Q"],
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
        out_sn,
        out_sq,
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
                tl.store(out_ptr + n * out_sn + tl.cast(qi, tl.int64) * out_sq + h_offs, u, mask=h_mask)

    @triton.jit(
        do_not_specialize=["S", "Q"],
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
        go_sn,
        go_sq,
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
                du += tl.load(
                    grad_out_ptr + n * go_sn + tl.cast(qi, tl.int64) * go_sq + h_offs, mask=h_mask, other=0.0
                ).to(tl.float32)
            dot_acc += du * x
        coeff = (rstd * rstd * rstd) * (tl.sum(dot_acc, axis=0) / H)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            x = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            du = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for qi in range(0, Q):
                du += tl.load(
                    grad_out_ptr + n * go_sn + tl.cast(qi, tl.int64) * go_sq + h_offs, mask=h_mask, other=0.0
                ).to(tl.float32)
            dx = du * rstd - coeff * x
            tl.store(d_p_ptr + n * H + h_offs, dx.to(d_p_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(
        do_not_specialize=["S", "K", "Q"],
    )
    def _attn_res_single_pass_fwd_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        norm_w_ptr,
        out_ptr,
        rstd_ptr,
        weights_ptr,
        rstd_out_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        out_sn,
        out_sq,
        eps,
        norm_eps,
        inv_sqrt_h,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        FUSE_NORM: tl.constexpr,
    ):
        """Single-pass register-resident attention residual (+ optional fused Gemma-mode RMSNorm + cast) for
        ``M_PAD <= 4, H <= 4096``: reads ``block_states`` and ``partial_state`` from HBM exactly once."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K
        bs_mask = is_bs[:, None] & h_mask[None, :]

        x_bs = tl.load(
            bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
            mask=bs_mask,
            other=0.0,
        ).to(tl.float32)
        x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        x = tl.where(is_p[:, None], x_p[None, :], x_bs)

        sq_sum = tl.sum(x * x, axis=1)
        rstd = tl.where(m_valid, tl.rsqrt(sq_sum / H + eps), 0.0)
        tl.store(rstd_ptr + n * m_total + m_idx, rstd, mask=m_valid)
        u = x * rstd[:, None]

        if Q_PAD == 1:
            q_row = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            logits = tl.sum(u * q_row[None, :], axis=1) * inv_sqrt_h
            logits = tl.where(m_valid, logits, float("-inf"))
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(m_valid, tl.exp(logits - max_l), 0.0)
            w = exp_l / tl.sum(exp_l, axis=0)
            tl.store(weights_ptr + n * m_total + m_idx, w, mask=m_valid)
            y = tl.sum(u * w[:, None], axis=0)
            if FUSE_NORM:
                rstd_out = tl.rsqrt(tl.sum(y * y, axis=0) / H + norm_eps)
                tl.store(rstd_out_ptr + n, rstd_out)
                nw = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                y = y * rstd_out * nw
            tl.store(out_ptr + n * H + h_offs, y.to(out_ptr.dtype.element_ty), mask=h_mask)
        else:
            q_idx = tl.arange(0, Q_PAD)
            dot_uq = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            for qi in tl.static_range(Q_PAD):
                q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                d_qi = tl.sum(u * q_row[None, :], axis=1)
                dot_uq += tl.where(q_idx[None, :] == qi, d_qi[:, None], 0.0)
            logits = tl.where(m_valid[:, None], dot_uq * inv_sqrt_h, float("-inf"))
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(m_valid[:, None], tl.exp(logits - max_l[None, :]), 0.0)
            w = exp_l / tl.sum(exp_l, axis=0)[None, :]
            w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
            tl.store(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], w, mask=w_mask)
            for qi in tl.static_range(Q_PAD):
                w_qi = tl.sum(tl.where(q_idx[None, :] == qi, w, 0.0), axis=1)
                y_qi = tl.sum(u * w_qi[:, None], axis=0)
                if FUSE_NORM:
                    rstd_out = tl.rsqrt(tl.sum(y_qi * y_qi, axis=0) / H + norm_eps)
                    tl.store(rstd_out_ptr + n * Q + qi, rstd_out, mask=qi < Q)
                    nw = tl.load(norm_w_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                    y_qi = y_qi * rstd_out * nw
                tl.store(
                    out_ptr + n * out_sn + qi * tl.cast(out_sq, tl.int64) + h_offs,
                    y_qi.to(out_ptr.dtype.element_ty),
                    mask=(qi < Q) & h_mask,
                )

    @triton.jit(
        do_not_specialize=["S", "K", "Q", "save_d_scaled", "write_dbs", "write_dp", "write_dnw"],
    )
    def _attn_res_single_pass_bwd_dx_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        norm_w_ptr,
        grad_out_ptr,
        rstd_ptr,
        weights_ptr,
        rstd_out_ptr,
        d_bs_ptr,
        d_p_ptr,
        d_scaled_ptr,
        d_nw_row_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        go_sn,
        go_sq,
        inv_sqrt_h,
        save_d_scaled,
        write_dbs,
        write_dp,
        write_dnw,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        FUSE_NORM: tl.constexpr,
    ):
        """Single-pass register-resident backward for ``M_PAD <= 4, H <= 4096`` (+ optional fused RMSNorm backward):
        uses exact algebraic identity ``dx = rstd * (du - (<du, u> / H) * u)`` so ``u`` stays in registers with zero
        re-reads of ``block_states`` or ``partial_state``."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K
        bs_mask = is_bs[:, None] & h_mask[None, :]

        rstd = tl.load(rstd_ptr + n * m_total + m_idx, mask=m_valid, other=0.0)
        x_bs = tl.load(
            bs_ptr + bs_base + m_idx[:, None].to(tl.int64) * stride_bs_k + h_offs[None, :],
            mask=bs_mask,
            other=0.0,
        ).to(tl.float32)
        x_p = tl.load(p_ptr + p_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        u = tl.where(is_p[:, None], x_p[None, :], x_bs) * rstd[:, None]

        if Q_PAD == 1:
            w = tl.load(weights_ptr + n * m_total + m_idx, mask=m_valid, other=0.0)
            go = tl.load(grad_out_ptr + n * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            if FUSE_NORM:
                y = tl.sum(u * w[:, None], axis=0)
                rstd_out = tl.load(rstd_out_ptr + n)
                if write_dnw != 0:
                    tl.store(d_nw_row_ptr + n * H + h_offs, go * (y * rstd_out), mask=h_mask)
                nw = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                gw = go * nw
                coeff_out = (rstd_out * rstd_out * rstd_out) * (tl.sum(gw * y, axis=0) / H)
                dy = gw * rstd_out - coeff_out * y
            else:
                dy = go

            q_row = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dw = tl.sum(u * dy[None, :], axis=1)
            dot_uq = tl.sum(u * q_row[None, :], axis=1)
            c = tl.sum(w * dw, axis=0)
            d_scores_scaled = w * (dw - c) * inv_sqrt_h

            if save_d_scaled != 0:
                tl.store(d_scaled_ptr + n * m_total + m_idx, d_scores_scaled * rstd, mask=m_valid)

            if (write_dbs != 0) | (write_dp != 0):
                dot_du_u = w * dw + d_scores_scaled * dot_uq
                du = w[:, None] * dy[None, :] + d_scores_scaled[:, None] * q_row[None, :]
                dx = rstd[:, None] * (du - (dot_du_u / H)[:, None] * u)
                if write_dbs != 0:
                    tl.store(
                        d_bs_ptr + n * K * H + m_idx[:, None].to(tl.int64) * H + h_offs[None, :],
                        dx.to(d_bs_ptr.dtype.element_ty),
                        mask=bs_mask,
                    )
                if write_dp != 0:
                    dx_p = tl.sum(tl.where(is_p[:, None], dx, 0.0), axis=0)
                    tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)
        else:
            q_idx = tl.arange(0, Q_PAD)
            w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
            w = tl.load(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], mask=w_mask, other=0.0)
            dw = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            dot_uq = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            coeff_out_vec = tl.zeros((Q_PAD,), dtype=tl.float32)

            for qi in tl.static_range(Q_PAD):
                is_q = q_idx[None, :] == qi
                go_qi = tl.load(
                    grad_out_ptr + n * go_sn + qi * tl.cast(go_sq, tl.int64) + h_offs,
                    mask=(qi < Q) & h_mask,
                    other=0.0,
                ).to(tl.float32)
                if FUSE_NORM:
                    w_qi = tl.sum(tl.where(is_q, w, 0.0), axis=1)
                    y_qi = tl.sum(u * w_qi[:, None], axis=0)
                    rstd_out = tl.load(rstd_out_ptr + n * Q + qi, mask=qi < Q, other=0.0)
                    if write_dnw != 0:
                        tl.store(
                            d_nw_row_ptr + n * Q * H + qi * H + h_offs,
                            go_qi * (y_qi * rstd_out),
                            mask=(qi < Q) & h_mask,
                        )
                    nw_qi = tl.load(norm_w_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                    gw_qi = go_qi * nw_qi
                    c_out = (rstd_out * rstd_out * rstd_out) * (tl.sum(gw_qi * y_qi, axis=0) / H)
                    coeff_out_vec += tl.where(q_idx == qi, c_out, 0.0)
                    dy_qi = gw_qi * rstd_out - c_out * y_qi
                else:
                    dy_qi = go_qi
                q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                dw_qi = tl.sum(u * dy_qi[None, :], axis=1)
                dq_qi = tl.sum(u * q_row[None, :], axis=1)
                dw += tl.where(is_q, dw_qi[:, None], 0.0)
                dot_uq += tl.where(is_q, dq_qi[:, None], 0.0)

            c_q = tl.sum(w * dw, axis=0)
            d_scores_scaled = w * (dw - c_q[None, :]) * inv_sqrt_h

            if save_d_scaled != 0:
                tl.store(
                    d_scaled_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :],
                    d_scores_scaled * rstd[:, None],
                    mask=w_mask,
                )

            if (write_dbs != 0) | (write_dp != 0):
                dot_du_u = tl.sum(w * dw + d_scores_scaled * dot_uq, axis=1)
                du = tl.zeros((M_PAD, BLOCK_H), dtype=tl.float32)
                for qi in tl.static_range(Q_PAD):
                    is_q = q_idx[None, :] == qi
                    w_qi = tl.sum(tl.where(is_q, w, 0.0), axis=1)
                    ds_qi = tl.sum(tl.where(is_q, d_scores_scaled, 0.0), axis=1)
                    go_qi = tl.load(
                        grad_out_ptr + n * go_sn + qi * tl.cast(go_sq, tl.int64) + h_offs,
                        mask=(qi < Q) & h_mask,
                        other=0.0,
                    ).to(tl.float32)
                    if FUSE_NORM:
                        y_qi = tl.sum(u * w_qi[:, None], axis=0)
                        rstd_out = tl.load(rstd_out_ptr + n * Q + qi, mask=qi < Q, other=0.0)
                        nw_qi = tl.load(norm_w_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                        c_out = tl.sum(tl.where(q_idx == qi, coeff_out_vec, 0.0), axis=0)
                        dy_qi = (go_qi * nw_qi) * rstd_out - c_out * y_qi
                    else:
                        dy_qi = go_qi
                    q_row = tl.load(q_ptr + qi * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(tl.float32)
                    du += w_qi[:, None] * dy_qi[None, :] + ds_qi[:, None] * q_row[None, :]
                dx = rstd[:, None] * (du - (dot_du_u / H)[:, None] * u)
                if write_dbs != 0:
                    tl.store(
                        d_bs_ptr + n * K * H + m_idx[:, None].to(tl.int64) * H + h_offs[None, :],
                        dx.to(d_bs_ptr.dtype.element_ty),
                        mask=bs_mask,
                    )
                if write_dp != 0:
                    dx_p = tl.sum(tl.where(is_p[:, None], dx, 0.0), axis=0)
                    tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(
        do_not_specialize=["S", "K", "Q"],
    )
    def _attn_res_fwd_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        norm_w_ptr,
        out_ptr,
        rstd_ptr,
        weights_ptr,
        rstd_out_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        out_sn,
        out_sq,
        eps,
        norm_eps,
        inv_sqrt_h,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        FUSE_NORM: tl.constexpr,
    ):
        """Zero-spill L1-cached tiled attention residual forward (+ optional fused Gemma-mode RMSNorm + cast): uses
        compact 1D ``(M_PAD,)`` / ``(M_PAD, Q_PAD)`` accumulators so the entire token row stays hot in L1 with zero
        register spills across all ``M_PAD <= 16`` and arbitrary ``H``."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K

        if Q_PAD == 1:
            sq_sum = tl.zeros((M_PAD,), dtype=tl.float32)
            dot_qx = tl.zeros((M_PAD,), dtype=tl.float32)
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
                q_row = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                sq_sum += tl.sum(x * x, axis=1)
                dot_qx += tl.sum(x * q_row[None, :], axis=1)

            rstd = tl.where(m_valid, tl.rsqrt(sq_sum / H + eps), 0.0)
            tl.store(rstd_ptr + n * m_total + m_idx, rstd, mask=m_valid)

            logits = tl.where(m_valid, dot_qx * rstd * inv_sqrt_h, float("-inf"))
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(m_valid, tl.exp(logits - max_l), 0.0)
            w = exp_l / tl.sum(exp_l, axis=0)
            tl.store(weights_ptr + n * m_total + m_idx, w, mask=m_valid)
            wr = w * rstd

            if FUSE_NORM:
                y_sq = tl.full((), 0.0, dtype=tl.float32)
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
                    y = tl.sum(x * wr[:, None], axis=0)
                    y_sq += tl.sum(y * y, axis=0)
                rstd_out = tl.rsqrt(y_sq / H + norm_eps)
                tl.store(rstd_out_ptr + n, rstd_out)
                wr_norm = wr * rstd_out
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
                    nw = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    y = tl.sum(x * wr_norm[:, None], axis=0) * nw
                    tl.store(out_ptr + n * H + h_offs, y.to(out_ptr.dtype.element_ty), mask=h_mask)
            else:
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
                    y = tl.sum(x * wr[:, None], axis=0)
                    tl.store(out_ptr + n * H + h_offs, y.to(out_ptr.dtype.element_ty), mask=h_mask)
        else:
            q_idx = tl.arange(0, Q_PAD)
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
                    q_row = tl.load(q_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(
                        tl.float32
                    )
                    d_qi = tl.sum(x * q_row[None, :], axis=1)
                    dot_qx += tl.where(q_idx[None, :] == qi, d_qi[:, None], 0.0)

            rstd = tl.where(m_valid, tl.rsqrt(sq_sum / H + eps), 0.0)
            tl.store(rstd_ptr + n * m_total + m_idx, rstd, mask=m_valid)

            logits = tl.where(m_valid[:, None], dot_qx * rstd[:, None] * inv_sqrt_h, float("-inf"))
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(m_valid[:, None], tl.exp(logits - max_l[None, :]), 0.0)
            w = exp_l / tl.sum(exp_l, axis=0)[None, :]
            w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
            tl.store(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], w, mask=w_mask)

            if FUSE_NORM:
                y_sq_q = tl.zeros((Q_PAD,), dtype=tl.float32)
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
                        y_sq_q += tl.where(q_idx == qi, tl.sum(y_qi * y_qi, axis=0), 0.0)
                rstd_out_vec = tl.where(q_idx < Q, tl.rsqrt(y_sq_q / H + norm_eps), 0.0)
                tl.store(rstd_out_ptr + n * Q + q_idx, rstd_out_vec, mask=q_idx < Q)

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
                        rstd_out_qi = tl.sum(tl.where(q_idx == qi, rstd_out_vec, 0.0), axis=0)
                        nw_qi = tl.load(
                            norm_w_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                        ).to(tl.float32)
                        y_qi = tl.sum(u * w_qi[:, None], axis=0) * rstd_out_qi * nw_qi
                        tl.store(
                            out_ptr + n * out_sn + tl.cast(qi, tl.int64) * tl.cast(out_sq, tl.int64) + h_offs,
                            y_qi.to(out_ptr.dtype.element_ty),
                            mask=(qi < Q) & h_mask,
                        )
            else:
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
                        tl.store(
                            out_ptr + n * out_sn + tl.cast(qi, tl.int64) * tl.cast(out_sq, tl.int64) + h_offs,
                            y_qi.to(out_ptr.dtype.element_ty),
                            mask=(qi < Q) & h_mask,
                        )

    @triton.jit(
        do_not_specialize=["S", "K", "Q", "save_d_scaled", "write_dbs", "write_dp", "write_dnw"],
    )
    def _attn_res_bwd_dx_kernel(
        bs_ptr,
        p_ptr,
        q_ptr,
        norm_w_ptr,
        grad_out_ptr,
        rstd_ptr,
        weights_ptr,
        rstd_out_ptr,
        d_bs_ptr,
        d_p_ptr,
        d_scaled_ptr,
        d_nw_row_ptr,
        S,
        K,
        Q,
        H,
        stride_bs_b,
        stride_bs_s,
        stride_bs_k,
        stride_p_b,
        stride_p_s,
        go_sn,
        go_sq,
        inv_sqrt_h,
        save_d_scaled,
        write_dbs,
        write_dp,
        write_dnw,
        M_PAD: tl.constexpr,
        Q_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        FUSE_NORM: tl.constexpr,
    ):
        """Zero-spill 2-pass L1-cached tiled backward (+ optional fused RMSNorm backward): uses compact 1D
        accumulators and the exact identity ``dw = rstd_out * <u, gw> - coeff_out * <u, y>`` to complete fused
        RMSNorm + AttnRes backward in exactly 2 passes over ``H``."""
        n = tl.program_id(0).to(tl.int64)
        b = n // S
        s = n % S
        bs_base = b * stride_bs_b + s * stride_bs_s
        p_base = b * stride_p_b + s * stride_p_s
        m_total = K + 1

        m_idx = tl.arange(0, M_PAD)
        m_valid = m_idx < m_total
        is_bs = m_idx < K
        is_p = m_idx == K
        rstd = tl.load(rstd_ptr + n * m_total + m_idx, mask=m_valid, other=0.0)

        if Q_PAD == 1:
            w = tl.load(weights_ptr + n * m_total + m_idx, mask=m_valid, other=0.0)
            rstd_out = tl.load(rstd_out_ptr + n) if FUSE_NORM else tl.full((), 1.0, dtype=tl.float32)
            dot_u_gw = tl.zeros((M_PAD,), dtype=tl.float32)
            dot_u_y = tl.zeros((M_PAD,), dtype=tl.float32)
            dot_uq = tl.zeros((M_PAD,), dtype=tl.float32)
            dot_gw_y = tl.full((), 0.0, dtype=tl.float32)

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
                go = tl.load(grad_out_ptr + n * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                q_row = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                if FUSE_NORM:
                    y = tl.sum(u * w[:, None], axis=0)
                    if write_dnw != 0:
                        tl.store(d_nw_row_ptr + n * H + h_offs, go * (y * rstd_out), mask=h_mask)
                    nw = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    gw = go * nw
                    dot_u_gw += tl.sum(u * gw[None, :], axis=1)
                    dot_u_y += tl.sum(u * y[None, :], axis=1)
                    dot_gw_y += tl.sum(gw * y, axis=0)
                else:
                    dot_u_gw += tl.sum(u * go[None, :], axis=1)
                dot_uq += tl.sum(u * q_row[None, :], axis=1)

            if FUSE_NORM:
                coeff_out = (rstd_out * rstd_out * rstd_out) * (dot_gw_y / H)
                dw = rstd_out * dot_u_gw - coeff_out * dot_u_y
            else:
                coeff_out = tl.full((), 0.0, dtype=tl.float32)
                dw = dot_u_gw

            c = tl.sum(w * dw, axis=0)
            d_scores_scaled = w * (dw - c) * inv_sqrt_h

            if save_d_scaled != 0:
                tl.store(d_scaled_ptr + n * m_total + m_idx, d_scores_scaled * rstd, mask=m_valid)

            if (write_dbs != 0) | (write_dp != 0):
                dot_du_u = w * dw + d_scores_scaled * dot_uq
                inv_h_dot = dot_du_u / H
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
                    go = tl.load(grad_out_ptr + n * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    q_row = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    if FUSE_NORM:
                        y = tl.sum(u * w[:, None], axis=0)
                        nw = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                        dy = (go * nw) * rstd_out - coeff_out * y
                    else:
                        dy = go
                    du = w[:, None] * dy[None, :] + d_scores_scaled[:, None] * q_row[None, :]
                    dx = rstd[:, None] * (du - inv_h_dot[:, None] * u)
                    if write_dbs != 0:
                        tl.store(
                            d_bs_ptr + n * K * H + m_idx[:, None].to(tl.int64) * H + h_offs[None, :],
                            dx.to(d_bs_ptr.dtype.element_ty),
                            mask=bs_mask,
                        )
                    if write_dp != 0:
                        dx_p = tl.sum(tl.where(is_p[:, None], dx, 0.0), axis=0)
                        tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)
        else:
            q_idx = tl.arange(0, Q_PAD)
            w_mask = m_valid[:, None] & (q_idx[None, :] < Q)
            w = tl.load(weights_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :], mask=w_mask, other=0.0)
            if FUSE_NORM:
                rstd_out_vec = tl.load(rstd_out_ptr + n * Q + q_idx, mask=q_idx < Q, other=0.0)
            else:
                rstd_out_vec = tl.full((Q_PAD,), 1.0, dtype=tl.float32)
            dot_u_gw = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            dot_u_y = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            dot_uq = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
            dot_gw_y = tl.zeros((Q_PAD,), dtype=tl.float32)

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
                    is_q = q_idx[None, :] == qi
                    go_qi = tl.load(
                        grad_out_ptr + n * go_sn + tl.cast(qi, tl.int64) * tl.cast(go_sq, tl.int64) + h_offs,
                        mask=(qi < Q) & h_mask,
                        other=0.0,
                    ).to(tl.float32)
                    q_row = tl.load(q_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0).to(
                        tl.float32
                    )
                    if FUSE_NORM:
                        w_qi = tl.sum(tl.where(is_q, w, 0.0), axis=1)
                        y_qi = tl.sum(u * w_qi[:, None], axis=0)
                        rstd_out_qi = tl.sum(tl.where(q_idx == qi, rstd_out_vec, 0.0), axis=0)
                        if write_dnw != 0:
                            tl.store(
                                d_nw_row_ptr + n * Q * H + tl.cast(qi, tl.int64) * H + h_offs,
                                go_qi * (y_qi * rstd_out_qi),
                                mask=(qi < Q) & h_mask,
                            )
                        nw_qi = tl.load(
                            norm_w_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                        ).to(tl.float32)
                        gw_qi = go_qi * nw_qi
                        dg_qi = tl.sum(u * gw_qi[None, :], axis=1)
                        dy_qi = tl.sum(u * y_qi[None, :], axis=1)
                        dot_u_gw += tl.where(is_q, dg_qi[:, None], 0.0)
                        dot_u_y += tl.where(is_q, dy_qi[:, None], 0.0)
                        dot_gw_y += tl.where(q_idx == qi, tl.sum(gw_qi * y_qi, axis=0), 0.0)
                    else:
                        dg_qi = tl.sum(u * go_qi[None, :], axis=1)
                        dot_u_gw += tl.where(is_q, dg_qi[:, None], 0.0)
                    dq_qi = tl.sum(u * q_row[None, :], axis=1)
                    dot_uq += tl.where(is_q, dq_qi[:, None], 0.0)

            if FUSE_NORM:
                coeff_out_vec = (rstd_out_vec * rstd_out_vec * rstd_out_vec) * (dot_gw_y / H)
                dw = rstd_out_vec[None, :] * dot_u_gw - coeff_out_vec[None, :] * dot_u_y
            else:
                coeff_out_vec = tl.zeros((Q_PAD,), dtype=tl.float32)
                dw = dot_u_gw

            c_q = tl.sum(w * dw, axis=0)
            d_scores_scaled = w * (dw - c_q[None, :]) * inv_sqrt_h

            if save_d_scaled != 0:
                tl.store(
                    d_scaled_ptr + n * m_total * Q + m_idx[:, None] * Q + q_idx[None, :],
                    d_scores_scaled * rstd[:, None],
                    mask=w_mask,
                )

            if (write_dbs != 0) | (write_dp != 0):
                dot_du_u = tl.sum(w * dw + d_scores_scaled * dot_uq, axis=1)
                inv_h_dot = dot_du_u / H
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
                    du = tl.zeros((M_PAD, BLOCK_H), dtype=tl.float32)
                    for qi in tl.static_range(Q_PAD):
                        is_q = q_idx[None, :] == qi
                        w_qi = tl.sum(tl.where(is_q, w, 0.0), axis=1)
                        ds_qi = tl.sum(tl.where(is_q, d_scores_scaled, 0.0), axis=1)
                        go_qi = tl.load(
                            grad_out_ptr + n * go_sn + tl.cast(qi, tl.int64) * tl.cast(go_sq, tl.int64) + h_offs,
                            mask=(qi < Q) & h_mask,
                            other=0.0,
                        ).to(tl.float32)
                        q_row = tl.load(
                            q_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                        ).to(tl.float32)
                        if FUSE_NORM:
                            y_qi = tl.sum(u * w_qi[:, None], axis=0)
                            rstd_out_qi = tl.sum(tl.where(q_idx == qi, rstd_out_vec, 0.0), axis=0)
                            c_out_qi = tl.sum(tl.where(q_idx == qi, coeff_out_vec, 0.0), axis=0)
                            nw_qi = tl.load(
                                norm_w_ptr + tl.cast(qi, tl.int64) * H + h_offs, mask=(qi < Q) & h_mask, other=0.0
                            ).to(tl.float32)
                            dy_qi = (go_qi * nw_qi) * rstd_out_qi - c_out_qi * y_qi
                        else:
                            dy_qi = go_qi
                        du += w_qi[:, None] * dy_qi[None, :] + ds_qi[:, None] * q_row[None, :]
                    dx = rstd[:, None] * (du - inv_h_dot[:, None] * u)
                    if write_dbs != 0:
                        tl.store(
                            d_bs_ptr + n * K * H + m_idx[:, None].to(tl.int64) * H + h_offs[None, :],
                            dx.to(d_bs_ptr.dtype.element_ty),
                            mask=bs_mask,
                        )
                    if write_dp != 0:
                        dx_p = tl.sum(tl.where(is_p[:, None], dx, 0.0), axis=0)
                        tl.store(d_p_ptr + n * H + h_offs, dx_p.to(d_p_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(
        do_not_specialize=["N", "S", "K", "Q", "rows_per_tile"],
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


def _run_dq_reduction(
    bs: torch.Tensor,
    partial: torch.Tensor,
    d_scaled: torch.Tensor,
    n_rows: int,
    s_size: int,
    k_blocks: int,
    q_count: int,
    hidden: int,
    strides: tuple[int, int, int, int, int],
    m_pad: int,
    q_pad: int,
    q_dtype: torch.dtype,
) -> torch.Tensor:
    bs_b, bs_s, bs_k, p_b, p_s = strides
    block_h = 256 if m_pad <= 8 else 128
    num_tiles = min(max(1, triton.cdiv(n_rows, _DQ_MIN_ROWS_PER_TILE)), _DQ_MAX_TILES)
    rows_per_tile = triton.cdiv(n_rows, num_tiles)
    dq_partial = torch.empty((num_tiles, q_count, hidden), device=bs.device, dtype=torch.float32)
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
    return dq_partial.sum(dim=0).to(q_dtype)


class _Inkling2AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_state: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        q_first: bool,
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
        out_shape = (q_count, *leading, hidden) if q_first else (*leading, q_count, hidden)
        out = torch.empty(out_shape, device=partial_state.device, dtype=torch.float32)
        out_sn = hidden if q_first else q_count * hidden
        out_sq = n_rows * hidden if q_first else hidden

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
        ctx.q_first = q_first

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
                out_sn,
                out_sq,
                eps,
                BLOCK_H=_K0_BLOCK_H,
                num_warps=4,
            )
            ctx.save_for_backward(partial, queries, rstd)
            return out

        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))
        rstd = torch.empty((n_rows, m_total), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32)

        if _can_single_pass(m_pad, hidden):
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 1024 else 4
            _attn_res_single_pass_fwd_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                queries,
                out,
                rstd,
                weights,
                rstd,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                out_sn,
                out_sq,
                eps,
                0.0,
                hidden**-0.5,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=False,
                num_warps=num_warps,
            )
        else:
            block_h = _tiled_block_h_for_m(m_pad)
            _attn_res_fwd_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                queries,
                out,
                rstd,
                weights,
                rstd,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                out_sn,
                out_sq,
                eps,
                0.0,
                hidden**-0.5,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=False,
                num_warps=4,
            )
        ctx.save_for_backward(bs, partial, queries, rstd, weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_dbs, needs_dp, needs_dq = ctx.needs_input_grad[:3]
        if not (needs_dbs or needs_dp or needs_dq):
            return None, None, None, None, None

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
            return d_bs, d_p, d_q, None, None

        if grad_out.dtype != torch.float32:
            grad_out = grad_out.float()
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        go_sn = hidden if ctx.q_first else q_count * hidden
        go_sq = n_rows * hidden if ctx.q_first else hidden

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
                    go_sn,
                    go_sq,
                    BLOCK_H=_K0_BLOCK_H,
                    num_warps=4,
                )
            return d_bs, d_p, d_q, None, None

        bs, partial, queries, rstd, weights = ctx.saved_tensors
        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))

        d_bs = torch.empty(ctx.bs_shape, device=bs.device, dtype=ctx.bs_dtype) if needs_dbs else None
        d_p = torch.empty(ctx.p_shape, device=partial.device, dtype=ctx.p_dtype) if needs_dp else None
        d_scaled = (
            torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32) if needs_dq else None
        )

        if _can_single_pass(m_pad, hidden):
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 1024 else 4
            _attn_res_single_pass_bwd_dx_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                queries,
                grad_out,
                rstd,
                weights,
                rstd,
                d_bs if d_bs is not None else bs,
                d_p if d_p is not None else partial,
                d_scaled if d_scaled is not None else rstd,
                rstd,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                go_sn,
                go_sq,
                hidden**-0.5,
                int(needs_dq),
                int(needs_dbs),
                int(needs_dp),
                0,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=False,
                num_warps=num_warps,
            )
        else:
            block_h = _tiled_block_h_for_m(m_pad)
            _attn_res_bwd_dx_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                queries,
                grad_out,
                rstd,
                weights,
                rstd,
                d_bs if d_bs is not None else bs,
                d_p if d_p is not None else partial,
                d_scaled if d_scaled is not None else rstd,
                rstd,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                go_sn,
                go_sq,
                hidden**-0.5,
                int(needs_dq),
                int(needs_dbs),
                int(needs_dp),
                0,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=False,
                num_warps=4,
            )

        d_q = (
            _run_dq_reduction(
                bs,
                partial,
                d_scaled,
                n_rows,
                s_size,
                k_blocks,
                q_count,
                hidden,
                ctx.strides,
                m_pad,
                q_pad,
                ctx.q_dtype,
            )
            if needs_dq
            else None
        )
        return d_bs, d_p, d_q, None, None


class _Inkling2AttentionResidualFusedNorm(torch.autograd.Function):
    """Fused attention residual + Gemma-mode RMSNorm + cast directly to ``out_dtype`` across all supported
    ``K + 1 <= 16`` and arbitrary ``H`` (single-pass register-resident when ``M_PAD * next_pow2(H) <= 8192``,
    zero-spill L1-cached tiled otherwise), eliminating intermediate fp32 outputs, separate norm kernels, and casts."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_state: torch.Tensor,
        queries: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float,
        norm_eps: float,
        out_dtype: torch.dtype,
        q_first: bool,
    ) -> torch.Tensor:
        leading = partial_state.shape[:-1]
        hidden = partial_state.shape[-1]
        k_blocks = block_states.shape[-2]
        q_count = queries.shape[0]
        queries = queries.contiguous()
        norm_w = norm_weights if norm_weights.is_contiguous() else norm_weights.contiguous()

        bs, partial, b_size, s_size, bs_b, bs_s, bs_k, p_b, p_s = _normalize_strided_layout(
            block_states, partial_state
        )
        n_rows = b_size * s_size
        out_shape = (q_count, *leading, hidden) if q_first else (*leading, q_count, hidden)
        out = torch.empty(out_shape, device=partial_state.device, dtype=out_dtype)
        out_sn = hidden if q_first else q_count * hidden
        out_sq = n_rows * hidden if q_first else hidden

        ctx.bs_shape = block_states.shape
        ctx.bs_dtype = block_states.dtype
        ctx.p_shape = partial_state.shape
        ctx.p_dtype = partial_state.dtype
        ctx.q_dtype = queries.dtype
        ctx.nw_dtype = norm_weights.dtype
        ctx.s_size = s_size
        ctx.k_blocks = k_blocks
        ctx.q_count = q_count
        ctx.hidden = hidden
        ctx.strides = (bs_b, bs_s, bs_k, p_b, p_s)
        ctx.q_first = q_first

        if n_rows == 0:
            ctx.save_for_backward(bs, partial, queries, norm_w)
            return out

        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))

        rstd = torch.empty((n_rows, m_total), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32)
        rstd_out = torch.empty((n_rows, q_count), device=partial.device, dtype=torch.float32)

        if _can_single_pass(m_pad, hidden):
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 1024 else 4
            _attn_res_single_pass_fwd_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                norm_w,
                out,
                rstd,
                weights,
                rstd_out,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                out_sn,
                out_sq,
                eps,
                norm_eps,
                hidden**-0.5,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=True,
                num_warps=num_warps,
            )
        else:
            block_h = _tiled_block_h_for_m(m_pad)
            _attn_res_fwd_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                norm_w,
                out,
                rstd,
                weights,
                rstd_out,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                out_sn,
                out_sq,
                eps,
                norm_eps,
                hidden**-0.5,
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=True,
                num_warps=4,
            )
        ctx.save_for_backward(bs, partial, queries, norm_w, rstd, weights, rstd_out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_dbs, needs_dp, needs_dq, needs_dnw = ctx.needs_input_grad[:4]
        if not (needs_dbs or needs_dp or needs_dq or needs_dnw):
            return None, None, None, None, None, None, None, None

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
            d_nw = torch.zeros((q_count, hidden), device=grad_out.device, dtype=ctx.nw_dtype) if needs_dnw else None
            return d_bs, d_p, d_q, d_nw, None, None, None, None

        bs, partial, queries, norm_w, rstd, weights, rstd_out = ctx.saved_tensors
        m_total = k_blocks + 1
        m_pad = triton.next_power_of_2(m_total)
        q_pad = max(1, triton.next_power_of_2(q_count))

        grad_out = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        go_sn = hidden if ctx.q_first else q_count * hidden
        go_sq = n_rows * hidden if ctx.q_first else hidden
        d_bs = torch.empty(ctx.bs_shape, device=bs.device, dtype=ctx.bs_dtype) if needs_dbs else None
        d_p = torch.empty(ctx.p_shape, device=partial.device, dtype=ctx.p_dtype) if needs_dp else None
        d_scaled = (
            torch.empty((n_rows, m_total, q_count), device=partial.device, dtype=torch.float32) if needs_dq else None
        )
        d_nw_rows = (
            torch.empty((n_rows, q_count, hidden), device=norm_w.device, dtype=torch.float32) if needs_dnw else None
        )

        if _can_single_pass(m_pad, hidden):
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 1024 else 4
            _attn_res_single_pass_bwd_dx_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                norm_w,
                grad_out,
                rstd,
                weights,
                rstd_out,
                d_bs if d_bs is not None else bs,
                d_p if d_p is not None else partial,
                d_scaled if d_scaled is not None else rstd,
                d_nw_rows if d_nw_rows is not None else rstd_out,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                go_sn,
                go_sq,
                hidden**-0.5,
                int(needs_dq),
                int(needs_dbs),
                int(needs_dp),
                int(needs_dnw),
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=True,
                num_warps=num_warps,
            )
        else:
            block_h = _tiled_block_h_for_m(m_pad)
            _attn_res_bwd_dx_kernel[(n_rows,)](
                bs,
                partial,
                queries,
                norm_w,
                grad_out,
                rstd,
                weights,
                rstd_out,
                d_bs if d_bs is not None else bs,
                d_p if d_p is not None else partial,
                d_scaled if d_scaled is not None else rstd,
                d_nw_rows if d_nw_rows is not None else rstd_out,
                s_size,
                k_blocks,
                q_count,
                hidden,
                bs_b,
                bs_s,
                bs_k,
                p_b,
                p_s,
                go_sn,
                go_sq,
                hidden**-0.5,
                int(needs_dq),
                int(needs_dbs),
                int(needs_dp),
                int(needs_dnw),
                M_PAD=m_pad,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                FUSE_NORM=True,
                num_warps=4,
            )

        d_q = (
            _run_dq_reduction(
                bs,
                partial,
                d_scaled,
                n_rows,
                s_size,
                k_blocks,
                q_count,
                hidden,
                ctx.strides,
                m_pad,
                q_pad,
                ctx.q_dtype,
            )
            if needs_dq
            else None
        )
        d_nw = d_nw_rows.sum(dim=0).to(ctx.nw_dtype) if d_nw_rows is not None else None
        return d_bs, d_p, d_q, d_nw, None, None, None, None


def inkling2_attention_residual(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    *,
    norm_weights: torch.Tensor | None = None,
    norm_eps: float | None = None,
    out_dtype: torch.dtype | None = None,
    q_first: bool = False,
) -> torch.Tensor:
    """``[B, S, Q, H]`` (or ``[Q, B, S, H]`` when ``q_first=True``) attention residual over ``block_states``
    ``[B, S, K, H]`` and ``partial_state`` ``[B, S, H]`` with ``queries`` ``[Q, H]`` and unweighted RMSNorm ``eps``.
    When ``norm_weights`` ``[Q, H]``, ``norm_eps``, and ``out_dtype`` are supplied, fuses the trailing Gemma-mode
    RMSNorm + cast into the same kernel for all ``1 <= K <= 15`` (or chains with ``inkling2_rmsnorm_cast`` for
    ``K == 0`` / unsupported shapes)."""
    if norm_weights is not None:
        if norm_eps is None or out_dtype is None:
            raise ValueError("norm_eps and out_dtype are required when norm_weights is provided.")
        k_blocks = block_states.shape[-2]
        hidden = partial_state.shape[-1]
        if (
            _uses_triton(block_states, partial_state, queries)
            and k_blocks > 0
            and norm_weights.is_cuda
            and norm_weights.device == block_states.device
            and norm_weights.dtype in FUSED_RESIDUAL_DTYPES
            and out_dtype in FUSED_RESIDUAL_DTYPES
            and norm_weights.shape == (queries.shape[0], hidden)
        ):
            return _Inkling2AttentionResidualFusedNorm.apply(
                block_states, partial_state, queries, norm_weights, float(eps), float(norm_eps), out_dtype, q_first
            )
        base = (
            _Inkling2AttentionResidual.apply(block_states, partial_state, queries, float(eps), False)
            if _uses_triton(block_states, partial_state, queries)
            else _eager_attention_residual(block_states, partial_state, queries, float(eps))
        )
        normed = (
            inkling2_rmsnorm_cast(base, norm_weights, float(norm_eps), out_dtype)
            if (base.is_cuda and triton is not None)
            else eager_rmsnorm_cast(base, norm_weights, float(norm_eps), out_dtype)
        )
        return normed.movedim(-2, 0).contiguous() if q_first else normed

    if _uses_triton(block_states, partial_state, queries):
        return _Inkling2AttentionResidual.apply(block_states, partial_state, queries, float(eps), q_first)
    out = _eager_attention_residual(block_states, partial_state, queries, float(eps))
    return out.movedim(-2, 0).contiguous() if q_first else out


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
    norm_weight_dtype: torch.dtype | None = None,
    needs_norm_weight_grad: bool = False,
) -> None:
    """Compile every block-count and query-count variant this rank's Inkling 2 residual layers run (both plain fp32
    and fused RMSNorm+cast). Rank-local."""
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
            targets = [bs, partial, queries] if needs_query_grad else [bs, partial]
            torch.autograd.grad(out.sum(), targets)

            if norm_weight_dtype is not None and k_val > 0 and q_val <= 3:
                nw = torch.ones(
                    (q_val, hidden_size),
                    device=device,
                    dtype=norm_weight_dtype,
                    requires_grad=needs_norm_weight_grad,
                )
                out_n = inkling2_attention_residual(
                    bs,
                    partial,
                    queries,
                    eps,
                    norm_weights=nw,
                    norm_eps=eps,
                    out_dtype=bs_dtype,
                )
                n_targets = list(targets) + ([nw] if needs_norm_weight_grad else [])
                torch.autograd.grad(out_n.sum(), n_targets)
