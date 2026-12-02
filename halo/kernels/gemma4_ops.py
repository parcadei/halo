"""Fused Gemma 4 decoder-layer and attention kernels: post-attention 4-way fork norm, post-FFN 5-way merge norm+scale,
and Q/K/V RMSNorm + RoPE with direct ``[B, H, S, D]`` contiguous output (including ``k_eq_v`` single-read KV)."""

from __future__ import annotations

import contextlib

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import wide_dtype

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments without Triton use the eager reference path.
    triton = None
    tl = None

FUSED_GEMMA4_DTYPES = (torch.bfloat16, torch.float32)

_MAX_NORM_DIM = 8192
_MAX_HEAD_DIM = 1024
_MAX_BWD_CTAS = 128


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _norm_num_warps(block_d: int) -> int:
    if block_d <= 256:
        return 4
    if block_d <= 1024:
        return 8
    return 16


def _rope_num_warps(block_half_d: int) -> int:
    if block_half_d <= 256:
        return 4
    return 8


def _uses_triton_norm(tensor: torch.Tensor, dim: int) -> bool:
    return (
        triton is not None
        and tensor.device.type == "cuda"
        and tensor.dtype in FUSED_GEMMA4_DTYPES
        and 0 < dim <= _MAX_NORM_DIM
    )


def _uses_triton_qk_rope(tensor: torch.Tensor, head_dim: int) -> bool:
    return (
        triton is not None
        and tensor.device.type == "cuda"
        and tensor.dtype in FUSED_GEMMA4_DTYPES
        and 0 < head_dim <= _MAX_HEAD_DIM
        and head_dim % 2 == 0
    )


if triton is not None:

    @triton.jit(
        do_not_specialize=["n_rows", "dim", "save_rstd"],
        do_not_specialize_on_alignment=[
            "res_ptr",
            "attn_ptr",
            "w_post_ptr",
            "w_ffn1_ptr",
            "w_ffn2_ptr",
            "w_router_ptr",
            "res_mid_ptr",
            "ffn1_ptr",
            "ffn2_ptr",
            "router_ptr",
            "rstd_attn_ptr",
            "rstd_mid_ptr",
        ],
    )
    def _post_attn_fork_norm_fwd_kernel(
        res_ptr,
        attn_ptr,
        w_post_ptr,
        w_ffn1_ptr,
        w_ffn2_ptr,
        w_router_ptr,
        res_mid_ptr,
        ffn1_ptr,
        ffn2_ptr,
        router_ptr,
        rstd_attn_ptr,
        rstd_mid_ptr,
        n_rows,
        dim,
        scalar_root_size,
        eps_post_attn,
        eps_mid,
        save_rstd,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        if row >= zero64 + n_rows:
            return
        dim64 = zero64 + dim
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        base = row * dim64 + offs
        inv_d = 1.0 / dim

        attn = tl.load(attn_ptr + base, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        rstd_attn = tl.rsqrt(tl.sum(attn * attn, axis=0) * inv_d + eps_post_attn)
        post_attn = (attn * rstd_attn * w_post).to(res_mid_ptr.dtype.element_ty)
        res_mid_q = (res + post_attn.to(tl.float32)).to(res_mid_ptr.dtype.element_ty)
        tl.store(res_mid_ptr + base, res_mid_q, mask=mask)

        mid_f = res_mid_q.to(tl.float32)
        rstd_mid = tl.rsqrt(tl.sum(mid_f * mid_f, axis=0) * inv_d + eps_mid)
        u_mid = mid_f * rstd_mid

        w_ffn1 = tl.load(w_ffn1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_ffn2 = tl.load(w_ffn2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_router = tl.load(w_router_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        ffn1 = (u_mid * w_ffn1).to(ffn1_ptr.dtype.element_ty)
        ffn2 = (u_mid * w_ffn2).to(ffn2_ptr.dtype.element_ty)
        # Round router.norm(res_mid) in-register before applying router.scale * scalar_root_size.
        u_mid_q = u_mid.to(router_ptr.dtype.element_ty).to(tl.float32)
        router_in = (u_mid_q * w_router * scalar_root_size).to(router_ptr.dtype.element_ty)

        tl.store(ffn1_ptr + base, ffn1, mask=mask)
        tl.store(ffn2_ptr + base, ffn2, mask=mask)
        tl.store(router_ptr + base, router_in, mask=mask)

        if save_rstd != 0:
            tl.store(rstd_attn_ptr + row, rstd_attn)
            tl.store(rstd_mid_ptr + row, rstd_mid)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "dim",
            "num_ctas",
            "has_g_res_mid",
            "has_g_ffn1",
            "has_g_ffn2",
            "has_g_router",
            "write_d_res",
            "write_d_attn",
            "write_dw_post",
            "write_dw_ffn1",
            "write_dw_ffn2",
            "write_dw_router",
        ],
        do_not_specialize_on_alignment=[
            "attn_ptr",
            "res_mid_ptr",
            "rstd_attn_ptr",
            "rstd_mid_ptr",
            "w_post_ptr",
            "w_ffn1_ptr",
            "w_ffn2_ptr",
            "w_router_ptr",
            "g_res_mid_ptr",
            "g_ffn1_ptr",
            "g_ffn2_ptr",
            "g_router_ptr",
            "d_res_ptr",
            "d_attn_ptr",
            "pdw_post_ptr",
            "pdw_ffn1_ptr",
            "pdw_ffn2_ptr",
            "pdw_router_ptr",
        ],
    )
    def _post_attn_fork_norm_bwd_kernel(
        attn_ptr,
        res_mid_ptr,
        rstd_attn_ptr,
        rstd_mid_ptr,
        w_post_ptr,
        w_ffn1_ptr,
        w_ffn2_ptr,
        w_router_ptr,
        g_res_mid_ptr,
        g_ffn1_ptr,
        g_ffn2_ptr,
        g_router_ptr,
        d_res_ptr,
        d_attn_ptr,
        pdw_post_ptr,
        pdw_ffn1_ptr,
        pdw_ffn2_ptr,
        pdw_router_ptr,
        n_rows,
        dim,
        num_ctas,
        scalar_root_size,
        has_g_res_mid,
        has_g_ffn1,
        has_g_ffn2,
        has_g_router,
        write_d_res,
        write_d_attn,
        write_dw_post,
        write_dw_ffn1,
        write_dw_ffn2,
        write_dw_router,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        dim64 = zero64 + dim
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        inv_d = 1.0 / dim

        w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_ffn1 = tl.load(w_ffn1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_ffn2 = tl.load(w_ffn2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_router = tl.load(w_router_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        acc_dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_ffn1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_ffn2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_router = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(cta_id, n_rows, num_ctas):
            row64 = zero64 + row
            base = row64 * dim64 + offs

            res_mid_f = tl.load(res_mid_ptr + base, mask=mask, other=0.0).to(tl.float32)
            r_mid = tl.load(rstd_mid_ptr + row64).to(tl.float32)
            u_mid = res_mid_f * r_mid
            u_mid_q = u_mid.to(res_mid_ptr.dtype.element_ty).to(tl.float32)

            g_u = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if has_g_ffn1 != 0:
                gf1 = tl.load(g_ffn1_ptr + base, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gf1 * w_ffn1
                if write_dw_ffn1 != 0:
                    acc_dw_ffn1 = acc_dw_ffn1 + gf1 * u_mid
            if has_g_ffn2 != 0:
                gf2 = tl.load(g_ffn2_ptr + base, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gf2 * w_ffn2
                if write_dw_ffn2 != 0:
                    acc_dw_ffn2 = acc_dw_ffn2 + gf2 * u_mid
            if has_g_router != 0:
                gr = tl.load(g_router_ptr + base, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gr * (w_router * scalar_root_size)
                if write_dw_router != 0:
                    acc_dw_router = acc_dw_router + gr * (u_mid_q * scalar_root_size)

            dot_mid = tl.sum(tl.where(mask, g_u * u_mid, 0.0), axis=0) * inv_d
            d_res_mid = r_mid * (g_u - u_mid * dot_mid)
            if has_g_res_mid != 0:
                d_res_mid = d_res_mid + tl.load(g_res_mid_ptr + base, mask=mask, other=0.0).to(tl.float32)

            if write_d_res != 0:
                tl.store(d_res_ptr + base, d_res_mid.to(d_res_ptr.dtype.element_ty), mask=mask)

            if (write_d_attn != 0) | (write_dw_post != 0):
                attn_f = tl.load(attn_ptr + base, mask=mask, other=0.0).to(tl.float32)
                r_attn = tl.load(rstd_attn_ptr + row64).to(tl.float32)
                u_attn = attn_f * r_attn
                if write_dw_post != 0:
                    acc_dw_post = acc_dw_post + d_res_mid * u_attn
                if write_d_attn != 0:
                    g_u_attn = d_res_mid * w_post
                    dot_attn = tl.sum(tl.where(mask, g_u_attn * u_attn, 0.0), axis=0) * inv_d
                    d_attn = r_attn * (g_u_attn - u_attn * dot_attn)
                    tl.store(d_attn_ptr + base, d_attn.to(d_attn_ptr.dtype.element_ty), mask=mask)

        p_base = cta64 * dim64 + offs
        if write_dw_post != 0:
            tl.store(pdw_post_ptr + p_base, acc_dw_post, mask=mask)
        if write_dw_ffn1 != 0:
            tl.store(pdw_ffn1_ptr + p_base, acc_dw_ffn1, mask=mask)
        if write_dw_ffn2 != 0:
            tl.store(pdw_ffn2_ptr + p_base, acc_dw_ffn2, mask=mask)
        if write_dw_router != 0:
            tl.store(pdw_router_ptr + p_base, acc_dw_router, mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows", "dim", "save_rstd"],
        do_not_specialize_on_alignment=[
            "res_ptr",
            "h1_ptr",
            "h2_ptr",
            "w1_ptr",
            "w2_ptr",
            "w_post_ptr",
            "scalar_ptr",
            "out_ptr",
            "rstd1_ptr",
            "rstd2_ptr",
            "rstd_post_ptr",
        ],
    )
    def _post_ffn_merge_norm_scale_fwd_kernel(
        res_ptr,
        h1_ptr,
        h2_ptr,
        w1_ptr,
        w2_ptr,
        w_post_ptr,
        scalar_ptr,
        out_ptr,
        rstd1_ptr,
        rstd2_ptr,
        rstd_post_ptr,
        n_rows,
        dim,
        eps1,
        eps2,
        eps_post,
        save_rstd,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        if row >= zero64 + n_rows:
            return
        dim64 = zero64 + dim
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        base = row * dim64 + offs
        inv_d = 1.0 / dim

        h1 = tl.load(h1_ptr + base, mask=mask, other=0.0).to(tl.float32)
        h2 = tl.load(h2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        rstd1 = tl.rsqrt(tl.sum(h1 * h1, axis=0) * inv_d + eps1)
        rstd2 = tl.rsqrt(tl.sum(h2 * h2, axis=0) * inv_d + eps2)

        n1 = (h1 * rstd1 * w1).to(out_ptr.dtype.element_ty)
        n2 = (h2 * rstd2 * w2).to(out_ptr.dtype.element_ty)
        h_sum_q = (n1.to(tl.float32) + n2.to(tl.float32)).to(out_ptr.dtype.element_ty)
        h_sum = h_sum_q.to(tl.float32)

        w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.rsqrt(tl.sum(h_sum * h_sum, axis=0) * inv_d + eps_post)
        n_post = (h_sum * rstd_post * w_post).to(out_ptr.dtype.element_ty)

        res = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        pre_scale = (res + n_post.to(tl.float32)).to(out_ptr.dtype.element_ty)
        scalar = tl.load(scalar_ptr).to(tl.float32)
        out = (pre_scale.to(tl.float32) * scalar).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base, out, mask=mask)

        if save_rstd != 0:
            tl.store(rstd1_ptr + row, rstd1)
            tl.store(rstd2_ptr + row, rstd2)
            tl.store(rstd_post_ptr + row, rstd_post)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "dim",
            "num_ctas",
            "write_d_res",
            "write_d_h1",
            "write_d_h2",
            "write_dw1",
            "write_dw2",
            "write_dw_post",
            "write_d_scalar",
        ],
        do_not_specialize_on_alignment=[
            "res_ptr",
            "h1_ptr",
            "h2_ptr",
            "rstd1_ptr",
            "rstd2_ptr",
            "rstd_post_ptr",
            "w1_ptr",
            "w2_ptr",
            "w_post_ptr",
            "scalar_ptr",
            "g_out_ptr",
            "d_res_ptr",
            "d_h1_ptr",
            "d_h2_ptr",
            "pdw1_ptr",
            "pdw2_ptr",
            "pdw_post_ptr",
            "pd_scalar_ptr",
        ],
    )
    def _post_ffn_merge_norm_scale_bwd_kernel(
        res_ptr,
        h1_ptr,
        h2_ptr,
        rstd1_ptr,
        rstd2_ptr,
        rstd_post_ptr,
        w1_ptr,
        w2_ptr,
        w_post_ptr,
        scalar_ptr,
        g_out_ptr,
        d_res_ptr,
        d_h1_ptr,
        d_h2_ptr,
        pdw1_ptr,
        pdw2_ptr,
        pdw_post_ptr,
        pd_scalar_ptr,
        n_rows,
        dim,
        num_ctas,
        write_d_res,
        write_d_h1,
        write_d_h2,
        write_dw1,
        write_dw2,
        write_dw_post,
        write_d_scalar,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        dim64 = zero64 + dim
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        inv_d = 1.0 / dim

        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scalar = tl.load(scalar_ptr).to(tl.float32)

        acc_dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_d_scalar = 0.0

        for row in range(cta_id, n_rows, num_ctas):
            row64 = zero64 + row
            base = row64 * dim64 + offs

            g_out = tl.load(g_out_ptr + base, mask=mask, other=0.0).to(tl.float32)
            d_pre = g_out * scalar
            if write_d_res != 0:
                tl.store(d_res_ptr + base, d_pre.to(d_res_ptr.dtype.element_ty), mask=mask)

            h1 = tl.load(h1_ptr + base, mask=mask, other=0.0).to(tl.float32)
            h2 = tl.load(h2_ptr + base, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(rstd1_ptr + row64).to(tl.float32)
            r2 = tl.load(rstd2_ptr + row64).to(tl.float32)
            r_post = tl.load(rstd_post_ptr + row64).to(tl.float32)

            u1 = h1 * r1
            u2 = h2 * r2
            n1 = (u1 * w1).to(h1_ptr.dtype.element_ty).to(tl.float32)
            n2 = (u2 * w2).to(h2_ptr.dtype.element_ty).to(tl.float32)
            h_sum = (n1 + n2).to(h1_ptr.dtype.element_ty).to(tl.float32)
            u_post = h_sum * r_post

            if write_d_scalar != 0:
                res = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
                n_post = (u_post * w_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                pre_scale = (res + n_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                acc_d_scalar = acc_d_scalar + tl.sum(tl.where(mask, g_out * pre_scale, 0.0), axis=0)

            if write_dw_post != 0:
                acc_dw_post = acc_dw_post + d_pre * u_post

            g_u_post = d_pre * w_post
            dot_post = tl.sum(tl.where(mask, g_u_post * u_post, 0.0), axis=0) * inv_d
            d_h_sum = r_post * (g_u_post - u_post * dot_post)

            if write_dw1 != 0:
                acc_dw1 = acc_dw1 + d_h_sum * u1
            if write_d_h1 != 0:
                g_u1 = d_h_sum * w1
                dot1 = tl.sum(tl.where(mask, g_u1 * u1, 0.0), axis=0) * inv_d
                d_h1 = r1 * (g_u1 - u1 * dot1)
                tl.store(d_h1_ptr + base, d_h1.to(d_h1_ptr.dtype.element_ty), mask=mask)

            if write_dw2 != 0:
                acc_dw2 = acc_dw2 + d_h_sum * u2
            if write_d_h2 != 0:
                g_u2 = d_h_sum * w2
                dot2 = tl.sum(tl.where(mask, g_u2 * u2, 0.0), axis=0) * inv_d
                d_h2 = r2 * (g_u2 - u2 * dot2)
                tl.store(d_h2_ptr + base, d_h2.to(d_h2_ptr.dtype.element_ty), mask=mask)

        p_base = cta64 * dim64 + offs
        if write_dw1 != 0:
            tl.store(pdw1_ptr + p_base, acc_dw1, mask=mask)
        if write_dw2 != 0:
            tl.store(pdw2_ptr + p_base, acc_dw2, mask=mask)
        if write_dw_post != 0:
            tl.store(pdw_post_ptr + p_base, acc_dw_post, mask=mask)
        if write_d_scalar != 0:
            tl.store(pd_scalar_ptr + cta64, acc_d_scalar)

    @triton.jit(
        do_not_specialize=[
            "seq_len",
            "h_q",
            "h_kv",
            "head_dim",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
            "save_rstd",
        ],
        do_not_specialize_on_alignment=[
            "q_in_ptr",
            "k_in_ptr",
            "v_in_ptr",
            "wq_ptr",
            "wk_ptr",
            "cos_ptr",
            "sin_ptr",
            "q_out_ptr",
            "k_out_ptr",
            "v_out_ptr",
            "rstd_q_ptr",
            "rstd_k_ptr",
            "rstd_v_ptr",
        ],
    )
    def _qk_norm_rope_fwd_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        rstd_v_ptr,
        seq_len,
        h_q,
        h_kv,
        head_dim,
        cos_b_stride,
        cos_s_stride,
        sin_b_stride,
        sin_s_stride,
        eps_q,
        eps_k,
        eps_v,
        save_rstd,
        HAS_KV: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        t = zero64 + tl.program_id(0)
        pid_h = zero64 + tl.program_id(1)
        seq64 = zero64 + seq_len
        hq64 = zero64 + h_q
        hkv64 = zero64 + h_kv
        d64 = zero64 + head_dim
        b = t // seq64
        s = t % seq64
        half_d = head_dim // 2
        offs = tl.arange(0, BLOCK_HALF_D)
        mask = offs < half_d
        inv_d = 1.0 / head_dim

        if pid_h < hq64:
            h = pid_h
            in_base = (t * hq64 + h) * d64
            out_base = ((b * hq64 + h) * seq64 + s) * d64

            x1 = tl.load(q_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(wq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(wq_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)

            sum_sq = tl.sum(tl.where(mask, x1 * x1 + x2 * x2, 0.0), axis=0)
            rstd = tl.rsqrt(sum_sq * inv_d + eps_q)
            n1 = (x1 * rstd * w1).to(q_in_ptr.dtype.element_ty).to(tl.float32)
            n2 = (x2 * rstd * w2).to(q_in_ptr.dtype.element_ty).to(tl.float32)

            cos_base = b * cos_b_stride + s * cos_s_stride
            sin_base = b * sin_b_stride + s * sin_s_stride
            c1 = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)

            y1 = n1 * c1 - n2 * s1
            y2 = n2 * c2 + n1 * s2
            tl.store(q_out_ptr + out_base + offs, y1.to(q_out_ptr.dtype.element_ty), mask=mask)
            tl.store(q_out_ptr + out_base + half_d + offs, y2.to(q_out_ptr.dtype.element_ty), mask=mask)
            if save_rstd != 0:
                tl.store(rstd_q_ptr + (t * hq64 + h), rstd)
        elif HAS_KV:
            if pid_h < hq64 + hkv64:
                h = pid_h - hq64
                in_base = (t * hkv64 + h) * d64
                out_base = ((b * hkv64 + h) * seq64 + s) * d64

                x1 = tl.load(k_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(k_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(wk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                w2 = tl.load(wk_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)

                sum_sq = tl.sum(tl.where(mask, x1 * x1 + x2 * x2, 0.0), axis=0)
                rstd = tl.rsqrt(sum_sq * inv_d + eps_k)
                u1 = x1 * rstd
                u2 = x2 * rstd

                if K_EQ_V:
                    tl.store(v_out_ptr + out_base + offs, u1.to(v_out_ptr.dtype.element_ty), mask=mask)
                    tl.store(v_out_ptr + out_base + half_d + offs, u2.to(v_out_ptr.dtype.element_ty), mask=mask)

                n1 = (u1 * w1).to(k_in_ptr.dtype.element_ty).to(tl.float32)
                n2 = (u2 * w2).to(k_in_ptr.dtype.element_ty).to(tl.float32)

                cos_base = b * cos_b_stride + s * cos_s_stride
                sin_base = b * sin_b_stride + s * sin_s_stride
                c1 = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)

                y1 = n1 * c1 - n2 * s1
                y2 = n2 * c2 + n1 * s2
                tl.store(k_out_ptr + out_base + offs, y1.to(k_out_ptr.dtype.element_ty), mask=mask)
                tl.store(k_out_ptr + out_base + half_d + offs, y2.to(k_out_ptr.dtype.element_ty), mask=mask)
                if save_rstd != 0:
                    tl.store(rstd_k_ptr + (t * hkv64 + h), rstd)
            elif not K_EQ_V:
                h = pid_h - hq64 - hkv64
                in_base = (t * hkv64 + h) * d64
                out_base = ((b * hkv64 + h) * seq64 + s) * d64

                x1 = tl.load(v_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(v_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                sum_sq = tl.sum(tl.where(mask, x1 * x1 + x2 * x2, 0.0), axis=0)
                rstd = tl.rsqrt(sum_sq * inv_d + eps_v)
                u1 = x1 * rstd
                u2 = x2 * rstd
                tl.store(v_out_ptr + out_base + offs, u1.to(v_out_ptr.dtype.element_ty), mask=mask)
                tl.store(v_out_ptr + out_base + half_d + offs, u2.to(v_out_ptr.dtype.element_ty), mask=mask)
                if save_rstd != 0:
                    tl.store(rstd_v_ptr + (t * hkv64 + h), rstd)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "h_q",
            "h_kv",
            "head_dim",
            "num_ctas_t",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
            "has_dq_out",
            "has_dk_out",
            "has_dv_out",
            "write_dq",
            "write_dk",
            "write_dv",
            "write_dwq",
            "write_dwk",
        ],
        do_not_specialize_on_alignment=[
            "q_in_ptr",
            "k_in_ptr",
            "v_in_ptr",
            "wq_ptr",
            "wk_ptr",
            "cos_ptr",
            "sin_ptr",
            "rstd_q_ptr",
            "rstd_k_ptr",
            "rstd_v_ptr",
            "dq_out_ptr",
            "dk_out_ptr",
            "dv_out_ptr",
            "dq_in_ptr",
            "dk_in_ptr",
            "dv_in_ptr",
            "pdwq_ptr",
            "pdwk_ptr",
        ],
    )
    def _qk_norm_rope_bwd_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        rstd_v_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dq_in_ptr,
        dk_in_ptr,
        dv_in_ptr,
        pdwq_ptr,
        pdwk_ptr,
        n_tokens,
        seq_len,
        h_q,
        h_kv,
        head_dim,
        num_ctas_t,
        cos_b_stride,
        cos_s_stride,
        sin_b_stride,
        sin_s_stride,
        has_dq_out,
        has_dk_out,
        has_dv_out,
        write_dq,
        write_dk,
        write_dv,
        write_dwq,
        write_dwk,
        HAS_KV: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        cta_t = tl.program_id(0)
        cta_t64 = zero64 + cta_t
        pid_h = zero64 + tl.program_id(1)
        seq64 = zero64 + seq_len
        hq64 = zero64 + h_q
        hkv64 = zero64 + h_kv
        d64 = zero64 + head_dim
        half_d = head_dim // 2
        offs = tl.arange(0, BLOCK_HALF_D)
        mask = offs < half_d
        inv_d = 1.0 / head_dim

        if pid_h < hq64:
            h = pid_h
            w1 = tl.load(wq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(wq_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            acc_dw1 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
            acc_dw2 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
            for t in range(cta_t, n_tokens, num_ctas_t):
                t64 = zero64 + t
                b = t64 // seq64
                s = t64 % seq64
                in_base = (t64 * hq64 + h) * d64
                if has_dq_out != 0:
                    out_base = ((b * hq64 + h) * seq64 + s) * d64
                    dy1 = tl.load(dq_out_ptr + out_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + out_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    cos_base = b * cos_b_stride + s * cos_s_stride
                    sin_base = b * sin_b_stride + s * sin_s_stride
                    c1 = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
                    c2 = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    s1 = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
                    s2 = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    dn1 = dy1 * c1 + dy2 * s2
                    dn2 = dy2 * c2 - dy1 * s1

                    x1 = tl.load(q_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(q_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    r = tl.load(rstd_q_ptr + (t64 * hq64 + h)).to(tl.float32)
                    u1 = x1 * r
                    u2 = x2 * r
                    if write_dwq != 0:
                        acc_dw1 = acc_dw1 + dn1 * u1
                        acc_dw2 = acc_dw2 + dn2 * u2
                    if write_dq != 0:
                        gu1 = dn1 * w1
                        gu2 = dn2 * w2
                        dot = tl.sum(tl.where(mask, gu1 * u1 + gu2 * u2, 0.0), axis=0) * inv_d
                        dx1 = r * (gu1 - u1 * dot)
                        dx2 = r * (gu2 - u2 * dot)
                        tl.store(dq_in_ptr + in_base + offs, dx1.to(dq_in_ptr.dtype.element_ty), mask=mask)
                        tl.store(dq_in_ptr + in_base + half_d + offs, dx2.to(dq_in_ptr.dtype.element_ty), mask=mask)
                elif write_dq != 0:
                    zeros = tl.zeros((BLOCK_HALF_D,), dtype=dq_in_ptr.dtype.element_ty)
                    tl.store(dq_in_ptr + in_base + offs, zeros, mask=mask)
                    tl.store(dq_in_ptr + in_base + half_d + offs, zeros, mask=mask)
            if write_dwq != 0:
                p_base = (cta_t64 * hq64 + h) * d64
                tl.store(pdwq_ptr + p_base + offs, acc_dw1, mask=mask)
                tl.store(pdwq_ptr + p_base + half_d + offs, acc_dw2, mask=mask)
        elif HAS_KV:
            if pid_h < hq64 + hkv64:
                h = pid_h - hq64
                w1 = tl.load(wk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                w2 = tl.load(wk_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                acc_dw1 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
                acc_dw2 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
                for t in range(cta_t, n_tokens, num_ctas_t):
                    t64 = zero64 + t
                    b = t64 // seq64
                    s = t64 % seq64
                    in_base = (t64 * hkv64 + h) * d64
                    out_base = ((b * hkv64 + h) * seq64 + s) * d64

                    x1 = tl.load(k_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(k_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    r = tl.load(rstd_k_ptr + (t64 * hkv64 + h)).to(tl.float32)
                    u1 = x1 * r
                    u2 = x2 * r

                    gu1 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
                    gu2 = tl.zeros((BLOCK_HALF_D,), dtype=tl.float32)
                    if has_dk_out != 0:
                        dy1 = tl.load(dk_out_ptr + out_base + offs, mask=mask, other=0.0).to(tl.float32)
                        dy2 = tl.load(dk_out_ptr + out_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        cos_base = b * cos_b_stride + s * cos_s_stride
                        sin_base = b * sin_b_stride + s * sin_s_stride
                        c1 = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
                        c2 = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        s1 = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
                        s2 = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        dn1 = dy1 * c1 + dy2 * s2
                        dn2 = dy2 * c2 - dy1 * s1
                        if write_dwk != 0:
                            acc_dw1 = acc_dw1 + dn1 * u1
                            acc_dw2 = acc_dw2 + dn2 * u2
                        gu1 = gu1 + dn1 * w1
                        gu2 = gu2 + dn2 * w2
                    if K_EQ_V:  # noqa: SIM102 - Triton constexpr branch pruning
                        if has_dv_out != 0:
                            dv1 = tl.load(dv_out_ptr + out_base + offs, mask=mask, other=0.0).to(tl.float32)
                            dv2 = tl.load(dv_out_ptr + out_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                            gu1 = gu1 + dv1
                            gu2 = gu2 + dv2
                    if write_dk != 0:
                        dot = tl.sum(tl.where(mask, gu1 * u1 + gu2 * u2, 0.0), axis=0) * inv_d
                        dx1 = r * (gu1 - u1 * dot)
                        dx2 = r * (gu2 - u2 * dot)
                        tl.store(dk_in_ptr + in_base + offs, dx1.to(dk_in_ptr.dtype.element_ty), mask=mask)
                        tl.store(dk_in_ptr + in_base + half_d + offs, dx2.to(dk_in_ptr.dtype.element_ty), mask=mask)
                if write_dwk != 0:
                    p_base = (cta_t64 * hkv64 + h) * d64
                    tl.store(pdwk_ptr + p_base + offs, acc_dw1, mask=mask)
                    tl.store(pdwk_ptr + p_base + half_d + offs, acc_dw2, mask=mask)
            elif not K_EQ_V:
                h = pid_h - hq64 - hkv64
                for t in range(cta_t, n_tokens, num_ctas_t):
                    t64 = zero64 + t
                    b = t64 // seq64
                    s = t64 % seq64
                    in_base = (t64 * hkv64 + h) * d64
                    if write_dv != 0:
                        if has_dv_out != 0:
                            out_base = ((b * hkv64 + h) * seq64 + s) * d64
                            dv1 = tl.load(dv_out_ptr + out_base + offs, mask=mask, other=0.0).to(tl.float32)
                            dv2 = tl.load(dv_out_ptr + out_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                            x1 = tl.load(v_in_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                            x2 = tl.load(v_in_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                            r = tl.load(rstd_v_ptr + (t64 * hkv64 + h)).to(tl.float32)
                            u1 = x1 * r
                            u2 = x2 * r
                            dot = tl.sum(tl.where(mask, dv1 * u1 + dv2 * u2, 0.0), axis=0) * inv_d
                            dx1 = r * (dv1 - u1 * dot)
                            dx2 = r * (dv2 - u2 * dot)
                            tl.store(dv_in_ptr + in_base + offs, dx1.to(dv_in_ptr.dtype.element_ty), mask=mask)
                            tl.store(
                                dv_in_ptr + in_base + half_d + offs, dx2.to(dv_in_ptr.dtype.element_ty), mask=mask
                            )
                        else:
                            zeros = tl.zeros((BLOCK_HALF_D,), dtype=dv_in_ptr.dtype.element_ty)
                            tl.store(dv_in_ptr + in_base + offs, zeros, mask=mask)
                            tl.store(dv_in_ptr + in_base + half_d + offs, zeros, mask=mask)


def _rms_norm_eager(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    wide = wide_dtype(x.dtype)
    x_w = x.to(wide)
    rstd = torch.rsqrt(x_w.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = x_w * rstd
    if weight is not None:
        normed = normed * weight.to(wide)
    return normed.to(x.dtype)


def _apply_rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos_u = cos.unsqueeze(2)
    sin_u = sin.unsqueeze(2)
    y1 = x1 * cos_u[..., :half] - x2 * sin_u[..., :half]
    y2 = x2 * cos_u[..., half:] + x1 * sin_u[..., half:]
    return torch.cat((y1, y2), dim=-1)


class _PostAttnForkNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_ffn1: torch.Tensor,
        w_ffn2: torch.Tensor,
        w_router: torch.Tensor,
        scalar_root_size: float,
        eps_post_attn: float,
        eps_mid: float,
    ):
        orig_shape = residual.shape
        dim = orig_shape[-1]
        res_2d = residual.contiguous().view(-1, dim)
        attn_2d = attn_out.contiguous().view(-1, dim)
        n_rows = res_2d.shape[0]
        w_post_c = w_post_attn.contiguous()
        w_ffn1_c = w_ffn1.contiguous()
        w_ffn2_c = w_ffn2.contiguous()
        w_router_c = w_router.contiguous()

        res_mid_2d = torch.empty_like(res_2d)
        ffn1_2d = torch.empty_like(res_2d)
        ffn2_2d = torch.empty_like(res_2d)
        router_2d = torch.empty_like(res_2d)

        save_rstd = any(ctx.needs_input_grad[:6])
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=res_2d.device)
        rstd_attn = torch.empty((n_rows,), dtype=torch.float32, device=res_2d.device) if save_rstd else empty_f32
        rstd_mid = torch.empty((n_rows,), dtype=torch.float32, device=res_2d.device) if save_rstd else empty_f32

        if n_rows > 0:
            block_d = _next_pow2(dim)
            _post_attn_fork_norm_fwd_kernel[(n_rows,)](
                res_2d,
                attn_2d,
                w_post_c,
                w_ffn1_c,
                w_ffn2_c,
                w_router_c,
                res_mid_2d,
                ffn1_2d,
                ffn2_2d,
                router_2d,
                rstd_attn,
                rstd_mid,
                n_rows,
                dim,
                float(scalar_root_size),
                float(eps_post_attn),
                float(eps_mid),
                1 if save_rstd else 0,
                BLOCK_D=block_d,
                num_warps=_norm_num_warps(block_d),
            )

        if save_rstd:
            ctx.save_for_backward(attn_2d, res_mid_2d, rstd_attn, rstd_mid, w_post_c, w_ffn1_c, w_ffn2_c, w_router_c)
            ctx.orig_shape = orig_shape
            ctx.scalar_root_size = float(scalar_root_size)
            ctx.w_dtypes = (w_post_attn.dtype, w_ffn1.dtype, w_ffn2.dtype, w_router.dtype)
        return (
            res_mid_2d.view(orig_shape),
            ffn1_2d.view(orig_shape),
            ffn2_2d.view(orig_shape),
            router_2d.view(orig_shape),
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, g_res_mid, g_ffn1, g_ffn2, g_router):
        attn_2d, res_mid_2d, rstd_attn, rstd_mid, w_post, w_ffn1, w_ffn2, w_router = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_rows, dim = res_mid_2d.shape
        needs_res, needs_attn, needs_wp, needs_wf1, needs_wf2, needs_wr = ctx.needs_input_grad[:6]

        d_res_2d = torch.empty_like(res_mid_2d) if needs_res else None
        d_attn_2d = torch.empty_like(attn_2d) if needs_attn else None

        if n_rows == 0:
            dw_post = torch.zeros_like(w_post, dtype=ctx.w_dtypes[0]) if needs_wp else None
            dw_ffn1 = torch.zeros_like(w_ffn1, dtype=ctx.w_dtypes[1]) if needs_wf1 else None
            dw_ffn2 = torch.zeros_like(w_ffn2, dtype=ctx.w_dtypes[2]) if needs_wf2 else None
            dw_router = torch.zeros_like(w_router, dtype=ctx.w_dtypes[3]) if needs_wr else None
            return (
                None if d_res_2d is None else d_res_2d.view(orig_shape),
                None if d_attn_2d is None else d_attn_2d.view(orig_shape),
                dw_post,
                dw_ffn1,
                dw_ffn2,
                dw_router,
                None,
                None,
                None,
            )

        num_ctas = min(n_rows, _MAX_BWD_CTAS)
        pdw_post = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wp else None
        pdw_ffn1 = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wf1 else None
        pdw_ffn2 = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wf2 else None
        pdw_router = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wr else None

        g_res_mid_c = g_res_mid.contiguous().view(n_rows, dim) if g_res_mid is not None else res_mid_2d
        g_ffn1_c = g_ffn1.contiguous().view(n_rows, dim) if g_ffn1 is not None else res_mid_2d
        g_ffn2_c = g_ffn2.contiguous().view(n_rows, dim) if g_ffn2 is not None else res_mid_2d
        g_router_c = g_router.contiguous().view(n_rows, dim) if g_router is not None else res_mid_2d

        empty_f32 = torch.empty((0,), dtype=torch.float32, device=res_mid_2d.device)
        block_d = _next_pow2(dim)
        _post_attn_fork_norm_bwd_kernel[(num_ctas,)](
            attn_2d,
            res_mid_2d,
            rstd_attn,
            rstd_mid,
            w_post,
            w_ffn1,
            w_ffn2,
            w_router,
            g_res_mid_c,
            g_ffn1_c,
            g_ffn2_c,
            g_router_c,
            d_res_2d if d_res_2d is not None else res_mid_2d,
            d_attn_2d if d_attn_2d is not None else attn_2d,
            pdw_post if pdw_post is not None else empty_f32,
            pdw_ffn1 if pdw_ffn1 is not None else empty_f32,
            pdw_ffn2 if pdw_ffn2 is not None else empty_f32,
            pdw_router if pdw_router is not None else empty_f32,
            n_rows,
            dim,
            num_ctas,
            ctx.scalar_root_size,
            1 if g_res_mid is not None else 0,
            1 if g_ffn1 is not None else 0,
            1 if g_ffn2 is not None else 0,
            1 if g_router is not None else 0,
            1 if needs_res else 0,
            1 if needs_attn else 0,
            1 if needs_wp else 0,
            1 if needs_wf1 else 0,
            1 if needs_wf2 else 0,
            1 if needs_wr else 0,
            BLOCK_D=block_d,
            num_warps=_norm_num_warps(block_d),
        )

        dw_post = None if pdw_post is None else pdw_post.sum(dim=0).to(ctx.w_dtypes[0])
        dw_ffn1 = None if pdw_ffn1 is None else pdw_ffn1.sum(dim=0).to(ctx.w_dtypes[1])
        dw_ffn2 = None if pdw_ffn2 is None else pdw_ffn2.sum(dim=0).to(ctx.w_dtypes[2])
        dw_router = None if pdw_router is None else pdw_router.sum(dim=0).to(ctx.w_dtypes[3])
        return (
            None if d_res_2d is None else d_res_2d.view(orig_shape),
            None if d_attn_2d is None else d_attn_2d.view(orig_shape),
            dw_post,
            dw_ffn1,
            dw_ffn2,
            dw_router,
            None,
            None,
            None,
        )


def gemma4_post_attn_fork_norm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_ffn1: torch.Tensor,
    w_ffn2: torch.Tensor,
    w_router: torch.Tensor,
    *,
    scalar_root_size: float,
    eps_post_attn: float = 1e-6,
    eps_mid: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-attention RMSNorm + residual add + 3-way fork (pre-FFN1 norm, pre-FFN2 norm, router norm*scale)."""
    dim = residual.shape[-1]
    if (
        _uses_triton_norm(residual, dim)
        and attn_out.dtype == residual.dtype
        and attn_out.device == residual.device
        and w_post_attn.device == residual.device
        and w_ffn1.device == residual.device
        and w_ffn2.device == residual.device
        and w_router.device == residual.device
    ):
        with _autocast_off(residual.device):
            return _PostAttnForkNormFunction.apply(
                residual,
                attn_out,
                w_post_attn,
                w_ffn1,
                w_ffn2,
                w_router,
                float(scalar_root_size),
                float(eps_post_attn),
                float(eps_mid),
            )
    post_attn = _rms_norm_eager(attn_out, w_post_attn, eps_post_attn)
    res_mid = residual + post_attn
    ffn1_in = _rms_norm_eager(res_mid, w_ffn1, eps_mid)
    ffn2_in = _rms_norm_eager(res_mid, w_ffn2, eps_mid)
    router_normed = _rms_norm_eager(res_mid, None, eps_mid)
    router_in = (router_normed * w_router.to(res_mid.dtype) * float(scalar_root_size)).to(res_mid.dtype)
    return res_mid, ffn1_in, ffn2_in, router_in


class _PostFfnMergeNormScaleFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w_post: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps1: float,
        eps2: float,
        eps_post: float,
    ):
        orig_shape = residual.shape
        dim = orig_shape[-1]
        res_2d = residual.contiguous().view(-1, dim)
        h1_2d = h1.contiguous().view(-1, dim)
        h2_2d = h2.contiguous().view(-1, dim)
        n_rows = res_2d.shape[0]
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        w_post_c = w_post.contiguous()
        scalar_c = layer_scalar.contiguous().view(-1)

        out_2d = torch.empty_like(res_2d)
        save_rstd = any(ctx.needs_input_grad[:7])
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=res_2d.device)
        rstd1 = torch.empty((n_rows,), dtype=torch.float32, device=res_2d.device) if save_rstd else empty_f32
        rstd2 = torch.empty((n_rows,), dtype=torch.float32, device=res_2d.device) if save_rstd else empty_f32
        rstd_post = torch.empty((n_rows,), dtype=torch.float32, device=res_2d.device) if save_rstd else empty_f32

        if n_rows > 0:
            block_d = _next_pow2(dim)
            _post_ffn_merge_norm_scale_fwd_kernel[(n_rows,)](
                res_2d,
                h1_2d,
                h2_2d,
                w1_c,
                w2_c,
                w_post_c,
                scalar_c,
                out_2d,
                rstd1,
                rstd2,
                rstd_post,
                n_rows,
                dim,
                float(eps1),
                float(eps2),
                float(eps_post),
                1 if save_rstd else 0,
                BLOCK_D=block_d,
                num_warps=_norm_num_warps(block_d),
            )

        if save_rstd:
            # Skip saving residual unless layer_scalar itself needs a gradient.
            saved_res = res_2d if ctx.needs_input_grad[6] else None
            ctx.save_for_backward(saved_res, h1_2d, h2_2d, rstd1, rstd2, rstd_post, w1_c, w2_c, w_post_c, scalar_c)
            ctx.orig_shape = orig_shape
            ctx.scalar_shape = layer_scalar.shape
            ctx.w_dtypes = (w1.dtype, w2.dtype, w_post.dtype, layer_scalar.dtype)
        return out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved_res, h1_2d, h2_2d, rstd1, rstd2, rstd_post, w1, w2, w_post, scalar_c = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_rows, dim = h1_2d.shape
        needs_res, needs_h1, needs_h2, needs_w1, needs_w2, needs_wp, needs_scalar = ctx.needs_input_grad[:7]

        d_res_2d = torch.empty_like(h1_2d) if needs_res else None
        d_h1_2d = torch.empty_like(h1_2d) if needs_h1 else None
        d_h2_2d = torch.empty_like(h2_2d) if needs_h2 else None

        if n_rows == 0:
            dw1 = torch.zeros_like(w1, dtype=ctx.w_dtypes[0]) if needs_w1 else None
            dw2 = torch.zeros_like(w2, dtype=ctx.w_dtypes[1]) if needs_w2 else None
            dw_post = torch.zeros_like(w_post, dtype=ctx.w_dtypes[2]) if needs_wp else None
            d_scalar = (
                torch.zeros(ctx.scalar_shape, dtype=ctx.w_dtypes[3], device=scalar_c.device) if needs_scalar else None
            )
            return (
                None if d_res_2d is None else d_res_2d.view(orig_shape),
                None if d_h1_2d is None else d_h1_2d.view(orig_shape),
                None if d_h2_2d is None else d_h2_2d.view(orig_shape),
                dw1,
                dw2,
                dw_post,
                d_scalar,
                None,
                None,
                None,
            )

        num_ctas = min(n_rows, _MAX_BWD_CTAS)
        pdw1 = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_w1 else None
        pdw2 = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_w2 else None
        pdw_post = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_wp else None
        pd_scalar = torch.empty((num_ctas,), dtype=torch.float32, device=h1_2d.device) if needs_scalar else None
        g_out_c = grad_out.contiguous().view(n_rows, dim)

        empty_f32 = torch.empty((0,), dtype=torch.float32, device=h1_2d.device)
        block_d = _next_pow2(dim)
        _post_ffn_merge_norm_scale_bwd_kernel[(num_ctas,)](
            saved_res if saved_res is not None else h1_2d,
            h1_2d,
            h2_2d,
            rstd1,
            rstd2,
            rstd_post,
            w1,
            w2,
            w_post,
            scalar_c,
            g_out_c,
            d_res_2d if d_res_2d is not None else h1_2d,
            d_h1_2d if d_h1_2d is not None else h1_2d,
            d_h2_2d if d_h2_2d is not None else h2_2d,
            pdw1 if pdw1 is not None else empty_f32,
            pdw2 if pdw2 is not None else empty_f32,
            pdw_post if pdw_post is not None else empty_f32,
            pd_scalar if pd_scalar is not None else empty_f32,
            n_rows,
            dim,
            num_ctas,
            1 if needs_res else 0,
            1 if needs_h1 else 0,
            1 if needs_h2 else 0,
            1 if needs_w1 else 0,
            1 if needs_w2 else 0,
            1 if needs_wp else 0,
            1 if needs_scalar else 0,
            BLOCK_D=block_d,
            num_warps=_norm_num_warps(block_d),
        )

        dw1 = None if pdw1 is None else pdw1.sum(dim=0).to(ctx.w_dtypes[0])
        dw2 = None if pdw2 is None else pdw2.sum(dim=0).to(ctx.w_dtypes[1])
        dw_post = None if pdw_post is None else pdw_post.sum(dim=0).to(ctx.w_dtypes[2])
        d_scalar = None if pd_scalar is None else pd_scalar.sum().to(ctx.w_dtypes[3]).reshape(ctx.scalar_shape)
        return (
            None if d_res_2d is None else d_res_2d.view(orig_shape),
            None if d_h1_2d is None else d_h1_2d.view(orig_shape),
            None if d_h2_2d is None else d_h2_2d.view(orig_shape),
            dw1,
            dw2,
            dw_post,
            d_scalar,
            None,
            None,
            None,
        )


def gemma4_post_ffn_merge_norm_scale(
    residual: torch.Tensor,
    h1: torch.Tensor,
    h2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    *,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    eps_post: float = 1e-6,
) -> torch.Tensor:
    """Fused post-FFN merge: ``(residual + norm_post(norm1(h1) + norm2(h2))) * layer_scalar``."""
    dim = residual.shape[-1]
    if (
        _uses_triton_norm(residual, dim)
        and h1.dtype == residual.dtype
        and h2.dtype == residual.dtype
        and h1.device == residual.device
        and h2.device == residual.device
        and w1.device == residual.device
        and w2.device == residual.device
        and w_post.device == residual.device
        and layer_scalar.device == residual.device
        and layer_scalar.numel() == 1
    ):
        with _autocast_off(residual.device):
            return _PostFfnMergeNormScaleFunction.apply(
                residual,
                h1,
                h2,
                w1,
                w2,
                w_post,
                layer_scalar,
                float(eps1),
                float(eps2),
                float(eps_post),
            )
    n1 = _rms_norm_eager(h1, w1, eps1)
    n2 = _rms_norm_eager(h2, w2, eps2)
    h_sum = n1 + n2
    n_post = _rms_norm_eager(h_sum, w_post, eps_post)
    out = residual + n_post
    return (out * layer_scalar.to(out.dtype)).to(out.dtype)


class _QKNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        wq: torch.Tensor,
        wk: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_eq_v: bool,
        eps_q: float,
        eps_k: float,
        eps_v: float,
    ):
        batch, seq_len, h_q, head_dim = q_raw.shape
        has_kv = k_raw is not None
        h_kv = k_raw.shape[2] if has_kv else 0
        n_tokens = batch * seq_len

        q_c = q_raw.contiguous()
        k_c = k_raw.contiguous() if has_kv else q_c
        v_c = v_raw.contiguous() if (has_kv and not k_eq_v and v_raw is not None) else k_c
        wq_c = wq.contiguous()
        wk_c = wk.contiguous() if (has_kv and wk is not None) else wq_c
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()

        q_out_dtype = torch.promote_types(q_c.dtype, cos_c.dtype)
        k_out_dtype = torch.promote_types(k_c.dtype, cos_c.dtype) if has_kv else q_out_dtype
        v_out_dtype = (k_c.dtype if k_eq_v else v_c.dtype) if has_kv else q_out_dtype

        q_out = torch.empty((batch, h_q, seq_len, head_dim), dtype=q_out_dtype, device=q_c.device)
        k_out = torch.empty((batch, h_kv, seq_len, head_dim), dtype=k_out_dtype, device=q_c.device) if has_kv else None
        v_out = torch.empty((batch, h_kv, seq_len, head_dim), dtype=v_out_dtype, device=q_c.device) if has_kv else None

        save_rstd = any(ctx.needs_input_grad[:5])
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=q_c.device)
        rstd_q = torch.empty((n_tokens, h_q), dtype=torch.float32, device=q_c.device) if save_rstd else empty_f32
        rstd_k = (
            torch.empty((n_tokens, h_kv), dtype=torch.float32, device=q_c.device)
            if (save_rstd and has_kv)
            else empty_f32
        )
        rstd_v = (
            torch.empty((n_tokens, h_kv), dtype=torch.float32, device=q_c.device)
            if (save_rstd and has_kv and not k_eq_v)
            else empty_f32
        )

        cos_b_stride = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
        cos_s_stride = cos_c.stride(1)
        sin_b_stride = sin_c.stride(0) if sin_c.shape[0] > 1 else 0
        sin_s_stride = sin_c.stride(1)

        total_heads = h_q + (h_kv if (has_kv and k_eq_v) else (2 * h_kv if has_kv else 0))
        if n_tokens > 0 and total_heads > 0:
            block_half_d = _next_pow2(head_dim // 2)
            _qk_norm_rope_fwd_kernel[(n_tokens, total_heads)](
                q_c,
                k_c,
                v_c,
                wq_c,
                wk_c,
                cos_c,
                sin_c,
                q_out,
                k_out if k_out is not None else q_out,
                v_out if v_out is not None else q_out,
                rstd_q,
                rstd_k,
                rstd_v,
                seq_len,
                h_q,
                h_kv,
                head_dim,
                cos_b_stride,
                cos_s_stride,
                sin_b_stride,
                sin_s_stride,
                float(eps_q),
                float(eps_k),
                float(eps_v),
                1 if save_rstd else 0,
                HAS_KV=has_kv,
                K_EQ_V=k_eq_v,
                BLOCK_HALF_D=block_half_d,
                num_warps=_rope_num_warps(block_half_d),
            )

        if save_rstd:
            ctx.save_for_backward(
                q_c,
                k_c if has_kv else None,
                v_c if (has_kv and not k_eq_v) else None,
                wq_c,
                wk_c if has_kv else None,
                cos_c,
                sin_c,
                rstd_q,
                rstd_k if has_kv else None,
                rstd_v if (has_kv and not k_eq_v) else None,
            )
            ctx.meta = (
                batch,
                seq_len,
                h_q,
                h_kv,
                head_dim,
                has_kv,
                k_eq_v,
                cos_b_stride,
                cos_s_stride,
                sin_b_stride,
                sin_s_stride,
                wq.dtype,
                wk.dtype if wk is not None else wq.dtype,
            )
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_out, dk_out, dv_out):
        q_c, k_c, v_c, wq_c, wk_c, cos_c, sin_c, rstd_q, rstd_k, rstd_v = ctx.saved_tensors
        (
            batch,
            seq_len,
            h_q,
            h_kv,
            head_dim,
            has_kv,
            k_eq_v,
            cos_b_stride,
            cos_s_stride,
            sin_b_stride,
            sin_s_stride,
            wq_dtype,
            wk_dtype,
        ) = ctx.meta
        n_tokens = batch * seq_len
        needs_q, needs_k, needs_v, needs_wq, needs_wk = ctx.needs_input_grad[:5]
        needs_k = needs_k and has_kv
        needs_v = needs_v and has_kv and not k_eq_v
        needs_wk = needs_wk and has_kv

        dq_in = torch.empty_like(q_c) if needs_q else None
        dk_in = torch.empty_like(k_c) if needs_k else None
        dv_in = torch.empty_like(v_c) if needs_v else None

        if n_tokens == 0:
            dwq = torch.zeros((head_dim,), dtype=wq_dtype, device=q_c.device) if needs_wq else None
            dwk = torch.zeros((head_dim,), dtype=wk_dtype, device=q_c.device) if needs_wk else None
            return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None, None

        num_ctas_t = min(n_tokens, _MAX_BWD_CTAS)
        pdwq = torch.empty((num_ctas_t * h_q, head_dim), dtype=torch.float32, device=q_c.device) if needs_wq else None
        pdwk = torch.empty((num_ctas_t * h_kv, head_dim), dtype=torch.float32, device=q_c.device) if needs_wk else None

        dq_out_c = dq_out.contiguous() if dq_out is not None else q_c
        dk_out_c = dk_out.contiguous() if (has_kv and dk_out is not None) else q_c
        dv_out_c = dv_out.contiguous() if (has_kv and dv_out is not None) else q_c

        empty_f32 = torch.empty((0,), dtype=torch.float32, device=q_c.device)
        total_heads = h_q + (h_kv if (has_kv and k_eq_v) else (2 * h_kv if has_kv else 0))
        block_half_d = _next_pow2(head_dim // 2)
        _qk_norm_rope_bwd_kernel[(num_ctas_t, total_heads)](
            q_c,
            k_c if k_c is not None else q_c,
            v_c if v_c is not None else q_c,
            wq_c,
            wk_c if wk_c is not None else wq_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k if rstd_k is not None else empty_f32,
            rstd_v if rstd_v is not None else empty_f32,
            dq_out_c,
            dk_out_c,
            dv_out_c,
            dq_in if dq_in is not None else q_c,
            dk_in if dk_in is not None else q_c,
            dv_in if dv_in is not None else q_c,
            pdwq if pdwq is not None else empty_f32,
            pdwk if pdwk is not None else empty_f32,
            n_tokens,
            seq_len,
            h_q,
            h_kv,
            head_dim,
            num_ctas_t,
            cos_b_stride,
            cos_s_stride,
            sin_b_stride,
            sin_s_stride,
            1 if dq_out is not None else 0,
            1 if (has_kv and dk_out is not None) else 0,
            1 if (has_kv and dv_out is not None) else 0,
            1 if needs_q else 0,
            1 if needs_k else 0,
            1 if needs_v else 0,
            1 if needs_wq else 0,
            1 if needs_wk else 0,
            HAS_KV=has_kv,
            K_EQ_V=k_eq_v,
            BLOCK_HALF_D=block_half_d,
            num_warps=_rope_num_warps(block_half_d),
        )

        dwq = None if pdwq is None else pdwq.sum(dim=0).to(wq_dtype)
        dwk = None if pdwk is None else pdwk.sum(dim=0).to(wk_dtype)
        return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None, None


def gemma4_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor | None,
    v_raw: torch.Tensor | None,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_eq_v: bool = False,
    eps_q: float = 1e-6,
    eps_k: float = 1e-6,
    eps_v: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused Q/K/V RMSNorm + RoPE emitting contiguous ``[B, H, S, D]`` tensors directly."""
    head_dim = q_raw.shape[-1]
    kv_ok = k_raw is None or (
        k_raw.dtype == q_raw.dtype
        and k_raw.device == q_raw.device
        and k_norm_weight is not None
        and k_norm_weight.device == q_raw.device
        and (
            (k_eq_v and eps_k == eps_v)
            or (not k_eq_v and v_raw is not None and v_raw.dtype == q_raw.dtype and v_raw.device == q_raw.device)
        )
    )
    if (
        _uses_triton_qk_rope(q_raw, head_dim)
        and kv_ok
        and q_norm_weight.device == q_raw.device
        and cos.device == q_raw.device
        and sin.device == q_raw.device
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        with _autocast_off(q_raw.device):
            return _QKNormRopeFunction.apply(
                q_raw,
                k_raw,
                None if k_eq_v else v_raw,
                q_norm_weight,
                k_norm_weight,
                cos,
                sin,
                bool(k_eq_v),
                float(eps_q),
                float(eps_k),
                float(eps_v),
            )

    q_normed = _rms_norm_eager(q_raw, q_norm_weight, eps_q)
    q_out = _apply_rope_eager(q_normed, cos, sin).transpose(1, 2).contiguous()
    if k_raw is None:
        return q_out, None, None
    k_normed = _rms_norm_eager(k_raw, k_norm_weight, eps_k)
    k_out = _apply_rope_eager(k_normed, cos, sin).transpose(1, 2).contiguous()
    v_src = k_raw if k_eq_v else v_raw
    v_out = _rms_norm_eager(v_src, None, eps_v).transpose(1, 2).contiguous()
    return q_out, k_out, v_out


def warm_gemma4_op_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int = 2816,
    head_dims: tuple[int, ...] = (256, 512),
) -> None:
    """Compile all fused Gemma 4 layer and attention Triton kernels (fwd + bwd) rank-locally."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_GEMMA4_DTYPES:
        return
    if 0 < hidden_size <= _MAX_NORM_DIM:
        res = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        attn = torch.zeros_like(res, requires_grad=True)
        w = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        rm, f1, f2, r_in = gemma4_post_attn_fork_norm(res, attn, w, w, w, w, scalar_root_size=hidden_size**-0.5)
        (rm.sum() + f1.sum() + f2.sum() + r_in.sum()).backward()
        with torch.no_grad():
            gemma4_post_attn_fork_norm(
                res.detach(),
                attn.detach(),
                w.detach(),
                w.detach(),
                w.detach(),
                w.detach(),
                scalar_root_size=hidden_size**-0.5,
            )

        res2 = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        h1 = torch.zeros_like(res2, requires_grad=True)
        h2 = torch.zeros_like(res2, requires_grad=True)
        w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        scalar = torch.ones((1,), device=device, dtype=dtype)
        merged = gemma4_post_ffn_merge_norm_scale(res2, h1, h2, w2, w2, w2, scalar)
        merged.sum().backward()
        with torch.no_grad():
            gemma4_post_ffn_merge_norm_scale(
                res2.detach(), h1.detach(), h2.detach(), w2.detach(), w2.detach(), w2.detach(), scalar
            )

    for head_dim in sorted(set(head_dims)):
        if not (0 < head_dim <= _MAX_HEAD_DIM and head_dim % 2 == 0):
            continue
        cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
        wq = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        wk = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        for k_eq_v in (False, True):
            q = torch.zeros((1, 4, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
            v = None if k_eq_v else torch.zeros((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
            qo, ko, vo = gemma4_qk_norm_rope(q, k, v, wq, wk, cos, sin, k_eq_v=k_eq_v)
            (qo.sum() + ko.sum() + vo.sum()).backward()
            with torch.no_grad():
                gemma4_qk_norm_rope(
                    q.detach(),
                    k.detach(),
                    None if v is None else v.detach(),
                    wq.detach(),
                    wk.detach(),
                    cos,
                    sin,
                    k_eq_v=k_eq_v,
                )
