"""Fused Gemma 4 decoder-layer, router, and attention kernels: post-attention 4-way fork norm, post-FFN 5-way merge
norm+scale, atomic-free fused router softmax+top-k+per-expert-scale, and vectorized Q/K/V RMSNorm + RoPE emitting
either ``[B, H, S, D]`` contiguous or zero-copy ``[B, S, H, D]``-backed views for FlashAttention-3."""

from __future__ import annotations

import contextlib
import functools

import torch
import torch.nn.functional as F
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
_MAX_ROUTER_EXPERTS = 256
_MAX_ROUTER_TOP_K = 16
_DEFAULT_BWD_CTAS = 128
_ROUTER_FWD_BLOCK_R = 32

_empty_f32_cache: dict[int, torch.Tensor] = {}


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _norm_num_warps(block_d: int) -> int:
    # Cap at 8 warps (256 threads) so BLOCK_D=4096 processes 16 elements/thread (2x 128-bit bf16 vector ops) and
    # keeps register headroom for 2 active CTAs/SM on Hopper/Blackwell without register spills.
    if block_d <= 256:
        return 4
    return 8


def _rope_tile_config(block_half_d: int) -> tuple[int, int]:
    """``(block_t, num_warps)`` for forward RoPE ensuring 8 elements/thread along ``D`` for 128-bit bf16 ops."""
    if block_half_d <= 128:
        return 8, 4
    if block_half_d <= 256:
        return 4, 4
    return 2, 8


def _rope_bwd_tile_config(block_half_d: int) -> tuple[int, int]:
    """``(block_t, num_warps)`` for ``_qk_norm_rope_bwd_kernel`` capping ``BLOCK_T * BLOCK_HALF_D == 512`` (4 regs/tile
    at 4 warps) so D=256 and D=512 full-attention K=V backward compile with zero register spills and 4+ CTAs/SM."""
    if block_half_d <= 128:
        return 4, 4
    if block_half_d <= 256:
        return 2, 4
    return 1, 4


@functools.lru_cache(maxsize=16)
def _sm_count_for_index(device_idx: int) -> int:
    try:
        return int(torch.cuda.get_device_properties(device_idx).multi_processor_count)
    except Exception:
        return _DEFAULT_BWD_CTAS // 2


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return _DEFAULT_BWD_CTAS // 2
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _sm_count_for_index(idx)


def _bwd_num_ctas(device: torch.device) -> int:
    """2 CTAs per SM (264 on H200) for full-SM occupancy and zero tail wave during partial weight-grad reduction."""
    return max(1, 2 * _sm_count(device))


def _empty_f32(device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return torch.empty((0,), dtype=torch.float32, device=device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _empty_f32_cache.get(idx)
    if buf is None:
        buf = torch.empty((0,), dtype=torch.float32, device=device)
        _empty_f32_cache[idx] = buf
    return buf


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


def _uses_triton_router(scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int) -> bool:
    return (
        triton is not None
        and scores.device.type == "cuda"
        and scores.dtype in FUSED_GEMMA4_DTYPES
        and per_expert_scale.dtype in FUSED_GEMMA4_DTYPES
        and per_expert_scale.device == scores.device
        and scores.ndim == 2
        and per_expert_scale.ndim == 1
        and 0 < scores.shape[1] <= _MAX_ROUTER_EXPERTS
        and per_expert_scale.shape[0] == scores.shape[1]
        and 0 < top_k <= min(_MAX_ROUTER_TOP_K, scores.shape[1])
    )


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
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
        SAVE_RSTD: tl.constexpr,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        if row >= zero64 + n_rows:
            return
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        base = row * dim64 + offs
        inv_d = 1.0 / dim

        attn = tl.load(attn_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        res = tl.load(res_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        rstd_attn = tl.rsqrt(tl.sum(attn * attn, axis=0) * inv_d + eps_post_attn)
        post_attn = (attn * rstd_attn * w_post).to(res_mid_ptr.dtype.element_ty)
        res_mid_q = (res + post_attn.to(tl.float32)).to(res_mid_ptr.dtype.element_ty)
        tl.store(res_mid_ptr + base, res_mid_q, mask=mask, eviction_policy="evict_first")

        mid_f = res_mid_q.to(tl.float32)
        rstd_mid = tl.rsqrt(tl.sum(mid_f * mid_f, axis=0) * inv_d + eps_mid)
        u_mid = mid_f * rstd_mid

        w_ffn1 = tl.load(w_ffn1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ffn1 = (u_mid * w_ffn1).to(ffn1_ptr.dtype.element_ty)
        tl.store(ffn1_ptr + base, ffn1, mask=mask, eviction_policy="evict_first")

        w_ffn2 = tl.load(w_ffn2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ffn2 = (u_mid * w_ffn2).to(ffn2_ptr.dtype.element_ty)
        tl.store(ffn2_ptr + base, ffn2, mask=mask, eviction_policy="evict_first")

        # Round router.norm(res_mid) in-register before applying router.scale * scalar_root_size.
        w_router = tl.load(w_router_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_mid_q = u_mid.to(router_ptr.dtype.element_ty).to(tl.float32)
        router_in = (u_mid_q * w_router * scalar_root_size).to(router_ptr.dtype.element_ty)
        tl.store(router_ptr + base, router_in, mask=mask, eviction_policy="evict_first")

        if SAVE_RSTD:
            tl.store(rstd_attn_ptr + row, rstd_attn)
            tl.store(rstd_mid_ptr + row, rstd_mid)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _post_attn_fork_norm_bwd_all_kernel(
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
        pdw_all_ptr,
        n_rows,
        dim,
        num_ctas,
        scalar_root_size,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-branch training fast path: all 4 incoming grads present, all 6 outputs written, packed ``[4, C, D]``
        partial weight grads, and on-demand L1 weight loads to avoid register spills."""
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        inv_d = 1.0 / dim

        acc_dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_ffn1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_ffn2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_router = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(cta_id, n_rows, num_ctas):
            row64 = zero64 + row
            base = row64 * dim64 + offs

            res_mid_f = tl.load(res_mid_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r_mid = tl.load(rstd_mid_ptr + row64).to(tl.float32)
            u_mid = res_mid_f * r_mid

            gf1 = tl.load(g_ffn1_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_ffn1 = tl.load(w_ffn1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_u = gf1 * w_ffn1
            acc_dw_ffn1 = acc_dw_ffn1 + gf1 * u_mid

            gf2 = tl.load(g_ffn2_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_ffn2 = tl.load(w_ffn2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_u = g_u + gf2 * w_ffn2
            acc_dw_ffn2 = acc_dw_ffn2 + gf2 * u_mid

            gr = tl.load(g_router_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_router = tl.load(w_router_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_u = g_u + gr * (w_router * scalar_root_size)
            u_mid_q = u_mid.to(res_mid_ptr.dtype.element_ty).to(tl.float32)
            acc_dw_router = acc_dw_router + gr * (u_mid_q * scalar_root_size)

            dot_mid = tl.sum(tl.where(mask, g_u * u_mid, 0.0), axis=0) * inv_d
            d_res_mid = r_mid * (g_u - u_mid * dot_mid) + tl.load(
                g_res_mid_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            tl.store(
                d_res_ptr + base, d_res_mid.to(d_res_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
            )

            attn_f = tl.load(attn_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r_attn = tl.load(rstd_attn_ptr + row64).to(tl.float32)
            u_attn = attn_f * r_attn
            acc_dw_post = acc_dw_post + d_res_mid * u_attn

            w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_u_attn = d_res_mid * w_post
            dot_attn = tl.sum(tl.where(mask, g_u_attn * u_attn, 0.0), axis=0) * inv_d
            d_attn = r_attn * (g_u_attn - u_attn * dot_attn)
            tl.store(
                d_attn_ptr + base, d_attn.to(d_attn_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
            )

        plane = (zero64 + num_ctas) * dim64
        p_base = cta64 * dim64 + offs
        tl.store(pdw_all_ptr + p_base, acc_dw_post, mask=mask)
        tl.store(pdw_all_ptr + plane + p_base, acc_dw_ffn1, mask=mask)
        tl.store(pdw_all_ptr + 2 * plane + p_base, acc_dw_ffn2, mask=mask)
        tl.store(pdw_all_ptr + 3 * plane + p_base, acc_dw_router, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas", "flags"])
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
        flags,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """General fork-norm backward handling arbitrary partial ``requires_grad`` and ``None`` grads via bitmask."""
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        inv_d = 1.0 / dim

        has_g_res_mid = (flags & 1) != 0
        has_g_ffn1 = (flags & 2) != 0
        has_g_ffn2 = (flags & 4) != 0
        has_g_router = (flags & 8) != 0
        write_d_res = (flags & 16) != 0
        write_d_attn = (flags & 32) != 0
        write_dw_post = (flags & 64) != 0
        write_dw_ffn1 = (flags & 128) != 0
        write_dw_ffn2 = (flags & 256) != 0
        write_dw_router = (flags & 512) != 0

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

            g_u = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if has_g_ffn1:
                gf1 = tl.load(g_ffn1_ptr + base, mask=mask, other=0.0).to(tl.float32)
                w_ffn1 = tl.load(w_ffn1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gf1 * w_ffn1
                if write_dw_ffn1:
                    acc_dw_ffn1 = acc_dw_ffn1 + gf1 * u_mid
            if has_g_ffn2:
                gf2 = tl.load(g_ffn2_ptr + base, mask=mask, other=0.0).to(tl.float32)
                w_ffn2 = tl.load(w_ffn2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gf2 * w_ffn2
                if write_dw_ffn2:
                    acc_dw_ffn2 = acc_dw_ffn2 + gf2 * u_mid
            if has_g_router:
                gr = tl.load(g_router_ptr + base, mask=mask, other=0.0).to(tl.float32)
                w_router = tl.load(w_router_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g_u = g_u + gr * (w_router * scalar_root_size)
                if write_dw_router:
                    u_mid_q = u_mid.to(res_mid_ptr.dtype.element_ty).to(tl.float32)
                    acc_dw_router = acc_dw_router + gr * (u_mid_q * scalar_root_size)

            dot_mid = tl.sum(tl.where(mask, g_u * u_mid, 0.0), axis=0) * inv_d
            d_res_mid = r_mid * (g_u - u_mid * dot_mid)
            if has_g_res_mid:
                d_res_mid = d_res_mid + tl.load(g_res_mid_ptr + base, mask=mask, other=0.0).to(tl.float32)

            if write_d_res:
                tl.store(d_res_ptr + base, d_res_mid.to(d_res_ptr.dtype.element_ty), mask=mask)

            if write_d_attn | write_dw_post:
                attn_f = tl.load(attn_ptr + base, mask=mask, other=0.0).to(tl.float32)
                r_attn = tl.load(rstd_attn_ptr + row64).to(tl.float32)
                u_attn = attn_f * r_attn
                if write_dw_post:
                    acc_dw_post = acc_dw_post + d_res_mid * u_attn
                if write_d_attn:
                    w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    g_u_attn = d_res_mid * w_post
                    dot_attn = tl.sum(tl.where(mask, g_u_attn * u_attn, 0.0), axis=0) * inv_d
                    d_attn = r_attn * (g_u_attn - u_attn * dot_attn)
                    tl.store(d_attn_ptr + base, d_attn.to(d_attn_ptr.dtype.element_ty), mask=mask)

        p_base = cta64 * dim64 + offs
        if write_dw_post:
            tl.store(pdw_post_ptr + p_base, acc_dw_post, mask=mask)
        if write_dw_ffn1:
            tl.store(pdw_ffn1_ptr + p_base, acc_dw_ffn1, mask=mask)
        if write_dw_ffn2:
            tl.store(pdw_ffn2_ptr + p_base, acc_dw_ffn2, mask=mask)
        if write_dw_router:
            tl.store(pdw_router_ptr + p_base, acc_dw_router, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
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
        SAVE_RSTD: tl.constexpr,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        if row >= zero64 + n_rows:
            return
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        base = row * dim64 + offs
        inv_d = 1.0 / dim

        h1 = tl.load(h1_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h2 = tl.load(h2_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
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

        res = tl.load(res_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        pre_scale = (res + n_post.to(tl.float32)).to(out_ptr.dtype.element_ty)
        scalar = tl.load(scalar_ptr).to(tl.float32)
        out = (pre_scale.to(tl.float32) * scalar).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base, out, mask=mask, eviction_policy="evict_first")

        if SAVE_RSTD:
            tl.store(rstd1_ptr + row, rstd1)
            tl.store(rstd2_ptr + row, rstd2)
            tl.store(rstd_post_ptr + row, rstd_post)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _post_ffn_merge_norm_scale_bwd_all_kernel(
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
        pdw_all_ptr,
        pd_scalar_ptr,
        n_rows,
        dim,
        num_ctas,
        WRITE_DSCALAR: tl.constexpr,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-branch training fast path for post-FFN merge backward with packed ``[3, C, D]`` partial weight grads.
        Specializes ``WRITE_DSCALAR`` at compile time so Gemma 4's non-trainable ``layer_scalar`` buffer skips loading
        ``res_ptr`` entirely while still using the packed 3-way partial reduction."""
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        inv_d = 1.0 / dim

        scalar = tl.load(scalar_ptr).to(tl.float32)

        acc_dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_d_scalar = 0.0

        for row in range(cta_id, n_rows, num_ctas):
            row64 = zero64 + row
            base = row64 * dim64 + offs

            g_out = tl.load(g_out_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d_pre = g_out * scalar
            tl.store(
                d_res_ptr + base,
                d_pre.to(d_res_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )

            h1 = tl.load(h1_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            h2 = tl.load(h2_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r1 = tl.load(rstd1_ptr + row64).to(tl.float32)
            r2 = tl.load(rstd2_ptr + row64).to(tl.float32)
            r_post = tl.load(rstd_post_ptr + row64).to(tl.float32)

            w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            u1 = h1 * r1
            u2 = h2 * r2
            n1 = (u1 * w1).to(h1_ptr.dtype.element_ty).to(tl.float32)
            n2 = (u2 * w2).to(h2_ptr.dtype.element_ty).to(tl.float32)
            h_sum = (n1 + n2).to(h1_ptr.dtype.element_ty).to(tl.float32)
            u_post = h_sum * r_post

            w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if WRITE_DSCALAR:
                res = tl.load(res_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                n_post = (u_post * w_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                pre_scale = (res + n_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                acc_d_scalar = acc_d_scalar + tl.sum(tl.where(mask, g_out * pre_scale, 0.0), axis=0)

            acc_dw_post = acc_dw_post + d_pre * u_post

            g_u_post = d_pre * w_post
            dot_post = tl.sum(tl.where(mask, g_u_post * u_post, 0.0), axis=0) * inv_d
            d_h_sum = r_post * (g_u_post - u_post * dot_post)

            acc_dw1 = acc_dw1 + d_h_sum * u1
            g_u1 = d_h_sum * w1
            dot1 = tl.sum(tl.where(mask, g_u1 * u1, 0.0), axis=0) * inv_d
            d_h1 = r1 * (g_u1 - u1 * dot1)
            tl.store(
                d_h1_ptr + base,
                d_h1.to(d_h1_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )

            acc_dw2 = acc_dw2 + d_h_sum * u2
            g_u2 = d_h_sum * w2
            dot2 = tl.sum(tl.where(mask, g_u2 * u2, 0.0), axis=0) * inv_d
            d_h2 = r2 * (g_u2 - u2 * dot2)
            tl.store(
                d_h2_ptr + base,
                d_h2.to(d_h2_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )

        plane = (zero64 + num_ctas) * dim64
        p_base = cta64 * dim64 + offs
        tl.store(pdw_all_ptr + p_base, acc_dw1, mask=mask)
        tl.store(pdw_all_ptr + plane + p_base, acc_dw2, mask=mask)
        tl.store(pdw_all_ptr + 2 * plane + p_base, acc_dw_post, mask=mask)
        if WRITE_DSCALAR:
            tl.store(pd_scalar_ptr + cta64, acc_d_scalar)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas", "flags"])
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
        flags,
        DIM_ALIGNED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """General merge-norm backward handling arbitrary partial ``requires_grad`` via bitmask."""
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        offs = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
        mask = offs < dim
        dim64 = zero64 + dim
        if DIM_ALIGNED:
            dim64 = tl.multiple_of(dim64, 16)
            mask = tl.max_constancy(mask, 16)
        inv_d = 1.0 / dim

        write_d_res = (flags & 1) != 0
        write_d_h1 = (flags & 2) != 0
        write_d_h2 = (flags & 4) != 0
        write_dw1 = (flags & 8) != 0
        write_dw2 = (flags & 16) != 0
        write_dw_post = (flags & 32) != 0
        write_d_scalar = (flags & 64) != 0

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
            if write_d_res:
                tl.store(d_res_ptr + base, d_pre.to(d_res_ptr.dtype.element_ty), mask=mask)

            h1 = tl.load(h1_ptr + base, mask=mask, other=0.0).to(tl.float32)
            h2 = tl.load(h2_ptr + base, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(rstd1_ptr + row64).to(tl.float32)
            r2 = tl.load(rstd2_ptr + row64).to(tl.float32)
            r_post = tl.load(rstd_post_ptr + row64).to(tl.float32)

            w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            u1 = h1 * r1
            u2 = h2 * r2
            n1 = (u1 * w1).to(h1_ptr.dtype.element_ty).to(tl.float32)
            n2 = (u2 * w2).to(h2_ptr.dtype.element_ty).to(tl.float32)
            h_sum = (n1 + n2).to(h1_ptr.dtype.element_ty).to(tl.float32)
            u_post = h_sum * r_post

            w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if write_d_scalar:
                res = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
                n_post = (u_post * w_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                pre_scale = (res + n_post).to(h1_ptr.dtype.element_ty).to(tl.float32)
                acc_d_scalar = acc_d_scalar + tl.sum(tl.where(mask, g_out * pre_scale, 0.0), axis=0)

            if write_dw_post:
                acc_dw_post = acc_dw_post + d_pre * u_post

            g_u_post = d_pre * w_post
            dot_post = tl.sum(tl.where(mask, g_u_post * u_post, 0.0), axis=0) * inv_d
            d_h_sum = r_post * (g_u_post - u_post * dot_post)

            if write_dw1:
                acc_dw1 = acc_dw1 + d_h_sum * u1
            if write_d_h1:
                g_u1 = d_h_sum * w1
                dot1 = tl.sum(tl.where(mask, g_u1 * u1, 0.0), axis=0) * inv_d
                d_h1 = r1 * (g_u1 - u1 * dot1)
                tl.store(d_h1_ptr + base, d_h1.to(d_h1_ptr.dtype.element_ty), mask=mask)

            if write_dw2:
                acc_dw2 = acc_dw2 + d_h_sum * u2
            if write_d_h2:
                g_u2 = d_h_sum * w2
                dot2 = tl.sum(tl.where(mask, g_u2 * u2, 0.0), axis=0) * inv_d
                d_h2 = r2 * (g_u2 - u2 * dot2)
                tl.store(d_h2_ptr + base, d_h2.to(d_h2_ptr.dtype.element_ty), mask=mask)

        p_base = cta64 * dim64 + offs
        if write_dw1:
            tl.store(pdw1_ptr + p_base, acc_dw1, mask=mask)
        if write_dw2:
            tl.store(pdw2_ptr + p_base, acc_dw2, mask=mask)
        if write_dw_post:
            tl.store(pdw_post_ptr + p_base, acc_dw_post, mask=mask)
        if write_d_scalar:
            tl.store(pd_scalar_ptr + cta64, acc_d_scalar)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "h_q",
            "h_kv",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
        ]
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
        n_tokens,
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
        SAVE_RSTD: tl.constexpr,
        HAS_KV: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BSHD_OUTPUT: tl.constexpr,
        BATCH_ONE: tl.constexpr,
        D_ALIGNED: tl.constexpr,
        HALF_D_ALIGNED: tl.constexpr,
        COS_SIN_ALIGNED: tl.constexpr,
        EXACT_HALF_D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        """2D-tiled ``(BLOCK_T, BLOCK_HALF_D)`` Q/K/V RMSNorm + RoPE kernel with 128-bit vectorized loads/stores and
        optional zero-copy contiguous ``[B, S, H, D]`` output for Hopper FlashAttention-3."""
        zero64 = tl.full((), 0, tl.int64)
        t_start = tl.program_id(0) * BLOCK_T
        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens
        t64 = t_offs.to(tl.int64)
        pid_h = zero64 + tl.program_id(1)

        seq64 = zero64 + seq_len
        hq64 = zero64 + h_q
        hkv64 = zero64 + h_kv
        if D_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            d_h = tl.multiple_of(head_dim, 16)
        else:
            d_h = head_dim
        d64 = zero64 + d_h
        half_d = head_dim // 2
        if HALF_D_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            half_d_h = tl.multiple_of(half_d, 16)
        else:
            half_d_h = half_d
        half_d64 = zero64 + half_d_h
        if COS_SIN_ALIGNED:
            cos_b_s = zero64 + tl.multiple_of(cos_b_stride, 16)
            cos_s_s = zero64 + tl.multiple_of(cos_s_stride, 16)
            sin_b_s = zero64 + tl.multiple_of(sin_b_stride, 16)
            sin_s_s = zero64 + tl.multiple_of(sin_s_stride, 16)
        else:
            cos_b_s = zero64 + cos_b_stride
            cos_s_s = zero64 + cos_s_stride
            sin_b_s = zero64 + sin_b_stride
            sin_s_s = zero64 + sin_s_stride
        if BATCH_ONE:
            b = tl.zeros((BLOCK_T,), dtype=tl.int64)
            s = t64
        else:
            b = t64 // seq64
            s = t64 % seq64
        offs = tl.arange(0, BLOCK_HALF_D)
        d_mask = offs < half_d
        if EXACT_HALF_D:  # noqa: SIM108 - Triton constexpr branch pruning
            mask_2d = t_mask[:, None]
        else:
            mask_2d = t_mask[:, None] & d_mask[None, :]
        inv_d = 1.0 / head_dim

        if pid_h < hq64:
            h = pid_h
            in_base = (t64 * hq64 + h) * d64
            if BSHD_OUTPUT:  # noqa: SIM108 - Triton constexpr branch pruning
                out_base = in_base
            else:
                out_base = ((b * hq64 + h) * seq64 + s) * d64

            x1 = tl.load(q_in_ptr + in_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(q_in_ptr + in_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            w1 = tl.load(wq_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(wq_ptr + half_d64 + offs, mask=d_mask, other=0.0).to(tl.float32)

            sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
            rstd = tl.rsqrt(sum_sq * inv_d + eps_q)
            n1 = (x1 * rstd[:, None] * w1[None, :]).to(q_in_ptr.dtype.element_ty).to(tl.float32)
            n2 = (x2 * rstd[:, None] * w2[None, :]).to(q_in_ptr.dtype.element_ty).to(tl.float32)

            cos_base = b * cos_b_s + s * cos_s_s
            sin_base = b * sin_b_s + s * sin_s_s
            c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )

            y1 = n1 * c1 - n2 * s1
            y2 = n2 * c2 + n1 * s2
            tl.store(q_out_ptr + out_base[:, None] + offs[None, :], y1.to(q_out_ptr.dtype.element_ty), mask=mask_2d)
            tl.store(
                q_out_ptr + out_base[:, None] + half_d64 + offs[None, :],
                y2.to(q_out_ptr.dtype.element_ty),
                mask=mask_2d,
            )
            if SAVE_RSTD:
                tl.store(rstd_q_ptr + (t64 * hq64 + h), rstd, mask=t_mask)
        elif HAS_KV:
            if pid_h < hq64 + hkv64:
                h = pid_h - hq64
                in_base = (t64 * hkv64 + h) * d64
                if BSHD_OUTPUT:  # noqa: SIM108 - Triton constexpr branch pruning
                    out_base = in_base
                else:
                    out_base = ((b * hkv64 + h) * seq64 + s) * d64

                x1 = tl.load(k_in_ptr + in_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(k_in_ptr + in_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                    tl.float32
                )
                w1 = tl.load(wk_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)
                w2 = tl.load(wk_ptr + half_d64 + offs, mask=d_mask, other=0.0).to(tl.float32)

                sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
                rstd = tl.rsqrt(sum_sq * inv_d + eps_k)
                u1 = x1 * rstd[:, None]
                u2 = x2 * rstd[:, None]

                if K_EQ_V:
                    tl.store(
                        v_out_ptr + out_base[:, None] + offs[None, :],
                        u1.to(v_out_ptr.dtype.element_ty),
                        mask=mask_2d,
                    )
                    tl.store(
                        v_out_ptr + out_base[:, None] + half_d64 + offs[None, :],
                        u2.to(v_out_ptr.dtype.element_ty),
                        mask=mask_2d,
                    )

                n1 = (u1 * w1[None, :]).to(k_in_ptr.dtype.element_ty).to(tl.float32)
                n2 = (u2 * w2[None, :]).to(k_in_ptr.dtype.element_ty).to(tl.float32)

                cos_base = b * cos_b_s + s * cos_s_s
                sin_base = b * sin_b_s + s * sin_s_s
                c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                    tl.float32
                )
                s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                    tl.float32
                )

                y1 = n1 * c1 - n2 * s1
                y2 = n2 * c2 + n1 * s2
                tl.store(
                    k_out_ptr + out_base[:, None] + offs[None, :], y1.to(k_out_ptr.dtype.element_ty), mask=mask_2d
                )
                tl.store(
                    k_out_ptr + out_base[:, None] + half_d64 + offs[None, :],
                    y2.to(k_out_ptr.dtype.element_ty),
                    mask=mask_2d,
                )
                if SAVE_RSTD:
                    tl.store(rstd_k_ptr + (t64 * hkv64 + h), rstd, mask=t_mask)
            elif not K_EQ_V:
                h = pid_h - hq64 - hkv64
                in_base = (t64 * hkv64 + h) * d64
                if BSHD_OUTPUT:  # noqa: SIM108 - Triton constexpr branch pruning
                    out_base = in_base
                else:
                    out_base = ((b * hkv64 + h) * seq64 + s) * d64

                x1 = tl.load(v_in_ptr + in_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(v_in_ptr + in_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0).to(
                    tl.float32
                )
                sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
                rstd = tl.rsqrt(sum_sq * inv_d + eps_v)
                u1 = x1 * rstd[:, None]
                u2 = x2 * rstd[:, None]
                tl.store(
                    v_out_ptr + out_base[:, None] + offs[None, :], u1.to(v_out_ptr.dtype.element_ty), mask=mask_2d
                )
                tl.store(
                    v_out_ptr + out_base[:, None] + half_d64 + offs[None, :],
                    u2.to(v_out_ptr.dtype.element_ty),
                    mask=mask_2d,
                )
                if SAVE_RSTD:
                    tl.store(rstd_v_ptr + (t64 * hkv64 + h), rstd, mask=t_mask)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "h_q",
            "h_kv",
            "num_ctas_t",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
            "dq_b_stride",
            "dq_h_stride",
            "dq_s_stride",
            "dk_b_stride",
            "dk_h_stride",
            "dk_s_stride",
            "dv_b_stride",
            "dv_h_stride",
            "dv_s_stride",
            "flags",
        ]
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
        dq_b_stride,
        dq_h_stride,
        dq_s_stride,
        dk_b_stride,
        dk_h_stride,
        dk_s_stride,
        dv_b_stride,
        dv_h_stride,
        dv_s_stride,
        flags,
        HAS_KV: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BATCH_ONE: tl.constexpr,
        D_ALIGNED: tl.constexpr,
        HALF_D_ALIGNED: tl.constexpr,
        COS_SIN_ALIGNED: tl.constexpr,
        OUT_STRIDES_ALIGNED: tl.constexpr,
        EXACT_HALF_D: tl.constexpr,
        EXACT_T: tl.constexpr,
        ALL_ACTIVE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        """Strided, zero-copy 2D-tiled Q/K/V RMSNorm + RoPE backward handling both ``[B, H, S, D]`` and ``[B, S, H, D]``
        incoming attention gradients without intermediate transpose copies.

        Accumulates ``dwq``/``dwk`` in 2D registers across contiguous per-CTA token spans and runs a single post-loop
        cross-warp reduction (eliminating 2x per-iteration shared-memory barriers), with compile-time branch pruning
        under ``ALL_ACTIVE`` and unmasked 128-bit loads/stores under ``EXACT_T and EXACT_HALF_D``.
        """
        zero64 = tl.full((), 0, tl.int64)
        cta_t = tl.program_id(0)
        cta_t64 = zero64 + cta_t
        pid_h = zero64 + tl.program_id(1)
        seq64 = zero64 + seq_len
        hq64 = zero64 + h_q
        hkv64 = zero64 + h_kv
        if D_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            d_h = tl.multiple_of(head_dim, 16)
        else:
            d_h = head_dim
        d64 = zero64 + d_h
        half_d = head_dim // 2
        if HALF_D_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            half_d_h = tl.multiple_of(half_d, 16)
        else:
            half_d_h = half_d
        half_d64 = zero64 + half_d_h
        if COS_SIN_ALIGNED:
            cos_b_s = zero64 + tl.multiple_of(cos_b_stride, 16)
            cos_s_s = zero64 + tl.multiple_of(cos_s_stride, 16)
            sin_b_s = zero64 + tl.multiple_of(sin_b_stride, 16)
            sin_s_s = zero64 + tl.multiple_of(sin_s_stride, 16)
        else:
            cos_b_s = zero64 + cos_b_stride
            cos_s_s = zero64 + cos_s_stride
            sin_b_s = zero64 + sin_b_stride
            sin_s_s = zero64 + sin_s_stride
        if OUT_STRIDES_ALIGNED:
            dq_bs = zero64 + tl.multiple_of(dq_b_stride, 16)
            dq_hs = zero64 + tl.multiple_of(dq_h_stride, 16)
            dq_ss = zero64 + tl.multiple_of(dq_s_stride, 16)
            dk_bs = zero64 + tl.multiple_of(dk_b_stride, 16)
            dk_hs = zero64 + tl.multiple_of(dk_h_stride, 16)
            dk_ss = zero64 + tl.multiple_of(dk_s_stride, 16)
            dv_bs = zero64 + tl.multiple_of(dv_b_stride, 16)
            dv_hs = zero64 + tl.multiple_of(dv_h_stride, 16)
            dv_ss = zero64 + tl.multiple_of(dv_s_stride, 16)
        else:
            dq_bs = zero64 + dq_b_stride
            dq_hs = zero64 + dq_h_stride
            dq_ss = zero64 + dq_s_stride
            dk_bs = zero64 + dk_b_stride
            dk_hs = zero64 + dk_h_stride
            dk_ss = zero64 + dk_s_stride
            dv_bs = zero64 + dv_b_stride
            dv_hs = zero64 + dv_h_stride
            dv_ss = zero64 + dv_s_stride
        offs = tl.arange(0, BLOCK_HALF_D)
        d_mask = offs < half_d
        inv_d = 1.0 / head_dim
        t_lane = tl.arange(0, BLOCK_T)
        n_t_blocks = (n_tokens + BLOCK_T - 1) // BLOCK_T
        # Balanced contiguous partition of token blocks across num_ctas_t for sequential L2/DRAM prefetcher locality.
        base_blocks = n_t_blocks // num_ctas_t
        rem_blocks = n_t_blocks % num_ctas_t
        tb_start = cta_t * base_blocks + tl.minimum(cta_t, rem_blocks)
        tb_end = tb_start + base_blocks + tl.where(cta_t < rem_blocks, 1, 0)
        UNMASKED: tl.constexpr = EXACT_T and EXACT_HALF_D

        has_dq_out = (flags & 1) != 0
        has_dk_out = (flags & 2) != 0
        has_dv_out = (flags & 4) != 0
        write_dq = (flags & 8) != 0
        write_dk = (flags & 16) != 0
        write_dv = (flags & 32) != 0
        write_dwq = (flags & 64) != 0
        write_dwk = (flags & 128) != 0

        if pid_h < hq64:
            h = pid_h
            if EXACT_HALF_D:
                w1 = tl.load(wq_ptr + offs).to(tl.float32)
                w2 = tl.load(wq_ptr + half_d64 + offs).to(tl.float32)
            else:
                w1 = tl.load(wq_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)
                w2 = tl.load(wq_ptr + half_d64 + offs, mask=d_mask, other=0.0).to(tl.float32)
            acc_dw1_2d = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
            acc_dw2_2d = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
            for tb in range(tb_start, tb_end):
                t_offs = (zero64 + tb) * BLOCK_T + t_lane
                if not UNMASKED:
                    t_mask = t_offs < n_tokens
                    if EXACT_HALF_D:  # noqa: SIM108 - Triton constexpr branch pruning
                        mask_2d = t_mask[:, None]
                    else:
                        mask_2d = t_mask[:, None] & d_mask[None, :]
                in_base = (t_offs * hq64 + h) * d64
                if ALL_ACTIVE or has_dq_out:
                    if BATCH_ONE:
                        out_base = h * dq_hs + t_offs * dq_ss
                        cos_base = t_offs * cos_s_s
                        sin_base = t_offs * sin_s_s
                    else:
                        b = t_offs // seq64
                        s = t_offs % seq64
                        out_base = b * dq_bs + h * dq_hs + s * dq_ss
                        cos_base = b * cos_b_s + s * cos_s_s
                        sin_base = b * sin_b_s + s * sin_s_s
                    if UNMASKED:
                        dy1 = tl.load(
                            dq_out_ptr + out_base[:, None] + offs[None, :], eviction_policy="evict_first"
                        ).to(tl.float32)
                        dy2 = tl.load(
                            dq_out_ptr + out_base[:, None] + half_d64 + offs[None, :], eviction_policy="evict_first"
                        ).to(tl.float32)
                        c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :]).to(tl.float32)
                        dn1 = dy1 * c1
                        s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :]).to(tl.float32)
                        dn2 = -dy1 * s1
                        s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                        dn1 = dn1 + dy2 * s2
                        c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                        dn2 = dn2 + dy2 * c2
                        x1 = tl.load(q_in_ptr + in_base[:, None] + offs[None, :], eviction_policy="evict_first").to(
                            tl.float32
                        )
                        x2 = tl.load(
                            q_in_ptr + in_base[:, None] + half_d64 + offs[None, :], eviction_policy="evict_first"
                        ).to(tl.float32)
                        r = tl.load(rstd_q_ptr + (t_offs * hq64 + h)).to(tl.float32)
                    else:
                        dy1 = tl.load(
                            dq_out_ptr + out_base[:, None] + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        dy2 = tl.load(
                            dq_out_ptr + out_base[:, None] + half_d64 + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                            tl.float32
                        )
                        dn1 = dy1 * c1
                        s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                            tl.float32
                        )
                        dn2 = -dy1 * s1
                        s2 = tl.load(
                            sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                        ).to(tl.float32)
                        dn1 = dn1 + dy2 * s2
                        c2 = tl.load(
                            cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                        ).to(tl.float32)
                        dn2 = dn2 + dy2 * c2
                        x1 = tl.load(
                            q_in_ptr + in_base[:, None] + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        x2 = tl.load(
                            q_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        r = tl.load(rstd_q_ptr + (t_offs * hq64 + h), mask=t_mask, other=0.0).to(tl.float32)
                    u1 = x1 * r[:, None]
                    u2 = x2 * r[:, None]
                    if ALL_ACTIVE or write_dwq:
                        acc_dw1_2d = acc_dw1_2d + dn1 * u1
                        acc_dw2_2d = acc_dw2_2d + dn2 * u2
                    if ALL_ACTIVE or write_dq:
                        gu1 = dn1 * w1[None, :]
                        gu2 = dn2 * w2[None, :]
                        dot = tl.sum(gu1 * u1 + gu2 * u2, axis=1) * inv_d
                        dx1 = r[:, None] * (gu1 - u1 * dot[:, None])
                        dx2 = r[:, None] * (gu2 - u2 * dot[:, None])
                        if UNMASKED:
                            tl.store(
                                dq_in_ptr + in_base[:, None] + offs[None, :],
                                dx1.to(dq_in_ptr.dtype.element_ty),
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                dx2.to(dq_in_ptr.dtype.element_ty),
                                eviction_policy="evict_first",
                            )
                        else:
                            tl.store(
                                dq_in_ptr + in_base[:, None] + offs[None, :],
                                dx1.to(dq_in_ptr.dtype.element_ty),
                                mask=mask_2d,
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                dx2.to(dq_in_ptr.dtype.element_ty),
                                mask=mask_2d,
                                eviction_policy="evict_first",
                            )
                elif write_dq:
                    zeros = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=dq_in_ptr.dtype.element_ty)
                    if UNMASKED:
                        tl.store(dq_in_ptr + in_base[:, None] + offs[None, :], zeros, eviction_policy="evict_first")
                        tl.store(
                            dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                            zeros,
                            eviction_policy="evict_first",
                        )
                    else:
                        tl.store(
                            dq_in_ptr + in_base[:, None] + offs[None, :],
                            zeros,
                            mask=mask_2d,
                            eviction_policy="evict_first",
                        )
                        tl.store(
                            dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                            zeros,
                            mask=mask_2d,
                            eviction_policy="evict_first",
                        )
            if ALL_ACTIVE or write_dwq:
                acc_dw1 = tl.sum(acc_dw1_2d, axis=0)
                acc_dw2 = tl.sum(acc_dw2_2d, axis=0)
                p_base = (cta_t64 * hq64 + h) * d64
                if EXACT_HALF_D:
                    tl.store(pdwq_ptr + p_base + offs, acc_dw1)
                    tl.store(pdwq_ptr + p_base + half_d64 + offs, acc_dw2)
                else:
                    tl.store(pdwq_ptr + p_base + offs, acc_dw1, mask=d_mask)
                    tl.store(pdwq_ptr + p_base + half_d64 + offs, acc_dw2, mask=d_mask)
        elif HAS_KV:
            if pid_h < hq64 + hkv64:
                h = pid_h - hq64
                if EXACT_HALF_D:
                    w1 = tl.load(wk_ptr + offs).to(tl.float32)
                    w2 = tl.load(wk_ptr + half_d64 + offs).to(tl.float32)
                else:
                    w1 = tl.load(wk_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)
                    w2 = tl.load(wk_ptr + half_d64 + offs, mask=d_mask, other=0.0).to(tl.float32)
                acc_dw1_2d = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
                acc_dw2_2d = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
                for tb in range(tb_start, tb_end):
                    t_offs = (zero64 + tb) * BLOCK_T + t_lane
                    if not UNMASKED:
                        t_mask = t_offs < n_tokens
                        if EXACT_HALF_D:  # noqa: SIM108 - Triton constexpr branch pruning
                            mask_2d = t_mask[:, None]
                        else:
                            mask_2d = t_mask[:, None] & d_mask[None, :]
                    if not BATCH_ONE:
                        b = t_offs // seq64
                        s = t_offs % seq64
                    in_base = (t_offs * hkv64 + h) * d64

                    # Live-range splitting: run dk_out + cos/sin RoPE backward FIRST so dy1, dy2, c1, s1, s2, c2 die
                    # BEFORE loading x1, x2 -> u1, u2 (eliminates D=512 K=V register spills on Hopper).
                    if ALL_ACTIVE:
                        if BATCH_ONE:
                            k_out_base = h * dk_hs + t_offs * dk_ss
                            cos_base = t_offs * cos_s_s
                            sin_base = t_offs * sin_s_s
                        else:
                            k_out_base = b * dk_bs + h * dk_hs + s * dk_ss
                            cos_base = b * cos_b_s + s * cos_s_s
                            sin_base = b * sin_b_s + s * sin_s_s
                        if UNMASKED:
                            dy1 = tl.load(
                                dk_out_ptr + k_out_base[:, None] + offs[None, :], eviction_policy="evict_first"
                            ).to(tl.float32)
                            dy2 = tl.load(
                                dk_out_ptr + k_out_base[:, None] + half_d64 + offs[None, :],
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :]).to(tl.float32)
                            dn1 = dy1 * c1
                            s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :]).to(tl.float32)
                            dn2 = -dy1 * s1
                            s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                            dn1 = dn1 + dy2 * s2
                            c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                            dn2 = dn2 + dy2 * c2
                        else:
                            dy1 = tl.load(
                                dk_out_ptr + k_out_base[:, None] + offs[None, :],
                                mask=mask_2d,
                                other=0.0,
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            dy2 = tl.load(
                                dk_out_ptr + k_out_base[:, None] + half_d64 + offs[None, :],
                                mask=mask_2d,
                                other=0.0,
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                                tl.float32
                            )
                            dn1 = dy1 * c1
                            s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                                tl.float32
                            )
                            dn2 = -dy1 * s1
                            s2 = tl.load(
                                sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                            ).to(tl.float32)
                            dn1 = dn1 + dy2 * s2
                            c2 = tl.load(
                                cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                            ).to(tl.float32)
                            dn2 = dn2 + dy2 * c2
                    else:
                        dn1 = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
                        dn2 = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=tl.float32)
                        if has_dk_out:
                            if BATCH_ONE:
                                k_out_base = h * dk_hs + t_offs * dk_ss
                                cos_base = t_offs * cos_s_s
                                sin_base = t_offs * sin_s_s
                            else:
                                k_out_base = b * dk_bs + h * dk_hs + s * dk_ss
                                cos_base = b * cos_b_s + s * cos_s_s
                                sin_base = b * sin_b_s + s * sin_s_s
                            if UNMASKED:
                                dy1 = tl.load(
                                    dk_out_ptr + k_out_base[:, None] + offs[None, :], eviction_policy="evict_first"
                                ).to(tl.float32)
                                dy2 = tl.load(
                                    dk_out_ptr + k_out_base[:, None] + half_d64 + offs[None, :],
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :]).to(tl.float32)
                                dn1 = dy1 * c1
                                s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :]).to(tl.float32)
                                dn2 = -dy1 * s1
                                s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                                dn1 = dn1 + dy2 * s2
                                c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :]).to(tl.float32)
                                dn2 = dn2 + dy2 * c2
                            else:
                                dy1 = tl.load(
                                    dk_out_ptr + k_out_base[:, None] + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                dy2 = tl.load(
                                    dk_out_ptr + k_out_base[:, None] + half_d64 + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                                    tl.float32
                                )
                                dn1 = dy1 * c1
                                s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0).to(
                                    tl.float32
                                )
                                dn2 = -dy1 * s1
                                s2 = tl.load(
                                    sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                                ).to(tl.float32)
                                dn1 = dn1 + dy2 * s2
                                c2 = tl.load(
                                    cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0
                                ).to(tl.float32)
                                dn2 = dn2 + dy2 * c2

                    if UNMASKED:
                        x1 = tl.load(k_in_ptr + in_base[:, None] + offs[None, :], eviction_policy="evict_first").to(
                            tl.float32
                        )
                        x2 = tl.load(
                            k_in_ptr + in_base[:, None] + half_d64 + offs[None, :], eviction_policy="evict_first"
                        ).to(tl.float32)
                        r = tl.load(rstd_k_ptr + (t_offs * hkv64 + h)).to(tl.float32)
                    else:
                        x1 = tl.load(
                            k_in_ptr + in_base[:, None] + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        x2 = tl.load(
                            k_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                            mask=mask_2d,
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        r = tl.load(rstd_k_ptr + (t_offs * hkv64 + h), mask=t_mask, other=0.0).to(tl.float32)
                    u1 = x1 * r[:, None]
                    u2 = x2 * r[:, None]

                    if ALL_ACTIVE or (has_dk_out and write_dwk):
                        acc_dw1_2d = acc_dw1_2d + dn1 * u1
                        acc_dw2_2d = acc_dw2_2d + dn2 * u2

                    if ALL_ACTIVE or write_dk:
                        gu1 = dn1 * w1[None, :]
                        gu2 = dn2 * w2[None, :]
                        if K_EQ_V:  # noqa: SIM102 - Triton constexpr branch pruning
                            if ALL_ACTIVE or has_dv_out:
                                if BATCH_ONE:  # noqa: SIM108 - Triton constexpr branch pruning
                                    v_out_base = h * dv_hs + t_offs * dv_ss
                                else:
                                    v_out_base = b * dv_bs + h * dv_hs + s * dv_ss
                                if UNMASKED:
                                    dv1 = tl.load(
                                        dv_out_ptr + v_out_base[:, None] + offs[None, :],
                                        eviction_policy="evict_first",
                                    ).to(tl.float32)
                                    dv2 = tl.load(
                                        dv_out_ptr + v_out_base[:, None] + half_d64 + offs[None, :],
                                        eviction_policy="evict_first",
                                    ).to(tl.float32)
                                else:
                                    dv1 = tl.load(
                                        dv_out_ptr + v_out_base[:, None] + offs[None, :],
                                        mask=mask_2d,
                                        other=0.0,
                                        eviction_policy="evict_first",
                                    ).to(tl.float32)
                                    dv2 = tl.load(
                                        dv_out_ptr + v_out_base[:, None] + half_d64 + offs[None, :],
                                        mask=mask_2d,
                                        other=0.0,
                                        eviction_policy="evict_first",
                                    ).to(tl.float32)
                                gu1 = gu1 + dv1
                                gu2 = gu2 + dv2
                        dot = tl.sum(gu1 * u1 + gu2 * u2, axis=1) * inv_d
                        dx1 = r[:, None] * (gu1 - u1 * dot[:, None])
                        dx2 = r[:, None] * (gu2 - u2 * dot[:, None])
                        if UNMASKED:
                            tl.store(
                                dk_in_ptr + in_base[:, None] + offs[None, :],
                                dx1.to(dk_in_ptr.dtype.element_ty),
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dk_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                dx2.to(dk_in_ptr.dtype.element_ty),
                                eviction_policy="evict_first",
                            )
                        else:
                            tl.store(
                                dk_in_ptr + in_base[:, None] + offs[None, :],
                                dx1.to(dk_in_ptr.dtype.element_ty),
                                mask=mask_2d,
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dk_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                dx2.to(dk_in_ptr.dtype.element_ty),
                                mask=mask_2d,
                                eviction_policy="evict_first",
                            )
                if ALL_ACTIVE or write_dwk:
                    acc_dw1 = tl.sum(acc_dw1_2d, axis=0)
                    acc_dw2 = tl.sum(acc_dw2_2d, axis=0)
                    p_base = (cta_t64 * hkv64 + h) * d64
                    if EXACT_HALF_D:
                        tl.store(pdwk_ptr + p_base + offs, acc_dw1)
                        tl.store(pdwk_ptr + p_base + half_d64 + offs, acc_dw2)
                    else:
                        tl.store(pdwk_ptr + p_base + offs, acc_dw1, mask=d_mask)
                        tl.store(pdwk_ptr + p_base + half_d64 + offs, acc_dw2, mask=d_mask)
            elif not K_EQ_V:
                h = pid_h - hq64 - hkv64
                for tb in range(tb_start, tb_end):
                    t_offs = (zero64 + tb) * BLOCK_T + t_lane
                    if not UNMASKED:
                        t_mask = t_offs < n_tokens
                        if EXACT_HALF_D:  # noqa: SIM108 - Triton constexpr branch pruning
                            mask_2d = t_mask[:, None]
                        else:
                            mask_2d = t_mask[:, None] & d_mask[None, :]
                    in_base = (t_offs * hkv64 + h) * d64
                    if ALL_ACTIVE or write_dv:
                        if ALL_ACTIVE or has_dv_out:
                            if BATCH_ONE:
                                v_out_base = h * dv_hs + t_offs * dv_ss
                            else:
                                b = t_offs // seq64
                                s = t_offs % seq64
                                v_out_base = b * dv_bs + h * dv_hs + s * dv_ss
                            if UNMASKED:
                                dv1 = tl.load(
                                    dv_out_ptr + v_out_base[:, None] + offs[None, :], eviction_policy="evict_first"
                                ).to(tl.float32)
                                dv2 = tl.load(
                                    dv_out_ptr + v_out_base[:, None] + half_d64 + offs[None, :],
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                x1 = tl.load(
                                    v_in_ptr + in_base[:, None] + offs[None, :], eviction_policy="evict_first"
                                ).to(tl.float32)
                                x2 = tl.load(
                                    v_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                r = tl.load(rstd_v_ptr + (t_offs * hkv64 + h)).to(tl.float32)
                            else:
                                dv1 = tl.load(
                                    dv_out_ptr + v_out_base[:, None] + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                dv2 = tl.load(
                                    dv_out_ptr + v_out_base[:, None] + half_d64 + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                x1 = tl.load(
                                    v_in_ptr + in_base[:, None] + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                x2 = tl.load(
                                    v_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    mask=mask_2d,
                                    other=0.0,
                                    eviction_policy="evict_first",
                                ).to(tl.float32)
                                r = tl.load(rstd_v_ptr + (t_offs * hkv64 + h), mask=t_mask, other=0.0).to(tl.float32)
                            u1 = x1 * r[:, None]
                            u2 = x2 * r[:, None]
                            dot = tl.sum(dv1 * u1 + dv2 * u2, axis=1) * inv_d
                            dx1 = r[:, None] * (dv1 - u1 * dot[:, None])
                            dx2 = r[:, None] * (dv2 - u2 * dot[:, None])
                            if UNMASKED:
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + offs[None, :],
                                    dx1.to(dv_in_ptr.dtype.element_ty),
                                    eviction_policy="evict_first",
                                )
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    dx2.to(dv_in_ptr.dtype.element_ty),
                                    eviction_policy="evict_first",
                                )
                            else:
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + offs[None, :],
                                    dx1.to(dv_in_ptr.dtype.element_ty),
                                    mask=mask_2d,
                                    eviction_policy="evict_first",
                                )
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    dx2.to(dv_in_ptr.dtype.element_ty),
                                    mask=mask_2d,
                                    eviction_policy="evict_first",
                                )
                        else:
                            zeros = tl.zeros((BLOCK_T, BLOCK_HALF_D), dtype=dv_in_ptr.dtype.element_ty)
                            if UNMASKED:
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + offs[None, :], zeros, eviction_policy="evict_first"
                                )
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    zeros,
                                    eviction_policy="evict_first",
                                )
                            else:
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + offs[None, :],
                                    zeros,
                                    mask=mask_2d,
                                    eviction_policy="evict_first",
                                )
                                tl.store(
                                    dv_in_ptr + in_base[:, None] + half_d64 + offs[None, :],
                                    zeros,
                                    mask=mask_2d,
                                    eviction_policy="evict_first",
                                )

    @triton.jit(do_not_specialize=["n_rows"])
    def _router_softmax_scale_fwd_kernel(
        topk_logits_ptr,
        topk_idx_ptr,
        scale_ptr,
        w_norm_ptr,
        out_ptr,
        n_rows,
        top_k,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused top-k softmax normalization and per-expert scale multiplication over ``[N, K]``."""
        zero64 = tl.full((), 0, tl.int64)
        r_offs = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < top_k
        mask = r_mask[:, None] & k_mask[None, :]
        base = r_offs.to(tl.int64)[:, None] * (zero64 + top_k) + k_offs[None, :]

        logits = tl.load(topk_logits_ptr + base, mask=mask, other=-float("inf")).to(tl.float32)
        idx = tl.load(topk_idx_ptr + base, mask=mask, other=0).to(tl.int64)
        alpha = tl.load(scale_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        row_max = tl.max(logits, axis=1)
        safe_diff = tl.where(mask, logits - row_max[:, None], -float("inf"))
        probs = tl.where(mask, tl.exp2(safe_diff * 1.4426950408889634), 0.0)
        denom = tl.sum(probs, axis=1)
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        w = probs * inv_denom[:, None]
        out = w * alpha

        tl.store(w_norm_ptr + base, w, mask=mask)
        tl.store(out_ptr + base, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _router_softmax_scale_bwd_kernel(
        w_norm_ptr,
        topk_idx_ptr,
        scale_ptr,
        g_out_ptr,
        d_scores_ptr,
        pd_scale_ptr,
        n_rows,
        num_experts,
        top_k,
        num_ctas,
        WRITE_DSCORES: tl.constexpr,
        WRITE_DSCALE: tl.constexpr,
        E_ALIGNED: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Atomic-free deterministic router backward: writes coalesced ``d_scores [N, E]`` directly (exact Jacobian of
        ``topk(softmax(z)) / sum * scale[idx]`` is nonzero only on selected experts) and accumulates CTA-local
        ``d_per_expert_scale [C, E]`` in registers with zero bf16 CAS-loop contention."""
        zero64 = tl.full((), 0, tl.int64)
        cta_id = tl.program_id(0)
        cta64 = zero64 + cta_id
        if E_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            e_h = tl.multiple_of(num_experts, 16)
        else:
            e_h = num_experts
        e64 = zero64 + e_h
        k64 = zero64 + top_k
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < num_experts
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < top_k

        acc_dscale = tl.zeros((BLOCK_E,), dtype=tl.float32)

        for row in range(cta_id, n_rows, num_ctas):
            row64 = zero64 + row
            k_base = row64 * k64 + k_offs
            w = tl.load(w_norm_ptr + k_base, mask=k_mask, other=0.0).to(tl.float32)
            idx = tl.load(topk_idx_ptr + k_base, mask=k_mask, other=0).to(tl.int64)
            g = tl.load(g_out_ptr + k_base, mask=k_mask, other=0.0).to(tl.float32)

            match = (e_offs.to(tl.int64)[:, None] == idx[None, :]) & k_mask[None, :]
            if WRITE_DSCALE:
                gw = g * w
                acc_dscale = acc_dscale + tl.sum(tl.where(match, gw[None, :], 0.0), axis=1)
            if WRITE_DSCORES:
                alpha = tl.load(scale_ptr + idx, mask=k_mask, other=0.0).to(tl.float32)
                u = g * alpha
                dot = tl.sum(u * w, axis=0)
                dz = w * (u - dot)
                dz_row = tl.sum(tl.where(match, dz[None, :], 0.0), axis=1)
                tl.store(
                    d_scores_ptr + row64 * e64 + e_offs,
                    dz_row.to(d_scores_ptr.dtype.element_ty),
                    mask=e_mask,
                )

        if WRITE_DSCALE:
            tl.store(pd_scale_ptr + cta64 * e64 + e_offs, acc_dscale, mask=e_mask)

    @triton.jit
    def _reduce_plane_col_block(
        pdw_ptr,
        out_ptr,
        pid,
        num_rows,
        dim,
        n_col_blocks,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        g = zero64 + (pid // n_col_blocks)
        cb = pid % n_col_blocks
        cols = cb * BLOCK_D + tl.arange(0, BLOCK_D)
        c_mask = cols < dim
        dim64 = zero64 + dim
        rows64 = zero64 + num_rows
        plane_base = g * rows64 * dim64
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r_lane = tl.arange(0, BLOCK_R)
        for r0 in range(0, num_rows, BLOCK_R):
            r = r0 + r_lane
            r_mask = r < num_rows
            ptrs = pdw_ptr + plane_base + r.to(tl.int64)[:, None] * dim64 + cols[None, :]
            tile = tl.load(ptrs, mask=r_mask[:, None] & c_mask[None, :], other=0.0, eviction_policy="evict_first")
            acc = acc + tl.sum(tile, axis=0)
        tl.store(out_ptr + g * dim64 + cols, acc.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit(do_not_specialize=["num_rows", "dim", "n_groups", "n_col_blocks"])
    def _reduce_grouped_partials_kernel(
        pdw_ptr,
        out_ptr,
        pd_scalar_ptr,
        d_scalar_ptr,
        num_rows,
        dim,
        n_groups,
        n_col_blocks,
        HAS_SCALAR: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused fp32 partial-gradient sum + cast to weight dtype (and optional scalar reduction in the same launch).
        Eliminates separate ``aten::sum``, fp32 temp allocation, and ``aten::to`` cast dispatches."""
        pid = tl.program_id(0)
        total_vec = n_groups * n_col_blocks
        if HAS_SCALAR:
            if pid == total_vec:
                r_lane = tl.arange(0, BLOCK_R)
                acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
                for r0 in range(0, num_rows, BLOCK_R):
                    r = r0 + r_lane
                    vals = tl.load(pd_scalar_ptr + r, mask=r < num_rows, other=0.0, eviction_policy="evict_first")
                    acc_s = acc_s + vals
                tl.store(d_scalar_ptr, tl.sum(acc_s, axis=0).to(d_scalar_ptr.dtype.element_ty))
            else:
                _reduce_plane_col_block(pdw_ptr, out_ptr, pid, num_rows, dim, n_col_blocks, BLOCK_R, BLOCK_D)
        else:
            _reduce_plane_col_block(pdw_ptr, out_ptr, pid, num_rows, dim, n_col_blocks, BLOCK_R, BLOCK_D)

    @triton.jit(do_not_specialize=["rows_q", "rows_k", "dim", "n_col_blocks"])
    def _reduce_qk_partials_kernel(
        pdwq_ptr,
        pdwk_ptr,
        dwq_ptr,
        dwk_ptr,
        rows_q,
        rows_k,
        dim,
        n_col_blocks,
        HAS_Q: tl.constexpr,
        HAS_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-launch fp32 partial-sum + weight-dtype cast for BOTH ``dwq`` and ``dwk``."""
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        dim64 = zero64 + dim
        r_lane = tl.arange(0, BLOCK_R)
        if HAS_Q and HAS_K:
            if pid < n_col_blocks:
                cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
                c_mask = cols < dim
                acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for r0 in range(0, rows_q, BLOCK_R):
                    r = r0 + r_lane
                    r_mask = r < rows_q
                    tile = tl.load(
                        pdwq_ptr + r.to(tl.int64)[:, None] * dim64 + cols[None, :],
                        mask=r_mask[:, None] & c_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    acc = acc + tl.sum(tile, axis=0)
                tl.store(dwq_ptr + cols, acc.to(dwq_ptr.dtype.element_ty), mask=c_mask)
            else:
                cols = (pid - n_col_blocks) * BLOCK_D + tl.arange(0, BLOCK_D)
                c_mask = cols < dim
                acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for r0 in range(0, rows_k, BLOCK_R):
                    r = r0 + r_lane
                    r_mask = r < rows_k
                    tile = tl.load(
                        pdwk_ptr + r.to(tl.int64)[:, None] * dim64 + cols[None, :],
                        mask=r_mask[:, None] & c_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    acc = acc + tl.sum(tile, axis=0)
                tl.store(dwk_ptr + cols, acc.to(dwk_ptr.dtype.element_ty), mask=c_mask)
        elif HAS_Q:
            cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
            c_mask = cols < dim
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for r0 in range(0, rows_q, BLOCK_R):
                r = r0 + r_lane
                r_mask = r < rows_q
                tile = tl.load(
                    pdwq_ptr + r.to(tl.int64)[:, None] * dim64 + cols[None, :],
                    mask=r_mask[:, None] & c_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = acc + tl.sum(tile, axis=0)
            tl.store(dwq_ptr + cols, acc.to(dwq_ptr.dtype.element_ty), mask=c_mask)
        elif HAS_K:
            cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
            c_mask = cols < dim
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for r0 in range(0, rows_k, BLOCK_R):
                r = r0 + r_lane
                r_mask = r < rows_k
                tile = tl.load(
                    pdwk_ptr + r.to(tl.int64)[:, None] * dim64 + cols[None, :],
                    mask=r_mask[:, None] & c_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = acc + tl.sum(tile, axis=0)
            tl.store(dwk_ptr + cols, acc.to(dwk_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "h_q",
            "h_kv",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
        ]
    )
    def _qk_rope_only_fwd_kernel(
        q_in_ptr,
        k_in_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        n_tokens,
        seq_len,
        h_q,
        h_kv,
        head_dim,
        cos_b_stride,
        cos_s_stride,
        sin_b_stride,
        sin_s_stride,
        BSHD_OUTPUT: tl.constexpr,
        IS_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        """Pure elementwise 0-ULP Q+K RoPE + layout kernel (no RMSNorm reduction, no FMA contraction in BF16)."""
        zero64 = tl.full((), 0, tl.int64)
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < n_tokens
        t64 = zero64 + t_idx
        seq64 = zero64 + seq_len
        b = t64 // seq64
        s = t64 - b * seq64
        half_d = head_dim // 2
        half_d64 = zero64 + half_d
        d64 = zero64 + head_dim
        offs = tl.max_contiguous(tl.arange(0, BLOCK_HALF_D), BLOCK_HALF_D)
        d_mask = offs < half_d
        mask_2d = t_mask[:, None] & d_mask[None, :]

        cos_b_s = zero64 + cos_b_stride
        cos_s_s = zero64 + cos_s_stride
        sin_b_s = zero64 + sin_b_stride
        sin_s_s = zero64 + sin_s_stride
        cos_base = b * cos_b_s + s * cos_s_s
        sin_base = b * sin_b_s + s * sin_s_s
        c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
        c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
        s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
        s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)

        hq64 = zero64 + h_q
        if pid_h < hq64:
            h = zero64 + pid_h
            in_base = (t64 * hq64 + h) * d64
            if BSHD_OUTPUT:  # noqa: SIM108 - Triton constexpr branch pruning
                out_base = in_base
            else:
                out_base = ((b * hq64 + h) * seq64 + s) * d64
            x1 = tl.load(q_in_ptr + in_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
            x2 = tl.load(q_in_ptr + in_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
            if IS_BF16:
                p1a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x1, c1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p1b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [-x2, s1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                y1 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p1a, p1b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x2, c2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x1, s2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                y2 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p2a, p2b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                tl.store(q_out_ptr + out_base[:, None] + offs[None, :], y1, mask=mask_2d)
                tl.store(q_out_ptr + out_base[:, None] + half_d64 + offs[None, :], y2, mask=mask_2d)
            else:
                q_out_ty = q_out_ptr.dtype.element_ty
                y1 = x1.to(tl.float32) * c1.to(tl.float32) + (-x2.to(tl.float32)) * s1.to(tl.float32)
                y2 = x2.to(tl.float32) * c2.to(tl.float32) + x1.to(tl.float32) * s2.to(tl.float32)
                tl.store(q_out_ptr + out_base[:, None] + offs[None, :], y1.to(q_out_ty), mask=mask_2d)
                tl.store(q_out_ptr + out_base[:, None] + half_d64 + offs[None, :], y2.to(q_out_ty), mask=mask_2d)
        else:
            hkv64 = zero64 + h_kv
            h = (zero64 + pid_h) - hq64
            in_base = (t64 * hkv64 + h) * d64
            if BSHD_OUTPUT:  # noqa: SIM108 - Triton constexpr branch pruning
                out_base = in_base
            else:
                out_base = ((b * hkv64 + h) * seq64 + s) * d64
            x1 = tl.load(k_in_ptr + in_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
            x2 = tl.load(k_in_ptr + in_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
            if IS_BF16:
                p1a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x1, c1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p1b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [-x2, s1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                y1 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p1a, p1b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x2, c2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [x1, s2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                y2 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p2a, p2b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                tl.store(k_out_ptr + out_base[:, None] + offs[None, :], y1, mask=mask_2d)
                tl.store(k_out_ptr + out_base[:, None] + half_d64 + offs[None, :], y2, mask=mask_2d)
            else:
                k_out_ty = k_out_ptr.dtype.element_ty
                y1 = x1.to(tl.float32) * c1.to(tl.float32) + (-x2.to(tl.float32)) * s1.to(tl.float32)
                y2 = x2.to(tl.float32) * c2.to(tl.float32) + x1.to(tl.float32) * s2.to(tl.float32)
                tl.store(k_out_ptr + out_base[:, None] + offs[None, :], y1.to(k_out_ty), mask=mask_2d)
                tl.store(k_out_ptr + out_base[:, None] + half_d64 + offs[None, :], y2.to(k_out_ty), mask=mask_2d)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "h_q",
            "h_kv",
            "cos_b_stride",
            "cos_s_stride",
            "sin_b_stride",
            "sin_s_stride",
            "dq_b_stride",
            "dq_h_stride",
            "dq_s_stride",
            "dk_b_stride",
            "dk_h_stride",
            "dk_s_stride",
        ]
    )
    def _qk_rope_only_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        cos_ptr,
        sin_ptr,
        dq_in_ptr,
        dk_in_ptr,
        n_tokens,
        seq_len,
        h_q,
        h_kv,
        head_dim,
        cos_b_stride,
        cos_s_stride,
        sin_b_stride,
        sin_s_stride,
        dq_b_stride,
        dq_h_stride,
        dq_s_stride,
        dk_b_stride,
        dk_h_stride,
        dk_s_stride,
        IS_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        """Pure elementwise 0-ULP Q+K RoPE backward handling arbitrary BHSD/BSHD grad strides."""
        zero64 = tl.full((), 0, tl.int64)
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < n_tokens
        t64 = zero64 + t_idx
        seq64 = zero64 + seq_len
        b = t64 // seq64
        s = t64 - b * seq64
        half_d = head_dim // 2
        half_d64 = zero64 + half_d
        d64 = zero64 + head_dim
        offs = tl.max_contiguous(tl.arange(0, BLOCK_HALF_D), BLOCK_HALF_D)
        d_mask = offs < half_d
        mask_2d = t_mask[:, None] & d_mask[None, :]

        cos_base = b * (zero64 + cos_b_stride) + s * (zero64 + cos_s_stride)
        sin_base = b * (zero64 + sin_b_stride) + s * (zero64 + sin_s_stride)
        c1 = tl.load(cos_ptr + cos_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
        c2 = tl.load(cos_ptr + cos_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
        s1 = tl.load(sin_ptr + sin_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
        s2 = tl.load(sin_ptr + sin_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)

        hq64 = zero64 + h_q
        if pid_h < hq64:
            h = zero64 + pid_h
            g_base = b * (zero64 + dq_b_stride) + h * (zero64 + dq_h_stride) + s * (zero64 + dq_s_stride)
            in_base = (t64 * hq64 + h) * d64
            dy1 = tl.load(dq_out_ptr + g_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
            dy2 = tl.load(dq_out_ptr + g_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
            if IS_BF16:
                p1a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy1, c1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p1b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy2, s2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                dx1 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p1a, p1b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy2, c2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [-dy1, s1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                dx2 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p2a, p2b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                tl.store(dq_in_ptr + in_base[:, None] + offs[None, :], dx1, mask=mask_2d)
                tl.store(dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :], dx2, mask=mask_2d)
            else:
                dq_out_ty = dq_in_ptr.dtype.element_ty
                dx1 = dy1.to(tl.float32) * c1.to(tl.float32) + dy2.to(tl.float32) * s2.to(tl.float32)
                dx2 = dy2.to(tl.float32) * c2.to(tl.float32) + (-dy1.to(tl.float32)) * s1.to(tl.float32)
                tl.store(dq_in_ptr + in_base[:, None] + offs[None, :], dx1.to(dq_out_ty), mask=mask_2d)
                tl.store(dq_in_ptr + in_base[:, None] + half_d64 + offs[None, :], dx2.to(dq_out_ty), mask=mask_2d)
        else:
            hkv64 = zero64 + h_kv
            h = (zero64 + pid_h) - hq64
            g_base = b * (zero64 + dk_b_stride) + h * (zero64 + dk_h_stride) + s * (zero64 + dk_s_stride)
            in_base = (t64 * hkv64 + h) * d64
            dy1 = tl.load(dk_out_ptr + g_base[:, None] + offs[None, :], mask=mask_2d, other=0.0)
            dy2 = tl.load(dk_out_ptr + g_base[:, None] + half_d64 + offs[None, :], mask=mask_2d, other=0.0)
            if IS_BF16:
                p1a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy1, c1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p1b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy2, s2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                dx1 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p1a, p1b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2a = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [dy2, c2], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                p2b = tl.inline_asm_elementwise(
                    "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [-dy1, s1], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                dx2 = tl.inline_asm_elementwise(
                    "add.rn.bf16 $0, $1, $2;", "=h,h,h", [p2a, p2b], dtype=tl.bfloat16, is_pure=True, pack=1
                )
                tl.store(dk_in_ptr + in_base[:, None] + offs[None, :], dx1, mask=mask_2d)
                tl.store(dk_in_ptr + in_base[:, None] + half_d64 + offs[None, :], dx2, mask=mask_2d)
            else:
                dk_out_ty = dk_in_ptr.dtype.element_ty
                dx1 = dy1.to(tl.float32) * c1.to(tl.float32) + dy2.to(tl.float32) * s2.to(tl.float32)
                dx2 = dy2.to(tl.float32) * c2.to(tl.float32) + (-dy1.to(tl.float32)) * s1.to(tl.float32)
                tl.store(dk_in_ptr + in_base[:, None] + offs[None, :], dx1.to(dk_out_ty), mask=mask_2d)
                tl.store(dk_in_ptr + in_base[:, None] + half_d64 + offs[None, :], dx2.to(dk_out_ty), mask=mask_2d)

    @triton.jit(do_not_specialize=["n_elements"])
    def _res_add_scale_fwd_kernel(res_ptr, h_ptr, scalar_ptr, out_ptr, n_elements, BLOCK_N: tl.constexpr):
        """Pure elementwise 0-ULP residual add + layer_scalar multiply."""
        zero64 = tl.full((), 0, tl.int64)
        offs = (zero64 + tl.program_id(0)) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < (zero64 + n_elements)
        out_ty = out_ptr.dtype.element_ty
        res = tl.load(res_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h = tl.load(h_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        scalar = tl.load(scalar_ptr).to(tl.float32)
        pre = (res + h).to(out_ty)
        out = (pre.to(tl.float32) * scalar).to(out_ty)
        tl.store(out_ptr + offs, out, mask=mask, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["n_elements"])
    def _res_add_scale_bwd_kernel(g_out_ptr, scalar_ptr, d_out_ptr, n_elements, BLOCK_N: tl.constexpr):
        """Pure elementwise 0-ULP backward for residual add + non-trainable layer_scalar."""
        zero64 = tl.full((), 0, tl.int64)
        offs = (zero64 + tl.program_id(0)) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < (zero64 + n_elements)
        out_ty = d_out_ptr.dtype.element_ty
        g = tl.load(g_out_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        scalar = tl.load(scalar_ptr).to(tl.float32)
        tl.store(d_out_ptr + offs, (g * scalar).to(out_ty), mask=mask, eviction_policy="evict_first")


def _reduce_grouped_partials(
    pdw_all: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    pd_scalar: torch.Tensor | None = None,
    scalar_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sum ``pdw_all [G, R, D]`` fp32 partials along dim 1 directly into ``[G, D]`` ``out_dtype`` (plus optional
    ``pd_scalar [R]`` -> ``[1]`` ``scalar_dtype``) in one Triton launch."""
    n_groups, num_rows, dim = pdw_all.shape
    has_scalar = pd_scalar is not None and scalar_dtype is not None
    if triton is not None and pdw_all.is_cuda:
        out = torch.empty((n_groups, dim), dtype=out_dtype, device=pdw_all.device)
        d_scalar = torch.empty((1,), dtype=scalar_dtype, device=pdw_all.device) if has_scalar else None
        block_d = 128 if dim <= 128 else 256
        n_col_blocks = triton.cdiv(dim, block_d)
        grid = (n_groups * n_col_blocks + (1 if has_scalar else 0),)
        _reduce_grouped_partials_kernel[grid](
            pdw_all,
            out,
            pd_scalar if has_scalar else pdw_all,
            d_scalar if d_scalar is not None else out,
            num_rows,
            dim,
            n_groups,
            n_col_blocks,
            HAS_SCALAR=has_scalar,
            BLOCK_R=64,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out, d_scalar
    out = pdw_all.sum(dim=1).to(out_dtype)
    d_scalar = pd_scalar.sum().to(scalar_dtype).reshape(1) if has_scalar else None
    return out, d_scalar


def _reduce_qk_partials(
    pdwq: torch.Tensor | None,
    pdwk: torch.Tensor | None,
    wq_dtype: torch.dtype,
    wk_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Sum ``pdwq [Rq, D]`` and/or ``pdwk [Rk, D]`` directly into weight dtypes in one Triton launch."""
    has_q = pdwq is not None
    has_k = pdwk is not None
    if not (has_q or has_k):
        return None, None
    ref = pdwq if has_q else pdwk
    assert ref is not None
    if triton is not None and ref.is_cuda:
        dim = ref.shape[1]
        dwq = torch.empty((dim,), dtype=wq_dtype, device=ref.device) if has_q else None
        dwk = torch.empty((dim,), dtype=wk_dtype, device=ref.device) if has_k else None
        block_d = 128 if dim <= 256 else 256
        n_col_blocks = triton.cdiv(dim, block_d)
        grid = (n_col_blocks * (int(has_q) + int(has_k)),)
        _reduce_qk_partials_kernel[grid](
            pdwq if has_q else ref,
            pdwk if has_k else ref,
            dwq if dwq is not None else ref,
            dwk if dwk is not None else ref,
            pdwq.shape[0] if has_q else 0,
            pdwk.shape[0] if has_k else 0,
            dim,
            n_col_blocks,
            HAS_Q=has_q,
            HAS_K=has_k,
            BLOCK_R=64,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dwq, dwk
    dwq = None if pdwq is None else pdwq.sum(dim=0).to(wq_dtype)
    dwk = None if pdwk is None else pdwk.sum(dim=0).to(wk_dtype)
    return dwq, dwk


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
        res_2d = (residual if residual.is_contiguous() else residual.contiguous()).view(-1, dim)
        attn_2d = (attn_out if attn_out.is_contiguous() else attn_out.contiguous()).view(-1, dim)
        n_rows = res_2d.shape[0]
        w_post_c = w_post_attn if w_post_attn.is_contiguous() else w_post_attn.contiguous()
        w_ffn1_c = w_ffn1 if w_ffn1.is_contiguous() else w_ffn1.contiguous()
        w_ffn2_c = w_ffn2 if w_ffn2.is_contiguous() else w_ffn2.contiguous()
        w_router_c = w_router if w_router.is_contiguous() else w_router.contiguous()

        res_mid_2d = torch.empty_like(res_2d)
        ffn1_2d = torch.empty_like(res_2d)
        ffn2_2d = torch.empty_like(res_2d)
        router_2d = torch.empty_like(res_2d)

        save_rstd = any(ctx.needs_input_grad[:6])
        empty_f32 = _empty_f32(res_2d.device)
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
                SAVE_RSTD=save_rstd,
                DIM_ALIGNED=(dim % 16 == 0),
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

        num_ctas = min(n_rows, _bwd_num_ctas(res_mid_2d.device))
        block_d = _next_pow2(dim)
        dim_aligned = dim % 16 == 0
        w_dtypes = ctx.w_dtypes
        all_active = (
            g_res_mid is not None
            and g_ffn1 is not None
            and g_ffn2 is not None
            and g_router is not None
            and needs_res
            and needs_attn
            and needs_wp
            and needs_wf1
            and needs_wf2
            and needs_wr
            and w_dtypes[0] == w_dtypes[1] == w_dtypes[2] == w_dtypes[3]
        )
        if all_active:
            g_res_mid_c = (g_res_mid if g_res_mid.is_contiguous() else g_res_mid.contiguous()).view(n_rows, dim)
            g_ffn1_c = (g_ffn1 if g_ffn1.is_contiguous() else g_ffn1.contiguous()).view(n_rows, dim)
            g_ffn2_c = (g_ffn2 if g_ffn2.is_contiguous() else g_ffn2.contiguous()).view(n_rows, dim)
            g_router_c = (g_router if g_router.is_contiguous() else g_router.contiguous()).view(n_rows, dim)
            pdw_all = torch.empty((4, num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device)
            _post_attn_fork_norm_bwd_all_kernel[(num_ctas,)](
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
                d_res_2d,
                d_attn_2d,
                pdw_all,
                n_rows,
                dim,
                num_ctas,
                ctx.scalar_root_size,
                DIM_ALIGNED=dim_aligned,
                BLOCK_D=block_d,
                num_warps=_norm_num_warps(block_d),
            )
            dw_all, _ = _reduce_grouped_partials(pdw_all, w_dtypes[0])
            dw_post, dw_ffn1, dw_ffn2, dw_router = dw_all.unbind(0)
            return (
                d_res_2d.view(orig_shape),
                d_attn_2d.view(orig_shape),
                dw_post,
                dw_ffn1,
                dw_ffn2,
                dw_router,
                None,
                None,
                None,
            )

        pdw_post = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wp else None
        pdw_ffn1 = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wf1 else None
        pdw_ffn2 = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wf2 else None
        pdw_router = torch.empty((num_ctas, dim), dtype=torch.float32, device=res_mid_2d.device) if needs_wr else None

        g_res_mid_c = (
            (g_res_mid if g_res_mid.is_contiguous() else g_res_mid.contiguous()).view(n_rows, dim)
            if g_res_mid is not None
            else res_mid_2d
        )
        g_ffn1_c = (
            (g_ffn1 if g_ffn1.is_contiguous() else g_ffn1.contiguous()).view(n_rows, dim)
            if g_ffn1 is not None
            else res_mid_2d
        )
        g_ffn2_c = (
            (g_ffn2 if g_ffn2.is_contiguous() else g_ffn2.contiguous()).view(n_rows, dim)
            if g_ffn2 is not None
            else res_mid_2d
        )
        g_router_c = (
            (g_router if g_router.is_contiguous() else g_router.contiguous()).view(n_rows, dim)
            if g_router is not None
            else res_mid_2d
        )

        empty_f32 = _empty_f32(res_mid_2d.device)
        flags = (
            (1 if g_res_mid is not None else 0)
            | (2 if g_ffn1 is not None else 0)
            | (4 if g_ffn2 is not None else 0)
            | (8 if g_router is not None else 0)
            | (16 if needs_res else 0)
            | (32 if needs_attn else 0)
            | (64 if needs_wp else 0)
            | (128 if needs_wf1 else 0)
            | (256 if needs_wf2 else 0)
            | (512 if needs_wr else 0)
        )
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
            flags,
            DIM_ALIGNED=dim_aligned,
            BLOCK_D=block_d,
            num_warps=_norm_num_warps(block_d),
        )

        dw_post = None if pdw_post is None else pdw_post.sum(dim=0).to(w_dtypes[0])
        dw_ffn1 = None if pdw_ffn1 is None else pdw_ffn1.sum(dim=0).to(w_dtypes[1])
        dw_ffn2 = None if pdw_ffn2 is None else pdw_ffn2.sum(dim=0).to(w_dtypes[2])
        dw_router = None if pdw_router is None else pdw_router.sum(dim=0).to(w_dtypes[3])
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
        res_2d = (residual if residual.is_contiguous() else residual.contiguous()).view(-1, dim)
        h1_2d = (h1 if h1.is_contiguous() else h1.contiguous()).view(-1, dim)
        h2_2d = (h2 if h2.is_contiguous() else h2.contiguous()).view(-1, dim)
        n_rows = res_2d.shape[0]
        w1_c = w1 if w1.is_contiguous() else w1.contiguous()
        w2_c = w2 if w2.is_contiguous() else w2.contiguous()
        w_post_c = w_post if w_post.is_contiguous() else w_post.contiguous()
        scalar_c = (layer_scalar if layer_scalar.is_contiguous() else layer_scalar.contiguous()).view(-1)

        out_2d = torch.empty_like(res_2d)
        save_rstd = any(ctx.needs_input_grad[:7])
        empty_f32 = _empty_f32(res_2d.device)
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
                SAVE_RSTD=save_rstd,
                DIM_ALIGNED=(dim % 16 == 0),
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

        num_ctas = min(n_rows, _bwd_num_ctas(h1_2d.device))
        block_d = _next_pow2(dim)
        dim_aligned = dim % 16 == 0
        g_out_c = (grad_out if grad_out.is_contiguous() else grad_out.contiguous()).view(n_rows, dim)
        w_dtypes = ctx.w_dtypes

        all_active = (
            needs_res
            and needs_h1
            and needs_h2
            and needs_w1
            and needs_w2
            and needs_wp
            and (not needs_scalar or saved_res is not None)
            and w_dtypes[0] == w_dtypes[1] == w_dtypes[2]
        )
        if all_active:
            pdw_all = torch.empty((3, num_ctas, dim), dtype=torch.float32, device=h1_2d.device)
            pd_scalar = (
                torch.empty((num_ctas,), dtype=torch.float32, device=h1_2d.device)
                if needs_scalar
                else _empty_f32(h1_2d.device)
            )
            _post_ffn_merge_norm_scale_bwd_all_kernel[(num_ctas,)](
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
                d_res_2d,
                d_h1_2d,
                d_h2_2d,
                pdw_all,
                pd_scalar,
                n_rows,
                dim,
                num_ctas,
                WRITE_DSCALAR=needs_scalar,
                DIM_ALIGNED=dim_aligned,
                BLOCK_D=block_d,
                num_warps=_norm_num_warps(block_d),
            )
            dw_all, d_scalar_1d = _reduce_grouped_partials(
                pdw_all,
                w_dtypes[0],
                pd_scalar=pd_scalar if needs_scalar else None,
                scalar_dtype=w_dtypes[3] if needs_scalar else None,
            )
            dw1, dw2, dw_post = dw_all.unbind(0)
            d_scalar = d_scalar_1d.reshape(ctx.scalar_shape) if d_scalar_1d is not None else None
            return (
                d_res_2d.view(orig_shape),
                d_h1_2d.view(orig_shape),
                d_h2_2d.view(orig_shape),
                dw1,
                dw2,
                dw_post,
                d_scalar,
                None,
                None,
                None,
            )

        pdw1 = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_w1 else None
        pdw2 = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_w2 else None
        pdw_post = torch.empty((num_ctas, dim), dtype=torch.float32, device=h1_2d.device) if needs_wp else None
        pd_scalar = torch.empty((num_ctas,), dtype=torch.float32, device=h1_2d.device) if needs_scalar else None

        empty_f32 = _empty_f32(h1_2d.device)
        flags = (
            (1 if needs_res else 0)
            | (2 if needs_h1 else 0)
            | (4 if needs_h2 else 0)
            | (8 if needs_w1 else 0)
            | (16 if needs_w2 else 0)
            | (32 if needs_wp else 0)
            | (64 if needs_scalar else 0)
        )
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
            flags,
            DIM_ALIGNED=dim_aligned,
            BLOCK_D=block_d,
            num_warps=_norm_num_warps(block_d),
        )

        dw1 = None if pdw1 is None else pdw1.sum(dim=0).to(w_dtypes[0])
        dw2 = None if pdw2 is None else pdw2.sum(dim=0).to(w_dtypes[1])
        dw_post = None if pdw_post is None else pdw_post.sum(dim=0).to(w_dtypes[2])
        d_scalar = None if pd_scalar is None else pd_scalar.sum().to(w_dtypes[3]).reshape(ctx.scalar_shape)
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
        bshd_output: bool,
    ):
        batch, seq_len, h_q, head_dim = q_raw.shape
        has_kv = k_raw is not None
        h_kv = k_raw.shape[2] if has_kv else 0
        n_tokens = batch * seq_len

        q_c = q_raw if q_raw.is_contiguous() else q_raw.contiguous()
        k_c = (k_raw if k_raw.is_contiguous() else k_raw.contiguous()) if has_kv else q_c
        v_c = (
            (v_raw if v_raw.is_contiguous() else v_raw.contiguous())
            if (has_kv and not k_eq_v and v_raw is not None)
            else k_c
        )
        wq_c = wq if wq.is_contiguous() else wq.contiguous()
        wk_c = (wk if wk.is_contiguous() else wk.contiguous()) if (has_kv and wk is not None) else wq_c
        cos_c = cos if cos.is_contiguous() else cos.contiguous()
        sin_c = sin if sin.is_contiguous() else sin.contiguous()

        q_out_dtype = torch.promote_types(q_c.dtype, cos_c.dtype)
        k_out_dtype = torch.promote_types(k_c.dtype, cos_c.dtype) if has_kv else q_out_dtype
        v_out_dtype = (k_c.dtype if k_eq_v else v_c.dtype) if has_kv else q_out_dtype

        if bshd_output:
            q_buf = torch.empty((batch, seq_len, h_q, head_dim), dtype=q_out_dtype, device=q_c.device)
            k_buf = (
                torch.empty((batch, seq_len, h_kv, head_dim), dtype=k_out_dtype, device=q_c.device) if has_kv else None
            )
            v_buf = (
                torch.empty((batch, seq_len, h_kv, head_dim), dtype=v_out_dtype, device=q_c.device) if has_kv else None
            )
        else:
            q_buf = torch.empty((batch, h_q, seq_len, head_dim), dtype=q_out_dtype, device=q_c.device)
            k_buf = (
                torch.empty((batch, h_kv, seq_len, head_dim), dtype=k_out_dtype, device=q_c.device) if has_kv else None
            )
            v_buf = (
                torch.empty((batch, h_kv, seq_len, head_dim), dtype=v_out_dtype, device=q_c.device) if has_kv else None
            )

        save_rstd = any(ctx.needs_input_grad[:5])
        empty_f32 = _empty_f32(q_c.device)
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
            half_d = head_dim // 2
            block_half_d = _next_pow2(half_d)
            block_t, num_warps = _rope_tile_config(block_half_d)
            _qk_norm_rope_fwd_kernel[(triton.cdiv(n_tokens, block_t), total_heads)](
                q_c,
                k_c,
                v_c,
                wq_c,
                wk_c,
                cos_c,
                sin_c,
                q_buf,
                k_buf if k_buf is not None else q_buf,
                v_buf if v_buf is not None else q_buf,
                rstd_q,
                rstd_k,
                rstd_v,
                n_tokens,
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
                SAVE_RSTD=save_rstd,
                HAS_KV=has_kv,
                K_EQ_V=k_eq_v,
                BSHD_OUTPUT=bshd_output,
                BATCH_ONE=(batch == 1),
                D_ALIGNED=(head_dim % 16 == 0),
                HALF_D_ALIGNED=(half_d % 16 == 0),
                COS_SIN_ALIGNED=(
                    cos_b_stride % 16 == 0
                    and cos_s_stride % 16 == 0
                    and sin_b_stride % 16 == 0
                    and sin_s_stride % 16 == 0
                ),
                EXACT_HALF_D=(half_d == block_half_d),
                BLOCK_T=block_t,
                BLOCK_HALF_D=block_half_d,
                num_warps=num_warps,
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
        if bshd_output:
            q_out = q_buf.transpose(1, 2)
            k_out = None if k_buf is None else k_buf.transpose(1, 2)
            v_out = None if v_buf is None else v_buf.transpose(1, 2)
            return q_out, k_out, v_out
        return q_buf, k_buf, v_buf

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
            return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None, None, None

        # Only materialize a copy if the inner head-dim axis is non-unit-strided; BHSD and BSHD-transposed grads
        # both keep stride(-1) == 1 and are read in place with zero transpose copy.
        if dq_out is not None:
            dq_out_c = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
            dq_b_s, dq_h_s, dq_s_s = dq_out_c.stride(0), dq_out_c.stride(1), dq_out_c.stride(2)
        else:
            dq_out_c = q_c
            dq_b_s = dq_h_s = dq_s_s = 0

        if has_kv and dk_out is not None:
            dk_out_c = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
            dk_b_s, dk_h_s, dk_s_s = dk_out_c.stride(0), dk_out_c.stride(1), dk_out_c.stride(2)
        else:
            dk_out_c = q_c
            dk_b_s = dk_h_s = dk_s_s = 0

        if has_kv and dv_out is not None:
            dv_out_c = dv_out if dv_out.stride(-1) == 1 else dv_out.contiguous()
            dv_b_s, dv_h_s, dv_s_s = dv_out_c.stride(0), dv_out_c.stride(1), dv_out_c.stride(2)
        else:
            dv_out_c = q_c
            dv_b_s = dv_h_s = dv_s_s = 0

        empty_f32 = _empty_f32(q_c.device)
        total_heads = h_q + (h_kv if (has_kv and k_eq_v) else (2 * h_kv if has_kv else 0))
        half_d = head_dim // 2
        block_half_d = _next_pow2(half_d)
        block_t, num_warps = _rope_bwd_tile_config(block_half_d)
        n_t_blocks = triton.cdiv(n_tokens, block_t)
        target_t_ctas = max(4, (4 * _sm_count(q_c.device) + total_heads - 1) // total_heads)
        num_ctas_t = min(n_t_blocks, target_t_ctas)

        pdwq = torch.empty((num_ctas_t * h_q, head_dim), dtype=torch.float32, device=q_c.device) if needs_wq else None
        pdwk = torch.empty((num_ctas_t * h_kv, head_dim), dtype=torch.float32, device=q_c.device) if needs_wk else None

        flags = (
            (1 if dq_out is not None else 0)
            | (2 if (has_kv and dk_out is not None) else 0)
            | (4 if (has_kv and dv_out is not None) else 0)
            | (8 if needs_q else 0)
            | (16 if needs_k else 0)
            | (32 if needs_v else 0)
            | (64 if needs_wq else 0)
            | (128 if needs_wk else 0)
        )
        all_active = (
            dq_out is not None
            and needs_q
            and needs_wq
            and (
                not has_kv
                or (dk_out is not None and dv_out is not None and needs_k and needs_wk and (k_eq_v or needs_v))
            )
        )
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
            dq_b_s,
            dq_h_s,
            dq_s_s,
            dk_b_s,
            dk_h_s,
            dk_s_s,
            dv_b_s,
            dv_h_s,
            dv_s_s,
            flags,
            HAS_KV=has_kv,
            K_EQ_V=k_eq_v,
            BATCH_ONE=(batch == 1),
            D_ALIGNED=(head_dim % 16 == 0),
            HALF_D_ALIGNED=(half_d % 16 == 0),
            COS_SIN_ALIGNED=(
                cos_b_stride % 16 == 0 and cos_s_stride % 16 == 0 and sin_b_stride % 16 == 0 and sin_s_stride % 16 == 0
            ),
            OUT_STRIDES_ALIGNED=(
                dq_b_s % 16 == 0
                and dq_h_s % 16 == 0
                and dq_s_s % 16 == 0
                and dk_b_s % 16 == 0
                and dk_h_s % 16 == 0
                and dk_s_s % 16 == 0
                and dv_b_s % 16 == 0
                and dv_h_s % 16 == 0
                and dv_s_s % 16 == 0
            ),
            EXACT_HALF_D=(half_d == block_half_d),
            EXACT_T=(n_tokens % block_t == 0),
            ALL_ACTIVE=all_active,
            BLOCK_T=block_t,
            BLOCK_HALF_D=block_half_d,
            num_warps=num_warps,
        )

        dwq, dwk = _reduce_qk_partials(pdwq, pdwk, wq_dtype, wk_dtype)
        return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None, None, None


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
    bshd_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused Q/K/V RMSNorm + RoPE emitting ``[B, H, S, D]`` tensors (contiguous by default, or zero-copy views over
    contiguous ``[B, S, H, D]`` buffers when ``bshd_output=True``)."""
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
                bool(bshd_output),
            )

    q_normed = _rms_norm_eager(q_raw, q_norm_weight, eps_q)
    q_rope = _apply_rope_eager(q_normed, cos, sin)
    q_out = q_rope.transpose(1, 2) if bshd_output else q_rope.transpose(1, 2).contiguous()
    if k_raw is None:
        return q_out, None, None
    k_normed = _rms_norm_eager(k_raw, k_norm_weight, eps_k)
    k_rope = _apply_rope_eager(k_normed, cos, sin)
    k_out = k_rope.transpose(1, 2) if bshd_output else k_rope.transpose(1, 2).contiguous()
    v_src = k_raw if k_eq_v else v_raw
    v_normed = _rms_norm_eager(v_src, None, eps_v)
    v_out = v_normed.transpose(1, 2) if bshd_output else v_normed.transpose(1, 2).contiguous()
    return q_out, k_out, v_out


class _RouterTopkSoftmaxScaleFunction(torch.autograd.Function):
    """Fused router post-projection: ``topk`` -> softmax renorm over selected experts -> ``* per_expert_scale[idx]``,
    with an atomic-free deterministic Triton backward eliminating PyTorch's contending bf16 ``index_add_``."""

    @staticmethod
    def forward(ctx, expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
        scores_2d = expert_scores if expert_scores.is_contiguous() else expert_scores.contiguous()
        scale_1d = per_expert_scale if per_expert_scale.is_contiguous() else per_expert_scale.contiguous()
        n_rows, num_experts = scores_2d.shape
        top_k_logits, top_k_index = torch.topk(scores_2d, k=top_k, dim=-1)
        top_k_logits = top_k_logits if top_k_logits.is_contiguous() else top_k_logits.contiguous()
        top_k_index = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()

        w_norm = torch.empty((n_rows, top_k), dtype=torch.float32, device=scores_2d.device)
        out_weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=scores_2d.device)
        if n_rows > 0:
            block_k = _next_pow2(top_k)
            _router_softmax_scale_fwd_kernel[(triton.cdiv(n_rows, _ROUTER_FWD_BLOCK_R),)](
                top_k_logits,
                top_k_index,
                scale_1d,
                w_norm,
                out_weights,
                n_rows,
                top_k,
                BLOCK_R=_ROUTER_FWD_BLOCK_R,
                BLOCK_K=block_k,
                num_warps=4,
            )

        ctx.mark_non_differentiable(top_k_index)
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(w_norm, top_k_index, scale_1d)
            ctx.meta = (num_experts, top_k, scores_2d.dtype, per_expert_scale.dtype)
        return out_weights, top_k_index

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights: torch.Tensor, _grad_index):
        w_norm, top_k_index, scale_1d = ctx.saved_tensors
        num_experts, top_k, scores_dtype, scale_dtype = ctx.meta
        n_rows = w_norm.shape[0]
        needs_scores, needs_scale = ctx.needs_input_grad[:2]

        if not (needs_scores or needs_scale):
            return None, None, None
        if n_rows == 0 or grad_weights is None:
            d_scores = (
                torch.zeros((n_rows, num_experts), dtype=scores_dtype, device=w_norm.device) if needs_scores else None
            )
            d_scale = torch.zeros((num_experts,), dtype=scale_dtype, device=w_norm.device) if needs_scale else None
            return d_scores, d_scale, None

        g_out_c = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        num_ctas = min(n_rows, _sm_count(w_norm.device))
        d_scores = (
            torch.empty((n_rows, num_experts), dtype=scores_dtype, device=w_norm.device) if needs_scores else None
        )
        pd_scale = (
            torch.empty((num_ctas, num_experts), dtype=torch.float32, device=w_norm.device) if needs_scale else None
        )
        empty_f32 = _empty_f32(w_norm.device)
        block_e = _next_pow2(num_experts)
        block_k = _next_pow2(top_k)
        _router_softmax_scale_bwd_kernel[(num_ctas,)](
            w_norm,
            top_k_index,
            scale_1d,
            g_out_c,
            d_scores if d_scores is not None else w_norm,
            pd_scale if pd_scale is not None else empty_f32,
            n_rows,
            num_experts,
            top_k,
            num_ctas,
            WRITE_DSCORES=needs_scores,
            WRITE_DSCALE=needs_scale,
            E_ALIGNED=(num_experts % 16 == 0),
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            num_warps=4,
        )
        if pd_scale is None:
            d_scale = None
        else:
            d_scale_2d, _ = _reduce_grouped_partials(pd_scale.unsqueeze(0), scale_dtype)
            d_scale = d_scale_2d.squeeze(0)
        return d_scores, d_scale, None


def gemma4_router_topk_softmax_scale(
    expert_scores: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gemma 4 router post-projection: ``topk(softmax(scores)) / sum * per_expert_scale[idx]``."""
    if _uses_triton_router(expert_scores, per_expert_scale, top_k):
        with _autocast_off(expert_scores.device):
            return _RouterTopkSoftmaxScaleFunction.apply(expert_scores, per_expert_scale, int(top_k))
    wide = wide_dtype(expert_scores.dtype)
    router_probs = F.softmax(expert_scores, dim=-1, dtype=wide)
    top_k_weights, top_k_index = torch.topk(router_probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index]
    return top_k_weights, top_k_index


class _QKRopeOnlyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bshd_output: bool,
    ):
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        cos_c = cos if cos.is_contiguous() else cos.contiguous()
        sin_c = sin if sin.is_contiguous() else sin.contiguous()
        bsz, seq_len, h_q, head_dim = q_c.shape
        h_kv = k_c.shape[2]
        n_tokens = bsz * seq_len
        if bshd_output:
            q_buf = torch.empty((bsz, seq_len, h_q, head_dim), dtype=q_c.dtype, device=q_c.device)
            k_buf = torch.empty((bsz, seq_len, h_kv, head_dim), dtype=k_c.dtype, device=k_c.device)
        else:
            q_buf = torch.empty((bsz, h_q, seq_len, head_dim), dtype=q_c.dtype, device=q_c.device)
            k_buf = torch.empty((bsz, h_kv, seq_len, head_dim), dtype=k_c.dtype, device=k_c.device)
        if n_tokens > 0:
            block_half_d = _next_pow2(head_dim // 2)
            block_t, num_warps = _rope_tile_config(block_half_d)
            cos_b_stride = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            sin_b_stride = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            _qk_rope_only_fwd_kernel[(triton.cdiv(n_tokens, block_t), h_q + h_kv)](
                q_c,
                k_c,
                cos_c,
                sin_c,
                q_buf,
                k_buf,
                n_tokens,
                seq_len,
                h_q,
                h_kv,
                head_dim,
                cos_b_stride,
                cos_c.stride(1),
                sin_b_stride,
                sin_c.stride(1),
                BSHD_OUTPUT=bshd_output,
                IS_BF16=(q_c.dtype == torch.bfloat16),
                BLOCK_T=block_t,
                BLOCK_HALF_D=block_half_d,
                num_warps=num_warps,
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(cos_c, sin_c)
            ctx.meta = (bsz, seq_len, h_q, h_kv, head_dim, q_c.dtype, k_c.dtype)
        q_out = q_buf.transpose(1, 2) if bshd_output else q_buf
        k_out = k_buf.transpose(1, 2) if bshd_output else k_buf
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        bsz, seq_len, h_q, h_kv, head_dim, q_dtype, k_dtype = ctx.meta
        n_tokens = bsz * seq_len
        dq_in = torch.empty((bsz, seq_len, h_q, head_dim), dtype=q_dtype, device=cos_c.device)
        dk_in = torch.empty((bsz, seq_len, h_kv, head_dim), dtype=k_dtype, device=cos_c.device)
        if n_tokens > 0:
            gq = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
            gk = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
            block_half_d = _next_pow2(head_dim // 2)
            block_t, num_warps = _rope_tile_config(block_half_d)
            cos_b_stride = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            sin_b_stride = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            _qk_rope_only_bwd_kernel[(triton.cdiv(n_tokens, block_t), h_q + h_kv)](
                gq,
                gk,
                cos_c,
                sin_c,
                dq_in,
                dk_in,
                n_tokens,
                seq_len,
                h_q,
                h_kv,
                head_dim,
                cos_b_stride,
                cos_c.stride(1),
                sin_b_stride,
                sin_c.stride(1),
                gq.stride(0),
                gq.stride(1),
                gq.stride(2),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                IS_BF16=(q_dtype == torch.bfloat16),
                BLOCK_T=block_t,
                BLOCK_HALF_D=block_half_d,
                num_warps=num_warps,
            )
        return dq_in if ctx.needs_input_grad[0] else None, dk_in if ctx.needs_input_grad[1] else None, None, None, None


def gemma4_rope_only(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    bshd_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure elementwise 0-ULP fused Q+K RoPE emitting ``[B, H, S, D]`` (or zero-copy BSHD view)."""
    head_dim = q.shape[-1]
    if (
        _uses_triton_qk_rope(q, head_dim)
        and k.is_cuda
        and k.dtype == q.dtype
        and cos.is_cuda
        and sin.is_cuda
        and cos.dtype == q.dtype
        and sin.dtype == q.dtype
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        return _QKRopeOnlyFunction.apply(q, k, cos, sin, bshd_output)
    q_out = _apply_rope_eager(q, cos, sin).transpose(1, 2)
    k_out = _apply_rope_eager(k, cos, sin).transpose(1, 2)
    return q_out, k_out


class _ResAddScaleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, res: torch.Tensor, h: torch.Tensor, scalar: torch.Tensor):
        res_c = res if res.is_contiguous() else res.contiguous()
        h_c = h if h.is_contiguous() else h.contiguous()
        out = torch.empty_like(res_c)
        n_elements = res_c.numel()
        if n_elements > 0:
            _res_add_scale_fwd_kernel[(triton.cdiv(n_elements, 1024),)](
                res_c, h_c, scalar, out, n_elements, BLOCK_N=1024, num_warps=4
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(scalar)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (scalar,) = ctx.saved_tensors
        g_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        d_in = torch.empty_like(g_c)
        n_elements = g_c.numel()
        if n_elements > 0:
            _res_add_scale_bwd_kernel[(triton.cdiv(n_elements, 1024),)](
                g_c, scalar, d_in, n_elements, BLOCK_N=1024, num_warps=4
            )
        return (
            d_in if ctx.needs_input_grad[0] else None,
            d_in if ctx.needs_input_grad[1] else None,
            None,
        )


def gemma4_res_add_scale(res: torch.Tensor, h: torch.Tensor, scalar: torch.Tensor) -> torch.Tensor:
    """Pure elementwise 0-ULP fused residual add + non-trainable ``layer_scalar`` multiply."""
    if (
        triton is not None
        and res.is_cuda
        and h.is_cuda
        and scalar.is_cuda
        and res.dtype in FUSED_GEMMA4_DTYPES
        and h.dtype == res.dtype
        and scalar.numel() == 1
        and not scalar.requires_grad
        and not torch.is_autocast_enabled("cuda")
    ):
        return _ResAddScaleFunction.apply(res, h, scalar)
    return ((res + h) * scalar).to(res.dtype)


def warm_gemma4_op_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int = 2816,
    head_dims: tuple[int, ...] = (256, 512),
    num_experts: int = 128,
    top_k: int = 8,
) -> None:
    """Compile all fused Gemma 4 layer, router, and attention Triton kernels (fwd + bwd) rank-locally."""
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

        for scalar_grad in (True, False):
            res2 = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
            h1 = torch.zeros_like(res2, requires_grad=True)
            h2 = torch.zeros_like(res2, requires_grad=True)
            w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
            scalar = torch.ones((1,), device=device, dtype=dtype, requires_grad=scalar_grad)
            merged = gemma4_post_ffn_merge_norm_scale(res2, h1, h2, w2, w2, w2, scalar)
            merged.sum().backward()
        with torch.no_grad():
            gemma4_post_ffn_merge_norm_scale(
                res2.detach(), h1.detach(), h2.detach(), w2.detach(), w2.detach(), w2.detach(), scalar.detach()
            )
        # The frozen layer scalar can stay FP32 when the activations are BF16.
        for scalar_dtype in FUSED_GEMMA4_DTYPES:
            scale = torch.ones((1,), device=device, dtype=scalar_dtype)
            gemma4_res_add_scale(res, attn, scale).sum().backward()

    if 0 < num_experts <= _MAX_ROUTER_EXPERTS and 0 < top_k <= min(_MAX_ROUTER_TOP_K, num_experts):
        scores = torch.zeros((8, num_experts), device=device, dtype=dtype, requires_grad=True)
        r_scale = torch.ones((num_experts,), device=device, dtype=dtype, requires_grad=True)
        rw, _ = gemma4_router_topk_softmax_scale(scores, r_scale, top_k=top_k)
        rw.sum().backward()
        with torch.no_grad():
            gemma4_router_topk_softmax_scale(scores.detach(), r_scale.detach(), top_k=top_k)

    for head_dim in sorted(set(head_dims)):
        if not (0 < head_dim <= _MAX_HEAD_DIM and head_dim % 2 == 0):
            continue
        wq = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        wk = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        for warm_batch in (1, 2):
            cos = torch.ones((warm_batch, 4, head_dim), device=device, dtype=dtype)
            sin = torch.zeros((warm_batch, 4, head_dim), device=device, dtype=dtype)
            for k_eq_v in (False, True):
                for bshd_output in (False, True):
                    q = torch.zeros((warm_batch, 4, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
                    k = torch.zeros((warm_batch, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
                    if not k_eq_v:
                        qo, ko = gemma4_rope_only(q, k, cos, sin, bshd_output=bshd_output)
                        (qo.sum() + ko.sum()).backward()
                    v = (
                        None
                        if k_eq_v
                        else torch.zeros((warm_batch, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
                    )
                    qo, ko, vo = gemma4_qk_norm_rope(q, k, v, wq, wk, cos, sin, k_eq_v=k_eq_v, bshd_output=bshd_output)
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
                            bshd_output=bshd_output,
                        )
