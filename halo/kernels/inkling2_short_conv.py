"""Fused single-pass Triton kernels for Inkling 2's ``ShortConvolution`` and ``DynamicShortConvolution``: depthwise
causal convolution, residual addition, ``1 / sqrt(...)`` scaling, padding mask, and packed-document restart isolation
in fp32 registers directly on ``[B, S, H]`` without ``unfold`` materialization or transpose copies."""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

FUSED_SHORT_CONV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
MAX_FUSED_CONV_KERNEL = 8
MAX_FUSED_DYNAMIC_HEAD_DIM = 256
_SHORT_BLOCK_S = 64
_SHORT_BLOCK_H = 64
_DYN_BLOCK_S = 32
_DW_MAX_TILES = 64
_DW_MIN_ROWS_PER_TILE = 256
_CONV_MASK_I8_CACHE_ATTR = "_inkling2_conv_mask_i8_cache"
_CONV_POS_I32_CACHE_ATTR = "_inkling2_pos_i32_cache"


def supports_inkling2_short_conv() -> bool:
    """Whether the Triton backend for fused short convolutions is importable."""
    return triton is not None


def eager_short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``Inkling2ShortConvolution`` (no bias, no cache) with optional padding mask and
    packed-document restart isolation."""
    input_dtype = hidden_states.dtype
    compute_dtype = torch.promote_types(input_dtype, torch.float32)
    b_size, seq_len, hidden = hidden_states.shape
    kernel_size = weight.shape[-1]
    if b_size == 0 or seq_len == 0:
        return torch.empty_like(hidden_states)

    x_f = hidden_states.to(compute_dtype)
    ctx_f = x_f if conv_mask is None else x_f * conv_mask.to(compute_dtype)[:, :, None]
    w_f = weight.to(compute_dtype)

    pos = None if position_ids is None else position_ids.expand(b_size, -1)
    idx = torch.arange(seq_len, device=hidden_states.device)
    acc = torch.zeros_like(x_f)
    for lag in range(kernel_size):
        w_lag = w_f[:, kernel_size - 1 - lag]
        if lag == 0:
            shifted = ctx_f
        else:
            shifted = F.pad(ctx_f[:, :-lag, :], (0, 0, lag, 0)) if lag < seq_len else torch.zeros_like(ctx_f)
        if pos is not None and lag > 0:
            tap_ok = ((idx[None, :] >= lag) & (pos >= lag)).to(compute_dtype)[:, :, None]
            shifted = shifted * tap_ok
        acc = acc + shifted * w_lag[None, None, :]

    out = (acc + x_f) / math.sqrt(kernel_size + 1)
    return out.to(input_dtype)


def eager_dynamic_short_convolution(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``Inkling2DynamicShortConvolution`` (no cache) with optional padding mask and
    packed-document restart isolation."""
    input_dtype = hidden_states.dtype
    compute_dtype = torch.promote_types(input_dtype, torch.float32)
    b_size, seq_len, hidden = hidden_states.shape
    kernel_size = static_weight.shape[0]
    num_heads = dynamic_weights.shape[-1] // kernel_size
    head_dim = hidden // num_heads
    if b_size == 0 or seq_len == 0:
        return torch.empty_like(hidden_states)

    x_f = hidden_states.to(compute_dtype)
    ctx_f = x_f if conv_mask is None else x_f * conv_mask.to(compute_dtype)[:, :, None]
    w_dyn = dynamic_weights.to(compute_dtype).view(b_size, seq_len, num_heads, 1, kernel_size)
    w_stat = static_weight.to(compute_dtype).t().view(1, 1, num_heads, head_dim, kernel_size)
    weights = w_stat + w_dyn

    pos = None if position_ids is None else position_ids.expand(b_size, -1)
    idx = torch.arange(seq_len, device=hidden_states.device)
    ctx_h = ctx_f.view(b_size, seq_len, num_heads, head_dim)
    acc = torch.zeros_like(ctx_h)
    for lag in range(kernel_size):
        if lag == 0:
            shifted = ctx_h
        else:
            shifted = F.pad(ctx_h[:, :-lag], (0, 0, 0, 0, lag, 0)) if lag < seq_len else torch.zeros_like(ctx_h)
        if pos is not None and lag > 0:
            tap_ok = ((idx[None, :] >= lag) & (pos >= lag)).to(compute_dtype)[:, :, None, None]
            shifted = shifted * tap_ok
        acc = acc + shifted * weights[..., lag]

    out = (acc.reshape(b_size, seq_len, hidden) + x_f) / math.sqrt(2 * kernel_size + 1)
    return out.to(input_dtype)


if triton is not None:

    @triton.jit(
        do_not_specialize=["S", "sp_b"],
    )
    def _short_conv_fwd_kernel(
        x_ptr,
        w_ptr,
        mask_ptr,
        pos_ptr,
        out_ptr,
        S,
        H,
        sx_b,
        sx_s,
        so_b,
        so_s,
        sp_b,
        inv_scale,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
    ):
        """Fused causal depthwise conv + residual + ``inv_scale`` directly on ``[B, S, H]``."""
        b = tl.program_id(0).to(tl.int64)
        s0 = tl.program_id(1) * BLOCK_S
        h_offs = tl.program_id(2) * BLOCK_H + tl.arange(0, BLOCK_H)
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        h_mask = h_offs < H
        sh_mask = s_mask[:, None] & h_mask[None, :]

        x_base = b * sx_b
        o_base = b * so_b
        row_base = b * S
        pos_base = b * sp_b

        residual = tl.load(
            x_ptr + x_base + s_offs[:, None].to(tl.int64) * sx_s + h_offs[None, :], mask=sh_mask, other=0.0
        ).to(tl.float32)
        if HAS_POS:
            pos_t = tl.load(pos_ptr + pos_base + s_offs.to(tl.int64), mask=s_mask, other=0)

        acc = residual
        for lag in tl.static_range(K):
            w_lag = tl.load(w_ptr + h_offs.to(tl.int64) * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
            src_s = s_offs - lag
            tap_ok = s_mask & (src_s >= 0)
            if HAS_POS and lag > 0:
                tap_ok = tap_ok & (pos_t >= lag)
            if HAS_MASK:
                m_src = tl.load(mask_ptr + row_base + src_s.to(tl.int64), mask=tap_ok, other=0) != 0
                tap_ok = tap_ok & m_src
            if lag == 0:
                x_src = tl.where(tap_ok[:, None], residual, 0.0)
            else:
                x_src = tl.load(
                    x_ptr + x_base + src_s[:, None].to(tl.int64) * sx_s + h_offs[None, :],
                    mask=tap_ok[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += x_src * w_lag[None, :]

        out = acc * inv_scale
        tl.store(
            out_ptr + o_base + s_offs[:, None].to(tl.int64) * so_s + h_offs[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=sh_mask,
        )

    @triton.jit(
        do_not_specialize=["S", "sp_b"],
    )
    def _short_conv_bwd_dx_kernel(
        dy_ptr,
        w_ptr,
        mask_ptr,
        pos_ptr,
        dx_ptr,
        S,
        H,
        sdy_b,
        sdy_s,
        sdx_b,
        sdx_s,
        sp_b,
        inv_scale,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
    ):
        """Input gradient of ``ShortConvolution``; never loads ``x``."""
        b = tl.program_id(0).to(tl.int64)
        s0 = tl.program_id(1) * BLOCK_S
        h_offs = tl.program_id(2) * BLOCK_H + tl.arange(0, BLOCK_H)
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        h_mask = h_offs < H
        sh_mask = s_mask[:, None] & h_mask[None, :]

        dy_base = b * sdy_b
        dx_base = b * sdx_b
        row_base = b * S
        pos_base = b * sp_b

        g_cur = (
            tl.load(
                dy_ptr + dy_base + s_offs[:, None].to(tl.int64) * sdy_s + h_offs[None, :], mask=sh_mask, other=0.0
            ).to(tl.float32)
            * inv_scale
        )
        m_cur = s_mask
        if HAS_MASK:
            m_cur = tl.load(mask_ptr + row_base + s_offs.to(tl.int64), mask=s_mask, other=0) != 0

        conv_dx = tl.zeros((BLOCK_S, BLOCK_H), dtype=tl.float32)
        for lag in tl.static_range(K):
            w_lag = tl.load(w_ptr + h_offs.to(tl.int64) * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
            dst_s = s_offs + lag
            tap_ok = s_mask & (dst_s < S) & m_cur
            if HAS_POS and lag > 0:
                pos_dst = tl.load(pos_ptr + pos_base + dst_s.to(tl.int64), mask=tap_ok, other=0)
                tap_ok = tap_ok & (pos_dst >= lag)
            if lag == 0:
                g_dst = tl.where(tap_ok[:, None], g_cur, 0.0)
            else:
                g_dst = (
                    tl.load(
                        dy_ptr + dy_base + dst_s[:, None].to(tl.int64) * sdy_s + h_offs[None, :],
                        mask=tap_ok[:, None] & h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * inv_scale
                )
            conv_dx += g_dst * w_lag[None, :]

        dx = g_cur + conv_dx
        tl.store(
            dx_ptr + dx_base + s_offs[:, None].to(tl.int64) * sdx_s + h_offs[None, :],
            dx.to(dx_ptr.dtype.element_ty),
            mask=sh_mask,
        )

    @triton.jit(
        do_not_specialize=["N", "S", "rows_per_tile", "sp_b"],
    )
    def _short_conv_bwd_dw_partial_kernel(
        x_ptr,
        dy_ptr,
        mask_ptr,
        pos_ptr,
        dw_partial_ptr,
        N,
        S,
        H,
        rows_per_tile,
        sx_b,
        sx_s,
        sdy_b,
        sdy_s,
        sp_b,
        inv_scale,
        K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
        STATIC_LAYOUT: tl.constexpr,
    ):
        """Atomic-free two-stage weight gradient reduction for both ``ShortConvolution`` (``STATIC_LAYOUT=False``,
        shape ``[T, H, K]`` with reversed tap order) and ``DynamicShortConvolution`` (``STATIC_LAYOUT=True``, shape
        ``[T, K, H]`` with direct lag order)."""
        tid = tl.program_id(0).to(tl.int64)
        h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H

        n_start = tl.program_id(0) * rows_per_tile
        n_end = tl.minimum(n_start + rows_per_tile, N)

        for lag in tl.static_range(K):
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for n_i in range(n_start, n_end):
                n = tl.cast(n_i, tl.int64)
                b = n // S
                t = n % S
                src_t = t - lag
                tap_ok = src_t >= 0
                if HAS_POS and lag > 0:
                    pos_t = tl.load(pos_ptr + b * sp_b + t)
                    tap_ok = tap_ok & (pos_t >= lag)
                if HAS_MASK:
                    m_src = tl.load(mask_ptr + b * S + src_t, mask=tap_ok, other=0) != 0
                    tap_ok = tap_ok & m_src
                elem_mask = h_mask & tap_ok
                x_src = tl.load(x_ptr + b * sx_b + src_t * sx_s + h_offs, mask=elem_mask, other=0.0).to(tl.float32)
                g_t = (
                    tl.load(dy_ptr + b * sdy_b + t * sdy_s + h_offs, mask=elem_mask, other=0.0).to(tl.float32)
                    * inv_scale
                )
                acc += g_t * x_src
            if STATIC_LAYOUT:
                tl.store(dw_partial_ptr + tid * K * H + lag * H + h_offs.to(tl.int64), acc, mask=h_mask)
            else:
                tl.store(
                    dw_partial_ptr + tid * H * K + h_offs.to(tl.int64) * K + (K - 1 - lag),
                    acc,
                    mask=h_mask,
                )

    @triton.jit(
        do_not_specialize=["S", "sdw_b", "sdw_s", "sp_b"],
    )
    def _dynamic_short_conv_fwd_kernel(
        x_ptr,
        w_stat_ptr,
        w_dyn_ptr,
        mask_ptr,
        pos_ptr,
        out_ptr,
        S,
        H,
        sx_b,
        sx_s,
        sdw_b,
        sdw_s,
        so_b,
        so_s,
        sp_b,
        inv_scale,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
    ):
        """Fused ``DynamicShortConvolution`` forward per ``(batch, s_tile, head)``."""
        bh = tl.program_id(0)
        b = (bh // NUM_HEADS).to(tl.int64)
        hd = (bh % NUM_HEADS).to(tl.int64)
        s0 = tl.program_id(1) * BLOCK_S
        s_offs = s0 + tl.arange(0, BLOCK_S)
        d_offs = tl.arange(0, BLOCK_D)
        s_mask = s_offs < S
        d_mask = d_offs < HEAD_DIM
        sd_mask = s_mask[:, None] & d_mask[None, :]
        h_offs = hd * HEAD_DIM + d_offs

        x_base = b * sx_b
        o_base = b * so_b
        dw_base = b * sdw_b + hd * K
        row_base = b * S
        pos_base = b * sp_b

        residual = tl.load(
            x_ptr + x_base + s_offs[:, None].to(tl.int64) * sx_s + h_offs[None, :], mask=sd_mask, other=0.0
        ).to(tl.float32)
        if HAS_POS:
            pos_t = tl.load(pos_ptr + pos_base + s_offs.to(tl.int64), mask=s_mask, other=0)

        acc = residual
        for lag in tl.static_range(K):
            w_s = tl.load(w_stat_ptr + lag * H + h_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_d = tl.load(w_dyn_ptr + dw_base + s_offs.to(tl.int64) * sdw_s + lag, mask=s_mask, other=0.0).to(
                tl.float32
            )
            w_tot = w_s[None, :] + w_d[:, None]
            src_s = s_offs - lag
            tap_ok = s_mask & (src_s >= 0)
            if HAS_POS and lag > 0:
                tap_ok = tap_ok & (pos_t >= lag)
            if HAS_MASK:
                m_src = tl.load(mask_ptr + row_base + src_s.to(tl.int64), mask=tap_ok, other=0) != 0
                tap_ok = tap_ok & m_src
            if lag == 0:
                x_src = tl.where(tap_ok[:, None], residual, 0.0)
            else:
                x_src = tl.load(
                    x_ptr + x_base + src_s[:, None].to(tl.int64) * sx_s + h_offs[None, :],
                    mask=tap_ok[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += x_src * w_tot

        out = acc * inv_scale
        tl.store(
            out_ptr + o_base + s_offs[:, None].to(tl.int64) * so_s + h_offs[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=sd_mask,
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "sdw_b",
            "sdw_s",
            "sdwd_b",
            "sdwd_s",
            "sp_b",
            "write_dx",
            "write_dwd",
        ],
    )
    def _dynamic_short_conv_bwd_dx_dwd_kernel(
        x_ptr,
        dy_ptr,
        w_stat_ptr,
        w_dyn_ptr,
        mask_ptr,
        pos_ptr,
        dx_ptr,
        dwd_ptr,
        S,
        H,
        sx_b,
        sx_s,
        sdy_b,
        sdy_s,
        sdw_b,
        sdw_s,
        sdx_b,
        sdx_s,
        sdwd_b,
        sdwd_s,
        sp_b,
        inv_scale,
        write_dx,
        write_dwd,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
    ):
        """Atomic-free ``dx`` and ``d_dynamic_weights`` backward per ``(batch, s_tile, head)``."""
        bh = tl.program_id(0)
        b = (bh // NUM_HEADS).to(tl.int64)
        hd = (bh % NUM_HEADS).to(tl.int64)
        s0 = tl.program_id(1) * BLOCK_S
        s_offs = s0 + tl.arange(0, BLOCK_S)
        d_offs = tl.arange(0, BLOCK_D)
        s_mask = s_offs < S
        d_mask = d_offs < HEAD_DIM
        sd_mask = s_mask[:, None] & d_mask[None, :]
        h_offs = hd * HEAD_DIM + d_offs

        x_base = b * sx_b
        dy_base = b * sdy_b
        dw_base = b * sdw_b + hd * K
        dx_base = b * sdx_b
        dwd_base = b * sdwd_b + hd * K
        row_base = b * S
        pos_base = b * sp_b

        g_cur = (
            tl.load(
                dy_ptr + dy_base + s_offs[:, None].to(tl.int64) * sdy_s + h_offs[None, :], mask=sd_mask, other=0.0
            ).to(tl.float32)
            * inv_scale
        )

        if write_dx != 0:
            if HAS_MASK:
                m_cur = tl.load(mask_ptr + row_base + s_offs.to(tl.int64), mask=s_mask, other=0) != 0
            else:
                m_cur = s_mask
            conv_dx = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
            for lag in tl.static_range(K):
                w_s = tl.load(w_stat_ptr + lag * H + h_offs, mask=d_mask, other=0.0).to(tl.float32)
                dst_s = s_offs + lag
                tap_ok = s_mask & (dst_s < S) & m_cur
                if HAS_POS and lag > 0:
                    pos_dst = tl.load(pos_ptr + pos_base + dst_s.to(tl.int64), mask=tap_ok, other=0)
                    tap_ok = tap_ok & (pos_dst >= lag)
                w_d = tl.load(w_dyn_ptr + dw_base + dst_s.to(tl.int64) * sdw_s + lag, mask=tap_ok, other=0.0).to(
                    tl.float32
                )
                w_tot = w_s[None, :] + w_d[:, None]
                if lag == 0:
                    g_dst = tl.where(tap_ok[:, None], g_cur, 0.0)
                else:
                    g_dst = (
                        tl.load(
                            dy_ptr + dy_base + dst_s[:, None].to(tl.int64) * sdy_s + h_offs[None, :],
                            mask=tap_ok[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * inv_scale
                    )
                conv_dx += g_dst * w_tot
            dx = g_cur + conv_dx
            tl.store(
                dx_ptr + dx_base + s_offs[:, None].to(tl.int64) * sdx_s + h_offs[None, :],
                dx.to(dx_ptr.dtype.element_ty),
                mask=sd_mask,
            )

        if write_dwd != 0:
            if HAS_POS:
                pos_t = tl.load(pos_ptr + pos_base + s_offs.to(tl.int64), mask=s_mask, other=0)
            for lag in tl.static_range(K):
                src_s = s_offs - lag
                tap_ok = s_mask & (src_s >= 0)
                if HAS_POS and lag > 0:
                    tap_ok = tap_ok & (pos_t >= lag)
                if HAS_MASK:
                    m_src = tl.load(mask_ptr + row_base + src_s.to(tl.int64), mask=tap_ok, other=0) != 0
                    tap_ok = tap_ok & m_src
                x_src = tl.load(
                    x_ptr + x_base + src_s[:, None].to(tl.int64) * sx_s + h_offs[None, :],
                    mask=tap_ok[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dwd_lag = tl.sum(g_cur * x_src, axis=1)
                tl.store(
                    dwd_ptr + dwd_base + s_offs.to(tl.int64) * sdwd_s + lag,
                    dwd_lag.to(dwd_ptr.dtype.element_ty),
                    mask=s_mask,
                )


def _prepare_mask_and_pos(
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    mask_i8 = None
    if conv_mask is not None:
        cached_m = getattr(conv_mask, _CONV_MASK_I8_CACHE_ATTR, None)
        if cached_m is not None and cached_m.device == device:
            mask_i8 = cached_m
        else:
            mask_i8 = conv_mask.bool().to(device=device, dtype=torch.int8).contiguous()
            with contextlib.suppress(AttributeError, RuntimeError):
                setattr(conv_mask, _CONV_MASK_I8_CACHE_ATTR, mask_i8)
    if position_ids is None:
        return mask_i8, None, 0
    cached_p = getattr(position_ids, _CONV_POS_I32_CACHE_ATTR, None)
    if cached_p is not None and cached_p.device == device:
        pos_i32 = cached_p
    else:
        pos_i32 = position_ids.to(device=device, dtype=torch.int32)
        if not pos_i32.is_contiguous():
            pos_i32 = pos_i32.contiguous()
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(position_ids, _CONV_POS_I32_CACHE_ATTR, pos_i32)
    sp_b = pos_i32.stride(0) if pos_i32.shape[0] == batch and batch > 1 else 0
    return mask_i8, pos_i32, sp_b


class _Inkling2ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        mask_i8: torch.Tensor | None,
        pos_i32: torch.Tensor | None,
        sp_b: int,
        save_x: bool,
    ) -> torch.Tensor:
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        w = weight.contiguous()
        b_size, seq_len, hidden = x.shape
        kernel_size = w.shape[-1]
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        out = torch.empty((b_size, seq_len, hidden), device=x.device, dtype=x.dtype)

        if b_size > 0 and seq_len > 0 and hidden > 0:
            has_mask = mask_i8 is not None
            has_pos = pos_i32 is not None
            mask_arg = mask_i8 if mask_i8 is not None else x
            pos_arg = pos_i32 if pos_i32 is not None else x
            grid = (b_size, triton.cdiv(seq_len, _SHORT_BLOCK_S), triton.cdiv(hidden, _SHORT_BLOCK_H))
            _short_conv_fwd_kernel[grid](
                x,
                w,
                mask_arg,
                pos_arg,
                out,
                seq_len,
                hidden,
                x.stride(0),
                x.stride(1),
                out.stride(0),
                out.stride(1),
                sp_b,
                inv_scale,
                K=kernel_size,
                BLOCK_S=_SHORT_BLOCK_S,
                BLOCK_H=_SHORT_BLOCK_H,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                num_warps=4,
            )

        ctx.save_for_backward(x if save_x else None, w, mask_i8, pos_i32)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.sp_b = sp_b
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_w = ctx.needs_input_grad[:2]
        if not (needs_x or needs_w):
            return None, None, None, None, None, None

        x, w, mask_i8, pos_i32 = ctx.saved_tensors
        b_size, seq_len, hidden = ctx.x_shape
        kernel_size = w.shape[-1]
        device = w.device

        dx = torch.empty((b_size, seq_len, hidden), device=device, dtype=ctx.x_dtype) if needs_x else None
        dw = None
        if b_size == 0 or seq_len == 0 or hidden == 0:
            if needs_w:
                dw = torch.zeros((hidden, kernel_size), device=device, dtype=ctx.w_dtype)
            return dx, dw, None, None, None, None

        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        has_mask = mask_i8 is not None
        has_pos = pos_i32 is not None
        mask_arg = mask_i8 if mask_i8 is not None else dy
        pos_arg = pos_i32 if pos_i32 is not None else dy

        if needs_x:
            grid = (b_size, triton.cdiv(seq_len, _SHORT_BLOCK_S), triton.cdiv(hidden, _SHORT_BLOCK_H))
            _short_conv_bwd_dx_kernel[grid](
                dy,
                w,
                mask_arg,
                pos_arg,
                dx,
                seq_len,
                hidden,
                dy.stride(0),
                dy.stride(1),
                dx.stride(0),
                dx.stride(1),
                ctx.sp_b,
                ctx.inv_scale,
                K=kernel_size,
                BLOCK_S=_SHORT_BLOCK_S,
                BLOCK_H=_SHORT_BLOCK_H,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                num_warps=4,
            )

        if needs_w:
            n_rows = b_size * seq_len
            num_tiles = min(max(1, triton.cdiv(n_rows, _DW_MIN_ROWS_PER_TILE)), _DW_MAX_TILES)
            rows_per_tile = triton.cdiv(n_rows, num_tiles)
            dw_partial = torch.empty((num_tiles, hidden, kernel_size), device=device, dtype=torch.float32)
            _short_conv_bwd_dw_partial_kernel[(num_tiles, triton.cdiv(hidden, _SHORT_BLOCK_H))](
                x,
                dy,
                mask_arg,
                pos_arg,
                dw_partial,
                n_rows,
                seq_len,
                hidden,
                rows_per_tile,
                x.stride(0),
                x.stride(1),
                dy.stride(0),
                dy.stride(1),
                ctx.sp_b,
                ctx.inv_scale,
                K=kernel_size,
                BLOCK_H=_SHORT_BLOCK_H,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                STATIC_LAYOUT=False,
                num_warps=4,
            )
            dw = dw_partial.sum(dim=0).to(ctx.w_dtype)

        return dx, dw, None, None, None, None


class _Inkling2DynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        mask_i8: torch.Tensor | None,
        pos_i32: torch.Tensor | None,
        sp_b: int,
    ) -> torch.Tensor:
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        w_s = static_weight.contiguous()
        w_d = dynamic_weights if dynamic_weights.stride(-1) == 1 else dynamic_weights.contiguous()
        b_size, seq_len, hidden = x.shape
        kernel_size = w_s.shape[0]
        num_heads = w_d.shape[-1] // kernel_size
        head_dim = hidden // num_heads
        block_d = max(16, triton.next_power_of_2(head_dim))
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
        out = torch.empty((b_size, seq_len, hidden), device=x.device, dtype=x.dtype)

        if b_size > 0 and seq_len > 0 and hidden > 0:
            has_mask = mask_i8 is not None
            has_pos = pos_i32 is not None
            mask_arg = mask_i8 if mask_i8 is not None else x
            pos_arg = pos_i32 if pos_i32 is not None else x
            grid = (b_size * num_heads, triton.cdiv(seq_len, _DYN_BLOCK_S))
            _dynamic_short_conv_fwd_kernel[grid](
                x,
                w_s,
                w_d,
                mask_arg,
                pos_arg,
                out,
                seq_len,
                hidden,
                x.stride(0),
                x.stride(1),
                w_d.stride(0),
                w_d.stride(1),
                out.stride(0),
                out.stride(1),
                sp_b,
                inv_scale,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=kernel_size,
                BLOCK_S=_DYN_BLOCK_S,
                BLOCK_D=block_d,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                num_warps=4,
            )

        ctx.save_for_backward(x, w_s, w_d, mask_i8, pos_i32)
        ctx.ws_dtype = static_weight.dtype
        ctx.wd_dtype = dynamic_weights.dtype
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.sp_b = sp_b
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_ws, needs_wd = ctx.needs_input_grad[:3]
        if not (needs_x or needs_ws or needs_wd):
            return None, None, None, None, None, None

        x, w_s, w_d, mask_i8, pos_i32 = ctx.saved_tensors
        b_size, seq_len, hidden = x.shape
        kernel_size = w_s.shape[0]
        num_heads = ctx.num_heads
        head_dim = ctx.head_dim
        block_d = max(16, triton.next_power_of_2(head_dim))
        device = x.device

        dx = torch.empty((b_size, seq_len, hidden), device=device, dtype=x.dtype) if needs_x else None
        dwd = (
            torch.empty((b_size, seq_len, num_heads * kernel_size), device=device, dtype=ctx.wd_dtype)
            if needs_wd
            else None
        )
        dws = None

        if b_size == 0 or seq_len == 0 or hidden == 0:
            if needs_ws:
                dws = torch.zeros((kernel_size, hidden), device=device, dtype=ctx.ws_dtype)
            return dx, dws, dwd, None, None, None

        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        has_mask = mask_i8 is not None
        has_pos = pos_i32 is not None
        mask_arg = mask_i8 if mask_i8 is not None else dy
        pos_arg = pos_i32 if pos_i32 is not None else dy

        if needs_x or needs_wd:
            dx_arg = dx if dx is not None else x
            dwd_arg = dwd if dwd is not None else w_d
            grid = (b_size * num_heads, triton.cdiv(seq_len, _DYN_BLOCK_S))
            _dynamic_short_conv_bwd_dx_dwd_kernel[grid](
                x,
                dy,
                w_s,
                w_d,
                mask_arg,
                pos_arg,
                dx_arg,
                dwd_arg,
                seq_len,
                hidden,
                x.stride(0),
                x.stride(1),
                dy.stride(0),
                dy.stride(1),
                w_d.stride(0),
                w_d.stride(1),
                dx_arg.stride(0),
                dx_arg.stride(1),
                dwd_arg.stride(0),
                dwd_arg.stride(1),
                ctx.sp_b,
                ctx.inv_scale,
                int(needs_x),
                int(needs_wd),
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=kernel_size,
                BLOCK_S=_DYN_BLOCK_S,
                BLOCK_D=block_d,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                num_warps=4,
            )

        if needs_ws:
            n_rows = b_size * seq_len
            num_tiles = min(max(1, triton.cdiv(n_rows, _DW_MIN_ROWS_PER_TILE)), _DW_MAX_TILES)
            rows_per_tile = triton.cdiv(n_rows, num_tiles)
            dw_partial = torch.empty((num_tiles, kernel_size, hidden), device=device, dtype=torch.float32)
            _short_conv_bwd_dw_partial_kernel[(num_tiles, triton.cdiv(hidden, _SHORT_BLOCK_H))](
                x,
                dy,
                mask_arg,
                pos_arg,
                dw_partial,
                n_rows,
                seq_len,
                hidden,
                rows_per_tile,
                x.stride(0),
                x.stride(1),
                dy.stride(0),
                dy.stride(1),
                ctx.sp_b,
                ctx.inv_scale,
                K=kernel_size,
                BLOCK_H=_SHORT_BLOCK_H,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                STATIC_LAYOUT=True,
                num_warps=4,
            )
            dws = dw_partial.sum(dim=0).to(ctx.ws_dtype)

        return dx, dws, dwd, None, None, None


def inkling2_short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused causal depthwise short convolution + residual + ``1 / sqrt(K + 1)`` scaling on CUDA bf16/fp16/fp32;
    exact eager fallback off CUDA or on unsupported shapes."""
    kernel_size = weight.shape[-1]
    if (
        triton is not None
        and hidden_states.is_cuda
        and weight.is_cuda
        and hidden_states.device == weight.device
        and hidden_states.ndim == 3
        and weight.ndim == 2
        and weight.shape[0] == hidden_states.shape[-1]
        and hidden_states.dtype in FUSED_SHORT_CONV_DTYPES
        and weight.dtype in FUSED_SHORT_CONV_DTYPES
        and 1 <= kernel_size <= MAX_FUSED_CONV_KERNEL
    ):
        mask_i8, pos_i32, sp_b = _prepare_mask_and_pos(
            conv_mask, position_ids, hidden_states.shape[0], hidden_states.device
        )
        save_x = torch.is_grad_enabled() and weight.requires_grad
        return _Inkling2ShortConv.apply(hidden_states, weight, mask_i8, pos_i32, sp_b, save_x)
    return eager_short_convolution(hidden_states, weight, conv_mask=conv_mask, position_ids=position_ids)


def inkling2_dynamic_short_convolution(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused dynamic short convolution + residual + ``1 / sqrt(2K + 1)`` scaling on CUDA bf16/fp16/fp32; exact eager
    fallback off CUDA or on unsupported shapes."""
    kernel_size = static_weight.shape[0]
    num_heads = dynamic_weights.shape[-1] // kernel_size if kernel_size > 0 else 0
    head_dim = hidden_states.shape[-1] // num_heads if num_heads > 0 else 0
    if (
        triton is not None
        and hidden_states.is_cuda
        and static_weight.is_cuda
        and dynamic_weights.is_cuda
        and hidden_states.device == static_weight.device == dynamic_weights.device
        and hidden_states.ndim == 3
        and static_weight.ndim == 2
        and dynamic_weights.ndim == 3
        and static_weight.shape[1] == hidden_states.shape[-1]
        and num_heads > 0
        and dynamic_weights.shape[-1] == num_heads * kernel_size
        and hidden_states.shape[-1] == num_heads * head_dim
        and head_dim <= MAX_FUSED_DYNAMIC_HEAD_DIM
        and hidden_states.dtype in FUSED_SHORT_CONV_DTYPES
        and static_weight.dtype in FUSED_SHORT_CONV_DTYPES
        and dynamic_weights.dtype in FUSED_SHORT_CONV_DTYPES
        and 1 <= kernel_size <= MAX_FUSED_CONV_KERNEL
    ):
        mask_i8, pos_i32, sp_b = _prepare_mask_and_pos(
            conv_mask, position_ids, hidden_states.shape[0], hidden_states.device
        )
        return _Inkling2DynamicShortConv.apply(hidden_states, static_weight, dynamic_weights, mask_i8, pos_i32, sp_b)
    return eager_dynamic_short_convolution(
        hidden_states, static_weight, dynamic_weights, conv_mask=conv_mask, position_ids=position_ids
    )


def warm_inkling2_short_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    *,
    kernel_size: int,
    num_heads: int | None = None,
    head_dim: int | None = None,
    weight_requires_grad: bool = False,
) -> None:
    """Compile the short and dynamic short convolution kernels for ``(dtype, weight_dtype, kernel_size)`` on
    ``device``. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_SHORT_CONV_DTYPES:
        return
    if weight_dtype not in FUSED_SHORT_CONV_DTYPES or not (1 <= kernel_size <= MAX_FUSED_CONV_KERNEL):
        return
    seq, hidden = 16, 64
    for has_pos in (False, True):
        for has_mask in (False, True):
            pos = torch.arange(seq, device=device, dtype=torch.int32).unsqueeze(0) if has_pos else None
            mask = torch.ones((1, seq), device=device, dtype=torch.bool) if has_mask else None
            x = torch.zeros((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            w = torch.zeros(
                (hidden, kernel_size), device=device, dtype=weight_dtype, requires_grad=weight_requires_grad
            )
            out = inkling2_short_convolution(x, w, conv_mask=mask, position_ids=pos)
            targets = [x, w] if weight_requires_grad else [x]
            torch.autograd.grad(out.sum(), targets)

            if num_heads is not None and head_dim is not None and head_dim <= MAX_FUSED_DYNAMIC_HEAD_DIM:
                xd = torch.zeros((1, seq, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
                ws = torch.zeros(
                    (kernel_size, num_heads * head_dim),
                    device=device,
                    dtype=weight_dtype,
                    requires_grad=weight_requires_grad,
                )
                wd = torch.zeros((1, seq, num_heads * kernel_size), device=device, dtype=dtype, requires_grad=True)
                out_d = inkling2_dynamic_short_convolution(xd, ws, wd, conv_mask=mask, position_ids=pos)
                d_targets = [xd, wd, ws] if weight_requires_grad else [xd, wd]
                torch.autograd.grad(out_d.sum(), d_targets)
