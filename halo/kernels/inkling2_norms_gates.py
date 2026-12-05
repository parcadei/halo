"""Fused Triton kernels for Inkling 2's L2-clip norms (``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``), gated output
projection (``attn * sigmoid(gate)``), Inkling-2-Mini's message gate (single-pass dual unweighted RMSNorm+concat,
dual-tanh mix, and fused mix+RMSNorm+cast), fused fp32-to-bf16 RMSNorm+cast, and mixed-dtype residual adds."""

from __future__ import annotations

import contextlib
import math
import os

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ImportError:
    triton = None
    tl = None
    _tl_tanh = None

FUSED_NORM_GATE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
MAX_FUSED_L2_CLIP_DIM = 256
_L2_CLIP_EPS = 1e-6
_ELEM_BLOCK = 512
_ELEM_ROWS = 8
_NORM_BLOCK_H = 512
_MAX_SINGLE_PASS_H = 4096
_DS_MAX_TILES = 64
_DS_MIN_ROWS_PER_TILE = 256
_POS_I32_CACHE_ATTR = "_inkling2_pos_i32_cache"


def supports_inkling2_norms_gates() -> bool:
    """Whether the Triton backend for Inkling 2 norms and gates is importable."""
    return triton is not None


def _cached_pos_i32(position_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Cache contiguous int32 ``position_ids`` on the source tensor so every layer reuses one conversion."""
    cached = getattr(position_ids, _POS_I32_CACHE_ATTR, None)
    if cached is not None and cached.device == device:
        return cached
    pos_i32 = position_ids.to(device=device, dtype=torch.int32)
    if not pos_i32.is_contiguous():
        pos_i32 = pos_i32.contiguous()
    with contextlib.suppress(AttributeError, RuntimeError):
        setattr(position_ids, _POS_I32_CACHE_ATTR, pos_i32)
    return pos_i32


def _as_strided_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """View ``(..., width)`` as ``[n_rows, width]`` with unit last stride without copying strided ``unbind`` views."""
    width = tensor.shape[-1]
    if tensor.ndim == 1:
        t = tensor if tensor.stride(0) == 1 else tensor.contiguous()
        return t.view(1, width), width
    if tensor.stride(-1) != 1:
        t = tensor.contiguous()
        return t.view(-1, width), width
    n_rows = math.prod(tensor.shape[:-1])
    if tensor.ndim == 2:
        return tensor, tensor.stride(0)
    row_stride = tensor.stride(-2)
    expected_stride = row_stride
    uniform = True
    for dim in range(tensor.ndim - 2, -1, -1):
        size = tensor.shape[dim]
        if size > 1:
            if tensor.stride(dim) != expected_stride:
                uniform = False
                break
            expected_stride *= size
    if uniform:
        return tensor.as_strided((n_rows, width), (row_stride, 1)), row_stride
    t = tensor.contiguous()
    return t.view(n_rows, width), width


def _as_strided_4d_heads(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(x, st_x)`` where ``x`` has shape ``[B, S, H, D]`` and element ``(b, s, h, d)`` lies at flat offset
    ``(b * S + s) * st_x + h * D + d``, avoiding copies for slices of packed ``[B, S, N]`` projections."""
    b_size, seq_len, num_heads, head_dim = tensor.shape
    dense_st = num_heads * head_dim
    if tensor.is_contiguous():
        return tensor, dense_st
    if tensor.stride(3) == 1 and (num_heads <= 1 or tensor.stride(2) == head_dim):
        if seq_len > 1:
            st_x = tensor.stride(1)
            if b_size <= 1 or tensor.stride(0) == seq_len * st_x:
                return tensor, st_x
        elif b_size > 1:
            return tensor, tensor.stride(0)
        else:
            return tensor, dense_st
    t = tensor.contiguous()
    return t, dense_st


def eager_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``L2Clip``, ``ScaledL2Clip``, and ``LogScaledL2Clip``."""
    input_dtype = hidden_states.dtype
    compute_dtype = torch.promote_types(input_dtype, torch.float32)
    z = hidden_states.to(compute_dtype)
    if scale is not None:
        z = z * scale.to(compute_dtype)
    norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    out = z * (threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)
    if position_ids is not None and log_scaling_alpha != 0.0:
        tau = 1.0 + log_scaling_alpha * torch.log(
            ((position_ids + 1).to(compute_dtype) / log_scaling_n_floor).clamp(min=1.0)
        )
        out = out * tau[..., None, None]
    return out.to(input_dtype)


def eager_sigmoid_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)``."""
    compute_dtype = torch.promote_types(attn_output.dtype, torch.float32)
    return (attn_output.to(compute_dtype) * torch.sigmoid(gate_logits.to(compute_dtype))).to(attn_output.dtype)


def eager_dual_rmsnorm_concat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``cat([rmsnorm(hidden_states), rmsnorm(message)], dim=-1).to(out_dtype)``."""
    compute_dtype = torch.promote_types(hidden_states.dtype, torch.float32)
    h = hidden_states.to(compute_dtype)
    m = message.to(compute_dtype)
    nh = F.rms_norm(h, (h.shape[-1],), None, eps)
    nm = F.rms_norm(m, (m.shape[-1],), None, eps)
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


def eager_prenormed_rmsnorm_concat(
    normed_hidden: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``cat([normed_hidden, rmsnorm(message)], dim=-1).to(out_dtype)``."""
    compute_dtype = torch.promote_types(message.dtype, torch.float32)
    m = message.to(compute_dtype)
    nm = F.rms_norm(m, (m.shape[-1],), None, eps).to(out_dtype)
    nh = normed_hidden if normed_hidden.dtype == out_dtype else normed_hidden.to(out_dtype)
    return torch.cat([nh, nm], dim=-1)


def eager_message_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for ``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message``."""
    compute_dtype = torch.promote_types(hidden_states.dtype, torch.float32)
    h = hidden_states.to(compute_dtype)
    m = message.to(compute_dtype)
    f = torch.tanh(forget_logits.to(compute_dtype))
    g = torch.tanh(message_logits.to(compute_dtype))
    return (1.0 - f) * h + g * m


def eager_message_gate_mix_rmsnorm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for fused message-gate mix + Gemma-mode RMSNorm + cast."""
    mixed = eager_message_gate_mix(hidden_states, message, forget_logits, message_logits)
    compute_dtype = mixed.dtype
    rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (mixed * rstd * norm_weight.to(compute_dtype)).to(out_dtype)


def eager_rmsnorm_cast(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact fp32/fp64 reference for Gemma-mode RMSNorm (weighted or weightless, 1D or ``[Q, H]``) + cast."""
    compute_dtype = torch.promote_types(hidden_states.dtype, torch.float32)
    x = hidden_states.to(compute_dtype)
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x * rstd
    if weight is not None:
        out = out * weight.to(compute_dtype)
    return out.to(out_dtype)


def _align_hint(n: int) -> int:
    if n % 16 == 0:
        return 16
    if n % 8 == 0:
        return 8
    return 1


def _use_sm90_tanh_approx(device: torch.device) -> bool:
    """Use Hopper+ native ``tanh.approx.f32`` inline PTX on SM90+ CUDA outside Triton interpret mode."""
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    if device.type != "cuda" or not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


if triton is not None:

    @triton.jit
    def _tanh_f32(x, USE_PTX_TANH: tl.constexpr):
        if USE_PTX_TANH:
            return tl.inline_asm_elementwise(
                asm="tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                args=[x.to(tl.float32)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        return _tl_tanh(x)

    @triton.jit(
        do_not_specialize=["n_rows", "S", "H", "sp_b"],
    )
    def _l2_clip_fwd_kernel(
        x_ptr,
        scale_ptr,
        pos_ptr,
        out_ptr,
        n_rows,
        S,
        H,
        D,
        st_x,
        sp_b,
        threshold,
        alpha,
        inv_n_floor,
        HAS_SCALE: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
        ST_X_ALIGN: tl.constexpr = 1,
        D_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` forward in fp32 registers (supports strided
        packed-projection token stride ``st_x`` with zero copy)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        rows = row0 + tl.arange(0, ROWS)
        r_mask = rows < n_rows
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        if D_ALIGN > 1:
            D = tl.multiple_of(D, D_ALIGN)
        d_i64 = tl.cast(D, tl.int64)
        st_x_i64 = tl.cast(st_x, tl.int64)
        if D_ALIGN > 1:
            d_i64 = tl.multiple_of(d_i64, D_ALIGN)
        if ST_X_ALIGN > 1:
            st_x_i64 = tl.multiple_of(st_x_i64, ST_X_ALIGN)
        d_mask = d_offs < D
        mask = r_mask[:, None] & d_mask[None, :]

        tok = rows // H
        h_idx = rows % H
        x = tl.load(x_ptr + tok[:, None] * st_x_i64 + h_idx[:, None] * d_i64 + d_offs[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_SCALE:
            s_vec = tl.load(scale_ptr + h_idx[:, None] * d_i64 + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            z = x * s_vec
        else:
            z = x

        norm = tl.sqrt(tl.sum(z * z, axis=1))
        factor = tl.minimum(threshold / (norm + 1e-6), 1.0)

        if HAS_LOG_SCALE:
            b_idx = tok // S
            s_idx = tok % S
            pos = tl.load(pos_ptr + b_idx * sp_b + s_idx, mask=r_mask, other=0).to(tl.float32)
            ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
            tau = 1.0 + alpha * tl.log(ratio)
            factor = factor * tau

        out = z * factor[:, None]
        tl.store(out_ptr + rows[:, None] * d_i64 + d_offs[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["n_rows", "S", "H", "sp_b", "write_dx", "write_dz"],
    )
    def _l2_clip_bwd_dx_kernel(
        x_ptr,
        scale_ptr,
        pos_ptr,
        dy_ptr,
        dx_ptr,
        dz_ptr,
        n_rows,
        S,
        H,
        D,
        st_x,
        sp_b,
        threshold,
        alpha,
        inv_n_floor,
        write_dx,
        write_dz,
        HAS_SCALE: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
        ST_X_ALIGN: tl.constexpr = 1,
        D_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` input backward (and optional ``dz`` save for
        atomic-free ``d_scale`` reduction)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        rows = row0 + tl.arange(0, ROWS)
        r_mask = rows < n_rows
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        if D_ALIGN > 1:
            D = tl.multiple_of(D, D_ALIGN)
        d_i64 = tl.cast(D, tl.int64)
        st_x_i64 = tl.cast(st_x, tl.int64)
        if D_ALIGN > 1:
            d_i64 = tl.multiple_of(d_i64, D_ALIGN)
        if ST_X_ALIGN > 1:
            st_x_i64 = tl.multiple_of(st_x_i64, ST_X_ALIGN)
        d_mask = d_offs < D
        mask = r_mask[:, None] & d_mask[None, :]

        tok = rows // H
        h_idx = rows % H
        x = tl.load(x_ptr + tok[:, None] * st_x_i64 + h_idx[:, None] * d_i64 + d_offs[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        dy = tl.load(dy_ptr + rows[:, None] * d_i64 + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        if HAS_SCALE:
            s_vec = tl.load(scale_ptr + h_idx[:, None] * d_i64 + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            z = x * s_vec
        else:
            z = x

        if HAS_LOG_SCALE:
            b_idx = tok // S
            s_idx = tok % S
            pos = tl.load(pos_ptr + b_idx * sp_b + s_idx, mask=r_mask, other=0).to(tl.float32)
            ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
            tau = 1.0 + alpha * tl.log(ratio)
            g = dy * tau[:, None]
        else:
            g = dy

        norm = tl.sqrt(tl.sum(z * z, axis=1))
        raw_c = threshold / (norm + 1e-6)
        is_clipped = raw_c < 1.0
        c = tl.where(is_clipped, raw_c, 1.0)
        safe_norm = tl.where(is_clipped, tl.maximum(norm, 1e-30), 1.0)
        dot_gz = tl.sum(g * z, axis=1)
        proj_coeff = tl.where(is_clipped, c * dot_gz / (safe_norm * (safe_norm + 1e-6)), 0.0)
        dz = c[:, None] * g - proj_coeff[:, None] * z

        if write_dz != 0:
            tl.store(dz_ptr + rows[:, None] * d_i64 + d_offs[None, :], dz, mask=mask)
        if write_dx != 0:
            dx = dz
            if HAS_SCALE:
                dx = dz * s_vec
            tl.store(dx_ptr + rows[:, None] * d_i64 + d_offs[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["n_tokens", "H", "rows_per_tile"],
    )
    def _l2_clip_bwd_dscale_partial_kernel(
        x_ptr,
        dz_ptr,
        ds_partial_ptr,
        n_tokens,
        H,
        D,
        st_x,
        rows_per_tile,
        BLOCK_D: tl.constexpr,
        ST_X_ALIGN: tl.constexpr = 1,
        D_ALIGN: tl.constexpr = 1,
    ):
        """Atomic-free two-stage ``d_scale`` reduction over token rows for each ``(tile, head)``."""
        tid = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        if D_ALIGN > 1:
            D = tl.multiple_of(D, D_ALIGN)
        d_i64 = tl.cast(D, tl.int64)
        st_x_i64 = tl.cast(st_x, tl.int64)
        if D_ALIGN > 1:
            d_i64 = tl.multiple_of(d_i64, D_ALIGN)
        if ST_X_ALIGN > 1:
            st_x_i64 = tl.multiple_of(st_x_i64, ST_X_ALIGN)
        d_mask = d_offs < D

        t_start = tl.program_id(0) * rows_per_tile
        t_end = tl.minimum(t_start + rows_per_tile, n_tokens)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for t_i in range(t_start, t_end):
            t64 = tl.cast(t_i, tl.int64)
            x = tl.load(x_ptr + t64 * st_x_i64 + h * d_i64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dz = tl.load(dz_ptr + (t64 * H + h) * d_i64 + d_offs, mask=d_mask, other=0.0)
            acc += dz * x

        tl.store(ds_partial_ptr + (tid * H + h) * d_i64 + d_offs, acc, mask=d_mask)

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _sigmoid_mul_fwd_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        n_rows,
        width,
        sx,
        sg,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused ``x * sigmoid(g)`` in fp32 registers."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        if WIDTH_ALIGN > 1:
            width = tl.multiple_of(width, WIDTH_ALIGN)
        w_i64 = tl.cast(width, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            x = tl.load(x_ptr + row * sx_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * sg_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            out = x * tl.sigmoid(g)
            tl.store(out_ptr + row * w_i64 + cols, out.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _sigmoid_mul_bwd_kernel(
        x_ptr,
        g_ptr,
        dy_ptr,
        dx_ptr,
        dg_ptr,
        n_rows,
        width,
        sx,
        sg,
        sdy,
        WRITE_DX: tl.constexpr,
        WRITE_DG: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        SDY_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused backward of ``x * sigmoid(g)`` in fp32 registers."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        if WIDTH_ALIGN > 1:
            width = tl.multiple_of(width, WIDTH_ALIGN)
        w_i64 = tl.cast(width, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        sdy_i64 = tl.cast(sdy, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        if SDY_ALIGN > 1:
            sdy_i64 = tl.multiple_of(sdy_i64, SDY_ALIGN)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(g_ptr + row * sg_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * sdy_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if WRITE_DX:
                dx = dy * sig
                tl.store(dx_ptr + row * w_i64 + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            if WRITE_DG:
                x = tl.load(x_ptr + row * sx_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                dg = dy * x * sig * (1.0 - sig)
                tl.store(dg_ptr + row * w_i64 + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _dual_rmsnorm_concat_single_pass_fwd_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        H,
        sh,
        sm,
        eps,
        inv_h,
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
    ):
        """Single-pass fused dual unweighted RMSNorm + concat for ``H <= 4096``."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        mask = offs < H
        h_base = row * sh_i64
        m_base = row * sm_i64
        out_base = row * (2 * h_i64)

        xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_m = tl.rsqrt(tl.sum(xm * xm, axis=0) * inv_h + eps)
        tl.store(rstd_m_ptr + row, rstd_m)
        if not PRENORMED_H:
            xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            rstd_h = tl.rsqrt(tl.sum(xh * xh, axis=0) * inv_h + eps)
            tl.store(rstd_h_ptr + row, rstd_h)
            tl.store(out_ptr + out_base + offs, (xh * rstd_h).to(out_ptr.dtype.element_ty), mask=mask)
        else:
            nh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0)
            tl.store(out_ptr + out_base + offs, nh.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + out_base + h_i64 + offs, (xm * rstd_m).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["write_dh", "write_dm"],
    )
    def _dual_rmsnorm_concat_single_pass_bwd_kernel(
        h_ptr,
        m_ptr,
        dcat_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        dh_ptr,
        dm_ptr,
        H,
        sh,
        sm,
        sdcat,
        inv_h,
        write_dh,
        write_dm,
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SDCAT_ALIGN: tl.constexpr = 1,
    ):
        """Single-pass backward of dual unweighted RMSNorm + concat for ``H <= 4096``."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sdcat_i64 = tl.cast(sdcat, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SDCAT_ALIGN > 1:
            sdcat_i64 = tl.multiple_of(sdcat_i64, SDCAT_ALIGN)
        mask = offs < H
        h_base = row * sh_i64
        m_base = row * sm_i64
        dcat_base = row * sdcat_i64

        if write_dh != 0:
            gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0)
            if PRENORMED_H:
                tl.store(dh_ptr + row * h_i64 + offs, gh.to(dh_ptr.dtype.element_ty), mask=mask)
            else:
                rstd_h = tl.load(rstd_h_ptr + row)
                xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                gh_f = gh.to(tl.float32)
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(gh_f * xh, axis=0) * inv_h)
                dxh = gh_f * rstd_h - coeff_h * xh
                tl.store(dh_ptr + row * h_i64 + offs, dxh.to(dh_ptr.dtype.element_ty), mask=mask)

        if write_dm != 0:
            rstd_m = tl.load(rstd_m_ptr + row)
            xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            gm = tl.load(dcat_ptr + dcat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(gm * xm, axis=0) * inv_h)
            dxm = gm * rstd_m - coeff_m * xm
            tl.store(dm_ptr + row * h_i64 + offs, dxm.to(dm_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dual_rmsnorm_concat_fwd_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        H,
        sh,
        sm,
        eps,
        inv_h,
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
    ):
        """Tiled fallback: fuse unweighted RMSNorm on ``hidden`` (or direct copy if ``PRENORMED_H``) and ``message``
        into contiguous ``[B*S, 2*H]`` in the target projection dtype for ``H > 4096``."""
        row = tl.program_id(0).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        h_base = row * sh_i64
        m_base = row * sm_i64
        out_base = row * (2 * h_i64)

        sq_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if not PRENORMED_H:
            sq_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                sq_h += xh * xh
                sq_m += xm * xm
            rstd_h = tl.rsqrt(tl.sum(sq_h, axis=0) * inv_h + eps)
            rstd_m = tl.rsqrt(tl.sum(sq_m, axis=0) * inv_h + eps)
            tl.store(rstd_h_ptr + row, rstd_h)
            tl.store(rstd_m_ptr + row, rstd_m)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_h
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_m
                tl.store(out_ptr + out_base + offs, xh.to(out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptr + out_base + h_i64 + offs, xm.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                sq_m += xm * xm
            rstd_m = tl.rsqrt(tl.sum(sq_m, axis=0) * inv_h + eps)
            tl.store(rstd_m_ptr + row, rstd_m)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                nh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0)
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_m
                tl.store(out_ptr + out_base + offs, nh.to(out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptr + out_base + h_i64 + offs, xm.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["write_dh", "write_dm"],
    )
    def _dual_rmsnorm_concat_bwd_kernel(
        h_ptr,
        m_ptr,
        dcat_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        dh_ptr,
        dm_ptr,
        H,
        sh,
        sm,
        sdcat,
        inv_h,
        write_dh,
        write_dm,
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SDCAT_ALIGN: tl.constexpr = 1,
    ):
        """Tiled backward of dual unweighted RMSNorm + concat for ``H > 4096``."""
        row = tl.program_id(0).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sdcat_i64 = tl.cast(sdcat, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SDCAT_ALIGN > 1:
            sdcat_i64 = tl.multiple_of(sdcat_i64, SDCAT_ALIGN)
        h_base = row * sh_i64
        m_base = row * sm_i64
        dcat_base = row * sdcat_i64

        if write_dh != 0:
            if PRENORMED_H:
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0)
                    tl.store(dh_ptr + row * h_i64 + offs, gh.to(dh_ptr.dtype.element_ty), mask=mask)
            else:
                rstd_h = tl.load(rstd_h_ptr + row)
                dot_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dot_h += gh * xh
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(dot_h, axis=0) * inv_h)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dxh = gh * rstd_h - coeff_h * xh
                    tl.store(dh_ptr + row * h_i64 + offs, dxh.to(dh_ptr.dtype.element_ty), mask=mask)

        if write_dm != 0:
            rstd_m = tl.load(rstd_m_ptr + row)
            dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                gm = tl.load(dcat_ptr + dcat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                dot_m += gm * xm
            coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(dot_m, axis=0) * inv_h)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                gm = tl.load(dcat_ptr + dcat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                dxm = gm * rstd_m - coeff_m * xm
                tl.store(dm_ptr + row * h_i64 + offs, dxm.to(dm_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _message_gate_mix_fwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        out_ptr,
        n_rows,
        width,
        sh,
        sm,
        sf,
        sg,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SF_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Fused ``(1 - tanh(f_logits)) * h + tanh(g_logits) * m`` writing fp32 output."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        w_i64 = tl.cast(width, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sf_i64 = tl.cast(sf, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SF_ALIGN > 1:
            sf_i64 = tl.multiple_of(sf_i64, SF_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            h = tl.load(h_ptr + row * sh_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + row * sm_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            f = _tanh_f32(tl.load(f_ptr + row * sf_i64 + cols, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            g = _tanh_f32(tl.load(g_ptr + row * sg_i64 + cols, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            out = (1.0 - f) * h + g * m
            tl.store(out_ptr + row * w_i64 + cols, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "write_dh",
            "write_dm",
            "write_df",
            "write_dg",
        ],
    )
    def _message_gate_mix_bwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        dy_ptr,
        dh_ptr,
        dm_ptr,
        df_ptr,
        dg_ptr,
        n_rows,
        width,
        sh,
        sm,
        sf,
        sg,
        sdy,
        write_dh,
        write_dm,
        write_df,
        write_dg,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SF_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        SDY_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Fused backward of ``(1 - tanh(f_logits)) * h + tanh(g_logits) * m``."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        w_i64 = tl.cast(width, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sf_i64 = tl.cast(sf, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        sdy_i64 = tl.cast(sdy, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SF_ALIGN > 1:
            sf_i64 = tl.multiple_of(sf_i64, SF_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        if SDY_ALIGN > 1:
            sdy_i64 = tl.multiple_of(sdy_i64, SDY_ALIGN)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            dy = tl.load(dy_ptr + row * sdy_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            if (write_dh != 0) | (write_df != 0):
                f = _tanh_f32(tl.load(f_ptr + row * sf_i64 + cols, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
                if write_dh != 0:
                    dh = dy * (1.0 - f)
                    tl.store(dh_ptr + row * w_i64 + cols, dh.to(dh_ptr.dtype.element_ty), mask=mask)
                if write_df != 0:
                    h = tl.load(h_ptr + row * sh_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                    df = -dy * h * (1.0 - f * f)
                    tl.store(df_ptr + row * w_i64 + cols, df.to(df_ptr.dtype.element_ty), mask=mask)
            if (write_dm != 0) | (write_dg != 0):
                g = _tanh_f32(tl.load(g_ptr + row * sg_i64 + cols, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
                if write_dm != 0:
                    dm = dy * g
                    tl.store(dm_ptr + row * w_i64 + cols, dm.to(dm_ptr.dtype.element_ty), mask=mask)
                if write_dg != 0:
                    m = tl.load(m_ptr + row * sm_i64 + cols, mask=mask, other=0.0).to(tl.float32)
                    dg = dy * m * (1.0 - g * g)
                    tl.store(dg_ptr + row * w_i64 + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _message_gate_mix_rmsnorm_single_pass_fwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        H,
        sh,
        sm,
        sf,
        sg,
        eps,
        inv_h,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SF_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-pass fused ``RMSNorm((1 - tanh(f)) * h + tanh(g) * m, w, eps).to(out_dtype)`` for ``H <= 4096``."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sf_i64 = tl.cast(sf, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SF_ALIGN > 1:
            sf_i64 = tl.multiple_of(sf_i64, SF_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        mask = offs < H
        h = tl.load(h_ptr + row * sh_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * sm_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        f = _tanh_f32(tl.load(f_ptr + row * sf_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        g = _tanh_f32(tl.load(g_ptr + row * sg_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        mixed = (1.0 - f) * h + g * m
        rstd = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * inv_h + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = mixed * rstd * w
        tl.store(out_ptr + row * h_i64 + offs, out.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["write_dh", "write_dm", "write_df", "write_dg", "write_dw"],
    )
    def _message_gate_mix_rmsnorm_single_pass_bwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dh_ptr,
        dm_ptr,
        df_ptr,
        dg_ptr,
        dw_row_ptr,
        H,
        sh,
        sm,
        sf,
        sg,
        sdy,
        inv_h,
        write_dh,
        write_dm,
        write_df,
        write_dg,
        write_dw,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_ALIGN: tl.constexpr = 1,
        SM_ALIGN: tl.constexpr = 1,
        SF_ALIGN: tl.constexpr = 1,
        SG_ALIGN: tl.constexpr = 1,
        SDY_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-pass backward of fused message-gate mix + Gemma-mode RMSNorm + cast for ``H <= 4096``."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sh_i64 = tl.cast(sh, tl.int64)
        sm_i64 = tl.cast(sm, tl.int64)
        sf_i64 = tl.cast(sf, tl.int64)
        sg_i64 = tl.cast(sg, tl.int64)
        sdy_i64 = tl.cast(sdy, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_ALIGN > 1:
            sh_i64 = tl.multiple_of(sh_i64, SH_ALIGN)
        if SM_ALIGN > 1:
            sm_i64 = tl.multiple_of(sm_i64, SM_ALIGN)
        if SF_ALIGN > 1:
            sf_i64 = tl.multiple_of(sf_i64, SF_ALIGN)
        if SG_ALIGN > 1:
            sg_i64 = tl.multiple_of(sg_i64, SG_ALIGN)
        if SDY_ALIGN > 1:
            sdy_i64 = tl.multiple_of(sdy_i64, SDY_ALIGN)
        mask = offs < H
        h = tl.load(h_ptr + row * sh_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * sm_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        f = _tanh_f32(tl.load(f_ptr + row * sf_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        g = _tanh_f32(tl.load(g_ptr + row * sg_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        mixed = (1.0 - f) * h + g * m
        rstd = tl.load(rstd_ptr + row)
        dy = tl.load(dy_ptr + row * sdy_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        if write_dw != 0:
            tl.store(dw_row_ptr + row * h_i64 + offs, dy * (mixed * rstd), mask=mask)
        if (write_dh != 0) | (write_dm != 0) | (write_df != 0) | (write_dg != 0):
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            gw = dy * w
            coeff = (rstd * rstd * rstd) * (tl.sum(gw * mixed, axis=0) * inv_h)
            d_mixed = gw * rstd - coeff * mixed
            if write_dh != 0:
                tl.store(dh_ptr + row * h_i64 + offs, (d_mixed * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
            if write_dm != 0:
                tl.store(dm_ptr + row * h_i64 + offs, (d_mixed * g).to(dm_ptr.dtype.element_ty), mask=mask)
            if write_df != 0:
                tl.store(
                    df_ptr + row * h_i64 + offs, (-d_mixed * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask
                )
            if write_dg != 0:
                tl.store(
                    dg_ptr + row * h_i64 + offs, (d_mixed * m * (1.0 - g * g)).to(dg_ptr.dtype.element_ty), mask=mask
                )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["Q"],
    )
    def _rmsnorm_cast_single_pass_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        H,
        Q,
        sx,
        eps,
        inv_h,
        HAS_WEIGHT: tl.constexpr,
        MULTI_Q_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-pass Gemma-mode RMSNorm + cast directly into ``out_ptr.dtype`` for ``H <= 4096``."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        mask = offs < H
        x = tl.load(x_ptr + row * sx_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_h + eps)
        tl.store(rstd_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            if MULTI_Q_WEIGHT:
                qi = row % Q
                w = tl.load(w_ptr + qi * h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(out_ptr + row * h_i64 + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["Q", "write_dx", "write_dw"],
    )
    def _rmsnorm_cast_single_pass_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_row_ptr,
        H,
        Q,
        sx,
        sdy,
        inv_h,
        write_dx,
        write_dw,
        HAS_WEIGHT: tl.constexpr,
        MULTI_Q_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
        SDY_ALIGN: tl.constexpr = 1,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-pass backward of Gemma-mode RMSNorm + cast for ``H <= 4096``."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        h_i64 = tl.cast(H, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        sdy_i64 = tl.cast(sdy, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        if SDY_ALIGN > 1:
            sdy_i64 = tl.multiple_of(sdy_i64, SDY_ALIGN)
        mask = offs < H
        x = tl.load(x_ptr + row * sx_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * sdy_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        if HAS_WEIGHT and write_dw != 0:
            tl.store(dw_row_ptr + row * h_i64 + offs, dy * (x * rstd), mask=mask)
        if write_dx != 0:
            if HAS_WEIGHT:
                if MULTI_Q_WEIGHT:
                    qi = row % Q
                    w = tl.load(w_ptr + qi * h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g = dy * w
            else:
                g = dy
            coeff = (rstd * rstd * rstd) * (tl.sum(g * x, axis=0) * inv_h)
            dx = g * rstd - coeff * x
            tl.store(dx_ptr + row * h_i64 + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=["Q"],
    )
    def _rmsnorm_cast_tiled_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        H,
        Q,
        sx,
        eps,
        inv_h,
        HAS_WEIGHT: tl.constexpr,
        MULTI_Q_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
    ):
        """Tiled Gemma-mode RMSNorm + cast for ``H > 4096``."""
        row = tl.program_id(0).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        x_base = row * sx_i64
        sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
            x = tl.load(x_ptr + x_base + offs, mask=offs < H, other=0.0).to(tl.float32)
            sq += x * x
        rstd = tl.rsqrt(tl.sum(sq, axis=0) * inv_h + eps)
        tl.store(rstd_ptr + row, rstd)
        w_base = (row % Q) * h_i64 if (HAS_WEIGHT and MULTI_Q_WEIGHT) else 0
        for h0 in range(0, H, BLOCK_H):
            offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
            mask = offs < H
            y = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd
            if HAS_WEIGHT:
                w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                y = y * w
            tl.store(out_ptr + row * h_i64 + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["Q", "write_dx", "write_dw"],
    )
    def _rmsnorm_cast_tiled_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_row_ptr,
        H,
        Q,
        sx,
        sdy,
        inv_h,
        write_dx,
        write_dw,
        HAS_WEIGHT: tl.constexpr,
        MULTI_Q_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SX_ALIGN: tl.constexpr = 1,
        SDY_ALIGN: tl.constexpr = 1,
    ):
        """Tiled backward of Gemma-mode RMSNorm + cast for ``H > 4096``."""
        row = tl.program_id(0).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sx_i64 = tl.cast(sx, tl.int64)
        sdy_i64 = tl.cast(sdy, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SX_ALIGN > 1:
            sx_i64 = tl.multiple_of(sx_i64, SX_ALIGN)
        if SDY_ALIGN > 1:
            sdy_i64 = tl.multiple_of(sdy_i64, SDY_ALIGN)
        x_base = row * sx_i64
        dy_base = row * sdy_i64
        rstd = tl.load(rstd_ptr + row)
        w_base = (row % Q) * h_i64 if (HAS_WEIGHT and MULTI_Q_WEIGHT) else 0

        dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if write_dx != 0:
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                    g = dy * w
                else:
                    g = dy
                dot_acc += g * x
        coeff = (rstd * rstd * rstd) * (tl.sum(dot_acc, axis=0) * inv_h)

        for h0 in range(0, H, BLOCK_H):
            offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
            mask = offs < H
            x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT and write_dw != 0:
                tl.store(dw_row_ptr + row * h_i64 + offs, dy * (x * rstd), mask=mask)
            if write_dx != 0:
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                    g = dy * w
                else:
                    g = dy
                dx = g * rstd - coeff * x
                tl.store(dx_ptr + row * h_i64 + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_elements"],
    )
    def _add_cast_fwd_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Vectorized ``(a.float() + b.float()).to(out_ptr.dtype)``."""
        offs = tl.max_contiguous(tl.multiple_of(tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK), BLOCK), BLOCK)
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (a + b).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_elements", "write_da", "write_db"],
    )
    def _dual_cast_bwd_kernel(
        dy_ptr,
        da_ptr,
        db_ptr,
        n_elements,
        write_da,
        write_db,
        BLOCK: tl.constexpr,
    ):
        """Single-read backward casting ``dy`` to ``da`` and ``db`` in one pass."""
        offs = tl.max_contiguous(tl.multiple_of(tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK), BLOCK), BLOCK)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0)
        if write_da != 0:
            tl.store(da_ptr + offs, dy.to(da_ptr.dtype.element_ty), mask=mask)
        if write_db != 0:
            tl.store(db_ptr + offs, dy.to(db_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_dual_rmsnorm_concat_fwd_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        eps,
        inv_h,
        SHARED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
    ):
        """Fused 3-way (Q, K, V) dual unweighted RMSNorm + concat into contiguous ``[3, n_rows, 2*H]`` for
        ``H <= 4096``. When ``SHARED_H`` is True (sliding loop layers), normalizes ``h`` once in registers."""
        row = tl.program_id(0).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        out_st = h_i64 * 2
        out_sg = n_i64 * out_st
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        mask = offs < H

        if SHARED_H:
            xh = tl.load(h_ptr + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            rstd_h = tl.rsqrt(tl.sum(xh * xh, axis=0) * inv_h + eps)
            tl.store(rstd_h_ptr + row, rstd_h)
            nh_out = (xh * rstd_h).to(out_ptr.dtype.element_ty)
            for g in tl.static_range(3):
                xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_m = tl.rsqrt(tl.sum(xm * xm, axis=0) * inv_h + eps)
                tl.store(rstd_m_ptr + g * n_i64 + row, rstd_m)
                out_base = g * out_sg + row * out_st
                tl.store(out_ptr + out_base + offs, nh_out, mask=mask)
                tl.store(out_ptr + out_base + h_i64 + offs, (xm * rstd_m).to(out_ptr.dtype.element_ty), mask=mask)
        else:
            for g in tl.static_range(3):
                xh = tl.load(h_ptr + g * sh_g_i64 + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_h = tl.rsqrt(tl.sum(xh * xh, axis=0) * inv_h + eps)
                tl.store(rstd_h_ptr + g * n_i64 + row, rstd_h)
                xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_m = tl.rsqrt(tl.sum(xm * xm, axis=0) * inv_h + eps)
                tl.store(rstd_m_ptr + g * n_i64 + row, rstd_m)
                out_base = g * out_sg + row * out_st
                tl.store(out_ptr + out_base + offs, (xh * rstd_h).to(out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptr + out_base + h_i64 + offs, (xm * rstd_m).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_mix_rmsnorm_fwd_kernel(
        h_ptr,
        m_ptr,
        fg_ptr,
        w_ptr,
        out_ptr,
        rstd_out_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        norm_eps,
        inv_h,
        SHARED_H: tl.constexpr,
        MULTI_W: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Fused 3-way (Q, K, V) message-gate mix + Gemma-mode RMSNorm + cast over contiguous ``fg [3, n_rows, 2*H]``."""
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        if H_ALIGN > 1:
            H = tl.multiple_of(H, H_ALIGN)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        fg_base = g * (n_i64 * (h_i64 * 2)) + row * (h_i64 * 2)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        mask = offs < H

        h_base = row * sh_t_i64 if SHARED_H else (g * sh_g_i64 + row * sh_t_i64)
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
        f = _tanh_f32(tl.load(fg_ptr + fg_base + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        mg = _tanh_f32(tl.load(fg_ptr + fg_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
        mixed = (1.0 - f) * h + mg * m
        rstd = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * inv_h + norm_eps)
        tl.store(rstd_out_ptr + g * n_i64 + row, rstd)
        w_base = g * h_i64 if MULTI_W else 0
        w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
        out = mixed * rstd * w
        tl.store(out_ptr + (g * n_i64 + row) * h_i64 + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_mix_rmsnorm_bwd_kernel(
        h_ptr,
        m_ptr,
        fg_ptr,
        w_ptr,
        dy_ptr,
        rstd_out_ptr,
        dh_mix_ptr,
        dm_mix_ptr,
        dfg_ptr,
        dw_row_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        sdy_g,
        sdy_t,
        inv_h,
        WRITE_DH: tl.constexpr,
        WRITE_DM: tl.constexpr,
        WRITE_DFG: tl.constexpr,
        WRITE_DW: tl.constexpr,
        SHARED_H: tl.constexpr,
        MULTI_W: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
        SDY_G_ALIGN: tl.constexpr = 1,
        SDY_T_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Single-pass backward of 3-way message-gate mix + RMSNorm for ``H <= 1024`` (zero register spilling)."""
        row = tl.program_id(0).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        if H_ALIGN > 1:
            H = tl.multiple_of(H, H_ALIGN)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        sdy_g_i64 = tl.cast(sdy_g, tl.int64)
        sdy_t_i64 = tl.cast(sdy_t, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        if SDY_G_ALIGN > 1:
            sdy_g_i64 = tl.multiple_of(sdy_g_i64, SDY_G_ALIGN)
        if SDY_T_ALIGN > 1:
            sdy_t_i64 = tl.multiple_of(sdy_t_i64, SDY_T_ALIGN)
        fg_st = h_i64 * 2
        fg_sg = n_i64 * fg_st
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        mask = offs < H

        if SHARED_H:
            h = tl.load(h_ptr + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            dh_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            w_shared = (
                tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if not MULTI_W
                else tl.zeros((BLOCK_H,), dtype=tl.float32)
            )
            for g in tl.static_range(3):
                m = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                fg_base = g * fg_sg + row * fg_st
                f = _tanh_f32(tl.load(fg_ptr + fg_base + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
                mg = _tanh_f32(
                    tl.load(fg_ptr + fg_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH
                )
                mixed = (1.0 - f) * h + mg * m
                rstd = tl.load(rstd_out_ptr + g * n_i64 + row)
                dy = tl.load(dy_ptr + g * sdy_g_i64 + row * sdy_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                if WRITE_DW:
                    dw_term = dy * (mixed * rstd)
                    if MULTI_W:
                        tl.store(dw_row_ptr + (g * n_i64 + row) * h_i64 + offs, dw_term, mask=mask)
                    else:
                        dw_acc += dw_term
                if WRITE_DH or WRITE_DM or WRITE_DFG:
                    w = tl.load(w_ptr + g * h_i64 + offs, mask=mask, other=0.0).to(tl.float32) if MULTI_W else w_shared
                    gw = dy * w
                    coeff = (rstd * rstd * rstd) * (tl.sum(gw * mixed, axis=0) * inv_h)
                    d_mixed = gw * rstd - coeff * mixed
                    if WRITE_DH:
                        dh_acc += d_mixed * (1.0 - f)
                    if WRITE_DM:
                        tl.store(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, d_mixed * mg, mask=mask)
                    if WRITE_DFG:
                        tl.store(
                            dfg_ptr + fg_base + offs,
                            (-d_mixed * h * (1.0 - f * f)).to(dfg_ptr.dtype.element_ty),
                            mask=mask,
                        )
                        tl.store(
                            dfg_ptr + fg_base + h_i64 + offs,
                            (d_mixed * m * (1.0 - mg * mg)).to(dfg_ptr.dtype.element_ty),
                            mask=mask,
                        )
            if WRITE_DH:
                tl.store(dh_mix_ptr + row * h_i64 + offs, dh_acc, mask=mask)
            if (not MULTI_W) and WRITE_DW:
                tl.store(dw_row_ptr + row * h_i64 + offs, dw_acc, mask=mask)
        else:
            g = tl.program_id(1).to(tl.int64)
            h = tl.load(h_ptr + g * sh_g_i64 + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            fg_base = g * fg_sg + row * fg_st
            f = _tanh_f32(tl.load(fg_ptr + fg_base + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            mg = _tanh_f32(tl.load(fg_ptr + fg_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            mixed = (1.0 - f) * h + mg * m
            rstd = tl.load(rstd_out_ptr + g * n_i64 + row)
            dy = tl.load(dy_ptr + g * sdy_g_i64 + row * sdy_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
            if WRITE_DW:
                tl.store(dw_row_ptr + (g * n_i64 + row) * h_i64 + offs, dy * (mixed * rstd), mask=mask)
            if WRITE_DH or WRITE_DM or WRITE_DFG:
                w_base = g * h_i64 if MULTI_W else 0
                w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                gw = dy * w
                coeff = (rstd * rstd * rstd) * (tl.sum(gw * mixed, axis=0) * inv_h)
                d_mixed = gw * rstd - coeff * mixed
                if WRITE_DH:
                    tl.store(dh_mix_ptr + (g * n_i64 + row) * h_i64 + offs, d_mixed * (1.0 - f), mask=mask)
                if WRITE_DM:
                    tl.store(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, d_mixed * mg, mask=mask)
                if WRITE_DFG:
                    tl.store(
                        dfg_ptr + fg_base + offs,
                        (-d_mixed * h * (1.0 - f * f)).to(dfg_ptr.dtype.element_ty),
                        mask=mask,
                    )
                    tl.store(
                        dfg_ptr + fg_base + h_i64 + offs,
                        (d_mixed * m * (1.0 - mg * mg)).to(dfg_ptr.dtype.element_ty),
                        mask=mask,
                    )

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_mix_rmsnorm_bwd_tiled_kernel(
        h_ptr,
        m_ptr,
        fg_ptr,
        w_ptr,
        dy_ptr,
        rstd_out_ptr,
        dh_mix_3d_ptr,
        dm_mix_ptr,
        dfg_ptr,
        dw_row_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        sdy_g,
        sdy_t,
        inv_h,
        WRITE_DH: tl.constexpr,
        WRITE_DM: tl.constexpr,
        WRITE_DFG: tl.constexpr,
        WRITE_DW: tl.constexpr,
        SHARED_H: tl.constexpr,
        MULTI_W: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
        SDY_G_ALIGN: tl.constexpr = 1,
        SDY_T_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Zero-spill tiled 3-way mix + RMSNorm backward over ``grid=(n_rows, 3)`` for ``H > 1024``: keeps live
        register footprint under 16 KiB/CTA (512-wide slabs, 4 warps) and hoists the reduction out of the H loop."""
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        if H_ALIGN > 1:
            H = tl.multiple_of(H, H_ALIGN)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        sdy_g_i64 = tl.cast(sdy_g, tl.int64)
        sdy_t_i64 = tl.cast(sdy_t, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        if SDY_G_ALIGN > 1:
            sdy_g_i64 = tl.multiple_of(sdy_g_i64, SDY_G_ALIGN)
        if SDY_T_ALIGN > 1:
            sdy_t_i64 = tl.multiple_of(sdy_t_i64, SDY_T_ALIGN)
        fg_st = h_i64 * 2
        fg_sg = n_i64 * fg_st
        fg_base = g * fg_sg + row * fg_st
        h_base = row * sh_t_i64 if SHARED_H else (g * sh_g_i64 + row * sh_t_i64)
        m_base = row * sm_t_i64 + g * sm_g_i64
        dy_base = g * sdy_g_i64 + row * sdy_t_i64
        w_base = g * h_i64 if MULTI_W else 0
        rstd = tl.load(rstd_out_ptr + g * n_i64 + row)

        dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
            mask = offs < H
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            f = _tanh_f32(tl.load(fg_ptr + fg_base + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            mg = _tanh_f32(tl.load(fg_ptr + fg_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
            mixed = (1.0 - f) * h + mg * m
            dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            if WRITE_DW:
                tl.store(dw_row_ptr + (g * n_i64 + row) * h_i64 + offs, dy * (mixed * rstd), mask=mask)
            if WRITE_DH or WRITE_DM or WRITE_DFG:
                w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                dot_acc += dy * w * mixed

        if WRITE_DH or WRITE_DM or WRITE_DFG:
            coeff = (rstd * rstd * rstd) * (tl.sum(dot_acc, axis=0) * inv_h)
            for h0 in range(0, H, BLOCK_H):
                offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                mask = offs < H
                h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                f = _tanh_f32(tl.load(fg_ptr + fg_base + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH)
                mg = _tanh_f32(
                    tl.load(fg_ptr + fg_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32), USE_PTX_TANH
                )
                mixed = (1.0 - f) * h + mg * m
                dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                d_mixed = (dy * w) * rstd - coeff * mixed
                if WRITE_DH:
                    tl.store(dh_mix_3d_ptr + (g * n_i64 + row) * h_i64 + offs, d_mixed * (1.0 - f), mask=mask)
                if WRITE_DM:
                    tl.store(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, d_mixed * mg, mask=mask)
                if WRITE_DFG:
                    tl.store(
                        dfg_ptr + fg_base + offs,
                        (-d_mixed * h * (1.0 - f * f)).to(dfg_ptr.dtype.element_ty),
                        mask=mask,
                    )
                    tl.store(
                        dfg_ptr + fg_base + h_i64 + offs,
                        (d_mixed * m * (1.0 - mg * mg)).to(dfg_ptr.dtype.element_ty),
                        mask=mask,
                    )

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_dual_rmsnorm_concat_bwd_add_kernel(
        h_ptr,
        m_ptr,
        dcat_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        dh_mix_ptr,
        dm_mix_ptr,
        dh_out_ptr,
        dm_out_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        inv_h,
        WRITE_DH: tl.constexpr,
        WRITE_DM: tl.constexpr,
        SHARED_H: tl.constexpr,
        DH_MIX_3D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
    ):
        """Fused 3-way dual-RMSNorm backward + fp32 accumulation onto ``(dh_mix, dm_mix)`` + cast to input dtypes.
        When ``SHARED_H`` and ``DH_MIX_3D``, reduces ``dh_mix_3d[0..2]`` in registers alongside ``gh_0 + gh_1 + gh_2``."""
        row = tl.program_id(0).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        cat_st = h_i64 * 2
        cat_sg = n_i64 * cat_st
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
        mask = offs < H

        if SHARED_H:
            if WRITE_DH:
                xh = tl.load(h_ptr + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_h = tl.load(rstd_h_ptr + row)
                gh = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for g in tl.static_range(3):
                    gh += tl.load(dcat_ptr + g * cat_sg + row * cat_st + offs, mask=mask, other=0.0).to(tl.float32)
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(gh * xh, axis=0) * inv_h)
                dxh = gh * rstd_h - coeff_h * xh
                if DH_MIX_3D:
                    dh_mix = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for g in tl.static_range(3):
                        dh_mix += tl.load(dh_mix_ptr + (g * n_i64 + row) * h_i64 + offs, mask=mask, other=0.0)
                else:
                    dh_mix = tl.load(dh_mix_ptr + row * h_i64 + offs, mask=mask, other=0.0)
                tl.store(dh_out_ptr + row * h_i64 + offs, (dh_mix + dxh).to(dh_out_ptr.dtype.element_ty), mask=mask)
            if WRITE_DM:
                for g in tl.static_range(3):
                    xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gm = tl.load(dcat_ptr + g * cat_sg + row * cat_st + h_i64 + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    rstd_m = tl.load(rstd_m_ptr + g * n_i64 + row)
                    coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(gm * xm, axis=0) * inv_h)
                    dxm = gm * rstd_m - coeff_m * xm
                    dm_mix = tl.load(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, mask=mask, other=0.0)
                    tl.store(
                        dm_out_ptr + (row * 3 + g) * h_i64 + offs,
                        (dm_mix + dxm).to(dm_out_ptr.dtype.element_ty),
                        mask=mask,
                    )
        else:
            g = tl.program_id(1).to(tl.int64)
            cat_base = g * cat_sg + row * cat_st
            if WRITE_DH:
                xh = tl.load(h_ptr + g * sh_g_i64 + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                gh = tl.load(dcat_ptr + cat_base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_h = tl.load(rstd_h_ptr + g * n_i64 + row)
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(gh * xh, axis=0) * inv_h)
                dxh = gh * rstd_h - coeff_h * xh
                dh_mix = tl.load(dh_mix_ptr + (g * n_i64 + row) * h_i64 + offs, mask=mask, other=0.0)
                tl.store(
                    dh_out_ptr + (g * n_i64 + row) * h_i64 + offs,
                    (dh_mix + dxh).to(dh_out_ptr.dtype.element_ty),
                    mask=mask,
                )
            if WRITE_DM:
                xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                gm = tl.load(dcat_ptr + cat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_m = tl.load(rstd_m_ptr + g * n_i64 + row)
                coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(gm * xm, axis=0) * inv_h)
                dxm = gm * rstd_m - coeff_m * xm
                dm_mix = tl.load(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, mask=mask, other=0.0)
                tl.store(
                    dm_out_ptr + (row * 3 + g) * h_i64 + offs,
                    (dm_mix + dxm).to(dm_out_ptr.dtype.element_ty),
                    mask=mask,
                )

    @triton.jit(
        do_not_specialize=["n_rows"],
    )
    def _qkv_dual_rmsnorm_concat_bwd_add_tiled_kernel(
        h_ptr,
        m_ptr,
        dcat_ptr,
        rstd_h_ptr,
        rstd_m_ptr,
        dh_mix_3d_ptr,
        dm_mix_ptr,
        dh_out_ptr,
        dm_out_ptr,
        n_rows,
        H,
        sh_g,
        sh_t,
        sm_t,
        sm_g,
        inv_h,
        WRITE_DH: tl.constexpr,
        WRITE_DM: tl.constexpr,
        SHARED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGN: tl.constexpr = 1,
        SH_G_ALIGN: tl.constexpr = 1,
        SH_T_ALIGN: tl.constexpr = 1,
        SM_T_ALIGN: tl.constexpr = 1,
        SM_G_ALIGN: tl.constexpr = 1,
    ):
        """Zero-spill tiled 3-way dual-RMSNorm backward + fp32 sum for ``H > 1024`` (512-wide slabs, 4 warps)."""
        row = tl.program_id(0).to(tl.int64)
        n_i64 = tl.cast(n_rows, tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        sh_g_i64 = tl.cast(sh_g, tl.int64)
        sh_t_i64 = tl.cast(sh_t, tl.int64)
        sm_t_i64 = tl.cast(sm_t, tl.int64)
        sm_g_i64 = tl.cast(sm_g, tl.int64)
        if H_ALIGN > 1:
            h_i64 = tl.multiple_of(h_i64, H_ALIGN)
        if SH_G_ALIGN > 1:
            sh_g_i64 = tl.multiple_of(sh_g_i64, SH_G_ALIGN)
        if SH_T_ALIGN > 1:
            sh_t_i64 = tl.multiple_of(sh_t_i64, SH_T_ALIGN)
        if SM_T_ALIGN > 1:
            sm_t_i64 = tl.multiple_of(sm_t_i64, SM_T_ALIGN)
        if SM_G_ALIGN > 1:
            sm_g_i64 = tl.multiple_of(sm_g_i64, SM_G_ALIGN)
        cat_st = h_i64 * 2
        cat_sg = n_i64 * cat_st

        if SHARED_H:
            if WRITE_DH:
                rstd_h = tl.load(rstd_h_ptr + row)
                dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for g in tl.static_range(3):
                        gh += tl.load(dcat_ptr + g * cat_sg + row * cat_st + offs, mask=mask, other=0.0).to(tl.float32)
                    dot_acc += gh * xh
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(dot_acc, axis=0) * inv_h)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    dh_mix = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for g in tl.static_range(3):
                        gh += tl.load(dcat_ptr + g * cat_sg + row * cat_st + offs, mask=mask, other=0.0).to(tl.float32)
                        dh_mix += tl.load(dh_mix_3d_ptr + (g * n_i64 + row) * h_i64 + offs, mask=mask, other=0.0)
                    dxh = gh * rstd_h - coeff_h * xh
                    tl.store(
                        dh_out_ptr + row * h_i64 + offs, (dh_mix + dxh).to(dh_out_ptr.dtype.element_ty), mask=mask
                    )
            if WRITE_DM:
                for g in tl.static_range(3):
                    rstd_m = tl.load(rstd_m_ptr + g * n_i64 + row)
                    dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
                    for h0 in range(0, H, BLOCK_H):
                        offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                        mask = offs < H
                        xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                        gm = tl.load(dcat_ptr + g * cat_sg + row * cat_st + h_i64 + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        dot_m += gm * xm
                    coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(dot_m, axis=0) * inv_h)
                    for h0 in range(0, H, BLOCK_H):
                        offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                        mask = offs < H
                        xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                        gm = tl.load(dcat_ptr + g * cat_sg + row * cat_st + h_i64 + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        dxm = gm * rstd_m - coeff_m * xm
                        dm_mix = tl.load(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, mask=mask, other=0.0)
                        tl.store(
                            dm_out_ptr + (row * 3 + g) * h_i64 + offs,
                            (dm_mix + dxm).to(dm_out_ptr.dtype.element_ty),
                            mask=mask,
                        )
        else:
            g = tl.program_id(1).to(tl.int64)
            cat_base = g * cat_sg + row * cat_st
            if WRITE_DH:
                rstd_h = tl.load(rstd_h_ptr + g * n_i64 + row)
                dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + g * sh_g_i64 + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + cat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dot_acc += gh * xh
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(dot_acc, axis=0) * inv_h)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + g * sh_g_i64 + row * sh_t_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + cat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dxh = gh * rstd_h - coeff_h * xh
                    dh_mix = tl.load(dh_mix_3d_ptr + (g * n_i64 + row) * h_i64 + offs, mask=mask, other=0.0)
                    tl.store(
                        dh_out_ptr + (g * n_i64 + row) * h_i64 + offs,
                        (dh_mix + dxh).to(dh_out_ptr.dtype.element_ty),
                        mask=mask,
                    )
            if WRITE_DM:
                rstd_m = tl.load(rstd_m_ptr + g * n_i64 + row)
                dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gm = tl.load(dcat_ptr + cat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    dot_m += gm * xm
                coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(dot_m, axis=0) * inv_h)
                for h0 in range(0, H, BLOCK_H):
                    offs = tl.max_contiguous(tl.multiple_of(h0 + tl.arange(0, BLOCK_H), BLOCK_H), BLOCK_H)
                    mask = offs < H
                    xm = tl.load(m_ptr + row * sm_t_i64 + g * sm_g_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    gm = tl.load(dcat_ptr + cat_base + h_i64 + offs, mask=mask, other=0.0).to(tl.float32)
                    dxm = gm * rstd_m - coeff_m * xm
                    dm_mix = tl.load(dm_mix_ptr + (row * 3 + g) * h_i64 + offs, mask=mask, other=0.0)
                    tl.store(
                        dm_out_ptr + (row * 3 + g) * h_i64 + offs,
                        (dm_mix + dxm).to(dm_out_ptr.dtype.element_ty),
                        mask=mask,
                    )


class _Inkling2L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        pos_i32: torch.Tensor | None,
        threshold: float,
        alpha: float,
        n_floor: float,
        sp_b: int,
    ) -> torch.Tensor:
        x, st_x = _as_strided_4d_heads(hidden_states)
        s = None if scale is None else scale.contiguous()
        b_size, seq_len, num_heads, head_dim = x.shape
        n_rows = b_size * seq_len * num_heads
        out = torch.empty((b_size, seq_len, num_heads, head_dim), device=x.device, dtype=x.dtype)

        if n_rows > 0 and head_dim > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            rows = 32 if block_d <= 32 else 8
            has_scale = s is not None
            has_log = pos_i32 is not None and alpha != 0.0
            s_arg = s if s is not None else x
            p_arg = pos_i32 if pos_i32 is not None else x
            use_pdl = triton_pdl_enabled(x.device)
            _l2_clip_fwd_kernel[(triton.cdiv(n_rows, rows),)](
                x,
                s_arg,
                p_arg,
                out,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                st_x,
                sp_b,
                float(threshold),
                float(alpha),
                1.0 / float(n_floor),
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                BLOCK_D=block_d,
                ROWS=rows,
                ST_X_ALIGN=_align_hint(st_x),
                D_ALIGN=_align_hint(head_dim),
                USE_PDL=use_pdl,
                num_warps=4,
                **pdl_launch_kwargs(use_pdl),
            )

        ctx.save_for_backward(x, s, pos_i32)
        ctx.threshold = float(threshold)
        ctx.alpha = float(alpha)
        ctx.n_floor = float(n_floor)
        ctx.st_x = st_x
        ctx.sp_b = sp_b
        ctx.scale_dtype = None if scale is None else scale.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_s = ctx.needs_input_grad[:2]
        if not (needs_x or needs_s):
            return None, None, None, None, None, None, None

        x, s, pos_i32 = ctx.saved_tensors
        b_size, seq_len, num_heads, head_dim = x.shape
        n_rows = b_size * seq_len * num_heads
        device = x.device

        dx = torch.empty((b_size, seq_len, num_heads, head_dim), device=device, dtype=x.dtype) if needs_x else None
        ds = None
        if n_rows == 0 or head_dim == 0:
            if needs_s and s is not None:
                ds = torch.zeros((num_heads, head_dim), device=device, dtype=ctx.scale_dtype)
            return dx, ds, None, None, None, None, None

        dy = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        has_scale = s is not None
        has_log = pos_i32 is not None and ctx.alpha != 0.0
        needs_dscale = bool(needs_s and has_scale)
        dz_buf = torch.empty((n_rows, head_dim), device=device, dtype=torch.float32) if needs_dscale else None

        block_d = max(16, triton.next_power_of_2(head_dim))
        rows = 32 if block_d <= 32 else 8
        s_arg = s if s is not None else x
        p_arg = pos_i32 if pos_i32 is not None else x
        dx_arg = dx if dx is not None else x
        dz_arg = dz_buf if dz_buf is not None else dy
        use_pdl = triton_pdl_enabled(x.device)
        _l2_clip_bwd_dx_kernel[(triton.cdiv(n_rows, rows),)](
            x,
            s_arg,
            p_arg,
            dy,
            dx_arg,
            dz_arg,
            n_rows,
            seq_len,
            num_heads,
            head_dim,
            ctx.st_x,
            ctx.sp_b,
            ctx.threshold,
            ctx.alpha,
            1.0 / ctx.n_floor,
            int(needs_x),
            int(needs_dscale),
            HAS_SCALE=has_scale,
            HAS_LOG_SCALE=has_log,
            BLOCK_D=block_d,
            ROWS=rows,
            ST_X_ALIGN=_align_hint(ctx.st_x),
            D_ALIGN=_align_hint(head_dim),
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl_launch_kwargs(use_pdl),
        )

        if needs_dscale:
            n_tokens = b_size * seq_len
            num_tiles = min(max(1, triton.cdiv(n_tokens, _DS_MIN_ROWS_PER_TILE)), _DS_MAX_TILES)
            rows_per_tile = triton.cdiv(n_tokens, num_tiles)
            ds_partial = torch.empty((num_tiles, num_heads, head_dim), device=device, dtype=torch.float32)
            _l2_clip_bwd_dscale_partial_kernel[(num_tiles, num_heads)](
                x,
                dz_buf,
                ds_partial,
                n_tokens,
                num_heads,
                head_dim,
                ctx.st_x,
                rows_per_tile,
                BLOCK_D=block_d,
                ST_X_ALIGN=_align_hint(ctx.st_x),
                D_ALIGN=_align_hint(head_dim),
                num_warps=4,
            )
            ds = ds_partial.sum(dim=0).to(ctx.scale_dtype)

        return dx, ds, None, None, None, None, None


class _Inkling2SigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        shape = attn_output.shape
        x2d, sx = _as_strided_2d(attn_output)
        g2d, sg = _as_strided_2d(gate_logits)
        n_rows, width = x2d.shape
        out = torch.empty((n_rows, width), device=attn_output.device, dtype=attn_output.dtype)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ELEM_ROWS), triton.cdiv(width, _ELEM_BLOCK))
            use_pdl = triton_pdl_enabled(x2d.device)
            _sigmoid_mul_fwd_kernel[grid](
                x2d,
                g2d,
                out,
                n_rows,
                width,
                sx,
                sg,
                BLOCK_M=_ELEM_BLOCK,
                ROWS=_ELEM_ROWS,
                WIDTH_ALIGN=_align_hint(width),
                SX_ALIGN=_align_hint(sx),
                SG_ALIGN=_align_hint(sg),
                USE_PDL=use_pdl,
                num_warps=4,
                **pdl_launch_kwargs(use_pdl),
            )
        ctx.save_for_backward(attn_output, gate_logits)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_g = ctx.needs_input_grad[:2]
        if not (needs_x or needs_g):
            return None, None
        x, g = ctx.saved_tensors
        shape = x.shape
        x2d, sx = _as_strided_2d(x)
        g2d, sg = _as_strided_2d(g)
        dy2d, sdy = _as_strided_2d(grad_out)
        n_rows, width = x2d.shape
        dx = torch.empty((n_rows, width), device=x.device, dtype=x.dtype) if needs_x else None
        dg = torch.empty((n_rows, width), device=g.device, dtype=g.dtype) if needs_g else None
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ELEM_ROWS), triton.cdiv(width, _ELEM_BLOCK))
            use_pdl = triton_pdl_enabled(x2d.device)
            _sigmoid_mul_bwd_kernel[grid](
                x2d,
                g2d,
                dy2d,
                dx if dx is not None else x2d,
                dg if dg is not None else g2d,
                n_rows,
                width,
                sx,
                sg,
                sdy,
                WRITE_DX=needs_x,
                WRITE_DG=needs_g,
                BLOCK_M=_ELEM_BLOCK,
                ROWS=_ELEM_ROWS,
                WIDTH_ALIGN=_align_hint(width),
                SX_ALIGN=_align_hint(sx),
                SG_ALIGN=_align_hint(sg),
                SDY_ALIGN=_align_hint(sdy),
                USE_PDL=use_pdl,
                num_warps=4,
                **pdl_launch_kwargs(use_pdl),
            )
        return (None if dx is None else dx.view(shape)), (None if dg is None else dg.view(shape))


class _Inkling2DualRMSNormConcatFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_or_normed: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        prenormed_h: bool,
    ) -> torch.Tensor:
        leading = hidden_or_normed.shape[:-1]
        h2d, sh = _as_strided_2d(hidden_or_normed)
        m2d, sm = _as_strided_2d(message)
        n_rows, width = h2d.shape
        out = torch.empty((n_rows, 2 * width), device=h2d.device, dtype=out_dtype)
        rstd_h = (
            torch.empty((n_rows,), device=h2d.device, dtype=torch.float32)
            if (not prenormed_h and n_rows > 0)
            else torch.empty((0,), device=h2d.device, dtype=torch.float32)
        )
        rstd_m = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32)

        if n_rows > 0 and width > 0:
            if width <= _MAX_SINGLE_PASS_H:
                block_h = max(16, triton.next_power_of_2(width))
                num_warps = 8 if block_h >= 1024 else 4
                _dual_rmsnorm_concat_single_pass_fwd_kernel[(n_rows,)](
                    h2d,
                    m2d,
                    out,
                    rstd_h if not prenormed_h else rstd_m,
                    rstd_m,
                    width,
                    sh,
                    sm,
                    float(eps),
                    1.0 / width,
                    PRENORMED_H=prenormed_h,
                    BLOCK_H=block_h,
                    H_ALIGN=_align_hint(width),
                    SH_ALIGN=_align_hint(sh),
                    SM_ALIGN=_align_hint(sm),
                    num_warps=num_warps,
                )
            else:
                _dual_rmsnorm_concat_fwd_kernel[(n_rows,)](
                    h2d,
                    m2d,
                    out,
                    rstd_h if not prenormed_h else rstd_m,
                    rstd_m,
                    width,
                    sh,
                    sm,
                    float(eps),
                    1.0 / width,
                    PRENORMED_H=prenormed_h,
                    BLOCK_H=_NORM_BLOCK_H,
                    H_ALIGN=_align_hint(width),
                    SH_ALIGN=_align_hint(sh),
                    SM_ALIGN=_align_hint(sm),
                    num_warps=4,
                )

        ctx.save_for_backward(hidden_or_normed, message, rstd_h, rstd_m)
        ctx.prenormed_h = prenormed_h
        return out.view(*leading, 2 * width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_h, needs_m = ctx.needs_input_grad[:2]
        if not (needs_h or needs_m):
            return None, None, None, None, None
        h, m, rstd_h, rstd_m = ctx.saved_tensors
        shape = h.shape
        h2d, sh = _as_strided_2d(h)
        m2d, sm = _as_strided_2d(m)
        dcat2d, sdcat = _as_strided_2d(grad_out)
        n_rows, width = h2d.shape
        dh = torch.empty((n_rows, width), device=h.device, dtype=h.dtype) if needs_h else None
        dm = torch.empty((n_rows, width), device=m.device, dtype=m.dtype) if needs_m else None
        if n_rows > 0 and width > 0:
            if width <= _MAX_SINGLE_PASS_H:
                block_h = max(16, triton.next_power_of_2(width))
                num_warps = 8 if block_h >= 1024 else 4
                _dual_rmsnorm_concat_single_pass_bwd_kernel[(n_rows,)](
                    h2d,
                    m2d,
                    dcat2d,
                    rstd_h if not ctx.prenormed_h else rstd_m,
                    rstd_m,
                    dh if dh is not None else h2d,
                    dm if dm is not None else m2d,
                    width,
                    sh,
                    sm,
                    sdcat,
                    1.0 / width,
                    int(needs_h),
                    int(needs_m),
                    PRENORMED_H=ctx.prenormed_h,
                    BLOCK_H=block_h,
                    H_ALIGN=_align_hint(width),
                    SH_ALIGN=_align_hint(sh),
                    SM_ALIGN=_align_hint(sm),
                    SDCAT_ALIGN=_align_hint(sdcat),
                    num_warps=num_warps,
                )
            else:
                _dual_rmsnorm_concat_bwd_kernel[(n_rows,)](
                    h2d,
                    m2d,
                    dcat2d,
                    rstd_h if not ctx.prenormed_h else rstd_m,
                    rstd_m,
                    dh if dh is not None else h2d,
                    dm if dm is not None else m2d,
                    width,
                    sh,
                    sm,
                    sdcat,
                    1.0 / width,
                    int(needs_h),
                    int(needs_m),
                    PRENORMED_H=ctx.prenormed_h,
                    BLOCK_H=_NORM_BLOCK_H,
                    H_ALIGN=_align_hint(width),
                    SH_ALIGN=_align_hint(sh),
                    SM_ALIGN=_align_hint(sm),
                    SDCAT_ALIGN=_align_hint(sdcat),
                    num_warps=4,
                )
        return (None if dh is None else dh.view(shape)), (None if dm is None else dm.view(shape)), None, None, None


class _Inkling2MessageGateMixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        h2d, sh = _as_strided_2d(hidden_states)
        m2d, sm = _as_strided_2d(message)
        f2d, sf = _as_strided_2d(forget_logits)
        g2d, sg = _as_strided_2d(message_logits)
        n_rows, width = h2d.shape
        out = torch.empty((n_rows, width), device=h2d.device, dtype=torch.float32)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ELEM_ROWS), triton.cdiv(width, _ELEM_BLOCK))
            _message_gate_mix_fwd_kernel[grid](
                h2d,
                m2d,
                f2d,
                g2d,
                out,
                n_rows,
                width,
                sh,
                sm,
                sf,
                sg,
                BLOCK_M=_ELEM_BLOCK,
                ROWS=_ELEM_ROWS,
                WIDTH_ALIGN=_align_hint(width),
                SH_ALIGN=_align_hint(sh),
                SM_ALIGN=_align_hint(sm),
                SF_ALIGN=_align_hint(sf),
                SG_ALIGN=_align_hint(sg),
                USE_PTX_TANH=_use_sm90_tanh_approx(h2d.device),
                num_warps=4,
            )
        ctx.save_for_backward(hidden_states, message, forget_logits, message_logits)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_h, needs_m, needs_f, needs_g = ctx.needs_input_grad[:4]
        if not (needs_h or needs_m or needs_f or needs_g):
            return None, None, None, None
        h, m, f, g = ctx.saved_tensors
        shape = h.shape
        h2d, sh = _as_strided_2d(h)
        m2d, sm = _as_strided_2d(m)
        f2d, sf = _as_strided_2d(f)
        g2d, sg = _as_strided_2d(g)
        dy2d, sdy = _as_strided_2d(grad_out)
        n_rows, width = h2d.shape
        dh = torch.empty((n_rows, width), device=h.device, dtype=h.dtype) if needs_h else None
        dm = torch.empty((n_rows, width), device=m.device, dtype=m.dtype) if needs_m else None
        df = torch.empty((n_rows, width), device=f.device, dtype=f.dtype) if needs_f else None
        dg = torch.empty((n_rows, width), device=g.device, dtype=g.dtype) if needs_g else None
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ELEM_ROWS), triton.cdiv(width, _ELEM_BLOCK))
            _message_gate_mix_bwd_kernel[grid](
                h2d,
                m2d,
                f2d,
                g2d,
                dy2d,
                dh if dh is not None else h2d,
                dm if dm is not None else m2d,
                df if df is not None else f2d,
                dg if dg is not None else g2d,
                n_rows,
                width,
                sh,
                sm,
                sf,
                sg,
                sdy,
                int(needs_h),
                int(needs_m),
                int(needs_f),
                int(needs_g),
                BLOCK_M=_ELEM_BLOCK,
                ROWS=_ELEM_ROWS,
                WIDTH_ALIGN=_align_hint(width),
                SH_ALIGN=_align_hint(sh),
                SM_ALIGN=_align_hint(sm),
                SF_ALIGN=_align_hint(sf),
                SG_ALIGN=_align_hint(sg),
                SDY_ALIGN=_align_hint(sdy),
                USE_PTX_TANH=_use_sm90_tanh_approx(h.device),
                num_warps=4,
            )
        return (
            None if dh is None else dh.view(shape),
            None if dm is None else dm.view(shape),
            None if df is None else df.view(shape),
            None if dg is None else dg.view(shape),
        )


class _Inkling2MessageGateMixRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        h2d, sh = _as_strided_2d(hidden_states)
        m2d, sm = _as_strided_2d(message)
        f2d, sf = _as_strided_2d(forget_logits)
        g2d, sg = _as_strided_2d(message_logits)
        w = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        n_rows, width = h2d.shape
        out = torch.empty((n_rows, width), device=h2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32)
        if n_rows > 0 and width > 0:
            block_h = max(16, triton.next_power_of_2(width))
            num_warps = 8 if block_h >= 1024 else 4
            use_pdl = triton_pdl_enabled(h2d.device)
            _message_gate_mix_rmsnorm_single_pass_fwd_kernel[(n_rows,)](
                h2d,
                m2d,
                f2d,
                g2d,
                w,
                out,
                rstd,
                width,
                sh,
                sm,
                sf,
                sg,
                float(eps),
                1.0 / width,
                BLOCK_H=block_h,
                H_ALIGN=_align_hint(width),
                SH_ALIGN=_align_hint(sh),
                SM_ALIGN=_align_hint(sm),
                SF_ALIGN=_align_hint(sf),
                SG_ALIGN=_align_hint(sg),
                USE_PTX_TANH=_use_sm90_tanh_approx(h2d.device),
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
        ctx.save_for_backward(hidden_states, message, forget_logits, message_logits, w, rstd)
        ctx.w_dtype = norm_weight.dtype
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_h, needs_m, needs_f, needs_g, needs_w = ctx.needs_input_grad[:5]
        if not (needs_h or needs_m or needs_f or needs_g or needs_w):
            return None, None, None, None, None, None, None
        h, m, f, g, w, rstd = ctx.saved_tensors
        shape = h.shape
        h2d, sh = _as_strided_2d(h)
        m2d, sm = _as_strided_2d(m)
        f2d, sf = _as_strided_2d(f)
        g2d, sg = _as_strided_2d(g)
        dy2d, sdy = _as_strided_2d(grad_out)
        n_rows, width = h2d.shape
        dh = torch.empty((n_rows, width), device=h.device, dtype=h.dtype) if needs_h else None
        dm = torch.empty((n_rows, width), device=m.device, dtype=m.dtype) if needs_m else None
        df = torch.empty((n_rows, width), device=f.device, dtype=f.dtype) if needs_f else None
        dg = torch.empty((n_rows, width), device=g.device, dtype=g.dtype) if needs_g else None
        dw_rows = torch.empty((n_rows, width), device=w.device, dtype=torch.float32) if needs_w else None
        if n_rows > 0 and width > 0:
            block_h = max(16, triton.next_power_of_2(width))
            num_warps = 8 if block_h >= 1024 else 4
            use_pdl = triton_pdl_enabled(h.device)
            _message_gate_mix_rmsnorm_single_pass_bwd_kernel[(n_rows,)](
                h2d,
                m2d,
                f2d,
                g2d,
                w,
                dy2d,
                rstd,
                dh if dh is not None else h2d,
                dm if dm is not None else m2d,
                df if df is not None else f2d,
                dg if dg is not None else g2d,
                dw_rows if dw_rows is not None else rstd,
                width,
                sh,
                sm,
                sf,
                sg,
                sdy,
                1.0 / width,
                int(needs_h),
                int(needs_m),
                int(needs_f),
                int(needs_g),
                int(needs_w),
                BLOCK_H=block_h,
                H_ALIGN=_align_hint(width),
                SH_ALIGN=_align_hint(sh),
                SM_ALIGN=_align_hint(sm),
                SF_ALIGN=_align_hint(sf),
                SG_ALIGN=_align_hint(sg),
                SDY_ALIGN=_align_hint(sdy),
                USE_PTX_TANH=_use_sm90_tanh_approx(h.device),
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
        dw = (
            torch.zeros((width,), device=w.device, dtype=ctx.w_dtype)
            if (needs_w and n_rows == 0)
            else (dw_rows.sum(dim=0).to(ctx.w_dtype) if dw_rows is not None else None)
        )
        return (
            None if dh is None else dh.view(shape),
            None if dm is None else dm.view(shape),
            None if df is None else df.view(shape),
            None if dg is None else dg.view(shape),
            dw,
            None,
            None,
        )


class _Inkling2RMSNormCastFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        x2d, sx = _as_strided_2d(hidden_states)
        n_rows, width = x2d.shape
        has_weight = weight is not None
        multi_q = has_weight and weight.ndim == 2
        q_count = weight.shape[0] if multi_q else 1
        w = None if not has_weight else (weight if weight.is_contiguous() else weight.contiguous())
        out = torch.empty((n_rows, width), device=x2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)

        if n_rows > 0 and width > 0:
            w_arg = w if w is not None else x2d
            if width <= _MAX_SINGLE_PASS_H:
                block_h = max(16, triton.next_power_of_2(width))
                num_warps = 8 if block_h >= 1024 else 4
                use_pdl = triton_pdl_enabled(x2d.device)
                _rmsnorm_cast_single_pass_fwd_kernel[(n_rows,)](
                    x2d,
                    w_arg,
                    out,
                    rstd,
                    width,
                    q_count,
                    sx,
                    float(eps),
                    1.0 / width,
                    HAS_WEIGHT=has_weight,
                    MULTI_Q_WEIGHT=multi_q,
                    BLOCK_H=block_h,
                    H_ALIGN=_align_hint(width),
                    SX_ALIGN=_align_hint(sx),
                    USE_PDL=use_pdl,
                    num_warps=num_warps,
                    **pdl_launch_kwargs(use_pdl),
                )
            else:
                _rmsnorm_cast_tiled_fwd_kernel[(n_rows,)](
                    x2d,
                    w_arg,
                    out,
                    rstd,
                    width,
                    q_count,
                    sx,
                    float(eps),
                    1.0 / width,
                    HAS_WEIGHT=has_weight,
                    MULTI_Q_WEIGHT=multi_q,
                    BLOCK_H=_NORM_BLOCK_H,
                    H_ALIGN=_align_hint(width),
                    SX_ALIGN=_align_hint(sx),
                    num_warps=4,
                )

        ctx.save_for_backward(hidden_states, w, rstd)
        ctx.has_weight = has_weight
        ctx.multi_q = multi_q
        ctx.q_count = q_count
        ctx.w_dtype = None if weight is None else weight.dtype
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_w = ctx.needs_input_grad[:2]
        needs_w = bool(needs_w and ctx.has_weight)
        if not (needs_x or needs_w):
            return None, None, None, None
        x, w, rstd = ctx.saved_tensors
        shape = x.shape
        x2d, sx = _as_strided_2d(x)
        dy2d, sdy = _as_strided_2d(grad_out)
        n_rows, width = x2d.shape
        dx = torch.empty((n_rows, width), device=x.device, dtype=x.dtype) if needs_x else None
        dw_rows = torch.empty((n_rows, width), device=x.device, dtype=torch.float32) if needs_w else None

        if n_rows > 0 and width > 0:
            w_arg = w if w is not None else x2d
            if width <= _MAX_SINGLE_PASS_H:
                block_h = max(16, triton.next_power_of_2(width))
                num_warps = 8 if block_h >= 1024 else 4
                use_pdl = triton_pdl_enabled(x2d.device)
                _rmsnorm_cast_single_pass_bwd_kernel[(n_rows,)](
                    x2d,
                    w_arg,
                    dy2d,
                    rstd,
                    dx if dx is not None else x2d,
                    dw_rows if dw_rows is not None else rstd,
                    width,
                    ctx.q_count,
                    sx,
                    sdy,
                    1.0 / width,
                    int(needs_x),
                    int(needs_w),
                    HAS_WEIGHT=ctx.has_weight,
                    MULTI_Q_WEIGHT=ctx.multi_q,
                    BLOCK_H=block_h,
                    H_ALIGN=_align_hint(width),
                    SX_ALIGN=_align_hint(sx),
                    SDY_ALIGN=_align_hint(sdy),
                    USE_PDL=use_pdl,
                    num_warps=num_warps,
                    **pdl_launch_kwargs(use_pdl),
                )
            else:
                _rmsnorm_cast_tiled_bwd_kernel[(n_rows,)](
                    x2d,
                    w_arg,
                    dy2d,
                    rstd,
                    dx if dx is not None else x2d,
                    dw_rows if dw_rows is not None else rstd,
                    width,
                    ctx.q_count,
                    sx,
                    sdy,
                    1.0 / width,
                    int(needs_x),
                    int(needs_w),
                    HAS_WEIGHT=ctx.has_weight,
                    MULTI_Q_WEIGHT=ctx.multi_q,
                    BLOCK_H=_NORM_BLOCK_H,
                    H_ALIGN=_align_hint(width),
                    SX_ALIGN=_align_hint(sx),
                    SDY_ALIGN=_align_hint(sdy),
                    num_warps=4,
                )

        dw = None
        if needs_w:
            if n_rows == 0:
                dw = torch.zeros(w.shape, device=w.device, dtype=ctx.w_dtype)
            elif ctx.multi_q:
                dw = dw_rows.view(-1, ctx.q_count, width).sum(dim=0).to(ctx.w_dtype)
            else:
                dw = dw_rows.sum(dim=0).to(ctx.w_dtype)
        return (None if dx is None else dx.view(shape)), dw, None, None


class _Inkling2AddCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        a_c = a if a.is_contiguous() else a.contiguous()
        b_c = b if b.is_contiguous() else b.contiguous()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n_elem = a_c.numel()
        if n_elem > 0:
            block = 1024
            _add_cast_fwd_kernel[(triton.cdiv(n_elem, block),)](
                a_c,
                b_c,
                out,
                n_elem,
                BLOCK=block,
                num_warps=4,
            )
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_a, needs_b = ctx.needs_input_grad[:2]
        if not (needs_a or needs_b):
            return None, None, None
        # Zero-copy passthrough whenever grad_out matches an operand's dtype, and single cast when both share one dtype.
        if needs_a and needs_b and ctx.a_dtype == ctx.b_dtype:
            casted = grad_out if grad_out.dtype == ctx.a_dtype else grad_out.to(ctx.a_dtype)
            return casted, casted, None
        if needs_a and needs_b and grad_out.dtype != ctx.a_dtype and grad_out.dtype != ctx.b_dtype:
            dy = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            da = torch.empty(dy.shape, device=dy.device, dtype=ctx.a_dtype)
            db = torch.empty(dy.shape, device=dy.device, dtype=ctx.b_dtype)
            n_elem = dy.numel()
            if n_elem > 0:
                block = 1024
                _dual_cast_bwd_kernel[(triton.cdiv(n_elem, block),)](
                    dy,
                    da,
                    db,
                    n_elem,
                    1,
                    1,
                    BLOCK=block,
                    num_warps=4,
                )
            return da, db, None
        da = None if not needs_a else (grad_out if grad_out.dtype == ctx.a_dtype else grad_out.to(ctx.a_dtype))
        db = None if not needs_b else (grad_out if grad_out.dtype == ctx.b_dtype else grad_out.to(ctx.b_dtype))
        return da, db, None


def _as_strided_qkv_m(messages_qkv: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """View ``messages_qkv`` of shape ``(..., 3, H)`` as ``[n_rows, 3, H]`` with unit last stride without copying
    ``messages[..., :3, :]`` slices."""
    hidden = messages_qkv.shape[-1]
    n_rows = math.prod(messages_qkv.shape[:-2])
    if messages_qkv.stride(-1) != 1:
        t = messages_qkv.contiguous().view(n_rows, 3, hidden)
        return t, t.stride(0), t.stride(1)
    if messages_qkv.ndim == 3:
        return messages_qkv, messages_qkv.stride(0), messages_qkv.stride(1)
    row_stride = messages_qkv.stride(-3)
    gate_stride = messages_qkv.stride(-2)
    expected = messages_qkv.shape[-3] * row_stride
    uniform = True
    for dim in range(messages_qkv.ndim - 4, -1, -1):
        size = messages_qkv.shape[dim]
        if size > 1:
            if messages_qkv.stride(dim) != expected:
                uniform = False
                break
            expected *= size
    if uniform:
        return messages_qkv.as_strided((n_rows, 3, hidden), (row_stride, gate_stride, 1)), row_stride, gate_stride
    t = messages_qkv.contiguous().view(n_rows, 3, hidden)
    return t, t.stride(0), t.stride(1)


def _as_strided_3way_h(h: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """View ``h`` of shape ``(3, ..., H)`` as ``[3, n_rows, H]`` with unit last stride without copying."""
    hidden = h.shape[-1]
    n_rows = math.prod(h.shape[1:-1])
    if h.stride(-1) != 1:
        t = h.contiguous().view(3, n_rows, hidden)
        return t, t.stride(0), t.stride(1)
    if h.ndim == 3:
        return h, h.stride(0), h.stride(1)
    gate_stride = h.stride(0)
    row_stride = h.stride(-2)
    expected = h.shape[-2] * row_stride
    uniform = True
    for dim in range(h.ndim - 3, 0, -1):
        size = h.shape[dim]
        if size > 1:
            if h.stride(dim) != expected:
                uniform = False
                break
            expected *= size
    if uniform:
        return h.as_strided((3, n_rows, hidden), (gate_stride, row_stride, 1)), gate_stride, row_stride
    t = h.contiguous().view(3, n_rows, hidden)
    return t, t.stride(0), t.stride(1)


class _Inkling2BatchedQKVMessageGateFn(torch.autograd.Function):
    """Unified 3-way (Q, K, V) message gate + output RMSNorm for Inkling-2-Mini looped layers: runs one 3-way dual
    RMSNorm+concat kernel, two batched ``torch.bmm`` calls over 0-VRAM packed frozen gate weights, and one 3-way
    mix+RMSNorm kernel (collapsing 13 autograd nodes and ~28 launches per looped layer into 1 node and 8 launches)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        messages_qkv: torch.Tensor,
        norm_weight: torch.Tensor,
        down_w_packed: torch.Tensor,
        up_w_packed: torch.Tensor,
        gate_eps: float,
        norm_eps: float,
        out_dtype: torch.dtype,
        shared_h: bool,
    ) -> torch.Tensor:
        leading = messages_qkv.shape[:-2]
        hidden = messages_qkv.shape[-1]
        m3d, sm_t, sm_g = _as_strided_qkv_m(messages_qkv)
        n_rows = m3d.shape[0]
        if shared_h:
            h_view, sh_t = _as_strided_2d(hidden_states)
            sh_g = 0
        else:
            h_view, sh_g, sh_t = _as_strided_3way_h(hidden_states)

        w = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        multi_w = w.ndim == 2
        device = m3d.device
        down_dtype = down_w_packed.dtype
        up_dtype = up_w_packed.dtype

        out = torch.empty((3, n_rows, hidden), device=device, dtype=out_dtype)
        rstd_h = torch.empty((n_rows,) if shared_h else (3, n_rows), device=device, dtype=torch.float32)
        rstd_m = torch.empty((3, n_rows), device=device, dtype=torch.float32)
        rstd_out = torch.empty((3, n_rows), device=device, dtype=torch.float32)

        if n_rows > 0 and hidden > 0:
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 1024 else 4

            gate_cat = torch.empty((3, n_rows, 2 * hidden), device=device, dtype=down_dtype)
            _qkv_dual_rmsnorm_concat_fwd_kernel[(n_rows,)](
                h_view,
                m3d,
                gate_cat,
                rstd_h,
                rstd_m,
                n_rows,
                hidden,
                sh_g,
                sh_t,
                sm_t,
                sm_g,
                float(gate_eps),
                1.0 / hidden,
                SHARED_H=shared_h,
                BLOCK_H=block_h,
                H_ALIGN=_align_hint(hidden),
                SH_G_ALIGN=_align_hint(sh_g),
                SH_T_ALIGN=_align_hint(sh_t),
                SM_T_ALIGN=_align_hint(sm_t),
                SM_G_ALIGN=_align_hint(sm_g),
                num_warps=num_warps,
            )
            gate_hidden = torch.bmm(gate_cat, down_w_packed.transpose(1, 2))
            del gate_cat
            if gate_hidden.dtype != up_dtype:
                gate_hidden = gate_hidden.to(up_dtype)
            fg_logits = torch.bmm(gate_hidden, up_w_packed.transpose(1, 2))
            del gate_hidden

            _qkv_mix_rmsnorm_fwd_kernel[(n_rows, 3)](
                h_view,
                m3d,
                fg_logits,
                w,
                out,
                rstd_out,
                n_rows,
                hidden,
                sh_g,
                sh_t,
                sm_t,
                sm_g,
                float(norm_eps),
                1.0 / hidden,
                SHARED_H=shared_h,
                MULTI_W=multi_w,
                BLOCK_H=block_h,
                H_ALIGN=_align_hint(hidden),
                SH_G_ALIGN=_align_hint(sh_g),
                SH_T_ALIGN=_align_hint(sh_t),
                SM_T_ALIGN=_align_hint(sm_t),
                SM_G_ALIGN=_align_hint(sm_g),
                USE_PTX_TANH=_use_sm90_tanh_approx(device),
                num_warps=num_warps,
            )
        else:
            fg_logits = torch.empty((3, n_rows, 2 * hidden), device=device, dtype=up_dtype)

        ctx.save_for_backward(
            hidden_states,
            messages_qkv,
            fg_logits,
            w,
            rstd_h,
            rstd_m,
            rstd_out,
            down_w_packed,
            up_w_packed,
        )
        ctx.shared_h = shared_h
        ctx.multi_w = multi_w
        ctx.w_dtype = norm_weight.dtype
        ctx.leading = leading
        return out.view(3, *leading, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_h, needs_m, needs_w = ctx.needs_input_grad[:3]
        if not (needs_h or needs_m or needs_w):
            return (None,) * 9
        (
            hidden_states,
            messages_qkv,
            fg_logits,
            w,
            rstd_h,
            rstd_m,
            rstd_out,
            down_w_packed,
            up_w_packed,
        ) = ctx.saved_tensors
        shared_h: bool = ctx.shared_h
        multi_w: bool = ctx.multi_w
        hidden = messages_qkv.shape[-1]
        m3d, sm_t, sm_g = _as_strided_qkv_m(messages_qkv)
        n_rows = m3d.shape[0]
        if shared_h:
            h_view, sh_t = _as_strided_2d(hidden_states)
            sh_g = 0
        else:
            h_view, sh_g, sh_t = _as_strided_3way_h(hidden_states)
        dy3d, sdy_g, sdy_t = _as_strided_3way_h(grad_out)

        device = m3d.device
        down_dtype = down_w_packed.dtype
        up_dtype = up_w_packed.dtype

        if n_rows == 0 or hidden == 0:
            dh = torch.empty_like(hidden_states) if needs_h else None
            dm = torch.empty_like(messages_qkv) if needs_m else None
            dw = torch.zeros(w.shape, device=device, dtype=ctx.w_dtype) if needs_w else None
            return dh, dm, dw, None, None, None, None, None, None

        use_tiled = hidden > 1024
        need_gate_bwd = bool(needs_h or needs_m)
        dh_mix = (
            torch.empty(
                (3, n_rows, hidden) if (use_tiled or not shared_h) else (n_rows, hidden),
                device=device,
                dtype=torch.float32,
            )
            if needs_h
            else None
        )
        dm_mix = torch.empty((n_rows, 3, hidden), device=device, dtype=torch.float32) if needs_m else None
        dfg = torch.empty((3, n_rows, 2 * hidden), device=device, dtype=up_dtype) if need_gate_bwd else None
        if needs_w:
            dw_shape = (3, n_rows, hidden) if (use_tiled or multi_w or not shared_h) else (n_rows, hidden)
            dw_rows = torch.empty(dw_shape, device=device, dtype=torch.float32)
        else:
            dw_rows = None

        if use_tiled:
            _qkv_mix_rmsnorm_bwd_tiled_kernel[(n_rows, 3)](
                h_view,
                m3d,
                fg_logits,
                w,
                dy3d,
                rstd_out,
                dh_mix if dh_mix is not None else rstd_out,
                dm_mix if dm_mix is not None else rstd_out,
                dfg if dfg is not None else fg_logits,
                dw_rows if dw_rows is not None else rstd_out,
                n_rows,
                hidden,
                sh_g,
                sh_t,
                sm_t,
                sm_g,
                sdy_g,
                sdy_t,
                1.0 / hidden,
                WRITE_DH=needs_h,
                WRITE_DM=needs_m,
                WRITE_DFG=need_gate_bwd,
                WRITE_DW=needs_w,
                SHARED_H=shared_h,
                MULTI_W=multi_w,
                BLOCK_H=_NORM_BLOCK_H,
                H_ALIGN=_align_hint(hidden),
                SH_G_ALIGN=_align_hint(sh_g),
                SH_T_ALIGN=_align_hint(sh_t),
                SM_T_ALIGN=_align_hint(sm_t),
                SM_G_ALIGN=_align_hint(sm_g),
                SDY_G_ALIGN=_align_hint(sdy_g),
                SDY_T_ALIGN=_align_hint(sdy_t),
                USE_PTX_TANH=_use_sm90_tanh_approx(device),
                num_warps=4,
            )
        else:
            block_h = max(16, triton.next_power_of_2(hidden))
            num_warps = 4
            grid = (n_rows,) if shared_h else (n_rows, 3)
            _qkv_mix_rmsnorm_bwd_kernel[grid](
                h_view,
                m3d,
                fg_logits,
                w,
                dy3d,
                rstd_out,
                dh_mix if dh_mix is not None else rstd_out,
                dm_mix if dm_mix is not None else rstd_out,
                dfg if dfg is not None else fg_logits,
                dw_rows if dw_rows is not None else rstd_out,
                n_rows,
                hidden,
                sh_g,
                sh_t,
                sm_t,
                sm_g,
                sdy_g,
                sdy_t,
                1.0 / hidden,
                WRITE_DH=needs_h,
                WRITE_DM=needs_m,
                WRITE_DFG=need_gate_bwd,
                WRITE_DW=needs_w,
                SHARED_H=shared_h,
                MULTI_W=multi_w,
                BLOCK_H=block_h,
                H_ALIGN=_align_hint(hidden),
                SH_G_ALIGN=_align_hint(sh_g),
                SH_T_ALIGN=_align_hint(sh_t),
                SM_T_ALIGN=_align_hint(sm_t),
                SM_G_ALIGN=_align_hint(sm_g),
                SDY_G_ALIGN=_align_hint(sdy_g),
                SDY_T_ALIGN=_align_hint(sdy_t),
                USE_PTX_TANH=_use_sm90_tanh_approx(device),
                num_warps=num_warps,
            )

        dh_out = None
        dm_out = None
        if need_gate_bwd and dfg is not None:
            d_gate_hidden = torch.bmm(dfg, up_w_packed)
            del dfg
            if d_gate_hidden.dtype != down_dtype:
                d_gate_hidden = d_gate_hidden.to(down_dtype)
            d_gate_cat = torch.bmm(d_gate_hidden, down_w_packed)
            del d_gate_hidden

            dh_buf = (
                torch.empty(
                    (n_rows, hidden) if shared_h else (3, n_rows, hidden), device=device, dtype=hidden_states.dtype
                )
                if needs_h
                else None
            )
            dm_buf = torch.empty((n_rows, 3, hidden), device=device, dtype=messages_qkv.dtype) if needs_m else None
            grid_bwd_add = (n_rows,) if shared_h else (n_rows, 3)
            if use_tiled:
                _qkv_dual_rmsnorm_concat_bwd_add_tiled_kernel[grid_bwd_add](
                    h_view,
                    m3d,
                    d_gate_cat,
                    rstd_h,
                    rstd_m,
                    dh_mix if dh_mix is not None else rstd_out,
                    dm_mix if dm_mix is not None else rstd_out,
                    dh_buf if dh_buf is not None else h_view,
                    dm_buf if dm_buf is not None else m3d,
                    n_rows,
                    hidden,
                    sh_g,
                    sh_t,
                    sm_t,
                    sm_g,
                    1.0 / hidden,
                    WRITE_DH=needs_h,
                    WRITE_DM=needs_m,
                    SHARED_H=shared_h,
                    BLOCK_H=_NORM_BLOCK_H,
                    H_ALIGN=_align_hint(hidden),
                    SH_G_ALIGN=_align_hint(sh_g),
                    SH_T_ALIGN=_align_hint(sh_t),
                    SM_T_ALIGN=_align_hint(sm_t),
                    SM_G_ALIGN=_align_hint(sm_g),
                    num_warps=4,
                )
            else:
                block_h = max(16, triton.next_power_of_2(hidden))
                _qkv_dual_rmsnorm_concat_bwd_add_kernel[grid_bwd_add](
                    h_view,
                    m3d,
                    d_gate_cat,
                    rstd_h,
                    rstd_m,
                    dh_mix if dh_mix is not None else rstd_out,
                    dm_mix if dm_mix is not None else rstd_out,
                    dh_buf if dh_buf is not None else h_view,
                    dm_buf if dm_buf is not None else m3d,
                    n_rows,
                    hidden,
                    sh_g,
                    sh_t,
                    sm_t,
                    sm_g,
                    1.0 / hidden,
                    WRITE_DH=needs_h,
                    WRITE_DM=needs_m,
                    SHARED_H=shared_h,
                    DH_MIX_3D=False,
                    BLOCK_H=block_h,
                    H_ALIGN=_align_hint(hidden),
                    SH_G_ALIGN=_align_hint(sh_g),
                    SH_T_ALIGN=_align_hint(sh_t),
                    SM_T_ALIGN=_align_hint(sm_t),
                    SM_G_ALIGN=_align_hint(sm_g),
                    num_warps=4,
                )
            if dh_buf is not None:
                dh_out = dh_buf.view(hidden_states.shape)
            if dm_buf is not None:
                dm_out = dm_buf.view(messages_qkv.shape)

        dw = None
        if needs_w and dw_rows is not None:
            if multi_w:
                dw = dw_rows.sum(dim=1).to(ctx.w_dtype)
            elif use_tiled or not shared_h:
                dw = dw_rows.sum(dim=(0, 1)).to(ctx.w_dtype)
            else:
                dw = dw_rows.sum(dim=0).to(ctx.w_dtype)
        return dh_out, dm_out, dw, None, None, None, None, None, None


def eager_batched_qkv_message_gate_norm(
    hidden_states: torch.Tensor,
    messages_qkv: torch.Tensor,
    norm_weight: torch.Tensor,
    down_w_packed: torch.Tensor,
    up_w_packed: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    *,
    shared_h: bool,
) -> torch.Tensor:
    """Exact eager reference for 3-way (Q, K, V) message gate + output Gemma-mode RMSNorm + cast."""
    outs: list[torch.Tensor] = []
    hidden = messages_qkv.shape[-1]
    down_dtype = down_w_packed.dtype
    up_dtype = up_w_packed.dtype
    for g in range(3):
        h_g = hidden_states if shared_h else hidden_states[g]
        m_g = messages_qkv[..., g, :]
        cat = eager_dual_rmsnorm_concat(h_g, m_g, gate_eps, down_dtype)
        gh = torch.nn.functional.linear(cat, down_w_packed[g])
        if gh.dtype != up_dtype:
            gh = gh.to(up_dtype)
        fg = torch.nn.functional.linear(gh, up_w_packed[g])
        f_logits = fg[..., :hidden]
        m_logits = fg[..., hidden:]
        w_g = norm_weight[g] if norm_weight.ndim == 2 else norm_weight
        outs.append(eager_message_gate_mix_rmsnorm(h_g, m_g, f_logits, m_logits, w_g, norm_eps, out_dtype))
    return torch.stack(outs, dim=0)


def inkling2_batched_qkv_message_gate_norm(
    hidden_states: torch.Tensor,
    messages_qkv: torch.Tensor,
    norm_weight: torch.Tensor,
    down_w_packed: torch.Tensor,
    up_w_packed: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    *,
    shared_h: bool,
) -> torch.Tensor:
    """Run all three ``(q, k, v)`` message gates and their output RMSNorms in one batched autograd Function on CUDA
    for ``H <= 4096``; exact eager fallback off CUDA or for wider ``H``."""
    hidden = messages_qkv.shape[-1]
    if (
        triton is not None
        and hidden_states.is_cuda
        and messages_qkv.is_cuda
        and norm_weight.is_cuda
        and down_w_packed.is_cuda
        and up_w_packed.is_cuda
        and hidden_states.device
        == messages_qkv.device
        == norm_weight.device
        == down_w_packed.device
        == up_w_packed.device
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and messages_qkv.dtype in FUSED_NORM_GATE_DTYPES
        and norm_weight.dtype in FUSED_NORM_GATE_DTYPES
        and down_w_packed.dtype in FUSED_NORM_GATE_DTYPES
        and up_w_packed.dtype in FUSED_NORM_GATE_DTYPES
        and out_dtype in FUSED_NORM_GATE_DTYPES
        and 1 <= hidden <= _MAX_SINGLE_PASS_H
        and messages_qkv.ndim >= 3
        and messages_qkv.shape[-2] == 3
    ):
        return _Inkling2BatchedQKVMessageGateFn.apply(
            hidden_states,
            messages_qkv,
            norm_weight,
            down_w_packed,
            up_w_packed,
            float(gate_eps),
            float(norm_eps),
            out_dtype,
            bool(shared_h),
        )
    return eager_batched_qkv_message_gate_norm(
        hidden_states,
        messages_qkv,
        norm_weight,
        down_w_packed,
        up_w_packed,
        float(gate_eps),
        float(norm_eps),
        out_dtype,
        shared_h=shared_h,
    )


def inkling2_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` on CUDA bf16/fp16/fp32 ``[B, S, H, D]``; exact eager
    fallback off CUDA or on unsupported shapes."""
    if (
        triton is not None
        and hidden_states.is_cuda
        and hidden_states.ndim == 4
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and 1 <= hidden_states.shape[-1] <= MAX_FUSED_L2_CLIP_DIM
        and (
            scale is None
            or (
                scale.is_cuda
                and scale.device == hidden_states.device
                and scale.dtype in FUSED_NORM_GATE_DTYPES
                and scale.shape == hidden_states.shape[-2:]
            )
        )
        and (position_ids is None or (position_ids.is_cuda and position_ids.ndim == 2))
    ):
        pos_i32 = None
        sp_b = 0
        if position_ids is not None and log_scaling_alpha != 0.0:
            pos_i32 = _cached_pos_i32(position_ids, hidden_states.device)
            sp_b = (
                pos_i32.stride(0) if pos_i32.shape[0] == hidden_states.shape[0] and hidden_states.shape[0] > 1 else 0
            )
        return _Inkling2L2ClipFn.apply(
            hidden_states,
            scale,
            pos_i32,
            float(threshold),
            float(log_scaling_alpha),
            float(log_scaling_n_floor),
            sp_b,
        )
    return eager_l2_clip(
        hidden_states,
        threshold,
        scale=scale,
        position_ids=position_ids,
        log_scaling_alpha=log_scaling_alpha,
        log_scaling_n_floor=log_scaling_n_floor,
    )


def inkling2_sigmoid_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Fused ``attn_output * sigmoid(gate_logits)`` in fp32 registers on CUDA bf16/fp16/fp32; exact eager fallback."""
    if (
        triton is not None
        and attn_output.is_cuda
        and gate_logits.is_cuda
        and attn_output.device == gate_logits.device
        and attn_output.dtype in FUSED_NORM_GATE_DTYPES
        and gate_logits.dtype in FUSED_NORM_GATE_DTYPES
        and attn_output.shape == gate_logits.shape
    ):
        return _Inkling2SigmoidMulFn.apply(attn_output, gate_logits)
    return eager_sigmoid_mul(attn_output, gate_logits)


def inkling2_dual_rmsnorm_concat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    prenormed_hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused unweighted RMSNorm on ``(hidden_states, message)`` concatenated directly into ``out_dtype`` ``[..., 2*H]``
    on CUDA; when ``prenormed_hidden`` is supplied, skips re-normalizing ``hidden_states``."""
    first = hidden_states if prenormed_hidden is None else prenormed_hidden
    prenormed = prenormed_hidden is not None
    if (
        triton is not None
        and first.is_cuda
        and message.is_cuda
        and first.device == message.device
        and first.dtype in FUSED_NORM_GATE_DTYPES
        and message.dtype in FUSED_NORM_GATE_DTYPES
        and out_dtype in FUSED_NORM_GATE_DTYPES
        and first.shape == message.shape
    ):
        return _Inkling2DualRMSNormConcatFn.apply(first, message, float(eps), out_dtype, prenormed)
    if prenormed:
        return eager_prenormed_rmsnorm_concat(first, message, float(eps), out_dtype)
    return eager_dual_rmsnorm_concat(hidden_states, message, float(eps), out_dtype)


def inkling2_message_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` returning fp32 on CUDA;
    exact eager fallback off CUDA or in fp64."""
    if (
        triton is not None
        and hidden_states.is_cuda
        and message.is_cuda
        and forget_logits.is_cuda
        and message_logits.is_cuda
        and hidden_states.device == message.device == forget_logits.device == message_logits.device
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and message.dtype in FUSED_NORM_GATE_DTYPES
        and forget_logits.dtype in FUSED_NORM_GATE_DTYPES
        and message_logits.dtype in FUSED_NORM_GATE_DTYPES
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
    ):
        return _Inkling2MessageGateMixFn.apply(hidden_states, message, forget_logits, message_logits)
    return eager_message_gate_mix(hidden_states, message, forget_logits, message_logits)


def inkling2_message_gate_mix_rmsnorm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Single-pass fused ``RMSNorm((1 - tanh(f)) * h + tanh(g) * m, norm_weight, eps).to(out_dtype)`` on CUDA for
    ``H <= 4096``; two-kernel or exact eager fallback for ``H > 4096`` or off CUDA."""
    if (
        triton is not None
        and hidden_states.is_cuda
        and message.is_cuda
        and forget_logits.is_cuda
        and message_logits.is_cuda
        and norm_weight.is_cuda
        and hidden_states.device
        == message.device
        == forget_logits.device
        == message_logits.device
        == norm_weight.device
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and message.dtype in FUSED_NORM_GATE_DTYPES
        and forget_logits.dtype in FUSED_NORM_GATE_DTYPES
        and message_logits.dtype in FUSED_NORM_GATE_DTYPES
        and norm_weight.dtype in FUSED_NORM_GATE_DTYPES
        and out_dtype in FUSED_NORM_GATE_DTYPES
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
        and norm_weight.ndim == 1
        and norm_weight.shape[0] == hidden_states.shape[-1]
    ):
        if hidden_states.shape[-1] <= _MAX_SINGLE_PASS_H:
            return _Inkling2MessageGateMixRMSNormFn.apply(
                hidden_states, message, forget_logits, message_logits, norm_weight, float(eps), out_dtype
            )
        mixed = _Inkling2MessageGateMixFn.apply(hidden_states, message, forget_logits, message_logits)
        return inkling2_rmsnorm_cast(mixed, norm_weight, float(eps), out_dtype)
    return eager_message_gate_mix_rmsnorm(
        hidden_states, message, forget_logits, message_logits, norm_weight, float(eps), out_dtype
    )


def inkling2_rmsnorm_cast(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused Gemma-mode RMSNorm (weightless, 1D ``[H]``, or per-query ``[Q, H]``) casting directly to ``out_dtype``
    on CUDA without fp32 output or weight-cast copies; exact eager fallback off CUDA or in fp64."""
    if (
        triton is not None
        and hidden_states.is_cuda
        and hidden_states.dtype in FUSED_NORM_GATE_DTYPES
        and out_dtype in FUSED_NORM_GATE_DTYPES
        and (
            weight is None
            or (
                weight.is_cuda
                and weight.device == hidden_states.device
                and weight.dtype in FUSED_NORM_GATE_DTYPES
                and (
                    (weight.ndim == 1 and weight.shape[0] == hidden_states.shape[-1])
                    or (weight.ndim == 2 and hidden_states.ndim >= 2 and weight.shape == hidden_states.shape[-2:])
                )
            )
        )
    ):
        return _Inkling2RMSNormCastFn.apply(hidden_states, weight, float(eps), out_dtype)
    return eager_rmsnorm_cast(hidden_states, weight, float(eps), out_dtype)


def inkling2_add_cast(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused ``(a.float() + b.float()).to(out_dtype)`` eliminating intermediate fp32 copies on mixed-dtype residuals."""
    if (
        triton is not None
        and a.is_cuda
        and b.is_cuda
        and a.device == b.device
        and a.shape == b.shape
        and a.dtype in FUSED_NORM_GATE_DTYPES
        and b.dtype in FUSED_NORM_GATE_DTYPES
        and out_dtype in FUSED_NORM_GATE_DTYPES
    ):
        return _Inkling2AddCastFn.apply(a, b, out_dtype)
    compute_dtype = torch.promote_types(torch.promote_types(a.dtype, b.dtype), torch.float32)
    return (a.to(compute_dtype) + b.to(compute_dtype)).to(out_dtype)


def warm_inkling2_norms_gates_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    head_dims: tuple[int, ...] = (16, 128),
    hidden_size: int = 2304,
    has_message_gate: bool = False,
    scale_requires_grad: bool = False,
    norm_weight_requires_grad: bool = False,
) -> None:
    """Compile the L2-clip, gated-output, RMSNorm-cast, residual-add, and (for Mini) message-gate Triton kernels on
    ``device``. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_NORM_GATE_DTYPES:
        return
    pos = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0)
    for dim in head_dims:
        if not (1 <= dim <= MAX_FUSED_L2_CLIP_DIM):
            continue
        x = torch.zeros((1, 8, 2, dim), device=device, dtype=dtype, requires_grad=True)
        out = inkling2_l2_clip(x, 8.0)
        torch.autograd.grad(out.sum(), x)
        scale = torch.ones((2, dim), device=device, dtype=dtype, requires_grad=scale_requires_grad)
        for alpha in (0.0, 0.1):
            x2 = torch.zeros((1, 8, 2, dim), device=device, dtype=dtype, requires_grad=True)
            out2 = inkling2_l2_clip(
                x2,
                8.0,
                scale=scale,
                position_ids=pos if alpha else None,
                log_scaling_alpha=alpha,
                log_scaling_n_floor=8.0,
            )
            targets = [x2, scale] if scale_requires_grad else [x2]
            torch.autograd.grad(out2.sum(), targets)

    a = torch.zeros((8, 64), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((8, 64), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(inkling2_sigmoid_mul(a, g).sum(), (a, g))

    # Warm mixed-dtype residual adds (bf16+bf16->fp32, bf16+bf16->bf16, and fp32+bf16->bf16).
    r_a = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
    r_b = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(inkling2_add_cast(r_a, r_b, torch.float32).sum(), (r_a, r_b))
    torch.autograd.grad(inkling2_add_cast(r_a, r_b, dtype).sum(), (r_a, r_b))
    r_f = torch.zeros((1, 8, 64), device=device, dtype=torch.float32, requires_grad=True)
    torch.autograd.grad(inkling2_add_cast(r_f, r_b, dtype).sum(), (r_f, r_b))

    # Warm RMSNorm + cast (single-pass at hidden_size or tiled when hidden_size > 4096) for 1D, weightless, and multi-Q.
    warm_h = hidden_size if hidden_size > 0 else 64
    w_1d = torch.ones((warm_h,), device=device, dtype=dtype, requires_grad=norm_weight_requires_grad)
    for in_dt in sorted({torch.float32, dtype}, key=str):
        x_in = torch.zeros((1, 4, warm_h), device=device, dtype=in_dt, requires_grad=True)
        y_1d = inkling2_rmsnorm_cast(x_in, w_1d, 1e-6, dtype)
        torch.autograd.grad(y_1d.sum(), [x_in, w_1d] if norm_weight_requires_grad else [x_in])
    x_f32 = torch.zeros((1, 4, warm_h), device=device, dtype=torch.float32, requires_grad=True)
    y_nw = inkling2_rmsnorm_cast(x_f32, None, 1e-6, dtype)
    torch.autograd.grad(y_nw.sum(), x_f32)
    x_q = torch.zeros((1, 4, 3, warm_h), device=device, dtype=torch.float32, requires_grad=True)
    w_q = torch.ones((3, warm_h), device=device, dtype=dtype, requires_grad=norm_weight_requires_grad)
    y_q = inkling2_rmsnorm_cast(x_q, w_q, 1e-6, dtype)
    torch.autograd.grad(y_q.sum(), [x_q, w_q] if norm_weight_requires_grad else [x_q])

    if has_message_gate:
        for h_dtype in {dtype, torch.float32}:
            h = torch.zeros((1, 4, warm_h), device=device, dtype=h_dtype, requires_grad=True)
            m = torch.zeros((1, 4, warm_h), device=device, dtype=torch.float32, requires_grad=True)
            cat1 = inkling2_dual_rmsnorm_concat(h, m, 1e-6, dtype)
            torch.autograd.grad(cat1.sum(), (h, m))
            nh = torch.zeros((1, 4, warm_h), device=device, dtype=dtype, requires_grad=True)
            cat2 = inkling2_dual_rmsnorm_concat(h, m, 1e-6, dtype, prenormed_hidden=nh)
            torch.autograd.grad(cat2.sum(), (nh, m))
            for gate_dtype in {dtype, torch.float32}:
                fl = torch.zeros((1, 4, warm_h), device=device, dtype=gate_dtype, requires_grad=True)
                ml = torch.zeros((1, 4, warm_h), device=device, dtype=gate_dtype, requires_grad=True)
                mix = inkling2_message_gate_mix(h, m, fl, ml)
                torch.autograd.grad(mix.sum(), (h, m, fl, ml))
                mix_n = inkling2_message_gate_mix_rmsnorm(h, m, fl, ml, w_1d, 1e-6, dtype)
                targets = [h, m, fl, ml, w_1d] if norm_weight_requires_grad else [h, m, fl, ml]
                torch.autograd.grad(mix_n.sum(), targets)
            if warm_h <= _MAX_SINGLE_PASS_H:
                m_qkv = torch.zeros((1, 4, 3, warm_h), device=device, dtype=torch.float32, requires_grad=True)
                dw_p = torch.zeros((3, 16, 2 * warm_h), device=device, dtype=dtype)
                uw_p = torch.zeros((3, 2 * warm_h, 16), device=device, dtype=dtype)
                y_s = inkling2_batched_qkv_message_gate_norm(
                    h, m_qkv, w_1d, dw_p, uw_p, 1e-6, 1e-6, dtype, shared_h=True
                )
                t_s = [h, m_qkv, w_1d] if norm_weight_requires_grad else [h, m_qkv]
                torch.autograd.grad(y_s.sum(), t_s)
                h_3 = torch.zeros((3, 1, 4, warm_h), device=device, dtype=h_dtype, requires_grad=True)
                y_f = inkling2_batched_qkv_message_gate_norm(
                    h_3, m_qkv, w_q, dw_p, uw_p, 1e-6, 1e-6, dtype, shared_h=False
                )
                t_f = [h_3, m_qkv, w_q] if norm_weight_requires_grad else [h_3, m_qkv]
                torch.autograd.grad(y_f.sum(), t_f)
