"""Fused Triton kernels for Inkling 2's L2-clip norms (``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``), gated output
projection (``attn * sigmoid(gate)``), and Inkling-2-Mini's message gate (dual unweighted RMSNorm+concat and fused
dual-tanh mix epilogue)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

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
_DS_MAX_TILES = 64
_DS_MIN_ROWS_PER_TILE = 256


def supports_inkling2_norms_gates() -> bool:
    """Whether the Triton backend for Inkling 2 norms and gates is importable."""
    return triton is not None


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


if triton is not None:

    @triton.jit(
        do_not_specialize=["n_rows", "S", "H", "D", "sp_b"],
        do_not_specialize_on_alignment=["x_ptr", "scale_ptr", "out_ptr"],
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
        sp_b,
        threshold,
        alpha,
        inv_n_floor,
        HAS_SCALE: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` forward in fp32 registers."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        rows = row0 + tl.arange(0, ROWS)
        r_mask = rows < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        mask = r_mask[:, None] & d_mask[None, :]

        x = tl.load(x_ptr + rows[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            h_idx = rows % H
            s_vec = tl.load(scale_ptr + h_idx[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            z = x * s_vec
        else:
            z = x

        norm = tl.sqrt(tl.sum(z * z, axis=1))
        factor = tl.minimum(threshold / (norm + 1e-6), 1.0)

        if HAS_LOG_SCALE:
            bs = rows // H
            b_idx = bs // S
            s_idx = bs % S
            pos = tl.load(pos_ptr + b_idx * sp_b + s_idx, mask=r_mask, other=0).to(tl.float32)
            ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
            tau = 1.0 + alpha * tl.log(ratio)
            factor = factor * tau

        out = z * factor[:, None]
        tl.store(out_ptr + rows[:, None] * D + d_offs[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows", "S", "H", "D", "sp_b", "write_dx", "write_dz"],
        do_not_specialize_on_alignment=["x_ptr", "scale_ptr", "dy_ptr", "dx_ptr"],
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
    ):
        """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` input backward (and optional ``dz`` save for
        atomic-free ``d_scale`` reduction)."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        rows = row0 + tl.arange(0, ROWS)
        r_mask = rows < n_rows
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        mask = r_mask[:, None] & d_mask[None, :]

        x = tl.load(x_ptr + rows[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + rows[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        if HAS_SCALE:
            h_idx = rows % H
            s_vec = tl.load(scale_ptr + h_idx[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            z = x * s_vec
        else:
            z = x

        if HAS_LOG_SCALE:
            bs = rows // H
            b_idx = bs // S
            s_idx = bs % S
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
            tl.store(dz_ptr + rows[:, None] * D + d_offs[None, :], dz, mask=mask)
        if write_dx != 0:
            dx = dz
            if HAS_SCALE:
                dx = dz * s_vec
            tl.store(dx_ptr + rows[:, None] * D + d_offs[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_tokens", "H", "D", "rows_per_tile"],
        do_not_specialize_on_alignment=["x_ptr", "dz_ptr"],
    )
    def _l2_clip_bwd_dscale_partial_kernel(
        x_ptr,
        dz_ptr,
        ds_partial_ptr,
        n_tokens,
        H,
        D,
        rows_per_tile,
        BLOCK_D: tl.constexpr,
    ):
        """Atomic-free two-stage ``d_scale`` reduction over token rows for each ``(tile, head)``."""
        tid = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        t_start = tl.program_id(0) * rows_per_tile
        t_end = tl.minimum(t_start + rows_per_tile, n_tokens)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for t_i in range(t_start, t_end):
            row = tl.cast(t_i, tl.int64) * H + h
            x = tl.load(x_ptr + row * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dz = tl.load(dz_ptr + row * D + d_offs, mask=d_mask, other=0.0)
            acc += dz * x

        tl.store(ds_partial_ptr + (tid * H + h) * D + d_offs, acc, mask=d_mask)

    @triton.jit(
        do_not_specialize=["n_rows", "width", "sx", "sg"],
        do_not_specialize_on_alignment=["x_ptr", "g_ptr", "out_ptr"],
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
    ):
        """Fused ``x * sigmoid(g)`` in fp32 registers."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
            out = x * tl.sigmoid(g)
            tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows", "width", "sx", "sg", "sdy"],
        do_not_specialize_on_alignment=["x_ptr", "g_ptr", "dy_ptr", "dx_ptr", "dg_ptr"],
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
    ):
        """Fused backward of ``x * sigmoid(g)`` in fp32 registers."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * sdy + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if WRITE_DX:
                dx = dy * sig
                tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            if WRITE_DG:
                x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
                dg = dy * x * sig * (1.0 - sig)
                tl.store(dg_ptr + row * width + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["H", "sh", "sm"],
        do_not_specialize_on_alignment=["h_ptr", "m_ptr", "out_ptr"],
    )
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
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """One token row: fuse unweighted RMSNorm on ``hidden`` (or direct copy if ``PRENORMED_H``) and ``message``
        into contiguous ``[B*S, 2*H]`` in the target projection dtype."""
        row = tl.program_id(0).to(tl.int64)
        h_base = row * sh
        m_base = row * sm
        out_base = row * (2 * H)

        sq_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if not PRENORMED_H:
            sq_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                sq_h += xh * xh
                sq_m += xm * xm
            rstd_h = tl.rsqrt(tl.sum(sq_h, axis=0) / H + eps)
            rstd_m = tl.rsqrt(tl.sum(sq_m, axis=0) / H + eps)
            tl.store(rstd_h_ptr + row, rstd_h)
            tl.store(rstd_m_ptr + row, rstd_m)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_h
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_m
                tl.store(out_ptr + out_base + offs, xh.to(out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptr + out_base + H + offs, xm.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                sq_m += xm * xm
            rstd_m = tl.rsqrt(tl.sum(sq_m, axis=0) / H + eps)
            tl.store(rstd_m_ptr + row, rstd_m)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                nh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0)
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_m
                tl.store(out_ptr + out_base + offs, nh.to(out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptr + out_base + H + offs, xm.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["H", "sh", "sm", "sdcat", "write_dh", "write_dm"],
        do_not_specialize_on_alignment=["h_ptr", "m_ptr", "dcat_ptr", "dh_ptr", "dm_ptr"],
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
        write_dh,
        write_dm,
        PRENORMED_H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """One token row backward of dual unweighted RMSNorm + concat."""
        row = tl.program_id(0).to(tl.int64)
        h_base = row * sh
        m_base = row * sm
        dcat_base = row * sdcat

        if write_dh != 0:
            if PRENORMED_H:
                for h0 in range(0, H, BLOCK_H):
                    offs = h0 + tl.arange(0, BLOCK_H)
                    mask = offs < H
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0)
                    tl.store(dh_ptr + row * H + offs, gh.to(dh_ptr.dtype.element_ty), mask=mask)
            else:
                rstd_h = tl.load(rstd_h_ptr + row)
                dot_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for h0 in range(0, H, BLOCK_H):
                    offs = h0 + tl.arange(0, BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dot_h += gh * xh
                coeff_h = (rstd_h * rstd_h * rstd_h) * (tl.sum(dot_h, axis=0) / H)
                for h0 in range(0, H, BLOCK_H):
                    offs = h0 + tl.arange(0, BLOCK_H)
                    mask = offs < H
                    xh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
                    gh = tl.load(dcat_ptr + dcat_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dxh = gh * rstd_h - coeff_h * xh
                    tl.store(dh_ptr + row * H + offs, dxh.to(dh_ptr.dtype.element_ty), mask=mask)

        if write_dm != 0:
            rstd_m = tl.load(rstd_m_ptr + row)
            dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                gm = tl.load(dcat_ptr + dcat_base + H + offs, mask=mask, other=0.0).to(tl.float32)
                dot_m += gm * xm
            coeff_m = (rstd_m * rstd_m * rstd_m) * (tl.sum(dot_m, axis=0) / H)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                xm = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
                gm = tl.load(dcat_ptr + dcat_base + H + offs, mask=mask, other=0.0).to(tl.float32)
                dxm = gm * rstd_m - coeff_m * xm
                tl.store(dm_ptr + row * H + offs, dxm.to(dm_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows", "width", "sh", "sm", "sf", "sg"],
        do_not_specialize_on_alignment=["h_ptr", "m_ptr", "f_ptr", "g_ptr", "out_ptr"],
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
    ):
        """Fused ``(1 - tanh(f_logits)) * h + tanh(g_logits) * m`` writing fp32 output."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            h = tl.load(h_ptr + row * sh + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + row * sm + cols, mask=mask, other=0.0).to(tl.float32)
            f = _tl_tanh(tl.load(f_ptr + row * sf + cols, mask=mask, other=0.0).to(tl.float32))
            g = _tl_tanh(tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32))
            out = (1.0 - f) * h + g * m
            tl.store(out_ptr + row * width + cols, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "width",
            "sh",
            "sm",
            "sf",
            "sg",
            "sdy",
            "write_dh",
            "write_dm",
            "write_df",
            "write_dg",
        ],
        do_not_specialize_on_alignment=[
            "h_ptr",
            "m_ptr",
            "f_ptr",
            "g_ptr",
            "dy_ptr",
            "dh_ptr",
            "dm_ptr",
            "df_ptr",
            "dg_ptr",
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
    ):
        """Fused backward of ``(1 - tanh(f_logits)) * h + tanh(g_logits) * m``."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            dy = tl.load(dy_ptr + row * sdy + cols, mask=mask, other=0.0).to(tl.float32)
            if (write_dh != 0) | (write_df != 0):
                f = _tl_tanh(tl.load(f_ptr + row * sf + cols, mask=mask, other=0.0).to(tl.float32))
                if write_dh != 0:
                    dh = dy * (1.0 - f)
                    tl.store(dh_ptr + row * width + cols, dh.to(dh_ptr.dtype.element_ty), mask=mask)
                if write_df != 0:
                    h = tl.load(h_ptr + row * sh + cols, mask=mask, other=0.0).to(tl.float32)
                    df = -dy * h * (1.0 - f * f)
                    tl.store(df_ptr + row * width + cols, df.to(df_ptr.dtype.element_ty), mask=mask)
            if (write_dm != 0) | (write_dg != 0):
                g = _tl_tanh(tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32))
                if write_dm != 0:
                    dm = dy * g
                    tl.store(dm_ptr + row * width + cols, dm.to(dm_ptr.dtype.element_ty), mask=mask)
                if write_dg != 0:
                    m = tl.load(m_ptr + row * sm + cols, mask=mask, other=0.0).to(tl.float32)
                    dg = dy * m * (1.0 - g * g)
                    tl.store(dg_ptr + row * width + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)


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
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        s = None if scale is None else scale.contiguous()
        b_size, seq_len, num_heads, head_dim = x.shape
        n_rows = b_size * seq_len * num_heads
        out = torch.empty_like(x)

        if n_rows > 0 and head_dim > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            rows = 32 if block_d <= 32 else 8
            has_scale = s is not None
            has_log = pos_i32 is not None and alpha != 0.0
            s_arg = s if s is not None else x
            p_arg = pos_i32 if pos_i32 is not None else x
            _l2_clip_fwd_kernel[(triton.cdiv(n_rows, rows),)](
                x,
                s_arg,
                p_arg,
                out,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                sp_b,
                float(threshold),
                float(alpha),
                1.0 / float(n_floor),
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                BLOCK_D=block_d,
                ROWS=rows,
                num_warps=4,
            )

        ctx.save_for_backward(x, s, pos_i32)
        ctx.threshold = float(threshold)
        ctx.alpha = float(alpha)
        ctx.n_floor = float(n_floor)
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

        dx = torch.empty_like(x) if needs_x else None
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
            num_warps=4,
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
                rows_per_tile,
                BLOCK_D=block_d,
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
                num_warps=4,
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
                num_warps=4,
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
                PRENORMED_H=prenormed_h,
                BLOCK_H=_NORM_BLOCK_H,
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
                int(needs_h),
                int(needs_m),
                PRENORMED_H=ctx.prenormed_h,
                BLOCK_H=_NORM_BLOCK_H,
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
                num_warps=4,
            )
        return (
            None if dh is None else dh.view(shape),
            None if dm is None else dm.view(shape),
            None if df is None else df.view(shape),
            None if dg is None else dg.view(shape),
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
            pos_i32 = position_ids.to(device=hidden_states.device, dtype=torch.int32)
            if not pos_i32.is_contiguous():
                pos_i32 = pos_i32.contiguous()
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


def warm_inkling2_norms_gates_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    head_dims: tuple[int, ...] = (16, 128),
    has_message_gate: bool = False,
    scale_requires_grad: bool = False,
) -> None:
    """Compile the L2-clip, gated-output, and (for Mini) message-gate Triton kernels on ``device``. Rank-local."""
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

    if has_message_gate:
        for h_dtype in {dtype, torch.float32}:
            h = torch.zeros((1, 8, 64), device=device, dtype=h_dtype, requires_grad=True)
            m = torch.zeros((1, 8, 64), device=device, dtype=torch.float32, requires_grad=True)
            cat1 = inkling2_dual_rmsnorm_concat(h, m, 1e-6, dtype)
            torch.autograd.grad(cat1.sum(), (h, m))
            nh = torch.zeros((1, 8, 64), device=device, dtype=h_dtype, requires_grad=True)
            cat2 = inkling2_dual_rmsnorm_concat(h, m, 1e-6, dtype, prenormed_hidden=nh)
            torch.autograd.grad(cat2.sum(), (nh, m))
            for gate_dtype in {dtype, torch.float32}:
                fl = torch.zeros((1, 8, 64), device=device, dtype=gate_dtype, requires_grad=True)
                ml = torch.zeros((1, 8, 64), device=device, dtype=gate_dtype, requires_grad=True)
                mix = inkling2_message_gate_mix(h, m, fl, ml)
                torch.autograd.grad(mix.sum(), (h, m, fl, ml))
