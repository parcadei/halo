"""Fused Triton elementwise, normalization, rotary, and residual-gate kernels for Muse Glimmer and Muse Spark. Every
kernel avoids atomics via deterministic two-stage reductions, skips weight-gradient work when weights are frozen, and
falls back cleanly to exact PyTorch math on CPU or when Triton is absent."""

from __future__ import annotations

import math
import os

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.checkpoint_regions import active_tape_sac_region
from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_MAX_REGISTER_HIDDEN = 8192
# Beyond H=2048, fused dx+dw kernels exceed 128 regs/thread at 16 warps; split dx and tiled dw instead.
_MAX_FUSED_DXDW_HIDDEN = 2048
_DW_TILE_H = 512
_MAX_DW_PARTS = 256
_MAX_TILED_DW_PARTS = 128
_MAX_GATE_PARTS = 128
_GATE_BLOCK_H = 1024
_GATE_ROWS = 4
_MAX_ROPE_DIM = 512
_ROPE_BLOCK_H = 8
_SIGMOID_2D_BLOCK_M = 512
_SIGMOID_2D_ROWS = 4
_SIGMOID_4D_BLOCK_H = 4
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _norm_launch_config(hidden_size: int) -> tuple[int, int]:
    block_h = triton.next_power_of_2(hidden_size)
    num_warps = 16 if block_h >= 8192 else (8 if block_h >= 2048 else 4)
    return block_h, num_warps


_SM90_TANH_CACHE: dict[int, bool] = {}


def _use_sm90_hw_tanh(device: torch.device) -> bool:
    """Use Hopper+ ``tanh.approx.f32`` PTX (``|err| <= 2e-6``) outside Triton interpret mode."""
    if device.type != "cuda":
        return False
    if os.environ.get("TRITON_INTERPRET", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    if not torch.cuda.is_available():
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM90_TANH_CACHE.get(dev_idx)
    if cached is None:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        cached = major >= 9
        _SM90_TANH_CACHE[dev_idx] = cached
    return cached


def _is_div8_aligned(size: int, *tensors: torch.Tensor | None) -> bool:
    """Whether ``size`` is 8-element aligned and every provided tensor base pointer is 16-byte aligned."""
    if size % 8 != 0:
        return False
    return all(tensor is None or tensor.data_ptr() % 16 == 0 for tensor in tensors)


def _supports_triton_norm(x: torch.Tensor, weight: torch.Tensor, hidden_size: int) -> bool:
    return (
        triton is not None
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype in _FUSED_DTYPES
        and weight.dtype in _FUSED_DTYPES
        and weight.ndim == 1
        and weight.shape[0] == hidden_size
        and 0 < hidden_size <= _MAX_REGISTER_HIDDEN
    )


if triton is not None:

    @triton.jit
    def _fast_tanh(x, USE_HW_TANH: tl.constexpr):
        if USE_HW_TANH:
            return tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
            )
        return tl.math.tanh(x)

    @triton.jit
    def _fast_gate_sigmoids(gw, USE_HW_TANH: tl.constexpr):
        if USE_HW_TANH:
            t_gw = _fast_tanh(0.5 * gw, USE_HW_TANH)
            return 0.5 + 0.5 * t_gw, 0.5 - 0.5 * t_gw
        return tl.sigmoid(gw), tl.sigmoid(-gw)

    @triton.jit(do_not_specialize=["n_rows"])
    def _centered_rms_norm_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden_size,
        eps,
        ADD_IN_WEIGHT_DTYPE: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / hidden_size + eps)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w_f32
            normed = (x_f32 * rstd * scale).to(x_ptr.dtype.element_ty)
            if HAS_RESIDUAL:
                res = tl.load(res_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                out = (res.to(tl.float32) + normed.to(tl.float32)).to(out_ptr.dtype.element_ty)
            else:
                out = normed.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row_off + cols, out, mask=mask, eviction_policy="evict_first")
            tl.store(rstd_ptr + row_id, rstd)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows"])
    def _centered_rms_norm_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        hidden_size,
        ADD_IN_WEIGHT_DTYPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w_f32
            rstd = tl.load(rstd_ptr + row_id)
            g = dy * scale
            dot = tl.sum(g * x_f32, axis=0) / hidden_size
            dx = rstd * (g - x_f32 * (rstd * rstd * dot))
            tl.store(dx_ptr + row_off + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows", "n_parts"])
    def _centered_rms_norm_bwd_dxdw_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        n_parts,
        hidden_size,
        ADD_IN_WEIGHT_DTYPE: tl.constexpr,
        COMPUTE_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        part_id = tl.program_id(0)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if part_id < n_parts:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w_f32
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                row_off = row_i64 * h_dim
                dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                rstd = tl.load(rstd_ptr + row_i64)
                dw_acc += dy * (x_f32 * rstd)
                if COMPUTE_DX:
                    g = dy * scale
                    dot = tl.sum(g * x_f32, axis=0) / hidden_size
                    dx = rstd * (g - x_f32 * (rstd * rstd * dot))
                    tl.store(
                        dx_ptr + row_off + cols,
                        dx.to(dx_ptr.dtype.element_ty),
                        mask=mask,
                        eviction_policy="evict_first",
                    )
            tl.store(partial_dw_ptr + part_id.to(tl.int64) * h_dim + cols, dw_acc, mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows", "n_parts", "hidden_size"])
    def _centered_rms_norm_bwd_dw_tiled_kernel(
        dy_ptr,
        x_ptr,
        rstd_ptr,
        partial_dw_ptr,
        n_rows,
        n_parts,
        hidden_size,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        part_id = tl.program_id(0)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if part_id < n_parts:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                row_off = row_i64 * h_dim
                dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                rstd = tl.load(rstd_ptr + row_i64)
                dw_acc += dy * (x_f32 * rstd)
            tl.store(partial_dw_ptr + part_id.to(tl.int64) * h_dim + cols, dw_acc, mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows"])
    def _input_scaled_rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden_size,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            row_off = row_id * hidden_size
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            u = (x_f32 * scale).to(x_dtype).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(u * u, axis=0) / hidden_size + eps)
            y = (u * rstd).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row_off + cols, y, mask=mask, eviction_policy="evict_first")
            tl.store(rstd_ptr + row_id, rstd)

    @triton.jit(do_not_specialize=["n_rows"])
    def _input_scaled_rms_norm_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dot_ptr,
        n_rows,
        hidden_size,
        COMPUTE_DX: tl.constexpr,
        WRITE_DOT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            row_off = row_id * hidden_size
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            u = (x_f32 * scale).to(x_dtype).to(tl.float32)
            rstd = tl.load(rstd_ptr + row_id)
            y = u * rstd
            dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dot = tl.sum(dy * y, axis=0) / hidden_size
            if WRITE_DOT:
                tl.store(dot_ptr + row_id, dot)
            if COMPUTE_DX:
                du = rstd * (dy - y * dot)
                # Reload 16 KiB w from L1 rather than keeping scale live across the reduction at H=8192.
                w_reload = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                scale_reload = (1.0 + w_reload).to(w_dtype).to(tl.float32)
                dx = du * scale_reload
                tl.store(
                    dx_ptr + row_off + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
                )

    @triton.jit(do_not_specialize=["n_rows", "n_parts", "hidden_size"])
    def _input_scaled_rms_norm_bwd_dw_tiled_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dot_ptr,
        partial_dw_ptr,
        n_rows,
        n_parts,
        hidden_size,
        BLOCK_H: tl.constexpr,
    ):
        part_id = tl.program_id(0)
        if part_id < n_parts:
            cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                row_off = row_i64 * hidden_size
                dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                u = (x_f32 * scale).to(x_dtype).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_i64)
                dot = tl.load(dot_ptr + row_i64)
                y = u * rstd
                du = rstd * (dy - y * dot)
                dw_acc += du * x_f32
            tl.store(partial_dw_ptr + part_id.to(tl.int64) * hidden_size + cols, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_parts"])
    def _input_scaled_rms_norm_bwd_dxdw_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        n_parts,
        hidden_size,
        COMPUTE_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        part_id = tl.program_id(0)
        if part_id < n_parts:
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                row_off = row_i64 * hidden_size
                dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                u = (x_f32 * scale).to(x_dtype).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_i64)
                y = u * rstd
                dot = tl.sum(dy * y, axis=0) / hidden_size
                du = rstd * (dy - y * dot)
                dw_acc += du * x_f32
                if COMPUTE_DX:
                    dx = du * scale
                    tl.store(
                        dx_ptr + row_off + cols,
                        dx.to(dx_ptr.dtype.element_ty),
                        mask=mask,
                        eviction_policy="evict_first",
                    )
            tl.store(partial_dw_ptr + part_id.to(tl.int64) * hidden_size + cols, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "hidden_size"])
    def _residual_gate_fwd_kernel(
        res_ptr,
        hid_ptr,
        gate_ptr,
        out_ptr,
        n_rows,
        hidden_size,
        temperature,
        eps,
        BLOCK_H: tl.constexpr,
        ROWS: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        if DIVISIBLE_8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
        col_mask = cols < h_dim
        w = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) / temperature
        beta, neg_sig = _fast_gate_sigmoids(w, USE_HW_TANH)
        alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), eps))
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            off = row * h_dim + cols
            res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
            hid = tl.load(hid_ptr + off, mask=mask, other=0.0).to(tl.float32)
            out = alpha * res + beta * hid
            tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "hidden_size"])
    def _residual_gate_bwd_dx_kernel(
        dy_ptr,
        gate_ptr,
        dres_ptr,
        dhid_ptr,
        n_rows,
        hidden_size,
        temperature,
        eps,
        COMPUTE_DRES: tl.constexpr,
        COMPUTE_DHID: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        if DIVISIBLE_8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
        col_mask = cols < h_dim
        w = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) / temperature
        beta, neg_sig = _fast_gate_sigmoids(w, USE_HW_TANH)
        alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), eps))
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            off = row * h_dim + cols
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if COMPUTE_DRES:
                tl.store(dres_ptr + off, (dy * alpha).to(dres_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DHID:
                tl.store(dhid_ptr + off, (dy * beta).to(dhid_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_parts", "hidden_size"])
    def _residual_gate_bwd_all_kernel(
        dy_ptr,
        res_ptr,
        hid_ptr,
        gate_ptr,
        dres_ptr,
        dhid_ptr,
        partial_dg_ptr,
        n_rows,
        n_parts,
        hidden_size,
        temperature,
        eps,
        COMPUTE_DRES: tl.constexpr,
        COMPUTE_DHID: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        part_id = tl.program_id(0)
        if part_id < n_parts:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            col_mask = cols < h_dim
            w = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(w, USE_HW_TANH)
            radicand = neg_sig * (1.0 + beta)
            alpha = tl.sqrt(tl.maximum(radicand, eps))
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            d_alpha = tl.zeros((BLOCK_H,), dtype=tl.float32)
            d_beta = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                off = (row * one_i64) * h_dim + cols
                dy = tl.load(dy_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                res = tl.load(res_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                hid = tl.load(hid_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                d_alpha += dy * res
                d_beta += dy * hid
                if COMPUTE_DRES:
                    tl.store(dres_ptr + off, (dy * alpha).to(dres_ptr.dtype.element_ty), mask=col_mask)
                if COMPUTE_DHID:
                    tl.store(dhid_ptr + off, (dy * beta).to(dhid_ptr.dtype.element_ty), mask=col_mask)
            dv = tl.where(radicand >= eps, d_alpha / (2.0 * alpha), 0.0)
            dg_part = (beta * neg_sig * (d_beta - 2.0 * beta * dv)) / temperature
            tl.store(partial_dg_ptr + part_id.to(tl.int64) * h_dim + cols, dg_part, mask=col_mask)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "num_q_heads",
            "num_kv_heads",
            "sq0",
            "sq1",
            "sq2",
            "sk0",
            "sk1",
            "sk2",
            "soq0",
            "soq1",
            "soq2",
            "sok0",
            "sok1",
            "sok2",
            "sc0",
            "sc1",
            "ss0",
            "ss1",
        ]
    )
    def _rope_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        n_tokens,
        seq_len,
        num_q_heads,
        num_kv_heads,
        half_d,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        soq0,
        soq1,
        soq2,
        sok0,
        sok1,
        sok2,
        sc0,
        sc1,
        ss0,
        ss1,
        IS_BACKWARD: tl.constexpr,
        DO_Q: tl.constexpr,
        DO_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid < n_tokens:
            b = pid // seq_len
            s = pid % seq_len
            d = tl.arange(0, BLOCK_HALF_D)
            d_mask = d < half_d
            cos_base = b * sc0 + s * sc1
            sin_base = b * ss0 + s * ss1
            c1 = tl.load(cos_ptr + cos_base + d, mask=d_mask, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + half_d + d, mask=d_mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + d, mask=d_mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + half_d + d, mask=d_mask, other=0.0).to(tl.float32)
            h_offs = tl.arange(0, BLOCK_H)

            if DO_Q:
                q_in_base = b * sq0 + s * sq2
                q_out_base = b * soq0 + s * soq2
                for h_start in range(0, num_q_heads, BLOCK_H):
                    h = h_start + h_offs
                    mask = (h[:, None] < num_q_heads) & d_mask[None, :]
                    in_ptrs = q_ptr + q_in_base + h[:, None].to(tl.int64) * sq1 + d[None, :]
                    out_ptrs = q_out_ptr + q_out_base + h[:, None].to(tl.int64) * soq1 + d[None, :]
                    x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(in_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    if IS_BACKWARD:
                        y1 = x1 * c1[None, :] + x2 * s2[None, :]
                        y2 = x2 * c2[None, :] - x1 * s1[None, :]
                    else:
                        y1 = x1 * c1[None, :] - x2 * s1[None, :]
                        y2 = x2 * c2[None, :] + x1 * s2[None, :]
                    tl.store(out_ptrs, y1.to(q_out_ptr.dtype.element_ty), mask=mask)
                    tl.store(out_ptrs + half_d, y2.to(q_out_ptr.dtype.element_ty), mask=mask)

            if DO_K:
                k_in_base = b * sk0 + s * sk2
                k_out_base = b * sok0 + s * sok2
                for h_start in range(0, num_kv_heads, BLOCK_H):
                    h = h_start + h_offs
                    mask = (h[:, None] < num_kv_heads) & d_mask[None, :]
                    in_ptrs = k_ptr + k_in_base + h[:, None].to(tl.int64) * sk1 + d[None, :]
                    out_ptrs = k_out_ptr + k_out_base + h[:, None].to(tl.int64) * sok1 + d[None, :]
                    x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(in_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    if IS_BACKWARD:
                        y1 = x1 * c1[None, :] + x2 * s2[None, :]
                        y2 = x2 * c2[None, :] - x1 * s1[None, :]
                    else:
                        y1 = x1 * c1[None, :] - x2 * s1[None, :]
                        y2 = x2 * c2[None, :] + x1 * s2[None, :]
                    tl.store(out_ptrs, y1.to(k_out_ptr.dtype.element_ty), mask=mask)
                    tl.store(out_ptrs + half_d, y2.to(k_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "width", "sa0", "sg0"])
    def _sigmoid_mul_2d_fwd_kernel(
        a_ptr,
        g_ptr,
        out_ptr,
        n_rows,
        width,
        sa0,
        sg0,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            a = tl.load(a_ptr + row * sa0 + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * sg0 + cols, mask=mask, other=0.0).to(tl.float32)
            out = a * tl.sigmoid(g)
            tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "width", "sa0", "sg0"])
    def _sigmoid_mul_2d_bwd_kernel(
        a_ptr,
        g_ptr,
        dout_ptr,
        da_ptr,
        dg_ptr,
        n_rows,
        width,
        sa0,
        sg0,
        COMPUTE_DA: tl.constexpr,
        COMPUTE_DG: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            a = tl.load(a_ptr + row * sa0 + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * sg0 + cols, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if COMPUTE_DA:
                tl.store(da_ptr + row * width + cols, (dout * sig).to(da_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DG:
                dg = dout * a * sig * (1.0 - sig)
                tl.store(dg_ptr + row * width + cols, dg.to(dg_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "sa0", "sa1", "sa2", "sg0"])
    def _sigmoid_mul_4d_fwd_kernel(
        a_ptr,
        g_ptr,
        out_ptr,
        n_tokens,
        seq_len,
        num_heads,
        head_dim,
        sa0,
        sa1,
        sa2,
        sg0,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_tok = tl.program_id(0).to(tl.int64)
        if pid_tok < n_tokens:
            b = pid_tok // seq_len
            s = pid_tok % seq_len
            h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
            d = tl.arange(0, BLOCK_D)
            mask = (h[:, None] < num_heads) & (d[None, :] < head_dim)
            width = num_heads * head_dim
            a_ptrs = a_ptr + b * sa0 + s * sa1 + h[:, None] * sa2 + d[None, :]
            g_ptrs = g_ptr + pid_tok * sg0 + h[:, None] * head_dim + d[None, :]
            out_ptrs = out_ptr + pid_tok * width + h[:, None] * head_dim + d[None, :]
            a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
            out = a * tl.sigmoid(g)
            tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "sa0", "sa1", "sa2", "sg0"])
    def _sigmoid_mul_4d_bwd_kernel(
        a_ptr,
        g_ptr,
        dout_ptr,
        da_ptr,
        dg_ptr,
        n_tokens,
        seq_len,
        num_heads,
        head_dim,
        sa0,
        sa1,
        sa2,
        sg0,
        COMPUTE_DA: tl.constexpr,
        COMPUTE_DG: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_tok = tl.program_id(0).to(tl.int64)
        if pid_tok < n_tokens:
            b = pid_tok // seq_len
            s = pid_tok % seq_len
            h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
            d = tl.arange(0, BLOCK_D)
            mask = (h[:, None] < num_heads) & (d[None, :] < head_dim)
            width = num_heads * head_dim
            a_ptrs = a_ptr + b * sa0 + s * sa1 + h[:, None] * sa2 + d[None, :]
            g_ptrs = g_ptr + pid_tok * sg0 + h[:, None] * head_dim + d[None, :]
            flat_ptrs = pid_tok * width + h[:, None] * head_dim + d[None, :]
            a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + flat_ptrs, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if COMPUTE_DA:
                tl.store(da_ptr + flat_ptrs, (dout * sig).to(da_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DG:
                dg = dout * a * sig * (1.0 - sig)
                tl.store(dg_ptr + flat_ptrs, dg.to(dg_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "num_q_heads",
            "num_kv_heads",
            "sq0",
            "sq1",
            "sq2",
            "sk0",
            "sk1",
            "sk2",
            "sc0",
            "sc1",
            "ss0",
            "ss1",
        ]
    )
    def _qk_norm_scale_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        n_tokens,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        half_d,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sc0,
        sc1,
        ss0,
        ss1,
        qk_scale,
        eps,
        HAS_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if pid < n_tokens:
            b = pid // seq_len
            s = pid % seq_len
            d = tl.arange(0, BLOCK_HALF_D)
            d_mask = d < half_d
            d_i64 = d.to(tl.int64)
            if HAS_ROPE:
                cos_base = b * sc0 + s * sc1
                sin_base = b * ss0 + s * ss1
                c1 = tl.load(cos_ptr + cos_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base + half_d + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                s1 = tl.load(sin_ptr + sin_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base + half_d + d_i64, mask=d_mask, other=0.0).to(tl.float32)
            h_offs = tl.arange(0, BLOCK_H)
            q_dtype = q_ptr.dtype.element_ty
            k_dtype = k_ptr.dtype.element_ty
            q_in_base = b * sq0 + s * sq1
            for h_start in range(0, num_q_heads, BLOCK_H):
                h = h_start + h_offs
                h_mask = h < num_q_heads
                h_i64 = h.to(tl.int64)
                mask = h_mask[:, None] & d_mask[None, :]
                in_ptrs = q_ptr + q_in_base + h_i64[:, None] * sq2 + d_i64[None, :]
                x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(in_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / head_dim + eps)
                tl.store(rstd_q_ptr + pid * num_q_heads + h_i64, rstd, mask=h_mask)
                u1 = (x1 * rstd[:, None]).to(q_dtype).to(tl.float32)
                u2 = (x2 * rstd[:, None]).to(q_dtype).to(tl.float32)
                v1 = (u1 * qk_scale).to(q_dtype).to(tl.float32)
                v2 = (u2 * qk_scale).to(q_dtype).to(tl.float32)
                if HAS_ROPE:
                    y1 = v1 * c1[None, :] - v2 * s1[None, :]
                    y2 = v2 * c2[None, :] + v1 * s2[None, :]
                else:
                    y1 = v1
                    y2 = v2
                out_ptrs = q_out_ptr + (pid * num_q_heads + h_i64[:, None]) * head_dim + d_i64[None, :]
                tl.store(out_ptrs, y1.to(q_out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptrs + half_d, y2.to(q_out_ptr.dtype.element_ty), mask=mask)

            k_in_base = b * sk0 + s * sk1
            for h_start in range(0, num_kv_heads, BLOCK_H):
                h = h_start + h_offs
                h_mask = h < num_kv_heads
                h_i64 = h.to(tl.int64)
                mask = h_mask[:, None] & d_mask[None, :]
                in_ptrs = k_ptr + k_in_base + h_i64[:, None] * sk2 + d_i64[None, :]
                x1 = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(in_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / head_dim + eps)
                tl.store(rstd_k_ptr + pid * num_kv_heads + h_i64, rstd, mask=h_mask)
                u1 = (x1 * rstd[:, None]).to(k_dtype).to(tl.float32)
                u2 = (x2 * rstd[:, None]).to(k_dtype).to(tl.float32)
                if HAS_ROPE:
                    y1 = u1 * c1[None, :] - u2 * s1[None, :]
                    y2 = u2 * c2[None, :] + u1 * s2[None, :]
                else:
                    y1 = u1
                    y2 = u2
                out_ptrs = k_out_ptr + (pid * num_kv_heads + h_i64[:, None]) * head_dim + d_i64[None, :]
                tl.store(out_ptrs, y1.to(k_out_ptr.dtype.element_ty), mask=mask)
                tl.store(out_ptrs + half_d, y2.to(k_out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "num_q_heads",
            "num_kv_heads",
            "sq0",
            "sq1",
            "sq2",
            "sk0",
            "sk1",
            "sk2",
            "sdq0",
            "sdq1",
            "sdq2",
            "sdk0",
            "sdk1",
            "sdk2",
            "sc0",
            "sc1",
            "ss0",
            "ss1",
        ]
    )
    def _qk_norm_scale_rope_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        dq_in_ptr,
        dk_in_ptr,
        n_tokens,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        half_d,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sdq0,
        sdq1,
        sdq2,
        sdk0,
        sdk1,
        sdk2,
        sc0,
        sc1,
        ss0,
        ss1,
        qk_scale,
        HAS_ROPE: tl.constexpr,
        DO_Q: tl.constexpr,
        DO_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if pid < n_tokens:
            b = pid // seq_len
            s = pid % seq_len
            d = tl.arange(0, BLOCK_HALF_D)
            d_mask = d < half_d
            d_i64 = d.to(tl.int64)
            if HAS_ROPE:
                cos_base = b * sc0 + s * sc1
                sin_base = b * ss0 + s * ss1
                c1 = tl.load(cos_ptr + cos_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base + half_d + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                s1 = tl.load(sin_ptr + sin_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base + half_d + d_i64, mask=d_mask, other=0.0).to(tl.float32)
            h_offs = tl.arange(0, BLOCK_H)

            if DO_Q:
                q_in_base = b * sq0 + s * sq1
                dq_out_base = b * sdq0 + s * sdq2
                for h_start in range(0, num_q_heads, BLOCK_H):
                    h = h_start + h_offs
                    h_mask = h < num_q_heads
                    h_i64 = h.to(tl.int64)
                    mask = h_mask[:, None] & d_mask[None, :]
                    dy_ptrs = dq_out_ptr + dq_out_base + h_i64[:, None] * sdq1 + d_i64[None, :]
                    dy1 = tl.load(dy_ptrs, mask=mask, other=0.0).to(tl.float32)
                    dy2 = tl.load(dy_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    if HAS_ROPE:
                        dv1 = dy1 * c1[None, :] + dy2 * s2[None, :]
                        dv2 = dy2 * c2[None, :] - dy1 * s1[None, :]
                    else:
                        dv1 = dy1
                        dv2 = dy2
                    g1 = dv1 * qk_scale
                    g2 = dv2 * qk_scale
                    x_ptrs = q_ptr + q_in_base + h_i64[:, None] * sq2 + d_i64[None, :]
                    x1 = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_q_ptr + pid * num_q_heads + h_i64, mask=h_mask, other=0.0)
                    dot = tl.sum(g1 * x1 + g2 * x2, axis=1) / head_dim
                    r2_dot = (rstd * rstd * dot)[:, None]
                    dx1 = rstd[:, None] * (g1 - x1 * r2_dot)
                    dx2 = rstd[:, None] * (g2 - x2 * r2_dot)
                    out_ptrs = dq_in_ptr + (pid * num_q_heads + h_i64[:, None]) * head_dim + d_i64[None, :]
                    tl.store(out_ptrs, dx1.to(dq_in_ptr.dtype.element_ty), mask=mask)
                    tl.store(out_ptrs + half_d, dx2.to(dq_in_ptr.dtype.element_ty), mask=mask)

            if DO_K:
                k_in_base = b * sk0 + s * sk1
                dk_out_base = b * sdk0 + s * sdk2
                for h_start in range(0, num_kv_heads, BLOCK_H):
                    h = h_start + h_offs
                    h_mask = h < num_kv_heads
                    h_i64 = h.to(tl.int64)
                    mask = h_mask[:, None] & d_mask[None, :]
                    dy_ptrs = dk_out_ptr + dk_out_base + h_i64[:, None] * sdk1 + d_i64[None, :]
                    dy1 = tl.load(dy_ptrs, mask=mask, other=0.0).to(tl.float32)
                    dy2 = tl.load(dy_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    if HAS_ROPE:
                        g1 = dy1 * c1[None, :] + dy2 * s2[None, :]
                        g2 = dy2 * c2[None, :] - dy1 * s1[None, :]
                    else:
                        g1 = dy1
                        g2 = dy2
                    x_ptrs = k_ptr + k_in_base + h_i64[:, None] * sk2 + d_i64[None, :]
                    x1 = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptrs + half_d, mask=mask, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_k_ptr + pid * num_kv_heads + h_i64, mask=h_mask, other=0.0)
                    dot = tl.sum(g1 * x1 + g2 * x2, axis=1) / head_dim
                    r2_dot = (rstd * rstd * dot)[:, None]
                    dx1 = rstd[:, None] * (g1 - x1 * r2_dot)
                    dx2 = rstd[:, None] * (g2 - x2 * r2_dot)
                    out_ptrs = dk_in_ptr + (pid * num_kv_heads + h_i64[:, None]) * head_dim + d_i64[None, :]
                    tl.store(out_ptrs, dx1.to(dk_in_ptr.dtype.element_ty), mask=mask)
                    tl.store(out_ptrs + half_d, dx2.to(dk_in_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "sa0", "sa1", "sa2", "sg0"])
    def _rms_norm_sigmoid_mul_4d_fwd_kernel(
        a_ptr,
        g_ptr,
        out_ptr,
        rstd_ptr,
        n_tokens,
        seq_len,
        num_heads,
        head_dim,
        sa0,
        sa1,
        sa2,
        sg0,
        eps,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_tok = tl.program_id(0).to(tl.int64)
        if pid_tok < n_tokens:
            b = pid_tok // seq_len
            s = pid_tok % seq_len
            h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
            h_mask = h < num_heads
            d = tl.arange(0, BLOCK_D)
            d_i64 = d.to(tl.int64)
            mask = h_mask[:, None] & (d[None, :] < head_dim)
            a_ptrs = a_ptr + b * sa0 + s * sa1 + h[:, None] * sa2 + d_i64[None, :]
            g_ptrs = g_ptr + pid_tok * sg0 + h[:, None] * head_dim + d_i64[None, :]
            out_ptrs = out_ptr + (pid_tok * num_heads + h[:, None]) * head_dim + d_i64[None, :]
            a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(a * a, axis=1) / head_dim + eps)
            tl.store(rstd_ptr + pid_tok * num_heads + h, rstd, mask=h_mask)
            normed = (a * rstd[:, None]).to(a_ptr.dtype.element_ty).to(tl.float32)
            g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
            out = normed * tl.sigmoid(g)
            tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "sa0", "sa1", "sa2", "sg0"])
    def _rms_norm_sigmoid_mul_4d_bwd_kernel(
        a_ptr,
        g_ptr,
        rstd_ptr,
        dout_ptr,
        da_ptr,
        dg_ptr,
        n_tokens,
        seq_len,
        num_heads,
        head_dim,
        sa0,
        sa1,
        sa2,
        sg0,
        COMPUTE_DA: tl.constexpr,
        COMPUTE_DG: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_tok = tl.program_id(0).to(tl.int64)
        if pid_tok < n_tokens:
            b = pid_tok // seq_len
            s = pid_tok % seq_len
            h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
            h_mask = h < num_heads
            d = tl.arange(0, BLOCK_D)
            d_i64 = d.to(tl.int64)
            mask = h_mask[:, None] & (d[None, :] < head_dim)
            a_ptrs = a_ptr + b * sa0 + s * sa1 + h[:, None] * sa2 + d_i64[None, :]
            g_ptrs = g_ptr + pid_tok * sg0 + h[:, None] * head_dim + d_i64[None, :]
            flat_ptrs = (pid_tok * num_heads + h[:, None]) * head_dim + d_i64[None, :]
            a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + pid_tok * num_heads + h, mask=h_mask, other=0.0)
            dout = tl.load(dout_ptr + flat_ptrs, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if COMPUTE_DG:
                normed = (a * rstd[:, None]).to(a_ptr.dtype.element_ty).to(tl.float32)
                dg = dout * normed * sig * (1.0 - sig)
                tl.store(dg_ptr + flat_ptrs, dg.to(dg_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DA:
                d_normed = dout * sig
                dot = tl.sum(d_normed * a, axis=1) / head_dim
                da = rstd[:, None] * (d_normed - a * (rstd * rstd * dot)[:, None])
                tl.store(da_ptr + flat_ptrs, da.to(da_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _centered_rms_norm_res_add_and_norm_fwd_kernel(
        res_ptr,
        x_ptr,
        w1_ptr,
        w2_ptr,
        mid_ptr,
        ffn_in_ptr,
        rstd1_ptr,
        rstd2_ptr,
        n_rows,
        hidden_size,
        post_eps,
        pre_eps,
        ADD_IN_WEIGHT_DTYPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / hidden_size + post_eps)
            w1_f32 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale1 = (1.0 + w1_f32).to(w1_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w1_f32
            normed1 = (x_f32 * rstd1 * scale1).to(x_ptr.dtype.element_ty)
            res = tl.load(res_ptr + row_off + cols, mask=mask, other=0.0)
            mid = (res.to(tl.float32) + normed1.to(tl.float32)).to(mid_ptr.dtype.element_ty)
            tl.store(mid_ptr + row_off + cols, mid, mask=mask)
            tl.store(rstd1_ptr + row_id, rstd1)
            mid_f32 = mid.to(tl.float32)
            rstd2 = tl.rsqrt(tl.sum(mid_f32 * mid_f32, axis=0) / hidden_size + pre_eps)
            w2_f32 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale2 = (1.0 + w2_f32).to(w2_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w2_f32
            ffn_in = (mid_f32 * rstd2 * scale2).to(ffn_in_ptr.dtype.element_ty)
            tl.store(ffn_in_ptr + row_off + cols, ffn_in, mask=mask)
            tl.store(rstd2_ptr + row_id, rstd2)

    @triton.jit(do_not_specialize=["n_rows"])
    def _centered_rms_norm_res_add_and_norm_bwd_dx_kernel(
        dmid_ptr,
        dffn_ptr,
        x_ptr,
        mid_ptr,
        w1_ptr,
        w2_ptr,
        rstd1_ptr,
        rstd2_ptr,
        dres_ptr,
        dx_ptr,
        n_rows,
        hidden_size,
        ADD_IN_WEIGHT_DTYPE: tl.constexpr,
        HAS_DMID: tl.constexpr,
        HAS_DFFN: tl.constexpr,
        WRITE_DRES: tl.constexpr,
        COMPUTE_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            if HAS_DFFN:
                dffn = tl.load(dffn_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                mid_f32 = tl.load(mid_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                w2_f32 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                scale2 = (
                    (1.0 + w2_f32).to(w2_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w2_f32
                )
                rstd2 = tl.load(rstd2_ptr + row_id)
                g2 = dffn * scale2
                dot2 = tl.sum(g2 * mid_f32, axis=0) / hidden_size
                d_mid_tot = rstd2 * (g2 - mid_f32 * (rstd2 * rstd2 * dot2))
            else:
                d_mid_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if HAS_DMID:
                d_mid_tot = d_mid_tot + tl.load(dmid_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            if WRITE_DRES:
                tl.store(dres_ptr + row_off + cols, d_mid_tot.to(dres_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DX:
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                w1_f32 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                scale1 = (
                    (1.0 + w1_f32).to(w1_ptr.dtype.element_ty).to(tl.float32) if ADD_IN_WEIGHT_DTYPE else 1.0 + w1_f32
                )
                rstd1 = tl.load(rstd1_ptr + row_id)
                g1 = d_mid_tot * scale1
                dot1 = tl.sum(g1 * x_f32, axis=0) / hidden_size
                dx = rstd1 * (g1 - x_f32 * (rstd1 * rstd1 * dot1))
                tl.store(dx_ptr + row_off + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_res_gate_and_centered_norm_fwd_kernel(
        res_ptr,
        x_ptr,
        gate_ptr,
        w2_ptr,
        mid_ptr,
        ffn_in_ptr,
        rstd1_ptr,
        rstd2_ptr,
        n_rows,
        hidden_size,
        post_eps,
        temperature,
        gate_eps,
        pre_eps,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / hidden_size + post_eps)
            normed1 = (x_f32 * rstd1).to(x_ptr.dtype.element_ty).to(tl.float32)
            tl.store(rstd1_ptr + row_id, rstd1)
            res_f32 = tl.load(res_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            gw = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
            alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), gate_eps))
            mid = (alpha * res_f32 + beta * normed1).to(mid_ptr.dtype.element_ty)
            tl.store(mid_ptr + row_off + cols, mid, mask=mask)
            mid_f32 = mid.to(tl.float32)
            rstd2 = tl.rsqrt(tl.sum(mid_f32 * mid_f32, axis=0) / hidden_size + pre_eps)
            w2_f32 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale2 = (1.0 + w2_f32).to(w2_ptr.dtype.element_ty).to(tl.float32)
            ffn_in = (mid_f32 * rstd2 * scale2).to(ffn_in_ptr.dtype.element_ty)
            tl.store(ffn_in_ptr + row_off + cols, ffn_in, mask=mask)
            tl.store(rstd2_ptr + row_id, rstd2)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_res_gate_and_centered_norm_bwd_dx_kernel(
        dmid_ptr,
        dffn_ptr,
        x_ptr,
        mid_ptr,
        gate_ptr,
        w2_ptr,
        rstd1_ptr,
        rstd2_ptr,
        dmid_tot_ptr,
        dres_ptr,
        dx_ptr,
        n_rows,
        hidden_size,
        temperature,
        gate_eps,
        HAS_DMID: tl.constexpr,
        HAS_DFFN: tl.constexpr,
        WRITE_DMID: tl.constexpr,
        COMPUTE_DRES: tl.constexpr,
        COMPUTE_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            if HAS_DFFN:
                dffn = tl.load(dffn_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                mid_f32 = tl.load(mid_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                w2_f32 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                scale2 = (1.0 + w2_f32).to(w2_ptr.dtype.element_ty).to(tl.float32)
                rstd2 = tl.load(rstd2_ptr + row_id)
                g2 = dffn * scale2
                dot2 = tl.sum(g2 * mid_f32, axis=0) / hidden_size
                d_mid_tot = rstd2 * (g2 - mid_f32 * (rstd2 * rstd2 * dot2))
            else:
                d_mid_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if HAS_DMID:
                d_mid_tot = d_mid_tot + tl.load(dmid_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            if WRITE_DMID:
                tl.store(dmid_tot_ptr + row_off + cols, d_mid_tot.to(dmid_tot_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DRES or COMPUTE_DX:
                gw = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32) / temperature
                beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
                if COMPUTE_DRES:
                    alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), gate_eps))
                    tl.store(dres_ptr + row_off + cols, (d_mid_tot * alpha).to(dres_ptr.dtype.element_ty), mask=mask)
                if COMPUTE_DX:
                    d_normed = d_mid_tot * beta
                    x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                    rstd1 = tl.load(rstd1_ptr + row_id)
                    dot1 = tl.sum(d_normed * x_f32, axis=0) / hidden_size
                    dx = rstd1 * (d_normed - x_f32 * (rstd1 * rstd1 * dot1))
                    tl.store(dx_ptr + row_off + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_parts", "hidden_size"])
    def _normed_res_gate_bwd_dg_tiled_kernel(
        dmid_tot_ptr,
        res_ptr,
        x_ptr,
        rstd1_ptr,
        gate_ptr,
        partial_dg_ptr,
        n_rows,
        n_parts,
        hidden_size,
        temperature,
        gate_eps,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        part_id = tl.program_id(0)
        if part_id < n_parts:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            col_mask = cols < h_dim
            x_dtype = x_ptr.dtype.element_ty
            gw = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
            radicand = neg_sig * (1.0 + beta)
            alpha = tl.sqrt(tl.maximum(radicand, gate_eps))
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            d_alpha = tl.zeros((BLOCK_H,), dtype=tl.float32)
            d_beta = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                off = row_i64 * h_dim + cols
                dy = tl.load(dmid_tot_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                res = tl.load(res_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                x_f32 = tl.load(x_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                rstd1 = tl.load(rstd1_ptr + row_i64)
                normed1 = (x_f32 * rstd1).to(x_dtype).to(tl.float32)
                d_alpha += dy * res
                d_beta += dy * normed1
            dv = tl.where(radicand >= gate_eps, d_alpha / (2.0 * alpha), 0.0)
            dg_part = (beta * neg_sig * (d_beta - 2.0 * beta * dv)) / temperature
            tl.store(partial_dg_ptr + part_id.to(tl.int64) * h_dim + cols, dg_part, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _input_scaled_rms_norm_res_gate_fwd_kernel(
        res_ptr,
        x_ptr,
        w_ptr,
        gate_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden_size,
        norm_eps,
        temperature,
        gate_eps,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            u = (x_f32 * scale).to(x_dtype).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(u * u, axis=0) / hidden_size + norm_eps)
            normed = (u * rstd).to(x_dtype).to(tl.float32)
            tl.store(rstd_ptr + row_id, rstd)
            res_f32 = tl.load(res_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            gw = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
            alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), gate_eps))
            out = (alpha * res_f32 + beta * normed).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row_off + cols, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _input_scaled_rms_norm_res_gate_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        gate_ptr,
        rstd_ptr,
        dres_ptr,
        dx_ptr,
        dot_ptr,
        n_rows,
        hidden_size,
        temperature,
        gate_eps,
        COMPUTE_DRES: tl.constexpr,
        COMPUTE_DX: tl.constexpr,
        WRITE_DOT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            mask = cols < h_dim
            row_off = row_id * h_dim
            dy = tl.load(dy_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            gw = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
            if COMPUTE_DRES:
                alpha = tl.sqrt(tl.maximum(neg_sig * (1.0 + beta), gate_eps))
                tl.store(dres_ptr + row_off + cols, (dy * alpha).to(dres_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DX or WRITE_DOT:
                d_normed = dy * beta
                x_dtype = x_ptr.dtype.element_ty
                w_dtype = w_ptr.dtype.element_ty
                x_f32 = tl.load(x_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
                w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
                u = (x_f32 * scale).to(x_dtype).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_id)
                y = u * rstd
                dot = tl.sum(d_normed * y, axis=0) / hidden_size
                if WRITE_DOT:
                    tl.store(dot_ptr + row_id, dot)
                if COMPUTE_DX:
                    du = rstd * (d_normed - y * dot)
                    # Reload 16 KiB w from L1 rather than keeping scale live across the reduction at H=8192.
                    w_reload = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    scale_reload = (1.0 + w_reload).to(w_dtype).to(tl.float32)
                    dx = du * scale_reload
                    tl.store(dx_ptr + row_off + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_parts", "hidden_size"])
    def _input_scaled_rms_norm_res_gate_bwd_param_tiled_kernel(
        dy_ptr,
        res_ptr,
        x_ptr,
        w_ptr,
        gate_ptr,
        rstd_ptr,
        dot_ptr,
        partial_dw_ptr,
        partial_dg_ptr,
        n_rows,
        n_parts,
        hidden_size,
        temperature,
        gate_eps,
        COMPUTE_DW: tl.constexpr,
        COMPUTE_DG: tl.constexpr,
        BLOCK_H: tl.constexpr,
        DIVISIBLE_8: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
    ):
        part_id = tl.program_id(0)
        if part_id < n_parts:
            h_dim = tl.multiple_of(hidden_size, 8) if DIVISIBLE_8 else hidden_size
            cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            if DIVISIBLE_8:
                cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
            col_mask = cols < h_dim
            x_dtype = x_ptr.dtype.element_ty
            w_dtype = w_ptr.dtype.element_ty
            w_f32 = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            scale = (1.0 + w_f32).to(w_dtype).to(tl.float32)
            gw = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) / temperature
            beta, neg_sig = _fast_gate_sigmoids(gw, USE_HW_TANH)
            radicand = neg_sig * (1.0 + beta)
            alpha = tl.sqrt(tl.maximum(radicand, gate_eps))
            rows_per_part = (n_rows + n_parts - 1) // n_parts
            start_row = part_id * rows_per_part
            end_row = tl.minimum(start_row + rows_per_part, n_rows)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            d_alpha = tl.zeros((BLOCK_H,), dtype=tl.float32)
            d_beta = tl.zeros((BLOCK_H,), dtype=tl.float32)
            one_i64 = tl.full([], 1, tl.int64)
            for row in range(start_row, end_row):
                row_i64 = row * one_i64
                off = row_i64 * h_dim + cols
                dy = tl.load(dy_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                x_f32 = tl.load(x_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                u = (x_f32 * scale).to(x_dtype).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_i64)
                y = u * rstd
                if COMPUTE_DW:
                    dot = tl.load(dot_ptr + row_i64)
                    du = rstd * (dy * beta - y * dot)
                    dw_acc += du * x_f32
                if COMPUTE_DG:
                    res = tl.load(res_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
                    y_rounded = y.to(x_dtype).to(tl.float32)
                    d_alpha += dy * res
                    d_beta += dy * y_rounded
            if COMPUTE_DW:
                tl.store(partial_dw_ptr + part_id.to(tl.int64) * h_dim + cols, dw_acc, mask=col_mask)
            if COMPUTE_DG:
                dv = tl.where(radicand >= gate_eps, d_alpha / (2.0 * alpha), 0.0)
                dg_part = (beta * neg_sig * (d_beta - 2.0 * beta * dv)) / temperature
                tl.store(partial_dg_ptr + part_id.to(tl.int64) * h_dim + cols, dg_part, mask=col_mask)


def _centered_scale_torch(weight: torch.Tensor, add_in_weight_dtype: bool) -> torch.Tensor:
    if add_in_weight_dtype:
        return (1.0 + weight).float()
    return 1.0 + weight.float()


def _centered_rms_norm_bwd_impl(
    grad_out_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    add_in_weight_dtype: bool,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden_size = x_2d.shape
    if n_rows == 0:
        dx = torch.zeros_like(x_2d) if needs_dx else None
        dw = torch.zeros_like(weight) if needs_dw else None
        return dx, dw
    if _supports_triton_norm(x_2d, weight, hidden_size):
        block_h, num_warps = _norm_launch_config(hidden_size)
        use_pdl = triton_pdl_enabled(x_2d.device)
        pdl = pdl_launch_kwargs(use_pdl)
        dx = torch.empty_like(x_2d) if needs_dx else None
        if not needs_dw or hidden_size > _MAX_FUSED_DXDW_HIDDEN:
            if needs_dx:
                _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                    grad_out_2d,
                    x_2d,
                    weight,
                    rstd,
                    dx,
                    n_rows,
                    hidden_size,
                    ADD_IN_WEIGHT_DTYPE=add_in_weight_dtype,
                    BLOCK_H=block_h,
                    DIVISIBLE_8=_is_div8_aligned(hidden_size, grad_out_2d, x_2d, weight, dx),
                    USE_PDL=use_pdl,
                    num_warps=num_warps,
                    **pdl,
                )
            if not needs_dw:
                return dx, None
            n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
            partial_dw = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
            grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
            _centered_rms_norm_bwd_dw_tiled_kernel[grid](
                grad_out_2d,
                x_2d,
                rstd,
                partial_dw,
                n_rows,
                n_parts,
                hidden_size,
                BLOCK_H=_DW_TILE_H,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, grad_out_2d, x_2d, partial_dw),
                USE_PDL=use_pdl,
                num_warps=4,
                **pdl,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
            return dx, dw
        n_parts = min(n_rows, _MAX_DW_PARTS)
        partial_dw = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
        dx_arg = dx if dx is not None else x_2d
        _centered_rms_norm_bwd_dxdw_kernel[(n_parts,)](
            grad_out_2d,
            x_2d,
            weight,
            rstd,
            dx_arg,
            partial_dw,
            n_rows,
            n_parts,
            hidden_size,
            ADD_IN_WEIGHT_DTYPE=add_in_weight_dtype,
            COMPUTE_DX=needs_dx,
            BLOCK_H=block_h,
            DIVISIBLE_8=_is_div8_aligned(hidden_size, grad_out_2d, x_2d, weight, dx_arg, partial_dw),
            USE_PDL=use_pdl,
            num_warps=num_warps,
            **pdl,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx, dw

    scale = _centered_scale_torch(weight, add_in_weight_dtype)
    dy_f32 = grad_out_2d.float()
    x_f32 = x_2d.float()
    r = rstd.unsqueeze(-1)
    dx = None
    if needs_dx:
        g = dy_f32 * scale
        dot = (g * x_f32).mean(dim=-1, keepdim=True)
        dx = (r * (g - x_f32 * (r * r * dot))).to(x_2d.dtype)
    dw = (dy_f32 * (x_f32 * r)).sum(dim=0).to(weight.dtype) if needs_dw else None
    return dx, dw


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, add_in_weight_dtype: bool) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, hidden_size)
        w = weight.contiguous()
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out = torch.empty_like(x_2d)
            rstd = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif _supports_triton_norm(x_2d, w, hidden_size):
            block_h, num_warps = _norm_launch_config(hidden_size)
            use_pdl = triton_pdl_enabled(x_2d.device)
            pdl = pdl_launch_kwargs(use_pdl)
            out = torch.empty_like(x_2d)
            rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _centered_rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                x_2d,
                w,
                out,
                rstd,
                n_rows,
                hidden_size,
                eps,
                ADD_IN_WEIGHT_DTYPE=add_in_weight_dtype,
                HAS_RESIDUAL=False,
                BLOCK_H=block_h,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, x_2d, w, out),
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl,
            )
        else:
            x_f32 = x_2d.float()
            rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1) + eps)
            scale = _centered_scale_torch(w, add_in_weight_dtype)
            out = (x_f32 * rstd.unsqueeze(-1) * scale).to(x.dtype)

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.orig_shape = orig_shape
        ctx.add_in_weight_dtype = add_in_weight_dtype
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        grad_out_2d = grad_out.contiguous().reshape(-1, x_2d.shape[-1])
        dx, dw = _centered_rms_norm_bwd_impl(
            grad_out_2d,
            x_2d,
            w,
            rstd,
            add_in_weight_dtype=ctx.add_in_weight_dtype,
            needs_dx=ctx.needs_input_grad[0],
            needs_dw=ctx.needs_input_grad[1],
        )
        return (None if dx is None else dx.view(ctx.orig_shape)), dw, None, None


class _CenteredRMSNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_in_weight_dtype: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        res_2d = residual.contiguous().reshape(-1, hidden_size)
        x_2d = x.contiguous().reshape(-1, hidden_size)
        w = weight.contiguous()
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out = torch.empty_like(res_2d)
            rstd = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif (
            _supports_triton_norm(x_2d, w, hidden_size)
            and res_2d.is_cuda
            and res_2d.device == x_2d.device
            and res_2d.shape == x_2d.shape
            and res_2d.dtype in _FUSED_DTYPES
        ):
            block_h, num_warps = _norm_launch_config(hidden_size)
            use_pdl = triton_pdl_enabled(x_2d.device)
            pdl = pdl_launch_kwargs(use_pdl)
            out = torch.empty_like(res_2d)
            rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _centered_rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                res_2d,
                w,
                out,
                rstd,
                n_rows,
                hidden_size,
                eps,
                ADD_IN_WEIGHT_DTYPE=add_in_weight_dtype,
                HAS_RESIDUAL=True,
                BLOCK_H=block_h,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, x_2d, res_2d, w, out),
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl,
            )
        else:
            x_f32 = x_2d.float()
            rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1) + eps)
            scale = _centered_scale_torch(w, add_in_weight_dtype)
            normed = (x_f32 * rstd.unsqueeze(-1) * scale).to(x.dtype)
            out = (res_2d + normed).to(residual.dtype)

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.add_in_weight_dtype = add_in_weight_dtype
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        grad_out_2d = grad_out.contiguous().reshape(-1, x_2d.shape[-1])
        d_res = None
        if ctx.needs_input_grad[0]:
            d_res = grad_out if grad_out.dtype == ctx.res_dtype else grad_out.to(ctx.res_dtype)
        dx, dw = _centered_rms_norm_bwd_impl(
            grad_out_2d,
            x_2d,
            w,
            rstd,
            add_in_weight_dtype=ctx.add_in_weight_dtype,
            needs_dx=ctx.needs_input_grad[1],
            needs_dw=ctx.needs_input_grad[2],
        )
        return d_res, (None if dx is None else dx.view(ctx.orig_shape)), dw, None, None


class _InputScaledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, hidden_size)
        w = weight.contiguous()
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out = torch.empty_like(x_2d)
            rstd = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif _supports_triton_norm(x_2d, w, hidden_size):
            block_h, num_warps = _norm_launch_config(hidden_size)
            out = torch.empty_like(x_2d)
            rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _input_scaled_rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                w,
                out,
                rstd,
                n_rows,
                hidden_size,
                eps,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        else:
            scale = (1.0 + w).float()
            u = (x_2d.float() * scale).to(x.dtype).float()
            rstd = torch.rsqrt(u.pow(2).mean(dim=-1) + eps)
            out = (u * rstd.unsqueeze(-1)).to(x.dtype)

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        n_rows, hidden_size = x_2d.shape
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if n_rows == 0:
            dx = torch.zeros_like(x_2d) if needs_dx else None
            dw = torch.zeros_like(w) if needs_dw else None
            return (None if dx is None else dx.view(ctx.orig_shape)), dw, None
        grad_out_2d = grad_out.contiguous().reshape(-1, hidden_size)
        if _supports_triton_norm(x_2d, w, hidden_size):
            block_h, num_warps = _norm_launch_config(hidden_size)
            dx = torch.empty_like(x_2d) if needs_dx else None
            dx_arg = dx if dx is not None else x_2d
            if not needs_dw:
                if needs_dx:
                    _input_scaled_rms_norm_bwd_dx_kernel[(n_rows,)](
                        grad_out_2d,
                        x_2d,
                        w,
                        rstd,
                        dx_arg,
                        rstd,
                        n_rows,
                        hidden_size,
                        COMPUTE_DX=True,
                        WRITE_DOT=False,
                        BLOCK_H=block_h,
                        num_warps=num_warps,
                    )
                return (None if dx is None else dx.view(ctx.orig_shape)), None, None
            if hidden_size > _MAX_FUSED_DXDW_HIDDEN:
                row_dot = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
                _input_scaled_rms_norm_bwd_dx_kernel[(n_rows,)](
                    grad_out_2d,
                    x_2d,
                    w,
                    rstd,
                    dx_arg,
                    row_dot,
                    n_rows,
                    hidden_size,
                    COMPUTE_DX=needs_dx,
                    WRITE_DOT=True,
                    BLOCK_H=block_h,
                    num_warps=num_warps,
                )
                n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                partial_dw = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
                grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                _input_scaled_rms_norm_bwd_dw_tiled_kernel[grid](
                    grad_out_2d,
                    x_2d,
                    w,
                    rstd,
                    row_dot,
                    partial_dw,
                    n_rows,
                    n_parts,
                    hidden_size,
                    BLOCK_H=_DW_TILE_H,
                    num_warps=4,
                )
                dw = partial_dw.sum(dim=0).to(w.dtype)
                return (None if dx is None else dx.view(ctx.orig_shape)), dw, None
            n_parts = min(n_rows, _MAX_DW_PARTS)
            partial_dw = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
            _input_scaled_rms_norm_bwd_dxdw_kernel[(n_parts,)](
                grad_out_2d,
                x_2d,
                w,
                rstd,
                dx_arg,
                partial_dw,
                n_rows,
                n_parts,
                hidden_size,
                COMPUTE_DX=needs_dx,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(w.dtype)
            return (None if dx is None else dx.view(ctx.orig_shape)), dw, None

        scale = (1.0 + w).float()
        x_f32 = x_2d.float()
        u = (x_f32 * scale).to(x_2d.dtype).float()
        r = rstd.unsqueeze(-1)
        y = u * r
        dy_f32 = grad_out_2d.float()
        dot = (dy_f32 * y).mean(dim=-1, keepdim=True)
        du = r * (dy_f32 - y * dot)
        dx = (du * scale).to(x_2d.dtype).view(ctx.orig_shape) if needs_dx else None
        dw = (du * x_f32).sum(dim=0).to(w.dtype) if needs_dw else None
        return dx, dw, None


class _FusedResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        eps: float,
        save_inputs: bool,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        hidden_size = orig_shape[-1]
        res_2d = residual.contiguous().reshape(-1, hidden_size)
        hid_2d = hidden_states.contiguous().reshape(-1, hidden_size)
        g = gate.contiguous()
        n_rows = res_2d.shape[0]
        temp = float(temperature)
        use_triton = (
            triton is not None
            and res_2d.is_cuda
            and hid_2d.is_cuda
            and g.is_cuda
            and hid_2d.device == res_2d.device
            and g.device == res_2d.device
            and hid_2d.shape == res_2d.shape
            and g.ndim == 1
            and g.shape[0] == hidden_size
            and res_2d.dtype in _FUSED_DTYPES
            and hid_2d.dtype in _FUSED_DTYPES
            and g.dtype in _FUSED_DTYPES
        )

        if n_rows == 0:
            out = torch.empty_like(res_2d)
        elif use_triton:
            out = torch.empty_like(res_2d)
            grid = (triton.cdiv(n_rows, _GATE_ROWS), triton.cdiv(hidden_size, _GATE_BLOCK_H))
            _residual_gate_fwd_kernel[grid](
                res_2d,
                hid_2d,
                g,
                out,
                n_rows,
                hidden_size,
                temp,
                eps,
                BLOCK_H=_GATE_BLOCK_H,
                ROWS=_GATE_ROWS,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, res_2d, hid_2d, g, out),
                USE_HW_TANH=_use_sm90_hw_tanh(res_2d.device),
            )
        else:
            w = g.float() / temp
            beta = torch.sigmoid(w)
            alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
            out = (alpha * res_2d.float() + beta * hid_2d.float()).to(residual.dtype)

        # Skip pinning activation copies when gate is frozen (e.g. LoRA), saving 2*N*H*2B per residual gate.
        ctx.save_for_backward(res_2d if save_inputs else None, hid_2d if save_inputs else None, g)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.hid_dtype = hidden_states.dtype
        ctx.res_device = residual.device
        ctx.hid_device = hidden_states.device
        ctx.use_triton = use_triton
        ctx.temperature = temp
        ctx.eps = eps
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        res_2d, hid_2d, g = ctx.saved_tensors
        hidden_size = ctx.orig_shape[-1]
        n_rows = math.prod(ctx.orig_shape[:-1]) if len(ctx.orig_shape) > 1 else 1
        needs_dres, needs_dhid, needs_dg = ctx.needs_input_grad[:3]
        if n_rows == 0:
            dres = torch.zeros(ctx.orig_shape, device=ctx.res_device, dtype=ctx.res_dtype) if needs_dres else None
            dhid = torch.zeros(ctx.orig_shape, device=ctx.hid_device, dtype=ctx.hid_dtype) if needs_dhid else None
            dg = torch.zeros_like(g) if needs_dg else None
            return dres, dhid, dg, None, None, None

        dy_2d = grad_out.contiguous().reshape(-1, hidden_size)
        if ctx.use_triton and dy_2d.is_cuda and dy_2d.device == g.device and dy_2d.dtype in _FUSED_DTYPES:
            dres = (
                torch.empty((n_rows, hidden_size), device=ctx.res_device, dtype=ctx.res_dtype) if needs_dres else None
            )
            dhid = (
                torch.empty((n_rows, hidden_size), device=ctx.hid_device, dtype=ctx.hid_dtype) if needs_dhid else None
            )
            dres_arg = dres if dres is not None else dy_2d
            dhid_arg = dhid if dhid is not None else dy_2d
            if not needs_dg:
                if needs_dres or needs_dhid:
                    grid = (triton.cdiv(n_rows, _GATE_ROWS), triton.cdiv(hidden_size, _GATE_BLOCK_H))
                    _residual_gate_bwd_dx_kernel[grid](
                        dy_2d,
                        g,
                        dres_arg,
                        dhid_arg,
                        n_rows,
                        hidden_size,
                        ctx.temperature,
                        ctx.eps,
                        COMPUTE_DRES=needs_dres,
                        COMPUTE_DHID=needs_dhid,
                        BLOCK_H=_GATE_BLOCK_H,
                        ROWS=_GATE_ROWS,
                        DIVISIBLE_8=_is_div8_aligned(hidden_size, dy_2d, g, dres_arg, dhid_arg),
                        USE_HW_TANH=_use_sm90_hw_tanh(dy_2d.device),
                    )
                return (
                    None if dres is None else dres.view(ctx.orig_shape),
                    None if dhid is None else dhid.view(ctx.orig_shape),
                    None,
                    None,
                    None,
                    None,
                )
            n_parts = min(n_rows, _MAX_GATE_PARTS)
            partial_dg = torch.empty((n_parts, hidden_size), device=g.device, dtype=torch.float32)
            grid = (n_parts, triton.cdiv(hidden_size, _GATE_BLOCK_H))
            _residual_gate_bwd_all_kernel[grid](
                dy_2d,
                res_2d,
                hid_2d,
                g,
                dres_arg,
                dhid_arg,
                partial_dg,
                n_rows,
                n_parts,
                hidden_size,
                ctx.temperature,
                ctx.eps,
                COMPUTE_DRES=needs_dres,
                COMPUTE_DHID=needs_dhid,
                BLOCK_H=_GATE_BLOCK_H,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, dy_2d, res_2d, hid_2d, g, dres_arg, dhid_arg, partial_dg),
                USE_HW_TANH=_use_sm90_hw_tanh(dy_2d.device),
            )
            dg = partial_dg.sum(dim=0).to(g.dtype)
            return (
                None if dres is None else dres.view(ctx.orig_shape),
                None if dhid is None else dhid.view(ctx.orig_shape),
                dg,
                None,
                None,
                None,
            )

        w = g.float() / ctx.temperature
        beta = torch.sigmoid(w)
        neg_sig = torch.sigmoid(-w)
        radicand = neg_sig * (1.0 + beta)
        alpha = torch.sqrt(torch.clamp(radicand, min=ctx.eps))
        dy_f32 = dy_2d.float()
        dres = (dy_f32 * alpha).to(ctx.res_dtype).view(ctx.orig_shape) if needs_dres else None
        dhid = (dy_f32 * beta).to(ctx.hid_dtype).view(ctx.orig_shape) if needs_dhid else None
        dg = None
        if needs_dg:
            d_alpha = (dy_f32 * res_2d.float()).sum(dim=0)
            d_beta = (dy_f32 * hid_2d.float()).sum(dim=0)
            dv = torch.where(radicand >= ctx.eps, d_alpha / (2.0 * alpha), torch.zeros_like(d_alpha))
            dg = ((beta * neg_sig * (d_beta - 2.0 * beta * dv)) / ctx.temperature).to(g.dtype)
        return dres, dhid, dg, None, None, None


def _rope_torch(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, is_backward: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    half_d = q.shape[-1] // 2
    c1 = cos[..., :half_d].unsqueeze(1).float()
    c2 = cos[..., half_d:].unsqueeze(1).float()
    s1 = sin[..., :half_d].unsqueeze(1).float()
    s2 = sin[..., half_d:].unsqueeze(1).float()

    def _apply(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half_d].float()
        x2 = x[..., half_d:].float()
        if is_backward:
            y1 = x1 * c1 + x2 * s2
            y2 = x2 * c2 - x1 * s1
        else:
            y1 = x1 * c1 - x2 * s1
            y2 = x2 * c2 + x1 * s2
        return torch.cat((y1, y2), dim=-1).to(x.dtype)

    return _apply(q), _apply(k)


def _launch_rope_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_backward: bool,
    do_q: bool,
    do_k: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    batch, num_q_heads, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    half_d = head_dim // 2
    n_tokens = batch * seq_len
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()

    # [B, S, H, D].transpose(1, 2) keeps [B, H, S, D] shape while matching FA2/FA4 contiguous [B, S, H, D] layout.
    q_out = (
        torch.empty((batch, seq_len, num_q_heads, head_dim), device=q.device, dtype=q.dtype).transpose(1, 2)
        if do_q
        else None
    )
    k_out = (
        torch.empty((batch, seq_len, num_kv_heads, head_dim), device=k.device, dtype=k.dtype).transpose(1, 2)
        if do_k
        else None
    )

    if n_tokens == 0 or (not do_q and not do_k):
        return q_out, k_out

    q_out_arg = q_out if q_out is not None else q
    k_out_arg = k_out if k_out is not None else k
    sc0 = 0 if cos.shape[0] == 1 else cos.stride(0)
    sc1 = 0 if cos.shape[1] == 1 else cos.stride(1)
    ss0 = 0 if sin.shape[0] == 1 else sin.stride(0)
    ss1 = 0 if sin.shape[1] == 1 else sin.stride(1)
    block_half_d = triton.next_power_of_2(half_d)
    _rope_kernel[(n_tokens,)](
        q,
        k,
        cos,
        sin,
        q_out_arg,
        k_out_arg,
        n_tokens,
        seq_len,
        num_q_heads,
        num_kv_heads,
        half_d,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        q_out_arg.stride(0),
        q_out_arg.stride(1),
        q_out_arg.stride(2),
        k_out_arg.stride(0),
        k_out_arg.stride(1),
        k_out_arg.stride(2),
        sc0,
        sc1,
        ss0,
        ss1,
        IS_BACKWARD=is_backward,
        DO_Q=do_q,
        DO_K=do_k,
        BLOCK_H=_ROPE_BLOCK_H,
        BLOCK_HALF_D=block_half_d,
    )
    return q_out, k_out


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, seq_len, head_dim = q.shape
        use_triton = (
            triton is not None
            and q.is_cuda
            and k.is_cuda
            and cos.is_cuda
            and sin.is_cuda
            and k.device == q.device
            and cos.device == q.device
            and sin.device == q.device
            and q.dtype in _FUSED_DTYPES
            and k.dtype == q.dtype
            and cos.dtype in _FUSED_DTYPES
            and sin.dtype in _FUSED_DTYPES
            and k.ndim == 4
            and cos.ndim == 3
            and sin.ndim == 3
            and k.shape[0] == batch
            and k.shape[2] == seq_len
            and k.shape[3] == head_dim
            and cos.shape[0] in (1, batch)
            and sin.shape[0] in (1, batch)
            and cos.shape[1] in (1, seq_len)
            and sin.shape[1] in (1, seq_len)
            and cos.shape[2] == head_dim
            and sin.shape[2] == head_dim
            and head_dim % 2 == 0
            and 0 < head_dim <= _MAX_ROPE_DIM
        )
        if use_triton:
            q_out, k_out = _launch_rope_triton(q, k, cos, sin, is_backward=False, do_q=True, do_k=True)
        else:
            q_out, k_out = _rope_torch(q, k, cos, sin, is_backward=False)
        ctx.save_for_backward(cos, sin)
        ctx.use_triton = use_triton
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        cos, sin = ctx.saved_tensors
        do_q = ctx.needs_input_grad[0] and grad_q is not None
        do_k = ctx.needs_input_grad[1] and grad_k is not None
        if not do_q and not do_k:
            return None, None, None, None
        q_in = grad_q if grad_q is not None else grad_k
        k_in = grad_k if grad_k is not None else grad_q
        if ctx.use_triton:
            dq, dk = _launch_rope_triton(q_in, k_in, cos, sin, is_backward=True, do_q=do_q, do_k=do_k)
        else:
            dq_all, dk_all = _rope_torch(q_in, k_in, cos, sin, is_backward=True)
            dq = dq_all if do_q else None
            dk = dk_all if do_k else None
        return dq, dk, None, None


def _as_row_strided_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View a row-strided 2D/3D tensor (e.g. a column slice of a packed projection) as ``(n_rows, width)`` without
    copying; fall back to ``.contiguous().reshape(-1, width)`` for arbitrary layouts."""
    width = tensor.shape[-1]
    if tensor.ndim == 2 and tensor.stride(-1) == 1:
        return tensor
    if (
        tensor.ndim == 3
        and tensor.stride(-1) == 1
        and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1))
    ):
        return tensor.view(-1, width)
    return tensor.contiguous().reshape(-1, width)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        out_shape = gate_logits.shape
        width = out_shape[-1]
        a_shape = attn_output.shape
        use_triton = (
            triton is not None
            and attn_output.is_cuda
            and gate_logits.is_cuda
            and gate_logits.device == attn_output.device
            and attn_output.dtype in _FUSED_DTYPES
            and gate_logits.dtype == attn_output.dtype
            and attn_output.stride(-1) == 1
        )
        is_strided_4d = use_triton and attn_output.ndim == 4 and not attn_output.is_contiguous()
        g_2d = _as_row_strided_2d(gate_logits)
        n_rows = g_2d.shape[0]

        if n_rows == 0:
            out = torch.empty(out_shape, device=attn_output.device, dtype=attn_output.dtype)
            ctx.save_for_backward(attn_output, g_2d)
            ctx.a_shape = a_shape
            ctx.out_shape = out_shape
            ctx.mode = "empty"
            return out

        if (
            is_strided_4d
            and attn_output.shape[0] * attn_output.shape[1] == n_rows
            and attn_output.shape[2] * attn_output.shape[3] == width
            and attn_output.shape[3] <= _MAX_ROPE_DIM
        ):
            _, seq_len, num_heads, head_dim = attn_output.shape
            out_2d = torch.empty((n_rows, width), device=attn_output.device, dtype=attn_output.dtype)
            grid = (n_rows, triton.cdiv(num_heads, _SIGMOID_4D_BLOCK_H))
            _sigmoid_mul_4d_fwd_kernel[grid](
                attn_output,
                g_2d,
                out_2d,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                attn_output.stride(0),
                attn_output.stride(1),
                attn_output.stride(2),
                g_2d.stride(0),
                BLOCK_H=_SIGMOID_4D_BLOCK_H,
                BLOCK_D=triton.next_power_of_2(head_dim),
            )
            ctx.save_for_backward(attn_output, g_2d)
            ctx.a_shape = a_shape
            ctx.out_shape = out_shape
            ctx.mode = "4d"
            return out_2d.view(out_shape)

        if use_triton:
            a_2d = (
                attn_output.reshape(-1, width)
                if attn_output.is_contiguous()
                else attn_output.contiguous().reshape(-1, width)
            )
            out_2d = torch.empty((n_rows, width), device=attn_output.device, dtype=attn_output.dtype)
            grid = (triton.cdiv(n_rows, _SIGMOID_2D_ROWS), triton.cdiv(width, _SIGMOID_2D_BLOCK_M))
            _sigmoid_mul_2d_fwd_kernel[grid](
                a_2d,
                g_2d,
                out_2d,
                n_rows,
                width,
                a_2d.stride(0),
                g_2d.stride(0),
                BLOCK_M=_SIGMOID_2D_BLOCK_M,
                ROWS=_SIGMOID_2D_ROWS,
            )
            ctx.save_for_backward(a_2d, g_2d)
            ctx.a_shape = a_shape
            ctx.out_shape = out_shape
            ctx.mode = "2d"
            return out_2d.view(out_shape)

        a_flat = attn_output.reshape(*out_shape)
        out = (a_flat.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
        ctx.save_for_backward(a_flat, gate_logits)
        ctx.a_shape = a_shape
        ctx.out_shape = out_shape
        ctx.mode = "eager"
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_saved, g_saved = ctx.saved_tensors
        needs_da, needs_dg = ctx.needs_input_grad[:2]
        if ctx.mode == "empty":
            da = torch.zeros(ctx.a_shape, device=a_saved.device, dtype=a_saved.dtype) if needs_da else None
            dg = torch.zeros(ctx.out_shape, device=g_saved.device, dtype=g_saved.dtype) if needs_dg else None
            return da, dg

        width = ctx.out_shape[-1]
        if ctx.mode == "4d":
            _, seq_len, num_heads, head_dim = a_saved.shape
            n_rows = g_saved.shape[0]
            dout_2d = grad_out.contiguous().reshape(n_rows, width)
            da_2d = torch.empty((n_rows, width), device=a_saved.device, dtype=a_saved.dtype) if needs_da else None
            dg_2d = torch.empty((n_rows, width), device=g_saved.device, dtype=g_saved.dtype) if needs_dg else None
            if needs_da or needs_dg:
                grid = (n_rows, triton.cdiv(num_heads, _SIGMOID_4D_BLOCK_H))
                _sigmoid_mul_4d_bwd_kernel[grid](
                    a_saved,
                    g_saved,
                    dout_2d,
                    da_2d if da_2d is not None else dout_2d,
                    dg_2d if dg_2d is not None else dout_2d,
                    n_rows,
                    seq_len,
                    num_heads,
                    head_dim,
                    a_saved.stride(0),
                    a_saved.stride(1),
                    a_saved.stride(2),
                    g_saved.stride(0),
                    COMPUTE_DA=needs_da,
                    COMPUTE_DG=needs_dg,
                    BLOCK_H=_SIGMOID_4D_BLOCK_H,
                    BLOCK_D=triton.next_power_of_2(head_dim),
                )
            return (
                None if da_2d is None else da_2d.view(ctx.a_shape),
                None if dg_2d is None else dg_2d.view(ctx.out_shape),
            )

        if ctx.mode == "2d":
            n_rows = g_saved.shape[0]
            dout_2d = grad_out.contiguous().reshape(n_rows, width)
            da_2d = torch.empty((n_rows, width), device=a_saved.device, dtype=a_saved.dtype) if needs_da else None
            dg_2d = torch.empty((n_rows, width), device=g_saved.device, dtype=g_saved.dtype) if needs_dg else None
            if needs_da or needs_dg:
                grid = (triton.cdiv(n_rows, _SIGMOID_2D_ROWS), triton.cdiv(width, _SIGMOID_2D_BLOCK_M))
                _sigmoid_mul_2d_bwd_kernel[grid](
                    a_saved,
                    g_saved,
                    dout_2d,
                    da_2d if da_2d is not None else dout_2d,
                    dg_2d if dg_2d is not None else dout_2d,
                    n_rows,
                    width,
                    a_saved.stride(0),
                    g_saved.stride(0),
                    COMPUTE_DA=needs_da,
                    COMPUTE_DG=needs_dg,
                    BLOCK_M=_SIGMOID_2D_BLOCK_M,
                    ROWS=_SIGMOID_2D_ROWS,
                )
            return (
                None if da_2d is None else da_2d.view(ctx.a_shape),
                None if dg_2d is None else dg_2d.view(ctx.out_shape),
            )

        sig = torch.sigmoid(g_saved.float())
        dout_f32 = grad_out.float()
        da = (dout_f32 * sig).to(a_saved.dtype).reshape(ctx.a_shape) if needs_da else None
        dg = (dout_f32 * a_saved.float() * sig * (1.0 - sig)).to(g_saved.dtype) if needs_dg else None
        return da, dg


def _qk_norm_scale_rope_block_h(half_d: int) -> tuple[int, int]:
    block_half_d = triton.next_power_of_2(half_d)
    block_h = 4 if block_half_d >= 64 else 8
    return block_h, block_half_d


class _FusedQKNormScaleRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        qk_scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, num_q_heads, head_dim = q_bshd.shape
        num_kv_heads = k_bshd.shape[2]
        n_tokens = batch * seq_len
        has_rope = cos is not None and sin is not None
        scale_f = float(qk_scale)
        eps_f = float(eps)

        use_triton = (
            triton is not None
            and q_bshd.is_cuda
            and k_bshd.is_cuda
            and k_bshd.device == q_bshd.device
            and q_bshd.dtype in _FUSED_DTYPES
            and k_bshd.dtype == q_bshd.dtype
            and q_bshd.ndim == 4
            and k_bshd.ndim == 4
            and k_bshd.shape[0] == batch
            and k_bshd.shape[1] == seq_len
            and k_bshd.shape[3] == head_dim
            and head_dim % 2 == 0
            and 0 < head_dim <= _MAX_ROPE_DIM
        )
        if use_triton and has_rope:
            assert cos is not None and sin is not None
            use_triton = (
                cos.is_cuda
                and sin.is_cuda
                and cos.device == q_bshd.device
                and sin.device == q_bshd.device
                and cos.dtype in _FUSED_DTYPES
                and sin.dtype in _FUSED_DTYPES
                and cos.ndim == 3
                and sin.ndim == 3
                and cos.shape[0] in (1, batch)
                and sin.shape[0] in (1, batch)
                and cos.shape[1] in (1, seq_len)
                and sin.shape[1] in (1, seq_len)
                and cos.shape[2] == head_dim
                and sin.shape[2] == head_dim
            )

        if n_tokens == 0:
            q_out = torch.empty(
                (batch, seq_len, num_q_heads, head_dim), device=q_bshd.device, dtype=q_bshd.dtype
            ).transpose(1, 2)
            k_out = torch.empty(
                (batch, seq_len, num_kv_heads, head_dim), device=k_bshd.device, dtype=k_bshd.dtype
            ).transpose(1, 2)
            rstd_q = torch.empty((0, num_q_heads), device=q_bshd.device, dtype=torch.float32)
            rstd_k = torch.empty((0, num_kv_heads), device=k_bshd.device, dtype=torch.float32)
        elif use_triton:
            if q_bshd.stride(-1) != 1:
                q_bshd = q_bshd.contiguous()
            if k_bshd.stride(-1) != 1:
                k_bshd = k_bshd.contiguous()
            if has_rope:
                assert cos is not None and sin is not None
                if cos.stride(-1) != 1:
                    cos = cos.contiguous()
                if sin.stride(-1) != 1:
                    sin = sin.contiguous()
                cos_arg, sin_arg = cos, sin
                sc0 = 0 if cos.shape[0] == 1 else cos.stride(0)
                sc1 = 0 if cos.shape[1] == 1 else cos.stride(1)
                ss0 = 0 if sin.shape[0] == 1 else sin.stride(0)
                ss1 = 0 if sin.shape[1] == 1 else sin.stride(1)
            else:
                cos_arg = sin_arg = q_bshd
                sc0 = sc1 = ss0 = ss1 = 0

            q_out_bshd = torch.empty((batch, seq_len, num_q_heads, head_dim), device=q_bshd.device, dtype=q_bshd.dtype)
            k_out_bshd = torch.empty(
                (batch, seq_len, num_kv_heads, head_dim), device=k_bshd.device, dtype=k_bshd.dtype
            )
            rstd_q = torch.empty((n_tokens, num_q_heads), device=q_bshd.device, dtype=torch.float32)
            rstd_k = torch.empty((n_tokens, num_kv_heads), device=k_bshd.device, dtype=torch.float32)
            half_d = head_dim // 2
            block_h, block_half_d = _qk_norm_scale_rope_block_h(half_d)
            use_pdl = triton_pdl_enabled(q_bshd.device)
            pdl = pdl_launch_kwargs(use_pdl)
            _qk_norm_scale_rope_fwd_kernel[(n_tokens,)](
                q_bshd,
                k_bshd,
                cos_arg,
                sin_arg,
                q_out_bshd,
                k_out_bshd,
                rstd_q,
                rstd_k,
                n_tokens,
                seq_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                half_d,
                q_bshd.stride(0),
                q_bshd.stride(1),
                q_bshd.stride(2),
                k_bshd.stride(0),
                k_bshd.stride(1),
                k_bshd.stride(2),
                sc0,
                sc1,
                ss0,
                ss1,
                scale_f,
                eps_f,
                HAS_ROPE=has_rope,
                BLOCK_H=block_h,
                BLOCK_HALF_D=block_half_d,
                USE_PDL=use_pdl,
                **pdl,
            )
            q_out = q_out_bshd.transpose(1, 2)
            k_out = k_out_bshd.transpose(1, 2)
        else:
            q_f32 = q_bshd.float()
            rstd_q = torch.rsqrt(q_f32.pow(2).mean(dim=-1) + eps_f)
            q_norm = (q_f32 * rstd_q.unsqueeze(-1)).to(q_bshd.dtype)
            q_scaled = (q_norm.float() * scale_f).to(q_bshd.dtype)

            k_f32 = k_bshd.float()
            rstd_k = torch.rsqrt(k_f32.pow(2).mean(dim=-1) + eps_f)
            k_norm = (k_f32 * rstd_k.unsqueeze(-1)).to(k_bshd.dtype)

            if has_rope:
                assert cos is not None and sin is not None
                q_out, k_out = _rope_torch(
                    q_scaled.transpose(1, 2), k_norm.transpose(1, 2), cos, sin, is_backward=False
                )
            else:
                q_out = q_scaled.transpose(1, 2)
                k_out = k_norm.transpose(1, 2)

        ctx.save_for_backward(q_bshd, k_bshd, cos if has_rope else None, sin if has_rope else None, rstd_q, rstd_k)
        ctx.use_triton = use_triton
        ctx.has_rope = has_rope
        ctx.qk_scale = scale_f
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        q_bshd, k_bshd, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
        do_q = ctx.needs_input_grad[0] and grad_q is not None
        do_k = ctx.needs_input_grad[1] and grad_k is not None
        if not do_q and not do_k:
            return None, None, None, None, None, None

        batch, seq_len, num_q_heads, head_dim = q_bshd.shape
        num_kv_heads = k_bshd.shape[2]
        n_tokens = batch * seq_len
        if n_tokens == 0:
            dq = torch.zeros_like(q_bshd) if do_q else None
            dk = torch.zeros_like(k_bshd) if do_k else None
            return dq, dk, None, None, None, None

        if ctx.use_triton:
            if do_q:
                assert grad_q is not None
                if grad_q.stride(-1) != 1:
                    grad_q = grad_q.contiguous()
            if do_k:
                assert grad_k is not None
                if grad_k.stride(-1) != 1:
                    grad_k = grad_k.contiguous()
            dq_in = (
                torch.empty((batch, seq_len, num_q_heads, head_dim), device=q_bshd.device, dtype=q_bshd.dtype)
                if do_q
                else None
            )
            dk_in = (
                torch.empty((batch, seq_len, num_kv_heads, head_dim), device=k_bshd.device, dtype=k_bshd.dtype)
                if do_k
                else None
            )
            dq_out_arg = grad_q if do_q else grad_k
            dk_out_arg = grad_k if do_k else grad_q
            assert dq_out_arg is not None and dk_out_arg is not None
            if ctx.has_rope:
                assert cos is not None and sin is not None
                cos_arg, sin_arg = cos, sin
                sc0 = 0 if cos.shape[0] == 1 else cos.stride(0)
                sc1 = 0 if cos.shape[1] == 1 else cos.stride(1)
                ss0 = 0 if sin.shape[0] == 1 else sin.stride(0)
                ss1 = 0 if sin.shape[1] == 1 else sin.stride(1)
            else:
                cos_arg = sin_arg = q_bshd
                sc0 = sc1 = ss0 = ss1 = 0
            half_d = head_dim // 2
            block_h, block_half_d = _qk_norm_scale_rope_block_h(half_d)
            use_pdl = triton_pdl_enabled(q_bshd.device)
            pdl = pdl_launch_kwargs(use_pdl)
            _qk_norm_scale_rope_bwd_kernel[(n_tokens,)](
                dq_out_arg,
                dk_out_arg,
                q_bshd,
                k_bshd,
                cos_arg,
                sin_arg,
                rstd_q,
                rstd_k,
                dq_in if dq_in is not None else q_bshd,
                dk_in if dk_in is not None else k_bshd,
                n_tokens,
                seq_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                half_d,
                q_bshd.stride(0),
                q_bshd.stride(1),
                q_bshd.stride(2),
                k_bshd.stride(0),
                k_bshd.stride(1),
                k_bshd.stride(2),
                dq_out_arg.stride(0),
                dq_out_arg.stride(1),
                dq_out_arg.stride(2),
                dk_out_arg.stride(0),
                dk_out_arg.stride(1),
                dk_out_arg.stride(2),
                sc0,
                sc1,
                ss0,
                ss1,
                ctx.qk_scale,
                HAS_ROPE=ctx.has_rope,
                DO_Q=do_q,
                DO_K=do_k,
                BLOCK_H=block_h,
                BLOCK_HALF_D=block_half_d,
                USE_PDL=use_pdl,
                **pdl,
            )
            return dq_in, dk_in, None, None, None, None

        dq_in = None
        dk_in = None
        if ctx.has_rope:
            assert cos is not None and sin is not None
            q_g = (
                grad_q
                if do_q
                else torch.zeros((batch, num_q_heads, seq_len, head_dim), device=q_bshd.device, dtype=q_bshd.dtype)
            )
            k_g = (
                grad_k
                if do_k
                else torch.zeros((batch, num_kv_heads, seq_len, head_dim), device=k_bshd.device, dtype=k_bshd.dtype)
            )
            dq_rot, dk_rot = _rope_torch(q_g, k_g, cos, sin, is_backward=True)
        else:
            dq_rot, dk_rot = grad_q, grad_k

        if do_q:
            assert dq_rot is not None
            g_q = dq_rot.transpose(1, 2).float() * ctx.qk_scale
            q_f32 = q_bshd.float()
            rq = rstd_q.unsqueeze(-1)
            dot_q = (g_q * q_f32).mean(dim=-1, keepdim=True)
            dq_in = (rq * (g_q - q_f32 * (rq * rq * dot_q))).to(q_bshd.dtype)
        if do_k:
            assert dk_rot is not None
            g_k = dk_rot.transpose(1, 2).float()
            k_f32 = k_bshd.float()
            rk = rstd_k.unsqueeze(-1)
            dot_k = (g_k * k_f32).mean(dim=-1, keepdim=True)
            dk_in = (rk * (g_k - k_f32 * (rk * rk * dot_k))).to(k_bshd.dtype)
        return dq_in, dk_in, None, None, None, None


class _FusedRMSNormSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor, eps: float) -> torch.Tensor:
        out_shape = gate_logits.shape
        width = out_shape[-1]
        a_shape = attn_output.shape
        eps_f = float(eps)
        g_2d = _as_row_strided_2d(gate_logits)
        n_rows = g_2d.shape[0]
        use_triton = (
            triton is not None
            and attn_output.is_cuda
            and gate_logits.is_cuda
            and gate_logits.device == attn_output.device
            and attn_output.dtype in _FUSED_DTYPES
            and gate_logits.dtype == attn_output.dtype
            and attn_output.ndim == 4
            and attn_output.stride(-1) == 1
            and attn_output.shape[0] * attn_output.shape[1] == n_rows
            and attn_output.shape[2] * attn_output.shape[3] == width
            and 0 < attn_output.shape[3] <= _MAX_ROPE_DIM
        )

        if n_rows == 0:
            out = torch.empty(out_shape, device=attn_output.device, dtype=attn_output.dtype)
            rstd = torch.empty((0,), device=attn_output.device, dtype=torch.float32)
            ctx.save_for_backward(attn_output, g_2d, rstd)
            ctx.a_shape = a_shape
            ctx.out_shape = out_shape
            ctx.mode = "empty"
            return out

        if use_triton:
            _, seq_len, num_heads, head_dim = attn_output.shape
            out_2d = torch.empty((n_rows, width), device=attn_output.device, dtype=attn_output.dtype)
            rstd = torch.empty((n_rows, num_heads), device=attn_output.device, dtype=torch.float32)
            grid = (n_rows, triton.cdiv(num_heads, _SIGMOID_4D_BLOCK_H))
            _rms_norm_sigmoid_mul_4d_fwd_kernel[grid](
                attn_output,
                g_2d,
                out_2d,
                rstd,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                attn_output.stride(0),
                attn_output.stride(1),
                attn_output.stride(2),
                g_2d.stride(0),
                eps_f,
                BLOCK_H=_SIGMOID_4D_BLOCK_H,
                BLOCK_D=triton.next_power_of_2(head_dim),
            )
            ctx.save_for_backward(attn_output, g_2d, rstd)
            ctx.a_shape = a_shape
            ctx.out_shape = out_shape
            ctx.mode = "triton"
            return out_2d.view(out_shape)

        a_f32 = attn_output.float()
        rstd = torch.rsqrt(a_f32.pow(2).mean(dim=-1) + eps_f)
        normed = (a_f32 * rstd.unsqueeze(-1)).to(attn_output.dtype)
        out = (normed.reshape(*out_shape).float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
        ctx.save_for_backward(attn_output, gate_logits, rstd)
        ctx.a_shape = a_shape
        ctx.out_shape = out_shape
        ctx.mode = "eager"
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_saved, g_saved, rstd = ctx.saved_tensors
        needs_da, needs_dg = ctx.needs_input_grad[:2]
        if ctx.mode == "empty":
            da = torch.zeros(ctx.a_shape, device=a_saved.device, dtype=a_saved.dtype) if needs_da else None
            dg = torch.zeros(ctx.out_shape, device=g_saved.device, dtype=g_saved.dtype) if needs_dg else None
            return da, dg, None

        width = ctx.out_shape[-1]
        if ctx.mode == "triton":
            _, seq_len, num_heads, head_dim = a_saved.shape
            n_rows = g_saved.shape[0]
            dout_2d = grad_out.contiguous().reshape(n_rows, width)
            da_2d = torch.empty((n_rows, width), device=a_saved.device, dtype=a_saved.dtype) if needs_da else None
            dg_2d = torch.empty((n_rows, width), device=g_saved.device, dtype=g_saved.dtype) if needs_dg else None
            if needs_da or needs_dg:
                grid = (n_rows, triton.cdiv(num_heads, _SIGMOID_4D_BLOCK_H))
                _rms_norm_sigmoid_mul_4d_bwd_kernel[grid](
                    a_saved,
                    g_saved,
                    rstd,
                    dout_2d,
                    da_2d if da_2d is not None else dout_2d,
                    dg_2d if dg_2d is not None else dout_2d,
                    n_rows,
                    seq_len,
                    num_heads,
                    head_dim,
                    a_saved.stride(0),
                    a_saved.stride(1),
                    a_saved.stride(2),
                    g_saved.stride(0),
                    COMPUTE_DA=needs_da,
                    COMPUTE_DG=needs_dg,
                    BLOCK_H=_SIGMOID_4D_BLOCK_H,
                    BLOCK_D=triton.next_power_of_2(head_dim),
                )
            return (
                None if da_2d is None else da_2d.view(ctx.a_shape),
                None if dg_2d is None else dg_2d.view(ctx.out_shape),
                None,
            )

        sig = torch.sigmoid(g_saved.float())
        dout_f32 = grad_out.float()
        a_f32 = a_saved.float()
        r = rstd.unsqueeze(-1)
        dg = None
        if needs_dg:
            normed = (a_f32 * r).to(a_saved.dtype).reshape(*ctx.out_shape).float()
            dg = (dout_f32 * normed * sig * (1.0 - sig)).to(g_saved.dtype)
        da = None
        if needs_da:
            d_normed = (dout_f32 * sig).reshape(*ctx.a_shape)
            dot = (d_normed * a_f32).mean(dim=-1, keepdim=True)
            da = (r * (d_normed - a_f32 * (r * r * dot))).to(a_saved.dtype)
        return da, dg, None


class _CenteredRMSNormResidualAddAndNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        post_weight: torch.Tensor,
        post_eps: float,
        pre_weight: torch.Tensor,
        pre_eps: float,
        add_in_weight_dtype: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        res_2d = residual.contiguous().reshape(-1, hidden_size)
        x_2d = x.contiguous().reshape(-1, hidden_size)
        w1 = post_weight.contiguous()
        w2 = pre_weight.contiguous()
        n_rows = x_2d.shape[0]
        use_triton = (
            _supports_triton_norm(x_2d, w1, hidden_size)
            and _supports_triton_norm(res_2d, w2, hidden_size)
            and res_2d.device == x_2d.device
            and res_2d.shape == x_2d.shape
        )
        if n_rows == 0:
            mid_2d = torch.empty_like(res_2d)
            ffn_2d = torch.empty_like(res_2d)
            rstd1 = torch.empty((0,), device=x.device, dtype=torch.float32)
            rstd2 = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            mid_2d = torch.empty_like(res_2d)
            ffn_2d = torch.empty_like(res_2d)
            rstd1 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            rstd2 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _centered_rms_norm_res_add_and_norm_fwd_kernel[(n_rows,)](
                res_2d,
                x_2d,
                w1,
                w2,
                mid_2d,
                ffn_2d,
                rstd1,
                rstd2,
                n_rows,
                hidden_size,
                float(post_eps),
                float(pre_eps),
                ADD_IN_WEIGHT_DTYPE=add_in_weight_dtype,
                BLOCK_H=block_h,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, res_2d, x_2d, w1, w2, mid_2d, ffn_2d),
                num_warps=num_warps,
            )
        else:
            x_f32 = x_2d.float()
            rstd1 = torch.rsqrt(x_f32.pow(2).mean(dim=-1) + float(post_eps))
            scale1 = _centered_scale_torch(w1, add_in_weight_dtype)
            normed1 = (x_f32 * rstd1.unsqueeze(-1) * scale1).to(x.dtype)
            mid_2d = (res_2d + normed1).to(residual.dtype)
            mid_f32 = mid_2d.float()
            rstd2 = torch.rsqrt(mid_f32.pow(2).mean(dim=-1) + float(pre_eps))
            scale2 = _centered_scale_torch(w2, add_in_weight_dtype)
            ffn_2d = (mid_f32 * rstd2.unsqueeze(-1) * scale2).to(residual.dtype)

        region = active_tape_sac_region()
        if region is not None and n_rows > 0:
            if region.dry_run:
                region.register_many((mid_2d, ffn_2d), None)
                region.record_dry_run_saved(mid_2d)
            else:
                res_handle = region.capture(res_2d)
                x_handle = region.capture(x_2d)
                w1_ref = w1.detach()
                w2_ref = w2.detach()
                pe1 = float(post_eps)
                pe2 = float(pre_eps)
                aiwd = bool(add_in_weight_dtype)
                region.register_many(
                    (mid_2d, ffn_2d),
                    lambda rh=res_handle,
                    xh=x_handle,
                    a1=w1_ref,
                    e1=pe1,
                    a2=w2_ref,
                    e2=pe2,
                    ad=aiwd: centered_rms_norm_residual_add_and_norm(
                        rh.materialize(), xh.materialize(), a1, e1, a2, e2, add_in_weight_dtype=ad
                    ),
                    deps=(res_handle, x_handle),
                )

        ctx.save_for_backward(x_2d, mid_2d, w1, w2, rstd1, rstd2)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.add_in_weight_dtype = add_in_weight_dtype
        ctx.use_triton = use_triton
        return mid_2d.view(orig_shape), ffn_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mid: torch.Tensor | None, grad_ffn_in: torch.Tensor | None):
        x_2d, mid_2d, w1, w2, rstd1, rstd2 = ctx.saved_tensors
        needs_dres, needs_dx, needs_dw1, _, needs_dw2 = ctx.needs_input_grad[:5]
        n_rows, hidden_size = x_2d.shape
        if n_rows == 0 or (grad_mid is None and grad_ffn_in is None):
            dres = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=ctx.res_dtype) if needs_dres else None
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if needs_dx else None
            dw1 = torch.zeros_like(w1) if needs_dw1 else None
            dw2 = torch.zeros_like(w2) if needs_dw2 else None
            return dres, dx, dw1, None, dw2, None, None

        has_dmid = grad_mid is not None
        has_dffn = grad_ffn_in is not None
        dmid_2d = grad_mid.contiguous().reshape(n_rows, hidden_size) if has_dmid else None
        dffn_2d = grad_ffn_in.contiguous().reshape(n_rows, hidden_size) if has_dffn else None

        if ctx.use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            write_dres = needs_dres or needs_dw1
            dres_buf = (
                torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=ctx.res_dtype) if write_dres else None
            )
            dx_2d = torch.empty_like(x_2d) if needs_dx else None
            if write_dres or needs_dx:
                _centered_rms_norm_res_add_and_norm_bwd_dx_kernel[(n_rows,)](
                    dmid_2d if dmid_2d is not None else x_2d,
                    dffn_2d if dffn_2d is not None else x_2d,
                    x_2d,
                    mid_2d,
                    w1,
                    w2,
                    rstd1,
                    rstd2,
                    dres_buf if dres_buf is not None else x_2d,
                    dx_2d if dx_2d is not None else x_2d,
                    n_rows,
                    hidden_size,
                    ADD_IN_WEIGHT_DTYPE=ctx.add_in_weight_dtype,
                    HAS_DMID=has_dmid,
                    HAS_DFFN=has_dffn,
                    WRITE_DRES=write_dres,
                    COMPUTE_DX=needs_dx,
                    BLOCK_H=block_h,
                    DIVISIBLE_8=_is_div8_aligned(
                        hidden_size, dmid_2d, dffn_2d, x_2d, mid_2d, w1, w2, dres_buf, dx_2d
                    ),
                    num_warps=num_warps,
                )
            dw1 = None
            if needs_dw1:
                assert dres_buf is not None
                n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                partial_dw1 = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
                grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                _centered_rms_norm_bwd_dw_tiled_kernel[grid](
                    dres_buf,
                    x_2d,
                    rstd1,
                    partial_dw1,
                    n_rows,
                    n_parts,
                    hidden_size,
                    BLOCK_H=_DW_TILE_H,
                    DIVISIBLE_8=_is_div8_aligned(hidden_size, dres_buf, x_2d, partial_dw1),
                    num_warps=4,
                )
                dw1 = partial_dw1.sum(dim=0).to(w1.dtype)
            dw2 = None
            if needs_dw2:
                if dffn_2d is None:
                    dw2 = torch.zeros_like(w2)
                else:
                    n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                    partial_dw2 = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
                    grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                    _centered_rms_norm_bwd_dw_tiled_kernel[grid](
                        dffn_2d,
                        mid_2d,
                        rstd2,
                        partial_dw2,
                        n_rows,
                        n_parts,
                        hidden_size,
                        BLOCK_H=_DW_TILE_H,
                        DIVISIBLE_8=_is_div8_aligned(hidden_size, dffn_2d, mid_2d, partial_dw2),
                        num_warps=4,
                    )
                    dw2 = partial_dw2.sum(dim=0).to(w2.dtype)
            dres_out = dres_buf.view(ctx.orig_shape) if (needs_dres and dres_buf is not None) else None
            dx_out = dx_2d.view(ctx.orig_shape) if dx_2d is not None else None
            return dres_out, dx_out, dw1, None, dw2, None, None

        d_mid_tot = torch.zeros((n_rows, hidden_size), device=x_2d.device, dtype=torch.float32)
        dw2 = None
        if dffn_2d is not None:
            dffn_f32 = dffn_2d.float()
            mid_f32 = mid_2d.float()
            scale2 = _centered_scale_torch(w2, ctx.add_in_weight_dtype)
            r2 = rstd2.unsqueeze(-1)
            g2 = dffn_f32 * scale2
            dot2 = (g2 * mid_f32).mean(dim=-1, keepdim=True)
            d_mid_tot = d_mid_tot + r2 * (g2 - mid_f32 * (r2 * r2 * dot2))
            if needs_dw2:
                dw2 = (dffn_f32 * (mid_f32 * r2)).sum(dim=0).to(w2.dtype)
        elif needs_dw2:
            dw2 = torch.zeros_like(w2)

        if dmid_2d is not None:
            d_mid_tot = d_mid_tot + dmid_2d.float()

        dres_out = d_mid_tot.to(ctx.res_dtype).view(ctx.orig_shape) if needs_dres else None
        dx_out = None
        dw1 = None
        if needs_dx or needs_dw1:
            x_f32 = x_2d.float()
            r1 = rstd1.unsqueeze(-1)
            if needs_dx:
                scale1 = _centered_scale_torch(w1, ctx.add_in_weight_dtype)
                g1 = d_mid_tot * scale1
                dot1 = (g1 * x_f32).mean(dim=-1, keepdim=True)
                dx_out = (r1 * (g1 - x_f32 * (r1 * r1 * dot1))).to(x_2d.dtype).view(ctx.orig_shape)
            if needs_dw1:
                dw1 = (d_mid_tot * (x_f32 * r1)).sum(dim=0).to(w1.dtype)
        return dres_out, dx_out, dw1, None, dw2, None, None


class _RMSNormResidualGateAndCenteredNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        temperature: float,
        gate_eps: float,
        pre_eps: float,
        save_res: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        hidden_size = orig_shape[-1]
        res_2d = residual.contiguous().reshape(-1, hidden_size)
        x_2d = x.contiguous().reshape(-1, hidden_size)
        g = gate.contiguous()
        w2 = pre_weight.contiguous()
        n_rows = res_2d.shape[0]
        temp = float(temperature)
        g_eps = float(gate_eps)
        use_triton = (
            _supports_triton_norm(res_2d, w2, hidden_size)
            and _supports_triton_norm(x_2d, g, hidden_size)
            and res_2d.device == x_2d.device
            and res_2d.shape == x_2d.shape
        )

        if n_rows == 0:
            mid_2d = torch.empty_like(res_2d)
            ffn_2d = torch.empty_like(res_2d)
            rstd1 = torch.empty((0,), device=x.device, dtype=torch.float32)
            rstd2 = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            mid_2d = torch.empty_like(res_2d)
            ffn_2d = torch.empty_like(res_2d)
            rstd1 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            rstd2 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _rms_norm_res_gate_and_centered_norm_fwd_kernel[(n_rows,)](
                res_2d,
                x_2d,
                g,
                w2,
                mid_2d,
                ffn_2d,
                rstd1,
                rstd2,
                n_rows,
                hidden_size,
                float(post_eps),
                temp,
                g_eps,
                float(pre_eps),
                BLOCK_H=block_h,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, res_2d, x_2d, g, w2, mid_2d, ffn_2d),
                USE_HW_TANH=_use_sm90_hw_tanh(res_2d.device),
                num_warps=num_warps,
            )
        else:
            x_f32 = x_2d.float()
            rstd1 = torch.rsqrt(x_f32.pow(2).mean(dim=-1) + float(post_eps))
            normed1 = (x_f32 * rstd1.unsqueeze(-1)).to(x.dtype).float()
            gw = g.float() / temp
            beta = torch.sigmoid(gw)
            alpha = torch.sqrt(torch.clamp(torch.sigmoid(-gw) * (1.0 + beta), min=g_eps))
            mid_2d = (alpha * res_2d.float() + beta * normed1).to(residual.dtype)
            mid_f32 = mid_2d.float()
            rstd2 = torch.rsqrt(mid_f32.pow(2).mean(dim=-1) + float(pre_eps))
            scale2 = (1.0 + w2).float()
            ffn_2d = (mid_f32 * rstd2.unsqueeze(-1) * scale2).to(residual.dtype)

        region = active_tape_sac_region()
        if region is not None and n_rows > 0:
            if region.dry_run:
                region.register_many((mid_2d, ffn_2d), None)
                region.record_dry_run_saved(mid_2d)
            else:
                res_handle = region.capture(res_2d)
                x_ref = x_2d.detach()
                g_ref = g.detach()
                w2_ref = w2.detach()
                pe1 = float(post_eps)
                pe2 = float(pre_eps)
                tp = temp
                ge = g_eps
                region.register_many(
                    (mid_2d, ffn_2d),
                    lambda rh=res_handle,
                    xr=x_ref,
                    gr=g_ref,
                    a2=w2_ref,
                    e1=pe1,
                    t=tp,
                    g_e=ge,
                    e2=pe2: rms_norm_residual_gate_and_centered_norm(rh.materialize(), xr, gr, a2, e1, t, g_e, e2),
                    deps=(res_handle,),
                )

        ctx.save_for_backward(res_2d if save_res else None, x_2d, mid_2d, g, w2, rstd1, rstd2)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.temperature = temp
        ctx.gate_eps = g_eps
        ctx.use_triton = use_triton
        return mid_2d.view(orig_shape), ffn_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mid: torch.Tensor | None, grad_ffn_in: torch.Tensor | None):
        res_2d, x_2d, mid_2d, g, w2, rstd1, rstd2 = ctx.saved_tensors
        needs_dres, needs_dx, needs_dg, needs_dw2 = ctx.needs_input_grad[:4]
        n_rows, hidden_size = x_2d.shape
        if n_rows == 0 or (grad_mid is None and grad_ffn_in is None):
            dres = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=ctx.res_dtype) if needs_dres else None
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if needs_dx else None
            dg = torch.zeros_like(g) if needs_dg else None
            dw2 = torch.zeros_like(w2) if needs_dw2 else None
            return dres, dx, dg, dw2, None, None, None, None, None

        has_dmid = grad_mid is not None
        has_dffn = grad_ffn_in is not None
        dmid_2d = grad_mid.contiguous().reshape(n_rows, hidden_size) if has_dmid else None
        dffn_2d = grad_ffn_in.contiguous().reshape(n_rows, hidden_size) if has_dffn else None

        if ctx.use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            dmid_tot_buf = (
                torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=torch.float32) if needs_dg else None
            )
            dres_2d = (
                torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=ctx.res_dtype) if needs_dres else None
            )
            dx_2d = torch.empty_like(x_2d) if needs_dx else None
            if needs_dg or needs_dres or needs_dx:
                _rms_norm_res_gate_and_centered_norm_bwd_dx_kernel[(n_rows,)](
                    dmid_2d if dmid_2d is not None else x_2d,
                    dffn_2d if dffn_2d is not None else x_2d,
                    x_2d,
                    mid_2d,
                    g,
                    w2,
                    rstd1,
                    rstd2,
                    dmid_tot_buf if dmid_tot_buf is not None else x_2d,
                    dres_2d if dres_2d is not None else x_2d,
                    dx_2d if dx_2d is not None else x_2d,
                    n_rows,
                    hidden_size,
                    ctx.temperature,
                    ctx.gate_eps,
                    HAS_DMID=has_dmid,
                    HAS_DFFN=has_dffn,
                    WRITE_DMID=needs_dg,
                    COMPUTE_DRES=needs_dres,
                    COMPUTE_DX=needs_dx,
                    BLOCK_H=block_h,
                    DIVISIBLE_8=_is_div8_aligned(
                        hidden_size, dmid_2d, dffn_2d, x_2d, mid_2d, g, w2, dmid_tot_buf, dres_2d, dx_2d
                    ),
                    USE_HW_TANH=_use_sm90_hw_tanh(x_2d.device),
                    num_warps=num_warps,
                )
            dg = None
            if needs_dg:
                assert dmid_tot_buf is not None and res_2d is not None
                n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                partial_dg = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
                grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                _normed_res_gate_bwd_dg_tiled_kernel[grid](
                    dmid_tot_buf,
                    res_2d,
                    x_2d,
                    rstd1,
                    g,
                    partial_dg,
                    n_rows,
                    n_parts,
                    hidden_size,
                    ctx.temperature,
                    ctx.gate_eps,
                    BLOCK_H=_DW_TILE_H,
                    DIVISIBLE_8=_is_div8_aligned(hidden_size, dmid_tot_buf, res_2d, x_2d, g, partial_dg),
                    USE_HW_TANH=_use_sm90_hw_tanh(x_2d.device),
                    num_warps=4,
                )
                dg = partial_dg.sum(dim=0).to(g.dtype)
            dw2 = None
            if needs_dw2:
                if dffn_2d is None:
                    dw2 = torch.zeros_like(w2)
                else:
                    n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                    partial_dw2 = torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32)
                    grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                    _centered_rms_norm_bwd_dw_tiled_kernel[grid](
                        dffn_2d,
                        mid_2d,
                        rstd2,
                        partial_dw2,
                        n_rows,
                        n_parts,
                        hidden_size,
                        BLOCK_H=_DW_TILE_H,
                        DIVISIBLE_8=_is_div8_aligned(hidden_size, dffn_2d, mid_2d, partial_dw2),
                        num_warps=4,
                    )
                    dw2 = partial_dw2.sum(dim=0).to(w2.dtype)
            return (
                None if dres_2d is None else dres_2d.view(ctx.orig_shape),
                None if dx_2d is None else dx_2d.view(ctx.orig_shape),
                dg,
                dw2,
                None,
                None,
                None,
                None,
                None,
            )

        d_mid_tot = torch.zeros((n_rows, hidden_size), device=x_2d.device, dtype=torch.float32)
        dw2 = None
        if dffn_2d is not None:
            dffn_f32 = dffn_2d.float()
            mid_f32 = mid_2d.float()
            scale2 = (1.0 + w2).float()
            r2 = rstd2.unsqueeze(-1)
            g2 = dffn_f32 * scale2
            dot2 = (g2 * mid_f32).mean(dim=-1, keepdim=True)
            d_mid_tot = d_mid_tot + r2 * (g2 - mid_f32 * (r2 * r2 * dot2))
            if needs_dw2:
                dw2 = (dffn_f32 * (mid_f32 * r2)).sum(dim=0).to(w2.dtype)
        elif needs_dw2:
            dw2 = torch.zeros_like(w2)
        if dmid_2d is not None:
            d_mid_tot = d_mid_tot + dmid_2d.float()

        gw = g.float() / ctx.temperature
        beta = torch.sigmoid(gw)
        neg_sig = torch.sigmoid(-gw)
        radicand = neg_sig * (1.0 + beta)
        alpha = torch.sqrt(torch.clamp(radicand, min=ctx.gate_eps))
        dres = (d_mid_tot * alpha).to(ctx.res_dtype).view(ctx.orig_shape) if needs_dres else None
        dx = None
        if needs_dx:
            d_normed = d_mid_tot * beta
            x_f32 = x_2d.float()
            r1 = rstd1.unsqueeze(-1)
            dot1 = (d_normed * x_f32).mean(dim=-1, keepdim=True)
            dx = (r1 * (d_normed - x_f32 * (r1 * r1 * dot1))).to(x_2d.dtype).view(ctx.orig_shape)
        dg = None
        if needs_dg:
            assert res_2d is not None
            normed1 = (x_2d.float() * rstd1.unsqueeze(-1)).to(x_2d.dtype).float()
            d_alpha = (d_mid_tot * res_2d.float()).sum(dim=0)
            d_beta = (d_mid_tot * normed1).sum(dim=0)
            dv = torch.where(radicand >= ctx.gate_eps, d_alpha / (2.0 * alpha), torch.zeros_like(d_alpha))
            dg = ((beta * neg_sig * (d_beta - 2.0 * beta * dv)) / ctx.temperature).to(g.dtype)
        return dres, dx, dg, dw2, None, None, None, None, None


class _InputScaledRMSNormResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        gate: torch.Tensor,
        norm_eps: float,
        temperature: float,
        gate_eps: float,
        save_res: bool,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        hidden_size = orig_shape[-1]
        res_2d = residual.contiguous().reshape(-1, hidden_size)
        x_2d = x.contiguous().reshape(-1, hidden_size)
        w = norm_weight.contiguous()
        g = gate.contiguous()
        n_rows = res_2d.shape[0]
        temp = float(temperature)
        g_eps = float(gate_eps)
        use_triton = (
            _supports_triton_norm(x_2d, w, hidden_size)
            and _supports_triton_norm(res_2d, g, hidden_size)
            and res_2d.device == x_2d.device
            and res_2d.shape == x_2d.shape
        )

        if n_rows == 0:
            out_2d = torch.empty_like(res_2d)
            rstd = torch.empty((0,), device=x.device, dtype=torch.float32)
        elif use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            out_2d = torch.empty_like(res_2d)
            rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
            _input_scaled_rms_norm_res_gate_fwd_kernel[(n_rows,)](
                res_2d,
                x_2d,
                w,
                g,
                out_2d,
                rstd,
                n_rows,
                hidden_size,
                float(norm_eps),
                temp,
                g_eps,
                BLOCK_H=block_h,
                DIVISIBLE_8=_is_div8_aligned(hidden_size, res_2d, x_2d, w, g, out_2d),
                USE_HW_TANH=_use_sm90_hw_tanh(res_2d.device),
                num_warps=num_warps,
            )
        else:
            scale = (1.0 + w).float()
            u = (x_2d.float() * scale).to(x.dtype).float()
            rstd = torch.rsqrt(u.pow(2).mean(dim=-1) + float(norm_eps))
            normed = (u * rstd.unsqueeze(-1)).to(x.dtype).float()
            gw = g.float() / temp
            beta = torch.sigmoid(gw)
            alpha = torch.sqrt(torch.clamp(torch.sigmoid(-gw) * (1.0 + beta), min=g_eps))
            out_2d = (alpha * res_2d.float() + beta * normed).to(residual.dtype)

        ctx.save_for_backward(res_2d if save_res else None, x_2d, w, g, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.temperature = temp
        ctx.gate_eps = g_eps
        ctx.use_triton = use_triton
        return out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        res_2d, x_2d, w, g, rstd = ctx.saved_tensors
        needs_dres, needs_dx, needs_dw, needs_dg = ctx.needs_input_grad[:4]
        n_rows, hidden_size = x_2d.shape
        if n_rows == 0:
            dres = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=ctx.res_dtype) if needs_dres else None
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if needs_dx else None
            dw = torch.zeros_like(w) if needs_dw else None
            dg = torch.zeros_like(g) if needs_dg else None
            return dres, dx, dw, dg, None, None, None, None

        dy_2d = grad_out.contiguous().reshape(n_rows, hidden_size)
        if ctx.use_triton:
            block_h, num_warps = _norm_launch_config(hidden_size)
            dres_2d = (
                torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=ctx.res_dtype) if needs_dres else None
            )
            dx_2d = torch.empty_like(x_2d) if needs_dx else None
            row_dot = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32) if needs_dw else None
            if needs_dres or needs_dx or needs_dw:
                _input_scaled_rms_norm_res_gate_bwd_dx_kernel[(n_rows,)](
                    dy_2d,
                    x_2d,
                    w,
                    g,
                    rstd,
                    dres_2d if dres_2d is not None else x_2d,
                    dx_2d if dx_2d is not None else x_2d,
                    row_dot if row_dot is not None else rstd,
                    n_rows,
                    hidden_size,
                    ctx.temperature,
                    ctx.gate_eps,
                    COMPUTE_DRES=needs_dres,
                    COMPUTE_DX=needs_dx,
                    WRITE_DOT=needs_dw,
                    BLOCK_H=block_h,
                    DIVISIBLE_8=_is_div8_aligned(hidden_size, dy_2d, x_2d, w, g, dres_2d, dx_2d),
                    USE_HW_TANH=_use_sm90_hw_tanh(x_2d.device),
                    num_warps=num_warps,
                )
            dw = None
            dg = None
            if needs_dw or needs_dg:
                n_parts = min(n_rows, _MAX_TILED_DW_PARTS)
                partial_dw = (
                    torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32) if needs_dw else None
                )
                partial_dg = (
                    torch.empty((n_parts, hidden_size), device=x_2d.device, dtype=torch.float32) if needs_dg else None
                )
                grid = (n_parts, triton.cdiv(hidden_size, _DW_TILE_H))
                _input_scaled_rms_norm_res_gate_bwd_param_tiled_kernel[grid](
                    dy_2d,
                    res_2d if res_2d is not None else x_2d,
                    x_2d,
                    w,
                    g,
                    rstd,
                    row_dot if row_dot is not None else rstd,
                    partial_dw if partial_dw is not None else x_2d,
                    partial_dg if partial_dg is not None else x_2d,
                    n_rows,
                    n_parts,
                    hidden_size,
                    ctx.temperature,
                    ctx.gate_eps,
                    COMPUTE_DW=needs_dw,
                    COMPUTE_DG=needs_dg,
                    BLOCK_H=_DW_TILE_H,
                    DIVISIBLE_8=_is_div8_aligned(
                        hidden_size, dy_2d, res_2d, x_2d, w, g, partial_dw, partial_dg
                    ),
                    USE_HW_TANH=_use_sm90_hw_tanh(x_2d.device),
                    num_warps=4,
                )
                if partial_dw is not None:
                    dw = partial_dw.sum(dim=0).to(w.dtype)
                if partial_dg is not None:
                    dg = partial_dg.sum(dim=0).to(g.dtype)
            return (
                None if dres_2d is None else dres_2d.view(ctx.orig_shape),
                None if dx_2d is None else dx_2d.view(ctx.orig_shape),
                dw,
                dg,
                None,
                None,
                None,
                None,
            )

        gw = g.float() / ctx.temperature
        beta = torch.sigmoid(gw)
        neg_sig = torch.sigmoid(-gw)
        radicand = neg_sig * (1.0 + beta)
        alpha = torch.sqrt(torch.clamp(radicand, min=ctx.gate_eps))
        dy_f32 = dy_2d.float()
        dres = (dy_f32 * alpha).to(ctx.res_dtype).view(ctx.orig_shape) if needs_dres else None
        scale = (1.0 + w).float()
        x_f32 = x_2d.float()
        u = (x_f32 * scale).to(x_2d.dtype).float()
        r = rstd.unsqueeze(-1)
        y = u * r
        dx = None
        dw = None
        if needs_dx or needs_dw:
            d_normed = dy_f32 * beta
            dot = (d_normed * y).mean(dim=-1, keepdim=True)
            du = r * (d_normed - y * dot)
            if needs_dx:
                dx = (du * scale).to(x_2d.dtype).view(ctx.orig_shape)
            if needs_dw:
                dw = (du * x_f32).sum(dim=0).to(w.dtype)
        dg = None
        if needs_dg:
            assert res_2d is not None
            y_rounded = y.to(x_2d.dtype).float()
            d_alpha = (dy_f32 * res_2d.float()).sum(dim=0)
            d_beta = (dy_f32 * y_rounded).sum(dim=0)
            dv = torch.where(radicand >= ctx.gate_eps, d_alpha / (2.0 * alpha), torch.zeros_like(d_alpha))
            dg = ((beta * neg_sig * (d_beta - 2.0 * beta * dv)) / ctx.temperature).to(g.dtype)
        return dres, dx, dw, dg, None, None, None, None


def centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, add_in_weight_dtype: bool = False
) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)``. ``add_in_weight_dtype=False`` adds ``1 + weight`` in fp32
    (Glimmer); ``True`` adds in ``weight.dtype`` before upcasting (Spark)."""
    return _CenteredRMSNorm.apply(x, weight, eps, add_in_weight_dtype)


def centered_rms_norm_residual_add(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    add_in_weight_dtype: bool = False,
) -> torch.Tensor:
    """``residual + centered_rms_norm(x, weight, eps).to(x.dtype)`` in one fused pass, preserving the exact bf16
    rounding of the normalized branch before the residual add."""
    return _CenteredRMSNormResidualAdd.apply(residual, x, weight, eps, add_in_weight_dtype)


def centered_rms_norm_residual_add_and_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
    *,
    add_in_weight_dtype: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``residual_mid = residual + centered_rms_norm(x, post_weight, post_eps)`` and
    ``ffn_in = centered_rms_norm(residual_mid, pre_weight, pre_eps)`` in one pass."""
    return _CenteredRMSNormResidualAddAndNorm.apply(
        residual, x, post_weight, post_eps, pre_weight, pre_eps, add_in_weight_dtype
    )


def input_scaled_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Spark's input-scaled RMSNorm: scale by ``(1 + weight)`` (added in ``weight.dtype``), round to ``x.dtype``,
    then RMS-normalize in fp32 and cast back to ``x.dtype``."""
    return _InputScaledRMSNorm.apply(x, weight, eps)


def fused_residual_gate(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """Spark's fp32-mixed residual gate ``(alpha * residual + beta * hidden_states).to(residual.dtype)``."""
    return _FusedResidualGate.apply(residual, hidden_states, gate, temperature, eps, bool(gate.requires_grad))


def rms_norm_residual_gate_and_centered_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    temperature: float,
    gate_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Spark's 3-in-1 post-attention norm, fp32 residual gate, and pre-feedforward centered norm returning
    ``(residual_mid, ffn_in)`` in one pass."""
    return _RMSNormResidualGateAndCenteredNorm.apply(
        residual, x, gate, pre_weight, post_eps, temperature, gate_eps, pre_eps, bool(gate.requires_grad)
    )


def input_scaled_rms_norm_residual_gate(
    residual: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate: torch.Tensor,
    norm_eps: float,
    temperature: float,
    gate_eps: float,
) -> torch.Tensor:
    """Spark's 2-in-1 post-feedforward input-scaled RMSNorm and fp32 residual gate in one pass."""
    return _InputScaledRMSNormResidualGate.apply(
        residual, x, norm_weight, gate, norm_eps, temperature, gate_eps, bool(gate.requires_grad)
    )


def fused_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place Triton RoPE for ``[B, H, S, D]`` ``q``/``k`` and ``[1 | B, S, D]`` ``cos``/``sin``. Accepts
    non-contiguous ``q``/``k`` directly and never mutates inputs in place."""
    return _FusedRoPE.apply(q, k, cos, sin)


def fused_qk_norm_scale_rope(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ``[B, S, H, D]`` weightless QK-RMSNorm, Q scaling by ``qk_scale``, and optional RoPE returning
    ``[B, H, S, D]`` transpose views over contiguous ``[B, S, H, D]`` buffers."""
    return _FusedQKNormScaleRope.apply(q_bshd, k_bshd, cos, sin, qk_scale, eps)


def fused_sigmoid_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``attn_output.reshape(*gate_logits.shape) * torch.sigmoid(gate_logits)`` without copying strided 4-D
    ``[B, S, H, D]`` attention outputs."""
    return _FusedSigmoidMul.apply(attn_output, gate_logits)


def fused_rms_norm_sigmoid_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor, eps: float) -> torch.Tensor:
    """Spark's fused per-head weightless ``o_norm`` and output sigmoid gating over 4-D ``[B, S, H, D]`` attention
    outputs (contiguous or strided)."""
    return _FusedRMSNormSigmoidMul.apply(attn_output, gate_logits, eps)


def warm_centered_rms_norm_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden_size: int,
    eps: float,
    *,
    add_in_weight_dtype: bool,
    with_residual_add: bool = False,
    with_residual_add_and_norm: bool = False,
) -> None:
    """Compile forward and all frozen/trainable backward specializations of centered RMSNorm. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES or hidden_size > _MAX_REGISTER_HIDDEN:
        return
    for x_grad, w_grad in ((True, False), (True, True), (False, True)):
        x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=x_grad)
        w = torch.zeros((hidden_size,), device=device, dtype=weight_dtype, requires_grad=w_grad)
        out = centered_rms_norm(x, w, eps, add_in_weight_dtype=add_in_weight_dtype)
        inputs = tuple(t for t, req in ((x, x_grad), (w, w_grad)) if req)
        torch.autograd.grad(out, inputs, torch.ones_like(out))
        if with_residual_add:
            for res_grad in (True, False):
                res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=res_grad)
                out_r = centered_rms_norm_residual_add(res, x, w, eps, add_in_weight_dtype=add_in_weight_dtype)
                res_inputs = tuple(t for t, req in ((res, res_grad), (x, x_grad), (w, w_grad)) if req)
                torch.autograd.grad(out_r, res_inputs, torch.ones_like(out_r))
    if with_residual_add_and_norm:
        for train_w in (False, True):
            for res_grad, x_grad in ((True, True), (False, True)):
                res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=res_grad)
                x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=x_grad)
                w1 = torch.zeros((hidden_size,), device=device, dtype=weight_dtype, requires_grad=train_w)
                w2 = torch.zeros((hidden_size,), device=device, dtype=weight_dtype, requires_grad=train_w)
                mid, ffn_in = centered_rms_norm_residual_add_and_norm(
                    res, x, w1, eps, w2, eps, add_in_weight_dtype=add_in_weight_dtype
                )
                inputs = tuple(t for t, req in ((res, res_grad), (x, x_grad), (w1, train_w), (w2, train_w)) if req)
                torch.autograd.grad(mid.sum() + ffn_in.sum(), inputs)


def warm_input_scaled_rms_norm_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden_size: int,
    eps: float,
) -> None:
    """Compile forward and all frozen/trainable backward specializations of Spark input-scaled RMSNorm. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES or hidden_size > _MAX_REGISTER_HIDDEN:
        return
    for x_grad, w_grad in ((True, False), (True, True), (False, True)):
        x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=x_grad)
        w = torch.zeros((hidden_size,), device=device, dtype=weight_dtype, requires_grad=w_grad)
        out = input_scaled_rms_norm(x, w, eps)
        inputs = tuple(t for t, req in ((x, x_grad), (w, w_grad)) if req)
        torch.autograd.grad(out, inputs, torch.ones_like(out))


def warm_residual_gate_kernels(
    device: torch.device,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
    hidden_size: int,
    temperature: float,
    eps: float,
) -> None:
    """Compile forward and all frozen/trainable backward specializations of Spark's residual gate. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES:
        return
    for train_gate in (False, True):
        for res_grad, hid_grad in ((True, True), (False, True), (True, False)):
            res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=res_grad)
            hid = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=hid_grad)
            gate = torch.zeros((hidden_size,), device=device, dtype=gate_dtype, requires_grad=train_gate)
            out = fused_residual_gate(res, hid, gate, temperature, eps)
            inputs = tuple(t for t, req in ((res, res_grad), (hid, hid_grad), (gate, train_gate)) if req)
            torch.autograd.grad(out, inputs, torch.ones_like(out))


def warm_spark_decoder_layer_fused_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    hidden_size: int,
    post_eps: float,
    pre_eps: float,
    temperature: float,
    gate_eps: float,
) -> None:
    """Compile Spark's 3-in-1 attention post-norm/gate/pre-FFN norm and 2-in-1 FFN post-norm/gate kernels.
    Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES or hidden_size > _MAX_REGISTER_HIDDEN:
        return
    for train_params in (False, True):
        for res_grad, x_grad in ((True, True), (False, True)):
            res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=res_grad)
            x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=x_grad)
            gate = torch.zeros((hidden_size,), device=device, dtype=gate_dtype, requires_grad=train_params)
            w = torch.zeros((hidden_size,), device=device, dtype=weight_dtype, requires_grad=train_params)
            mid, ffn_in = rms_norm_residual_gate_and_centered_norm(
                res, x, gate, w, post_eps, temperature, gate_eps, pre_eps
            )
            inputs = tuple(
                t for t, req in ((res, res_grad), (x, x_grad), (gate, train_params), (w, train_params)) if req
            )
            torch.autograd.grad(mid.sum() + ffn_in.sum(), inputs)

            out = input_scaled_rms_norm_residual_gate(res, x, w, gate, post_eps, temperature, gate_eps)
            torch.autograd.grad(out, inputs, torch.ones_like(out))


def warm_qk_norm_scale_rope_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    qk_scale: float,
    eps: float,
) -> None:
    """Compile zero-copy ``[B, S, H, D]`` QK-norm + scale + optional RoPE kernels (both RoPE and NoPE). Rank-local."""
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in _FUSED_DTYPES
        or head_dim % 2 != 0
        or head_dim > _MAX_ROPE_DIM
    ):
        return
    cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
    for use_rope in (True, False):
        c_arg = cos if use_rope else None
        s_arg = sin if use_rope else None
        for q_grad, k_grad in ((True, True), (True, False), (False, True)):
            q = torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=q_grad)
            k = torch.zeros((1, 2, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=k_grad)
            q_out, k_out = fused_qk_norm_scale_rope(q, k, c_arg, s_arg, qk_scale, eps)
            inputs = tuple(t for t, req in ((q, q_grad), (k, k_grad)) if req)
            torch.autograd.grad(q_out.sum() + k_out.sum(), inputs)


def warm_rms_norm_sigmoid_mul_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> None:
    """Compile Spark's fused per-head ``o_norm + sigmoid_mul`` kernels for contiguous and strided 4-D layouts.
    Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES or head_dim > _MAX_ROPE_DIM:
        return
    width = num_heads * head_dim
    for a_grad, g_grad in ((True, True), (True, False), (False, True)):
        gate = torch.zeros((1, 2, width), device=device, dtype=dtype, requires_grad=g_grad)
        a_contig = torch.zeros((1, 2, num_heads, head_dim), device=device, dtype=dtype, requires_grad=a_grad)
        out_c = fused_rms_norm_sigmoid_mul(a_contig, gate, eps)
        inputs_c = tuple(t for t, req in ((a_contig, a_grad), (gate, g_grad)) if req)
        torch.autograd.grad(out_c, inputs_c, torch.ones_like(out_c))
        a_base = torch.zeros((1, num_heads, 2, head_dim), device=device, dtype=dtype, requires_grad=a_grad)
        out_s = fused_rms_norm_sigmoid_mul(a_base.transpose(1, 2), gate, eps)
        inputs_s = tuple(t for t, req in ((a_base, a_grad), (gate, g_grad)) if req)
        torch.autograd.grad(out_s, inputs_s, torch.ones_like(out_s))


def warm_rope_and_sigmoid_mul_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Compile out-of-place RoPE and both 2-D and strided 4-D ``fused_sigmoid_mul`` kernels. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES:
        return
    if head_dim % 2 == 0 and head_dim <= _MAX_ROPE_DIM:
        cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
        for q_grad, k_grad in ((True, True), (True, False), (False, True)):
            q = (
                torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype)
                .transpose(1, 2)
                .requires_grad_(q_grad)
            )
            k = (
                torch.zeros((1, 2, num_kv_heads, head_dim), device=device, dtype=dtype)
                .transpose(1, 2)
                .requires_grad_(k_grad)
            )
            q_out, k_out = fused_rope(q, k, cos, sin)
            inputs = tuple(t for t, req in ((q, q_grad), (k, k_grad)) if req)
            torch.autograd.grad(q_out.sum() + k_out.sum(), inputs)
    width = num_q_heads * head_dim
    for a_grad, g_grad in ((True, True), (True, False), (False, True)):
        gate = torch.zeros((1, 2, width), device=device, dtype=dtype, requires_grad=g_grad)
        a_contig = torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=a_grad)
        out_2d = fused_sigmoid_mul(a_contig, gate)
        inputs_2d = tuple(t for t, req in ((a_contig, a_grad), (gate, g_grad)) if req)
        torch.autograd.grad(out_2d, inputs_2d, torch.ones_like(out_2d))
        a_base = torch.zeros((1, num_q_heads, 2, head_dim), device=device, dtype=dtype, requires_grad=a_grad)
        out_4d = fused_sigmoid_mul(a_base.transpose(1, 2), gate)
        inputs_4d = tuple(t for t, req in ((a_base, a_grad), (gate, g_grad)) if req)
        torch.autograd.grad(out_4d, inputs_4d, torch.ones_like(out_4d))
