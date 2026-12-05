"""Single-pass Triton zero-centered RMSNorm (``(1 + w) * rms_norm(x)`` in fp32, Gemma casting mode) with strided-row
input support and deterministic two-stage weight-gradient reduction without atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_SINGLE_PASS_DIM = 16384
_BWD_MAX_BLOCKS = 256


def _row_view_stride(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, stride_row)`` without copying when every row starts at a uniform stride and the last axis is
    contiguous (covers both contiguous tensors and ``chunk(..., 2, dim=-1)`` QK views)."""
    if x.ndim == 0:
        raise ValueError("zero_centered_rmsnorm expects at least a 1-D input tensor")
    if x.ndim == 1:
        x_c = x if x.stride(0) == 1 else x.contiguous()
        return x_c, x_c.shape[0]
    if x.stride(-1) == 1:
        stride_row = x.stride(-2)
        uniform = True
        for dim in range(x.ndim - 3, -1, -1):
            if x.shape[dim] > 1 and x.stride(dim) != x.stride(dim + 1) * x.shape[dim + 1]:
                uniform = False
                break
        if uniform:
            return x, stride_row
    x_c = x.contiguous()
    return x_c, x_c.shape[-1]


def _fwd_launch_config(width: int) -> tuple[int, int, int]:
    """``(block_n, rows_per_cta, num_warps)`` keeping each row in registers in a single pass."""
    block_n = max(triton.next_power_of_2(width), 32)
    if block_n <= 256:
        return block_n, 4, 4
    if block_n <= 1024:
        return block_n, 2, 4
    if block_n <= 4096:
        return block_n, 1, 8
    return block_n, 1, 16


def _bwd_launch_config(width: int) -> tuple[int, int]:
    """``(block_n, num_warps)`` for the persistent backward kernel."""
    block_n = max(triton.next_power_of_2(width), 32)
    if block_n <= 512:
        return block_n, 4
    if block_n <= 4096:
        return block_n, 8
    return block_n, 16


@triton.jit(do_not_specialize=["n_rows", "stride_x_step", "eps"])
def _zero_centered_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    stride_x_step,
    eps,
    D: tl.constexpr,
    STRIDE_X_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
    row_mask = rows < n_rows
    cols = tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    cols64 = cols.to(tl.int64)
    stride_x64 = (tl.full([], 1, tl.int64) * stride_x_step) * STRIDE_X_SCALE
    x_row_off = tl.multiple_of(rows * stride_x64, STRIDE_X_SCALE)
    y_row_off = tl.multiple_of(rows * D, D & -D)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x_f32 = tl.load(x_ptr + x_row_off[:, None] + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
    w_f32 = tl.load(w_ptr + cols64, mask=col_mask, other=0.0).to(tl.float32)

    sum_sq = tl.sum(x_f32 * x_f32, axis=1)
    inv_d: tl.constexpr = 1.0 / D
    mean_sq = sum_sq * inv_d
    rstd = tl.rsqrt(mean_sq + eps)
    y_f32 = (x_f32 * rstd[:, None]) * (1.0 + w_f32[None, :])

    tl.store(y_ptr + y_row_off[:, None] + cols64[None, :], y_f32.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["n_rows", "stride_x_step", "stride_dy_step", "num_blocks"])
def _zero_centered_rmsnorm_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    stride_x_step,
    stride_dy_step,
    num_blocks,
    D: tl.constexpr,
    STRIDE_X_SCALE: tl.constexpr,
    STRIDE_DY_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid64 = pid.to(tl.int64)
    zero64 = pid64 - pid64
    cols = tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    col_mask = cols < D
    cols64 = cols.to(tl.int64)
    stride_x64 = (tl.full([], 1, tl.int64) * stride_x_step) * STRIDE_X_SCALE
    stride_dy64 = (tl.full([], 1, tl.int64) * stride_dy_step) * STRIDE_DY_SCALE

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    w_scale = 1.0 + tl.load(w_ptr + cols64, mask=col_mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row in range(pid, n_rows, num_blocks):
        row64 = zero64 + row
        x_row_off = tl.multiple_of(row64 * stride_x64, STRIDE_X_SCALE)
        dy_row_off = tl.multiple_of(row64 * stride_dy64, STRIDE_DY_SCALE)
        x_f32 = tl.load(x_ptr + x_row_off + cols64, mask=col_mask, other=0.0).to(tl.float32)
        dy_f32 = tl.load(dy_ptr + dy_row_off + cols64, mask=col_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row64).to(tl.float32)
        x_hat = x_f32 * rstd

        if COMPUTE_DW:
            dw_acc += dy_f32 * x_hat
        if COMPUTE_DX:
            m = dy_f32 * w_scale
            dot = tl.sum(m * x_hat, axis=0)
            inv_d: tl.constexpr = 1.0 / D
            c = dot * inv_d
            dx_f32 = rstd * (m - x_hat * c)
            dx_off = tl.multiple_of(row64 * D, D & -D) + cols64
            tl.store(dx_ptr + dx_off, dx_f32.to(dx_ptr.dtype.element_ty), mask=col_mask)

    if COMPUTE_DW:
        partial_off = tl.multiple_of(pid64 * D, D & -D) + cols64
        tl.store(partial_dw_ptr + partial_off, dw_acc, mask=col_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def zero_centered_rmsnorm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference zero-centered RMSNorm matching ``Qwen3_5*RMSNorm`` (fp32 stats and ``(1 + weight)`` multiply)."""
    x_f32 = x.float()
    normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).type_as(x)


def _supports_triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not x.is_cuda or not weight.is_cuda or x.ndim == 0 or weight.ndim != 1:
        return False
    width = x.shape[-1]
    if width <= 0 or width > _MAX_SINGLE_PASS_DIM or weight.shape[0] != width:
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    return not hasattr(x, "_local_tensor") and not hasattr(weight, "_local_tensor")


class _ZeroCenteredRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_view, stride_x = _row_view_stride(x)
        w_c = weight.contiguous()
        width = x_view.shape[-1]
        n_rows = x_view.numel() // width
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        if n_rows > 0:
            block_n, rows_per_cta, num_warps = _fwd_launch_config(width)
            stride_x_scale = 8 if stride_x % 8 == 0 else 1
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            use_pdl = triton_pdl_enabled(x_view.device)
            _zero_centered_rmsnorm_fwd_kernel[grid](
                x_view,
                w_c,
                y,
                rstd,
                n_rows,
                stride_x // stride_x_scale,
                float(eps),
                D=width,
                STRIDE_X_SCALE=stride_x_scale,
                BLOCK_N=block_n,
                ROWS=rows_per_cta,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
        ctx.save_for_backward(x_view, w_c, rstd)
        ctx.stride_x = stride_x
        ctx.width = width
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_view, w_c, rstd = ctx.saved_tensors
        need_dx, need_dw, _ = ctx.needs_input_grad
        width = ctx.width
        n_rows = rstd.numel()
        if not (need_dx or need_dw) or n_rows == 0:
            dx = torch.zeros_like(x_view) if need_dx else None
            dw = torch.zeros_like(w_c) if need_dw else None
            return dx, dw, None

        dy_view, stride_dy = _row_view_stride(grad_out)
        dx = torch.empty(x_view.shape, device=x_view.device, dtype=x_view.dtype) if need_dx else x_view
        block_n, num_warps = _bwd_launch_config(width)
        num_blocks = min(n_rows, _BWD_MAX_BLOCKS) if need_dw else min(n_rows, _BWD_MAX_BLOCKS * 4)
        partial_dw = torch.empty((num_blocks, width), device=w_c.device, dtype=torch.float32) if need_dw else rstd
        stride_x_scale = 8 if ctx.stride_x % 8 == 0 else 1
        stride_dy_scale = 8 if stride_dy % 8 == 0 else 1
        use_pdl = triton_pdl_enabled(x_view.device)
        _zero_centered_rmsnorm_bwd_kernel[(num_blocks,)](
            x_view,
            w_c,
            dy_view,
            rstd,
            dx,
            partial_dw,
            n_rows,
            ctx.stride_x // stride_x_scale,
            stride_dy // stride_dy_scale,
            num_blocks,
            D=width,
            STRIDE_X_SCALE=stride_x_scale,
            STRIDE_DY_SCALE=stride_dy_scale,
            BLOCK_N=block_n,
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            **pdl_launch_kwargs(use_pdl),
        )
        out_dx = dx if need_dx else None
        out_dw = partial_dw.sum(dim=0).to(w_c.dtype) if need_dw else None
        return out_dx, out_dw, None


def zero_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply ``(1.0 + weight) * rms_norm(x)`` in fp32 via single-pass Triton on CUDA, falling back to eager off CUDA
    or outside the single-pass width limit."""
    if _supports_triton_rmsnorm(x, weight):
        return _ZeroCenteredRMSNormFunction.apply(x, weight, float(eps))
    return zero_centered_rmsnorm_eager(x, weight, float(eps))


def zero_centered_rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Invoke the Triton zero-centered RMSNorm autograd function directly (for interpreted/CUDA kernel testing)."""
    return _ZeroCenteredRMSNormFunction.apply(x, weight, float(eps))
