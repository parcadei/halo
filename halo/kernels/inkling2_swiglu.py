"""Zero-copy strided Triton kernel pair for Inkling 2's softcapped SwiGLU: ``softcap(gate, c_g) * sigmoid(gate) *
softcap(up, c_u)`` computed in fp32 registers over strided ``gate_up.chunk(2, dim=-1)`` views, saving only
``(gate, up)`` for backward and falling back to eager arithmetic off CUDA or in fp64."""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ImportError:
    triton = None
    tl = None
    _tl_tanh = None

FUSED_SWIGLU_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Fixed tile constants so warmup at 16 tokens compiles the exact binary used for every dispatch size and width.
_BLOCK_M = 512
_ROWS_PER_CTA = 8


def supports_inkling2_swiglu() -> bool:
    """Whether the Triton backend for softcapped SwiGLU is importable."""
    return triton is not None


def _as_strided_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """View ``tensor`` of shape ``(..., width)`` as ``[n_rows, width]`` with unit last stride without copying strided
    ``chunk(2, dim=-1)`` views."""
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


def eager_softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Exact fp32 (or fp64) reference: ``c_g * tanh(g / c_g) * sigmoid(g) * c_u * tanh(u / c_u)``."""
    compute_dtype = torch.promote_types(gate.dtype, torch.float32)
    g = gate.to(compute_dtype)
    u = up.to(compute_dtype)
    a_g = gate_cap * torch.tanh(g / gate_cap)
    a_u = up_cap * torch.tanh(u / up_cap)
    return (a_g * torch.sigmoid(g) * a_u).to(gate.dtype)


if triton is not None:

    @triton.jit(
        do_not_specialize=["n_rows", "width", "stride_gate", "stride_up"],
        do_not_specialize_on_alignment=["gate_ptr", "up_ptr"],
    )
    def _softcapped_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Strided forward: ``c_g * tanh(g / c_g) * sigmoid(g) * c_u * tanh(u / c_u)`` in fp32 registers."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            a_g = gate_cap * _tl_tanh(g * inv_gate_cap)
            a_u = up_cap * _tl_tanh(u * inv_up_cap)
            out = a_g * tl.sigmoid(g) * a_u
            tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=["n_rows", "width", "stride_gate", "stride_up", "stride_dout"],
        do_not_specialize_on_alignment=["gate_ptr", "up_ptr", "dout_ptr", "dgate_ptr", "dup_ptr"],
    )
    def _softcapped_swiglu_bwd_kernel(
        gate_ptr,
        up_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_dout,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        WRITE_DGATE: tl.constexpr,
        WRITE_DUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Strided backward recomputing ``tanh`` and ``sigmoid`` in fp32 registers from saved ``(gate, up)``."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
            t_g = _tl_tanh(g * inv_gate_cap)
            a_g = gate_cap * t_g
            sig = tl.sigmoid(g)
            t_u = _tl_tanh(u * inv_up_cap)
            a_u = up_cap * t_u
            if WRITE_DGATE:
                dgate = dout * a_u * sig * ((1.0 - t_g * t_g) + a_g * (1.0 - sig))
                tl.store(dgate_ptr + row * width + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
            if WRITE_DUP:
                dup = dout * (a_g * sig) * (1.0 - t_u * t_u)
                tl.store(dup_ptr + row * width + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        shape = gate.shape
        gate2d, stride_g = _as_strided_2d(gate)
        up2d, stride_u = _as_strided_2d(up)
        n_rows, width = gate2d.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ROWS_PER_CTA), triton.cdiv(width, _BLOCK_M))
            _softcapped_swiglu_fwd_kernel[grid](
                gate2d,
                up2d,
                out,
                n_rows,
                width,
                stride_g,
                stride_u,
                gate_cap,
                up_cap,
                1.0 / gate_cap,
                1.0 / up_cap,
                BLOCK_M=_BLOCK_M,
                ROWS=_ROWS_PER_CTA,
                num_warps=4,
            )
        # Save only the original (possibly strided) input views: 0 bytes extra VRAM.
        ctx.save_for_backward(gate, up)
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_g, needs_u = ctx.needs_input_grad[:2]
        if not (needs_g or needs_u):
            return None, None, None, None
        gate, up = ctx.saved_tensors
        shape = gate.shape
        gate2d, stride_g = _as_strided_2d(gate)
        up2d, stride_u = _as_strided_2d(up)
        dout2d, stride_dout = _as_strided_2d(grad_out)
        n_rows, width = gate2d.shape
        dgate = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype) if needs_g else None
        dup = torch.empty((n_rows, width), device=up.device, dtype=up.dtype) if needs_u else None
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ROWS_PER_CTA), triton.cdiv(width, _BLOCK_M))
            _softcapped_swiglu_bwd_kernel[grid](
                gate2d,
                up2d,
                dout2d,
                dgate if dgate is not None else gate2d,
                dup if dup is not None else up2d,
                n_rows,
                width,
                stride_g,
                stride_u,
                stride_dout,
                ctx.gate_cap,
                ctx.up_cap,
                1.0 / ctx.gate_cap,
                1.0 / ctx.up_cap,
                WRITE_DGATE=needs_g,
                WRITE_DUP=needs_u,
                BLOCK_M=_BLOCK_M,
                ROWS=_ROWS_PER_CTA,
                num_warps=4,
            )
        return (
            None if dgate is None else dgate.view(shape),
            None if dup is None else dup.view(shape),
            None,
            None,
        )


def inkling2_softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Fused strided softcapped SwiGLU on CUDA bf16/fp16/fp32; exact eager fallback on CPU or fp64."""
    if (
        triton is not None
        and gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.dtype == up.dtype
        and gate.dtype in FUSED_SWIGLU_DTYPES
        and gate.shape == up.shape
        and gate_cap > 0
        and up_cap > 0
    ):
        return _SoftcappedSwiGLU.apply(gate, up, float(gate_cap), float(up_cap))
    return eager_softcapped_swiglu(gate, up, float(gate_cap), float(up_cap))


def warm_inkling2_swiglu_kernels(device: torch.device, dtype: torch.dtype, *, width: int = 64) -> None:
    """Compile the strided softcapped SwiGLU forward and backward kernels for ``dtype`` on ``device``. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_SWIGLU_DTYPES:
        return
    gate_up = torch.zeros((16, 2 * width), device=device, dtype=dtype, requires_grad=True)
    gate, up = gate_up.chunk(2, dim=-1)
    out = inkling2_softcapped_swiglu(gate, up, 4.0, 25.0)
    torch.autograd.grad(out.sum(), gate_up)
