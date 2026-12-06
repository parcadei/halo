"""Fused deterministic Triton kernels for ``NemotronHRMSNormGated`` (``norm_before_gate=False``): per-group
``RMSNorm(x * silu(gate)) * weight`` in fp32 with zero-atomic 2-stage weight-gradient reduction and optional
``gate=None`` support."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.pdl import pdl_launch_kwargs, warm_triton_pdl

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_BLOCK = 1024
_DW_BLOCK = 256
_MAX_DW_CHUNKS = 128


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[..., D]`` as ``[rows, D]`` without copying when last-dim contiguous (including ``torch.split`` views)."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.ndim == 3 and tensor.stride(2) == 1 and tensor.stride(0) == tensor.shape[1] * tensor.stride(1):
        return tensor.view(tensor.shape[0] * tensor.shape[1], tensor.shape[2])
    return tensor.contiguous().reshape(-1, tensor.shape[-1])


def nemotron_gated_rms_norm_supported(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    *,
    has_hooks: bool = False,
) -> bool:
    """Whether ``nemotron_gated_rms_norm`` takes the CUDA Triton path for this call."""
    if triton is None or tl is None:
        return False
    if has_hooks:
        return False
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim < 2:
        return False
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return False
    if type(weight) not in (torch.Tensor, nn.Parameter):
        return False
    if not weight.is_cuda or weight.ndim != 1 or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    last_dim = hidden_states.shape[-1]
    if weight.numel() != last_dim or group_size < 1 or last_dim % group_size != 0:
        return False
    return gate is None or (gate.is_cuda and gate.shape == hidden_states.shape and gate.dtype in _SUPPORTED_DTYPES)


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _gated_rms_norm_fwd_kernel(
        x_ptr,
        gate_ptr,
        weight_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        stride_x,
        stride_gate,
        stride_y,
        eps,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1).to(tl.int64)
        in_row = row < n_rows
        col_base = group * GROUP_SIZE
        x_row = row * stride_x + col_base
        g_row = row * stride_gate + col_base
        y_row = row * stride_y + col_base
        rstd_idx = row * NUM_GROUPS + group

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

        if SINGLE_BLOCK:
            cols = tl.arange(0, BLOCK)
            in_col = in_row & (cols < GROUP_SIZE)
            x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_GATE:
                g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                z = x * (g * tl.sigmoid(g))
            else:
                z = x
            variance = tl.sum(z * z, axis=0) / GROUP_SIZE
            rstd = tl.rsqrt(variance + eps)
            tl.store(rstd_ptr + rstd_idx, rstd, mask=in_row)
            w = tl.load(weight_ptr + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
            y = (z * rstd) * w
            tl.store(y_ptr + y_row + cols, y.to(y_ptr.dtype.element_ty), mask=in_col, eviction_policy="evict_first")
        else:
            sq = tl.zeros((BLOCK,), dtype=tl.float32)
            for start in range(0, GROUP_SIZE, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = in_row & (cols < GROUP_SIZE)
                x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0).to(tl.float32)
                    z = x * (g * tl.sigmoid(g))
                else:
                    z = x
                sq = sq + z * z
            rstd = tl.rsqrt(tl.sum(sq, axis=0) / GROUP_SIZE + eps)
            tl.store(rstd_ptr + rstd_idx, rstd, mask=in_row)
            for start in range(0, GROUP_SIZE, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = in_row & (cols < GROUP_SIZE)
                x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0).to(tl.float32)
                    z = x * (g * tl.sigmoid(g))
                else:
                    z = x
                w = tl.load(weight_ptr + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
                    tl.float32
                )
                y = (z * rstd) * w
                tl.store(
                    y_ptr + y_row + cols, y.to(y_ptr.dtype.element_ty), mask=in_col, eviction_policy="evict_first"
                )

    @triton.jit(do_not_specialize=["n_rows"])
    def _gated_rms_norm_bwd_dx_kernel(
        dout_ptr,
        x_ptr,
        gate_ptr,
        weight_ptr,
        rstd_ptr,
        dx_ptr,
        dgate_ptr,
        n_rows,
        stride_x,
        stride_gate,
        stride_dout,
        stride_dx,
        stride_dgate,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1).to(tl.int64)
        in_row = row < n_rows
        col_base = group * GROUP_SIZE
        x_row = row * stride_x + col_base
        g_row = row * stride_gate + col_base
        do_row = row * stride_dout + col_base
        dx_row = row * stride_dx + col_base
        dg_row = row * stride_dgate + col_base

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

        rstd = tl.load(rstd_ptr + row * NUM_GROUPS + group, mask=in_row, other=0.0)
        if SINGLE_BLOCK:
            cols = tl.arange(0, BLOCK)
            in_col = in_row & (cols < GROUP_SIZE)
            dout = tl.load(dout_ptr + do_row + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w = tl.load(weight_ptr + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
            if HAS_GATE:
                g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                s = tl.sigmoid(g)
                silu_g = g * s
                z = x * silu_g
            else:
                g = tl.zeros((BLOCK,), dtype=tl.float32)
                s = tl.zeros((BLOCK,), dtype=tl.float32)
                silu_g = tl.zeros((BLOCK,), dtype=tl.float32)
                z = x

            dw_out = dout * w
            coeff = rstd * rstd * rstd * (tl.sum(dw_out * z, axis=0) / GROUP_SIZE)
            dz = dw_out * rstd - z * coeff
            if HAS_GATE:
                dx = dz * silu_g
                dsilu = s * (1.0 + g * (1.0 - s))
                dg = dz * x * dsilu
                tl.store(
                    dx_ptr + dx_row + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col, eviction_policy="evict_first"
                )
                tl.store(
                    dgate_ptr + dg_row + cols,
                    dg.to(dgate_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    dx_ptr + dx_row + cols, dz.to(dx_ptr.dtype.element_ty), mask=in_col, eviction_policy="evict_first"
                )
        else:
            dot = tl.zeros((BLOCK,), dtype=tl.float32)
            for start in range(0, GROUP_SIZE, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = in_row & (cols < GROUP_SIZE)
                dout = tl.load(dout_ptr + do_row + cols, mask=in_col, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0).to(tl.float32)
                w = tl.load(weight_ptr + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
                    tl.float32
                )
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0).to(tl.float32)
                    z = x * (g * tl.sigmoid(g))
                else:
                    z = x
                dot = dot + (dout * w) * z
            coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) / GROUP_SIZE)
            for start in range(0, GROUP_SIZE, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = in_row & (cols < GROUP_SIZE)
                dout = tl.load(dout_ptr + do_row + cols, mask=in_col, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + x_row + cols, mask=in_col, other=0.0).to(tl.float32)
                w = tl.load(weight_ptr + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
                    tl.float32
                )
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_row + cols, mask=in_col, other=0.0).to(tl.float32)
                    s = tl.sigmoid(g)
                    silu_g = g * s
                    z = x * silu_g
                    dz = (dout * w) * rstd - z * coeff
                    dx = dz * silu_g
                    dg = dz * x * (s * (1.0 + g * (1.0 - s)))
                    tl.store(
                        dx_ptr + dx_row + cols,
                        dx.to(dx_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        dgate_ptr + dg_row + cols,
                        dg.to(dgate_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                else:
                    dz = (dout * w) * rstd - x * coeff
                    tl.store(
                        dx_ptr + dx_row + cols,
                        dz.to(dx_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )

    @triton.jit(do_not_specialize=["n_rows", "rows_per_chunk"])
    def _gated_rms_norm_bwd_dw_partial_kernel(
        dout_ptr,
        x_ptr,
        gate_ptr,
        rstd_ptr,
        dw_partial_ptr,
        n_rows,
        rows_per_chunk,
        stride_x,
        stride_gate,
        stride_dout,
        NUM_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_DW: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        chunk_id = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1).to(tl.int64)
        col_tile = tl.program_id(2).to(tl.int64)
        n_rows_i64 = tl.full((), 0, dtype=tl.int64) + n_rows
        rpc_i64 = tl.full((), 0, dtype=tl.int64) + rows_per_chunk

        cols = col_tile * BLOCK_DW + tl.arange(0, BLOCK_DW)
        in_col = cols < GROUP_SIZE
        col_base = group * GROUP_SIZE
        row_start = tl.minimum(chunk_id * rpc_i64, n_rows_i64)
        row_end = tl.minimum(row_start + rpc_i64, n_rows_i64)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

        dw_acc = tl.zeros((BLOCK_DW,), dtype=tl.float32)
        for row_idx in range(row_start, row_end):
            row = tl.cast(row_idx, tl.int64)
            rstd = tl.load(rstd_ptr + row * NUM_GROUPS + group)
            dout = tl.load(
                dout_ptr + row * stride_dout + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x = tl.load(
                x_ptr + row * stride_x + col_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if HAS_GATE:
                g = tl.load(
                    gate_ptr + row * stride_gate + col_base + cols,
                    mask=in_col,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                z = x * (g * tl.sigmoid(g))
            else:
                z = x
            dw_acc = dw_acc + dout * (z * rstd)

        width = NUM_GROUPS * GROUP_SIZE
        tl.store(dw_partial_ptr + chunk_id * width + col_base + cols, dw_acc, mask=in_col)


class _NemotronGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x2d = _as_2d_rows(hidden_states)
        n_rows, width = x2d.shape
        num_groups = width // group_size
        has_gate = gate is not None
        gate2d = _as_2d_rows(gate) if has_gate else x2d
        weight_c = weight.contiguous()

        y2d = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        rstd = torch.empty((n_rows, num_groups), device=x2d.device, dtype=torch.float32)
        block = min(_MAX_BLOCK, _next_pow2(group_size))
        single_block = group_size <= block
        warps = 4 if block >= 256 else 2

        _gated_rms_norm_fwd_kernel[(n_rows, num_groups, 1)](
            x2d,
            gate2d,
            weight_c,
            y2d,
            rstd,
            n_rows,
            x2d.stride(0),
            gate2d.stride(0),
            y2d.stride(0),
            float(eps),
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            BLOCK=block,
            SINGLE_BLOCK=single_block,
            HAS_GATE=has_gate,
            num_warps=warps,
            **pdl_launch_kwargs(x2d.device),
        )

        ctx.save_for_backward(x2d, weight_c, gate2d if has_gate else None, rstd)
        ctx.orig_shape = orig_shape
        ctx.group_size = group_size
        ctx.has_gate = has_gate
        return y2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x2d, weight_c, gate2d, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        group_size: int = ctx.group_size
        has_gate: bool = ctx.has_gate

        dout2d = _as_2d_rows(grad_output)
        n_rows, width = x2d.shape
        num_groups = width // group_size
        block = min(_MAX_BLOCK, _next_pow2(group_size))
        single_block = group_size <= block
        warps = 4 if block >= 256 else 2

        dx2d = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        dgate2d = torch.empty((n_rows, width), device=x2d.device, dtype=gate2d.dtype) if has_gate else dx2d
        gate_arg = gate2d if has_gate else x2d

        _gated_rms_norm_bwd_dx_kernel[(n_rows, num_groups, 1)](
            dout2d,
            x2d,
            gate_arg,
            weight_c,
            rstd,
            dx2d,
            dgate2d,
            n_rows,
            x2d.stride(0),
            gate_arg.stride(0),
            dout2d.stride(0),
            dx2d.stride(0),
            dgate2d.stride(0),
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            BLOCK=block,
            SINGLE_BLOCK=single_block,
            HAS_GATE=has_gate,
            num_warps=warps,
            **pdl_launch_kwargs(x2d.device),
        )

        dweight = None
        if ctx.needs_input_grad[1]:
            n_chunks = min(n_rows, _MAX_DW_CHUNKS)
            rows_per_chunk = (n_rows + n_chunks - 1) // n_chunks
            block_dw = min(_DW_BLOCK, _next_pow2(group_size))
            dw_partial = torch.empty((n_chunks, width), device=x2d.device, dtype=torch.float32)
            _gated_rms_norm_bwd_dw_partial_kernel[(n_chunks, num_groups, triton.cdiv(group_size, block_dw))](
                dout2d,
                x2d,
                gate_arg,
                rstd,
                dw_partial,
                n_rows,
                rows_per_chunk,
                x2d.stride(0),
                gate_arg.stride(0),
                dout2d.stride(0),
                NUM_GROUPS=num_groups,
                GROUP_SIZE=group_size,
                BLOCK_DW=block_dw,
                HAS_GATE=has_gate,
                num_warps=4,
                **pdl_launch_kwargs(x2d.device),
            )
            dweight = dw_partial.sum(dim=0).to(weight_c.dtype)

        return (
            dx2d.view(orig_shape) if ctx.needs_input_grad[0] else None,
            dweight,
            dgate2d.view(orig_shape) if has_gate and ctx.needs_input_grad[2] else None,
            None,
            None,
        )


def nemotron_gated_rms_norm_eager(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact eager PyTorch implementation of ``NemotronHRMSNormGated`` (``norm_before_gate=False``)."""
    input_dtype = hidden_states.dtype
    compute_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
    x = hidden_states.to(compute_dtype)
    if gate is not None:
        x = x * F.silu(gate.to(compute_dtype))
    *prefix_dims, last_dim = x.shape
    group_count = last_dim // group_size
    x_group = x.reshape(*prefix_dims, group_count, group_size)
    variance = x_group.pow(2).mean(-1, keepdim=True)
    x_norm = (x_group * torch.rsqrt(variance + eps)).reshape(*prefix_dims, last_dim)
    return (x_norm * weight.to(compute_dtype)).to(input_dtype)


def nemotron_gated_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-group ``RMSNorm(x * silu(gate)) * weight`` (``norm_before_gate=False``), using fused deterministic
    Triton kernels on CUDA when supported and exact eager PyTorch otherwise."""
    if nemotron_gated_rms_norm_supported(hidden_states, weight, gate, group_size):
        return _NemotronGatedRMSNorm.apply(hidden_states, weight, gate, group_size, float(eps))
    return nemotron_gated_rms_norm_eager(hidden_states, weight, gate, group_size, eps)


def warm_nemotron_gated_rms_norm_kernels(
    device: torch.device,
    hidden_size: int,
    group_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    weight_dtype: torch.dtype | None = None,
    eps: float = 1e-6,
) -> None:
    """Compile forward and backward gated-RMSNorm kernels (with gate) for one layout. Rank-local."""
    if (
        triton is None
        or tl is None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or dtype not in _SUPPORTED_DTYPES
    ):
        return
    w_dtype = dtype if weight_dtype is None else weight_dtype
    if w_dtype not in _SUPPORTED_DTYPES or group_size < 1 or hidden_size % group_size != 0:
        return
    warm_triton_pdl(device)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.amp.autocast("cuda", enabled=False),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        x = torch.zeros((1, 2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        gate = torch.zeros((1, 2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        weight = torch.ones((hidden_size,), device=device, dtype=w_dtype, requires_grad=True)
        out = nemotron_gated_rms_norm(x, weight, gate, group_size, eps)
        torch.autograd.grad(out, (x, weight, gate), torch.zeros_like(out))
    torch.cuda.synchronize(device)
