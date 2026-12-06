"""Single-pass vectorized Triton ``ReLU^2`` activation (``relu(x).square()``) saving only ``x`` for backward,
with an exact eager PyTorch fallback for CPU, unsupported dtypes, and non-contiguous inputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.pdl import pdl_launch_kwargs, warm_triton_pdl
from halo.kernels.saved_tensor_replay import register_tape_sac_replay

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK_SIZE = 1024
_NUM_WARPS = 4


def fused_relu2_supported(x: torch.Tensor) -> bool:
    """Whether ``fused_relu2`` takes the single-pass CUDA Triton path for ``x``."""
    if triton is None or tl is None:
        return False
    if type(x) not in (torch.Tensor, nn.Parameter):
        return False
    return x.is_cuda and x.numel() > 0 and x.dtype in _SUPPORTED_DTYPES and x.is_contiguous()


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=["n_elements"])
    def _relu2_fwd_kernel(
        x_ptr,
        y_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_i64 = tl.full((), 0, dtype=tl.int64) + n_elements
        base = tl.multiple_of(pid * BLOCK_SIZE, BLOCK_SIZE)
        offs = base + tl.max_contiguous(tl.arange(0, BLOCK_SIZE), BLOCK_SIZE).to(tl.int64)
        bulk = tl.multiple_of(n_i64 - n_i64 % 8, 8)
        mask = offs < bulk
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.where(x <= 0.0, 0.0, x)
        tl.store(y_ptr + offs, (r * r).to(y_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

        if bulk < tl.minimum(n_i64, base + BLOCK_SIZE):
            tail_offs = bulk + tl.arange(0, 8).to(tl.int64)
            tail_mask = tail_offs < n_i64
            tail_x = tl.load(x_ptr + tail_offs, mask=tail_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            tail_r = tl.where(tail_x <= 0.0, 0.0, tail_x)
            tl.store(
                y_ptr + tail_offs,
                (tail_r * tail_r).to(y_ptr.dtype.element_ty),
                mask=tail_mask,
                eviction_policy="evict_first",
            )

    @triton.jit(do_not_specialize=["n_elements"])
    def _relu2_bwd_kernel(
        x_ptr,
        dout_ptr,
        dx_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_i64 = tl.full((), 0, dtype=tl.int64) + n_elements
        base = tl.multiple_of(pid * BLOCK_SIZE, BLOCK_SIZE)
        offs = base + tl.max_contiguous(tl.arange(0, BLOCK_SIZE), BLOCK_SIZE).to(tl.int64)
        bulk = tl.multiple_of(n_i64 - n_i64 % 8, 8)
        mask = offs < bulk
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x <= 0.0, 0.0, (2.0 * x) * dout)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

        if bulk < tl.minimum(n_i64, base + BLOCK_SIZE):
            tail_offs = bulk + tl.arange(0, 8).to(tl.int64)
            tail_mask = tail_offs < n_i64
            tail_x = tl.load(x_ptr + tail_offs, mask=tail_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            tail_dout = tl.load(dout_ptr + tail_offs, mask=tail_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            tail_dx = tl.where(tail_x <= 0.0, 0.0, (2.0 * tail_x) * tail_dout)
            tl.store(
                dx_ptr + tail_offs, tail_dx.to(dx_ptr.dtype.element_ty), mask=tail_mask, eviction_policy="evict_first"
            )


class _FusedReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
        _relu2_fwd_kernel[grid](
            x, y, n_elements, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS, **pdl_launch_kwargs(x.device)
        )
        ctx.save_for_backward(x)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None
        (x,) = ctx.saved_tensors
        dout = (
            grad_output
            if grad_output.is_contiguous() and grad_output.dtype == x.dtype
            else grad_output.to(dtype=x.dtype).contiguous()
        )
        dx = torch.empty_like(x)
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
        _relu2_bwd_kernel[grid](
            x, dout, dx, n_elements, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS, **pdl_launch_kwargs(x.device)
        )
        return dx


def fused_relu2_eager(x: torch.Tensor) -> torch.Tensor:
    """Exact eager PyTorch ``relu(x).square()`` matching upstream ``ReLUSquaredActivation``."""
    return torch.square(F.relu(x))


def fused_relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    """Forward-only ``relu(x).square()`` (no autograd node, no TapeSAC replay entry) for custom autograd callers."""
    if fused_relu2_supported(x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
        _relu2_fwd_kernel[grid](
            x, y, n_elements, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS, **pdl_launch_kwargs(x.device)
        )
        return y
    return fused_relu2_eager(x)


def _replay_relu2(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return fused_relu2(x)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x).square()`` using the single-pass Triton kernel on CUDA when supported, else eager PyTorch."""
    out = _FusedReLU2.apply(x) if fused_relu2_supported(x) else fused_relu2_eager(x)
    register_tape_sac_replay(out, _replay_relu2, (x,))
    return out


class FusedReLUSquaredActivation(nn.Module):
    """Drop-in ``ReLUSquaredActivation`` running single-pass Triton ``ReLU^2`` on CUDA and eager PyTorch elsewhere."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_relu2(x)


def warm_fused_relu2_kernels(
    device: torch.device,
    *,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Compile forward and backward ``ReLU^2`` Triton kernels on ``device`` for ``dtypes``. Rank-local."""
    if triton is None or tl is None or device.type != "cuda" or not torch.cuda.is_available():
        return
    warm_triton_pdl(device)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.amp.autocast("cuda", enabled=False),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for dtype in dtypes:
            if dtype not in _SUPPORTED_DTYPES:
                continue
            x = torch.zeros((_BLOCK_SIZE,), device=device, dtype=dtype, requires_grad=True)
            out = fused_relu2(x)
            torch.autograd.grad(out, (x,), torch.zeros_like(out))
    torch.cuda.synchronize(device)
