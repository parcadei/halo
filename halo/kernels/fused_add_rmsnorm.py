"""Single-pass Triton fused Residual-Add + RMSNorm supporting both standard Llama-mode (``w * rms_norm(r + d)``)
and Qwen3.5 zero-centered Gemma-mode (``(1 + w) * rms_norm(r + d)``), with fused backward accumulating
``d_residual = d_delta = d_h_out + rms_norm_bwd(d_y)`` in one HBM pass and a zero-reduction LoRA path when
``weight.requires_grad`` is False."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_SINGLE_PASS_DIM = 16384
_BWD_MAX_BLOCKS = 256


def _fwd_launch_config(width: int) -> tuple[int, int, int]:
    """``(block_n, rows_per_cta, num_warps)`` keeping each row in registers for a single HBM pass."""
    block_n = max(triton.next_power_of_2(width), 32)
    if block_n <= 256:
        return block_n, 4, 4
    if block_n <= 1024:
        return block_n, 2, 4
    if block_n <= 4096:
        return block_n, 1, 8
    return block_n, 1, 16


def _bwd_launch_config(width: int) -> tuple[int, int]:
    """``(block_n, num_warps)`` for the backward kernel."""
    block_n = max(triton.next_power_of_2(width), 32)
    if block_n <= 512:
        return block_n, 4
    if block_n <= 4096:
        return block_n, 8
    return block_n, 16


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _fused_add_rmsnorm_fwd_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        h_out_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        eps,
        D: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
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
        offs = tl.multiple_of(rows * D, D & -D)[:, None] + cols64[None, :]

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        res_f32 = tl.load(res_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        delta_f32 = tl.load(delta_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h_cast = (res_f32 + delta_f32).to(h_out_ptr.dtype.element_ty)
        tl.store(h_out_ptr + offs, h_cast, mask=mask, eviction_policy="evict_first")

        h_f32 = h_cast.to(tl.float32)
        w_f32 = tl.load(w_ptr + cols64, mask=col_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        w_scale = (1.0 + w_f32) if ZERO_CENTERED else w_f32

        sum_sq = tl.sum(h_f32 * h_f32, axis=1)
        inv_d: tl.constexpr = 1.0 / D
        mean_sq = sum_sq * inv_d
        rstd = tl.rsqrt(mean_sq + eps)
        y_f32 = (h_f32 * rstd[:, None]) * w_scale[None, :]

        tl.store(y_ptr + offs, y_f32.to(y_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        tl.store(rstd_ptr + rows, rstd, mask=row_mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows", "num_blocks"])
    def _fused_add_rmsnorm_bwd_kernel(
        h_ptr,
        w_ptr,
        dh_out_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        num_blocks,
        D: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_DH: tl.constexpr,
        HAS_DY: tl.constexpr,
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

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        w_f32 = tl.load(w_ptr + cols64, mask=col_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        w_scale = (1.0 + w_f32) if ZERO_CENTERED else w_f32
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, n_rows, num_blocks):
            row64 = zero64 + row
            row_off = tl.multiple_of(row64 * D, D & -D) + cols64
            dx_f32 = tl.zeros((BLOCK_N,), dtype=tl.float32)

            if HAS_DY:
                h_f32 = tl.load(h_ptr + row_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                dy_f32 = tl.load(dy_ptr + row_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                rstd = tl.load(rstd_ptr + row64, eviction_policy="evict_first").to(tl.float32)
                x_hat = h_f32 * rstd
                if COMPUTE_DW:
                    dw_acc += dy_f32 * x_hat
                if COMPUTE_DX:
                    m = dy_f32 * w_scale
                    dot = tl.sum(m * x_hat, axis=0)
                    inv_d: tl.constexpr = 1.0 / D
                    c = dot * inv_d
                    dx_f32 = rstd * (m - x_hat * c)

            if COMPUTE_DX:
                if HAS_DH:
                    dx_f32 += tl.load(
                        dh_out_ptr + row_off, mask=col_mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                tl.store(
                    dx_ptr + row_off, dx_f32.to(dx_ptr.dtype.element_ty), mask=col_mask, eviction_policy="evict_first"
                )

        if COMPUTE_DW and HAS_DY:
            partial_off = tl.multiple_of(pid64 * D, D & -D) + cols64
            tl.store(partial_dw_ptr + partial_off, dw_acc, mask=col_mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows"])
    def _fused_add_rmsnorm_bwd_nodw_kernel(
        h_ptr,
        w_ptr,
        dh_out_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        D: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS: tl.constexpr,
        HAS_DH: tl.constexpr,
        HAS_DY: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """High-parallelism LoRA backward kernel (``weight.requires_grad == False``): zero ``partial_dw`` buffer and
        zero second reduction pass."""
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
        row_mask = rows < n_rows
        cols = tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
        col_mask = cols < D
        mask = row_mask[:, None] & col_mask[None, :]
        cols64 = cols.to(tl.int64)
        offs = tl.multiple_of(rows * D, D & -D)[:, None] + cols64[None, :]

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        dx_f32 = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        if HAS_DY:
            w_f32 = tl.load(w_ptr + cols64, mask=col_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            w_scale = (1.0 + w_f32) if ZERO_CENTERED else w_f32
            h_f32 = tl.load(h_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy_f32 = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x_hat = h_f32 * rstd[:, None]
            m = dy_f32 * w_scale[None, :]
            dot = tl.sum(m * x_hat, axis=1)
            inv_d: tl.constexpr = 1.0 / D
            c = dot * inv_d
            dx_f32 = rstd[:, None] * (m - x_hat * c[:, None])
        if HAS_DH:
            dx_f32 += tl.load(dh_out_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(dx_ptr + offs, dx_f32.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def fused_add_rmsnorm_eager(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference for ``h = residual + delta; y = rmsnorm(h, weight, eps)``."""
    h = residual + delta
    if zero_centered:
        h_f32 = h.float()
        normed = h_f32 * torch.rsqrt(h_f32.pow(2).mean(-1, keepdim=True) + eps)
        y = (normed * (1.0 + weight.float())).type_as(h)
        return h, y
    if weight.dtype == h.dtype:
        y = F.rms_norm(h, (h.shape[-1],), weight, eps)
    elif not weight.requires_grad:
        y = F.rms_norm(h, (h.shape[-1],), weight.to(h.dtype), eps)
    else:
        normed = F.rms_norm(h, (h.shape[-1],), None, eps)
        y = (weight * normed).to(h.dtype)
    return h, y


def _supports_triton_fused_add_rmsnorm(residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        triton is None
        or not residual.is_cuda
        or not delta.is_cuda
        or not weight.is_cuda
        or residual.device != delta.device
        or residual.device != weight.device
        or residual.ndim == 0
        or residual.shape != delta.shape
        or weight.ndim != 1
    ):
        return False
    width = residual.shape[-1]
    if width <= 0 or width > _MAX_SINGLE_PASS_DIM or weight.shape[0] != width:
        return False
    if (
        residual.dtype != delta.dtype
        or residual.dtype not in _SUPPORTED_DTYPES
        or weight.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    return (
        not hasattr(residual, "_local_tensor")
        and not hasattr(delta, "_local_tensor")
        and not hasattr(weight, "_local_tensor")
    )


class _FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        zero_centered: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        delta_c = delta if delta.is_contiguous() else delta.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        width = res_c.shape[-1]
        n_rows = res_c.numel() // width

        h_out = torch.empty(res_c.shape, device=res_c.device, dtype=res_c.dtype)
        y_out = torch.empty(res_c.shape, device=res_c.device, dtype=res_c.dtype)
        rstd = torch.empty(n_rows, device=res_c.device, dtype=torch.float32)

        if n_rows > 0:
            block_n, rows_per_cta, num_warps = _fwd_launch_config(width)
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            use_pdl = triton_pdl_enabled(res_c.device)
            _fused_add_rmsnorm_fwd_kernel[grid](
                res_c,
                delta_c,
                w_c,
                h_out,
                y_out,
                rstd,
                n_rows,
                float(eps),
                D=width,
                ZERO_CENTERED=bool(zero_centered),
                BLOCK_N=block_n,
                ROWS=rows_per_cta,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )

        ctx.save_for_backward(h_out, w_c, rstd)
        ctx.width = width
        ctx.zero_centered = bool(zero_centered)
        ctx.w_dtype = weight.dtype
        return h_out, y_out

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor | None, grad_y: torch.Tensor | None):
        h_out, w_c, rstd = ctx.saved_tensors
        need_res, need_delta, need_dw = ctx.needs_input_grad[:3]
        need_dx = need_res or need_delta
        width = ctx.width
        n_rows = rstd.numel()

        if (grad_h is None and grad_y is None) or not (need_dx or need_dw) or n_rows == 0:
            zero_x = torch.zeros_like(h_out) if (need_dx and n_rows == 0) else None
            zero_w = torch.zeros_like(w_c, dtype=ctx.w_dtype) if (need_dw and n_rows == 0) else None
            return (
                zero_x if need_res else None,
                zero_x if need_delta else None,
                zero_w if need_dw else None,
                None,
                None,
            )

        has_dh = grad_h is not None
        has_dy = grad_y is not None
        dh_c = (grad_h if grad_h.is_contiguous() else grad_h.contiguous()) if has_dh else h_out
        dy_c = (grad_y if grad_y.is_contiguous() else grad_y.contiguous()) if has_dy else h_out

        dx = torch.empty(h_out.shape, device=h_out.device, dtype=h_out.dtype) if need_dx else h_out
        out_dw: torch.Tensor | None = None

        use_pdl = triton_pdl_enabled(h_out.device)
        if not need_dw:
            block_n, rows_per_cta, num_warps = _fwd_launch_config(width)
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _fused_add_rmsnorm_bwd_nodw_kernel[grid](
                h_out,
                w_c,
                dh_c,
                dy_c,
                rstd,
                dx,
                n_rows,
                D=width,
                ZERO_CENTERED=ctx.zero_centered,
                BLOCK_N=block_n,
                ROWS=rows_per_cta,
                HAS_DH=has_dh,
                HAS_DY=has_dy,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
        else:
            block_n, num_warps = _bwd_launch_config(width)
            num_blocks = min(n_rows, _BWD_MAX_BLOCKS)
            partial_dw = torch.empty((num_blocks, width), device=w_c.device, dtype=torch.float32) if has_dy else rstd
            _fused_add_rmsnorm_bwd_kernel[(num_blocks,)](
                h_out,
                w_c,
                dh_c,
                dy_c,
                rstd,
                dx,
                partial_dw,
                n_rows,
                num_blocks,
                D=width,
                ZERO_CENTERED=ctx.zero_centered,
                BLOCK_N=block_n,
                HAS_DH=has_dh,
                HAS_DY=has_dy,
                COMPUTE_DX=need_dx,
                COMPUTE_DW=True,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
            out_dw = partial_dw.sum(dim=0).to(ctx.w_dtype) if has_dy else torch.zeros_like(w_c, dtype=ctx.w_dtype)

        out_res = dx if need_res else None
        out_delta = dx if need_delta else None
        return out_res, out_delta, out_dw, None, None


def fused_add_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(residual + delta, rms_norm(residual + delta, weight, eps))`` in one Triton pass on CUDA, falling
    back cleanly to eager off CUDA or outside the single-pass width limit."""
    if _supports_triton_fused_add_rmsnorm(residual, delta, weight):
        return _FusedAddRMSNormFunction.apply(residual, delta, weight, float(eps), bool(zero_centered))
    return fused_add_rmsnorm_eager(residual, delta, weight, float(eps), zero_centered=zero_centered)


def fused_add_rmsnorm_triton(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke the Triton fused Add+RMSNorm autograd function directly (for interpreted/CUDA kernel testing)."""
    return _FusedAddRMSNormFunction.apply(residual, delta, weight, float(eps), bool(zero_centered))


def warm_fused_add_rmsnorm_kernels(
    dim: int,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    device: torch.device,
    *,
    zero_centered: bool = False,
    weight_requires_grad: bool = True,
) -> None:
    """Rank-local startup warmup for fused Add+RMSNorm forward and backward (both LoRA and full-SFT paths)."""
    if (
        triton is None
        or device.type != "cuda"
        or x_dtype not in _SUPPORTED_DTYPES
        or w_dtype not in _SUPPORTED_DTYPES
        or not 0 < dim <= _MAX_SINGLE_PASS_DIM
    ):
        return
    with torch.enable_grad():
        res = torch.zeros((4, dim), device=device, dtype=x_dtype, requires_grad=True)
        delta = torch.zeros((4, dim), device=device, dtype=x_dtype, requires_grad=True)
        w = torch.zeros((dim,), device=device, dtype=w_dtype, requires_grad=weight_requires_grad)
        h, y = fused_add_rmsnorm(res, delta, w, 1e-6, zero_centered=zero_centered)
        (h.sum() + y.sum()).backward()
