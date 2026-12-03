"""Zero-cast BF16 LoRA linear forward and backward over a frozen base weight: casts only the low-rank adapter weights
once in forward, folds dropout inside autograd, writes fp32 adapter gradients via ``mm_fp32``, and fuses both the
forward delta and backward ``dx_base + dx_lora`` through cuBLAS ``addmm`` epilogues."""

from __future__ import annotations

import contextlib

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32, wide_dtype

_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_ADAPTER_DTYPES = (torch.bfloat16, torch.float32)


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def fused_lora_linear_supported(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
) -> bool:
    """Whether ``fused_lora_linear`` takes the zero-cast BF16 in-place ``addmm`` path for these operands."""
    if type(x) not in _PLAIN_TENSOR_TYPES or x.dtype != torch.bfloat16 or x.ndim < 2:
        return False
    device = x.device
    if (
        type(base_weight) not in _PLAIN_TENSOR_TYPES
        or base_weight.ndim != 2
        or base_weight.dtype != torch.bfloat16
        or base_weight.requires_grad
        or base_weight.device != device
    ):
        return False
    out_features, in_features = base_weight.shape
    if x.shape[-1] != in_features:
        return False
    if base_bias is not None and (
        type(base_bias) not in _PLAIN_TENSOR_TYPES
        or base_bias.ndim != 1
        or base_bias.dtype != torch.bfloat16
        or base_bias.requires_grad
        or base_bias.device != device
        or base_bias.shape[0] != out_features
    ):
        return False
    if (
        type(weight_a) not in _PLAIN_TENSOR_TYPES
        or weight_a.ndim != 2
        or weight_a.device != device
        or weight_a.dtype not in _ADAPTER_DTYPES
        or weight_a.shape[1] != in_features
    ):
        return False
    if (
        type(weight_b) not in _PLAIN_TENSOR_TYPES
        or weight_b.ndim != 2
        or weight_b.device != device
        or weight_b.dtype not in _ADAPTER_DTYPES
        or weight_b.shape[0] != out_features
        or weight_b.shape[1] != weight_a.shape[0]
    ):
        return False
    if not isinstance(scaling, (int, float)):
        return False
    return 0.0 <= dropout_p < 1.0


class _FusedLoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = base_weight.shape[0]
        n_rows = x.numel() // in_features if in_features else 0

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.scaling = float(scaling)
        ctx.dropout_p = float(dropout_p)
        ctx.wa_dtype = weight_a.dtype
        ctx.wb_dtype = weight_b.dtype
        ctx.wa_shape = weight_a.shape
        ctx.wb_shape = weight_b.shape
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, base_weight, None, None)
            return torch.empty((*orig_shape[:-1], out_features), device=x.device, dtype=x.dtype)

        with _autocast_off(x.device):
            x_2d = x.reshape(n_rows, in_features)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            compute_dtype = x_2d.dtype
            w_a_c = weight_a if weight_a.dtype == compute_dtype else weight_a.to(compute_dtype)
            w_b_c = weight_b if weight_b.dtype == compute_dtype else weight_b.to(compute_dtype)

            if base_bias is None:
                out = torch.mm(x_2d, base_weight.t())
            else:
                bias_c = base_bias if base_bias.dtype == compute_dtype else base_bias.to(compute_dtype)
                out = torch.addmm(bias_c, x_2d, base_weight.t())

            dropout_active = training and dropout_p > 0.0
            keep_mask: torch.Tensor | None = None
            if dropout_active:
                if x_2d.is_cuda:
                    x_drop, keep_mask = torch._fused_dropout(x_2d, 1.0 - dropout_p)
                else:
                    x_drop, keep_mask = torch.native_dropout(x_2d, dropout_p, True)
            else:
                x_drop = x_2d

            h = torch.mm(x_drop, w_a_c.t())
            # Single in-place GEMM with beta=1.0, alpha=scaling: avoids an [M, N] delta temporary and separate add.
            torch.addmm(out, h, w_b_c.t(), beta=1.0, alpha=scaling, out=out)

        need_x, _, _, need_wa, need_wb = ctx.needs_input_grad[:5]
        save_xd = x_drop if need_wa else None
        save_h = h if need_wb else None
        save_mask = keep_mask if (dropout_active and need_x) else None
        save_bw = base_weight if need_x else None
        save_wa_c = w_a_c if need_x else None
        save_wb_c = w_b_c if (need_wa or need_x) else None
        ctx.save_for_backward(save_xd, save_h, save_mask, save_bw, save_wa_c, save_wb_c)
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_dx, _, _, need_dwa, need_dwb = ctx.needs_input_grad[:5]
        x_drop, h, keep_mask, base_weight, w_a_c, w_b_c = ctx.saved_tensors

        if ctx.empty:
            dx = torch.zeros(ctx.orig_shape, device=grad_output.device, dtype=ctx.x_dtype) if need_dx else None
            dweight_a = torch.zeros(ctx.wa_shape, device=grad_output.device, dtype=ctx.wa_dtype) if need_dwa else None
            dweight_b = torch.zeros(ctx.wb_shape, device=grad_output.device, dtype=ctx.wb_dtype) if need_dwb else None
            return dx, None, None, dweight_a, dweight_b, None, None, None

        with _autocast_off(grad_output.device):
            n_out = ctx.wb_shape[0]
            dy = grad_output.reshape(-1, n_out)
            if dy.dtype != ctx.x_dtype:
                dy = dy.to(ctx.x_dtype)
            if not dy.is_contiguous():
                dy = dy.contiguous()

            scaling: float = ctx.scaling
            dweight_b: torch.Tensor | None = None
            if need_dwb:
                if ctx.wb_dtype == torch.float32 and dy.dtype != torch.float32:
                    gwb = mm_fp32(dy.t(), h)
                    if scaling != 1.0:
                        gwb.mul_(scaling)
                elif scaling != 1.0:
                    gwb = torch.empty(ctx.wb_shape, device=dy.device, dtype=dy.dtype)
                    torch.addmm(gwb, dy.t(), h, beta=0.0, alpha=scaling, out=gwb)
                else:
                    gwb = torch.mm(dy.t(), h)
                dweight_b = gwb if gwb.dtype == ctx.wb_dtype else gwb.to(ctx.wb_dtype)

            # Fold ``scaling`` into ``dh`` via cuBLAS alpha epilogue (beta=0), eliminating separate mul_ launches on
            # dweight_a and dx while preserving exact fp32 accumulation inside cuBLAS / mm_fp32.
            dh: torch.Tensor | None = None
            if need_dwa or need_dx:
                if scaling != 1.0:
                    dh = torch.empty((dy.shape[0], w_b_c.shape[1]), device=dy.device, dtype=dy.dtype)
                    torch.addmm(dh, dy, w_b_c, beta=0.0, alpha=scaling, out=dh)
                else:
                    dh = torch.mm(dy, w_b_c)

            dweight_a: torch.Tensor | None = None
            if need_dwa:
                if ctx.wa_dtype == torch.float32 and dy.dtype != torch.float32:
                    gwa = mm_fp32(dh.t(), x_drop)
                else:
                    gwa = torch.mm(dh.t(), x_drop)
                dweight_a = gwa if gwa.dtype == ctx.wa_dtype else gwa.to(ctx.wa_dtype)

            dx: torch.Tensor | None = None
            if need_dx:
                if keep_mask is not None:
                    dx_lora = torch.mm(dh, w_a_c)
                    scale = 1.0 / (1.0 - ctx.dropout_p)
                    if dy.is_cuda:
                        dx_2d = torch._masked_scale(dx_lora, keep_mask, scale)
                    else:
                        wide = wide_dtype(dy.dtype)
                        dx_2d = (dx_lora.to(wide) * keep_mask.to(wide) * scale).to(dy.dtype)
                    torch.addmm(dx_2d, dy, base_weight, beta=1.0, alpha=1.0, out=dx_2d)
                else:
                    dx_2d = torch.mm(dy, base_weight)
                    torch.addmm(dx_2d, dh, w_a_c, beta=1.0, alpha=1.0, out=dx_2d)
                dx = dx_2d.view(ctx.orig_shape)

        return dx, None, None, dweight_a, dweight_b, None, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    scaling: float,
    *,
    dropout_p: float = 0.0,
    training: bool = False,
    _validated: bool = False,
) -> torch.Tensor:
    """Compute ``F.linear(x, base_weight, base_bias) + scaling * F.linear(F.linear(dropout(x), weight_a), weight_b)``
    in bf16 without upcasting ``x`` or materializing an ``[M, N]`` LoRA delta tensor."""
    if not _validated and not fused_lora_linear_supported(
        x, base_weight, base_bias, weight_a, weight_b, scaling, dropout_p
    ):
        raise ValueError("fused_lora_linear requires frozen bf16 base weights, plain tensors, and 0 <= dropout_p < 1")
    return _FusedLoRALinear.apply(
        x,
        base_weight,
        base_bias,
        weight_a,
        weight_b,
        float(scaling),
        float(dropout_p),
        bool(training),
    )
