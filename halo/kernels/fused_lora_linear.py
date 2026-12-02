"""Zero-cast BF16 LoRA linear forward and backward over a frozen base weight: casts only the low-rank adapter weights
to bf16, runs dropout in bf16, and folds the scaled adapter delta into the base output via in-place ``addmm_``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable


def fused_lora_linear_supported(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
) -> bool:
    """Whether ``fused_lora_linear`` takes the zero-cast BF16 in-place ``addmm_`` path for these operands."""
    if type(x) not in (torch.Tensor, nn.Parameter):
        return False
    if x.dtype != torch.bfloat16 or x.ndim < 2:
        return False
    if type(base_weight) not in (torch.Tensor, nn.Parameter):
        return False
    if base_weight.ndim != 2 or base_weight.dtype != x.dtype or base_weight.requires_grad:
        return False
    if base_weight.device != x.device:
        return False
    if base_bias is not None:
        if type(base_bias) not in (torch.Tensor, nn.Parameter):
            return False
        if (
            base_bias.ndim != 1
            or base_bias.dtype != x.dtype
            or base_bias.requires_grad
            or base_bias.device != x.device
            or base_bias.shape[0] != base_weight.shape[0]
        ):
            return False
    for adapter_weight in (weight_a, weight_b):
        if type(adapter_weight) not in (torch.Tensor, nn.Parameter):
            return False
        if (
            adapter_weight.ndim != 2
            or adapter_weight.device != x.device
            or adapter_weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            return False
    if x.shape[-1] != base_weight.shape[1] or weight_a.shape[1] != base_weight.shape[1]:
        return False
    if weight_b.shape[0] != base_weight.shape[0] or weight_b.shape[1] != weight_a.shape[0]:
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
        compute_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        w_a = weight_a if weight_a.dtype == compute_dtype else weight_a.to(compute_dtype)
        w_b = weight_b if weight_b.dtype == compute_dtype else weight_b.to(compute_dtype)

        out = F.linear(x_2d, base_weight, base_bias)

        dropout_active = dropout_p > 0.0 and training and x_2d.numel() > 0
        keep_mask: torch.Tensor | None = None
        if dropout_active:
            keep_prob = 1.0 - dropout_p
            if x_2d.is_cuda:
                x_drop, keep_mask = torch.ops.aten._fused_dropout(x_2d, keep_prob)
            else:
                keep_mask = torch.empty(x_2d.shape, dtype=torch.bool, device=x_2d.device).bernoulli_(keep_prob)
                x_drop = (x_2d * keep_mask).mul_(1.0 / keep_prob)
        else:
            x_drop = x_2d

        h = torch.mm(x_drop, w_a.t())
        # Single in-place GEMM with beta=1.0, alpha=scaling: avoids an [M, N] delta temporary and separate add.
        out.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x_drop, keep_mask, base_weight, weight_a, weight_b, h)
        ctx.orig_shape = orig_shape
        ctx.scaling = float(scaling)
        ctx.dropout_p = float(dropout_p)
        ctx.dropout_active = dropout_active
        return out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_drop, keep_mask, base_weight, weight_a, weight_b, h = ctx.saved_tensors
        compute_dtype = base_weight.dtype
        n_out = base_weight.shape[0]
        grad_out = grad_output.to(dtype=compute_dtype).reshape(-1, n_out)

        scaling: float = ctx.scaling
        need_dx = ctx.needs_input_grad[0]
        need_dwa = ctx.needs_input_grad[3]
        need_dwb = ctx.needs_input_grad[4]

        dweight_b: torch.Tensor | None = None
        if need_dwb:
            dwb = torch.mm(grad_out.t(), h)
            dweight_b = dwb if weight_b.dtype == compute_dtype else dwb.to(dtype=weight_b.dtype)
            if scaling != 1.0:
                dweight_b.mul_(scaling)

        grad_h: torch.Tensor | None = None
        if need_dx or need_dwa:
            w_b = weight_b if weight_b.dtype == compute_dtype else weight_b.to(compute_dtype)
            grad_h = torch.mm(grad_out, w_b)
            if scaling != 1.0:
                grad_h.mul_(scaling)

        dweight_a: torch.Tensor | None = None
        if need_dwa:
            dwa = torch.mm(grad_h.t(), x_drop)
            dweight_a = dwa if weight_a.dtype == compute_dtype else dwa.to(dtype=weight_a.dtype)

        dx: torch.Tensor | None = None
        if need_dx:
            w_a = weight_a if weight_a.dtype == compute_dtype else weight_a.to(compute_dtype)
            dx_2d = torch.mm(grad_out, base_weight)
            if ctx.dropout_active:
                inv_keep_prob = 1.0 / (1.0 - ctx.dropout_p)
                dx_lora = torch.mm(grad_h, w_a)
                if dx_lora.is_cuda:
                    dx_lora = torch.ops.aten._masked_scale(dx_lora, keep_mask, inv_keep_prob)
                else:
                    dx_lora.mul_(keep_mask).mul_(inv_keep_prob)
                dx_2d.add_(dx_lora)
            else:
                dx_2d.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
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
) -> torch.Tensor:
    """Compute ``F.linear(x, base_weight, base_bias) + scaling * F.linear(F.linear(dropout(x), weight_a), weight_b)``
    in bf16 without upcasting ``x`` or materializing an ``[M, N]`` LoRA delta tensor."""
    if not fused_lora_linear_supported(x, base_weight, base_bias, weight_a, weight_b, scaling, dropout_p):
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
