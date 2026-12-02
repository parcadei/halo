"""Zero-cast fused LoRA linear for PEFT ``LoraLinear`` modules. Keeps activations and dropout in the base compute dtype,
casts only the low-rank adapter weights, and folds the LoRA output and input-gradient additions into cuBLAS ``addmm``
epilogues while transparently falling back to ``module(x)`` on unsupported adapters, DTensors, or hooks."""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:  # pragma: no cover - CPU-only hosts without PEFT
    _PeftLoraLinear = None

_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LORA_LINEAR_TYPES: tuple[type, ...] = (_PeftLoraLinear,) if _PeftLoraLinear is not None else ()


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def _resolve_compute_dtype(x: torch.Tensor, base_weight: torch.Tensor) -> torch.dtype | None:
    device_type = x.device.type
    if device_type in ("cuda", "cpu") and torch.is_autocast_enabled(device_type):
        compute_dtype = torch.get_autocast_dtype(device_type)
        return compute_dtype if compute_dtype in _FUSED_DTYPES else None
    if x.dtype != base_weight.dtype or base_weight.dtype not in _FUSED_DTYPES:
        return None
    return base_weight.dtype


def _resolve_fusable_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool, torch.dtype] | None:
    if type(module) not in _LORA_LINEAR_TYPES or "forward" in module.__dict__ or _has_module_hooks(module):
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    if getattr(module, "fan_in_fan_out", False):
        return None

    active_adapters = getattr(module, "active_adapters", ())
    if len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    if adapter in getattr(module, "merged_adapters", ()):
        return None
    lora_variant = getattr(module, "lora_variant", None)
    if lora_variant and adapter in lora_variant:
        return None
    lora_mag = getattr(module, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return None
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    dropout_map = getattr(module, "lora_dropout", None)
    scaling_map = getattr(module, "scaling", None)
    if (
        not lora_a_map
        or not lora_b_map
        or not dropout_map
        or not scaling_map
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or adapter not in dropout_map
        or adapter not in scaling_map
    ):
        return None

    base_layer = module.get_base_layer() if hasattr(module, "get_base_layer") else getattr(module, "base_layer", None)
    if type(base_layer) is not nn.Linear or "forward" in base_layer.__dict__ or _has_module_hooks(base_layer):
        return None
    if base_layer.weight.requires_grad:
        return None
    if base_layer.bias is not None and base_layer.bias.requires_grad:
        return None

    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout = dropout_map[adapter]
    if type(lora_a) is not nn.Linear or "forward" in lora_a.__dict__ or _has_module_hooks(lora_a):
        return None
    if type(lora_b) is not nn.Linear or "forward" in lora_b.__dict__ or _has_module_hooks(lora_b):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if "forward" in dropout.__dict__ or _has_module_hooks(dropout):
        return None

    if type(dropout) is nn.Identity:
        dropout_p = 0.0
        drop_training = False
    elif type(dropout) is nn.Dropout:
        dropout_p = float(dropout.p)
        if not 0.0 <= dropout_p < 1.0:
            return None
        drop_training = bool(dropout.training)
    else:
        return None

    if (
        hasattr(x, "to_local")
        or hasattr(base_layer.weight, "to_local")
        or (base_layer.bias is not None and hasattr(base_layer.bias, "to_local"))
        or hasattr(lora_a.weight, "to_local")
        or hasattr(lora_b.weight, "to_local")
    ):
        return None

    if x.ndim < 2 or x.dtype not in _FUSED_DTYPES:
        return None
    if (
        base_layer.weight.device != x.device
        or (
            base_layer.bias is not None
            and (base_layer.bias.device != x.device or base_layer.bias.dtype not in _FUSED_DTYPES)
        )
        or lora_a.weight.device != x.device
        or lora_b.weight.device != x.device
        or lora_a.weight.dtype not in _FUSED_DTYPES
        or lora_b.weight.dtype not in _FUSED_DTYPES
    ):
        return None
    if not x.is_cuda and x.dtype != base_layer.weight.dtype:
        return None

    out_features, in_features = base_layer.weight.shape
    rank = lora_a.weight.shape[0]
    if (
        x.shape[-1] != in_features
        or lora_a.weight.shape[1] != in_features
        or lora_b.weight.shape != (out_features, rank)
    ):
        return None

    compute_dtype = _resolve_compute_dtype(x, base_layer.weight)
    if compute_dtype is None:
        return None

    return base_layer, lora_a, lora_b, float(scaling_map[adapter]), dropout_p, drop_training, compute_dtype


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            raise RuntimeError("_FusedLoraLinear requires frozen base_layer parameters.")

        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = base_w.shape[0]
        device = x.device
        n_rows = x.numel() // in_features if in_features else 0

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.a_dtype = lora_a_w.dtype
        ctx.b_dtype = lora_b_w.dtype
        ctx.compute_dtype = compute_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, base_w, lora_a_w, lora_b_w)
            return torch.empty((*orig_shape[:-1], out_features), device=device, dtype=compute_dtype)

        autocast_ctx = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            x_c = x if x.dtype == compute_dtype else x.to(compute_dtype)
            x_2d = x_c.contiguous().reshape(n_rows, in_features)
            base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            base_b_c = (
                None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
            )
            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            out_2d = F.linear(x_2d, base_w_c, base_b_c)

            use_dropout = training and dropout_p > 0.0
            drop_mask: torch.Tensor | None = None
            if use_dropout:
                keep_p = 1.0 - dropout_p
                if device.type == "cuda":
                    x_drop, drop_mask = torch._fused_dropout(x_2d, keep_p)
                else:
                    drop_mask = (torch.rand(x_2d.shape, device=device, dtype=torch.float32) < keep_p).to(torch.uint8)
                    x_drop = (x_2d.float() * drop_mask.to(torch.float32) * (1.0 / keep_p)).to(compute_dtype)
            else:
                x_drop = x_2d

            h = torch.mm(x_drop, a_c.t())
            torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)

        save_x_drop = x_drop if ctx.needs_input_grad[3] else None
        save_h = h if ctx.needs_input_grad[4] else None
        save_mask = drop_mask if (use_dropout and ctx.needs_input_grad[0]) else None
        ctx.save_for_backward(save_x_drop, save_h, save_mask, base_w, lora_a_w, lora_b_w)
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_drop, h, drop_mask, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        needs_x, _, _, needs_a, needs_b = ctx.needs_input_grad[:5]

        if ctx.empty:
            d_x = torch.zeros(ctx.orig_shape, device=base_w.device, dtype=ctx.x_dtype) if needs_x else None
            d_a = torch.zeros_like(lora_a_w) if needs_a else None
            d_b = torch.zeros_like(lora_b_w) if needs_b else None
            return d_x, None, None, d_a, d_b, None, None, None, None

        compute_dtype = ctx.compute_dtype
        scaling = ctx.scaling
        out_features = base_w.shape[0]
        device = grad_out.device

        autocast_ctx = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            d_out_c = grad_out if grad_out.dtype == compute_dtype else grad_out.to(compute_dtype)
            d_out_2d = d_out_c.contiguous().reshape(-1, out_features)

            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            d_b: torch.Tensor | None = None
            if needs_b:
                if ctx.b_dtype == torch.float32 and compute_dtype != torch.float32:
                    d_b = mm_fp32(d_out_2d.t(), h)
                else:
                    d_b = torch.mm(d_out_2d.t(), h)
                if scaling != 1.0:
                    d_b.mul_(scaling)
                if d_b.dtype != ctx.b_dtype:
                    d_b = d_b.to(ctx.b_dtype)

            d_h = torch.mm(d_out_2d, b_c) if (needs_a or needs_x) else None

            d_a: torch.Tensor | None = None
            if needs_a:
                if ctx.a_dtype == torch.float32 and compute_dtype != torch.float32:
                    d_a = mm_fp32(d_h.t(), x_drop)
                else:
                    d_a = torch.mm(d_h.t(), x_drop)
                if scaling != 1.0:
                    d_a.mul_(scaling)
                if d_a.dtype != ctx.a_dtype:
                    d_a = d_a.to(ctx.a_dtype)

            d_x: torch.Tensor | None = None
            if needs_x:
                base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
                if drop_mask is not None:
                    d_x_lora = torch.mm(d_h, a_c)
                    scale = scaling / (1.0 - ctx.dropout_p)
                    if device.type == "cuda":
                        d_x_2d = torch._masked_scale(d_x_lora, drop_mask, scale)
                    else:
                        d_x_2d = (d_x_lora.float() * drop_mask.to(torch.float32) * scale).to(compute_dtype)
                    torch.addmm(d_x_2d, d_out_2d, base_w_c, beta=1.0, alpha=1.0, out=d_x_2d)
                else:
                    d_x_2d = torch.mm(d_out_2d, base_w_c)
                    torch.addmm(d_x_2d, d_h, a_c, beta=1.0, alpha=scaling, out=d_x_2d)
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

        return d_x, None, None, d_a, d_b, None, None, None, None


def is_fusable_lora_linear(module: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``module(x)`` can take the zero-cast fused LoRA linear path."""
    return _resolve_fusable_lora(module, x) is not None


def fused_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``module(x)`` through the zero-cast fused LoRA path when ``module`` is a single-adapter frozen-base PEFT
    ``LoraLinear`` with no hooks, variants, or DTensors; delegate straight to ``module(x)`` otherwise."""
    resolved = _resolve_fusable_lora(module, x)
    if resolved is None:
        return module(x)
    base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, compute_dtype = resolved
    return _FusedLoraLinear.apply(
        x,
        base_layer.weight,
        base_layer.bias,
        lora_a.weight,
        lora_b.weight,
        scaling,
        dropout_p,
        drop_training,
        compute_dtype,
    )
