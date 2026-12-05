"""Hopper SM90 rowwise FP8 (``torch.float8_e4m3fn``) dense SwiGLU MLP GEMMs.

Uses PyTorch's native ``torch._scaled_mm(..., out_dtype=torch.bfloat16, use_fast_accum=False)``
with FP32 row/column scales for ``gate_proj``, ``up_proj``, and ``down_proj`` in both forward
and backward (``dX`` and ``dW``). ``use_fast_accum=False`` forces FP32 WGMMA promotion across
K-tiles to prevent low-precision accumulation drift.

Design invariants:
  * Opt-in via ``HALO_SM90_ROWWISE_FP8=1`` (default ``False`` until parity-verified).
  * Strict layer protection: applies only to interior dense MLP layers
    ``layer_idx in [keep_first_layers, num_layers - keep_last_layers - 1]`` (default ``[2, N-3]``).
    Attention, norms, embeddings, LM head, vision towers, and first/last 2 layers always stay
    in exact BF16/FP32.
  * Fast 128-bit vectorized Triton rowwise ``bf16 -> (fp8_e4m3fn, fp32_scale)`` cast with a
    PyTorch eager fallback on CPU/non-CUDA hosts. Zero host syncs, CUDA-graph capture safe.
  * Shared-input quantization: ``x`` is quantized once for ``gate_proj`` + ``up_proj`` forward,
    and ``x.t()`` is quantized once for ``dW_gate`` + ``dW_up`` backward. ``act`` is recomputed
    in backward rather than saved, avoiding extra ``[T, I]`` activation VRAM.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

try:
    from halo.kernels.fused_glu import GluCombine as _GluCombine

    _SILU_COMBINE: Any = _GluCombine.silu()
except Exception:  # pragma: no cover - CPU-only hosts without Triton
    def _silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up

    _SILU_COMBINE = _silu_mul_eager

_ENV_VAR = "HALO_SM90_ROWWISE_FP8"
_BWD_ENV_VAR = "HALO_SM90_ROWWISE_FP8_BWD"
_VALID_BWD_MODES = frozenset({"fp8", "dgrad", "bf16"})

DEFAULT_KEEP_FIRST_LAYERS = 2
DEFAULT_KEEP_LAST_LAYERS = 2

_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12
_ALIGN = 16


def sm90_rowwise_fp8_enabled() -> bool:
    """Return ``True`` iff ``HALO_SM90_ROWWISE_FP8`` is explicitly enabled (default ``False``)."""
    return env_flag(_ENV_VAR, default=False)


def sm90_rowwise_fp8_backward_mode() -> str:
    """Backward precision mode: ``'fp8'`` (dX + dW in FP8), ``'dgrad'`` (dX FP8, dW BF16), or ``'bf16'``."""
    raw = os.environ.get(_BWD_ENV_VAR, "fp8").strip().lower()
    return raw if raw in _VALID_BWD_MODES else "fp8"


def is_eligible_mlp_layer(
    layer_idx: int | None,
    num_layers: int | None,
    *,
    keep_first_layers: int = DEFAULT_KEEP_FIRST_LAYERS,
    keep_last_layers: int = DEFAULT_KEEP_LAST_LAYERS,
) -> bool:
    """Fail-closed interior-layer predicate: ``True`` iff ``layer_idx in [keep_first, num_layers - keep_last - 1]``."""
    if layer_idx is None or num_layers is None or num_layers <= 0:
        return False
    if keep_first_layers < 0 or keep_last_layers < 0:
        return False
    return keep_first_layers <= layer_idx < (num_layers - keep_last_layers)


def supports_sm90_rowwise_fp8(device: torch.device, dtype: torch.dtype) -> bool:
    """Return ``True`` on SM90+ CUDA devices with BF16 inputs and native ``torch._scaled_mm``."""
    if dtype != torch.bfloat16 or device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        return False
    if not hasattr(torch, "_scaled_mm"):
        return False
    try:
        sm_major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return sm_major >= 9


if triton is not None:

    @triton.jit
    def _rowwise_fp8_quant_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        K,
        stride_xm,
        stride_qm,
        BLOCK_K: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x = x_ptr + row * stride_xm
        row_q = q_ptr + row * stride_qm

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(x * (1.0 / scale), -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + row, scale)
        else:
            amax = 0.0
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
                q = tl.clamp(x * inv_scale, -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + row, scale)


def _quantize_rowwise_fp8_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for rowwise ``bf16/fp32 -> (float8_e4m3fn, fp32 [M, 1])`` quantization."""
    x_f32 = x_2d.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
    q = (x_f32 / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def quantize_rowwise_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D row-major tensor ``[M, K]`` into ``(q_fp8 [M, K], scale_fp32 [M, 1])``."""
    x_contig = x_2d.contiguous()
    if triton is not None and x_contig.is_cuda and x_contig.numel() > 0:
        rows, cols = x_contig.shape
        q = torch.empty((rows, cols), device=x_contig.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 1), device=x_contig.device, dtype=torch.float32)
        block_k = min(4096, max(128, int(triton.next_power_of_2(cols))))
        num_warps = 8 if block_k >= 2048 else 4
        _rowwise_fp8_quant_kernel[(rows,)](
            x_contig,
            q,
            scale,
            cols,
            x_contig.stride(0),
            q.stride(0),
            BLOCK_K=block_k,
            SINGLE_PASS=(cols <= block_k),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        return q, scale
    return _quantize_rowwise_fp8_eager(x_contig)


def _scaled_mm_rowwise(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_row: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``(a_fp8 * scale_a) @ (b_fp8_row * scale_b)^T`` via SM90 ``torch._scaled_mm`` (CPU fallback)."""
    if a_fp8.is_cuda:
        return torch._scaled_mm(
            a_fp8,
            b_fp8_row.t(),
            scale_a=scale_a,
            scale_b=scale_b.t(),
            out_dtype=out_dtype,
            use_fast_accum=False,
        )
    a_deq = a_fp8.float() * scale_a
    b_deq = b_fp8_row.float() * scale_b
    return (a_deq @ b_deq.t()).to(out_dtype)


class _Sm90RowwiseFp8SwiGLUMLP(torch.autograd.Function):
    """Rowwise FP8 dense SwiGLU MLP with shared-input quantization and no saved ``postact``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        bwd_mode: str,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out_dtype = x.dtype

        x_fp8, sx = quantize_rowwise_fp8(x_2d)
        wg_fp8, swg = quantize_rowwise_fp8(w_gate)
        wu_fp8, swu = quantize_rowwise_fp8(w_up)

        gate = _scaled_mm_rowwise(x_fp8, sx, wg_fp8, swg, out_dtype=out_dtype)
        up = _scaled_mm_rowwise(x_fp8, sx, wu_fp8, swu, out_dtype=out_dtype)
        act = _SILU_COMBINE(gate, up) if gate.is_cuda else (F.silu(gate.float()) * up.float()).to(out_dtype)

        act_fp8, sact = quantize_rowwise_fp8(act)
        wd_fp8, swd = quantize_rowwise_fp8(w_down)
        out = _scaled_mm_rowwise(act_fp8, sact, wd_fp8, swd, out_dtype=out_dtype)

        ctx.save_for_backward(x_2d, gate, up, w_gate, w_up, w_down)
        ctx.orig_shape = orig_shape
        ctx.bwd_mode = bwd_mode
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_2d, gate, up, w_gate, w_up, w_down = ctx.saved_tensors
        bwd_mode: str = ctx.bwd_mode
        needs_x, needs_wg, needs_wu, needs_wd = ctx.needs_input_grad[:4]
        dy = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        dtype = dy.dtype
        use_fp8_dgrad = bwd_mode in ("fp8", "dgrad")
        use_fp8_wgrad = bwd_mode == "fp8"

        dx = dw_gate = dw_up = dw_down = None

        g_f32 = gate.float()
        u_f32 = up.float()
        sig = torch.sigmoid(g_f32)
        silu_g = g_f32 * sig

        if needs_wd:
            act = (silu_g * u_f32).to(dtype)
            if use_fp8_wgrad:
                dyt_fp8, sdyt = quantize_rowwise_fp8(dy.t())
                actt_fp8, sactt = quantize_rowwise_fp8(act.t())
                dw_down = _scaled_mm_rowwise(dyt_fp8, sdyt, actt_fp8, sactt, out_dtype=w_down.dtype)
            else:
                dw_down = (dy.t() @ act).to(w_down.dtype)

        if needs_x or needs_wg or needs_wu:
            if use_fp8_dgrad:
                dy_fp8, sdy = quantize_rowwise_fp8(dy)
                wdt_fp8, swdt = quantize_rowwise_fp8(w_down.t())
                d_act = _scaled_mm_rowwise(dy_fp8, sdy, wdt_fp8, swdt, out_dtype=dtype)
            else:
                d_act = dy @ w_down

            da_f32 = d_act.float()
            d_gate = (da_f32 * u_f32 * (sig * (1.0 + g_f32 * (1.0 - sig)))).to(dtype)
            d_up = (da_f32 * silu_g).to(dtype)

            if needs_x:
                if use_fp8_dgrad:
                    dg_fp8, sdg = quantize_rowwise_fp8(d_gate)
                    wgt_fp8, swgt = quantize_rowwise_fp8(w_gate.t())
                    du_fp8, sdu = quantize_rowwise_fp8(d_up)
                    wut_fp8, swut = quantize_rowwise_fp8(w_up.t())
                    dx_2d = _scaled_mm_rowwise(dg_fp8, sdg, wgt_fp8, swgt, out_dtype=x_2d.dtype) + _scaled_mm_rowwise(
                        du_fp8, sdu, wut_fp8, swut, out_dtype=x_2d.dtype
                    )
                else:
                    dx_2d = (d_gate @ w_gate + d_up @ w_up).to(x_2d.dtype)
                dx = dx_2d.reshape(ctx.orig_shape)

            if needs_wg or needs_wu:
                if use_fp8_wgrad:
                    xt_fp8, sxt = quantize_rowwise_fp8(x_2d.t())
                    if needs_wg:
                        dgt_fp8, sdgt = quantize_rowwise_fp8(d_gate.t())
                        dw_gate = _scaled_mm_rowwise(dgt_fp8, sdgt, xt_fp8, sxt, out_dtype=w_gate.dtype)
                    if needs_wu:
                        dut_fp8, sdut = quantize_rowwise_fp8(d_up.t())
                        dw_up = _scaled_mm_rowwise(dut_fp8, sdut, xt_fp8, sxt, out_dtype=w_up.dtype)
                else:
                    if needs_wg:
                        dw_gate = (d_gate.t() @ x_2d).to(w_gate.dtype)
                    if needs_wu:
                        dw_up = (d_up.t() @ x_2d).to(w_up.dtype)

        return dx, dw_gate, dw_up, dw_down, None


def sm90_rowwise_fp8_swiglu_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    bwd_mode: str = "fp8",
) -> torch.Tensor:
    """Direct entrypoint for rowwise FP8 dense SwiGLU MLP (uses SM90 ``_scaled_mm`` on CUDA, eager sim on CPU)."""
    mode = bwd_mode if bwd_mode in _VALID_BWD_MODES else "fp8"
    return _Sm90RowwiseFp8SwiGLUMLP.apply(x, w_gate, w_up, w_down, mode)


def _is_plain_linear_no_bias(module: nn.Module, *, device: torch.device, dtype: torch.dtype) -> bool:
    if type(module) is not nn.Linear or module.bias is not None:
        return False
    if getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None):
        return False
    weight = getattr(module, "weight", None)
    if weight is None or hasattr(weight, "_local_tensor") or type(weight).__name__ == "DTensor":
        return False
    return weight.device == device and weight.dtype == dtype


def try_sm90_rowwise_fp8_swiglu_mlp(
    gate_proj: nn.Module,
    up_proj: nn.Module,
    down_proj: nn.Module,
    x: torch.Tensor,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    keep_first_layers: int = DEFAULT_KEEP_FIRST_LAYERS,
    keep_last_layers: int = DEFAULT_KEEP_LAST_LAYERS,
) -> torch.Tensor | None:
    """Fail-closed SM90 rowwise FP8 dense SwiGLU MLP dispatch.

    Returns ``None`` unless ``HALO_SM90_ROWWISE_FP8=1``, ``layer_idx`` is an eligible interior
    layer, the device is SM90+ with BF16 inputs, all three projections are plain bias-free
    ``nn.Linear`` modules, and ``M, H, I`` are multiples of 16.
    """
    if not sm90_rowwise_fp8_enabled():
        return None
    if not is_eligible_mlp_layer(
        layer_idx,
        num_layers,
        keep_first_layers=keep_first_layers,
        keep_last_layers=keep_last_layers,
    ):
        return None
    if x.ndim < 2 or not supports_sm90_rowwise_fp8(x.device, x.dtype):
        return None
    for proj in (gate_proj, up_proj, down_proj):
        if not _is_plain_linear_no_bias(proj, device=x.device, dtype=x.dtype):
            return None

    hidden = x.shape[-1]
    tokens = x.numel() // hidden
    inter = gate_proj.weight.shape[0]
    if tokens <= 0 or (tokens % _ALIGN) != 0 or (hidden % _ALIGN) != 0 or (inter % _ALIGN) != 0:
        return None
    if (
        up_proj.weight.shape != (inter, hidden)
        or gate_proj.weight.shape != (inter, hidden)
        or down_proj.weight.shape != (hidden, inter)
    ):
        return None

    return _Sm90RowwiseFp8SwiGLUMLP.apply(
        x,
        gate_proj.weight,
        up_proj.weight,
        down_proj.weight,
        sm90_rowwise_fp8_backward_mode(),
    )


__all__ = [
    "DEFAULT_KEEP_FIRST_LAYERS",
    "DEFAULT_KEEP_LAST_LAYERS",
    "is_eligible_mlp_layer",
    "quantize_rowwise_fp8",
    "sm90_rowwise_fp8_backward_mode",
    "sm90_rowwise_fp8_enabled",
    "sm90_rowwise_fp8_swiglu_mlp",
    "supports_sm90_rowwise_fp8",
    "try_sm90_rowwise_fp8_swiglu_mlp",
]
