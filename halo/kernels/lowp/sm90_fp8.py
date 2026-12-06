"""Hopper SM90 rowwise FP8 (``torch.float8_e4m3fn``) dense SwiGLU MLP GEMMs.

Uses PyTorch's native ``torch._scaled_mm(..., out_dtype=torch.bfloat16, use_fast_accum=True)``
with FP32 row/column scales for ``gate_proj``, ``up_proj``, and ``down_proj`` in both forward
and backward (``dX`` and ``dW``). ``use_fast_accum=True`` unlocks Hopper's full FP8 WGMMA
Tensor Core throughput (opt-out via ``HALO_SM90_ROWWISE_FP8_FAST_ACCUM=0`` for FP32 promotion
across K-tiles).

Design invariants:
  * Enabled by default; set ``HALO_SM90_ROWWISE_FP8=0`` to opt out.
  * Token-count gate: defaults to ``T >= 8192`` (``HALO_SM90_ROWWISE_FP8_MIN_TOKENS=8192``) so
    small token counts stay on cuBLAS + PDL.
  * Strict layer protection: applies only to interior dense MLP layers
    ``layer_idx in [keep_first_layers, num_layers - keep_last_layers - 1]`` (default ``[3, N-4]``).
    Attention, norms, embeddings, LM head, vision towers, and the protected layers stay
    in exact BF16/FP32.
  * Fused forward ``SwiGLU + rowwise FP8 quantize`` (``_fused_swiglu_quant_fp8_kernel``) writes
    ``(act_fp8, act_scale)`` directly from ``(gate, up)`` in one pass without materializing a
    ``[T, I]`` BF16 intermediate.
  * Zero-copy 128-bit vectorized Triton tiled transpose-quantize (``_colwise_fp8_quant_kernel``
    and ``_fused_swiglu_colwise_quant_fp8_kernel``) for ``dX`` and ``dW`` inputs, eliminating
    PyTorch ``.t().contiguous()`` HBM copies and eager FP32 backward intermediates. Zero host
    syncs, CUDA-graph capture safe.
  * Shared-input quantization: ``x`` is quantized once for ``gate_proj`` + ``up_proj`` forward,
    and ``x.t()`` is quantized once for ``dW_gate`` + ``dW_up`` backward. ``act`` is recomputed
    in backward rather than saved, avoiding extra ``[T, I]`` activation VRAM.
"""

from __future__ import annotations

import os
from threading import local
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag, env_non_negative_int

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
_FAST_ACCUM_ENV_VAR = "HALO_SM90_ROWWISE_FP8_FAST_ACCUM"
_MIN_TOKENS_ENV_VAR = "HALO_SM90_ROWWISE_FP8_MIN_TOKENS"
_VALID_BWD_MODES = frozenset({"fp8", "dgrad", "bf16"})

DEFAULT_KEEP_FIRST_LAYERS = 3
DEFAULT_KEEP_LAST_LAYERS = 3
DEFAULT_MIN_TOKENS = 8192

_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12
_ALIGN = 16
_SCRATCH_ROW_ALIGNMENT = 256

_fp8_scratch = local()


class _Fp8ScratchSlot:
    def __init__(self) -> None:
        self.values: torch.Tensor | None = None
        self.scales: torch.Tensor | None = None

    def buffers(self, rows: int, cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = ((rows + _SCRATCH_ROW_ALIGNMENT - 1) // _SCRATCH_ROW_ALIGNMENT) * _SCRATCH_ROW_ALIGNMENT
        if self.values is None or self.values.numel() < capacity * cols:
            self.values = torch.empty(capacity * cols, device=device, dtype=torch.float8_e4m3fn)
        if self.scales is None or self.scales.numel() < capacity:
            self.scales = torch.empty(capacity, device=device, dtype=torch.float32)
        return self.values[: rows * cols].view(rows, cols), self.scales[:rows].view(rows, 1)


def _fp8_scratch_slots(x: torch.Tensor) -> tuple[_Fp8ScratchSlot | None, _Fp8ScratchSlot | None]:
    if triton is None or not x.is_cuda:
        return None, None
    stream = torch.cuda.current_stream(x.device)
    # Captured addresses must belong to the graph, not the eager stream's arena.
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return _Fp8ScratchSlot(), _Fp8ScratchSlot()
    # Each slot is written and consumed on the same stream before its next use.
    if getattr(_fp8_scratch, "stream", None) != stream:
        _fp8_scratch.stream = stream
        _fp8_scratch.slots = _Fp8ScratchSlot(), _Fp8ScratchSlot()
    return _fp8_scratch.slots


def _fp8_quant_buffers(
    rows: int, cols: int, device: torch.device, scratch: _Fp8ScratchSlot | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if scratch is not None:
        return scratch.buffers(rows, cols, device)
    return (
        torch.empty((rows, cols), device=device, dtype=torch.float8_e4m3fn),
        torch.empty((rows, 1), device=device, dtype=torch.float32),
    )


def sm90_rowwise_fp8_enabled() -> bool:
    """Return ``True`` unless ``HALO_SM90_ROWWISE_FP8=0`` (default ``True`` on SM90+)."""
    return env_flag(_ENV_VAR, default=True)


def sm90_rowwise_fp8_fast_accum() -> bool:
    """Return ``True`` unless ``HALO_SM90_ROWWISE_FP8_FAST_ACCUM=0`` (default ``True``)."""
    return env_flag(_FAST_ACCUM_ENV_VAR, default=True)


def sm90_rowwise_fp8_min_tokens() -> int:
    """Minimum flattened token count required to dispatch rowwise FP8 MLP (default ``8192``)."""
    return env_non_negative_int(_MIN_TOKENS_ENV_VAR, DEFAULT_MIN_TOKENS)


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

    @triton.jit
    def _fused_swiglu_quant_fp8_kernel(
        gate_ptr,
        up_ptr,
        q_ptr,
        scale_ptr,
        K,
        stride_gm,
        stride_um,
        stride_qm,
        BLOCK_K: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_g = gate_ptr + row * stride_gm
        row_u = up_ptr + row * stride_um
        row_q = q_ptr + row * stride_qm

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_K)
            mask = cols < K
            g = tl.load(row_g + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_u + cols, mask=mask, other=0.0).to(tl.float32)
            act = (g * tl.sigmoid(g)) * u
            amax = tl.max(tl.abs(act), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(act * (1.0 / scale), -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + row, scale)
        else:
            amax = 0.0
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                g = tl.load(row_g + cols, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_u + cols, mask=mask, other=0.0).to(tl.float32)
                act = (g * tl.sigmoid(g)) * u
                amax = tl.maximum(amax, tl.max(tl.abs(act), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                g = tl.load(row_g + cols, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_u + cols, mask=mask, other=0.0).to(tl.float32)
                act = (g * tl.sigmoid(g)) * u
                q = tl.clamp(act * inv_scale, -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + row, scale)

    @triton.jit
    def _colwise_fp8_quant_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        N,
        M,
        stride_xn,
        stride_qm,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """Zero-copy tiled transpose + rowwise FP8 quantize: ``x[N, M] -> (q[M, N], scale[M, 1])``."""
        m_offs = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = m_offs < M

        if SINGLE_PASS:
            n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N
            mask = n_mask[:, None] & m_mask[None, :]
            tile = tl.load(x_ptr + n_offs[:, None] * stride_xn + m_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(tile), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(tile * (1.0 / scale)[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            q_mask = m_mask[:, None] & n_mask[None, :]
            tl.store(q_ptr + m_offs[:, None] * stride_qm + n_offs[None, :], tl.trans(q), mask=q_mask)
            tl.store(scale_ptr + m_offs, scale, mask=m_mask)
        else:
            amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n_off in range(0, N, BLOCK_N):
                n_offs = (n_off + tl.arange(0, BLOCK_N)).to(tl.int64)
                n_mask = n_offs < N
                mask = n_mask[:, None] & m_mask[None, :]
                tile = tl.load(x_ptr + n_offs[:, None] * stride_xn + m_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                amax = tl.maximum(amax, tl.max(tl.abs(tile), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            tl.store(scale_ptr + m_offs, scale, mask=m_mask)
            for n_off in range(0, N, BLOCK_N):
                n_offs = (n_off + tl.arange(0, BLOCK_N)).to(tl.int64)
                n_mask = n_offs < N
                mask = n_mask[:, None] & m_mask[None, :]
                tile = tl.load(x_ptr + n_offs[:, None] * stride_xn + m_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                q = tl.clamp(tile * inv_scale[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                q_mask = m_mask[:, None] & n_mask[None, :]
                tl.store(q_ptr + m_offs[:, None] * stride_qm + n_offs[None, :], tl.trans(q), mask=q_mask)

    @triton.jit
    def _fused_swiglu_colwise_quant_fp8_kernel(
        gate_ptr,
        up_ptr,
        q_ptr,
        scale_ptr,
        N,
        M,
        stride_gn,
        stride_un,
        stride_qm,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """Fused backward SwiGLU recompute + zero-copy transpose + FP8 quant: ``(gate, up)[N, M] -> (act_t[M, N], scale[M, 1])``."""
        m_offs = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = m_offs < M

        if SINGLE_PASS:
            n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N
            mask = n_mask[:, None] & m_mask[None, :]
            g = tl.load(gate_ptr + n_offs[:, None] * stride_gn + m_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + n_offs[:, None] * stride_un + m_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            act = (g * tl.sigmoid(g)) * u
            amax = tl.max(tl.abs(act), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(act * (1.0 / scale)[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            q_mask = m_mask[:, None] & n_mask[None, :]
            tl.store(q_ptr + m_offs[:, None] * stride_qm + n_offs[None, :], tl.trans(q), mask=q_mask)
            tl.store(scale_ptr + m_offs, scale, mask=m_mask)
        else:
            amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n_off in range(0, N, BLOCK_N):
                n_offs = (n_off + tl.arange(0, BLOCK_N)).to(tl.int64)
                n_mask = n_offs < N
                mask = n_mask[:, None] & m_mask[None, :]
                g = tl.load(gate_ptr + n_offs[:, None] * stride_gn + m_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                u = tl.load(up_ptr + n_offs[:, None] * stride_un + m_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                act = (g * tl.sigmoid(g)) * u
                amax = tl.maximum(amax, tl.max(tl.abs(act), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            tl.store(scale_ptr + m_offs, scale, mask=m_mask)
            for n_off in range(0, N, BLOCK_N):
                n_offs = (n_off + tl.arange(0, BLOCK_N)).to(tl.int64)
                n_mask = n_offs < N
                mask = n_mask[:, None] & m_mask[None, :]
                g = tl.load(gate_ptr + n_offs[:, None] * stride_gn + m_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                u = tl.load(up_ptr + n_offs[:, None] * stride_un + m_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                act = (g * tl.sigmoid(g)) * u
                q = tl.clamp(act * inv_scale[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                q_mask = m_mask[:, None] & n_mask[None, :]
                tl.store(q_ptr + m_offs[:, None] * stride_qm + n_offs[None, :], tl.trans(q), mask=q_mask)

    @triton.jit
    def _fused_swiglu_bwd_kernel(
        gate_ptr,
        up_ptr,
        da_ptr,
        dg_ptr,
        du_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused 128-bit vectorized SwiGLU backward: ``(gate, up, d_act) -> (d_gate, d_up)`` with zero FP32 HBM intermediates."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(da_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        dg = da * u * (sig * (1.0 + g * (1.0 - sig)))
        du = da * silu_g
        tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)
        tl.store(du_ptr + offs, du.to(du_ptr.dtype.element_ty), mask=mask)


def _quantize_rowwise_fp8_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for rowwise ``bf16/fp32 -> (float8_e4m3fn, fp32 [M, 1])`` quantization."""
    x_f32 = x_2d.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
    q = (x_f32 / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _launch_rowwise_fp8_quant(
    x_contig: torch.Tensor, scratch: _Fp8ScratchSlot | None
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x_contig.shape
    q, scale = _fp8_quant_buffers(rows, cols, x_contig.device, scratch)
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


def _launch_colwise_fp8_quant(
    x_contig: torch.Tensor, scratch: _Fp8ScratchSlot | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize columns of contiguous ``x_contig[N, M]`` into row-major ``(q[M, N], scale[M, 1])``."""
    n_rows, m_cols = x_contig.shape
    q, scale = _fp8_quant_buffers(m_cols, n_rows, x_contig.device, scratch)
    block_m = 32 if m_cols <= 4096 else 64
    block_n = 128
    num_warps = 4 if block_m == 32 else 8
    grid = (triton.cdiv(m_cols, block_m),)
    _colwise_fp8_quant_kernel[grid](
        x_contig,
        q,
        scale,
        n_rows,
        m_cols,
        x_contig.stride(0),
        q.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SINGLE_PASS=(n_rows <= block_n),
        E4M3_MAX=_E4M3_MAX,
        SCALE_MIN=_SCALE_MIN,
        num_warps=num_warps,
    )
    return q, scale


def quantize_rowwise_fp8(
    x_2d: torch.Tensor, *, _scratch: _Fp8ScratchSlot | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor ``[M, K]`` rowwise into ``(q_fp8 [M, K], scale_fp32 [M, 1])``.

    When ``x_2d`` is a transposed view of a contiguous ``[K, M]`` CUDA tensor (``x_2d.t().is_contiguous()``),
    runs the zero-copy tiled Triton colwise-to-rowwise kernel directly without a ``.contiguous()`` copy.
    """
    if triton is not None and x_2d.is_cuda and x_2d.numel() > 0:
        if x_2d.is_contiguous():
            return _launch_rowwise_fp8_quant(x_2d, _scratch)
        x_t = x_2d.t()
        if x_t.is_contiguous():
            return _launch_colwise_fp8_quant(x_t, _scratch)
        return _launch_rowwise_fp8_quant(x_2d.contiguous(), _scratch)
    return _quantize_rowwise_fp8_eager(x_2d.contiguous())


def fused_swiglu_quantize_rowwise_fp8(
    gate: torch.Tensor, up: torch.Tensor, *, _scratch: _Fp8ScratchSlot | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``silu(gate) * up`` + rowwise FP8 quantize without materializing a BF16 ``act`` buffer."""
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    if triton is not None and gate_c.is_cuda and gate_c.numel() > 0:
        rows, cols = gate_c.shape
        q, scale = _fp8_quant_buffers(rows, cols, gate_c.device, _scratch)
        block_k = min(4096, max(128, int(triton.next_power_of_2(cols))))
        num_warps = 8 if block_k >= 2048 else 4
        _fused_swiglu_quant_fp8_kernel[(rows,)](
            gate_c,
            up_c,
            q,
            scale,
            cols,
            gate_c.stride(0),
            up_c.stride(0),
            q.stride(0),
            BLOCK_K=block_k,
            SINGLE_PASS=(cols <= block_k),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        return q, scale
    act = F.silu(gate_c.float()) * up_c.float()
    return _quantize_rowwise_fp8_eager(act)


def fused_swiglu_colwise_quantize_fp8(
    gate: torch.Tensor, up: torch.Tensor, *, _scratch: _Fp8ScratchSlot | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``(silu(gate) * up)^T`` + rowwise FP8 quantize for ``dW_down`` without BF16 ``act`` or transpose copies."""
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    if triton is not None and gate_c.is_cuda and gate_c.numel() > 0:
        n_rows, m_cols = gate_c.shape
        q, scale = _fp8_quant_buffers(m_cols, n_rows, gate_c.device, _scratch)
        block_m = 32 if m_cols <= 4096 else 64
        block_n = 128
        num_warps = 4 if block_m == 32 else 8
        grid = (triton.cdiv(m_cols, block_m),)
        _fused_swiglu_colwise_quant_fp8_kernel[grid](
            gate_c,
            up_c,
            q,
            scale,
            n_rows,
            m_cols,
            gate_c.stride(0),
            up_c.stride(0),
            q.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_PASS=(n_rows <= block_n),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        return q, scale
    act = F.silu(gate_c.float()) * up_c.float()
    return _quantize_rowwise_fp8_eager(act.t().contiguous())


def _fused_swiglu_bwd(
    gate: torch.Tensor,
    up: torch.Tensor,
    d_act: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU backward ``(gate, up, d_act) -> (d_gate, d_up)`` with zero FP32 HBM intermediates on CUDA."""
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    da_c = d_act.contiguous()
    if triton is not None and gate_c.is_cuda and gate_c.numel() > 0:
        d_gate = torch.empty(gate_c.shape, device=gate_c.device, dtype=out_dtype)
        d_up = torch.empty(up_c.shape, device=up_c.device, dtype=out_dtype)
        n_elements = gate_c.numel()
        block = 1024
        grid = (triton.cdiv(n_elements, block),)
        _fused_swiglu_bwd_kernel[grid](
            gate_c,
            up_c,
            da_c,
            d_gate,
            d_up,
            n_elements,
            BLOCK=block,
            num_warps=4,
        )
        return d_gate, d_up
    g_f32 = gate_c.float()
    u_f32 = up_c.float()
    da_f32 = da_c.float()
    sig = torch.sigmoid(g_f32)
    silu_g = g_f32 * sig
    d_gate = (da_f32 * u_f32 * (sig * (1.0 + g_f32 * (1.0 - sig)))).to(out_dtype)
    d_up = (da_f32 * silu_g).to(out_dtype)
    return d_gate, d_up


def _scaled_mm_rowwise(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_row: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Compute ``(a_fp8 * scale_a) @ (b_fp8_row * scale_b)^T`` via SM90 ``torch._scaled_mm`` (CPU fallback)."""
    if a_fp8.is_cuda:
        return torch._scaled_mm(
            a_fp8,
            b_fp8_row.t(),
            scale_a=scale_a,
            scale_b=scale_b.t(),
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
    a_deq = a_fp8.float() * scale_a
    b_deq = b_fp8_row.float() * scale_b
    return (a_deq @ b_deq.t()).to(out_dtype)


class _Sm90RowwiseFp8SwiGLUMLP(torch.autograd.Function):
    """Rowwise FP8 dense SwiGLU MLP with fused SwiGLU+FP8 quant, zero-copy transpose quant, and no saved ``postact``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        bwd_mode: str,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out_dtype = x.dtype

        lhs, rhs = _fp8_scratch_slots(x_2d)
        x_fp8, sx = quantize_rowwise_fp8(x_2d, _scratch=lhs)
        wg_fp8, swg = quantize_rowwise_fp8(w_gate, _scratch=rhs)
        gate = _scaled_mm_rowwise(x_fp8, sx, wg_fp8, swg, out_dtype=out_dtype, use_fast_accum=use_fast_accum)
        wu_fp8, swu = quantize_rowwise_fp8(w_up, _scratch=rhs)
        up = _scaled_mm_rowwise(x_fp8, sx, wu_fp8, swu, out_dtype=out_dtype, use_fast_accum=use_fast_accum)

        act_fp8, sact = fused_swiglu_quantize_rowwise_fp8(gate, up, _scratch=lhs)
        wd_fp8, swd = quantize_rowwise_fp8(w_down, _scratch=rhs)
        out = _scaled_mm_rowwise(act_fp8, sact, wd_fp8, swd, out_dtype=out_dtype, use_fast_accum=use_fast_accum)

        ctx.save_for_backward(x_2d, gate, up, w_gate, w_up, w_down)
        ctx.orig_shape = orig_shape
        ctx.bwd_mode = bwd_mode
        ctx.use_fast_accum = use_fast_accum
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_2d, gate, up, w_gate, w_up, w_down = ctx.saved_tensors
        bwd_mode: str = ctx.bwd_mode
        use_fast_accum: bool = ctx.use_fast_accum
        needs_x, needs_wg, needs_wu, needs_wd = ctx.needs_input_grad[:4]
        dy = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        dtype = dy.dtype
        use_fp8_dgrad = bwd_mode in ("fp8", "dgrad")
        use_fp8_wgrad = bwd_mode == "fp8"
        lhs, rhs = _fp8_scratch_slots(dy) if use_fp8_dgrad else (None, None)

        dx = dw_gate = dw_up = dw_down = None

        if needs_wd:
            if use_fp8_wgrad:
                dyt_fp8, sdyt = quantize_rowwise_fp8(dy.t(), _scratch=rhs)
                actt_fp8, sactt = fused_swiglu_colwise_quantize_fp8(gate, up, _scratch=lhs)
                dw_down = _scaled_mm_rowwise(
                    dyt_fp8, sdyt, actt_fp8, sactt, out_dtype=w_down.dtype, use_fast_accum=use_fast_accum
                )
            else:
                act = _SILU_COMBINE(gate, up) if gate.is_cuda else (F.silu(gate.float()) * up.float()).to(dtype)
                dw_down = (dy.t() @ act).to(w_down.dtype)

        if needs_x or needs_wg or needs_wu:
            if use_fp8_dgrad:
                dy_fp8, sdy = quantize_rowwise_fp8(dy, _scratch=lhs)
                wdt_fp8, swdt = quantize_rowwise_fp8(w_down.t(), _scratch=rhs)
                d_act = _scaled_mm_rowwise(dy_fp8, sdy, wdt_fp8, swdt, out_dtype=dtype, use_fast_accum=use_fast_accum)
            else:
                d_act = dy @ w_down

            d_gate, d_up = _fused_swiglu_bwd(gate, up, d_act, out_dtype=dtype)

            if needs_x:
                if use_fp8_dgrad:
                    dg_fp8, sdg = quantize_rowwise_fp8(d_gate, _scratch=lhs)
                    wgt_fp8, swgt = quantize_rowwise_fp8(w_gate.t(), _scratch=rhs)
                    dx_gate = _scaled_mm_rowwise(
                        dg_fp8, sdg, wgt_fp8, swgt, out_dtype=x_2d.dtype, use_fast_accum=use_fast_accum
                    )
                    du_fp8, sdu = quantize_rowwise_fp8(d_up, _scratch=lhs)
                    wut_fp8, swut = quantize_rowwise_fp8(w_up.t(), _scratch=rhs)
                    dx_2d = dx_gate + _scaled_mm_rowwise(
                        du_fp8, sdu, wut_fp8, swut, out_dtype=x_2d.dtype, use_fast_accum=use_fast_accum
                    )
                else:
                    dx_2d = (d_gate @ w_gate + d_up @ w_up).to(x_2d.dtype)
                dx = dx_2d.reshape(ctx.orig_shape)

            if needs_wg or needs_wu:
                if use_fp8_wgrad:
                    xt_fp8, sxt = quantize_rowwise_fp8(x_2d.t(), _scratch=rhs)
                    if needs_wg:
                        dgt_fp8, sdgt = quantize_rowwise_fp8(d_gate.t(), _scratch=lhs)
                        dw_gate = _scaled_mm_rowwise(
                            dgt_fp8, sdgt, xt_fp8, sxt, out_dtype=w_gate.dtype, use_fast_accum=use_fast_accum
                        )
                    if needs_wu:
                        dut_fp8, sdut = quantize_rowwise_fp8(d_up.t(), _scratch=lhs)
                        dw_up = _scaled_mm_rowwise(
                            dut_fp8, sdut, xt_fp8, sxt, out_dtype=w_up.dtype, use_fast_accum=use_fast_accum
                        )
                else:
                    if needs_wg:
                        dw_gate = (d_gate.t() @ x_2d).to(w_gate.dtype)
                    if needs_wu:
                        dw_up = (d_up.t() @ x_2d).to(w_up.dtype)

        return dx, dw_gate, dw_up, dw_down, None, None


def sm90_rowwise_fp8_swiglu_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    bwd_mode: str = "fp8",
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Direct entrypoint for rowwise FP8 dense SwiGLU MLP (uses SM90 ``_scaled_mm`` on CUDA, eager sim on CPU)."""
    mode = bwd_mode if bwd_mode in _VALID_BWD_MODES else "fp8"
    fast_accum = sm90_rowwise_fp8_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    return _Sm90RowwiseFp8SwiGLUMLP.apply(x, w_gate, w_up, w_down, mode, fast_accum)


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
    layer, the device is SM90+ with BF16 inputs, flattened token count meets
    ``HALO_SM90_ROWWISE_FP8_MIN_TOKENS`` (default ``8192``), all three projections are plain
    bias-free ``nn.Linear`` modules, and ``M, H, I`` are multiples of 16.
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

    hidden = x.shape[-1]
    tokens = x.numel() // hidden
    if tokens < sm90_rowwise_fp8_min_tokens():
        return None

    for proj in (gate_proj, up_proj, down_proj):
        if not _is_plain_linear_no_bias(proj, device=x.device, dtype=x.dtype):
            return None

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
        sm90_rowwise_fp8_fast_accum(),
    )


__all__ = [
    "DEFAULT_KEEP_FIRST_LAYERS",
    "DEFAULT_KEEP_LAST_LAYERS",
    "DEFAULT_MIN_TOKENS",
    "fused_swiglu_colwise_quantize_fp8",
    "fused_swiglu_quantize_rowwise_fp8",
    "is_eligible_mlp_layer",
    "quantize_rowwise_fp8",
    "sm90_rowwise_fp8_backward_mode",
    "sm90_rowwise_fp8_enabled",
    "sm90_rowwise_fp8_fast_accum",
    "sm90_rowwise_fp8_min_tokens",
    "sm90_rowwise_fp8_swiglu_mlp",
    "supports_sm90_rowwise_fp8",
    "try_sm90_rowwise_fp8_swiglu_mlp",
]
