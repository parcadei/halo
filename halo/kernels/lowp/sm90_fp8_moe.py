"""Rowwise FP8 grouped GEMMs for gateless Nemotron experts."""

from __future__ import annotations

import itertools
import logging

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_int
from halo.kernels.fused_relu2 import fused_relu2_eager

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

_FP8_MAX = 448.0
_SCALE_FLOOR = 1e-12
_MIN_ROUTED_ROWS = 8192
_MIN_EXPERT_ROWS = 128
_MAX_RELATIVE_ERROR = 0.08
_NO_FP8 = (False, False)

_probe_results: dict[tuple[torch.device, int, int], bool] = {}


def sm90_fp8_moe_enabled() -> bool:
    return env_flag("HALO_SM90_FP8_MOE", default=True)


def fp8_projection_window(moe_idx: int, num_moe_layers: int) -> tuple[bool, bool]:
    """Select the interior projections by MoE ordinal, not decoder index."""
    fc1_edge = max(0, env_int("HALO_SM90_FP8_MOE_FC1_EDGE_LAYERS", 2))
    fc2_edge = max(0, env_int("HALO_SM90_FP8_MOE_FC2_EDGE_LAYERS", 5))
    return fc1_edge <= moe_idx < num_moe_layers - fc1_edge, fc2_edge <= moe_idx < num_moe_layers - fc2_edge


def meets_fp8_occupancy(counts: tuple[int, ...] | None) -> bool:
    return bool(counts and sum(counts) >= _MIN_ROUTED_ROWS and min(counts) >= _MIN_EXPERT_ROWS)


def resolve_fp8_projections(
    x: torch.Tensor, intermediate: int, counts: tuple[int, ...] | None, window: tuple[bool, bool]
) -> tuple[bool, bool]:
    """Select warmed projections using counts already on the host."""
    if (
        any(window)
        and sm90_fp8_moe_enabled()
        and x.dtype == torch.bfloat16
        and meets_fp8_occupancy(counts)
        and _probe_results.get((x.device, x.shape[-1], intermediate), False)
    ):
        return window
    return _NO_FP8


if triton is not None:

    @triton.jit(do_not_specialize=["rows"])
    def _quantize_rows_kernel(
        X,
        Q,
        Scale,
        rows,
        COLS: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_M: tl.constexpr,
        STRIDE_K: tl.constexpr,
        RELU2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SCALE_FLOOR: tl.constexpr,
    ):
        expert = tl.program_id(1).to(tl.int64)
        row = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        col = tl.arange(0, BLOCK_K)
        mask = (row[:, None] < rows) & (col[None, :] < COLS)
        x = tl.load(X + expert * STRIDE_E + row[:, None] * STRIDE_M + col[None, :] * STRIDE_K, mask, 0)
        if RELU2:
            r = tl.where(x <= 0, 0.0, x.to(tl.float32))
            x = (r * r).to(X.dtype.element_ty)
        x = x.to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.where(amax == 0, 1.0, tl.maximum(tl.math.div_rn(amax, FP8_MAX), SCALE_FLOOR))
        scaled = x * tl.math.div_rn(1.0, scale)[:, None]
        q = tl.clamp(scaled, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
        out_row = expert * rows + row
        tl.store(Q + out_row[:, None] * COLS + col[None, :], q, mask)
        tl.store(Scale + out_row, scale, row < rows)


def quantize_fp8_rows(x: torch.Tensor, *, relu2: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last axis with one FP32 dequantization scale per row."""
    if not x.is_cuda:
        values = (fused_relu2_eager(x) if relu2 else x).float()
        amax = values.abs().amax(dim=-1)
        scale = torch.where(amax == 0, 1.0, (amax / _FP8_MAX).clamp_min(_SCALE_FLOOR))
        quantized = (values * scale.reciprocal().unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        return quantized, scale

    rows, cols = x.shape[-2:]
    q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
    if rows:
        transposed = x.stride(-1) != 1
        block_m = 8 if transposed else 1
        block_k = triton.next_power_of_2(cols)
        _quantize_rows_kernel[(triton.cdiv(rows, block_m), x.shape[0] if x.ndim == 3 else 1)](
            x,
            q,
            scale,
            rows,
            cols,
            x.stride(0) if x.ndim == 3 else 0,
            x.stride(-2),
            x.stride(-1),
            relu2,
            block_m,
            block_k,
            _FP8_MAX,
            _SCALE_FLOOR,
            num_warps=8 if transposed else 4,
        )
    return q, scale


def sm90_fp8_grouped_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, *, relu2: bool = False) -> torch.Tensor:
    """Multiply grouped rows by [expert, in, out] weights and return BF16."""
    qx, sx = quantize_fp8_rows(x.contiguous(), relu2=relu2)
    qw, sw = quantize_fp8_rows(w.transpose(-2, -1))
    if x.is_cuda:
        return torch._scaled_grouped_mm(
            qx, qw.transpose(-2, -1), sx, sw, offs=offs, out_dtype=torch.bfloat16, use_fast_accum=True
        )

    rows = qx.float() * sx.unsqueeze(-1)
    weights = qw.float() * sw.unsqueeze(-1)
    return torch.cat(
        [rows[start:end] @ weights[e].T for e, (start, end) in enumerate(itertools.pairwise((0, *offs.tolist())))]
    ).to(torch.bfloat16)


@torch.no_grad()
def warm_sm90_fp8_moe(device: torch.device, dtype: torch.dtype, hidden: int, intermediate: int) -> bool:
    """Warm and check all four projection layouts outside capture, once per CUDA geometry."""
    if (
        not sm90_fp8_moe_enabled()
        or dtype != torch.bfloat16
        or device.type != "cuda"
        or triton is None
        or not hasattr(torch, "_scaled_grouped_mm")
        or min(hidden, intermediate) <= 0
        or hidden % 16 != 0
        or intermediate % 16 != 0
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_device_capability(device) < (9, 0)
    ):
        return False
    key = (device, hidden, intermediate)
    if key in _probe_results:
        return _probe_results[key]

    gen = torch.Generator(device=device).manual_seed(37)
    try:
        for width, out_width, relu2 in ((hidden, intermediate, False), (intermediate, hidden, True)):
            w = torch.randn((2, width, out_width), device=device, dtype=dtype, generator=gen)
            for rhs, square in ((w, relu2), (w.transpose(-2, -1), False)):
                # PyTorch's grouped kernel chooses tiles at 128 and 2,048 rows per expert.
                for rows in (256, 258, 4096):
                    offsets = torch.tensor((rows // 2 - 1, rows), device=device, dtype=torch.int32)
                    x = torch.randn((rows, rhs.shape[1]), device=device, dtype=dtype, generator=gen)
                    actual = sm90_fp8_grouped_mm(x, rhs, offsets, relu2=square)
                    ref = F.grouped_mm(fused_relu2_eager(x) if square else x, rhs, offs=offsets).float()
                    relative_error = (actual.float() - ref).norm() / ref.norm()
                    if not bool(relative_error <= _MAX_RELATIVE_ERROR):
                        raise RuntimeError(f"relative FP8 error {relative_error.item():.3g}")
    except (RuntimeError, TypeError, ValueError, triton.CompilationError) as exc:
        logger.warning("Nemotron FP8 MoE startup check failed on %s; using BF16: %s", device, exc)
        _probe_results[key] = False
    else:
        _probe_results[key] = True
    return _probe_results[key]
