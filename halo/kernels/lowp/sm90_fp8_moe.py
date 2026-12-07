"""Hopper rowwise FP8 grouped GEMMs for Gemma 4 experts."""

from __future__ import annotations

import itertools
import logging

import torch

from halo.env import env_flag
from halo.kernels.lowp.sm90_fp8 import fused_geglu_tanh_quantize_rowwise_fp8, quantize_rowwise_fp8

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

_INTERMEDIATE_SIZE = 704
_MIN_ROWS = 8192
_MIN_EXPERT_ROWS = 128
_ALIGNMENT = 16
_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12

_warmup_results: dict[tuple[torch.device, int, int], bool] = {}


def gemma4_fp8_projection_window(layer_idx: int | None, num_layers: int | None) -> tuple[bool, bool]:
    """Return FC1 and FC2 eligibility from the zero-based decoder layer index."""
    if not isinstance(layer_idx, int) or not isinstance(num_layers, int):
        return False, False
    return 2 <= layer_idx < num_layers - 2, 6 <= layer_idx < num_layers - 6


def meets_sm90_fp8_occupancy(recv_counts: tuple[int, ...] | None) -> bool:
    """Use exact host counts; do not synchronize to inspect device-only routing."""
    return bool(
        recv_counts and sum(recv_counts) >= _MIN_ROWS and all(count >= _MIN_EXPERT_ROWS for count in recv_counts)
    )


def _supports_geometry(device: torch.device, dtype: torch.dtype, hidden: int, intermediate: int) -> bool:
    return (
        env_flag("HALO_SM90_FP8_MOE", default=False)
        and triton is not None
        and dtype == torch.bfloat16
        and intermediate == _INTERMEDIATE_SIZE
        and hidden > 0
        and hidden % _ALIGNMENT == 0
        and device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (9, 0)
        and hasattr(torch, "_scaled_grouped_mm")
    )


def resolve_gemma4_fp8_projections(
    x: torch.Tensor,
    intermediate: int,
    recv_counts: tuple[int, ...] | None,
    layer_window: tuple[bool, bool],
) -> tuple[bool, bool]:
    """Select warmed FP8 projections without a device read or an on-demand probe."""
    if (
        layer_window[0]
        and x.dtype == torch.bfloat16
        and meets_sm90_fp8_occupancy(recv_counts)
        and _warmup_results.get((x.device, x.shape[-1], intermediate), False)
    ):
        return layer_window
    return False, False


if triton is not None:

    @triton.jit
    def _fused_gather_rowwise_fp8_quant_kernel(
        x_ptr,
        a_idx_ptr,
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
        """Fused optional gather + rowwise FP8 quantize: ``x[a_idx[row], :K] -> (q[row, :K], scale[row])``."""
        row = tl.program_id(0).to(tl.int64)
        src_row = tl.load(a_idx_ptr + row).to(tl.int64)
        row_x = x_ptr + src_row * stride_xm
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
    def _batched_colwise_fp8_quant_kernel(
        w_ptr,
        q_ptr,
        scale_ptr,
        K,
        N,
        stride_we,
        stride_wk,
        stride_qe,
        stride_qn,
        stride_se,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """Zero-copy 3D tiled transpose + rowwise FP8 quantize: ``w[E, K, N] -> (q[E, N, K], scale[E, N])``."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N

        w_e = w_ptr + pid_e * stride_we
        q_e = q_ptr + pid_e * stride_qe
        s_e = scale_ptr + pid_e * stride_se

        if SINGLE_PASS:
            k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < K
            mask = k_mask[:, None] & n_mask[None, :]
            tile = tl.load(w_e + k_offs[:, None] * stride_wk + n_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(tile), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(tile * (1.0 / scale)[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            q_mask = n_mask[:, None] & k_mask[None, :]
            tl.store(q_e + n_offs[:, None] * stride_qn + k_offs[None, :], tl.trans(q), mask=q_mask)
            tl.store(s_e + n_offs, scale, mask=n_mask)
        else:
            amax = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k_off in range(0, K, BLOCK_K):
                k_offs = (k_off + tl.arange(0, BLOCK_K)).to(tl.int64)
                k_mask = k_offs < K
                mask = k_mask[:, None] & n_mask[None, :]
                tile = tl.load(w_e + k_offs[:, None] * stride_wk + n_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                amax = tl.maximum(amax, tl.max(tl.abs(tile), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            tl.store(s_e + n_offs, scale, mask=n_mask)
            for k_off in range(0, K, BLOCK_K):
                k_offs = (k_off + tl.arange(0, BLOCK_K)).to(tl.int64)
                k_mask = k_offs < K
                mask = k_mask[:, None] & n_mask[None, :]
                tile = tl.load(w_e + k_offs[:, None] * stride_wk + n_offs[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                q = tl.clamp(tile * inv_scale[None, :], -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                q_mask = n_mask[:, None] & k_mask[None, :]
                tl.store(q_e + n_offs[:, None] * stride_qn + k_offs[None, :], tl.trans(q), mask=q_mask)


def _quantize_gather(x: torch.Tensor, indices: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if indices is None or not x.is_cuda:
        rows = x if indices is None else x.index_select(0, indices.long())
        q, scale = quantize_rowwise_fp8(rows)
        return q, scale.flatten()

    x = x if x.stride(-1) == 1 else x.contiguous()
    rows, cols = indices.numel(), x.shape[1]
    q = torch.empty((rows, cols), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    block_k = min(4096, max(128, triton.next_power_of_2(cols)))
    _fused_gather_rowwise_fp8_quant_kernel[(rows,)](
        x,
        indices.contiguous(),
        q,
        scale,
        cols,
        x.stride(0),
        q.stride(0),
        BLOCK_K=block_k,
        SINGLE_PASS=cols <= block_k,
        E4M3_MAX=_E4M3_MAX,
        SCALE_MIN=_SCALE_MIN,
        num_warps=8 if block_k >= 2048 else 4,
    )
    return q, scale


def _quantize_weight(w: torch.Tensor, *, transpose: bool) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.contiguous()
    experts, k, n = w.shape
    if transpose or not w.is_cuda:
        rows = w if transpose else w.transpose(1, 2)
        cols = rows.shape[-1]
        q, scale = quantize_rowwise_fp8(rows.reshape(-1, cols))
        return q.reshape(experts, -1, cols).transpose(1, 2), scale.reshape(experts, -1)

    q = torch.empty((experts, n, k), device=w.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((experts, n), device=w.device, dtype=torch.float32)
    block_n = 32
    block_k = 128
    _batched_colwise_fp8_quant_kernel[(triton.cdiv(n, block_n), experts)](
        w,
        q,
        scale,
        k,
        n,
        w.stride(0),
        w.stride(1),
        q.stride(0),
        q.stride(1),
        scale.stride(0),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SINGLE_PASS=k <= block_k,
        E4M3_MAX=_E4M3_MAX,
        SCALE_MIN=_SCALE_MIN,
        num_warps=4,
    )
    return q.transpose(1, 2), scale


def sm90_fp8_grouped_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    transpose: bool = False,
    geglu: bool = False,
) -> torch.Tensor:
    """Run a BF16-output grouped GEMM, optionally gathering, transposing RHS, or fusing GeGLU quantization."""
    if geglu:
        q, sx = fused_geglu_tanh_quantize_rowwise_fp8(*x.chunk(2, dim=-1))
    else:
        q, sx = _quantize_gather(x, indices)
    qw, sw = _quantize_weight(w, transpose=transpose)
    if x.is_cuda:
        return torch._scaled_grouped_mm(
            q, qw, sx.flatten(), sw, offs=offs, out_dtype=torch.bfloat16, use_fast_accum=True
        )

    dequant_x = q.float() * sx.reshape(-1, 1)
    dequant_w = qw.float() * sw.unsqueeze(1)
    ends = offs.tolist()
    return torch.cat(
        [dequant_x[start:end] @ dequant_w[e] for e, (start, end) in enumerate(itertools.pairwise((0, *ends)))]
    ).to(torch.bfloat16)


def warm_gemma4_fp8_grouped_mm(
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    intermediate: int,
) -> bool:
    """Warm and verify Hopper's three tile regimes at the actual projection widths."""
    key = (device, hidden, intermediate)
    if key in _warmup_results:
        return _warmup_results[key]
    if not _supports_geometry(device, dtype, hidden, intermediate):
        return False

    gen = torch.Generator(device=device).manual_seed(37)
    try:
        w1 = torch.randn((2, hidden, 2 * intermediate), device=device, dtype=dtype, generator=gen)
        w2 = torch.randn((2, intermediate, hidden), device=device, dtype=dtype, generator=gen)
        for mean in (128, 129, 2048):
            # Odd expert boundaries exercise the row-scale addressing without padding.
            split = mean - 1
            rows = 2 * mean
            offs = torch.tensor((split, rows), dtype=torch.int32, device=device)
            indices = torch.arange(rows, device=device, dtype=torch.int32)
            x = torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen)
            gu = sm90_fp8_grouped_mm(x, w1, offs, indices=indices)
            y = sm90_fp8_grouped_mm(gu, w2, offs, geglu=True)
            da = sm90_fp8_grouped_mm(x, w2, offs, indices=indices, transpose=True)
            dx = sm90_fp8_grouped_mm(gu, w1, offs, transpose=True)
            # This checks the operator contract, not end-to-end training parity.
            ref = x[:split].float() @ w1[0].float()
            error = (gu[:split].float() - ref).norm() / ref.norm()
            if not bool((error <= 0.06).item()) or not bool(
                torch.isfinite(y).all() & torch.isfinite(da).all() & torch.isfinite(dx).all()
            ):
                raise RuntimeError("FP8 grouped GEMM failed its startup check")
    except RuntimeError as exc:
        logger.warning("Gemma 4 FP8 MoE is unavailable; using BF16: %s", exc)
        _warmup_results[key] = False
    else:
        _warmup_results[key] = True
    return _warmup_results[key]
