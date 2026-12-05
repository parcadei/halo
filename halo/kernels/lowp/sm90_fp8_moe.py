"""Hopper SM90 fast-accum rowwise FP8 (``torch.float8_e4m3fn``) grouped MoE GEMMs.

Uses PyTorch's native SM90 ``torch._scaled_grouped_mm(..., out_dtype=torch.bfloat16, use_fast_accum=True)``
with FP32 rowwise/columnwise scales for interior MoE expert projections (``fc1``, ``fc2``, and backward
``dx2`` / ``dx1``). Weight gradients (``dw1``, ``dw2``) remain in BF16 so they stay overlapped with async
DeepEP communication and preserve exact FP32/BF16 master-weight gradient accumulation.

Design invariants:
  * Opt-in via ``HALO_SM90_FP8_MOE=1`` (default ``False`` until live H200 speed + ``loss_band``/``loss_mean``
    parity are confirmed).
  * ``use_fast_accum=True`` default (opt-out via ``HALO_SM90_FP8_MOE_FAST_ACCUM=0``) to unlock Hopper's full
    FP8 WGMMA Tensor Core throughput.
  * Wave-occupancy gate: requires ``total_m >= HALO_SM90_FP8_MOE_MIN_TOKENS`` (default ``8192``) AND
    ``total_m >= num_experts * HALO_SM90_FP8_MOE_MIN_ROWS_PER_EXPERT`` (default ``128`` rows/expert) so
    small-M regimes stay on QuACK BF16 small-M tiles without wave underfill.
  * Strict interior-layer protection: applies ONLY to interior MoE layers
    ``layer_idx in [keep_first_layers, num_layers - keep_last_layers - 1]`` (default ``[2, N-3]``).
    Layers ``0, 1, N-2, N-1``, Routers, Attention (``q/k/v/o_proj``), Norms, Embeddings, and LM Head always
    stay in exact BF16/FP32.
  * Zero extra BF16 materialization and zero transpose HBM copies:
      - Fused gather + rowwise FP8 quantize (``fused_gather_quantize_rowwise_fp8``) reads ``recv_x[a_idx]``
        directly into ``(q_fp8, scale_1d)`` in one pass.
      - Fused GPT-OSS clamped-SwiGLU + bias + rowwise FP8 quantize
        (``fused_gptoss_glu_bias_quantize_rowwise_fp8``) writes ``(act_fp8, act_scale)`` directly from
        ``gate_up`` without materializing a ``[M, I]`` BF16 intermediate.
      - Zero-copy 3D tiled transpose-quantize (``quantize_experts_colwise_fp8``) + per-step
        :class:`WeightVersionCache` amortize expert weight quantization once per optimizer step.
  * One-time CUDA SM90 distinct-buffer + empty-expert + odd-M parity probe fails closed to BF16 if the
    runtime PyTorch/driver build does not support ``torch._scaled_grouped_mm`` accurately.
"""

from __future__ import annotations

import logging
import os
import weakref
from typing import Any

import torch

from halo.env import env_flag, env_non_negative_int

try:
    from halo.kernels.lowp.quantization import WeightVersionCache
except ImportError:  # pragma: no cover - CPU-only hosts without Triton

    class WeightVersionCache:  # type: ignore[no-redef]
        """Minimal weakref-evicting version cache fallback for CPU-only hosts without Triton."""

        def __init__(self) -> None:
            self._entries: dict[int, tuple[weakref.ref, tuple, object]] = {}

        def get(self, weight: torch.Tensor, fingerprint: tuple) -> object | None:
            entry = self._entries.get(id(weight))
            if entry is None:
                return None
            ref, cached_fingerprint, value = entry
            if ref() is not weight or cached_fingerprint != fingerprint:
                return None
            return value

        def put(self, weight: torch.Tensor, fingerprint: tuple, value: object) -> None:
            wid = id(weight)
            entries = self._entries
            ref = weakref.ref(weight, lambda _ref, wid=wid: entries.pop(wid, None))
            entries[wid] = (ref, fingerprint, value)

        def __len__(self) -> int:
            return len(self._entries)

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

_ENV_VAR = "HALO_SM90_FP8_MOE"
_FAST_ACCUM_ENV_VAR = "HALO_SM90_FP8_MOE_FAST_ACCUM"
_BWD_ENV_VAR = "HALO_SM90_FP8_MOE_BWD"
_MIN_TOKENS_ENV_VAR = "HALO_SM90_FP8_MOE_MIN_TOKENS"
_MIN_ROWS_PER_EXPERT_ENV_VAR = "HALO_SM90_FP8_MOE_MIN_ROWS_PER_EXPERT"
_VALID_BWD_MODES = frozenset({"dgrad", "bf16"})

DEFAULT_KEEP_FIRST_LAYERS = 2
DEFAULT_KEEP_LAST_LAYERS = 2
DEFAULT_MIN_TOKENS = 8192
DEFAULT_MIN_ROWS_PER_EXPERT = 128

_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12
_ALIGN = 16

# Per-step cached quantized expert weights (plain 3D EP parameters whose ``_version`` tracks optimizer steps).
_colwise_weight_cache = WeightVersionCache()
_rowwise_weight_cache = WeightVersionCache()

# Per-(device_index, dtype, use_fast_accum) cached SM90 parity probe result.
_probe_cache: dict[tuple[int, torch.dtype, bool], bool] = {}


def sm90_fp8_moe_enabled() -> bool:
    """Return ``True`` iff ``HALO_SM90_FP8_MOE=1`` (default ``False`` until H200 screen passes)."""
    return env_flag(_ENV_VAR, default=False)


def sm90_fp8_moe_fast_accum() -> bool:
    """Return ``True`` unless ``HALO_SM90_FP8_MOE_FAST_ACCUM=0`` (default ``True``)."""
    return env_flag(_FAST_ACCUM_ENV_VAR, default=True)


def sm90_fp8_moe_backward_mode() -> str:
    """Backward precision mode: ``'dgrad'`` (dx2/dx1 FP8, dw BF16) or ``'bf16'`` (all bwd BF16)."""
    raw = os.environ.get(_BWD_ENV_VAR, "dgrad").strip().lower()
    return raw if raw in _VALID_BWD_MODES else "dgrad"


def sm90_fp8_moe_min_tokens() -> int:
    """Minimum total sorted token-expert rows required to dispatch FP8 MoE (default ``8192``)."""
    return env_non_negative_int(_MIN_TOKENS_ENV_VAR, DEFAULT_MIN_TOKENS)


def sm90_fp8_moe_min_rows_per_expert() -> int:
    """Minimum mean rows per local expert required to dispatch FP8 MoE (default ``128``)."""
    return env_non_negative_int(_MIN_ROWS_PER_EXPERT_ENV_VAR, DEFAULT_MIN_ROWS_PER_EXPERT)


def is_eligible_moe_layer(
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


def meets_wave_occupancy_gate(
    total_m: int,
    num_experts: int,
    *,
    min_tokens: int | None = None,
    min_rows_per_expert: int | None = None,
) -> bool:
    """Wave-occupancy gate preventing SM90 FP8 underfill on small-M batches."""
    if total_m <= 0 or num_experts <= 0:
        return False
    tok_floor = sm90_fp8_moe_min_tokens() if min_tokens is None else int(min_tokens)
    per_e_floor = sm90_fp8_moe_min_rows_per_expert() if min_rows_per_expert is None else int(min_rows_per_expert)
    return total_m >= tok_floor and total_m >= num_experts * per_e_floor


def supports_sm90_fp8_moe(device: torch.device, dtype: torch.dtype) -> bool:
    """Return ``True`` on SM90+ CUDA devices with BF16 inputs and native ``torch._scaled_grouped_mm``."""
    if dtype != torch.bfloat16 or device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        return False
    if not hasattr(torch, "_scaled_grouped_mm"):
        return False
    try:
        sm_major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return sm_major >= 9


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
        USE_GATHER: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """Fused optional gather + rowwise FP8 quantize: ``x[a_idx[row], :K] -> (q[row, :K], scale[row])``."""
        row = tl.program_id(0).to(tl.int64)
        src_row = tl.load(a_idx_ptr + row).to(tl.int64) if USE_GATHER else row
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
    def _fused_gptoss_glu_bias_quant_fp8_kernel(
        gu_ptr,
        bias_ptr,
        eids_ptr,
        q_ptr,
        scale_ptr,
        inter_dim,
        stride_gum,
        stride_be,
        stride_qm,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """Fused GPT-OSS clamped-SwiGLU + optional per-expert bias + rowwise FP8 quantize with zero BF16 act buffer."""
        row = tl.program_id(0).to(tl.int64)
        row_gu = gu_ptr + row * stride_gum
        row_q = q_ptr + row * stride_qm
        eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else 0
        row_b = bias_ptr + eid * stride_be

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_I)
            mask = cols < inter_dim
            if INTERLEAVED:
                g_offs = cols * 2
                u_offs = g_offs + 1
            else:
                g_offs = cols
                u_offs = cols + inter_dim
            g = tl.load(row_gu + g_offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_gu + u_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                g = g + tl.load(row_b + g_offs, mask=mask, other=0.0).to(tl.float32)
                u = u + tl.load(row_b + u_offs, mask=mask, other=0.0).to(tl.float32)
            g_c = tl.minimum(g, LIMIT)
            u_c = tl.clamp(u, -LIMIT, LIMIT)
            act = g_c * tl.sigmoid(ALPHA * g_c) * (u_c + 1.0)
            amax = tl.max(tl.abs(act), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(act * (1.0 / scale), -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + row, scale)
        else:
            amax = 0.0
            for off in range(0, inter_dim, BLOCK_I):
                cols = off + tl.arange(0, BLOCK_I)
                mask = cols < inter_dim
                if INTERLEAVED:
                    g_offs = cols * 2
                    u_offs = g_offs + 1
                else:
                    g_offs = cols
                    u_offs = cols + inter_dim
                g = tl.load(row_gu + g_offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_gu + u_offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    g = g + tl.load(row_b + g_offs, mask=mask, other=0.0).to(tl.float32)
                    u = u + tl.load(row_b + u_offs, mask=mask, other=0.0).to(tl.float32)
                g_c = tl.minimum(g, LIMIT)
                u_c = tl.clamp(u, -LIMIT, LIMIT)
                act = g_c * tl.sigmoid(ALPHA * g_c) * (u_c + 1.0)
                amax = tl.maximum(amax, tl.max(tl.abs(act), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            for off in range(0, inter_dim, BLOCK_I):
                cols = off + tl.arange(0, BLOCK_I)
                mask = cols < inter_dim
                if INTERLEAVED:
                    g_offs = cols * 2
                    u_offs = g_offs + 1
                else:
                    g_offs = cols
                    u_offs = cols + inter_dim
                g = tl.load(row_gu + g_offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_gu + u_offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    g = g + tl.load(row_b + g_offs, mask=mask, other=0.0).to(tl.float32)
                    u = u + tl.load(row_b + u_offs, mask=mask, other=0.0).to(tl.float32)
                g_c = tl.minimum(g, LIMIT)
                u_c = tl.clamp(u, -LIMIT, LIMIT)
                act = g_c * tl.sigmoid(ALPHA * g_c) * (u_c + 1.0)
                q = tl.clamp(act * inv_scale, -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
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

    @triton.jit
    def _batched_rowwise_fp8_quant_kernel(
        w_ptr,
        q_ptr,
        scale_ptr,
        N,
        K,
        stride_we,
        stride_wn,
        stride_qe,
        stride_qn,
        stride_se,
        BLOCK_K: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        E4M3_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        """3D rowwise FP8 quantize: ``w[E, N, K] -> (q[E, N, K], scale[E, N])``."""
        pid = tl.program_id(0).to(tl.int64)
        e = pid // N
        n = pid % N
        row_w = w_ptr + e * stride_we + n * stride_wn
        row_q = q_ptr + e * stride_qe + n * stride_qn

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(row_w + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=0)
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            q = tl.clamp(x * (1.0 / scale), -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
            tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + e * stride_se + n, scale)
        else:
            amax = 0.0
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(row_w + cols, mask=mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
            scale = tl.where(amax > 0.0, tl.maximum(amax / E4M3_MAX, SCALE_MIN), 1.0)
            inv_scale = 1.0 / scale
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                x = tl.load(row_w + cols, mask=mask, other=0.0).to(tl.float32)
                q = tl.clamp(x * inv_scale, -E4M3_MAX, E4M3_MAX).to(tl.float8e4nv)
                tl.store(row_q + cols, q, mask=mask)
            tl.store(scale_ptr + e * stride_se + n, scale)


def _quantize_rowwise_fp8_1d_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for rowwise ``[M, K] -> (float8_e4m3fn [M, K], fp32 [M])`` quantization."""
    x_f32 = x_2d.float()
    amax = x_f32.abs().amax(dim=-1)
    scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
    q = (x_f32 / scale.unsqueeze(-1)).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def fused_gather_quantize_rowwise_fp8(
    x_src: torch.Tensor,
    a_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused optional gather ``x_src[a_idx]`` + rowwise FP8 quantize returning ``(q_fp8 [M, K], scale [M])``.

    Accepts strided ``x_src`` (such as wire-padded ``recv_x[:, :hidden_dim]`` with ``stride(-1) == 1``)
    without materializing an intermediate gathered BF16 tensor.
    """
    k_dim = int(x_src.shape[-1])
    rows = int(a_idx.shape[0]) if a_idx is not None else int(x_src.shape[0])
    if rows == 0:
        return (
            torch.empty((0, k_dim), device=x_src.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x_src.device, dtype=torch.float32),
        )
    if triton is not None and x_src.is_cuda and x_src.stride(-1) == 1:
        idx_t = a_idx if a_idx is not None else x_src
        if a_idx is not None and not a_idx.is_contiguous():
            idx_t = a_idx.contiguous()
        q = torch.empty((rows, k_dim), device=x_src.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows,), device=x_src.device, dtype=torch.float32)
        block_k = min(4096, max(128, int(triton.next_power_of_2(k_dim))))
        num_warps = 8 if block_k >= 2048 else 4
        _fused_gather_rowwise_fp8_quant_kernel[(rows,)](
            x_src,
            idx_t,
            q,
            scale,
            k_dim,
            x_src.stride(0),
            q.stride(0),
            USE_GATHER=(a_idx is not None),
            BLOCK_K=block_k,
            SINGLE_PASS=(k_dim <= block_k),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        return q, scale
    src = x_src.index_select(0, a_idx.long()) if a_idx is not None else x_src
    return _quantize_rowwise_fp8_1d_eager(src.contiguous())


def fused_gptoss_glu_bias_quantize_rowwise_fp8(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    sorted_expert_ids: torch.Tensor,
    alpha: float,
    limit: float,
    *,
    interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPT-OSS clamped-SwiGLU + optional per-expert bias + rowwise FP8 quantize.

    Writes ``(act_fp8 [M, I], act_scale [M])`` directly without materializing a ``[M, I]`` BF16 buffer.
    """
    rows = int(gate_up.shape[0])
    inter = int(gate_up.shape[-1]) // 2
    if rows == 0:
        return (
            torch.empty((0, inter), device=gate_up.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=gate_up.device, dtype=torch.float32),
        )
    gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    if triton is not None and gu_c.is_cuda:
        has_bias = bias is not None
        bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else gu_c
        eids_c = (
            (sorted_expert_ids if sorted_expert_ids.is_contiguous() else sorted_expert_ids.contiguous())
            if has_bias
            else gu_c
        )
        q = torch.empty((rows, inter), device=gu_c.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows,), device=gu_c.device, dtype=torch.float32)
        block_i = min(4096, max(128, int(triton.next_power_of_2(inter))))
        num_warps = 8 if block_i >= 2048 else 4
        _fused_gptoss_glu_bias_quant_fp8_kernel[(rows,)](
            gu_c,
            bias_c,
            eids_c,
            q,
            scale,
            inter,
            gu_c.stride(0),
            bias_c.stride(0) if has_bias else 0,
            q.stride(0),
            ALPHA=float(alpha),
            LIMIT=float(limit),
            HAS_BIAS=has_bias,
            INTERLEAVED=bool(interleaved),
            BLOCK_I=block_i,
            SINGLE_PASS=(inter <= block_i),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        return q, scale

    gu_f32 = gu_c.float()
    if bias is not None:
        gu_f32 = gu_f32 + bias.index_select(0, sorted_expert_ids.long()).float()
    if interleaved:
        g = gu_f32[..., ::2]
        u = gu_f32[..., 1::2]
    else:
        g, u = gu_f32.chunk(2, dim=-1)
    g_c = g.clamp(max=float(limit))
    u_c = u.clamp(min=-float(limit), max=float(limit))
    act = g_c * torch.sigmoid(float(alpha) * g_c) * (u_c + 1.0)
    return _quantize_rowwise_fp8_1d_eager(act)


def _weight_fingerprint(w: torch.Tensor) -> tuple[Any, ...]:
    return (w._version, w.untyped_storage().data_ptr(), w.storage_offset(), w.shape, w.stride(), w.dtype, w.device)


def _can_cache_weight(w: torch.Tensor) -> bool:
    if w.is_inference():
        return False
    return not (w.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def quantize_experts_colwise_fp8(
    w: torch.Tensor,
    *,
    use_cache: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy 3D colwise transpose-quantize ``w[E, K, N] -> (w_col_fp8 [E, K, N], scale [E, N])``.

    The returned ``w_col_fp8`` is a col-major view (``q_en_k.transpose(-1, -2)``) directly accepted by
    ``torch._scaled_grouped_mm`` without any ``.transpose().contiguous()`` HBM copy.
    """
    cacheable = use_cache and _can_cache_weight(w)
    if cacheable:
        fp = _weight_fingerprint(w)
        cached = _colwise_weight_cache.get(w, fp)
        if cached is not None:
            return cached  # type: ignore[return-value]

    w_c = w if w.is_contiguous() else w.contiguous()
    num_experts, k_dim, n_dim = int(w_c.shape[0]), int(w_c.shape[1]), int(w_c.shape[2])
    if triton is not None and w_c.is_cuda and w_c.numel() > 0:
        q_en_k = torch.empty((num_experts, n_dim, k_dim), device=w_c.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((num_experts, n_dim), device=w_c.device, dtype=torch.float32)
        block_n = 32 if n_dim <= 4096 else 64
        block_k = 128
        num_warps = 4 if block_n == 32 else 8
        grid = (triton.cdiv(n_dim, block_n), num_experts)
        _batched_colwise_fp8_quant_kernel[grid](
            w_c,
            q_en_k,
            scale,
            k_dim,
            n_dim,
            w_c.stride(0),
            w_c.stride(1),
            q_en_k.stride(0),
            q_en_k.stride(1),
            scale.stride(0),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SINGLE_PASS=(k_dim <= block_k),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        result = (q_en_k.transpose(-1, -2), scale)
    else:
        w_t = w_c.transpose(-1, -2).contiguous().float()
        amax = w_t.abs().amax(dim=-1)
        scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
        q_en_k = (w_t / scale.unsqueeze(-1)).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        result = (q_en_k.transpose(-1, -2), scale.contiguous())

    if cacheable:
        _colwise_weight_cache.put(w, fp, result)
    return result


def quantize_experts_rowwise_fp8(
    w: torch.Tensor,
    *,
    use_cache: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D rowwise quantize ``w[E, N, K] -> (w_t_col_fp8 [E, K, N], scale [E, N])`` for backward ``dX = dY @ W^T``.

    Quantizes each expert row of ``w[E, N, K]`` in place and returns ``q_en_k.transpose(-1, -2)`` (col-major
    ``[E, K, N]``) directly matching ``torch._scaled_grouped_mm``'s RHS layout with zero transpose copy.
    """
    cacheable = use_cache and _can_cache_weight(w)
    if cacheable:
        fp = _weight_fingerprint(w)
        cached = _rowwise_weight_cache.get(w, fp)
        if cached is not None:
            return cached  # type: ignore[return-value]

    w_c = w if w.is_contiguous() else w.contiguous()
    num_experts, n_dim, k_dim = int(w_c.shape[0]), int(w_c.shape[1]), int(w_c.shape[2])
    if triton is not None and w_c.is_cuda and w_c.numel() > 0:
        q_en_k = torch.empty((num_experts, n_dim, k_dim), device=w_c.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((num_experts, n_dim), device=w_c.device, dtype=torch.float32)
        block_k = min(4096, max(128, int(triton.next_power_of_2(k_dim))))
        num_warps = 8 if block_k >= 2048 else 4
        _batched_rowwise_fp8_quant_kernel[(num_experts * n_dim,)](
            w_c,
            q_en_k,
            scale,
            n_dim,
            k_dim,
            w_c.stride(0),
            w_c.stride(1),
            q_en_k.stride(0),
            q_en_k.stride(1),
            scale.stride(0),
            BLOCK_K=block_k,
            SINGLE_PASS=(k_dim <= block_k),
            E4M3_MAX=_E4M3_MAX,
            SCALE_MIN=_SCALE_MIN,
            num_warps=num_warps,
        )
        result = (q_en_k.transpose(-1, -2), scale)
    else:
        w_f32 = w_c.float()
        amax = w_f32.abs().amax(dim=-1)
        scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
        q_en_k = (w_f32 / scale.unsqueeze(-1)).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        result = (q_en_k.transpose(-1, -2), scale.contiguous())

    if cacheable:
        _rowwise_weight_cache.put(w, fp, result)
    return result


def sm90_fp8_grouped_mm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_col_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Compute grouped FP8 GEMM ``(a_fp8 * scale_a) @ (b_col_fp8 * scale_b)`` delimited by ``int32`` ``offs``.

    Uses native SM90 ``torch._scaled_grouped_mm(..., use_fast_accum=True)`` on CUDA and an exact dequantized
    reference loop on CPU for unit tests.
    """
    fast_accum = sm90_fp8_moe_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    total_m = int(a_fp8.shape[0])
    out_n = int(b_col_fp8.shape[-1])
    if total_m == 0:
        return torch.empty((0, out_n), device=a_fp8.device, dtype=out_dtype)

    offs_i32 = offs if offs.dtype is torch.int32 else offs.to(torch.int32)
    if a_fp8.is_cuda:
        return torch._scaled_grouped_mm(
            a_fp8,
            b_col_fp8,
            scale_a,
            scale_b,
            offs=offs_i32,
            out_dtype=out_dtype,
            use_fast_accum=fast_accum,
        )

    out = torch.empty((total_m, out_n), device=a_fp8.device, dtype=out_dtype)
    a_deq = a_fp8.float() * scale_a.unsqueeze(-1)
    b_deq = b_col_fp8.float() * scale_b.unsqueeze(1)
    start = 0
    for e, end in enumerate(offs_i32.tolist()):
        if end > start:
            out[start:end] = (a_deq[start:end] @ b_deq[e]).to(out_dtype)
        start = end
    return out


def probe_sm90_fp8_grouped_mm(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    use_fast_accum: bool | None = None,
) -> bool:
    """One-time SM90 parity probe covering distinct buffers, empty experts, and odd group sizes.

    Fails closed to ``False`` if ``torch._scaled_grouped_mm`` raises or exceeds FP8 E4M3 tolerance.
    """
    if not supports_sm90_fp8_moe(device, dtype):
        return False
    fast_accum = sm90_fp8_moe_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype, fast_accum)
    cached = _probe_cache.get(key)
    if cached is not None:
        return cached

    try:
        gen = torch.Generator(device=device).manual_seed(37)
        num_experts, k_dim, n_dim = 4, 128, 128
        for counts in ([17, 0, 31, 16], [23, 0, 19, 22]):
            total = sum(counts)
            offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
            a = torch.randn((total, k_dim), device=device, dtype=dtype, generator=gen) * 0.5
            b = torch.randn((num_experts, k_dim, n_dim), device=device, dtype=dtype, generator=gen) * 0.5
            a_fp8, sa = fused_gather_quantize_rowwise_fp8(a)
            b_col_fp8, sb = quantize_experts_colwise_fp8(b, use_cache=False)
            got = sm90_fp8_grouped_mm(
                a_fp8, sa, b_col_fp8, sb, offs, out_dtype=dtype, use_fast_accum=fast_accum
            )
            if not bool(torch.isfinite(got).all().item()):
                _probe_cache[key] = False
                return False
            ref = torch.empty_like(got, dtype=torch.float32)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    ref[start:end] = a[start:end].float() @ b[e].float()
                start = end
            rel_err = (got.float() - ref).norm() / ref.norm().clamp_min(1e-6)
            if float(rel_err.item()) > 0.05:
                logger.warning("SM90 FP8 grouped_mm probe failed parity: rel_err=%.4f", float(rel_err.item()))
                _probe_cache[key] = False
                return False
        _probe_cache[key] = True
        return True
    except Exception as exc:
        logger.debug("SM90 FP8 grouped_mm probe failed closed: %s", exc)
        _probe_cache[key] = False
        return False


def should_use_sm90_fp8_moe(
    owner: Any,
    total_m: int,
    num_experts: int,
    hidden_dim: int,
    intermediate: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Fail-closed dispatch gate for SM90 fast-accum FP8 MoE.

    Checks:
      1. ``HALO_SM90_FP8_MOE=1`` (default ``False``).
      2. Strict interior-layer protection ``[2..N-3]`` via ``owner._halo_layer_idx`` / ``owner._halo_num_layers``.
      3. Wave-occupancy gate (``total_m >= 8192`` and ``total_m / num_experts >= 128`` by default).
      4. Alignment (``hidden_dim % 16 == 0`` and ``intermediate % 16 == 0``).
      5. SM90+ CUDA capability and one-time ``torch._scaled_grouped_mm`` parity probe.
    """
    if not sm90_fp8_moe_enabled():
        return False
    if owner is None:
        return False
    layer_idx = getattr(owner, "_halo_layer_idx", None)
    num_layers = getattr(owner, "_halo_num_layers", None)
    if not is_eligible_moe_layer(layer_idx, num_layers):
        return False
    if not meets_wave_occupancy_gate(total_m, num_experts):
        return False
    if hidden_dim <= 0 or intermediate <= 0 or (hidden_dim % _ALIGN) != 0 or (intermediate % _ALIGN) != 0:
        return False
    return probe_sm90_fp8_grouped_mm(device, dtype)


def sm90_fp8_grouped_mm_fc1(
    x_src: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool | None = None,
    use_weight_cache: bool = True,
) -> torch.Tensor:
    """Forward FC1: fused gather+quantize ``x_src[a_idx]`` times cached colwise-FP8 ``w1[E, H, 2I]``."""
    x_fp8, sx = fused_gather_quantize_rowwise_fp8(x_src, a_idx)
    w1_col_fp8, sw1 = quantize_experts_colwise_fp8(w1, use_cache=use_weight_cache)
    return sm90_fp8_grouped_mm(x_fp8, sx, w1_col_fp8, sw1, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum)


def sm90_fp8_grouped_mm_prequant(
    act_fp8: torch.Tensor,
    act_scale: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool | None = None,
    use_weight_cache: bool = True,
) -> torch.Tensor:
    """Forward FC2: pre-quantized ``(act_fp8, act_scale)`` times cached colwise-FP8 ``w2[E, I, H]``."""
    w2_col_fp8, sw2 = quantize_experts_colwise_fp8(w2, use_cache=use_weight_cache)
    return sm90_fp8_grouped_mm(
        act_fp8, act_scale, w2_col_fp8, sw2, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum
    )


def sm90_fp8_grouped_mm_dx2(
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool | None = None,
    use_weight_cache: bool = True,
) -> torch.Tensor:
    """Backward dX2: fused gather+quantize ``grad_out[a_idx]`` times cached rowwise-FP8 ``w2[E, I, H]^T``."""
    go_fp8, sgo = fused_gather_quantize_rowwise_fp8(grad_out, a_idx)
    w2_t_col_fp8, sw2 = quantize_experts_rowwise_fp8(w2, use_cache=use_weight_cache)
    return sm90_fp8_grouped_mm(go_fp8, sgo, w2_t_col_fp8, sw2, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum)


def sm90_fp8_grouped_mm_dx1(
    dh: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool | None = None,
    use_weight_cache: bool = True,
) -> torch.Tensor:
    """Backward dX1: rowwise-FP8 ``dh[M, 2I]`` times cached rowwise-FP8 ``w1[E, H, 2I]^T``."""
    dh_fp8, sdh = fused_gather_quantize_rowwise_fp8(dh, None)
    w1_t_col_fp8, sw1 = quantize_experts_rowwise_fp8(w1, use_cache=use_weight_cache)
    return sm90_fp8_grouped_mm(dh_fp8, sdh, w1_t_col_fp8, sw1, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum)


class _Sm90Fp8MoEFFN(torch.autograd.Function):
    """Standalone SM90 fast-accum FP8 MoE FFN (forward ``fc1 -> clamped-SwiGLU+quant -> fc2``, backward
    ``dx2/dx1`` FP8 or BF16, ``dw1/dw2`` BF16) for reusable grouped MoE execution and parity testing."""

    @staticmethod
    def forward(
        ctx: Any,
        x_sorted: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        b1: torch.Tensor | None,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        alpha: float,
        limit: float,
        interleaved: bool,
        bwd_mode: str,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        out_dtype = x_sorted.dtype
        gate_up = sm90_fp8_grouped_mm_fc1(
            x_sorted, w1, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum
        )
        act_fp8, act_scale = fused_gptoss_glu_bias_quantize_rowwise_fp8(
            gate_up, b1, sorted_expert_ids, alpha, limit, interleaved=interleaved
        )
        out = sm90_fp8_grouped_mm_prequant(
            act_fp8, act_scale, w2, offs, out_dtype=out_dtype, use_fast_accum=use_fast_accum
        )
        ctx.save_for_backward(x_sorted, gate_up, w1, w2, b1, offs, sorted_expert_ids)
        ctx.alpha = float(alpha)
        ctx.limit = float(limit)
        ctx.interleaved = bool(interleaved)
        ctx.bwd_mode = bwd_mode
        ctx.use_fast_accum = bool(use_fast_accum)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_sorted, gate_up, w1, w2, b1, offs, sorted_expert_ids = ctx.saved_tensors
        alpha = ctx.alpha
        limit = ctx.limit
        interleaved = ctx.interleaved
        use_fp8_dgrad = ctx.bwd_mode == "dgrad"
        use_fast_accum = ctx.use_fast_accum
        dtype = grad_out.dtype
        needs_x, needs_w1, needs_w2, needs_b1 = ctx.needs_input_grad[:4]

        if use_fp8_dgrad:
            da = sm90_fp8_grouped_mm_dx2(grad_out, w2, offs, out_dtype=dtype, use_fast_accum=use_fast_accum)
        else:
            da = torch.empty((gate_up.shape[0], w2.shape[1]), device=grad_out.device, dtype=dtype)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    da[start:end] = (grad_out[start:end].float() @ w2[e].float().T).to(dtype)
                start = end

        gu_f32 = gate_up.float()
        if b1 is not None:
            gu_f32 = gu_f32 + b1.index_select(0, sorted_expert_ids.long()).float()
        if interleaved:
            g = gu_f32[..., ::2]
            u = gu_f32[..., 1::2]
        else:
            g, u = gu_f32.chunk(2, dim=-1)
        g_c = g.clamp(max=limit)
        u_c = u.clamp(min=-limit, max=limit)
        sig = torch.sigmoid(alpha * g_c)
        glu = g_c * sig
        act = (glu * (u_c + 1.0)).to(dtype)
        da_f32 = da.float()
        dglu = sig + g_c * alpha * sig * (1.0 - sig)
        dg = da_f32 * (u_c + 1.0) * dglu * (g <= limit).to(torch.float32)
        du = da_f32 * glu * (u.abs() <= limit).to(torch.float32)
        if interleaved:
            dh = torch.stack((dg, du), dim=-1).flatten(-2, -1).to(dtype)
        else:
            dh = torch.cat((dg, du), dim=-1).to(dtype)

        dx = dw1 = dw2 = db1 = None
        if needs_x:
            if use_fp8_dgrad:
                dx = sm90_fp8_grouped_mm_dx1(dh, w1, offs, out_dtype=x_sorted.dtype, use_fast_accum=use_fast_accum)
            else:
                dx = torch.empty_like(x_sorted)
                start = 0
                for e, end in enumerate(offs.tolist()):
                    if end > start:
                        dx[start:end] = (dh[start:end].float() @ w1[e].float().T).to(x_sorted.dtype)
                    start = end

        if needs_w2:
            dw2 = torch.zeros_like(w2)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    dw2[e] = (act[start:end].float().T @ grad_out[start:end].float()).to(w2.dtype)
                start = end

        if needs_w1:
            dw1 = torch.zeros_like(w1)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    dw1[e] = (x_sorted[start:end].float().T @ dh[start:end].float()).to(w1.dtype)
                start = end

        if needs_b1 and b1 is not None:
            db1 = torch.zeros_like(b1)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    db1[e] = dh[start:end].float().sum(dim=0).to(b1.dtype)
                start = end

        return dx, dw1, dw2, db1, None, None, None, None, None, None, None


def sm90_fp8_moe_ffn(
    x_sorted: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor | None,
    offs: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    interleaved: bool = True,
    bwd_mode: str | None = None,
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Direct entrypoint for fast-accum rowwise FP8 grouped MoE FFN (SM90 CUDA or CPU eager simulation)."""
    mode = sm90_fp8_moe_backward_mode() if bwd_mode is None else (bwd_mode if bwd_mode in _VALID_BWD_MODES else "dgrad")
    fast_accum = sm90_fp8_moe_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    return _Sm90Fp8MoEFFN.apply(
        x_sorted, w1, w2, b1, offs, sorted_expert_ids, alpha, limit, interleaved, mode, fast_accum
    )


__all__ = [
    "DEFAULT_KEEP_FIRST_LAYERS",
    "DEFAULT_KEEP_LAST_LAYERS",
    "DEFAULT_MIN_ROWS_PER_EXPERT",
    "DEFAULT_MIN_TOKENS",
    "fused_gather_quantize_rowwise_fp8",
    "fused_gptoss_glu_bias_quantize_rowwise_fp8",
    "is_eligible_moe_layer",
    "meets_wave_occupancy_gate",
    "probe_sm90_fp8_grouped_mm",
    "quantize_experts_colwise_fp8",
    "quantize_experts_rowwise_fp8",
    "should_use_sm90_fp8_moe",
    "sm90_fp8_grouped_mm",
    "sm90_fp8_grouped_mm_dx1",
    "sm90_fp8_grouped_mm_dx2",
    "sm90_fp8_grouped_mm_fc1",
    "sm90_fp8_grouped_mm_prequant",
    "sm90_fp8_moe_backward_mode",
    "sm90_fp8_moe_enabled",
    "sm90_fp8_moe_fast_accum",
    "sm90_fp8_moe_ffn",
    "sm90_fp8_moe_min_rows_per_expert",
    "sm90_fp8_moe_min_tokens",
    "supports_sm90_fp8_moe",
]
