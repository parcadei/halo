"""Hopper SM90 pre-quantized frozen-base Fast-Accum FP8 (``torch.float8_e4m3fn``) LoRA GEMMs.

In LoRA fine-tuning (such as Muse-Glimmer-30B), base weights ``W`` are frozen (``requires_grad=False``),
so ``dW_base`` is never needed and ``W`` never mutates across training steps. Pre-quantizing each
eligible frozen base weight ONCE into rowwise ``(W_fp8_row [N, K], scale_row [N, 1])`` and colwise
``(W_fp8_col [K, N], scale_col [K, 1])`` eliminates all per-step weight quantization and transpose
overhead while running both forward ``X_fp8 @ W_fp8_row^T`` and backward ``dY_fp8 @ W_fp8_col^T``
on Hopper SM90 FP8 Tensor Cores via ``torch._scaled_mm(..., out_dtype=torch.bfloat16,
use_fast_accum=True)``. All LoRA adapter math (``lora_A``, ``lora_B``, ``dA``, ``dB``) remains in
exact BF16/FP32.

Design invariants:
  * Opt-in via ``HALO_SM90_FP8_LORA=1`` (default ``False`` until live H200 parity + speed verified).
  * Fast-accum enabled by default (``HALO_SM90_FP8_LORA_FAST_ACCUM=1``; set ``0`` to force FP32
    promotion across K-tiles).
  * Strict interior-layer protection: applies only to layers
    ``layer_idx in [keep_first_layers, num_layers - keep_last_layers - 1]`` (default ``[2, N-3]``).
    First/last 2 layers, routers, norms, embeddings, and LM head always stay in exact BF16/FP32.
  * Strict frozen-weight invariant: fails closed (returns ``None``) if ``base_w.requires_grad`` is
    ``True`` or if ``base_w`` is a DTensor.
  * CUDA-graph capture safe: zero host syncs; cache hits during capture perform zero allocations,
    and cache misses during capture fail closed to BF16 rather than allocating cache buffers inside
    the capture pool.
  * Zero-copy 128-bit vectorized Triton rowwise and tiled colwise FP8 quantization kernels on CUDA
    with exact PyTorch fallback on CPU for deterministic unit testing.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fp32_matmul import mm_fp32

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_ENV_VAR = "HALO_SM90_FP8_LORA"
_BWD_ENV_VAR = "HALO_SM90_FP8_LORA_BWD"
_FAST_ACCUM_ENV_VAR = "HALO_SM90_FP8_LORA_FAST_ACCUM"
_MIN_TOKENS_ENV_VAR = "HALO_SM90_FP8_LORA_MIN_TOKENS"
_VALID_BWD_MODES = frozenset({"fp8", "bf16"})

DEFAULT_KEEP_FIRST_LAYERS = 2
DEFAULT_KEEP_LAST_LAYERS = 2
DEFAULT_MIN_TOKENS = 1024

_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12
_ALIGN = 16
_HALF_DTYPES = (torch.bfloat16, torch.float16)
_FROZEN_FP8_CACHE_ATTR = "_halo_sm90_frozen_fp8_cache"


def sm90_fp8_lora_enabled() -> bool:
    """Return ``True`` iff ``HALO_SM90_FP8_LORA=1`` (default ``False`` until H200 parity-verified)."""
    return env_flag(_ENV_VAR, default=False)


def sm90_fp8_lora_fast_accum() -> bool:
    """Return ``True`` unless ``HALO_SM90_FP8_LORA_FAST_ACCUM=0`` (default ``True``)."""
    return env_flag(_FAST_ACCUM_ENV_VAR, default=True)


def sm90_fp8_lora_min_tokens() -> int:
    """Minimum flattened token count required to dispatch frozen-base FP8 LoRA (default ``1024``)."""
    return env_non_negative_int(_MIN_TOKENS_ENV_VAR, DEFAULT_MIN_TOKENS)


def sm90_fp8_lora_backward_mode() -> str:
    """Backward precision mode for frozen base ``dX``: ``'fp8'`` (default) or ``'bf16'``."""
    raw = os.environ.get(_BWD_ENV_VAR, "fp8").strip().lower()
    return raw if raw in _VALID_BWD_MODES else "fp8"


def is_eligible_lora_layer(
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


def stamp_decoder_layer_indices(
    model: object,
    *,
    layers: Sequence[nn.Module] | None = None,
    attn_proj_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"),
    mlp_proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> int:
    """Stamp ``(_halo_layer_idx, _halo_num_layers)`` once onto each decoder layer and its dense projection owners
    so interior-layer FP8 LoRA protection ``[2, N-3]`` works without mutating upstream module signatures."""
    if layers is None:
        lm = getattr(model, "language_model", None)
        layers = getattr(lm, "layers", None) if lm is not None else getattr(model, "layers", None)
    if not layers:
        return 0
    num_layers = len(layers)
    if getattr(model, "_halo_stamped_num_layers", None) == num_layers:
        return num_layers
    for idx, layer in enumerate(layers):
        targets: list[nn.Module] = [layer]
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            targets.append(attn)
            for proj_name in attn_proj_names:
                proj = getattr(attn, proj_name, None)
                if proj is not None:
                    targets.append(proj)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            targets.append(mlp)
            for proj_name in mlp_proj_names:
                proj = getattr(mlp, proj_name, None)
                if proj is not None:
                    targets.append(proj)
        for target in targets:
            target._halo_layer_idx = idx
            target._halo_num_layers = num_layers
    model._halo_stamped_num_layers = num_layers  # type: ignore[attr-defined]
    return num_layers


def supports_sm90_fp8_lora(device: torch.device, dtype: torch.dtype) -> bool:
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


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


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


def _quantize_rowwise_fp8_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for rowwise ``bf16/fp32 -> (float8_e4m3fn, fp32 [M, 1])`` quantization."""
    x_f32 = x_2d.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / _E4M3_MAX).clamp_min(_SCALE_MIN), torch.ones_like(amax))
    q = (x_f32 / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _launch_rowwise_fp8_quant(x_contig: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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


def _launch_colwise_fp8_quant(x_contig: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize columns of contiguous ``x_contig[N, M]`` into row-major ``(q[M, N], scale[M, 1])``."""
    n_rows, m_cols = x_contig.shape
    q = torch.empty((m_cols, n_rows), device=x_contig.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((m_cols, 1), device=x_contig.device, dtype=torch.float32)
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


def quantize_rowwise_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor ``[M, K]`` rowwise into ``(q_fp8 [M, K], scale_fp32 [M, 1])``.

    When ``x_2d`` is a transposed view of a contiguous ``[K, M]`` CUDA tensor (``x_2d.t().is_contiguous()``),
    runs the zero-copy tiled Triton colwise-to-rowwise kernel directly without a ``.contiguous()`` copy.
    """
    if triton is not None and x_2d.is_cuda and x_2d.numel() > 0:
        if x_2d.is_contiguous():
            return _launch_rowwise_fp8_quant(x_2d)
        x_t = x_2d.t()
        if x_t.is_contiguous():
            return _launch_colwise_fp8_quant(x_t)
        return _launch_rowwise_fp8_quant(x_2d.contiguous())
    return _quantize_rowwise_fp8_eager(x_2d.contiguous())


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


def sm90_fp8_frozen_base_mm(
    x_2d: torch.Tensor,
    w_fp8_row: torch.Tensor,
    scale_w: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Quantize ``x_2d`` rowwise to E4M3 and compute ``x_2d @ w^T`` against pre-quantized frozen ``(w_fp8_row, scale_w)``."""
    x_fp8, sx = quantize_rowwise_fp8(x_2d)
    return _scaled_mm_rowwise(
        x_fp8,
        sx,
        w_fp8_row,
        scale_w,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


class FrozenFp8Weight:
    """Pre-quantized rowwise (forward) and optional colwise (backward ``dX``) FP8 buffers for a frozen weight."""

    __slots__ = ("key", "w_fp8_row", "scale_row", "w_fp8_col", "scale_col")

    def __init__(
        self,
        key: tuple[int, int, tuple[int, int], torch.device, torch.dtype],
        w_fp8_row: torch.Tensor,
        scale_row: torch.Tensor,
        w_fp8_col: torch.Tensor | None,
        scale_col: torch.Tensor | None,
    ) -> None:
        self.key = key
        self.w_fp8_row = w_fp8_row
        self.scale_row = scale_row
        self.w_fp8_col = w_fp8_col
        self.scale_col = scale_col


class _FrozenFp8WeightCache:
    """Per-owner cache mapping ``(data_ptr, _version, shape, device, dtype) -> FrozenFp8Weight``.

    Returns ``None`` under ``deepcopy`` so copying a model never duplicates cached FP8 buffers.
    """

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[tuple[int, int, tuple[int, int], torch.device, torch.dtype], FrozenFp8Weight] = {}

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


def _frozen_weight_key(weight: torch.Tensor) -> tuple[int, int, tuple[int, int], torch.device, torch.dtype]:
    return (weight.data_ptr(), weight._version, (int(weight.shape[0]), int(weight.shape[1])), weight.device, weight.dtype)


def get_or_quantize_frozen_weight(
    owner: object,
    weight: torch.Tensor,
    *,
    need_col: bool = True,
) -> FrozenFp8Weight | None:
    """Return cached pre-quantized ``FrozenFp8Weight`` for a frozen 2D weight, quantizing once on miss.

    Fail-closed: returns ``None`` if ``weight.requires_grad`` is ``True``, ``weight`` is not 2D,
    ``weight`` is a DTensor, or a cache miss occurs during CUDA graph capture.
    """
    if weight.requires_grad or weight.ndim != 2 or hasattr(weight, "to_local") or type(weight).__name__ == "DTensor":
        return None

    key = _frozen_weight_key(weight)
    cache = getattr(owner, _FROZEN_FP8_CACHE_ATTR, None)
    if isinstance(cache, _FrozenFp8WeightCache):
        entry = cache.entries.get(key)
        if entry is not None and (not need_col or entry.w_fp8_col is not None):
            return entry
    else:
        cache = None

    # Never allocate cache buffers inside a CUDA graph capture pool.
    if _is_cuda_graph_capturing(weight.device):
        return None

    with torch.no_grad():
        w_det = weight.detach()
        if cache is not None and key in cache.entries:
            existing = cache.entries[key]
            w_fp8_row = existing.w_fp8_row
            scale_row = existing.scale_row
        else:
            w_fp8_row, scale_row = quantize_rowwise_fp8(w_det)

        if need_col:
            w_fp8_col, scale_col = quantize_rowwise_fp8(w_det.t())
        else:
            w_fp8_col, scale_col = None, None

    entry = FrozenFp8Weight(
        key=key,
        w_fp8_row=w_fp8_row,
        scale_row=scale_row,
        w_fp8_col=w_fp8_col,
        scale_col=scale_col,
    )
    if cache is None:
        cache = _FrozenFp8WeightCache()
        setattr(owner, _FROZEN_FP8_CACHE_ATTR, cache)
    # Prune stale versions for the same shape to avoid retaining dead weights if parameters are reloaded.
    stale_keys = [k for k in cache.entries if k != key and k[2] == key[2]]
    for sk in stale_keys:
        del cache.entries[sk]
    cache.entries[key] = entry
    return entry


def resolve_sm90_fp8_frozen_weight(
    owner: object,
    weight: torch.Tensor,
    x: torch.Tensor,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    keep_first_layers: int = DEFAULT_KEEP_FIRST_LAYERS,
    keep_last_layers: int = DEFAULT_KEEP_LAST_LAYERS,
) -> tuple[FrozenFp8Weight, bool, bool] | None:
    """Fail-closed eligibility check + single-shot pre-quantization lookup for frozen-base FP8 LoRA.

    Returns ``(frozen_weight, use_fp8_bwd, use_fast_accum)`` when eligible, else ``None``.
    """
    if not sm90_fp8_lora_enabled():
        return None
    if weight.requires_grad:
        return None
    if not is_eligible_lora_layer(
        layer_idx,
        num_layers,
        keep_first_layers=keep_first_layers,
        keep_last_layers=keep_last_layers,
    ):
        return None
    if x.ndim < 2 or not supports_sm90_fp8_lora(x.device, x.dtype):
        return None

    in_features = int(x.shape[-1])
    if in_features <= 0:
        return None
    tokens = x.numel() // in_features
    out_features = int(weight.shape[0])
    if tokens < sm90_fp8_lora_min_tokens():
        return None
    if (tokens % _ALIGN) != 0 or (in_features % _ALIGN) != 0 or (out_features % _ALIGN) != 0:
        return None

    use_fp8_bwd = sm90_fp8_lora_backward_mode() == "fp8"
    frozen = get_or_quantize_frozen_weight(owner, weight, need_col=use_fp8_bwd)
    if frozen is None:
        return None
    return frozen, use_fp8_bwd, sm90_fp8_lora_fast_accum()


def warm_sm90_fp8_lora_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile SM90 FP8 rowwise/colwise quantization Triton kernels at load time when opted in."""
    if triton is None or not sm90_fp8_lora_enabled() or not supports_sm90_fp8_lora(device, dtype):
        return
    if _is_cuda_graph_capturing(device):
        return
    probe = torch.empty((32, 64), device=device, dtype=dtype)
    quantize_rowwise_fp8(probe)
    quantize_rowwise_fp8(probe.t())


class _Sm90Fp8FrozenLoraLinear(torch.autograd.Function):
    """Frozen-base Fast-Accum FP8 LoRA linear: pre-quantized FP8 base GEMM (fwd + bwd ``dX``) + exact BF16/FP32 LoRA."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        base_w: torch.Tensor,
        w_fp8_row: torch.Tensor,
        scale_row: torch.Tensor,
        w_fp8_col: torch.Tensor | None,
        scale_col: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        cached_ab: tuple[torch.Tensor, torch.Tensor, bool] | None,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        compute_dtype = x_2d.dtype

        if cached_ab is not None:
            lora_a_compute, lora_b_eff, b_prescaled = cached_ab
        else:
            lora_a_compute = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            lora_b_eff = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)
            b_prescaled = False

        x_fp8, sx = quantize_rowwise_fp8(x_2d)
        out = _scaled_mm_rowwise(
            x_fp8,
            sx,
            w_fp8_row,
            scale_row,
            out_dtype=compute_dtype,
            use_fast_accum=use_fast_accum,
        )
        h_2d = torch.mm(x_2d, lora_a_compute.t())
        if b_prescaled:
            out.addmm_(h_2d, lora_b_eff.t())
        else:
            out.addmm_(h_2d, lora_b_eff.t(), alpha=scaling)

        use_fp8_bwd = w_fp8_col is not None and scale_col is not None
        ctx.save_for_backward(
            x_2d if lora_a_w.requires_grad else None,
            None if use_fp8_bwd else base_w,
            w_fp8_col,
            scale_col,
            h_2d,
            lora_a_compute,
            lora_b_eff,
        )
        ctx.x_shape = x_shape
        ctx.compute_dtype = compute_dtype
        ctx.scaling = scaling
        ctx.b_prescaled = b_prescaled
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        ctx.use_fast_accum = use_fast_accum
        ctx.use_fp8_bwd = use_fp8_bwd
        return out.view(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_2d, base_w, w_fp8_col, scale_col, h_2d, lora_a_compute, lora_b_eff = ctx.saved_tensors
        compute_dtype: torch.dtype = ctx.compute_dtype
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_out_2d.dtype != compute_dtype:
            grad_out_2d = grad_out_2d.to(compute_dtype)
        if not grad_out_2d.is_contiguous():
            grad_out_2d = grad_out_2d.contiguous()

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[6]
        needs_b = ctx.needs_input_grad[7]

        dh_2d = None
        if needs_x or needs_a:
            dh_2d = torch.mm(grad_out_2d, lora_b_eff)
            if not ctx.b_prescaled and ctx.scaling != 1.0:
                dh_2d.mul_(ctx.scaling)

        dx = None
        if needs_x:
            if ctx.use_fp8_bwd:
                dy_fp8, sdy = quantize_rowwise_fp8(grad_out_2d)
                dx_2d = _scaled_mm_rowwise(
                    dy_fp8,
                    sdy,
                    w_fp8_col,
                    scale_col,
                    out_dtype=compute_dtype,
                    use_fast_accum=ctx.use_fast_accum,
                )
            else:
                dx_2d = torch.mm(grad_out_2d, base_w)
            dx_2d.addmm_(dh_2d, lora_a_compute)
            dx = dx_2d.view(ctx.x_shape)

        d_lora_a_w = None
        if needs_a:
            if ctx.lora_a_dtype == torch.float32 and compute_dtype in _HALF_DTYPES:
                d_lora_a_w = mm_fp32(dh_2d.t(), x_2d)
            else:
                d_lora_a_w = torch.mm(dh_2d.t(), x_2d)
                if d_lora_a_w.dtype != ctx.lora_a_dtype:
                    d_lora_a_w = d_lora_a_w.to(ctx.lora_a_dtype)

        d_lora_b_w = None
        if needs_b:
            if ctx.lora_b_dtype == torch.float32 and compute_dtype in _HALF_DTYPES:
                d_lora_b_w = mm_fp32(grad_out_2d.t(), h_2d)
                if ctx.scaling != 1.0:
                    d_lora_b_w.mul_(ctx.scaling)
            else:
                d_lora_b_w = torch.mm(grad_out_2d.t(), h_2d)
                if ctx.scaling != 1.0:
                    d_lora_b_w.mul_(ctx.scaling)
                if d_lora_b_w.dtype != ctx.lora_b_dtype:
                    d_lora_b_w = d_lora_b_w.to(ctx.lora_b_dtype)

        return dx, None, None, None, None, None, d_lora_a_w, d_lora_b_w, None, None, None


class _Sm90Fp8PackedFrozenLinearGroup(torch.autograd.Function):
    """Pre-quantized Fast-Accum FP8 packed frozen-base GEMM + exact BF16/FP32 batched LoRA."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        w_fp8_row: torch.Tensor,
        scale_row: torch.Tensor,
        w_fp8_col: torch.Tensor | None,
        scale_col: torch.Tensor | None,
        out_widths: tuple[int, ...],
        lora_slots: tuple[int, ...],
        scalings: tuple[float, ...],
        cached_lora: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]] | None,
        use_fast_accum: bool,
        *lora_ab_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        x_shape = x.shape
        in_features = x_shape[-1]
        x_2d = x.reshape(-1, in_features).contiguous()
        compute_dtype = x_2d.dtype

        x_fp8, sx = quantize_rowwise_fp8(x_2d)
        out_2d = _scaled_mm_rowwise(
            x_fp8,
            sx,
            w_fp8_row,
            scale_row,
            out_dtype=compute_dtype,
            use_fast_accum=use_fast_accum,
        )
        n_lora = len(lora_slots)

        offsets: list[int] = []
        acc = 0
        for w in out_widths:
            offsets.append(acc)
            acc += w
        offsets_t = tuple(offsets)

        if n_lora > 0:
            a_weights = lora_ab_weights[:n_lora]
            b_weights = lora_ab_weights[n_lora:]
            if cached_lora is not None:
                w_a_cat, b_eff, b_prescaled, ranks = cached_lora
            else:
                a_compute = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in a_weights]
                b_eff = tuple(w if w.dtype == compute_dtype else w.to(compute_dtype) for w in b_weights)
                b_prescaled = (False,) * n_lora
                ranks = tuple(int(w.shape[0]) for w in a_compute)
                w_a_cat = torch.cat(a_compute, dim=0)
            h_cat = torch.mm(x_2d, w_a_cat.t())

            r_off = 0
            for idx in range(n_lora):
                rank = ranks[idx]
                slot = lora_slots[idx]
                col0 = offsets_t[slot]
                col1 = col0 + out_widths[slot]
                if b_prescaled[idx]:
                    out_2d[:, col0:col1].addmm_(h_cat[:, r_off : r_off + rank], b_eff[idx].t())
                else:
                    out_2d[:, col0:col1].addmm_(h_cat[:, r_off : r_off + rank], b_eff[idx].t(), alpha=scalings[idx])
                r_off += rank

            need_x = any(w.requires_grad for w in a_weights)
            ctx.save_for_backward(
                x_2d if need_x else None,
                packed_w,
                w_fp8_col,
                scale_col,
                w_a_cat,
                h_cat,
                *b_eff,
            )
            ctx.ranks = ranks
            ctx.b_prescaled = b_prescaled
            ctx.a_dtypes = tuple(w.dtype for w in a_weights)
            ctx.b_dtypes = tuple(w.dtype for w in b_weights)
        else:
            ctx.save_for_backward(None, packed_w, w_fp8_col, scale_col, None, None)
            ctx.ranks = ()
            ctx.b_prescaled = ()
            ctx.a_dtypes = ()
            ctx.b_dtypes = ()

        ctx.x_shape = x_shape
        ctx.compute_dtype = compute_dtype
        ctx.out_widths = out_widths
        ctx.offsets = offsets_t
        ctx.lora_slots = lora_slots
        ctx.scalings = scalings
        ctx.use_fast_accum = use_fast_accum
        ctx.use_fp8_bwd = w_fp8_col is not None and scale_col is not None
        return out_2d.view(*x_shape[:-1], out_2d.shape[-1]).split(out_widths, dim=-1)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grad_outs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        n_lora = len(ctx.lora_slots)
        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[11 : 11 + n_lora]
        needs_b = ctx.needs_input_grad[11 + n_lora : 11 + 2 * n_lora]
        if not needs_x and not any(needs_a) and not any(needs_b):
            return (None,) * (11 + 2 * n_lora)

        saved = ctx.saved_tensors
        x_2d, packed_w, w_fp8_col, scale_col, w_a_cat, h_cat = saved[:6]
        b_eff = saved[6:]
        compute_dtype: torch.dtype = ctx.compute_dtype
        in_features = ctx.x_shape[-1]
        n_rows = math.prod(ctx.x_shape[:-1])
        out_widths = ctx.out_widths
        offsets = ctx.offsets

        g_2d: list[torch.Tensor | None] = []
        for g, width in zip(grad_outs, out_widths, strict=True):
            if g is None:
                g_2d.append(None)
            else:
                g_flat = g.reshape(n_rows, width)
                if g_flat.dtype != compute_dtype:
                    g_flat = g_flat.to(compute_dtype)
                g_2d.append(g_flat)

        dx_2d: torch.Tensor | None = None
        if needs_x:
            if ctx.use_fp8_bwd and all(g is not None for g in g_2d):
                g_cat = torch.cat(g_2d, dim=-1)  # type: ignore[arg-type]
                g_fp8, sg = quantize_rowwise_fp8(g_cat)
                dx_2d = _scaled_mm_rowwise(
                    g_fp8,
                    sg,
                    w_fp8_col,
                    scale_col,
                    out_dtype=compute_dtype,
                    use_fast_accum=ctx.use_fast_accum,
                )
            else:
                run_indices: list[int] = []

                def _flush_run(indices: list[int]) -> None:
                    nonlocal dx_2d
                    if not indices:
                        return
                    if len(indices) == 1:
                        i0 = indices[0]
                        w_slice = packed_w[offsets[i0] : offsets[i0] + out_widths[i0]]
                        g_slice = g_2d[i0]
                        assert g_slice is not None
                    else:
                        start = offsets[indices[0]]
                        last = indices[-1]
                        end = offsets[last] + out_widths[last]
                        w_slice = packed_w[start:end]
                        g_slice = torch.cat([g_2d[j] for j in indices], dim=-1)  # type: ignore[misc]
                    if dx_2d is None:
                        dx_2d = torch.mm(g_slice, w_slice)
                    else:
                        dx_2d.addmm_(g_slice, w_slice)

                for i, width in enumerate(out_widths):
                    g_i = g_2d[i]
                    if g_i is None:
                        _flush_run(run_indices)
                        run_indices = []
                        continue
                    if width >= in_features:
                        _flush_run(run_indices)
                        run_indices = []
                        w_slice = packed_w[offsets[i] : offsets[i] + width]
                        if dx_2d is None:
                            dx_2d = torch.mm(g_i, w_slice)
                        else:
                            dx_2d.addmm_(g_i, w_slice)
                    else:
                        if run_indices and offsets[run_indices[-1]] + out_widths[run_indices[-1]] != offsets[i]:
                            _flush_run(run_indices)
                            run_indices = []
                        run_indices.append(i)
                _flush_run(run_indices)

        d_a_out: list[torch.Tensor | None] = [None] * n_lora
        d_b_out: list[torch.Tensor | None] = [None] * n_lora

        if n_lora > 0:
            ranks = ctx.ranks
            scalings = ctx.scalings
            b_prescaled = ctx.b_prescaled
            a_dtypes = ctx.a_dtypes
            b_dtypes = ctx.b_dtypes

            need_any_dh = needs_x or any(needs_a)
            if need_any_dh:
                active_dh = [
                    (g_2d[ctx.lora_slots[idx]] is not None and (needs_x or needs_a[idx])) for idx in range(n_lora)
                ]
                if any(active_dh):
                    total_rank = sum(ranks)
                    dh_cat = (
                        torch.empty((n_rows, total_rank), device=packed_w.device, dtype=compute_dtype)
                        if all(active_dh)
                        else torch.zeros((n_rows, total_rank), device=packed_w.device, dtype=compute_dtype)
                    )
                    r_off = 0
                    all_unscaled_same = not any(b_prescaled) and len(set(scalings)) == 1
                    for idx in range(n_lora):
                        rank = ranks[idx]
                        if active_dh[idx]:
                            g_slot = g_2d[ctx.lora_slots[idx]]
                            assert g_slot is not None
                            dh_slice = dh_cat[:, r_off : r_off + rank]
                            torch.mm(g_slot, b_eff[idx], out=dh_slice)
                            if not b_prescaled[idx] and not all_unscaled_same:
                                dh_slice.mul_(scalings[idx])
                        r_off += rank
                    if all_unscaled_same and scalings[0] != 1.0:
                        dh_cat.mul_(scalings[0])

                    if needs_x:
                        if dx_2d is None:
                            dx_2d = torch.mm(dh_cat, w_a_cat)
                        else:
                            dx_2d.addmm_(dh_cat, w_a_cat)
                    if any(needs_a):
                        wants_fp32_a = compute_dtype in _HALF_DTYPES and any(
                            need and dt == torch.float32 for need, dt in zip(needs_a, a_dtypes, strict=True)
                        )
                        dw_a_cat = mm_fp32(dh_cat.t(), x_2d) if wants_fp32_a else torch.mm(dh_cat.t(), x_2d)
                        for idx, (need, dw_a, dt) in enumerate(
                            zip(needs_a, dw_a_cat.split(ranks, dim=0), a_dtypes, strict=True)
                        ):
                            if need and active_dh[idx]:
                                d_a_out[idx] = dw_a if dw_a.dtype == dt else dw_a.to(dt)

            if any(needs_b):
                r_off = 0
                for idx in range(n_lora):
                    rank = ranks[idx]
                    if needs_b[idx]:
                        slot = ctx.lora_slots[idx]
                        g_slot = g_2d[slot]
                        if g_slot is not None:
                            h_l = h_cat[:, r_off : r_off + rank]
                            dt = b_dtypes[idx]
                            if dt == torch.float32 and compute_dtype in _HALF_DTYPES:
                                d_b = mm_fp32(g_slot.t(), h_l)
                                if scalings[idx] != 1.0:
                                    d_b.mul_(scalings[idx])
                            else:
                                d_b = torch.mm(g_slot.t(), h_l)
                                if scalings[idx] != 1.0:
                                    d_b.mul_(scalings[idx])
                                if d_b.dtype != dt:
                                    d_b = d_b.to(dt)
                            d_b_out[idx] = d_b
                    r_off += rank

        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        return (dx, None, None, None, None, None, None, None, None, None, None, *d_a_out, *d_b_out)


def sm90_fp8_frozen_lora_linear(
    owner: object,
    x: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
    *,
    cached_ab: tuple[torch.Tensor, torch.Tensor, bool] | None = None,
    bwd_mode: str = "fp8",
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Direct entrypoint for pre-quantized frozen-base Fast-Accum FP8 LoRA linear (SM90 CUDA or CPU sim)."""
    mode = bwd_mode if bwd_mode in _VALID_BWD_MODES else "fp8"
    fast_accum = sm90_fp8_lora_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    frozen = get_or_quantize_frozen_weight(owner, base_w, need_col=(mode == "fp8"))
    if frozen is None:
        raise ValueError("base_w must be a frozen 2D non-DTensor weight for sm90_fp8_frozen_lora_linear")
    return _Sm90Fp8FrozenLoraLinear.apply(
        x,
        base_w,
        frozen.w_fp8_row,
        frozen.scale_row,
        frozen.w_fp8_col if mode == "fp8" else None,
        frozen.scale_col if mode == "fp8" else None,
        lora_a_w,
        lora_b_w,
        scaling,
        cached_ab,
        fast_accum,
    )


def sm90_fp8_packed_frozen_linear_group(
    owner: object,
    x: torch.Tensor,
    packed_w: torch.Tensor,
    out_widths: tuple[int, ...],
    lora_slots: tuple[int, ...],
    scalings: tuple[float, ...],
    cached_lora: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]] | None,
    *lora_ab_weights: torch.Tensor,
    bwd_mode: str = "fp8",
    use_fast_accum: bool | None = None,
) -> tuple[torch.Tensor, ...]:
    """Direct entrypoint for pre-quantized frozen-base Fast-Accum FP8 packed linear group (SM90 CUDA or CPU sim)."""
    mode = bwd_mode if bwd_mode in _VALID_BWD_MODES else "fp8"
    fast_accum = sm90_fp8_lora_fast_accum() if use_fast_accum is None else bool(use_fast_accum)
    frozen = get_or_quantize_frozen_weight(owner, packed_w, need_col=(mode == "fp8"))
    if frozen is None:
        raise ValueError("packed_w must be a frozen 2D non-DTensor weight for sm90_fp8_packed_frozen_linear_group")
    return _Sm90Fp8PackedFrozenLinearGroup.apply(
        x,
        packed_w,
        frozen.w_fp8_row,
        frozen.scale_row,
        frozen.w_fp8_col if mode == "fp8" else None,
        frozen.scale_col if mode == "fp8" else None,
        out_widths,
        lora_slots,
        scalings,
        cached_lora,
        fast_accum,
        *lora_ab_weights,
    )


def try_sm90_fp8_frozen_lora_linear(
    module: nn.Module,
    x: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
    cached_ab: tuple[torch.Tensor, torch.Tensor, bool] | None = None,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    keep_first_layers: int = DEFAULT_KEEP_FIRST_LAYERS,
    keep_last_layers: int = DEFAULT_KEEP_LAST_LAYERS,
) -> torch.Tensor | None:
    """Fail-closed SM90 pre-quantized frozen-base FP8 LoRA dispatch for a single LoRA linear.

    Returns ``None`` unless ``HALO_SM90_FP8_LORA=1``, ``layer_idx`` is an interior layer in
    ``[keep_first, num_layers - keep_last - 1]``, ``base_w`` is frozen, the device is SM90+ with
    BF16 inputs, flattened tokens meet ``HALO_SM90_FP8_LORA_MIN_TOKENS``, and ``(M, K, N)`` are
    16-aligned.
    """
    resolved = resolve_sm90_fp8_frozen_weight(
        module,
        base_w,
        x,
        layer_idx=layer_idx,
        num_layers=num_layers,
        keep_first_layers=keep_first_layers,
        keep_last_layers=keep_last_layers,
    )
    if resolved is None:
        return None
    frozen, use_fp8_bwd, use_fast_accum = resolved
    return _Sm90Fp8FrozenLoraLinear.apply(
        x,
        base_w,
        frozen.w_fp8_row,
        frozen.scale_row,
        frozen.w_fp8_col if use_fp8_bwd else None,
        frozen.scale_col if use_fp8_bwd else None,
        lora_a_w,
        lora_b_w,
        scaling,
        cached_ab,
        use_fast_accum,
    )


def try_sm90_fp8_packed_frozen_linear_group(
    owner: object,
    x: torch.Tensor,
    packed_w: torch.Tensor,
    out_widths: tuple[int, ...],
    lora_slots: tuple[int, ...],
    scalings: tuple[float, ...],
    cached_lora: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]] | None,
    *lora_ab_weights: torch.Tensor,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    keep_first_layers: int = DEFAULT_KEEP_FIRST_LAYERS,
    keep_last_layers: int = DEFAULT_KEEP_LAST_LAYERS,
) -> tuple[torch.Tensor, ...] | None:
    """Fail-closed SM90 pre-quantized frozen-base FP8 dispatch for a packed sibling linear group."""
    resolved = resolve_sm90_fp8_frozen_weight(
        owner,
        packed_w,
        x,
        layer_idx=layer_idx,
        num_layers=num_layers,
        keep_first_layers=keep_first_layers,
        keep_last_layers=keep_last_layers,
    )
    if resolved is None:
        return None
    frozen, use_fp8_bwd, use_fast_accum = resolved
    return _Sm90Fp8PackedFrozenLinearGroup.apply(
        x,
        packed_w,
        frozen.w_fp8_row,
        frozen.scale_row,
        frozen.w_fp8_col if use_fp8_bwd else None,
        frozen.scale_col if use_fp8_bwd else None,
        out_widths,
        lora_slots,
        scalings,
        cached_lora,
        use_fast_accum,
        *lora_ab_weights,
    )


__all__ = [
    "DEFAULT_KEEP_FIRST_LAYERS",
    "DEFAULT_KEEP_LAST_LAYERS",
    "DEFAULT_MIN_TOKENS",
    "FrozenFp8Weight",
    "get_or_quantize_frozen_weight",
    "is_eligible_lora_layer",
    "quantize_rowwise_fp8",
    "resolve_sm90_fp8_frozen_weight",
    "sm90_fp8_frozen_base_mm",
    "sm90_fp8_frozen_lora_linear",
    "sm90_fp8_lora_backward_mode",
    "sm90_fp8_lora_enabled",
    "sm90_fp8_lora_fast_accum",
    "sm90_fp8_lora_min_tokens",
    "sm90_fp8_packed_frozen_linear_group",
    "stamp_decoder_layer_indices",
    "supports_sm90_fp8_lora",
    "try_sm90_fp8_frozen_lora_linear",
    "try_sm90_fp8_packed_frozen_linear_group",
    "warm_sm90_fp8_lora_kernels",
]
