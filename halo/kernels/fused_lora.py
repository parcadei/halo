"""Zero-cast fused LoRA linear and packed multi-projection LoRA for PEFT ``LoraLinear`` modules.

Keeps activations and dropout in the base compute dtype, casts only low-rank adapter weights, folds LoRA additions into
cuBLAS ``addmm`` epilogues, packs sibling frozen base weights into contiguous storage with zero extra VRAM (preserving
exact ``state_dict`` views), and fuses stateless Philox4x32-10 dropout directly into the low-rank ``A`` forward,
``dW_A`` backward, and in-place ``dX`` backward Triton kernels so full-width ``x_drop`` and dropout mask buffers are
never materialized. Transparently falls back on unsupported adapters, DTensors, unfrozen weights, or hooks."""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:  # pragma: no cover - CPU-only hosts without PEFT
    _PeftLoraLinear = None

_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LORA_LINEAR_TYPES: tuple[type, ...] = (_PeftLoraLinear,) if _PeftLoraLinear is not None else ()
_NULL_CTX = contextlib.nullcontext()
_FAST_CACHE_ATTR = "_halo_lora_fast_cache"
_PHILOX_BLOCK_M = 64
_PHILOX_BLOCK_K = 64
_PHILOX_MAX_BLOCK_R = 64
_PHILOX_MIN_BLOCK_R = 16
# Guard counter = m * ceil(K / 4) + q from int32 overflow even across padded boundary tiles.
_MAX_PHILOX_QUAD_ELEMS = 0x7FFFFFFF


class _PackedBaseCache:
    """Holds the contiguous packed base weight/bias tensor and pointer metadata for sibling frozen projections.
    Returns ``None`` under ``deepcopy`` so copying a model never duplicates packed storage."""

    __slots__ = ("packed_w", "packed_b", "base_ids", "out_widths", "w_ptrs", "b_ptrs", "in_features")

    def __init__(
        self,
        packed_w: torch.Tensor,
        packed_b: torch.Tensor | None,
        base_ids: tuple[int, ...],
        out_widths: tuple[int, ...],
        w_ptrs: tuple[int, ...],
        b_ptrs: tuple[int, ...] | None,
        in_features: int,
    ) -> None:
        self.packed_w = packed_w
        self.packed_b = packed_b
        self.base_ids = base_ids
        self.out_widths = out_widths
        self.w_ptrs = w_ptrs
        self.b_ptrs = b_ptrs
        self.in_features = in_features

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


def _no_autocast(device_type: str):
    if device_type in ("cuda", "cpu") and torch.is_autocast_enabled(device_type):
        return torch.autocast(device_type=device_type, enabled=False)
    return _NULL_CTX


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
    if type(module) not in _LORA_LINEAR_TYPES:
        return None
    if (
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
        or "forward" in module.__dict__
    ):
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    if getattr(module, "fan_in_fan_out", False):
        return None

    active_adapters = getattr(module, "active_adapters", ())
    if len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    merged_adapters = getattr(module, "merged_adapters", ())
    if merged_adapters and adapter in merged_adapters:
        return None
    lora_variant = getattr(module, "lora_variant", None)
    if lora_variant and adapter in lora_variant:
        return None
    lora_mag = getattr(module, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return None

    # Fast-path structural cache: skips repeated ModuleDict/type/shape lookups once validated, while still verifying
    # all dynamic flags, parameter identities, hooks, and input tensor invariants on every call.
    cache = getattr(module, _FAST_CACHE_ATTR, None)
    if cache is not None and cache[0] == adapter:
        _, base_layer, lora_a, lora_b, dropout, is_dropout_mod, scaling, in_features, out_features, rank = cache
        base_w = base_layer.weight
        base_b = base_layer.bias
        a_w = lora_a.weight
        b_w = lora_b.weight
        if (
            getattr(module, "base_layer", None) is base_layer
            and module.lora_A._modules.get(adapter) is lora_a
            and module.lora_B._modules.get(adapter) is lora_b
            and module.lora_dropout._modules.get(adapter) is dropout
            and module.scaling.get(adapter) == scaling
            and not (
                base_layer._forward_pre_hooks
                or base_layer._forward_hooks
                or base_layer._backward_pre_hooks
                or base_layer._backward_hooks
                or "forward" in base_layer.__dict__
                or lora_a._forward_pre_hooks
                or lora_a._forward_hooks
                or lora_a._backward_pre_hooks
                or lora_a._backward_hooks
                or "forward" in lora_a.__dict__
                or lora_b._forward_pre_hooks
                or lora_b._forward_hooks
                or lora_b._backward_pre_hooks
                or lora_b._backward_hooks
                or "forward" in lora_b.__dict__
                or dropout._forward_pre_hooks
                or dropout._forward_hooks
                or dropout._backward_pre_hooks
                or dropout._backward_hooks
                or "forward" in dropout.__dict__
            )
            and not base_w.requires_grad
            and (base_b is None or (not base_b.requires_grad and not hasattr(base_b, "to_local")))
            and lora_a.bias is None
            and lora_b.bias is None
            and not hasattr(x, "to_local")
            and not hasattr(base_w, "to_local")
            and not hasattr(a_w, "to_local")
            and not hasattr(b_w, "to_local")
            and x.ndim >= 2
            and x.shape[-1] == in_features
            and base_w.shape == (out_features, in_features)
            and a_w.shape == (rank, in_features)
            and b_w.shape == (out_features, rank)
            and x.dtype in _FUSED_DTYPES
            and base_w.device == x.device
            and (base_b is None or (base_b.device == x.device and base_b.dtype in _FUSED_DTYPES))
            and a_w.device == x.device
            and b_w.device == x.device
            and a_w.dtype in _FUSED_DTYPES
            and b_w.dtype in _FUSED_DTYPES
            and (x.is_cuda or x.dtype == base_w.dtype)
        ):
            if is_dropout_mod:
                dropout_p = float(dropout.p)
                if not 0.0 <= dropout_p < 1.0:
                    return None
                drop_training = bool(dropout.training)
            else:
                dropout_p = 0.0
                drop_training = False
            compute_dtype = _resolve_compute_dtype(x, base_w)
            if compute_dtype is None:
                return None
            return base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, compute_dtype
        setattr(module, _FAST_CACHE_ATTR, None)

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
        is_dropout_mod = False
        dropout_p = 0.0
        drop_training = False
    elif type(dropout) is nn.Dropout:
        is_dropout_mod = True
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

    scaling = float(scaling_map[adapter])
    if getattr(module, "base_layer", None) is base_layer and isinstance(lora_a_map, nn.ModuleDict):
        setattr(
            module,
            _FAST_CACHE_ATTR,
            (adapter, base_layer, lora_a, lora_b, dropout, is_dropout_mod, scaling, in_features, out_features, rank),
        )
    return base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, compute_dtype


def _resolve_frozen_plain_linear(module: nn.Module, x: torch.Tensor) -> tuple[nn.Linear, torch.dtype] | None:
    if type(module) is not nn.Linear or "forward" in module.__dict__ or _has_module_hooks(module):
        return None
    w = module.weight
    b = module.bias
    if (
        w.requires_grad
        or type(w) is not nn.Parameter
        or hasattr(w, "to_local")
        or hasattr(x, "to_local")
        or (b is not None and (b.requires_grad or type(b) is not nn.Parameter or hasattr(b, "to_local")))
    ):
        return None
    if (
        x.ndim < 2
        or x.dtype not in _FUSED_DTYPES
        or w.device != x.device
        or w.dtype not in _FUSED_DTYPES
        or (b is not None and (b.device != x.device or b.dtype not in _FUSED_DTYPES))
        or (not x.is_cuda and x.dtype != w.dtype)
        or w.ndim != 2
        or x.shape[-1] != w.shape[1]
    ):
        return None
    compute_dtype = _resolve_compute_dtype(x, w)
    if compute_dtype is None:
        return None
    return module, compute_dtype


def _sample_philox_seed(device: torch.device) -> int:
    """Draw a 31-bit Philox seed on CPU with zero GPU synchronization. Because ``torch.utils.checkpoint`` saves and
    restores the CPU RNG state alongside CUDA RNG state, recompute draws the exact same seed as the first pass."""
    seed = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64, device="cpu").item())
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if dev_idx < len(torch.cuda.default_generators):
            seed = (seed ^ (int(torch.cuda.default_generators[dev_idx].initial_seed()) & 0x7FFFFFFF)) & 0x7FFFFFFF
    return seed


def _can_use_triton_philox(x_2d: torch.Tensor) -> bool:
    if triton is None or not x_2d.is_cuda or x_2d.dtype not in _FUSED_DTYPES:
        return False
    n_rows, in_features = x_2d.shape
    if n_rows <= 0 or in_features <= 0:
        return False
    k_quad_stride = (in_features + 3) // 4
    padded_rows = n_rows + _PHILOX_BLOCK_M
    padded_quads = k_quad_stride + (_PHILOX_BLOCK_K // 4)
    return padded_rows * padded_quads <= _MAX_PHILOX_QUAD_ELEMS


def _philox_block_r(rank: int) -> int:
    if rank <= _PHILOX_MIN_BLOCK_R:
        return _PHILOX_MIN_BLOCK_R
    if rank >= _PHILOX_MAX_BLOCK_R:
        return _PHILOX_MAX_BLOCK_R
    return 1 << (rank - 1).bit_length()


def _choose_fwd_split_k(n_rows: int, in_features: int) -> int:
    """Split K so H200's 132 SMs receive >= 256 CTAs (>= 512 on wide down_proj) with >= 8 K-tiles per CTA."""
    m_blocks = (n_rows + _PHILOX_BLOCK_M - 1) // _PHILOX_BLOCK_M
    k_blocks = (in_features + _PHILOX_BLOCK_K - 1) // _PHILOX_BLOCK_K
    if m_blocks >= 192 or k_blocks < 16:
        return 1
    target_ctas = 512 if k_blocks >= 256 else 256
    target = (target_ctas + m_blocks - 1) // m_blocks
    max_splits = min(8, k_blocks // 8)
    return max(1, min(target, max_splits))


def _choose_bwd_split_m(n_rows: int, in_features: int) -> int:
    """Split M for ``dW_A`` when ``cdiv(K, 64)`` alone under-fills the GPU; wide ``down_proj`` needs no split."""
    k_blocks = (in_features + _PHILOX_BLOCK_K - 1) // _PHILOX_BLOCK_K
    m_blocks = (n_rows + _PHILOX_BLOCK_M - 1) // _PHILOX_BLOCK_M
    if k_blocks >= 256 or m_blocks < 16:
        return 1
    target = (256 + k_blocks - 1) // k_blocks
    max_splits = min(8, m_blocks // 8)
    return max(1, min(target, max_splits))


if triton is not None:

    @triton.jit
    def _philox_keep_mask(
        m0,
        k0,
        k_quad_stride,
        seed,
        dropout_p,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Stateless Philox4x32-10 keep mask over a ``[BLOCK_M, BLOCK_K]`` tile using 1 Philox call per 4 elements."""
        QUARTER_K: tl.constexpr = BLOCK_K // 4
        idx_1d = tl.arange(0, BLOCK_M * QUARTER_K)
        m_1d = m0 + (idx_1d // QUARTER_K)
        q_1d = (k0 // 4) + (idx_1d % QUARTER_K)
        counter_1d = (m_1d * k_quad_stride + q_1d).to(tl.int32)
        r0, r1, r2, r3 = tl.randint4x(seed, counter_1d)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BLOCK_M, BLOCK_K)).to(tl.uint32, bitcast=True)
        # Top 24 bits -> exact uniform float32 in [0.0, 1.0) (scale = 2^-24).
        u = (bits >> 8).to(tl.float32) * 5.960464477539063e-08
        return u >= dropout_p

    @triton.jit
    def _apply_philox_dropout(
        x_tile,
        m0,
        k0,
        k_quad_stride,
        seed,
        dropout_p,
        inv_keep,
        DO_DROP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        if DO_DROP:
            keep = _philox_keep_mask(m0, k0, k_quad_stride, seed, dropout_p, BLOCK_M, BLOCK_K)
            return tl.where(keep, x_tile.to(tl.float32) * inv_keep, 0.0).to(x_tile.dtype)
        return x_tile

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "k_quad_stride",
            "rank",
            "n_splits",
            "seed0",
            "seed1",
            "seed2",
            "p0",
            "p1",
            "p2",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
        ]
    )
    def _fused_dropout_lora_a_fwd_kernel(
        x_ptr,
        a0_ptr,
        a1_ptr,
        a2_ptr,
        out0_ptr,
        out1_ptr,
        out2_ptr,
        n_rows,
        in_features,
        k_quad_stride,
        rank,
        n_splits,
        seed0,
        seed1,
        seed2,
        p0,
        p1,
        p2,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        N_BRANCHES: tl.constexpr,
        DO_DROP0: tl.constexpr,
        DO_DROP1: tl.constexpr,
        DO_DROP2: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused stateless-Philox dropout + LoRA-A projection reading ``x`` once across 1, 2, or 3 sibling branches."""
        pid_m = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)

        m0 = pid_m * BLOCK_M
        m_offs = m0 + tl.arange(0, BLOCK_M)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        m_mask = m_offs < n_rows
        r_mask = r_offs < rank
        m_i64 = m_offs.to(tl.int64)
        r_i64 = r_offs.to(tl.int64)
        m_row_i64 = m_i64 * in_features
        r_row_i64 = r_i64 * in_features

        k_tiles = tl.cdiv(in_features, BLOCK_K)
        tiles_per_split = tl.cdiv(k_tiles, n_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, k_tiles)
        k_base = tl.arange(0, BLOCK_K)

        out_base_i64 = (pid_s.to(tl.int64) * n_rows if SPLIT_K else 0) + m_i64[:, None]
        out_offs = out_base_i64 * rank + r_i64[None, :]
        out_mask = m_mask[:, None] & r_mask[None, :]

        if N_BRANCHES == 1:
            acc0 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                k0 = tile * BLOCK_K
                k_offs = k0 + k_base
                k_mask = k_offs < in_features
                k_i64 = k_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_row_i64[:, None] + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                a0_tile = tl.load(
                    a0_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(x0, tl.trans(a0_tile), acc0, input_precision="ieee")
            tl.store(out0_ptr + out_offs, acc0.to(out0_ptr.dtype.element_ty), mask=out_mask)
        elif N_BRANCHES == 2:
            acc0 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                k0 = tile * BLOCK_K
                k_offs = k0 + k_base
                k_mask = k_offs < in_features
                k_i64 = k_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_row_i64[:, None] + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                a0_tile = tl.load(
                    a0_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(x0, tl.trans(a0_tile), acc0, input_precision="ieee")
                x1 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed1, p1, inv_keep1, DO_DROP1, BLOCK_M, BLOCK_K
                )
                a1_tile = tl.load(
                    a1_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(x1, tl.trans(a1_tile), acc1, input_precision="ieee")
            tl.store(out0_ptr + out_offs, acc0.to(out0_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out1_ptr + out_offs, acc1.to(out1_ptr.dtype.element_ty), mask=out_mask)
        else:
            acc0 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                k0 = tile * BLOCK_K
                k_offs = k0 + k_base
                k_mask = k_offs < in_features
                k_i64 = k_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_row_i64[:, None] + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                a0_tile = tl.load(
                    a0_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(x0, tl.trans(a0_tile), acc0, input_precision="ieee")
                x1 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed1, p1, inv_keep1, DO_DROP1, BLOCK_M, BLOCK_K
                )
                a1_tile = tl.load(
                    a1_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(x1, tl.trans(a1_tile), acc1, input_precision="ieee")
                x2 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed2, p2, inv_keep2, DO_DROP2, BLOCK_M, BLOCK_K
                )
                a2_tile = tl.load(
                    a2_ptr + r_row_i64[:, None] + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc2 = tl.dot(x2, tl.trans(a2_tile), acc2, input_precision="ieee")
            tl.store(out0_ptr + out_offs, acc0.to(out0_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out1_ptr + out_offs, acc1.to(out1_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out2_ptr + out_offs, acc2.to(out2_ptr.dtype.element_ty), mask=out_mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "k_quad_stride",
            "rank",
            "n_splits",
            "seed0",
            "seed1",
            "seed2",
            "p0",
            "p1",
            "p2",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "scaling0",
            "scaling1",
            "scaling2",
        ]
    )
    def _fused_dropout_lora_a_bwd_dwa_kernel(
        x_ptr,
        dh0_ptr,
        dh1_ptr,
        dh2_ptr,
        out0_ptr,
        out1_ptr,
        out2_ptr,
        n_rows,
        in_features,
        k_quad_stride,
        rank,
        n_splits,
        seed0,
        seed1,
        seed2,
        p0,
        p1,
        p2,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        scaling0,
        scaling1,
        scaling2,
        N_BRANCHES: tl.constexpr,
        DO_DROP0: tl.constexpr,
        DO_DROP1: tl.constexpr,
        DO_DROP2: tl.constexpr,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused ``dW_A = scaling * d_h^T @ dropout(x, seed, p)`` reading ``x`` once across 1, 2, or 3 branches."""
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)

        k0 = pid_k * BLOCK_K
        k_offs = k0 + tl.arange(0, BLOCK_K)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        k_mask = k_offs < in_features
        r_mask = r_offs < rank
        k_i64 = k_offs.to(tl.int64)
        r_i64 = r_offs.to(tl.int64)

        m_tiles = tl.cdiv(n_rows, BLOCK_M)
        tiles_per_split = tl.cdiv(m_tiles, n_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, m_tiles)
        m_base = tl.arange(0, BLOCK_M)

        out_row_i64 = (pid_s.to(tl.int64) * rank if SPLIT_M else 0) + r_i64[:, None]
        out_offs = out_row_i64 * in_features + k_i64[None, :]
        out_mask = r_mask[:, None] & k_mask[None, :]

        if N_BRANCHES == 1:
            acc0 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                m0 = tile * BLOCK_M
                m_offs = m0 + m_base
                m_mask = m_offs < n_rows
                m_i64 = m_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_i64[:, None] * in_features + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                dh0 = tl.load(
                    dh0_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(tl.trans(dh0), x0, acc0, input_precision="ieee")
            tl.store(out0_ptr + out_offs, (acc0 * scaling0).to(out0_ptr.dtype.element_ty), mask=out_mask)
        elif N_BRANCHES == 2:
            acc0 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                m0 = tile * BLOCK_M
                m_offs = m0 + m_base
                m_mask = m_offs < n_rows
                m_i64 = m_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_i64[:, None] * in_features + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                dh0 = tl.load(
                    dh0_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(tl.trans(dh0), x0, acc0, input_precision="ieee")
                x1 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed1, p1, inv_keep1, DO_DROP1, BLOCK_M, BLOCK_K
                )
                dh1 = tl.load(
                    dh1_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(tl.trans(dh1), x1, acc1, input_precision="ieee")
            tl.store(out0_ptr + out_offs, (acc0 * scaling0).to(out0_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out1_ptr + out_offs, (acc1 * scaling1).to(out1_ptr.dtype.element_ty), mask=out_mask)
        else:
            acc0 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
            for tile in range(start_tile, end_tile):
                m0 = tile * BLOCK_M
                m_offs = m0 + m_base
                m_mask = m_offs < n_rows
                m_i64 = m_offs.to(tl.int64)
                x_tile = tl.load(
                    x_ptr + m_i64[:, None] * in_features + k_i64[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x0 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed0, p0, inv_keep0, DO_DROP0, BLOCK_M, BLOCK_K
                )
                dh0 = tl.load(
                    dh0_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc0 = tl.dot(tl.trans(dh0), x0, acc0, input_precision="ieee")
                x1 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed1, p1, inv_keep1, DO_DROP1, BLOCK_M, BLOCK_K
                )
                dh1 = tl.load(
                    dh1_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(tl.trans(dh1), x1, acc1, input_precision="ieee")
                x2 = _apply_philox_dropout(
                    x_tile, m0, k0, k_quad_stride, seed2, p2, inv_keep2, DO_DROP2, BLOCK_M, BLOCK_K
                )
                dh2 = tl.load(
                    dh2_ptr + m_i64[:, None] * rank + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc2 = tl.dot(tl.trans(dh2), x2, acc2, input_precision="ieee")
            tl.store(out0_ptr + out_offs, (acc0 * scaling0).to(out0_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out1_ptr + out_offs, (acc1 * scaling1).to(out1_ptr.dtype.element_ty), mask=out_mask)
            tl.store(out2_ptr + out_offs, (acc2 * scaling2).to(out2_ptr.dtype.element_ty), mask=out_mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "k_quad_stride",
            "rank0",
            "rank1",
            "rank2",
            "seed0",
            "seed1",
            "seed2",
            "p0",
            "p1",
            "p2",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
        ]
    )
    def _fused_dropout_lora_dx_add_kernel(
        dx_ptr,
        dh0_ptr,
        a0_ptr,
        dh1_ptr,
        a1_ptr,
        dh2_ptr,
        a2_ptr,
        n_rows,
        in_features,
        k_quad_stride,
        rank0,
        rank1,
        rank2,
        seed0,
        seed1,
        seed2,
        p0,
        p1,
        p2,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        N_BRANCHES: tl.constexpr,
        DO_DROP0: tl.constexpr,
        DO_DROP1: tl.constexpr,
        DO_DROP2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """In-place ``dX += sum_b masked_scale(d_h_b @ A_b, seed_b, p_b, eff_scale_b)`` in one HBM pass over ``dX``."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        m_offs = m0 + tl.arange(0, BLOCK_M)
        k0 = pid_k * BLOCK_K
        k_offs = k0 + tl.arange(0, BLOCK_K)
        m_mask = m_offs < n_rows
        k_mask = k_offs < in_features
        mk_mask = m_mask[:, None] & k_mask[None, :]
        m_i64 = m_offs.to(tl.int64)
        k_i64 = k_offs.to(tl.int64)
        r_base = tl.arange(0, BLOCK_R)

        dx_ptrs = dx_ptr + m_i64[:, None] * in_features + k_i64[None, :]
        dx_acc = tl.load(dx_ptrs, mask=mk_mask, other=0.0).to(tl.float32)

        lora0 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for r0 in range(0, rank0, BLOCK_R):
            r_offs = r0 + r_base
            r_mask = r_offs < rank0
            r_i64 = r_offs.to(tl.int64)
            dh_tile = tl.load(
                dh0_ptr + m_i64[:, None] * rank0 + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            a_tile = tl.load(
                a0_ptr + r_i64[:, None] * in_features + k_i64[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            lora0 = tl.dot(dh_tile, a_tile, lora0, input_precision="ieee")
        if DO_DROP0:
            keep0 = _philox_keep_mask(m0, k0, k_quad_stride, seed0, p0, BLOCK_M, BLOCK_K)
            dx_acc += tl.where(keep0, lora0 * eff_scale0, 0.0)
        else:
            dx_acc += lora0 * eff_scale0

        if N_BRANCHES >= 2:
            lora1 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            for r0 in range(0, rank1, BLOCK_R):
                r_offs = r0 + r_base
                r_mask = r_offs < rank1
                r_i64 = r_offs.to(tl.int64)
                dh_tile = tl.load(
                    dh1_ptr + m_i64[:, None] * rank1 + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                a_tile = tl.load(
                    a1_ptr + r_i64[:, None] * in_features + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                lora1 = tl.dot(dh_tile, a_tile, lora1, input_precision="ieee")
            if DO_DROP1:
                keep1 = _philox_keep_mask(m0, k0, k_quad_stride, seed1, p1, BLOCK_M, BLOCK_K)
                dx_acc += tl.where(keep1, lora1 * eff_scale1, 0.0)
            else:
                dx_acc += lora1 * eff_scale1

        if N_BRANCHES >= 3:
            lora2 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            for r0 in range(0, rank2, BLOCK_R):
                r_offs = r0 + r_base
                r_mask = r_offs < rank2
                r_i64 = r_offs.to(tl.int64)
                dh_tile = tl.load(
                    dh2_ptr + m_i64[:, None] * rank2 + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                a_tile = tl.load(
                    a2_ptr + r_i64[:, None] * in_features + k_i64[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                lora2 = tl.dot(dh_tile, a_tile, lora2, input_precision="ieee")
            if DO_DROP2:
                keep2 = _philox_keep_mask(m0, k0, k_quad_stride, seed2, p2, BLOCK_M, BLOCK_K)
                dx_acc += tl.where(keep2, lora2 * eff_scale2, 0.0)
            else:
                dx_acc += lora2 * eff_scale2

        tl.store(dx_ptrs, dx_acc.to(dx_ptr.dtype.element_ty), mask=mk_mask)


def _triton_dropout_lora_a_fwd_group(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    seeds: list[int],
    drop_ps: list[float],
    do_drops: list[bool],
) -> list[torch.Tensor]:
    """Launch 1/2/3-branch fused Philox-dropout + LoRA-A forward kernel for branches sharing ``x_2d`` and ``rank``."""
    n_branches = len(a_cs)
    assert 1 <= n_branches <= 3
    n_rows, in_features = x_2d.shape
    rank = a_cs[0].shape[0]
    k_quad_stride = (in_features + 3) // 4
    block_r = _philox_block_r(rank)
    n_splits = _choose_fwd_split_k(n_rows, in_features)
    split_k = n_splits > 1
    out_dtype = torch.float32 if split_k else x_2d.dtype
    out_shape = (n_splits, n_rows, rank) if split_k else (n_rows, rank)
    outs = [torch.empty(out_shape, device=x_2d.device, dtype=out_dtype) for _ in range(n_branches)]

    a0 = a_cs[0].contiguous()
    a1 = a_cs[1].contiguous() if n_branches >= 2 else a0
    a2 = a_cs[2].contiguous() if n_branches >= 3 else a0
    o0 = outs[0]
    o1 = outs[1] if n_branches >= 2 else o0
    o2 = outs[2] if n_branches >= 3 else o0

    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    p0 = drop_ps[0] if do_drops[0] else 0.0
    p1 = drop_ps[1] if (n_branches >= 2 and do_drops[1]) else 0.0
    p2 = drop_ps[2] if (n_branches >= 3 and do_drops[2]) else 0.0
    ik0 = (1.0 / (1.0 - p0)) if p0 > 0.0 else 1.0
    ik1 = (1.0 / (1.0 - p1)) if p1 > 0.0 else 1.0
    ik2 = (1.0 / (1.0 - p2)) if p2 > 0.0 else 1.0

    grid = (triton.cdiv(n_rows, _PHILOX_BLOCK_M), n_splits, triton.cdiv(rank, block_r))
    num_warps = 8 if n_branches == 3 else 4
    _fused_dropout_lora_a_fwd_kernel[grid](
        x_2d,
        a0,
        a1,
        a2,
        o0,
        o1,
        o2,
        n_rows,
        in_features,
        k_quad_stride,
        rank,
        n_splits,
        s0,
        s1,
        s2,
        p0,
        p1,
        p2,
        ik0,
        ik1,
        ik2,
        N_BRANCHES=n_branches,
        DO_DROP0=do_drops[0],
        DO_DROP1=do_drops[1] if n_branches >= 2 else False,
        DO_DROP2=do_drops[2] if n_branches >= 3 else False,
        SPLIT_K=split_k,
        BLOCK_M=_PHILOX_BLOCK_M,
        BLOCK_K=_PHILOX_BLOCK_K,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=3,
    )
    if split_k:
        return [o.sum(dim=0).to(x_2d.dtype) for o in outs]
    return outs


def _triton_dropout_lora_a_bwd_dwa_group(
    x_2d: torch.Tensor,
    d_hs: list[torch.Tensor],
    seeds: list[int],
    drop_ps: list[float],
    do_drops: list[bool],
    scalings: list[float],
    a_dtypes: list[torch.dtype],
) -> list[torch.Tensor]:
    """Launch 1/2/3-branch fused Philox-dropout ``dW_A`` backward kernel for branches sharing ``x_2d`` and ``rank``."""
    n_branches = len(d_hs)
    assert 1 <= n_branches <= 3
    n_rows, in_features = x_2d.shape
    rank = d_hs[0].shape[1]
    k_quad_stride = (in_features + 3) // 4
    block_r = _philox_block_r(rank)
    n_splits = _choose_bwd_split_m(n_rows, in_features)
    split_m = n_splits > 1
    outs = [
        torch.empty(
            (n_splits, rank, in_features) if split_m else (rank, in_features),
            device=x_2d.device,
            dtype=torch.float32 if split_m else a_dtypes[i],
        )
        for i in range(n_branches)
    ]

    dh0 = d_hs[0].contiguous()
    dh1 = d_hs[1].contiguous() if n_branches >= 2 else dh0
    dh2 = d_hs[2].contiguous() if n_branches >= 3 else dh0
    o0 = outs[0]
    o1 = outs[1] if n_branches >= 2 else o0
    o2 = outs[2] if n_branches >= 3 else o0

    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    p0 = drop_ps[0] if do_drops[0] else 0.0
    p1 = drop_ps[1] if (n_branches >= 2 and do_drops[1]) else 0.0
    p2 = drop_ps[2] if (n_branches >= 3 and do_drops[2]) else 0.0
    ik0 = (1.0 / (1.0 - p0)) if p0 > 0.0 else 1.0
    ik1 = (1.0 / (1.0 - p1)) if p1 > 0.0 else 1.0
    ik2 = (1.0 / (1.0 - p2)) if p2 > 0.0 else 1.0
    sc0 = scalings[0]
    sc1 = scalings[1] if n_branches >= 2 else 1.0
    sc2 = scalings[2] if n_branches >= 3 else 1.0

    grid = (triton.cdiv(in_features, _PHILOX_BLOCK_K), n_splits, triton.cdiv(rank, block_r))
    num_warps = 8 if n_branches >= 2 else 4
    _fused_dropout_lora_a_bwd_dwa_kernel[grid](
        x_2d,
        dh0,
        dh1,
        dh2,
        o0,
        o1,
        o2,
        n_rows,
        in_features,
        k_quad_stride,
        rank,
        n_splits,
        s0,
        s1,
        s2,
        p0,
        p1,
        p2,
        ik0,
        ik1,
        ik2,
        sc0,
        sc1,
        sc2,
        N_BRANCHES=n_branches,
        DO_DROP0=do_drops[0],
        DO_DROP1=do_drops[1] if n_branches >= 2 else False,
        DO_DROP2=do_drops[2] if n_branches >= 3 else False,
        SPLIT_M=split_m,
        BLOCK_M=_PHILOX_BLOCK_M,
        BLOCK_K=_PHILOX_BLOCK_K,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=3,
    )
    if split_m:
        return [o.sum(dim=0).to(a_dtypes[i]) for i, o in enumerate(outs)]
    return outs


def _triton_dropout_lora_dx_add_group(
    d_x_2d: torch.Tensor,
    d_hs: list[torch.Tensor],
    a_cs: list[torch.Tensor],
    seeds: list[int],
    drop_ps: list[float],
    do_drops: list[bool],
    scalings: list[float],
) -> None:
    """In-place add 1/2/3 LoRA branches' masked ``d_h @ A`` onto ``d_x_2d`` in a single HBM read+write pass."""
    n_branches = len(d_hs)
    assert 1 <= n_branches <= 3
    n_rows, in_features = d_x_2d.shape
    k_quad_stride = (in_features + 3) // 4
    ranks = [a.shape[0] for a in a_cs]
    block_r = _philox_block_r(max(ranks))

    dh0 = d_hs[0].contiguous()
    a0 = a_cs[0].contiguous()
    dh1 = d_hs[1].contiguous() if n_branches >= 2 else dh0
    a1 = a_cs[1].contiguous() if n_branches >= 2 else a0
    dh2 = d_hs[2].contiguous() if n_branches >= 3 else dh0
    a2 = a_cs[2].contiguous() if n_branches >= 3 else a0

    r0 = ranks[0]
    r1 = ranks[1] if n_branches >= 2 else 0
    r2 = ranks[2] if n_branches >= 3 else 0
    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    p0 = drop_ps[0] if do_drops[0] else 0.0
    p1 = drop_ps[1] if (n_branches >= 2 and do_drops[1]) else 0.0
    p2 = drop_ps[2] if (n_branches >= 3 and do_drops[2]) else 0.0
    es0 = scalings[0] / (1.0 - p0) if p0 > 0.0 else scalings[0]
    es1 = (scalings[1] / (1.0 - p1) if p1 > 0.0 else scalings[1]) if n_branches >= 2 else 0.0
    es2 = (scalings[2] / (1.0 - p2) if p2 > 0.0 else scalings[2]) if n_branches >= 3 else 0.0

    grid = (triton.cdiv(n_rows, _PHILOX_BLOCK_M), triton.cdiv(in_features, _PHILOX_BLOCK_K))
    _fused_dropout_lora_dx_add_kernel[grid](
        d_x_2d,
        dh0,
        a0,
        dh1,
        a1,
        dh2,
        a2,
        n_rows,
        in_features,
        k_quad_stride,
        r0,
        r1,
        r2,
        s0,
        s1,
        s2,
        p0,
        p1,
        p2,
        es0,
        es1,
        es2,
        N_BRANCHES=n_branches,
        DO_DROP0=do_drops[0],
        DO_DROP1=do_drops[1] if n_branches >= 2 else False,
        DO_DROP2=do_drops[2] if n_branches >= 3 else False,
        BLOCK_M=_PHILOX_BLOCK_M,
        BLOCK_K=_PHILOX_BLOCK_K,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=2,
    )


def _as_contiguous_2d(t: torch.Tensor, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    t_c = t if t.dtype == dtype else t.to(dtype)
    if t_c.is_contiguous():
        return t_c.view(rows, cols)
    return t_c.contiguous().view(rows, cols)


def _mm_lora_grad(
    lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, target_dtype: torch.dtype, compute_dtype: torch.dtype
) -> torch.Tensor:
    out = mm_fp32(lhs, rhs) if target_dtype == torch.float32 and compute_dtype != torch.float32 else torch.mm(lhs, rhs)
    if scaling != 1.0:
        out.mul_(scaling)
    if out.dtype != target_dtype:
        out = out.to(target_dtype)
    return out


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
        ctx.philox_seed = -1

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, base_w, lora_a_w, lora_b_w)
            return torch.empty((*orig_shape[:-1], out_features), device=device, dtype=compute_dtype)

        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            base_b_c = (
                None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
            )
            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            out_2d = F.linear(x_2d, base_w_c, base_b_c)

            use_dropout = training and dropout_p > 0.0
            drop_mask: torch.Tensor | None = None
            if use_dropout and _can_use_triton_philox(x_2d):
                seed = _sample_philox_seed(device)
                ctx.philox_seed = seed
                (h,) = _triton_dropout_lora_a_fwd_group(x_2d, [a_c], [seed], [dropout_p], [True])
                x_saved = x_2d
            elif use_dropout:
                keep_p = 1.0 - dropout_p
                if device.type == "cuda":
                    x_drop, drop_mask = torch._fused_dropout(x_2d, keep_p)
                else:
                    drop_mask = (torch.rand(x_2d.shape, device=device, dtype=torch.float32) < keep_p).to(torch.uint8)
                    x_drop = (x_2d.float() * drop_mask.to(torch.float32) * (1.0 / keep_p)).to(compute_dtype)
                h = torch.mm(x_drop, a_c.t())
                x_saved = x_drop
            else:
                h = torch.mm(x_2d, a_c.t())
                x_saved = x_2d

            torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)

        save_x = x_saved if ctx.needs_input_grad[3] else None
        save_h = h if ctx.needs_input_grad[4] else None
        save_mask = drop_mask if (drop_mask is not None and ctx.needs_input_grad[0]) else None
        ctx.save_for_backward(save_x, save_h, save_mask, base_w, lora_a_w, lora_b_w)
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_saved, h, drop_mask, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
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
        n_rows = grad_out.numel() // out_features
        use_philox = ctx.philox_seed >= 0

        with _no_autocast(device.type):
            d_out_2d = _as_contiguous_2d(grad_out, n_rows, out_features, compute_dtype)
            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            d_b: torch.Tensor | None = None
            if needs_b:
                d_b = _mm_lora_grad(d_out_2d.t(), h, scaling, ctx.b_dtype, compute_dtype)

            d_h = torch.mm(d_out_2d, b_c) if (needs_a or needs_x) else None

            d_a: torch.Tensor | None = None
            if needs_a:
                if use_philox:
                    (d_a,) = _triton_dropout_lora_a_bwd_dwa_group(
                        x_saved, [d_h], [ctx.philox_seed], [ctx.dropout_p], [True], [scaling], [ctx.a_dtype]
                    )
                else:
                    d_a = _mm_lora_grad(d_h.t(), x_saved, scaling, ctx.a_dtype, compute_dtype)

            d_x: torch.Tensor | None = None
            if needs_x:
                base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
                if use_philox:
                    d_x_2d = torch.mm(d_out_2d, base_w_c)
                    _triton_dropout_lora_dx_add_group(
                        d_x_2d, [d_h], [a_c], [ctx.philox_seed], [ctx.dropout_p], [True], [scaling]
                    )
                elif drop_mask is not None:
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


def _group_indices_by_rank(indices: list[int], ranks: list[int], max_group: int = 3) -> list[list[int]]:
    """Chunk branch indices into groups of at most ``max_group`` sharing the same LoRA rank."""
    buckets: dict[int, list[int]] = {}
    for idx in indices:
        buckets.setdefault(ranks[idx], []).append(idx)
    groups: list[list[int]] = []
    for bucket in buckets.values():
        for start in range(0, len(bucket), max_group):
            groups.append(bucket[start : start + max_group])
    return groups


class _FusedPackedLinearGroup(torch.autograd.Function):
    """Single-base-GEMM packed forward and backward for 2+ sibling projections sharing an input ``x`` (e.g.
    ``gate_proj + up_proj`` or ``q_proj + k_proj + v_proj + gate_proj``), supporting arbitrary subsets of LoRA and
    plain frozen linear members."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        packed_b: torch.Tensor | None,
        out_widths: tuple[int, ...],
        lora_meta: tuple[tuple[int, int, float, float, bool], ...],  # (out_offset, out_width, scaling, drop_p, train)
        compute_dtype: torch.dtype,
        return_packed: bool,
        *lora_weights: torch.Tensor,  # flat pairs: (a_0, b_0, a_1, b_1, ...)
    ):
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            raise RuntimeError("_FusedPackedLinearGroup requires frozen packed base parameters.")

        orig_shape = x.shape
        in_features = orig_shape[-1]
        total_out = packed_w.shape[0]
        device = x.device
        n_rows = x.numel() // in_features if in_features else 0
        n_lora = len(lora_meta)

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.compute_dtype = compute_dtype
        ctx.out_widths = out_widths
        ctx.lora_meta = lora_meta
        ctx.return_packed = return_packed
        ctx.empty = n_rows == 0
        ctx.a_dtypes = tuple(lora_weights[2 * j].dtype for j in range(n_lora))
        ctx.b_dtypes = tuple(lora_weights[2 * j + 1].dtype for j in range(n_lora))
        ctx.philox_seeds = (-1,) * n_lora

        if n_rows == 0:
            empty_out = torch.empty((*orig_shape[:-1], total_out), device=device, dtype=compute_dtype)
            ctx.save_for_backward(packed_w, *lora_weights)
            if return_packed:
                return empty_out
            slices = []
            off = 0
            for width in out_widths:
                slices.append(empty_out[..., off : off + width])
                off += width
            return tuple(slices)

        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
            packed_b_c = (
                None
                if packed_b is None
                else (packed_b if packed_b.dtype == compute_dtype else packed_b.to(compute_dtype))
            )

            # One fat Hopper WGMMA base projection across all sibling outputs.
            out_2d = F.linear(x_2d, packed_w_c, packed_b_c)

            a_cs = [
                lora_weights[2 * j]
                if lora_weights[2 * j].dtype == compute_dtype
                else lora_weights[2 * j].to(compute_dtype)
                for j in range(n_lora)
            ]
            b_cs = [
                lora_weights[2 * j + 1]
                if lora_weights[2 * j + 1].dtype == compute_dtype
                else lora_weights[2 * j + 1].to(compute_dtype)
                for j in range(n_lora)
            ]
            do_drops = [bool(meta[4] and meta[3] > 0.0) for meta in lora_meta]
            any_drop = any(do_drops)
            use_triton_philox = any_drop and _can_use_triton_philox(x_2d)

            h_list: list[torch.Tensor] = [None] * n_lora  # type: ignore[list-item]
            x_drop_list: list[torch.Tensor | None] = [None] * n_lora
            mask_list: list[torch.Tensor | None] = [None] * n_lora
            seeds = [-1] * n_lora

            if n_lora > 0:
                if use_triton_philox:
                    ranks = [a.shape[0] for a in a_cs]
                    for j in range(n_lora):
                        if do_drops[j]:
                            seeds[j] = _sample_philox_seed(device)
                    for grp in _group_indices_by_rank(list(range(n_lora)), ranks, max_group=3):
                        grp_hs = _triton_dropout_lora_a_fwd_group(
                            x_2d,
                            [a_cs[j] for j in grp],
                            [seeds[j] if seeds[j] >= 0 else 0 for j in grp],
                            [lora_meta[j][3] for j in grp],
                            [do_drops[j] for j in grp],
                        )
                        for j, h_j in zip(grp, grp_hs, strict=True):
                            h_list[j] = h_j
                elif not any_drop:
                    # Pack all low-rank A matrices along rank so x_2d is read once by cuBLAS.
                    if n_lora == 1:
                        h_list[0] = torch.mm(x_2d, a_cs[0].t())
                    else:
                        a_cat = torch.cat(a_cs, dim=0)
                        h_cat = torch.mm(x_2d, a_cat.t())
                        r_off = 0
                        for j in range(n_lora):
                            rj = a_cs[j].shape[0]
                            h_list[j] = h_cat[:, r_off : r_off + rj].contiguous()
                            r_off += rj
                else:
                    for j in range(n_lora):
                        if do_drops[j]:
                            keep_p = 1.0 - lora_meta[j][3]
                            if device.type == "cuda":
                                x_drop, drop_mask = torch._fused_dropout(x_2d, keep_p)
                            else:
                                drop_mask = (torch.rand(x_2d.shape, device=device, dtype=torch.float32) < keep_p).to(
                                    torch.uint8
                                )
                                x_drop = (x_2d.float() * drop_mask.to(torch.float32) * (1.0 / keep_p)).to(
                                    compute_dtype
                                )
                            h_list[j] = torch.mm(x_drop, a_cs[j].t())
                            x_drop_list[j] = x_drop
                            mask_list[j] = drop_mask
                        else:
                            h_list[j] = torch.mm(x_2d, a_cs[j].t())

                # Fold each branch's LoRA-B update directly into its strided output slice (zero copy).
                for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                    out_slice = out_2d[:, out_off : out_off + out_w]
                    torch.addmm(out_slice, h_list[j], b_cs[j].t(), beta=1.0, alpha=scaling, out=out_slice)

        ctx.philox_seeds = tuple(seeds)
        ctx.use_triton_philox = use_triton_philox
        needs_any_a = any(ctx.needs_input_grad[7 + 2 * j] for j in range(n_lora))
        needs_x = ctx.needs_input_grad[0]
        save_shared_x = x_2d if (needs_any_a and (use_triton_philox or not all(do_drops))) else None

        saved_h = [h_list[j] if ctx.needs_input_grad[7 + 2 * j + 1] else None for j in range(n_lora)]
        saved_x_drop = [
            x_drop_list[j] if (x_drop_list[j] is not None and ctx.needs_input_grad[7 + 2 * j]) else None
            for j in range(n_lora)
        ]
        saved_masks = [mask_list[j] if (mask_list[j] is not None and needs_x) else None for j in range(n_lora)]
        ctx.save_for_backward(packed_w, save_shared_x, *lora_weights, *saved_h, *saved_x_drop, *saved_masks)

        out_nd = out_2d.view(*orig_shape[:-1], total_out)
        if return_packed:
            return out_nd
        slices = []
        off = 0
        for width in out_widths:
            slices.append(out_nd[..., off : off + width])
            off += width
        return tuple(slices)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor | None):
        n_lora = len(ctx.lora_meta)
        needs_x = ctx.needs_input_grad[0]
        needs_a = [ctx.needs_input_grad[7 + 2 * j] for j in range(n_lora)]
        needs_b = [ctx.needs_input_grad[7 + 2 * j + 1] for j in range(n_lora)]

        if ctx.empty:
            packed_w = ctx.saved_tensors[0]
            lora_weights = ctx.saved_tensors[1 : 1 + 2 * n_lora]
            d_x = torch.zeros(ctx.orig_shape, device=packed_w.device, dtype=ctx.x_dtype) if needs_x else None
            lora_grads: list[torch.Tensor | None] = []
            for j in range(n_lora):
                lora_grads.append(torch.zeros_like(lora_weights[2 * j]) if needs_a[j] else None)
                lora_grads.append(torch.zeros_like(lora_weights[2 * j + 1]) if needs_b[j] else None)
            return d_x, None, None, None, None, None, None, *lora_grads

        if all(g is None for g in grad_outs):
            return None, None, None, None, None, None, None, *((None,) * (2 * n_lora))

        saved = ctx.saved_tensors
        packed_w = saved[0]
        shared_x = saved[1]
        pos = 2
        lora_weights = saved[pos : pos + 2 * n_lora]
        pos += 2 * n_lora
        h_list = saved[pos : pos + n_lora]
        pos += n_lora
        x_drop_list = saved[pos : pos + n_lora]
        pos += n_lora
        mask_list = saved[pos : pos + n_lora]

        compute_dtype = ctx.compute_dtype
        out_widths = ctx.out_widths
        lora_meta = ctx.lora_meta
        total_out = packed_w.shape[0]
        n_rows = math.prod(ctx.orig_shape[:-1])
        device = packed_w.device
        seeds = ctx.philox_seeds

        with _no_autocast(device.type):
            if ctx.return_packed:
                grad_packed = grad_outs[0]
                assert grad_packed is not None
                d_out_2d = _as_contiguous_2d(grad_packed, n_rows, total_out, compute_dtype)
            else:
                parts = []
                for g, width in zip(grad_outs, out_widths, strict=True):
                    if g is None:
                        parts.append(torch.zeros((n_rows, width), device=device, dtype=compute_dtype))
                    else:
                        parts.append(_as_contiguous_2d(g, n_rows, width, compute_dtype))
                d_out_2d = torch.cat(parts, dim=-1)

            a_cs = [
                lora_weights[2 * j]
                if lora_weights[2 * j].dtype == compute_dtype
                else lora_weights[2 * j].to(compute_dtype)
                for j in range(n_lora)
            ]
            b_cs = [
                lora_weights[2 * j + 1]
                if lora_weights[2 * j + 1].dtype == compute_dtype
                else lora_weights[2 * j + 1].to(compute_dtype)
                for j in range(n_lora)
            ]

            d_b_list: list[torch.Tensor | None] = [None] * n_lora
            d_h_list: list[torch.Tensor | None] = [None] * n_lora
            for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                dy_j = d_out_2d[:, out_off : out_off + out_w]
                if needs_b[j]:
                    d_b_list[j] = _mm_lora_grad(dy_j.t(), h_list[j], scaling, ctx.b_dtypes[j], compute_dtype)
                if needs_a[j] or needs_x:
                    d_h_list[j] = torch.mm(dy_j, b_cs[j])

            # Compute dW_A across branches, reading shared x_2d once per rank-group when possible.
            d_a_list: list[torch.Tensor | None] = [None] * n_lora
            if any(needs_a):
                if ctx.use_triton_philox:
                    active_a = [j for j in range(n_lora) if needs_a[j]]
                    ranks = [a_cs[j].shape[0] for j in range(n_lora)]
                    for grp in _group_indices_by_rank(active_a, ranks, max_group=3):
                        grp_das = _triton_dropout_lora_a_bwd_dwa_group(
                            shared_x,
                            [d_h_list[j] for j in grp],
                            [seeds[j] if seeds[j] >= 0 else 0 for j in grp],
                            [lora_meta[j][3] for j in grp],
                            [seeds[j] >= 0 for j in grp],
                            [lora_meta[j][2] for j in grp],
                            [ctx.a_dtypes[j] for j in grp],
                        )
                        for j, da_j in zip(grp, grp_das, strict=True):
                            d_a_list[j] = da_j
                else:
                    # Branches without materialized x_drop share shared_x -> pack into one GEMM when same target dtype.
                    shared_idx = [j for j in range(n_lora) if needs_a[j] and x_drop_list[j] is None]
                    if len(shared_idx) >= 2 and len({ctx.a_dtypes[j] for j in shared_idx}) == 1:
                        target_dt = ctx.a_dtypes[shared_idx[0]]
                        dh_cat = torch.cat(
                            [
                                d_h_list[j] * lora_meta[j][2] if lora_meta[j][2] != 1.0 else d_h_list[j]
                                for j in shared_idx
                            ],
                            dim=1,
                        )
                        da_cat = _mm_lora_grad(dh_cat.t(), shared_x, 1.0, target_dt, compute_dtype)
                        r_off = 0
                        for j in shared_idx:
                            rj = a_cs[j].shape[0]
                            d_a_list[j] = da_cat[r_off : r_off + rj].contiguous()
                            r_off += rj
                    else:
                        for j in shared_idx:
                            d_a_list[j] = _mm_lora_grad(
                                d_h_list[j].t(), shared_x, lora_meta[j][2], ctx.a_dtypes[j], compute_dtype
                            )
                    for j in range(n_lora):
                        if needs_a[j] and x_drop_list[j] is not None:
                            d_a_list[j] = _mm_lora_grad(
                                d_h_list[j].t(), x_drop_list[j], lora_meta[j][2], ctx.a_dtypes[j], compute_dtype
                            )

            # One fat bz base backward GEMM + fused in-place LoRA dX additions.
            d_x: torch.Tensor | None = None
            if needs_x:
                packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
                d_x_2d = torch.mm(d_out_2d, packed_w_c)
                if n_lora > 0:
                    if ctx.use_triton_philox:
                        for start in range(0, n_lora, 3):
                            grp = list(range(start, min(start + 3, n_lora)))
                            _triton_dropout_lora_dx_add_group(
                                d_x_2d,
                                [d_h_list[j] for j in grp],
                                [a_cs[j] for j in grp],
                                [seeds[j] if seeds[j] >= 0 else 0 for j in grp],
                                [lora_meta[j][3] for j in grp],
                                [seeds[j] >= 0 for j in grp],
                                [lora_meta[j][2] for j in grp],
                            )
                    else:
                        nodrop_idx = [j for j in range(n_lora) if mask_list[j] is None]
                        if len(nodrop_idx) == 1:
                            j = nodrop_idx[0]
                            torch.addmm(d_x_2d, d_h_list[j], a_cs[j], beta=1.0, alpha=lora_meta[j][2], out=d_x_2d)
                        elif len(nodrop_idx) >= 2:
                            dh_cat = torch.cat(
                                [
                                    d_h_list[j] * lora_meta[j][2] if lora_meta[j][2] != 1.0 else d_h_list[j]
                                    for j in nodrop_idx
                                ],
                                dim=1,
                            )
                            a_cat = torch.cat([a_cs[j] for j in nodrop_idx], dim=0)
                            torch.addmm(d_x_2d, dh_cat, a_cat, beta=1.0, alpha=1.0, out=d_x_2d)
                        for j in range(n_lora):
                            if mask_list[j] is not None:
                                d_x_lora = torch.mm(d_h_list[j], a_cs[j])
                                scale = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                                if device.type == "cuda":
                                    d_x_2d.add_(torch._masked_scale(d_x_lora, mask_list[j], scale))
                                else:
                                    d_x_2d.add_(
                                        (d_x_lora.float() * mask_list[j].to(torch.float32) * scale).to(compute_dtype)
                                    )
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

        lora_grads: list[torch.Tensor | None] = []
        for j in range(n_lora):
            lora_grads.append(d_a_list[j])
            lora_grads.append(d_b_list[j])
        return d_x, None, None, None, None, None, None, *lora_grads


def _pack_or_get_base_cache(
    owner: nn.Module,
    cache_key: str,
    base_layers: list[nn.Linear],
    in_features: int,
) -> _PackedBaseCache | None:
    """Pack sibling frozen base weights (and optional biases) into one contiguous storage buffer in-place, repointing
    each ``base.weight.data`` to its live slice so net extra VRAM is zero and ``state_dict`` keys/values stay exact."""
    base_ids = tuple(id(b) for b in base_layers)
    first_w = base_layers[0].weight
    dtype = first_w.dtype
    device = first_w.device
    has_bias = base_layers[0].bias is not None

    cache = getattr(owner, cache_key, None)
    if (
        isinstance(cache, _PackedBaseCache)
        and cache.base_ids == base_ids
        and cache.in_features == in_features
        and cache.packed_w.dtype == dtype
        and cache.packed_w.device == device
        and (cache.packed_b is not None) == has_bias
    ):
        valid = True
        for base, width, expected_ptr in zip(base_layers, cache.out_widths, cache.w_ptrs, strict=True):
            w = base.weight
            if (
                w.data_ptr() != expected_ptr
                or w.shape != (width, in_features)
                or w.dtype != dtype
                or w.device != device
                or not w.is_contiguous()
                or w.requires_grad
            ):
                valid = False
                break
        if valid and has_bias:
            assert cache.b_ptrs is not None and cache.packed_b is not None
            b_dtype = cache.packed_b.dtype
            for base, width, expected_b_ptr in zip(base_layers, cache.out_widths, cache.b_ptrs, strict=True):
                b = base.bias
                if (
                    b is None
                    or b.data_ptr() != expected_b_ptr
                    or b.shape != (width,)
                    or b.dtype != b_dtype
                    or b.device != device
                    or not b.is_contiguous()
                    or b.requires_grad
                ):
                    valid = False
                    break
        if valid:
            return cache
        setattr(owner, cache_key, None)

    for base in base_layers:
        w = base.weight
        if (
            type(w) is not nn.Parameter
            or w.requires_grad
            or w.dtype != dtype
            or w.device != device
            or w.ndim != 2
            or w.shape[1] != in_features
            or hasattr(w, "to_local")
        ):
            return None
        b = base.bias
        if (b is not None) != has_bias:
            return None
        if b is not None and (
            type(b) is not nn.Parameter
            or b.requires_grad
            or b.dtype != base_layers[0].bias.dtype
            or b.device != device
            or b.ndim != 1
            or b.shape[0] != w.shape[0]
            or hasattr(b, "to_local")
        ):
            return None

    with torch.no_grad():
        raw_weights = [b.weight.detach() for b in base_layers]
        out_widths = tuple(w.shape[0] for w in raw_weights)
        packed_w = torch.cat([w.contiguous() for w in raw_weights], dim=0)
        w_ptrs: list[int] = []
        offset = 0
        for base, rows in zip(base_layers, out_widths, strict=True):
            view = packed_w[offset : offset + rows]
            base.weight.data = view
            w_ptrs.append(view.data_ptr())
            offset += rows
        del raw_weights

        packed_b: torch.Tensor | None = None
        b_ptrs: tuple[int, ...] | None = None
        if has_bias:
            raw_biases = [b.bias.detach() for b in base_layers]
            packed_b = torch.cat([bias.contiguous() for bias in raw_biases], dim=0)
            b_ptr_list: list[int] = []
            offset = 0
            for base, rows in zip(base_layers, out_widths, strict=True):
                view = packed_b[offset : offset + rows]
                base.bias.data = view
                b_ptr_list.append(view.data_ptr())
                offset += rows
            del raw_biases
            b_ptrs = tuple(b_ptr_list)

    cache = _PackedBaseCache(packed_w, packed_b, base_ids, out_widths, tuple(w_ptrs), b_ptrs, in_features)
    setattr(owner, cache_key, cache)
    return cache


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


def try_fused_packed_lora_linear(
    owner: nn.Module,
    cache_key: str,
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    return_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """Attempt the single-base-GEMM packed path for 2+ sibling projections sharing ``x``; return ``None`` without
    mutating weights when any member is ineligible (e.g. trainable full-SFT, DTensor, hooks, or no LoRA member)."""
    if len(modules) < 2 or x.ndim < 2 or hasattr(x, "to_local"):
        return None

    in_features = x.shape[-1]
    base_layers: list[nn.Linear] = []
    lora_meta: list[tuple[int, int, float, float, bool]] = []
    lora_weights: list[torch.Tensor] = []
    compute_dtype: torch.dtype | None = None
    any_lora = False
    out_offset = 0

    for mod in modules:
        resolved = _resolve_fusable_lora(mod, x)
        if resolved is not None:
            base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, c_dtype = resolved
            if compute_dtype is None:
                compute_dtype = c_dtype
            elif c_dtype != compute_dtype:
                return None
            width = base_layer.weight.shape[0]
            base_layers.append(base_layer)
            lora_meta.append((out_offset, width, scaling, dropout_p, drop_training))
            lora_weights.append(lora_a.weight)
            lora_weights.append(lora_b.weight)
            out_offset += width
            any_lora = True
        else:
            plain = _resolve_frozen_plain_linear(mod, x)
            if plain is None:
                return None
            base_layer, c_dtype = plain
            if compute_dtype is None:
                compute_dtype = c_dtype
            elif c_dtype != compute_dtype:
                return None
            width = base_layer.weight.shape[0]
            base_layers.append(base_layer)
            out_offset += width

    if not any_lora or compute_dtype is None:
        return None
    cache = _pack_or_get_base_cache(owner, cache_key, base_layers, in_features)
    if cache is None:
        return None
    return _FusedPackedLinearGroup.apply(
        x,
        cache.packed_w,
        cache.packed_b,
        cache.out_widths,
        tuple(lora_meta),
        compute_dtype,
        return_packed,
        *lora_weights,
    )


def fused_packed_lora_linear(
    owner: nn.Module,
    cache_key: str,
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    return_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Run 2+ sibling projections sharing input ``x`` through a single packed base GEMM and grouped stateless-Philox
    LoRA kernels when eligible, transparently falling back to per-module ``fused_lora_linear`` otherwise."""
    packed_out = try_fused_packed_lora_linear(owner, cache_key, modules, x, return_packed=return_packed)
    if packed_out is not None:
        return packed_out
    outs = tuple(fused_lora_linear(m, x) for m in modules)
    return torch.cat(outs, dim=-1) if return_packed else outs


def warm_fused_lora_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    ranks: tuple[int, ...] = (32, 64),
    branch_counts: tuple[int, ...] = (1, 2, 3),
) -> None:
    """Compile stateless Philox fused dropout LoRA Triton kernels at load time so step 1 compiles nothing."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES:
        return
    # Tiny non-split and split shapes compile both SPLIT=False and SPLIT=True binaries in milliseconds.
    k_small, k_split = 64, 1024
    m_small, m_split = 64, 1024
    x_small = torch.empty((m_small, k_small), device=device, dtype=dtype)
    x_k_split = torch.empty((m_small, k_split), device=device, dtype=dtype)
    x_m_split = torch.empty((m_split, k_small), device=device, dtype=dtype)
    dx_small = torch.empty((m_small, k_small), device=device, dtype=dtype)

    for rank in sorted(set(ranks)):
        if rank <= 0:
            continue
        a_small = [torch.empty((rank, k_small), device=device, dtype=dtype) for _ in range(3)]
        a_k_split = [torch.empty((rank, k_split), device=device, dtype=dtype) for _ in range(3)]
        dh_small = [torch.empty((m_small, rank), device=device, dtype=dtype) for _ in range(3)]
        dh_m_split = [torch.empty((m_split, rank), device=device, dtype=dtype) for _ in range(3)]
        for n_b in branch_counts:
            if not 1 <= n_b <= 3:
                continue
            seeds = [7 + i for i in range(n_b)]
            ps = [0.05] * n_b
            do_drops = [True] * n_b
            scalings = [2.0] * n_b
            dtypes = [dtype] * n_b
            _triton_dropout_lora_a_fwd_group(x_small, a_small[:n_b], seeds, ps, do_drops)
            _triton_dropout_lora_a_fwd_group(x_k_split, a_k_split[:n_b], seeds, ps, do_drops)
            _triton_dropout_lora_a_bwd_dwa_group(x_small, dh_small[:n_b], seeds, ps, do_drops, scalings, dtypes)
            if dtype != torch.float32:
                _triton_dropout_lora_a_bwd_dwa_group(
                    x_small, dh_small[:n_b], seeds, ps, do_drops, scalings, [torch.float32] * n_b
                )
            _triton_dropout_lora_a_bwd_dwa_group(x_m_split, dh_m_split[:n_b], seeds, ps, do_drops, scalings, dtypes)
            _triton_dropout_lora_dx_add_group(dx_small, dh_small[:n_b], a_small[:n_b], seeds, ps, do_drops, scalings)
