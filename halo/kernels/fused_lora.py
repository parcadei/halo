"""Fused LoRA linears and packed multi-projection LoRA for PEFT modules."""

from __future__ import annotations

import contextlib
import logging
import math
import sys
import threading
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_str
from halo.kernels.checkpoint_regions import active_tape_sac_region
from halo.kernels.fp32_matmul import bmm_fp32, mm_fp32
from halo.kernels.lowp.sm90_fp8_lora import (
    FrozenFp8Weight,
    blockwise_fp8_lora_ready,
    is_offloaded_fp8_lora_weight,
    resolve_sm90_fp8_frozen_weight,
    sm90_fp8_frozen_base_mm,
    try_blockwise_fp8_lora,
    warm_sm90_fp8_lora_kernels,
)

logger = logging.getLogger(__name__)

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
_TENSOR_CORE_DTYPES = (torch.bfloat16, torch.float16)
_LORA_LINEAR_TYPES: tuple[type, ...] = (_PeftLoraLinear,) if _PeftLoraLinear is not None else ()
_NULL_CTX = contextlib.nullcontext()
_FAST_CACHE_ATTR = "_halo_lora_fast_cache"
_INVALID_ADAPTER = object()

# Pure-bandwidth 1D dropout & masked_scale_add launch geometry: 256 threads (8 warps), 2 lanes = 16 contiguous elements
# per thread (2x 128-bit LDG.E.128/STG.E.128 on bf16/fp16 for HBM/ALU overlap, 7-round Philox4x32-7 per 8 elements via
# 16-bit uniforms — Salmon et al. SC'11 BigCrush-verified — 1 uint8 bitmask byte per 8 elements).
_DROPOUT_BLOCK_LANES = 512
_DROPOUT_NUM_WARPS = 8
_MAX_DROPOUT_BRANCHES = 4
_MAX_PHILOX_LANES = 0x7FFFFFFF
# Outside [1e-3, 1 - 1e-3], 16-bit uniform quantization (step 2^-16) is coarser than 1% of p; fall back to torch.
_MIN_BITMASK_DROPOUT_P = 1e-3
_MAX_BITMASK_DROPOUT_P = 1.0 - 1e-3

# Tile geometry for zero-spill Hopper SM90 fused LoRA-A / dA / dX kernels (M_dot = 32 < 64 avoids WGMMA register
# pressure and guarantees zero local-memory spills on SM90/SM100).
_LORA_FWD_BM = 32
_LORA_FWD_BK = 64
_LORA_DA_BM = 32
_LORA_DA_BK = 32
_DX_FUSED_BM = 32
_DX_FUSED_BN = 64
_DX_FUSED_BK = 32
_LORA_FUSED_NUM_WARPS = 4
_LORA_FUSED_MAX_RANK = 128

# Coalesced Tensor-Core Register-Mask Fused LoRA (TC-RegMask) bounds: reads X once in coalesced 128-bit tiles,
# generates 1..4 independent 2D Philox4x32-7 keep predicates directly in registers via one tl.randint4x call (zero
# tl.reshape/SMEM barriers, zero x_drop_b, zero dx_lora_b, zero saved bitmasks), and accumulates in FP32 Tensor Cores.
_TC_REGMASK_MIN_DROPOUT_P = 1e-4
_TC_REGMASK_MAX_DROPOUT_P = 1.0 - 1e-3
_TC_REGMASK_MAX_RANK = 128

# Sparse-Complement LoRA (SC-LoRA) bounds (opt-in via HALO_LORA_SPARSE_COMPLEMENT=1).
_SC_MIN_DROPOUT_P = 1e-4
_SC_MAX_DROPOUT_P = 0.15
_SC_MAX_RANK = 128

_graph_seed_tls = threading.local()
# Cached per-(dev_idx, dtype, K, R, B) strategy tuple: (use_zero_drop_fwd_da, use_fused_dx).
_lora_strategy_cache: dict[tuple[int, torch.dtype, int, int, int], tuple[bool, bool]] = {}
# Cached per-(dev_idx, dtype, R, B) empirical winner from live head-to-head TC-RegMask vs 1-bit+cuBLAS parity+timing gate.
_tc_regmask_decision_cache: dict[tuple[int, torch.dtype, int, int], bool] = {}


@contextlib.contextmanager
def lora_graph_seed_context(seed_tensor: torch.Tensor, base_salt: int = 0):
    """Enable CUDA-Graph-safe GPU-scalar Philox seeding for 1-bit LoRA dropout inside static-graph capture.
    Each invocation advances an internal per-context site salt so every LoRA site and branch receives an independent
    dropout stream that changes every step when ``seed_tensor`` is incremented asynchronously on GPU."""
    prev = getattr(_graph_seed_tls, "state", None)
    _graph_seed_tls.state = [seed_tensor, int(base_salt) & 0x7FFFFFFF]
    try:
        yield
    finally:
        _graph_seed_tls.state = prev


def _next_graph_seed_and_salts(n_branches: int, device: torch.device) -> tuple[torch.Tensor | None, list[int] | None]:
    state = getattr(_graph_seed_tls, "state", None)
    if state is None:
        return None, None
    seed_tensor: torch.Tensor = state[0]
    if seed_tensor.device != device:
        return None, None
    base = int(state[1])
    salts = [((base + (i + 1) * 0x45D9F3B) & 0x7FFFFFFF) for i in range(n_branches)]
    state[1] = (base + (n_branches + 1) * 0x45D9F3B) & 0x7FFFFFFF
    return seed_tensor, salts


def _lora_zero_drop_env_mode() -> str:
    # Default off: live H200 SM90 A/B benchmarks measured cuBLAS batched GEMM + 1-bit pure-bandwidth dropout/add
    # at 1.5x-6.2x faster than fused Philox-LoRA across all 3 Glimmer projections (qkv_3b 0.337 vs 2.092ms,
    # gate_up_2b 0.251 vs 0.672ms, down_1b 0.447 vs 1.248ms). Opt in via HALO_LORA_ZERO_DROP=1|dx_only|auto.
    return env_str("HALO_LORA_ZERO_DROP", "0").strip().lower()


def _tc_regmask_lora_env_mode() -> str:
    """Mode for Coalesced Tensor-Core Register-Mask Fused LoRA (``HALO_LORA_TC_REGMASK``, default ``"1"`` = auto-gated)."""
    return env_str("HALO_LORA_TC_REGMASK", "1").strip().lower()


def tc_regmask_lora_enabled() -> bool:
    """Whether Coalesced Tensor-Core Register-Mask Fused LoRA is enabled (auto-benchmarked by default)."""
    return _tc_regmask_lora_env_mode() not in ("0", "false", "off", "no")


def _can_use_tc_regmask_lora(
    x_2d: torch.Tensor,
    drop_ps: list[float],
    rank: int,
    n_branches: int,
) -> bool:
    if (
        not tc_regmask_lora_enabled()
        or sparse_complement_lora_enabled()
        or _lora_zero_drop_env_mode() in ("1", "true", "on", "force")
        or triton is None
        or not x_2d.is_cuda
        or x_2d.dtype not in _TENSOR_CORE_DTYPES
        or torch.are_deterministic_algorithms_enabled()
        or not 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
        or not 1 <= rank <= _TC_REGMASK_MAX_RANK
    ):
        return False
    n_rows, in_features = x_2d.shape
    if n_rows <= 0 or in_features <= 0 or (n_rows * in_features) > _MAX_PHILOX_LANES:
        return False
    return all(_TC_REGMASK_MIN_DROPOUT_P <= p <= _TC_REGMASK_MAX_DROPOUT_P for p in drop_ps)


def sparse_complement_lora_enabled() -> bool:
    """Opt-in switch for Sparse-Complement LoRA dropout (``HALO_LORA_SPARSE_COMPLEMENT``, disabled by default)."""
    raw = env_str("HALO_LORA_SPARSE_COMPLEMENT", "0").strip().lower()
    return raw in ("1", "true", "on", "yes")


def _can_use_sparse_complement_lora(
    x_2d: torch.Tensor,
    drop_ps: list[float],
    rank: int,
    n_branches: int,
) -> bool:
    if (
        not sparse_complement_lora_enabled()
        or _lora_zero_drop_env_mode() in ("1", "true", "on", "force")
        or triton is None
        or not x_2d.is_cuda
        or x_2d.dtype not in _FUSED_DTYPES
        or torch.are_deterministic_algorithms_enabled()
        or not 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
        or not 1 <= rank <= _SC_MAX_RANK
    ):
        return False
    n_rows, in_features = x_2d.shape
    if n_rows <= 0 or in_features <= 0:
        return False
    return all(_SC_MIN_DROPOUT_P <= p <= _SC_MAX_DROPOUT_P for p in drop_ps)


def _pad_rank_tc(rank: int) -> int:
    if rank <= 16:
        return 16
    return 1 << (rank - 1).bit_length()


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


def _has_hooks_or_forward_override(module: nn.Module) -> bool:
    return _has_module_hooks(module) or "forward" in module.__dict__


def _resolve_active_lora_adapter(module: nn.Module) -> Any:
    if type(module) not in _LORA_LINEAR_TYPES:
        return _INVALID_ADAPTER
    if _has_hooks_or_forward_override(module):
        return _INVALID_ADAPTER
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return _INVALID_ADAPTER
    if getattr(module, "fan_in_fan_out", False):
        return _INVALID_ADAPTER

    active_adapters = getattr(module, "active_adapters", ())
    if len(active_adapters) != 1:
        return _INVALID_ADAPTER
    adapter = active_adapters[0]
    merged_adapters = getattr(module, "merged_adapters", ())
    if merged_adapters and adapter in merged_adapters:
        return _INVALID_ADAPTER
    lora_variant = getattr(module, "lora_variant", None)
    if lora_variant and adapter in lora_variant:
        return _INVALID_ADAPTER
    lora_mag = getattr(module, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return _INVALID_ADAPTER
    return adapter


def _fast_cache_modules_valid(
    module: nn.Module,
    adapter: Any,
    base_layer: nn.Linear,
    lora_a: nn.Linear,
    lora_b: nn.Linear,
    dropout: nn.Module,
    scaling: float,
) -> bool:
    return (
        getattr(module, "base_layer", None) is base_layer
        and module.lora_A._modules.get(adapter) is lora_a
        and module.lora_B._modules.get(adapter) is lora_b
        and module.lora_dropout._modules.get(adapter) is dropout
        and module.scaling.get(adapter) == scaling
        and not _has_hooks_or_forward_override(base_layer)
        and not _has_hooks_or_forward_override(lora_a)
        and not _has_hooks_or_forward_override(lora_b)
        and not _has_hooks_or_forward_override(dropout)
    )


def _validate_lora_tensors(
    x: torch.Tensor,
    base_layer: nn.Linear,
    lora_a: nn.Linear,
    lora_b: nn.Linear,
    expected_shapes: tuple[int, int, int] | None = None,
) -> tuple[int, int, int] | None:
    base_w = base_layer.weight
    base_b = base_layer.bias
    a_w = lora_a.weight
    b_w = lora_b.weight
    if base_w.requires_grad or lora_a.bias is not None or lora_b.bias is not None:
        return None
    if base_b is not None and (base_b.requires_grad or hasattr(base_b, "to_local")):
        return None
    if hasattr(x, "to_local") or hasattr(base_w, "to_local") or hasattr(a_w, "to_local") or hasattr(b_w, "to_local"):
        return None
    if x.ndim < 2 or x.dtype not in _FUSED_DTYPES or a_w.dtype not in _FUSED_DTYPES or b_w.dtype not in _FUSED_DTYPES:
        return None
    if base_w.device != x.device or a_w.device != x.device or b_w.device != x.device:
        return None
    if base_b is not None and (base_b.device != x.device or base_b.dtype not in _FUSED_DTYPES):
        return None
    if not x.is_cuda and x.dtype != base_w.dtype:
        return None
    if expected_shapes is not None:
        in_features, out_features, rank = expected_shapes
        if (
            x.shape[-1] != in_features
            or base_w.shape != (out_features, in_features)
            or a_w.shape != (rank, in_features)
            or b_w.shape != (out_features, rank)
        ):
            return None
        return expected_shapes
    out_features, in_features = base_w.shape
    rank = a_w.shape[0]
    if x.shape[-1] != in_features or a_w.shape[1] != in_features or b_w.shape != (out_features, rank):
        return None
    return in_features, out_features, rank


def _try_resolve_cached_lora(
    module: nn.Module,
    adapter: Any,
    cache: tuple[Any, ...],
    x: torch.Tensor,
) -> tuple[bool, tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool, torch.dtype] | None]:
    _, base_layer, lora_a, lora_b, dropout, is_dropout_mod, scaling, in_features, out_features, rank = cache
    if (
        _fast_cache_modules_valid(module, adapter, base_layer, lora_a, lora_b, dropout, scaling)
        and _validate_lora_tensors(x, base_layer, lora_a, lora_b, expected_shapes=(in_features, out_features, rank))
        is not None
    ):
        if is_dropout_mod:
            dropout_p = float(dropout.p)
            if not 0.0 <= dropout_p < 1.0:
                return True, None
            drop_training = bool(dropout.training)
        else:
            dropout_p = 0.0
            drop_training = False
        compute_dtype = _resolve_compute_dtype(x, base_layer.weight)
        if compute_dtype is None:
            return True, None
        return True, (base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, compute_dtype)
    setattr(module, _FAST_CACHE_ATTR, None)
    return False, None


def _resolve_lora_submodules(
    module: nn.Module, adapter: Any
) -> tuple[nn.Linear, nn.Linear, nn.Linear, nn.Module, bool, float, bool, Any, Any] | None:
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
    if type(base_layer) is not nn.Linear or _has_hooks_or_forward_override(base_layer):
        return None
    if base_layer.weight.requires_grad:
        return None
    if base_layer.bias is not None and base_layer.bias.requires_grad:
        return None

    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout = dropout_map[adapter]
    if type(lora_a) is not nn.Linear or _has_hooks_or_forward_override(lora_a):
        return None
    if type(lora_b) is not nn.Linear or _has_hooks_or_forward_override(lora_b):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if _has_hooks_or_forward_override(dropout):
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

    return base_layer, lora_a, lora_b, dropout, is_dropout_mod, dropout_p, drop_training, lora_a_map, scaling_map


def _resolve_fusable_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool, torch.dtype] | None:
    adapter = _resolve_active_lora_adapter(module)
    if adapter is _INVALID_ADAPTER:
        return None

    # Fast-path structural cache: skips repeated ModuleDict/type/shape lookups once validated, while still verifying
    # all dynamic flags, parameter identities, hooks, and input tensor invariants on every call.
    cache = getattr(module, _FAST_CACHE_ATTR, None)
    if cache is not None and cache[0] == adapter:
        hit, result = _try_resolve_cached_lora(module, adapter, cache, x)
        if hit:
            return result

    submodules = _resolve_lora_submodules(module, adapter)
    if submodules is None:
        return None
    base_layer, lora_a, lora_b, dropout, is_dropout_mod, dropout_p, drop_training, lora_a_map, scaling_map = submodules

    shapes = _validate_lora_tensors(x, base_layer, lora_a, lora_b)
    if shapes is None:
        return None
    in_features, out_features, rank = shapes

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
        or (type(w) is not nn.Parameter and not is_offloaded_fp8_lora_weight(w))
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


def _sample_philox_seeds(device: torch.device, n_branches: int) -> list[int]:
    """Draw ``n_branches`` 31-bit Philox seeds in one CPU RNG call with zero GPU synchronization. Because
    ``torch.utils.checkpoint`` saves and restores CPU RNG state alongside CUDA RNG state, recompute draws the exact
    same seeds as the first pass."""
    raw = torch.randint(0, 0x7FFFFFFF, (n_branches,), dtype=torch.int64, device="cpu").tolist()
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if dev_idx < len(torch.cuda.default_generators):
            salt = int(torch.cuda.default_generators[dev_idx].initial_seed()) & 0x7FFFFFFF
            return [(int(s) ^ salt) & 0x7FFFFFFF for s in raw]
    return [int(s) for s in raw]


def _sample_philox_seed(device: torch.device) -> int:
    return _sample_philox_seeds(device, 1)[0]


def _prob_to_u16_thresh(dropout_p: float) -> int:
    return max(1, min(65535, int(round(dropout_p * 65536.0))))


def _can_use_triton_bitmask_dropout(x_2d: torch.Tensor, drop_ps: list[float]) -> bool:
    if triton is None or not x_2d.is_cuda or x_2d.dtype not in _FUSED_DTYPES:
        return False
    numel = x_2d.numel()
    if numel <= 0 or (numel + 7) // 8 > _MAX_PHILOX_LANES:
        return False
    return all(_MIN_BITMASK_DROPOUT_P <= p <= _MAX_BITMASK_DROPOUT_P for p in drop_ps)


def _can_use_fused_zero_drop_lora(
    x_2d: torch.Tensor,
    drop_ps: list[float],
    rank: int,
    n_branches: int,
) -> bool:
    if (
        triton is None
        or not x_2d.is_cuda
        or x_2d.dtype not in _TENSOR_CORE_DTYPES
        or not 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
        or not 1 <= rank <= _LORA_FUSED_MAX_RANK
    ):
        return False
    n_rows, in_features = x_2d.shape
    if n_rows <= 0 or in_features <= 0 or (in_features % 8) != 0:
        return False
    if (n_rows * (in_features // 8)) > _MAX_PHILOX_LANES:
        return False
    return all(_MIN_BITMASK_DROPOUT_P <= p <= _MAX_BITMASK_DROPOUT_P for p in drop_ps)


def _can_use_fused_dx_1bit(
    d_x_2d: torch.Tensor,
    rank: int,
    n_branches: int,
    is_bitmask: bool,
) -> bool:
    if (
        not is_bitmask
        or triton is None
        or not d_x_2d.is_cuda
        or d_x_2d.dtype not in _TENSOR_CORE_DTYPES
        or not 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
        or not 1 <= rank <= _LORA_FUSED_MAX_RANK
    ):
        return False
    n_rows, in_features = d_x_2d.shape
    return n_rows > 0 and in_features > 0 and (in_features % 8) == 0


if triton is not None:

    @triton.jit
    def _philox_drop_branch_1bit(
        x_f32,
        x_scaled_shared,
        zero_val,
        out_ptr,
        mask_ptr,
        lane_offs,
        lane_i64,
        lane_mask,
        elem_offs,
        elem_mask,
        bit_shifts,
        seed,
        thresh,
        inv_keep,
        SAME_P: tl.constexpr,
        WRITE_MASK: tl.constexpr,
    ):
        """Generate 8 uniform 16-bit draws from one ``Philox4x32-7`` call (Salmon et al. SC'11 BigCrush-verified),
        pack 8 keep bits into one ``uint8`` byte, optionally store the 1-bit mask, and write the 8-element dropped
        activation vector with zero SMEM shuffles."""
        r0, r1, r2, r3 = tl.randint4x(seed, lane_offs, n_rounds=7)
        u0 = r0.to(tl.uint32, bitcast=True)
        u1 = r1.to(tl.uint32, bitcast=True)
        u2 = r2.to(tl.uint32, bitcast=True)
        u3 = r3.to(tl.uint32, bitcast=True)
        k0 = (u0 & 0xFFFF).to(tl.int32) >= thresh
        k1 = (u0 >> 16).to(tl.int32) >= thresh
        k2 = (u1 & 0xFFFF).to(tl.int32) >= thresh
        k3 = (u1 >> 16).to(tl.int32) >= thresh
        k4 = (u2 & 0xFFFF).to(tl.int32) >= thresh
        k5 = (u2 >> 16).to(tl.int32) >= thresh
        k6 = (u3 & 0xFFFF).to(tl.int32) >= thresh
        k7 = (u3 >> 16).to(tl.int32) >= thresh
        mb = (
            k0.to(tl.uint8)
            | (k1.to(tl.uint8) << 1)
            | (k2.to(tl.uint8) << 2)
            | (k3.to(tl.uint8) << 3)
            | (k4.to(tl.uint8) << 4)
            | (k5.to(tl.uint8) << 5)
            | (k6.to(tl.uint8) << 6)
            | (k7.to(tl.uint8) << 7)
        )
        if WRITE_MASK:
            tl.store(mask_ptr + lane_i64, mb, mask=lane_mask)
        keep = ((mb[:, None] >> bit_shifts[None, :]) & 1) != 0
        y = tl.where(keep, x_scaled_shared if SAME_P else (x_f32 * inv_keep).to(zero_val.dtype), zero_val)
        tl.store(out_ptr + elem_offs, y, mask=elem_mask)

    @triton.jit(
        do_not_specialize=[
            "numel",
            "n_lanes",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "thresh0",
            "thresh1",
            "thresh2",
            "thresh3",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "inv_keep3",
        ]
    )
    def _multi_branch_dropout_fwd_kernel(
        x_ptr,
        out_ptr,
        mask_ptr,
        gpu_seed_ptr,
        numel,
        n_lanes,
        seed0,
        seed1,
        seed2,
        seed3,
        thresh0,
        thresh1,
        thresh2,
        thresh3,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        inv_keep3,
        N_BRANCHES: tl.constexpr,
        SAME_P: tl.constexpr,
        WRITE_MASK: tl.constexpr,
        NUMEL_DIV8: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
        BLOCK_LANES: tl.constexpr,
    ):
        """Pure-bandwidth 1D multi-branch dropout reading ``x`` once across 1..4 branches into contiguous
        ``(N_BRANCHES, numel)`` output and optional 1-bit packed ``(N_BRANCHES, n_lanes)`` uint8 bitmasks."""
        pid = tl.program_id(0)
        lane_offs = pid * BLOCK_LANES + tl.arange(0, BLOCK_LANES)
        lane_mask = lane_offs < n_lanes
        lane_i64 = lane_offs.to(tl.int64)
        numel_aligned = tl.multiple_of(numel, 8) if NUMEL_DIV8 else numel
        numel_i64 = tl.full([], 1, tl.int64) * numel_aligned
        n_lanes_i64 = tl.full([], 1, tl.int64) * n_lanes
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
        if NUMEL_DIV8:
            elem_offs = tl.max_contiguous(tl.multiple_of(elem_offs, [1, 8]), [1, 8])
        elem_mask = lane_mask[:, None] if NUMEL_DIV8 else (elem_offs < numel_i64)
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        if USE_GPU_SEED:
            g_seed = tl.load(gpu_seed_ptr).to(tl.int32)
            s0 = ((g_seed * 0x9E3779B) ^ seed0) & 0x7FFFFFFF
            s1 = ((g_seed * 0x9E3779B) ^ seed1) & 0x7FFFFFFF
            s2 = ((g_seed * 0x9E3779B) ^ seed2) & 0x7FFFFFFF
            s3 = ((g_seed * 0x9E3779B) ^ seed3) & 0x7FFFFFFF
        else:
            s0 = seed0
            s1 = seed1
            s2 = seed2
            s3 = seed3

        x_vec = tl.load(x_ptr + elem_offs, mask=elem_mask, other=0.0)
        x_f32 = x_vec.to(tl.float32)
        zero_val = tl.zeros((1, 1), dtype=x_vec.dtype)
        x_scaled_shared = (x_f32 * inv_keep0).to(x_vec.dtype) if SAME_P else x_vec

        _philox_drop_branch_1bit(
            x_f32,
            x_scaled_shared,
            zero_val,
            out_ptr,
            mask_ptr,
            lane_offs,
            lane_i64,
            lane_mask,
            elem_offs,
            elem_mask,
            bit_shifts,
            s0,
            thresh0,
            inv_keep0,
            SAME_P,
            WRITE_MASK,
        )
        if N_BRANCHES >= 2:
            _philox_drop_branch_1bit(
                x_f32,
                x_scaled_shared,
                zero_val,
                out_ptr + numel_i64,
                mask_ptr + n_lanes_i64,
                lane_offs,
                lane_i64,
                lane_mask,
                elem_offs,
                elem_mask,
                bit_shifts,
                s1,
                thresh1,
                inv_keep1,
                SAME_P,
                WRITE_MASK,
            )
        if N_BRANCHES >= 3:
            _philox_drop_branch_1bit(
                x_f32,
                x_scaled_shared,
                zero_val,
                out_ptr + 2 * numel_i64,
                mask_ptr + 2 * n_lanes_i64,
                lane_offs,
                lane_i64,
                lane_mask,
                elem_offs,
                elem_mask,
                bit_shifts,
                s2,
                thresh2,
                inv_keep2,
                SAME_P,
                WRITE_MASK,
            )
        if N_BRANCHES >= 4:
            _philox_drop_branch_1bit(
                x_f32,
                x_scaled_shared,
                zero_val,
                out_ptr + 3 * numel_i64,
                mask_ptr + 3 * n_lanes_i64,
                lane_offs,
                lane_i64,
                lane_mask,
                elem_offs,
                elem_mask,
                bit_shifts,
                s3,
                thresh3,
                inv_keep3,
                SAME_P,
                WRITE_MASK,
            )

    @triton.jit(
        do_not_specialize=[
            "numel",
            "n_lanes",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "inv_keep3",
        ]
    )
    def _apply_bitmask_scale_kernel(
        x_ptr,
        mask_ptr,
        out_ptr,
        numel,
        n_lanes,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        inv_keep3,
        N_BRANCHES: tl.constexpr,
        SAME_P: tl.constexpr,
        NUMEL_DIV8: tl.constexpr,
        BLOCK_LANES: tl.constexpr,
    ):
        """Zero-Philox pure-bandwidth 1-bit mask replay: ``out[b] = bitmask[b] ? x * inv_keep[b] : 0``."""
        pid = tl.program_id(0)
        lane_offs = pid * BLOCK_LANES + tl.arange(0, BLOCK_LANES)
        lane_mask = lane_offs < n_lanes
        lane_i64 = lane_offs.to(tl.int64)
        numel_aligned = tl.multiple_of(numel, 8) if NUMEL_DIV8 else numel
        numel_i64 = tl.full([], 1, tl.int64) * numel_aligned
        n_lanes_i64 = tl.full([], 1, tl.int64) * n_lanes
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
        if NUMEL_DIV8:
            elem_offs = tl.max_contiguous(tl.multiple_of(elem_offs, [1, 8]), [1, 8])
        elem_mask = lane_mask[:, None] if NUMEL_DIV8 else (elem_offs < numel_i64)
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        x_vec = tl.load(x_ptr + elem_offs, mask=elem_mask, other=0.0)
        x_f32 = x_vec.to(tl.float32)
        zero_val = tl.zeros((1, 1), dtype=x_vec.dtype)
        x_scaled_shared = (x_f32 * inv_keep0).to(x_vec.dtype) if SAME_P else x_vec

        mb0 = tl.load(mask_ptr + lane_i64, mask=lane_mask, other=0)
        keep0 = ((mb0[:, None] >> bit_shifts[None, :]) & 1) != 0
        y0 = tl.where(keep0, x_scaled_shared if SAME_P else (x_f32 * inv_keep0).to(x_vec.dtype), zero_val)
        tl.store(out_ptr + elem_offs, y0, mask=elem_mask)

        if N_BRANCHES >= 2:
            mb1 = tl.load(mask_ptr + n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep1 = ((mb1[:, None] >> bit_shifts[None, :]) & 1) != 0
            y1 = tl.where(keep1, x_scaled_shared if SAME_P else (x_f32 * inv_keep1).to(x_vec.dtype), zero_val)
            tl.store(out_ptr + numel_i64 + elem_offs, y1, mask=elem_mask)

        if N_BRANCHES >= 3:
            mb2 = tl.load(mask_ptr + 2 * n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep2 = ((mb2[:, None] >> bit_shifts[None, :]) & 1) != 0
            y2 = tl.where(keep2, x_scaled_shared if SAME_P else (x_f32 * inv_keep2).to(x_vec.dtype), zero_val)
            tl.store(out_ptr + 2 * numel_i64 + elem_offs, y2, mask=elem_mask)

        if N_BRANCHES >= 4:
            mb3 = tl.load(mask_ptr + 3 * n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep3 = ((mb3[:, None] >> bit_shifts[None, :]) & 1) != 0
            y3 = tl.where(keep3, x_scaled_shared if SAME_P else (x_f32 * inv_keep3).to(x_vec.dtype), zero_val)
            tl.store(out_ptr + 3 * numel_i64 + elem_offs, y3, mask=elem_mask)

    @triton.jit(
        do_not_specialize=[
            "numel",
            "n_lanes",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _multi_branch_masked_scale_add_1bit_kernel(
        dx_ptr,
        dx_lora_ptr,
        mask_ptr,
        numel,
        n_lanes,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        NUMEL_DIV8: tl.constexpr,
        BLOCK_LANES: tl.constexpr,
    ):
        """Pure-bandwidth in-place ``dX += sum_b (bitmask_b ? eff_scale_b * dX_lora_b : 0)`` in one pass over ``dX``."""
        pid = tl.program_id(0)
        lane_offs = pid * BLOCK_LANES + tl.arange(0, BLOCK_LANES)
        lane_mask = lane_offs < n_lanes
        lane_i64 = lane_offs.to(tl.int64)
        numel_aligned = tl.multiple_of(numel, 8) if NUMEL_DIV8 else numel
        numel_i64 = tl.full([], 1, tl.int64) * numel_aligned
        n_lanes_i64 = tl.full([], 1, tl.int64) * n_lanes
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
        if NUMEL_DIV8:
            elem_offs = tl.max_contiguous(tl.multiple_of(elem_offs, [1, 8]), [1, 8])
        elem_mask = lane_mask[:, None] if NUMEL_DIV8 else (elem_offs < numel_i64)
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        dx_acc = tl.load(dx_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)

        mb0 = tl.load(mask_ptr + lane_i64, mask=lane_mask, other=0)
        keep0 = ((mb0[:, None] >> bit_shifts[None, :]) & 1) != 0
        dl0 = tl.load(dx_lora_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
        dx_acc += tl.where(keep0, dl0 * eff_scale0, 0.0)

        if N_BRANCHES >= 2:
            mb1 = tl.load(mask_ptr + n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep1 = ((mb1[:, None] >> bit_shifts[None, :]) & 1) != 0
            dl1 = tl.load(dx_lora_ptr + numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(keep1, dl1 * eff_scale1, 0.0)

        if N_BRANCHES >= 3:
            mb2 = tl.load(mask_ptr + 2 * n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep2 = ((mb2[:, None] >> bit_shifts[None, :]) & 1) != 0
            dl2 = tl.load(dx_lora_ptr + 2 * numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(keep2, dl2 * eff_scale2, 0.0)

        if N_BRANCHES >= 4:
            mb3 = tl.load(mask_ptr + 3 * n_lanes_i64 + lane_i64, mask=lane_mask, other=0)
            keep3 = ((mb3[:, None] >> bit_shifts[None, :]) & 1) != 0
            dl3 = tl.load(dx_lora_ptr + 3 * numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(keep3, dl3 * eff_scale3, 0.0)

        tl.store(dx_ptr + elem_offs, dx_acc.to(dx_ptr.dtype.element_ty), mask=elem_mask)

    @triton.jit(
        do_not_specialize=[
            "numel",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _multi_branch_masked_scale_add_u8_kernel(
        dx_ptr,
        dx_lora_ptr,
        mask_ptr,
        numel,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        NUMEL_DIV8: tl.constexpr,
        BLOCK_LANES: tl.constexpr,
    ):
        """Pure-bandwidth in-place ``dX += sum_b (mask_u8_b ? eff_scale_b * dX_lora_b : 0)`` for uint8 masks."""
        pid = tl.program_id(0)
        lane_offs = pid * BLOCK_LANES + tl.arange(0, BLOCK_LANES)
        n_lanes = tl.cdiv(numel, 8)
        lane_mask = lane_offs < n_lanes
        lane_i64 = lane_offs.to(tl.int64)
        numel_aligned = tl.multiple_of(numel, 8) if NUMEL_DIV8 else numel
        numel_i64 = tl.full([], 1, tl.int64) * numel_aligned
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
        if NUMEL_DIV8:
            elem_offs = tl.max_contiguous(tl.multiple_of(elem_offs, [1, 8]), [1, 8])
        elem_mask = lane_mask[:, None] if NUMEL_DIV8 else (elem_offs < numel_i64)

        dx_acc = tl.load(dx_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)

        k0 = tl.load(mask_ptr + elem_offs, mask=elem_mask, other=0) != 0
        dl0 = tl.load(dx_lora_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
        dx_acc += tl.where(k0, dl0 * eff_scale0, 0.0)

        if N_BRANCHES >= 2:
            k1 = tl.load(mask_ptr + numel_i64 + elem_offs, mask=elem_mask, other=0) != 0
            dl1 = tl.load(dx_lora_ptr + numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(k1, dl1 * eff_scale1, 0.0)

        if N_BRANCHES >= 3:
            k2 = tl.load(mask_ptr + 2 * numel_i64 + elem_offs, mask=elem_mask, other=0) != 0
            dl2 = tl.load(dx_lora_ptr + 2 * numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(k2, dl2 * eff_scale2, 0.0)

        if N_BRANCHES >= 4:
            k3 = tl.load(mask_ptr + 3 * numel_i64 + elem_offs, mask=elem_mask, other=0) != 0
            dl3 = tl.load(dx_lora_ptr + 3 * numel_i64 + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
            dx_acc += tl.where(k3, dl3 * eff_scale3, 0.0)

        tl.store(dx_ptr + elem_offs, dx_acc.to(dx_ptr.dtype.element_ty), mask=elem_mask)

    @triton.jit
    def _philox_mask_and_dot_fwd_branch(
        acc,
        x_tile,
        zero_val,
        a_b_ptr,
        mask_b_ptr,
        lane_offs_i32,
        lane_offs_i64,
        byte_mask,
        cols,
        col_mask,
        r_offs,
        r_mask,
        bit_shifts,
        seed,
        thresh,
        K_i64,
        BM: tl.constexpr,
        BK: tl.constexpr,
        WRITE_MASK: tl.constexpr,
    ):
        """Generate 1-bit Philox4x32-7 keep mask for ``[BM, BK]`` in registers, store ``[BM, BK//8]`` uint8 bytes
        when ``WRITE_MASK`` is set, mask ``x_tile`` in-register without touching HBM, and accumulate ``tl.dot``."""
        r0, r1, r2, r3 = tl.randint4x(seed, lane_offs_i32, n_rounds=7)
        u0 = r0.to(tl.uint32, bitcast=True)
        u1 = r1.to(tl.uint32, bitcast=True)
        u2 = r2.to(tl.uint32, bitcast=True)
        u3 = r3.to(tl.uint32, bitcast=True)
        mb = (
            ((u0 & 0xFFFF).to(tl.int32) >= thresh).to(tl.uint8)
            | (((u0 >> 16).to(tl.int32) >= thresh).to(tl.uint8) << 1)
            | (((u1 & 0xFFFF).to(tl.int32) >= thresh).to(tl.uint8) << 2)
            | (((u1 >> 16).to(tl.int32) >= thresh).to(tl.uint8) << 3)
            | (((u2 & 0xFFFF).to(tl.int32) >= thresh).to(tl.uint8) << 4)
            | (((u2 >> 16).to(tl.int32) >= thresh).to(tl.uint8) << 5)
            | (((u3 & 0xFFFF).to(tl.int32) >= thresh).to(tl.uint8) << 6)
            | (((u3 >> 16).to(tl.int32) >= thresh).to(tl.uint8) << 7)
        )
        if WRITE_MASK:
            tl.store(mask_b_ptr + lane_offs_i64, mb, mask=byte_mask)
        bits_u8 = tl.reshape((mb[:, :, None] >> bit_shifts[None, None, :]) & 1, (BM, BK))
        keep = bits_u8 != 0
        x_m = tl.where(keep, x_tile, zero_val)
        # Load A_b [R, K] transposed as [BK, R_PAD] so tl.dot(x_m [BM, BK], a_t [BK, R_PAD]) -> [BM, R_PAD].
        a_t = tl.load(
            a_b_ptr + r_offs[None, :] * K_i64 + cols[:, None],
            mask=col_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        return tl.dot(x_m, a_t, acc)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "n_lanes",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "thresh0",
            "thresh1",
            "thresh2",
            "thresh3",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "inv_keep3",
        ]
    )
    def _fused_philox_lora_a_fwd_kernel(
        x_ptr,
        a_ptr,
        h_out_ptr,
        mask_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        n_lanes,
        seed0,
        seed1,
        seed2,
        seed3,
        thresh0,
        thresh1,
        thresh2,
        thresh3,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        inv_keep3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        WRITE_MASK: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Zero-HBM-drop fused ``h_b = dropout_1bit(X, seed_b) @ A_b^T`` reading ``X`` once across 1..4 branches.
        Uses ``BM=32 < 64`` so SM90 stays on zero-spill MMA with ``<= 48`` accumulator registers per thread."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_sk = tl.program_id(1)
        pid_sk_i64 = pid_sk.to(tl.int64)

        rows = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        row_mask = rows < n_rows
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R
        K_i64 = tl.full([], 1, tl.int64) * in_features
        lanes_per_row = K_i64 // 8
        m_stride_b = tl.full([], 1, tl.int64) * n_lanes
        a_stride_b = R * K_i64
        h_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        if USE_GPU_SEED:
            g_seed = tl.load(gpu_seed_ptr).to(tl.int32)
            s0 = ((g_seed * 0x9E3779B) ^ seed0) & 0x7FFFFFFF
            s1 = ((g_seed * 0x9E3779B) ^ seed1) & 0x7FFFFFFF
            s2 = ((g_seed * 0x9E3779B) ^ seed2) & 0x7FFFFFFF
            s3 = ((g_seed * 0x9E3779B) ^ seed3) & 0x7FFFFFFF
        else:
            s0 = seed0
            s1 = seed1
            s2 = seed2
            s3 = seed3

        acc0 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc1 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc2 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc3 = tl.zeros((BM, R_PAD), dtype=tl.float32)

        total_k_tiles = tl.cdiv(in_features, BK)
        tiles_per_split = tl.cdiv(total_k_tiles, SPLIT_K)
        tile_start = pid_sk * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, total_k_tiles)

        zero_val = tl.zeros((1, 1), dtype=x_ptr.dtype.element_ty)
        k_arange = tl.arange(0, BK).to(tl.int64)
        byte_arange = tl.arange(0, BK // 8).to(tl.int64)

        for tile_idx in range(tile_start, tile_end):
            k0 = tile_idx * BK
            cols = k0 + k_arange
            col_mask = cols < K_i64
            x_tile = tl.load(
                x_ptr + rows[:, None] * K_i64 + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0
            )

            byte_cols = tile_idx * (BK // 8) + byte_arange
            byte_mask = row_mask[:, None] & (byte_cols[None, :] < lanes_per_row)
            lane_offs_i64 = rows[:, None] * lanes_per_row + byte_cols[None, :]
            lane_offs_i32 = lane_offs_i64.to(tl.int32)

            acc0 = _philox_mask_and_dot_fwd_branch(
                acc0,
                x_tile,
                zero_val,
                a_ptr,
                mask_ptr,
                lane_offs_i32,
                lane_offs_i64,
                byte_mask,
                cols,
                col_mask,
                r_offs,
                r_mask,
                bit_shifts,
                s0,
                thresh0,
                K_i64,
                BM,
                BK,
                WRITE_MASK,
            )
            if N_BRANCHES >= 2:
                acc1 = _philox_mask_and_dot_fwd_branch(
                    acc1,
                    x_tile,
                    zero_val,
                    a_ptr + a_stride_b,
                    mask_ptr + m_stride_b,
                    lane_offs_i32,
                    lane_offs_i64,
                    byte_mask,
                    cols,
                    col_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    s1,
                    thresh1,
                    K_i64,
                    BM,
                    BK,
                    WRITE_MASK,
                )
            if N_BRANCHES >= 3:
                acc2 = _philox_mask_and_dot_fwd_branch(
                    acc2,
                    x_tile,
                    zero_val,
                    a_ptr + 2 * a_stride_b,
                    mask_ptr + 2 * m_stride_b,
                    lane_offs_i32,
                    lane_offs_i64,
                    byte_mask,
                    cols,
                    col_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    s2,
                    thresh2,
                    K_i64,
                    BM,
                    BK,
                    WRITE_MASK,
                )
            if N_BRANCHES >= 4:
                acc3 = _philox_mask_and_dot_fwd_branch(
                    acc3,
                    x_tile,
                    zero_val,
                    a_ptr + 3 * a_stride_b,
                    mask_ptr + 3 * m_stride_b,
                    lane_offs_i32,
                    lane_offs_i64,
                    byte_mask,
                    cols,
                    col_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    s3,
                    thresh3,
                    K_i64,
                    BM,
                    BK,
                    WRITE_MASK,
                )

        out_base = h_out_ptr + pid_sk_i64 * (N_BRANCHES * h_stride_b)
        out_offs = rows[:, None] * R + r_offs[None, :]
        out_mask = row_mask[:, None] & r_mask[None, :]
        out_ty = h_out_ptr.dtype.element_ty

        tl.store(out_base + out_offs, (acc0 * inv_keep0).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 2:
            tl.store(out_base + h_stride_b + out_offs, (acc1 * inv_keep1).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 3:
            tl.store(out_base + 2 * h_stride_b + out_offs, (acc2 * inv_keep2).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 4:
            tl.store(out_base + 3 * h_stride_b + out_offs, (acc3 * inv_keep3).to(out_ty), mask=out_mask)

    @triton.jit
    def _da_branch_mask_dot_acc(
        acc,
        x_tile,
        zero_val,
        dh_b_ptr,
        mask_b_ptr,
        rows,
        row_mask,
        byte_cols,
        byte_mask,
        r_offs,
        r_mask,
        bit_shifts,
        lanes_per_row,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Apply 1-bit mask to ``x_tile [BM, BK]`` in registers and accumulate ``x_m^T @ dH_b`` into ``[BK, R_PAD]``."""
        mb = tl.load(mask_b_ptr + rows[:, None] * lanes_per_row + byte_cols[None, :], mask=byte_mask, other=0)
        bits_u8 = tl.reshape((mb[:, :, None] >> bit_shifts[None, None, :]) & 1, (BM, BK))
        keep = bits_u8 != 0
        x_m = tl.where(keep, x_tile, zero_val)
        dh_t = tl.load(
            dh_b_ptr + rows[:, None] * R + r_offs[None, :],
            mask=row_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        return tl.dot(tl.trans(x_m), dh_t, acc)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "n_lanes",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _fused_1bit_lora_da_bwd_kernel(
        x_ptr,
        dh_ptr,
        mask_ptr,
        da_out_ptr,
        n_rows,
        in_features,
        n_lanes,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_M: tl.constexpr,
    ):
        """Zero-HBM-drop fused ``dA_b = eff_scale_b * (dH_b^T @ masked(X, bitmask_b))`` reading ``X`` once across
        1..4 branches with ``BK=32 < 64`` (zero WGMMA / zero register spills)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_sm = tl.program_id(1)
        pid_sm_i64 = pid_sm.to(tl.int64)

        cols = pid_k * BK + tl.arange(0, BK).to(tl.int64)
        K_i64 = tl.full([], 1, tl.int64) * in_features
        col_mask = cols < K_i64
        lanes_per_row = K_i64 // 8
        byte_cols = pid_k * (BK // 8) + tl.arange(0, BK // 8).to(tl.int64)
        byte_col_mask = byte_cols < lanes_per_row

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R
        dh_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        m_stride_b = tl.full([], 1, tl.int64) * n_lanes
        da_stride_b = R * K_i64
        bit_shifts = tl.arange(0, 8).to(tl.uint8)
        zero_val = tl.zeros((1, 1), dtype=x_ptr.dtype.element_ty)

        acc0 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc1 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc2 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc3 = tl.zeros((BK, R_PAD), dtype=tl.float32)

        total_m_tiles = tl.cdiv(n_rows, BM)
        tiles_per_split = tl.cdiv(total_m_tiles, SPLIT_M)
        tile_start = pid_sm * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, total_m_tiles)
        m_arange = tl.arange(0, BM).to(tl.int64)

        for tile_idx in range(tile_start, tile_end):
            rows = tile_idx * BM + m_arange
            row_mask = rows < n_rows
            x_tile = tl.load(
                x_ptr + rows[:, None] * K_i64 + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            byte_mask = row_mask[:, None] & byte_col_mask[None, :]
            acc0 = _da_branch_mask_dot_acc(
                acc0,
                x_tile,
                zero_val,
                dh_ptr,
                mask_ptr,
                rows,
                row_mask,
                byte_cols,
                byte_mask,
                r_offs,
                r_mask,
                bit_shifts,
                lanes_per_row,
                R,
                BM,
                BK,
            )
            if N_BRANCHES >= 2:
                acc1 = _da_branch_mask_dot_acc(
                    acc1,
                    x_tile,
                    zero_val,
                    dh_ptr + dh_stride_b,
                    mask_ptr + m_stride_b,
                    rows,
                    row_mask,
                    byte_cols,
                    byte_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    lanes_per_row,
                    R,
                    BM,
                    BK,
                )
            if N_BRANCHES >= 3:
                acc2 = _da_branch_mask_dot_acc(
                    acc2,
                    x_tile,
                    zero_val,
                    dh_ptr + 2 * dh_stride_b,
                    mask_ptr + 2 * m_stride_b,
                    rows,
                    row_mask,
                    byte_cols,
                    byte_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    lanes_per_row,
                    R,
                    BM,
                    BK,
                )
            if N_BRANCHES >= 4:
                acc3 = _da_branch_mask_dot_acc(
                    acc3,
                    x_tile,
                    zero_val,
                    dh_ptr + 3 * dh_stride_b,
                    mask_ptr + 3 * m_stride_b,
                    rows,
                    row_mask,
                    byte_cols,
                    byte_mask,
                    r_offs,
                    r_mask,
                    bit_shifts,
                    lanes_per_row,
                    R,
                    BM,
                    BK,
                )

        # Store [R, K] by writing transposed [R_PAD, BK] slice into da_out[pid_sm, b, r, k].
        out_base = da_out_ptr + pid_sm_i64 * (N_BRANCHES * da_stride_b)
        out_offs = r_offs[:, None] * K_i64 + cols[None, :]
        out_mask = r_mask[:, None] & col_mask[None, :]
        out_ty = da_out_ptr.dtype.element_ty

        tl.store(out_base + out_offs, tl.trans(acc0 * eff_scale0).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 2:
            tl.store(out_base + da_stride_b + out_offs, tl.trans(acc1 * eff_scale1).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 3:
            tl.store(out_base + 2 * da_stride_b + out_offs, tl.trans(acc2 * eff_scale2).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 4:
            tl.store(out_base + 3 * da_stride_b + out_offs, tl.trans(acc3 * eff_scale3).to(out_ty), mask=out_mask)

    @triton.jit
    def _dx_branch_dot_mask_acc(
        dx_acc,
        dh_b_ptr,
        a_b_ptr,
        mask_b_ptr,
        rows,
        row_mask,
        cols,
        col_mask,
        byte_cols,
        byte_mask,
        bit_shifts,
        eff_scale,
        K_i64,
        lanes_per_row,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Compute ``tl.dot(dH_b, A_b)`` in registers (``BM=32 < 64`` -> zero WGMMA, zero spills) and accumulate
        1-bit-masked scaled result directly into ``dx_acc`` without materializing ``dX_lora`` in HBM."""
        o_k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in tl.static_range(0, R_PAD, BK):
            k_offs = k0 + o_k
            k_mask = k_offs < R
            dh_t = tl.load(
                dh_b_ptr + rows[:, None] * R + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_t = tl.load(
                a_b_ptr + k_offs[:, None] * K_i64 + cols[None, :],
                mask=k_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(dh_t, a_t, acc)
        mb = tl.load(
            mask_b_ptr + rows[:, None] * lanes_per_row + byte_cols[None, :],
            mask=byte_mask,
            other=0,
        )
        bits_u8 = tl.reshape((mb[:, :, None] >> bit_shifts[None, None, :]) & 1, (BM, BN))
        keep = bits_u8 != 0
        return dx_acc + tl.where(keep, acc * eff_scale, 0.0)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "n_lanes",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _fused_1bit_lora_dx_add_kernel(
        dx_ptr,
        dh_ptr,
        a_ptr,
        mask_ptr,
        n_rows,
        in_features,
        n_lanes,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused ``dX += sum_{b=0..B-1} (bitmask_b ? eff_scale_b * (dH_b @ A_b) : 0)`` in one HBM pass over ``dX``
        (zero ``dX_lora`` allocation/write/read). Requires ``in_features % 8 == 0`` for byte-aligned bitmask tiles."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        rows = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        row_mask = rows < n_rows
        cols = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        K_i64 = tl.full([], 1, tl.int64) * in_features
        col_mask = cols < K_i64
        tile_mask = row_mask[:, None] & col_mask[None, :]

        lanes_per_row = K_i64 // 8
        byte_cols = pid_n * (BN // 8) + tl.arange(0, BN // 8).to(tl.int64)
        byte_mask = row_mask[:, None] & (byte_cols[None, :] < lanes_per_row)
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        dh_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        a_stride_b = R * K_i64
        m_stride_b = tl.full([], 1, tl.int64) * n_lanes

        dx_acc = tl.load(dx_ptr + rows[:, None] * K_i64 + cols[None, :], mask=tile_mask, other=0.0).to(tl.float32)

        dx_acc = _dx_branch_dot_mask_acc(
            dx_acc,
            dh_ptr,
            a_ptr,
            mask_ptr,
            rows,
            row_mask,
            cols,
            col_mask,
            byte_cols,
            byte_mask,
            bit_shifts,
            eff_scale0,
            K_i64,
            lanes_per_row,
            R,
            R_PAD,
            BM,
            BN,
            BK,
        )
        if N_BRANCHES >= 2:
            dx_acc = _dx_branch_dot_mask_acc(
                dx_acc,
                dh_ptr + dh_stride_b,
                a_ptr + a_stride_b,
                mask_ptr + m_stride_b,
                rows,
                row_mask,
                cols,
                col_mask,
                byte_cols,
                byte_mask,
                bit_shifts,
                eff_scale1,
                K_i64,
                lanes_per_row,
                R,
                R_PAD,
                BM,
                BN,
                BK,
            )
        if N_BRANCHES >= 3:
            dx_acc = _dx_branch_dot_mask_acc(
                dx_acc,
                dh_ptr + 2 * dh_stride_b,
                a_ptr + 2 * a_stride_b,
                mask_ptr + 2 * m_stride_b,
                rows,
                row_mask,
                cols,
                col_mask,
                byte_cols,
                byte_mask,
                bit_shifts,
                eff_scale2,
                K_i64,
                lanes_per_row,
                R,
                R_PAD,
                BM,
                BN,
                BK,
            )
        if N_BRANCHES >= 4:
            dx_acc = _dx_branch_dot_mask_acc(
                dx_acc,
                dh_ptr + 3 * dh_stride_b,
                a_ptr + 3 * a_stride_b,
                mask_ptr + 3 * m_stride_b,
                rows,
                row_mask,
                cols,
                col_mask,
                byte_cols,
                byte_mask,
                bit_shifts,
                eff_scale3,
                K_i64,
                lanes_per_row,
                R,
                R_PAD,
                BM,
                BN,
                BK,
            )

        tl.store(dx_ptr + rows[:, None] * K_i64 + cols[None, :], dx_acc.to(dx_ptr.dtype.element_ty), mask=tile_mask)

    @triton.jit
    def _sc_resolve_seed(seed_i32, gpu_seed_ptr, USE_GPU_SEED: tl.constexpr):
        s_t = tl.full([], 0, tl.int32) + seed_i32
        if USE_GPU_SEED:
            g_seed = tl.load(gpu_seed_ptr).to(tl.int32)
            return ((g_seed * 0x9E3779B) ^ s_t) & 0x7FFFFFFF
        return s_t

    @triton.jit
    def _sc_geom_skip_4(row_seed_i64, ctr_i32, inv_log1mp):
        """Draw 4 exact i.i.d. Geometric(p) inter-arrival skips in one Philox4x32-7 call.

        Uses top 24 bits + 1 -> exact integer in ``[1, 2^24]`` so ``U in [2^-24, 1.0]`` is exact in IEEE fp32
        with strictly finite ``log(U)`` and zero NaN/inf risk."""
        inv_2_24: tl.constexpr = 5.960464477539063e-08
        r0, r1, r2, r3 = tl.randint4x(row_seed_i64, ctr_i32, n_rounds=7)
        u0 = ((r0.to(tl.uint32, bitcast=True) >> 8).to(tl.int32) + 1).to(tl.float32) * inv_2_24
        u1 = ((r1.to(tl.uint32, bitcast=True) >> 8).to(tl.int32) + 1).to(tl.float32) * inv_2_24
        u2 = ((r2.to(tl.uint32, bitcast=True) >> 8).to(tl.int32) + 1).to(tl.float32) * inv_2_24
        u3 = ((r3.to(tl.uint32, bitcast=True) >> 8).to(tl.int32) + 1).to(tl.float32) * inv_2_24
        s0 = tl.maximum(tl.floor(tl.log(u0) * inv_log1mp).to(tl.int32), 0)
        s1 = tl.maximum(tl.floor(tl.log(u1) * inv_log1mp).to(tl.int32), 0)
        s2 = tl.maximum(tl.floor(tl.log(u2) * inv_log1mp).to(tl.int32), 0)
        s3 = tl.maximum(tl.floor(tl.log(u3) * inv_log1mp).to(tl.int32), 0)
        return s0, s1, s2, s3

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log1mp0",
            "inv_log1mp1",
            "inv_log1mp2",
            "inv_log1mp3",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "inv_keep3",
        ]
    )
    def _sc_lora_fwd_sub_kernel(
        x_ptr,
        a_t_ptr,
        h_dense_ptr,
        h_out_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log1mp0,
        inv_log1mp1,
        inv_log1mp2,
        inv_log1mp3,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        inv_keep3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Sparse-Complement forward correction: ``H_out[b, m] = inv_keep_b * (H_dense_fp32[m, b*R:(b+1)*R] - sum_{k in
        dropped(b,m)} X[m, k] * A_t[k, b*R:(b+1)*R])`` computed in FP32 before final cast (zero cancellation)."""
        row_id = tl.program_id(0).to(tl.int64)
        b_id = tl.program_id(1)
        b_i64 = b_id.to(tl.int64)
        total_r: tl.constexpr = N_BRANCHES * R
        K_i64 = tl.full([], 1, tl.int64) * in_features
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R

        s_raw = tl.where(b_id == 0, seed0, tl.where(b_id == 1, seed1, tl.where(b_id == 2, seed2, seed3)))
        inv_log1mp = tl.where(
            b_id == 0, inv_log1mp0, tl.where(b_id == 1, inv_log1mp1, tl.where(b_id == 2, inv_log1mp2, inv_log1mp3))
        )
        inv_keep = tl.where(
            b_id == 0, inv_keep0, tl.where(b_id == 1, inv_keep1, tl.where(b_id == 2, inv_keep2, inv_keep3))
        )
        s_eff = _sc_resolve_seed(s_raw, gpu_seed_ptr, USE_GPU_SEED)
        row_seed = (s_eff.to(tl.int64) << 32) | (row_id & 0xFFFFFFFF)

        x_row_ptr = x_ptr + row_id * K_i64
        a_col_base = a_t_ptr + b_i64 * R + r_offs
        acc = tl.zeros((R_PAD,), dtype=tl.float32)

        k = tl.full([], 0, tl.int32)
        ctr = tl.full([], 0, tl.int32)
        while k < in_features:
            s0, s1, s2, s3 = _sc_geom_skip_4(row_seed, ctr, inv_log1mp)
            k0 = k + s0
            k1 = k0 + 1 + s1
            k2 = k1 + 1 + s2
            k3 = k2 + 1 + s3
            m0 = k0 < in_features
            m1 = k1 < in_features
            m2 = k2 < in_features
            m3 = k3 < in_features

            x0 = tl.load(x_row_ptr + k0.to(tl.int64), mask=m0, other=0.0).to(tl.float32)
            x1 = tl.load(x_row_ptr + k1.to(tl.int64), mask=m1, other=0.0).to(tl.float32)
            x2 = tl.load(x_row_ptr + k2.to(tl.int64), mask=m2, other=0.0).to(tl.float32)
            x3 = tl.load(x_row_ptr + k3.to(tl.int64), mask=m3, other=0.0).to(tl.float32)

            a0 = tl.load(a_col_base + k0.to(tl.int64) * total_r, mask=r_mask & m0, other=0.0).to(tl.float32)
            a1 = tl.load(a_col_base + k1.to(tl.int64) * total_r, mask=r_mask & m1, other=0.0).to(tl.float32)
            a2 = tl.load(a_col_base + k2.to(tl.int64) * total_r, mask=r_mask & m2, other=0.0).to(tl.float32)
            a3 = tl.load(a_col_base + k3.to(tl.int64) * total_r, mask=r_mask & m3, other=0.0).to(tl.float32)

            acc = tl.fma(x0, a0, acc)
            acc = tl.fma(x1, a1, acc)
            acc = tl.fma(x2, a2, acc)
            acc = tl.fma(x3, a3, acc)
            k = k3 + 1
            ctr = ctr + 1

        h_dense = tl.load(h_dense_ptr + row_id * total_r + b_i64 * R + r_offs, mask=r_mask, other=0.0)
        h_val = ((h_dense - acc) * inv_keep).to(h_out_ptr.dtype.element_ty)
        h_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        tl.store(h_out_ptr + b_i64 * h_stride_b + row_id * R + r_offs, h_val, mask=r_mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log1mp0",
            "inv_log1mp1",
            "inv_log1mp2",
            "inv_log1mp3",
        ]
    )
    def _sc_lora_da_sub_kernel(
        x_ptr,
        dh_cat_ptr,
        da_t_fp32_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log1mp0,
        inv_log1mp1,
        inv_log1mp2,
        inv_log1mp3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Sparse-Complement ``dA`` correction: subtract ``X[m, k] * dH[m, b*R:(b+1)*R]`` in-place into L2-hot FP32
        ``da_t_fp32[k, b*R:(b+1)*R]`` only at the dropped coordinates from the exact forward Philox stream."""
        row_id = tl.program_id(0).to(tl.int64)
        b_id = tl.program_id(1)
        b_i64 = b_id.to(tl.int64)
        total_r: tl.constexpr = N_BRANCHES * R
        K_i64 = tl.full([], 1, tl.int64) * in_features
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R

        s_raw = tl.where(b_id == 0, seed0, tl.where(b_id == 1, seed1, tl.where(b_id == 2, seed2, seed3)))
        inv_log1mp = tl.where(
            b_id == 0, inv_log1mp0, tl.where(b_id == 1, inv_log1mp1, tl.where(b_id == 2, inv_log1mp2, inv_log1mp3))
        )
        s_eff = _sc_resolve_seed(s_raw, gpu_seed_ptr, USE_GPU_SEED)
        row_seed = (s_eff.to(tl.int64) << 32) | (row_id & 0xFFFFFFFF)

        dh_row = tl.load(dh_cat_ptr + row_id * total_r + b_i64 * R + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        x_row_ptr = x_ptr + row_id * K_i64
        da_col_base = da_t_fp32_ptr + b_i64 * R + r_offs

        k = tl.full([], 0, tl.int32)
        ctr = tl.full([], 0, tl.int32)
        while k < in_features:
            s0, s1, s2, s3 = _sc_geom_skip_4(row_seed, ctr, inv_log1mp)
            k0 = k + s0
            k1 = k0 + 1 + s1
            k2 = k1 + 1 + s2
            k3 = k2 + 1 + s3
            m0 = k0 < in_features
            m1 = k1 < in_features
            m2 = k2 < in_features
            m3 = k3 < in_features

            x0 = tl.load(x_row_ptr + k0.to(tl.int64), mask=m0, other=0.0).to(tl.float32)
            x1 = tl.load(x_row_ptr + k1.to(tl.int64), mask=m1, other=0.0).to(tl.float32)
            x2 = tl.load(x_row_ptr + k2.to(tl.int64), mask=m2, other=0.0).to(tl.float32)
            x3 = tl.load(x_row_ptr + k3.to(tl.int64), mask=m3, other=0.0).to(tl.float32)

            tl.atomic_add(da_col_base + k0.to(tl.int64) * total_r, -x0 * dh_row, mask=r_mask & m0)
            tl.atomic_add(da_col_base + k1.to(tl.int64) * total_r, -x1 * dh_row, mask=r_mask & m1)
            tl.atomic_add(da_col_base + k2.to(tl.int64) * total_r, -x2 * dh_row, mask=r_mask & m2)
            tl.atomic_add(da_col_base + k3.to(tl.int64) * total_r, -x3 * dh_row, mask=r_mask & m3)
            k = k3 + 1
            ctr = ctr + 1

    @triton.jit
    def _sc_lora_dx_sub_branch(
        dx_row_ptr,
        dh_cat_row_ptr,
        a_t_ptr,
        gpu_seed_ptr,
        row_id,
        in_features,
        seed_raw,
        inv_log1mp,
        eff_scale,
        r_offs,
        r_mask,
        B_IDX: tl.constexpr,
        TOTAL_R: tl.constexpr,
        R: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Subtract ``eff_scale * (dH_b[m] . A_t_b[k])`` from ``dX[m, k]`` at branch ``B_IDX``'s dropped coords.
        Because ``k0 < k1 < k2 < k3`` strictly, all 4 updates within an iteration are disjoint and race-free."""
        s_eff = _sc_resolve_seed(seed_raw, gpu_seed_ptr, USE_GPU_SEED)
        row_seed = (s_eff.to(tl.int64) << 32) | (row_id & 0xFFFFFFFF)
        dh_row = tl.load(dh_cat_row_ptr + B_IDX * R + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        a_col_base = a_t_ptr + B_IDX * R + r_offs
        dx_ty = dx_row_ptr.dtype.element_ty

        k = tl.full([], 0, tl.int32)
        ctr = tl.full([], 0, tl.int32)
        while k < in_features:
            s0, s1, s2, s3 = _sc_geom_skip_4(row_seed, ctr, inv_log1mp)
            k0 = k + s0
            k1 = k0 + 1 + s1
            k2 = k1 + 1 + s2
            k3 = k2 + 1 + s3
            m0 = k0 < in_features
            m1 = k1 < in_features
            m2 = k2 < in_features
            m3 = k3 < in_features

            a0 = tl.load(a_col_base + k0.to(tl.int64) * TOTAL_R, mask=r_mask & m0, other=0.0).to(tl.float32)
            a1 = tl.load(a_col_base + k1.to(tl.int64) * TOTAL_R, mask=r_mask & m1, other=0.0).to(tl.float32)
            a2 = tl.load(a_col_base + k2.to(tl.int64) * TOTAL_R, mask=r_mask & m2, other=0.0).to(tl.float32)
            a3 = tl.load(a_col_base + k3.to(tl.int64) * TOTAL_R, mask=r_mask & m3, other=0.0).to(tl.float32)

            dot0 = tl.sum(dh_row * a0, axis=0)
            dot1 = tl.sum(dh_row * a1, axis=0)
            dot2 = tl.sum(dh_row * a2, axis=0)
            dot3 = tl.sum(dh_row * a3, axis=0)

            dx0 = tl.load(dx_row_ptr + k0.to(tl.int64), mask=m0, other=0.0).to(tl.float32)
            dx1 = tl.load(dx_row_ptr + k1.to(tl.int64), mask=m1, other=0.0).to(tl.float32)
            dx2 = tl.load(dx_row_ptr + k2.to(tl.int64), mask=m2, other=0.0).to(tl.float32)
            dx3 = tl.load(dx_row_ptr + k3.to(tl.int64), mask=m3, other=0.0).to(tl.float32)

            tl.store(dx_row_ptr + k0.to(tl.int64), (dx0 - eff_scale * dot0).to(dx_ty), mask=m0)
            tl.store(dx_row_ptr + k1.to(tl.int64), (dx1 - eff_scale * dot1).to(dx_ty), mask=m1)
            tl.store(dx_row_ptr + k2.to(tl.int64), (dx2 - eff_scale * dot2).to(dx_ty), mask=m2)
            tl.store(dx_row_ptr + k3.to(tl.int64), (dx3 - eff_scale * dot3).to(dx_ty), mask=m3)
            k = k3 + 1
            ctr = ctr + 1

    @triton.jit(
        do_not_specialize=[
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log1mp0",
            "inv_log1mp1",
            "inv_log1mp2",
            "inv_log1mp3",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _sc_lora_dx_sub_kernel(
        dx_ptr,
        dh_cat_ptr,
        a_t_ptr,
        gpu_seed_ptr,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log1mp0,
        inv_log1mp1,
        inv_log1mp2,
        inv_log1mp3,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Sparse-Complement ``dX`` correction across 1..4 branches sequentially per row CTA (zero data races even
        when multiple branches drop the same ``(m, k)`` coordinate, zero ``dx_lora_b`` allocation)."""
        row_id = tl.program_id(0).to(tl.int64)
        total_r: tl.constexpr = N_BRANCHES * R
        K_i64 = tl.full([], 1, tl.int64) * in_features
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R

        dx_row_ptr = dx_ptr + row_id * K_i64
        dh_cat_row_ptr = dh_cat_ptr + row_id * total_r

        _sc_lora_dx_sub_branch(
            dx_row_ptr,
            dh_cat_row_ptr,
            a_t_ptr,
            gpu_seed_ptr,
            row_id,
            in_features,
            seed0,
            inv_log1mp0,
            eff_scale0,
            r_offs,
            r_mask,
            0,
            total_r,
            R,
            USE_GPU_SEED,
        )
        if N_BRANCHES >= 2:
            _sc_lora_dx_sub_branch(
                dx_row_ptr,
                dh_cat_row_ptr,
                a_t_ptr,
                gpu_seed_ptr,
                row_id,
                in_features,
                seed1,
                inv_log1mp1,
                eff_scale1,
                r_offs,
                r_mask,
                1,
                total_r,
                R,
                USE_GPU_SEED,
            )
        if N_BRANCHES >= 3:
            _sc_lora_dx_sub_branch(
                dx_row_ptr,
                dh_cat_row_ptr,
                a_t_ptr,
                gpu_seed_ptr,
                row_id,
                in_features,
                seed2,
                inv_log1mp2,
                eff_scale2,
                r_offs,
                r_mask,
                2,
                total_r,
                R,
                USE_GPU_SEED,
            )
        if N_BRANCHES >= 4:
            _sc_lora_dx_sub_branch(
                dx_row_ptr,
                dh_cat_row_ptr,
                a_t_ptr,
                gpu_seed_ptr,
                row_id,
                in_features,
                seed3,
                inv_log1mp3,
                eff_scale3,
                r_offs,
                r_mask,
                3,
                total_r,
                R,
                USE_GPU_SEED,
            )

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed_salt",
            "thresh0",
            "thresh1",
            "thresh2",
            "thresh3",
            "inv_keep0",
            "inv_keep1",
            "inv_keep2",
            "inv_keep3",
        ]
    )
    def _tc_regmask_lora_fwd_kernel(
        x_ptr,
        a_ptr,
        h_out_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed_salt,
        thresh0,
        thresh1,
        thresh2,
        thresh3,
        inv_keep0,
        inv_keep1,
        inv_keep2,
        inv_keep3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Coalesced Tensor-Core Register-Mask forward: reads each ``[BM, BK]`` tile of ``X`` once, draws 1..4
        independent 2D keep predicates via one ``tl.randint4x`` in ``X``'s native register layout (zero SMEM reshape,
        zero ``x_drop_b``, zero saved bitmasks), loads coalesced ``[R_PAD, BK]`` tiles of ``A_b``, and accumulates
        ``H_b = inv_keep_b * ((M_b * X) @ A_b^T)`` in FP32 Tensor Cores."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_sk = tl.program_id(1)
        pid_sk_i64 = pid_sk.to(tl.int64)

        rows = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        row_mask = rows < n_rows
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R
        K_i64 = tl.full([], 1, tl.int64) * in_features
        a_stride_b = R * K_i64
        h_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        s_eff = _sc_resolve_seed(seed_salt, gpu_seed_ptr, USE_GPU_SEED)

        acc0 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc1 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc2 = tl.zeros((BM, R_PAD), dtype=tl.float32)
        acc3 = tl.zeros((BM, R_PAD), dtype=tl.float32)

        total_k_tiles = tl.cdiv(in_features, BK)
        tiles_per_split = tl.cdiv(total_k_tiles, SPLIT_K)
        tile_start = pid_sk * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, total_k_tiles)

        zero_val = tl.zeros((1, 1), dtype=x_ptr.dtype.element_ty)
        k_arange = tl.arange(0, BK).to(tl.int64)

        for tile_idx in range(tile_start, tile_end):
            cols = tile_idx * BK + k_arange
            col_mask = cols < K_i64
            x_tile = tl.load(
                x_ptr + rows[:, None] * K_i64 + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            elem_offs_i32 = (rows[:, None] * K_i64 + cols[None, :]).to(tl.int32)
            r0, r1, r2, r3 = tl.randint4x(s_eff, elem_offs_i32, n_rounds=7)
            keep0 = (r0.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh0
            keep1 = (r1.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh1
            keep2 = (r2.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh2
            keep3 = (r3.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh3

            a0 = tl.load(
                a_ptr + r_offs[:, None] * K_i64 + cols[None, :],
                mask=r_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc0 = tl.dot(tl.where(keep0, x_tile, zero_val), tl.trans(a0), acc0)

            if N_BRANCHES >= 2:
                a1 = tl.load(
                    a_ptr + a_stride_b + r_offs[:, None] * K_i64 + cols[None, :],
                    mask=r_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(tl.where(keep1, x_tile, zero_val), tl.trans(a1), acc1)

            if N_BRANCHES >= 3:
                a2 = tl.load(
                    a_ptr + 2 * a_stride_b + r_offs[:, None] * K_i64 + cols[None, :],
                    mask=r_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )
                acc2 = tl.dot(tl.where(keep2, x_tile, zero_val), tl.trans(a2), acc2)

            if N_BRANCHES >= 4:
                a3 = tl.load(
                    a_ptr + 3 * a_stride_b + r_offs[:, None] * K_i64 + cols[None, :],
                    mask=r_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )
                acc3 = tl.dot(tl.where(keep3, x_tile, zero_val), tl.trans(a3), acc3)

        out_base = h_out_ptr + pid_sk_i64 * (N_BRANCHES * h_stride_b)
        out_offs = rows[:, None] * R + r_offs[None, :]
        out_mask = row_mask[:, None] & r_mask[None, :]
        out_ty = h_out_ptr.dtype.element_ty

        tl.store(out_base + out_offs, (acc0 * inv_keep0).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 2:
            tl.store(out_base + h_stride_b + out_offs, (acc1 * inv_keep1).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 3:
            tl.store(out_base + 2 * h_stride_b + out_offs, (acc2 * inv_keep2).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 4:
            tl.store(out_base + 3 * h_stride_b + out_offs, (acc3 * inv_keep3).to(out_ty), mask=out_mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed_salt",
            "thresh0",
            "thresh1",
            "thresh2",
            "thresh3",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _tc_regmask_lora_da_kernel(
        x_ptr,
        dh_ptr,
        da_out_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed_salt,
        thresh0,
        thresh1,
        thresh2,
        thresh3,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_M: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Coalesced Tensor-Core Register-Mask ``dA``: reads ``X`` once per ``[BM, BK]`` tile, regenerates identical
        2D keep predicates via one ``tl.randint4x``, accumulates ``dA_b = eff_scale_b * (dH_b^T @ (M_b * X))`` in FP32
        Tensor Cores, and writes deterministic split-M partial sums in coalesced ``[R, K]`` order."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_sm = tl.program_id(1)
        pid_sm_i64 = pid_sm.to(tl.int64)

        cols = pid_k * BK + tl.arange(0, BK).to(tl.int64)
        K_i64 = tl.full([], 1, tl.int64) * in_features
        col_mask = cols < K_i64
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R
        dh_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        da_stride_b = R * K_i64
        s_eff = _sc_resolve_seed(seed_salt, gpu_seed_ptr, USE_GPU_SEED)
        zero_val = tl.zeros((1, 1), dtype=x_ptr.dtype.element_ty)

        acc0 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc1 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc2 = tl.zeros((BK, R_PAD), dtype=tl.float32)
        acc3 = tl.zeros((BK, R_PAD), dtype=tl.float32)

        total_m_tiles = tl.cdiv(n_rows, BM)
        tiles_per_split = tl.cdiv(total_m_tiles, SPLIT_M)
        tile_start = pid_sm * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, total_m_tiles)
        m_arange = tl.arange(0, BM).to(tl.int64)

        for tile_idx in range(tile_start, tile_end):
            rows = tile_idx * BM + m_arange
            row_mask = rows < n_rows
            x_tile = tl.load(
                x_ptr + rows[:, None] * K_i64 + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            elem_offs_i32 = (rows[:, None] * K_i64 + cols[None, :]).to(tl.int32)
            r0, r1, r2, r3 = tl.randint4x(s_eff, elem_offs_i32, n_rounds=7)
            keep0 = (r0.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh0
            keep1 = (r1.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh1
            keep2 = (r2.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh2
            keep3 = (r3.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh3

            dh0 = tl.load(
                dh_ptr + rows[:, None] * R + r_offs[None, :],
                mask=row_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            acc0 = tl.dot(tl.trans(tl.where(keep0, x_tile, zero_val)), dh0, acc0)

            if N_BRANCHES >= 2:
                dh1 = tl.load(
                    dh_ptr + dh_stride_b + rows[:, None] * R + r_offs[None, :],
                    mask=row_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc1 = tl.dot(tl.trans(tl.where(keep1, x_tile, zero_val)), dh1, acc1)

            if N_BRANCHES >= 3:
                dh2 = tl.load(
                    dh_ptr + 2 * dh_stride_b + rows[:, None] * R + r_offs[None, :],
                    mask=row_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc2 = tl.dot(tl.trans(tl.where(keep2, x_tile, zero_val)), dh2, acc2)

            if N_BRANCHES >= 4:
                dh3 = tl.load(
                    dh_ptr + 3 * dh_stride_b + rows[:, None] * R + r_offs[None, :],
                    mask=row_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc3 = tl.dot(tl.trans(tl.where(keep3, x_tile, zero_val)), dh3, acc3)

        out_base = da_out_ptr + pid_sm_i64 * (N_BRANCHES * da_stride_b)
        out_offs = r_offs[:, None] * K_i64 + cols[None, :]
        out_mask = r_mask[:, None] & col_mask[None, :]
        out_ty = da_out_ptr.dtype.element_ty

        tl.store(out_base + out_offs, tl.trans(acc0 * eff_scale0).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 2:
            tl.store(out_base + da_stride_b + out_offs, tl.trans(acc1 * eff_scale1).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 3:
            tl.store(out_base + 2 * da_stride_b + out_offs, tl.trans(acc2 * eff_scale2).to(out_ty), mask=out_mask)
        if N_BRANCHES >= 4:
            tl.store(out_base + 3 * da_stride_b + out_offs, tl.trans(acc3 * eff_scale3).to(out_ty), mask=out_mask)

    @triton.jit
    def _tc_regmask_dx_branch_acc(
        dx_acc,
        dh_b_ptr,
        a_b_ptr,
        keep_mask,
        rows,
        row_mask,
        cols,
        col_mask,
        eff_scale,
        K_i64,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK_R: tl.constexpr,
    ):
        """Compute ``tl.dot(dH_b, A_b)`` in FP32 Tensor Cores, apply register predicate ``keep_mask``, and accumulate
        directly into ``dx_acc`` without materializing ``dX_lora`` in HBM."""
        o_k = tl.arange(0, BK_R)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in tl.static_range(0, R_PAD, BK_R):
            k_offs = k0 + o_k
            k_mask = k_offs < R
            dh_t = tl.load(
                dh_b_ptr + rows[:, None] * R + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_t = tl.load(
                a_b_ptr + k_offs[:, None] * K_i64 + cols[None, :],
                mask=k_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(dh_t, a_t, acc)
        return dx_acc + tl.where(keep_mask, acc * eff_scale, 0.0)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed_salt",
            "thresh0",
            "thresh1",
            "thresh2",
            "thresh3",
            "eff_scale0",
            "eff_scale1",
            "eff_scale2",
            "eff_scale3",
        ]
    )
    def _tc_regmask_lora_dx_kernel(
        dx_ptr,
        dh_ptr,
        a_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed_salt,
        thresh0,
        thresh1,
        thresh2,
        thresh3,
        eff_scale0,
        eff_scale1,
        eff_scale2,
        eff_scale3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK_R: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Coalesced Tensor-Core Register-Mask ``dX``: reads/writes ``dX`` once in coalesced ``[BM, BN]`` tiles,
        regenerates identical 1..4 branch predicates via one ``tl.randint4x``, and folds ``sum_b (M_b ? eff_scale_b *
        (dH_b @ A_b) : 0)`` directly in registers (zero ``dX_lora_b`` HBM traffic, zero saved bitmasks)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        rows = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        row_mask = rows < n_rows
        cols = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        K_i64 = tl.full([], 1, tl.int64) * in_features
        col_mask = cols < K_i64
        tile_mask = row_mask[:, None] & col_mask[None, :]

        dh_stride_b = (tl.full([], 1, tl.int64) * n_rows) * R
        a_stride_b = R * K_i64
        s_eff = _sc_resolve_seed(seed_salt, gpu_seed_ptr, USE_GPU_SEED)

        elem_offs_i32 = (rows[:, None] * K_i64 + cols[None, :]).to(tl.int32)
        r0, r1, r2, r3 = tl.randint4x(s_eff, elem_offs_i32, n_rounds=7)
        keep0 = (r0.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh0
        keep1 = (r1.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh1
        keep2 = (r2.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh2
        keep3 = (r3.to(tl.uint32, bitcast=True) >> 16).to(tl.int32) >= thresh3

        dx_acc = tl.load(dx_ptr + rows[:, None] * K_i64 + cols[None, :], mask=tile_mask, other=0.0).to(tl.float32)

        dx_acc = _tc_regmask_dx_branch_acc(
            dx_acc,
            dh_ptr,
            a_ptr,
            keep0,
            rows,
            row_mask,
            cols,
            col_mask,
            eff_scale0,
            K_i64,
            R,
            R_PAD,
            BM,
            BN,
            BK_R,
        )
        if N_BRANCHES >= 2:
            dx_acc = _tc_regmask_dx_branch_acc(
                dx_acc,
                dh_ptr + dh_stride_b,
                a_ptr + a_stride_b,
                keep1,
                rows,
                row_mask,
                cols,
                col_mask,
                eff_scale1,
                K_i64,
                R,
                R_PAD,
                BM,
                BN,
                BK_R,
            )
        if N_BRANCHES >= 3:
            dx_acc = _tc_regmask_dx_branch_acc(
                dx_acc,
                dh_ptr + 2 * dh_stride_b,
                a_ptr + 2 * a_stride_b,
                keep2,
                rows,
                row_mask,
                cols,
                col_mask,
                eff_scale2,
                K_i64,
                R,
                R_PAD,
                BM,
                BN,
                BK_R,
            )
        if N_BRANCHES >= 4:
            dx_acc = _tc_regmask_dx_branch_acc(
                dx_acc,
                dh_ptr + 3 * dh_stride_b,
                a_ptr + 3 * a_stride_b,
                keep3,
                rows,
                row_mask,
                cols,
                col_mask,
                eff_scale3,
                K_i64,
                R,
                R_PAD,
                BM,
                BN,
                BK_R,
            )

        tl.store(dx_ptr + rows[:, None] * K_i64 + cols[None, :], dx_acc.to(dx_ptr.dtype.element_ty), mask=tile_mask)


def _resolve_tc_regmask_seed(
    device: torch.device,
    seed_salt: int | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor | None]:
    """Resolve one group Philox seed (and optional CUDA-Graph GPU-scalar seed tensor) for TC-RegMask LoRA."""
    if seed_salt is not None:
        return int(seed_salt) & 0x7FFFFFFF, gpu_seed
    if gpu_seed is None:
        ctx_seed, ctx_salts = _next_graph_seed_and_salts(1, device)
        if ctx_seed is not None and ctx_salts is not None:
            return ctx_salts[0], ctx_seed
        return _sample_philox_seed(device), None
    return 0x45D9F3B, gpu_seed


def _tc_regmask_pad_branch_params(
    drop_ps: list[float],
    eff_scales: list[float] | None = None,
) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float], tuple[float, float, float, float]]:
    n_b = len(drop_ps)
    t_list = [_prob_to_u16_thresh(p) for p in drop_ps]
    ik_list = [1.0 / (1.0 - p) for p in drop_ps]
    es_list = [1.0] * n_b if eff_scales is None else list(eff_scales)
    while len(t_list) < 4:
        t_list.append(1)
        ik_list.append(1.0)
        es_list.append(0.0)
    return (
        (t_list[0], t_list[1], t_list[2], t_list[3]),
        (ik_list[0], ik_list[1], ik_list[2], ik_list[3]),
        (es_list[0], es_list[1], es_list[2], es_list[3]),
    )


def _tc_regmask_split_factor(outer_tiles: int, reduce_tiles: int, target_ctas: int, max_split: int = 8) -> int:
    if outer_tiles >= target_ctas or reduce_tiles < 8:
        return 1
    needed = (target_ctas + outer_tiles - 1) // outer_tiles
    cap = min(max_split, reduce_tiles // 4)
    split = 1
    while split * 2 <= cap and split < needed:
        split *= 2
    return split


def _triton_tc_regmask_lora_fwd(
    x_2d: torch.Tensor,
    a_b: torch.Tensor,
    drop_ps: list[float],
    *,
    seed_salt: int | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor | None]:
    """Coalesced Tensor-Core Register-Mask forward: ``H[b] = (1/(1-p_b)) * ((M_b * X) @ A_b^T)`` with zero
    ``x_drop_b`` materialization and zero saved bitmask."""
    n_rows, in_features = x_2d.shape
    n_branches, rank, _ = a_b.shape
    r_pad = _pad_rank_tc(rank)
    bm = 64 if r_pad <= 64 else 32
    bk = 64
    num_warps = 4 if n_branches == 1 else 8
    num_stages = 3 if (n_branches <= 2 and r_pad <= 64) else 2

    salt, active_gpu_seed = _resolve_tc_regmask_seed(x_2d.device, seed_salt, gpu_seed)
    use_gpu_seed = active_gpu_seed is not None
    gpu_seed_arg = active_gpu_seed if active_gpu_seed is not None else x_2d
    (t0, t1, t2, t3), (ik0, ik1, ik2, ik3), _ = _tc_regmask_pad_branch_params(drop_ps)

    m_tiles = triton.cdiv(n_rows, bm)
    k_tiles = triton.cdiv(in_features, bk)
    split_k = _tc_regmask_split_factor(m_tiles, k_tiles, target_ctas=128, max_split=8)

    if split_k == 1:
        h_out = torch.empty((n_branches, n_rows, rank), device=x_2d.device, dtype=x_2d.dtype)
        h_buf = h_out
    else:
        h_buf = torch.empty((split_k, n_branches, n_rows, rank), device=x_2d.device, dtype=torch.float32)

    _tc_regmask_lora_fwd_kernel[(m_tiles, split_k)](
        x_2d,
        a_b,
        h_buf,
        gpu_seed_arg,
        n_rows,
        in_features,
        salt,
        t0,
        t1,
        t2,
        t3,
        ik0,
        ik1,
        ik2,
        ik3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=bm,
        BK=bk,
        SPLIT_K=split_k,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if split_k > 1:
        h_out = h_buf.sum(dim=0).to(x_2d.dtype)
    return h_out, salt, active_gpu_seed


def _triton_tc_regmask_lora_da_bwd(
    x_2d: torch.Tensor,
    dh_b: torch.Tensor,
    drop_ps: list[float],
    eff_scales: list[float],
    out_dtype: torch.dtype,
    *,
    seed_salt: int,
    gpu_seed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced Tensor-Core Register-Mask ``dA``: ``dA[b] = eff_scale_b * (dH_b^T @ (M_b * X))`` regenerating exact
    forward masks in registers with zero saved bitmask."""
    n_rows, in_features = x_2d.shape
    n_branches, _, rank = dh_b.shape
    r_pad = _pad_rank_tc(rank)
    bk = 64 if r_pad <= 64 else 32
    bm = 64
    num_warps = 4 if n_branches == 1 else 8
    num_stages = 3 if (n_branches <= 2 and r_pad <= 64) else 2

    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if gpu_seed is not None else x_2d
    (t0, t1, t2, t3), _, (es0, es1, es2, es3) = _tc_regmask_pad_branch_params(drop_ps, eff_scales)

    k_tiles = triton.cdiv(in_features, bk)
    m_tiles = triton.cdiv(n_rows, bm)
    split_m = _tc_regmask_split_factor(k_tiles, m_tiles, target_ctas=256, max_split=4)

    if split_m == 1:
        da_out = torch.empty((n_branches, rank, in_features), device=x_2d.device, dtype=out_dtype)
        da_buf = da_out
    else:
        da_buf = torch.empty((split_m, n_branches, rank, in_features), device=x_2d.device, dtype=torch.float32)

    _tc_regmask_lora_da_kernel[(k_tiles, split_m)](
        x_2d,
        dh_b,
        da_buf,
        gpu_seed_arg,
        n_rows,
        in_features,
        seed_salt,
        t0,
        t1,
        t2,
        t3,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=bm,
        BK=bk,
        SPLIT_M=split_m,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if split_m > 1:
        da_out = da_buf.sum(dim=0).to(out_dtype)
    return da_out


def _triton_tc_regmask_lora_dx_bwd(
    d_x_2d: torch.Tensor,
    dh_b: torch.Tensor,
    a_b: torch.Tensor,
    drop_ps: list[float],
    eff_scales: list[float],
    *,
    seed_salt: int,
    gpu_seed: torch.Tensor | None = None,
) -> None:
    """Coalesced Tensor-Core Register-Mask ``dX``: ``dX += sum_b (M_b ? eff_scale_b * (dH_b @ A_b) : 0)`` in one
    coalesced HBM read/write pass over ``dX`` (zero ``dX_lora_b``, zero saved bitmask)."""
    n_rows, in_features = d_x_2d.shape
    n_branches, rank, _ = a_b.shape
    r_pad = _pad_rank_tc(rank)
    bm = 64
    bn = 64
    bk_r = 32 if r_pad >= 32 else 16

    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if gpu_seed is not None else d_x_2d
    (t0, t1, t2, t3), _, (es0, es1, es2, es3) = _tc_regmask_pad_branch_params(drop_ps, eff_scales)

    grid = (triton.cdiv(n_rows, bm), triton.cdiv(in_features, bn))
    _tc_regmask_lora_dx_kernel[grid](
        d_x_2d,
        dh_b,
        a_b,
        gpu_seed_arg,
        n_rows,
        in_features,
        seed_salt,
        t0,
        t1,
        t2,
        t3,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=bm,
        BN=bn,
        BK_R=bk_r,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=4,
        num_stages=2,
    )


def _tc_regmask_lora_ref(
    x_2d: torch.Tensor,
    a_b: torch.Tensor,
    dh_b: torch.Tensor,
    dx_init: torch.Tensor,
    drop_ps: list[float],
    scalings: list[float],
    keep_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32-accumulated reference matching ``_tc_regmask_lora_{fwd,da,dx}`` algebra."""
    compute_dtype = x_2d.dtype
    x_f = x_2d.float()
    a_f = a_b.float()
    dh_f = dh_b.float()
    keep_f = keep_masks.to(torch.float32)
    n_b = a_b.shape[0]
    h_list = []
    da_list = []
    dx_acc = dx_init.float().clone()
    for b in range(n_b):
        inv_keep = 1.0 / (1.0 - drop_ps[b])
        eff = scalings[b] * inv_keep
        x_m = x_f * keep_f[b]
        h_list.append(((x_m @ a_f[b].t()) * inv_keep).to(compute_dtype))
        da_list.append(((dh_f[b].t() @ x_m) * eff).to(compute_dtype))
        dx_acc = dx_acc + (dh_f[b] @ a_f[b]) * keep_f[b] * eff
    return torch.stack(h_list, dim=0), torch.stack(da_list, dim=0), dx_acc.to(compute_dtype)


def _select_tc_regmask_lora(
    device: torch.device,
    dtype: torch.dtype,
    rank: int,
    n_branches: int,
    *,
    probe_rows: int = 4096,
    probe_k: int = 6656,
) -> bool:
    """Empirical parity + CUDA-event head-to-head safety gate for Coalesced Tensor-Core Register-Mask LoRA.

    Verifies exact fwd/dA/dX adjoint identities on a deterministic slice and benchmarks full ``(fwd + dA + dX)``
    wall time against the 1-bit dropout + cuBLAS baseline on ``(probe_rows, probe_k, rank, n_branches)``, selecting
    TC-RegMask strictly when parity holds AND live GPU latency is strictly lower."""
    mode = _tc_regmask_lora_env_mode()
    if mode in ("0", "false", "off", "no"):
        return False
    if mode == "force":
        return True
    if device.type != "cuda" or triton is None or dtype not in _TENSOR_CORE_DTYPES:
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype, int(rank), int(n_branches))
    cached = _tc_regmask_decision_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False

    decision = False
    try:
        with torch.no_grad():
            ps = [0.05] * n_branches
            scales = [2.0] * n_branches
            effs = [sc / (1.0 - p) for sc, p in zip(scales, ps, strict=True)]

            # Step A: Exact adjoint + finite parity check on a small deterministic slice.
            pm, pk = 128, 256
            px_p = torch.randn((pm, pk), device=device, dtype=dtype)
            px_p[:, 0] = 0.0
            pv_p = torch.randn_like(px_p)
            pa_p = torch.randn((n_branches, rank, pk), device=device, dtype=dtype) * 0.05
            pdh_p = torch.randn((n_branches, pm, rank), device=device, dtype=dtype) * 0.05
            pdx0 = torch.randn_like(px_p)

            h_x, _, _ = _triton_tc_regmask_lora_fwd(px_p, pa_p, ps, seed_salt=1337)
            h_v, _, _ = _triton_tc_regmask_lora_fwd(pv_p, pa_p, ps, seed_salt=1337)
            da_p = _triton_tc_regmask_lora_da_bwd(px_p, pdh_p, ps, effs, dtype, seed_salt=1337)
            dx_p = pdx0.clone()
            _triton_tc_regmask_lora_dx_bwd(dx_p, pdh_p, pa_p, ps, effs, seed_salt=1337)

            parity_ok = bool(torch.isfinite(h_x).all() and torch.isfinite(da_p).all() and torch.isfinite(dx_p).all())
            if parity_ok:
                lhs_v = ((dx_p.float() - pdx0.float()) * pv_p.float()).sum()
                rhs_v = sum(sc * (pdh_p[b].float() * h_v[b].float()).sum() for b, sc in enumerate(scales))
                parity_ok = bool(torch.allclose(lhs_v, rhs_v, rtol=3e-2, atol=5e-1))
            if parity_ok:
                for b in range(n_branches):
                    lhs_a = (da_p[b].float() * pa_p[b].float()).sum()
                    rhs_a = scales[b] * (pdh_p[b].float() * h_x[b].float()).sum()
                    if not bool(torch.allclose(lhs_a, rhs_a, rtol=3e-2, atol=5e-1)):
                        parity_ok = False
                        break
            del px_p, pv_p, pa_p, pdh_p, pdx0, h_x, h_v, da_p, dx_p

            if not parity_ok:
                logger.warning(
                    "LoRA TC-RegMask parity check failed for (R=%d, B=%d, dtype=%s); falling back to 1-bit+cuBLAS.",
                    rank,
                    n_branches,
                    dtype,
                )
                _tc_regmask_decision_cache[key] = False
                return False

            # Step B: Head-to-head CUDA-event micro-benchmark on representative Muse shape.
            free_bytes, _ = torch.cuda.mem_get_info(device)
            eff_rows = probe_rows if free_bytes >= 4 * 1024**3 else min(probe_rows, 1024)
            eff_k = probe_k if free_bytes >= 4 * 1024**3 else min(probe_k, 2048)

            bx = torch.empty((eff_rows, eff_k), device=device, dtype=dtype).normal_(std=0.05)
            ba = torch.empty((n_branches, rank, eff_k), device=device, dtype=dtype).normal_(std=0.05)
            bdh = torch.empty((n_branches, eff_rows, rank), device=device, dtype=dtype).normal_(std=0.05)
            bdx = torch.empty((eff_rows, eff_k), device=device, dtype=dtype).normal_(std=0.05)
            w6_seeds = [17 + i * 31 for i in range(n_branches)]

            def _run_tc(_bx=bx, _ba=ba, _bdh=bdh, _bdx=bdx):
                _triton_tc_regmask_lora_fwd(_bx, _ba, ps, seed_salt=77)
                _triton_tc_regmask_lora_da_bwd(_bx, _bdh, ps, effs, dtype, seed_salt=77)
                _triton_tc_regmask_lora_dx_bwd(_bdx, _bdh, _ba, ps, effs, seed_salt=77)

            def _run_w6(_bx=bx, _ba=ba, _bdh=bdh, _bdx=bdx):
                xd_b, bm_b = _triton_multi_branch_dropout_fwd(_bx, ps, need_mask=True, seeds=w6_seeds)
                if n_branches == 1:
                    _ = torch.mm(xd_b[0], _ba[0].t())
                    _ = _mm_lora_grad(_bdh[0].t(), xd_b[0], 2.0, dtype, dtype)
                    dxl = torch.mm(_bdh[0], _ba[0]).unsqueeze(0)
                else:
                    _ = torch.bmm(xd_b, _ba.transpose(1, 2))
                    _ = _bmm_lora_grad(_bdh.transpose(1, 2), xd_b, 2.0, dtype, dtype)
                    dxl = torch.bmm(_bdh, _ba)
                assert bm_b is not None
                _triton_multi_branch_masked_scale_add_1bit(_bdx, dxl, bm_b, effs)

            t_tc = _time_cuda_ms(_run_tc, warmup=3, iters=10)
            t_w6 = _time_cuda_ms(_run_w6, warmup=3, iters=10)
            del _run_tc, _run_w6, bx, ba, bdh, bdx
            decision = t_tc < t_w6
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                logger.info(
                    "LoRA TC-RegMask A/B (M=%d,K=%d,R=%d,B=%d,dtype=%s): tc_regmask=%.3fms vs 1bit_cublas=%.3fms "
                    "(%.2fx) -> %s",
                    eff_rows,
                    eff_k,
                    rank,
                    n_branches,
                    dtype,
                    t_tc,
                    t_w6,
                    (t_w6 / t_tc) if t_tc > 0 else 0.0,
                    "TC-RegMask" if decision else "1bit+cuBLAS",
                )
    except Exception as exc:
        logger.debug("LoRA TC-RegMask probe skipped (%s: %s); using 1bit+cuBLAS.", type(exc).__name__, exc)
        decision = False
    _tc_regmask_decision_cache[key] = decision
    return decision


def _mm_fp32_out(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Compute ``lhs @ rhs`` accumulating and returning FP32 on Hopper cuBLAS WGMMA (or CPU ``mm_fp32``)."""
    if lhs.dtype in _TENSOR_CORE_DTYPES and lhs.is_cuda:
        return torch.mm(lhs, rhs, out_dtype=torch.float32)
    return mm_fp32(lhs, rhs)


def _sc_pad_rank(rank: int) -> int:
    return max(16, 1 << (rank - 1).bit_length())


def _sc_num_warps(r_pad: int) -> int:
    return 2 if r_pad <= 64 else 4


def _sc_pack_branch_params(
    drop_ps: list[float],
    seeds: list[int],
    eff_scales: list[float] | None = None,
) -> tuple[
    tuple[int, int, int, int],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]:
    n_b = len(drop_ps)
    s = (
        seeds[0],
        seeds[1] if n_b >= 2 else 0,
        seeds[2] if n_b >= 3 else 0,
        seeds[3] if n_b >= 4 else 0,
    )
    inv_l = (
        1.0 / math.log(1.0 - drop_ps[0]),
        (1.0 / math.log(1.0 - drop_ps[1])) if n_b >= 2 else -1.0,
        (1.0 / math.log(1.0 - drop_ps[2])) if n_b >= 3 else -1.0,
        (1.0 / math.log(1.0 - drop_ps[3])) if n_b >= 4 else -1.0,
    )
    inv_k = (
        1.0 / (1.0 - drop_ps[0]),
        (1.0 / (1.0 - drop_ps[1])) if n_b >= 2 else 1.0,
        (1.0 / (1.0 - drop_ps[2])) if n_b >= 3 else 1.0,
        (1.0 / (1.0 - drop_ps[3])) if n_b >= 4 else 1.0,
    )
    if eff_scales is None:
        es = (0.0, 0.0, 0.0, 0.0)
    else:
        es = (
            eff_scales[0],
            eff_scales[1] if n_b >= 2 else 0.0,
            eff_scales[2] if n_b >= 3 else 0.0,
            eff_scales[3] if n_b >= 4 else 0.0,
        )
    return s, inv_l, inv_k, es


def _triton_sc_lora_fwd(
    x_2d: torch.Tensor,
    a_t_cat: torch.Tensor,
    drop_ps: list[float],
    *,
    rank: int,
    seeds: list[int] | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[int], torch.Tensor | None]:
    """Sparse-Complement LoRA forward: 1 Hopper cuBLAS WGMMA ``X @ A_cat^T`` (FP32 out) minus exact 5% dropped
    complement accumulated in FP32 before final cast. Zero ``x_drop_b``, zero bitmask saved."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    assert a_t_cat.shape == (in_features, n_branches * rank) and a_t_cat.is_contiguous()
    device = x_2d.device
    seeds, gpu_seed = _resolve_dropout_seeds(device, n_branches, seeds, gpu_seed)

    h_dense_fp32 = _mm_fp32_out(x_2d, a_t_cat)
    h_out = torch.empty((n_branches, n_rows, rank), device=device, dtype=x_2d.dtype)
    r_pad = _sc_pad_rank(rank)
    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else x_2d
    (s0, s1, s2, s3), (il0, il1, il2, il3), (ik0, ik1, ik2, ik3), _ = _sc_pack_branch_params(drop_ps, seeds)

    _sc_lora_fwd_sub_kernel[(n_rows, n_branches)](
        x_2d,
        a_t_cat,
        h_dense_fp32,
        h_out,
        gpu_seed_arg,
        n_rows,
        in_features,
        s0,
        s1,
        s2,
        s3,
        il0,
        il1,
        il2,
        il3,
        ik0,
        ik1,
        ik2,
        ik3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_num_warps(r_pad),
    )
    return h_out, seeds, gpu_seed


def _triton_sc_lora_da_bwd(
    x_2d: torch.Tensor,
    dh_cat: torch.Tensor,
    drop_ps: list[float],
    eff_scales: list[float],
    seeds: list[int],
    gpu_seed: torch.Tensor | None,
    *,
    rank: int,
    target_dtypes: list[torch.dtype],
    active_positions: list[int] | None = None,
) -> list[torch.Tensor | None]:
    """Sparse-Complement ``dA`` backward: 1 cuBLAS WGMMA ``X^T @ dH_cat`` (FP32) minus exact 5% dropped complement
    replayed from forward seeds (zero saved bitmask, reads ``X`` once)."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    dh_c = dh_cat.contiguous()
    assert dh_c.shape == (n_rows, n_branches * rank)

    da_t_fp32 = _mm_fp32_out(x_2d.t(), dh_c)
    r_pad = _sc_pad_rank(rank)
    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else x_2d
    (s0, s1, s2, s3), (il0, il1, il2, il3), _, _ = _sc_pack_branch_params(drop_ps, seeds)

    _sc_lora_da_sub_kernel[(n_rows, n_branches)](
        x_2d,
        dh_c,
        da_t_fp32,
        gpu_seed_arg,
        n_rows,
        in_features,
        s0,
        s1,
        s2,
        s3,
        il0,
        il1,
        il2,
        il3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_num_warps(r_pad),
    )

    active_set = set(range(n_branches)) if active_positions is None else set(active_positions)
    out_list: list[torch.Tensor | None] = [None] * n_branches
    for k in range(n_branches):
        if k not in active_set:
            continue
        sl = da_t_fp32[:, k * rank : (k + 1) * rank].t()
        if eff_scales[k] != 1.0:
            sl = sl * eff_scales[k]
        out_list[k] = (sl if sl.dtype == target_dtypes[k] else sl.to(target_dtypes[k])).contiguous()
    return out_list


def _triton_sc_lora_dx_bwd(
    d_x_2d: torch.Tensor,
    dh_cat: torch.Tensor,
    a_t_cat: torch.Tensor,
    drop_ps: list[float],
    eff_scales: list[float],
    seeds: list[int],
    gpu_seed: torch.Tensor | None,
    *,
    rank: int,
) -> None:
    """Sparse-Complement ``dX`` backward: 1 cuBLAS ``addmm(dX, dH_cat, A_cat)`` plus exact 5% dropped-coord subtraction
    in-place (zero ``dx_lora_b`` allocation, zero saved bitmask, race-free per row)."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = d_x_2d.shape
    if n_rows == 0 or in_features == 0:
        return
    dh_c = dh_cat.contiguous()
    a_t_c = a_t_cat.contiguous()
    assert dh_c.shape == (n_rows, n_branches * rank) and a_t_c.shape == (in_features, n_branches * rank)

    if all(es == eff_scales[0] for es in eff_scales):
        torch.addmm(d_x_2d, dh_c, a_t_c.t(), beta=1.0, alpha=eff_scales[0], out=d_x_2d)
    else:
        dh_scaled = torch.empty_like(dh_c)
        for k, es in enumerate(eff_scales):
            dh_scaled[:, k * rank : (k + 1) * rank].copy_(dh_c[:, k * rank : (k + 1) * rank] * es)
        torch.addmm(d_x_2d, dh_scaled, a_t_c.t(), beta=1.0, alpha=1.0, out=d_x_2d)

    r_pad = _sc_pad_rank(rank)
    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else d_x_2d
    (s0, s1, s2, s3), (il0, il1, il2, il3), _, (es0, es1, es2, es3) = _sc_pack_branch_params(
        drop_ps, seeds, eff_scales
    )

    _sc_lora_dx_sub_kernel[(n_rows,)](
        d_x_2d,
        dh_c,
        a_t_c,
        gpu_seed_arg,
        in_features,
        s0,
        s1,
        s2,
        s3,
        il0,
        il1,
        il2,
        il3,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_num_warps(r_pad),
    )


def _sc_lora_geom_drop_mask_cpu(n_rows: int, in_features: int, dropout_p: float, seed: int) -> torch.Tensor:
    """Exact CPU reference for Geometric-Skip Bernoulli(``dropout_p``) drop mask ``M_bar`` (``1`` where dropped)."""
    mask_bar = torch.zeros((n_rows, in_features), dtype=torch.bool)
    if dropout_p <= 0.0 or n_rows <= 0 or in_features <= 0:
        return mask_bar
    inv_log1mp = 1.0 / math.log(1.0 - dropout_p)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    inv_2_24 = 1.0 / (1 << 24)
    for m in range(n_rows):
        k = 0
        while k < in_features:
            u24 = torch.randint(1, (1 << 24) + 1, (4,), generator=gen, dtype=torch.int64).to(torch.float32) * inv_2_24
            skips = torch.floor(torch.log(u24) * inv_log1mp).clamp(min=0).to(torch.int64).tolist()
            for skip in skips:
                k += skip
                if k >= in_features:
                    break
                mask_bar[m, k] = True
                k += 1
    return mask_bar


def _sc_lora_algebra_ref(
    x_2d: torch.Tensor,
    a_list: list[torch.Tensor],
    b_list: list[torch.Tensor],
    dy_list: list[torch.Tensor],
    base_w: torch.Tensor,
    scalings: list[float],
    drop_ps: list[float],
    drop_masks_bar: list[torch.Tensor],
) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Exact FP32-accumulated Sparse-Complement LoRA forward + backward algebra reference for parity testing."""
    compute_dtype = x_2d.dtype
    x_f32 = x_2d.float()
    a_cat_f32 = torch.cat([a.float() for a in a_list], dim=0)
    h_dense_f32 = x_f32 @ a_cat_f32.t()

    h_list: list[torch.Tensor] = []
    out_list: list[torch.Tensor] = []
    da_list: list[torch.Tensor] = []
    db_list: list[torch.Tensor] = []
    dh_list: list[torch.Tensor] = []
    r_off = 0
    for j, (a, b, dy, s, p, m_bar) in enumerate(
        zip(a_list, b_list, dy_list, scalings, drop_ps, drop_masks_bar, strict=True)
    ):
        rj = a.shape[0]
        q = 1.0 / (1.0 - p)
        m_f = m_bar.to(torch.float32)
        h_sparse_f32 = (m_f * x_f32) @ a.float().t()
        h_j = ((h_dense_f32[:, r_off : r_off + rj] - h_sparse_f32) * q).to(compute_dtype)
        h_list.append(h_j)
        r_off += rj

        out_j = F.linear(x_2d, base_w if len(a_list) == 1 else base_w[j]) + s * (h_j @ b.to(compute_dtype).t())
        out_list.append(out_j.to(compute_dtype))

        db_j = (s * (dy.float().t() @ h_j.float())).to(b.dtype)
        db_list.append(db_j)

        dh_j = (dy.to(compute_dtype) @ b.to(compute_dtype)).to(compute_dtype)
        dh_list.append(dh_j)

        eff = s * q
        da_dense = dh_j.float().t() @ x_f32
        da_sparse = dh_j.float().t() @ (m_f * x_f32)
        da_list.append((eff * (da_dense - da_sparse)).to(a.dtype))

    base_dx = (
        dy_list[0].to(compute_dtype) @ base_w.to(compute_dtype)
        if len(a_list) == 1
        else sum(dy.to(compute_dtype) @ bw.to(compute_dtype) for dy, bw in zip(dy_list, base_w, strict=True))
    )
    dx_f32 = base_dx.to(compute_dtype).float()
    for dh_j, a, s, p, m_bar in zip(dh_list, a_list, scalings, drop_ps, drop_masks_bar, strict=True):
        eff = s / (1.0 - p)
        dense_dx_j = eff * (dh_j.float() @ a.float())
        dx_f32 = (dx_f32 + dense_dx_j).to(compute_dtype).float()
        dx_f32 = (dx_f32 - m_bar.to(torch.float32) * dense_dx_j).to(compute_dtype).float()
    return out_list, dx_f32.to(compute_dtype), da_list, db_list


def _resolve_dropout_seeds(
    device: torch.device,
    n_branches: int,
    seeds: list[int] | None,
    gpu_seed: torch.Tensor | None,
) -> tuple[list[int], torch.Tensor | None]:
    if seeds is not None:
        return seeds, gpu_seed
    if gpu_seed is None:
        gpu_seed, graph_salts = _next_graph_seed_and_salts(n_branches, device)
        if graph_salts is not None:
            return graph_salts, gpu_seed
        return _sample_philox_seeds(device, n_branches), None
    return [((i + 1) * 0x9E3779B) & 0x7FFFFFFF for i in range(n_branches)], gpu_seed


def _triton_multi_branch_dropout_fwd(
    x_2d: torch.Tensor,
    drop_ps: list[float],
    *,
    need_mask: bool,
    seeds: list[int] | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run 1..4-branch pure-bandwidth 1-bit-mask dropout reading ``x_2d`` once into contiguous ``(B, M, K)``."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    numel = n_rows * in_features
    n_lanes = (numel + 7) // 8
    device = x_2d.device
    seeds, gpu_seed = _resolve_dropout_seeds(device, n_branches, seeds, gpu_seed)

    x_drop_batched = torch.empty((n_branches, n_rows, in_features), device=device, dtype=x_2d.dtype)
    bitmask_batched = torch.empty((n_branches, n_lanes), device=device, dtype=torch.uint8) if need_mask else None
    mask_arg = bitmask_batched if bitmask_batched is not None else x_drop_batched.view(torch.uint8)
    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else x_drop_batched

    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    s3 = seeds[3] if n_branches >= 4 else 0
    t0 = _prob_to_u16_thresh(drop_ps[0])
    t1 = _prob_to_u16_thresh(drop_ps[1]) if n_branches >= 2 else 0
    t2 = _prob_to_u16_thresh(drop_ps[2]) if n_branches >= 3 else 0
    t3 = _prob_to_u16_thresh(drop_ps[3]) if n_branches >= 4 else 0
    ik0 = 1.0 / (1.0 - drop_ps[0])
    ik1 = (1.0 / (1.0 - drop_ps[1])) if n_branches >= 2 else 1.0
    ik2 = (1.0 / (1.0 - drop_ps[2])) if n_branches >= 3 else 1.0
    ik3 = (1.0 / (1.0 - drop_ps[3])) if n_branches >= 4 else 1.0

    same_p = n_branches >= 2 and all(p == drop_ps[0] for p in drop_ps)
    numel_div8 = (numel % 8 == 0) and (x_2d.data_ptr() % 16 == 0) and (x_drop_batched.data_ptr() % 16 == 0)
    grid = (triton.cdiv(n_lanes, _DROPOUT_BLOCK_LANES),)
    _multi_branch_dropout_fwd_kernel[grid](
        x_2d,
        x_drop_batched,
        mask_arg,
        gpu_seed_arg,
        numel,
        n_lanes,
        s0,
        s1,
        s2,
        s3,
        t0,
        t1,
        t2,
        t3,
        ik0,
        ik1,
        ik2,
        ik3,
        N_BRANCHES=n_branches,
        SAME_P=same_p,
        WRITE_MASK=need_mask,
        NUMEL_DIV8=numel_div8,
        USE_GPU_SEED=use_gpu_seed,
        BLOCK_LANES=_DROPOUT_BLOCK_LANES,
        num_warps=_DROPOUT_NUM_WARPS,
    )
    return x_drop_batched, bitmask_batched


def _triton_fused_philox_lora_a_fwd(
    x_2d: torch.Tensor,
    a_batched: torch.Tensor,
    drop_ps: list[float],
    *,
    need_mask: bool,
    seeds: list[int] | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-HBM-drop fused ``h_b = dropout_1bit(x_2d, seed_b) @ a_b^T`` returning ``(h_b [B, M, R], bitmask_b)``."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    rank = a_batched.shape[1]
    assert in_features % 8 == 0 and a_batched.shape == (n_branches, rank, in_features)
    n_lanes = n_rows * (in_features // 8)
    device = x_2d.device
    a_c = a_batched.contiguous()
    seeds, gpu_seed = _resolve_dropout_seeds(device, n_branches, seeds, gpu_seed)

    bitmask_batched = torch.empty((n_branches, n_lanes), device=device, dtype=torch.uint8) if need_mask else None
    mask_arg = bitmask_batched if bitmask_batched is not None else x_2d.view(torch.uint8)
    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else x_2d

    # Saturate SMs on skinny-M (e.g. 1k) with split-K; keep split_k=1 for M>=2048 so zero reduction runs.
    if n_rows <= 1024 and in_features >= 4096:
        split_k = 4
    elif n_rows < 2048 and in_features >= 4096:
        split_k = 2
    else:
        split_k = 1
    r_pad = _pad_rank_tc(rank)

    if split_k == 1:
        h_out = torch.empty((n_branches, n_rows, rank), device=device, dtype=x_2d.dtype)
    else:
        h_out = torch.empty((split_k, n_branches, n_rows, rank), device=device, dtype=torch.float32)

    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    s3 = seeds[3] if n_branches >= 4 else 0
    t0 = _prob_to_u16_thresh(drop_ps[0])
    t1 = _prob_to_u16_thresh(drop_ps[1]) if n_branches >= 2 else 0
    t2 = _prob_to_u16_thresh(drop_ps[2]) if n_branches >= 3 else 0
    t3 = _prob_to_u16_thresh(drop_ps[3]) if n_branches >= 4 else 0
    ik0 = 1.0 / (1.0 - drop_ps[0])
    ik1 = (1.0 / (1.0 - drop_ps[1])) if n_branches >= 2 else 1.0
    ik2 = (1.0 / (1.0 - drop_ps[2])) if n_branches >= 3 else 1.0
    ik3 = (1.0 / (1.0 - drop_ps[3])) if n_branches >= 4 else 1.0

    grid = (triton.cdiv(n_rows, _LORA_FWD_BM), split_k)
    _fused_philox_lora_a_fwd_kernel[grid](
        x_2d,
        a_c,
        h_out,
        mask_arg,
        gpu_seed_arg,
        n_rows,
        in_features,
        n_lanes,
        s0,
        s1,
        s2,
        s3,
        t0,
        t1,
        t2,
        t3,
        ik0,
        ik1,
        ik2,
        ik3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=_LORA_FWD_BM,
        BK=_LORA_FWD_BK,
        SPLIT_K=split_k,
        WRITE_MASK=need_mask,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_LORA_FUSED_NUM_WARPS,
        num_stages=2,
    )
    if split_k > 1:
        h_out = h_out.sum(dim=0).to(x_2d.dtype)
    return h_out, bitmask_batched


def _triton_fused_1bit_lora_da_bwd(
    x_2d: torch.Tensor,
    dh_batched: torch.Tensor,
    bitmask_batched: torch.Tensor,
    eff_scales: list[float],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-HBM-drop fused ``dA_b = eff_scale_b * (dH_b^T @ masked(x_2d, bitmask_b))`` returning ``(B, R, K)``."""
    n_branches = len(eff_scales)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    rank = dh_batched.shape[2]
    assert in_features % 8 == 0 and dh_batched.shape == (n_branches, n_rows, rank)
    n_lanes = bitmask_batched.shape[1]
    device = x_2d.device
    dh_c = dh_batched.contiguous()
    r_pad = _pad_rank_tc(rank)

    if n_rows <= 512:
        split_m = 1
    elif in_features >= 12288:
        split_m = 2
    else:
        split_m = 4

    if split_m == 1:
        da_out = torch.empty((n_branches, rank, in_features), device=device, dtype=target_dtype)
    else:
        da_out = torch.empty((split_m, n_branches, rank, in_features), device=device, dtype=torch.float32)

    es0 = eff_scales[0]
    es1 = eff_scales[1] if n_branches >= 2 else 0.0
    es2 = eff_scales[2] if n_branches >= 3 else 0.0
    es3 = eff_scales[3] if n_branches >= 4 else 0.0

    grid = (triton.cdiv(in_features, _LORA_DA_BK), split_m)
    _fused_1bit_lora_da_bwd_kernel[grid](
        x_2d,
        dh_c,
        bitmask_batched,
        da_out,
        n_rows,
        in_features,
        n_lanes,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=_LORA_DA_BM,
        BK=_LORA_DA_BK,
        SPLIT_M=split_m,
        num_warps=_LORA_FUSED_NUM_WARPS,
        num_stages=2,
    )
    if split_m > 1:
        da_sum = da_out.sum(dim=0)
        return da_sum if da_sum.dtype == target_dtype else da_sum.to(target_dtype)
    return da_out


def _triton_apply_bitmask_scale(
    x_2d: torch.Tensor,
    bitmask_batched: torch.Tensor,
    drop_ps: tuple[float, ...],
) -> torch.Tensor:
    """Reconstruct contiguous ``(B, M, K)`` dropped activations from ``x_2d`` and saved 1-bit masks with zero Philox."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    numel = n_rows * in_features
    n_lanes = bitmask_batched.shape[1]
    out = torch.empty((n_branches, n_rows, in_features), device=x_2d.device, dtype=x_2d.dtype)
    if numel == 0:
        return out

    ik0 = 1.0 / (1.0 - drop_ps[0])
    ik1 = (1.0 / (1.0 - drop_ps[1])) if n_branches >= 2 else 1.0
    ik2 = (1.0 / (1.0 - drop_ps[2])) if n_branches >= 3 else 1.0
    ik3 = (1.0 / (1.0 - drop_ps[3])) if n_branches >= 4 else 1.0
    same_p = n_branches >= 2 and all(p == drop_ps[0] for p in drop_ps)
    numel_div8 = (numel % 8 == 0) and (x_2d.data_ptr() % 16 == 0) and (out.data_ptr() % 16 == 0)
    grid = (triton.cdiv(n_lanes, _DROPOUT_BLOCK_LANES),)
    _apply_bitmask_scale_kernel[grid](
        x_2d,
        bitmask_batched,
        out,
        numel,
        n_lanes,
        ik0,
        ik1,
        ik2,
        ik3,
        N_BRANCHES=n_branches,
        SAME_P=same_p,
        NUMEL_DIV8=numel_div8,
        BLOCK_LANES=_DROPOUT_BLOCK_LANES,
        num_warps=_DROPOUT_NUM_WARPS,
    )
    return out


def _replay_masked_dropout_group(
    x_in: torch.Tensor,
    mask_batched: torch.Tensor,
    drop_ps: tuple[float, ...],
    *,
    is_bitmask: bool,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-for-bit replay of ``x_drop_batched`` from parent ``x_in`` and saved mask during TapeSAC Tier-1 unpack."""
    in_features = x_in.shape[-1]
    n_rows = x_in.numel() // in_features if in_features else 0
    x_2d = _as_contiguous_2d(x_in, n_rows, in_features, compute_dtype)
    if is_bitmask:
        return _triton_apply_bitmask_scale(x_2d, mask_batched, drop_ps)
    n_branches = len(drop_ps)
    out = torch.empty((n_branches, n_rows, in_features), device=x_2d.device, dtype=compute_dtype)
    if x_2d.is_cuda:
        for k, p in enumerate(drop_ps):
            out[k].copy_(torch._masked_scale(x_2d, mask_batched[k], 1.0 / (1.0 - p)))
    else:
        x_f32 = x_2d.float()
        for k, p in enumerate(drop_ps):
            out[k].copy_((x_f32 * mask_batched[k].to(torch.float32) * (1.0 / (1.0 - p))).to(compute_dtype))
    return out


def _triton_multi_branch_masked_scale_add_1bit(
    d_x_2d: torch.Tensor,
    dx_lora_batched: torch.Tensor,
    bitmask_batched: torch.Tensor,
    eff_scales: list[float],
) -> None:
    """In-place ``d_x_2d += sum_b (bitmask_b ? eff_scale_b * dx_lora_b : 0)`` in one HBM pass over ``d_x_2d``."""
    n_branches = len(eff_scales)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    numel = d_x_2d.numel()
    if numel == 0:
        return
    n_lanes = bitmask_batched.shape[1]
    es0 = eff_scales[0]
    es1 = eff_scales[1] if n_branches >= 2 else 0.0
    es2 = eff_scales[2] if n_branches >= 3 else 0.0
    es3 = eff_scales[3] if n_branches >= 4 else 0.0
    numel_div8 = (numel % 8 == 0) and (d_x_2d.data_ptr() % 16 == 0) and (dx_lora_batched.data_ptr() % 16 == 0)
    grid = (triton.cdiv(n_lanes, _DROPOUT_BLOCK_LANES),)
    _multi_branch_masked_scale_add_1bit_kernel[grid](
        d_x_2d,
        dx_lora_batched,
        bitmask_batched,
        numel,
        n_lanes,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        NUMEL_DIV8=numel_div8,
        BLOCK_LANES=_DROPOUT_BLOCK_LANES,
        num_warps=_DROPOUT_NUM_WARPS,
    )


def _triton_multi_branch_masked_scale_add_u8(
    d_x_2d: torch.Tensor,
    dx_lora_batched: torch.Tensor,
    mask_u8_batched: torch.Tensor,
    eff_scales: list[float],
) -> None:
    """In-place ``d_x_2d += sum_b (mask_u8_b ? eff_scale_b * dx_lora_b : 0)`` in one HBM pass over ``d_x_2d``."""
    n_branches = len(eff_scales)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    numel = d_x_2d.numel()
    if numel == 0:
        return
    n_lanes = (numel + 7) // 8
    es0 = eff_scales[0]
    es1 = eff_scales[1] if n_branches >= 2 else 0.0
    es2 = eff_scales[2] if n_branches >= 3 else 0.0
    es3 = eff_scales[3] if n_branches >= 4 else 0.0
    numel_div8 = (
        (numel % 8 == 0)
        and (d_x_2d.data_ptr() % 16 == 0)
        and (dx_lora_batched.data_ptr() % 16 == 0)
        and (mask_u8_batched.data_ptr() % 8 == 0)
    )
    grid = (triton.cdiv(n_lanes, _DROPOUT_BLOCK_LANES),)
    _multi_branch_masked_scale_add_u8_kernel[grid](
        d_x_2d,
        dx_lora_batched,
        mask_u8_batched,
        numel,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        NUMEL_DIV8=numel_div8,
        BLOCK_LANES=_DROPOUT_BLOCK_LANES,
        num_warps=_DROPOUT_NUM_WARPS,
    )


def _triton_fused_1bit_lora_dx_add_group(
    d_x_2d: torch.Tensor,
    dh_batched: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    a_batched: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    bitmask_batched: torch.Tensor,
    eff_scales: list[float],
) -> None:
    """Zero-spill fused ``d_x_2d += sum_b (bitmask_b ? eff_scale_b * (d_h_b @ A_b) : 0)`` for ``K % 8 == 0``."""
    n_branches = len(eff_scales)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = d_x_2d.shape
    if n_rows == 0 or in_features == 0:
        return
    assert in_features % 8 == 0, "Fused 1-bit LoRA dX add requires in_features divisible by 8."
    dh_t = dh_batched if isinstance(dh_batched, torch.Tensor) else torch.stack(list(dh_batched), dim=0)
    a_t = a_batched if isinstance(a_batched, torch.Tensor) else torch.stack(list(a_batched), dim=0)
    rank = a_t.shape[1]
    assert dh_t.shape == (n_branches, n_rows, rank) and a_t.shape == (n_branches, rank, in_features)
    n_lanes = bitmask_batched.shape[1]
    dh_c = dh_t.contiguous()
    a_c = a_t.contiguous()
    r_pad = _pad_rank_tc(rank)
    bk = min(_DX_FUSED_BK, r_pad)

    es0 = eff_scales[0]
    es1 = eff_scales[1] if n_branches >= 2 else 0.0
    es2 = eff_scales[2] if n_branches >= 3 else 0.0
    es3 = eff_scales[3] if n_branches >= 4 else 0.0

    grid = (triton.cdiv(n_rows, _DX_FUSED_BM), triton.cdiv(in_features, _DX_FUSED_BN))
    _fused_1bit_lora_dx_add_kernel[grid](
        d_x_2d,
        dh_c,
        a_c,
        bitmask_batched,
        n_rows,
        in_features,
        n_lanes,
        es0,
        es1,
        es2,
        es3,
        N_BRANCHES=n_branches,
        R=rank,
        R_PAD=r_pad,
        BM=_DX_FUSED_BM,
        BN=_DX_FUSED_BN,
        BK=bk,
        num_warps=_LORA_FUSED_NUM_WARPS,
        num_stages=2,
    )


def _select_lora_dropout_strategy(
    x_2d: torch.Tensor,
    rank: int,
    n_branches: int,
) -> tuple[bool, bool]:
    """Select ``(use_zero_drop_fwd_da, use_fused_dx)`` for ``(device, dtype, K, R, B)`` via a one-time live CUDA
    micro-A/B probe so fused Philox-LoRA kernels engage only when strictly faster on the active GPU."""
    mode = _lora_zero_drop_env_mode()
    if mode in ("0", "false", "off", "no"):
        return False, False
    if mode in ("1", "true", "on", "force"):
        return True, True
    if mode == "dx_only":
        return False, True

    device = x_2d.device
    if device.type != "cuda" or triton is None or x_2d.dtype not in _TENSOR_CORE_DTYPES:
        return False, False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    in_features = int(x_2d.shape[1])
    key = (dev_idx, x_2d.dtype, in_features, int(rank), int(n_branches))
    cached = _lora_strategy_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False, False

    # Probe on a representative row count (clamped so transient probe VRAM stays <= 256 MiB even for wide K).
    max_probe_rows = 4096 if in_features <= 8192 else 2048
    probe_rows = max(512, min(max_probe_rows, int(x_2d.shape[0])))
    try:
        with torch.no_grad():
            px = torch.empty((probe_rows, in_features), device=device, dtype=x_2d.dtype)
            pa = torch.empty((n_branches, rank, in_features), device=device, dtype=x_2d.dtype)
            pdh = torch.empty((n_branches, probe_rows, rank), device=device, dtype=x_2d.dtype)
            pdx = torch.empty((probe_rows, in_features), device=device, dtype=x_2d.dtype)
            ps = [0.05] * n_branches
            effs = [2.0 / 0.95] * n_branches
            seeds = [17 + i * 31 for i in range(n_branches)]

            def _w4_fwd_da():
                xd_b, bm_b = _triton_multi_branch_dropout_fwd(px, ps, need_mask=True, seeds=seeds)
                if n_branches == 1:
                    _ = torch.mm(xd_b[0], pa[0].t())
                    _ = _mm_lora_grad(pdh[0].t(), xd_b[0], 2.0, x_2d.dtype, x_2d.dtype)
                else:
                    _ = torch.bmm(xd_b, pa.transpose(1, 2))
                    _ = _bmm_lora_grad(pdh.transpose(1, 2), xd_b, 2.0, x_2d.dtype, x_2d.dtype)
                return bm_b

            def _w5_fwd_da():
                _, bm_b = _triton_fused_philox_lora_a_fwd(px, pa, ps, need_mask=True, seeds=seeds)
                assert bm_b is not None
                _ = _triton_fused_1bit_lora_da_bwd(px, pdh, bm_b, effs, x_2d.dtype)
                return bm_b

            bm_fixed = _w5_fwd_da()
            assert bm_fixed is not None

            def _w4_dx():
                dxl = torch.mm(pdh[0], pa[0]).unsqueeze(0) if n_branches == 1 else torch.bmm(pdh, pa)
                _triton_multi_branch_masked_scale_add_1bit(pdx, dxl, bm_fixed, effs)

            def _w5_dx():
                _triton_fused_1bit_lora_dx_add_group(pdx, pdh, pa, bm_fixed, effs)

            t_w4_fda = _time_cuda_ms(_w4_fwd_da, warmup=2, iters=5)
            t_w5_fda = _time_cuda_ms(_w5_fwd_da, warmup=2, iters=5)
            t_w4_dx = _time_cuda_ms(_w4_dx, warmup=2, iters=5)
            t_w5_dx = _time_cuda_ms(_w5_dx, warmup=2, iters=5)
            # Zero-drop also eliminates 22.8 GiB of saved x_drop_b activations, so tolerate <=2% timing tie.
            decision = (t_w5_fda <= t_w4_fda * 1.02, t_w5_dx < t_w4_dx)
            logger.debug(
                "LoRA dropout A/B (K=%d,R=%d,B=%d): fwd+dA w4=%.3fms vs w5=%.3fms | dX w4=%.3fms vs w5=%.3fms -> %s",
                in_features,
                rank,
                n_branches,
                t_w4_fda,
                t_w5_fda,
                t_w4_dx,
                t_w5_dx,
                decision,
            )
    except Exception:
        decision = (False, False)
    _lora_strategy_cache[key] = decision
    return decision


def _as_contiguous_2d(t: torch.Tensor, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    t_c = t if t.dtype == dtype else t.to(dtype)
    if t_c.is_contiguous():
        return t_c.view(rows, cols)
    return t_c.contiguous().view(rows, cols)


def _mm_lora_grad(
    lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, target_dtype: torch.dtype, compute_dtype: torch.dtype
) -> torch.Tensor:
    """Compute ``scaling * (lhs @ rhs)`` folding ``alpha=scaling`` directly into the BLAS epilogue (``beta=0``)."""
    if target_dtype == torch.float32 and compute_dtype in _TENSOR_CORE_DTYPES:
        if lhs.is_cuda:
            if scaling == 1.0:
                return torch.mm(lhs, rhs, out_dtype=torch.float32)
            out = torch.empty((lhs.shape[0], rhs.shape[1]), device=lhs.device, dtype=torch.float32)
            return torch.addmm(out, lhs, rhs, beta=0, alpha=scaling, out_dtype=torch.float32, out=out)
        out = mm_fp32(lhs, rhs)
        if scaling != 1.0:
            out.mul_(scaling)
        return out
    if scaling == 1.0:
        out = torch.mm(lhs, rhs)
    else:
        out = torch.empty((lhs.shape[0], rhs.shape[1]), device=lhs.device, dtype=compute_dtype)
        torch.addmm(out, lhs, rhs, beta=0, alpha=scaling, out=out)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def _bmm_lora_grad(
    lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, target_dtype: torch.dtype, compute_dtype: torch.dtype
) -> torch.Tensor:
    """Batched ``scaling * (lhs @ rhs)`` via a single cuBLAS strided-batched GEMM with fused ``beta=0, alpha=s``."""
    batch, m_dim, _ = lhs.shape
    n_dim = rhs.shape[2]
    if target_dtype == torch.float32 and compute_dtype in _TENSOR_CORE_DTYPES:
        if lhs.is_cuda:
            if scaling == 1.0:
                return torch.bmm(lhs, rhs, out_dtype=torch.float32)
            out = torch.empty((batch, m_dim, n_dim), device=lhs.device, dtype=torch.float32)
            return torch.baddbmm(out, lhs, rhs, beta=0, alpha=scaling, out_dtype=torch.float32, out=out)
        out = bmm_fp32(lhs, rhs)
        if scaling != 1.0:
            out.mul_(scaling)
        return out
    if scaling == 1.0:
        out = torch.bmm(lhs, rhs)
    else:
        out = torch.empty((batch, m_dim, n_dim), device=lhs.device, dtype=compute_dtype)
        torch.baddbmm(out, lhs, rhs, beta=0, alpha=scaling, out=out)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def _apply_dropout_group_fwd(
    x_2d: torch.Tensor,
    drop_ps: list[float],
    *,
    need_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Apply dropout across ``1..4`` sibling branches sharing ``x_2d``. Returns ``(x_drop_batched, mask_batched,
    is_bitmask)``, where ``x_drop_batched`` is contiguous ``(B, M, K)`` and ``mask_batched`` is ``None`` when
    ``need_mask`` is ``False``."""
    if _can_use_triton_bitmask_dropout(x_2d, drop_ps):
        x_drop_b, bitmask_b = _triton_multi_branch_dropout_fwd(x_2d, drop_ps, need_mask=need_mask)
        return x_drop_b, bitmask_b, True

    device = x_2d.device
    compute_dtype = x_2d.dtype
    x_drops: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for p in drop_ps:
        keep_p = 1.0 - p
        if device.type == "cuda":
            x_drop, drop_mask = torch._fused_dropout(x_2d, keep_p)
        else:
            drop_mask = (torch.rand(x_2d.shape, device=device, dtype=torch.float32) < keep_p).to(torch.uint8)
            x_drop = (x_2d.float() * drop_mask.to(torch.float32) * (1.0 / keep_p)).to(compute_dtype)
        x_drops.append(x_drop)
        if need_mask:
            masks.append(drop_mask)

    x_drop_b = x_drops[0].unsqueeze(0) if len(x_drops) == 1 else torch.stack(x_drops, dim=0)
    if not need_mask:
        return x_drop_b, None, False
    mask_b = masks[0].unsqueeze(0) if len(masks) == 1 else torch.stack(masks, dim=0)
    return x_drop_b, mask_b, False


def _apply_dx_lora_masked_add(
    d_x_2d: torch.Tensor,
    dx_lora_batched: torch.Tensor,
    mask_batched: torch.Tensor,
    eff_scales: list[float],
    *,
    is_bitmask: bool,
) -> None:
    """In-place ``d_x_2d += sum_b (mask_b ? eff_scale_b * dx_lora_b : 0)`` across ``1..4`` branches."""
    if is_bitmask:
        _triton_multi_branch_masked_scale_add_1bit(d_x_2d, dx_lora_batched, mask_batched, eff_scales)
        return
    if (
        triton is not None
        and d_x_2d.is_cuda
        and d_x_2d.dtype in _FUSED_DTYPES
        and len(eff_scales) <= _MAX_DROPOUT_BRANCHES
    ):
        _triton_multi_branch_masked_scale_add_u8(d_x_2d, dx_lora_batched, mask_batched, eff_scales)
        return
    compute_dtype = d_x_2d.dtype
    for k, eff_scale in enumerate(eff_scales):
        if d_x_2d.is_cuda:
            d_x_2d.add_(torch._masked_scale(dx_lora_batched[k], mask_batched[k], eff_scale))
        else:
            d_x_2d.add_((dx_lora_batched[k].float() * mask_batched[k].to(torch.float32) * eff_scale).to(compute_dtype))


def _fused_lora_linear_no_grad(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
    compute_dtype: torch.dtype,
    fp8_plan: tuple[FrozenFp8Weight, bool, bool] | None = None,
) -> torch.Tensor:
    """Direct no-grad forward (skips autograd node creation and allocates zero dropout masks, including during Pass 1
    of ``use_reentrant=True`` activation checkpointing while consuming identical RNG draws to Pass 2)."""
    orig_shape = x.shape
    in_features = orig_shape[-1]
    out_features = base_w.shape[0]
    n_rows = x.numel() // in_features if in_features else 0
    if n_rows == 0:
        return torch.empty((*orig_shape[:-1], out_features), device=x.device, dtype=compute_dtype)

    with _no_autocast(x.device.type):
        x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        if fp8_plan is not None and base_b is None:
            frozen, _, use_fast_accum = fp8_plan
            out_2d = sm90_fp8_frozen_base_mm(
                x_2d,
                frozen.w_fp8_row,
                frozen.scale_row,
                out_dtype=compute_dtype,
                use_fast_accum=use_fast_accum,
            )
        else:
            base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            base_b_c = (
                None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
            )
            out_2d = F.linear(x_2d, base_w_c, base_b_c)
        if training and dropout_p > 0.0:
            if _can_use_tc_regmask_lora(x_2d, [dropout_p], a_c.shape[0], 1) and _select_tc_regmask_lora(
                x_2d.device, x_2d.dtype, a_c.shape[0], 1
            ):
                h_b, _, _ = _triton_tc_regmask_lora_fwd(x_2d, a_c.unsqueeze(0), [dropout_p])
                h = h_b[0]
            elif _can_use_sparse_complement_lora(x_2d, [dropout_p], a_c.shape[0], 1):
                h_b, _, _ = _triton_sc_lora_fwd(x_2d, a_c.t().contiguous(), [dropout_p], rank=a_c.shape[0])
                h = h_b[0]
            elif _can_use_fused_zero_drop_lora(x_2d, [dropout_p], a_c.shape[0], 1):
                use_zero_drop, _ = _select_lora_dropout_strategy(x_2d, a_c.shape[0], 1)
                if use_zero_drop:
                    h_b, _ = _triton_fused_philox_lora_a_fwd(x_2d, a_c.unsqueeze(0), [dropout_p], need_mask=False)
                    h = h_b[0]
                else:
                    x_drop_b, _, _ = _apply_dropout_group_fwd(x_2d, [dropout_p], need_mask=False)
                    h = torch.mm(x_drop_b[0], a_c.t())
            else:
                x_drop_b, _, _ = _apply_dropout_group_fwd(x_2d, [dropout_p], need_mask=False)
                h = torch.mm(x_drop_b[0], a_c.t())
        else:
            h = torch.mm(x_2d, a_c.t())
        torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)
    return out_2d.view(*orig_shape[:-1], out_features)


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
        fp8_plan: tuple[FrozenFp8Weight, bool, bool] | None = None,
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
        ctx.is_bitmask = False
        ctx.zero_drop_mode = False
        ctx.tc_regmask_mode = False
        ctx.tc_seed_salt = 0
        ctx.sc_mode = False
        ctx.sc_seeds = ()
        ctx.use_fused_dx = False
        ctx.fp8_fast_accum = True

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, base_w, lora_a_w, lora_b_w, None, None)
            return torch.empty((*orig_shape[:-1], out_features), device=device, dtype=compute_dtype)

        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[3]
        needs_b = ctx.needs_input_grad[4]

        fp8_w_col: torch.Tensor | None = None
        fp8_scale_col: torch.Tensor | None = None
        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            if fp8_plan is not None and base_b is None:
                frozen, use_fp8_bwd, use_fast_accum = fp8_plan
                out_2d = sm90_fp8_frozen_base_mm(
                    x_2d,
                    frozen.w_fp8_row,
                    frozen.scale_row,
                    out_dtype=compute_dtype,
                    use_fast_accum=use_fast_accum,
                )
                ctx.fp8_fast_accum = use_fast_accum
                if use_fp8_bwd and frozen.w_fp8_col is not None and frozen.scale_col is not None:
                    fp8_w_col = frozen.w_fp8_col
                    fp8_scale_col = frozen.scale_col
            else:
                base_b_c = (
                    None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
                )
                out_2d = F.linear(x_2d, base_w_c, base_b_c)

            use_dropout = training and dropout_p > 0.0
            mask_batched: torch.Tensor | None = None
            a_saved = a_c
            region = active_tape_sac_region() if needs_a else None
            use_tc = (
                use_dropout
                and _can_use_tc_regmask_lora(x_2d, [dropout_p], a_c.shape[0], 1)
                and _select_tc_regmask_lora(x_2d.device, x_2d.dtype, a_c.shape[0], 1)
            )
            use_sc = use_dropout and not use_tc and _can_use_sparse_complement_lora(x_2d, [dropout_p], a_c.shape[0], 1)
            use_zero_drop = False
            use_fused_dx = False
            if (
                use_dropout
                and not use_tc
                and not use_sc
                and _can_use_fused_zero_drop_lora(x_2d, [dropout_p], a_c.shape[0], 1)
            ):
                use_zero_drop, use_fused_dx = _select_lora_dropout_strategy(x_2d, a_c.shape[0], 1)

            if use_tc:
                h_b, tc_salt, tc_gpu_seed = _triton_tc_regmask_lora_fwd(x_2d, a_c.unsqueeze(0), [dropout_p])
                h = h_b[0]
                x_saved = x_2d
                mask_batched = tc_gpu_seed
                ctx.tc_regmask_mode = True
                ctx.tc_seed_salt = tc_salt
                if region is not None and region.dry_run and region.is_registered(x_2d):
                    region.record_dry_run_saved(x_2d)
            elif use_sc:
                a_t_c = a_c.t().contiguous()
                h_b, sc_seeds, sc_gpu_seed = _triton_sc_lora_fwd(x_2d, a_t_c, [dropout_p], rank=a_c.shape[0])
                h = h_b[0]
                x_saved = x_2d
                mask_batched = sc_gpu_seed
                a_saved = a_t_c
                ctx.sc_mode = True
                ctx.sc_seeds = tuple(sc_seeds)
                if region is not None and region.dry_run and region.is_registered(x_2d):
                    region.record_dry_run_saved(x_2d)
            elif use_dropout and use_zero_drop:
                need_mask = needs_x or needs_a
                h_b, mask_batched = _triton_fused_philox_lora_a_fwd(
                    x_2d, a_c.unsqueeze(0), [dropout_p], need_mask=need_mask
                )
                h = h_b[0]
                x_saved = x_2d
                ctx.is_bitmask = True
                ctx.zero_drop_mode = True
                ctx.use_fused_dx = use_fused_dx
                if region is not None and region.dry_run and region.is_registered(x_2d):
                    region.record_dry_run_saved(x_2d)
            elif use_dropout:
                x_handle = region.capture(x_2d) if region is not None else None
                can_evict_drop = x_handle is not None and x_handle.is_free_to_capture
                need_mask = needs_x or (can_evict_drop and region is not None and region.evict_enabled)
                x_drop_b, mask_batched, is_bitmask = _apply_dropout_group_fwd(x_2d, [dropout_p], need_mask=need_mask)
                ctx.is_bitmask = is_bitmask
                ctx.use_fused_dx = use_fused_dx and is_bitmask
                if can_evict_drop and region is not None and x_handle is not None:
                    if region.dry_run:
                        region.register(x_drop_b, None)
                        region.record_dry_run_saved(x_drop_b)
                    elif mask_batched is not None:
                        drop_ps_t = (dropout_p,)
                        _m = mask_batched
                        _bm = is_bitmask
                        _dt = compute_dtype
                        _h = x_handle
                        region.register(
                            x_drop_b,
                            lambda h=_h, m=_m, ps=drop_ps_t, bm=_bm, dt=_dt: _replay_masked_dropout_group(
                                h.materialize(), m, ps, is_bitmask=bm, compute_dtype=dt
                            ),
                            deps=(x_handle,),
                        )
                x_drop = x_drop_b[0]
                h = torch.mm(x_drop, a_c.t())
                x_saved = x_drop
            else:
                if region is not None and region.dry_run and region.is_registered(x_2d):
                    region.record_dry_run_saved(x_2d)
                h = torch.mm(x_2d, a_c.t())
                x_saved = x_2d

            torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)

        save_x = x_saved if needs_a else None
        save_h = h if needs_b else None
        save_mask = (
            mask_batched
            if (
                mask_batched is not None
                and (needs_x or ((ctx.zero_drop_mode or ctx.sc_mode or ctx.tc_regmask_mode) and needs_a))
            )
            else None
        )
        ctx.save_for_backward(save_x, save_h, save_mask, base_w_c, a_saved, b_c, fp8_w_col, fp8_scale_col)
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_saved, h, mask_batched, base_w_c, a_c, b_c, fp8_w_col, fp8_scale_col = ctx.saved_tensors
        needs_x, _, _, needs_a, needs_b = ctx.needs_input_grad[:5]

        if ctx.empty:
            d_x = torch.zeros(ctx.orig_shape, device=base_w_c.device, dtype=ctx.x_dtype) if needs_x else None
            d_a = torch.zeros(a_c.shape, device=a_c.device, dtype=ctx.a_dtype) if needs_a else None
            d_b = torch.zeros(b_c.shape, device=b_c.device, dtype=ctx.b_dtype) if needs_b else None
            return d_x, None, None, d_a, d_b, None, None, None, None, None

        compute_dtype = ctx.compute_dtype
        scaling = ctx.scaling
        out_features = base_w_c.shape[0]
        device = grad_out.device
        n_rows = grad_out.numel() // out_features

        with _no_autocast(device.type):
            d_out_2d = _as_contiguous_2d(grad_out, n_rows, out_features, compute_dtype)

            d_b: torch.Tensor | None = None
            if needs_b:
                d_b = _mm_lora_grad(d_out_2d.t(), h, scaling, ctx.b_dtype, compute_dtype)

            d_h = torch.mm(d_out_2d, b_c) if (needs_a or needs_x) else None

            d_a: torch.Tensor | None = None
            if needs_a:
                if ctx.tc_regmask_mode:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    d_a = _triton_tc_regmask_lora_da_bwd(
                        x_saved,
                        d_h.unsqueeze(0),
                        [ctx.dropout_p],
                        [eff_scale],
                        ctx.a_dtype,
                        seed_salt=ctx.tc_seed_salt,
                        gpu_seed=mask_batched,
                    )[0]
                elif ctx.sc_mode:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    d_a = _triton_sc_lora_da_bwd(
                        x_saved,
                        d_h,
                        [ctx.dropout_p],
                        [eff_scale],
                        list(ctx.sc_seeds),
                        mask_batched,
                        rank=d_h.shape[1],
                        target_dtypes=[ctx.a_dtype],
                    )[0]
                elif ctx.zero_drop_mode and mask_batched is not None:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    d_a = _triton_fused_1bit_lora_da_bwd(
                        x_saved, d_h.unsqueeze(0), mask_batched, [eff_scale], ctx.a_dtype
                    )[0]
                else:
                    d_a = _mm_lora_grad(d_h.t(), x_saved, scaling, ctx.a_dtype, compute_dtype)

            d_x: torch.Tensor | None = None
            if needs_x:
                if fp8_w_col is not None and fp8_scale_col is not None:
                    d_x_2d = sm90_fp8_frozen_base_mm(
                        d_out_2d,
                        fp8_w_col,
                        fp8_scale_col,
                        out_dtype=compute_dtype,
                        use_fast_accum=ctx.fp8_fast_accum,
                    )
                else:
                    d_x_2d = torch.mm(d_out_2d, base_w_c)
                if ctx.tc_regmask_mode:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    _triton_tc_regmask_lora_dx_bwd(
                        d_x_2d,
                        d_h.unsqueeze(0),
                        a_c.unsqueeze(0),
                        [ctx.dropout_p],
                        [eff_scale],
                        seed_salt=ctx.tc_seed_salt,
                        gpu_seed=mask_batched,
                    )
                elif ctx.sc_mode:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    _triton_sc_lora_dx_bwd(
                        d_x_2d,
                        d_h,
                        a_c,
                        [ctx.dropout_p],
                        [eff_scale],
                        list(ctx.sc_seeds),
                        mask_batched,
                        rank=d_h.shape[1],
                    )
                elif mask_batched is not None:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    if ctx.use_fused_dx and _can_use_fused_dx_1bit(d_x_2d, a_c.shape[0], 1, ctx.is_bitmask):
                        _triton_fused_1bit_lora_dx_add_group(
                            d_x_2d, d_h.unsqueeze(0), a_c.unsqueeze(0), mask_batched, [eff_scale]
                        )
                    else:
                        d_x_lora = torch.mm(d_h, a_c)
                        _apply_dx_lora_masked_add(
                            d_x_2d, d_x_lora.unsqueeze(0), mask_batched, [eff_scale], is_bitmask=ctx.is_bitmask
                        )
                else:
                    torch.addmm(d_x_2d, d_h, a_c, beta=1.0, alpha=scaling, out=d_x_2d)
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

        return d_x, None, None, d_a, d_b, None, None, None, None, None


def _chunk_indices(indices: list[int], max_group: int = _MAX_DROPOUT_BRANCHES) -> list[list[int]]:
    return [indices[start : start + max_group] for start in range(0, len(indices), max_group)]


def _fused_packed_lora_no_grad(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    packed_b: torch.Tensor | None,
    out_widths: tuple[int, ...],
    lora_meta: tuple[tuple[int, int, float, float, bool], ...],
    compute_dtype: torch.dtype,
    return_packed: bool,
    lora_weights: tuple[torch.Tensor, ...],
    fp8_plan: tuple[FrozenFp8Weight, bool, bool] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Direct no-grad packed forward (skips autograd node creation and allocates zero dropout masks, including during
    Pass 1 of ``use_reentrant=True`` activation checkpointing while matching Pass 2 RNG draws)."""
    orig_shape = x.shape
    in_features = orig_shape[-1]
    total_out = packed_w.shape[0]
    n_rows = x.numel() // in_features if in_features else 0
    n_lora = len(lora_meta)

    if n_rows == 0:
        empty_out = torch.empty((*orig_shape[:-1], total_out), device=x.device, dtype=compute_dtype)
        if return_packed:
            return empty_out
        slices = []
        off = 0
        for width in out_widths:
            slices.append(empty_out[..., off : off + width])
            off += width
        return tuple(slices)

    with _no_autocast(x.device.type):
        x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
        if fp8_plan is not None and packed_b is None:
            frozen, _, use_fast_accum = fp8_plan
            out_2d = sm90_fp8_frozen_base_mm(
                x_2d,
                frozen.w_fp8_row,
                frozen.scale_row,
                out_dtype=compute_dtype,
                use_fast_accum=use_fast_accum,
            )
        else:
            packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
            packed_b_c = (
                None
                if packed_b is None
                else (packed_b if packed_b.dtype == compute_dtype else packed_b.to(compute_dtype))
            )
            out_2d = F.linear(x_2d, packed_w_c, packed_b_c)

        if n_lora > 0:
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
            drop_idx = [j for j in range(n_lora) if do_drops[j]]
            nodrop_idx = [j for j in range(n_lora) if not do_drops[j]]
            h_list: list[torch.Tensor] = [None] * n_lora  # type: ignore[list-item]

            if len(nodrop_idx) == 1:
                j = nodrop_idx[0]
                h_list[j] = torch.mm(x_2d, a_cs[j].t())
            elif len(nodrop_idx) >= 2:
                a_cat = torch.cat([a_cs[j] for j in nodrop_idx], dim=0)
                h_cat = torch.mm(x_2d, a_cat.t())
                r_off = 0
                for j in nodrop_idx:
                    rj = a_cs[j].shape[0]
                    h_list[j] = h_cat[:, r_off : r_off + rj].contiguous()
                    r_off += rj

            for grp in _chunk_indices(drop_idx, _MAX_DROPOUT_BRANCHES):
                drop_ps_list = [lora_meta[j][3] for j in grp]
                equal_rank = len({a_cs[j].shape[0] for j in grp}) == 1
                if (
                    equal_rank
                    and _can_use_tc_regmask_lora(x_2d, drop_ps_list, a_cs[grp[0]].shape[0], len(grp))
                    and _select_tc_regmask_lora(x_2d.device, x_2d.dtype, a_cs[grp[0]].shape[0], len(grp))
                ):
                    a_b = a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else torch.stack([a_cs[j] for j in grp], dim=0)
                    h_b, _, _ = _triton_tc_regmask_lora_fwd(x_2d, a_b, drop_ps_list)
                    for k, j in enumerate(grp):
                        h_list[j] = h_b[k]
                    continue
                if equal_rank and _can_use_sparse_complement_lora(x_2d, drop_ps_list, a_cs[grp[0]].shape[0], len(grp)):
                    a_t_cat = (
                        a_cs[grp[0]].t().contiguous()
                        if len(grp) == 1
                        else torch.cat([a_cs[j] for j in grp], dim=0).t().contiguous()
                    )
                    h_b, _, _ = _triton_sc_lora_fwd(x_2d, a_t_cat, drop_ps_list, rank=a_cs[grp[0]].shape[0])
                    for k, j in enumerate(grp):
                        h_list[j] = h_b[k]
                    continue
                if equal_rank and _can_use_fused_zero_drop_lora(x_2d, drop_ps_list, a_cs[grp[0]].shape[0], len(grp)):
                    use_zero_drop, _ = _select_lora_dropout_strategy(x_2d, a_cs[grp[0]].shape[0], len(grp))
                    if use_zero_drop:
                        a_b = (
                            a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else torch.stack([a_cs[j] for j in grp], dim=0)
                        )
                        h_b, _ = _triton_fused_philox_lora_a_fwd(x_2d, a_b, drop_ps_list, need_mask=False)
                        for k, j in enumerate(grp):
                            h_list[j] = h_b[k]
                        continue
                x_drop_b, _, _ = _apply_dropout_group_fwd(x_2d, drop_ps_list, need_mask=False)
                if len(grp) == 1:
                    j = grp[0]
                    h_list[j] = torch.mm(x_drop_b[0], a_cs[j].t())
                elif equal_rank:
                    a_b = torch.stack([a_cs[j] for j in grp], dim=0)
                    h_b = torch.bmm(x_drop_b, a_b.transpose(1, 2))
                    for k, j in enumerate(grp):
                        h_list[j] = h_b[k]
                else:
                    for k, j in enumerate(grp):
                        h_list[j] = torch.mm(x_drop_b[k], a_cs[j].t())

            for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                out_slice = out_2d[:, out_off : out_off + out_w]
                torch.addmm(out_slice, h_list[j], b_cs[j].t(), beta=1.0, alpha=scaling, out=out_slice)

    out_nd = out_2d.view(*orig_shape[:-1], total_out)
    if return_packed:
        return out_nd
    slices = []
    off = 0
    for width in out_widths:
        slices.append(out_nd[..., off : off + width])
        off += width
    return tuple(slices)


@dataclass(frozen=True, slots=True)
class _PackedDropGroupResult:
    saved_x_drop: torch.Tensor | None
    saved_mask: torch.Tensor | None
    saved_a: torch.Tensor | None
    is_bitmask: bool
    zero_mode: bool
    tc_mode: bool
    tc_salt: int
    sc_mode: bool
    sc_seeds: tuple[int, ...]
    use_fused_dx: bool
    zero_drop_needs_a: bool


def _slice_packed_output(
    out_nd: torch.Tensor, out_widths: tuple[int, ...], return_packed: bool
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    if return_packed:
        return out_nd
    slices = []
    off = 0
    for width in out_widths:
        slices.append(out_nd[..., off : off + width])
        off += width
    return tuple(slices)


def _run_packed_base_projection(
    x_2d: torch.Tensor,
    packed_w_c: torch.Tensor,
    packed_b: torch.Tensor | None,
    compute_dtype: torch.dtype,
    fp8_plan: tuple[FrozenFp8Weight, bool, bool] | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, bool]:
    # One fat Hopper WGMMA (or SM90 pre-quantized FP8) base projection across all sibling outputs.
    if fp8_plan is not None and packed_b is None:
        frozen, use_fp8_bwd, use_fast_accum = fp8_plan
        out_2d = sm90_fp8_frozen_base_mm(
            x_2d,
            frozen.w_fp8_row,
            frozen.scale_row,
            out_dtype=compute_dtype,
            use_fast_accum=use_fast_accum,
        )
        if use_fp8_bwd and frozen.w_fp8_col is not None and frozen.scale_col is not None:
            return out_2d, frozen.w_fp8_col, frozen.scale_col, use_fast_accum
        return out_2d, None, None, use_fast_accum

    packed_b_c = (
        None if packed_b is None else (packed_b if packed_b.dtype == compute_dtype else packed_b.to(compute_dtype))
    )
    return F.linear(x_2d, packed_w_c, packed_b_c), None, None, True


def _run_packed_nodrop_lora_a(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    nodrop_idx: list[int],
    ranks: tuple[int, ...],
    h_list: list[torch.Tensor],
) -> None:
    # Non-dropout branches share x_2d -> pack low-rank A along rank for one cuBLAS WGMMA GEMM.
    if len(nodrop_idx) == 1:
        j = nodrop_idx[0]
        h_list[j] = torch.mm(x_2d, a_cs[j].t())
    elif len(nodrop_idx) >= 2:
        a_cat = torch.cat([a_cs[j] for j in nodrop_idx], dim=0)
        h_cat = torch.mm(x_2d, a_cat.t())
        r_off = 0
        for j in nodrop_idx:
            rj = ranks[j]
            h_list[j] = h_cat[:, r_off : r_off + rj].contiguous()
            r_off += rj


def _run_packed_drop_group_tc(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    grp: tuple[int, ...],
    drop_ps_list: list[float],
    *,
    needs_x: bool,
    grp_needs_a: bool,
    region: Any,
    h_list: list[torch.Tensor],
    bundled_in_a_group: list[bool],
) -> _PackedDropGroupResult:
    a_b = a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else torch.stack([a_cs[j] for j in grp], dim=0)
    h_b, tc_salt, tc_gpu_seed = _triton_tc_regmask_lora_fwd(x_2d, a_b, drop_ps_list)
    for k, j in enumerate(grp):
        h_list[j] = h_b[k]
        if len(grp) >= 2:
            bundled_in_a_group[j] = True
    if grp_needs_a and region is not None and region.dry_run and region.is_registered(x_2d):
        region.record_dry_run_saved(x_2d)
    return _PackedDropGroupResult(
        saved_x_drop=None,
        saved_mask=tc_gpu_seed if (tc_gpu_seed is not None and (needs_x or grp_needs_a)) else None,
        saved_a=a_b if (needs_x and len(grp) >= 2) else None,
        is_bitmask=False,
        zero_mode=False,
        tc_mode=True,
        tc_salt=tc_salt,
        sc_mode=False,
        sc_seeds=(),
        use_fused_dx=False,
        zero_drop_needs_a=grp_needs_a,
    )


def _run_packed_drop_group_sc(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    grp: tuple[int, ...],
    drop_ps_list: list[float],
    rank: int,
    *,
    needs_x: bool,
    grp_needs_a: bool,
    region: Any,
    h_list: list[torch.Tensor],
    bundled_in_a_group: list[bool],
) -> _PackedDropGroupResult:
    a_t_cat = (
        a_cs[grp[0]].t().contiguous() if len(grp) == 1 else torch.cat([a_cs[j] for j in grp], dim=0).t().contiguous()
    )
    h_b, sc_seeds, sc_gpu_seed = _triton_sc_lora_fwd(x_2d, a_t_cat, drop_ps_list, rank=rank)
    for k, j in enumerate(grp):
        h_list[j] = h_b[k]
        bundled_in_a_group[j] = True
    if grp_needs_a and region is not None and region.dry_run and region.is_registered(x_2d):
        region.record_dry_run_saved(x_2d)
    return _PackedDropGroupResult(
        saved_x_drop=None,
        saved_mask=sc_gpu_seed if (sc_gpu_seed is not None and (needs_x or grp_needs_a)) else None,
        saved_a=a_t_cat if needs_x else None,
        is_bitmask=False,
        zero_mode=False,
        tc_mode=False,
        tc_salt=0,
        sc_mode=True,
        sc_seeds=tuple(sc_seeds),
        use_fused_dx=False,
        zero_drop_needs_a=grp_needs_a,
    )


def _run_packed_drop_group_zero(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    grp: tuple[int, ...],
    drop_ps_list: list[float],
    *,
    needs_x: bool,
    grp_needs_a: bool,
    use_fused_dx: bool,
    region: Any,
    h_list: list[torch.Tensor],
    bundled_in_a_group: list[bool],
) -> _PackedDropGroupResult:
    need_mask = needs_x or grp_needs_a
    a_b = a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else torch.stack([a_cs[j] for j in grp], dim=0)
    h_b, mask_b = _triton_fused_philox_lora_a_fwd(x_2d, a_b, drop_ps_list, need_mask=need_mask)
    for k, j in enumerate(grp):
        h_list[j] = h_b[k]
        if len(grp) >= 2:
            bundled_in_a_group[j] = True
    if grp_needs_a and region is not None and region.dry_run and region.is_registered(x_2d):
        region.record_dry_run_saved(x_2d)
    return _PackedDropGroupResult(
        saved_x_drop=None,
        saved_mask=mask_b if (mask_b is not None and (needs_x or grp_needs_a)) else None,
        saved_a=a_b if (needs_x and len(grp) >= 2) else None,
        is_bitmask=True,
        zero_mode=True,
        tc_mode=False,
        tc_salt=0,
        sc_mode=False,
        sc_seeds=(),
        use_fused_dx=use_fused_dx,
        zero_drop_needs_a=grp_needs_a,
    )


def _run_packed_drop_group_standard(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    grp: tuple[int, ...],
    drop_ps_list: list[float],
    *,
    equal_rank: bool,
    compute_dtype: torch.dtype,
    needs_x: bool,
    grp_needs_a: bool,
    use_fused_dx: bool,
    region: Any,
    x_handle: Any,
    h_list: list[torch.Tensor],
    bundled_in_a_group: list[bool],
) -> _PackedDropGroupResult:
    can_evict_grp = (
        region is not None and x_handle is not None and grp_needs_a and (len(grp) >= 2 or x_handle.is_free_to_capture)
    )
    need_mask = needs_x or (can_evict_grp and region is not None and region.evict_enabled)
    x_drop_b, mask_b, is_bitmask = _apply_dropout_group_fwd(x_2d, drop_ps_list, need_mask=need_mask)
    if can_evict_grp and region is not None and x_handle is not None:
        if region.dry_run:
            region.register(x_drop_b, None)
            region.record_dry_run_saved(x_drop_b)
        elif mask_b is not None:
            drop_ps_t = tuple(drop_ps_list)
            _m = mask_b
            _bm = is_bitmask
            _dt = compute_dtype
            _h = x_handle
            region.register(
                x_drop_b,
                lambda h=_h, m=_m, ps=drop_ps_t, bm=_bm, dt=_dt: _replay_masked_dropout_group(
                    h.materialize(), m, ps, is_bitmask=bm, compute_dtype=dt
                ),
                deps=(x_handle,),
            )

    saved_a: torch.Tensor | None
    if len(grp) == 1:
        j = grp[0]
        h_list[j] = torch.mm(x_drop_b[0], a_cs[j].t())
        saved_a = None
    elif equal_rank:
        a_b = torch.stack([a_cs[j] for j in grp], dim=0)
        h_b = torch.bmm(x_drop_b, a_b.transpose(1, 2))
        for k, j in enumerate(grp):
            h_list[j] = h_b[k]
            bundled_in_a_group[j] = True
        saved_a = a_b if needs_x else None
    else:
        for k, j in enumerate(grp):
            h_list[j] = torch.mm(x_drop_b[k], a_cs[j].t())
        saved_a = None

    return _PackedDropGroupResult(
        saved_x_drop=x_drop_b if grp_needs_a else None,
        saved_mask=mask_b if (mask_b is not None and needs_x) else None,
        saved_a=saved_a,
        is_bitmask=is_bitmask,
        zero_mode=False,
        tc_mode=False,
        tc_salt=0,
        sc_mode=False,
        sc_seeds=(),
        use_fused_dx=use_fused_dx and is_bitmask and equal_rank,
        zero_drop_needs_a=False,
    )


def _run_packed_drop_group(
    x_2d: torch.Tensor,
    a_cs: list[torch.Tensor],
    grp: tuple[int, ...],
    lora_meta: tuple[tuple[int, int, float, float, bool], ...],
    ranks: tuple[int, ...],
    *,
    compute_dtype: torch.dtype,
    needs_x: bool,
    needs_a: list[bool],
    region: Any,
    x_handle: Any,
    h_list: list[torch.Tensor],
    bundled_in_a_group: list[bool],
) -> _PackedDropGroupResult:
    grp_needs_a = any(needs_a[j] for j in grp)
    drop_ps_list = [lora_meta[j][3] for j in grp]
    equal_rank = len({ranks[j] for j in grp}) == 1
    if (
        equal_rank
        and _can_use_tc_regmask_lora(x_2d, drop_ps_list, ranks[grp[0]], len(grp))
        and _select_tc_regmask_lora(x_2d.device, x_2d.dtype, ranks[grp[0]], len(grp))
    ):
        return _run_packed_drop_group_tc(
            x_2d,
            a_cs,
            grp,
            drop_ps_list,
            needs_x=needs_x,
            grp_needs_a=grp_needs_a,
            region=region,
            h_list=h_list,
            bundled_in_a_group=bundled_in_a_group,
        )

    if equal_rank and _can_use_sparse_complement_lora(x_2d, drop_ps_list, ranks[grp[0]], len(grp)):
        return _run_packed_drop_group_sc(
            x_2d,
            a_cs,
            grp,
            drop_ps_list,
            ranks[grp[0]],
            needs_x=needs_x,
            grp_needs_a=grp_needs_a,
            region=region,
            h_list=h_list,
            bundled_in_a_group=bundled_in_a_group,
        )

    use_zero_drop = False
    use_fused_dx = False
    if equal_rank and _can_use_fused_zero_drop_lora(x_2d, drop_ps_list, ranks[grp[0]], len(grp)):
        use_zero_drop, use_fused_dx = _select_lora_dropout_strategy(x_2d, ranks[grp[0]], len(grp))

    if use_zero_drop:
        return _run_packed_drop_group_zero(
            x_2d,
            a_cs,
            grp,
            drop_ps_list,
            needs_x=needs_x,
            grp_needs_a=grp_needs_a,
            use_fused_dx=use_fused_dx,
            region=region,
            h_list=h_list,
            bundled_in_a_group=bundled_in_a_group,
        )

    return _run_packed_drop_group_standard(
        x_2d,
        a_cs,
        grp,
        drop_ps_list,
        equal_rank=equal_rank,
        compute_dtype=compute_dtype,
        needs_x=needs_x,
        grp_needs_a=grp_needs_a,
        use_fused_dx=use_fused_dx,
        region=region,
        x_handle=x_handle,
        h_list=h_list,
        bundled_in_a_group=bundled_in_a_group,
    )


class _FusedPackedLinearGroup(torch.autograd.Function):
    """Single-base-GEMM packed forward and backward for 2+ sibling projections sharing an input ``x`` (e.g.
    ``gate_proj + up_proj`` or ``q_proj + k_proj + v_proj + gate_proj``), supporting arbitrary subsets of LoRA and
    plain frozen linear members with batched cuBLAS WGMMA LoRA GEMMs and 1-bit pure-bandwidth dropout/masking."""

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
        fp8_plan: tuple[FrozenFp8Weight, bool, bool] | None,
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
        ctx.drop_groups = ()
        ctx.drop_is_bitmask = ()
        ctx.drop_zero_mode = ()
        ctx.drop_tc_mode = ()
        ctx.drop_tc_salts = ()
        ctx.drop_sc_mode = ()
        ctx.drop_sc_seeds = ()
        ctx.drop_use_fused_dx = ()
        ctx.fp8_fast_accum = True

        if n_rows == 0:
            empty_out = torch.empty((*orig_shape[:-1], total_out), device=device, dtype=compute_dtype)
            ctx.save_for_backward(packed_w, *lora_weights)
            return _slice_packed_output(empty_out, out_widths, return_packed)

        needs_x = ctx.needs_input_grad[0]
        needs_a = [ctx.needs_input_grad[8 + 2 * j] for j in range(n_lora)]
        needs_b = [ctx.needs_input_grad[8 + 2 * j + 1] for j in range(n_lora)]

        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
            out_2d, fp8_w_col, fp8_scale_col, fp8_fast_accum = _run_packed_base_projection(
                x_2d, packed_w_c, packed_b, compute_dtype, fp8_plan
            )
            ctx.fp8_fast_accum = fp8_fast_accum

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
            drop_idx = [j for j in range(n_lora) if do_drops[j]]
            nodrop_idx = [j for j in range(n_lora) if not do_drops[j]]
            drop_groups = tuple(tuple(grp) for grp in _chunk_indices(drop_idx, _MAX_DROPOUT_BRANCHES))

            h_list: list[torch.Tensor] = [None] * n_lora  # type: ignore[list-item]
            bundled_in_a_group = [False] * n_lora
            group_results: list[_PackedDropGroupResult] = []
            ranks = tuple(a.shape[0] for a in a_cs)

            if n_lora > 0:
                _run_packed_nodrop_lora_a(x_2d, a_cs, nodrop_idx, ranks, h_list)

                # Dropout branches read x_2d once per group (1..4 branches): zero-HBM-drop fused Philox-LoRA-A when
                # faster on silicon, else pure-bandwidth 1-bit dropout + batched cuBLAS bmm.
                region = active_tape_sac_region() if any(needs_a) else None
                if (
                    region is not None
                    and region.dry_run
                    and any(needs_a[j] for j in nodrop_idx)
                    and region.is_registered(x_2d)
                ):
                    region.record_dry_run_saved(x_2d)
                x_handle = region.capture(x_2d) if (region is not None and drop_groups) else None
                for grp in drop_groups:
                    group_results.append(
                        _run_packed_drop_group(
                            x_2d,
                            a_cs,
                            grp,
                            lora_meta,
                            ranks,
                            compute_dtype=compute_dtype,
                            needs_x=needs_x,
                            needs_a=needs_a,
                            region=region,
                            x_handle=x_handle,
                            h_list=h_list,
                            bundled_in_a_group=bundled_in_a_group,
                        )
                    )

                # Fold each branch's LoRA-B update directly into its strided output slice (zero copy).
                for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                    out_slice = out_2d[:, out_off : out_off + out_w]
                    torch.addmm(out_slice, h_list[j], b_cs[j].t(), beta=1.0, alpha=scaling, out=out_slice)

        ctx.drop_groups = drop_groups
        ctx.drop_is_bitmask = tuple(res.is_bitmask for res in group_results)
        ctx.drop_zero_mode = tuple(res.zero_mode for res in group_results)
        ctx.drop_tc_mode = tuple(res.tc_mode for res in group_results)
        ctx.drop_tc_salts = tuple(res.tc_salt for res in group_results)
        ctx.drop_sc_mode = tuple(res.sc_mode for res in group_results)
        ctx.drop_sc_seeds = tuple(res.sc_seeds for res in group_results)
        ctx.drop_use_fused_dx = tuple(res.use_fused_dx for res in group_results)
        ctx.nodrop_idx = tuple(nodrop_idx)
        ctx.ranks = ranks
        any_zero_drop_needs_a = any(res.zero_drop_needs_a for res in group_results)
        save_shared_x = x_2d if (any_zero_drop_needs_a or any(needs_a[j] for j in nodrop_idx)) else None
        saved_h = [h_list[j] if needs_b[j] else None for j in range(n_lora)]
        saved_x_drop_groups = [res.saved_x_drop for res in group_results]
        saved_mask_groups = [res.saved_mask for res in group_results]
        saved_a_groups = [res.saved_a for res in group_results]
        cast_lora_weights: list[torch.Tensor | None] = []
        for j in range(n_lora):
            # Equal-rank dropout groups already save stacked ``a_b`` in ``saved_a_groups`` (zero duplicate VRAM).
            cast_lora_weights.append(None if bundled_in_a_group[j] else (a_cs[j] if needs_x else None))
            cast_lora_weights.append(b_cs[j] if (needs_a[j] or needs_x) else None)

        ctx.save_for_backward(
            packed_w_c,
            save_shared_x,
            fp8_w_col,
            fp8_scale_col,
            *cast_lora_weights,
            *saved_h,
            *saved_x_drop_groups,
            *saved_mask_groups,
            *saved_a_groups,
        )

        out_nd = out_2d.view(*orig_shape[:-1], total_out)
        return _slice_packed_output(out_nd, out_widths, return_packed)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor | None):
        n_lora = len(ctx.lora_meta)
        needs_x = ctx.needs_input_grad[0]
        needs_a = [ctx.needs_input_grad[8 + 2 * j] for j in range(n_lora)]
        needs_b = [ctx.needs_input_grad[8 + 2 * j + 1] for j in range(n_lora)]

        if ctx.empty:
            packed_w = ctx.saved_tensors[0]
            lora_weights = ctx.saved_tensors[1 : 1 + 2 * n_lora]
            d_x = torch.zeros(ctx.orig_shape, device=packed_w.device, dtype=ctx.x_dtype) if needs_x else None
            lora_grads: list[torch.Tensor | None] = []
            for j in range(n_lora):
                lora_grads.append(torch.zeros_like(lora_weights[2 * j]) if needs_a[j] else None)
                lora_grads.append(torch.zeros_like(lora_weights[2 * j + 1]) if needs_b[j] else None)
            return d_x, None, None, None, None, None, None, None, *lora_grads

        if all(g is None for g in grad_outs):
            return None, None, None, None, None, None, None, None, *((None,) * (2 * n_lora))

        saved = ctx.saved_tensors
        packed_w_c = saved[0]
        shared_x = saved[1]
        fp8_w_col = saved[2]
        fp8_scale_col = saved[3]
        pos = 4
        cast_lora_weights = saved[pos : pos + 2 * n_lora]
        pos += 2 * n_lora
        h_list = saved[pos : pos + n_lora]
        pos += n_lora
        n_drop_groups = len(ctx.drop_groups)
        x_drop_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        mask_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        a_groups = saved[pos : pos + n_drop_groups]

        a_cs = [cast_lora_weights[2 * j] for j in range(n_lora)]
        b_cs = [cast_lora_weights[2 * j + 1] for j in range(n_lora)]
        ranks = ctx.ranks

        compute_dtype = ctx.compute_dtype
        out_widths = ctx.out_widths
        lora_meta = ctx.lora_meta
        total_out = packed_w_c.shape[0]
        in_features = packed_w_c.shape[1]
        n_rows = math.prod(ctx.orig_shape[:-1])
        device = packed_w_c.device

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

            # Pre-allocate contiguous buffers for equal-rank dropout groups so torch.mm(..., out=...) writes directly
            # with zero stack/cat copies (2D [M, B*R] for SC-LoRA, 3D [B, M, R] for batched bmm).
            dh_groups: list[torch.Tensor | None] = [None] * n_drop_groups
            dh_targets: list[torch.Tensor | None] = [None] * n_lora
            for g_idx, grp in enumerate(ctx.drop_groups):
                if len(grp) >= 2 and len({ranks[j] for j in grp}) == 1 and (needs_x or all(needs_a[j] for j in grp)):
                    rj = ranks[grp[0]]
                    if ctx.drop_sc_mode[g_idx]:
                        dh_cat = torch.empty((n_rows, len(grp) * rj), device=device, dtype=compute_dtype)
                        dh_groups[g_idx] = dh_cat
                        for k, j in enumerate(grp):
                            dh_targets[j] = dh_cat[:, k * rj : (k + 1) * rj]
                    else:
                        dh_b = torch.empty((len(grp), n_rows, rj), device=device, dtype=compute_dtype)
                        dh_groups[g_idx] = dh_b
                        for k, j in enumerate(grp):
                            dh_targets[j] = dh_b[k]

            d_b_list: list[torch.Tensor | None] = [None] * n_lora
            d_h_list: list[torch.Tensor | None] = [None] * n_lora
            for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                dy_j = d_out_2d[:, out_off : out_off + out_w]
                if needs_b[j]:
                    d_b_list[j] = _mm_lora_grad(dy_j.t(), h_list[j], scaling, ctx.b_dtypes[j], compute_dtype)
                if needs_a[j] or needs_x:
                    dst = dh_targets[j]
                    if dst is not None:
                        torch.mm(dy_j, b_cs[j], out=dst)
                        d_h_list[j] = dst
                    else:
                        d_h_list[j] = torch.mm(dy_j, b_cs[j])

            # Compute dW_A on Hopper cuBLAS WGMMA: packed GEMM for non-dropout branches, batched baddbmm for dropout.
            d_a_list: list[torch.Tensor | None] = [None] * n_lora
            if any(needs_a):
                shared_idx = [j for j in ctx.nodrop_idx if needs_a[j]]
                if len(shared_idx) >= 2 and len({ctx.a_dtypes[j] for j in shared_idx}) == 1:
                    target_dt = ctx.a_dtypes[shared_idx[0]]
                    dh_cat = torch.cat(
                        [d_h_list[j] * lora_meta[j][2] if lora_meta[j][2] != 1.0 else d_h_list[j] for j in shared_idx],
                        dim=1,
                    )
                    da_cat = _mm_lora_grad(dh_cat.t(), shared_x, 1.0, target_dt, compute_dtype)
                    r_off = 0
                    for j in shared_idx:
                        rj = ranks[j]
                        d_a_list[j] = da_cat[r_off : r_off + rj].contiguous()
                        r_off += rj
                else:
                    for j in shared_idx:
                        d_a_list[j] = _mm_lora_grad(
                            d_h_list[j].t(), shared_x, lora_meta[j][2], ctx.a_dtypes[j], compute_dtype
                        )

                for g_idx, grp in enumerate(ctx.drop_groups):
                    active_positions = [k for k, j in enumerate(grp) if needs_a[j]]
                    if not active_positions:
                        continue
                    dh_b = dh_groups[g_idx]
                    if ctx.drop_tc_mode[g_idx]:
                        tc_gpu_seed = mask_groups[g_idx]
                        tc_salt = ctx.drop_tc_salts[g_idx]
                        drop_ps_g = [lora_meta[j][3] for j in grp]
                        assert shared_x is not None
                        if len(grp) == 1:
                            j = grp[0]
                            eff = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                            d_a_list[j] = _triton_tc_regmask_lora_da_bwd(
                                shared_x,
                                d_h_list[j].unsqueeze(0),
                                drop_ps_g,
                                [eff],
                                ctx.a_dtypes[j],
                                seed_salt=tc_salt,
                                gpu_seed=tc_gpu_seed,
                            )[0]
                        else:
                            if dh_b is not None:
                                dh_arg = dh_b
                            else:
                                dh_arg = torch.zeros(
                                    (len(grp), n_rows, ranks[grp[0]]), device=device, dtype=compute_dtype
                                )
                                for k in active_positions:
                                    dh_arg[k].copy_(d_h_list[grp[k]])
                            effs = [(lora_meta[j][2] / (1.0 - lora_meta[j][3])) if needs_a[j] else 0.0 for j in grp]
                            same_dt = len({ctx.a_dtypes[grp[k]] for k in active_positions}) == 1
                            out_dt = ctx.a_dtypes[grp[active_positions[0]]] if same_dt else torch.float32
                            da_b = _triton_tc_regmask_lora_da_bwd(
                                shared_x,
                                dh_arg,
                                drop_ps_g,
                                effs,
                                out_dt,
                                seed_salt=tc_salt,
                                gpu_seed=tc_gpu_seed,
                            )
                            for k in active_positions:
                                j = grp[k]
                                g_da = da_b[k]
                                d_a_list[j] = g_da if g_da.dtype == ctx.a_dtypes[j] else g_da.to(ctx.a_dtypes[j])
                        continue

                    if ctx.drop_sc_mode[g_idx]:
                        sc_gpu_seed = mask_groups[g_idx]
                        sc_seeds = list(ctx.drop_sc_seeds[g_idx])
                        assert shared_x is not None
                        if len(grp) == 1:
                            j = grp[0]
                            eff = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                            d_a_list[j] = _triton_sc_lora_da_bwd(
                                shared_x,
                                d_h_list[j],
                                [lora_meta[j][3]],
                                [eff],
                                sc_seeds,
                                sc_gpu_seed,
                                rank=ranks[j],
                                target_dtypes=[ctx.a_dtypes[j]],
                            )[0]
                        elif dh_b is not None and (needs_x or len(active_positions) == len(grp)):
                            drop_ps_g = [lora_meta[j][3] for j in grp]
                            effs = [lora_meta[j][2] / (1.0 - lora_meta[j][3]) for j in grp]
                            dts = [ctx.a_dtypes[j] for j in grp]
                            da_res = _triton_sc_lora_da_bwd(
                                shared_x,
                                dh_b,
                                drop_ps_g,
                                effs,
                                sc_seeds,
                                sc_gpu_seed,
                                rank=ranks[grp[0]],
                                target_dtypes=dts,
                                active_positions=active_positions,
                            )
                            for k in active_positions:
                                d_a_list[grp[k]] = da_res[k]
                        else:
                            for k in active_positions:
                                j = grp[k]
                                eff = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                                d_a_list[j] = _triton_sc_lora_da_bwd(
                                    shared_x,
                                    d_h_list[j],
                                    [lora_meta[j][3]],
                                    [eff],
                                    [sc_seeds[k]],
                                    sc_gpu_seed,
                                    rank=ranks[j],
                                    target_dtypes=[ctx.a_dtypes[j]],
                                )[0]
                        continue

                    if ctx.drop_zero_mode[g_idx]:
                        mask_b = mask_groups[g_idx]
                        assert shared_x is not None and mask_b is not None
                        if len(grp) == 1:
                            j = grp[0]
                            eff = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                            d_a_list[j] = _triton_fused_1bit_lora_da_bwd(
                                shared_x, d_h_list[j].unsqueeze(0), mask_b, [eff], ctx.a_dtypes[j]
                            )[0]
                        elif dh_b is not None and len(active_positions) == len(grp):
                            effs = [lora_meta[j][2] / (1.0 - lora_meta[j][3]) for j in grp]
                            same_dt = len({ctx.a_dtypes[j] for j in grp}) == 1
                            out_dt = ctx.a_dtypes[grp[0]] if same_dt else torch.float32
                            da_b = _triton_fused_1bit_lora_da_bwd(shared_x, dh_b, mask_b, effs, out_dt)
                            for k, j in enumerate(grp):
                                g_da = da_b[k]
                                d_a_list[j] = g_da if g_da.dtype == ctx.a_dtypes[j] else g_da.to(ctx.a_dtypes[j])
                        else:
                            for k in active_positions:
                                j = grp[k]
                                eff = lora_meta[j][2] / (1.0 - lora_meta[j][3])
                                d_a_list[j] = _triton_fused_1bit_lora_da_bwd(
                                    shared_x,
                                    d_h_list[j].unsqueeze(0),
                                    mask_b[k : k + 1],
                                    [eff],
                                    ctx.a_dtypes[j],
                                )[0]
                        continue

                    x_drop_b = x_drop_groups[g_idx]
                    if x_drop_b is None:
                        continue
                    if (
                        dh_b is not None
                        and len(active_positions) == len(grp)
                        and len({ctx.a_dtypes[j] for j in grp}) == 1
                        and len({lora_meta[j][2] for j in grp}) == 1
                    ):
                        da_b = _bmm_lora_grad(
                            dh_b.transpose(1, 2),
                            x_drop_b,
                            lora_meta[grp[0]][2],
                            ctx.a_dtypes[grp[0]],
                            compute_dtype,
                        )
                        for k, j in enumerate(grp):
                            d_a_list[j] = da_b[k]
                    else:
                        for k in active_positions:
                            j = grp[k]
                            d_a_list[j] = _mm_lora_grad(
                                d_h_list[j].t(), x_drop_b[k], lora_meta[j][2], ctx.a_dtypes[j], compute_dtype
                            )

            # One fat bz base backward GEMM + fused or batched LoRA dX masked-scale-add.
            d_x: torch.Tensor | None = None
            if needs_x:
                if fp8_w_col is not None and fp8_scale_col is not None:
                    d_x_2d = sm90_fp8_frozen_base_mm(
                        d_out_2d,
                        fp8_w_col,
                        fp8_scale_col,
                        out_dtype=compute_dtype,
                        use_fast_accum=ctx.fp8_fast_accum,
                    )
                else:
                    d_x_2d = torch.mm(d_out_2d, packed_w_c)
                if n_lora > 0:
                    nodrop_idx = ctx.nodrop_idx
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

                    for g_idx, grp in enumerate(ctx.drop_groups):
                        mask_b = mask_groups[g_idx]
                        dh_b = dh_groups[g_idx]
                        a_b = a_groups[g_idx]
                        eff_scales = [lora_meta[j][2] / (1.0 - lora_meta[j][3]) for j in grp]
                        if ctx.drop_tc_mode[g_idx]:
                            dh_arg = d_h_list[grp[0]].unsqueeze(0) if len(grp) == 1 else dh_b
                            a_arg = a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else a_b
                            assert dh_arg is not None and a_arg is not None
                            _triton_tc_regmask_lora_dx_bwd(
                                d_x_2d,
                                dh_arg,
                                a_arg,
                                [lora_meta[j][3] for j in grp],
                                eff_scales,
                                seed_salt=ctx.drop_tc_salts[g_idx],
                                gpu_seed=mask_b,
                            )
                            continue
                        if ctx.drop_sc_mode[g_idx]:
                            assert a_b is not None
                            dh_cat = d_h_list[grp[0]] if len(grp) == 1 else dh_b
                            assert dh_cat is not None
                            _triton_sc_lora_dx_bwd(
                                d_x_2d,
                                dh_cat,
                                a_b,
                                [lora_meta[j][3] for j in grp],
                                eff_scales,
                                list(ctx.drop_sc_seeds[g_idx]),
                                mask_b,
                                rank=ranks[grp[0]],
                            )
                            continue
                        assert mask_b is not None
                        if ctx.drop_use_fused_dx[g_idx] and _can_use_fused_dx_1bit(
                            d_x_2d, ranks[grp[0]], len(grp), ctx.drop_is_bitmask[g_idx]
                        ):
                            dh_arg = d_h_list[grp[0]].unsqueeze(0) if len(grp) == 1 else dh_b
                            a_arg = a_cs[grp[0]].unsqueeze(0) if len(grp) == 1 else a_b
                            if dh_arg is not None and a_arg is not None:
                                _triton_fused_1bit_lora_dx_add_group(d_x_2d, dh_arg, a_arg, mask_b, eff_scales)
                                continue
                        if len(grp) == 1:
                            j = grp[0]
                            dx_lora_b = torch.mm(d_h_list[j], a_cs[j]).unsqueeze(0)
                        elif dh_b is not None and a_b is not None:
                            dx_lora_b = torch.bmm(dh_b, a_b)
                        else:
                            dx_lora_b = torch.empty(
                                (len(grp), n_rows, in_features), device=device, dtype=compute_dtype
                            )
                            for k, j in enumerate(grp):
                                torch.mm(d_h_list[j], a_cs[j], out=dx_lora_b[k])
                        _apply_dx_lora_masked_add(
                            d_x_2d, dx_lora_b, mask_b, eff_scales, is_bitmask=ctx.drop_is_bitmask[g_idx]
                        )
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

        lora_grads: list[torch.Tensor | None] = []
        for j in range(n_lora):
            lora_grads.append(d_a_list[j])
            lora_grads.append(d_b_list[j])
        return d_x, None, None, None, None, None, None, None, *lora_grads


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
    if compute_dtype == torch.bfloat16 and blockwise_fp8_lora_ready(x.device):
        blockwise = try_blockwise_fp8_lora(
            module,
            "_halo_lora",
            x,
            (base_layer,),
            ((0, lora_b.out_features, scaling, dropout_p, drop_training),),
            (lora_a.weight, lora_b.weight),
        )
        if blockwise is not None:
            assert isinstance(blockwise, torch.Tensor)
            return blockwise
    fp8_plan = (
        resolve_sm90_fp8_frozen_weight(
            module,
            base_layer.weight,
            x,
            layer_idx=getattr(module, "_halo_layer_idx", None),
            num_layers=getattr(module, "_halo_num_layers", None),
        )
        if base_layer.bias is None and compute_dtype == torch.bfloat16
        else None
    )
    if not torch.is_grad_enabled():
        return _fused_lora_linear_no_grad(
            x,
            base_layer.weight,
            base_layer.bias,
            lora_a.weight,
            lora_b.weight,
            scaling,
            dropout_p,
            drop_training,
            compute_dtype,
            fp8_plan,
        )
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
        fp8_plan,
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
    if compute_dtype == torch.bfloat16 and blockwise_fp8_lora_ready(x.device):
        blockwise = try_blockwise_fp8_lora(
            owner, cache_key, x, base_layers, lora_meta, lora_weights, return_packed=return_packed
        )
        if blockwise is not None:
            if getattr(owner, cache_key, None) is not None:
                setattr(owner, cache_key, None)
            return blockwise
    cache = _pack_or_get_base_cache(owner, cache_key, base_layers, in_features)
    if cache is None:
        return None
    fp8_plan = (
        resolve_sm90_fp8_frozen_weight(
            owner,
            cache.packed_w,
            x,
            layer_idx=getattr(owner, "_halo_layer_idx", None),
            num_layers=getattr(owner, "_halo_num_layers", None),
        )
        if cache.packed_b is None and compute_dtype == torch.bfloat16
        else None
    )
    lora_meta_tuple = tuple(lora_meta)
    if not torch.is_grad_enabled():
        return _fused_packed_lora_no_grad(
            x,
            cache.packed_w,
            cache.packed_b,
            cache.out_widths,
            lora_meta_tuple,
            compute_dtype,
            return_packed,
            tuple(lora_weights),
            fp8_plan,
        )
    return _FusedPackedLinearGroup.apply(
        x,
        cache.packed_w,
        cache.packed_b,
        cache.out_widths,
        lora_meta_tuple,
        compute_dtype,
        return_packed,
        fp8_plan,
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
    """Run 2+ sibling projections sharing input ``x`` through a single packed base GEMM and batched cuBLAS + 1-bit
    dropout LoRA kernels when eligible, transparently falling back to per-module ``fused_lora_linear`` otherwise."""
    packed_out = try_fused_packed_lora_linear(owner, cache_key, modules, x, return_packed=return_packed)
    if packed_out is not None:
        return packed_out
    outs = tuple(fused_lora_linear(m, x) for m in modules)
    return torch.cat(outs, dim=-1) if return_packed else outs


def warm_fused_lora_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    ranks: tuple[int, ...] = (16, 32, 64),
    branch_counts: tuple[int, ...] = (1, 2, 3, 4),
) -> None:
    """Compile the 1-bit dropout, TC-RegMask fused LoRA, and GPU-seed Triton kernels at load time and run the
    head-to-head parity + CUDA-event timing safety gate so step 1 and CUDA Graph capture compile nothing."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES:
        return
    # Aligned (numel % 8 == 0) tiny tensor compiles the hot 128-bit vectorized binaries in milliseconds.
    x_aligned = torch.empty((32, 64), device=device, dtype=dtype)
    dx_aligned = torch.empty((32, 64), device=device, dtype=dtype)
    gpu_seed = torch.ones((), device=device, dtype=torch.int64)
    warm_zero_drop = _lora_zero_drop_env_mode() not in ("0", "false", "off", "no")
    warm_tc_regmask = tc_regmask_lora_enabled() and not sparse_complement_lora_enabled() and not warm_zero_drop
    sorted_ranks = sorted(set(ranks))
    for n_b in sorted(set(branch_counts)):
        if not 1 <= n_b <= _MAX_DROPOUT_BRANCHES:
            continue
        ps = [0.05] * n_b
        eff_scales = [2.0 / 0.95] * n_b
        _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=False)
        x_drop_b, bitmask_b = _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=True)
        _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=True, gpu_seed=gpu_seed)
        assert bitmask_b is not None
        _triton_apply_bitmask_scale(x_aligned, bitmask_b, tuple(ps))
        _triton_multi_branch_masked_scale_add_1bit(dx_aligned, x_drop_b, bitmask_b, eff_scales)
        if warm_tc_regmask and dtype in _TENSOR_CORE_DTYPES:
            for r in sorted_ranks:
                if not 1 <= r <= _TC_REGMASK_MAX_RANK:
                    continue
                a_b = torch.empty((n_b, r, 64), device=device, dtype=dtype)
                dh_b = torch.empty((n_b, 32, r), device=device, dtype=dtype)
                _, tc_salt, _ = _triton_tc_regmask_lora_fwd(x_aligned, a_b, ps)
                _triton_tc_regmask_lora_fwd(x_aligned, a_b, ps, gpu_seed=gpu_seed)
                _triton_tc_regmask_lora_da_bwd(x_aligned, dh_b, ps, eff_scales, dtype, seed_salt=tc_salt)
                _triton_tc_regmask_lora_da_bwd(
                    x_aligned, dh_b, ps, eff_scales, dtype, seed_salt=tc_salt, gpu_seed=gpu_seed
                )
                _triton_tc_regmask_lora_dx_bwd(dx_aligned, dh_b, a_b, ps, eff_scales, seed_salt=tc_salt)
                _triton_tc_regmask_lora_dx_bwd(
                    dx_aligned, dh_b, a_b, ps, eff_scales, seed_salt=tc_salt, gpu_seed=gpu_seed
                )
        if sparse_complement_lora_enabled():
            for r in sorted_ranks:
                if not 1 <= r <= _SC_MAX_RANK:
                    continue
                a_t_cat = torch.empty((64, n_b * r), device=device, dtype=dtype)
                dh_cat = torch.empty((32, n_b * r), device=device, dtype=dtype)
                _, sc_seeds, _ = _triton_sc_lora_fwd(x_aligned, a_t_cat, ps, rank=r)
                _triton_sc_lora_fwd(x_aligned, a_t_cat, ps, rank=r, gpu_seed=gpu_seed)
                _triton_sc_lora_da_bwd(
                    x_aligned, dh_cat, ps, eff_scales, sc_seeds, None, rank=r, target_dtypes=[dtype] * n_b
                )
                _triton_sc_lora_da_bwd(
                    x_aligned, dh_cat, ps, eff_scales, sc_seeds, gpu_seed, rank=r, target_dtypes=[dtype] * n_b
                )
                _triton_sc_lora_dx_bwd(dx_aligned, dh_cat, a_t_cat, ps, eff_scales, sc_seeds, None, rank=r)
                _triton_sc_lora_dx_bwd(dx_aligned, dh_cat, a_t_cat, ps, eff_scales, sc_seeds, gpu_seed, rank=r)
        if warm_zero_drop and dtype in _TENSOR_CORE_DTYPES:
            for r in sorted_ranks:
                if not 1 <= r <= _LORA_FUSED_MAX_RANK:
                    continue
                a_b = torch.empty((n_b, r, 64), device=device, dtype=dtype)
                dh_b = torch.empty((n_b, 32, r), device=device, dtype=dtype)
                _, bm_f = _triton_fused_philox_lora_a_fwd(x_aligned, a_b, ps, need_mask=True)
                _triton_fused_philox_lora_a_fwd(x_aligned, a_b, ps, need_mask=True, gpu_seed=gpu_seed)
                assert bm_f is not None
                _triton_fused_1bit_lora_da_bwd(x_aligned, dh_b, bm_f, eff_scales, dtype)
                _triton_fused_1bit_lora_dx_add_group(dx_aligned, dh_b, a_b, bm_f, eff_scales)

    # Run empirical head-to-head parity + CUDA-event benchmark on representative Muse shape (4096, 6656) so
    # TC-RegMask engages strictly when faster on the active GPU (and pre-warms exact Split-K/Split-M variants).
    if warm_tc_regmask and dtype in _TENSOR_CORE_DTYPES and not torch.cuda.is_current_stream_capturing():
        gate_pairs = {(16, 3)}
        for r in sorted_ranks:
            if 1 <= r <= _TC_REGMASK_MAX_RANK:
                for n_b in sorted(set(branch_counts)):
                    if 1 <= n_b <= _MAX_DROPOUT_BRANCHES:
                        gate_pairs.add((r, n_b))
        for r, n_b in sorted(gate_pairs):
            _select_tc_regmask_lora(device, dtype, r, n_b, probe_rows=4096, probe_k=6656)

    warm_sm90_fp8_lora_kernels(device, dtype)


def _time_cuda_ms(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _bench_lora_dropout_shape_cuda(
    label: str,
    n_rows: int,
    in_features: int,
    rank: int,
    n_b: int,
    *,
    dropout_p: float,
    scaling: float,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    emit_stdout: bool,
) -> dict[str, float]:
    device = torch.device("cuda")
    keep_p = 1.0 - dropout_p
    eff = scaling / keep_p
    torch.manual_seed(0)
    x = torch.randn((n_rows, in_features), device=device, dtype=dtype)
    a_b = torch.randn((n_b, rank, in_features), device=device, dtype=dtype) * 0.02
    dh_b = torch.randn((n_b, n_rows, rank), device=device, dtype=dtype) * 0.02
    dx_base = torch.randn((n_rows, in_features), device=device, dtype=dtype)
    ps = [dropout_p] * n_b
    effs = [eff] * n_b
    a_list = [a_b[k].contiguous() for k in range(n_b)]
    dh_list = [dh_b[k].contiguous() for k in range(n_b)]

    def _run_w2b_torch():
        dx = dx_base.clone()
        for k in range(n_b):
            xd, m = torch._fused_dropout(x, keep_p)
            _ = torch.mm(xd, a_list[k].t())
            da = torch.mm(dh_list[k].t(), xd)
            da.mul_(scaling)
            dxl = torch.mm(dh_list[k], a_list[k])
            dx.add_(torch._masked_scale(dxl, m, eff))
        return dx

    def _run_w2d_default():
        dx = dx_base.clone()
        xd_b, bm_b = _triton_multi_branch_dropout_fwd(x, ps, need_mask=True)
        assert bm_b is not None
        if n_b == 1:
            _ = torch.mm(xd_b[0], a_list[0].t())
            _ = _mm_lora_grad(dh_list[0].t(), xd_b[0], scaling, dtype, dtype)
            dxl_b = torch.mm(dh_list[0], a_list[0]).unsqueeze(0)
        else:
            _ = torch.bmm(xd_b, a_b.transpose(1, 2))
            _ = _bmm_lora_grad(dh_b.transpose(1, 2), xd_b, scaling, dtype, dtype)
            dxl_b = torch.bmm(dh_b, a_b)
        _triton_multi_branch_masked_scale_add_1bit(dx, dxl_b, bm_b, effs)
        return dx

    def _run_w2d_fused_1bit_dx():
        dx = dx_base.clone()
        xd_b, bm_b = _triton_multi_branch_dropout_fwd(x, ps, need_mask=True)
        assert bm_b is not None
        if n_b == 1:
            _ = torch.mm(xd_b[0], a_list[0].t())
            _ = _mm_lora_grad(dh_list[0].t(), xd_b[0], scaling, dtype, dtype)
        else:
            _ = torch.bmm(xd_b, a_b.transpose(1, 2))
            _ = _bmm_lora_grad(dh_b.transpose(1, 2), xd_b, scaling, dtype, dtype)
        _triton_fused_1bit_lora_dx_add_group(dx, dh_b, a_b, bm_b, effs)
        return dx

    def _run_w5_zero_drop_full():
        dx = dx_base.clone()
        _, bm_b = _triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True)
        assert bm_b is not None
        _ = _triton_fused_1bit_lora_da_bwd(x, dh_b, bm_b, effs, dtype)
        _triton_fused_1bit_lora_dx_add_group(dx, dh_b, a_b, bm_b, effs)
        return dx

    def _run_w5_fwd_a():
        return _triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True)

    _, bm_w5_fixed = _triton_fused_philox_lora_a_fwd(x, a_b, ps, need_mask=True)
    assert bm_w5_fixed is not None

    def _run_w5_bwd_da():
        return _triton_fused_1bit_lora_da_bwd(x, dh_b, bm_w5_fixed, effs, dtype)

    dx_w5_buf = dx_base.clone()

    def _run_w5_bwd_dx():
        _triton_fused_1bit_lora_dx_add_group(dx_w5_buf, dh_b, a_b, bm_w5_fixed, effs)
        return dx_w5_buf

    def _run_torch_drop_u8_add():
        dx = dx_base.clone()
        xds, ms = [], []
        for _ in range(n_b):
            xd, m = torch._fused_dropout(x, keep_p)
            xds.append(xd)
            ms.append(m)
        xd_b = xds[0].unsqueeze(0) if n_b == 1 else torch.stack(xds, dim=0)
        m_b = ms[0].unsqueeze(0) if n_b == 1 else torch.stack(ms, dim=0)
        if n_b == 1:
            _ = torch.mm(xd_b[0], a_list[0].t())
            _ = _mm_lora_grad(dh_list[0].t(), xd_b[0], scaling, dtype, dtype)
            dxl_b = torch.mm(dh_list[0], a_list[0]).unsqueeze(0)
        else:
            _ = torch.bmm(xd_b, a_b.transpose(1, 2))
            _ = _bmm_lora_grad(dh_b.transpose(1, 2), xd_b, scaling, dtype, dtype)
            dxl_b = torch.bmm(dh_b, a_b)
        _triton_multi_branch_masked_scale_add_u8(dx, dxl_b, m_b, effs)
        return dx

    xd_fixed, bm_fixed = _triton_multi_branch_dropout_fwd(x, ps, need_mask=True)
    assert bm_fixed is not None
    ps_tuple = tuple(ps)

    def _run_w3_bitmask_replay():
        return _triton_apply_bitmask_scale(x, bm_fixed, ps_tuple)

    def _run_w4_dropout_fwd():
        return _triton_multi_branch_dropout_fwd(x, ps, need_mask=True)

    dx_add_buf = dx_base.clone()

    def _run_w4_masked_add():
        _triton_multi_branch_masked_scale_add_1bit(dx_add_buf, xd_fixed, bm_fixed, effs)
        return dx_add_buf

    row = {
        "w2b_torch_ms": _time_cuda_ms(_run_w2b_torch, warmup=warmup, iters=iters),
        "w2d_default_1bit_bmm_ms": _time_cuda_ms(_run_w2d_default, warmup=warmup, iters=iters),
        "w2d_cand_fused_1bit_dx_ms": _time_cuda_ms(_run_w2d_fused_1bit_dx, warmup=warmup, iters=iters),
        "w5_zero_drop_full_ms": _time_cuda_ms(_run_w5_zero_drop_full, warmup=warmup, iters=iters),
        "w5_fwd_a_ms": _time_cuda_ms(_run_w5_fwd_a, warmup=warmup, iters=iters),
        "w5_bwd_da_ms": _time_cuda_ms(_run_w5_bwd_da, warmup=warmup, iters=iters),
        "w5_bwd_dx_ms": _time_cuda_ms(_run_w5_bwd_dx, warmup=warmup, iters=iters),
        "w2d_cand_torch_drop_u8_add_ms": _time_cuda_ms(_run_torch_drop_u8_add, warmup=warmup, iters=iters),
        "w3_bitmask_replay_ms": _time_cuda_ms(_run_w3_bitmask_replay, warmup=warmup, iters=iters),
        "w4_dropout_fwd_ms": _time_cuda_ms(_run_w4_dropout_fwd, warmup=warmup, iters=iters),
        "w4_masked_add_ms": _time_cuda_ms(_run_w4_masked_add, warmup=warmup, iters=iters),
    }
    summary = (
        f"{label} | w2b_torch={row['w2b_torch_ms']:.3f}ms | "
        f"w4_default={row['w2d_default_1bit_bmm_ms']:.3f}ms | "
        f"w5_dx_only={row['w2d_cand_fused_1bit_dx_ms']:.3f}ms | "
        f"w5_zero_drop={row['w5_zero_drop_full_ms']:.3f}ms "
        f"(fwdA={row['w5_fwd_a_ms']:.3f}, dA={row['w5_bwd_da_ms']:.3f}, dX={row['w5_bwd_dx_ms']:.3f})"
    )
    logger.info(summary)
    if emit_stdout:
        sys.stdout.write(summary + "\n")
        sys.stdout.flush()
    return row


def bench_fused_lora_dropout_cuda(
    shapes: tuple[tuple[str, int, int, int, int], ...] = (
        ("qkv_3b", 4096, 6656, 64, 3),
        ("gate_up_2b", 4096, 6656, 64, 2),
        ("down_1b", 4096, 19968, 64, 1),
    ),
    *,
    dropout_p: float = 0.05,
    scaling: float = 2.0,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 10,
    iters: int = 40,
    emit_stdout: bool = True,
) -> dict[str, dict[str, float]]:
    """Microbenchmark CUDA LoRA dropout+GEMM+dX variants (Wave 2B torch baseline, Wave 2D default 1-bit+bmm, opt-in
    fused 1-bit dX, torch dropout + u8 fused add, and Wave 3 zero-Philox bitmask replay) on live GPU silicon."""
    if not torch.cuda.is_available() or triton is None:
        raise RuntimeError("bench_fused_lora_dropout_cuda requires CUDA and Triton.")

    return {
        label: _bench_lora_dropout_shape_cuda(
            label,
            n_rows,
            in_features,
            rank,
            n_b,
            dropout_p=dropout_p,
            scaling=scaling,
            dtype=dtype,
            warmup=warmup,
            iters=iters,
            emit_stdout=emit_stdout,
        )
        for label, n_rows, in_features, rank, n_b in shapes
    }
