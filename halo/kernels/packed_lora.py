"""Fused LoRA linear operations and packed projections that share an input."""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import bmm_fp32, mm_fp32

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

# Pure-bandwidth 1D dropout & masked_scale_add geometry: 512 lanes per CTA (8 warps, 8 contiguous elements per lane,
# 128-bit LDG.E.128/STG.E.128 on bf16/fp16, 1 Philox4x32-7 call per 8 elements via 16-bit uniforms, 1 uint8 bitmask).
_DROPOUT_BLOCK_LANES = 512
_DROPOUT_NUM_WARPS = 8
_PHILOX_N_ROUNDS = 7
_MAX_DROPOUT_BRANCHES = 4
_MAX_PHILOX_LANES = 0x7FFFFFFF
# Outside [1e-3, 1 - 1e-3], 16-bit uniform quantization (step 2^-16) is coarser than 1% of p; fall back to torch.
_MIN_BITMASK_DROPOUT_P = 1e-3
_MAX_BITMASK_DROPOUT_P = 1.0 - 1e-3

# Fused dX += sum_b (bitmask_b ? eff_scale_b * (dH_b @ A_b) : 0) geometry: BM=32 < 64 guarantees zero WGMMA & 0 spills.
_DX_FUSED_BM = 32
_DX_FUSED_BN = 64
_DX_FUSED_BK = 32
_DX_FUSED_NUM_WARPS = 4
_DX_FUSED_RANK = 64

_SPLIT3_BLOCK_C = 1024
_SPLIT3_ROWS = 4
_SPLIT3_NUM_WARPS = 4

# Sparse-Complement LoRA (SC-LoRA) bounds: exact FP32-accumulated sparse-complement subtraction for small dropout p
# (eliminating x_drop_b, dx_lora_b, and bitmask allocations/traffic while falling back to 1-bit dropout for high p).
_SC_LORA_MIN_P = 1e-4
_SC_LORA_DEFAULT_MAX_P = 0.15
_SC_LORA_MAX_RANK = 128

_graph_seed_tls = threading.local()
_fused_dx_parity: dict[tuple[torch.device, int, int, int], bool] = {}


def sc_lora_enabled() -> bool:
    """Whether Sparse-Complement LoRA (SC-LoRA) is enabled for low-dropout LoRA branches (opt-in via
    ``HALO_SC_LORA=1``; defaults off because vectorized 1-bit dropout achieves higher GPU throughput)."""
    return env_str("HALO_SC_LORA", "0").strip().lower() in ("1", "true", "yes", "on")


def _sc_lora_max_p() -> float:
    raw = env_str("HALO_SC_LORA_MAX_P")
    if raw is not None:
        with contextlib.suppress(ValueError):
            val = float(raw.strip())
            if 0.0 < val < 1.0:
                return val
    return _SC_LORA_DEFAULT_MAX_P


def _can_use_sc_lora(x_2d: torch.Tensor, drop_ps: list[float], rank: int) -> bool:
    if not sc_lora_enabled():
        return False
    if triton is None or not x_2d.is_cuda or x_2d.device.type != "cuda" or x_2d.dtype not in _FUSED_DTYPES:
        return False
    n_rows, in_features = x_2d.shape
    if n_rows <= 0 or in_features <= 0 or not (1 <= len(drop_ps) <= _MAX_DROPOUT_BRANCHES):
        return False
    if not (1 <= rank <= _SC_LORA_MAX_RANK):
        return False
    max_p = _sc_lora_max_p()
    return all(_SC_LORA_MIN_P <= p <= max_p for p in drop_ps)


def _sc_philox2x32_7_py(seed_u32: int, ctr_u32: int) -> tuple[int, int]:
    """Exact Python reference for 7-round Philox2x32 (M=0xD256D193, W=0x9E3779B9) matching Triton SC-LoRA kernels."""
    mask32 = 0xFFFFFFFF
    c0 = ctr_u32 & mask32
    c1 = seed_u32 & mask32
    key = (seed_u32 ^ 0x9E3779B9) & mask32
    for _ in range(7):
        prod = c0 * 0xD256D193
        lo = prod & mask32
        hi = (prod >> 32) & mask32
        c0 = (hi ^ key ^ c1) & mask32
        c1 = lo
        key = (key + 0x9E3779B9) & mask32
    return c0, c1


def _sc_row_seed_u32_py(seed_b: int, row_r: int, gpu_seed_val: int | None = None) -> int:
    if gpu_seed_val is not None:
        eff_seed = ((int(gpu_seed_val) + int(seed_b)) * 2654435761) & 0x7FFFFFFF
    else:
        eff_seed = int(seed_b) & 0x7FFFFFFF
    return ((eff_seed * 1664525) ^ (int(row_r) * 1013904223 + 0x27D4EB2D)) & 0xFFFFFFFF


def sc_lora_dropped_mask_cpu(
    n_rows: int,
    in_features: int,
    seed_b: int,
    dropout_p: float,
    *,
    gpu_seed_val: int | None = None,
) -> torch.Tensor:
    """Build exact boolean dropped mask ``[n_rows, in_features]`` (True = dropped) matching Triton Row-Walk skip PRNG."""
    dropped = torch.zeros((n_rows, in_features), dtype=torch.bool)
    inv_log1mp = 1.0 / math.log(1.0 - dropout_p)
    scale24 = 1.0 / 16777216.0
    for r in range(n_rows):
        row_seed = _sc_row_seed_u32_py(seed_b, r, gpu_seed_val=gpu_seed_val)
        ctr = 0
        k = -1
        while k < in_features:
            c0, c1 = _sc_philox2x32_7_py(row_seed, ctr)
            ctr += 1
            u0 = ((c0 >> 8) + 0.5) * scale24
            d0 = max(int(math.floor(math.log(u0) * inv_log1mp)), 0)
            k += 1 + d0
            if k < in_features:
                dropped[r, k] = True
                u1 = ((c1 >> 8) + 0.5) * scale24
                d1 = max(int(math.floor(math.log(u1) * inv_log1mp)), 0)
                k += 1 + d1
                if k < in_features:
                    dropped[r, k] = True
    return dropped


def sc_lora_forward_complement_reference(
    x_2d: torch.Tensor,
    a_cat: torch.Tensor,
    seeds: list[int],
    drop_ps: list[float],
    rank: int,
    *,
    gpu_seed_val: int | None = None,
) -> torch.Tensor:
    """Exact CPU FP32-accumulated sparse-complement forward ``H_b = q_b * (X A_b^T - (M_bar_b * X) A_b^T)``."""
    n_rows, in_features = x_2d.shape
    n_branches = len(drop_ps)
    h_dense = torch.mm(x_2d.float(), a_cat.float().t()).view(n_rows, n_branches, rank)
    out = torch.empty((n_branches, n_rows, rank), dtype=x_2d.dtype, device=x_2d.device)
    a_b = a_cat.float().view(n_branches, rank, in_features)
    x_f = x_2d.float()
    for b in range(n_branches):
        dropped = sc_lora_dropped_mask_cpu(n_rows, in_features, seeds[b], drop_ps[b], gpu_seed_val=gpu_seed_val).to(
            x_2d.device
        )
        x_dropped = torch.where(dropped, x_f, torch.zeros_like(x_f))
        sub = torch.mm(x_dropped, a_b[b].t())
        q_b = 1.0 / (1.0 - drop_ps[b])
        out[b] = ((h_dense[:, b, :] - sub) * q_b).to(x_2d.dtype)
    return out


@contextlib.contextmanager
def lora_graph_seed_context(seed_tensor: torch.Tensor, base_salt: int = 0):
    """Enable CUDA-Graph-safe GPU-scalar Philox seeding for 1-bit LoRA dropout inside static-graph capture.
    Each invocation advances an internal per-context site salt so every LoRA site and branch receives an independent
    dropout stream that changes every step when ``seed_tensor`` is incremented on GPU."""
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
    salt = state[1]
    salts = [((salt + i * 0x9E3779B + 0x13579BD) & 0x7FFFFFFF) for i in range(n_branches)]
    state[1] = (salt + n_branches * 0x9E3779B + 0x2468ACE) & 0x7FFFFFFF
    return seed_tensor, salts


class _PackedBaseCache:
    """Contiguous packed base weight/bias storage and pointer metadata for sibling frozen projections.
    Returns ``None`` under ``deepcopy`` so copying a model never duplicates or shares packed storage."""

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


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (
        hasattr(tensor, "_local_tensor") or hasattr(tensor, "to_local") or type(tensor).__name__ == "DTensor"
    )


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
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


def _resolve_single_active_adapter(module: nn.Module) -> Any | None:
    if type(module) not in _LORA_LINEAR_TYPES:
        return None
    if _has_hooks_or_forward_override(module):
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
    return adapter


def _lora_tensors_local_and_frozen(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
) -> bool:
    return (
        not base_w.requires_grad
        and (base_b is None or (not base_b.requires_grad and not _is_dtensor(base_b)))
        and not _is_dtensor(x)
        and not _is_dtensor(base_w)
        and not _is_dtensor(a_w)
        and not _is_dtensor(b_w)
    )


def _lora_tensors_shapes_devices_dtypes_valid(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    in_features: int,
    out_features: int,
    rank: int,
) -> bool:
    return (
        x.ndim >= 2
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
    )


def _try_resolve_cached_lora(
    module: nn.Module, adapter: Any, x: torch.Tensor
) -> tuple[bool, tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool, torch.dtype] | None]:
    cache = getattr(module, _FAST_CACHE_ATTR, None)
    if cache is None or cache[0] != adapter:
        return False, None
    _, base_layer, lora_a, lora_b, dropout, is_dropout_mod, scaling, in_features, out_features, rank = cache
    base_w = base_layer.weight
    base_b = base_layer.bias
    a_w = lora_a.weight
    b_w = lora_b.weight
    submodules_valid = (
        getattr(module, "base_layer", None) is base_layer
        and module.lora_A._modules.get(adapter) is lora_a
        and module.lora_B._modules.get(adapter) is lora_b
        and module.lora_dropout._modules.get(adapter) is dropout
        and module.scaling.get(adapter) == scaling
        and not (
            _has_hooks_or_forward_override(base_layer)
            or _has_hooks_or_forward_override(lora_a)
            or _has_hooks_or_forward_override(lora_b)
            or _has_hooks_or_forward_override(dropout)
        )
        and lora_a.bias is None
        and lora_b.bias is None
    )
    if (
        submodules_valid
        and _lora_tensors_local_and_frozen(x, base_w, base_b, a_w, b_w)
        and _lora_tensors_shapes_devices_dtypes_valid(x, base_w, base_b, a_w, b_w, in_features, out_features, rank)
    ):
        if is_dropout_mod:
            dropout_p = float(dropout.p)
            if not 0.0 <= dropout_p < 1.0:
                return True, None
            drop_training = bool(dropout.training)
        else:
            dropout_p = 0.0
            drop_training = False
        compute_dtype = _resolve_compute_dtype(x, base_w)
        if compute_dtype is None:
            return True, None
        return True, (base_layer, lora_a, lora_b, scaling, dropout_p, drop_training, compute_dtype)
    setattr(module, _FAST_CACHE_ATTR, None)
    return False, None


def _extract_lora_submodules(
    module: nn.Module, adapter: Any
) -> tuple[nn.Linear, nn.Linear, nn.Linear, nn.Module, Any] | None:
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
    return base_layer, lora_a, lora_b, dropout, scaling_map[adapter]


def _resolve_lora_dropout_state(dropout: nn.Module) -> tuple[bool, float, bool] | None:
    if type(dropout) is nn.Identity:
        return False, 0.0, False
    if type(dropout) is nn.Dropout:
        dropout_p = float(dropout.p)
        if not 0.0 <= dropout_p < 1.0:
            return None
        return True, dropout_p, bool(dropout.training)
    return None


def _validate_lora_tensors_slow(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
) -> tuple[int, int, int] | None:
    if _is_dtensor(x) or _is_dtensor(base_w) or _is_dtensor(base_b) or _is_dtensor(a_w) or _is_dtensor(b_w):
        return None
    if x.ndim < 2 or x.dtype not in _FUSED_DTYPES:
        return None
    if base_w.ndim != 2 or a_w.ndim != 2 or b_w.ndim != 2:
        return None
    out_features, in_features = base_w.shape
    rank = a_w.shape[0]
    if x.shape[-1] != in_features or a_w.shape[1] != in_features or b_w.shape != (out_features, rank):
        return None
    if (
        base_w.device != x.device
        or a_w.device != x.device
        or b_w.device != x.device
        or (base_b is not None and (base_b.device != x.device or base_b.dtype not in _FUSED_DTYPES))
        or a_w.dtype not in _FUSED_DTYPES
        or b_w.dtype not in _FUSED_DTYPES
        or (not x.is_cuda and x.dtype != base_w.dtype)
    ):
        return None
    return in_features, out_features, rank


def _resolve_fusable_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool, torch.dtype] | None:
    adapter = _resolve_single_active_adapter(module)
    if adapter is None:
        return None

    hit, cached = _try_resolve_cached_lora(module, adapter, x)
    if hit:
        return cached

    extracted = _extract_lora_submodules(module, adapter)
    if extracted is None:
        return None
    base_layer, lora_a, lora_b, dropout, scaling_raw = extracted

    dropout_state = _resolve_lora_dropout_state(dropout)
    if dropout_state is None:
        return None
    is_dropout_mod, dropout_p, drop_training = dropout_state

    dims = _validate_lora_tensors_slow(x, base_layer.weight, base_layer.bias, lora_a.weight, lora_b.weight)
    if dims is None:
        return None
    in_features, out_features, rank = dims

    compute_dtype = _resolve_compute_dtype(x, base_layer.weight)
    if compute_dtype is None:
        return None
    scaling = float(scaling_raw)
    if getattr(module, "base_layer", None) is base_layer:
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
        or _is_dtensor(w)
        or _is_dtensor(x)
        or (b is not None and (b.requires_grad or type(b) is not nn.Parameter or _is_dtensor(b)))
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
    """Draw a 31-bit Philox seed on CPU with zero GPU synchronization. ``torch.utils.checkpoint`` saves and restores
    CPU RNG state alongside CUDA RNG state, so recomputation draws the exact same seed as the first pass."""
    seed = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64, device="cpu").item())
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if dev_idx < len(torch.cuda.default_generators):
            seed = (seed ^ (int(torch.cuda.default_generators[dev_idx].initial_seed()) & 0x7FFFFFFF)) & 0x7FFFFFFF
    return seed


def _prob_to_u16_thresh(dropout_p: float) -> int:
    return max(1, min(65535, int(round(dropout_p * 65536.0))))


def _can_use_triton_bitmask_dropout(x_2d: torch.Tensor, drop_ps: list[float]) -> bool:
    if triton is None or not x_2d.is_cuda or x_2d.device.type != "cuda" or x_2d.dtype not in _FUSED_DTYPES:
        return False
    numel = x_2d.numel()
    if numel <= 0 or (numel + 7) // 8 > _MAX_PHILOX_LANES:
        return False
    return all(_MIN_BITMASK_DROPOUT_P <= p <= _MAX_BITMASK_DROPOUT_P for p in drop_ps)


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
        """Generate 8 uniform 16-bit draws from one ``Philox4x32-7`` call, pack 8 keep bits into one ``uint8`` byte,
        optionally store the 1-bit mask, and write the 8-element dropped activation vector."""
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
        numel_i64 = tl.full([], 1, tl.int64) * numel
        n_lanes_i64 = tl.full([], 1, tl.int64) * n_lanes
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
        elem_mask = lane_mask[:, None] if NUMEL_DIV8 else (elem_offs < numel_i64)
        bit_shifts = tl.arange(0, 8).to(tl.uint8)

        if USE_GPU_SEED:
            base_i64 = tl.load(gpu_seed_ptr).to(tl.int64)
            eff_s0 = (((base_i64 + seed0) * 2654435761) & 0x7FFFFFFF).to(tl.int32)
            eff_s1 = (((base_i64 + seed1) * 2654435761) & 0x7FFFFFFF).to(tl.int32)
            eff_s2 = (((base_i64 + seed2) * 2654435761) & 0x7FFFFFFF).to(tl.int32)
            eff_s3 = (((base_i64 + seed3) * 2654435761) & 0x7FFFFFFF).to(tl.int32)
        else:
            eff_s0 = seed0
            eff_s1 = seed1
            eff_s2 = seed2
            eff_s3 = seed3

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
            eff_s0,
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
                eff_s1,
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
                eff_s2,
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
                eff_s3,
                thresh3,
                inv_keep3,
                SAME_P,
                WRITE_MASK,
            )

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
        numel_i64 = tl.full([], 1, tl.int64) * numel
        n_lanes_i64 = tl.full([], 1, tl.int64) * n_lanes
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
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
        # The separate cuBLAS GEMM rounds before the mask, scale and FP32 adds.
        adapter_dx = acc.to(dh_b_ptr.dtype.element_ty).to(tl.float32)
        return dx_acc + tl.where(keep, adapter_dx * eff_scale, 0.0)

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
    def _fused_lora_dx_masked_add_1bit_kernel(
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
        numel_i64 = tl.full([], 1, tl.int64) * numel
        elem_offs = lane_i64[:, None] * 8 + tl.arange(0, 8)[None, :]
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

    @triton.jit(do_not_specialize=["n_rows"])
    def _split_3way_kernel(
        src_ptr,
        o0_ptr,
        o1_ptr,
        o2_ptr,
        n_rows,
        D0: tl.constexpr,
        D1: tl.constexpr,
        D2: tl.constexpr,
        TOTAL_D: tl.constexpr,
        NB0: tl.constexpr,
        NB1: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Single-pass segmented split of contiguous ``[N, D0 + D1 + D2]`` into three contiguous buffers."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        row0 = pid_r * ROWS

        if pid_c < NB0:
            cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
            col_mask = cols < D0
            cols64 = cols.to(tl.int64)
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                val = tl.load(src_ptr + row * TOTAL_D + cols64, mask=mask, other=0.0)
                tl.store(o0_ptr + row * D0 + cols64, val, mask=mask)
        elif pid_c < NB0 + NB1:
            cols = (pid_c - NB0) * BLOCK_C + tl.arange(0, BLOCK_C)
            col_mask = cols < D1
            cols64 = cols.to(tl.int64)
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                val = tl.load(src_ptr + row * TOTAL_D + D0 + cols64, mask=mask, other=0.0)
                tl.store(o1_ptr + row * D1 + cols64, val, mask=mask)
        else:
            cols = (pid_c - NB0 - NB1) * BLOCK_C + tl.arange(0, BLOCK_C)
            col_mask = cols < D2
            cols64 = cols.to(tl.int64)
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                val = tl.load(src_ptr + row * TOTAL_D + (D0 + D1) + cols64, mask=mask, other=0.0)
                tl.store(o2_ptr + row * D2 + cols64, val, mask=mask)

    @triton.jit
    def _sc_philox2x32_7(seed_u32, ctr_u32):
        """7-round Philox2x32 (M=0xD256D193, W=0x9E3779B9) returning two independent scalar ``uint32`` draws."""
        c0 = ctr_u32
        c1 = seed_u32
        key = seed_u32 ^ tl.full([], 0x9E3779B9, tl.uint32)
        for _ in tl.static_range(7):
            prod = c0.to(tl.uint64) * tl.full([], 0xD256D193, tl.uint64)
            lo = (prod & tl.full([], 0xFFFFFFFF, tl.uint64)).to(tl.uint32)
            hi = (prod >> tl.full([], 32, tl.uint64)).to(tl.uint32)
            c0 = hi ^ key ^ c1
            c1 = lo
            key = key + tl.full([], 0x9E3779B9, tl.uint32)
        return c0, c1

    @triton.jit
    def _sc_row_seed_u32(eff_seed_i64, row_i64):
        mixed = ((eff_seed_i64 * 1664525) ^ (row_i64 * 1013904223 + 0x27D4EB2D)) & 0xFFFFFFFF
        return mixed.to(tl.uint32)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log0",
            "inv_log1",
            "inv_log2",
            "inv_log3",
            "q0",
            "q1",
            "q2",
            "q3",
        ]
    )
    def _sc_lora_fwd_sub_kernel(
        x_ptr,
        a_t_ptr,
        h_dense_f32_ptr,
        h_out_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log0,
        inv_log1,
        inv_log2,
        inv_log3,
        q0,
        q1,
        q2,
        q3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Sparse-Complement LoRA forward subtraction: ``H_out[b, r, :] = q_b * (H_dense[r, b, :] - sum_{k in D} x[r, k] A_t[k, b, :])``."""
        row_i64 = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1)
        if row_i64 >= n_rows:
            return

        if pid_b == 0:
            s_raw = seed0
            inv_log = inv_log0
            q_val = q0
        elif pid_b == 1:
            s_raw = seed1
            inv_log = inv_log1
            q_val = q1
        elif pid_b == 2:
            s_raw = seed2
            inv_log = inv_log2
            q_val = q2
        else:
            s_raw = seed3
            inv_log = inv_log3
            q_val = q3

        if USE_GPU_SEED:
            base_i64 = tl.load(gpu_seed_ptr).to(tl.int64)
            eff_seed_i64 = ((base_i64 + s_raw) * 2654435761) & 0x7FFFFFFF
        else:
            eff_seed_i64 = tl.full([], 1, tl.int64) * s_raw

        row_seed = _sc_row_seed_u32(eff_seed_i64, row_i64)
        o_r = tl.arange(0, BLOCK_R)
        r_mask = o_r < R
        total_r_i64 = tl.full([], N_BRANCHES * R, tl.int64)
        b_off = pid_b.to(tl.int64) * R
        k_i64_total = tl.full([], 1, tl.int64) * in_features
        row_off = row_i64 * k_i64_total

        acc = tl.load(h_dense_f32_ptr + row_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)

        ctr = tl.full([], 0, tl.uint32)
        k = tl.full([], -1, tl.int32)
        while k < in_features:
            c0, c1 = _sc_philox2x32_7(row_seed, ctr)
            ctr = ctr + tl.full([], 1, tl.uint32)
            u0 = ((c0 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
            d0 = tl.maximum(tl.floor(tl.log(u0) * inv_log).to(tl.int32), 0)
            k = k + 1 + d0
            if k < in_features:
                k_i64 = k.to(tl.int64)
                x_rk = tl.load(x_ptr + row_off + k_i64).to(tl.float32)
                a_col = tl.load(a_t_ptr + k_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)
                acc = acc - x_rk * a_col
                u1 = ((c1 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
                d1 = tl.maximum(tl.floor(tl.log(u1) * inv_log).to(tl.int32), 0)
                k = k + 1 + d1
                if k < in_features:
                    k_i64 = k.to(tl.int64)
                    x_rk = tl.load(x_ptr + row_off + k_i64).to(tl.float32)
                    a_col = tl.load(a_t_ptr + k_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)
                    acc = acc - x_rk * a_col

        n_rows_i64 = tl.full([], 1, tl.int64) * n_rows
        out_off = (pid_b.to(tl.int64) * n_rows_i64 + row_i64) * R + o_r
        tl.store(h_out_ptr + out_off, (acc * q_val).to(h_out_ptr.dtype.element_ty), mask=r_mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log0",
            "inv_log1",
            "inv_log2",
            "inv_log3",
        ]
    )
    def _sc_lora_bwd_da_sub_kernel(
        x_ptr,
        dh_cat_ptr,
        da_t_f32_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log0,
        inv_log1,
        inv_log2,
        inv_log3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Sparse-Complement LoRA ``dA`` correction: L2-coalesced FP32 atomic subtraction into ``dA_t [K, B*R]``."""
        row_i64 = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1)
        if row_i64 >= n_rows:
            return

        if pid_b == 0:
            s_raw = seed0
            inv_log = inv_log0
        elif pid_b == 1:
            s_raw = seed1
            inv_log = inv_log1
        elif pid_b == 2:
            s_raw = seed2
            inv_log = inv_log2
        else:
            s_raw = seed3
            inv_log = inv_log3

        if USE_GPU_SEED:
            base_i64 = tl.load(gpu_seed_ptr).to(tl.int64)
            eff_seed_i64 = ((base_i64 + s_raw) * 2654435761) & 0x7FFFFFFF
        else:
            eff_seed_i64 = tl.full([], 1, tl.int64) * s_raw

        row_seed = _sc_row_seed_u32(eff_seed_i64, row_i64)
        o_r = tl.arange(0, BLOCK_R)
        r_mask = o_r < R
        total_r_i64 = tl.full([], N_BRANCHES * R, tl.int64)
        b_off = pid_b.to(tl.int64) * R
        k_i64_total = tl.full([], 1, tl.int64) * in_features
        row_off = row_i64 * k_i64_total

        dh_row = tl.load(dh_cat_ptr + row_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)

        ctr = tl.full([], 0, tl.uint32)
        k = tl.full([], -1, tl.int32)
        while k < in_features:
            c0, c1 = _sc_philox2x32_7(row_seed, ctr)
            ctr = ctr + tl.full([], 1, tl.uint32)
            u0 = ((c0 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
            d0 = tl.maximum(tl.floor(tl.log(u0) * inv_log).to(tl.int32), 0)
            k = k + 1 + d0
            if k < in_features:
                k_i64 = k.to(tl.int64)
                x_rk = tl.load(x_ptr + row_off + k_i64).to(tl.float32)
                tl.atomic_add(da_t_f32_ptr + k_i64 * total_r_i64 + b_off + o_r, -x_rk * dh_row, mask=r_mask)
                u1 = ((c1 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
                d1 = tl.maximum(tl.floor(tl.log(u1) * inv_log).to(tl.int32), 0)
                k = k + 1 + d1
                if k < in_features:
                    k_i64 = k.to(tl.int64)
                    x_rk = tl.load(x_ptr + row_off + k_i64).to(tl.float32)
                    tl.atomic_add(da_t_f32_ptr + k_i64 * total_r_i64 + b_off + o_r, -x_rk * dh_row, mask=r_mask)

    @triton.jit
    def _sc_lora_bwd_dx_one_branch(
        dx_ptr,
        dh_scaled_ptr,
        a_t_ptr,
        row_i64,
        row_off,
        in_features,
        total_r_i64,
        eff_seed_i64,
        inv_log,
        b_idx: tl.constexpr,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        o_r = tl.arange(0, BLOCK_R)
        r_mask = o_r < R
        b_off = b_idx * R
        dh_row = tl.load(dh_scaled_ptr + row_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)
        row_seed = _sc_row_seed_u32(eff_seed_i64, row_i64)
        ctr = tl.full([], 0, tl.uint32)
        k = tl.full([], -1, tl.int32)
        while k < in_features:
            c0, c1 = _sc_philox2x32_7(row_seed, ctr)
            ctr = ctr + tl.full([], 1, tl.uint32)
            u0 = ((c0 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
            d0 = tl.maximum(tl.floor(tl.log(u0) * inv_log).to(tl.int32), 0)
            k = k + 1 + d0
            if k < in_features:
                k_i64 = k.to(tl.int64)
                a_col = tl.load(a_t_ptr + k_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)
                dot_v = tl.sum(dh_row * a_col, axis=0)
                cur = tl.load(dx_ptr + row_off + k_i64).to(tl.float32)
                tl.store(dx_ptr + row_off + k_i64, (cur - dot_v).to(dx_ptr.dtype.element_ty))
                u1 = ((c1 >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
                d1 = tl.maximum(tl.floor(tl.log(u1) * inv_log).to(tl.int32), 0)
                k = k + 1 + d1
                if k < in_features:
                    k_i64 = k.to(tl.int64)
                    a_col = tl.load(a_t_ptr + k_i64 * total_r_i64 + b_off + o_r, mask=r_mask, other=0.0).to(tl.float32)
                    dot_v = tl.sum(dh_row * a_col, axis=0)
                    cur = tl.load(dx_ptr + row_off + k_i64).to(tl.float32)
                    tl.store(dx_ptr + row_off + k_i64, (cur - dot_v).to(dx_ptr.dtype.element_ty))

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "in_features",
            "seed0",
            "seed1",
            "seed2",
            "seed3",
            "inv_log0",
            "inv_log1",
            "inv_log2",
            "inv_log3",
        ]
    )
    def _sc_lora_bwd_dx_sub_kernel(
        dx_ptr,
        dh_scaled_ptr,
        a_t_ptr,
        gpu_seed_ptr,
        n_rows,
        in_features,
        seed0,
        seed1,
        seed2,
        seed3,
        inv_log0,
        inv_log1,
        inv_log2,
        inv_log3,
        N_BRANCHES: tl.constexpr,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Atomic-free deterministic per-row sparse-complement ``dX`` correction across 1..4 LoRA branches."""
        row_i64 = tl.program_id(0).to(tl.int64)
        if row_i64 >= n_rows:
            return
        total_r_i64 = tl.full([], N_BRANCHES * R, tl.int64)
        row_off = row_i64 * (tl.full([], 1, tl.int64) * in_features)

        if USE_GPU_SEED:
            base_i64 = tl.load(gpu_seed_ptr).to(tl.int64)
            es0 = ((base_i64 + seed0) * 2654435761) & 0x7FFFFFFF
            es1 = ((base_i64 + seed1) * 2654435761) & 0x7FFFFFFF
            es2 = ((base_i64 + seed2) * 2654435761) & 0x7FFFFFFF
            es3 = ((base_i64 + seed3) * 2654435761) & 0x7FFFFFFF
        else:
            es0 = tl.full([], 1, tl.int64) * seed0
            es1 = tl.full([], 1, tl.int64) * seed1
            es2 = tl.full([], 1, tl.int64) * seed2
            es3 = tl.full([], 1, tl.int64) * seed3

        _sc_lora_bwd_dx_one_branch(
            dx_ptr, dh_scaled_ptr, a_t_ptr, row_i64, row_off, in_features, total_r_i64, es0, inv_log0, 0, R, BLOCK_R
        )
        if N_BRANCHES >= 2:
            _sc_lora_bwd_dx_one_branch(
                dx_ptr,
                dh_scaled_ptr,
                a_t_ptr,
                row_i64,
                row_off,
                in_features,
                total_r_i64,
                es1,
                inv_log1,
                1,
                R,
                BLOCK_R,
            )
        if N_BRANCHES >= 3:
            _sc_lora_bwd_dx_one_branch(
                dx_ptr,
                dh_scaled_ptr,
                a_t_ptr,
                row_i64,
                row_off,
                in_features,
                total_r_i64,
                es2,
                inv_log2,
                2,
                R,
                BLOCK_R,
            )
        if N_BRANCHES >= 4:
            _sc_lora_bwd_dx_one_branch(
                dx_ptr,
                dh_scaled_ptr,
                a_t_ptr,
                row_i64,
                row_off,
                in_features,
                total_r_i64,
                es3,
                inv_log3,
                3,
                R,
                BLOCK_R,
            )


def _split_3way_contiguous_2d(
    src_2d: torch.Tensor,
    d0: int,
    d1: int,
    d2: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = src_2d.shape[0]
    o0 = torch.empty((n_rows, d0), device=src_2d.device, dtype=src_2d.dtype)
    o1 = torch.empty((n_rows, d1), device=src_2d.device, dtype=src_2d.dtype)
    o2 = torch.empty((n_rows, d2), device=src_2d.device, dtype=src_2d.dtype)
    if n_rows == 0:
        return o0, o1, o2
    if (
        triton is not None
        and src_2d.is_cuda
        and src_2d.device.type == "cuda"
        and src_2d.dtype in _FUSED_DTYPES
        and src_2d.is_contiguous()
    ):
        nb0 = triton.cdiv(d0, _SPLIT3_BLOCK_C)
        nb1 = triton.cdiv(d1, _SPLIT3_BLOCK_C)
        nb2 = triton.cdiv(d2, _SPLIT3_BLOCK_C)
        grid = (triton.cdiv(n_rows, _SPLIT3_ROWS), nb0 + nb1 + nb2)
        _split_3way_kernel[grid](
            src_2d,
            o0,
            o1,
            o2,
            n_rows,
            D0=d0,
            D1=d1,
            D2=d2,
            TOTAL_D=d0 + d1 + d2,
            NB0=nb0,
            NB1=nb1,
            BLOCK_C=_SPLIT3_BLOCK_C,
            ROWS=_SPLIT3_ROWS,
            num_warps=_SPLIT3_NUM_WARPS,
        )
        return o0, o1, o2
    o0.copy_(src_2d[:, :d0])
    o1.copy_(src_2d[:, d0 : d0 + d1])
    o2.copy_(src_2d[:, d0 + d1 :])
    return o0, o1, o2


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
    if seeds is None:
        if gpu_seed is None:
            gpu_seed, graph_salts = _next_graph_seed_and_salts(n_branches, device)
            if graph_salts is not None:
                seeds = graph_salts
            else:
                seeds = [_sample_philox_seed(device) for _ in range(n_branches)]
        else:
            seeds = [((i + 1) * 0x9E3779B) & 0x7FFFFFFF for i in range(n_branches)]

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


def _can_use_fused_lora_dx_1bit(
    d_x_2d: torch.Tensor,
    dh_batched: torch.Tensor,
    a_batched: torch.Tensor,
    is_bitmask: bool,
) -> bool:
    if (
        not is_bitmask
        or triton is None
        or not d_x_2d.is_cuda
        or d_x_2d.dtype != torch.bfloat16
        or dh_batched.dtype != d_x_2d.dtype
        or a_batched.dtype != d_x_2d.dtype
        or not env_flag("HALO_PACKED_LORA_FUSED_DX", True)
    ):
        return False
    n_rows, in_features = d_x_2d.shape
    rank = a_batched.shape[1]
    n_branches = dh_batched.shape[0]
    return (
        n_rows > 0
        and in_features > 0
        and in_features % 8 == 0
        and _fused_dx_parity.get((d_x_2d.device, n_branches, rank, in_features), False)
    )


def _triton_fused_lora_dx_masked_add_1bit(
    d_x_2d: torch.Tensor,
    dh_batched: torch.Tensor,
    a_batched: torch.Tensor,
    bitmask_batched: torch.Tensor,
    eff_scales: list[float],
) -> None:
    """In-place ``d_x_2d += sum_b (bitmask_b ? eff_scale_b * (dH_b @ A_b) : 0)`` without materializing ``dX_lora``."""
    n_branches = len(eff_scales)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = d_x_2d.shape
    if n_rows == 0 or in_features == 0:
        return
    dh_c = dh_batched if dh_batched.is_contiguous() else dh_batched.contiguous()
    a_c = a_batched if a_batched.is_contiguous() else a_batched.contiguous()
    rank = a_c.shape[1]
    r_pad = ((rank + _DX_FUSED_BK - 1) // _DX_FUSED_BK) * _DX_FUSED_BK
    n_lanes = bitmask_batched.shape[1]
    es0 = eff_scales[0]
    es1 = eff_scales[1] if n_branches >= 2 else 0.0
    es2 = eff_scales[2] if n_branches >= 3 else 0.0
    es3 = eff_scales[3] if n_branches >= 4 else 0.0
    grid = (triton.cdiv(n_rows, _DX_FUSED_BM), triton.cdiv(in_features, _DX_FUSED_BN))
    _fused_lora_dx_masked_add_1bit_kernel[grid](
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
        BK=_DX_FUSED_BK,
        num_warps=_DX_FUSED_NUM_WARPS,
        num_stages=2,
    )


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


def _verify_fused_lora_dx_1bit(
    base_dx: torch.Tensor,
    dh: torch.Tensor,
    a: torch.Tensor,
    mask: torch.Tensor,
    scales: list[float],
) -> None:
    """Raise if the fused epilogue differs from the existing rounded GEMM and masked add."""
    expected = base_dx.clone()
    actual = base_dx.clone()
    _triton_multi_branch_masked_scale_add_1bit(expected, torch.bmm(dh, a), mask, scales)
    _triton_fused_lora_dx_masked_add_1bit(actual, dh, a, mask, scales)
    if not torch.equal(actual, expected):
        raise RuntimeError("fused adapter dX differs from cuBLAS followed by the 1-bit masked add")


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
    """Apply dropout across ``1..4`` sibling branches sharing ``x_2d``."""
    if _can_use_triton_bitmask_dropout(x_2d, drop_ps):
        x_drop_b, bitmask_b = _triton_multi_branch_dropout_fwd(x_2d, drop_ps, need_mask=need_mask)
        return x_drop_b, bitmask_b, True

    device = x_2d.device
    x_drops: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for p in drop_ps:
        if device.type == "cuda":
            x_drop, drop_mask = torch._fused_dropout(x_2d, 1.0 - p)
        else:
            x_drop, drop_mask_bool = torch.ops.aten.native_dropout(x_2d, p, True)
            drop_mask = drop_mask_bool.to(torch.uint8)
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
        and d_x_2d.device.type == "cuda"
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


def _chunk_indices(indices: list[int], max_group: int = _MAX_DROPOUT_BRANCHES) -> list[list[int]]:
    return [indices[start : start + max_group] for start in range(0, len(indices), max_group)]


def _mm_bias(x_2d: torch.Tensor, w_c: torch.Tensor, b_c: torch.Tensor | None) -> torch.Tensor:
    if b_c is None:
        return torch.mm(x_2d, w_c.t())
    return torch.addmm(b_c, x_2d, w_c.t())


def _mm_f32_out(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if lhs.dtype == torch.float32:
        return torch.mm(lhs, rhs)
    if lhs.is_cuda:
        return torch.mm(lhs, rhs, out_dtype=torch.float32)
    return mm_fp32(lhs, rhs)


def _sc_lora_num_warps(block_r: int) -> int:
    if block_r <= 32:
        return 1
    if block_r <= 64:
        return 2
    return 4


def _sc_lora_resolve_seeds(
    n_branches: int,
    device: torch.device,
    seeds: list[int] | None,
    gpu_seed: torch.Tensor | None,
) -> tuple[list[int], torch.Tensor | None]:
    if seeds is not None:
        return seeds, gpu_seed
    if gpu_seed is None:
        gpu_seed, graph_salts = _next_graph_seed_and_salts(n_branches, device)
        if graph_salts is not None:
            return graph_salts, gpu_seed
        return [_sample_philox_seed(device) for _ in range(n_branches)], None
    return [((i + 1) * 0x9E3779B) & 0x7FFFFFFF for i in range(n_branches)], gpu_seed


def _sc_lora_group_fwd(
    x_2d: torch.Tensor,
    a_list: list[torch.Tensor],
    drop_ps: list[float],
    *,
    seeds: list[int] | None = None,
    gpu_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor | None]:
    """Run Sparse-Complement LoRA forward for ``1..4`` uniform-rank branches with ZERO ``x_drop`` / bitmask VRAM."""
    n_branches = len(drop_ps)
    assert 1 <= n_branches <= _MAX_DROPOUT_BRANCHES
    n_rows, in_features = x_2d.shape
    rank = a_list[0].shape[0]
    device = x_2d.device
    seeds, gpu_seed = _sc_lora_resolve_seeds(n_branches, device, seeds, gpu_seed)

    a_cat = a_list[0] if n_branches == 1 else torch.cat(a_list, dim=0)
    a_t = a_cat.t().contiguous()
    h_dense_f32 = _mm_f32_out(x_2d, a_cat.t())
    h_out = torch.empty((n_branches, n_rows, rank), device=device, dtype=x_2d.dtype)

    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else h_out
    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    s3 = seeds[3] if n_branches >= 4 else 0
    il0 = 1.0 / math.log(1.0 - drop_ps[0])
    il1 = (1.0 / math.log(1.0 - drop_ps[1])) if n_branches >= 2 else -1.0
    il2 = (1.0 / math.log(1.0 - drop_ps[2])) if n_branches >= 3 else -1.0
    il3 = (1.0 / math.log(1.0 - drop_ps[3])) if n_branches >= 4 else -1.0
    q0 = 1.0 / (1.0 - drop_ps[0])
    q1 = (1.0 / (1.0 - drop_ps[1])) if n_branches >= 2 else 1.0
    q2 = (1.0 / (1.0 - drop_ps[2])) if n_branches >= 3 else 1.0
    q3 = (1.0 / (1.0 - drop_ps[3])) if n_branches >= 4 else 1.0

    block_r = max(16, triton.next_power_of_2(rank))
    _sc_lora_fwd_sub_kernel[(n_rows, n_branches)](
        x_2d,
        a_t,
        h_dense_f32,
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
        q0,
        q1,
        q2,
        q3,
        N_BRANCHES=n_branches,
        R=rank,
        BLOCK_R=block_r,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_lora_num_warps(block_r),
    )
    return h_out, a_cat, a_t, seeds, gpu_seed


def _sc_lora_group_bwd_da(
    x_2d: torch.Tensor,
    dh_cat: torch.Tensor,
    a_dtypes: list[torch.dtype],
    scalings: list[float],
    drop_ps: list[float],
    rank: int,
    seeds: list[int],
    gpu_seed: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Run Sparse-Complement LoRA ``dA`` backward via 1 dense cuBLAS WGMMA + L2-coalesced sparse atomic subtraction."""
    n_branches = len(drop_ps)
    n_rows, in_features = x_2d.shape
    da_t_f32 = _mm_f32_out(x_2d.t(), dh_cat)

    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else da_t_f32
    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    s3 = seeds[3] if n_branches >= 4 else 0
    il0 = 1.0 / math.log(1.0 - drop_ps[0])
    il1 = (1.0 / math.log(1.0 - drop_ps[1])) if n_branches >= 2 else -1.0
    il2 = (1.0 / math.log(1.0 - drop_ps[2])) if n_branches >= 3 else -1.0
    il3 = (1.0 / math.log(1.0 - drop_ps[3])) if n_branches >= 4 else -1.0

    block_r = max(16, triton.next_power_of_2(rank))
    _sc_lora_bwd_da_sub_kernel[(n_rows, n_branches)](
        x_2d,
        dh_cat,
        da_t_f32,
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
        BLOCK_R=block_r,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_lora_num_warps(block_r),
    )

    out: list[torch.Tensor] = []
    for k in range(n_branches):
        eff_scale = scalings[k] / (1.0 - drop_ps[k])
        da_k = da_t_f32[:, k * rank : (k + 1) * rank].t() * eff_scale
        out.append((da_k if da_k.dtype == a_dtypes[k] else da_k.to(a_dtypes[k])).contiguous())
    return out


def _sc_lora_group_bwd_dx(
    d_x_2d: torch.Tensor,
    dh_list: list[torch.Tensor],
    a_cat: torch.Tensor,
    a_t: torch.Tensor,
    scalings: list[float],
    drop_ps: list[float],
    rank: int,
    seeds: list[int],
    gpu_seed: torch.Tensor | None,
) -> None:
    """In-place Sparse-Complement LoRA ``dX`` update via 1 cuBLAS ``addmm`` + deterministic atomic-free sparse sub."""
    n_branches = len(drop_ps)
    n_rows, in_features = d_x_2d.shape
    if n_branches == 1:
        dh_scaled = dh_list[0] * (scalings[0] / (1.0 - drop_ps[0]))
    else:
        dh_scaled = torch.cat(
            [dh_list[k] * (scalings[k] / (1.0 - drop_ps[k])) for k in range(n_branches)],
            dim=1,
        )
    torch.addmm(d_x_2d, dh_scaled, a_cat, beta=1.0, alpha=1.0, out=d_x_2d)

    use_gpu_seed = gpu_seed is not None
    gpu_seed_arg = gpu_seed if use_gpu_seed else d_x_2d
    s0 = seeds[0]
    s1 = seeds[1] if n_branches >= 2 else 0
    s2 = seeds[2] if n_branches >= 3 else 0
    s3 = seeds[3] if n_branches >= 4 else 0
    il0 = 1.0 / math.log(1.0 - drop_ps[0])
    il1 = (1.0 / math.log(1.0 - drop_ps[1])) if n_branches >= 2 else -1.0
    il2 = (1.0 / math.log(1.0 - drop_ps[2])) if n_branches >= 3 else -1.0
    il3 = (1.0 / math.log(1.0 - drop_ps[3])) if n_branches >= 4 else -1.0

    block_r = max(16, triton.next_power_of_2(rank))
    _sc_lora_bwd_dx_sub_kernel[(n_rows,)](
        d_x_2d,
        dh_scaled,
        a_t,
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
        BLOCK_R=block_r,
        USE_GPU_SEED=use_gpu_seed,
        num_warps=_sc_lora_num_warps(block_r),
    )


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
) -> torch.Tensor:
    orig_shape = x.shape
    in_features = orig_shape[-1]
    out_features = base_w.shape[0]
    n_rows = x.numel() // in_features if in_features else 0
    if n_rows == 0:
        return torch.empty((*orig_shape[:-1], out_features), device=x.device, dtype=compute_dtype)

    with _no_autocast(x.device.type):
        x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
        base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
        base_b_c = None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        out_2d = _mm_bias(x_2d, base_w_c, base_b_c)
        if training and dropout_p > 0.0:
            if _can_use_sc_lora(x_2d, [dropout_p], a_c.shape[0]):
                h_b, _, _, _, _ = _sc_lora_group_fwd(x_2d, [a_c], [dropout_p])
                h = h_b[0]
            else:
                x_drop_b, _, _ = _apply_dropout_group_fwd(x_2d, [dropout_p], need_mask=False)
                h = torch.mm(x_drop_b[0], a_c.t())
        else:
            h = torch.mm(x_2d, a_c.t())
        torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)
    return out_2d.view(*orig_shape[:-1], out_features)


class _FusedSingleLoraLinear(torch.autograd.Function):
    """Single-projection zero-cast LoRA linear with SC-LoRA / 1-bit dropout and fused cuBLAS epilogues."""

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
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = base_w.shape[0]
        device = x.device
        n_rows = x.numel() // in_features if in_features else 0

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.base_w_dtype = base_w.dtype
        ctx.has_bias = base_b is not None
        ctx.base_b_dtype = None if base_b is None else base_b.dtype
        ctx.a_dtype = lora_a_w.dtype
        ctx.b_dtype = lora_b_w.dtype
        ctx.compute_dtype = compute_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.empty = n_rows == 0
        ctx.is_bitmask = False
        ctx.use_sc_lora = False
        ctx.sc_seeds = None

        if n_rows == 0:
            ctx.save_for_backward(None, None, None, None, None, None, base_w, lora_a_w, lora_b_w)
            return torch.empty((*orig_shape[:-1], out_features), device=device, dtype=compute_dtype)

        needs_x, needs_bw, _, needs_a, needs_b = ctx.needs_input_grad[:5]

        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            base_w_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            base_b_c = (
                None if base_b is None else (base_b if base_b.dtype == compute_dtype else base_b.to(compute_dtype))
            )
            a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
            b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

            out_2d = _mm_bias(x_2d, base_w_c, base_b_c)

            use_dropout = training and dropout_p > 0.0
            mask_batched: torch.Tensor | None = None
            sc_a_t: torch.Tensor | None = None
            sc_gpu_seed: torch.Tensor | None = None
            if use_dropout and _can_use_sc_lora(x_2d, [dropout_p], a_c.shape[0]):
                h_b, _, sc_a_t_val, sc_seeds, sc_gpu_seed = _sc_lora_group_fwd(x_2d, [a_c], [dropout_p])
                h = h_b[0]
                ctx.use_sc_lora = True
                ctx.sc_seeds = sc_seeds
                x_saved = x_2d
                sc_a_t = sc_a_t_val if needs_x else None
            elif use_dropout:
                x_drop_b, mask_batched, is_bitmask = _apply_dropout_group_fwd(x_2d, [dropout_p], need_mask=needs_x)
                ctx.is_bitmask = is_bitmask
                x_drop = x_drop_b[0]
                h = torch.mm(x_drop, a_c.t())
                x_saved = x_drop
            else:
                h = torch.mm(x_2d, a_c.t())
                x_saved = x_2d

            torch.addmm(out_2d, h, b_c.t(), beta=1.0, alpha=scaling, out=out_2d)

        save_x_base = x_2d if needs_bw else None
        save_x_drop = x_saved if needs_a else None
        save_h = h if needs_b else None
        save_mask = mask_batched if (mask_batched is not None and needs_x) else None
        save_sc_gpu_seed = sc_gpu_seed if (ctx.use_sc_lora and (needs_a or needs_x)) else None
        ctx.save_for_backward(
            save_x_base, save_x_drop, save_h, save_mask, sc_a_t, save_sc_gpu_seed, base_w_c, a_c, b_c
        )
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_base, x_saved, h, mask_batched, sc_a_t, sc_gpu_seed, base_w_c, a_c, b_c = ctx.saved_tensors
        needs_x, needs_bw, needs_bb, needs_a, needs_b = ctx.needs_input_grad[:5]

        if ctx.empty:
            d_x = torch.zeros(ctx.orig_shape, device=base_w_c.device, dtype=ctx.x_dtype) if needs_x else None
            d_bw = torch.zeros(base_w_c.shape, device=base_w_c.device, dtype=ctx.base_w_dtype) if needs_bw else None
            d_bb = (
                torch.zeros((base_w_c.shape[0],), device=base_w_c.device, dtype=ctx.base_b_dtype)
                if (ctx.has_bias and needs_bb)
                else None
            )
            d_a = torch.zeros(a_c.shape, device=a_c.device, dtype=ctx.a_dtype) if needs_a else None
            d_b = torch.zeros(b_c.shape, device=b_c.device, dtype=ctx.b_dtype) if needs_b else None
            return d_x, d_bw, d_bb, d_a, d_b, None, None, None, None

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
                if ctx.use_sc_lora:
                    assert d_h is not None and x_saved is not None and ctx.sc_seeds is not None
                    d_a = _sc_lora_group_bwd_da(
                        x_saved,
                        d_h,
                        [ctx.a_dtype],
                        [scaling],
                        [ctx.dropout_p],
                        a_c.shape[0],
                        ctx.sc_seeds,
                        sc_gpu_seed,
                    )[0]
                else:
                    d_a = _mm_lora_grad(d_h.t(), x_saved, scaling, ctx.a_dtype, compute_dtype)

            d_x: torch.Tensor | None = None
            if needs_x:
                d_x_2d = torch.mm(d_out_2d, base_w_c)
                if ctx.use_sc_lora:
                    assert d_h is not None and sc_a_t is not None and ctx.sc_seeds is not None
                    _sc_lora_group_bwd_dx(
                        d_x_2d,
                        [d_h],
                        a_c,
                        sc_a_t,
                        [scaling],
                        [ctx.dropout_p],
                        a_c.shape[0],
                        ctx.sc_seeds,
                        sc_gpu_seed,
                    )
                elif mask_batched is not None:
                    eff_scale = scaling / (1.0 - ctx.dropout_p)
                    d_x_lora = torch.mm(d_h, a_c)
                    _apply_dx_lora_masked_add(
                        d_x_2d, d_x_lora.unsqueeze(0), mask_batched, [eff_scale], is_bitmask=ctx.is_bitmask
                    )
                else:
                    torch.addmm(d_x_2d, d_h, a_c, beta=1.0, alpha=scaling, out=d_x_2d)
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)

            d_bw: torch.Tensor | None = None
            if needs_bw:
                d_bw = _mm_lora_grad(d_out_2d.t(), x_base, 1.0, ctx.base_w_dtype, compute_dtype)

            d_bb: torch.Tensor | None = None
            if ctx.has_bias and needs_bb:
                gbb = d_out_2d.sum(dim=0)
                d_bb = gbb if gbb.dtype == ctx.base_b_dtype else gbb.to(ctx.base_b_dtype)

        return d_x, d_bw, d_bb, d_a, d_b, None, None, None, None


def _split_outputs(
    out_2d: torch.Tensor,
    orig_shape: torch.Size,
    out_widths: tuple[int, ...],
    *,
    return_packed: bool,
    contiguous_outputs: bool,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    total_out = out_2d.shape[1]
    if return_packed:
        return out_2d.view(*orig_shape[:-1], total_out)
    if contiguous_outputs and len(out_widths) == 3:
        o0, o1, o2 = _split_3way_contiguous_2d(out_2d, out_widths[0], out_widths[1], out_widths[2])
        lead = orig_shape[:-1]
        return (
            o0.view(*lead, out_widths[0]),
            o1.view(*lead, out_widths[1]),
            o2.view(*lead, out_widths[2]),
        )
    out_nd = out_2d.view(*orig_shape[:-1], total_out)
    slices = []
    off = 0
    for width in out_widths:
        s = out_nd[..., off : off + width]
        slices.append(s.contiguous() if contiguous_outputs else s)
        off += width
    return tuple(slices)


def _fused_packed_lora_no_grad(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    packed_b: torch.Tensor | None,
    out_widths: tuple[int, ...],
    lora_meta: tuple[tuple[int, int, float, float, bool], ...],
    compute_dtype: torch.dtype,
    return_packed: bool,
    contiguous_outputs: bool,
    lora_weights: tuple[torch.Tensor, ...],
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    orig_shape = x.shape
    in_features = orig_shape[-1]
    total_out = packed_w.shape[0]
    n_rows = x.numel() // in_features if in_features else 0
    n_lora = len(lora_meta)

    if n_rows == 0:
        empty_2d = torch.empty((0, total_out), device=x.device, dtype=compute_dtype)
        return _split_outputs(
            empty_2d, orig_shape, out_widths, return_packed=return_packed, contiguous_outputs=contiguous_outputs
        )

    with _no_autocast(x.device.type):
        x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
        packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
        packed_b_c = (
            None if packed_b is None else (packed_b if packed_b.dtype == compute_dtype else packed_b.to(compute_dtype))
        )
        out_2d = _mm_bias(x_2d, packed_w_c, packed_b_c)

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
                grp_ps = [lora_meta[j][3] for j in grp]
                u_rank = a_cs[grp[0]].shape[0] if len({a_cs[j].shape[0] for j in grp}) == 1 else 0
                if u_rank > 0 and _can_use_sc_lora(x_2d, grp_ps, u_rank):
                    h_b, _, _, _, _ = _sc_lora_group_fwd(x_2d, [a_cs[j] for j in grp], grp_ps)
                    for k, j in enumerate(grp):
                        h_list[j] = h_b[k]
                    continue
                x_drop_b, _, _ = _apply_dropout_group_fwd(x_2d, grp_ps, need_mask=False)
                if len(grp) == 1:
                    j = grp[0]
                    h_list[j] = torch.mm(x_drop_b[0], a_cs[j].t())
                elif u_rank > 0:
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

    return _split_outputs(
        out_2d, orig_shape, out_widths, return_packed=return_packed, contiguous_outputs=contiguous_outputs
    )


class _FusedPackedLinearGroup(torch.autograd.Function):
    """Single-base-GEMM packed forward and backward for 2+ sibling projections sharing ``x``, with batched cuBLAS
    WGMMA LoRA GEMMs and pure-bandwidth 1-bit multi-branch dropout + in-place ``masked_scale_add``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        packed_b: torch.Tensor | None,
        out_widths: tuple[int, ...],
        lora_meta: tuple[tuple[int, int, float, float, bool], ...],
        compute_dtype: torch.dtype,
        return_packed: bool,
        contiguous_outputs: bool,
        *lora_weights: torch.Tensor,
    ):
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            raise RuntimeError("_FusedPackedLinearGroup requires frozen packed base parameters.")

        orig_shape = x.shape
        in_features = orig_shape[-1]
        total_out = packed_w.shape[0]
        device = x.device
        n_rows = x.numel() // in_features if in_features else 0
        n_lora = len(lora_meta)

        ctx.set_materialize_grads(False)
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

        if n_rows == 0:
            empty_2d = torch.empty((0, total_out), device=device, dtype=compute_dtype)
            ctx.save_for_backward(packed_w, *lora_weights)
            return _split_outputs(
                empty_2d, orig_shape, out_widths, return_packed=return_packed, contiguous_outputs=contiguous_outputs
            )

        needs_x = ctx.needs_input_grad[0]
        needs_a = [ctx.needs_input_grad[8 + 2 * j] for j in range(n_lora)]
        needs_b = [ctx.needs_input_grad[8 + 2 * j + 1] for j in range(n_lora)]

        with _no_autocast(device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            packed_w_c = packed_w if packed_w.dtype == compute_dtype else packed_w.to(compute_dtype)
            packed_b_c = (
                None
                if packed_b is None
                else (packed_b if packed_b.dtype == compute_dtype else packed_b.to(compute_dtype))
            )

            out_2d = _mm_bias(x_2d, packed_w_c, packed_b_c)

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
            saved_x_drop_groups: list[torch.Tensor | None] = []
            saved_mask_groups: list[torch.Tensor | None] = []
            saved_a_b_groups: list[torch.Tensor | None] = []
            saved_sc_a_t_groups: list[torch.Tensor | None] = []
            saved_sc_gpu_seed_groups: list[torch.Tensor | None] = []
            drop_is_bitmask: list[bool] = []
            drop_is_sc_lora: list[bool] = []
            drop_sc_seeds: list[list[int] | None] = []
            drop_uniform_ranks: list[int] = []
            any_sc_needs_a = False

            if n_lora > 0:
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

                for grp in drop_groups:
                    grp_ps = [lora_meta[j][3] for j in grp]
                    u_rank = a_cs[grp[0]].shape[0] if len({a_cs[j].shape[0] for j in grp}) == 1 else 0
                    grp_needs_a = any(needs_a[j] for j in grp)
                    if u_rank > 0 and _can_use_sc_lora(x_2d, grp_ps, u_rank):
                        h_b, a_cat_sc, a_t_sc, sc_seeds, sc_gpu_seed = _sc_lora_group_fwd(
                            x_2d, [a_cs[j] for j in grp], grp_ps
                        )
                        for k, j in enumerate(grp):
                            h_list[j] = h_b[k]
                        drop_is_bitmask.append(False)
                        drop_is_sc_lora.append(True)
                        drop_sc_seeds.append(sc_seeds)
                        drop_uniform_ranks.append(u_rank)
                        if grp_needs_a:
                            any_sc_needs_a = True
                        saved_x_drop_groups.append(None)
                        saved_mask_groups.append(None)
                        saved_a_b_groups.append(a_cat_sc if needs_x else None)
                        saved_sc_a_t_groups.append(a_t_sc if needs_x else None)
                        saved_sc_gpu_seed_groups.append(sc_gpu_seed if (grp_needs_a or needs_x) else None)
                        continue

                    x_drop_b, mask_b, is_bitmask = _apply_dropout_group_fwd(x_2d, grp_ps, need_mask=needs_x)
                    drop_is_bitmask.append(is_bitmask)
                    drop_is_sc_lora.append(False)
                    drop_sc_seeds.append(None)
                    a_b_saved: torch.Tensor | None = None
                    if len(grp) == 1:
                        j = grp[0]
                        h_list[j] = torch.mm(x_drop_b[0], a_cs[j].t())
                        drop_uniform_ranks.append(a_cs[j].shape[0])
                    elif u_rank > 0:
                        a_b = torch.stack([a_cs[j] for j in grp], dim=0)
                        h_b = torch.bmm(x_drop_b, a_b.transpose(1, 2))
                        for k, j in enumerate(grp):
                            h_list[j] = h_b[k]
                        a_b_saved = a_b if needs_x else None
                        drop_uniform_ranks.append(u_rank)
                    else:
                        for k, j in enumerate(grp):
                            h_list[j] = torch.mm(x_drop_b[k], a_cs[j].t())
                        drop_uniform_ranks.append(0)

                    saved_x_drop_groups.append(x_drop_b if grp_needs_a else None)
                    saved_mask_groups.append(mask_b if (mask_b is not None and needs_x) else None)
                    saved_a_b_groups.append(a_b_saved)
                    saved_sc_a_t_groups.append(None)
                    saved_sc_gpu_seed_groups.append(None)

                for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                    out_slice = out_2d[:, out_off : out_off + out_w]
                    torch.addmm(out_slice, h_list[j], b_cs[j].t(), beta=1.0, alpha=scaling, out=out_slice)

        ctx.drop_groups = drop_groups
        ctx.drop_is_bitmask = tuple(drop_is_bitmask)
        ctx.drop_is_sc_lora = tuple(drop_is_sc_lora)
        ctx.drop_sc_seeds = tuple(drop_sc_seeds)
        ctx.drop_uniform_ranks = tuple(drop_uniform_ranks)
        ctx.nodrop_idx = tuple(nodrop_idx)
        save_shared_x = x_2d if (any_sc_needs_a or any(needs_a[j] for j in nodrop_idx)) else None
        saved_h = [h_list[j] if needs_b[j] else None for j in range(n_lora)]
        cast_lora_weights: list[torch.Tensor] = []
        for j in range(n_lora):
            cast_lora_weights.append(a_cs[j])
            cast_lora_weights.append(b_cs[j])

        ctx.save_for_backward(
            packed_w_c,
            save_shared_x,
            *cast_lora_weights,
            *saved_h,
            *saved_x_drop_groups,
            *saved_mask_groups,
            *saved_a_b_groups,
            *saved_sc_a_t_groups,
            *saved_sc_gpu_seed_groups,
        )

        return _split_outputs(
            out_2d, orig_shape, out_widths, return_packed=return_packed, contiguous_outputs=contiguous_outputs
        )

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
        pos = 2
        cast_lora_weights = saved[pos : pos + 2 * n_lora]
        pos += 2 * n_lora
        h_list = saved[pos : pos + n_lora]
        pos += n_lora
        n_drop_groups = len(ctx.drop_groups)
        x_drop_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        mask_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        a_b_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        sc_a_t_groups = saved[pos : pos + n_drop_groups]
        pos += n_drop_groups
        sc_gpu_seed_groups = saved[pos : pos + n_drop_groups]

        a_cs = [cast_lora_weights[2 * j] for j in range(n_lora)]
        b_cs = [cast_lora_weights[2 * j + 1] for j in range(n_lora)]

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

            # Pre-allocate batched dH buffers for uniform-rank multi-branch drop groups (and contiguous [N, B*R]
            # buffers for SC-LoRA groups) so dH writes land directly with zero torch.stack / torch.cat copies.
            dh_b_groups: list[torch.Tensor | None] = [None] * n_drop_groups
            dh_sc_cat_groups: list[torch.Tensor | None] = [None] * n_drop_groups
            branch_to_dh_slot: dict[int, tuple[int, int, bool]] = {}
            for g_idx, grp in enumerate(ctx.drop_groups):
                u_rank = ctx.drop_uniform_ranks[g_idx]
                if ctx.drop_is_sc_lora[g_idx]:
                    if u_rank > 0 and (needs_x or any(needs_a[j] for j in grp)):
                        dh_sc_cat_groups[g_idx] = torch.empty(
                            (n_rows, len(grp) * u_rank), device=device, dtype=compute_dtype
                        )
                        for k, j in enumerate(grp):
                            branch_to_dh_slot[j] = (g_idx, k, True)
                elif len(grp) >= 2 and u_rank > 0 and (needs_x or all(needs_a[j] for j in grp)):
                    dh_b_groups[g_idx] = torch.empty((len(grp), n_rows, u_rank), device=device, dtype=compute_dtype)
                    for k, j in enumerate(grp):
                        branch_to_dh_slot[j] = (g_idx, k, False)

            d_b_list: list[torch.Tensor | None] = [None] * n_lora
            d_h_list: list[torch.Tensor | None] = [None] * n_lora
            for j, (out_off, out_w, scaling, _, _) in enumerate(lora_meta):
                dy_j = d_out_2d[:, out_off : out_off + out_w]
                if needs_b[j]:
                    d_b_list[j] = _mm_lora_grad(dy_j.t(), h_list[j], scaling, ctx.b_dtypes[j], compute_dtype)
                if needs_a[j] or needs_x:
                    slot = branch_to_dh_slot.get(j)
                    if slot is not None:
                        if slot[2]:
                            dh_cat_buf = dh_sc_cat_groups[slot[0]]
                            assert dh_cat_buf is not None
                            u_rank = ctx.drop_uniform_ranks[slot[0]]
                            k_slot = slot[1]
                            d_h_list[j] = torch.mm(
                                dy_j, b_cs[j], out=dh_cat_buf[:, k_slot * u_rank : (k_slot + 1) * u_rank]
                            )
                        else:
                            dh_buf = dh_b_groups[slot[0]]
                            assert dh_buf is not None
                            d_h_list[j] = torch.mm(dy_j, b_cs[j], out=dh_buf[slot[1]])
                    else:
                        d_h_list[j] = torch.mm(dy_j, b_cs[j])

            d_a_list: list[torch.Tensor | None] = [None] * n_lora
            nodrop_dh_cat: torch.Tensor | None = None
            nodrop_dh_cat_indices: list[int] | None = None
            if any(needs_a):
                shared_idx = [j for j in ctx.nodrop_idx if needs_a[j]]
                if len(shared_idx) >= 2 and len({ctx.a_dtypes[j] for j in shared_idx}) == 1:
                    target_dt = ctx.a_dtypes[shared_idx[0]]
                    dh_cat = torch.cat(
                        [d_h_list[j] * lora_meta[j][2] if lora_meta[j][2] != 1.0 else d_h_list[j] for j in shared_idx],
                        dim=1,
                    )
                    nodrop_dh_cat = dh_cat
                    nodrop_dh_cat_indices = shared_idx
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

                for g_idx, grp in enumerate(ctx.drop_groups):
                    if ctx.drop_is_sc_lora[g_idx]:
                        active_positions = [k for k, j in enumerate(grp) if needs_a[j]]
                        if not active_positions:
                            continue
                        dh_cat_sc = dh_sc_cat_groups[g_idx]
                        sc_seeds = ctx.drop_sc_seeds[g_idx]
                        assert dh_cat_sc is not None and shared_x is not None and sc_seeds is not None
                        da_sc_list = _sc_lora_group_bwd_da(
                            shared_x,
                            dh_cat_sc,
                            [ctx.a_dtypes[j] for j in grp],
                            [lora_meta[j][2] for j in grp],
                            [lora_meta[j][3] for j in grp],
                            ctx.drop_uniform_ranks[g_idx],
                            sc_seeds,
                            sc_gpu_seed_groups[g_idx],
                        )
                        for k in active_positions:
                            d_a_list[grp[k]] = da_sc_list[k]
                        continue
                    x_drop_b = x_drop_groups[g_idx]
                    if x_drop_b is None:
                        continue
                    active_positions = [k for k, j in enumerate(grp) if needs_a[j]]
                    dh_b = dh_b_groups[g_idx]
                    if (
                        dh_b is not None
                        and len(active_positions) == len(grp)
                        and len(grp) >= 2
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

            d_x: torch.Tensor | None = None
            if needs_x:
                d_x_2d = torch.mm(d_out_2d, packed_w_c)
                if n_lora > 0:
                    nodrop_idx = ctx.nodrop_idx
                    if len(nodrop_idx) == 1:
                        j = nodrop_idx[0]
                        torch.addmm(d_x_2d, d_h_list[j], a_cs[j], beta=1.0, alpha=lora_meta[j][2], out=d_x_2d)
                    elif len(nodrop_idx) >= 2:
                        if nodrop_dh_cat is not None and nodrop_dh_cat_indices == list(nodrop_idx):
                            dh_cat = nodrop_dh_cat
                        else:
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
                        if ctx.drop_is_sc_lora[g_idx]:
                            a_cat_sc = a_b_groups[g_idx]
                            a_t_sc = sc_a_t_groups[g_idx]
                            sc_seeds = ctx.drop_sc_seeds[g_idx]
                            assert a_cat_sc is not None and a_t_sc is not None and sc_seeds is not None
                            _sc_lora_group_bwd_dx(
                                d_x_2d,
                                [d_h_list[j] for j in grp],
                                a_cat_sc,
                                a_t_sc,
                                [lora_meta[j][2] for j in grp],
                                [lora_meta[j][3] for j in grp],
                                ctx.drop_uniform_ranks[g_idx],
                                sc_seeds,
                                sc_gpu_seed_groups[g_idx],
                            )
                            continue
                        mask_b = mask_groups[g_idx]
                        assert mask_b is not None
                        eff_scales = [lora_meta[j][2] / (1.0 - lora_meta[j][3]) for j in grp]
                        is_bitmask = ctx.drop_is_bitmask[g_idx]
                        if len(grp) == 1:
                            j = grp[0]
                            dx_lora_b = torch.mm(d_h_list[j], a_cs[j]).unsqueeze(0)
                            _apply_dx_lora_masked_add(d_x_2d, dx_lora_b, mask_b, eff_scales, is_bitmask=is_bitmask)
                        elif dh_b_groups[g_idx] is not None and a_b_groups[g_idx] is not None:
                            dh_b = dh_b_groups[g_idx]
                            a_b = a_b_groups[g_idx]
                            assert dh_b is not None and a_b is not None
                            if _can_use_fused_lora_dx_1bit(d_x_2d, dh_b, a_b, is_bitmask):
                                _triton_fused_lora_dx_masked_add_1bit(d_x_2d, dh_b, a_b, mask_b, eff_scales)
                            else:
                                dx_lora_b = torch.bmm(dh_b, a_b)
                                _apply_dx_lora_masked_add(d_x_2d, dx_lora_b, mask_b, eff_scales, is_bitmask=is_bitmask)
                        else:
                            dx_lora_b = torch.empty(
                                (len(grp), n_rows, in_features), device=device, dtype=compute_dtype
                            )
                            for k, j in enumerate(grp):
                                torch.mm(d_h_list[j], a_cs[j], out=dx_lora_b[k])
                            _apply_dx_lora_masked_add(d_x_2d, dx_lora_b, mask_b, eff_scales, is_bitmask=is_bitmask)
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
    """Pack sibling frozen base weights (and optional biases) into one contiguous buffer in-place, repointing each
    ``base.weight.data`` to its live slice so net extra VRAM is zero and ``state_dict`` keys/values stay exact."""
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
            or _is_dtensor(w)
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
            or _is_dtensor(b)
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


def fused_single_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Zero-cast single-projection LoRA linear using 1-bit dropout and fused cuBLAS epilogues."""
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"fused_single_lora_linear requires dropout_p in [0, 1), got {dropout_p}")
    compute_dtype = _resolve_compute_dtype(x, base_weight) or x.dtype
    if not torch.is_grad_enabled():
        return _fused_lora_linear_no_grad(
            x,
            base_weight,
            base_bias,
            lora_a_weight,
            lora_b_weight,
            float(scaling),
            float(dropout_p),
            bool(training),
            compute_dtype,
        )
    return _FusedSingleLoraLinear.apply(
        x,
        base_weight,
        base_bias,
        lora_a_weight,
        lora_b_weight,
        float(scaling),
        float(dropout_p),
        bool(training),
        compute_dtype,
    )


def try_fused_packed_lora_linear(
    owner: nn.Module,
    cache_key: str,
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    return_packed: bool = False,
    contiguous_outputs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """Run 2+ sibling projections sharing ``x`` through one packed frozen-base GEMM and batched cuBLAS + 1-bit
    dropout LoRA kernels; return ``None`` without mutating weights when any member is ineligible."""
    if len(modules) < 2 or x.ndim < 2 or _is_dtensor(x):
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
            contiguous_outputs,
            tuple(lora_weights),
        )
    return _FusedPackedLinearGroup.apply(
        x,
        cache.packed_w,
        cache.packed_b,
        cache.out_widths,
        lora_meta_tuple,
        compute_dtype,
        return_packed,
        contiguous_outputs,
        *lora_weights,
    )


class _FusedMultiLinearFunction(torch.autograd.Function):
    """Full-SFT shared-input multi-linear projection folding backward ``dX`` accumulation across ``K`` sibling
    projections into cuBLAS ``torch.addmm(..., beta=1.0, alpha=1.0, out=dx)`` epilogues (zero intermediate ``dX``
    buffers and zero ``CUDAFunctor_add`` launches)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        compute_dtype: torch.dtype,
        has_biases: tuple[bool, ...],
        *weights_and_biases: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        n_proj = len(has_biases)
        weights = weights_and_biases[:n_proj]
        biases = weights_and_biases[n_proj:]
        orig_shape = x.shape
        in_features = orig_shape[-1]
        n_rows = x.numel() // in_features if in_features else 0
        lead = orig_shape[:-1]

        ctx.set_materialize_grads(False)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.compute_dtype = compute_dtype
        ctx.has_biases = has_biases
        ctx.w_dtypes = tuple(w.dtype for w in weights)  # type: ignore[union-attr]
        ctx.b_dtypes = tuple(None if b is None else b.dtype for b in biases)
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, *weights)
            return tuple(
                torch.empty((*lead, w.shape[0]), device=x.device, dtype=compute_dtype)  # type: ignore[union-attr]
                for w in weights
            )

        with _no_autocast(x.device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            w_cs: list[torch.Tensor] = []
            outs: list[torch.Tensor] = []
            for j in range(n_proj):
                wj = weights[j]
                assert wj is not None
                wj_c = wj if wj.dtype == compute_dtype else wj.to(compute_dtype)
                bj = biases[j]
                bj_c = None if bj is None else (bj if bj.dtype == compute_dtype else bj.to(compute_dtype))
                w_cs.append(wj_c)
                outs.append(_mm_bias(x_2d, wj_c, bj_c).view(*lead, wj_c.shape[0]))

        needs_any_w = any(ctx.needs_input_grad[3 + j] for j in range(n_proj))
        ctx.save_for_backward(x_2d if needs_any_w else None, *w_cs)
        return tuple(outs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor | None):
        n_proj = len(ctx.has_biases)
        needs_x = ctx.needs_input_grad[0]
        needs_w = [ctx.needs_input_grad[3 + j] for j in range(n_proj)]
        needs_b = [ctx.needs_input_grad[3 + n_proj + j] for j in range(n_proj)]
        saved = ctx.saved_tensors
        x_2d = saved[0]
        w_cs = saved[1:]

        if ctx.empty:
            device = w_cs[0].device
            d_x = torch.zeros(ctx.orig_shape, device=device, dtype=ctx.x_dtype) if needs_x else None
            d_ws = [
                torch.zeros(w_cs[j].shape, device=device, dtype=ctx.w_dtypes[j]) if needs_w[j] else None
                for j in range(n_proj)
            ]
            d_bs = [
                torch.zeros((w_cs[j].shape[0],), device=device, dtype=ctx.b_dtypes[j])
                if (ctx.has_biases[j] and needs_b[j])
                else None
                for j in range(n_proj)
            ]
            return d_x, None, None, *d_ws, *d_bs

        if all(g is None for g in grad_outs):
            return None, None, None, *((None,) * (2 * n_proj))

        compute_dtype = ctx.compute_dtype
        n_rows = math.prod(ctx.orig_shape[:-1])
        device = w_cs[0].device

        d_x_2d: torch.Tensor | None = None
        d_ws: list[torch.Tensor | None] = [None] * n_proj
        d_bs: list[torch.Tensor | None] = [None] * n_proj

        with _no_autocast(device.type):
            for j in range(n_proj):
                g = grad_outs[j]
                if g is None:
                    continue
                wj_c = w_cs[j]
                dy_j = _as_contiguous_2d(g, n_rows, wj_c.shape[0], compute_dtype)
                if needs_x:
                    if d_x_2d is None:
                        d_x_2d = torch.mm(dy_j, wj_c)
                    else:
                        torch.addmm(d_x_2d, dy_j, wj_c, beta=1.0, alpha=1.0, out=d_x_2d)
                if needs_w[j]:
                    d_ws[j] = _mm_lora_grad(dy_j.t(), x_2d, 1.0, ctx.w_dtypes[j], compute_dtype)
                if ctx.has_biases[j] and needs_b[j]:
                    gb = dy_j.sum(dim=0)
                    d_bs[j] = gb if gb.dtype == ctx.b_dtypes[j] else gb.to(ctx.b_dtypes[j])

        d_x: torch.Tensor | None = None
        if needs_x:
            if d_x_2d is None:
                d_x = torch.zeros(ctx.orig_shape, device=device, dtype=ctx.x_dtype)
            else:
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)
        return d_x, None, None, *d_ws, *d_bs


class _FusedMultiLinearPackedFunction(torch.autograd.Function):
    """Packed sibling linear projections writing directly into one contiguous ``[..., sum(out_j)]`` buffer so
    downstream fused kernels (e.g. QKV -> QK-Norm+RoPE) consume packed outputs without split/cat copies."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        compute_dtype: torch.dtype,
        has_biases: tuple[bool, ...],
        *weights_and_biases: torch.Tensor | None,
    ) -> torch.Tensor:
        n_proj = len(has_biases)
        weights = weights_and_biases[:n_proj]
        biases = weights_and_biases[n_proj:]
        orig_shape = x.shape
        in_features = orig_shape[-1]
        n_rows = x.numel() // in_features if in_features else 0
        lead = orig_shape[:-1]
        out_dims = tuple(int(w.shape[0]) for w in weights)  # type: ignore[union-attr]
        total_out = sum(out_dims)

        ctx.set_materialize_grads(False)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.compute_dtype = compute_dtype
        ctx.has_biases = has_biases
        ctx.out_dims = out_dims
        ctx.w_dtypes = tuple(w.dtype for w in weights)  # type: ignore[union-attr]
        ctx.b_dtypes = tuple(None if b is None else b.dtype for b in biases)
        ctx.empty = n_rows == 0

        if n_rows == 0:
            ctx.save_for_backward(None, *weights)
            return torch.empty((*lead, total_out), device=x.device, dtype=compute_dtype)

        with _no_autocast(x.device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            out_2d = torch.empty((n_rows, total_out), device=x.device, dtype=compute_dtype)
            w_cs: list[torch.Tensor] = []
            offset = 0
            for j in range(n_proj):
                wj = weights[j]
                assert wj is not None
                wj_c = wj if wj.dtype == compute_dtype else wj.to(compute_dtype)
                bj = biases[j]
                bj_c = None if bj is None else (bj if bj.dtype == compute_dtype else bj.to(compute_dtype))
                w_cs.append(wj_c)
                out_j = out_dims[j]
                dst = out_2d[:, offset : offset + out_j]
                if bj_c is None:
                    torch.mm(x_2d, wj_c.t(), out=dst)
                else:
                    torch.addmm(bj_c, x_2d, wj_c.t(), out=dst)
                offset += out_j

        needs_any_w = any(ctx.needs_input_grad[3 + j] for j in range(n_proj))
        ctx.save_for_backward(x_2d if needs_any_w else None, *w_cs)
        return out_2d.view(*lead, total_out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        n_proj = len(ctx.has_biases)
        needs_x = ctx.needs_input_grad[0]
        needs_w = [ctx.needs_input_grad[3 + j] for j in range(n_proj)]
        needs_b = [ctx.needs_input_grad[3 + n_proj + j] for j in range(n_proj)]
        saved = ctx.saved_tensors
        x_2d = saved[0]
        w_cs = saved[1:]

        if ctx.empty:
            device = w_cs[0].device
            d_x = torch.zeros(ctx.orig_shape, device=device, dtype=ctx.x_dtype) if needs_x else None
            d_ws = [
                torch.zeros(w_cs[j].shape, device=device, dtype=ctx.w_dtypes[j]) if needs_w[j] else None
                for j in range(n_proj)
            ]
            d_bs = [
                torch.zeros((w_cs[j].shape[0],), device=device, dtype=ctx.b_dtypes[j])
                if (ctx.has_biases[j] and needs_b[j])
                else None
                for j in range(n_proj)
            ]
            return d_x, None, None, *d_ws, *d_bs

        if grad_out is None:
            return None, None, None, *((None,) * (2 * n_proj))

        compute_dtype = ctx.compute_dtype
        n_rows = math.prod(ctx.orig_shape[:-1])
        total_out = sum(ctx.out_dims)
        device = w_cs[0].device

        d_x_2d: torch.Tensor | None = None
        d_ws: list[torch.Tensor | None] = [None] * n_proj
        d_bs: list[torch.Tensor | None] = [None] * n_proj

        with _no_autocast(device.type):
            grad_2d = _as_contiguous_2d(grad_out, n_rows, total_out, compute_dtype)
            offset = 0
            for j in range(n_proj):
                out_j = ctx.out_dims[j]
                wj_c = w_cs[j]
                dy_j = grad_2d[:, offset : offset + out_j]
                offset += out_j
                if needs_x:
                    if d_x_2d is None:
                        d_x_2d = torch.mm(dy_j, wj_c)
                    else:
                        torch.addmm(d_x_2d, dy_j, wj_c, beta=1.0, alpha=1.0, out=d_x_2d)
                if needs_w[j]:
                    d_ws[j] = _mm_lora_grad(dy_j.t(), x_2d, 1.0, ctx.w_dtypes[j], compute_dtype)
                if ctx.has_biases[j] and needs_b[j]:
                    gb = dy_j.sum(dim=0)
                    d_bs[j] = gb if gb.dtype == ctx.b_dtypes[j] else gb.to(ctx.b_dtypes[j])

        d_x: torch.Tensor | None = None
        if needs_x:
            if d_x_2d is None:
                d_x = torch.zeros(ctx.orig_shape, device=device, dtype=ctx.x_dtype)
            else:
                d_x = (d_x_2d if d_x_2d.dtype == ctx.x_dtype else d_x_2d.to(ctx.x_dtype)).view(ctx.orig_shape)
        return d_x, None, None, *d_ws, *d_bs


def try_fused_multi_linear(
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    return_packed: bool = False,
) -> tuple[torch.Tensor, ...] | torch.Tensor | None:
    """Run 2+ sibling plain ``nn.Linear`` projections sharing ``x`` through :class:`_FusedMultiLinearFunction` (or
    :class:`_FusedMultiLinearPackedFunction` when ``return_packed=True``) on CUDA (eliminating backward ``dX``
    temporary buffers and ``CUDAFunctor_add`` launches), returning ``None`` when any member is ineligible."""
    if (
        len(modules) < 2
        or not x.is_cuda
        or x.device.type != "cuda"
        or x.ndim < 2
        or _is_dtensor(x)
        or x.dtype not in _FUSED_DTYPES
    ):
        return None
    in_features = x.shape[-1]
    compute_dtype: torch.dtype | None = None
    weights: list[torch.Tensor] = []
    biases: list[torch.Tensor | None] = []
    has_biases: list[bool] = []
    for mod in modules:
        if type(mod) is not nn.Linear or "forward" in mod.__dict__ or _has_module_hooks(mod):
            return None
        w = mod.weight
        b = mod.bias
        if (
            _is_dtensor(w)
            or _is_dtensor(b)
            or w.device != x.device
            or w.ndim != 2
            or w.shape[1] != in_features
            or w.dtype not in _FUSED_DTYPES
            or (b is not None and (b.device != x.device or b.dtype not in _FUSED_DTYPES))
        ):
            return None
        c_dtype = _resolve_compute_dtype(x, w)
        if c_dtype is None:
            return None
        if compute_dtype is None:
            compute_dtype = c_dtype
        elif c_dtype != compute_dtype:
            return None
        weights.append(w)
        biases.append(b)
        has_biases.append(b is not None)

    assert compute_dtype is not None
    if not torch.is_grad_enabled():
        orig_shape = x.shape
        n_rows = x.numel() // in_features if in_features else 0
        lead = orig_shape[:-1]
        if return_packed:
            total_out = sum(int(w.shape[0]) for w in weights)
            if n_rows == 0:
                return torch.empty((*lead, total_out), device=x.device, dtype=compute_dtype)
            with _no_autocast(x.device.type):
                x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
                out_2d = torch.empty((n_rows, total_out), device=x.device, dtype=compute_dtype)
                offset = 0
                for w, b in zip(weights, biases, strict=True):
                    w_c = w if w.dtype == compute_dtype else w.to(compute_dtype)
                    b_c = None if b is None else (b if b.dtype == compute_dtype else b.to(compute_dtype))
                    out_j = int(w_c.shape[0])
                    dst = out_2d[:, offset : offset + out_j]
                    if b_c is None:
                        torch.mm(x_2d, w_c.t(), out=dst)
                    else:
                        torch.addmm(b_c, x_2d, w_c.t(), out=dst)
                    offset += out_j
                return out_2d.view(*lead, total_out)
        if n_rows == 0:
            return tuple(torch.empty((*lead, w.shape[0]), device=x.device, dtype=compute_dtype) for w in weights)
        with _no_autocast(x.device.type):
            x_2d = _as_contiguous_2d(x, n_rows, in_features, compute_dtype)
            return tuple(
                _mm_bias(
                    x_2d,
                    w if w.dtype == compute_dtype else w.to(compute_dtype),
                    None if b is None else (b if b.dtype == compute_dtype else b.to(compute_dtype)),
                ).view(*lead, w.shape[0])
                for w, b in zip(weights, biases, strict=True)
            )
    if return_packed:
        return _FusedMultiLinearPackedFunction.apply(x, compute_dtype, tuple(has_biases), *weights, *biases)
    return _FusedMultiLinearFunction.apply(x, compute_dtype, tuple(has_biases), *weights, *biases)


def _warm_fused_lora_dx(
    device: torch.device,
    dtype: torch.dtype,
    branch_counts: tuple[int, ...],
    width: int,
) -> None:
    try:
        if torch.cuda.get_device_capability(device)[0] != 9:
            return
        gen = torch.Generator(device=device).manual_seed(0)
    except RuntimeError as exc:
        logger.warning("Keeping separate packed LoRA dX GEMM and masked add on %s: %s", device, exc)
        return
    for n_b in (2, 3):
        key = (device, n_b, _DX_FUSED_RANK, width)
        if n_b not in branch_counts or key in _fused_dx_parity:
            continue
        dx = torch.randn((128, width), device=device, dtype=dtype, generator=gen)
        dh = torch.randn((n_b, dx.shape[0], _DX_FUSED_RANK), device=device, dtype=dtype, generator=gen)
        a = torch.randn((n_b, _DX_FUSED_RANK, width), device=device, dtype=dtype, generator=gen)
        mask = torch.randint(0, 256, (n_b, dx.numel() // 8), device=device, dtype=torch.uint8, generator=gen)
        try:
            _verify_fused_lora_dx_1bit(dx, dh, a, mask, [2.0 / 0.95] * n_b)
        except (RuntimeError, triton.CompilationError, triton.OutOfResources) as exc:
            _fused_dx_parity[key] = False
            logger.warning("Keeping separate packed LoRA dX GEMM and masked add for %s branches: %s", n_b, exc)
        else:
            _fused_dx_parity[key] = True


def warm_packed_lora_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    branch_counts: tuple[int, ...] = (1, 2, 3, 4),
    split3_dims: tuple[tuple[int, int, int], ...] = (),
    lora_ranks: tuple[int, ...] = (),
    fused_dx_width: int | None = None,
) -> None:
    """Compile the 1-bit multi-branch dropout (host-seed + GPU-seed), ``masked_scale_add``, fused ``dX`` masked-add
    epilogue, and optional 3-way split Triton kernels at load time so step 1 compiles nothing."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES:
        return
    x_aligned = torch.empty((32, 64), device=device, dtype=dtype)
    dx_aligned = torch.empty((32, 64), device=device, dtype=dtype)
    gpu_seed_probe = torch.ones((), device=device, dtype=torch.int64)
    for n_b in sorted(set(branch_counts)):
        if not 1 <= n_b <= _MAX_DROPOUT_BRANCHES:
            continue
        ps = [0.05] * n_b
        eff_scales = [2.0 / 0.95] * n_b
        _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=False)
        x_drop_b, bitmask_b = _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=True)
        _triton_multi_branch_dropout_fwd(x_aligned, ps, need_mask=True, gpu_seed=gpu_seed_probe)
        assert bitmask_b is not None
        _triton_multi_branch_masked_scale_add_1bit(dx_aligned, x_drop_b, bitmask_b, eff_scales)
    ranks_to_warm = tuple(sorted(set(lora_ranks))) if lora_ranks else (16,)
    if (
        fused_dx_width is not None
        and fused_dx_width > 0
        and fused_dx_width % 8 == 0
        and dtype == torch.bfloat16
        and env_flag("HALO_PACKED_LORA_FUSED_DX", True)
    ):
        _warm_fused_lora_dx(device, dtype, branch_counts, fused_dx_width)
    if sc_lora_enabled():
        for rank in ranks_to_warm:
            if not 1 <= rank <= _SC_LORA_MAX_RANK:
                continue
            for n_b in sorted(set(branch_counts)):
                if not 1 <= n_b <= _MAX_DROPOUT_BRANCHES:
                    continue
                ps = [0.05] * n_b
                scalings = [2.0] * n_b
                a_list = [torch.zeros((rank, 64), device=device, dtype=dtype) for _ in range(n_b)]
                dh_list = [torch.zeros((32, rank), device=device, dtype=dtype) for _ in range(n_b)]
                dh_cat = torch.zeros((32, n_b * rank), device=device, dtype=dtype)
                for g_seed in (None, gpu_seed_probe):
                    _, a_cat, a_t, seeds, gs = _sc_lora_group_fwd(x_aligned, a_list, ps, gpu_seed=g_seed)
                    _sc_lora_group_bwd_da(x_aligned, dh_cat, [dtype] * n_b, scalings, ps, rank, seeds, gs)
                    _sc_lora_group_bwd_dx(dx_aligned, dh_list, a_cat, a_t, scalings, ps, rank, seeds, gs)
    for d0, d1, d2 in sorted(set(split3_dims)):
        if d0 > 0 and d1 > 0 and d2 > 0:
            src = torch.empty((4, d0 + d1 + d2), device=device, dtype=dtype)
            _split_3way_contiguous_2d(src, d0, d1, d2)
