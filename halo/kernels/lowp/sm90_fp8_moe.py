"""Fast-accumulation rowwise FP8 grouped GEMMs for frozen expert projections."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_non_negative_int
from halo.kernels.lowp.sm90_fp8_lora import quantize_rowwise_fp8
from halo.kernels.lowp.weight_cache import WeightVersionCache

if TYPE_CHECKING:
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

logger = logging.getLogger(__name__)

_weight_cache = WeightVersionCache()
_cached_entry_bytes: dict[int, tuple[torch.device, int]] = {}
# Cap persistent dual-orientation FP8 cache at 18 GiB per device so 32k peak stays safely under 141 GiB.
_MAX_CACHE_BYTES = 18 * (1024**3)
_probe_results: dict[torch.device, bool] = {}
_active_experts: ContextVar[dict[int, FrozenExpertFp8] | None] = ContextVar("fp8_frozen_experts", default=None)


def sm90_fp8_moe_enabled() -> bool:
    return env_flag("HALO_SM90_FP8_MOE", default=False)


def meets_wave_occupancy_gate(rows: int) -> bool:
    return rows > 0 and rows >= env_non_negative_int("HALO_SM90_FP8_MOE_MIN_TOKENS", 8192)


def eligible_projections(layer_idx: int | None, num_layers: int | None) -> tuple[bool, bool]:
    if layer_idx is None or num_layers is None:
        return False, False
    return (
        env_non_negative_int("HALO_SM90_FP8_MOE_FC1_KEEP_FIRST", 2)
        <= layer_idx
        < num_layers - env_non_negative_int("HALO_SM90_FP8_MOE_FC1_KEEP_LAST", 2),
        env_non_negative_int("HALO_SM90_FP8_MOE_FC2_KEEP_FIRST", 6)
        <= layer_idx
        < num_layers - env_non_negative_int("HALO_SM90_FP8_MOE_FC2_KEEP_LAST", 6),
    )


def supports_sm90_fp8_moe(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        dtype == torch.bfloat16
        and device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.is_available()
        and hasattr(torch, "_scaled_grouped_mm")
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


def _tensor_version(tensor: torch.Tensor) -> tuple:
    return (id(tensor), tensor._version, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.device, tensor.dtype)


def _quantize_experts(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a column-major grouped RHS and one scale per output channel."""
    experts, out_features, in_features = weight.shape
    if weight.is_contiguous():
        q, scale = quantize_rowwise_fp8(weight.flatten(0, 1))
        return q.view(experts, out_features, in_features).transpose(1, 2), scale.view(experts, out_features)
    q = torch.empty(weight.shape, device=weight.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(weight.shape[:2], device=weight.device, dtype=torch.float32)
    for index, matrix in enumerate(weight.unbind()):
        values, scale = quantize_rowwise_fp8(matrix)
        q[index].copy_(values)
        scales[index].copy_(scale.squeeze(-1))
    return q.transpose(1, 2), scales


@dataclass(frozen=True)
class FrozenExpertFp8:
    forward_rhs: tuple[torch.Tensor, torch.Tensor]
    backward_rhs: tuple[torch.Tensor, torch.Tensor]

    def project(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], offs: torch.Tensor, *, backward: bool = False
    ) -> torch.Tensor:
        a, scale_a = quantize_rowwise_fp8(x) if isinstance(x, torch.Tensor) else x
        b, scale_b = self.backward_rhs if backward else self.forward_rhs
        return torch._scaled_grouped_mm(
            a, b, scale_a.flatten(), scale_b, offs=offs, out_dtype=torch.bfloat16, use_fast_accum=True
        )


@torch.no_grad()
def probe_sm90_fp8_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Check ragged and empty groups once per device, never starting a probe in capture."""
    if not supports_sm90_fp8_moe(device, dtype):
        return False
    device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
    if device in _probe_results:
        return _probe_results[device]
    if torch.cuda.is_current_stream_capturing():
        return False
    passed = False
    try:
        generator = torch.Generator(device=device).manual_seed(37)
        a = torch.randn(64, 128, device=device, dtype=dtype, generator=generator)
        w = torch.randn(3, 128, 128, device=device, dtype=dtype, generator=generator)
        offs = torch.tensor([17, 17, 64], device=device, dtype=torch.int32)
        weights = FrozenExpertFp8(_quantize_experts(w), _quantize_experts(w.transpose(1, 2)))
        for backward in (False, True):
            rhs = w if backward else w.transpose(1, 2)
            expected = torch.cat((a[:17].float() @ rhs[0].float(), a[17:].float() @ rhs[2].float()))
            error = ((weights.project(a, offs, backward=backward).float() - expected).norm() / expected.norm()).item()
            if not error <= 0.06:
                logger.warning("Frozen expert FP8 parity probe failed on %s: relative error %.4f", device, error)
                break
        else:
            passed = True
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        logger.warning("Frozen expert FP8 parity probe rejected %s: %s", device, exc)
    _probe_results[device] = passed
    return passed


@torch.no_grad()
def resolve_frozen_expert_fp8(
    weight: torch.Tensor | None, bank: FrozenExpertBank | None, dtype: torch.dtype
) -> FrozenExpertFp8 | None:
    """Reuse a frozen projection's two FP8 orientations or prepare them outside capture."""
    source = bank.data if bank is not None else weight
    if source is None or source.ndim != 3 or source.requires_grad or not supports_sm90_fp8_moe(source.device, dtype):
        return None
    if bank is None and (weight.dtype != dtype or hasattr(weight, "to_local")):
        return None
    dims = (bank.in_features, bank.out_features) if bank is not None else weight.shape[1:]
    if not all(dim > 0 and dim % 16 == 0 for dim in dims):
        return None
    parts = (
        (source,)
        if bank is None
        else tuple(part for part in (bank.data, bank.scales, bank.global_scale) if part is not None)
    )
    if any(part.is_inference() for part in parts):
        return None
    fingerprint = (None if bank is None else bank.quant_format, *map(_tensor_version, parts))
    cached = cast("FrozenExpertFp8 | None", _weight_cache.get(source, fingerprint))
    if cached is not None or torch.cuda.is_current_stream_capturing():
        return cached
    if not probe_sm90_fp8_grouped_mm(source.device, dtype):
        return None
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if source.device.type == "cuda" and source.device.index is None
        else source.device
    )
    entry_bytes = 2 * source.shape[0] * dims[0] * dims[1] + 4 * source.shape[0] * (dims[0] + dims[1])
    prev = _cached_entry_bytes.get(id(source))
    used_bytes = sum(n for dev, n in _cached_entry_bytes.values() if dev == device) - (
        prev[1] if prev is not None and prev[0] == device else 0
    )
    if used_bytes + entry_bytes > _MAX_CACHE_BYTES:
        return None

    linear_weight = bank.dequantize_linear() if bank is not None else weight.transpose(1, 2)
    packed = FrozenExpertFp8(_quantize_experts(linear_weight), _quantize_experts(linear_weight.transpose(1, 2)))
    # Warm the real projection widths and expert count before the first routed call.
    offs = torch.arange(1, source.shape[0] + 1, device=source.device, dtype=torch.int32)
    for backward, width in zip((False, True), dims, strict=True):
        rows = torch.zeros((source.shape[0], width), device=source.device, dtype=dtype)
        packed.project(rows, offs, backward=backward)
    _weight_cache.put(source, fingerprint, packed)
    _cached_entry_bytes[id(source)] = (device, entry_bytes)
    return packed


class _FrozenExpertFp8Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, offs: torch.Tensor, packed: FrozenExpertFp8) -> torch.Tensor:
        ctx.save_for_backward(offs)
        ctx.packed = packed
        return packed.project(x, offs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (offs,) = ctx.saved_tensors
        return ctx.packed.project(grad, offs, backward=True), None, None


def run_with_fp8_experts(
    mlp: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, weights: dict[int, FrozenExpertFp8]
) -> torch.Tensor:
    """Scope prepared FP8 weights to the regular grouped path, leaving its adapters unchanged."""
    token = _active_experts.set(weights)
    try:
        return mlp(x)
    finally:
        _active_experts.reset(token)


def try_fp8_expert_projection(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor | None:
    weights = _active_experts.get()
    if weights and offs is not None and x.ndim == 2 and x.dtype == torch.bfloat16 and not weight.requires_grad:
        packed = weights.get(id(weight))
        if packed is not None and meets_wave_occupancy_gate(x.shape[0]):
            return _FrozenExpertFp8Projection.apply(x, offs, packed)
    return None
