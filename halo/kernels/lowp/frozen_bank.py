"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.grouped_mm import grouped_mm_grads, grouped_mm_varlen_m
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.sm90_fp8_moe import try_fp8_expert_projection
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()
# Per-CUDA-device total memory in bytes, cached once to avoid repeated device property queries.
_total_mem_by_device: dict[int, int] = {}
# Minimum VRAM reserve kept free before caching a recompute weight for its immediate backward.
_RECOMPUTE_CACHE_MIN_HEADROOM_BYTES = 8 << 30
_RECOMPUTE_CACHE_HEADROOM_FRACTION = 0.12
_RECOMPUTE_EPHEMERAL_OBSERVER: Callable[[int], None] | None = None


def set_recompute_ephemeral_observer(observer: Callable[[int], None] | None) -> None:
    """Register a lightweight observer notified when recompute attaches an ephemeral weight cache."""
    global _RECOMPUTE_EPHEMERAL_OBSERVER
    _RECOMPUTE_EPHEMERAL_OBSERVER = observer


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 scale per expert, ``[E]``, or per expert and row group, ``[E, G]``, which
    splits each expert's ``N`` rows into ``G`` equal groups in order (a fused gate/up's two halves)."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "mxfp8":
            global_ok, expected_global = actual_global is None, "none"
        else:
            global_ok = (
                actual_global is not None
                and actual_global[:1] == (self.num_experts,)
                and (
                    len(actual_global) == 1
                    or (len(actual_global) == 2 and actual_global[1] > 0 and self.out_features % actual_global[1] == 0)
                )
            )
            expected_global = f"[{self.num_experts}] or [{self.num_experts}, G] with G dividing {self.out_features}"
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(
        self,
        start: int = 0,
        end: int | None = None,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``. When ``offs`` is provided on the fused CUDA path for a
        full bank slice, experts with zero routed tokens are skipped in-kernel."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                active_offs = offs if (offs is not None and start == 0 and end == self.num_experts) else None
                return dequantize_bank_triton(
                    self.data[start:end],
                    self.scales[start:end],
                    global_scale,
                    self.quant_format,
                    offs=active_offs,
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self._row_global_scale(lo, hi),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out

    def _row_global_scale(self, start: int, end: int) -> torch.Tensor:
        """Experts ``[start, end)``'s global scale per output row, ``[E, N, 1]``, as the eager dequant broadcasts it."""
        scale = self.global_scale[start:end].reshape(end - start, -1, 1)
        return scale.repeat_interleave(self.out_features // scale.shape[1], dim=1)


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant (both dense and active-expert ``offs`` variants) on one expert of each format and
    ``K`` among ``banks``, as a kernel's first launch compiles it. A bank on the eager path launches nothing."""
    warmed = set()
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)
            global_scale = None if bank.global_scale is None else bank.global_scale[:1]
            one_off = torch.ones((1,), dtype=torch.int32, device=bank.data.device)
            dequantize_bank_triton(bank.data[:1], bank.scales[:1], global_scale, bank.quant_format, offs=one_off)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts. An NVFP4 bank's global scale
    is the stored one, divided by the slot's denominator where the release stores one."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            global_scale = experts._buffers[slot.global_scale][rows].float()
            if slot.global_denominator is not None:
                global_scale = global_scale / experts._buffers[slot.global_denominator].float()
            global_scale = global_scale.contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def _device_total_memory(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = _total_mem_by_device.get(index)
    if total is None:
        total = int(torch.cuda.get_device_properties(index).total_memory)
        _total_mem_by_device[index] = total
    return total


def _has_recompute_cache_headroom(device: torch.device, weight_nbytes: int, sibling_nbytes: int | None = None) -> bool:
    """Host-only allocator check (no CUDA sync) guarding the recompute-to-backward weight cache. Uses live
    ``memory_allocated`` (which already includes this ``weight``) plus ``sibling_nbytes`` (defaulting to
    ``weight_nbytes`` for a following sibling projection; ``0`` for the final ``down_proj``) so sticky peak
    ``memory_reserved`` never permanently disables caching under ``batch: max``."""
    total_mem = _device_total_memory(device)
    headroom = max(_RECOMPUTE_CACHE_MIN_HEADROOM_BYTES, int(total_mem * _RECOMPUTE_CACHE_HEADROOM_FRACTION))
    margin = weight_nbytes if sibling_nbytes is None else sibling_nbytes
    return torch.cuda.memory_allocated(device) + margin + headroom < total_mem


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        offs: torch.Tensor | None,
        bank: FrozenExpertBank,
        in_recompute: bool,
        sibling_nbytes: int | None,
    ) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        weight_raw = (
            bank.dequantize_linear(offs=offs)
            if (offs is not None and supports_fused_dequant(bank.data, bank.in_features))
            else bank.dequantize_linear()
        )
        weight = weight_raw.to(mat_a.dtype).transpose(1, 2)
        # 0-byte tag carries identical metadata across forward and recompute (avoiding non-reentrant CheckpointError)
        # while attaching the recomputed weight so both reentrant and non-reentrant backward reuse and auto-free it.
        recompute_tag = mat_a.new_empty(0, dtype=torch.uint8)
        effective_sibling = (
            0
            if sibling_nbytes is None and bank.global_scale is not None and bank.global_scale.ndim == 1
            else sibling_nbytes
        )
        if in_recompute and _has_recompute_cache_headroom(mat_a.device, weight.nbytes, effective_sibling):
            recompute_tag._recompute_weight = weight
            if _RECOMPUTE_EPHEMERAL_OBSERVER is not None:
                _RECOMPUTE_EPHEMERAL_OBSERVER(weight.nbytes)
        ctx.save_for_backward(offs, recompute_tag)
        if offs is not None and mat_a.ndim == 2 and weight.ndim == 3:
            return grouped_mm_varlen_m(mat_a, weight, offs)
        return F.grouped_mm(mat_a, weight, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        offs, recompute_tag = ctx.saved_tensors
        cached_weight = getattr(recompute_tag, "_recompute_weight", None)
        if cached_weight is not None:
            recompute_tag._recompute_weight = None
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        if cached_weight is not None and cached_weight.dtype == grad_output.dtype:
            weight = cached_weight
        else:
            weight_raw = (
                ctx.bank.dequantize_linear(offs=offs)
                if (offs is not None and supports_fused_dequant(ctx.bank.data, ctx.bank.in_features))
                else ctx.bank.dequantize_linear()
            )
            weight = weight_raw.to(grad_output.dtype).transpose(1, 2)
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        return grad_a, None, None, None, None


def frozen_bank_grouped_mm(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    sibling_nbytes: int | None = None,
) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    fp8 = try_fp8_expert_projection(mat_a, bank.data, offs)
    if fp8 is not None:
        return fp8
    # Checked outside ``Function.forward`` because autograd disables grad mode inside ``forward``.
    in_recompute = (
        torch.is_grad_enabled() and mat_a.requires_grad and mat_a.is_cuda and torch._C._current_graph_task_id() != -1
    )
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank, in_recompute, sibling_nbytes)
