"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import ctypes
import functools
import logging
import math
import os
import struct
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.env import env_flag
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    _SR_SEED_MASK,
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# The static rows precede the seed and grad offsets, so a reusable slot can copy only the dynamic suffix.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_P = tl.constexpr(2)
_ROW_EA = tl.constexpr(3)
_ROW_EASQ = tl.constexpr(4)
_ROW_SEED = tl.constexpr(5)
_ROW_GRAD = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_GRAD.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# H100/H200, B200 and B300, where the multi-tensor launch packs up to 256 tensors per kernel. Elsewhere each launch
# steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 32
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_VAL = 16
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_PER_PROGRAM = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_FP32_FUSED_GRAD_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_PACK_F32 = struct.Struct("=f").pack
# Reusable per-device ring of pinned+device staging buffers eliminating per-step cudaHostAlloc/cudaFreeHost stalls.
# Sized to 128 so step-boundary layer-pipelined expert updates (up to 40+ layers × 2+ steps) never wrap and stall.
_STAGING_POOL_SLOTS = 128
_STAGING_ALIGN_BYTES = 16
_PIPE_MIN_FREE_VRAM_BYTES = 20 * (1 << 30)
_inv_divisor_scalars: dict[tuple[torch.device, float], Tensor] = {}
_device_total_memory: dict[int, int] = {}
_pipelined_opt_streams: dict[int, torch.cuda.Stream] = {}


def step_pipelined_expert_adamw_enabled() -> bool:
    """Opt-out switch for step-boundary layer-pipelined local EP expert AdamW overlap."""
    raw = os.environ.get("HALO_STEP_PIPE_EXPERT_ADAMW", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def adamw_cuda_graph_enabled() -> bool:
    """Opt-out switch for single-GPU static CUDA Graph capture of fused AdamWBF16 launches."""
    raw = os.environ.get("HALO_ADAMW_CUDA_GRAPH", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _cached_total_cuda_memory(device: torch.device) -> int:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _device_total_memory.get(dev_idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(dev_idx).total_memory)
        _device_total_memory[dev_idx] = total
    return total


def _get_pipelined_opt_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _pipelined_opt_streams.get(dev_idx)
    if stream is None:
        try:
            low_pri, _ = torch.cuda.Stream.priority_range()
            stream = torch.cuda.Stream(device=dev_idx, priority=low_pri)
        except Exception:
            stream = torch.cuda.Stream(device=dev_idx)
        _pipelined_opt_streams[dev_idx] = stream
    return stream


def _fast_to_local(tensor: Tensor) -> Tensor:
    """Fast local-shard unwrap avoiding ``isinstance(..., DTensor)`` ABC overhead on plain tensors and exact DTensors."""
    tp = type(tensor)
    if tp in _PLAIN_TENSOR_TYPES:
        return tensor
    if tp is DTensor:
        return tensor._local_tensor
    return to_local(tensor)


def _inv_divisor_scalar(device: torch.device, divisor: float) -> Tensor:
    key = (device, divisor)
    scalar = _inv_divisor_scalars.get(key)
    if scalar is None:
        scalar = torch.tensor(1.0 / divisor, dtype=torch.float32, device=device)
        _inv_divisor_scalars[key] = scalar
    return scalar


def _staging_byte_layout(num_tensors: int) -> tuple[int, int, int]:
    idx_bytes = _INDEX_ROWS * num_tensors * 8
    hp_off = ((idx_bytes + _STAGING_ALIGN_BYTES - 1) // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
    hp_end = hp_off + _HPARAM_ROWS * num_tensors * 4
    return idx_bytes, hp_off, hp_end


class _LaunchStagingSlot:
    """One reusable packed pinned+device staging buffer (index + 16B-aligned hparams) guarded by a CUDA event."""

    __slots__ = ("capacity", "dev_raw", "event", "packed_source", "pinned_raw", "used")

    def __init__(self, device: torch.device, capacity: int):
        self.capacity = capacity
        _, _, total_bytes = _staging_byte_layout(capacity)
        self.pinned_raw = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
        self.dev_raw = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        self.event = torch.cuda.Event()
        self.packed_source: Tensor | None = None
        self.used = False


class _LaunchStagingPool:
    """Per-device ring of :class:`_LaunchStagingSlot` instances avoiding per-step ``pin_memory()`` stalls."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_LaunchStagingSlot] = []
        self._cursor = 0

    def acquire(self, num_tensors: int, packed_source: Tensor | None = None) -> _LaunchStagingSlot:
        needed = max(_MAX_TENSORS_PER_LAUNCH, num_tensors)
        # Reuse any already-completed slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N while backward drains on GPU.
        n_slots = len(self._slots)
        free_idx = None
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if free_idx is not None and slot.packed_source is not packed_source:
                continue
            if not slot.used or slot.event.query():
                if packed_source is None or slot.packed_source is packed_source:
                    free_idx = idx
                    break
                if free_idx is None:
                    free_idx = idx
        if free_idx is not None:
            self._cursor = (free_idx + 1) % n_slots
            slot = self._slots[free_idx]
            if slot.capacity < needed:
                slot = _LaunchStagingSlot(self._device, needed)
                self._slots[free_idx] = slot
            return slot
        if n_slots < _STAGING_POOL_SLOTS:
            slot = _LaunchStagingSlot(self._device, needed)
            self._slots.append(slot)
            self._cursor = 0
            return slot
        idx = self._cursor
        slot = self._slots[idx]
        self._cursor = (idx + 1) % n_slots
        if slot.used and not slot.event.query():
            slot.event.synchronize()
        if slot.capacity < needed:
            slot = _LaunchStagingSlot(self._device, needed)
            self._slots[idx] = slot
        return slot


_staging_pools: dict[torch.device, _LaunchStagingPool] = {}


@functools.lru_cache(maxsize=16384)
def _cached_sr_param_index(name: str) -> int:
    return sr_param_index(name)


def _stage_launch_tables(
    device: torch.device,
    index: Tensor,
    hparams: Tensor,
    *,
    packed: Tensor | None = None,
) -> tuple[Tensor, Tensor, _LaunchStagingSlot | None]:
    """Transfer launch tables via reusable pinned+device buffers on CUDA (zero per-step ``cudaHostAlloc`` stalls),
    falling back to ``pin_memory().to(...)`` off CUDA for host tests."""
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return (
            index.pin_memory().to(device, non_blocking=True),
            hparams.pin_memory().to(device, non_blocking=True),
            None,
        )
    pool = _staging_pools.get(device)
    if pool is None:
        pool = _LaunchStagingPool(device)
        _staging_pools[device] = pool
    k = index.shape[1]
    idx_bytes, hp_off, hp_end = _staging_byte_layout(k)
    has_packed = packed is not None and packed.dtype == torch.uint8 and packed.numel() == hp_end
    source = packed if has_packed and env_flag("HALO_ADAMW_STABLE_LAUNCH_PLAN") else None
    slot = pool.acquire(k, source)
    copy_start = _ROW_SEED.value * k * 8 if source is not None and slot.packed_source is source else 0
    if has_packed:
        slot.pinned_raw[copy_start:hp_end].copy_(packed[copy_start:] if copy_start else packed)
    else:
        slot.pinned_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, k).copy_(index)
        slot.pinned_raw[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, k).copy_(hparams)
    slot.dev_raw.record_stream(torch.cuda.current_stream(device))
    slot.dev_raw[copy_start:hp_end].copy_(slot.pinned_raw[copy_start:hp_end], non_blocking=True)
    slot.packed_source = source
    dev_index = slot.dev_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, k)
    dev_hparams = slot.dev_raw[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, k)
    return dev_index, dev_hparams, slot


def _finish_staging_slot(slot: _LaunchStagingSlot | None, device: torch.device) -> None:
    if slot is not None:
        slot.event.record(torch.cuda.current_stream(device))
        slot.used = True


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused multi-tensor AdamW step for fp32 params matching CUDA ATen's IEEE rounding and op order bit for bit:
    ``sqrt_rn``, ``div_rn``, float64-derived reciprocal bias correction in ``_ROW_BC2_SQRT``, explicit ``fma`` for
    moments and ``addcdiv``, and ``enable_fp_fusion=False`` so ``grad * scale``, weight decay and ``+ eps`` stay
    unfused."""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask, eviction_policy="evict_first")
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, eviction_policy="evict_first")
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask, eviction_policy="evict_first")
        easq = tl.load(easq_base + easq_off + offsets, mask=mask, eviction_policy="evict_first")

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)
        tl.store(ea_base + ea_off + offsets, ea, mask=mask, eviction_policy="evict_first")
        tl.store(easq_base + easq_off + offsets, easq, mask=mask, eviction_policy="evict_first")

        p = p * wd_factor
        denom = tl.sqrt_rn(easq) * inv_bc2_sqrt + eps
        p = tl.fma(-step_size, tl.div_rn(ea, denom), p)
        tl.store(p_base + p_off + offsets, p, mask=mask, eviction_policy="evict_first")


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = float(group["lr"])
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor, name: str, state: dict, group: dict, *, hparams: tuple[float, ...] | None = None
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, _cached_sr_param_index(name))[0]
    if hparams is None:
        beta1, beta2 = group["betas"]
        hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _can_fuse_fp32(p: Tensor, state: dict) -> bool:
    """Whether an fp32 CUDA parameter and its local grad/moments satisfy the fused kernel's contiguous layout."""
    if p.dtype != torch.float32:
        return False
    local_p, local_g = to_local(p), to_local(p.grad)
    local_ea, local_easq = to_local(state["exp_avg"]), to_local(state["exp_avg_sq"])
    if local_ea.dtype != torch.float32 or local_easq.dtype != torch.float32:
        return False
    if local_g.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if local_g.ndim == 0 and local_g.dtype != torch.float32:
        return False
    n = local_p.numel()
    return all(
        t.is_contiguous() and t.numel() == n and t.device == local_p.device
        for t in (local_p, local_g, local_ea, local_easq)
    )


_supports_fp32_fuse = _can_fuse_fp32


def _fused_fp32_update(
    p: Tensor, state: dict, group: dict, *, hparams: tuple[float, ...] | None = None
) -> _FusedUpdate:
    """Per-tensor record for ``_adam_fp32_kernel``; stores ``1.0 / bc2_sqrt`` from float64 in ``_ROW_BC2_SQRT`` to
    match CUDA ATen's scalar-division reciprocal."""
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    if hparams is None:
        beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
        hparams = (beta1, beta2, step_size, 1.0 / bc2_sqrt, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, 0, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    first_hparams = updates[0].hparams
    if all(update.hparams == first_hparams for update in updates):
        hparams = (
            torch.tensor(first_hparams, dtype=torch.float32)
            .unsqueeze(1)
            .expand(_HPARAM_ROWS, len(updates))
            .contiguous()
        )
    else:
        hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


def _launch_fused_fp32(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    # Leave maxnreg unset: fp32 vectors hold twice the live state of bf16, and a 32-reg cap would spill to local mem.
    _adam_fp32_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        enable_fp_fusion=False,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _launch_operand_layout(tensor: Tensor) -> tuple:
    return tensor.device, tensor.dtype, tensor.numel(), tensor.is_contiguous()


class _StaticChunkLayout:
    """Cached static host packed index/hparam layout for one multi-tensor chunk across steady-state steps.

    Weights (``p``) and optimizer moments (``exp_avg``, ``exp_avg_sq``) retain fixed addresses and sizes across steps,
    so steady-state steps pack only per-step ``grad`` element offsets, Philox seeds, and scalar hparams directly into
    a ``bytearray``-backed buffer. Opt-in reuse skips packing unchanged dynamic rows.
    """

    __slots__ = (
        "_buf",
        "_grad_byte_off",
        "_hp_byte_off",
        "_hp_row_bytes",
        "_pack_row_i64",
        "_seed_byte_off",
        "ea_ptrs",
        "easq_ptrs",
        "grad_elem_size",
        "hparams",
        "index",
        "last_grad_ptrs",
        "last_hp0",
        "last_seeds",
        "num_programs",
        "numels",
        "operand_layouts",
        "p_ptrs",
        "packed",
        "param_ids",
    )

    def __init__(
        self,
        updates: Sequence[_FusedUpdate],
        index: Tensor,
        hparams: Tensor,
        num_programs: int,
    ) -> None:
        n_tensors = len(updates)
        idx_bytes, hp_off, hp_end = _staging_byte_layout(n_tensors)
        buf = bytearray(hp_end)
        packed = torch.frombuffer(buf, dtype=torch.uint8)
        idx_view = packed[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, n_tensors)
        hp_view = packed[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, n_tensors)
        idx_view.copy_(index)
        hp_view.copy_(hparams)

        self._buf = buf
        self._pack_row_i64 = struct.Struct(f"={n_tensors}q").pack_into
        self._seed_byte_off = _ROW_SEED.value * n_tensors * 8
        self._grad_byte_off = _ROW_GRAD.value * n_tensors * 8
        self._hp_byte_off = hp_off
        self._hp_row_bytes = n_tensors * 4
        self.packed = packed
        self.index = idx_view
        self.hparams = hp_view

        self.param_ids = tuple(id(u.param) for u in updates)
        self.p_ptrs = tuple(u.tensors[0].data_ptr() for u in updates)
        self.ea_ptrs = tuple(u.tensors[2].data_ptr() for u in updates)
        self.easq_ptrs = tuple(u.tensors[3].data_ptr() for u in updates)
        self.numels = tuple(u.tensors[0].numel() for u in updates)
        self.grad_elem_size = updates[0].tensors[1].element_size()
        self.num_programs = num_programs
        hp0 = updates[0].hparams
        self.last_hp0 = hp0 if all(u.hparams is hp0 for u in updates) else None
        self.operand_layouts = None
        if env_flag("HALO_ADAMW_STABLE_LAUNCH_PLAN"):
            self.operand_layouts = tuple(tuple(map(_launch_operand_layout, u.tensors)) for u in updates)
        self.last_grad_ptrs = [u.tensors[1].data_ptr() for u in updates] if self.operand_layouts is not None else None
        self.last_seeds = index[_ROW_SEED.value].tolist() if self.operand_layouts is not None else None

    def try_refresh(self, updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int, Tensor] | None:
        n_tensors = len(updates)
        if n_tensors != len(self.param_ids):
            return None
        p_ptrs = self.p_ptrs
        ea_ptrs = self.ea_ptrs
        easq_ptrs = self.easq_ptrs
        numels = self.numels
        param_ids = self.param_ids
        operand_layouts = self.operand_layouts
        sg = self.grad_elem_size
        grad_ptrs = [0] * n_tensors
        seeds = [0] * n_tensors
        for i, u in enumerate(updates):
            if id(u.param) != param_ids[i]:
                return None
            tp, tg, tea, teasq = u.tensors
            if tp.data_ptr() != p_ptrs[i] or tea.data_ptr() != ea_ptrs[i] or teasq.data_ptr() != easq_ptrs[i]:
                return None
            if operand_layouts is None:
                n = numels[i]
                if tp.numel() != n or tg.numel() != n or not tg.is_contiguous():
                    return None
            elif tuple(map(_launch_operand_layout, u.tensors)) != operand_layouts[i]:
                return None
            grad_ptrs[i] = tg.data_ptr()
            seeds[i] = u.seed

        grad_offs = None
        if grad_ptrs != self.last_grad_ptrs:
            bg = grad_ptrs[0]
            grad_offs = []
            for ptr in grad_ptrs:
                offset, remainder = divmod(ptr - bg, sg)
                if remainder:
                    return None
                grad_offs.append(offset)

        buf = self._buf
        pack_row = self._pack_row_i64
        if seeds != self.last_seeds:
            pack_row(buf, self._seed_byte_off, *seeds)
            if operand_layouts is not None:
                self.last_seeds = seeds
        if grad_offs is not None:
            pack_row(buf, self._grad_byte_off, *grad_offs)
            if operand_layouts is not None:
                self.last_grad_ptrs = grad_ptrs
        hp0 = updates[0].hparams
        if all(u.hparams is hp0 for u in updates):
            if self.last_hp0 != hp0:
                h_off = self._hp_byte_off
                row_bytes = self._hp_row_bytes
                pack_f32 = _PACK_F32
                for r, val in enumerate(hp0):
                    if operand_layouts is not None and self.last_hp0 is not None:
                        prev = self.last_hp0[r]
                        if val == prev and (val != 0.0 or math.copysign(1.0, val) == math.copysign(1.0, prev)):
                            continue
                    b = h_off + r * row_bytes
                    buf[b : b + row_bytes] = pack_f32(val) * n_tensors
                self.last_hp0 = hp0
        else:
            self.hparams.copy_(
                torch.tensor(list(zip(*(u.hparams for u in updates), strict=True)), dtype=torch.float32)
            )
            self.last_hp0 = None
        return self.index, self.hparams, self.num_programs, self.packed


def _resolve_chunk_tables_packed(
    updates: Sequence[_FusedUpdate],
    layout_cache: dict[tuple, _StaticChunkLayout] | None,
    cache_key: tuple | None,
    device: torch.device,
) -> tuple[Tensor, Tensor, int, Tensor | None]:
    if layout_cache is not None and cache_key is not None:
        cached = layout_cache.get(cache_key)
        if cached is not None:
            refreshed = cached.try_refresh(updates)
            if refreshed is not None:
                index, hparams, num_programs, packed = refreshed
                if device.type != "cuda":
                    return index.clone(), hparams.clone(), num_programs, None
                return index, hparams, num_programs, packed
        index, hparams, num_programs = _launch_tables(updates)
        layout = _StaticChunkLayout(updates, index, hparams, num_programs)
        layout_cache[cache_key] = layout
        if device.type != "cuda":
            return layout.index.clone(), layout.hparams.clone(), num_programs, None
        return layout.index, layout.hparams, num_programs, layout.packed
    index, hparams, num_programs = _launch_tables(updates)
    return index, hparams, num_programs, None


def _resolve_chunk_tables(
    updates: Sequence[_FusedUpdate],
    layout_cache: dict[tuple, _StaticChunkLayout] | None,
    cache_key: tuple | None,
    device: torch.device,
) -> tuple[Tensor, Tensor, int]:
    index, hparams, num_programs, _ = _resolve_chunk_tables_packed(updates, layout_cache, cache_key, device)
    return index, hparams, num_programs


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    *,
    layout_cache: dict[tuple, _StaticChunkLayout] | None = None,
    cache_key: tuple | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    index, hparams, num_programs, packed = _resolve_chunk_tables_packed(updates, layout_cache, cache_key, device)
    dev_index, dev_hparams, slot = _stage_launch_tables(device, index, hparams, packed=packed)
    try:
        _launch_fused(updates, dev_index, dev_hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))
    finally:
        _finish_staging_slot(slot, device)


def _fused_adam_fp32_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    *,
    layout_cache: dict[tuple, _StaticChunkLayout] | None = None,
    cache_key: tuple | None = None,
) -> None:
    """Step non-empty fp32 ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one launch."""
    device = updates[0].tensors[0].device
    index, hparams, num_programs, packed = _resolve_chunk_tables_packed(updates, layout_cache, cache_key, device)
    dev_index, dev_hparams, slot = _stage_launch_tables(device, index, hparams, packed=packed)
    try:
        _launch_fused_fp32(
            updates, dev_index, dev_hparams, num_programs, grad_scale, skip, _tensors_per_launch(device)
        )
    finally:
        _finish_staging_slot(slot, device)


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


_CAPTURED_PINNED_RING = 4


class _CapturedAdamChunk:
    """Dedicated pinned host ring + device table buffers and zero-alloc ctypes packers for one chunk inside a
    captured AdamW CUDA Graph."""

    __slots__ = (
        "cache_key",
        "dev_hp_bytes",
        "dev_raw",
        "dev_seed_bytes",
        "device",
        "grad_ptrs",
        "group_indices",
        "has_scale",
        "has_skip",
        "hp_bytes",
        "hp_end",
        "hp_off",
        "hp_row_bytes",
        "is_bf16",
        "kind",
        "launch_key",
        "n_tensors",
        "pack_seeds",
        "param_ids",
        "param_indices",
        "pinned_bufs",
        "pinned_events",
        "pinned_ring",
        "ring_idx",
        "seed_byte_off",
        "seed_bytes",
        "states",
        "static_scale",
        "static_skip",
        "uniform_group",
    )

    def __init__(
        self,
        *,
        kind: str,
        launch_key: tuple,
        cache_key: tuple,
        updates: Sequence[_FusedUpdate],
        device: torch.device,
        eff_scale: Tensor | None,
        skip: Tensor | None,
        group_indices: tuple[int, ...] = (),
        states: tuple[dict[str, Any], ...] = (),
        param_indices: tuple[int, ...] = (),
        shared_static_scale: Tensor | None = None,
        shared_static_skip: Tensor | None = None,
    ) -> None:
        n_tensors = len(updates)
        idx_bytes, hp_off, hp_end = _staging_byte_layout(n_tensors)
        use_pin = device.type == "cuda"
        self.kind = kind
        self.is_bf16 = kind == "bf16"
        self.launch_key = launch_key
        self.cache_key = cache_key
        self.device = device
        self.n_tensors = n_tensors
        self.hp_off = hp_off
        self.hp_end = hp_end
        self.hp_bytes = hp_end - hp_off
        self.hp_row_bytes = n_tensors * 4
        self.seed_byte_off = _ROW_SEED.value * n_tensors * 8
        self.seed_bytes = n_tensors * 8
        self.pack_seeds = struct.Struct(f"={n_tensors}q").pack_into
        self.pinned_ring = tuple(
            torch.empty(hp_end, dtype=torch.uint8, pin_memory=use_pin) for _ in range(_CAPTURED_PINNED_RING)
        )
        buf_type = ctypes.c_char * hp_end
        self.pinned_bufs = tuple(memoryview(buf_type.from_address(t.data_ptr())).cast("B") for t in self.pinned_ring)
        self.pinned_events: list[Any] = [None] * _CAPTURED_PINNED_RING
        self.ring_idx = 0
        self.dev_raw = torch.empty(hp_end, dtype=torch.uint8, device=device)
        self.dev_seed_bytes = self.dev_raw[self.seed_byte_off : self.seed_byte_off + self.seed_bytes]
        self.dev_hp_bytes = self.dev_raw[hp_off:hp_end]
        self.param_ids = tuple(id(u.param) for u in updates)
        self.grad_ptrs = tuple(u.tensors[1].data_ptr() for u in updates)
        self.group_indices = group_indices
        self.uniform_group = (
            group_indices[0] if (group_indices and all(g == group_indices[0] for g in group_indices)) else -1
        )
        self.states = states
        self.param_indices = param_indices
        self.has_scale = eff_scale is not None
        self.has_skip = skip is not None
        self.static_scale = (
            shared_static_scale
            if shared_static_scale is not None
            else (torch.empty((), device=device, dtype=torch.float32) if eff_scale is not None else None)
        )
        self.static_skip = (
            shared_static_skip
            if shared_static_skip is not None
            else (torch.empty((), device=device, dtype=torch.bool) if skip is not None else None)
        )
        del idx_bytes

    def matches(
        self,
        kind: str,
        launch_key: tuple,
        cache_key: tuple,
        updates: Sequence[_FusedUpdate],
        eff_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        if (
            self.kind != kind
            or self.launch_key != launch_key
            or self.cache_key != cache_key
            or self.has_scale != (eff_scale is not None)
            or self.has_skip != (skip is not None)
            or len(updates) != len(self.param_ids)
        ):
            return False
        for i, u in enumerate(updates):
            if id(u.param) != self.param_ids[i] or u.tensors[1].data_ptr() != self.grad_ptrs[i]:
                return False
        return True

    def stage_to_device(
        self,
        index: Tensor,
        hparams: Tensor,
        packed: Tensor | None,
        eff_scale: Tensor | None,
        skip: Tensor | None,
    ) -> Tensor:
        """Copy full launch tables into the next free pinned-ring slot and issue the async H2D copy into ``dev_raw``."""
        slot = self.ring_idx % _CAPTURED_PINNED_RING
        self.ring_idx += 1
        prev_ev = self.pinned_events[slot]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        pinned = self.pinned_ring[slot]
        hp_end = self.hp_end
        if packed is not None and packed.dtype == torch.uint8 and packed.numel() == hp_end:
            pinned[:hp_end].copy_(packed)
        else:
            n_t = len(self.param_ids)
            idx_bytes, hp_off, _ = _staging_byte_layout(n_t)
            pinned[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, n_t).copy_(index)
            pinned[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, n_t).copy_(hparams)
        if self.device.type == "cuda":
            self.dev_raw[:hp_end].copy_(pinned[:hp_end], non_blocking=True)
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self.pinned_events[slot] = ev
        else:
            self.dev_raw[:hp_end].copy_(pinned[:hp_end])
        if self.static_scale is not None and eff_scale is not None:
            self.static_scale.copy_(eff_scale, non_blocking=True)
        if self.static_skip is not None and skip is not None:
            self.static_skip.copy_(skip, non_blocking=True)
        return pinned

    def fast_pack_dynamic_to_device(
        self,
        slot: int,
        group_scalars: list[tuple[float, float, float, float, float, float, float]],
        hp_cache: dict[tuple[bool, int, int], tuple[float, float, float, float, float, float, float, float]],
        step_mix_cache: dict[int, int],
    ) -> None:
        """Zero-allocation direct write of only dynamic hparams (8 KB) and BF16 SR seeds (2 KB) into pinned host RAM,
        followed by narrow async H2D slices (leaving the 6 static pointer-offset/numel index rows untouched on GPU)."""
        n_t = self.n_tensors
        buf = self.pinned_bufs[slot]
        pinned = self.pinned_ring[slot]
        sts = self.states
        is_bf16 = self.is_bf16
        step0 = sts[0]["step"]
        uniform_step = all(sts[i]["step"] == step0 for i in range(1, n_t))
        h_off = self.hp_off
        row_bytes = self.hp_row_bytes
        pack_f32 = _PACK_F32

        if self.uniform_group >= 0 and uniform_step:
            g0 = self.uniform_group
            ck = (is_bf16, g0, step0)
            hp0 = hp_cache.get(ck)
            if hp0 is None:
                b1, b2, lr, eps, wd_f, omb1, omb2 = group_scalars[g0]
                bc2_s = math.sqrt(1.0 - b2**step0)
                hp0 = (
                    b1,
                    b2,
                    lr / (1.0 - b1**step0),
                    bc2_s if is_bf16 else (1.0 / bc2_s),
                    eps,
                    wd_f,
                    omb1,
                    omb2,
                )
                hp_cache[ck] = hp0
            for r, val in enumerate(hp0):
                b = h_off + r * row_bytes
                buf[b : b + row_bytes] = pack_f32(val) * n_t
        else:
            g_ids = self.group_indices
            rows_packed: list[list[bytes]] = [[] for _ in range(_HPARAM_ROWS)]
            for i in range(n_t):
                gi = g_ids[i]
                sti = sts[i]["step"]
                ck = (is_bf16, gi, sti)
                hpi = hp_cache.get(ck)
                if hpi is None:
                    b1, b2, lr, eps, wd_f, omb1, omb2 = group_scalars[gi]
                    bc2_s = math.sqrt(1.0 - b2**sti)
                    hpi = (
                        b1,
                        b2,
                        lr / (1.0 - b1**sti),
                        bc2_s if is_bf16 else (1.0 / bc2_s),
                        eps,
                        wd_f,
                        omb1,
                        omb2,
                    )
                    hp_cache[ck] = hpi
                for r in range(_HPARAM_ROWS):
                    rows_packed[r].append(pack_f32(hpi[r]))
            for r in range(_HPARAM_ROWS):
                b = h_off + r * row_bytes
                buf[b : b + row_bytes] = b"".join(rows_packed[r])

        if self.device.type == "cuda":
            self.dev_hp_bytes.copy_(pinned[h_off : self.hp_end], non_blocking=True)
        else:
            self.dev_hp_bytes.copy_(pinned[h_off : self.hp_end])

        if is_bf16:
            splitmix_fn = _splitmix64
            seed_mask = _SR_SEED_MASK
            p_idxs = self.param_indices
            m64 = 0xFFFFFFFFFFFFFFFF
            c1 = 0xBF58476D1CE4E5B9
            c2 = 0x94D049BB133111EB
            if uniform_step:
                mix = step_mix_cache.get(step0)
                if mix is None:
                    mix = splitmix_fn(_SR_KEY ^ step0)
                    step_mix_cache[step0] = mix
                seeds = [0] * n_t
                for i, pidx in enumerate(p_idxs):
                    z = ((mix ^ pidx) + 0x9E3779B97F4A7C15) & m64
                    z = ((z ^ (z >> 30)) * c1) & m64
                    z = ((z ^ (z >> 27)) * c2) & m64
                    seeds[i] = (z ^ (z >> 31)) & seed_mask
            else:
                seeds = [0] * n_t
                for i in range(n_t):
                    sti = sts[i]["step"]
                    mix = step_mix_cache.get(sti)
                    if mix is None:
                        mix = splitmix_fn(_SR_KEY ^ sti)
                        step_mix_cache[sti] = mix
                    z = ((mix ^ p_idxs[i]) + 0x9E3779B97F4A7C15) & m64
                    z = ((z ^ (z >> 30)) * c1) & m64
                    z = ((z ^ (z >> 27)) * c2) & m64
                    seeds[i] = (z ^ (z >> 31)) & seed_mask
            s_off = self.seed_byte_off
            self.pack_seeds(buf, s_off, *seeds)
            if self.device.type == "cuda":
                self.dev_seed_bytes.copy_(pinned[s_off : s_off + self.seed_bytes], non_blocking=True)
            else:
                self.dev_seed_bytes.copy_(pinned[s_off : s_off + self.seed_bytes])


class _CapturedAdamGraph:
    """Single CUDA Graph replaying all fused AdamWBF16 Triton launches with a top-of-``step()`` zero-allocation fast
    path (bypassing per-parameter metadata rebuilds and copying only dynamic hparams + BF16 seeds)."""

    __slots__ = (
        "all_group_states",
        "all_params",
        "chunks",
        "device",
        "graph",
        "has_scale",
        "has_skip",
        "no_grad_params",
        "num_groups",
        "ptr_guards",
        "ring_events",
        "ring_idx",
        "static_scale",
        "static_skip",
        "total_params",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        graph: Any,
        chunks: tuple[_CapturedAdamChunk, ...],
        all_params: list[Tensor],
        all_group_states: tuple[dict[str, Any], ...],
        no_grad_params: tuple[Tensor, ...],
        ptr_guards: tuple[tuple[Tensor, dict[str, Any], Tensor, Tensor, int, int, int, int], ...],
        num_groups: int,
        total_params: int,
        static_scale: Tensor | None,
        static_skip: Tensor | None,
    ) -> None:
        self.device = device
        self.graph = graph
        self.chunks = chunks
        self.all_params = all_params
        self.all_group_states = all_group_states
        self.no_grad_params = no_grad_params
        self.ptr_guards = ptr_guards
        self.num_groups = num_groups
        self.total_params = total_params
        self.static_scale = static_scale
        self.static_skip = static_skip
        self.has_scale = static_scale is not None
        self.has_skip = static_skip is not None
        self.ring_events: list[Any] = [None] * _CAPTURED_PINNED_RING
        self.ring_idx = 0

    def matches(
        self,
        param_groups: list[dict],
        state_map: dict[Tensor, dict[str, Any]],
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        if (
            len(param_groups) != self.num_groups
            or (grad_scale is not None) != self.has_scale
            or (skip is not None) != self.has_skip
        ):
            return False
        if sum(len(g["params"]) for g in param_groups) != self.total_params:
            return False
        for p in self.no_grad_params:
            if p.grad is not None:
                return False
        for p, st, ea, easq, p_ptr, g_ptr, ea_ptr, easq_ptr in self.ptr_guards:
            g = p.grad
            if (
                g is None
                or state_map.get(p) is not st
                or p.data_ptr() != p_ptr
                or g.data_ptr() != g_ptr
                or ea.data_ptr() != ea_ptr
                or easq.data_ptr() != easq_ptr
            ):
                return False
        return True

    def fast_replay(
        self,
        param_groups: list[dict],
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> None:
        """Increment step counters, pack only dynamic hparams/seeds directly into pinned RAM, replay graph, and bump
        parameter version counters."""
        for st in self.all_group_states:
            st["step"] += 1

        slot = self.ring_idx % _CAPTURED_PINNED_RING
        self.ring_idx += 1
        prev_ev = self.ring_events[slot]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()

        group_scalars = [
            (
                grp["betas"][0],
                grp["betas"][1],
                float(grp["lr"]),
                grp["eps"],
                1.0 - float(grp["lr"]) * grp["weight_decay"],
                1.0 - grp["betas"][0],
                1.0 - grp["betas"][1],
            )
            for grp in param_groups
        ]
        hp_cache: dict[tuple[bool, int, int], tuple[float, float, float, float, float, float, float, float]] = {}
        step_mix_cache: dict[int, int] = {}

        for chunk in self.chunks:
            chunk.fast_pack_dynamic_to_device(slot, group_scalars, hp_cache, step_mix_cache)

        if (
            self.static_scale is not None
            and grad_scale is not None
            and self.static_scale.data_ptr() != grad_scale.data_ptr()
        ):
            self.static_scale.copy_(grad_scale, non_blocking=True)
        if self.static_skip is not None and skip is not None and self.static_skip.data_ptr() != skip.data_ptr():
            self.static_skip.copy_(skip, non_blocking=True)

        self.graph.replay()
        if self.device.type == "cuda":
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self.ring_events[slot] = ev
        torch.autograd.graph.increment_version(self.all_params)


def _flush_weak_opt(opt_ref: weakref.ref) -> None:
    opt = opt_ref()
    if opt is not None:
        opt.flush_pipelined_steps()


def wait_pipelined_expert_module(module: torch.nn.Module) -> None:
    """Fence ``current_stream`` on any in-flight step-boundary pipelined expert AdamW update for ``module``."""
    info = getattr(module, "_halo_pipelined_opt", None)
    if info is None:
        return
    opt_ref, stage_idx = info
    opt = opt_ref()
    if opt is not None:
        opt.wait_pipelined_layer(stage_idx)


def flush_model_pipelined_optimizers(model: torch.nn.Module) -> None:
    """Drain every in-flight step-boundary pipelined expert AdamW update attached to ``model``."""
    refs = getattr(model, "_halo_pipelined_opt_refs", None)
    if not refs:
        return
    for opt_ref in refs:
        _flush_weak_opt(opt_ref)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 and fp32 CUDA params take fused multi-tensor Triton steps (eager with ``use_triton=False`` or off CUDA),
    packing up to 256 tensors per launch on sm_90/100/103 and one elsewhere."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._grad_divisors: dict[int, float] = {}
        self._static_chunk_layouts: dict[tuple, _StaticChunkLayout] = {}
        # Per-param steady-state metadata cache keyed by id(p); validated every step against tensor identity,
        # local-shard identity, storage data_ptr, and numel (auto-refreshes on load_state_dict or FSDP reshard).
        self._param_fast_meta: dict[int, tuple] = {}
        # Step-boundary layer-pipelined local EP expert update state (stages 1..L-1 overlap Step t+1 Forward).
        self._pipe_param_to_stage: dict[int, int] = {}
        self._pipe_stage_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self._pipe_ready_events: dict[int, torch.cuda.Event] = {}
        self._pipe_inflight: dict[int, tuple[Any, torch.device | None, Any]] = {}
        # Single-GPU static CUDA Graph capture state (for steady-state static-grad-address steps).
        self._adam_graph: _CapturedAdamGraph | None = None
        self._adam_graph_failed: bool = False
        self._adam_graph_prev_sig: tuple | None = None
        self._adam_graph_steady_hits: int = 0

    def register_pipelined_expert_layers(
        self,
        layer_params: Sequence[Sequence[Tensor]],
        *,
        modules: Sequence[torch.nn.Module] | None = None,
    ) -> int:
        """Register ordered per-layer local expert parameters for step-boundary overlap with Step ``t+1`` Forward.
        Layer ``0`` remains synchronous so Step ``t+1`` starts immediately; layers ``1..L-1`` execute on a low-priority
        stream and are fenced right before each layer's MoE FFN via :meth:`wait_pipelined_layer`."""
        self.flush_pipelined_steps()
        self._pipe_param_to_stage.clear()
        self._invalidate_adam_graph()
        owned = {id(p) for group in self.param_groups for p in group["params"]}
        registered_stages = 0
        for stage_idx, params in enumerate(layer_params):
            if stage_idx == 0:
                continue
            stage_owned = [p for p in params if id(p) in owned]
            if not stage_owned:
                continue
            for p in stage_owned:
                self._pipe_param_to_stage[id(p)] = stage_idx
            if modules is not None and stage_idx < len(modules):
                modules[stage_idx]._halo_pipelined_opt = (weakref.ref(self), stage_idx)
            registered_stages += 1
        return registered_stages

    def has_pending_pipelined_steps(self) -> bool:
        return bool(self._pipe_inflight)

    def wait_pipelined_layer(self, stage_idx: int) -> None:
        """Fence the current stream on pipelined expert stage ``stage_idx`` and immediately release its grad refs."""
        entry = self._pipe_inflight.pop(stage_idx, None)
        if entry is None:
            return
        done_evt, device, payload = entry
        if done_evt is not None and device is not None and device.type == "cuda":
            torch.cuda.current_stream(device).wait_event(done_evt)
        elif callable(payload):
            payload()

    def flush_pipelined_steps(self) -> None:
        """Drain every in-flight pipelined expert update cleanly onto the current stream (safe for eval/checkpoints)."""
        if not self._pipe_inflight:
            return
        for stage_idx in sorted(self._pipe_inflight):
            self.wait_pipelined_layer(stage_idx)

    def _invalidate_adam_graph(self) -> None:
        self._adam_graph = None
        self._adam_graph_prev_sig = None
        self._adam_graph_steady_hits = 0

    def state_dict(self):
        self.flush_pipelined_steps()
        return super().state_dict()

    def load_state_dict(self, state_dict):
        self.flush_pipelined_steps()
        self._invalidate_adam_graph()
        self._param_fast_meta.clear()
        self._static_chunk_layouts.clear()
        return super().load_state_dict(state_dict)

    def settle_step(self, skipped: bool) -> None:
        self.flush_pipelined_steps()
        if skipped:
            self._invalidate_adam_graph()
        super().settle_step(skipped)

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_grad_divisor(self, params: Iterable[Tensor], divisor: float) -> None:
        """Divide gradients of ``params`` by ``divisor`` once, inside the next :meth:`step`, folding ``1 / divisor``
        into the launch's gradient scale (bit-exact for power-of-two divisors in bf16 and fp32)."""
        if divisor <= 0.0:
            raise ValueError(f"Invalid deferred grad divisor: {divisor}")
        if divisor == 1.0:
            return
        value = float(divisor)
        for param in params:
            self._grad_divisors[id(param)] = value

    def zero_grad(self, set_to_none: bool = True) -> None:
        # In-place zeroing (set_to_none=False) would race any in-flight pipelined opt_stream reader; drain first.
        # Under set_to_none=True (default), in-flight stages retain their own grad references + record_stream.
        if not set_to_none:
            self.flush_pipelined_steps()
        # Scales/divisors deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._grad_divisors.clear()
        super().zero_grad(set_to_none=set_to_none)

    def _try_run_captured_adam_graph(
        self,
        chunks: list[tuple[str, tuple, tuple, list[_FusedUpdate], Tensor | None]],
        grad_scale: Tensor | None,
        skip: Tensor | None,
        has_divisors: bool,
    ) -> bool:
        """Capture (after 2 steady-state steps) all fused Triton AdamW launches inside one CUDA Graph with zero kernel
        changes; subsequent steps replay via the top-of-``step()`` fast path."""
        if (
            self._adam_graph_failed
            or self._adam_graph is not None
            or has_divisors
            or not chunks
            or not adamw_cuda_graph_enabled()
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        device = chunks[0][3][0].tensors[0].device
        if device.type != "cuda":
            return False
        total_tensors = sum(len(c[3]) for c in chunks)
        if total_tensors < 8:
            return False
        for _, _, _, updates, _ in chunks:
            for u in updates:
                if u.tensors[0].device != device or type(u.param) is DTensor:
                    return False

        # Track steady-state signature across 2 consecutive steps before capturing (Step 3+ after Triton/graph warmup).
        sig = tuple(
            (
                kind,
                launch_key,
                cache_key,
                eff_scale is not None,
                skip is not None,
                tuple(id(u.param) for u in updates),
                tuple(u.tensors[1].data_ptr() for u in updates),
            )
            for kind, launch_key, cache_key, updates, eff_scale in chunks
        )
        if sig != self._adam_graph_prev_sig:
            self._adam_graph_prev_sig = sig
            self._adam_graph_steady_hits = 1
            return False
        self._adam_graph_steady_hits += 1
        if self._adam_graph_steady_hits < 2:
            return False

        layout_cache = self._static_chunk_layouts
        resolved_tables: list[tuple[Tensor, Tensor, int, Tensor | None]] = []
        for _, _, cache_key, updates, _ in chunks:
            resolved_tables.append(_resolve_chunk_tables_packed(updates, layout_cache, cache_key, device))

        try:
            # Map each param id -> (group_idx, param_name_sr_idx) for zero-alloc top-of-step replay.
            param_to_group: dict[int, int] = {}
            param_to_sr_idx: dict[int, int] = {}
            all_group_states: list[dict[str, Any]] = []
            no_grad_params: list[Tensor] = []
            active_pids = {id(u.param) for _, _, _, updates, _ in chunks for u in updates}
            total_group_params = 0
            for g_idx, grp in enumerate(self.param_groups):
                for p, name in zip(grp["params"], grp["param_names"], strict=True):
                    total_group_params += 1
                    pid = id(p)
                    param_to_group[pid] = g_idx
                    if p.dtype == torch.bfloat16:
                        param_to_sr_idx[pid] = _cached_sr_param_index(name)
                    all_group_states.append(self.state[p])
                    if pid not in active_pids:
                        if p.grad is not None:
                            return False
                        no_grad_params.append(p)

            shared_scale = torch.empty((), device=device, dtype=torch.float32) if grad_scale is not None else None
            shared_skip = torch.empty((), device=device, dtype=torch.bool) if skip is not None else None
            if shared_scale is not None and grad_scale is not None:
                shared_scale.copy_(grad_scale, non_blocking=True)
            if shared_skip is not None and skip is not None:
                shared_skip.copy_(skip, non_blocking=True)

            cap_chunks: list[_CapturedAdamChunk] = []
            for (kind, launch_key, cache_key, updates, eff_scale), (index, hparams, _np, packed) in zip(
                chunks, resolved_tables, strict=True
            ):
                c_slot = _CapturedAdamChunk(
                    kind=kind,
                    launch_key=launch_key,
                    cache_key=cache_key,
                    updates=updates,
                    device=device,
                    eff_scale=eff_scale,
                    skip=skip,
                    group_indices=tuple(param_to_group[id(u.param)] for u in updates),
                    states=tuple(self.state[u.param] for u in updates),
                    param_indices=tuple(param_to_sr_idx.get(id(u.param), 0) for u in updates),
                    shared_static_scale=shared_scale,
                    shared_static_skip=shared_skip,
                )
                c_slot.stage_to_device(index, hparams, packed, eff_scale, skip)
                cap_chunks.append(c_slot)

            torch.cuda.synchronize(device)
            cap_stream = torch.cuda.Stream(device=device)
            opt_graph = torch.cuda.CUDAGraph()
            table_cap = _tensors_per_launch(device)
            with torch.cuda.graph(opt_graph, stream=cap_stream):
                for c_slot, (_idx, _hp, num_programs, _pk), (kind, _, _, updates, _) in zip(
                    cap_chunks, resolved_tables, chunks, strict=True
                ):
                    n_t = len(updates)
                    idx_bytes, hp_off, hp_end = _staging_byte_layout(n_t)
                    dev_idx = c_slot.dev_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, n_t)
                    dev_hp = c_slot.dev_raw[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, n_t)
                    if kind == "bf16":
                        _launch_fused(
                            updates,
                            dev_idx,
                            dev_hp,
                            num_programs,
                            c_slot.static_scale,
                            c_slot.static_skip,
                            table_cap,
                        )
                    else:
                        _launch_fused_fp32(
                            updates,
                            dev_idx,
                            dev_hp,
                            num_programs,
                            c_slot.static_scale,
                            c_slot.static_skip,
                            table_cap,
                        )
            torch.cuda.synchronize(device)
            updates_flat = [u for _, _, _, updates, _ in chunks for u in updates]
            ptr_guards = tuple(
                (
                    u.param,
                    self.state[u.param],
                    u.tensors[2],
                    u.tensors[3],
                    u.tensors[0].data_ptr(),
                    u.tensors[1].data_ptr(),
                    u.tensors[2].data_ptr(),
                    u.tensors[3].data_ptr(),
                )
                for u in updates_flat
            )
            self._adam_graph = _CapturedAdamGraph(
                device=device,
                graph=opt_graph,
                chunks=tuple(cap_chunks),
                all_params=[u.param for u in updates_flat],
                all_group_states=tuple(all_group_states),
                no_grad_params=tuple(no_grad_params),
                ptr_guards=ptr_guards,
                num_groups=len(self.param_groups),
                total_params=total_group_params,
                static_scale=shared_scale,
                static_skip=shared_skip,
            )
            # Capture records without executing; replay once now to apply the current step's exact update.
            opt_graph.replay()
            if is_global_main_process():
                logger.info(
                    f"AdamWBF16 captured static CUDA Graph ({len(cap_chunks)} launch(es), {total_tensors} tensor(s))"
                )
            return True
        except Exception as exc:
            self._adam_graph = None
            self._adam_graph_failed = True
            if is_global_main_process():
                logger.warning(f"AdamWBF16 CUDA Graph capture disabled ({type(exc).__name__}: {exc}); staying eager.")
            return False

    @torch.no_grad()
    def step(self, closure=None):
        self.flush_pipelined_steps()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        grad_divisors, self._grad_divisors = self._grad_divisors, {}
        skip = self._take_step_skip(self.param_groups)

        # Zero-allocation top-of-step fast path for captured single-GPU static-pointer AdamW CUDA Graph.
        captured = self._adam_graph
        if (
            captured is not None
            and not grad_divisors
            and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            if captured.matches(self.param_groups, self.state, grad_scale, skip):
                captured.fast_replay(self.param_groups, grad_scale, skip)
                return loss
            self._invalidate_adam_graph()

        scale_cache: dict[tuple[torch.device, float], Tensor | None] = {}

        def resolve_scale(device: torch.device, divisor: float) -> Tensor | None:
            if divisor == 1.0:
                return grad_scale
            key = (device, divisor)
            if key not in scale_cache:
                inv = _inv_divisor_scalar(device, divisor)
                scale_cache[key] = inv if grad_scale is None else grad_scale * inv
            return scale_cache[key]

        # Step-boundary pipelined local EP expert stages (1..L-1) vs synchronous prologue (embed + non-EP + Layer 0).
        pipe_map = self._pipe_param_to_stage
        use_pipeline = bool(
            pipe_map
            and step_pipelined_expert_adamw_enabled()
            and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        )
        can_try_graph = (
            not use_pipeline
            and self._use_triton
            and not self._adam_graph_failed
            and adamw_cuda_graph_enabled()
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        )
        pipe_bf16: dict[int, dict[tuple, list[_FusedUpdate]]] = defaultdict(lambda: defaultdict(list))
        pipe_fp32: dict[int, dict[tuple, list[_FusedUpdate]]] = defaultdict(lambda: defaultdict(list))
        pipe_eager: dict[int, list[Callable[[], None]]] = defaultdict(list)
        any_pipe_cuda_uninit = False

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        deferred_graph_chunks: list[tuple[str, tuple, tuple, list[_FusedUpdate], Tensor | None]] = []
        chunk_ordinals: dict[tuple, int] = defaultdict(int)
        layout_cache = self._static_chunk_layouts
        fast_meta = self._param_fast_meta
        fused_params = []
        has_eager_step = False
        plain_types = _PLAIN_TENSOR_TYPES
        dtensor_type = DTensor
        fp32_grad_dtypes = _FP32_FUSED_GRAD_DTYPES
        div_val = _DIVISIBILITY_VAL
        launch_caps: dict[torch.device, int] = {}
        param_index_fn = _cached_sr_param_index
        splitmix_fn = _splitmix64
        seed_mask = _SR_SEED_MASK
        use_triton = self._use_triton
        state_map = self.state
        has_divisors = bool(grad_divisors)
        for group in self.param_groups:
            # Hoist group scalars and cache per-step hyperparameters + SplitMix64 step keys across sibling params.
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            bf16_hp_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            fp32_hp_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            step_mix_cache: dict[int, int] = {}
            beta1_g, beta2_g = group["betas"]
            lr_g = float(group["lr"])
            eps_g = group["eps"]
            wd_g = group["weight_decay"]
            wd_factor_g = 1.0 - lr_g * wd_g
            one_minus_beta1 = 1.0 - beta1_g
            one_minus_beta2 = 1.0 - beta2_g
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = state_map[p]
                if not state:
                    if use_pipeline and p.is_cuda and pipe_map.get(id(p), 0) > 0:
                        any_pipe_cuda_uninit = True
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step_num = state["step"] + 1
                state["step"] = step_num
                grad = p.grad
                if grad is None:
                    continue

                pid = id(p)
                stage_idx = pipe_map.get(pid, 0) if use_pipeline else 0
                grad_divisor = grad_divisors.get(pid, 1.0) if has_divisors else 1.0

                if use_triton and p.is_cuda:
                    p_dtype = p.dtype
                    if p_dtype == torch.bfloat16 or p_dtype == torch.float32:
                        ea = state["exp_avg"]
                        easq = state["exp_avg_sq"]
                        meta = fast_meta.get(pid)
                        if (
                            meta is not None
                            and meta[0] is p
                            and meta[1] is ea
                            and meta[2] is easq
                            and meta[18] == name
                            and meta[23] == (p_dtype == torch.bfloat16)
                        ):
                            lp = p._local_tensor if meta[19] else (p if type(p) in plain_types else to_local(p))
                            lea = ea._local_tensor if meta[20] else (ea if type(ea) in plain_types else to_local(ea))
                            leasq = (
                                easq._local_tensor
                                if meta[21]
                                else (easq if type(easq) in plain_types else to_local(easq))
                            )
                            if (
                                lp is not meta[3]
                                or lea is not meta[4]
                                or leasq is not meta[5]
                                or lp.data_ptr() != meta[6]
                                or lea.data_ptr() != meta[7]
                                or leasq.data_ptr() != meta[8]
                                or lp.numel() != meta[9]
                            ):
                                meta = None
                        else:
                            meta = None

                        if meta is None:
                            lp = _fast_to_local(p)
                            lea = _fast_to_local(ea)
                            leasq = _fast_to_local(easq)
                            n = lp.numel()
                            p_ptr = lp.data_ptr()
                            ea_ptr = lea.data_ptr()
                            easq_ptr = leasq.data_ptr()
                            dev = lp.device
                            p_is_bf16 = p_dtype == torch.bfloat16
                            fp32_static_ok = (
                                not p_is_bf16
                                and lea.dtype == torch.float32
                                and leasq.dtype == torch.float32
                                and lp.is_contiguous()
                                and lea.is_contiguous()
                                and leasq.is_contiguous()
                                and lea.numel() == n
                                and leasq.numel() == n
                                and lea.device == dev
                                and leasq.device == dev
                            )
                            meta = (
                                p,
                                ea,
                                easq,
                                lp,
                                lea,
                                leasq,
                                p_ptr,
                                ea_ptr,
                                easq_ptr,
                                n,
                                n % div_val == 0,
                                p_ptr % div_val == 0,
                                ea_ptr % div_val == 0,
                                easq_ptr % div_val == 0,
                                dev,
                                (dev, lp.dtype),
                                (lea.device, lea.dtype),
                                (leasq.device, leasq.dtype),
                                name,
                                type(p) is dtensor_type,
                                type(ea) is dtensor_type,
                                type(easq) is dtensor_type,
                                param_index_fn(name) if p_is_bf16 else 0,
                                p_is_bf16,
                                fp32_static_ok,
                            )
                            fast_meta[pid] = meta

                        local_p = meta[3]
                        local_ea = meta[4]
                        local_easq = meta[5]
                        n = meta[9]
                        dev = meta[14]
                        tp_g = type(grad)
                        if tp_g in plain_types:
                            local_g = grad
                        elif tp_g is dtensor_type:
                            local_g = grad._local_tensor
                        else:
                            local_g = to_local(grad)

                        if meta[23]:
                            fused_params.append(p)
                            if not n:
                                continue
                            hp_bf16 = bf16_hp_cache.get(step_num)
                            if hp_bf16 is None:
                                hp_bf16 = (
                                    beta1_g,
                                    beta2_g,
                                    lr_g / (1.0 - beta1_g**step_num),
                                    math.sqrt(1.0 - beta2_g**step_num),
                                    eps_g,
                                    wd_factor_g,
                                    one_minus_beta1,
                                    one_minus_beta2,
                                )
                                bf16_hp_cache[step_num] = hp_bf16
                                step_mix_cache[step_num] = splitmix_fn(_SR_KEY ^ step_num)
                            seed = splitmix_fn(step_mix_cache[step_num] ^ meta[22]) & seed_mask
                            div = (meta[10], meta[11], local_g.data_ptr() % div_val == 0, meta[12], meta[13])
                            key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                            launch_key = (key, grad_divisor)
                            upd = _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_bf16, seed, div)
                            if stage_idx > 0:
                                pipe_bf16[stage_idx][launch_key].append(upd)
                                continue
                            launch = pending[launch_key]
                            launch.append(upd)
                            cap = launch_caps.get(dev)
                            if cap is None:
                                cap = _tensors_per_launch(dev)
                                launch_caps[dev] = cap
                            if len(launch) == cap:
                                ord_key = ("bf16", launch_key)
                                ord_idx = chunk_ordinals[ord_key]
                                chunk_ordinals[ord_key] = ord_idx + 1
                                eff_s = resolve_scale(dev, grad_divisor)
                                if can_try_graph:
                                    deferred_graph_chunks.append(
                                        ("bf16", launch_key, (ord_key, ord_idx), list(launch), eff_s)
                                    )
                                else:
                                    _fused_adam_bf16_step(
                                        launch,
                                        eff_s,
                                        skip,
                                        layout_cache=layout_cache,
                                        cache_key=(ord_key, ord_idx),
                                    )
                                launch.clear()
                            continue

                        if (
                            meta[24]
                            and local_g.dtype in fp32_grad_dtypes
                            and not (local_g.ndim == 0 and local_g.dtype != torch.float32)
                            and local_g.is_contiguous()
                            and local_g.numel() == n
                            and local_g.device == dev
                        ):
                            fused_params.append(p)
                            if not n:
                                continue
                            hp_fp32 = fp32_hp_cache.get(step_num)
                            if hp_fp32 is None:
                                hp_fp32 = (
                                    beta1_g,
                                    beta2_g,
                                    lr_g / (1.0 - beta1_g**step_num),
                                    1.0 / math.sqrt(1.0 - beta2_g**step_num),
                                    eps_g,
                                    wd_factor_g,
                                    one_minus_beta1,
                                    one_minus_beta2,
                                )
                                fp32_hp_cache[step_num] = hp_fp32
                            div = (meta[10], meta[11], local_g.data_ptr() % div_val == 0, meta[12], meta[13])
                            key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                            launch_key = (key, grad_divisor)
                            upd = _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_fp32, 0, div)
                            if stage_idx > 0:
                                pipe_fp32[stage_idx][launch_key].append(upd)
                                continue
                            launch = pending_fp32[launch_key]
                            launch.append(upd)
                            cap = launch_caps.get(dev)
                            if cap is None:
                                cap = _tensors_per_launch(dev)
                                launch_caps[dev] = cap
                            if len(launch) == cap:
                                ord_key = ("fp32", launch_key)
                                ord_idx = chunk_ordinals[ord_key]
                                chunk_ordinals[ord_key] = ord_idx + 1
                                eff_s = resolve_scale(dev, grad_divisor)
                                if can_try_graph:
                                    deferred_graph_chunks.append(
                                        ("fp32", launch_key, (ord_key, ord_idx), list(launch), eff_s)
                                    )
                                else:
                                    _fused_adam_fp32_step(
                                        launch,
                                        eff_s,
                                        skip,
                                        layout_cache=layout_cache,
                                        cache_key=(ord_key, ord_idx),
                                    )
                                launch.clear()
                            continue

                has_eager_step = True
                step_size = lr_g / (1.0 - beta1_g**step_num)
                bc2_sqrt = math.sqrt(1.0 - beta2_g**step_num)
                eff_scale = resolve_scale(to_local(grad).device, grad_divisor)
                if p.dtype == torch.bfloat16:
                    sr_seeds = sr_seed_pair(_SR_KEY, step_num, param_index_fn(name))
                    if stage_idx > 0:
                        ea_ref, easq_ref = state["exp_avg"], state["exp_avg_sq"]
                        pipe_eager[stage_idx].append(
                            lambda p=p,
                            g=grad,
                            ea=ea_ref,
                            easq=easq_ref,
                            ss=step_size,
                            bc2=bc2_sqrt,
                            eg=eps_g,
                            wf=wd_factor_g,
                            b1=beta1_g,
                            b2=beta2_g,
                            seeds=sr_seeds,
                            es=eff_scale,
                            sk=skip: _eager_adam_bf16_step(p, g, ea, easq, ss, bc2, eg, wf, b1, b2, seeds, es, sk)
                        )
                        continue
                    _eager_adam_bf16_step(
                        p,
                        grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps_g,
                        wd_factor_g,
                        beta1_g,
                        beta2_g,
                        sr_seeds,
                        eff_scale,
                        skip,
                    )
                    continue

                def _run_eager_fp32(
                    p=p,
                    grad=grad,
                    exp_avg_t=state["exp_avg"],
                    exp_avg_sq_t=state["exp_avg_sq"],
                    eff_scale=eff_scale,
                    beta1_g=beta1_g,
                    beta2_g=beta2_g,
                    wd_factor_g=wd_factor_g,
                    eps_g=eps_g,
                    one_minus_beta1=one_minus_beta1,
                    one_minus_beta2=one_minus_beta2,
                    wd_g=wd_g,
                    bc2_sqrt=bc2_sqrt,
                    step_size=step_size,
                    skip=skip,
                    flagged_operands=flagged_operands,
                ) -> None:
                    # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one
                    # sharding, so the pointwise update on local shards writes through.
                    p_data = to_local(p).detach()
                    exp_avg = to_local(exp_avg_t)
                    exp_avg_sq = to_local(exp_avg_sq_t)
                    grad_fp32 = _scaled_grad(to_local(grad), eff_scale).float()
                    ea_decay, easq_decay, p_decay, denom_eps = beta1_g, beta2_g, wd_factor_g, eps_g
                    if skip is not None:
                        if p_data.dtype not in flagged_operands:
                            flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                                skip, p_data.dtype, beta1_g, beta2_g, wd_factor_g, eps_g
                            )
                        skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                        # A select, as a non-finite gradient survives multiplication by zero.
                        grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                    exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=one_minus_beta1)
                    exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=one_minus_beta2)
                    if wd_g != 0.0:
                        p_data.mul_(p_decay)
                    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                    p_data.addcdiv_(exp_avg, denom, value=-step_size)
                    torch.autograd.graph.increment_version(p)

                if stage_idx > 0:
                    pipe_eager[stage_idx].append(_run_eager_fp32)
                else:
                    _run_eager_fp32()

        for launch_key, launch in pending.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("bf16", launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_s = resolve_scale(dev, launch_key[1])
                if can_try_graph:
                    deferred_graph_chunks.append(("bf16", launch_key, (ord_key, ord_idx), list(launch), eff_s))
                else:
                    _fused_adam_bf16_step(launch, eff_s, skip, layout_cache=layout_cache, cache_key=(ord_key, ord_idx))
        for launch_key, launch in pending_fp32.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("fp32", launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_s = resolve_scale(dev, launch_key[1])
                if can_try_graph:
                    deferred_graph_chunks.append(("fp32", launch_key, (ord_key, ord_idx), list(launch), eff_s))
                else:
                    _fused_adam_fp32_step(launch, eff_s, skip, layout_cache=layout_cache, cache_key=(ord_key, ord_idx))

        if deferred_graph_chunks:
            ran_graph = (not has_eager_step) and self._try_run_captured_adam_graph(
                deferred_graph_chunks, grad_scale, skip, has_divisors
            )
            if not ran_graph:
                for kind, _lk, cache_key, launch, eff_s in deferred_graph_chunks:
                    if kind == "bf16":
                        _fused_adam_bf16_step(launch, eff_s, skip, layout_cache=layout_cache, cache_key=cache_key)
                    else:
                        _fused_adam_fp32_step(launch, eff_s, skip, layout_cache=layout_cache, cache_key=cache_key)

        # Launch pipelined expert stages (L1..L-1) asynchronously on low-priority opt_stream overlapped with
        # Step t+1 Forward (or synchronously on Step 1 when moments just initialized, or when free VRAM is tight).
        if use_pipeline and (pipe_bf16 or pipe_fp32 or pipe_eager):
            all_stages = sorted(set(pipe_bf16.keys()) | set(pipe_fp32.keys()) | set(pipe_eager.keys()))
            # Pre-resolve every stage scale on default_stream BEFORE recording ready_evt so opt_stream allocates zero
            # scalar tensors and reads fully-completed scales.
            if not any_pipe_cuda_uninit:
                for stage_idx in all_stages:
                    for bucket in (pipe_bf16.get(stage_idx), pipe_fp32.get(stage_idx)):
                        if not bucket:
                            continue
                        for lk, updates in bucket.items():
                            if updates:
                                resolve_scale(updates[0].tensors[0].device, lk[1])
            ready_recorded: set[int] = set()
            budget_left_by_dev: dict[int, int] = {}
            for stage_idx in all_stages:
                s_bf16 = pipe_bf16.get(stage_idx)
                s_fp32 = pipe_fp32.get(stage_idx)
                s_eager = pipe_eager.get(stage_idx)

                cuda_updates: list[_FusedUpdate] = []
                if s_bf16:
                    for lst in s_bf16.values():
                        cuda_updates.extend(lst)
                if s_fp32:
                    for lst in s_fp32.values():
                        cuda_updates.extend(lst)

                if cuda_updates and not s_eager:
                    dev = cuda_updates[0].tensors[0].device
                    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    if dev_idx not in budget_left_by_dev:
                        free_est = _cached_total_cuda_memory(dev) - int(torch.cuda.memory_allocated(dev))
                        budget_left_by_dev[dev_idx] = max(0, free_est - _PIPE_MIN_FREE_VRAM_BYTES)
                    stage_grad_bytes = sum(u.tensors[1].numel() * u.tensors[1].element_size() for u in cuda_updates)

                    if not any_pipe_cuda_uninit and stage_grad_bytes <= budget_left_by_dev[dev_idx]:
                        budget_left_by_dev[dev_idx] -= stage_grad_bytes
                        opt_stream = _get_pipelined_opt_stream(dev)
                        if dev_idx not in ready_recorded:
                            ready_evt = self._pipe_ready_events.get(dev_idx)
                            if ready_evt is None:
                                ready_evt = torch.cuda.Event()
                                self._pipe_ready_events[dev_idx] = ready_evt
                            ready_evt.record(torch.cuda.current_stream(dev))
                            opt_stream.wait_event(ready_evt)
                            ready_recorded.add(dev_idx)

                        keep_refs: list[Tensor] = []
                        if skip is not None:
                            skip.record_stream(opt_stream)
                            keep_refs.append(skip)

                        with torch.cuda.stream(opt_stream):
                            if s_bf16:
                                for lk, updates in s_bf16.items():
                                    eff_s = resolve_scale(dev, lk[1])
                                    if eff_s is not None:
                                        eff_s.record_stream(opt_stream)
                                        keep_refs.append(eff_s)
                                    for u in updates:
                                        for t in u.tensors:
                                            t.record_stream(opt_stream)
                                        keep_refs.append(u.tensors[1])
                                        if u.param.grad is not None and u.param.grad is not u.tensors[1]:
                                            u.param.grad.record_stream(opt_stream)
                                            keep_refs.append(u.param.grad)
                                    cap = launch_caps.get(dev) or _tensors_per_launch(dev)
                                    for c_i in range(0, len(updates), cap):
                                        sub = updates[c_i : c_i + cap]
                                        _fused_adam_bf16_step(
                                            sub,
                                            eff_s,
                                            skip,
                                            layout_cache=layout_cache,
                                            cache_key=(("pipe_bf16", stage_idx, lk), c_i),
                                        )
                            if s_fp32:
                                for lk, updates in s_fp32.items():
                                    eff_s = resolve_scale(dev, lk[1])
                                    if eff_s is not None:
                                        eff_s.record_stream(opt_stream)
                                        keep_refs.append(eff_s)
                                    for u in updates:
                                        for t in u.tensors:
                                            t.record_stream(opt_stream)
                                        keep_refs.append(u.tensors[1])
                                        if u.param.grad is not None and u.param.grad is not u.tensors[1]:
                                            u.param.grad.record_stream(opt_stream)
                                            keep_refs.append(u.param.grad)
                                    cap = launch_caps.get(dev) or _tensors_per_launch(dev)
                                    for c_i in range(0, len(updates), cap):
                                        sub = updates[c_i : c_i + cap]
                                        _fused_adam_fp32_step(
                                            sub,
                                            eff_s,
                                            skip,
                                            layout_cache=layout_cache,
                                            cache_key=(("pipe_fp32", stage_idx, lk), c_i),
                                        )
                            done_key = (dev_idx, stage_idx)
                            done_evt = self._pipe_stage_events.get(done_key)
                            if done_evt is None:
                                done_evt = torch.cuda.Event()
                                self._pipe_stage_events[done_key] = done_evt
                            done_evt.record(opt_stream)
                        self._pipe_inflight[stage_idx] = (done_evt, dev, tuple(keep_refs))
                    else:
                        # Tight VRAM headroom (e.g. 16K/32K): step synchronously so gradients free immediately.
                        if s_bf16:
                            for lk, updates in s_bf16.items():
                                eff_s = resolve_scale(dev, lk[1])
                                cap = launch_caps.get(dev) or _tensors_per_launch(dev)
                                for c_i in range(0, len(updates), cap):
                                    _fused_adam_bf16_step(
                                        updates[c_i : c_i + cap],
                                        eff_s,
                                        skip,
                                        layout_cache=layout_cache,
                                        cache_key=(("pipe_bf16", stage_idx, lk), c_i),
                                    )
                        if s_fp32:
                            for lk, updates in s_fp32.items():
                                eff_s = resolve_scale(dev, lk[1])
                                cap = launch_caps.get(dev) or _tensors_per_launch(dev)
                                for c_i in range(0, len(updates), cap):
                                    _fused_adam_fp32_step(
                                        updates[c_i : c_i + cap],
                                        eff_s,
                                        skip,
                                        layout_cache=layout_cache,
                                        cache_key=(("pipe_fp32", stage_idx, lk), c_i),
                                    )
                elif s_eager:
                    # Deferred CPU/eager stage runner preserving exact step-boundary semantics for host parity tests.
                    fns = tuple(s_eager)

                    def _run_stage(fns=fns) -> None:
                        for fn in fns:
                            fn()

                    self._pipe_inflight[stage_idx] = (None, None, _run_stage)

        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def _discover_pipelined_ep_expert_layers(
    model: torch.nn.Module,
) -> tuple[list[tuple[Tensor, ...]], list[torch.nn.Module]]:
    """Find ordered local EP MoE layers whose plain non-DTensor expert weights qualify for step-boundary pipelining."""
    layer_params: list[tuple[Tensor, ...]] = []
    ep_modules: list[torch.nn.Module] = []
    for module in model.modules():
        if getattr(module, "ep_size", 1) <= 1:
            continue
        w1 = getattr(module, "gate_up_proj", None)
        w2 = getattr(module, "down_proj", None)
        if (
            isinstance(w1, torch.nn.Parameter)
            and isinstance(w2, torch.nn.Parameter)
            and w1.requires_grad
            and w2.requires_grad
            and type(w1) is not DTensor
            and type(w2) is not DTensor
            and not hasattr(w1, "_local_tensor")
            and not hasattr(w2, "_local_tensor")
        ):
            layer_params.append((w1, w2))
            ep_modules.append(module)
    return layer_params, ep_modules


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if step_pipelined_expert_adamw_enabled():
        ep_layer_params, ep_modules = _discover_pipelined_ep_expert_layers(model)
        if len(ep_layer_params) >= 2:
            n_pipe = optimizer.register_pipelined_expert_layers(ep_layer_params, modules=ep_modules)
            if n_pipe > 0:
                opt_ref = weakref.ref(optimizer)
                refs = getattr(model, "_halo_pipelined_opt_refs", None)
                if refs is None:
                    refs = []
                    model._halo_pipelined_opt_refs = refs
                refs.append(opt_ref)
                model._register_state_dict_pre_hook(lambda *_a, _r=opt_ref, **_kw: _flush_weak_opt(_r))
                if is_global_main_process():
                    logger.info(
                        f"✓ AdamWBF16 step-boundary pipelining armed for {n_pipe}/{len(ep_layer_params)} "
                        "local EP expert layers (Layer 0 sync, L1..L-1 overlapped with Step t+1 Forward)"
                    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        fp32_params = [p for g in grouped for p in g["params"] if p.dtype == torch.float32]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for p in fp32_params)
        bf16_device = next((p.device for p in bf16_params if p.is_cuda), None)
        fp32_device = next((p.device for p in fp32_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if bf16_device is None
            else f"fused Triton step, up to {_tensors_per_launch(bf16_device)} per launch"
        )
        fp32_step = (
            "eager step"
            if fp32_device is None
            else f"fused Triton step, up to {_tensors_per_launch(fp32_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params ({fp32_step})"
        )
    return optimizer
