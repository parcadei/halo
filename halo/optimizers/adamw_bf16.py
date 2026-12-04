"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
import struct
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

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
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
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
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so 32 blocks
# halves CTA count and binary-search prologue traffic on multi-billion-parameter shards while keeping small-tensor
# launches well above SM count.
_BLOCKS_PER_PROGRAM = 32
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_VAL = _DIVISIBILITY.value
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_PER_PROGRAM = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_PLAIN_TENSOR_TYPES = (Tensor, torch.nn.Parameter)
# Ring size for reusable pinned+device packed launch staging buffers (~1 MiB pinned + ~1 MiB device per GPU;
# 48 slots accommodates 22+ layer-pipelined expert launches plus synchronous chunks without waiting on slots).
_STAGING_POOL_SLOTS = 48
_DEFAULT_PIPE_MIN_FREE_VRAM_BYTES = 12 * (1024**3)
# Exponentially growing forward-order bucket sizes coalescing 22 pipelined expert layers (1..22) into 5 launches
# ([1..2], [3..6], [7..10], [11..16], [17..22]) with uncapped full-grid execution (max_programs=0) so each bucket
# finishes ahead of its first layer while cutting 22 launches -> 5 launches per step.
_PIPELINE_BUCKET_SIZES: tuple[int, ...] = (2, 4, 4, 6)
_inv_divisor_scalars: dict[tuple[torch.device, float], Tensor] = {}
_pipelined_optimizers: weakref.WeakSet[Any] = weakref.WeakSet()
_pipelined_param_registry: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}


def _build_pipeline_layer_buckets(layer_indices: Sequence[int]) -> list[tuple[int, ...]]:
    """Group ordered pipelined layer indices into exponentially growing forward-order buckets."""
    ordered = tuple(layer_indices)
    if not ordered:
        return []
    buckets: list[tuple[int, ...]] = []
    pos = 0
    for size in _PIPELINE_BUCKET_SIZES:
        if pos >= len(ordered):
            break
        buckets.append(ordered[pos : pos + size])
        pos += size
    if pos < len(ordered):
        buckets.append(ordered[pos:])
    return buckets


def step_pipelined_adamw_enabled() -> bool:
    """Opt-out switch for exact step-boundary layer-pipelined expert AdamW (on by default)."""
    return env_flag("HALO_STEP_PIPELINED_ADAMW", True)


def adamw_bf16_launch_plan_reuse_enabled() -> bool:
    """Whether AdamWBF16 may reuse validated launch tables between steps."""
    return env_flag("HALO_ADAMW_BF16_LAUNCH_PLAN_REUSE", False)


def wait_pipelined_param_updates(param: Tensor) -> None:
    """Wait on the current stream for any in-flight step-pipelined expert AdamW update targeting ``param``."""
    if not _pipelined_param_registry:
        return
    entry = _pipelined_param_registry.get(id(param))
    if entry is None:
        return
    opt_ref, layer_ord = entry
    opt = opt_ref()
    if opt is None:
        _pipelined_param_registry.pop(id(param), None)
        return
    opt.wait_pipelined_layer(layer_ord)


def flush_all_pipelined_optimizers() -> None:
    """Flush every in-flight step-pipelined AdamW stream across all registered optimizers (eval/checkpoint safety)."""
    for opt in list(_pipelined_optimizers):
        opt.flush_pipelined_steps()


def _inv_divisor_scalar(device: torch.device, divisor: float) -> Tensor:
    key = (device, divisor)
    scalar = _inv_divisor_scalars.get(key)
    if scalar is None:
        scalar = torch.tensor(1.0 / divisor, dtype=torch.float32, device=device)
        _inv_divisor_scalars[key] = scalar
    return scalar


def _packed_i64_layout(num_tensors: int) -> tuple[int, int, int, int]:
    """Return ``(idx_i64, hp_off_i64, hp_i64, used_i64)`` with 16-byte-aligned start for both views."""
    idx_i64 = _INDEX_ROWS * num_tensors
    # Even int64 offset guarantees 16-byte alignment (tt.divisibility=16) for the trailing fp32 hparam table.
    hp_off_i64 = ((idx_i64 + 1) // 2) * 2
    hp_i64 = (_HPARAM_ROWS // 2) * num_tensors
    return idx_i64, hp_off_i64, hp_i64, hp_off_i64 + hp_i64


class _LaunchStagingSlot:
    """One reusable packed 16-byte-aligned pinned+device staging slot guarded by a CUDA completion event."""

    __slots__ = (
        "capacity",
        "dev_hparams",
        "dev_index",
        "dev_packed",
        "event",
        "pinned_hparams",
        "pinned_index",
        "pinned_packed",
        "used",
    )

    def __init__(self, device: torch.device, capacity: int):
        self.capacity = capacity
        idx_i64, hp_off_i64, hp_i64, total_i64 = _packed_i64_layout(capacity)
        self.pinned_packed = torch.empty(total_i64, dtype=torch.int64, pin_memory=True)
        self.dev_packed = torch.empty(total_i64, dtype=torch.int64, device=device)
        self.pinned_index = self.pinned_packed[:idx_i64]
        self.pinned_hparams = self.pinned_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
        self.dev_index = self.dev_packed[:idx_i64]
        self.dev_hparams = self.dev_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
        self.event = torch.cuda.Event()
        self.used = False


class _LaunchStagingPool:
    """Per-device ring of :class:`_LaunchStagingSlot` instances eliminating per-step ``pin_memory()`` allocations."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_LaunchStagingSlot] = []
        self._cursor = 0

    def acquire(self, num_tensors: int) -> _LaunchStagingSlot:
        needed = max(_MAX_TENSORS_PER_LAUNCH, num_tensors)
        # Reuse any already-completed slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N while backward/clip drains on GPU.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if not slot.used or slot.event.query():
                self._cursor = (idx + 1) % n_slots
                if slot.capacity < needed:
                    slot = _LaunchStagingSlot(self._device, needed)
                    self._slots[idx] = slot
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


def _stage_launch_tables(
    device: torch.device,
    index: Tensor,
    hparams: Tensor,
    *,
    packed: Tensor | None = None,
) -> tuple[Tensor, Tensor, _LaunchStagingSlot | None]:
    """Copy host launch tables onto ``device`` via one packed 16-byte-aligned async H2D DMA from a reusable
    pinned+device staging slot (zero per-step ``cudaHostAlloc`` or ``torch.empty``), falling back cleanly off CUDA
    or during CUDA graph capture."""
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
    slot = pool.acquire(k)
    idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(k)
    if hasattr(slot, "pinned_packed") and hasattr(slot, "dev_packed"):
        if packed is not None and packed.numel() == used_i64:
            slot.pinned_packed[:used_i64].copy_(packed)
        else:
            slot.pinned_packed[:idx_i64].view(_INDEX_ROWS, k).copy_(index)
            slot.pinned_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k).copy_(
                hparams
            )
        slot.dev_packed[:used_i64].copy_(slot.pinned_packed[:used_i64], non_blocking=True)
        dev_index = slot.dev_packed[:idx_i64].view(_INDEX_ROWS, k)
        dev_hparams = slot.dev_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k)
        return dev_index, dev_hparams, slot
    pinned_index = slot.pinned_index[:idx_i64].view(_INDEX_ROWS, k)
    pinned_hparams = slot.pinned_hparams[: _HPARAM_ROWS * k].view(_HPARAM_ROWS, k)
    pinned_index.copy_(index)
    pinned_hparams.copy_(hparams)
    dev_index = slot.dev_index[:idx_i64].view(_INDEX_ROWS, k)
    dev_hparams = slot.dev_hparams[: _HPARAM_ROWS * k].view(_HPARAM_ROWS, k)
    dev_index.copy_(pinned_index, non_blocking=True)
    dev_hparams.copy_(pinned_hparams, non_blocking=True)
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


_ADAM_BF16_SR_KERNEL_ORIG = _adam_bf16_sr_kernel


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_streaming_kernel(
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
    NO_TAIL: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Hopper SM90 streaming variant of ``_adam_bf16_sr_kernel`` with identical bit-for-bit fp32 math and Philox
    stochastic rounding: drops per-element tail predication when ``NO_TAIL`` (every tensor in the chunk has
    ``numel % BLOCK_SIZE == 0``) and tags all streaming parameter/moment global accesses with
    ``eviction_policy="evict_first"`` so multi-GB optimizer state never thrashes Hopper's 50 MiB L2 cache while
    keeping a single loop that fits cleanly inside ``maxnreg=32`` with zero register spills."""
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

        if NO_TAIL:
            p = tl.load(p_base + p_off + offsets, eviction_policy="evict_first").to(tl.float32)
            grad_raw = tl.load(grad_base + grad_off + offsets, eviction_policy="evict_first")
            grad = grad_raw.to(tl.float32)
            if HAS_GRAD_SCALE:
                scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
                grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
            ea = tl.load(ea_base + ea_off + offsets, eviction_policy="evict_first").to(tl.float32)
            easq = tl.load(easq_base + easq_off + offsets, eviction_policy="evict_first").to(tl.float32)
        else:
            mask = offsets < n_elements
            p = tl.load(p_base + p_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
            grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, eviction_policy="evict_first")
            grad = grad_raw.to(tl.float32)
            if HAS_GRAD_SCALE:
                scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
                grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
            ea = tl.load(ea_base + ea_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
            easq = tl.load(easq_base + easq_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)

        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        if NO_TAIL:
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), eviction_policy="evict_first")
        else:
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        if NO_TAIL:
            tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), eviction_policy="evict_first")
        else:
            tl.store(
                easq_base + easq_off + offsets,
                sr_round_to_bf16(easq, easq_noise),
                mask=mask,
                eviction_policy="evict_first",
            )

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        if NO_TAIL:
            tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), eviction_policy="evict_first")
        else:
            tl.store(
                p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask, eviction_policy="evict_first"
            )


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
        t0, t1, t2, t3 = self.tensors
        return (
            (t0.device, t0.dtype),
            (t1.device, t1.dtype),
            (t2.device, t2.dtype),
            (t3.device, t3.dtype),
            self.divisible,
        )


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
    divisor = _DIVISIBILITY_VAL
    t0, t1, t2, t3 = tensors
    return (
        t0.numel() % divisor == 0,
        t0.data_ptr() % divisor == 0,
        t1.data_ptr() % divisor == 0,
        t2.data_ptr() % divisor == 0,
        t3.data_ptr() % divisor == 0,
    )


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _supports_fused_fp32(p: Tensor, state: dict) -> bool:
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


def _fused_fp32_update(p: Tensor, state: dict, group: dict) -> _FusedUpdate:
    """Per-tensor record for ``_adam_fp32_kernel``; stores ``1.0 / bc2_sqrt`` from float64 in ``_ROW_BC2_SQRT`` to
    match CUDA ATen's scalar-division reciprocal."""
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
    hparams = (beta1, beta2, step_size, 1.0 / bc2_sqrt, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, 0, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    n_tensors = len(updates)
    t0_p, t0_g, t0_ea, t0_easq = updates[0].tensors
    bp, bg, bea, beasq = t0_p.data_ptr(), t0_g.data_ptr(), t0_ea.data_ptr(), t0_easq.data_ptr()
    sp, sg, sea, seasq = t0_p.element_size(), t0_g.element_size(), t0_ea.element_size(), t0_easq.element_size()
    first_programs = [0] * n_tensors
    numels = [0] * n_tensors
    seeds = [0] * n_tensors
    off_p = [0] * n_tensors
    off_g = [0] * n_tensors
    off_ea = [0] * n_tensors
    off_easq = [0] * n_tensors
    num_programs = 0
    for i, update in enumerate(updates):
        tp, tg, tea, teasq = update.tensors
        n = tp.numel()
        first_programs[i] = num_programs
        numels[i] = n
        seeds[i] = update.seed

        dp = tp.data_ptr() - bp
        dg = tg.data_ptr() - bg
        dea = tea.data_ptr() - bea
        deasq = teasq.data_ptr() - beasq
        if (
            not tp.is_contiguous()
            or dp % sp
            or tg.numel() != n
            or not tg.is_contiguous()
            or dg % sg
            or tea.numel() != n
            or not tea.is_contiguous()
            or dea % sea
            or teasq.numel() != n
            or not teasq.is_contiguous()
            or deasq % seasq
        ):
            for tensor, base, size in zip(update.tensors, (bp, bg, bea, beasq), (sp, sg, sea, seasq), strict=True):
                byte_offset = tensor.data_ptr() - base
                if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                        f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                        f"{n}-element parameter"
                    )
        off_p[i] = dp // sp
        off_g[i] = dg // sg
        off_ea[i] = dea // sea
        off_easq[i] = deasq // seasq
        num_programs += (n + _PER_PROGRAM - 1) // _PER_PROGRAM

    index = torch.tensor((first_programs, numels, seeds, off_p, off_g, off_ea, off_easq), dtype=torch.int64)
    hp0 = updates[0].hparams
    if all(u.hparams is hp0 for u in updates):
        hparams = torch.tensor(hp0, dtype=torch.float32).unsqueeze(1).expand(_HPARAM_ROWS, n_tensors).contiguous()
    else:
        hparams = torch.tensor(list(zip(*(u.hparams for u in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


@functools.cache
def _use_streaming_bf16_kernel(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0)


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
    use_streaming = _adam_bf16_sr_kernel is _ADAM_BF16_SR_KERNEL_ORIG and _use_streaming_bf16_kernel(p.device)
    if use_streaming:
        _adam_bf16_sr_streaming_kernel[(num_programs,)](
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
            NO_TAIL=all(u.tensors[0].numel() % SR_BLOCK_SIZE == 0 for u in updates),
            TABLE_SIZE=table_size,
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=SR_BLOCK_SIZE,
            num_warps=_ADAM_NUM_WARPS,
            maxnreg=_ADAM_MAX_REGISTERS,
            **_specialization(update.divisible for update in updates),
        )
    else:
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


def _launch_signature(update: _FusedUpdate) -> tuple:
    return (
        update.divisible,
        *((tensor.device, tensor.dtype, tensor.numel(), tensor.is_contiguous()) for tensor in update.tensors),
    )


class _StaticChunkLayout:
    """Cached static host index/hparam layout for one multi-tensor chunk across steady-state steps.

    Weights (``p``) and optimizer moments (``exp_avg``, ``exp_avg_sq``) retain fixed addresses and sizes across steps,
    so steady-state steps refresh only per-step ``grad`` element offsets, Philox seeds, and scalar hparams in place
    inside one pre-packed int64 host buffer via zero-allocation ``struct.pack_into``.
    """

    __slots__ = (
        "_buf",
        "_grad_byte_off",
        "_hp_byte_off",
        "_hp_row_bytes",
        "_pack_row_f32",
        "_pack_row_i64",
        "_seed_byte_off",
        "last_grad_offs",
        "last_seeds",
        "signatures",
        "ea_ptrs",
        "easq_ptrs",
        "grad_elem_size",
        "hparams",
        "index",
        "last_hp0",
        "last_hp_seq",
        "num_programs",
        "numels",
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
        *,
        reuse_dynamic: bool = False,
    ) -> None:
        n_tensors = len(updates)
        self.param_ids = tuple(id(u.param) for u in updates)
        self.p_ptrs = tuple(u.tensors[0].data_ptr() for u in updates)
        self.ea_ptrs = tuple(u.tensors[2].data_ptr() for u in updates)
        self.easq_ptrs = tuple(u.tensors[3].data_ptr() for u in updates)
        self.numels = tuple(u.tensors[0].numel() for u in updates)
        self.grad_elem_size = updates[0].tensors[1].element_size()
        self.signatures = tuple(_launch_signature(u) for u in updates) if reuse_dynamic else None
        idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(n_tensors)
        raw_buf = bytearray(used_i64 * 8)
        packed = torch.frombuffer(raw_buf, dtype=torch.int64)
        idx_view = packed[:idx_i64].view(_INDEX_ROWS, n_tensors)
        hp_view = packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, n_tensors)
        idx_view.copy_(index)
        hp_view.copy_(hparams)
        self._buf = raw_buf
        self.packed = packed
        self.index = idx_view
        self.hparams = hp_view
        self._seed_byte_off = _ROW_SEED.value * n_tensors * 8
        self._grad_byte_off = _ROW_GRAD.value * n_tensors * 8
        self._hp_byte_off = hp_off_i64 * 8
        self._hp_row_bytes = n_tensors * 4
        self._pack_row_i64 = struct.Struct(f"={n_tensors}q").pack_into
        self._pack_row_f32 = struct.Struct(f"={n_tensors}f").pack_into
        self.last_grad_offs: list[int] | None = None
        self.last_seeds: list[int] | None = None
        self.num_programs = num_programs
        hp0 = updates[0].hparams
        self.last_hp0 = hp0 if all(u.hparams is hp0 for u in updates) else None
        self.last_hp_seq = None if self.last_hp0 is not None else tuple(u.hparams for u in updates)

    def try_refresh(
        self, updates: Sequence[_FusedUpdate], *, reuse_dynamic: bool = False
    ) -> tuple[Tensor, Tensor, int, Tensor] | None:
        n_tensors = len(updates)
        if n_tensors != len(self.param_ids):
            return None
        signatures = self.signatures if reuse_dynamic else None
        if reuse_dynamic and signatures is None:
            return None
        p_ptrs = self.p_ptrs
        ea_ptrs = self.ea_ptrs
        easq_ptrs = self.easq_ptrs
        numels = self.numels
        param_ids = self.param_ids
        sg = self.grad_elem_size
        bg = updates[0].tensors[1].data_ptr()
        grad_offs = [0] * n_tensors
        seeds = [0] * n_tensors
        for i, u in enumerate(updates):
            if id(u.param) != param_ids[i]:
                return None
            if signatures is not None and _launch_signature(u) != signatures[i]:
                return None
            tp, tg, tea, teasq = u.tensors
            n = numels[i]
            if (
                tp.data_ptr() != p_ptrs[i]
                or tea.data_ptr() != ea_ptrs[i]
                or teasq.data_ptr() != easq_ptrs[i]
                or tp.numel() != n
                or tg.numel() != n
                or not tg.is_contiguous()
            ):
                return None
            dg = tg.data_ptr() - bg
            if dg % sg:
                return None
            grad_offs[i] = dg // sg
            seeds[i] = u.seed

        buf = self._buf
        pack_i64 = self._pack_row_i64
        if not reuse_dynamic or self.last_seeds != seeds:
            pack_i64(buf, self._seed_byte_off, *seeds)
        if not reuse_dynamic or self.last_grad_offs != grad_offs:
            pack_i64(buf, self._grad_byte_off, *grad_offs)
        self.last_seeds = seeds if reuse_dynamic else None
        self.last_grad_offs = grad_offs if reuse_dynamic else None
        hp0 = updates[0].hparams
        if all(u.hparams is hp0 for u in updates):
            if self.last_hp0 != hp0:
                pack_f32 = self._pack_row_f32
                h_off = self._hp_byte_off
                row_bytes = self._hp_row_bytes
                for r in range(_HPARAM_ROWS):
                    v = hp0[r]
                    pack_f32(buf, h_off + r * row_bytes, *([v] * n_tensors))
                self.last_hp0 = hp0
                self.last_hp_seq = None
        else:
            hp_seq = tuple(u.hparams for u in updates)
            if self.last_hp_seq != hp_seq:
                pack_f32 = self._pack_row_f32
                h_off = self._hp_byte_off
                row_bytes = self._hp_row_bytes
                for r in range(_HPARAM_ROWS):
                    pack_f32(buf, h_off + r * row_bytes, *(hp[r] for hp in hp_seq))
                self.last_hp_seq = hp_seq
                self.last_hp0 = None
        return self.index, self.hparams, self.num_programs, self.packed


def _resolve_chunk_tables(
    updates: Sequence[_FusedUpdate],
    layout_cache: dict[tuple, _StaticChunkLayout] | None,
    cache_key: tuple | None,
    device: torch.device,
    *,
    reuse_dynamic: bool = False,
) -> tuple[Tensor, Tensor, int, Tensor | None]:
    if layout_cache is not None and cache_key is not None:
        cached = layout_cache.get(cache_key)
        if cached is not None:
            refreshed = cached.try_refresh(updates, reuse_dynamic=reuse_dynamic)
            if refreshed is not None:
                index, hparams, num_programs, packed = refreshed
                if device.type != "cuda":
                    return index.clone(), hparams.clone(), num_programs, None
                return index, hparams, num_programs, packed
        index, hparams, num_programs = _launch_tables(updates)
        layout = _StaticChunkLayout(updates, index, hparams, num_programs, reuse_dynamic=reuse_dynamic)
        layout_cache[cache_key] = layout
        if device.type != "cuda":
            return layout.index.clone(), layout.hparams.clone(), num_programs, None
        return layout.index, layout.hparams, num_programs, layout.packed
    index, hparams, num_programs = _launch_tables(updates)
    return index, hparams, num_programs, None


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    *,
    layout_cache: dict[tuple, _StaticChunkLayout] | None = None,
    cache_key: tuple | None = None,
    reuse_dynamic: bool = False,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    index, hparams, num_programs, packed = _resolve_chunk_tables(
        updates, layout_cache, cache_key, device, reuse_dynamic=reuse_dynamic
    )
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
    reuse_dynamic: bool = False,
) -> None:
    """Step non-empty fp32 ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one launch."""
    device = updates[0].tensors[0].device
    index, hparams, num_programs, packed = _resolve_chunk_tables(
        updates, layout_cache, cache_key, device, reuse_dynamic=reuse_dynamic
    )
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
        self._param_index_cache: dict[str, int] = {}
        # Step-boundary layer-pipelined expert updates (opt-in via configure_step_pipelining).
        self._pipe_param_to_layer: dict[int, int] = {}
        self._pipe_layer_params: dict[int, list[Tensor]] = {}
        self._pipe_min_free_vram_bytes: int = _DEFAULT_PIPE_MIN_FREE_VRAM_BYTES
        self._pipe_streams: dict[int, torch.cuda.Stream] = {}
        self._pipe_pending: dict[
            int, tuple[Any, torch.device | None, list[Any], Callable[[], None] | None, tuple[int, ...]]
        ] = {}
        self._pipe_allow_cpu_for_test: bool = False

    def configure_step_pipelining(
        self,
        layer_expert_params: Sequence[Sequence[Tensor]],
        *,
        min_free_vram_bytes: int = _DEFAULT_PIPE_MIN_FREE_VRAM_BYTES,
        allow_cpu_for_test: bool = False,
    ) -> int:
        """Schedule local expert parameter updates for layers ``1..L-1`` onto a low-priority CUDA stream inside
        :meth:`step` (overlapped with Step ``t+1`` forward), while Layer ``0`` and all non-expert parameters update
        synchronously. Every pipelined update uses the exact finalized global clip coefficient, divisor, skip flag,
        and Philox rounding seeds, and is awaited via :meth:`wait_pipelined_layer` before Layer ``k`` reads its
        weights. Returns the number of pipelined layers."""
        self.flush_pipelined_steps()
        for pid in list(self._pipe_param_to_layer):
            _pipelined_param_registry.pop(pid, None)
        self._pipe_param_to_layer.clear()
        self._pipe_layer_params.clear()
        self._pipe_min_free_vram_bytes = max(0, int(min_free_vram_bytes))
        self._pipe_allow_cpu_for_test = bool(allow_cpu_for_test)

        if not step_pipelined_adamw_enabled() or len(layer_expert_params) < 2:
            return 0

        owned = {id(p) for group in self.param_groups for p in group["params"]}
        opt_ref = weakref.ref(self)
        pipelined_layers = 0
        # Layer 0 runs synchronously so Step t+1 Forward can enter Layer 0 with zero stall.
        for layer_ord in range(1, len(layer_expert_params)):
            valid_params: list[Tensor] = []
            for p in layer_expert_params[layer_ord]:
                if (
                    id(p) in owned
                    and type(p) in _PLAIN_TENSOR_TYPES
                    and p.dtype in (torch.bfloat16, torch.float32)
                    and not (hasattr(p, "_local_tensor") or type(p).__name__ == "DTensor")
                ):
                    valid_params.append(p)
            if not valid_params:
                continue
            self._pipe_layer_params[layer_ord] = valid_params
            for p in valid_params:
                pid = id(p)
                self._pipe_param_to_layer[pid] = layer_ord
                _pipelined_param_registry[pid] = (opt_ref, layer_ord)
            pipelined_layers += 1

        if pipelined_layers > 0:
            _pipelined_optimizers.add(self)
        return pipelined_layers

    def _get_pipe_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._pipe_streams.get(idx)
        if stream is None:
            # Priority 0 (least priority) lets high-priority NCCL/DeepEP collectives preempt smoothly.
            stream = torch.cuda.Stream(device=idx, priority=0)
            self._pipe_streams[idx] = stream
        return stream

    def _can_pipeline_this_step(self) -> bool:
        if not self._pipe_param_to_layer or not step_pipelined_adamw_enabled():
            return False
        if self._pipe_allow_cpu_for_test:
            return True
        if not self._use_triton or not torch.cuda.is_available():
            return False
        sample_dev: torch.device | None = None
        grad_bytes = 0
        for params in self._pipe_layer_params.values():
            for p in params:
                if not p.is_cuda:
                    return False
                if sample_dev is None:
                    sample_dev = p.device
                elif p.device != sample_dev:
                    return False
                g = p.grad
                if g is not None:
                    grad_bytes += g.numel() * g.element_size()
        if sample_dev is None or torch.cuda.is_current_stream_capturing():
            return False
        free_vram, _ = torch.cuda.mem_get_info(sample_dev)
        cached_unused = max(
            0, int(torch.cuda.memory_reserved(sample_dev)) - int(torch.cuda.memory_allocated(sample_dev))
        )
        return (int(free_vram) + cached_unused) >= (self._pipe_min_free_vram_bytes + grad_bytes)

    def wait_pipelined_layer(self, layer_ord: int) -> None:
        """Await any pending step-pipelined expert update bucket covering ``layer_ord`` and release its held refs."""
        entry = self._pipe_pending.pop(layer_ord, None)
        if entry is None:
            return
        ev_done, dev, kept_refs, cpu_thunk, sibling_layers = entry
        for sib in sibling_layers:
            self._pipe_pending.pop(sib, None)
        if cpu_thunk is not None:
            cpu_thunk()
        elif ev_done is not None and dev is not None:
            torch.cuda.current_stream(dev).wait_event(ev_done)
        kept_refs.clear()

    def wait_pipelined_params(self, params: Iterable[Tensor]) -> None:
        """Await pending step-pipelined updates for any parameter in ``params``."""
        if not self._pipe_pending:
            return
        seen: set[int] = set()
        for p in params:
            layer_ord = self._pipe_param_to_layer.get(id(p))
            if layer_ord is not None and layer_ord not in seen:
                seen.add(layer_ord)
                self.wait_pipelined_layer(layer_ord)

    def flush_pipelined_steps(self) -> None:
        """Synchronize and drain all in-flight step-pipelined expert updates (called before checkpoints/eval/step)."""
        if not self._pipe_pending:
            return
        for layer_ord in sorted(self._pipe_pending):
            self.wait_pipelined_layer(layer_ord)

    def state_dict(self) -> dict[str, Any]:
        self.flush_pipelined_steps()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.flush_pipelined_steps()
        super().load_state_dict(state_dict)

    def settle_step(self, skipped: bool) -> None:
        if skipped and self._pipe_pending:
            self.flush_pipelined_steps()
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
        # In-place zero_grad(set_to_none=False) mutates grad buffers in place and must wait for opt_stream;
        # set_to_none=True drops attribute refs safely while _pipe_pending + record_stream keep buffers alive.
        if not set_to_none and self._pipe_pending:
            self.flush_pipelined_steps()
        # Scales/divisors deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._grad_divisors.clear()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        if self._pipe_pending:
            self.flush_pipelined_steps()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        grad_divisors, self._grad_divisors = self._grad_divisors, {}
        skip = self._take_step_skip(self.param_groups)
        scale_cache: dict[tuple[torch.device, float], Tensor | None] = {}

        def resolve_scale(device: torch.device, divisor: float) -> Tensor | None:
            if divisor == 1.0:
                return grad_scale
            key = (device, divisor)
            if key not in scale_cache:
                inv = _inv_divisor_scalar(device, divisor)
                scale_cache[key] = inv if grad_scale is None else grad_scale * inv
            return scale_cache[key]

        pipeline_active = self._can_pipeline_this_step()
        pipe_map = self._pipe_param_to_layer if pipeline_active else None
        pipe_triton_by_layer: dict[int, dict[tuple[str, tuple], list[_FusedUpdate]]] = defaultdict(
            lambda: defaultdict(list)
        )
        pipe_cpu_thunks_by_layer: dict[int, list[Callable[[], None]]] = defaultdict(list)

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        chunk_ordinals: dict[tuple, int] = defaultdict(int)
        layout_cache = self._static_chunk_layouts
        reuse_dynamic = adamw_bf16_launch_plan_reuse_enabled()
        param_idx_cache = self._param_index_cache
        fused_params = []
        plain_types = _PLAIN_TENSOR_TYPES
        divisor = _DIVISIBILITY_VAL
        launch_caps: dict[torch.device, int] = {}
        param_index_fn = sr_param_index
        splitmix_fn = _splitmix64
        seed_mask = _SR_SEED_MASK
        use_triton = self._use_triton
        state_map = self.state
        has_divisors = bool(grad_divisors)
        for group in self.param_groups:
            # Hoist group scalars and cache per-step hyperparameters + SplitMix64 step keys across sibling params.
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            eps = group["eps"]
            wd = group["weight_decay"]
            wd_factor = 1.0 - lr * wd
            omb1 = 1.0 - beta1
            omb2 = 1.0 - beta2
            bf16_hp_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            fp32_hp_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            step_mix_cache: dict[int, int] = {}

            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = state_map[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"] + 1
                state["step"] = step
                grad = p.grad
                if grad is None:
                    continue

                grad_divisor = grad_divisors.get(id(p), 1.0) if has_divisors else 1.0
                pipe_layer_ord = pipe_map.get(id(p)) if pipe_map is not None else None

                if use_triton and p.is_cuda:
                    if p.dtype == torch.bfloat16:
                        fused_params.append(p)
                        local_p = p if type(p) in plain_types else to_local(p)
                        n = local_p.numel()
                        if not n:
                            continue
                        hp = bf16_hp_cache.get(step)
                        if hp is None:
                            hp = (
                                beta1,
                                beta2,
                                lr / (1.0 - beta1**step),
                                math.sqrt(1.0 - beta2**step),
                                eps,
                                wd_factor,
                                omb1,
                                omb2,
                            )
                            bf16_hp_cache[step] = hp
                            step_mix_cache[step] = splitmix_fn(_SR_KEY ^ step)
                        p_idx = param_idx_cache.get(name)
                        if p_idx is None:
                            p_idx = param_index_fn(name)
                            param_idx_cache[name] = p_idx
                        seed = splitmix_fn(step_mix_cache[step] ^ p_idx) & seed_mask
                        local_g = grad if type(grad) in plain_types else to_local(grad)
                        ea = state["exp_avg"]
                        easq = state["exp_avg_sq"]
                        local_ea = ea if type(ea) in plain_types else to_local(ea)
                        local_easq = easq if type(easq) in plain_types else to_local(easq)
                        div = (
                            n % divisor == 0,
                            local_p.data_ptr() % divisor == 0,
                            local_g.data_ptr() % divisor == 0,
                            local_ea.data_ptr() % divisor == 0,
                            local_easq.data_ptr() % divisor == 0,
                        )
                        dev = local_p.device
                        key = (
                            (dev, local_p.dtype),
                            (local_g.device, local_g.dtype),
                            (local_ea.device, local_ea.dtype),
                            (local_easq.device, local_easq.dtype),
                            div,
                        )
                        launch_key = (key, grad_divisor)
                        update = _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp, seed, div)
                        if pipe_layer_ord is not None:
                            pipe_triton_by_layer[pipe_layer_ord][("bf16", launch_key)].append(update)
                            continue
                        launch = pending[launch_key]
                        launch.append(update)
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            ord_key = ("bf16", launch_key)
                            ord_idx = chunk_ordinals[ord_key]
                            chunk_ordinals[ord_key] = ord_idx + 1
                            _fused_adam_bf16_step(
                                launch,
                                resolve_scale(dev, grad_divisor),
                                skip,
                                layout_cache=layout_cache,
                                cache_key=(ord_key, ord_idx),
                                reuse_dynamic=reuse_dynamic,
                            )
                            launch.clear()
                        continue
                    if _supports_fused_fp32(p, state):
                        fused_params.append(p)
                        local_p = p if type(p) in plain_types else to_local(p)
                        n = local_p.numel()
                        if not n:
                            continue
                        hp_f32 = fp32_hp_cache.get(step)
                        if hp_f32 is None:
                            hp_f32 = (
                                beta1,
                                beta2,
                                lr / (1.0 - beta1**step),
                                1.0 / math.sqrt(1.0 - beta2**step),
                                eps,
                                wd_factor,
                                omb1,
                                omb2,
                            )
                            fp32_hp_cache[step] = hp_f32
                        local_g = grad if type(grad) in plain_types else to_local(grad)
                        ea = state["exp_avg"]
                        easq = state["exp_avg_sq"]
                        local_ea = ea if type(ea) in plain_types else to_local(ea)
                        local_easq = easq if type(easq) in plain_types else to_local(easq)
                        div = (
                            n % divisor == 0,
                            local_p.data_ptr() % divisor == 0,
                            local_g.data_ptr() % divisor == 0,
                            local_ea.data_ptr() % divisor == 0,
                            local_easq.data_ptr() % divisor == 0,
                        )
                        dev = local_p.device
                        key = (
                            (dev, local_p.dtype),
                            (local_g.device, local_g.dtype),
                            (local_ea.device, local_ea.dtype),
                            (local_easq.device, local_easq.dtype),
                            div,
                        )
                        launch_key = (key, grad_divisor)
                        update = _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_f32, 0, div)
                        if pipe_layer_ord is not None:
                            pipe_triton_by_layer[pipe_layer_ord][("fp32", launch_key)].append(update)
                            continue
                        launch = pending_fp32[launch_key]
                        launch.append(update)
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            ord_key = ("fp32", launch_key)
                            ord_idx = chunk_ordinals[ord_key]
                            chunk_ordinals[ord_key] = ord_idx + 1
                            _fused_adam_fp32_step(
                                launch,
                                resolve_scale(dev, grad_divisor),
                                skip,
                                layout_cache=layout_cache,
                                cache_key=(ord_key, ord_idx),
                                reuse_dynamic=reuse_dynamic,
                            )
                            launch.clear()
                        continue
                step_size = lr / (1.0 - beta1**step)
                bc2_sqrt = math.sqrt(1.0 - beta2**step)
                eff_scale = resolve_scale(to_local(grad).device, grad_divisor)
                if p.dtype == torch.bfloat16:
                    p_idx = param_idx_cache.get(name)
                    if p_idx is None:
                        p_idx = param_index_fn(name)
                        param_idx_cache[name] = p_idx
                    seeds = sr_seed_pair(_SR_KEY, step, p_idx)
                    if pipe_layer_ord is not None and self._pipe_allow_cpu_for_test:
                        # Capture strong ref to grad so zero_grad(set_to_none=True) can clear p.grad immediately.
                        ea_ref = state["exp_avg"]
                        easq_ref = state["exp_avg_sq"]
                        pipe_cpu_thunks_by_layer[pipe_layer_ord].append(
                            lambda _p=p,
                            _g=grad,
                            _ea=ea_ref,
                            _easq=easq_ref,
                            _ss=step_size,
                            _bc=bc2_sqrt,
                            _e=eps,
                            _wf=wd_factor,
                            _b1=beta1,
                            _b2=beta2,
                            _sd=seeds,
                            _sc=eff_scale,
                            _sk=skip: (
                                _eager_adam_bf16_step(_p, _g, _ea, _easq, _ss, _bc, _e, _wf, _b1, _b2, _sd, _sc, _sk)
                            )
                        )
                        continue
                    _eager_adam_bf16_step(
                        p,
                        grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        seeds,
                        eff_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(grad), eff_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=omb1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=omb2)
                if wd != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for launch_key, launch in pending.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("bf16", launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                _fused_adam_bf16_step(
                    launch,
                    resolve_scale(dev, launch_key[1]),
                    skip,
                    layout_cache=layout_cache,
                    cache_key=(ord_key, ord_idx),
                    reuse_dynamic=reuse_dynamic,
                )
        for launch_key, launch in pending_fp32.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("fp32", launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                _fused_adam_fp32_step(
                    launch,
                    resolve_scale(dev, launch_key[1]),
                    skip,
                    layout_cache=layout_cache,
                    cache_key=(ord_key, ord_idx),
                    reuse_dynamic=reuse_dynamic,
                )

        # Launch pipelined expert layers (1..L-1) coalesced into 5 forward-order buckets onto low-priority opt_stream
        # with uncapped full-grid launches (max_programs=0) so they overlap cleanly with Step t+1 Forward while
        # cutting 22 per-layer Triton launches -> 5 coalesced launches per step.
        if pipe_triton_by_layer:
            first_group = next(iter(pipe_triton_by_layer.values()))
            first_updates = next(iter(first_group.values()))
            pipe_dev = first_updates[0].tensors[0].device
            cur_stream = torch.cuda.current_stream(pipe_dev)
            opt_stream = self._get_pipe_stream(pipe_dev)
            ev_ready = torch.cuda.Event()
            ev_ready.record(cur_stream)
            opt_stream.wait_event(ev_ready)
            if skip is not None:
                skip.record_stream(opt_stream)
            if grad_scale is not None:
                grad_scale.record_stream(opt_stream)
            layer_buckets_plan = _build_pipeline_layer_buckets(sorted(pipe_triton_by_layer))
            for bucket_idx, bucket_layers in enumerate(layer_buckets_plan):
                kept_refs: list[Any] = []
                if skip is not None:
                    kept_refs.append(skip)
                if grad_scale is not None:
                    kept_refs.append(grad_scale)
                merged_buckets: dict[tuple[str, tuple], list[_FusedUpdate]] = defaultdict(list)
                for layer_ord in bucket_layers:
                    for b_key, updates_k in pipe_triton_by_layer[layer_ord].items():
                        merged_buckets[b_key].extend(updates_k)
                with torch.cuda.stream(opt_stream):
                    for (kind, launch_key), updates_k in merged_buckets.items():
                        dev = updates_k[0].tensors[0].device
                        eff_scale = resolve_scale(dev, launch_key[1])
                        if eff_scale is not None:
                            eff_scale.record_stream(opt_stream)
                            kept_refs.append(eff_scale)
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        for u in updates_k:
                            for t in u.tensors:
                                t.record_stream(opt_stream)
                            kept_refs.append(u.tensors[1])
                        for start in range(0, len(updates_k), cap):
                            chunk = updates_k[start : start + cap]
                            c_key = ("pipe_bucket", bucket_idx, kind, launch_key, start)
                            if kind == "bf16":
                                _fused_adam_bf16_step(
                                    chunk,
                                    eff_scale,
                                    skip,
                                    layout_cache=layout_cache,
                                    cache_key=c_key,
                                    reuse_dynamic=reuse_dynamic,
                                )
                            else:
                                _fused_adam_fp32_step(
                                    chunk,
                                    eff_scale,
                                    skip,
                                    layout_cache=layout_cache,
                                    cache_key=c_key,
                                    reuse_dynamic=reuse_dynamic,
                                )
                    ev_done = torch.cuda.Event()
                    ev_done.record(opt_stream)
                entry = (ev_done, pipe_dev, kept_refs, None, bucket_layers)
                for layer_ord in bucket_layers:
                    self._pipe_pending[layer_ord] = entry

        if pipe_cpu_thunks_by_layer:
            for bucket_layers in _build_pipeline_layer_buckets(sorted(pipe_cpu_thunks_by_layer)):
                thunks = [fn for layer_ord in bucket_layers for fn in pipe_cpu_thunks_by_layer[layer_ord]]

                def _run_bucket_thunks(_thunks=thunks) -> None:
                    for fn in _thunks:
                        fn()

                entry = (None, None, [], _run_bucket_thunks, bucket_layers)
                for layer_ord in bucket_layers:
                    self._pipe_pending[layer_ord] = entry

        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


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
