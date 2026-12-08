"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import contextlib
import functools
import logging
import math
import struct
import weakref
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_flag, env_int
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
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; 32 blocks halves CTA scheduling & binary-search overhead while
# keeping >2,000 CTAs/SM on Hopper/Blackwell.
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
# Ring size for reusable pinned+device packed launch staging buffers (~2.8 MiB pinned + ~2.8 MiB device per GPU),
# sized so step-boundary layer-pipelined expert updates never stall waiting on in-flight slots.
_STAGING_POOL_SLOTS = 128
_PLAIN_TENSOR_TYPES = (Tensor, torch.nn.Parameter)
_PACK_F32 = struct.Struct("=f").pack
_inv_divisor_scalars: dict[tuple[torch.device, float], Tensor] = {}
_sm_count_cache: dict[int, int] = {}
# Active optimizers carrying in-flight step-boundary pipelined expert updates, plus O(1) lookup by layer key id.
_active_pipelined_optimizers: weakref.WeakSet["AdamWBF16"] = weakref.WeakSet()
_layer_key_to_optimizer: dict[int, weakref.ReferenceType["AdamWBF16"]] = {}

# VRAM headroom margins (bytes) for deciding how many EP expert layers to pipeline across the step boundary:
# full pipelining holds layers 1..L-1 grads alive into Step t+1 forward (~8.9 GiB on 20B EP2, ~2.2 GiB on EP8).
_PIPE_FULL_HEADROOM_BYTES = 18 * (1024**3)
_PIPE_HALF_HEADROOM_BYTES = 12 * (1024**3)
# Exponentially growing forward-order bucket sizes coalescing 23 pipelined layers (1..23) into 5 launches
# ([1..2], [3..6], [7..10], [11..16], [17..23]) so each bucket finishes well ahead of its first layer.
_PIPELINE_BUCKET_SIZES: tuple[int, ...] = (2, 4, 4, 6)


def _cached_sm_count(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_count_cache.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_count_cache[idx] = count
    return count


def _pipe_max_programs(device: torch.device) -> int:
    """Optional CTA cap for pipelined ``opt_stream`` launches (default ``0`` = uncapped full-grid launch).

    Live H200 profiling showed capping AdamWBF16 at 44/132 SMs stretched optimizer kernel time from
    ~34 ms/step to ~162 ms/step (+128 ms/step regression) due to HBM3e bandwidth under-saturation.
    Keep uncapped by default while preserving explicit ``HALO_ADAMW_PIPE_MAX_PROGRAMS`` tuning.
    """
    del device
    return max(0, env_int("HALO_ADAMW_PIPE_MAX_PROGRAMS", 0))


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


def _build_pipeline_launch_plan(layers: tuple[tuple[int, tuple, tuple], ...]) -> tuple:
    """Group forward-ordered layers by the launch signatures present in each bucket."""
    signatures = {layer: (bf16, fp32) for layer, bf16, fp32 in layers}
    plan = []
    for bucket in _build_pipeline_layer_buckets(tuple(signatures)):
        launches = []
        for kind, dtype_idx in (("bf16", 0), ("fp32", 1)):
            sources = defaultdict(list)
            for layer in bucket:
                for key in signatures[layer][dtype_idx]:
                    sources[key].append(layer)
            launches.extend((kind, key, tuple(indices)) for key, indices in sources.items())
        plan.append((bucket, tuple(launches)))
    return tuple(plan)


class _PendingPipelinedLayer:
    """In-flight coalesced expert optimizer bucket queued on the dedicated optimizer stream (or deferred on CPU test
    mode). References to gradients, scales, and skip flags remain alive until the consumer stream waits on ``event``."""

    __slots__ = ("cpu_callback", "device", "event", "refs", "sibling_key_ids", "version")

    def __init__(
        self,
        *,
        device: torch.device,
        event: Any = None,
        refs: tuple[Any, ...] = (),
        cpu_callback: Any = None,
        sibling_key_ids: tuple[int, ...] = (),
        version: int | None = None,
    ) -> None:
        self.device = device
        self.event = event
        self.refs = refs
        self.cpu_callback = cpu_callback
        self.sibling_key_ids = sibling_key_ids
        self.version = version


def pipelined_expert_adamw_enabled() -> bool:
    """Whether step-boundary layer-pipelined expert AdamW overlap is enabled (default on)."""
    return env_flag("HALO_PIPELINED_EXPERT_ADAMW", default=True)


def _effective_pipeline_free_bytes(
    mem_free: int,
    mem_reserved: int,
    cur_allocated: int,
    max_allocated: int,
) -> int:
    """Estimate free headroom at peak step memory rather than post-backward step() trough so workloads operating
    near the VRAM ceiling during forward/backward stay synchronous and avoid cross-stream allocator fragmentation."""
    peak_allocated = max(cur_allocated, max_allocated)
    return max(0, mem_free + mem_reserved - peak_allocated)


def _select_pipeline_start_idx(
    num_layers: int,
    effective_free_bytes: int,
    pipe_grad_bytes: int,
    *,
    any_uninitialized: bool,
) -> int | None:
    """Choose the first layer index (``1..num_layers-1``) to overlap asynchronously with Step ``t+1`` forward.

    Step 1 (uninitialized moments) always runs synchronously on the default stream so moment tensors are never
    allocated on a secondary stream. Under tight memory, automatically narrows to the upper half or disables
    pipelining so peak VRAM stays bounded."""
    if num_layers < 2 or any_uninitialized:
        return None
    if effective_free_bytes >= pipe_grad_bytes + _PIPE_FULL_HEADROOM_BYTES:
        return 1
    half_idx = max(1, num_layers // 2)
    half_grad_bytes = (pipe_grad_bytes * (num_layers - half_idx)) // max(1, num_layers - 1)
    if effective_free_bytes >= half_grad_bytes + _PIPE_HALF_HEADROOM_BYTES:
        return half_idx
    return None


def wait_for_pipelined_layer(layer_key: Any) -> bool:
    """Wait on the current stream for any in-flight pipelined optimizer update belonging to ``layer_key``.

    Returns ``True`` if the layer had a readiness dependency, ``False`` otherwise."""
    opt_ref = _layer_key_to_optimizer.get(id(layer_key))
    if opt_ref is None:
        return False
    opt = opt_ref()
    if opt is None:
        _layer_key_to_optimizer.pop(id(layer_key), None)
        return False
    return opt.wait_for_layer(layer_key)


def flush_all_pipelined_optimizers() -> int:
    """Synchronize all in-flight step-boundary pipelined expert updates across every live :class:`AdamWBF16`."""
    flushed = 0
    for opt in list(_active_pipelined_optimizers):
        flushed += opt.flush_pipelined_steps()
    return flushed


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
        "in_flight",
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
        with torch.cuda.device(device):
            self.event = torch.cuda.Event()
        self.used = False
        self.in_flight = False


class _LaunchStagingPool:
    """Per-device ring of :class:`_LaunchStagingSlot` instances eliminating per-step ``pin_memory()`` and device
    table allocations."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_LaunchStagingSlot] = []
        self._cursor = 0

    def acquire(self, num_tensors: int) -> _LaunchStagingSlot:
        needed = max(_MAX_TENSORS_PER_LAUNCH, num_tensors)
        # Reuse any already-completed, non-in-flight slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N while backward/clip drains on GPU. Marking ``in_flight=True``
        # before returning guarantees back-to-back pre-staging across multiple pipelined layers never aliases a slot.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if not slot.in_flight and (not slot.used or slot.event.query()):
                self._cursor = (idx + 1) % n_slots
                if slot.capacity < needed:
                    slot = _LaunchStagingSlot(self._device, needed)
                    self._slots[idx] = slot
                slot.in_flight = True
                return slot
        if n_slots < _STAGING_POOL_SLOTS:
            slot = _LaunchStagingSlot(self._device, needed)
            slot.in_flight = True
            self._slots.append(slot)
            self._cursor = 0
            return slot
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if slot.in_flight:
                continue
            self._cursor = (idx + 1) % n_slots
            if slot.used and not slot.event.query():
                slot.event.synchronize()
            if slot.capacity < needed:
                slot = _LaunchStagingSlot(self._device, needed)
                self._slots[idx] = slot
            slot.in_flight = True
            return slot
        # Every slot in the pool is currently staged and awaiting launch: grow rather than aliasing an in-flight slot.
        slot = _LaunchStagingSlot(self._device, needed)
        slot.in_flight = True
        self._slots.append(slot)
        return slot


_staging_pools: dict[torch.device, _LaunchStagingPool] = {}


def _stage_launch_tables(
    device: torch.device, index: Tensor, hparams: Tensor
) -> tuple[Tensor, Tensor, _LaunchStagingSlot | None]:
    """Copy host launch tables onto ``device`` via one packed 16-byte-aligned async H2D DMA from a reusable
    pinned+device staging slot (zero per-step ``cudaHostAlloc`` or ``torch.empty``), falling back cleanly off CUDA
    or during CUDA graph capture."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return index.to(device), hparams.to(device), None
    if torch.cuda.is_current_stream_capturing():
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
    try:
        idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(k)
        slot.pinned_packed[:idx_i64].view(_INDEX_ROWS, k).copy_(index)
        slot.pinned_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k).copy_(hparams)
        slot.dev_packed[:used_i64].copy_(slot.pinned_packed[:used_i64], non_blocking=True)
        dev_index = slot.dev_packed[:idx_i64].view(_INDEX_ROWS, k)
        dev_hparams = slot.dev_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k)
        return dev_index, dev_hparams, slot
    except Exception:
        _release_aborted_staging_slot(slot)
        raise


def _finish_staging_slot(
    slot: _LaunchStagingSlot | None,
    device: torch.device,
    *,
    stream: Any = None,
) -> None:
    if slot is not None:
        slot.event.record(stream if stream is not None else torch.cuda.current_stream(device))
        slot.used = True
        slot.in_flight = False


def _release_aborted_staging_slot(slot: _LaunchStagingSlot | None) -> None:
    """Clear ``in_flight`` on an acquired slot that never reached kernel launch (exception unwind)."""
    if slot is not None:
        slot.in_flight = False


def _stage_packed_chunks(
    device: torch.device,
    chunks: Sequence[tuple[int, Tensor, Tensor, Tensor | None]],
) -> tuple[list[tuple[Tensor, Tensor]], _LaunchStagingSlot | None]:
    """Pack multiple launch tables (16-byte aligned) into ONE reusable pinned+device staging slot and upload them in
    a single non-blocking H2D DMA on the current stream."""
    if not chunks:
        return [], None
    if device.type != "cuda" or not torch.cuda.is_available():
        return [(idx.to(device), hp.to(device)) for _, idx, hp, _ in chunks], None
    if torch.cuda.is_current_stream_capturing():
        views = [
            (idx.pin_memory().to(device, non_blocking=True), hp.pin_memory().to(device, non_blocking=True))
            for _, idx, hp, _ in chunks
        ]
        return views, None

    offsets: list[tuple[int, int, int, int, int, int]] = []
    total_i64 = 0
    for k, _, _, _ in chunks:
        idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(k)
        # Round every chunk stride up to an even int64 count so every chunk base is 16-byte aligned.
        stride_i64 = ((used_i64 + 1) // 2) * 2
        offsets.append((total_i64, k, idx_i64, hp_off_i64, hp_i64, used_i64))
        total_i64 += stride_i64

    # Capacity in tensors: each tensor uses 11 int64 (7 index + 4 hparam); +2 margin guarantees >= total_i64.
    needed_tensors = max(_MAX_TENSORS_PER_LAUNCH, (total_i64 + 10) // 11 + 2)
    pool = _staging_pools.get(device)
    if pool is None:
        pool = _LaunchStagingPool(device)
        _staging_pools[device] = pool
    slot = pool.acquire(needed_tensors)
    try:
        pinned = slot.pinned_packed
        for (base, k, idx_i64, hp_off_i64, hp_i64, used_i64), (_, idx, hp, packed) in zip(
            offsets, chunks, strict=True
        ):
            if packed is not None and packed.numel() == used_i64:
                pinned[base : base + used_i64].copy_(packed)
            else:
                pinned[base : base + idx_i64].view(_INDEX_ROWS, k).copy_(idx)
                pinned[base + hp_off_i64 : base + hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k).copy_(
                    hp
                )

        slot.dev_packed[:total_i64].copy_(pinned[:total_i64], non_blocking=True)
        dev_packed = slot.dev_packed
        views = [
            (
                dev_packed[base : base + idx_i64].view(_INDEX_ROWS, k),
                dev_packed[base + hp_off_i64 : base + hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k),
            )
            for base, k, idx_i64, hp_off_i64, hp_i64, _ in offsets
        ]
        return views, slot
    except Exception:
        _release_aborted_staging_slot(slot)
        raise


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks_for_pid(
    pid,
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot ``pid`` steps, its element count and the range ``[first, end)`` of its blocks."""
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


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
    """SM90 HBM3e streaming variant of :func:`_adam_bf16_sr_kernel`: identical math, FMA order, and Philox SR
    rounding with ``evict_first`` streaming loads/stores and an unmasked fast-path when ``NO_TAIL`` holds."""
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


@triton.jit(do_not_specialize=["num_tensors", "total_programs"])
def _adam_bf16_sr_streaming_capped_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    total_programs,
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
    """SM-capped persistent grid-stride variant of :func:`_adam_bf16_sr_streaming_kernel` for ``opt_stream``
    pipelined updates: executes every logical ``pid in [0, total_programs)`` bit-identically while capping active
    CTAs so ``default_stream`` GEMMs, Attention, and collectives execute concurrently."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    if HAS_SKIP:  # noqa: SIM108 - Triton constexpr branch pruning
        eff_total = tl.where(tl.load(skip_ptr), 0, total_programs)
    else:
        eff_total = total_programs
    grid_size = tl.num_programs(0)
    for pid in range(tl.program_id(0), eff_total, grid_size):
        tensor, n_elements, first_block, end_block = _program_blocks_for_pid(
            pid, index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
        )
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
                tl.store(
                    easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), eviction_policy="evict_first"
                )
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


@triton.jit(do_not_specialize=["num_tensors", "total_programs"])
def _adam_bf16_sr_capped_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    total_programs,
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
    """SM-capped persistent grid-stride variant of :func:`_adam_bf16_sr_kernel` for non-SM90 ``opt_stream`` steps."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    if HAS_SKIP:  # noqa: SIM108 - Triton constexpr branch pruning
        eff_total = tl.where(tl.load(skip_ptr), 0, total_programs)
    else:
        eff_total = total_programs
    grid_size = tl.num_programs(0)
    for pid in range(tl.program_id(0), eff_total, grid_size):
        tensor, n_elements, first_block, end_block = _program_blocks_for_pid(
            pid, index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
        )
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

            one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
            one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
            ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
            easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

            r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
            bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
            easq_noise = (bits >> 16).to(tl.int32)
            rand_noise = (bits & 0xFFFF).to(tl.int32)
            tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

            p = p * wd_factor
            denom = tl.math.sqrt(easq) / bc2_sqrt + eps
            p = p - step_size * ea / denom
            tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors", "total_programs"])
def _adam_fp32_capped_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    total_programs,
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
    """SM-capped persistent grid-stride variant of :func:`_adam_fp32_kernel` for ``opt_stream`` pipelined updates."""
    if HAS_SKIP:  # noqa: SIM108 - Triton constexpr branch pruning
        eff_total = tl.where(tl.load(skip_ptr), 0, total_programs)
    else:
        eff_total = total_programs
    grid_size = tl.num_programs(0)
    for pid in range(tl.program_id(0), eff_total, grid_size):
        tensor, n_elements, first_block, end_block = _program_blocks_for_pid(
            pid, index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
        )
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


@functools.lru_cache(maxsize=4096)
def _cached_param_index(name: str) -> int:
    return sr_param_index(name)


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    *,
    hparams_cache: dict[tuple[int, int], tuple[float, ...]] | None = None,
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, _cached_param_index(name))[0]
    cache_key = (id(group), step)
    hparams = hparams_cache.get(cache_key) if hparams_cache is not None else None
    if hparams is None:
        beta1, beta2 = group["betas"]
        hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
        if hparams_cache is not None:
            hparams_cache[cache_key] = hparams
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


def _fused_fp32_update(
    p: Tensor,
    state: dict,
    group: dict,
    *,
    hparams_cache: dict[tuple[int, int], tuple[float, ...]] | None = None,
) -> _FusedUpdate:
    """Per-tensor record for ``_adam_fp32_kernel``; stores ``1.0 / bc2_sqrt`` from float64 in ``_ROW_BC2_SQRT`` to
    match CUDA ATen's scalar-division reciprocal."""
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    cache_key = (id(group), step)
    hparams = hparams_cache.get(cache_key) if hparams_cache is not None else None
    if hparams is None:
        beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
        hparams = (beta1, beta2, step_size, 1.0 / bc2_sqrt, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
        if hparams_cache is not None:
            hparams_cache[cache_key] = hparams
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
    if _adam_bf16_sr_kernel is _ADAM_BF16_SR_KERNEL_ORIG and _use_streaming_bf16_kernel(p.device):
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
        return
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


def _launch_fused_capped(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    max_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    """SM-capped persistent grid-stride launch for pipelined ``opt_stream`` bf16 updates."""
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    if max_programs <= 0 or num_programs <= max_programs:
        _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, table_size)
        return
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    grid = (max_programs,)
    if _adam_bf16_sr_kernel is _ADAM_BF16_SR_KERNEL_ORIG and _use_streaming_bf16_kernel(p.device):
        _adam_bf16_sr_streaming_capped_kernel[grid](
            p,
            grad,
            exp_avg,
            exp_avg_sq,
            index,
            hparams,
            len(updates),
            num_programs,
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
        return
    _adam_bf16_sr_capped_kernel[grid](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        num_programs,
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


def _launch_fused_fp32_capped(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    max_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    """SM-capped persistent grid-stride launch for pipelined ``opt_stream`` fp32 updates."""
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    if max_programs <= 0 or num_programs <= max_programs:
        _launch_fused_fp32(updates, index, hparams, num_programs, grad_scale, skip, table_size)
        return
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_fp32_capped_kernel[(max_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        num_programs,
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


class _StaticChunkLayout:
    """Cached static index/hparam host layout for one multi-tensor chunk across steady-state steps.

    Weights (``p``) and optimizer moments (``exp_avg``, ``exp_avg_sq``) retain fixed addresses and sizes across steps,
    so steady-state steps refresh only per-step ``grad`` element offsets, Philox seeds, and scalar hparams in place
    inside one pre-packed int64 host buffer via zero-allocation ``struct.pack_into``."""

    __slots__ = (
        "_buf",
        "_grad_byte_off",
        "_hp_byte_off",
        "_hp_row_bytes",
        "_pack_row_f32",
        "_pack_row_i64",
        "_seed_byte_off",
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
    ) -> None:
        n_tensors = len(updates)
        self.param_ids = tuple(id(u.param) for u in updates)
        self.p_ptrs = tuple(u.tensors[0].data_ptr() for u in updates)
        self.ea_ptrs = tuple(u.tensors[2].data_ptr() for u in updates)
        self.easq_ptrs = tuple(u.tensors[3].data_ptr() for u in updates)
        self.numels = tuple(u.tensors[0].numel() for u in updates)
        self.grad_elem_size = updates[0].tensors[1].element_size()
        idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(n_tensors)
        packed = torch.empty(used_i64, dtype=torch.int64)
        idx_view = packed[:idx_i64].view(_INDEX_ROWS, n_tensors)
        hp_view = packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, n_tensors)
        idx_view.copy_(index)
        hp_view.copy_(hparams)
        self.packed = packed
        self.index = idx_view
        self.hparams = hp_view
        self._buf = memoryview(packed.numpy()).cast("B")
        self._seed_byte_off = _ROW_SEED.value * n_tensors * 8
        self._grad_byte_off = _ROW_GRAD.value * n_tensors * 8
        self._hp_byte_off = hp_off_i64 * 8
        self._hp_row_bytes = n_tensors * 4
        self._pack_row_i64 = struct.Struct(f"={n_tensors}q").pack_into
        self._pack_row_f32 = struct.Struct(f"={n_tensors}f").pack_into
        self.num_programs = num_programs
        hp0 = updates[0].hparams
        self.last_hp0 = hp0 if all(u.hparams is hp0 for u in updates) else None
        self.last_hp_seq = None if self.last_hp0 is not None else tuple(u.hparams for u in updates)

    def try_refresh(self, updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int] | None:
        n_tensors = len(updates)
        if n_tensors != len(self.param_ids):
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
            tp, tg, tea, teasq = u.tensors
            n = numels[i]
            if (
                tp.data_ptr() != p_ptrs[i]
                or tea.data_ptr() != ea_ptrs[i]
                or teasq.data_ptr() != easq_ptrs[i]
                or tp.numel() != n
                or tg.numel() != n
                or tea.numel() != n
                or teasq.numel() != n
                or not tp.is_contiguous()
                or not tg.is_contiguous()
                or not tea.is_contiguous()
                or not teasq.is_contiguous()
            ):
                return None
            dg = tg.data_ptr() - bg
            if dg % sg:
                return None
            grad_offs[i] = dg // sg
            seeds[i] = u.seed

        buf = self._buf
        pack_row = self._pack_row_i64
        pack_row(buf, self._seed_byte_off, *seeds)
        pack_row(buf, self._grad_byte_off, *grad_offs)
        hp0 = updates[0].hparams
        if all(u.hparams is hp0 for u in updates):
            if self.last_hp0 != hp0:
                h_off = self._hp_byte_off
                row_bytes = self._hp_row_bytes
                pack_f32 = _PACK_F32
                for r, val in enumerate(hp0):
                    b = h_off + r * row_bytes
                    buf[b : b + row_bytes] = pack_f32(val) * n_tensors
                self.last_hp0 = hp0
                self.last_hp_seq = None
        else:
            hp_seq = tuple(u.hparams for u in updates)
            if self.last_hp_seq != hp_seq:
                h_off = self._hp_byte_off
                row_bytes = self._hp_row_bytes
                pack_f32_row = self._pack_row_f32
                for r in range(_HPARAM_ROWS):
                    pack_f32_row(buf, h_off + r * row_bytes, *(h[r] for h in hp_seq))
                self.last_hp_seq = hp_seq
            self.last_hp0 = None
        return self.index, self.hparams, self.num_programs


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
                index, hparams, num_programs = refreshed
                if device.type != "cuda":
                    return index.clone(), hparams.clone(), num_programs, None
                return index, hparams, num_programs, cached.packed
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
    index, hparams, num_programs = _resolve_chunk_tables(updates, layout_cache, cache_key, device)
    index, hparams, slot = _stage_launch_tables(device, index, hparams)
    try:
        _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))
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
    index, hparams, num_programs = _resolve_chunk_tables(updates, layout_cache, cache_key, device)
    index, hparams, slot = _stage_launch_tables(device, index, hparams)
    try:
        _launch_fused_fp32(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))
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


def _eager_adam_fp32_step(
    p: Tensor,
    grad: Tensor,
    exp_avg_state: Tensor,
    exp_avg_sq_state: Tensor,
    param_scale: Tensor | None,
    skip: Tensor | None,
    beta1: float,
    beta2: float,
    wd: float,
    wd_factor: float,
    eps: float,
    omb1: float,
    omb2: float,
    bc2_sqrt: float,
    step_size: float,
    flagged_operands: dict[torch.dtype, tuple[Tensor, ...]],
) -> None:
    """Pointwise fp32 eager step operating on local shards so FSDP2 DTensors and plain tensors share one path."""
    # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
    # so the pointwise update on local shards writes through.
    p_data = to_local(p).detach()
    exp_avg = to_local(exp_avg_state)
    exp_avg_sq = to_local(exp_avg_sq_state)
    grad_fp32 = _scaled_grad(to_local(grad), param_scale).float()
    ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
    if skip is not None:
        if p_data.dtype not in flagged_operands:
            flagged_operands[p_data.dtype] = _flagged_fp32_operands(skip, p_data.dtype, beta1, beta2, wd_factor, eps)
        skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
        grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
    exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=omb1)
    exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=omb2)
    if wd != 0.0:
        p_data.mul_(p_decay)
    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
    p_data.addcdiv_(exp_avg, denom, value=-step_size)


def _build_fused_update(
    p: Tensor,
    local_p: Tensor,
    numel: int,
    grad: Tensor,
    state: dict[str, Any],
    hparams: tuple[float, float, float, float, float, float, float, float],
    seed: int,
    grad_divisor: float,
) -> tuple[torch.device, tuple, _FusedUpdate]:
    """Assemble one fused launch entry, its device, and its grouping key from local tensor shards."""
    plain_types = _PLAIN_TENSOR_TYPES
    div_align = _DIVISIBILITY_VAL
    local_g = grad if type(grad) in plain_types else to_local(grad)
    ea = state["exp_avg"]
    easq = state["exp_avg_sq"]
    local_ea = ea if type(ea) in plain_types else to_local(ea)
    local_easq = easq if type(easq) in plain_types else to_local(easq)
    div = (
        numel % div_align == 0,
        local_p.data_ptr() % div_align == 0,
        local_g.data_ptr() % div_align == 0,
        local_ea.data_ptr() % div_align == 0,
        local_easq.data_ptr() % div_align == 0,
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
    return dev, launch_key, _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hparams, seed, div)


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
        self._pipelined_layers: list[tuple[Any, set[int]]] = []
        self._param_to_pipe_layer_idx: dict[int, int] = {}
        self._pending_pipe_layers: dict[int, _PendingPipelinedLayer] = {}
        self._pipe_streams: dict[torch.device, Any] = {}
        self._pipe_ready_events: dict[tuple[torch.device, int], Any] = {}
        self._pipe_bucket_events: dict[tuple[torch.device, int, int], Any] = {}
        self._pipe_step_counter: int = 0
        self._reuse_launch_plan = env_flag("HALO_ADAMW_STABLE_LAUNCH_PLAN")
        self._pipeline_launch_plan = (
            functools.lru_cache(maxsize=4)(_build_pipeline_launch_plan) if self._reuse_launch_plan else None
        )
        self._pipe_layer_finalizers: list[Any] = []
        self._defer_eager_for_test: bool = False

    def configure_pipelined_expert_layers(
        self,
        layers: Sequence[tuple[Any, Sequence[Tensor]]],
        *,
        enabled: bool | None = None,
    ) -> int:
        """Register ordered local EP expert layers ``[(layer_key, params), ...]`` for step-boundary pipelined updates.

        Layer 0 and all non-expert parameters step synchronously on the default stream while layers ``1..L-1`` execute
        on a dedicated optimizer stream overlapped with Step ``t+1`` forward. Each layer synchronizes via
        :func:`wait_for_pipelined_layer` immediately before reading its weights in Step ``t+1``."""
        self.flush_pipelined_steps()
        for prev_key, _ in self._pipelined_layers:
            _layer_key_to_optimizer.pop(id(prev_key), None)
        self._pipelined_layers.clear()
        self._param_to_pipe_layer_idx.clear()
        self._pipe_layer_finalizers.clear()
        if enabled is None:
            enabled = pipelined_expert_adamw_enabled()
        if not enabled or len(layers) < 2:
            return 0
        opt_param_ids = {id(p) for group in self.param_groups for p in group["params"]}
        opt_ref = weakref.ref(self)
        for layer_key, params in layers:
            matched = {id(p) for p in params if id(p) in opt_param_ids}
            if not matched:
                continue
            idx = len(self._pipelined_layers)
            self._pipelined_layers.append((layer_key, matched))
            for pid in matched:
                self._param_to_pipe_layer_idx[pid] = idx
        n_layers = len(self._pipelined_layers)
        # A shared parameter or repeated key may have a reader before the layer that owns its update.
        ambiguous_owners = self._reuse_launch_plan and (
            len({id(key) for key, _ in self._pipelined_layers}) != n_layers
            or sum(len(params) for _, params in self._pipelined_layers) != len(self._param_to_pipe_layer_idx)
        )
        if n_layers < 2 or ambiguous_owners:
            self._pipelined_layers.clear()
            self._param_to_pipe_layer_idx.clear()
            return 0
        _active_pipelined_optimizers.add(self)
        for layer_key, _ in self._pipelined_layers:
            key_id = id(layer_key)
            _layer_key_to_optimizer[key_id] = opt_ref
            with contextlib.suppress(TypeError):
                self._pipe_layer_finalizers.append(
                    weakref.finalize(layer_key, _layer_key_to_optimizer.pop, key_id, None)
                )
        return n_layers

    def _get_pipe_stream(self, device: torch.device):
        stream = self._pipe_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=0)
            self._pipe_streams[device] = stream
        return stream

    def _get_pipe_ready_event(self, device: torch.device, ring_id: int):
        key = (device, ring_id)
        evt = self._pipe_ready_events.get(key)
        if evt is None:
            evt = torch.cuda.Event()
            self._pipe_ready_events[key] = evt
        return evt

    def _get_pipe_bucket_event(self, device: torch.device, ring_id: int, bucket_idx: int):
        key = (device, ring_id, bucket_idx)
        evt = self._pipe_bucket_events.get(key)
        if evt is None:
            evt = torch.cuda.Event()
            self._pipe_bucket_events[key] = evt
        return evt

    def _resolve_pipeline_start_idx(self) -> int | None:
        n_layers = len(self._pipelined_layers)
        if n_layers < 2:
            return None
        if self._defer_eager_for_test:
            any_uninit = False
            for group in self.param_groups:
                for p in group["params"]:
                    if id(p) in self._param_to_pipe_layer_idx and not self.state.get(p):
                        any_uninit = True
                        break
                if any_uninit:
                    break
            return None if any_uninit else 1
        if not self._use_triton or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        pipe_device: torch.device | None = None
        pipe_grad_bytes = 0
        any_uninit = False
        state_map = self.state
        p2idx = self._param_to_pipe_layer_idx
        for group in self.param_groups:
            for p in group["params"]:
                layer_idx = p2idx.get(id(p))
                if layer_idx is None:
                    continue
                if not p.is_cuda:
                    return None
                if pipe_device is None:
                    pipe_device = p.device
                elif p.device != pipe_device:
                    return None
                if not state_map.get(p):
                    any_uninit = True
                if layer_idx >= 1 and p.grad is not None:
                    pipe_grad_bytes += p.grad.numel() * p.grad.element_size()
        if pipe_device is None:
            return None
        if any_uninit:
            return None
        mem_free, _ = torch.cuda.mem_get_info(pipe_device)
        effective_free = _effective_pipeline_free_bytes(
            mem_free,
            torch.cuda.memory_reserved(pipe_device),
            torch.cuda.memory_allocated(pipe_device),
            torch.cuda.max_memory_allocated(pipe_device),
        )
        return _select_pipeline_start_idx(
            n_layers,
            effective_free,
            pipe_grad_bytes,
            any_uninitialized=False,
        )

    def wait_for_layer(self, layer_key: Any) -> bool:
        """Synchronize the current stream with ``layer_key``'s coalesced pipelined bucket and release its grad refs."""
        pending = self._pending_pipe_layers.get(id(layer_key))
        if pending is None:
            return False
        if pending.version is None:
            for sibling_id in pending.sibling_key_ids:
                self._pending_pipe_layers.pop(sibling_id, None)
        # A different reader stream may still need this version's event after the first wait.
        self._wait_for_pending_bucket(pending)
        return True

    def flush_pipelined_steps(self) -> int:
        """Synchronize all remaining in-flight pipelined layer buckets onto the current stream."""
        if not self._pending_pipe_layers:
            return 0
        count = 0
        for key_id in list(self._pending_pipe_layers.keys()):
            pending = self._pending_pipe_layers.pop(key_id, None)
            if pending is None:
                continue
            for sibling_id in pending.sibling_key_ids:
                self._pending_pipe_layers.pop(sibling_id, None)
            self._wait_for_pending_bucket(pending)
            count += max(1, len(pending.sibling_key_ids))
        return count

    def state_dict(self):
        self.flush_pipelined_steps()
        return super().state_dict()

    def load_state_dict(self, state_dict):
        self.flush_pipelined_steps()
        result = super().load_state_dict(state_dict)
        self._static_chunk_layouts.clear()
        return result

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
        # Scales/divisors deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._grad_divisors.clear()
        super().zero_grad(set_to_none=set_to_none)

    @staticmethod
    def _make_scale_resolver(grad_scale: Tensor | None):
        scale_cache: dict[tuple[torch.device, float], Tensor | None] = {}

        def resolve_scale(device: torch.device, divisor: float) -> Tensor | None:
            if divisor == 1.0:
                return grad_scale
            key = (device, divisor)
            if key not in scale_cache:
                inv = _inv_divisor_scalar(device, divisor)
                scale_cache[key] = inv if grad_scale is None else grad_scale * inv
            return scale_cache[key]

        return resolve_scale

    def _enqueue_fused_update(
        self,
        *,
        kind: str,
        p: Tensor,
        local_p: Tensor,
        numel: int,
        grad: Tensor,
        state: dict[str, Any],
        hparams: tuple[float, float, float, float, float, float, float, float],
        seed: int,
        grad_divisor: float,
        defer_this: bool,
        pipe_layer_idx: int | None,
        pipe_bucket: dict[int, dict[tuple, list[_FusedUpdate]]],
        pipe_grads: dict[int, list[Tensor]],
        pending_map: dict[tuple, list[_FusedUpdate]],
        chunk_ordinals: dict[tuple, int],
        launch_caps: dict[torch.device, int],
        resolve_scale,
        skip: Tensor | None,
    ) -> None:
        dev, launch_key, upd = _build_fused_update(p, local_p, numel, grad, state, hparams, seed, grad_divisor)
        if defer_this and pipe_layer_idx is not None:
            pipe_bucket[pipe_layer_idx][launch_key].append(upd)
            pipe_grads[pipe_layer_idx].append(grad)
            # Detach grad from parameter so subsequent optimizer.zero_grad() cannot mutate or free it
            # while the optimizer stream is still reading it; released on default_stream in wait_for_layer.
            p.grad = None
            return
        launch = pending_map[launch_key]
        launch.append(upd)
        cap = launch_caps.get(dev)
        if cap is None:
            cap = _tensors_per_launch(dev)
            launch_caps[dev] = cap
        if len(launch) == cap:
            ord_key = (kind, launch_key)
            ord_idx = chunk_ordinals[ord_key]
            chunk_ordinals[ord_key] = ord_idx + 1
            step_fn = _fused_adam_bf16_step if kind == "bf16" else _fused_adam_fp32_step
            step_fn(
                launch,
                resolve_scale(dev, grad_divisor),
                skip,
                layout_cache=self._static_chunk_layouts,
                cache_key=(*ord_key, ord_idx),
            )
            launch.clear()

    def _step_or_defer_eager_param(
        self,
        *,
        p: Tensor,
        name: str,
        grad: Tensor,
        state: dict[str, Any],
        step: int,
        grad_divisor: float,
        beta1: float,
        beta2: float,
        lr: float,
        eps: float,
        wd: float,
        wd_factor: float,
        omb1: float,
        omb2: float,
        flagged_operands: dict[torch.dtype, tuple[Tensor, ...]],
        defer_this: bool,
        pipe_layer_idx: int | None,
        pipe_grads: dict[int, list[Tensor]],
        pipe_cpu_closures: dict[int, list[Any]],
        resolve_scale,
        skip: Tensor | None,
    ) -> None:
        step_size = lr / (1.0 - beta1**step)
        bc2_sqrt = math.sqrt(1.0 - beta2**step)
        param_scale = resolve_scale(to_local(grad).device, grad_divisor)
        if p.dtype == torch.bfloat16:
            seeds_pair = sr_seed_pair(_SR_KEY, step, _cached_param_index(name))
            callback = functools.partial(
                _eager_adam_bf16_step,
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
                seeds_pair,
                param_scale,
                skip,
            )
        else:
            callback = functools.partial(
                _eager_adam_fp32_step,
                p,
                grad,
                state["exp_avg"],
                state["exp_avg_sq"],
                param_scale,
                skip,
                beta1,
                beta2,
                wd,
                wd_factor,
                eps,
                omb1,
                omb2,
                bc2_sqrt,
                step_size,
                flagged_operands,
            )
        if defer_this and self._defer_eager_for_test and pipe_layer_idx is not None:
            pipe_grads[pipe_layer_idx].append(grad)
            p.grad = None
            pipe_cpu_closures[pipe_layer_idx].append(callback)
            return
        callback()

    def _collect_group_updates(
        self,
        group: dict[str, Any],
        *,
        grad_divisors: dict[int, float],
        has_divisors: bool,
        pipe_start_idx: int | None,
        p2pipe: dict[int, int],
        pipe_bf16: dict[int, dict[tuple, list[_FusedUpdate]]],
        pipe_fp32: dict[int, dict[tuple, list[_FusedUpdate]]],
        pipe_grads: dict[int, list[Tensor]],
        pipe_cpu_closures: dict[int, list[Any]],
        pending: dict[tuple, list[_FusedUpdate]],
        pending_fp32: dict[tuple, list[_FusedUpdate]],
        chunk_ordinals: dict[tuple, int],
        launch_caps: dict[torch.device, int],
        fused_params: list[Tensor],
        resolve_scale,
        skip: Tensor | None,
    ) -> None:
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
        plain_types = _PLAIN_TENSOR_TYPES
        use_triton = self._use_triton
        state_map = self.state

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
            pipe_layer_idx = p2pipe.get(id(p)) if pipe_start_idx is not None else None
            defer_this = pipe_layer_idx is not None and pipe_layer_idx >= pipe_start_idx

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
                        step_mix_cache[step] = _splitmix64(_SR_KEY ^ step)
                    seed = _splitmix64(step_mix_cache[step] ^ _cached_param_index(name)) & _SR_SEED_MASK
                    self._enqueue_fused_update(
                        kind="bf16",
                        p=p,
                        local_p=local_p,
                        numel=n,
                        grad=grad,
                        state=state,
                        hparams=hp,
                        seed=seed,
                        grad_divisor=grad_divisor,
                        defer_this=defer_this,
                        pipe_layer_idx=pipe_layer_idx,
                        pipe_bucket=pipe_bf16,
                        pipe_grads=pipe_grads,
                        pending_map=pending,
                        chunk_ordinals=chunk_ordinals,
                        launch_caps=launch_caps,
                        resolve_scale=resolve_scale,
                        skip=skip,
                    )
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
                    self._enqueue_fused_update(
                        kind="fp32",
                        p=p,
                        local_p=local_p,
                        numel=n,
                        grad=grad,
                        state=state,
                        hparams=hp_f32,
                        seed=0,
                        grad_divisor=grad_divisor,
                        defer_this=defer_this,
                        pipe_layer_idx=pipe_layer_idx,
                        pipe_bucket=pipe_fp32,
                        pipe_grads=pipe_grads,
                        pending_map=pending_fp32,
                        chunk_ordinals=chunk_ordinals,
                        launch_caps=launch_caps,
                        resolve_scale=resolve_scale,
                        skip=skip,
                    )
                    continue

            self._step_or_defer_eager_param(
                p=p,
                name=name,
                grad=grad,
                state=state,
                step=step,
                grad_divisor=grad_divisor,
                beta1=beta1,
                beta2=beta2,
                lr=lr,
                eps=eps,
                wd=wd,
                wd_factor=wd_factor,
                omb1=omb1,
                omb2=omb2,
                flagged_operands=flagged_operands,
                defer_this=defer_this,
                pipe_layer_idx=pipe_layer_idx,
                pipe_grads=pipe_grads,
                pipe_cpu_closures=pipe_cpu_closures,
                resolve_scale=resolve_scale,
                skip=skip,
            )

    def _flush_sync_tail_launches(
        self,
        pending: dict[tuple, list[_FusedUpdate]],
        pending_fp32: dict[tuple, list[_FusedUpdate]],
        chunk_ordinals: dict[tuple, int],
        launch_caps: dict[torch.device, int],
        resolve_scale,
        skip: Tensor | None,
    ) -> None:
        sync_cuda_chunks_by_dev: dict[torch.device, list[tuple[str, list[_FusedUpdate], tuple, Tensor | None]]] = (
            defaultdict(list)
        )
        cuda_available = torch.cuda.is_available()
        layout_cache = self._static_chunk_layouts
        for kind, pending_map, step_fn in (
            ("bf16", pending, _fused_adam_bf16_step),
            ("fp32", pending_fp32, _fused_adam_fp32_step),
        ):
            for launch_key, launch in pending_map.items():
                if not launch:
                    continue
                _, grad_divisor = launch_key
                dev = launch[0].tensors[0].device
                ord_key = (kind, launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_scale = resolve_scale(dev, grad_divisor)
                if dev.type == "cuda" and cuda_available:
                    sync_cuda_chunks_by_dev[dev].append((kind, launch, (*ord_key, ord_idx), eff_scale))
                else:
                    step_fn(
                        launch,
                        eff_scale,
                        skip,
                        layout_cache=layout_cache,
                        cache_key=(*ord_key, ord_idx),
                    )
        # Upload all synchronous tail chunks per CUDA device in ONE packed 16-byte-aligned H2D DMA.
        for dev in sorted(sync_cuda_chunks_by_dev, key=lambda d: (-1 if d.index is None else d.index)):
            dev_chunks = sync_cuda_chunks_by_dev[dev]
            cap = launch_caps.get(dev)
            if cap is None:
                cap = _tensors_per_launch(dev)
                launch_caps[dev] = cap
            pack_inputs: list[tuple[int, Tensor, Tensor, Tensor | None]] = []
            specs: list[tuple[str, list[_FusedUpdate], int, Tensor | None]] = []
            for kind, sub, c_key, eff_scale in dev_chunks:
                idx_tbl, hp_tbl, num_progs, packed = _resolve_chunk_tables_packed(sub, layout_cache, c_key, dev)
                pack_inputs.append((len(sub), idx_tbl, hp_tbl, packed))
                specs.append((kind, sub, num_progs, eff_scale))
            sync_views, sync_slot = _stage_packed_chunks(dev, pack_inputs)
            try:
                for (kind, sub, num_progs, eff_scale), (dev_idx, dev_hp) in zip(specs, sync_views, strict=True):
                    if kind == "bf16":
                        _launch_fused(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
                    else:
                        _launch_fused_fp32(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
            finally:
                _finish_staging_slot(sync_slot, dev)

    def _register_pipelined_cpu_closures(
        self,
        pipe_cpu_closures: dict[int, list[Any]],
        pipe_grads: dict[int, list[Tensor]],
    ) -> None:
        layer_order = sorted(pipe_cpu_closures) if self._reuse_launch_plan else pipe_cpu_closures
        for layer_idx in layer_order:
            closures = pipe_cpu_closures[layer_idx]
            layer_key = self._pipelined_layers[layer_idx][0]
            refs = tuple(pipe_grads[layer_idx])
            self._pending_pipe_layers[id(layer_key)] = _PendingPipelinedLayer(
                device=refs[0].device if refs else torch.device("cpu"),
                refs=refs,
                cpu_callback=lambda cbs=tuple(closures): [fn() for fn in cbs],
                sibling_key_ids=(id(layer_key),),
                version=self._pipe_step_counter if self._reuse_launch_plan else None,
            )

    @torch.no_grad()
    def step(self, closure=None):
        self.flush_pipelined_steps()
        if self._reuse_launch_plan:
            self._pipe_step_counter += 1
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        grad_divisors, self._grad_divisors = self._grad_divisors, {}
        skip = self._take_step_skip(self.param_groups)
        resolve_scale = self._make_scale_resolver(grad_scale)

        pipe_start_idx = self._resolve_pipeline_start_idx()
        p2pipe = self._param_to_pipe_layer_idx if pipe_start_idx is not None else {}
        pipe_bf16: dict[int, dict[tuple, list[_FusedUpdate]]] = defaultdict(lambda: defaultdict(list))
        pipe_fp32: dict[int, dict[tuple, list[_FusedUpdate]]] = defaultdict(lambda: defaultdict(list))
        pipe_grads: dict[int, list[Tensor]] = defaultdict(list)
        pipe_cpu_closures: dict[int, list[Any]] = defaultdict(list)

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        chunk_ordinals: dict[tuple, int] = defaultdict(int)
        launch_caps: dict[torch.device, int] = {}
        fused_params: list[Tensor] = []
        has_divisors = bool(grad_divisors)

        for group in self.param_groups:
            self._collect_group_updates(
                group,
                grad_divisors=grad_divisors,
                has_divisors=has_divisors,
                pipe_start_idx=pipe_start_idx,
                p2pipe=p2pipe,
                pipe_bf16=pipe_bf16,
                pipe_fp32=pipe_fp32,
                pipe_grads=pipe_grads,
                pipe_cpu_closures=pipe_cpu_closures,
                pending=pending,
                pending_fp32=pending_fp32,
                chunk_ordinals=chunk_ordinals,
                launch_caps=launch_caps,
                fused_params=fused_params,
                resolve_scale=resolve_scale,
                skip=skip,
            )

        self._flush_sync_tail_launches(pending, pending_fp32, chunk_ordinals, launch_caps, resolve_scale, skip)

        if pipe_bf16 or pipe_fp32:
            self._enqueue_pipelined_cuda_layers(
                pipe_bf16,
                pipe_fp32,
                pipe_grads,
                resolve_scale,
                skip,
                self._static_chunk_layouts,
            )
        if pipe_cpu_closures:
            self._register_pipelined_cpu_closures(pipe_cpu_closures, pipe_grads)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss

    def _wait_for_pending_bucket(self, pending: _PendingPipelinedLayer) -> None:
        if pending.version is not None and pending.version != self._pipe_step_counter:
            raise RuntimeError("AdamWBF16 weight-ready event belongs to a stale optimizer step")
        if pending.cpu_callback is not None:
            with torch.no_grad():
                pending.cpu_callback()
            pending.cpu_callback = None
        elif pending.event is not None and pending.device.type == "cuda":
            torch.cuda.current_stream(pending.device).wait_event(pending.event)
        pending.refs = ()

    def _enqueue_pipelined_cuda_layers(
        self,
        pipe_bf16: dict[int, dict[tuple, list[_FusedUpdate]]],
        pipe_fp32: dict[int, dict[tuple, list[_FusedUpdate]]],
        pipe_grads: dict[int, list[Tensor]],
        resolve_scale,
        skip: Tensor | None,
        layout_cache: dict[tuple, _StaticChunkLayout],
    ) -> None:
        """Stage forward-ordered expert buckets and launch them after the caller's clip and skip dependency."""
        layer_indices = sorted(set(pipe_bf16.keys()) | set(pipe_fp32.keys()))
        if not layer_indices:
            return
        build_plan = self._pipeline_launch_plan
        if build_plan is None:
            plan = tuple((bucket, ()) for bucket in _build_pipeline_layer_buckets(layer_indices))
            self._pipe_step_counter += 1
        else:
            signatures = tuple(
                (layer, tuple(pipe_bf16.get(layer, ())), tuple(pipe_fp32.get(layer, ()))) for layer in layer_indices
            )
            plan = build_plan(signatures)
        ring_id = self._pipe_step_counter & 1

        all_pack_inputs: list[tuple[int, Tensor, Tensor, Tensor | None]] = []
        staged_buckets: list[
            tuple[
                int,
                tuple[int, ...],
                torch.device,
                list[tuple[str, list[_FusedUpdate], int, int, Tensor | None]],
                list[Any],
            ]
        ] = []
        pipe_device: torch.device | None = None
        cap_by_dev: dict[torch.device, int] = {}

        for b_idx, (b_layers, launches) in enumerate(plan):
            bucket_updates = []
            if build_plan is None:
                for kind, layer_map in (("bf16", pipe_bf16), ("fp32", pipe_fp32)):
                    grouped = defaultdict(list)
                    for layer in b_layers:
                        for key, updates in layer_map.get(layer, {}).items():
                            grouped[key].extend(updates)
                    bucket_updates.extend((kind, key, updates) for key, updates in grouped.items())
            else:
                for kind, key, sources in launches:
                    layer_map = pipe_bf16 if kind == "bf16" else pipe_fp32
                    updates = layer_map[sources[0]][key]
                    if len(sources) > 1:
                        updates = [update for layer in sources for update in layer_map[layer][key]]
                    bucket_updates.append((kind, key, updates))
            b_chunks: list[tuple[str, list[_FusedUpdate], int, int, Tensor | None]] = []
            scale_refs: list[Any] = []
            bucket_dev: torch.device | None = None
            for kind, launch_key, updates in bucket_updates:
                if not updates:
                    continue
                _, grad_divisor = launch_key
                dev = updates[0].tensors[0].device
                bucket_dev = dev
                pipe_device = dev
                cap = cap_by_dev.get(dev)
                if cap is None:
                    cap = _tensors_per_launch(dev)
                    cap_by_dev[dev] = cap
                scale = resolve_scale(dev, grad_divisor)
                if scale is not None:
                    scale_refs.append(scale)
                for part_idx, start in enumerate(range(0, len(updates), cap)):
                    sub = updates[start : start + cap]
                    cache_key = ("pipe_bkt", b_idx, kind, launch_key, part_idx)
                    idx_tbl, hp_tbl, num_progs, packed = _resolve_chunk_tables_packed(
                        sub, layout_cache, cache_key, dev
                    )
                    pack_idx = len(all_pack_inputs)
                    all_pack_inputs.append((len(sub), idx_tbl, hp_tbl, packed))
                    b_chunks.append((kind, sub, pack_idx, num_progs, scale))
            if b_chunks and bucket_dev is not None:
                staged_buckets.append((b_idx, b_layers, bucket_dev, b_chunks, scale_refs))

        if not staged_buckets or pipe_device is None:
            return

        # Upload ALL buckets' launch tables in ONE packed non-blocking H2D DMA before ready_evt.
        dev_views, batch_slot = _stage_packed_chunks(pipe_device, all_pack_inputs)
        try:
            default_stream = torch.cuda.current_stream(pipe_device)
            opt_stream = self._get_pipe_stream(pipe_device)
            step_ready_evt = self._get_pipe_ready_event(pipe_device, ring_id)
            # Global clipping, including any deferred coefficient and device skip verdict, precedes this event.
            step_ready_evt.record(default_stream)
            opt_stream.wait_event(step_ready_evt)
            pipe_max_progs = _pipe_max_programs(pipe_device)
            if skip is not None and skip.is_cuda and skip.device == pipe_device:
                skip.record_stream(opt_stream)

            with torch.cuda.stream(opt_stream):
                try:
                    for b_idx, b_layers, bucket_dev, b_chunks, scale_refs in staged_buckets:
                        table_size = cap_by_dev[bucket_dev]
                        recorded_ids: set[int] = set()
                        for kind, sub, pack_idx, num_progs, scale in b_chunks:
                            dev_idx, dev_hp = dev_views[pack_idx]
                            if kind == "bf16":
                                if pipe_max_progs > 0 and num_progs > pipe_max_progs:
                                    _launch_fused_capped(
                                        sub, dev_idx, dev_hp, num_progs, pipe_max_progs, scale, skip, table_size
                                    )
                                else:
                                    _launch_fused(sub, dev_idx, dev_hp, num_progs, scale, skip, table_size)
                            else:
                                if pipe_max_progs > 0 and num_progs > pipe_max_progs:
                                    _launch_fused_fp32_capped(
                                        sub, dev_idx, dev_hp, num_progs, pipe_max_progs, scale, skip, table_size
                                    )
                                else:
                                    _launch_fused_fp32(sub, dev_idx, dev_hp, num_progs, scale, skip, table_size)
                            for upd in sub:
                                local_g = upd.tensors[1]
                                gid = id(local_g)
                                if local_g.is_cuda and gid not in recorded_ids:
                                    local_g.record_stream(opt_stream)
                                    recorded_ids.add(gid)
                        done_evt = self._get_pipe_bucket_event(bucket_dev, ring_id, b_idx)
                        done_evt.record(opt_stream)
                        refs: list[Any] = []
                        sibling_ids: list[int] = []
                        for layer_idx in b_layers:
                            refs.extend(pipe_grads[layer_idx])
                            sibling_ids.append(id(self._pipelined_layers[layer_idx][0]))
                        refs.extend(scale_refs)
                        if skip is not None:
                            refs.append(skip)
                        for ref in refs:
                            rid = id(ref)
                            if isinstance(ref, Tensor) and ref.is_cuda and rid not in recorded_ids:
                                ref.record_stream(opt_stream)
                                recorded_ids.add(rid)
                        pending_entry = _PendingPipelinedLayer(
                            device=bucket_dev,
                            event=done_evt,
                            refs=tuple(refs),
                            sibling_key_ids=tuple(sibling_ids),
                            version=self._pipe_step_counter if self._reuse_launch_plan else None,
                        )
                        for key_id in sibling_ids:
                            self._pending_pipe_layers[key_id] = pending_entry
                finally:
                    _finish_staging_slot(batch_slot, pipe_device, stream=opt_stream)
        finally:
            if batch_slot is not None and batch_slot.in_flight:
                _release_aborted_staging_slot(batch_slot)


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
