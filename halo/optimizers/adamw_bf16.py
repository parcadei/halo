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
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_non_negative_int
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
# halves the CTA count and binary-search prologue traffic on multi-billion-parameter shards while keeping small-tensor
# launches well above SM count.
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
# Ring size for reusable pinned+device packed launch staging buffers (~2.8 MiB pinned + ~2.8 MiB device per GPU),
# sized so synchronous + coalesced step-pipelined expert batches never stall waiting on in-flight slots.
_STAGING_POOL_SLOTS = 128
_FP32_FUSED_GRAD_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_PACK_F32 = struct.Struct("=f").pack
_inv_divisor_scalars: dict[tuple[torch.device, float], Tensor] = {}
_EXPERT_OPT_PIPELINE_ATTR = "_halo_step_pipelined_expert_opt"
_MODEL_OPT_PIPELINE_ATTR = "_halo_model_expert_opt_pipeline"
# Peak-VRAM headroom gates for step-boundary expert pipelining (evaluated against max(memory_allocated,
# max_memory_allocated) so tight long-context runs such as 32K never split the CachingAllocator across
# default_stream and opt_stream): >=30 GiB pipelines all L1..L-1; 24..30 GiB pipelines the first half;
# <24 GiB stays 100% synchronous.
_PIPELINE_FULL_FREE_BYTES = 30 * (1024**3)
_PIPELINE_MIN_FREE_BYTES = 24 * (1024**3)
# Exponentially growing forward-order bucket sizes coalescing 29 pipelined expert layers into 5 multi-tensor Triton
# launches ([1..2], [3..6], [7..12], [13..20], [21..29]) while every bucket finishes well ahead of its first layer.
_PIPELINE_BUCKET_SIZES: tuple[int, ...] = (2, 4, 6, 8)
_total_device_mem_cache: dict[int, int] = {}
_sm_count_cache: dict[int, int] = {}


def step_pipelined_expert_opt_enabled() -> bool:
    """Opt-out switch for exact step-boundary layer-pipelined expert AdamW updates (on by default)."""
    return env_flag("HALO_STEP_PIPELINED_EXPERT_OPT", True)


def stable_adamw_launch_plan_enabled() -> bool:
    """Opt-out switch for reusing validated fused-launch table layouts (on by default)."""
    return env_flag("HALO_ADAMW_STABLE_LAUNCH_PLAN", True)


def _cached_total_device_memory(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _total_device_mem_cache.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _total_device_mem_cache[idx] = total
    return total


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
    ~38 ms/step to ~191 ms/step (+153 ms/step regression) due to HBM3e bandwidth under-saturation.
    Keep uncapped by default while preserving explicit ``HALO_ADAMW_PIPE_MAX_PROGRAMS`` tuning.
    """
    del device
    return env_non_negative_int("HALO_ADAMW_PIPE_MAX_PROGRAMS", 0)


def _discover_expert_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate the ordered decoder layer list carrying ``.experts`` modules without assuming one wrapper class."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        for part in path:
            cur = getattr(cur, part, None)
            if cur is None:
                break
        if isinstance(cur, torch.nn.ModuleList) and len(cur) >= 2 and any(hasattr(m, "experts") for m in cur):
            return list(cur)
    for mod in model.modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 2 and any(hasattr(m, "experts") for m in mod):
            return list(mod)
    return []


def _build_pipeline_layer_buckets(layer_indices: Sequence[int]) -> list[list[int]]:
    """Group sorted pipelined layer indices into exponentially growing forward-order buckets."""
    ordered = list(layer_indices)
    if not ordered:
        return []
    buckets: list[list[int]] = []
    pos = 0
    n = len(ordered)
    for size in _PIPELINE_BUCKET_SIZES:
        if pos >= n:
            break
        buckets.append(ordered[pos : pos + size])
        pos += size
    if pos < n:
        buckets.append(ordered[pos:])
    return buckets


class _PendingPipelinedLayer:
    """One coalesced bucket of deferred expert layer updates queued on ``opt_stream`` (CUDA) or awaiting pre-MoE
    trigger (CPU). Shared across all layer indices in the bucket with independent stream-wait vs host-sync state."""

    __slots__ = ("cpu_run_fn", "device", "event", "host_synced", "keepalive", "layer_indices", "stream_waited")

    def __init__(
        self,
        *,
        device: torch.device,
        event: Any,
        keepalive: tuple[Any, ...],
        layer_indices: tuple[int, ...] = (),
        cpu_run_fn: Callable[[], None] | None = None,
    ) -> None:
        self.device = device
        self.event = event
        self.keepalive = keepalive
        self.layer_indices = layer_indices
        self.cpu_run_fn = cpu_run_fn
        self.stream_waited = False
        self.host_synced = False


def wait_pipelined_expert_layer(layer: torch.nn.Module, *, sync_host: bool = False) -> bool:
    """Fence the current stream on Layer ``k``'s pipelined expert AdamW update before MoE reads its weights."""
    entry = getattr(layer, _EXPERT_OPT_PIPELINE_ATTR, None)
    if entry is None:
        return False
    opt_ref, layer_idx = entry
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is None:
        return False
    return bool(opt.wait_pipelined_layer(layer_idx, sync_host=sync_host))


def flush_model_expert_pipeline(model: torch.nn.Module, *, sync_host: bool = False) -> int:
    """Synchronize all pending pipelined expert AdamW updates attached to ``model`` (0-cost no-op if idle)."""
    opt_ref = getattr(model, _MODEL_OPT_PIPELINE_ATTR, None)
    if opt_ref is None:
        return 0
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is None:
        return 0
    return int(opt.flush_pipelined_steps(sync_host=sync_host))


def set_model_expert_pipeline_enabled(model: torch.nn.Module, enabled: bool) -> None:
    """Toggle step-boundary pipelining on the optimizer attached to ``model`` (e.g. off for >8K-token runs)."""
    opt_ref = getattr(model, _MODEL_OPT_PIPELINE_ATTR, None)
    if opt_ref is None:
        return
    opt = opt_ref() if isinstance(opt_ref, weakref.ReferenceType) else opt_ref
    if opt is not None:
        opt._pipeline_step_allowed = bool(enabled)


@functools.cache
def _cached_sr_param_index(name: str) -> int:
    """Cache deterministic blake2b parameter index across training steps."""
    return sr_param_index(name)


def _fast_to_local(tensor: Tensor) -> Tensor:
    """Fast local-shard unwrap: avoids ``isinstance(..., DTensor)`` ABC checks on plain tensors and exact DTensors."""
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
        # Keep separate views for backward compatibility with tests inspecting slot attributes.
        self.pinned_index = self.pinned_packed[:idx_i64]
        self.pinned_hparams = self.pinned_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
        self.dev_index = self.dev_packed[:idx_i64]
        self.dev_hparams = self.dev_packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32)
        self.event = torch.cuda.Event()
        self.used = False
        self.in_flight = False


class _LaunchStagingPool:
    """Per-device ring of :class:`_LaunchStagingSlot` instances eliminating per-step ``pin_memory()`` allocations."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_LaunchStagingSlot] = []
        self._cursor = 0

    def acquire(self, num_tensors: int) -> _LaunchStagingSlot:
        needed = max(_MAX_TENSORS_PER_LAUNCH, num_tensors)
        if needed > _MAX_TENSORS_PER_LAUNCH:
            needed = 1 << (needed - 1).bit_length()
        # Reuse any already-completed, non-in-flight slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N and consecutive pre-staging calls can never alias a slot.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if getattr(slot, "in_flight", False) and not slot.used:
                continue
            if not slot.used or slot.event.query():
                self._cursor = (idx + 1) % n_slots
                if slot.capacity < needed:
                    slot = _LaunchStagingSlot(self._device, needed)
                    self._slots[idx] = slot
                slot.used = False
                slot.in_flight = True
                return slot
        if n_slots < _STAGING_POOL_SLOTS:
            slot = _LaunchStagingSlot(self._device, needed)
            slot.used = False
            slot.in_flight = True
            self._slots.append(slot)
            self._cursor = 0
            return slot
        # Pool full: prefer wrapping to any submitted/non-in-flight slot so actively staging slots never alias.
        wrap_idx: int | None = None
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            cand = self._slots[idx]
            if not (getattr(cand, "in_flight", False) and not cand.used):
                wrap_idx = idx
                break
        if wrap_idx is None:
            # Every pooled slot is actively in-flight and unsubmitted: return an overflow slot instead of aliasing.
            slot = _LaunchStagingSlot(self._device, needed)
            slot.used = False
            slot.in_flight = True
            return slot
        slot = self._slots[wrap_idx]
        self._cursor = (wrap_idx + 1) % n_slots
        if slot.used and not slot.event.query():
            slot.event.synchronize()
        if slot.capacity < needed:
            slot = _LaunchStagingSlot(self._device, needed)
            self._slots[wrap_idx] = slot
        slot.used = False
        slot.in_flight = True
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
        slot.in_flight = False


def _stage_packed_chunks(
    device: torch.device,
    chunks: Sequence[tuple[int, Tensor, Tensor, Tensor | None]],
) -> tuple[list[tuple[Tensor, Tensor]], _LaunchStagingSlot | None]:
    """Pack multiple launch tables (16-byte aligned) into ONE reusable pinned+device staging slot and upload them in
    a single non-blocking H2D DMA on the current stream."""
    if not chunks:
        return [], None
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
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

    # Capacity in tensors: each tensor requires 11 int64 (7 index + 4 hparam); +2 margin guarantees >= total_i64.
    needed_tensors = max(_MAX_TENSORS_PER_LAUNCH, (total_i64 + 10) // 11 + 2)
    pool = _staging_pools.get(device)
    if pool is None:
        pool = _LaunchStagingPool(device)
        _staging_pools[device] = pool
    slot = pool.acquire(needed_tensors)

    pinned = slot.pinned_packed
    for (base, k, idx_i64, hp_off_i64, hp_i64, used_i64), (_, idx, hp, packed) in zip(offsets, chunks, strict=True):
        if packed is not None and packed.numel() == used_i64:
            pinned[base : base + used_i64].copy_(packed)
        else:
            pinned[base : base + idx_i64].view(_INDEX_ROWS, k).copy_(idx)
            pinned[base + hp_off_i64 : base + hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, k).copy_(hp)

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
    """The tensor slot ``pid`` steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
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


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks."""
    return _program_blocks_for_pid(
        tl.program_id(0), index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )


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
    first_hparams = updates[0].hparams
    if all(update.hparams is first_hparams or update.hparams == first_hparams for update in updates):
        hparams = (
            torch.tensor(first_hparams, dtype=torch.float32).unsqueeze(1).expand(_HPARAM_ROWS, n_tensors).contiguous()
        )
    else:
        hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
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
    """Cached static host packed index/hparam layout for one multi-tensor chunk across steady-state steps.

    Weights (``p``) and optimizer moments (``exp_avg``, ``exp_avg_sq``) retain fixed addresses and sizes across steps,
    so steady-state steps pack only per-step ``grad`` element offsets, Philox seeds, and scalar hparams directly into
    a single zero-copy ``bytearray``-backed packed int64 buffer via ``struct.pack_into`` (zero per-step
    ``torch.tensor`` allocations and one single host->pinned copy before async H2D DMA).
    """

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
        "last_grad_offsets",
        "last_seeds",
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
        idx_i64, hp_off_i64, hp_i64, used_i64 = _packed_i64_layout(n_tensors)
        buf = bytearray(used_i64 * 8)
        packed = torch.frombuffer(buf, dtype=torch.int64)
        idx_view = packed[:idx_i64].view(_INDEX_ROWS, n_tensors)
        hp_view = packed[hp_off_i64 : hp_off_i64 + hp_i64].view(torch.float32).view(_HPARAM_ROWS, n_tensors)
        idx_view.copy_(index)
        hp_view.copy_(hparams)

        self._buf = buf
        self._pack_row_i64 = struct.Struct(f"={n_tensors}q").pack_into
        self._pack_row_f32 = struct.Struct(f"={n_tensors}f").pack_into
        self._seed_byte_off = _ROW_SEED.value * n_tensors * 8
        self._grad_byte_off = _ROW_GRAD.value * n_tensors * 8
        self._hp_byte_off = hp_off_i64 * 8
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
        self.last_grad_offsets = index[_ROW_GRAD.value].tolist()
        self.last_seeds = index[_ROW_SEED.value].tolist()
        self.num_programs = num_programs
        hp0 = updates[0].hparams
        if all(u.hparams is hp0 for u in updates):
            self.last_hp0 = hp0
            self.last_hp_seq = None
        else:
            self.last_hp0 = None
            self.last_hp_seq = tuple(u.hparams for u in updates)

    def try_refresh(self, updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int, Tensor] | None:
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
                or not tg.is_contiguous()
            ):
                return None
            dg = tg.data_ptr() - bg
            if dg % sg:
                return None
            grad_offs[i] = dg // sg
            seeds[i] = u.seed

        buf = self._buf
        reuse_dynamic_rows = stable_adamw_launch_plan_enabled()
        if not reuse_dynamic_rows or seeds != self.last_seeds:
            self._pack_row_i64(buf, self._seed_byte_off, *seeds)
            self.last_seeds = seeds
        if not reuse_dynamic_rows or grad_offs != self.last_grad_offsets:
            self._pack_row_i64(buf, self._grad_byte_off, *grad_offs)
            self.last_grad_offsets = grad_offs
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
        return self.index, self.hparams, self.num_programs, self.packed


def _resolve_chunk_tables(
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
    index, hparams, num_programs, packed = _resolve_chunk_tables(updates, layout_cache, cache_key, device)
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
    index, hparams, num_programs, packed = _resolve_chunk_tables(updates, layout_cache, cache_key, device)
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
        # Per-param steady-state metadata cache keyed by id(p); validated every step against tensor identity,
        # local-shard identity, storage data_ptr, and numel (auto-refreshes on load_state_dict or FSDP reshard).
        self._param_fast_meta: dict[int, tuple] = {}
        # Exact step-boundary bucket-pipelined expert optimizer state (overlaps L1..L-1 local expert updates with
        # Step t+1 Forward after global norm clipping has finalized grad_scale & skip).
        self._pipelined_param_to_layer: dict[int, int] = {}
        self._pipelined_layer_order: list[int] = []
        self._pending_pipelined: dict[int, _PendingPipelinedLayer] = {}
        self._unconfirmed_host_buckets: list[_PendingPipelinedLayer] = []
        self._opt_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._ready_events: dict[tuple[torch.device, int], torch.cuda.Event] = {}
        self._bucket_events: dict[tuple[torch.device, int, int], torch.cuda.Event] = {}
        self._pipeline_steps_seen: int = 0
        self._pipeline_min_step: int = 2
        self._pipeline_min_free_bytes: int = _PIPELINE_MIN_FREE_BYTES
        self._pipeline_step_allowed: bool = True
        self._pipeline_state_hook: Any = None

    def configure_expert_pipeline(
        self,
        model: torch.nn.Module,
        *,
        min_layer_idx: int = 1,
        min_step_to_pipeline: int | None = None,
        min_free_bytes: int | None = None,
    ) -> int:
        """Register local non-FSDP expert parameters in decoder layers ``>= min_layer_idx`` for exact step-boundary
        pipelined updates overlapped with Step ``t+1`` Forward. Returns the count of pipelined layers."""
        self.flush_pipelined_steps(sync_host=True)
        self._pipelined_param_to_layer.clear()
        self._pipelined_layer_order.clear()
        if self._pipeline_state_hook is not None:
            self._pipeline_state_hook.remove()
            self._pipeline_state_hook = None
        if not step_pipelined_expert_opt_enabled():
            return 0

        layers = _discover_expert_decoder_layers(model)
        if len(layers) <= min_layer_idx:
            return 0

        owned = {id(p) for group in self.param_groups for p in group["params"]}
        opt_ref = weakref.ref(self)
        pipelined_layers = 0
        any_cuda = False
        for idx in range(min_layer_idx, len(layers)):
            layer = layers[idx]
            experts = getattr(layer, "experts", None)
            if experts is None:
                continue
            eligible: list[Tensor] = []
            for param in experts.parameters():
                # Strictly pipeline plain local expert parameters (never FSDP2-sharded DTensors whose pre-forward
                # all-gather runs before layer.forward).
                if (
                    id(param) in owned
                    and type(param) in _PLAIN_TENSOR_TYPES
                    and not hasattr(param, "to_local")
                    and not hasattr(param, "_local_tensor")
                ):
                    eligible.append(param)
                    if param.is_cuda:
                        any_cuda = True
            if not eligible:
                continue
            for param in eligible:
                self._pipelined_param_to_layer[id(param)] = idx
            setattr(layer, _EXPERT_OPT_PIPELINE_ATTR, (opt_ref, idx))
            self._pipelined_layer_order.append(idx)
            pipelined_layers += 1

        if pipelined_layers == 0:
            return 0

        setattr(model, _MODEL_OPT_PIPELINE_ATTR, opt_ref)
        self._pipeline_state_hook = model.register_state_dict_pre_hook(
            lambda *_a, **_kw: self.flush_pipelined_steps(sync_host=True)
        )
        # On CUDA, keep Step 1 synchronous so optimizer state allocation and Triton kernel compilation settle cleanly
        # before Step 2's memory calibration; on CPU tests allow pipelining from Step 1 unless overridden.
        self._pipeline_min_step = (2 if any_cuda else 1) if min_step_to_pipeline is None else int(min_step_to_pipeline)
        if min_free_bytes is not None:
            self._pipeline_min_free_bytes = max(0, int(min_free_bytes))
        return pipelined_layers

    @property
    def has_pending_pipelined_steps(self) -> bool:
        return bool(self._pending_pipelined)

    def _get_opt_stream(self, device: torch.device) -> torch.cuda.Stream:
        stream = self._opt_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=0)
            self._opt_streams[device] = stream
        return stream

    def _get_ready_event(self, device: torch.device, ring_id: int) -> torch.cuda.Event:
        key = (device, ring_id)
        evt = self._ready_events.get(key)
        if evt is None:
            evt = torch.cuda.Event()
            self._ready_events[key] = evt
        return evt

    def _get_bucket_event(self, device: torch.device, ring_id: int, bucket_idx: int) -> torch.cuda.Event:
        key = (device, ring_id, bucket_idx)
        evt = self._bucket_events.get(key)
        if evt is None:
            evt = torch.cuda.Event()
            self._bucket_events[key] = evt
        return evt

    def wait_pipelined_layer(self, layer_idx: int, *, sync_host: bool = False) -> bool:
        """Wait for Layer ``layer_idx``'s coalesced expert AdamW bucket and immediately release its detached grads."""
        entry = self._pending_pipelined.pop(layer_idx, None)
        if entry is None:
            return False
        for sibling in entry.layer_indices:
            self._pending_pipelined.pop(sibling, None)
        if entry.cpu_run_fn is not None:
            if not entry.stream_waited:
                entry.cpu_run_fn()
                entry.stream_waited = True
                entry.host_synced = True
        elif entry.event is not None:
            if sync_host:
                if not entry.host_synced:
                    entry.event.synchronize()
                    entry.stream_waited = True
                    entry.host_synced = True
            elif not entry.stream_waited:
                torch.cuda.current_stream(entry.device).wait_event(entry.event)
                entry.stream_waited = True
                self._unconfirmed_host_buckets.append(entry)
        entry.keepalive = ()
        return True

    def flush_pipelined_steps(self, *, sync_host: bool = False) -> int:
        """Drain all pending step-pipelined expert updates (required before checkpointing, eval, or rollback)."""
        count = 0
        if self._pending_pipelined:
            for layer_idx in sorted(self._pending_pipelined):
                if self.wait_pipelined_layer(layer_idx, sync_host=sync_host):
                    count += 1
        if sync_host and self._unconfirmed_host_buckets:
            for entry in self._unconfirmed_host_buckets:
                if entry.event is not None and not entry.host_synced:
                    entry.event.synchronize()
                    entry.host_synced = True
            self._unconfirmed_host_buckets.clear()
        return count

    def settle_step(self, skipped: bool) -> None:
        if skipped:
            self.flush_pipelined_steps(sync_host=True)
            self._pipeline_steps_seen = max(0, self._pipeline_steps_seen - 1)
        super().settle_step(skipped)

    def state_dict(self) -> dict[str, Any]:
        self.flush_pipelined_steps(sync_host=True)
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.flush_pipelined_steps(sync_host=True)
        self._param_fast_meta.clear()
        self._static_chunk_layouts.clear()
        super().load_state_dict(state_dict)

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

    def _step_deferred_layer_records(
        self,
        *,
        layer_idx: int,
        records: list[tuple[Any, ...]],
        resolve_scale: Callable[[torch.device, float], Tensor | None],
        skip: Tensor | None,
        opt_stream: torch.cuda.Stream | None,
    ) -> list[Tensor]:
        """Execute one pipelined layer's deferred expert updates (fused Triton on CUDA, exact eager off CUDA)."""
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        chunk_ordinals: dict[tuple, int] = defaultdict(int)
        layout_cache = self._static_chunk_layouts
        fast_meta = self._param_fast_meta
        plain_types = _PLAIN_TENSOR_TYPES
        dtensor_type = DTensor
        fp32_grad_dtypes = _FP32_FUSED_GRAD_DTYPES
        divisor = _DIVISIBILITY_VAL
        launch_caps: dict[torch.device, int] = {}
        param_index_fn = _cached_sr_param_index
        splitmix_fn = _splitmix64
        seed_mask = _SR_SEED_MASK
        use_triton = self._use_triton
        fused_params: list[Tensor] = []
        flagged_operands: dict[tuple[torch.dtype, float, float, float, float], tuple[Tensor, ...]] = {}

        for rec in records:
            (
                p,
                name,
                grad,
                state,
                step,
                grad_divisor,
                beta1,
                beta2,
                lr,
                eps,
                wd,
                wd_factor,
                omb1,
                omb2,
            ) = rec[:14]
            cached_hp = rec[14] if len(rec) > 14 else None
            cached_step_mix = rec[15] if len(rec) > 15 else None
            pid = id(p)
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
                            easq._local_tensor if meta[21] else (easq if type(easq) in plain_types else to_local(easq))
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
                            n % divisor == 0,
                            p_ptr % divisor == 0,
                            ea_ptr % divisor == 0,
                            easq_ptr % divisor == 0,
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
                    local_g = grad if type(grad) in plain_types else to_local(grad)
                    if opt_stream is not None and local_g.is_cuda:
                        local_g.record_stream(opt_stream)

                    if meta[23]:
                        fused_params.append(p)
                        if not n:
                            continue
                        hp = (
                            cached_hp
                            if cached_hp is not None
                            else (
                                beta1,
                                beta2,
                                lr / (1.0 - beta1**step),
                                math.sqrt(1.0 - beta2**step),
                                eps,
                                wd_factor,
                                omb1,
                                omb2,
                            )
                        )
                        step_mix = cached_step_mix if cached_step_mix is not None else splitmix_fn(_SR_KEY ^ step)
                        seed = splitmix_fn(step_mix ^ meta[22]) & seed_mask
                        div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                        key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                        launch_key = (key, grad_divisor)
                        launch = pending[launch_key]
                        launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp, seed, div))
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            ord_key = ("pipe_bf16", layer_idx, launch_key)
                            ord_idx = chunk_ordinals[ord_key]
                            chunk_ordinals[ord_key] = ord_idx + 1
                            eff_scale = resolve_scale(dev, grad_divisor)
                            if opt_stream is not None and eff_scale is not None and eff_scale.is_cuda:
                                eff_scale.record_stream(opt_stream)
                            _fused_adam_bf16_step(
                                launch,
                                eff_scale,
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
                        hp_f32 = (
                            cached_hp
                            if cached_hp is not None
                            else (
                                beta1,
                                beta2,
                                lr / (1.0 - beta1**step),
                                1.0 / math.sqrt(1.0 - beta2**step),
                                eps,
                                wd_factor,
                                omb1,
                                omb2,
                            )
                        )
                        div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                        key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                        launch_key = (key, grad_divisor)
                        launch = pending_fp32[launch_key]
                        launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_f32, 0, div))
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            ord_key = ("pipe_fp32", layer_idx, launch_key)
                            ord_idx = chunk_ordinals[ord_key]
                            chunk_ordinals[ord_key] = ord_idx + 1
                            eff_scale = resolve_scale(dev, grad_divisor)
                            if opt_stream is not None and eff_scale is not None and eff_scale.is_cuda:
                                eff_scale.record_stream(opt_stream)
                            _fused_adam_fp32_step(
                                launch,
                                eff_scale,
                                skip,
                                layout_cache=layout_cache,
                                cache_key=(ord_key, ord_idx),
                            )
                            launch.clear()
                        continue

            step_size = lr / (1.0 - beta1**step)
            bc2_sqrt = math.sqrt(1.0 - beta2**step)
            local_g = to_local(grad)
            if opt_stream is not None and local_g.is_cuda:
                local_g.record_stream(opt_stream)
            eff_scale = resolve_scale(local_g.device, grad_divisor)
            if opt_stream is not None and eff_scale is not None and eff_scale.is_cuda:
                eff_scale.record_stream(opt_stream)
            if p.dtype == torch.bfloat16:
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
                    sr_seed_pair(_SR_KEY, step, param_index_fn(name)),
                    eff_scale,
                    skip,
                )
                continue

            p_data = to_local(p).detach()
            exp_avg = to_local(state["exp_avg"])
            exp_avg_sq = to_local(state["exp_avg_sq"])
            grad_fp32 = _scaled_grad(local_g, eff_scale).float()
            ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
            if skip is not None:
                fkey = (p_data.dtype, beta1, beta2, wd_factor, eps)
                if fkey not in flagged_operands:
                    flagged_operands[fkey] = _flagged_fp32_operands(skip, p_data.dtype, beta1, beta2, wd_factor, eps)
                skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[fkey]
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
                ord_key = ("pipe_bf16", layer_idx, launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_scale = resolve_scale(dev, launch_key[1])
                if opt_stream is not None and eff_scale is not None and eff_scale.is_cuda:
                    eff_scale.record_stream(opt_stream)
                _fused_adam_bf16_step(
                    launch,
                    eff_scale,
                    skip,
                    layout_cache=layout_cache,
                    cache_key=(ord_key, ord_idx),
                )
        for launch_key, launch in pending_fp32.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("pipe_fp32", layer_idx, launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_scale = resolve_scale(dev, launch_key[1])
                if opt_stream is not None and eff_scale is not None and eff_scale.is_cuda:
                    eff_scale.record_stream(opt_stream)
                _fused_adam_fp32_step(
                    launch,
                    eff_scale,
                    skip,
                    layout_cache=layout_cache,
                    cache_key=(ord_key, ord_idx),
                )
        return fused_params

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._pending_pipelined:
            self.flush_pipelined_steps(sync_host=False)
        self._unconfirmed_host_buckets.clear()

        self._pipeline_steps_seen += 1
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

        pipelined_map = self._pipelined_param_to_layer
        can_pipeline = (
            bool(pipelined_map)
            and self._pipeline_step_allowed
            and step_pipelined_expert_opt_enabled()
            and self._pipeline_steps_seen >= self._pipeline_min_step
        )
        pipe_max_layer_idx: int | None = None
        if can_pipeline and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            can_pipeline = False
        if can_pipeline and torch.cuda.is_available():
            first_cuda_dev = next(
                (p.device for g in self.param_groups for p in g["params"] if id(p) in pipelined_map and p.is_cuda),
                None,
            )
            if first_cuda_dev is not None:
                total_mem = _cached_total_device_memory(first_cuda_dev)
                # Gate on peak allocated VRAM (not post-backward residual allocated) so tight long-context steps
                # (e.g. 32K) never create a second CachingAllocator stream pool on opt_stream.
                peak_alloc = max(
                    int(torch.cuda.memory_allocated(first_cuda_dev)),
                    int(torch.cuda.max_memory_allocated(first_cuda_dev)),
                )
                if total_mem > 0:
                    free_est = total_mem - peak_alloc
                    if free_est < self._pipeline_min_free_bytes:
                        can_pipeline = False
                    elif free_est < _PIPELINE_FULL_FREE_BYTES and len(self._pipelined_layer_order) >= 2:
                        # Under moderate headroom (24..30 GiB), pipeline only the first half of expert layers to cap
                        # cross-step grad residency while still hiding ~half of expert AdamW behind Step t+1 Forward.
                        half_n = max(1, len(self._pipelined_layer_order) // 2)
                        pipe_max_layer_idx = self._pipelined_layer_order[half_n - 1]

        deferred_by_layer: dict[int, list[tuple[Any, ...]]] = defaultdict(list)

        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        sync_cuda_chunks_by_dev: dict[
            torch.device,
            list[tuple[str, list[_FusedUpdate], tuple, Tensor | None]],
        ] = defaultdict(list)
        chunk_ordinals: dict[tuple, int] = defaultdict(int)
        cuda_available = torch.cuda.is_available()
        layout_cache = self._static_chunk_layouts
        fast_meta = self._param_fast_meta
        fused_params = []
        plain_types = _PLAIN_TENSOR_TYPES
        dtensor_type = DTensor
        fp32_grad_dtypes = _FP32_FUSED_GRAD_DTYPES
        divisor = _DIVISIBILITY_VAL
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
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            eps = group["eps"]
            wd = group["weight_decay"]
            wd_factor = 1.0 - lr * wd
            omb1, omb2 = 1.0 - beta1, 1.0 - beta2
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

                pid = id(p)
                grad_divisor = grad_divisors.get(pid, 1.0) if has_divisors else 1.0

                if can_pipeline:
                    pipe_layer = pipelined_map.get(pid)
                    if pipe_layer is not None and (pipe_max_layer_idx is None or pipe_layer <= pipe_max_layer_idx):
                        # Detach p.grad immediately after capturing the reference so optimizer.zero_grad() cannot
                        # mutate or zero a gradient currently being consumed by opt_stream. Reuse the per-(group, step)
                        # cached hp tuple and step_mix so pipelined buckets hit _StaticChunkLayout's fast path.
                        p.grad = None
                        p_dt = p.dtype
                        cached_hp: tuple[float, float, float, float, float, float, float, float] | None = None
                        cached_mix: int | None = None
                        if p_dt == torch.bfloat16:
                            cached_hp = bf16_hp_cache.get(step)
                            if cached_hp is None:
                                cached_hp = (
                                    beta1,
                                    beta2,
                                    lr / (1.0 - beta1**step),
                                    math.sqrt(1.0 - beta2**step),
                                    eps,
                                    wd_factor,
                                    omb1,
                                    omb2,
                                )
                                bf16_hp_cache[step] = cached_hp
                                step_mix_cache[step] = splitmix_fn(_SR_KEY ^ step)
                            cached_mix = step_mix_cache[step]
                        elif p_dt == torch.float32:
                            cached_hp = fp32_hp_cache.get(step)
                            if cached_hp is None:
                                cached_hp = (
                                    beta1,
                                    beta2,
                                    lr / (1.0 - beta1**step),
                                    1.0 / math.sqrt(1.0 - beta2**step),
                                    eps,
                                    wd_factor,
                                    omb1,
                                    omb2,
                                )
                                fp32_hp_cache[step] = cached_hp
                        deferred_by_layer[pipe_layer].append(
                            (
                                p,
                                name,
                                grad,
                                state,
                                step,
                                grad_divisor,
                                beta1,
                                beta2,
                                lr,
                                eps,
                                wd,
                                wd_factor,
                                omb1,
                                omb2,
                                cached_hp,
                                cached_mix,
                            )
                        )
                        continue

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
                                n % divisor == 0,
                                p_ptr % divisor == 0,
                                ea_ptr % divisor == 0,
                                easq_ptr % divisor == 0,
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
                            seed = splitmix_fn(step_mix_cache[step] ^ meta[22]) & seed_mask
                            div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                            key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                            launch_key = (key, grad_divisor)
                            launch = pending[launch_key]
                            launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp, seed, div))
                            cap = launch_caps.get(dev)
                            if cap is None:
                                cap = _tensors_per_launch(dev)
                                launch_caps[dev] = cap
                            if len(launch) == cap:
                                ord_key = ("bf16", launch_key)
                                ord_idx = chunk_ordinals[ord_key]
                                chunk_ordinals[ord_key] = ord_idx + 1
                                eff_scale = resolve_scale(dev, grad_divisor)
                                if dev.type == "cuda" and cuda_available:
                                    sync_cuda_chunks_by_dev[dev].append(
                                        ("bf16", list(launch), (ord_key, ord_idx), eff_scale)
                                    )
                                else:
                                    _fused_adam_bf16_step(
                                        launch,
                                        eff_scale,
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
                            div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                            key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                            launch_key = (key, grad_divisor)
                            launch = pending_fp32[launch_key]
                            launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_f32, 0, div))
                            cap = launch_caps.get(dev)
                            if cap is None:
                                cap = _tensors_per_launch(dev)
                                launch_caps[dev] = cap
                            if len(launch) == cap:
                                ord_key = ("fp32", launch_key)
                                ord_idx = chunk_ordinals[ord_key]
                                chunk_ordinals[ord_key] = ord_idx + 1
                                eff_scale = resolve_scale(dev, grad_divisor)
                                if dev.type == "cuda" and cuda_available:
                                    sync_cuda_chunks_by_dev[dev].append(
                                        ("fp32", list(launch), (ord_key, ord_idx), eff_scale)
                                    )
                                else:
                                    _fused_adam_fp32_step(
                                        launch,
                                        eff_scale,
                                        skip,
                                        layout_cache=layout_cache,
                                        cache_key=(ord_key, ord_idx),
                                    )
                                launch.clear()
                            continue
                step_size = lr / (1.0 - beta1**step)
                bc2_sqrt = math.sqrt(1.0 - beta2**step)
                eff_scale = resolve_scale(to_local(grad).device, grad_divisor)
                if p.dtype == torch.bfloat16:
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
                        sr_seed_pair(_SR_KEY, step, param_index_fn(name)),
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
                eff_scale = resolve_scale(dev, launch_key[1])
                if dev.type == "cuda" and cuda_available:
                    sync_cuda_chunks_by_dev[dev].append(("bf16", launch, (ord_key, ord_idx), eff_scale))
                else:
                    _fused_adam_bf16_step(
                        launch,
                        eff_scale,
                        skip,
                        layout_cache=layout_cache,
                        cache_key=(ord_key, ord_idx),
                    )
        for launch_key, launch in pending_fp32.items():
            if launch:
                dev = launch[0].tensors[0].device
                ord_key = ("fp32", launch_key)
                ord_idx = chunk_ordinals[ord_key]
                chunk_ordinals[ord_key] = ord_idx + 1
                eff_scale = resolve_scale(dev, launch_key[1])
                if dev.type == "cuda" and cuda_available:
                    sync_cuda_chunks_by_dev[dev].append(("fp32", launch, (ord_key, ord_idx), eff_scale))
                else:
                    _fused_adam_fp32_step(
                        launch,
                        eff_scale,
                        skip,
                        layout_cache=layout_cache,
                        cache_key=(ord_key, ord_idx),
                    )
        # Upload ALL synchronous chunks per CUDA device in ONE packed 16-byte-aligned H2D DMA + single staging slot.
        for dev in sorted(sync_cuda_chunks_by_dev, key=lambda d: (-1 if d.index is None else d.index)):
            dev_chunks = sync_cuda_chunks_by_dev[dev]
            cap = launch_caps.get(dev)
            if cap is None:
                cap = _tensors_per_launch(dev)
                launch_caps[dev] = cap
            sync_pack_inputs: list[tuple[int, Tensor, Tensor, Tensor | None]] = []
            sync_specs: list[tuple[str, list[_FusedUpdate], int, Tensor | None]] = []
            for kind, sub, c_key, eff_scale in dev_chunks:
                idx_tbl, hp_tbl, num_progs, packed = _resolve_chunk_tables(sub, layout_cache, c_key, dev)
                sync_pack_inputs.append((len(sub), idx_tbl, hp_tbl, packed))
                sync_specs.append((kind, sub, num_progs, eff_scale))
            sync_views, sync_slot = _stage_packed_chunks(dev, sync_pack_inputs)
            try:
                for (kind, sub, num_progs, eff_scale), (dev_idx, dev_hp) in zip(sync_specs, sync_views, strict=True):
                    if kind == "bf16":
                        _launch_fused(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
                    else:
                        _launch_fused_fp32(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
            finally:
                _finish_staging_slot(sync_slot, dev)
        if deferred_by_layer:
            buckets = _build_pipeline_layer_buckets(sorted(deferred_by_layer))
            ring_id = self._pipeline_steps_seen & 1

            # Partition buckets into CUDA (coalesced packed-DMA + single opt_stream launch block) vs CPU test path.
            cuda_buckets_by_dev: dict[
                torch.device,
                list[tuple[int, tuple[int, ...], list[tuple[Any, ...]]]],
            ] = defaultdict(list)
            cpu_buckets: list[tuple[int, tuple[int, ...], list[tuple[Any, ...]]]] = []
            for b_idx, b_layers in enumerate(buckets):
                b_recs: list[tuple[Any, ...]] = []
                for lyr in b_layers:
                    b_recs.extend(deferred_by_layer[lyr])
                if not b_recs:
                    continue
                b_dev = b_recs[0][0].device
                if b_dev.type == "cuda" and torch.cuda.is_available():
                    cuda_buckets_by_dev[b_dev].append((b_idx, tuple(b_layers), b_recs))
                else:
                    cpu_buckets.append((b_idx, tuple(b_layers), b_recs))

            # Pre-stage ALL CUDA buckets per device on default_stream in ONE packed H2D DMA before recording ready_evt,
            # then launch all coalesced buckets inside ONE ``with torch.cuda.stream(opt_stream):`` block (zero host
            # allocations, zero Event() allocations, and only ~5 Triton launches instead of 29).
            for dev in sorted(cuda_buckets_by_dev, key=lambda d: (-1 if d.index is None else d.index)):
                dev_buckets = cuda_buckets_by_dev[dev]
                opt_stream = self._get_opt_stream(dev)
                cap = launch_caps.get(dev)
                if cap is None:
                    cap = _tensors_per_launch(dev)
                    launch_caps[dev] = cap

                all_pack_inputs: list[tuple[int, Tensor, Tensor, Tensor | None]] = []
                staged_bucket_specs: list[
                    tuple[
                        int,
                        tuple[int, ...],
                        list[tuple[str, list[_FusedUpdate], int, int, Tensor | None]],
                        list[tuple[Any, ...]],
                        list[Any],
                    ]
                ] = []

                for b_idx, b_layers, b_recs in dev_buckets:
                    b_pending_bf16: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
                    b_pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
                    b_eager_fallback: list[tuple[Any, ...]] = []
                    b_keepalive: list[Any] = []
                    if grad_scale is not None:
                        b_keepalive.append(grad_scale)
                    if skip is not None:
                        b_keepalive.append(skip)

                    for rec in b_recs:
                        (
                            p,
                            name,
                            grad,
                            state,
                            step,
                            grad_divisor,
                            beta1,
                            beta2,
                            lr,
                            eps,
                            wd,
                            wd_factor,
                            omb1,
                            omb2,
                        ) = rec[:14]
                        cached_hp = rec[14] if len(rec) > 14 else None
                        cached_mix = rec[15] if len(rec) > 15 else None
                        b_keepalive.append(grad)
                        pid = id(p)
                        p_dtype = p.dtype
                        if use_triton and (p_dtype == torch.bfloat16 or p_dtype == torch.float32):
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
                                lea = (
                                    ea._local_tensor if meta[20] else (ea if type(ea) in plain_types else to_local(ea))
                                )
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
                                    n % divisor == 0,
                                    p_ptr % divisor == 0,
                                    ea_ptr % divisor == 0,
                                    easq_ptr % divisor == 0,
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
                            local_g = grad if type(grad) in plain_types else to_local(grad)
                            local_g.record_stream(opt_stream)

                            if meta[23]:
                                fused_params.append(p)
                                if not n:
                                    continue
                                hp = (
                                    cached_hp
                                    if cached_hp is not None
                                    else (
                                        beta1,
                                        beta2,
                                        lr / (1.0 - beta1**step),
                                        math.sqrt(1.0 - beta2**step),
                                        eps,
                                        wd_factor,
                                        omb1,
                                        omb2,
                                    )
                                )
                                step_mix = cached_mix if cached_mix is not None else splitmix_fn(_SR_KEY ^ step)
                                seed = splitmix_fn(step_mix ^ meta[22]) & seed_mask
                                div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                                key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                                b_pending_bf16[(key, grad_divisor)].append(
                                    _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp, seed, div)
                                )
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
                                hp_f32 = (
                                    cached_hp
                                    if cached_hp is not None
                                    else (
                                        beta1,
                                        beta2,
                                        lr / (1.0 - beta1**step),
                                        1.0 / math.sqrt(1.0 - beta2**step),
                                        eps,
                                        wd_factor,
                                        omb1,
                                        omb2,
                                    )
                                )
                                div = (meta[10], meta[11], local_g.data_ptr() % divisor == 0, meta[12], meta[13])
                                key = (meta[15], (local_g.device, local_g.dtype), meta[16], meta[17], div)
                                b_pending_fp32[(key, grad_divisor)].append(
                                    _FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_f32, 0, div)
                                )
                                continue

                        b_eager_fallback.append(rec)

                    b_chunks: list[tuple[str, list[_FusedUpdate], int, int, Tensor | None]] = []
                    for kind, bucket_map in (("bf16", b_pending_bf16), ("fp32", b_pending_fp32)):
                        for launch_key, updates in bucket_map.items():
                            eff_scale = resolve_scale(dev, launch_key[1])
                            if eff_scale is not None:
                                b_keepalive.append(eff_scale)
                                if eff_scale.is_cuda:
                                    eff_scale.record_stream(opt_stream)
                            for part_idx, start in enumerate(range(0, len(updates), cap)):
                                sub = updates[start : start + cap]
                                cache_key = ("pipe_bkt", b_idx, kind, launch_key, part_idx)
                                idx_tbl, hp_tbl, num_progs, packed = _resolve_chunk_tables(
                                    sub, layout_cache, cache_key, dev
                                )
                                pack_idx = len(all_pack_inputs)
                                all_pack_inputs.append((len(sub), idx_tbl, hp_tbl, packed))
                                b_chunks.append((kind, sub, pack_idx, num_progs, eff_scale))
                    for rec in b_eager_fallback:
                        sc = resolve_scale(to_local(rec[2]).device, rec[5])
                        if sc is not None:
                            b_keepalive.append(sc)
                            if sc.is_cuda:
                                sc.record_stream(opt_stream)
                    staged_bucket_specs.append((b_idx, b_layers, b_chunks, b_eager_fallback, b_keepalive))

                # Upload ALL buckets' launch tables in ONE non-blocking H2D DMA on default_stream BEFORE ready_evt.
                dev_views, batch_slot = _stage_packed_chunks(dev, all_pack_inputs)
                cur_stream = torch.cuda.current_stream(dev)
                ready_evt = self._get_ready_event(dev, ring_id)
                ready_evt.record(cur_stream)
                opt_stream.wait_event(ready_evt)
                if grad_scale is not None and grad_scale.is_cuda and grad_scale.device == dev:
                    grad_scale.record_stream(opt_stream)
                if skip is not None and skip.is_cuda and skip.device == dev:
                    skip.record_stream(opt_stream)

                pipe_max_progs = _pipe_max_programs(dev)
                with torch.cuda.stream(opt_stream):
                    try:
                        for b_idx, b_layers, b_chunks, b_eager_fallback, b_keepalive in staged_bucket_specs:
                            for kind, sub, pack_idx, num_progs, eff_scale in b_chunks:
                                dev_idx, dev_hp = dev_views[pack_idx]
                                if kind == "bf16":
                                    if pipe_max_progs > 0 and num_progs > pipe_max_progs:
                                        _launch_fused_capped(
                                            sub, dev_idx, dev_hp, num_progs, pipe_max_progs, eff_scale, skip, cap
                                        )
                                    else:
                                        _launch_fused(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
                                else:
                                    if pipe_max_progs > 0 and num_progs > pipe_max_progs:
                                        _launch_fused_fp32_capped(
                                            sub, dev_idx, dev_hp, num_progs, pipe_max_progs, eff_scale, skip, cap
                                        )
                                    else:
                                        _launch_fused_fp32(sub, dev_idx, dev_hp, num_progs, eff_scale, skip, cap)
                            if b_eager_fallback:
                                fb_fused = self._step_deferred_layer_records(
                                    layer_idx=b_layers[0],
                                    records=b_eager_fallback,
                                    resolve_scale=resolve_scale,
                                    skip=skip,
                                    opt_stream=opt_stream,
                                )
                                if fb_fused:
                                    fused_params.extend(fb_fused)
                            done_evt = self._get_bucket_event(dev, ring_id, b_idx)
                            done_evt.record(opt_stream)
                            pending_entry = _PendingPipelinedLayer(
                                device=dev,
                                event=done_evt,
                                keepalive=tuple(b_keepalive),
                                layer_indices=b_layers,
                                cpu_run_fn=None,
                            )
                            for lyr in b_layers:
                                self._pending_pipelined[lyr] = pending_entry
                    finally:
                        _finish_staging_slot(batch_slot, dev)

            for b_idx, b_layers, b_recs in cpu_buckets:
                layer_dev = b_recs[0][0].device
                keepalive: list[Any] = [rec[2] for rec in b_recs]
                if grad_scale is not None:
                    keepalive.append(grad_scale)
                if skip is not None:
                    keepalive.append(skip)
                for rec in b_recs:
                    sc = resolve_scale(to_local(rec[2]).device, rec[5])
                    if sc is not None:
                        keepalive.append(sc)

                # Off CUDA, execute deferred expert bucket lazily on first wait_pipelined_layer / flush so CPU
                # multi-step tests authentically exercise bucketed deferral, zero_grad safety, and bit-exact parity.
                def _run_cpu_bucket(_idx: int = b_idx, _recs: list[tuple[Any, ...]] = b_recs) -> None:
                    with torch.no_grad():
                        bucket_fused_cpu = self._step_deferred_layer_records(
                            layer_idx=_idx,
                            records=_recs,
                            resolve_scale=resolve_scale,
                            skip=skip,
                            opt_stream=None,
                        )
                        if bucket_fused_cpu:
                            torch.autograd.graph.increment_version(bucket_fused_cpu)

                pending_cpu = _PendingPipelinedLayer(
                    device=layer_dev,
                    event=None,
                    keepalive=tuple(keepalive),
                    layer_indices=b_layers,
                    cpu_run_fn=_run_cpu_bucket,
                )
                for lyr in b_layers:
                    self._pending_pipelined[lyr] = pending_cpu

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
    pipelined_layers = optimizer.configure_expert_pipeline(model)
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
        pipe_note = f", step-pipelined {pipelined_layers} expert layers" if pipelined_layers > 0 else ""
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params ({fp32_step}){pipe_note}"
        )
    return optimizer
