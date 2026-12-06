"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_str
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
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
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
# Reusable per-device ring of packed pinned+device staging buffers eliminating per-step cudaHostAlloc/cudaFreeHost
# and per-launch device allocation stalls while protecting device tables until after the Triton kernel finishes.
_STAGING_POOL_SLOTS = 32
_STAGING_ALIGN_BYTES = 16
_MAX_ADAM_GRAPH_CAPTURE_ATTEMPTS = 2
_PLAIN_TENSOR_TYPES = (Tensor, torch.nn.Parameter)


def adamw_cuda_graph_enabled() -> bool:
    """Opt-out switch for persistent static-pointer CUDA Graph capture in ``AdamWBF16.step``."""
    raw = env_str("HALO_ADAMW_CUDA_GRAPH", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


class _CapturedAdamChunk:
    """Static device launch tables + double-buffered pinned host staging for one captured AdamWBF16 Triton launch."""

    __slots__ = (
        "dev_hparams",
        "dev_index",
        "group_indices",
        "is_bf16",
        "num_tensors",
        "param_indices",
        "pinned_hparams",
        "pinned_seeds",
        "states",
    )

    def __init__(
        self,
        *,
        is_bf16: bool,
        dev_index: Tensor,
        dev_hparams: Tensor,
        group_indices: tuple[int, ...],
        states: tuple[dict[str, Any], ...],
        param_indices: tuple[int, ...],
        pin_host: bool,
    ) -> None:
        self.is_bf16 = is_bf16
        self.dev_index = dev_index
        self.dev_hparams = dev_hparams
        self.num_tensors = int(dev_index.shape[1])
        self.group_indices = group_indices
        self.states = states
        self.param_indices = param_indices
        self.pinned_hparams = (
            torch.empty((_HPARAM_ROWS, self.num_tensors), dtype=torch.float32, pin_memory=pin_host),
            torch.empty((_HPARAM_ROWS, self.num_tensors), dtype=torch.float32, pin_memory=pin_host),
        )
        self.pinned_seeds = (
            (
                torch.empty((self.num_tensors,), dtype=torch.int64, pin_memory=pin_host),
                torch.empty((self.num_tensors,), dtype=torch.int64, pin_memory=pin_host),
            )
            if is_bf16
            else None
        )


class _CapturedAdamStepGraph:
    """Persistent single-launch CUDA Graph capturing all fused multi-tensor AdamWBF16 kernels for a static pointer
    layout (e.g. under a static-shape Monolithic/Full-Layer CUDA Graph backbone). Updates only tiny pinned hparam
    (and bf16 seed) tables asynchronously before launching one ``cudaGraphLaunch``."""

    __slots__ = (
        "all_params",
        "all_states",
        "buf_cursor",
        "buf_events",
        "buf_used",
        "chunks",
        "device",
        "grad_scale_dtype",
        "graph",
        "has_grad_scale",
        "has_skip",
        "num_groups",
        "ptr_guards",
        "static_grad_scale",
        "static_skip",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        graph: Any,
        chunks: tuple[_CapturedAdamChunk, ...],
        all_params: list[Tensor],
        all_states: list[dict[str, Any]],
        ptr_guards: tuple[tuple[Tensor, dict[str, Any], Tensor, Tensor, int, int, int, int], ...],
        num_groups: int,
        static_grad_scale: Tensor | None,
        static_skip: Tensor | None,
        buf_events: tuple[Any, Any],
    ) -> None:
        self.device = device
        self.graph = graph
        self.chunks = chunks
        self.all_params = all_params
        self.all_states = all_states
        self.ptr_guards = ptr_guards
        self.num_groups = num_groups
        self.has_grad_scale = static_grad_scale is not None
        self.grad_scale_dtype = static_grad_scale.dtype if static_grad_scale is not None else None
        self.static_grad_scale = static_grad_scale
        self.has_skip = static_skip is not None
        self.static_skip = static_skip
        self.buf_events = buf_events
        self.buf_used = [False, False]
        self.buf_cursor = 0

    def matches(
        self,
        param_groups: list[dict],
        state_map: Mapping[Tensor, dict[str, Any]],
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        if (
            len(param_groups) != self.num_groups
            or (grad_scale is not None) != self.has_grad_scale
            or (skip is not None) != self.has_skip
        ):
            return False
        if grad_scale is not None and grad_scale.dtype != self.grad_scale_dtype:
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

    def update_tables_and_replay(
        self,
        param_groups: list[dict],
        grad_scale: Tensor | None,
        skip: Tensor | None,
        *,
        increment_steps: bool = True,
    ) -> None:
        if increment_steps:
            for st in self.all_states:
                st["step"] += 1

        if (
            self.static_grad_scale is not None
            and grad_scale is not None
            and self.static_grad_scale.data_ptr() != grad_scale.data_ptr()
        ):
            self.static_grad_scale.copy_(grad_scale, non_blocking=True)
        if self.static_skip is not None and skip is not None and self.static_skip.data_ptr() != skip.data_ptr():
            self.static_skip.copy_(skip, non_blocking=True)

        buf_idx = self.buf_cursor
        self.buf_cursor = buf_idx ^ 1
        evt = self.buf_events[buf_idx]
        if self.buf_used[buf_idx] and evt is not None and not evt.query():
            evt.synchronize()

        # Precompute per-group scalars once outside the per-chunk loop.
        group_scalars = []
        for grp in param_groups:
            b1, b2 = grp["betas"]
            lr = float(grp["lr"])
            eps = grp["eps"]
            wd = grp["weight_decay"]
            group_scalars.append((b1, b2, lr, eps, 1.0 - lr * wd, 1.0 - b1, 1.0 - b2))

        splitmix_fn = _splitmix64
        seed_mask = _SR_SEED_MASK
        hp_cache: dict[tuple[bool, int, int], tuple[float, float, float, float, float, float, float, float]] = {}
        step_mix_cache: dict[int, int] = {}

        for chunk in self.chunks:
            k = chunk.num_tensors
            p_hp = chunk.pinned_hparams[buf_idx]
            g_ids = chunk.group_indices
            sts = chunk.states
            is_bf16 = chunk.is_bf16
            g0 = g_ids[0]
            st0_step = sts[0]["step"]
            uniform = all(g_ids[i] == g0 and sts[i]["step"] == st0_step for i in range(1, k))
            if uniform:
                ck = (is_bf16, g0, st0_step)
                hp0 = hp_cache.get(ck)
                if hp0 is None:
                    b1, b2, lr, eps, wd_f, omb1, omb2 = group_scalars[g0]
                    bc2_s = math.sqrt(1.0 - b2**st0_step)
                    hp0 = (
                        b1,
                        b2,
                        lr / (1.0 - b1**st0_step),
                        bc2_s if is_bf16 else (1.0 / bc2_s),
                        eps,
                        wd_f,
                        omb1,
                        omb2,
                    )
                    hp_cache[ck] = hp0
                for row_i, val in enumerate(hp0):
                    p_hp[row_i].fill_(val)
            else:
                cols = []
                for i in range(k):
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
                    cols.append(hpi)
                p_hp.copy_(torch.tensor(list(zip(*cols, strict=True)), dtype=torch.float32))
            chunk.dev_hparams.copy_(p_hp, non_blocking=True)

            if is_bf16 and chunk.pinned_seeds is not None:
                p_sd = chunk.pinned_seeds[buf_idx]
                p_idxs = chunk.param_indices
                seeds_list = [0] * k
                for i in range(k):
                    sti = sts[i]["step"]
                    mix = step_mix_cache.get(sti)
                    if mix is None:
                        mix = splitmix_fn(_SR_KEY ^ sti)
                        step_mix_cache[sti] = mix
                    seeds_list[i] = splitmix_fn(mix ^ p_idxs[i]) & seed_mask
                p_sd.copy_(torch.tensor(seeds_list, dtype=torch.int64))
                chunk.dev_index[_ROW_SEED.value].copy_(p_sd, non_blocking=True)

        self.graph.replay()
        if evt is not None:
            evt.record(torch.cuda.current_stream(self.device))
            self.buf_used[buf_idx] = True
        torch.autograd.graph.increment_version(self.all_params)


def _staging_byte_layout(num_tensors: int) -> tuple[int, int, int]:
    idx_bytes = _INDEX_ROWS * num_tensors * 8
    hp_off = ((idx_bytes + _STAGING_ALIGN_BYTES - 1) // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
    hp_end = hp_off + _HPARAM_ROWS * num_tensors * 4
    return idx_bytes, hp_off, hp_end


class _LaunchStagingSlot:
    """One reusable packed pinned+device staging buffer (index + 16B-aligned hparams) guarded by a CUDA event."""

    __slots__ = ("capacity", "dev_raw", "event", "pinned_raw", "used")

    def __init__(self, device: torch.device, capacity: int):
        self.capacity = capacity
        _, _, total_bytes = _staging_byte_layout(capacity)
        self.pinned_raw = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
        self.dev_raw = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        self.event = torch.cuda.Event()
        self.used = False


class _LaunchStagingPool:
    """Per-device ring of :class:`_LaunchStagingSlot` instances avoiding per-step ``pin_memory()`` stalls."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_LaunchStagingSlot] = []
        self._cursor = 0

    def acquire(self, num_tensors: int) -> _LaunchStagingSlot:
        needed = max(_MAX_TENSORS_PER_LAUNCH, num_tensors)
        # Reuse any already-completed slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N while backward drains on GPU.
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


@functools.lru_cache(maxsize=16384)
def _cached_sr_param_index(name: str) -> int:
    return sr_param_index(name)


def _stage_launch_tables(
    device: torch.device, index: Tensor, hparams: Tensor
) -> tuple[Tensor, Tensor, _LaunchStagingSlot | None]:
    """Transfer launch tables via reusable pinned+device buffers on CUDA (zero per-step ``cudaHostAlloc`` or
    device ``empty`` stalls), falling back to ``pin_memory().to(...)`` off CUDA or under CUDA Graph capture."""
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
    idx_bytes, hp_off, hp_end = _staging_byte_layout(k)
    slot.pinned_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, k).copy_(index)
    slot.pinned_raw[hp_off:hp_end].view(torch.float32).view(_HPARAM_ROWS, k).copy_(hparams)
    slot.dev_raw[:hp_end].copy_(slot.pinned_raw[:hp_end], non_blocking=True)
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
    seed = sr_seed_pair(_SR_KEY, step, _cached_sr_param_index(name))[0]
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
    if all(u.hparams is hp0 or u.hparams == hp0 for u in updates):
        hparams = torch.tensor(hp0, dtype=torch.float32).unsqueeze(1).expand(_HPARAM_ROWS, n_tensors).contiguous()
    else:
        hparams = torch.tensor(list(zip(*(u.hparams for u in updates), strict=True)), dtype=torch.float32)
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


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    dev_index, dev_hparams, slot = _stage_launch_tables(device, index, hparams)
    try:
        _launch_fused(updates, dev_index, dev_hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))
    finally:
        _finish_staging_slot(slot, device)


def _fused_adam_fp32_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty fp32 ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    dev_index, dev_hparams, slot = _stage_launch_tables(device, index, hparams)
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
        self._graph_plan: _CapturedAdamStepGraph | None = None
        self._last_stable_sig: tuple | None = None
        self._graph_capture_attempts: int = 0

    def _invalidate_step_graph(self) -> None:
        self._graph_plan = None
        self._last_stable_sig = None

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self._invalidate_step_graph()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._invalidate_step_graph()

    def settle_step(self, skipped: bool) -> None:
        super().settle_step(skipped)
        if skipped:
            self._invalidate_step_graph()

    def _compute_static_step_signature(
        self, grad_scale: Tensor | None, skip: Tensor | None
    ) -> tuple[torch.device, tuple] | None:
        """Return ``(device, ptr_signature)`` when every parameter is an initialized single-device plain CUDA tensor
        eligible for fused Triton stepping; return ``None`` otherwise."""
        if (
            not self._use_triton
            or not adamw_cuda_graph_enabled()
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        plain_types = _PLAIN_TENSOR_TYPES
        state_map = self.state
        device: torch.device | None = None
        sig_items: list[tuple[int, int, int, int, int]] = []
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None or not p.is_cuda or p.device.type != "cuda":
                    return None
                if type(p) not in plain_types or type(grad) not in plain_types:
                    return None
                state = state_map.get(p)
                if not state:
                    return None
                if p.dtype != torch.bfloat16 and not _supports_fused_fp32(p, state):
                    return None
                n = p.numel()
                if n <= 0 or not p.is_contiguous() or not grad.is_contiguous():
                    return None
                ea = state["exp_avg"]
                easq = state["exp_avg_sq"]
                if type(ea) not in plain_types or type(easq) not in plain_types:
                    return None
                if not ea.is_contiguous() or not easq.is_contiguous():
                    return None
                if device is None:
                    device = p.device
                elif p.device != device or grad.device != device or ea.device != device or easq.device != device:
                    return None
                sig_items.append((p.data_ptr(), grad.data_ptr(), ea.data_ptr(), easq.data_ptr(), n))
        if device is None or not sig_items:
            return None
        meta = (
            len(self.param_groups),
            grad_scale is not None,
            grad_scale.dtype if grad_scale is not None else None,
            skip is not None,
        )
        return device, (meta, tuple(sig_items))

    def _capture_static_step_graph(
        self, device: torch.device, grad_scale: Tensor | None, skip: Tensor | None
    ) -> _CapturedAdamStepGraph | None:
        """Capture all fused multi-tensor AdamWBF16 launches into ONE persistent CUDA Graph and execute the current
        step exactly once via ``replay()``."""
        self._graph_capture_attempts += 1
        try:
            plain_types = _PLAIN_TENSOR_TYPES
            divisor = _DIVISIBILITY_VAL
            cap = _tensors_per_launch(device)
            param_index_fn = _cached_sr_param_index
            splitmix_fn = _splitmix64
            seed_mask = _SR_SEED_MASK
            state_map = self.state

            all_params: list[Tensor] = []
            all_states: list[dict[str, Any]] = []
            ptr_guards: list[tuple[Tensor, dict[str, Any], Tensor, Tensor, int, int, int, int]] = []
            pending_bf16: dict[tuple, list[tuple[_FusedUpdate, int, dict[str, Any], int]]] = defaultdict(list)
            pending_fp32: dict[tuple, list[tuple[_FusedUpdate, int, dict[str, Any], int]]] = defaultdict(list)
            bf16_launches: list[list[tuple[_FusedUpdate, int, dict[str, Any], int]]] = []
            fp32_launches: list[list[tuple[_FusedUpdate, int, dict[str, Any], int]]] = []

            for g_idx, group in enumerate(self.param_groups):
                b1, b2 = group["betas"]
                lr = float(group["lr"])
                eps = group["eps"]
                wd_f = 1.0 - lr * group["weight_decay"]
                omb1 = 1.0 - b1
                omb2 = 1.0 - b2
                for p, name in zip(group["params"], group["param_names"], strict=True):
                    state = state_map[p]
                    step = state["step"] + 1
                    grad = p.grad
                    assert grad is not None and type(p) in plain_types
                    ea = state["exp_avg"]
                    easq = state["exp_avg_sq"]
                    n = p.numel()
                    div = (
                        n % divisor == 0,
                        p.data_ptr() % divisor == 0,
                        grad.data_ptr() % divisor == 0,
                        ea.data_ptr() % divisor == 0,
                        easq.data_ptr() % divisor == 0,
                    )
                    key = (
                        (device, p.dtype),
                        (device, grad.dtype),
                        (device, ea.dtype),
                        (device, easq.dtype),
                        div,
                    )
                    bc2_s = math.sqrt(1.0 - b2**step)
                    all_params.append(p)
                    all_states.append(state)
                    ptr_guards.append(
                        (p, state, ea, easq, p.data_ptr(), grad.data_ptr(), ea.data_ptr(), easq.data_ptr())
                    )
                    if p.dtype == torch.bfloat16:
                        p_idx = param_index_fn(name)
                        seed = splitmix_fn(splitmix_fn(_SR_KEY ^ step) ^ p_idx) & seed_mask
                        hp = (b1, b2, lr / (1.0 - b1**step), bc2_s, eps, wd_f, omb1, omb2)
                        bucket = pending_bf16[key]
                        bucket.append((_FusedUpdate(p, (p, grad, ea, easq), hp, seed, div), g_idx, state, p_idx))
                        if len(bucket) == cap:
                            bf16_launches.append(list(bucket))
                            bucket.clear()
                    else:
                        hp_f32 = (b1, b2, lr / (1.0 - b1**step), 1.0 / bc2_s, eps, wd_f, omb1, omb2)
                        bucket = pending_fp32[key]
                        bucket.append((_FusedUpdate(p, (p, grad, ea, easq), hp_f32, 0, div), g_idx, state, 0))
                        if len(bucket) == cap:
                            fp32_launches.append(list(bucket))
                            bucket.clear()

            for bucket in pending_bf16.values():
                if bucket:
                    bf16_launches.append(bucket)
            for bucket in pending_fp32.values():
                if bucket:
                    fp32_launches.append(bucket)

            static_grad_scale = grad_scale.detach().clone() if grad_scale is not None else None
            static_skip = skip.detach().clone() if skip is not None else None

            chunks: list[_CapturedAdamChunk] = []
            launch_specs: list[tuple[bool, list[_FusedUpdate], Tensor, Tensor, int]] = []
            for is_bf16, launch_group in ((True, bf16_launches), (False, fp32_launches)):
                for items in launch_group:
                    updates = [it[0] for it in items]
                    idx_cpu, hp_cpu, num_programs = _launch_tables(updates)
                    dev_idx = idx_cpu.to(device=device, non_blocking=False)
                    dev_hp = hp_cpu.to(device=device, non_blocking=False)
                    chunks.append(
                        _CapturedAdamChunk(
                            is_bf16=is_bf16,
                            dev_index=dev_idx,
                            dev_hparams=dev_hp,
                            group_indices=tuple(it[1] for it in items),
                            states=tuple(it[2] for it in items),
                            param_indices=tuple(it[3] for it in items),
                            pin_host=device.type == "cuda",
                        )
                    )
                    launch_specs.append((is_bf16, updates, dev_idx, dev_hp, num_programs))

            torch.cuda.synchronize(device)
            capture_stream = torch.cuda.Stream(device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                for is_bf16, updates, dev_idx, dev_hp, num_programs in launch_specs:
                    if is_bf16:
                        _launch_fused(updates, dev_idx, dev_hp, num_programs, static_grad_scale, static_skip, cap)
                    else:
                        _launch_fused_fp32(updates, dev_idx, dev_hp, num_programs, static_grad_scale, static_skip, cap)
            torch.cuda.synchronize(device)

            buf_events = (torch.cuda.Event(), torch.cuda.Event())
            plan = _CapturedAdamStepGraph(
                device=device,
                graph=graph,
                chunks=tuple(chunks),
                all_params=all_params,
                all_states=all_states,
                ptr_guards=tuple(ptr_guards),
                num_groups=len(self.param_groups),
                static_grad_scale=static_grad_scale,
                static_skip=static_skip,
                buf_events=buf_events,
            )
            if is_global_main_process():
                logger.info(
                    "AdamWBF16 captured static CUDA graph (%d params, %d launches, grad_scale=%s, skip=%s)",
                    len(all_params),
                    len(chunks),
                    static_grad_scale is not None,
                    static_skip is not None,
                )
            return plan
        except Exception as exc:
            if is_global_main_process():
                logger.warning(
                    "AdamWBF16 static CUDA graph capture skipped (%s: %s); falling back to eager fused launches.",
                    type(exc).__name__,
                    exc,
                )
            return None

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)

        # Fast path: replay persistent static-pointer CUDA graph when all param/grad/state pointers match.
        plan = self._graph_plan
        if plan is not None:
            if plan.matches(self.param_groups, self.state, grad_scale, skip):
                plan.update_tables_and_replay(self.param_groups, grad_scale, skip, increment_steps=True)
                return loss
            self._invalidate_step_graph()

        # Stability trigger: after 2 consecutive steps with identical CUDA pointers, capture the static step graph
        # BEFORE executing kernels and replay it once for this step (zero double-step).
        if self._graph_plan is None and self._graph_capture_attempts < _MAX_ADAM_GRAPH_CAPTURE_ATTEMPTS:
            sig_info = self._compute_static_step_signature(grad_scale, skip)
            if sig_info is not None:
                dev, sig = sig_info
                if sig == self._last_stable_sig:
                    captured = self._capture_static_step_graph(dev, grad_scale, skip)
                    if captured is not None:
                        self._graph_plan = captured
                        captured.update_tables_and_replay(self.param_groups, grad_scale, skip, increment_steps=True)
                        return loss
                else:
                    self._last_stable_sig = sig
            else:
                self._last_stable_sig = None

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp32: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        plain_types = _PLAIN_TENSOR_TYPES
        divisor = _DIVISIBILITY_VAL
        launch_caps: dict[torch.device, int] = {}
        param_index_fn = _cached_sr_param_index
        splitmix_fn = _splitmix64
        seed_mask = _SR_SEED_MASK
        use_triton = self._use_triton
        state_map = self.state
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
                        seed = splitmix_fn(step_mix_cache[step] ^ param_index_fn(name)) & seed_mask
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
                        launch = pending[key]
                        launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp, seed, div))
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            _fused_adam_bf16_step(launch, grad_scale, skip)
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
                        launch = pending_fp32[key]
                        launch.append(_FusedUpdate(p, (local_p, local_g, local_ea, local_easq), hp_f32, 0, div))
                        cap = launch_caps.get(dev)
                        if cap is None:
                            cap = _tensors_per_launch(dev)
                            launch_caps[dev] = cap
                        if len(launch) == cap:
                            _fused_adam_fp32_step(launch, grad_scale, skip)
                            launch.clear()
                        continue
                step_size = lr / (1.0 - beta1**step)
                bc2_sqrt = math.sqrt(1.0 - beta2**step)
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
                        sr_seed_pair(_SR_KEY, step, _cached_sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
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

        for launch in pending.values():
            if launch:
                _fused_adam_bf16_step(launch, grad_scale, skip)
        for launch in pending_fp32.values():
            if launch:
                _fused_adam_fp32_step(launch, grad_scale, skip)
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
