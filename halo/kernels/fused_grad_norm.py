"""Deterministic zero-atomic multi-tensor squared L2 gradient norm in Triton.

PyTorch's ``torch._foreach_norm`` splits large tensors into fixed 320-block launches (~500 kernel launches per step for
10B-parameter sharded MoE models). Packing up to 256 same-dtype contiguous CUDA shards into one binary-searched index
table reduces gradient-norm calculation to 2-3 launches per step with deterministic fp32 per-program partial sums.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# 4096 elements/block * 64 blocks/program = 262,144 elements/program (512 KiB of bf16 per CTA).
_BLOCK_SIZE = 4096
_BLOCKS_PER_PROGRAM = 64
_ELEMS_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_NUM_WARPS = 8
_VEC_ALIGN_BYTES = 16

# Binary-search table size: 8 static probes cover up to 256 tensors in a single compiled binary per dtype.
_MAX_TENSORS_PER_LAUNCH = 256
_NUM_HALVINGS = _MAX_TENSORS_PER_LAUNCH.bit_length() - 1
_INDEX_ROWS = 3
_STAGING_POOL_SLOTS = 32
_MAX_SINGLE_TENSOR_NUMEL = (1 << 31) - 1
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})


class _NormStagingSlot:
    """Reusable pinned+device staging buffer pair for one fused grad-norm launch."""

    __slots__ = ("dev_index", "event", "pinned_index", "used")

    def __init__(self, device: torch.device):
        size = _INDEX_ROWS * _MAX_TENSORS_PER_LAUNCH
        self.pinned_index = torch.empty(size, dtype=torch.int64, pin_memory=True)
        self.dev_index = torch.empty(size, dtype=torch.int64, device=device)
        with torch.cuda.device(device):
            self.event = torch.cuda.Event()
        self.used = False


class _NormStagingPool:
    """Per-device ring eliminating per-step ``pin_memory()`` allocations for grad-norm index tables."""

    __slots__ = ("_cursor", "_device", "_slots")

    def __init__(self, device: torch.device):
        self._device = device
        self._slots: list[_NormStagingSlot] = []
        self._cursor = 0

    def acquire(self) -> _NormStagingSlot:
        # Reuse any already-completed slot BEFORE growing the pool so pin_memory() (cudaHostAlloc)
        # never stalls the CUDA context on Steps 2..N while backward/clip drains on GPU.
        n_slots = len(self._slots)
        for offset in range(n_slots):
            idx = (self._cursor + offset) % n_slots
            slot = self._slots[idx]
            if not slot.used or slot.event.query():
                self._cursor = (idx + 1) % n_slots
                return slot
        if n_slots < _STAGING_POOL_SLOTS:
            slot = _NormStagingSlot(self._device)
            self._slots.append(slot)
            self._cursor = 0
            return slot
        idx = self._cursor
        slot = self._slots[idx]
        self._cursor = (idx + 1) % n_slots
        if slot.used and not slot.event.query():
            slot.event.synchronize()
        return slot


_staging_pools: dict[torch.device, _NormStagingPool] = {}


def _stage_index_table(device: torch.device, index: torch.Tensor) -> tuple[torch.Tensor, _NormStagingSlot]:
    pool = _staging_pools.get(device)
    if pool is None:
        pool = _NormStagingPool(device)
        _staging_pools[device] = pool
    slot = pool.acquire()
    k = index.shape[1]
    pinned = slot.pinned_index[: _INDEX_ROWS * k].view(_INDEX_ROWS, k)
    pinned.copy_(index)
    dev = slot.dev_index[: _INDEX_ROWS * k].view(_INDEX_ROWS, k)
    dev.copy_(pinned, non_blocking=True)
    return dev, slot


def _build_norm_index_table(
    tensors: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, int, list[torch.Tensor], list[torch.Tensor]]:
    """Build the ``[3, K]`` int64 launch table ``(first_program, numel, element_offset)`` relative to the first
    element-aligned tensor in ``tensors``, returning ``(index_table, total_programs, accepted, rejected)``."""
    base_ptr: int | None = None
    elem_size = 0
    first_programs: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    accepted: list[torch.Tensor] = []
    rejected: list[torch.Tensor] = []
    total_programs = 0

    for tensor in tensors:
        n = tensor.numel()
        if n <= 0 or n >= _MAX_SINGLE_TENSOR_NUMEL or not tensor.is_contiguous():
            rejected.append(tensor)
            continue
        if base_ptr is None:
            base_ptr = tensor.data_ptr()
            elem_size = tensor.element_size()
        byte_offset = tensor.data_ptr() - base_ptr
        if byte_offset % elem_size != 0:
            rejected.append(tensor)
            continue
        first_programs.append(total_programs)
        numels.append(n)
        offsets.append(byte_offset // elem_size)
        accepted.append(tensor)
        total_programs += (n + _ELEMS_PER_PROGRAM - 1) // _ELEMS_PER_PROGRAM

    index = torch.tensor([first_programs, numels, offsets], dtype=torch.int64)
    return index, total_programs, accepted, rejected


if triton is not None:

    @triton.jit(do_not_specialize=["num_tensors"])
    def _fused_grad_norm_sq_kernel(
        base_ptr,
        index_table,
        partials_ptr,
        num_tensors,
        TABLE_SIZE: tl.constexpr,
        NUM_HALVINGS: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        VEC_ALIGNED: tl.constexpr,
        ALIGN_ELEMS: tl.constexpr,
    ):
        """Deterministic fp32 sum-of-squares across up to ``TABLE_SIZE`` contiguous tensors; one partial per CTA.
        Uses 128-bit alignment hints and ``evict_first`` streaming loads with an unmasked full-block inner loop."""
        pid32 = tl.program_id(0)
        pid = pid32.to(tl.int64)
        tensor = 0
        for level in tl.static_range(NUM_HALVINGS):
            probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
            tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)

        t_i64 = tensor.to(tl.int64)
        nt_i64 = tl.cast(num_tensors, tl.int64)
        first_prog = tl.load(index_table + t_i64)
        n_elements = tl.load(index_table + nt_i64 + t_i64)
        elem_off = tl.load(index_table + 2 * nt_i64 + t_i64)
        if VEC_ALIGNED:
            n_elements = tl.multiple_of(n_elements, ALIGN_ELEMS)
            elem_off = tl.multiple_of(elem_off, ALIGN_ELEMS)

        first_block = (pid - first_prog) * BLOCKS_PER_PROGRAM
        n_full_blocks = n_elements // BLOCK_SIZE
        total_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
        end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, total_blocks)
        full_end = tl.minimum(end_block, n_full_blocks)

        tensor_ptr = base_ptr + elem_off
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        lane = tl.arange(0, BLOCK_SIZE)
        for block in range(first_block, full_end):
            offsets = block * BLOCK_SIZE + lane
            vals = tl.load(tensor_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
            acc += vals * vals

        if end_block > full_end:
            offsets = full_end * BLOCK_SIZE + lane
            mask = offsets < n_elements
            vals = tl.load(tensor_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += vals * vals

        tl.store(partials_ptr + pid, tl.sum(acc, axis=0))

    @triton.jit(
        do_not_specialize=[
            "n0",
            "n1",
            "n2",
            "n3",
            "b1",
            "b2",
            "b3",
        ]
    )
    def _fused_direct_norm_sq_accum_kernel(
        p0,
        p1,
        p2,
        p3,
        n0,
        n1,
        n2,
        n3,
        b1,
        b2,
        b3,
        acc_ptr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        VEC_ALIGNED: tl.constexpr,
        ALIGN_ELEMS: tl.constexpr,
    ):
        """Zero-H2D squared L2 norm accumulator for up to 4 same-dtype contiguous tensors into a single fp32 device
        scalar via one ``tl.atomic_add`` per CTA — zero host index tables, zero pinned staging, zero partials buffer."""
        pid32 = tl.program_id(0)
        pid = pid32.to(tl.int64)
        b1_i64 = tl.cast(b1, tl.int64)
        b2_i64 = tl.cast(b2, tl.int64)
        b3_i64 = tl.cast(b3, tl.int64)

        if pid < b1_i64:
            tensor_ptr = p0
            n_elements = tl.cast(n0, tl.int64)
            first_prog = tl.cast(0, tl.int64)
        elif pid < b2_i64:
            tensor_ptr = p1
            n_elements = tl.cast(n1, tl.int64)
            first_prog = b1_i64
        elif pid < b3_i64:
            tensor_ptr = p2
            n_elements = tl.cast(n2, tl.int64)
            first_prog = b2_i64
        else:
            tensor_ptr = p3
            n_elements = tl.cast(n3, tl.int64)
            first_prog = b3_i64

        if VEC_ALIGNED:
            n_elements = tl.multiple_of(n_elements, ALIGN_ELEMS)

        first_block = (pid - first_prog) * BLOCKS_PER_PROGRAM
        n_full_blocks = n_elements // BLOCK_SIZE
        total_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
        end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, total_blocks)
        full_end = tl.minimum(end_block, n_full_blocks)

        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        lane = tl.arange(0, BLOCK_SIZE)
        for block in range(first_block, full_end):
            offsets = block * BLOCK_SIZE + lane
            vals = tl.load(tensor_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
            acc += vals * vals

        if end_block > full_end:
            offsets = full_end * BLOCK_SIZE + lane
            mask = offsets < n_elements
            vals = tl.load(tensor_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += vals * vals

        tl.atomic_add(acc_ptr, tl.sum(acc, axis=0))


def _foreach_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def fused_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """Summed squared L2 norms of ``shards`` in fp32 on ``device``. Uses fused multi-tensor Triton launches for
    contiguous CUDA bf16/fp16/fp32 shards and ``torch._foreach_norm`` for any remaining or off-CUDA shards."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if triton is None:
        return _foreach_grad_norm_sq(shards, device=device)

    groups: dict[tuple[torch.device, torch.dtype, bool], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for shard in shards:
        if (
            shard.is_cuda
            and shard.is_contiguous()
            and shard.dtype in _SUPPORTED_DTYPES
            and 0 < shard.numel() < _MAX_SINGLE_TENSOR_NUMEL
        ):
            align_elems = _VEC_ALIGN_BYTES // shard.element_size()
            is_aligned = (shard.data_ptr() % _VEC_ALIGN_BYTES == 0) and (shard.numel() % align_elems == 0)
            groups[(shard.device, shard.dtype, is_aligned)].append(shard)
        else:
            fallback.append(shard)

    if not groups:
        return _foreach_grad_norm_sq(fallback, device=device)

    total: torch.Tensor | None = None
    for (shard_device, _dtype, is_aligned), group in groups.items():
        if len(group) == 1 and group[0].numel() < _ELEMS_PER_PROGRAM:
            fallback.append(group[0])
            continue
        for start in range(0, len(group), _MAX_TENSORS_PER_LAUNCH):
            batch = group[start : start + _MAX_TENSORS_PER_LAUNCH]
            index, num_programs, accepted, rejected = _build_norm_index_table(batch)
            if rejected:
                fallback.extend(rejected)
            if not accepted or num_programs == 0:
                continue
            align_elems = (_VEC_ALIGN_BYTES // accepted[0].element_size()) if is_aligned else 1
            dev_index, slot = _stage_index_table(shard_device, index)
            partials = torch.empty((num_programs,), device=shard_device, dtype=torch.float32)
            try:
                _fused_grad_norm_sq_kernel[(num_programs,)](
                    accepted[0],
                    dev_index,
                    partials,
                    len(accepted),
                    TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
                    NUM_HALVINGS=_NUM_HALVINGS,
                    BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                    BLOCK_SIZE=_BLOCK_SIZE,
                    VEC_ALIGNED=is_aligned,
                    ALIGN_ELEMS=align_elems,
                    num_warps=_NUM_WARPS,
                )
            finally:
                slot.event.record(torch.cuda.current_stream(shard_device))
                slot.used = True
            batch_sum = partials.sum(dtype=torch.float32).to(device)
            total = batch_sum if total is None else total + batch_sum

    if fallback:
        fb_sum = _foreach_grad_norm_sq(fallback, device=device)
        total = fb_sum if total is None else total + fb_sum

    if total is None:
        return torch.zeros((), device=device, dtype=torch.float32)
    return total


def accumulate_direct_grad_norm_sq(shards: Sequence[torch.Tensor], out_acc: torch.Tensor) -> None:
    """Accumulate the summed fp32 squared L2 norm of ``shards`` directly into the 0-dim fp32 scalar ``out_acc`` with
    zero H2D staging copies and zero intermediate partials allocations.

    Intended for L2-warm per-layer expert gradients (1–4 tensors per call) when deterministic atomic ordering is not
    required. Falls back cleanly to exact fp32 summation on CPU, non-contiguous tensors, or when Triton is unavailable."""
    if not shards:
        return
    if triton is None or not out_acc.is_cuda or torch.are_deterministic_algorithms_enabled():
        for shard in shards:
            if shard.numel() > 0:
                out_acc.add_(shard.float().pow(2).sum().to(out_acc.device))
        return

    groups: dict[tuple[torch.dtype, bool], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    target_device = out_acc.device
    for shard in shards:
        n = shard.numel()
        if n <= 0:
            continue
        if (
            shard.is_cuda
            and shard.device == target_device
            and shard.is_contiguous()
            and shard.dtype in _SUPPORTED_DTYPES
            and n < _MAX_SINGLE_TENSOR_NUMEL
        ):
            align_elems = _VEC_ALIGN_BYTES // shard.element_size()
            is_aligned = (shard.data_ptr() % _VEC_ALIGN_BYTES == 0) and (n % align_elems == 0)
            groups[(shard.dtype, is_aligned)].append(shard)
        else:
            fallback.append(shard)

    for (_dtype, is_aligned), group in groups.items():
        align_elems = (_VEC_ALIGN_BYTES // group[0].element_size()) if is_aligned else 1
        for start in range(0, len(group), 4):
            batch = group[start : start + 4]
            dummy = batch[0]
            ptrs = [batch[i] if i < len(batch) else dummy for i in range(4)]
            ns = [int(batch[i].numel()) if i < len(batch) else 0 for i in range(4)]
            progs = [(n + _ELEMS_PER_PROGRAM - 1) // _ELEMS_PER_PROGRAM if n > 0 else 0 for n in ns]
            b1 = progs[0]
            b2 = b1 + progs[1]
            b3 = b2 + progs[2]
            total_progs = b3 + progs[3]
            if total_progs == 0:
                continue
            _fused_direct_norm_sq_accum_kernel[(total_progs,)](
                ptrs[0],
                ptrs[1],
                ptrs[2],
                ptrs[3],
                ns[0],
                ns[1],
                ns[2],
                ns[3],
                b1,
                b2,
                b3,
                out_acc,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=_BLOCK_SIZE,
                VEC_ALIGNED=is_aligned,
                ALIGN_ELEMS=align_elems,
                num_warps=_NUM_WARPS,
            )

    for shard in fallback:
        out_acc.add_(shard.float().pow(2).sum().to(target_device))
