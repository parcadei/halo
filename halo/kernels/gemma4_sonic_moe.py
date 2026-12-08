"""Grouped Gemma 4 MoE kernels with an exact-adjoint backward.

Includes grouped GEMM selection, scratch reuse, and dense/expert overlap."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_str, parse_flag
from halo.kernels.gemma4_quack_epilogue import (
    Gemma4QuackEpilogueBundle,
    resolve_gemma4_quack_epilogue,
    run_gemma4_dx2_dgeglu_epilogue,
    run_gemma4_fc1_geglu_epilogue,
)
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.lowp.sm90_fp8_moe import (
    gemma4_fp8_projection_window,
    resolve_gemma4_fp8_projections,
    sm90_fp8_grouped_mm,
    warm_gemma4_fp8_grouped_mm,
)
from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _libdevice_tanh
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _libdevice_tanh = None  # type: ignore[assignment]

try:
    from halo.kernels.fused_glu import is_gelu_tanh_activation as _fused_glu_is_gelu_tanh
    from halo.kernels.moe_route_sort import sort_routing_by_expert as _halo_sort_routing
    from halo.kernels.moe_route_sort import warm_route_sort_kernels as _halo_warm_route_sort
except ImportError:
    _fused_glu_is_gelu_tanh = None
    _halo_sort_routing = None
    _halo_warm_route_sort = None

logger = logging.getLogger(__name__)

SONIC_MOE_DTYPES = (torch.bfloat16,)
_WARMUP_TOKENS = 16
_QUACK_PROBE_ATOL = 5e-2
_SCRATCH_BUCKET_ROWS = 256
# Maximum idle slack before shrinking an oversized scratch slab after an outlier step.
_SCRATCH_MAX_SLACK_MULT = 4
_SCRATCH_MIN_SHRINK_ROWS = 4096
# Limit the worst-case saved receive and activation buffers, regardless of router skew.
_MAX_DEVICE_COUNT_SAVE_BYTES = 384 * 1024**2
_DEVICE_COUNT_ARENA_BYTES = 256 * 1024**2
_DEVICE_COUNT_COMPLETION_BYTES = 32 * 1024**2
_DEVICE_COUNT_CELL_ROWS = 256

# Latched per-(device_idx, dtype) QuACK capability probe results.
_quack_caps_cache: dict[tuple[int, torch.dtype], _QuackCaps] = {}
# Symbolic-layout-keyed compiled QuACK _GemmPlan cache (zero dynamic-shape misses across DeepEP N_recv / total_M).
_quack_direct_plan_cache: dict[tuple[Any, ...], Any] = {}
_quack_direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None
_quack_direct_checked: bool = False
# Latched warmup keys: (device_idx, dtype, hidden, intermediate, num_local_experts, top_k).
_warmed_sonic_keys: set[tuple[int, torch.dtype, int, int, int, int]] = set()
_warmed_device_count_keys: set[tuple[int, torch.dtype, int, int, int, int]] = set()
_warmed_device_count_transport: WeakKeyDictionary = WeakKeyDictionary()
# Epoch-keyed device-count admission cache keyed strictly on rank-uniform metadata.
_DEVICE_COUNT_EPOCH_CACHE_MAX_ENTRIES = 64
_device_count_epoch_cache: dict[tuple[Any, ...], tuple[bool, tuple[range, range] | None]] = {}
# Per-device 256-row bucketed scratch arenas for purely transient default-stream buffers.
_moe_scratch_arenas: dict[int, _MoEScratchArena] = {}


_deepep_capacity_generation: Callable[[], int] | None = None
_deepep_qps = 0
_load_deep_ep: Callable[[], ModuleType] | None = None


def configure_sonic_deepep(
    *, capacity_generation: Callable[[], int], num_qps: int, load_deep_ep: Callable[[], ModuleType]
) -> None:
    """Bind DeepEP's forward epoch, transport settings, and lazy extension loader."""
    global _deepep_capacity_generation, _deepep_qps, _load_deep_ep
    if _load_deep_ep is not load_deep_ep:
        _deepep_topk_idx_dtype_cached.cache_clear()
    _deepep_capacity_generation = capacity_generation
    _deepep_qps = num_qps
    _load_deep_ep = load_deep_ep


def sonic_moe_enabled() -> bool:
    """Opt-out switch for Gemma 4 SonicMoE exact-adjoint routing (on by default)."""
    return env_flag("HALO_GEMMA4_SONIC_MOE", True)


def sonic_quack_enabled() -> bool:
    """Opt-out switch for QuACK SM90 persistent grouped GEMM inside Gemma 4 SonicMoE (on by default)."""
    return env_flag("HALO_GEMMA4_SONIC_QUACK", True)


def _quack_config_override() -> str:
    """Optional SM90 QuACK config override via ``HALO_GEMMA4_QUACK_CONFIG`` (``auto``, ``grouped_mm``, or tile name)."""
    return env_str("HALO_GEMMA4_QUACK_CONFIG", "auto").strip()


def _should_split_dense_mlp(n_tok: int, dispatcher: Any, ep_size: int | None = None) -> bool:
    """Gate legacy token-halved Split-Sandwich vs zero-extra-launch Phase-Split Parallel FFN.

    Phase-Split forward runs ``[gate_proj + up_proj] || dispatch_fwd`` and ``[geglu + down_proj] || combine_fwd``
    at full ``M = T``, while backward runs ``dense_mlp_bwd || combine_bwd`` and ``(dW2 + dW1) || dispatch_bwd`` —
    hiding all 4/4 DeepEP collectives across both EP2 and EP8 at every sequence length with zero extra GEMM launches
    and zero halved cuBLAS M. Set ``HALO_GEMMA4_SPLIT_SANDWICH=1`` to force legacy token-halved splitting.
    """
    del dispatcher, ep_size
    raw = env_str("HALO_GEMMA4_SPLIT_SANDWICH")
    if raw is not None and raw.strip() != "":
        return parse_flag(raw) is not False and n_tok >= 2
    return False


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


class _MoEScratchArena:
    """Per-device reusable scratch arena for purely synchronous default-stream transient buffers.

    On CUDA, packs all transient MoE scratch slots into ONE monolithic 256-byte-aligned ``uint8`` slab grown
    geometrically in coarse 2048-row buckets (+12.5% headroom), preventing ``CUDACachingAllocator`` segment
    splitting across variable per-layer ``n_sorted`` MoE shapes without enabling ``expandable_segments`` (which
    breaks DeepEP NVLink IPC). Never used for tensors saved across layers or passed to async ``comm_stream``.
    """

    _ALIGN_BYTES = 256
    _CUDA_COARSE_BUCKET_ROWS = 2048

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._slots: dict[str, torch.Tensor] = {}
        self._monolith: torch.Tensor | None = None
        self._slot_specs: dict[str, tuple[int, int, int, torch.dtype]] = {}  # slot -> (offset, cap_rows, cols, dtype)
        self._cursor_bytes: int = 0

    @staticmethod
    def bucket_rows(rows: int) -> int:
        if rows <= 0:
            return 0
        return _cdiv(rows, _SCRATCH_BUCKET_ROWS) * _SCRATCH_BUCKET_ROWS

    def _cuda_cap_rows(self, rows: int) -> int:
        if rows <= _SCRATCH_BUCKET_ROWS * 2:
            return self.bucket_rows(rows)
        # Coarse 2048-row buckets with +12.5% slack so peak-layer allocation on Step 1 covers Steps 2..N with 0 churn.
        padded = rows + (rows >> 3)
        return _cdiv(padded, self._CUDA_COARSE_BUCKET_ROWS) * self._CUDA_COARSE_BUCKET_ROWS

    @classmethod
    def _align_up(cls, nbytes: int) -> int:
        return _cdiv(nbytes, cls._ALIGN_BYTES) * cls._ALIGN_BYTES

    def _rebuild_monolith(self) -> None:
        total_bytes = 0
        new_specs: dict[str, tuple[int, int, int, torch.dtype]] = {}
        for slot_name, (_old_off, cap_rows, cols, dtype) in self._slot_specs.items():
            elem_size = dtype.itemsize
            need = self._align_up(cap_rows * cols * elem_size)
            new_specs[slot_name] = (total_bytes, cap_rows, cols, dtype)
            total_bytes += need
        # Geometric 1.25x slack (64 MiB granularity above 32 MiB) guarantees at most O(log N) slab allocations total.
        alloc_bytes = max(self._ALIGN_BYTES, total_bytes + (total_bytes >> 2))
        if alloc_bytes >= 32 * (1024**2):
            gran = 64 * (1024**2)
            alloc_bytes = _cdiv(alloc_bytes, gran) * gran
        slab = torch.empty((alloc_bytes,), device=self.device, dtype=torch.uint8)
        self._monolith = slab
        self._slot_specs = new_specs
        self._cursor_bytes = total_bytes
        self._slots.clear()
        for slot_name, (off, cap_rows, cols, dtype) in new_specs.items():
            elem_size = dtype.itemsize
            nbytes = cap_rows * cols * elem_size
            self._slots[slot_name] = slab[off : off + nbytes].view(dtype).view(cap_rows, cols)

    def get(self, slot: str, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        if rows <= 0:
            return torch.empty((0, cols), device=self.device, dtype=dtype)
        is_cuda = self.device.type == "cuda"
        if is_cuda and torch.cuda.is_current_stream_capturing():
            return torch.empty((rows, cols), device=self.device, dtype=dtype)
        if is_cuda:
            buf = self._slots.get(slot)
            if buf is not None and buf.dtype == dtype and buf.shape[1] == cols and buf.shape[0] >= rows:
                return buf[:rows]
            cap_rows = self._cuda_cap_rows(rows)
            elem_size = dtype.itemsize
            need = self._align_up(cap_rows * cols * elem_size)
            if (
                slot not in self._slot_specs
                and self._monolith is not None
                and self._cursor_bytes + need <= self._monolith.numel()
            ):
                off = self._cursor_bytes
                self._cursor_bytes += need
                self._slot_specs[slot] = (off, cap_rows, cols, dtype)
                nbytes = cap_rows * cols * elem_size
                view = self._monolith[off : off + nbytes].view(dtype).view(cap_rows, cols)
                self._slots[slot] = view
                return view[:rows]
            self._slot_specs[slot] = (0, cap_rows, cols, dtype)
            self._rebuild_monolith()
            return self._slots[slot][:rows]

        cap_rows = self.bucket_rows(rows)
        buf = self._slots.get(slot)
        if (
            buf is not None
            and buf.dtype == dtype
            and buf.shape[1] == cols
            and buf.shape[0] >= cap_rows
            and buf.shape[0] <= max(_SCRATCH_MIN_SHRINK_ROWS, cap_rows * _SCRATCH_MAX_SLACK_MULT)
        ):
            return buf[:rows]
        buf = torch.empty((cap_rows, cols), device=self.device, dtype=dtype)
        self._slots[slot] = buf
        return buf[:rows]

    def clear(self) -> None:
        self._slots.clear()
        self._slot_specs.clear()
        self._monolith = None
        self._cursor_bytes = 0


def _scratch_tensor(
    device: torch.device,
    slot: str | None,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Acquire a 256-row bucketed CUDA scratch view for ``slot`` (or fresh ``torch.empty`` on CPU/unslotted)."""
    if slot is None or device.type != "cuda" or rows <= 0:
        return torch.empty((rows, cols), device=device, dtype=dtype)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    arena = _moe_scratch_arenas.get(idx)
    if arena is None:
        arena = _MoEScratchArena(device)
        _moe_scratch_arenas[idx] = arena
    return arena.get(slot, rows, cols, dtype)


def clear_moe_scratch_arenas() -> None:
    """Release all cached scratch slabs across devices."""
    for arena in _moe_scratch_arenas.values():
        arena.clear()
    _moe_scratch_arenas.clear()


_GELU_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Return True iff ``act_fn`` matches ``F.gelu(..., approximate='tanh')`` bit for bit on the probe vector."""
    if _fused_glu_is_gelu_tanh is not None:
        return bool(_fused_glu_is_gelu_tanh(act_fn))
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_GELU_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = F.gelu(probe, approximate="tanh")
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        return False


def _sort_routing(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable expert-sorted routing matching ``halo.kernels.moe_route_sort.sort_routing_by_expert``."""
    if _halo_sort_routing is not None:
        return _halo_sort_routing(experts, weights, num_local_experts, counts)
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    n_rows, top_k = experts.shape
    device = experts.device
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=device, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        if not bool(valid.all().item()):
            raise RuntimeError("An expert id outside the local experts at ep_size 1")
    else:
        num_valid = sum(counts)
        if int(valid.sum().item()) != num_valid:
            raise RuntimeError("DeepEP receive counts disagree with the received expert ids")
        valid_idx = torch.nonzero(valid, as_tuple=True)[0]
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    sorted_weights = flat_weights[order]
    bc = (
        torch.bincount(sorted_expert_ids.long(), minlength=num_local_experts)
        if sorted_expert_ids.numel()
        else torch.zeros(num_local_experts, device=device, dtype=torch.long)
    )
    offs = torch.cumsum(bc, 0, dtype=torch.int32)
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((n_rows, top_k), n_sorted, dtype=torch.long, device=device)
    if n_sorted > 0:
        tok_order = torch.argsort(sorted_token_idx, stable=True)
        rp = sorted_token_idx.index_select(0, tok_order)
        tok_counts = torch.bincount(sorted_token_idx, minlength=n_rows)
        starts = torch.cumsum(tok_counts, 0) - tok_counts
        slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
        inv_map[rp, slot] = tok_order
    return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map


# ---------------------------------------------------------------------------
# Fused Triton kernels: GeGLU-tanh fwd, SonicMoE adjoint bwd, gather-reduce,
# and stable slot-order router-weight gradient scatter.
# ---------------------------------------------------------------------------

_SORT_BLOCK_SLOTS = 1024
_SORT_LANE_BITS = (_SORT_BLOCK_SLOTS - 1).bit_length()
_SORT_SCAN_TILE = 2048
_SORT_MAX_LOCAL_EXPERTS = 1024
_SORT_RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
_SORT_NONLOCAL_EXPERT_MSG = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)

if triton is not None:

    @triton.jit
    def _fast_tanh(x):
        """Exact libdevice tanh matching baseline ``halo.kernels.fused_glu``."""
        return _libdevice_tanh(x)

    @triton.jit
    def _gemma4_route_block_slots(
        experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr
    ):
        lane = tl.arange(0, ROWS * K_PAD)
        row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
        k = lane % K_PAD
        exists = (row < n_rows) & (k < TOP_K)
        slot = row * TOP_K + k
        valid = exists
        if valid_rows_ptr is not None:
            valid = valid & (row < tl.load(valid_rows_ptr))
        expert = tl.load(experts_ptr + slot, mask=valid, other=-1, eviction_policy="evict_first").to(tl.int64)
        local = exists & (expert >= 0) & (expert < n_local)
        return lane, slot, exists, expert, local

    @triton.jit(do_not_specialize=["n_rows"])
    def _gemma4_route_hist_kernel(
        experts_ptr,
        hist_ptr,
        valid_rows_ptr,
        n_rows,
        n_local,
        TOP_K: tl.constexpr,
        K_PAD: tl.constexpr,
        ROWS: tl.constexpr,
        E_PAD: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Per-block expert histogram for Gemma 4 zero-copy routing sort."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        _, _, _, expert, local = _gemma4_route_block_slots(
            experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS
        )
        counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
        tl.store(
            hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD),
            counts,
            eviction_policy="evict_last",
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_blocks", "n_valid", "n_rows"])
    def _gemma4_route_scan_lpt_kernel(
        hist_ptr,
        cu_ptr,
        offs_ptr,
        lpt_ptr,
        shift_ptr,
        ok_ptr,
        valid_rows_ptr,
        expert_ends_ptr,
        n_blocks,
        n_local,
        n_valid,
        n_rows,
        E_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        COMPUTE_LPT: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused prefix scan emitting 16-byte-aligned ``cu_seqlens [E+1]`` and ``offs [E]``, per-block scatter shifts,
        count-integrity flag, AND exact stable descending LPT ``lpt_perm [E]`` in registers (eliminates ``F.pad``,
        ``sub``, ``argsort``, and ``.to``)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        e = tl.arange(0, E_PAD)
        totals = tl.zeros((E_PAD,), dtype=tl.int32)
        for b0 in range(0, n_blocks, CHUNK):
            b = b0 + tl.arange(0, CHUNK)
            h = tl.load(
                hist_ptr + b[:, None] * E_PAD + e[None, :],
                mask=(b < n_blocks)[:, None],
                other=0,
                eviction_policy="evict_last",
            )
            totals += tl.sum(h, axis=0)
        end = tl.cumsum(totals, axis=0)
        tl.store(cu_ptr, tl.zeros((), dtype=tl.int32))
        tl.store(cu_ptr + 1 + e, end, mask=e < n_local)
        tl.store(offs_ptr + e, end, mask=e < n_local)
        if COMPUTE_LPT:
            if E_PAD > 1:
                # Stable descending sort by totals[e] (ties broken by ascending expert index e); padding sorts last.
                max_cnt = tl.full((), 4294967295, dtype=tl.int64)
                pad_cnt = tl.full((), 8589934592, dtype=tl.int64)
                valid_e = e < n_local
                inv_cnt = tl.where(valid_e, max_cnt - totals.to(tl.int64), pad_cnt)
                lpt_key = (inv_cnt << 16) | e.to(tl.int64)
                sorted_lpt = tl.sort(lpt_key)
                perm = (sorted_lpt & 65535).to(tl.int32)
                tl.store(lpt_ptr + e, perm, mask=valid_e)
            else:
                tl.store(lpt_ptr, tl.zeros((), dtype=tl.int32))
        running = end - totals
        for b0 in range(0, n_blocks, CHUNK):
            b = b0 + tl.arange(0, CHUNK)
            tile = b[:, None] * E_PAD + e[None, :]
            in_range = (b < n_blocks)[:, None]
            h = tl.load(hist_ptr + tile, mask=in_range, other=0, eviction_policy="evict_last")
            block_start = running[None, :] + tl.cumsum(h, axis=0) - h
            first_in_block = tl.cumsum(h, axis=1) - h
            tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
            running += tl.sum(h, axis=0)
        total = tl.sum(totals, axis=0)
        if expert_ends_ptr is not None:
            expected = tl.load(expert_ends_ptr + e, mask=e < n_local, other=0)
            valid_rows = tl.load(valid_rows_ptr)
            ok = (valid_rows >= 0) & (valid_rows <= n_rows) & (total <= n_valid)
            ok = ok & (tl.sum(((e < n_local) & (end != expected)).to(tl.int32), axis=0) == 0)
        else:
            ok = total == n_valid
        tl.store(ok_ptr, ok.to(tl.int32))
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows", "n_valid"])
    def _gemma4_route_place_kernel(
        experts_ptr,
        weights_ptr,
        shift_ptr,
        sorted_tok_i32_ptr,
        sorted_tok_i64_ptr,
        sorted_weight_ptr,
        sorted_expert_ptr,
        inv_map_ptr,
        valid_rows_ptr,
        n_rows,
        n_local,
        n_valid,
        TOP_K: tl.constexpr,
        K_PAD: tl.constexpr,
        ROWS: tl.constexpr,
        E_PAD: tl.constexpr,
        LANE_BITS: tl.constexpr,
        WRITE_TOK_I64: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Stable counting-sort scatter emitting ``int32`` ``sorted_token_idx``, ``sorted_expert_ids``, and ``inv_map``
        directly (no ``dest`` buffer, no ``.to(int32)`` cast, optional ``int64`` token index only when needed)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        lane, slot, exists, expert, local = _gemma4_route_block_slots(
            experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS
        )
        pid = tl.program_id(0).to(tl.int64)
        key = tl.where(local, expert, n_local).to(tl.int64)
        packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
        s_key = packed >> LANE_BITS
        s_lane = packed - (s_key << LANE_BITS)
        s_local = s_key < n_local
        shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
        s_dest = tl.where(s_local, shift + lane, n_valid)
        s_row = pid * ROWS + s_lane // K_PAD
        s_slot = s_row * TOP_K + s_lane % K_PAD
        tl.store(sorted_tok_i32_ptr + s_dest, s_row.to(tl.int32), mask=s_local)
        if WRITE_TOK_I64:
            tl.store(sorted_tok_i64_ptr + s_dest, s_row, mask=s_local)
        tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
        tl.store(sorted_expert_ptr + s_dest, s_key.to(tl.int32), mask=s_local)
        dest = (tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)).to(tl.int32)
        dest_2d = tl.reshape(dest, ROWS, K_PAD)
        row_dest = tl.sort(dest_2d, dim=1) if K_PAD > 1 else dest_2d
        tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows"])
    def _geglu_tanh_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        valid_rows_ptr,
        n_rows,
        M,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        M_ALIGNED: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Fused ``gelu_tanh(gate) * up`` over packed ``[N_sorted, 2*M]`` with int64 row offsets and SFU fast-tanh."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        rows = pid_r * ROWS + tl.arange(0, ROWS).to(tl.int64)
        if valid_rows_ptr is not None:
            n_rows = tl.load(valid_rows_ptr)
        row_mask = rows < n_rows
        cols_raw = pid_c * BLOCK_M + tl.arange(0, BLOCK_M)
        if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
        else:
            cols = cols_raw
        col_mask = cols < M
        mask = row_mask[:, None] & col_mask[None, :]
        stride_in = tl.zeros((), dtype=tl.int64) + 2 * M
        stride_out = tl.zeros((), dtype=tl.int64) + M
        base_in = rows[:, None] * stride_in + cols[None, :]
        gate = tl.load(gate_up_ptr + base_in, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(gate_up_ptr + base_in + M, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
        act = 0.5 * gate * (1.0 + t)
        out = act * up
        tl.store(
            out_ptr + rows[:, None] * stride_out + cols[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
            eviction_policy="evict_first",
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["compute_ds", "compute_aprime"])
    def _geglu_tanh_bwd_ds_aprime_kernel(
        gate_up_ptr,
        da_tilde_ptr,
        weights_ptr,
        dh_ptr,
        ds_ptr,
        a_prime_ptr,
        valid_rows_ptr,
        M,
        compute_ds,
        compute_aprime,
        BLOCK_M: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        M_ALIGNED: tl.constexpr,
        INTERLEAVED_PREACT: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """SonicMoE exact-adjoint activation backward: in one pass over ``gate_up`` (either concatenated
        ``[gate, up]`` or interleaved ``[g0, u0, g1, u1, ...]`` from QuACK ``gemm_gated`` via register ``tl.split``)
        and unscaled ``dA_tilde``, recomputes ``A = gelu_tanh(gate) * up`` in registers to produce:
          - ``ds[row] = <dA_tilde[row], A_q[row]>`` (fp32 router-weight gradient),
          - ``A_prime[row] = s[row] * A_q[row]`` (for ``fc2_dW``),
          - ``dH[row] = dGeGLU(s[row] * dA_tilde[row], gate[row], up[row])`` in concatenated ``[dgate, dup]`` layout.
        """
        row = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if valid_rows_ptr is not None:  # noqa: SIM102 - Triton specializes away the absent pointer.
            if row >= tl.load(valid_rows_ptr):
                if USE_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
        s = tl.load(weights_ptr + row, eviction_policy="evict_last").to(tl.float32)
        stride_2m = tl.zeros((), dtype=tl.int64) + 2 * M
        stride_m = tl.zeros((), dtype=tl.int64) + M
        row_2m = row * stride_2m
        row_m = row * stride_m
        out_dtype = gate_up_ptr.dtype.element_ty

        if SINGLE_PASS:
            cols_raw = tl.arange(0, BLOCK_M)
            if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
            else:
                cols = cols_raw
            mask = cols < M
            if INTERLEAVED_PREACT:
                cols_2m_raw = tl.arange(0, 2 * BLOCK_M)
                if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                    cols_2m = tl.max_contiguous(tl.multiple_of(cols_2m_raw, 8), 2 * BLOCK_M)
                else:
                    cols_2m = cols_2m_raw
                pair = tl.load(
                    gate_up_ptr + row_2m + cols_2m,
                    mask=cols_2m < 2 * M,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                gate_raw, up_raw = tl.split(tl.reshape(pair, (BLOCK_M, 2)))
                gate = gate_raw.to(tl.float32)
                up = up_raw.to(tl.float32)
            else:
                gate = tl.load(gate_up_ptr + row_2m + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                up = tl.load(gate_up_ptr + row_2m + M + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            da_tilde = tl.load(da_tilde_ptr + row_m + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

            t = _fast_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
            act = 0.5 * gate * (1.0 + t)
            a_q = (act * up).to(out_dtype).to(tl.float32)

            if compute_ds:
                ds_val = tl.sum(tl.where(mask, da_tilde * a_q, 0.0), axis=0)
                tl.store(ds_ptr + row, ds_val)
            if compute_aprime:
                tl.store(a_prime_ptr + row_m + cols, (s * a_q).to(out_dtype), mask=mask, eviction_policy="evict_first")

            da = s * da_tilde
            inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
            act_grad = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * inner_grad
            dgate = da * up * act_grad
            dup = da * act
            tl.store(dh_ptr + row_2m + cols, dgate.to(out_dtype), mask=mask, eviction_policy="evict_first")
            tl.store(dh_ptr + row_2m + M + cols, dup.to(out_dtype), mask=mask, eviction_policy="evict_first")
        else:
            ds_acc = tl.zeros((), dtype=tl.float32)
            for start in range(0, M, BLOCK_M):
                cols_raw = start + tl.arange(0, BLOCK_M)
                if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                    cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
                else:
                    cols = cols_raw
                mask = cols < M
                if INTERLEAVED_PREACT:
                    cols_2m_raw = 2 * start + tl.arange(0, 2 * BLOCK_M)
                    if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                        cols_2m = tl.max_contiguous(tl.multiple_of(cols_2m_raw, 8), 2 * BLOCK_M)
                    else:
                        cols_2m = cols_2m_raw
                    pair = tl.load(
                        gate_up_ptr + row_2m + cols_2m,
                        mask=cols_2m < 2 * M,
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    gate_raw, up_raw = tl.split(tl.reshape(pair, (BLOCK_M, 2)))
                    gate = gate_raw.to(tl.float32)
                    up = up_raw.to(tl.float32)
                else:
                    gate = tl.load(
                        gate_up_ptr + row_2m + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    up = tl.load(
                        gate_up_ptr + row_2m + M + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                da_tilde = tl.load(
                    da_tilde_ptr + row_m + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

                t = _fast_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
                act = 0.5 * gate * (1.0 + t)
                a_q = (act * up).to(out_dtype).to(tl.float32)

                if compute_ds:
                    ds_acc = ds_acc + tl.sum(tl.where(mask, da_tilde * a_q, 0.0), axis=0)
                if compute_aprime:
                    tl.store(
                        a_prime_ptr + row_m + cols, (s * a_q).to(out_dtype), mask=mask, eviction_policy="evict_first"
                    )

                da = s * da_tilde
                inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
                act_grad = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * inner_grad
                dgate = da * up * act_grad
                dup = da * act
                tl.store(dh_ptr + row_2m + cols, dgate.to(out_dtype), mask=mask, eviction_policy="evict_first")
                tl.store(dh_ptr + row_2m + M + cols, dup.to(out_dtype), mask=mask, eviction_policy="evict_first")
            if compute_ds:
                tl.store(ds_ptr + row, ds_acc)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_src"])
    def _sonic_gather_reduce_kernel(
        src_ptr,
        weight_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGNED: tl.constexpr,
        H_DIVISIBLE: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Atomic-free 128-bit gather-reduce with uniform CTA-level skipping of padded sentinel slots."""
        row = tl.program_id(0).to(tl.int64)
        cols_raw = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if H_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_H)
        else:
            cols = cols_raw
        col_mask = cols < hidden
        hidden64 = tl.zeros((), dtype=tl.int64) + hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            if src_row < n_src:
                if H_DIVISIBLE:  # noqa: SIM108 - Triton constexpr branch pruning
                    vals = tl.load(src_ptr + src_row * hidden64 + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    vals = tl.load(
                        src_ptr + src_row * hidden64 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(weight_ptr + src_row, eviction_policy="evict_last").to(tl.float32)
                    vals = vals * w
                acc = acc + vals
        out_vals = acc.to(out_ptr.dtype.element_ty)
        if H_DIVISIBLE:  # noqa: SIM108 - Triton constexpr branch pruning
            tl.store(out_ptr + row * hidden64 + cols, out_vals, eviction_policy="evict_first")
        else:
            tl.store(out_ptr + row * hidden64 + cols, out_vals, mask=col_mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_rows", "n_sorted"])
    def _scatter_weights_bwd_kernel(
        ds_ptr,
        recv_topk_idx_ptr,
        inv_map_ptr,
        sorted_expert_ptr,
        out_ptr,
        valid_rows_ptr,
        n_rows,
        n_local,
        n_sorted,
        TOP_K: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Map expert-sorted router-weight grads ``ds [N_sorted]`` back to token-slot layout ``[N_recv, TOP_K]``
        without saving a separate ``dest`` tensor. Exact for both distinct and duplicate expert ids per token."""
        rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row_mask = rows < n_rows
        read_mask = row_mask
        if valid_rows_ptr is not None:
            read_mask = read_mask & (rows < tl.load(valid_rows_ptr))
        n_sorted64 = tl.zeros((), dtype=tl.int64) + n_sorted
        for k in tl.static_range(TOP_K):
            e = tl.load(recv_topk_idx_ptr + rows * TOP_K + k, mask=read_mask, other=-1).to(tl.int64)
            valid_e = row_mask & (e >= 0) & (e < n_local)
            occ = tl.zeros((BLOCK_ROWS,), dtype=tl.int32)
            for kp in tl.static_range(TOP_K):
                if kp < k:
                    ep = tl.load(recv_topk_idx_ptr + rows * TOP_K + kp, mask=read_mask, other=-2).to(tl.int64)
                    occ = occ + tl.where(valid_e & (ep == e), 1, 0)
            matched_val = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)
            seen = tl.zeros((BLOCK_ROWS,), dtype=tl.int32)
            for m in tl.static_range(TOP_K):
                j_raw = tl.load(inv_map_ptr + rows * TOP_K + m, mask=valid_e, other=0).to(tl.int64)
                j = tl.where(valid_e, j_raw, n_sorted64)
                j_valid = valid_e & (j < n_sorted)
                se = tl.load(sorted_expert_ptr + j, mask=j_valid, other=-3).to(tl.int64)
                is_match = j_valid & (se == e)
                take = is_match & (seen == occ)
                w_grad = tl.load(ds_ptr + j, mask=take, other=0.0).to(tl.float32)
                matched_val = matched_val + tl.where(take, w_grad, 0.0)
                seen = seen + tl.where(is_match, 1, 0)
            tl.store(out_ptr + rows * TOP_K + k, matched_val, mask=row_mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_elems"])
    def _geglu_tanh_split_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elems,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """1D 128-bit vectorized ``gelu_tanh(gate) * up`` for dense MLP split ``gate`` / ``up`` inputs."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elems
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
        out = 0.5 * gate * (1.0 + t) * up
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["n_elems"])
    def _geglu_tanh_split_bwd_kernel(
        gate_ptr,
        up_ptr,
        d_act_ptr,
        d_gate_ptr,
        d_up_ptr,
        act_out_ptr,
        n_elems,
        WRITE_ACT: tl.constexpr,
        WRITE_DG: tl.constexpr,
        WRITE_DU: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """1D 128-bit vectorized fused dense GeGLU backward + optional ``act`` recompute in one pass."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elems
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
        act = 0.5 * gate * (1.0 + t)
        if WRITE_ACT:
            tl.store(
                act_out_ptr + offs,
                (act * up).to(act_out_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )
        if WRITE_DG or WRITE_DU:
            da = tl.load(d_act_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if WRITE_DG:
                inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
                act_grad = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * inner_grad
                tl.store(
                    d_gate_ptr + offs,
                    (da * up * act_grad).to(d_gate_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )
            if WRITE_DU:
                tl.store(
                    d_up_ptr + offs,
                    (da * act).to(d_up_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _sort_routing_gemma4(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
    *,
    receive_prefixes: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_cu: bool,
    need_lpt: bool,
    need_tok_i32: bool,
    need_tok_i64: bool,
    use_scratch: bool = True,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Gemma 4 unified routing sort emitting ``(sorted_tok_i64, sorted_tok_i32, sorted_weights, sorted_expert_ids,
    offs, cu_seqlens, lpt_perm, inv_map)``.

    On CUDA with ``num_local_experts <= 1024``, runs 3 fused Triton kernels emitting ``cu_seqlens`` (zero-copy view
    for ``offs``), in-register stable descending ``lpt_perm``, ``int32`` ``sorted_token_idx`` / ``inv_map`` /
    ``sorted_expert_ids`` (halving routing index bandwidth), and skips ``sorted_token_idx_i64`` whenever all GEMMs
    run through QuACK ``gather_A``. Falls back cleanly to ``_sort_routing`` off CUDA or for >1024 experts.
    """
    if (
        triton is not None
        and experts.is_cuda
        and 0 < num_local_experts <= _SORT_MAX_LOCAL_EXPERTS
        and experts.ndim == 2
        and experts.shape[0] > 0
        and experts.shape[1] > 0
    ):
        if counts is not None and len(counts) != num_local_experts:
            raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = _next_power_of_2(top_k)
        rows = max(1, _SORT_BLOCK_SLOTS // k_pad)
        e_pad = _next_power_of_2(num_local_experts)
        n_blocks = _cdiv(n_rows, rows)
        valid_rows, expert_ends = receive_prefixes if receive_prefixes is not None else (None, None)
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts_c = experts if experts.is_contiguous() else experts.contiguous()
        weights_c = weights if weights.is_contiguous() else weights.contiguous()

        hist = _scratch_tensor(device, "sort_hist" if use_scratch else None, n_blocks, e_pad, torch.int32)
        shift = _scratch_tensor(device, "sort_shift" if use_scratch else None, n_blocks, e_pad, torch.int32)
        cu_seqlens = torch.empty((num_local_experts + 1,), dtype=torch.int32, device=device)
        offs = torch.empty((num_local_experts,), dtype=torch.int32, device=device)
        compute_lpt = bool(need_lpt and n_valid > 0)
        lpt_perm = torch.empty((num_local_experts,), dtype=torch.int32, device=device) if compute_lpt else None
        ok = _scratch_tensor(device, "sort_ok" if use_scratch else None, 1, 1, torch.int32).reshape(1)

        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        pdl = pdl_launch_kwargs(triton_pdl_enabled(device))
        _gemma4_route_hist_kernel[(n_blocks,)](experts_c, hist, valid_rows, n_rows, num_local_experts, **block, **pdl)
        _gemma4_route_scan_lpt_kernel[(1,)](
            hist,
            cu_seqlens,
            offs,
            lpt_perm if lpt_perm is not None else cu_seqlens,
            shift,
            ok,
            valid_rows,
            expert_ends,
            n_blocks,
            num_local_experts,
            n_valid,
            n_rows,
            E_PAD=e_pad,
            CHUNK=max(1, _SORT_SCAN_TILE // e_pad),
            COMPUTE_LPT=compute_lpt,
            **pdl,
        )
        torch._assert_async(
            ok,
            _SORT_NONLOCAL_EXPERT_MSG
            if counts is None and receive_prefixes is None
            else _SORT_RECEIVE_COUNTS_DISAGREE,
        )

        if n_valid == 0:
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
            empty_i64 = torch.empty((0,), dtype=torch.long, device=device) if need_tok_i64 else None
            sorted_weights = torch.empty((0,), dtype=weights_c.dtype, device=device)
            sorted_expert_ids = torch.empty((0,), dtype=torch.int32, device=device)
            inv_map = torch.zeros((n_rows, top_k), dtype=torch.int32, device=device)
            return (
                empty_i64,
                empty_i32 if need_tok_i32 else None,
                sorted_weights,
                sorted_expert_ids,
                offs,
                cu_seqlens if need_cu else None,
                None,
                inv_map,
            )

        sorted_tok_i32 = torch.empty((n_valid,), dtype=torch.int32, device=device)
        sorted_tok_i64 = torch.empty((n_valid,), dtype=torch.long, device=device) if need_tok_i64 else None
        sorted_weights = torch.empty((n_valid,), dtype=weights_c.dtype, device=device)
        sorted_expert_ids = torch.empty((n_valid,), dtype=torch.int32, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.int32, device=device)
        _gemma4_route_place_kernel[(n_blocks,)](
            experts_c,
            weights_c,
            shift,
            sorted_tok_i32,
            sorted_tok_i64 if sorted_tok_i64 is not None else sorted_tok_i32,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            valid_rows,
            n_rows,
            num_local_experts,
            n_valid,
            LANE_BITS=_SORT_LANE_BITS,
            WRITE_TOK_I64=need_tok_i64,
            **block,
            **pdl,
        )
        return (
            sorted_tok_i64,
            sorted_tok_i32 if need_tok_i32 else None,
            sorted_weights,
            sorted_expert_ids,
            offs,
            cu_seqlens if need_cu else None,
            lpt_perm,
            inv_map,
        )

    if receive_prefixes is not None:
        raise RuntimeError("Device receive counts require the CUDA Gemma 4 route sort")
    sorted_tok_i64, sorted_weights, sorted_expert_ids, offs, inv_map = _sort_routing(
        experts, weights, num_local_experts, counts
    )
    if sorted_tok_i64.shape[0] == 0:
        return (
            sorted_tok_i64,
            None,
            sorted_weights,
            sorted_expert_ids,
            offs,
            None,
            None,
            inv_map,
        )
    cu_seqlens = _as_i32(F.pad(_as_i32(offs), (1, 0))) if need_cu else None
    lpt_perm = _build_lpt_permute(cu_seqlens) if (need_lpt and cu_seqlens is not None) else None
    sorted_tok_i32 = _as_i32(sorted_tok_i64) if need_tok_i32 else None
    return sorted_tok_i64, sorted_tok_i32, sorted_weights, sorted_expert_ids, offs, cu_seqlens, lpt_perm, inv_map


# ---------------------------------------------------------------------------
# Host wrappers + exact CPU/eager fallbacks for the fused Triton kernels
# ---------------------------------------------------------------------------


def _geglu_tanh_split_fwd(gate: torch.Tensor, up: torch.Tensor, *, scratch_slot: str | None = None) -> torch.Tensor:
    """Fused ``gelu_tanh(gate) * up`` over matching contiguous ``[N, I]`` tensors."""
    n_rows, cols = gate.shape
    if n_rows == 0:
        return torch.empty((0, cols), device=gate.device, dtype=gate.dtype)
    if gate.is_cuda and triton is not None:
        gate_c = gate if gate.is_contiguous() else gate.contiguous()
        up_c = up if up.is_contiguous() else up.contiguous()
        out = _scratch_tensor(gate.device, scratch_slot, n_rows, cols, gate.dtype)
        n_elems = n_rows * cols
        block_size = 1024
        _geglu_tanh_split_fwd_kernel[(_cdiv(n_elems, block_size),)](
            gate_c,
            up_c,
            out,
            n_elems,
            BLOCK_SIZE=block_size,
            num_warps=4,
            **pdl_launch_kwargs(triton_pdl_enabled(gate.device)),
        )
        return out
    acc_dtype = torch.promote_types(gate.dtype, torch.float32)
    return (F.gelu(gate.to(acc_dtype), approximate="tanh") * up.to(acc_dtype)).to(gate.dtype)


def _geglu_tanh_split_bwd_recompute(
    gate: torch.Tensor,
    up: torch.Tensor,
    d_act: torch.Tensor | None,
    *,
    need_act: bool,
    need_dgate: bool,
    need_dup: bool,
    act_slot: str | None = None,
    dgate_slot: str | None = None,
    dup_slot: str | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused dense GeGLU backward + optional ``act`` recompute returning ``(d_gate, d_up, act)``."""
    n_rows, cols = gate.shape
    dtype = gate.dtype
    device = gate.device
    if n_rows == 0:
        dg = torch.empty((0, cols), device=device, dtype=dtype) if need_dgate else None
        du = torch.empty((0, cols), device=device, dtype=dtype) if need_dup else None
        act = torch.empty((0, cols), device=device, dtype=dtype) if need_act else None
        return dg, du, act
    if not (need_act or need_dgate or need_dup):
        return None, None, None
    if gate.is_cuda and triton is not None:
        gate_c = gate if gate.is_contiguous() else gate.contiguous()
        up_c = up if up.is_contiguous() else up.contiguous()
        da_c = (d_act if d_act.is_contiguous() else d_act.contiguous()) if d_act is not None else gate_c
        dg = _scratch_tensor(device, dgate_slot, n_rows, cols, dtype) if need_dgate else None
        du = _scratch_tensor(device, dup_slot, n_rows, cols, dtype) if need_dup else None
        act = _scratch_tensor(device, act_slot, n_rows, cols, dtype) if need_act else None
        n_elems = n_rows * cols
        block_size = 1024
        _geglu_tanh_split_bwd_kernel[(_cdiv(n_elems, block_size),)](
            gate_c,
            up_c,
            da_c,
            dg if dg is not None else gate_c,
            du if du is not None else up_c,
            act if act is not None else gate_c,
            n_elems,
            WRITE_ACT=need_act,
            WRITE_DG=need_dgate,
            WRITE_DU=need_dup,
            BLOCK_SIZE=block_size,
            num_warps=4,
            **pdl_launch_kwargs(triton_pdl_enabled(device)),
        )
        return dg, du, act
    acc_dtype = torch.promote_types(dtype, torch.float32)
    g = gate.to(acc_dtype)
    u = up.to(acc_dtype)
    t = torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))
    act_f = 0.5 * g * (1.0 + t)
    act_out = (act_f * u).to(dtype) if need_act else None
    dg_out = None
    du_out = None
    if d_act is not None and (need_dgate or need_dup):
        da = d_act.to(acc_dtype)
        if need_dgate:
            inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * g * g)
            act_grad = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
            dg_out = (da * u * act_grad).to(dtype)
        if need_dup:
            du_out = (da * act_f).to(dtype)
    return dg_out, du_out, act_out


def _geglu_tanh_fwd(
    gate_up: torch.Tensor, *, scratch_slot: str | None = None, valid_rows: torch.Tensor | None = None
) -> torch.Tensor:
    """``gelu_tanh(gate) * up`` over packed ``[N, 2*M]``."""
    n_rows, two_m = gate_up.shape
    m = two_m // 2
    if n_rows == 0:
        return torch.empty((0, m), device=gate_up.device, dtype=gate_up.dtype)
    if gate_up.is_cuda and triton is not None:
        gate_up_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        out = _scratch_tensor(gate_up.device, scratch_slot, n_rows, m, gate_up.dtype)
        block_m, rows = (1024, 4) if m <= 1024 else (512, 8)
        m_aligned = m % 8 == 0
        grid = (_cdiv(n_rows, rows), _cdiv(m, block_m))
        _geglu_tanh_fwd_kernel[grid](
            gate_up_c,
            out,
            valid_rows,
            n_rows,
            m,
            BLOCK_M=block_m,
            ROWS=rows,
            M_ALIGNED=m_aligned,
            num_warps=8,
            **pdl_launch_kwargs(triton_pdl_enabled(gate_up.device)),
        )
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    acc_dtype = torch.promote_types(gate.dtype, torch.float32)
    g = gate.to(acc_dtype)
    u = up.to(acc_dtype)
    return (F.gelu(g, approximate="tanh") * u).to(gate_up.dtype)


def _geglu_tanh_bwd_ds_aprime(
    gate_up: torch.Tensor,
    da_tilde: torch.Tensor,
    sorted_weights: torch.Tensor,
    *,
    compute_ds: bool,
    compute_aprime: bool,
    dh_slot: str | None = None,
    aprime_slot: str | None = None,
    preact_interleaved: bool = False,
    valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """SonicMoE exact-adjoint activation backward returning ``(dH, ds, A_prime)``."""
    n_rows, two_m = gate_up.shape
    m = two_m // 2
    dtype = gate_up.dtype
    device = gate_up.device
    if n_rows == 0:
        dh = torch.empty((0, two_m), device=device, dtype=dtype)
        ds = torch.empty((0,), device=device, dtype=torch.float32) if compute_ds else None
        a_prime = torch.empty((0, m), device=device, dtype=dtype) if compute_aprime else None
        return dh, ds, a_prime

    if gate_up.is_cuda and triton is not None:
        gate_up_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        da_tilde_c = da_tilde if da_tilde.is_contiguous() else da_tilde.contiguous()
        weights_c = (
            sorted_weights
            if (sorted_weights.dtype == torch.float32 and sorted_weights.is_contiguous())
            else sorted_weights.to(torch.float32).contiguous()
        )
        dh = _scratch_tensor(device, dh_slot, n_rows, two_m, dtype)
        ds = _scratch_tensor(device, "ds_f32", n_rows, 1, torch.float32).squeeze(-1) if compute_ds else None
        a_prime = _scratch_tensor(device, aprime_slot, n_rows, m, dtype) if compute_aprime else None
        single_pass = m <= 1024
        block_m = _next_power_of_2(m) if single_pass else (512 if preact_interleaved else 1024)
        m_aligned = m % 8 == 0
        _geglu_tanh_bwd_ds_aprime_kernel[(n_rows,)](
            gate_up_c,
            da_tilde_c,
            weights_c,
            dh,
            ds if ds is not None else weights_c,
            a_prime if a_prime is not None else da_tilde_c,
            valid_rows,
            m,
            int(compute_ds),
            int(compute_aprime),
            BLOCK_M=block_m,
            SINGLE_PASS=single_pass,
            M_ALIGNED=m_aligned,
            INTERLEAVED_PREACT=preact_interleaved,
            num_warps=4,
            **pdl_launch_kwargs(triton_pdl_enabled(device)),
        )
        return dh, ds, a_prime

    # Pure-PyTorch fallback (keeps fp64 precision for torch.autograd.gradcheck).
    acc_dtype = torch.promote_types(dtype, torch.float32)
    if preact_interleaved:
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    else:
        gate, up = gate_up.chunk(2, dim=-1)
    g = gate.to(acc_dtype)
    u = up.to(acc_dtype)
    dat = da_tilde.to(acc_dtype)
    s = sorted_weights.to(acc_dtype).unsqueeze(-1)
    t = torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))
    act = 0.5 * g * (1.0 + t)
    a_q = (act * u).to(dtype).to(acc_dtype)
    ds = (dat * a_q).sum(dim=-1) if compute_ds else None
    a_prime = (s * a_q).to(dtype) if compute_aprime else None
    da = s * dat
    inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * g * g)
    act_grad = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
    dgate = (da * u * act_grad).to(dtype)
    dup = (da * act).to(dtype)
    dh = torch.cat((dgate, dup), dim=-1)
    return dh, ds, a_prime


def _sonic_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Atomic-free ``out[r] = sum_{k} w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    if n_out == 0:
        return torch.empty((0, hidden), device=src.device, dtype=src.dtype)
    if src.shape[0] == 0:
        return torch.zeros((n_out, hidden), device=src.device, dtype=src.dtype)
    if src.is_cuda and triton is not None:
        src_c = src if src.is_contiguous() else src.contiguous()
        inv_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
        out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
        # 1024 bf16 elems / 128 threads (4 warps) = 8 bf16/thread (128-bit vector loads/stores) and 3.7x fewer
        # redundant inv_map/weight loads per row on Gemma 4 H=2816 (3 CTAs/row vs 11).
        block_h = 1024 if hidden >= 1024 else (512 if hidden >= 512 else 256)
        h_aligned = hidden % 8 == 0
        h_divisible = hidden % block_h == 0
        grid = (n_out, _cdiv(hidden, block_h))
        w_arg = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else src_c
        _sonic_gather_reduce_kernel[grid](
            src_c,
            w_arg,
            inv_c,
            out,
            src_c.shape[0],
            hidden,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            BLOCK_H=block_h,
            H_ALIGNED=h_aligned,
            H_DIVISIBLE=h_divisible,
            num_warps=4,
            **pdl_launch_kwargs(triton_pdl_enabled(src.device)),
        )
        return out
    acc_dtype = torch.promote_types(src.dtype, torch.float32)
    s_acc = src.to(acc_dtype)
    if weight is not None:
        s_acc = s_acc * weight.to(acc_dtype).unsqueeze(-1)
    pad = s_acc.new_zeros(1, hidden)
    return torch.cat((s_acc, pad), dim=0)[inv_map.long()].sum(dim=1).to(src.dtype)


def _scatter_weights_bwd(
    ds: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    inv_map: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_local_experts: int,
    *,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scatter ``ds [N_sorted]`` back into token-slot shape ``[N_recv, top_k]`` (fp32/fp64)."""
    n_rows, top_k = recv_topk_idx.shape
    n_sorted = ds.shape[0]
    if n_rows == 0 or n_sorted == 0:
        return torch.zeros((n_rows, top_k), device=ds.device, dtype=ds.dtype)
    if ds.is_cuda and triton is not None:
        out = torch.empty((n_rows, top_k), device=ds.device, dtype=torch.float32)
        block_rows = 128
        ds_c = ds if (ds.dtype == torch.float32 and ds.is_contiguous()) else ds.to(torch.float32).contiguous()
        idx_c = recv_topk_idx if recv_topk_idx.is_contiguous() else recv_topk_idx.contiguous()
        inv_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
        se_c = sorted_expert_ids if sorted_expert_ids.is_contiguous() else sorted_expert_ids.contiguous()
        _scatter_weights_bwd_kernel[(_cdiv(n_rows, block_rows),)](
            ds_c,
            idx_c,
            inv_c,
            se_c,
            out,
            valid_rows,
            n_rows,
            num_local_experts,
            n_sorted,
            TOP_K=top_k,
            BLOCK_ROWS=block_rows,
            num_warps=4,
            **pdl_launch_kwargs(triton_pdl_enabled(ds.device)),
        )
        return out

    # Exact CPU / fp64 fallback mirroring the Triton kernel (including duplicate-expert tie-breaking).
    out = torch.zeros((n_rows, top_k), device=ds.device, dtype=ds.dtype)
    valid = (recv_topk_idx >= 0) & (recv_topk_idx < num_local_experts)
    inv_l = inv_map.long()
    inv_valid = inv_l < n_sorted
    safe_inv = inv_l.clamp(max=n_sorted - 1)
    inv_experts = torch.where(inv_valid, sorted_expert_ids.long()[safe_inv], torch.full_like(inv_l, -3))
    inv_ds = torch.where(inv_valid, ds[safe_inv], torch.zeros_like(safe_inv, dtype=ds.dtype))
    for k in range(top_k):
        e = recv_topk_idx[:, k]
        valid_e = valid[:, k]
        if k > 0:
            occ = (recv_topk_idx[:, :k] == e.unsqueeze(1)).sum(dim=1)
        else:
            occ = torch.zeros((n_rows,), device=ds.device, dtype=torch.long)
        is_match = inv_valid & (inv_experts == e.unsqueeze(1))
        seen_before = is_match.cumsum(dim=1) - is_match.long()
        take = is_match & valid_e.unsqueeze(1) & (seen_before == occ.unsqueeze(1))
        out[:, k] = torch.where(take, inv_ds, torch.zeros_like(inv_ds)).sum(dim=1)
    return out


# ---------------------------------------------------------------------------
# QuACK SM90 persistent grouped GEMM backend with mandatory 2-call distinct-buffer
# probe and automatic fallback to torch.nn.functional.grouped_mm.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _QuackTileConfig:
    """Explicit SM90 QuACK grouped-GEMM tile & cluster configuration (gather_A requires ``cluster_n == 1``)."""

    name: str
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    pingpong: bool
    is_dynamic_persistent: bool = False
    use_tma_gather: bool = False
    max_swizzle_size: int = 8


# Gather-A-legal SM90 presets tailored for Gemma 4 (H=2816=16*176=11*256, 2M=1408=8*176=11*128, M=704=4*176=11*64).
# Notice 176 divides 704 (4x), 1408 (8x), and 2816 (16x) with ZERO boundary tile waste! Including cluster=(1,1) avoids
# wasting 50% of cluster CTAs when expert M <= 128 on EP2/EP8 skewed distributions, and use_tma_gather=True tests
# hardware TMA gather on Hopper for varlen_m + A_idx (fc1 / dx2).
_SM90_QUACK_GATHER_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    # Exact-divisor tile_n=176 presets (0% N-tile waste on 704 / 1408 / 2816)
    _QuackTileConfig("128x176_pp_c11", 128, 176, 1, 1, True),
    _QuackTileConfig("128x176_pp_c21", 128, 176, 2, 1, True),
    _QuackTileConfig("256x176_coop_c11", 256, 176, 1, 1, False),
    _QuackTileConfig("256x176_coop_c21", 256, 176, 2, 1, False),
    _QuackTileConfig("128x176_pp_c11_tma", 128, 176, 1, 1, True, use_tma_gather=True),
    _QuackTileConfig("256x176_coop_c11_tma", 256, 176, 1, 1, False, use_tma_gather=True),
    # Standard power-of-2 / 64-step presets across cluster=(1,1) and (2,1)
    _QuackTileConfig("128x192_pp", 128, 192, 2, 1, True),
    _QuackTileConfig("128x192_pp_c11", 128, 192, 1, 1, True),
    _QuackTileConfig("128x256_pp", 128, 256, 2, 1, True),
    _QuackTileConfig("128x256_pp_c11", 128, 256, 1, 1, True),
    _QuackTileConfig("128x128_pp", 128, 128, 2, 1, True),
    _QuackTileConfig("128x128_pp_c11", 128, 128, 1, 1, True),
    _QuackTileConfig("64x176_1wg_c11", 64, 176, 1, 1, False),
    _QuackTileConfig("64x176_1wg_c11_tma", 64, 176, 1, 1, False, use_tma_gather=True),
    _QuackTileConfig("64x192_1wg_c11", 64, 192, 1, 1, False),
    _QuackTileConfig("64x256_1wg_c11", 64, 256, 1, 1, False),
    _QuackTileConfig("64x128_1wg_c11", 64, 128, 1, 1, False),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
    _QuackTileConfig("128x192_pp_c11_tma", 128, 192, 1, 1, True, use_tma_gather=True),
)
# Plain varlen_m presets (NO A_idx): cluster_n=2 is legal and enables TMA multicast of A along N.
_SM90_QUACK_PLAIN_ONLY_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("128x176_pp_c12", 128, 176, 1, 2, True),
    _QuackTileConfig("256x176_coop_c12", 256, 176, 1, 2, False),
    _QuackTileConfig("128x128_pp_c12", 128, 128, 1, 2, True),
    _QuackTileConfig("128x256_pp_c12", 128, 256, 1, 2, True),
)
_SM90_QUACK_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    *_SM90_QUACK_GATHER_CANDIDATES,
    *_SM90_QUACK_PLAIN_ONLY_CANDIDATES,
)
_SM90_QUACK_BY_NAME: dict[str, _QuackTileConfig] = {cfg.name: cfg for cfg in _SM90_QUACK_CANDIDATES}


@dataclass(frozen=True)
class _QuackCaps:
    """Verified per-(device, dtype) QuACK grouped-GEMM capabilities and SM90 2-warpgroup configs."""

    gemm_fn: Callable[..., Any] | None = None
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None
    varlen_m_ok: bool = False
    varlen_m_gather_a_ok: bool = False
    varlen_k_gather_a_ok: bool = False
    varlen_k_dw2_view_ok: bool = False
    varlen_k_dw2_tbuf_ok: bool = False
    varlen_k_plain_ok: bool = False
    supports_batch_permute: bool = False
    supports_varlen_k_bperm: bool = False
    zeros_empty_varlen_k: bool = False
    probe_errors: tuple[str, ...] = ()
    has_config_kw: bool = False
    has_tuned_kw: bool = False
    cfg_fc1: Any = None
    cfg_fc2: Any = None
    cfg_dx2: Any = None
    cfg_dx1: Any = None
    cfg_fc1_small_m: Any = None
    cfg_fc2_small_m: Any = None
    cfg_dx2_small_m: Any = None
    cfg_dx1_small_m: Any = None
    cfg_dw1: Any = None
    cfg_dw2: Any = None
    use_quack_fc1: bool = True
    use_quack_fc2: bool = True
    use_quack_dx2: bool = True
    use_quack_dx1: bool = True
    use_quack_dw1: bool = True
    use_quack_dw2: bool = True
    # 3-way dispatch mode for gather-eligible varlen_m ops ("fc1", "dx2"):
    #   "gather": QuACK varlen_m with fused A_idx gather (zero index_select)
    #   "plain":  reusable scratch index_select + QuACK plain varlen_m (allows cluster=(1,2))
    #   "gmm":    reusable scratch index_select + F.grouped_mm
    #   None:     legacy fallback inferred from (use_quack_*, varlen_m_gather_a_ok)
    mode_fc1: str | None = None
    mode_dx2: str | None = None
    gemm_gated_fn: Callable[..., Any] | None = None
    gemm_gated_cfg: Any = None
    gemm_gated_activation: str = "geglu"
    gemm_gated_concat_layout: tuple[str, ...] | None = None
    gemm_gated_preact_interleaved: bool = False
    gemm_gated_returns_post_first: bool = False
    gemm_gated_use_gather: bool = True
    gemm_dgated_fn: Callable[..., Any] | None = None
    gemm_dgated_cfg: Any = None
    gemm_dgated_concat_layout: tuple[str, ...] | None = None
    gemm_dgated_use_gather: bool = True
    epilogue_bundle: Gemma4QuackEpilogueBundle | None = None
    gated_probe_errors: tuple[str, ...] = ()
    bench_summary: str = ""

    def effective_vm_mode(self, op_kind: str) -> str:
        """Resolve 3-way dispatch mode (``'gather'`` | ``'plain'`` | ``'gmm'``) for ``fc1`` / ``dx2``."""
        explicit = self.mode_fc1 if op_kind == "fc1" else (self.mode_dx2 if op_kind == "dx2" else None)
        if explicit is not None:
            return explicit
        use_q = self.use_quack_fc1 if op_kind == "fc1" else self.use_quack_dx2
        if not (use_q and self.active):
            return "gmm"
        if self.varlen_m_gather_a_ok:
            return "gather"
        if self.varlen_m_ok:
            return "plain"
        return "gmm"

    @property
    def active(self) -> bool:
        return self.direct_fns is not None or self.gemm_fn is not None

    @property
    def any_quack_enabled(self) -> bool:
        return self.active and any(
            (
                self.use_quack_fc1,
                self.use_quack_fc2,
                self.use_quack_dx2,
                self.use_quack_dx1,
                self.use_quack_dw1,
                self.use_quack_dw2,
            )
        )

    @property
    def need_tok_i32(self) -> bool:
        if not self.active:
            return False
        if self.epilogue_bundle is not None and self.epilogue_bundle.fwd_fc1 is not None:
            fc1_gather = self.epilogue_bundle.fwd_fc1.gate_op.use_gather_a
        elif self.gemm_gated_fn is not None:
            fc1_gather = self.gemm_gated_use_gather
        else:
            fc1_gather = self.varlen_m_gather_a_ok and self.effective_vm_mode("fc1") == "gather"

        if self.epilogue_bundle is not None and self.epilogue_bundle.bwd_dx2 is not None:
            dx2_gather = self.epilogue_bundle.bwd_dx2.use_gather_a
        elif self.gemm_dgated_fn is not None:
            dx2_gather = self.gemm_dgated_use_gather
        else:
            dx2_gather = self.varlen_m_gather_a_ok and self.effective_vm_mode("dx2") == "gather"

        vk_gather = self.varlen_k_gather_a_ok and (self.use_quack_dw1 or self.use_quack_dw2)
        return fc1_gather or dx2_gather or vk_gather

    @property
    def need_tok_i64(self) -> bool:
        """True only if any forward/backward op falls back to ``torch.index_select`` (requiring int64 indices)."""
        if not self.active:
            return True
        if self.epilogue_bundle is not None and self.epilogue_bundle.fwd_fc1 is not None:
            fc1_gather = self.epilogue_bundle.fwd_fc1.gate_op.use_gather_a
        elif self.gemm_gated_fn is not None:
            fc1_gather = self.gemm_gated_use_gather
        else:
            fc1_gather = self.effective_vm_mode("fc1") == "gather"
        if not fc1_gather:
            return True

        if self.epilogue_bundle is not None and self.epilogue_bundle.bwd_dx2 is not None:
            dx2_gather = self.epilogue_bundle.bwd_dx2.use_gather_a
        elif self.gemm_dgated_fn is not None:
            dx2_gather = self.gemm_dgated_use_gather
        else:
            dx2_gather = self.effective_vm_mode("dx2") == "gather"
        if not dx2_gather:
            return True

        if not (self.use_quack_dw1 and self.varlen_k_gather_a_ok):
            return True
        return not (
            self.use_quack_dw2
            and self.varlen_k_gather_a_ok
            and (self.varlen_k_dw2_view_ok or self.varlen_k_dw2_tbuf_ok)
        )

    @property
    def need_lpt(self) -> bool:
        if not self.active:
            return False
        vm_lpt = self.supports_batch_permute and any(
            (self.use_quack_fc1, self.use_quack_fc2, self.use_quack_dx2, self.use_quack_dx1)
        )
        vk_lpt = self.supports_varlen_k_bperm and (self.use_quack_dw1 or self.use_quack_dw2)
        return vm_lpt or vk_lpt


_DISABLED_QUACK_CAPS = _QuackCaps()

# Pruned SM90 2-warpgroup GemmConfig presets: (tile_m, tile_n, cluster_m, cluster_n, pingpong).
# varlen_k forbids pingpong=True on SM90, so varlen_k uses cooperative 2-WG configs only.
_SM90_VARLEN_M_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (128, 256, 2, 1, True),
    (128, 128, 1, 2, True),
    (256, 128, 2, 1, False),
    (64, 128, 1, 2, False),
)
_SM90_VARLEN_K_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (256, 128, 2, 1, False),
    (128, 256, 2, 1, False),
    (128, 128, 1, 2, False),
)


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    """Ensure QuACK/TVM-FFI varlen & scheduler index tensors are contiguous ``torch.int32`` and 16-byte aligned."""
    if t.dtype == torch.int32 and t.is_contiguous() and (t.numel() == 0 or t.data_ptr() % 16 == 0):
        return t
    return t.to(dtype=torch.int32, copy=True).contiguous()


def _inspect_fn_kwargs(fn: Callable[..., Any]) -> tuple[set[str], bool]:
    """Return ``(explicit_param_names, has_var_keyword)`` without rejecting ``(*args, **kwargs)`` wrappers."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return set(), True
    names = set(sig.parameters)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return names, has_var_kw


def _make_gemm_config(
    gemm_config_cls: Any,
    *,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    pingpong: bool,
) -> Any | None:
    """Construct a ``quack.gemm_config.GemmConfig`` defensively across ``quack-kernels`` versions."""
    if gemm_config_cls is None:
        return None
    desired = {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "cluster_m": cluster_m,
        "cluster_n": cluster_n,
        "pingpong": pingpong,
    }
    try:
        if dataclasses.is_dataclass(gemm_config_cls):
            valid_fields = {f.name for f in dataclasses.fields(gemm_config_cls)}
            kw = {k: v for k, v in desired.items() if k in valid_fields}
            return gemm_config_cls(**kw)
        names, has_var_kw = _inspect_fn_kwargs(gemm_config_cls)
        kw = desired if has_var_kw else {k: v for k, v in desired.items() if k in names}
        return gemm_config_cls(**kw)
    except Exception:
        return None


def _build_sm90_configs(
    gemm_config_cls: Any,
    presets: tuple[tuple[int, int, int, int, bool], ...],
) -> list[Any]:
    configs: list[Any] = []
    for tm, tn, cm, cn, pp in presets:
        cfg = _make_gemm_config(gemm_config_cls, tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
        if cfg is not None:
            configs.append(cfg)
    return configs


def _format_cfg(cfg: Any) -> str:
    if cfg is None:
        return "default"
    if isinstance(cfg, _QuackTileConfig):
        return cfg.name
    tm = getattr(cfg, "tile_m", "?")
    tn = getattr(cfg, "tile_n", "?")
    cm = getattr(cfg, "cluster_m", "?")
    cn = getattr(cfg, "cluster_n", "?")
    pp = getattr(cfg, "pingpong", False)
    return f"({tm}x{tn},c={cm}x{cn},pp={int(bool(pp))})"


def _load_quack_direct() -> tuple[Callable[..., Any], Callable[..., Any]] | None:
    """Load ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` directly, bypassing ``gemm_interface``'s
    ``pass_config=False`` wrapper and dynamic-shape ``_gemm_plan_cache`` misses."""
    global _quack_direct_fns, _quack_direct_checked
    if _quack_direct_checked:
        return _quack_direct_fns
    _quack_direct_checked = True
    try:
        from quack.gemm import gemm as quack_raw_gemm  # noqa: PLC0415 - optional SM90+ kernel dep
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan  # noqa: PLC0415

        _quack_direct_fns = (quack_raw_gemm, quack_run_gemm_plan)
    except Exception:
        _quack_direct_fns = None
    return _quack_direct_fns


def _run_quack_direct_cached(
    cfg: _QuackTileConfig,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
    add_to_output: bool = False,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> None:
    """Launch QuACK directly through a symbolic-layout-cached ``_GemmPlan`` (``quack.gemm.run_gemm_plan``).

    ``quack.gemm.gemm`` expects ``B`` in ``(L, N, K)`` / ``(N, total_K)`` layout (``B.mT`` relative to
    ``gemm_interface``). Keying strictly on layout/dtype/feature metadata (excluding dynamic ``N_recv`` / ``total_M``)
    guarantees zero plan-cache misses across changing DeepEP receive sizes.
    """
    fns = direct_fns if direct_fns is not None else _load_quack_direct()
    if fns is None:
        raise RuntimeError("Direct quack.gemm API is unavailable")
    raw_gemm, run_plan = fns
    cu_m = _as_i32(cu_seqlens_m) if cu_seqlens_m is not None else None
    cu_k = _as_i32(cu_seqlens_k) if cu_seqlens_k is not None else None
    idx_i32 = _as_i32(a_idx) if a_idx is not None else None
    perm_i32 = _as_i32(batch_idx_permute) if batch_idx_permute is not None else None
    b_nk = b.mT
    varlen_kind = "m" if cu_m is not None else "k"
    a_major = "k" if a.stride(-1) == 1 else "m"
    b_major = "k" if b_nk.stride(-1) == 1 else "n"
    d_major = "n" if out.stride(-1) == 1 else "m"
    dev_idx = a.device.index if a.device.index is not None else -1
    static_dims = tuple(b_nk.shape) if varlen_kind == "m" else tuple(out.shape)
    sym_key = (
        id(raw_gemm),
        dev_idx,
        a.dtype,
        b_nk.dtype,
        out.dtype,
        varlen_kind,
        static_dims,
        a_major,
        b_major,
        d_major,
        idx_i32 is not None,
        perm_i32 is not None,
        add_to_output,
        cfg,
    )
    plan = _quack_direct_plan_cache.get(sym_key)
    if plan is None:
        extra_kwargs = {"add_to_output": True} if add_to_output else {}
        plan = raw_gemm(
            a,
            b_nk,
            out,
            None,
            None,
            cfg.tile_m,
            cfg.tile_n,
            cfg.cluster_m,
            cfg.cluster_n,
            1,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=cfg.is_dynamic_persistent,
            max_swizzle_size=cfg.max_swizzle_size,
            cu_seqlens_m=cu_m,
            cu_seqlens_k=cu_k,
            A_idx=idx_i32,
            batch_idx_permute=perm_i32,
            use_tma_gather=cfg.use_tma_gather,
            **extra_kwargs,
        )
        _quack_direct_plan_cache[sym_key] = plan
        return
    run_plan(
        plan,
        a,
        b_nk,
        out,
        None,
        cu_seqlens_m=cu_m,
        cu_seqlens_k=cu_k,
        A_idx=idx_i32,
        batch_idx_permute=perm_i32,
    )


def _skewed_bench_counts(num_experts: int, total_rows: int) -> list[int]:
    """Generate a realistic ~5x skewed MoE expert count vector with empty experts, aligned to 16."""
    if num_experts <= 1:
        return [max(16, (total_rows // 16) * 16)]
    weights = [1.0 / ((i + 1) ** 1.15) for i in range(num_experts)]
    if num_experts >= 8:
        weights[-1] = 0.0
    if num_experts >= 16:
        weights[-2] = 0.0
    w_sum = sum(weights) or 1.0
    counts = [int((total_rows * w / w_sum) // 16) * 16 for w in weights]
    rem = max(0, total_rows - sum(counts))
    counts[0] += (rem // 16) * 16
    return counts


def _quack_probe_counts(num_experts: int, total_rows: int) -> list[int]:
    """Build a small skewed count vector with empty experts for direct QuACK probes."""
    if num_experts <= 0 or total_rows <= 0 or total_rows % 16:
        raise ValueError(f"invalid QuACK probe shape: experts={num_experts}, rows={total_rows}")
    active = (0,) if num_experts <= 2 else (0, num_experts - 1)
    units = total_rows // 16
    shares = [units // len(active)] * len(active)
    for i in range(units % len(active)):
        shares[i] += 1
    counts = [0] * num_experts
    for expert, share in zip(active, shares, strict=True):
        counts[expert] = share * 16
    return counts


def _time_cuda_callable_us(fn: Callable[[], Any], *, device: torch.device, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return (float(start.elapsed_time(end)) * 1000.0) / iters


def _verify_quack_direct_varlen_m(
    cfg: _QuackTileConfig,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_gather_a: bool,
    num_local_experts: int = 8,
    hidden_size: int = 2816,
    intermediate_size: int = 704,
) -> tuple[bool, bool]:
    """Verify direct ``varlen_m`` with realistic Gemma dimensions and dynamic receive sizes.

    The probe caps the expert count at sixteen to bound startup allocations while retaining Gemma's
    actual hidden/intermediate dimensions. Calls 1 and 2 share a shape on distinct buffers; call 3
    changes the receive size to exercise symbolic plan replay.
    Returns ``(ok, supports_bperm)``.
    """
    num_experts = min(max(num_local_experts, 1), 16)
    hidden = max(hidden_size, 128)
    wire_hidden = ((hidden + 255) // 256) * 256
    inter = max(intermediate_size, 64)
    counts_a = _quack_probe_counts(num_experts, 48)
    counts_b = _quack_probe_counts(num_experts, 96)
    specs = ((64, counts_a), (64, counts_a), (96, counts_b))
    lpt = torch.arange(num_experts, dtype=torch.int32, device=device)
    if num_experts >= 3:
        lpt[:3] = torch.tensor((0, 2, 1), dtype=torch.int32, device=device)
    elif num_experts == 2:
        lpt[:] = torch.tensor((1, 0), dtype=torch.int32, device=device)
    lpt = _as_i32(lpt)
    gen = torch.Generator(device=device).manual_seed(17)
    weight_sets = [
        (
            torch.randn((num_experts, hidden, inter), device=device, dtype=dtype, generator=gen) * 0.25,
            torch.randn((num_experts, inter, hidden), device=device, dtype=dtype, generator=gen) * 0.25,
        )
        for _ in range(2)
    ]
    cases = []
    for case_idx, (n_tokens, counts) in enumerate(specs):
        total = sum(counts)
        offs = _as_i32(torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32))
        cu_offs = _as_i32(F.pad(offs, (1, 0)))
        a_idx = _as_i32((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens)
        a_tok = (torch.randn((n_tokens, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.25)[:, :hidden]
        a_seq = torch.randn((total, hidden), device=device, dtype=dtype, generator=gen) * 0.25
        b_std, b_t = weight_sets[min(case_idx, 1)]
        cases.append((offs, cu_offs, a_idx, a_tok, a_seq, b_std, b_t))

    tol = _QUACK_PROBE_ATOL if dtype == torch.bfloat16 else 1e-3

    def _run_suite(perm: torch.Tensor | None) -> bool:
        try:
            for offs, cu_offs, a_idx, a_tok, a_seq, b_std, b_t in cases:
                total = int(a_idx.shape[0])
                a_in = a_tok if use_gather_a else a_seq
                idx_arg = a_idx if use_gather_a else None
                a_ref = a_tok.index_select(0, a_idx.long()) if use_gather_a else a_seq
                for b_mat in (b_std, b_t.transpose(1, 2)):
                    out = torch.empty((total, inter), device=device, dtype=dtype)
                    _run_quack_direct_cached(
                        cfg,
                        a_in,
                        b_mat,
                        out,
                        cu_seqlens_m=cu_offs,
                        a_idx=idx_arg,
                        batch_idx_permute=perm,
                        direct_fns=direct_fns,
                    )
                    ref = _grouped_mm_varlen_m_eager(a_ref, b_mat, offs)
                    if not torch.isfinite(out).all() or (out.float() - ref.float()).abs().max().item() > tol:
                        return False
            return True
        except Exception:
            return False

    if _run_suite(lpt):
        return True, True
    if _run_suite(None):
        return True, False
    return False, False


def _verify_quack_direct_varlen_k(
    cfg: _QuackTileConfig,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    is_dw2: bool,
    varlen_k_lpt: bool = False,
    num_local_experts: int = 8,
    hidden_size: int = 2816,
    intermediate_size: int = 704,
) -> tuple[bool, bool, bool]:
    """Verify direct ``varlen_k + A_idx`` with realistic Gemma dimensions and dynamic receive sizes.

    The expert count is capped at sixteen to bound startup allocations while preserving Gemma's actual
    hidden/intermediate dimensions. Returns ``(ok, dw2_view_ok, zeros_empty)``.
    """
    num_experts = min(max(num_local_experts, 1), 16)
    hidden = max(hidden_size, 128)
    wire_hidden = ((hidden + 255) // 256) * 256
    inter = max(intermediate_size, 64)
    counts_a = _quack_probe_counts(num_experts, 48)
    counts_b = _quack_probe_counts(num_experts, 96)
    specs = ((64, counts_a), (64, counts_a), (96, counts_b))
    perm = None
    if varlen_k_lpt:
        perm = torch.arange(num_experts, dtype=torch.int32, device=device)
        if num_experts >= 3:
            perm[:3] = torch.tensor((0, 2, 1), dtype=torch.int32, device=device)
        elif num_experts == 2:
            perm[:] = torch.tensor((1, 0), dtype=torch.int32, device=device)
        perm = _as_i32(perm)
    gen = torch.Generator(device=device).manual_seed(29)
    g_mat_a = [torch.randn((sum(counts_a), inter), device=device, dtype=dtype, generator=gen) * 0.25 for _ in range(2)]
    g_mat_b = torch.randn((sum(counts_b), inter), device=device, dtype=dtype, generator=gen) * 0.25
    cases = []
    for case_idx, (n_tokens, counts) in enumerate(specs):
        total = sum(counts)
        empty_expert = next((i for i, count in enumerate(counts) if count == 0), None)
        offs = _as_i32(torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32))
        cu_offs = _as_i32(F.pad(offs, (1, 0)))
        a_idx = _as_i32((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens)
        a_tok = (torch.randn((n_tokens, wire_hidden), device=device, dtype=dtype, generator=gen) * 0.25)[:, :hidden]
        g_mat = g_mat_a[case_idx] if case_idx < 2 else g_mat_b
        cases.append((offs, cu_offs, a_idx, a_tok, g_mat, empty_expert))

    tol = _QUACK_PROBE_ATOL if dtype == torch.bfloat16 else 1e-3

    def _check_dw1(prefill_empty_zero: bool) -> bool:
        try:
            for offs, cu_offs, a_idx, a_tok, g_mat, empty_expert in cases:
                out = torch.full((num_experts, hidden, inter), 99.0, device=device, dtype=dtype)
                if prefill_empty_zero and empty_expert is not None:
                    out[empty_expert].zero_()
                _run_quack_direct_cached(
                    cfg,
                    a_tok.T,
                    g_mat,
                    out,
                    cu_seqlens_k=cu_offs,
                    a_idx=a_idx,
                    batch_idx_permute=perm,
                    direct_fns=direct_fns,
                )
                ref = _grouped_mm_varlen_k_eager(a_tok.index_select(0, a_idx.long()).T, g_mat, offs)
                if (
                    not torch.isfinite(out).all()
                    or (out.float() - ref.float()).abs().max().item() > tol
                    or (empty_expert is not None and torch.count_nonzero(out[empty_expert]).item() != 0)
                ):
                    return False
            return True
        except Exception:
            return False

    def _check_dw2(*, use_view: bool, prefill_empty_zero: bool) -> bool:
        try:
            for offs, cu_offs, a_idx, a_tok, g_mat, empty_expert in cases:
                if use_view:
                    dw2 = torch.full((num_experts, inter, hidden), 99.0, device=device, dtype=dtype)
                    if prefill_empty_zero and empty_expert is not None:
                        dw2[empty_expert].zero_()
                    _run_quack_direct_cached(
                        cfg,
                        a_tok.T,
                        g_mat,
                        dw2.transpose(1, 2),
                        cu_seqlens_k=cu_offs,
                        a_idx=a_idx,
                        batch_idx_permute=perm,
                        direct_fns=direct_fns,
                    )
                    got = dw2
                else:
                    dw2_t = torch.full((num_experts, hidden, inter), 99.0, device=device, dtype=dtype)
                    if prefill_empty_zero and empty_expert is not None:
                        dw2_t[empty_expert].zero_()
                    _run_quack_direct_cached(
                        cfg,
                        a_tok.T,
                        g_mat,
                        dw2_t,
                        cu_seqlens_k=cu_offs,
                        a_idx=a_idx,
                        batch_idx_permute=perm,
                        direct_fns=direct_fns,
                    )
                    got = dw2_t.transpose(1, 2).contiguous()
                ref = _grouped_mm_varlen_k_eager(g_mat.T, a_tok.index_select(0, a_idx.long()), offs)
                if (
                    not torch.isfinite(got).all()
                    or (got.float() - ref.float()).abs().max().item() > tol
                    or (empty_expert is not None and torch.count_nonzero(got[empty_expert]).item() != 0)
                ):
                    return False
            return True
        except Exception:
            return False

    if not is_dw2:
        if _check_dw1(prefill_empty_zero=False):
            return True, False, True
        if _check_dw1(prefill_empty_zero=True):
            return True, False, False
        return False, False, False

    if _check_dw2(use_view=True, prefill_empty_zero=False):
        return True, True, True
    if _check_dw2(use_view=True, prefill_empty_zero=True):
        return True, True, False
    if _check_dw2(use_view=False, prefill_empty_zero=False):
        return True, False, True
    if _check_dw2(use_view=False, prefill_empty_zero=True):
        return True, False, False
    return False, False, False


@dataclass(frozen=True)
class _QuackDirectBenchCtx:
    """Reusable synthetic Gemma 4 MoE shapes and scratch buffers for direct QuACK benchmarking."""

    device: torch.device
    dtype: torch.dtype
    e_bench: int
    h_bench: int
    m_bench: int
    n_recv: int
    total_rows: int
    offs: torch.Tensor
    cu: torch.Tensor
    lpt: torch.Tensor
    tok_i32: torch.Tensor
    tok_long: torch.Tensor
    x_tok: torch.Tensor
    a_m: torch.Tensor
    dh_2m: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    x_gathered_buf: torch.Tensor
    out_2m: torch.Tensor
    out_m: torch.Tensor
    out_h: torch.Tensor
    out_dw1: torch.Tensor
    out_dw2: torch.Tensor


def _resolve_quack_direct_candidate_pools(
    override: str,
) -> tuple[tuple[_QuackTileConfig, ...], tuple[_QuackTileConfig, ...], tuple[_QuackTileConfig, ...]]:
    """Return ``(gather_candidates, plain_candidates, vk_candidates)`` for the active config override."""
    if override != "auto" and override in _SM90_QUACK_BY_NAME:
        ov_cfg = _SM90_QUACK_BY_NAME[override]
        gather_candidates: tuple[_QuackTileConfig, ...] = (ov_cfg,) if ov_cfg.cluster_n == 1 else ()
        plain_candidates: tuple[_QuackTileConfig, ...] = (ov_cfg,)
        vk_candidates: tuple[_QuackTileConfig, ...] = (
            (ov_cfg,) if (ov_cfg.cluster_n == 1 and not ov_cfg.use_tma_gather) else ()
        )
        return gather_candidates, plain_candidates, vk_candidates
    return (
        _SM90_QUACK_GATHER_CANDIDATES,
        tuple(c for c in _SM90_QUACK_CANDIDATES if not c.use_tma_gather),
        tuple(c for c in _SM90_QUACK_GATHER_CANDIDATES if not c.use_tma_gather),
    )


def _select_quack_direct_caps_single(
    cfg: _QuackTileConfig,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    probe_num_local_experts: int,
    probe_hidden_size: int,
    probe_intermediate_size: int,
    check_vm: Callable[[_QuackTileConfig, bool], tuple[bool, bool]],
    check_vk: Callable[[_QuackTileConfig, bool], tuple[bool, bool, bool]],
) -> _QuackCaps:
    """Fast single-config or CPU test parity probe without CUDA timing."""
    vm_g_ok, vm_g_bp = check_vm(cfg, True) if cfg.cluster_n == 1 else (False, True)
    vm_p_ok, vm_p_bp = check_vm(cfg, False)
    vk_eligible = cfg.cluster_n == 1 and not cfg.use_tma_gather
    dw1_ok, _, dw1_ze = check_vk(cfg, False) if vk_eligible else (False, False, False)
    dw2_ok, dw2_view, dw2_ze = check_vk(cfg, True) if vk_eligible else (False, False, False)
    vk_lpt = False
    if dw1_ok and dw2_ok:
        vk_lpt_1, _, _ = _verify_quack_direct_varlen_k(
            cfg,
            direct_fns,
            device=device,
            dtype=dtype,
            is_dw2=False,
            varlen_k_lpt=True,
            num_local_experts=probe_num_local_experts,
            hidden_size=probe_hidden_size,
            intermediate_size=probe_intermediate_size,
        )
        vk_lpt_2, dw2_lpt_view, _ = _verify_quack_direct_varlen_k(
            cfg,
            direct_fns,
            device=device,
            dtype=dtype,
            is_dw2=True,
            varlen_k_lpt=True,
            num_local_experts=probe_num_local_experts,
            hidden_size=probe_hidden_size,
            intermediate_size=probe_intermediate_size,
        )
        vk_lpt = vk_lpt_1 and vk_lpt_2 and (dw2_lpt_view == dw2_view)
    if not (vm_g_ok or vm_p_ok or dw1_ok or dw2_ok):
        return _QuackCaps(probe_errors=(f"direct {cfg.name} failed parity",))
    m_mode = "gather" if vm_g_ok else ("plain" if vm_p_ok else "gmm")
    return _QuackCaps(
        direct_fns=direct_fns,
        varlen_m_ok=vm_p_ok or vm_g_ok,
        varlen_m_gather_a_ok=vm_g_ok,
        varlen_k_gather_a_ok=dw1_ok or dw2_ok,
        varlen_k_dw2_view_ok=dw2_view,
        varlen_k_dw2_tbuf_ok=dw2_ok and not dw2_view,
        varlen_k_plain_ok=False,
        supports_batch_permute=vm_g_bp and vm_p_bp,
        supports_varlen_k_bperm=vk_lpt,
        zeros_empty_varlen_k=dw1_ze and dw2_ze,
        cfg_fc1=cfg if (vm_g_ok or vm_p_ok) else None,
        cfg_fc2=cfg if vm_p_ok else None,
        cfg_dx2=cfg if (vm_g_ok or vm_p_ok) else None,
        cfg_dx1=cfg if vm_p_ok else None,
        cfg_dw1=cfg if dw1_ok else None,
        cfg_dw2=cfg if dw2_ok else None,
        use_quack_fc1=vm_g_ok or vm_p_ok,
        use_quack_fc2=vm_p_ok,
        use_quack_dx2=vm_g_ok or vm_p_ok,
        use_quack_dx1=vm_p_ok,
        use_quack_dw1=dw1_ok,
        use_quack_dw2=dw2_ok,
        mode_fc1=m_mode,
        mode_dx2=m_mode,
        bench_summary=f"direct={cfg.name}",
    )


def _build_quack_direct_bench_ctx(
    device: torch.device,
    dtype: torch.dtype,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> _QuackDirectBenchCtx:
    """Allocate realistic Gemma 4 4096x1 EP2/EP8 benchmark tensors and scratch outputs."""
    e_bench = max(2, min(num_local_experts, 64))
    h_bench = max(128, (hidden_size // 16) * 16)
    m_bench = max(64, (intermediate_size // 16) * 16)
    two_m_bench = 2 * m_bench
    wire_h = ((h_bench + 255) // 256) * 256
    n_recv = 6144 if e_bench >= 48 else 8192
    counts = _skewed_bench_counts(e_bench, 32768)
    total_rows = sum(counts)
    offs = _as_i32(torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32))
    cu = _as_i32(F.pad(offs, (1, 0)))
    lpt = _build_lpt_permute(cu)
    tok_i32 = _as_i32((torch.arange(total_rows, dtype=torch.int32, device=device) * 13) % n_recv)
    tok_long = tok_i32.long()

    gen = torch.Generator(device=device).manual_seed(31)
    x_wire = torch.randn((n_recv, wire_h), device=device, dtype=dtype, generator=gen) * 0.02
    x_tok = x_wire[:, :h_bench]
    a_m = torch.randn((total_rows, m_bench), device=device, dtype=dtype, generator=gen) * 0.02
    dh_2m = torch.randn((total_rows, two_m_bench), device=device, dtype=dtype, generator=gen) * 0.02
    w1 = torch.randn((e_bench, h_bench, two_m_bench), device=device, dtype=dtype, generator=gen) * 0.02
    w2 = torch.randn((e_bench, m_bench, h_bench), device=device, dtype=dtype, generator=gen) * 0.02

    return _QuackDirectBenchCtx(
        device=device,
        dtype=dtype,
        e_bench=e_bench,
        h_bench=h_bench,
        m_bench=m_bench,
        n_recv=n_recv,
        total_rows=total_rows,
        offs=offs,
        cu=cu,
        lpt=lpt,
        tok_i32=tok_i32,
        tok_long=tok_long,
        x_tok=x_tok,
        a_m=a_m,
        dh_2m=dh_2m,
        w1=w1,
        w2=w2,
        x_gathered_buf=torch.empty((total_rows, h_bench), device=device, dtype=dtype),
        out_2m=torch.empty((total_rows, two_m_bench), device=device, dtype=dtype),
        out_m=torch.empty((total_rows, m_bench), device=device, dtype=dtype),
        out_h=torch.empty((total_rows, h_bench), device=device, dtype=dtype),
        out_dw1=torch.empty((e_bench, h_bench, two_m_bench), device=device, dtype=dtype),
        out_dw2=torch.empty((e_bench, m_bench, h_bench), device=device, dtype=dtype),
    )


def _bench_quack_varlen_m_gather(
    label: str,
    a_in: torch.Tensor,
    b_mat: torch.Tensor,
    out_buf: torch.Tensor,
    ctx: _QuackDirectBenchCtx,
    gather_candidates: tuple[_QuackTileConfig, ...],
    plain_candidates: tuple[_QuackTileConfig, ...],
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    check_vm: Callable[[_QuackTileConfig, bool], tuple[bool, bool]],
) -> tuple[_QuackTileConfig | None, str, bool, str]:
    """3-way arbitration for gather-eligible ops (fc1 / dx2): gather QuACK vs plain QuACK vs grouped_mm."""

    def _run_gmm_gather() -> torch.Tensor:
        torch.index_select(a_in, 0, ctx.tok_long, out=ctx.x_gathered_buf)
        return F.grouped_mm(ctx.x_gathered_buf, b_mat, offs=ctx.offs)

    gmm_us = _time_cuda_callable_us(_run_gmm_gather, device=ctx.device)
    scored: list[tuple[float, str, _QuackTileConfig]] = []
    for cfg in gather_candidates:
        try:
            q_us = _time_cuda_callable_us(
                lambda _c=cfg: _run_quack_direct_cached(
                    _c,
                    a_in,
                    b_mat,
                    out_buf,
                    cu_seqlens_m=ctx.cu,
                    a_idx=ctx.tok_i32,
                    batch_idx_permute=ctx.lpt,
                    direct_fns=direct_fns,
                ),
                device=ctx.device,
            )
            scored.append((q_us, "gather", cfg))
        except Exception:
            continue
    for cfg in plain_candidates:
        try:

            def _run_plain(_c: _QuackTileConfig = cfg) -> None:
                torch.index_select(a_in, 0, ctx.tok_long, out=ctx.x_gathered_buf)
                _run_quack_direct_cached(
                    _c,
                    ctx.x_gathered_buf,
                    b_mat,
                    out_buf,
                    cu_seqlens_m=ctx.cu,
                    a_idx=None,
                    batch_idx_permute=ctx.lpt,
                    direct_fns=direct_fns,
                )

            q_us = _time_cuda_callable_us(_run_plain, device=ctx.device)
            scored.append((q_us, "plain", cfg))
        except Exception:
            continue
    scored.sort(key=lambda item: item[0])
    chosen_cfg: _QuackTileConfig | None = None
    chosen_mode = "gmm"
    chosen_us = gmm_us
    bp_ok = True
    for q_us, mode, cfg in scored:
        if q_us >= gmm_us:
            break
        ok, bp = check_vm(cfg, mode == "gather")
        if ok:
            chosen_cfg = cfg
            chosen_mode = mode
            chosen_us = q_us
            bp_ok = bp
            break
    if chosen_cfg is not None:
        prefix = "plain+" if chosen_mode == "plain" else ""
        tag = f"{label}={prefix}{chosen_cfg.name}({chosen_us:.0f}us<gmm:{gmm_us:.0f}us)"
    else:
        best_q = f",best={scored[0][1]}:{scored[0][2].name}:{scored[0][0]:.0f}us" if scored else ""
        tag = f"{label}=gmm({gmm_us:.0f}us{best_q})"
    return chosen_cfg, chosen_mode, bp_ok, tag


def _bench_quack_varlen_m_plain(
    label: str,
    a_in: torch.Tensor,
    b_mat: torch.Tensor,
    out_buf: torch.Tensor,
    ctx: _QuackDirectBenchCtx,
    plain_candidates: tuple[_QuackTileConfig, ...],
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    check_vm: Callable[[_QuackTileConfig, bool], tuple[bool, bool]],
) -> tuple[_QuackTileConfig | None, bool, str]:
    """2-way arbitration for plain varlen_m ops (fc2 / dx1): plain QuACK vs grouped_mm."""
    gmm_us = _time_cuda_callable_us(lambda: F.grouped_mm(a_in, b_mat, offs=ctx.offs), device=ctx.device)
    scored_plain: list[tuple[float, _QuackTileConfig]] = []
    for cfg in plain_candidates:
        try:
            q_us = _time_cuda_callable_us(
                lambda _c=cfg: _run_quack_direct_cached(
                    _c,
                    a_in,
                    b_mat,
                    out_buf,
                    cu_seqlens_m=ctx.cu,
                    a_idx=None,
                    batch_idx_permute=ctx.lpt,
                    direct_fns=direct_fns,
                ),
                device=ctx.device,
            )
            scored_plain.append((q_us, cfg))
        except Exception:
            continue
    scored_plain.sort(key=lambda item: item[0])
    chosen: _QuackTileConfig | None = None
    chosen_us = gmm_us
    bp_ok = True
    for q_us, cfg in scored_plain:
        if q_us >= gmm_us:
            break
        ok, bp = check_vm(cfg, False)
        if ok:
            chosen = cfg
            chosen_us = q_us
            bp_ok = bp
            break
    if chosen is not None:
        tag = f"{label}={chosen.name}({chosen_us:.0f}us<gmm:{gmm_us:.0f}us)"
    else:
        best_q = f",best={scored_plain[0][1].name}:{scored_plain[0][0]:.0f}us" if scored_plain else ""
        tag = f"{label}=gmm({gmm_us:.0f}us{best_q})"
    return chosen, bp_ok, tag


def _bench_quack_small_m_op(
    label: str,
    a_in_sm: torch.Tensor,
    b_mat: torch.Tensor,
    out_buf_sm: torch.Tensor,
    gather: bool,
    *,
    base_cfg: _QuackTileConfig | None,
    selected_ok: bool,
    mode: str | None,
    device: torch.device,
    cu_sm: torch.Tensor,
    lpt_sm: torch.Tensor | None,
    tok_i32_sm: torch.Tensor,
    tok_long_sm: torch.Tensor,
    x_gathered_sm: torch.Tensor,
    small_m_gather_candidates: tuple[_QuackTileConfig, ...],
    small_m_plain_candidates: tuple[_QuackTileConfig, ...],
    vm_bperm_ok: bool,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    check_vm: Callable[[_QuackTileConfig, bool], tuple[bool, bool]],
) -> tuple[_QuackTileConfig | None, str | None]:
    """Tune 1-CTA cluster=(1,1) small-M config for one already-selected varlen_m op."""
    if not selected_ok or base_cfg is None:
        return None, None
    use_gather = gather and mode == "gather"
    pool = small_m_gather_candidates if use_gather else small_m_plain_candidates
    cands = pool if base_cfg in pool else (base_cfg, *pool)
    scored_sm: list[tuple[float, _QuackTileConfig]] = []
    for cfg in cands:
        try:
            if use_gather:
                q_us = _time_cuda_callable_us(
                    lambda _c=cfg: _run_quack_direct_cached(
                        _c,
                        a_in_sm,
                        b_mat,
                        out_buf_sm,
                        cu_seqlens_m=cu_sm,
                        a_idx=tok_i32_sm,
                        batch_idx_permute=lpt_sm,
                        direct_fns=direct_fns,
                    ),
                    device=device,
                )
            elif gather:

                def _run_plain_sm(_c: _QuackTileConfig = cfg) -> None:
                    torch.index_select(a_in_sm, 0, tok_long_sm, out=x_gathered_sm)
                    _run_quack_direct_cached(
                        _c,
                        x_gathered_sm,
                        b_mat,
                        out_buf_sm,
                        cu_seqlens_m=cu_sm,
                        a_idx=None,
                        batch_idx_permute=lpt_sm,
                        direct_fns=direct_fns,
                    )

                q_us = _time_cuda_callable_us(_run_plain_sm, device=device)
            else:
                q_us = _time_cuda_callable_us(
                    lambda _c=cfg: _run_quack_direct_cached(
                        _c,
                        a_in_sm,
                        b_mat,
                        out_buf_sm,
                        cu_seqlens_m=cu_sm,
                        a_idx=None,
                        batch_idx_permute=lpt_sm,
                        direct_fns=direct_fns,
                    ),
                    device=device,
                )
            scored_sm.append((q_us, cfg))
        except Exception:
            continue
    scored_sm.sort(key=lambda item: item[0])
    for q_us, cfg in scored_sm:
        if cfg == base_cfg:
            return base_cfg, None
        ok, bp = check_vm(cfg, use_gather)
        if ok and (not vm_bperm_ok or bp):
            return cfg, f"{label}_sm={cfg.name}({q_us:.0f}us)"
    return None, None


def _tune_quack_varlen_m_small_m(
    ctx: _QuackDirectBenchCtx,
    selected_cfg: dict[str, _QuackTileConfig | None],
    selected_ok: dict[str, bool],
    selected_mode: dict[str, str],
    gather_candidates: tuple[_QuackTileConfig, ...],
    plain_candidates: tuple[_QuackTileConfig, ...],
    vm_bperm_ok: bool,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    check_vm: Callable[[_QuackTileConfig, bool], tuple[bool, bool]],
    tags: list[str],
) -> dict[str, _QuackTileConfig | None]:
    """Tune small-M (mean <= 64 rows/expert) 1-CTA cluster=(1,1) configs for 1K/2K batch=1 regimes."""
    selected_cfg_small_m: dict[str, _QuackTileConfig | None] = {}
    small_m_gather_candidates = tuple(
        c for c in gather_candidates if c.cluster_m == 1 and c.cluster_n == 1 and c.tile_m <= 128
    )
    small_m_plain_candidates = tuple(
        c for c in plain_candidates if c.cluster_m == 1 and c.cluster_n == 1 and c.tile_m <= 128
    )
    if not (
        any(selected_ok[k] for k in ("fc1", "fc2", "dx2", "dx1"))
        and (small_m_gather_candidates or small_m_plain_candidates)
    ):
        return selected_cfg_small_m
    counts_sm = _skewed_bench_counts(ctx.e_bench, ctx.e_bench * 48)
    total_rows_sm = sum(counts_sm)
    offs_sm = _as_i32(torch.tensor(counts_sm, dtype=torch.int32, device=ctx.device).cumsum(0, dtype=torch.int32))
    cu_sm = _as_i32(F.pad(offs_sm, (1, 0)))
    lpt_sm = _build_lpt_permute(cu_sm) if vm_bperm_ok else None
    tok_i32_sm = _as_i32((torch.arange(total_rows_sm, dtype=torch.int32, device=ctx.device) * 13) % ctx.n_recv)
    tok_long_sm = tok_i32_sm.long()
    x_gathered_sm = ctx.x_gathered_buf[:total_rows_sm]

    small_m_ops = (
        ("fc1", ctx.x_tok, ctx.w1, ctx.out_2m[:total_rows_sm], True),
        ("fc2", ctx.a_m[:total_rows_sm], ctx.w2, ctx.out_h[:total_rows_sm], False),
        ("dx2", ctx.x_tok, ctx.w2.transpose(1, 2), ctx.out_m[:total_rows_sm], True),
        ("dx1", ctx.dh_2m[:total_rows_sm], ctx.w1.transpose(1, 2), ctx.out_h[:total_rows_sm], False),
    )
    for label, a_in_sm, b_mat, out_buf_sm, gather in small_m_ops:
        cfg_sm, tag_sm = _bench_quack_small_m_op(
            label,
            a_in_sm,
            b_mat,
            out_buf_sm,
            gather,
            base_cfg=selected_cfg.get(label),
            selected_ok=bool(selected_ok.get(label)),
            mode=selected_mode.get(label),
            device=ctx.device,
            cu_sm=cu_sm,
            lpt_sm=lpt_sm,
            tok_i32_sm=tok_i32_sm,
            tok_long_sm=tok_long_sm,
            x_gathered_sm=x_gathered_sm,
            small_m_gather_candidates=small_m_gather_candidates,
            small_m_plain_candidates=small_m_plain_candidates,
            vm_bperm_ok=vm_bperm_ok,
            direct_fns=direct_fns,
            check_vm=check_vm,
        )
        if cfg_sm is not None:
            selected_cfg_small_m[label] = cfg_sm
        if tag_sm is not None:
            tags.append(tag_sm)
    return selected_cfg_small_m


def _bench_quack_varlen_k_op(
    label: str,
    is_dw2: bool,
    ctx: _QuackDirectBenchCtx,
    vk_candidates: tuple[_QuackTileConfig, ...],
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    check_vk: Callable[[_QuackTileConfig, bool], tuple[bool, bool, bool]],
) -> tuple[_QuackTileConfig | None, bool, bool, str]:
    """Benchmark direct QuACK varlen_k against grouped_mm for ``dw1`` or ``dw2``."""
    if is_dw2:

        def _run_gmm_dw2() -> torch.Tensor:
            torch.index_select(ctx.x_tok, 0, ctx.tok_long, out=ctx.x_gathered_buf)
            return F.grouped_mm(ctx.a_m.T, ctx.x_gathered_buf, offs=ctx.offs)

        gmm_us = _time_cuda_callable_us(_run_gmm_dw2, device=ctx.device)
        b_mat = ctx.a_m
        out_mat = ctx.out_dw2.transpose(1, 2)
    else:

        def _run_gmm_dw1() -> torch.Tensor:
            torch.index_select(ctx.x_tok, 0, ctx.tok_long, out=ctx.x_gathered_buf)
            return F.grouped_mm(ctx.x_gathered_buf.T, ctx.dh_2m, offs=ctx.offs)

        gmm_us = _time_cuda_callable_us(_run_gmm_dw1, device=ctx.device)
        b_mat = ctx.dh_2m
        out_mat = ctx.out_dw1

    scored: list[tuple[float, _QuackTileConfig]] = []
    for cfg in vk_candidates:
        try:
            q_us = _time_cuda_callable_us(
                lambda _c=cfg: _run_quack_direct_cached(
                    _c,
                    ctx.x_tok.T,
                    b_mat,
                    out_mat,
                    cu_seqlens_k=ctx.cu,
                    a_idx=ctx.tok_i32,
                    batch_idx_permute=None,
                    direct_fns=direct_fns,
                ),
                device=ctx.device,
            )
            scored.append((q_us, cfg))
        except Exception:
            continue
    scored.sort(key=lambda item: item[0])
    chosen: _QuackTileConfig | None = None
    chosen_us = gmm_us
    chosen_v_ok = False
    chosen_ze = True
    for q_us, cfg in scored:
        if q_us >= gmm_us:
            break
        ok, v_ok, ze = check_vk(cfg, is_dw2)
        if ok:
            chosen = cfg
            chosen_us = q_us
            chosen_v_ok = v_ok
            chosen_ze = ze
            break
    if chosen is not None:
        tag = f"{label}={chosen.name}({chosen_us:.0f}us<gmm:{gmm_us:.0f}us)"
    else:
        best_q = f",best={scored[0][1].name}:{scored[0][0]:.0f}us" if scored else ""
        tag = f"{label}=gmm({gmm_us:.0f}us{best_q})"
    return chosen, chosen_v_ok, chosen_ze, tag


def _probe_quack_varlen_k_lpt(
    selected_cfg: dict[str, _QuackTileConfig | None],
    selected_ok: dict[str, bool],
    dw2_view_ok: bool,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    probe_num_local_experts: int,
    probe_hidden_size: int,
    probe_intermediate_size: int,
) -> bool:
    """Probe LPT permutation parity on varlen_k for the winning dw1/dw2 configs."""
    vk_lpt_ok = True
    if selected_ok["dw1"] and selected_cfg["dw1"] is not None:
        ok_1, _, _ = _verify_quack_direct_varlen_k(
            selected_cfg["dw1"],
            direct_fns,
            device=device,
            dtype=dtype,
            is_dw2=False,
            varlen_k_lpt=True,
            num_local_experts=probe_num_local_experts,
            hidden_size=probe_hidden_size,
            intermediate_size=probe_intermediate_size,
        )
        vk_lpt_ok = vk_lpt_ok and ok_1
    if selected_ok["dw2"] and selected_cfg["dw2"] is not None:
        ok_2, view_2, _ = _verify_quack_direct_varlen_k(
            selected_cfg["dw2"],
            direct_fns,
            device=device,
            dtype=dtype,
            is_dw2=True,
            varlen_k_lpt=True,
            num_local_experts=probe_num_local_experts,
            hidden_size=probe_hidden_size,
            intermediate_size=probe_intermediate_size,
        )
        vk_lpt_ok = vk_lpt_ok and ok_2 and (view_2 == dw2_view_ok)
    return vk_lpt_ok


def _measure_quack_unfused_baselines(
    ctx: _QuackDirectBenchCtx,
    selected_cfg: dict[str, _QuackTileConfig | None],
    selected_ok: dict[str, bool],
    fc1_mode: str,
    dx2_mode: str,
    vm_bperm_ok: bool,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
) -> tuple[float | None, float | None]:
    """Measure unfused baselines for (fc1 + _geglu_tanh_fwd) and (dx2 + _geglu_tanh_bwd_ds_aprime)."""
    base_fc1_us: float | None = None
    base_dx2_us: float | None = None
    bperm = ctx.lpt if vm_bperm_ok else None
    if selected_ok["fc1"] and selected_cfg["fc1"] is not None:
        fc1_cfg = selected_cfg["fc1"]

        def _run_fc1_unfused_base() -> None:
            if fc1_mode == "gather":
                _run_quack_direct_cached(
                    fc1_cfg,
                    ctx.x_tok,
                    ctx.w1,
                    ctx.out_2m,
                    cu_seqlens_m=ctx.cu,
                    a_idx=ctx.tok_i32,
                    batch_idx_permute=bperm,
                    direct_fns=direct_fns,
                )
            else:
                torch.index_select(ctx.x_tok, 0, ctx.tok_long, out=ctx.x_gathered_buf)
                _run_quack_direct_cached(
                    fc1_cfg,
                    ctx.x_gathered_buf,
                    ctx.w1,
                    ctx.out_2m,
                    cu_seqlens_m=ctx.cu,
                    a_idx=None,
                    batch_idx_permute=bperm,
                    direct_fns=direct_fns,
                )
            _geglu_tanh_fwd(ctx.out_2m, scratch_slot="gated")

        base_fc1_us = _time_cuda_callable_us(_run_fc1_unfused_base, device=ctx.device)

    if selected_ok["dx2"] and selected_cfg["dx2"] is not None:
        dx2_cfg = selected_cfg["dx2"]
        w2_t = ctx.w2.transpose(1, 2)
        s_bench = torch.rand((ctx.total_rows,), device=ctx.device, dtype=torch.float32)

        def _run_dx2_unfused_base() -> None:
            if dx2_mode == "gather":
                _run_quack_direct_cached(
                    dx2_cfg,
                    ctx.x_tok,
                    w2_t,
                    ctx.out_m,
                    cu_seqlens_m=ctx.cu,
                    a_idx=ctx.tok_i32,
                    batch_idx_permute=bperm,
                    direct_fns=direct_fns,
                )
            else:
                torch.index_select(ctx.x_tok, 0, ctx.tok_long, out=ctx.x_gathered_buf)
                _run_quack_direct_cached(
                    dx2_cfg,
                    ctx.x_gathered_buf,
                    w2_t,
                    ctx.out_m,
                    cu_seqlens_m=ctx.cu,
                    a_idx=None,
                    batch_idx_permute=bperm,
                    direct_fns=direct_fns,
                )
            _geglu_tanh_bwd_ds_aprime(
                ctx.out_2m,
                ctx.out_m,
                s_bench,
                compute_ds=True,
                compute_aprime=True,
                dh_slot="dh",
                aprime_slot="a_prime",
            )

        base_dx2_us = _time_cuda_callable_us(_run_dx2_unfused_base, device=ctx.device)
    return base_fc1_us, base_dx2_us


def _benchmark_quack_gated_candidate(
    cand_fn: Callable[..., Any],
    cand_act: str,
    cand_concat: tuple[str, ...] | None,
    try_gather: bool,
    ctx: _QuackDirectBenchCtx,
    vm_bperm_ok: bool,
    g_errs: list[str],
) -> float | None:
    """Time one verified ``gemm_gated`` candidate against the realistic Gemma 4 benchmark fixture."""
    g_names, g_var = _inspect_fn_kwargs(cand_fn)
    g_bperm = g_var or "batch_idx_permute" in g_names

    def _run_gg() -> None:
        kw: dict[str, Any] = {
            "activation": cand_act,
            "store_preact": True,
            "cu_seqlens_m": ctx.cu,
        }
        if try_gather:
            a_use = ctx.x_tok
            kw["A_idx"] = ctx.tok_i32
        else:
            torch.index_select(ctx.x_tok, 0, ctx.tok_long, out=ctx.x_gathered_buf)
            a_use = ctx.x_gathered_buf
        if g_bperm and vm_bperm_ok:
            kw["batch_idx_permute"] = ctx.lpt
        if cand_concat is not None:
            kw["concat_layout"] = cand_concat
        cand_fn(a_use, ctx.w1, **kw)

    g_mode_lbl = "gather" if try_gather else "plain"
    try:
        return _time_cuda_callable_us(_run_gg, device=ctx.device)
    except Exception as exc:
        g_errs.append(f"gemm_gated(bench,{g_mode_lbl},{cand_act}): {type(exc).__name__}: {exc}")
        return None


def _arbitrate_quack_gated_epilogues(
    ctx: _QuackDirectBenchCtx,
    epi_bundle: Gemma4QuackEpilogueBundle | None,
    base_fc1_us: float | None,
    fc1_mode: str,
    dx2_mode: str,
    vm_bperm_ok: bool,
    tags: list[str],
) -> tuple[
    Callable[..., Any] | None,
    str,
    tuple[str, ...] | None,
    bool,
    bool,
    bool,
    Callable[..., Any] | None,
    tuple[str, ...] | None,
    bool,
    list[str],
]:
    """Probe and empirically arbitrate QuACK ``gemm_gated`` / ``gemm_dgated`` when custom epilogue did not win both."""
    gated_fn_ok: Callable[..., Any] | None = None
    gated_act = "geglu"
    gated_concat: tuple[str, ...] | None = None
    gated_interleaved = False
    gated_post_first = False
    gated_use_gather = fc1_mode == "gather"
    dgated_fn_ok: Callable[..., Any] | None = None
    dgated_concat: tuple[str, ...] | None = None
    dgated_use_gather = dx2_mode == "gather"
    g_errs: list[str] = []
    if epi_bundle is not None and epi_bundle.fwd_verified and epi_bundle.bwd_verified:
        return (
            gated_fn_ok,
            gated_act,
            gated_concat,
            gated_interleaved,
            gated_post_first,
            gated_use_gather,
            dgated_fn_ok,
            dgated_concat,
            dgated_use_gather,
            g_errs,
        )
    try:
        import quack.gemm_interface as _quack_gi  # noqa: PLC0415

        gg_fn = getattr(_quack_gi, "gemm_gated", None) or getattr(_quack_gi, "gemm_gated_tuned", None)
        gdg_fn = getattr(_quack_gi, "gemm_dgated", None) or getattr(_quack_gi, "gemm_dgated_tuned", None)
        if gg_fn is None:
            g_errs.append("quack.gemm_interface exposes no gemm_gated")
        if gg_fn is not None or gdg_fn is not None:
            probe_offs = _as_i32(torch.tensor([0, 16, 16, 48], device=ctx.device, dtype=torch.int32))
            probe_cu = _as_i32(torch.tensor([0, 0, 16, 16, 48], device=ctx.device, dtype=torch.int32))
            probe_lpt = (
                _as_i32(torch.tensor([3, 1, 0, 2], device=ctx.device, dtype=torch.int32)) if vm_bperm_ok else None
            )
            probe_tok = _as_i32(torch.arange(48, device=ctx.device, dtype=torch.int32) % 24)
            best_g_us: float | None = base_fc1_us
            if base_fc1_us is not None:
                for try_gather in (True, False):
                    (
                        cand_fn,
                        cand_act,
                        cand_concat,
                        cand_inter,
                        cand_post_first,
                        cand_dg,
                        cand_dg_concat,
                    ) = _probe_quack_gated_epilogue(
                        gg_fn,
                        gdg_fn,
                        device=ctx.device,
                        dtype=ctx.dtype,
                        cfg=None,
                        cu=probe_cu,
                        offs=probe_offs,
                        tok_idx=probe_tok,
                        lpt=probe_lpt,
                        use_gather_a=try_gather,
                        errors=g_errs,
                    )
                    if cand_fn is not None and (epi_bundle is None or not epi_bundle.fwd_verified):
                        gg_us = _benchmark_quack_gated_candidate(
                            cand_fn, cand_act, cand_concat, try_gather, ctx, vm_bperm_ok, g_errs
                        )
                        if gg_us is not None:
                            if best_g_us is not None and gg_us < best_g_us:
                                best_g_us = gg_us
                                gated_fn_ok = cand_fn
                                gated_act = cand_act
                                gated_concat = cand_concat
                                gated_interleaved = cand_inter
                                gated_post_first = cand_post_first
                                gated_use_gather = try_gather
                            else:
                                g_mode_lbl = "gather" if try_gather else "plain"
                                g_errs.append(
                                    f"gemm_gated({g_mode_lbl},{cand_act}): slower ({gg_us:.0f}us>={base_fc1_us:.0f}us)"
                                )
                    if (
                        cand_dg is not None
                        and dgated_fn_ok is None
                        and (epi_bundle is None or not epi_bundle.bwd_verified)
                    ):
                        dgated_fn_ok = cand_dg
                        dgated_concat = cand_dg_concat
                        dgated_use_gather = try_gather
                if gated_fn_ok is not None and best_g_us is not None:
                    g_mode = "gather" if gated_use_gather else "plain"
                    ilv = "ilv" if gated_interleaved else "cat"
                    tags.append(f"fc1_gated={g_mode}_{ilv}({best_g_us:.0f}us<{base_fc1_us:.0f}us)")
            else:
                g_errs.append("fc1 not on quack direct")
    except Exception as exc:
        g_errs.append(f"gemm_gated(init): {type(exc).__name__}: {exc}")
    return (
        gated_fn_ok,
        gated_act,
        gated_concat,
        gated_interleaved,
        gated_post_first,
        gated_use_gather,
        dgated_fn_ok,
        dgated_concat,
        dgated_use_gather,
        g_errs,
    )


def _select_quack_direct_caps(
    device: torch.device,
    dtype: torch.dtype,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    *,
    num_local_experts: int = 64,
    hidden_size: int = 2816,
    intermediate_size: int = 704,
    benchmark_cuda: bool = True,
) -> _QuackCaps:
    """Select the fastest verified SM90 2-WG ``_QuackTileConfig`` per Gemma 4 MoE GEMM shape via direct
    ``quack.gemm.gemm`` + ``run_gemm_plan`` (bypassing ``gemm_interface``'s ``pass_config=False``)."""
    override = _quack_config_override()
    if override == "grouped_mm":
        return _QuackCaps(probe_errors=("override=grouped_mm",))

    cap_major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 9
    if cap_major != 9:
        return _DISABLED_QUACK_CAPS
    gather_candidates, plain_candidates, vk_candidates = _resolve_quack_direct_candidate_pools(override)

    # Parity cache avoids re-verifying the same (cfg, family) across shapes.
    vm_parity_cache: dict[tuple[_QuackTileConfig, bool], tuple[bool, bool]] = {}
    vk_parity_cache: dict[tuple[_QuackTileConfig, bool], tuple[bool, bool, bool]] = {}
    # CPU tests use a tiny mock path; CUDA startup probes the actual Gemma hidden/intermediate widths.
    probe_num_local_experts = num_local_experts if device.type == "cuda" else 3
    probe_hidden_size = hidden_size if device.type == "cuda" else 128
    probe_intermediate_size = intermediate_size if device.type == "cuda" else 64

    def _check_vm(cfg: _QuackTileConfig, use_gather: bool) -> tuple[bool, bool]:
        k = (cfg, use_gather)
        res = vm_parity_cache.get(k)
        if res is None:
            res = _verify_quack_direct_varlen_m(
                cfg,
                direct_fns,
                device=device,
                dtype=dtype,
                use_gather_a=use_gather,
                num_local_experts=probe_num_local_experts,
                hidden_size=probe_hidden_size,
                intermediate_size=probe_intermediate_size,
            )
            vm_parity_cache[k] = res
        return res

    def _check_vk(cfg: _QuackTileConfig, is_dw2: bool) -> tuple[bool, bool, bool]:
        k = (cfg, is_dw2)
        res = vk_parity_cache.get(k)
        if res is None:
            res = _verify_quack_direct_varlen_k(
                cfg,
                direct_fns,
                device=device,
                dtype=dtype,
                is_dw2=is_dw2,
                num_local_experts=probe_num_local_experts,
                hidden_size=probe_hidden_size,
                intermediate_size=probe_intermediate_size,
            )
            vk_parity_cache[k] = res
        return res

    if not benchmark_cuda or device.type != "cuda" or len(plain_candidates) == 1:
        return _select_quack_direct_caps_single(
            plain_candidates[0],
            direct_fns,
            device=device,
            dtype=dtype,
            probe_num_local_experts=probe_num_local_experts,
            probe_hidden_size=probe_hidden_size,
            probe_intermediate_size=probe_intermediate_size,
            check_vm=_check_vm,
            check_vk=_check_vk,
        )

    ctx = _build_quack_direct_bench_ctx(device, dtype, num_local_experts, hidden_size, intermediate_size)
    selected_cfg: dict[str, _QuackTileConfig | None] = {}
    selected_ok: dict[str, bool] = {}
    selected_mode: dict[str, str] = {}
    tags: list[str] = []
    vm_bperm_ok = True

    for label, a_in, b_mat, out_buf, gather in (
        ("fc1", ctx.x_tok, ctx.w1, ctx.out_2m, True),
        ("fc2", ctx.a_m, ctx.w2, ctx.out_h, False),
        ("dx2", ctx.x_tok, ctx.w2.transpose(1, 2), ctx.out_m, True),
        ("dx1", ctx.dh_2m, ctx.w1.transpose(1, 2), ctx.out_h, False),
    ):
        if gather:
            chosen_cfg, chosen_mode, bp_ok, tag = _bench_quack_varlen_m_gather(
                label, a_in, b_mat, out_buf, ctx, gather_candidates, plain_candidates, direct_fns, _check_vm
            )
            selected_mode[label] = chosen_mode
        else:
            chosen_cfg, bp_ok, tag = _bench_quack_varlen_m_plain(
                label, a_in, b_mat, out_buf, ctx, plain_candidates, direct_fns, _check_vm
            )
        selected_cfg[label] = chosen_cfg
        selected_ok[label] = chosen_cfg is not None
        vm_bperm_ok = vm_bperm_ok and bp_ok
        tags.append(tag)

    selected_cfg_small_m = _tune_quack_varlen_m_small_m(
        ctx,
        selected_cfg,
        selected_ok,
        selected_mode,
        gather_candidates,
        plain_candidates,
        vm_bperm_ok,
        direct_fns,
        _check_vm,
        tags,
    )

    dw2_view_ok = False
    dw2_tbuf_ok = False
    zeros_empty_all = True
    any_vk_ok = False
    for label, is_dw2 in (("dw1", False), ("dw2", True)):
        chosen_vk, v_ok, ze, tag = _bench_quack_varlen_k_op(label, is_dw2, ctx, vk_candidates, direct_fns, _check_vk)
        selected_cfg[label] = chosen_vk
        selected_ok[label] = chosen_vk is not None
        tags.append(tag)
        if chosen_vk is not None:
            any_vk_ok = True
            zeros_empty_all = zeros_empty_all and ze
            if is_dw2:
                dw2_view_ok = v_ok
                dw2_tbuf_ok = not v_ok

    vk_lpt_ok = (
        _probe_quack_varlen_k_lpt(
            selected_cfg,
            selected_ok,
            dw2_view_ok,
            direct_fns,
            device=device,
            dtype=dtype,
            probe_num_local_experts=probe_num_local_experts,
            probe_hidden_size=probe_hidden_size,
            probe_intermediate_size=probe_intermediate_size,
        )
        if any_vk_ok
        else False
    )

    any_vm_ok = any(selected_ok[k] for k in ("fc1", "fc2", "dx2", "dx1"))
    if not (any_vm_ok or any_vk_ok):
        return _QuackCaps(
            probe_errors=("all 6 ops faster on F.grouped_mm",),
            bench_summary=" | ".join(tags),
        )

    fc1_mode = selected_mode.get("fc1", "gmm")
    dx2_mode = selected_mode.get("dx2", "gmm")
    base_fc1_us, base_dx2_us = _measure_quack_unfused_baselines(
        ctx, selected_cfg, selected_ok, fc1_mode, dx2_mode, vm_bperm_ok, direct_fns
    )
    epi_bundle = resolve_gemma4_quack_epilogue(
        device,
        dtype,
        num_experts=ctx.e_bench,
        hidden=ctx.h_bench,
        intermediate=ctx.m_bench,
        baseline_fc1_us=base_fc1_us,
        baseline_dx2_us=base_dx2_us,
    )
    if epi_bundle is not None and epi_bundle.summary:
        tags.append(epi_bundle.summary)

    (
        gated_fn_ok,
        gated_act,
        gated_concat,
        gated_interleaved,
        gated_post_first,
        gated_use_gather,
        dgated_fn_ok,
        dgated_concat,
        dgated_use_gather,
        g_errs,
    ) = _arbitrate_quack_gated_epilogues(ctx, epi_bundle, base_fc1_us, fc1_mode, dx2_mode, vm_bperm_ok, tags)

    return _QuackCaps(
        direct_fns=direct_fns,
        varlen_m_ok=any_vm_ok,
        varlen_m_gather_a_ok=(fc1_mode == "gather")
        or (dx2_mode == "gather")
        or (epi_bundle is not None and epi_bundle.fwd_fc1 is not None and epi_bundle.fwd_fc1.gate_op.use_gather_a)
        or (epi_bundle is not None and epi_bundle.bwd_dx2 is not None and epi_bundle.bwd_dx2.use_gather_a),
        varlen_k_gather_a_ok=any_vk_ok,
        varlen_k_dw2_view_ok=dw2_view_ok,
        varlen_k_dw2_tbuf_ok=dw2_tbuf_ok,
        varlen_k_plain_ok=False,
        supports_batch_permute=vm_bperm_ok,
        supports_varlen_k_bperm=vk_lpt_ok,
        zeros_empty_varlen_k=zeros_empty_all if any_vk_ok else False,
        cfg_fc1=selected_cfg["fc1"],
        cfg_fc2=selected_cfg["fc2"],
        cfg_dx2=selected_cfg["dx2"],
        cfg_dx1=selected_cfg["dx1"],
        cfg_fc1_small_m=selected_cfg_small_m.get("fc1"),
        cfg_fc2_small_m=selected_cfg_small_m.get("fc2"),
        cfg_dx2_small_m=selected_cfg_small_m.get("dx2"),
        cfg_dx1_small_m=selected_cfg_small_m.get("dx1"),
        cfg_dw1=selected_cfg["dw1"],
        cfg_dw2=selected_cfg["dw2"],
        use_quack_fc1=selected_ok["fc1"],
        use_quack_fc2=selected_ok["fc2"],
        use_quack_dx2=selected_ok["dx2"],
        use_quack_dx1=selected_ok["dx1"],
        use_quack_dw1=selected_ok["dw1"],
        use_quack_dw2=selected_ok["dw2"],
        mode_fc1=fc1_mode,
        mode_dx2=dx2_mode,
        gemm_gated_fn=gated_fn_ok,
        gemm_gated_activation=gated_act,
        gemm_gated_concat_layout=gated_concat,
        gemm_gated_preact_interleaved=gated_interleaved,
        gemm_gated_returns_post_first=gated_post_first,
        gemm_gated_use_gather=gated_use_gather,
        gemm_dgated_fn=dgated_fn_ok,
        gemm_dgated_concat_layout=dgated_concat,
        gemm_dgated_use_gather=dgated_use_gather,
        epilogue_bundle=epi_bundle,
        gated_probe_errors=tuple(dict.fromkeys(g_errs)),
        bench_summary=" | ".join(tags),
    )


def _grouped_mm_varlen_m_eager(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact CPU / fp64 grouped GEMM ``out[s:e] = mat_a[s:e] @ mat_b[g]``."""
    n_rows = mat_a.shape[0]
    n_out = mat_b.shape[-1]
    out = torch.empty((n_rows, n_out), device=mat_a.device, dtype=mat_a.dtype)
    if n_rows == 0:
        return out
    starts = 0
    for g, end in enumerate(offs.tolist()):
        if end > starts:
            out[starts:end] = mat_a[starts:end] @ mat_b[g]
        starts = end
    return out


def _grouped_mm_varlen_k_eager(mat_a_t: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact CPU / fp64 grouped GEMM ``out[g] = mat_a_t[:, s:e] @ mat_b[s:e, :]``."""
    num_groups = offs.shape[0]
    m_out = mat_a_t.shape[0]
    n_out = mat_b.shape[1]
    out = torch.zeros((num_groups, m_out, n_out), device=mat_a_t.device, dtype=mat_a_t.dtype)
    starts = 0
    for g, end in enumerate(offs.tolist()):
        if end > starts:
            out[g] = mat_a_t[:, starts:end] @ mat_b[starts:end, :]
        starts = end
    return out


def _invoke_quack_gemm(
    gemm_fn: Callable[..., Any] | None,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
    config: Any = None,
    has_config_kw: bool = False,
    has_tuned_kw: bool = False,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> None:
    if direct_fns is not None and isinstance(config, _QuackTileConfig):
        _run_quack_direct_cached(
            config,
            a,
            b,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            a_idx=a_idx,
            batch_idx_permute=batch_idx_permute,
            direct_fns=direct_fns,
        )
        return
    if gemm_fn is None:
        raise RuntimeError("QuACK gemm backend unavailable")
    kw: dict[str, Any] = {}
    if cu_seqlens_m is not None:
        kw["cu_seqlens_m"] = _as_i32(cu_seqlens_m)
    if cu_seqlens_k is not None:
        kw["cu_seqlens_k"] = _as_i32(cu_seqlens_k)
    if a_idx is not None:
        kw["A_idx"] = _as_i32(a_idx)
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = _as_i32(batch_idx_permute)
    if config is not None and has_config_kw:
        kw["config"] = config
        if has_tuned_kw:
            kw["tuned"] = False
    gemm_fn(a, b, out, **kw)


def _call_quack_m(
    gemm_fn: Callable[..., Any] | None,
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
    *,
    config: Any = None,
    has_config_kw: bool = False,
    has_tuned_kw: bool = False,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
    scratch_slot: str | None = None,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else a.shape[0]
    out = _scratch_tensor(a.device, scratch_slot, total_m, b.shape[-1], a.dtype)
    _invoke_quack_gemm(
        gemm_fn,
        a,
        b,
        out,
        cu_seqlens_m=cu_seqlens_m,
        a_idx=a_idx,
        batch_idx_permute=batch_idx_permute,
        config=config,
        has_config_kw=has_config_kw,
        has_tuned_kw=has_tuned_kw,
        direct_fns=direct_fns,
    )
    return out


def _cuda_time_ms(fn: Callable[[], Any], *, device: torch.device, warmup: int = 2, iters: int = 4) -> float:
    """Measure median GPU kernel time in ms on ``device`` during rank-local warmup (before any EP barrier)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _benchmark_quack_2wg_configs(
    *,
    gemm_fn: Callable[..., Any],
    device: torch.device,
    dtype: torch.dtype,
    has_config_kw: bool,
    has_tuned_kw: bool,
    supports_bperm: bool,
    varlen_m_ok: bool,
    varlen_m_gather_a_ok: bool,
    varlen_k_gather_a_ok: bool,
    varlen_k_dw2_view_ok: bool,
    varlen_k_dw2_tbuf_ok: bool,
    varlen_k_plain_ok: bool,
    m_configs: list[Any],
    k_configs: list[Any],
    pair_check_atol: float = _QUACK_PROBE_ATOL,
) -> tuple[dict[str, tuple[bool, Any]], str]:
    """Pruned SM90 2-warpgroup micro-selector comparing explicit 2-WG ``GemmConfig`` presets against ``F.grouped_mm``
    at Gemma 4 dimensions (``H=2816, M=704, 2M=1408``) with realistic 5x skew. Only configs passing 2-call parity
    and beating ``F.grouped_mm`` are selected."""
    num_experts = 16
    h_dim = 2816
    m_dim = 704
    two_m = 2 * m_dim
    # Skewed counts summing to 2048 rows (includes empty experts + 4x heavy experts matching Gemma 4 EP).
    raw_counts = [0, 384, 320, 256, 192, 160, 128, 128, 96, 96, 64, 64, 64, 48, 48, 0]
    offs = _as_i32(torch.tensor(raw_counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32))
    cu = _as_i32(F.pad(offs, (1, 0)))
    n_sorted = int(offs[-1].item())
    n_tokens = 512
    lpt = _build_lpt_permute(cu) if supports_bperm else None
    tok_i32 = _as_i32(torch.arange(n_sorted, device=device, dtype=torch.int32) % n_tokens)
    tok_long = tok_i32.long()

    gen = torch.Generator(device=device)
    gen.manual_seed(29)
    x_tok = torch.randn((n_tokens, h_dim), device=device, dtype=dtype, generator=gen) * 0.05
    x_tok_2 = torch.randn((n_tokens, h_dim), device=device, dtype=dtype, generator=gen) * 0.05
    a_m = torch.randn((n_sorted, m_dim), device=device, dtype=dtype, generator=gen) * 0.05
    a_m_2 = torch.randn((n_sorted, m_dim), device=device, dtype=dtype, generator=gen) * 0.05
    dh_2m = torch.randn((n_sorted, two_m), device=device, dtype=dtype, generator=gen) * 0.05
    dh_2m_2 = torch.randn((n_sorted, two_m), device=device, dtype=dtype, generator=gen) * 0.05
    w1 = torch.randn((num_experts, h_dim, two_m), device=device, dtype=dtype, generator=gen) * 0.05
    w2 = torch.randn((num_experts, m_dim, h_dim), device=device, dtype=dtype, generator=gen) * 0.05

    def _select_varlen_m(
        label: str,
        a0: torch.Tensor,
        a1: torch.Tensor,
        b: torch.Tensor,
        use_gather: bool,
    ) -> tuple[bool, Any, str]:
        if not varlen_m_ok:
            return False, None, f"{label}=torch"
        idx_arg = tok_i32 if (use_gather and varlen_m_gather_a_ok) else None
        if use_gather:
            ref0 = F.grouped_mm(a0.index_select(0, tok_long), b, offs=offs)
            ref1 = F.grouped_mm(a1.index_select(0, tok_long), b, offs=offs)
            torch_ms = _cuda_time_ms(lambda: F.grouped_mm(a0.index_select(0, tok_long), b, offs=offs), device=device)
        else:
            ref0 = F.grouped_mm(a0, b, offs=offs)
            ref1 = F.grouped_mm(a1, b, offs=offs)
            torch_ms = _cuda_time_ms(lambda: F.grouped_mm(a0, b, offs=offs), device=device)

        best_ms = torch_ms
        best_cfg: Any = None
        best_use_quack = False
        out_buf = torch.empty_like(ref0)
        candidates: list[Any] = [*m_configs, None] if has_config_kw else [None]
        for cfg in candidates:
            try:
                _invoke_quack_gemm(
                    gemm_fn,
                    a0,
                    b,
                    out_buf,
                    cu_seqlens_m=cu,
                    a_idx=idx_arg,
                    batch_idx_permute=lpt,
                    config=cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                if (
                    not torch.isfinite(out_buf).all()
                    or (out_buf.float() - ref0.float()).abs().max().item() > pair_check_atol
                ):
                    continue
                out_buf_2 = torch.empty_like(ref1)
                _invoke_quack_gemm(
                    gemm_fn,
                    a1,
                    b,
                    out_buf_2,
                    cu_seqlens_m=cu,
                    a_idx=idx_arg,
                    batch_idx_permute=lpt,
                    config=cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                if (
                    not torch.isfinite(out_buf_2).all()
                    or (out_buf_2.float() - ref1.float()).abs().max().item() > pair_check_atol
                ):
                    continue
                q_ms = _cuda_time_ms(
                    lambda _c=cfg: _invoke_quack_gemm(
                        gemm_fn,
                        a0,
                        b,
                        out_buf,
                        cu_seqlens_m=cu,
                        a_idx=idx_arg,
                        batch_idx_permute=lpt,
                        config=_c,
                        has_config_kw=has_config_kw,
                        has_tuned_kw=has_tuned_kw,
                    ),
                    device=device,
                )
                if q_ms < best_ms:
                    best_ms = q_ms
                    best_cfg = cfg
                    best_use_quack = True
            except Exception:
                continue
        tag = (
            f"{label}=quack{_format_cfg(best_cfg)}({best_ms:.2f}ms<torch:{torch_ms:.2f}ms)"
            if best_use_quack
            else f"{label}=torch({torch_ms:.2f}ms)"
        )
        return best_use_quack, best_cfg, tag

    def _select_varlen_k(
        label: str,
        *,
        is_dw2: bool,
    ) -> tuple[bool, Any, str]:
        can_gather = varlen_k_gather_a_ok and (not is_dw2 or varlen_k_dw2_view_ok or varlen_k_dw2_tbuf_ok)
        if not (can_gather or varlen_k_plain_ok):
            return False, None, f"{label}=torch"
        if is_dw2:
            ref0 = F.grouped_mm(a_m.T, x_tok.index_select(0, tok_long), offs=offs)
            ref1 = F.grouped_mm(a_m_2.T, x_tok_2.index_select(0, tok_long), offs=offs)
            torch_ms = _cuda_time_ms(
                lambda: F.grouped_mm(a_m.T, x_tok.index_select(0, tok_long), offs=offs), device=device
            )
        else:
            ref0 = F.grouped_mm(x_tok.index_select(0, tok_long).T, dh_2m, offs=offs)
            ref1 = F.grouped_mm(x_tok_2.index_select(0, tok_long).T, dh_2m_2, offs=offs)
            torch_ms = _cuda_time_ms(
                lambda: F.grouped_mm(x_tok.index_select(0, tok_long).T, dh_2m, offs=offs), device=device
            )

        best_ms = torch_ms
        best_cfg: Any = None
        best_use_quack = False
        candidates: list[Any] = [*k_configs, None] if has_config_kw else [None]

        def _run_k(cfg: Any, x_cur: torch.Tensor, b_cur: torch.Tensor) -> torch.Tensor:
            if is_dw2:
                if can_gather and varlen_k_dw2_view_ok:
                    dw = torch.zeros((num_experts, m_dim, h_dim), device=device, dtype=dtype)
                    _invoke_quack_gemm(
                        gemm_fn,
                        x_cur.T,
                        b_cur,
                        dw.transpose(1, 2),
                        cu_seqlens_k=cu,
                        a_idx=tok_i32,
                        batch_idx_permute=lpt,
                        config=cfg,
                        has_config_kw=has_config_kw,
                        has_tuned_kw=has_tuned_kw,
                    )
                    return dw
                if can_gather and varlen_k_dw2_tbuf_ok:
                    dwt = torch.zeros((num_experts, h_dim, m_dim), device=device, dtype=dtype)
                    _invoke_quack_gemm(
                        gemm_fn,
                        x_cur.T,
                        b_cur,
                        dwt,
                        cu_seqlens_k=cu,
                        a_idx=tok_i32,
                        batch_idx_permute=lpt,
                        config=cfg,
                        has_config_kw=has_config_kw,
                        has_tuned_kw=has_tuned_kw,
                    )
                    return dwt.transpose(1, 2).contiguous()
                dw = torch.zeros((num_experts, m_dim, h_dim), device=device, dtype=dtype)
                _invoke_quack_gemm(
                    gemm_fn,
                    b_cur.T,
                    x_cur.index_select(0, tok_long),
                    dw,
                    cu_seqlens_k=cu,
                    batch_idx_permute=lpt,
                    config=cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                return dw
            dw1 = torch.zeros((num_experts, h_dim, two_m), device=device, dtype=dtype)
            if can_gather:
                _invoke_quack_gemm(
                    gemm_fn,
                    x_cur.T,
                    b_cur,
                    dw1,
                    cu_seqlens_k=cu,
                    a_idx=tok_i32,
                    batch_idx_permute=lpt,
                    config=cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
            else:
                _invoke_quack_gemm(
                    gemm_fn,
                    x_cur.index_select(0, tok_long).T,
                    b_cur,
                    dw1,
                    cu_seqlens_k=cu,
                    batch_idx_permute=lpt,
                    config=cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
            return dw1

        for cfg in candidates:
            try:
                b0, b1 = (a_m, a_m_2) if is_dw2 else (dh_2m, dh_2m_2)
                got0 = _run_k(cfg, x_tok, b0)
                if (
                    not torch.isfinite(got0).all()
                    or (got0.float() - ref0.float()).abs().max().item() > pair_check_atol
                ):
                    continue
                got1 = _run_k(cfg, x_tok_2, b1)
                if (
                    not torch.isfinite(got1).all()
                    or (got1.float() - ref1.float()).abs().max().item() > pair_check_atol
                ):
                    continue
                q_ms = _cuda_time_ms(lambda _c=cfg, _b=b0: _run_k(_c, x_tok, _b), device=device)
                if q_ms < best_ms:
                    best_ms = q_ms
                    best_cfg = cfg
                    best_use_quack = True
            except Exception:
                continue
        tag = (
            f"{label}=quack{_format_cfg(best_cfg)}({best_ms:.2f}ms<torch:{torch_ms:.2f}ms)"
            if best_use_quack
            else f"{label}=torch({torch_ms:.2f}ms)"
        )
        return best_use_quack, best_cfg, tag

    results: dict[str, tuple[bool, Any]] = {}
    tags: list[str] = []
    for key, a0, a1, b_mat, gather in (
        ("fc1", x_tok, x_tok_2, w1, True),
        ("fc2", a_m, a_m_2, w2, False),
        ("dx2", x_tok, x_tok_2, w2.transpose(1, 2), True),
        ("dx1", dh_2m, dh_2m_2, w1.transpose(1, 2), False),
    ):
        use_q, cfg, tag = _select_varlen_m(key, a0, a1, b_mat, gather)
        results[key] = (use_q, cfg)
        tags.append(tag)
    for key, is_dw2 in (("dw1", False), ("dw2", True)):
        use_q, cfg, tag = _select_varlen_k(key, is_dw2=is_dw2)
        results[key] = (use_q, cfg)
        tags.append(tag)
    return results, " | ".join(tags)


def _discover_quack_geglu_activations() -> tuple[str, ...]:
    """Discover candidate gated tanh-GeGLU activation names from installed ``quack`` gated tables only (never unary
    ``act_fn_map`` entries like ``gelu_tanh_approx``). Real table entries are tried first, followed by standard
    tanh-GeGLU aliases so custom builds and probes continue to resolve cleanly."""
    fallback = ("geglu_tanh", "gelu_tanh_glu", "gelu_tanh_gated", "geglu")
    discovered: list[str] = []
    for mod_name in ("quack.activation", "quack.gemm_act", "quack.gemm_interface"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in ("gate_fn_map", "dgate_fn_map", "GATED_ACTIVATIONS"):
            table = getattr(mod, attr, None)
            if isinstance(table, (dict, set, frozenset, tuple, list)):
                for item in table:
                    if isinstance(item, str):
                        low = item.lower()
                        if ("geglu" in low or ("gelu" in low and ("glu" in low or "gated" in low))) and (
                            item not in discovered
                        ):
                            discovered.append(item)
    ordered: list[str] = []
    if discovered:
        for cand in discovered:
            if "tanh" in cand.lower() and cand not in ordered:
                ordered.append(cand)
        for cand in discovered:
            if cand not in ordered:
                ordered.append(cand)
    for cand in fallback:
        if cand not in ordered:
            ordered.append(cand)
    return tuple(ordered)


def _unpack_gated_pre_post(
    res: Any,
    ref_pre_shape: tuple[int, ...],
    ref_post_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """Detect both ``(preact, postact)`` and ``(postact, preact)`` return orders by tensor shape."""
    if not isinstance(res, tuple) or len(res) < 2:
        return None
    r0, r1 = res[0], res[1]
    if not isinstance(r0, torch.Tensor) or not isinstance(r1, torch.Tensor):
        return None
    s0, s1 = tuple(r0.shape), tuple(r1.shape)
    if s0 == ref_pre_shape and s1 == ref_post_shape:
        return r0, r1, False
    if s0 == ref_post_shape and s1 == ref_pre_shape:
        return r1, r0, True
    return None


def _build_gated_probe_kwargs(
    *,
    act_name: str,
    cu: torch.Tensor,
    tok_idx: torch.Tensor,
    lpt: torch.Tensor | None,
    use_gather_a: bool,
    has_bperm: bool,
    concat_layout: tuple[str, ...] | None,
    cfg: Any,
    has_cfg: bool,
    has_tuned: bool,
) -> dict[str, Any]:
    """Assemble keyword arguments for one ``gemm_gated`` probe call."""
    kw: dict[str, Any] = {
        "activation": act_name,
        "store_preact": True,
        "cu_seqlens_m": _as_i32(cu),
    }
    if use_gather_a:
        kw["A_idx"] = _as_i32(tok_idx)
    if has_bperm and lpt is not None:
        kw["batch_idx_permute"] = _as_i32(lpt)
    if concat_layout is not None:
        kw["concat_layout"] = concat_layout
    if cfg is not None and has_cfg:
        kw["config"] = cfg
        if has_tuned:
            kw["tuned"] = False
    return kw


def _check_single_gated_probe_call(
    gemm_gated_fn: Callable[..., Any],
    a_in: torch.Tensor,
    w1_in: torch.Tensor,
    tok_long: torch.Tensor,
    offs: torch.Tensor,
    kw: dict[str, Any],
    use_gather_a: bool,
    tag: str,
    errors: list[str],
) -> tuple[torch.Tensor, bool, bool] | None:
    """Verify one ``gemm_gated`` probe call and return ``(pre_out, cur_interleaved, cur_post_first)``."""
    a_ref = a_in.index_select(0, tok_long) if use_gather_a else a_in
    ref_pre = _grouped_mm_varlen_m_eager(a_ref, w1_in, offs)
    ref_post = _geglu_tanh_fwd(ref_pre)
    res = gemm_gated_fn(a_in, w1_in, **kw)
    unpacked = _unpack_gated_pre_post(res, tuple(ref_pre.shape), tuple(ref_post.shape))
    if unpacked is None:
        got_desc = (
            tuple(tuple(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__ for x in res[:2])
            if isinstance(res, tuple)
            else type(res).__name__
        )
        errors.append(
            f"{tag}: shape mismatch got={got_desc} vs pre={tuple(ref_pre.shape)} post={tuple(ref_post.shape)}"
        )
        return None
    pre_out, post_out, cur_post_first = unpacked
    if not torch.isfinite(post_out).all() or not torch.isfinite(pre_out).all():
        errors.append(f"{tag}: non-finite output")
        return None
    post_diff = (post_out.float() - ref_post.float()).abs().max().item()
    if post_diff > _QUACK_PROBE_ATOL:
        errors.append(f"{tag}: post_out max_diff={post_diff:.4g} > {_QUACK_PROBE_ATOL}")
        return None
    # Check whether pre_out matches concatenated [gate, up] or interleaved [g0, u0, ...].
    diff_concat = (pre_out.float() - ref_pre.float()).abs().max().item()
    if diff_concat <= _QUACK_PROBE_ATOL:
        return pre_out, False, cur_post_first
    uninterleaved = torch.cat((pre_out[..., ::2], pre_out[..., 1::2]), dim=-1)
    diff_inter = (uninterleaved.float() - ref_pre.float()).abs().max().item()
    if diff_inter <= _QUACK_PROBE_ATOL:
        return pre_out, True, cur_post_first
    errors.append(f"{tag}: pre_out mismatch (cat={diff_concat:.4g}, ilv={diff_inter:.4g})")
    return None


def _check_gated_tanh_discrimination(
    gemm_gated_fn: Callable[..., Any],
    a_disc: torch.Tensor,
    w1_disc: torch.Tensor,
    ref_pre_disc: torch.Tensor,
    ref_post_tanh_disc: torch.Tensor,
    ref_post_erf_disc: torch.Tensor,
    kw: dict[str, Any],
    tag: str,
    errors: list[str],
) -> bool:
    """Strictly verify tanh-approximate GeGLU (rejecting exact-erf GeGLU)."""
    disc_res = gemm_gated_fn(a_disc, w1_disc, **kw)
    disc_unpacked = _unpack_gated_pre_post(disc_res, tuple(ref_pre_disc.shape), tuple(ref_post_tanh_disc.shape))
    if disc_unpacked is None:
        errors.append(f"{tag}: tanh-check shape mismatch")
        return False
    _, post_disc, _ = disc_unpacked
    diff_tanh = (post_disc.float() - ref_post_tanh_disc.float()).abs().max().item()
    diff_erf = (post_disc.float() - ref_post_erf_disc.float()).abs().max().item()
    if not torch.isfinite(post_disc).all() or diff_tanh > 1e-2 or (diff_erf < diff_tanh * 0.5 and diff_tanh > 2e-3):
        errors.append(f"{tag}: non-tanh GeGLU mismatch (diff_tanh={diff_tanh:.4g}, diff_erf={diff_erf:.4g})")
        return False
    return True


def _probe_single_gated_config(
    gemm_gated_fn: Callable[..., Any],
    *,
    act_name: str,
    concat_layout: tuple[str, ...] | None,
    a_pair: list[torch.Tensor],
    w1_pair: list[torch.Tensor],
    a_disc: torch.Tensor,
    w1_disc: torch.Tensor,
    ref_pre_disc: torch.Tensor,
    ref_post_tanh_disc: torch.Tensor,
    ref_post_erf_disc: torch.Tensor,
    cu: torch.Tensor,
    offs: torch.Tensor,
    tok_idx: torch.Tensor,
    tok_long: torch.Tensor,
    lpt: torch.Tensor | None,
    use_gather_a: bool,
    has_bperm: bool,
    cfg: Any,
    has_cfg: bool,
    has_tuned: bool,
    errors: list[str],
) -> tuple[bool, bool, list[torch.Tensor]] | None:
    """Run 2-call parity + tanh discrimination for one ``(act_name, concat_layout)`` candidate."""
    tag = f"gemm_gated(act={act_name},concat={concat_layout},gather={use_gather_a})"
    try:
        interleaved_flag: bool | None = None
        post_first_flag: bool | None = None
        pre_pair: list[torch.Tensor] = []
        for i in (0, 1):
            kw = _build_gated_probe_kwargs(
                act_name=act_name,
                cu=cu,
                tok_idx=tok_idx,
                lpt=lpt,
                use_gather_a=use_gather_a,
                has_bperm=has_bperm,
                concat_layout=concat_layout,
                cfg=cfg,
                has_cfg=has_cfg,
                has_tuned=has_tuned,
            )
            checked = _check_single_gated_probe_call(
                gemm_gated_fn, a_pair[i], w1_pair[i], tok_long, offs, kw, use_gather_a, tag, errors
            )
            if checked is None:
                return None
            pre_out, cur_interleaved, cur_post_first = checked
            if interleaved_flag is None:
                interleaved_flag = cur_interleaved
            elif interleaved_flag != cur_interleaved:
                errors.append(f"{tag}: inconsistent preact layout across calls")
                return None
            if post_first_flag is None:
                post_first_flag = cur_post_first
            elif post_first_flag != cur_post_first:
                errors.append(f"{tag}: inconsistent return order across calls")
                return None
            pre_pair.append(pre_out)

        if interleaved_flag is None or post_first_flag is None:
            return None
        disc_kw = _build_gated_probe_kwargs(
            act_name=act_name,
            cu=cu,
            tok_idx=tok_idx,
            lpt=lpt,
            use_gather_a=use_gather_a,
            has_bperm=has_bperm,
            concat_layout=concat_layout,
            cfg=cfg,
            has_cfg=has_cfg,
            has_tuned=has_tuned,
        )
        if not _check_gated_tanh_discrimination(
            gemm_gated_fn, a_disc, w1_disc, ref_pre_disc, ref_post_tanh_disc, ref_post_erf_disc, disc_kw, tag, errors
        ):
            return None
        return interleaved_flag, post_first_flag, pre_pair
    except Exception as exc:
        errors.append(f"{tag}: {type(exc).__name__}: {exc}")
        return None


def _check_single_dgated_probe_call(
    gemm_dgated_fn: Callable[..., Any],
    do_in: torch.Tensor,
    w2t_in: torch.Tensor,
    pre_in: torch.Tensor,
    s_in: torch.Tensor,
    *,
    matched_act: str,
    matched_interleaved: bool,
    dg_layout: tuple[str, ...] | None,
    cu: torch.Tensor,
    offs: torch.Tensor,
    tok_idx: torch.Tensor,
    tok_long: torch.Tensor,
    lpt: torch.Tensor | None,
    use_gather_a: bool,
    dg_has_bperm: bool,
    dg_tag: str,
    errors: list[str],
) -> bool:
    """Verify one ``gemm_dgated`` call reproduces all three SonicMoE adjoint outputs within tolerance."""
    do_ref = do_in.index_select(0, tok_long) if use_gather_a else do_in
    da_ref = _grouped_mm_varlen_m_eager(do_ref, w2t_in, offs)
    dh_ref, ds_ref, ap_ref = _geglu_tanh_bwd_ds_aprime(
        pre_in,
        da_ref,
        s_in,
        compute_ds=True,
        compute_aprime=True,
        preact_interleaved=matched_interleaved,
    )
    dg_kw: dict[str, Any] = {
        "activation": matched_act,
        "cu_seqlens_m": _as_i32(cu),
        "colvec_scale": s_in,
        "colvec_reduce": True,
    }
    if use_gather_a:
        dg_kw["A_idx"] = _as_i32(tok_idx)
    if dg_has_bperm and lpt is not None:
        dg_kw["batch_idx_permute"] = _as_i32(lpt)
    if dg_layout is not None:
        dg_kw["concat_layout"] = dg_layout
    dg_res = gemm_dgated_fn(do_in, w2t_in, pre_in, **dg_kw)
    if not isinstance(dg_res, tuple) or len(dg_res) < 3:
        errors.append(f"{dg_tag}: unexpected return type")
        return False
    dh_got, ap_got, ds_got = dg_res[0], dg_res[1], dg_res[2]
    shapes_ok = (
        isinstance(dh_got, torch.Tensor)
        and isinstance(ap_got, torch.Tensor)
        and isinstance(ds_got, torch.Tensor)
        and tuple(dh_got.shape) == tuple(dh_ref.shape)
        and tuple(ap_got.shape) == tuple(ap_ref.shape)
        and tuple(ds_got.reshape(-1).shape) == tuple(ds_ref.shape)
    )
    if not shapes_ok:
        errors.append(f"{dg_tag}: adjoint parity/shape mismatch")
        return False
    values_ok = (
        torch.isfinite(dh_got).all()
        and torch.isfinite(ap_got).all()
        and torch.isfinite(ds_got).all()
        and (dh_got.float() - dh_ref.float()).abs().max().item() <= _QUACK_PROBE_ATOL
        and (ap_got.float() - ap_ref.float()).abs().max().item() <= _QUACK_PROBE_ATOL
        and (ds_got.reshape(-1).float() - ds_ref.float()).abs().max().item() <= _QUACK_PROBE_ATOL
    )
    if not values_ok:
        errors.append(f"{dg_tag}: adjoint parity/shape mismatch")
        return False
    return True


def _probe_quack_dgated_backward(
    gemm_dgated_fn: Callable[..., Any] | None,
    *,
    matched_act: str,
    matched_interleaved: bool,
    matched_pre_pair: list[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    gen: torch.Generator,
    n_tok: int,
    k_dim: int,
    m_dim: int,
    num_e: int,
    cu: torch.Tensor,
    offs: torch.Tensor,
    tok_idx: torch.Tensor,
    tok_long: torch.Tensor,
    lpt: torch.Tensor | None,
    use_gather_a: bool,
    errors: list[str],
) -> tuple[Callable[..., Any] | None, tuple[str, ...] | None]:
    """Probe optional backward ``gemm_dgated`` against all three SonicMoE adjoint outputs across 2 calls."""
    if gemm_dgated_fn is None or len(matched_pre_pair) != 2:
        return None, None
    dg_names, dg_var_kw = _inspect_fn_kwargs(gemm_dgated_fn)
    has_dg_scale = dg_var_kw or ("colvec_scale" in dg_names and "colvec_reduce" in dg_names)
    if not has_dg_scale:
        errors.append("gemm_dgated: missing colvec_scale/colvec_reduce")
        return None, None
    dg_has_concat = dg_var_kw or "concat_layout" in dg_names
    dg_has_bperm = dg_var_kw or "batch_idx_permute" in dg_names
    dg_layouts: list[tuple[str, ...] | None] = [("D",), ("C", "D"), None] if dg_has_concat else [None]
    do_pair = [
        torch.randn((n_tok if use_gather_a else 48, k_dim), device=device, dtype=dtype, generator=gen) * 0.1
        for _ in range(2)
    ]
    w2t_pair = [torch.randn((num_e, k_dim, m_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
    s_pair = [torch.rand((48,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.1 for _ in range(2)]
    for dg_layout in dg_layouts:
        dg_tag = f"gemm_dgated(act={matched_act},concat={dg_layout})"
        try:
            ok_dg = all(
                _check_single_dgated_probe_call(
                    gemm_dgated_fn,
                    do_pair[i],
                    w2t_pair[i],
                    matched_pre_pair[i],
                    s_pair[i],
                    matched_act=matched_act,
                    matched_interleaved=matched_interleaved,
                    dg_layout=dg_layout,
                    cu=cu,
                    offs=offs,
                    tok_idx=tok_idx,
                    tok_long=tok_long,
                    lpt=lpt,
                    use_gather_a=use_gather_a,
                    dg_has_bperm=dg_has_bperm,
                    dg_tag=dg_tag,
                    errors=errors,
                )
                for i in (0, 1)
            )
            if ok_dg:
                return gemm_dgated_fn, dg_layout
        except Exception as exc:
            errors.append(f"{dg_tag}: {type(exc).__name__}: {exc}")
    return None, None


def _probe_quack_gated_epilogue(
    gemm_gated_fn: Callable[..., Any] | None,
    gemm_dgated_fn: Callable[..., Any] | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cfg: Any,
    cu: torch.Tensor,
    offs: torch.Tensor,
    tok_idx: torch.Tensor,
    lpt: torch.Tensor | None,
    use_gather_a: bool,
    errors: list[str],
    activation_candidates: tuple[str, ...] | None = None,
) -> tuple[
    Callable[..., Any] | None,
    str,
    tuple[str, ...] | None,
    bool,
    bool,
    Callable[..., Any] | None,
    tuple[str, ...] | None,
]:
    """Probe ``quack.gemm_interface.gemm_gated`` (tanh-GeGLU, ``store_preact=True``) and optional ``gemm_dgated``
    against Gemma 4's concatenated ``[gate, up]`` weight layout with 2-call distinct-buffer parity and an exact
    tanh-vs-erf discrimination check.

    Auto-detects both tuple return orders (``(preact, postact)`` and ``(postact, preact)``) and both ``preact``
    layouts (concatenated ``[gate, up]`` and interleaved ``[g0, u0, ...]``). Rejects exact-erf GeGLU strictly.
    """
    if gemm_gated_fn is None:
        return None, "geglu", None, False, False, None, None
    g_names, g_var_kw = _inspect_fn_kwargs(gemm_gated_fn)
    has_concat = g_var_kw or "concat_layout" in g_names
    has_store_preact = g_var_kw or "store_preact" in g_names
    has_cfg = g_var_kw or "config" in g_names
    has_tuned = g_var_kw or "tuned" in g_names
    has_bperm = g_var_kw or "batch_idx_permute" in g_names
    if not has_store_preact:
        errors.append("gemm_gated: missing store_preact")
        return None, "geglu", None, False, False, None, None

    gen = torch.Generator(device=device)
    gen.manual_seed(41)
    n_tok, k_dim, m_dim, num_e = 24, 128, 64, 4
    two_m = 2 * m_dim
    tok_long = tok_idx.long()
    a_pair = [
        torch.randn((n_tok if use_gather_a else 48, k_dim), device=device, dtype=dtype, generator=gen) * 0.1
        for _ in range(2)
    ]
    w1_pair = [torch.randn((num_e, k_dim, two_m), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]

    # Deterministic exact-dot-product matrix distinguishing gelu_tanh(-2.6875)*64 (-0.5898) from gelu_erf (-0.6172).
    a_disc = torch.zeros_like(a_pair[0])
    a_disc[:, 0] = 1.0
    w1_disc = torch.zeros_like(w1_pair[0])
    w1_disc[:, 0, :m_dim] = -2.6875
    w1_disc[:, 0, m_dim:] = 64.0
    a_disc_ref = a_disc.index_select(0, tok_long) if use_gather_a else a_disc
    ref_pre_disc = _grouped_mm_varlen_m_eager(a_disc_ref, w1_disc, offs)
    ref_post_tanh_disc = _geglu_tanh_fwd(ref_pre_disc)
    ref_post_erf_disc = (
        F.gelu(ref_pre_disc[..., :m_dim].float(), approximate="none") * ref_pre_disc[..., m_dim:].float()
    ).to(dtype)

    act_candidates = (
        activation_candidates if activation_candidates is not None else _discover_quack_geglu_activations()
    )
    # Test concat_layout=("B",) first (QuACK's native adapter for concatenated [gate, up] weights), then ("B", "out"), None.
    layout_candidates: list[tuple[str, ...] | None] = [("B",), ("B", "out"), None] if has_concat else [None]
    matched_act: str | None = None
    matched_concat: tuple[str, ...] | None = None
    matched_interleaved: bool | None = None
    matched_post_first = False
    matched_pre_pair: list[torch.Tensor] = []

    for act_name in act_candidates:
        for concat_layout in layout_candidates:
            matched = _probe_single_gated_config(
                gemm_gated_fn,
                act_name=act_name,
                concat_layout=concat_layout,
                a_pair=a_pair,
                w1_pair=w1_pair,
                a_disc=a_disc,
                w1_disc=w1_disc,
                ref_pre_disc=ref_pre_disc,
                ref_post_tanh_disc=ref_post_tanh_disc,
                ref_post_erf_disc=ref_post_erf_disc,
                cu=cu,
                offs=offs,
                tok_idx=tok_idx,
                tok_long=tok_long,
                lpt=lpt,
                use_gather_a=use_gather_a,
                has_bperm=has_bperm,
                cfg=cfg,
                has_cfg=has_cfg,
                has_tuned=has_tuned,
                errors=errors,
            )
            if matched is not None:
                matched_interleaved, matched_post_first, matched_pre_pair = matched
                matched_act = act_name
                matched_concat = concat_layout
                break
        if matched_act is not None:
            break

    if matched_act is None or matched_interleaved is None:
        return None, "geglu", None, False, False, None, None

    dgated_ok, dgated_concat = _probe_quack_dgated_backward(
        gemm_dgated_fn,
        matched_act=matched_act,
        matched_interleaved=matched_interleaved,
        matched_pre_pair=matched_pre_pair,
        device=device,
        dtype=dtype,
        gen=gen,
        n_tok=n_tok,
        k_dim=k_dim,
        m_dim=m_dim,
        num_e=num_e,
        cu=cu,
        offs=offs,
        tok_idx=tok_idx,
        tok_long=tok_long,
        lpt=lpt,
        use_gather_a=use_gather_a,
        errors=errors,
    )

    return (
        gemm_gated_fn,
        matched_act,
        matched_concat,
        bool(matched_interleaved),
        bool(matched_post_first),
        dgated_ok,
        dgated_concat,
    )


def _probe_quack_fn(
    gemm_fn: Callable[..., Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    gemm_config_cls: Any = None,
    gemm_gated_fn: Callable[..., Any] | None = None,
    gemm_dgated_fn: Callable[..., Any] | None = None,
    benchmark_cuda: bool = True,
) -> _QuackCaps:
    """Run a live numerical + 2-call distinct-buffer + empty-expert probe against ``gemm_fn``.

    Handles both explicit-signature ``quack.gemm_interface.gemm(..., config=GemmConfig, tuned=False)`` and
    ``(*args, **kwargs)`` wrapped functions like ``gemm_tuned`` (never rejecting based on ``inspect.signature``).
    Every sub-capability is verified independently; on CUDA, selects the fastest verified SM90 2-warpgroup
    ``GemmConfig`` preset beating ``F.grouped_mm`` per GEMM shape.
    """
    params, has_var_kw = _inspect_fn_kwargs(gemm_fn)
    if not has_var_kw and ("cu_seqlens_m" not in params or "cu_seqlens_k" not in params):
        return _QuackCaps(probe_errors=("missing cu_seqlens_m/cu_seqlens_k parameters",))
    has_a_idx = has_var_kw or ("A_idx" in params)
    has_bperm = has_var_kw or ("batch_idx_permute" in params)
    has_config_kw = has_var_kw or ("config" in params)
    has_tuned_kw = has_var_kw or ("tuned" in params)

    m_configs = _build_sm90_configs(gemm_config_cls, _SM90_VARLEN_M_PRESETS) if has_config_kw else []
    k_configs = _build_sm90_configs(gemm_config_cls, _SM90_VARLEN_K_PRESETS) if has_config_kw else []

    # Probe layout includes TWO empty experts (g=0 and g=2) plus non-uniform counts (g=1: 16, g=3: 32)
    # and dimensions divisible by 128/64 (matching Gemma 4 H=2816, M=704, 2M=1408).
    num_experts = 4
    n_tokens = 24
    k_dim = 128
    n_dim = 64
    offs = _as_i32(torch.tensor([0, 16, 16, 48], device=device, dtype=torch.int32))
    cu = _as_i32(torch.tensor([0, 0, 16, 16, 48], device=device, dtype=torch.int32))
    lpt = _as_i32(torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32))
    tok_idx = _as_i32(torch.arange(48, device=device, dtype=torch.int32) % n_tokens)
    tok_idx_long = tok_idx.long()

    gen = torch.Generator(device=device)
    gen.manual_seed(17)
    errors: list[str] = []

    def _pair_check(label: str, call_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]]) -> bool:
        try:
            for call_id in (0, 1):
                got, ref = call_fn(call_id)
                if not torch.isfinite(got).all():
                    errors.append(f"{label}[call={call_id}]: non-finite output")
                    return False
                diff = (got.float() - ref.float()).abs().max().item()
                if diff > _QUACK_PROBE_ATOL:
                    errors.append(f"{label}[call={call_id}]: max_abs_diff={diff:.4g} > {_QUACK_PROBE_ATOL}")
                    return False
            return True
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            return False

    # Pre-allocate two distinct buffer sets per probe so call 1 cannot share addresses with call 0.
    a_seq = [torch.randn((48, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
    a_tok = [torch.randn((n_tokens, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
    b_std = [
        torch.randn((num_experts, k_dim, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
    ]
    b_t_base = [
        torch.randn((num_experts, n_dim, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
    ]
    b_k = [torch.randn((48, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]

    # Pick the first valid varlen_m config for structural capability probing (2-WG presets first, then None).
    probe_m_cfg: Any = None
    for cand in (*m_configs, None):
        if _pair_check(
            f"varlen_m_init({_format_cfg(cand)})",
            lambda i, _c=cand: (
                _call_quack_m(
                    gemm_fn,
                    a_seq[i],
                    b_std[i],
                    cu,
                    None,
                    None,
                    config=_c,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
            ),
        ):
            probe_m_cfg = cand
            break

    probe_k_cfg: Any = k_configs[0] if k_configs else None

    # 1. Probe batch_idx_permute support alongside plain varlen_m (both contiguous and transposed B).
    supports_bperm = False
    if has_bperm:
        supports_bperm = _pair_check(
            "varlen_m+bperm",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_seq[i],
                    b_std[i],
                    cu,
                    None,
                    lpt,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
            ),
        ) and _pair_check(
            "varlen_m+bperm+B_T",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_seq[i],
                    b_t_base[i].transpose(1, 2),
                    cu,
                    None,
                    lpt,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
            ),
        )
    perm_arg = lpt if supports_bperm else None

    varlen_m_ok = supports_bperm or (
        _pair_check(
            "varlen_m",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_seq[i],
                    b_std[i],
                    cu,
                    None,
                    None,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
            ),
        )
        and _pair_check(
            "varlen_m+B_T",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_seq[i],
                    b_t_base[i].transpose(1, 2),
                    cu,
                    None,
                    None,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
            ),
        )
    )

    # 2. Probe varlen_m + A_idx (used for fc1_fwd and fc2_dX, both contiguous B and transposed B).
    varlen_m_gather_a_ok = False
    if has_a_idx and varlen_m_ok:
        varlen_m_gather_a_ok = _pair_check(
            "varlen_m+A_idx",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_tok[i],
                    b_std[i],
                    cu,
                    tok_idx,
                    perm_arg,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_tok[i].index_select(0, tok_idx_long), b_std[i], offs),
            ),
        ) and _pair_check(
            "varlen_m+A_idx+B_T",
            lambda i: (
                _call_quack_m(
                    gemm_fn,
                    a_tok[i],
                    b_t_base[i].transpose(1, 2),
                    cu,
                    tok_idx,
                    perm_arg,
                    config=probe_m_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                ),
                _grouped_mm_varlen_m_eager(a_tok[i].index_select(0, tok_idx_long), b_t_base[i].transpose(1, 2), offs),
            ),
        )

    # 3. Probe varlen_k empty-group zeroing and A_idx gather for fc1_dW & fc2_dW.
    zeros_empty_varlen_k = False
    varlen_k_gather_a_ok = False
    varlen_k_dw2_view_ok = False
    varlen_k_dw2_tbuf_ok = False
    varlen_k_plain_ok = False

    if has_a_idx:
        for cand_k in (*k_configs, None):

            def _test_vk_gather(i: int, *, prefill_zero: bool, _c: Any = cand_k) -> tuple[torch.Tensor, torch.Tensor]:
                out = (
                    torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    if prefill_zero
                    else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
                )
                _invoke_quack_gemm(
                    gemm_fn,
                    a_tok[i].T,
                    b_k[i],
                    out,
                    cu_seqlens_k=cu,
                    a_idx=tok_idx,
                    batch_idx_permute=perm_arg,
                    config=_c,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                ref = _grouped_mm_varlen_k_eager(a_tok[i].index_select(0, tok_idx_long).T, b_k[i], offs)
                return out, ref

            if _pair_check(
                f"varlen_k+A_idx(unzeroed,{_format_cfg(cand_k)})", lambda i: _test_vk_gather(i, prefill_zero=False)
            ):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = True
                probe_k_cfg = cand_k
                break
            if _pair_check(
                f"varlen_k+A_idx(zeroed,{_format_cfg(cand_k)})", lambda i: _test_vk_gather(i, prefill_zero=True)
            ):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = False
                probe_k_cfg = cand_k
                break

        if varlen_k_gather_a_ok:

            def _test_dw2_view(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                dw2 = torch.zeros((num_experts, n_dim, k_dim), device=device, dtype=dtype)
                _invoke_quack_gemm(
                    gemm_fn,
                    a_tok[i].T,
                    b_k[i],
                    dw2.transpose(1, 2),
                    cu_seqlens_k=cu,
                    a_idx=tok_idx,
                    batch_idx_permute=perm_arg,
                    config=probe_k_cfg,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                return dw2, ref

            varlen_k_dw2_view_ok = _pair_check("varlen_k+dW2_view", _test_dw2_view)
            if not varlen_k_dw2_view_ok:

                def _test_dw2_tbuf(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                    dw2_t = torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    _invoke_quack_gemm(
                        gemm_fn,
                        a_tok[i].T,
                        b_k[i],
                        dw2_t,
                        cu_seqlens_k=cu,
                        a_idx=tok_idx,
                        batch_idx_permute=perm_arg,
                        config=probe_k_cfg,
                        has_config_kw=has_config_kw,
                        has_tuned_kw=has_tuned_kw,
                    )
                    ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                    return dw2_t.transpose(1, 2).contiguous(), ref

                varlen_k_dw2_tbuf_ok = _pair_check("varlen_k+dW2_tbuf", _test_dw2_tbuf)

    if not varlen_k_gather_a_ok:
        for cand_k in (*k_configs, None):

            def _test_vk_plain(i: int, *, prefill_zero: bool, _c: Any = cand_k) -> tuple[torch.Tensor, torch.Tensor]:
                out = (
                    torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    if prefill_zero
                    else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
                )
                _invoke_quack_gemm(
                    gemm_fn,
                    a_seq[i].T,
                    b_k[i],
                    out,
                    cu_seqlens_k=cu,
                    batch_idx_permute=perm_arg,
                    config=_c,
                    has_config_kw=has_config_kw,
                    has_tuned_kw=has_tuned_kw,
                )
                ref = _grouped_mm_varlen_k_eager(a_seq[i].T, b_k[i], offs)
                return out, ref

            if _pair_check(
                f"varlen_k_plain(unzeroed,{_format_cfg(cand_k)})", lambda i: _test_vk_plain(i, prefill_zero=False)
            ):
                varlen_k_plain_ok = True
                zeros_empty_varlen_k = True
                probe_k_cfg = cand_k
                break
            if _pair_check(
                f"varlen_k_plain(zeroed,{_format_cfg(cand_k)})", lambda i: _test_vk_plain(i, prefill_zero=True)
            ):
                varlen_k_plain_ok = True
                zeros_empty_varlen_k = False
                probe_k_cfg = cand_k
                break

    if not (varlen_m_ok or varlen_k_gather_a_ok or varlen_k_plain_ok):
        return _QuackCaps(probe_errors=tuple(errors))

    # 4. On CUDA, run the pruned ~15ms SM90 2-warpgroup micro-selector at Gemma 4 dimensions vs F.grouped_mm.
    selected: dict[str, tuple[bool, Any]] = {
        "fc1": (varlen_m_ok, probe_m_cfg),
        "fc2": (varlen_m_ok, probe_m_cfg),
        "dx2": (varlen_m_ok, probe_m_cfg),
        "dx1": (varlen_m_ok, probe_m_cfg),
        "dw1": (varlen_k_gather_a_ok or varlen_k_plain_ok, probe_k_cfg),
        "dw2": (
            (varlen_k_gather_a_ok and (varlen_k_dw2_view_ok or varlen_k_dw2_tbuf_ok)) or varlen_k_plain_ok,
            probe_k_cfg,
        ),
    }
    bench_summary = ""
    if benchmark_cuda and device.type == "cuda":
        selected, bench_summary = _benchmark_quack_2wg_configs(
            gemm_fn=gemm_fn,
            device=device,
            dtype=dtype,
            has_config_kw=has_config_kw,
            has_tuned_kw=has_tuned_kw,
            supports_bperm=supports_bperm,
            varlen_m_ok=varlen_m_ok,
            varlen_m_gather_a_ok=varlen_m_gather_a_ok,
            varlen_k_gather_a_ok=varlen_k_gather_a_ok,
            varlen_k_dw2_view_ok=varlen_k_dw2_view_ok,
            varlen_k_dw2_tbuf_ok=varlen_k_dw2_tbuf_ok,
            varlen_k_plain_ok=varlen_k_plain_ok,
            m_configs=m_configs,
            k_configs=k_configs,
        )

    # 5. Optional fused WGMMA GeGLU epilogue probe (accepts both concatenated and interleaved preact).
    gated_errors: list[str] = []
    (
        gated_fn_ok,
        gated_act,
        gated_concat,
        gated_interleaved,
        gated_post_first,
        dgated_fn_ok,
        dgated_concat,
    ) = _probe_quack_gated_epilogue(
        gemm_gated_fn,
        gemm_dgated_fn,
        device=device,
        dtype=dtype,
        cfg=selected["fc1"][1],
        cu=cu,
        offs=offs,
        tok_idx=tok_idx,
        lpt=perm_arg,
        use_gather_a=varlen_m_gather_a_ok,
        errors=gated_errors,
    )
    errors.extend(gated_errors)

    return _QuackCaps(
        gemm_fn=gemm_fn,
        varlen_m_ok=varlen_m_ok,
        varlen_m_gather_a_ok=varlen_m_gather_a_ok,
        varlen_k_gather_a_ok=varlen_k_gather_a_ok,
        varlen_k_dw2_view_ok=varlen_k_dw2_view_ok,
        varlen_k_dw2_tbuf_ok=varlen_k_dw2_tbuf_ok,
        varlen_k_plain_ok=varlen_k_plain_ok,
        supports_batch_permute=supports_bperm,
        zeros_empty_varlen_k=zeros_empty_varlen_k,
        probe_errors=tuple(errors),
        has_config_kw=has_config_kw,
        has_tuned_kw=has_tuned_kw,
        cfg_fc1=selected["fc1"][1],
        cfg_fc2=selected["fc2"][1],
        cfg_dx2=selected["dx2"][1],
        cfg_dx1=selected["dx1"][1],
        cfg_dw1=selected["dw1"][1],
        cfg_dw2=selected["dw2"][1],
        use_quack_fc1=selected["fc1"][0],
        use_quack_fc2=selected["fc2"][0],
        use_quack_dx2=selected["dx2"][0],
        use_quack_dx1=selected["dx1"][0],
        use_quack_dw1=selected["dw1"][0],
        use_quack_dw2=selected["dw2"][0],
        gemm_gated_fn=gated_fn_ok,
        gemm_gated_cfg=selected["fc1"][1],
        gemm_gated_activation=gated_act,
        gemm_gated_concat_layout=gated_concat,
        gemm_gated_preact_interleaved=gated_interleaved,
        gemm_gated_returns_post_first=gated_post_first,
        gemm_gated_use_gather=varlen_m_gather_a_ok,
        gemm_dgated_fn=dgated_fn_ok,
        gemm_dgated_cfg=selected["dx2"][1],
        gemm_dgated_concat_layout=dgated_concat,
        gemm_dgated_use_gather=varlen_m_gather_a_ok,
        gated_probe_errors=tuple(dict.fromkeys(gated_errors)),
        bench_summary=bench_summary,
    )


def _get_quack_caps(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_local_experts: int = 64,
    hidden_size: int = 2816,
    intermediate_size: int = 704,
) -> _QuackCaps:
    """Return cached QuACK capabilities for ``(device, dtype)``, probing once on SM90 CUDA.

    Prefers direct ``quack.gemm.gemm`` + ``quack.gemm.run_gemm_plan`` (bypassing ``gemm_interface``'s
    ``pass_config=False`` and dynamic-shape plan cache misses) and falls back to ``gemm_interface`` if absent.
    """
    if not sonic_quack_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return _DISABLED_QUACK_CAPS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype)
    cached = _quack_caps_cache.get(key)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(idx)
        if major != 9:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        direct_fns = _load_quack_direct()
        if direct_fns is not None:
            caps = _select_quack_direct_caps(
                device,
                dtype,
                direct_fns,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                benchmark_cuda=True,
            )
            if idx == 0:
                if caps.any_quack_enabled:
                    gated_tag = (
                        f"True(act={caps.gemm_gated_activation},post_first={caps.gemm_gated_returns_post_first},"
                        f"ilv={caps.gemm_gated_preact_interleaved})"
                        if caps.gemm_gated_fn is not None
                        else (
                            f"False[{'; '.join(caps.gated_probe_errors[:3])}]" if caps.gated_probe_errors else "False"
                        )
                    )
                    logger.info(
                        "Gemma4 SonicMoE QuACK direct 2-WG active (gather_a_m=%s, gather_a_k=%s, "
                        "dw2_view=%s, vm_lpt=%s, vk_lpt=%s, zeros_empty=%s, gated=%s, dgated=%s | %s)",
                        caps.varlen_m_gather_a_ok,
                        caps.varlen_k_gather_a_ok,
                        caps.varlen_k_dw2_view_ok,
                        caps.supports_batch_permute,
                        caps.supports_varlen_k_bperm,
                        caps.zeros_empty_varlen_k,
                        gated_tag,
                        caps.gemm_dgated_fn is not None,
                        caps.bench_summary or "no-bench",
                    )
                else:
                    logger.info(
                        "Gemma4 SonicMoE QuACK direct benchmarked -> staying on F.grouped_mm (%s | %s)",
                        "; ".join(caps.probe_errors[:4]) or "slower",
                        caps.bench_summary or "no-bench",
                    )
            _quack_caps_cache[key] = caps
            return caps

        import quack.gemm_interface as quack_gi  # noqa: PLC0415 - optional SM90+ kernel dep

        gemm_fn = getattr(quack_gi, "gemm", None) or getattr(quack_gi, "gemm_tuned", None)
        gemm_gated_fn = getattr(quack_gi, "gemm_gated", None) or getattr(quack_gi, "gemm_gated_tuned", None)
        gemm_dgated_fn = getattr(quack_gi, "gemm_dgated", None) or getattr(quack_gi, "gemm_dgated_tuned", None)
        gemm_config_cls = None
        try:
            from quack.gemm_config import GemmConfig  # noqa: PLC0415 - optional SM90+ kernel dep

            gemm_config_cls = GemmConfig
        except Exception:
            gemm_config_cls = None

        if gemm_fn is None:
            caps = _QuackCaps(probe_errors=("quack.gemm_interface exposes neither gemm nor gemm_tuned",))
        else:
            caps = _probe_quack_fn(
                gemm_fn,
                device=device,
                dtype=dtype,
                gemm_config_cls=gemm_config_cls,
                gemm_gated_fn=gemm_gated_fn,
                gemm_dgated_fn=gemm_dgated_fn,
                benchmark_cuda=True,
            )
        if idx == 0:
            if caps.active:
                gated_tag = (
                    f"True(act={caps.gemm_gated_activation},post_first={caps.gemm_gated_returns_post_first},"
                    f"ilv={caps.gemm_gated_preact_interleaved})"
                    if caps.gemm_gated_fn is not None
                    else (f"False[{'; '.join(caps.gated_probe_errors[:2])}]" if caps.gated_probe_errors else "False")
                )
                logger.info(
                    "Gemma4 SonicMoE QuACK 2-WG active (varlen_m=%s, gather_a_m=%s, gather_a_k=%s, "
                    "dw2_view=%s, bperm=%s, gated=%s | %s)",
                    caps.varlen_m_ok,
                    caps.varlen_m_gather_a_ok,
                    caps.varlen_k_gather_a_ok,
                    caps.varlen_k_dw2_view_ok,
                    caps.supports_batch_permute,
                    gated_tag,
                    caps.bench_summary or "no-bench",
                )
            else:
                logger.warning(
                    "Gemma4 SonicMoE QuACK disabled (falling back to F.grouped_mm): %s",
                    "; ".join(caps.probe_errors[:4]) or "unknown probe failure",
                )
    except Exception as exc:
        if idx == 0:
            logger.warning("Gemma4 SonicMoE QuACK unavailable (falling back to F.grouped_mm): %s", exc)
        caps = _DISABLED_QUACK_CAPS
    _quack_caps_cache[key] = caps
    return caps


def _build_lpt_permute(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Longest-Processing-Time expert order ``[E] int32`` computed strictly on-device (zero H2D copy) so the heaviest
    experts schedule first across Hopper SMs."""
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    return _as_i32(torch.argsort(counts, descending=True))


def _alloc_varlen_k_out(
    shape: tuple[int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    need_zero: bool,
    recv_counts: tuple[int, ...] | None,
) -> torch.Tensor:
    """Allocate ``varlen_k`` output buffer, using sparse empty-expert zeroing when ``recv_counts`` is known."""
    if not need_zero:
        return torch.empty(shape, device=device, dtype=dtype)
    if recv_counts is not None:
        out = torch.empty(shape, device=device, dtype=dtype)
        for e_idx, cnt in enumerate(recv_counts):
            if cnt == 0:
                out[e_idx].zero_()
        return out
    return torch.zeros(shape, device=device, dtype=dtype)


def _gather_rows_scratch(
    src: torch.Tensor,
    idx_long: torch.Tensor | None,
    idx_i32: torch.Tensor | None,
    *,
    scratch_slot: str,
) -> torch.Tensor:
    """Gather rows ``src[idx]`` directly into a reusable 256-row bucketed scratch buffer (zero allocator split)."""
    idx = idx_long if idx_long is not None else (idx_i32.long() if idx_i32 is not None else None)
    if idx is None:
        return src
    n_rows = int(idx.shape[0])
    cols = int(src.shape[-1])
    if n_rows == 0:
        return torch.empty((0, cols), device=src.device, dtype=src.dtype)
    buf = _scratch_tensor(src.device, scratch_slot, n_rows, cols, src.dtype)
    torch.index_select(src, 0, idx, out=buf)
    return buf


_QUACK_SMALL_M_ROWS_PER_EXPERT = 64


def _select_varlen_m_cfg(
    caps: _QuackCaps,
    op_kind: str,
    *,
    total_m: int,
    num_experts: int,
) -> tuple[bool, Any]:
    """Select ``(use_quack, config)`` for a varlen-M op, routing ``total_m <= 64 * E_local`` to small-M tiles."""
    cfg_map = {
        "fc1": (caps.use_quack_fc1, caps.cfg_fc1, caps.cfg_fc1_small_m),
        "fc2": (caps.use_quack_fc2, caps.cfg_fc2, caps.cfg_fc2_small_m),
        "dx2": (caps.use_quack_dx2, caps.cfg_dx2, caps.cfg_dx2_small_m),
        "dx1": (caps.use_quack_dx1, caps.cfg_dx1, caps.cfg_dx1_small_m),
    }
    op_quack_ok, op_cfg, op_cfg_small_m = cfg_map.get(op_kind, (True, caps.cfg_fc1, caps.cfg_fc1_small_m))
    if op_cfg_small_m is not None and num_experts > 0 and total_m <= _QUACK_SMALL_M_ROWS_PER_EXPERT * num_experts:
        return op_quack_ok, op_cfg_small_m
    return op_quack_ok, op_cfg


def _varlen_m_gemm(
    a_tokens_or_sorted: torch.Tensor,
    b_weights: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None = None,
    sorted_token_idx_i32: torch.Tensor | None = None,
    op_kind: str = "fc1",
    scratch_slot: str | None = None,
    use_fp8_dgrad: bool = False,
) -> torch.Tensor:
    """Grouped GEMM ``(A_eff) @ B`` using 3-way arbitration (QuACK gather / scratch+QuACK plain / F.grouped_mm)."""
    if use_fp8_dgrad:
        return sm90_fp8_grouped_mm(
            a_tokens_or_sorted, b_weights.transpose(1, 2), offs, indices=sorted_token_idx_i32, transpose=True
        )
    is_gather_op = sorted_token_idx is not None or sorted_token_idx_i32 is not None
    if sorted_token_idx_i32 is not None:
        total_m = int(sorted_token_idx_i32.shape[0])
    elif sorted_token_idx is not None:
        total_m = int(sorted_token_idx.shape[0])
    else:
        total_m = int(a_tokens_or_sorted.shape[0])
    op_quack_ok, op_cfg = _select_varlen_m_cfg(
        caps,
        op_kind,
        total_m=total_m,
        num_experts=int(offs.shape[0]),
    )
    if is_gather_op:
        mode = caps.effective_vm_mode(op_kind)
        if (
            mode == "gather"
            and op_quack_ok
            and caps.varlen_m_gather_a_ok
            and caps.active
            and cu_seqlens is not None
            and sorted_token_idx_i32 is not None
        ):
            a_c = a_tokens_or_sorted if a_tokens_or_sorted.stride(-1) == 1 else a_tokens_or_sorted.contiguous()
            return _call_quack_m(
                caps.gemm_fn,
                a_c,
                b_weights,
                cu_seqlens,
                sorted_token_idx_i32,
                lpt_perm if caps.supports_batch_permute else None,
                config=op_cfg,
                has_config_kw=caps.has_config_kw,
                has_tuned_kw=caps.has_tuned_kw,
                direct_fns=caps.direct_fns,
                scratch_slot=scratch_slot,
            )
        gathered = _gather_rows_scratch(
            a_tokens_or_sorted,
            sorted_token_idx,
            sorted_token_idx_i32,
            scratch_slot="gather_a",
        )
        if mode == "plain" and op_quack_ok and caps.varlen_m_ok and caps.active and cu_seqlens is not None:
            return _call_quack_m(
                caps.gemm_fn,
                gathered,
                b_weights,
                cu_seqlens,
                None,
                lpt_perm if caps.supports_batch_permute else None,
                config=op_cfg,
                has_config_kw=caps.has_config_kw,
                has_tuned_kw=caps.has_tuned_kw,
                direct_fns=caps.direct_fns,
                scratch_slot=scratch_slot,
            )
        if gathered.is_cuda:
            return F.grouped_mm(gathered, b_weights, offs=offs)
        return _grouped_mm_varlen_m_eager(gathered, b_weights, offs)

    if op_quack_ok and caps.varlen_m_ok and caps.active and cu_seqlens is not None:
        a_c = a_tokens_or_sorted if a_tokens_or_sorted.stride(-1) == 1 else a_tokens_or_sorted.contiguous()
        return _call_quack_m(
            caps.gemm_fn,
            a_c,
            b_weights,
            cu_seqlens,
            None,
            lpt_perm if caps.supports_batch_permute else None,
            config=op_cfg,
            has_config_kw=caps.has_config_kw,
            has_tuned_kw=caps.has_tuned_kw,
            direct_fns=caps.direct_fns,
            scratch_slot=scratch_slot,
        )
    if a_tokens_or_sorted.is_cuda:
        return F.grouped_mm(a_tokens_or_sorted, b_weights, offs=offs)
    return _grouped_mm_varlen_m_eager(a_tokens_or_sorted, b_weights, offs)


def _varlen_m_fc1_geglu(
    recv_x: torch.Tensor,
    w1_c: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None,
    sorted_token_idx_i32: torch.Tensor | None,
    valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute ``(gate_up, gated, gate_up_interleaved)`` for ``fc1 -> GeGLU``, fusing into ``quack.gemm_gated`` when
    verified and empirically faster (handling both concatenated and interleaved ``preact`` with zero reorder copy)."""
    if (
        caps.epilogue_bundle is not None
        and caps.epilogue_bundle.fwd_fc1 is not None
        and cu_seqlens is not None
        and (w1_c.shape[-1] // 2) * w1_c.element_size() % 16 == 0
        and recv_x.shape[-1] * recv_x.element_size() % 16 == 0
        and (not caps.epilogue_bundle.fwd_fc1.gate_op.use_gather_a or sorted_token_idx_i32 is not None)
    ):
        use_g = caps.epilogue_bundle.fwd_fc1.gate_op.use_gather_a
        if use_g:
            a_in = recv_x
            idx_arg = sorted_token_idx_i32
            n_sorted = int(sorted_token_idx_i32.shape[0]) if sorted_token_idx_i32 is not None else int(recv_x.shape[0])
        else:
            a_in = _gather_rows_scratch(recv_x, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
            idx_arg = None
            n_sorted = int(a_in.shape[0])
        gated_buf = _scratch_tensor(recv_x.device, "gated", n_sorted, w1_c.shape[-1] // 2, recv_x.dtype)
        gate_up, gated = run_gemma4_fc1_geglu_epilogue(
            caps.epilogue_bundle.fwd_fc1,
            a_in,
            w1_c,
            cu_seqlens,
            idx_arg,
            preact_out=None,
            postact_out=gated_buf,
        )
        return gate_up, gated, False

    if caps.use_quack_fc1 and caps.gemm_gated_fn is not None and cu_seqlens is not None:
        use_g = caps.gemm_gated_use_gather and sorted_token_idx_i32 is not None
        a_in = (
            (recv_x if recv_x.stride(-1) == 1 else recv_x.contiguous())
            if use_g
            else _gather_rows_scratch(recv_x, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
        )
        kw: dict[str, Any] = {
            "activation": caps.gemm_gated_activation,
            "store_preact": True,
            "cu_seqlens_m": _as_i32(cu_seqlens),
        }
        if use_g and sorted_token_idx_i32 is not None:
            kw["A_idx"] = _as_i32(sorted_token_idx_i32)
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        if caps.gemm_gated_concat_layout is not None:
            kw["concat_layout"] = caps.gemm_gated_concat_layout
        if caps.gemm_gated_cfg is not None and caps.has_config_kw:
            kw["config"] = caps.gemm_gated_cfg
            if caps.has_tuned_kw:
                kw["tuned"] = False
        res0, res1 = caps.gemm_gated_fn(a_in, w1_c, **kw)[:2]
        if caps.gemm_gated_returns_post_first:
            gated, gate_up = res0, res1
        else:
            gate_up, gated = res0, res1
        return gate_up, gated, bool(caps.gemm_gated_preact_interleaved)

    gate_up = _varlen_m_gemm(
        recv_x,
        w1_c,
        offs,
        cu_seqlens,
        lpt_perm,
        caps,
        sorted_token_idx=sorted_token_idx,
        sorted_token_idx_i32=sorted_token_idx_i32,
        op_kind="fc1",
        scratch_slot=None,  # Saved for backward across layers — never allocate from scratch arena!
    )
    gated = _geglu_tanh_fwd(gate_up, scratch_slot="gated", valid_rows=valid_rows)
    return gate_up, gated, False


def _expert_projections(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None,
    sorted_token_idx_i32: torch.Tensor | None,
    valid_rows: torch.Tensor | None = None,
    fp8_projections: tuple[bool, bool],
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    use_fp8_fc1, use_fp8_fc2 = fp8_projections
    if use_fp8_fc1:
        gate_up = sm90_fp8_grouped_mm(x, w1, offs, indices=sorted_token_idx_i32)
        if use_fp8_fc2:
            return gate_up, sm90_fp8_grouped_mm(gate_up, w2, offs, geglu=True), False
        gated = _geglu_tanh_fwd(gate_up, scratch_slot="gated")
        interleaved = False
    else:
        gate_up, gated, interleaved = _varlen_m_fc1_geglu(
            x,
            w1,
            offs,
            cu_seqlens,
            lpt_perm,
            caps,
            sorted_token_idx=sorted_token_idx,
            sorted_token_idx_i32=sorted_token_idx_i32,
            valid_rows=valid_rows,
        )
    down = _varlen_m_gemm(gated, w2, offs, cu_seqlens, lpt_perm, caps, op_kind="fc2", scratch_slot="down_out")
    return gate_up, down, interleaved


def _varlen_m_dx2_dgeglu(
    d_o: torch.Tensor,
    w2_c: torch.Tensor,
    gate_up: torch.Tensor,
    sorted_weights: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None,
    sorted_token_idx_i32: torch.Tensor | None,
    compute_ds: bool,
    compute_aprime: bool,
    preact_interleaved: bool,
    valid_rows: torch.Tensor | None = None,
    use_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dH, ds, A_prime)`` for ``fc2_dX -> SonicMoE adjoint dGeGLU``, fusing into ``quack.gemm_dgated``
    when verified, else running QuACK ``dx2`` + interleaved-aware ``_geglu_tanh_bwd_ds_aprime``."""
    if (
        not use_fp8
        and not preact_interleaved
        and caps.epilogue_bundle is not None
        and caps.epilogue_bundle.bwd_dx2 is not None
        and cu_seqlens is not None
        and (gate_up.shape[-1] // 2) * gate_up.element_size() % 16 == 0
        and d_o.shape[-1] * d_o.element_size() % 16 == 0
        and (not caps.epilogue_bundle.bwd_dx2.use_gather_a or sorted_token_idx_i32 is not None)
    ):
        use_g = caps.epilogue_bundle.bwd_dx2.use_gather_a
        if use_g:
            a_in = d_o
            idx_arg = sorted_token_idx_i32
        else:
            a_in = _gather_rows_scratch(d_o, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
            idx_arg = None
        n_sorted = int(gate_up.shape[0])
        two_m = int(gate_up.shape[-1])
        width = two_m // 2
        dh_buf = _scratch_tensor(d_o.device, "dh", n_sorted, two_m, gate_up.dtype)
        ap_buf = _scratch_tensor(d_o.device, "a_prime", n_sorted, width, gate_up.dtype)
        dh, ds_out, ap_out = run_gemma4_dx2_dgeglu_epilogue(
            caps.epilogue_bundle.bwd_dx2,
            a_in,
            w2_c,
            gate_up,
            sorted_weights,
            cu_seqlens,
            idx_arg,
            dh_out=dh_buf,
            a_prime_out=ap_buf,
        )
        ds = ds_out if compute_ds else None
        a_prime = ap_out if compute_aprime else None
        return dh, ds, a_prime

    if (
        not use_fp8
        and preact_interleaved == caps.gemm_gated_preact_interleaved
        and caps.use_quack_dx2
        and caps.gemm_dgated_fn is not None
        and cu_seqlens is not None
    ):
        use_g = caps.gemm_dgated_use_gather and sorted_token_idx_i32 is not None
        a_in = (
            (d_o if d_o.stride(-1) == 1 else d_o.contiguous())
            if use_g
            else _gather_rows_scratch(d_o, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
        )
        s_in = (
            sorted_weights
            if (sorted_weights.dtype == torch.float32 and sorted_weights.is_contiguous())
            else sorted_weights.to(torch.float32).contiguous()
        )
        kw: dict[str, Any] = {
            "activation": caps.gemm_gated_activation,
            "cu_seqlens_m": _as_i32(cu_seqlens),
            "colvec_scale": s_in,
            "colvec_reduce": True,
        }
        if use_g and sorted_token_idx_i32 is not None:
            kw["A_idx"] = _as_i32(sorted_token_idx_i32)
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        if caps.gemm_dgated_concat_layout is not None:
            kw["concat_layout"] = caps.gemm_dgated_concat_layout
        dh, a_prime_out, ds_out = caps.gemm_dgated_fn(a_in, w2_c.transpose(1, 2), gate_up, **kw)[:3]
        ds = ds_out.reshape(-1) if compute_ds else None
        a_prime = a_prime_out if compute_aprime else None
        return dh, ds, a_prime

    da_tilde = _varlen_m_gemm(
        d_o,
        w2_c.transpose(1, 2),
        offs,
        cu_seqlens,
        lpt_perm,
        caps,
        sorted_token_idx=sorted_token_idx,
        sorted_token_idx_i32=sorted_token_idx_i32,
        op_kind="dx2",
        scratch_slot="da_tilde",
        use_fp8_dgrad=use_fp8,
    )
    dh, ds, a_prime = _geglu_tanh_bwd_ds_aprime(
        gate_up,
        da_tilde,
        sorted_weights,
        compute_ds=compute_ds,
        compute_aprime=compute_aprime,
        dh_slot="dh",
        aprime_slot="a_prime",
        preact_interleaved=preact_interleaved,
        valid_rows=valid_rows,
    )
    del da_tilde
    return dh, ds, a_prime


def _varlen_k_dw1(
    recv_x: torch.Tensor,
    dh: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None,
    sorted_token_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Compute ``dW1[e] = X[tok(e)]^T @ dH[e]`` of shape ``[E, H, 2M]``."""
    num_experts = offs.shape[0]
    h_dim = recv_x.shape[-1]
    two_m = dh.shape[-1]
    need_zero = may_have_empty and not caps.zeros_empty_varlen_k
    vk_perm = (
        lpt_perm
        if (caps.supports_varlen_k_bperm if caps.direct_fns is not None else caps.supports_batch_permute)
        else None
    )
    if (
        caps.use_quack_dw1
        and caps.varlen_k_gather_a_ok
        and caps.active
        and cu_seqlens is not None
        and sorted_token_idx_i32 is not None
    ):
        x_c = recv_x.contiguous() if recv_x.stride(-1) != 1 else recv_x
        out = _alloc_varlen_k_out(
            (num_experts, h_dim, two_m),
            device=recv_x.device,
            dtype=recv_x.dtype,
            need_zero=need_zero,
            recv_counts=recv_counts,
        )
        _invoke_quack_gemm(
            caps.gemm_fn,
            x_c.T,
            dh,
            out,
            cu_seqlens_k=cu_seqlens,
            a_idx=sorted_token_idx_i32,
            batch_idx_permute=vk_perm,
            config=caps.cfg_dw1,
            has_config_kw=caps.has_config_kw,
            has_tuned_kw=caps.has_tuned_kw,
            direct_fns=caps.direct_fns,
        )
        return out

    x_sorted = _gather_rows_scratch(recv_x, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
    if caps.use_quack_dw1 and caps.varlen_k_plain_ok and caps.active and cu_seqlens is not None:
        out = _alloc_varlen_k_out(
            (num_experts, h_dim, two_m),
            device=recv_x.device,
            dtype=recv_x.dtype,
            need_zero=need_zero,
            recv_counts=recv_counts,
        )
        _invoke_quack_gemm(
            caps.gemm_fn,
            x_sorted.T,
            dh,
            out,
            cu_seqlens_k=cu_seqlens,
            batch_idx_permute=vk_perm,
            config=caps.cfg_dw1,
            has_config_kw=caps.has_config_kw,
            has_tuned_kw=caps.has_tuned_kw,
            direct_fns=caps.direct_fns,
        )
        return out
    if recv_x.is_cuda:
        return F.grouped_mm(x_sorted.T, dh, offs=offs)
    return _grouped_mm_varlen_k_eager(x_sorted.T, dh, offs)


def _varlen_k_dw2(
    a_prime: torch.Tensor,
    d_out: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None,
    sorted_token_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Compute ``dW2[e] = (A'_e)^T @ dO[tok(e)]`` of shape ``[E, M, H]``."""
    num_experts = offs.shape[0]
    m_dim = a_prime.shape[-1]
    h_dim = d_out.shape[-1]
    need_zero = may_have_empty and not caps.zeros_empty_varlen_k
    vk_perm = (
        lpt_perm
        if (caps.supports_varlen_k_bperm if caps.direct_fns is not None else caps.supports_batch_permute)
        else None
    )
    if (
        caps.use_quack_dw2
        and caps.varlen_k_gather_a_ok
        and (caps.varlen_k_dw2_view_ok or caps.varlen_k_dw2_tbuf_ok)
        and caps.active
        and cu_seqlens is not None
        and sorted_token_idx_i32 is not None
    ):
        do_c = d_out.contiguous() if d_out.stride(-1) != 1 else d_out
        if caps.varlen_k_dw2_view_ok:
            dw2 = _alloc_varlen_k_out(
                (num_experts, m_dim, h_dim),
                device=d_out.device,
                dtype=d_out.dtype,
                need_zero=need_zero,
                recv_counts=recv_counts,
            )
            _invoke_quack_gemm(
                caps.gemm_fn,
                do_c.T,
                a_prime,
                dw2.transpose(1, 2),
                cu_seqlens_k=cu_seqlens,
                a_idx=sorted_token_idx_i32,
                batch_idx_permute=vk_perm,
                config=caps.cfg_dw2,
                has_config_kw=caps.has_config_kw,
                has_tuned_kw=caps.has_tuned_kw,
                direct_fns=caps.direct_fns,
            )
            return dw2
        dw2_t = _alloc_varlen_k_out(
            (num_experts, h_dim, m_dim),
            device=d_out.device,
            dtype=d_out.dtype,
            need_zero=need_zero,
            recv_counts=recv_counts,
        )
        _invoke_quack_gemm(
            caps.gemm_fn,
            do_c.T,
            a_prime,
            dw2_t,
            cu_seqlens_k=cu_seqlens,
            a_idx=sorted_token_idx_i32,
            batch_idx_permute=vk_perm,
            config=caps.cfg_dw2,
            has_config_kw=caps.has_config_kw,
            has_tuned_kw=caps.has_tuned_kw,
            direct_fns=caps.direct_fns,
        )
        return dw2_t.transpose(1, 2).contiguous()

    do_sorted = _gather_rows_scratch(d_out, sorted_token_idx, sorted_token_idx_i32, scratch_slot="gather_a")
    if caps.use_quack_dw2 and caps.varlen_k_plain_ok and caps.active and cu_seqlens is not None:
        dw2 = _alloc_varlen_k_out(
            (num_experts, m_dim, h_dim),
            device=d_out.device,
            dtype=d_out.dtype,
            need_zero=need_zero,
            recv_counts=recv_counts,
        )
        _invoke_quack_gemm(
            caps.gemm_fn,
            a_prime.T,
            do_sorted,
            dw2,
            cu_seqlens_k=cu_seqlens,
            batch_idx_permute=vk_perm,
            config=caps.cfg_dw2,
            has_config_kw=caps.has_config_kw,
            has_tuned_kw=caps.has_tuned_kw,
            direct_fns=caps.direct_fns,
        )
        return dw2
    if d_out.is_cuda:
        return F.grouped_mm(a_prime.T, do_sorted, offs=offs)
    return _grouped_mm_varlen_k_eager(a_prime.T, do_sorted, offs)


# ---------------------------------------------------------------------------
# Async DeepEP communication helpers (zero edits to sensitive deepep/ files)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferAsyncSpec:
    dispatch_async_kw: str | None
    combine_async_kw: str | None
    dispatch_has_prev: bool
    combine_has_prev: bool
    dispatch_has_alloc_comm: bool
    dispatch_has_cpu_sync: bool
    combine_has_alloc_comm: bool
    layout_async_kw: str | None
    layout_has_prev: bool
    layout_has_alloc_comm: bool
    has_capture: bool

    @property
    def can_async_dispatch(self) -> bool:
        return self.dispatch_async_kw is not None and self.dispatch_has_prev and self.has_capture

    @property
    def can_async_combine(self) -> bool:
        return self.combine_async_kw is not None and self.combine_has_prev and self.has_capture

    @property
    def can_async_layout(self) -> bool:
        return self.layout_async_kw is not None and self.layout_has_prev and self.has_capture


@functools.lru_cache(maxsize=16)
def _inspect_buffer_async_spec(buf_cls: type) -> _BufferAsyncSpec:
    def _params(method_name: str) -> set[str]:
        fn = getattr(buf_cls, method_name, None)
        if fn is None:
            return set()
        try:
            return set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return set()

    def _async_kw(params: set[str]) -> str | None:
        # Prefer DeepEP's canonical ``async_finish`` (paired with ``allocate_on_comm_stream=True`` and
        # ``previous_event`` in both ElasticBuffer and legacy Buffer), falling back to ``async_with_compute_stream``.
        if "async_finish" in params:
            return "async_finish"
        if "async_with_compute_stream" in params:
            return "async_with_compute_stream"
        return None

    dp = _params("dispatch")
    cp = _params("combine")
    lp = _params("get_dispatch_layout")
    return _BufferAsyncSpec(
        dispatch_async_kw=_async_kw(dp),
        combine_async_kw=_async_kw(cp),
        dispatch_has_prev="previous_event" in dp,
        combine_has_prev="previous_event" in cp,
        dispatch_has_alloc_comm="allocate_on_comm_stream" in dp,
        dispatch_has_cpu_sync={"do_cpu_sync", "do_expand"} <= dp,
        combine_has_alloc_comm="allocate_on_comm_stream" in cp,
        layout_async_kw=_async_kw(lp),
        layout_has_prev="previous_event" in lp,
        layout_has_alloc_comm="allocate_on_comm_stream" in lp,
        has_capture=callable(getattr(buf_cls, "capture", None)),
    )


def _wait_deepep_event(event: Any) -> None:
    """Enqueue a non-blocking GPU-side wait on ``current_stream`` for a DeepEP ``EventOverlap``."""
    if event is None:
        return
    wait_fn = getattr(event, "current_stream_wait", None)
    if wait_fn is None:
        return
    if getattr(event, "event", True) is not None:
        wait_fn()


def _record_on_current_stream(*tensors: Any) -> None:
    """Record ``current_stream`` ownership on CUDA tensors allocated on DeepEP's ``comm_stream`` so PyTorch's
    caching allocator cannot recycle them before downstream compute kernels finish reading them."""
    stream = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream(t.device)
            t.record_stream(stream)


def _is_elastic_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and hasattr(backend, "_arena")
        and hasattr(backend, "_resolved_num_sms")
        and hasattr(backend, "_pad")
        and hasattr(backend, "_slice")
    )


def _is_legacy_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and not hasattr(backend, "_resolved_num_sms")
        and callable(getattr(backend.buffer, "get_dispatch_layout", None))
    )


def _deepep_num_qps() -> int:
    return _deepep_qps


def _deepep_comm_num_sms(backend: Any) -> int:
    """Resolve DeepEP comm SM count, honoring a positive ``HALO_DEEPEP_NUM_SMS`` cap when set."""
    resolved = int(backend._resolved_num_sms)
    raw = env_str("HALO_DEEPEP_NUM_SMS")
    if raw is not None and raw.strip() != "":
        try:
            override = int(raw.strip())
        except ValueError:
            override = 0
        if override > 0:
            return min(resolved, override) if resolved > 0 else override
    return resolved


@functools.lru_cache(maxsize=1)
def _deepep_topk_idx_dtype_cached() -> torch.dtype | None:
    if _load_deep_ep is None:
        return None
    try:
        return _load_deep_ep().topk_idx_t
    except Exception:
        return None


def _deepep_topk_idx_dtype(topk_idx: torch.Tensor) -> torch.dtype:
    cached = _deepep_topk_idx_dtype_cached()
    return cached if cached is not None else topk_idx.dtype


def _supports_device_count_math(caps: _QuackCaps) -> bool:
    # Only the direct plans have a verified device-offset contract for a capacity-shaped allocation.
    return (
        caps.direct_fns is not None
        and caps.varlen_m_ok
        and caps.varlen_m_gather_a_ok
        and caps.varlen_k_gather_a_ok
        and (caps.varlen_k_dw2_view_ok or caps.varlen_k_dw2_tbuf_ok)
        and caps.effective_vm_mode("fc1") == caps.effective_vm_mode("dx2") == "gather"
        and all(
            isinstance(cfg, _QuackTileConfig)
            for cfg in (caps.cfg_fc1, caps.cfg_fc2, caps.cfg_dx2, caps.cfg_dx1, caps.cfg_dw1, caps.cfg_dw2)
        )
        and caps.use_quack_fc1
        and caps.use_quack_fc2
        and caps.use_quack_dx2
        and caps.use_quack_dx1
        and caps.use_quack_dw1
        and caps.use_quack_dw2
        and caps.gemm_gated_fn is None
        and caps.gemm_dgated_fn is None
        and (
            caps.epilogue_bundle is None
            or (caps.epilogue_bundle.fwd_fc1 is None and caps.epilogue_bundle.bwd_dx2 is None)
        )
    )


def _device_count_cell_fits(ep_size: int, hidden: int, intermediate: int, top_k: int, local_experts: int) -> bool:
    rows = _DEVICE_COUNT_CELL_ROWS
    received = ep_size * rows
    # Charge all routed operands even though gate/up dies before FC2. Metadata includes the DeepEP
    # handle, sort maps and padded histograms. The pre-existing symmetric buffer is outside this loan.
    metadata = 64 * (received + rows) * top_k + 16 * received * _next_power_of_2(local_experts)
    work = 2 * ((received + rows) * hidden + received * top_k * (3 * intermediate + hidden)) + metadata
    completion = (received + rows) * (2 * hidden + 4 * top_k)
    return (
        0 < top_k <= local_experts
        and work <= _DEVICE_COUNT_ARENA_BYTES - _DEVICE_COUNT_COMPLETION_BYTES
        and completion <= _DEVICE_COUNT_COMPLETION_BYTES
    )


def _resolve_device_count_waves(
    capacity: int, ep_size: int, hidden: int, intermediate: int, top_k: int, local_experts: int
) -> tuple[range, range] | None:
    """Plan two fixed waves if bulk saves exceed their guard and one cell fits both credits."""
    if capacity <= _DEVICE_COUNT_CELL_ROWS:
        return None
    if 2 * ep_size * capacity * (hidden + 2 * intermediate * top_k) <= _MAX_DEVICE_COUNT_SAVE_BYTES:
        return None
    if not _device_count_cell_fits(ep_size, hidden, intermediate, top_k, local_experts):
        return None
    rows = _DEVICE_COUNT_CELL_ROWS
    cells = _cdiv(capacity, rows)
    boundary = _cdiv(cells, 2) * rows
    return range(0, boundary, rows), range(boundary, cells * rows, rows)


def _agree_device_counts(
    dispatcher: Any,
    x: torch.Tensor,
    top_k: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    local_experts: int,
    caps: _QuackCaps,
    *,
    allow_async: bool,
    allow_bounded: bool,
) -> tuple[bool, tuple[range, range] | None]:
    """Collectively admit an identical bulk or fixed-cell device-count contract, or use host counts."""
    backend = dispatcher.backend
    hidden, intermediate = x.shape[-1], w2.shape[1]
    ep_size = dispatcher.ep_size
    gen = _deepep_capacity_generation() if _deepep_capacity_generation is not None else 0
    capturing = bool(torch.cuda.is_current_stream_capturing()) if x.is_cuda else False
    epoch_key: tuple[Any, ...] | None = None
    if gen > 0:
        epoch_key = (
            id(dispatcher.dispatch_group),
            gen,
            x.dtype,
            hidden,
            intermediate,
            local_experts,
            top_k,
            bool(allow_async),
            bool(allow_bounded),
            capturing,
        )
        if len(_device_count_epoch_cache) >= _DEVICE_COUNT_EPOCH_CACHE_MAX_ENTRIES or any(
            k[1] != gen for k in _device_count_epoch_cache
        ):
            _device_count_epoch_cache.clear()
        cached = _device_count_epoch_cache.get(epoch_key)
        if cached is not None:
            return cached
    contract = (0,) * 13
    waves = None
    if (
        x.is_cuda
        and allow_async
        and not dispatcher.spans_domains
        and not capturing
        and _is_elastic_backend(backend)
        and not getattr(backend, "_needs_pad", True)
        and (x.device.index, x.dtype, hidden, intermediate, local_experts, top_k) in _warmed_device_count_keys
        and _supports_device_count_math(caps)
    ):
        spec = _inspect_buffer_async_spec(type(backend.buffer))
        if (
            spec.can_async_dispatch
            and spec.can_async_combine
            and spec.dispatch_has_alloc_comm
            and spec.combine_has_alloc_comm
            and spec.dispatch_has_cpu_sync
        ):
            capacity = backend._arena.capacity
            saved_bytes = capacity * ep_size * (hidden + 2 * intermediate * top_k) * x.element_size()
            bulk = 0 < saved_bytes <= _MAX_DEVICE_COUNT_SAVE_BYTES
            if (
                not bulk
                and allow_bounded
                and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
                and w1.is_contiguous()
                and w2.is_contiguous()
                and callable(getattr(backend.buffer, "get_comm_stream", None))
            ):
                waves = _resolve_device_count_waves(capacity, ep_size, hidden, intermediate, top_k, local_experts)
            if bulk or waves is not None:
                contract = (
                    1 if bulk else 2,
                    capacity,
                    _DEVICE_COUNT_CELL_ROWS if waves is not None else 0,
                    waves[1].start if waves is not None else 0,
                    ep_size,
                    hidden,
                    intermediate,
                    top_k,
                    local_experts,
                    backend._d.num_experts,
                    _deepep_comm_num_sms(backend),
                    _deepep_num_qps(),
                    int(spec.dispatch_async_kw == "async_finish") + 2 * int(spec.combine_async_kw == "async_finish"),
                )

    # MAX over each field and its negation gives both ends of the range in one collective.
    vote = torch.tensor([contract, [-value for value in contract]], dtype=torch.int64, device=x.device)
    options = torch.distributed.AllreduceOptions()
    options.reduceOp = torch.distributed.ReduceOp.MAX
    dispatcher.dispatch_group.allreduce([vote], options).wait()
    maximum, neg_minimum = vote.tolist()
    result: tuple[bool, tuple[range, range] | None] = (
        (True, waves) if (maximum[0] and maximum == [-value for value in neg_minimum]) else (False, None)
    )
    if epoch_key is not None:
        _device_count_epoch_cache[epoch_key] = result
    return result


def _deepep_dispatch_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    allow_async: bool,
    dense_head: Callable[[], None] | None = None,
    device_counts: bool = False,
    bounded_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, tuple[int, ...] | None, Any, tuple[Any, ...]]:
    """Launch DeepEP dispatch asynchronously when supported; returns
    ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, event, keepalive)``."""
    if dispatcher._noop:
        return x, topk_idx, topk_weights, None, None, None, ()

    x_c = x if x.is_contiguous() else x.contiguous()
    idx_dt = _deepep_topk_idx_dtype(topk_idx)
    idx_c = topk_idx if (topk_idx.dtype == idx_dt and topk_idx.is_contiguous()) else topk_idx.to(idx_dt).contiguous()
    w_c = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(dtype=torch.float32).contiguous()
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_experts": backend._d.num_experts,
                "num_max_tokens_per_rank": bounded_rows or backend._arena.capacity,
                "num_sms": _deepep_comm_num_sms(backend),
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
                if (
                    dense_head is not None
                    and not device_counts
                    and spec.dispatch_has_cpu_sync
                    and env_flag("HALO_GEMMA4_DENSE_BEFORE_COUNTS", True)
                ):
                    # Record the dispatch inputs before submitting dense work, so the comm stream need not wait for it.
                    dense_head()
                    dense_head = None
            if device_counts:
                kw.update(do_cpu_sync=False, do_expand=False)
            recv_x, recv_idx, recv_w, handle, event = buf.dispatch(padded_x, **kw)
            recv_counts = None if device_counts else tuple(handle.num_recv_tokens_per_expert_list)
            if dense_head is not None:
                dense_head()
            return backend._slice(recv_x), recv_idx, recv_w, handle, recv_counts, event, (x_c, padded_x, idx_c, w_c)

    if device_counts:
        raise RuntimeError("Gemma 4 device receive counts lost their async DeepEP dispatch")

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            l_kw: dict[str, Any] = {}
            if spec.can_async_layout and spec.layout_async_kw is not None:
                l_kw["previous_event"] = buf.capture()
                l_kw[spec.layout_async_kw] = True
                if spec.layout_has_alloc_comm:
                    l_kw["allocate_on_comm_stream"] = True
            n_per_rank, n_per_rdma, n_per_expert, is_in_rank, layout_evt = buf.get_dispatch_layout(
                idx_c, backend._d.num_experts, **l_kw
            )
            d_kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_tokens_per_rank": n_per_rank,
                "num_tokens_per_rdma_rank": n_per_rdma,
                "is_token_in_rank": is_in_rank,
                "num_tokens_per_expert": n_per_expert,
                "previous_event": layout_evt if layout_evt is not None else buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                d_kw["allocate_on_comm_stream"] = True
            recv_x, recv_idx, recv_w, recv_counts, handle, event = buf.dispatch(x_c, **d_kw)
            if dense_head is not None:
                dense_head()
            return recv_x, recv_idx, recv_w, handle, tuple(recv_counts), event, (x_c, idx_c, w_c)

    recv_x, recv_idx, recv_w, handle, recv_counts = backend.dispatch_forward(x_c, idx_c, w_c)
    if dense_head is not None:
        dense_head()
    return recv_x, recv_idx, recv_w, handle, recv_counts, None, ()


def _deepep_combine_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    """Launch DeepEP combine asynchronously when supported; returns ``(combined_x, event, keepalive)``."""
    if dispatcher._noop:
        return x, None, ()

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(dtype=torch.float32).contiguous()
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": w_c,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(padded_x, **kw)
            return backend._slice(combined_x), event, (x_c, padded_x, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": w_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(x_c, **kw)
            return combined_x, event, (x_c, w_c)

    combined_x = backend.combine_forward(x_c, w_c, handle)
    return combined_x, None, ()


def _warm_device_count_transport(dispatcher: Any, x: torch.Tensor, top_k: int) -> None:
    """Collectively load the fixed-cell transport variant before the first routed dispatch."""
    backend = dispatcher.backend
    warmed = _warmed_device_count_transport.setdefault(dispatcher.dispatch_group, set())
    key = (x.shape[-1], top_k, backend._d.num_experts, _deepep_comm_num_sms(backend), _deepep_num_qps())
    if key in warmed:
        return
    rows = _DEVICE_COUNT_CELL_ROWS
    inputs = x.new_zeros((rows, x.shape[-1]))
    indices = torch.full((rows, top_k), -1, dtype=torch.long, device=x.device)
    weights = torch.zeros((rows, top_k), dtype=torch.float32, device=x.device)
    recv_x, _, recv_weights, handle, _, dispatch_done, dispatch_inputs = _deepep_dispatch_async(
        dispatcher, inputs, indices, weights, allow_async=True, device_counts=True, bounded_rows=rows
    )
    _wait_deepep_event(dispatch_done)
    _, combine_done, combine_inputs = _deepep_combine_async(dispatcher, recv_x, recv_weights, handle, allow_async=True)
    _wait_deepep_event(combine_done)
    del dispatch_inputs, combine_inputs
    warmed.add(key)


def _run_device_count_cell(
    dispatcher: Any,
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    caps: _QuackCaps,
    local_experts: int,
    output: torch.Tensor,
    *,
    cell_rows: int,
) -> None:
    live_rows = x.shape[0]
    if live_rows < cell_rows:
        pad = (0, 0, 0, cell_rows - live_rows)
        x, indices, weights = F.pad(x, pad), F.pad(indices, pad, value=-1), F.pad(weights, pad)
    recv_x, recv_idx, recv_weights, handle, _, dispatch_done, inputs = _deepep_dispatch_async(
        dispatcher, x, indices, weights, allow_async=True, device_counts=True, bounded_rows=cell_rows
    )
    _wait_deepep_event(dispatch_done)
    _, token_idx, scores, _, offs, cu, lpt, inverse = _sort_routing_gemma4(
        recv_idx,
        recv_weights,
        local_experts,
        receive_prefixes=(handle.psum_num_recv_tokens_per_scaleup_rank[-1:], handle.psum_num_recv_tokens_per_expert),
        need_cu=True,
        need_lpt=caps.need_lpt,
        need_tok_i32=True,
        need_tok_i64=False,
        use_scratch=False,
    )
    gate_up = _varlen_m_gemm(recv_x, w1, offs, cu, lpt, caps, sorted_token_idx_i32=token_idx, op_kind="fc1")
    gated = _geglu_tanh_fwd(gate_up, valid_rows=offs[-1:])
    del gate_up
    down = _varlen_m_gemm(gated, w2, offs, cu, lpt, caps, op_kind="fc2")
    del gated
    routed = _sonic_gather_reduce(down, inverse, scores)
    del down
    combined, complete, returns = _deepep_combine_async(dispatcher, routed, recv_weights, handle, allow_async=True)
    _wait_deepep_event(complete)
    output.copy_(combined[:live_rows])
    del inputs, returns


def _run_bounded_device_count_forward(
    dispatcher: Any,
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    caps: _QuackCaps,
    local_experts: int,
    waves: tuple[range, range],
    *,
    overlap_fn: Callable[[], Any] | None = None,
) -> torch.Tensor:
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    caller_stream = torch.cuda.current_stream(x.device)
    comm_stream = dispatcher.backend.buffer.get_comm_stream()
    comm_stream.wait_stream(caller_stream)
    # One stream owns the temporary storage. Each cell uses its reserved return credit before
    # the next dispatch can reuse the data credit, even on a rank with no local rows.
    try:
        with torch.cuda.stream(comm_stream):
            for wave in waves:
                for start in wave:
                    cell = slice(start, start + wave.step)
                    _run_device_count_cell(
                        dispatcher,
                        x[cell],
                        indices[cell],
                        weights[cell],
                        w1,
                        w2,
                        caps,
                        local_experts,
                        output[cell],
                        cell_rows=wave.step,
                    )
        if overlap_fn is not None:
            overlap_fn()
    finally:
        caller_stream.wait_stream(comm_stream)
    return output


def _deepep_combine_bwd_async(
    dispatcher: Any,
    grad_combined_x: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    """Launch DeepEP combine-backward (dispatch reusing ``handle``) asynchronously when supported."""
    if dispatcher._noop:
        return grad_combined_x, None, ()

    g_c = grad_combined_x if grad_combined_x.is_contiguous() else grad_combined_x.contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "num_sms": _deepep_comm_num_sms(backend),
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, event = buf.dispatch(padded_g, **kw)
            return backend._slice(grad_x), event, (g_c, padded_g)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            kw = {
                "handle": handle,
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, _, event = buf.dispatch(g_c, **kw)
            return grad_x, event, (g_c,)

    grad_x = backend.combine_backward(g_c, handle)
    return grad_x, None, ()


def _deepep_dispatch_bwd_async(
    dispatcher: Any,
    grad_recv_x: torch.Tensor,
    grad_recv_topk_weights: torch.Tensor | None,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, Any, tuple[Any, ...]]:
    """Launch DeepEP dispatch-backward (combine reusing ``handle``) asynchronously so deferred ``fc2_dW + fc1_dW``
    can co-schedule on the remaining 110 SMs."""
    if dispatcher._noop:
        return grad_recv_x, grad_recv_topk_weights, None, ()

    g_c = grad_recv_x if grad_recv_x.is_contiguous() else grad_recv_x.contiguous()
    gw_c = (
        (
            grad_recv_topk_weights
            if (grad_recv_topk_weights.dtype == torch.float32 and grad_recv_topk_weights.is_contiguous())
            else grad_recv_topk_weights.to(dtype=torch.float32).contiguous()
        )
        if grad_recv_topk_weights is not None
        else None
    )
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": gw_c,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(padded_g, **kw)
            return backend._slice(grad_x), grad_w, event, (g_c, padded_g, gw_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": gw_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(g_c, **kw)
            return grad_x, grad_w, event, (g_c, gw_c)

    grad_x, grad_w = backend.dispatch_backward(g_c, gw_c, handle)
    return grad_x, grad_w, None, ()


# ---------------------------------------------------------------------------
# Unified SonicMoE + Async DeepEP Autograd Function
# ---------------------------------------------------------------------------


def _materialize_grad_out(grad_out: torch.Tensor) -> torch.Tensor:
    """Materialize zero-stride broadcast grads (which grouped GEMMs reject) and ensure unit trailing stride."""
    if any(s == 0 for s in grad_out.stride()):
        if grad_out.numel() == 0:
            return torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
        return grad_out.contiguous()
    if grad_out.stride(-1) != 1:
        return grad_out.contiguous()
    return grad_out


class _Gemma4SonicMoEFunction(torch.autograd.Function):
    """Single-node autograd function for Gemma 4 ``dispatch -> sort -> fc1 -> GeGLU -> fc2 -> weighted_unpermute
    -> combine`` using the exact SonicMoE adjoint backward and Zero-Chunk Deferred-dW DeepEP overlap."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        dispatcher: Any,
        num_local_experts: int,
        pre_dispatch: tuple[Any, ...] | None,
        allow_async: bool,
        perf_ctx: Callable[[str], contextlib.AbstractContextManager] | None,
        fp8_window: tuple[bool, bool] = (False, False),
    ) -> torch.Tensor:
        perf = perf_ctx if perf_ctx is not None else contextlib.nullcontext
        compute_dtype = x.dtype
        orig_weights_dtype = top_k_weights.dtype

        if pre_dispatch is not None:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, dispatch_evt, keepalive = pre_dispatch
            _wait_deepep_event(dispatch_evt)
            if dispatch_evt is not None:
                _record_on_current_stream(recv_x, recv_topk_idx, recv_topk_weights)
            del keepalive
        elif dispatcher is not None and not dispatcher._noop:
            with perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, dispatch_evt, keepalive = (
                    _deepep_dispatch_async(dispatcher, x, top_k_index, top_k_weights, allow_async=False)
                )
                _wait_deepep_event(dispatch_evt)
                if dispatch_evt is not None:
                    _record_on_current_stream(recv_x, recv_topk_idx, recv_topk_weights)
                del keepalive
        else:
            recv_x = x
            recv_topk_idx = top_k_index
            recv_topk_weights = (
                top_k_weights.to(torch.float32) if top_k_weights.dtype != torch.float64 else top_k_weights
            )
            handle = None
            recv_counts = None

        if recv_x.dtype != compute_dtype:
            recv_x = recv_x.to(compute_dtype)

        caps = _get_quack_caps(recv_x.device, compute_dtype)
        w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
        w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)

        with perf("ep.expert_compute"):
            n_recv = recv_x.shape[0]
            fp8_projections = resolve_gemma4_fp8_projections(recv_x, w2_c.shape[1], recv_counts, fp8_window)
            gate_up_interleaved = False
            if n_recv == 0:
                n_sorted = 0
                sorted_token_idx = torch.empty((0,), device=recv_x.device, dtype=torch.long)
                sorted_weights = torch.empty((0,), device=recv_x.device, dtype=recv_topk_weights.dtype)
                sorted_expert_ids = torch.empty((0,), device=recv_x.device, dtype=recv_topk_idx.dtype)
                offs = torch.zeros((num_local_experts,), device=recv_x.device, dtype=torch.int32)
                inv_map = torch.empty((0, recv_topk_idx.shape[1]), device=recv_x.device, dtype=torch.long)
                gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                expert_out = torch.empty((0, recv_x.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                cu_seqlens = None
                lpt_perm = None
                tok_i32 = None
            else:
                (
                    sorted_token_idx,
                    tok_i32,
                    sorted_weights,
                    sorted_expert_ids,
                    offs,
                    cu_seqlens,
                    lpt_perm,
                    inv_map,
                ) = _sort_routing_gemma4(
                    recv_topk_idx,
                    recv_topk_weights,
                    num_local_experts,
                    recv_counts,
                    need_cu=caps.any_quack_enabled,
                    need_lpt=caps.need_lpt,
                    need_tok_i32=caps.need_tok_i32 or fp8_projections[0],
                    need_tok_i64=caps.need_tok_i64,
                )
                n_sorted = sorted_weights.shape[0]
                if n_sorted == 0:
                    gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                    expert_out = torch.zeros_like(recv_x)
                    cu_seqlens = None
                    lpt_perm = None
                    tok_i32 = None
                else:
                    gate_up, down_out, gate_up_interleaved = _expert_projections(
                        recv_x,
                        w1_c,
                        w2_c,
                        offs,
                        cu_seqlens,
                        lpt_perm,
                        caps,
                        sorted_token_idx=sorted_token_idx,
                        sorted_token_idx_i32=tok_i32,
                        fp8_projections=fp8_projections,
                    )
                    expert_out = _sonic_gather_reduce(down_out, inv_map, sorted_weights.to(down_out.dtype))
                    del down_out

        if dispatcher is not None and not dispatcher._noop:
            with perf("ep.combine"):
                combined_x, combine_evt, keepalive = _deepep_combine_async(
                    dispatcher, expert_out, recv_topk_weights, handle, allow_async=allow_async
                )
                _wait_deepep_event(combine_evt)
                if combine_evt is not None:
                    _record_on_current_stream(combined_x)
                del keepalive
                if combined_x.dtype != compute_dtype:
                    combined_x = combined_x.to(compute_dtype)
        else:
            combined_x = expert_out

        # Save ONLY recv_x and gate_up (plus lightweight routing metadata) — drops sorted_tokens, gated, down_out!
        ctx.save_for_backward(
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.num_local_experts = num_local_experts
        ctx.recv_counts = recv_counts
        ctx.allow_async = allow_async
        ctx.compute_dtype = compute_dtype
        ctx.orig_weights_dtype = orig_weights_dtype
        ctx.n_sorted = n_sorted
        ctx.fp8_projections = fp8_projections
        ctx.gate_up_interleaved = gate_up_interleaved if n_recv > 0 else False
        return combined_x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
        ) = ctx.saved_tensors
        dispatcher = ctx.dispatcher
        handle = ctx.handle
        has_ep = dispatcher is not None and not dispatcher._noop
        allow_async = ctx.allow_async and has_ep
        compute_dtype = ctx.compute_dtype
        needs_x = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[2]
        needs_w1 = ctx.needs_input_grad[3]
        needs_w2 = ctx.needs_input_grad[4]

        # 1. Combine backward (DeepEP dispatch reusing handle): launched FIRST to overlap with dense MLP backward
        #    on the caller's side stream.
        if has_ep:
            d_o, combine_bwd_evt, cb_keepalive = _deepep_combine_bwd_async(
                dispatcher, grad_out, handle, allow_async=allow_async
            )
            _wait_deepep_event(combine_bwd_evt)
            if combine_bwd_evt is not None:
                _record_on_current_stream(d_o)
            del cb_keepalive
        else:
            d_o = grad_out

        d_o = _materialize_grad_out(d_o if d_o.dtype == compute_dtype else d_o.to(compute_dtype))

        if ctx.n_sorted == 0:
            dx_recv = torch.zeros_like(recv_x) if (needs_x or has_ep) else None
            dw_recv = (
                torch.zeros(
                    recv_topk_idx.shape,
                    device=recv_x.device,
                    dtype=torch.float32 if compute_dtype != torch.float64 else torch.float64,
                )
                if needs_w
                else None
            )
            d_w1 = torch.zeros_like(w1) if needs_w1 else None
            d_w2 = torch.zeros_like(w2) if needs_w2 else None
            if has_ep:
                grad_x, grad_w, db_evt, db_keepalive = _deepep_dispatch_bwd_async(
                    dispatcher, dx_recv, dw_recv, handle, allow_async=False
                )
                _wait_deepep_event(db_evt)
                del db_keepalive
            else:
                grad_x, grad_w = dx_recv, dw_recv
            if grad_x is not None and grad_x.dtype != compute_dtype:
                grad_x = grad_x.to(compute_dtype)
            if grad_w is not None and grad_w.dtype != ctx.orig_weights_dtype:
                grad_w = grad_w.to(ctx.orig_weights_dtype)
            return (
                grad_x if needs_x else None,
                None,
                grad_w if needs_w else None,
                d_w1,
                d_w2,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        caps = _get_quack_caps(recv_x.device, compute_dtype)
        w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
        w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)
        may_have_empty = (0 in ctx.recv_counts) if ctx.recv_counts is not None else True

        # 2-3. fc2_dX + SonicMoE exact-adjoint activation backward: (dH, ds, A_prime).
        dh, ds, a_prime = _varlen_m_dx2_dgeglu(
            d_o,
            w2_c,
            gate_up,
            sorted_weights,
            offs,
            cu_seqlens,
            lpt_perm,
            caps,
            sorted_token_idx=sorted_token_idx,
            sorted_token_idx_i32=tok_i32,
            compute_ds=needs_w,
            compute_aprime=needs_w2,
            preact_interleaved=bool(getattr(ctx, "gate_up_interleaved", False)),
            use_fp8=ctx.fp8_projections[1],
        )

        # 4. fc1_dX + atomic-free gather_reduce -> dx_recv, and ds scatter -> dw_recv.
        if needs_x or has_ep:
            if needs_x:
                dx_sorted = _varlen_m_gemm(
                    dh,
                    w1_c.transpose(1, 2),
                    offs,
                    cu_seqlens,
                    lpt_perm,
                    caps,
                    op_kind="dx1",
                    scratch_slot="dx_sorted",
                    use_fp8_dgrad=ctx.fp8_projections[0],
                )
                dx_recv = _sonic_gather_reduce(dx_sorted, inv_map)
                del dx_sorted
            else:
                dx_recv = torch.zeros_like(recv_x)
        else:
            dx_recv = None

        if needs_w and ds is not None:
            dw_recv = _scatter_weights_bwd(ds, recv_topk_idx, inv_map, sorted_expert_ids, ctx.num_local_experts)
        else:
            dw_recv = None

        # 5. ZERO-CHUNK DEFERRED-dW OVERLAP:
        #    Launch 22-SM dispatch_backward (DeepEP combine) ASYNC FIRST, then immediately execute
        #    110-SM fc2_dW + fc1_dW on the compute stream concurrently, then synchronize dispatch_bwd_evt
        #    before exiting backward (so no DeepEP collective can ever overlap FSDP2/EP grad-sync).
        db_evt = None
        db_keepalive: tuple[Any, ...] = ()
        if has_ep:
            grad_x, grad_w, db_evt, db_keepalive = _deepep_dispatch_bwd_async(
                dispatcher, dx_recv, dw_recv, handle, allow_async=allow_async
            )
        else:
            grad_x, grad_w = dx_recv, dw_recv

        d_w2 = None
        if needs_w2 and a_prime is not None:
            d_w2 = _varlen_k_dw2(
                a_prime,
                d_o,
                offs,
                cu_seqlens,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                sorted_token_idx_i32=tok_i32,
                may_have_empty=may_have_empty,
                recv_counts=ctx.recv_counts,
            )
            del a_prime
            if d_w2.dtype != w2.dtype:
                d_w2 = d_w2.to(w2.dtype)
        del d_o

        d_w1 = None
        if needs_w1:
            d_w1 = _varlen_k_dw1(
                recv_x,
                dh,
                offs,
                cu_seqlens,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                sorted_token_idx_i32=tok_i32,
                may_have_empty=may_have_empty,
                recv_counts=ctx.recv_counts,
            )
            if d_w1.dtype != w1.dtype:
                d_w1 = d_w1.to(w1.dtype)
        del dh

        # Wait for async dispatch_backward BEFORE returning so grad_x/grad_w are ready and buffers stay alive.
        _wait_deepep_event(db_evt)
        if db_evt is not None:
            _record_on_current_stream(grad_x, grad_w)
        del db_keepalive, dx_recv, dw_recv

        if grad_x is not None and grad_x.dtype != compute_dtype:
            grad_x = grad_x.to(compute_dtype)
        if grad_w is not None and grad_w.dtype != ctx.orig_weights_dtype:
            grad_w = grad_w.to(ctx.orig_weights_dtype)
        return (
            grad_x if needs_x else None,
            None,
            grad_w if needs_w else None,
            d_w1,
            d_w2,
            None,
            None,
            None,
            None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Fused Dense MLP & 4/4 Dense-MLP Split-Sandwich DeepEP Overlap (0 extra streams)
# ---------------------------------------------------------------------------


def _dense_mlp_slice_fwd(
    x_slice: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate_out: torch.Tensor,
    up_out: torch.Tensor,
    mlp_out: torch.Tensor,
) -> None:
    """Compute one contiguous token slice of Gemma 4 dense GeGLU MLP in place (drops ``act`` via scratch arena)."""
    if x_slice.shape[0] == 0:
        return
    torch.mm(x_slice, w_gate.T, out=gate_out)
    torch.mm(x_slice, w_up.T, out=up_out)
    act = _geglu_tanh_split_fwd(gate_out, up_out, scratch_slot="mlp_act")
    torch.mm(act, w_down.T, out=mlp_out)


def _dense_mlp_slice_bwd(
    x_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    up_slice: torch.Tensor,
    d_mlp_slice: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    d_x_out: torch.Tensor | None,
    d_w_gate: torch.Tensor | None,
    d_w_up: torch.Tensor | None,
    d_w_down: torch.Tensor | None,
    needs_x: bool,
    needs_wg: bool,
    needs_wu: bool,
    needs_wd: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Backward for one contiguous dense MLP slice, accumulating weight grads in place via ``addmm_``."""
    n_rows = x_slice.shape[0]
    if n_rows == 0 or not (needs_x or needs_wg or needs_wu or needs_wd):
        return d_w_gate, d_w_up, d_w_down
    need_dgate = needs_x or needs_wg
    need_dup = needs_x or needs_wu
    d_act = None
    if need_dgate or need_dup:
        d_act = _scratch_tensor(x_slice.device, "mlp_dact", n_rows, w_down.shape[1], x_slice.dtype)
        torch.mm(d_mlp_slice, w_down, out=d_act)
    d_gate, d_up, act = _geglu_tanh_split_bwd_recompute(
        gate_slice,
        up_slice,
        d_act,
        need_act=needs_wd,
        need_dgate=need_dgate,
        need_dup=need_dup,
        act_slot="mlp_act",
        dgate_slot="mlp_dgate",
        dup_slot="mlp_dup",
    )
    del d_act
    if needs_wd and act is not None:
        if d_w_down is None:
            d_w_down = torch.mm(d_mlp_slice.T, act)
        else:
            d_w_down.addmm_(d_mlp_slice.T, act)
    del act
    if needs_x and d_x_out is not None and d_gate is not None and d_up is not None:
        torch.mm(d_gate, w_gate, out=d_x_out)
        d_x_out.addmm_(d_up, w_up)
    if needs_wg and d_gate is not None:
        if d_w_gate is None:
            d_w_gate = torch.mm(d_gate.T, x_slice)
        else:
            d_w_gate.addmm_(d_gate.T, x_slice)
    if needs_wu and d_up is not None:
        if d_w_up is None:
            d_w_up = torch.mm(d_up.T, x_slice)
        else:
            d_w_up.addmm_(d_up.T, x_slice)
    return d_w_gate, d_w_up, d_w_down


class _FusedGemma4DenseMLPFunction(torch.autograd.Function):
    """Single-node fused Gemma 4 dense GeGLU MLP dropping ``act`` (~40% lower dense MLP activation VRAM)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1]).contiguous()
        dtype = x_flat.dtype
        wg = w_gate if w_gate.dtype == dtype else w_gate.to(dtype)
        wu = w_up if w_up.dtype == dtype else w_up.to(dtype)
        wd = w_down if w_down.dtype == dtype else w_down.to(dtype)
        n_tok, hidden = x_flat.shape
        inter = wg.shape[0]
        gate = torch.empty((n_tok, inter), device=x_flat.device, dtype=dtype)
        up = torch.empty((n_tok, inter), device=x_flat.device, dtype=dtype)
        out = torch.empty((n_tok, hidden), device=x_flat.device, dtype=dtype)
        _dense_mlp_slice_fwd(x_flat, wg, wu, wd, gate, up, out)
        ctx.save_for_backward(x_flat, gate, up, w_gate, w_up, w_down)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_flat, gate, up, w_gate, w_up, w_down = ctx.saved_tensors
        needs_x, needs_wg, needs_wu, needs_wd = ctx.needs_input_grad
        dtype = x_flat.dtype
        g_flat = grad_out.reshape(-1, x_flat.shape[-1])
        if g_flat.dtype != dtype:
            g_flat = g_flat.to(dtype)
        g_flat = g_flat.contiguous()
        wg = w_gate if w_gate.dtype == dtype else w_gate.to(dtype)
        wu = w_up if w_up.dtype == dtype else w_up.to(dtype)
        wd = w_down if w_down.dtype == dtype else w_down.to(dtype)
        d_x = torch.empty_like(x_flat) if needs_x else None
        d_wg, d_wu, d_wd = _dense_mlp_slice_bwd(
            x_flat,
            gate,
            up,
            g_flat,
            wg,
            wu,
            wd,
            d_x_out=d_x,
            d_w_gate=None,
            d_w_up=None,
            d_w_down=None,
            needs_x=needs_x,
            needs_wg=needs_wg,
            needs_wu=needs_wu,
            needs_wd=needs_wd,
        )
        if x_flat.shape[0] == 0:
            if needs_wg:
                d_wg = torch.zeros_like(wg)
            if needs_wu:
                d_wu = torch.zeros_like(wu)
            if needs_wd:
                d_wd = torch.zeros_like(wd)
        if d_wg is not None and d_wg.dtype != w_gate.dtype:
            d_wg = d_wg.to(w_gate.dtype)
        if d_wu is not None and d_wu.dtype != w_up.dtype:
            d_wu = d_wu.to(w_up.dtype)
        if d_wd is not None and d_wd.dtype != w_down.dtype:
            d_wd = d_wd.to(w_down.dtype)
        return d_x.view(ctx.orig_shape) if d_x is not None else None, d_wg, d_wu, d_wd


def gemma4_fused_dense_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Run fused Gemma 4 dense GeGLU MLP saving only ``(x, gate, up)``."""
    return _FusedGemma4DenseMLPFunction.apply(x, w_gate, w_up, w_down)


class _Gemma4ParallelFFNFunction(torch.autograd.Function):
    """4/4 Dense-MLP Split-Sandwich DeepEP Overlap strictly on ``default_stream`` + DeepEP ``comm_stream``.

    Eliminates the 3rd ``_mlp_side_stream`` completely (saving ~18 GiB of extra caching-allocator reserved pool)
    while hiding all 4/4 DeepEP collectives under ``CUDA_DEVICE_MAX_CONNECTIONS=1``:
      - Forward:  ``[dispatch_async || dense_mlp[:T//2]]`` -> ``wait(dispatch)`` -> ``SonicMoE`` ->
                  ``[combine_async || dense_mlp[T//2:]]`` -> ``wait(combine)``
      - Backward: ``[combine_bwd_async || dense_mlp_bwd[T//2:]]`` -> ``wait(combine_bwd)`` -> ``SonicMoE_dX`` ->
                  ``[dispatch_bwd_async || (fc2_dW + fc1_dW + dense_mlp_bwd[:T//2])]`` -> ``wait(dispatch_bwd)``
    """

    @staticmethod
    def forward(
        ctx,
        ffn1_in: torch.Tensor,
        experts_in: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        dispatcher: Any,
        num_local_experts: int,
        allow_async: bool,
        perf_ctx: Callable[[str], contextlib.AbstractContextManager] | None,
        split_dense: bool = True,
        pre_expert_gemm_hook: Callable[[], Any] | None = None,
        allow_bounded: bool = False,
        fp8_window: tuple[bool, bool] = (False, False),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        perf = perf_ctx if perf_ctx is not None else contextlib.nullcontext
        compute_dtype = experts_in.dtype
        orig_weights_dtype = top_k_weights.dtype
        has_ep = dispatcher is not None and not dispatcher._noop
        use_async = allow_async and has_ep

        x_mlp = (
            (ffn1_in if ffn1_in.is_contiguous() else ffn1_in.contiguous())
            if ffn1_in.dtype == compute_dtype
            else ffn1_in.to(compute_dtype).contiguous()
        )
        wg_c = w_gate if w_gate.dtype == compute_dtype else w_gate.to(compute_dtype)
        wu_c = w_up if w_up.dtype == compute_dtype else w_up.to(compute_dtype)
        wd_c = w_down if w_down.dtype == compute_dtype else w_down.to(compute_dtype)

        n_tok, hidden = x_mlp.shape
        inter = wg_c.shape[0]
        do_split = bool(split_dense) and n_tok >= 2
        t0 = (n_tok // 2) if do_split else n_tok
        mlp_out = torch.empty((n_tok, hidden), device=x_mlp.device, dtype=compute_dtype)
        gate_full = torch.empty((n_tok, inter), device=x_mlp.device, dtype=compute_dtype)
        up_full = torch.empty((n_tok, inter), device=x_mlp.device, dtype=compute_dtype)

        def dense_head() -> None:
            if do_split:
                _dense_mlp_slice_fwd(x_mlp[:t0], wg_c, wu_c, wd_c, gate_full[:t0], up_full[:t0], mlp_out[:t0])
            elif n_tok > 0:
                torch.mm(x_mlp, wg_c.T, out=gate_full)
                torch.mm(x_mlp, wu_c.T, out=up_full)

        def dense_tail() -> None:
            if do_split:
                _dense_mlp_slice_fwd(x_mlp[t0:], wg_c, wu_c, wd_c, gate_full[t0:], up_full[t0:], mlp_out[t0:])
            elif n_tok > 0:
                act_full = _geglu_tanh_split_fwd(gate_full, up_full, scratch_slot="mlp_act")
                torch.mm(act_full, wd_c.T, out=mlp_out)

        caps = _get_quack_caps(experts_in.device, compute_dtype)
        device_counts, waves = False, None
        # This launch-wide opt-in must be identical on all ranks; per-call eligibility is voted below.
        if has_ep and env_flag("HALO_GEMMA4_DEVICE_RECV_COUNTS", default=True):
            device_counts, waves = _agree_device_counts(
                dispatcher,
                experts_in,
                top_k_index.shape[1],
                w1,
                w2,
                num_local_experts,
                caps,
                allow_async=use_async,
                allow_bounded=allow_bounded,
            )
        if waves is not None:
            _warm_device_count_transport(dispatcher, experts_in, top_k_index.shape[1])
            if pre_expert_gemm_hook is not None:
                pre_expert_gemm_hook()
            combined_x = _run_bounded_device_count_forward(
                dispatcher,
                experts_in,
                top_k_index,
                top_k_weights,
                w1,
                w2,
                caps,
                num_local_experts,
                waves,
                overlap_fn=lambda: (dense_head(), dense_tail()),
            )
            return combined_x, mlp_out

        if has_ep:
            with perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, dispatch_evt, d_keep = (
                    _deepep_dispatch_async(
                        dispatcher,
                        experts_in,
                        top_k_index,
                        top_k_weights,
                        allow_async=use_async,
                        dense_head=dense_head,
                        device_counts=device_counts,
                    )
                )
        else:
            recv_x = experts_in
            recv_topk_idx = top_k_index
            recv_topk_weights = (
                top_k_weights
                if top_k_weights.dtype in (torch.float32, torch.float64)
                else top_k_weights.to(torch.float32)
            )
            handle = None
            recv_counts = None
            dispatch_evt = None
            d_keep = ()
            dense_head()

        _wait_deepep_event(dispatch_evt)
        if dispatch_evt is not None:
            _record_on_current_stream(recv_x, recv_topk_idx, recv_topk_weights)
        del d_keep

        receive_prefixes = None
        if device_counts:
            receive_prefixes = (
                handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
                handle.psum_num_recv_tokens_per_expert,
            )
            _record_on_current_stream(*receive_prefixes)

        if recv_x.dtype != compute_dtype:
            recv_x = recv_x.to(compute_dtype)

        # Fence any step-pipelined expert optimizer update right before reading or casting w1 / w2
        # (so opt_stream overlaps with Attention + DeepEP Dispatch + Dense MLP Half 0!).
        if pre_expert_gemm_hook is not None:
            pre_expert_gemm_hook()

        w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
        w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)

        # 2. SonicMoE expert compute on default_stream.
        with perf("ep.expert_compute"):
            n_recv = recv_x.shape[0]
            fp8_projections = resolve_gemma4_fp8_projections(recv_x, w2_c.shape[1], recv_counts, fp8_window)
            gate_up_interleaved = False
            if n_recv == 0:
                n_sorted = 0
                sorted_token_idx = torch.empty((0,), device=recv_x.device, dtype=torch.long)
                sorted_weights = torch.empty((0,), device=recv_x.device, dtype=recv_topk_weights.dtype)
                sorted_expert_ids = torch.empty((0,), device=recv_x.device, dtype=recv_topk_idx.dtype)
                offs = torch.zeros((num_local_experts,), device=recv_x.device, dtype=torch.int32)
                inv_map = torch.empty((0, recv_topk_idx.shape[1]), device=recv_x.device, dtype=torch.long)
                gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                expert_out = torch.empty((0, recv_x.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                cu_seqlens = None
                lpt_perm = None
                tok_i32 = None
            else:
                (
                    sorted_token_idx,
                    tok_i32,
                    sorted_weights,
                    sorted_expert_ids,
                    offs,
                    cu_seqlens,
                    lpt_perm,
                    inv_map,
                ) = _sort_routing_gemma4(
                    recv_topk_idx,
                    recv_topk_weights,
                    num_local_experts,
                    recv_counts,
                    receive_prefixes=receive_prefixes,
                    need_cu=caps.any_quack_enabled,
                    need_lpt=caps.need_lpt,
                    need_tok_i32=caps.need_tok_i32 or fp8_projections[0],
                    need_tok_i64=caps.need_tok_i64,
                )
                n_sorted = sorted_weights.shape[0]
                if n_sorted == 0:
                    gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                    expert_out = torch.zeros_like(recv_x)
                    cu_seqlens = None
                    lpt_perm = None
                    tok_i32 = None
                else:
                    gate_up, down_out, gate_up_interleaved = _expert_projections(
                        recv_x,
                        w1_c,
                        w2_c,
                        offs,
                        cu_seqlens,
                        lpt_perm,
                        caps,
                        sorted_token_idx=sorted_token_idx,
                        sorted_token_idx_i32=tok_i32,
                        valid_rows=offs[-1:] if device_counts else None,
                        fp8_projections=fp8_projections,
                    )
                    expert_out = _sonic_gather_reduce(down_out, inv_map, sorted_weights.to(down_out.dtype))
                    del down_out

        # 3. Launch DeepEP combine; overlap with Dense MLP [t0:T] (Split-Sandwich) or [geglu, down_proj] (Phase-Split).
        if has_ep:
            with perf("ep.combine"):
                combined_x, combine_evt, c_keep = _deepep_combine_async(
                    dispatcher, expert_out, recv_topk_weights, handle, allow_async=use_async
                )
        else:
            combined_x = expert_out
            combine_evt = None
            c_keep = ()

        dense_tail()

        _wait_deepep_event(combine_evt)
        if combine_evt is not None:
            _record_on_current_stream(combined_x)
        del c_keep
        if combined_x.dtype != compute_dtype:
            combined_x = combined_x.to(compute_dtype)

        ctx.save_for_backward(
            x_mlp,
            gate_full,
            up_full,
            w_gate,
            w_up,
            w_down,
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
            receive_prefixes[0] if receive_prefixes is not None else None,
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.num_local_experts = num_local_experts
        ctx.recv_counts = recv_counts
        ctx.allow_async = use_async
        ctx.compute_dtype = compute_dtype
        ctx.orig_weights_dtype = orig_weights_dtype
        ctx.n_sorted = n_sorted
        ctx.fp8_projections = fp8_projections
        ctx.t0 = t0
        ctx.do_split = do_split
        ctx.gate_up_interleaved = gate_up_interleaved
        ctx.quack_caps = caps
        return combined_x, mlp_out

    @staticmethod
    def backward(ctx, grad_moe: torch.Tensor | None, grad_mlp: torch.Tensor | None):
        (
            x_mlp,
            gate_full,
            up_full,
            w_gate,
            w_up,
            w_down,
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
            valid_recv_rows,
        ) = ctx.saved_tensors
        dispatcher = ctx.dispatcher
        handle = ctx.handle
        has_ep = dispatcher is not None and not dispatcher._noop
        use_async = ctx.allow_async and has_ep
        compute_dtype = ctx.compute_dtype
        t0 = ctx.t0
        do_split = ctx.do_split
        n_tok = x_mlp.shape[0]
        (
            needs_ffn1,
            needs_ex,
            _,
            needs_w,
            needs_wg,
            needs_wu,
            needs_wd,
            needs_w1,
            needs_w2,
        ) = ctx.needs_input_grad[:9]

        has_mlp_grad = grad_mlp is not None
        if has_mlp_grad:
            g_mlp = grad_mlp if grad_mlp.dtype == compute_dtype else grad_mlp.to(compute_dtype)
            if not g_mlp.is_contiguous():
                g_mlp = g_mlp.contiguous()
        else:
            g_mlp = None

        wg_c = w_gate if w_gate.dtype == compute_dtype else w_gate.to(compute_dtype)
        wu_c = w_up if w_up.dtype == compute_dtype else w_up.to(compute_dtype)
        wd_c = w_down if w_down.dtype == compute_dtype else w_down.to(compute_dtype)

        d_ffn1 = torch.empty_like(x_mlp) if (needs_ffn1 and has_mlp_grad) else None
        d_wg: torch.Tensor | None = None
        d_wu: torch.Tensor | None = None
        d_wd: torch.Tensor | None = None

        # 1. Launch 22-SM DeepEP combine_backward FIRST (async), then immediately overlap with Dense MLP bwd
        #    (Half 1 [t0:] when split, or FULL unsplit [0:T] when unsplit — 100% hides combine_bwd!).
        if has_ep:
            g_moe_in = (
                grad_moe
                if grad_moe is not None
                else torch.zeros((n_tok, x_mlp.shape[-1]), device=x_mlp.device, dtype=compute_dtype)
            )
            d_o, cb_evt, cb_keep = _deepep_combine_bwd_async(dispatcher, g_moe_in, handle, allow_async=use_async)
        else:
            d_o = grad_moe
            cb_evt = None
            cb_keep = ()

        if g_mlp is not None:
            if do_split:
                d_wg, d_wu, d_wd = _dense_mlp_slice_bwd(
                    x_mlp[t0:],
                    gate_full[t0:],
                    up_full[t0:],
                    g_mlp[t0:],
                    wg_c,
                    wu_c,
                    wd_c,
                    d_x_out=d_ffn1[t0:] if d_ffn1 is not None else None,
                    d_w_gate=d_wg,
                    d_w_up=d_wu,
                    d_w_down=d_wd,
                    needs_x=needs_ffn1,
                    needs_wg=needs_wg,
                    needs_wu=needs_wu,
                    needs_wd=needs_wd,
                )
            else:
                d_wg, d_wu, d_wd = _dense_mlp_slice_bwd(
                    x_mlp,
                    gate_full,
                    up_full,
                    g_mlp,
                    wg_c,
                    wu_c,
                    wd_c,
                    d_x_out=d_ffn1,
                    d_w_gate=d_wg,
                    d_w_up=d_wu,
                    d_w_down=d_wd,
                    needs_x=needs_ffn1,
                    needs_wg=needs_wg,
                    needs_wu=needs_wu,
                    needs_wd=needs_wd,
                )

        _wait_deepep_event(cb_evt)
        if cb_evt is not None:
            _record_on_current_stream(d_o)
        del cb_keep

        # 2. SonicMoE adjoint dX + ds.
        if d_o is None or ctx.n_sorted == 0:
            dx_recv = torch.zeros_like(recv_x) if (needs_ex or has_ep) else None
            dw_recv = (
                torch.zeros(
                    recv_topk_idx.shape,
                    device=recv_x.device,
                    dtype=torch.float32 if compute_dtype != torch.float64 else torch.float64,
                )
                if needs_w
                else None
            )
            db_evt = None
            db_keep: tuple[Any, ...] = ()
            if has_ep:
                grad_ex, grad_w, db_evt, db_keep = _deepep_dispatch_bwd_async(
                    dispatcher, dx_recv, dw_recv, handle, allow_async=use_async
                )
            else:
                grad_ex, grad_w = dx_recv, dw_recv

            d_w1 = torch.zeros_like(w1) if needs_w1 else None
            d_w2 = torch.zeros_like(w2) if needs_w2 else None
            if do_split and g_mlp is not None:
                d_wg, d_wu, d_wd = _dense_mlp_slice_bwd(
                    x_mlp[:t0],
                    gate_full[:t0],
                    up_full[:t0],
                    g_mlp[:t0],
                    wg_c,
                    wu_c,
                    wd_c,
                    d_x_out=d_ffn1[:t0] if d_ffn1 is not None else None,
                    d_w_gate=d_wg,
                    d_w_up=d_wu,
                    d_w_down=d_wd,
                    needs_x=needs_ffn1,
                    needs_wg=needs_wg,
                    needs_wu=needs_wu,
                    needs_wd=needs_wd,
                )
            _wait_deepep_event(db_evt)
            if db_evt is not None:
                _record_on_current_stream(grad_ex, grad_w)
            del db_keep
        else:
            d_o = _materialize_grad_out(d_o if d_o.dtype == compute_dtype else d_o.to(compute_dtype))
            caps = getattr(ctx, "quack_caps", None)
            if caps is None:
                caps = _get_quack_caps(recv_x.device, compute_dtype)
            w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
            w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)
            may_have_empty = (0 in ctx.recv_counts) if ctx.recv_counts is not None else True

            dh, ds, a_prime = _varlen_m_dx2_dgeglu(
                d_o,
                w2_c,
                gate_up,
                sorted_weights,
                offs,
                cu_seqlens,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                sorted_token_idx_i32=tok_i32,
                compute_ds=needs_w,
                compute_aprime=needs_w2,
                preact_interleaved=bool(getattr(ctx, "gate_up_interleaved", False)),
                use_fp8=ctx.fp8_projections[1],
                valid_rows=offs[-1:] if valid_recv_rows is not None else None,
            )

            if needs_ex or has_ep:
                if needs_ex:
                    dx_sorted = _varlen_m_gemm(
                        dh,
                        w1_c.transpose(1, 2),
                        offs,
                        cu_seqlens,
                        lpt_perm,
                        caps,
                        op_kind="dx1",
                        scratch_slot="dx_sorted",
                        use_fp8_dgrad=ctx.fp8_projections[0],
                    )
                    dx_recv = _sonic_gather_reduce(dx_sorted, inv_map)
                    del dx_sorted
                else:
                    dx_recv = torch.zeros_like(recv_x)
            else:
                dx_recv = None

            if needs_w and ds is not None:
                dw_recv = _scatter_weights_bwd(
                    ds,
                    recv_topk_idx,
                    inv_map,
                    sorted_expert_ids,
                    ctx.num_local_experts,
                    valid_rows=valid_recv_rows,
                )
            else:
                dw_recv = None

            # 3. Launch 22-SM DeepEP dispatch_backward FIRST (async), then hide with fc2_dW + fc1_dW (+ Dense Half 0)!
            db_evt = None
            db_keep = ()
            if has_ep:
                grad_ex, grad_w, db_evt, db_keep = _deepep_dispatch_bwd_async(
                    dispatcher, dx_recv, dw_recv, handle, allow_async=use_async
                )
            else:
                grad_ex, grad_w = dx_recv, dw_recv

            d_w2 = None
            if needs_w2 and a_prime is not None:
                d_w2 = _varlen_k_dw2(
                    a_prime,
                    d_o,
                    offs,
                    cu_seqlens,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    sorted_token_idx_i32=tok_i32,
                    may_have_empty=may_have_empty,
                    recv_counts=ctx.recv_counts,
                )
                del a_prime
                if d_w2.dtype != w2.dtype:
                    d_w2 = d_w2.to(w2.dtype)
            del d_o

            d_w1 = None
            if needs_w1:
                d_w1 = _varlen_k_dw1(
                    recv_x,
                    dh,
                    offs,
                    cu_seqlens,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    sorted_token_idx_i32=tok_i32,
                    may_have_empty=may_have_empty,
                    recv_counts=ctx.recv_counts,
                )
                if d_w1.dtype != w1.dtype:
                    d_w1 = d_w1.to(w1.dtype)
            del dh

            if do_split and g_mlp is not None:
                d_wg, d_wu, d_wd = _dense_mlp_slice_bwd(
                    x_mlp[:t0],
                    gate_full[:t0],
                    up_full[:t0],
                    g_mlp[:t0],
                    wg_c,
                    wu_c,
                    wd_c,
                    d_x_out=d_ffn1[:t0] if d_ffn1 is not None else None,
                    d_w_gate=d_wg,
                    d_w_up=d_wu,
                    d_w_down=d_wd,
                    needs_x=needs_ffn1,
                    needs_wg=needs_wg,
                    needs_wu=needs_wu,
                    needs_wd=needs_wd,
                )

            _wait_deepep_event(db_evt)
            if db_evt is not None:
                _record_on_current_stream(grad_ex, grad_w)
            del db_keep, dx_recv, dw_recv

        if n_tok == 0 and has_mlp_grad:
            if needs_wg and d_wg is None:
                d_wg = torch.zeros_like(wg_c)
            if needs_wu and d_wu is None:
                d_wu = torch.zeros_like(wu_c)
            if needs_wd and d_wd is None:
                d_wd = torch.zeros_like(wd_c)

        if d_wg is not None and d_wg.dtype != w_gate.dtype:
            d_wg = d_wg.to(w_gate.dtype)
        if d_wu is not None and d_wu.dtype != w_up.dtype:
            d_wu = d_wu.to(w_up.dtype)
        if d_wd is not None and d_wd.dtype != w_down.dtype:
            d_wd = d_wd.to(w_down.dtype)
        if grad_ex is not None and grad_ex.dtype != compute_dtype:
            grad_ex = grad_ex.to(compute_dtype)
        if grad_w is not None and grad_w.dtype != ctx.orig_weights_dtype:
            grad_w = grad_w.to(ctx.orig_weights_dtype)

        return (
            d_ffn1 if needs_ffn1 else None,
            grad_ex if needs_ex else None,
            None,
            grad_w if needs_w else None,
            d_wg if needs_wg else None,
            d_wu if needs_wu else None,
            d_wd if needs_wd else None,
            d_w1,
            d_w2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Public entry points & rank-local warmup (always before first DeepEP dispatch)
# ---------------------------------------------------------------------------


def _verify_device_count_plans(
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    intermediate: int,
    num_experts: int,
    caps: _QuackCaps,
) -> None:
    """Check that capacity-shaped operands leave every selected plan's live BF16 results unchanged."""
    num_experts = min(num_experts, 4)
    real_rows, capacity = 32, 96
    counts = [0] * num_experts
    counts[0] = real_rows // 2
    counts[-1] += real_rows // 2
    offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    cu = F.pad(offs, (1, 0))
    lpt = _build_lpt_permute(cu) if caps.need_lpt else None
    gen = torch.Generator(device=device).manual_seed(73)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype, generator=gen) * 0.125

    x, act, dh = (sample(capacity, dim) for dim in (hidden, intermediate, 2 * intermediate))
    for t in (x, act, dh):
        t[real_rows:].fill_(float("nan"))
    w1 = sample(num_experts, hidden, 2 * intermediate)
    w2 = sample(num_experts, intermediate, hidden)
    idx = (torch.arange(capacity, device=device, dtype=torch.int32) * 7) % real_rows
    idx[real_rows:] = real_rows

    def run(rows: int) -> tuple[torch.Tensor, ...]:
        x_in, a_in, dh_in = x[:rows], act[:rows], dh[:rows]
        gather = {"sorted_token_idx_i32": idx[:rows]}
        forward = (
            _varlen_m_gemm(x_in, w1, offs, cu, lpt, caps, op_kind="fc1", **gather),
            _varlen_m_gemm(a_in, w2, offs, cu, lpt, caps, op_kind="fc2"),
            _varlen_m_gemm(x_in, w2.transpose(1, 2), offs, cu, lpt, caps, op_kind="dx2", **gather),
            _varlen_m_gemm(dh_in, w1.transpose(1, 2), offs, cu, lpt, caps, op_kind="dx1"),
        )
        backward_args = {
            "sorted_token_idx": None,
            "sorted_token_idx_i32": idx[:rows],
            "may_have_empty": True,
            "recv_counts": tuple(counts) if rows == real_rows else None,
        }
        return (
            *(out[:real_rows] for out in forward),
            _varlen_k_dw1(x_in, dh_in, offs, cu, lpt, caps, **backward_args),
            _varlen_k_dw2(a_in, x_in, offs, cu, lpt, caps, **backward_args),
        )

    if not all(
        torch.isfinite(a).all().item() and torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(run(real_rows), run(capacity), strict=True)
    ):
        raise RuntimeError("QuACK capacity-shaped operands changed a live result")
    offs.zero_()
    cu.zero_()
    if any(torch.count_nonzero(grad).item() for grad in run(capacity)[-2:]):
        raise RuntimeError("QuACK capacity-shaped operands produced gradients with no assignments")


def _warm_device_count_kernels(
    idx: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    intermediate: int,
    dtype: torch.dtype,
    *,
    need_lpt: bool,
) -> None:
    real_rows = idx.shape[0] // 2
    device = idx.device
    # The terminal rank prefix may be an int32 slice with a four-byte alignment.
    valid_rows = torch.tensor([0, real_rows], dtype=torch.int32, device=device)[-1:]
    ends = torch.bincount(idx[:real_rows].reshape(-1).long(), minlength=num_experts).cumsum(0, dtype=torch.int32)
    _, _, sorted_weights, sorted_experts, offs, _, _, inv = _sort_routing_gemma4(
        idx,
        weights,
        num_experts,
        receive_prefixes=(valid_rows, ends),
        need_cu=True,
        need_lpt=need_lpt,
        need_tok_i32=True,
        need_tok_i64=False,
    )
    gate = torch.zeros((sorted_weights.numel(), 2 * intermediate), device=device, dtype=dtype)
    act = _geglu_tanh_fwd(gate, valid_rows=offs[-1:])
    _, ds, _ = _geglu_tanh_bwd_ds_aprime(
        gate, act, sorted_weights, compute_ds=True, compute_aprime=True, valid_rows=offs[-1:]
    )
    _scatter_weights_bwd(ds, idx, inv, sorted_experts, num_experts, valid_rows=valid_rows)


def warm_gemma4_sonic_moe_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
) -> None:
    """Compile SonicMoE Triton kernels, route-sort kernels, dense split GeGLU kernels, and probe/micro-select
    SM90 2-warpgroup QuACK configs on ``device`` BEFORE any EP dispatch."""
    if not sonic_moe_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype, hidden_size, intermediate_size, num_local_experts, top_k)
    if key in _warmed_sonic_keys:
        return
    _warmed_sonic_keys.add(key)

    fp8_warmed = warm_gemma4_fp8_grouped_mm(device, dtype, hidden_size, intermediate_size)
    if fp8_warmed:
        gate_up = torch.zeros((_WARMUP_TOKENS, 2 * intermediate_size), device=device, dtype=dtype)
        act = _geglu_tanh_fwd(gate_up)
        weights = torch.ones(_WARMUP_TOKENS, dtype=torch.float32, device=device)
        _geglu_tanh_bwd_ds_aprime(gate_up, act, weights, compute_ds=True, compute_aprime=True)

    # Probe QuACK capabilities + 2-WG micro-selector before entering any DeepEP barrier so every rank compiles up front.
    _get_quack_caps(
        device,
        dtype,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )

    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        if _halo_warm_route_sort is not None:
            _halo_warm_route_sort(top_k, num_local_experts, device)
        # Warm Gemma 4 native 3-launch CUDA counting sort (all needed LPT / int64 / index-dtype combos) before EP.
        if 0 < num_local_experts <= _SORT_MAX_LOCAL_EXPERTS:
            caps_w = _get_quack_caps(device, dtype)
            idx_base = (
                torch.arange(_WARMUP_TOKENS, device=device, dtype=torch.long).unsqueeze(1)
                + torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0)
            ) % num_local_experts
            w_warm = torch.full((_WARMUP_TOKENS, top_k), 1.0 / max(1, top_k), device=device, dtype=torch.float32)
            for idx_dt in dict.fromkeys((torch.long, _deepep_topk_idx_dtype(idx_base))):
                idx_warm = idx_base if idx_base.dtype == idx_dt else idx_base.to(idx_dt)
                for need_tok_i32 in dict.fromkeys((caps_w.need_tok_i32, caps_w.need_tok_i32 or fp8_warmed)):
                    _sort_routing_gemma4(
                        idx_warm,
                        w_warm,
                        num_local_experts,
                        None,
                        need_cu=caps_w.any_quack_enabled,
                        need_lpt=caps_w.need_lpt,
                        need_tok_i32=need_tok_i32,
                        need_tok_i64=caps_w.need_tok_i64,
                    )
            if (
                env_flag("HALO_GEMMA4_DEVICE_RECV_COUNTS", default=True)
                and triton is not None
                and 0 < top_k <= num_local_experts
                and _supports_device_count_math(caps_w)
            ):
                try:
                    _verify_device_count_plans(
                        device, dtype, hidden_size, intermediate_size, num_local_experts, caps_w
                    )
                    _warm_device_count_kernels(
                        idx_warm, w_warm, num_local_experts, intermediate_size, dtype, need_lpt=caps_w.need_lpt
                    )
                except Exception as exc:
                    logger.warning("Gemma 4 device-count warmup failed; using exact host counts: %s", exc)
                else:
                    _warmed_device_count_keys.add(key)
            del idx_base, w_warm
        # Warm dense split GeGLU fwd + bwd kernels.
        g_warm = torch.zeros((_WARMUP_TOKENS, intermediate_size), device=device, dtype=dtype)
        u_warm = torch.zeros((_WARMUP_TOKENS, intermediate_size), device=device, dtype=dtype)
        da_warm = _geglu_tanh_split_fwd(g_warm, u_warm)
        _geglu_tanh_split_bwd_recompute(g_warm, u_warm, da_warm, need_act=True, need_dgate=True, need_dup=True)
        del g_warm, u_warm, da_warm

        w1 = torch.zeros(
            (num_local_experts, hidden_size, 2 * intermediate_size), device=device, dtype=dtype, requires_grad=True
        )
        w2 = torch.zeros(
            (num_local_experts, intermediate_size, hidden_size), device=device, dtype=dtype, requires_grad=True
        )
        # Warm both small (<= GROUPED_MM_SMALL_TILE_DIM) and large (> GROUPED_MM_SMALL_TILE_DIM) rows-per-expert
        # regimes so neither F.grouped_mm nor QuACK compiles or lazy-loads inside a DeepEP dispatch..combine span.
        n_tok_small = max(_WARMUP_TOKENS, _cdiv(num_local_experts, max(1, top_k)))
        n_tok_large = _cdiv(num_local_experts * (GROUPED_MM_SMALL_TILE_DIM + 1), max(1, top_k))
        for n_tok in dict.fromkeys((n_tok_small, n_tok_large)):
            x = torch.zeros((n_tok, hidden_size), device=device, dtype=dtype, requires_grad=True)
            topk_idx = (
                torch.arange(n_tok, device=device, dtype=torch.long).unsqueeze(1)
                + torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0)
            ) % num_local_experts
            topk_w = torch.full((n_tok, top_k), 1.0 / top_k, device=device, dtype=torch.float32, requires_grad=True)
            out = _Gemma4SonicMoEFunction.apply(
                x, topk_idx, topk_w, w1, w2, None, num_local_experts, None, False, None
            )
            torch.autograd.grad(out.sum(), (x, topk_w, w1, w2))
        clear_moe_scratch_arenas()


def gemma4_sonic_moe_local(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    num_local_experts: int | None = None,
) -> torch.Tensor:
    """Run local (EP=1) SonicMoE exact-adjoint forward+backward directly on ``[T, H]`` tokens."""
    e_local = gate_up_proj.shape[0] if num_local_experts is None else num_local_experts
    return _Gemma4SonicMoEFunction.apply(
        hidden_states,
        top_k_index.long(),
        top_k_weights,
        gate_up_proj,
        down_proj,
        None,
        e_local,
        None,
        False,
        None,
    )


@torch.compiler.disable
def gemma4_parallel_ffn_forward(
    mlp: Any,
    experts: Any,
    ffn1_in: torch.Tensor,
    experts_in: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    pre_expert_gemm_hook: Callable[[], Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute Gemma 4 parallel dense MLP + EP routed experts via the 4/4 Dense-MLP Split-Sandwich on
    ``default_stream`` + DeepEP ``comm_stream`` (zero 3rd side stream). Returns ``(moe_out_flat, mlp_out_flat)``."""
    top_k_idx_long = top_k_index if top_k_index.dtype == torch.long else top_k_index.long()
    top_k_w_f32 = top_k_weights if top_k_weights.dtype in (torch.float32, torch.float64) else top_k_weights.float()
    dispatcher = experts.dispatcher
    num_local_experts = experts.experts_per_rank
    perf = getattr(experts, "_perf", torch.profiler.record_function)

    if experts_in.is_cuda:
        warm_gemma4_sonic_moe_kernels(
            experts_in.device,
            experts_in.dtype,
            hidden_size=experts_in.shape[-1],
            intermediate_size=experts.down_proj.shape[1],
            num_local_experts=num_local_experts,
            top_k=top_k_idx_long.shape[1],
        )

    if hasattr(experts, "_record_expert_load"):
        experts._record_expert_load(top_k_idx_long)
    if hasattr(experts, "_rank_uniform_dispatch_input"):
        experts_in = experts._rank_uniform_dispatch_input(experts_in, top_k_w_f32)

    is_default_perf = perf is torch.profiler.record_function
    eff_perf = None if (is_default_perf and not torch.autograd._profiler_enabled()) else perf
    allow_async = (
        experts_in.is_cuda
        and not dispatcher._noop
        and not torch.are_deterministic_algorithms_enabled()
        and is_default_perf
    )

    if not dispatcher._noop:
        dispatcher._ensure_buffer(experts_in.shape[0], top_k_idx_long.shape[1])

    ffn1_flat = ffn1_in.reshape(-1, ffn1_in.shape[-1])
    split_dense = _should_split_dense_mlp(
        ffn1_flat.shape[0],
        dispatcher,
        ep_size=getattr(experts, "ep_size", None),
    )
    return _Gemma4ParallelFFNFunction.apply(
        ffn1_flat,
        experts_in,
        top_k_idx_long,
        top_k_w_f32,
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        experts.gate_up_proj,
        experts.down_proj,
        dispatcher,
        num_local_experts,
        allow_async,
        eff_perf,
        split_dense,
        pre_expert_gemm_hook,
        not torch.is_grad_enabled(),  # The expert dW kernels need the bulk reduction order.
        gemma4_fp8_projection_window(layer_idx, num_layers),
    )


@torch.compiler.disable
def gemma4_sonic_ep_moe_forward(
    experts: Any,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    overlap_mlp_fn: Callable[[], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute ``EPGemma4MoELayer`` through SonicMoE exact-adjoint + async DeepEP overlap while preserving every
    ``EPMoELayerBase`` invariant (rank-local warmup, load accounting, rank-uniform grad leaf, buffer sizing, perf
    spans)."""
    top_k_idx_long = top_k_index if top_k_index.dtype == torch.long else top_k_index.long()
    top_k_w_f32 = top_k_weights if top_k_weights.dtype == torch.float32 else top_k_weights.float()
    dispatcher = experts.dispatcher
    num_local_experts = experts.experts_per_rank
    perf = getattr(experts, "_perf", torch.profiler.record_function)

    # 1. Rank-local warmup BEFORE dispatch (never compile inside the dispatch..combine span).
    if hidden_states.is_cuda:
        warm_gemma4_sonic_moe_kernels(
            hidden_states.device,
            hidden_states.dtype,
            hidden_size=hidden_states.shape[-1],
            intermediate_size=experts.down_proj.shape[1],
            num_local_experts=num_local_experts,
            top_k=top_k_idx_long.shape[1],
        )

    # 2. Preserve load-balancing accounting and rank-uniform autograd connectivity.
    if hasattr(experts, "_record_expert_load"):
        experts._record_expert_load(top_k_idx_long)
    if hasattr(experts, "_rank_uniform_dispatch_input"):
        hidden_states = experts._rank_uniform_dispatch_input(hidden_states, top_k_w_f32)

    # Disable async overlap when determinism or an EPSpanTimer (--comm_profile) is active.
    is_default_perf = perf is torch.profiler.record_function
    eff_perf = None if (is_default_perf and not torch.autograd._profiler_enabled()) else perf
    allow_async = (
        hidden_states.is_cuda
        and not dispatcher._noop
        and not torch.are_deterministic_algorithms_enabled()
        and is_default_perf
    )

    if not dispatcher._noop:
        dispatcher._ensure_buffer(hidden_states.shape[0], top_k_idx_long.shape[1])

    pre_dispatch = None
    mlp_out = None
    if overlap_mlp_fn is not None:
        if not dispatcher._noop:
            perf_ctx = eff_perf if eff_perf is not None else contextlib.nullcontext
            with perf_ctx("ep.dispatch"), torch.no_grad():
                pre_dispatch = _deepep_dispatch_async(
                    dispatcher, hidden_states, top_k_idx_long, top_k_w_f32, allow_async=allow_async
                )
        mlp_out = overlap_mlp_fn()

    moe_out = _Gemma4SonicMoEFunction.apply(
        hidden_states,
        top_k_idx_long,
        top_k_w_f32,
        experts.gate_up_proj,
        experts.down_proj,
        dispatcher,
        num_local_experts,
        pre_dispatch,
        allow_async,
        eff_perf,
        gemma4_fp8_projection_window(layer_idx, num_layers),
    )
    return moe_out, mlp_out


__all__ = [
    "SONIC_MOE_DTYPES",
    "clear_moe_scratch_arenas",
    "gemma4_fused_dense_mlp",
    "gemma4_parallel_ffn_forward",
    "gemma4_sonic_ep_moe_forward",
    "gemma4_sonic_moe_local",
    "is_gelu_tanh_activation",
    "sonic_moe_enabled",
    "sonic_quack_enabled",
    "warm_gemma4_sonic_moe_kernels",
]
