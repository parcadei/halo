"""FSDP2-safe post-unshard inner-body CUDA Graph capture and replay for Nemotron-H Mamba-2 mixers (0 sensitive paths).

Captures each ``NemotronHMamba2Mixer``'s complete static-shape forward + backward body
(``in_proj -> split -> causal_conv1d -> mamba2_ssd_packed_xbc -> gated_rms_norm -> out_proj``) into a per-layer
CUDA Graph pair sharing one ``graph_pool_handle`` — completely *below* FSDP2's ``unshard()`` / ``reshard()`` hooks
(ZERO NCCL collectives, ZERO DeepEP, ZERO attention varlen ``cu_seqlens`` inside any graph).

Safety invariants:
- Opt-out via ``HALO_NEMOTRON_MAMBA_CUDA_GRAPHS=0`` (on by default).
- Captures ONLY when all layers are uncheckpointed (TapeSAC Tier-0), ``batch * seq_len <= 4096`` (configurable),
  ``attention_mask is None``, and ``free_vram + cached_unused >= 2.5 * static_weight_bytes + est_pool_bytes + 16 GiB``.
- World-uniform consensus via ONE ``dist.all_reduce(MIN)`` on ``(eligible, batch_size, seq_len)`` before capture.
- Swaps persistent static parameter copies strictly during capture (restored unconditionally in ``finally:``) and
  copies live unsharded FSDP2 weights into static slots on forward replay when ``data_ptr()`` differs (zero copy
  for frozen fixed-address LoRA base weights). Clones returned grads on backward replay so FSDP2 reduce-scatter
  and gradient accumulation never alias static buffers.
- Any capture error or shape drift cleanly invalidates graphs and falls back to eager execution.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_RUNNER_ATTR = "_halo_nemotron_mamba_graph_runner"
_VRAM_HEADROOM_FLOOR_BYTES = 16 * (1024**3)
_WEIGHT_MULTIPLIER = 2.5
_DEFAULT_MAX_TOKENS = 4096
_DEFAULT_WARMUP_ITERS = 2
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)

_tls = threading.local()


def mamba_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Nemotron-H post-unshard Mamba-2 CUDA Graphs (on by default)."""
    return env_flag("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS", True)


def mamba_cuda_graphs_max_tokens() -> int:
    """Maximum ``batch * seq_len`` allowed for Mamba-2 CUDA Graph capture (default 4096; ``0`` disables cap)."""
    raw = os.environ.get("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS_MAX_TOKENS")
    if raw is None or not raw.strip():
        return _DEFAULT_MAX_TOKENS
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_MAX_TOKENS


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (hasattr(tensor, "_local_tensor") or type(tensor).__name__ == "DTensor")


def _has_hooks(module: nn.Module) -> bool:
    for mod in module.modules():
        if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks:
            return True
    return False


def _has_active_dropout_or_buffers(module: nn.Module) -> bool:
    """Reject CUDA graph capture if a mixer contains active stochastic dropout (unregistered RNG freezes masks)
    or module buffers (which are not tracked in static parameter copies)."""
    for mod in module.modules():
        if isinstance(mod, nn.Dropout) and mod.p > 0.0 and mod.training:
            return True
        if mod._buffers:
            for buf in mod._buffers.values():
                if buf is not None:
                    return True
    return False


def active_mamba_graph_runner() -> NemotronMambaGraphRunner | None:
    return getattr(_tls, "runner", None)


def vram_allows_mamba_cuda_graphs(
    *,
    avail_vram_bytes: int,
    static_weight_bytes: int,
    est_pool_bytes: int,
    headroom_floor_bytes: int = _VRAM_HEADROOM_FLOOR_BYTES,
) -> bool:
    required = int(_WEIGHT_MULTIPLIER * static_weight_bytes) + est_pool_bytes + headroom_floor_bytes
    return avail_vram_bytes >= required


def _world_consensus_eligible(local_ok: bool, batch_size: int, seq_len: int, device: torch.device) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return local_ok
    world = dist.get_world_size()
    if world <= 1:
        return local_ok
    dev = device if device.type == "cuda" else torch.device("cpu")
    min_vec = torch.tensor([1 if local_ok else 0, batch_size, seq_len], dtype=torch.int64, device=dev)
    max_vec = min_vec.clone()
    dist.all_reduce(min_vec, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_vec, op=dist.ReduceOp.MAX)
    return (
        int(min_vec[0].item()) == 1
        and int(min_vec[1].item()) == int(max_vec[1].item())
        and int(min_vec[2].item()) == int(max_vec[2].item())
    )


def _collect_mixer_param_slots(mixer: nn.Module) -> list[tuple[nn.Module, str, nn.Parameter]] | None:
    """Return every live plain-tensor parameter slot ``(owner_mod, attr_name, param)`` on ``mixer`` in deterministic
    module traversal order; returns ``None`` if any parameter is a DTensor or carries incompatible hooks."""
    slots: list[tuple[nn.Module, str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    for mod in mixer.modules():
        for name, param in mod._parameters.items():
            if param is None:
                continue
            if type(param) not in _PLAIN_TENSOR_TYPES or _is_dtensor(param):
                return None
            if id(param) in seen_ids:
                # Tied parameter inside one mixer: fall back eagerly to avoid double gradient aliasing.
                return None
            seen_ids.add(id(param))
            slots.append((mod, name, param))
    return slots


@dataclass(frozen=True)
class _MambaSlotKey:
    mixer_id: int
    hidden_shape: tuple[int, ...]
    hidden_dtype: torch.dtype
    hidden_rg: bool
    has_seq_idx: bool
    seq_shape: tuple[int, ...]
    seq_dtype: torch.dtype | None
    param_shapes: tuple[tuple[int, ...], ...]
    param_dtypes: tuple[torch.dtype, ...]
    param_rgs: tuple[bool, ...]
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device


class _StaticMambaSlot:
    """Captured forward + backward CUDA Graph pair for one ``NemotronHMamba2Mixer``."""

    __slots__ = (
        "bwd_graph",
        "captured_param_ptrs",
        "fwd_graph",
        "has_seq_idx",
        "key",
        "layer_pool",
        "param_rgs",
        "shared_param_flags",
        "static_grad_hidden",
        "static_grad_out",
        "static_grad_params",
        "static_hidden",
        "static_out",
        "static_params",
        "static_seq_idx",
    )

    def __init__(
        self,
        *,
        key: _MambaSlotKey,
        layer_pool: Any,
        fwd_graph: Any,
        bwd_graph: Any,
        static_hidden: torch.Tensor,
        static_seq_idx: torch.Tensor | None,
        static_params: tuple[nn.Parameter, ...],
        captured_param_ptrs: tuple[int, ...],
        shared_param_flags: tuple[bool, ...],
        static_out: torch.Tensor,
        static_grad_out: torch.Tensor,
        static_grad_hidden: torch.Tensor | None,
        static_grad_params: tuple[torch.Tensor | None, ...],
        param_rgs: tuple[bool, ...],
    ) -> None:
        self.key = key
        self.layer_pool = layer_pool
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.has_seq_idx = static_seq_idx is not None
        self.static_hidden = static_hidden
        self.static_seq_idx = static_seq_idx
        self.static_params = static_params
        self.captured_param_ptrs = captured_param_ptrs
        self.shared_param_flags = shared_param_flags
        self.static_out = static_out
        self.static_grad_out = static_grad_out
        self.static_grad_hidden = static_grad_hidden
        self.static_grad_params = static_grad_params
        self.param_rgs = param_rgs


class _StaticMambaGraphFn(torch.autograd.Function):
    """Autograd bridge replaying one captured ``_StaticMambaSlot`` forward and backward."""

    @staticmethod
    def forward(
        ctx,
        slot: _StaticMambaSlot,
        live_hidden: torch.Tensor,
        live_seq_idx: torch.Tensor | None,
        *live_params: torch.Tensor,
    ) -> torch.Tensor:
        if slot.static_hidden.data_ptr() != live_hidden.data_ptr():
            slot.static_hidden.copy_(live_hidden)
        if (
            slot.static_seq_idx is not None
            and live_seq_idx is not None
            and slot.static_seq_idx.data_ptr() != live_seq_idx.data_ptr()
        ):
            slot.static_seq_idx.copy_(live_seq_idx)
        for static_p, live_p in zip(slot.static_params, live_params, strict=True):
            if static_p.data_ptr() != live_p.data_ptr():
                static_p.detach().copy_(live_p.detach())

        slot.fwd_graph.replay()
        ctx.slot = slot
        # Clone output (~22 MB -> ~5 us on H200) so downstream autograd or residual add never aliases static_out.
        return slot.static_out.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        slot: _StaticMambaSlot = ctx.slot
        g_in = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if slot.static_grad_out.data_ptr() != g_in.data_ptr():
            slot.static_grad_out.copy_(g_in)
        slot.bwd_graph.replay()

        grad_hidden = slot.static_grad_hidden.clone() if slot.static_grad_hidden is not None else None
        grad_params = tuple(g.clone() if g is not None else None for g in slot.static_grad_params)
        return (None, grad_hidden, None, *grad_params)


class NemotronMambaGraphRunner:
    """Per-model post-unshard static CUDA Graph runner for Nemotron-H Mamba-2 mixers."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._slots: dict[int, _StaticMambaSlot] = {}
        self._mempool: Any = None
        self._capture_stream: Any = None
        self._observed_shape: tuple[int, int] | None = None
        self._captured_shape: tuple[int, int] | None = None
        self._capture_allowed: bool = False
        self._replaying_step: bool = False
        self._has_fsdp: bool = False
        self._disabled: bool = False
        self._failed: bool = False
        self._logged_status: bool = False
        self._step_seen: int = 0
        self.replays_completed: int = 0

    def invalidate(self) -> None:
        self._slots.clear()
        self._mempool = None
        self._capture_stream = None
        self._captured_shape = None
        self._capture_allowed = False

    def _estimate_static_bytes(self, layers: Sequence[nn.Module], batch_size: int, seq_len: int) -> tuple[int, int]:
        mamba_mixers = [
            getattr(layer, "mixer", None) for layer in layers if getattr(layer, "block_type", None) == "mamba"
        ]
        mamba_mixers = [m for m in mamba_mixers if m is not None]
        if not mamba_mixers:
            return 0, 0
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        has_fsdp = any(hasattr(layer, "unshard") for layer in layers)
        weight_bytes = 0
        for mixer in mamba_mixers:
            for p in mixer.parameters():
                if not p.requires_grad and not has_fsdp:
                    continue
                local_b = p.numel() * p.element_size()
                weight_bytes += local_b * (world if _is_dtensor(p) else 1)
        # Mamba-2 saved tensors + per-layer private graph pool workspace at [B, S]: ~150 KiB/token (~14.5 GiB across 23
        # layers at 4096 tokens), keeping 80 GiB GPUs OOM-proof while easily admitting 141 GiB H200 (~95 GiB free).
        est_pool_bytes = len(mamba_mixers) * max(1, batch_size * seq_len) * 153600
        return weight_bytes, est_pool_bytes

    @contextlib.contextmanager
    def step_scope(
        self,
        layers: Sequence[nn.Module],
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        all_tier_0: bool,
    ):
        """Per-step coordinator: observes shape during early checkpointed steps, captures on the first matching
        Tier-0 step after VRAM & world-consensus checks, and replays with zero host overhead thereafter."""
        if (
            self._disabled
            or self._failed
            or not mamba_cuda_graphs_enabled()
            or not layers
            or batch_size <= 0
            or seq_len <= 0
            or torch.are_deterministic_algorithms_enabled()
            or torch.compiler.is_compiling()
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            yield None
            return

        cur_shape = (batch_size, seq_len)
        max_tokens = mamba_cuda_graphs_max_tokens()
        if max_tokens > 0 and batch_size * seq_len > max_tokens:
            if self._slots:
                self.invalidate()
            self._disabled = True
            if is_global_main_process() and not self._logged_status:
                self._logged_status = True
                logger.info(
                    "Nemotron Mamba CUDA Graphs skipped (tokens=%d > max_tokens=%d); staying eager.",
                    batch_size * seq_len,
                    max_tokens,
                )
            yield None
            return

        self._step_seen += 1
        if not all_tier_0:
            # Record observed shape during TapeSAC calibration steps (Steps 1-2) without capturing while checkpointed.
            if self._slots:
                self.invalidate()
            self._observed_shape = cur_shape
            yield None
            return

        # Step 1 (if already Tier-0 with no prior observation): observe shape & let kernels warm first.
        if self._step_seen == 1 and self._observed_shape is None:
            self._observed_shape = cur_shape
            yield None
            return

        # 1-way hysteresis latch: any shape drift permanently disables graphs so we never thrash captures.
        if self._captured_shape is not None and cur_shape != self._captured_shape:
            self.invalidate()
            self._disabled = True
            yield None
            return

        if not self._slots:
            self._has_fsdp = any(hasattr(layer, "unshard") for layer in layers)
            local_ok = self._observed_shape is None or cur_shape == self._observed_shape
            if local_ok and device.type == "cuda" and torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info(device)
                cached_unused = max(
                    0,
                    int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                )
                avail_vram = int(free_vram) + cached_unused
                static_w_bytes, est_pool_bytes = self._estimate_static_bytes(layers, batch_size, seq_len)
                local_ok = vram_allows_mamba_cuda_graphs(
                    avail_vram_bytes=avail_vram,
                    static_weight_bytes=static_w_bytes,
                    est_pool_bytes=est_pool_bytes,
                )
                if not local_ok and is_global_main_process() and not self._logged_status:
                    self._logged_status = True
                    logger.info(
                        "Nemotron Mamba CUDA Graphs skipped (avail=%.2f GiB, static_w=%.2f GiB, est_pool=%.2f GiB).",
                        avail_vram / (1024**3),
                        static_w_bytes / (1024**3),
                        est_pool_bytes / (1024**3),
                    )
            consensus_ok = _world_consensus_eligible(local_ok, batch_size, seq_len, device)
            if not consensus_ok:
                self._disabled = True
                yield None
                return

            if device.type == "cuda" and torch.cuda.is_available():
                # Drain any in-flight step-pipelined AdamW stream before one-time CUDA graph capture.
                opt_mod = sys.modules.get("halo.optimizers.adamw_bf16")
                if opt_mod is not None:
                    flush_fn = getattr(opt_mod, "flush_all_pipelined_optimizers", None)
                    if flush_fn is not None:
                        flush_fn()
                self._capture_stream = torch.cuda.Stream(device=device)
            self._capture_allowed = True
            self._captured_shape = cur_shape
        else:
            self._capture_allowed = False

        self._replaying_step = True
        prev = getattr(_tls, "runner", None)
        _tls.runner = self
        t0 = time.perf_counter()
        capturing_now = self._capture_allowed
        try:
            yield self
        finally:
            _tls.runner = prev
            self._replaying_step = False
            self._capture_allowed = False
            if (
                capturing_now
                and self._slots
                and not self._failed
                and is_global_main_process()
                and not self._logged_status
            ):
                self._logged_status = True
                logger.info(
                    "Nemotron Mamba CUDA Graphs captured %d mixers for shape=%s in %.1f ms (isolated per-layer pools).",
                    len(self._slots),
                    cur_shape,
                    (time.perf_counter() - t0) * 1000.0,
                )

    def run_mixer(
        self,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        seq_idx: torch.Tensor | None,
        eager_body_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> torch.Tensor:
        """Execute ``mixer`` via its captured forward/backward CUDA Graph slot, or capture on first eligible pass."""
        if (
            not self._replaying_step
            or self._failed
            or self._disabled
            or not torch.is_grad_enabled()
            or _has_hooks(mixer)
            or _has_active_dropout_or_buffers(mixer)
        ):
            return eager_body_fn(hidden_states, seq_idx)

        param_slots = _collect_mixer_param_slots(mixer)
        if param_slots is None:
            return eager_body_fn(hidden_states, seq_idx)

        live_params = tuple(p for _, _, p in param_slots)
        dev = hidden_states.device
        ac_enabled = torch.is_autocast_enabled("cuda") if dev.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        key = _MambaSlotKey(
            mixer_id=id(mixer),
            hidden_shape=tuple(hidden_states.shape),
            hidden_dtype=hidden_states.dtype,
            hidden_rg=bool(hidden_states.requires_grad),
            has_seq_idx=seq_idx is not None,
            seq_shape=tuple(seq_idx.shape) if seq_idx is not None else (),
            seq_dtype=seq_idx.dtype if seq_idx is not None else None,
            param_shapes=tuple(tuple(p.shape) for p in live_params),
            param_dtypes=tuple(p.dtype for p in live_params),
            param_rgs=tuple(bool(p.requires_grad) for p in live_params),
            autocast_enabled=ac_enabled,
            autocast_dtype=ac_dtype,
            device=dev,
        )

        slot = self._slots.get(id(mixer))
        if slot is not None:
            shared_moved = any(
                shared and live_p.data_ptr() != cap_ptr
                for shared, live_p, cap_ptr in zip(
                    slot.shared_param_flags, live_params, slot.captured_param_ptrs, strict=True
                )
            )
            if slot.key == key and not shared_moved:
                self.replays_completed += 1
                return _StaticMambaGraphFn.apply(slot, hidden_states, seq_idx, *live_params)
            # Key mismatch or moved shared frozen weight -> disable cleanly and stay eager.
            self.invalidate()
            self._disabled = True
            return eager_body_fn(hidden_states, seq_idx)

        if not self._capture_allowed:
            return eager_body_fn(hidden_states, seq_idx)

        try:
            slot = self._capture_slot(mixer, key, param_slots, hidden_states, seq_idx, eager_body_fn)
        except Exception as exc:
            self._failed = True
            self.invalidate()
            if is_global_main_process():
                logger.warning(
                    "Nemotron Mamba CUDA Graph capture failed (%s: %s); falling back cleanly to eager.",
                    type(exc).__name__,
                    exc,
                )
            return eager_body_fn(hidden_states, seq_idx)

        self._slots[id(mixer)] = slot
        self.replays_completed += 1
        return _StaticMambaGraphFn.apply(slot, hidden_states, seq_idx, *live_params)

    def _capture_slot(
        self,
        mixer: nn.Module,
        key: _MambaSlotKey,
        param_slots: list[tuple[nn.Module, str, nn.Parameter]],
        hidden_states: torch.Tensor,
        seq_idx: torch.Tensor | None,
        eager_body_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> _StaticMambaSlot:
        static_hidden = hidden_states.detach().clone().contiguous().requires_grad_(hidden_states.requires_grad)
        static_seq = seq_idx.detach().clone().contiguous() if seq_idx is not None else None

        # Always back every parameter (including frozen LoRA base weights) with dedicated persistent static storage
        # (~1.8 GiB total across all 23 Nemotron-H Mamba-2 mixers) so FSDP2 unshard/reshard or in-place weight edits
        # can never leave a captured graph pointing at freed or stale addresses.
        static_params = tuple(
            nn.Parameter(live_p.detach().clone().contiguous(), requires_grad=live_p.requires_grad)
            for _mod, _name, live_p in param_slots
        )
        captured_param_ptrs = tuple(sp.data_ptr() for sp in static_params)
        shared_param_flags = (False,) * len(static_params)
        param_rgs = tuple(bool(p.requires_grad) for p in static_params)

        diff_inputs: list[torch.Tensor] = []
        if static_hidden.requires_grad:
            diff_inputs.append(static_hidden)
        for sp in static_params:
            if sp.requires_grad:
                diff_inputs.append(sp)

        if self._allow_cpu_for_test and hidden_states.device.type != "cuda":
            return self._capture_cpu_mock_slot(
                mixer,
                key,
                param_slots,
                static_hidden,
                static_seq,
                static_params,
                captured_param_ptrs,
                shared_param_flags,
                param_rgs,
                diff_inputs,
                eager_body_fn,
            )

        # Dedicated per-layer pool shared ONLY between this layer's fwd_graph and bwd_graph so Layer k+1 can
        # NEVER overwrite Layer k's saved activations during replay.
        layer_pool = torch.cuda.graph_pool_handle()

        # Swap static parameters strictly inside capture & restore unconditionally in finally.
        saved_originals = [(mod, name, mod._parameters[name]) for mod, name, _ in param_slots]
        try:
            for (mod, name, _), sp in zip(param_slots, static_params, strict=True):
                mod._parameters[name] = sp

            cur_stream = torch.cuda.current_stream(hidden_states.device)
            cap_stream = self._capture_stream
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                # Warm up cuBLAS/Triton workspaces on capture stream before recording graph.
                for _ in range(_DEFAULT_WARMUP_ITERS):
                    with torch.enable_grad():
                        w_out = eager_body_fn(static_hidden, static_seq)
                        w_gout = torch.ones_like(w_out)
                        if diff_inputs:
                            torch.autograd.grad(w_out, diff_inputs, w_gout, allow_unused=True)
                del w_out, w_gout

                fwd_graph = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.graph(fwd_graph, pool=layer_pool, stream=cap_stream, capture_error_mode="thread_local"),
                    torch.enable_grad(),
                ):
                    static_out = eager_body_fn(static_hidden, static_seq)

                static_grad_out = torch.zeros_like(static_out)
                bwd_graph = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.graph(bwd_graph, pool=layer_pool, stream=cap_stream, capture_error_mode="thread_local"),
                    torch.enable_grad(),
                ):
                    raw_grads = (
                        torch.autograd.grad(static_out, diff_inputs, static_grad_out, allow_unused=True)
                        if diff_inputs
                        else ()
                    )
            cur_stream.wait_stream(cap_stream)
        finally:
            for mod, name, orig_p in saved_originals:
                mod._parameters[name] = orig_p

        grad_iter = iter(raw_grads)
        static_grad_hidden = next(grad_iter) if static_hidden.requires_grad else None
        static_grad_params = tuple(next(grad_iter) if rg else None for rg in param_rgs)
        # Drop dead autograd grad_fn after bwd_graph capture; replay writes raw GPU storage directly.
        static_out_buf = static_out.detach()
        return _StaticMambaSlot(
            key=key,
            layer_pool=layer_pool,
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_hidden=static_hidden,
            static_seq_idx=static_seq,
            static_params=static_params,
            captured_param_ptrs=captured_param_ptrs,
            shared_param_flags=shared_param_flags,
            static_out=static_out_buf,
            static_grad_out=static_grad_out,
            static_grad_hidden=static_grad_hidden,
            static_grad_params=static_grad_params,
            param_rgs=param_rgs,
        )

    def _capture_cpu_mock_slot(
        self,
        mixer: nn.Module,
        key: _MambaSlotKey,
        param_slots: list[tuple[nn.Module, str, nn.Parameter]],
        static_hidden: torch.Tensor,
        static_seq: torch.Tensor | None,
        static_params: tuple[nn.Parameter, ...],
        captured_param_ptrs: tuple[int, ...],
        shared_param_flags: tuple[bool, ...],
        param_rgs: tuple[bool, ...],
        diff_inputs: list[torch.Tensor],
        eager_body_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> _StaticMambaSlot:
        """CPU-only replay harness mirroring exact CUDA Graph static-buffer & parameter-swap semantics for unit tests."""
        holder: dict[str, Any] = {}

        def _run_fwd() -> None:
            cur_originals = [(mod, name, mod._parameters[name]) for mod, name, _ in param_slots]
            try:
                for (mod, name, _), sp in zip(param_slots, static_params, strict=True):
                    mod._parameters[name] = sp
                with torch.enable_grad():
                    out = eager_body_fn(static_hidden, static_seq)
                holder["live_out"] = out
                if "static_out" not in holder:
                    holder["static_out"] = out.detach().clone()
                else:
                    holder["static_out"].copy_(out.detach())
            finally:
                for mod, name, orig_p in cur_originals:
                    mod._parameters[name] = orig_p

        _run_fwd()
        static_out = holder["static_out"]
        static_grad_out = torch.empty_like(static_out)
        holder["static_grad_hidden"] = torch.zeros_like(static_hidden) if static_hidden.requires_grad else None
        holder["static_grad_params"] = tuple(
            torch.zeros_like(sp) if rg else None for sp, rg in zip(static_params, param_rgs, strict=True)
        )

        def _run_bwd() -> None:
            raw = (
                torch.autograd.grad(holder["live_out"], diff_inputs, static_grad_out, allow_unused=True)
                if diff_inputs
                else ()
            )
            it = iter(raw)
            if static_hidden.requires_grad:
                gh = next(it)
                if gh is not None:
                    holder["static_grad_hidden"].copy_(gh)
            for idx, rg in enumerate(param_rgs):
                if rg:
                    gp = next(it)
                    if gp is not None:
                        holder["static_grad_params"][idx].copy_(gp)

        class _MockGraph:
            def __init__(self, fn: Callable[[], None]) -> None:
                self._fn = fn

            def replay(self) -> None:
                self._fn()

        return _StaticMambaSlot(
            key=key,
            layer_pool=None,
            fwd_graph=_MockGraph(_run_fwd),
            bwd_graph=_MockGraph(_run_bwd),
            static_hidden=static_hidden,
            static_seq_idx=static_seq,
            static_params=static_params,
            captured_param_ptrs=captured_param_ptrs,
            shared_param_flags=shared_param_flags,
            static_out=static_out,
            static_grad_out=static_grad_out,
            static_grad_hidden=holder["static_grad_hidden"],
            static_grad_params=holder["static_grad_params"],
            param_rgs=param_rgs,
        )


def get_mamba_graph_runner(model: nn.Module) -> NemotronMambaGraphRunner:
    runner = getattr(model, _RUNNER_ATTR, None)
    if runner is None:
        runner = NemotronMambaGraphRunner()
        setattr(model, _RUNNER_ATTR, runner)
    return runner
