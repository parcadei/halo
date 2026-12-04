"""Piecewise static-shape CUDA Graph runner for Inkling 2 and Inkling-2-Mini looped decoder layers.

In Inkling-2-Mini, 24 physical layers execute 48 decoder-layer invocations per step (6 pre + 12 looped x 3 passes +
6 post). Only two seams per invocation are shape-dynamic or async-offloaded across steps:
1. Attention core (``inkling2_relative_attention``, which handles variable packed-document ``cu_seqlens`` / distant
   prefix splits on full layers), and
2. MoE experts (SonicMoE QuACK grouped GEMMs + optional ``TIER_OFFLOAD`` PCIe DMA).

Everything else in each invocation -- Piece A (AttnRes + 3-way MessageGate + packed QKVR/KV LoRA + L2Clip +
ShortConv+Norm), Piece B (SigmoidMul + O-LoRA + post-attention ShortConv + block-boundary residual + MLP AttnRes +
MLP MessageGate), and Piece C (post-MLP ShortConv + mixed-dtype residual add) -- has static shapes per invocation
index ``call_idx`` (even when ``position_ids`` restarts on packed SFT batches).

Capturing all ``3 * N_calls`` pieces in one lifetime-isomorphic 2-phase pass over a single shared
``graph_pool_handle`` (deduplicating static ``block_states`` per block group and aliasing ``gate_raw`` / ``residual``
between adjacent pieces) collapses ~4,000 Python/CUDA kernel launches per step into static graph replays while
preserving exact looped multi-pass gradient accumulation, ``zero_grad(set_to_none=True|False)``, and automatic eager
fallback on shape drift, distributed/DTensor parameters, hooks, low VRAM headroom, or capture errors."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_WARMUP_ITERS = 2
# Reserve >=20 GiB above the estimated capture pool for eager Seam 1/2 activations (attention + MoE) and allocator
# headroom. Measured on Hopper H200 (139.8 GiB): Inkling-2-Mini 48-call capture pool is 40.52 GiB at 4096 tokens
# (~10.13 MiB/tok, ~48x sum(x_nbytes)) and 80.95 GiB at 8192 tokens (~10.12 MiB/tok).
_DEFAULT_MIN_FREE_GB = 20.0
_DEFAULT_MAX_TOKENS = 4096
_DEFAULT_MONOLITHIC_MAX_TOKENS = 8192
INKLING2_SEAM_MAX_TOKENS = 4096
_EST_POOL_PER_X_BYTES_MULT = 50
# Measured live on Hopper H200 (139.8 GiB) Inkling-2-Mini 48-call eager TIER_0: 29.43 GiB at 4k (~34.9x sum(x_bytes))
# and 54.91 GiB at 8k (~32.5x sum(x_bytes)). Monolithic / segment capture eliminates the 96 piecewise d_block_states
# boundary buffers, so ~36x x_bytes per uncompressed call plus ~8x x_bytes per compressed (in-graph checkpointed) call
# plus ~10x x_bytes per full-attention seam bounds total pool usage conservatively with >=20 GiB safety reserve.
_MONO_UNCOMPRESSED_CALL_MULT = 38
_MONO_COMPRESSED_CALL_MULT = 8
_MONO_SEAM_MULT = 10
_MONO_BASE_SCRATCH_MULT = 48
_POS_I32_CACHE_ATTR = "_inkling2_pos_i32_cache"
_GRAPH_FORCE_POS_ATTR = "_halo_graph_force_pos"
_tls = threading.local()


def static_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Inkling 2 piecewise static-shape CUDA Graphs (enabled by default)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def monolithic_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Inkling 2 monolithic/segment-chained backbone CUDA Graphs (enabled by default)."""
    if not static_cuda_graphs_enabled():
        return False
    raw = os.environ.get("HALO_MONOLITHIC_CUDA_GRAPHS", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _max_monolithic_capture_tokens() -> int:
    """Maximum ``batch_size * seq_len`` tokens eligible for monolithic backbone CUDA Graph capture (default 8192;
    0 disables the token cap; still bounded by live pre-capture VRAM headroom + in-graph pool compression)."""
    raw = os.environ.get("HALO_MONOLITHIC_CUDA_GRAPHS_MAX_TOKENS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return _DEFAULT_MONOLITHIC_MAX_TOKENS


def _estimate_monolithic_pool_bytes(
    *,
    num_calls: int,
    x_bytes: int,
    n_compressed: int = 0,
    n_seams: int = 0,
) -> int:
    """Estimate private CUDA Graph pool VRAM for a monolithic/segment-chained Inkling 2 backbone capture."""
    n_comp = max(0, min(int(n_compressed), int(num_calls)))
    n_uncomp = max(0, int(num_calls) - n_comp)
    mult = (
        n_uncomp * _MONO_UNCOMPRESSED_CALL_MULT
        + n_comp * _MONO_COMPRESSED_CALL_MULT
        + max(0, int(n_seams)) * _MONO_SEAM_MULT
        + _MONO_BASE_SCRATCH_MULT
    )
    return mult * max(0, int(x_bytes))


def _solve_monolithic_compression(
    *,
    num_calls: int,
    max_compressible: int,
    x_bytes: int,
    avail_bytes: int,
    reserve_bytes: int,
    n_seams: int = 0,
) -> tuple[bool, int, int]:
    """Return ``(fits, n_compress, est_pool_bytes)`` choosing 0 recompute when pure ``TIER_0`` fits inside
    ``avail_bytes - reserve_bytes``, otherwise the minimum number of in-graph checkpointed sliding calls
    (``<= max_compressible``) required to stay strictly within VRAM headroom."""
    budget = int(avail_bytes) - int(reserve_bytes)
    est_t0 = _estimate_monolithic_pool_bytes(num_calls=num_calls, x_bytes=x_bytes, n_compressed=0, n_seams=n_seams)
    if budget <= 0:
        return False, 0, est_t0
    if est_t0 <= budget:
        return True, 0, est_t0
    per_call_saving = (_MONO_UNCOMPRESSED_CALL_MULT - _MONO_COMPRESSED_CALL_MULT) * max(1, int(x_bytes))
    deficit = est_t0 - budget
    needed = (deficit + per_call_saving - 1) // per_call_saving
    cap = max(0, min(int(max_compressible), int(num_calls)))
    if needed > cap:
        est_min = _estimate_monolithic_pool_bytes(
            num_calls=num_calls, x_bytes=x_bytes, n_compressed=cap, n_seams=n_seams
        )
        return False, cap, est_min
    est_chosen = _estimate_monolithic_pool_bytes(
        num_calls=num_calls, x_bytes=x_bytes, n_compressed=needed, n_seams=n_seams
    )
    return True, int(needed), est_chosen


def _min_free_capture_bytes() -> int:
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_MIN_FREE_GB", "").strip()
    if raw:
        try:
            return max(0, int(float(raw) * (1 << 30)))
        except ValueError:
            pass
    return int(_DEFAULT_MIN_FREE_GB * (1 << 30))


def _max_capture_tokens() -> int:
    """Maximum ``batch_size * seq_len`` tokens eligible for static piecewise CUDA Graph capture (default 4096;
    0 disables the token cap)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return _DEFAULT_MAX_TOKENS


def _max_capture_seq_len() -> int:
    """Optional explicit per-sequence cap (``HALO_STATIC_CUDA_GRAPHS_MAX_SEQ``; default 0 defers to
    ``HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS``)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_MAX_SEQ", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 0


def _estimate_capture_pool_bytes(sig: Inkling2CaptureSignature) -> int:
    """Estimate CUDA Graph mempool + static boundary buffer VRAM needed to capture ``sig``.

    Measured on Inkling-2-Mini (48 calls, H=2304, bf16): ``40.52 GiB`` at ``4096x1`` and ``80.95 GiB`` at ``8192x1``
    (~48x ``sum(x_nbytes)`` for the mempool plus ~1x for static boundary buffers). Using ``50 * sum(x_nbytes)`` tracks
    observed usage within ~4% across sequence lengths while adapting to any hidden size, dtype, and call count.
    """
    x_bytes = 0
    for obs in sig.calls:
        x_bytes += math.prod(obs.x_shape) * obs.x_dtype.itemsize
    return _EST_POOL_PER_X_BYTES_MULT * x_bytes


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (
        hasattr(tensor, "_local_tensor") or hasattr(tensor, "to_local") or type(tensor).__name__ == "DTensor"
    )


def _has_any_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


def _check_single_gpu_plain_model(layers: Sequence[nn.Module]) -> tuple[bool, str]:
    """Verify static CUDA Graph eligibility on single-GPU plain CUDA models.

    Hook checks apply ONLY to the layer root and captured Pieces A/B/C submodules, excluding ``layer.mlp`` (and its
    children such as ``layer.mlp.gate`` / ``layer.mlp.experts``), which execute eagerly in Seam 2 outside every CUDA
    graph and legitimately host router/MoE metric hooks."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False, f"distributed world_size={dist.get_world_size()} > 1"
    for layer_idx, layer in enumerate(layers):
        for name, sub in layer.named_modules():
            if name == "mlp" or name.startswith("mlp."):
                continue
            if _has_any_hooks(sub):
                loc = f"layers[{layer_idx}].{name}" if name else f"layers[{layer_idx}]"
                return False, f"module hook on captured submodule {loc}"
        for p_name, param in layer.named_parameters():
            if _is_dtensor(param):
                return False, f"DTensor parameter layers[{layer_idx}].{p_name}"
            if not param.is_cuda:
                return False, f"non-CUDA parameter layers[{layer_idx}].{p_name} ({param.device})"
        for b_name, buf in layer.named_buffers():
            if _is_dtensor(buf):
                return False, f"DTensor buffer layers[{layer_idx}].{b_name}"
            if buf.requires_grad:
                return False, f"trainable buffer layers[{layer_idx}].{b_name}"
    return True, ""


def _is_single_gpu_plain_model(layers: Sequence[nn.Module]) -> bool:
    """Strictly restrict static CUDA Graphs to single-GPU non-FSDP2/non-DTensor models without hooks on captured
    Pieces A/B/C submodules (excluding eager ``layer.mlp`` Seam 2)."""
    return _check_single_gpu_plain_model(layers)[0]


@dataclass(frozen=True)
class CallObservation:
    """Exact tensor shapes, dtypes, grad flags, and block-state group observed for one decoder-layer invocation."""

    call_idx: int
    layer_id: int
    is_full: bool
    is_loop: bool
    x_shape: tuple[int, ...]
    x_dtype: torch.dtype
    x_requires_grad: bool
    bs_shape: tuple[int, ...]
    bs_dtype: torch.dtype
    bs_requires_grad: bool
    bs_group: int
    has_messages: bool
    msg_shape: tuple[int, ...]
    msg_dtype: torch.dtype
    msg_requires_grad: bool
    gate_shape: tuple[int, ...]
    gate_dtype: torch.dtype
    gate_requires_grad: bool
    attn_out_shape: tuple[int, ...]
    attn_out_dtype: torch.dtype
    attn_out_requires_grad: bool
    residual_shape: tuple[int, ...]
    residual_dtype: torch.dtype
    residual_requires_grad: bool
    mlp_out_shape: tuple[int, ...]
    mlp_out_dtype: torch.dtype
    mlp_out_requires_grad: bool
    pos_shape: tuple[int, ...]
    pos_dtype: torch.dtype
    device: torch.device


@dataclass(frozen=True)
class Inkling2CaptureSignature:
    """Immutable key identifying a captured Inkling 2 looped static-shape execution regime."""

    num_calls: int
    batch_size: int
    seq_len: int
    pos_shape: tuple[int, ...]
    pos_dtype: torch.dtype
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device
    calls: tuple[CallObservation, ...]
    eager_calls: tuple[int, ...] = ()


class _StaticGraphSlot:
    """Captured forward+backward CUDA graph pair and static IO surfaces for one subgraph.

    Held off any per-slot ``autograd.Function`` subclass so dropping a slot frees its CUDA graphs deterministically
    by reference count rather than waiting on cyclic GC."""

    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_user_inputs",
        "static_outputs",
        "static_grad_outputs",
        "static_grad_inputs",
        "trainable_params",
        "param_grad_pairs",
        "single_output",
    )

    def __init__(
        self,
        *,
        fwd_graph,
        bwd_graph,
        static_user_inputs: tuple[torch.Tensor, ...],
        static_outputs: tuple[torch.Tensor, ...],
        static_grad_outputs: tuple[torch.Tensor | None, ...],
        static_grad_inputs: tuple[torch.Tensor | None, ...],
        trainable_params: tuple[nn.Parameter, ...],
        single_output: bool,
    ) -> None:
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_user_inputs = static_user_inputs
        self.static_outputs = static_outputs
        self.static_grad_outputs = static_grad_outputs
        self.static_grad_inputs = static_grad_inputs
        self.trainable_params = trainable_params
        self.single_output = single_output

        n_user = len(static_user_inputs)
        pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
        for idx, param in enumerate(trainable_params):
            g_buf = static_grad_inputs[n_user + idx]
            if g_buf is not None:
                pairs.append((param, g_buf))
        self.param_grad_pairs = tuple(pairs)


class _StaticGraphSlotFn(torch.autograd.Function):
    """Module-level zero-cycle autograd bridge executing a captured :class:`_StaticGraphSlot`."""

    @staticmethod
    def forward(ctx, slot: _StaticGraphSlot, skip_copy_mask: int, *all_inputs: torch.Tensor):
        ctx.slot = slot
        n_user = len(slot.static_user_inputs)
        for i in range(n_user):
            if skip_copy_mask & (1 << i):
                continue
            dst = slot.static_user_inputs[i]
            src = all_inputs[i]
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        slot.fwd_graph.replay()
        if slot.single_output:
            return slot.static_outputs[0].detach()
        return tuple(o.detach() for o in slot.static_outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        slot: _StaticGraphSlot = ctx.slot
        for dst, grad in zip(slot.static_grad_outputs, grads, strict=True):
            if dst is None:
                continue
            if grad is None:
                dst.zero_()
            elif dst.data_ptr() != grad.data_ptr():
                dst.copy_(grad)

        # Prevent gradient-accumulation aliasing: if a previous pass/microbatch's AccumulateGrad aliased ``param.grad``
        # directly to ``g_buf``, clone before replay overwrites ``g_buf``.
        for param, g_buf in slot.param_grad_pairs:
            if param.grad is not None and param.grad.data_ptr() == g_buf.data_ptr():
                param.grad = param.grad.clone()

        slot.bwd_graph.replay()
        return (None, None, *(b.detach() if b is not None else None for b in slot.static_grad_inputs))


def unique_trainable_params(modules: Sequence[nn.Module | None]) -> tuple[nn.Parameter, ...]:
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return tuple(params)


def _all_layer_param_guards(layers: Sequence[nn.Module]) -> tuple[tuple[nn.Parameter, int, bool], ...]:
    seen: set[int] = set()
    guards: list[tuple[nn.Parameter, int, bool]] = []
    for layer in layers:
        for p in layer.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                guards.append((p, p.data_ptr(), bool(p.requires_grad)))
    return tuple(guards)


def _validate_param_guards(guards: tuple[tuple[nn.Parameter, int, bool], ...]) -> bool:
    for p, expected_ptr, expected_rg in guards:
        if p.data_ptr() != expected_ptr or bool(p.requires_grad) != expected_rg:
            return False
    return True


def _capture_slots_two_phase(
    *,
    specs: Sequence[
        tuple[
            Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
            tuple[torch.Tensor, ...],
            tuple[nn.Parameter, ...],
            bool,
        ]
    ],
    autocast_enabled: bool,
    autocast_dtype: torch.dtype | None,
    device: torch.device,
    num_warmup_iters: int = _DEFAULT_WARMUP_ITERS,
    fwd_input_links: dict[int, tuple[tuple[int, int, int], ...]] | None = None,
    inherit_link_requires_grad: bool = False,
) -> tuple[_StaticGraphSlot, ...]:
    """Capture ``N`` ordered subgraphs in two lifetime-isomorphic phases over ONE shared ``graph_pool_handle``:
    Phase 1 captures forwards ``0..N-1`` holding saved activations alive (disjoint memory per invocation, including
    across looped passes reusing the same physical layer); Phase 2 captures backwards ``N-1..0`` in reverse order,
    retaining disjoint ``static_grad_inputs`` buffers for every invocation while immediately releasing each forward
    autograd graph after its backward capture completes."""
    n_slots = len(specs)
    mempool = torch.cuda.graph_pool_handle()
    fwd_graphs = [torch.cuda.CUDAGraph() for _ in range(n_slots)]
    bwd_graphs = [torch.cuda.CUDAGraph() for _ in range(n_slots)]

    ac_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=autocast_dtype if autocast_dtype is not None else torch.bfloat16,
            cache_enabled=False,
        )
        if autocast_enabled
        else torch.amp.autocast(device_type="cuda", enabled=False)
    )

    torch.cuda.synchronize(device)
    capture_stream = torch.cuda.Stream(device=device)

    # Warmup on the capture stream so per-stream cuBLAS/Triton handles initialize cleanly before capture.
    with torch.cuda.stream(capture_stream), ac_ctx:
        for fn, user_inputs, trainable_params, _ in specs:
            surface = user_inputs + trainable_params
            req_inputs = tuple(t for t in surface if t.requires_grad)
            for _ in range(num_warmup_iters):
                raw_out = fn(*user_inputs)
                flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
                out_req = tuple(o for o in flat_out if o.requires_grad)
                if out_req and req_inputs:
                    g_in = torch.autograd.grad(
                        outputs=out_req,
                        inputs=req_inputs,
                        grad_outputs=tuple(torch.zeros_like(o) for o in out_req),
                        only_inputs=True,
                        allow_unused=True,
                    )
                    del g_in
                del raw_out, flat_out, out_req

    torch.cuda.synchronize(device)

    # Phase 1: Capture forwards 0..N-1 holding saved activations alive.
    live_fwd_outputs: list[tuple[torch.Tensor, ...] | None] = [None] * n_slots
    detached_outputs: list[tuple[torch.Tensor, ...]] = []
    effective_user_inputs: list[tuple[torch.Tensor, ...]] = []
    with ac_ctx:
        for idx, (fn, base_inputs, _, _) in enumerate(specs):
            user_inputs_list = list(base_inputs)
            if fwd_input_links and idx in fwd_input_links:
                for in_pos, src_slot, src_out in fwd_input_links[idx]:
                    src_tensor = detached_outputs[src_slot][src_out]
                    orig_in = user_inputs_list[in_pos]
                    if (
                        src_tensor.shape == orig_in.shape
                        and src_tensor.dtype == orig_in.dtype
                        and src_tensor.device == orig_in.device
                    ):
                        live_src = live_fwd_outputs[src_slot]
                        req_g = (
                            bool(live_src[src_out].requires_grad)
                            if (inherit_link_requires_grad and live_src is not None)
                            else orig_in.requires_grad
                        )
                        user_inputs_list[in_pos] = src_tensor.detach().requires_grad_(req_g)
                    elif inherit_link_requires_grad:
                        raise RuntimeError(
                            f"Monolithic carry link mismatch at slot {idx} input {in_pos}: "
                            f"src=({tuple(src_tensor.shape)}, {src_tensor.dtype}, {src_tensor.device}) vs "
                            f"dst=({tuple(orig_in.shape)}, {orig_in.dtype}, {orig_in.device})"
                        )
            user_inputs = tuple(user_inputs_list)
            effective_user_inputs.append(user_inputs)
            with torch.cuda.graph(fwd_graphs[idx], stream=capture_stream, pool=mempool):
                raw_out = fn(*user_inputs)
            flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
            live_fwd_outputs[idx] = flat_out
            detached_outputs.append(tuple(o.detach() for o in flat_out))

    # Phase 2: Capture backwards N-1..0 in exact runtime reverse order.
    static_grad_outputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
    static_grad_inputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
    with ac_ctx:
        for idx in range(n_slots - 1, -1, -1):
            _, _, trainable_params, _ = specs[idx]
            user_inputs = effective_user_inputs[idx]
            flat_out = live_fwd_outputs[idx]
            assert flat_out is not None
            surface = user_inputs + trainable_params

            static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat_out)
            out_req = tuple(o for o in flat_out if o.requires_grad)
            go_req = tuple(g for g in static_go if g is not None)
            req_inputs = tuple(t for t in surface if t.requires_grad)

            raw_grads: tuple[torch.Tensor | None, ...] | None = None
            if out_req and req_inputs:
                with torch.cuda.graph(bwd_graphs[idx], stream=capture_stream, pool=mempool):
                    raw_grads = torch.autograd.grad(
                        outputs=out_req,
                        inputs=req_inputs,
                        grad_outputs=go_req,
                        only_inputs=True,
                        allow_unused=True,
                    )

            padded_gi: list[torch.Tensor | None] = []
            gi_pos = 0
            for t in surface:
                if t.requires_grad and raw_grads is not None:
                    g_val = raw_grads[gi_pos]
                    padded_gi.append(g_val.detach() if g_val is not None else None)
                    gi_pos += 1
                else:
                    padded_gi.append(None)

            static_grad_outputs_list[idx] = static_go
            static_grad_inputs_list[idx] = tuple(padded_gi)
            live_fwd_outputs[idx] = None

    torch.cuda.synchronize(device)

    slots: list[_StaticGraphSlot] = []
    for idx, (_, _, trainable_params, single_output) in enumerate(specs):
        slots.append(
            _StaticGraphSlot(
                fwd_graph=fwd_graphs[idx],
                bwd_graph=bwd_graphs[idx],
                static_user_inputs=effective_user_inputs[idx],
                static_outputs=detached_outputs[idx],
                static_grad_outputs=static_grad_outputs_list[idx],
                static_grad_inputs=static_grad_inputs_list[idx],
                trainable_params=trainable_params,
                single_output=single_output,
            )
        )
    return tuple(slots)


class Inkling2StaticGraphRunner:
    """Per-backbone manager coordinating 1-step observation, 2-phase 3-piece capture, and safe per-step replay across
    all looped decoder-layer invocations."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not static_cuda_graphs_enabled()
        self._failed: bool = False
        self._captured: bool = False

        self._observed_sig: Inkling2CaptureSignature | None = None
        self._observing_step: bool = False
        self._observing_batch_size: int = 0
        self._observing_seq_len: int = 0
        self._observing_ac_enabled: bool = False
        self._observing_ac_dtype: torch.dtype | None = None
        self._observing_calls: list[CallObservation] = []
        self._observing_eager_calls: dict[int, str] = {}
        self._observing_aborted: bool = False
        self._observing_bs_groups: dict[int, int] = {}
        self._observing_bs_keepalive: list[torch.Tensor] = []

        self._captured_sig: Inkling2CaptureSignature | None = None
        self._captured_pool_bytes: int = 0
        self._captured_extra_bytes: int = 0
        self._skip_logged: bool = False
        self._observing_abort_reason: str = ""
        self._abandoned_sigs: set[tuple[int, int, torch.device, bool, torch.dtype | None]] = set()
        self._param_guards: tuple[tuple[nn.Parameter, int, bool], ...] = ()
        self._obs_by_call: dict[int, CallObservation] = {}
        self._eager_calls: frozenset[int] = frozenset()
        self._slots_a: dict[int, _StaticGraphSlot] = {}
        self._slots_b: dict[int, _StaticGraphSlot] = {}
        self._slots_c: dict[int, _StaticGraphSlot] = {}
        self._shared_pos_ids: torch.Tensor | None = None
        self._shared_pos_i32: torch.Tensor | None = None
        self._shared_bs_by_group: tuple[torch.Tensor, ...] = ()
        self._shared_x_by_call: tuple[torch.Tensor, ...] = ()
        self._shared_msg_by_call: tuple[torch.Tensor | None, ...] = ()

        self._replaying_step: bool = False
        self._in_flight_replay: bool = False
        self._replay_gen: int = 0
        self._step_call_idx: int = 0
        self._copied_pos_ref: torch.Tensor | None = None
        self._copied_bs_ref_by_group: dict[int, torch.Tensor] = {}

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def is_replaying(self) -> bool:
        return self._replaying_step and self._captured

    @property
    def is_observing(self) -> bool:
        return self._observing_step and not self._observing_aborted

    @property
    def captured_pool_bytes(self) -> int:
        """Live CUDA bytes pinned by the captured graph pool + static buffers, or ``0`` when uncaptured."""
        return self._captured_pool_bytes if self._captured else 0

    @property
    def captured_extra_bytes(self) -> int:
        """Estimated static IO/input buffer overhead above normal eager activations, or ``0`` when uncaptured."""
        return self._captured_extra_bytes if self._captured else 0

    @property
    def eager_calls(self) -> frozenset[int]:
        """Set of ``call_idx`` invocations kept on eager passthrough alongside captured calls."""
        return self._eager_calls

    @property
    def captured_call_indices(self) -> tuple[int, ...]:
        """Sorted ``call_idx`` invocations currently captured as piecewise static CUDA Graphs."""
        return tuple(sorted(self._obs_by_call)) if self._captured else ()

    def _log_skip_once(self, reason: str) -> None:
        if not self._skip_logged and is_global_main_process():
            self._skip_logged = True
            logger.info(f"Inkling2StaticGraphRunner skipped/disabled: {reason}; running eager.")

    def _sig_key(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        ac_enabled: bool,
        ac_dtype: torch.dtype | None,
    ) -> tuple[int, int, torch.device, bool, torch.dtype | None]:
        return (batch_size, seq_len, device, ac_enabled, ac_dtype)

    def invalidate(self, *, abandon: bool = False) -> None:
        """Drop all captured CUDA graphs and static buffers cleanly. When ``abandon=True``, latches the abandoned
        signature permanently (1-way hysteresis) so tier/VRAM downgrades never bounce into a re-capture loop."""
        if abandon and self._captured_sig is not None:
            sig = self._captured_sig
            self._abandoned_sigs.add(
                self._sig_key(sig.batch_size, sig.seq_len, sig.device, sig.autocast_enabled, sig.autocast_dtype)
            )
        self._captured = False
        self._replaying_step = False
        self._in_flight_replay = False
        self._captured_sig = None
        self._captured_pool_bytes = 0
        self._captured_extra_bytes = 0
        self._param_guards = ()
        self._obs_by_call = {}
        self._eager_calls = frozenset()
        self._slots_a = {}
        self._slots_b = {}
        self._slots_c = {}
        self._shared_pos_ids = None
        self._shared_pos_i32 = None
        self._shared_bs_by_group = ()
        self._shared_x_by_call = ()
        self._shared_msg_by_call = ()

    def next_call_idx(self) -> int:
        idx = self._step_call_idx
        self._step_call_idx += 1
        return idx

    def abort_observation(self, reason: str = "") -> None:
        if self._observing_step:
            self._observing_aborted = True
            if reason and not self._observing_abort_reason:
                self._observing_abort_reason = reason

    def record_eager_call(self, call_idx: int, reason: str = "") -> None:
        """Record an individual ineligible ``call_idx`` as an eager passthrough without aborting capture for the
        remaining eligible layers in the stack."""
        if not self.is_observing:
            return
        expected_idx = len(self._observing_calls) + len(self._observing_eager_calls)
        if call_idx != expected_idx:
            self.abort_observation(f"non-monotonic eager call_idx={call_idx} (expected {expected_idx})")
            return
        self._observing_eager_calls[call_idx] = reason or "ineligible"

    def record_call_observation(
        self,
        call_idx: int,
        layer: nn.Module,
        *,
        is_full: bool,
        is_loop: bool,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        messages: torch.Tensor | None,
        gate_raw: torch.Tensor,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        mlp_out: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> None:
        if not self.is_observing:
            return
        expected_idx = len(self._observing_calls) + len(self._observing_eager_calls)
        if call_idx != expected_idx:
            self.abort_observation(f"non-monotonic call_idx={call_idx} (expected {expected_idx})")
            return
        bs_id = id(block_states)
        bs_group = self._observing_bs_groups.get(bs_id)
        if bs_group is None:
            bs_group = len(self._observing_bs_groups)
            self._observing_bs_groups[bs_id] = bs_group
            # Keep tensor alive until observation finishes so id(block_states) cannot be recycled mid-step.
            self._observing_bs_keepalive.append(block_states)
        self._observing_calls.append(
            CallObservation(
                call_idx=call_idx,
                layer_id=id(layer),
                is_full=is_full,
                is_loop=is_loop,
                x_shape=tuple(hidden_states.shape),
                x_dtype=hidden_states.dtype,
                x_requires_grad=bool(hidden_states.requires_grad),
                bs_shape=tuple(block_states.shape),
                bs_dtype=block_states.dtype,
                bs_requires_grad=bool(block_states.requires_grad),
                bs_group=bs_group,
                has_messages=messages is not None,
                msg_shape=tuple(messages.shape) if messages is not None else (),
                msg_dtype=messages.dtype if messages is not None else hidden_states.dtype,
                msg_requires_grad=bool(messages.requires_grad) if messages is not None else False,
                gate_shape=tuple(gate_raw.shape),
                gate_dtype=gate_raw.dtype,
                gate_requires_grad=bool(gate_raw.requires_grad),
                attn_out_shape=tuple(attn_out.shape),
                attn_out_dtype=attn_out.dtype,
                attn_out_requires_grad=bool(attn_out.requires_grad),
                residual_shape=tuple(residual.shape),
                residual_dtype=residual.dtype,
                residual_requires_grad=bool(residual.requires_grad),
                mlp_out_shape=tuple(mlp_out.shape),
                mlp_out_dtype=mlp_out.dtype,
                mlp_out_requires_grad=bool(mlp_out.requires_grad),
                pos_shape=tuple(position_ids.shape),
                pos_dtype=position_ids.dtype,
                device=hidden_states.device,
            )
        )

    def _finalize_observation(self) -> None:
        if not self._observing_step:
            return
        self._observing_step = False
        calls = tuple(self._observing_calls)
        eager_map = dict(self._observing_eager_calls)
        aborted = self._observing_aborted
        abort_reason = self._observing_abort_reason
        self._observing_calls.clear()
        self._observing_eager_calls.clear()
        self._observing_bs_groups.clear()
        self._observing_bs_keepalive.clear()
        self._observing_aborted = False
        self._observing_abort_reason = ""
        if aborted or not calls:
            if not abort_reason and eager_map:
                first_idx, first_reason = next(iter(eager_map.items()))
                abort_reason = f"all {len(eager_map)} calls ineligible (first call_idx={first_idx}: {first_reason})"
            self._log_skip_once(
                f"observation aborted ({abort_reason})" if abort_reason else "observation aborted or recorded 0 calls"
            )
            return
        obs0 = calls[0]
        for obs in calls:
            if obs.pos_shape != obs0.pos_shape or obs.pos_dtype != obs0.pos_dtype or obs.device != obs0.device:
                self._log_skip_once(
                    f"inconsistent call metadata at call {obs.call_idx} "
                    f"(pos={obs.pos_shape}/{obs.pos_dtype}/{obs.device} vs {obs0.pos_shape}/{obs0.pos_dtype}/{obs0.device})"
                )
                return
        if eager_map and is_global_main_process():
            sample = ", ".join(f"{idx}:{rsn}" for idx, rsn in list(eager_map.items())[:4])
            logger.info(
                f"Inkling2StaticGraphRunner observed {len(calls)} capturable + {len(eager_map)} eager-passthrough "
                f"calls ({sample})"
            )
        self._observed_sig = Inkling2CaptureSignature(
            num_calls=len(calls) + len(eager_map),
            batch_size=self._observing_batch_size,
            seq_len=self._observing_seq_len,
            pos_shape=obs0.pos_shape,
            pos_dtype=obs0.pos_dtype,
            autocast_enabled=self._observing_ac_enabled,
            autocast_dtype=self._observing_ac_dtype,
            device=obs0.device,
            calls=calls,
            eager_calls=tuple(sorted(eager_map)),
        )

    def _capture_headroom_status(
        self,
        device: torch.device,
        sig: Inkling2CaptureSignature | None = None,
    ) -> tuple[bool, int, int, int]:
        """Return ``(has_headroom, avail_bytes, est_pool_bytes, required_bytes)`` before allocating a capture pool."""
        est_pool = _estimate_capture_pool_bytes(sig) if sig is not None else 0
        min_free = _min_free_capture_bytes()
        required = est_pool + min_free
        if device.type != "cuda":
            return self._allow_cpu_for_test, 0, est_pool, required
        if required <= 0:
            return True, 0, est_pool, required
        try:
            free_mem, _total_mem = torch.cuda.mem_get_info(device)
            cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
            avail = int(free_mem) + cached_free
            return avail >= required, avail, est_pool, required
        except Exception:
            return False, 0, est_pool, required

    def _has_capture_headroom(self, device: torch.device, sig: Inkling2CaptureSignature | None = None) -> bool:
        return self._capture_headroom_status(device, sig)[0]

    def _try_capture(
        self,
        layers: Sequence[nn.Module],
        sig: Inkling2CaptureSignature,
        build_call_pieces: Callable[
            [nn.Module, CallObservation],
            tuple[
                Callable[..., tuple[torch.Tensor, ...]],
                tuple[nn.Parameter, ...],
                Callable[..., tuple[torch.Tensor, torch.Tensor]],
                tuple[nn.Parameter, ...],
                Callable[..., torch.Tensor],
                tuple[nn.Parameter, ...],
            ]
            | None,
        ],
    ) -> bool:
        has_headroom, avail_bytes, est_pool_bytes, required_bytes = self._capture_headroom_status(sig.device, sig)
        if not has_headroom:
            if is_global_main_process():
                logger.info(
                    "Inkling2StaticGraphRunner skipped capture: available VRAM "
                    f"{avail_bytes / (1 << 30):.2f} GiB < required {required_bytes / (1 << 30):.2f} GiB "
                    f"(est_pool={est_pool_bytes / (1 << 30):.2f} GiB + "
                    f"reserve={_min_free_capture_bytes() / (1 << 30):.1f} GiB); running eager."
                )
            return False

        t0 = time.perf_counter()
        layer_by_id = {id(layer): layer for layer in layers}
        device = sig.device

        try:
            is_cuda = device.type == "cuda" and torch.cuda.is_available()
            if is_cuda:
                torch.cuda.empty_cache()
            pre_alloc = int(torch.cuda.memory_allocated(device)) if is_cuda else 0

            # Shared position_ids buffers: pre-populate _inkling2_pos_i32_cache and _halo_graph_force_pos so
            # ShortConvolution / ShortConvNorm / DynamicShortConv / LogScaledL2Clip read live GPU positions with
            # zero host syncs and exact packed-document restart handling across every step.
            seq_arange = torch.arange(sig.pos_shape[-1], device=device, dtype=sig.pos_dtype)
            shared_pos_ids = seq_arange.unsqueeze(0).expand(sig.pos_shape).contiguous()
            shared_pos_i32 = shared_pos_ids.to(dtype=torch.int32).contiguous()
            setattr(shared_pos_ids, _POS_I32_CACHE_ATTR, shared_pos_i32)
            setattr(shared_pos_ids, _GRAPH_FORCE_POS_ATTR, True)

            # One shared static block_states buffer per block group (eliminates ~85% of duplicate block_states VRAM).
            n_groups = max(obs.bs_group for obs in sig.calls) + 1
            bs_by_group: list[torch.Tensor | None] = [None] * n_groups
            for obs in sig.calls:
                if bs_by_group[obs.bs_group] is None:
                    bs_by_group[obs.bs_group] = torch.zeros(obs.bs_shape, device=device, dtype=obs.bs_dtype)
            shared_bs_by_group = tuple(t for t in bs_by_group if t is not None)
            if len(shared_bs_by_group) != n_groups:
                self._log_skip_once("missing block_states group during capture preparation")
                return False

            specs: list[
                tuple[
                    Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
                    tuple[torch.Tensor, ...],
                    tuple[nn.Parameter, ...],
                    bool,
                ]
            ] = []
            fwd_links: dict[int, tuple[tuple[int, int, int], ...]] = {}
            captured_obs: list[CallObservation] = []
            extra_eager: list[int] = []
            shared_x_list: list[torch.Tensor] = []
            shared_msg_list: list[torch.Tensor | None] = []
            est_extra_bytes = int(shared_pos_ids.nbytes + shared_pos_i32.nbytes) + sum(
                int(t.nbytes) for t in shared_bs_by_group
            )

            for obs in sig.calls:
                layer = layer_by_id.get(obs.layer_id)
                if layer is None:
                    extra_eager.append(obs.call_idx)
                    continue
                built = build_call_pieces(layer, obs)
                if built is None:
                    extra_eager.append(obs.call_idx)
                    continue
                fn_a, params_a, fn_b, params_b, fn_c, params_c = built

                # Share hidden_states, block_states (by group), and messages buffers between Piece A and Piece B.
                base_x = torch.zeros(obs.x_shape, device=device, dtype=obs.x_dtype)
                base_bs = shared_bs_by_group[obs.bs_group]
                base_msg = torch.zeros(obs.msg_shape, device=device, dtype=obs.msg_dtype) if obs.has_messages else None
                shared_x_list.append(base_x)
                shared_msg_list.append(base_msg)
                est_extra_bytes += int(base_x.nbytes) + (int(base_msg.nbytes) if base_msg is not None else 0)

                x_a = base_x.detach().requires_grad_(obs.x_requires_grad)
                bs_a = base_bs.detach().requires_grad_(obs.bs_requires_grad)
                x_b = base_x.detach().requires_grad_(obs.x_requires_grad)
                bs_b = base_bs.detach().requires_grad_(obs.bs_requires_grad)
                gate_b = torch.zeros(
                    obs.gate_shape, device=device, dtype=obs.gate_dtype, requires_grad=obs.gate_requires_grad
                )
                attn_b = torch.zeros(
                    obs.attn_out_shape,
                    device=device,
                    dtype=obs.attn_out_dtype,
                    requires_grad=obs.attn_out_requires_grad,
                )
                res_c = torch.zeros(
                    obs.residual_shape,
                    device=device,
                    dtype=obs.residual_dtype,
                    requires_grad=obs.residual_requires_grad,
                )
                mlp_c = torch.zeros(
                    obs.mlp_out_shape, device=device, dtype=obs.mlp_out_dtype, requires_grad=obs.mlp_out_requires_grad
                )
                est_extra_bytes += int(attn_b.nbytes + mlp_c.nbytes)

                slot_a_idx = len(specs)
                slot_b_idx = slot_a_idx + 1
                slot_c_idx = slot_a_idx + 2

                if base_msg is not None:
                    msg_a = base_msg.detach().requires_grad_(obs.msg_requires_grad)
                    msg_b = base_msg.detach().requires_grad_(obs.msg_requires_grad)
                    inputs_a = (x_a, bs_a, msg_a, shared_pos_ids)
                    inputs_b = (x_b, bs_b, msg_b, gate_b, attn_b, shared_pos_ids)
                    gate_in_pos = 3
                else:
                    inputs_a = (x_a, bs_a, shared_pos_ids)
                    inputs_b = (x_b, bs_b, gate_b, attn_b, shared_pos_ids)
                    gate_in_pos = 2
                inputs_c = (res_c, mlp_c, shared_pos_ids)

                specs.append((fn_a, inputs_a, params_a, False))
                specs.append((fn_b, inputs_b, params_b, False))
                specs.append((fn_c, inputs_c, params_c, True))
                captured_obs.append(obs)

                # Alias Piece B's gate_raw directly to Piece A's output 0, and Piece C's residual to Piece B's output 1.
                fwd_links[slot_b_idx] = ((gate_in_pos, slot_a_idx, 0),)
                fwd_links[slot_c_idx] = ((0, slot_b_idx, 1),)

            if not captured_obs:
                self._log_skip_once("build_call_pieces returned None for all observed calls")
                return False

            all_slots = _capture_slots_two_phase(
                specs=specs,
                autocast_enabled=sig.autocast_enabled,
                autocast_dtype=sig.autocast_dtype,
                device=device,
                fwd_input_links=fwd_links,
            )
            post_alloc = int(torch.cuda.memory_allocated(device)) if is_cuda else 0

            self._obs_by_call = {obs.call_idx: obs for obs in captured_obs}
            self._eager_calls = frozenset(sig.eager_calls) | frozenset(extra_eager)
            self._slots_a = {obs.call_idx: all_slots[3 * i] for i, obs in enumerate(captured_obs)}
            self._slots_b = {obs.call_idx: all_slots[3 * i + 1] for i, obs in enumerate(captured_obs)}
            self._slots_c = {obs.call_idx: all_slots[3 * i + 2] for i, obs in enumerate(captured_obs)}
            self._shared_pos_ids = shared_pos_ids
            self._shared_pos_i32 = shared_pos_i32
            self._shared_bs_by_group = shared_bs_by_group
            self._shared_x_by_call = tuple(shared_x_list)
            self._shared_msg_by_call = tuple(shared_msg_list)
            self._captured_sig = sig
            self._captured_extra_bytes = est_extra_bytes
            self._captured_pool_bytes = max(0, post_alloc - pre_alloc) if is_cuda else est_extra_bytes
            self._param_guards = _all_layer_param_guards(layers)
            self._captured = True

            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                gib = float(1 << 30)
                n_full = sum(1 for o in captured_obs if o.is_full)
                n_slid = len(captured_obs) - n_full
                eager_note = f", {len(self._eager_calls)} eager-passthrough" if self._eager_calls else ""
                logger.info(
                    f"Inkling2StaticGraphRunner captured {len(captured_obs)}/{sig.num_calls} layer invocations "
                    f"({n_slid} sliding + {n_full} full{eager_note}, {3 * len(captured_obs)} piecewise fwd+bwd "
                    f"CUDA graphs, {n_groups} shared block_states groups) for batch={sig.batch_size} seq={sig.seq_len} "
                    f"in {elapsed:.2f}s (pool={self._captured_pool_bytes / gib:.2f} GiB, "
                    f"est_extra={self._captured_extra_bytes / gib:.2f} GiB)"
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if device.type == "cuda":
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            if is_global_main_process():
                logger.warning(
                    f"Inkling2StaticGraphRunner disabled after capture error ({type(exc).__name__}: {exc}); "
                    "falling back to eager."
                )
            return False

    def _mark_replay_complete(self, gen: int) -> None:
        if self._replay_gen == gen:
            self._in_flight_replay = False

    def track_step_output(self, output_tensor: torch.Tensor | None) -> None:
        """Arm multi-forward protection until backward completes or ``output_tensor`` is freed."""
        if not self._replaying_step or output_tensor is None or not output_tensor.requires_grad:
            return
        self._replay_gen += 1
        gen = self._replay_gen
        self._in_flight_replay = True
        weakref.finalize(output_tensor, self._mark_replay_complete, gen)

        def _on_backward_start(_grad, _gen: int = gen):
            torch.autograd.Variable._execution_engine.queue_callback(lambda: self._mark_replay_complete(_gen))
            return None

        output_tensor.register_hook(_on_backward_start)

    @contextlib.contextmanager
    def step_scope(
        self,
        layers: Sequence[nn.Module],
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        all_uncheckpointed: bool,
        build_call_pieces: Callable[
            [nn.Module, CallObservation],
            tuple[
                Callable[..., tuple[torch.Tensor, ...]],
                tuple[nn.Parameter, ...],
                Callable[..., tuple[torch.Tensor, torch.Tensor]],
                tuple[nn.Parameter, ...],
                Callable[..., torch.Tensor],
                tuple[nn.Parameter, ...],
            ]
            | None,
        ],
    ):
        """Per-backbone-forward context coordinating observation, one-time 2-phase capture, or zero-overhead replay."""
        if not all_uncheckpointed:
            # 1-way hysteresis: if TapeSAC downgraded tiers after capture, drop the graph pool immediately and latch
            # the abandoned signature so the run never oscillates between capture and downgrade.
            if self._captured:
                if is_global_main_process():
                    logger.info("Inkling2StaticGraphRunner releasing graphs after TapeSAC tier downgrade.")
                self.invalidate(abandon=True)
                if device.type == "cuda":
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
            yield None
            return
        if (
            self._disabled
            or self._failed
            or not layers
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            if self._disabled:
                self._log_skip_once("disabled via HALO_STATIC_CUDA_GRAPHS=0 or prior eligibility check")
            yield None
            return

        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        cur_sig_key = self._sig_key(batch_size, seq_len, device, ac_enabled, ac_dtype)

        if self._captured:
            if self._in_flight_replay:
                yield None
                return
            sig = self._captured_sig
            assert sig is not None
            if (
                sig.batch_size == batch_size
                and sig.seq_len == seq_len
                and sig.device == device
                and sig.autocast_enabled == ac_enabled
                and sig.autocast_dtype == ac_dtype
                and _validate_param_guards(self._param_guards)
            ):
                self._replaying_step = True
                self._step_call_idx = 0
                self._copied_pos_ref = None
                self._copied_bs_ref_by_group.clear()
                prev = getattr(_tls, "inkling2_runner", None)
                _tls.inkling2_runner = self
                try:
                    yield self
                finally:
                    _tls.inkling2_runner = prev
                    self._replaying_step = False
                    self._copied_pos_ref = None
                    self._copied_bs_ref_by_group.clear()
                return
            if not _validate_param_guards(self._param_guards):
                self.invalidate()
            yield None
            return

        if cur_sig_key in self._abandoned_sigs:
            yield None
            return

        total_tokens = batch_size * seq_len
        max_tokens = _max_capture_tokens()
        if max_tokens > 0 and total_tokens > max_tokens and not self._allow_cpu_for_test:
            self._log_skip_once(
                f"tokens={total_tokens} ({batch_size}x{seq_len}) exceeds HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS={max_tokens}"
            )
            self._abandoned_sigs.add(cur_sig_key)
            yield None
            return

        max_seq = _max_capture_seq_len()
        if max_seq > 0 and seq_len > max_seq and not self._allow_cpu_for_test:
            self._log_skip_once(f"seq_len={seq_len} exceeds HALO_STATIC_CUDA_GRAPHS_MAX_SEQ={max_seq}")
            self._abandoned_sigs.add(cur_sig_key)
            yield None
            return

        if not self._allow_cpu_for_test:
            plain_ok, plain_reason = _check_single_gpu_plain_model(layers)
            if not plain_ok:
                self._disabled = True
                self._log_skip_once(plain_reason)
                yield None
                return

        if (
            self._observed_sig is not None
            and self._observed_sig.batch_size == batch_size
            and self._observed_sig.seq_len == seq_len
            and self._observed_sig.device == device
            and self._observed_sig.autocast_enabled == ac_enabled
            and self._observed_sig.autocast_dtype == ac_dtype
        ):
            if self._try_capture(layers, self._observed_sig, build_call_pieces):
                self._replaying_step = True
                self._step_call_idx = 0
                self._copied_pos_ref = None
                self._copied_bs_ref_by_group.clear()
                prev = getattr(_tls, "inkling2_runner", None)
                _tls.inkling2_runner = self
                try:
                    yield self
                finally:
                    _tls.inkling2_runner = prev
                    self._replaying_step = False
                    self._copied_pos_ref = None
                    self._copied_bs_ref_by_group.clear()
                return
            # Headroom skip or capture failure: latch this signature so we do not retry every step.
            self._abandoned_sigs.add(cur_sig_key)
            yield None
            return

        # First eligible uncheckpointed step: observe exact per-call shapes, dtypes, and block_states groups.
        self._observing_calls.clear()
        self._observing_eager_calls.clear()
        self._observing_bs_groups.clear()
        self._observing_bs_keepalive.clear()
        self._observing_aborted = False
        self._observing_abort_reason = ""
        self._observing_step = True
        self._observing_batch_size = batch_size
        self._observing_seq_len = seq_len
        self._observing_ac_enabled = ac_enabled
        self._observing_ac_dtype = ac_dtype
        self._step_call_idx = 0
        prev = getattr(_tls, "inkling2_runner", None)
        _tls.inkling2_runner = self
        try:
            yield self
        finally:
            _tls.inkling2_runner = prev
            self._finalize_observation()

    def _copy_shared_pos(self, position_ids: torch.Tensor) -> torch.Tensor:
        assert self._shared_pos_ids is not None and self._shared_pos_i32 is not None
        if position_ids is not self._copied_pos_ref:
            if self._shared_pos_ids.data_ptr() != position_ids.data_ptr():
                self._shared_pos_ids.copy_(position_ids)
            self._shared_pos_i32.copy_(position_ids)
            self._copied_pos_ref = position_ids
        return self._shared_pos_ids

    def can_replay_call(
        self,
        call_idx: int,
        layer: nn.Module,
        *,
        is_full: bool,
        is_loop: bool,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        messages: torch.Tensor | None,
        position_ids: torch.Tensor,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None:
            return False
        obs = self._obs_by_call.get(call_idx)
        if obs is None:
            return False
        if (
            obs.layer_id != id(layer)
            or obs.is_full != is_full
            or obs.is_loop != is_loop
            or tuple(hidden_states.shape) != obs.x_shape
            or hidden_states.dtype != obs.x_dtype
            or bool(hidden_states.requires_grad) != obs.x_requires_grad
            or tuple(block_states.shape) != obs.bs_shape
            or block_states.dtype != obs.bs_dtype
            or bool(block_states.requires_grad) != obs.bs_requires_grad
            or (messages is not None) != obs.has_messages
            or tuple(position_ids.shape) != obs.pos_shape
            or position_ids.dtype != obs.pos_dtype
        ):
            return False
        if messages is not None and (
            tuple(messages.shape) != obs.msg_shape
            or messages.dtype != obs.msg_dtype
            or bool(messages.requires_grad) != obs.msg_requires_grad
        ):
            return False
        # Guard shared block_states group identity: every call in a group must receive the exact same tensor.
        prev_bs = self._copied_bs_ref_by_group.get(obs.bs_group)
        return prev_bs is None or prev_bs is block_states

    def replay_piece_a(
        self,
        call_idx: int,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        messages: torch.Tensor | None,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        obs = self._obs_by_call[call_idx]
        slot = self._slots_a[call_idx]
        pos_arg = self._copy_shared_pos(position_ids)
        skip_mask = 0
        if obs.bs_group in self._copied_bs_ref_by_group:
            skip_mask |= 1 << 1
        else:
            self._copied_bs_ref_by_group[obs.bs_group] = block_states
        if messages is not None:
            return _StaticGraphSlotFn.apply(
                slot, skip_mask, hidden_states, block_states, messages, pos_arg, *slot.trainable_params
            )
        return _StaticGraphSlotFn.apply(slot, skip_mask, hidden_states, block_states, pos_arg, *slot.trainable_params)

    def can_replay_piece_b(
        self,
        call_idx: int,
        gate_raw: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None:
            return False
        obs = self._obs_by_call.get(call_idx)
        if obs is None:
            return False
        return (
            tuple(gate_raw.shape) == obs.gate_shape
            and gate_raw.dtype == obs.gate_dtype
            and bool(gate_raw.requires_grad) == obs.gate_requires_grad
            and tuple(attn_out.shape) == obs.attn_out_shape
            and attn_out.dtype == obs.attn_out_dtype
            and bool(attn_out.requires_grad) == obs.attn_out_requires_grad
        )

    def replay_piece_b(
        self,
        call_idx: int,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        messages: torch.Tensor | None,
        gate_raw: torch.Tensor,
        attn_out: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        reuse_piece_a_inputs: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        slot = self._slots_b[call_idx]
        pos_arg = self._copy_shared_pos(position_ids)
        if messages is not None:
            skip_mask = (1 | 2 | 4) if reuse_piece_a_inputs else 0
            return _StaticGraphSlotFn.apply(
                slot,
                skip_mask,
                hidden_states,
                block_states,
                messages,
                gate_raw,
                attn_out,
                pos_arg,
                *slot.trainable_params,
            )
        skip_mask = (1 | 2) if reuse_piece_a_inputs else 0
        return _StaticGraphSlotFn.apply(
            slot, skip_mask, hidden_states, block_states, gate_raw, attn_out, pos_arg, *slot.trainable_params
        )

    def can_replay_piece_c(
        self,
        call_idx: int,
        residual: torch.Tensor,
        mlp_out: torch.Tensor,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None:
            return False
        obs = self._obs_by_call.get(call_idx)
        if obs is None:
            return False
        return (
            tuple(residual.shape) == obs.residual_shape
            and residual.dtype == obs.residual_dtype
            and bool(residual.requires_grad) == obs.residual_requires_grad
            and tuple(mlp_out.shape) == obs.mlp_out_shape
            and mlp_out.dtype == obs.mlp_out_dtype
            and bool(mlp_out.requires_grad) == obs.mlp_out_requires_grad
        )

    def replay_piece_c(
        self,
        call_idx: int,
        residual: torch.Tensor,
        mlp_out: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slots_c[call_idx]
        pos_arg = self._copy_shared_pos(position_ids)
        return _StaticGraphSlotFn.apply(slot, 0, residual, mlp_out, pos_arg, *slot.trainable_params)


def active_inkling2_graph_runner() -> Inkling2StaticGraphRunner | None:
    """Currently active :class:`Inkling2StaticGraphRunner` on this thread, or ``None``."""
    return getattr(_tls, "inkling2_runner", None)


def get_or_create_inkling2_graph_runner(backbone: nn.Module) -> Inkling2StaticGraphRunner:
    """Attach and return a persistent :class:`Inkling2StaticGraphRunner` on ``backbone``."""
    runner = getattr(backbone, "_halo_inkling2_graph_runner", None)
    if not isinstance(runner, Inkling2StaticGraphRunner):
        runner = Inkling2StaticGraphRunner()
        backbone._halo_inkling2_graph_runner = runner
    return runner


def _check_monolithic_backbone_plain(backbone: nn.Module, *, allow_cpu: bool = False) -> tuple[bool, str]:
    """Verify single-GPU non-DTensor hook-free eligibility across the ENTIRE captured backbone (all ``layers``
    including ``mlp``/``gate``/``act_fn``, plus ``message_input``, ``final_input``, and ``norm``)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False, f"distributed world_size={dist.get_world_size()} > 1"
    try:
        from halo.models.moe.balancing import _expert_load_weights  # noqa: PLC0415

        if _expert_load_weights.get() is not None:
            return False, "dynamic expert_load_token_weights active"
    except Exception:
        pass
    roots: list[tuple[str, nn.Module]] = []
    layers = getattr(backbone, "layers", None)
    if not layers:
        return False, "backbone has no layers"
    for idx, layer in enumerate(layers):
        roots.append((f"layers[{idx}]", layer))
    for attr in ("message_input", "final_input", "norm"):
        sub = getattr(backbone, attr, None)
        if isinstance(sub, nn.Module):
            roots.append((attr, sub))
    for root_name, root_mod in roots:
        for name, sub in root_mod.named_modules():
            if _has_any_hooks(sub):
                loc = f"{root_name}.{name}" if name else root_name
                return False, f"module hook on captured submodule {loc}"
        for p_name, param in root_mod.named_parameters():
            if _is_dtensor(param):
                return False, f"DTensor parameter {root_name}.{p_name}"
            if not allow_cpu and not param.is_cuda:
                return False, f"non-CUDA parameter {root_name}.{p_name} ({param.device})"
        for b_name, buf in root_mod.named_buffers():
            if _is_dtensor(buf):
                return False, f"DTensor buffer {root_name}.{b_name}"
            if buf.requires_grad:
                return False, f"trainable buffer {root_name}.{b_name}"
    return True, ""


def _collect_backbone_guards(
    backbone: nn.Module,
) -> tuple[tuple[nn.Parameter | torch.Tensor, int, bool], ...]:
    """Snapshot pointer & ``requires_grad`` guards across every parameter plus router balancing buffers."""
    seen: set[int] = set()
    guards: list[tuple[nn.Parameter | torch.Tensor, int, bool]] = []
    modules: list[nn.Module] = list(getattr(backbone, "layers", ()))
    for attr in ("message_input", "final_input", "norm"):
        sub = getattr(backbone, attr, None)
        if isinstance(sub, nn.Module):
            modules.append(sub)
    for mod in modules:
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                guards.append((p, p.data_ptr(), bool(p.requires_grad)))
        mlp = getattr(mod, "mlp", None)
        if isinstance(mlp, nn.Module):
            for buf_attr in ("balancing_biases", "expert_load_counter"):
                buf = getattr(mlp, buf_attr, None)
                if isinstance(buf, torch.Tensor) and id(buf) not in seen:
                    seen.add(id(buf))
                    guards.append((buf, buf.data_ptr(), bool(buf.requires_grad)))
    return tuple(guards)


def _snapshot_expert_load_counters(backbone: nn.Module) -> list[tuple[nn.Module, torch.Tensor]]:
    """Clone router ``expert_load_counter`` tensors before capture warmup so dummy warmup passes never pollute
    live ``BalancingBiasCallback`` counts."""
    saved: list[tuple[nn.Module, torch.Tensor]] = []
    seen: set[int] = set()
    for layer in getattr(backbone, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if not isinstance(mlp, nn.Module) or id(mlp) in seen:
            continue
        seen.add(id(mlp))
        counter = getattr(mlp, "expert_load_counter", None)
        if isinstance(counter, torch.Tensor):
            saved.append((mlp, counter.detach().clone()))
    return saved


def _restore_expert_load_counters(saved: list[tuple[nn.Module, torch.Tensor]]) -> None:
    with torch.no_grad():
        for mlp, snap in saved:
            counter = getattr(mlp, "expert_load_counter", None)
            if isinstance(counter, torch.Tensor) and counter.shape == snap.shape:
                counter.copy_(snap)


@dataclass(frozen=True)
class MonolithicBackboneSignature:
    """Immutable capture key for :class:`Inkling2MonolithicBackboneRunner`."""

    batch_size: int
    seq_len: int
    hidden_size: int
    x_dtype: torch.dtype
    x_requires_grad: bool
    pos_shape: tuple[int, ...]
    pos_dtype: torch.dtype
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device


class Inkling2SeamGraph:
    """One optional graph pair with exact signatures and bounded lifetime."""

    def __init__(self, name: str, *, single_output: bool = True) -> None:
        self._name = name
        self._single_output = single_output
        self._signature: object = None
        self._slot: _StaticGraphSlot | None = None
        self._capture_fn: Callable | None = None
        self._attempted = False
        self._in_flight = False
        self._generation = 0

    def try_run(
        self,
        signature: object,
        fn: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
        inputs: tuple[torch.Tensor, ...],
        params: tuple[nn.Parameter, ...] = (),
        *,
        linked: int = 0,
        extra_bytes: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        device = inputs[0].device
        if (
            device.type != "cuda"
            or self._in_flight
            or not torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        ac = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac else None
        capture_key = (signature, ac, ac_dtype)
        if self._slot is None and not self._attempted:
            self._attempted = True
            try:
                free, _ = torch.cuda.mem_get_info(device)
                if free < _min_free_capture_bytes() + extra_bytes:
                    return None
                static = tuple(
                    (t.detach() if idx < linked else t.detach().clone()).requires_grad_(t.requires_grad)
                    for idx, t in enumerate(inputs)
                )
                (self._slot,) = _capture_slots_two_phase(
                    specs=((fn, static, params, self._single_output),),
                    autocast_enabled=ac,
                    autocast_dtype=ac_dtype,
                    device=device,
                )
                self._signature = capture_key
                self._capture_fn = fn
            except Exception as exc:
                logger.warning("Inkling 2 %s graph capture failed; using eager execution: %s", self._name, exc)
                return None
        slot = self._slot
        if slot is None or capture_key != self._signature or len(inputs) != len(slot.static_user_inputs):
            return None
        if any(
            live.shape != static.shape
            or live.dtype != static.dtype
            or live.device != static.device
            or live.requires_grad != static.requires_grad
            or (idx < linked and live.data_ptr() != static.data_ptr())
            for idx, (live, static) in enumerate(zip(inputs, slot.static_user_inputs, strict=True))
        ):
            return None
        result = _StaticGraphSlotFn.apply(slot, (1 << linked) - 1, *inputs, *params)
        if self._single_output:
            return result

        # Unlinked outputs can outlive the caller and are overwritten on the next replay.
        loss, accuracy = result
        if loss.grad_fn is not None:
            self._generation += 1
            generation = self._generation
            self._in_flight = True
            weakref.finalize(loss.grad_fn, self._release, generation)
            loss.register_hook(lambda _grad: self._release_after_backward(generation))
        return loss.clone(), accuracy.detach().clone()

    def _release(self, generation: int) -> None:
        if generation == self._generation:
            self._in_flight = False

    def _release_after_backward(self, generation: int) -> None:
        if generation != self._generation:
            raise RuntimeError("Inkling 2 head graph backward cannot reuse a step overwritten by a later replay.")
        torch.autograd.Variable._execution_engine.queue_callback(lambda: self._release(generation))


@dataclass(frozen=True)
class MonolithicBuildPlan:
    """Segment specs, zero-copy carry links, and optional eager full-attention seams built for one backbone."""

    specs: tuple[
        tuple[
            Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
            tuple[torch.Tensor, ...],
            tuple[nn.Parameter, ...],
            bool,
        ],
        ...,
    ]
    fwd_input_links: dict[int, tuple[tuple[int, int, int], ...]]
    seam_runners: tuple[Callable[[torch.Tensor], Callable[..., torch.Tensor]], ...]
    seam_carry_counts: tuple[int, ...]
    num_calls: int
    compressed_calls: tuple[int, ...]
    extra_bytes: int


class Inkling2MonolithicBackboneRunner:
    """Monolithic / full-seam-chained backbone CUDA Graph runner for Inkling 2 and Inkling-2-Mini.

    Absorbs ALL Pieces A/B/C, ALL sliding-window ``inkling2_relative_attention`` calls, ALL single-GPU SonicMoE
    (QuACK symbolic ``run_gemm_plan`` + device-side routing sort / ``cu_seqlens`` / ``lpt_perm``) calls, ALL looped
    ``message_input`` calls, ``block_states`` updates, ``final_input``, and final ``norm`` into:
    - **1 Fwd + 1 Bwd (`2` graphs total)** whenever ``seq_len <= rel_extent`` (0 seams!), or
    - **(F + 1) Fwd + (F + 1) Bwd (`18` graphs on 48-call Mini)** on packed ``seq_len > rel_extent``, breaking ONLY
      at the ``F`` full-attention distant-prefix cores while zero-copy linking every carry tensor across segments.

    Includes automatic In-Graph Selective Pool Compression (``scoped_checkpoint_func`` on the cheapest sliding calls
    when pure ``TIER_0`` exceeds ``avail_vram - 20 GiB``) and falls back cleanly to piecewise or eager execution."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not monolithic_cuda_graphs_enabled()
        self._failed: bool = False
        self._captured: bool = False

        self._observed_sig: MonolithicBackboneSignature | None = None
        self._captured_sig: MonolithicBackboneSignature | None = None
        self._captured_pool_bytes: int = 0
        self._captured_extra_bytes: int = 0
        self._captured_num_calls: int = 0
        self._captured_compressed_calls: tuple[int, ...] = ()
        self._abandoned_sigs: set[tuple[int, int, torch.device, bool, torch.dtype | None]] = set()
        self._skip_logged: bool = False

        self._param_guards: tuple[tuple[nn.Parameter | torch.Tensor, int, bool], ...] = ()
        self._slots: tuple[_StaticGraphSlot, ...] = ()
        self._seam_runners: tuple[Callable[[torch.Tensor], Callable[..., torch.Tensor]], ...] = ()
        self._seam_carry_counts: tuple[int, ...] = ()
        self._shared_pos_ids: torch.Tensor | None = None
        self._shared_pos_i32: torch.Tensor | None = None

        self._in_flight_replay: bool = False
        self._replay_gen: int = 0
        self._replay_count: int = 0

    @property
    def replay_count(self) -> int:
        return self._replay_count

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def num_segments(self) -> int:
        return len(self._slots)

    @property
    def num_seams(self) -> int:
        return len(self._seam_runners)

    @property
    def compressed_calls(self) -> tuple[int, ...]:
        return self._captured_compressed_calls

    @property
    def captured_pool_bytes(self) -> int:
        return self._captured_pool_bytes if self._captured else 0

    @property
    def captured_extra_bytes(self) -> int:
        return self._captured_extra_bytes if self._captured else 0

    def _log_skip_once(self, reason: str) -> None:
        if not self._skip_logged and is_global_main_process():
            self._skip_logged = True
            logger.info(f"Inkling2MonolithicBackboneRunner skipped capture: {reason}; falling back.")

    @staticmethod
    def _sig_key(
        batch_size: int,
        seq_len: int,
        device: torch.device,
        ac_enabled: bool,
        ac_dtype: torch.dtype | None,
    ) -> tuple[int, int, torch.device, bool, torch.dtype | None]:
        return (batch_size, seq_len, device, ac_enabled, ac_dtype)

    def invalidate(self, *, abandon: bool = False) -> None:
        if abandon and self._captured_sig is not None:
            sig = self._captured_sig
            self._abandoned_sigs.add(
                self._sig_key(sig.batch_size, sig.seq_len, sig.device, sig.autocast_enabled, sig.autocast_dtype)
            )
        self._captured = False
        self._in_flight_replay = False
        self._replay_count = 0
        self._captured_sig = None
        self._captured_pool_bytes = 0
        self._captured_extra_bytes = 0
        self._captured_num_calls = 0
        self._captured_compressed_calls = ()
        self._param_guards = ()
        self._slots = ()
        self._seam_runners = ()
        self._seam_carry_counts = ()
        self._shared_pos_ids = None
        self._shared_pos_i32 = None

    def _clear_in_flight(self, gen: int) -> None:
        if self._replay_gen == gen:
            self._in_flight_replay = False

    def _track_step_output(self, output: torch.Tensor) -> None:
        if output.requires_grad and output.grad_fn is not None:
            self._replay_gen += 1
            gen = self._replay_gen
            self._in_flight_replay = True
            weakref.finalize(output.grad_fn, self._clear_in_flight, gen)

            def _on_backward_start(_grad, _gen: int = gen):
                torch.autograd.Variable._execution_engine.queue_callback(lambda: self._clear_in_flight(_gen))
                return None

            output.register_hook(_on_backward_start)

    def _available_vram_bytes(self, device: torch.device) -> int | None:
        if device.type != "cuda":
            return (1 << 40) if self._allow_cpu_for_test else None
        try:
            free_mem, _total_mem = torch.cuda.mem_get_info(device)
            cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
            return int(free_mem) + cached_free
        except Exception:
            return None

    def _copy_shared_pos(self, position_ids: torch.Tensor) -> torch.Tensor:
        assert self._shared_pos_ids is not None and self._shared_pos_i32 is not None
        if self._shared_pos_ids.data_ptr() != position_ids.data_ptr():
            self._shared_pos_ids.copy_(position_ids)
        self._shared_pos_i32.copy_(position_ids)
        return self._shared_pos_ids

    def _matches_sig(
        self,
        sig: MonolithicBackboneSignature,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        ac_enabled: bool,
        ac_dtype: torch.dtype | None,
    ) -> bool:
        return (
            sig.batch_size == int(inputs_embeds.shape[0])
            and sig.seq_len == int(inputs_embeds.shape[1])
            and sig.hidden_size == int(inputs_embeds.shape[2])
            and sig.x_dtype == inputs_embeds.dtype
            and sig.x_requires_grad == bool(inputs_embeds.requires_grad)
            and sig.pos_shape == tuple(position_ids.shape)
            and sig.pos_dtype == position_ids.dtype
            and sig.autocast_enabled == ac_enabled
            and sig.autocast_dtype == ac_dtype
            and sig.device == inputs_embeds.device
        )

    def _try_capture(
        self,
        backbone: nn.Module,
        sig: MonolithicBackboneSignature,
        *,
        plan_meta_fn: Callable[[nn.Module, int], tuple[int, int, int] | tuple[None, str] | None],
        build_plan_fn: Callable[
            [nn.Module, MonolithicBackboneSignature, torch.Tensor, int], MonolithicBuildPlan | None
        ],
    ) -> bool:
        meta = plan_meta_fn(backbone, sig.seq_len)
        if meta is None:
            self._log_skip_once("backbone schedule ineligible for monolithic capture")
            return False
        if len(meta) == 2 and meta[0] is None:
            self._log_skip_once(str(meta[1]))
            return False
        num_calls, max_compressible, n_seams = meta  # type: ignore[misc]
        x_bytes = sig.batch_size * sig.seq_len * sig.hidden_size * sig.x_dtype.itemsize
        avail = self._available_vram_bytes(sig.device)
        if avail is None:
            self._log_skip_once("unable to query free VRAM before monolithic capture")
            return False
        reserve = _min_free_capture_bytes()
        fits, n_compress, est_pool = _solve_monolithic_compression(
            num_calls=num_calls,
            max_compressible=max_compressible,
            x_bytes=x_bytes,
            avail_bytes=avail,
            reserve_bytes=reserve,
            n_seams=n_seams,
        )
        if not fits:
            self._log_skip_once(
                f"available VRAM {avail / (1 << 30):.2f} GiB < required {(est_pool + reserve) / (1 << 30):.2f} GiB "
                f"(min_pool={est_pool / (1 << 30):.2f} GiB at {n_compress}/{max_compressible} compressed + "
                f"reserve={reserve / (1 << 30):.1f} GiB)"
            )
            return False

        t0 = time.perf_counter()
        device = sig.device
        saved_counters = _snapshot_expert_load_counters(backbone)
        try:
            is_cuda = device.type == "cuda" and torch.cuda.is_available()
            if is_cuda:
                torch.cuda.empty_cache()
            pre_alloc = int(torch.cuda.memory_allocated(device)) if is_cuda else 0

            seq_arange = torch.arange(sig.pos_shape[-1], device=device, dtype=sig.pos_dtype)
            shared_pos_ids = seq_arange.unsqueeze(0).expand(sig.pos_shape).contiguous()
            shared_pos_i32 = shared_pos_ids.to(dtype=torch.int32).contiguous()
            setattr(shared_pos_ids, _POS_I32_CACHE_ATTR, shared_pos_i32)
            setattr(shared_pos_ids, _GRAPH_FORCE_POS_ATTR, True)

            plan = build_plan_fn(backbone, sig, shared_pos_ids, n_compress)
            if plan is None or not plan.specs:
                self._log_skip_once("monolithic segment builder returned ineligible plan")
                return False

            slots = _capture_slots_two_phase(
                specs=plan.specs,
                autocast_enabled=sig.autocast_enabled,
                autocast_dtype=sig.autocast_dtype,
                device=device,
                num_warmup_iters=_DEFAULT_WARMUP_ITERS,
                fwd_input_links=plan.fwd_input_links,
                inherit_link_requires_grad=True,
            )
            post_alloc = int(torch.cuda.memory_allocated(device)) if is_cuda else 0
            pool_bytes = max(0, post_alloc - pre_alloc)
            extra_bytes = int(shared_pos_ids.nbytes + shared_pos_i32.nbytes) + int(plan.extra_bytes)
        except Exception as exc:
            self._failed = True
            self.invalidate()
            if device.type == "cuda" and torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            if is_global_main_process():
                logger.warning(f"Inkling2MonolithicBackboneRunner capture failed ({exc!r}); falling back.")
            return False
        finally:
            _restore_expert_load_counters(saved_counters)

        self._slots = slots
        self._seam_runners = plan.seam_runners
        self._seam_carry_counts = plan.seam_carry_counts
        self._shared_pos_ids = shared_pos_ids
        self._shared_pos_i32 = shared_pos_i32
        self._param_guards = _collect_backbone_guards(backbone)
        self._captured_sig = sig
        self._captured_pool_bytes = pool_bytes
        self._captured_extra_bytes = extra_bytes
        self._captured_num_calls = plan.num_calls
        self._captured_compressed_calls = plan.compressed_calls
        self._captured = True

        if is_global_main_process():
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                f"Inkling2MonolithicBackboneRunner captured {len(slots)} segment(s) ({2 * len(slots)} graphs, "
                f"{len(plan.seam_runners)} full-attn seam(s), {len(plan.compressed_calls)}/{plan.num_calls} "
                f"compressed) for ({sig.batch_size}x{sig.seq_len}, {sig.x_dtype}) in {elapsed_ms:.1f} ms "
                f"(pool={pool_bytes / (1 << 30):.2f} GiB, est={est_pool / (1 << 30):.2f} GiB)."
            )
        return True

    def _replay_captured(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        seams = tuple(prepare(position_ids) for prepare in self._seam_runners)
        pos_arg = self._copy_shared_pos(position_ids)
        slots = self._slots
        slot0 = slots[0]
        # Segment 0: user inputs are (inputs_embeds, pos_arg); pos_arg already copied in-place (skip bit 1).
        out = _StaticGraphSlotFn.apply(slot0, 1 << 1, inputs_embeds, pos_arg, *slot0.trainable_params)

        for seam_idx, seam_fn in enumerate(seams):
            assert isinstance(out, tuple) and len(out) >= 5
            q_s, k_s, v_s, r_s, sinks = out[0], out[1], out[2], out[3], out[4]
            carry = out[5:]
            attn_out = seam_fn(q_s, k_s, v_s, r_s, sinks)
            next_slot = slots[seam_idx + 1]
            # Segment seam_idx + 1 inputs: (attn_out, *carry, pos_arg). Carry tensors + pos_arg are zero-copy linked!
            n_carry = len(carry)
            skip_mask = 0
            for c_i in range(n_carry):
                skip_mask |= 1 << (1 + c_i)
            skip_mask |= 1 << (1 + n_carry)
            out = _StaticGraphSlotFn.apply(
                next_slot, skip_mask, attn_out, *carry, pos_arg, *next_slot.trainable_params
            )

        assert isinstance(out, torch.Tensor)
        self._replay_count += 1
        self._track_step_output(out)
        return out

    def is_observing_pending(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor) -> bool:
        """True after Step 1 recorded ``_observed_sig`` so the caller runs Step 1 eager directly instead of starting
        piecewise graph observation that Step 2's monolithic capture will supersede."""
        if self._captured or self._disabled or self._failed or self._observed_sig is None:
            return False
        device = inputs_embeds.device
        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        cur_key = self._sig_key(int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1]), device, ac_enabled, ac_dtype)
        if cur_key in self._abandoned_sigs:
            return False
        return self._matches_sig(self._observed_sig, inputs_embeds, position_ids, ac_enabled, ac_dtype)

    def try_run_backbone(
        self,
        backbone: nn.Module,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        all_uncheckpointed: bool,
        plan_meta_fn: Callable[[nn.Module, int], tuple[int, int, int] | None],
        build_plan_fn: Callable[
            [nn.Module, MonolithicBackboneSignature, torch.Tensor, int], MonolithicBuildPlan | None
        ],
    ) -> torch.Tensor | None:
        """Observe on step 1, capture+replay on step 2, and replay on steady-state steps; returns ``None`` whenever
        the caller should run the normal eager/piecewise path instead."""
        if not all_uncheckpointed:
            if self._captured:
                self.invalidate(abandon=True)
            return None
        if (
            self._disabled
            or self._failed
            or inputs_embeds.ndim != 3
            or (
                not self._allow_cpu_for_test and (inputs_embeds.device.type != "cuda" or not torch.cuda.is_available())
            )
        ):
            return None

        device = inputs_embeds.device
        batch_size = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])
        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        cur_key = self._sig_key(batch_size, seq_len, device, ac_enabled, ac_dtype)

        if self._captured:
            if self._in_flight_replay:
                return None
            sig = self._captured_sig
            assert sig is not None
            if self._matches_sig(sig, inputs_embeds, position_ids, ac_enabled, ac_dtype) and _validate_param_guards(
                self._param_guards
            ):
                return self._replay_captured(inputs_embeds, position_ids)
            if not _validate_param_guards(self._param_guards):
                self.invalidate()
            return None

        if cur_key in self._abandoned_sigs:
            return None

        total_tokens = batch_size * seq_len
        max_tokens = _max_monolithic_capture_tokens()
        if max_tokens > 0 and total_tokens > max_tokens and not self._allow_cpu_for_test:
            self._log_skip_once(
                f"tokens={total_tokens} ({batch_size}x{seq_len}) exceeds "
                f"HALO_MONOLITHIC_CUDA_GRAPHS_MAX_TOKENS={max_tokens}"
            )
            self._abandoned_sigs.add(cur_key)
            return None

        max_seq = _max_capture_seq_len()
        if max_seq > 0 and seq_len > max_seq and not self._allow_cpu_for_test:
            self._log_skip_once(f"seq_len={seq_len} exceeds HALO_STATIC_CUDA_GRAPHS_MAX_SEQ={max_seq}")
            self._abandoned_sigs.add(cur_key)
            return None

        plain_ok, plain_reason = _check_monolithic_backbone_plain(backbone, allow_cpu=self._allow_cpu_for_test)
        if not plain_ok:
            self._disabled = True
            self._log_skip_once(plain_reason)
            return None

        if self._observed_sig is not None and self._matches_sig(
            self._observed_sig, inputs_embeds, position_ids, ac_enabled, ac_dtype
        ):
            if self._try_capture(backbone, self._observed_sig, plan_meta_fn=plan_meta_fn, build_plan_fn=build_plan_fn):
                return self._replay_captured(inputs_embeds, position_ids)
            self._abandoned_sigs.add(cur_key)
            return None

        # Step 1: record signature and return None so eager forward warms all kernels & router counters.
        self._observed_sig = MonolithicBackboneSignature(
            batch_size=batch_size,
            seq_len=seq_len,
            hidden_size=int(inputs_embeds.shape[2]),
            x_dtype=inputs_embeds.dtype,
            x_requires_grad=bool(inputs_embeds.requires_grad),
            pos_shape=tuple(position_ids.shape),
            pos_dtype=position_ids.dtype,
            autocast_enabled=ac_enabled,
            autocast_dtype=ac_dtype,
            device=device,
        )
        return None


def get_or_create_inkling2_monolithic_runner(backbone: nn.Module) -> Inkling2MonolithicBackboneRunner:
    """Attach and return a persistent :class:`Inkling2MonolithicBackboneRunner` on ``backbone``."""
    runner = getattr(backbone, "_halo_inkling2_monolithic_runner", None)
    if not isinstance(runner, Inkling2MonolithicBackboneRunner):
        runner = Inkling2MonolithicBackboneRunner()
        backbone._halo_inkling2_monolithic_runner = runner
    return runner
