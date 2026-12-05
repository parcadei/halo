"""Low-VRAM static-shape Tier-0 CUDA Graph runner for Muse decoder-layer subgraphs outside FlashAttention.

In packed SFT training, FlashAttention consumes per-step variable ``cu_seqlens`` while every surrounding RMSNorm,
packed QKVG/GateUp LoRA projection, QK-norm/RoPE (or NoPE), sigmoid attention gate, SwiGLU, O/Down projection, and
residual add operates on fixed ``[B, S, H]`` shapes.

This runner captures each layer's pre-attention (Subgraph A) and post-attention+MLP (Subgraph B) blocks in two
lifetime-isomorphic phases over ONE shared ``graph_pool_handle``, while:
- Chaining ``Subgraph B[i-1] -> Subgraph A[i]`` and ``gate_logits`` (``Subgraph A[i] -> Subgraph B[i]``) directly
  on zero-copy shared static storages inside the graph pool (zero inter-layer VRAM duplication or ``copy_``).
- Sharing ONE single set of backward activation gradient buffers across all ``L`` layers (cutting backward static
  VRAM by ``L``x — ~4.4 GiB total vs ~34 GiB naive on a 52-layer 30B model!).
- Supporting mixed RoPE + NoPE layer schedules (e.g. Muse Glimmer's 39 sliding-RoPE + 13 full-NoPE layers).
- Advancing an async GPU-scalar Philox seed every replay for fresh deterministic LoRA dropout masks.
- Guarding against ``zero_grad(set_to_none=True)``, gradient accumulation aliasing, multi-forward overlap, dynamic
  shapes, tight VRAM headroom, distributed/DTensor parameters, hooks, eval, and capture errors."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.kernels.fused_lora import lora_graph_seed_context
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_WARMUP_ITERS = 2
_MIN_FREE_HEADROOM_AFTER_CAPTURE_BYTES = 8 * 1024**3
_MAX_MONOLITHIC_TOKENS = 8192
_tls = threading.local()


def static_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Tier-0 static-shape decoder-layer CUDA Graphs (enabled by default)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def static_cuda_graphs_full_layer_enabled() -> bool:
    """Opt-out switch for full-layer chained CUDA Graphs capturing dense FlashAttention inside each layer."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_FULL_LAYER", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def static_cuda_graphs_monolithic_enabled() -> bool:
    """Opt-out switch for monolithic full-backbone CUDA Graphs (all L layers in 1 fwd + 1 bwd graph)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_MONOLITHIC", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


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


def _is_single_gpu_plain_model(layers: Sequence[nn.Module]) -> bool:
    """Strictly restrict static CUDA Graphs to single-GPU non-FSDP2/non-DTensor/hook-free models."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    for layer in layers:
        for sub in layer.modules():
            if _has_any_hooks(sub):
                return False
        for param in layer.parameters():
            if _is_dtensor(param) or not param.is_cuda:
                return False
        for buf in layer.buffers():
            if _is_dtensor(buf) or buf.requires_grad:
                return False
    return True


@dataclass(frozen=True)
class LayerObservation:
    """Shapes, dtypes, RoPE presence, and grad flags observed during a live Tier-0 eager pass for one layer."""

    x_shape: tuple[int, ...]
    x_dtype: torch.dtype
    x_requires_grad: bool
    has_rope: bool
    cos_shape: tuple[int, ...]
    cos_dtype: torch.dtype | None
    sin_shape: tuple[int, ...]
    sin_dtype: torch.dtype | None
    attn_out_shape: tuple[int, ...]
    attn_out_dtype: torch.dtype
    attn_out_requires_grad: bool
    gate_shape: tuple[int, ...]
    gate_dtype: torch.dtype
    gate_requires_grad: bool
    device: torch.device


@dataclass(frozen=True)
class CaptureSignature:
    """Immutable key identifying a captured static-shape execution regime (including mixed RoPE/NoPE schedule)."""

    num_layers: int
    batch_size: int
    seq_len: int
    x_shape: tuple[int, ...]
    x_dtype: torch.dtype
    x0_requires_grad: bool
    rope_mask: tuple[bool, ...]
    cos_shape: tuple[int, ...]
    cos_dtype: torch.dtype | None
    sin_shape: tuple[int, ...]
    sin_dtype: torch.dtype | None
    attn_out_shape: tuple[int, ...]
    attn_out_dtype: torch.dtype
    gate_shape: tuple[int, ...]
    gate_dtype: torch.dtype
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device
    full_layer: bool = False
    monolithic: bool = False


class _StaticGraphSlot:
    """Captured forward+backward CUDA graph pair and static IO/grad surfaces for one subgraph.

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
            if (skip_copy_mask >> i) & 1:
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

        # Prevent gradient-accumulation aliasing: if a previous micro-step's AccumulateGrad stored ``g_buf`` directly
        # as ``param.grad`` (when ``param.grad`` was None), detach a clone before replay overwrites ``g_buf``.
        for param, g_buf in slot.param_grad_pairs:
            if param.grad is not None and param.grad.data_ptr() == g_buf.data_ptr():
                param.grad = param.grad.clone()

        slot.bwd_graph.replay()
        return (None, None, *(b.detach() if b is not None else None for b in slot.static_grad_inputs))


def _unique_trainable_params(modules: Sequence[nn.Module]) -> tuple[nn.Parameter, ...]:
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for mod in modules:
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


def _estimate_extra_capture_bytes(
    layers: Sequence[nn.Module],
    sig: CaptureSignature,
) -> int:
    """Upper-bound extra HBM required by static attention inputs, shared grad buffers, and static param grad buffers."""
    elem_x = torch.empty((), dtype=sig.x_dtype).element_size()
    elem_attn = torch.empty((), dtype=sig.attn_out_dtype).element_size()
    elem_gate = torch.empty((), dtype=sig.gate_dtype).element_size()
    x_bytes = int(torch.Size(sig.x_shape).numel()) * elem_x
    attn_bytes = int(torch.Size(sig.attn_out_shape).numel()) * elem_attn
    gate_bytes = int(torch.Size(sig.gate_shape).numel()) * elem_gate
    param_grad_bytes = sum(
        p.numel() * p.element_size() for layer in layers for p in layer.parameters() if p.requires_grad
    )
    if sig.monolithic:
        # Monolithic full-backbone graph holds only 1 static_x_0 + 1 top grad_out + pool param grads (0 inter-layer d_x).
        return 2 * x_bytes + param_grad_bytes
    if sig.full_layer:
        # Full-layer chained mode holds only 1 layer0 static_x + 1 top grad_out + chained d_x + param grads in pool.
        return (sig.num_layers + 2) * x_bytes + param_grad_bytes
    # Per-layer static_attn_b + 1 layer0 static_x + shared activation grad buffers + static LoRA param grads.
    shared_grad_bytes = 3 * x_bytes + 4 * attn_bytes + 2 * gate_bytes
    return sig.num_layers * attn_bytes + x_bytes + shared_grad_bytes + param_grad_bytes


def _has_capture_vram_headroom(
    layers: Sequence[nn.Module],
    sig: CaptureSignature,
    *,
    predicted_peak_bytes: int = 0,
) -> bool:
    if sig.device.type != "cuda" or not torch.cuda.is_available():
        return True
    free_bytes, total_bytes = torch.cuda.mem_get_info(sig.device)
    cached_unused = max(0, torch.cuda.memory_reserved(sig.device) - torch.cuda.memory_allocated(sig.device))
    available = free_bytes + cached_unused
    extra = _estimate_extra_capture_bytes(layers, sig)
    if available < extra + _MIN_FREE_HEADROOM_AFTER_CAPTURE_BYTES:
        return False
    return not (
        predicted_peak_bytes > 0
        and (total_bytes - (predicted_peak_bytes + extra)) < _MIN_FREE_HEADROOM_AFTER_CAPTURE_BYTES
    )


def _capture_monolithic_two_phase(
    *,
    layers: Sequence[nn.Module],
    sig: CaptureSignature,
    build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]],
    gpu_step_seed: torch.Tensor,
    shared_cos: torch.Tensor | None,
    shared_sin: torch.Tensor | None,
    num_warmup_iters: int = _DEFAULT_WARMUP_ITERS,
) -> _StaticGraphSlot:
    """Capture ALL ``L`` decoder layers (including dense/sliding FlashAttention) into ONE monolithic forward graph and
    ONE monolithic backward graph over ONE shared ``graph_pool_handle`` (``2`` launches instead of ``2L``/``4L`` and
    zero inter-layer ``d_x`` retention across backward)."""
    device = sig.device
    mempool = torch.cuda.graph_pool_handle()
    fwd_graph = torch.cuda.CUDAGraph()
    bwd_graph = torch.cuda.CUDAGraph()

    ac_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=sig.autocast_dtype if sig.autocast_dtype is not None else torch.bfloat16,
            cache_enabled=False,
        )
        if sig.autocast_enabled
        else torch.amp.autocast(device_type="cuda", enabled=False)
    )

    layer_fns: list[tuple[Callable[..., torch.Tensor], tuple[nn.Parameter, ...], bool]] = []
    all_mods: list[nn.Module] = []
    for idx, layer in enumerate(layers):
        has_rope = sig.rope_mask[idx]
        fn_full, mods_full = build_full_layer_fn(layer, has_rope)
        all_mods.extend(mods_full)
        layer_fns.append((fn_full, _unique_trainable_params(mods_full), has_rope))
    all_trainable_params = _unique_trainable_params(all_mods)

    torch.cuda.synchronize(device)
    capture_stream = torch.cuda.Stream(device=device)

    warmup_indices: list[int] = []
    seen_variants: set[tuple[bool, int | None]] = set()
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        variant = (sig.rope_mask[idx], getattr(attn, "sliding_window", None))
        if variant not in seen_variants:
            seen_variants.add(variant)
            warmup_indices.append(idx)

    with torch.cuda.stream(capture_stream), ac_ctx:
        warm_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=True)
        for idx in warmup_indices:
            fn_full, params_full, has_rope = layer_fns[idx]
            u_warm = (
                (warm_x, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (warm_x,)
            )
            req_warm = tuple(t for t in (*u_warm, *params_full) if t.requires_grad)
            for _ in range(num_warmup_iters):
                with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                    out_w = fn_full(*u_warm)
                if out_w.requires_grad and req_warm:
                    g_w = torch.autograd.grad(
                        (out_w,), req_warm, (torch.zeros_like(out_w),), only_inputs=True, allow_unused=True
                    )
                    del g_w
                del out_w
        del warm_x

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
    uses_rope = any(sig.rope_mask) and shared_cos is not None and shared_sin is not None
    u_in: tuple[torch.Tensor, ...] = (static_x_0, shared_cos, shared_sin) if uses_rope else (static_x_0,)

    # Phase 1: Capture the entire L-layer forward stack in ONE CUDA graph over mempool.
    with ac_ctx:
        with torch.cuda.graph(fwd_graph, stream=capture_stream, pool=mempool):
            h = static_x_0
            for idx, (fn_full, _, has_rope) in enumerate(layer_fns):
                with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                    h = fn_full(h, shared_cos, shared_sin) if (has_rope and uses_rope) else fn_full(h)
            out_last = h
        det_out = out_last.detach()

        # Phase 2: Capture the entire L-layer backward in ONE CUDA graph over the same mempool.
        surface = u_in + all_trainable_params
        req_inputs = tuple(t for t in surface if t.requires_grad)
        go_last = torch.zeros_like(out_last) if out_last.requires_grad else None
        raw_grads: tuple[torch.Tensor | None, ...] | None = None
        if go_last is not None and req_inputs:
            with torch.cuda.graph(bwd_graph, stream=capture_stream, pool=mempool):
                raw_grads = torch.autograd.grad(
                    outputs=(out_last,),
                    inputs=req_inputs,
                    grad_outputs=(go_last,),
                    only_inputs=True,
                    allow_unused=True,
                )

        padded_gi: list[torch.Tensor | None] = []
        pos = 0
        for t in surface:
            if t.requires_grad and raw_grads is not None:
                g_val = raw_grads[pos]
                padded_gi.append(g_val.detach() if g_val is not None else None)
                pos += 1
            else:
                padded_gi.append(None)
        del out_last

    torch.cuda.synchronize(device)
    return _StaticGraphSlot(
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
        static_user_inputs=u_in,
        static_outputs=(det_out,),
        static_grad_outputs=(go_last,),
        static_grad_inputs=tuple(padded_gi),
        trainable_params=all_trainable_params,
        single_output=True,
    )


def _capture_full_layer_two_phase(
    *,
    layers: Sequence[nn.Module],
    sig: CaptureSignature,
    build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]],
    gpu_step_seed: torch.Tensor,
    shared_cos: torch.Tensor | None,
    shared_sin: torch.Tensor | None,
    num_warmup_iters: int = _DEFAULT_WARMUP_ITERS,
) -> tuple[_StaticGraphSlot, ...]:
    """Capture ``L`` full decoder layers (including dense/sliding FlashAttention) in two lifetime-isomorphic phases
    over ONE shared ``graph_pool_handle``, chaining ``out[i-1] -> x[i]`` in forward and ``d_x[i+1] -> grad_out[i]``
    in backward with zero inter-layer DtoD copies and zero ``param_grad`` copy kernels."""
    n_layers = len(layers)
    device = sig.device
    mempool = torch.cuda.graph_pool_handle()
    fwd_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]
    bwd_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]

    ac_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=sig.autocast_dtype if sig.autocast_dtype is not None else torch.bfloat16,
            cache_enabled=False,
        )
        if sig.autocast_enabled
        else torch.amp.autocast(device_type="cuda", enabled=False)
    )

    layer_fns: list[tuple[Callable[..., torch.Tensor], tuple[nn.Parameter, ...], bool]] = []
    for idx, layer in enumerate(layers):
        has_rope = sig.rope_mask[idx]
        fn_full, mods_full = build_full_layer_fn(layer, has_rope)
        layer_fns.append((fn_full, _unique_trainable_params(mods_full), has_rope))

    torch.cuda.synchronize(device)
    capture_stream = torch.cuda.Stream(device=device)

    # Warm up one representative layer per distinct (RoPE/NoPE, sliding_window) variant on capture_stream so
    # cuBLAS, Triton, and FA3 (both sliding and full fwd+bwd) initialize cleanly before graph capture.
    warmup_indices: list[int] = []
    seen_variants: set[tuple[bool, int | None]] = set()
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        variant = (sig.rope_mask[idx], getattr(attn, "sliding_window", None))
        if variant not in seen_variants:
            seen_variants.add(variant)
            warmup_indices.append(idx)

    with torch.cuda.stream(capture_stream), ac_ctx:
        warm_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=True)
        for idx in warmup_indices:
            fn_full, params_full, has_rope = layer_fns[idx]
            u_warm = (
                (warm_x, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (warm_x,)
            )
            req_warm = tuple(t for t in (*u_warm, *params_full) if t.requires_grad)
            for _ in range(num_warmup_iters):
                with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                    out_w = fn_full(*u_warm)
                if out_w.requires_grad and req_warm:
                    g_w = torch.autograd.grad(
                        (out_w,), req_warm, (torch.zeros_like(out_w),), only_inputs=True, allow_unused=True
                    )
                    del g_w
                del out_w
        del warm_x

    torch.cuda.synchronize(device)
    # Return cached-but-unused default-pool blocks (from prior eager steps + warmup) to the CUDA driver before the
    # private graph mempool allocates all L forward activations.
    torch.cuda.empty_cache()

    # Phase 1: Capture all forwards 0..L-1 chaining out[i-1] -> x[i] zero-copy inside mempool.
    static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
    static_inputs: list[tuple[torch.Tensor, ...]] = []
    live_outs: list[torch.Tensor | None] = [None] * n_layers
    det_outs: list[tuple[torch.Tensor, ...]] = []
    prev_out: torch.Tensor | None = None

    with ac_ctx:
        for idx, (fn_full, _, has_rope) in enumerate(layer_fns):
            x_in = static_x_0 if idx == 0 else prev_out.detach().requires_grad_(True)  # type: ignore[union-attr]
            u_in: tuple[torch.Tensor, ...] = (
                (x_in, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (x_in,)
            )
            static_inputs.append(u_in)
            with (
                torch.cuda.graph(fwd_graphs[idx], stream=capture_stream, pool=mempool),
                lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17),
            ):
                out = fn_full(*u_in)
            live_outs[idx] = out
            det_outs.append((out.detach(),))
            prev_out = out

    # Phase 2: Capture all backwards L-1..0 chaining d_x[i+1] -> grad_out[i] zero-copy and returning pool param grads
    # directly (zero param_grad or d_x DtoD copies inside bwd_graphs).
    go_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
    gi_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers

    with ac_ctx:
        for idx in range(n_layers - 1, -1, -1):
            _, params_full, _ = layer_fns[idx]
            out = live_outs[idx]
            assert out is not None
            u_in = static_inputs[idx]
            surface = u_in + params_full
            req_inputs = tuple(t for t in surface if t.requires_grad)

            go_0: torch.Tensor | None = None
            if out.requires_grad:
                if idx + 1 < n_layers and gi_list[idx + 1] and gi_list[idx + 1][0] is not None:
                    c_gi = gi_list[idx + 1][0]
                    assert c_gi is not None
                    if (
                        c_gi.shape == out.shape
                        and c_gi.dtype == out.dtype
                        and c_gi.device == out.device
                        and c_gi.stride() == out.stride()
                    ):
                        go_0 = c_gi
                if go_0 is None:
                    go_0 = torch.zeros_like(out)
            go_list[idx] = (go_0,)

            raw_grads: tuple[torch.Tensor | None, ...] | None = None
            if go_0 is not None and req_inputs:
                with torch.cuda.graph(bwd_graphs[idx], stream=capture_stream, pool=mempool):
                    raw_grads = torch.autograd.grad(
                        outputs=(out,),
                        inputs=req_inputs,
                        grad_outputs=(go_0,),
                        only_inputs=True,
                        allow_unused=True,
                    )

            padded_gi: list[torch.Tensor | None] = []
            pos = 0
            for t in surface:
                if t.requires_grad and raw_grads is not None:
                    g_val = raw_grads[pos]
                    padded_gi.append(g_val.detach() if g_val is not None else None)
                    pos += 1
                else:
                    padded_gi.append(None)
            gi_list[idx] = tuple(padded_gi)
            # Release capture-time forward autograd graph immediately so mempool reuses dead intermediates.
            live_outs[idx] = None

    torch.cuda.synchronize(device)
    return tuple(
        _StaticGraphSlot(
            fwd_graph=fwd_graphs[idx],
            bwd_graph=bwd_graphs[idx],
            static_user_inputs=static_inputs[idx],
            static_outputs=det_outs[idx],
            static_grad_outputs=go_list[idx],
            static_grad_inputs=gi_list[idx],
            trainable_params=layer_fns[idx][1],
            single_output=True,
        )
        for idx in range(n_layers)
    )


def _capture_chained_two_phase(
    *,
    layers: Sequence[nn.Module],
    sig: CaptureSignature,
    build_layer_fns: Callable[
        [nn.Module, bool],
        tuple[
            Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            Sequence[nn.Module],
            Callable[..., torch.Tensor],
            Sequence[nn.Module],
        ],
    ],
    gpu_step_seed: torch.Tensor,
    shared_cos: torch.Tensor | None,
    shared_sin: torch.Tensor | None,
    num_warmup_iters: int = _DEFAULT_WARMUP_ITERS,
) -> tuple[tuple[_StaticGraphSlot, ...], tuple[_StaticGraphSlot, ...]]:
    """Capture ``2L`` ordered subgraphs (``A_0, B_0, ..., A_{L-1}, B_{L-1}``) in two lifetime-isomorphic phases
    over ONE shared ``graph_pool_handle``, chaining ``B[i-1] -> A[i]`` and ``gate_logits`` with zero inter-layer
    duplication and sharing ONE set of activation gradient buffers across all ``L`` layers."""
    n_layers = len(layers)
    device = sig.device
    mempool = torch.cuda.graph_pool_handle()
    fwd_a_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]
    fwd_b_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]
    bwd_a_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]
    bwd_b_graphs = [torch.cuda.CUDAGraph() for _ in range(n_layers)]

    ac_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=sig.autocast_dtype if sig.autocast_dtype is not None else torch.bfloat16,
            cache_enabled=False,
        )
        if sig.autocast_enabled
        else torch.amp.autocast(device_type="cuda", enabled=False)
    )

    layer_fns: list[tuple[Callable, tuple[nn.Parameter, ...], Callable, tuple[nn.Parameter, ...], bool]] = []
    for idx, layer in enumerate(layers):
        has_rope = sig.rope_mask[idx]
        fn_a, mods_a, fn_b, mods_b = build_layer_fns(layer, has_rope)
        layer_fns.append((fn_a, _unique_trainable_params(mods_a), fn_b, _unique_trainable_params(mods_b), has_rope))

    torch.cuda.synchronize(device)
    capture_stream = torch.cuda.Stream(device=device)

    # Warm up representative RoPE + NoPE layers on capture_stream so per-stream cuBLAS/Triton handles initialize once.
    warmup_indices: list[int] = []
    first_rope = next((i for i, flag in enumerate(sig.rope_mask) if flag), None)
    first_nope = next((i for i, flag in enumerate(sig.rope_mask) if not flag), None)
    if first_rope is not None:
        warmup_indices.append(first_rope)
    if first_nope is not None:
        warmup_indices.append(first_nope)

    with torch.cuda.stream(capture_stream), ac_ctx:
        warm_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=True)
        warm_attn = torch.zeros(sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype, requires_grad=True)
        for idx in warmup_indices:
            fn_a, params_a, fn_b, params_b, has_rope = layer_fns[idx]
            u_a = (
                (warm_x, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (warm_x,)
            )
            for _ in range(num_warmup_iters):
                with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                    out_a = fn_a(*u_a)
                req_a = tuple(t for t in (*u_a, *params_a) if t.requires_grad)
                out_a_req = tuple(o for o in out_a if o.requires_grad)
                if out_a_req and req_a:
                    _ = torch.autograd.grad(
                        out_a_req,
                        req_a,
                        tuple(torch.zeros_like(o) for o in out_a_req),
                        only_inputs=True,
                        allow_unused=True,
                    )
                gate_w = out_a[3].detach().requires_grad_(True)
                with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 523):
                    out_b = fn_b(warm_x, warm_attn, gate_w)
                req_b = tuple(t for t in (warm_x, warm_attn, gate_w, *params_b) if t.requires_grad)
                if out_b.requires_grad and req_b:
                    _ = torch.autograd.grad(
                        (out_b,), req_b, (torch.zeros_like(out_b),), only_inputs=True, allow_unused=True
                    )
                del out_a, out_b, gate_w
        del warm_x, warm_attn

    torch.cuda.synchronize(device)
    # Return cached-but-unused default-pool blocks (from prior eager steps + warmup) to the CUDA driver so the
    # private graph mempool can allocate all 2L forward activations without hitting driver OOM.
    torch.cuda.empty_cache()

    # Phase 1: Capture all forwards A_0, B_0, ..., A_{L-1}, B_{L-1}, chaining static IO zero-copy across layers.
    static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
    static_inputs_a: list[tuple[torch.Tensor, ...]] = []
    static_inputs_b: list[tuple[torch.Tensor, ...]] = []
    live_out_a: list[tuple[torch.Tensor, ...] | None] = [None] * n_layers
    live_out_b: list[torch.Tensor | None] = [None] * n_layers
    det_out_a: list[tuple[torch.Tensor, ...]] = []
    det_out_b: list[tuple[torch.Tensor, ...]] = []

    prev_b_out: torch.Tensor | None = None
    with ac_ctx:
        for idx, (fn_a, _, fn_b, _, has_rope) in enumerate(layer_fns):
            x_rg = sig.x0_requires_grad if idx == 0 else True
            x_a = static_x_0 if idx == 0 else prev_b_out.detach().requires_grad_(True)  # type: ignore[union-attr]
            if has_rope and shared_cos is not None and shared_sin is not None:
                u_a: tuple[torch.Tensor, ...] = (x_a, shared_cos, shared_sin)
            else:
                u_a = (x_a,)
            static_inputs_a.append(u_a)

            with (
                torch.cuda.graph(fwd_a_graphs[idx], stream=capture_stream, pool=mempool),
                lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17),
            ):
                out_a = fn_a(*u_a)
            live_out_a[idx] = out_a
            det_out_a.append(tuple(o.detach() for o in out_a))

            res_b = x_a.detach().requires_grad_(x_rg)
            attn_b = torch.zeros(sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype, requires_grad=True)
            gate_b = out_a[3].detach().requires_grad_(True)
            u_b = (res_b, attn_b, gate_b)
            static_inputs_b.append(u_b)

            with (
                torch.cuda.graph(fwd_b_graphs[idx], stream=capture_stream, pool=mempool),
                lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 523),
            ):
                out_b = fn_b(*u_b)
            live_out_b[idx] = out_b
            det_out_b.append((out_b.detach(),))
            prev_b_out = out_b

    # Allocate ONE shared set of activation gradient buffers reused sequentially by all L layers in backward!
    out_a0 = det_out_a[0]
    for idx in range(1, n_layers):
        if len(det_out_a[idx]) != len(out_a0) or any(
            o.shape != ref.shape or o.dtype != ref.dtype for o, ref in zip(det_out_a[idx], out_a0, strict=True)
        ):
            raise ValueError(f"Non-uniform Subgraph-A output layout at layer {idx}")
    shared_gi_b_res = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype)
    shared_gi_b_attn = torch.zeros(sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype)
    shared_gi_b_gate = torch.zeros(sig.gate_shape, device=device, dtype=sig.gate_dtype)
    shared_gi_a_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype)
    shared_go_b = (torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype),)
    # Share d_gate output of Subgraph B directly as d_gate input of Subgraph A (zero copy, zero extra VRAM!).
    shared_go_a = (
        torch.zeros_like(out_a0[0]),
        torch.zeros_like(out_a0[1]),
        torch.zeros_like(out_a0[2]),
        shared_gi_b_gate,
    )

    # Phase 2: Capture all backwards B_{L-1}, A_{L-1}, ..., B_0, A_0, copying activation grads into shared buffers
    # and dropping each layer's capture-time autograd graph immediately so mempool reuses dead activations cleanly.
    gi_a_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
    gi_b_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
    go_a_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
    go_b_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers

    with ac_ctx:
        for idx in range(n_layers - 1, -1, -1):
            _, params_a, _, params_b, _ = layer_fns[idx]

            # --- Subgraph B backward ---
            out_b = live_out_b[idx]
            assert out_b is not None
            u_b = static_inputs_b[idx]
            surface_b = u_b + params_b
            go_b_eff: tuple[torch.Tensor | None, ...] = (shared_go_b[0] if out_b.requires_grad else None,)
            go_b_list[idx] = go_b_eff
            req_b = tuple(t for t in surface_b if t.requires_grad)

            param_bufs_b = tuple(torch.zeros_like(p) for p in params_b)
            act_dsts_b: tuple[torch.Tensor | None, ...] = (
                shared_gi_b_res if u_b[0].requires_grad else None,
                shared_gi_b_attn if u_b[1].requires_grad else None,
                shared_gi_b_gate if u_b[2].requires_grad else None,
            )
            all_dsts_b = (*act_dsts_b, *param_bufs_b)
            used_flags_b = [False] * len(surface_b)

            if out_b.requires_grad and req_b:
                with torch.cuda.graph(bwd_b_graphs[idx], stream=capture_stream, pool=mempool):
                    raw_gb = torch.autograd.grad(
                        outputs=(out_b,),
                        inputs=req_b,
                        grad_outputs=(shared_go_b[0],),
                        only_inputs=True,
                        allow_unused=True,
                    )
                    pos = 0
                    for s_i, (t, dst) in enumerate(zip(surface_b, all_dsts_b, strict=True)):
                        if t.requires_grad:
                            val = raw_gb[pos]
                            pos += 1
                            if val is not None and dst is not None:
                                dst.copy_(val)
                                used_flags_b[s_i] = True
                del raw_gb

            gi_b_list[idx] = tuple(
                dst if (used and dst is not None) else None for dst, used in zip(all_dsts_b, used_flags_b, strict=True)
            )
            live_out_b[idx] = None

            # --- Subgraph A backward ---
            out_a = live_out_a[idx]
            assert out_a is not None
            u_a = static_inputs_a[idx]
            surface_a = u_a + params_a
            go_a_eff = tuple(shared_go_a[k] if o.requires_grad else None for k, o in enumerate(out_a))
            go_a_list[idx] = go_a_eff
            out_a_req = tuple(o for o in out_a if o.requires_grad)
            go_a_req = tuple(g for g in go_a_eff if g is not None)
            req_a = tuple(t for t in surface_a if t.requires_grad)

            param_bufs_a = tuple(torch.zeros_like(p) for p in params_a)
            act_dsts_a: tuple[torch.Tensor | None, ...] = (
                shared_gi_a_x if u_a[0].requires_grad else None,
                *((None,) * (len(u_a) - 1)),
            )
            all_dsts_a = (*act_dsts_a, *param_bufs_a)
            used_flags_a = [False] * len(surface_a)

            if out_a_req and req_a:
                with torch.cuda.graph(bwd_a_graphs[idx], stream=capture_stream, pool=mempool):
                    raw_ga = torch.autograd.grad(
                        outputs=out_a_req,
                        inputs=req_a,
                        grad_outputs=go_a_req,
                        only_inputs=True,
                        allow_unused=True,
                    )
                    pos = 0
                    for s_i, (t, dst) in enumerate(zip(surface_a, all_dsts_a, strict=True)):
                        if t.requires_grad:
                            val = raw_ga[pos]
                            pos += 1
                            if val is not None and dst is not None:
                                dst.copy_(val)
                                used_flags_a[s_i] = True
                del raw_ga

            gi_a_list[idx] = tuple(
                dst if (used and dst is not None) else None for dst, used in zip(all_dsts_a, used_flags_a, strict=True)
            )
            live_out_a[idx] = None

    torch.cuda.synchronize(device)

    slots_a = tuple(
        _StaticGraphSlot(
            fwd_graph=fwd_a_graphs[idx],
            bwd_graph=bwd_a_graphs[idx],
            static_user_inputs=static_inputs_a[idx],
            static_outputs=det_out_a[idx],
            static_grad_outputs=go_a_list[idx],
            static_grad_inputs=gi_a_list[idx],
            trainable_params=layer_fns[idx][1],
            single_output=False,
        )
        for idx in range(n_layers)
    )
    slots_b = tuple(
        _StaticGraphSlot(
            fwd_graph=fwd_b_graphs[idx],
            bwd_graph=bwd_b_graphs[idx],
            static_user_inputs=static_inputs_b[idx],
            static_outputs=det_out_b[idx],
            static_grad_outputs=go_b_list[idx],
            static_grad_inputs=gi_b_list[idx],
            trainable_params=layer_fns[idx][3],
            single_output=True,
        )
        for idx in range(n_layers)
    )
    return slots_a, slots_b


class StaticBlockGraphRunner:
    """Per-backbone manager coordinating 1-step observation, low-VRAM 2-phase CUDA Graph capture, and safe replay."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not static_cuda_graphs_enabled()
        self._failed: bool = False
        self._captured: bool = False

        self._observed_sig: CaptureSignature | None = None
        self._observed_layers: dict[int, LayerObservation] = {}
        self._observing_step: bool = False
        self._observing_num_layers: int = 0
        self._observing_batch_size: int = 0
        self._observing_seq_len: int = 0
        self._observing_ac_enabled: bool = False
        self._observing_ac_dtype: torch.dtype | None = None
        self._observing_full_layer: bool = False
        self._observing_monolithic: bool = False

        self._captured_sig: CaptureSignature | None = None
        self._captured_pool_bytes: int = 0
        self._captured_extra_bytes: int = 0
        self._abandoned_sigs: set[CaptureSignature] = set()
        self._param_guards: tuple[tuple[nn.Parameter, int, bool], ...] = ()
        self._slots_a: tuple[_StaticGraphSlot, ...] = ()
        self._slots_b: tuple[_StaticGraphSlot, ...] = ()
        self._slots_full: tuple[_StaticGraphSlot, ...] = ()
        self._mono_slot: _StaticGraphSlot | None = None
        self._shared_cos: torch.Tensor | None = None
        self._shared_sin: torch.Tensor | None = None
        self._gpu_step_seed: torch.Tensor | None = None

        self._replaying_step: bool = False
        self._monolithic_step_active: bool = False
        self._in_flight_replay: bool = False
        self._copied_cos_ref: torch.Tensor | None = None
        self._copied_sin_ref: torch.Tensor | None = None
        self._copied_a0_src_ptr: int = 0
        self._copied_a0_src_version: int = -1
        self._copied_a0_dst_ptr: int = 0
        self._step_layer_idx_by_id: dict[int, int] = {}

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def is_replaying(self) -> bool:
        return self._replaying_step and self._captured

    @property
    def is_full_layer_replaying(self) -> bool:
        return self._replaying_step and self._captured and bool(self._slots_full)

    @property
    def is_monolithic_replaying(self) -> bool:
        return self._replaying_step and self._captured and self._mono_slot is not None

    @property
    def monolithic_step_active(self) -> bool:
        """Whether layer 0 executed the monolithic full-backbone graph during the active forward step."""
        return self._monolithic_step_active and self.is_monolithic_replaying

    @property
    def is_observing(self) -> bool:
        return self._observing_step

    @property
    def captured_pool_bytes(self) -> int:
        """Exact device bytes pinned by the live captured CUDA graph pool and static IO/grad buffers."""
        return self._captured_pool_bytes if self._captured else 0

    @property
    def captured_extra_bytes(self) -> int:
        """Estimated extra static IO/grad overhead bytes on top of steady-state Tier-0 activations."""
        return self._captured_extra_bytes if self._captured else 0

    @property
    def abandoned_sigs(self) -> frozenset[CaptureSignature]:
        return frozenset(self._abandoned_sigs)

    def invalidate(self, *, abandon_sig: bool = False) -> None:
        """Drop all captured CUDA graphs and static buffers cleanly.

        When ``abandon_sig=True`` (e.g. TapeSAC demoted a previously captured shape out of ``all_tier_0``),
        latches the signature into ``_abandoned_sigs`` so it never re-captures and oscillates."""
        sig = self._captured_sig
        was_cuda = sig is not None and sig.device.type == "cuda" and torch.cuda.is_available()
        if abandon_sig and sig is not None:
            self._abandoned_sigs.add(sig)
            self._observed_sig = None
        self._captured = False
        self._replaying_step = False
        self._monolithic_step_active = False
        self._in_flight_replay = False
        self._captured_sig = None
        self._captured_pool_bytes = 0
        self._captured_extra_bytes = 0
        self._param_guards = ()
        self._slots_a = ()
        self._slots_b = ()
        self._slots_full = ()
        self._mono_slot = None
        self._shared_cos = None
        self._shared_sin = None
        self._gpu_step_seed = None
        if was_cuda:
            torch.cuda.empty_cache()

    def layer_index(self, layer: nn.Module) -> int | None:
        return self._step_layer_idx_by_id.get(id(layer))

    def record_observation(
        self,
        layer_idx: int,
        *,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        attn_out: torch.Tensor,
        gate_logits: torch.Tensor,
    ) -> None:
        if not self._observing_step:
            return
        has_rope = cos is not None and sin is not None
        self._observed_layers[layer_idx] = LayerObservation(
            x_shape=tuple(hidden_states.shape),
            x_dtype=hidden_states.dtype,
            x_requires_grad=bool(hidden_states.requires_grad),
            has_rope=has_rope,
            cos_shape=tuple(cos.shape) if has_rope else (),
            cos_dtype=cos.dtype if has_rope else None,
            sin_shape=tuple(sin.shape) if has_rope else (),
            sin_dtype=sin.dtype if has_rope else None,
            attn_out_shape=tuple(attn_out.shape),
            attn_out_dtype=attn_out.dtype,
            attn_out_requires_grad=bool(attn_out.requires_grad),
            gate_shape=tuple(gate_logits.shape),
            gate_dtype=gate_logits.dtype,
            gate_requires_grad=bool(gate_logits.requires_grad),
            device=hidden_states.device,
        )

    def _finalize_observation(self) -> None:
        if not self._observing_step:
            return
        self._observing_step = False
        if len(self._observed_layers) != self._observing_num_layers or self._observing_num_layers == 0:
            self._observed_layers.clear()
            return
        obs0 = self._observed_layers[0]
        rope_mask: list[bool] = []
        ref_cos_shape: tuple[int, ...] = ()
        ref_cos_dtype: torch.dtype | None = None
        ref_sin_shape: tuple[int, ...] = ()
        ref_sin_dtype: torch.dtype | None = None
        for idx in range(self._observing_num_layers):
            obs = self._observed_layers[idx]
            if (
                obs.x_shape != obs0.x_shape
                or obs.x_dtype != obs0.x_dtype
                or obs.attn_out_shape != obs0.attn_out_shape
                or obs.attn_out_dtype != obs0.attn_out_dtype
                or obs.gate_shape != obs0.gate_shape
                or obs.gate_dtype != obs0.gate_dtype
                or obs.device != obs0.device
                or not obs.attn_out_requires_grad
                or not obs.gate_requires_grad
                or (idx > 0 and not obs.x_requires_grad)
            ):
                self._observed_layers.clear()
                return
            rope_mask.append(obs.has_rope)
            if obs.has_rope:
                if not ref_cos_shape:
                    ref_cos_shape = obs.cos_shape
                    ref_cos_dtype = obs.cos_dtype
                    ref_sin_shape = obs.sin_shape
                    ref_sin_dtype = obs.sin_dtype
                elif (
                    obs.cos_shape != ref_cos_shape
                    or obs.cos_dtype != ref_cos_dtype
                    or obs.sin_shape != ref_sin_shape
                    or obs.sin_dtype != ref_sin_dtype
                ):
                    self._observed_layers.clear()
                    return
        self._observed_sig = CaptureSignature(
            num_layers=self._observing_num_layers,
            batch_size=self._observing_batch_size,
            seq_len=self._observing_seq_len,
            x_shape=obs0.x_shape,
            x_dtype=obs0.x_dtype,
            x0_requires_grad=obs0.x_requires_grad,
            rope_mask=tuple(rope_mask),
            cos_shape=ref_cos_shape,
            cos_dtype=ref_cos_dtype,
            sin_shape=ref_sin_shape,
            sin_dtype=ref_sin_dtype,
            attn_out_shape=obs0.attn_out_shape,
            attn_out_dtype=obs0.attn_out_dtype,
            gate_shape=obs0.gate_shape,
            gate_dtype=obs0.gate_dtype,
            autocast_enabled=self._observing_ac_enabled,
            autocast_dtype=self._observing_ac_dtype,
            device=obs0.device,
            full_layer=self._observing_full_layer,
            monolithic=self._observing_monolithic,
        )
        self._observed_layers.clear()

    def _try_capture_monolithic(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]],
        *,
        predicted_peak_bytes: int = 0,
    ) -> bool:
        if sig.batch_size * sig.seq_len > _MAX_MONOLITHIC_TOKENS:
            return False
        if any(sig.rope_mask) and not sig.rope_mask[0]:
            return False
        if not self._allow_cpu_for_test and not _has_capture_vram_headroom(
            layers, sig, predicted_peak_bytes=predicted_peak_bytes
        ):
            if is_global_main_process():
                logger.info(
                    "StaticBlockGraphRunner skipped monolithic capture for shape=%s (insufficient VRAM headroom).",
                    sig.x_shape,
                )
            return False
        t0 = time.perf_counter()
        device = sig.device
        is_cuda = device.type == "cuda" and torch.cuda.is_available()
        pre_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
        gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
        shared_cos = (
            torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
            if (any(sig.rope_mask) and sig.cos_dtype is not None)
            else None
        )
        shared_sin = (
            torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)
            if (any(sig.rope_mask) and sig.sin_dtype is not None)
            else None
        )
        mono_slot = _capture_monolithic_two_phase(
            layers=layers,
            sig=sig,
            build_full_layer_fn=build_full_layer_fn,
            gpu_step_seed=gpu_step_seed,
            shared_cos=shared_cos,
            shared_sin=shared_sin,
        )
        est_extra = _estimate_extra_capture_bytes(layers, sig)
        post_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
        self._mono_slot = mono_slot
        self._slots_full = ()
        self._slots_a = ()
        self._slots_b = ()
        self._shared_cos = shared_cos
        self._shared_sin = shared_sin
        self._gpu_step_seed = gpu_step_seed
        self._captured_sig = sig
        self._captured_extra_bytes = est_extra
        self._captured_pool_bytes = max(0, post_alloc - pre_alloc) if is_cuda else est_extra
        self._param_guards = _all_layer_param_guards(layers)
        self._captured = True
        elapsed = time.perf_counter() - t0
        if is_global_main_process():
            gib = 1024.0**3
            logger.info(
                "StaticBlockGraphRunner captured 1 monolithic %d-layer CUDA graph pair (1 fwd + 1 bwd, rope=%d, "
                "nope=%d) for shape=%s dtype=%s in %.2fs (pool=%.2fGiB, est_extra=%.2fGiB)",
                len(layers),
                sum(sig.rope_mask),
                len(sig.rope_mask) - sum(sig.rope_mask),
                sig.x_shape,
                sig.x_dtype,
                elapsed,
                self._captured_pool_bytes / gib,
                est_extra / gib,
            )
        return True

    def _try_capture_full_layer(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]],
        *,
        predicted_peak_bytes: int = 0,
    ) -> bool:
        if not self._allow_cpu_for_test and not _has_capture_vram_headroom(
            layers, sig, predicted_peak_bytes=predicted_peak_bytes
        ):
            if is_global_main_process():
                logger.info(
                    "StaticBlockGraphRunner skipped full-layer capture for shape=%s (insufficient VRAM headroom).",
                    sig.x_shape,
                )
            return False
        t0 = time.perf_counter()
        device = sig.device
        is_cuda = device.type == "cuda" and torch.cuda.is_available()
        pre_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
        gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
        shared_cos = (
            torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
            if (any(sig.rope_mask) and sig.cos_dtype is not None)
            else None
        )
        shared_sin = (
            torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)
            if (any(sig.rope_mask) and sig.sin_dtype is not None)
            else None
        )
        slots_full = _capture_full_layer_two_phase(
            layers=layers,
            sig=sig,
            build_full_layer_fn=build_full_layer_fn,
            gpu_step_seed=gpu_step_seed,
            shared_cos=shared_cos,
            shared_sin=shared_sin,
        )
        est_extra = _estimate_extra_capture_bytes(layers, sig)
        post_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
        self._slots_full = slots_full
        self._slots_a = ()
        self._slots_b = ()
        self._shared_cos = shared_cos
        self._shared_sin = shared_sin
        self._gpu_step_seed = gpu_step_seed
        self._captured_sig = sig
        self._captured_extra_bytes = est_extra
        self._captured_pool_bytes = max(0, post_alloc - pre_alloc) if is_cuda else est_extra
        self._param_guards = _all_layer_param_guards(layers)
        self._captured = True
        elapsed = time.perf_counter() - t0
        if is_global_main_process():
            gib = 1024.0**3
            logger.info(
                "StaticBlockGraphRunner captured %d full-layer chained CUDA graphs (%d fwd+bwd pairs, rope=%d, "
                "nope=%d) for shape=%s dtype=%s in %.2fs (pool=%.2fGiB, est_extra=%.2fGiB)",
                len(layers),
                len(layers),
                sum(sig.rope_mask),
                len(sig.rope_mask) - sum(sig.rope_mask),
                sig.x_shape,
                sig.x_dtype,
                elapsed,
                self._captured_pool_bytes / gib,
                est_extra / gib,
            )
        return True

    def _try_capture(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_layer_fns: Callable[
            [nn.Module, bool],
            tuple[
                Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                Sequence[nn.Module],
                Callable[..., torch.Tensor],
                Sequence[nn.Module],
            ],
        ],
        *,
        predicted_peak_bytes: int = 0,
        build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]]
        | None = None,
    ) -> bool:
        if sig in self._abandoned_sigs:
            self._observed_sig = None
            return False

        if sig.monolithic and sig.full_layer and build_full_layer_fn is not None:
            try:
                if self._try_capture_monolithic(
                    layers, sig, build_full_layer_fn, predicted_peak_bytes=predicted_peak_bytes
                ):
                    return True
            except Exception as exc:
                self.invalidate()
                if is_global_main_process():
                    logger.warning(
                        "StaticBlockGraphRunner monolithic capture failed (%s: %s); falling back to per-layer "
                        "full-layer CUDA graphs.",
                        type(exc).__name__,
                        exc,
                    )
            sig = CaptureSignature(**{**sig.__dict__, "monolithic": False})
            if sig in self._abandoned_sigs:
                self._observed_sig = None
                return False

        if sig.full_layer and build_full_layer_fn is not None:
            try:
                if self._try_capture_full_layer(
                    layers, sig, build_full_layer_fn, predicted_peak_bytes=predicted_peak_bytes
                ):
                    return True
            except Exception as exc:
                self.invalidate()
                if is_global_main_process():
                    logger.warning(
                        "StaticBlockGraphRunner full-layer capture failed (%s: %s); falling back to split 2-subgraph "
                        "CUDA graphs.",
                        type(exc).__name__,
                        exc,
                    )
            sig = CaptureSignature(**{**sig.__dict__, "full_layer": False, "monolithic": False})
            if sig in self._abandoned_sigs:
                self._observed_sig = None
                return False

        if not self._allow_cpu_for_test and not _has_capture_vram_headroom(
            layers, sig, predicted_peak_bytes=predicted_peak_bytes
        ):
            if is_global_main_process():
                logger.info(
                    "StaticBlockGraphRunner skipped capture for shape=%s (insufficient VRAM headroom for safe capture).",
                    sig.x_shape,
                )
            self._observed_sig = None
            return False

        t0 = time.perf_counter()
        try:
            device = sig.device
            is_cuda = device.type == "cuda" and torch.cuda.is_available()
            pre_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
            gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
            shared_cos = (
                torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
                if (any(sig.rope_mask) and sig.cos_dtype is not None)
                else None
            )
            shared_sin = (
                torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)
                if (any(sig.rope_mask) and sig.sin_dtype is not None)
                else None
            )
            slots_a, slots_b = _capture_chained_two_phase(
                layers=layers,
                sig=sig,
                build_layer_fns=build_layer_fns,
                gpu_step_seed=gpu_step_seed,
                shared_cos=shared_cos,
                shared_sin=shared_sin,
            )
            est_extra = _estimate_extra_capture_bytes(layers, sig)
            post_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0
            self._slots_full = ()
            self._slots_a = slots_a
            self._slots_b = slots_b
            self._shared_cos = shared_cos
            self._shared_sin = shared_sin
            self._gpu_step_seed = gpu_step_seed
            self._captured_sig = sig
            self._captured_extra_bytes = est_extra
            self._captured_pool_bytes = max(0, post_alloc - pre_alloc) if is_cuda else est_extra
            self._param_guards = _all_layer_param_guards(layers)
            self._captured = True
            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                gib = 1024.0**3
                logger.info(
                    "StaticBlockGraphRunner captured %d layers (%d fwd+bwd CUDA graphs, rope=%d, nope=%d) "
                    "for shape=%s dtype=%s in %.2fs (pool=%.2fGiB, est_extra=%.2fGiB)",
                    len(layers),
                    2 * len(layers),
                    sum(sig.rope_mask),
                    len(sig.rope_mask) - sum(sig.rope_mask),
                    sig.x_shape,
                    sig.x_dtype,
                    elapsed,
                    self._captured_pool_bytes / gib,
                    est_extra / gib,
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if is_global_main_process():
                logger.warning(
                    "StaticBlockGraphRunner disabled after capture error (%s: %s); falling back to eager.",
                    type(exc).__name__,
                    exc,
                )
            return False

    def _mark_replay_complete(self) -> None:
        self._in_flight_replay = False

    def _detach_aliased_full_layer_param_grads(self) -> None:
        """Clone any ``param.grad`` still aliasing a full-layer or monolithic mempool grad slot before forward replay.

        In full-layer and monolithic modes, ``bwd_graph`` returns mempool-resident parameter gradient tensors directly
        (zero ``copy_``). Because Phase 2 backward capture can reuse dead Phase 1 forward-activation memory inside the
        shared ``mempool``, a live ``param.grad`` aliasing ``g_buf`` (under ``grad_accum > 1`` or
        ``zero_grad(set_to_none=False)``) must be moved out of the pool before the next step's forward overwrites
        those addresses. Zero cost when ``param.grad`` is ``None`` or already outside the pool."""
        slots = (self._mono_slot,) if self._mono_slot is not None else self._slots_full
        for slot in slots:
            for param, g_buf in slot.param_grad_pairs:
                if param.grad is not None and param.grad.data_ptr() == g_buf.data_ptr():
                    param.grad = param.grad.clone()

    def track_step_output(self, output_tensor: torch.Tensor | None) -> None:
        """Arm multi-forward protection: keep ``_in_flight_replay`` set until backward finishes or ``output_tensor``
        is freed, so a second live forward before the first backward falls back to eager."""
        if not self._replaying_step or output_tensor is None or not output_tensor.requires_grad:
            return
        self._in_flight_replay = True
        weakref.finalize(output_tensor, self._mark_replay_complete)

        def _on_backward_start(_grad):
            torch.autograd.Variable._execution_engine.queue_callback(self._mark_replay_complete)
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
        all_tier_0: bool,
        build_layer_fns: Callable[
            [nn.Module, bool],
            tuple[
                Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                Sequence[nn.Module],
                Callable[..., torch.Tensor],
                Sequence[nn.Module],
            ],
        ],
        predicted_peak_bytes: int = 0,
        full_layer_eligible: bool = False,
        monolithic_eligible: bool | None = None,
        build_full_layer_fn: Callable[[nn.Module, bool], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]]
        | None = None,
    ):
        """Per-backbone-forward context activating observation, 1-time 2-phase capture, or zero-overhead replay."""
        if not all_tier_0 and self._captured:
            self.invalidate(abandon_sig=True)
        if (
            self._disabled
            or self._failed
            or not all_tier_0
            or not layers
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            yield None
            return

        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        want_full_layer = bool(
            full_layer_eligible and build_full_layer_fn is not None and static_cuda_graphs_full_layer_enabled()
        )
        mono_ok = full_layer_eligible if monolithic_eligible is None else bool(monolithic_eligible)
        want_monolithic = bool(
            want_full_layer
            and mono_ok
            and static_cuda_graphs_monolithic_enabled()
            and (batch_size * seq_len) <= _MAX_MONOLITHIC_TOKENS
        )

        if any(
            s.num_layers == len(layers)
            and s.batch_size == batch_size
            and s.seq_len == seq_len
            and s.device == device
            and s.autocast_enabled == ac_enabled
            and s.autocast_dtype == ac_dtype
            for s in self._abandoned_sigs
        ):
            yield None
            return

        if self._captured:
            if self._in_flight_replay:
                yield None
                return
            sig = self._captured_sig
            assert sig is not None
            if (
                sig.num_layers == len(layers)
                and sig.batch_size == batch_size
                and sig.seq_len == seq_len
                and sig.device == device
                and sig.autocast_enabled == ac_enabled
                and sig.autocast_dtype == ac_dtype
                and (not sig.full_layer or want_full_layer)
                and (not sig.monolithic or want_monolithic)
                and _validate_param_guards(self._param_guards)
            ):
                if self._mono_slot is not None or self._slots_full:
                    self._detach_aliased_full_layer_param_grads()
                if self._gpu_step_seed is not None:
                    self._gpu_step_seed.add_(1)
                self._replaying_step = True
                self._monolithic_step_active = False
                self._copied_cos_ref = None
                self._copied_sin_ref = None
                self._copied_a0_src_ptr = 0
                self._copied_a0_src_version = -1
                self._copied_a0_dst_ptr = 0
                self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
                prev = getattr(_tls, "runner", None)
                _tls.runner = self
                try:
                    yield self
                finally:
                    _tls.runner = prev
                    self._replaying_step = False
                    self._monolithic_step_active = False
                    self._copied_cos_ref = None
                    self._copied_sin_ref = None
                    self._copied_a0_src_ptr = 0
                    self._copied_a0_src_version = -1
                    self._copied_a0_dst_ptr = 0
                return
            if not _validate_param_guards(self._param_guards) or (
                device.type == "cuda" and (batch_size * seq_len) > (sig.batch_size * sig.seq_len)
            ):
                self.invalidate()
            yield None
            return

        if not _is_single_gpu_plain_model(layers) and not self._allow_cpu_for_test:
            self._disabled = True
            yield None
            return

        if (
            self._observed_sig is not None
            and self._observed_sig.num_layers == len(layers)
            and self._observed_sig.batch_size == batch_size
            and self._observed_sig.seq_len == seq_len
            and self._observed_sig.device == device
            and self._observed_sig.autocast_enabled == ac_enabled
            and self._observed_sig.autocast_dtype == ac_dtype
        ):
            obs_full = bool(self._observed_sig.full_layer and want_full_layer)
            obs_mono = bool(self._observed_sig.monolithic and want_monolithic and obs_full)
            capture_sig = CaptureSignature(
                **{
                    **self._observed_sig.__dict__,
                    "full_layer": obs_full,
                    "monolithic": obs_mono,
                }
            )
            if self._try_capture(
                layers,
                capture_sig,
                build_layer_fns,
                predicted_peak_bytes=predicted_peak_bytes,
                build_full_layer_fn=build_full_layer_fn,
            ):
                if self._mono_slot is not None or self._slots_full:
                    self._detach_aliased_full_layer_param_grads()
                if self._gpu_step_seed is not None:
                    self._gpu_step_seed.add_(1)
                self._replaying_step = True
                self._monolithic_step_active = False
                self._copied_cos_ref = None
                self._copied_sin_ref = None
                self._copied_a0_src_ptr = 0
                self._copied_a0_src_version = -1
                self._copied_a0_dst_ptr = 0
                self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
                prev = getattr(_tls, "runner", None)
                _tls.runner = self
                try:
                    yield self
                finally:
                    _tls.runner = prev
                    self._replaying_step = False
                    self._monolithic_step_active = False
                    self._copied_cos_ref = None
                    self._copied_sin_ref = None
                    self._copied_a0_src_ptr = 0
                    self._copied_a0_src_version = -1
                    self._copied_a0_dst_ptr = 0
                return
            yield None
            return

        # First eligible Tier-0 step: observe exact tensor shapes, dtypes, RoPE/NoPE mask, and requires_grad flags.
        self._observed_layers.clear()
        self._observing_step = True
        self._observing_num_layers = len(layers)
        self._observing_batch_size = batch_size
        self._observing_seq_len = seq_len
        self._observing_ac_enabled = ac_enabled
        self._observing_ac_dtype = ac_dtype
        self._observing_full_layer = want_full_layer
        self._observing_monolithic = want_monolithic
        self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
        prev = getattr(_tls, "runner", None)
        _tls.runner = self
        try:
            yield self
        finally:
            _tls.runner = prev
            self._finalize_observation()

    def _copy_shared_rope(self, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos_arg = cos
        sin_arg = sin
        if self._shared_cos is not None and self._shared_sin is not None:
            if cos is not self._copied_cos_ref:
                if self._shared_cos.data_ptr() != cos.data_ptr():
                    self._shared_cos.copy_(cos)
                self._copied_cos_ref = cos
            if sin is not self._copied_sin_ref:
                if self._shared_sin.data_ptr() != sin.data_ptr():
                    self._shared_sin.copy_(sin)
                self._copied_sin_ref = sin
            cos_arg = self._shared_cos
            sin_arg = self._shared_sin
        return cos_arg, sin_arg

    def _matches_layer_io(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> bool:
        sig = self._captured_sig
        assert sig is not None
        expected_rg = sig.x0_requires_grad if layer_idx == 0 else True
        if (
            tuple(hidden_states.shape) != sig.x_shape
            or hidden_states.dtype != sig.x_dtype
            or bool(hidden_states.requires_grad) != expected_rg
        ):
            return False
        has_rope = cos is not None and sin is not None
        if has_rope != sig.rope_mask[layer_idx]:
            return False
        if has_rope:
            assert cos is not None and sin is not None
            return (
                tuple(cos.shape) == sig.cos_shape
                and cos.dtype == sig.cos_dtype
                and tuple(sin.shape) == sig.sin_shape
                and sin.dtype == sig.sin_dtype
            )
        return True

    def can_replay_monolithic(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> bool:
        if not self.is_monolithic_replaying or self._captured_sig is None or self._mono_slot is None:
            return False
        return self._matches_layer_io(0, hidden_states, cos, sin)

    def replay_monolithic(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        slot = self._mono_slot
        assert slot is not None
        self._monolithic_step_active = True
        if len(slot.static_user_inputs) == 3 and cos is not None and sin is not None:
            cos_arg, sin_arg = self._copy_shared_rope(cos, sin)
            return _StaticGraphSlotFn.apply(slot, 0, hidden_states, cos_arg, sin_arg, *slot.trainable_params)
        return _StaticGraphSlotFn.apply(slot, 0, hidden_states, *slot.trainable_params)

    def can_replay_full_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> bool:
        if not self.is_full_layer_replaying or self._captured_sig is None:
            return False
        return 0 <= layer_idx < len(self._slots_full) and self._matches_layer_io(layer_idx, hidden_states, cos, sin)

    def replay_full_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        slot = self._slots_full[layer_idx]
        if cos is not None and sin is not None:
            cos_arg, sin_arg = self._copy_shared_rope(cos, sin)
            return _StaticGraphSlotFn.apply(slot, 0, hidden_states, cos_arg, sin_arg, *slot.trainable_params)
        return _StaticGraphSlotFn.apply(slot, 0, hidden_states, *slot.trainable_params)

    def can_replay_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None or self._captured_sig.full_layer:
            return False
        return 0 <= layer_idx < len(self._slots_a) and self._matches_layer_io(layer_idx, hidden_states, cos, sin)

    def replay_subgraph_a(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        slot = self._slots_a[layer_idx]
        if layer_idx == 0:
            self._copied_a0_src_ptr = hidden_states.data_ptr()
            self._copied_a0_src_version = int(hidden_states._version)
            self._copied_a0_dst_ptr = slot.static_user_inputs[0].data_ptr()
        if cos is not None and sin is not None:
            cos_arg, sin_arg = self._copy_shared_rope(cos, sin)
            return _StaticGraphSlotFn.apply(slot, 0, hidden_states, cos_arg, sin_arg, *slot.trainable_params)
        return _StaticGraphSlotFn.apply(slot, 0, hidden_states, *slot.trainable_params)

    def replay_subgraph_b(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        gate_logits: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slots_b[layer_idx]
        skip_copy_mask = 0
        if (
            layer_idx == 0
            and residual.data_ptr() == self._copied_a0_src_ptr
            and int(residual._version) == self._copied_a0_src_version
            and slot.static_user_inputs[0].data_ptr() == self._copied_a0_dst_ptr
        ):
            # Layer 0's Subgraph A already copied ``hidden_states`` into ``static_x_0`` (shared with ``res_b``).
            skip_copy_mask |= 1
        return _StaticGraphSlotFn.apply(slot, skip_copy_mask, residual, attn_out, gate_logits, *slot.trainable_params)


def active_static_graph_runner() -> StaticBlockGraphRunner | None:
    """Currently active :class:`StaticBlockGraphRunner` on this thread, or ``None``."""
    return getattr(_tls, "runner", None)


def get_or_create_static_graph_runner(backbone: nn.Module) -> StaticBlockGraphRunner:
    """Attach and return a persistent :class:`StaticBlockGraphRunner` on ``backbone``."""
    runner = getattr(backbone, "_halo_static_graph_runner", None)
    if not isinstance(runner, StaticBlockGraphRunner):
        runner = StaticBlockGraphRunner()
        backbone._halo_static_graph_runner = runner
    return runner
