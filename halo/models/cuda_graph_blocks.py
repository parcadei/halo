"""OOM-proof static-shape Tier-0 CUDA Graph runner for decoder-layer subgraphs outside variable-length FlashAttention.

In packed SFT training, only FlashAttention reads variable per-batch ``cu_seqlens``. Every surrounding projection,
RMSNorm, RoPE, SwiGLU, LoRA adapter, and residual add operates on fixed ``[B, S, H]`` shapes. Capturing each layer's
pre-attention (Subgraph A) and post-attention+MLP (Subgraph B) blocks in a single lifetime-isomorphic 2-phase pass
(``fwd 0..2L-1`` keeping saved activations alive, then ``bwd 2L-1..0`` releasing them in reverse order over one shared
``graph_pool_handle``) collapses ~2,200 Python/CUDA kernel launches per step into ``4L`` graph replays with zero extra
peak activation VRAM, fresh GPU-seeded Philox LoRA dropout masks every step, and automatic eager fallback on shape
changes, distributed/DTensor parameters, hooks, eval, or capture errors."""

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

from halo.kernels.packed_lora import lora_graph_seed_context
from halo.models.causal_batch import build_causal_device_header, causal_batch_metadata_enabled
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_WARMUP_ITERS = 2
_tls = threading.local()


def static_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Tier-0 static-shape decoder-layer CUDA Graphs (enabled by default)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def static_cuda_graphs_full_layer_enabled() -> bool:
    """Opt-out switch for full-layer chained CUDA Graphs (capturing dense causal FlashAttention inside each layer)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_FULL_LAYER", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


_MONOLITHIC_DEFAULT_MAX_TOKENS = 4096
_MONOLITHIC_MIN_FREE_VRAM_BYTES = 16 * 1024 * 1024 * 1024


def monolithic_cuda_graph_enabled() -> bool:
    """Opt-out switch for 2-graph monolithic Fwd+CE / Bwd execution on small/medium single-GPU LoRA regimes."""
    if not (static_cuda_graphs_enabled() and static_cuda_graphs_full_layer_enabled()):
        return False
    raw = os.environ.get("HALO_MONOLITHIC_CUDA_GRAPH", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def backbone_cuda_graph_enabled() -> bool:
    """Opt-out switch for 2-graph backbone (``embed -> L layers -> norm`` Fwd / Bwd) with eager compacted CE."""
    if not (static_cuda_graphs_enabled() and static_cuda_graphs_full_layer_enabled()):
        return False
    raw = os.environ.get("HALO_BACKBONE_CUDA_GRAPH", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def monolithic_cuda_graph_max_tokens() -> int:
    """Maximum ``batch_size * seq_len`` eligible for monolithic Fwd+CE / Bwd capture (default 4096)."""
    raw = os.environ.get("HALO_MONOLITHIC_CUDA_GRAPH_MAX_TOKENS")
    if raw is not None:
        try:
            parsed = int(raw.strip())
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return _MONOLITHIC_DEFAULT_MAX_TOKENS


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


def has_only_input_require_grads_hook(module: nn.Module) -> bool:
    """True when ``module`` has no pre/backward hooks and at most HF's pure ``make_inputs_require_grads`` forward hook."""
    if (
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    ):
        return False
    fwd_hooks = getattr(module, "_forward_hooks", None)
    if not fwd_hooks:
        return True
    return all(
        getattr(fn, "__name__", "") in ("make_inputs_require_grads", "make_inputs_require_grad")
        for fn in fwd_hooks.values()
    )


def _is_single_gpu_plain_model(
    layers: Sequence[nn.Module],
    *,
    allow_input_grad_hook_modules: Sequence[nn.Module] = (),
) -> bool:
    """Strictly restrict static CUDA Graphs to single-GPU non-FSDP2/non-EP/non-DTensor/hook-free models."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    allowed_ids = {id(m) for m in allow_input_grad_hook_modules}
    for layer in layers:
        if getattr(layer, "_is_fsdp_managed_module", False) or getattr(layer, "_fsdp_state", None) is not None:
            return False
        for sub in layer.modules():
            if _has_any_hooks(sub) and (id(sub) not in allowed_ids or not has_only_input_require_grads_hook(sub)):
                return False
            if getattr(sub, "_is_fsdp_managed_module", False) or getattr(sub, "ep_size", 1) > 1:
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
    """Shapes, dtypes, and grad flags observed during a live Tier-0 eager pass for one decoder layer."""

    x_shape: tuple[int, ...]
    x_dtype: torch.dtype
    x_requires_grad: bool
    cos_shape: tuple[int, ...]
    cos_dtype: torch.dtype
    sin_shape: tuple[int, ...]
    sin_dtype: torch.dtype
    attn_out_shape: tuple[int, ...]
    attn_out_dtype: torch.dtype
    attn_out_requires_grad: bool
    device: torch.device


@dataclass(frozen=True)
class CaptureSignature:
    """Immutable key identifying a captured static-shape execution regime."""

    num_layers: int
    batch_size: int
    seq_len: int
    x_shape: tuple[int, ...]
    x_dtype: torch.dtype
    x0_requires_grad: bool
    cos_shape: tuple[int, ...]
    cos_dtype: torch.dtype
    sin_shape: tuple[int, ...]
    sin_dtype: torch.dtype
    attn_out_shape: tuple[int, ...]
    attn_out_dtype: torch.dtype
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device
    full_layer: bool = False


class _StaticGraphSlot:
    """Captured forward+backward CUDA graph pair and static IO surfaces for one subgraph.

    Held off any per-slot ``autograd.Function`` subclass so dropping a slot frees its CUDA graphs deterministically
    by reference count rather than waiting on cyclic GC (which could destroy graphs during an unrelated capture)."""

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
    def forward(ctx, slot: _StaticGraphSlot, *all_inputs: torch.Tensor):
        ctx.slot = slot
        n_user = len(slot.static_user_inputs)
        for i in range(n_user):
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
        return (None, *(b.detach() if b is not None else None for b in slot.static_grad_inputs))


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


def _capture_slots_two_phase(
    *,
    specs: Sequence[
        tuple[
            Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
            tuple[torch.Tensor, ...],
            tuple[nn.Parameter, ...],
            bool,
            int,
        ]
    ],
    gpu_step_seed: torch.Tensor,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype | None,
    device: torch.device,
    num_warmup_iters: int = _DEFAULT_WARMUP_ITERS,
    fwd_input_links: dict[int, tuple[tuple[int, int, int], ...]] | None = None,
    bwd_go_links: dict[int, tuple[tuple[int, int, int], ...]] | None = None,
) -> tuple[_StaticGraphSlot, ...]:
    """Capture ``N`` ordered subgraphs in two lifetime-isomorphic phases over ONE shared ``graph_pool_handle``:
    Phase 1 captures all forwards ``0..N-1`` holding saved activations alive (disjoint memory per layer) and optionally
    aliasing later slots' inputs directly to earlier slots' outputs (``fwd_input_links``) to eliminate inter-layer
    D2D copies; Phase 2 captures all backwards ``N-1..0`` in reverse order, optionally aliasing earlier slots'
    ``static_grad_outputs`` directly to downstream slots' ``static_grad_inputs`` (``bwd_go_links``) and releasing each
    layer's capture-time autograd graph immediately after its backward capture finishes."""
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

    # Warmup on the capture stream so per-stream cuBLAS/Triton/FA handles initialize before graph capture.
    with torch.cuda.stream(capture_stream), ac_ctx:
        for fn, user_inputs, trainable_params, _, salt in specs:
            surface = user_inputs + trainable_params
            req_inputs = tuple(t for t in surface if t.requires_grad)
            for _ in range(num_warmup_iters):
                with lora_graph_seed_context(gpu_step_seed, base_salt=salt):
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

    # Phase 1: Capture all forwards 0..N-1 holding live outputs (and their saved-for-backward tensors) alive.
    live_fwd_outputs: list[tuple[torch.Tensor, ...] | None] = [None] * n_slots
    detached_outputs: list[tuple[torch.Tensor, ...]] = []
    effective_user_inputs: list[tuple[torch.Tensor, ...]] = []
    with ac_ctx:
        for idx, (fn, base_inputs, _, _, salt) in enumerate(specs):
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
                        user_inputs_list[in_pos] = src_tensor.detach().requires_grad_(orig_in.requires_grad)
            user_inputs = tuple(user_inputs_list)
            effective_user_inputs.append(user_inputs)
            with (
                torch.cuda.graph(fwd_graphs[idx], stream=capture_stream, pool=mempool),
                lora_graph_seed_context(gpu_step_seed, base_salt=salt),
            ):
                raw_out = fn(*user_inputs)
            flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
            live_fwd_outputs[idx] = flat_out
            detached_outputs.append(tuple(o.detach() for o in flat_out))

    # Phase 2: Capture all backwards N-1..0 in exact runtime reverse order, releasing capture-time autograd graphs
    # immediately after each backward capture finishes.
    static_grad_outputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
    static_grad_inputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
    with ac_ctx:
        for idx in range(n_slots - 1, -1, -1):
            _, _, trainable_params, _, _ = specs[idx]
            user_inputs = effective_user_inputs[idx]
            flat_out = live_fwd_outputs[idx]
            assert flat_out is not None
            surface = user_inputs + trainable_params

            go_override: dict[int, torch.Tensor] = {}
            if bwd_go_links and idx in bwd_go_links:
                for out_pos, consumer_slot, consumer_in in bwd_go_links[idx]:
                    c_gi = static_grad_inputs_list[consumer_slot][consumer_in]
                    o_ref = flat_out[out_pos]
                    if (
                        c_gi is not None
                        and o_ref.requires_grad
                        and c_gi.shape == o_ref.shape
                        and c_gi.dtype == o_ref.dtype
                        and c_gi.device == o_ref.device
                    ):
                        go_override[out_pos] = c_gi

            static_go = tuple(
                (go_override[pos] if pos in go_override else torch.zeros_like(o)) if o.requires_grad else None
                for pos, o in enumerate(flat_out)
            )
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
            # Release live forward autograd graph so subsequent earlier-layer backwards can reuse dead buffers.
            live_fwd_outputs[idx] = None

    torch.cuda.synchronize(device)

    slots: list[_StaticGraphSlot] = []
    for idx, (_, _, trainable_params, single_output, _) in enumerate(specs):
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


class StaticBlockGraphRunner:
    """Per-backbone manager coordinating 1-step observation, 2-phase CUDA Graph capture, and safe per-step replay."""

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

        self._captured_sig: CaptureSignature | None = None
        # 1-way hysteresis latches preventing recapture ping-pong if a captured signature is ever invalidated
        # post-capture (e.g. parameter storage swap or TapeSAC downgrading from all-Tier-0 under tight VRAM).
        self._abandoned_sigs: set[CaptureSignature] = set()
        self._abandoned_regimes: set[tuple[int, int, int, torch.device, bool, torch.dtype | None]] = set()
        self._param_guards: tuple[tuple[nn.Parameter, int, bool], ...] = ()
        self._slots_a: tuple[_StaticGraphSlot, ...] = ()
        self._slots_b: tuple[_StaticGraphSlot, ...] = ()
        self._slots_full: tuple[_StaticGraphSlot, ...] = ()
        self._shared_cos: torch.Tensor | None = None
        self._shared_sin: torch.Tensor | None = None
        self._gpu_step_seed: torch.Tensor | None = None

        self._replaying_step: bool = False
        self._in_flight_replay: bool = False
        self._copied_cos_ref: torch.Tensor | None = None
        self._copied_sin_ref: torch.Tensor | None = None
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
    def is_observing(self) -> bool:
        return self._observing_step

    def invalidate(self, *, abandon_current: bool = False) -> None:
        """Drop all captured CUDA graphs and static buffers cleanly. When ``abandon_current=True``, latch the
        current signature permanently in ``_abandoned_sigs`` so this regime never recapture-ping-pongs."""
        if abandon_current and self._captured_sig is not None:
            sig = self._captured_sig
            self._abandoned_sigs.add(sig)
            self._abandoned_regimes.add(
                (sig.num_layers, sig.batch_size, sig.seq_len, sig.device, sig.autocast_enabled, sig.autocast_dtype)
            )
            self._observed_sig = None
            self._observed_layers.clear()
            self._observing_step = False
        self._captured = False
        self._replaying_step = False
        self._in_flight_replay = False
        self._captured_sig = None
        self._param_guards = ()
        self._slots_a = ()
        self._slots_b = ()
        self._slots_full = ()
        self._shared_cos = None
        self._shared_sin = None
        self._gpu_step_seed = None

    def layer_index(self, layer: nn.Module) -> int | None:
        return self._step_layer_idx_by_id.get(id(layer))

    def record_observation(
        self,
        layer_idx: int,
        *,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> None:
        if not self._observing_step:
            return
        self._observed_layers[layer_idx] = LayerObservation(
            x_shape=tuple(hidden_states.shape),
            x_dtype=hidden_states.dtype,
            x_requires_grad=bool(hidden_states.requires_grad),
            cos_shape=tuple(cos.shape),
            cos_dtype=cos.dtype,
            sin_shape=tuple(sin.shape),
            sin_dtype=sin.dtype,
            attn_out_shape=tuple(attn_out.shape),
            attn_out_dtype=attn_out.dtype,
            attn_out_requires_grad=bool(attn_out.requires_grad),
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
        # Verify every layer observed identical shapes and dtypes, and layers 1..L-1 have requires_grad=True.
        for idx in range(self._observing_num_layers):
            obs = self._observed_layers[idx]
            if (
                obs.x_shape != obs0.x_shape
                or obs.x_dtype != obs0.x_dtype
                or obs.cos_shape != obs0.cos_shape
                or obs.cos_dtype != obs0.cos_dtype
                or obs.sin_shape != obs0.sin_shape
                or obs.sin_dtype != obs0.sin_dtype
                or obs.attn_out_shape != obs0.attn_out_shape
                or obs.attn_out_dtype != obs0.attn_out_dtype
                or obs.device != obs0.device
                or not obs.attn_out_requires_grad
                or (idx > 0 and not obs.x_requires_grad)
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
            cos_shape=obs0.cos_shape,
            cos_dtype=obs0.cos_dtype,
            sin_shape=obs0.sin_shape,
            sin_dtype=obs0.sin_dtype,
            attn_out_shape=obs0.attn_out_shape,
            attn_out_dtype=obs0.attn_out_dtype,
            autocast_enabled=self._observing_ac_enabled,
            autocast_dtype=self._observing_ac_dtype,
            device=obs0.device,
            full_layer=self._observing_full_layer,
        )
        self._observed_layers.clear()

    def _try_capture_full_layer(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_full_layer_fn: Callable[[nn.Module], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]],
    ) -> bool:
        t0 = time.perf_counter()
        device = sig.device
        gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
        shared_cos = torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
        shared_sin = torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)

        specs: list[
            tuple[
                Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
                tuple[torch.Tensor, ...],
                tuple[nn.Parameter, ...],
                bool,
                int,
            ]
        ] = []
        fwd_links: dict[int, tuple[tuple[int, int, int], ...]] = {}
        bwd_links: dict[int, tuple[tuple[int, int, int], ...]] = {}
        n_layers = len(layers)

        for idx, layer in enumerate(layers):
            fn_full, mods_full = build_full_layer_fn(layer)
            x_rg = sig.x0_requires_grad if idx == 0 else True
            static_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=x_rg)
            params_full = _unique_trainable_params(mods_full)
            specs.append((fn_full, (static_x, shared_cos, shared_sin), params_full, True, idx * 1009 + 17))
            if idx > 0:
                fwd_links[idx] = ((0, idx - 1, 0),)
            if idx < n_layers - 1:
                bwd_links[idx] = ((0, idx + 1, 0),)

        all_slots = _capture_slots_two_phase(
            specs=specs,
            gpu_step_seed=gpu_step_seed,
            autocast_enabled=sig.autocast_enabled,
            autocast_dtype=sig.autocast_dtype,
            device=device,
            fwd_input_links=fwd_links,
            bwd_go_links=bwd_links,
        )

        self._slots_full = all_slots
        self._slots_a = ()
        self._slots_b = ()
        self._shared_cos = shared_cos
        self._shared_sin = shared_sin
        self._gpu_step_seed = gpu_step_seed
        self._captured_sig = sig
        self._param_guards = _all_layer_param_guards(layers)
        self._captured = True
        elapsed = time.perf_counter() - t0
        if is_global_main_process():
            logger.info(
                f"StaticBlockGraphRunner captured {n_layers} full-layer chained CUDA graphs "
                f"({n_layers} fwd+bwd pairs) for shape={sig.x_shape} dtype={sig.x_dtype} in {elapsed:.2f}s"
            )
        return True

    def _try_capture(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_layer_fns: Callable[
            [nn.Module],
            tuple[
                Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                Sequence[nn.Module],
                Callable[..., torch.Tensor],
                Sequence[nn.Module],
            ],
        ],
        *,
        build_full_layer_fn: Callable[[nn.Module], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]]
        | None = None,
    ) -> bool:
        if sig.full_layer and build_full_layer_fn is not None:
            try:
                return self._try_capture_full_layer(layers, sig, build_full_layer_fn)
            except Exception as exc:
                self.invalidate()
                if is_global_main_process():
                    logger.warning(
                        f"StaticBlockGraphRunner full-layer capture failed ({type(exc).__name__}: {exc}); "
                        "falling back to chained piecewise CUDA graphs."
                    )
                sig = CaptureSignature(
                    num_layers=sig.num_layers,
                    batch_size=sig.batch_size,
                    seq_len=sig.seq_len,
                    x_shape=sig.x_shape,
                    x_dtype=sig.x_dtype,
                    x0_requires_grad=sig.x0_requires_grad,
                    cos_shape=sig.cos_shape,
                    cos_dtype=sig.cos_dtype,
                    sin_shape=sig.sin_shape,
                    sin_dtype=sig.sin_dtype,
                    attn_out_shape=sig.attn_out_shape,
                    attn_out_dtype=sig.attn_out_dtype,
                    autocast_enabled=sig.autocast_enabled,
                    autocast_dtype=sig.autocast_dtype,
                    device=sig.device,
                    full_layer=False,
                )

        t0 = time.perf_counter()
        try:
            device = sig.device
            gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
            shared_cos = torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
            shared_sin = torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)

            specs: list[
                tuple[
                    Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
                    tuple[torch.Tensor, ...],
                    tuple[nn.Parameter, ...],
                    bool,
                    int,
                ]
            ] = []
            fwd_links: dict[int, tuple[tuple[int, int, int], ...]] = {}

            for idx, layer in enumerate(layers):
                fn_a, mods_a, fn_b, mods_b = build_layer_fns(layer)
                x_rg = sig.x0_requires_grad if idx == 0 else True
                static_x_a = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=x_rg)
                static_res_b = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=x_rg)
                static_attn_b = torch.zeros(
                    sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype, requires_grad=True
                )
                params_a = _unique_trainable_params(mods_a)
                params_b = _unique_trainable_params(mods_b)

                slot_a_idx = 2 * idx
                slot_b_idx = 2 * idx + 1
                specs.append((fn_a, (static_x_a, shared_cos, shared_sin), params_a, False, idx * 1009 + 17))
                specs.append((fn_b, (static_res_b, static_attn_b), params_b, True, idx * 1009 + 523))
                if idx > 0:
                    prev_b = 2 * idx - 1
                    fwd_links[slot_a_idx] = ((0, prev_b, 0),)
                    fwd_links[slot_b_idx] = ((0, prev_b, 0),)

            all_slots = _capture_slots_two_phase(
                specs=specs,
                gpu_step_seed=gpu_step_seed,
                autocast_enabled=sig.autocast_enabled,
                autocast_dtype=sig.autocast_dtype,
                device=device,
                fwd_input_links=fwd_links,
            )

            self._slots_full = ()
            self._slots_a = tuple(all_slots[2 * i] for i in range(len(layers)))
            self._slots_b = tuple(all_slots[2 * i + 1] for i in range(len(layers)))
            self._shared_cos = shared_cos
            self._shared_sin = shared_sin
            self._gpu_step_seed = gpu_step_seed
            self._captured_sig = CaptureSignature(
                num_layers=sig.num_layers,
                batch_size=sig.batch_size,
                seq_len=sig.seq_len,
                x_shape=sig.x_shape,
                x_dtype=sig.x_dtype,
                x0_requires_grad=sig.x0_requires_grad,
                cos_shape=sig.cos_shape,
                cos_dtype=sig.cos_dtype,
                sin_shape=sig.sin_shape,
                sin_dtype=sig.sin_dtype,
                attn_out_shape=sig.attn_out_shape,
                attn_out_dtype=sig.attn_out_dtype,
                autocast_enabled=sig.autocast_enabled,
                autocast_dtype=sig.autocast_dtype,
                device=sig.device,
                full_layer=False,
            )
            self._param_guards = _all_layer_param_guards(layers)
            self._captured = True
            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                logger.info(
                    f"StaticBlockGraphRunner captured {len(layers)} layers ({2 * len(layers)} chained piecewise "
                    f"fwd+bwd CUDA graphs) for shape={sig.x_shape} dtype={sig.x_dtype} in {elapsed:.2f}s"
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if is_global_main_process():
                logger.warning(
                    f"StaticBlockGraphRunner disabled after capture error ({type(exc).__name__}: {exc}); "
                    "falling back to eager."
                )
            return False

    def _mark_replay_complete(self) -> None:
        self._in_flight_replay = False

    def track_step_output(self, output_tensor: torch.Tensor | None) -> None:
        """Arm multi-forward protection: keep ``_in_flight_replay`` set until backward completes or ``output_tensor``
        is freed, so a second live forward before the first backward (e.g. two-branch DPO) falls back to eager."""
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
            [nn.Module],
            tuple[
                Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                Sequence[nn.Module],
                Callable[..., torch.Tensor],
                Sequence[nn.Module],
            ],
        ],
        full_layer_eligible: bool = False,
        build_full_layer_fn: Callable[[nn.Module], tuple[Callable[..., torch.Tensor], Sequence[nn.Module]]]
        | None = None,
    ):
        """Per-backbone-forward context activating observation, 1-time 2-phase capture, or zero-overhead replay."""
        if not all_tier_0:
            if self._captured:
                self.invalidate(abandon_current=True)
            yield None
            return
        if (
            self._disabled
            or self._failed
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
        regime_key = (len(layers), batch_size, seq_len, device, ac_enabled, ac_dtype)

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
                and _validate_param_guards(self._param_guards)
            ):
                if self._gpu_step_seed is not None:
                    self._gpu_step_seed.add_(1)
                self._replaying_step = True
                self._copied_cos_ref = None
                self._copied_sin_ref = None
                self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
                prev = getattr(_tls, "runner", None)
                _tls.runner = self
                try:
                    yield self
                finally:
                    _tls.runner = prev
                    self._replaying_step = False
                    self._copied_cos_ref = None
                    self._copied_sin_ref = None
                return
            if not _validate_param_guards(self._param_guards):
                self.invalidate(abandon_current=True)
            yield None
            return

        if regime_key in self._abandoned_regimes:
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
            obs_sig = self._observed_sig
            capture_sig = CaptureSignature(
                num_layers=obs_sig.num_layers,
                batch_size=obs_sig.batch_size,
                seq_len=obs_sig.seq_len,
                x_shape=obs_sig.x_shape,
                x_dtype=obs_sig.x_dtype,
                x0_requires_grad=obs_sig.x0_requires_grad,
                cos_shape=obs_sig.cos_shape,
                cos_dtype=obs_sig.cos_dtype,
                sin_shape=obs_sig.sin_shape,
                sin_dtype=obs_sig.sin_dtype,
                attn_out_shape=obs_sig.attn_out_shape,
                attn_out_dtype=obs_sig.attn_out_dtype,
                autocast_enabled=obs_sig.autocast_enabled,
                autocast_dtype=obs_sig.autocast_dtype,
                device=obs_sig.device,
                full_layer=bool(obs_sig.full_layer and want_full_layer),
            )
            if capture_sig in self._abandoned_sigs:
                yield None
                return
            if self._try_capture(layers, capture_sig, build_layer_fns, build_full_layer_fn=build_full_layer_fn):
                if self._gpu_step_seed is not None:
                    self._gpu_step_seed.add_(1)
                self._replaying_step = True
                self._copied_cos_ref = None
                self._copied_sin_ref = None
                self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
                prev = getattr(_tls, "runner", None)
                _tls.runner = self
                try:
                    yield self
                finally:
                    _tls.runner = prev
                    self._replaying_step = False
                    self._copied_cos_ref = None
                    self._copied_sin_ref = None
                return
            yield None
            return

        # First eligible Tier-0 step: observe exact tensor shapes, dtypes, and requires_grad flags.
        self._observed_layers.clear()
        self._observing_step = True
        self._observing_num_layers = len(layers)
        self._observing_batch_size = batch_size
        self._observing_seq_len = seq_len
        self._observing_ac_enabled = ac_enabled
        self._observing_ac_dtype = ac_dtype
        self._observing_full_layer = want_full_layer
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

    def can_replay_full_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> bool:
        if not self.is_full_layer_replaying or self._captured_sig is None:
            return False
        sig = self._captured_sig
        expected_rg = sig.x0_requires_grad if layer_idx == 0 else True
        return (
            0 <= layer_idx < len(self._slots_full)
            and tuple(hidden_states.shape) == sig.x_shape
            and hidden_states.dtype == sig.x_dtype
            and bool(hidden_states.requires_grad) == expected_rg
            and tuple(cos.shape) == sig.cos_shape
            and cos.dtype == sig.cos_dtype
            and tuple(sin.shape) == sig.sin_shape
            and sin.dtype == sig.sin_dtype
        )

    def replay_full_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slots_full[layer_idx]
        cos_arg, sin_arg = self._copy_shared_rope(cos, sin)
        return _StaticGraphSlotFn.apply(slot, hidden_states, cos_arg, sin_arg, *slot.trainable_params)

    def can_replay_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None or self._captured_sig.full_layer:
            return False
        sig = self._captured_sig
        expected_rg = sig.x0_requires_grad if layer_idx == 0 else True
        return (
            0 <= layer_idx < len(self._slots_a)
            and tuple(hidden_states.shape) == sig.x_shape
            and hidden_states.dtype == sig.x_dtype
            and bool(hidden_states.requires_grad) == expected_rg
            and tuple(cos.shape) == sig.cos_shape
            and cos.dtype == sig.cos_dtype
            and tuple(sin.shape) == sig.sin_shape
            and sin.dtype == sig.sin_dtype
        )

    def replay_subgraph_a(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        slot = self._slots_a[layer_idx]
        cos_arg, sin_arg = self._copy_shared_rope(cos, sin)
        return _StaticGraphSlotFn.apply(slot, hidden_states, cos_arg, sin_arg, *slot.trainable_params)

    def replay_subgraph_b(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slots_b[layer_idx]
        return _StaticGraphSlotFn.apply(slot, residual, attn_out, *slot.trainable_params)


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


@dataclass(frozen=True)
class MonolithicCaptureSignature:
    """Immutable regime signature for monolithic Fwd+CE / Bwd CUDA Graph capture."""

    num_layers: int
    batch_size: int
    seq_len: int
    input_ids_dtype: torch.dtype
    ignore_index: int
    return_token_accuracy: bool
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device


class _MonolithicGraphState:
    """Captured monolithic ``Fwd+CE`` + ``Bwd`` CUDA Graph pair and static IO/gradient surfaces."""

    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_input_ids",
        "static_pos_ids",
        "static_targets",
        "static_denom",
        "static_loss",
        "static_token_accuracy",
        "static_grad_loss",
        "gpu_step_seed",
        "param_grad_pairs",
        "return_token_accuracy",
    )

    def __init__(
        self,
        *,
        fwd_graph,
        bwd_graph,
        static_input_ids: torch.Tensor,
        static_pos_ids: torch.Tensor,
        static_targets: torch.Tensor,
        static_denom: torch.Tensor,
        static_loss: torch.Tensor,
        static_token_accuracy: torch.Tensor,
        static_grad_loss: torch.Tensor,
        gpu_step_seed: torch.Tensor,
        param_grad_pairs: tuple[tuple[nn.Parameter, torch.Tensor], ...],
        return_token_accuracy: bool,
    ) -> None:
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_input_ids = static_input_ids
        self.static_pos_ids = static_pos_ids
        self.static_targets = static_targets
        self.static_denom = static_denom
        self.static_loss = static_loss
        self.static_token_accuracy = static_token_accuracy
        self.static_grad_loss = static_grad_loss
        self.gpu_step_seed = gpu_step_seed
        self.param_grad_pairs = param_grad_pairs
        self.return_token_accuracy = return_token_accuracy


class _MonolithicFwdCEFn(torch.autograd.Function):
    """Single-node autograd bridge executing monolithic ``Fwd+CE`` (Graph #1) and ``Bwd`` (Graph #2), writing
    gradients directly into fixed ``param.grad`` buffers so ``AccumulateGrad`` overhead drops to O(1)."""

    @staticmethod
    def forward(
        ctx,
        runner: MonolithicFullIterGraphRunner,
        state: _MonolithicGraphState,
        replay_token: int,
        _anchor: torch.Tensor,
    ):
        ctx.runner = runner
        ctx.state = state
        ctx.replay_token = replay_token
        weakref.finalize(ctx, runner._mark_replay_complete, replay_token)
        state.fwd_graph.replay()
        loss_out = state.static_loss.clone()
        acc_out = state.static_token_accuracy.clone()
        ctx.mark_non_differentiable(acc_out)
        return loss_out, acc_out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss: torch.Tensor | None, _grad_acc):
        runner: MonolithicFullIterGraphRunner = ctx.runner
        state: _MonolithicGraphState = ctx.state
        replay_token: int = ctx.replay_token
        try:
            if grad_loss is None:
                state.static_grad_loss.fill_(1.0)
            else:
                g_src = grad_loss.detach()
                if g_src.dtype != state.static_grad_loss.dtype:
                    g_src = g_src.to(dtype=state.static_grad_loss.dtype)
                if state.static_grad_loss.data_ptr() != g_src.data_ptr():
                    state.static_grad_loss.copy_(g_src.reshape(()), non_blocking=True)

            pairs = state.param_grad_pairs
            has_existing = any(p.grad is not None for p, _ in pairs)
            if not has_existing:
                state.bwd_graph.replay()
                for param, g_buf in pairs:
                    param.grad = g_buf
            else:
                # Safe gradient-accumulation / set_to_none=False path: preserve any existing grad before replay
                # overwrites ``g_buf``, then accumulate in-place.
                saved_prev: list[torch.Tensor | None] = []
                for param, g_buf in pairs:
                    existing = param.grad
                    if existing is None:
                        saved_prev.append(None)
                    elif existing.data_ptr() == g_buf.data_ptr():
                        saved_prev.append(existing.clone())
                    else:
                        saved_prev.append(existing)
                state.bwd_graph.replay()
                for (param, g_buf), prev in zip(pairs, saved_prev, strict=True):
                    if prev is None:
                        param.grad = g_buf
                    else:
                        prev.add_(g_buf)
                        param.grad = prev
        finally:
            runner._mark_replay_complete(replay_token)
        return None, None, None, None


def _params_have_grad_hooks(params: Sequence[nn.Parameter]) -> bool:
    return any(getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None) for p in params)


class MonolithicFullIterGraphRunner:
    """Captures an entire single-GPU causal-LM training iteration (``embed -> L full layers -> final_norm ->
    static compacted CE``) into Graph #1 (``Fwd+CE``) and Graph #2 (``Bwd`` writing directly into fixed
    ``param.grad`` buffers), leaving only Graph #3 (``AdamWBF16``) to complete the step."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not monolithic_cuda_graph_enabled()
        self._failed: bool = False
        self._state: _MonolithicGraphState | None = None
        self._captured_sig: MonolithicCaptureSignature | None = None
        self._abandoned_sigs: set[MonolithicCaptureSignature] = set()
        self._param_guards: tuple[tuple[nn.Parameter, int, bool], ...] = ()
        self._anchor: torch.Tensor | None = None
        self._in_flight_replay: bool = False
        self._replay_gen: int = 0
        self._in_flight_token: int = 0
        self._seen_uncalibrated_steps: int = 0

    @property
    def is_captured(self) -> bool:
        return self._state is not None

    def _mark_replay_complete(self, token: int | None = None) -> None:
        if token is None or token == self._in_flight_token:
            self._in_flight_token = 0
            self._in_flight_replay = False

    def invalidate(self, *, abandon_current: bool = False) -> None:
        if abandon_current and self._captured_sig is not None:
            self._abandoned_sigs.add(self._captured_sig)
        self._state = None
        self._captured_sig = None
        self._param_guards = ()
        self._anchor = None
        self._in_flight_token = 0
        self._in_flight_replay = False

    def _has_sufficient_vram(self, device: torch.device) -> bool:
        if self._allow_cpu_for_test or device.type != "cuda":
            return True
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            return int(free_bytes) >= _MONOLITHIC_MIN_FREE_VRAM_BYTES
        except Exception:
            return False

    def _try_capture(
        self,
        *,
        sig: MonolithicCaptureSignature,
        layers: Sequence[nn.Module],
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        final_norm: nn.Module,
        lm_head: nn.Module,
        run_full_layer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        run_static_ce_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> bool:
        if not self._has_sufficient_vram(sig.device):
            self._disabled = True
            if is_global_main_process():
                logger.info("MonolithicFullIterGraphRunner skipped: insufficient free VRAM headroom (<16 GiB)")
            return False

        all_modules = [*layers, embed_tokens, final_norm, lm_head]
        if not self._allow_cpu_for_test and not _is_single_gpu_plain_model(
            all_modules, allow_input_grad_hook_modules=(embed_tokens,)
        ):
            self._disabled = True
            if is_global_main_process():
                logger.info(
                    "MonolithicFullIterGraphRunner skipped: model has distributed wrappers or non-trivial hooks"
                )
            return False

        trainable_params = _unique_trainable_params([*layers, final_norm])
        if not trainable_params or _params_have_grad_hooks(trainable_params):
            self._disabled = True
            if is_global_main_process():
                logger.info(
                    "MonolithicFullIterGraphRunner skipped: "
                    f"{'no trainable params' if not trainable_params else 'trainable params have grad hooks'}"
                )
            return False

        t0 = time.perf_counter()
        device = sig.device
        bsz, seq_len = sig.batch_size, sig.seq_len
        try:
            mempool = torch.cuda.graph_pool_handle()
            fwd_graph = torch.cuda.CUDAGraph()
            bwd_graph = torch.cuda.CUDAGraph()

            static_input_ids = torch.zeros((bsz, seq_len), device=device, dtype=sig.input_ids_dtype)
            if causal_batch_metadata_enabled():
                static_pos_ids, static_targets, static_denom, gpu_step_seed = build_causal_device_header(
                    bsz, seq_len, sig.ignore_index, device
                )
            else:
                static_pos_ids = (
                    torch.arange(seq_len, device=device, dtype=torch.long).expand(bsz, seq_len).contiguous()
                )
                static_targets = torch.zeros((bsz * seq_len,), device=device, dtype=torch.long)
                static_targets.view(bsz, seq_len)[:, -1].fill_(sig.ignore_index)
                static_denom = torch.tensor(-1.0, device=device, dtype=torch.float32)
                gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)
            static_grad_loss = torch.ones((), device=device, dtype=torch.float32)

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

            def _run_fwd_ce():
                h = embed_tokens(static_input_ids)
                cos, sin = rotary_emb(h, static_pos_ids)
                for idx, layer in enumerate(layers):
                    with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                        h = run_full_layer_fn(layer, h, cos, sin)
                h_norm = final_norm(h)
                loss, tok_acc, d_hidden_2d = run_static_ce_fn(
                    h_norm.detach().reshape(-1, h_norm.shape[-1]),
                    lm_head.weight,
                    static_targets,
                    static_denom=static_denom,
                    ignore_index=sig.ignore_index,
                    label_smoothing=0.0,
                    return_token_accuracy=sig.return_token_accuracy,
                )
                return h_norm, loss, tok_acc, d_hidden_2d.view_as(h_norm)

            torch.cuda.synchronize(device)
            capture_stream = torch.cuda.Stream(device=device)

            # Warmup on capture_stream so per-stream cuBLAS / Triton / FA handles initialize prior to capture.
            with torch.cuda.stream(capture_stream), ac_ctx:
                for _ in range(_DEFAULT_WARMUP_ITERS):
                    h_w, l_w, a_w, dh_w = _run_fwd_ce()
                    g_h = (dh_w.float() * static_grad_loss).to(dh_w.dtype)
                    g_p = torch.autograd.grad(
                        outputs=(h_w,),
                        inputs=trainable_params,
                        grad_outputs=(g_h,),
                        only_inputs=True,
                        allow_unused=True,
                    )
                    del h_w, l_w, a_w, dh_w, g_h, g_p

            torch.cuda.synchronize(device)

            with ac_ctx:
                with torch.cuda.graph(fwd_graph, stream=capture_stream, pool=mempool):
                    h_live, static_loss, static_tok_acc, static_dh = _run_fwd_ce()

                with torch.cuda.graph(bwd_graph, stream=capture_stream, pool=mempool):
                    grad_h = (static_dh.float() * static_grad_loss).to(static_dh.dtype)
                    raw_grads = torch.autograd.grad(
                        outputs=(h_live,),
                        inputs=trainable_params,
                        grad_outputs=(grad_h,),
                        only_inputs=True,
                        allow_unused=True,
                    )
                del h_live

            torch.cuda.synchronize(device)

            pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
            for p, g in zip(trainable_params, raw_grads, strict=True):
                if g is not None:
                    pairs.append((p, g.detach()))
            if not pairs:
                self._failed = True
                return False

            self._state = _MonolithicGraphState(
                fwd_graph=fwd_graph,
                bwd_graph=bwd_graph,
                static_input_ids=static_input_ids,
                static_pos_ids=static_pos_ids,
                static_targets=static_targets,
                static_denom=static_denom,
                static_loss=static_loss.detach(),
                static_token_accuracy=static_tok_acc.detach(),
                static_grad_loss=static_grad_loss,
                gpu_step_seed=gpu_step_seed,
                param_grad_pairs=tuple(pairs),
                return_token_accuracy=sig.return_token_accuracy,
            )
            self._captured_sig = sig
            self._param_guards = _all_layer_param_guards(all_modules)
            self._anchor = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                logger.info(
                    f"MonolithicFullIterGraphRunner captured 2 monolithic CUDA graphs (Fwd+CE, Bwd -> "
                    f"{len(pairs)} static grads) for ({bsz}, {seq_len}) across {len(layers)} layers in {elapsed:.2f}s"
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if is_global_main_process():
                logger.warning(
                    f"MonolithicFullIterGraphRunner disabled after capture error ({type(exc).__name__}: {exc}); "
                    "falling back to chained layer graphs."
                )
            return False

    def _replay_state(
        self,
        state: _MonolithicGraphState,
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        return_token_accuracy: bool,
        precomputed_shifted: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        if state.static_input_ids.data_ptr() != input_ids.data_ptr():
            state.static_input_ids.copy_(input_ids, non_blocking=True)

        targets_2d = state.static_targets.view(bsz, seq_len)
        if precomputed_shifted is not None:
            targets_2d.copy_(precomputed_shifted, non_blocking=True)
        elif shift_labels is None:
            assert labels is not None
            if seq_len > 1:
                targets_2d[:, :-1].copy_(labels[:, 1:], non_blocking=True)
            targets_2d[:, -1].fill_(ignore_index)
        else:
            targets_2d.copy_(shift_labels.view(bsz, seq_len), non_blocking=True)

        if num_items_in_batch is None:
            state.static_denom.fill_(-1.0)
        elif isinstance(num_items_in_batch, torch.Tensor):
            state.static_denom.copy_(num_items_in_batch.detach().reshape(()), non_blocking=True)
        else:
            state.static_denom.fill_(float(num_items_in_batch))

        state.gpu_step_seed.add_(1)
        self._replay_gen += 1
        token = self._replay_gen
        self._in_flight_token = token
        self._in_flight_replay = True
        assert self._anchor is not None
        loss, tok_acc = _MonolithicFwdCEFn.apply(self, state, token, self._anchor)
        return loss, (tok_acc if return_token_accuracy else None)

    def try_run_step(
        self,
        *,
        layers: Sequence[nn.Module],
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        final_norm: nn.Module,
        lm_head: nn.Module,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        return_token_accuracy: bool,
        all_tier_0: bool,
        tape_sac_calibrated: bool,
        run_full_layer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        run_static_ce_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        precomputed_shifted: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Attempt monolithic 2-graph (``Fwd+CE``, ``Bwd``) execution; return ``None`` to fall back seamlessly."""
        if not all_tier_0:
            if self._state is not None:
                self.invalidate(abandon_current=True)
            return None
        if self._disabled or self._failed or not layers:
            return None
        if not self._allow_cpu_for_test and (input_ids.device.type != "cuda" or not torch.cuda.is_available()):
            return None
        if input_ids.ndim != 2:
            return None
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if bsz <= 0 or seq_len <= 0 or (bsz * seq_len) > monolithic_cuda_graph_max_tokens():
            return None

        device = input_ids.device
        if precomputed_shifted is not None and (
            not isinstance(precomputed_shifted, torch.Tensor)
            or precomputed_shifted.shape != input_ids.shape
            or precomputed_shifted.device != device
            or precomputed_shifted.dtype != torch.long
            or not precomputed_shifted.is_contiguous()
        ):
            return None
        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        sig = MonolithicCaptureSignature(
            num_layers=len(layers),
            batch_size=bsz,
            seq_len=seq_len,
            input_ids_dtype=input_ids.dtype,
            ignore_index=int(ignore_index),
            return_token_accuracy=bool(return_token_accuracy),
            autocast_enabled=ac_enabled,
            autocast_dtype=ac_dtype,
            device=device,
        )

        if self._state is not None:
            if self._in_flight_replay:
                return None
            if self._captured_sig == sig and _validate_param_guards(self._param_guards):
                return self._replay_state(
                    self._state,
                    input_ids=input_ids,
                    labels=labels,
                    shift_labels=shift_labels,
                    ignore_index=ignore_index,
                    num_items_in_batch=num_items_in_batch,
                    return_token_accuracy=return_token_accuracy,
                    precomputed_shifted=precomputed_shifted,
                )
            if not _validate_param_guards(self._param_guards):
                self.invalidate(abandon_current=True)
            return None

        if sig in self._abandoned_sigs:
            return None

        # Always let at least 1 real eager step run (for packed base weight caching & lazy handles) before capture.
        if not tape_sac_calibrated:
            self._seen_uncalibrated_steps += 1
            if self._seen_uncalibrated_steps < 2:
                return None

        if not self._try_capture(
            sig=sig,
            layers=layers,
            embed_tokens=embed_tokens,
            rotary_emb=rotary_emb,
            final_norm=final_norm,
            lm_head=lm_head,
            run_full_layer_fn=run_full_layer_fn,
            run_static_ce_fn=run_static_ce_fn,
        ):
            return None
        assert self._state is not None
        return self._replay_state(
            self._state,
            input_ids=input_ids,
            labels=labels,
            shift_labels=shift_labels,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
            precomputed_shifted=precomputed_shifted,
        )


def get_or_create_monolithic_graph_runner(model: nn.Module) -> MonolithicFullIterGraphRunner:
    """Attach and return a persistent :class:`MonolithicFullIterGraphRunner` on a CausalLM ``model``."""
    runner = getattr(model, "_halo_monolithic_graph_runner", None)
    if not isinstance(runner, MonolithicFullIterGraphRunner):
        runner = MonolithicFullIterGraphRunner()
        model._halo_monolithic_graph_runner = runner
    return runner


@dataclass(frozen=True)
class BackboneCaptureSignature:
    num_layers: int
    batch_size: int
    seq_len: int
    input_ids_dtype: torch.dtype
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device
    tied_embed_weight: bool


class _BackboneGraphState:
    """Captured 2-graph backbone (``embed -> L full layers -> final_norm`` Fwd + Bwd) state."""

    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_input_ids",
        "static_pos_ids",
        "static_h_norm",
        "static_grad_h",
        "gpu_step_seed",
        "param_grad_pairs",
        "tied_embed_grad_buf",
    )

    def __init__(
        self,
        *,
        fwd_graph,
        bwd_graph,
        static_input_ids: torch.Tensor,
        static_pos_ids: torch.Tensor,
        static_h_norm: torch.Tensor,
        static_grad_h: torch.Tensor,
        gpu_step_seed: torch.Tensor,
        param_grad_pairs: tuple[tuple[nn.Parameter, torch.Tensor], ...],
        tied_embed_grad_buf: torch.Tensor | None,
    ) -> None:
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_input_ids = static_input_ids
        self.static_pos_ids = static_pos_ids
        self.static_h_norm = static_h_norm
        self.static_grad_h = static_grad_h
        self.gpu_step_seed = gpu_step_seed
        self.param_grad_pairs = param_grad_pairs
        self.tied_embed_grad_buf = tied_embed_grad_buf


class _BackboneGraphFn(torch.autograd.Function):
    """Single-node autograd bridge executing Graph #1 (backbone Fwd) and Graph #2 (backbone Bwd), leaving
    compacted cross-entropy eager outside the graph."""

    @staticmethod
    def forward(
        ctx,
        runner: BackboneGraphRunner,
        state: _BackboneGraphState,
        replay_token: int,
        _anchor_or_tied_embed: torch.Tensor,
    ) -> torch.Tensor:
        ctx.runner = runner
        ctx.state = state
        ctx.replay_token = replay_token
        weakref.finalize(ctx, runner._mark_replay_complete, replay_token)
        state.fwd_graph.replay()
        return state.static_h_norm.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_h: torch.Tensor | None):
        runner: BackboneGraphRunner = ctx.runner
        state: _BackboneGraphState = ctx.state
        replay_token: int = ctx.replay_token
        try:
            if grad_h is None:
                state.static_grad_h.zero_()
            else:
                g_src = grad_h.detach()
                if g_src.dtype != state.static_grad_h.dtype:
                    g_src = g_src.to(dtype=state.static_grad_h.dtype)
                if not g_src.is_contiguous():
                    g_src = g_src.contiguous()
                if state.static_grad_h.data_ptr() != g_src.data_ptr():
                    state.static_grad_h.copy_(g_src, non_blocking=True)

            pairs = state.param_grad_pairs
            has_existing = any(p.grad is not None for p, _ in pairs)
            if not has_existing:
                state.bwd_graph.replay()
                for param, g_buf in pairs:
                    param.grad = g_buf
            else:
                # Safe gradient-accumulation / set_to_none=False path: preserve any existing grad before replay
                # overwrites ``g_buf``, then accumulate in-place.
                saved_prev: list[torch.Tensor | None] = []
                for param, g_buf in pairs:
                    existing = param.grad
                    if existing is None:
                        saved_prev.append(None)
                    elif existing.data_ptr() == g_buf.data_ptr():
                        saved_prev.append(existing.clone())
                    else:
                        saved_prev.append(existing)
                state.bwd_graph.replay()
                for (param, g_buf), prev in zip(pairs, saved_prev, strict=True):
                    if prev is None:
                        param.grad = g_buf
                    else:
                        prev.add_(g_buf)
                        param.grad = prev

            tied_grad = state.tied_embed_grad_buf.clone() if state.tied_embed_grad_buf is not None else None
        finally:
            runner._mark_replay_complete(replay_token)
        return None, None, None, tied_grad


class BackboneGraphRunner:
    """Captures the single-GPU causal-LM backbone (``embed -> L full layers -> final_norm``) into 2 CUDA Graphs
    (Fwd and Bwd), leaving compacted cross-entropy eager outside the graph so full-SFT (trainable ``embed_tokens`` /
    ``lm_head``), ``B*S > 4096``, ``label_smoothing > 0``, and ``use_token_scaling=True`` all collapse ``2L`` layer
    graphs into 2 graphs."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not backbone_cuda_graph_enabled()
        self._failed: bool = False
        self._state: _BackboneGraphState | None = None
        self._captured_sig: BackboneCaptureSignature | None = None
        self._abandoned_sigs: set[BackboneCaptureSignature] = set()
        self._param_guards: tuple[tuple[nn.Parameter, int, bool], ...] = ()
        self._anchor: torch.Tensor | None = None
        self._in_flight_replay: bool = False
        self._replay_gen: int = 0
        self._in_flight_token: int = 0
        self._seen_uncalibrated_steps: int = 0

    @property
    def is_captured(self) -> bool:
        return self._state is not None

    def _mark_replay_complete(self, token: int | None = None) -> None:
        if token is None or token == self._in_flight_token:
            self._in_flight_token = 0
            self._in_flight_replay = False

    def invalidate(self, *, abandon_current: bool = False) -> None:
        if abandon_current and self._captured_sig is not None:
            self._abandoned_sigs.add(self._captured_sig)
        self._state = None
        self._captured_sig = None
        self._param_guards = ()
        self._anchor = None
        self._in_flight_token = 0
        self._in_flight_replay = False

    def _has_sufficient_vram(self, device: torch.device) -> bool:
        if self._allow_cpu_for_test or device.type != "cuda":
            return True
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            return int(free_bytes) >= _MONOLITHIC_MIN_FREE_VRAM_BYTES
        except Exception:
            return False

    def _try_capture(
        self,
        *,
        sig: BackboneCaptureSignature,
        layers: Sequence[nn.Module],
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        final_norm: nn.Module,
        tied_embed_weight: nn.Parameter | None,
        run_full_layer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> bool:
        if not self._has_sufficient_vram(sig.device):
            self._disabled = True
            if is_global_main_process():
                logger.info("BackboneGraphRunner skipped: insufficient free VRAM headroom (<16 GiB)")
            return False

        all_modules = [*layers, embed_tokens, final_norm]
        if not self._allow_cpu_for_test and not _is_single_gpu_plain_model(
            all_modules, allow_input_grad_hook_modules=(embed_tokens,)
        ):
            self._disabled = True
            if is_global_main_process():
                logger.info("BackboneGraphRunner skipped: model has distributed wrappers or non-trivial hooks")
            return False

        trainable_params = _unique_trainable_params([embed_tokens, *layers, final_norm])
        if not trainable_params or _params_have_grad_hooks(trainable_params):
            self._disabled = True
            if is_global_main_process():
                logger.info(
                    "BackboneGraphRunner skipped: "
                    f"{'no trainable params' if not trainable_params else 'trainable params have grad hooks'}"
                )
            return False

        t0 = time.perf_counter()
        device = sig.device
        bsz, seq_len = sig.batch_size, sig.seq_len
        try:
            mempool = torch.cuda.graph_pool_handle()
            fwd_graph = torch.cuda.CUDAGraph()
            bwd_graph = torch.cuda.CUDAGraph()

            static_input_ids = torch.zeros((bsz, seq_len), device=device, dtype=sig.input_ids_dtype)
            static_pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).expand(bsz, seq_len).contiguous()
            gpu_step_seed = torch.ones((), device=device, dtype=torch.int64)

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

            def _run_fwd():
                h = embed_tokens(static_input_ids)
                cos, sin = rotary_emb(h, static_pos_ids)
                for idx, layer in enumerate(layers):
                    with lora_graph_seed_context(gpu_step_seed, base_salt=idx * 1009 + 17):
                        h = run_full_layer_fn(layer, h, cos, sin)
                return final_norm(h)

            torch.cuda.synchronize(device)
            capture_stream = torch.cuda.Stream(device=device)

            static_grad_h: torch.Tensor | None = None
            with torch.cuda.stream(capture_stream), ac_ctx:
                for _ in range(_DEFAULT_WARMUP_ITERS):
                    h_w = _run_fwd()
                    if not h_w.requires_grad:
                        self._disabled = True
                        return False
                    if static_grad_h is None:
                        static_grad_h = torch.zeros_like(h_w)
                    g_p = torch.autograd.grad(
                        outputs=(h_w,),
                        inputs=trainable_params,
                        grad_outputs=(static_grad_h,),
                        only_inputs=True,
                        allow_unused=True,
                    )
                    del h_w, g_p

            assert static_grad_h is not None
            torch.cuda.synchronize(device)

            with ac_ctx:
                with torch.cuda.graph(fwd_graph, stream=capture_stream, pool=mempool):
                    h_live = _run_fwd()

                with torch.cuda.graph(bwd_graph, stream=capture_stream, pool=mempool):
                    raw_grads = torch.autograd.grad(
                        outputs=(h_live,),
                        inputs=trainable_params,
                        grad_outputs=(static_grad_h,),
                        only_inputs=True,
                        allow_unused=True,
                    )
                static_h_norm = h_live.detach()
                del h_live

            torch.cuda.synchronize(device)

            pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
            tied_embed_grad_buf: torch.Tensor | None = None
            for p, g in zip(trainable_params, raw_grads, strict=True):
                if g is None:
                    continue
                if tied_embed_weight is not None and p is tied_embed_weight:
                    tied_embed_grad_buf = g.detach()
                else:
                    pairs.append((p, g.detach()))

            if tied_embed_weight is not None and tied_embed_grad_buf is None:
                self._failed = True
                return False
            if not pairs and tied_embed_grad_buf is None:
                self._failed = True
                return False

            self._state = _BackboneGraphState(
                fwd_graph=fwd_graph,
                bwd_graph=bwd_graph,
                static_input_ids=static_input_ids,
                static_pos_ids=static_pos_ids,
                static_h_norm=static_h_norm,
                static_grad_h=static_grad_h,
                gpu_step_seed=gpu_step_seed,
                param_grad_pairs=tuple(pairs),
                tied_embed_grad_buf=tied_embed_grad_buf,
            )
            self._captured_sig = sig
            self._param_guards = _all_layer_param_guards(all_modules)
            self._anchor = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                n_grads = len(pairs) + (1 if tied_embed_grad_buf is not None else 0)
                logger.info(
                    f"BackboneGraphRunner captured 2 backbone CUDA graphs (Fwd, Bwd -> "
                    f"{n_grads} static grads, tied_embed={tied_embed_grad_buf is not None}) "
                    f"for ({bsz}, {seq_len}) across {len(layers)} layers in {elapsed:.2f}s"
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if is_global_main_process():
                logger.warning(
                    f"BackboneGraphRunner disabled after capture error ({type(exc).__name__}: {exc}); "
                    "falling back to chained layer graphs."
                )
            return False

    def _replay_state(
        self,
        state: _BackboneGraphState,
        *,
        input_ids: torch.Tensor,
        tied_embed_weight: nn.Parameter | None,
    ) -> torch.Tensor:
        if state.static_input_ids.data_ptr() != input_ids.data_ptr():
            state.static_input_ids.copy_(input_ids, non_blocking=True)
        state.gpu_step_seed.add_(1)
        self._replay_gen += 1
        token = self._replay_gen
        self._in_flight_token = token
        self._in_flight_replay = True
        anchor_or_embed = tied_embed_weight if tied_embed_weight is not None else self._anchor
        assert anchor_or_embed is not None
        return _BackboneGraphFn.apply(self, state, token, anchor_or_embed)

    def try_run_backbone(
        self,
        *,
        layers: Sequence[nn.Module],
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        final_norm: nn.Module,
        input_ids: torch.Tensor,
        tied_embed_weight: nn.Parameter | None,
        all_tier_0: bool,
        tape_sac_calibrated: bool,
        run_full_layer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor | None:
        """Attempt 2-graph backbone execution (``embed -> L layers -> final_norm``); return ``None`` to fall back."""
        if not all_tier_0:
            if self._state is not None:
                self.invalidate(abandon_current=True)
            return None
        if self._disabled or self._failed or not layers:
            return None
        if not self._allow_cpu_for_test and (input_ids.device.type != "cuda" or not torch.cuda.is_available()):
            return None
        if input_ids.ndim != 2:
            return None
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if bsz <= 0 or seq_len <= 0:
            return None

        device = input_ids.device
        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        sig = BackboneCaptureSignature(
            num_layers=len(layers),
            batch_size=bsz,
            seq_len=seq_len,
            input_ids_dtype=input_ids.dtype,
            autocast_enabled=ac_enabled,
            autocast_dtype=ac_dtype,
            device=device,
            tied_embed_weight=tied_embed_weight is not None,
        )

        if self._state is not None:
            if self._in_flight_replay:
                return None
            if self._captured_sig == sig and _validate_param_guards(self._param_guards):
                return self._replay_state(self._state, input_ids=input_ids, tied_embed_weight=tied_embed_weight)
            if not _validate_param_guards(self._param_guards):
                self.invalidate(abandon_current=True)
            return None

        if sig in self._abandoned_sigs:
            return None

        # Always let at least 1 real eager step run (for packed weight caching, lazy handles & step-1 parity).
        if not tape_sac_calibrated:
            self._seen_uncalibrated_steps += 1
            if self._seen_uncalibrated_steps < 2:
                return None

        if not self._try_capture(
            sig=sig,
            layers=layers,
            embed_tokens=embed_tokens,
            rotary_emb=rotary_emb,
            final_norm=final_norm,
            tied_embed_weight=tied_embed_weight,
            run_full_layer_fn=run_full_layer_fn,
        ):
            return None
        assert self._state is not None
        return self._replay_state(self._state, input_ids=input_ids, tied_embed_weight=tied_embed_weight)


def get_or_create_backbone_graph_runner(model: nn.Module) -> BackboneGraphRunner:
    """Attach and return a persistent :class:`BackboneGraphRunner` on a CausalLM ``model``."""
    runner = getattr(model, "_halo_backbone_graph_runner", None)
    if not isinstance(runner, BackboneGraphRunner):
        runner = BackboneGraphRunner()
        model._halo_backbone_graph_runner = runner
    return runner
