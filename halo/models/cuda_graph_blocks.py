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
    """Strictly restrict static CUDA Graphs to single-GPU non-FSDP2/non-EP/non-DTensor/hook-free models."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    for layer in layers:
        if getattr(layer, "_is_fsdp_managed_module", False) or getattr(layer, "_fsdp_state", None) is not None:
            return False
        for sub in layer.modules():
            if _has_any_hooks(sub):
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
