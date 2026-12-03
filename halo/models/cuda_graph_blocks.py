"""OOM-proof static-shape Tier-0 CUDA Graph runner for dense decoder-layer subgraphs outside variable-length
FlashAttention and dynamic-routing MoE/DeepEP collectives.

Restricted strictly to single-GPU plain non-FSDP2 models (zero ``FSDPModule`` wrappers, zero module hooks, world
size 1) so FSDP2/DeepEP runs never spawn an extra capture stream, never trigger ``AccumulateGrad`` stream-mismatch
capture aborts, and never allocate private CUDA Graph pools while ``expandable_segments:True`` is off for DeepEP.
Observes exact shapes/dtypes on step 2 (after step-1 JIT warmup and lazy optimizer state allocation), validates VRAM
headroom, captures all layers' Subgraph A (pre-attention RMSNorm + QKV + RoPE) and Subgraph B (o_proj + residual +
post-attention RMSNorm) in a single lifetime-isomorphic 2-phase pass over one shared ``graph_pool_handle``, and
enforces per-layer parameter identity/pointer guards on every replay with seamless eager fallback."""

from __future__ import annotations

import contextlib
import gc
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
from torch.distributed.fsdp import FSDPModule

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_WARMUP_ITERS = 2
_MIN_FREE_VRAM_BYTES = 12 * 2**30
_VRAM_SAFETY_MULTIPLIER = 3
_tls = threading.local()


def static_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Tier-0 static-shape decoder-layer CUDA Graphs (enabled by default)."""
    for env_name in ("HALO_GPTOSS_CUDA_GRAPHS", "HALO_STATIC_CUDA_GRAPHS"):
        raw = os.environ.get(env_name, "1").strip().lower()
        if raw in {"0", "false", "off", "no"}:
            return False
    return True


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


def _unique_params(modules: Sequence[nn.Module], *, trainable_only: bool = False) -> tuple[nn.Parameter, ...]:
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for mod in modules:
        for p in mod.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return tuple(params)


def _is_fsdp_wrapped(module: nn.Module) -> bool:
    return isinstance(module, FSDPModule) or hasattr(module, "_get_fsdp_state")


def _is_single_gpu_plain_model(layers: Sequence[nn.Module], *, allow_cpu: bool = False) -> bool:
    """True only for single-GPU plain models (world_size <= 1, zero FSDP2 wrappers, zero module hooks, and zero
    DTensor parameters/buffers). FSDP2/EP models stay strictly eager so no extra capture stream or private CUDA
    Graph pool can ever be allocated alongside DeepEP."""
    if not layers:
        return False
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    for layer in layers:
        for sub in layer.modules():
            if _is_fsdp_wrapped(sub) or _has_any_hooks(sub):
                return False
        for p in layer.parameters():
            if _is_dtensor(p):
                return False
            if not allow_cpu and not p.is_cuda:
                return False
        for buf in layer.buffers():
            if _is_dtensor(buf):
                return False
    return True


def _leaf_modules_graph_eligible(modules: Sequence[nn.Module], *, allow_cpu: bool = False) -> bool:
    """True when every leaf module in a captured subgraph has zero hooks and holds only plain CUDA (or CPU in
    test mode) non-DTensor parameters and non-grad buffers."""
    for mod in modules:
        for sub in mod.modules():
            if _is_fsdp_wrapped(sub) or _has_any_hooks(sub):
                return False
        for p in mod.parameters():
            if _is_dtensor(p):
                return False
            if not allow_cpu and not p.is_cuda:
                return False
        for buf in mod.buffers():
            if _is_dtensor(buf) or buf.requires_grad:
                return False
    return True


def _layer_param_guards(modules: Sequence[nn.Module]) -> tuple[tuple[nn.Parameter, int, bool], ...]:
    return tuple((p, p.data_ptr(), bool(p.requires_grad)) for p in _unique_params(modules))


def _validate_layer_param_guards(
    modules: Sequence[nn.Module],
    guards: tuple[tuple[nn.Parameter, int, bool], ...],
) -> bool:
    live = _unique_params(modules)
    if len(live) != len(guards):
        return False
    for p, (expected_p, expected_ptr, expected_rg) in zip(live, guards, strict=True):
        if p is not expected_p or p.data_ptr() != expected_ptr or bool(p.requires_grad) != expected_rg:
            return False
    return True


def _world_consensus_all_true(local_ok: bool, device: torch.device) -> bool:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return local_ok
    flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return int(flag.item()) == 1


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


class _StaticGraphSlot:
    """Captured forward+backward CUDA graph pair and static IO surfaces for one subgraph."""

    __slots__ = (
        "bwd_graph",
        "fwd_graph",
        "param_grad_pairs",
        "single_output",
        "static_grad_inputs",
        "static_grad_outputs",
        "static_outputs",
        "static_user_inputs",
        "trainable_params",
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

        # Prevent gradient-accumulation aliasing across micro-steps when AccumulateGrad kept g_buf as param.grad.
        for param, g_buf in slot.param_grad_pairs:
            if param.grad is not None and param.grad.data_ptr() == g_buf.data_ptr():
                param.grad = param.grad.clone()

        slot.bwd_graph.replay()
        return (None, *(b.detach() if b is not None else None for b in slot.static_grad_inputs))


def _estimate_graph_pool_bytes(sig: CaptureSignature) -> int:
    """Conservative upper-bound estimate of saved activation bytes across ``num_layers`` of Subgraphs A + B."""
    elem_bytes = torch.empty((), dtype=sig.x_dtype).element_size()
    x_bytes = 1
    for d in sig.x_shape:
        x_bytes *= d
    x_bytes *= elem_bytes
    attn_bytes = 1
    for d in sig.attn_out_shape:
        attn_bytes *= d
    attn_bytes *= torch.empty((), dtype=sig.attn_out_dtype).element_size()
    # Per layer: input_x + normed_1 + qkv (~1.5x attn) + residual + attn_out + normed_2 (~6x hidden + 3x attn).
    return sig.num_layers * (6 * x_bytes + 3 * attn_bytes)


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
) -> tuple[_StaticGraphSlot, ...]:
    """Capture ``N`` ordered subgraphs in two lifetime-isomorphic phases over ONE shared ``graph_pool_handle``:
    Phase 1 captures all forwards ``0..N-1`` holding saved activations alive (disjoint memory per layer);
    Phase 2 captures all backwards ``N-1..0`` releasing each layer's capture-time autograd graph immediately after its
    backward is captured. Uses ``torch.autograd.grad(..., only_inputs=True)`` so existing live ``param.grad`` tensors
    are never touched."""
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
    live_fwd_outputs: list[tuple[torch.Tensor, ...] | None] = [None] * n_slots
    detached_outputs: list[tuple[torch.Tensor, ...]] = []
    static_grad_outputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
    static_grad_inputs_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots

    try:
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

        with ac_ctx:
            for idx, (fn, user_inputs, _, _) in enumerate(specs):
                with torch.cuda.graph(fwd_graphs[idx], stream=capture_stream, pool=mempool):
                    raw_out = fn(*user_inputs)
                flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
                live_fwd_outputs[idx] = flat_out
                detached_outputs.append(tuple(o.detach() for o in flat_out))

        with ac_ctx:
            for idx in range(n_slots - 1, -1, -1):
                _, user_inputs, trainable_params, _ = specs[idx]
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
    except BaseException:
        # Release every capture-time graph, tensor, stream, and private pool handle before propagating so a failed
        # capture can never strand private CUDA Graph pool memory.
        live_fwd_outputs.clear()
        detached_outputs.clear()
        static_grad_outputs_list.clear()
        static_grad_inputs_list.clear()
        fwd_graphs.clear()
        bwd_graphs.clear()
        del mempool, capture_stream
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    slots: list[_StaticGraphSlot] = []
    for idx, (_, user_inputs, trainable_params, single_output) in enumerate(specs):
        slots.append(
            _StaticGraphSlot(
                fwd_graph=fwd_graphs[idx],
                bwd_graph=bwd_graphs[idx],
                static_user_inputs=user_inputs,
                static_outputs=detached_outputs[idx],
                static_grad_outputs=static_grad_outputs_list[idx],
                static_grad_inputs=static_grad_inputs_list[idx],
                trainable_params=trainable_params,
                single_output=single_output,
            )
        )
    return tuple(slots)


LayerFnBuilder = Callable[
    [nn.Module],
    tuple[
        Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        Sequence[nn.Module],
        Callable[..., tuple[torch.Tensor, torch.Tensor]],
        Sequence[nn.Module],
    ],
]


class StaticBlockGraphRunner:
    """Per-backbone manager coordinating step-1 warmup skip, step-2 observation + end-of-forward 2-phase capture
    (while all ZeRO-2 FSDP2 units are unsharded at their pinned addresses), and step-3+ guarded replay."""

    def __init__(self, *, allow_cpu_for_test: bool = False, warmup_steps: int = 1) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._warmup_steps = max(0, int(warmup_steps))
        self._disabled: bool = not static_cuda_graphs_enabled()
        self._failed: bool = False
        self._captured: bool = False
        self._steps_seen: int = 0

        self._observed_layers: dict[int, LayerObservation] = {}
        self._observing_step: bool = False
        self._observing_num_layers: int = 0
        self._observing_batch_size: int = 0
        self._observing_seq_len: int = 0
        self._observing_ac_enabled: bool = False
        self._observing_ac_dtype: torch.dtype | None = None

        self._captured_sig: CaptureSignature | None = None
        self._layer_guards: tuple[tuple[tuple[nn.Parameter, int, bool], ...], ...] = ()
        self._layer_modules: tuple[tuple[nn.Module, ...], ...] = ()
        self._slots_a: tuple[_StaticGraphSlot, ...] = ()
        self._slots_b: tuple[_StaticGraphSlot, ...] = ()
        self._shared_cos: torch.Tensor | None = None
        self._shared_sin: torch.Tensor | None = None

        self._replaying_step: bool = False
        self._in_flight_replay: bool = False
        self._drift_detected: bool = False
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
    def is_observing(self) -> bool:
        return self._observing_step

    def invalidate(self) -> None:
        """Drop all captured CUDA graphs and static buffers cleanly and release cached private pool blocks."""
        had_state = (
            self._captured
            or bool(self._slots_a)
            or bool(self._slots_b)
            or self._shared_cos is not None
            or self._shared_sin is not None
        )
        self._captured = False
        self._replaying_step = False
        self._in_flight_replay = False
        self._drift_detected = False
        self._captured_sig = None
        self._layer_guards = ()
        self._layer_modules = ()
        self._slots_a = ()
        self._slots_b = ()
        self._shared_cos = None
        self._shared_sin = None
        self._observed_layers.clear()
        self._copied_cos_ref = None
        self._copied_sin_ref = None
        if had_state and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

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

    def _build_observed_signature(self) -> CaptureSignature | None:
        if len(self._observed_layers) != self._observing_num_layers or self._observing_num_layers == 0:
            return None
        obs0 = self._observed_layers[0]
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
                return None
        return CaptureSignature(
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
        )

    def _check_vram_headroom(self, sig: CaptureSignature) -> bool:
        if sig.device.type != "cuda" or not torch.cuda.is_available():
            return self._allow_cpu_for_test
        free_bytes, _ = torch.cuda.mem_get_info(sig.device)
        est_pool = _estimate_graph_pool_bytes(sig)
        needed = max(_MIN_FREE_VRAM_BYTES, _VRAM_SAFETY_MULTIPLIER * est_pool)
        if free_bytes < needed:
            if is_global_main_process():
                logger.info(
                    f"StaticBlockGraphRunner skipped capture: free VRAM {free_bytes / 2**30:.2f} GiB < "
                    f"required headroom {needed / 2**30:.2f} GiB (est pool {est_pool / 2**30:.2f} GiB)"
                )
            return False
        return True

    def _try_capture_end_of_forward(
        self,
        layers: Sequence[nn.Module],
        sig: CaptureSignature,
        build_layer_fns: LayerFnBuilder,
    ) -> bool:
        """Capture all layers' Subgraphs A and B at the end of Step 2 forward, when ZeRO-2 FSDP2 trunk units are
        all simultaneously unsharded at their pinned addresses."""
        t0 = time.perf_counter()
        if not _is_single_gpu_plain_model(layers, allow_cpu=self._allow_cpu_for_test):
            self._disabled = True
            return False
        built = [build_layer_fns(layer) for layer in layers]
        local_eligible = all(
            _leaf_modules_graph_eligible((*mods_a, *mods_b), allow_cpu=self._allow_cpu_for_test)
            for _, mods_a, _, mods_b in built
        )
        if local_eligible:
            local_eligible = self._check_vram_headroom(sig)
        if not _world_consensus_all_true(local_eligible, sig.device):
            self._disabled = True
            return False
        if sig.device.type != "cuda" or not torch.cuda.is_available():
            return False

        try:
            device = sig.device
            shared_cos = torch.ones(sig.cos_shape, device=device, dtype=sig.cos_dtype)
            shared_sin = torch.zeros(sig.sin_shape, device=device, dtype=sig.sin_dtype)

            specs: list[
                tuple[
                    Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
                    tuple[torch.Tensor, ...],
                    tuple[nn.Parameter, ...],
                    bool,
                ]
            ] = []
            layer_guards: list[tuple[tuple[nn.Parameter, int, bool], ...]] = []
            layer_modules: list[tuple[nn.Module, ...]] = []

            for idx, (fn_a, mods_a, fn_b, mods_b) in enumerate(built):
                x_rg = sig.x0_requires_grad if idx == 0 else True
                static_x_a = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=x_rg)
                static_res_b = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=x_rg)
                static_attn_b = torch.zeros(
                    sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype, requires_grad=True
                )
                params_a = _unique_params(mods_a, trainable_only=True)
                params_b = _unique_params(mods_b, trainable_only=True)

                specs.append((fn_a, (static_x_a, shared_cos, shared_sin), params_a, False))
                specs.append((fn_b, (static_res_b, static_attn_b), params_b, False))
                combined_mods = (*mods_a, *mods_b)
                layer_modules.append(combined_mods)
                layer_guards.append(_layer_param_guards(combined_mods))

            all_slots = _capture_slots_two_phase(
                specs=specs,
                autocast_enabled=sig.autocast_enabled,
                autocast_dtype=sig.autocast_dtype,
                device=device,
            )

            self._slots_a = tuple(all_slots[2 * i] for i in range(len(layers)))
            self._slots_b = tuple(all_slots[2 * i + 1] for i in range(len(layers)))
            self._shared_cos = shared_cos
            self._shared_sin = shared_sin
            self._captured_sig = sig
            self._layer_guards = tuple(layer_guards)
            self._layer_modules = tuple(layer_modules)
            self._captured = True
            elapsed = time.perf_counter() - t0
            if is_global_main_process():
                logger.info(
                    f"StaticBlockGraphRunner captured {len(layers)} layers ({2 * len(layers)} fwd+bwd CUDA graphs) "
                    f"for shape={sig.x_shape} dtype={sig.x_dtype} in {elapsed:.2f}s"
                )
            return True
        except Exception as exc:
            self.invalidate()
            self._failed = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if is_global_main_process():
                logger.warning(
                    f"StaticBlockGraphRunner disabled after capture error ({type(exc).__name__}: {exc}); "
                    "falling back to eager."
                )
            return False

    def _mark_replay_complete(self) -> None:
        self._in_flight_replay = False

    def track_step_output(self, output_tensor: torch.Tensor | None) -> None:
        """Keep ``_in_flight_replay`` set until backward completes or ``output_tensor`` is freed, so a second
        concurrent live forward (e.g. two-branch DPO) falls back safely to eager."""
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
        build_layer_fns: LayerFnBuilder,
    ):
        """Per-backbone-forward context coordinating warmup, observation + capture, and per-layer guarded replay."""
        if (
            self._disabled
            or self._failed
            or not all_tier_0
            or not layers
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            yield None
            return

        if not self._captured and not _is_single_gpu_plain_model(layers, allow_cpu=self._allow_cpu_for_test):
            self._disabled = True
            yield None
            return

        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None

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
            ):
                self._replaying_step = True
                self._drift_detected = False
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
                    if self._drift_detected:
                        if is_global_main_process():
                            logger.info(
                                "StaticBlockGraphRunner invalidated after parameter address/identity change; "
                                "continuing eager."
                            )
                        self.invalidate()
                        self._disabled = True
                return
            yield None
            return

        # Wait for clean step-boundary forwards (no accumulated grad from an earlier microstep of step 1) so
        # capture observes steady-state post-optimizer-allocation VRAM even under gradient_accumulation_steps > 1.
        if any(getattr(p, "grad", None) is not None for p in layers[0].parameters()):
            yield None
            return

        self._steps_seen += 1
        if self._steps_seen <= self._warmup_steps:
            yield None
            return

        # Step 2 (first post-warmup eligible Tier-0 step): observe exact shapes & capture at end of forward while
        # all ZeRO-2 FSDP2 units are simultaneously unsharded at their pinned storage addresses.
        self._observed_layers.clear()
        self._observing_step = True
        self._observing_num_layers = len(layers)
        self._observing_batch_size = batch_size
        self._observing_seq_len = seq_len
        self._observing_ac_enabled = ac_enabled
        self._observing_ac_dtype = ac_dtype
        self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers)}
        prev = getattr(_tls, "runner", None)
        _tls.runner = self
        capture_exc = False
        try:
            yield self
        except BaseException:
            capture_exc = True
            raise
        finally:
            _tls.runner = prev
            self._observing_step = False
            sig = None if capture_exc else self._build_observed_signature()
            self._observed_layers.clear()
            if sig is not None:
                self._try_capture_end_of_forward(layers, sig, build_layer_fns)

    def can_replay_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> bool:
        if not self.is_replaying or self._captured_sig is None or self._drift_detected:
            return False
        sig = self._captured_sig
        expected_rg = sig.x0_requires_grad if layer_idx == 0 else True
        if not (
            0 <= layer_idx < len(self._slots_a)
            and tuple(hidden_states.shape) == sig.x_shape
            and hidden_states.dtype == sig.x_dtype
            and bool(hidden_states.requires_grad) == expected_rg
            and tuple(cos.shape) == sig.cos_shape
            and cos.dtype == sig.cos_dtype
            and tuple(sin.shape) == sig.sin_shape
            and sin.dtype == sig.sin_dtype
        ):
            return False
        if not _validate_layer_param_guards(self._layer_modules[layer_idx], self._layer_guards[layer_idx]):
            self._drift_detected = True
            return False
        return True

    def replay_subgraph_a(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        slot = self._slots_a[layer_idx]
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
        return _StaticGraphSlotFn.apply(slot, hidden_states, cos_arg, sin_arg, *slot.trainable_params)

    def replay_subgraph_b(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
