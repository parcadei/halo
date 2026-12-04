"""Static-shape subgraph CUDA Graph capture and replay for Gemma 4 dense non-varlen sub-blocks.

Captures the three static dense subgraphs per Gemma 4 decoder layer into per-slot forward/backward CUDA Graphs
using two isolated ``graph_pool_handle`` pools (``fwd_mempool`` for all forward graphs and ``bwd_mempool`` for all
backward graphs) with ``retain_graph=True`` and full-step capture keepalive so saved-for-backward activations never
alias across slots (ZERO attention, ZERO DeepEP, ZERO varlen grouped GEMM inside any graph):

  - **Slot A** (pre-attention): ``input_layernorm -> QKV -> QK-norm+RoPE``
  - **Slot B** (post-attention + router): ``o_proj -> post_attn_fork_norm -> router.proj -> router_topk_softmax_scale``
  - **Slot D** (post-FFN merge): ``post_ffn_merge_norm_scale``

Safety invariants:
  - Opt-out via ``HALO_STATIC_CUDA_GRAPHS=0`` (on by default).
  - World-uniform consensus via ONE ``dist.all_reduce(MIN)`` / ``MAX`` on ``(eligible, batch_size, seq_len)`` before
    capture so distributed ranks never diverge or deadlock.
  - Strict VRAM safety gate: ``free_vram > 2.5 * static_weight_bytes + est_pool_bytes + 12 GiB`` (automatically stays
    eager on tight memory regimes like ``16k``/``32k`` or low headroom).
  - FSDP2-safe weight handling: live-weight mode keeps graph arguments on post-unshard storage and disables the
    island before replay if FSDP2 reallocates that storage; ``HALO_STATIC_CUDA_GRAPHS_LIVE_WEIGHTS=0`` retains the
    compatibility copy mode and routes exact static-parameter gradients to FSDP2.
  - Automatic eager fallback on shape change, eval/no_grad, active hooks, gradient checkpointing / offload, or any
    capture error.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_RUNNER_ATTR = "_halo_gemma4_static_graph_runner"
_VRAM_HEADROOM_FLOOR_BYTES = 12 * (1024**3)
_WEIGHT_MULTIPLIER = 2.5
_DEFAULT_WARMUP_ITERS = 2
_DEFAULT_MAX_TOKENS = 4096

_tls = threading.local()


def static_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Gemma 4 static subgraph CUDA Graphs (enabled by default)."""
    return env_flag("HALO_STATIC_CUDA_GRAPHS", True)


def static_cuda_graphs_fsdp_enabled() -> bool:
    """Opt-in switch for post-unshard inner-body CUDA Graphs under FSDP2 (off by default: live FSDP2 runs incur
    static weight-copy overhead and extra VRAM; single-GPU non-FSDP graphs remain enabled by default)."""
    return env_flag("HALO_STATIC_CUDA_GRAPHS_FSDP", False)


def static_cuda_graphs_live_weights_enabled() -> bool:
    """Use live parameter storage for FSDP2 graph islands instead of copying weights into graph-owned buffers."""
    return env_flag("HALO_STATIC_CUDA_GRAPHS_LIVE_WEIGHTS", True)


def _safe_strided_view(t: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy Python tensor view preserving non-contiguous BSHD strides (unlike ``view_as``)."""
    return t.as_strided(t.shape, t.stride(), t.storage_offset())


def _cuda_graph_ctx(graph: Any, *, stream: Any, pool: Any):
    """Enter ``torch.cuda.graph`` with ``capture_error_mode='thread_local'`` when supported so background
    FSDP2/optimizer streams cannot trigger ``cudaErrorStreamCaptureInvalidated``."""
    try:
        params = inspect.signature(torch.cuda.graph).parameters
    except (TypeError, ValueError):
        params = {}
    if "capture_error_mode" in params:
        return torch.cuda.graph(graph, stream=stream, pool=pool, capture_error_mode="thread_local")
    return torch.cuda.graph(graph, stream=stream, pool=pool)


def static_cuda_graphs_max_tokens() -> int:
    """Maximum ``batch * seq_len`` allowed for CUDA Graph capture (default 4096; ``0`` disables the cap)."""
    raw = os.environ.get("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS")
    if raw is None or not raw.strip():
        return _DEFAULT_MAX_TOKENS
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_MAX_TOKENS


@dataclass(frozen=True)
class _SlotKey:
    layer_idx: int
    slot_name: str
    input_shapes: tuple[tuple[int, ...], ...]
    input_dtypes: tuple[torch.dtype, ...]
    input_rgs: tuple[bool, ...]
    param_shapes: tuple[tuple[int, ...], ...]
    param_dtypes: tuple[torch.dtype, ...]
    param_rgs: tuple[bool, ...]
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device


class _StaticSubgraphSlot:
    """Captured forward + backward CUDA Graph pair for one static dense sub-block."""

    __slots__ = (
        "bwd_graph",
        "fwd_graph",
        "key",
        "num_user_inputs",
        "output_requires_grad",
        "single_output",
        "static_grad_inputs",
        "static_grad_outputs",
        "static_outputs",
        "static_params",
        "static_user_inputs",
        "uses_copied_params",
        "captured_param_layout",
    )

    def __init__(
        self,
        *,
        key: _SlotKey,
        fwd_graph: Any,
        bwd_graph: Any,
        static_user_inputs: tuple[torch.Tensor, ...],
        static_params: tuple[torch.Tensor, ...],
        static_outputs: tuple[torch.Tensor, ...],
        static_grad_outputs: tuple[torch.Tensor | None, ...],
        static_grad_inputs: tuple[torch.Tensor | None, ...],
        output_requires_grad: tuple[bool, ...],
        single_output: bool,
        uses_copied_params: bool,
    ) -> None:
        self.key = key
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_user_inputs = static_user_inputs
        self.static_params = static_params
        self.static_outputs = static_outputs
        self.static_grad_outputs = static_grad_outputs
        self.static_grad_inputs = static_grad_inputs
        self.output_requires_grad = output_requires_grad
        self.num_user_inputs = len(static_user_inputs)
        self.single_output = single_output
        self.uses_copied_params = uses_copied_params
        self.captured_param_layout = tuple((p.data_ptr(), p.stride(), p.device) for p in static_params)


class _StaticSubgraphSlotFn(torch.autograd.Function):
    """Autograd bridge replaying one captured ``_StaticSubgraphSlot`` forward and backward."""

    @staticmethod
    def forward(ctx, slot: _StaticSubgraphSlot, *all_inputs: torch.Tensor):
        n_u = slot.num_user_inputs
        user_inputs = all_inputs[:n_u]
        live_params = all_inputs[n_u:]

        for static_in, live_in in zip(slot.static_user_inputs, user_inputs, strict=True):
            if static_in.data_ptr() != live_in.data_ptr():
                static_in.copy_(live_in)

        if slot.uses_copied_params:
            for static_p, live_p in zip(slot.static_params, live_params, strict=True):
                if static_p.data_ptr() != live_p.data_ptr():
                    static_p.copy_(live_p)
        else:
            ctx.live_params = live_params

        slot.fwd_graph.replay()
        ctx.slot = slot

        # Mark non-differentiable outputs (e.g., int64 top_k_index) explicitly so autograd does not ask for their grads.
        non_diff = []
        outputs: list[torch.Tensor] = []
        for out_t, req_g in zip(slot.static_outputs, slot.output_requires_grad, strict=True):
            view = _safe_strided_view(out_t)
            outputs.append(view)
            if not req_g:
                non_diff.append(view)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)

        if slot.single_output:
            return outputs[0]
        return tuple(outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        slot: _StaticSubgraphSlot = ctx.slot
        if slot.bwd_graph is None:
            return (None, *(None for _ in range(len(slot.static_grad_inputs))))
        if not slot.uses_copied_params and slot.captured_param_layout != tuple(
            (p.data_ptr(), p.stride(), p.device) for p in ctx.live_params
        ):
            raise RuntimeError("Live CUDA graph weights changed before backward. Disable live-weight graph replay.")

        for static_go, live_go in zip(slot.static_grad_outputs, grad_outputs, strict=True):
            if static_go is None:
                continue
            if live_go is None:
                static_go.zero_()
            elif static_go.data_ptr() != live_go.data_ptr():
                static_go.copy_(live_go)

        slot.bwd_graph.replay()
        # Always clone parameter grads (idx >= n_u) so both FSDP2 async reduce-scatter and multi-microbatch
        # AccumulateGrad own independent buffers instead of aliasing slot.static_grad_inputs.
        n_u = slot.num_user_inputs
        grads_out: list[torch.Tensor | None] = []
        for idx, g_in in enumerate(slot.static_grad_inputs):
            if g_in is None:
                grads_out.append(None)
            elif idx >= n_u:
                grads_out.append(g_in.clone())
            else:
                grads_out.append(_safe_strided_view(g_in))
        return (None, *grads_out)


def vram_allows_static_cuda_graphs(
    *,
    free_vram_bytes: int,
    static_weight_bytes: int,
    est_activation_pool_bytes: int = 0,
) -> bool:
    """Strict VRAM gate: ``free_vram > 2.5 * static_weight_bytes + est_activation_pool_bytes + 12 GiB``."""
    required = (
        int(_WEIGHT_MULTIPLIER * max(0, static_weight_bytes))
        + max(0, est_activation_pool_bytes)
        + _VRAM_HEADROOM_FLOOR_BYTES
    )
    return free_vram_bytes > required


def _world_consensus_eligible(eligible: bool, batch_size: int, seq_len: int, device: torch.device) -> bool:
    """Require every distributed rank to agree on eligibility AND identical ``(batch_size, seq_len)``."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return eligible
    lo = torch.tensor([int(eligible), batch_size, seq_len], dtype=torch.int64, device=device)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return bool(lo[0].item() == 1 and lo[1].item() == hi[1].item() and lo[2].item() == hi[2].item())


def _has_no_hooks(module: nn.Module) -> bool:
    return (
        not module._forward_pre_hooks
        and not module._forward_hooks
        and not module._backward_pre_hooks
        and not module._backward_hooks
    )


def _submodules_clean(modules: Sequence[nn.Module]) -> bool:
    return all(_has_no_hooks(mod) for mod in modules)


def _capture_single_slot(
    *,
    key: _SlotKey,
    fn: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
    user_inputs: tuple[torch.Tensor, ...],
    live_params: tuple[torch.Tensor, ...],
    single_output: bool,
    copy_params: bool,
    fwd_mempool: Any,
    bwd_mempool: Any,
    capture_stream: Any,
    warmup_iters: int = _DEFAULT_WARMUP_ITERS,
) -> tuple[_StaticSubgraphSlot, tuple[torch.Tensor, ...]]:
    """Warm up and capture ONE forward + backward CUDA Graph pair using isolated ``fwd_mempool`` / ``bwd_mempool``.

    Captures ``bwd_graph`` with ``retain_graph=True`` and returns the live autograd-attached ``flat_out`` alongside
    the slot so the caller keeps every slot's saved-for-backward tensors pinned in ``fwd_mempool`` until all slots in
    the step finish capturing (preventing cross-slot activation buffer aliasing).
    """
    device = key.device
    ac_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=key.autocast_dtype if key.autocast_dtype is not None else torch.bfloat16,
            cache_enabled=False,
        )
        if key.autocast_enabled
        else torch.amp.autocast(device_type="cuda", enabled=False)
    )

    static_inputs = tuple(t.detach().clone().requires_grad_(bool(t.requires_grad)) for t in user_inputs)
    if copy_params:
        static_params = tuple(p.detach().clone().requires_grad_(bool(p.requires_grad)) for p in live_params)
    else:
        static_params = live_params

    surface = static_inputs + static_params
    req_surface = tuple(t for t in surface if t.requires_grad)

    # Ensure static_inputs / static_params cloned on current_stream finish before capture_stream reads them.
    capture_stream.wait_stream(torch.cuda.current_stream(device))

    # Warmup cuBLAS/Triton handles on capture_stream before entering CUDA Graph capture.
    with torch.cuda.stream(capture_stream), ac_ctx:
        for _ in range(warmup_iters):
            raw_out = fn(*static_inputs, *static_params)
            flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
            out_req = tuple(o for o in flat_out if o.requires_grad)
            if out_req and req_surface:
                g_tmp = torch.autograd.grad(
                    outputs=out_req,
                    inputs=req_surface,
                    grad_outputs=tuple(torch.zeros_like(o) for o in out_req),
                    only_inputs=True,
                    allow_unused=True,
                )
                del g_tmp
            del raw_out, flat_out, out_req

    torch.cuda.synchronize(device)

    fwd_graph = torch.cuda.CUDAGraph()
    with ac_ctx, _cuda_graph_ctx(fwd_graph, stream=capture_stream, pool=fwd_mempool):
        raw_out = fn(*static_inputs, *static_params)
    flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
    out_rgs = tuple(bool(o.requires_grad) for o in flat_out)
    detached_outputs = tuple(o.detach() for o in flat_out)

    static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat_out)
    out_req = tuple(o for o in flat_out if o.requires_grad)
    go_req = tuple(g for g in static_go if g is not None)

    bwd_graph: Any = None
    raw_grads: tuple[torch.Tensor | None, ...] | None = None
    if out_req and req_surface:
        bwd_graph = torch.cuda.CUDAGraph()
        with ac_ctx, _cuda_graph_ctx(bwd_graph, stream=capture_stream, pool=bwd_mempool):
            raw_grads = torch.autograd.grad(
                outputs=out_req,
                inputs=req_surface,
                grad_outputs=go_req,
                only_inputs=True,
                allow_unused=True,
                retain_graph=True,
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

    # Keep flat_out alive (returned to caller's capture keepalive) so saved-for-backward tensors stay pinned in
    # fwd_mempool while subsequent slots in the same capture step allocate in fwd_mempool.
    del raw_out, out_req, raw_grads
    torch.cuda.synchronize(device)

    slot = _StaticSubgraphSlot(
        key=key,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
        static_user_inputs=static_inputs,
        static_params=static_params,
        static_outputs=detached_outputs,
        static_grad_outputs=static_go,
        static_grad_inputs=tuple(padded_gi),
        output_requires_grad=out_rgs,
        single_output=single_output,
        uses_copied_params=copy_params,
    )
    return slot, flat_out


def _layers_use_fsdp(layers: Sequence[nn.Module]) -> bool:
    """Return True if any decoder layer or its parameters are FSDP2/DTensor-sharded (graph capture disabled)."""
    for layer in layers:
        if hasattr(layer, "unshard"):
            return True
        for param in layer.parameters():
            if hasattr(param, "to_local"):
                return True
    return False


def _resolve_live_fsdp_unit_size(layers: Sequence[nn.Module]) -> int:
    """Admit the first FSDP2 unit, up to two layers, only if its storage survives through backward."""
    first_group = None
    count = 0
    for layer in layers[:2]:
        get_state = getattr(layer, "_get_fsdp_state", None)
        group = getattr(get_state(), "_fsdp_param_group", None) if get_state is not None else None
        if group is None or (first_group is not None and group is not first_group):
            break
        for module in layer.modules():
            if not hasattr(module, "unshard"):
                continue
            get_state = getattr(module, "_get_fsdp_state", None)
            if get_state is None:
                return 0
            child_group = getattr(get_state(), "_fsdp_param_group", None)
            if child_group is not None and getattr(child_group, "post_forward_mesh_info", True) is not None:
                return 0
        first_group = group
        count += 1
    return count


class StaticBlockGraphRunner:
    """Per-model coordinator for Step-1 observation, Step-2 world-agreed CUDA Graph capture, and safe replay."""

    def __init__(self, *, allow_cpu_for_test: bool = False) -> None:
        self._allow_cpu_for_test = allow_cpu_for_test
        self._disabled: bool = not static_cuda_graphs_enabled()
        self._failed: bool = False
        self._step_count: int = 0
        self._observed_shape: tuple[int, int] | None = None
        self._captured_shape: tuple[int, int] | None = None
        self._capture_allowed: bool = False
        self._replaying_step: bool = False
        self._in_flight_replay: bool = False
        self._fwd_mempool: Any = None
        self._bwd_mempool: Any = None
        self._capture_keepalive: list[Any] = []
        self._capture_stream: Any = None
        self._slots: dict[tuple[int, str], _StaticSubgraphSlot] = {}
        self._step_layer_idx_by_id: dict[int, int] = {}
        self._logged_capture: bool = False
        self._logged_live_pointer_fallback: bool = False
        self._copy_params: bool = False
        self._live_fsdp_unit_size: int | None = None

    @property
    def is_active(self) -> bool:
        return (self._replaying_step or self._capture_allowed) and not (self._disabled or self._failed)

    @property
    def num_captured_slots(self) -> int:
        return len(self._slots)

    @property
    def will_capture_next_step(self) -> bool:
        return not self._disabled and not self._failed and not self._slots and self._step_count == 1

    def invalidate(self) -> None:
        """Drop all captured CUDA graphs cleanly."""
        self._capture_keepalive.clear()
        self._slots.clear()
        self._captured_shape = None
        self._capture_allowed = False
        self._replaying_step = False
        self._in_flight_replay = False
        self._fwd_mempool = None
        self._bwd_mempool = None
        self._capture_stream = None

    def layer_index(self, layer: nn.Module) -> int | None:
        return self._step_layer_idx_by_id.get(id(layer))

    def _mark_replay_complete(self) -> None:
        self._in_flight_replay = False

    def track_step_output(self, output_tensor: torch.Tensor | None) -> None:
        """Guard against overlapping live forwards before backward completes (e.g. DPO dual-branch)."""
        if not self._replaying_step or output_tensor is None or not output_tensor.requires_grad:
            return
        self._in_flight_replay = True
        weakref.finalize(output_tensor, self._mark_replay_complete)

        def _on_backward_start(_grad: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(self._mark_replay_complete)

        output_tensor.register_hook(_on_backward_start)

    def _estimate_static_bytes(self, layers: Sequence[nn.Module], batch_size: int, seq_len: int) -> tuple[int, int]:
        """Estimate total static weight copy bytes (if FSDP2) and activation pool bytes for Slot A/B/D."""
        weight_bytes = 0
        has_fsdp = any(hasattr(layer, "unshard") for layer in layers)
        world = dist.get_world_size() if (dist.is_initialized() and has_fsdp) else 1
        for layer in layers:
            for attr_path in (
                ("self_attn", "q_proj", "weight"),
                ("self_attn", "k_proj", "weight"),
                ("self_attn", "v_proj", "weight"),
                ("self_attn", "q_norm", "weight"),
                ("self_attn", "k_norm", "weight"),
                ("post_attention_layernorm", "weight"),
                ("pre_feedforward_layernorm", "weight"),
                ("pre_feedforward_layernorm_2", "weight"),
                ("router", "scale"),
                ("router", "proj", "weight"),
                ("router", "per_expert_scale"),
                ("post_feedforward_layernorm_1", "weight"),
                ("post_feedforward_layernorm_2", "weight"),
                ("post_feedforward_layernorm", "weight"),
                ("layer_scalar",),
            ):
                obj: Any = layer
                for part in attr_path:
                    obj = getattr(obj, part, None)
                    if obj is None:
                        break
                if isinstance(obj, torch.Tensor):
                    # Under FSDP2, sharded param numel is 1/world of unsharded size.
                    local_bytes = obj.numel() * obj.element_size()
                    weight_bytes += local_bytes * (world if hasattr(obj, "to_local") else 1)
        # Disjoint Slot A/B/D fwd_mempool saved+output tensors (~16x) + bwd_mempool grad inputs (~4x) per layer.
        hidden = 2816
        if layers:
            ln = getattr(layers[0], "input_layernorm", None)
            w = getattr(ln, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0:
                hidden = int(w.numel()) * (world if hasattr(w, "to_local") else 1)
        est_act_bytes = len(layers) * max(1, batch_size * seq_len) * hidden * 2 * 20
        return (weight_bytes if has_fsdp else 0), est_act_bytes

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
        """Per-forward-step coordinator enforcing Step-1 warmup, Step-2 consensus + VRAM gate, and safe replay."""
        if (
            self._disabled
            or self._failed
            or not all_tier_0
            or not layers
            or batch_size <= 0
            or seq_len <= 0
            or torch.are_deterministic_algorithms_enabled()
            or torch.compiler.is_compiling()
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            yield None
            return

        if self._in_flight_replay:
            yield None
            return

        max_tokens = static_cuda_graphs_max_tokens()
        if max_tokens > 0 and batch_size * seq_len > max_tokens:
            self._disabled = True
            if is_global_main_process() and not self._logged_capture:
                self._logged_capture = True
                logger.info(
                    "Gemma4 StaticBlockGraphRunner skipped (tokens=%d > max_tokens=%d); staying eager.",
                    batch_size * seq_len,
                    max_tokens,
                )
            yield None
            return

        # Under FSDP2, capture ONLY post-unshard inner-body subgraphs (pure plain CUDA tensors inside layer.forward,
        # zero FSDP2 hooks/NCCL inside any graph) with live-weight pointer validation and strict VRAM gating.
        uses_fsdp = _layers_use_fsdp(layers)
        if uses_fsdp and not static_cuda_graphs_fsdp_enabled():
            self._disabled = True
            if is_global_main_process() and not self._logged_capture:
                self._logged_capture = True
                logger.info(
                    "Gemma4 StaticBlockGraphRunner skipped under FSDP2 (set HALO_STATIC_CUDA_GRAPHS_FSDP=1 to opt in)."
                )
            yield None
            return

        self._step_count += 1
        cur_shape = (batch_size, seq_len)

        # Step 1: Observe static shape without capturing (lets Triton/cuBLAS/DeepEP/TapeSAC warm up first).
        if self._step_count == 1:
            self._observed_shape = cur_shape
            yield None
            return

        # 1-way hysteresis latch: any shape drift after capture permanently disables graphs to prevent re-capture
        # thrashing or stale static-buffer replay.
        if self._captured_shape is not None and cur_shape != self._captured_shape:
            self.invalidate()
            self._disabled = True
            yield None
            return

        if not self._slots:
            # Step 2 (first capture opportunity): require matching Step-1 shape + VRAM gate + world consensus.
            local_ok = cur_shape == self._observed_shape
            copy_params = uses_fsdp and not static_cuda_graphs_live_weights_enabled()
            live_unit_size = _resolve_live_fsdp_unit_size(layers) if uses_fsdp and not copy_params else None
            local_ok = local_ok and live_unit_size != 0
            if local_ok and device.type == "cuda" and torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info(device)
                cached_unused = max(
                    0,
                    int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                )
                avail_vram = int(free_vram) + cached_unused
                static_w_bytes, est_act_bytes = self._estimate_static_bytes(
                    layers[:live_unit_size], batch_size, seq_len
                )
                local_ok = vram_allows_static_cuda_graphs(
                    free_vram_bytes=avail_vram,
                    static_weight_bytes=static_w_bytes,
                    est_activation_pool_bytes=est_act_bytes,
                )
                if not local_ok and is_global_main_process():
                    logger.info(
                        "Gemma4 StaticBlockGraphRunner skipped (avail=%.2f GiB [free=%.2f, cached=%.2f], "
                        "static_w=%.2f GiB, est_act=%.2f GiB); staying eager.",
                        avail_vram / (1024**3),
                        free_vram / (1024**3),
                        cached_unused / (1024**3),
                        static_w_bytes / (1024**3),
                        est_act_bytes / (1024**3),
                    )
            consensus_ok = _world_consensus_eligible(local_ok, batch_size, seq_len, device)
            if not consensus_ok:
                self._disabled = True
                yield None
                return

            self._copy_params = copy_params
            self._live_fsdp_unit_size = live_unit_size
            self._capture_keepalive.clear()
            if device.type == "cuda" and torch.cuda.is_available():
                self._fwd_mempool = torch.cuda.graph_pool_handle()
                self._bwd_mempool = torch.cuda.graph_pool_handle()
                self._capture_stream = torch.cuda.Stream(device=device)
            self._capture_allowed = True
            self._captured_shape = cur_shape
        else:
            self._capture_allowed = False

        self._replaying_step = True
        self._step_layer_idx_by_id = {id(layer): idx for idx, layer in enumerate(layers[: self._live_fsdp_unit_size])}
        prev = getattr(_tls, "runner", None)
        _tls.runner = self
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            _tls.runner = prev
            if self._capture_allowed and self._slots and not self._logged_capture:
                self._logged_capture = True
                if is_global_main_process():
                    logger.info(
                        "Gemma4 StaticBlockGraphRunner captured %d static subgraph slots (shape=%s, fsdp_copy=%s) "
                        "in %.2fs",
                        len(self._slots),
                        cur_shape,
                        self._copy_params,
                        time.perf_counter() - t0,
                    )
            self._capture_allowed = False
            # Release live capture autograd graphs only AFTER capture_allowed is closed so no subsequent capture can
            # allocate in fwd_mempool, while all captured fwd_graph instances keep fwd_mempool segments pinned.
            self._capture_keepalive.clear()
            self._replaying_step = False

    def run_or_capture(
        self,
        *,
        layer_idx: int,
        slot_name: str,
        fn: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
        user_inputs: tuple[torch.Tensor, ...],
        live_params: tuple[torch.Tensor, ...],
        submodules: Sequence[nn.Module],
        single_output: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Replay a captured CUDA Graph slot, capture it on Step 2, or fall back cleanly to eager ``fn``."""
        if (
            not self.is_active
            or (self._live_fsdp_unit_size is not None and layer_idx >= self._live_fsdp_unit_size)
            or not _submodules_clean(submodules)
            or any(hasattr(p, "to_local") for p in live_params)
            or not user_inputs
        ):
            return fn(*user_inputs, *live_params)

        device = user_inputs[0].device
        if not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()):
            return fn(*user_inputs, *live_params)

        ac_enabled = bool(torch.is_autocast_enabled("cuda")) if device.type == "cuda" else False
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None

        key = _SlotKey(
            layer_idx=layer_idx,
            slot_name=slot_name,
            input_shapes=tuple(tuple(t.shape) for t in user_inputs),
            input_dtypes=tuple(t.dtype for t in user_inputs),
            input_rgs=tuple(bool(t.requires_grad) for t in user_inputs),
            param_shapes=tuple(tuple(p.shape) for p in live_params),
            param_dtypes=tuple(p.dtype for p in live_params),
            param_rgs=tuple(bool(p.requires_grad) for p in live_params),
            autocast_enabled=ac_enabled,
            autocast_dtype=ac_dtype,
            device=device,
        )

        slot_id = (layer_idx, slot_name)
        slot = self._slots.get(slot_id)
        if slot is not None:
            if slot.key == key:
                if not slot.uses_copied_params and slot.captured_param_layout != tuple(
                    (p.data_ptr(), p.stride(), p.device) for p in live_params
                ):
                    # CUDA Graph kernel arguments retain captured addresses. Replaying after FSDP2 has
                    # reallocated an unshard buffer would read stale storage, so disable the island and let
                    # the enclosing layer continue eagerly instead of copying weights or risking stale reads.
                    if is_global_main_process() and not self._logged_live_pointer_fallback:
                        self._logged_live_pointer_fallback = True
                        logger.info(
                            "Gemma4 StaticBlockGraphRunner skipped live-weight replay after a parameter storage "
                            "change; staying eager."
                        )
                    self.invalidate()
                    self._disabled = True
                    return fn(*user_inputs, *live_params)
                return _StaticSubgraphSlotFn.apply(slot, *user_inputs, *live_params)
            # Signature drift -> 1-way permanent hysteresis latch back to eager without re-capturing.
            self.invalidate()
            self._disabled = True
            return fn(*user_inputs, *live_params)

        if not self._capture_allowed or device.type != "cuda":
            return fn(*user_inputs, *live_params)

        try:
            slot, keepalive_out = _capture_single_slot(
                key=key,
                fn=fn,
                user_inputs=user_inputs,
                live_params=live_params,
                single_output=single_output,
                copy_params=self._copy_params,
                fwd_mempool=self._fwd_mempool,
                bwd_mempool=self._bwd_mempool,
                capture_stream=self._capture_stream,
            )
            self._slots[slot_id] = slot
            self._capture_keepalive.append(keepalive_out)
            return _StaticSubgraphSlotFn.apply(slot, *user_inputs, *live_params)
        except Exception as exc:
            self.invalidate()
            self._failed = True
            if is_global_main_process():
                logger.warning(
                    "Gemma4 StaticBlockGraphRunner disabled after capture error on (%d, %s) (%s: %s); "
                    "falling back to eager.",
                    layer_idx,
                    slot_name,
                    type(exc).__name__,
                    exc,
                )
            return fn(*user_inputs, *live_params)


def active_static_graph_runner() -> StaticBlockGraphRunner | None:
    """Return the active :class:`StaticBlockGraphRunner` on this thread, or ``None``."""
    return getattr(_tls, "runner", None)


def get_or_create_static_graph_runner(model: nn.Module) -> StaticBlockGraphRunner:
    """Attach and return a persistent :class:`StaticBlockGraphRunner` on ``model``."""
    runner = getattr(model, _RUNNER_ATTR, None)
    if not isinstance(runner, StaticBlockGraphRunner):
        runner = StaticBlockGraphRunner()
        setattr(model, _RUNNER_ATTR, runner)
    return runner


__all__ = [
    "StaticBlockGraphRunner",
    "active_static_graph_runner",
    "get_or_create_static_graph_runner",
    "static_cuda_graphs_enabled",
    "static_cuda_graphs_fsdp_enabled",
    "static_cuda_graphs_live_weights_enabled",
    "static_cuda_graphs_max_tokens",
    "vram_allows_static_cuda_graphs",
]
