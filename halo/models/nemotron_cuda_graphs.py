"""Capture Nemotron-H Mamba-2 forward/backward pairs below FSDP2's unshard hooks.

Each mixer owns a private pool and static copies of its inputs and live parameters.
DeepEP, attention and parameter collectives stay outside the graphs.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_int
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

_RUNNER_ATTR = "_halo_nemotron_mamba_graph_runner"
_VRAM_HEADROOM_FLOOR_BYTES = 16 * (1024**3)
_WEIGHT_MULTIPLIER = 2.5
_ESTIMATED_POOL_BYTES_PER_TOKEN = 150 * 1024
_DEFAULT_MAX_TOKENS = 4096
_DEFAULT_WARMUP_ITERS = 2
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)

_tls = threading.local()


def mamba_cuda_graphs_enabled() -> bool:
    """Opt-out switch for Nemotron-H post-unshard Mamba-2 CUDA Graphs (on by default)."""
    return env_flag("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS", True)


def mamba_cuda_graphs_max_tokens() -> int:
    """Maximum ``batch * seq_len`` allowed for Mamba-2 CUDA Graph capture (default 4096; ``0`` disables cap)."""
    return max(0, env_int("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS_MAX_TOKENS", _DEFAULT_MAX_TOKENS))


def _has_hooks(module: nn.Module) -> bool:
    for mod in module.modules():
        if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks:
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


def _collect_mixer_param_slots(
    mixer: nn.Module, device: torch.device
) -> list[tuple[nn.Module, str, nn.Parameter]] | None:
    """Return untied, contiguous local parameter slots in traversal order, or None."""
    slots: list[tuple[nn.Module, str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    for mod in mixer.modules():
        for name, param in mod._parameters.items():
            if param is None:
                continue
            if type(param) not in _PLAIN_TENSOR_TYPES or param.device != device or not param.is_contiguous():
                return None
            if id(param) in seen_ids:
                # Tied parameter inside one mixer: fall back eagerly to avoid double gradient aliasing.
                return None
            seen_ids.add(id(param))
            slots.append((mod, name, param))
    return slots


@dataclass(frozen=True)
class _MambaSlotKey:
    hidden_shape: tuple[int, ...]
    hidden_dtype: torch.dtype
    hidden_rg: bool
    seq_shape: tuple[int, ...]
    seq_dtype: torch.dtype | None
    param_shapes: tuple[tuple[int, ...], ...]
    param_dtypes: tuple[torch.dtype, ...]
    param_rgs: tuple[bool, ...]
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    device: torch.device
    stream: int | None


class _StaticMambaSlot:
    """Captured forward + backward CUDA Graph pair for one ``NemotronHMamba2Mixer``."""

    __slots__ = (
        "bwd_graph",
        "fwd_graph",
        "key",
        "layer_pool",
        "pending_backward",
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
        static_out: torch.Tensor,
        static_grad_out: torch.Tensor,
        static_grad_hidden: torch.Tensor | None,
        static_grad_params: tuple[torch.Tensor | None, ...],
    ) -> None:
        self.key = key
        self.layer_pool = layer_pool
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.pending_backward = False
        self.static_hidden = static_hidden
        self.static_seq_idx = static_seq_idx
        self.static_params = static_params
        self.static_out = static_out
        self.static_grad_out = static_grad_out
        self.static_grad_hidden = static_grad_hidden
        self.static_grad_params = static_grad_params


class _StaticMambaGraphFn(torch.autograd.Function):
    """Autograd bridge replaying one captured ``_StaticMambaSlot`` forward and backward."""

    @staticmethod
    def forward(
        ctx,
        runner: NemotronMambaGraphRunner,
        slot: _StaticMambaSlot,
        live_hidden: torch.Tensor,
        live_seq_idx: torch.Tensor | None,
        *live_params: torch.Tensor,
    ) -> torch.Tensor:
        slot.pending_backward = True
        # The autograd node survives downstream users of the output and releases abandoned forwards.
        ctx.release_slot = weakref.finalize(ctx, setattr, slot, "pending_backward", False)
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
        runner.replays_completed += 1
        ctx.runner = runner
        ctx.slot = slot
        # Clone output (~22 MB -> ~5 us on H200) so downstream autograd or residual add never aliases static_out.
        return slot.static_out.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        slot: _StaticMambaSlot = ctx.slot
        if not ctx.release_slot.alive:
            raise RuntimeError("Nemotron Mamba graph backward state was released; use retain_graph=True to reuse it.")
        g_in = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if slot.static_grad_out.data_ptr() != g_in.data_ptr():
            slot.static_grad_out.copy_(g_in)
        slot.bwd_graph.replay()

        grad_hidden = slot.static_grad_hidden.clone() if slot.static_grad_hidden is not None else None
        grad_params = tuple(g.clone() if g is not None else None for g in slot.static_grad_params)
        # A retained graph can replay backward again against the same static activations.
        if not torch._C._autograd._get_current_graph_task_keep_graph():
            ctx.release_slot()
        ctx.runner.backward_replays_completed += 1
        return (None, None, grad_hidden, None, *grad_params)


class NemotronMambaGraphRunner:
    """Per-model post-unshard static CUDA Graph runner for Nemotron-H Mamba-2 mixers."""

    def __init__(self, mixer_type: type[nn.Module], *, allow_cpu_for_test: bool = False) -> None:
        self._mixer_type = mixer_type
        self._allow_cpu_for_test = allow_cpu_for_test
        self._slots: dict[int, _StaticMambaSlot] = {}
        self._capture_stream: torch.cuda.Stream | None = None
        self._observed_shape: tuple[int, int] | None = None
        self._attempted = False
        self._capture_allowed = False
        self._capture_skips: Counter[str] = Counter()
        self._logged_replay = False
        self._rank = get_global_rank()
        self.replays_completed = 0
        self.backward_replays_completed = 0

    def record_mixer_skip(self, reason: str) -> None:
        if self._capture_allowed:
            self._capture_skips[reason] += 1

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
        """Warm up eagerly, try capture once and reuse only on matching Tier-0 forwards."""
        if (
            not mamba_cuda_graphs_enabled()
            or not layers
            or batch_size <= 0
            or seq_len <= 0
            or not torch.is_grad_enabled()
            or torch.are_deterministic_algorithms_enabled()
            or torch.compiler.is_compiling()
            or (not self._allow_cpu_for_test and (device.type != "cuda" or not torch.cuda.is_available()))
        ):
            yield None
            return

        if self.backward_replays_completed and not self._logged_replay:
            self._logged_replay = True
            logger.info(
                "Nemotron Mamba CUDA Graph replay rank=%d forward=%d backward=%d",
                self._rank,
                self.replays_completed,
                self.backward_replays_completed,
            )

        shape = (batch_size, seq_len)
        if self._attempted:
            if self._slots and (not all_tier_0 or shape != self._observed_shape):
                self._slots.clear()
                logger.info(
                    "Nemotron Mamba CUDA Graphs retired rank=%d shape=%s tier_0=%s",
                    self._rank,
                    shape,
                    all_tier_0,
                )
            if not self._slots:
                yield None
                return
        elif not all_tier_0 or self._observed_shape is None:
            self._observed_shape = shape
            yield None
            return
        else:
            self._attempted = True
            refusal = self._capture_refusal(layers, shape, device)
            # Every island is local compute. Peers can stay eager without changing collective order.
            if refusal is not None:
                logger.info(
                    "Nemotron Mamba CUDA Graphs skipped rank=%d shape=%s: %s",
                    self._rank,
                    shape,
                    refusal,
                )
                yield None
                return
            if device.type == "cuda":
                opt_mod = sys.modules.get("halo.optimizers.adamw_bf16")
                flush_fn = getattr(opt_mod, "flush_all_pipelined_optimizers", None)
                if flush_fn is not None:
                    flush_fn()
                self._capture_stream = torch.cuda.Stream(device=device)
            self._capture_allowed = True

        capturing = self._capture_allowed
        prev = active_mamba_graph_runner()
        _tls.runner = self
        try:
            yield self
        finally:
            _tls.runner = prev
            self._capture_allowed = False
            if capturing:
                self._capture_stream = None
                logger.info(
                    "Nemotron Mamba CUDA Graph capture rank=%d shape=%s mixers=%d skips=%s",
                    self._rank,
                    shape,
                    len(self._slots),
                    dict(self._capture_skips),
                )

    def run_mixer(
        self,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        seq_idx: torch.Tensor | None,
        eager_body_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> torch.Tensor:
        """Replay a compatible mixer slot or keep this mixer eager."""
        mixer_id = id(mixer)
        slot = self._slots.get(mixer_id)
        if active_mamba_graph_runner() is not self or (slot is None and not self._capture_allowed):
            return eager_body_fn(hidden_states, seq_idx)

        device = hidden_states.device
        refusal = self._mixer_refusal(mixer, hidden_states)
        param_slots = _collect_mixer_param_slots(mixer, device) if refusal is None else None
        if param_slots is None:
            self.record_mixer_skip(refusal or "nonlocal, noncontiguous or tied parameters")
            return eager_body_fn(hidden_states, seq_idx)

        live_params = tuple(p for _, _, p in param_slots)
        param_rgs = tuple(p.requires_grad for p in live_params)
        if not hidden_states.requires_grad and not any(param_rgs):
            self.record_mixer_skip("no gradient inputs")
            return eager_body_fn(hidden_states, seq_idx)

        ac_enabled = device.type == "cuda" and torch.is_autocast_enabled("cuda")
        key = _MambaSlotKey(
            hidden_shape=tuple(hidden_states.shape),
            hidden_dtype=hidden_states.dtype,
            hidden_rg=hidden_states.requires_grad,
            seq_shape=tuple(seq_idx.shape) if seq_idx is not None else (),
            seq_dtype=seq_idx.dtype if seq_idx is not None else None,
            param_shapes=tuple(tuple(p.shape) for p in live_params),
            param_dtypes=tuple(p.dtype for p in live_params),
            param_rgs=param_rgs,
            autocast_enabled=ac_enabled,
            autocast_dtype=torch.get_autocast_dtype("cuda") if ac_enabled else None,
            device=device,
            stream=torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None,
        )

        if slot is not None:
            if slot.pending_backward or slot.key != key:
                return eager_body_fn(hidden_states, seq_idx)
        else:
            try:
                slot = self._capture_slot(key, param_slots, hidden_states, seq_idx, eager_body_fn)
            except (RuntimeError, ValueError) as exc:
                self.record_mixer_skip("capture failed")
                logger.warning(
                    "Nemotron Mamba CUDA Graph capture failed rank=%d layer=%s: %s",
                    self._rank,
                    getattr(mixer, "layer_idx", "?"),
                    exc,
                )
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    self._capture_allowed = False
            if slot is None:
                return eager_body_fn(hidden_states, seq_idx)
            self._slots[mixer_id] = slot

        return _StaticMambaGraphFn.apply(self, slot, hidden_states, seq_idx, *live_params)

    def _capture_refusal(
        self, layers: Sequence[nn.Module], shape: tuple[int, int], device: torch.device
    ) -> str | None:
        if shape != self._observed_shape:
            return "shape changed since warm-up"
        tokens = shape[0] * shape[1]
        max_tokens = mamba_cuda_graphs_max_tokens()
        if max_tokens and tokens > max_tokens:
            return f"tokens={tokens} > max_tokens={max_tokens}"
        weight_bytes, pool_bytes = self._estimate_static_bytes(layers, tokens)
        if not pool_bytes:
            return "no Mamba mixers"
        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            cached_unused = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            if not vram_allows_mamba_cuda_graphs(
                avail_vram_bytes=free_bytes + cached_unused,
                static_weight_bytes=weight_bytes,
                est_pool_bytes=pool_bytes,
            ):
                return "insufficient graph memory headroom"
        return None

    def _estimate_static_bytes(self, layers: Sequence[nn.Module], tokens: int) -> tuple[int, int]:
        mixers = [layer.mixer for layer in layers if isinstance(getattr(layer, "mixer", None), self._mixer_type)]
        # DTensor.numel() describes the full parameter, as needed by the post-unshard copy.
        weight_bytes = sum(p.numel() * p.element_size() for mixer in mixers for p in mixer.parameters())
        return weight_bytes, len(mixers) * tokens * _ESTIMATED_POOL_BYTES_PER_TOKEN

    def _mixer_refusal(self, mixer: nn.Module, hidden: torch.Tensor) -> str | None:
        if not torch.is_grad_enabled() or not hidden.is_contiguous():
            return "gradient mode or input layout"
        if _has_hooks(mixer):
            return "module hooks"
        if any(isinstance(mod, nn.Dropout) and mod.p > 0.0 and mod.training for mod in mixer.modules()):
            return "active dropout"
        if any(True for _ in mixer.buffers()):
            return "module buffers"
        return None

    def _capture_slot(
        self,
        key: _MambaSlotKey,
        param_slots: list[tuple[nn.Module, str, nn.Parameter]],
        hidden_states: torch.Tensor,
        seq_idx: torch.Tensor | None,
        eager_body_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> _StaticMambaSlot:
        static_hidden = hidden_states.detach().clone().requires_grad_(hidden_states.requires_grad)
        static_seq = seq_idx.detach().clone() if seq_idx is not None else None

        # FSDP2 may release or replace every live parameter's storage between forwards.
        static_params = tuple(
            nn.Parameter(live_p.detach().clone(), requires_grad=live_p.requires_grad)
            for _mod, _name, live_p in param_slots
        )
        param_rgs = key.param_rgs

        diff_inputs: list[torch.Tensor] = []
        if static_hidden.requires_grad:
            diff_inputs.append(static_hidden)
        for sp in static_params:
            if sp.requires_grad:
                diff_inputs.append(sp)

        if self._allow_cpu_for_test and hidden_states.device.type != "cuda":
            return self._capture_cpu_mock_slot(
                key,
                param_slots,
                static_hidden,
                static_seq,
                static_params,
                param_rgs,
                diff_inputs,
                eager_body_fn,
            )

        # A shared pool would let another mixer's forward overwrite these saved activations.
        layer_pool = torch.cuda.graph_pool_handle()

        cur_stream = torch.cuda.current_stream(hidden_states.device)
        cap_stream = self._capture_stream
        assert cap_stream is not None
        cap_stream.wait_stream(cur_stream)
        saved_originals = [(mod, name, mod._parameters[name]) for mod, name, _ in param_slots]
        try:
            for (mod, name, _), sp in zip(param_slots, static_params, strict=True):
                mod._parameters[name] = sp

            # A cached weight cast from warm-up would not read the live weight on replay.
            forward_autocast = torch.autocast(
                "cuda", enabled=key.autocast_enabled, dtype=key.autocast_dtype, cache_enabled=False
            )
            with torch.cuda.stream(cap_stream):
                for _ in range(_DEFAULT_WARMUP_ITERS):
                    with torch.enable_grad(), forward_autocast:
                        w_out = eager_body_fn(static_hidden, static_seq)
                    w_gout = torch.ones_like(w_out)
                    with torch.autocast("cuda", enabled=False):
                        torch.autograd.grad(w_out, diff_inputs, w_gout, allow_unused=True)
                del w_out, w_gout

                fwd_graph = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.graph(fwd_graph, pool=layer_pool, stream=cap_stream, capture_error_mode="thread_local"),
                    torch.enable_grad(),
                    forward_autocast,
                ):
                    static_out = eager_body_fn(static_hidden, static_seq)

                static_grad_out = torch.zeros_like(static_out)
                bwd_graph = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.graph(bwd_graph, pool=layer_pool, stream=cap_stream, capture_error_mode="thread_local"),
                    torch.autocast("cuda", enabled=False),
                ):
                    raw_grads = torch.autograd.grad(static_out, diff_inputs, static_grad_out, allow_unused=True)
        finally:
            for mod, name, orig_p in saved_originals:
                mod._parameters[name] = orig_p
            cur_stream.wait_stream(cap_stream)

        grad_iter = iter(raw_grads)
        static_grad_hidden = next(grad_iter) if static_hidden.requires_grad else None
        static_grad_params = tuple(next(grad_iter) if rg else None for rg in param_rgs)
        static_out_buf = static_out.detach()
        return _StaticMambaSlot(
            key=key,
            layer_pool=layer_pool,
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_hidden=static_hidden,
            static_seq_idx=static_seq,
            static_params=static_params,
            static_out=static_out_buf,
            static_grad_out=static_grad_out,
            static_grad_hidden=static_grad_hidden,
            static_grad_params=static_grad_params,
        )

    def _capture_cpu_mock_slot(
        self,
        key: _MambaSlotKey,
        param_slots: list[tuple[nn.Module, str, nn.Parameter]],
        static_hidden: torch.Tensor,
        static_seq: torch.Tensor | None,
        static_params: tuple[nn.Parameter, ...],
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
                torch.autograd.grad(
                    holder["live_out"], diff_inputs, static_grad_out, allow_unused=True, retain_graph=True
                )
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
            static_out=static_out,
            static_grad_out=static_grad_out,
            static_grad_hidden=holder["static_grad_hidden"],
            static_grad_params=holder["static_grad_params"],
        )


def get_mamba_graph_runner(model: nn.Module, mixer_type: type[nn.Module]) -> NemotronMambaGraphRunner:
    runner = getattr(model, _RUNNER_ATTR, None)
    if runner is None:
        runner = NemotronMambaGraphRunner(mixer_type)
        setattr(model, _RUNNER_ATTR, runner)
    return runner
