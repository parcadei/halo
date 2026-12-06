"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad
from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_dp_comm_streams: dict[int, torch.cuda.Stream] = {}


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    should_sync_gradients = staticmethod(should_sync_gradients)

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        for param in trainable:
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()


def _coalesced_ep_allreduce_enabled() -> bool:
    """Opt-out switch for coalescing per-param EP replicated-param AllReduce hooks into 4-layer async buckets."""
    return env_flag("HALO_COALESCED_EP_ALLREDUCE", True)


def _get_dp_comm_stream(device: torch.device) -> torch.cuda.Stream | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _dp_comm_streams.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _dp_comm_streams[dev_idx] = stream
    return stream


class _CoalescedEPGradAllReduceCoordinator:
    """Coalesce per-parameter EP replicated-param (router + shared expert) post-accumulate grad hooks into
    reverse-layer-ordered async ``AllReduce`` buckets on a dedicated ``dp_comm_stream``, preserving exact
    ``SUM / divisor`` FP32/BF16 semantics and deterministic rank-uniform collective enqueue order."""

    def __init__(
        self,
        buckets: list[tuple[nn.Parameter, ...]],
        *,
        divisor: int,
        group: Any,
        fp32: bool,
        all_reduce_fn=None,
    ) -> None:
        self.buckets = tuple(buckets)
        self.divisor = int(divisor)
        self.group = group
        self.fp32 = bool(fp32)
        self._all_reduce_fn = dist.all_reduce if all_reduce_fn is None else all_reduce_fn
        self._ready: list[set[int]] = [set() for _ in self.buckets]
        self._next_bucket: int = 0
        self._callback_queued: bool = False
        self._inflight: list[tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, Any, Any, torch.device]] = []
        self.launch_count: int = 0

    def _launch_bucket(self, b_idx: int, *, only_present: bool = False) -> None:
        params = self.buckets[b_idx]
        grads = [p.grad for p in params if p.grad is not None] if only_present else [p.grad for p in params]
        grads = [g for g in grads if g is not None]
        if not grads:
            return
        device = grads[0].device
        comm_stream = _get_dp_comm_stream(device)
        if comm_stream is not None:
            current = torch.cuda.current_stream(device)
            ready_evt = torch.cuda.Event()
            ready_evt.record(current)
            comm_stream.wait_event(ready_evt)
            for g in grads:
                g.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                flat = (
                    grads[0].reshape(-1)
                    if (len(grads) == 1 and grads[0].is_contiguous())
                    else torch.cat([g.reshape(-1) for g in grads])
                )
                buf = flat.float() if (self.fp32 and flat.dtype != torch.float32) else flat
                work = self._all_reduce_fn(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
            self._inflight.append((grads, flat, buf, work, comm_stream, device))
        else:
            flat = (
                grads[0].reshape(-1)
                if (len(grads) == 1 and grads[0].is_contiguous())
                else torch.cat([g.reshape(-1) for g in grads])
            )
            buf = flat.float() if (self.fp32 and flat.dtype != torch.float32) else flat
            work = self._all_reduce_fn(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
            self._inflight.append((grads, flat, buf, work, None, device))
        self.launch_count += 1

    def on_param_grad(self, b_idx: int, param: nn.Parameter) -> None:
        if param.grad is None or not should_sync_gradients():
            return
        if not self._callback_queued:
            self._callback_queued = True
            with contextlib.suppress(Exception):
                torch.autograd.Variable._execution_engine.queue_callback(self.flush)
        self._ready[b_idx].add(id(param))
        while self._next_bucket < len(self.buckets) and len(self._ready[self._next_bucket]) == len(
            self.buckets[self._next_bucket]
        ):
            self._launch_bucket(self._next_bucket)
            self._next_bucket += 1

    def flush(self) -> None:
        # Launch any partially-filled remaining buckets in strict monotonic bucket order so all ranks match.
        while self._next_bucket < len(self.buckets):
            if self._ready[self._next_bucket]:
                self._launch_bucket(self._next_bucket, only_present=True)
            self._next_bucket += 1

        if self._inflight:
            for grads, flat, buf, work, comm_stream, device in self._inflight:
                if comm_stream is not None:
                    with torch.cuda.stream(comm_stream):
                        if work is not None:
                            work.wait()
                        if self.divisor > 1:
                            buf.div_(self.divisor)
                        if buf is not flat:
                            flat.copy_(buf)
                        if not (len(grads) == 1 and grads[0].is_contiguous()):
                            off = 0
                            for g in grads:
                                n = g.numel()
                                g.copy_(flat[off : off + n].view_as(g))
                                off += n
                        done_evt = torch.cuda.Event()
                        done_evt.record(comm_stream)
                    torch.cuda.current_stream(device).wait_event(done_evt)
                    for g in grads:
                        g.record_stream(torch.cuda.current_stream(device))
                else:
                    if work is not None:
                        work.wait()
                    if self.divisor > 1:
                        buf.div_(self.divisor)
                    if buf is not flat:
                        flat.copy_(buf)
                    if not (len(grads) == 1 and grads[0].is_contiguous()):
                        off = 0
                        for g in grads:
                            n = g.numel()
                            g.copy_(flat[off : off + n].view_as(g))
                            off += n
            self._inflight.clear()

        for s in self._ready:
            s.clear()
        self._next_bucket = 0
        self._callback_queued = False


def install_coalesced_ep_allreduce(
    backbone: nn.Module,
    *,
    layers_per_bucket: int = 4,
    all_reduce_fn=None,
) -> _CoalescedEPGradAllReduceCoordinator | None:
    """Replace per-parameter EP replicated-param sync hooks on ``backbone`` with reverse-layer-ordered
    ``layers_per_bucket`` async AllReduce buckets on ``dp_comm_stream``. Idempotent."""
    existing = getattr(backbone, "_halo_coalesced_ep_ar", None)
    if existing is not None:
        return existing
    if not _coalesced_ep_allreduce_enabled():
        return None
    layers = getattr(backbone, "layers", None)
    if not layers:
        return None

    ep_moes: list[nn.Module] = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "ep_config") or not hasattr(mlp, "_dp_averaged_named_params"):
            continue
        ep_cfg = mlp.ep_config
        if not (getattr(ep_cfg, "uses_backward_grad_hooks", False) and getattr(ep_cfg, "has_grad_sync_peers", False)):
            continue
        if not getattr(mlp, "_grad_sync_hooks", None):
            continue
        ep_moes.append(mlp)

    if len(ep_moes) < max(2, layers_per_bucket):
        return None

    ref_cfg = ep_moes[0].ep_config
    ref_key = (ref_cfg.dp_scope_group, int(ref_cfg.stage_world_size), bool(ref_cfg.fp32_grad_reduce))
    for moe in ep_moes[1:]:
        cfg = moe.ep_config
        if (cfg.dp_scope_group, int(cfg.stage_world_size), bool(cfg.fp32_grad_reduce)) != ref_key:
            return None

    # Build deterministic reverse-layer buckets (backward executes L-1 -> 0), sub-grouped by (dtype, device).
    rev_moes = list(reversed(ep_moes))
    buckets: list[tuple[nn.Parameter, ...]] = []
    param_to_moe: dict[int, nn.Module] = {}
    for start in range(0, len(rev_moes), layers_per_bucket):
        chunk_moes = rev_moes[start : start + layers_per_bucket]
        by_key: dict[tuple[torch.dtype, torch.device], list[nn.Parameter]] = {}
        seen_ids: set[int] = set()
        for moe in chunk_moes:
            for _name, p in moe._dp_averaged_named_params():
                if not p.requires_grad or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                by_key.setdefault((p.dtype, p.device), []).append(p)
                param_to_moe[id(p)] = moe
        for _, grp_params in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            if grp_params:
                buckets.append(tuple(grp_params))

    if not buckets:
        return None

    # Remove per-param synchronous hooks and replace with coalesced async bucket hooks.
    old_count = 0
    for moe in ep_moes:
        old_count += len(moe._grad_sync_hooks)
        for handle in moe._grad_sync_hooks:
            handle.remove()
        moe._grad_sync_hooks.clear()

    coord = _CoalescedEPGradAllReduceCoordinator(
        buckets,
        divisor=ref_key[1],
        group=ref_key[0],
        fp32=ref_key[2],
        all_reduce_fn=all_reduce_fn,
    )
    for b_idx, b_params in enumerate(buckets):
        for p in b_params:
            hook_handle = p.register_post_accumulate_grad_hook(functools.partial(coord.on_param_grad, b_idx))
            param_to_moe[id(p)]._grad_sync_hooks.append(hook_handle)

    backbone._halo_coalesced_ep_ar = coord
    if is_global_main_process():
        logger.info(
            f"Coalesced {old_count} EP replicated-param sync AllReduce hooks into {len(buckets)} "
            f"async {layers_per_bucket}-layer buckets (divisor={ref_key[1]}, fp32={ref_key[2]})"
        )
    return coord


def flush_coalesced_ep_allreduce(model: nn.Module) -> None:
    """Flush any in-flight coalesced EP replicated-param AllReduce coordinator attached under ``model``."""
    for mod in model.modules():
        coord = getattr(mod, "_halo_coalesced_ep_ar", None)
        if coord is not None:
            coord.flush()
