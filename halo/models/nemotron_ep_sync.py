"""Coalesced asynchronous FP32 bucketed AllReduce for replicated EP MoE parameters (0 sensitive paths).

In single-group EP (e.g. 8xH200 EP8), ``EPGradSyncMixin`` installs one synchronous post-accumulate
``reduce_grad()`` hook per replicated trainable parameter (``router`` + ``shared_experts`` across all
23 MoE layers = 69-72 blocking ``AllReduce_f32`` barriers per step). This module replaces those per-parameter
handles on ``EPNemotronHMoELayer`` with a strictly ordered, 4-layer coalesced async bucket coordinator running
on a dedicated CUDA communication stream overlapped with backward compute.

Safety invariants:
- Strictly identical FP32 sum + divide semantics to per-parameter ``reduce_grad(op=SUM, divisor=W, fp32=fp32)``.
- Monotonic bucket watermark (``_next_bucket_idx``) guarantees every rank enqueues ``dist.all_reduce`` in the
  exact same canonical bucket order regardless of C++ autograd ``AccumulateGrad`` scheduling jitter.
- Respects ``should_sync_gradients()`` (no-op on non-final gradient accumulation microbatches).
- Automatic backward-end ``queue_callback(flush)`` plus idempotent pre-clip/pre-step flush backstops.
- Opt-out via ``HALO_NEMOTRON_COALESCED_ALLREDUCE=0``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import weakref
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_COORDINATOR_ATTR = "_halo_nemotron_dp_allreduce_coordinator"
_DEFAULT_LAYERS_PER_BUCKET = 4
_MAX_INFLIGHT_BUCKETS = 2

_active_coordinators: weakref.WeakSet[CoalescedDPAllReduceCoordinator] = weakref.WeakSet()
_dp_comm_streams: dict[int, torch.cuda.Stream] = {}


def coalesced_dp_allreduce_enabled() -> bool:
    """Opt-out switch for coalesced async EP replicated-param AllReduce (on by default)."""
    return env_flag("HALO_NEMOTRON_COALESCED_ALLREDUCE", True)


def _layers_per_bucket() -> int:
    raw = os.environ.get("HALO_NEMOTRON_ALLREDUCE_LAYERS_PER_BUCKET")
    if raw is None or not raw.strip():
        return _DEFAULT_LAYERS_PER_BUCKET
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return _DEFAULT_LAYERS_PER_BUCKET


def _should_sync_gradients() -> bool:
    try:
        from halo.distributed.expert_parallel.moe_layer.grad_sync import should_sync_gradients  # noqa: PLC0415

        return bool(should_sync_gradients())
    except Exception:
        return True


def _get_dp_comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _dp_comm_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _dp_comm_streams[idx] = stream
    return stream


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (hasattr(tensor, "_local_tensor") or type(tensor).__name__ == "DTensor")


@dataclass
class _ReduceBucket:
    params: tuple[nn.Parameter, ...]
    ready_ids: set[int] = field(default_factory=set)
    ready_to_launch: bool = False
    launched: bool = False


@dataclass
class _InflightBucket:
    grads: list[torch.Tensor]
    buf: torch.Tensor
    work: Any
    comm_stream: torch.cuda.Stream | None
    device: torch.device
    scatter: bool


class CoalescedDPAllReduceCoordinator:
    """Strictly ordered async FP32/native-dtype bucketed AllReduce over replicated EP MoE parameters."""

    def __init__(
        self,
        buckets: list[list[nn.Parameter]],
        *,
        divisor: int,
        group: Any,
        fp32: bool,
        max_inflight: int = _MAX_INFLIGHT_BUCKETS,
        sync_check_fn=None,
        all_reduce_fn=None,
    ) -> None:
        self._buckets: list[_ReduceBucket] = [_ReduceBucket(tuple(b)) for b in buckets if b]
        self._divisor = int(divisor)
        self._group = group
        self._fp32 = bool(fp32)
        self._max_inflight = max(1, int(max_inflight))
        self._sync_check_fn = sync_check_fn if sync_check_fn is not None else _should_sync_gradients
        self._all_reduce_fn = all_reduce_fn if all_reduce_fn is not None else dist.all_reduce
        self._next_bucket_idx = 0
        self._inflight: list[_InflightBucket] = []
        self._callback_queued = False
        self._handles: list[Any] = []
        self.launches_completed = 0

    @property
    def num_buckets(self) -> int:
        return len(self._buckets)

    @property
    def num_params(self) -> int:
        return sum(len(b.params) for b in self._buckets)

    def attach(self, layer_hook_lists: dict[int, list[Any]] | None = None) -> None:
        """Register lightweight post-accumulate grad hooks on every bucket parameter."""
        for b_idx, bucket in enumerate(self._buckets):
            for param in bucket.params:
                handle = param.register_post_accumulate_grad_hook(self._make_hook(b_idx))
                self._handles.append(handle)
                if layer_hook_lists is not None and id(param) in layer_hook_lists:
                    layer_hook_lists[id(param)].append(handle)
        _active_coordinators.add(self)

    def remove(self) -> None:
        self.flush()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, bucket_idx: int):
        def _hook(param: nn.Parameter) -> None:
            if param.grad is None or not self._sync_check_fn():
                return
            bucket = self._buckets[bucket_idx]
            if bucket.launched:
                return
            bucket.ready_ids.add(id(param))
            if not self._callback_queued:
                self._callback_queued = True
                # Pre-clip/pre-step flush still guarantees completion when called outside an autograd engine.
                with contextlib.suppress(Exception):
                    torch.autograd.Variable._execution_engine.queue_callback(self.flush)
            if len(bucket.ready_ids) == len(bucket.params):
                bucket.ready_to_launch = True
                self._drain_watermark()

        return _hook

    def _drain_watermark(self) -> None:
        while self._next_bucket_idx < len(self._buckets):
            bucket = self._buckets[self._next_bucket_idx]
            if not bucket.ready_to_launch:
                break
            self._launch_bucket(bucket)
            self._next_bucket_idx += 1

    def _launch_grads(self, grads: list[torch.Tensor]) -> None:
        if not grads:
            return
        while len(self._inflight) >= self._max_inflight:
            self._finish_one(self._inflight.pop(0))

        dev = grads[0].device
        use_cuda_stream = (
            dev.type == "cuda" and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing()
        )

        def _pack_and_launch() -> tuple[torch.Tensor, Any, bool]:
            if len(grads) == 1 and grads[0].is_contiguous():
                g0 = grads[0]
                buf = g0.float() if (self._fp32 and g0.dtype != torch.float32) else g0
                scatter = False
            else:
                if self._fp32:
                    parts = [g.reshape(-1) if g.dtype == torch.float32 else g.reshape(-1).float() for g in grads]
                    buf = torch.cat(parts)
                else:
                    buf = torch.cat([g.reshape(-1) for g in grads])
                scatter = True
            work = self._all_reduce_fn(buf, op=dist.ReduceOp.SUM, group=self._group, async_op=True)
            return buf, work, scatter

        if use_cuda_stream:
            cur_stream = torch.cuda.current_stream(dev)
            comm_stream = _get_dp_comm_stream(dev)
            ev_ready = torch.cuda.Event()
            ev_ready.record(cur_stream)
            comm_stream.wait_event(ev_ready)
            for g in grads:
                g.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                buf, work, scatter = _pack_and_launch()
            self._inflight.append(_InflightBucket(grads, buf, work, comm_stream, dev, scatter))
        else:
            buf, work, scatter = _pack_and_launch()
            self._inflight.append(_InflightBucket(grads, buf, work, None, dev, scatter))

    def _launch_bucket(self, bucket: _ReduceBucket) -> None:
        bucket.launched = True
        bucket.ready_to_launch = False
        bucket.ready_ids.clear()
        grads = [p.grad for p in bucket.params if p.grad is not None]
        if grads:
            self._launch_grads(grads)

    def _finish_one(self, item: _InflightBucket) -> None:
        def _complete() -> None:
            if item.work is not None:
                item.work.wait()
            if self._divisor > 1:
                item.buf.div_(self._divisor)
            if not item.scatter:
                g0 = item.grads[0]
                if item.buf is not g0:
                    g0.copy_(item.buf)
            else:
                offset = 0
                for g in item.grads:
                    n = g.numel()
                    g.copy_(item.buf[offset : offset + n].view_as(g))
                    offset += n

        if item.comm_stream is not None:
            with torch.cuda.stream(item.comm_stream):
                _complete()
                ev_done = torch.cuda.Event()
                ev_done.record(item.comm_stream)
            cur_stream = torch.cuda.current_stream(item.device)
            cur_stream.wait_event(ev_done)
        else:
            _complete()
        self.launches_completed += 1

    def flush(self) -> None:
        """Complete every launched and partial bucket in deterministic canonical order, then reset for next step."""
        self._callback_queued = False
        # Drain any buckets that became ready out of order or only partially populated before backward ended.
        while self._next_bucket_idx < len(self._buckets):
            bucket = self._buckets[self._next_bucket_idx]
            self._next_bucket_idx += 1
            if bucket.launched:
                continue
            if bucket.ready_to_launch or len(bucket.ready_ids) == len(bucket.params):
                self._launch_bucket(bucket)
            elif bucket.ready_ids:
                # Partial backward (rare): agree presence across peers if distributed is live so ranks never hang.
                if dist.is_available() and dist.is_initialized():
                    try:
                        from halo.distributed.grad_reduce import agree_grad_presence  # noqa: PLC0415

                        present_params = agree_grad_presence(list(bucket.params), self._group)
                    except Exception:
                        present_params = [p for p in bucket.params if id(p) in bucket.ready_ids and p.grad is not None]
                else:
                    present_params = [p for p in bucket.params if id(p) in bucket.ready_ids and p.grad is not None]
                bucket.launched = True
                bucket.ready_to_launch = False
                bucket.ready_ids.clear()
                grads = [p.grad for p in present_params if p.grad is not None]
                if grads:
                    self._launch_grads(grads)

        while self._inflight:
            self._finish_one(self._inflight.pop(0))

        self._next_bucket_idx = 0
        for bucket in self._buckets:
            bucket.ready_ids.clear()
            bucket.ready_to_launch = False
            bucket.launched = False


def flush_all_coalesced_dp_allreduce() -> None:
    """Idempotent safety barrier flushing all active Nemotron-H coalesced DP AllReduce coordinators."""
    for coord in list(_active_coordinators):
        coord.flush()


def install_coalesced_dp_allreduce(
    model: nn.Module, *, layers_per_bucket: int | None = None
) -> CoalescedDPAllReduceCoordinator | None:
    """Replace per-parameter synchronous ``EPGradSyncMixin`` AllReduce hooks across all ``EPNemotronHMoELayer``
    modules on ``model`` with one strictly ordered async bucketed coordinator. Idempotent; returns ``None`` if
    ineligible or disabled."""
    if not coalesced_dp_allreduce_enabled():
        return None
    existing = getattr(model, _COORDINATOR_ATTR, None)
    if isinstance(existing, CoalescedDPAllReduceCoordinator):
        return existing

    moe_layers: list[nn.Module] = [m for m in model.modules() if type(m).__name__ == "EPNemotronHMoELayer"]
    if len(moe_layers) < 2:
        return None

    ref_cfg: tuple[int, Any, bool] | None = None
    per_layer_params: list[tuple[nn.Module, list[nn.Parameter]]] = []
    for moe in moe_layers:
        ep_cfg = getattr(moe, "ep_config", None)
        if ep_cfg is None or not (
            getattr(ep_cfg, "uses_backward_grad_hooks", False) and getattr(ep_cfg, "has_grad_sync_peers", False)
        ):
            return None
        divisor = int(getattr(ep_cfg, "stage_world_size", 1))
        if divisor <= 1:
            return None
        group = getattr(ep_cfg, "dp_scope_group", None)
        fp32 = bool(getattr(ep_cfg, "fp32_grad_reduce", False))
        cfg_key = (divisor, group, fp32)
        if ref_cfg is None:
            ref_cfg = cfg_key
        elif ref_cfg != cfg_key:
            return None

        hooks = getattr(moe, "_grad_sync_hooks", None)
        if not isinstance(hooks, list) or not hooks:
            return None
        dp_named_fn = getattr(moe, "_dp_averaged_named_params", None)
        if not callable(dp_named_fn):
            return None
        trainable = [p for _, p in dp_named_fn() if p.requires_grad]
        if not trainable:
            continue
        if any(_is_dtensor(p) for p in trainable):
            return None
        # Verify every trainable param carries ONLY stock EPGradSyncMixin hooks (covers both SFT and PEFT/LoRA
        # where stale frozen-base handles may coexist in ``_grad_sync_hooks`` alongside reattached adapter handles).
        hook_ids = {getattr(h, "id", None) for h in hooks}
        for p in trainable:
            p_hooks = getattr(p, "_post_accumulate_grad_hooks", None)
            if not p_hooks or not set(p_hooks.keys()).issubset(hook_ids):
                return None
        per_layer_params.append((moe, trainable))

    if ref_cfg is None or len(per_layer_params) < 2:
        return None

    divisor, group, fp32 = ref_cfg
    span = _layers_per_bucket() if layers_per_bucket is None else max(1, int(layers_per_bucket))

    # Build buckets in backward order (last MoE layer -> first MoE layer) so each bucket launches the moment its
    # 4-layer window finishes backward and overlaps with the next 4 layers.
    reversed_layers = list(reversed(per_layer_params))
    buckets: list[list[nn.Parameter]] = []
    seen_param_ids: set[int] = set()
    layer_hook_lists: dict[int, list[Any]] = {}

    for start in range(0, len(reversed_layers), span):
        chunk_layers = reversed_layers[start : start + span]
        group_params: list[nn.Parameter] = []
        for moe, params in chunk_layers:
            for p in params:
                pid = id(p)
                if pid not in seen_param_ids:
                    seen_param_ids.add(pid)
                    group_params.append(p)
                    layer_hook_lists[pid] = moe._grad_sync_hooks
        if not group_params:
            continue
        if fp32:
            # All params upcast to fp32 in one bucket regardless of bf16/fp32 storage dtype.
            buckets.append(group_params)
        else:
            by_dtype: dict[torch.dtype, list[nn.Parameter]] = {}
            for p in group_params:
                by_dtype.setdefault(p.dtype, []).append(p)
            for dt in sorted(by_dtype, key=str):
                buckets.append(by_dtype[dt])

    if not buckets:
        return None

    # Detach stock per-parameter synchronous hooks and attach our coalesced async coordinator.
    for moe, _ in per_layer_params:
        for h in moe._grad_sync_hooks:
            h.remove()
        moe._grad_sync_hooks.clear()

    coord = CoalescedDPAllReduceCoordinator(buckets, divisor=divisor, group=group, fp32=fp32)
    coord.attach(layer_hook_lists)
    setattr(model, _COORDINATOR_ATTR, coord)
    if is_global_main_process():
        logger.info(
            "Nemotron-H coalesced async DP AllReduce enabled: %d replicated MoE params -> %d buckets "
            "(%d layers/bucket, fp32=%s, divisor=%d)",
            coord.num_params,
            coord.num_buckets,
            span,
            fp32,
            divisor,
        )
    return coord
