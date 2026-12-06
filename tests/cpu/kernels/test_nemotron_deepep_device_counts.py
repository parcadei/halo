"""CPU checks for the lossless receive-count decoding used by Nemotron's async dispatch path."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import nemotron_sonic_moe
from halo.kernels.nemotron_sonic_moe import (
    _counts_from_inclusive_prefix,
    _DeferredReceiveCounts,
    _resolve_deferred_receive_rows,
)


class _SynchronousEvent:
    def __init__(self) -> None:
        self.synchronized = False

    def synchronize(self) -> None:
        self.synchronized = True


def test_receive_prefix_decodes_empty_experts_without_float_math():
    assert _counts_from_inclusive_prefix((3, 3, 8, 10)) == (3, 0, 5, 2)


def test_receive_prefix_rejects_non_monotonic_device_data():
    with pytest.raises(RuntimeError, match="non-monotonic"):
        _counts_from_inclusive_prefix((3, 2))


def test_deferred_receive_rows_compacts_capacity_and_updates_cached_handle(monkeypatch):
    ready = _SynchronousEvent()
    retirement = []
    clone = torch.Tensor.clone

    def track_clone(tensor, *args, **kwargs):
        retirement.append(tensor.dtype)
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", track_clone)
    recv_metadata = torch.arange(30, dtype=torch.int32).view(10, 3)
    handle = SimpleNamespace(recv_src_metadata=recv_metadata)
    deferred = _DeferredReceiveCounts(
        host_payload=torch.tensor([4, 4, 10, 7], dtype=torch.int32),
        ready=ready,
        handle=handle,
        expected_experts=3,
        progress_lane=SimpleNamespace(record_retirement=lambda: retirement.append("retired")),
    )
    recv_x = torch.arange(80, dtype=torch.bfloat16).view(10, 8)
    recv_idx = torch.arange(20, dtype=torch.long).view(10, 2)
    recv_w = torch.arange(20, dtype=torch.float32).view(10, 2)

    got_x, got_idx, got_w, counts = _resolve_deferred_receive_rows(recv_x, recv_idx, recv_w, deferred)

    assert ready.synchronized
    assert retirement == [torch.int32, torch.bfloat16, torch.int64, torch.float32, "retired"]
    assert counts == (4, 0, 6)
    assert got_x.shape == (7, 8)
    assert got_idx.shape == (7, 2)
    assert got_w.shape == (7, 2)
    assert torch.equal(got_x, recv_x[:7])
    assert got_x.data_ptr() != recv_x.data_ptr()
    assert got_idx.data_ptr() != recv_idx.data_ptr()
    assert got_w.data_ptr() != recv_w.data_ptr()
    assert torch.equal(handle.recv_src_metadata, torch.arange(21, dtype=torch.int32).view(7, 3))
    assert handle.recv_src_metadata.data_ptr() != recv_metadata.data_ptr()
    assert handle.num_recv_tokens == 7
    assert handle.num_recv_tokens_per_expert_list == [4, 0, 6]


@pytest.mark.parametrize(
    ("payload", "error"), [([1, 7], "arity"), ([7, 15, 7], "slot range"), ([0, 0, 11], "allocated receive slab")]
)
def test_deferred_receive_rows_rejects_bad_counts_before_mutating_handle(payload, error):
    metadata = torch.zeros((10, 3), dtype=torch.int32)
    handle = SimpleNamespace(recv_src_metadata=metadata)
    deferred = _DeferredReceiveCounts(
        host_payload=torch.tensor(payload, dtype=torch.int32),
        ready=_SynchronousEvent(),
        handle=handle,
        expected_experts=2,
    )
    with pytest.raises(RuntimeError, match=error):
        _resolve_deferred_receive_rows(
            torch.zeros((10, 4)),
            torch.zeros((10, 2), dtype=torch.long),
            torch.zeros((10, 2)),
            deferred,
        )
    assert handle.recv_src_metadata is metadata
    assert not hasattr(handle, "num_recv_tokens")
    assert not hasattr(handle, "num_recv_tokens_per_expert_list")


def test_deferred_receive_rows_rejects_mismatched_operand_rows():
    deferred = _DeferredReceiveCounts(
        host_payload=torch.tensor([1, 1], dtype=torch.int32),
        ready=_SynchronousEvent(),
        handle=SimpleNamespace(recv_src_metadata=torch.zeros((2, 3), dtype=torch.int32)),
        expected_experts=1,
    )
    with pytest.raises(RuntimeError, match="row counts"):
        _resolve_deferred_receive_rows(
            torch.zeros((2, 4)),
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((2, 1)),
            deferred,
        )


@pytest.mark.parametrize(
    ("scaleout_ranks", "input_rows", "weight_rows", "capturing"),
    [(1, 1, 1, False), (2, 1, 1, False), (1, 2, 1, False), (1, 1, 2, False), (1, 1, 1, True)],
)
def test_dispatch_queues_shared_work_after_staging_only_with_direct_device_counts(
    monkeypatch, scaleout_ranks, input_rows, weight_rows, capturing
):
    launches = []
    pending = object()
    handle = SimpleNamespace(num_recv_tokens_per_expert_list=[1])
    x = SimpleNamespace(
        is_cuda=True,
        device=torch.device("cuda", 0),
        dtype=torch.bfloat16,
        shape=(input_rows, 8),
        element_size=lambda: 2,
        is_contiguous=lambda: True,
    )
    indices = torch.zeros((1, 1), dtype=torch.long)
    weights = torch.ones((weight_rows, 1))

    class ElasticBuffer:
        num_scaleout_ranks = scaleout_ranks

        def capture(self):
            return object()

        def dispatch(
            self,
            input,
            *,
            previous_event,
            async_with_compute_stream,
            allocate_on_comm_stream,
            do_cpu_sync=None,
            **kwargs,
        ):
            launches.append(("dispatch", do_cpu_sync))
            return input, indices, weights, handle, object()

    def stage(actual_handle, event, *, expected_experts):
        assert actual_handle is handle
        assert expected_experts == 1
        launches.append("stage")
        return pending

    backend = SimpleNamespace(
        buffer=ElasticBuffer(),
        _arena=SimpleNamespace(capacity=256, padded_hidden=8, num_topk=1, group=SimpleNamespace(size=lambda: 1)),
        _d=SimpleNamespace(spans_domains=False, num_experts=1),
        _resolved_num_sms=14,
        _pad=lambda tensor: tensor,
        _slice=lambda tensor: tensor,
    )
    monkeypatch.delenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(nemotron_sonic_moe, "_stage_device_receive_counts", stage)

    *_, result, event, keepalive = nemotron_sonic_moe._deepep_dispatch_async(
        SimpleNamespace(_noop=False, backend=backend, ep_size=1),
        x,
        indices,
        weights,
        allow_async=True,
        on_captured=lambda: launches.append("shared"),
    )

    if scaleout_ranks == input_rows == weight_rows == 1 and not capturing:
        assert launches == [("dispatch", False), "stage", "shared"]
        assert result is pending
    else:
        assert launches == ["shared", ("dispatch", None)]
        assert result == (1,)


def test_device_count_credit_requires_a_bounded_arena_and_progress_lane(monkeypatch):
    class ElasticBuffer:
        num_scaleout_ranks = 1

        def capture(self):
            return object()

        def dispatch(
            self,
            _input,
            *,
            previous_event,
            async_with_compute_stream,
            allocate_on_comm_stream,
            do_cpu_sync=None,
            **_kwargs,
        ):
            return _input, None, None, None, None

    backend = SimpleNamespace(
        buffer=ElasticBuffer(),
        _arena=SimpleNamespace(
            capacity=1 << 20, padded_hidden=4096, num_topk=8, group=SimpleNamespace(size=lambda: 8)
        ),
        _resolved_num_sms=8,
        _d=SimpleNamespace(spans_domains=False, num_experts=64),
    )
    dispatcher = SimpleNamespace(_noop=False, backend=backend, ep_size=8)
    x = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(256, 4096),
        element_size=lambda: 2,
    )
    idx = torch.zeros((256, 8), dtype=torch.int32)
    weights = torch.ones((256, 8))
    monkeypatch.setenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    spec = nemotron_sonic_moe._inspect_buffer_async_spec(ElasticBuffer)

    assert nemotron_sonic_moe._resolve_device_count_experts(dispatcher, x, idx, weights, spec=spec) is None

    # The slab alone fits at this capacity, but not with the completion headroom.
    backend._arena.capacity = 1800
    assert nemotron_sonic_moe._resolve_device_count_experts(dispatcher, x, idx, weights, spec=spec) is None

    backend._arena.capacity = 256
    assert nemotron_sonic_moe._resolve_device_count_experts(dispatcher, x, idx, weights, spec=spec) == 8
    backend._resolved_num_sms = 1
    assert nemotron_sonic_moe._resolve_device_count_experts(dispatcher, x, idx, weights, spec=spec) is None


def test_device_count_is_disabled_before_cuda_geometry_when_flag_is_off(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", "0")

    class Buffer:
        num_scaleout_ranks = 1

    dispatcher = SimpleNamespace(_noop=False, backend=SimpleNamespace(buffer=Buffer()))
    spec = SimpleNamespace(can_async_dispatch=True, dispatch_has_cpu_sync=True, dispatch_has_alloc_comm=True)
    assert (
        nemotron_sonic_moe._resolve_device_count_experts(dispatcher, object(), object(), object(), spec=spec) is None
    )


def test_next_device_count_dispatch_waits_for_retirement_before_allocating(monkeypatch):
    calls = []

    class ElasticBuffer:
        num_scaleout_ranks = 1

        def capture(self):
            return object()

        def dispatch(
            self,
            value,
            *,
            previous_event,
            async_with_compute_stream,
            allocate_on_comm_stream,
            do_cpu_sync=None,
            **_kwargs,
        ):
            assert do_cpu_sync is False
            calls.append("dispatch")
            return value, indices, weights, handle, object()

    handle = SimpleNamespace(num_recv_tokens_per_expert_list=[1])
    indices = torch.zeros((1, 1), dtype=torch.long)
    weights = torch.ones((1, 1))
    device = torch.device("cuda", 0)
    x = SimpleNamespace(
        is_cuda=True,
        device=device,
        dtype=torch.bfloat16,
        shape=(1, 8),
        element_size=lambda: 2,
        is_contiguous=lambda: True,
    )
    backend = SimpleNamespace(
        buffer=ElasticBuffer(),
        _arena=SimpleNamespace(capacity=256, padded_hidden=8, num_topk=1, group=SimpleNamespace(size=lambda: 1)),
        _resolved_num_sms=14,
        _d=SimpleNamespace(spans_domains=False, num_experts=1),
        _pad=lambda value: value,
        _slice=lambda value: value,
    )
    dispatcher = SimpleNamespace(_noop=False, backend=backend, ep_size=1)
    retired = SimpleNamespace(query=lambda: False, synchronize=lambda: calls.append("retired"))
    lane = nemotron_sonic_moe._DeviceCountProgressLane(stream=None, retired=retired)
    monkeypatch.setitem(nemotron_sonic_moe._device_count_lanes, device, lane)
    monkeypatch.setenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        nemotron_sonic_moe, "_stage_device_receive_counts", lambda *_, **__: calls.append("stage") or object()
    )

    nemotron_sonic_moe._deepep_dispatch_async(
        dispatcher,
        x,
        indices,
        weights,
        allow_async=True,
    )

    assert calls == ["retired", "dispatch", "stage"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
