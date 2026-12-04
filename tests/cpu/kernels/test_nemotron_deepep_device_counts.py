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


def test_deferred_receive_rows_compacts_capacity_and_updates_cached_handle():
    ready = _SynchronousEvent()
    recv_metadata = torch.arange(30, dtype=torch.int32).view(10, 3)
    handle = SimpleNamespace(recv_src_metadata=recv_metadata)
    deferred = _DeferredReceiveCounts(
        host_payload=torch.tensor([4, 4, 10, 7], dtype=torch.int32),
        ready=ready,
        handle=handle,
    )
    recv_x = torch.arange(80, dtype=torch.bfloat16).view(10, 8)
    recv_idx = torch.arange(20, dtype=torch.long).view(10, 2)
    recv_w = torch.arange(20, dtype=torch.float32).view(10, 2)

    got_x, got_idx, got_w, counts = _resolve_deferred_receive_rows(recv_x, recv_idx, recv_w, deferred)

    assert ready.synchronized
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


@pytest.mark.parametrize("scaleout_ranks", (1, 2))
def test_dispatch_queues_shared_work_after_staging_only_with_direct_device_counts(monkeypatch, scaleout_ranks):
    launches = []
    pending = object()
    handle = SimpleNamespace(num_recv_tokens_per_expert_list=[1])
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, is_contiguous=lambda: True)
    indices = torch.zeros((1, 1), dtype=torch.long)
    weights = torch.ones((1, 1))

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

    def stage(actual_handle, event):
        assert actual_handle is handle
        launches.append("stage")
        return pending

    backend = SimpleNamespace(
        buffer=ElasticBuffer(),
        _arena=SimpleNamespace(capacity=256),
        _d=SimpleNamespace(spans_domains=False, num_experts=1),
        _resolved_num_sms=14,
        _pad=lambda tensor: tensor,
        _slice=lambda tensor: tensor,
    )
    monkeypatch.setenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(nemotron_sonic_moe, "_stage_device_receive_counts", stage)

    *_, result, event, keepalive = nemotron_sonic_moe._deepep_dispatch_async(
        SimpleNamespace(_noop=False, backend=backend),
        x,
        indices,
        weights,
        allow_async=True,
        on_captured=lambda: launches.append("shared"),
    )

    if scaleout_ranks == 1:
        assert launches == [("dispatch", False), "stage", "shared"]
        assert result is pending
    else:
        assert launches == ["shared", ("dispatch", None)]
        assert result == (1,)
