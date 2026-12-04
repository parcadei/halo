"""Gemma 4 dispatch ordering and capability agreement, without a CUDA device."""

import os
from types import SimpleNamespace

import pytest
import torch

from halo.kernels import gemma4_sonic_moe as sonic


class _ElasticBuffer:
    def __init__(self, calls, handle):
        self.calls = calls
        self.handle = handle

    def capture(self):
        self.calls.append("record producers")
        return object()

    def dispatch(
        self,
        x,
        *,
        previous_event,
        async_with_compute_stream,
        allocate_on_comm_stream,
        do_cpu_sync=None,
        do_expand=False,
        **kwargs,
    ):
        assert previous_event is not None and async_with_compute_stream and allocate_on_comm_stream
        assert not do_expand
        self.calls.append("dispatch and poll" if do_cpu_sync is None else "dispatch without poll")
        return x, kwargs["topk_idx"], kwargs["topk_weights"], self.handle, object()

    def combine(self, x, *, previous_event, async_with_compute_stream, allocate_on_comm_stream):
        raise AssertionError("the dispatch should not combine")


class _Group:
    pass


def _dispatcher(buffer):
    return SimpleNamespace(
        _noop=False,
        ep_size=2,
        spans_domains=False,
        dispatch_group=_Group(),
        backend=SimpleNamespace(
            buffer=buffer,
            _d=SimpleNamespace(num_experts=4),
            _arena=SimpleNamespace(capacity=256),
            _resolved_num_sms=8,
            _needs_pad=False,
            _pad=lambda x: x,
            _slice=lambda x: x,
        ),
    )


@pytest.mark.parametrize(
    ("early_dense", "device_counts", "order"),
    [
        ("1", False, ["record producers", "dense", "dispatch and poll"]),
        ("0", False, ["record producers", "dispatch and poll", "dense"]),
        ("1", True, ["record producers", "dispatch without poll", "dense"]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_prefix_dispatch_order(monkeypatch, early_dense, device_counts, order, dtype):
    monkeypatch.setenv("HALO_GEMMA4_DENSE_BEFORE_COUNTS", early_dense)
    monkeypatch.setattr(sonic, "_deepep_topk_idx_dtype_cached", lambda: None)
    monkeypatch.setattr(sonic, "_deepep_num_qps", lambda: 0)
    calls = []

    class Handle:
        @property
        def num_recv_tokens_per_expert_list(self):
            assert not device_counts
            return [2, 0]

    handle = Handle()
    dispatcher = _dispatcher(_ElasticBuffer(calls, handle))
    x = torch.tensor([[0.25, -0.75], [0.5, 0.0]], dtype=dtype)
    expert_ids = torch.zeros((2, 1), dtype=torch.long)
    scores = torch.ones((2, 1))
    dense_weight = torch.tensor([[0.5, 0.25], [-0.5, 1.0]], dtype=dtype)
    output = torch.empty_like(x)

    def dense_head():
        calls.append("dense")
        torch.mm(x, dense_weight.T, out=output)

    recv_x, recv_ids, recv_scores, recv_handle, counts, _, _ = sonic._deepep_dispatch_async(
        dispatcher, x, expert_ids, scores, allow_async=True, dense_head=dense_head, device_counts=device_counts
    )

    assert calls == order
    assert torch.equal(output, x @ dense_weight.T)
    assert recv_x is x and recv_ids is expert_ids and recv_scores is scores and recv_handle is handle
    assert counts == (None if device_counts else (2, 0))


@pytest.mark.parametrize(("local_ready", "peer_ready"), [(False, True), (True, False), (True, True)])
def test_device_count_admission_is_rank_uniform_and_cached(monkeypatch, local_ready, peer_ready):
    x = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda", 0), dtype=torch.bfloat16, shape=(3, 16), element_size=lambda: 2
    )
    key = (0, x.dtype, 16, 32, 2, 2)
    dispatcher = _dispatcher(_ElasticBuffer([], object()))
    votes = []
    original_tensor = torch.tensor
    monkeypatch.setattr(sonic, "_warmed_device_count_keys", {key} if local_ready else set())
    monkeypatch.setattr(sonic.torch, "tensor", lambda data, *, dtype, device: original_tensor(data, dtype=dtype))

    def allreduce(tensors):
        [veto] = tensors
        votes.append(veto.item())
        veto.add_(int(not peer_ready))
        return SimpleNamespace(wait=lambda: None)

    dispatcher.dispatch_group.allreduce = allreduce
    for _ in range(2):
        assert sonic._agree_device_counts(dispatcher, x, 2, 32, 2, allow_async=True) is (local_ready and peer_ready)
    assert votes == [int(not local_ready)]
    dispatcher.backend._arena.capacity *= 10000
    assert not sonic._agree_device_counts(dispatcher, x, 2, 32, 2, allow_async=True)
    assert votes == [int(not local_ready)]


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires the Triton CPU interpreter")
@pytest.mark.parametrize("real_rows", [0, 257, 536])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_device_count_route_is_exact_with_poisoned_capacity_tail(monkeypatch, real_rows, dtype):
    capacity, local_experts = 536, 4
    experts = torch.tensor([2, 0, 2]).repeat(capacity, 1)
    experts[real_rows:] = torch.tensor([3, 1, 0])
    scores = torch.tensor([0.25, 0.5, 0.125]).repeat(capacity, 1)
    counts = (real_rows, 0, real_rows * 2, 0)
    reference = sonic._sort_routing(experts[:real_rows], scores[:real_rows], local_experts, counts)
    ends = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    rows = torch.tensor([real_rows], dtype=torch.int32)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))

    def sort(e, w, **kwargs):
        return sonic._sort_routing_gemma4(
            e, w, local_experts, need_cu=True, need_lpt=True, need_tok_i32=True, need_tok_i64=False, **kwargs
        )

    _, token_idx, weights, expert_ids, offsets, cu, lpt, inverse = sort(experts, scores, receive_prefixes=(rows, ends))
    assignments = sum(counts)
    torch.testing.assert_close(token_idx[:assignments].long(), reference[0])
    torch.testing.assert_close(weights[:assignments], reference[1])
    torch.testing.assert_close(expert_ids[:assignments].long(), reference[2])
    torch.testing.assert_close(offsets, reference[3])
    torch.testing.assert_close(cu[1:], offsets)
    assert lpt.tolist() == ([2, 0, 1, 3] if real_rows else [0, 1, 2, 3])
    exact_inverse = torch.where(reference[4] == assignments, experts.numel(), reference[4])
    torch.testing.assert_close(inverse[:real_rows].long(), exact_inverse)
    assert (inverse[real_rows:] == experts.numel()).all()

    src = torch.full((experts.numel(), 8), float("nan"), dtype=dtype)
    src[:assignments] = (torch.arange(assignments, dtype=dtype) % 11).unsqueeze(1)
    mixed = sonic._sonic_gather_reduce(src, inverse, weights)
    exact = sonic._sonic_gather_reduce(src[:assignments], reference[4], reference[1])
    torch.testing.assert_close(mixed[:real_rows], exact, atol=0, rtol=0)
    assert (mixed[real_rows:] == 0).all()

    ds = src[:, 0].float().contiguous()
    scattered = sonic._scatter_weights_bwd(ds, experts, inverse, expert_ids, local_experts, valid_rows=rows)
    exact_scattered = sonic._scatter_weights_bwd(
        ds[:assignments], experts[:real_rows], reference[4], reference[2], local_experts
    )
    torch.testing.assert_close(scattered[:real_rows], exact_scattered, atol=0, rtol=0)
    assert (scattered[real_rows:] == 0).all()
