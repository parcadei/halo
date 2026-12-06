"""Gemma 4 dispatch ordering and capability agreement, without a CUDA device."""

import contextlib
import os
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.kernels import gemma4_quack_epilogue as epilogue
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
        self.capacity_seen = kwargs["num_max_tokens_per_rank"]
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
        dispatcher,
        x,
        expert_ids,
        scores,
        allow_async=True,
        dense_head=dense_head,
        device_counts=device_counts,
        bounded_rows=128 if device_counts else 0,
    )

    assert calls == order
    assert dispatcher.backend.buffer.capacity_seen == (128 if device_counts else dispatcher.backend._arena.capacity)
    assert torch.equal(output, x @ dense_weight.T)
    assert recv_x is x and recv_ids is expert_ids and recv_scores is scores and recv_handle is handle
    assert counts == (None if device_counts else (2, 0))


@pytest.mark.parametrize("minor", [0, 3])
def test_blackwell_skips_hopper_quack_probes(monkeypatch, minor):
    device = torch.device("cuda", 0)
    dtype = torch.bfloat16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, minor))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sonic, "sonic_quack_enabled", lambda: True)
    monkeypatch.setattr(sonic, "_quack_caps_cache", {})
    monkeypatch.setattr(sonic, "_quack_config_override", lambda: "128x192_pp")
    monkeypatch.setattr(epilogue, "_QUACK_EPI_AVAILABLE", True)
    monkeypatch.setattr(epilogue, "gemma4_quack_epilogue_enabled", lambda: True)
    monkeypatch.setattr(epilogue, "_EPILOGUE_BUNDLE_CACHE", {})

    calls = []

    def unexpected_probe(*args, **kwargs):
        calls.append("Hopper probe")
        raise AssertionError("Blackwell must not reach a Hopper probe")

    monkeypatch.setattr(sonic, "_load_quack_direct", unexpected_probe)
    monkeypatch.setattr(sonic, "_verify_quack_direct_varlen_m", unexpected_probe)
    monkeypatch.setattr(epilogue, "_build_and_probe_fwd_split_op", unexpected_probe)
    caps = sonic._get_quack_caps(device, dtype)
    assert caps is sonic._DISABLED_QUACK_CAPS
    assert not calls  # The capability resolver catches probe exceptions.
    assert sonic._select_quack_direct_caps(device, dtype, (None, None)) is sonic._DISABLED_QUACK_CAPS
    assert epilogue.resolve_gemma4_quack_epilogue(device, dtype, num_experts=2, hidden=16, intermediate=32) is None

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    grouped_mm_output = torch.empty((2, 4), dtype=dtype)
    monkeypatch.setattr(sonic.F, "grouped_mm", lambda a, b, *, offs: grouped_mm_output)
    assert (
        sonic._varlen_m_gemm(
            torch.empty((2, 4), dtype=dtype),
            torch.empty((1, 4, 4), dtype=dtype),
            torch.tensor([2], dtype=torch.int32),
            None,
            None,
            caps,
        )
        is grouped_mm_output
    )


@pytest.fixture
def dispatch_candidate(monkeypatch):
    x = torch.zeros((3, 16), dtype=torch.bfloat16)
    w1 = torch.empty((2, 16, 64), dtype=x.dtype)
    w2 = torch.empty((2, 32, 16), dtype=x.dtype)
    dispatcher = _dispatcher(_ElasticBuffer([], object()))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(sonic, "_warmed_device_count_keys", {(None, x.dtype, 16, 32, 2, 2)})
    monkeypatch.setattr(sonic, "_supports_device_count_math", lambda _: True)
    monkeypatch.setattr(sonic, "_deepep_num_qps", lambda: 0)
    return dispatcher, x, w1, w2


@pytest.mark.parametrize("change", ["async", "capture", "backend", "capacity", "math", "peer_veto"])
def test_device_count_admission_rechecks_every_rank(monkeypatch, dispatch_candidate, change):
    dispatcher, x, w1, w2 = dispatch_candidate
    votes = []

    def allreduce(tensors, options):
        assert options.reduceOp == torch.distributed.ReduceOp.MAX
        [vote] = tensors
        votes.append(vote.clone())
        if len(votes) > 1:
            peer_vote = torch.zeros_like(vote) if change == "peer_veto" else votes[0]
            vote.copy_(torch.maximum(vote, peer_vote))
        return SimpleNamespace(wait=lambda: None)

    def agree(allow_async=True):
        return sonic._agree_device_counts(
            dispatcher,
            x,
            2,
            w1,
            w2,
            2,
            sonic._DISABLED_QUACK_CAPS,
            allow_async=allow_async,
            allow_bounded=False,
        )

    dispatcher.dispatch_group.allreduce = allreduce
    assert agree() == (True, None)
    if change == "backend":
        dispatcher.backend = None
    elif change == "capacity":
        dispatcher.backend._arena.capacity += 1
    elif change == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif change == "math":
        monkeypatch.setattr(sonic, "_supports_device_count_math", lambda _: False)
    assert agree(allow_async=change != "async") == (False, None)
    assert len(votes) == 2


@pytest.mark.parametrize(("enabled", "allow_bounded"), [(False, True), (True, False), (True, True)])
def test_fixed_cell_transport_warmup_requires_admission(monkeypatch, dispatch_candidate, enabled, allow_bounded):
    dispatcher, x, w1, w2 = dispatch_candidate
    dispatcher.backend._arena.capacity = 1024
    dispatcher.backend.buffer.get_comm_stream = lambda: None
    monkeypatch.setenv("HALO_GEMMA4_DEVICE_RECV_COUNTS", str(int(enabled)))
    monkeypatch.setattr(sonic, "_MAX_DEVICE_COUNT_SAVE_BYTES", 1)
    votes = []

    def allreduce(tensors, options=None):
        votes.append(tensors[0].clone())
        return SimpleNamespace(wait=lambda: None)

    dispatcher.dispatch_group.allreduce = allreduce

    class DispatchReached(Exception):
        pass

    def dispatch(*args, device_counts, **kwargs):
        assert not device_counts
        raise DispatchReached("host counts")

    def warm(*args):
        raise DispatchReached("fixed cells")

    monkeypatch.setattr(sonic, "_deepep_dispatch_async", dispatch)
    monkeypatch.setattr(sonic, "_warm_device_count_transport", warm)
    dense_weight = torch.ones((16, 16), dtype=x.dtype)
    ids = torch.zeros((3, 2), dtype=torch.long)
    expected = "fixed cells" if enabled and allow_bounded else "host counts"
    with pytest.raises(DispatchReached, match=expected):
        sonic._Gemma4ParallelFFNFunction.forward(
            None,
            x,
            x,
            ids,
            ids.float(),
            dense_weight,
            dense_weight,
            dense_weight,
            w1,
            w2,
            dispatcher,
            2,
            True,
            None,
            allow_bounded=allow_bounded,
        )
    assert len(votes) == int(enabled)


def test_device_count_ep8_waves_fit_both_credits():
    # The bulk save is 880 MiB; even halving the layer would exceed the old guard.
    waves = sonic._resolve_device_count_waves(4096, 8, 2816, 704, 8, 16)
    assert waves == (range(0, 2048, 256), range(2048, 4096, 256))
    assert sonic._resolve_device_count_waves(4096, 2, 2816, 704, 8, 64) is None
    assert sonic._resolve_device_count_waves(4096, 8, 8192, 8192, 8, 16) is None
    assert sonic._resolve_device_count_waves(4096, 8, 2816, 704, 17, 16) is None


@pytest.mark.parametrize("local_rows", [0, 5, 7])
def test_bounded_forward_retires_every_cell_and_preserves_live_rows(monkeypatch, local_rows):
    calls = []
    caller = SimpleNamespace(wait_stream=lambda stream: calls.append("caller waits"))
    comm = SimpleNamespace(wait_stream=lambda stream: calls.append("comm waits"))
    monkeypatch.setattr(sonic.torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(sonic.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    handle = SimpleNamespace(
        psum_num_recv_tokens_per_scaleup_rank=torch.zeros(2, dtype=torch.int32),
        psum_num_recv_tokens_per_expert=torch.zeros(1, dtype=torch.int32),
    )
    buffer = SimpleNamespace(get_comm_stream=lambda: comm)
    dispatcher = SimpleNamespace(backend=SimpleNamespace(buffer=buffer))
    caps = sonic._DISABLED_QUACK_CAPS
    x = (torch.arange(local_rows * 2, dtype=torch.bfloat16) / 10).view(local_rows, 2)
    indices = torch.zeros((local_rows, 1), dtype=torch.long)
    weights = torch.full((local_rows, 1), 0.75)
    w1 = torch.tensor([[[0.25, 1.0], [0.25, 1.0]]], dtype=x.dtype)
    w2 = torch.tensor([[[0.5, -0.5]]], dtype=x.dtype)

    def dispatch(_dispatcher, tokens, expert_ids, scores, *, allow_async, device_counts, bounded_rows):
        assert allow_async and device_counts and bounded_rows == tokens.shape[0] == 2
        valid = expert_ids[:, 0] >= 0
        assert not scores[~valid].any()
        rows = int(valid.sum())
        handle.psum_num_recv_tokens_per_scaleup_rank[-1] = rows
        handle.psum_num_recv_tokens_per_expert[0] = rows
        calls.append(("dispatch", rows))
        return tokens, expert_ids, scores, handle, None, None, ()

    def sort(expert_ids, scores, experts, *, receive_prefixes, **kwargs):
        assert not kwargs["use_scratch"]
        rows, ends = receive_prefixes
        assert rows.item() == ends.item()
        sorted_rows, sorted_scores, sorted_ids, offs, inverse = sonic._sort_routing(
            expert_ids, scores, experts, (ends.item(),)
        )
        return None, sorted_rows.int(), sorted_scores, sorted_ids, offs, None, None, inverse

    def combine(_dispatcher, output, scores, ticket, *, allow_async):
        assert ticket is handle and allow_async
        assert calls[-1][0] == "dispatch"
        calls.append("complete")
        return output, None, ()

    expected = sonic.gemma4_sonic_moe_local(x, indices, weights, w1, w2)
    monkeypatch.setattr(sonic, "_deepep_dispatch_async", dispatch)
    monkeypatch.setattr(sonic, "_sort_routing_gemma4", sort)
    monkeypatch.setattr(sonic, "_deepep_combine_async", combine)
    with torch.no_grad():
        actual = sonic._run_bounded_device_count_forward(
            dispatcher, x, indices, weights, w1, w2, caps, 1, (range(0, 4, 2), range(4, 8, 2))
        )
    assert torch.equal(actual, expected)
    expected_calls = ["comm waits"]
    for start in range(0, 8, 2):
        expected_calls += [("dispatch", min(2, max(0, local_rows - start))), "complete"]
    assert calls == [*expected_calls, "caller waits"]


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


def test_device_count_epoch_cache_hits_and_invalidates_on_generation_bump(monkeypatch, dispatch_candidate):
    dispatcher, x, w1, w2 = dispatch_candidate
    monkeypatch.setattr(sonic, "_device_count_epoch_cache", {})
    monkeypatch.setattr(sonic, "_deepep_capacity_generation", lambda: capacity_scope.generation)
    monkeypatch.setattr(capacity_scope, "generation", 1)
    votes = []
    peer_veto = False

    def allreduce(tensors, options):
        assert options.reduceOp == torch.distributed.ReduceOp.MAX
        [vote] = tensors
        votes.append(vote.clone())
        if peer_veto:
            vote.copy_(torch.maximum(vote, torch.zeros_like(vote)))
        return SimpleNamespace(wait=lambda: None)

    dispatcher.dispatch_group.allreduce = allreduce

    def agree():
        return sonic._agree_device_counts(
            dispatcher,
            x,
            2,
            w1,
            w2,
            2,
            sonic._DISABLED_QUACK_CAPS,
            allow_async=True,
            allow_bounded=False,
        )

    # 60 layers within generation 1 execute only 1 collective allreduce.
    for _ in range(60):
        assert agree() == (True, None)
    assert len(votes) == 1
    assert len(sonic._device_count_epoch_cache) == 1
    assert all(k[1] == 1 for k in sonic._device_count_epoch_cache)

    # Bumping generation cleanly invalidates generation-1 entries and re-votes once.
    peer_veto = True
    monkeypatch.setattr(capacity_scope, "generation", 2)
    assert agree() == (False, None)
    assert agree() == (False, None)
    assert len(votes) == 2
    assert len(sonic._device_count_epoch_cache) == 1
    assert all(k[1] == 2 for k in sonic._device_count_epoch_cache)


def test_bounded_forward_overlap_runs_on_caller_stream_before_sync(monkeypatch):
    events = []
    active_stream = ["caller"]
    caller = SimpleNamespace(wait_stream=lambda stream: events.append(("caller waits", active_stream[0])))
    comm = SimpleNamespace(wait_stream=lambda stream: events.append(("comm waits", active_stream[0])))

    @contextlib.contextmanager
    def fake_stream(stream):
        prev = active_stream[0]
        active_stream[0] = "comm" if stream is comm else "other"
        events.append(("enter", active_stream[0]))
        try:
            yield
        finally:
            events.append(("exit", active_stream[0]))
            active_stream[0] = prev

    monkeypatch.setattr(sonic.torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(sonic.torch.cuda, "stream", fake_stream)
    buffer = SimpleNamespace(get_comm_stream=lambda: comm)
    dispatcher = SimpleNamespace(backend=SimpleNamespace(buffer=buffer))

    def fake_cell(_dispatcher, x_cell, _idx, _w, _w1, _w2, _caps, _e, out_cell, *, cell_rows):
        events.append(("cell", active_stream[0], cell_rows))
        out_cell.copy_(x_cell)

    monkeypatch.setattr(sonic, "_run_device_count_cell", fake_cell)

    x = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
    indices = torch.zeros((4, 1), dtype=torch.long)
    weights = torch.ones((4, 1))
    w1 = torch.ones((1, 2, 2), dtype=x.dtype)
    w2 = torch.ones((1, 1, 2), dtype=x.dtype)

    def overlap():
        events.append(("dense_head", active_stream[0]))
        events.append(("dense_tail", active_stream[0]))

    out = sonic._run_bounded_device_count_forward(
        dispatcher,
        x,
        indices,
        weights,
        w1,
        w2,
        sonic._DISABLED_QUACK_CAPS,
        1,
        (range(0, 2, 2), range(2, 4, 2)),
        overlap_fn=overlap,
    )
    assert torch.equal(out, x)
    assert events == [
        ("comm waits", "caller"),
        ("enter", "comm"),
        ("cell", "comm", 2),
        ("cell", "comm", 2),
        ("exit", "comm"),
        ("dense_head", "caller"),
        ("dense_tail", "caller"),
        ("caller waits", "caller"),
    ]


def test_deepep_comm_num_sms_override(monkeypatch):
    backend = SimpleNamespace(_resolved_num_sms=24)
    monkeypatch.delenv("HALO_DEEPEP_NUM_SMS", raising=False)
    assert sonic._deepep_comm_num_sms(backend) == 24
    monkeypatch.setenv("HALO_DEEPEP_NUM_SMS", "0")
    assert sonic._deepep_comm_num_sms(backend) == 24
    monkeypatch.setenv("HALO_DEEPEP_NUM_SMS", "8")
    assert sonic._deepep_comm_num_sms(backend) == 8
    monkeypatch.setenv("HALO_DEEPEP_NUM_SMS", "40")
    assert sonic._deepep_comm_num_sms(backend) == 24


def test_small_m_quack_presets_and_bucketed_dispatch(monkeypatch):
    for name, tile_n, tma in (
        ("64x128_1wg_c11", 128, False),
        ("64x176_1wg_c11", 176, False),
        ("64x176_1wg_c11_tma", 176, True),
        ("64x192_1wg_c11", 192, False),
        ("64x256_1wg_c11", 256, False),
    ):
        cfg = sonic._SM90_QUACK_BY_NAME[name]
        assert cfg in sonic._SM90_QUACK_GATHER_CANDIDATES
        assert (cfg.tile_m, cfg.tile_n, cfg.cluster_m, cfg.cluster_n, cfg.use_tma_gather) == (64, tile_n, 1, 1, tma)

    large_cfg = sonic._SM90_QUACK_BY_NAME["128x176_pp_c21"]
    small_cfg = sonic._SM90_QUACK_BY_NAME["64x176_1wg_c11"]
    caps = sonic._QuackCaps(
        direct_fns=(lambda *a, **k: None, lambda *a, **k: None),
        varlen_m_ok=True,
        varlen_m_gather_a_ok=True,
        cfg_fc1=large_cfg,
        cfg_fc2=large_cfg,
        cfg_dx2=large_cfg,
        cfg_dx1=large_cfg,
        cfg_fc1_small_m=small_cfg,
        cfg_fc2_small_m=small_cfg,
        cfg_dx2_small_m=small_cfg,
        cfg_dx1_small_m=None,
        mode_fc1="gather",
        mode_dx2="gather",
    )

    # Boundary check: total_m <= 64 * E_local -> small_cfg; total_m > 64 * E_local -> large_cfg.
    assert sonic._select_varlen_m_cfg(caps, "fc1", total_m=256, num_experts=4) == (True, small_cfg)
    assert sonic._select_varlen_m_cfg(caps, "fc1", total_m=257, num_experts=4) == (True, large_cfg)
    assert sonic._select_varlen_m_cfg(caps, "fc2", total_m=128, num_experts=4) == (True, small_cfg)
    assert sonic._select_varlen_m_cfg(caps, "dx1", total_m=64, num_experts=4) == (True, large_cfg)

    seen_cfgs = []

    def fake_call_quack_m(*args, config, **kwargs):
        seen_cfgs.append(config)
        return torch.empty((1, 4), dtype=torch.bfloat16)

    monkeypatch.setattr(sonic, "_call_quack_m", fake_call_quack_m)
    offs = torch.tensor([32, 64, 96, 128], dtype=torch.int32)
    cu = torch.tensor([0, 32, 64, 96, 128], dtype=torch.int32)
    w = torch.empty((4, 4, 4), dtype=torch.bfloat16)

    # Gather op at small M (total_m = 256 == 64 * 4) -> small_cfg; at 257 -> large_cfg.
    sonic._varlen_m_gemm(
        torch.empty((16, 4), dtype=torch.bfloat16),
        w,
        offs,
        cu,
        None,
        caps,
        sorted_token_idx_i32=torch.zeros(256, dtype=torch.int32),
        op_kind="fc1",
    )
    sonic._varlen_m_gemm(
        torch.empty((16, 4), dtype=torch.bfloat16),
        w,
        offs,
        cu,
        None,
        caps,
        sorted_token_idx_i32=torch.zeros(257, dtype=torch.int32),
        op_kind="fc1",
    )
    # Plain op at small M (total_m = 256 == 64 * 4) -> small_cfg; at 257 -> large_cfg.
    sonic._varlen_m_gemm(torch.empty((256, 4), dtype=torch.bfloat16), w, offs, cu, None, caps, op_kind="fc2")
    sonic._varlen_m_gemm(torch.empty((257, 4), dtype=torch.bfloat16), w, offs, cu, None, caps, op_kind="fc2")
    assert seen_cfgs == [small_cfg, large_cfg, small_cfg, large_cfg]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
