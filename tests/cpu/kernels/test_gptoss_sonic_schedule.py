"""CPU coverage of SonicMoE launch order and BF16 gradient accumulation."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from halo.kernels import gptoss_sonic_moe as sonic


@pytest.mark.parametrize(
    ("ep_size", "spans_domains", "dtype", "overlap"),
    [
        (8, False, torch.bfloat16, True),
        (2, False, torch.bfloat16, False),
        (8, True, torch.bfloat16, False),
        (8, None, torch.bfloat16, False),
        (8, False, torch.float32, False),
    ],
)
def test_wave_compute_moves_before_the_count_wait_without_changing_output(
    monkeypatch, ep_size, spans_domains, dtype, overlap
):
    steps = []

    def dispatch(x, idx, weights, *, keep_wire_width):
        steps.append("dispatch")
        return x, idx, weights, object(), (x.shape[0], 0)

    def dispatch_async(x, idx, weights, *, keep_wire_width, enqueue_before_wait=None):
        steps.append("capture")
        if enqueue_before_wait is not None:
            enqueue_before_wait()
        inputs = dispatch(x, idx, weights, keep_wire_width=keep_wire_width)
        event = SimpleNamespace(current_stream_wait=lambda **_: steps.append("wait"))
        return *inputs, event, ()

    def combine(out, weights, handle):
        steps.append("combine")
        return out

    @contextmanager
    def perf(phase):
        if phase == "ep.expert_compute":
            steps.append("compute")
        yield

    backend = SimpleNamespace(
        dispatch_forward=dispatch,
        dispatch_forward_async=dispatch_async,
        combine_forward=combine,
        combine_forward_async=lambda *args: (combine(*args), None, ()),
        combine_backward_async=None,
    )
    dispatcher = SimpleNamespace(backend=backend, needs_wire_pad=False, _ensure_buffer=lambda *_: None)
    if spans_domains is not None:
        dispatcher.spans_domains = spans_domains
    owner = SimpleNamespace(
        dispatcher=dispatcher,
        ep_size=ep_size,
        experts_per_rank=2,
        hidden_dim=8,
        _perf=perf,
        _require_recv_counts=tuple,
        _gptoss_alpha=1.702,
        _gptoss_limit=7.0,
    )
    generator = torch.Generator().manual_seed(19)
    x = torch.randn(4097, 8, dtype=dtype, generator=generator)
    idx = torch.zeros((x.shape[0], 1), dtype=torch.long)
    weights = torch.ones(idx.shape)
    w1 = torch.randn(2, 8, 12, dtype=dtype, generator=generator)
    w2 = torch.randn(2, 6, 8, dtype=dtype, generator=generator)
    args = (x, idx, weights, w1, w2, None, None, owner, dtype, "grouped_mm")
    monkeypatch.setenv("HALO_GPTOSS_TWO_WAVE_BWD", "1")
    monkeypatch.setenv("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS", "0")
    baseline = sonic.EPGptOssSonicDispatchComputeCombine.apply(*args)
    expected = ["dispatch", "capture", "dispatch", "compute", "wait", "combine", "compute", "combine"]
    if ep_size == 2:
        expected = ["dispatch", "compute", "combine"]
    assert steps == expected

    steps.clear()
    monkeypatch.delenv("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS")
    result = sonic.EPGptOssSonicDispatchComputeCombine.apply(*args)
    if overlap:
        expected[2:4] = ["compute", "dispatch"]
    assert steps == expected
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)


class _QuackInput(torch.Tensor):
    # Route CPU tensors through launch preparation without running a CUDA GEMM.
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_transposed_dw2_keeps_the_rounded_add_without_copy(monkeypatch, dtype):
    cfg = sonic._QuackTileConfig("test", 128, 192, 1, 1, True)
    mode = "quack_nmajor_dw2"
    plan = sonic._QuackBackendPlan(mode, None, cfg, dw2_nmajor=True)
    generator = torch.Generator().manual_seed(11)
    a = torch.randn(5, 8, dtype=dtype, generator=generator)
    b = torch.randn(5, 16, dtype=dtype, generator=generator)
    cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    first_wave = torch.randn(3, 16, 8, dtype=dtype, generator=generator)
    copies = []

    def run_quack(cfg, a, b, out, *, cu_seqlens_k, **kwargs):
        for expert, (start, end) in enumerate(zip(cu_seqlens_k[:-1], cu_seqlens_k[1:], strict=True)):
            if start != end:
                out[expert].copy_(a[:, start:end] @ b[start:end])

    contiguous = torch.Tensor.contiguous

    def track_contiguous(tensor, *args, **kwargs):
        if tensor.shape == first_wave.shape and not tensor.is_contiguous():
            copies.append(tensor.shape)
        return contiguous(tensor, *args, **kwargs)

    monkeypatch.setattr(sonic, "_load_quack_direct", lambda: (object(), object()))
    monkeypatch.setattr(sonic, "_quack_direct_checked", False)
    monkeypatch.setattr(sonic, "_run_quack_direct_cached", run_quack)
    monkeypatch.setattr(torch.Tensor, "contiguous", track_contiguous)

    def run(accum):
        return sonic.sonic_varlen_k_gemm(
            a.T.as_subclass(_QuackInput),
            b,
            cu[1:],
            cu,
            A_idx_i32=None,
            transpose_out=True,
            has_empty_expert=True,
            empty_experts=(1,),
            mode=mode,
            accum_into=accum,
            plan=plan,
            op_kind="dw2",
        )

    monkeypatch.setenv("HALO_GPTOSS_DW2_STRIDED_ADD", "0")
    baseline = run(first_wave.clone())
    assert len(copies) == 1
    copies.clear()
    monkeypatch.delenv("HALO_GPTOSS_DW2_STRIDED_ADD")
    accum = first_wave.clone()
    assert run(accum) is accum
    assert len(copies) == (0 if dtype is torch.bfloat16 else 1)
    torch.testing.assert_close(accum, baseline, rtol=0, atol=0)
    assert torch.equal(accum[1], first_wave[1])
