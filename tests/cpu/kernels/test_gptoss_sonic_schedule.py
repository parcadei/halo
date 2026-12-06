"""CPU coverage of SonicMoE backend selection, warmup, launch order and BF16 gradient accumulation."""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("triton")

from halo.distributed.expert_parallel.families import gptoss_sonic_moe as sonic


@pytest.mark.parametrize(("width", "aligned"), [(2880, True), (2876, False)])
def test_interleaved_glu_masks_require_aligned_output_width(monkeypatch, width, aligned):
    launch = MagicMock()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(sonic, "triton_pdl_enabled", lambda _: False)
    monkeypatch.setattr(sonic, "_gptoss_glu_bias_fwd_interleaved_kernel", launch)

    gate_up = torch.empty((2, 2 * width), dtype=torch.bfloat16)
    out = torch.empty((2, width), dtype=torch.bfloat16)
    eids = torch.zeros(2, dtype=torch.long)
    assert sonic._sonic_glu_bias_fwd(gate_up, None, eids, 1.702, 7.0, True, out=out, interleaved=True) is out
    assert launch.__getitem__.return_value.call_args.kwargs["ALIGNED_WIDTH"] is aligned


@pytest.mark.parametrize("minor", [0, 3])
@pytest.mark.parametrize("config_raises", [False, True], ids=["missing-config", "raising-config"])
def test_blackwell_falls_back_before_constructing_a_quack_probe(monkeypatch, minor, config_raises):
    config = ModuleType("quack.gemm_config")
    if config_raises:

        def default_config(device):
            raise RuntimeError(f"No QuACK tile for {device}")

        config.default_config = default_config
    monkeypatch.setitem(sys.modules, "quack.gemm_config", config)
    monkeypatch.setenv("HALO_GPTOSS_QUACK", "1")
    monkeypatch.setenv("HALO_GPTOSS_QUACK_CONFIG", "auto")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, minor))
    monkeypatch.setattr(sonic, "_quack_mode_cache", {})
    monkeypatch.setattr(sonic, "_quack_plan_cache", {})
    monkeypatch.setattr(sonic, "_load_quack_direct", lambda: (object(), object()))

    def unexpected_runner(cfg, **kwargs):
        pytest.fail(f"Constructed a QuACK probe with {cfg.name} on SM10{minor}")

    monkeypatch.setattr(sonic, "_make_direct_quack_runner", unexpected_runner)
    assert sonic.resolve_quack_mode(torch.device("cuda:0"), torch.bfloat16) == "grouped_mm"


def test_sonic_warmup_with_zero_tokens_builds_indexable_maps(monkeypatch):
    def cpu_factory(factory):
        def allocate(*args, device, **kwargs):
            return factory(*args, device="cpu", **kwargs)

        return allocate

    def expert_forward(recv_x, sw, w1, w2, b1, b2, token_idx, eids, offs, inv_map, *args):
        assert inv_map.shape == (recv_x.shape[0], 2)
        assert inv_map[0, 0].item() == 0
        return recv_x[token_idx].sum() + sw.sum() + w1.sum() + w2.sum()

    for name in ("zeros", "arange", "full"):
        monkeypatch.setattr(torch, name, cpu_factory(getattr(torch, name)))
    monkeypatch.setattr(sonic, "resolve_quack_mode", lambda *args, **kwargs: "grouped_mm")
    monkeypatch.setattr(sonic, "sort_routing_by_expert_sonic", lambda *args: None)
    monkeypatch.setattr(sonic, "triton", None)
    monkeypatch.setattr(sonic.GptOssSonicExpertFFN, "apply", expert_forward)

    assert (
        sonic.warm_gptoss_sonic_kernels(
            num_tokens=0,
            num_experts=2,
            hidden=8,
            wire_hidden=8,
            intermediate=4,
            top_k=2,
            has_gate_up_bias=False,
            has_down_bias=False,
            alpha=1.702,
            limit=7.0,
            device=torch.device("cuda:0"),
            dtype=torch.bfloat16,
        )
        == "grouped_mm"
    )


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
    monkeypatch.delenv("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS", raising=False)
    baseline = sonic.EPGptOssSonicDispatchComputeCombine.apply(*args)
    expected = ["dispatch", "capture", "dispatch", "compute", "wait", "combine", "compute", "combine"]
    if ep_size == 2:
        expected = ["dispatch", "compute", "combine"]
    assert steps == expected

    steps.clear()
    monkeypatch.setenv("HALO_GPTOSS_EP8_COMPUTE_BEFORE_COUNTS", "1")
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

    monkeypatch.delenv("HALO_GPTOSS_DW2_STRIDED_ADD", raising=False)
    baseline = run(first_wave.clone())
    assert len(copies) == 1
    copies.clear()
    monkeypatch.setenv("HALO_GPTOSS_DW2_STRIDED_ADD", "1")
    accum = first_wave.clone()
    assert run(accum) is accum
    assert len(copies) == (0 if dtype is torch.bfloat16 else 1)
    torch.testing.assert_close(accum, baseline, rtol=0, atol=0)
    assert torch.equal(accum[1], first_wave[1])


def test_small_m_quack_presets_and_zero_sync_bucket_dispatch(monkeypatch):
    for name, tile_m, tile_n, pingpong in (
        ("64x192_1wg_c11", 64, 192, False),
        ("64x160_1wg_c11", 64, 160, False),
        ("64x128_1wg_c11", 64, 128, False),
        ("128x192_pp_c11", 128, 192, True),
        ("128x160_pp_c11", 128, 160, True),
        ("128x128_pp_c11", 128, 128, True),
    ):
        cfg = sonic._SM90_QUACK_BY_NAME[name]
        assert cfg in sonic._SM90_QUACK_CANDIDATES
        assert (cfg.tile_m, cfg.tile_n, cfg.cluster_m, cfg.cluster_n, cfg.pingpong) == (
            tile_m,
            tile_n,
            1,
            1,
            pingpong,
        )

    large_cfg = sonic._SM90_QUACK_BY_NAME["128x192_pp"]
    small_cfg = sonic._SM90_QUACK_BY_NAME["64x192_1wg_c11"]
    plan = sonic._QuackBackendPlan(
        mode="quack_full",
        varlen_m_cfg=large_cfg,
        varlen_k_cfg=large_cfg,
        cfg_fc1=large_cfg,
        cfg_fc2=large_cfg,
        cfg_dx2=large_cfg,
        cfg_dx1=large_cfg,
        cfg_fc1_small_m=small_cfg,
        cfg_fc2_small_m=small_cfg,
        cfg_dx2_small_m=small_cfg,
        cfg_dx1_small_m=None,
        fc1_mode="gather",
        dx2_mode="gather",
    )

    # Boundary check: total_m <= 64 * E_local -> small_cfg; total_m > 64 * E_local -> large_cfg.
    assert sonic._resolve_varlen_m_op(plan, "fc1", total_m=256, num_experts=4) == ("gather", small_cfg)
    assert sonic._resolve_varlen_m_op(plan, "fc1", total_m=257, num_experts=4) == ("gather", large_cfg)
    assert sonic._resolve_varlen_m_op(plan, "fc2", total_m=128, num_experts=4) == ("plain", small_cfg)
    assert sonic._resolve_varlen_m_op(plan, "dx1", total_m=64, num_experts=4) == ("plain", large_cfg)
    assert sonic._resolve_varlen_m_op(
        plan._replace(fc1_mode="grouped_mm", cfg_fc1=None), "fc1", total_m=64, num_experts=4
    ) == (
        "grouped_mm",
        None,
    )

    seen_cfgs = []

    def fake_run_quack(cfg, *args, **kwargs):
        seen_cfgs.append(cfg)

    monkeypatch.setattr(sonic, "_load_quack_direct", lambda: (object(), object()))
    monkeypatch.setattr(sonic, "_quack_direct_checked", False)
    monkeypatch.setattr(sonic, "_run_quack_direct_cached", fake_run_quack)

    offs = torch.tensor([64, 128, 192, 256], dtype=torch.int32)
    cu = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32)
    w = torch.empty((4, 8, 8), dtype=torch.bfloat16)

    # Gather op at small M (total_m == 256 == 64 * 4) -> small_cfg; at 257 -> large_cfg.
    sonic.sonic_varlen_m_gemm(
        torch.empty((16, 8), dtype=torch.bfloat16).as_subclass(_QuackInput),
        w,
        offs,
        cu,
        A_idx_i32=torch.zeros(256, dtype=torch.int32),
        mode="quack_full",
        plan=plan,
        op_kind="fc1",
    )
    sonic.sonic_varlen_m_gemm(
        torch.empty((16, 8), dtype=torch.bfloat16).as_subclass(_QuackInput),
        w,
        offs,
        cu,
        A_idx_i32=torch.zeros(257, dtype=torch.int32),
        mode="quack_full",
        plan=plan,
        op_kind="fc1",
    )
    # Plain op at small M (total_m == 256 == 64 * 4) -> small_cfg; at 257 -> large_cfg.
    sonic.sonic_varlen_m_gemm(
        torch.empty((256, 8), dtype=torch.bfloat16).as_subclass(_QuackInput),
        w,
        offs,
        cu,
        mode="quack_full",
        plan=plan,
        op_kind="fc2",
    )
    sonic.sonic_varlen_m_gemm(
        torch.empty((257, 8), dtype=torch.bfloat16).as_subclass(_QuackInput),
        w,
        offs,
        cu,
        mode="quack_full",
        plan=plan,
        op_kind="fc2",
    )
    assert seen_cfgs == [small_cfg, large_cfg, small_cfg, large_cfg]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
