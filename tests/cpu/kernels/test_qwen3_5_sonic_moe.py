"""Unit and adversarial CPU tests for ``halo.kernels.qwen3_5_sonic_moe`` (exact-adjoint SwiGLU MoE + 2-WG QuACK)."""

from __future__ import annotations

import importlib
import re
import shutil
import subprocess
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import qwen3_5_sonic_moe as sonic
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert


def _stock_moe_reference(
    recv_x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    num_local_experts: int,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact stock grouped-MM + SwiGLU reference matching ``EPQwen3_5MoELayer``."""
    if recv_x.shape[0] == 0:
        return torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=compute_dtype)
    sorted_token_idx, sorted_weights, _eids, offs, inv_map = sort_routing_by_expert(
        recv_topk_idx, recv_topk_weights, num_local_experts, None
    )
    sorted_x = MoEGatherPermute.apply(recv_x, sorted_token_idx, inv_map)
    w1 = gate_up_proj.to(compute_dtype)
    w2 = down_proj.to(compute_dtype)
    ends = offs.tolist()
    prev = 0
    outs = []
    for e in range(num_local_experts):
        end = ends[e]
        if end > prev:
            gu = sorted_x[prev:end] @ w1[e]
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            outs.append(act @ w2[e])
        prev = end
    expert_out = torch.cat(outs, dim=0) if outs else torch.empty((0, recv_x.shape[-1]), dtype=compute_dtype)
    return MoEWeightedUnpermute.apply(
        expert_out.to(compute_dtype), sorted_weights.to(compute_dtype), sorted_token_idx, inv_map
    )


@pytest.mark.parametrize(
    ("compute_dtype", "param_dtype", "mid_dim"),
    [
        (torch.float32, torch.float32, 32),
        (torch.bfloat16, torch.bfloat16, 32),
        (torch.bfloat16, torch.float32, 64),
    ],
)
def test_qwen3_5_sonic_moe_exact_adjoint_parity_including_empty_experts_and_strided_input(
    compute_dtype: torch.dtype,
    param_dtype: torch.dtype,
    mid_dim: int,
) -> None:
    torch.manual_seed(17)
    num_experts = 6
    n_recv = 14
    hidden_dim = 32
    top_k = 3

    # Leave experts 1 and 4 completely empty (0 tokens!) to test empty-expert zero-gradient invariant.
    active_ids = torch.tensor([0, 2, 3, 5], dtype=torch.long)
    topk_idx = active_ids[torch.randint(0, len(active_ids), (n_recv, top_k))]
    # Ensure distinct expert per token row (matches topk without replacement).
    for r in range(n_recv):
        perm = torch.randperm(len(active_ids))[:top_k]
        topk_idx[r] = active_ids[perm]
    topk_w0 = F.softmax(torch.randn(n_recv, top_k, dtype=torch.float32), dim=-1)

    # Wire-strided recv_x (non-contiguous row stride, unit trailing stride) mimicking DeepEP slice.
    padded_x = torch.randn(n_recv, hidden_dim + 8, dtype=compute_dtype) * 0.4
    x0 = padded_x[:, :hidden_dim]
    w1_0 = torch.randn(num_experts, hidden_dim, 2 * mid_dim, dtype=param_dtype) * 0.15
    w2_0 = torch.randn(num_experts, mid_dim, hidden_dim, dtype=param_dtype) * 0.15
    dy = torch.randn(n_recv, hidden_dim, dtype=compute_dtype) * 0.4

    # SonicMoE exact-adjoint path.
    x_s = x0.clone().detach().requires_grad_(True)
    w1_s = w1_0.clone().detach().requires_grad_(True)
    w2_s = w2_0.clone().detach().requires_grad_(True)
    tw_s = topk_w0.clone().detach().requires_grad_(True)
    s_tok, s_w, _, offs, inv_map = sort_routing_by_expert(topk_idx, tw_s, num_experts, None)
    y_s = sonic._Qwen3_5SonicMoEFunction.apply(x_s, w1_s, w2_s, s_w, s_tok, offs, inv_map, compute_dtype)
    (y_s * dy).sum().backward()

    # Stock grouped-MM reference.
    x_r = x0.clone().detach().requires_grad_(True)
    w1_r = w1_0.clone().detach().requires_grad_(True)
    w2_r = w2_0.clone().detach().requires_grad_(True)
    tw_r = topk_w0.clone().detach().requires_grad_(True)
    y_r = _stock_moe_reference(x_r, w1_r, w2_r, topk_idx, tw_r, num_experts, compute_dtype)
    (y_r * dy).sum().backward()

    tol = 3e-2 if compute_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y_s, y_r, atol=tol, rtol=tol)
    torch.testing.assert_close(x_s.grad, x_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w1_s.grad, w1_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w2_s.grad, w2_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(tw_s.grad, tw_r.grad, atol=tol, rtol=tol)

    assert w1_s.grad.dtype == param_dtype and w2_s.grad.dtype == param_dtype
    # Empty experts (1 and 4) MUST have exact zero gradients.
    for empty_e in (1, 4):
        assert (w1_s.grad[empty_e] == 0).all()
        assert (w2_s.grad[empty_e] == 0).all()

    # Empty batch (n_recv == 0) returns exact zero gradients without crashing.
    x_empty = torch.empty((0, hidden_dim), dtype=compute_dtype, requires_grad=True)
    w1_e = w1_0.clone().detach().requires_grad_(True)
    w2_e = w2_0.clone().detach().requires_grad_(True)
    s_tok_e = torch.empty((0,), dtype=torch.long)
    s_w_e = torch.empty((0,), dtype=torch.float32, requires_grad=True)
    offs_e = torch.zeros((num_experts,), dtype=torch.int32)
    inv_e = torch.empty((0, top_k), dtype=torch.long)
    y_e = sonic._Qwen3_5SonicMoEFunction.apply(x_empty, w1_e, w2_e, s_w_e, s_tok_e, offs_e, inv_e, compute_dtype)
    assert y_e.shape == (0, hidden_dim)
    y_e.sum().backward()
    assert (w1_e.grad == 0).all() and (w2_e.grad == 0).all()


@dataclass
class _MockGemmConfig:
    tile_m: int = 128
    tile_n: int = 128
    cluster_m: int = 2
    cluster_n: int = 1
    pingpong: bool = True


def _make_mock_quack_gemm(
    *,
    support_m_a_idx: bool = True,
    support_k_a_idx: bool = True,
    zero_empty_k: bool = True,
    stale_tma_bug: bool = False,
):
    first_call_cache: dict[str, torch.Tensor] = {}

    def _gemm(a, b, **kw):
        assert kw.get("tuned") is False, "Must NEVER run online autotuner in hot path"
        assert kw.get("config") is not None, "Must NEVER pass config=None (1-WG fallback)"
        out = kw["out"]
        a_idx = kw.get("A_idx")
        if "cu_seqlens_m" in kw:
            cu = kw["cu_seqlens_m"]
            if a_idx is not None and not support_m_a_idx:
                raise TypeError("A_idx unsupported on varlen_m")
            if stale_tma_bug and "m" in first_call_cache:
                out.copy_(first_call_cache["m"])
                return out
            ref = sonic._ref_varlen_m_fp32(a, b, cu, a_idx=a_idx).to(out.dtype)
            out.copy_(ref)
            if stale_tma_bug:
                first_call_cache["m"] = ref.clone()
            return out
        if "cu_seqlens_k" in kw:
            cu = kw["cu_seqlens_k"]
            if a_idx is not None and not support_k_a_idx:
                raise TypeError("A_idx unsupported on varlen_k")
            # a is a_t: [K_a, N_or_M]
            ref = sonic._ref_varlen_k_fp32(a.t(), b, cu, a_idx=a_idx).to(out.dtype)
            cu_list = cu.tolist()
            for e in range(len(cu_list) - 1):
                if cu_list[e + 1] > cu_list[e] or zero_empty_k:
                    out[e].copy_(ref[e])
            return out
        raise ValueError("missing cu_seqlens")

    return _gemm


def test_quack_probe_verifies_capabilities_catches_stale_tma_and_empty_99_sentinel() -> None:
    sonic._reset_quack_caches()
    dev = torch.device("cpu")

    # 1. Full capability QuACK mock (supports varlen_m A_idx, varlen_k A_idx, zeroes empty experts, split-half swiglu).
    good_gemm = _make_mock_quack_gemm(support_m_a_idx=True, support_k_a_idx=True, zero_empty_k=True)

    def _good_gated(a, b, **kw):
        cu = kw["cu_seqlens_m"]
        a_idx = kw.get("A_idx")
        pre = sonic._ref_varlen_m_fp32(a, b, cu, a_idx=a_idx).to(a.dtype)
        g, u = pre.chunk(2, dim=-1)
        post = (F.silu(g.float()) * u.float()).to(a.dtype)
        return pre, post

    caps = sonic.probe_quack_capabilities(dev, torch.bfloat16, api_override=(good_gemm, _good_gated, _MockGemmConfig))
    assert caps.available
    assert caps.supports_varlen_m_a_idx is True
    assert caps.supports_varlen_k_a_idx is True
    assert caps.supports_dw2_mmajor is True
    assert caps.zeros_empty_varlen_k is True
    assert caps.supports_gemm_gated_swiglu is True
    assert caps.default_varlen_m_cfg is not None and caps.default_varlen_k_cfg is not None
    assert caps.default_varlen_k_cfg.pingpong is False

    # 2. Stale TMA cache bug (2nd distinct buffer returns 1st buffer's output) MUST be rejected!
    stale_gemm = _make_mock_quack_gemm(stale_tma_bug=True)
    caps_stale = sonic.probe_quack_capabilities(dev, torch.bfloat16, api_override=(stale_gemm, None, _MockGemmConfig))
    assert not caps_stale.available

    # 3. Non-zeroing empty varlen_k (leaves 99.0 sentinel) + wrong interleaved gemm_gated MUST set exact flags!
    dirty_k_gemm = _make_mock_quack_gemm(support_m_a_idx=True, support_k_a_idx=False, zero_empty_k=False)

    def _wrong_interleaved_gated(a, b, **kw):
        cu = kw["cu_seqlens_m"]
        a_idx = kw.get("A_idx")
        pre = sonic._ref_varlen_m_fp32(a, b, cu, a_idx=a_idx).to(a.dtype)
        # Wrong interleaved layout instead of [gate | up] split halves -> probe MUST reject!
        post = (F.silu(pre[:, 0::2].float()) * pre[:, 1::2].float()).to(a.dtype)
        return pre, post

    caps_dirty = sonic.probe_quack_capabilities(
        dev,
        torch.bfloat16,
        api_override=(dirty_k_gemm, _wrong_interleaved_gated, _MockGemmConfig),
    )
    assert caps_dirty.available
    assert caps_dirty.supports_varlen_m_a_idx is True
    assert caps_dirty.supports_varlen_k_a_idx is False
    assert caps_dirty.zeros_empty_varlen_k is False
    assert caps_dirty.supports_gemm_gated_swiglu is False

    # Verify _zero_empty_expert_slices zeroes ONLY empty experts and leaves populated experts untouched.
    dw = torch.full((4, 8, 8), 99.0, dtype=torch.bfloat16)
    dw[0].fill_(3.0)
    dw[2].fill_(5.0)
    cu = torch.tensor([0, 4, 4, 9, 9], dtype=torch.int32)
    sonic._zero_empty_expert_slices(dw, cu)
    assert (dw[0] == 3.0).all()
    assert (dw[1] == 0.0).all()
    assert (dw[2] == 5.0).all()
    assert (dw[3] == 0.0).all()


def test_quack_direct_gemm_plan_replay_transposes_b_caches_dynamic_shapes_and_exports_alias() -> None:
    sonic._reset_quack_caches()
    assert sonic._get_quack_caps is sonic.probe_quack_capabilities
    dev = torch.device("cpu")

    def _make_mock_direct(*, fail_dynamic_replay: bool = False):
        compile_calls = 0
        replay_calls = 0

        def _execute(a, b_nk, out, cu_seqlens_m, cu_seqlens_k, a_idx):
            b = b_nk.mT
            if cu_seqlens_m is not None:
                ref = sonic._ref_varlen_m_fp32(a, b, cu_seqlens_m, a_idx=a_idx).to(out.dtype)
                out.copy_(ref)
            elif cu_seqlens_k is not None:
                ref = sonic._ref_varlen_k_fp32(a.t(), b, cu_seqlens_k, a_idx=a_idx).to(out.dtype)
                out.copy_(ref)
            else:
                raise ValueError("missing cu_seqlens")

        def _raw_gemm(
            a,
            b_nk,
            out,
            c,
            d,
            tile_m,
            tile_n,
            cluster_m,
            cluster_n,
            cluster_k,
            *,
            pingpong,
            persistent,
            is_dynamic_persistent,
            max_swizzle_size,
            cu_seqlens_m=None,
            cu_seqlens_k=None,
            A_idx=None,
            batch_idx_permute=None,
            use_tma_gather=False,
        ):
            nonlocal compile_calls
            compile_calls += 1
            assert c is None and d is None and cluster_k == 1
            assert persistent is True and is_dynamic_persistent is False and cluster_n == 1
            assert tile_m in (128, 256) and tile_n in (128, 160, 192, 256)
            assert max_swizzle_size == 8 and use_tma_gather is False
            if cu_seqlens_k is not None:
                assert pingpong is False
            _execute(a, b_nk, out, cu_seqlens_m, cu_seqlens_k, A_idx)
            return ("plan", compile_calls, tuple(a.shape), tuple(out.shape))

        def _run_plan(
            plan,
            a,
            b_nk,
            out,
            c,
            *,
            cu_seqlens_m=None,
            cu_seqlens_k=None,
            A_idx=None,
            batch_idx_permute=None,
        ):
            nonlocal replay_calls
            replay_calls += 1
            assert c is None and plan[0] == "plan"
            if fail_dynamic_replay and tuple(out.shape) != plan[3]:
                out.zero_()
                return
            _execute(a, b_nk, out, cu_seqlens_m, cu_seqlens_k, A_idx)

        return _raw_gemm, _run_plan, lambda: (compile_calls, replay_calls)

    raw_gemm, run_plan, stats = _make_mock_direct()
    caps = sonic.probe_quack_capabilities(dev, torch.bfloat16, direct_override=(raw_gemm, run_plan))
    assert caps.available and caps.direct_fns == (raw_gemm, run_plan)
    assert caps.supports_varlen_m_a_idx is True
    assert caps.supports_varlen_m_lpt is True
    assert caps.supports_varlen_k_a_idx is True
    assert caps.zeros_empty_varlen_k is True
    assert isinstance(caps.default_varlen_m_cfg, sonic._QuackTileConfig)
    assert isinstance(caps.default_varlen_k_cfg, sonic._QuackTileConfig)
    assert caps.default_varlen_k_cfg.pingpong is False

    # Dynamic N_recv / total_M calls must hit symbolic plan cache (0 extra raw_gemm compilations!).
    compiles_after_probe, replays_after_probe = stats()
    assert replays_after_probe >= 2
    for n_recv, counts in ((28, (8, 0, 12, 4)), (64, (20, 4, 16, 12))):
        total_m = sum(counts)
        cu = torch.tensor([0, counts[0], sum(counts[:2]), sum(counts[:3]), total_m], dtype=torch.int32)
        a_m = torch.randn((n_recv, 128), dtype=torch.bfloat16) * 0.25
        b_m = torch.randn((4, 128, 128), dtype=torch.bfloat16) * 0.25
        a_idx = torch.randint(0, n_recv, (total_m,), dtype=torch.int32)
        lpt = torch.argsort(cu[1:] - cu[:-1], descending=True).to(torch.int32)
        out_m = torch.empty((total_m, 128), dtype=torch.bfloat16)
        sonic._call_quack_varlen_m(
            None,
            a_m,
            b_m,
            out_m,
            cu,
            a_idx=a_idx,
            config=caps.default_varlen_m_cfg,
            direct_fns=caps.direct_fns,
            batch_idx_permute=lpt,
        )
        torch.testing.assert_close(
            out_m.float(), sonic._ref_varlen_m_fp32(a_m, b_m, cu, a_idx=a_idx), atol=5e-2, rtol=5e-2
        )
    compiles_after_dyn, replays_after_dyn = stats()
    assert compiles_after_dyn == compiles_after_probe
    assert replays_after_dyn == replays_after_probe + 2

    # A broken symbolic replay that fails on changing dynamic shapes MUST be rejected by the 3-call probe.
    sonic._reset_quack_caches()
    bad_raw, bad_run, _ = _make_mock_direct(fail_dynamic_replay=True)
    bad_caps = sonic.probe_quack_capabilities(dev, torch.bfloat16, direct_override=(bad_raw, bad_run))
    assert not bad_caps.available


@pytest.mark.parametrize("minor", [0, 3])
def test_quack_declines_blackwell_operand_before_loading(monkeypatch, minor):
    hopper = torch.device("cuda:0")
    blackwell = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=hopper: (10, minor) if device == blackwell else (9, 0)
    )
    monkeypatch.delenv("HALO_QWEN3_5_QUACK", raising=False)
    monkeypatch.setattr(sonic, "_load_quack_direct", lambda: pytest.fail("QuACK must not load on Blackwell"))
    assert not sonic.probe_quack_capabilities(blackwell, torch.bfloat16).available


def test_unsupported_sonic_warmup_retries_with_torch_pointwise_kernels(monkeypatch):
    device = torch.device("cuda:1")

    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

        @property
        def device(self):
            return device

    moe = nn.Module()
    moe.gate_up_proj = torch.zeros((2, 32, 64), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    moe.down_proj = torch.zeros((2, 32, 32), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    moe._use_grouped_mm = True
    moe._fused_glu_mul = GluCombine.silu()
    attempts = []

    def warm_compute(*args):
        uses_triton = sonic._supports_sonic_triton(moe.gate_up_proj)
        attempts.append(uses_triton)
        if uses_triton:
            raise NotImplementedError("optional Triton kernel is unsupported")

    monkeypatch.setattr(sonic, "triton", object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    monkeypatch.setattr(sonic, "_unsupported_triton_devices", set())
    monkeypatch.setattr(sonic, "_warm_sonic_compute", warm_compute)
    monkeypatch.delenv("HALO_QWEN3_5_SONIC_MOE", raising=False)
    sonic.warm_qwen3_5_sonic_moe_kernels(moe)
    assert attempts == [True, False]


def test_supports_qwen3_5_sonic_moe_guard_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    def _make_moe(**overrides):
        m = types.SimpleNamespace(
            _use_grouped_mm=True,
            _lowp=None,
            expert_tp_size=1,
            _expert_lora_attrs=frozenset(),
            gate_up_proj=torch.zeros(4, 32, 64, dtype=torch.float32),
            down_proj=torch.zeros(4, 32, 32, dtype=torch.float32),
            _fused_glu_mul=GluCombine.silu(),
            act_fn=nn.SiLU(),
        )
        for k, v in overrides.items():
            setattr(m, k, v)
        return m

    rx = _fake_cuda(torch.zeros(8, 32, dtype=torch.bfloat16))
    assert sonic.supports_qwen3_5_sonic_moe(_make_moe(), rx)

    # Opt-out env var.
    monkeypatch.setenv("HALO_QWEN3_5_SONIC_MOE", "0")
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(), rx)
    monkeypatch.delenv("HALO_QWEN3_5_SONIC_MOE", raising=False)

    # Rejects lowp, ETP>1, expert LoRA, biases, non-SiLU, unaligned dims, CPU input, fp32 input.
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(_lowp=object()), rx)
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(expert_tp_size=2), rx)
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(_expert_lora_attrs=frozenset({"gate_up_proj"})), rx)
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(gate_up_proj_bias=torch.zeros(4, 64)), rx)
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(_fused_glu_mul=GluCombine.gelu_tanh()), rx)
    assert not sonic.supports_qwen3_5_sonic_moe(
        _make_moe(gate_up_proj=torch.zeros(4, 24, 48), down_proj=torch.zeros(4, 24, 24)), rx
    )
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(), torch.zeros(8, 32, dtype=torch.bfloat16))
    assert not sonic.supports_qwen3_5_sonic_moe(_make_moe(), _fake_cuda(torch.zeros(8, 32, dtype=torch.float32)))


def test_sm90_sonic_moe_triton_kernels_ptx_zero_spills() -> None:
    if sonic.triton is None or not hasattr(sonic.triton, "compile"):
        pytest.skip("Triton compiler not installed in this CPU environment")
    try:
        gpu_target_cls = importlib.import_module("triton.backends.compiler").GPUTarget
        ast_source_cls = importlib.import_module("triton.compiler").ASTSource
    except Exception:
        pytest.skip("Triton compiler backend unavailable")

    target = gpu_target_cls("cuda", 90, 64)
    specs = [
        (
            "sonic_swiglu_fwd",
            sonic._qwen3_5_sonic_swiglu_fwd_kernel,
            {"gate_up_ptr": "*bf16", "out_ptr": "*bf16", "n_rows": "i32", "mid_dim": "i32", "stride_gu": "i32"},
            {"BLOCK_W": 512, "ROWS": 4},
        ),
        (
            "sonic_dswiglu_ds_aprime",
            sonic._qwen3_5_sonic_dswiglu_ds_aprime_kernel,
            {
                "gate_up_ptr": "*bf16",
                "da_tilde_ptr": "*bf16",
                "weights_ptr": "*fp32",
                "dh_ptr": "*bf16",
                "a_prime_ptr": "*bf16",
                "ds_ptr": "*fp32",
                "n_rows": "i32",
                "mid_dim": "i32",
                "stride_gu": "i32",
                "stride_da": "i32",
                "stride_dh": "i32",
                "stride_ap": "i32",
            },
            {"SINGLE_TILE": True, "BLOCK_W": 512, "ROWS": 2, "INTERLEAVED_PREACT": False},
        ),
        (
            "sonic_dswiglu_ds_aprime_interleaved",
            sonic._qwen3_5_sonic_dswiglu_ds_aprime_kernel,
            {
                "gate_up_ptr": "*bf16",
                "da_tilde_ptr": "*bf16",
                "weights_ptr": "*fp32",
                "dh_ptr": "*bf16",
                "a_prime_ptr": "*bf16",
                "ds_ptr": "*fp32",
                "n_rows": "i32",
                "mid_dim": "i32",
                "stride_gu": "i32",
                "stride_da": "i32",
                "stride_dh": "i32",
                "stride_ap": "i32",
            },
            {"SINGLE_TILE": True, "BLOCK_W": 512, "ROWS": 2, "INTERLEAVED_PREACT": True},
        ),
        (
            "zero_empty_expert_slices",
            sonic._zero_empty_expert_slices_kernel,
            {"dw_ptr": "*bf16", "cu_seqlens_ptr": "*i32", "slice_elems": "i32"},
            {"BLOCK_E": 1024},
        ),
        (
            "shared_sigmoid_gate_fwd",
            sonic._shared_sigmoid_gate_fwd_kernel,
            {
                "se_ptr": "*bf16",
                "sg_logits_ptr": "*bf16",
                "s_out_ptr": "*fp32",
                "sy_out_ptr": "*bf16",
                "n_rows": "i32",
                "hidden_dim": "i32",
                "stride_se": "i32",
                "stride_sy": "i32",
            },
            {"BLOCK_H": 1024},
        ),
        (
            "shared_sigmoid_gate_bwd",
            sonic._shared_sigmoid_gate_bwd_kernel,
            {
                "do_ptr": "*bf16",
                "se_ptr": "*bf16",
                "s_ptr": "*fp32",
                "d_se_out_ptr": "*bf16",
                "dz_s_out_ptr": "*bf16",
                "n_rows": "i32",
                "hidden_dim": "i32",
                "stride_do": "i32",
                "stride_se": "i32",
                "stride_dse": "i32",
            },
            {"BLOCK_H": 1024},
        ),
        (
            "shared_swiglu_bwd_h",
            sonic._shared_swiglu_bwd_h_kernel,
            {
                "u1_ptr": "*bf16",
                "u2_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "h_out_ptr": "*bf16",
                "du1_out_ptr": "*bf16",
                "du2_out_ptr": "*bf16",
                "n_rows": "i32",
                "mid_dim": "i32",
                "stride_u1": "i32",
                "stride_u2": "i32",
                "stride_dh": "i32",
                "stride_h": "i32",
                "stride_du1": "i32",
                "stride_du2": "i32",
            },
            {"WRITE_H": True, "BLOCK_W": 512, "ROWS": 4},
        ),
    ]

    ptxas = None
    try:
        ptxas = importlib.import_module("triton.backends.nvidia.compiler").path_to_ptxas()[0]
    except Exception:
        ptxas = shutil.which("ptxas")

    for name, fn, sig, consts in specs:
        src = ast_source_cls(fn=fn, signature=sig, constexprs=consts)
        ptx = sonic.triton.compile(src, target=target, options={"num_warps": 4}).asm["ptx"]
        assert "st.local" not in ptx and "ld.local" not in ptx, f"{name} spilled registers to local memory!"
        if ptxas:
            with tempfile.TemporaryDirectory() as tmp:
                ptx_path = Path(tmp) / f"{name}.ptx"
                cubin_path = Path(tmp) / f"{name}.cubin"
                ptx_path.write_text(ptx, encoding="utf-8")
                proc = subprocess.run(
                    [ptxas, "-v", "--gpu-name=sm_90a", str(ptx_path), "-o", str(cubin_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            out = proc.stdout + proc.stderr
            match = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", out)
            if match:
                stores, loads = int(match.group(1)), int(match.group(2))
                assert stores == 0 and loads == 0, f"{name} spilled registers under ptxas -v:\n{out}"


def test_dw2_mmajor_probe_rejects_allocating_impl_and_compute_dw2_matches_reference() -> None:
    sonic._reset_quack_caches()
    dev = torch.device("cpu")

    # 1. Mock that returns a freshly allocated buffer instead of writing into out.transpose(-2, -1) MUST fail m-major!
    base_gemm = _make_mock_quack_gemm(support_m_a_idx=True, support_k_a_idx=True, zero_empty_k=True)

    def _allocating_mmajor_gemm(a, b, **kw):
        if "cu_seqlens_k" in kw and kw["out"].stride(-1) != 1:
            fresh = torch.empty_like(kw["out"]).contiguous()
            kw2 = dict(kw, out=fresh)
            return base_gemm(a, b, **kw2)
        return base_gemm(a, b, **kw)

    caps_no_mm = sonic.probe_quack_capabilities(
        dev, torch.bfloat16, api_override=(_allocating_mmajor_gemm, None, _MockGemmConfig)
    )
    assert caps_no_mm.available and caps_no_mm.supports_varlen_k_a_idx is True
    assert caps_no_mm.supports_dw2_mmajor is False

    # 2. Verify _compute_sonic_dw2 writes directly in m-major mode (and fuses transpose+cast in fallback mode).
    torch.manual_seed(53)
    num_experts, n_recv, hidden_dim, mid_dim = 4, 12, 32, 16
    counts = (8, 0, 12, 4)
    total_m = sum(counts)
    cu = torch.tensor([0, 8, 8, 20, 24], dtype=torch.int32)
    offs = cu[1:]
    do = torch.randn((n_recv, hidden_dim), dtype=torch.bfloat16) * 0.25
    a_prime = torch.randn((total_m, mid_dim), dtype=torch.bfloat16) * 0.25
    s_tok = torch.randint(0, n_recv, (total_m,), dtype=torch.long)

    ref_dw2 = sonic._ref_varlen_k_fp32(do, a_prime, cu, a_idx=s_tok).transpose(-2, -1).contiguous()
    caps_mm = sonic.probe_quack_capabilities(dev, torch.bfloat16, api_override=(base_gemm, None, _MockGemmConfig))
    assert caps_mm.supports_dw2_mmajor is True

    for caps_case, w2_dtype in (
        (caps_mm, torch.bfloat16),
        (caps_mm, torch.float32),
        (caps_no_mm, torch.float32),
        (caps_no_mm, torch.bfloat16),
    ):
        dw2, _ = sonic._compute_sonic_dw2(
            do,
            a_prime,
            cu,
            offs,
            s_tok,
            None,
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            mid_dim=mid_dim,
            compute_dtype=torch.bfloat16,
            w2_dtype=w2_dtype,
            caps=caps_case,
            has_quack=True,
        )
        assert dw2.shape == (num_experts, mid_dim, hidden_dim)
        assert dw2.dtype == w2_dtype
        assert dw2.is_contiguous()
        torch.testing.assert_close(dw2.float(), ref_dw2, atol=3e-2, rtol=3e-2)
        assert (dw2[1] == 0).all()


@pytest.mark.parametrize(
    ("compute_dtype", "param_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_qwen3_5_split_sandwich_moe_autograd_parity_and_async_deepep(
    compute_dtype: torch.dtype, param_dtype: torch.dtype
) -> None:
    torch.manual_seed(61)
    num_experts = 6
    n_tok = 18
    hidden_dim = 32
    mid_dim = 16
    shared_mid = 24
    top_k = 3

    # Leave experts 1 and 4 empty to verify empty-expert zero gradients across Split-Sandwich too.
    active_ids = torch.tensor([0, 2, 3, 5], dtype=torch.long)
    topk_idx = torch.zeros((n_tok, top_k), dtype=torch.long)
    for r in range(n_tok):
        topk_idx[r] = active_ids[torch.randperm(len(active_ids))[:top_k]]
    topk_w0 = F.softmax(torch.randn(n_tok, top_k, dtype=torch.float32), dim=-1)

    x0 = torch.randn((n_tok, hidden_dim), dtype=compute_dtype) * 0.35
    w1_0 = torch.randn((num_experts, hidden_dim, 2 * mid_dim), dtype=param_dtype) * 0.15
    w2_0 = torch.randn((num_experts, mid_dim, hidden_dim), dtype=param_dtype) * 0.15
    sg_0 = torch.randn((shared_mid, hidden_dim), dtype=param_dtype) * 0.15
    su_0 = torch.randn((shared_mid, hidden_dim), dtype=param_dtype) * 0.15
    sd_0 = torch.randn((hidden_dim, shared_mid), dtype=param_dtype) * 0.15
    ssg_0 = torch.randn((1, hidden_dim), dtype=param_dtype) * 0.15
    dy = torch.randn((n_tok, hidden_dim), dtype=compute_dtype) * 0.35

    # Reference: stock routed MoE + stock sigmoid-gated SwiGLU shared expert.
    x_r = x0.clone().requires_grad_(True)
    tw_r = topk_w0.clone().requires_grad_(True)
    w1_r, w2_r, sg_r, su_r, sd_r, ssg_r = (
        t.clone().requires_grad_(True) for t in (w1_0, w2_0, sg_0, su_0, sd_0, ssg_0)
    )
    routed_r = _stock_moe_reference(x_r, w1_r, w2_r, topk_idx, tw_r, num_experts, compute_dtype)
    u1_r = F.linear(x_r, sg_r.to(compute_dtype))
    u2_r = F.linear(x_r, su_r.to(compute_dtype))
    se_r = F.linear(F.silu(u1_r) * u2_r, sd_r.to(compute_dtype))
    shared_r = (se_r.float() * torch.sigmoid(F.linear(x_r, ssg_r.to(compute_dtype)).float())).to(compute_dtype)
    y_r = routed_r + shared_r
    (y_r * dy).sum().backward()

    # Mock ElasticBackend recording async_finish=True, allocate_on_comm_stream=True, previous_event, and waits.
    events_log: list[str] = []

    class _MockEvent:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.event = object()

        def current_stream_wait(self) -> None:
            events_log.append(f"wait:{self.tag}")

    class _MockElasticBuffer:
        def capture(self):
            events_log.append("capture")
            return _MockEvent("prev")

        def dispatch(
            self,
            x,
            *,
            topk_idx=None,
            topk_weights=None,
            num_experts=None,
            num_max_tokens_per_rank=None,
            num_sms=None,
            num_qps=None,
            handle=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            if handle is None:
                events_log.append("dispatch_fwd")
                counts = [int((topk_idx == e).sum().item()) for e in range(num_experts)]
                h = types.SimpleNamespace(num_recv_tokens_per_expert_list=counts)
                return x.clone(), topk_idx.clone(), topk_weights.clone(), h, _MockEvent("dispatch_fwd")
            events_log.append("combine_bwd")
            return x.clone(), None, None, None, _MockEvent("combine_bwd")

        def combine(
            self,
            x,
            *,
            handle=None,
            topk_weights=None,
            num_qps=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            tag = "combine_fwd" if "combine_bwd" not in events_log else "dispatch_bwd"
            events_log.append(tag)
            return x.clone(), (topk_weights.clone() if topk_weights is not None else None), _MockEvent(tag)

    mock_backend = types.SimpleNamespace(
        buffer=_MockElasticBuffer(),
        _arena=types.SimpleNamespace(capacity=64),
        _resolved_num_sms=14,
        _d=types.SimpleNamespace(num_experts=num_experts),
        _pad=lambda t: t,
        _slice=lambda t: t,
    )
    mock_dispatcher = types.SimpleNamespace(_noop=False, backend=mock_backend)

    x_s = x0.clone().requires_grad_(True)
    tw_s = topk_w0.clone().requires_grad_(True)
    w1_s, w2_s, sg_s, su_s, sd_s, ssg_s = (
        t.clone().requires_grad_(True) for t in (w1_0, w2_0, sg_0, su_0, sd_0, ssg_0)
    )
    y_s = sonic.qwen3_5_split_sandwich_moe_forward(
        x_s,
        topk_idx,
        tw_s,
        w1_s,
        w2_s,
        sg_s,
        su_s,
        sd_s,
        ssg_s,
        mock_dispatcher,
        num_experts,
        2,
        compute_dtype,
        allow_async=True,
    )
    (y_s * dy).sum().backward()

    tol = 3e-2 if compute_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y_s, y_r, atol=tol, rtol=tol)
    torch.testing.assert_close(x_s.grad, x_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(tw_s.grad, tw_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w1_s.grad, w1_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w2_s.grad, w2_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(sg_s.grad, sg_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(su_s.grad, su_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(sd_s.grad, sd_r.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(ssg_s.grad, ssg_r.grad, atol=tol, rtol=tol)
    for t in (w1_s.grad, w2_s.grad, sg_s.grad, su_s.grad, sd_s.grad, ssg_s.grad):
        assert t.dtype == param_dtype
    for empty_e in (1, 4):
        assert (w1_s.grad[empty_e] == 0).all()
        assert (w2_s.grad[empty_e] == 0).all()

    # All 4/4 async collectives must have launched and been waited on!
    for tag in ("dispatch_fwd", "combine_fwd", "combine_bwd", "dispatch_bwd"):
        assert tag in events_log and f"wait:{tag}" in events_log, events_log

    # Empty local rank (0 received tokens on this rank, shared expert still runs on all n_tok local rows!).
    class _EmptyRecvBuffer(_MockElasticBuffer):
        def dispatch(
            self,
            x,
            *,
            topk_idx=None,
            topk_weights=None,
            num_experts=None,
            num_max_tokens_per_rank=None,
            num_sms=None,
            num_qps=None,
            handle=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            if handle is None:
                h = types.SimpleNamespace(num_recv_tokens_per_expert_list=[0] * num_experts)
                return (
                    x.new_empty((0, hidden_dim)),
                    topk_idx.new_empty((0, top_k)),
                    topk_weights.new_empty((0, top_k)),
                    h,
                    _MockEvent("empty_disp"),
                )
            return x.new_empty((0, hidden_dim)), None, None, None, _MockEvent("empty_cb")

        def combine(
            self,
            x,
            *,
            handle=None,
            topk_weights=None,
            num_qps=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert async_finish is True and allocate_on_comm_stream is True and previous_event is not None
            return (
                torch.zeros((n_tok, hidden_dim), dtype=x.dtype),
                torch.zeros((n_tok, top_k), dtype=torch.float32) if topk_weights is not None else None,
                _MockEvent("empty_comb"),
            )

    empty_dispatcher = types.SimpleNamespace(
        _noop=False,
        backend=types.SimpleNamespace(
            buffer=_EmptyRecvBuffer(),
            _arena=types.SimpleNamespace(capacity=64),
            _resolved_num_sms=14,
            _d=types.SimpleNamespace(num_experts=num_experts),
            _pad=lambda t: t,
            _slice=lambda t: t,
        ),
    )
    x_e = x0.clone().requires_grad_(True)
    tw_e = topk_w0.clone().requires_grad_(True)
    w1_e, w2_e, sg_e, su_e, sd_e, ssg_e = (
        t.clone().requires_grad_(True) for t in (w1_0, w2_0, sg_0, su_0, sd_0, ssg_0)
    )
    y_e = sonic.qwen3_5_split_sandwich_moe_forward(
        x_e, topk_idx, tw_e, w1_e, w2_e, sg_e, su_e, sd_e, ssg_e, empty_dispatcher, num_experts, 2, compute_dtype
    )
    (y_e * dy).sum().backward()
    torch.testing.assert_close(y_e, shared_r, atol=tol, rtol=tol)
    assert (w1_e.grad == 0).all() and (w2_e.grad == 0).all()
    assert (tw_e.grad == 0).all()
    assert torch.isfinite(x_e.grad).all() and torch.isfinite(sg_e.grad).all()


@pytest.mark.parametrize("allow_fp32_out", [True, False])
def test_quack_varlen_k_fp32_out_probe_and_fallback(allow_fp32_out):
    """Direct QuACK capability probe detects FP32 varlen_k output (both standard and m-major dW2) when supported
    and falls back cleanly to BF16+cast when unsupported."""
    sonic._reset_quack_caches()
    seen_out_dtypes: list[tuple[str, torch.dtype]] = []

    def _run_plan(plan, a, b_nk, out, c, *, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
        del c, batch_idx_permute
        if cu_seqlens_m is not None:
            b = b_nk.mT
            ref = sonic._ref_varlen_m_fp32(a, b, cu_seqlens_m, a_idx=A_idx)
            out.copy_(ref.to(out.dtype))
            seen_out_dtypes.append(("varlen_m", out.dtype))
            return out
        assert cu_seqlens_k is not None
        if out.dtype == torch.float32 and not allow_fp32_out:
            raise RuntimeError("fp32 epilogue unsupported")
        ref = sonic._ref_varlen_k_fp32(a.t(), b_nk.mT, cu_seqlens_k, a_idx=A_idx)
        out.copy_(ref.to(out.dtype))
        seen_out_dtypes.append(("varlen_k", out.dtype))
        return out

    def _raw_gemm(
        a, b_nk, out, c, *args, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, **kw
    ):
        del args, kw
        plan = ("mock_plan", a.dtype, out.dtype)
        _run_plan(
            plan,
            a,
            b_nk,
            out,
            c,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )
        return plan

    caps = sonic.probe_quack_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        direct_override=(_raw_gemm, _run_plan),
    )
    assert caps.available
    assert caps.supports_varlen_k_a_idx and caps.supports_dw2_mmajor
    assert caps.supports_varlen_k_fp32_out is allow_fp32_out
    assert caps.supports_dw2_mmajor_fp32_out is allow_fp32_out

    # Verify _compute_sonic_dw1 and _compute_sonic_dw2 emit exact FP32 gradients in both modes.
    torch.manual_seed(123)
    num_e, n_recv, h_dim, m_dim = 4, 24, 32, 16
    cu = torch.tensor([0, 8, 8, 20, 28], dtype=torch.int32)
    offs = cu[1:]
    rx = torch.randn((n_recv, h_dim), dtype=torch.bfloat16)
    do = torch.randn((n_recv, h_dim), dtype=torch.bfloat16)
    dh = torch.randn((28, 2 * m_dim), dtype=torch.bfloat16)
    a_prime = torch.randn((28, m_dim), dtype=torch.bfloat16)
    s_tok = torch.randint(0, n_recv, (28,), dtype=torch.long)
    a_idx = s_tok.to(torch.int32)

    seen_out_dtypes.clear()
    dw2, _ = sonic._compute_sonic_dw2(
        do,
        a_prime,
        cu,
        offs,
        s_tok,
        a_idx,
        num_experts=num_e,
        hidden_dim=h_dim,
        mid_dim=m_dim,
        compute_dtype=torch.bfloat16,
        w2_dtype=torch.float32,
        caps=caps,
        has_quack=True,
    )
    dw1, _ = sonic._compute_sonic_dw1(
        rx,
        dh,
        cu,
        offs,
        s_tok,
        a_idx,
        num_experts=num_e,
        hidden_dim=h_dim,
        mid_dim=m_dim,
        compute_dtype=torch.bfloat16,
        w1_dtype=torch.float32,
        caps=caps,
        has_quack=True,
    )
    expected_kernel_dt = torch.float32 if allow_fp32_out else torch.bfloat16
    assert seen_out_dtypes == [("varlen_k", expected_kernel_dt), ("varlen_k", expected_kernel_dt)]
    assert dw1.dtype == torch.float32 and dw2.dtype == torch.float32
    ref_dw2 = sonic._ref_varlen_k_fp32(do, a_prime, cu, a_idx=a_idx).transpose(-2, -1)
    ref_dw1 = sonic._ref_varlen_k_fp32(rx, dh, cu, a_idx=a_idx)
    torch.testing.assert_close(dw2, ref_dw2, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dw1, ref_dw1, atol=5e-2, rtol=5e-2)
    assert (dw1[1] == 0).all() and (dw2[1] == 0).all()


def test_shared_expert_fused_helpers_exact_parity_and_empty_rows():
    """Verify exact numerical parity of ``_shared_sigmoid_gate_fwd``, ``_shared_sigmoid_gate_bwd``, and
    ``_shared_swiglu_bwd_h`` (with and without ``h`` recompute, plus 0-row edge case)."""
    torch.manual_seed(77)
    n_rows, h_dim, m_dim = 19, 64, 48
    se = torch.randn((n_rows, h_dim), dtype=torch.bfloat16)
    sg_logits = torch.randn((n_rows, 1), dtype=torch.bfloat16)
    do_half = torch.randn((n_rows, h_dim), dtype=torch.bfloat16)
    u1 = torch.randn((n_rows, m_dim), dtype=torch.bfloat16)
    u2 = torch.randn((n_rows, m_dim), dtype=torch.bfloat16)
    dh = torch.randn((n_rows, m_dim), dtype=torch.bfloat16)

    s, sy = sonic._shared_sigmoid_gate_fwd(se, sg_logits, torch.bfloat16)
    s_ref = torch.sigmoid(sg_logits.float())
    sy_ref = (se.float() * s_ref).to(torch.bfloat16)
    assert torch.equal(s, s_ref) and torch.equal(sy, sy_ref)

    d_se, dz_s = sonic._shared_sigmoid_gate_bwd(do_half, se, s, torch.bfloat16)
    d_se_ref = (do_half.float() * s_ref).to(torch.bfloat16)
    dz_s_ref = ((do_half.float() * se.float()).sum(dim=-1, keepdim=True) * s_ref * (1.0 - s_ref)).to(torch.bfloat16)
    assert torch.equal(d_se, d_se_ref) and torch.equal(dz_s, dz_s_ref)

    h, du1, du2 = sonic._shared_swiglu_bwd_h(u1, u2, dh, need_h=True, compute_dtype=torch.bfloat16)
    h_none, du1_n, du2_n = sonic._shared_swiglu_bwd_h(u1, u2, dh, need_h=False, compute_dtype=torch.bfloat16)
    assert h_none is None and h is not None
    sig1 = torch.sigmoid(u1.float())
    silu1 = u1.float() * sig1
    assert torch.equal(h, (silu1 * u2.float()).to(torch.bfloat16))
    assert torch.equal(du2, (dh.float() * silu1).to(torch.bfloat16))
    assert torch.equal(du1, (dh.float() * u2.float() * sig1 * (1.0 + u1.float() * (1.0 - sig1))).to(torch.bfloat16))
    assert torch.equal(du1_n, du1) and torch.equal(du2_n, du2)

    # Empty n_rows=0 edge case.
    s0, sy0 = sonic._shared_sigmoid_gate_fwd(se[:0], sg_logits[:0], torch.bfloat16)
    dse0, dz0 = sonic._shared_sigmoid_gate_bwd(do_half[:0], se[:0], s0, torch.bfloat16)
    h0, du10, du20 = sonic._shared_swiglu_bwd_h(u1[:0], u2[:0], dh[:0], need_h=True, compute_dtype=torch.bfloat16)
    assert s0.shape == (0, 1) and sy0.shape == (0, h_dim)
    assert dse0.shape == (0, h_dim) and dz0.shape == (0, 1)
    assert h0 is not None and h0.shape == (0, m_dim) and du10.shape == (0, m_dim) and du20.shape == (0, m_dim)


def test_quack_direct_fns_unlocks_gemm_gated_and_dgated_split_and_interleaved(monkeypatch: pytest.MonkeyPatch):
    """Verify ``probe_quack_capabilities`` probes and enables ``gemm_gated`` + ``gemm_dgated`` EVEN when direct
    QuACK kernels exist, supports both split-half & interleaved preact and both ``(preact, postact)`` &
    ``(postact, preact)`` tuple return orders, and preserves exact adjoint parity."""
    for interleaved, swap_tuple in ((False, False), (True, True)):
        sonic._quack_caps_cache.clear()
        sonic._quack_direct_plan_cache.clear()
        gated_calls = {"fwd": 0, "bwd": 0}

        def _exec_direct(a, b_nk, d_out, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, **_kw):
            if cu_seqlens_m is not None:
                ref = sonic._ref_varlen_m_fp32(a, b_nk.mT, cu_seqlens_m, a_idx=A_idx).to(d_out.dtype)
                d_out.copy_(ref)
            else:
                ref = sonic._ref_varlen_k_fp32(a.t(), b_nk.mT, cu_seqlens_k, a_idx=A_idx).to(d_out.dtype)
                d_out.copy_(ref)

        def _fake_direct_gemm(a, b_nk, d_out, _c, *args, **_kw):
            del args
            _exec_direct(a, b_nk, d_out, **_kw)
            return "mock_plan"

        def _fake_run_plan(_plan, a, b_nk, d_out, _c, *args, **_kw):
            del args
            _exec_direct(a, b_nk, d_out, **_kw)

        def _fake_gemm_gated(
            A,
            B,
            C=None,
            *,
            activation="swiglu",
            cu_seqlens_m=None,
            A_idx=None,
            concat_layout=None,
            store_preact=True,
            **_kw,
        ):
            assert activation == "swiglu" and store_preact is True
            gated_calls["fwd"] += 1
            pre = sonic._ref_varlen_m_fp32(A, B, cu_seqlens_m, a_idx=A_idx).to(A.dtype)
            half = pre.shape[-1] // 2
            g = pre[:, :half].float()
            u = pre[:, half:].float()
            act = (F.silu(g) * u).to(A.dtype)
            pre_out = torch.stack([pre[:, :half], pre[:, half:]], dim=-1).reshape_as(pre) if interleaved else pre
            return (act, pre_out) if swap_tuple else (pre_out, act)

        def _fake_gemm_dgated(
            A,
            B,
            C=None,
            *,
            activation="swiglu",
            cu_seqlens_m=None,
            A_idx=None,
            colvec_scale=None,
            colvec_reduce=False,
            concat_layout=None,
            **_kw,
        ):
            assert activation == "swiglu"
            gated_calls["bwd"] += 1
            da_tilde = sonic._ref_varlen_m_fp32(A, B, cu_seqlens_m, a_idx=A_idx).to(A.dtype)
            dh = torch.empty_like(C)
            a_prime = torch.empty((C.shape[0], C.shape[1] // 2), dtype=A.dtype)
            ds = sonic._sonic_dswiglu_ds_aprime(
                C, da_tilde, colvec_scale, dh_out=dh, a_prime_out=a_prime, interleaved_preact=interleaved
            )
            return dh, a_prime, ds

        direct_pair = (_fake_direct_gemm, _fake_run_plan)
        caps = sonic.probe_quack_capabilities(
            torch.device("cpu"),
            torch.bfloat16,
            direct_override=direct_pair,
            gated_override=(_fake_gemm_gated, _fake_gemm_dgated, None),
        )
        assert caps.available
        assert caps.direct_fns == direct_pair
        assert caps.supports_gemm_gated_swiglu is True
        assert caps.gemm_gated_interleaved is interleaved
        assert caps.supports_gemm_dgated_swiglu is True
        assert gated_calls["fwd"] >= 2 and gated_calls["bwd"] >= 2

        # Verify _call_quack_gemm_gated_fc1 returns (preact [M, 2*mid], act [M, mid]) even under swapped return order!
        rx_c = torch.randn((8, 128), dtype=torch.bfloat16)
        w1_c = torch.randn((2, 128, 256), dtype=torch.bfloat16)
        cu_c = torch.tensor([0, 4, 8], dtype=torch.int32)
        s_tok_c = torch.arange(8, dtype=torch.long)
        gu_out, act_out = sonic._call_quack_gemm_gated_fc1(caps, rx_c, w1_c, cu_c, s_tok_c, s_tok_c.to(torch.int32))
        assert gu_out.shape == (8, 256) and act_out.shape == (8, 128)

        # Verify _sonic_dswiglu_ds_aprime interleaved_preact parity against split-half.
        torch.manual_seed(91 + int(interleaved))
        gu_split = torch.randn((32, 64), dtype=torch.bfloat16)
        gu_inter = torch.stack([gu_split[:, :32], gu_split[:, 32:]], dim=-1).reshape_as(gu_split)
        da = torch.randn((32, 32), dtype=torch.bfloat16)
        sw = torch.rand((32,), dtype=torch.float32)

        dh_s = torch.empty_like(gu_split)
        ap_s = torch.empty((32, 32), dtype=torch.bfloat16)
        ds_s = sonic._sonic_dswiglu_ds_aprime(
            gu_split, da, sw, dh_out=dh_s, a_prime_out=ap_s, interleaved_preact=False
        )

        dh_i = torch.empty_like(gu_split)
        ap_i = torch.empty((32, 32), dtype=torch.bfloat16)
        ds_i = sonic._sonic_dswiglu_ds_aprime(gu_inter, da, sw, dh_out=dh_i, a_prime_out=ap_i, interleaved_preact=True)
        assert torch.equal(dh_i, dh_s)
        assert torch.equal(ap_i, ap_s)
        torch.testing.assert_close(ds_i, ds_s, atol=1e-6, rtol=1e-6)


def test_expert_bf16_weight_cache_version_reuse_ring_downgrade_and_fence(monkeypatch: pytest.MonkeyPatch):
    """Verify ``_ExpertBF16WeightCache`` caches by ``_version`` with in-place reuse on optimizer update, downgrades
    to a small ring at long sequences (``>4096`` tokens), and executes ``pre_expert_weight_fence`` in Split-Sandwich."""
    monkeypatch.setenv("HALO_BF16_EXPERT_WEIGHT_CACHE", "1")
    cache = sonic._ExpertBF16WeightCache()
    w1 = torch.nn.Parameter(torch.randn((4, 32, 64), dtype=torch.float32))
    w2 = torch.nn.Parameter(torch.randn((4, 32, 64), dtype=torch.float32))

    # First lookup caches BF16 cast; second lookup with unchanged _version hits same tensor object!
    b1 = cache.get(w1, torch.bfloat16, n_tokens=4096)
    b1_again = cache.get(w1, torch.bfloat16, n_tokens=4096)
    assert b1 is b1_again
    assert torch.equal(b1, w1.to(torch.bfloat16))

    # Optimizer in-place update bumps w1._version -> reuses the exact same BF16 buffer in-place (zero alloc churn!).
    orig_ptr = b1.data_ptr()
    with torch.no_grad():
        w1.add_(0.25)
    b1_updated = cache.get(w1, torch.bfloat16, n_tokens=4096)
    assert b1_updated.data_ptr() == orig_ptr
    assert torch.equal(b1_updated, w1.to(torch.bfloat16))

    # Long-context ring cap: tighten cap to 1 tensor's size -> second tensor evicts first cleanly.
    one_bytes = w1.numel() * 2
    monkeypatch.setattr(sonic, "_BF16_WEIGHT_CACHE_RING_BYTES", one_bytes)
    cache.clear()
    _ = cache.get(w1, torch.bfloat16, n_tokens=16384)
    assert len(cache._entries) == 1
    _ = cache.get(w2, torch.bfloat16, n_tokens=16384)
    assert (
        len(cache._entries) == 1
        and (id(w2), torch.bfloat16) in cache._entries
        and (id(w1), torch.bfloat16) not in cache._entries
    )

    # Verify pre_expert_weight_fence runs AFTER shared_expert half-0 and BEFORE routed expert weight lookup.
    events: list[str] = []
    orig_get_cached = sonic._get_cached_bf16_weight
    monkeypatch.setattr(
        sonic,
        "_get_cached_bf16_weight",
        lambda p, dt, **kw: events.append("expert_weight") or orig_get_cached(p, dt, **kw),
    )
    orig_shared_half = sonic._shared_gated_swiglu_half_fwd
    monkeypatch.setattr(
        sonic,
        "_shared_gated_swiglu_half_fwd",
        lambda *a, **kw: events.append("shared_half") or orig_shared_half(*a, **kw),
    )

    class _MockEvt:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.event = object()

        def current_stream_wait(self) -> None:
            events.append(f"wait:{self.tag}")

    class _MockBuf:
        num_nvlink_ranks = 8

        def capture(self):
            events.append("capture")
            return _MockEvt("prev")

        def dispatch(
            self,
            x_in,
            *,
            topk_idx=None,
            topk_weights=None,
            num_experts=None,
            num_max_tokens_per_rank=None,
            num_sms=None,
            num_qps=None,
            handle=None,
            previous_event=None,
            async_with_compute_stream=False,
            allocate_on_comm_stream=False,
            do_cpu_sync=None,
        ):
            assert previous_event.tag == "prev" and async_with_compute_stream and allocate_on_comm_stream
            if handle is None:
                events.append("dispatch_async")
                assert do_cpu_sync == expected_sync
                counts = [int((topk_idx == e).sum().item()) for e in range(num_experts)]
                h = types.SimpleNamespace(num_recv_tokens_per_expert_list=counts)
                return x_in.clone(), topk_idx.clone(), topk_weights.clone(), h, _MockEvt("dispatch")
            return x_in.clone(), None, None, None, _MockEvt("combine_bwd")

        def combine(
            self,
            x_out,
            *,
            handle=None,
            topk_weights=None,
            num_qps=None,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            del handle, num_qps, previous_event, async_finish, allocate_on_comm_stream
            events.append("combine_async")
            return x_out.clone(), (topk_weights.clone() if topk_weights is not None else None), _MockEvt("combine")

    mock_dispatcher = types.SimpleNamespace(
        _noop=False,
        backend=types.SimpleNamespace(
            buffer=_MockBuf(),
            _arena=types.SimpleNamespace(capacity=64),
            _resolved_num_sms=14,
            _d=types.SimpleNamespace(num_experts=2),
            _pad=lambda t: t,
            _slice=lambda t: t,
        ),
    )

    torch.manual_seed(17)
    x = torch.randn((8, 16), dtype=torch.bfloat16)
    top_idx = torch.zeros((8, 2), dtype=torch.long)
    top_w = torch.full((8, 2), 0.5, dtype=torch.float32)
    ew1 = torch.randn((2, 16, 16), dtype=torch.float32)
    ew2 = torch.randn((2, 8, 16), dtype=torch.float32)
    sg = torch.randn((8, 16), dtype=torch.bfloat16)
    su = torch.randn((8, 16), dtype=torch.bfloat16)
    sd = torch.randn((16, 8), dtype=torch.bfloat16)
    ssg = torch.randn((1, 16), dtype=torch.bfloat16)

    upstream = torch.randn_like(x)
    results = []
    for flag, nvlink_ranks, prequeued in (("0", 8, False), ("1", 8, True), ("1", 4, False)):
        monkeypatch.setenv("HALO_QWEN3_5_EP_PREQUEUE_SHARED", flag)
        mock_dispatcher.backend.buffer.num_nvlink_ranks = nvlink_ranks
        expected_sync = True if prequeued else None
        events.clear()
        inputs = [t.detach().clone().requires_grad_() for t in (x, top_w, ew1, ew2, sg, su, sd, ssg)]
        out = sonic.qwen3_5_split_sandwich_moe_forward(
            inputs[0],
            top_idx,
            *inputs[1:],
            mock_dispatcher,
            2,
            8,
            torch.bfloat16,
            allow_async=True,
            pre_expert_weight_fence=lambda: events.append("fence"),
        )
        expected_order = ["shared_half", "dispatch_async"] if prequeued else ["dispatch_async", "shared_half"]
        assert events[:5] == ["capture", *expected_order, "fence", "expert_weight"]
        assert events.count("shared_half") == 2
        assert out.shape == (8, 16)
        results.append((out, *torch.autograd.grad(out, inputs, upstream)))
    for result in results[1:]:
        for actual, expected in zip(result, results[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
