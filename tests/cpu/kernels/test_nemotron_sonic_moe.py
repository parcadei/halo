"""CPU and mock-QuACK unit tests for Hopper SM90 QuACK grouped-GEMM probing, ``grouped_mm`` dispatch, and
exact-adjoint gateless ``ReLU^2`` SonicMoE (``halo/kernels/nemotron_sonic_moe.py``)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.mamba2_ssd import warm_mamba2_ssd_kernels
from halo.kernels.nemotron_sonic_moe import (
    QUACK_MIN_GEMM_DIM,
    QuackCaps,
    _alloc_varlen_k_out,
    _grouped_mm_varlen_k_eager,
    _grouped_mm_varlen_m_eager,
    _MoEScratchArena,
    clear_moe_scratch_arena,
    nemotron_sonic_moe_grouped,
    nemotron_split_sandwich_moe_forward,
    probe_quack_gemm,
    quack_try_varlen_k,
    quack_try_varlen_m,
    reset_quack_caps_cache,
)


def _eager_relu2_moe(
    tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference gateless ReLU^2 MoE matching ``EPNemotronHMoELayer`` semantics (including -1 non-local padding)."""
    tok_c = tokens.to(output_dtype)
    w1_c = w1.to(output_dtype)
    w2_c = w2.to(output_dtype)
    sw_c = weights.to(output_dtype)
    out = torch.zeros_like(tok_c)
    for e in range(num_local_experts):
        tok_idx, k_idx = torch.where(experts == e)
        if tok_idx.numel() == 0:
            continue
        u = tok_c.index_select(0, tok_idx) @ w1_c[e]
        a = F.relu(u.float()).square().to(output_dtype)
        y = a @ w2_c[e]
        w_e = sw_c[tok_idx, k_idx].unsqueeze(-1)
        out = out.index_add(0, tok_idx, (y.float() * w_e.float()).to(output_dtype))
    return out


class _StrictMockQuackGemm:
    """Strict mock of ``quack.gemm_interface.gemm`` enforcing exact ``quack-kernels==0.6.4`` contracts:
    - ``cu_seqlens_m``, ``cu_seqlens_k``, ``A_idx``, ``batch_idx_permute`` MUST be ``torch.int32``.
    - Supports fault injection for stale TMA pointer reuse, unzeroed empty experts, m-major output view rejection,
      and ``batch_idx_permute`` rejection on ``varlen_k``."""

    def __init__(
        self,
        *,
        stale_call2: bool = False,
        zero_empty_varlen_k: bool = True,
        reject_mmajor_out: bool = False,
        reject_bperm_k: bool = False,
    ) -> None:
        self.stale_call2 = stale_call2
        self.zero_empty_varlen_k = zero_empty_varlen_k
        self.reject_mmajor_out = reject_mmajor_out
        self.reject_bperm_k = reject_bperm_k
        self.calls: list[dict] = []
        self._first_m_out: torch.Tensor | None = None

    def __call__(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        out: torch.Tensor,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
        tuned: bool = True,
        config=None,
    ) -> None:
        assert tuned is False, "Hot path and probe must pass tuned=False to prevent mid-training autotuning."
        if cu_seqlens_m is not None and cu_seqlens_m.dtype != torch.int32:
            raise ValueError(f"Mismatched Tensor on varlen_args[0]: expected dtype=int32, got {cu_seqlens_m.dtype}")
        if cu_seqlens_k is not None and cu_seqlens_k.dtype != torch.int32:
            raise ValueError(f"Mismatched Tensor on varlen_args[1]: expected dtype=int32, got {cu_seqlens_k.dtype}")
        if A_idx is not None and A_idx.dtype != torch.int32:
            raise ValueError(f"Mismatched Tensor on varlen_args[2]: expected dtype=int32, got {A_idx.dtype}")
        if batch_idx_permute is not None and batch_idx_permute.dtype != torch.int32:
            raise ValueError(f"batch_idx_permute must be int32, got {batch_idx_permute.dtype}")

        self.calls.append(
            {
                "mode": "varlen_m" if cu_seqlens_m is not None else "varlen_k",
                "has_a_idx": A_idx is not None,
                "has_bperm": batch_idx_permute is not None,
                "out_shape": tuple(out.shape),
                "config": config,
            }
        )

        if cu_seqlens_m is not None:
            if self.stale_call2 and self._first_m_out is not None and self._first_m_out.shape == out.shape:
                out.copy_(self._first_m_out)
                return
            offs = cu_seqlens_m[1:]
            src = A.index_select(0, A_idx.long()) if A_idx is not None else A
            res = _grouped_mm_varlen_m_eager(src, B, offs)
            out.copy_(res)
            if self._first_m_out is None:
                self._first_m_out = res.clone()
            return

        assert cu_seqlens_k is not None
        if self.reject_bperm_k and batch_idx_permute is not None:
            raise RuntimeError("batch_idx_permute unsupported on varlen_k")
        if self.reject_mmajor_out and out.stride(-1) != 1:
            raise RuntimeError("m-major output view unsupported")
        offs = cu_seqlens_k[1:]
        src_rows = A.T
        if A_idx is not None:
            src_rows = src_rows.index_select(0, A_idx.long())
        res = _grouped_mm_varlen_k_eager(src_rows.T, B, offs)
        starts = cu_seqlens_k[:-1].tolist()
        ends = cu_seqlens_k[1:].tolist()
        for e, (s, en) in enumerate(zip(starts, ends, strict=True)):
            if en > s or self.zero_empty_varlen_k:
                out[e].copy_(res[e])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_sonic_moe_exact_adjoint_parity_with_empty_experts_and_padding(dtype: torch.dtype, weight_dtype: torch.dtype):
    """Forward and all 4 gradients (dx, dW1, dW2, ds) match eager gateless ReLU^2 MoE across empty experts,
    DeepEP -1 non-local slots, wire-padded row stride, and fp32 master expert weights."""
    if dtype == torch.float32 and weight_dtype == torch.bfloat16:
        pytest.skip("Output precision never exceeds master weight precision in practice.")
    torch.manual_seed(42)
    n_tok, hidden, wire_hidden, inter, num_experts, top_k = 17, 32, 48, 40, 5, 3

    raw_x = (torch.randn(n_tok, wire_hidden, dtype=dtype) * 0.25).requires_grad_(True)
    raw_x_ref = raw_x.detach().clone().requires_grad_(True)
    w1 = (torch.randn(num_experts, hidden, inter, dtype=weight_dtype) * 0.2).requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2 = (torch.randn(num_experts, inter, hidden, dtype=weight_dtype) * 0.2).requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)

    # Experts 0 and 3 are strictly empty; include -1 non-local DeepEP slots.
    choices = torch.tensor([-1, 1, 2, 4], dtype=torch.long)
    experts = choices[torch.randint(0, len(choices), (n_tok, top_k))]
    experts[0, :] = -1  # Entire token routed off-rank
    weights = (torch.rand(n_tok, top_k, dtype=torch.float32) * 0.8 + 0.1).requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)

    counts = tuple(int((experts == e).sum().item()) for e in range(num_experts))
    assert counts[0] == 0 and counts[3] == 0

    grad_out = torch.randn(n_tok, hidden, dtype=dtype) * 0.3

    out = nemotron_sonic_moe_grouped(
        raw_x[:, :hidden], w1, w2, experts, weights, num_experts, dtype, recv_counts=counts, ep_size=8
    )
    out.backward(grad_out)

    out_ref = _eager_relu2_moe(raw_x_ref[:, :hidden], w1_ref, w2_ref, experts, weights_ref, num_experts, dtype)
    out_ref.backward(grad_out)

    atol = 1e-4 if dtype == torch.float32 else 3e-2
    assert torch.allclose(out.float(), out_ref.float(), atol=atol, rtol=atol)
    assert raw_x.grad.dtype == dtype
    assert w1.grad.dtype == weight_dtype
    assert w2.grad.dtype == weight_dtype
    assert weights.grad.dtype == torch.float32

    assert torch.allclose(raw_x.grad.float(), raw_x_ref.grad.float(), atol=atol, rtol=atol)
    assert torch.allclose(w1.grad.float(), w1_ref.grad.float(), atol=atol, rtol=atol)
    assert torch.allclose(w2.grad.float(), w2_ref.grad.float(), atol=atol, rtol=atol)
    assert torch.allclose(weights.grad.float(), weights_ref.grad.float(), atol=atol, rtol=atol)

    # Empty experts MUST have exact 0.0 gradients.
    assert torch.count_nonzero(w1.grad[0]).item() == 0
    assert torch.count_nonzero(w1.grad[3]).item() == 0
    assert torch.count_nonzero(w2.grad[0]).item() == 0
    assert torch.count_nonzero(w2.grad[3]).item() == 0


def test_sonic_moe_zero_valid_tokens_returns_exact_zeros():
    """An EP rank receiving only -1 (non-local) slots or 0 tokens returns exact zero output and zero grads."""
    torch.manual_seed(7)
    w1 = torch.randn(4, 16, 24, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(4, 24, 16, dtype=torch.bfloat16, requires_grad=True)
    tokens = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad=True)
    experts = torch.full((5, 2), -1, dtype=torch.long)
    weights = torch.ones((5, 2), dtype=torch.float32, requires_grad=True)

    out = nemotron_sonic_moe_grouped(
        tokens, w1, w2, experts, weights, 4, torch.bfloat16, recv_counts=(0, 0, 0, 0), ep_size=8
    )
    assert torch.count_nonzero(out).item() == 0
    out.sum().backward()
    assert torch.count_nonzero(tokens.grad).item() == 0
    assert torch.count_nonzero(w1.grad).item() == 0
    assert torch.count_nonzero(w2.grad).item() == 0
    assert torch.count_nonzero(weights.grad).item() == 0


@pytest.mark.parametrize(
    ("req_x", "req_w1", "req_w2", "req_s"),
    [
        (True, False, False, True),
        (False, True, True, False),
        (True, True, False, False),
        (False, False, True, True),
    ],
)
def test_sonic_moe_selective_requires_grad(req_x: bool, req_w1: bool, req_w2: bool, req_s: bool):
    """Selective requires_grad subsets match eager autograd with no missing or stray grads."""
    torch.manual_seed(11)
    x = torch.randn(8, 16, requires_grad=req_x)
    x_ref = x.detach().clone().requires_grad_(req_x)
    w1 = torch.randn(3, 16, 24, requires_grad=req_w1)
    w1_ref = w1.detach().clone().requires_grad_(req_w1)
    w2 = torch.randn(3, 24, 16, requires_grad=req_w2)
    w2_ref = w2.detach().clone().requires_grad_(req_w2)
    experts = torch.randint(0, 3, (8, 2))
    s = torch.rand(8, 2, requires_grad=req_s)
    s_ref = s.detach().clone().requires_grad_(req_s)
    grad_out = torch.randn(8, 16)

    out = nemotron_sonic_moe_grouped(x, w1, w2, experts, s, 3, torch.float32, recv_counts=None, ep_size=1)
    out.backward(grad_out)
    out_ref = _eager_relu2_moe(x_ref, w1_ref, w2_ref, experts, s_ref, 3, torch.float32)
    out_ref.backward(grad_out)

    for got_t, ref_t, req in ((x, x_ref, req_x), (w1, w1_ref, req_w1), (w2, w2_ref, req_w2), (s, s_ref, req_s)):
        if req:
            assert got_t.grad is not None
            assert torch.allclose(got_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4)
        else:
            assert got_t.grad is None


def test_sonic_moe_ep_missing_recv_counts_raises():
    tokens = torch.randn(4, 16, dtype=torch.bfloat16)
    w1 = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    w2 = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    experts = torch.zeros((4, 1), dtype=torch.long)
    weights = torch.ones((4, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="receive counts"):
        nemotron_sonic_moe_grouped(tokens, w1, w2, experts, weights, 2, torch.bfloat16, recv_counts=None, ep_size=8)


def test_quack_probe_strict_int32_happy_and_no_grad_safe():
    """Probe passes strict int32 checks under normal, no_grad, and inference_mode contexts."""
    mock = _StrictMockQuackGemm()
    with torch.no_grad():
        caps = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.gemm_fn is mock
    assert caps.pass_tuned_false is True
    assert caps.varlen_m_ok is True
    assert caps.varlen_m_gather_a_ok is True
    assert caps.varlen_k_gather_a_ok is True
    assert caps.varlen_k_dw2_view_ok is True
    assert caps.varlen_k_plain_ok is True
    assert caps.supports_batch_permute_m is True
    assert caps.supports_batch_permute_k is True
    assert caps.zeros_empty_varlen_k is True
    assert caps.zeros_empty_varlen_k_plain is True

    with torch.inference_mode():
        caps2 = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps2.varlen_m_gather_a_ok is True


def test_quack_probe_catches_stale_tma_pointer_on_call_2():
    """Two-call distinct-buffer check disables QuACK when call 1 reuses call 0's output/pointer."""
    mock = _StrictMockQuackGemm(stale_call2=True)
    caps = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.varlen_m_ok is False
    assert caps.varlen_m_gather_a_ok is False


def test_quack_probe_handles_unzeroed_empty_experts_and_rejected_mmajor_view_and_bperm_k():
    """Probe detects unzeroed empty experts, m-major view rejection, and varlen_k batch_idx_permute rejection
    while still keeping every verified capability active."""
    mock = _StrictMockQuackGemm(zero_empty_varlen_k=False, reject_mmajor_out=True, reject_bperm_k=True)
    caps = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.varlen_m_ok is True
    assert caps.varlen_m_gather_a_ok is True
    assert caps.supports_batch_permute_m is True
    assert caps.supports_batch_permute_k is False
    assert caps.varlen_k_gather_a_ok is True
    assert caps.zeros_empty_varlen_k is False
    assert caps.varlen_k_dw2_view_ok is False
    assert caps.varlen_k_dw2_tbuf_ok is True
    assert caps.varlen_k_plain_ok is True
    assert caps.zeros_empty_varlen_k_plain is False


def test_quack_try_helpers_respect_min_dim_and_cpu_guard():
    """Narrow LoRA shapes (< QUACK_MIN_GEMM_DIM) and non-CUDA tensors return None so F.grouped_mm handles them."""
    mock = _StrictMockQuackGemm()
    caps = QuackCaps(gemm_fn=mock, pass_tuned_false=True, varlen_m_ok=True, varlen_k_plain_ok=True)
    a = torch.randn(16, QUACK_MIN_GEMM_DIM, dtype=torch.bfloat16)
    b_narrow = torch.randn(2, QUACK_MIN_GEMM_DIM, 32, dtype=torch.bfloat16)
    offs = torch.tensor([8, 16], dtype=torch.int32)
    assert quack_try_varlen_m(a, b_narrow, offs, caps=caps) is None
    assert quack_try_varlen_k(a.T, b_narrow[0, :16], offs, caps=caps) is None
    assert len(mock.calls) == 0


def test_grouped_mm_cpu_path_unaffected_and_warm_mamba2_accepts_dtype(monkeypatch):
    """CPU grouped_mm keeps delegating cleanly to F.grouped_mm, and warm_mamba2_ssd_kernels accepts optional dtype."""
    reset_quack_caps_cache()
    called = {"count": 0}

    def fake_f_grouped_mm(a, b, offs=None):
        called["count"] += 1
        assert offs is not None and offs.dtype == torch.int32
        if a.dim() == 2 and b.dim() == 3:
            return _grouped_mm_varlen_m_eager(a, b, offs)
        return _grouped_mm_varlen_k_eager(a, b, offs)

    monkeypatch.setattr(F, "grouped_mm", fake_f_grouped_mm)
    a = torch.randn(6, 16, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(2, 16, 16, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)
    y = grouped_mm(a, b, offs=offs)
    y.float().sum().backward()
    assert called["count"] == 3
    assert a.grad is not None and b.grad is not None

    # Trap D regression test: dtype kwarg accepted without TypeError (no-op on CPU).
    warm_mamba2_ssd_kernels(torch.device("cpu"), 64, 64, 128, 8, 128, dtype=torch.bfloat16)
    warm_mamba2_ssd_kernels(torch.device("cpu"), 64, 64, 128, 8, 128, dtype=torch.float32)


def test_get_quack_caps_gates_strictly_to_sm90_hopper(monkeypatch):
    """QuACK capability resolution activates ONLY on SM90 (major == 9), keeping SM80/SM89 and SM100+ on F.grouped_mm."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    reset_quack_caps_cache()
    mock = _StrictMockQuackGemm()
    monkeypatch.setattr(sm, "_quack_gemm_loader", lambda: mock)

    # Simulate SM80 (Ampere) and SM100 (Blackwell) -> must return disabled without even calling probe.
    for cap in ((8, 0), (8, 9), (10, 0), (10, 3)):
        reset_quack_caps_cache()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0, c=cap: c)
        caps = sm.get_quack_caps(torch.device("cuda", 0), torch.bfloat16)
        assert caps.gemm_fn is None
        assert len(mock.calls) == 0

    reset_quack_caps_cache()


def test_quack_probe_auto_import_and_explicit_2wg_config_selection(monkeypatch):
    """probe_quack_gemm(device=..., dtype=...) auto-imports gemm_fn when omitted and selects explicit 2-warpgroup
    GemmConfig presets (never config=None 1-WG default)."""
    from dataclasses import dataclass  # noqa: PLC0415

    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    @dataclass(frozen=True)
    class _MockGemmConfig:
        tile_m: int = 128
        tile_n: int = 192
        cluster_m: int = 2
        cluster_n: int = 1
        pingpong: bool = True
        max_swizzle_size: int = 8
        raster_order: int = 1

    mock = _StrictMockQuackGemm()
    monkeypatch.setattr(sm, "_quack_direct_loader", lambda: None)
    monkeypatch.setattr(sm, "_quack_gemm_loader", lambda: mock)
    monkeypatch.setattr(sm, "_quack_config_cls_loader", lambda: _MockGemmConfig)
    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (None, None))

    caps = probe_quack_gemm(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.direct_fns is None
    assert caps.gemm_fn is mock
    assert caps.varlen_m_ok is True
    assert caps.varlen_m_gather_a_ok is True
    assert caps.varlen_k_gather_a_ok is True
    assert isinstance(caps.cfg_varlen_m, _MockGemmConfig)
    assert caps.cfg_varlen_m.pingpong is True
    assert caps.cfg_varlen_m.cluster_m == 2
    assert isinstance(caps.cfg_varlen_k_gather, _MockGemmConfig)
    assert caps.cfg_varlen_k_gather.tile_m == 256
    assert caps.cfg_varlen_k_gather.pingpong is False
    assert all(call["config"] is not None for call in mock.calls)


def test_quack_probe_fused_gemm_act_and_dact_happy_and_fault_rejection(monkeypatch):
    """Fused WGMMA gemm_act / gemm_dact ('relu_sq') probes verify exact scaling & colvec_reduce parity and reject
    mismatched epilogues cleanly while keeping plain gemm active."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    mock = _StrictMockQuackGemm()

    def _mock_gemm_act(
        A,
        B,
        *,
        out=None,
        postact_out=None,
        activation="relu_sq",
        store_preact=True,
        cu_seqlens_m=None,
        A_idx=None,
        batch_idx_permute=None,
        tuned=True,
        config=None,
    ):
        assert tuned is False and activation == "relu_sq" and store_preact is True
        offs = cu_seqlens_m[1:]
        src = A.index_select(0, A_idx.long()) if A_idx is not None else A
        u = _grouped_mm_varlen_m_eager(src, B, offs)
        out.copy_(u)
        postact_out.copy_(F.relu(u.float()).square().to(postact_out.dtype))
        return out, postact_out

    def _make_mock_gemm_dact(*, bad_reduce: bool = False):
        def _mock_gemm_dact(
            A,
            B,
            *,
            preact=None,
            activation="relu_sq",
            colvec_scale=None,
            colvec_reduce=False,
            cu_seqlens_m=None,
            A_idx=None,
            batch_idx_permute=None,
            tuned=True,
            config=None,
        ):
            assert tuned is False and activation == "relu_sq"
            offs = cu_seqlens_m[1:]
            src = A.index_select(0, A_idx.long()) if A_idx is not None else A
            da = _grouped_mm_varlen_m_eager(src, B, offs)
            u_f = preact.float()
            relu_u = F.relu(u_f)
            a_f = relu_u * relu_u
            w_f = colvec_scale.float().unsqueeze(-1) if colvec_scale is not None else 1.0
            du = (2.0 * relu_u * (da.float() * w_f)).to(preact.dtype)
            aw = (a_f * w_f).to(preact.dtype)
            if colvec_reduce:
                ds = (da.float() * a_f).sum(dim=-1)
                if bad_reduce:
                    ds = ds * 0.5
                return du, aw, ds.to(preact.dtype)
            return du, aw

        return _mock_gemm_dact

    monkeypatch.setattr(sm, "_quack_config_cls_loader", lambda: None)
    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (_mock_gemm_act, _make_mock_gemm_dact(bad_reduce=False)))

    caps = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.gemm_act_fn is _mock_gemm_act
    assert caps.gemm_dact_fn is not None

    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (_mock_gemm_act, _make_mock_gemm_dact(bad_reduce=True)))
    caps_bad = probe_quack_gemm(mock, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps_bad.gemm_act_fn is _mock_gemm_act
    assert caps_bad.gemm_dact_fn is None
    assert caps_bad.varlen_m_ok is True


def test_moe_scratch_arena_256_row_bucketing_and_targeted_empty_zeroing(monkeypatch):
    """Scratch arena buckets row counts to 256-row multiples to prevent allocator churn, and _alloc_varlen_k_out
    zeroes ONLY explicitly empty experts rather than calling full torch.zeros."""
    arena = _MoEScratchArena()
    dev = torch.device("cpu")
    # CPU returns fresh tensor; verify 256-row bucketing by simulating non-capturing CUDA branch on CPU backing.
    t_cpu = arena.alloc_2d("y_exp", 100, 32, device=dev, dtype=torch.bfloat16)
    assert t_cpu.shape == (100, 32)

    orig_empty = torch.empty

    def _cpu_empty(shape, *, device=None, dtype=None):
        return orig_empty(shape, device="cpu", dtype=dtype)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    fake_cuda = torch.device("cuda", 0)
    t1 = arena.alloc_2d("y_exp", 100, 32, device=fake_cuda, dtype=torch.bfloat16)
    assert t1.shape == (100, 32)
    t2 = arena.alloc_2d("y_exp", 250, 32, device=fake_cuda, dtype=torch.bfloat16)
    assert t2.shape == (250, 32)
    assert t2.data_ptr() == t1.data_ptr(), "Within 256-row bucket must reuse exact same backing buffer."
    t3 = arena.alloc_2d("y_exp", 257, 32, device=fake_cuda, dtype=torch.bfloat16)
    assert t3.shape == (257, 32)
    assert arena._slots[("y_exp", 0, torch.bfloat16, 32)].shape[0] == 512
    arena.clear()
    assert len(arena._slots) == 0
    clear_moe_scratch_arena()
    monkeypatch.undo()

    # Targeted zeroing: experts 1 and 3 are empty -> must be strictly 0.0.
    out = _alloc_varlen_k_out(
        (5, 8, 8),
        device=dev,
        dtype=torch.float32,
        need_zero=True,
        empty_experts=(1, 3),
    )
    assert torch.count_nonzero(out[1]).item() == 0
    assert torch.count_nonzero(out[3]).item() == 0
    # When empty_experts is empty tuple, zeroing is skipped entirely.
    out_none_empty = _alloc_varlen_k_out(
        (4, 4, 4),
        device=dev,
        dtype=torch.float32,
        need_zero=True,
        empty_experts=(),
    )
    assert out_none_empty.shape == (4, 4, 4)


class _MockAsyncDeepEPDispatcher:
    """Strict mock of real ``_ElasticBackend`` + ``ElasticBuffer`` DeepEP dispatcher exercising 4/4 Split-Sandwich
    async dispatch/combine paths and enforcing ``allocate_on_comm_stream=True`` whenever ``async_finish=True``."""

    def __init__(self, num_experts: int) -> None:
        self._noop = False
        self.num_experts = num_experts
        self.events: list[str] = []
        self.backend = self._Backend(self)

    def _ensure_buffer(self, num_tokens: int, top_k: int) -> None:
        self.events.append(f"ensure_buffer:{num_tokens}x{top_k}")

    class _Handle:
        def __init__(self, counts: list[int]) -> None:
            self.num_recv_tokens_per_expert_list = counts

    class _Event:
        def __init__(self, log: list[str], tag: str) -> None:
            self._log = log
            self._tag = tag
            self.event = object()

        def current_stream_wait(self) -> None:
            self._log.append(f"wait:{self._tag}")

    class _Arena:
        capacity = 4096

    class _Buffer:
        def __init__(self, parent: _MockAsyncDeepEPDispatcher) -> None:
            self._parent = parent

        def capture(self):
            return self._parent._Event(self._parent.events, "capture")

        def dispatch(
            self,
            x: torch.Tensor,
            topk_idx: torch.Tensor | None = None,
            topk_weights: torch.Tensor | None = None,
            *,
            num_experts: int | None = None,
            num_max_tokens_per_rank: int | None = None,
            handle=None,
            previous_event=None,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
            num_sms: int = 20,
            num_qps: int = 0,
        ):
            if async_finish:
                assert allocate_on_comm_stream is True, (
                    "allocate_on_comm_stream must be True whenever async_finish=True"
                )
            assert previous_event is not None
            if handle is not None:
                # Backward of combine_forward: ElasticBuffer.dispatch(padded_g, handle=handle, ...).
                self._parent.events.append("combine_bwd_async")
                return (
                    x.clone(),
                    None,
                    None,
                    None,
                    self._parent._Event(self._parent.events, "combine_bwd"),
                )
            self._parent.events.append("dispatch_fwd_async")
            counts = [int((topk_idx == e).sum().item()) for e in range(self._parent.num_experts)]
            h = self._parent._Handle(counts)
            return (
                x.clone(),
                topk_idx.clone(),
                topk_weights.clone(),
                h,
                self._parent._Event(self._parent.events, "dispatch_fwd"),
            )

        def combine(
            self,
            x: torch.Tensor,
            *,
            handle=None,
            topk_weights: torch.Tensor | None = None,
            previous_event=None,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
            num_qps: int = 0,
        ):
            if async_finish:
                assert allocate_on_comm_stream is True, (
                    "allocate_on_comm_stream must be True whenever async_finish=True"
                )
            assert previous_event is not None and handle is not None
            if "combine_bwd_async" in self._parent.events:
                self._parent.events.append("dispatch_bwd_async")
                gw = topk_weights.clone() if topk_weights is not None else None
                return x.clone(), gw, self._parent._Event(self._parent.events, "dispatch_bwd")
            self._parent.events.append("combine_fwd_async")
            return x.clone(), None, self._parent._Event(self._parent.events, "combine_fwd")

    class _Backend:
        def __init__(self, parent: _MockAsyncDeepEPDispatcher) -> None:
            self._d = parent
            self.buffer = parent._Buffer(parent)
            self._arena = parent._Arena()
            self._resolved_num_sms = 22

        @staticmethod
        def _pad(x: torch.Tensor) -> torch.Tensor:
            return x

        @staticmethod
        def _slice(x: torch.Tensor) -> torch.Tensor:
            return x


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_split_sandwich_moe_exact_6_grad_parity_and_4of4_async_order(dtype: torch.dtype, weight_dtype: torch.dtype):
    """4/4 Split-Sandwich matches eager routed ReLU^2 MoE + dense ReLU^2 shared_experts across all 6 gradients
    (dx, d_topk_weights, dW1, dW2, dW_shared_up, dW_shared_down) and executes all 4 async DeepEP windows in exact
    deterministic order with allocate_on_comm_stream=True."""
    if dtype == torch.float32 and weight_dtype == torch.bfloat16:
        pytest.skip("Output precision never exceeds master weight precision in practice.")
    torch.manual_seed(123)
    n_tok, hidden, inter, shared_inter, num_experts, top_k = 19, 32, 40, 48, 5, 3

    x = (torch.randn(n_tok, hidden, dtype=dtype) * 0.25).requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    w1 = (torch.randn(num_experts, hidden, inter, dtype=weight_dtype) * 0.2).requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2 = (torch.randn(num_experts, inter, hidden, dtype=weight_dtype) * 0.2).requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    wsu = (torch.randn(shared_inter, hidden, dtype=weight_dtype) * 0.2).requires_grad_(True)
    wsu_ref = wsu.detach().clone().requires_grad_(True)
    wsd = (torch.randn(hidden, shared_inter, dtype=weight_dtype) * 0.2).requires_grad_(True)
    wsd_ref = wsd.detach().clone().requires_grad_(True)

    # Experts 0 and 3 strictly empty + -1 non-local slots.
    choices = torch.tensor([-1, 1, 2, 4], dtype=torch.long)
    experts = choices[torch.randint(0, len(choices), (n_tok, top_k))]
    experts[0, :] = -1
    weights = (torch.rand(n_tok, top_k, dtype=torch.float32) * 0.8 + 0.1).requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    grad_out = torch.randn(n_tok, hidden, dtype=dtype) * 0.3

    disp = _MockAsyncDeepEPDispatcher(num_experts)
    out = nemotron_split_sandwich_moe_forward(
        x, experts, weights, w1, w2, wsu, wsd, disp, num_experts, 8, dtype, allow_async=True
    )
    out.backward(grad_out)

    # Eager reference: routed ReLU^2 MoE + dense ReLU^2 shared_experts.
    routed_ref = _eager_relu2_moe(x_ref, w1_ref, w2_ref, experts, weights_ref, num_experts, dtype)
    su_ref = F.linear(x_ref.to(dtype), wsu_ref.to(dtype))
    shared_ref = F.linear(F.relu(su_ref.float()).square().to(dtype), wsd_ref.to(dtype))
    out_ref = routed_ref + shared_ref
    out_ref.backward(grad_out)

    atol = 1e-4 if dtype == torch.float32 else 3.5e-2
    assert torch.allclose(out.float(), out_ref.float(), atol=atol, rtol=atol)
    for got, ref, name in (
        (x, x_ref, "dx"),
        (weights, weights_ref, "d_topk_weights"),
        (w1, w1_ref, "dW1"),
        (w2, w2_ref, "dW2"),
        (wsu, wsu_ref, "dW_shared_up"),
        (wsd, wsd_ref, "dW_shared_down"),
    ):
        assert got.grad is not None and got.grad.dtype == got.dtype, f"{name} dtype mismatch"
        assert torch.allclose(got.grad.float(), ref.grad.float(), atol=atol, rtol=atol), f"{name} parity mismatch"

    assert torch.count_nonzero(w1.grad[0]).item() == 0
    assert torch.count_nonzero(w1.grad[3]).item() == 0
    assert torch.count_nonzero(w2.grad[0]).item() == 0
    assert torch.count_nonzero(w2.grad[3]).item() == 0

    # Verify exact 4/4 async DeepEP schedule order.
    assert disp.events == [
        "dispatch_fwd_async",
        "wait:dispatch_fwd",
        "combine_fwd_async",
        "wait:combine_fwd",
        "combine_bwd_async",
        "wait:combine_bwd",
        "dispatch_bwd_async",
        "wait:dispatch_bwd",
    ]


def test_split_sandwich_moe_empty_rank_and_no_grad_eval():
    """All -1 empty rank returns exact shared_experts output/grads and zero expert grads; no_grad eval skips
    autograd graph construction cleanly."""
    torch.manual_seed(9)
    n_tok, hidden, inter, shared_inter, num_experts = 10, 16, 24, 24, 4
    x = (torch.randn(n_tok, hidden, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    w1 = (torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w2 = (torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    wsu = (torch.randn(shared_inter, hidden, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    wsu_ref = wsu.detach().clone().requires_grad_(True)
    wsd = (torch.randn(hidden, shared_inter, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    wsd_ref = wsd.detach().clone().requires_grad_(True)
    experts = torch.full((n_tok, 2), -1, dtype=torch.long)
    weights = torch.ones((n_tok, 2), dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(n_tok, hidden, dtype=torch.bfloat16) * 0.3

    disp = _MockAsyncDeepEPDispatcher(num_experts)
    out = nemotron_split_sandwich_moe_forward(
        x, experts, weights, w1, w2, wsu, wsd, disp, num_experts, 8, torch.bfloat16, allow_async=True
    )
    out.backward(grad_out)

    su_ref = F.linear(x_ref, wsu_ref)
    out_ref = F.linear(F.relu(su_ref.float()).square().to(torch.bfloat16), wsd_ref)
    out_ref.backward(grad_out)

    assert torch.allclose(out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)
    assert torch.allclose(wsu.grad.float(), wsu_ref.grad.float(), atol=3e-2, rtol=3e-2)
    assert torch.allclose(wsd.grad.float(), wsd_ref.grad.float(), atol=3e-2, rtol=3e-2)
    assert torch.count_nonzero(w1.grad).item() == 0
    assert torch.count_nonzero(w2.grad).item() == 0
    assert torch.count_nonzero(weights.grad).item() == 0

    disp_eval = _MockAsyncDeepEPDispatcher(num_experts)
    with torch.no_grad():
        out_eval = nemotron_split_sandwich_moe_forward(
            x.detach(),
            experts,
            weights.detach(),
            w1.detach(),
            w2.detach(),
            wsu.detach(),
            wsd.detach(),
            disp_eval,
            num_experts,
            8,
            torch.bfloat16,
            allow_async=True,
        )
    assert torch.allclose(out_eval.float(), out_ref.detach().float(), atol=2e-2, rtol=2e-2)


class _StrictMockDirectQuack:
    """Strict mock of ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` enforcing exact SM90 direct plan ABI:
    - ``B_nk`` MUST be transposed relative to ``gemm_interface`` (``(E, N, K)`` for ``varlen_m``, ``(N, K_tot)`` for
      ``varlen_k``).
    - Positional ``(tile_m, tile_n, cluster_m, cluster_n, 1)`` with ``cluster_n == 1`` and ``persistent=True``.
    - Strict ``torch.int32`` metadata tensors.
    - Tracks ``plan_builds`` vs ``plan_replays`` to prove symbolic plan caching across dynamic shapes."""

    def __init__(self, *, fail_all: bool = False) -> None:
        self.fail_all = fail_all
        self.plan_builds: list[dict] = []
        self.plan_replays: list[dict] = []

    def _exec(
        self,
        a: torch.Tensor,
        b_nk: torch.Tensor,
        out: torch.Tensor,
        *,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
    ) -> None:
        if cu_seqlens_m is not None and cu_seqlens_m.dtype != torch.int32:
            raise ValueError("cu_seqlens_m must be int32")
        if cu_seqlens_k is not None and cu_seqlens_k.dtype != torch.int32:
            raise ValueError("cu_seqlens_k must be int32")
        if A_idx is not None and A_idx.dtype != torch.int32:
            raise ValueError("A_idx must be int32")
        if batch_idx_permute is not None and batch_idx_permute.dtype != torch.int32:
            raise ValueError("batch_idx_permute must be int32")
        b_orig = b_nk.mT
        if cu_seqlens_m is not None:
            offs = cu_seqlens_m[1:]
            src = a.index_select(0, A_idx.long()) if A_idx is not None else a
            out.copy_(_grouped_mm_varlen_m_eager(src, b_orig, offs))
            return
        assert cu_seqlens_k is not None
        offs = cu_seqlens_k[1:]
        src_rows = a.T.index_select(0, A_idx.long()) if A_idx is not None else a.T
        out.copy_(_grouped_mm_varlen_k_eager(src_rows.T, b_orig, offs))

    def raw_gemm(
        self,
        a: torch.Tensor,
        b_nk: torch.Tensor,
        out: torch.Tensor,
        c: torch.Tensor | None,
        d_bias: torch.Tensor | None,
        tile_m: int,
        tile_n: int,
        cluster_m: int,
        cluster_n: int,
        cluster_k: int,
        *,
        pingpong: bool = False,
        persistent: bool = False,
        is_dynamic_persistent: bool = False,
        max_swizzle_size: int = 8,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
        use_tma_gather: bool = False,
    ) -> dict:
        if self.fail_all:
            raise RuntimeError("simulated direct plan failure")
        assert c is None and d_bias is None
        assert cluster_n == 1 and cluster_k == 1
        assert persistent is True and is_dynamic_persistent is False
        assert tile_m in (128, 256) and tile_n in (128, 160, 192, 256)
        plan = {
            "tile": (tile_m, tile_n, cluster_m, cluster_n, pingpong),
            "mode": "varlen_m" if cu_seqlens_m is not None else "varlen_k",
            "has_a_idx": A_idx is not None,
            "has_bperm": batch_idx_permute is not None,
        }
        self.plan_builds.append(plan)
        self._exec(
            a,
            b_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )
        return plan

    def run_gemm_plan(
        self,
        plan: dict,
        a: torch.Tensor,
        b_nk: torch.Tensor,
        out: torch.Tensor,
        c: torch.Tensor | None,
        *,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
    ) -> None:
        assert c is None
        self.plan_replays.append(plan)
        self._exec(
            a,
            b_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )


def test_quack_direct_gemm_and_run_gemm_plan_symbolic_cache_and_2wg_dispatch(monkeypatch):
    """Direct ``quack.gemm.gemm`` + ``run_gemm_plan`` passes B.mT + explicit 2-WG ``128x192_pp`` tiles, passes all
    varlen_m/varlen_k/dw2_view checks, and replays cached symbolic plans with zero rebuilds across dynamic shapes."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    reset_quack_caps_cache()
    direct = _StrictMockDirectQuack()
    monkeypatch.setattr(sm, "_quack_direct_loader", lambda: (direct.raw_gemm, direct.run_gemm_plan))
    monkeypatch.setattr(sm, "_quack_gemm_loader", lambda: None)
    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (None, None))

    caps = probe_quack_gemm(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.direct_fns == (direct.raw_gemm, direct.run_gemm_plan)
    assert caps.varlen_m_ok is True
    assert caps.varlen_m_gather_a_ok is True
    assert caps.varlen_k_plain_ok is True
    assert caps.varlen_k_gather_a_ok is True
    assert caps.varlen_k_dw2_view_ok is True
    assert caps.zeros_empty_varlen_k is True
    assert caps.zeros_empty_varlen_k_plain is True
    assert caps.supports_batch_permute_m is True
    assert caps.supports_batch_permute_k is True
    assert isinstance(caps.cfg_varlen_m, sm._QuackTileConfig)
    assert caps.cfg_varlen_m.name == "128x192_pp"
    assert caps.cfg_varlen_k_gather.name == "128x192_pp"
    assert len(direct.plan_replays) > 0, "Expected Call 1 & Call 2 dynamic shapes to replay cached symbolic plans."

    # Verify a brand-new dynamic shape (total_m=96) reuses the cached symbolic plan with ZERO new raw_gemm builds!
    builds_before = len(direct.plan_builds)
    replays_before = len(direct.plan_replays)
    a_dyn = torch.randn((96, QUACK_MIN_GEMM_DIM), dtype=torch.bfloat16) * 0.1
    b_dyn = torch.randn((4, QUACK_MIN_GEMM_DIM, QUACK_MIN_GEMM_DIM), dtype=torch.bfloat16) * 0.1
    cu_dyn = torch.tensor([0, 0, 32, 32, 96], dtype=torch.int32)
    lpt_dyn = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
    out_dyn = sm._call_quack_varlen_m(
        caps.gemm_fn,
        a_dyn,
        b_dyn,
        cu_dyn,
        a_idx=None,
        batch_idx_permute=lpt_dyn,
        pass_tuned_false=caps.pass_tuned_false,
        config=caps.cfg_varlen_m,
        direct_fns=caps.direct_fns,
    )
    ref_dyn = _grouped_mm_varlen_m_eager(a_dyn, b_dyn, cu_dyn[1:])
    assert torch.allclose(out_dyn.float(), ref_dyn.float(), atol=5e-2, rtol=5e-2)
    assert len(direct.plan_builds) == builds_before, "Dynamic shape change must NOT rebuild cached symbolic plan!"
    assert len(direct.plan_replays) == replays_before + 1
    reset_quack_caps_cache()


def test_quack_direct_gemm_act_arbitration_and_fallback(monkeypatch):
    """probe_quack_gemm keeps ``gemm_act('relu_sq')`` (store_preact_return) with ``gemm_act_pass_tuned=True`` under
    direct plan replay, and falls back to ``gemm_interface.gemm`` cleanly if direct plan replay fails."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    reset_quack_caps_cache()
    direct = _StrictMockDirectQuack()

    def _mock_gemm_act_return(
        A,
        B,
        *,
        activation="relu_sq",
        store_preact=True,
        cu_seqlens_m=None,
        A_idx=None,
        batch_idx_permute=None,
        tuned=True,
    ):
        assert tuned is False and activation == "relu_sq" and store_preact is True
        offs = cu_seqlens_m[1:]
        src = A.index_select(0, A_idx.long()) if A_idx is not None else A
        u = _grouped_mm_varlen_m_eager(src, B, offs)
        return u, F.relu(u.float()).square().to(u.dtype)

    monkeypatch.setattr(sm, "_quack_direct_loader", lambda: (direct.raw_gemm, direct.run_gemm_plan))
    monkeypatch.setattr(sm, "_quack_gemm_loader", lambda: None)
    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (_mock_gemm_act_return, None))

    caps = probe_quack_gemm(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps.direct_fns == (direct.raw_gemm, direct.run_gemm_plan)
    assert caps.gemm_act_fn is _mock_gemm_act_return
    assert caps.gemm_act_mode == "store_preact_return"
    assert caps.gemm_act_pass_tuned is True

    # If direct fails every mode while gemm_interface works, probe falls back seamlessly to gemm_interface.
    reset_quack_caps_cache()
    broken_direct = _StrictMockDirectQuack(fail_all=True)
    fallback_gemm = _StrictMockQuackGemm()
    monkeypatch.setattr(sm, "_quack_direct_loader", lambda: (broken_direct.raw_gemm, broken_direct.run_gemm_plan))
    monkeypatch.setattr(sm, "_quack_gemm_loader", lambda: fallback_gemm)
    monkeypatch.setattr(sm, "_quack_config_cls_loader", lambda: None)
    monkeypatch.setattr(sm, "_quack_act_loader", lambda: (None, None))

    caps_fb = probe_quack_gemm(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert caps_fb.direct_fns is None
    assert caps_fb.gemm_fn is fallback_gemm
    assert caps_fb.varlen_m_ok is True
    assert caps_fb.varlen_k_gather_a_ok is True

    # Verify empirical arbitration selects strictly faster path (fused vs 2-WG+Triton) and fails closed on error.
    timings = iter([420.0, 510.0, 540.0, 410.0])
    monkeypatch.setattr(sm, "_time_cuda_callable_us", lambda _fn, _dev: next(timings))
    assert sm._arbitrate_fused_epilogue(lambda: None, lambda: None, torch.device("cpu"), label="fc1+relu2") is True
    assert sm._arbitrate_fused_epilogue(lambda: None, lambda: None, torch.device("cpu"), label="fc1+relu2") is False

    def _boom(_fn, _dev):
        raise RuntimeError("timing failure")

    monkeypatch.setattr(sm, "_time_cuda_callable_us", _boom)
    assert sm._arbitrate_fused_epilogue(lambda: None, lambda: None, torch.device("cpu"), label="fc1+relu2") is False
    reset_quack_caps_cache()


class _MockPaddedElasticDispatcher(_MockAsyncDeepEPDispatcher):
    """Elastic DeepEP mock with wire padding (``hidden -> padded_hidden``) verifying zero-copy padded combine inputs."""

    def __init__(self, num_experts: int, hidden: int, padded_hidden: int) -> None:
        self.hidden = hidden
        self.padded_hidden = padded_hidden
        self.pad_calls: list[tuple[int, int]] = []
        self.combine_shapes: list[tuple[int, int]] = []
        super().__init__(num_experts)
        self.backend = self._PaddedBackend(self)

    class _PaddedBuffer(_MockAsyncDeepEPDispatcher._Buffer):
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
            assert x.shape[-1] == self._parent.padded_hidden
            assert torch.count_nonzero(x[:, self._parent.hidden :]).item() == 0
            return super().dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_sms=num_sms,
                num_qps=num_qps,
                handle=handle,
                previous_event=previous_event,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )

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
            assert x.shape[-1] == self._parent.padded_hidden
            assert torch.count_nonzero(x[:, self._parent.hidden :]).item() == 0
            self._parent.combine_shapes.append(tuple(x.shape))
            return super().combine(
                x,
                handle=handle,
                topk_weights=topk_weights,
                num_qps=num_qps,
                previous_event=previous_event,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )

    class _PaddedBackend(_MockAsyncDeepEPDispatcher._Backend):
        def __init__(self, parent: _MockPaddedElasticDispatcher) -> None:
            super().__init__(parent)
            self.buffer = parent._PaddedBuffer(parent)
            self._needs_pad = parent.padded_hidden > parent.hidden
            self._padded_hidden = parent.padded_hidden

        def _pad(self, x: torch.Tensor) -> torch.Tensor:
            self._d.pad_calls.append(tuple(x.shape))
            out = x.new_zeros((x.shape[0], self._padded_hidden))
            out[:, : self._d.hidden].copy_(x)
            return out

        def _slice(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, : self._d.hidden]


def test_split_sandwich_padded_wire_zero_copy_gather_reduce_and_parity():
    """With wire-padded ElasticBuffer (``hidden < _padded_hidden``), Split-Sandwich writes ``expert_out`` and
    ``d_recv_x`` directly into ``[N_recv, _padded_hidden]`` with exact-zero tails and zero ``backend._pad`` calls,
    while matching eager routed + shared gradients across all 6 inputs."""
    torch.manual_seed(321)
    n_tok, hidden, padded_hidden, inter, shared_inter, num_experts, top_k = 17, 32, 48, 40, 48, 5, 3
    dtype = torch.bfloat16

    x = (torch.randn(n_tok, hidden, dtype=dtype) * 0.25).requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    w1 = (torch.randn(num_experts, hidden, inter, dtype=dtype) * 0.2).requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2 = (torch.randn(num_experts, inter, hidden, dtype=dtype) * 0.2).requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    wsu = (torch.randn(shared_inter, hidden, dtype=dtype) * 0.2).requires_grad_(True)
    wsu_ref = wsu.detach().clone().requires_grad_(True)
    wsd = (torch.randn(hidden, shared_inter, dtype=dtype) * 0.2).requires_grad_(True)
    wsd_ref = wsd.detach().clone().requires_grad_(True)

    choices = torch.tensor([-1, 1, 2, 4], dtype=torch.long)
    experts = choices[torch.randint(0, len(choices), (n_tok, top_k))]
    experts[0, :] = -1
    weights = (torch.rand(n_tok, top_k, dtype=torch.float32) * 0.8 + 0.1).requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    grad_out = torch.randn(n_tok, hidden, dtype=dtype) * 0.3

    disp = _MockPaddedElasticDispatcher(num_experts, hidden, padded_hidden)
    out = nemotron_split_sandwich_moe_forward(
        x, experts, weights, w1, w2, wsu, wsd, disp, num_experts, 8, dtype, allow_async=True
    )
    out.backward(grad_out)

    routed_ref = _eager_relu2_moe(x_ref, w1_ref, w2_ref, experts, weights_ref, num_experts, dtype)
    su_ref = F.linear(x_ref, wsu_ref)
    shared_ref = F.linear(F.relu(su_ref.float()).square().to(dtype), wsd_ref)
    out_ref = routed_ref + shared_ref
    out_ref.backward(grad_out)

    # Zero backend._pad calls: dispatch/combine_bwd use single-pass _pad_hidden_zero_tail, while combine/dispatch_bwd
    # receive already-padded tensors directly from _gather_reduce_rows_padded.
    assert disp.pad_calls == []
    assert disp.combine_shapes == [(n_tok, padded_hidden), (n_tok, padded_hidden)]
    assert torch.allclose(out.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)
    for got, ref, name in (
        (x, x_ref, "dx"),
        (weights, weights_ref, "d_topk_weights"),
        (w1, w1_ref, "dW1"),
        (w2, w2_ref, "dW2"),
        (wsu, wsu_ref, "dW_shared_up"),
        (wsd, wsd_ref, "dW_shared_down"),
    ):
        assert got.grad is not None and torch.allclose(got.grad.float(), ref.grad.float(), atol=3.5e-2, rtol=3.5e-2), (
            f"{name} parity mismatch"
        )


def test_per_op_quack_mode_routing_and_cu_lpt_staging_pool(monkeypatch):
    """Per-op ``fc1_mode``/``dx2_mode`` routes cleanly between gather_A, plain 2-WG QuACK, and F.grouped_mm,
    and ``_CuLptStagingPool.acquire`` reuses completed slots before growing."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    calls: list[tuple[str, bool, object]] = []

    def fake_try_vm(mat_a, mat_b, offs_i32, *, a_idx_i32=None, cfg_override=None, **_kw):
        calls.append(("quack_vm", a_idx_i32 is not None, cfg_override))
        src = mat_a.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else mat_a
        return _grouped_mm_varlen_m_eager(src, mat_b, offs_i32)

    monkeypatch.setattr(sm, "quack_try_varlen_m", fake_try_vm)

    tok = torch.randn((8, 16), dtype=torch.bfloat16)
    w1 = torch.randn((2, 16, 16), dtype=torch.bfloat16)
    offs = torch.tensor([6, 12], dtype=torch.int32)
    idx = torch.arange(12, dtype=torch.long) % 8
    idx_i32 = idx.to(torch.int32)
    ref = _grouped_mm_varlen_m_eager(tok.index_select(0, idx), w1, offs)

    cfg_g = sm._QuackTileConfig("128x192_pp", 128, 192, 2, 1, True)
    cfg_p = sm._QuackTileConfig("256x160_coop", 256, 160, 2, 1, False)

    # Mode "gather": calls quack_try_varlen_m WITH a_idx_i32 and cfg_fc1.
    calls.clear()
    out_g = sm._sonic_varlen_m_gemm(
        tok,
        w1,
        offs,
        None,
        None,
        QuackCaps(fc1_mode="gather", cfg_fc1=cfg_g),
        sorted_token_idx=idx,
        a_idx_i32=idx_i32,
        op_kind="fc1",
    )
    assert calls == [("quack_vm", True, cfg_g)]
    assert torch.allclose(out_g.float(), ref.float(), atol=1e-3, rtol=1e-3)

    # Mode "plain": gathers tokens first, then calls quack_try_varlen_m WITHOUT a_idx_i32 using cfg_fc1.
    calls.clear()
    out_p = sm._sonic_varlen_m_gemm(
        tok,
        w1,
        offs,
        None,
        None,
        QuackCaps(fc1_mode="plain", cfg_fc1=cfg_p),
        sorted_token_idx=idx,
        a_idx_i32=idx_i32,
        op_kind="fc1",
    )
    assert calls == [("quack_vm", False, cfg_p)]
    assert torch.allclose(out_p.float(), ref.float(), atol=1e-3, rtol=1e-3)

    # Mode "grouped_mm": skips quack_try_varlen_m entirely.
    calls.clear()
    out_m = sm._sonic_varlen_m_gemm(
        tok,
        w1,
        offs,
        None,
        None,
        QuackCaps(fc1_mode="grouped_mm", cfg_fc1=None),
        sorted_token_idx=idx,
        a_idx_i32=idx_i32,
        op_kind="fc1",
    )
    assert calls == []
    assert torch.allclose(out_m.float(), ref.float(), atol=1e-3, rtol=1e-3)

    # _CuLptStagingPool reuses completed slots before allocating new pinned buffers.
    class _FakeEvent:
        def __init__(self) -> None:
            self.done = True

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.done = True

    created: list[object] = []

    class _FakeSlot:
        def __init__(self, _dev: torch.device) -> None:
            self.event = _FakeEvent()
            self.used = False
            created.append(self)

    monkeypatch.setattr(sm, "_CuLptStagingSlot", _FakeSlot)
    pool = sm._CuLptStagingPool(torch.device("cpu"))
    s0 = pool.acquire()
    s0.used = True
    s0.event.done = True
    s1 = pool.acquire()
    assert s1 is s0 and len(created) == 1, "Completed slot must be reused before growing the staging pool"
    s0.event.done = False
    s2 = pool.acquire()
    assert s2 is not s0 and len(created) == 2


def test_cu_lpt_packed_alignment_and_quack_metadata_16b_guard():
    """Verify every packed ``(cu_offs, lpt_perm)`` slice is 64-byte (and 16-byte) aligned for odd & even ``E``
    (including ``E=16`` -> ``E+1=17`` int32s), ``_run_quack_direct_cached`` / ``_call_quack_varlen_{m,k}`` enforce
    16-byte alignment on every TVM FFI metadata tensor, and ``gemm_act`` omits ``batch_idx_permute`` when unsupported."""
    import halo.kernels.nemotron_sonic_moe as sm  # noqa: PLC0415

    # 1. Packed (cu_seqlens, lpt_perm) alignment & exact parity across odd/even expert counts including E=16.
    for num_experts in (1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 128, 256, 512):
        counts = tuple(((i * 37 + 11) % 29) for i in range(num_experts))
        packed, cu_len, lpt_off, total_i32 = sm._pack_cu_and_lpt_i32(counts)
        assert cu_len == num_experts + 1
        assert lpt_off >= cu_len
        assert (lpt_off * 4) % 64 == 0 and (lpt_off * 4) % 16 == 0
        assert total_i32 <= sm._CU_LPT_MAX_I32

        buf = torch.tensor(packed, dtype=torch.int32)
        cu_offs = buf[:cu_len]
        lpt_perm = buf[lpt_off:total_i32] if num_experts > 1 else None
        assert cu_offs.data_ptr() % 16 == 0
        assert cu_offs.data_ptr() % 64 == 0

        offs_i32 = torch.cumsum(torch.tensor(counts, dtype=torch.int32), dim=0, dtype=torch.int32)
        ref_cu, ref_lpt = sm._build_cu_and_lpt(offs_i32)
        assert torch.equal(cu_offs, ref_cu)
        if num_experts > 1:
            assert lpt_perm is not None and ref_lpt is not None
            assert lpt_perm.data_ptr() % 16 == 0, f"E={num_experts}: lpt_perm misaligned ({lpt_perm.data_ptr() % 16})"
            assert lpt_perm.data_ptr() % 64 == 0, f"E={num_experts}: lpt_perm not 64B aligned"
            assert torch.equal(lpt_perm, ref_lpt)

    # 2. _ensure_16b_aligned is zero-copy when aligned and realigns misaligned sub-slices (e.g. offset 17 int32 = 68B).
    base = torch.arange(64, dtype=torch.int32)
    assert base.data_ptr() % 16 == 0
    assert sm._ensure_16b_aligned(base) is base
    misaligned = base[17:33]
    assert misaligned.data_ptr() % 16 == 4
    fixed = sm._ensure_16b_aligned(misaligned)
    assert fixed is not None and fixed is not misaligned
    assert fixed.data_ptr() % 16 == 0 and fixed.is_contiguous()
    assert torch.equal(fixed, misaligned)

    # 3. _run_quack_direct_cached enforces 16-byte alignment on cu_seqlens_{m,k}, A_idx, and batch_idx_permute
    # on BOTH plan creation (raw_gemm) and cached replay (run_plan).
    sm.reset_quack_caps_cache()
    seen_ptrs: list[tuple[str, int, int, int]] = []

    def _check_meta(tag: str, cu: torch.Tensor | None, a_idx: torch.Tensor | None, bperm: torch.Tensor | None) -> None:
        for name, t in (("cu", cu), ("a_idx", a_idx), ("batch_idx_permute", bperm)):
            if t is not None:
                assert t.data_ptr() % 16 == 0, f"{tag}.{name} misaligned: {t.data_ptr() % 16}"
                assert t.is_contiguous()
        seen_ptrs.append(
            (
                tag,
                cu.data_ptr() if cu is not None else 0,
                a_idx.data_ptr() if a_idx is not None else 0,
                bperm.data_ptr() if bperm is not None else 0,
            )
        )

    def _fake_raw_gemm(
        a, b_nk, out, c, d, *args, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, **kw
    ):
        _check_meta("raw", cu_seqlens_m if cu_seqlens_m is not None else cu_seqlens_k, A_idx, batch_idx_permute)
        return ("plan_obj",)

    def _fake_run_plan(
        plan, a, b_nk, out, c, *, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None
    ):
        _check_meta("replay", cu_seqlens_m if cu_seqlens_m is not None else cu_seqlens_k, A_idx, batch_idx_permute)

    cfg = sm._QuackTileConfig("128x192_pp", 128, 192, 2, 1, True)
    a_t = torch.randn((8, 16), dtype=torch.bfloat16)
    b_t = torch.randn((16, 16, 16), dtype=torch.bfloat16)
    out_t = torch.empty((8, 16), dtype=torch.bfloat16)
    bad_cu = torch.arange(32, dtype=torch.int32)[1:18]
    bad_idx = torch.arange(32, dtype=torch.int32)[3:11]
    bad_perm = torch.arange(48, dtype=torch.int32)[17:33]
    assert bad_cu.data_ptr() % 16 != 0 and bad_idx.data_ptr() % 16 != 0 and bad_perm.data_ptr() % 16 != 0

    sm._call_quack_varlen_m(
        None,
        a_t,
        b_t,
        bad_cu,
        a_idx=bad_idx,
        batch_idx_permute=bad_perm,
        pass_tuned_false=False,
        config=cfg,
        out=out_t,
        direct_fns=(_fake_raw_gemm, _fake_run_plan),
    )
    sm._call_quack_varlen_m(
        None,
        a_t,
        b_t,
        bad_cu,
        a_idx=bad_idx,
        batch_idx_permute=bad_perm,
        pass_tuned_false=False,
        config=cfg,
        out=out_t,
        direct_fns=(_fake_raw_gemm, _fake_run_plan),
    )
    assert [tag for tag, *_ in seen_ptrs] == ["raw", "replay"]
    sm.reset_quack_caps_cache()

    # 4. _probe_quack_gemm_act detects lack of batch_idx_permute cleanly and never triggers TypeError.
    def _act_no_bperm(a, b, *, activation, cu_seqlens_m, A_idx=None, store_preact=True, tuned=False):
        assert activation == "relu_sq" and store_preact is True
        assert cu_seqlens_m.data_ptr() % 16 == 0
        if A_idx is not None:
            assert A_idx.data_ptr() % 16 == 0
        offs = cu_seqlens_m[1:]
        src = a.index_select(0, A_idx.long()) if A_idx is not None else a
        pre = sm._grouped_mm_varlen_m_eager(src, b, offs)
        post = F.relu(pre.float()).square().to(pre.dtype)
        return pre, post

    gen = torch.Generator(device="cpu").manual_seed(13)
    a_list = [torch.randn((6, 16), dtype=torch.bfloat16, generator=gen)]
    b_list = [torch.randn((2, 16, 16), dtype=torch.bfloat16, generator=gen)]
    offs_list = [torch.tensor([3, 6], dtype=torch.int32)]
    cu_list = [torch.tensor([0, 3, 6], dtype=torch.int32)]
    idx_list = [torch.arange(6, dtype=torch.int32)]
    idx_long_list = [torch.arange(6, dtype=torch.long)]
    fn, mode, pass_tuned, supports_bperm = sm._probe_quack_gemm_act(
        _act_no_bperm,
        a_tok=a_list,
        b_std=b_list,
        offs_list=offs_list,
        cu_list=cu_list,
        tok_idx_list=idx_list,
        tok_idx_long_list=idx_long_list,
        lpt_perm=torch.tensor([1, 0], dtype=torch.int32),
        config=None,
        atol=5e-2,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert fn is _act_no_bperm
    assert mode == "store_preact_return"
    assert pass_tuned is True
    assert supports_bperm is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
