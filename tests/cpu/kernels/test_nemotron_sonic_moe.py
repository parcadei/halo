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
    _grouped_mm_varlen_k_eager,
    _grouped_mm_varlen_m_eager,
    nemotron_sonic_moe_grouped,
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
