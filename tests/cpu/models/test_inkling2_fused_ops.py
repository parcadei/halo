"""CPU verification of Inkling 2's fused kernels and family patches: wide-tile NVFP4/MXFP8 dequantization,
zero-sync recompute weight caching in FrozenExpertBank, strided block/message attention residuals, strided
softcapped SwiGLU, and big-chunk softcapped LM-head cross-entropy."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils.generic import can_return_tuple

from halo.kernels import inkling2_swiglu, softcap_cross_entropy
from halo.kernels.inkling2_residual import (
    _normalize_strided_layout,
    inkling2_attention_residual,
)
from halo.kernels.inkling2_swiglu import (
    _as_strided_2d,
    inkling2_softcapped_swiglu,
)
from halo.kernels.lowp import dequant_triton, frozen_bank
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from halo.kernels.softcap_cross_entropy import softcap_linear_cross_entropy
from halo.models import kernel_warmups
from halo.models.families import inkling2 as inkling2_family
from tests.common.repo import probe_findings

_WIDE_TILE_INTERPRETED_MARKER = "WIDE_TILE_DEQUANT_MISMATCHES:"
_WIDE_TILE_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl
from halo.kernels.lowp import dequant_triton

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

@triton.jit
def _mul_interp(a, b):
    return (a * b).to(tl.float32)

dequant_triton.mul_rn = _mul_interp
dequant_triton.supports_fused_dequant = lambda data, in_features: in_features % dequant_triton.FUSED_DEQUANT_BLOCK == 0

findings = []
# NVFP4 cases: odd rows (3), exact tile (8), partial multi-tile (15), full multi-tile (32), rows_per_scale=2 & 3.
nvfp4_cases = [
    (3, 3, 256, 0),
    (3, 8, 256, 4),
    (2, 15, 256, 5),
    (3, 15, 512, 0),
    (2, 32, 256, 2),
    (3, 6, 256, 2),
    (3, 6, 256, 3),
]
lut = torch.tensor(E2M1)
for seed, (experts, rows, k, groups) in enumerate(nvfp4_cases):
    gen = torch.Generator().manual_seed(100 + seed)
    data = torch.randint(0, 256, (experts, rows, k // 2), dtype=torch.uint8, generator=gen)
    data[0, 0, :8] = torch.arange(0, 256, 32, dtype=torch.uint8) | torch.arange(8, dtype=torch.uint8)
    scales = (torch.rand((experts, rows, k // 16), generator=gen) * 4 + 0.25).to(torch.float8_e4m3fn)
    gshape = (experts, groups) if groups else (experts,)
    gscale = torch.rand(gshape, generator=gen) * 3e-3 + 1e-4
    for start in (0, 1):
        ds, ss, gs = data[start:], scales[start:], gscale[start:]
        got = dequant_triton.dequantize_bank_triton(ds, ss, gs, "nvfp4")
        codes = torch.stack([ds & 15, ds >> 4], dim=-1).long().flatten(-2)
        vals = lut[codes]
        per_e = gs.reshape(ds.shape[0], -1)
        rps = rows // per_e.shape[1]
        per_row = per_e[:, torch.arange(rows) // rps]
        exact = vals * (ss.float() * per_row[..., None]).repeat_interleave(16, dim=-1)
        want = (exact.view(torch.int32) >> 16).to(torch.int16)
        diff = int((got.view(torch.int16) != want).sum())
        if diff:
            findings.append(f"nvfp4 rows={{rows}} k={{k}} groups={{groups}} start={{start}}: {{diff}} differ")

# MXFP8 cases: rows=3, 8, 15, 32, unaligned expert slices, extreme e8m0 codes (1, 2, 254, 255/NaN; subnormal code 0
# relies on inline PTX mul.rn.f32 which TRITON_INTERPRET stubs out, so code 0 is covered on CUDA).
for seed, (experts, rows, k) in enumerate(((3, 3, 256), (3, 8, 256), (2, 15, 512), (2, 32, 256))):
    gen = torch.Generator().manual_seed(200 + seed)
    data = (torch.randn((experts, rows, k), generator=gen) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(118, 132, (experts, rows, k // 32), dtype=torch.uint8, generator=gen)
    scales[0, 0, :4] = torch.tensor([1, 2, 254, 255], dtype=torch.uint8)
    for start in (0, 1):
        ds, ss = data[start:], scales[start:]
        got = dequant_triton.dequantize_bank_triton(ds, ss, None, "mxfp8")
        exp = torch.where(ss == 255, float("nan"), torch.exp2(ss.float() - 127.0))
        exact = ds.float() * exp.repeat_interleave(32, dim=-1)
        want = (exact.view(torch.int32) >> 16).to(torch.int16)
        got_bits = got.view(torch.int16)
        both_nan = torch.isnan(got) & torch.isnan(exact)
        diff = int(((got_bits != want) & ~both_nan).sum())
        if diff:
            findings.append(f"mxfp8 rows={{rows}} k={{k}} start={{start}}: {{diff}} differ")

print({_WIDE_TILE_INTERPRETED_MARKER!r} + "|".join(findings))
"""


def test_dequant_triton_wide_tile_specializations_and_no_autotune():
    """Wide-tile kernels keep exact unspecialized params, alignment guards, fixed block size, and no autotune."""
    assert FUSED_DEQUANT_BLOCK == 256
    assert hasattr(dequant_triton._nvfp4_bank_kernel, "params")
    assert hasattr(dequant_triton._mxfp8_bank_kernel, "params")
    nvfp4_params = {p.name: p for p in dequant_triton._nvfp4_bank_kernel.params}
    mxfp8_params = {p.name: p for p in dequant_triton._mxfp8_bank_kernel.params}
    assert nvfp4_params["rows_per_scale"].do_not_specialize
    assert nvfp4_params["total_rows"].do_not_specialize
    assert nvfp4_params["global_ptr"].do_not_specialize_on_alignment
    assert nvfp4_params["scales_ptr"].do_not_specialize_on_alignment
    assert mxfp8_params["total_rows"].do_not_specialize
    assert mxfp8_params["scales_ptr"].do_not_specialize_on_alignment


def test_dequant_triton_wide_tile_interpreted_bit_exact():
    """Wide-tile 2D NVFP4 & MXFP8 kernels match the release arithmetic bit-for-bit across odd/multi-tile shapes."""
    assert probe_findings(_WIDE_TILE_INTERPRETED_PROBE, _WIDE_TILE_INTERPRETED_MARKER) == []


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor reporting ``is_cuda=True`` so frozen_bank's CUDA recompute-cache branch runs without a GPU."""

    is_cuda = property(lambda self: True)


class _AsFakeCuda(torch.autograd.Function):
    """Identity autograd op keeping ``_FakeCudaTensor`` across reentrant checkpoint's ``detach_variable``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.as_subclass(_FakeCudaTensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad.as_subclass(torch.Tensor)


def _small_mxfp8_bank(experts: int = 4, n: int = 16, k: int = 64) -> FrozenExpertBank:
    gen = torch.Generator().manual_seed(7)
    data = (torch.randn((experts, n, k), generator=gen) * 20).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 128, (experts, n, k // 32), dtype=torch.uint8, generator=gen)
    return FrozenExpertBank("mxfp8", data, scales)


def test_frozen_bank_recompute_caches_weight_under_headroom_and_frees_after_backward(monkeypatch):
    """Checkpointed recompute caches the dequantized weight via save_for_backward only under headroom, cuts dequants
    from 3 to 2, matches bitwise, never calls mem_get_info, and frees the weight once backward finishes."""
    bank = _small_mxfp8_bank()
    offs = torch.tensor([2, 2, 5, 7], dtype=torch.int32)
    gen = torch.Generator().manual_seed(11)
    x_base = torch.randn((7, 64), generator=gen, dtype=torch.bfloat16)
    cotangent = torch.randn((7, 16), generator=gen, dtype=torch.bfloat16)

    total_mem = 80 << 30
    allocated_bytes = [10 << 30]
    prop_calls = [0]
    dequant_refs: list[weakref.ref] = []
    dequant_calls = [0]

    orig_dequant = FrozenExpertBank.dequantize_linear

    def tracked_dequant(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        dequant_calls[0] += 1
        w = orig_dequant(self, start, end)
        dequant_refs.append(weakref.ref(w))
        return w

    def fake_props(_idx):
        prop_calls[0] += 1
        return SimpleNamespace(total_memory=total_mem)

    def forbid_mem_get_info(*_args, **_kwargs):
        raise AssertionError("mem_get_info causes a host-device sync and must never be called")

    monkeypatch.setattr(frozen_bank, "_total_mem_by_device", {})
    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", tracked_dequant)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: allocated_bytes[0])
    # Sticky peak memory_reserved near 95% must NOT disable caching while live memory_allocated has headroom.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: total_mem - (1 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", forbid_mem_get_info)

    def run_checkpointed(mem_used: int, *, use_reentrant: bool) -> tuple[torch.Tensor, torch.Tensor, int]:
        allocated_bytes[0] = mem_used
        dequant_calls[0] = 0
        dequant_refs.clear()
        x = x_base.clone().requires_grad_(True)
        out = torch.utils.checkpoint.checkpoint(
            lambda inp: frozen_bank_grouped_mm(_AsFakeCuda.apply(inp), bank, offs=offs),
            x,
            use_reentrant=use_reentrant,
        )
        out.backward(cotangent)
        out_val = out.detach().as_subclass(torch.Tensor).clone()
        grad_val = x.grad.detach().as_subclass(torch.Tensor).clone()
        del out, x
        gc.collect()
        return out_val, grad_val, dequant_calls[0]

    for use_reentrant in (True, False):
        # Ample headroom: pass 1 (fwd) + pass 2 (recompute) = 2 dequants; backward reuses cached weight and frees it.
        out_cached, grad_cached, calls_cached = run_checkpointed(10 << 30, use_reentrant=use_reentrant)
        assert calls_cached == 2
        assert prop_calls[0] == 1
        assert all(ref() is None for ref in dequant_refs), "cached recompute weight leaked past backward"

        # Tight VRAM headroom (< 12% free): weight is NOT cached during recompute -> 3 dequants (fwd, recompute, bwd).
        out_uncached, grad_uncached, calls_uncached = run_checkpointed(
            total_mem - (2 << 30), use_reentrant=use_reentrant
        )
        assert calls_uncached == 3
        assert prop_calls[0] == 1, "device total memory must be cached once per device"

        torch.testing.assert_close(out_cached, out_uncached, rtol=0, atol=0)
        torch.testing.assert_close(grad_cached, grad_uncached, rtol=0, atol=0)


def test_frozen_bank_recompute_releases_cached_weight_on_backward_exception(monkeypatch):
    """If backward unwinds via an exception, autograd releases the saved recompute weight deterministically."""
    bank = _small_mxfp8_bank()
    offs = torch.tensor([2, 2, 5, 7], dtype=torch.int32)
    x = torch.randn((7, 64), dtype=torch.bfloat16).requires_grad_(True)
    dequant_refs: list[weakref.ref] = []
    orig_dequant = FrozenExpertBank.dequantize_linear

    def tracked_dequant(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        w = orig_dequant(self, start, end)
        dequant_refs.append(weakref.ref(w))
        return w

    monkeypatch.setattr(frozen_bank, "_total_mem_by_device", {0: 80 << 30})
    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", tracked_dequant)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 10 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 10 << 30)

    def body(inp):
        y = frozen_bank_grouped_mm(_AsFakeCuda.apply(inp), bank, offs=offs)

        def boom(_grad):
            raise RuntimeError("simulated backward failure")

        if y.requires_grad:
            y.register_hook(boom)
        return y

    out = torch.utils.checkpoint.checkpoint(body, x, use_reentrant=True)
    with pytest.raises(RuntimeError, match="simulated backward failure"):
        out.sum().backward()
    del out, x
    gc.collect()
    assert all(ref() is None for ref in dequant_refs)


def _analytical_residual_backward(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    queries: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact tensorized version of the Triton backward formulas in ``inkling2_residual`` for direct CPU validation."""
    hidden = partial_state.shape[-1]
    k_blocks = block_states.shape[-2]
    inv_sqrt_h = hidden**-0.5

    if k_blocks == 0:
        x = partial_state.float()
        rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd).unsqueeze(-2).expand(*partial_state.shape[:-1], queries.shape[0], hidden).contiguous()
        du = grad_out.float().sum(dim=-2)
        dot = (du * x).sum(dim=-1, keepdim=True)
        d_p = (du * rstd - (rstd**3) * (dot / hidden) * x).to(partial_state.dtype)
        d_bs = torch.empty_like(block_states)
        d_q = torch.zeros_like(queries)
        return out, d_bs, d_p, d_q

    x = torch.cat([block_states.float(), partial_state.unsqueeze(-2).float()], dim=-2)
    q = queries.float()
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    dot_qx = torch.einsum("...mh,qh->...mq", x, q)
    logits = dot_qx * rstd * inv_sqrt_h
    w = logits.softmax(dim=-2)
    out = torch.einsum("...mq,...mh->...qh", w, x * rstd)

    g = grad_out.float()
    dot_gx = torch.einsum("...mh,...qh->...mq", x, g)
    dw = dot_gx * rstd
    c_q = (w * dw).sum(dim=-2, keepdim=True)
    d_scores = w * (dw - c_q)
    d_scores_scaled = d_scores * inv_sqrt_h

    dot_dux = (w * dot_gx + d_scores_scaled * dot_qx).sum(dim=-1, keepdim=True)
    coeff = (rstd**3) * (dot_dux / hidden)
    du = torch.einsum("...mq,...qh->...mh", w, g) + torch.einsum("...mq,qh->...mh", d_scores_scaled, q)
    dx = du * rstd - coeff * x

    d_bs = dx[..., :k_blocks, :].to(block_states.dtype)
    d_p = dx[..., k_blocks, :].to(partial_state.dtype)
    d_scaled = d_scores_scaled * rstd
    d_q = torch.einsum("...mq,...mh->qh", d_scaled, x).to(queries.dtype)
    return out, d_bs, d_p, d_q


@pytest.mark.parametrize("k_blocks", [0, 1, 8])
@pytest.mark.parametrize("q_count", [1, 3, 4])
@pytest.mark.parametrize("needs_dq", [False, True])
def test_inkling2_residual_fwd_bwd_matches_eager_and_analytical(k_blocks, q_count, needs_dq):
    """Attention residual matches eager and explicit Triton backward math across K=0,1,8, Q=1,3,4, and d_q gating."""
    torch.manual_seed(42 + k_blocks * 10 + q_count)
    bsz, seq, hidden, eps = 2, 5, 64, 1e-6
    bs = torch.randn(bsz, seq, k_blocks, hidden, requires_grad=True)
    partial = torch.randn(bsz, seq, hidden, requires_grad=True)
    queries = torch.randn(q_count, hidden, requires_grad=needs_dq)
    cotangent = torch.randn(bsz, seq, q_count, hidden)

    out = inkling2_attention_residual(bs, partial, queries, eps)
    assert out.shape == (bsz, seq, q_count, hidden)
    assert out.dtype == torch.float32
    out.backward(cotangent)

    ana_out, ana_dbs, ana_dp, ana_dq = _analytical_residual_backward(
        bs.detach(), partial.detach(), queries.detach(), cotangent, eps
    )
    torch.testing.assert_close(out.detach(), ana_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(bs.grad, ana_dbs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(partial.grad, ana_dp, rtol=1e-5, atol=1e-5)
    if needs_dq:
        torch.testing.assert_close(queries.grad, ana_dq, rtol=1e-5, atol=1e-5)
    else:
        assert queries.grad is None


def test_inkling2_residual_non_contiguous_strided_zero_copy():
    """Non-contiguous block_states with stride(-3) == 3*H need zero copy and match contiguous results."""
    torch.manual_seed(7)
    bsz, seq, k_blocks, hidden, q_count = 2, 5, 4, 32, 3
    backing = torch.randn(bsz, seq * 3, k_blocks, hidden)
    strided_bs = backing[:, ::3, :, :]
    assert not strided_bs.is_contiguous()
    assert strided_bs.stride(-1) == 1
    assert strided_bs.stride(1) == 3 * k_blocks * hidden

    # Also test stride(-3) == 3 * hidden by slicing along K (Mini's previous_block_states pattern).
    backing_k = torch.randn(bsz, seq, k_blocks * 3, hidden)
    strided_k_bs = backing_k[:, :, ::3, :]
    assert not strided_k_bs.is_contiguous()
    assert strided_k_bs.stride(-2) == 3 * hidden

    partial = torch.randn(bsz, seq, hidden)
    for candidate in (strided_bs, strided_k_bs):
        norm_bs, norm_p, *_ = _normalize_strided_layout(candidate, partial)
        assert norm_bs.data_ptr() == candidate.data_ptr(), "unit-last-stride 4D block_states must not copy"
        assert norm_p.data_ptr() == partial.data_ptr()

        queries = torch.randn(q_count, hidden, requires_grad=True)
        cotangent = torch.randn(bsz, seq, q_count, hidden)
        c_strided = candidate.detach().requires_grad_(True)
        p_strided = partial.detach().clone().requires_grad_(True)
        out_strided = inkling2_attention_residual(c_strided, p_strided, queries, 1e-6)
        out_strided.backward(cotangent)

        c_contig = candidate.contiguous().detach().requires_grad_(True)
        p_contig = partial.detach().clone().requires_grad_(True)
        q_contig = queries.detach().clone().requires_grad_(True)
        out_contig = inkling2_attention_residual(c_contig, p_contig, q_contig, 1e-6)
        out_contig.backward(cotangent)

        torch.testing.assert_close(out_strided.detach(), out_contig.detach(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(c_strided.grad, c_contig.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p_strided.grad, p_contig.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(queries.grad, q_contig.grad, rtol=1e-5, atol=1e-5)


def test_inkling2_residual_mixed_dtypes_preserves_input_grad_dtypes():
    """bf16 block_states + fp32 partial_state + fp32 queries -> fp32 out and exact per-input grad dtypes."""
    torch.manual_seed(9)
    bs = torch.randn(2, 4, 3, 64, dtype=torch.bfloat16, requires_grad=True)
    partial = torch.randn(2, 4, 64, dtype=torch.float32, requires_grad=True)
    queries = torch.randn(3, 64, dtype=torch.float32, requires_grad=True)
    out = inkling2_attention_residual(bs, partial, queries, 1e-6)
    assert out.dtype == torch.float32
    out.sum().backward()
    assert bs.grad.dtype == torch.bfloat16
    assert partial.grad.dtype == torch.float32
    assert queries.grad.dtype == torch.float32


def test_inkling2_swiglu_strided_chunk_views_zero_copy_and_gradcheck():
    """Strided chunk(2, dim=-1) views require zero copy; analytical Triton backward formula passes fp64 gradcheck."""
    torch.manual_seed(13)
    for shape in ((7, 32), (2, 5, 32)):
        gate_up = torch.randn(shape, dtype=torch.float64)
        gate, up = gate_up.chunk(2, dim=-1)
        assert not gate.is_contiguous() and not up.is_contiguous()
        g2d, stride_g = _as_strided_2d(gate)
        u2d, stride_u = _as_strided_2d(up)
        assert g2d.data_ptr() == gate.data_ptr()
        assert u2d.data_ptr() == up.data_ptr()
        assert stride_g == shape[-1] and stride_u == shape[-1]

    gate_up = torch.randn((4, 16), dtype=torch.float64, requires_grad=True)
    gate_cap, up_cap = 4.0, 25.0
    assert torch.autograd.gradcheck(
        lambda gu: inkling2_softcapped_swiglu(*gu.chunk(2, dim=-1), gate_cap, up_cap),
        (gate_up,),
        eps=1e-6,
        atol=1e-6,
    )

    # Verify explicit Triton backward kernel equations against fp64 autograd.
    g = torch.randn((5, 12), dtype=torch.float64, requires_grad=True)
    u = torch.randn((5, 12), dtype=torch.float64, requires_grad=True)
    dout = torch.randn((5, 12), dtype=torch.float64)
    out = inkling2_softcapped_swiglu(g, u, gate_cap, up_cap)
    out.backward(dout)

    t_g = torch.tanh(g.detach() / gate_cap)
    a_g = gate_cap * t_g
    sig = torch.sigmoid(g.detach())
    t_u = torch.tanh(u.detach() / up_cap)
    a_u = up_cap * t_u
    expected_dgate = dout * a_u * sig * ((1.0 - t_g * t_g) + a_g * (1.0 - sig))
    expected_dup = dout * (a_g * sig) * (1.0 - t_u * t_u)
    torch.testing.assert_close(g.grad, expected_dgate, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(u.grad, expected_dup, rtol=1e-10, atol=1e-10)


def test_softcapped_swiglu_patch_reads_softcap_attribute(monkeypatch):
    """The SwiGLU patch reads ``.softcap`` (not ``.cap``) on ``gate_softcap`` and ``up_softcap``."""
    called_with: list[tuple[float, float]] = []

    def fake_kernel(gate, up, gate_cap, up_cap):
        called_with.append((gate_cap, up_cap))
        return inkling2_swiglu.eager_softcapped_swiglu(gate, up, gate_cap, up_cap)

    monkeypatch.setattr(inkling2_family, "supports_inkling2_swiglu", lambda: True)
    monkeypatch.setattr(inkling2_family, "inkling2_softcapped_swiglu", fake_kernel)

    def upstream(self, gate, up):
        return gate * up

    patched = inkling2_family._softcapped_swiglu_forward(upstream)
    mod = SimpleNamespace(
        gate_softcap=SimpleNamespace(softcap=4.0, _forward_hooks={}),
        up_softcap=SimpleNamespace(softcap=25.0, _forward_hooks={}),
    )
    gate = torch.randn(3, 8).as_subclass(_FakeCudaTensor)
    up = torch.randn(3, 8).as_subclass(_FakeCudaTensor)
    patched(mod, gate, up)
    assert called_with == [(4.0, 25.0)]


def _naive_softcap_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softcap: float,
    num_items_in_batch: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden_states, weight).float()
    capped = torch.tanh(logits / softcap) * softcap
    shift_logits = capped[:, :-1, :].reshape(-1, weight.shape[0])
    shift_labels = labels[:, 1:].reshape(-1)
    valid = shift_labels != -100
    if valid.sum() == 0:
        loss = (shift_logits.sum() * 0.0).float()
        acc = torch.zeros((), dtype=torch.float32)
        return loss, acc
    if num_items_in_batch is None:
        loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    else:
        loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / num_items_in_batch
    acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum().float() / valid.sum().float()
    return loss, acc


@pytest.mark.parametrize("num_items_in_batch", [None, 17, torch.tensor(17)])
@pytest.mark.parametrize("seq_len", [6, 7])
def test_softcap_ce_matches_naive_unaligned_vocab_and_multi_chunk(monkeypatch, num_items_in_batch, seq_len):
    """Unaligned V=257 across multiple chunks matches naive fp32 softcapped CE in loss, accuracy, dH, and dW."""
    monkeypatch.setattr(softcap_cross_entropy, "_SMALL_VOCAB_CHUNK_ROWS", 4)
    torch.manual_seed(19)
    bsz, hidden_dim, vocab, softcap = 2, 16, 257, 30.0
    h_ref = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, requires_grad=True)
    labels = torch.randint(0, vocab, (bsz, seq_len))
    labels[0, 1:3] = -100
    labels[1, -1] = -100

    loss_ref, acc_ref = _naive_softcap_ce(h_ref, w_ref, labels, softcap, num_items_in_batch)
    loss_ref.backward()

    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    loss_got, acc_got = softcap_linear_cross_entropy(
        h_got, w_got, labels, softcap, num_items_in_batch=num_items_in_batch
    )
    loss_got.backward()

    torch.testing.assert_close(loss_got.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_got, acc_ref, rtol=0, atol=0)
    torch.testing.assert_close(h_got.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=1e-5, atol=1e-5)


def test_softcap_ce_aligned_padded_weight_runs_aligned_gemm_with_zero_tail_grads(monkeypatch):
    """Unaligned weight [258, H] splits into 8-aligned [256, H] main GEMM + [2, H] tail, and padded [264, H]
    with NaN tail rows [258:264] never touches rows >= logical_v."""
    monkeypatch.setattr(softcap_cross_entropy, "_SMALL_VOCAB_CHUNK_ROWS", 4)
    torch.manual_seed(29)
    bsz, seq_len, hidden_dim, logical_v, padded_v, softcap = 2, 7, 16, 258, 264, 30.0
    h_ref = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    w_unaligned = torch.randn(logical_v, hidden_dim)
    w_ref = w_unaligned.clone().requires_grad_(True)
    labels = torch.randint(0, logical_v, (bsz, seq_len))
    labels[0, 2] = -100

    loss_ref, acc_ref = _naive_softcap_ce(h_ref, w_ref, labels, softcap)
    loss_ref.backward()

    gemm_shapes: list[tuple[int, int, int]] = []
    orig_mm = torch.mm

    def recording_mm(a, b, *, out=None):
        gemm_shapes.append((a.shape[0], a.shape[1], b.shape[1]))
        return orig_mm(a, b, out=out)

    monkeypatch.setattr(torch, "mm", recording_mm)
    # Case 1: Real Inkling 2 live weight shape [258, H] (unaligned, NOT padded to 264).
    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_unaligned.clone().requires_grad_(True)
    loss_got, acc_got = softcap_linear_cross_entropy(h_got, w_got, labels, softcap, vocab_size=logical_v)
    loss_got.backward()

    assert gemm_shapes, "expected chunked torch.mm calls"
    # Main GEMMs have N == 256 (forward) and K == 256 (dH), both multiples of 8; never N == 258 or K == 258.
    assert any(n == 256 for _, _, n in gemm_shapes)
    assert any(k == 256 for _, k, _ in gemm_shapes)
    assert all(n != logical_v and k != logical_v for _, k, n in gemm_shapes)
    torch.testing.assert_close(loss_got.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_got, acc_ref, rtol=0, atol=0)
    torch.testing.assert_close(h_got.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=1e-5, atol=1e-5)

    # Case 2: Padded weight [264, H] whose unused rows [258:264] hold NaN must not poison loss or dH.
    w_padded = torch.full((padded_v, hidden_dim), float("nan"))
    w_padded[:logical_v] = w_unaligned
    h_pad = h_ref.detach().clone().requires_grad_(True)
    w_pad_param = w_padded.clone().requires_grad_(True)
    loss_pad, acc_pad = softcap_linear_cross_entropy(h_pad, w_pad_param, labels, softcap, vocab_size=logical_v)
    loss_pad.backward()
    torch.testing.assert_close(loss_pad.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_pad, acc_ref, rtol=0, atol=0)
    torch.testing.assert_close(h_pad.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_pad_param.grad[:logical_v], w_ref.grad, rtol=1e-5, atol=1e-5)
    assert torch.equal(w_pad_param.grad[logical_v:], torch.zeros_like(w_pad_param.grad[logical_v:]))


@pytest.mark.parametrize("seq_len", [1, 5])
def test_softcap_ce_all_ignored_and_single_token_zero_nan(seq_len):
    """All-ignored batches (N_valid == 0) and S == 1 produce exact 0.0 loss/accuracy and finite zero grads."""
    torch.manual_seed(23)
    hidden = torch.randn(2, seq_len, 16, requires_grad=True)
    weight = torch.randn(257, 16, requires_grad=True)
    labels = torch.full((2, seq_len), -100, dtype=torch.long)

    loss, acc = softcap_linear_cross_entropy(hidden, weight, labels, 30.0)
    loss.backward()

    assert not torch.isnan(loss) and loss.item() == 0.0
    assert not torch.isnan(acc) and acc.item() == 0.0
    assert hidden.grad.shape == hidden.shape and torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert weight.grad.shape == weight.shape and torch.equal(weight.grad, torch.zeros_like(weight))


def test_softcap_ce_frozen_lm_head_skips_dw(monkeypatch):
    """When lm_head.weight is frozen (LoRA), dW GEMM (mm_fp32) is never invoked while dH stays exact."""
    torch.manual_seed(29)
    hidden = torch.randn(2, 6, 16, requires_grad=True)
    weight = torch.randn(257, 16, requires_grad=False)
    labels = torch.randint(0, 257, (2, 6))

    h_ref = hidden.detach().clone().requires_grad_(True)
    loss_ref, _ = _naive_softcap_ce(h_ref, weight, labels, 30.0)
    loss_ref.backward()

    def forbid_dw(*_args, **_kwargs):
        raise AssertionError("dW GEMM must be skipped when lm_head.weight is frozen")

    monkeypatch.setattr(softcap_cross_entropy, "mm_fp32", forbid_dw)
    loss_got, _ = softcap_linear_cross_entropy(hidden, weight, labels, 30.0)
    loss_got.backward()

    assert weight.grad is None
    torch.testing.assert_close(loss_got.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)


def test_softcap_ce_bf16_undivided_grad_no_underflow():
    """Un-divided bf16 gradients stay well-conditioned and match fp32 reference without underflow."""
    torch.manual_seed(31)
    hidden = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(257, 32, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 257, (2, 6))

    h_ref = hidden.detach().float().requires_grad_(True)
    w_ref = weight.detach().float().requires_grad_(True)
    loss_ref, _ = _naive_softcap_ce(h_ref, w_ref, labels, 30.0)
    loss_ref.backward()

    loss_got, _ = softcap_linear_cross_entropy(hidden, weight, labels, 30.0)
    loss_got.backward()

    assert torch.isfinite(loss_got)
    assert torch.isfinite(hidden.grad).all() and torch.isfinite(weight.grad).all()
    torch.testing.assert_close(loss_got.detach(), loss_ref.detach(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(hidden.grad.float(), h_ref.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(weight.grad.float(), w_ref.grad, rtol=5e-2, atol=5e-2)


def test_conditional_generation_patch_guards_and_model_output_to_tuple(monkeypatch):
    """Fused LM head wrapper preserves ModelOutput.to_tuple(), attaches token_accuracy, and delegates every
    non-fusable call cleanly to upstream."""
    monkeypatch.setattr(inkling2_family, "supports_softcap_cross_entropy", lambda: True)
    monkeypatch.setattr(softcap_cross_entropy, "triton", None)
    upstream_calls = [0]

    class _DummyBackbone(nn.Module):
        def forward(self, input_ids=None, **kwargs):
            bsz, seq = input_ids.shape
            h = torch.randn(bsz, seq, 16).as_subclass(_FakeCudaTensor).requires_grad_(True)
            return SimpleNamespace(last_hidden_state=h, past_key_values=None, hidden_states=None, attentions=None)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                return_dict=True,
                text_config=SimpleNamespace(
                    final_logit_softcapping=30.0,
                    unpadded_vocab_size=257,
                    output_router_logits=False,
                ),
            )
            self.model = _DummyBackbone()
            self.lm_head = nn.Linear(16, 260, bias=False)
            self.lm_head.weight = nn.Parameter(self.lm_head.weight.detach().as_subclass(_FakeCudaTensor))

        @can_return_tuple
        def upstream_forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
            upstream_calls[0] += 1
            return CausalLMOutputWithPast(loss=torch.tensor(1.0), logits=torch.zeros(1, 2, 257))

    patched_fwd = inkling2_family._conditional_generation_forward(_DummyModel.upstream_forward, CausalLMOutputWithPast)
    model = _DummyModel().train()
    ids = torch.randint(0, 257, (2, 5))

    # Fused path triggers: logits is None, token_accuracy is accessible, to_tuple() is NOT polluted.
    out = patched_fwd(model, input_ids=ids, labels=ids, skip_logits=True)
    assert upstream_calls[0] == 0
    assert out.logits is None and out.loss is not None
    assert getattr(out, "token_accuracy", None) is not None
    assert "token_accuracy" not in out
    assert out.to_tuple() == (out.loss,)

    # Non-fusable calls delegate straight to upstream (preserving @can_return_tuple).
    tup = patched_fwd(model, input_ids=ids, labels=ids, return_dict=False)
    assert isinstance(tup, tuple) and upstream_calls[0] == 1

    patched_fwd(model, input_ids=ids, labels=ids, skip_logits=False)
    assert upstream_calls[0] == 2

    patched_fwd(model, input_ids=ids, labels=ids, logits_to_keep=1)
    assert upstream_calls[0] == 3

    patched_fwd(model, input_ids=ids, labels=None)
    assert upstream_calls[0] == 4

    model.eval()
    patched_fwd(model, input_ids=ids, labels=ids)
    assert upstream_calls[0] == 5
    model.train()

    with torch.no_grad():
        patched_fwd(model, input_ids=ids, labels=ids)
    assert upstream_calls[0] == 6

    # DTensor-like weight with to_local delegates to upstream.
    model.lm_head.weight.to_local = lambda: model.lm_head.weight
    patched_fwd(model, input_ids=ids, labels=ids)
    assert upstream_calls[0] == 7
    delattr(model.lm_head.weight, "to_local")

    # Instance-overridden forward delegates to upstream.
    model.lm_head.forward = lambda x: x
    patched_fwd(model, input_ids=ids, labels=ids)
    assert upstream_calls[0] == 8


def test_apply_inkling2_patches_registers_warmup_once(monkeypatch):
    """apply_inkling2_patches registers warm_inkling2_kernels idempotently."""
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    inkling2_family.apply_inkling2_patches()
    inkling2_family.apply_inkling2_patches()
    assert kernel_warmups._warmups == [inkling2_family.warm_inkling2_kernels]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
