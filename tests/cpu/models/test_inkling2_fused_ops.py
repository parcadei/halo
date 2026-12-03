"""CPU verification of Inkling 2's fused kernels and family patches: wide-tile NVFP4/MXFP8 dequantization,
zero-sync recompute weight caching, factored relative-bias attention, short convolutions, norms/gates,
strided attention residuals, softcapped SwiGLU, compacted softcapped LM head, and fused/batched LoRA."""

from __future__ import annotations

import copy
import gc
import importlib.util
import math
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch.nn.attention.flex_attention import flex_attention
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.utils.generic import can_return_tuple

from halo.kernels import inkling2_swiglu, softcap_cross_entropy
from halo.kernels.inkling2_norms_gates import (
    _as_strided_4d_heads,
    inkling2_add_cast,
    inkling2_dual_rmsnorm_concat,
    inkling2_l2_clip,
    inkling2_message_gate_mix,
    inkling2_message_gate_mix_rmsnorm,
    inkling2_rmsnorm_cast,
    inkling2_sigmoid_mul,
)
from halo.kernels.inkling2_packed_lora import _PackedBaseCache, try_fused_packed_frozen_linear
from halo.kernels.inkling2_relative_attn import (
    RelativePositionBiasFactors,
    _aligned_bias_geometry,
    _build_p_rev_pad,
    _document_bounds,
    _eager_build_aligned_bias,
    _q_chunk_size,
    _reduce_dp_shifted_to_rev,
    eager_inkling2_relative_attention,
    inkling2_relative_attention,
)
from halo.kernels.inkling2_residual import (
    _can_single_pass,
    _normalize_strided_layout,
    _tiled_block_h_for_m,
    inkling2_attention_residual,
)
from halo.kernels.inkling2_short_conv import (
    inkling2_dynamic_short_convolution,
    inkling2_short_convolution,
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
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention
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

# MXFP8 cases: rows=3, 8, 15, 32, unaligned expert slices, normal e8m0 codes [118..131] plus 255/NaN (extreme
# subnormal/inf codes 0, 1, 254 rely on inline PTX mul.rn.f32 which TRITON_INTERPRET stubs out, covered on CUDA).
for seed, (experts, rows, k) in enumerate(((3, 3, 256), (3, 8, 256), (2, 15, 512), (2, 32, 256))):
    gen = torch.Generator().manual_seed(200 + seed)
    data = (torch.randn((experts, rows, k), generator=gen) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(118, 132, (experts, rows, k // 32), dtype=torch.uint8, generator=gen)
    scales[0, 0, :4] = torch.tensor([118, 127, 131, 255], dtype=torch.uint8)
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


def test_dequant_triton_skips_redundant_global_scale_copy(monkeypatch):
    """Contiguous fp32 ``global_scale`` passes through to the NVFP4 kernel with zero copy; bf16 still converts."""
    seen_globals: list[torch.Tensor] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def launch(data_arg, scales_arg, global_arg, out_arg, *_rest, **_kw):
                seen_globals.append(global_arg)

            return launch

    monkeypatch.setattr(dequant_triton, "supports_fused_dequant", lambda _d, k: k % FUSED_DEQUANT_BLOCK == 0)
    monkeypatch.setattr(dequant_triton, "_nvfp4_bank_kernel", _FakeKernel())

    data = torch.zeros((2, 4, 128), dtype=torch.uint8)
    scales = torch.zeros((2, 4, 16), dtype=torch.float8_e4m3fn)
    g_fp32 = torch.ones((2, 2), dtype=torch.float32)
    dequant_triton.dequantize_bank_triton(data, scales, g_fp32, "nvfp4")
    assert seen_globals[-1] is g_fp32

    g_bf16 = torch.ones((2, 2), dtype=torch.bfloat16)
    dequant_triton.dequantize_bank_triton(data, scales, g_bf16, "nvfp4")
    assert seen_globals[-1].dtype == torch.float32 and seen_globals[-1].is_contiguous()


def test_frozen_bank_down_proj_sibling_nbytes_zero_caches_near_limit(monkeypatch):
    """Passing ``sibling_nbytes=0`` (used by final ``down_proj``) keeps caching under headroom that rejects a full
    sibling margin, while producing bitwise-identical output and gradients."""
    bank = _small_mxfp8_bank()
    offs = torch.tensor([2, 2, 5, 7], dtype=torch.int32)
    gen = torch.Generator().manual_seed(17)
    x_base = torch.randn((7, 64), generator=gen, dtype=torch.bfloat16)
    cotangent = torch.randn((7, 16), generator=gen, dtype=torch.bfloat16)

    weight_nbytes = bank.num_experts * bank.out_features * bank.in_features * 2
    total_mem = 80 << 30
    headroom = max(
        frozen_bank._RECOMPUTE_CACHE_MIN_HEADROOM_BYTES,
        int(total_mem * frozen_bank._RECOMPUTE_CACHE_HEADROOM_FRACTION),
    )
    # Set live allocation so (alloc + headroom < total_mem) holds for sibling_nbytes=0,
    # while (alloc + weight_nbytes + headroom >= total_mem) fails for default sibling_nbytes=weight_nbytes.
    tight_alloc = total_mem - headroom - (weight_nbytes // 2)

    dequant_calls = [0]
    orig_dequant = FrozenExpertBank.dequantize_linear

    def tracked_dequant(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        dequant_calls[0] += 1
        return orig_dequant(self, start, end)

    monkeypatch.setattr(frozen_bank, "_total_mem_by_device", {0: total_mem})
    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", tracked_dequant)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: tight_alloc)

    def run(sibling_nbytes: int | None) -> tuple[torch.Tensor, torch.Tensor, int]:
        dequant_calls[0] = 0
        x = x_base.clone().requires_grad_(True)
        out = torch.utils.checkpoint.checkpoint(
            lambda inp: frozen_bank_grouped_mm(_AsFakeCuda.apply(inp), bank, offs=offs, sibling_nbytes=sibling_nbytes),
            x,
            use_reentrant=False,
        )
        out.backward(cotangent)
        return out.detach().as_subclass(torch.Tensor), x.grad.detach().as_subclass(torch.Tensor), dequant_calls[0]

    out_default, grad_default, calls_default = run(None)
    out_down, grad_down, calls_down = run(0)
    assert calls_default == 3
    assert calls_down == 2
    torch.testing.assert_close(out_down, out_default, rtol=0, atol=0)
    torch.testing.assert_close(grad_down, grad_default, rtol=0, atol=0)


def _reference_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    *,
    scaling: float,
    sliding_window: int | None,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Reference attention built straight from upstream ``Inkling2RelativePositionBias`` + ``eager_attention_forward``."""
    b_size, h_q, q_len, _ = query.shape
    h_kv = key.shape[1]
    rel_extent = proj.shape[1]
    rel_logits = (relative_states.float() @ proj.float()).transpose(1, 2)
    idx = torch.arange(q_len, device=query.device)
    dist = idx[:, None] - idx[None, :]
    gather_idx = dist.clamp(0, rel_extent - 1).expand(b_size, h_q, q_len, q_len)
    bias = rel_logits.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_extent), 0.0)

    # Causal + sliding-window + packed-doc + 2D padding mask.
    mask = dist >= 0
    if sliding_window is not None:
        mask = mask & (dist < sliding_window)
    mask = mask.unsqueeze(0).expand(b_size, q_len, q_len).clone()
    for b_idx in range(b_size):
        pos_row = position_ids[b_idx if position_ids.shape[0] == b_size else 0]
        doc_ids = torch.cumsum((pos_row == 0).long(), dim=0)
        mask[b_idx] &= doc_ids[:, None] == doc_ids[None, :]
    if attention_mask is not None:
        mask = mask & attention_mask.bool()[:, None, :]

    attn_mask = torch.where(mask[:, None, :, :], 0.0, float("-inf"))
    dummy_mod = SimpleNamespace(num_key_value_groups=h_q // h_kv, training=False)
    out, _ = inkling2_modeling.eager_attention_forward(
        dummy_mod,
        query.float(),
        key.float(),
        value.float(),
        attention_mask=attn_mask,
        scaling=scaling,
        dropout=0.0,
        position_bias=bias,
        sinks=sinks.float(),
    )
    return out.to(query.dtype)


@pytest.mark.parametrize(
    ("b_size", "sliding_window", "packed", "has_pad", "proj_grad"),
    [
        (1, None, False, False, False),
        (2, 4, False, False, True),
        (1, 5, True, False, True),
        (2, None, False, True, False),
    ],
    ids=["causal_b1_lora", "sliding_b2_full", "packed_doc_sliding", "padded_b2_all_masked"],
)
def test_inkling2_relative_attention_matches_eager_and_carrier_dispatch(
    monkeypatch, b_size, sliding_window, packed, has_pad, proj_grad
):
    """Factored relative-bias + online-sink attention matches upstream eager across causal, sliding, packed docs,
    GQA, strided inputs, all-masked padding queries, and ``proj.requires_grad`` True/False, and dispatches cleanly
    through ``inkling2_relative_flex_attention`` with ``RelativePositionBiasFactors``."""
    torch.manual_seed(101 + b_size + (sliding_window or 0) + int(packed) * 7 + int(has_pad) * 13)
    seq_len, h_q, h_kv, head_dim, d_rel, rel_extent = 8, 6, 2, 16, 16, 5
    scaling = head_dim**-0.5

    # Strided [B, Q, H, D].transpose(1, 2) inputs matching live Inkling2 projection outputs.
    q_base = torch.randn(b_size, seq_len, h_q, head_dim)
    k_base = torch.randn(b_size, seq_len, h_kv, head_dim)
    v_base = torch.randn(b_size, seq_len, h_kv, head_dim)
    sinks_base = torch.randn(b_size, h_q, seq_len, 1) * 0.5
    rel_base = torch.randn(b_size, seq_len, h_q, d_rel) * 0.2
    proj_base = torch.randn(d_rel, rel_extent) * 0.2
    cotangent = torch.randn(b_size, seq_len, h_q, head_dim)

    if packed:
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)
    else:
        position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(b_size, -1)

    attention_mask = None
    if has_pad:
        attention_mask = torch.ones(b_size, seq_len, dtype=torch.long)
        # Left-pad first 2 positions of row 0 (query 0 & 1 become all-masked!) and right-pad row 1.
        attention_mask[0, :2] = 0
        attention_mask[1, -2:] = 0

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    s_ref = sinks_base.clone().requires_grad_(True)
    r_ref = rel_base.clone().requires_grad_(True)
    p_ref = proj_base.clone().requires_grad_(proj_grad)

    out_ref = _reference_relative_attention(
        q_ref.transpose(1, 2),
        k_ref.transpose(1, 2),
        v_ref.transpose(1, 2),
        s_ref,
        r_ref,
        p_ref,
        scaling=scaling,
        sliding_window=sliding_window,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    out_ref.backward(cotangent)

    q_got = q_base.clone().requires_grad_(True)
    k_got = k_base.clone().requires_grad_(True)
    v_got = v_base.clone().requires_grad_(True)
    s_got = sinks_base.clone().requires_grad_(True)
    r_got = rel_base.clone().requires_grad_(True)
    p_got = proj_base.clone().requires_grad_(proj_grad)

    out_got = inkling2_relative_attention(
        q_got.transpose(1, 2),
        k_got.transpose(1, 2),
        v_got.transpose(1, 2),
        r_got,
        p_got,
        s_got,
        scaling=scaling,
        sliding_window=sliding_window,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    out_got.backward(cotangent)

    assert torch.isfinite(out_got).all()
    torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_got.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_got.grad, k_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_got.grad, v_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s_got.grad, s_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r_got.grad, r_ref.grad, rtol=1e-5, atol=1e-5)
    if proj_grad:
        torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert p_got.grad is None

    # Verify RelativePositionBiasFactors carrier: (1) direct fast-path dispatch without invoking _compiled_flex,
    # and (2) materialized FlexAttention fallback when fused dispatch declines.
    carrier = RelativePositionBiasFactors(relative_states=rel_base, proj=proj_base)
    dummy_mod = SimpleNamespace(num_key_value_groups=h_q // h_kv)

    def forbid_flex(*_args, **_kwargs):
        raise AssertionError("_compiled_flex must not run when fused relative attention handles the carrier")

    monkeypatch.setattr(inkling2_relative_flex, "is_supported_relative_attn_call", lambda *_a, **_kw: True)
    monkeypatch.setattr(inkling2_relative_flex, "_compiled_flex", forbid_flex)
    out_fast, _ = inkling2_relative_flex_attention(
        dummy_mod,
        q_base.transpose(1, 2),
        k_base.transpose(1, 2),
        v_base.transpose(1, 2),
        attention_mask=attention_mask,
        scaling=scaling,
        sliding_window=sliding_window,
        position_bias=carrier,
        sinks=sinks_base,
        position_ids=position_ids,
    )
    torch.testing.assert_close(out_fast, out_ref.detach(), rtol=1e-5, atol=1e-5)

    monkeypatch.setattr(inkling2_relative_flex, "is_supported_relative_attn_call", lambda *_a, **_kw: False)
    monkeypatch.setattr(inkling2_relative_flex, "_compiled_flex", flex_attention)
    out_flex, _ = inkling2_relative_flex_attention(
        dummy_mod,
        q_base.transpose(1, 2),
        k_base.transpose(1, 2),
        v_base.transpose(1, 2),
        attention_mask=attention_mask,
        scaling=scaling,
        sliding_window=sliding_window,
        position_bias=carrier,
        sinks=sinks_base,
        position_ids=position_ids,
    )
    torch.testing.assert_close(out_flex, out_ref.detach(), rtol=1e-4, atol=1e-4)


def test_inkling2_short_and_dynamic_short_conv_parity_and_gradcheck():
    """Static and dynamic short convolutions match upstream residual/conv_mask/packed-doc semantics and pass fp64
    gradcheck."""
    torch.manual_seed(202)
    b_size, seq_len, num_heads, head_dim, k_size = 2, 7, 2, 4, 4
    hidden = num_heads * head_dim
    x_base = torch.randn(b_size, seq_len, hidden, dtype=torch.float64)
    conv_mask = torch.tensor([[1, 1, 0, 1, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1]], dtype=torch.long)
    pos_packed = torch.tensor([[0, 1, 2, 0, 1, 2, 3]], dtype=torch.long)

    # Static ShortConvolution: verify unmasked residual, conv_mask, packed restarts, and fp64 gradcheck.
    w_stat = torch.randn(hidden, k_size, dtype=torch.float64)
    x1 = x_base[:1].clone().requires_grad_(True)
    w1 = w_stat.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, w: inkling2_short_convolution(x, w, conv_mask=conv_mask[:1], position_ids=pos_packed),
        (x1, w1),
        eps=1e-6,
        atol=1e-6,
    )
    # Compare explicitly against upstream causal_conv1d_fn minus crossing taps.
    x_u = x_base[:1].float().requires_grad_(True)
    w_u = w_stat.float().requires_grad_(True)
    res_u = x_u
    ctx_u = inkling2_modeling.apply_mask_to_padding_states(res_u, conv_mask[:1]).transpose(1, 2)
    out_u = inkling2_modeling.causal_conv1d_fn(ctx_u, w_u, None)
    for lag, tokens in inkling2_family.crossing_taps(pos_packed, k_size):
        leaked = w_u[:, k_size - 1 - lag, None] * ctx_u[0][:, tokens - lag]
        out_u = out_u.index_add(-1, tokens, -leaked.unsqueeze(0))
    out_u = (out_u.transpose(1, 2) + res_u) / math.sqrt(k_size + 1)

    x_g = x_base[:1].float().requires_grad_(True)
    w_g = w_stat.float().requires_grad_(True)
    out_g = inkling2_short_convolution(x_g, w_g, conv_mask=conv_mask[:1], position_ids=pos_packed)
    cot = torch.randn_like(out_g)
    out_u.backward(cot)
    out_g.backward(cot)
    torch.testing.assert_close(out_g.detach(), out_u.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_g.grad, x_u.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_g.grad, w_u.grad, rtol=1e-5, atol=1e-5)

    # DynamicShortConvolution: B=2 without restarts + B=1 with packed restarts + fp64 gradcheck.
    sw_base = torch.randn(k_size, hidden, dtype=torch.float64)
    dw_base = torch.randn(b_size, seq_len, num_heads * k_size, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x, sw, dw: inkling2_dynamic_short_convolution(x, sw, dw, conv_mask=conv_mask),
        (
            x_base.clone().requires_grad_(True),
            sw_base.clone().requires_grad_(True),
            dw_base.clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda x, sw, dw: inkling2_dynamic_short_convolution(
            x, sw, dw, conv_mask=conv_mask[:1], position_ids=pos_packed
        ),
        (
            x_base[:1].clone().requires_grad_(True),
            sw_base.clone().requires_grad_(True),
            dw_base[:1].clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-6,
    )


def test_inkling2_norms_gates_parity_and_gradcheck():
    """Fused L2Clip/ScaledL2Clip/LogScaledL2Clip, sigmoid_mul, dual_rmsnorm_concat (shared and standalone),
    message_gate_mix, and UnweightedRMSNorm match upstream formulas and pass fp64 gradcheck."""
    torch.manual_seed(303)
    # Mix norms below and above threshold=1.5, and positions below and above n_floor=4.
    x = torch.randn(2, 6, 3, 8, dtype=torch.float64) * 1.2
    scale = torch.randn(3, 8, dtype=torch.float64) * 0.5 + 1.0
    pos = torch.tensor([[0, 1, 3, 4, 7, 15], [0, 2, 5, 6, 10, 20]], dtype=torch.long)

    assert torch.autograd.gradcheck(lambda t: inkling2_l2_clip(t, 1.5), (x.clone().requires_grad_(True),), eps=1e-6)
    assert torch.autograd.gradcheck(
        lambda t, s: inkling2_l2_clip(t, 1.5, scale=s),
        (x.clone().requires_grad_(True), scale.clone().requires_grad_(True)),
        eps=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda t, s: inkling2_l2_clip(
            t, 1.5, scale=s, position_ids=pos, log_scaling_alpha=0.12, log_scaling_n_floor=4.0
        ),
        (x.clone().requires_grad_(True), scale.clone().requires_grad_(True)),
        eps=1e-6,
    )

    # Exact parity against upstream Inkling2LogScaledL2Clip.
    cfg = SimpleNamespace(log_scaling_alpha=0.12, log_scaling_n_floor=4.0)
    up_mod = inkling2_modeling.Inkling2LogScaledL2Clip(cfg, 3, 8, 1.5)
    with torch.no_grad():
        up_mod.scale.copy_(scale.float())
    x_f32 = x.float().requires_grad_(True)
    s_f32 = scale.float().requires_grad_(True)
    y_got = inkling2_l2_clip(
        x_f32, 1.5, scale=s_f32, position_ids=pos, log_scaling_alpha=0.12, log_scaling_n_floor=4.0
    )
    x_up = x.float().requires_grad_(True)
    y_up = up_mod(x_up, pos)
    cot = torch.randn_like(y_got)
    y_got.backward(cot)
    y_up.backward(cot)
    torch.testing.assert_close(y_got.detach(), y_up.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_f32.grad, x_up.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s_f32.grad, up_mod.scale.grad, rtol=1e-5, atol=1e-5)

    # sigmoid_mul & message_gate_mix fp64 gradchecks.
    a = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    g = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(inkling2_sigmoid_mul, (a, g), eps=1e-6)

    h64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    m64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    fl64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    ml64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(inkling2_message_gate_mix, (h64, m64, fl64, ml64), eps=1e-6)

    # Dual RMSNorm concat with strided unbind(-2) message & shared prenormed hidden_states.
    h32 = torch.randn(2, 5, 16, requires_grad=True)
    msgs = torch.randn(2, 5, 4, 16, requires_grad=True)
    m0, m1, m2, _ = msgs.unbind(-2)
    assert not m0.is_contiguous()
    eps = 1e-6
    h_ref = h32.detach().clone().requires_grad_(True)
    msgs_ref = msgs.detach().clone().requires_grad_(True)
    rm0, rm1, rm2, _ = msgs_ref.unbind(-2)
    ref_cat = sum(
        torch.cat(
            [
                F.rms_norm(h_ref, (16,), None, eps),
                F.rms_norm(m_i, (16,), None, eps),
            ],
            dim=-1,
        )
        for m_i in (rm0, rm1, rm2)
    )
    shared_nh = F.rms_norm(h32, (16,), None, eps)
    got_cat = sum(
        inkling2_dual_rmsnorm_concat(h32, m_i, eps, torch.float32, prenormed_hidden=shared_nh) for m_i in (m0, m1, m2)
    )
    cot_cat = torch.randn_like(got_cat)
    ref_cat.backward(cot_cat)
    got_cat.backward(cot_cat)
    torch.testing.assert_close(got_cat.detach(), ref_cat.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(h32.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(msgs.grad, msgs_ref.grad, rtol=1e-5, atol=1e-5)

    # UnweightedRMSNorm patch bit-exact across bf16/fp32/fp64.
    norm_mod = inkling2_modeling.Inkling2UnweightedRMSNorm(eps=1e-6)
    patched_norm = inkling2_family._unweighted_rms_norm_forward(inkling2_modeling.Inkling2UnweightedRMSNorm.forward)
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        inp_a = torch.randn(2, 4, 16, dtype=dt, requires_grad=True)
        inp_b = inp_a.detach().clone().requires_grad_(True)
        out_a = patched_norm(norm_mod, inp_a)
        out_b = inkling2_modeling.Inkling2UnweightedRMSNorm.forward(norm_mod, inp_b)
        cg = torch.randn_like(out_a)
        out_a.backward(cg)
        out_b.backward(cg)
        torch.testing.assert_close(out_a.detach(), out_b.detach(), rtol=0, atol=0)
        torch.testing.assert_close(inp_a.grad, inp_b.grad, rtol=0, atol=0)


class _StubLoraLinear(nn.Module):
    """Minimal PEFT ``lora.Linear``-compatible module for CPU testing of fused & batched LoRA without requiring PEFT."""

    def __init__(self, in_features: int, out_features: int, rank: int, *, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_features, bias=False)})
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()})
        self.scaling = {"default": alpha / rank}
        self.active_adapters = ["default"]
        self.merged_adapters: list[str] = []
        self.merged = False
        self.disable_adapters = False
        self.lora_variant: dict[str, object] = {}
        self.use_dora: dict[str, bool] = {}

    def get_base_layer(self) -> nn.Linear:
        return self.base_layer

    def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        h = self.lora_A["default"](self.lora_dropout["default"](x))
        return out + self.lora_B["default"](h) * self.scaling["default"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = inkling2_family.fused_lora_linear(self, x)
        return self.eager_forward(x) if out is None else out


def test_fused_lora_linear_and_batched_qkv_r_parity_and_fallbacks(monkeypatch):
    """``fused_lora_linear`` and ``_batched_attention_lora_forward`` match sequential LoRA in outputs and all
    gradients, batch all 4 ``q/k/v/r`` ``lora_A`` projections into 1 GEMM when sharing ``hidden_states``, and fall
    back cleanly on dropout, hooks, DoRA, or disabled adapters."""
    torch.manual_seed(404)
    bsz, seq, hidden = 2, 5, 24

    # Single linear parity (frozen base and trainable base).
    for base_grad in (False, True):
        layer = _StubLoraLinear(hidden, 16, rank=4, alpha=12.0)
        layer.base_layer.weight.requires_grad_(base_grad)
        nn.init.normal_(layer.lora_B["default"].weight, std=0.1)
        x_f = torch.randn(bsz, seq, hidden, requires_grad=True)
        x_e = x_f.detach().clone().requires_grad_(True)
        cot = torch.randn(bsz, seq, 16)

        y_f = inkling2_family.fused_lora_linear(layer, x_f)
        assert y_f is not None
        y_f.backward(cot)
        grads_f = (
            x_f.grad.clone(),
            layer.lora_A["default"].weight.grad.clone(),
            layer.lora_B["default"].weight.grad.clone(),
            None if not base_grad else layer.base_layer.weight.grad.clone(),
        )
        layer.zero_grad()

        y_e = layer.eager_forward(x_e)
        y_e.backward(cot)
        torch.testing.assert_close(y_f.detach(), y_e.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grads_f[0], x_e.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grads_f[1], layer.lora_A["default"].weight.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grads_f[2], layer.lora_B["default"].weight.grad, rtol=1e-5, atol=1e-5)
        if base_grad:
            torch.testing.assert_close(grads_f[3], layer.base_layer.weight.grad, rtol=1e-5, atol=1e-5)

    # Fallback triggers: dropout > 0, forward hook on lora_A, DoRA, disable_adapters.
    x_probe = torch.randn(bsz, seq, hidden)
    assert inkling2_family.fused_lora_linear(_StubLoraLinear(hidden, 16, rank=4, dropout=0.1), x_probe) is None
    hooked = _StubLoraLinear(hidden, 16, rank=4)
    hooked.lora_A["default"].register_forward_pre_hook(lambda _m, _a: None)
    assert inkling2_family.fused_lora_linear(hooked, x_probe) is None
    dora = _StubLoraLinear(hidden, 16, rank=4)
    dora.use_dora["default"] = True
    assert inkling2_family.fused_lora_linear(dora, x_probe) is None
    disabled = _StubLoraLinear(hidden, 16, rank=4)
    disabled.disable_adapters = True
    assert inkling2_family.fused_lora_linear(disabled, x_probe) is None

    # Shared-input batched q/k/v/r LoRA on a sliding-attention stub.
    class _StubAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = SimpleNamespace(linear=_StubLoraLinear(hidden, 16, rank=4))
            self.k_proj = SimpleNamespace(linear=_StubLoraLinear(hidden, 8, rank=4))
            self.v_proj = SimpleNamespace(linear=_StubLoraLinear(hidden, 8, rank=4))
            self.relative_position_bias = SimpleNamespace(linear=_StubLoraLinear(hidden, 12, rank=4))
            for mod in (
                self.q_proj.linear,
                self.k_proj.linear,
                self.v_proj.linear,
                self.relative_position_bias.linear,
            ):
                nn.init.normal_(mod.lora_B["default"].weight, std=0.1)

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            key_hidden_states=None,
            value_hidden_states=None,
            cache_offset=0,
            **kwargs,
        ):
            kh = hidden_states if key_hidden_states is None else key_hidden_states
            vh = hidden_states if value_hidden_states is None else value_hidden_states
            return (
                self.q_proj.linear(hidden_states),
                self.k_proj.linear(kh),
                self.v_proj.linear(vh),
                self.relative_position_bias.linear(hidden_states),
            )

    attn = _StubAttn()
    batched_fwd = inkling2_family._batched_attention_lora_forward(_StubAttn.forward, is_sliding=True)
    x_b = torch.randn(bsz, seq, hidden, requires_grad=True)
    x_s = x_b.detach().clone().requires_grad_(True)
    cots = [torch.randn(bsz, seq, dim) for dim in (16, 8, 8, 12)]

    linear_out_dims: list[int] = []
    orig_linear = F.linear

    def counting_linear(inp, weight, bias=None):
        linear_out_dims.append(weight.shape[0])
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(F, "linear", counting_linear)
    outs_b = batched_fwd(attn, x_b)
    monkeypatch.setattr(F, "linear", orig_linear)
    # Exactly ONE batched F.linear call with out_features == 4 * rank == 16 for all 4 lora_A weights!
    assert linear_out_dims == [16]

    sum((o * c).sum() for o, c in zip(outs_b, cots, strict=True)).backward()
    grads_b = [x_b.grad.clone()] + [
        p.grad.clone()
        for mod in (attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear, attn.relative_position_bias.linear)
        for p in (mod.lora_A["default"].weight, mod.lora_B["default"].weight)
    ]
    for mod in (attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear, attn.relative_position_bias.linear):
        mod.zero_grad()

    outs_s = (
        attn.q_proj.linear.eager_forward(x_s),
        attn.k_proj.linear.eager_forward(x_s),
        attn.v_proj.linear.eager_forward(x_s),
        attn.relative_position_bias.linear.eager_forward(x_s),
    )
    sum((o * c).sum() for o, c in zip(outs_s, cots, strict=True)).backward()
    grads_s = [x_s.grad.clone()] + [
        p.grad.clone()
        for mod in (attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear, attn.relative_position_bias.linear)
        for p in (mod.lora_A["default"].weight, mod.lora_B["default"].weight)
    ]
    for ob, os_ in zip(outs_b, outs_s, strict=True):
        torch.testing.assert_close(ob.detach(), os_.detach(), rtol=1e-5, atol=1e-5)
    for gb, gs in zip(grads_b, grads_s, strict=True):
        torch.testing.assert_close(gb, gs, rtol=1e-5, atol=1e-5)

    # Distinct key/value inputs still batch q + r (2 * rank == 8).
    linear_out_dims.clear()
    monkeypatch.setattr(F, "linear", counting_linear)
    batched_fwd(
        attn,
        x_b.detach(),
        key_hidden_states=torch.randn(bsz, seq, hidden),
        value_hidden_states=torch.randn(bsz, seq, hidden),
    )
    monkeypatch.setattr(F, "linear", orig_linear)
    assert linear_out_dims[0] == 8


@pytest.mark.parametrize("bsz", [1, 3])
@pytest.mark.parametrize("vocab", [256, 258])
@pytest.mark.parametrize("mode", ["partial", "none_ignored", "all_ignored"])
@pytest.mark.parametrize("weight_grad", [False, True])
def test_softcap_ce_valid_idx_compaction_and_zero_fill_free_dw(monkeypatch, bsz, vocab, mode, weight_grad):
    """Pre-backbone ``valid_idx`` compaction produces identical loss/accuracy/dH/dW across ``B=1`` and ``B=3``
    (testing non-contiguous shifted scatter), split-tail and aligned vocab, and all ignore patterns."""
    monkeypatch.setattr(softcap_cross_entropy, "_SMALL_VOCAB_CHUNK_ROWS", 4)
    torch.manual_seed(505 + bsz * 17 + vocab)
    seq_len, hidden_dim, softcap = 7, 16, 30.0
    h_ref = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, requires_grad=weight_grad)
    labels = torch.randint(0, vocab, (bsz, seq_len))
    if mode == "partial":
        labels[:, 1::2] = -100
        labels[0, -1] = -100
    elif mode == "all_ignored":
        labels.fill_(-100)

    loss_ref, acc_ref = _naive_softcap_ce(h_ref, w_ref, labels, softcap)
    loss_ref.backward()

    valid_idx = torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).squeeze(-1)
    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(weight_grad)
    loss_got, acc_got = softcap_linear_cross_entropy(h_got, w_got, labels, softcap, valid_idx=valid_idx)
    loss_got.backward()

    torch.testing.assert_close(loss_got.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_got, acc_ref, rtol=0, atol=0)
    torch.testing.assert_close(h_got.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    if weight_grad:
        torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert w_got.grad is None


@pytest.mark.parametrize("k_blocks", [0, 1, 3, 5])
@pytest.mark.parametrize("q_count", [1, 3])
@pytest.mark.parametrize("q_first", [False, True])
@pytest.mark.parametrize("nw_grad", [False, True])
def test_inkling2_residual_fused_norm_and_q_first_parity(k_blocks, q_count, q_first, nw_grad):
    """Fused ``inkling2_attention_residual(..., norm_weights=..., q_first=...)`` matches residual + Gemma-mode
    RMSNorm + cast in outputs, layout, and all gradients (including ``K=0``, ``K=5``, and empty ``S=0``)."""
    torch.manual_seed(606 + k_blocks * 11 + q_count * 3 + int(q_first))
    bsz, seq, hidden, eps, norm_eps = 2, 5, 32, 1e-6, 1e-5
    bs_base = torch.randn(bsz, seq, k_blocks, hidden)
    p_base = torch.randn(bsz, seq, hidden)
    q_base = torch.randn(q_count, hidden)
    nw_base = torch.randn(q_count, hidden) * 0.2 + 1.0
    out_shape = (q_count, bsz, seq, hidden) if q_first else (bsz, seq, q_count, hidden)
    cot = torch.randn(out_shape)

    bs_ref = bs_base.clone().requires_grad_(True)
    p_ref = p_base.clone().requires_grad_(True)
    q_ref = q_base.clone().requires_grad_(True)
    nw_ref = nw_base.clone().requires_grad_(nw_grad)
    res_ref = inkling2_attention_residual(bs_ref, p_ref, q_ref, eps)
    rstd_ref = torch.rsqrt(res_ref.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    out_ref = res_ref * rstd_ref * nw_ref
    if q_first:
        out_ref = out_ref.movedim(-2, 0).contiguous()
    out_ref.backward(cot)

    bs_got = bs_base.clone().requires_grad_(True)
    p_got = p_base.clone().requires_grad_(True)
    q_got = q_base.clone().requires_grad_(True)
    nw_got = nw_base.clone().requires_grad_(nw_grad)
    out_got = inkling2_attention_residual(
        bs_got,
        p_got,
        q_got,
        eps,
        norm_weights=nw_got,
        norm_eps=norm_eps,
        out_dtype=torch.float32,
        q_first=q_first,
    )
    assert out_got.shape == out_shape and out_got.is_contiguous()
    out_got.backward(cot)

    torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(bs_got.grad, bs_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_got.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
    if nw_grad:
        torch.testing.assert_close(nw_got.grad, nw_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert nw_got.grad is None

    # Empty sequence length produces exact zero-shaped outputs and finite zero parameter grads.
    bs_empty = torch.empty(bsz, 0, k_blocks, hidden, requires_grad=True)
    p_empty = torch.empty(bsz, 0, hidden, requires_grad=True)
    q_empty = q_base.clone().requires_grad_(True)
    nw_empty = nw_base.clone().requires_grad_(True)
    out_empty = inkling2_attention_residual(
        bs_empty,
        p_empty,
        q_empty,
        eps,
        norm_weights=nw_empty,
        norm_eps=norm_eps,
        out_dtype=torch.bfloat16,
        q_first=q_first,
    )
    assert out_empty.shape == ((q_count, bsz, 0, hidden) if q_first else (bsz, 0, q_count, hidden))
    assert out_empty.dtype == torch.bfloat16
    out_empty.sum().backward()
    assert torch.equal(q_empty.grad, torch.zeros_like(q_empty))
    assert torch.equal(nw_empty.grad, torch.zeros_like(nw_empty))


def test_inkling2_norms_gates_fused_mix_rmsnorm_cast_and_add_cast():
    """Fused ``inkling2_message_gate_mix_rmsnorm``, ``inkling2_rmsnorm_cast`` (weightless/1D/multi-Q), and
    ``inkling2_add_cast`` match exact fp64 gradcheck and mixed-dtype parity including empty tensors."""
    torch.manual_seed(707)
    eps = 1e-6

    # 1. MessageGate mix + Gemma-mode RMSNorm + cast: fp64 gradcheck + mixed-dtype parity.
    h64 = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    m64 = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    f64 = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    g64 = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    w64 = (torch.randn(12, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda h, m, f, g, w: inkling2_message_gate_mix_rmsnorm(h, m, f, g, w, eps, torch.float64),
        (h64, m64, f64, g64, w64),
        eps=1e-6,
    )

    h_bf = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    m_bf = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    f_bf = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    g_bf = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    w_bf = (torch.randn(16, dtype=torch.bfloat16) * 0.2 + 1.0).requires_grad_(True)
    y_got = inkling2_message_gate_mix_rmsnorm(h_bf, m_bf, f_bf, g_bf, w_bf, eps, torch.bfloat16)
    assert y_got.dtype == torch.bfloat16

    h_r = h_bf.detach().clone().requires_grad_(True)
    m_r = m_bf.detach().clone().requires_grad_(True)
    f_r = f_bf.detach().clone().requires_grad_(True)
    g_r = g_bf.detach().clone().requires_grad_(True)
    w_r = w_bf.detach().clone().requires_grad_(True)
    mixed_r = (1.0 - torch.tanh(f_r.float())) * h_r.float() + torch.tanh(g_r.float()) * m_r.float()
    y_ref = (mixed_r * torch.rsqrt(mixed_r.pow(2).mean(-1, keepdim=True) + eps) * w_r.float()).to(torch.bfloat16)
    cot = torch.randn_like(y_got)
    y_got.backward(cot)
    y_ref.backward(cot)
    torch.testing.assert_close(y_got.detach(), y_ref.detach(), rtol=0, atol=0)
    for g_a, g_b in zip(
        (h_bf.grad, m_bf.grad, f_bf.grad, g_bf.grad, w_bf.grad),
        (h_r.grad, m_r.grad, f_r.grad, g_r.grad, w_r.grad),
        strict=True,
    ):
        torch.testing.assert_close(g_a, g_b, rtol=1e-3, atol=1e-3)

    # 2. inkling2_rmsnorm_cast: weightless, 1D [H], and multi-Q [3, H].
    x_n64 = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: inkling2_rmsnorm_cast(x, None, eps, torch.float64), (x_n64,), eps=1e-6)
    assert torch.autograd.gradcheck(
        lambda x, w: inkling2_rmsnorm_cast(x, w, eps, torch.float64),
        (x_n64.detach().clone().requires_grad_(True), w64.detach().clone().requires_grad_(True)),
        eps=1e-6,
    )
    xq_64 = torch.randn(2, 4, 3, 12, dtype=torch.float64, requires_grad=True)
    wq_64 = (torch.randn(3, 12, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x, w: inkling2_rmsnorm_cast(x, w, eps, torch.float64), (xq_64, wq_64), eps=1e-6
    )

    # 3. inkling2_add_cast: mixed dtypes, partial requires_grad, fp64 gradcheck, and empty tensors.
    a64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: inkling2_add_cast(a, b, torch.float64), (a64, b64), eps=1e-6)
    for dt_a, dt_b, dt_out in (
        (torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16, torch.bfloat16),
    ):
        a_t = torch.randn(2, 5, 16, dtype=dt_a, requires_grad=True)
        b_t = torch.randn(2, 5, 16, dtype=dt_b, requires_grad=True)
        out_t = inkling2_add_cast(a_t, b_t, dt_out)
        assert out_t.dtype == dt_out
        ref_t = (a_t.float() + b_t.float()).to(dt_out)
        torch.testing.assert_close(out_t.detach(), ref_t.detach(), rtol=0, atol=0)
        cg = torch.randn_like(out_t)
        out_t.backward(cg)
        assert a_t.grad.dtype == dt_a and b_t.grad.dtype == dt_b
        torch.testing.assert_close(a_t.grad, cg.to(dt_a), rtol=0, atol=0)
        torch.testing.assert_close(b_t.grad, cg.to(dt_b), rtol=0, atol=0)
    empty_a = torch.empty(2, 0, 16, dtype=torch.bfloat16, requires_grad=True)
    empty_b = torch.empty(2, 0, 16, dtype=torch.bfloat16, requires_grad=True)
    empty_out = inkling2_add_cast(empty_a, empty_b, torch.float32)
    assert empty_out.shape == (2, 0, 16) and empty_out.dtype == torch.float32
    empty_out.sum().backward()
    assert empty_a.grad.shape == (2, 0, 16) and empty_b.grad.shape == (2, 0, 16)


def test_relative_attn_chunking_carrier_always_on_and_cuda_warmup_routing(monkeypatch):
    """``_q_chunk_size`` keeps bias slices under 512 MiB on >1 GiB contexts, ``_relative_position_bias_forward``
    emits ``RelativePositionBiasFactors`` for all supported CUDA shapes (no 2 GiB threshold), and
    ``warm_inkling2_relative_flex_kernels`` routes CUDA warmup directly to Triton without invoking FlexAttention."""
    # Mini 4K/8K/16K (H=24, E=1024, bf16): single chunk (<= 1 GiB); 32K (1.5 GiB): chunks to <= 512 MiB aligned to 128.
    assert _q_chunk_size(1, 4096, 24, 1024, 2, 128) == 4096
    assert _q_chunk_size(1, 16384, 24, 1024, 2, 128) == 16384
    chunk_32k = _q_chunk_size(1, 32768, 24, 1024, 2, 128)
    assert 0 < chunk_32k < 32768 and chunk_32k % 128 == 0
    assert chunk_32k * 24 * 1024 * 2 <= 512 * 1024 * 1024

    # Small 16K (H=48, E=1024, bf16 -> 1.5 GiB): chunks cleanly.
    chunk_small = _q_chunk_size(1, 16384, 48, 1024, 2, 128)
    assert 0 < chunk_small < 16384 and chunk_small % 128 == 0
    assert chunk_small * 48 * 1024 * 2 <= 512 * 1024 * 1024

    # RelativePositionBias always emits RelativePositionBiasFactors on small CUDA calls (no 2 GiB gate).
    monkeypatch.setattr(inkling2_family, "supports_inkling2_relative_attn", lambda: True)
    patched_rpb = inkling2_family._relative_position_bias_forward(lambda *_a, **_kw: None)
    rpb_mod = SimpleNamespace(
        emits_compact_logits=True,
        num_heads=4,
        rel_extent=8,
        linear=lambda x: torch.randn(1, 8, 4 * 16).as_subclass(_FakeCudaTensor),
        norm=lambda x, _p: x,
        proj=torch.randn(16, 8).as_subclass(_FakeCudaTensor),
    )
    carrier = patched_rpb(rpb_mod, torch.randn(1, 8, 16), torch.zeros(8, 8), torch.arange(8).unsqueeze(0))
    assert isinstance(carrier, RelativePositionBiasFactors)
    assert carrier.relative_states.shape == (1, 8, 4, 16) and carrier.proj is rpb_mod.proj

    # CUDA warmup skips FlexAttention and calls warm_inkling2_relative_attn_kernels directly.
    warmed: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(inkling2_relative_flex, "supports_inkling2_relative_attn", lambda: True)
    monkeypatch.setattr(
        inkling2_relative_flex,
        "warm_inkling2_relative_attn_kernels",
        lambda _dev, _dt, *, num_heads, num_kv_heads, head_dim, extent, **_kw: warmed.append(
            (num_heads, num_kv_heads, head_dim, extent)
        ),
    )
    monkeypatch.setattr(
        inkling2_relative_flex,
        "_compiled_flex",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("FlexAttention warmup must be skipped on CUDA")),
    )
    fake_attn = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation=inkling2_relative_flex.INKLING2_RELATIVE_FLEX),
        num_heads=24,
        num_key_value_heads=4,
        head_dim=128,
        rel_extent=1024,
        scaling=128**-0.5,
        relative_position_bias=SimpleNamespace(proj=torch.zeros(16, 1024)),
    )
    monkeypatch.setattr(
        inkling2_relative_flex,
        "_warmup_calls",
        lambda _m: {
            inkling2_relative_flex._WarmupCall(24, 4, 128, 1024, 128**-0.5, 16, False),
        },
    )
    inkling2_relative_flex.warm_inkling2_relative_flex_kernels(
        SimpleNamespace(modules=lambda: [fake_attn]), dtype=torch.bfloat16, device=torch.device("cuda", 0)
    )
    assert warmed == [(24, 4, 128, 1024)]


def test_fused_lora_partial_input_grads_and_non_contiguous_inputs():
    """``_FusedLoraLinear`` and ``_FusedBatchedLoraA`` produce exact adapter gradients even when ``x.requires_grad`` is
    ``False`` (layer-0 frozen embeddings) or ``x`` is non-contiguous."""
    torch.manual_seed(808)
    bsz, seq, hidden = 2, 5, 24
    layer = _StubLoraLinear(hidden, 16, rank=4, alpha=8.0)
    nn.init.normal_(layer.lora_B["default"].weight, std=0.1)

    backing = torch.randn(bsz, seq * 2, hidden)
    x_nc = backing[:, ::2, :]
    assert not x_nc.is_contiguous()
    assert not x_nc.requires_grad
    cot = torch.randn(bsz, seq, 16)

    y_f = inkling2_family.fused_lora_linear(layer, x_nc)
    assert y_f is not None
    y_f.backward(cot)
    ga_f = layer.lora_A["default"].weight.grad.clone()
    gb_f = layer.lora_B["default"].weight.grad.clone()
    layer.zero_grad()

    y_e = layer.eager_forward(x_nc)
    y_e.backward(cot)
    torch.testing.assert_close(y_f.detach(), y_e.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ga_f, layer.lora_A["default"].weight.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gb_f, layer.lora_B["default"].weight.grad, rtol=1e-5, atol=1e-5)

    # Batched LoRA_A with x.requires_grad=False and mixed weight requires_grad.
    w1 = torch.randn(4, hidden, requires_grad=True)
    w2 = torch.randn(6, hidden, requires_grad=False)
    w3 = torch.randn(4, hidden, requires_grad=True)
    h1, h2, h3 = inkling2_family._FusedBatchedLoraA.apply(x_nc, w1, w2, w3)
    c1, c2, c3 = torch.randn_like(h1), torch.randn_like(h2), torch.randn_like(h3)
    ((h1 * c1).sum() + (h2 * c2).sum() + (h3 * c3).sum()).backward()
    torch.testing.assert_close(w1.grad, c1.reshape(-1, 4).t() @ x_nc.reshape(-1, hidden), rtol=1e-5, atol=1e-5)
    assert w2.grad is None
    torch.testing.assert_close(w3.grad, c3.reshape(-1, 4).t() @ x_nc.reshape(-1, hidden), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("is_full", [False, True])
@pytest.mark.parametrize("with_messages", [False, True])
@pytest.mark.parametrize("is_boundary", [False, True])
def test_decoder_layer_fused_path_parity_and_shared_pass1_input(monkeypatch, is_full, with_messages, is_boundary):
    """``_run_fused_decoder_layer`` matches upstream ``Inkling2Loop*LoopDecoderLayer.forward`` in outputs and
    gradients across sliding/full, messages None/present, and block boundaries, and hands ``self_attn`` one shared
    tensor object on pass-1 sliding loop layers so 4-way batched LoRA_A triggers."""
    torch.manual_seed(909 + int(is_full) * 7 + int(with_messages) * 3 + int(is_boundary))
    cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        head_dim=8,
        swa_head_dim=8,
        d_rel=16,
        rel_extent=8,
        sliding_window_size=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        conv_kernel_size=2,
        layer_types=[
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid_sliding",
            "full_attention",
            "hybrid_sliding",
            "hybrid_sliding",
        ],
    )
    cfg._attn_implementation = "eager"
    layer_idx = 3 if is_full else 2
    layer_cls = (
        inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer
        if is_full
        else inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer
    )
    layer = layer_cls(cfg, layer_idx)
    layer.is_block_boundary = is_boundary
    # Non-trivial norm weights & residual queries so every fused term is exercised.
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0.0, 0.2)
        if is_full:
            layer.q_input_layernorm.weight.add_(1.0)
            layer.k_input_layernorm.weight.add_(1.0)
            layer.v_input_layernorm.weight.add_(1.0)
        else:
            layer.input_layernorm.weight.add_(1.0)
        layer.post_attention_layernorm.weight.add_(1.0)

    bsz, seq, k_blocks = 1, 5, 2
    h_base = torch.randn(bsz, seq, cfg.hidden_size)
    bs_base = torch.randn(bsz, seq, k_blocks, cfg.hidden_size)
    msg_base = torch.randn(bsz, seq, 4, cfg.hidden_size) if with_messages else None
    pos_ids = torch.arange(seq).unsqueeze(0)
    rel_dist = pos_ids[0, :, None] - pos_ids[0, None, :]
    cot = torch.randn(bsz, seq, cfg.hidden_size)

    # Reference: unmodified upstream forward (call original unbound method directly).
    upstream_fwd = getattr(layer_cls.forward, "__wrapped__", layer_cls.forward)
    h_ref = h_base.clone().requires_grad_(True)
    bs_ref = bs_base.clone().requires_grad_(True)
    msg_ref = None if msg_base is None else msg_base.clone().requires_grad_(True)
    out_ref = upstream_fwd(
        layer,
        h_ref,
        bs_ref,
        messages=msg_ref,
        attention_mask=None,
        relative_distance=rel_dist,
        conv_mask=None,
        cache=None,
        cache_offset=0,
        position_ids=pos_ids,
    )
    out_ref.backward(cot)
    ref_param_grads = {name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None}
    layer.zero_grad()

    # Fused path: record self_attn inputs to verify shared identity on pass-1 sliding loop layers.
    seen_attn_inputs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
    orig_attn_fwd = layer.self_attn.forward

    def spy_attn(*a, **kw):
        seen_attn_inputs.append((kw["hidden_states"], kw.get("key_hidden_states"), kw.get("value_hidden_states")))
        return orig_attn_fwd(*a, **kw)

    monkeypatch.setattr(layer.self_attn, "forward", spy_attn)
    # Attach message-gate patch for _fused_out_norm handling (safe idempotent bind on this test instance).
    mg_patched = inkling2_family._message_gate_forward
    for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
        gate = getattr(layer, gname)
        monkeypatch.setattr(gate, "forward", mg_patched.__get__(gate, type(gate)))

    h_got = h_base.clone().requires_grad_(True)
    bs_got = bs_base.clone().requires_grad_(True)
    msg_got = None if msg_base is None else msg_base.clone().requires_grad_(True)
    out_got = inkling2_family._run_fused_decoder_layer(
        layer,
        h_got,
        bs_got,
        msg_got,
        None,
        rel_dist,
        None,
        None,
        0,
        {"position_ids": pos_ids},
        is_full=is_full,
        is_loop=True,
    )
    out_got.backward(cot)

    torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_got.grad, h_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(bs_got.grad, bs_ref.grad, rtol=1e-4, atol=1e-4)
    if with_messages:
        torch.testing.assert_close(msg_got.grad, msg_ref.grad, rtol=1e-4, atol=1e-4)
    for name, ref_g in ref_param_grads.items():
        got_g = dict(layer.named_parameters())[name].grad
        assert got_g is not None, f"missing grad for {name}"
        torch.testing.assert_close(got_g, ref_g, rtol=1e-4, atol=1e-4)

    if not is_full and not with_messages:
        q_in, k_in, v_in = seen_attn_inputs[0]
        assert k_in is q_in and v_in is q_in, "pass-1 sliding loop must share one tensor for 4-way batched LoRA_A"

    # Guard checks: hooked RMSNorm or DTensor-like query disables the fused path cleanly.
    h_cuda = h_base.as_subclass(_FakeCudaTensor)
    bs_cuda = bs_base.as_subclass(_FakeCudaTensor)
    assert not inkling2_family._can_run_fused_decoder_layer(
        layer, h_cuda, bs_cuda, None, is_full=is_full, is_loop=True
    )


@pytest.mark.parametrize("bm", [32, 64])
@pytest.mark.parametrize("extent", [1, 13, 16, 64, 73, 128, 1024])
def test_relative_attn_aligned_bias_algebra_and_diagonal_dp_fold(bm, extent):
    """CTA-contiguous aligned bias packing, ``scale_log2`` folding, and zero-copy diagonal ``dP`` reduction match
    naive ``R @ proj`` forward and exact autograd backward across non-divisible extents and chunk offsets."""
    torch.manual_seed(1100 + bm * 13 + extent)
    e_base, e_pad = _aligned_bias_geometry(extent, bm)
    assert e_base >= extent and e_base % bm == 0 and e_pad == e_base + bm
    if bm == 64 and extent == 1024:
        assert (e_base, e_pad) == (1024, 1088)

    b_size, h_q = 2, 3
    seq_len = min(bm * 2 + 9, max(bm + 7, extent + 5)) if extent <= 128 else bm * 2 + 11
    q_lo = bm if seq_len > bm + 3 else 0
    q_hi = seq_len
    s_chunk = q_hi - q_lo
    num_q_blks = (s_chunk + bm - 1) // bm

    rel_states = torch.randn(b_size, seq_len, h_q, 16, dtype=torch.float64, requires_grad=True)
    proj = torch.randn(16, extent, dtype=torch.float64, requires_grad=True)

    # Forward check (both unscaled and log2-scaled).
    for scale_log2 in (False, True):
        p_rev_pad = _build_p_rev_pad(proj.detach(), e_base, bm, torch.float64, scale_log2=scale_log2)
        assert p_rev_pad.shape == (16, e_base + 2 * bm)
        b_aligned = _eager_build_aligned_bias(rel_states.detach(), p_rev_pad, q_lo, q_hi, bm, e_pad)
        assert b_aligned.shape == (b_size * h_q, num_q_blks, bm, e_pad)

        # Reference naive logits [B, H_q, S, E]
        naive_logits = (rel_states.detach() @ proj.detach()).permute(0, 2, 1, 3)
        if scale_log2:
            naive_logits = naive_logits * (1.0 / math.log(2.0))

        for b in range(b_size):
            for h in range(h_q):
                bh = b * h_q + h
                for q_blk in range(num_q_blks):
                    q0 = q_lo + q_blk * bm
                    for i in range(bm):
                        q = q0 + i
                        row = b_aligned[bh, q_blk, i]
                        if q >= q_hi:
                            torch.testing.assert_close(row, torch.zeros_like(row), rtol=0, atol=1e-12)
                            continue
                        # Aligned column c maps to distance d = e_base + i - c.
                        cols = torch.arange(e_pad)
                        dists = e_base + i - cols
                        valid_d = (dists >= 0) & (dists < extent)
                        expected = torch.zeros(e_pad, dtype=torch.float64)
                        expected[valid_d] = naive_logits[b, h, q, dists[valid_d]]
                        torch.testing.assert_close(row, expected, rtol=1e-11, atol=1e-11)

    # Exact backward adjoint check: random cotangent dB_aligned (zero on padded Q rows and out-of-range distances).
    db_aligned = torch.randn(b_size * h_q, num_q_blks, bm, e_pad, dtype=torch.float64)
    p_rev_unscaled = _build_p_rev_pad(proj.detach(), e_base, bm, torch.float64, scale_log2=False)

    # Zero padded Q rows in dB_aligned as the attention backward kernel guarantees.
    for q_blk in range(num_q_blks):
        q0 = q_lo + q_blk * bm
        if q0 + bm > q_hi:
            db_aligned[:, q_blk, q_hi - q0 :, :] = 0.0

    # Compute exact reference loss = <B_aligned(rel_states, proj), db_aligned> via autograd on naive matmul.
    naive_b = torch.zeros(b_size * h_q, num_q_blks, bm, e_pad, dtype=torch.float64)
    naive_all = (rel_states @ proj).permute(0, 2, 1, 3)  # [B, H_q, S, E]
    for q_blk in range(num_q_blks):
        q0 = q_lo + q_blk * bm
        for i in range(bm):
            q = q0 + i
            if q >= q_hi:
                continue
            cols = torch.arange(e_pad)
            dists = e_base + i - cols
            valid_d = (dists >= 0) & (dists < extent)
            naive_b[:, q_blk, i, valid_d] = naive_all[:, :, q, dists[valid_d]].reshape(b_size * h_q, -1)
    loss = (naive_b * db_aligned).sum()
    dr_ref, dp_ref = torch.autograd.grad(loss, (rel_states, proj))

    # Kernel adjoint for dR: per row_i, dB[:, :, i, :] @ P_rev_pad[:, shift:shift+e_pad]^T.
    dr_got = torch.zeros_like(rel_states)
    db_bh_blk = db_aligned.view(b_size, h_q, num_q_blks, bm, e_pad)
    for i in range(bm):
        shift = bm - 1 - i
        p_slice = p_rev_unscaled[:, shift : shift + e_pad]  # [16, e_pad]
        dr_i = db_bh_blk[:, :, :, i, :] @ p_slice.t()  # [B, H_q, num_q_blks, 16]
        for q_blk in range(num_q_blks):
            q = q_lo + q_blk * bm + i
            if q < q_hi:
                dr_got[:, q, :, :] = dr_i[:, :, q_blk, :]
    torch.testing.assert_close(dr_got, dr_ref, rtol=1e-11, atol=1e-11)

    # Kernel adjoint for dP: dp_shifted[i] = R[i]^T @ dB[i], then zero-copy diagonal fold + flip(-1).
    r_slice = rel_states.detach()[:, q_lo:q_hi, :, :]
    if num_q_blks * bm > s_chunk:
        r_slice = torch.cat(
            [r_slice, torch.zeros(b_size, num_q_blks * bm - s_chunk, h_q, 16, dtype=torch.float64)], dim=1
        )
    r_blk = r_slice.view(b_size, num_q_blks, bm, h_q, 16).permute(0, 3, 1, 2, 4).reshape(-1, bm, 16)
    db_flat = db_aligned.reshape(-1, bm, e_pad)
    dp_shifted = torch.einsum("mir,mic->irc", r_blk, db_flat)
    dp_got = _reduce_dp_shifted_to_rev(dp_shifted, e_base, extent).flip(-1)
    torch.testing.assert_close(dp_got, dp_ref, rtol=1e-11, atol=1e-11)

    # Verify OOM-safe chunking with aligned e_pad=1088 across 4k..64k contexts.
    if bm == 64 and extent == 1024:
        for seq_ctx in (4096, 16384, 32768, 65536):
            chunk = _q_chunk_size(1, seq_ctx, 24, e_pad, 2, bm)
            assert 0 < chunk <= seq_ctx
            if chunk < seq_ctx:
                assert chunk % bm == 0
                assert chunk * 24 * e_pad * 2 <= 512 * 1024 * 1024


_REL_ATTN_INTERP_MARKER = "REL_ATTN_INTERP_MISMATCHES:"
_REL_ATTN_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import halo.kernels.inkling2_relative_attn as ra

findings = []
torch.manual_seed(1234)
# Exercise non-divisible S=70, BM=BN=32 (fp32), sliding (HAS_DISTANT=False) + full (HAS_DISTANT=True),
# packed doc restarts, padding mask, and forced multi-chunking (q_chunk=32 < 70).
orig_chunk = ra._q_chunk_size
for case_name, window, with_mask, force_chunk in [
    ("sliding_packed", 32, False, False),
    ("full_packed_mask", None, True, False),
    ("full_multichunk", None, False, True),
    ("full_multichunk_single_doc", None, False, True),
]:
    if force_chunk:
        ra._q_chunk_size = lambda *_a, **_kw: 32
    else:
        ra._q_chunk_size = orig_chunk
    B, H_q, H_kv, S, D, E = 1, 2, 1, (105 if case_name == "full_multichunk_single_doc" else 70), 64, 32
    q0 = torch.randn(B, H_q, S, D, dtype=torch.float32) * 0.2
    k0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    v0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    r0 = torch.randn(B, S, H_q, 16, dtype=torch.float32) * 0.2
    p0 = torch.randn(16, E, dtype=torch.float32) * 0.2
    s0 = torch.randn(B, H_q, S, 1, dtype=torch.float32) * 0.2
    if case_name == "full_multichunk_single_doc":
        pos = torch.arange(S).unsqueeze(0)
    else:
        pos = torch.cat([torch.arange(20), torch.arange(15), torch.arange(35)]).unsqueeze(0)
    mask = torch.ones(B, S, dtype=torch.long) if with_mask else None
    if mask is not None:
        mask[0, 18:20] = 0
        mask[0, 65:] = 0
    cot = torch.randn(B, S, H_q, D, dtype=torch.float32) * 0.2
    scale = D ** -0.5

    q_e, k_e, v_e, r_e, p_e, s_e = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    out_e = ra.eager_inkling2_relative_attention(
        q_e, k_e, v_e, r_e, p_e, s_e, scale, position_ids=pos, attention_mask=mask, sliding_window=window
    )
    grads_e = torch.autograd.grad((out_e * cot).sum(), (q_e, k_e, v_e, r_e, p_e, s_e))

    # Run Triton kernels on CPU via TRITON_INTERPRET=1 directly through _Inkling2RelativeAttention.
    q_t, k_t, v_t, r_t, p_t, s_t = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    fk, lq = ra._document_bounds(pos, window, B, S)
    vk = ra._cached_valid_k(mask, q_t.device)
    has_dist = window is None or window > E
    out_t = ra._Inkling2RelativeAttention.apply(q_t, k_t, v_t, r_t, p_t, s_t, fk, lq, vk, scale, has_dist, False)
    grads_t = torch.autograd.grad((out_t * cot).sum(), (q_t, k_t, v_t, r_t, p_t, s_t))

    out_diff = (out_t.detach() - out_e.detach()).abs().max().item()
    if out_diff > 1e-4:
        findings.append(f"{{case_name}} out_diff={{out_diff:.2e}}")
    for gname, gt, ge in zip(("dq", "dk", "dv", "dr", "dp", "ds"), grads_t, grads_e):
        diff = (gt - ge).abs().max().item()
        if diff > 5e-4:
            findings.append(f"{{case_name}} {{gname}}={{diff:.2e}}")

print({_REL_ATTN_INTERP_MARKER!r} + "|".join(findings))
"""


def test_relative_attn_triton_interpreted_parity_and_gradients():
    """All 7 aligned-bias Triton kernels match eager forward and exact backward gradients under ``TRITON_INTERPRET=1``
    across sliding/full, non-divisible ``S``, packed doc restarts, padding masks, and forced multi-chunking."""
    spec = importlib.util.find_spec("triton")
    if spec is None or spec.loader is None:
        pytest.skip("Triton interpreter unavailable on this host")
    assert probe_findings(_REL_ATTN_INTERP_PROBE, _REL_ATTN_INTERP_MARKER) == []


@pytest.mark.parametrize(
    "case_name,seq_len,bm,extent,window,q_chunk,doc_lens,with_pad",
    [
        ("full_multichunk_packed", 70, 32, 32, None, 32, (20, 15, 35), False),
        ("full_multichunk_single_doc", 140, 32, 32, None, 32, (140,), False),
        ("sliding_multichunk_packed_pad", 140, 32, 32, 32, 32, (1, 18, 45, 76), True),
        ("full_multichunk_bm64_odd", 197, 64, 64, None, 64, (1, 63, 70, 63), False),
        ("full_multichunk_nonpow2_extent", 110, 32, 19, None, 32, (110,), False),
    ],
)
def test_relative_attn_multichunk_dk_dv_schedule_and_exact_grads(
    case_name, seq_len, bm, extent, window, q_chunk, doc_lens, with_pad
):
    """Exact pure-PyTorch mirror of ``_rel_attn_bwd_dk_dv_kernel``'s chunked tile schedule and ``B_aligned`` pointer
    stepping reproduces eager ``dK`` and ``dV`` to fp64 precision across empty/partial chunks, packed-document restarts
    with ``last_q < q_chunk_start``, distant unmasked tiles, and non-divisible sequence lengths and extents."""
    torch.manual_seed(3030 + seq_len + extent)
    b_size, h_q, h_kv, head_dim = 1, 2, 1, 16
    groups = h_q // h_kv
    bn = bm
    e_base, e_pad = _aligned_bias_geometry(extent, bm)
    scale = head_dim**-0.5
    log2e = 1.0 / math.log(2.0)
    scale_log2 = scale * log2e
    has_distant = window is None or window > extent

    q = (torch.randn(b_size, h_q, seq_len, head_dim, dtype=torch.float64) * 0.2).requires_grad_(True)
    k = (torch.randn(b_size, h_kv, seq_len, head_dim, dtype=torch.float64) * 0.2).requires_grad_(True)
    v = (torch.randn(b_size, h_kv, seq_len, head_dim, dtype=torch.float64) * 0.2).requires_grad_(True)
    r = torch.randn(b_size, seq_len, h_q, 16, dtype=torch.float64) * 0.2
    p = torch.randn(16, extent, dtype=torch.float64) * 0.2
    sinks = torch.randn(b_size, h_q, seq_len, 1, dtype=torch.float64) * 0.2
    pos = torch.cat([torch.arange(d) for d in doc_lens]).unsqueeze(0)
    assert pos.shape == (1, seq_len)
    mask = torch.ones(b_size, seq_len, dtype=torch.long) if with_pad else None
    if mask is not None:
        mask[0, 10:14] = 0
        mask[0, -5:] = 0
    cot = torch.randn(b_size, seq_len, h_q, head_dim, dtype=torch.float64) * 0.2

    # Exact eager reference forward + gradients.
    out_e = eager_inkling2_relative_attention(
        q, k, v, r, p, sinks, scale, position_ids=pos, attention_mask=mask, sliding_window=window
    )
    dk_ref, dv_ref = torch.autograd.grad((out_e * cot).sum(), (k, v))

    # Precompute exact lse and delta (matching forward + preprocess).
    first_key, last_query = _document_bounds(pos, window, b_size, seq_len)
    k_exp = (
        k.detach()[:, :, None, :, :]
        .expand(b_size, h_kv, groups, seq_len, head_dim)
        .reshape(b_size, h_q, seq_len, head_dim)
    )
    scores = torch.matmul(q.detach(), k_exp.transpose(-1, -2)) * scale
    rel_logits = torch.matmul(r, p).transpose(1, 2)
    idx = torch.arange(seq_len)
    dist = idx[:, None] - idx[None, :]
    bias = rel_logits.gather(-1, dist.clamp(0, extent - 1)[None, None].expand(b_size, h_q, -1, -1)).masked_fill(
        (dist < 0) | (dist >= extent), 0.0
    )
    valid_full = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= first_key[:, :, None])
    if mask is not None:
        valid_full = valid_full & mask.bool()[:, None, :]
    scores = (scores + bias).masked_fill(~valid_full[:, None, :, :], float("-inf"))
    lse = torch.logsumexp(torch.cat([scores, sinks], dim=-1), dim=-1)  # [B, H_q, S]
    delta = (out_e.detach() * cot).sum(dim=-1).transpose(1, 2)  # [B, H_q, S]

    p_rev_pad_log2 = _build_p_rev_pad(p, e_base, bm, torch.float64, scale_log2=True)
    dk_acc = torch.zeros(b_size, h_kv, seq_len, head_dim, dtype=torch.float64)
    dv_acc = torch.zeros(b_size, h_kv, seq_len, head_dim, dtype=torch.float64)
    visited = torch.zeros(h_kv, seq_len, seq_len, dtype=torch.int64)

    for q_lo in range(0, seq_len, q_chunk):
        q_hi = min(q_lo + q_chunk, seq_len)
        b_aligned = _eager_build_aligned_bias(r, p_rev_pad_log2, q_lo, q_hi, bm, e_pad)
        num_q_blks = b_aligned.shape[1]

        for k_blk in range((seq_len + bn - 1) // bn):
            k0 = k_blk * bn
            k_offs = torch.arange(k0, k0 + bn)
            k_mask = k_offs < seq_len
            k_clamped = k_offs.clamp(max=seq_len - 1)
            last_q = torch.where(k_mask, last_query[0, k_clamped], 0)
            vk = (mask[0, k_clamped].bool() & k_mask) if with_pad else k_mask

            # Exact mirror of _rel_attn_bwd_dk_dv_kernel schedule equations.
            q_active_lo = min(max(k0, q_lo), q_hi)
            q_active_hi = max(min(int(last_q.max().item()) + 1, q_hi), q_active_lo)
            has_work = q_active_hi > q_active_lo
            q_start = min(q_lo + (max(q_active_lo - q_lo, 0) // bm) * bm, q_active_hi) if has_work else q_active_hi
            near_q_hi = min(q_active_hi, k0 + e_base + bm)
            q_distant_start = (
                min(max(q_lo + ((max(near_q_hi - q_lo, 0) + bm - 1) // bm) * bm, q_start), q_active_hi)
                if has_work
                else q_active_hi
            )
            if with_pad:
                q_full_start = q_full_end = q_start
                q_dist_full_end = q_distant_start
            else:
                min_last_q = int(last_q.min().item())
                k_tile_full = k0 + bn <= seq_len
                q_full_lo_raw = max(k0 + bn, q_start)
                q_full_start_cand = q_lo + ((max(q_full_lo_raw - q_lo, 0) + bm - 1) // bm) * bm
                q_full_hi_raw = min(min_last_q + 1, q_distant_start)
                q_full_end_cand = q_lo + (max(q_full_hi_raw - q_lo, 0) // bm) * bm
                can_unmask = has_work and k_tile_full and (q_full_end_cand > q_full_start_cand)
                q_full_start = q_full_start_cand if can_unmask else q_start
                q_full_end = q_full_end_cand if can_unmask else q_start
                dist_hi_raw = min(min_last_q + 1, q_active_hi)
                dist_full_cand = q_lo + (max(dist_hi_raw - q_lo, 0) // bm) * bm
                can_dist_unmask = (
                    has_work and k_tile_full and (q_distant_start >= k0 + bn) and (dist_full_cand > q_distant_start)
                )
                q_dist_full_end = dist_full_cand if can_dist_unmask else q_distant_start

            # Invariant check: non-decreasing bounds inside [q_lo, q_hi], 0 iterations when not has_work.
            assert (
                q_lo
                <= q_start
                <= q_full_start
                <= q_full_end
                <= q_distant_start
                <= q_dist_full_end
                <= q_active_hi
                <= q_hi
            )
            if not has_work:
                assert q_start == q_full_start == q_full_end == q_distant_start == q_dist_full_end == q_active_hi

            k_tile = torch.where(k_mask[:, None], k.detach()[0, 0, k_clamped], 0.0)
            v_tile = torch.where(k_mask[:, None], v.detach()[0, 0, k_clamped], 0.0)
            dk_tile = dk_acc[0, 0, k_clamped].clone()
            dv_tile = dv_acc[0, 0, k_clamped].clone()

            for g in range(groups):
                q_blk_cur = (q_start - q_lo) // bm
                c0_cur = e_base - q_start + k0

                def _step(q0_val: int, *, use_bias: bool, masked: bool) -> None:
                    nonlocal dk_tile, dv_tile, q_blk_cur, c0_cur
                    q_offs = torch.arange(q0_val, q0_val + bm)
                    q_mask = q_offs < q_hi
                    q_clamped = q_offs.clamp(max=seq_len - 1)
                    if not masked:
                        assert bool(q_mask.all()) and bool(k_mask.all())
                    q_t = torch.where(q_mask[:, None], q.detach()[0, g, q_clamped], 0.0)
                    do_t = torch.where(q_mask[:, None], cot[0, q_clamped, g], 0.0)
                    lse_t = torch.where(q_mask, lse[0, g, q_clamped], 0.0) * log2e
                    delta_t = torch.where(q_mask, delta[0, g, q_clamped], 0.0)
                    kt_q = (k_tile @ q_t.t()) * scale_log2
                    if use_bias:
                        assert 0 <= q_blk_cur < num_q_blks and c0_cur >= 0 and c0_cur + bn <= e_pad
                        bias_t = b_aligned[g, q_blk_cur, :, c0_cur : c0_cur + bn].t()
                        logits = kt_q + bias_t - lse_t[None, :]
                        q_blk_cur += 1
                        c0_cur -= bm
                    else:
                        logits = kt_q - lse_t[None, :]
                    if masked:
                        fk_q = torch.where(q_mask, first_key[0, q_clamped], seq_len)
                        valid_t = (
                            (k_offs[:, None] >= fk_q[None, :])
                            & (k_offs[:, None] <= q_offs[None, :])
                            & k_mask[:, None]
                            & q_mask[None, :]
                        )
                        if with_pad:
                            valid_t = valid_t & vk[:, None]
                        p_t = torch.where(valid_t, torch.exp2(logits), 0.0)
                        dp_t = v_tile @ do_t.t()
                        ds_t = torch.where(valid_t, p_t * (dp_t - delta_t[None, :]), 0.0)
                    else:
                        # Unmasked invariant: every (k, q) pair in this tile MUST be valid in valid_full!
                        assert bool(valid_full[0, q0_val : q0_val + bm, k0 : k0 + bn].all())
                        p_t = torch.exp2(logits)
                        dp_t = v_tile @ do_t.t()
                        ds_t = p_t * (dp_t - delta_t[None, :])
                    dv_tile = dv_tile + p_t @ do_t
                    dk_tile = dk_tile + ds_t @ q_t
                    if g == 0:
                        k_valid = k_offs[k_mask]
                        q_valid = q_offs[q_mask]
                        visited[0, k_valid[:, None], q_valid[None, :]] += 1

                for q0_val in range(q_start, q_full_start, bm):
                    _step(q0_val, use_bias=True, masked=True)
                if not with_pad:
                    for q0_val in range(q_full_start, q_full_end, bm):
                        _step(q0_val, use_bias=True, masked=False)
                for q0_val in range(q_full_end, q_distant_start, bm):
                    _step(q0_val, use_bias=True, masked=True)
                if has_distant:
                    if not with_pad:
                        for q0_val in range(q_distant_start, q_dist_full_end, bm):
                            _step(q0_val, use_bias=False, masked=False)
                    for q0_val in range(q_dist_full_end, q_active_hi, bm):
                        _step(q0_val, use_bias=False, masked=True)

            if q_hi == seq_len:
                dk_tile = dk_tile * scale
            dk_acc[0, 0, k_offs[k_mask]] = dk_tile[k_mask]
            dv_acc[0, 0, k_offs[k_mask]] = dv_tile[k_mask]

    # Every valid (k, q) pair must be visited ONCE (never missed, never double-counted).
    assert bool((visited[0][valid_full[0].t()] == 1).all()), f"{case_name}: invalid visit counts"
    torch.testing.assert_close(dk_acc, dk_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(dv_acc, dv_ref, rtol=1e-11, atol=1e-11)


def test_attn_res_routing_and_wide_m_fused_norm_parity():
    """``_can_single_pass`` caps register-resident single-pass at 8192 floats (routing ``M_PAD >= 4`` at ``H=2304``
    and ``H=4608`` to zero-spill ``BLOCK_H=256`` tiled kernels), and fused-norm AttnRes + its exact 2-pass backward
    identity match fp64 autograd across ``M=5..16``, ``Q=1,3``, ``q_first``, and empty ``S=0``."""
    # Routing contract: zero spills at Inkling-2-Mini (H=2304) and Inkling-2-Small (H=4608).
    assert _can_single_pass(2, 2304) is True
    assert _can_single_pass(4, 2304) is False
    assert _can_single_pass(8, 2304) is False
    assert _can_single_pass(4, 2048) is True
    assert _can_single_pass(2, 4096) is True
    assert _can_single_pass(2, 4608) is False
    assert _tiled_block_h_for_m(4) == 256
    assert _tiled_block_h_for_m(8) == 256
    assert _tiled_block_h_for_m(16) == 128

    torch.manual_seed(2026)
    eps, norm_eps = 1e-6, 1e-5

    # Parity + gradcheck for wide K=4,5,8,15 (M=5,6,9,16) and non-power-of-2 H=36.
    for k_blocks, q_count, q_first in ((4, 1, False), (5, 3, True), (8, 1, False), (15, 3, False)):
        bs = torch.randn(1, 3, k_blocks, 12, dtype=torch.float64, requires_grad=True)
        partial = torch.randn(1, 3, 12, dtype=torch.float64, requires_grad=True)
        queries = torch.randn(q_count, 12, dtype=torch.float64, requires_grad=True)
        norm_w = (torch.randn(q_count, 12, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)

        assert torch.autograd.gradcheck(
            lambda b, p, q, nw: inkling2_attention_residual(
                b, p, q, eps, norm_weights=nw, norm_eps=norm_eps, out_dtype=torch.float64, q_first=q_first
            ),
            (bs, partial, queries, norm_w),
            eps=1e-6,
        )

        # Explicitly verify the exact 2-pass tiled backward algebra (dw = rstd_out*<u,gw> - coeff_out*<u,y>).
        out = inkling2_attention_residual(
            bs, partial, queries, eps, norm_weights=norm_w, norm_eps=norm_eps, out_dtype=torch.float64, q_first=q_first
        )
        cot = torch.randn_like(out)
        dbs_ref, dp_ref, dq_ref, dnw_ref = torch.autograd.grad((out * cot).sum(), (bs, partial, queries, norm_w))

        stacked = torch.cat([bs.detach(), partial.detach().unsqueeze(-2)], dim=-2)  # [1, 3, M, H]
        h_dim = stacked.shape[-1]
        rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
        u = stacked * rstd  # [1, 3, M, H]
        w = (u @ queries.detach().t() * h_dim**-0.5).softmax(dim=-2)  # [1, 3, M, Q]
        y = w.transpose(-1, -2) @ u  # [1, 3, Q, H]
        rstd_out = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + norm_eps)  # [1, 3, Q, 1]
        go = cot.movedim(0, -2) if q_first else cot  # [1, 3, Q, H]
        gw = go * norm_w.detach()
        dot_u_gw = torch.einsum("bsmh,bsqh->bsmq", u, gw)
        dot_u_y = torch.einsum("bsmh,bsqh->bsmq", u, y)
        dot_gw_y = (gw * y).sum(dim=-1, keepdim=True)  # [1, 3, Q, 1]
        coeff_out = rstd_out.pow(3) * (dot_gw_y / h_dim)  # [1, 3, Q, 1]
        dw = rstd_out.squeeze(-1).unsqueeze(-2) * dot_u_gw - coeff_out.squeeze(-1).unsqueeze(-2) * dot_u_y
        c_q = (w * dw).sum(dim=-2, keepdim=True)
        d_scores_scaled = w * (dw - c_q) * (h_dim**-0.5)
        dot_uq = torch.einsum("bsmh,qh->bsmq", u, queries.detach())
        dot_du_u = (w * dw + d_scores_scaled * dot_uq).sum(dim=-1, keepdim=True)
        dy = gw * rstd_out - coeff_out * y
        du = torch.einsum("bsmq,bsqh->bsmh", w, dy) + torch.einsum("bsmq,qh->bsmh", d_scores_scaled, queries.detach())
        dx = rstd * (du - (dot_du_u / h_dim) * u)
        dq_got = torch.einsum("bsmq,bsmh->qh", d_scores_scaled * rstd, stacked)
        dnw_got = (go * y * rstd_out).sum(dim=(0, 1))

        torch.testing.assert_close(dx[..., :-1, :], dbs_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(dx[..., -1, :], dp_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(dq_got, dq_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(dnw_got, dnw_ref, rtol=1e-10, atol=1e-10)

    # Empty S=0 with K=5, fused norm.
    bs_e = torch.empty(1, 0, 5, 36, dtype=torch.bfloat16, requires_grad=True)
    p_e = torch.empty(1, 0, 36, dtype=torch.bfloat16, requires_grad=True)
    q_e = torch.randn(3, 36, dtype=torch.float32, requires_grad=True)
    nw_e = torch.ones(3, 36, dtype=torch.bfloat16, requires_grad=True)
    out_e = inkling2_attention_residual(
        bs_e, p_e, q_e, eps, norm_weights=nw_e, norm_eps=norm_eps, out_dtype=torch.bfloat16, q_first=True
    )
    assert out_e.shape == (3, 1, 0, 36) and out_e.dtype == torch.bfloat16
    out_e.sum().backward()
    assert bs_e.grad.shape == bs_e.shape and p_e.grad.shape == p_e.shape
    assert torch.equal(q_e.grad, torch.zeros_like(q_e)) and torch.equal(nw_e.grad, torch.zeros_like(nw_e))


def test_l2_clip_strided_packed_layout_and_parity():
    """``_as_strided_4d_heads`` preserves zero-copy strided views from packed ``[B, S, N]`` projections (and copies
    non-uniform layouts), and ``inkling2_l2_clip`` matches dense inputs across unscaled, scaled, and log-scaled."""
    torch.manual_seed(2027)
    for b_size, seq_len, h_q, head_dim, extra in ((1, 1, 4, 8, 24), (2, 1, 4, 8, 24), (2, 5, 4, 8, 32)):
        packed = torch.randn(b_size, seq_len, h_q * head_dim + extra, dtype=torch.float64)
        strided = packed[..., extra : extra + h_q * head_dim].view(b_size, seq_len, h_q, head_dim)
        x_view, st_x = _as_strided_4d_heads(strided)
        assert x_view.data_ptr() == strided.data_ptr()
        if seq_len > 1 or b_size > 1:
            assert st_x == h_q * head_dim + extra
        # Verify flat offset indexing matches element (b, s, h, d).
        flat = packed.reshape(-1)
        base_off = extra
        for b in range(b_size):
            for s in range(seq_len):
                for h in range(h_q):
                    tok = b * seq_len + s
                    got = flat[base_off + tok * st_x + h * head_dim : base_off + tok * st_x + (h + 1) * head_dim]
                    torch.testing.assert_close(got, strided[b, s, h], rtol=0, atol=0)

    # Transposed layout cannot use a single token stride -> safely copies to contiguous.
    t_nonuniform = torch.randn(2, 4, 5, 8).transpose(1, 2)
    x_copy, st_copy = _as_strided_4d_heads(t_nonuniform)
    assert x_copy.is_contiguous() and st_copy == 4 * 8

    # End-to-end gradient parity on strided LogScaledL2Clip slice.
    packed_in = torch.randn(2, 5, 64, dtype=torch.float64, requires_grad=True)
    scale = (torch.randn(4, 8, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
    pos = torch.arange(5).unsqueeze(0).expand(2, -1)
    assert torch.autograd.gradcheck(
        lambda p, sc: inkling2_l2_clip(
            p[..., 16:48].view(2, 5, 4, 8),
            1.5,
            scale=sc,
            position_ids=pos,
            log_scaling_alpha=0.15,
            log_scaling_n_floor=2.0,
        ),
        (packed_in, scale),
        eps=1e-6,
    )


def test_packed_frozen_linear_group_zero_vram_prefix_and_exact_grads():
    """``try_fused_packed_frozen_linear`` packs frozen base weights in-place with zero extra storage, shares one
    6-way buffer across 6-way and 4-way prefix calls, matches eager forward/backward (including partial grads,
    frozen ``x``, wide zero-cat ``mm/addmm_``, and fp64 gradcheck), and cleanly handles ``deepcopy``,
    ``load_state_dict(assign=True)``, hooks, trainable bases, and DTensor guards."""
    torch.manual_seed(2028)
    in_dim = 12
    # Layout mirrors Inkling-2 sliding attention: [wide gate=16, wide q=16, narrow r=6, narrow sink=4, narrow k=8, v=8].
    gate = nn.Linear(in_dim, 16, bias=False)
    q = _StubLoraLinear(in_dim, 16, rank=4, alpha=8.0)
    r = _StubLoraLinear(in_dim, 6, rank=4, alpha=8.0)
    sink = nn.Linear(in_dim, 4, bias=False)
    k = _StubLoraLinear(in_dim, 8, rank=4, alpha=8.0)
    v = _StubLoraLinear(in_dim, 8, rank=4, alpha=8.0)
    for mod in (gate, sink):
        mod.weight.requires_grad_(False)
    for mod in (q, r, k, v):
        mod.base_layer.weight.requires_grad_(False)
        nn.init.normal_(mod.lora_B["default"].weight, std=0.2)

    owner = nn.Module()
    owner.gate, owner.q, owner.r, owner.sink, owner.k, owner.v = gate, q, r, sink, k, v
    pack_all = (gate, q, r, sink, k, v)
    prefix_4 = (gate, q, r, sink)

    # Snapshot initial state_dict values before in-place packing.
    orig_sd = {name: val.clone() for name, val in owner.state_dict().items()}
    total_base_bytes = sum((m.weight if isinstance(m, nn.Linear) else m.base_layer.weight).nbytes for m in pack_all)

    def _eager_all(x, mods):
        return tuple(m(x) if isinstance(m, nn.Linear) else m.eager_forward(x) for m in mods)

    # 1. Start with 4-way prefix call first (exercises out-of-order prefix pack), then 6-way call on SAME storage.
    x_4 = torch.randn(2, 5, in_dim, requires_grad=True)
    outs_4 = try_fused_packed_frozen_linear(owner, "_cache", x_4, prefix_4, pack_modules=pack_all)
    assert outs_4 is not None and len(outs_4) == 4
    cache = owner._cache
    assert isinstance(cache, _PackedBaseCache)
    assert cache.packed_w.untyped_storage().nbytes() == total_base_bytes
    # Every base parameter points into the exact same contiguous storage (zero extra VRAM) with exact state_dict.
    base_params = [m.weight if isinstance(m, nn.Linear) else m.base_layer.weight for m in pack_all]
    assert len({p.untyped_storage().data_ptr() for p in base_params}) == 1
    assert base_params[0].untyped_storage().data_ptr() == cache.packed_w.untyped_storage().data_ptr()
    for name, orig_val in orig_sd.items():
        torch.testing.assert_close(owner.state_dict()[name], orig_val, rtol=0, atol=0)

    cots_4 = [torch.randn_like(o) for o in outs_4]
    sum((o * c).sum() for o, c in zip(outs_4, cots_4, strict=True)).backward()
    dx4_got = x_4.grad.clone()
    grads4_got = {n: p.grad.clone() for n, p in owner.named_parameters() if p.grad is not None}
    owner.zero_grad()

    x_4e = x_4.detach().clone().requires_grad_(True)
    outs_4e = _eager_all(x_4e, prefix_4)
    sum((o * c).sum() for o, c in zip(outs_4e, cots_4, strict=True)).backward()
    for o_g, o_e in zip(outs_4, outs_4e, strict=True):
        torch.testing.assert_close(o_g.detach(), o_e.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dx4_got, x_4e.grad, rtol=1e-5, atol=1e-5)
    for n, g_g in grads4_got.items():
        torch.testing.assert_close(g_g, dict(owner.named_parameters())[n].grad, rtol=1e-5, atol=1e-5)
    owner.zero_grad()

    # 2. 6-way call reuses the exact same _PackedBaseCache without reallocating.
    x_6 = torch.randn(2, 5, in_dim, requires_grad=True)
    outs_6 = try_fused_packed_frozen_linear(owner, "_cache", x_6, pack_all, pack_modules=pack_all)
    assert outs_6 is not None and len(outs_6) == 6
    assert owner._cache is cache
    cots_6 = [torch.randn_like(o) for o in outs_6]
    # Exercise partial upstream grads (drop sink and k grads).
    (
        (outs_6[0] * cots_6[0]).sum()
        + (outs_6[1] * cots_6[1]).sum()
        + (outs_6[2] * cots_6[2]).sum()
        + (outs_6[5] * cots_6[5]).sum()
    ).backward()
    dx6_got = x_6.grad.clone()
    grads6_got = {n: p.grad.clone() for n, p in owner.named_parameters() if p.grad is not None}
    owner.zero_grad()

    x_6e = x_6.detach().clone().requires_grad_(True)
    outs_6e = _eager_all(x_6e, pack_all)
    (
        (outs_6e[0] * cots_6[0]).sum()
        + (outs_6e[1] * cots_6[1]).sum()
        + (outs_6e[2] * cots_6[2]).sum()
        + (outs_6e[5] * cots_6[5]).sum()
    ).backward()
    for o_g, o_e in zip(outs_6, outs_6e, strict=True):
        torch.testing.assert_close(o_g.detach(), o_e.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dx6_got, x_6e.grad, rtol=1e-5, atol=1e-5)
    assert set(grads6_got) == {n for n, p in owner.named_parameters() if p.grad is not None}
    for n, g_g in grads6_got.items():
        torch.testing.assert_close(g_g, dict(owner.named_parameters())[n].grad, rtol=1e-5, atol=1e-5)
    owner.zero_grad()

    # 3. Frozen x (layer-0 embeddings) and all-plain wide sibling pair (MessageGate pattern: N0=N1=24 >= K=8).
    x_frozen = torch.randn(2, 4, in_dim, requires_grad=False)
    outs_fr = try_fused_packed_frozen_linear(owner, "_cache", x_frozen, pack_all, pack_modules=pack_all)
    assert outs_fr is not None
    sum(o.sum() for o in outs_fr).backward()
    assert q.lora_A["default"].weight.grad is not None and q.lora_B["default"].weight.grad is not None
    owner.zero_grad()

    mg_owner = nn.Module()
    mg_owner.f_proj = nn.Linear(8, 24, bias=False)
    mg_owner.m_proj = nn.Linear(8, 24, bias=False)
    mg_owner.f_proj.weight.requires_grad_(False)
    mg_owner.m_proj.weight.requires_grad_(False)
    x_mg = torch.randn(2, 5, 8, requires_grad=True)
    f_out, m_out = try_fused_packed_frozen_linear(mg_owner, "_mg_cache", x_mg, (mg_owner.f_proj, mg_owner.m_proj))
    cf, cm = torch.randn_like(f_out), torch.randn_like(m_out)
    ((f_out * cf).sum() + (m_out * cm).sum()).backward()
    dx_mg_ref = cf @ mg_owner.f_proj.weight + cm @ mg_owner.m_proj.weight
    torch.testing.assert_close(x_mg.grad, dx_mg_ref, rtol=1e-5, atol=1e-5)

    # 4. deepcopy resets cache cleanly (no aliased storage); load_state_dict(assign=True) invalidates and repacks.
    copied = copy.deepcopy(owner)
    assert copied._cache is None
    assert copied.gate.weight.untyped_storage().data_ptr() != owner.gate.weight.untyped_storage().data_ptr()
    new_sd = {n: t.clone() * 0.5 for n, t in owner.state_dict().items()}
    owner.load_state_dict(new_sd, assign=True)
    outs_repacked = try_fused_packed_frozen_linear(owner, "_cache", x_6.detach(), pack_all, pack_modules=pack_all)
    assert outs_repacked is not None and owner._cache is not cache
    for o_g, o_e in zip(outs_repacked, _eager_all(x_6.detach(), pack_all), strict=True):
        torch.testing.assert_close(o_g, o_e, rtol=1e-5, atol=1e-5)

    # 5. Safety fallbacks: trainable base, forward hook, bias, DTensor-like input.
    gate.weight.requires_grad_(True)
    assert try_fused_packed_frozen_linear(owner, "_cache", x_6.detach(), prefix_4) is None
    gate.weight.requires_grad_(False)
    hook = gate.register_forward_hook(lambda *_a: None)
    try:
        assert try_fused_packed_frozen_linear(owner, "_cache", x_6.detach(), prefix_4) is None
    finally:
        hook.remove()

    class _FakeDTensor(torch.Tensor):
        def to_local(self):
            return self

    assert try_fused_packed_frozen_linear(owner, "_cache", x_6.detach().as_subclass(_FakeDTensor), prefix_4) is None


@pytest.mark.parametrize("is_sliding,share_kv", [(True, True), (True, False), (False, False)])
def test_packed_attention_and_message_gate_end_to_end_parity(is_sliding, share_kv):
    """End-to-end packed frozen-base attention (6-way sliding, 4-way split sliding reusing the same buffer, and
    full attention with packed dynamic-conv ``weight_proj``) matches unmodified upstream outputs and gradients."""
    torch.manual_seed(2029 + int(is_sliding) * 5 + int(share_kv))
    cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=8,
        swa_head_dim=8,
        d_rel=16,
        rel_extent=8,
        sliding_window_size=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        conv_kernel_size=2,
        layer_types=[
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid_sliding",
            "full_attention",
            "hybrid_sliding",
            "hybrid_sliding",
        ],
    )
    cfg._attn_implementation = "eager"
    attn_cls = (
        inkling2_loop_modeling.Inkling2LoopSlidingAttention
        if is_sliding
        else inkling2_loop_modeling.Inkling2LoopFullAttention
    )
    attn = attn_cls(cfg, layer_idx=0 if is_sliding else 3)
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(0.0, 0.2)
    # Freeze all base weights and wrap q/k/v/r/o linears with real PEFT LoraLinear (exact LoRA training setup).
    for p in attn.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0)
    for parent in (attn.q_proj, attn.k_proj, attn.v_proj, attn.relative_position_bias, attn.o_proj):
        lora_mod = PeftLoraLinear(parent.linear, "default", config=lora_cfg, r=4, lora_alpha=8, lora_dropout=0.0)
        with torch.no_grad():
            lora_mod.lora_A["default"].weight.normal_(0.0, 0.2)
            lora_mod.lora_B["default"].weight.normal_(0.0, 0.2)
        parent.linear = lora_mod

    bsz, seq = 2, 6
    q_base = torch.randn(bsz, seq, cfg.hidden_size)
    k_base = q_base if share_kv else torch.randn(bsz, seq, cfg.hidden_size)
    v_base = q_base if share_kv else torch.randn(bsz, seq, cfg.hidden_size)
    pos_ids = torch.arange(seq).unsqueeze(0).expand(bsz, -1)
    rel_dist = pos_ids[0, :, None] - pos_ids[0, None, :]
    cot = torch.randn(bsz, seq, cfg.hidden_size)

    upstream_fwd = getattr(attn_cls.forward, "__wrapped__", attn_cls.forward)
    patched_fwd = inkling2_family._batched_attention_lora_forward(upstream_fwd, is_sliding=is_sliding)

    # Reference: unmodified upstream forward.
    q_ref = q_base.clone().requires_grad_(True)
    k_ref = q_ref if share_kv else k_base.clone().requires_grad_(True)
    v_ref = q_ref if share_kv else v_base.clone().requires_grad_(True)
    if is_sliding:
        out_ref, _ = upstream_fwd(
            attn,
            hidden_states=q_ref,
            attention_mask=None,
            relative_distance=rel_dist,
            key_hidden_states=None if share_kv else k_ref,
            value_hidden_states=None if share_kv else v_ref,
            position_ids=pos_ids,
        )
    else:
        out_ref, _ = upstream_fwd(
            attn,
            hidden_states=q_ref,
            key_hidden_states=k_ref,
            value_hidden_states=v_ref,
            attention_mask=None,
            relative_distance=rel_dist,
            position_ids=pos_ids,
        )
    out_ref.backward(cot)
    dq_ref = q_ref.grad.clone()
    dk_ref = None if share_kv else k_ref.grad.clone()
    dv_ref = None if share_kv else v_ref.grad.clone()
    ref_param_grads = {n: p.grad.clone() for n, p in attn.named_parameters() if p.grad is not None}
    attn.zero_grad()

    # Patched: 0-VRAM packed frozen-base attention.
    q_got = q_base.clone().requires_grad_(True)
    k_got = q_got if share_kv else k_base.clone().requires_grad_(True)
    v_got = q_got if share_kv else v_base.clone().requires_grad_(True)
    if is_sliding:
        out_got, _ = patched_fwd(
            attn,
            hidden_states=q_got,
            attention_mask=None,
            relative_distance=rel_dist,
            key_hidden_states=None if share_kv else k_got,
            value_hidden_states=None if share_kv else v_got,
            position_ids=pos_ids,
        )
    else:
        out_got, _ = patched_fwd(
            attn,
            hidden_states=q_got,
            key_hidden_states=k_got,
            value_hidden_states=v_got,
            attention_mask=None,
            relative_distance=rel_dist,
            position_ids=pos_ids,
        )
    out_got.backward(cot)

    # Verify packing actually engaged with exact group arities.
    q_cache = getattr(attn, "_packed_attn_q_cache", None)
    assert isinstance(q_cache, _PackedBaseCache)
    assert len(q_cache.base_ids) == (6 if is_sliding else 4)
    if not is_sliding:
        assert isinstance(getattr(attn.k_proj, "_packed_kv_cache", None), _PackedBaseCache)
        assert isinstance(getattr(attn.v_proj, "_packed_kv_cache", None), _PackedBaseCache)
        assert len(attn.k_proj._packed_kv_cache.base_ids) == 2
        assert len(attn.v_proj._packed_kv_cache.base_ids) == 2

    torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(q_got.grad, dq_ref, rtol=1e-4, atol=1e-4)
    if not share_kv:
        torch.testing.assert_close(k_got.grad, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(v_got.grad, dv_ref, rtol=1e-4, atol=1e-4)
    got_param_grads = {n: p.grad.clone() for n, p in attn.named_parameters() if p.grad is not None}
    assert set(got_param_grads) == set(ref_param_grads)
    for n, ref_g in ref_param_grads.items():
        torch.testing.assert_close(got_param_grads[n], ref_g, rtol=1e-4, atol=1e-4)

    # On sliding layers, calling the opposite mode (split after shared, or shared after split) reuses the SAME buffer.
    if is_sliding:
        attn.zero_grad()
        other_k = None if not share_kv else torch.randn(bsz, seq, cfg.hidden_size)
        other_v = None if not share_kv else torch.randn(bsz, seq, cfg.hidden_size)
        patched_fwd(
            attn,
            hidden_states=q_base.clone(),
            attention_mask=None,
            relative_distance=rel_dist,
            key_hidden_states=other_k,
            value_hidden_states=other_v,
            position_ids=pos_ids,
        )
        assert attn._packed_attn_q_cache is q_cache


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
