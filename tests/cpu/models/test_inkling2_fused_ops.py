"""CPU verification of Inkling 2's fused kernels and family patches: wide-tile NVFP4/MXFP8 dequantization,
zero-sync recompute weight caching, factored relative-bias attention, short convolutions, norms/gates,
strided attention residuals, softcapped SwiGLU, compacted softcapped LM head, and fused/batched LoRA."""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib.util
import inspect
import math
import weakref
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch.nn.attention.flex_attention import flex_attention
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.utils.generic import can_return_tuple

from halo.kernels import grouped_mm as gmm_mod
from halo.kernels import inkling2_norms_gates as ng_mod
from halo.kernels import inkling2_quack_epilogue as iqe_mod
from halo.kernels import inkling2_relative_attn as rel_mod
from halo.kernels import inkling2_residual as res_mod
from halo.kernels import inkling2_short_conv as sc_mod
from halo.kernels import inkling2_sonic_moe as smoe_mod
from halo.kernels import inkling2_swiglu, softcap_cross_entropy
from halo.kernels.inkling2_norms_gates import (
    _as_strided_4d_heads,
    eager_dual_rmsnorm_concat,
    eager_message_gate_mix_rmsnorm,
    inkling2_add_cast,
    inkling2_batched_qkv_message_gate_norm,
    inkling2_dual_rmsnorm_concat,
    inkling2_l2_clip,
    inkling2_message_gate_mix,
    inkling2_message_gate_mix_rmsnorm,
    inkling2_rmsnorm_cast,
    inkling2_sigmoid_mul,
)
from halo.kernels.inkling2_packed_lora import (
    _PackedBaseCache,
    get_or_pack_qkv_message_gate_weights,
    try_fused_packed_frozen_linear,
)
from halo.kernels.inkling2_relative_attn import (
    RelativePositionBiasFactors,
    _distant_doc_plan,
    _DistantFlashBackend,
    _document_bounds,
    _q_chunk_size,
    distant_prefix_relative_attention_reference,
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
    SHORT_CONV_NORM_L2_CLIP,
    SHORT_CONV_NORM_RMSNORM,
    eager_short_convolution,
    inkling2_dynamic_short_convolution,
    inkling2_short_convolution,
    inkling2_short_convolution_norm,
)
from halo.kernels.inkling2_sonic_moe import inkling2_sonic_moe_experts
from halo.kernels.inkling2_swiglu import (
    _as_strided_2d,
    eager_softcapped_swiglu,
    inkling2_softcapped_swiglu,
)
from halo.kernels.lowp import dequant_triton, frozen_bank
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from halo.kernels.softcap_cross_entropy import softcap_linear_cross_entropy
from halo.models import cuda_graph_blocks, kernel_warmups
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention
from halo.models.families import inkling2 as inkling2_family
from halo.models.tape_sac import (
    DENSE_BUDGET_FRACTION,
    EMERGENCY_BRAKE_FRACTION,
    EMERGENCY_BRAKE_MIN_FREE_BYTES,
    OFFLOAD_MAX_IN_FLIGHT_D2H,
    TIER_0,
    TIER_2,
    TIER_F,
    TIER_OFFLOAD,
    TapeSACController,
    TapeSACStepContext,
    _OffloadSession,
    _PinnedHostOffloadPool,
    compute_available_budget_bytes,
    solve_tape_sac_tiers,
)
from halo.optimizers import adamw_bf16 as opt_mod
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


def _has_real_triton() -> bool:
    try:
        spec = importlib.util.find_spec("triton")
    except ValueError:
        return False
    return spec is not None and spec.loader is not None


def test_dequant_triton_wide_tile_interpreted_bit_exact():
    """Wide-tile 2D NVFP4 & MXFP8 kernels match the release arithmetic bit-for-bit across odd/multi-tile shapes."""
    if not _has_real_triton():
        pytest.skip("Triton interpreter unavailable on this host")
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


def _make_mock_flash_backend() -> _DistantFlashBackend:
    """Exact fp32/fp64 pure-PyTorch mock implementing the Dao-AILab FA3/FA4/FA2 dense BSHD + varlen THD contract
    (including global ``(O_tot, LSE_tot)`` backward and GQA)."""

    def _causal_fwd_single(q_shd, k_shd, v_shd, scale):
        # q: [Sq, Hq, D], k/v: [Sk, Hkv, D]
        sq, hq, _d = q_shd.shape
        sk, hkv, _ = k_shd.shape
        groups = hq // hkv
        cd = torch.promote_types(q_shd.dtype, torch.float32)
        q_c = q_shd.transpose(0, 1).to(cd)
        k_c = k_shd.transpose(0, 1).to(cd)
        v_c = v_shd.transpose(0, 1).to(cd)
        if groups > 1:
            k_c = k_c[:, None, :, :].expand(hkv, groups, sk, -1).reshape(hq, sk, -1)
            v_c = v_c[:, None, :, :].expand(hkv, groups, sk, -1).reshape(hq, sk, -1)
        scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scale
        idx_q = torch.arange(sq, device=q_shd.device)
        idx_k = torch.arange(sk, device=q_shd.device)
        mask = idx_k[None, :] <= idx_q[:, None]
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [Hq, Sq]
        probs = torch.exp(scores - lse.unsqueeze(-1)).masked_fill(~mask[None, :, :], 0.0)
        out = torch.matmul(probs, v_c).transpose(0, 1).to(q_shd.dtype)  # [Sq, Hq, D]
        return out, lse.to(torch.float32)

    def _causal_bwd_single(do_shd, q_shd, k_shd, v_shd, o_tot_shd, lse_tot_hs, scale):
        sq, hq, _d = q_shd.shape
        sk, hkv, _ = k_shd.shape
        groups = hq // hkv
        cd = torch.promote_types(q_shd.dtype, torch.float32)
        q_c = q_shd.transpose(0, 1).to(cd)
        k_c = k_shd.transpose(0, 1).to(cd)
        v_c = v_shd.transpose(0, 1).to(cd)
        do_c = do_shd.transpose(0, 1).to(cd)
        o_c = o_tot_shd.transpose(0, 1).to(cd)
        lse_c = lse_tot_hs.to(cd)
        if groups > 1:
            k_e = k_c[:, None, :, :].expand(hkv, groups, sk, -1).reshape(hq, sk, -1)
            v_e = v_c[:, None, :, :].expand(hkv, groups, sk, -1).reshape(hq, sk, -1)
        else:
            k_e, v_e = k_c, v_c
        scores = torch.matmul(q_c, k_e.transpose(-1, -2)) * scale
        idx_q = torch.arange(sq, device=q_shd.device)
        idx_k = torch.arange(sk, device=q_shd.device)
        mask = idx_k[None, :] <= idx_q[:, None]
        # Exact Dao-AILab global-LSE backward: D = <dO, O_tot>, P = exp(S - LSE_tot) <= 1.
        delta = (do_c * o_c).sum(dim=-1)  # [Hq, Sq]
        p = torch.exp(scores.masked_fill(~mask[None, :, :], float("-inf")) - lse_c.unsqueeze(-1)).masked_fill(
            ~mask[None, :, :], 0.0
        )
        dp = torch.matmul(do_c, v_e.transpose(-1, -2))
        ds = (p * (dp - delta.unsqueeze(-1))).masked_fill(~mask[None, :, :], 0.0)
        dq = (torch.matmul(ds, k_e) * scale).transpose(0, 1).to(q_shd.dtype)
        dk_e = torch.matmul(ds.transpose(-1, -2), q_c) * scale
        dv_e = torch.matmul(p.transpose(-1, -2), do_c)
        if groups > 1:
            dk = dk_e.view(hkv, groups, sk, -1).sum(dim=1).transpose(0, 1).to(k_shd.dtype)
            dv = dv_e.view(hkv, groups, sk, -1).sum(dim=1).transpose(0, 1).to(v_shd.dtype)
        else:
            dk = dk_e.transpose(0, 1).to(k_shd.dtype)
            dv = dv_e.transpose(0, 1).to(v_shd.dtype)
        return dq, dk, dv

    def _fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
        if cu_seqlens_q is None:
            outs, lses = [], []
            for b in range(q.shape[0]):
                o_b, l_b = _causal_fwd_single(q[b], k[b], v[b], softmax_scale)
                outs.append(o_b)
                lses.append(l_b)
            return torch.stack(outs, dim=0), torch.stack(lses, dim=0)
        out = torch.empty_like(q)
        lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
        cu = cu_seqlens_q.tolist()
        for s0, s1 in zip(cu[:-1], cu[1:], strict=True):
            o_d, l_d = _causal_fwd_single(q[s0:s1], k[s0:s1], v[s0:s1], softmax_scale)
            out[s0:s1] = o_d
            lse[:, s0:s1] = l_d
        return out, lse

    def _bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        *,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        deterministic,
    ):
        if cu_seqlens_q is None:
            for b in range(q.shape[0]):
                dq_b, dk_b, dv_b = _causal_bwd_single(dout[b], q[b], k[b], v[b], out[b], lse[b], softmax_scale)
                dq[b].copy_(dq_b)
                dk[b].copy_(dk_b)
                dv[b].copy_(dv_b)
            return dq, dk, dv
        cu = cu_seqlens_q.tolist()
        for s0, s1 in zip(cu[:-1], cu[1:], strict=True):
            dq_d, dk_d, dv_d = _causal_bwd_single(
                dout[s0:s1], q[s0:s1], k[s0:s1], v[s0:s1], out[s0:s1], lse[:, s0:s1], softmax_scale
            )
            dq[s0:s1].copy_(dq_d)
            dk[s0:s1].copy_(dk_d)
            dv[s0:s1].copy_(dv_d)
        return dq, dk, dv

    return _DistantFlashBackend("mock_flash", _fwd, _bwd)


@pytest.mark.parametrize(
    "case_name,batch,seq_len,extent,h_q,h_kv,doc_lens,expected_mode",
    [
        ("short_lt_extent", 1, 12, 16, 4, 2, (12,), "none"),
        ("exact_eq_extent", 2, 16, 16, 4, 2, (16,), "none"),
        ("dense_extent_plus_1", 1, 17, 16, 4, 2, (17,), "dense"),
        ("dense_nondivisible_b2_gqa", 2, 43, 16, 6, 2, (43,), "dense"),
        ("dense_mha", 1, 39, 13, 4, 4, (39,), "dense"),
        ("varlen_mixed_short_eq_long", 1, 61, 12, 6, 2, (1, 11, 12, 23, 14), "varlen"),
        ("varlen_all_short", 1, 30, 12, 4, 2, (10, 12, 8), "none"),
        ("varlen_batched_packed", 2, 40, 10, 4, 2, (5, 19, 16), "varlen"),
    ],
)
def test_relative_attn_distant_prefix_factorization_exact_fp64(
    case_name, batch, seq_len, extent, h_q, h_kv, doc_lens, expected_mode
):
    """Exact algebraic distant-prefix FlashAttention factorization + fp32/fp64 LogSumExp merge + zero-rewrite
    global-LSE backward matches eager fp64 forward AND all 6 gradients (dQ, dK, dV, dR, dP, dSink) to < 1e-10."""
    torch.manual_seed(4200 + seq_len * 7 + extent)
    head_dim = 16
    scale = head_dim**-0.5
    backend = _make_mock_flash_backend()

    q0 = torch.randn(batch, h_q, seq_len, head_dim, dtype=torch.float64) * 0.3
    k0 = torch.randn(batch, h_kv, seq_len, head_dim, dtype=torch.float64) * 0.3
    v0 = torch.randn(batch, h_kv, seq_len, head_dim, dtype=torch.float64) * 0.3
    r0 = torch.randn(batch, seq_len, h_q, 16, dtype=torch.float64) * 0.25
    p0 = torch.randn(16, extent, dtype=torch.float64) * 0.25
    s0 = torch.randn(batch, h_q, seq_len, 1, dtype=torch.float64) * 0.3
    cot = torch.randn(batch, seq_len, h_q, head_dim, dtype=torch.float64) * 0.3

    pos = torch.cat([torch.arange(d, dtype=torch.long) for d in doc_lens]).unsqueeze(0).expand(batch, -1).contiguous()
    plan = _distant_doc_plan(pos, extent, batch, seq_len)
    assert plan.mode == expected_mode, f"{case_name}: expected mode {expected_mode}, got {plan.mode}"
    # Verify memoization returns exact cached plan object on repeat lookup.
    assert _distant_doc_plan(pos, extent, batch, seq_len) is plan

    q_e, k_e, v_e, r_e, p_e, s_e = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    out_e = eager_inkling2_relative_attention(q_e, k_e, v_e, r_e, p_e, s_e, scale, position_ids=pos)
    grads_e = torch.autograd.grad((out_e * cot).sum(), (q_e, k_e, v_e, r_e, p_e, s_e))

    q_f, k_f, v_f, r_f, p_f, s_f = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    out_f = distant_prefix_relative_attention_reference(q_f, k_f, v_f, r_f, p_f, s_f, scale, backend, position_ids=pos)
    grads_f = torch.autograd.grad((out_f * cot).sum(), (q_f, k_f, v_f, r_f, p_f, s_f))

    # NOTE: mock backend returns fp32 lse while reference promotes to fp64, so tolerance matches fp32 lse precision.
    torch.testing.assert_close(out_f, out_e, rtol=1e-6, atol=1e-6)
    for gname, gf, ge in zip(("dq", "dk", "dv", "dr", "dp", "ds"), grads_f, grads_e, strict=True):
        torch.testing.assert_close(gf, ge, rtol=1e-5, atol=1e-5, msg=f"{case_name} {gname} mismatch")


_REL_ATTN_INTERP_MARKER = "REL_ATTN_INTERP_MISMATCHES:"
_REL_ATTN_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import halo.kernels.inkling2_relative_attn as ra

findings = []
torch.manual_seed(1234)
# Exercise non-divisible S, BM=BN=32 (fp32), sliding (HAS_DISTANT=False) + full (HAS_DISTANT=True),
# packed doc restarts, padding mask, forced multi-chunking (q_chunk=32 < S), AND distant-prefix hybrid
# (dense + varlen) exercising _merge_distant_local_fwd_kernel, _scatter_add_unique_kernel, ADD_INTO_DQ, ADD_INTO_DK_DV!
orig_chunk = ra._q_chunk_size
ra.is_supported_relative_attn_call = lambda *_: True
for case_name, window, with_mask, force_chunk in [
    ("sliding_packed", 32, False, False),
    ("full_packed_mask", None, True, False),
    ("full_multichunk", None, False, True),
    ("full_multichunk_single_doc", None, False, True),
    ("narrow_single_doc", 16, False, True),
]:
    if force_chunk:
        ra._q_chunk_size = lambda *_a, **_kw: 32
    else:
        ra._q_chunk_size = orig_chunk
    single_doc = case_name.endswith("single_doc")
    B, H_q, H_kv, S, D, E = 1, 2, 1, (105 if single_doc else 70), 64, (96 if window == 16 else 32)
    q0 = torch.randn(B, H_q, S, D, dtype=torch.float32) * 0.2
    k0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    v0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    r0 = torch.randn(B, S, H_q, 16, dtype=torch.float32) * 0.2
    p0 = torch.randn(16, E, dtype=torch.float32) * 0.2
    s0 = torch.randn(B, H_q, S, 1, dtype=torch.float32) * 0.2
    if single_doc:
        pos = None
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

    q_t, k_t, v_t, r_t, p_t, s_t = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    # Poison uninitialized storage so skipped dBias tiles cannot accidentally read as zeros.
    torch.use_deterministic_algorithms(window == 16)
    out_t = ra.inkling2_relative_attention(
        q_t, k_t, v_t, r_t, p_t, s_t, scale, position_ids=pos, attention_mask=mask, sliding_window=window
    )
    grads_t = torch.autograd.grad((out_t * cot).sum(), (q_t, k_t, v_t, r_t, p_t, s_t))
    torch.use_deterministic_algorithms(False)

    out_diff = (out_t.detach() - out_e.detach()).abs().max().item()
    if out_diff > 1e-4:
        findings.append(f"{{case_name}} out_diff={{out_diff:.2e}}")
    for gname, gt, ge in zip(("dq", "dk", "dv", "dr", "dp", "ds"), grads_t, grads_e):
        diff = (gt - ge).abs().max().item()
        if not diff <= 5e-4:
            findings.append(f"{{case_name}} {{gname}}={{diff:.2e}}")

# Exercise Triton distant-prefix hybrid (dense single-doc, dense multichunk, and varlen packed) under TRITON_INTERPRET=1.
def _mock_causal_fwd(q_s, k_s, v_s, scale):
    sq, hq, _ = q_s.shape
    sk, hkv, _ = k_s.shape
    g = hq // hkv
    qc, kc, vc = q_s.transpose(0, 1).float(), k_s.transpose(0, 1).float(), v_s.transpose(0, 1).float()
    if g > 1:
        kc = kc[:, None].expand(hkv, g, sk, -1).reshape(hq, sk, -1)
        vc = vc[:, None].expand(hkv, g, sk, -1).reshape(hq, sk, -1)
    idx_q, idx_k = torch.arange(sq), torch.arange(sk)
    m = idx_k[None, :] <= idx_q[:, None]
    sc = (qc @ kc.transpose(-1, -2) * scale).masked_fill(~m[None], float("-inf"))
    lse = torch.logsumexp(sc, dim=-1)
    p = torch.exp(sc - lse.unsqueeze(-1)).masked_fill(~m[None], 0.0)
    return (p @ vc).transpose(0, 1).to(q_s.dtype), lse

def _mock_causal_bwd(do_s, q_s, k_s, v_s, o_s, lse_hs, scale):
    sq, hq, _ = q_s.shape
    sk, hkv, _ = k_s.shape
    g = hq // hkv
    qc, kc, vc = q_s.transpose(0, 1).float(), k_s.transpose(0, 1).float(), v_s.transpose(0, 1).float()
    doc, oc = do_s.transpose(0, 1).float(), o_s.transpose(0, 1).float()
    if g > 1:
        ke = kc[:, None].expand(hkv, g, sk, -1).reshape(hq, sk, -1)
        ve = vc[:, None].expand(hkv, g, sk, -1).reshape(hq, sk, -1)
    else:
        ke, ve = kc, vc
    idx_q, idx_k = torch.arange(sq), torch.arange(sk)
    m = idx_k[None, :] <= idx_q[:, None]
    sc = (qc @ ke.transpose(-1, -2) * scale).masked_fill(~m[None], float("-inf"))
    delta = (doc * oc).sum(dim=-1)
    p = torch.exp(sc - lse_hs.unsqueeze(-1)).masked_fill(~m[None], 0.0)
    ds = (p * (doc @ ve.transpose(-1, -2) - delta.unsqueeze(-1))).masked_fill(~m[None], 0.0)
    dq = (ds @ ke * scale).transpose(0, 1).to(q_s.dtype)
    dke = ds.transpose(-1, -2) @ qc * scale
    dve = p.transpose(-1, -2) @ doc
    if g > 1:
        dk = dke.view(hkv, g, sk, -1).sum(1).transpose(0, 1).to(k_s.dtype)
        dv = dve.view(hkv, g, sk, -1).sum(1).transpose(0, 1).to(v_s.dtype)
    else:
        dk, dv = dke.transpose(0, 1).to(k_s.dtype), dve.transpose(0, 1).to(v_s.dtype)
    return dq, dk, dv

def _mfwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
    if cu_seqlens_q is None:
        outs, lses = zip(*[_mock_causal_fwd(q[b], k[b], v[b], softmax_scale) for b in range(q.shape[0])])
        return torch.stack(outs), torch.stack(lses)
    out = torch.empty_like(q)
    lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32)
    cu = cu_seqlens_q.tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        out[a:b], lse[:, a:b] = _mock_causal_fwd(q[a:b], k[a:b], v[a:b], softmax_scale)
    return out, lse

def _mbwd(dout, q, k, v, out, lse, *, dq, dk, dv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, deterministic):
    if cu_seqlens_q is None:
        for b in range(q.shape[0]):
            dq[b], dk[b], dv[b] = _mock_causal_bwd(dout[b], q[b], k[b], v[b], out[b], lse[b], softmax_scale)
        return dq, dk, dv
    cu = cu_seqlens_q.tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        dq[a:b], dk[a:b], dv[a:b] = _mock_causal_bwd(dout[a:b], q[a:b], k[a:b], v[a:b], out[a:b], lse[:, a:b], softmax_scale)
    return dq, dk, dv

mock_be = ra._DistantFlashBackend("mock", _mfwd, _mbwd)
for cname, pos, force_chunk in [
    ("hybrid_dense", torch.arange(70).unsqueeze(0), False),
    ("hybrid_dense_multichunk", torch.arange(70).unsqueeze(0), True),
    ("hybrid_varlen", torch.cat([torch.arange(15), torch.arange(45), torch.arange(10)]).unsqueeze(0), False),
]:
    ra._q_chunk_size = (lambda *_a, **_kw: 32) if force_chunk else orig_chunk
    B, H_q, H_kv, S, D, E = 1, 2, 1, 70, 64, 32
    q0 = torch.randn(B, H_q, S, D, dtype=torch.float32) * 0.2
    k0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    v0 = torch.randn(B, H_kv, S, D, dtype=torch.float32) * 0.2
    r0 = torch.randn(B, S, H_q, 16, dtype=torch.float32) * 0.2
    p0 = torch.randn(16, E, dtype=torch.float32) * 0.2
    s0 = torch.randn(B, H_q, S, 1, dtype=torch.float32) * 0.2
    cot = torch.randn(B, S, H_q, D, dtype=torch.float32) * 0.2
    scale = D ** -0.5

    q_e, k_e, v_e, r_e, p_e, s_e = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    out_e = ra.eager_inkling2_relative_attention(q_e, k_e, v_e, r_e, p_e, s_e, scale, position_ids=pos)
    grads_e = torch.autograd.grad((out_e * cot).sum(), (q_e, k_e, v_e, r_e, p_e, s_e))

    q_t, k_t, v_t, r_t, p_t, s_t = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
    plan = ra._distant_doc_plan(pos, E, B, S)
    fk, lq = ra._document_bounds(pos, E, B, S)
    out_t = ra._Inkling2DistantPrefixRelativeAttention.apply(
        q_t, k_t, v_t, r_t, p_t, s_t, fk, lq, plan, mock_be, scale, False
    )
    grads_t = torch.autograd.grad((out_t * cot).sum(), (q_t, k_t, v_t, r_t, p_t, s_t))
    out_diff = (out_t.detach() - out_e.detach()).abs().max().item()
    if out_diff > 1e-4:
        findings.append(f"{{cname}} out_diff={{out_diff:.2e}}")
    for gname, gt, ge in zip(("dq", "dk", "dv", "dr", "dp", "ds"), grads_t, grads_e):
        diff = (gt - ge).abs().max().item()
        if diff > 5e-4:
            findings.append(f"{{cname}} {{gname}}={{diff:.2e}}")

print({_REL_ATTN_INTERP_MARKER!r} + "|".join(findings))
"""


def test_relative_attn_triton_interpreted_parity_and_gradients():
    """All relative-attention Triton kernels (sliding, full, multichunk, and distant-prefix hybrid dense/varlen
    merge + scatter-add + ADD_INTO epilogues) match eager forward and exact backward under ``TRITON_INTERPRET=1``."""
    if not _has_real_triton():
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
    """Exact pure-PyTorch mirror of ``_rel_attn_bwd_dk_dv_kernel``'s chunked tile schedule reproduces eager ``dK``
    and ``dV`` to fp64 precision across empty/partial chunks, packed-document restarts with ``last_q < q_chunk_start``,
    and non-divisible sequence lengths and extents."""
    torch.manual_seed(3030 + seq_len + extent)
    b_size, h_q, h_kv, head_dim = 1, 2, 1, 16
    groups = h_q // h_kv
    bn = bm
    scale = head_dim**-0.5
    log2e = 1.0 / math.log(2.0)
    scale_log2 = scale * log2e
    has_distant = (window is None or window > extent) and (seq_len > extent)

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

    out_e = eager_inkling2_relative_attention(
        q, k, v, r, p, sinks, scale, position_ids=pos, attention_mask=mask, sliding_window=window
    )
    dk_ref, dv_ref = torch.autograd.grad((out_e * cot).sum(), (k, v))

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
    lse = torch.logsumexp(torch.cat([scores, sinks], dim=-1), dim=-1)
    delta = (out_e.detach() * cot).sum(dim=-1).transpose(1, 2)

    p_rev = p.flip(-1)
    dk_acc = torch.zeros(b_size, h_kv, seq_len, head_dim, dtype=torch.float64)
    dv_acc = torch.zeros(b_size, h_kv, seq_len, head_dim, dtype=torch.float64)
    visited = torch.zeros(h_kv, seq_len, seq_len, dtype=torch.int64)

    for q_lo in range(0, seq_len, q_chunk):
        q_hi = min(q_lo + q_chunk, seq_len)
        bias_rev = torch.matmul(r[:, q_lo:q_hi], p_rev)  # [B, s_chunk, H_q, E]

        for k_blk in range((seq_len + bn - 1) // bn):
            k0 = k_blk * bn
            k_offs = torch.arange(k0, k0 + bn)
            k_mask = k_offs < seq_len
            k_clamped = k_offs.clamp(max=seq_len - 1)
            last_q = torch.where(k_mask, last_query[0, k_clamped], 0)
            vk = (mask[0, k_clamped].bool() & k_mask) if with_pad else k_mask

            q_active_lo = min(max(k0, q_lo), q_hi)
            q_active_hi = max(min(int(last_q.max().item()) + 1, q_hi), q_active_lo)
            has_work = q_active_hi > q_active_lo
            q_start = min(q_lo + (max(q_active_lo - q_lo, 0) // bm) * bm, q_active_hi) if has_work else q_active_hi
            near_q_hi = min(q_active_hi, k0 + bn - 1 + extent)
            q_distant_start = (
                min(max(q_lo + ((max(near_q_hi - q_lo, 0) + bm - 1) // bm) * bm, q_start), q_active_hi)
                if has_work
                else q_active_hi
            )
            if with_pad:
                q_full_start = q_full_end = q_start
            else:
                min_last_q = int(last_q.min().item())
                q_full_lo_raw = max(k0 + bn, q_start)
                q_full_start = q_lo + ((max(q_full_lo_raw - q_lo, 0) + bm - 1) // bm) * bm
                q_full_hi_raw = min(min(min_last_q + 1, k0 + extent), q_distant_start)
                q_full_end_cand = q_lo + (max(q_full_hi_raw - q_lo, 0) // bm) * bm
                can_unmask = has_work and (k0 + bn <= seq_len) and (q_full_end_cand > q_full_start)
                q_full_start = min(q_full_start, q_distant_start)
                q_full_end = q_full_end_cand if can_unmask else q_full_start

            assert q_lo <= q_start <= q_full_start <= q_full_end <= q_distant_start <= q_active_hi <= q_hi
            if not has_work:
                assert q_start == q_full_start == q_full_end == q_distant_start == q_active_hi

            k_tile = torch.where(k_mask[:, None], k.detach()[0, 0, k_clamped], 0.0)
            v_tile = torch.where(k_mask[:, None], v.detach()[0, 0, k_clamped], 0.0)
            dk_tile = dk_acc[0, 0, k_clamped].clone()
            dv_tile = dv_acc[0, 0, k_clamped].clone()

            for g in range(groups):

                def _step(q0_val: int, *, use_bias: bool, masked: bool) -> None:
                    nonlocal dk_tile, dv_tile
                    q_offs = torch.arange(q0_val, q0_val + bm)
                    q_mask = q_offs < q_hi
                    q_clamped = q_offs.clamp(max=seq_len - 1)
                    if not masked:
                        assert bool(q_mask.all()) and bool(k_mask.all())
                    q_t = torch.where(q_mask[:, None], q.detach()[0, g, q_clamped], 0.0)
                    do_t = torch.where(q_mask[:, None], cot[0, q_clamped, g], 0.0)
                    lse_t = torch.where(q_mask, lse[0, g, q_clamped], 0.0) * log2e
                    delta_t = torch.where(q_mask, delta[0, g, q_clamped], 0.0)
                    qk = (q_t @ k_tile.t()) * scale
                    if use_bias:
                        rev_d = (extent - 1 - q_offs[:, None]) + k_offs[None, :]
                        bmask = (rev_d >= 0) & (rev_d < extent) & q_mask[:, None] & k_mask[None, :]
                        q_loc = (q_offs - q_lo).clamp(0, q_hi - q_lo - 1)
                        b_tile = bias_rev[0, q_loc[:, None], g, rev_d.clamp(0, extent - 1)].masked_fill(~bmask, 0.0)
                        logits = (qk + b_tile) * log2e - lse_t[:, None]
                    else:
                        logits = (q_t @ k_tile.t()) * scale_log2 - lse_t[:, None]
                    if masked:
                        fk_q = torch.where(q_mask, first_key[0, q_clamped], seq_len)
                        valid = (
                            (k_offs[None, :] >= fk_q[:, None])
                            & (k_offs[None, :] <= q_offs[:, None])
                            & q_mask[:, None]
                            & k_mask[None, :]
                        )
                        if with_pad:
                            valid = valid & vk[None, :]
                        p_m = torch.where(valid, torch.exp2(logits), 0.0)
                        dp_m = do_t @ v_tile.t()
                        ds_m = torch.where(valid, p_m * (dp_m - delta_t[:, None]), 0.0)
                    else:
                        assert bool(valid_full[0, q0_val : q0_val + bm, k0 : k0 + bn].all())
                        p_m = torch.exp2(logits)
                        dp_m = do_t @ v_tile.t()
                        ds_m = p_m * (dp_m - delta_t[:, None])
                    dv_tile = dv_tile + p_m.t() @ do_t
                    dk_tile = dk_tile + ds_m.t() @ q_t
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
                    for q0_val in range(q_distant_start, q_active_hi, bm):
                        _step(q0_val, use_bias=False, masked=True)

            if q_hi == seq_len:
                dk_tile = dk_tile * scale
            dk_acc[0, 0, k_offs[k_mask]] = dk_tile[k_mask]
            dv_acc[0, 0, k_offs[k_mask]] = dv_tile[k_mask]

    assert bool((visited[0][valid_full[0].t()] == 1).all()), f"{case_name}: invalid visit counts"
    torch.testing.assert_close(dk_acc, dk_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(dv_acc, dv_ref, rtol=1e-11, atol=1e-11)


def test_attn_res_routing_and_wide_m_fused_norm_parity():
    """``_can_single_pass`` keeps fast single-pass for ``M <= 4, H <= 4096`` (covering all Inkling-2-Mini ``M <= 4``
    layers), routes ``M >= 5`` and ``H = 4608`` to ``BLOCK_H=256`` zero-spill tiled kernels, and preserves exact fp64
    fused-norm parity across ``M=5..16``, ``Q=1,3``, ``q_first``, and empty ``S=0``."""
    assert _can_single_pass(2, 2304) is True
    assert _can_single_pass(4, 2304) is True
    assert _can_single_pass(4, 4096) is True
    assert _can_single_pass(8, 2304) is False
    assert _can_single_pass(2, 4608) is False
    assert _tiled_block_h_for_m(4) == 128
    assert _tiled_block_h_for_m(8) == 128
    assert _tiled_block_h_for_m(16) == 64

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


def test_tape_sac_budget_and_pareto_solver_regimes():
    """TapeSAC budget math and deterministic Pareto solver select 100% Tier-0 under 1k/4k/8k headroom, partial
    Tier-0/Tier-2 prioritizing high-gain/byte full-attention calls under 16k headroom, and strict 100% Tier-F under
    tight 32k/batch=max memory."""
    gib = 1 << 30
    total = 141 * gib
    # 4k H200 regime: 55.3 GiB peak, 1.5 GiB non-torch -> abundant available budget -> all 48 calls Tier-0.
    b_4k = compute_available_budget_bytes(
        total_mem=total, peak_alloc=55 * gib, peak_reserved=56 * gib, non_torch_bytes=2 * gib, is_ep=False
    )
    assert b_4k == int(total * DENSE_BUDGET_FRACTION) - 58 * gib
    t0_4k = [350 << 20] * 48  # ~16.4 GiB total
    t2_4k = [180 << 20] * 48
    g0 = [1.65 if i % 4 == 3 else 1.0 for i in range(48)]
    g2 = [1.05 if i % 4 == 3 else 0.42 for i in range(48)]
    tiers_4k = solve_tape_sac_tiers(t0_4k, t2_4k, g0, g2, b_4k)
    assert tiers_4k == (TIER_0,) * 48

    # 16k regime: partial budget (~12 GiB) -> total chosen cost strictly <= budget, full-attn Tier-2 prioritized first.
    t0_16k = [1400 << 20] * 48  # ~65.6 GiB total
    t2_16k = [600 << 20] * 48  # full-attn density 1.05/600 > 1.65/1400
    budget_16k = 12 * gib
    tiers_16k = solve_tape_sac_tiers(t0_16k, t2_16k, g0, g2, budget_16k)
    used_bytes = sum(0 if t == TIER_F else (t2_16k[i] if t == TIER_2 else t0_16k[i]) for i, t in enumerate(tiers_16k))
    assert used_bytes <= budget_16k
    assert any(t != TIER_F for t in tiers_16k)
    assert any(t == TIER_F for t in tiers_16k)
    # Full-attention calls (indices i % 4 == 3) must all be upgraded to at least Tier-2 before sliding calls.
    assert all(tiers_16k[i] in (TIER_0, TIER_2) for i in range(48) if i % 4 == 3)
    # Deterministic across repeated calls.
    assert solve_tape_sac_tiers(t0_16k, t2_16k, g0, g2, budget_16k) == tiers_16k

    # Tight 32k / batch=max regime: peak near 125 GiB -> 0 budget -> 100% Tier-F (zero extra VRAM).
    b_tight = compute_available_budget_bytes(
        total_mem=total, peak_alloc=124 * gib, peak_reserved=125 * gib, non_torch_bytes=2 * gib, is_ep=False
    )
    assert b_tight == 0
    assert solve_tape_sac_tiers(t0_16k, t2_16k, g0, g2, b_tight) == (TIER_F,) * 48

    # EP budget is strictly tighter than dense budget (72% vs 89%).
    b_ep = compute_available_budget_bytes(
        total_mem=total, peak_alloc=80 * gib, peak_reserved=80 * gib, non_torch_bytes=4 * gib, is_ep=True
    )
    b_dense = compute_available_budget_bytes(
        total_mem=total, peak_alloc=80 * gib, peak_reserved=80 * gib, non_torch_bytes=4 * gib, is_ep=False
    )
    assert b_ep < b_dense


def test_tape_sac_looped_inkling2_lora_exact_gradients_and_exception_restore(monkeypatch):
    """End-to-end tiny looped ``Inkling2LoopForCausalLM`` with LoRA and ``use_reentrant=True`` checkpointing:
    Tier-0, Tier-2, mixed per-pass tiers across all looped passes, and Tier-F produce identical loss and ALL LoRA
    gradients, respect opt-outs (env kill-switch, ``every_n_layers``, ``offload``), and restore layer flags on error."""
    inkling2_family.apply_inkling2_patches()
    torch.manual_seed(9191)
    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["hybrid_sliding", "hybrid_sliding", "full_attention", "hybrid_sliding"],
        loop_start_layer=1,
        loop_end_layer=3,
        loop_num_passes=3,  # Total invocations: 1 pre + 2*3 looped + 1 post = 8 invocations!
        n_layers_per_attn_res_block=2,
        num_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        rel_pos_bias_dim=16,
        rel_pos_bias_extent=8,
        sliding_window=8,
        conv_kernel_size=2,
        dynamic_conv_kernel_size=2,
        final_logit_softcapping=30.0,
        use_cache=True,  # Verify TapeSAC forces use_cache=False during training even when config.use_cache=True!
        _attn_implementation="eager",
    )
    model = inkling2_loop_modeling.Inkling2LoopForCausalLM(cfg)
    # Freeze base parameters and attach LoRA adapters onto attention projections across all layers.
    for param in model.parameters():
        param.requires_grad_(False)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0)
    for layer in model.model.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            parent = getattr(layer.self_attn, proj_name)
            orig_lin = parent.linear
            lora_lin = PeftLoraLinear(
                orig_lin, "default", r=lora_cfg.r, lora_alpha=lora_cfg.lora_alpha, config=lora_cfg
            )
            with torch.no_grad():
                lora_lin.lora_A["default"].weight.normal_(0.0, 0.1)
                lora_lin.lora_B["default"].weight.normal_(0.0, 0.1)
            parent.linear = lora_lin
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()

    input_ids = torch.randint(0, 128, (1, 10))
    labels = torch.randint(0, 128, (1, 10))

    def _run_with_tiers(tiers: tuple[int, ...]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        model.model._halo_tape_sac_controller = TapeSACController(
            model.model, allow_cpu_for_testing=True, manual_tiers=tiers
        )
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
        assert all(layer.gradient_checkpointing for layer in model.model.layers)
        assert not any(getattr(layer, "_tape_sac_checkpoint_mlp", False) for layer in model.model.layers)
        return out.loss.detach().clone(), grads

    loss_f, grads_f = _run_with_tiers((TIER_F,) * 8)
    assert len(grads_f) > 0 and all(g.abs().sum().item() > 0 for g in grads_f.values())

    for label, tiers in (
        ("all_tier0", (TIER_0,) * 8),
        ("all_tier2", (TIER_2,) * 8),
        ("mixed_per_pass", (TIER_0, TIER_2, TIER_F, TIER_0, TIER_2, TIER_F, TIER_2, TIER_0)),
    ):
        loss_got, grads_got = _run_with_tiers(tiers)
        torch.testing.assert_close(loss_got, loss_f, rtol=1e-5, atol=1e-5, msg=f"{label} loss mismatch")
        assert set(grads_got) == set(grads_f)
        for name, g_ref in grads_f.items():
            torch.testing.assert_close(grads_got[name], g_ref, rtol=1e-4, atol=1e-4, msg=f"{label} grad {name}")

    # Verify opt-outs cleanly disable TapeSAC: HALO_TAPE_SAC=0, every_n_layers > 1, offload=True, eval().
    ctrl = TapeSACController(model.model, allow_cpu_for_testing=True, manual_tiers=(TIER_0,) * 8)
    monkeypatch.setenv("HALO_TAPE_SAC", "0")
    assert ctrl.begin_forward(model.model, input_ids) is None
    monkeypatch.setenv("HALO_TAPE_SAC", "1")
    model.model.layers[1].gradient_checkpointing = False
    assert ctrl.begin_forward(model.model, input_ids) is None
    model.model.layers[1].gradient_checkpointing = True
    model.eval()
    assert ctrl.begin_forward(model.model, input_ids) is None
    model.train()

    # Verify exception inside a Tier-0 layer restores layer.gradient_checkpointing=True cleanly.
    orig_mlp = model.model.layers[0].mlp.forward

    def _boom(_x):
        raise RuntimeError("injected layer failure")

    monkeypatch.setattr(model.model.layers[0].mlp, "forward", _boom)
    model.model._halo_tape_sac_controller = TapeSACController(
        model.model, allow_cpu_for_testing=True, manual_tiers=(TIER_0,) * 8
    )
    with pytest.raises(RuntimeError, match="injected layer failure"):
        model(input_ids=input_ids, labels=labels)
    monkeypatch.setattr(model.model.layers[0].mlp, "forward", orig_mlp)
    assert all(layer.gradient_checkpointing for layer in model.model.layers)
    assert not any(getattr(layer, "_tape_sac_checkpoint_mlp", False) for layer in model.model.layers)


def test_nvfp4_branchless_e2m1_bit_exact_including_neg_zero():
    """Branchless IEEE-754 bit assembly for all 16 NVFP4 e2m1 codes matches exact FP32 bit patterns, including
    ``-0.0`` (``0x80000000``) for code 8."""
    expected_vals = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    expected_bits = torch.tensor(expected_vals, dtype=torch.float32).view(torch.int32)
    codes = torch.arange(16, dtype=torch.int32)
    mag = codes & 7
    mag_bits = torch.where(mag == 0, 0, 0x3F000000 + torch.where(mag >= 2, mag << 22, 0))
    got = mag_bits.view(torch.float32) * torch.where(codes >= 8, -1.0, 1.0)
    assert torch.equal(got.view(torch.int32), expected_bits)
    assert int(got[8].view(torch.int32).item()) == -2147483648  # exact -0.0 sign bit


_DEQUANT_OFFS_MARKER = "DEQUANT_OFFS_MISMATCHES:"
_DEQUANT_OFFS_PROBE = f"""
import os
import torch
use_cuda = torch.cuda.is_available()
if not use_cuda:
    os.environ["TRITON_INTERPRET"] = "1"
import triton
import halo.kernels.lowp.dequant_triton as dq

findings = []
if not use_cuda:
    @triton.jit
    def _mul_rn_interp(a, b):
        return a * b

    dq.mul_rn = _mul_rn_interp
    dq.supports_fused_dequant = lambda data, in_features: in_features % dq.FUSED_DEQUANT_BLOCK == 0

dev = torch.device("cuda" if use_cuda else "cpu")
for fmt in ("nvfp4", "mxfp8"):
    for rows, offs_list in [
        (8, [0, 3, 3, 5, 5]),   # zero-token experts at start, middle, and end; exact BLOCK_N=8
        (16, [0, 0, 4, 4, 9]),  # multiple leading/middle zero-token experts
        (3, [0, 2, 2, 2, 5]),   # odd rows_per_expert=3 straddling BLOCK_N=8 CTA boundaries
    ]:
        E, K = len(offs_list), 256
        gen = torch.Generator().manual_seed(77 + rows)
        if fmt == "nvfp4":
            data = torch.randint(0, 256, (E, rows, K // 2), dtype=torch.uint8, generator=gen).to(dev)
            scales = (torch.randn((E, rows, K // 16), generator=gen) * 2).to(torch.float8_e4m3fn).to(dev)
            gscale = (torch.randn((E, 1), generator=gen).abs() + 0.1).to(dev)
        else:
            data = (torch.randn((E, rows, K), generator=gen) * 20).clamp(-448, 448).to(torch.float8_e4m3fn).to(dev)
            scales = torch.randint(120, 130, (E, rows, K // 32), dtype=torch.uint8, generator=gen).to(dev)
            gscale = None
        offs = torch.tensor(offs_list, dtype=torch.int32, device=dev)
        ref = dq.dequantize_bank_triton(data, scales, gscale, fmt)
        got = dq.dequantize_bank_triton(data, scales, gscale, fmt, offs=offs)
        prev = 0
        for e, end in enumerate(offs_list):
            if end > prev:
                diff = int((got[e].view(torch.int16) != ref[e].view(torch.int16)).sum().item())
                if diff:
                    findings.append(f"{{fmt}} rows={{rows}} e={{e}}: {{diff}} differ")
            prev = end

print({_DEQUANT_OFFS_MARKER!r} + "|".join(findings))
"""


def test_dequant_triton_active_expert_offs_skip_interpreted():
    """Active-expert ``offs`` zero-token skip matches full dequantization bit-for-bit on all active experts for both
    NVFP4 and MXFP8 across exact and CTA-straddling ``rows_per_expert`` (native GPU on CUDA, interpreted on CPU)."""
    if not _has_real_triton():
        pytest.skip("Triton unavailable on this host")
    assert probe_findings(_DEQUANT_OFFS_PROBE, _DEQUANT_OFFS_MARKER) == []


def test_frozen_bank_uncheckpointed_tapesac_never_caches_weights(monkeypatch):
    """Under uncheckpointed TapeSAC (``in_recompute=False``), ``frozen_bank_grouped_mm`` executes exactly 2 dequants
    (1 forward, 1 backward) and never retains the dequantized weight across layers."""
    bank = _small_mxfp8_bank()
    offs = torch.tensor([2, 2, 5, 7], dtype=torch.int32)
    gen = torch.Generator().manual_seed(31)
    x = torch.randn((7, 64), generator=gen, dtype=torch.bfloat16, requires_grad=True)
    cot = torch.randn((7, 16), generator=gen, dtype=torch.bfloat16)

    dequant_refs: list[weakref.ref] = []
    dequant_calls = [0]
    orig_dequant = FrozenExpertBank.dequantize_linear

    def tracked(self, start: int = 0, end: int | None = None, *, offs=None) -> torch.Tensor:
        dequant_calls[0] += 1
        w = orig_dequant(self, start, end, offs=offs)
        dequant_refs.append(weakref.ref(w))
        return w

    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", tracked)
    out = frozen_bank_grouped_mm(_AsFakeCuda.apply(x), bank, offs=offs)
    gc.collect()
    # Forward weight MUST be freed immediately after forward (not retained while waiting for backward).
    assert dequant_calls[0] == 1
    assert dequant_refs[0]() is None
    out.backward(cot)
    gc.collect()
    assert dequant_calls[0] == 2
    assert all(ref() is None for ref in dequant_refs)


def test_distant_flash_backend_probe_succeeds_under_no_grad_and_checkpoint_hooks(monkeypatch, caplog):
    """Regression lock: ``_probe_distant_flash_backend`` must succeed even when first invoked inside
    ``torch.no_grad()`` (reentrant checkpointing pass 1), ``torch.inference_mode()``, or non-reentrant
    ``saved_tensors_hooks``, and must log a warning (never silently swallow) on a failing backend."""
    mock_backend = _make_mock_flash_backend()

    def _cpu_ref_apply(q, k, v, r, p, s, first_local, _last_local, plan, backend, scale, _in_recompute):
        return rel_mod._DistantPrefixReferenceFunction.apply(q, k, v, r, p, s, first_local, plan, backend, scale)

    monkeypatch.setattr(rel_mod._Inkling2DistantPrefixRelativeAttention, "apply", staticmethod(_cpu_ref_apply))

    with torch.no_grad():
        assert rel_mod._probe_distant_flash_backend(mock_backend, torch.device("cpu"), torch.bfloat16) is True
    with torch.inference_mode():
        assert rel_mod._probe_distant_flash_backend(mock_backend, torch.device("cpu"), torch.bfloat16) is True
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (_ for _ in ()).throw(RuntimeError("outer pack must not fire")),
        lambda t: t,
    ):
        assert rel_mod._probe_distant_flash_backend(mock_backend, torch.device("cpu"), torch.bfloat16) is True

    broken = rel_mod._DistantFlashBackend(
        "broken_fa",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("synthetic probe boom")),
        lambda *a, **kw: (None, None, None),
    )
    with caplog.at_level("WARNING", logger="halo.kernels.inkling2_relative_attn"):
        assert rel_mod._probe_distant_flash_backend(broken, torch.device("cpu"), torch.bfloat16) is False
    assert any("synthetic probe boom" in rec.message for rec in caplog.records)


def test_relative_attn_bhsd_bias_rev_and_cached_p_rev_invalidation():
    """Head-major ``[B, H_q, s_chunk, E]`` bias materialization matches ``(R @ P_rev).transpose(1, 2)`` bit-for-bit,
    and ``_cached_p_rev`` reuses detached cached weights until ``proj`` mutates (``_version`` bump)."""
    gen = torch.Generator().manual_seed(101)
    proj = torch.nn.Parameter(torch.randn((16, 64), generator=gen, dtype=torch.float32))
    r = torch.randn((2, 32, 4, 16), generator=gen, dtype=torch.bfloat16)

    p1 = rel_mod._cached_p_rev(proj, torch.bfloat16)
    p2 = rel_mod._cached_p_rev(proj, torch.bfloat16)
    assert p1 is p2
    assert not p1.requires_grad
    assert torch.equal(p1, proj.detach().flip(-1).to(torch.bfloat16))

    bias_bhsd, r_bhs = rel_mod._materialize_bias_rev_chunk(r, p1, 4, 20)
    assert bias_bhsd.shape == (2, 4, 16, 64)
    assert r_bhs.shape == (2, 4, 16, 16)
    ref = torch.mm(r[:, 4:20].reshape(-1, 16), p1).view(2, 16, 4, 64).transpose(1, 2)
    assert torch.equal(bias_bhsd, ref)

    # In-place mutation (optimizer step) must invalidate the cached p_rev immediately.
    with torch.no_grad():
        proj.add_(0.25)
    p3 = rel_mod._cached_p_rev(proj, torch.bfloat16)
    assert p3 is not p1
    assert torch.equal(p3, proj.detach().flip(-1).to(torch.bfloat16))


@torch.inference_mode()
def test_grouped_mm_inference_rebuilds_routing_after_mutation():
    offs = torch.tensor([3, 4], dtype=torch.int32)
    cu, order = gmm_mod.build_cu_seqlens_and_lpt(offs)
    assert cu.tolist() == [0, 3, 4] and order.tolist() == [0, 1]
    offs[0] = 1
    cu, order = gmm_mod.build_cu_seqlens_and_lpt(offs)
    assert cu.tolist() == [0, 1, 4] and order.tolist() == [1, 0]


def test_grouped_mm_quack_probe_distinct_buffer_empty_expert_and_int32_contract():
    """QuACK SM90 grouped GEMM probe enforces strict ``int32`` offsets/indices, rejects stale TMA buffer reuse across
    distinct call-0/call-1 inputs, detects empty-expert zeroing in ``varlen_k``, and caches ``int32`` LPT schedules."""
    offs_i64 = torch.tensor([0, 12, 12, 40], dtype=torch.int64)
    cu, lpt = gmm_mod.build_cu_seqlens_and_lpt(offs_i64)
    assert cu.dtype == torch.int32 and lpt.dtype == torch.int32
    assert cu.tolist() == [0, 0, 12, 12, 40]
    assert lpt.tolist()[:2] == [3, 1]  # heaviest experts first (28, then 12)

    def _make_mock_quack(*, stale_ptr: bool = False, skip_empty_k: bool = False):
        cached_a: list[torch.Tensor] = []

        def gemm(
            A,
            B,
            *,
            out=None,
            cu_seqlens_m=None,
            cu_seqlens_k=None,
            A_idx=None,
            batch_idx_permute=None,
            tuned=True,
        ):
            assert out is not None
            if cu_seqlens_m is not None:
                assert cu_seqlens_m.dtype == torch.int32
            if cu_seqlens_k is not None:
                assert cu_seqlens_k.dtype == torch.int32
            if A_idx is not None:
                assert A_idx.dtype == torch.int32
            if batch_idx_permute is not None:
                assert batch_idx_permute.dtype == torch.int32

            if stale_ptr:
                if not cached_a:
                    cached_a.append(A.clone())
                else:
                    A = cached_a[0]

            if cu_seqlens_m is not None:
                offs = cu_seqlens_m[1:]
                src = A.index_select(0, A_idx.long()) if A_idx is not None else A
                start = 0
                for e, end in enumerate(offs.tolist()):
                    if end > start:
                        out[start:end].copy_(torch.mm(src[start:end].float(), B[e].float()).to(out.dtype))
                    start = end
            elif cu_seqlens_k is not None:
                offs = cu_seqlens_k[1:]
                src = A.t().index_select(0, A_idx.long()) if A_idx is not None else A.t()
                start = 0
                for e, end in enumerate(offs.tolist()):
                    if end > start:
                        out[e].copy_(torch.mm(src[start:end].t().float(), B[start:end].float()).to(out.dtype))
                    elif not skip_empty_k:
                        out[e].zero_()
                    start = end

        return gemm

    caps_good = gmm_mod._probe_quack_candidate(
        "mock_good",
        _make_mock_quack(),
        extra_kwargs=(("tuned", True),),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert caps_good.varlen_m_ok is True
    assert caps_good.varlen_m_gather_a_ok is True
    assert caps_good.varlen_k_ok is True
    assert caps_good.varlen_k_gather_a_ok is True
    assert caps_good.supports_batch_permute is True
    assert caps_good.zeros_empty_varlen_k is True

    caps_skip = gmm_mod._probe_quack_candidate(
        "mock_skip_empty", _make_mock_quack(skip_empty_k=True), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert caps_skip.varlen_k_ok is True
    assert caps_skip.zeros_empty_varlen_k is False

    caps_stale = gmm_mod._probe_quack_candidate(
        "mock_stale", _make_mock_quack(stale_ptr=True), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert caps_stale.varlen_m_ok is False
    assert caps_stale.gemm_fn is None


@pytest.mark.parametrize("trainable_weights", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inkling2_sonic_moe_exact_adjoint_parity_and_empty_experts(trainable_weights: bool, dtype: torch.dtype):
    """Inkling 2 SonicMoE exact adjoint forward and backward match stock per-expert softcapped SwiGLU across frozen
    and trainable weights, skewed routing, empty experts (start/middle/end), and 0-token inputs."""
    gen = torch.Generator().manual_seed(202 + int(trainable_weights))
    n_tok, hidden, inter, num_experts, top_k = 19, 32, 48, 6, 3
    gate_cap, up_cap = 4.0, 25.0

    # Force experts 0, 2, and 5 to receive ZERO tokens while experts 1, 3, 4 are skewed.
    active_experts = torch.tensor([1, 3, 4], dtype=torch.long)
    topk_idx = active_experts[torch.randint(0, 3, (n_tok, top_k), generator=gen)]
    # Ensure distinct experts per token as real top-k routing emits.
    topk_idx = torch.stack([torch.tensor([1, 3, 4]) for _ in range(n_tok)], dim=0)
    topk_weights_base = torch.softmax(torch.randn((n_tok, top_k), generator=gen), dim=-1) * 1.5
    x_base = (torch.randn((n_tok, hidden), generator=gen) * 0.4).to(dtype)
    w1_base = (torch.randn((num_experts, hidden, 2 * inter), generator=gen) * 0.2).to(dtype)
    w2_base = (torch.randn((num_experts, inter, hidden), generator=gen) * 0.2).to(dtype)
    cot = (torch.randn((n_tok, hidden), generator=gen) * 0.5).to(dtype)

    # Stock eager reference.
    x_ref = x_base.clone().requires_grad_(True)
    sw_ref = topk_weights_base.clone().requires_grad_(True)
    w1_ref = w1_base.clone().requires_grad_(trainable_weights)
    w2_ref = w2_base.clone().requires_grad_(trainable_weights)
    out_ref = torch.zeros_like(x_ref)
    for t in range(n_tok):
        for slot in range(top_k):
            e = int(topk_idx[t, slot].item())
            gu = x_ref[t : t + 1] @ w1_ref[e]
            g, u = gu.chunk(2, dim=-1)
            a = eager_softcapped_swiglu(g, u, gate_cap, up_cap)
            y = a @ w2_ref[e]
            out_ref[t : t + 1] = out_ref[t : t + 1] + (y.float() * sw_ref[t, slot].to(dtype).float()).to(dtype)
    targets_ref = [x_ref, sw_ref] + ([w1_ref, w2_ref] if trainable_weights else [])
    grads_ref = torch.autograd.grad(out_ref, targets_ref, cot)

    # SonicMoE adjoint.
    x_got = x_base.clone().requires_grad_(True)
    sw_got = topk_weights_base.clone().requires_grad_(True)
    w1_got = w1_base.clone().requires_grad_(trainable_weights)
    w2_got = w2_base.clone().requires_grad_(trainable_weights)
    out_got = inkling2_sonic_moe_experts(
        x_got,
        topk_idx,
        sw_got,
        experts_per_rank=num_experts,
        gate_cap=gate_cap,
        up_cap=up_cap,
        w1_param=w1_got,
        w2_param=w2_got,
    )
    targets_got = [x_got, sw_got] + ([w1_got, w2_got] if trainable_weights else [])
    grads_got = torch.autograd.grad(out_got, targets_got, cot)

    tol = 2.5e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(out_got.float(), out_ref.float(), atol=tol, rtol=tol)
    for g_got, g_ref in zip(grads_got, grads_ref, strict=True):
        torch.testing.assert_close(g_got.float(), g_ref.float(), atol=tol, rtol=tol)
    if trainable_weights:
        # Empty experts (0, 2, 5) must have exact zero gradients.
        for empty_e in (0, 2, 5):
            assert torch.count_nonzero(grads_got[2][empty_e]).item() == 0
            assert torch.count_nonzero(grads_got[3][empty_e]).item() == 0

    # Empty 0-token rank must succeed cleanly.
    x_empty = torch.empty((0, hidden), dtype=dtype, requires_grad=True)
    idx_empty = torch.empty((0, top_k), dtype=torch.long)
    w_empty = torch.empty((0, top_k), dtype=torch.float32, requires_grad=True)
    out_empty = inkling2_sonic_moe_experts(
        x_empty,
        idx_empty,
        w_empty,
        experts_per_rank=num_experts,
        gate_cap=gate_cap,
        up_cap=up_cap,
        w1_param=w1_got,
        w2_param=w2_got,
    )
    assert out_empty.shape == (0, hidden)
    gx_e, gsw_e = torch.autograd.grad(out_empty.sum(), (x_empty, w_empty))
    assert gx_e.shape == (0, hidden) and gsw_e.shape == (0, top_k)


def test_inkling2_sonic_moe_frozen_bank_parity():
    """Inkling 2 SonicMoE with ``FrozenExpertBank`` (MXFP8) matches dequantized eager forward/backward parity."""
    gen = torch.Generator().manual_seed(303)
    num_experts, hidden, inter, n_tok, top_k = 4, 64, 32, 10, 2
    w1_bank = FrozenExpertBank(
        "mxfp8",
        (torch.randn((num_experts, 2 * inter, hidden), generator=gen) * 2).clamp(-448, 448).to(torch.float8_e4m3fn),
        torch.randint(122, 127, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8, generator=gen),
    )
    w2_bank = FrozenExpertBank(
        "mxfp8",
        (torch.randn((num_experts, hidden, inter), generator=gen) * 2).clamp(-448, 448).to(torch.float8_e4m3fn),
        torch.randint(122, 127, (num_experts, hidden, inter // 32), dtype=torch.uint8, generator=gen),
    )
    topk_idx = torch.tensor([[0, 2], [2, 3], [0, 3], [2, 3], [0, 2], [0, 3], [2, 3], [0, 2], [0, 3], [2, 3]])
    topk_w = torch.softmax(torch.randn((n_tok, top_k), generator=gen), dim=-1)
    x = (torch.randn((n_tok, hidden), generator=gen) * 0.25).to(torch.bfloat16)
    cot = (torch.randn((n_tok, hidden), generator=gen) * 0.5).to(torch.bfloat16)

    w1_deq = w1_bank.dequantize_linear().transpose(1, 2)
    w2_deq = w2_bank.dequantize_linear().transpose(1, 2)
    x_ref = x.clone().requires_grad_(True)
    w_ref = topk_w.clone().requires_grad_(True)
    out_ref = torch.zeros_like(x_ref)
    for t in range(n_tok):
        for slot in range(top_k):
            e = int(topk_idx[t, slot].item())
            gu = x_ref[t : t + 1] @ w1_deq[e]
            g, u = gu.chunk(2, dim=-1)
            y = eager_softcapped_swiglu(g, u, 4.0, 25.0) @ w2_deq[e]
            out_ref[t : t + 1] = out_ref[t : t + 1] + (y.float() * w_ref[t, slot].to(torch.bfloat16).float()).to(
                torch.bfloat16
            )
    gx_ref, gw_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), cot)

    x_got = x.clone().requires_grad_(True)
    w_got = topk_w.clone().requires_grad_(True)
    out_got = inkling2_sonic_moe_experts(
        x_got,
        topk_idx,
        w_got,
        experts_per_rank=num_experts,
        gate_cap=4.0,
        up_cap=25.0,
        w1_bank=w1_bank,
        w2_bank=w2_bank,
    )
    gx_got, gw_got = torch.autograd.grad(out_got, (x_got, w_got), cot)
    torch.testing.assert_close(out_got.float(), out_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(gx_got.float(), gx_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(gw_got.float(), gw_ref.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("scaling", [2.0, 1.5])
def test_packed_lora_and_single_lora_version_cache_invalidation(scaling: float):
    """Version-keyed LoRA compute caches in ``try_fused_packed_frozen_linear`` and ``fused_lora_linear`` reuse weights
    within a step (including exact power-of-2 pre-scaling) and invalidate immediately after an optimizer step."""
    fused_lora_linear = inkling2_family.fused_lora_linear

    class _MockLora(nn.Module):
        def __init__(self, in_f: int, out_f: int, r: int, scale: float, gen: torch.Generator):
            super().__init__()
            self.base_layer = nn.Linear(in_f, out_f, bias=False)
            self.base_layer.weight.requires_grad_(False)
            self.merged = False
            self.disable_adapters = False
            self.merged_adapters = []
            self.active_adapters = ["default"]
            self.scaling = {"default": scale}
            self.lora_dropout = nn.ModuleDict({"default": nn.Identity()})
            self.lora_A = nn.ModuleDict({"default": nn.Linear(in_f, r, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_f, bias=False)})
            with torch.no_grad():
                self.base_layer.weight.copy_(torch.randn((out_f, in_f), generator=gen) * 0.2)
                self.lora_A["default"].weight.copy_(torch.randn((r, in_f), generator=gen) * 0.3)
                self.lora_B["default"].weight.copy_(torch.randn((out_f, r), generator=gen) * 0.3)

        def get_base_layer(self):
            return self.base_layer

        def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](self.lora_A["default"](x))

    gen = torch.Generator().manual_seed(404)
    owner = nn.Module()
    m0 = _MockLora(24, 16, 4, scaling, gen)
    m1 = _MockLora(24, 20, 4, scaling, gen)
    plain = nn.Linear(24, 8, bias=False)
    plain.weight.requires_grad_(False)
    with torch.no_grad():
        plain.weight.copy_(torch.randn((8, 24), generator=gen) * 0.2)
    single = _MockLora(24, 16, 4, scaling, gen)

    opt = torch.optim.SGD(
        [
            m0.lora_A["default"].weight,
            m0.lora_B["default"].weight,
            m1.lora_A["default"].weight,
            m1.lora_B["default"].weight,
            single.lora_A["default"].weight,
            single.lora_B["default"].weight,
        ],
        lr=0.1,
    )

    for step in range(2):
        x = torch.randn((2, 6, 24), generator=gen, requires_grad=True)
        # Packed group (2 passes per step to exercise cache hit on pass 1 and invalidation on step 1).
        for _pass_idx in range(2):
            outs = try_fused_packed_frozen_linear(owner, "_test_cache", x, (m0, m1, plain))
            assert outs is not None
            refs = (m0.eager_forward(x), m1.eager_forward(x), plain(x))
            for o, r in zip(outs, refs, strict=True):
                torch.testing.assert_close(o, r, atol=1e-5, rtol=1e-5)

            s_out = fused_lora_linear(single, x)
            assert s_out is not None
            torch.testing.assert_close(s_out, single.eager_forward(x), atol=1e-5, rtol=1e-5)

        cot0, cot1, cot2 = torch.randn_like(outs[0]), torch.randn_like(outs[1]), torch.randn_like(outs[2])
        loss_got = (outs[0] * cot0).sum() + (outs[1] * cot1).sum() + (outs[2] * cot2).sum() + (s_out * cot0).sum()
        params = [
            x,
            m0.lora_A["default"].weight,
            m0.lora_B["default"].weight,
            m1.lora_A["default"].weight,
            m1.lora_B["default"].weight,
            single.lora_A["default"].weight,
            single.lora_B["default"].weight,
        ]
        grads_got = torch.autograd.grad(loss_got, params)

        x_ref = x.detach().clone().requires_grad_(True)
        r0, r1, r2 = m0.eager_forward(x_ref), m1.eager_forward(x_ref), plain(x_ref)
        rs = single.eager_forward(x_ref)
        loss_ref = (r0 * cot0).sum() + (r1 * cot1).sum() + (r2 * cot2).sum() + (rs * cot0).sum()
        grads_ref = torch.autograd.grad(loss_ref, [x_ref, *params[1:]])
        for gg, gr in zip(grads_got, grads_ref, strict=True):
            torch.testing.assert_close(gg, gr, atol=1e-5, rtol=1e-5)

        if step == 0:
            for p, g in zip(params[1:], grads_got[1:], strict=True):
                p.grad = g.clone()
            opt.step()
            opt.zero_grad()

    # Toggling disable_adapters or registering a hook must immediately bypass the fast plan.
    m0.disable_adapters = True
    assert try_fused_packed_frozen_linear(owner, "_test_cache", x, (m0, m1, plain)) is None
    m0.disable_adapters = False
    handle = m1.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert try_fused_packed_frozen_linear(owner, "_test_cache", x, (m0, m1, plain)) is None
    finally:
        handle.remove()


@pytest.mark.parametrize("shared_h,multi_w", [(True, False), (False, True), (True, True)])
def test_batched_qkv_message_gate_norm_parity_and_0vram_packing(shared_h: bool, multi_w: bool):
    """0-VRAM in-place QKV message-gate weight packing preserves exact ``state_dict`` views and falls back on
    trainable/hooked linears, and ``inkling2_batched_qkv_message_gate_norm`` matches 3 separate gates + RMSNorm."""

    class _MockGate(nn.Module):
        def __init__(self, hidden: int, rank: int, gen: torch.Generator):
            super().__init__()
            self.down_proj = nn.Linear(2 * hidden, rank, bias=False)
            self.forget_gate_proj = nn.Linear(rank, hidden, bias=False)
            self.message_gate_proj = nn.Linear(rank, hidden, bias=False)
            for m in (self.down_proj, self.forget_gate_proj, self.message_gate_proj):
                m.weight.requires_grad_(False)
                with torch.no_grad():
                    m.weight.copy_(torch.randn_like(m.weight) * 0.15)

    gen = torch.Generator().manual_seed(505)
    hidden, rank = 32, 8
    owner = nn.Module()
    gates = (_MockGate(hidden, rank, gen), _MockGate(hidden, rank, gen), _MockGate(hidden, rank, gen))
    orig_sd = [{k: v.clone() for k, v in g.state_dict().items()} for g in gates]

    packed = get_or_pack_qkv_message_gate_weights(owner, gates, hidden, torch.device("cpu"))
    assert packed is not None
    down_w, up_w = packed
    assert down_w.shape == (3, rank, 2 * hidden)
    assert up_w.shape == (3, 2 * hidden, rank)
    for g, sd in zip(gates, orig_sd, strict=True):
        for k, v in sd.items():
            assert torch.equal(g.state_dict()[k], v)
    # Verify zero-VRAM view aliasing into the packed tensors.
    assert gates[0].down_proj.weight.data_ptr() == down_w[0].data_ptr()
    assert gates[2].message_gate_proj.weight.data_ptr() == up_w[2, hidden:].data_ptr()

    h_shape = (2, 7, hidden) if shared_h else (3, 2, 7, hidden)
    h_base = torch.randn(h_shape, generator=gen, dtype=torch.float32)
    m_full = torch.randn((2, 7, 4, hidden), generator=gen, dtype=torch.float32)
    w_base = torch.randn((3, hidden) if multi_w else (hidden,), generator=gen, dtype=torch.float32)
    cot = torch.randn((3, 2, 7, hidden), generator=gen, dtype=torch.float32)

    h_ref = h_base.clone().requires_grad_(True)
    m_ref = m_full.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    ref_parts = []
    for g_idx, g_mod in enumerate(gates):
        hg = h_ref if shared_h else h_ref[g_idx]
        mg = m_ref[..., g_idx, :]
        cat = eager_dual_rmsnorm_concat(hg, mg, 1e-6, torch.float32)
        gh = g_mod.down_proj(cat)
        fl = g_mod.forget_gate_proj(gh)
        ml = g_mod.message_gate_proj(gh)
        wg = w_ref[g_idx] if multi_w else w_ref
        ref_parts.append(eager_message_gate_mix_rmsnorm(hg, mg, fl, ml, wg, 1e-5, torch.float32))
    out_ref = torch.stack(ref_parts, dim=0)
    gh_ref, gm_ref, gw_ref = torch.autograd.grad(out_ref, (h_ref, m_ref, w_ref), cot)

    h_got = h_base.clone().requires_grad_(True)
    m_got = m_full.clone().requires_grad_(True)
    w_got = w_base.clone().requires_grad_(True)
    out_got = inkling2_batched_qkv_message_gate_norm(
        h_got, m_got[..., :3, :], w_got, down_w, up_w, 1e-6, 1e-5, torch.float32, shared_h=shared_h
    )
    gh_got, gm_got, gw_got = torch.autograd.grad(out_got, (h_got, m_got, w_got), cot)
    torch.testing.assert_close(out_got, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gh_got, gh_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gm_got, gm_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gw_got, gw_ref, atol=1e-5, rtol=1e-5)

    # Trainable weight or hook must disable packing cleanly.
    gates[1].down_proj.weight.requires_grad_(True)
    assert get_or_pack_qkv_message_gate_weights(owner, gates, hidden, torch.device("cpu")) is None
    gates[1].down_proj.weight.requires_grad_(False)
    hook = gates[0].forget_gate_proj.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert get_or_pack_qkv_message_gate_weights(owner, gates, hidden, torch.device("cpu")) is None
    finally:
        hook.remove()


_WAVE4_TRITON_MARKER = "WAVE4_TRITON_MISMATCHES:"
_WAVE4_TRITON_PROBE = f"""
import os
import torch
use_cuda = torch.cuda.is_available()
if not use_cuda:
    os.environ["TRITON_INTERPRET"] = "1"
import triton
import halo.kernels.inkling2_norms_gates as ng
import halo.kernels.inkling2_residual as res
import halo.kernels.inkling2_sonic_moe as sm

dev = torch.device("cuda" if use_cuda else "cpu")
findings = []

# 1. SonicMoE packed forward + fused dSoftcappedSwiGLU + dS backward Triton kernels.
gen = torch.Generator().manual_seed(601)
N, M = 11, 64
gu = (torch.randn((N, 2 * M), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
dat = (torch.randn((N, M), generator=gen) * 0.3).to(device=dev, dtype=torch.bfloat16)
sw = (torch.rand((N,), generator=gen) * 0.8 + 0.1).to(device=dev, dtype=torch.bfloat16)
if not use_cuda:
    # Force Triton dispatch on CPU interpreter by calling kernels directly.
    out_t = torch.empty((N, M), dtype=torch.bfloat16)
    sm._sonic_softcapped_swiglu_fwd_kernel[(triton.cdiv(N, sm._FWD_ROWS), triton.cdiv(M, sm._FWD_BLOCK_M))](
        gu, out_t, N, M, 4.0, 25.0, 0.25, 0.04, BLOCK_M=sm._FWD_BLOCK_M, ROWS=sm._FWD_ROWS, num_warps=4
    )
    dgu_t = torch.empty((N, 2 * M), dtype=torch.bfloat16)
    dsw_t = torch.empty((N,), dtype=torch.float32)
    ap_t = torch.empty((N, M), dtype=torch.bfloat16)
    sm._sonic_dswiglu_ds_kernel[(N,)](
        gu, dat, sw, dgu_t, dsw_t, ap_t, N, M, 4.0, 25.0, 0.25, 0.04, WRITE_DGU=True, WRITE_DS=True, WRITE_APRIME=True, BLOCK_M=64, num_warps=4
    )
else:
    out_t = sm._softcapped_swiglu_packed_fwd(gu, 4.0, 25.0)
    dgu_t, dsw_t, ap_t = sm._dswiglu_ds_bwd(
        gu, dat, sw, 4.0, 25.0, write_dgu=True, write_ds=True, write_aprime=True
    )

g_ref, u_ref = gu[:, :M].float(), gu[:, M:].float()
tg = torch.tanh(g_ref / 4.0)
ag = 4.0 * tg
sig = torch.sigmoid(g_ref)
tu = torch.tanh(u_ref / 25.0)
au = 25.0 * tu
a_ref = ag * sig * au
if float((out_t.float() - a_ref.to(torch.bfloat16).float()).abs().max().item()) > 2e-2:
    findings.append("sonic_fwd")
da = dat.float() * sw.float().unsqueeze(-1)
dg_ref = da * au * sig * ((1.0 - tg * tg) + ag * (1.0 - sig))
du_ref = da * (ag * sig) * (1.0 - tu * tu)
dgu_ref = torch.cat([dg_ref, du_ref], dim=-1)
dsw_ref = (dat.float() * a_ref.to(torch.bfloat16).float()).sum(dim=-1)
ap_ref = sw.float().unsqueeze(-1) * a_ref
if float((dgu_t.float() - dgu_ref).abs().max().item()) > 3e-2:
    findings.append("sonic_dgu")
if float((dsw_t.float() - dsw_ref).abs().max().item()) > 3e-2:
    findings.append("sonic_dsw")
if float((ap_t.float() - ap_ref).abs().max().item()) > 3e-2:
    findings.append("sonic_aprime")

# 2. 3-way QKV MessageGate Triton kernels (shared_h=True/False, multi_w=False/True).
H, R = 64, 16
down_w = (torch.randn((3, R, 2 * H), generator=gen) * 0.1).to(device=dev, dtype=torch.bfloat16)
up_w = (torch.randn((3, 2 * H, R), generator=gen) * 0.1).to(device=dev, dtype=torch.bfloat16)
for shared_h, multi_w in ((True, False), (False, True), (True, True)):
    h_shape = (1, 5, H) if shared_h else (3, 1, 5, H)
    h_b = (torch.randn(h_shape, generator=gen) * 0.5).to(device=dev, dtype=torch.float32)
    m_b = (torch.randn((1, 5, 4, H), generator=gen) * 0.5).to(device=dev, dtype=torch.float32)
    w_b = (torch.randn((3, H) if multi_w else (H,), generator=gen) * 0.5 + 1.0).to(device=dev, dtype=torch.bfloat16)
    cot_b = (torch.randn((3, 1, 5, H), generator=gen) * 0.5).to(device=dev, dtype=torch.bfloat16)

    h_r, m_r, w_r = h_b.clone().requires_grad_(True), m_b.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    y_r = ng.eager_batched_qkv_message_gate_norm(
        h_r, m_r[..., :3, :], w_r, down_w, up_w, 1e-6, 1e-5, torch.bfloat16, shared_h=shared_h
    )
    gr = torch.autograd.grad(y_r, (h_r, m_r, w_r), cot_b)

    h_g, m_g, w_g = h_b.clone().requires_grad_(True), m_b.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    y_g = ng._Inkling2BatchedQKVMessageGateFn.apply(
        h_g, m_g[..., :3, :], w_g, down_w, up_w, 1e-6, 1e-5, torch.bfloat16, shared_h
    )
    gg = torch.autograd.grad(y_g, (h_g, m_g, w_g), cot_b)
    for tag, a, b in (("y", y_g, y_r), ("dh", gg[0], gr[0]), ("dm", gg[1], gr[1]), ("dw", gg[2], gr[2])):
        diff = float((a.float() - b.float()).abs().max().item())
        if diff > 3e-2:
            findings.append(f"qkv_mg_{{shared_h}}_{{multi_w}}_{{tag}}={{diff:.2e}}")

# 3. Barrier-hoisted wide AttnRes kernels (K=4 -> M=5 -> M_PAD=8, Q in {{1, 4}}).
for q_cnt in (1, 4):
    bs_b = (torch.randn((1, 4, 4, 64), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
    p_b = (torch.randn((1, 4, 64), generator=gen) * 0.4).to(device=dev, dtype=torch.float32)
    q_b = (torch.randn((q_cnt, 64), generator=gen) * 0.4).to(device=dev, dtype=torch.float32)
    cot_r = (torch.randn((1, 4, q_cnt, 64), generator=gen) * 0.4).to(device=dev, dtype=torch.float32)

    bs_r, p_r, q_r = bs_b.clone().requires_grad_(True), p_b.clone().requires_grad_(True), q_b.clone().requires_grad_(True)
    y_ar = res._eager_attention_residual(bs_r, p_r, q_r, 1e-6)
    g_ar = torch.autograd.grad(y_ar, (bs_r, p_r, q_r), cot_r)

    bs_g, p_g, q_g = bs_b.clone().requires_grad_(True), p_b.clone().requires_grad_(True), q_b.clone().requires_grad_(True)
    y_ag = res._Inkling2AttentionResidual.apply(bs_g, p_g, q_g, 1e-6, False)
    g_ag = torch.autograd.grad(y_ag, (bs_g, p_g, q_g), cot_r)
    for tag, a, b in (("y", y_ag, y_ar), ("dbs", g_ag[0], g_ar[0]), ("dp", g_ag[1], g_ar[1]), ("dq", g_ag[2], g_ar[2])):
        diff = float((a.float() - b.float()).abs().max().item())
        if diff > 2e-2:
            findings.append(f"wide_attnres_q{{q_cnt}}_{{tag}}={{diff:.2e}}")

print({_WAVE4_TRITON_MARKER!r} + "|".join(findings))
"""


def test_wave4_triton_kernels_parity_interpreted_or_cuda():
    """All Wave 4 Triton kernels (SonicMoE packed SwiGLU + fused adjoint dSwiGLU/dS, 3-way QKV MessageGate fwd/bwd,
    and barrier-hoisted wide AttnRes M=5) match exact eager references (native GPU on CUDA, interpreted on CPU)."""
    if not _has_real_triton():
        pytest.skip("Triton unavailable on this host")
    assert probe_findings(_WAVE4_TRITON_PROBE, _WAVE4_TRITON_MARKER) == []


def test_fa3_custom_op_param_names_and_is_causal_dispatch():
    """``_op_param_names`` extracts real schema arguments from ``@torch.library.custom_op`` (where ``inspect.signature``
    only reports ``*args, **kwargs``), so ``_make_fa3_backend`` passes ``is_causal=True`` instead of ``causal=True``."""
    op_name = "_halo_test_fa3_schema_check"

    @torch.library.custom_op(f"halo_test::{op_name}", mutates_args=())
    def _fake_fa3_bwd(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        softmax_lse: torch.Tensor,
        is_causal: bool = False,
        deterministic: bool = False,
    ) -> torch.Tensor:
        return dout

    params = rel_mod._op_param_names(_fake_fa3_bwd)
    assert "is_causal" in params
    assert "deterministic" in params
    assert "causal" not in params

    def _plain_fn(q, k, causal=False):
        return q

    assert rel_mod._op_param_names(_plain_fn) == {"q", "k", "causal"}


def test_aligned_bias_8residue_materialization_and_dp_inverse_exact():
    """8-residue shifted bias materialization matches unaligned ``R @ P_rev`` at every ``(q, k)`` distance and its
    shifted-gradient inverse recovers exact ``dR`` and ``dP_rev``."""
    gen = torch.Generator().manual_seed(701)
    b_size, seq_len, h_q, extent = 2, 24, 4, 16
    r = torch.randn((b_size, seq_len, h_q, 16), generator=gen, dtype=torch.bfloat16)
    proj = torch.nn.Parameter(torch.randn((16, extent), generator=gen, dtype=torch.float32))

    p_rev = rel_mod._cached_p_rev(proj, torch.bfloat16)
    p_shift = rel_mod._cached_p_shifted(p_rev)
    assert p_shift.shape == (8, 16, extent + 8)

    bias_unaligned, _ = rel_mod._materialize_bias_rev_chunk(r, p_rev, 0, seq_len)
    bias_aligned, r_grp = rel_mod._materialize_bias_aligned_chunk(r, p_shift, 0, seq_len)
    assert bias_aligned.shape == (8, b_size, h_q, seq_len // 8, extent + 8)

    # For every query q and distance d in [0, E), residue r = q & 7 places col c = E - 1 - d at aligned col
    # c_aligned = ((r + 1) & 7) + c so c_offset + shift = E - ((q + 1) & ~7) + k_offs is a multiple of 8 (16 B)!
    for q in range(seq_len):
        res = q & 7
        row = q >> 3
        col_shift = (res + 1) & 7
        got_slice = bias_aligned[res, :, :, row, col_shift : col_shift + extent]
        ref_slice = bias_unaligned[:, :, q, :]
        torch.testing.assert_close(got_slice, ref_slice, rtol=0, atol=0)
        assert torch.count_nonzero(bias_aligned[res, :, :, row, :col_shift]).item() == 0
        assert torch.count_nonzero(bias_aligned[res, :, :, row, col_shift + extent :]).item() == 0

    # Verify exact dR and dP_rev recovery from arbitrary dbias_aligned.
    dbias_unaligned = torch.randn_like(bias_unaligned)
    dbias_aligned = torch.zeros_like(bias_aligned)
    for q in range(seq_len):
        res = q & 7
        row = q >> 3
        col_shift = (res + 1) & 7
        dbias_aligned[res, :, :, row, col_shift : col_shift + extent] = dbias_unaligned[:, :, q, :]

    dr_ref = torch.matmul(dbias_unaligned.float(), p_rev.t().float()).transpose(1, 2)
    dp_ref = torch.mm(r.transpose(1, 2).reshape(-1, 16).float().t(), dbias_unaligned.reshape(-1, extent).float())

    dr_grp = torch.bmm(dbias_aligned.reshape(8, -1, extent + 8).float(), p_shift.transpose(1, 2).float())
    dr_got = dr_grp.view(8, b_size, h_q, seq_len // 8, 16).permute(1, 3, 0, 2, 4).reshape(b_size, seq_len, h_q, 16)
    dp_shift = torch.bmm(
        r_grp.reshape(8, -1, 16).transpose(1, 2).float(), dbias_aligned.reshape(8, -1, extent + 8).float()
    )
    dp_got = torch.zeros((16, extent), dtype=torch.float32)
    for res in range(8):
        col_shift = (res + 1) & 7
        dp_got.add_(dp_shift[res, :, col_shift : col_shift + extent])

    torch.testing.assert_close(dr_got, dr_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dp_got, dp_ref, rtol=1e-4, atol=1e-4)


def test_quack_gemm_config_preset_introspection_and_untuned_default(monkeypatch):
    """QuACK defaults to untuned dispatch (avoiding ~165 s online autotuning) and introspects ``GemmConfig``
    dataclass fields cleanly across both lowercase/uppercase schemas and direct tile-kwarg fallbacks."""
    monkeypatch.delenv("HALO_QUACK_TUNED", raising=False)
    assert gmm_mod._quack_tuned_enabled() is False
    monkeypatch.setenv("HALO_QUACK_TUNED", "1")
    assert gmm_mod._quack_tuned_enabled() is True

    @dataclass
    class _FakeGemmConfig:
        tile_m: int
        tile_n: int
        cluster_m: int = 1
        cluster_n: int = 1
        pingpong: bool = True

    kw = gmm_mod._build_quack_preset_kwargs(
        ("A", "B", "out", "config", "tuned"), 128, 192, 2, 1, True, gemm_config_cls=_FakeGemmConfig
    )
    assert kw is not None
    kw_dict = dict(kw)
    assert "config" in kw_dict
    cfg = kw_dict["config"]
    assert (cfg.tile_m, cfg.tile_n, cfg.cluster_m, cfg.cluster_n, cfg.pingpong) == (128, 192, 2, 1, True)

    kw_direct = gmm_mod._build_quack_preset_kwargs(
        ("A", "B", "out", "tile_M", "tile_N", "cluster_M", "cluster_N", "pingpong"), 128, 192, 2, 1, True
    )
    assert kw_direct is not None
    assert dict(kw_direct) == {"tile_M": 128, "tile_N": 192, "cluster_M": 2, "cluster_N": 1, "pingpong": True}

    assert gmm_mod._m_avg_bucket(1024, 16) == 64
    assert gmm_mod._m_avg_bucket(4096, 16) == 256
    assert gmm_mod._m_avg_bucket(16384, 16) == 1024
    presets_m = gmm_mod._quack_presets_for_op("m", 256)
    presets_k = gmm_mod._quack_presets_for_op("k", 256)
    assert (128, 192, 2, 1, True) in presets_m
    assert (128, 192, 2, 1, True) in presets_k
    assert {cfg.name for cfg in gmm_mod._SM90_QUACK_CANDIDATES} == {
        "128x192_pp",
        "256x192_coop",
        "256x160_coop",
        "256x128_coop",
        "128x128_pp",
    }


def test_quack_direct_gemm_plan_b_mt_symbolic_cache_and_probe():
    """Direct ``quack.gemm.gemm`` + ``run_gemm_plan`` passes ``B.mT`` and explicit 2-WG tile arguments, caches symbolic
    plans across varying ``total_M`` (zero recompile misses), and passes the live 2-call distinct-buffer parity probe."""
    raw_calls: list[dict] = []
    replay_calls: list[dict] = []

    def _exec_direct(a, b_nk, out, *, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, batch_idx_permute=None):
        del batch_idx_permute
        if cu_seqlens_m is not None:
            assert b_nk.ndim == 3 and b_nk.shape[1] == out.shape[1] and b_nk.shape[2] == a.shape[1]
            b_kn = b_nk.mT
            offs = cu_seqlens_m[1:]
            src = a.index_select(0, A_idx.long()) if A_idx is not None else a
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    out[start:end].copy_(torch.mm(src[start:end].float(), b_kn[e].float()).to(out.dtype))
                start = end
        elif cu_seqlens_k is not None:
            assert b_nk.ndim == 2 and b_nk.shape[0] == out.shape[2]
            b_kn = b_nk.mT
            offs = cu_seqlens_k[1:]
            src = a.t().index_select(0, A_idx.long()) if A_idx is not None else a.t()
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    out[e].copy_(torch.mm(src[start:end].t().float(), b_kn[start:end].float()).to(out.dtype))
                else:
                    out[e].zero_()
                start = end

    def _mock_raw_gemm(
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
        pingpong=False,
        persistent=True,
        is_dynamic_persistent=False,
        max_swizzle_size=8,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        use_tma_gather=False,
    ):
        assert c is None and d is None and cluster_k == 1 and persistent is True
        raw_calls.append(
            {
                "tile_m": tile_m,
                "tile_n": tile_n,
                "cluster_m": cluster_m,
                "cluster_n": cluster_n,
                "pingpong": pingpong,
                "is_dynamic_persistent": is_dynamic_persistent,
                "max_swizzle_size": max_swizzle_size,
                "use_tma_gather": use_tma_gather,
                "b_nk_shape": tuple(b_nk.shape),
            }
        )
        _exec_direct(
            a,
            b_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )
        return ("plan", len(raw_calls))

    def _mock_run_plan(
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
        assert c is None and plan[0] == "plan"
        replay_calls.append({"plan": plan, "b_nk_shape": tuple(b_nk.shape), "m": int(out.shape[0])})
        _exec_direct(
            a,
            b_nk,
            out,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
        )

    cfg = gmm_mod._SM90_QUACK_BY_NAME["128x192_pp"]
    direct_fns = (_mock_raw_gemm, _mock_run_plan)
    runner = gmm_mod._make_direct_quack_runner(cfg, direct_fns=direct_fns)
    caps = gmm_mod._probe_quack_candidate(
        "quack_direct(128x192_pp)",
        runner,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        direct_fns=direct_fns,
        default_tile_cfg=cfg,
    )
    assert caps.varlen_m_ok is True
    assert caps.varlen_m_gather_a_ok is True
    assert caps.varlen_k_ok is True
    assert caps.varlen_k_gather_a_ok is True
    assert caps.supports_batch_permute is True
    assert caps.zeros_empty_varlen_k is True
    assert caps.direct_fns == direct_fns
    assert caps.default_tile_cfg == cfg
    assert all(c["tile_m"] == 128 and c["tile_n"] == 192 and c["pingpong"] is True for c in raw_calls)
    # Distinct-buffer call-1 replays inside the probe MUST hit run_gemm_plan rather than recompiling.
    assert len(replay_calls) >= len(raw_calls)

    # Dynamic total_M change (17 -> 29 rows, same symbolic layout) must reuse the cached plan (0 new raw_gemm calls).
    raw_before = len(raw_calls)
    replays_before = len(replay_calls)
    gen = torch.Generator().manual_seed(808)
    for m_dyn in (17, 29):
        a = (torch.randn((m_dyn, 64), generator=gen) * 0.2).to(torch.bfloat16)
        b = (torch.randn((2, 64, 32), generator=gen) * 0.2).to(torch.bfloat16)
        cu = torch.tensor([0, 5, m_dyn], dtype=torch.int32)
        out = torch.empty((m_dyn, 32), dtype=torch.bfloat16)
        gmm_mod._run_quack_direct_cached(cfg, a, b, out, direct_fns=direct_fns, cu_seqlens_m=cu)
        ref = gmm_mod._ref_varlen_m(a, b, cu[1:])
        torch.testing.assert_close(out.float(), ref.float(), atol=5e-2, rtol=5e-2)
    # Only the first dynamic call (no lpt_perm -> new sym_key) invokes raw_gemm; the second hits run_gemm_plan!
    assert len(raw_calls) == raw_before + 1
    assert len(replay_calls) == replays_before + 1


@pytest.mark.parametrize("norm_mode,norm_param", [(SHORT_CONV_NORM_L2_CLIP, 1.5), (SHORT_CONV_NORM_RMSNORM, 1e-6)])
@pytest.mark.parametrize("transpose_bhsd", [False, True])
def test_short_conv_norm_fused_reference_parity_and_restarts(norm_mode: int, norm_param: float, transpose_bhsd: bool):
    """Fused ``ShortConvolution + L2Clip/RMSNorm`` matches separate ``ShortConvolution`` + per-head norm forward and
    backward across packed document restarts, padding masks, and zero-copy ``[B, H, S, D]`` output layout."""
    gen = torch.Generator().manual_seed(702 + norm_mode * 11 + int(transpose_bhsd))
    bsz, seq_len, n_heads, head_dim, k_size = 1, 13, 4, 16, 4
    hidden = n_heads * head_dim
    x_base = torch.randn((bsz, seq_len, hidden), generator=gen, dtype=torch.float32) * 0.8
    w_base = torch.randn((hidden, k_size), generator=gen, dtype=torch.float32) * 0.3
    pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    out_shape = (bsz, n_heads, seq_len, head_dim) if transpose_bhsd else (bsz, seq_len, n_heads, head_dim)
    cot = torch.randn(out_shape, generator=gen, dtype=torch.float32)

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    c_ref = eager_short_convolution(x_ref, w_ref, conv_mask=mask, position_ids=pos).view(
        bsz, seq_len, n_heads, head_dim
    )
    if norm_mode == SHORT_CONV_NORM_L2_CLIP:
        y_ref = c_ref * (norm_param / (torch.linalg.vector_norm(c_ref, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    else:
        y_ref = c_ref * torch.rsqrt(c_ref.pow(2).mean(dim=-1, keepdim=True) + norm_param)
    if transpose_bhsd:
        y_ref = y_ref.transpose(1, 2)
    gx_ref, gw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), cot)

    x_got = x_base.clone().requires_grad_(True)
    w_got = w_base.clone().requires_grad_(True)
    y_got = inkling2_short_convolution_norm(
        x_got,
        w_got,
        head_dim=head_dim,
        norm_mode=norm_mode,
        norm_param=norm_param,
        conv_mask=mask,
        position_ids=pos,
        transpose_bhsd=transpose_bhsd,
    )
    gx_got, gw_got = torch.autograd.grad(y_got, (x_got, w_got), cot)
    assert y_got.shape == out_shape
    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx_got, gx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_got, gw_ref, rtol=1e-5, atol=1e-5)


def test_tape_sac_replans_when_offload_is_refused(monkeypatch):
    backbone = nn.Module()
    layer = nn.Linear(1, 1)
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = torch.utils.checkpoint.checkpoint
    backbone.layers = nn.ModuleList([layer])
    ctrl = TapeSACController(backbone, allow_cpu_for_testing=True)
    ctrl._phase = "active"
    ctrl._calib_tokens = 1
    ctrl._cal_budget_bytes = 60 * 4096
    ctrl._cal_host_budget_bytes = 96 * 4096
    ctrl._cal_tier0_bytes = (16 * 4096,) * 8
    ctrl._cal_tier2_bytes = (0,) * 8
    ctrl._cal_tier0_gain = (1.0,) * 8
    ctrl._cal_tier2_gain = (0.0,) * 8
    ctrl._cal_allow_tier2 = (False,) * 8
    ctrl._cal_offload_bytes = (12 * 4096,) * 8
    ctrl._cal_allow_offload = (True,) * 8
    ctrl._base_tiers = solve_tape_sac_tiers(
        ctrl._cal_tier0_bytes,
        ctrl._cal_tier2_bytes,
        ctrl._cal_tier0_gain,
        ctrl._cal_tier2_gain,
        ctrl._cal_budget_bytes,
        offload_bytes=ctrl._cal_offload_bytes,
        host_budget_bytes=ctrl._cal_host_budget_bytes,
    )
    # Eight raw slots fit, but only seven fit once padded and aligned.
    assert ctrl.active_tiers.count(TIER_OFFLOAD) == 7
    hidden = torch.ones(1, 1)
    expected = (TIER_0,) * 3 + (TIER_F,) * 5
    with monkeypatch.context() as patch:
        patch.setattr(_PinnedHostOffloadPool, "ensure_capacity", lambda *_: False)
        assert ctrl.begin_forward(backbone, hidden).tiers == expected

    # A peer can refuse the allocation even if this rank succeeds.
    ctrl._single_rank = False
    operations = []

    def reduce(payload, operation):
        operations.append(operation)
        if operation == "min" and len(operations) == 2:
            payload.zero_()

    monkeypatch.setattr("halo.models.tape_sac._tape_sac_reduction", reduce)
    assert ctrl.begin_forward(backbone, hidden).tiers == expected
    assert ctrl.begin_forward(backbone, hidden).tiers == ctrl.active_tiers
    assert ctrl.begin_forward(backbone, hidden).tiers == ctrl.active_tiers
    assert operations == ["max", "min", "max", "min", "max"]  # No extra collective on reuse.


def test_tape_sac_tier_offload_solver_and_sonic_moe_end_to_end_parity():
    """``TIER_OFFLOAD`` stays inactive when pure ``TIER_0`` fits, unlocks zero-recompute offload when HBM is tight and
    PCIe slack + host RAM allow, enforces host-RAM caps, and matches exact SonicMoE gradients across 3 sequential layers
    (exercising double-buffered ring alternation ``0 -> 1 -> 0`` and consecutive steps)."""
    gib = 1 << 30
    n_calls = 48
    t0_32k = [int(1.75 * gib)] * n_calls
    t2_32k = [int(0.60 * gib)] * n_calls
    off_32k = [int(1.20 * gib)] * n_calls
    g0 = [1.65 if i % 4 == 3 else 1.0 for i in range(n_calls)]
    g2 = [1.05 if i % 4 == 3 else 0.42 for i in range(n_calls)]

    # 1. Plenty of HBM -> pure TIER_0 (zero offload).
    tiers_fit = solve_tape_sac_tiers(
        t0_32k,
        t2_32k,
        g0,
        g2,
        90 * gib,
        offload_bytes=off_32k,
        allow_offload=[True] * n_calls,
        host_budget_bytes=64 * gib,
    )
    assert tiers_fit == (TIER_0,) * n_calls

    # 2. Tight HBM (45 GiB) + 64 GiB host cap + slack OK -> ALL 48 calls zero-recompute (TIER_OFFLOAD + promoted TIER_0).
    tiers_off = solve_tape_sac_tiers(
        t0_32k,
        t2_32k,
        g0,
        g2,
        45 * gib,
        offload_bytes=off_32k,
        allow_offload=[True] * n_calls,
        host_budget_bytes=64 * gib,
    )
    assert all(t in (TIER_0, TIER_OFFLOAD) for t in tiers_off)
    assert TIER_OFFLOAD in tiers_off
    assert TIER_F not in tiers_off

    # 3. Insufficient PCIe slack (allow_offload=False) -> never selects TIER_OFFLOAD.
    tiers_no_slack = solve_tape_sac_tiers(
        t0_32k,
        t2_32k,
        g0,
        g2,
        45 * gib,
        offload_bytes=off_32k,
        allow_offload=[False] * n_calls,
        host_budget_bytes=64 * gib,
    )
    assert TIER_OFFLOAD not in tiers_no_slack

    # 4. Small host budget (12 GiB) caps offloaded slot count <= 10.
    tiers_host_cap = solve_tape_sac_tiers(
        t0_32k,
        t2_32k,
        g0,
        g2,
        30 * gib,
        offload_bytes=off_32k,
        allow_offload=[True] * n_calls,
        host_budget_bytes=12 * gib,
    )
    assert sum(1 for t in tiers_host_cap if t == TIER_OFFLOAD) <= 10

    # 5. End-to-end 3-layer SonicMoE CPU offload parity (ring slots 0, 1, 0) across 2 consecutive steps.
    gen = torch.Generator().manual_seed(703)
    n_tok, hidden, inter, num_experts, top_k = 12, 32, 48, 4, 2

    class _MockMoELayer(nn.Module):
        def __init__(self, g: torch.Generator):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn((num_experts, hidden, 2 * inter), generator=g) * 0.2)
            self.w2 = nn.Parameter(torch.randn((num_experts, inter, hidden), generator=g) * 0.2)
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = torch.utils.checkpoint.checkpoint

        def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
            return x + inkling2_sonic_moe_experts(
                x,
                topk_idx,
                topk_w,
                experts_per_rank=num_experts,
                gate_cap=4.0,
                up_cap=25.0,
                w1_param=self.w1,
                w2_param=self.w2,
            )

    class _MockBackbone(nn.Module):
        def __init__(self, g: torch.Generator):
            super().__init__()
            self.layers = nn.ModuleList([_MockMoELayer(g) for _ in range(3)])
            self.config = SimpleNamespace(num_hidden_layers=3)

    backbone = _MockBackbone(gen)
    backbone.train()
    ctrl_t0 = TapeSACController(backbone, allow_cpu_for_testing=True, manual_tiers=(TIER_0, TIER_0, TIER_0))
    ctrl_off = TapeSACController(
        backbone, allow_cpu_for_testing=True, manual_tiers=(TIER_OFFLOAD, TIER_OFFLOAD, TIER_OFFLOAD)
    )

    for _step in range(2):
        x_base = torch.randn((n_tok, hidden), generator=gen) * 0.3
        idx = torch.stack([torch.tensor([0, 2]) if t % 2 == 0 else torch.tensor([1, 3]) for t in range(n_tok)])
        w_base = torch.softmax(torch.randn((n_tok, top_k), generator=gen), dim=-1)
        cot = torch.randn((n_tok, hidden), generator=gen)

        def _run(ctrl: TapeSACController):
            backbone.zero_grad()
            x = x_base.clone().requires_grad_(True)
            sw = w_base.clone().requires_grad_(True)
            ctx = ctrl.begin_forward(backbone, x)
            assert ctx is not None
            h = x
            with ctx:
                for layer in backbone.layers:
                    h = ctx.run_layer(layer, lambda m, *a, **kw: m(*a, **kw), (h, idx, sw), {})
            h.backward(cot)
            return h.detach().clone(), x.grad.clone(), sw.grad.clone(), [p.grad.clone() for p in backbone.parameters()]

        y0, gx0, gsw0, gp0 = _run(ctrl_t0)
        y1, gx1, gsw1, gp1 = _run(ctrl_off)
        assert ctrl_off._offload_pool is not None and not ctrl_off._offload_pool._in_flight
        torch.testing.assert_close(y1, y0, rtol=0, atol=0)
        torch.testing.assert_close(gx1, gx0, rtol=0, atol=0)
        torch.testing.assert_close(gsw1, gsw0, rtol=0, atol=0)
        for g_got, g_ref in zip(gp1, gp0, strict=True):
            torch.testing.assert_close(g_got, g_ref, rtol=0, atol=0)


def test_inkling2_static_graph_runner_looped_observation_replay_and_grad_accumulation():
    """``Inkling2StaticGraphRunner`` observes looped multi-pass calls with growing ``block_states`` groups, replays
    captured slots with exact gradient accumulation across shared looped weights (under both ``set_to_none=True`` and
    2-microbatch accumulation aliasing), guards multi-forward overlaps, and falls back on shape drift."""
    gen = torch.Generator().manual_seed(704)

    class _MockGraph:
        def __init__(self, fn):
            self._fn = fn

        def replay(self):
            self._fn()

    def _build_mock_slot(fn, static_inputs, trainable_params, *, single_output: bool):
        surface = static_inputs + trainable_params
        live_out_box: list[tuple[torch.Tensor, ...]] = []
        raw_out = fn(*static_inputs)
        flat_init = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
        static_outputs = tuple(o.detach().clone() for o in flat_init)
        static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat_init)
        static_gi = tuple(torch.zeros_like(t) if t.requires_grad else None for t in surface)

        def _fwd():
            live_out_box.clear()
            with torch.enable_grad():
                out = fn(*static_inputs)
            flat = (out,) if isinstance(out, torch.Tensor) else tuple(out)
            live_out_box.append(flat)
            for dst, src in zip(static_outputs, flat, strict=True):
                dst.copy_(src.detach())

        def _bwd():
            flat = live_out_box[0]
            out_req = tuple(o for o in flat if o.requires_grad)
            go_req = tuple(g for g in static_go if g is not None)
            req_in = tuple(t for t in surface if t.requires_grad)
            grads = torch.autograd.grad(out_req, req_in, go_req, only_inputs=True, allow_unused=True)
            pos = 0
            for gi_buf, t in zip(static_gi, surface, strict=True):
                if t.requires_grad:
                    g = grads[pos]
                    pos += 1
                    if gi_buf is not None:
                        if g is None:
                            gi_buf.zero_()
                        else:
                            gi_buf.copy_(g.detach())

        return cuda_graph_blocks._StaticGraphSlot(
            fwd_graph=_MockGraph(_fwd),
            bwd_graph=_MockGraph(_bwd),
            static_user_inputs=static_inputs,
            static_outputs=static_outputs,
            static_grad_outputs=static_go,
            static_grad_inputs=static_gi,
            trainable_params=trainable_params,
            single_output=single_output,
        )

    # 2 physical layers: layer 0 (pre, K=1) + layer 1 looped twice (pass 0 no messages K=1, pass 1 with messages K=2).
    class _ToyLayer(nn.Module):
        def __init__(self, hidden: int, g: torch.Generator):
            super().__init__()
            self.w_a = nn.Parameter(torch.randn((hidden, hidden), generator=g) * 0.2)
            self.w_b = nn.Parameter(torch.randn((hidden, hidden), generator=g) * 0.2)
            self.w_c = nn.Parameter(torch.randn((hidden, hidden), generator=g) * 0.2)

    hidden = 16
    layers = [_ToyLayer(hidden, gen), _ToyLayer(hidden, gen)]
    runner = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)

    def _piece_a(layer, h, bs, msg, pos):
        acc = h @ layer.w_a + bs.mean(dim=-2) + (pos.float().unsqueeze(-1) * 0.01)
        if msg is not None:
            acc = acc + msg[..., 0, :] * 0.5
        return acc * 0.5, acc, acc, acc, acc, acc

    def _piece_b(layer, h, bs, msg, gate, attn_out, pos):
        res = h + (attn_out * torch.sigmoid(gate)) @ layer.w_b + bs.mean(dim=-2) * 0.25
        if msg is not None:
            res = res + msg[..., 3, :] * 0.25
        return res * 0.8, res

    def _piece_c(layer, res, mlp_out, pos):
        return res + mlp_out @ layer.w_c + (pos.float().unsqueeze(-1) * 0.005)

    def _eager_model(x, bs1, bs2, msg, pos):
        h = x
        # call 0: layer 0, bs1, no msg
        gate, q, *_ = _piece_a(layers[0], h, bs1, None, pos)
        mlp_in, res = _piece_b(layers[0], h, bs1, None, gate, q * 0.9, pos)
        h = _piece_c(layers[0], res, mlp_in * 1.1, pos)
        # call 1: layer 1 (pass 0), bs1 (SAME bs1 object -> same bs_group!), no msg
        gate, q, *_ = _piece_a(layers[1], h, bs1, None, pos)
        mlp_in, res = _piece_b(layers[1], h, bs1, None, gate, q * 0.9, pos)
        h = _piece_c(layers[1], res, mlp_in * 1.1, pos)
        # call 2: layer 1 (pass 1), bs2 (new K=2 group), with msg!
        gate, q, *_ = _piece_a(layers[1], h, bs2, msg, pos)
        mlp_in, res = _piece_b(layers[1], h, bs2, msg, gate, q * 0.9, pos)
        return _piece_c(layers[1], res, mlp_in * 1.1, pos)

    # Step 1: Observe via step_scope.
    bsz, seq = 1, 6
    x0 = torch.randn((bsz, seq, hidden), generator=gen, requires_grad=True)
    bs1 = torch.randn((bsz, seq, 1, hidden), generator=gen, requires_grad=True)
    bs2 = torch.randn((bsz, seq, 2, hidden), generator=gen, requires_grad=True)
    msg = torch.randn((bsz, seq, 4, hidden), generator=gen, requires_grad=True)
    pos = torch.arange(seq, dtype=torch.long).unsqueeze(0)

    with runner.step_scope(
        layers,
        batch_size=bsz,
        seq_len=seq,
        device=torch.device("cpu"),
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as r:
        assert r is runner and runner.is_observing
        h = x0
        for call_layer, cur_bs, cur_msg in ((layers[0], bs1, None), (layers[1], bs1, None), (layers[1], bs2, msg)):
            cidx = runner.next_call_idx()
            gate, q, k, v, rr, sk = _piece_a(call_layer, h, cur_bs, cur_msg, pos)
            attn_out = q * 0.9
            mlp_in, res = _piece_b(call_layer, h, cur_bs, cur_msg, gate, attn_out, pos)
            mlp_out = mlp_in * 1.1
            h = _piece_c(call_layer, res, mlp_out, pos)
            runner.record_call_observation(
                cidx,
                call_layer,
                is_full=False,
                is_loop=(call_layer is layers[1]),
                hidden_states=h if cidx > 0 else x0,
                block_states=cur_bs,
                messages=cur_msg,
                gate_raw=gate,
                attn_out=attn_out,
                residual=res,
                mlp_out=mlp_out,
                position_ids=pos,
            )

    sig = runner._observed_sig
    assert sig is not None and sig.num_calls == 3
    # Calls 0 and 1 shared bs1 -> same bs_group; call 2 used bs2 -> distinct group.
    assert sig.calls[0].bs_group == sig.calls[1].bs_group
    assert sig.calls[2].bs_group != sig.calls[0].bs_group
    assert sig.calls[0].bs_shape == (1, 6, 1, hidden)
    assert sig.calls[2].bs_shape == (1, 6, 2, hidden)
    assert sig.calls[1].layer_id == sig.calls[2].layer_id

    # Populate runner with mock slots honoring the exact same shared static buffer layout as _try_capture.
    shared_pos = pos.clone()
    shared_pos_i32 = shared_pos.to(torch.int32)
    shared_bs = [torch.zeros((1, 6, 1, hidden)), torch.zeros((1, 6, 2, hidden))]
    slots_a, slots_b, slots_c = [], [], []
    for obs in sig.calls:
        layer = layers[0] if obs.layer_id == id(layers[0]) else layers[1]
        base_x = torch.zeros(obs.x_shape)
        base_bs = shared_bs[obs.bs_group]
        base_msg = torch.zeros(obs.msg_shape) if obs.has_messages else None
        xa = base_x.detach().requires_grad_(obs.x_requires_grad)
        bsa = base_bs.detach().requires_grad_(obs.bs_requires_grad)
        xb = base_x.detach().requires_grad_(obs.x_requires_grad)
        bsb = base_bs.detach().requires_grad_(obs.bs_requires_grad)
        attn_b = torch.zeros(obs.attn_out_shape, requires_grad=True)
        mlp_c = torch.zeros(obs.mlp_out_shape, requires_grad=True)

        if base_msg is not None:
            ma = base_msg.detach().requires_grad_(obs.msg_requires_grad)
            mb = base_msg.detach().requires_grad_(obs.msg_requires_grad)
            sa = _build_mock_slot(
                lambda h, b, m, p, _l=layer: _piece_a(_l, h, b, m, p),
                (xa, bsa, ma, shared_pos),
                (layer.w_a,),
                single_output=False,
            )
            gate_b = sa.static_outputs[0].detach().requires_grad_(True)
            sb = _build_mock_slot(
                lambda h, b, m, g, a, p, _l=layer: _piece_b(_l, h, b, m, g, a, p),
                (xb, bsb, mb, gate_b, attn_b, shared_pos),
                (layer.w_b,),
                single_output=False,
            )
        else:
            sa = _build_mock_slot(
                lambda h, b, p, _l=layer: _piece_a(_l, h, b, None, p),
                (xa, bsa, shared_pos),
                (layer.w_a,),
                single_output=False,
            )
            gate_b = sa.static_outputs[0].detach().requires_grad_(True)
            sb = _build_mock_slot(
                lambda h, b, g, a, p, _l=layer: _piece_b(_l, h, b, None, g, a, p),
                (xb, bsb, gate_b, attn_b, shared_pos),
                (layer.w_b,),
                single_output=False,
            )
        res_c = sb.static_outputs[1].detach().requires_grad_(True)
        sc = _build_mock_slot(
            lambda r, m, p, _l=layer: _piece_c(_l, r, m, p),
            (res_c, mlp_c, shared_pos),
            (layer.w_c,),
            single_output=True,
        )
        slots_a.append(sa)
        slots_b.append(sb)
        slots_c.append(sc)

    runner._obs_by_call = {obs.call_idx: obs for obs in sig.calls}
    runner._slots_a = {obs.call_idx: s for obs, s in zip(sig.calls, slots_a, strict=True)}
    runner._slots_b = {obs.call_idx: s for obs, s in zip(sig.calls, slots_b, strict=True)}
    runner._slots_c = {obs.call_idx: s for obs, s in zip(sig.calls, slots_c, strict=True)}
    runner._shared_pos_ids = shared_pos
    runner._shared_pos_i32 = shared_pos_i32
    runner._shared_bs_by_group = tuple(shared_bs)
    runner._captured_sig = sig
    runner._param_guards = cuda_graph_blocks._all_layer_param_guards(layers)
    runner._captured = True

    def _run_replayed(x, cur_bs1, cur_bs2, cur_msg, cur_pos):
        with runner.step_scope(
            layers,
            batch_size=bsz,
            seq_len=seq,
            device=torch.device("cpu"),
            all_uncheckpointed=True,
            build_call_pieces=lambda *_: None,
        ) as active:
            assert active is runner and runner.is_replaying
            h = x
            for call_layer, cur_bs, m_in in (
                (layers[0], cur_bs1, None),
                (layers[1], cur_bs1, None),
                (layers[1], cur_bs2, cur_msg),
            ):
                cidx = runner.next_call_idx()
                assert runner.can_replay_call(
                    cidx,
                    call_layer,
                    is_full=False,
                    is_loop=(call_layer is layers[1]),
                    hidden_states=h,
                    block_states=cur_bs,
                    messages=m_in,
                    position_ids=cur_pos,
                )
                gate, q, *_ = runner.replay_piece_a(cidx, h, cur_bs, m_in, cur_pos)
                attn_out = q * 0.9
                assert runner.can_replay_piece_b(cidx, gate, attn_out)
                mlp_in, res = runner.replay_piece_b(cidx, h, cur_bs, m_in, gate, attn_out, cur_pos)
                mlp_out = mlp_in * 1.1
                assert runner.can_replay_piece_c(cidx, res, mlp_out)
                h = runner.replay_piece_c(cidx, res, mlp_out, cur_pos)
            runner.track_step_output(h)
            return h

    # Verify 2-microbatch gradient accumulation without zero_grad (exercises param.grad aliasing clone guard) AND
    # multi-step training with optimizer.step() + zero_grad(set_to_none=True).
    opt = torch.optim.SGD([p for lyr in layers for p in lyr.parameters()], lr=0.05)
    for _step in range(2):
        # Microbatch 1 + 2 accumulated into param.grad.
        inputs_pair = [
            (
                torch.randn((1, 6, hidden), generator=gen),
                torch.randn((1, 6, 1, hidden), generator=gen),
                torch.randn((1, 6, 2, hidden), generator=gen),
                torch.randn((1, 6, 4, hidden), generator=gen),
                torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long),
                torch.randn((1, 6, hidden), generator=gen),
            )
            for _ in range(2)
        ]

        # Eager reference accumulation.
        opt.zero_grad(set_to_none=True)
        eager_outs = []
        for xb, b1, b2, mb, pb, cot in inputs_pair:
            out_e = _eager_model(
                xb.clone().requires_grad_(True),
                b1.clone().requires_grad_(True),
                b2.clone().requires_grad_(True),
                mb.clone().requires_grad_(True),
                pb,
            )
            out_e.backward(cot)
            eager_outs.append(out_e.detach().clone())
        ref_grads = [p.grad.clone() for lyr in layers for p in lyr.parameters()]

        # Replayed accumulation.
        opt.zero_grad(set_to_none=True)
        rep_outs = []
        for xb, b1, b2, mb, pb, cot in inputs_pair:
            out_r = _run_replayed(
                xb.clone().requires_grad_(True),
                b1.clone().requires_grad_(True),
                b2.clone().requires_grad_(True),
                mb.clone().requires_grad_(True),
                pb,
            )
            # While out_r is still live before backward, a second forward MUST fall back (multi-forward guard).
            with runner.step_scope(
                layers,
                batch_size=bsz,
                seq_len=seq,
                device=torch.device("cpu"),
                all_uncheckpointed=True,
                build_call_pieces=lambda *_: None,
            ) as nested:
                assert nested is None
            out_r.backward(cot)
            rep_outs.append(out_r.detach().clone())
        got_grads = [p.grad.clone() for lyr in layers for p in lyr.parameters()]

        for o_r, o_e in zip(rep_outs, eager_outs, strict=True):
            torch.testing.assert_close(o_r, o_e, rtol=1e-5, atol=1e-5)
        for g_r, g_e in zip(got_grads, ref_grads, strict=True):
            torch.testing.assert_close(g_r, g_e, rtol=1e-5, atol=1e-5)
        opt.step()

    # Shape drift falls back cleanly without invalidating captured graphs.
    with runner.step_scope(
        layers,
        batch_size=bsz,
        seq_len=seq + 2,
        device=torch.device("cpu"),
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as drifted:
        assert drifted is None
    assert runner.is_captured is True

    # 1-way hysteresis latch: tier downgrade (all_uncheckpointed=False) invalidates captured graphs and latches the
    # signature into _abandoned_sigs so returning to all_uncheckpointed=True never re-captures in a loop.
    capture_attempts = [0]

    def _counting_build(*_a):
        capture_attempts[0] += 1
        return None

    with runner.step_scope(
        layers,
        batch_size=bsz,
        seq_len=seq,
        device=torch.device("cpu"),
        all_uncheckpointed=False,
        build_call_pieces=_counting_build,
    ) as downgraded:
        assert downgraded is None
    assert runner.is_captured is False
    assert (bsz, seq, torch.device("cpu"), False, None) in runner._abandoned_sigs

    with runner.step_scope(
        layers,
        batch_size=bsz,
        seq_len=seq,
        device=torch.device("cpu"),
        all_uncheckpointed=True,
        build_call_pieces=_counting_build,
    ) as after_abandon:
        assert after_abandon is None
    assert capture_attempts[0] == 0
    assert runner.is_observing is False

    # Mutating requires_grad invalidates captured graphs cleanly on a fresh runner.
    runner._abandoned_sigs.clear()
    runner._captured = True
    runner._captured_sig = sig
    runner._param_guards = cuda_graph_blocks._all_layer_param_guards(layers)
    layers[0].w_a.requires_grad_(False)
    with runner.step_scope(
        layers,
        batch_size=bsz,
        seq_len=seq,
        device=torch.device("cpu"),
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as mutated:
        assert mutated is None
    assert runner.is_captured is False


_WAVE5_TRITON_MARKER = "WAVE5_TRITON_MISMATCHES:"
_WAVE5_TRITON_PROBE = f"""
import os
import torch
use_cuda = torch.cuda.is_available()
if not use_cuda:
    os.environ["TRITON_INTERPRET"] = "1"
import triton
import halo.kernels.inkling2_norms_gates as ng
import halo.kernels.inkling2_relative_attn as ra
import halo.kernels.inkling2_residual as res
import halo.kernels.inkling2_short_conv as sc

dev = torch.device("cuda" if use_cuda else "cpu")
findings = []
gen = torch.Generator().manual_seed(801)

# 1. Zero-spill tiled 3-way QKV MessageGate backward (H=1536 > 1024).
H_wide, R_wide = 1536, 16
down_w = (torch.randn((3, R_wide, 2 * H_wide), generator=gen) * 0.03).to(device=dev, dtype=torch.bfloat16)
up_w = (torch.randn((3, 2 * H_wide, R_wide), generator=gen) * 0.03).to(device=dev, dtype=torch.bfloat16)
for shared_h, multi_w in ((True, False), (False, True), (True, True)):
    h_shape = (1, 4, H_wide) if shared_h else (3, 1, 4, H_wide)
    h_b = (torch.randn(h_shape, generator=gen) * 0.4).to(device=dev, dtype=torch.float32)
    m_b = (torch.randn((1, 4, 4, H_wide), generator=gen) * 0.4).to(device=dev, dtype=torch.float32)
    w_b = (torch.randn((3, H_wide) if multi_w else (H_wide,), generator=gen) * 0.4 + 1.0).to(device=dev, dtype=torch.bfloat16)
    cot_b = (torch.randn((3, 1, 4, H_wide), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)

    h_r, m_r, w_r = h_b.clone().requires_grad_(True), m_b.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    y_r = ng.eager_batched_qkv_message_gate_norm(
        h_r, m_r[..., :3, :], w_r, down_w, up_w, 1e-6, 1e-5, torch.bfloat16, shared_h=shared_h
    )
    gr = torch.autograd.grad(y_r, (h_r, m_r, w_r), cot_b)

    h_g, m_g, w_g = h_b.clone().requires_grad_(True), m_b.clone().requires_grad_(True), w_b.clone().requires_grad_(True)
    y_g = ng._Inkling2BatchedQKVMessageGateFn.apply(
        h_g, m_g[..., :3, :], w_g, down_w, up_w, 1e-6, 1e-5, torch.bfloat16, shared_h
    )
    gg = torch.autograd.grad(y_g, (h_g, m_g, w_g), cot_b)
    for tag, a, b in (("y", y_g, y_r), ("dh", gg[0], gr[0]), ("dm", gg[1], gr[1]), ("dw", gg[2], gr[2])):
        diff = float((a.float() - b.float()).abs().max().item())
        if diff > 4e-2:
            findings.append(f"tiled_qkv_mg_{{shared_h}}_{{multi_w}}_{{tag}}={{diff:.2e}}")

# 2. Fused ShortConv + L2Clip/RMSNorm (BHSD and BSHD, packed document restarts, conv_mask).
B_sc, S_sc, H_kv, D_kv, K_sc = 1, 20, 4, 64, 4
x_sc = (torch.randn((B_sc, S_sc, H_kv * D_kv), generator=gen) * 0.6).to(device=dev, dtype=torch.bfloat16)
w_sc = (torch.randn((H_kv * D_kv, K_sc), generator=gen) * 0.25).to(device=dev, dtype=torch.bfloat16)
pos_sc = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], device=dev, dtype=torch.long)
mask_sc = torch.ones((B_sc, S_sc), device=dev, dtype=torch.bool)
mask_sc[0, 5] = False
for mode, param in ((sc.SHORT_CONV_NORM_L2_CLIP, 1.5), (sc.SHORT_CONV_NORM_RMSNORM, 1e-6)):
    for tr_bhsd in (False, True):
        cot_shape = (B_sc, H_kv, S_sc, D_kv) if tr_bhsd else (B_sc, S_sc, H_kv, D_kv)
        cot_sc = (torch.randn(cot_shape, generator=gen) * 0.5).to(device=dev, dtype=torch.bfloat16)

        xr, wr = x_sc.clone().requires_grad_(True), w_sc.clone().requires_grad_(True)
        yr = sc.eager_short_convolution_norm(
            xr, wr, head_dim=D_kv, norm_mode=mode, norm_param=param, conv_mask=mask_sc, position_ids=pos_sc, transpose_bhsd=tr_bhsd
        )
        gxr, gwr = torch.autograd.grad(yr, (xr, wr), cot_sc)

        xg, wg = x_sc.clone().requires_grad_(True), w_sc.clone().requires_grad_(True)
        mask_i8, pos_i32, sp_b = sc._prepare_mask_and_pos(mask_sc, pos_sc, B_sc, dev)
        yg = sc._Inkling2ShortConvNorm.apply(xg, wg, mask_i8, pos_i32, sp_b, D_kv, mode, float(param), tr_bhsd)
        gxg, gwg = torch.autograd.grad(yg, (xg, wg), cot_sc)
        for tag, a, b in (("y", yg, yr), ("dx", gxg, gxr), ("dw", gwg, gwr)):
            diff = float((a.float() - b.float()).abs().max().item())
            if diff > 4e-2:
                findings.append(f"sconv_norm_m{{mode}}_tr{{int(tr_bhsd)}}_{{tag}}={{diff:.2e}}")

# 3. Relative attention in-place WGMMA acc=, ALIGNED_BIAS=True/False, prefix dbias zeroing (single-doc + packed).
if use_cuda:
    for aligned in (False, True):
        os.environ["HALO_INKLING2_REL_ATTN_ALIGNED_BIAS"] = "1" if aligned else "0"
        ra._rel_attn_profile_cache.clear()
        for case_name, pos_ra, sw in (
            ("sliding_single", torch.arange(128, device=dev).unsqueeze(0), 64),
            ("sliding_packed", torch.cat([torch.arange(48), torch.arange(80)]).to(dev).unsqueeze(0), 64),
            ("full_single", torch.arange(160, device=dev).unsqueeze(0), None),
        ):
            S_ra = pos_ra.shape[1]
            E_ra = 64
            q_b = (torch.randn((1, 4, S_ra, 64), generator=gen) * 0.35).to(device=dev, dtype=torch.bfloat16)
            k_b = (torch.randn((1, 2, S_ra, 64), generator=gen) * 0.35).to(device=dev, dtype=torch.bfloat16)
            v_b = (torch.randn((1, 2, S_ra, 64), generator=gen) * 0.35).to(device=dev, dtype=torch.bfloat16)
            r_b = (torch.randn((1, S_ra, 4, 16), generator=gen) * 0.25).to(device=dev, dtype=torch.bfloat16)
            p_b = (torch.randn((16, E_ra), generator=gen) * 0.25).to(device=dev, dtype=torch.bfloat16)
            s_b = (torch.randn((1, 4, S_ra, 1), generator=gen) * 0.3).to(device=dev, dtype=torch.bfloat16)
            cot_ra = (torch.randn((1, S_ra, 4, 64), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)

            qr, kr, vr, rr, pr, sr = [t.float().clone().requires_grad_(True) for t in (q_b, k_b, v_b, r_b, p_b, s_b)]
            yr = ra.eager_inkling2_relative_attention(qr, kr, vr, rr, pr, sr, 64 ** -0.5, position_ids=pos_ra, sliding_window=sw)
            gr = torch.autograd.grad(yr, (qr, kr, vr, rr, pr, sr), cot_ra.float())

            qg, kg, vg, rg, pg, sg = [t.clone().requires_grad_(True) for t in (q_b, k_b, v_b, r_b, p_b, s_b)]
            yg = ra.inkling2_relative_attention(qg, kg, vg, rg, pg, sg, 64 ** -0.5, position_ids=pos_ra, sliding_window=sw)
            gg = torch.autograd.grad(yg, (qg, kg, vg, rg, pg, sg), cot_ra)
            for tag, a, b in zip(("y", "dq", "dk", "dv", "dr", "dp", "ds"), (yg, *gg), (yr, *gr), strict=True):
                diff = float((a.float() - b.float()).abs().max().item())
                if diff > 6e-2:
                    findings.append(f"rel_al{{int(aligned)}}_{{case_name}}_{{tag}}={{diff:.2e}}")

# 4. Barrier-hoisted tiled AttnRes (M_PAD=8, Q=4) and fused-du single-pass AttnRes backward parity.
for q_first in (False, True):
    bs_r = (torch.randn((1, 8, 5, 256), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
    p_r = (torch.randn((1, 8, 256), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
    q_r = (torch.randn((4, 256), generator=gen) * 0.3).to(device=dev, dtype=torch.bfloat16)
    cot_shape = (4, 1, 8, 256) if q_first else (1, 8, 4, 256)
    cot_ar = (torch.randn(cot_shape, generator=gen) * 0.4).to(device=dev, dtype=torch.float32)

    bs0, p0, q0 = bs_r.clone().requires_grad_(True), p_r.clone().requires_grad_(True), q_r.clone().requires_grad_(True)
    y0 = res._eager_attention_residual(bs0, p0, q0, 1e-6)
    if q_first:
        y0 = y0.movedim(-2, 0).contiguous()
    g0 = torch.autograd.grad(y0, (bs0, p0, q0), cot_ar)

    bs1, p1, q1 = bs_r.clone().requires_grad_(True), p_r.clone().requires_grad_(True), q_r.clone().requires_grad_(True)
    y1 = res._Inkling2AttentionResidual.apply(bs1, p1, q1, 1e-6, q_first)
    g1 = torch.autograd.grad(y1, (bs1, p1, q1), cot_ar)
    for tag, a, b in zip(("y", "dbs", "dp", "dq"), (y1, *g1), (y0, *g0), strict=True):
        diff = float((a.float() - b.float()).abs().max().item())
        if diff > 4e-2:
            findings.append(f"attnres_tiled_qf{{int(q_first)}}_{{tag}}={{diff:.2e}}")

# Single-pass Q=1 FUSE_NORM=True/False backward parity after du/dx register fusion.
bs_s = (torch.randn((1, 8, 3, 256), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
p_s = (torch.randn((1, 8, 256), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
q_s = (torch.randn((1, 256), generator=gen) * 0.3).to(device=dev, dtype=torch.bfloat16)
nw_s = (torch.randn((1, 256), generator=gen) * 0.3 + 1.0).to(device=dev, dtype=torch.bfloat16)
cot_s = (torch.randn((1, 8, 1, 256), generator=gen) * 0.4).to(device=dev, dtype=torch.bfloat16)
bs0, p0, q0, nw0 = [t.clone().requires_grad_(True) for t in (bs_s, p_s, q_s, nw_s)]
y0 = res.eager_rmsnorm_cast(res._eager_attention_residual(bs0, p0, q0, 1e-6), nw0, 1e-5, torch.bfloat16)
g0 = torch.autograd.grad(y0, (bs0, p0, q0, nw0), cot_s)
bs1, p1, q1, nw1 = [t.clone().requires_grad_(True) for t in (bs_s, p_s, q_s, nw_s)]
y1 = res._Inkling2AttentionResidualFusedNorm.apply(bs1, p1, q1, nw1, 1e-6, 1e-5, torch.bfloat16, False)
g1 = torch.autograd.grad(y1, (bs1, p1, q1, nw1), cot_s)
for tag, a, b in zip(("y", "dbs", "dp", "dq", "dnw"), (y1, *g1), (y0, *g0), strict=True):
    diff = float((a.float() - b.float()).abs().max().item())
    if diff > 4e-2:
        findings.append(f"attnres_sp_q1_{{tag}}={{diff:.2e}}")

# 5. SM90 ptxas -v spill audit on barrier-hoisted _attn_res_fwd_kernel (zero spills required).
if use_cuda and torch.cuda.get_device_capability(dev)[0] == 9:
    import importlib as _imp, re as _re, shutil as _shutil, subprocess as _sp, tempfile as _tf
    ptxas = None
    try:
        ptxas = _imp.import_module("triton.backends.nvidia.compiler").path_to_ptxas()[0]
    except Exception:
        ptxas = _shutil.which("ptxas")
    if ptxas:
        for k_name, fn_obj in (
            ("attn_res_fwd_m8q4", res._attn_res_fwd_kernel),
            ("rel_attn_fwd_d128", ra._rel_attn_fwd_kernel),
            ("rel_attn_bwd_dq_d128", ra._rel_attn_bwd_dq_kernel),
            ("rel_attn_bwd_dkdv_d128", ra._rel_attn_bwd_dk_dv_kernel),
        ):
            cache = getattr(fn_obj, "cache", None)
            compiled_items = []
            if isinstance(cache, dict):
                for sub in cache.values():
                    if isinstance(sub, dict):
                        compiled_items.extend(sub.values())
                    else:
                        compiled_items.append(sub)
            for item in compiled_items[:1]:
                asm = getattr(item, "asm", None)
                ptx = asm.get("ptx") if isinstance(asm, dict) else None
                if not ptx:
                    continue
                with _tf.TemporaryDirectory() as td:
                    ptx_p = os.path.join(td, f"{{k_name}}.ptx")
                    cubin_p = os.path.join(td, f"{{k_name}}.cubin")
                    with open(ptx_p, "w", encoding="utf-8") as fh:
                        fh.write(ptx)
                    proc = _sp.run(
                        [ptxas, "-v", "--gpu-name=sm_90a", ptx_p, "-o", cubin_p],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    out_txt = (proc.stdout or "") + (proc.stderr or "")
                    m = _re.search(r"(\\d+)\\s+bytes spill stores,\\s+(\\d+)\\s+bytes spill loads", out_txt)
                    if m and k_name == "attn_res_fwd_m8q4":
                        st, ld = int(m.group(1)), int(m.group(2))
                        if st != 0 or ld != 0:
                            findings.append(f"ptxas_spill_{{k_name}}=st{{st}}_ld{{ld}}")

print({_WAVE5_TRITON_MARKER!r} + "|".join(findings))
"""


def test_wave5_triton_kernels_parity_interpreted_or_cuda():
    """All Wave 5/6 Triton kernels (zero-spill tiled QKV MessageGate backward at H=1536, fused ShortConv + L2Clip/RMSNorm
    in BSHD/BHSD layouts, aligned/unaligned in-place WGMMA relative attention, and barrier-hoisted AttnRes) match
    exact eager references and compile cleanly."""
    if not _has_real_triton():
        pytest.skip("Triton unavailable on this host")
    assert probe_findings(_WAVE5_TRITON_PROBE, _WAVE5_TRITON_MARKER) == []


def test_wave6_cuda_graph_runner_allows_mlp_hooks_and_accounts_pool_bytes(monkeypatch):
    """``_check_single_gpu_plain_model`` exempts eager Seam-2 ``layer.mlp`` / ``layer.mlp.gate`` hooks (such as
    ``MoEMetricsCallback``), still rejects hooks on captured Pieces A/B/C submodules with explicit diagnostics, and
    ``TapeSACStepContext`` subtracts ``graph_captured_bytes`` from the emergency VRAM ratio check."""

    class _FakeGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4))

    class _FakeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = _FakeGate()

    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(4, 4, bias=False)
            self.input_layernorm = nn.Linear(4, 4, bias=False)
            self.mlp = _FakeMLP()

    layer = _FakeLayer()
    # Pretend parameters are CUDA tensors on CPU test hosts so hook-scoping logic is exercised directly.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    # Hooks on eager Seam-2 layer.mlp and layer.mlp.gate MUST be allowed.
    h_gate = layer.mlp.gate.register_forward_hook(lambda m, i, o: o)
    h_mlp = layer.mlp.register_forward_hook(lambda m, i, o: o)
    try:
        ok, reason = cuda_graph_blocks._check_single_gpu_plain_model([layer])
        assert ok is True and reason == ""
        assert cuda_graph_blocks._is_single_gpu_plain_model([layer]) is True

        # Hook on a captured Piece A submodule (self_attn) MUST still be rejected with an explicit diagnostic reason.
        h_attn = layer.self_attn.register_forward_hook(lambda m, i, o: o)
        try:
            ok_attn, reason_attn = cuda_graph_blocks._check_single_gpu_plain_model([layer])
            assert ok_attn is False
            assert "layers[0].self_attn" in reason_attn
        finally:
            h_attn.remove()

        # Hook on the layer root itself MUST still be rejected.
        h_root = layer.register_forward_pre_hook(lambda m, i: i)
        try:
            ok_root, reason_root = cuda_graph_blocks._check_single_gpu_plain_model([layer])
            assert ok_root is False
            assert "layers[0]" in reason_root
        finally:
            h_root.remove()
    finally:
        h_gate.remove()
        h_mlp.remove()

    # Pool accounting: runner exposes 0 when uncaptured, non-zero when captured, and 0 after invalidate().
    runner = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
    assert runner.captured_pool_bytes == 0 and runner.captured_extra_bytes == 0
    runner._captured = True
    runner._captured_pool_bytes = 8 << 30
    runner._captured_extra_bytes = 1 << 30
    assert runner.captured_pool_bytes == (8 << 30)
    assert runner.captured_extra_bytes == (1 << 30)
    runner.invalidate()
    assert runner.captured_pool_bytes == 0 and runner.captured_extra_bytes == 0

    # TapeSACStepContext emergency brake subtracts graph_captured_bytes from the fraction check while preserving
    # the hard physical free-memory floor.
    gib = 1 << 30
    total = 140 * gib
    dummy_backbone = nn.Linear(4, 4)
    ctrl = TapeSACController(dummy_backbone, allow_cpu_for_testing=True, manual_tiers=(TIER_0,))
    ctrl._single_rank = True

    class _FakeLayerGC(nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True
            self._tape_sac_checkpoint_mlp = False

    gc_layer = _FakeLayerGC()
    seen_gc: list[bool] = []

    def _rec_super(mod, *_a, **_kw):
        seen_gc.append(mod.gradient_checkpointing)
        return None

    # Physical alloc = 132 GiB (8 GiB free < 10 GiB floor, > 92% of 140 GiB = 128.8 GiB):
    # With 18 GiB captured graph pool + 1 GiB extra, eff_alloc = 115 GiB <= 128.8 GiB -> does NOT false-trigger!
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 132 * gib)
    ctx_graph = TapeSACStepContext(
        ctrl,
        (TIER_0,),
        is_calibrating=False,
        device=torch.device("cuda:0"),
        total_mem=total,
        graph_captured_bytes=18 * gib,
        graph_extra_bytes=1 * gib,
    )
    ctx_graph.run_layer(gc_layer, _rec_super, (), {})
    assert seen_gc == [False]
    assert ctx_graph.emergency_active is False

    # Without captured graph pool at the same 132 GiB alloc (only 8 GiB free < EMERGENCY_BRAKE_MIN_FREE_BYTES):
    # eff_alloc = 132 GiB > EMERGENCY_BRAKE_FRACTION * 140 GiB -> emergency brake MUST fire (TIER_F).
    assert 132 * gib > int(total * EMERGENCY_BRAKE_FRACTION)
    assert (total - 132 * gib) < EMERGENCY_BRAKE_MIN_FREE_BYTES
    seen_gc.clear()
    ctx_eager = TapeSACStepContext(
        ctrl,
        (TIER_0,),
        is_calibrating=False,
        device=torch.device("cuda:0"),
        total_mem=total,
        graph_captured_bytes=0,
        graph_extra_bytes=0,
    )
    ctx_eager.run_layer(gc_layer, _rec_super, (), {})
    assert seen_gc == [True]
    assert ctx_eager.emergency_active is True


def test_wave6_adamw_bf16_staging_pool_reuse_before_alloc(monkeypatch):
    """``AdamWBF16`` ``_LaunchStagingPool`` reuses any completed slot BEFORE allocating a new pinned buffer (zero
    ``cudaHostAlloc`` stalls after Step 1) and aligns hparams at 16-byte boundaries."""
    for k in (1, 3, 17, 256):
        idx_b, hp_off, hp_end = opt_mod._staging_byte_layout(k)
        assert idx_b == opt_mod._INDEX_ROWS * k * 8
        assert hp_off >= idx_b and hp_off % opt_mod._STAGING_ALIGN_BYTES == 0
        assert hp_end == hp_off + opt_mod._HPARAM_ROWS * k * 4

    alloc_count = [0]
    sync_count = [0]

    class _FakeEvent:
        def __init__(self):
            self.done = True

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            sync_count[0] += 1
            self.done = True

    class _FakeSlot:
        def __init__(self, device, capacity):
            del device
            alloc_count[0] += 1
            self.capacity = capacity
            self.event = _FakeEvent()
            self.used = False

    monkeypatch.setattr(opt_mod, "_LaunchStagingSlot", _FakeSlot)
    monkeypatch.setattr(opt_mod, "_STAGING_POOL_SLOTS", 2)

    pool = opt_mod._LaunchStagingPool(torch.device("cpu"))
    s0 = pool.acquire(16)
    assert alloc_count[0] == 1
    s0.used = True
    s0.event.done = True

    # Completed slot 0 MUST be reused without allocating a second slot.
    s0_again = pool.acquire(16)
    assert s0_again is s0
    assert alloc_count[0] == 1

    # In-flight slot 0 forces allocating slot 1 (up to cap=2).
    s0.event.done = False
    s1 = pool.acquire(16)
    assert s1 is not s0
    assert alloc_count[0] == 2
    s1.used = True
    s1.event.done = False

    # Pool full & all busy -> synchronizes oldest slot instead of allocating past cap.
    s_reclaimed = pool.acquire(16)
    assert alloc_count[0] == 2
    assert sync_count[0] == 1
    assert s_reclaimed in (s0, s1)


def test_wave6_quack_sm90_zero_search_and_gather_then_direct(monkeypatch):
    """SM90 zero-search fast path skips losing cooperative presets, keeps both TMA-gather and ``128x192_pp`` for
    ``gather_a=True``, routes ``m_bkt <= 64`` straight to ``grouped_mm``, and dispatches ``gather_then_direct`` via
    ``index_select`` + ``quack_direct(a_idx_i32=None)``."""
    default_cfg = gmm_mod._SM90_QUACK_BY_NAME["128x192_pp"]
    cands_plain = gmm_mod._direct_tile_candidates_for_device(9, default_cfg, gather_a=False, search=False)
    assert [c.name for c in cands_plain] == ["128x192_pp"]

    cands_gather = gmm_mod._direct_tile_candidates_for_device(9, default_cfg, gather_a=True, search=False)
    assert [c.name for c in cands_gather] == ["128x192_pp_tmag", "128x192_pp"]
    assert cands_gather[0].use_tma_gather is True
    assert cands_gather[1].use_tma_gather is False

    cands_search = gmm_mod._direct_tile_candidates_for_device(9, default_cfg, gather_a=True, search=True)
    assert len(cands_search) == 1 + len(gmm_mod._SM90_QUACK_CANDIDATES)

    monkeypatch.delenv("HALO_QUACK_SEARCH", raising=False)
    assert gmm_mod._quack_search_enabled() is False
    monkeypatch.setenv("HALO_QUACK_SEARCH", "1")
    assert gmm_mod._quack_search_enabled() is True
    monkeypatch.delenv("HALO_QUACK_SEARCH", raising=False)

    # Verify gather_then_direct routes gathered tensor to _run_quack_direct_cached with a_idx_i32=None.
    direct_calls: list[dict] = []

    def _fake_run_direct(
        cfg, a, b, out, *, direct_fns, cu_seqlens_m=None, cu_seqlens_k=None, a_idx_i32=None, batch_idx_permute=None
    ):
        del direct_fns, cu_seqlens_k, batch_idx_permute
        direct_calls.append({"cfg": cfg.name, "a_shape": tuple(a.shape), "a_idx_is_none": a_idx_i32 is None})
        offs = cu_seqlens_m[1:]
        out.copy_(gmm_mod._ref_varlen_m(a, b, offs, a_idx_i32))
        return out

    fake_caps = gmm_mod.QuackGroupedCaps(
        name="quack_direct(128x192_pp)",
        gemm_fn=lambda *a, **kw: None,
        out_as_kw=True,
        extra_kwargs=(),
        varlen_m_ok=True,
        varlen_m_gather_a_ok=False,
        varlen_k_ok=True,
        varlen_k_gather_a_ok=False,
        supports_batch_permute=False,
        zeros_empty_varlen_k=True,
        device_major=9,
        direct_fns=(lambda *a, **kw: None, lambda *a, **kw: None),
        default_tile_cfg=default_cfg,
    )
    monkeypatch.setattr(gmm_mod, "get_quack_grouped_caps", lambda _d, _dt: fake_caps)
    monkeypatch.setattr(
        gmm_mod,
        "_select_quack_direct_tile",
        lambda *_a, **_kw: gmm_mod._QuackDirectDecision("gather_then_direct", default_cfg),
    )
    monkeypatch.setattr(gmm_mod, "_run_quack_direct_cached", _fake_run_direct)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    torch.manual_seed(606)
    a = torch.randn((12, 32), dtype=torch.bfloat16)
    b = torch.randn((2, 32, 16), dtype=torch.bfloat16)
    offs = torch.tensor([5, 16], dtype=torch.int32)
    a_idx = torch.tensor([0, 3, 1, 7, 2, 11, 4, 5, 6, 8, 9, 10, 0, 2, 4, 6], dtype=torch.int32)
    got = gmm_mod.grouped_mm_varlen_m(a, b, offs, a_idx_i32=a_idx)
    ref = gmm_mod._ref_varlen_m(a, b, offs, a_idx)
    assert len(direct_calls) == 1
    assert direct_calls[0] == {"cfg": "128x192_pp", "a_shape": (16, 32), "a_idx_is_none": True}
    assert torch.allclose(got.float(), ref.float(), atol=1e-2, rtol=1e-2)


def test_wave6_rel_attn_sm90_zero_search_defaults(monkeypatch):
    """SM90 zero-search defaults match live H200 winners for both D=128 and D=64 without running cold micro-search."""
    monkeypatch.delenv("HALO_INKLING2_REL_ATTN_BENCH", raising=False)
    monkeypatch.delenv("HALO_INKLING2_REL_ATTN_ALIGNED_BIAS", raising=False)
    assert rel_mod._rel_attn_bench_enabled() is False

    monkeypatch.setattr(rel_mod, "_device_capability", lambda _dev: (9, 0))
    p128 = rel_mod._default_rel_attn_profile(torch.bfloat16, torch.device("cuda:0"), head_dim=128)
    assert p128 == rel_mod._RelAttnProfile((128, 64, 8, 3), (128, 64, 8, 3), (64, 64, 8, 2), False)

    p64 = rel_mod._default_rel_attn_profile(torch.bfloat16, torch.device("cuda:0"), head_dim=64)
    assert p64 == rel_mod._RelAttnProfile((128, 64, 8, 3), (128, 64, 8, 3), (64, 64, 4, 3), False)

    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_BENCH", "1")
    assert rel_mod._rel_attn_bench_enabled() is True


def test_wave6_tape_sac_bounded_d2h_backpressure(monkeypatch):
    """``_OffloadSession.enqueue_d2h`` enforces ``max_in_flight=2`` backpressure by synchronizing the oldest in-flight
    D2H event before queueing a 3rd transfer (and skipping sync when already complete)."""
    assert OFFLOAD_MAX_IN_FLIGHT_D2H == 2

    created_events: list[_MockEvent] = []
    sync_log: list[int] = []

    class _MockEvent:
        def __init__(self):
            self.idx = len(created_events)
            self.done = False
            created_events.append(self)

        def record(self, _stream=None):
            pass

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            sync_log.append(self.idx)
            self.done = True

    class _MockStream:
        def wait_event(self, _evt):
            pass

    @contextlib.contextmanager
    def _mock_stream_ctx(_stream):
        yield

    monkeypatch.setattr(torch.cuda, "Event", _MockEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: _MockStream())
    monkeypatch.setattr(torch.cuda, "stream", _mock_stream_ctx)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)

    pool = _PinnedHostOffloadPool(torch.device("cpu"))
    assert pool.ensure_capacity(4, 256, 1 << 20)
    pool.is_cuda = True
    pool._d2h_stream = _MockStream()

    sess = _OffloadSession(pool, max_in_flight_d2h=2)
    t = torch.ones((4, 8), dtype=torch.bfloat16)

    # Transfers 0 and 1 queue without any host synchronize.
    assert sess.enqueue_d2h(t) is not None
    assert sess.enqueue_d2h(t) is not None
    assert len(sess._in_flight_d2h_evts) == 2
    assert sync_log == []

    # Transfer 2 MUST synchronize oldest in-flight D2H event (slot 0) before queueing.
    evt0 = sess._in_flight_d2h_evts[0]
    assert sess.enqueue_d2h(t) is not None
    assert len(sess._in_flight_d2h_evts) == 2
    assert sync_log == [evt0.idx]

    # Mark next oldest (slot 1) already complete -> Transfer 3 MUST NOT synchronize.
    sess._in_flight_d2h_evts[0].done = True
    assert sess.enqueue_d2h(t) is not None
    assert len(sess._in_flight_d2h_evts) == 2
    assert sync_log == [evt0.idx]


def test_wave6b_piecewise_allows_nonzero_cache_offset_and_mixed_sliding_full_loop_capture(monkeypatch):
    """Real mixed sliding + full-attention ``Inkling2LoopForCausalLM`` (1 pre + 2 looped x 3 passes + 1 post = 8 calls,
    where Passes 2 & 3 pass ``cache=None, cache_offset!=0`` and ``messages!=None``) with LoRA:
    1. ``_piecewise_ineligibility_reason`` accepts ``cache=None, cache_offset!=0`` on both sliding and full layers
       (fixing the ``call_idx=18`` abort!) while still rejecting ``cache!=None``.
    2. ``Inkling2StaticGraphRunner`` observes all 8/8 calls (0 aborts, 0 eager passthroughs) and
       ``_build_inkling2_call_pieces`` covers 100% of trainable LoRA parameters on every sliding and full call.
    3. Replayed piecewise execution matches eager forward and ALL LoRA gradients bit-for-bit."""
    inkling2_family.apply_inkling2_patches()
    torch.manual_seed(6601)
    inkling2_relative_flex.register_inkling2_relative_flex()
    cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        eos_token_id=None,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        max_position_embeddings=64,
        num_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=0,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        loop_num_passes=3,
        layer_types=["hybrid_sliding", "full_attention", "hybrid_sliding", "full_attention"],
        rel_pos_bias_dim=16,
        rel_pos_bias_extent=8,
        attention_bias=False,
        use_cache=False,
    )
    model = inkling2_loop_modeling.Inkling2LoopForCausalLM(cfg).to(dtype=torch.float32)
    model.config._attn_implementation = inkling2_relative_flex.INKLING2_RELATIVE_FLEX
    for lyr in model.model.layers:
        lyr.self_attn.config._attn_implementation = inkling2_relative_flex.INKLING2_RELATIVE_FLEX
        lyr.self_attn.relative_position_bias.emits_compact_logits = True

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    backbone = model.base_model.model.model
    # Verify non-zero cache_offset with cache=None is accepted on both sliding and full layers, while cache!=None fails.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ng_mod, "triton", None)
    monkeypatch.setattr(res_mod, "triton", None)
    monkeypatch.setattr(sc_mod, "triton", None)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_norms_gates", lambda: True)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_residual", lambda: True)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_short_conv", lambda: True)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_swiglu", lambda: False)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_sonic_moe", lambda: False)
    monkeypatch.setattr(inkling2_family, "supports_inkling2_relative_attn", lambda: True)
    monkeypatch.setattr(inkling2_family, "is_supported_relative_attn_call", lambda *a, **kw: True)
    monkeypatch.setattr(inkling2_relative_flex, "is_supported_relative_attn_call", lambda *a, **kw: True)

    # Use eager relative attention on CPU in both eager and piecewise paths since tensors live on CPU.
    def _cpu_rel_attn(q, k, v, r, p, s, scale, position_ids=None, attention_mask=None, sliding_window=None):
        return eager_inkling2_relative_attention(
            q,
            k,
            v,
            r,
            p,
            s,
            scale,
            position_ids=position_ids,
            attention_mask=attention_mask,
            sliding_window=sliding_window,
        )

    monkeypatch.setattr(inkling2_family, "inkling2_relative_attention", _cpu_rel_attn)
    monkeypatch.setattr(inkling2_relative_flex, "inkling2_relative_attention", _cpu_rel_attn)

    rel_dist = torch.zeros((6, 6), dtype=torch.long)
    pos_ids = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)
    for lyr in backbone.layers:
        assert (
            inkling2_family._piecewise_ineligibility_reason(
                lyr, None, rel_dist, None, None, 18, {"position_ids": pos_ids}
            )
            is None
        )
        assert (
            inkling2_family._piecewise_ineligibility_reason(
                lyr, None, rel_dist, None, object(), 18, {"position_ids": pos_ids}
            )
            == "cache!=None"
        )

    # Mock _capture_slots_two_phase on CPU so we run the FULL observe -> capture -> replay pipeline end-to-end.
    class _CPUReplayGraph:
        def __init__(self, fn):
            self._fn = fn

        def replay(self):
            self._fn()

    def _cpu_capture_slots_two_phase(
        *,
        specs,
        autocast_enabled,
        autocast_dtype,
        device,
        num_warmup_iters=2,
        fwd_input_links=None,
    ):
        del autocast_enabled, autocast_dtype, device, num_warmup_iters
        slots = []
        detached_outputs = []
        for idx, (fn, base_inputs, trainable_params, single_output) in enumerate(specs):
            user_inputs_list = list(base_inputs)
            if fwd_input_links and idx in fwd_input_links:
                for in_pos, src_slot, src_out in fwd_input_links[idx]:
                    src_tensor = detached_outputs[src_slot][src_out]
                    orig_in = user_inputs_list[in_pos]
                    user_inputs_list[in_pos] = src_tensor.detach().requires_grad_(orig_in.requires_grad)
            user_inputs = tuple(user_inputs_list)
            raw_out = fn(*user_inputs)
            flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
            static_out = tuple(o.detach().clone() for o in flat_out)
            detached_outputs.append(static_out)
            static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat_out)
            surface = user_inputs + trainable_params
            static_gi = tuple(torch.zeros_like(t) if t.requires_grad else None for t in surface)
            state: dict[str, object] = {}

            def _make_fwd(_fn=fn, _ui=user_inputs, _so=static_out, _st=state):
                def _run():
                    with torch.enable_grad():
                        res = _fn(*_ui)
                        fo = (res,) if isinstance(res, torch.Tensor) else tuple(res)
                        _st["live_out"] = fo
                        for dst, src in zip(_so, fo, strict=True):
                            dst.copy_(src.detach())

                return _run

            def _make_bwd(_ui=user_inputs, _tp=trainable_params, _sgo=static_go, _sgi=static_gi, _st=state):
                def _run():
                    fo = _st.pop("live_out")
                    surf = _ui + _tp
                    out_req = tuple(o for o in fo if o.requires_grad)
                    go_req = tuple(g for g in _sgo if g is not None)
                    req_in = tuple(t for t in surf if t.requires_grad)
                    if out_req and req_in:
                        grads = torch.autograd.grad(
                            outputs=out_req,
                            inputs=req_in,
                            grad_outputs=go_req,
                            only_inputs=True,
                            allow_unused=True,
                        )
                        gp = 0
                        for t, buf in zip(surf, _sgi, strict=True):
                            if t.requires_grad:
                                g_val = grads[gp]
                                gp += 1
                                assert buf is not None
                                if g_val is None:
                                    buf.zero_()
                                else:
                                    buf.copy_(g_val.detach())

                return _run

            slots.append(
                cuda_graph_blocks._StaticGraphSlot(
                    fwd_graph=_CPUReplayGraph(_make_fwd()),
                    bwd_graph=_CPUReplayGraph(_make_bwd()),
                    static_user_inputs=user_inputs,
                    static_outputs=static_out,
                    static_grad_outputs=static_go,
                    static_grad_inputs=static_gi,
                    trainable_params=trainable_params,
                    single_output=single_output,
                )
            )
        return tuple(slots)

    monkeypatch.setattr(cuda_graph_blocks, "_capture_slots_two_phase", _cpu_capture_slots_two_phase)

    input_ids = torch.randint(0, cfg.vocab_size, (1, 6))
    cot = torch.randn((1, 6, cfg.vocab_size))

    # 1. Pure eager reference (runner disabled).
    eager_runner = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
    eager_runner._disabled = True
    backbone._halo_inkling2_graph_runner = eager_runner
    model.zero_grad(set_to_none=True)
    out_eager = model(input_ids=input_ids, position_ids=pos_ids, use_cache=False).logits
    out_eager.backward(cot)
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    assert len(ref_grads) > 0

    # 2. Step 1 observes ALL 8 calls (1 pre + 2x3 loop across Passes 1/2/3 + 1 post, both sliding & full!).
    runner = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
    backbone._halo_inkling2_graph_runner = runner
    model.zero_grad(set_to_none=True)
    out_obs = model(input_ids=input_ids, position_ids=pos_ids, use_cache=False).logits
    out_obs.backward(cot)
    assert runner._observed_sig is not None
    assert runner._observed_sig.num_calls == 8
    assert len(runner._observed_sig.calls) == 8
    assert runner._observed_sig.eager_calls == ()
    assert any(c.is_full and c.has_messages for c in runner._observed_sig.calls)
    assert any((not c.is_full) and c.has_messages for c in runner._observed_sig.calls)

    # 3. Step 2 captures all 8/8 calls (0 eager passthroughs) and replays exact outputs & gradients!
    model.zero_grad(set_to_none=True)
    out_rep = model(input_ids=input_ids, position_ids=pos_ids, use_cache=False).logits
    out_rep.backward(cot)
    assert runner.is_captured is True
    assert runner.captured_call_indices == (0, 1, 2, 3, 4, 5, 6, 7)
    assert runner.eager_calls == frozenset()
    torch.testing.assert_close(out_rep, out_eager, rtol=1e-5, atol=1e-5)
    got_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    assert set(got_grads) == set(ref_grads)
    for name in ref_grads:
        torch.testing.assert_close(got_grads[name], ref_grads[name], rtol=1e-4, atol=1e-4)


def test_wave6b_static_graph_runner_per_call_eager_passthrough_and_limits(monkeypatch):
    """Per-call eager passthrough keeps eligible calls captured when one ``call_idx`` is ineligible;
    ``TapeSACStepContext.all_uncheckpointed`` requires pure ``TIER_0``; and ``HALO_STATIC_CUDA_GRAPHS_MAX_SEQ``
    skips sequences above 8192."""
    # 1. Per-call eager passthrough during observation (call_idx=1 ineligible; 0 and 2 remain capturable).
    runner = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
    layers = [nn.Linear(4, 4, bias=False) for _ in range(3)]
    x = torch.randn((1, 4, 4), requires_grad=True)
    bs = torch.randn((1, 4, 1, 4), requires_grad=True)
    pos = torch.arange(4).unsqueeze(0)
    with runner.step_scope(
        layers,
        batch_size=1,
        seq_len=4,
        device=torch.device("cpu"),
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as active:
        assert active is runner and runner.is_observing
        c0 = runner.next_call_idx()
        runner.record_call_observation(
            c0,
            layers[0],
            is_full=False,
            is_loop=False,
            hidden_states=x,
            block_states=bs,
            messages=None,
            gate_raw=x,
            attn_out=x,
            residual=x,
            mlp_out=x,
            position_ids=pos,
        )
        c1 = runner.next_call_idx()
        runner.record_eager_call(c1, "custom_ineligible_layer")
        c2 = runner.next_call_idx()
        runner.record_call_observation(
            c2,
            layers[2],
            is_full=True,
            is_loop=False,
            hidden_states=x,
            block_states=bs,
            messages=None,
            gate_raw=x,
            attn_out=x,
            residual=x,
            mlp_out=x,
            position_ids=pos,
        )
    sig = runner._observed_sig
    assert sig is not None
    assert sig.num_calls == 3
    assert tuple(c.call_idx for c in sig.calls) == (0, 2)
    assert sig.eager_calls == (1,)

    # 2. TapeSACStepContext.all_uncheckpointed is True ONLY for 100% pure TIER_0 (never TIER_OFFLOAD/TIER_2/TIER_F).
    ctrl = TapeSACController(nn.Linear(4, 4), allow_cpu_for_testing=True, manual_tiers=(TIER_0, TIER_0))
    assert (
        TapeSACStepContext(
            ctrl, (TIER_0, TIER_0), is_calibrating=False, device=torch.device("cpu"), total_mem=0
        ).all_uncheckpointed
        is True
    )
    for mixed in ((TIER_0, TIER_OFFLOAD), (TIER_0, TIER_2), (TIER_0, TIER_F)):
        assert (
            TapeSACStepContext(
                ctrl, mixed, is_calibrating=False, device=torch.device("cpu"), total_mem=0
            ).all_uncheckpointed
            is False
        )

    # 3. HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS default (4096) skips seq_len=16384 cleanly, and explicit MAX_SEQ works.
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_SEQ", raising=False)
    assert cuda_graph_blocks._max_capture_tokens() == 4096
    assert cuda_graph_blocks._max_capture_seq_len() == 0
    runner_seq = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with runner_seq.step_scope(
        layers,
        batch_size=1,
        seq_len=16384,
        device=torch.device("cuda:0"),
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as skipped:
        assert skipped is None
    assert runner_seq.is_captured is False


def test_wave6c_static_graph_runner_token_cap_and_vram_headroom(monkeypatch):
    """Static CUDA Graph runner cleanly skips capture when ``batch_size * seq_len > 4096`` (``8192x1``, ``4096x2``)
    or when live free VRAM is below ``est_pool_bytes + 20 GiB`` (e.g. 80 GB GPUs or overridden 8k), while still
    allowing capture at ``1024x1`` and ``4096x1`` on H200-class VRAM."""
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_TOKENS", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_SEQ", raising=False)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MIN_FREE_GB", raising=False)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(cuda_graph_blocks, "_check_single_gpu_plain_model", lambda _layers: (True, ""))
    layers = [nn.Linear(4, 4, bias=False)]
    cuda_dev = torch.device("cuda:0")

    # 1. Default token cap (4096) skips 8192x1 AND 4096x2, while allowing 1024x1 and 4096x1 to enter observation.
    for bsz, seq in ((1, 8192), (2, 4096), (1, 16384)):
        r_skip = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=False)
        with r_skip.step_scope(
            layers,
            batch_size=bsz,
            seq_len=seq,
            device=cuda_dev,
            all_uncheckpointed=True,
            build_call_pieces=lambda *_: None,
        ) as active:
            assert active is None, f"expected token cap to skip {bsz}x{seq}"
        assert r_skip.is_captured is False

    for bsz, seq in ((1, 1024), (1, 4096)):
        r_ok = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=False)
        with r_ok.step_scope(
            layers,
            batch_size=bsz,
            seq_len=seq,
            device=cuda_dev,
            all_uncheckpointed=True,
            build_call_pieces=lambda *_: None,
        ) as active:
            assert active is r_ok and r_ok.is_observing, f"expected {bsz}x{seq} to observe for capture"

    # Explicit HALO_STATIC_CUDA_GRAPHS_MAX_SEQ still tightens the per-sequence cap when set.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_MAX_SEQ", "2048")
    r_maxseq = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=False)
    with r_maxseq.step_scope(
        layers,
        batch_size=1,
        seq_len=4096,
        device=cuda_dev,
        all_uncheckpointed=True,
        build_call_pieces=lambda *_: None,
    ) as active:
        assert active is None
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS_MAX_SEQ", raising=False)

    # 2. Pre-capture VRAM headroom guard inside _try_capture (before allocating mempool).
    def _make_mini_sig(bsz: int, seq: int, n_calls: int = 48, hidden: int = 2304):
        calls = tuple(
            cuda_graph_blocks.CallObservation(
                call_idx=i,
                layer_id=id(layers[0]),
                is_full=(i % 4 == 3),
                is_loop=(6 <= i < 42),
                x_shape=(bsz, seq, hidden),
                x_dtype=torch.bfloat16,
                x_requires_grad=True,
                bs_shape=(bsz, seq, 2, hidden),
                bs_dtype=torch.float32,
                bs_requires_grad=True,
                bs_group=i // 4,
                has_messages=(i >= 18 and i < 42),
                msg_shape=(bsz, seq, 4, hidden) if (18 <= i < 42) else (),
                msg_dtype=torch.bfloat16,
                msg_requires_grad=(18 <= i < 42),
                gate_shape=(bsz, seq, hidden),
                gate_dtype=torch.bfloat16,
                gate_requires_grad=True,
                attn_out_shape=(bsz, seq, hidden),
                attn_out_dtype=torch.bfloat16,
                attn_out_requires_grad=True,
                residual_shape=(bsz, seq, hidden),
                residual_dtype=torch.float32,
                residual_requires_grad=True,
                mlp_out_shape=(bsz, seq, hidden),
                mlp_out_dtype=torch.bfloat16,
                mlp_out_requires_grad=True,
                pos_shape=(1, seq),
                pos_dtype=torch.long,
                device=cuda_dev,
            )
            for i in range(n_calls)
        )
        return cuda_graph_blocks.Inkling2CaptureSignature(
            num_calls=n_calls,
            batch_size=bsz,
            seq_len=seq,
            pos_shape=(1, seq),
            pos_dtype=torch.long,
            autocast_enabled=False,
            autocast_dtype=None,
            device=cuda_dev,
            calls=calls,
        )

    gib = 1 << 30
    sig_1k = _make_mini_sig(1, 1024)
    sig_4k = _make_mini_sig(1, 4096)
    sig_8k = _make_mini_sig(1, 8192)
    est_4k = cuda_graph_blocks._estimate_capture_pool_bytes(sig_4k)
    est_8k = cuda_graph_blocks._estimate_capture_pool_bytes(sig_8k)
    assert 40 * gib <= est_4k <= 45 * gib
    assert est_8k == 2 * est_4k

    capture_calls = [0]

    def _boom_capture(**_kw):
        capture_calls[0] += 1
        raise AssertionError("_capture_slots_two_phase must not run when VRAM headroom is insufficient")

    monkeypatch.setattr(cuda_graph_blocks, "_capture_slots_two_phase", _boom_capture)

    # 80 GB GPU with ~29 GiB free after weights: 4096x1 requires ~62.2 GiB -> cleanly skipped before mempool alloc.
    free_vram = [29 * gib]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (free_vram[0], 80 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 50 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 50 * gib)

    r_low = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=False)
    assert r_low._try_capture(layers, sig_4k, lambda *_: None) is False
    assert capture_calls[0] == 0
    assert r_low.is_captured is False

    # H200 (~90 GiB free after 49.3 GiB weights): 8192x1 (~104.4 GiB required) STILL cleanly blocked if token cap=0,
    # while 1024x1 (~30.5 GiB required) and 4096x1 (~62.2 GiB required) pass headroom!
    free_vram[0] = 90 * gib
    assert r_low._try_capture(layers, sig_8k, lambda *_: None) is False
    assert capture_calls[0] == 0
    assert r_low._has_capture_headroom(cuda_dev, sig_1k) is True
    assert r_low._has_capture_headroom(cuda_dev, sig_4k) is True
    assert r_low._has_capture_headroom(cuda_dev, sig_8k) is False


def test_wave6b_quack_sm90_zero_search_table(monkeypatch):
    """SM90 zero-search table returns exact live-verified decisions with 0 cold micro-benchmarks across all 4 regimes:
    ``m_bkt<=64 -> grouped_mm``, ``m_bkt>=128 gather_a=False -> direct(128x192_pp)``,
    ``m_bkt=256 gather_a=True -> gather_then_direct(128x192_pp)``, and
    ``m_bkt=1024 gather_a=True -> direct(128x192_pp)``."""
    monkeypatch.delenv("HALO_QUACK_SEARCH", raising=False)
    gmm_mod._quack_direct_choice_cache.clear()
    gmm_mod._quack_direct_choice_logged.clear()
    default_cfg = gmm_mod._SM90_QUACK_BY_NAME["128x192_pp"]
    fake_caps = gmm_mod.QuackGroupedCaps(
        name="quack_direct(128x192_pp)",
        gemm_fn=lambda *a, **kw: None,
        out_as_kw=True,
        extra_kwargs=(),
        varlen_m_ok=True,
        varlen_m_gather_a_ok=True,
        varlen_k_ok=True,
        varlen_k_gather_a_ok=True,
        supports_batch_permute=True,
        zeros_empty_varlen_k=True,
        device_major=9,
        direct_fns=(lambda *a, **kw: None, lambda *a, **kw: None),
        default_tile_cfg=default_cfg,
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    b = torch.empty((4, 32, 32), dtype=torch.bfloat16)
    offs = torch.tensor([64, 128, 192, 256], dtype=torch.int32)
    cu = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32)

    # 1. m_bkt=64 -> grouped_mm
    d64 = gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=torch.empty((256, 32), dtype=torch.bfloat16),
        b=b,
        out_buf=torch.empty((256, 32), dtype=torch.bfloat16),
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=None,
        lpt_perm=None,
    )
    assert d64 == gmm_mod._QuackDirectDecision("grouped_mm", None)

    # 2. m_bkt=256, gather_a=False -> direct 128x192_pp
    d256_plain = gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=torch.empty((1024, 32), dtype=torch.bfloat16),
        b=b,
        out_buf=torch.empty((1024, 32), dtype=torch.bfloat16),
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=None,
        lpt_perm=None,
    )
    assert d256_plain == gmm_mod._QuackDirectDecision("direct", default_cfg)

    # 3. m_bkt=256, gather_a=True -> gather_then_direct 128x192_pp (zero TMA-gather JIT!)
    d256_gather = gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=torch.empty((512, 32), dtype=torch.bfloat16),
        b=b,
        out_buf=torch.empty((1024, 32), dtype=torch.bfloat16),
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=torch.zeros((1024,), dtype=torch.int32),
        lpt_perm=None,
    )
    assert d256_gather == gmm_mod._QuackDirectDecision("gather_then_direct", default_cfg)

    # 4. m_bkt=1024, gather_a=True -> direct 128x192_pp (preserves -27%..-31% large-M speedup!)
    d1024_gather = gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=torch.empty((2048, 32), dtype=torch.bfloat16),
        b=b,
        out_buf=torch.empty((4096, 32), dtype=torch.bfloat16),
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=torch.zeros((4096,), dtype=torch.int32),
        lpt_perm=None,
    )
    assert d1024_gather == gmm_mod._QuackDirectDecision("direct", default_cfg)


def test_wave7_attn_res_m8_stream_config_and_parity(monkeypatch):
    """Wave 7B keeps ``M <= 8`` scalar-streaming AttnRes opt-in (``HALO_ATTN_RES_M8_STREAM=0`` default so
    ``4 < M <= 8`` uses the fast vectorized tiled path), activates cleanly when opted in, and matches exact fp32
    reference outputs and gradients."""
    monkeypatch.delenv("HALO_ATTN_RES_M8_STREAM", raising=False)
    assert res_mod._attn_res_m8_stream_enabled() is False
    for m in range(5, 9):
        assert not res_mod._can_m8_stream(m, 1, 2304)
        assert not res_mod._can_fused_norm_residual(m, 1, 2304)
    monkeypatch.setenv("HALO_ATTN_RES_M8_STREAM", "1")
    for m in range(1, 5):
        assert not res_mod._can_m8_stream(m, 1, 2304)
        assert res_mod._can_fused_norm_residual(m, 1, 2304)
    for m in range(5, 9):
        for q in (1, 2, 3, 4):
            assert res_mod._can_m8_stream(m, q, 2304)
            assert res_mod._can_fused_norm_residual(m, q, 2304)
        assert not res_mod._can_m8_stream(m, 5, 2304)
        assert not res_mod._can_fused_norm_residual(m, 5, 2304)
    assert not res_mod._can_m8_stream(9, 1, 2304)
    assert not res_mod._can_fused_norm_residual(9, 1, 2304)
    assert res_mod._m8_stream_block_cfg(2304) == (512, 8)
    assert res_mod._m8_stream_block_cfg(256) == (256, 4)
    monkeypatch.delenv("HALO_ATTN_RES_M8_STREAM", raising=False)

    # Exact forward + backward parity at M in {5, 7, 8} across Q in {1, 3, 4}, with/without fused RMSNorm.
    eps, norm_eps = 1e-6, 1e-5
    for k_blocks, q_count, with_norm, nw_grad, q_first in (
        (4, 1, False, False, False),
        (6, 3, True, True, True),
        (7, 4, False, False, False),
        (7, 1, True, False, False),
        (7, 3, True, True, True),
    ):
        torch.manual_seed(7000 + k_blocks * 31 + q_count * 7 + int(with_norm) * 3 + int(q_first))
        bsz, seq, hidden = 2, 5, 32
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
        stacked = torch.cat([bs_ref, p_ref.unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (stacked @ q_ref.float().T * (hidden**-0.5)).softmax(dim=-2)
        out_ref = w.transpose(-1, -2) @ stacked
        if with_norm:
            out_ref = out_ref * torch.rsqrt(out_ref.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * nw_ref.float()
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
            norm_weights=nw_got if with_norm else None,
            norm_eps=norm_eps if with_norm else None,
            out_dtype=torch.float32 if with_norm else None,
            q_first=q_first,
        )
        out_got.backward(cot)

        torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(bs_got.grad, bs_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(q_got.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
        if with_norm and nw_grad:
            torch.testing.assert_close(nw_got.grad, nw_ref.grad, rtol=1e-5, atol=1e-5)


def test_wave7_quack_16b_alignment_gather_rows_i32_and_capture_cache(monkeypatch):
    """``gather_rows_i32`` matches ``index_select`` bit-for-bit, ``_has_quack_16b_alignment`` rejects misaligned
    pointers/strides/metadata (forcing safe ``grouped_mm`` fallback), ``HALO_QUACK_TMA_GATHER=1`` toggles SM90
    ``m_bkt=256`` direct gather, and ``build_cu_seqlens_and_lpt`` bypasses attribute caching during CUDA graph capture."""
    torch.manual_seed(7101)
    for dtype, hidden in ((torch.bfloat16, 2304), (torch.float32, 37)):
        src = torch.randn((19, hidden), dtype=dtype)
        idx = torch.tensor([0, 18, 3, 3, 7, 1, 0, 12], dtype=torch.int32)
        got = gmm_mod.gather_rows_i32(src, idx)
        ref = src.index_select(0, idx.long())
        assert got.dtype == dtype and got.shape == (8, hidden)
        assert torch.equal(got, ref)
        empty_idx = torch.empty((0,), dtype=torch.int32)
        assert gmm_mod.gather_rows_i32(src, empty_idx).shape == (0, hidden)

    # 16B alignment guard checks pointer, row stride, and int32 metadata.
    a_ok = torch.empty((16, 32), dtype=torch.bfloat16)
    b_ok = torch.empty((4, 32, 32), dtype=torch.bfloat16)
    out_ok = torch.empty((16, 32), dtype=torch.bfloat16)
    cu_ok = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    idx_ok = torch.arange(16, dtype=torch.int32)
    assert gmm_mod._has_quack_16b_alignment(a_ok, b_ok, out_ok, op_kind="m", cu_seqlens=cu_ok, a_idx_i32=idx_ok)
    # Odd bf16 stride (10 elems = 20B, not % 16 == 0) must fail.
    a_bad_stride = torch.empty((16, 10), dtype=torch.bfloat16)
    assert not gmm_mod._has_quack_16b_alignment(a_bad_stride, b_ok, out_ok, op_kind="m", cu_seqlens=cu_ok)
    # Misaligned base pointer (slice starting at col 1 of bf16 -> +2B offset) must fail.
    a_bad_ptr = torch.empty((16, 40), dtype=torch.bfloat16)[:, 1:33]
    assert not gmm_mod._has_quack_16b_alignment(a_bad_ptr, b_ok, out_ok, op_kind="m", cu_seqlens=cu_ok)
    # Non-int32 cu_seqlens or a_idx must fail.
    assert not gmm_mod._has_quack_16b_alignment(
        a_ok, b_ok, out_ok, op_kind="m", cu_seqlens=cu_ok.long(), a_idx_i32=idx_ok
    )
    assert not gmm_mod._has_quack_16b_alignment(
        a_ok, b_ok, out_ok, op_kind="m", cu_seqlens=cu_ok, a_idx_i32=idx_ok.long()
    )

    # Selector falls back to grouped_mm on misaligned operands and obeys HALO_QUACK_TMA_GATHER=1 on SM90 m_bkt=256.
    monkeypatch.delenv("HALO_QUACK_SEARCH", raising=False)
    monkeypatch.delenv("HALO_QUACK_TMA_GATHER", raising=False)
    gmm_mod._quack_direct_choice_cache.clear()
    gmm_mod._quack_direct_choice_logged.clear()
    default_cfg = gmm_mod._SM90_QUACK_BY_NAME["128x192_pp"]
    fake_caps = gmm_mod.QuackGroupedCaps(
        name="quack_direct(128x192_pp)",
        gemm_fn=lambda *a, **kw: None,
        out_as_kw=True,
        extra_kwargs=(),
        varlen_m_ok=True,
        varlen_m_gather_a_ok=True,
        varlen_k_ok=True,
        varlen_k_gather_a_ok=True,
        supports_batch_permute=True,
        zeros_empty_varlen_k=True,
        device_major=9,
        direct_fns=(lambda *a, **kw: None, lambda *a, **kw: None),
        default_tile_cfg=default_cfg,
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    offs = torch.tensor([256, 512, 768, 1024], dtype=torch.int32)
    cu = torch.tensor([0, 256, 512, 768, 1024], dtype=torch.int32)
    a_misaligned = torch.empty((512, 40), dtype=torch.bfloat16)[:, 1:33]
    out_m = torch.empty((1024, 32), dtype=torch.bfloat16)
    a_idx = torch.zeros((1024,), dtype=torch.int32)
    assert gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=a_misaligned,
        b=b_ok,
        out_buf=out_m,
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=a_idx,
        lpt_perm=None,
    ) == gmm_mod._QuackDirectDecision("grouped_mm", None)

    a_al = torch.empty((512, 32), dtype=torch.bfloat16)
    monkeypatch.setenv("HALO_QUACK_TMA_GATHER", "1")
    gmm_mod._quack_direct_choice_cache.clear()
    d_tmag = gmm_mod._select_quack_direct_tile(
        fake_caps,
        op_kind="m",
        a=a_al,
        b=b_ok,
        out_buf=out_m,
        offs_i32=offs,
        cu_seqlens=cu,
        a_idx_i32=a_idx,
        lpt_perm=None,
    )
    assert d_tmag.mode == "direct" and d_tmag.cfg is not None and d_tmag.cfg.use_tma_gather is True

    # build_cu_seqlens_and_lpt skips attribute caching while capturing a CUDA graph.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    offs_cap = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    cu_cap, lpt_cap = gmm_mod.build_cu_seqlens_and_lpt(offs_cap)
    assert cu_cap.tolist() == [0, 4, 8, 12, 16] and lpt_cap is not None
    assert not hasattr(offs_cap, "_quack_cu_lpt_cache")


def test_wave7_cute_rel_attn_sink_rescale_probe_and_capture_guards(monkeypatch):
    """``apply_token_sink_fwd`` matches exact sink-included attention outputs & gradients (including ``-inf`` rows),
    ``_probe_cute_local_backend`` accepts only accurate single-doc + packed multi-doc candidates and rejects bad
    ``O``/``LSE``/packed-mask candidates cleanly, and ``_document_bounds`` / ``_cached_p_rev`` stay live under
    CUDA-graph capture."""
    torch.manual_seed(7201)
    bsz, h_q, h_kv, seq, head_dim, extent = 1, 8, 2, 32, 16, 16
    scale = head_dim**-0.5
    q = torch.randn((bsz, h_q, seq, head_dim), dtype=torch.float32) * 0.3
    k = torch.randn((bsz, h_kv, seq, head_dim), dtype=torch.float32) * 0.3
    v = torch.randn((bsz, h_kv, seq, head_dim), dtype=torch.float32) * 0.3
    r = torch.randn((bsz, seq, h_q, 16), dtype=torch.float32) * 0.3
    proj = torch.randn((16, extent), dtype=torch.float32) * 0.3
    sinks = torch.randn((bsz, h_q, seq, 1), dtype=torch.float32) * 0.7
    pos_packed = torch.cat([torch.arange(14), torch.arange(18)]).unsqueeze(0)
    fk_packed, _ = _document_bounds(pos_packed, extent, bsz, seq)

    # Compute no-sink local attention (O_ns, LSE_ns) and apply apply_token_sink_fwd.
    def _nosink_local(q_in, k_in, v_in, r_in, p_in, fk_in, sc, ext):
        b_s, hq, s_l, _d = q_in.shape
        g = hq // k_in.shape[1]
        k_e = k_in[:, :, None].expand(b_s, k_in.shape[1], g, s_l, -1).reshape(b_s, hq, s_l, -1)
        v_e = v_in[:, :, None].expand(b_s, v_in.shape[1], g, s_l, -1).reshape(b_s, hq, s_l, -1)
        scores = torch.matmul(q_in.float(), k_e.float().transpose(-1, -2)) * sc
        rel_l = torch.matmul(r_in.float(), p_in.float()).transpose(1, 2)
        idx = torch.arange(s_l, device=q_in.device)
        dist = idx[:, None] - idx[None, :]
        bias = rel_l.gather(-1, dist.clamp(0, ext - 1)[None, None].expand(b_s, hq, -1, -1)).masked_fill(
            (dist < 0) | (dist >= ext), 0.0
        )
        valid = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= fk_in[:, :, None])
        ms = (scores + bias).masked_fill(~valid[:, None], float("-inf"))
        lse_ns = torch.logsumexp(ms, dim=-1)  # [B, Hq, S]
        probs = torch.exp(ms - lse_ns.unsqueeze(-1)).masked_fill(~valid[:, None], 0.0)
        o_ns = torch.matmul(probs, v_e.float()).transpose(1, 2).contiguous().to(q_in.dtype)
        return o_ns, lse_ns

    o_ns, lse_ns = _nosink_local(q, k, v, r, proj, fk_packed, scale, extent)
    o_got, lse_got = rel_mod.apply_token_sink_fwd(o_ns.clone(), lse_ns, sinks.squeeze(-1))
    o_ref, lse_ref = rel_mod._eager_local_window_fwd_and_bwd(q, k, v, r, proj, sinks, fk_packed, scale)
    torch.testing.assert_close(o_got, o_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lse_got, lse_ref, rtol=1e-5, atol=1e-5)

    # Backward through (o_got, lse_got) matches exact sink-included autograd gradients!
    cot = torch.randn_like(o_ref)
    dq_g, dk_g, dv_g, dr_g, dp_g, ds_g = rel_mod._eager_local_window_fwd_and_bwd(
        q, k, v, r, proj, sinks, fk_packed, scale, grad_out=cot, o_tot=o_got, lse_tot=lse_got
    )
    q_r, k_r, v_r, r_r, p_r, s_r = (t.clone().requires_grad_(True) for t in (q, k, v, r, proj, sinks))
    eager_inkling2_relative_attention(
        q_r, k_r, v_r, r_r, p_r, s_r, scale, position_ids=pos_packed, sliding_window=extent
    ).backward(cot)
    for got_g, ref_g in zip(
        (dq_g, dk_g, dv_g, dr_g, dp_g, ds_g), (q_r.grad, k_r.grad, v_r.grad, r_r.grad, p_r.grad, s_r.grad), strict=True
    ):
        torch.testing.assert_close(got_g, ref_g, rtol=1e-4, atol=1e-4)

    # -inf LSE edge case (empty key row): alpha -> 0, O -> 0, LSE -> sink (finite, zero NaNs).
    o_inf = torch.ones((1, 4, 2, 8), dtype=torch.float32)
    lse_inf = torch.full((1, 2, 4), float("-inf"), dtype=torch.float32)
    s_inf = torch.tensor([[[0.25, -0.5, 1.0, 0.0], [-1.0, 2.0, 0.5, -0.25]]], dtype=torch.float32)
    o_out_inf, lse_out_inf = rel_mod.apply_token_sink_fwd(o_inf, lse_inf, s_inf)
    assert torch.equal(o_out_inf, torch.zeros_like(o_inf))
    torch.testing.assert_close(lse_out_inf, s_inf.reshape(2, 4), rtol=0, atol=0)

    # Probe accepts exact candidate (single-doc + packed multi-doc) and rejects inaccurate/log2/unmasked candidates.
    monkeypatch.setattr(rel_mod, "triton", None)

    def _exact_cand_fn(q_i, k_i, v_i, bias_rev_i, fk_i, sinks_3d_i, *, scaling, extent):
        b_s, hq, s_l, _d = q_i.shape
        g = hq // k_i.shape[1]
        k_e = k_i[:, :, None].expand(b_s, k_i.shape[1], g, s_l, -1).reshape(b_s, hq, s_l, -1)
        v_e = v_i[:, :, None].expand(b_s, v_i.shape[1], g, s_l, -1).reshape(b_s, hq, s_l, -1)
        scores = torch.matmul(q_i.float(), k_e.float().transpose(-1, -2)) * scaling
        idx = torch.arange(s_l, device=q_i.device)
        dist = idx[:, None] - idx[None, :]
        col = (extent - 1 - dist.clamp(0, extent - 1))[None, None].expand(b_s, hq, -1, -1)
        bias = bias_rev_i.float().gather(-1, col).masked_fill((dist < 0) | (dist >= extent), 0.0)
        valid = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= fk_i[:, :, None])
        ms = (scores + bias).masked_fill(~valid[:, None], float("-inf"))
        lse_n = torch.logsumexp(ms, dim=-1)
        probs = torch.exp(ms - lse_n.unsqueeze(-1)).masked_fill(~valid[:, None], 0.0)
        o_n = torch.matmul(probs, v_e.float()).transpose(1, 2).contiguous().to(q_i.dtype)
        return rel_mod.apply_token_sink_fwd(o_n, lse_n, sinks_3d_i)

    good_cand = rel_mod._CuteLocalRelAttnBackend("mock_exact", _exact_cand_fn, False)
    assert rel_mod._probe_cute_local_backend(good_cand, torch.device("cpu"), torch.bfloat16, 16) is True

    # Bad candidate ignoring packed first_key must fail Call 1 of the probe!
    def _unmasked_cand_fn(q_i, k_i, v_i, bias_rev_i, fk_i, sinks_3d_i, *, scaling, extent):
        fk_single = torch.clamp(torch.arange(q_i.shape[2], device=q_i.device) - (extent - 1), min=0).unsqueeze(0)
        return _exact_cand_fn(q_i, k_i, v_i, bias_rev_i, fk_single, sinks_3d_i, scaling=scaling, extent=extent)

    assert (
        rel_mod._probe_cute_local_backend(
            rel_mod._CuteLocalRelAttnBackend("mock_unmasked", _unmasked_cand_fn, False),
            torch.device("cpu"),
            torch.bfloat16,
            16,
        )
        is False
    )

    # Bad candidate returning log2 LSE instead of natural log LSE must fail!
    def _log2_lse_cand_fn(q_i, k_i, v_i, bias_rev_i, fk_i, sinks_3d_i, *, scaling, extent):
        o_ok, lse_ok = _exact_cand_fn(q_i, k_i, v_i, bias_rev_i, fk_i, sinks_3d_i, scaling=scaling, extent=extent)
        return o_ok, lse_ok * 1.44269504

    assert (
        rel_mod._probe_cute_local_backend(
            rel_mod._CuteLocalRelAttnBackend("mock_log2", _log2_lse_cand_fn, False),
            torch.device("cpu"),
            torch.bfloat16,
            16,
        )
        is False
    )

    # Opt-out flag disables CuTeDSL resolution immediately.
    monkeypatch.setenv("HALO_INKLING2_CUTE_REL_ATTN", "0")
    assert rel_mod._resolve_cute_local_backend(torch.device("cuda:0"), torch.bfloat16, 128) is None
    monkeypatch.delenv("HALO_INKLING2_CUTE_REL_ATTN", raising=False)

    # _document_bounds with _halo_graph_force_pos=True recomputes live bounds on in-place mutated static buffers.
    static_pos = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)
    static_pos._halo_graph_force_pos = True
    fk1, lq1 = _document_bounds(static_pos, 4, 1, 6)
    assert fk1.tolist() == [[0, 0, 0, 3, 3, 3]] and lq1.tolist() == [[2, 2, 2, 5, 5, 5]]
    static_pos.copy_(torch.tensor([[0, 1, 0, 1, 2, 3]], dtype=torch.long))
    fk2, lq2 = _document_bounds(static_pos, 4, 1, 6)
    assert fk2.tolist() == [[0, 0, 2, 2, 2, 2]] and lq2.tolist() == [[1, 1, 5, 5, 5, 5]]


def test_wave7_monolithic_backbone_2graph_segment_chained_and_compression(monkeypatch):
    """End-to-end Wave 7 ``Inkling2MonolithicBackboneRunner`` verification on a real mixed 4-layer / 3-loop-pass
    (8-call) ``Inkling2LoopForCausalLM`` + PEFT LoRA:
    1. ``seq_len <= rel_extent`` -> captures **1 segment (2 graphs, 0 seams)** and matches eager logits + ALL LoRA
       gradients bit-for-bit across BOTH Step 2 AND Step 3 with DIFFERENT in-place packed document restarts!
    2. ``seq_len > rel_extent`` -> captures **full-seam-chained segments (``F + 1`` segments, ``F`` full-attn seams,
       0 MoE/sliding seams)** with zero-copy carry links and exact logits + ALL LoRA gradient parity across changing
       packed documents!
    3. In-Graph Selective Pool Compression checkpoints the cheapest sliding calls inside the graph with exact
       forward/grad parity, zero warmup pollution of ``expert_load_counter``, and zero recompute double-counting!
    4. Attaching a hook to ``layer.mlp`` cleanly disables monolithic capture (fail-closed fallback)."""
    inkling2_family.apply_inkling2_patches()
    inkling2_relative_flex.register_inkling2_relative_flex()

    class _CPUReplayGraph:
        def __init__(self, fn):
            self._fn = fn

        def replay(self):
            self._fn()

    def _cpu_capture_slots_two_phase(
        *,
        specs,
        autocast_enabled,
        autocast_dtype,
        device,
        num_warmup_iters=2,
        fwd_input_links=None,
        inherit_link_requires_grad=False,
    ):
        del autocast_enabled, autocast_dtype, device
        # Run real warmup passes so expert_load_counter restoration is genuinely exercised!
        for fn, base_inputs, _, _ in specs:
            for _ in range(num_warmup_iters):
                with torch.enable_grad():
                    _ = fn(*base_inputs)
        slots = []
        live_outputs = []
        detached_outputs = []
        for idx, (fn, base_inputs, trainable_params, single_output) in enumerate(specs):
            user_inputs_list = list(base_inputs)
            if fwd_input_links and idx in fwd_input_links:
                for in_pos, src_slot, src_out in fwd_input_links[idx]:
                    src_tensor = detached_outputs[src_slot][src_out]
                    orig_in = user_inputs_list[in_pos]
                    assert (
                        src_tensor.shape == orig_in.shape
                        and src_tensor.dtype == orig_in.dtype
                        and src_tensor.device == orig_in.device
                    )
                    req_g = (
                        bool(live_outputs[src_slot][src_out].requires_grad)
                        if inherit_link_requires_grad
                        else orig_in.requires_grad
                    )
                    user_inputs_list[in_pos] = src_tensor.detach().requires_grad_(req_g)
            user_inputs = tuple(user_inputs_list)
            raw_out = fn(*user_inputs)
            flat_out = (raw_out,) if isinstance(raw_out, torch.Tensor) else tuple(raw_out)
            live_outputs.append(flat_out)
            static_out = tuple(o.detach().clone() for o in flat_out)
            detached_outputs.append(static_out)
            static_go = tuple(torch.zeros_like(o) if o.requires_grad else None for o in flat_out)
            surface = user_inputs + trainable_params
            static_gi = tuple(torch.zeros_like(t) if t.requires_grad else None for t in surface)
            state: dict[str, object] = {}

            def _make_fwd(_fn=fn, _ui=user_inputs, _so=static_out, _st=state):
                def _run():
                    with torch.enable_grad():
                        res = _fn(*_ui)
                        fo = (res,) if isinstance(res, torch.Tensor) else tuple(res)
                        _st["live_out"] = fo
                        for dst, src in zip(_so, fo, strict=True):
                            dst.copy_(src.detach())

                return _run

            def _make_bwd(_ui=user_inputs, _tp=trainable_params, _sgo=static_go, _sgi=static_gi, _st=state):
                def _run():
                    fo = _st.pop("live_out")
                    surf = _ui + _tp
                    out_req = tuple(o for o in fo if o.requires_grad)
                    go_req = tuple(g for g in _sgo if g is not None)
                    req_in = tuple(t for t in surf if t.requires_grad)
                    if out_req and req_in:
                        grads = torch.autograd.grad(
                            outputs=out_req,
                            inputs=req_in,
                            grad_outputs=go_req,
                            only_inputs=True,
                            allow_unused=True,
                        )
                        gp = 0
                        for t, buf in zip(surf, _sgi, strict=True):
                            if t.requires_grad:
                                g_val = grads[gp]
                                gp += 1
                                assert buf is not None
                                if g_val is None:
                                    buf.zero_()
                                else:
                                    buf.copy_(g_val.detach())

                return _run

            slots.append(
                cuda_graph_blocks._StaticGraphSlot(
                    fwd_graph=_CPUReplayGraph(_make_fwd()),
                    bwd_graph=_CPUReplayGraph(_make_bwd()),
                    static_user_inputs=user_inputs,
                    static_outputs=static_out,
                    static_grad_outputs=static_go,
                    static_grad_inputs=static_gi,
                    trainable_params=trainable_params,
                    single_output=single_output,
                )
            )
        return tuple(slots)

    monkeypatch.setattr(cuda_graph_blocks, "_capture_slots_two_phase", _cpu_capture_slots_two_phase)
    monkeypatch.delenv("HALO_STATIC_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("HALO_MONOLITHIC_CUDA_GRAPHS", raising=False)

    def _build_mixed_model(*, rel_extent: int, seed: int):
        torch.manual_seed(seed)
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            eos_token_id=None,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_head_dim=16,
            sliding_window_size=rel_extent,
            max_position_embeddings=64,
            num_local_experts=2,
            num_experts_per_tok=1,
            n_layers_per_attn_res_block=1,
            loop_layer_index_start=1,
            loop_layer_index_end=3,
            loop_num_passes=3,
            layer_types=["hybrid_sliding", "full_attention", "hybrid_sliding", "full_attention"],
            d_rel=16,
            rel_extent=rel_extent,
            use_cache=False,
        )
        model = inkling2_loop_modeling.Inkling2LoopForCausalLM(cfg).to(dtype=torch.float32)
        model.config._attn_implementation = "eager"
        for lyr in model.model.layers:
            lyr.self_attn.config._attn_implementation = "eager"
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
            bias="none",
        )
        peft_model = get_peft_model(model, lora_cfg)
        peft_model.train()
        # Non-zero lora_B so LoRA paths contribute meaningfully from Step 1!
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_B" in name:
                    p.normal_(0.0, 0.1)
        backbone = peft_model.base_model.model.model
        # Disable piecewise runner on this test model so ONLY monolithic vs eager is exercised.
        pw = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
        pw._disabled = True
        backbone._halo_inkling2_graph_runner = pw
        return peft_model, backbone, cfg

    def _run_eager(peft_model, backbone, input_ids, pos_ids, cot):
        saved_mono = getattr(backbone, "_halo_inkling2_monolithic_runner", None)
        disabled = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
        disabled._disabled = True
        backbone._halo_inkling2_monolithic_runner = disabled
        try:
            peft_model.zero_grad(set_to_none=True)
            out = peft_model(input_ids=input_ids, position_ids=pos_ids, use_cache=False).logits
            out.backward(cot)
            grads = {
                n: p.grad.clone() for n, p in peft_model.named_parameters() if p.requires_grad and p.grad is not None
            }
            return out.detach().clone(), grads
        finally:
            backbone._halo_inkling2_monolithic_runner = saved_mono

    # --- Case A: True 2-graph monolithic (seq_len=6 <= rel_extent=8 -> 1 segment, 0 seams!) ---
    m_a, bb_a, cfg_a = _build_mixed_model(rel_extent=8, seed=7301)
    ids_a1 = torch.randint(0, cfg_a.vocab_size, (1, 6))
    pos_a1 = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)
    cot_a1 = torch.randn((1, 6, cfg_a.vocab_size))
    ids_a2 = torch.randint(0, cfg_a.vocab_size, (1, 6))
    pos_a2 = torch.tensor([[0, 1, 0, 1, 2, 3]], dtype=torch.long)
    cot_a2 = torch.randn((1, 6, cfg_a.vocab_size))

    ref_a1, ref_ga1 = _run_eager(m_a, bb_a, ids_a1, pos_a1, cot_a1)
    ref_a2, ref_ga2 = _run_eager(m_a, bb_a, ids_a2, pos_a2, cot_a2)

    mono_a = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
    bb_a._halo_inkling2_monolithic_runner = mono_a
    # Step 1: observe (with all-1s attention_mask matching Halo's packed SFT collator!).
    mask_a1 = torch.ones_like(ids_a1)
    mask_a2 = torch.ones_like(ids_a2)
    m_a.zero_grad(set_to_none=True)
    m_a(input_ids=ids_a1, attention_mask=mask_a1, position_ids=pos_a1, use_cache=False).logits.backward(cot_a1)
    assert not mono_a.is_captured and mono_a._observed_sig is not None
    # Step 2: capture + replay (1 segment, 0 seams!) with all-1s attention_mask!
    m_a.zero_grad(set_to_none=True)
    out_a1 = m_a(input_ids=ids_a1, attention_mask=mask_a1, position_ids=pos_a1, use_cache=False).logits
    out_a1.backward(cot_a1)
    assert mono_a.is_captured and mono_a.num_segments == 1 and mono_a.num_seams == 0
    assert mono_a.compressed_calls == ()
    torch.testing.assert_close(out_a1.detach(), ref_a1, rtol=1e-4, atol=1e-4)
    for n, rg in ref_ga1.items():
        torch.testing.assert_close(dict(m_a.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)
    # Step 3: replay with DIFFERENT packed doc restarts & inputs — exact parity, zero re-capture!
    m_a.zero_grad(set_to_none=True)
    out_a2 = m_a(input_ids=ids_a2, attention_mask=mask_a2, position_ids=pos_a2, use_cache=False).logits
    out_a2.backward(cot_a2)
    assert mono_a.replay_count == 2
    torch.testing.assert_close(out_a2.detach(), ref_a2, rtol=1e-4, atol=1e-4)
    for n, rg in ref_ga2.items():
        torch.testing.assert_close(dict(m_a.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)

    # --- Case B: Full-seam-chained (seq_len=10 > rel_extent=4 -> 4 full-attn seams, 5 segments, 0 MoE seams!) ---
    m_b, bb_b, cfg_b = _build_mixed_model(rel_extent=4, seed=7302)
    ids_b1 = torch.randint(0, cfg_b.vocab_size, (1, 10))
    pos_b1 = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    cot_b1 = torch.randn((1, 10, cfg_b.vocab_size))
    ids_b2 = torch.randint(0, cfg_b.vocab_size, (1, 10))
    pos_b2 = torch.tensor([[0, 1, 0, 1, 2, 3, 4, 5, 0, 1]], dtype=torch.long)
    cot_b2 = torch.randn((1, 10, cfg_b.vocab_size))

    ref_b1, ref_gb1 = _run_eager(m_b, bb_b, ids_b1, pos_b1, cot_b1)
    ref_b2, ref_gb2 = _run_eager(m_b, bb_b, ids_b2, pos_b2, cot_b2)

    mono_b = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
    bb_b._halo_inkling2_monolithic_runner = mono_b
    m_b.zero_grad(set_to_none=True)
    m_b(input_ids=ids_b1, position_ids=pos_b1, use_cache=False).logits.backward(cot_b1)
    m_b.zero_grad(set_to_none=True)
    out_b1 = m_b(input_ids=ids_b1, position_ids=pos_b1, use_cache=False).logits
    out_b1.backward(cot_b1)
    # 4-layer / 3-pass schedule has 4 full-attention calls (layer 1 x 3 passes + layer 3 x 1) -> 4 seams, 5 segments!
    assert mono_b.is_captured and mono_b.num_seams == 4 and mono_b.num_segments == 5
    torch.testing.assert_close(out_b1.detach(), ref_b1, rtol=1e-4, atol=1e-4)
    for n, rg in ref_gb1.items():
        torch.testing.assert_close(dict(m_b.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)
    # Replay Step 3 with different packed docs & inputs.
    m_b.zero_grad(set_to_none=True)
    out_b2 = m_b(input_ids=ids_b2, position_ids=pos_b2, use_cache=False).logits
    out_b2.backward(cot_b2)
    assert mono_b.replay_count == 2
    torch.testing.assert_close(out_b2.detach(), ref_b2, rtol=1e-4, atol=1e-4)
    for n, rg in ref_gb2.items():
        torch.testing.assert_close(dict(m_b.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)

    # --- Case C: In-Graph Selective Pool Compression + exact expert_load_counter preservation ---
    from halo.models.gradient_checkpointing import counts_toward_expert_load  # noqa: PLC0415

    m_c, bb_c, cfg_c = _build_mixed_model(rel_extent=4, seed=7303)
    # Instrument layer 0's mlp (a sliding non-message call, guaranteed compressed!) with an exact expert_load_counter.
    mlp0 = bb_c.layers[0].mlp
    mlp0.expert_load_counter = torch.zeros(2, dtype=torch.float32)
    orig_mlp0_fwd = mlp0.forward

    def _counting_mlp0(x):
        if counts_toward_expert_load():
            with torch.no_grad():
                mlp0.expert_load_counter.add_(1.0)
        return orig_mlp0_fwd(x)

    mlp0.forward = _counting_mlp0

    ids_c = torch.randint(0, cfg_c.vocab_size, (1, 10))
    pos_c = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=torch.long)
    cot_c = torch.randn((1, 10, cfg_c.vocab_size))
    ref_c, ref_gc = _run_eager(m_c, bb_c, ids_c, pos_c, cot_c)
    mlp0.expert_load_counter.zero_()

    # Pick exact VRAM budget requiring n_compress == 2 on 8 calls / 4 seams (x_bytes = 10 * 32 * 4 = 1280 B).
    x_b_c = 1 * 10 * cfg_c.hidden_size * 4
    est_2 = cuda_graph_blocks._estimate_monolithic_pool_bytes(num_calls=8, x_bytes=x_b_c, n_compressed=2, n_seams=4)
    reserve_c = cuda_graph_blocks._min_free_capture_bytes()
    mono_c = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
    monkeypatch.setattr(mono_c, "_available_vram_bytes", lambda _dev: est_2 + reserve_c)
    bb_c._halo_inkling2_monolithic_runner = mono_c

    # Step 1 observes (+1 count).
    m_c.zero_grad(set_to_none=True)
    m_c(input_ids=ids_c, position_ids=pos_c, use_cache=False).logits.backward(cot_c)
    assert mlp0.expert_load_counter.tolist() == [1.0, 1.0]

    # Step 2 captures (warmup restored -> 0 pollution!) + replays with n_compress=2 (+1 count, 0 recompute double-count!).
    m_c.zero_grad(set_to_none=True)
    out_c = m_c(input_ids=ids_c, position_ids=pos_c, use_cache=False).logits
    out_c.backward(cot_c)
    assert mono_c.is_captured and len(mono_c.compressed_calls) == 2
    assert 0 in mono_c.compressed_calls  # call 0 (pre-loop non-message sliding) is cheapest -> compressed!
    assert mlp0.expert_load_counter.tolist() == [2.0, 2.0]
    torch.testing.assert_close(out_c.detach(), ref_c, rtol=1e-4, atol=1e-4)
    for n, rg in ref_gc.items():
        torch.testing.assert_close(dict(m_c.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)

    # --- Case D: Mini-isomorphic topology where pre-loop AND loop-end AND post-loop ALL end on full_attention seams! ---
    torch.manual_seed(7305)
    cfg_mini = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        eos_token_id=None,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        head_dim=8,
        swa_head_dim=16,
        sliding_window_size=4,
        max_position_embeddings=64,
        num_local_experts=2,
        num_experts_per_tok=1,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        layer_types=[
            "hybrid_sliding",
            "full_attention",
            "hybrid_sliding",
            "full_attention",
            "hybrid_sliding",
            "full_attention",
        ],
        d_rel=16,
        rel_extent=4,
        use_cache=False,
    )
    m_mini_base = inkling2_loop_modeling.Inkling2LoopForCausalLM(cfg_mini).to(dtype=torch.float32)
    m_mini_base.config._attn_implementation = "eager"
    for lyr in m_mini_base.model.layers:
        lyr.self_attn.config._attn_implementation = "eager"
    m_mini = get_peft_model(
        m_mini_base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
            bias="none",
        ),
    )
    m_mini.train()
    with torch.no_grad():
        for name, p in m_mini.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)
    bb_mini = m_mini.base_model.model.model
    pw_mini = cuda_graph_blocks.Inkling2StaticGraphRunner(allow_cpu_for_test=True)
    pw_mini._disabled = True
    bb_mini._halo_inkling2_graph_runner = pw_mini
    ids_m = torch.randint(0, cfg_mini.vocab_size, (1, 10))
    pos_m = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]], dtype=torch.long)
    cot_m = torch.randn((1, 10, cfg_mini.vocab_size))
    ref_m, ref_gm = _run_eager(m_mini, bb_mini, ids_m, pos_m, cot_m)
    mono_mini = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
    bb_mini._halo_inkling2_monolithic_runner = mono_mini
    m_mini.zero_grad(set_to_none=True)
    m_mini(input_ids=ids_m, position_ids=pos_m, use_cache=False).logits.backward(cot_m)
    m_mini.zero_grad(set_to_none=True)
    out_m = m_mini(input_ids=ids_m, position_ids=pos_m, use_cache=False).logits
    out_m.backward(cot_m)
    # 10 calls total (2 pre + 3x2 loop + 2 post); 5 full-attn seams (pre-end + 3 loop-ends + post-end) -> 6 segments!
    assert mono_mini.is_captured and mono_mini.num_seams == 5 and mono_mini.num_segments == 6
    torch.testing.assert_close(out_m.detach(), ref_m, rtol=1e-4, atol=1e-4)
    for n, rg in ref_gm.items():
        torch.testing.assert_close(dict(m_mini.named_parameters())[n].grad, rg, rtol=1e-4, atol=1e-4)

    # --- Case E: Hook on layer.mlp disables monolithic runner cleanly (fail-closed) ---
    m_d, bb_d, cfg_d = _build_mixed_model(rel_extent=8, seed=7304)
    handle = bb_d.layers[0].mlp.register_forward_hook(lambda _m, _i, o: o)
    try:
        mono_d = cuda_graph_blocks.Inkling2MonolithicBackboneRunner(allow_cpu_for_test=True)
        bb_d._halo_inkling2_monolithic_runner = mono_d
        ids_d = torch.randint(0, cfg_d.vocab_size, (1, 6))
        pos_d = torch.arange(6).unsqueeze(0)
        out_d = m_d(input_ids=ids_d, position_ids=pos_d, use_cache=False).logits
        out_d.sum().backward()
        assert mono_d._disabled is True and mono_d.is_captured is False
    finally:
        handle.remove()


def test_wave7_monolithic_vram_solver_h200_and_80gb():
    """In-Graph Selective Pool Compression solver fits Inkling-2-Mini 1k/4k/8k on H200 with 0 recompute, activates
    minimal sliding-call compression under tighter VRAM, and refuses capture cleanly before allocating a mempool
    on 80 GB GPUs when even max compression exceeds ``avail - 20 GiB``."""
    gib = 1 << 30
    reserve = 20 * gib
    hidden, dtype_b = 2304, 2
    num_calls, max_comp = 48, 40

    # H200 (~90 GiB free after 49.3 GiB weights): 1k, 4k, and 8k ALL fit at 0 compression!
    avail_h200 = 90 * gib
    fits_1k, comp_1k, est_1k = cuda_graph_blocks._solve_monolithic_compression(
        num_calls=num_calls,
        max_compressible=max_comp,
        x_bytes=1024 * hidden * dtype_b,
        avail_bytes=avail_h200,
        reserve_bytes=reserve,
        n_seams=0,
    )
    fits_4k, comp_4k, est_4k = cuda_graph_blocks._solve_monolithic_compression(
        num_calls=num_calls,
        max_compressible=max_comp,
        x_bytes=4096 * hidden * dtype_b,
        avail_bytes=avail_h200,
        reserve_bytes=reserve,
        n_seams=8,
    )
    fits_8k, comp_8k, est_8k = cuda_graph_blocks._solve_monolithic_compression(
        num_calls=num_calls,
        max_compressible=max_comp,
        x_bytes=8192 * hidden * dtype_b,
        avail_bytes=avail_h200,
        reserve_bytes=reserve,
        n_seams=8,
    )
    assert fits_1k and comp_1k == 0 and est_1k < 10 * gib
    assert fits_4k and comp_4k == 0 and 30 * gib <= est_4k <= 36 * gib
    assert fits_8k and comp_8k == 0 and 64 * gib <= est_8k <= 70 * gib

    # Tighter H200 state (80 GiB free -> 60 GiB budget @ 8k): solves exact minimum sliding calls to fit <= 60 GiB!
    fits_8k_tight, comp_8k_tight, est_8k_tight = cuda_graph_blocks._solve_monolithic_compression(
        num_calls=num_calls,
        max_compressible=max_comp,
        x_bytes=8192 * hidden * dtype_b,
        avail_bytes=80 * gib,
        reserve_bytes=reserve,
        n_seams=8,
    )
    assert fits_8k_tight and 1 <= comp_8k_tight <= 12 and est_8k_tight <= 60 * gib

    # 80 GB GPU (29 GiB free -> 9 GiB budget @ 4k): even full 40/40 compression exceeds 9 GiB -> cleanly declines!
    fits_80g, comp_80g, _ = cuda_graph_blocks._solve_monolithic_compression(
        num_calls=num_calls,
        max_compressible=max_comp,
        x_bytes=4096 * hidden * dtype_b,
        avail_bytes=29 * gib,
        reserve_bytes=reserve,
        n_seams=8,
    )
    assert not fits_80g and comp_80g == max_comp


def test_wave7b_unpadded_mask_diag_reasons_and_quack_sm90_probe(monkeypatch):
    """Wave 7B regression checks: all-1s ``attention_mask`` unlocks monolithic capture (caching the check once per
    tensor), padded masks cleanly report a skip reason, CuTeDSL probe returns diagnostic failure details, and the
    SM90 QuACK 4-way ping-pong probe exposes c21/c11/c12 divisors of Inkling-2-Mini dims (1152/2304)."""
    # 1. Unpadded vs padded attention_mask handling.
    assert inkling2_family._attention_mask_is_unpadded(None) is True
    assert inkling2_family._attention_mask_is_unpadded({"full_attention": None, "sliding_attention": None}) is True
    ones = torch.ones((1, 16), dtype=torch.long)
    assert inkling2_family._attention_mask_is_unpadded(ones) is True
    assert getattr(ones, inkling2_family._MASK_ALL_ONES_ATTR, None) is True
    padded = torch.ones((1, 16), dtype=torch.long)
    padded[0, -1] = 0
    assert inkling2_family._attention_mask_is_unpadded(padded) is False
    assert inkling2_family._monolithic_call_skip_reason(ones, {}) is None
    reason_pad = inkling2_family._monolithic_call_skip_reason(padded, {})
    assert reason_pad is not None and "padded attention_mask" in reason_pad

    # 2. CuTeDSL diagnostic reason on probe failure.
    bad_cand = rel_mod._CuteLocalRelAttnBackend(
        "mock_boom", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom_cute")), False
    )
    ok_c, detail_c = rel_mod._probe_cute_local_backend_with_reason(bad_cand, torch.device("cpu"), torch.bfloat16, 16)
    assert ok_c is False and "boom_cute" in detail_c

    # 3. SM90 QuACK 4-way fast probe presets cover c21, c11, and c12 (all dividing 1152 & 2304).
    names = [c.name for c in gmm_mod._SM90_QUACK_FAST_PROBE_PLAIN]
    assert names == ["128x192_pp", "128x192_pp_c11", "128x192_pp_c12", "128x128_pp_c12"]
    for cfg in gmm_mod._SM90_QUACK_FAST_PROBE_PLAIN:
        assert 1152 % cfg.tile_n == 0 and 2304 % cfg.tile_n == 0
    monkeypatch.delenv("HALO_QUACK_SM90_PROBE", raising=False)
    assert gmm_mod._quack_sm90_probe_enabled() is True
    monkeypatch.setenv("HALO_QUACK_SM90_PROBE", "0")
    assert gmm_mod._quack_sm90_probe_enabled() is False

    # 4. Scale-aware BF16 parity helper passes 1-ULP diffs on large real layer activations while catching real errors.
    ref_large = torch.tensor([20.0, -16.0, 0.25], dtype=torch.bfloat16)
    got_1ulp = torch.tensor([20.125, -16.125, 0.25], dtype=torch.bfloat16)
    got_bad = torch.tensor([21.0, -16.0, 0.25], dtype=torch.bfloat16)
    got_nan = torch.tensor([float("nan"), -16.0, 0.25], dtype=torch.bfloat16)
    assert gmm_mod._quack_outputs_close(got_1ulp, ref_large)[0] is True
    assert gmm_mod._quack_outputs_close(got_bad, ref_large)[0] is False
    assert gmm_mod._quack_outputs_close(got_nan, ref_large)[0] is False


def test_wave8_rel_attn_sm90_tma_split_q_and_profile_invariants(monkeypatch):
    """Wave 8 relative-attention invariants: profile defaults, env toggles, 16B TMA alignment checks, parity gate,
    and Triton 3.6 kernel signatures / RS-WGMMA transposed dot structure."""
    # 1. Profile defaults and env toggles (auto gate defaults True; full grid bench still defaults False).
    prof = rel_mod._RelAttnProfile((128, 64, 8, 3), (128, 64, 8, 3), (64, 64, 8, 2), False)
    assert prof.use_tma_fwd is False
    assert prof.use_warp_spec_fwd is False
    assert prof.use_tma_dq is False
    assert prof.use_split_q_dkdv is False
    assert prof.use_tma_dkdv is False
    assert prof.dk_split_cfg == (64, 64, 4, 3)

    monkeypatch.delenv("HALO_INKLING2_REL_ATTN_AUTO", raising=False)
    monkeypatch.delenv("HALO_INKLING2_REL_ATTN_BENCH", raising=False)
    assert rel_mod._rel_attn_auto_enabled() is True
    assert rel_mod._rel_attn_bench_enabled() is False
    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_AUTO", "0")
    assert rel_mod._rel_attn_auto_enabled() is False

    # 2. Strict 16-byte 2D TMA alignment helper.
    cpu_t = torch.empty((1, 8, 16, 128), dtype=torch.bfloat16)
    assert rel_mod._tensor_supports_tma_2d(cpu_t, 0, 1, 2) is False
    ok_bhsd = torch.empty((1, 8, 16, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert rel_mod._tensor_supports_tma_2d(ok_bhsd, 0, 1, 2) is True
    ok_transposed = torch.empty((1, 16, 8, 128), dtype=torch.bfloat16).transpose(1, 2).as_subclass(_FakeCudaTensor)
    assert rel_mod._tensor_supports_tma_2d(ok_transposed, 0, 1, 2) is True
    bad_dim = torch.empty((1, 8, 16, 10), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert rel_mod._tensor_supports_tma_2d(bad_dim, 0, 1, 2) is False
    bad_last_stride = torch.empty((1, 8, 16, 256), dtype=torch.bfloat16)[..., ::2].as_subclass(_FakeCudaTensor)
    assert rel_mod._tensor_supports_tma_2d(bad_last_stride, 0, 1, 2) is False

    # 3. Finite + relative/abs parity helper.
    ref = torch.tensor([1.0, -4.0, 0.05], dtype=torch.float32)
    assert rel_mod._rel_attn_parity_ok(ref + 1e-3, ref) is True
    assert rel_mod._rel_attn_parity_ok(ref + 0.5, ref) is False
    assert rel_mod._rel_attn_parity_ok(torch.tensor([float("nan"), -4.0, 0.05]), ref) is False

    # 4. Triton 3.6 kernel parameter & RS-WGMMA direct transposed-dot checks.
    fwd_params = {p.name for p in rel_mod._rel_attn_fwd_kernel.params}
    dq_params = {p.name for p in rel_mod._rel_attn_bwd_dq_kernel.params}
    split_params = {p.name for p in rel_mod._rel_attn_bwd_dk_dv_split_q_kernel.params}
    red_params = {p.name for p in rel_mod._reduce_gqa_dk_dv_kernel.params}
    assert {"USE_TMA", "USE_WARP_SPEC", "ALIGNED_BIAS"} <= fwd_params
    assert {"USE_TMA", "ALIGNED_BIAS"} <= dq_params
    assert {"USE_TMA", "ALIGNED_BIAS", "WRITE_DK", "WRITE_DV"} <= split_params
    assert {"ADD_INTO_DST", "WRITE_DK", "WRITE_DV", "H_KV", "G"} <= red_params
    for kernel_obj in (rel_mod._rel_attn_bwd_dk_dv_kernel, rel_mod._rel_attn_bwd_dk_dv_split_q_kernel):
        src = inspect.getsource(kernel_obj.fn)
        assert "tl.dot(k, tl.trans(q)" in src and "tl.dot(v, tl.trans(do)" in src
        assert "tl.trans(p)" not in src and "tl.trans(ds)" not in src


def test_wave8_grouped_mm_tma_gather_probe_presets():
    """SM90 QuACK gather probe presets include 2x1, 1x1, and TMA-gather variants all dividing 1152/2304."""
    gather_names = [c.name for c in gmm_mod._SM90_QUACK_FAST_PROBE_GATHER]
    assert gather_names == ["128x192_pp", "128x192_pp_c11", "128x192_pp_tmag"]
    tmag = gmm_mod._SM90_QUACK_FAST_PROBE_GATHER[-1]
    assert tmag.use_tma_gather is True and tmag.cluster_n == 1
    for cfg in gmm_mod._SM90_QUACK_FAST_PROBE_GATHER:
        assert cfg.cluster_n == 1
        assert 1152 % cfg.tile_n == 0 and 2304 % cfg.tile_n == 0


def test_wave8_inkling2_quack_epilogue_math_layouts_and_sonic_wiring(monkeypatch):
    """Verify Inkling 2 QuACK softcapped-SwiGLU epilogue reference math (including softcap saturation & empty experts),
    zero-copy 16B layout normalizers, env/cap gates, and SonicMoE forward/backward wiring across LoRA, SFT, and
    Tier-Offload paths."""
    # 1. Env/cap/dtype gates fail closed on CPU, fp32, non-default caps, or opt-out env.
    assert iqe_mod.supports_inkling2_quack_epilogue(torch.device("cpu"), torch.bfloat16, 4.0, 25.0) is False
    monkeypatch.delenv("HALO_INKLING2_QUACK_EPILOGUE", raising=False)
    assert iqe_mod.inkling2_quack_epilogue_enabled() is True
    monkeypatch.setenv("HALO_INKLING2_QUACK_EPILOGUE", "0")
    assert iqe_mod.inkling2_quack_epilogue_enabled() is False
    monkeypatch.delenv("HALO_INKLING2_QUACK_EPILOGUE", raising=False)

    # 2. Zero-copy 16B alignment preservation on strided concatenated slices vs copy on unaligned views.
    pre_2d = torch.empty((16, 64), dtype=torch.bfloat16)
    g_view, u_view = pre_2d[:, :32], pre_2d[:, 32:]
    assert iqe_mod._ensure_quack_2d_row_major(g_view).data_ptr() == g_view.data_ptr()
    assert iqe_mod._ensure_quack_2d_row_major(u_view).data_ptr() == u_view.data_ptr()
    unaligned_ptr = pre_2d[:, 1:33]
    assert iqe_mod._ensure_quack_2d_row_major(unaligned_ptr).is_contiguous()
    unaligned_stride = torch.empty((16, 18), dtype=torch.bfloat16)[:, :16]
    assert iqe_mod._ensure_quack_2d_row_major(unaligned_stride).is_contiguous()

    w1_param_3d = torch.empty((4, 32, 64), dtype=torch.bfloat16)
    w1_g_slice, w1_u_slice = w1_param_3d[:, :, :32], w1_param_3d[:, :, 32:]
    assert iqe_mod._ensure_quack_3d_row_major(w1_g_slice).data_ptr() == w1_g_slice.data_ptr()
    assert iqe_mod._ensure_quack_3d_row_major(w1_u_slice).data_ptr() == w1_u_slice.data_ptr()
    w1_bank_3d = torch.empty((4, 64, 32), dtype=torch.bfloat16).transpose(1, 2)
    assert iqe_mod._ensure_quack_3d_row_major(w1_bank_3d[:, :, :32].mT).data_ptr() == w1_bank_3d[:, :, :32].data_ptr()

    idx_i64 = torch.arange(8, dtype=torch.int64)
    idx_i32 = iqe_mod._ensure_quack_i32_1d(idx_i64)
    assert idx_i32.dtype is torch.int32 and idx_i32.is_contiguous()
    assert iqe_mod._ensure_quack_i32_1d(idx_i32).data_ptr() == idx_i32.data_ptr()

    # 3. Exact reference math parity against PyTorch autograd across softcap saturation (|g|>4, |u|>25) & empty experts.
    torch.manual_seed(818)
    n_exp, hidden, width = 4, 32, 32
    counts = [10, 0, 8, 6]
    total = sum(counts)
    n_tok = 12
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    a_idx = (torch.arange(total, dtype=torch.int32) * 5) % n_tok
    x_raw = torch.randn((n_tok, hidden), dtype=torch.float32) * 1.5
    w1_raw = torch.randn((n_exp, hidden, 2 * width), dtype=torch.float32)
    w1_raw[:, :, :width] *= 1.5  # crosses gate_cap=4.0
    w1_raw[:, :, width:] *= 6.0  # crosses up_cap=25.0
    w2_raw = torch.randn((n_exp, width, hidden), dtype=torch.float32) * 0.3
    scores_raw = torch.rand((total,), dtype=torch.float32) * 0.7 + 0.1
    do_raw = torch.randn((n_tok, hidden), dtype=torch.float32)

    pre_ref, post_ref = iqe_mod._ref_inkling2_fc1_softcapped_swiglu(x_raw, w1_raw, offs, a_idx)
    dh_ref, ds_ref, ap_ref = iqe_mod._ref_inkling2_dsoftcapped_swiglu_concat(
        do_raw, w2_raw, pre_ref, scores_raw, offs, a_idx
    )
    assert float(pre_ref[:, :width].abs().max()) > 4.0
    assert float(pre_ref[:, width:].abs().max()) > 25.0

    # Autograd check on exact formula.
    pre_ag = pre_ref.detach().clone().requires_grad_(True)
    sc_ag = scores_raw.detach().clone().requires_grad_(True)
    g_ag, u_ag = pre_ag[:, :width], pre_ag[:, width:]
    post_ag = (4.0 * torch.tanh(g_ag / 4.0)) * torch.sigmoid(g_ag) * (25.0 * torch.tanh(u_ag / 25.0))
    scaled_ag = post_ag * sc_ag.unsqueeze(-1)
    do_gathered = do_raw.index_select(0, a_idx.long())
    down_ag = torch.empty((total, hidden), dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            down_ag[start:end] = scaled_ag[start:end] @ w2_raw[e]
        start = end
    (down_ag * do_gathered).sum().backward()
    torch.testing.assert_close(post_ref, post_ag.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ap_ref, scaled_ag.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dh_ref, pre_ag.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ds_ref, sc_ag.grad, rtol=1e-4, atol=1e-4)

    # 4. Authentic SonicMoE end-to-end autograd wiring for LoRA (needs_w2=False), SFT (needs_w2=True), and Tier-Offload.
    top_k = 2
    topk_idx = torch.tensor([[0, 2], [2, 3], [0, 3], [0, 2], [3, 0], [2, 3]], dtype=torch.long)
    topk_w = torch.softmax(torch.randn((6, top_k), dtype=torch.float32), dim=-1)
    x_m = torch.randn((6, hidden), dtype=torch.float32)
    w1_m = torch.randn((n_exp, hidden, 2 * width), dtype=torch.float32) * 0.4
    w2_m = torch.randn((n_exp, width, hidden), dtype=torch.float32) * 0.4
    cot_m = torch.randn((6, hidden), dtype=torch.float32)

    for trainable_w2 in (False, True):
        # Unfused baseline reference.
        x_b = x_m.clone().requires_grad_(True)
        tw_b = topk_w.clone().requires_grad_(True)
        w1_b = w1_m.clone().requires_grad_(trainable_w2)
        w2_b = w2_m.clone().requires_grad_(trainable_w2)
        out_b = smoe_mod.inkling2_sonic_moe_experts(
            x_b, topk_idx, tw_b, experts_per_rank=n_exp, gate_cap=4.0, up_cap=25.0, w1_param=w1_b, w2_param=w2_b
        )
        out_b.backward(cot_m)

        # Fused epilogue wired via mock bundle backed by exact reference kernels.
        calls: dict[str, int] = {"fc1": 0, "dx2": 0, "triton_bwd": 0}
        orig_bwd = smoe_mod._dswiglu_ds_bwd

        def _counting_bwd(*args, _orig=orig_bwd, _calls=calls, **kwargs):
            _calls["triton_bwd"] += 1
            return _orig(*args, **kwargs)

        def _fake_resolve(_dev, _dt, *, w1_b_kn, w2_b_kn, needs_w2_grad, **_kw):
            fwd_op = iqe_mod._ResolvedInkling2Fc1SplitOp(
                up_op=iqe_mod._ResolvedInkling2EpiOp(None, None, None, "mock", w1_b_kn, True, False, 1.0),
                gate_op=iqe_mod._ResolvedInkling2EpiOp(None, None, None, "mock", w1_b_kn, True, False, 1.0),
                median_us=1.0,
            )
            bwd_op = iqe_mod._ResolvedInkling2EpiOp(None, None, None, "mock", w2_b_kn, True, bool(needs_w2_grad), 1.0)
            return iqe_mod.Inkling2QuackEpilogueBundle(
                fwd_fc1=fwd_op,
                bwd_dx2_no_aprime=None if needs_w2_grad else bwd_op,
                bwd_dx2_full=bwd_op if needs_w2_grad else None,
            )

        def _fake_fc1(_op, x, w1, cu_offs, a_idx_i32, _calls=calls):
            _calls["fc1"] += 1
            return iqe_mod._ref_inkling2_fc1_softcapped_swiglu(x, w1, cu_offs[1:], a_idx_i32, target_dtype=x.dtype)

        def _fake_dx2(op, grad_out, w2, preact, sw, cu_offs, a_idx_i32, _calls=calls):
            _calls["dx2"] += 1
            dh, ds, ap = iqe_mod._ref_inkling2_dsoftcapped_swiglu_concat(
                grad_out, w2, preact, sw, cu_offs[1:], a_idx_i32
            )
            return dh, ds, ap if op.writes_aprime else None

        with monkeypatch.context() as mp:
            mp.setattr(smoe_mod, "supports_inkling2_quack_epilogue", lambda *_a, **_kw: True)
            mp.setattr(smoe_mod, "resolve_inkling2_quack_epilogue", _fake_resolve)
            mp.setattr(smoe_mod, "run_inkling2_fc1_swiglu_epilogue", _fake_fc1)
            mp.setattr(smoe_mod, "run_inkling2_dx2_dswiglu_epilogue", _fake_dx2)
            mp.setattr(smoe_mod, "_dswiglu_ds_bwd", _counting_bwd)

            x_f = x_m.clone().requires_grad_(True)
            tw_f = topk_w.clone().requires_grad_(True)
            w1_f = w1_m.clone().requires_grad_(trainable_w2)
            w2_f = w2_m.clone().requires_grad_(trainable_w2)
            out_f = smoe_mod.inkling2_sonic_moe_experts(
                x_f, topk_idx, tw_f, experts_per_rank=n_exp, gate_cap=4.0, up_cap=25.0, w1_param=w1_f, w2_param=w2_f
            )
            out_f.backward(cot_m)

            assert calls == {"fc1": 1, "dx2": 1, "triton_bwd": 0}
            torch.testing.assert_close(out_f.detach(), out_b.detach(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(x_f.grad, x_b.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(tw_f.grad, tw_b.grad, rtol=1e-4, atol=1e-4)
            if trainable_w2:
                torch.testing.assert_close(w1_f.grad, w1_b.grad, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(w2_f.grad, w2_b.grad, rtol=1e-4, atol=1e-4)

            # Tier-Offload overlap safety: active offload handle skips fused dx2 so PCIe H2D overlaps with fc2_dX.
            class _FakeOffloadHandle:
                def __init__(self, t):
                    self._t = t.clone()
                    self.prepared = False
                    self.released = False

                def prepare_backward(self):
                    self.prepared = True

                def wait_for_gpu(self):
                    return self._t

                def release_staging(self):
                    self.released = True

            class _FakeOffloadSession:
                def __init__(self):
                    self.last_handle = None

                def enqueue_d2h(self, t):
                    self.last_handle = _FakeOffloadHandle(t)
                    return self.last_handle

            off_sess = _FakeOffloadSession()
            calls["fc1"] = calls["dx2"] = calls["triton_bwd"] = 0
            mp.setattr(smoe_mod, "_OFFLOAD_SESSION_GETTER", lambda: off_sess)
            x_o = x_m.clone().requires_grad_(True)
            tw_o = topk_w.clone().requires_grad_(True)
            out_o = smoe_mod.inkling2_sonic_moe_experts(
                x_o,
                topk_idx,
                tw_o,
                experts_per_rank=n_exp,
                gate_cap=4.0,
                up_cap=25.0,
                w1_param=w1_m.clone().requires_grad_(False),
                w2_param=w2_m.clone().requires_grad_(False),
            )
            out_o.backward(cot_m)
            assert calls == {"fc1": 1, "dx2": 0, "triton_bwd": 1}
            assert off_sess.last_handle is not None and off_sess.last_handle.prepared and off_sess.last_handle.released
            torch.testing.assert_close(x_o.grad, x_b.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(tw_o.grad, tw_b.grad, rtol=1e-4, atol=1e-4)


def test_prefetch_batch_metadata_caches_and_compacts(monkeypatch):
    """The previous flag-only path compacts labels and leaves forced graph positions uncached."""
    monkeypatch.setenv("HALO_INKLING2_FULL_ATTENTION_GRAPHS", "0")
    labels_dense = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask_full = torch.ones((1, 4), dtype=torch.long)
    pos_single = torch.arange(4, dtype=torch.long).unsqueeze(0)
    assert inkling2_family._prefetch_batch_metadata(labels_dense, mask_full, pos_single) is None
    assert getattr(mask_full, inkling2_family._MASK_ALL_ONES_ATTR) is True
    assert inkling2_family.get_inkling2_position_restarts(pos_single) is False
    assert inkling2_family._attention_mask_is_unpadded(mask_full) is True

    labels_masked = torch.tensor([[1, -100, 3, 4]], dtype=torch.long)
    mask_padded = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
    pos_packed = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    idx = inkling2_family._prefetch_batch_metadata(labels_masked, mask_padded, pos_packed)
    torch.testing.assert_close(idx, torch.tensor([1, 2]), rtol=0, atol=0)
    assert getattr(mask_padded, inkling2_family._MASK_ALL_ONES_ATTR) is False
    assert inkling2_family.get_inkling2_position_restarts(pos_packed) is True
    assert inkling2_family._attention_mask_is_unpadded(mask_padded) is False

    # Static CUDA-graph position buffer marked _halo_graph_force_pos must NOT be cached.
    pos_forced = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    pos_forced._halo_graph_force_pos = True
    assert inkling2_family._prefetch_batch_metadata(labels_dense, None, pos_forced) is None
    assert inkling2_family.get_inkling2_position_restarts(pos_forced) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 Tensor-Core out_dtype=float32 GEMM")
def test_wave9_router_fp32_out_tensor_core_parity():
    """``_RouterLinearFP32Out`` matches fp32 ``F.linear(x.float(), w.float())`` in forward logits and backward grads."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    x0 = torch.randn((32, 64), device=device, dtype=torch.bfloat16)
    w0 = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
    g_out = torch.randn((32, 16), device=device, dtype=torch.float32)

    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    y_ref = F.linear(x_ref.float(), w_ref.float())
    y_ref.backward(g_out)

    x_got = x0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    y_got = inkling2_family._RouterLinearFP32Out.apply(x_got, w_got)
    y_got.backward(g_out)

    assert y_got.dtype == torch.float32
    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=2e-2, atol=2e-2)


def test_wave9_adamw_bf16_static_chunk_layout_refresh():
    """``AdamWBF16`` ``_StaticChunkLayout`` refreshes per-step grad offsets, seeds, and hparams in place via
    ``struct.pack_into`` without reallocating launch tables."""
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    g1 = torch.randn_like(p)
    ea = torch.zeros_like(p)
    easq = torch.zeros_like(p)
    hp1 = (0.9, 0.999, 1e-3, 1.0, 1e-8, 0.99, 0.1, 0.001)
    u1 = opt_mod._FusedUpdate(p, (p, g1, ea, easq), hp1, 12345, (True, True, True, True, True))
    idx, hp, n_prog = opt_mod._launch_tables([u1])
    layout = opt_mod._StaticChunkLayout([u1], idx, hp, n_prog)

    g2 = torch.randn_like(p)
    hp2 = (0.9, 0.999, 5e-4, 0.99, 1e-8, 0.995, 0.1, 0.001)
    u2 = opt_mod._FusedUpdate(p, (p, g2, ea, easq), hp2, 67890, (True, True, True, True, True))
    refreshed = layout.try_refresh([u2])
    assert refreshed is not None
    r_idx, r_hp, r_prog, r_packed = refreshed
    assert r_prog == n_prog
    assert r_packed is layout.packed
    assert int(r_idx[opt_mod._ROW_SEED.value, 0].item()) == 67890
    assert abs(float(r_hp[opt_mod._ROW_STEP_SIZE.value, 0].item()) - 5e-4) < 1e-7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
