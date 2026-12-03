#!/usr/bin/env python
"""Mathematical and structural verification for Mamba-2 SSD kernels and fused NemotronHRMSNormGated: exact
recurrent ground truth, explicit 6-stage backward adjoints (including the register ddA_cs identity and segmented
reverse cumsum), partial chunks, dt==0 stability, in_proj*50 document isolation, dispatch guards and gated norm."""

from __future__ import annotations

import ast

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import mamba2_ssd as ssd_mod
from halo.kernels import nemotron_gated_norm as gated_norm_mod
from halo.kernels.mamba2_ssd import (
    _dt_clamp_flags,
    mamba2_ssd,
    mamba2_ssd_enabled,
    mamba2_ssd_packed_xbc,
    mamba2_ssd_packed_xbc_supported,
    mamba2_ssd_reference,
    mamba2_ssd_reference_backward,
    mamba2_ssd_supported,
)
from halo.kernels.nemotron_gated_norm import _as_2d_rows, nemotron_gated_rms_norm, nemotron_gated_rms_norm_eager
from tests.common.repo import REPO_ROOT

_SEED = 2026


def _recurrent_mamba2(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token Mamba-2 recurrence independent of chunking, cumsums and carry flags."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, dstate = B.shape[2], B.shape[3]
    heads_per_group = heads // groups
    compute_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    device = hidden_states.device

    dt_val = dt.to(compute_dtype)
    if dt_bias is not None:
        dt_val = dt_val + dt_bias.to(compute_dtype)
    if dt_softplus:
        dt_val = F.softplus(dt_val)
    has_min, has_max, lo, hi = _dt_clamp_flags(dt_softplus, dt_limit)
    if has_min:
        dt_val = dt_val.clamp(min=lo)
    if has_max:
        dt_val = dt_val.clamp(max=hi)

    x_f = hidden_states.to(compute_dtype)
    A_f = A.to(compute_dtype)
    B_exp = B.to(compute_dtype).repeat_interleave(heads_per_group, dim=2)
    C_exp = C.to(compute_dtype).repeat_interleave(heads_per_group, dim=2)

    state = (
        torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
        if initial_states is None
        else initial_states.to(dtype=compute_dtype, device=device)
    )
    outputs: list[torch.Tensor] = []
    for t in range(length):
        if t > 0 and seq_idx is not None:
            same = (seq_idx[:, t] == seq_idx[:, t - 1]).to(compute_dtype)[:, None, None, None]
            state = state * same
        dA_t = dt_val[:, t] * A_f  # [B, H]
        decay_t = torch.exp(dA_t)[:, :, None, None]
        u_t = x_f[:, t] * dt_val[:, t, :, None]  # [B, H, P]
        state = decay_t * state + torch.einsum("bhp,bhn->bhpn", u_t, B_exp[:, t])
        y_t = torch.einsum("bhpn,bhn->bhp", state, C_exp[:, t])
        if D is not None:
            y_t = y_t + D.to(compute_dtype)[None, :, None] * x_f[:, t]
        outputs.append(y_t)

    out = (
        torch.stack(outputs, dim=1).to(hidden_states.dtype)
        if length > 0
        else hidden_states.new_empty(hidden_states.shape)
    )
    return (out, state) if return_final_states else out


class _ExplicitReferenceSSD(torch.autograd.Function):
    """Binds ``mamba2_ssd_reference`` forward to the explicit 6-stage ``mamba2_ssd_reference_backward`` for gradcheck."""

    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, dt_bias, seq_idx, chunk_size, dt_softplus, dt_limit):
        ctx.save_for_backward(x, dt, A, B, C, D, dt_bias, seq_idx)
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        return mamba2_ssd_reference(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            seq_idx=seq_idx,
        )

    @staticmethod
    def backward(ctx, grad_output):
        x, dt, A, B, C, D, dt_bias, seq_idx = ctx.saved_tensors
        dx, ddt, dA, dB, dC, dD, ddt_bias = mamba2_ssd_reference_backward(
            grad_output,
            x,
            dt,
            A,
            B,
            C,
            ctx.chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            seq_idx=seq_idx,
        )
        return dx, ddt, dA, dB, dC, dD, ddt_bias, None, None, None, None


def _make_inputs(
    batch: int,
    length: int,
    *,
    heads: int = 4,
    groups: int = 2,
    head_dim: int = 4,
    dstate: int = 4,
    dtype: torch.dtype = torch.float64,
    seed: int = _SEED,
    with_D: bool = True,
    with_dt_bias: bool = True,
):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, length, heads, head_dim, generator=gen, dtype=dtype, requires_grad=True)
    dt = (torch.randn(batch, length, heads, generator=gen, dtype=dtype) - 1.5).requires_grad_(True)
    A = (-0.2 * torch.arange(1, heads + 1, dtype=dtype)).requires_grad_(True)
    B = torch.randn(batch, length, groups, dstate, generator=gen, dtype=dtype, requires_grad=True)
    C = torch.randn(batch, length, groups, dstate, generator=gen, dtype=dtype, requires_grad=True)
    D = torch.linspace(0.4, 1.3, heads, dtype=dtype, requires_grad=True) if with_D else None
    dt_bias = torch.linspace(-0.7, 0.7, heads, dtype=dtype, requires_grad=True) if with_dt_bias else None
    return x, dt, A, B, C, D, dt_bias


def _seq_idx_from_lengths(rows: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    tensors = []
    for lengths in rows:
        tensors.append(torch.cat([torch.full((n,), idx, dtype=torch.int32) for idx, n in enumerate(lengths)]))
    return torch.stack(tensors, dim=0)


@pytest.mark.parametrize(
    ("chunk_size", "seq_idx"),
    [
        # carry_in=True, carry_through=False in chunk 1 (doc 0 ends mid-chunk 1, doc 1 continues into chunk 2).
        (8, _seq_idx_from_lengths(((11, 13),))),
        # carry_in=True, carry_through=True across 3 full chunks.
        (8, _seq_idx_from_lengths(((24,),))),
        # carry_in=False at exact chunk boundaries.
        (8, _seq_idx_from_lengths(((8, 8, 8),))),
        # Partial last chunk T=37, L=16 with mixed carry_in / carry_through / mid-chunk breaks.
        (16, _seq_idx_from_lengths(((20, 9, 8),))),
        # Partial last chunk T=19, L=8 with multiple short docs and a single-token doc.
        (8, _seq_idx_from_lengths(((5, 1, 7, 6),))),
        # Single partial chunk T=5, L=8.
        (8, _seq_idx_from_lengths(((2, 3),))),
        # Multi-batch with heterogeneous document layouts across rows.
        (8, _seq_idx_from_lengths(((11, 8), (19,), (8, 5, 6)))),
        # No seq_idx (HAS_SEQ_IDX=False) with partial last chunk.
        (8, None),
        # Non-monotone doc IDs (doc ID 0 reused after doc ID 1).
        (8, torch.tensor([[0, 0, 0, 1, 1, 0, 0, 0, 0, 2, 2, 2]], dtype=torch.int32)),
    ],
    ids=[
        "carry_in_no_carry_through",
        "carry_in_and_carry_through",
        "chunk_aligned_boundaries",
        "partial_chunk_T37_L16",
        "partial_chunk_T19_L8",
        "single_partial_chunk_T5_L8",
        "multi_batch_mixed_docs",
        "no_seq_idx_partial",
        "non_monotone_seq_idx",
    ],
)
def test_ssd_forward_and_explicit_backward_match_recurrent_ground_truth(chunk_size, seq_idx):
    batch = 1 if seq_idx is None else seq_idx.shape[0]
    length = 19 if seq_idx is None else seq_idx.shape[1]
    x, dt, A, B, C, D, dt_bias = _make_inputs(batch, length, dtype=torch.float64)

    ref_out = _recurrent_mamba2(x, dt, A, B, C, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    ssd_out = mamba2_ssd_reference(x, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    torch.testing.assert_close(ssd_out, ref_out, rtol=1e-11, atol=1e-11)

    grad_gen = torch.Generator().manual_seed(_SEED + chunk_size + length)
    grad_out = torch.randn(ref_out.shape, generator=grad_gen, dtype=ref_out.dtype)
    targets = (x, dt, A, B, C, D, dt_bias)
    ref_grads = torch.autograd.grad(ref_out, targets, grad_out)
    explicit_grads = mamba2_ssd_reference_backward(
        grad_out, x, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx
    )
    for name, got, expected in zip(
        ("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias"), explicit_grads, ref_grads, strict=True
    ):
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-10, msg=lambda m, n=name: f"{n}: {m}")


def test_explicit_backward_passes_finite_difference_gradcheck():
    """Finite-difference proof of the 6-stage backward (including carry_in!=carry_through and partial last chunk)."""
    seq_idx = _seq_idx_from_lengths(
        ((6, 5),)
    )  # T=11, L=4 -> chunk 0..3 (doc0), chunk 4..7 (doc0->doc1), chunk 8..10 (partial doc1)
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 11, heads=2, groups=1, head_dim=2, dstate=2, dtype=torch.float64)

    def fn(x_i, dt_i, A_i, B_i, C_i, D_i, bias_i):
        return _ExplicitReferenceSSD.apply(
            x_i, dt_i, A_i, B_i, C_i, D_i, bias_i, seq_idx, 4, True, (0.0, float("inf"))
        )

    assert torch.autograd.gradcheck(fn, (x, dt, A, B, C, D, dt_bias), eps=1e-6, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_document_isolation_under_in_proj_50x_scale(dtype):
    """A 50x-scaled document ending mid-chunk must leak zero precision into the following documents in fwd and bwd."""
    lengths = (
        11,
        9,
        7,
    )  # chunk_size=8: doc0 crosses chunk 0->1 and ends mid-chunk 1; doc1 crosses chunk 1->2; doc2 partial chunk 3
    chunk_size = 8
    total = sum(lengths)
    seq_idx = _seq_idx_from_lengths((lengths,))
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, total, dtype=dtype)
    with torch.no_grad():
        x[:, : lengths[0]].mul_(50.0)
        dt[:, : lengths[0]].add_(50.0)
        B[:, : lengths[0]].mul_(50.0)
        C[:, : lengths[0]].mul_(50.0)

    packed = mamba2_ssd_reference(x, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    unmasked = mamba2_ssd_reference(x, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, seq_idx=None)

    grad_gen = torch.Generator().manual_seed(_SEED + 901)
    grad_out = torch.randn(packed.shape, generator=grad_gen, dtype=packed.dtype)
    packed_grads = mamba2_ssd_reference_backward(
        grad_out, x, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx
    )
    for grad in packed_grads:
        assert grad is not None and grad.isfinite().all()

    tol = 1e-11 if dtype == torch.float64 else 1e-5
    offset = 0
    accum_dA = torch.zeros_like(A)
    accum_dD = torch.zeros_like(D)
    accum_dbias = torch.zeros_like(dt_bias)
    max_unmasked_gap = 0.0
    for doc_idx, doc_len in enumerate(lengths):
        stop = offset + doc_len
        x_d = x[:, offset:stop].detach().clone().requires_grad_(True)
        dt_d = dt[:, offset:stop].detach().clone().requires_grad_(True)
        B_d = B[:, offset:stop].detach().clone().requires_grad_(True)
        C_d = C[:, offset:stop].detach().clone().requires_grad_(True)
        A_d = A.detach().clone().requires_grad_(True)
        D_d = D.detach().clone().requires_grad_(True)
        bias_d = dt_bias.detach().clone().requires_grad_(True)

        alone = _recurrent_mamba2(x_d, dt_d, A_d, B_d, C_d, D=D_d, dt_bias=bias_d)
        # On 50x-scaled doc0 in fp32, outputs/grads reach ~1e6 (1 ULP = 0.125); downstream isolated docs keep 1e-5.
        doc_rtol = (2e-4 if doc_idx == 0 else tol) if dtype == torch.float32 else tol
        torch.testing.assert_close(packed[:, offset:stop], alone, rtol=doc_rtol, atol=tol)
        if doc_idx > 0:
            gap = (unmasked[:, offset:stop] - alone).abs().max().item() / alone.abs().max().clamp_min(1e-12).item()
            max_unmasked_gap = max(max_unmasked_gap, gap)

        alone_grads = torch.autograd.grad(alone, (x_d, dt_d, A_d, B_d, C_d, D_d, bias_d), grad_out[:, offset:stop])
        for p_idx, a_idx in ((0, 0), (1, 1), (3, 3), (4, 4)):
            doc_atol = (
                max(tol, tol * float(alone_grads[a_idx].abs().max()))
                if doc_idx == 0 and dtype == torch.float32
                else tol
            )
            torch.testing.assert_close(
                packed_grads[p_idx][:, offset:stop], alone_grads[a_idx], rtol=doc_rtol, atol=doc_atol
            )
        accum_dA = accum_dA + alone_grads[2]
        accum_dD = accum_dD + alone_grads[5]
        accum_dbias = accum_dbias + alone_grads[6]
        offset = stop

    assert max_unmasked_gap > 1e-1, "unmasked control must actually leak across the boundary"
    sum_rtol = 2e-4 if dtype == torch.float32 else tol
    torch.testing.assert_close(packed_grads[2], accum_dA, rtol=sum_rtol, atol=tol)
    torch.testing.assert_close(packed_grads[5], accum_dD, rtol=sum_rtol, atol=tol)
    torch.testing.assert_close(packed_grads[6], accum_dbias, rtol=sum_rtol, atol=tol)


@pytest.mark.parametrize(
    ("dt_softplus", "dt_limit", "dt_fill"),
    [
        (False, (0.0, float("inf")), -2.0),  # clamped strictly to 0.0
        (False, (0.0, float("inf")), 0.0),  # exact boundary dt == 0.0
        (True, (0.0, float("inf")), -100.0),  # softplus underflows to 0.0 in fp32
    ],
    ids=["clamped_zero", "exact_zero", "softplus_underflow_zero"],
)
def test_dt_zero_produces_no_nan_and_matches_autograd(dt_softplus, dt_limit, dt_fill):
    dtype = torch.float32 if dt_fill == -100.0 else torch.float64
    seq_idx = _seq_idx_from_lengths(((7, 6),))
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 13, dtype=dtype)
    with torch.no_grad():
        dt[:, :5].fill_(dt_fill)
        if not dt_softplus:
            dt_bias.zero_()

    ref_out = _recurrent_mamba2(
        x, dt, A, B, C, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, seq_idx=seq_idx
    )
    grad_gen = torch.Generator().manual_seed(_SEED + 319)
    grad_out = torch.randn(ref_out.shape, generator=grad_gen, dtype=ref_out.dtype)
    targets = (x, dt, A, B, C, D, dt_bias)
    ref_grads = torch.autograd.grad(ref_out, targets, grad_out)
    explicit_grads = mamba2_ssd_reference_backward(
        grad_out, x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, seq_idx=seq_idx
    )
    tol = 1e-5 if dtype == torch.float32 else 1e-10
    for name, got, expected in zip(
        ("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias"), explicit_grads, ref_grads, strict=True
    ):
        assert got is not None and got.isfinite().all(), f"{name} produced non-finite values at dt==0"
        torch.testing.assert_close(got, expected, rtol=tol, atol=tol, msg=lambda m, n=name: f"{n}: {m}")


@pytest.mark.parametrize(
    ("with_D", "with_dt_bias", "dt_softplus", "dt_limit"),
    [
        (False, True, True, (0.0, float("inf"))),
        (True, False, True, (0.0, float("inf"))),
        (False, False, False, (0.05, 1.5)),
        (True, True, True, (0.2, 1.2)),
        (True, True, False, (-float("inf"), 1.0)),
    ],
    ids=["no_D", "no_dt_bias", "no_D_no_bias_clamped_linear", "finite_softplus_limits", "neg_inf_lower_limit"],
)
def test_optional_D_dt_bias_softplus_and_dt_limits(with_D, with_dt_bias, dt_softplus, dt_limit):
    has_min, has_max, lo, hi = _dt_clamp_flags(dt_softplus, dt_limit)
    assert torch.isfinite(torch.tensor([lo, hi])).all(), "non-finite clamp value must never reach Triton IR"
    assert has_max == (dt_limit[1] != float("inf"))

    seq_idx = _seq_idx_from_lengths(((6, 9),))
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 15, dtype=torch.float64, with_D=with_D, with_dt_bias=with_dt_bias)
    ref_out = _recurrent_mamba2(
        x, dt, A, B, C, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, seq_idx=seq_idx
    )
    ssd_out = mamba2_ssd_reference(
        x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, seq_idx=seq_idx
    )
    torch.testing.assert_close(ssd_out, ref_out, rtol=1e-11, atol=1e-11)

    grad_gen = torch.Generator().manual_seed(_SEED + 357)
    grad_out = torch.randn(ref_out.shape, generator=grad_gen, dtype=ref_out.dtype)
    active_targets = [t for t in (x, dt, A, B, C, D, dt_bias) if t is not None]
    ref_grads = list(torch.autograd.grad(ref_out, active_targets, grad_out))
    explicit_grads = mamba2_ssd_reference_backward(
        grad_out, x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, seq_idx=seq_idx
    )
    assert (explicit_grads[5] is None) is (not with_D)
    assert (explicit_grads[6] is None) is (not with_dt_bias)
    got_active = [g for g in explicit_grads if g is not None]
    for got, expected in zip(got_active, ref_grads, strict=True):
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-10)


def test_multi_doc_cached_state_refusal_and_single_doc_state_carrying():
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 14, dtype=torch.float64)
    multi_doc = _seq_idx_from_lengths(((6, 8),))
    init_state = torch.randn(1, 4, 4, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="no one state"):
        mamba2_ssd(x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, seq_idx=multi_doc, return_final_states=True)
    with pytest.raises(ValueError, match="no one state"):
        mamba2_ssd(x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, seq_idx=multi_doc, initial_states=init_state)

    single_doc = torch.zeros((1, 14), dtype=torch.int32)
    ref_out, ref_final = _recurrent_mamba2(
        x, dt, A, B, C, D=D, dt_bias=dt_bias, seq_idx=single_doc, initial_states=init_state, return_final_states=True
    )
    ssd_out, ssd_final = mamba2_ssd(
        x,
        dt,
        A,
        B,
        C,
        8,
        D=D,
        dt_bias=dt_bias,
        seq_idx=single_doc,
        initial_states=init_state,
        return_final_states=True,
    )
    torch.testing.assert_close(ssd_out, ref_out, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(ssd_final, ref_final, rtol=1e-11, atol=1e-11)


def test_env_flag_defaults_on_and_disables_kernel(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA2_SSD_KERNEL", raising=False)
    assert mamba2_ssd_enabled() is True

    monkeypatch.setenv("HALO_MAMBA2_SSD_KERNEL", "0")
    assert mamba2_ssd_enabled() is False

    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 16, heads=4, groups=2, head_dim=16, dstate=16, dtype=torch.bfloat16)
    assert mamba2_ssd_supported(x, dt, A, B, C, 16, D=D, dt_bias=dt_bias) is False


def test_dispatch_guard_rejects_fp16_fp32_tiny_shapes_and_cache(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA2_SSD_KERNEL", raising=False)
    monkeypatch.setattr(ssd_mod, "mamba2_ssd_triton_available", lambda: True)

    def _call(dtype=torch.bfloat16, chunk_size=16, head_dim=16, dstate=16, is_cuda=True, init=None, ret_final=False):
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "is_cuda", property(lambda _self, flag=is_cuda: flag))
            x = torch.zeros((1, 32, 4, head_dim), dtype=dtype)
            dt = torch.zeros((1, 32, 4), dtype=dtype)
            A = torch.zeros((4,), dtype=torch.float32)
            B = torch.zeros((1, 32, 2, dstate), dtype=dtype)
            C = torch.zeros((1, 32, 2, dstate), dtype=dtype)
            return mamba2_ssd_supported(x, dt, A, B, C, chunk_size, initial_states=init, return_final_states=ret_final)

    assert _call() is True
    assert _call(dtype=torch.float16) is False
    assert _call(dtype=torch.float32) is False
    assert _call(chunk_size=8) is False
    assert _call(head_dim=8) is False
    assert _call(dstate=8) is False
    assert _call(is_cuda=False) is False
    assert _call(init=object()) is False
    assert _call(ret_final=True) is False


@pytest.mark.parametrize(
    "rel_path",
    [
        "halo/kernels/mamba2_ssd.py",
        "halo/kernels/nemotron_gated_norm.py",
        "halo/kernels/fused_relu2.py",
        "halo/kernels/compacted_ce.py",
    ],
)
def test_triton_kernels_satisfy_static_safety_invariants(rel_path):
    """Zero make_block_ptr, zero atomic_add, zero tl.trans, zero alignment-blocking pointer flags, valid
    do_not_specialize lists, zero non-constexpr module globals, and zero range-int .to() calls inside @triton.jit."""
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)

    banned_attrs = {"make_block_ptr", "atomic_add", "trans"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tl":
            assert node.attr not in banned_attrs, f"{rel_path}:{node.lineno} calls banned tl.{node.attr}"

    mod_globals: dict[str, str] = {}
    for top in tree.body:
        if isinstance(top, ast.Assign):
            val_src = ast.get_source_segment(source, top.value) or ""
            kind = "constexpr" if "constexpr(" in val_src else "plain_global"
            for tgt in top.targets:
                if isinstance(tgt, ast.Name):
                    mod_globals[tgt.id] = kind

    jit_kernels = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = False
        for dec in node.decorator_list:
            func = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(func, ast.Attribute) and func.attr == "jit":
                is_jit = True
                jit_kernels += 1
                if isinstance(dec, ast.Call):
                    param_names = {arg.arg for arg in node.args.args}
                    for kw in dec.keywords:
                        assert kw.arg != "do_not_specialize_on_alignment", (
                            f"{rel_path}:{node.name} blocks 128-bit alignment vectorization"
                        )
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, ast.List):
                            names = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)]
                            unknown = set(names) - param_names
                            assert not unknown, f"{node.name} lists unknown {kw.arg}: {unknown}"
        if not is_jit:
            continue
        locals_ = {a.arg for a in node.args.args}
        range_vars: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                locals_.add(sub.id)
            elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                iter_src = ast.get_source_segment(source, sub.iter) or ""
                if iter_src.startswith(("range(", "tl.range(", "tl.static_range(")):
                    range_vars.add(sub.target.id)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id not in locals_ and mod_globals.get(sub.id) == "plain_global":
                    raise AssertionError(f"{rel_path}:{sub.lineno} ({node.name}): non-constexpr global {sub.id!r}")
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "to"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in range_vars
            ):
                raise AssertionError(f"{rel_path}:{sub.lineno} ({node.name}): range var {sub.func.value.id}.to(...)")
    assert jit_kernels >= 1


@pytest.mark.parametrize("group_size", [32, 64, 512])
@pytest.mark.parametrize("has_gate", [True, False], ids=["with_gate", "no_gate"])
@pytest.mark.parametrize("weight_grad", [True, False], ids=["trainable_weight", "frozen_weight"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_nemotron_gated_rms_norm_matches_norm_before_gate_false(group_size, has_gate, weight_grad, dtype):
    hidden = group_size * 2
    gen = torch.Generator().manual_seed(_SEED + group_size)
    x = torch.randn(2, 5, hidden, generator=gen, dtype=dtype, requires_grad=True)
    gate = torch.randn(2, 5, hidden, generator=gen, dtype=dtype, requires_grad=True) if has_gate else None
    weight = torch.randn(hidden, generator=gen, dtype=dtype, requires_grad=weight_grad)
    eps = 1e-5

    out = nemotron_gated_rms_norm(x, weight, gate, group_size, eps)
    assert out.dtype == dtype and out.shape == x.shape

    # Independent upstream formula: RMSNorm_per_group(x * silu(gate)) * weight.
    x_ref = x.detach().clone().requires_grad_(True)
    g_ref = gate.detach().clone().requires_grad_(True) if has_gate else None
    w_ref = weight.detach().clone().requires_grad_(weight_grad)
    h = x_ref.float()
    if g_ref is not None:
        h = h * F.silu(g_ref.float())
    h_g = h.view(2, 5, 2, group_size)
    h_norm = (h_g * torch.rsqrt(h_g.pow(2).mean(-1, keepdim=True) + eps)).view(2, 5, hidden)
    expected = (h_norm * w_ref.float()).to(dtype)

    tol = 1e-6 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

    if has_gate and dtype == torch.float32:
        # Confirm norm_before_gate=False differs from norm_before_gate=True.
        x_g = x_ref.float().view(2, 5, 2, group_size)
        norm_first = (x_g * torch.rsqrt(x_g.pow(2).mean(-1, keepdim=True) + eps)).view(2, 5, hidden)
        norm_before_gate_out = norm_first * w_ref.float() * F.silu(g_ref.float())
        assert (out - norm_before_gate_out).abs().max().item() > 1e-2

    grad_out = torch.randn(out.shape, generator=gen, dtype=out.dtype)
    out.backward(grad_out)
    expected.backward(grad_out)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=tol, atol=tol)
    if has_gate:
        torch.testing.assert_close(gate.grad, g_ref.grad, rtol=tol, atol=tol)
    if weight_grad:
        torch.testing.assert_close(weight.grad, w_ref.grad, rtol=tol, atol=tol)
    else:
        assert weight.grad is None


def test_nemotron_gated_rms_norm_gradcheck_and_strided_view():
    gen = torch.Generator().manual_seed(_SEED + 77)
    x = torch.randn(2, 3, 16, generator=gen, dtype=torch.float64, requires_grad=True)
    gate = torch.randn(2, 3, 16, generator=gen, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(16, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x_i, w_i, g_i: nemotron_gated_rms_norm_eager(x_i, w_i, g_i, 8, 1e-6),
        (x, weight, gate),
    )

    # Verify torch.split strided gate views flatten to 2-D zero-copy.
    packed = torch.randn(2, 5, 48)
    gate_view, _rest = torch.split(packed, [16, 32], dim=-1)
    view_2d = _as_2d_rows(gate_view)
    assert view_2d.shape == (10, 16)
    assert view_2d.data_ptr() == gate_view.data_ptr()
    assert view_2d.stride() == (48, 1)
    assert gated_norm_mod.nemotron_gated_rms_norm_supported(packed, weight.float(), None, 16) is False


def test_scan_tile_config_prevents_hopper_wgmma_and_pipelines_sm90_plus(monkeypatch):
    """Hopper SM90 pins BLOCK_M <= 32 (MMAv2, zero WGMMA) with 2-stage pipelining and BK=32 when P > 64; Blackwell
    SM100+ uses 64-row tiles for P <= 64."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 64) == (1, 32, 64)
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 128) == (1, 32, 32)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 64) == (2, 32, 64)
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 128) == (2, 32, 32)
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 16, 64) == (2, 16, 16)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 0))
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 64) == (2, 64, 64)
    assert ssd_mod._scan_tile_config(torch.device("cpu"), 128, 128) == (2, 32, 32)


def test_dcb_tile_config_uses_32x32_zero_wgmma_with_sm90_pipelining(monkeypatch):
    """dCB backward pins BLOCK_M <= 32 and BLOCK_K <= 32 with 2-stage HBM pipelining on SM90+."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    assert ssd_mod._dcb_tile_config(torch.device("cpu"), 128) == (1, 32, 32)
    assert ssd_mod._dcb_tile_config(torch.device("cpu"), 16) == (1, 16, 16)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert ssd_mod._dcb_tile_config(torch.device("cpu"), 128) == (2, 32, 32)
    assert ssd_mod._dcb_tile_config(torch.device("cpu"), 256) == (2, 32, 32)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 0))
    assert ssd_mod._dcb_tile_config(torch.device("cpu"), 128) == (2, 32, 32)


def test_packed_xbc_entry_matches_reference_fwd_and_bwd_and_guards(monkeypatch):
    """``mamba2_ssd_packed_xbc`` matches ``mamba2_ssd_reference`` on packed varlen rows and guards invalid layouts."""
    seq_idx = _seq_idx_from_lengths(((11, 8),))
    x, dt, A, B, C, D, dt_bias = _make_inputs(1, 19, heads=4, groups=2, head_dim=4, dstate=6, dtype=torch.float64)
    xbc = torch.cat([x.detach().reshape(1, 19, 16), B.detach().reshape(1, 19, 12), C.detach().reshape(1, 19, 12)], -1)
    xbc.requires_grad_(True)
    dt_p = dt.detach().clone().requires_grad_(True)
    A_p = A.detach().clone().requires_grad_(True)
    D_p = D.detach().clone().requires_grad_(True)
    bias_p = dt_bias.detach().clone().requires_grad_(True)

    packed_out = mamba2_ssd_packed_xbc(xbc, dt_p, A_p, 4, 4, 2, 6, 8, D=D_p, dt_bias=bias_p, seq_idx=seq_idx)
    ref_out = mamba2_ssd_reference(x, dt, A, B, C, 8, D=D, dt_bias=dt_bias, seq_idx=seq_idx).reshape(1, 19, 16)
    torch.testing.assert_close(packed_out, ref_out, rtol=1e-11, atol=1e-11)

    grad_out = torch.randn(packed_out.shape, generator=torch.Generator().manual_seed(_SEED + 91), dtype=torch.float64)
    packed_grads = torch.autograd.grad(packed_out, (xbc, dt_p, A_p, D_p, bias_p), grad_out)
    ref_grads = torch.autograd.grad(ref_out, (x, dt, A, B, C, D, dt_bias), grad_out)
    ref_dxbc = torch.cat(
        [ref_grads[0].reshape(1, 19, 16), ref_grads[3].reshape(1, 19, 12), ref_grads[4].reshape(1, 19, 12)], -1
    )
    torch.testing.assert_close(packed_grads[0], ref_dxbc, rtol=1e-10, atol=1e-10)
    for got, expected in zip(packed_grads[1:], (ref_grads[1], ref_grads[2], ref_grads[5], ref_grads[6]), strict=True):
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-10)

    monkeypatch.setattr(ssd_mod, "mamba2_ssd_triton_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    valid_xbc = torch.zeros((1, 32, 4 * 16 + 2 * 2 * 16), dtype=torch.bfloat16)
    valid_dt = torch.zeros((1, 32, 4), dtype=torch.bfloat16)
    valid_A = torch.zeros((4,), dtype=torch.float32)
    assert mamba2_ssd_packed_xbc_supported(valid_xbc, valid_dt, valid_A, 4, 16, 2, 16, 16) is True
    assert mamba2_ssd_packed_xbc_supported(valid_xbc[:, :, :-1], valid_dt, valid_A, 4, 16, 2, 16, 16) is False
    assert mamba2_ssd_packed_xbc_supported(valid_xbc.transpose(1, 2), valid_dt, valid_A, 4, 16, 2, 16, 16) is False


def test_in_place_forward_state_passing_is_bit_exact():
    """Overwriting ``chunk_states`` in-place in Stage 3 produces bit-identical ``prev_states`` to out-of-place."""
    gen = torch.Generator().manual_seed(_SEED + 41)
    batch, nchunks, heads, pn = 2, 5, 4, 16
    chunk_states = torch.randn(batch, nchunks, heads, pn, generator=gen, dtype=torch.float32)
    a_last = -torch.rand(batch, nchunks, heads, generator=gen, dtype=torch.float32) - 0.1
    carry_through = torch.tensor([[0, 1, 0, 1, 1], [0, 0, 1, 1, 0]], dtype=torch.bool)

    # Out-of-place reference
    ref_prev = torch.empty_like(chunk_states)
    h = torch.zeros(batch, heads, pn, dtype=torch.float32)
    for c in range(nchunks):
        ref_prev[:, c] = h
        scale = torch.where(carry_through[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
        h = scale[:, :, None] * h + chunk_states[:, c]

    # In-place update (exact Stage 3 algorithm)
    states = chunk_states.clone()
    h_ip = torch.zeros(batch, heads, pn, dtype=torch.float32)
    for c in range(nchunks):
        s_c = states[:, c].clone()
        states[:, c] = h_ip
        scale = torch.where(carry_through[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
        h_ip = scale[:, :, None] * h_ip + s_c

    assert torch.equal(states, ref_prev)


def test_ssd_n128_two_tile_split_and_folded_stage_b5_match_reference():
    """Verify N=128 split across two BLOCK_N=64 tiles produces identical dB, dC, ddA_cs, and folded Stage B5 sums."""
    seq_idx = _seq_idx_from_lengths(((20, 17),))
    x, dt, A, B, C, D, dt_bias = _make_inputs(
        1, 37, heads=4, groups=2, head_dim=16, dstate=128, dtype=torch.float64, seed=_SEED + 73
    )
    out = mamba2_ssd_reference(x, dt, A, B, C, 16, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    ref = _recurrent_mamba2(x, dt, A, B, C, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    torch.testing.assert_close(out, ref, rtol=1e-11, atol=1e-11)

    grad_out = torch.randn(out.shape, generator=torch.Generator().manual_seed(_SEED + 74), dtype=torch.float64)
    ref_grads = torch.autograd.grad(ref, (x, dt, A, B, C, D, dt_bias), grad_out)
    got_grads = mamba2_ssd_reference_backward(grad_out, x, dt, A, B, C, 16, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    for name, got, expected in zip(
        ("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias"), got_grads, ref_grads, strict=True
    ):
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-10, msg=lambda m, n=name: f"{n}: {m}")


def test_mamba2_ssd_supported_rejects_2d_D_mismatched_shapes_and_tensor_subclasses(monkeypatch):
    """mamba2_ssd_supported rejects D_has_hdim=True [H, P], mismatched shapes, and DTensor subclasses."""
    monkeypatch.setattr(ssd_mod, "mamba2_ssd_triton_available", lambda: True)

    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    # Real tensor subclass (e.g. DTensor) must be rejected cleanly.
    x_sub = torch.zeros((1, 16, 4, 16), dtype=torch.bfloat16).as_subclass(_FakeCuda)
    dt = torch.zeros((1, 16, 4), dtype=torch.bfloat16)
    A = torch.zeros((4,), dtype=torch.float32)
    B = torch.zeros((1, 16, 1, 16), dtype=torch.bfloat16)
    C = torch.zeros((1, 16, 1, 16), dtype=torch.bfloat16)
    assert ssd_mod.mamba2_ssd_supported(x_sub, dt, A, B, C, 16) is False

    # Plain tensors with mocked is_cuda -> valid baseline passes, 2-D D and mismatched shapes fail.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    x = torch.zeros((1, 16, 4, 16), dtype=torch.bfloat16)
    D_1d = torch.zeros((4,), dtype=torch.float32)
    D_2d = torch.zeros((4, 16), dtype=torch.float32)
    bias = torch.zeros((4,), dtype=torch.float32)
    assert ssd_mod.mamba2_ssd_supported(x, dt, A, B, C, 16, D=D_1d, dt_bias=bias) is True
    assert ssd_mod.mamba2_ssd_supported(x, dt, A, B, C, 16, D=D_2d, dt_bias=bias) is False
    assert ssd_mod.mamba2_ssd_supported(x, dt[:, :8, :], A, B, C, 16, D=D_1d) is False
    assert ssd_mod.mamba2_ssd_supported(x, dt, A[:2], B, C, 16, D=D_1d) is False
    assert ssd_mod.mamba2_ssd_supported(x, dt, A, B, C[:, :8], 16, D=D_1d) is False


def test_intra_card_cp_partitioning_and_associative_state_passing_identity():
    """Verify Intra-Card-CP partition schedule and 2-stage forward/backward associative state passing match serial scans
    identically across divisible and non-divisible chunk counts with arbitrary document resets."""
    assert ssd_mod._cp_partitions(1) == 1
    assert ssd_mod._cp_partitions(15) == 1
    assert ssd_mod._cp_partitions(16) == 4
    assert ssd_mod._cp_partitions(32) == 4
    assert ssd_mod._cp_partitions(63) == 4
    assert ssd_mod._cp_partitions(64) == 8
    assert ssd_mod._cp_partitions(128) == 8

    for nchunks in (16, 17, 32, 65):
        p_cp = ssd_mod._cp_partitions(nchunks)
        part_len = (nchunks + p_cp - 1) // p_cp
        assert (p_cp - 1) * part_len < nchunks, f"Empty final partition for nchunks={nchunks}, p_cp={p_cp}"

        torch.manual_seed(_SEED + nchunks)
        B_sz, H, PN = 2, 3, 12
        cs = torch.randn(B_sz, nchunks, H, PN, dtype=torch.float64) * 0.3
        dP = torch.randn(B_sz, nchunks, H, PN, dtype=torch.float64) * 0.3
        a_last = -torch.rand(B_sz, nchunks, H, dtype=torch.float64) * 0.4 - 0.05
        ct = torch.ones(B_sz, nchunks, dtype=torch.bool)
        ct[:, 0] = False
        ct[0, 5] = False  # reset right on a partition boundary
        ct[0, 11] = False  # reset inside a partition
        ct[1, nchunks - 2] = False  # reset inside final partition

        # Serial reference forward & backward
        prev_ref = torch.zeros_like(cs)
        h = torch.zeros(B_sz, H, PN, dtype=torch.float64)
        for c in range(nchunks):
            prev_ref[:, c] = h
            sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
            h = sc[:, :, None] * h + cs[:, c]

        dS_ref = torch.zeros_like(cs)
        dh = torch.zeros(B_sz, H, PN, dtype=torch.float64)
        for c in range(nchunks - 1, -1, -1):
            dS_ref[:, c] = dh
            sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
            dh = sc[:, :, None] * dh + dP[:, c]

        # 2-stage associative Intra-Card-CP forward
        prev_cp = torch.zeros_like(cs)
        S_part = torch.zeros(B_sz, p_cp, H, PN, dtype=torch.float64)
        g_part = torch.zeros(B_sz, p_cp, H, dtype=torch.float64)
        ct_part = torch.ones(B_sz, p_cp, H, dtype=torch.bool)
        for p in range(p_cp - 1):
            c_s, c_e = p * part_len, min((p + 1) * part_len, nchunks)
            h_loc = torch.zeros(B_sz, H, PN, dtype=torch.float64)
            log_g = torch.zeros(B_sz, H, dtype=torch.float64)
            ct_all = torch.ones(B_sz, H, dtype=torch.bool)
            for c in range(c_s, c_e):
                if p == 0:
                    prev_cp[:, c] = h_loc
                sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
                h_loc = sc[:, :, None] * h_loc + cs[:, c]
                ct_all = ct_all & ct[:, c, None]
                log_g = torch.where(ct_all, log_g + a_last[:, c], torch.zeros_like(log_g))
            S_part[:, p], g_part[:, p], ct_part[:, p] = h_loc, log_g, ct_all
        for p in range(1, p_cp):
            h_st = torch.zeros(B_sz, H, PN, dtype=torch.float64)
            for q in range(p):
                sc_q = torch.where(ct_part[:, q], torch.exp(g_part[:, q]), torch.zeros_like(g_part[:, q]))
                h_st = sc_q[:, :, None] * h_st + S_part[:, q]
            c_s, c_e = p * part_len, min((p + 1) * part_len, nchunks)
            for c in range(c_s, c_e):
                prev_cp[:, c] = h_st
                if c < c_e - 1:
                    sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
                    h_st = sc[:, :, None] * h_st + cs[:, c]
        torch.testing.assert_close(prev_cp, prev_ref, rtol=1e-12, atol=1e-12)

        # 2-stage associative Intra-Card-CP backward
        dS_cp = torch.zeros_like(cs)
        dS_part = torch.zeros(B_sz, p_cp, H, PN, dtype=torch.float64)
        gb_part = torch.zeros(B_sz, p_cp, H, dtype=torch.float64)
        ctb_part = torch.ones(B_sz, p_cp, H, dtype=torch.bool)
        for p in range(1, p_cp):
            c_s, c_e = p * part_len, min((p + 1) * part_len, nchunks)
            dh_loc = torch.zeros(B_sz, H, PN, dtype=torch.float64)
            log_g = torch.zeros(B_sz, H, dtype=torch.float64)
            ct_all = torch.ones(B_sz, H, dtype=torch.bool)
            for c in range(c_e - 1, c_s - 1, -1):
                if p == p_cp - 1:
                    dS_cp[:, c] = dh_loc
                sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
                dh_loc = sc[:, :, None] * dh_loc + dP[:, c]
                ct_all = ct_all & ct[:, c, None]
                log_g = torch.where(ct_all, log_g + a_last[:, c], torch.zeros_like(log_g))
            dS_part[:, p], gb_part[:, p], ctb_part[:, p] = dh_loc, log_g, ct_all
        for p in range(p_cp - 1):
            dh_st = torch.zeros(B_sz, H, PN, dtype=torch.float64)
            for q in range(p_cp - 1, p, -1):
                sc_q = torch.where(ctb_part[:, q], torch.exp(gb_part[:, q]), torch.zeros_like(gb_part[:, q]))
                dh_st = sc_q[:, :, None] * dh_st + dS_part[:, q]
            c_s, c_e = p * part_len, min((p + 1) * part_len, nchunks)
            for c in range(c_e - 1, c_s - 1, -1):
                dS_cp[:, c] = dh_st
                if c > c_s:
                    sc = torch.where(ct[:, c, None], torch.exp(a_last[:, c]), torch.zeros_like(a_last[:, c]))
                    dh_st = sc[:, :, None] * dh_st + dP[:, c]
        torch.testing.assert_close(dS_cp, dS_ref, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
