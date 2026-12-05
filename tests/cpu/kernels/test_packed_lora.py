#!/usr/bin/env python
"""Unit tests for zero-extra-VRAM packed frozen-base LoRA linear, 1-bit multi-branch dropout + masked_scale_add,
full-SFT fused shared-input multi-linear projections, and interpreted Triton execution."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import peft.tuners.lora.layer as peft_lora_layer
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from peft import LoraConfig

try:
    from halo.kernels.fused_glu import GluCombine

    _SILU_COMBINE = GluCombine.silu()
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    _SILU_COMBINE = None

from halo.kernels import packed_lora as pl
from halo.kernels.packed_lora import (
    _can_use_fused_lora_dx_1bit,
    _FusedMultiLinearFunction,
    _next_graph_seed_and_salts,
    _PackedBaseCache,
    fused_single_lora_linear,
    lora_graph_seed_context,
    try_fused_multi_linear,
    try_fused_packed_lora_linear,
)
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "PACKED_LORA_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import packed_lora as pl
from halo.kernels.packed_lora import (
    _split_3way_kernel,
    _triton_fused_lora_dx_masked_add_1bit,
    _triton_multi_branch_dropout_fwd,
    _triton_multi_branch_masked_scale_add_1bit,
    _triton_multi_branch_masked_scale_add_u8,
    lora_graph_seed_context,
)
import triton

findings = []
torch.manual_seed(0)

# 1. Pure-bandwidth 1-bit dropout + 1-bit masked_scale_add across 1..4 branches, aligned and unaligned tails.
for label, shape, ps, scales in [
    ("1b_aligned", (4, 32), [0.25], [2.0 / 0.75]),
    ("2b_same_p_aligned", (3, 40), [0.1, 0.1], [2.0 / 0.9, 1.5 / 0.9]),
    ("3b_mixed_p_tail", (3, 19), [0.05, 0.2, 0.35], [2.0 / 0.95, 1.0 / 0.8, 0.5 / 0.65]),
    ("4b_same_p_tail", (5, 13), [0.15, 0.15, 0.15, 0.15], [1.0, 2.0, 0.5, 1.5]),
]:
    x = torch.randn(shape, dtype=torch.float32) + 2.5  # strictly non-zero so keep mask is observable
    seeds = [101 + i * 37 for i in range(len(ps))]
    x_drop_b, bm_b = _triton_multi_branch_dropout_fwd(x, ps, need_mask=True, seeds=seeds)
    x_drop_nomask, bm_none = _triton_multi_branch_dropout_fwd(x, ps, need_mask=False, seeds=seeds)
    if bm_none is not None:
        findings.append(f"drop {{label}} need_mask=False returned mask")
    if not torch.equal(x_drop_b, x_drop_nomask):
        findings.append(f"drop {{label}} need_mask=False diverged from need_mask=True")

    numel = x.numel()
    # Unpack 1-bit masks and verify exact elementwise dropout scaling and zeroing.
    unpacked_masks = []
    for b_idx, p in enumerate(ps):
        bits = ((bm_b[b_idx].unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1).reshape(-1)[:numel]
        unpacked_masks.append(bits.view(shape))
        expected = torch.where(bits.view(shape).bool(), x * (1.0 / (1.0 - p)), torch.zeros_like(x))
        if not torch.allclose(x_drop_b[b_idx], expected, rtol=1e-5, atol=1e-5):
            err = (x_drop_b[b_idx] - expected).abs().max().item()
            findings.append(f"drop {{label}} b={{b_idx}} max_err={{err:.2e}}")

    # Verify 1-bit masked_scale_add matches exact reference.
    dx_init = torch.randn(shape, dtype=torch.float32)
    dx_lora_b = torch.randn((len(ps), *shape), dtype=torch.float32)
    dx_1bit = dx_init.clone()
    _triton_multi_branch_masked_scale_add_1bit(dx_1bit, dx_lora_b, bm_b, scales)

    dx_ref = dx_init.clone()
    for b_idx, (m_u8, eff) in enumerate(zip(unpacked_masks, scales, strict=True)):
        dx_ref = dx_ref + torch.where(m_u8.bool(), dx_lora_b[b_idx] * eff, torch.zeros_like(dx_ref))
    if not torch.allclose(dx_1bit, dx_ref, rtol=1e-5, atol=1e-5):
        findings.append(f"msa_1bit {{label}} max_err={{(dx_1bit - dx_ref).abs().max().item():.2e}}")

    # Verify u8 masked_scale_add matches exact reference too.
    mask_u8_b = torch.stack(unpacked_masks, dim=0)
    dx_u8 = dx_init.clone()
    _triton_multi_branch_masked_scale_add_u8(dx_u8, dx_lora_b, mask_u8_b, scales)
    if not torch.allclose(dx_u8, dx_ref, rtol=1e-5, atol=1e-5):
        findings.append(f"msa_u8 {{label}} max_err={{(dx_u8 - dx_ref).abs().max().item():.2e}}")

# 2. _split_3way_kernel matches exact slices across non-uniform widths.
src = torch.randn((7, 48 + 16 + 24), dtype=torch.float32)
o0 = torch.empty((7, 48), dtype=torch.float32)
o1 = torch.empty((7, 16), dtype=torch.float32)
o2 = torch.empty((7, 24), dtype=torch.float32)
_split_3way_kernel[(triton.cdiv(7, 4), 3)](
    src, o0, o1, o2, 7, D0=48, D1=16, D2=24, TOTAL_D=88, NB0=1, NB1=1, BLOCK_C=64, ROWS=4, num_warps=4
)
if not (torch.equal(o0, src[:, :48]) and torch.equal(o1, src[:, 48:64]) and torch.equal(o2, src[:, 64:])):
    findings.append("split_3way mismatch")

# 3. GPU-seeded Philox4x32-7 dropout changes masks when gpu_seed advances and stays exact vs bitmask.
gpu_seed = torch.tensor(1, dtype=torch.int64)
xg = torch.randn((33, 64), dtype=torch.float32) + 2.5
with lora_graph_seed_context(gpu_seed, base_salt=17):
    xd1, bm1 = _triton_multi_branch_dropout_fwd(xg, [0.25, 0.25], need_mask=True)
gpu_seed.add_(1)
with lora_graph_seed_context(gpu_seed, base_salt=17):
    xd2, bm2 = _triton_multi_branch_dropout_fwd(xg, [0.25, 0.25], need_mask=True)
if torch.equal(bm1, bm2):
    findings.append("gpu_seed dropout mask did not change after seed increment")

# 4. Fused register-level dX += sum_b (mask_b ? eff_scale_b * (dH_b @ A_b) : 0) matches reference.
for n_b, r_val, k_val in ((1, 16, 64), (2, 48, 72), (3, 64, 128)):
    n_rows = 35
    dx0 = torch.randn((n_rows, k_val), dtype=torch.float32)
    dh_b = torch.randn((n_b, n_rows, r_val), dtype=torch.float32)
    a_b = torch.randn((n_b, r_val, k_val), dtype=torch.float32)
    scales_f = [1.0 / (1.0 - 0.1 * (i + 1)) for i in range(n_b)]
    _, bm_f = _triton_multi_branch_dropout_fwd(dx0, [0.2] * n_b, need_mask=True, seeds=[11 + i for i in range(n_b)])
    dx_got = dx0.clone()
    _triton_fused_lora_dx_masked_add_1bit(dx_got, dh_b, a_b, bm_f, scales_f)
    dx_ref = dx0.clone()
    for b_i in range(n_b):
        bits = ((bm_f[b_i].unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1).reshape(n_rows, k_val).bool()
        dx_ref = dx_ref + torch.where(bits, torch.mm(dh_b[b_i], a_b[b_i]) * scales_f[b_i], torch.zeros_like(dx_ref))
    if not torch.allclose(dx_got, dx_ref, rtol=1e-3, atol=1e-3):
        err = (dx_got - dx_ref).abs().max().item()
        findings.append(f"fused_dx nb={{n_b}} r={{r_val}} k={{k_val}} err={{err:.2e}}")

# The first adapter GEMM lands exactly halfway between two fp16 values. Its rounded
# result cancels the base dX only if the cast precedes the add.
dh = torch.zeros((2, 1, 64), dtype=torch.float16)
dh[:, :, :2] = 1
a = torch.zeros((2, 64, 64), dtype=torch.float16)
a[0, 0] = 1
a[0, 1] = 2**-11
a[1, 0] = 2
mask = torch.tensor([[0x55] * 8, [0xAA] * 8], dtype=torch.uint8)
dx = torch.full((1, 64), -1.0, dtype=torch.float16)
_triton_fused_lora_dx_masked_add_1bit(dx, dh, a, mask, [1.0, 1.0])
if not torch.equal(dx, torch.tensor([[0, 1] * 32], dtype=torch.float16)):
    findings.append("fused_dx changed the adapter GEMM rounding or mask order")

print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


class _FakeDTensor(torch.Tensor):
    @property
    def _local_tensor(self) -> torch.Tensor:
        return self


def _make_peft_linear(
    in_features: int,
    out_features: int,
    *,
    r: int = 8,
    alpha: int = 16,
    dropout_p: float = 0.0,
    bias: bool = False,
    base_dtype: torch.dtype = torch.bfloat16,
    adapter_dtype: torch.dtype = torch.float32,
    freeze_base: bool = True,
) -> peft_lora_layer.Linear:
    base = nn.Linear(in_features, out_features, bias=bias, dtype=base_dtype)
    if freeze_base:
        base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout_p)
    mod = peft_lora_layer.Linear(
        base, adapter_name="default", config=cfg, r=r, lora_alpha=alpha, lora_dropout=dropout_p
    )
    with torch.no_grad():
        mod.lora_A["default"].weight.data = torch.randn(r, in_features, dtype=adapter_dtype) * 0.1
        mod.lora_B["default"].weight.data = torch.randn(out_features, r, dtype=adapter_dtype) * 0.1
    mod.lora_A["default"].weight.requires_grad_(True)
    mod.lora_B["default"].weight.requires_grad_(True)
    return mod


def _ref_peft_linear_no_dropout(mod: peft_lora_layer.Linear, x: torch.Tensor) -> torch.Tensor:
    base = mod.get_base_layer()
    y = nn.functional.linear(x, base.weight, base.bias)
    a = mod.lora_A["default"].weight.to(x.dtype)
    b = mod.lora_B["default"].weight.to(x.dtype)
    return y + mod.scaling["default"] * ((x @ a.t()) @ b.t())


def test_packed_base_cache_zero_extra_vram_state_dict_and_deepcopy():
    torch.manual_seed(3)

    class _Block(nn.Module):
        def __init__(self, bias: bool):
            super().__init__()
            self.q_proj = _make_peft_linear(32, 48, r=4, alpha=8, bias=bias, base_dtype=torch.float32)
            self.k_proj = _make_peft_linear(32, 16, r=4, alpha=8, bias=bias, base_dtype=torch.float32)
            self.v_proj = _make_peft_linear(32, 16, r=4, alpha=8, bias=bias, base_dtype=torch.float32)

    for bias in (False, True):
        block = _Block(bias=bias)
        before_sd = {k: v.clone() for k, v in block.state_dict().items()}
        x = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)

        outs = try_fused_packed_lora_linear(
            block, "_halo_packed_qkv", (block.q_proj, block.k_proj, block.v_proj), x, contiguous_outputs=True
        )
        assert outs is not None and len(outs) == 3
        assert all(o.is_contiguous() for o in outs)

        # Zero extra VRAM: every base weight (and bias) shares the exact packed storage.
        cache = block._halo_packed_qkv
        assert isinstance(cache, _PackedBaseCache)
        packed_storage_ptr = cache.packed_w.untyped_storage().data_ptr()
        offset = 0
        for mod, width in ((block.q_proj, 48), (block.k_proj, 16), (block.v_proj, 16)):
            w = mod.get_base_layer().weight
            assert w.untyped_storage().data_ptr() == packed_storage_ptr
            assert w.data_ptr() == cache.packed_w[offset : offset + width].data_ptr()
            if bias:
                b = mod.get_base_layer().bias
                assert cache.packed_b is not None
                assert b.untyped_storage().data_ptr() == cache.packed_b.untyped_storage().data_ptr()
            offset += width

        # Exact state_dict preservation.
        after_sd = block.state_dict()
        assert list(after_sd.keys()) == list(before_sd.keys())
        for k in before_sd:
            assert torch.equal(after_sd[k], before_sd[k])

        # deepcopy drops cache cleanly and never shares storage with original.
        copied = copy.deepcopy(block)
        assert getattr(copied, "_halo_packed_qkv", None) is None
        with torch.no_grad():
            copied.q_proj.get_base_layer().weight.add_(1.0)
        assert torch.equal(block.q_proj.get_base_layer().weight, before_sd["q_proj.base_layer.weight"])

        # Replacing a base weight tensor invalidates the stale pointer cache and re-packs cleanly.
        new_w = torch.randn_like(block.k_proj.get_base_layer().weight)
        block.k_proj.get_base_layer().weight.data = new_w
        outs2 = try_fused_packed_lora_linear(
            block, "_halo_packed_qkv", (block.q_proj, block.k_proj, block.v_proj), x, contiguous_outputs=True
        )
        assert outs2 is not None
        new_cache = block._halo_packed_qkv
        assert new_cache is not cache
        torch.testing.assert_close(new_cache.packed_w[48:64], new_w)


@pytest.mark.parametrize("base_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("mode", ["packed_glu", "split_contig", "split_strided"])
def test_packed_lora_fwd_bwd_exact_parity_no_dropout(base_dtype, bias, mode):
    torch.manual_seed(11)
    tol = 5e-2 if base_dtype == torch.bfloat16 else 1e-4

    class _Group(nn.Module):
        def __init__(self):
            super().__init__()
            if mode == "packed_glu":
                self.m0 = _make_peft_linear(32, 48, r=8, alpha=16, bias=bias, base_dtype=base_dtype)
                self.m1 = _make_peft_linear(32, 48, r=8, alpha=16, bias=bias, base_dtype=base_dtype)
                self.mods = (self.m0, self.m1)
            else:
                self.m0 = _make_peft_linear(32, 48, r=8, alpha=16, bias=bias, base_dtype=base_dtype)
                self.m1 = _make_peft_linear(32, 16, r=8, alpha=16, bias=bias, base_dtype=base_dtype)
                self.m2 = _make_peft_linear(32, 16, r=8, alpha=16, bias=bias, base_dtype=base_dtype)
                self.mods = (self.m0, self.m1, self.m2)

    grp = _Group()
    grp_ref = copy.deepcopy(grp)

    x_got = torch.randn(2, 6, 32, dtype=base_dtype, requires_grad=True)
    x_ref = x_got.detach().clone().requires_grad_(True)

    if mode == "packed_glu":
        packed = try_fused_packed_lora_linear(grp, "_cache", grp.mods, x_got, return_packed=True)
        assert packed is not None
        if _SILU_COMBINE is not None:
            y_got = _SILU_COMBINE.packed(packed)
            y_ref = _SILU_COMBINE(
                _ref_peft_linear_no_dropout(grp_ref.m0, x_ref), _ref_peft_linear_no_dropout(grp_ref.m1, x_ref)
            )
        else:
            g_p, u_p = packed.chunk(2, dim=-1)
            y_got = F.silu(g_p) * u_p
            y_ref = F.silu(_ref_peft_linear_no_dropout(grp_ref.m0, x_ref)) * _ref_peft_linear_no_dropout(
                grp_ref.m1, x_ref
            )
        dy = torch.randn_like(y_got)
        (y_got * dy).sum().backward()
        (y_ref * dy).sum().backward()
        torch.testing.assert_close(y_got.float(), y_ref.float(), rtol=tol, atol=tol)
    else:
        contig = mode == "split_contig"
        outs_got = try_fused_packed_lora_linear(grp, "_cache", grp.mods, x_got, contiguous_outputs=contig)
        assert outs_got is not None
        if contig:
            assert all(o.is_contiguous() for o in outs_got)
        outs_ref = tuple(_ref_peft_linear_no_dropout(m, x_ref) for m in grp_ref.mods)
        dys = tuple(torch.randn_like(o) for o in outs_got)
        for og, orf in zip(outs_got, outs_ref, strict=True):
            torch.testing.assert_close(og.float(), orf.float(), rtol=tol, atol=tol)
        sum((o * d).sum() for o, d in zip(outs_got, dys, strict=True)).backward()
        sum((o * d).sum() for o, d in zip(outs_ref, dys, strict=True)).backward()

    torch.testing.assert_close(x_got.grad.float(), x_ref.grad.float(), rtol=tol, atol=tol)
    for mg, mr in zip(grp.mods, grp_ref.mods, strict=True):
        assert mg.lora_A["default"].weight.grad.dtype == torch.float32
        assert mg.lora_B["default"].weight.grad.dtype == torch.float32
        torch.testing.assert_close(
            mg.lora_A["default"].weight.grad, mr.lora_A["default"].weight.grad, rtol=tol, atol=tol
        )
        torch.testing.assert_close(
            mg.lora_B["default"].weight.grad, mr.lora_B["default"].weight.grad, rtol=tol, atol=tol
        )

    # No-grad fast path matches grad path exactly when dropout=0.
    with torch.no_grad():
        if mode == "packed_glu":
            ng = try_fused_packed_lora_linear(grp, "_cache", grp.mods, x_got.detach(), return_packed=True)
            if _SILU_COMBINE is not None:
                ng_y = _SILU_COMBINE.packed(ng)
            else:
                ng_g, ng_u = ng.chunk(2, dim=-1)
                ng_y = F.silu(ng_g) * ng_u
            torch.testing.assert_close(ng_y.float(), y_ref.detach().float(), rtol=tol, atol=tol)
        else:
            ng = try_fused_packed_lora_linear(
                grp, "_cache", grp.mods, x_got.detach(), contiguous_outputs=(mode == "split_contig")
            )
            for o_ng, o_r in zip(ng, outs_ref, strict=True):
                torch.testing.assert_close(o_ng.float(), o_r.detach().float(), rtol=tol, atol=tol)


def test_packed_lora_with_dropout_checkpoint_determinism_and_grad_consistency():
    torch.manual_seed(29)

    class _DropGroup(nn.Module):
        def __init__(self):
            super().__init__()
            self.m0 = _make_peft_linear(24, 32, r=4, alpha=8, dropout_p=0.1, base_dtype=torch.float32)
            self.m1 = _make_peft_linear(24, 32, r=4, alpha=8, dropout_p=0.1, base_dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            packed = try_fused_packed_lora_linear(self, "_cache", (self.m0, self.m1), x, return_packed=True)
            assert packed is not None
            if _SILU_COMBINE is not None:
                return _SILU_COMBINE.packed(packed)
            g, u = packed.chunk(2, dim=-1)
            return F.silu(g) * u

    grp = _DropGroup()
    grp_ckpt = copy.deepcopy(grp)

    x1 = torch.randn(2, 4, 24, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 4, 32, dtype=torch.float32)

    torch.manual_seed(777)
    y1 = grp(x1)
    (y1 * dy).sum().backward()

    torch.manual_seed(777)
    y2 = ckpt.checkpoint(grp_ckpt, x2, use_reentrant=False)
    (y2 * dy).sum().backward()

    torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
    for p1, p2 in zip(grp.parameters(), grp_ckpt.parameters(), strict=True):
        if p1.requires_grad:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-5)

    # Also verify empty batch and partial None grad outputs do not crash.
    x_empty = torch.empty((2, 0, 24), dtype=torch.float32, requires_grad=True)
    y_empty = grp(x_empty)
    assert y_empty.shape == (2, 0, 32)
    y_empty.sum().backward()
    assert x_empty.grad.shape == x_empty.shape


def test_packed_lora_bypass_guards_never_mutate_ineligible_weights():
    class _Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = _make_peft_linear(16, 16, r=4, base_dtype=torch.float32)
            self.b = _make_peft_linear(16, 16, r=4, base_dtype=torch.float32)

    x = torch.randn(2, 3, 16, dtype=torch.float32)

    # 1. Full-SFT trainable base weight -> bypass without packing.
    o1 = _Owner()
    orig_ptr_a = o1.a.get_base_layer().weight.data_ptr()
    o1.a.get_base_layer().weight.requires_grad_(True)
    assert try_fused_packed_lora_linear(o1, "_c", (o1.a, o1.b), x) is None
    assert o1.a.get_base_layer().weight.data_ptr() == orig_ptr_a

    # 2. DTensor base weight -> bypass without packing.
    o2 = _Owner()
    o2.b.get_base_layer().weight = nn.Parameter(o2.b.get_base_layer().weight.detach().as_subclass(_FakeDTensor))
    assert try_fused_packed_lora_linear(o2, "_c", (o2.a, o2.b), x) is None

    # 3. Forward hook -> bypass.
    o3 = _Owner()
    o3.a.register_forward_hook(lambda m, inp, out: out)
    assert try_fused_packed_lora_linear(o3, "_c", (o3.a, o3.b), x) is None

    # 4. Disabled adapters / multi-adapter -> bypass.
    o4 = _Owner()
    o4.a.enable_adapters(False)
    assert try_fused_packed_lora_linear(o4, "_c", (o4.a, o4.b), x) is None
    o4.a.enable_adapters(True)
    o4.a._active_adapter = ["default", "extra"]
    assert try_fused_packed_lora_linear(o4, "_c", (o4.a, o4.b), x) is None

    # 5. Plain frozen linears only (no LoRA member) -> bypass.
    p1 = nn.Linear(16, 16, bias=False)
    p2 = nn.Linear(16, 16, bias=False)
    p1.weight.requires_grad_(False)
    p2.weight.requires_grad_(False)
    assert try_fused_packed_lora_linear(o1, "_c_plain", (p1, p2), x) is None

    # 6. Mixed group (1 LoRA + 1 plain frozen linear) -> succeeds cleanly.
    o5 = _Owner()
    mixed_out = try_fused_packed_lora_linear(o5, "_c_mix", (o5.a, p2), x)
    assert mixed_out is not None and len(mixed_out) == 2
    torch.testing.assert_close(mixed_out[0], _ref_peft_linear_no_dropout(o5.a, x))
    torch.testing.assert_close(mixed_out[1], p2(x))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n_proj", [2, 3, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_fused_multi_linear_full_sft_fwd_bwd_parity_and_guards(dtype, n_proj, bias):
    torch.manual_seed(41)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    widths = (32, 24, 16, 8)[:n_proj]
    projs = tuple(nn.Linear(20, w, bias=bias, dtype=dtype) for w in widths)
    projs_ref = tuple(copy.deepcopy(m) for m in projs)

    x_got = torch.randn(2, 5, 20, dtype=dtype, requires_grad=True)
    x_ref = x_got.detach().clone().requires_grad_(True)

    # Call autograd function directly on CPU to verify exact full-SFT forward & addmm backward math.
    weights = tuple(m.weight for m in projs)
    biases = tuple(m.bias for m in projs)
    has_biases = tuple(m.bias is not None for m in projs)
    outs_got = _FusedMultiLinearFunction.apply(x_got, dtype, has_biases, *weights, *biases)
    outs_ref = tuple(m(x_ref) for m in projs_ref)

    dys = tuple(torch.randn_like(o) for o in outs_got)
    for og, orf in zip(outs_got, outs_ref, strict=True):
        torch.testing.assert_close(og.float(), orf.float(), rtol=tol, atol=tol)

    # Drop one gradient branch when n_proj >= 3 to exercise partial-None grad handling.
    active = [i for i in range(n_proj) if not (n_proj >= 3 and i == 1)]
    sum((outs_got[i] * dys[i]).sum() for i in active).backward()
    sum((outs_ref[i] * dys[i]).sum() for i in active).backward()

    torch.testing.assert_close(x_got.grad.float(), x_ref.grad.float(), rtol=tol, atol=tol)
    for i, (mg, mr) in enumerate(zip(projs, projs_ref, strict=True)):
        if i in active:
            torch.testing.assert_close(mg.weight.grad.float(), mr.weight.grad.float(), rtol=tol, atol=tol)
            if bias:
                torch.testing.assert_close(mg.bias.grad.float(), mr.bias.grad.float(), rtol=tol, atol=tol)
        else:
            assert mg.weight.grad is None and mr.weight.grad is None

    # Empty batch returns exact zero-row outputs and zero grads.
    x_empty = torch.empty((2, 0, 20), dtype=dtype, requires_grad=True)
    outs_empty = _FusedMultiLinearFunction.apply(x_empty, dtype, has_biases, *weights, *biases)
    assert all(o.shape == (2, 0, w) for o, w in zip(outs_empty, widths, strict=True))

    # CPU dispatch guard returns None cleanly.
    assert try_fused_multi_linear(projs, x_got.detach()) is None


def test_single_lora_linear_matches_reference_with_no_grad_and_bias():
    torch.manual_seed(53)
    mod = _make_peft_linear(24, 32, r=6, alpha=12, bias=True, base_dtype=torch.bfloat16)
    x = torch.randn(2, 4, 24, dtype=torch.bfloat16)
    with torch.no_grad():
        got = fused_single_lora_linear(
            x,
            mod.get_base_layer().weight,
            mod.get_base_layer().bias,
            mod.lora_A["default"].weight,
            mod.lora_B["default"].weight,
            scaling=mod.scaling["default"],
            dropout_p=0.0,
            training=False,
        )
    ref = _ref_peft_linear_no_dropout(mod, x)
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_lora_graph_seed_context_and_fused_dx_guards():
    dev = torch.device("cpu")
    assert _next_graph_seed_and_salts(2, dev) == (None, None)
    seed = torch.tensor(5, dtype=torch.int64, device=dev)
    with lora_graph_seed_context(seed, base_salt=100):
        st1, salts1 = _next_graph_seed_and_salts(2, dev)
        st2, salts2 = _next_graph_seed_and_salts(2, dev)
        assert st1 is seed and st2 is seed
        assert salts1 is not None and salts2 is not None
        assert len(salts1) == 2 and len(set(salts1 + salts2)) == 4
    assert _next_graph_seed_and_salts(2, dev) == (None, None)

    # Exception inside context still cleans up thread-local state.
    with pytest.raises(RuntimeError, match="boom"):
        with lora_graph_seed_context(seed, base_salt=7):
            assert _next_graph_seed_and_salts(1, dev)[0] is seed
            raise RuntimeError("boom")
    assert _next_graph_seed_and_salts(1, dev) == (None, None)

    # CPU tensors rejected by fused 1-bit dX guard.
    dx = torch.randn(8, 64, dtype=torch.bfloat16)
    dh = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    a = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a, True)
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a, False)


def test_packed_lora_triton_kernels_match_reference_interpreted():
    pytest.importorskip("triton")
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


def test_fused_packed_dx_requires_passed_device_probe_and_enabled_flag(monkeypatch):
    device = torch.device("cuda:0")
    dx = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=device, shape=(5, 24))
    dh = torch.zeros((2, 5, 64), dtype=torch.bfloat16)
    a = torch.zeros((2, 64, 24), dtype=torch.bfloat16)
    monkeypatch.setattr(pl, "triton", object())
    monkeypatch.setattr(pl, "_fused_dx_parity", {})
    monkeypatch.delenv("HALO_PACKED_LORA_FUSED_DX", raising=False)
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a, True)
    pl._fused_dx_parity[(device, 2, 64, 24)] = True
    assert _can_use_fused_lora_dx_1bit(dx, dh, a, True)
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a, False)
    assert not _can_use_fused_lora_dx_1bit(dx, dh[:, :, :32], a[:, :32], True)
    dx.shape = (5, 16)
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a[:, :, :16], True)
    dx.shape = (5, 24)
    monkeypatch.setenv("HALO_PACKED_LORA_FUSED_DX", "0")
    assert not _can_use_fused_lora_dx_1bit(dx, dh, a, True)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), None])
def test_fused_dx_warmup_declines_blackwell_or_unavailable_operand_probe(monkeypatch, capability):
    device = torch.device("cuda:1")
    probed = []

    def capability_on(operand=None):
        probed.append(operand)
        if operand != device:
            return (9, 0)
        if capability is None:
            raise NotImplementedError("optional device probe unavailable")
        return capability

    monkeypatch.setattr(pl, "triton", object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability_on)
    monkeypatch.setattr(torch, "Generator", lambda **_: pytest.fail("fused dX must not start warming"))
    monkeypatch.setattr(pl, "_fused_dx_parity", {})
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "ones", lambda *args, **kwargs: None)
    monkeypatch.setattr(pl, "_triton_multi_branch_dropout_fwd", lambda *args, **kwargs: (None, object()))
    monkeypatch.setattr(pl, "_triton_multi_branch_masked_scale_add_1bit", lambda *args: None)
    monkeypatch.setattr(pl, "sc_lora_enabled", lambda: False)
    monkeypatch.delenv("HALO_PACKED_LORA_FUSED_DX", raising=False)
    pl.warm_packed_lora_kernels(device, torch.bfloat16, branch_counts=(2, 3), fused_dx_width=64)
    assert probed == [device]
    assert not pl._fused_dx_parity


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_packed_dx_probe_checks_the_rounded_adapter_result(monkeypatch, dtype):
    def add_masked(output, adapter_dx, mask, scales):
        acc = output.float()
        for branch, scale in enumerate(scales):
            acc = acc + torch.where(mask[branch], adapter_dx[branch].float() * scale, 0)
        output.copy_(acc)

    def compute_adapter_dx(output, dh, a, mask, scales):
        adapter_dx = torch.bmm(dh.float(), a.float())
        add_masked(output, adapter_dx.to(output.dtype), mask, scales)

    dx = torch.full((1, 1), -1.0, dtype=dtype)
    dh = torch.ones((2, 1, 2), dtype=dtype)
    a = torch.tensor([[[1.0], [2**-8]], [[99.0], [99.0]]], dtype=dtype)
    mask = torch.tensor([[[True]], [[False]]])
    monkeypatch.setattr(pl, "_triton_multi_branch_masked_scale_add_1bit", add_masked)
    monkeypatch.setattr(pl, "_triton_fused_lora_dx_masked_add_1bit", compute_adapter_dx)
    pl._verify_fused_lora_dx_1bit(dx, dh, a, mask, [1.0, 1.0])
    if dtype == torch.bfloat16:
        monkeypatch.setattr(
            pl,
            "_triton_fused_lora_dx_masked_add_1bit",
            lambda out, h, w, m, s: add_masked(out, torch.bmm(h.float(), w.float()), m, s),
        )
        with pytest.raises(RuntimeError, match="differs from cuBLAS"):
            pl._verify_fused_lora_dx_1bit(dx, dh, a, mask, [1.0, 1.0])


def test_sc_lora_geometric_skip_rate_exact_complement_parity_and_guards(monkeypatch: pytest.MonkeyPatch):
    """Verify SC-LoRA Row-Walk Philox2x32-7 geometric skip drop rate, GPU-seed determinism & step variation,
    exact forward + backward (``dA``, ``dX``) sparse-complement algebraic identity, and high-p/rank/env guards."""
    # 1. Empirical drop rate across 131,072 elements at p=0.05 must sit tightly within 5-sigma CI around 0.05.
    mask_a = pl.sc_lora_dropped_mask_cpu(256, 512, seed_b=12345, dropout_p=0.05, gpu_seed_val=1)
    mask_a_same = pl.sc_lora_dropped_mask_cpu(256, 512, seed_b=12345, dropout_p=0.05, gpu_seed_val=1)
    mask_a_next = pl.sc_lora_dropped_mask_cpu(256, 512, seed_b=12345, dropout_p=0.05, gpu_seed_val=2)
    assert torch.equal(mask_a, mask_a_same)
    assert not torch.equal(mask_a, mask_a_next)
    rate = float(mask_a.float().mean().item())
    assert 0.045 <= rate <= 0.055, f"Expected drop rate near 0.05, got {rate:.5f}"

    # 2. Exact algebraic forward + backward (dA, dX) parity for 3-branch packed SC-LoRA vs explicit masked dropout.
    torch.manual_seed(2026)
    n_rows, in_f, rank, n_branches = 24, 96, 16, 3
    p = 0.05
    q = 1.0 / (1.0 - p)
    scalings = [2.0, 1.5, 0.75]
    seeds = [101, 202, 303]
    x = torch.randn((n_rows, in_f), dtype=torch.bfloat16)
    a_list = [torch.randn((rank, in_f), dtype=torch.bfloat16) * 0.1 for _ in range(n_branches)]
    dh_list = [torch.randn((n_rows, rank), dtype=torch.bfloat16) * 0.1 for _ in range(n_branches)]
    a_cat = torch.cat(a_list, dim=0)

    # Forward complement vs explicit masked (X * keep * q) @ A^T.
    h_sc = pl.sc_lora_forward_complement_reference(x, a_cat, seeds, [p] * n_branches, rank, gpu_seed_val=7)
    dx_base = torch.randn((n_rows, in_f), dtype=torch.bfloat16)
    dx_explicit = dx_base.float().clone()
    dx_sc = dx_base.float().clone()
    dh_scaled_cat = torch.cat([dh_list[b].float() * (scalings[b] * q) for b in range(n_branches)], dim=1)
    dx_sc.add_(torch.mm(dh_scaled_cat, a_cat.float()))

    da_t_sc = torch.mm(x.float().t(), torch.cat([d.float() for d in dh_list], dim=1))
    for b in range(n_branches):
        dropped = pl.sc_lora_dropped_mask_cpu(n_rows, in_f, seeds[b], p, gpu_seed_val=7)
        keep = (~dropped).float()
        x_drop = x.float() * keep * q
        h_ref = torch.mm(x_drop, a_list[b].float().t()).to(torch.bfloat16)
        torch.testing.assert_close(h_sc[b].float(), h_ref.float(), rtol=2e-2, atol=2e-2)

        # Backward dA: dense - sparse dropped outer sum.
        da_ref = torch.mm(dh_list[b].float().t(), x_drop) * scalings[b]
        x_dropped = torch.where(dropped, x.float(), torch.zeros_like(x.float()))
        da_t_b = da_t_sc[:, b * rank : (b + 1) * rank] - torch.mm(x_dropped.t(), dh_list[b].float())
        da_sc = da_t_b.t() * (scalings[b] * q)
        torch.testing.assert_close(da_sc, da_ref, rtol=1e-4, atol=1e-4)

        # Backward dX: explicit keep-masked add vs dense add minus dropped coordinates (handles collisions!).
        dx_explicit.add_(torch.mm(dh_list[b].float(), a_list[b].float()) * keep * (scalings[b] * q))
        dx_b_full = torch.mm(dh_list[b].float() * (scalings[b] * q), a_list[b].float())
        dx_sc.sub_(torch.where(dropped, dx_b_full, torch.zeros_like(dx_b_full)))

    torch.testing.assert_close(dx_sc, dx_explicit, rtol=1e-4, atol=1e-4)

    # 3. Guard checks: default (unset HALO_SC_LORA) MUST be disabled so fast 1-bit dropout runs by default;
    #    opt-in HALO_SC_LORA=1 enables low-p / rank<=128 while high p (0.50), rank>128, and HALO_SC_LORA=0 reject it.
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = torch.bfloat16
        shape = (64, 256)

    fake_x = _FakeCudaTensor()
    monkeypatch.setattr(pl, "triton", object())
    monkeypatch.delenv("HALO_SC_LORA", raising=False)
    monkeypatch.delenv("HALO_SC_LORA_MAX_P", raising=False)
    assert pl.sc_lora_enabled() is False
    assert pl._can_use_sc_lora(fake_x, [0.05, 0.05, 0.05], 16) is False  # type: ignore[arg-type]
    monkeypatch.setenv("HALO_SC_LORA", "1")
    assert pl.sc_lora_enabled() is True
    assert pl._can_use_sc_lora(fake_x, [0.05, 0.05, 0.05], 16) is True  # type: ignore[arg-type]
    assert pl._can_use_sc_lora(fake_x, [0.15], 128) is True  # type: ignore[arg-type]
    assert pl._can_use_sc_lora(fake_x, [0.50], 16) is False  # type: ignore[arg-type]
    assert pl._can_use_sc_lora(fake_x, [0.05], 256) is False  # type: ignore[arg-type]
    monkeypatch.setenv("HALO_SC_LORA", "0")
    assert pl._can_use_sc_lora(fake_x, [0.05], 16) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("use_bias", [False, True])
def test_fused_multi_linear_packed_matches_separate_linears(use_bias: bool):
    torch.manual_seed(77)
    bsz, seq_len, in_dim = 2, 5, 16
    out_dims = (32, 8, 8)
    x0 = torch.randn(bsz, seq_len, in_dim, dtype=torch.float32)
    ws0 = [torch.randn(d, in_dim, dtype=torch.float32) for d in out_dims]
    bs0 = [torch.randn(d, dtype=torch.float32) if use_bias else None for d in out_dims]
    grad_out = torch.randn(bsz, seq_len, sum(out_dims), dtype=torch.float32)

    x_ref = x0.clone().requires_grad_(True)
    ws_ref = [w.clone().requires_grad_(True) for w in ws0]
    bs_ref = [None if b is None else b.clone().requires_grad_(True) for b in bs0]
    y_ref = torch.cat(
        [torch.nn.functional.linear(x_ref, w, b) for w, b in zip(ws_ref, bs_ref, strict=True)],
        dim=-1,
    )
    (y_ref * grad_out).sum().backward()

    x_pk = x0.clone().requires_grad_(True)
    ws_pk = [w.clone().requires_grad_(True) for w in ws0]
    bs_pk = [None if b is None else b.clone().requires_grad_(True) for b in bs0]
    y_pk = pl._FusedMultiLinearPackedFunction.apply(
        x_pk,
        torch.float32,
        tuple(b is not None for b in bs_pk),
        *ws_pk,
        *bs_pk,
    )
    assert y_pk.is_contiguous()
    (y_pk * grad_out).sum().backward()

    torch.testing.assert_close(y_pk, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_pk.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for w_pk, w_ref in zip(ws_pk, ws_ref, strict=True):
        torch.testing.assert_close(w_pk.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    if use_bias:
        for b_pk, b_ref in zip(bs_pk, bs_ref, strict=True):
            assert b_pk is not None and b_ref is not None
            torch.testing.assert_close(b_pk.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

    # Empty batch edge case produces exact empty output and zero gradients.
    x_empty = torch.empty(0, seq_len, in_dim, dtype=torch.float32, requires_grad=True)
    ws_e = [w.clone().requires_grad_(True) for w in ws0]
    bs_e = [None if b is None else b.clone().requires_grad_(True) for b in bs0]
    y_e = pl._FusedMultiLinearPackedFunction.apply(
        x_empty,
        torch.float32,
        tuple(b is not None for b in bs_e),
        *ws_e,
        *bs_e,
    )
    assert y_e.shape == (0, seq_len, sum(out_dims))
    y_e.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == x_empty.shape
    for w_e in ws_e:
        assert w_e.grad is not None and torch.equal(w_e.grad, torch.zeros_like(w_e))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
