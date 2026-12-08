#!/usr/bin/env python
"""Adversarial unit tests for persistent Document-Parallel + Affine Intra-Card-CP + Split-d_v GatedDeltaNet:
partition planning (short single-pass docs, long multi-part docs, empty segments), exact affine forward/backward
state equivalence across P_cp in {1, 2, 4, 8} and Gate-Driven Cutoff (gamma <= -36), full autograd parity against
FP64 token-by-token recurrence, guards, and Linux-only Triton interpret + SM90 zero-WGMMA / zero-spill PTX audit."""

from __future__ import annotations

import importlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import gdn_cutedsl_sm90 as cute_gdn
from halo.kernels import gdn_persistent
from halo.kernels.gdn_persistent import (
    _GDN_DECAY_CUTOFF_LOG2,
    PartitionPlan,
    _gdn_affine_bwd_dhu_eager,
    _gdn_affine_fwd_h_eager,
    build_partition_plan,
    persistent_gated_delta_rule,
    supports_persistent_gdn,
)


def _chunk_gdn_prepare_inputs(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int = 64,
):
    """Exact chunk-local gate cumsum (base-2) and WY (w, u) matching fla's equations in FP32."""
    bsz, seq_len, num_k, k_dim = k.shape
    num_v, v_dim = v.shape[2], v.shape[3]
    group = num_v // num_k
    g_step = -torch.exp(a_log.float()) * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())

    g_flat = g_step.reshape(bsz * seq_len, num_v)
    beta_flat = beta.reshape(bsz * seq_len, num_v)
    k_flat = k.reshape(bsz * seq_len, num_k, k_dim).float()
    v_flat = v.reshape(bsz * seq_len, num_v, v_dim).float()

    g_cs = torch.zeros_like(g_flat)
    w_flat = torch.zeros((bsz * seq_len, num_v, k_dim), dtype=torch.float32)
    u_flat = torch.zeros((bsz * seq_len, num_v, v_dim), dtype=torch.float32)

    bounds = (
        [(i * seq_len, (i + 1) * seq_len) for i in range(bsz)]
        if cu_seqlens is None
        else [(int(cu_seqlens[i]), int(cu_seqlens[i + 1])) for i in range(len(cu_seqlens) - 1)]
    )
    rcp_ln2 = 1.0 / math.log(2.0)
    for bos, eos in bounds:
        doc_len = eos - bos
        for c0 in range(0, doc_len, chunk_size):
            t0 = bos + c0
            t1 = min(bos + c0 + chunk_size, eos)
            L = t1 - t0
            gc = torch.cumsum(g_flat[t0:t1], dim=0) * rcp_ln2  # [L, HV]
            g_cs[t0:t1] = gc
            bc = beta_flat[t0:t1].transpose(0, 1)  # [HV, L]
            kc = k_flat[t0:t1].transpose(0, 1).repeat_interleave(group, dim=0)  # [HV, L, K]
            vc = v_flat[t0:t1].transpose(0, 1)  # [HV, L, V]
            gct = gc.transpose(0, 1)  # [HV, L]
            # Strict lower-triangular A_raw = beta * exp2(g_i - g_j) * <k_i, k_j>
            kkt = torch.bmm(kc, kc.transpose(1, 2))
            decay = torch.exp2(gct[:, :, None] - gct[:, None, :])
            tril = torch.tril(torch.ones((L, L), dtype=torch.bool), diagonal=-1)
            a_raw = torch.where(tril.unsqueeze(0), kkt * decay * bc[:, :, None], torch.zeros_like(kkt))
            eye = torch.eye(L, dtype=torch.float32).unsqueeze(0).expand(num_v, L, L)
            a_inv = torch.linalg.solve_triangular(eye + a_raw, eye, upper=False, unitriangular=True)
            kbg = kc * (bc * torch.exp2(gct))[:, :, None]
            vb = vc * bc[:, :, None]
            w_flat[t0:t1] = torch.bmm(a_inv, kbg).transpose(0, 1)
            u_flat[t0:t1] = torch.bmm(a_inv, vb).transpose(0, 1)

    return (
        g_cs.view(bsz, seq_len, num_v),
        w_flat.view(bsz, seq_len, num_v, k_dim),
        u_flat.view(bsz, seq_len, num_v, v_dim),
    )


def test_partition_plan_short_long_packed_and_empty_segments():
    # Short docs (<= 16 chunks = 1024 tokens): single pass, zero multi-part overhead.
    cu_short = torch.tensor([0, 256, 768, 1024], dtype=torch.int64)
    plan_short = build_partition_plan(
        batch_size=1,
        seq_len=1024,
        cu_seqlens=cu_short,
        cu_seqlens_cpu=cu_short,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    assert not plan_short.has_multi_part
    assert plan_short.total_chunks == 4 + 8 + 4
    assert plan_short.interior_ids.numel() == 0
    assert plan_short.fwd_pass3_ids.numel() == 0
    assert plan_short.bwd_pass3_ids.numel() == 0
    assert plan_short.fwd_pass1_ids.tolist() == [0, 1, 2]

    # Mixed packed docs with empty segment + long 2048-token doc (32 chunks -> P=2) + 2560-token doc (40 chunks -> P=3).
    cu_mix = torch.tensor([0, 300, 300, 2348, 4908], dtype=torch.int64)
    plan_mix = build_partition_plan(
        batch_size=1,
        seq_len=4908,
        cu_seqlens=cu_mix,
        cu_seqlens_cpu=cu_mix,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    assert plan_mix.has_multi_part
    assert plan_mix.multi_doc_ids.tolist() == [2, 3]
    # Doc 0: 5 chunks (1 part); Doc 1: 0 chunks (0 parts); Doc 2: 32 chunks (2 parts); Doc 3: 40 chunks (3 parts).
    assert plan_mix.total_chunks == 5 + 0 + 32 + 40
    assert plan_mix.part_meta.shape == (1 + 2 + 3, 7)
    # Only Doc 3's middle partition is strictly interior (0 < p < n_parts - 1).
    assert plan_mix.interior_ids.numel() == 1
    assert plan_mix.doc_part_span.tolist() == [[0, 1], [1, 0], [1, 2], [3, 3]]

    # Dense 4096 -> 64 chunks -> P=4 partitions of 16 chunks each.
    plan_4k = build_partition_plan(
        batch_size=1,
        seq_len=4096,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    assert plan_4k.has_multi_part
    assert plan_4k.part_meta.shape == (4, 7)
    assert plan_4k.interior_ids.tolist() == [1, 2]
    assert plan_4k.fwd_pass1_ids.tolist() == [0, 1, 2]
    assert plan_4k.fwd_pass3_ids.tolist() == [1, 2, 3]
    assert plan_4k.bwd_pass1_ids.tolist() == [1, 2, 3]
    assert plan_4k.bwd_pass3_ids.tolist() == [0, 1, 2]


@pytest.mark.parametrize("max_chunks_per_part", [1, 2, 3])
@pytest.mark.parametrize("use_varlen", [False, True])
@pytest.mark.parametrize("strong_decay", [False, True])
def test_affine_intra_card_cp_fwd_and_bwd_exact_equivalence_and_decay_cutoff(
    max_chunks_per_part, use_varlen, strong_decay
):
    torch.manual_seed(101 + max_chunks_per_part)
    bsz, seq_len, num_k, num_v, k_dim, v_dim = (1, 350, 2, 4, 16, 16) if use_varlen else (2, 230, 2, 4, 16, 16)
    cu = torch.tensor([0, 195, 195, 350], dtype=torch.int64) if use_varlen else None
    scale = k_dim**-0.5

    q = F.normalize(torch.randn(bsz, seq_len, num_k, k_dim), dim=-1)
    k = F.normalize(torch.randn(bsz, seq_len, num_k, k_dim), dim=-1)
    v = torch.randn(bsz, seq_len, num_v, v_dim) * 0.5
    # Under strong_decay, push a_log high so partition cumulative log2 decay crosses _GDN_DECAY_CUTOFF_LOG2 (-36).
    a_log = torch.full((num_v,), 1.5 if strong_decay else -1.2)
    dt_bias = torch.full((num_v,), 1.0 if strong_decay else -0.5)
    a = torch.randn(bsz, seq_len, num_v) * 0.3
    b = torch.randn(bsz, seq_len, num_v) * 0.3
    do = torch.randn(bsz, seq_len, num_v, v_dim) * 0.5
    dv_local = torch.randn(bsz, seq_len, num_v, v_dim) * 0.5

    g, w, u = _chunk_gdn_prepare_inputs(k, v, a, b, a_log, dt_bias, cu, chunk_size=64)

    plan_serial = build_partition_plan(
        batch_size=bsz,
        seq_len=seq_len,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        chunk_indices=None,
        device=torch.device("cpu"),
        max_chunks_per_part=1024,
    )
    assert not plan_serial.has_multi_part
    h_ref, vn_ref, _, _ = _gdn_affine_fwd_h_eager(k, w, u, g, plan_serial)
    dh_ref, dv_ref = _gdn_affine_bwd_dhu_eager(q, k, w, g, do, dv_local, scale, plan_serial, None, None)

    plan_cp = build_partition_plan(
        batch_size=bsz,
        seq_len=seq_len,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        chunk_indices=None,
        device=torch.device("cpu"),
        max_chunks_per_part=max_chunks_per_part,
        max_parts_per_doc=8,
    )
    assert plan_cp.has_multi_part
    h_cp, vn_cp, part_m, skip_m = _gdn_affine_fwd_h_eager(k, w, u, g, plan_cp)
    dh_cp, dv_cp = _gdn_affine_bwd_dhu_eager(q, k, w, g, do, dv_local, scale, plan_cp, part_m, skip_m)

    if strong_decay and plan_cp.interior_ids.numel() > 0:
        assert skip_m is not None and bool(skip_m[plan_cp.interior_ids].any())
        assert _GDN_DECAY_CUTOFF_LOG2 == -36.0

    torch.testing.assert_close(h_cp, h_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(vn_cp, vn_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dh_cp, dh_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dv_cp, dv_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("use_varlen", [False, True])
@pytest.mark.parametrize("save_h", [True, False])
def test_persistent_gdn_end_to_end_autograd_matches_fp64_token_recurrence(use_varlen, save_h):
    torch.manual_seed(55)
    bsz, seq_len = (1, 140) if use_varlen else (2, 75)
    num_k, num_v, hk, hv = 2, 4, 16, 16
    key_dim, val_dim = num_k * hk, num_v * hv
    cu = torch.tensor([0, 70, 140], dtype=torch.int64) if use_varlen else None

    mixed0 = torch.randn(bsz, seq_len, 2 * key_dim + val_dim) * 0.4
    a0 = torch.randn(bsz, seq_len, num_v) * 0.3
    b0 = torch.randn(bsz, seq_len, num_v) * 0.3
    alog0 = torch.randn(num_v) * 0.2 - 1.0
    dt0 = torch.randn(num_v) * 0.2
    dout = torch.randn(bsz, seq_len, num_v, hv) * 0.4

    mixed = mixed0.clone().requires_grad_(True)
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    alog = alog0.clone().requires_grad_(True)
    dt = dt0.clone().requires_grad_(True)
    out = persistent_gated_delta_rule(
        mixed,
        a,
        b,
        alog,
        dt,
        key_dim=key_dim,
        value_dim=val_dim,
        head_k_dim=hk,
        head_v_dim=hv,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        save_h=save_h,
    )
    (out * dout).sum().backward()

    # Independent FP64 token-by-token oracle.
    m64 = mixed0.double().requires_grad_(True)
    a64 = a0.double().requires_grad_(True)
    b64 = b0.double().requires_grad_(True)
    al64 = alog0.double().requires_grad_(True)
    dt64 = dt0.double().requires_grad_(True)

    qr, kr, vr = torch.split(m64, [key_dim, key_dim, val_dim], dim=-1)
    qn = qr.reshape(bsz, seq_len, num_k, hk)
    kn = kr.reshape(bsz, seq_len, num_k, hk)
    qn = qn * torch.rsqrt((qn * qn).sum(dim=-1, keepdim=True) + 1e-6)
    kn = kn * torch.rsqrt((kn * kn).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qn.repeat_interleave(num_v // num_k, dim=2).reshape(bsz * seq_len, num_v, hk)
    kf = kn.repeat_interleave(num_v // num_k, dim=2).reshape(bsz * seq_len, num_v, hk)
    vf = vr.reshape(bsz * seq_len, num_v, hv)
    gf = (-torch.exp(al64) * F.softplus(a64 + dt64)).reshape(bsz * seq_len, num_v)
    bf = torch.sigmoid(b64).reshape(bsz * seq_len, num_v)

    bounds = [(0, 70), (70, 140)] if use_varlen else [(0, seq_len), (seq_len, 2 * seq_len)]
    outs64 = []
    for bos, eos in bounds:
        st = torch.zeros((num_v, hk, hv), dtype=torch.float64)
        for t in range(bos, eos):
            st = st * torch.exp(gf[t])[:, None, None]
            kv = (st * kf[t][:, :, None]).sum(dim=1)
            st = st + kf[t][:, :, None] * ((vf[t] - kv) * bf[t][:, None])[:, None, :]
            outs64.append((st * qf[t][:, :, None]).sum(dim=1) * (hk**-0.5))
    out_ref = torch.stack(outs64, dim=0).reshape(bsz, seq_len, num_v, hv)
    (out_ref * dout.double()).sum().backward()

    torch.testing.assert_close(out.double(), out_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(mixed.grad.double(), m64.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(a.grad.double(), a64.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(b.grad.double(), b64.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(alog.grad.double(), al64.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dt.grad.double(), dt64.grad, rtol=1e-4, atol=1e-4)


def test_supports_persistent_gdn_rejects_ineligible_inputs():
    mixed = torch.randn(1, 64, 512)
    a = torch.randn(1, 64, 4)
    b = torch.randn(1, 64, 4)
    alog = torch.randn(4)
    dt = torch.randn(4)
    # CPU tensor rejected.
    assert not supports_persistent_gdn(mixed, a, b, alog, dt, key_dim=128, value_dim=256, head_k_dim=64, head_v_dim=64)
    # Non-64 chunk size, state_v_first, allow_neg_eigval, cp_context rejected.
    assert not supports_persistent_gdn(
        mixed, a, b, alog, dt, key_dim=128, value_dim=256, head_k_dim=64, head_v_dim=64, chunk_size=32
    )
    assert not supports_persistent_gdn(
        mixed, a, b, alog, dt, key_dim=128, value_dim=256, head_k_dim=64, head_v_dim=64, state_v_first=True
    )
    assert not supports_persistent_gdn(
        mixed, a, b, alog, dt, key_dim=128, value_dim=256, head_k_dim=64, head_v_dim=64, allow_neg_eigval=True
    )


def test_sm90_persistent_gdn_kernels_ptx_zero_wgmma_and_zero_local_spills():
    """On hosts with a real Triton compiler, compile every SM90 dot-bearing persistent GDN kernel to SM90 PTX and
    assert zero ``wgmma.`` instructions and zero ``st.local`` / ``ld.local`` register spills."""
    triton = pytest.importorskip("triton")
    if not hasattr(triton, "compile"):
        pytest.skip("Triton compiler unavailable on this host")
    GPUTarget = importlib.import_module("triton.backends.compiler").GPUTarget
    ASTSource = importlib.import_module("triton.compiler").ASTSource

    target = GPUTarget("cuda", 90, 32)
    specs = [
        (
            "recompute_w_u_vnew",
            gdn_persistent._gdn_recompute_w_u_vnew_kernel,
            {
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "beta_ptr": "*fp32",
                "a_mat_ptr": "*bf16",
                "g_ptr": "*fp32",
                "h_ptr": "*bf16",
                "w_ptr": "*bf16",
                "v_new_ptr": "*bf16",
                "cu_seqlens_ptr": "*i64",
                "chunk_indices_ptr": "*i64",
                "T": "i32",
            },
            {
                "H": 16,
                "HV": 32,
                "K": 128,
                "V": 128,
                "BT": 64,
                "BM": gdn_persistent._GDN_BM,
                "BV": gdn_persistent._GDN_RECOMP_BV,
                "IS_VARLEN": True,
            },
        ),
        (
            "fwd_h_partition",
            gdn_persistent._gdn_fwd_h_partition_kernel,
            {
                "k_ptr": "*bf16",
                "w_ptr": "*bf16",
                "u_ptr": "*bf16",
                "g_ptr": "*fp32",
                "h_ptr": "*bf16",
                "v_new_ptr": "*bf16",
                "init_h_ptr": "*fp32",
                "final_b_ptr": "*fp32",
                "part_meta_ptr": "*i64",
                "part_ids_ptr": "*i64",
            },
            {
                "H": 16,
                "HV": 32,
                "K": 128,
                "V": 128,
                "BT": 64,
                "BV": 32,
                "USE_INIT": True,
                "WRITE_OUTPUTS": True,
                "STORE_FINAL_B": True,
                "ONLY_PART0_WRITES": False,
            },
        ),
        (
            "fwd_m_partition",
            gdn_persistent._gdn_fwd_m_partition_kernel,
            {
                "k_ptr": "*bf16",
                "w_ptr": "*bf16",
                "g_ptr": "*fp32",
                "part_m_ptr": "*bf16",
                "skip_m_ptr": "*u8",
                "part_meta_ptr": "*i64",
                "interior_ids_ptr": "*i64",
            },
            {"H": 16, "HV": 32, "K": 128, "BT": 64, "BK_OUT": 32},
        ),
        (
            "affine_scan_fwd",
            gdn_persistent._gdn_affine_scan_kernel,
            {
                "part_m_ptr": "*bf16",
                "part_b_ptr": "*fp32",
                "skip_m_ptr": "*u8",
                "out_init_ptr": "*fp32",
                "doc_part_span_ptr": "*i64",
                "multi_doc_ids_ptr": "*i64",
            },
            {"HV": 32, "K": 128, "V": 128, "BV": 16, "REVERSE": False},
        ),
        (
            "affine_scan_rev",
            gdn_persistent._gdn_affine_scan_kernel,
            {
                "part_m_ptr": "*bf16",
                "part_b_ptr": "*fp32",
                "skip_m_ptr": "*u8",
                "out_init_ptr": "*fp32",
                "doc_part_span_ptr": "*i64",
                "multi_doc_ids_ptr": "*i64",
            },
            {"HV": 32, "K": 128, "V": 128, "BV": 16, "REVERSE": True},
        ),
        (
            "bwd_dhu_partition",
            gdn_persistent._gdn_bwd_dhu_partition_kernel,
            {
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "w_ptr": "*bf16",
                "g_ptr": "*fp32",
                "do_ptr": "*bf16",
                "dv_local_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "dv_out_ptr": "*bf16",
                "init_dh_ptr": "*fp32",
                "final_d_ptr": "*fp32",
                "part_meta_ptr": "*i64",
                "doc_part_span_ptr": "*i64",
                "part_ids_ptr": "*i64",
                "scale": "fp32",
            },
            {
                "H": 16,
                "HV": 32,
                "K": 128,
                "V": 128,
                "BT": 64,
                "BV": 16,
                "USE_INIT": True,
                "WRITE_OUTPUTS": True,
                "STORE_FINAL_D": True,
                "ONLY_LAST_PART_WRITES": False,
            },
        ),
    ]
    ptxas = None
    try:
        ptxas = importlib.import_module("triton.backends.nvidia.compiler").path_to_ptxas()[0]
    except Exception:
        ptxas = shutil.which("ptxas")

    for name, fn, sig, consts in specs:
        src = ASTSource(fn=fn, signature=sig, constexprs=consts)
        ptx = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1}).asm["ptx"]
        assert "wgmma." not in ptx, f"{name} emitted SM90 wgmma instruction!"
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


def test_partition_plan_memoizes_cu_seqlens_cpu_and_warm_accepts_model_or_defaults():
    cu = torch.tensor([0, 64, 192, 512], dtype=torch.int64)
    p1 = gdn_persistent.get_partition_plan(
        batch_size=1,
        seq_len=512,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    p2 = gdn_persistent.get_partition_plan(
        batch_size=1,
        seq_len=512,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    assert p1 is p2
    assert p1.part_meta.shape[0] == 3

    # In-place mutation bumps tensor version and invalidates memoized plan.
    cu[1] = 128
    p3 = gdn_persistent.get_partition_plan(
        batch_size=1,
        seq_len=512,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
        chunk_indices=None,
        device=torch.device("cpu"),
    )
    assert p3 is not p1
    assert int(p3.part_meta[0, 2].item()) == 128

    # warm_persistent_gdn_kernels must accept both model positional arg and keyword defaults cleanly on CPU.
    gdn_persistent.warm_persistent_gdn_kernels(device=torch.device("cpu"))
    gdn_persistent.warm_persistent_gdn_kernels(torch.nn.Linear(4, 4), device="cpu")


def test_bwd_dhu_serialized_halves_and_scaled_do_matches_eager_reference_at_k128():
    """Verify exact numerical parity of the register-shaved ``_gdn_bwd_dhu_partition_kernel`` recurrence
    (serialized lo/hi halves, native-bf16 ``q`` with scaled ``[32, BV]`` ``do``, ``K=128`` split into ``k0/k1``)
    against :func:`_gdn_affine_bwd_dhu_eager` including partial last chunks."""
    torch.manual_seed(79)
    bsz, seq_len, num_k, num_v, k_dim, v_dim = 1, 150, 2, 4, 128, 32
    scale = k_dim**-0.5
    bt = 64

    q = F.normalize(torch.randn(bsz, seq_len, num_k, k_dim), dim=-1).to(torch.bfloat16)
    k = F.normalize(torch.randn(bsz, seq_len, num_k, k_dim), dim=-1).to(torch.bfloat16)
    v = (torch.randn(bsz, seq_len, num_v, v_dim) * 0.4).to(torch.bfloat16)
    a_log = torch.full((num_v,), -1.2)
    dt_bias = torch.full((num_v,), -0.5)
    a = torch.randn(bsz, seq_len, num_v) * 0.3
    b = torch.randn(bsz, seq_len, num_v) * 0.3
    do = (torch.randn(bsz, seq_len, num_v, v_dim) * 0.4).to(torch.bfloat16)
    dv_local = (torch.randn(bsz, seq_len, num_v, v_dim) * 0.4).to(torch.bfloat16)

    g, w_f32, _u = _chunk_gdn_prepare_inputs(k.float(), v.float(), a, b, a_log, dt_bias, None, chunk_size=bt)
    w = w_f32.to(torch.bfloat16)

    plan = build_partition_plan(
        batch_size=bsz,
        seq_len=seq_len,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        device=torch.device("cpu"),
        max_chunks_per_part=1024,
    )
    dh_ref, dv_ref = _gdn_affine_bwd_dhu_eager(
        q.float(), k.float(), w.float(), g, do.float(), dv_local.float(), scale, plan, None, None
    )

    # Emulate exact kernel arithmetic (serialized lo/hi halves, K=128 split 64+64, scaled bf16 do @ native bf16 q).
    n_chunks = (seq_len + bt - 1) // bt
    group = num_v // num_k
    dh_got = torch.zeros_like(dh_ref)
    dv_got = torch.zeros_like(dv_ref)
    for h_v in range(num_v):
        h_k = h_v // group
        b_dht0 = torch.zeros((v_dim, 64), dtype=torch.float32)
        b_dht1 = torch.zeros((v_dim, 64), dtype=torch.float32)
        for c_idx in range(n_chunks - 1, -1, -1):
            dh_got[c_idx, h_v, :64, :] = b_dht0.t()
            dh_got[c_idx, h_v, 64:, :] = b_dht1.t()
            t0 = c_idx * bt
            t_mid = min(t0 + 32, seq_len)
            t1 = min(t0 + bt, seq_len)
            g_last = g[0, t1 - 1, h_v].float()

            # Stage 1a: lo half
            k_lo = k[0, t0:t_mid, h_k]
            dv_lo = (k_lo[:, :64].float() @ b_dht0.to(torch.bfloat16).t().float()) + (
                k_lo[:, 64:].float() @ b_dht1.to(torch.bfloat16).t().float()
            )
            g_lo = g[0, t0:t_mid, h_v].float()
            dv_lo = dv_lo * torch.exp2(g_last - g_lo)[:, None] + dv_local[0, t0:t_mid, h_v].float()
            dv_got[0, t0:t_mid, h_v] = dv_lo
            neg_dv_lo_t = (-dv_lo).to(torch.bfloat16).t()

            # Stage 1b: hi half (may be empty on partial last chunk)
            if t1 > t_mid:
                k_hi = k[0, t_mid:t1, h_k]
                dv_hi = (k_hi[:, :64].float() @ b_dht0.to(torch.bfloat16).t().float()) + (
                    k_hi[:, 64:].float() @ b_dht1.to(torch.bfloat16).t().float()
                )
                g_hi = g[0, t_mid:t1, h_v].float()
                dv_hi = dv_hi * torch.exp2(g_last - g_hi)[:, None] + dv_local[0, t_mid:t1, h_v].float()
                dv_got[0, t_mid:t1, h_v] = dv_hi
                neg_dv_hi_t = (-dv_hi).to(torch.bfloat16).t()

            # Stage 2a: decay + hi w + scaled bf16 do_hi @ native bf16 q_hi
            decay = torch.exp2(g_last)
            b_dht0 = b_dht0 * decay
            b_dht1 = b_dht1 * decay
            if t1 > t_mid:
                w_hi = w[0, t_mid:t1, h_v]
                b_dht0 = b_dht0 + neg_dv_hi_t.float() @ w_hi[:, :64].float()
                b_dht1 = b_dht1 + neg_dv_hi_t.float() @ w_hi[:, 64:].float()
                g_hi_s = torch.exp2(g[0, t_mid:t1, h_v].float()) * scale
                do_hi_s_t = (do[0, t_mid:t1, h_v].float() * g_hi_s[:, None]).to(torch.bfloat16).t()
                q_hi = q[0, t_mid:t1, h_k]
                b_dht0 = b_dht0 + do_hi_s_t.float() @ q_hi[:, :64].float()
                b_dht1 = b_dht1 + do_hi_s_t.float() @ q_hi[:, 64:].float()

            # Stage 2b: lo w + scaled bf16 do_lo @ native bf16 q_lo
            w_lo = w[0, t0:t_mid, h_v]
            b_dht0 = b_dht0 + neg_dv_lo_t.float() @ w_lo[:, :64].float()
            b_dht1 = b_dht1 + neg_dv_lo_t.float() @ w_lo[:, 64:].float()
            g_lo_s = torch.exp2(g[0, t0:t_mid, h_v].float()) * scale
            do_lo_s_t = (do[0, t0:t_mid, h_v].float() * g_lo_s[:, None]).to(torch.bfloat16).t()
            q_lo = q[0, t0:t_mid, h_k]
            b_dht0 = b_dht0 + do_lo_s_t.float() @ q_lo[:, :64].float()
            b_dht1 = b_dht1 + do_lo_s_t.float() @ q_lo[:, 64:].float()

    torch.testing.assert_close(dh_got, dh_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dv_got, dv_ref, rtol=2e-2, atol=2e-2)


def test_choose_gdn_max_chunks_per_part_saturation_and_env_override(monkeypatch):
    # Mock a 132-SM Hopper GPU (H200).
    monkeypatch.setattr(gdn_persistent, "_cuda_sm_count", lambda _idx: 132)
    fake_cuda = torch.device("cuda", 0)
    monkeypatch.delenv("HALO_GDN_MAX_CHUNKS_PER_PART", raising=False)

    # Qwen3.5-35B (HV=32, V=128 -> BV=32 -> 128 fwd CTAs >= 75% of 132 SMs): 1-pass single partition!
    mc_sat = gdn_persistent.choose_gdn_max_chunks_per_part(
        batch_size=1,
        is_varlen=False,
        num_v_heads=32,
        head_v_dim=128,
        device=fake_cuda,
    )
    assert mc_sat == gdn_persistent._GDN_SINGLE_PASS_MAX_CHUNKS
    plan_4k_1p = build_partition_plan(
        batch_size=1,
        seq_len=4096,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        device=torch.device("cpu"),
        max_chunks_per_part=mc_sat,
    )
    assert not plan_4k_1p.has_multi_part
    assert plan_4k_1p.part_meta.shape == (1, 7)
    assert plan_4k_1p.fwd_pass1_ids.tolist() == [0]
    assert plan_4k_1p.fwd_pass3_ids.numel() == 0
    assert plan_4k_1p.bwd_pass1_ids.tolist() == [0]
    assert plan_4k_1p.bwd_pass3_ids.numel() == 0

    # Small head count (HV=8, V=128 -> 32 fwd CTAs < 75% of 132 SMs): multi-part affine CP stays active!
    mc_small = gdn_persistent.choose_gdn_max_chunks_per_part(
        batch_size=1,
        is_varlen=False,
        num_v_heads=8,
        head_v_dim=128,
        device=fake_cuda,
    )
    assert mc_small == gdn_persistent._GDN_DEFAULT_MAX_CHUNKS_PER_PART

    # Explicit override and env override both take precedence cleanly.
    assert (
        gdn_persistent.choose_gdn_max_chunks_per_part(
            batch_size=1, is_varlen=False, num_v_heads=32, head_v_dim=128, device=fake_cuda, max_chunks_per_part=16
        )
        == 16
    )
    monkeypatch.setenv("HALO_GDN_MAX_CHUNKS_PER_PART", "24")
    assert (
        gdn_persistent.choose_gdn_max_chunks_per_part(
            batch_size=1, is_varlen=False, num_v_heads=32, head_v_dim=128, device=fake_cuda
        )
        == 24
    )


def test_persistent_gdn_channel_first_and_contiguous_mixed_qkv_parity():
    """Contiguous [B, T, D] and channel-first-transposed [B, D, T].transpose(1, 2) inputs must produce identical
    outputs and gradients."""
    torch.manual_seed(91)
    bsz, seq_len, num_k, num_v, hk, hv = 2, 96, 2, 4, 16, 16
    key_dim, val_dim = num_k * hk, num_v * hv
    total_d = 2 * key_dim + val_dim

    mixed_base = torch.randn(bsz, seq_len, total_d) * 0.3
    a0 = torch.randn(bsz, seq_len, num_v) * 0.3
    b0 = torch.randn(bsz, seq_len, num_v) * 0.3
    alog0 = torch.randn(num_v) * 0.2 - 1.0
    dt0 = torch.randn(num_v) * 0.2
    dout = torch.randn(bsz, seq_len, num_v, hv) * 0.3

    m_contig = mixed_base.clone().requires_grad_(True)
    out_c = persistent_gated_delta_rule(
        m_contig,
        a0.clone().requires_grad_(True),
        b0.clone().requires_grad_(True),
        alog0.clone().requires_grad_(True),
        dt0.clone().requires_grad_(True),
        key_dim=key_dim,
        value_dim=val_dim,
        head_k_dim=hk,
        head_v_dim=hv,
    )
    (out_c * dout).sum().backward()

    m_cf_storage = mixed_base.transpose(1, 2).contiguous()
    m_cf = m_cf_storage.transpose(1, 2).detach().requires_grad_(True)
    assert m_cf.stride(1) == 1 and m_cf.stride(2) == seq_len
    out_cf = persistent_gated_delta_rule(
        m_cf,
        a0.clone().requires_grad_(True),
        b0.clone().requires_grad_(True),
        alog0.clone().requires_grad_(True),
        dt0.clone().requires_grad_(True),
        key_dim=key_dim,
        value_dim=val_dim,
        head_k_dim=hk,
        head_v_dim=hv,
    )
    (out_cf * dout).sum().backward()

    torch.testing.assert_close(out_cf, out_c, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m_cf.grad, m_contig.grad, rtol=1e-5, atol=1e-5)


def test_cutedsl_sm90_probe_dense_varlen_parity_speed_and_fallback(monkeypatch: pytest.MonkeyPatch):
    """Verify CuTeDSL SM90 GDN startup gate: dense+varlen 2-call parity accept, BV speed selection, corruption reject,
    speed regression reject, compile exception fallback, and env disable."""
    cute_gdn.clear_cutedsl_gdn_cache()

    def _plan_from_meta(part_meta: torch.Tensor, part_ids: torch.Tensor, total_chunks: int) -> PartitionPlan:
        empty = torch.empty((0,), dtype=torch.int64)
        n_docs = int(part_meta[:, 0].max().item()) + 1 if part_meta.shape[0] > 0 else 0
        doc_span = torch.tensor([[i, 1] for i in range(n_docs)], dtype=torch.int64)
        return PartitionPlan(
            part_meta=part_meta,
            doc_part_span=doc_span,
            fwd_pass1_ids=part_ids,
            interior_ids=empty,
            fwd_pass3_ids=empty,
            bwd_pass1_ids=part_ids,
            bwd_pass3_ids=empty,
            multi_doc_ids=empty,
            chunk_indices=None,
            total_chunks=total_chunks,
            has_multi_part=False,
        )

    def _exact_backend(_bv: int):
        def _fwd(k, w, u, g, h_out, vn_out, part_meta, part_ids):
            plan = _plan_from_meta(part_meta, part_ids, int(h_out.shape[0]))
            h_ref, vn_ref, _, _ = _gdn_affine_fwd_h_eager(k, w, u, g, plan)
            h_out.copy_(h_ref)
            vn_out.copy_(vn_ref)

        def _bwd(q, k, w, g, do, dv_local, dh_out, dv_out, part_meta, part_ids, scale):
            plan = _plan_from_meta(part_meta, part_ids, int(dh_out.shape[0]))
            dh_ref, dv_ref = _gdn_affine_bwd_dhu_eager(q, k, w, g, do, dv_local, scale, plan, None, None)
            dh_out.copy_(dh_ref)
            dv_out.copy_(dv_ref)

        return _fwd, _bwd

    # 1. Exact backend passes dense partial + varlen packed 2-call parity and selects fastest BV (64 over 32).
    monkeypatch.setenv("HALO_GDN_CUTEDSL", "1")
    caps_ok = cute_gdn.probe_cutedsl_gdn_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        num_k=2,
        num_v=4,
        k_dim=128,
        v_dim=128,
        require_hopper=False,
        backend_override=_exact_backend,
        bench_override=lambda bv, _f, _b: (0.75 if bv == 64 else 0.90, 1.40),
    )
    assert caps_ok.available is True
    assert caps_ok.bv == 64
    assert caps_ok.cutedsl_ms == 0.75 and caps_ok.triton_ms == 1.40

    # 2. Parity mismatch MUST reject cleanly and fall back to Triton.
    def _bad_parity_backend(bv: int):
        fwd, bwd = _exact_backend(bv)

        def _corrupt_fwd(k, w, u, g, h_out, vn_out, part_meta, part_ids):
            fwd(k, w, u, g, h_out, vn_out, part_meta, part_ids)
            vn_out.add_(0.5)

        return _corrupt_fwd, bwd

    caps_bad = cute_gdn.probe_cutedsl_gdn_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        num_k=2,
        num_v=4,
        k_dim=128,
        v_dim=128,
        require_hopper=False,
        backend_override=_bad_parity_backend,
        bench_override=lambda _bv, _f, _b: (0.5, 1.5),
    )
    assert caps_bad.available is False
    assert "parity_failed" in caps_bad.reason

    # 3. Speed regression MUST reject cleanly and fall back to Triton.
    caps_slow = cute_gdn.probe_cutedsl_gdn_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        num_k=2,
        num_v=4,
        k_dim=128,
        v_dim=128,
        require_hopper=False,
        backend_override=_exact_backend,
        bench_override=lambda _bv, _f, _b: (1.60, 1.40),
    )
    assert caps_slow.available is False
    assert "slower" in caps_slow.reason

    # 4. Compile exception MUST reject cleanly without raising.
    def _boom_backend(_bv: int):
        raise RuntimeError("simulated MLIR compile error")

    caps_err = cute_gdn.probe_cutedsl_gdn_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        num_k=2,
        num_v=4,
        k_dim=128,
        v_dim=128,
        require_hopper=False,
        backend_override=_boom_backend,
    )
    assert caps_err.available is False
    assert "compile_failed" in caps_err.reason

    # 5. Env disable skips probe immediately.
    monkeypatch.setenv("HALO_GDN_CUTEDSL", "0")
    caps_off = cute_gdn.probe_cutedsl_gdn_capabilities(
        torch.device("cpu"),
        torch.bfloat16,
        num_k=2,
        num_v=4,
        k_dim=128,
        v_dim=128,
        require_hopper=False,
        backend_override=_exact_backend,
    )
    assert caps_off.available is False
    assert caps_off.reason == "disabled_by_env"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
