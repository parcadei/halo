#!/usr/bin/env python
"""Hopper-safe Triton gated chunk backward: 3-pass tiled math against ``chunk_bwd_dqkwg_torch``, zero-sync varlen
chunk index construction, SM90 dispatch and load-time warmup, SM90 PTX safety (zero WGMMA, zero local spills), and
interpreted Triton execution."""

import ast
import importlib
import inspect
import math
import re
import shutil
import subprocess
import tempfile
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import gated_delta_backward
from halo.kernels.gated_delta_backward import (
    _HOPPER_BK,
    _HOPPER_BM,
    _HOPPER_BT,
    _HOPPER_BV,
    _HOPPER_NUM_STAGES,
    _HOPPER_NUM_WARPS,
    TorchGatedBackwardBackend,
    _dispatch_gated_backward,
    _gated_delta_layouts,
    _hopper_safe_chunk_bwd_dqkwg_kernel,
    _supports_hopper_triton,
    _varlen_chunk_indices,
    chunk_bwd_dqkwg_hopper_triton,
    chunk_bwd_dqkwg_torch,
    warm_hopper_gated_backward,
)
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from tests.common.repo import probe_findings

_INTERPRET_MARKER = "HOPPER_GDN_BWD_MISMATCHES:"
_INTERPRET_PROBE = f"""
import math
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_hopper_triton, chunk_bwd_dqkwg_torch

findings = []
cases = [
    # Triton 3.6's CPU interpreter misreads bf16 tl.dot operands as uint16; exercise every branch (dense/varlen,
    # USE_DW, STATE_V_FIRST, grouped heads, non-multiple K/V, extreme decay) in fp32 here (bf16 runs on CUDA).
    ("dense_dw_fp32", 2, 65, 2, 4, 96, 48, None, True, False, torch.float32, 1.0),
    ("dense_nodw_fp32", 1, 37, 2, 2, 128, 64, None, False, True, torch.float32, 1.0),
    ("varlen_dw_fp32", 1, 130, 2, 4, 80, 50, [0, 5, 5, 70, 130], True, False, torch.float32, 1.0),
    ("extreme_decay", 1, 100, 1, 2, 64, 64, None, True, False, torch.float32, 40.0),
]
for label, b, t, h, hv, k_dim, v_dim, bounds, use_dw, v_first, dtype, g_scale in cases:
    gen = torch.Generator().manual_seed(len(label))
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float32).to(dtype)
    if bounds is None:
        nt = (t + 63) // 64
        h_shape = (b, nt, hv, v_dim, k_dim) if v_first else (b, nt, hv, k_dim, v_dim)
        cu = None
    else:
        nt = sum((e - s + 63) // 64 for s, e in zip(bounds[:-1], bounds[1:], strict=True))
        h_shape = (1, nt, hv, v_dim, k_dim) if v_first else (1, nt, hv, k_dim, v_dim)
        cu = torch.tensor(bounds, dtype=torch.long)
    g = (-torch.rand(b, t, hv, generator=gen, dtype=torch.float32).cumsum(1) * 0.3 * g_scale) / math.log(2)
    call = dict(
        q=rand(b, t, h, k_dim),
        k=rand(b, t, h, k_dim),
        v=rand(b, t, hv, v_dim),
        do=rand(b, t, hv, v_dim),
        h=rand(*h_shape) * 0.1,
        dh=rand(*h_shape) * 0.1,
        w=rand(b, t, hv, k_dim) if use_dw else None,
        g=g,
        dv=rand(b, t, hv, v_dim) if use_dw else None,
        scale=k_dim**-0.5,
        state_v_first=v_first,
        cu_seqlens=cu,
        chunk_size=64,
    )
    got = chunk_bwd_dqkwg_hopper_triton(**call)
    ref = chunk_bwd_dqkwg_torch(**call)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    for name, a, b_ref in zip(("dq", "dk", "dw", "dg"), got, ref, strict=True):
        if b_ref is None:
            if a is not None:
                findings.append(f"{{label}} {{name}} expected None")
            continue
        if not torch.isfinite(a).all():
            findings.append(f"{{label}} {{name}} non-finite")
            continue
        err = (a.float() - b_ref.float()).abs().max().item()
        denom = max(b_ref.float().abs().max().item(), 1.0)
        if err / denom > tol:
            findings.append(f"{{label}} {{name}} rel_err={{err / denom:.2e}} > {{tol}}")
print({_INTERPRET_MARKER!r} + "|".join(findings))
"""


def _three_pass_tiled_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = _HOPPER_BT,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Pure-PyTorch mirror of ``_hopper_safe_chunk_bwd_dqkwg_kernel``'s block-lower-triangular ``[BM, BM]`` (32x32)
    decomposition (``L00``, ``L10``, ``L11``; skipping upper-right zero ``U01``), pre-exp2 exponent masking, K/V tiling
    (BK=64, BV=32), and K-block ``dg`` reduction."""
    assert g is not None
    batch, length, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    group = value_heads // heads
    scale = float(key_dim**-0.5 if scale is None else scale)
    bt, bm, bk, bv = chunk_size, _HOPPER_BM, _HOPPER_BK, _HOPPER_BV
    assert bt == 2 * bm
    nk = (key_dim + bk - 1) // bk
    nv = (value_dim + bv - 1) // bv

    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])
    is_varlen = cu_seqlens is not None
    if is_varlen:
        indices = (
            _varlen_chunk_indices(cu_seqlens, bt, total_chunks=states.shape[0])
            if chunk_indices is None
            else chunk_indices
        )
        nt = indices.shape[0]
        indices_list = indices.tolist()
        bounds_list = cu_seqlens.tolist()
    else:
        indices_list = []
        bounds_list = []
        nt = (length + bt - 1) // bt

    use_dw = w is not None and dv is not None
    dq_buf = q.new_zeros(batch, length, value_heads, key_dim)
    dk_buf = k.new_zeros(batch, length, value_heads, key_dim)
    dw_buf = None if w is None else w.new_zeros(batch, length, value_heads, key_dim)
    dg_buf = torch.zeros((nk, batch, length, value_heads), dtype=torch.float32, device=g.device)

    q_flat = q.reshape(batch * length, heads, key_dim)
    k_flat = k.reshape(batch * length, heads, key_dim)
    v_flat = v.reshape(batch * length, value_heads, value_dim)
    do_flat = do.reshape(batch * length, value_heads, value_dim)
    g_flat = g.reshape(batch * length, value_heads)
    dv_flat = None if dv is None else dv.reshape(batch * length, value_heads, value_dim)
    dq_flat = dq_buf.view(batch * length, value_heads, key_dim)
    dk_flat = dk_buf.view(batch * length, value_heads, key_dim)
    dw_flat = None if dw_buf is None else dw_buf.view(batch * length, value_heads, key_dim)
    dg_flat = dg_buf.view(nk, batch * length, value_heads)

    o_t0 = torch.arange(0, bm, device=q.device)
    o_t1 = torch.arange(bm, bt, device=q.device)
    for i_k in range(nk):
        k0, k1 = i_k * bk, min((i_k + 1) * bk, key_dim)
        k_len = k1 - k0
        for i_t in range(nt):
            for i_bhv in range(batch * value_heads):
                if is_varlen:
                    i_hv = i_bhv
                    i_n, i_tc = indices_list[i_t]
                    bos, eos = bounds_list[i_n], bounds_list[i_n + 1]
                    t_start = bos + i_tc * bt
                    chunk_len = max(min(bt, eos - t_start), 0)
                    state_chunk = i_t
                else:
                    i_b, i_hv = divmod(i_bhv, value_heads)
                    t_start = i_b * length + i_t * bt
                    chunk_len = max(min(bt, length - i_t * bt), 0)
                    state_chunk = i_b * nt + i_t
                if chunk_len == 0:
                    continue
                i_h = i_hv // group
                len0 = min(bm, chunk_len)
                len1 = max(chunk_len - bm, 0)
                s0 = slice(t_start, t_start + len0)
                s1 = slice(t_start + bm, t_start + bm + len1)
                m_t0 = o_t0 < chunk_len
                m_t1 = o_t1 < chunk_len
                last_idx = chunk_len - 1

                b_g0 = torch.zeros(bm, dtype=torch.float32, device=q.device)
                b_g1 = torch.zeros(bm, dtype=torch.float32, device=q.device)
                b_g0[:len0] = g_flat[s0, i_hv].float()
                if len1 > 0:
                    b_g1[:len1] = g_flat[s1, i_hv].float()
                b_g_last = g_flat[t_start + last_idx, i_hv].float()

                # Pass A1 (top half 0..BM-1): L00 lower-tri block + inter-chunk dq_0 (U01 == 0 skipped).
                b_ds00 = torch.zeros((bm, bm), dtype=torch.float32, device=q.device)
                b_dq0 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                for i_v in range(nv):
                    v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                    b_do0 = torch.zeros((bm, v1 - v0), dtype=do.dtype, device=q.device)
                    b_v0 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                    b_do0[:len0] = do_flat[s0, i_hv, v0:v1]
                    b_v0[:len0] = v_flat[s0, i_hv, v0:v1]
                    b_ds00 = b_ds00 + b_do0.float() @ b_v0.float().T
                    st = states[state_chunk, i_hv]
                    b_ht = (st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T).to(do.dtype)
                    b_dq0 = b_dq0 + b_do0.float() @ b_ht.float()
                b_dq0 = torch.where(
                    m_t0[:, None], b_dq0 * (torch.exp2(torch.where(m_t0, b_g0, 0.0))[:, None] * scale), 0.0
                )
                m_00 = (o_t0[:, None] >= o_t0[None, :]) & m_t0[:, None] & m_t0[None, :]
                b_ds00 = torch.where(
                    m_00, b_ds00 * torch.exp2(torch.where(m_00, b_g0[:, None] - b_g0[None, :], 0.0)) * scale, 0.0
                )
                b_ds00_k = b_ds00.to(k.dtype)
                b_k0 = torch.zeros((bm, k_len), dtype=k.dtype, device=q.device)
                b_k0[:len0] = k_flat[s0, i_h, k0:k1]
                b_dq0 = b_dq0 + b_ds00_k.float() @ b_k0.float()
                dq_flat[s0, i_hv, k0:k1] = b_dq0[:len0].to(q.dtype)

                b_q0 = torch.zeros((bm, k_len), dtype=q.dtype, device=q.device)
                b_q0[:len0] = q_flat[s0, i_h, k0:k1]
                b_dg0 = (b_dq0 * b_q0.float()).sum(dim=1)
                b_dk0 = b_ds00_k.float().T @ b_q0.float()

                # Pass A2 (bottom half BM..BT-1): L10 full + L11 lower-tri + dq_1 + dk_intra_{0,1}.
                b_ds10 = torch.zeros((bm, bm), dtype=torch.float32, device=q.device)
                b_ds11 = torch.zeros((bm, bm), dtype=torch.float32, device=q.device)
                b_dq1 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                for i_v in range(nv):
                    v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                    b_do1 = torch.zeros((bm, v1 - v0), dtype=do.dtype, device=q.device)
                    b_v0 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                    b_v1 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                    b_v0[:len0] = v_flat[s0, i_hv, v0:v1]
                    if len1 > 0:
                        b_do1[:len1] = do_flat[s1, i_hv, v0:v1]
                        b_v1[:len1] = v_flat[s1, i_hv, v0:v1]
                    b_ds10 = b_ds10 + b_do1.float() @ b_v0.float().T
                    b_ds11 = b_ds11 + b_do1.float() @ b_v1.float().T
                    st = states[state_chunk, i_hv]
                    b_ht = (st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T).to(do.dtype)
                    b_dq1 = b_dq1 + b_do1.float() @ b_ht.float()
                b_dq1 = torch.where(
                    m_t1[:, None], b_dq1 * (torch.exp2(torch.where(m_t1, b_g1, 0.0))[:, None] * scale), 0.0
                )
                m_10 = m_t1[:, None] & m_t0[None, :]
                b_ds10 = torch.where(
                    m_10, b_ds10 * torch.exp2(torch.where(m_10, b_g1[:, None] - b_g0[None, :], 0.0)) * scale, 0.0
                )
                b_ds10_k = b_ds10.to(k.dtype)
                b_dq1 = b_dq1 + b_ds10_k.float() @ b_k0.float()

                m_11 = (o_t1[:, None] >= o_t1[None, :]) & m_t1[:, None] & m_t1[None, :]
                b_ds11 = torch.where(
                    m_11, b_ds11 * torch.exp2(torch.where(m_11, b_g1[:, None] - b_g1[None, :], 0.0)) * scale, 0.0
                )
                b_ds11_k = b_ds11.to(k.dtype)
                b_k1 = torch.zeros((bm, k_len), dtype=k.dtype, device=q.device)
                if len1 > 0:
                    b_k1[:len1] = k_flat[s1, i_h, k0:k1]
                b_dq1 = b_dq1 + b_ds11_k.float() @ b_k1.float()
                if len1 > 0:
                    dq_flat[s1, i_hv, k0:k1] = b_dq1[:len1].to(q.dtype)

                b_q1 = torch.zeros((bm, k_len), dtype=q.dtype, device=q.device)
                if len1 > 0:
                    b_q1[:len1] = q_flat[s1, i_h, k0:k1]
                b_dg1 = (b_dq1 * b_q1.float()).sum(dim=1)
                b_dk0 = b_dk0 + b_ds10_k.float().T @ b_q1.float()
                b_dk1 = b_ds11_k.float().T @ b_q1.float()

                # Pass C: inter-chunk key gradients and b_dg_last across V tiles.
                b_dk_inter0 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                b_dk_inter1 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                b_dg_last_k = torch.zeros((k_len,), dtype=torch.float32, device=q.device)
                for i_v in range(nv):
                    v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                    b_v0 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                    b_v1 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                    b_v0[:len0] = v_flat[s0, i_hv, v0:v1]
                    if len1 > 0:
                        b_v1[:len1] = v_flat[s1, i_hv, v0:v1]
                    st = states[state_chunk, i_hv]
                    dst = state_grads[state_chunk, i_hv]
                    b_ht = st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T
                    b_dht = dst[v0:v1, k0:k1] if state_v_first else dst[k0:k1, v0:v1].T
                    b_dg_last_k = b_dg_last_k + (b_ht.float() * b_dht.float()).sum(dim=0)
                    b_dht_v = b_dht.to(v.dtype).float()
                    b_dk_inter0 = b_dk_inter0 + b_v0.float() @ b_dht_v
                    b_dk_inter1 = b_dk_inter1 + b_v1.float() @ b_dht_v

                b_dg_last = b_dg_last_k.sum() * torch.exp2(b_g_last)
                b_dk_inter0 = torch.where(
                    m_t0[:, None], b_dk_inter0 * torch.exp2(torch.where(m_t0, b_g_last - b_g0, 0.0))[:, None], 0.0
                )
                b_dk_inter1 = torch.where(
                    m_t1[:, None], b_dk_inter1 * torch.exp2(torch.where(m_t1, b_g_last - b_g1, 0.0))[:, None], 0.0
                )
                b_dg_last = b_dg_last + (b_dk_inter0 * b_k0.float()).sum() + (b_dk_inter1 * b_k1.float()).sum()
                b_dk0 = b_dk_inter0 + b_dk0
                b_dk1 = b_dk_inter1 + b_dk1
                dk_flat[s0, i_hv, k0:k1] = b_dk0[:len0].to(k.dtype)
                if len1 > 0:
                    dk_flat[s1, i_hv, k0:k1] = b_dk1[:len1].to(k.dtype)

                b_dg0 = b_dg0 - (b_dk0 * b_k0.float()).sum(dim=1)
                b_dg1 = b_dg1 - (b_dk1 * b_k1.float()).sum(dim=1)
                b_dg0 = torch.where(o_t0 == last_idx, b_dg0 + b_dg_last, b_dg0)
                b_dg1 = torch.where(o_t1 == last_idx, b_dg1 + b_dg_last, b_dg1)
                dg_flat[i_k, s0, i_hv] = b_dg0[:len0]
                if len1 > 0:
                    dg_flat[i_k, s1, i_hv] = b_dg1[:len1]

                # Pass D: optional b_dw_{0,1}.
                if use_dw:
                    b_dw0 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                    b_dw1 = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                    for i_v in range(nv):
                        v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                        b_dv0 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                        b_dv1 = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                        b_dv0[:len0] = dv_flat[s0, i_hv, v0:v1].to(v.dtype)
                        if len1 > 0:
                            b_dv1[:len1] = dv_flat[s1, i_hv, v0:v1].to(v.dtype)
                        st = states[state_chunk, i_hv]
                        b_ht = (st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T).to(v.dtype)
                        b_dw0 = b_dw0 - b_dv0.float() @ b_ht.float()
                        b_dw1 = b_dw1 - b_dv1.float() @ b_ht.float()
                    dw_flat[s0, i_hv, k0:k1] = b_dw0[:len0].to(w.dtype)
                    if len1 > 0:
                        dw_flat[s1, i_hv, k0:k1] = b_dw1[:len1].to(w.dtype)

    if group == 1:
        dq, dk = dq_buf, dk_buf
    else:
        dq = dq_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(q.dtype)
        dk = dk_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(k.dtype)
    dg = dg_buf[0] if nk == 1 else dg_buf.sum(dim=0)
    return dq, dk, None if dw_buf is None else dw_buf.view_as(w), dg.view_as(g)


def _make_inputs(
    batch: int,
    length: int,
    heads: int,
    value_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    cu_seqlens: list[int] | None,
    use_dw: bool,
    state_v_first: bool,
    dtype: torch.dtype,
    g_scale: float = 1.0,
    seed: int = 0,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float32).to(dtype)  # noqa: E731
    if cu_seqlens is None:
        chunks = (length + _HOPPER_BT - 1) // _HOPPER_BT
        h_shape = (
            (batch, chunks, value_heads, value_dim, key_dim)
            if state_v_first
            else (
                batch,
                chunks,
                value_heads,
                key_dim,
                value_dim,
            )
        )
        bounds = None
    else:
        chunks = sum(
            (e - s + _HOPPER_BT - 1) // _HOPPER_BT for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True)
        )
        h_shape = (
            (1, chunks, value_heads, value_dim, key_dim)
            if state_v_first
            else (
                1,
                chunks,
                value_heads,
                key_dim,
                value_dim,
            )
        )
        bounds = torch.tensor(cu_seqlens, dtype=torch.long)
    g = (
        -torch.rand(batch, length, value_heads, generator=gen, dtype=torch.float32).cumsum(1) * 0.3 * g_scale
    ) / math.log(2)
    return {
        "q": rand(batch, length, heads, key_dim),
        "k": rand(batch, length, heads, key_dim),
        "v": rand(batch, length, value_heads, value_dim),
        "do": rand(batch, length, value_heads, value_dim),
        "h": rand(*h_shape) * 0.1,
        "dh": rand(*h_shape) * 0.1,
        "w": rand(batch, length, value_heads, key_dim) if use_dw else None,
        "g": g,
        "dv": rand(batch, length, value_heads, value_dim) if use_dw else None,
        "scale": key_dim**-0.5,
        "state_v_first": state_v_first,
        "cu_seqlens": bounds,
        "chunk_size": _HOPPER_BT,
    }


@pytest.mark.parametrize(
    ("length", "cu_seqlens", "key_dim", "value_dim", "heads", "value_heads", "use_dw", "state_v_first", "dtype"),
    [
        (37, None, 64, 32, 2, 2, False, False, torch.float32),
        (65, None, 128, 128, 2, 4, True, False, torch.bfloat16),
        (130, None, 96, 48, 1, 3, True, True, torch.float32),
        (130, [0, 5, 5, 70, 71, 130], 80, 50, 2, 4, True, False, torch.bfloat16),
        (95, [0, 31, 95], 128, 64, 2, 2, False, True, torch.float32),
    ],
    ids=[
        "partial_37_nodw_fp32",
        "partial_65_grouped_dw_bf16",
        "dense_130_nonmult_kv_vfirst_fp32",
        "varlen_130_empty_seg_nonmult_bf16",
        "varlen_95_nodw_vfirst_fp32",
    ],
)
def test_three_pass_tiled_split_matches_torch_backend(
    length, cu_seqlens, key_dim, value_dim, heads, value_heads, use_dw, state_v_first, dtype
):
    """The 3-pass sequential tile split matches ``chunk_bwd_dqkwg_torch`` across dense/varlen, USE_DW, non-multiple
    K/V, partial last chunks, state_v_first, grouped heads, and fp32/bf16."""
    batch = 1 if cu_seqlens is not None else 2
    call = _make_inputs(
        batch,
        length,
        heads,
        value_heads,
        key_dim,
        value_dim,
        cu_seqlens=cu_seqlens,
        use_dw=use_dw,
        state_v_first=state_v_first,
        dtype=dtype,
        seed=length + key_dim,
    )
    got = _three_pass_tiled_reference(**call)
    ref = chunk_bwd_dqkwg_torch(**call)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    for name, a, b in zip(("dq", "dk", "dw", "dg"), got, ref, strict=True):
        if b is None:
            assert a is None, f"{name} should be None when w is None"
            continue
        assert torch.isfinite(a).all(), f"{name} holds a non-finite value"
        torch.testing.assert_close(a.float(), b.float(), rtol=tol, atol=tol, msg=lambda m, n=name: f"{n}: {m}")


def test_three_pass_split_stays_finite_under_extreme_decay_beside_padding():
    """Padding rows beside g <= -290 must never overflow exp2(+290) -> inf * 0 = NaN."""
    call = _make_inputs(
        1, 100, 1, 2, 64, 64, cu_seqlens=None, use_dw=True, state_v_first=False, dtype=torch.float32, g_scale=40.0
    )
    assert call["g"].min().item() < -290.0, "premise: decay did not reach -290"
    got = _three_pass_tiled_reference(**call)
    ref = chunk_bwd_dqkwg_torch(**call)
    for name, a, b in zip(("dq", "dk", "dw", "dg"), got, ref, strict=True):
        assert torch.isfinite(a).all(), f"{name} overflowed to NaN/Inf beside padding rows"
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_varlen_chunk_indices_always_passes_output_size_for_zero_sync(monkeypatch):
    """Passing ``total_chunks`` threads ``output_size=total_chunks`` into every ``repeat_interleave`` call so CUDA
    never performs a D2H sync."""
    seen_output_sizes = []
    real_repeat = torch.repeat_interleave

    def checked_repeat(*args, **kwargs):
        seen_output_sizes.append(kwargs.get("output_size"))
        return real_repeat(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", checked_repeat)
    bounds = torch.tensor([0, 5, 5, 70, 71, 140], dtype=torch.long)
    total_chunks = sum((e - s + 63) // 64 for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))
    indices = _varlen_chunk_indices(bounds, 64, total_chunks=total_chunks)

    assert seen_output_sizes == [total_chunks, total_chunks]
    assert indices.tolist() == [[0, 0], [2, 0], [2, 1], [3, 0], [4, 0], [4, 1]]
    assert _varlen_chunk_indices(torch.tensor([0], dtype=torch.long), 64, total_chunks=0).shape == (0, 2)


def test_kernel_source_uses_explicit_pointers_ieee_precision_and_block_tril_32x32():
    """Static pin on Hopper safety invariants: zero ``make_block_ptr``, ``input_precision='ieee'`` on every
    ``tl.dot``, and block-lower-triangular ``BM=32 (< 64), BK=32, BV=32, num_warps=4, num_stages=1``."""
    source = inspect.getsource(_hopper_safe_chunk_bwd_dqkwg_kernel.fn)
    tree = ast.parse(source)
    block_ptr_refs = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == "make_block_ptr")
        or (isinstance(node, ast.Name) and node.id == "make_block_ptr")
    ]
    assert not block_ptr_refs, "kernel must use explicit pointer arithmetic, never tl.make_block_ptr"
    dot_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dot"
    ]
    assert len(dot_calls) >= 10, f"expected >= 10 tl.dot calls, found {len(dot_calls)}"
    for call in dot_calls:
        prec = next((kw.value for kw in call.keywords if kw.arg == "input_precision"), None)
        assert isinstance(prec, ast.Constant) and prec.value == "ieee", "every tl.dot must pin input_precision='ieee'"
    assert (_HOPPER_BT, _HOPPER_BM, _HOPPER_BK, _HOPPER_BV) == (64, 32, 32, 32)
    assert _HOPPER_NUM_WARPS == 4 and _HOPPER_NUM_STAGES == 1


def test_dispatch_routes_cuda_64_token_calls_to_hopper_triton_and_falls_back_otherwise(monkeypatch):
    triton_calls, torch_calls = [], []
    monkeypatch.setattr(
        gated_delta_backward, "chunk_bwd_dqkwg_hopper_triton", lambda **kw: triton_calls.append(kw) or ("t",)
    )
    monkeypatch.setattr(gated_delta_backward, "chunk_bwd_dqkwg_torch", lambda **kw: torch_calls.append(kw) or ("e",))

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    call = _make_inputs(1, 64, 2, 4, 64, 64, cu_seqlens=None, use_dw=True, state_v_first=False, dtype=torch.bfloat16)
    # CPU falls back to torch.
    assert _dispatch_gated_backward(**call) == ("e",)
    assert len(torch_calls) == 1 and not triton_calls

    # CUDA + chunk_size=64 + bf16 routes to Hopper Triton.
    cuda_call = {**call, "q": call["q"].as_subclass(_FakeCudaTensor)}
    assert _supports_hopper_triton(
        cuda_call["q"],
        cuda_call["k"],
        cuda_call["v"],
        cuda_call["do"],
        cuda_call["h"],
        cuda_call["dh"],
        cuda_call["w"],
        cuda_call["g"],
        None,
        cuda_call["dv"],
        64,
    )
    assert TorchGatedBackwardBackend.chunk_bwd_dqkwg(**cuda_call) == ("t",)
    assert len(triton_calls) == 1

    # Non-64 chunk_size or fp64 falls back cleanly to torch even on CUDA.
    assert _dispatch_gated_backward(**{**cuda_call, "chunk_size": 32}) == ("e",)
    assert _dispatch_gated_backward(**{**cuda_call, "q": call["q"].double().as_subclass(_FakeCudaTensor)}) == ("e",)
    assert len(torch_calls) == 3 and len(triton_calls) == 1


def test_hopper_triton_rejects_invalid_arguments_and_handles_empty_sequence():
    call = _make_inputs(1, 64, 2, 2, 64, 64, cu_seqlens=None, use_dw=False, state_v_first=False, dtype=torch.float32)
    with pytest.raises(ValueError, match="per-token gate"):
        chunk_bwd_dqkwg_hopper_triton(**{**call, "g": None})
    with pytest.raises(ValueError, match="per-token gate"):
        chunk_bwd_dqkwg_hopper_triton(**{**call, "g_gamma": torch.zeros(2)})
    with pytest.raises(ValueError, match="chunk_size=64"):
        chunk_bwd_dqkwg_hopper_triton(**{**call, "chunk_size": 32})
    call_b2 = _make_inputs(
        2, 64, 2, 2, 64, 64, cu_seqlens=None, use_dw=False, state_v_first=False, dtype=torch.float32
    )
    with pytest.raises(ValueError, match="batch=1"):
        chunk_bwd_dqkwg_hopper_triton(**{**call_b2, "cu_seqlens": torch.tensor([0, 64], dtype=torch.long)})

    empty = _make_inputs(1, 0, 2, 4, 64, 64, cu_seqlens=None, use_dw=True, state_v_first=False, dtype=torch.bfloat16)
    dq, dk, dw, dg = chunk_bwd_dqkwg_hopper_triton(**empty)
    assert dq.shape == empty["q"].shape and dk.shape == empty["k"].shape
    assert dw is not None and dw.shape == empty["w"].shape and dg.shape == empty["g"].shape


class _FakeGDN(nn.Module):
    def __init__(self, head_k_dim: int, head_v_dim: int, device_type: str = "cuda", proj_dtype=torch.bfloat16):
        super().__init__()
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self._device = torch.device(device_type)
        self._proj_dtype = proj_dtype

    def parameters(self, recurse=True):
        # Put an fp32 1D scalar gate first (like A_log) before the 2D bf16 projection weight.
        return iter(
            [
                types.SimpleNamespace(device=self._device, dtype=torch.float32, ndim=1),
                types.SimpleNamespace(device=self._device, dtype=self._proj_dtype, ndim=2),
            ]
        )


def test_warmup_scans_model_layouts_and_warms_both_dense_and_varlen(monkeypatch):
    """Rank-local warmup compiles both IS_VARLEN=False and IS_VARLEN=True per unique CUDA GDN layout, skips off-CUDA
    and non-Hopper runs, and registers through ``finalize_loaded_model``."""
    warmed_layouts = []
    monkeypatch.setattr(gated_delta_backward, "uses_torch_gated_backward", lambda: True)
    monkeypatch.setattr(
        gated_delta_backward,
        "_warm_hopper_layout",
        lambda k_dim, v_dim, dtype, device: warmed_layouts.append((k_dim, v_dim, dtype, device)),
    )

    model = nn.ModuleList([_FakeGDN(128, 128), _FakeGDN(128, 128), _FakeGDN(64, 128), _FakeGDN(32, 32, "cpu")])
    assert _gated_delta_layouts(model) == {
        (128, 128, torch.bfloat16, torch.device("cuda")),
        (64, 128, torch.bfloat16, torch.device("cuda")),
    }
    warm_hopper_gated_backward(model)
    assert set(warmed_layouts) == {
        (128, 128, torch.bfloat16, torch.device("cuda")),
        (64, 128, torch.bfloat16, torch.device("cuda")),
    }

    # Verify _warm_hopper_layout invokes both dense/varlen and with/without dw.
    monkeypatch.undo()
    warm_modes = []
    monkeypatch.setattr(
        gated_delta_backward,
        "chunk_bwd_dqkwg_hopper_triton",
        lambda **kw: warm_modes.append((kw["cu_seqlens"] is not None, kw["w"] is not None)),
    )
    gated_delta_backward._warm_hopper_layout(128, 128, torch.bfloat16, torch.device("cpu"))
    assert warm_modes == [(False, True), (False, False), (True, True), (True, False)]

    # Off Hopper / Triton >= 3.7.1 is a no-op.
    called = []
    monkeypatch.setattr(gated_delta_backward, "uses_torch_gated_backward", lambda: False)
    monkeypatch.setattr(gated_delta_backward, "_warm_hopper_layout", lambda *a: called.append(a))
    warm_hopper_gated_backward(model)
    assert called == []

    # Finalization registers warm_hopper_gated_backward into kernel_warmups and runs it.
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    monkeypatch.setattr(finalization, "_warn_on_torch_gated_backward", lambda m: None)
    monkeypatch.setattr(finalization, "warm_fla_l2norm", lambda m: None)
    finalize_loaded_model(nn.Linear(2, 2))
    assert warm_hopper_gated_backward in kernel_warmups._warmups


@pytest.mark.parametrize("is_varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("use_dw", [False, True], ids=["no_dw", "with_dw"])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_sm90_compiled_ptx_has_zero_wgmma_and_zero_local_spills(is_varlen, use_dw, dtype):
    """On SM90, block-lower-triangular ``BM=32 (< 64), BK=32, BV=32, num_warps=4, num_stages=1`` must emit zero
    ``wgmma.`` instructions and zero ``st.local`` / ``ld.local`` or ``ptxas -v`` register spills."""
    ptr_ty = f"*{dtype}"
    idx_ty = "*i64" if is_varlen else ptr_ty
    signature = {
        "q_ptr": ptr_ty,
        "k_ptr": ptr_ty,
        "v_ptr": ptr_ty,
        "do_ptr": ptr_ty,
        "h_ptr": ptr_ty,
        "dh_ptr": ptr_ty,
        "g_ptr": "*fp32",
        "dv_ptr": ptr_ty,
        "dq_ptr": ptr_ty,
        "dk_ptr": ptr_ty,
        "dw_ptr": ptr_ty,
        "dg_ptr": "*fp32",
        "cu_seqlens_ptr": idx_ty,
        "chunk_indices_ptr": idx_ty,
        "scale": "fp32",
        "T": "i32",
        "total_tokens": "i32",
        "NT": "i32",
        "H": "i32",
        "HV": "i32",
        "K": "constexpr",
        "V": "constexpr",
        "BT": "constexpr",
        "BM": "constexpr",
        "BK": "constexpr",
        "BV": "constexpr",
        "USE_DW": "constexpr",
        "STATE_V_FIRST": "constexpr",
        "IS_VARLEN": "constexpr",
    }
    source = ASTSource(
        fn=_hopper_safe_chunk_bwd_dqkwg_kernel,
        signature=signature,
        constexprs={
            "K": 128,
            "V": 128,
            "BT": _HOPPER_BT,
            "BM": _HOPPER_BM,
            "BK": _HOPPER_BK,
            "BV": _HOPPER_BV,
            "USE_DW": use_dw,
            "STATE_V_FIRST": False,
            "IS_VARLEN": is_varlen,
        },
    )
    asm = triton.compile(
        source,
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": _HOPPER_NUM_WARPS, "num_stages": _HOPPER_NUM_STAGES},
    ).asm
    ptx = asm["ptx"]
    assert "wgmma." not in ptx, "SM90 PTX emitted WGMMA, which triggers the Hopper FenceAsync miscompile"
    assert "st.local" not in ptx and "ld.local" not in ptx, "SM90 PTX spilled registers to local memory"
    _assert_zero_ptxas_spills(ptx, sm=90)


def _assert_zero_ptxas_spills(ptx: str, *, sm: int) -> None:
    """Verify real physical register allocation via ``ptxas -v`` (PTX virtual registers never show spills)."""
    ptxas = None
    try:
        nvidia_compiler = importlib.import_module("triton.backends.nvidia.compiler")
        ptxas = nvidia_compiler.path_to_ptxas()[0]
    except Exception:
        ptxas = shutil.which("ptxas")
    if not ptxas:
        return
    target_match = re.search(r"\.target\s+(sm_\w+)", ptx)
    arch = target_match.group(1) if target_match else f"sm_{sm}"
    with tempfile.TemporaryDirectory() as tmp:
        ptx_path = Path(tmp) / "kernel.ptx"
        cubin_path = Path(tmp) / "kernel.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, "-v", f"--gpu-name={arch}", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    output = proc.stdout + proc.stderr
    match = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", output)
    if match:
        stores, loads = int(match.group(1)), int(match.group(2))
        assert stores == 0 and loads == 0, f"sm_{sm} ptxas spilled registers: {output}"


def test_gated_delta_layouts_warms_bf16_for_fp32_params_and_normalizes_int32_cu_seqlens(monkeypatch):
    """fp32_non_ep_params warms both bf16 (FSDP2 compute) and fp32, and int32 cu_seqlens normalizes to int64."""
    layouts = _gated_delta_layouts(nn.ModuleList([_FakeGDN(128, 128, "cuda", torch.float32)]))
    assert (128, 128, torch.float32, torch.device("cuda")) in layouts
    assert (128, 128, torch.bfloat16, torch.device("cuda")) in layouts

    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                seen_dtypes.append((args[12].dtype, args[13].dtype))

            return _launch

    monkeypatch.setattr(gated_delta_backward, "_hopper_safe_chunk_bwd_dqkwg_kernel", _FakeKernel())
    q = torch.zeros((1, 64, 1, 64), dtype=torch.bfloat16)
    v = torch.zeros((1, 64, 1, 64), dtype=torch.bfloat16)
    h = torch.zeros((1, 1, 1, 64, 64), dtype=torch.bfloat16)
    g = torch.zeros((1, 64, 1), dtype=torch.float32)
    cu32 = torch.tensor([0, 64], dtype=torch.int32)
    ci32 = torch.tensor([[0, 0]], dtype=torch.int32)
    chunk_bwd_dqkwg_hopper_triton(q, q, v, v, h, h, w=q, g=g, dv=v, cu_seqlens=cu32, chunk_indices=ci32)
    assert seen_dtypes == [(torch.int64, torch.int64)]


def test_hopper_triton_kernel_matches_torch_backend_interpreted():
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
