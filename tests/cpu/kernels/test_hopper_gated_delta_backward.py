#!/usr/bin/env python
"""Hopper-safe Triton gated chunk backward: split-kernel tiled math against ``chunk_bwd_dqkwg_torch``, zero-sync
varlen chunk index construction, SM90 dispatch and load-time warmup, SM90 PTX safety (zero WGMMA, zero local spills
across all 4 split kernels on bf16 and fp32), and interpreted Triton execution."""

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
    _HOPPER_FP32_BK,
    _HOPPER_FP32_BM,
    _HOPPER_FP32_BV,
    _HOPPER_NUM_STAGES,
    _HOPPER_NUM_WARPS,
    TorchGatedBackwardBackend,
    _dispatch_gated_backward,
    _gated_delta_layouts,
    _hopper_safe_chunk_bwd_dk_dg_kernel,
    _hopper_safe_chunk_bwd_dq_kernel,
    _hopper_safe_chunk_bwd_ds_kernel,
    _hopper_safe_chunk_bwd_dw_kernel,
    _hopper_tile_config,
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

_SPLIT_KERNELS = (
    _hopper_safe_chunk_bwd_ds_kernel,
    _hopper_safe_chunk_bwd_dq_kernel,
    _hopper_safe_chunk_bwd_dk_dg_kernel,
    _hopper_safe_chunk_bwd_dw_kernel,
)

_INTERPRET_MARKER = "HOPPER_GDN_BWD_MISMATCHES:"
_INTERPRET_PROBE = f"""
import math
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import gated_delta_backward
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_hopper_triton, chunk_bwd_dqkwg_torch

findings = []
orig_tile_cfg = gated_delta_backward._hopper_tile_config
cases = [
    # Triton 3.6's CPU interpreter misreads bf16 tl.dot operands as uint16; exercise every branch (dense/varlen,
    # with/without dw, STATE_V_FIRST, grouped heads, non-multiple K/V, extreme decay, AND both N_TILES=4 fp32
    # tiling and N_TILES=2 BM=32/BK=64 tiling) in fp32 here (bf16 runs on CUDA).
    ("dense_dw_fp32", 2, 65, 2, 4, 96, 48, None, True, False, torch.float32, 1.0, None),
    ("dense_nodw_fp32", 1, 37, 2, 2, 128, 64, None, False, True, torch.float32, 1.0, None),
    ("varlen_dw_fp32", 1, 130, 2, 4, 80, 50, [0, 5, 5, 70, 130], True, False, torch.float32, 1.0, None),
    ("extreme_decay", 1, 100, 1, 2, 64, 64, None, True, False, torch.float32, 40.0, None),
    ("dense_dw_bm32_bk64", 2, 65, 2, 4, 128, 64, None, True, False, torch.float32, 1.0, (32, 64, 32)),
    ("varlen_dw_bm32_bk64", 1, 130, 2, 4, 96, 48, [0, 5, 5, 70, 130], True, True, torch.float32, 1.0, (32, 64, 32)),
]
for label, b, t, h, hv, k_dim, v_dim, bounds, use_dw, v_first, dtype, g_scale, tile_override in cases:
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
    gated_delta_backward._hopper_tile_config = (
        (lambda *a, cfg=tile_override: cfg) if tile_override is not None else orig_tile_cfg
    )
    try:
        got = chunk_bwd_dqkwg_hopper_triton(**call)
    finally:
        gated_delta_backward._hopper_tile_config = orig_tile_cfg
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


def _split_tiled_reference(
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
    """Pure-PyTorch mirror of the 4 split Hopper kernels (``ds``, ``dq``, ``dk_dg``, ``dw``) with exact lower-triangular
    ``[BM, BM]`` tiling, pre-exp2 exponent masking, K/V tiling, and K-block ``dg`` reduction."""
    assert g is not None
    batch, length, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    group = value_heads // heads
    scale = float(key_dim**-0.5 if scale is None else scale)
    bm, bk, bv = _hopper_tile_config(q, k, v, do)
    bt = chunk_size
    n_tiles = bt // bm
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
    ds_chunks = max(states.shape[0], nt if is_varlen else batch * nt)
    ds_buf = torch.zeros((ds_chunks, value_heads, bt, bt), dtype=k.dtype, device=k.device)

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

    def _chunk_bounds(i_t: int, i_bhv: int) -> tuple[int, int, int, int]:
        if is_varlen:
            i_hv = i_bhv
            i_seg, i_tc = indices_list[i_t]
            bos, eos = bounds_list[i_seg], bounds_list[i_seg + 1]
            t_start = bos + i_tc * bt
            chunk_len = max(min(bt, eos - t_start), 0)
            state_chunk = i_t
        else:
            i_b, i_hv = divmod(i_bhv, value_heads)
            t_start = i_b * length + i_t * bt
            chunk_len = max(min(bt, length - i_t * bt), 0)
            state_chunk = i_b * nt + i_t
        return i_hv, t_start, chunk_len, state_chunk

    # Kernel 1: lower-triangular ds tiles computed once across all i_k.
    for i_t in range(nt):
        for i_bhv in range(batch * value_heads):
            i_hv, t_start, chunk_len, state_chunk = _chunk_bounds(i_t, i_bhv)
            if chunk_len == 0:
                continue
            for i_m in range(n_tiles):
                for i_n in range(i_m + 1):
                    o_tm = i_m * bm + torch.arange(0, bm, device=q.device)
                    o_tn = i_n * bm + torch.arange(0, bm, device=q.device)
                    m_tm = o_tm < chunk_len
                    m_tn = o_tn < chunk_len
                    len_m = int(m_tm.sum().item())
                    len_n = int(m_tn.sum().item())
                    sm = slice(t_start + i_m * bm, t_start + i_m * bm + len_m)
                    sn = slice(t_start + i_n * bm, t_start + i_n * bm + len_n)
                    b_ds = torch.zeros((bm, bm), dtype=torch.float32, device=q.device)
                    for i_v in range(nv):
                        v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                        b_do = torch.zeros((bm, v1 - v0), dtype=do.dtype, device=q.device)
                        b_v = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                        if len_m > 0:
                            b_do[:len_m] = do_flat[sm, i_hv, v0:v1]
                        if len_n > 0:
                            b_v[:len_n] = v_flat[sn, i_hv, v0:v1]
                        b_ds = b_ds + b_do.float() @ b_v.float().T
                    b_gm = torch.zeros(bm, dtype=torch.float32, device=q.device)
                    b_gn = torch.zeros(bm, dtype=torch.float32, device=q.device)
                    if len_m > 0:
                        b_gm[:len_m] = g_flat[sm, i_hv].float()
                    if len_n > 0:
                        b_gn[:len_n] = g_flat[sn, i_hv].float()
                    m_tril = (o_tm[:, None] >= o_tn[None, :]) & m_tm[:, None] & m_tn[None, :]
                    b_ds = torch.where(
                        m_tril,
                        b_ds * torch.exp2(torch.where(m_tril, b_gm[:, None] - b_gn[None, :], 0.0)) * scale,
                        0.0,
                    )
                    ds_buf[state_chunk, i_hv, i_m * bm : (i_m + 1) * bm, i_n * bm : (i_n + 1) * bm] = b_ds.to(k.dtype)

    # Kernels 2, 3, 4: dq + dg_q, dk + dg completion, optional dw.
    for i_k in range(nk):
        k0, k1 = i_k * bk, min((i_k + 1) * bk, key_dim)
        k_len = k1 - k0
        for i_t in range(nt):
            for i_bhv in range(batch * value_heads):
                i_hv, t_start, chunk_len, state_chunk = _chunk_bounds(i_t, i_bhv)
                if chunk_len == 0:
                    continue
                i_h = i_hv // group
                last_idx = chunk_len - 1
                st = states[state_chunk, i_hv]
                dst = state_grads[state_chunk, i_hv]
                b_g_last = g_flat[t_start + last_idx, i_hv].float()

                # Kernel 2: dq + dg_q.
                for i_m in range(n_tiles):
                    o_tm = i_m * bm + torch.arange(0, bm, device=q.device)
                    m_tm = o_tm < chunk_len
                    len_m = int(m_tm.sum().item())
                    if len_m == 0:
                        continue
                    sm = slice(t_start + i_m * bm, t_start + i_m * bm + len_m)
                    b_dq = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                    for i_v in range(nv):
                        v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                        b_do = torch.zeros((bm, v1 - v0), dtype=do.dtype, device=q.device)
                        b_do[:len_m] = do_flat[sm, i_hv, v0:v1]
                        b_ht = (st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T).to(do.dtype)
                        b_dq = b_dq + b_do.float() @ b_ht.float()
                    b_gm = torch.zeros(bm, dtype=torch.float32, device=q.device)
                    b_gm[:len_m] = g_flat[sm, i_hv].float()
                    b_dq = torch.where(
                        m_tm[:, None], b_dq * (torch.exp2(torch.where(m_tm, b_gm, 0.0))[:, None] * scale), 0.0
                    )
                    for i_n in range(i_m + 1):
                        o_tn = i_n * bm + torch.arange(0, bm, device=q.device)
                        len_n = int((o_tn < chunk_len).sum().item())
                        sn = slice(t_start + i_n * bm, t_start + i_n * bm + len_n)
                        b_ds = ds_buf[state_chunk, i_hv, i_m * bm : (i_m + 1) * bm, i_n * bm : (i_n + 1) * bm]
                        b_k = torch.zeros((bm, k_len), dtype=k.dtype, device=q.device)
                        if len_n > 0:
                            b_k[:len_n] = k_flat[sn, i_h, k0:k1]
                        b_dq = b_dq + b_ds.float() @ b_k.float()
                    dq_flat[sm, i_hv, k0:k1] = b_dq[:len_m].to(q.dtype)
                    b_q = torch.zeros((bm, k_len), dtype=q.dtype, device=q.device)
                    b_q[:len_m] = q_flat[sm, i_h, k0:k1]
                    dg_flat[i_k, sm, i_hv] = (b_dq * b_q.float()).sum(dim=1)[:len_m]

                # Kernel 3: dk + dg completion.
                b_dg_last_k = torch.zeros((k_len,), dtype=torch.float32, device=q.device)
                for i_v in range(nv):
                    v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                    b_ht = st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T
                    b_dht = dst[v0:v1, k0:k1] if state_v_first else dst[k0:k1, v0:v1].T
                    b_dg_last_k = b_dg_last_k + (b_ht.float() * b_dht.float()).sum(dim=0)
                b_dg_last = b_dg_last_k.sum() * torch.exp2(b_g_last)

                for i_n in range(n_tiles):
                    o_tn = i_n * bm + torch.arange(0, bm, device=q.device)
                    m_tn = o_tn < chunk_len
                    len_n = int(m_tn.sum().item())
                    if len_n == 0:
                        continue
                    sn = slice(t_start + i_n * bm, t_start + i_n * bm + len_n)
                    b_dk = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                    for i_v in range(nv):
                        v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                        b_v = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                        b_v[:len_n] = v_flat[sn, i_hv, v0:v1]
                        b_dht = (dst[v0:v1, k0:k1] if state_v_first else dst[k0:k1, v0:v1].T).to(v.dtype)
                        b_dk = b_dk + b_v.float() @ b_dht.float()
                    b_gn = torch.zeros(bm, dtype=torch.float32, device=q.device)
                    b_gn[:len_n] = g_flat[sn, i_hv].float()
                    b_dk = torch.where(
                        m_tn[:, None], b_dk * torch.exp2(torch.where(m_tn, b_g_last - b_gn, 0.0))[:, None], 0.0
                    )
                    b_k = torch.zeros((bm, k_len), dtype=k.dtype, device=q.device)
                    b_k[:len_n] = k_flat[sn, i_h, k0:k1]
                    b_dg_last = b_dg_last + (b_dk * b_k.float()).sum()
                    for i_m in range(i_n, n_tiles):
                        o_tm = i_m * bm + torch.arange(0, bm, device=q.device)
                        len_m = int((o_tm < chunk_len).sum().item())
                        sm = slice(t_start + i_m * bm, t_start + i_m * bm + len_m)
                        b_ds = ds_buf[state_chunk, i_hv, i_m * bm : (i_m + 1) * bm, i_n * bm : (i_n + 1) * bm]
                        b_q = torch.zeros((bm, k_len), dtype=q.dtype, device=q.device)
                        if len_m > 0:
                            b_q[:len_m] = q_flat[sm, i_h, k0:k1]
                        b_dk = b_dk + b_ds.float().T @ b_q.float()
                    dk_flat[sn, i_hv, k0:k1] = b_dk[:len_n].to(k.dtype)
                    b_dg = torch.zeros(bm, dtype=torch.float32, device=q.device)
                    b_dg[:len_n] = dg_flat[i_k, sn, i_hv]
                    b_dg = b_dg - (b_dk * b_k.float()).sum(dim=1)
                    b_dg = torch.where(o_tn == last_idx, b_dg + b_dg_last, b_dg)
                    dg_flat[i_k, sn, i_hv] = b_dg[:len_n]

                # Kernel 4: optional dw.
                if use_dw:
                    for i_m in range(n_tiles):
                        o_tm = i_m * bm + torch.arange(0, bm, device=q.device)
                        len_m = int((o_tm < chunk_len).sum().item())
                        if len_m == 0:
                            continue
                        sm = slice(t_start + i_m * bm, t_start + i_m * bm + len_m)
                        b_dw = torch.zeros((bm, k_len), dtype=torch.float32, device=q.device)
                        for i_v in range(nv):
                            v0, v1 = i_v * bv, min((i_v + 1) * bv, value_dim)
                            b_dv = torch.zeros((bm, v1 - v0), dtype=v.dtype, device=q.device)
                            b_dv[:len_m] = dv_flat[sm, i_hv, v0:v1].to(v.dtype)
                            b_ht = (st[v0:v1, k0:k1] if state_v_first else st[k0:k1, v0:v1].T).to(v.dtype)
                            b_dw = b_dw - b_dv.float() @ b_ht.float()
                        dw_flat[sm, i_hv, k0:k1] = b_dw[:len_m].to(w.dtype)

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
            else (batch, chunks, value_heads, key_dim, value_dim)
        )
        bounds = None
    else:
        chunks = sum(
            (e - s + _HOPPER_BT - 1) // _HOPPER_BT for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True)
        )
        h_shape = (
            (1, chunks, value_heads, value_dim, key_dim)
            if state_v_first
            else (1, chunks, value_heads, key_dim, value_dim)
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
def test_split_tiled_reference_matches_torch_backend(
    length, cu_seqlens, key_dim, value_dim, heads, value_heads, use_dw, state_v_first, dtype
):
    """The 4-kernel split matches ``chunk_bwd_dqkwg_torch`` across dense/varlen, dw, non-multiple K/V, partial last
    chunks, state_v_first, grouped heads, and both bf16 (BM=32, BK=64) and fp32 (BM=16, BK=32) tilings."""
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
    got = _split_tiled_reference(**call)
    ref = chunk_bwd_dqkwg_torch(**call)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    for name, a, b in zip(("dq", "dk", "dw", "dg"), got, ref, strict=True):
        if b is None:
            assert a is None, f"{name} should be None when w is None"
            continue
        assert torch.isfinite(a).all(), f"{name} holds a non-finite value"
        torch.testing.assert_close(a.float(), b.float(), rtol=tol, atol=tol, msg=lambda m, n=name: f"{n}: {m}")


def test_split_tiled_reference_stays_finite_under_extreme_decay_beside_padding():
    """Padding rows beside g <= -290 must never overflow exp2(+290) -> inf * 0 = NaN."""
    call = _make_inputs(
        1, 100, 1, 2, 64, 64, cu_seqlens=None, use_dw=True, state_v_first=False, dtype=torch.float32, g_scale=40.0
    )
    assert call["g"].min().item() < -290.0, "premise: decay did not reach -290"
    got = _split_tiled_reference(**call)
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


def test_kernel_source_uses_explicit_pointers_ieee_precision_and_bk64_w4():
    """Static pin on Hopper safety invariants across all 4 split kernels: zero ``make_block_ptr``,
    ``input_precision='ieee'`` on every ``tl.dot``, zero bare runtime ``if``, ``BK=64, num_warps=4`` on bf16/fp16,
    and ``BM=16, BK=32, BV=16`` on fp32."""
    total_dots = 0
    for kernel in _SPLIT_KERNELS:
        source = inspect.getsource(kernel.fn)
        tree = ast.parse(source)
        fn_def = tree.body[0]
        assert isinstance(fn_def, ast.FunctionDef)
        constexpr_names = {
            arg.arg
            for arg in fn_def.args.args
            if isinstance(arg.annotation, ast.Attribute) and arg.annotation.attr == "constexpr"
        }
        block_ptr_refs = [
            node
            for node in ast.walk(tree)
            if (isinstance(node, ast.Attribute) and node.attr == "make_block_ptr")
            or (isinstance(node, ast.Name) and node.id == "make_block_ptr")
        ]
        assert not block_ptr_refs, f"{fn_def.name} must use explicit pointer arithmetic, never tl.make_block_ptr"
        dot_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dot"
        ]
        assert dot_calls, f"{fn_def.name} expected at least one tl.dot call"
        total_dots += len(dot_calls)
        for call in dot_calls:
            prec = next((kw.value for kw in call.keywords if kw.arg == "input_precision"), None)
            assert isinstance(prec, ast.Constant) and prec.value == "ieee", (
                f"{fn_def.name}: every tl.dot must pin input_precision='ieee'"
            )
        for node in ast.walk(fn_def):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name):
                assert node.test.id in constexpr_names, f"{fn_def.name}: bare runtime if on {node.test.id!r}"

    assert total_dots >= 8
    assert (_HOPPER_BT, _HOPPER_BM, _HOPPER_BK, _HOPPER_BV) == (64, 32, 64, 32)
    assert (_HOPPER_FP32_BM, _HOPPER_FP32_BK, _HOPPER_FP32_BV) == (16, 32, 16)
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
    assert _dispatch_gated_backward(**call) == ("e",)
    assert len(torch_calls) == 1 and not triton_calls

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
        return iter(
            [
                types.SimpleNamespace(device=self._device, dtype=torch.float32, ndim=1),
                types.SimpleNamespace(device=self._device, dtype=self._proj_dtype, ndim=2),
            ]
        )


def test_warmup_scans_model_layouts_and_warms_both_dense_and_varlen(monkeypatch):
    """Rank-local warmup compiles both IS_VARLEN=False and IS_VARLEN=True across all 4 split kernels per unique CUDA
    GDN layout, skips off-CUDA and non-Hopper runs, and registers through ``finalize_loaded_model``."""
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

    monkeypatch.undo()
    warm_modes = []
    monkeypatch.setattr(
        gated_delta_backward,
        "chunk_bwd_dqkwg_hopper_triton",
        lambda **kw: warm_modes.append((kw["cu_seqlens"] is not None, kw["w"] is not None)),
    )
    gated_delta_backward._warm_hopper_layout(128, 128, torch.bfloat16, torch.device("cpu"))
    assert warm_modes == [(False, True), (True, True)]

    called = []
    monkeypatch.setattr(gated_delta_backward, "uses_torch_gated_backward", lambda: False)
    monkeypatch.setattr(gated_delta_backward, "_warm_hopper_layout", lambda *a: called.append(a))
    warm_hopper_gated_backward(model)
    assert called == []

    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    monkeypatch.setattr(finalization, "_warn_on_torch_gated_backward", lambda m: None)
    monkeypatch.setattr(finalization, "warm_fla_l2norm", lambda m: None)
    finalize_loaded_model(nn.Linear(2, 2))
    assert warm_hopper_gated_backward in kernel_warmups._warmups


def _sm90_kernel_source(kernel_name: str, *, is_varlen: bool, dtype: str) -> ASTSource:
    ptr_ty = f"*{dtype}"
    idx_ty = "*i64" if is_varlen else ptr_ty
    bm, bk, bv = (
        (_HOPPER_FP32_BM, _HOPPER_FP32_BK, _HOPPER_FP32_BV)
        if dtype == "fp32"
        else (_HOPPER_BM, _HOPPER_BK, _HOPPER_BV)
    )
    n_tiles = _HOPPER_BT // bm
    if kernel_name == "ds":
        return ASTSource(
            fn=_hopper_safe_chunk_bwd_ds_kernel,
            signature={
                "v_ptr": ptr_ty,
                "do_ptr": ptr_ty,
                "g_ptr": "*fp32",
                "ds_ptr": ptr_ty,
                "cu_seqlens_ptr": idx_ty,
                "chunk_indices_ptr": idx_ty,
                "scale": "fp32",
                "T": "i32",
                "NT": "i32",
                "HV": "i32",
                "V": "constexpr",
                "BT": "constexpr",
                "BM": "constexpr",
                "BV": "constexpr",
                "IS_VARLEN": "constexpr",
            },
            constexprs={"V": 128, "BT": _HOPPER_BT, "BM": bm, "BV": bv, "IS_VARLEN": is_varlen},
        )
    if kernel_name == "dq":
        return ASTSource(
            fn=_hopper_safe_chunk_bwd_dq_kernel,
            signature={
                "q_ptr": ptr_ty,
                "k_ptr": ptr_ty,
                "do_ptr": ptr_ty,
                "h_ptr": ptr_ty,
                "g_ptr": "*fp32",
                "ds_ptr": ptr_ty,
                "dq_ptr": ptr_ty,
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
                "N_TILES": "constexpr",
                "STATE_V_FIRST": "constexpr",
                "IS_VARLEN": "constexpr",
            },
            constexprs={
                "K": 128,
                "V": 128,
                "BT": _HOPPER_BT,
                "BM": bm,
                "BK": bk,
                "BV": bv,
                "N_TILES": n_tiles,
                "STATE_V_FIRST": False,
                "IS_VARLEN": is_varlen,
            },
        )
    if kernel_name == "dk_dg":
        return ASTSource(
            fn=_hopper_safe_chunk_bwd_dk_dg_kernel,
            signature={
                "q_ptr": ptr_ty,
                "k_ptr": ptr_ty,
                "v_ptr": ptr_ty,
                "h_ptr": ptr_ty,
                "dh_ptr": ptr_ty,
                "g_ptr": "*fp32",
                "ds_ptr": ptr_ty,
                "dk_ptr": ptr_ty,
                "dg_ptr": "*fp32",
                "cu_seqlens_ptr": idx_ty,
                "chunk_indices_ptr": idx_ty,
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
                "N_TILES": "constexpr",
                "STATE_V_FIRST": "constexpr",
                "IS_VARLEN": "constexpr",
            },
            constexprs={
                "K": 128,
                "V": 128,
                "BT": _HOPPER_BT,
                "BM": bm,
                "BK": bk,
                "BV": bv,
                "N_TILES": n_tiles,
                "STATE_V_FIRST": False,
                "IS_VARLEN": is_varlen,
            },
        )
    return ASTSource(
        fn=_hopper_safe_chunk_bwd_dw_kernel,
        signature={
            "h_ptr": ptr_ty,
            "dv_ptr": ptr_ty,
            "dw_ptr": ptr_ty,
            "cu_seqlens_ptr": idx_ty,
            "chunk_indices_ptr": idx_ty,
            "T": "i32",
            "NT": "i32",
            "HV": "i32",
            "K": "constexpr",
            "V": "constexpr",
            "BT": "constexpr",
            "BM": "constexpr",
            "BK": "constexpr",
            "BV": "constexpr",
            "N_TILES": "constexpr",
            "STATE_V_FIRST": "constexpr",
            "IS_VARLEN": "constexpr",
        },
        constexprs={
            "K": 128,
            "V": 128,
            "BT": _HOPPER_BT,
            "BM": bm,
            "BK": bk,
            "BV": bv,
            "N_TILES": n_tiles,
            "STATE_V_FIRST": False,
            "IS_VARLEN": is_varlen,
        },
    )


@pytest.mark.parametrize("kernel_name", ["ds", "dq", "dk_dg", "dw"])
@pytest.mark.parametrize("is_varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_sm90_compiled_ptx_has_zero_wgmma_and_zero_local_spills(kernel_name, is_varlen, dtype):
    """On SM90, every split kernel (``ds``, ``dq``, ``dk_dg``, ``dw``) must emit zero ``wgmma.`` instructions and
    zero ``st.local`` / ``ld.local`` or ``ptxas -v`` register spills at ``num_warps=4, num_stages=1``."""
    source = _sm90_kernel_source(kernel_name, is_varlen=is_varlen, dtype=dtype)
    asm = triton.compile(
        source,
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": _HOPPER_NUM_WARPS, "num_stages": _HOPPER_NUM_STAGES},
    ).asm
    ptx = asm["ptx"]
    assert "wgmma." not in ptx, f"{kernel_name}: SM90 PTX emitted WGMMA, triggering Hopper FenceAsync miscompile"
    assert "st.local" not in ptx and "ld.local" not in ptx, (
        f"{kernel_name}: SM90 PTX spilled registers to local memory"
    )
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
    """fp32_non_ep_params warms both bf16 (FSDP2 compute) and fp32, and int32 cu_seqlens normalizes to int64 across
    every split kernel."""
    layouts = _gated_delta_layouts(nn.ModuleList([_FakeGDN(128, 128, "cuda", torch.float32)]))
    assert (128, 128, torch.float32, torch.device("cuda")) in layouts
    assert (128, 128, torch.bfloat16, torch.device("cuda")) in layouts

    seen_dtypes: dict[str, tuple[torch.dtype, torch.dtype]] = {}

    def _make_fake(name: str, cu_idx: int, ci_idx: int):
        class _FakeKernel:
            def __getitem__(self, _grid):
                def _launch(*args, **kwargs):
                    seen_dtypes[name] = (args[cu_idx].dtype, args[ci_idx].dtype)

                return _launch

        return _FakeKernel()

    monkeypatch.setattr(gated_delta_backward, "_hopper_safe_chunk_bwd_ds_kernel", _make_fake("ds", 4, 5))
    monkeypatch.setattr(gated_delta_backward, "_hopper_safe_chunk_bwd_dq_kernel", _make_fake("dq", 8, 9))
    monkeypatch.setattr(gated_delta_backward, "_hopper_safe_chunk_bwd_dk_dg_kernel", _make_fake("dk_dg", 9, 10))
    monkeypatch.setattr(gated_delta_backward, "_hopper_safe_chunk_bwd_dw_kernel", _make_fake("dw", 3, 4))

    q = torch.zeros((1, 64, 1, 64), dtype=torch.bfloat16)
    v = torch.zeros((1, 64, 1, 64), dtype=torch.bfloat16)
    h = torch.zeros((1, 1, 1, 64, 64), dtype=torch.bfloat16)
    g = torch.zeros((1, 64, 1), dtype=torch.float32)
    cu32 = torch.tensor([0, 64], dtype=torch.int32)
    ci32 = torch.tensor([[0, 0]], dtype=torch.int32)
    chunk_bwd_dqkwg_hopper_triton(q, q, v, v, h, h, w=q, g=g, dv=v, cu_seqlens=cu32, chunk_indices=ci32)
    assert seen_dtypes == {
        "ds": (torch.int64, torch.int64),
        "dq": (torch.int64, torch.int64),
        "dk_dg": (torch.int64, torch.int64),
        "dw": (torch.int64, torch.int64),
    }


def test_hopper_triton_kernel_matches_torch_backend_interpreted():
    assert probe_findings(_INTERPRET_PROBE, _INTERPRET_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
