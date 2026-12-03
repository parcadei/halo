"""Hopper-safe Triton and torch implementations of fla's gated ``chunk_bwd_dqkwg``, registered as an fla backend for
SM90 under Triton in [3.4.0, 3.7.1) where fla refuses its own kernel (fla #640). Splits score, query, key/gate, and
optional ``dw`` passes into single-accumulator sub-64-row Triton kernels (zero WGMMA, zero local register spills)
with ``BK=64, num_warps=4`` on bf16/fp16; falls back to torch off CUDA or outside the 64-token chunk layout."""

import torch
import torch.nn as nn
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64
# Hopper-safe tiling: every tl.dot uses M=BM <= 32 (< 64), making SM90 WGMMA (m64nNkK) physically impossible.
# Splitting into single-accumulator ds / dq / dk+dg / dw kernels keeps peak registers well under 255/thread with
# zero ptxas local-memory spills at BK=64, num_warps=4 on bf16/fp16 (and BM=16, BK=32, BV=16 for fp32 FmaDot).
_HOPPER_BT = 64
_HOPPER_BM = 32
_HOPPER_BK = 64
_HOPPER_BV = 32
_HOPPER_FP32_BM = 16
_HOPPER_FP32_BK = 32
_HOPPER_FP32_BV = 16
_HOPPER_NUM_WARPS = 4
_HOPPER_NUM_STAGES = 1
_HOPPER_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_torch_gated_backward() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


def _varlen_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int, total_chunks: int | None = None) -> torch.Tensor:
    """``[total_chunks, 2]`` ``(segment, chunk_in_segment)`` table for packed ``cu_seqlens``. Passing ``total_chunks``
    from host state metadata avoids the CUDA D2H sync inside ``torch.repeat_interleave``."""
    device = cu_seqlens.device
    if total_chunks == 0:
        return torch.empty((0, 2), dtype=torch.long, device=device)
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    counts = (lengths + chunk_size - 1) // chunk_size
    segment_ids = torch.arange(len(counts), device=device, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    segments = torch.repeat_interleave(segment_ids, counts, output_size=total_chunks)
    first = torch.repeat_interleave(starts, counts, output_size=total_chunks)
    count = len(segments) if total_chunks is None else total_chunks
    return torch.stack((segments, torch.arange(count, device=device, dtype=torch.long) - first), dim=1)


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
    total_chunks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            chunk_indices = _varlen_chunk_indices(cu_seqlens, chunk_size, total_chunks=total_chunks)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=max(batch * length - 1, 0)), valid


def _hopper_tile_config(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
) -> tuple[int, int, int]:
    """``(BM, BK, BV)`` keeping SM90 WGMMA impossible (``BM < 64``) and ``ptxas`` spills at zero for both Tensor Core
    half-precision MMA (``32, 64, 32``) and IEEE fp32 FmaDot (``16, 32, 16``)."""
    uses_fp32_dot = (
        q.dtype == torch.float32
        or k.dtype == torch.float32
        or v.dtype == torch.float32
        or do.dtype == torch.float32
        or q.dtype != k.dtype
        or do.dtype != v.dtype
    )
    if uses_fp32_dot:
        return _HOPPER_FP32_BM, _HOPPER_FP32_BK, _HOPPER_FP32_BV
    return _HOPPER_BM, _HOPPER_BK, _HOPPER_BV


@triton.jit(do_not_specialize=["T", "NT", "HV", "scale"])
def _hopper_safe_chunk_bwd_ds_kernel(
    v_ptr,
    do_ptr,
    g_ptr,
    ds_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    scale,
    T,
    NT,
    HV,
    V: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Lower-triangular ``[BM, BM]`` causal score gradient kernel computed once across all ``K`` tiles, storing
    ``ds`` rounded to ``k.dtype`` with pre-exp2 exponent masking and zero WGMMA."""
    tile_id = tl.program_id(0)
    i_t = tl.program_id(1).to(tl.int64)
    i_bhv = tl.program_id(2).to(tl.int64)

    # Lower-triangular tile index (0 <= i_n <= i_m < BT // BM <= 4): 3 tiles at BM=32, 10 tiles at BM=16.
    i_m = (tile_id >= 1).to(tl.int32) + (tile_id >= 3).to(tl.int32) + (tile_id >= 6).to(tl.int32)
    i_n = tile_id - (i_m * (i_m + 1)) // 2

    if IS_VARLEN:
        i_hv = i_bhv
        i_seg = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_tc = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_seg).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_seg + 1).to(tl.int64)
        t_start = bos + i_tc * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), eos - t_start).to(tl.int32)
        state_chunk = i_t
    else:
        i_b = i_bhv // HV
        i_hv = i_bhv % HV
        t_start = i_b * T + i_t * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), T - i_t * BT).to(tl.int32)
        state_chunk = i_b * NT + i_t

    chunk_len = tl.maximum(chunk_len, 0)
    o_tm = i_m * BM + tl.arange(0, BM)
    o_tn = i_n * BM + tl.arange(0, BM)
    m_tm = o_tm < chunk_len
    m_tn = o_tn < chunk_len
    o_tm64 = o_tm.to(tl.int64)
    o_tn64 = o_tn.to(tl.int64)

    v_base = (t_start * HV + i_hv) * V
    g_base = t_start * HV + i_hv
    ds_base = (state_chunk * HV + i_hv) * (BT * BT)

    b_ds = tl.zeros((BM, BM), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_v64 = o_v.to(tl.int64)
        b_do = tl.load(
            do_ptr + v_base + o_tm64[:, None] * (HV * V) + o_v64[None, :],
            mask=m_tm[:, None] & m_v[None, :],
            other=0.0,
        )
        b_v = tl.load(
            v_ptr + v_base + o_tn64[:, None] * (HV * V) + o_v64[None, :],
            mask=m_tn[:, None] & m_v[None, :],
            other=0.0,
        )
        if do_ptr.dtype.element_ty == v_ptr.dtype.element_ty:
            b_ds = tl.dot(b_do, tl.trans(b_v), b_ds, input_precision="ieee")
        else:
            b_ds = tl.dot(b_do.to(tl.float32), tl.trans(b_v.to(tl.float32)), b_ds, input_precision="ieee")

    b_gm = tl.load(g_ptr + g_base + o_tm64 * HV, mask=m_tm, other=0.0).to(tl.float32)
    b_gn = tl.load(g_ptr + g_base + o_tn64 * HV, mask=m_tn, other=0.0).to(tl.float32)
    # Mask exponent before exp2 so padding rows beside strong decay (e.g. g=-290) never overflow to inf*0=NaN.
    m_tril = (o_tm[:, None] >= o_tn[None, :]) & m_tm[:, None] & m_tn[None, :]
    g_diff = tl.where(m_tril, b_gm[:, None] - b_gn[None, :], 0.0)
    b_ds = tl.where(m_tril, b_ds * tl.exp2(g_diff) * scale, 0.0)
    tl.store(ds_ptr + ds_base + o_tm64[:, None] * BT + o_tn64[None, :], b_ds.to(ds_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["T", "total_tokens", "NT", "H", "HV", "scale"])
def _hopper_safe_chunk_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    do_ptr,
    h_ptr,
    g_ptr,
    ds_ptr,
    dq_ptr,
    dg_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    scale,
    T,
    total_tokens,
    NT,
    H,
    HV,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    N_TILES: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Single-accumulator query gradient and ``(dq * q).sum()`` gate-term kernel (one ``[BM, BK]`` strip per CTA)."""
    i_k = tl.program_id(0).to(tl.int64)
    pid_tm = tl.program_id(1)
    i_t = (pid_tm // N_TILES).to(tl.int64)
    i_m = pid_tm % N_TILES
    i_bhv = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_hv = i_bhv
        i_seg = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_tc = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_seg).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_seg + 1).to(tl.int64)
        t_start = bos + i_tc * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), eos - t_start).to(tl.int32)
        state_chunk = i_t
    else:
        i_b = i_bhv // HV
        i_hv = i_bhv % HV
        t_start = i_b * T + i_t * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), T - i_t * BT).to(tl.int32)
        state_chunk = i_b * NT + i_t

    chunk_len = tl.maximum(chunk_len, 0)
    i_h = i_hv // (HV // H)

    o_tm = i_m * BM + tl.arange(0, BM)
    o_k = i_k.to(tl.int32) * BK + tl.arange(0, BK)
    m_tm = o_tm < chunk_len
    m_k = o_k < K
    m_tk = m_tm[:, None] & m_k[None, :]
    o_tm64 = o_tm.to(tl.int64)
    o_k64 = o_k.to(tl.int64)

    qk_base = (t_start * H + i_h) * K
    v_base = (t_start * HV + i_hv) * V
    w_base = (t_start * HV + i_hv) * K
    g_base = t_start * HV + i_hv
    dg_base = (i_k * total_tokens + t_start) * HV + i_hv
    h_base = (state_chunk * HV + i_hv) * (K * V)
    ds_base = (state_chunk * HV + i_hv) * (BT * BT)

    b_dq = tl.zeros((BM, BK), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_v64 = o_v.to(tl.int64)
        b_do = tl.load(
            do_ptr + v_base + o_tm64[:, None] * (HV * V) + o_v64[None, :],
            mask=m_tm[:, None] & m_v[None, :],
            other=0.0,
        )
        if STATE_V_FIRST:
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        b_ht = tl.load(p_ht, mask=m_v[:, None] & m_k[None, :], other=0.0).to(do_ptr.dtype.element_ty)
        b_dq = tl.dot(b_do, b_ht, b_dq, input_precision="ieee")

    b_gm = tl.load(g_ptr + g_base + o_tm64 * HV, mask=m_tm, other=0.0).to(tl.float32)
    b_gm_safe = tl.where(m_tm, b_gm, 0.0)
    b_dq = tl.where(m_tm[:, None], b_dq * (tl.exp2(b_gm_safe)[:, None] * scale), 0.0)

    for i_n in range(0, N_TILES):
        if i_n <= i_m:
            o_tn = i_n * BM + tl.arange(0, BM)
            m_tn = o_tn < chunk_len
            o_tn64 = o_tn.to(tl.int64)
            b_ds = tl.load(ds_ptr + ds_base + o_tm64[:, None] * BT + o_tn64[None, :])
            b_k = tl.load(
                k_ptr + qk_base + o_tn64[:, None] * (H * K) + o_k64[None, :],
                mask=m_tn[:, None] & m_k[None, :],
                other=0.0,
            )
            b_dq = tl.dot(b_ds, b_k, b_dq, input_precision="ieee")

    tl.store(
        dq_ptr + w_base + o_tm64[:, None] * (HV * K) + o_k64[None, :], b_dq.to(dq_ptr.dtype.element_ty), mask=m_tk
    )
    b_q = tl.load(q_ptr + qk_base + o_tm64[:, None] * (H * K) + o_k64[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_dg = tl.sum(b_dq * b_q, axis=1)
    tl.store(dg_ptr + dg_base + o_tm64 * HV, b_dg.to(dg_ptr.dtype.element_ty), mask=m_tm)


@triton.jit(do_not_specialize=["T", "total_tokens", "NT", "H", "HV"])
def _hopper_safe_chunk_bwd_dk_dg_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    h_ptr,
    dh_ptr,
    g_ptr,
    ds_ptr,
    dk_ptr,
    dg_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    T,
    total_tokens,
    NT,
    H,
    HV,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    N_TILES: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Single-accumulator key gradient and gate completion kernel: reuses one ``[BM, BK]`` accumulator across
    sequential strips while accumulating the chunk-end scalar ``b_dg_last``."""
    i_k = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)
    i_bhv = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_hv = i_bhv
        i_seg = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_tc = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_seg).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_seg + 1).to(tl.int64)
        t_start = bos + i_tc * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), eos - t_start).to(tl.int32)
        state_chunk = i_t
    else:
        i_b = i_bhv // HV
        i_hv = i_bhv % HV
        t_start = i_b * T + i_t * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), T - i_t * BT).to(tl.int32)
        state_chunk = i_b * NT + i_t

    chunk_len = tl.maximum(chunk_len, 0)
    last_idx = tl.maximum(chunk_len - 1, 0)
    i_h = i_hv // (HV // H)

    o_k = i_k.to(tl.int32) * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_k64 = o_k.to(tl.int64)

    qk_base = (t_start * H + i_h) * K
    v_base = (t_start * HV + i_hv) * V
    w_base = (t_start * HV + i_hv) * K
    g_base = t_start * HV + i_hv
    dg_base = (i_k * total_tokens + t_start) * HV + i_hv
    h_base = (state_chunk * HV + i_hv) * (K * V)
    ds_base = (state_chunk * HV + i_hv) * (BT * BT)

    m_last = chunk_len > 0
    b_g_last = tl.load(g_ptr + g_base + last_idx.to(tl.int64) * HV, mask=m_last, other=0.0).to(tl.float32)
    b_g_last_safe = tl.where(m_last, b_g_last, 0.0)

    b_dg_last_k = tl.zeros((BK,), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_vk = m_v[:, None] & m_k[None, :]
        o_v64 = o_v.to(tl.int64)
        if STATE_V_FIRST:
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
            p_dht = dh_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
            p_dht = dh_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        b_ht = tl.load(p_ht, mask=m_vk, other=0.0).to(tl.float32)
        b_dht = tl.load(p_dht, mask=m_vk, other=0.0).to(tl.float32)
        b_dg_last_k += tl.sum(b_ht * b_dht, axis=0)
    b_dg_last = tl.sum(b_dg_last_k, axis=0) * tl.exp2(b_g_last_safe)

    for i_n in range(0, N_TILES):
        o_tn = i_n * BM + tl.arange(0, BM)
        m_tn = o_tn < chunk_len
        m_tk = m_tn[:, None] & m_k[None, :]
        o_tn64 = o_tn.to(tl.int64)

        b_dk = tl.zeros((BM, BK), dtype=tl.float32)
        for i_v in range(0, tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            o_v64 = o_v.to(tl.int64)
            if STATE_V_FIRST:
                p_dht = dh_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
            else:
                p_dht = dh_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
            b_dht_v = tl.load(p_dht, mask=m_v[:, None] & m_k[None, :], other=0.0).to(v_ptr.dtype.element_ty)
            b_v = tl.load(
                v_ptr + v_base + o_tn64[:, None] * (HV * V) + o_v64[None, :],
                mask=m_tn[:, None] & m_v[None, :],
                other=0.0,
            )
            b_dk = tl.dot(b_v, b_dht_v, b_dk, input_precision="ieee")

        b_gn = tl.load(g_ptr + g_base + o_tn64 * HV, mask=m_tn, other=0.0).to(tl.float32)
        b_g_diff = tl.where(m_tn, b_g_last - b_gn, 0.0)
        b_dk = tl.where(m_tn[:, None], b_dk * tl.exp2(b_g_diff)[:, None], 0.0)
        b_k_pre = tl.load(k_ptr + qk_base + o_tn64[:, None] * (H * K) + o_k64[None, :], mask=m_tk, other=0.0).to(
            tl.float32
        )
        b_dg_last = b_dg_last + tl.sum(tl.sum(b_dk * b_k_pre, axis=1), axis=0)

        for i_m in range(i_n, N_TILES):
            o_tm = i_m * BM + tl.arange(0, BM)
            m_tm = o_tm < chunk_len
            o_tm64 = o_tm.to(tl.int64)
            b_ds = tl.load(ds_ptr + ds_base + o_tm64[:, None] * BT + o_tn64[None, :])
            b_q = tl.load(
                q_ptr + qk_base + o_tm64[:, None] * (H * K) + o_k64[None, :],
                mask=m_tm[:, None] & m_k[None, :],
                other=0.0,
            )
            if q_ptr.dtype.element_ty == ds_ptr.dtype.element_ty:
                b_dk = tl.dot(tl.trans(b_ds), b_q, b_dk, input_precision="ieee")
            else:
                b_dk = tl.dot(tl.trans(b_ds.to(tl.float32)), b_q.to(tl.float32), b_dk, input_precision="ieee")

        tl.store(
            dk_ptr + w_base + o_tn64[:, None] * (HV * K) + o_k64[None, :], b_dk.to(dk_ptr.dtype.element_ty), mask=m_tk
        )
        b_dg = tl.load(dg_ptr + dg_base + o_tn64 * HV, mask=m_tn, other=0.0).to(tl.float32)
        b_k_post = tl.load(k_ptr + qk_base + o_tn64[:, None] * (H * K) + o_k64[None, :], mask=m_tk, other=0.0).to(
            tl.float32
        )
        b_dg = b_dg - tl.sum(b_dk * b_k_post, axis=1)
        # By the tile containing last_idx = chunk_len - 1, all valid tokens have contributed to b_dg_last.
        b_dg = tl.where(o_tn == last_idx, b_dg + b_dg_last, b_dg)
        tl.store(dg_ptr + dg_base + o_tn64 * HV, b_dg.to(dg_ptr.dtype.element_ty), mask=m_tn)


@triton.jit(do_not_specialize=["T", "NT", "HV"])
def _hopper_safe_chunk_bwd_dw_kernel(
    h_ptr,
    dv_ptr,
    dw_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    T,
    NT,
    HV,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    N_TILES: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Single-accumulator ``dw = -(dv @ h^T)`` kernel (one ``[BM, BK]`` strip per CTA, zero WGMMA, zero spills)."""
    i_k = tl.program_id(0).to(tl.int64)
    pid_tm = tl.program_id(1)
    i_t = (pid_tm // N_TILES).to(tl.int64)
    i_m = pid_tm % N_TILES
    i_bhv = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_hv = i_bhv
        i_seg = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_tc = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_seg).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_seg + 1).to(tl.int64)
        t_start = bos + i_tc * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), eos - t_start).to(tl.int32)
        state_chunk = i_t
    else:
        i_b = i_bhv // HV
        i_hv = i_bhv % HV
        t_start = i_b * T + i_t * BT
        chunk_len = tl.minimum(tl.full([], BT, tl.int64), T - i_t * BT).to(tl.int32)
        state_chunk = i_b * NT + i_t

    chunk_len = tl.maximum(chunk_len, 0)
    o_tm = i_m * BM + tl.arange(0, BM)
    o_k = i_k.to(tl.int32) * BK + tl.arange(0, BK)
    m_tm = o_tm < chunk_len
    m_k = o_k < K
    m_tk = m_tm[:, None] & m_k[None, :]
    o_tm64 = o_tm.to(tl.int64)
    o_k64 = o_k.to(tl.int64)

    v_base = (t_start * HV + i_hv) * V
    w_base = (t_start * HV + i_hv) * K
    h_base = (state_chunk * HV + i_hv) * (K * V)

    b_dw = tl.zeros((BM, BK), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_v64 = o_v.to(tl.int64)
        if STATE_V_FIRST:
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        b_ht = tl.load(p_ht, mask=m_v[:, None] & m_k[None, :], other=0.0).to(dv_ptr.dtype.element_ty)
        b_dv = tl.load(
            dv_ptr + v_base + o_tm64[:, None] * (HV * V) + o_v64[None, :],
            mask=m_tm[:, None] & m_v[None, :],
            other=0.0,
        )
        b_dw = tl.dot(b_dv, b_ht, b_dw, input_precision="ieee")

    tl.store(
        dw_ptr + w_base + o_tm64[:, None] * (HV * K) + o_k64[None, :], (-b_dw).to(dw_ptr.dtype.element_ty), mask=m_tk
    )


def _supports_hopper_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None,
    g: torch.Tensor | None,
    g_gamma: torch.Tensor | None,
    dv: torch.Tensor | None,
    chunk_size: int,
) -> bool:
    """Whether ``chunk_bwd_dqkwg_hopper_triton`` handles this call on CUDA."""
    if not q.is_cuda or g is None or g_gamma is not None or chunk_size != _HOPPER_BT:
        return False
    if v.shape[2] % k.shape[2] != 0:
        return False
    tensors = (q, k, v, do, h, dh, g, *(t for t in (w, dv) if t is not None))
    return all(t.dtype in _HOPPER_TRITON_DTYPES for t in tensors)


def chunk_bwd_dqkwg_hopper_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = _HOPPER_BT,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Hopper-safe Triton ``chunk_bwd_dqkwg`` matching fla's semantics and casts with zero WGMMA and zero D2H syncs."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_hopper_triton implements the per-token gate only: g set, g_gamma None")
    if chunk_size != _HOPPER_BT:
        raise ValueError(f"chunk_bwd_dqkwg_hopper_triton requires chunk_size={_HOPPER_BT}, got {chunk_size}")
    batch, length, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    if cu_seqlens is not None and batch != 1:
        raise ValueError(f"varlen chunk_bwd_dqkwg expects batch=1, got {batch}")
    group = value_heads // heads
    scale = float(key_dim**-0.5 if scale is None else scale)
    dg_dtype = torch.promote_types(g.dtype, torch.float32)

    states = h.reshape(-1, value_heads, *h.shape[-2:])
    total_chunks = states.shape[0]
    is_varlen = cu_seqlens is not None
    if is_varlen:
        # Normalize int32 packing collator / fla metadata to int64 so runtime hits the warmed *i64 specialization.
        cu_seqlens_c = cu_seqlens.to(torch.int64).contiguous()
        chunk_indices_c = (
            _varlen_chunk_indices(cu_seqlens_c, chunk_size, total_chunks=total_chunks)
            if chunk_indices is None
            else chunk_indices.to(torch.int64).contiguous()
        )
        nt = chunk_indices_c.shape[0]
    else:
        cu_seqlens_c = None
        chunk_indices_c = None
        nt = triton.cdiv(length, chunk_size)

    use_dw = w is not None and dv is not None
    bm, bk, bv = _hopper_tile_config(q, k, v, do)
    n_tiles = _HOPPER_BT // bm
    num_tril_tiles = (n_tiles * (n_tiles + 1)) // 2
    nk = triton.cdiv(key_dim, bk)
    full_dense_write = not is_varlen and length > 0 and nt > 0 and key_dim > 0
    if full_dense_write:
        dq_buf = q.new_empty(batch, length, value_heads, key_dim)
        dk_buf = k.new_empty(batch, length, value_heads, key_dim)
        dw_buf = (
            None
            if w is None
            else (
                w.new_empty(batch, length, value_heads, key_dim)
                if use_dw
                else w.new_zeros(batch, length, value_heads, key_dim)
            )
        )
        dg_buf = torch.empty((nk, batch, length, value_heads), dtype=dg_dtype, device=g.device)
    else:
        dq_buf = q.new_zeros(batch, length, value_heads, key_dim)
        dk_buf = k.new_zeros(batch, length, value_heads, key_dim)
        dw_buf = None if w is None else w.new_zeros(batch, length, value_heads, key_dim)
        dg_buf = torch.zeros((nk, batch, length, value_heads), dtype=dg_dtype, device=g.device)

    with torch.autocast(q.device.type, enabled=False):
        if length > 0 and nt > 0 and key_dim > 0:
            q_c, k_c = q.contiguous(), k.contiguous()
            v_c, do_c = v.contiguous(), do.contiguous()
            h_c, dh_c = states.contiguous(), dh.reshape(-1, value_heads, *dh.shape[-2:]).contiguous()
            g_c = g.contiguous()
            cu_arg = cu_seqlens_c if is_varlen else q_c
            ci_arg = chunk_indices_c if is_varlen else q_c
            ds_chunks = max(total_chunks, nt if is_varlen else batch * nt)
            ds_buf = torch.empty((ds_chunks, value_heads, _HOPPER_BT, _HOPPER_BT), dtype=k.dtype, device=k.device)

            _hopper_safe_chunk_bwd_ds_kernel[(num_tril_tiles, nt, batch * value_heads)](
                v_c,
                do_c,
                g_c,
                ds_buf,
                cu_arg,
                ci_arg,
                scale,
                length,
                nt,
                value_heads,
                V=value_dim,
                BT=_HOPPER_BT,
                BM=bm,
                BV=bv,
                IS_VARLEN=is_varlen,
                num_warps=_HOPPER_NUM_WARPS,
                num_stages=_HOPPER_NUM_STAGES,
            )
            _hopper_safe_chunk_bwd_dq_kernel[(nk, nt * n_tiles, batch * value_heads)](
                q_c,
                k_c,
                do_c,
                h_c,
                g_c,
                ds_buf,
                dq_buf,
                dg_buf,
                cu_arg,
                ci_arg,
                scale,
                length,
                batch * length,
                nt,
                heads,
                value_heads,
                K=key_dim,
                V=value_dim,
                BT=_HOPPER_BT,
                BM=bm,
                BK=bk,
                BV=bv,
                N_TILES=n_tiles,
                STATE_V_FIRST=state_v_first,
                IS_VARLEN=is_varlen,
                num_warps=_HOPPER_NUM_WARPS,
                num_stages=_HOPPER_NUM_STAGES,
            )
            _hopper_safe_chunk_bwd_dk_dg_kernel[(nk, nt, batch * value_heads)](
                q_c,
                k_c,
                v_c,
                h_c,
                dh_c,
                g_c,
                ds_buf,
                dk_buf,
                dg_buf,
                cu_arg,
                ci_arg,
                length,
                batch * length,
                nt,
                heads,
                value_heads,
                K=key_dim,
                V=value_dim,
                BT=_HOPPER_BT,
                BM=bm,
                BK=bk,
                BV=bv,
                N_TILES=n_tiles,
                STATE_V_FIRST=state_v_first,
                IS_VARLEN=is_varlen,
                num_warps=_HOPPER_NUM_WARPS,
                num_stages=_HOPPER_NUM_STAGES,
            )
            del ds_buf
            if use_dw:
                dv_c = (dv if dv.dtype == v.dtype else dv.to(v.dtype)).contiguous()
                _hopper_safe_chunk_bwd_dw_kernel[(nk, nt * n_tiles, batch * value_heads)](
                    h_c,
                    dv_c,
                    dw_buf,
                    cu_arg,
                    ci_arg,
                    length,
                    nt,
                    value_heads,
                    K=key_dim,
                    V=value_dim,
                    BT=_HOPPER_BT,
                    BM=bm,
                    BK=bk,
                    BV=bv,
                    N_TILES=n_tiles,
                    STATE_V_FIRST=state_v_first,
                    IS_VARLEN=is_varlen,
                    num_warps=_HOPPER_NUM_WARPS,
                    num_stages=_HOPPER_NUM_STAGES,
                )

        if group == 1:
            dq, dk = dq_buf, dk_buf
        else:
            dq = dq_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(q.dtype)
            dk = dk_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(k.dtype)
        dg = dg_buf[0] if nk == 1 else dg_buf.sum(dim=0)
    return dq, dk, None if dw_buf is None else dw_buf.view_as(w), dg.view_as(g)


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])
    index, valid = _chunk_layout(
        batch, length, chunk_size, cu_seqlens, chunk_indices, q.device, total_chunks=states.shape[0]
    )

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
            )
            targets = rows[mask]
            dq[targets] = result["dq"][mask].to(dq.dtype)
            dk[targets] = result["dk"][mask].to(dk.dtype)
            dg[targets] = result["dg"][mask]
            if dw is not None:
                dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


def _dispatch_gated_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Routes CUDA 64-token gated calls to the Hopper-safe Triton kernel, falling back to torch otherwise."""
    if _supports_hopper_triton(q, k, v, do, h, dh, w, g, g_gamma, dv, chunk_size):
        return chunk_bwd_dqkwg_hopper_triton(
            q=q,
            k=k,
            v=v,
            do=do,
            h=h,
            dh=dh,
            w=w,
            g=g,
            g_gamma=g_gamma,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
    return chunk_bwd_dqkwg_torch(
        q=q,
        k=k,
        v=v,
        do=do,
        h=h,
        dh=dh,
        w=w,
        g=g,
        g_gamma=g_gamma,
        dv=dv,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )


def _gated_delta_layouts(model: nn.Module) -> set[tuple[int, int, torch.dtype, torch.device]]:
    """Unique ``(head_k_dim, head_v_dim, dtype, device)`` of CUDA gated-delta-rule modules on this rank. When weights
    sit in fp32 (e.g. ``fp32_non_ep_params=True``), also includes ``bfloat16`` for FSDP2 mixed-precision compute."""
    layouts: set[tuple[int, int, torch.dtype, torch.device]] = set()
    for module in model.modules():
        head_k_dim = getattr(module, "head_k_dim", None)
        head_v_dim = getattr(module, "head_v_dim", None)
        if head_k_dim is None or head_v_dim is None:
            continue
        params = list(module.parameters())
        if not params or params[0].device.type != "cuda":
            continue
        device = params[0].device
        # Prefer a 2D+ projection weight's dtype over fp32 scalar gate parameters (A_log / dt_bias).
        dtype = next(
            (p.dtype for p in params if p.ndim >= 2 and p.dtype in _HOPPER_TRITON_DTYPES),
            torch.bfloat16,
        )
        layouts.add((int(head_k_dim), int(head_v_dim), dtype, device))
        if dtype == torch.float32:
            layouts.add((int(head_k_dim), int(head_v_dim), torch.bfloat16, device))
    return layouts


def _warm_hopper_layout(head_k_dim: int, head_v_dim: int, dtype: torch.dtype, device: torch.device) -> None:
    """Compile dense and varlen split Hopper-safe kernels (ds, dq, dk_dg, dw) for one layout."""
    with torch.no_grad():
        q = torch.zeros((1, _HOPPER_BT, 1, head_k_dim), device=device, dtype=dtype)
        k = torch.zeros_like(q)
        v = torch.zeros((1, _HOPPER_BT, 1, head_v_dim), device=device, dtype=dtype)
        do = torch.zeros_like(v)
        dv = torch.zeros_like(v)
        w = torch.zeros_like(q)
        h = torch.zeros((1, 1, 1, head_k_dim, head_v_dim), device=device, dtype=dtype)
        dh = torch.zeros_like(h)
        g = torch.zeros((1, _HOPPER_BT, 1), device=device, dtype=torch.float32)
        cu_seqlens = torch.tensor([0, _HOPPER_BT], device=device, dtype=torch.int64)
        for bounds in (None, cu_seqlens):
            chunk_bwd_dqkwg_hopper_triton(
                q=q,
                k=k,
                v=v,
                do=do,
                h=h,
                dh=dh,
                w=w,
                g=g,
                dv=dv,
                scale=head_k_dim**-0.5,
                cu_seqlens=bounds,
                chunk_size=_HOPPER_BT,
            )


def warm_hopper_gated_backward(model: nn.Module) -> None:
    """Compile both dense and varlen Hopper-safe gated chunk backward kernels for every gated-delta-rule layout of
    ``model`` on CUDA. Rank-local with zero collectives; a no-op where fla runs its own Triton kernel."""
    if not uses_torch_gated_backward():
        return
    for head_k_dim, head_v_dim, dtype, device in sorted(_gated_delta_layouts(model), key=str):
        _warm_hopper_layout(head_k_dim, head_v_dim, dtype, device)


class TorchGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: Hopper-safe Triton on CUDA and torch fallback, after TileLang in
    priority."""

    backend_type = "halo_torch"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's."""
        if g is None or g_gamma is not None:
            return False, "the torch backward covers the per-token gate only"
        if not uses_torch_gated_backward():
            return False, "fla runs its Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(_dispatch_gated_backward)


def register_torch_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TorchGatedBackwardBackend)
