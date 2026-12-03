"""Hopper-safe Triton and torch implementations of fla's gated ``chunk_bwd_dqkwg``, registered as an fla backend for
SM90 under Triton in [3.4.0, 3.7.1) where fla refuses its own kernel (fla #640). Uses block-lower-triangular 32x32
score tiles (M=32 < 64) with 4 warps so Hopper lowers to warp-level MMA with zero WGMMA and zero local register
spills; falls back to torch off CUDA or outside the 64-token chunk layout."""

import torch
import torch.nn as nn
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64
# Hopper-safe tiling: every tl.dot uses M=BM=32 (< 64), making SM90 WGMMA (m64nNkK) physically impossible.
# Splitting the 64x64 causal score matrix into three 32x32 lower-triangular sub-blocks (L00, L10, L11; skipping
# upper-right zero U01) with BK=32, BV=32, num_warps=4 cuts intra-chunk FLOPs by 25% and halves accumulator register
# pressure so both bf16 and fp32 compile with zero ptxas local-memory spills at high SM90 occupancy.
_HOPPER_BT = 64
_HOPPER_BM = 32
_HOPPER_BK = 32
_HOPPER_BV = 32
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


@triton.jit(do_not_specialize=["T", "total_tokens", "NT", "H", "HV", "scale"])
def _hopper_safe_chunk_bwd_dqkwg_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    h_ptr,
    dh_ptr,
    g_ptr,
    dv_ptr,
    dq_ptr,
    dk_ptr,
    dw_ptr,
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
    USE_DW: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Hopper-safe gated ``chunk_bwd_dqkwg`` kernel with explicit pointer loads (no ``make_block_ptr``) and
    block-lower-triangular ``[BM, BM]`` (32x32) score tiles so every ``tl.dot`` has ``M=32 < 64`` (zero WGMMA) and
    peak registers stay far below 255/thread with ``num_warps=4, num_stages=1``."""
    i_k = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)
    i_bhv = tl.program_id(2).to(tl.int64)

    if IS_VARLEN:
        i_hv = i_bhv
        i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_tc = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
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

    o_t0 = tl.arange(0, BM)
    o_t1 = BM + tl.arange(0, BM)
    o_k = i_k.to(tl.int32) * BK + tl.arange(0, BK)
    m_t0 = o_t0 < chunk_len
    m_t1 = o_t1 < chunk_len
    m_k = o_k < K

    o_t064 = o_t0.to(tl.int64)
    o_t164 = o_t1.to(tl.int64)
    o_k64 = o_k.to(tl.int64)
    qk_base = (t_start * H + i_h) * K
    v_base = (t_start * HV + i_hv) * V
    w_base = (t_start * HV + i_hv) * K
    g_base = t_start * HV + i_hv
    dg_base = (i_k * total_tokens + t_start) * HV + i_hv
    h_base = (state_chunk * HV + i_hv) * (K * V)

    b_g0 = tl.load(g_ptr + g_base + o_t064 * HV, mask=m_t0, other=0.0).to(tl.float32)
    b_g1 = tl.load(g_ptr + g_base + o_t164 * HV, mask=m_t1, other=0.0).to(tl.float32)
    b_g_last = tl.load(g_ptr + g_base + last_idx.to(tl.int64) * HV, mask=chunk_len > 0, other=0.0).to(tl.float32)

    # Pass A1 (top half 0..BM-1): L00 lower-triangular block + inter-chunk dq_0 (U01 == 0 is skipped).
    b_ds00 = tl.zeros((BM, BM), dtype=tl.float32)
    b_dq0 = tl.zeros((BM, BK), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv0 = m_t0[:, None] & m_v[None, :]
        m_vk = m_v[:, None] & m_k[None, :]
        o_v64 = o_v.to(tl.int64)
        p_do0 = do_ptr + v_base + o_t064[:, None] * (HV * V) + o_v64[None, :]
        p_v0 = v_ptr + v_base + o_t064[:, None] * (HV * V) + o_v64[None, :]
        b_do0 = tl.load(p_do0, mask=m_tv0, other=0.0)
        b_v0 = tl.load(p_v0, mask=m_tv0, other=0.0)
        if do_ptr.dtype.element_ty == v_ptr.dtype.element_ty:
            b_ds00 = tl.dot(b_do0, tl.trans(b_v0), b_ds00, input_precision="ieee")
        else:
            b_ds00 = tl.dot(b_do0.to(tl.float32), tl.trans(b_v0.to(tl.float32)), b_ds00, input_precision="ieee")
        if STATE_V_FIRST:
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        b_ht = tl.load(p_ht, mask=m_vk, other=0.0).to(do_ptr.dtype.element_ty)
        b_dq0 = tl.dot(b_do0, b_ht, b_dq0, input_precision="ieee")

    b_g0_safe = tl.where(m_t0, b_g0, 0.0)
    b_dq0 = tl.where(m_t0[:, None], b_dq0 * (tl.exp2(b_g0_safe)[:, None] * scale), 0.0)

    # Mask exponent before exp2 so padding rows beside strong decay (e.g. g=-290) never overflow to inf*0=NaN.
    m_00 = (o_t0[:, None] >= o_t0[None, :]) & m_t0[:, None] & m_t0[None, :]
    g_diff00 = tl.where(m_00, b_g0[:, None] - b_g0[None, :], 0.0)
    b_ds00 = tl.where(m_00, b_ds00 * tl.exp2(g_diff00) * scale, 0.0)
    b_ds00_k = b_ds00.to(k_ptr.dtype.element_ty)

    m_tk0 = m_t0[:, None] & m_k[None, :]
    p_k0_a = k_ptr + qk_base + o_t064[:, None] * (H * K) + o_k64[None, :]
    b_k0 = tl.load(p_k0_a, mask=m_tk0, other=0.0)
    b_dq0 = tl.dot(b_ds00_k, b_k0, b_dq0, input_precision="ieee")
    p_dq0 = dq_ptr + w_base + o_t064[:, None] * (HV * K) + o_k64[None, :]
    tl.store(p_dq0, b_dq0.to(dq_ptr.dtype.element_ty), mask=m_tk0)

    p_q0 = q_ptr + qk_base + o_t064[:, None] * (H * K) + o_k64[None, :]
    b_q0 = tl.load(p_q0, mask=m_tk0, other=0.0)
    b_dg0 = tl.sum(b_dq0 * b_q0.to(tl.float32), axis=1)
    if q_ptr.dtype.element_ty == k_ptr.dtype.element_ty:
        b_dk0 = tl.dot(tl.trans(b_ds00_k), b_q0, input_precision="ieee")
    else:
        b_dk0 = tl.dot(tl.trans(b_ds00_k.to(tl.float32)), b_q0.to(tl.float32), input_precision="ieee")

    # Pass A2 (bottom half BM..BT-1): full L10 and lower-triangular L11 score blocks + dq_1 + dk_intra_{0,1}.
    b_ds10 = tl.zeros((BM, BM), dtype=tl.float32)
    b_ds11 = tl.zeros((BM, BM), dtype=tl.float32)
    b_dq1 = tl.zeros((BM, BK), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv0 = m_t0[:, None] & m_v[None, :]
        m_tv1 = m_t1[:, None] & m_v[None, :]
        m_vk = m_v[:, None] & m_k[None, :]
        o_v64 = o_v.to(tl.int64)
        p_do1 = do_ptr + v_base + o_t164[:, None] * (HV * V) + o_v64[None, :]
        b_do1 = tl.load(p_do1, mask=m_tv1, other=0.0)
        p_v0 = v_ptr + v_base + o_t064[:, None] * (HV * V) + o_v64[None, :]
        b_v0 = tl.load(p_v0, mask=m_tv0, other=0.0)
        if do_ptr.dtype.element_ty == v_ptr.dtype.element_ty:
            b_ds10 = tl.dot(b_do1, tl.trans(b_v0), b_ds10, input_precision="ieee")
        else:
            b_ds10 = tl.dot(b_do1.to(tl.float32), tl.trans(b_v0.to(tl.float32)), b_ds10, input_precision="ieee")
        p_v1 = v_ptr + v_base + o_t164[:, None] * (HV * V) + o_v64[None, :]
        b_v1 = tl.load(p_v1, mask=m_tv1, other=0.0)
        if do_ptr.dtype.element_ty == v_ptr.dtype.element_ty:
            b_ds11 = tl.dot(b_do1, tl.trans(b_v1), b_ds11, input_precision="ieee")
        else:
            b_ds11 = tl.dot(b_do1.to(tl.float32), tl.trans(b_v1.to(tl.float32)), b_ds11, input_precision="ieee")
        if STATE_V_FIRST:
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        b_ht = tl.load(p_ht, mask=m_vk, other=0.0).to(do_ptr.dtype.element_ty)
        b_dq1 = tl.dot(b_do1, b_ht, b_dq1, input_precision="ieee")

    b_g1_safe = tl.where(m_t1, b_g1, 0.0)
    b_dq1 = tl.where(m_t1[:, None], b_dq1 * (tl.exp2(b_g1_safe)[:, None] * scale), 0.0)

    m_10 = m_t1[:, None] & m_t0[None, :]
    g_diff10 = tl.where(m_10, b_g1[:, None] - b_g0[None, :], 0.0)
    b_ds10 = tl.where(m_10, b_ds10 * tl.exp2(g_diff10) * scale, 0.0)
    b_ds10_k = b_ds10.to(k_ptr.dtype.element_ty)

    p_k0_b = k_ptr + qk_base + o_t064[:, None] * (H * K) + o_k64[None, :]
    b_k0_b = tl.load(p_k0_b, mask=m_t0[:, None] & m_k[None, :], other=0.0)
    b_dq1 = tl.dot(b_ds10_k, b_k0_b, b_dq1, input_precision="ieee")

    m_11 = (o_t1[:, None] >= o_t1[None, :]) & m_t1[:, None] & m_t1[None, :]
    g_diff11 = tl.where(m_11, b_g1[:, None] - b_g1[None, :], 0.0)
    b_ds11 = tl.where(m_11, b_ds11 * tl.exp2(g_diff11) * scale, 0.0)
    b_ds11_k = b_ds11.to(k_ptr.dtype.element_ty)

    m_tk1 = m_t1[:, None] & m_k[None, :]
    p_k1_b = k_ptr + qk_base + o_t164[:, None] * (H * K) + o_k64[None, :]
    b_k1_b = tl.load(p_k1_b, mask=m_tk1, other=0.0)
    b_dq1 = tl.dot(b_ds11_k, b_k1_b, b_dq1, input_precision="ieee")
    p_dq1 = dq_ptr + w_base + o_t164[:, None] * (HV * K) + o_k64[None, :]
    tl.store(p_dq1, b_dq1.to(dq_ptr.dtype.element_ty), mask=m_tk1)

    p_q1 = q_ptr + qk_base + o_t164[:, None] * (H * K) + o_k64[None, :]
    b_q1 = tl.load(p_q1, mask=m_tk1, other=0.0)
    b_dg1 = tl.sum(b_dq1 * b_q1.to(tl.float32), axis=1)
    if q_ptr.dtype.element_ty == k_ptr.dtype.element_ty:
        b_dk0 = tl.dot(tl.trans(b_ds10_k), b_q1, b_dk0, input_precision="ieee")
        b_dk1 = tl.dot(tl.trans(b_ds11_k), b_q1, input_precision="ieee")
    else:
        b_dk0 = tl.dot(tl.trans(b_ds10_k.to(tl.float32)), b_q1.to(tl.float32), b_dk0, input_precision="ieee")
        b_dk1 = tl.dot(tl.trans(b_ds11_k.to(tl.float32)), b_q1.to(tl.float32), input_precision="ieee")

    # Pass C: inter-chunk key gradients b_dk_inter_{0,1} (v @ dh^T) and state gate term b_dg_last; b_dq/b_ds are dead.
    b_dk_inter0 = tl.zeros((BM, BK), dtype=tl.float32)
    b_dk_inter1 = tl.zeros((BM, BK), dtype=tl.float32)
    b_dg_last_k = tl.zeros((BK,), dtype=tl.float32)
    for i_v in range(0, tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv0 = m_t0[:, None] & m_v[None, :]
        m_tv1 = m_t1[:, None] & m_v[None, :]
        m_vk = m_v[:, None] & m_k[None, :]
        o_v64 = o_v.to(tl.int64)
        if STATE_V_FIRST:
            p_dht = dh_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
            p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
        else:
            p_dht = dh_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
            p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
        # Reduce b_ht * b_dht before loading b_v so b_ht and b_v never overlap in registers.
        b_dht = tl.load(p_dht, mask=m_vk, other=0.0)
        b_ht = tl.load(p_ht, mask=m_vk, other=0.0)
        b_dg_last_k += tl.sum(b_ht.to(tl.float32) * b_dht.to(tl.float32), axis=0)
        b_dht_v = b_dht.to(v_ptr.dtype.element_ty)
        p_v0 = v_ptr + v_base + o_t064[:, None] * (HV * V) + o_v64[None, :]
        b_v0 = tl.load(p_v0, mask=m_tv0, other=0.0)
        b_dk_inter0 = tl.dot(b_v0, b_dht_v, b_dk_inter0, input_precision="ieee")
        p_v1 = v_ptr + v_base + o_t164[:, None] * (HV * V) + o_v64[None, :]
        b_v1 = tl.load(p_v1, mask=m_tv1, other=0.0)
        b_dk_inter1 = tl.dot(b_v1, b_dht_v, b_dk_inter1, input_precision="ieee")

    b_g_last_safe = tl.where(chunk_len > 0, b_g_last, 0.0)
    b_dg_last = tl.sum(b_dg_last_k, axis=0) * tl.exp2(b_g_last_safe)

    m_tk0_c = m_t0[:, None] & m_k[None, :]
    b_g_last_diff0 = tl.where(m_t0, b_g_last - b_g0, 0.0)
    b_dk_inter0 = tl.where(m_t0[:, None], b_dk_inter0 * tl.exp2(b_g_last_diff0)[:, None], 0.0)
    p_k0_c = k_ptr + qk_base + o_t064[:, None] * (H * K) + o_k64[None, :]
    b_k0_f32 = tl.load(p_k0_c, mask=m_tk0_c, other=0.0).to(tl.float32)
    b_dg_last = b_dg_last + tl.sum(tl.sum(b_dk_inter0 * b_k0_f32, axis=1), axis=0)
    b_dk0 = b_dk_inter0 + b_dk0
    p_dk0 = dk_ptr + w_base + o_t064[:, None] * (HV * K) + o_k64[None, :]
    tl.store(p_dk0, b_dk0.to(dk_ptr.dtype.element_ty), mask=m_tk0_c)
    b_dg0 = b_dg0 - tl.sum(b_dk0 * b_k0_f32, axis=1)

    m_tk1_c = m_t1[:, None] & m_k[None, :]
    b_g_last_diff1 = tl.where(m_t1, b_g_last - b_g1, 0.0)
    b_dk_inter1 = tl.where(m_t1[:, None], b_dk_inter1 * tl.exp2(b_g_last_diff1)[:, None], 0.0)
    p_k1_c = k_ptr + qk_base + o_t164[:, None] * (H * K) + o_k64[None, :]
    b_k1_f32 = tl.load(p_k1_c, mask=m_tk1_c, other=0.0).to(tl.float32)
    b_dg_last = b_dg_last + tl.sum(tl.sum(b_dk_inter1 * b_k1_f32, axis=1), axis=0)
    b_dk1 = b_dk_inter1 + b_dk1
    p_dk1 = dk_ptr + w_base + o_t164[:, None] * (HV * K) + o_k64[None, :]
    tl.store(p_dk1, b_dk1.to(dk_ptr.dtype.element_ty), mask=m_tk1_c)
    b_dg1 = b_dg1 - tl.sum(b_dk1 * b_k1_f32, axis=1)

    b_dg0 = tl.where(o_t0 == last_idx, b_dg0 + b_dg_last, b_dg0)
    b_dg1 = tl.where(o_t1 == last_idx, b_dg1 + b_dg_last, b_dg1)
    tl.store(dg_ptr + dg_base + o_t064 * HV, b_dg0.to(dg_ptr.dtype.element_ty), mask=m_t0)
    tl.store(dg_ptr + dg_base + o_t164 * HV, b_dg1.to(dg_ptr.dtype.element_ty), mask=m_t1)

    # Pass D (optional): b_dw_{0,1} (-dv @ h^T) reusing each h tile across both halves.
    if USE_DW:
        b_dw0 = tl.zeros((BM, BK), dtype=tl.float32)
        b_dw1 = tl.zeros((BM, BK), dtype=tl.float32)
        for i_v in range(0, tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv0 = m_t0[:, None] & m_v[None, :]
            m_tv1 = m_t1[:, None] & m_v[None, :]
            m_vk = m_v[:, None] & m_k[None, :]
            o_v64 = o_v.to(tl.int64)
            if STATE_V_FIRST:
                p_ht = h_ptr + h_base + o_v64[:, None] * K + o_k64[None, :]
            else:
                p_ht = h_ptr + h_base + o_k64[None, :] * V + o_v64[:, None]
            b_ht = tl.load(p_ht, mask=m_vk, other=0.0).to(v_ptr.dtype.element_ty)
            p_dv0 = dv_ptr + v_base + o_t064[:, None] * (HV * V) + o_v64[None, :]
            b_dv0 = tl.load(p_dv0, mask=m_tv0, other=0.0).to(v_ptr.dtype.element_ty)
            b_dw0 = tl.dot(b_dv0, b_ht, b_dw0, input_precision="ieee")
            p_dv1 = dv_ptr + v_base + o_t164[:, None] * (HV * V) + o_v64[None, :]
            b_dv1 = tl.load(p_dv1, mask=m_tv1, other=0.0).to(v_ptr.dtype.element_ty)
            b_dw1 = tl.dot(b_dv1, b_ht, b_dw1, input_precision="ieee")
        p_dw0 = dw_ptr + w_base + o_t064[:, None] * (HV * K) + o_k64[None, :]
        p_dw1 = dw_ptr + w_base + o_t164[:, None] * (HV * K) + o_k64[None, :]
        tl.store(p_dw0, (-b_dw0).to(dw_ptr.dtype.element_ty), mask=m_t0[:, None] & m_k[None, :])
        tl.store(p_dw1, (-b_dw1).to(dw_ptr.dtype.element_ty), mask=m_t1[:, None] & m_k[None, :])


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
    nk = triton.cdiv(key_dim, _HOPPER_BK)
    full_dense_write = not is_varlen and length > 0 and nt > 0 and key_dim > 0
    if full_dense_write:
        dq_buf = q.new_empty(batch, length, value_heads, key_dim)
        dk_buf = k.new_empty(batch, length, value_heads, key_dim)
        dw_buf = None if w is None else w.new_empty(batch, length, value_heads, key_dim)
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
            dv_c = dv.contiguous() if use_dw else q_c
            _hopper_safe_chunk_bwd_dqkwg_kernel[(nk, nt, batch * value_heads)](
                q_c,
                k_c,
                v_c,
                do_c,
                h_c,
                dh_c,
                g_c,
                dv_c,
                dq_buf,
                dk_buf,
                dw_buf if use_dw else dq_buf,
                dg_buf,
                cu_seqlens_c if is_varlen else q_c,
                chunk_indices_c if is_varlen else q_c,
                scale,
                length,
                batch * length,
                nt,
                heads,
                value_heads,
                K=key_dim,
                V=value_dim,
                BT=_HOPPER_BT,
                BM=_HOPPER_BM,
                BK=_HOPPER_BK,
                BV=_HOPPER_BV,
                USE_DW=use_dw,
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
    """Compile dense/varlen and with/without ``dw`` Hopper-safe kernels for one layout."""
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
            for w_arg, dv_arg in ((w, dv), (None, None)):
                chunk_bwd_dqkwg_hopper_triton(
                    q=q,
                    k=k,
                    v=v,
                    do=do,
                    h=h,
                    dh=dh,
                    w=w_arg,
                    g=g,
                    dv=dv_arg,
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
