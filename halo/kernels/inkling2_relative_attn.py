"""Fused batched Triton FlashAttention-2 with coalesced reversed-distance relative position bias and online attention
sinks for Inkling 2: uses Tensor-Core cuBLAS for ``R @ P_rev`` (chunked along ``Q`` when above 1 GiB so long contexts
never OOM), reads ``bias_rev`` with unit stride along keys, takes strided ``[B, H, Q, D]`` views with zero copies, and
runs atomic-free bitwise-deterministic ``dQ``/``dR``/``dP``/``dK``/``dV`` backward passes."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

FUSED_REL_ATTN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
REL_BIAS_DIM = 16
MAX_REL_EXTENT = 1024
SUPPORTED_REL_ATTN_HEAD_DIMS = (64, 128)
# Above 1 GiB of materialized [B, S, H, E] bias, chunk along Q into <= 512 MiB slices so long contexts never OOM.
_MAX_SINGLE_CHUNK_BIAS_BYTES = 1024 * 1024 * 1024
_TARGET_CHUNK_BIAS_BYTES = 512 * 1024 * 1024
# Minimum free VRAM headroom before caching recompute bias_rev for its immediate backward.
_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES = 8 << 30
_RECOMPUTE_BIAS_HEADROOM_FRACTION = 0.12
_BOUNDS_CACHE_ATTR = "_inkling2_relative_attn_bounds"
_VALID_K_CACHE_ATTR = "_inkling2_relative_attn_valid_k"
_SM_CAP_BY_DEVICE: dict[int, tuple[int, int]] = {}
_TOTAL_MEM_BY_DEVICE: dict[int, int] = {}

_LOG2E = tl.constexpr(1.4426950408889634) if triton is not None else 1.4426950408889634
_LN2 = tl.constexpr(0.6931471805599453) if triton is not None else 0.6931471805599453


@dataclass(frozen=True)
class RelativePositionBiasFactors:
    """Lightweight carrier for ``relative_states @ proj`` passed from ``RelativePositionBias`` into
    ``inkling2_relative_flex_attention`` so the fused Triton kernel materializes reversed-distance bias in unit-stride
    layout (and chunks along ``Q`` on long contexts to stay OOM-free)."""

    relative_states: torch.Tensor
    proj: torch.Tensor


def supports_inkling2_relative_attn() -> bool:
    """Whether the Triton backend for fused relative-bias attention is importable."""
    return triton is not None


def is_supported_relative_attn_call(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    """Whether ``(query, key, value, relative_states, proj, sinks)`` qualify for the fused CUDA Triton kernel."""
    if triton is None or not query.is_cuda:
        return False
    if not (key.is_cuda and value.is_cuda and relative_states.is_cuda and proj.is_cuda and sinks.is_cuda):
        return False
    device = query.device
    if not (
        key.device == device
        and value.device == device
        and relative_states.device == device
        and proj.device == device
        and sinks.device == device
    ):
        return False
    if query.dtype not in FUSED_REL_ATTN_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if (
        relative_states.dtype not in FUSED_REL_ATTN_DTYPES
        or proj.dtype not in FUSED_REL_ATTN_DTYPES
        or sinks.dtype not in FUSED_REL_ATTN_DTYPES
    ):
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or relative_states.ndim != 4 or proj.ndim != 2:
        return False
    b_size, h_q, q_len, head_dim = query.shape
    if key.shape[0] != b_size or value.shape[0] != b_size or key.shape[2] != q_len or value.shape[2] != q_len:
        return False
    if key.shape[3] != head_dim or value.shape[3] != head_dim or key.shape[1] != value.shape[1]:
        return False
    if head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS:
        return False
    if key.shape[1] <= 0 or h_q % key.shape[1] != 0:
        return False
    if relative_states.shape != (b_size, q_len, h_q, REL_BIAS_DIM):
        return False
    if proj.shape[0] != REL_BIAS_DIM or not (1 <= proj.shape[1] <= MAX_REL_EXTENT):
        return False
    return sinks.shape == (b_size, h_q, q_len, 1)


def _device_capability(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _SM_CAP_BY_DEVICE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _SM_CAP_BY_DEVICE[idx] = cap
    return cap


def _device_total_memory(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _TOTAL_MEM_BY_DEVICE.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _TOTAL_MEM_BY_DEVICE[idx] = total
    return total


def _has_recompute_bias_headroom(device: torch.device, bias_nbytes: int) -> bool:
    """Host-only allocator check (no CUDA sync) guarding the single-layer recompute-to-backward ``bias_rev`` cache."""
    total_mem = _device_total_memory(device)
    headroom = max(_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES, int(total_mem * _RECOMPUTE_BIAS_HEADROOM_FRACTION))
    return torch.cuda.memory_allocated(device) + bias_nbytes + headroom < total_mem


def _q_chunk_size(b_size: int, seq_len: int, h_q: int, extent: int, elem_size: int, align: int) -> int:
    """Return ``seq_len`` when ``bias_rev`` fits in ``_MAX_SINGLE_CHUNK_BIAS_BYTES``, else a tile-aligned chunk size
    keeping each ``bias_rev`` slice under ``_TARGET_CHUNK_BIAS_BYTES``."""
    row_bytes = b_size * h_q * extent * elem_size
    if row_bytes <= 0 or row_bytes * seq_len <= _MAX_SINGLE_CHUNK_BIAS_BYTES:
        return seq_len
    raw = max(align, _TARGET_CHUNK_BIAS_BYTES // row_bytes)
    aligned = max(align, (raw // align) * align)
    return min(seq_len, aligned)


def _document_bounds(
    position_ids: torch.Tensor,
    window: int | None,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached ``(first_key, last_query)`` int32 ``[B, S]`` document/window bounds keyed on ``position_ids``."""
    cache = getattr(position_ids, _BOUNDS_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BOUNDS_CACHE_ATTR, cache)
    key = (window, batch, length)
    cached = cache.get(key)
    if cached is not None:
        return cached

    device = position_ids.device
    pos = position_ids.expand(batch, -1)
    index = torch.arange(length, device=device, dtype=torch.int32)
    first_key = torch.where(pos == 0, index, 0).cummax(dim=-1).values

    # A token ends its document at the end of the row or immediately before a position-0 restart.
    is_end = torch.ones((batch, length), device=device, dtype=torch.bool)
    if length > 1:
        is_end[:, :-1] = pos[:, 1:] == 0
    end_marker = torch.where(is_end, index.unsqueeze(0), length)
    last_query = end_marker.flip(-1).cummin(dim=-1).values.flip(-1)

    if window is not None:
        first_key = torch.maximum(first_key, index - (window - 1))
        last_query = torch.minimum(last_query, (index + (window - 1)).clamp(max=max(length - 1, 0)))

    result = (first_key.contiguous(), last_query.contiguous())
    cache[key] = result
    return result


def _cached_valid_k(attention_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """Cache contiguous int8 padding mask on ``attention_mask`` so every layer shares one conversion."""
    if attention_mask is None:
        return None
    cached = getattr(attention_mask, _VALID_K_CACHE_ATTR, None)
    if cached is not None and cached.device == device:
        return cached
    valid_k = attention_mask.bool().to(device=device, dtype=torch.int8).contiguous()
    with contextlib.suppress(AttributeError, RuntimeError):
        setattr(attention_mask, _VALID_K_CACHE_ATTR, valid_k)
    return valid_k


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _materialize_bias_rev_chunk(
    relative_states: torch.Tensor,
    p_rev: torch.Tensor,
    q_lo: int,
    q_hi: int,
) -> torch.Tensor:
    """Compute contiguous ``[B, q_hi - q_lo, H_q, E]`` reversed-distance relative bias for ``Q`` slice ``[q_lo, q_hi)``."""
    b_size, _, h_q, d_rel = relative_states.shape
    extent = p_rev.shape[1]
    r_slice = relative_states[:, q_lo:q_hi, :, :]
    if not r_slice.is_contiguous():
        r_slice = r_slice.contiguous()
    if r_slice.dtype != p_rev.dtype:
        r_slice = r_slice.to(p_rev.dtype)
    return torch.mm(r_slice.reshape(-1, d_rel), p_rev).view(b_size, q_hi - q_lo, h_q, extent)


def eager_inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Exact fp32/fp64 reference matching Inkling 2's relative bias, causal/window/document/padding masks, and sinks.
    Returns ``[B, Q, H_q, D]`` in ``query.dtype``."""
    b_size, h_q, q_len, _head_dim = query.shape
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = proj.shape[1]
    device = query.device
    compute_dtype = torch.promote_types(query.dtype, torch.float32)

    if q_len == 0 or b_size == 0:
        return torch.empty((b_size, q_len, h_q, query.shape[-1]), device=device, dtype=query.dtype)

    if position_ids is None:
        position_ids = torch.arange(q_len, device=device).unsqueeze(0)
    first_key, _ = _document_bounds(position_ids, sliding_window, b_size, q_len)

    if groups > 1:
        k_exp = key[:, :, None, :, :].expand(b_size, h_kv, groups, q_len, -1).reshape(b_size, h_q, q_len, -1)
        v_exp = value[:, :, None, :, :].expand(b_size, h_kv, groups, q_len, -1).reshape(b_size, h_q, q_len, -1)
    else:
        k_exp, v_exp = key, value

    scores = torch.matmul(query.to(compute_dtype), k_exp.to(compute_dtype).transpose(-1, -2)) * scaling

    rel_logits = torch.matmul(relative_states.to(compute_dtype), proj.to(compute_dtype)).transpose(1, 2)
    idx = torch.arange(q_len, device=device)
    dist = idx[:, None] - idx[None, :]
    gather_idx = dist.clamp(0, extent - 1)[None, None].expand(b_size, h_q, -1, -1)
    bias = rel_logits.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    scores = scores + bias

    valid = (idx[None, None, :] <= idx[None, :, None]) & (idx[None, None, :] >= first_key[:, :, None])
    if attention_mask is not None:
        valid = valid & attention_mask.bool()[:, None, :]
    scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))

    combined = torch.cat([scores, sinks.to(compute_dtype)], dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :-1]
    out = torch.matmul(probs, v_exp.to(compute_dtype))
    return out.transpose(1, 2).contiguous().to(query.dtype)


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "E",
            "sb_b",
            "sb_s",
            "sb_h",
            "ss_b",
            "ss_h",
            "ss_s",
        ],
    )
    def _rel_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Bias_rev_ptr,
        sinks_ptr,
        first_key_ptr,
        valid_k_ptr,
        O_ptr,
        L_ptr,
        S,
        S_chunk,
        q_offset,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sb_b,
        sb_s,
        sb_h,
        ss_b,
        ss_h,
        ss_s,
        so_b,
        so_s,
        so_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Batched FlashAttention-2 forward with online sinks, coalesced unit-stride ``bias_rev`` reads, and an
        unmasked interior loop over full-valid near tiles."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        q_local_offs = q_local0 + tl.arange(0, BM)
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        bias_base = b * sb_b + h * sb_h
        s_base = b * ss_b + h * ss_h
        o_base = b * so_b + h * so_h
        row_seq_base = b * S

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)
        sink_i = tl.load(sinks_ptr + s_base + q_offs.to(tl.int64) * ss_s, mask=q_mask, other=0.0).to(tl.float32)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, q_offset + S_chunk)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        # Unmasked interior range [full_start, full_end): strictly causal, in-window, in-document, 0 <= rev_d < E.
        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q_local0 + BM <= S_chunk) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        bias_row_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
        rev_base = E - 1 - q_offs[:, None]

        # Online sink initialization in log2 space: exact identity to appending one logit `sink_i` with value zero.
        m_i = sink_i * _LOG2E
        l_i = tl.full((BM,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        scale_log2 = scale * _LOG2E

        # 1. Distant KV tiles: every pair has distance >= E, so relative bias is identically zero.
        for k0 in range(k_start, near_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
            m_i = m_new

        # 2a. Near-left boundary tiles (may cross first_k or distance == E).
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            bias = tl.load(bias_row_ptrs + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
            qk_log2 = (qk + bias) * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
            m_i = m_new

        # 2b. Near interior unmasked tiles: all pairs valid and 0 <= rev_d < E (dominant loop on sliding layers).
        if not HAS_PAD_MASK:
            for k0 in range(full_start, full_end, BN):
                k_offs = k0 + n_offs
                k = tl.load(K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :])
                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                rev_d = rev_base + k_offs[None, :]
                bias = tl.load(bias_row_ptrs + rev_d).to(tl.float32)
                qk_log2 = (qk + bias) * _LOG2E
                m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(qk_log2 - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v = tl.load(V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :])
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
                m_i = m_new

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            bias = tl.load(bias_row_ptrs + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
            qk_log2 = (qk + bias) * _LOG2E
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk_log2 = tl.where(valid, qk_log2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
            m_i = m_new

        lse = (m_i + tl.log2(l_i)) * _LN2
        out = acc / l_i[:, None]
        tl.store(L_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), lse, mask=q_mask)
        tl.store(
            O_ptr + o_base + q_offs[:, None].to(tl.int64) * so_s + d_offs[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=q_mask[:, None],
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "ss_b",
            "ss_h",
            "ss_s",
            "sds_b",
            "sds_s",
            "sds_h",
        ],
    )
    def _rel_attn_bwd_preprocess_kernel(
        O_ptr,
        dO_ptr,
        L_ptr,
        sinks_ptr,
        delta_ptr,
        d_sink_ptr,
        S,
        so_b,
        so_s,
        so_h,
        sdo_b,
        sdo_s,
        sdo_h,
        ss_b,
        ss_h,
        ss_s,
        sds_b,
        sds_s,
        sds_h,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        WRITE_DSINK: tl.constexpr,
    ):
        """Compute ``delta = sum_d(dO * O)`` and exact closed-form sink gradient ``-exp(sink - lse) * delta``."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)

        q_offs = q_blk * BM + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)

        o = tl.load(
            O_ptr + b * so_b + h * so_h + q_offs[:, None].to(tl.int64) * so_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO_ptr + b * sdo_b + h * sdo_h + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), delta, mask=q_mask)

        if WRITE_DSINK:
            lse = tl.load(L_ptr + bh.to(tl.int64) * S + q_offs.to(tl.int64), mask=q_mask, other=0.0)
            sink_i = tl.load(
                sinks_ptr + b * ss_b + h * ss_h + q_offs.to(tl.int64) * ss_s,
                mask=q_mask,
                other=0.0,
            ).to(tl.float32)
            d_sink = -tl.exp(sink_i - lse) * delta
            tl.store(
                d_sink_ptr + b * sds_b + h * sds_h + q_offs.to(tl.int64) * sds_s,
                d_sink.to(d_sink_ptr.dtype.element_ty),
                mask=q_mask,
            )

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "E",
            "sb_b",
            "sb_s",
            "sb_h",
            "write_dq",
            "write_dbias",
        ],
    )
    def _rel_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_rev_ptr,
        first_key_ptr,
        valid_k_ptr,
        dQ_ptr,
        dBias_rev_ptr,
        S,
        S_chunk,
        q_offset,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sdo_b,
        sdo_s,
        sdo_h,
        sb_b,
        sb_s,
        sb_h,
        sdq_b,
        sdq_s,
        sdq_h,
        write_dq,
        write_dbias,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free ``dQ`` and coalesced unit-stride ``dBias_rev`` backward with unmasked interior near loop."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        q_local_offs = q_local0 + tl.arange(0, BM)
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        do_base = b * sdo_b + h * sdo_h
        bias_base = b * sb_b + h * sb_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
        delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, q_offset + S_chunk)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        if HAS_PAD_MASK:
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            full_lo_raw = tl.maximum(k_max_first, q0 + BM - E)
            full_start = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(full_lo_raw, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = (q_local0 + BM <= S_chunk) & (full_end_cand > full_start)
            full_end = tl.where(can_unmask, tl.minimum(full_end_cand, k_end), full_start)

        bias_row_ptrs = Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
        dbias_row_ptrs = dBias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s
        rev_base = E - 1 - q_offs[:, None]
        scale_log2 = scale * _LOG2E

        dq = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

        # 1. Distant KV tiles: zero relative bias and zero contribution to dBias_rev.
        if write_dq != 0:
            for k0 in range(k_start, near_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                k = tl.load(
                    K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)

        # 2a. Near-left boundary tiles.
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            bias = tl.load(bias_row_ptrs + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if write_dq != 0:
                dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
            if write_dbias != 0:
                tl.store(dbias_row_ptrs + rev_d, ds.to(dBias_rev_ptr.dtype.element_ty), mask=bias_mask)

        # 2b. Near interior unmasked tiles.
        if not HAS_PAD_MASK:
            for k0 in range(full_start, full_end, BN):
                k_offs = k0 + n_offs
                k = tl.load(K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :])
                v = tl.load(V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :])
                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                rev_d = rev_base + k_offs[None, :]
                bias = tl.load(bias_row_ptrs + rev_d).to(tl.float32)
                p = tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None])
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta[:, None])
                if write_dq != 0:
                    dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
                if write_dbias != 0:
                    tl.store(dbias_row_ptrs + rev_d, ds.to(dBias_rev_ptr.dtype.element_ty))

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            rev_d = rev_base + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            bias = tl.load(bias_row_ptrs + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if write_dq != 0:
                dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
            if write_dbias != 0:
                tl.store(dbias_row_ptrs + rev_d, ds.to(dBias_rev_ptr.dtype.element_ty), mask=bias_mask)

        if write_dq != 0:
            dq = dq * scale
            tl.store(
                dQ_ptr + b * sdq_b + h * sdq_h + q_offs[:, None].to(tl.int64) * sdq_s + d_offs[None, :],
                dq.to(dQ_ptr.dtype.element_ty),
                mask=q_mask[:, None],
            )

    @triton.jit(
        do_not_specialize=[
            "S",
            "q_chunk_start",
            "q_chunk_end",
            "E",
            "sb_b",
            "sb_s",
            "sb_h",
            "write_dk",
            "write_dv",
            "accum_in",
            "apply_scale",
        ],
    )
    def _rel_attn_bwd_dk_dv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_rev_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_ptr,
        dV_ptr,
        S,
        q_chunk_start,
        q_chunk_end,
        E,
        scale,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        sdo_b,
        sdo_s,
        sdo_h,
        sb_b,
        sb_s,
        sb_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        write_dk,
        write_dv,
        accum_in,
        apply_scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free bitwise-deterministic ``dK`` and ``dV`` backward reducing across all ``G`` query heads per KV
        head, with coalesced ``bias_rev`` reads and an unmasked interior Q loop."""
        k_blk = tl.program_id(0)
        bh_kv = tl.program_id(1)
        b = (bh_kv // H_KV).to(tl.int64)
        h_kv = (bh_kv % H_KV).to(tl.int64)

        k0 = k_blk * BN
        k_offs = k0 + tl.arange(0, BN)
        k_mask = k_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        m_offs = tl.arange(0, BM)

        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        row_seq_base = b * S

        k = tl.load(
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_active_lo = tl.maximum(k0, q_chunk_start)
        q_active_hi = tl.minimum(tl.max(last_q, axis=0) + 1, q_chunk_end)
        q_start = q_chunk_start + (tl.maximum(q_active_lo - q_chunk_start, 0) // BM) * BM
        q_start = tl.minimum(q_start, q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + BN - 1 + E)
        q_distant_start = q_chunk_start + tl.cdiv(tl.maximum(near_q_hi - q_chunk_start, 0), BM) * BM
        q_distant_start = tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi)

        # Unmasked interior Q range [q_full_start, q_full_end) inside [q_start, q_distant_start):
        # q >= k0 + BN (causal), q <= min(last_q) (same doc & in window -> k >= first_k[q]), q <= k0 + E - 1 (rev_d >= 0).
        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start = q_chunk_start + tl.cdiv(tl.maximum(q_full_lo_raw - q_chunk_start, 0), BM) * BM
            q_full_hi_raw = tl.minimum(tl.minimum(min_last_q + 1, k0 + E), q_distant_start)
            q_full_end_cand = q_chunk_start + (tl.maximum(q_full_hi_raw - q_chunk_start, 0) // BM) * BM
            can_unmask = (k0 + BN <= S) & (q_active_hi > q_chunk_start) & (q_full_end_cand > q_full_start)
            q_full_start = tl.minimum(q_full_start, q_distant_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_full_start)

        if accum_in != 0:
            dk = (
                tl.load(
                    dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if write_dk != 0
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
            dv = (
                tl.load(
                    dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if write_dv != 0
                else tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            )
        else:
            dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

        scale_log2 = scale * _LOG2E

        for g in range(0, G):
            h = h_kv * G + g
            bh_seq_base = (b * H_Q + h) * S
            q_base = b * sq_b + h * sq_h
            do_base = b * sdo_b + h * sdo_h
            bias_base = b * sb_b + h * sb_h

            # 1a. Near-left / diagonal masked Q tiles.
            for q0 in range(q_start, q_full_start, BM):
                q_offs = q0 + m_offs
                q_local_offs = q_offs - q_chunk_start
                q_mask = q_offs < q_chunk_end
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
                bias = tl.load(
                    Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d,
                    mask=bias_mask,
                    other=0.0,
                ).to(tl.float32)
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None]), 0.0)
                if write_dv != 0:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                if write_dk != 0:
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

            # 1b. Near interior unmasked Q tiles (dominant loop on sliding layers).
            if not HAS_PAD_MASK:
                for q0 in range(q_full_start, q_full_end, BM):
                    q_offs = q0 + m_offs
                    q_local_offs = q_offs - q_chunk_start
                    q = tl.load(Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :])
                    do = tl.load(dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :])
                    lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64)) * _LOG2E
                    delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64))

                    qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                    rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                    bias = tl.load(Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d).to(
                        tl.float32
                    )
                    p = tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None])
                    if write_dv != 0:
                        dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                    if write_dk != 0:
                        dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                        ds = p * (dp - delta[:, None])
                        dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

            # 1c. Near-right boundary Q tiles.
            for q0 in range(q_full_end, q_distant_start, BM):
                q_offs = q0 + m_offs
                q_local_offs = q_offs - q_chunk_start
                q_mask = q_offs < q_chunk_end
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
                bias = tl.load(
                    Bias_rev_ptr + bias_base + q_local_offs[:, None].to(tl.int64) * sb_s + rev_d,
                    mask=bias_mask,
                    other=0.0,
                ).to(tl.float32)
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2((qk + bias) * _LOG2E - lse_log2[:, None]), 0.0)
                if write_dv != 0:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                if write_dk != 0:
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

            # 2. Distant Q tiles: every pair has distance >= E, so relative bias is identically zero.
            for q0 in range(q_distant_start, q_active_hi, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < q_chunk_end
                q = tl.load(
                    Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid = valid & vk[None, :]
                p = tl.where(valid, tl.exp2(qk_log2 - lse_log2[:, None]), 0.0)
                if write_dv != 0:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                if write_dk != 0:
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

        if write_dk != 0:
            if apply_scale != 0:
                dk = dk * scale
            tl.store(
                dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                dk.to(dK_ptr.dtype.element_ty),
                mask=k_mask[:, None],
            )
        if write_dv != 0:
            tl.store(
                dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                dv.to(dV_ptr.dtype.element_ty),
                mask=k_mask[:, None],
            )


def _fwd_tile_config(dtype: torch.dtype, device: torch.device) -> tuple[int, int, int, int]:
    """``(BM, BN, num_warps, num_stages)`` tuned for Hopper/Blackwell WGMMA (128x64, 3 stages) and SM80/SM89 fallback."""
    if dtype == torch.float32:
        return (32, 32, 4, 2)
    major, _ = _device_capability(device)
    if major >= 9:
        return (128, 64, 8, 3)
    return (64, 64, 4, 2)


def _bwd_dq_tile_config(dtype: torch.dtype, device: torch.device) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2)
    major, _ = _device_capability(device)
    return (64, 64, 4, 3 if major >= 9 else 2)


def _bwd_dkdv_tile_config(dtype: torch.dtype, device: torch.device) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2)
    return (64, 64, 8, 2)


class _Inkling2RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key: torch.Tensor,
        last_query: torch.Tensor,
        valid_k: torch.Tensor | None,
        scaling: float,
        in_recompute: bool,
    ) -> torch.Tensor:
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        groups = h_q // h_kv
        extent = proj.shape[1]
        device = query.device

        query = _ensure_unit_last_stride(query)
        key = _ensure_unit_last_stride(key)
        value = _ensure_unit_last_stride(value)
        relative_states = _ensure_unit_last_stride(relative_states)
        sinks_3d = sinks.squeeze(-1)
        bias_dtype = relative_states.dtype
        p_rev = proj.flip(-1).to(bias_dtype).contiguous()

        out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype)
        lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        # 0-byte tag keeps identical saved-tensor metadata across forward and recompute (non-reentrant GC safe)
        # while attaching single-chunk bias_rev during recompute so immediate backward skips re-multiplying R @ P_rev.
        recompute_tag = query.new_empty(0, dtype=torch.uint8)

        if b_size > 0 and seq_len > 0:
            bm, bn, num_warps, num_stages = _fwd_tile_config(query.dtype, device)
            has_pad_mask = valid_k is not None
            vk_arg = valid_k if valid_k is not None else first_key
            input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
            q_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev.element_size(), bm)

            for q_lo in range(0, seq_len, q_chunk):
                q_hi = min(q_lo + q_chunk, seq_len)
                s_chunk = q_hi - q_lo
                bias_rev = _materialize_bias_rev_chunk(relative_states, p_rev, q_lo, q_hi)
                grid = (triton.cdiv(s_chunk, bm), b_size * h_q)
                _rel_attn_fwd_kernel[grid](
                    query,
                    key,
                    value,
                    bias_rev,
                    sinks_3d,
                    first_key,
                    vk_arg,
                    out,
                    lse,
                    seq_len,
                    s_chunk,
                    q_lo,
                    extent,
                    float(scaling),
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    bias_rev.stride(0),
                    bias_rev.stride(1),
                    bias_rev.stride(2),
                    sinks_3d.stride(0),
                    sinks_3d.stride(1),
                    sinks_3d.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    H_Q=h_q,
                    G=groups,
                    HEAD_DIM=head_dim,
                    BM=bm,
                    BN=bn,
                    HAS_PAD_MASK=has_pad_mask,
                    INPUT_PRECISION=input_precision,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                if q_chunk == seq_len and in_recompute and _has_recompute_bias_headroom(device, bias_rev.nbytes):
                    recompute_tag._recompute_bias_rev = bias_rev

        ctx.save_for_backward(
            query, key, value, relative_states, p_rev, sinks_3d, out, lse, first_key, last_query, recompute_tag
        )
        ctx.valid_k = valid_k
        ctx.scaling = float(scaling)
        ctx.proj_dtype = proj.dtype
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_q, needs_k, needs_v, needs_r, needs_p, needs_s = ctx.needs_input_grad[:6]
        (
            query,
            key,
            value,
            relative_states,
            p_rev,
            sinks_3d,
            out,
            lse,
            first_key,
            last_query,
            recompute_tag,
        ) = ctx.saved_tensors
        cached_bias_rev = getattr(recompute_tag, "_recompute_bias_rev", None)
        if cached_bias_rev is not None:
            recompute_tag._recompute_bias_rev = None
        if not (needs_q or needs_k or needs_v or needs_r or needs_p or needs_s):
            return (None,) * 11

        valid_k = ctx.valid_k
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        groups = h_q // h_kv
        extent = p_rev.shape[1]
        device = query.device

        # Allocate dQ/dK/dV/d_sink in [B, Q, H, D] layout and return .transpose(1, 2) views so upstream projections
        # see contiguous gradients after reversing their forward .transpose(1, 2).
        dq_buf = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype) if needs_q else None
        dk_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=key.dtype) if needs_k else None
        dv_buf = torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=value.dtype) if needs_v else None
        dr = (
            torch.empty((b_size, seq_len, h_q, REL_BIAS_DIM), device=device, dtype=relative_states.dtype)
            if needs_r
            else None
        )
        dsink_buf = torch.empty((b_size, seq_len, h_q), device=device, dtype=ctx.sinks_dtype) if needs_s else None
        dp = None

        if b_size == 0 or seq_len == 0:
            if needs_p:
                dp = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=ctx.proj_dtype)
            return (
                None if dq_buf is None else dq_buf.transpose(1, 2),
                None if dk_buf is None else dk_buf.transpose(1, 2),
                None if dv_buf is None else dv_buf.transpose(1, 2),
                dr,
                dp,
                None if dsink_buf is None else dsink_buf.transpose(1, 2).unsqueeze(-1),
                None,
                None,
                None,
                None,
                None,
            )

        grad_out = _ensure_unit_last_stride(grad_out)
        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)

        delta = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        dsink_arg = dsink_buf if dsink_buf is not None else sinks_3d
        pre_bm = 64
        _rel_attn_bwd_preprocess_kernel[(triton.cdiv(seq_len, pre_bm), b_size * h_q)](
            out,
            grad_out,
            lse,
            sinks_3d,
            delta,
            dsink_arg,
            seq_len,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            dsink_arg.stride(0),
            dsink_arg.stride(1),
            dsink_arg.stride(2),
            H_Q=h_q,
            HEAD_DIM=head_dim,
            BM=pre_bm,
            WRITE_DSINK=needs_s,
            num_warps=4,
        )

        dq_bm, dq_bn, dq_warps, dq_stages = _bwd_dq_tile_config(query.dtype, device)
        dk_bm, dk_bn, dk_warps, dk_stages = _bwd_dkdv_tile_config(query.dtype, device)
        has_pad_mask = valid_k is not None
        vk_arg = valid_k if valid_k is not None else first_key
        input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
        q_chunk = _q_chunk_size(b_size, seq_len, h_q, extent, p_rev.element_size(), max(dq_bm, dk_bm))
        multi_chunk = q_chunk < seq_len
        needs_dbias = needs_r or needs_p

        dk_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_k)
            else dk_buf
        )
        dv_accum = (
            torch.empty((b_size, seq_len, h_kv, head_dim), device=device, dtype=torch.float32)
            if (multi_chunk and needs_v)
            else dv_buf
        )
        dp_rev_fp32 = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=torch.float32) if needs_p else None
        p_rev_t = p_rev.t() if needs_r else None

        for q_lo in range(0, seq_len, q_chunk):
            q_hi = min(q_lo + q_chunk, seq_len)
            s_chunk = q_hi - q_lo
            is_first = q_lo == 0
            is_last = q_hi == seq_len

            if not multi_chunk and cached_bias_rev is not None:
                bias_rev = cached_bias_rev
                cached_bias_rev = None
            else:
                bias_rev = _materialize_bias_rev_chunk(relative_states, p_rev, q_lo, q_hi)

            if needs_q or needs_dbias:
                dbias_rev = (
                    torch.zeros((b_size, s_chunk, h_q, extent), device=device, dtype=p_rev.dtype)
                    if needs_dbias
                    else None
                )
                dq_arg = dq_buf if dq_buf is not None else out
                dbias_arg = dbias_rev if dbias_rev is not None else bias_rev
                _rel_attn_bwd_dq_kernel[(triton.cdiv(s_chunk, dq_bm), b_size * h_q)](
                    query,
                    key,
                    value,
                    grad_out,
                    lse,
                    delta,
                    bias_rev,
                    first_key,
                    vk_arg,
                    dq_arg,
                    dbias_arg,
                    seq_len,
                    s_chunk,
                    q_lo,
                    extent,
                    ctx.scaling,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    bias_rev.stride(0),
                    bias_rev.stride(1),
                    bias_rev.stride(2),
                    dq_arg.stride(0),
                    dq_arg.stride(1),
                    dq_arg.stride(2),
                    int(needs_q),
                    int(needs_dbias),
                    H_Q=h_q,
                    G=groups,
                    HEAD_DIM=head_dim,
                    BM=dq_bm,
                    BN=dq_bn,
                    HAS_PAD_MASK=has_pad_mask,
                    INPUT_PRECISION=input_precision,
                    num_warps=dq_warps,
                    num_stages=dq_stages,
                )
                if dbias_rev is not None:
                    dbias_2d = dbias_rev.view(-1, extent)
                    if needs_r:
                        dr_chunk = torch.mm(dbias_2d, p_rev_t).view(b_size, s_chunk, h_q, REL_BIAS_DIM)
                        dr[:, q_lo:q_hi] = dr_chunk.to(dr.dtype) if dr_chunk.dtype != dr.dtype else dr_chunk
                    if needs_p:
                        r_slice = relative_states[:, q_lo:q_hi, :, :]
                        if not r_slice.is_contiguous():
                            r_slice = r_slice.contiguous()
                        mm_fp32(r_slice.reshape(-1, REL_BIAS_DIM).t(), dbias_2d, out=dp_rev_fp32)
                    del dbias_2d, dbias_rev

            if needs_k or needs_v:
                dk_arg = dk_accum if dk_accum is not None else key
                dv_arg = dv_accum if dv_accum is not None else value
                dk_s0, dk_s1, dk_s2 = (
                    (dk_accum.stride(0), dk_accum.stride(1), dk_accum.stride(2))
                    if dk_accum is not None
                    else (key.stride(0), key.stride(2), key.stride(1))
                )
                dv_s0, dv_s1, dv_s2 = (
                    (dv_accum.stride(0), dv_accum.stride(1), dv_accum.stride(2))
                    if dv_accum is not None
                    else (value.stride(0), value.stride(2), value.stride(1))
                )
                _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, dk_bn), b_size * h_kv)](
                    query,
                    key,
                    value,
                    grad_out,
                    lse,
                    delta,
                    bias_rev,
                    first_key,
                    last_query,
                    vk_arg,
                    dk_arg,
                    dv_arg,
                    seq_len,
                    q_lo,
                    q_hi,
                    extent,
                    ctx.scaling,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    bias_rev.stride(0),
                    bias_rev.stride(1),
                    bias_rev.stride(2),
                    dk_s0,
                    dk_s1,
                    dk_s2,
                    dv_s0,
                    dv_s1,
                    dv_s2,
                    int(needs_k),
                    int(needs_v),
                    int(not is_first),
                    int(is_last),
                    H_Q=h_q,
                    H_KV=h_kv,
                    G=groups,
                    HEAD_DIM=head_dim,
                    BM=dk_bm,
                    BN=dk_bn,
                    HAS_PAD_MASK=has_pad_mask,
                    INPUT_PRECISION=input_precision,
                    num_warps=dk_warps,
                    num_stages=dk_stages,
                )
            del bias_rev

        if multi_chunk:
            if dk_buf is not None:
                dk_buf.copy_(dk_accum)
            if dv_buf is not None:
                dv_buf.copy_(dv_accum)
        if dp_rev_fp32 is not None:
            dp = dp_rev_fp32.flip(-1).to(ctx.proj_dtype)

        return (
            None if dq_buf is None else dq_buf.transpose(1, 2),
            None if dk_buf is None else dk_buf.transpose(1, 2),
            None if dv_buf is None else dv_buf.transpose(1, 2),
            dr,
            dp,
            None if dsink_buf is None else dsink_buf.transpose(1, 2).unsqueeze(-1),
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Fused batched relative-bias + online-sink attention returning ``[B, Q, H_q, D]`` in ``query.dtype``; exact
    eager fallback off CUDA or on unsupported head/relative shapes."""
    if not is_supported_relative_attn_call(query, key, value, relative_states, proj, sinks):
        return eager_inkling2_relative_attention(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            scaling,
            position_ids=position_ids,
            attention_mask=attention_mask,
            sliding_window=sliding_window,
        )
    b_size, _, seq_len, _ = query.shape
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=query.device).unsqueeze(0)
    first_key, last_query = _document_bounds(position_ids, sliding_window, b_size, seq_len)
    valid_k = _cached_valid_k(attention_mask, query.device)
    # Checked outside Function.forward because autograd disables grad inside Function.forward.
    in_recompute = (
        torch.is_grad_enabled()
        and any(t.requires_grad for t in (query, key, value, relative_states, proj, sinks))
        and torch._C._current_graph_task_id() != -1
    )
    return _Inkling2RelativeAttention.apply(
        query,
        key,
        value,
        relative_states,
        proj,
        sinks,
        first_key,
        last_query,
        valid_k,
        float(scaling),
        in_recompute,
    )


def warm_inkling2_relative_attn_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    extent: int,
    scaling: float,
    proj_requires_grad: bool = False,
) -> None:
    """Compile the fused relative-bias attention forward and backward kernels for ``(dtype, num_heads, num_kv_heads,
    head_dim)`` on ``device``. Rank-local."""
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in FUSED_REL_ATTN_DTYPES
        or head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS
        or extent > MAX_REL_EXTENT
    ):
        return
    seq = 128
    for has_pad in (False, True):
        q = torch.zeros((1, seq, num_heads, head_dim), device=device, dtype=dtype).transpose(1, 2).requires_grad_(True)
        k = (
            torch.zeros((1, seq, num_kv_heads, head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .requires_grad_(True)
        )
        v = (
            torch.zeros((1, seq, num_kv_heads, head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .requires_grad_(True)
        )
        r = torch.zeros((1, seq, num_heads, REL_BIAS_DIM), device=device, dtype=dtype, requires_grad=True)
        p = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=dtype, requires_grad=proj_requires_grad)
        s = (
            torch.zeros((1, seq, num_heads), device=device, dtype=dtype)
            .transpose(1, 2)
            .unsqueeze(-1)
            .requires_grad_(True)
        )
        mask = torch.ones((1, seq), device=device, dtype=torch.long) if has_pad else None
        out = inkling2_relative_attention(q, k, v, r, p, s, scaling, attention_mask=mask)
        inputs = [q, k, v, r, s] + ([p] if proj_requires_grad else [])
        torch.autograd.grad(out.sum(), inputs)
