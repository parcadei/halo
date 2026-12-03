"""Fused batched Triton FlashAttention-2 with 128-byte-aligned relative position bias and online attention sinks for
Inkling 2: packs per-block shifted relative bias into a CTA-contiguous ``[B*H_q, num_q_blks, BM, E_pad]`` layout via
Tensor-Core Triton kernels over the compact 36 KiB padded projection table (chunked along ``Q`` when above 1 GiB so
long contexts never OOM), uses in-place ``tl.dot(..., acc)`` accumulation with 1-warpgroup Hopper WGMMA tiles and
transpose-free ``K @ Q^T`` backward passes, dead-code-eliminates distant loops on sliding layers, and avoids
zero-filling ``dBias``."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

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
# Above 1 GiB of materialized aligned bias, chunk along Q into <= 512 MiB slices so long contexts never OOM.
_MAX_SINGLE_CHUNK_BIAS_BYTES = 1024 * 1024 * 1024
_TARGET_CHUNK_BIAS_BYTES = 512 * 1024 * 1024
# Minimum free VRAM headroom before caching recompute aligned bias for its immediate backward.
_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES = 8 << 30
_RECOMPUTE_BIAS_HEADROOM_FRACTION = 0.12
_BOUNDS_CACHE_ATTR = "_inkling2_relative_attn_bounds"
_VALID_K_CACHE_ATTR = "_inkling2_relative_attn_valid_k"
_SM_CAP_BY_DEVICE: dict[int, tuple[int, int]] = {}
_TOTAL_MEM_BY_DEVICE: dict[int, int] = {}

_LOG2E_F = 1.4426950408889634
_LOG2E = tl.constexpr(_LOG2E_F) if triton is not None else _LOG2E_F
_LN2 = tl.constexpr(0.6931471805599453) if triton is not None else 0.6931471805599453


@dataclass(frozen=True)
class RelativePositionBiasFactors:
    """Lightweight carrier for ``relative_states @ proj`` passed from ``RelativePositionBias`` into
    ``inkling2_relative_flex_attention`` so the fused Triton kernel materializes 128-byte-aligned relative bias per Q
    block (and chunks along ``Q`` on long contexts to stay OOM-free)."""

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
    """Host-only allocator check (no CUDA sync) guarding the single-layer recompute-to-backward aligned bias cache."""
    total_mem = _device_total_memory(device)
    headroom = max(_RECOMPUTE_BIAS_MIN_HEADROOM_BYTES, int(total_mem * _RECOMPUTE_BIAS_HEADROOM_FRACTION))
    return torch.cuda.memory_allocated(device) + bias_nbytes + headroom < total_mem


def _aligned_bias_geometry(extent: int, block_m: int) -> tuple[int, int]:
    """Return ``(e_base, e_pad)`` where ``e_base = ceil(extent / block_m) * block_m`` and ``e_pad = e_base + block_m``.
    Every near tile ``(q0, k0)`` aligned to ``block_m`` then indexes columns ``[e_base - q0 + k0, +block_m)`` inside
    ``[0, e_pad)`` with exact ``block_m``-element alignment and zero out-of-bounds checks."""
    e_base = ((extent + block_m - 1) // block_m) * block_m
    return e_base, e_base + block_m


def _q_chunk_size(b_size: int, seq_len: int, h_q: int, extent: int, elem_size: int, align: int) -> int:
    """Return ``seq_len`` when the bias slice fits in ``_MAX_SINGLE_CHUNK_BIAS_BYTES``, else a tile-aligned chunk size
    keeping each bias slice under ``_TARGET_CHUNK_BIAS_BYTES``."""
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


def _build_p_rev_pad(
    proj: torch.Tensor,
    e_base: int,
    bm: int,
    bias_dtype: torch.dtype,
    *,
    scale_log2: bool = False,
) -> torch.Tensor:
    """Build contiguous ``[16, e_base + 2 * bm]`` zero-padded reversed projection table so row offset ``i in [0, bm)``
    evaluates ``bias(q0 + i, k)`` at aligned column ``col = e_base - q0 + k`` via ``p_rev_pad[:, col + bm - 1 - i]``."""
    extent = proj.shape[1]
    p_width = e_base + 2 * bm
    pad_left = (e_base - extent) + bm
    p_rev = proj.flip(-1)
    if scale_log2:
        scale_dtype = torch.promote_types(p_rev.dtype, torch.float32)
        p_rev = (p_rev.to(scale_dtype) * _LOG2E_F).to(bias_dtype)
    elif p_rev.dtype != bias_dtype:
        p_rev = p_rev.to(bias_dtype)
    p_rev_pad = torch.zeros((REL_BIAS_DIM, p_width), device=proj.device, dtype=bias_dtype)
    p_rev_pad[:, pad_left : pad_left + extent] = p_rev
    return p_rev_pad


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


def _eager_build_aligned_bias(
    relative_states: torch.Tensor,
    p_rev_pad: torch.Tensor,
    q_lo: int,
    q_hi: int,
    bm: int,
    e_pad: int,
) -> torch.Tensor:
    """CPU/reference implementation of CTA-contiguous aligned bias ``[B*H_q, num_q_blks, BM, E_pad]``."""
    b_size, _, h_q, _ = relative_states.shape
    s_chunk = q_hi - q_lo
    num_q_blks = (s_chunk + bm - 1) // bm
    compute_dtype = torch.promote_types(relative_states.dtype, torch.float32)
    r_slice = relative_states[:, q_lo:q_hi, :, :].to(compute_dtype)
    if num_q_blks * bm > s_chunk:
        pad = torch.zeros(
            (b_size, num_q_blks * bm - s_chunk, h_q, REL_BIAS_DIM), device=r_slice.device, dtype=compute_dtype
        )
        r_slice = torch.cat([r_slice, pad], dim=1)
    # [B, H_q, num_q_blks, BM, 16] -> [B * H_q * num_q_blks, BM, 16]
    r_blk = (
        r_slice.view(b_size, num_q_blks, bm, h_q, REL_BIAS_DIM).permute(0, 3, 1, 2, 4).reshape(-1, bm, REL_BIAS_DIM)
    )
    p_f = p_rev_pad.to(compute_dtype)
    out = torch.empty((r_blk.shape[0], bm, e_pad), device=r_slice.device, dtype=p_rev_pad.dtype)
    for i in range(bm):
        shift = bm - 1 - i
        out[:, i, :] = (r_blk[:, i, :] @ p_f[:, shift : shift + e_pad]).to(p_rev_pad.dtype)
    return out.view(b_size * h_q, num_q_blks, bm, e_pad)


def _reduce_dp_shifted_to_rev(
    dp_shifted: torch.Tensor,
    e_base: int,
    extent: int,
) -> torch.Tensor:
    """Fold ``[BM, 16, E_pad]`` aligned ``dP`` partials into ``[16, extent]`` reversed-distance ``dP`` via one
    zero-copy diagonal strided view and reduction (exact for all ``1 <= extent <= e_base``)."""
    bm, d_rel, e_pad = dp_shifted.shape
    transposed = dp_shifted.permute(1, 0, 2).contiguous()
    return transposed.as_strided(
        (d_rel, bm, extent),
        (bm * e_pad, e_pad + 1, 1),
        storage_offset=e_base - extent + 1,
    ).sum(dim=1)


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "S_chunk",
            "q_offset",
            "num_q_blks",
            "total_blks",
        ],
    )
    def _build_aligned_bias_kernel(
        R_ptr,
        P_pad_ptr,
        Out_ptr,
        S_chunk,
        q_offset,
        num_q_blks,
        total_blks,
        sr_b,
        sr_s,
        sr_h,
        H_Q: tl.constexpr,
        BM: tl.constexpr,
        E_PAD: tl.constexpr,
        P_WIDTH: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Materialize ``B_aligned[B*H_q, num_q_blks, BM, E_PAD]`` directly from ``R`` and the 36 KiB ``P_rev_pad``
        table using Tensor-Core ``tl.dot`` and 128-byte-aligned stores with zero transpose copy."""
        m_blk = tl.program_id(0)
        row_i = tl.program_id(1)
        idx = m_blk * TILE_M + tl.arange(0, TILE_M)
        idx_mask = idx < total_blks

        bh = idx // num_q_blks
        q_blk_local = idx % num_q_blks
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        q_local = q_blk_local * BM + row_i
        q_global = q_offset + q_local
        q_valid = idx_mask & (q_local < S_chunk)

        r_offs = tl.arange(0, 16)
        r_tile = tl.load(
            R_ptr + b[:, None] * sr_b + q_global[:, None].to(tl.int64) * sr_s + h[:, None] * sr_h + r_offs[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )

        out_row_ptrs = Out_ptr + idx[:, None].to(tl.int64) * (BM * E_PAD) + tl.cast(row_i, tl.int64) * E_PAD
        p_shift = BM - 1 - row_i
        n_offs = tl.arange(0, TILE_N)

        for c0 in range(0, E_PAD, TILE_N):
            c_offs = c0 + n_offs
            p_cols = c_offs + p_shift
            p_tile = tl.load(P_pad_ptr + r_offs[:, None] * P_WIDTH + p_cols[None, :])
            bias_tile = tl.dot(r_tile, p_tile, input_precision=INPUT_PRECISION)
            tl.store(out_row_ptrs + c_offs[None, :], bias_tile.to(Out_ptr.dtype.element_ty), mask=idx_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "S_chunk",
            "q_offset",
            "num_q_blks",
            "total_blks",
        ],
    )
    def _reduce_aligned_dbias_dr_kernel(
        dB_ptr,
        P_pad_ptr,
        dR_ptr,
        S_chunk,
        q_offset,
        num_q_blks,
        total_blks,
        sdr_b,
        sdr_s,
        sdr_h,
        H_Q: tl.constexpr,
        BM: tl.constexpr,
        E_PAD: tl.constexpr,
        P_WIDTH: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Reduce CTA-contiguous ``dB_aligned`` directly into ``dR[B, S, H_q, 16]`` via Tensor-Core ``tl.dot`` over
        ``P_rev_pad`` with zero transpose copy."""
        m_blk = tl.program_id(0)
        row_i = tl.program_id(1)
        idx = m_blk * TILE_M + tl.arange(0, TILE_M)
        idx_mask = idx < total_blks

        bh = idx // num_q_blks
        q_blk_local = idx % num_q_blks
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        q_local = q_blk_local * BM + row_i
        q_global = q_offset + q_local
        q_valid = idx_mask & (q_local < S_chunk)

        db_row_ptrs = dB_ptr + idx[:, None].to(tl.int64) * (BM * E_PAD) + tl.cast(row_i, tl.int64) * E_PAD
        p_shift = BM - 1 - row_i
        r_offs = tl.arange(0, 16)
        n_offs = tl.arange(0, TILE_N)
        dr_acc = tl.zeros((TILE_M, 16), dtype=tl.float32)

        for c0 in range(0, E_PAD, TILE_N):
            c_offs = c0 + n_offs
            p_cols = c_offs + p_shift
            db_tile = tl.load(db_row_ptrs + c_offs[None, :], mask=idx_mask[:, None], other=0.0)
            p_tile = tl.load(P_pad_ptr + r_offs[:, None] * P_WIDTH + p_cols[None, :])
            dr_acc = tl.dot(db_tile, tl.trans(p_tile), dr_acc, input_precision=INPUT_PRECISION)

        tl.store(
            dR_ptr
            + b[:, None] * sdr_b
            + q_global[:, None].to(tl.int64) * sdr_s
            + h[:, None] * sdr_h
            + r_offs[None, :],
            dr_acc.to(dR_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )

    @triton.jit(
        do_not_specialize=[
            "S_chunk",
            "q_offset",
            "num_q_blks",
            "total_blks",
        ],
    )
    def _reduce_aligned_dbias_dp_kernel(
        R_ptr,
        dB_ptr,
        dP_shifted_ptr,
        S_chunk,
        q_offset,
        num_q_blks,
        total_blks,
        sr_b,
        sr_s,
        sr_h,
        H_Q: tl.constexpr,
        BM: tl.constexpr,
        E_PAD: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free fp32 accumulation of ``R^T @ dB_aligned`` per aligned row offset ``i in [0, BM)``."""
        n_blk = tl.program_id(0)
        row_i = tl.program_id(1)
        c_offs = n_blk * TILE_N + tl.arange(0, TILE_N)
        r_offs = tl.arange(0, 16)
        m_offs = tl.arange(0, TILE_M)
        dp_acc = tl.zeros((16, TILE_N), dtype=tl.float32)

        for m0 in range(0, total_blks, TILE_M):
            idx = m0 + m_offs
            idx_mask = idx < total_blks
            bh = idx // num_q_blks
            q_blk_local = idx % num_q_blks
            b = (bh // H_Q).to(tl.int64)
            h = (bh % H_Q).to(tl.int64)
            q_local = q_blk_local * BM + row_i
            q_global = q_offset + q_local
            q_valid = idx_mask & (q_local < S_chunk)

            r_tile = tl.load(
                R_ptr
                + b[:, None] * sr_b
                + q_global[:, None].to(tl.int64) * sr_s
                + h[:, None] * sr_h
                + r_offs[None, :],
                mask=q_valid[:, None],
                other=0.0,
            )
            db_tile = tl.load(
                dB_ptr + idx[:, None].to(tl.int64) * (BM * E_PAD) + tl.cast(row_i, tl.int64) * E_PAD + c_offs[None, :],
                mask=idx_mask[:, None],
                other=0.0,
            )
            dp_acc = tl.dot(tl.trans(r_tile), db_tile, dp_acc, input_precision=INPUT_PRECISION)

        tl.store(
            dP_shifted_ptr + tl.cast(row_i, tl.int64) * (16 * E_PAD) + r_offs[:, None] * E_PAD + c_offs[None, :],
            dp_acc,
        )

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_chunk",
            "q_offset",
            "num_q_blks",
            "ss_b",
            "ss_h",
            "ss_s",
        ],
    )
    def _rel_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Bias_ptr,
        sinks_ptr,
        first_key_ptr,
        valid_k_ptr,
        O_ptr,
        L_ptr,
        S,
        S_chunk,
        q_offset,
        num_q_blks,
        scale_log2,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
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
        E_BASE: tl.constexpr,
        E_PAD: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        HAS_DISTANT: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Batched FlashAttention-2 forward with online sinks, 128-byte-aligned pre-scaled ``B_aligned`` tiles,
        in-place ``tl.dot(..., acc)`` accumulation, reverse Q-block scheduling, and unmasked interior loops."""
        # Schedule deepest causal blocks first to eliminate tail wave imbalance across SMs.
        q_blk = (num_q_blks - 1) - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        m_offs = tl.arange(0, BM)
        n_offs = tl.arange(0, BN)
        d_offs = tl.arange(0, HEAD_DIM)
        q_local_offs = q_local0 + m_offs
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        s_base = b * ss_b + h * ss_h
        o_base = b * so_b + h * so_h
        row_seq_base = b * S
        b_tile_base = Bias_ptr + (bh.to(tl.int64) * num_q_blks + tl.cast(q_blk, tl.int64)) * (BM * E_PAD)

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
        raw_near = tl.maximum(q0 - E_BASE, 0)
        near_start = tl.minimum(tl.maximum(k_start, raw_near), k_end)

        if HAS_PAD_MASK:
            dist_full_start = near_start
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            q_tile_full = q_local0 + BM <= S_chunk
            dist_full_cand = tl.minimum(tl.maximum(k_start, tl.cdiv(tl.maximum(k_max_first, 0), BN) * BN), near_start)
            dist_full_start = tl.where(q_tile_full, dist_full_cand, near_start)
            full_start_cand = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(k_max_first, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = q_tile_full & (full_end_cand > full_start_cand)
            full_start = tl.where(can_unmask, full_start_cand, near_start)
            full_end = tl.where(can_unmask, full_end_cand, near_start)

        m_i = sink_i * _LOG2E
        l_i = tl.full((BM,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

        k_step = tl.cast(BN, tl.int64) * sk_s
        v_step = tl.cast(BN, tl.int64) * sv_s
        k_ptrs = K_ptr + k_base + (k_start + n_offs[:, None]).to(tl.int64) * sk_s + d_offs[None, :]
        v_ptrs = V_ptr + v_base + (k_start + n_offs[:, None]).to(tl.int64) * sv_s + d_offs[None, :]

        # 1. Distant KV tiles (compiled out on sliding-window layers where window <= extent).
        if HAS_DISTANT:
            # 1a. Distant masked prefix tiles (document boundary / padding / tail Q tile).
            for k0 in range(k_start, dist_full_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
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
                v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision=INPUT_PRECISION)
                m_i = m_new
                k_ptrs += k_step
                v_ptrs += v_step

            # 1b. Distant unmasked interior tiles (dominant on full-attention layers).
            if not HAS_PAD_MASK:
                for _k0 in range(dist_full_start, near_start, BN):
                    k = tl.load(k_ptrs)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                    m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p = tl.exp2(qk_log2 - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    v = tl.load(v_ptrs)
                    acc = acc * alpha[:, None]
                    acc = tl.dot(p.to(v.dtype), v, acc, input_precision=INPUT_PRECISION)
                    m_i = m_new
                    k_ptrs += k_step
                    v_ptrs += v_step

        # Align K/V/Bias pointers at near_start (exact no-op when HAS_DISTANT=True, needed when HAS_DISTANT=False).
        if not HAS_DISTANT:
            k_ptrs = K_ptr + k_base + (near_start + n_offs[:, None]).to(tl.int64) * sk_s + d_offs[None, :]
            v_ptrs = V_ptr + v_base + (near_start + n_offs[:, None]).to(tl.int64) * sv_s + d_offs[None, :]
        c0_near = E_BASE - q0 + near_start
        b_ptrs = b_tile_base + m_offs[:, None] * E_PAD + (c0_near + n_offs[None, :])

        # 2a. Near-left boundary tiles (aligned bias load needs zero mask: out-of-range distances are zero-padded).
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            bias_log2 = tl.load(b_ptrs).to(tl.float32)
            qk_log2 = qk_log2 + bias_log2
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
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision=INPUT_PRECISION)
            m_i = m_new
            k_ptrs += k_step
            v_ptrs += v_step
            b_ptrs += BN

        # 2b. Near interior unmasked tiles (dominant loop on sliding-window layers: 100% 128-byte aligned).
        if not HAS_PAD_MASK:
            for _k0 in range(full_start, full_end, BN):
                k = tl.load(k_ptrs)
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                bias_log2 = tl.load(b_ptrs).to(tl.float32)
                qk_log2 = qk_log2 + bias_log2
                m_new = tl.maximum(m_i, tl.max(qk_log2, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(qk_log2 - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v = tl.load(v_ptrs)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision=INPUT_PRECISION)
                m_i = m_new
                k_ptrs += k_step
                v_ptrs += v_step
                b_ptrs += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            bias_log2 = tl.load(b_ptrs).to(tl.float32)
            qk_log2 = qk_log2 + bias_log2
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
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision=INPUT_PRECISION)
            m_i = m_new
            k_ptrs += k_step
            v_ptrs += v_step
            b_ptrs += BN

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
            "num_q_blks",
        ],
    )
    def _rel_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        Bias_ptr,
        first_key_ptr,
        valid_k_ptr,
        dQ_ptr,
        dBias_ptr,
        S,
        S_chunk,
        q_offset,
        num_q_blks,
        scale,
        scale_log2,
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
        sdq_b,
        sdq_s,
        sdq_h,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        E_BASE: tl.constexpr,
        E_PAD: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        HAS_DISTANT: tl.constexpr,
        WRITE_DQ: tl.constexpr,
        WRITE_DBIAS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free ``dQ`` and 128-byte-aligned zero-fill-free ``dB_aligned`` backward."""
        q_blk = (num_q_blks - 1) - tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q_local0 = q_blk * BM
        q0 = q_offset + q_local0
        m_offs = tl.arange(0, BM)
        n_offs = tl.arange(0, BN)
        d_offs = tl.arange(0, HEAD_DIM)
        q_local_offs = q_local0 + m_offs
        q_offs = q_offset + q_local_offs
        q_mask = q_local_offs < S_chunk

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        do_base = b * sdo_b + h * sdo_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S
        blk_linear = bh.to(tl.int64) * num_q_blks + tl.cast(q_blk, tl.int64)
        b_tile_base = Bias_ptr + blk_linear * (BM * E_PAD)
        db_tile_base = dBias_ptr + blk_linear * (BM * E_PAD)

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
        raw_near = tl.maximum(q0 - E_BASE, 0)
        near_start = tl.minimum(tl.maximum(k_start, raw_near), k_end)

        if HAS_PAD_MASK:
            dist_full_start = near_start
            full_start = near_start
            full_end = near_start
        else:
            k_max_first = tl.max(first_k, axis=0)
            q_tile_full = q_local0 + BM <= S_chunk
            dist_full_cand = tl.minimum(tl.maximum(k_start, tl.cdiv(tl.maximum(k_max_first, 0), BN) * BN), near_start)
            dist_full_start = tl.where(q_tile_full, dist_full_cand, near_start)
            full_start_cand = tl.minimum(tl.maximum(near_start, tl.cdiv(tl.maximum(k_max_first, 0), BN) * BN), k_end)
            full_end_cand = (q0 // BN) * BN
            can_unmask = q_tile_full & (full_end_cand > full_start_cand)
            full_start = tl.where(can_unmask, full_start_cand, near_start)
            full_end = tl.where(can_unmask, full_end_cand, near_start)

        dq = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        k_step = tl.cast(BN, tl.int64) * sk_s
        v_step = tl.cast(BN, tl.int64) * sv_s
        k_ptrs = K_ptr + k_base + (k_start + n_offs[:, None]).to(tl.int64) * sk_s + d_offs[None, :]
        v_ptrs = V_ptr + v_base + (k_start + n_offs[:, None]).to(tl.int64) * sv_s + d_offs[None, :]

        # 1. Distant KV tiles: zero relative bias and zero contribution to dB_aligned.
        if HAS_DISTANT and WRITE_DQ:
            for k0 in range(k_start, dist_full_start, BN):
                k_offs = k0 + n_offs
                k_mask = k_offs < S
                k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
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
                dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=INPUT_PRECISION)
                k_ptrs += k_step
                v_ptrs += v_step

            if not HAS_PAD_MASK:
                for _k0 in range(dist_full_start, near_start, BN):
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                    qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                    p = tl.exp2(qk_log2 - lse_log2[:, None])
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=INPUT_PRECISION)
                    k_ptrs += k_step
                    v_ptrs += v_step

        if not (HAS_DISTANT and WRITE_DQ):
            k_ptrs = K_ptr + k_base + (near_start + n_offs[:, None]).to(tl.int64) * sk_s + d_offs[None, :]
            v_ptrs = V_ptr + v_base + (near_start + n_offs[:, None]).to(tl.int64) * sv_s + d_offs[None, :]

        c0_near = E_BASE - q0 + near_start
        b_ptrs = b_tile_base + m_offs[:, None] * E_PAD + (c0_near + n_offs[None, :])
        db_ptrs = db_tile_base + m_offs[:, None] * E_PAD + (c0_near + n_offs[None, :])

        # Zero only unvisited prefix columns [0, c0_near) so dB_aligned needs no full-buffer torch.zeros().
        if WRITE_DBIAS:
            zero_tile = tl.zeros((BM, BN), dtype=dBias_ptr.dtype.element_ty)
            z_ptrs = db_tile_base + m_offs[:, None] * E_PAD + n_offs[None, :]
            for _c0 in range(0, c0_near, BN):
                tl.store(z_ptrs, zero_tile)
                z_ptrs += BN

        # 2a. Near-left boundary tiles.
        for k0 in range(near_start, full_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            bias_log2 = tl.load(b_ptrs).to(tl.float32)
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 + bias_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=INPUT_PRECISION)
            if WRITE_DBIAS:
                tl.store(db_ptrs, ds.to(dBias_ptr.dtype.element_ty))
            k_ptrs += k_step
            v_ptrs += v_step
            b_ptrs += BN
            db_ptrs += BN

        # 2b. Near interior unmasked tiles.
        if not HAS_PAD_MASK:
            for _k0 in range(full_start, full_end, BN):
                k = tl.load(k_ptrs)
                v = tl.load(v_ptrs)
                qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
                bias_log2 = tl.load(b_ptrs).to(tl.float32)
                p = tl.exp2(qk_log2 + bias_log2 - lse_log2[:, None])
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta[:, None])
                if WRITE_DQ:
                    dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=INPUT_PRECISION)
                if WRITE_DBIAS:
                    tl.store(db_ptrs, ds.to(dBias_ptr.dtype.element_ty))
                k_ptrs += k_step
                v_ptrs += v_step
                b_ptrs += BN
                db_ptrs += BN

        # 2c. Near-diagonal causal boundary tiles.
        for k0 in range(full_end, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
            qk_log2 = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale_log2
            bias_log2 = tl.load(b_ptrs).to(tl.float32)
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.where(valid, tl.exp2(qk_log2 + bias_log2 - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
            if WRITE_DQ:
                dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=INPUT_PRECISION)
            if WRITE_DBIAS:
                tl.store(db_ptrs, ds.to(dBias_ptr.dtype.element_ty))
            k_ptrs += k_step
            v_ptrs += v_step
            b_ptrs += BN
            db_ptrs += BN

        if WRITE_DQ:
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
            "num_q_blks",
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
        Bias_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_ptr,
        dV_ptr,
        S,
        q_chunk_start,
        q_chunk_end,
        num_q_blks,
        scale,
        scale_log2,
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
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        accum_in,
        apply_scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        E_BASE: tl.constexpr,
        E_PAD: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        HAS_DISTANT: tl.constexpr,
        WRITE_DK: tl.constexpr,
        WRITE_DV: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free bitwise-deterministic ``dK`` and ``dV`` backward computing ``K @ Q^T`` and ``V @ dO^T`` directly
        in ``[BN, BM]`` layout (zero ``tl.trans(p)`` / ``tl.trans(ds)`` stalls) with 128-byte-aligned ``B_aligned``
        reads and 1-warpgroup WGMMA tiles."""
        k_blk = tl.program_id(0)
        bh_kv = tl.program_id(1)
        b = (bh_kv // H_KV).to(tl.int64)
        h_kv = (bh_kv % H_KV).to(tl.int64)

        k0 = k_blk * BN
        n_offs = tl.arange(0, BN)
        m_offs = tl.arange(0, BM)
        d_offs = tl.arange(0, HEAD_DIM)
        k_offs = k0 + n_offs
        k_mask = k_offs < S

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

        q_active_lo = tl.minimum(tl.maximum(k0, q_chunk_start), q_chunk_end)
        q_active_hi = tl.maximum(tl.minimum(tl.max(last_q, axis=0) + 1, q_chunk_end), q_active_lo)
        has_work = q_active_hi > q_active_lo
        q_start = q_chunk_start + (tl.maximum(q_active_lo - q_chunk_start, 0) // BM) * BM
        q_start = tl.where(has_work, tl.minimum(q_start, q_active_hi), q_active_hi)

        near_q_hi = tl.minimum(q_active_hi, k0 + E_BASE + BM)
        q_distant_start = q_chunk_start + tl.cdiv(tl.maximum(near_q_hi - q_chunk_start, 0), BM) * BM
        q_distant_start = tl.where(
            has_work, tl.minimum(tl.maximum(q_distant_start, q_start), q_active_hi), q_active_hi
        )

        if HAS_PAD_MASK:
            q_full_start = q_start
            q_full_end = q_start
            q_dist_full_end = q_distant_start
        else:
            min_last_q = tl.min(last_q, axis=0)
            k_tile_full = k0 + BN <= S
            q_full_lo_raw = tl.maximum(k0 + BN, q_start)
            q_full_start_cand = q_chunk_start + tl.cdiv(tl.maximum(q_full_lo_raw - q_chunk_start, 0), BM) * BM
            q_full_hi_raw = tl.minimum(min_last_q + 1, q_distant_start)
            q_full_end_cand = q_chunk_start + (tl.maximum(q_full_hi_raw - q_chunk_start, 0) // BM) * BM
            can_unmask = has_work & k_tile_full & (q_full_end_cand > q_full_start_cand)
            q_full_start = tl.where(can_unmask, q_full_start_cand, q_start)
            q_full_end = tl.where(can_unmask, q_full_end_cand, q_start)
            dist_hi_raw = tl.minimum(min_last_q + 1, q_active_hi)
            dist_full_cand = q_chunk_start + (tl.maximum(dist_hi_raw - q_chunk_start, 0) // BM) * BM
            can_dist_unmask = (
                has_work & k_tile_full & (q_distant_start >= k0 + BN) & (dist_full_cand > q_distant_start)
            )
            q_dist_full_end = tl.where(can_dist_unmask, dist_full_cand, q_distant_start)

        if accum_in != 0:
            if WRITE_DK:
                dk = tl.load(
                    dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            if WRITE_DV:
                dv = tl.load(
                    dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        else:
            dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
            dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

        q_step = tl.cast(BM, tl.int64) * sq_s
        do_step = tl.cast(BM, tl.int64) * sdo_s
        q_blk_start = (q_start - q_chunk_start) // BM
        c0_start = E_BASE - q_start + k0
        b_step = BM * E_PAD - BM

        for g in range(0, G):
            h = h_kv * G + g
            bh = b * H_Q + h
            bh_seq_base = bh * S
            q_base = b * sq_b + h * sq_h
            do_base = b * sdo_b + h * sdo_h

            q_ptrs = Q_ptr + q_base + (q_start + m_offs[:, None]).to(tl.int64) * sq_s + d_offs[None, :]
            do_ptrs = dO_ptr + do_base + (q_start + m_offs[:, None]).to(tl.int64) * sdo_s + d_offs[None, :]
            b_ptrs = (
                Bias_ptr
                + (bh * num_q_blks + tl.cast(q_blk_start, tl.int64)) * (BM * E_PAD)
                + m_offs[:, None] * E_PAD
                + (c0_start + n_offs[None, :])
            )

            # 1a. Near-left / diagonal masked Q tiles.
            for q0 in range(q_start, q_full_start, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < q_chunk_end
                q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=q_mask[:, None], other=0.0)
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                kt_q = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                bias_t = tl.trans(tl.load(b_ptrs)).to(tl.float32)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(kt_q + bias_t - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision=INPUT_PRECISION)
                q_ptrs += q_step
                do_ptrs += do_step
                b_ptrs += b_step

            # 1b. Near interior unmasked Q tiles (dominant loop on sliding-window layers).
            if not HAS_PAD_MASK:
                for q0 in range(q_full_start, q_full_end, BM):
                    q_offs = q0 + m_offs
                    q = tl.load(q_ptrs)
                    do = tl.load(do_ptrs)
                    lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64)) * _LOG2E
                    delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64))

                    kt_q = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                    bias_t = tl.trans(tl.load(b_ptrs)).to(tl.float32)
                    p_t = tl.exp2(kt_q + bias_t - lse_log2[None, :])
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = p_t * (dp_t - delta[None, :])
                        dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision=INPUT_PRECISION)
                    q_ptrs += q_step
                    do_ptrs += do_step
                    b_ptrs += b_step

            # 1c. Near-right boundary Q tiles.
            for q0 in range(q_full_end, q_distant_start, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < q_chunk_end
                q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=q_mask[:, None], other=0.0)
                lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                kt_q = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                bias_t = tl.trans(tl.load(b_ptrs)).to(tl.float32)
                valid_t = (
                    (k_offs[:, None] >= first_k[None, :])
                    & (k_offs[:, None] <= q_offs[None, :])
                    & k_mask[:, None]
                    & q_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid_t = valid_t & vk[:, None]
                p_t = tl.where(valid_t, tl.exp2(kt_q + bias_t - lse_log2[None, :]), 0.0)
                if WRITE_DV:
                    dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision=INPUT_PRECISION)
                if WRITE_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                    ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                    dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision=INPUT_PRECISION)
                q_ptrs += q_step
                do_ptrs += do_step
                b_ptrs += b_step

            # 2. Distant Q tiles (compiled out on sliding-window layers where window <= extent).
            if HAS_DISTANT:
                if not HAS_PAD_MASK:
                    for q0 in range(q_distant_start, q_dist_full_end, BM):
                        q_offs = q0 + m_offs
                        q = tl.load(q_ptrs)
                        do = tl.load(do_ptrs)
                        lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64)) * _LOG2E
                        delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64))

                        kt_q = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                        p_t = tl.exp2(kt_q - lse_log2[None, :])
                        if WRITE_DV:
                            dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision=INPUT_PRECISION)
                        if WRITE_DK:
                            dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                            ds_t = p_t * (dp_t - delta[None, :])
                            dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision=INPUT_PRECISION)
                        q_ptrs += q_step
                        do_ptrs += do_step

                for q0 in range(q_dist_full_end, q_active_hi, BM):
                    q_offs = q0 + m_offs
                    q_mask = q_offs < q_chunk_end
                    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
                    do = tl.load(do_ptrs, mask=q_mask[:, None], other=0.0)
                    lse_log2 = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0) * _LOG2E
                    delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                    first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                    kt_q = tl.dot(k, tl.trans(q), input_precision=INPUT_PRECISION) * scale_log2
                    valid_t = (
                        (k_offs[:, None] >= first_k[None, :])
                        & (k_offs[:, None] <= q_offs[None, :])
                        & k_mask[:, None]
                        & q_mask[None, :]
                    )
                    if HAS_PAD_MASK:
                        valid_t = valid_t & vk[:, None]
                    p_t = tl.where(valid_t, tl.exp2(kt_q - lse_log2[None, :]), 0.0)
                    if WRITE_DV:
                        dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision=INPUT_PRECISION)
                    if WRITE_DK:
                        dp_t = tl.dot(v, tl.trans(do), input_precision=INPUT_PRECISION)
                        ds_t = tl.where(valid_t, p_t * (dp_t - delta[None, :]), 0.0)
                        dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision=INPUT_PRECISION)
                    q_ptrs += q_step
                    do_ptrs += do_step

        if WRITE_DK:
            if apply_scale != 0:
                dk = dk * scale
            tl.store(
                dK_ptr + b * sdk_b + h_kv * sdk_h + k_offs[:, None].to(tl.int64) * sdk_s + d_offs[None, :],
                dk.to(dK_ptr.dtype.element_ty),
                mask=k_mask[:, None],
            )
        if WRITE_DV:
            tl.store(
                dV_ptr + b * sdv_b + h_kv * sdv_h + k_offs[:, None].to(tl.int64) * sdv_s + d_offs[None, :],
                dv.to(dV_ptr.dtype.element_ty),
                mask=k_mask[:, None],
            )


def _attn_tile_config(dtype: torch.dtype, device: torch.device) -> tuple[int, int, int]:
    """Return ``(block_m, num_warps, num_stages)`` shared across forward and backward so ``B_aligned`` reuses one
    CTA-contiguous layout. On Hopper/Blackwell SM90+, ``BM=BN=64, num_warps=4, num_stages=2`` maps to exact 1-warpgroup
    WGMMA with zero register spills and 2 CTAs/SM overlap."""
    if dtype == torch.float32:
        return (32, 4, 2)
    major, _ = _device_capability(device)
    if major >= 9:
        return (64, 4, 2)
    return (64, 4, 2)


def _materialize_aligned_bias_chunk(
    relative_states: torch.Tensor,
    p_rev_pad: torch.Tensor,
    q_lo: int,
    q_hi: int,
    bm: int,
    e_pad: int,
    input_precision: str,
) -> torch.Tensor:
    """Compute CTA-contiguous ``[B*H_q, num_q_blks, BM, E_pad]`` aligned bias for Q slice ``[q_lo, q_hi)``."""
    b_size, _, h_q, _ = relative_states.shape
    s_chunk = q_hi - q_lo
    num_q_blks = triton.cdiv(s_chunk, bm)
    total_blks = b_size * h_q * num_q_blks
    r_in = relative_states if relative_states.dtype == p_rev_pad.dtype else relative_states.to(p_rev_pad.dtype)
    r_in = _ensure_unit_last_stride(r_in)
    out = torch.empty((b_size * h_q, num_q_blks, bm, e_pad), device=r_in.device, dtype=p_rev_pad.dtype)
    tile_m = 32 if p_rev_pad.dtype == torch.float32 else 64
    tile_n = bm
    _build_aligned_bias_kernel[(triton.cdiv(total_blks, tile_m), bm)](
        r_in,
        p_rev_pad,
        out,
        s_chunk,
        q_lo,
        num_q_blks,
        total_blks,
        r_in.stride(0),
        r_in.stride(1),
        r_in.stride(2),
        H_Q=h_q,
        BM=bm,
        E_PAD=e_pad,
        P_WIDTH=p_rev_pad.shape[1],
        TILE_M=tile_m,
        TILE_N=tile_n,
        INPUT_PRECISION=input_precision,
        num_warps=4,
    )
    return out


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
        has_distant: bool,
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

        bm, num_warps, num_stages = _attn_tile_config(query.dtype, device)
        e_base, e_pad = _aligned_bias_geometry(extent, bm)
        p_rev_pad_log2 = _build_p_rev_pad(proj, e_base, bm, bias_dtype, scale_log2=True)

        out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype)
        lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)
        # 0-byte tag keeps identical saved-tensor metadata across forward and recompute (non-reentrant GC safe)
        # while attaching single-chunk aligned bias during recompute so immediate backward skips re-materializing it.
        recompute_tag = query.new_empty(0, dtype=torch.uint8)

        if b_size > 0 and seq_len > 0:
            has_pad_mask = valid_k is not None
            vk_arg = valid_k if valid_k is not None else first_key
            input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
            bias_precision = "ieee" if bias_dtype == torch.float32 else "tf32"
            q_chunk = _q_chunk_size(b_size, seq_len, h_q, e_pad, p_rev_pad_log2.element_size(), bm)
            scale_log2 = float(scaling) * _LOG2E_F

            for q_lo in range(0, seq_len, q_chunk):
                q_hi = min(q_lo + q_chunk, seq_len)
                s_chunk = q_hi - q_lo
                num_q_blks = triton.cdiv(s_chunk, bm)
                bias_aligned = _materialize_aligned_bias_chunk(
                    relative_states, p_rev_pad_log2, q_lo, q_hi, bm, e_pad, bias_precision
                )
                grid = (num_q_blks, b_size * h_q)
                _rel_attn_fwd_kernel[grid](
                    query,
                    key,
                    value,
                    bias_aligned,
                    sinks_3d,
                    first_key,
                    vk_arg,
                    out,
                    lse,
                    seq_len,
                    s_chunk,
                    q_lo,
                    num_q_blks,
                    scale_log2,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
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
                    BN=bm,
                    E_BASE=e_base,
                    E_PAD=e_pad,
                    HAS_PAD_MASK=has_pad_mask,
                    HAS_DISTANT=has_distant,
                    INPUT_PRECISION=input_precision,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                if q_chunk == seq_len and in_recompute and _has_recompute_bias_headroom(device, bias_aligned.nbytes):
                    recompute_tag._recompute_bias_aligned = bias_aligned

        ctx.save_for_backward(
            query, key, value, relative_states, proj, sinks_3d, out, lse, first_key, last_query, recompute_tag
        )
        ctx.valid_k = valid_k
        ctx.scaling = float(scaling)
        ctx.has_distant = bool(has_distant)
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
            proj,
            sinks_3d,
            out,
            lse,
            first_key,
            last_query,
            recompute_tag,
        ) = ctx.saved_tensors
        cached_bias = getattr(recompute_tag, "_recompute_bias_aligned", None)
        if cached_bias is not None:
            recompute_tag._recompute_bias_aligned = None
        if not (needs_q or needs_k or needs_v or needs_r or needs_p or needs_s):
            return (None,) * 12

        valid_k = ctx.valid_k
        b_size, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        groups = h_q // h_kv
        extent = proj.shape[1]
        device = query.device
        bias_dtype = relative_states.dtype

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
                dp = torch.zeros((REL_BIAS_DIM, extent), device=device, dtype=proj.dtype)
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

        bm, num_warps, num_stages = _attn_tile_config(query.dtype, device)
        e_base, e_pad = _aligned_bias_geometry(extent, bm)
        has_pad_mask = valid_k is not None
        has_distant = ctx.has_distant
        vk_arg = valid_k if valid_k is not None else first_key
        input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
        bias_precision = "ieee" if bias_dtype == torch.float32 else "tf32"
        scale_log2 = ctx.scaling * _LOG2E_F

        q_chunk = _q_chunk_size(b_size, seq_len, h_q, e_pad, relative_states.element_size(), bm)
        multi_chunk = q_chunk < seq_len
        needs_dbias = needs_r or needs_p

        p_rev_pad_log2 = (
            None
            if (not multi_chunk and cached_bias is not None)
            else _build_p_rev_pad(proj, e_base, bm, bias_dtype, scale_log2=True)
        )
        p_rev_pad_unscaled = _build_p_rev_pad(proj, e_base, bm, bias_dtype, scale_log2=False) if needs_r else None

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
        tile_m = 32 if bias_dtype == torch.float32 else 64

        for q_lo in range(0, seq_len, q_chunk):
            q_hi = min(q_lo + q_chunk, seq_len)
            s_chunk = q_hi - q_lo
            num_q_blks = triton.cdiv(s_chunk, bm)
            total_blks = b_size * h_q * num_q_blks
            is_first = q_lo == 0
            is_last = q_hi == seq_len

            if not multi_chunk and cached_bias is not None:
                bias_aligned = cached_bias
                cached_bias = None
            else:
                assert p_rev_pad_log2 is not None
                bias_aligned = _materialize_aligned_bias_chunk(
                    relative_states, p_rev_pad_log2, q_lo, q_hi, bm, e_pad, bias_precision
                )

            if needs_q or needs_dbias:
                dbias_aligned = (
                    torch.empty((b_size * h_q, num_q_blks, bm, e_pad), device=device, dtype=bias_dtype)
                    if needs_dbias
                    else None
                )
                dq_arg = dq_buf if dq_buf is not None else out
                dbias_arg = dbias_aligned if dbias_aligned is not None else bias_aligned
                _rel_attn_bwd_dq_kernel[(num_q_blks, b_size * h_q)](
                    query,
                    key,
                    value,
                    grad_out,
                    lse,
                    delta,
                    bias_aligned,
                    first_key,
                    vk_arg,
                    dq_arg,
                    dbias_arg,
                    seq_len,
                    s_chunk,
                    q_lo,
                    num_q_blks,
                    ctx.scaling,
                    scale_log2,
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
                    dq_arg.stride(0),
                    dq_arg.stride(1),
                    dq_arg.stride(2),
                    H_Q=h_q,
                    G=groups,
                    HEAD_DIM=head_dim,
                    BM=bm,
                    BN=bm,
                    E_BASE=e_base,
                    E_PAD=e_pad,
                    HAS_PAD_MASK=has_pad_mask,
                    HAS_DISTANT=has_distant,
                    WRITE_DQ=needs_q,
                    WRITE_DBIAS=needs_dbias,
                    INPUT_PRECISION=input_precision,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                if dbias_aligned is not None:
                    if needs_r:
                        assert dr is not None and p_rev_pad_unscaled is not None
                        _reduce_aligned_dbias_dr_kernel[(triton.cdiv(total_blks, tile_m), bm)](
                            dbias_aligned,
                            p_rev_pad_unscaled,
                            dr,
                            s_chunk,
                            q_lo,
                            num_q_blks,
                            total_blks,
                            dr.stride(0),
                            dr.stride(1),
                            dr.stride(2),
                            H_Q=h_q,
                            BM=bm,
                            E_PAD=e_pad,
                            P_WIDTH=p_rev_pad_unscaled.shape[1],
                            TILE_M=tile_m,
                            TILE_N=bm,
                            INPUT_PRECISION=bias_precision,
                            num_warps=4,
                        )
                    if needs_p:
                        assert dp_rev_fp32 is not None
                        dp_shifted = torch.empty((bm, REL_BIAS_DIM, e_pad), device=device, dtype=torch.float32)
                        _reduce_aligned_dbias_dp_kernel[(e_pad // bm, bm)](
                            relative_states,
                            dbias_aligned,
                            dp_shifted,
                            s_chunk,
                            q_lo,
                            num_q_blks,
                            total_blks,
                            relative_states.stride(0),
                            relative_states.stride(1),
                            relative_states.stride(2),
                            H_Q=h_q,
                            BM=bm,
                            E_PAD=e_pad,
                            TILE_M=tile_m,
                            TILE_N=bm,
                            INPUT_PRECISION=bias_precision,
                            num_warps=4,
                        )
                        dp_rev_fp32 += _reduce_dp_shifted_to_rev(dp_shifted, e_base, extent)
                        del dp_shifted
                    del dbias_aligned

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
                _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, bm), b_size * h_kv)](
                    query,
                    key,
                    value,
                    grad_out,
                    lse,
                    delta,
                    bias_aligned,
                    first_key,
                    last_query,
                    vk_arg,
                    dk_arg,
                    dv_arg,
                    seq_len,
                    q_lo,
                    q_hi,
                    num_q_blks,
                    ctx.scaling,
                    scale_log2,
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
                    dk_s0,
                    dk_s1,
                    dk_s2,
                    dv_s0,
                    dv_s1,
                    dv_s2,
                    int(not is_first),
                    int(is_last),
                    H_Q=h_q,
                    H_KV=h_kv,
                    G=groups,
                    HEAD_DIM=head_dim,
                    BM=bm,
                    BN=bm,
                    E_BASE=e_base,
                    E_PAD=e_pad,
                    HAS_PAD_MASK=has_pad_mask,
                    HAS_DISTANT=has_distant,
                    WRITE_DK=needs_k,
                    WRITE_DV=needs_v,
                    INPUT_PRECISION=input_precision,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            del bias_aligned

        if multi_chunk:
            if dk_buf is not None:
                dk_buf.copy_(dk_accum)
            if dv_buf is not None:
                dv_buf.copy_(dv_accum)
        if dp_rev_fp32 is not None:
            dp = dp_rev_fp32.flip(-1).to(proj.dtype)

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
    has_distant = sliding_window is None or sliding_window > proj.shape[1]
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
        has_distant,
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
    head_dim, extent)`` across both sliding and full variants on ``device``. Rank-local."""
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in FUSED_REL_ATTN_DTYPES
        or head_dim not in SUPPORTED_REL_ATTN_HEAD_DIMS
        or extent > MAX_REL_EXTENT
    ):
        return
    seq = 128
    for window in (extent, None):
        for has_pad in (False, True):
            q = (
                torch.zeros((1, seq, num_heads, head_dim), device=device, dtype=dtype)
                .transpose(1, 2)
                .requires_grad_(True)
            )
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
            out = inkling2_relative_attention(q, k, v, r, p, s, scaling, attention_mask=mask, sliding_window=window)
            inputs = [q, k, v, r, s] + ([p] if proj_requires_grad else [])
            torch.autograd.grad(out.sum(), inputs)
