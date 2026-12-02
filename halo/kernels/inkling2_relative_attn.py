"""Fused batched Triton FlashAttention-2 with on-the-fly low-rank relative position bias (``d_rel=16``) and online
attention sinks for Inkling 2: eliminates materializing ``[B, H, Q, rel_extent]`` bias logits, accepts strided
``[B, H, Q, D]`` views with zero copies, and runs atomic-free ``dQ``/``dR``/``dK``/``dV`` backward passes."""

from __future__ import annotations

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
_DP_ACCUM_SLOTS = 64
_BOUNDS_CACHE_ATTR = "_inkling2_relative_attn_bounds"


@dataclass(frozen=True)
class RelativePositionBiasFactors:
    """Lightweight carrier for ``relative_states @ proj`` passed from ``RelativePositionBias`` into
    ``inkling2_relative_flex_attention`` so the fused Triton kernel never materializes ``[B, H, Q, rel_extent]``."""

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


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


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
            "E",
            "sq_b",
            "sq_h",
            "sq_s",
            "sk_b",
            "sk_h",
            "sk_s",
            "sv_b",
            "sv_h",
            "sv_s",
            "sr_b",
            "sr_s",
            "sr_h",
            "ss_b",
            "ss_h",
            "ss_s",
            "so_b",
            "so_s",
            "so_h",
            "stride_pr",
        ],
        do_not_specialize_on_alignment=["Q_ptr", "K_ptr", "V_ptr", "R_ptr", "P_rev_ptr", "sinks_ptr", "O_ptr"],
    )
    def _rel_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        R_ptr,
        P_rev_ptr,
        sinks_ptr,
        first_key_ptr,
        valid_k_ptr,
        O_ptr,
        L_ptr,
        S,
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
        sr_b,
        sr_s,
        sr_h,
        ss_b,
        ss_h,
        ss_s,
        so_b,
        so_s,
        so_h,
        stride_pr,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_REL: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Batched FlashAttention-2 forward with online sinks and on-the-fly low-rank relative bias."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q0 = q_blk * BM
        q_offs = q0 + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        r_base = b * sr_b + h * sr_h
        s_base = b * ss_b + h * ss_h
        o_base = b * so_b + h * so_h
        row_seq_base = b * S

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :], mask=q_mask[:, None], other=0.0
        )
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)
        sink_i = tl.load(sinks_ptr + s_base + q_offs.to(tl.int64) * ss_s, mask=q_mask, other=0.0).to(tl.float32)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, S)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        # Online sink initialization: exact identity to appending one logit `sink_i` with value zero.
        m_i = sink_i
        l_i = tl.full((BM,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

        # Distant KV tiles: every pair has distance >= E, so relative bias is identically zero.
        for k0 in range(k_start, near_start, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(tl.where(valid, qk - m_new[:, None], float("-inf")))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
            m_i = m_new

        # Near KV tiles: compute low-rank relative bias from L1-resident reversed `proj` with unit stride along k.
        for k0 in range(near_start, k_end, BN):
            k_offs = k0 + n_offs
            k_mask = k_offs < S
            k = tl.load(
                K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
            rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            for r in tl.static_range(D_REL):
                r_vec = tl.load(R_ptr + r_base + q_offs.to(tl.int64) * sr_s + r, mask=q_mask, other=0.0).to(tl.float32)
                p_rev = tl.load(P_rev_ptr + r * stride_pr + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk += r_vec[:, None] * p_rev
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(tl.where(valid, qk - m_new[:, None], float("-inf")))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :],
                mask=k_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
            m_i = m_new

        lse = m_i + tl.log(l_i)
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
            "so_b",
            "so_s",
            "so_h",
            "sdo_b",
            "sdo_s",
            "sdo_h",
            "ss_b",
            "ss_h",
            "ss_s",
            "sds_b",
            "sds_s",
            "sds_h",
        ],
        do_not_specialize_on_alignment=["O_ptr", "dO_ptr", "sinks_ptr", "d_sink_ptr"],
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
            "E",
            "sq_b",
            "sq_h",
            "sq_s",
            "sk_b",
            "sk_h",
            "sk_s",
            "sv_b",
            "sv_h",
            "sv_s",
            "sdo_b",
            "sdo_s",
            "sdo_h",
            "sr_b",
            "sr_s",
            "sr_h",
            "sdq_b",
            "sdq_s",
            "sdq_h",
            "sdr_b",
            "sdr_s",
            "sdr_h",
            "stride_pr",
            "write_dq",
            "write_dr",
        ],
        do_not_specialize_on_alignment=[
            "Q_ptr",
            "K_ptr",
            "V_ptr",
            "dO_ptr",
            "R_ptr",
            "P_rev_ptr",
            "dQ_ptr",
            "dR_ptr",
        ],
    )
    def _rel_attn_bwd_dq_dr_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        R_ptr,
        P_rev_ptr,
        first_key_ptr,
        valid_k_ptr,
        dQ_ptr,
        dR_ptr,
        dP_rev_ptr,
        S,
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
        sr_b,
        sr_s,
        sr_h,
        sdq_b,
        sdq_s,
        sdq_h,
        sdr_b,
        sdr_s,
        sdr_h,
        stride_pr,
        write_dq,
        write_dr,
        H_Q: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_REL: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        COMPUTE_DP: tl.constexpr,
        DP_SLOTS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free ``dQ`` and ``dR`` backward (plus striped ``dP`` accumulation only when ``COMPUTE_DP``)."""
        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H_Q).to(tl.int64)
        h = (bh % H_Q).to(tl.int64)
        h_kv = h // G

        q0 = q_blk * BM
        q_offs = q0 + tl.arange(0, BM)
        q_mask = q_offs < S
        d_offs = tl.arange(0, HEAD_DIM)
        n_offs = tl.arange(0, BN)
        r_idx = tl.arange(0, D_REL)

        q_base = b * sq_b + h * sq_h
        k_base = b * sk_b + h_kv * sk_h
        v_base = b * sv_b + h_kv * sv_h
        do_base = b * sdo_b + h * sdo_h
        r_base = b * sr_b + h * sr_h
        row_seq_base = b * S
        bh_seq_base = bh.to(tl.int64) * S

        q = tl.load(
            Q_ptr + q_base + q_offs[:, None].to(tl.int64) * sq_s + d_offs[None, :], mask=q_mask[:, None], other=0.0
        )
        do = tl.load(
            dO_ptr + do_base + q_offs[:, None].to(tl.int64) * sdo_s + d_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        lse = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
        delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
        first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

        k_min = tl.min(first_k, axis=0)
        k_start = (k_min // BN) * BN
        k_end = tl.minimum(q0 + BM, S)
        raw_near = tl.maximum(q0 - E + 1, 0)
        near_start = tl.minimum(tl.maximum(k_start, (raw_near // BN) * BN), k_end)

        dq = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
        dr = tl.zeros((BM, D_REL), dtype=tl.float32)

        # Distant KV tiles: zero relative bias and zero contribution to dR / dP.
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
                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                    valid = valid & vk[None, :]
                p = tl.exp(tl.where(valid, qk - lse[:, None], float("-inf")))
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)

        # Near KV tiles: recompute relative bias, accumulate dQ, dR, and optional dP.
        for k0 in range(near_start, k_end, BN):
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
            rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
            bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
            for r in tl.static_range(D_REL):
                r_vec = tl.load(R_ptr + r_base + q_offs.to(tl.int64) * sr_s + r, mask=q_mask, other=0.0).to(tl.float32)
                p_rev = tl.load(P_rev_ptr + r * stride_pr + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                qk += r_vec[:, None] * p_rev
            valid = (
                (k_offs[None, :] >= first_k[:, None])
                & (k_offs[None, :] <= q_offs[:, None])
                & q_mask[:, None]
                & k_mask[None, :]
            )
            if HAS_PAD_MASK:
                vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
                valid = valid & vk[None, :]
            p = tl.exp(tl.where(valid, qk - lse[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = p * (dp - delta[:, None])
            if write_dq != 0:
                dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
            if write_dr != 0:
                for r in tl.static_range(D_REL):
                    p_rev = tl.load(P_rev_ptr + r * stride_pr + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                    dr_r = tl.sum(ds * p_rev, axis=1)
                    dr += tl.where(r_idx[None, :] == r, dr_r[:, None], 0.0)
            if COMPUTE_DP:
                dp_slot_off = ((q_blk + bh) % DP_SLOTS).to(tl.int64) * D_REL * stride_pr
                for r in tl.static_range(D_REL):
                    r_vec = tl.load(R_ptr + r_base + q_offs.to(tl.int64) * sr_s + r, mask=q_mask, other=0.0).to(
                        tl.float32
                    )
                    tl.atomic_add(
                        dP_rev_ptr + dp_slot_off + r * stride_pr + rev_d,
                        ds * r_vec[:, None],
                        mask=bias_mask,
                    )

        if write_dq != 0:
            dq = dq * scale
            tl.store(
                dQ_ptr + b * sdq_b + h * sdq_h + q_offs[:, None].to(tl.int64) * sdq_s + d_offs[None, :],
                dq.to(dQ_ptr.dtype.element_ty),
                mask=q_mask[:, None],
            )
        if write_dr != 0:
            tl.store(
                dR_ptr + b * sdr_b + h * sdr_h + q_offs[:, None].to(tl.int64) * sdr_s + r_idx[None, :],
                dr.to(dR_ptr.dtype.element_ty),
                mask=q_mask[:, None],
            )

    @triton.jit(
        do_not_specialize=[
            "S",
            "E",
            "sq_b",
            "sq_h",
            "sq_s",
            "sk_b",
            "sk_h",
            "sk_s",
            "sv_b",
            "sv_h",
            "sv_s",
            "sdo_b",
            "sdo_s",
            "sdo_h",
            "sr_b",
            "sr_s",
            "sr_h",
            "sdk_b",
            "sdk_s",
            "sdk_h",
            "sdv_b",
            "sdv_s",
            "sdv_h",
            "stride_pr",
            "write_dk",
            "write_dv",
        ],
        do_not_specialize_on_alignment=["Q_ptr", "K_ptr", "V_ptr", "dO_ptr", "R_ptr", "P_rev_ptr", "dK_ptr", "dV_ptr"],
    )
    def _rel_attn_bwd_dk_dv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_ptr,
        L_ptr,
        delta_ptr,
        R_ptr,
        P_rev_ptr,
        first_key_ptr,
        last_query_ptr,
        valid_k_ptr,
        dK_ptr,
        dV_ptr,
        S,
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
        sr_b,
        sr_s,
        sr_h,
        sdk_b,
        sdk_s,
        sdk_h,
        sdv_b,
        sdv_s,
        sdv_h,
        stride_pr,
        write_dk,
        write_dv,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_REL: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Atomic-free bitwise-deterministic ``dK`` and ``dV`` backward reducing across all ``G`` query heads per KV
        head."""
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
            K_ptr + k_base + k_offs[:, None].to(tl.int64) * sk_s + d_offs[None, :], mask=k_mask[:, None], other=0.0
        )
        v = tl.load(
            V_ptr + v_base + k_offs[:, None].to(tl.int64) * sv_s + d_offs[None, :], mask=k_mask[:, None], other=0.0
        )
        if HAS_PAD_MASK:
            vk = tl.load(valid_k_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0) != 0
        else:
            vk = k_mask
        last_q = tl.load(last_query_ptr + row_seq_base + k_offs.to(tl.int64), mask=k_mask, other=0)

        q_start = (k0 // BM) * BM
        q_end = tl.minimum(tl.max(last_q, axis=0) + 1, S)
        near_q_end = tl.minimum(q_end, k0 + BN - 1 + E)
        q_distant_start = q_start + tl.cdiv(tl.maximum(near_q_end - q_start, 0), BM) * BM

        dk = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

        for g in range(0, G):
            h = h_kv * G + g
            bh_seq_base = (b * H_Q + h) * S
            q_base = b * sq_b + h * sq_h
            do_base = b * sdo_b + h * sdo_h
            r_base = b * sr_b + h * sr_h

            # Near Q tiles: distance can fall in [0, E), so include on-the-fly relative bias.
            for q0 in range(q_start, near_q_end, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < S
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
                lse = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                rev_d = (E - 1 - q_offs[:, None]) + k_offs[None, :]
                bias_mask = (rev_d >= 0) & (rev_d < E) & q_mask[:, None] & k_mask[None, :]
                for r in tl.static_range(D_REL):
                    r_vec = tl.load(R_ptr + r_base + q_offs.to(tl.int64) * sr_s + r, mask=q_mask, other=0.0).to(
                        tl.float32
                    )
                    p_rev = tl.load(P_rev_ptr + r * stride_pr + rev_d, mask=bias_mask, other=0.0).to(tl.float32)
                    qk += r_vec[:, None] * p_rev

                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid = valid & vk[None, :]
                p = tl.exp(tl.where(valid, qk - lse[:, None], float("-inf")))
                if write_dv != 0:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                if write_dk != 0:
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

            # Distant Q tiles: every pair has distance >= E, so relative bias is identically zero.
            for q0 in range(q_distant_start, q_end, BM):
                q_offs = q0 + m_offs
                q_mask = q_offs < S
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
                lse = tl.load(L_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                delta = tl.load(delta_ptr + bh_seq_base + q_offs.to(tl.int64), mask=q_mask, other=0.0)
                first_k = tl.load(first_key_ptr + row_seq_base + q_offs.to(tl.int64), mask=q_mask, other=S)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION) * scale
                valid = (
                    (k_offs[None, :] >= first_k[:, None])
                    & (k_offs[None, :] <= q_offs[:, None])
                    & q_mask[:, None]
                    & k_mask[None, :]
                )
                if HAS_PAD_MASK:
                    valid = valid & vk[None, :]
                p = tl.exp(tl.where(valid, qk - lse[:, None], float("-inf")))
                if write_dv != 0:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
                if write_dk != 0:
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    ds = p * (dp - delta[:, None])
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)

        if write_dk != 0:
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


def _tile_config(dtype: torch.dtype, *, backward: bool) -> tuple[int, int, int, int]:
    """``(BM, BN, num_warps, num_stages)`` keeping SMEM < 100 KiB and registers spill-free on SM90/SM100."""
    if dtype == torch.float32:
        return (32, 32, 4, 2)
    if backward:
        return (64, 64, 8, 2)
    return (64, 64, 4, 2)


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
        p_rev = proj.flip(-1).contiguous()

        out = torch.empty((b_size, seq_len, h_q, head_dim), device=device, dtype=query.dtype)
        lse = torch.empty((b_size * h_q, seq_len), device=device, dtype=torch.float32)

        if b_size > 0 and seq_len > 0:
            bm, bn, num_warps, num_stages = _tile_config(query.dtype, backward=False)
            has_pad_mask = valid_k is not None
            vk_arg = valid_k if valid_k is not None else first_key
            input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
            grid = (triton.cdiv(seq_len, bm), b_size * h_q)
            _rel_attn_fwd_kernel[grid](
                query,
                key,
                value,
                relative_states,
                p_rev,
                sinks_3d,
                first_key,
                vk_arg,
                out,
                lse,
                seq_len,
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
                relative_states.stride(0),
                relative_states.stride(1),
                relative_states.stride(2),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                p_rev.stride(0),
                H_Q=h_q,
                G=groups,
                HEAD_DIM=head_dim,
                D_REL=REL_BIAS_DIM,
                BM=bm,
                BN=bn,
                HAS_PAD_MASK=has_pad_mask,
                INPUT_PRECISION=input_precision,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        ctx.save_for_backward(query, key, value, relative_states, p_rev, sinks_3d, out, lse, first_key, last_query)
        ctx.valid_k = valid_k
        ctx.scaling = float(scaling)
        ctx.proj_dtype = proj.dtype
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_q, needs_k, needs_v, needs_r, needs_p, needs_s = ctx.needs_input_grad[:6]
        if not (needs_q or needs_k or needs_v or needs_r or needs_p or needs_s):
            return (None,) * 10

        query, key, value, relative_states, p_rev, sinks_3d, out, lse, first_key, last_query = ctx.saved_tensors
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

        bm, bn, num_warps, num_stages = _tile_config(query.dtype, backward=True)
        has_pad_mask = valid_k is not None
        vk_arg = valid_k if valid_k is not None else first_key
        input_precision = "ieee" if query.dtype == torch.float32 else "tf32"

        if needs_q or needs_r or needs_p:
            dp_rev_buf = (
                torch.zeros((_DP_ACCUM_SLOTS, REL_BIAS_DIM, extent), device=device, dtype=torch.float32)
                if needs_p
                else None
            )
            dq_arg = dq_buf if dq_buf is not None else out
            dr_arg = dr if dr is not None else relative_states
            dp_arg = dp_rev_buf if dp_rev_buf is not None else lse
            _rel_attn_bwd_dq_dr_kernel[(triton.cdiv(seq_len, bm), b_size * h_q)](
                query,
                key,
                value,
                grad_out,
                lse,
                delta,
                relative_states,
                p_rev,
                first_key,
                vk_arg,
                dq_arg,
                dr_arg,
                dp_arg,
                seq_len,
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
                relative_states.stride(0),
                relative_states.stride(1),
                relative_states.stride(2),
                dq_arg.stride(0),
                dq_arg.stride(1),
                dq_arg.stride(2),
                dr_arg.stride(0),
                dr_arg.stride(1),
                dr_arg.stride(2),
                p_rev.stride(0),
                int(needs_q),
                int(needs_r),
                H_Q=h_q,
                G=groups,
                HEAD_DIM=head_dim,
                D_REL=REL_BIAS_DIM,
                BM=bm,
                BN=bn,
                HAS_PAD_MASK=has_pad_mask,
                COMPUTE_DP=needs_p,
                DP_SLOTS=_DP_ACCUM_SLOTS,
                INPUT_PRECISION=input_precision,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            if dp_rev_buf is not None:
                dp = dp_rev_buf.sum(dim=0).flip(-1).to(ctx.proj_dtype)

        if needs_k or needs_v:
            dk_arg = dk_buf if dk_buf is not None else key
            dv_arg = dv_buf if dv_buf is not None else value
            dk_s0, dk_s1, dk_s2 = (
                (dk_buf.stride(0), dk_buf.stride(1), dk_buf.stride(2))
                if dk_buf is not None
                else (key.stride(0), key.stride(2), key.stride(1))
            )
            dv_s0, dv_s1, dv_s2 = (
                (dv_buf.stride(0), dv_buf.stride(1), dv_buf.stride(2))
                if dv_buf is not None
                else (value.stride(0), value.stride(2), value.stride(1))
            )
            _rel_attn_bwd_dk_dv_kernel[(triton.cdiv(seq_len, bn), b_size * h_kv)](
                query,
                key,
                value,
                grad_out,
                lse,
                delta,
                relative_states,
                p_rev,
                first_key,
                last_query,
                vk_arg,
                dk_arg,
                dv_arg,
                seq_len,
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
                relative_states.stride(0),
                relative_states.stride(1),
                relative_states.stride(2),
                dk_s0,
                dk_s1,
                dk_s2,
                dv_s0,
                dv_s1,
                dv_s2,
                p_rev.stride(0),
                int(needs_k),
                int(needs_v),
                H_Q=h_q,
                H_KV=h_kv,
                G=groups,
                HEAD_DIM=head_dim,
                D_REL=REL_BIAS_DIM,
                BM=bm,
                BN=bn,
                HAS_PAD_MASK=has_pad_mask,
                INPUT_PRECISION=input_precision,
                num_warps=num_warps,
                num_stages=num_stages,
            )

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
    valid_k = None if attention_mask is None else attention_mask.bool().to(torch.int8).contiguous()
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
    seq = 64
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
