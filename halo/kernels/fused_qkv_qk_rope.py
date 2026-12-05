"""Single-pass Triton fused ``PackedQKV -> (Q-RMSNorm + Full-RoPE, K-RMSNorm + Full-RoPE, V)`` in contiguous
``[B, S, H, D]`` layout for Qwen3 attention.

Eliminates 3-way QKV split/cat copies, separate Q/K RMSNorm launches, separate RoPE launches, and BHSD/BSHD
transpose round-trips, with a zero-reduction backward fast path when ``q_norm`` / ``k_norm`` weights are frozen
(LoRA) and deterministic two-stage ``partial_dw`` reductions (zero atomics) when trainable (full SFT)."""

from __future__ import annotations

import torch

from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HEAD_DIM = 256
_FWD_ROWS = 4
_BWD_MAX_BLOCKS = 64


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fused_qkv_qk_norm_rope_eager(
    packed_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reference computing ``(q_bshd, k_bshd, v_bshd)`` from contiguous ``packed_qkv [B, S, (Hq+2*Hk)*D]``."""
    bsz, seq_len, _ = packed_qkv.shape
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    q_raw = packed_qkv[..., :q_dim].reshape(bsz, seq_len, num_q_heads, head_dim)
    k_raw = packed_qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, num_kv_heads, head_dim)
    v_bshd = packed_qkv[..., q_dim + kv_dim :].reshape(bsz, seq_len, num_kv_heads, head_dim).contiguous()

    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
        return (normed * w.float()).to(x.dtype)

    q_n = _rms(q_raw, q_weight, q_eps)
    k_n = _rms(k_raw, k_weight, k_eps)

    cos_u = cos.unsqueeze(2)
    sin_u = sin.unsqueeze(2)
    q_rot = (q_n.float() * cos_u.float() + _rotate_half_eager(q_n.float()) * sin_u.float()).to(packed_qkv.dtype)
    k_rot = (k_n.float() * cos_u.float() + _rotate_half_eager(k_n.float()) * sin_u.float()).to(packed_qkv.dtype)
    return q_rot.contiguous(), k_rot.contiguous(), v_bshd


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "cos_stride_b",
            "cos_stride_s",
            "sin_stride_b",
            "sin_stride_s",
            "q_eps",
            "k_eps",
        ]
    )
    def _fused_qkv_qk_norm_rope_fwd_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        n_tokens,
        seq_len,
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        q_eps,
        k_eps,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)

        toks = pid_r * ROWS + tl.arange(0, ROWS).to(tl.int64)
        t_mask = toks < n_tokens
        cols = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
        c_mask = cols < HALF_D
        mask = t_mask[:, None] & c_mask[None, :]
        cols64 = cols.to(tl.int64)
        HALF_ALIGN: tl.constexpr = HALF_D & -HALF_D
        INV_D: tl.constexpr = 1.0 / D

        total_d = (HQ + 2 * HK) * D
        q_dim = HQ * D
        kv_dim = HK * D

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if pid_h < HQ + HK:
            b_idx = toks // seq_len
            s_idx = toks % seq_len
            cos_row = b_idx * cos_stride_b + s_idx * cos_stride_s
            sin_row = b_idx * sin_stride_b + s_idx * sin_stride_s
            c1 = tl.load(cos_ptr + cos_row[:, None] + cols64[None, :], mask=mask, other=1.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_row[:, None] + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)

            if pid_h < HQ:
                src_base = tl.multiple_of(toks * total_d + pid_h * D, HALF_ALIGN)[:, None]
                x1 = tl.load(qkv_ptr + src_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(qkv_ptr + src_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(qw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
                w2 = tl.load(qw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)

                sum_sq = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                mean_sq = sum_sq * INV_D if (D & (D - 1)) == 0 else sum_sq / D
                rstd = tl.rsqrt(mean_sq + q_eps)
                n1 = (x1 * rstd[:, None]) * w1[None, :]
                n2 = (x2 * rstd[:, None]) * w2[None, :]

                o1 = n1 * c1 - n2 * s1
                o2 = n2 * c2 + n1 * s2

                dst_base = tl.multiple_of((toks * HQ + pid_h) * D, HALF_ALIGN)[:, None]
                tl.store(q_out_ptr + dst_base + cols64[None, :], o1.to(q_out_ptr.dtype.element_ty), mask=mask)
                tl.store(q_out_ptr + dst_base + HALF_D + cols64[None, :], o2.to(q_out_ptr.dtype.element_ty), mask=mask)
                tl.store(q_rstd_ptr + toks * HQ + pid_h, rstd, mask=t_mask)
            else:
                ih = pid_h - HQ
                src_base = tl.multiple_of(toks * total_d + q_dim + ih * D, HALF_ALIGN)[:, None]
                x1 = tl.load(qkv_ptr + src_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(qkv_ptr + src_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(kw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
                w2 = tl.load(kw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)

                sum_sq = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                mean_sq = sum_sq * INV_D if (D & (D - 1)) == 0 else sum_sq / D
                rstd = tl.rsqrt(mean_sq + k_eps)
                n1 = (x1 * rstd[:, None]) * w1[None, :]
                n2 = (x2 * rstd[:, None]) * w2[None, :]

                o1 = n1 * c1 - n2 * s1
                o2 = n2 * c2 + n1 * s2

                dst_base = tl.multiple_of((toks * HK + ih) * D, HALF_ALIGN)[:, None]
                tl.store(k_out_ptr + dst_base + cols64[None, :], o1.to(k_out_ptr.dtype.element_ty), mask=mask)
                tl.store(k_out_ptr + dst_base + HALF_D + cols64[None, :], o2.to(k_out_ptr.dtype.element_ty), mask=mask)
                tl.store(k_rstd_ptr + toks * HK + ih, rstd, mask=t_mask)
        else:
            ih = pid_h - HQ - HK
            src_base = tl.multiple_of(toks * total_d + (q_dim + kv_dim) + ih * D, HALF_ALIGN)[:, None]
            dst_base = tl.multiple_of((toks * HK + ih) * D, HALF_ALIGN)[:, None]
            v1 = tl.load(qkv_ptr + src_base + cols64[None, :], mask=mask, other=0.0)
            v2 = tl.load(qkv_ptr + src_base + HALF_D + cols64[None, :], mask=mask, other=0.0)
            tl.store(v_out_ptr + dst_base + cols64[None, :], v1.to(v_out_ptr.dtype.element_ty), mask=mask)
            tl.store(v_out_ptr + dst_base + HALF_D + cols64[None, :], v2.to(v_out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "cos_stride_b",
            "cos_stride_s",
            "sin_stride_b",
            "sin_stride_s",
            "dq_stride_t",
            "dq_stride_h",
            "dk_stride_t",
            "dk_stride_h",
            "dv_stride_t",
            "dv_stride_h",
        ]
    )
    def _fused_qkv_qk_norm_rope_bwd_nodw_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dqkv_out_ptr,
        n_tokens,
        seq_len,
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        dq_stride_t,
        dq_stride_h,
        dk_stride_t,
        dk_stride_h,
        dv_stride_t,
        dv_stride_h,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
        GRAD_ALIGN: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """High-parallelism LoRA backward (frozen ``q_norm`` / ``k_norm`` weights): fuses inverse RoPE, Q/K RMSNorm
        backward, and QKV merge straight into contiguous ``d_packed_qkv`` in one HBM pass."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)

        toks = pid_r * ROWS + tl.arange(0, ROWS).to(tl.int64)
        t_mask = toks < n_tokens
        cols = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
        c_mask = cols < HALF_D
        mask = t_mask[:, None] & c_mask[None, :]
        cols64 = cols.to(tl.int64)
        HALF_ALIGN: tl.constexpr = HALF_D & -HALF_D
        INV_D: tl.constexpr = 1.0 / D

        total_d = (HQ + 2 * HK) * D
        q_dim = HQ * D
        kv_dim = HK * D

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if pid_h < HQ:
            dst_base = tl.multiple_of(toks * total_d + pid_h * D, HALF_ALIGN)[:, None]
            if HAS_DQ:
                b_idx = toks // seq_len
                s_idx = toks % seq_len
                cos_row = b_idx * cos_stride_b + s_idx * cos_stride_s
                sin_row = b_idx * sin_stride_b + s_idx * sin_stride_s
                c1 = tl.load(cos_ptr + cos_row[:, None] + cols64[None, :], mask=mask, other=1.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=1.0).to(
                    tl.float32
                )
                s1 = tl.load(sin_ptr + sin_row[:, None] + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )

                dq_row = toks * dq_stride_t + pid_h * dq_stride_h
                if GRAD_ALIGN > 1:
                    dq_row = tl.multiple_of(dq_row, GRAD_ALIGN)
                dq_base = dq_row[:, None]
                do1 = tl.load(dq_ptr + dq_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                do2 = tl.load(dq_ptr + dq_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                dn1 = do1 * c1 + do2 * s2
                dn2 = do2 * c2 - do1 * s1

                x1 = tl.load(qkv_ptr + dst_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(qkv_ptr + dst_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(qw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
                w2 = tl.load(qw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                rstd = tl.load(q_rstd_ptr + toks * HQ + pid_h, mask=t_mask, other=0.0).to(tl.float32)

                xh1 = x1 * rstd[:, None]
                xh2 = x2 * rstd[:, None]
                m1 = dn1 * w1[None, :]
                m2 = dn2 * w2[None, :]
                dot_sum = tl.sum(m1 * xh1, axis=1) + tl.sum(m2 * xh2, axis=1)
                dot = dot_sum * INV_D if (D & (D - 1)) == 0 else dot_sum / D
                dx1 = rstd[:, None] * (m1 - xh1 * dot[:, None])
                dx2 = rstd[:, None] * (m2 - xh2 * dot[:, None])
            else:
                dx1 = tl.zeros((ROWS, BLOCK_H), dtype=tl.float32)
                dx2 = tl.zeros((ROWS, BLOCK_H), dtype=tl.float32)

            tl.store(dqkv_out_ptr + dst_base + cols64[None, :], dx1.to(dqkv_out_ptr.dtype.element_ty), mask=mask)
            tl.store(
                dqkv_out_ptr + dst_base + HALF_D + cols64[None, :], dx2.to(dqkv_out_ptr.dtype.element_ty), mask=mask
            )
        elif pid_h < HQ + HK:
            ih = pid_h - HQ
            dst_base = tl.multiple_of(toks * total_d + q_dim + ih * D, HALF_ALIGN)[:, None]
            if HAS_DK:
                b_idx = toks // seq_len
                s_idx = toks % seq_len
                cos_row = b_idx * cos_stride_b + s_idx * cos_stride_s
                sin_row = b_idx * sin_stride_b + s_idx * sin_stride_s
                c1 = tl.load(cos_ptr + cos_row[:, None] + cols64[None, :], mask=mask, other=1.0).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=1.0).to(
                    tl.float32
                )
                s1 = tl.load(sin_ptr + sin_row[:, None] + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_row[:, None] + HALF_D + cols64[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )

                dk_row = toks * dk_stride_t + ih * dk_stride_h
                if GRAD_ALIGN > 1:
                    dk_row = tl.multiple_of(dk_row, GRAD_ALIGN)
                dk_base = dk_row[:, None]
                do1 = tl.load(dk_ptr + dk_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                do2 = tl.load(dk_ptr + dk_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                dn1 = do1 * c1 + do2 * s2
                dn2 = do2 * c2 - do1 * s1

                x1 = tl.load(qkv_ptr + dst_base + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(qkv_ptr + dst_base + HALF_D + cols64[None, :], mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(kw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
                w2 = tl.load(kw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                rstd = tl.load(k_rstd_ptr + toks * HK + ih, mask=t_mask, other=0.0).to(tl.float32)

                xh1 = x1 * rstd[:, None]
                xh2 = x2 * rstd[:, None]
                m1 = dn1 * w1[None, :]
                m2 = dn2 * w2[None, :]
                dot_sum = tl.sum(m1 * xh1, axis=1) + tl.sum(m2 * xh2, axis=1)
                dot = dot_sum * INV_D if (D & (D - 1)) == 0 else dot_sum / D
                dx1 = rstd[:, None] * (m1 - xh1 * dot[:, None])
                dx2 = rstd[:, None] * (m2 - xh2 * dot[:, None])
            else:
                dx1 = tl.zeros((ROWS, BLOCK_H), dtype=tl.float32)
                dx2 = tl.zeros((ROWS, BLOCK_H), dtype=tl.float32)

            tl.store(dqkv_out_ptr + dst_base + cols64[None, :], dx1.to(dqkv_out_ptr.dtype.element_ty), mask=mask)
            tl.store(
                dqkv_out_ptr + dst_base + HALF_D + cols64[None, :], dx2.to(dqkv_out_ptr.dtype.element_ty), mask=mask
            )
        else:
            ih = pid_h - HQ - HK
            dst_base = tl.multiple_of(toks * total_d + (q_dim + kv_dim) + ih * D, HALF_ALIGN)[:, None]
            if HAS_DV:
                dv_row = toks * dv_stride_t + ih * dv_stride_h
                if GRAD_ALIGN > 1:
                    dv_row = tl.multiple_of(dv_row, GRAD_ALIGN)
                dv_base = dv_row[:, None]
                v1 = tl.load(dv_ptr + dv_base + cols64[None, :], mask=mask, other=0.0)
                v2 = tl.load(dv_ptr + dv_base + HALF_D + cols64[None, :], mask=mask, other=0.0)
                tl.store(dqkv_out_ptr + dst_base + cols64[None, :], v1.to(dqkv_out_ptr.dtype.element_ty), mask=mask)
                tl.store(
                    dqkv_out_ptr + dst_base + HALF_D + cols64[None, :], v2.to(dqkv_out_ptr.dtype.element_ty), mask=mask
                )
            else:
                z = tl.zeros((ROWS, BLOCK_H), dtype=dqkv_out_ptr.dtype.element_ty)
                tl.store(dqkv_out_ptr + dst_base + cols64[None, :], z, mask=mask)
                tl.store(dqkv_out_ptr + dst_base + HALF_D + cols64[None, :], z, mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "seq_len",
            "num_blocks",
            "cos_stride_b",
            "cos_stride_s",
            "sin_stride_b",
            "sin_stride_s",
            "dq_stride_t",
            "dq_stride_h",
            "dk_stride_t",
            "dk_stride_h",
            "dv_stride_t",
            "dv_stride_h",
        ]
    )
    def _fused_qkv_qk_norm_rope_bwd_dw_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dqkv_out_ptr,
        partial_dqw_ptr,
        partial_dkw_ptr,
        n_tokens,
        seq_len,
        num_blocks,
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        dq_stride_t,
        dq_stride_h,
        dk_stride_t,
        dk_stride_h,
        dv_stride_t,
        dv_stride_h,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
        COMPUTE_DQKV: tl.constexpr,
        COMPUTE_DQW: tl.constexpr,
        COMPUTE_DKW: tl.constexpr,
        GRAD_ALIGN: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Full-SFT persistent backward accumulating deterministic per-(block, head) ``q_norm`` / ``k_norm`` weight
        gradients without atomics while writing ``d_packed_qkv`` in the same pass."""
        pid_r = tl.program_id(0)
        pid_r64 = pid_r.to(tl.int64)
        zero64 = pid_r64 - pid_r64
        pid_h = tl.program_id(1).to(tl.int64)

        cols = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
        c_mask = cols < HALF_D
        cols64 = cols.to(tl.int64)
        HALF_ALIGN: tl.constexpr = HALF_D & -HALF_D
        INV_D: tl.constexpr = 1.0 / D

        total_d = (HQ + 2 * HK) * D
        q_dim = HQ * D
        kv_dim = HK * D

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if pid_h < HQ:
            w1 = tl.load(qw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(qw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
            dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)

            for tok in range(pid_r, n_tokens, num_blocks):
                tok64 = zero64 + tok
                dst_base = tl.multiple_of(tok64 * total_d + pid_h * D, HALF_ALIGN)
                if HAS_DQ:
                    b_idx = tok64 // seq_len
                    s_idx = tok64 % seq_len
                    cos_row = b_idx * cos_stride_b + s_idx * cos_stride_s
                    sin_row = b_idx * sin_stride_b + s_idx * sin_stride_s
                    c1 = tl.load(cos_ptr + cos_row + cols64, mask=c_mask, other=1.0).to(tl.float32)
                    c2 = tl.load(cos_ptr + cos_row + HALF_D + cols64, mask=c_mask, other=1.0).to(tl.float32)
                    s1 = tl.load(sin_ptr + sin_row + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    s2 = tl.load(sin_ptr + sin_row + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)

                    dq_base = tok64 * dq_stride_t + pid_h * dq_stride_h
                    if GRAD_ALIGN > 1:
                        dq_base = tl.multiple_of(dq_base, GRAD_ALIGN)
                    do1 = tl.load(dq_ptr + dq_base + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    do2 = tl.load(dq_ptr + dq_base + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    dn1 = do1 * c1 + do2 * s2
                    dn2 = do2 * c2 - do1 * s1

                    x1 = tl.load(qkv_ptr + dst_base + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    x2 = tl.load(qkv_ptr + dst_base + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    rstd = tl.load(q_rstd_ptr + tok64 * HQ + pid_h).to(tl.float32)
                    xh1 = x1 * rstd
                    xh2 = x2 * rstd
                    if COMPUTE_DQW:
                        dw1 += dn1 * xh1
                        dw2 += dn2 * xh2
                    if COMPUTE_DQKV:
                        m1 = dn1 * w1
                        m2 = dn2 * w2
                        dot_sum = tl.sum(m1 * xh1, axis=0) + tl.sum(m2 * xh2, axis=0)
                        dot = dot_sum * INV_D if (D & (D - 1)) == 0 else dot_sum / D
                        dx1 = rstd * (m1 - xh1 * dot)
                        dx2 = rstd * (m2 - xh2 * dot)
                        tl.store(dqkv_out_ptr + dst_base + cols64, dx1.to(dqkv_out_ptr.dtype.element_ty), mask=c_mask)
                        tl.store(
                            dqkv_out_ptr + dst_base + HALF_D + cols64,
                            dx2.to(dqkv_out_ptr.dtype.element_ty),
                            mask=c_mask,
                        )
                elif COMPUTE_DQKV:
                    z = tl.zeros((BLOCK_H,), dtype=dqkv_out_ptr.dtype.element_ty)
                    tl.store(dqkv_out_ptr + dst_base + cols64, z, mask=c_mask)
                    tl.store(dqkv_out_ptr + dst_base + HALF_D + cols64, z, mask=c_mask)

            if COMPUTE_DQW:
                out_row = tl.multiple_of((pid_r64 * HQ + pid_h) * D, HALF_ALIGN)
                tl.store(partial_dqw_ptr + out_row + cols64, dw1, mask=c_mask)
                tl.store(partial_dqw_ptr + out_row + HALF_D + cols64, dw2, mask=c_mask)
        elif pid_h < HQ + HK:
            ih = pid_h - HQ
            w1 = tl.load(kw_ptr + cols64, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(kw_ptr + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
            dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)

            for tok in range(pid_r, n_tokens, num_blocks):
                tok64 = zero64 + tok
                dst_base = tl.multiple_of(tok64 * total_d + q_dim + ih * D, HALF_ALIGN)
                if HAS_DK:
                    b_idx = tok64 // seq_len
                    s_idx = tok64 % seq_len
                    cos_row = b_idx * cos_stride_b + s_idx * cos_stride_s
                    sin_row = b_idx * sin_stride_b + s_idx * sin_stride_s
                    c1 = tl.load(cos_ptr + cos_row + cols64, mask=c_mask, other=1.0).to(tl.float32)
                    c2 = tl.load(cos_ptr + cos_row + HALF_D + cols64, mask=c_mask, other=1.0).to(tl.float32)
                    s1 = tl.load(sin_ptr + sin_row + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    s2 = tl.load(sin_ptr + sin_row + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)

                    dk_base = tok64 * dk_stride_t + ih * dk_stride_h
                    if GRAD_ALIGN > 1:
                        dk_base = tl.multiple_of(dk_base, GRAD_ALIGN)
                    do1 = tl.load(dk_ptr + dk_base + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    do2 = tl.load(dk_ptr + dk_base + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    dn1 = do1 * c1 + do2 * s2
                    dn2 = do2 * c2 - do1 * s1

                    x1 = tl.load(qkv_ptr + dst_base + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    x2 = tl.load(qkv_ptr + dst_base + HALF_D + cols64, mask=c_mask, other=0.0).to(tl.float32)
                    rstd = tl.load(k_rstd_ptr + tok64 * HK + ih).to(tl.float32)
                    xh1 = x1 * rstd
                    xh2 = x2 * rstd
                    if COMPUTE_DKW:
                        dw1 += dn1 * xh1
                        dw2 += dn2 * xh2
                    if COMPUTE_DQKV:
                        m1 = dn1 * w1
                        m2 = dn2 * w2
                        dot_sum = tl.sum(m1 * xh1, axis=0) + tl.sum(m2 * xh2, axis=0)
                        dot = dot_sum * INV_D if (D & (D - 1)) == 0 else dot_sum / D
                        dx1 = rstd * (m1 - xh1 * dot)
                        dx2 = rstd * (m2 - xh2 * dot)
                        tl.store(dqkv_out_ptr + dst_base + cols64, dx1.to(dqkv_out_ptr.dtype.element_ty), mask=c_mask)
                        tl.store(
                            dqkv_out_ptr + dst_base + HALF_D + cols64,
                            dx2.to(dqkv_out_ptr.dtype.element_ty),
                            mask=c_mask,
                        )
                elif COMPUTE_DQKV:
                    z = tl.zeros((BLOCK_H,), dtype=dqkv_out_ptr.dtype.element_ty)
                    tl.store(dqkv_out_ptr + dst_base + cols64, z, mask=c_mask)
                    tl.store(dqkv_out_ptr + dst_base + HALF_D + cols64, z, mask=c_mask)

            if COMPUTE_DKW:
                out_row = tl.multiple_of((pid_r64 * HK + ih) * D, HALF_ALIGN)
                tl.store(partial_dkw_ptr + out_row + cols64, dw1, mask=c_mask)
                tl.store(partial_dkw_ptr + out_row + HALF_D + cols64, dw2, mask=c_mask)
        elif COMPUTE_DQKV:
            ih = pid_h - HQ - HK
            for tok in range(pid_r, n_tokens, num_blocks):
                tok64 = zero64 + tok
                dst_base = tl.multiple_of(tok64 * total_d + (q_dim + kv_dim) + ih * D, HALF_ALIGN)
                if HAS_DV:
                    dv_base = tok64 * dv_stride_t + ih * dv_stride_h
                    if GRAD_ALIGN > 1:
                        dv_base = tl.multiple_of(dv_base, GRAD_ALIGN)
                    v1 = tl.load(dv_ptr + dv_base + cols64, mask=c_mask, other=0.0)
                    v2 = tl.load(dv_ptr + dv_base + HALF_D + cols64, mask=c_mask, other=0.0)
                    tl.store(dqkv_out_ptr + dst_base + cols64, v1.to(dqkv_out_ptr.dtype.element_ty), mask=c_mask)
                    tl.store(
                        dqkv_out_ptr + dst_base + HALF_D + cols64, v2.to(dqkv_out_ptr.dtype.element_ty), mask=c_mask
                    )
                else:
                    z = tl.zeros((BLOCK_H,), dtype=dqkv_out_ptr.dtype.element_ty)
                    tl.store(dqkv_out_ptr + dst_base + cols64, z, mask=c_mask)
                    tl.store(dqkv_out_ptr + dst_base + HALF_D + cols64, z, mask=c_mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _bshd_grad_strides(
    grad: torch.Tensor | None, bsz: int, seq_len: int, heads: int, head_dim: int
) -> tuple[torch.Tensor | None, int, int]:
    """Ensure ``grad`` has contiguous trailing ``head_dim`` and uniform token stride (accepts contiguous BSHD or
    transposed BHSD without copying whenever possible)."""
    if grad is None:
        return None, 0, 0
    if (
        grad.ndim == 4
        and grad.shape == (bsz, seq_len, heads, head_dim)
        and grad.stride(3) == 1
        and (bsz == 1 or grad.stride(0) == seq_len * grad.stride(1))
    ):
        return grad, grad.stride(1), grad.stride(2)
    g_c = grad.contiguous()
    return g_c, g_c.stride(1), g_c.stride(2)


def _supports_triton_fused_qkv_qk_rope(
    packed_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    if triton is None or not packed_qkv.is_cuda or packed_qkv.ndim != 3:
        return False
    if (
        not q_weight.is_cuda
        or not k_weight.is_cuda
        or not cos.is_cuda
        or not sin.is_cuda
        or q_weight.device != packed_qkv.device
        or k_weight.device != packed_qkv.device
        or cos.device != packed_qkv.device
        or sin.device != packed_qkv.device
    ):
        return False
    if head_dim <= 0 or head_dim % 2 != 0 or head_dim > _MAX_HEAD_DIM:
        return False
    if num_q_heads <= 0 or num_kv_heads <= 0:
        return False
    if packed_qkv.shape[-1] != (num_q_heads + 2 * num_kv_heads) * head_dim:
        return False
    if q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        return False
    bsz, seq_len, _ = packed_qkv.shape
    if (
        cos.ndim != 3
        or sin.ndim != 3
        or cos.shape != sin.shape
        or cos.shape[0] not in (1, bsz)
        or cos.shape[1] != seq_len
        or cos.shape[2] != head_dim
    ):
        return False
    if (
        packed_qkv.dtype not in _SUPPORTED_DTYPES
        or q_weight.dtype not in _SUPPORTED_DTYPES
        or k_weight.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    return not (
        hasattr(packed_qkv, "_local_tensor")
        or hasattr(q_weight, "_local_tensor")
        or hasattr(k_weight, "_local_tensor")
    )


class _FusedQkvQkNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        packed_qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_eps: float,
        k_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        qkv_c = packed_qkv if packed_qkv.is_contiguous() else packed_qkv.contiguous()
        qw_c = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
        kw_c = k_weight if k_weight.is_contiguous() else k_weight.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()

        bsz, seq_len, _ = qkv_c.shape
        n_tokens = bsz * seq_len
        device = qkv_c.device
        dtype = qkv_c.dtype

        q_out = torch.empty((bsz, seq_len, num_q_heads, head_dim), device=device, dtype=dtype)
        k_out = torch.empty((bsz, seq_len, num_kv_heads, head_dim), device=device, dtype=dtype)
        v_out = torch.empty((bsz, seq_len, num_kv_heads, head_dim), device=device, dtype=dtype)
        q_rstd = torch.empty((bsz, seq_len, num_q_heads), device=device, dtype=torch.float32)
        k_rstd = torch.empty((bsz, seq_len, num_kv_heads), device=device, dtype=torch.float32)

        cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        cos_ss = cos_c.stride(1)
        sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        sin_ss = sin_c.stride(1)

        half_d = head_dim // 2
        block_h = max(triton.next_power_of_2(half_d), 16)
        num_warps = 4 if block_h <= 128 else 8

        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, _FWD_ROWS), num_q_heads + 2 * num_kv_heads)
            use_pdl = triton_pdl_enabled(device)
            _fused_qkv_qk_norm_rope_fwd_kernel[grid](
                qkv_c,
                qw_c,
                kw_c,
                cos_c,
                sin_c,
                q_out,
                k_out,
                v_out,
                q_rstd,
                k_rstd,
                n_tokens,
                seq_len,
                cos_sb,
                cos_ss,
                sin_sb,
                sin_ss,
                float(q_eps),
                float(k_eps),
                HQ=num_q_heads,
                HK=num_kv_heads,
                D=head_dim,
                HALF_D=half_d,
                BLOCK_H=block_h,
                ROWS=_FWD_ROWS,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )

        ctx.save_for_backward(qkv_c, qw_c, kw_c, cos_c, sin_c, q_rstd, k_rstd)
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        ctx.num_q_heads = num_q_heads
        ctx.num_kv_heads = num_kv_heads
        ctx.head_dim = head_dim
        ctx.cos_sb = cos_sb
        ctx.cos_ss = cos_ss
        ctx.sin_sb = sin_sb
        ctx.sin_ss = sin_ss
        ctx.qw_dtype = q_weight.dtype
        ctx.kw_dtype = k_weight.dtype
        return q_out, k_out, v_out

    @staticmethod
    def backward(
        ctx,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
        grad_v: torch.Tensor | None,
    ):
        qkv_c, qw_c, kw_c, cos_c, sin_c, q_rstd, k_rstd = ctx.saved_tensors
        need_dqkv, need_dqw, need_dkw = ctx.needs_input_grad[:3]
        bsz = ctx.bsz
        seq_len = ctx.seq_len
        n_tokens = bsz * seq_len
        hq = ctx.num_q_heads
        hk = ctx.num_kv_heads
        head_dim = ctx.head_dim

        if (
            (grad_q is None and grad_k is None and grad_v is None)
            or not (need_dqkv or need_dqw or need_dkw)
            or n_tokens == 0
        ):
            z_qkv = torch.zeros_like(qkv_c) if (need_dqkv and n_tokens == 0) else None
            z_qw = torch.zeros_like(qw_c, dtype=ctx.qw_dtype) if (need_dqw and n_tokens == 0) else None
            z_kw = torch.zeros_like(kw_c, dtype=ctx.kw_dtype) if (need_dkw and n_tokens == 0) else None
            return z_qkv, z_qw, z_kw, None, None, None, None, None, None, None

        dq_v, dq_st, dq_sh = _bshd_grad_strides(grad_q, bsz, seq_len, hq, head_dim)
        dk_v, dk_st, dk_sh = _bshd_grad_strides(grad_k, bsz, seq_len, hk, head_dim)
        dv_v, dv_st, dv_sh = _bshd_grad_strides(grad_v, bsz, seq_len, hk, head_dim)
        has_dq = dq_v is not None
        has_dk = dk_v is not None
        has_dv = dv_v is not None

        dqkv_out = torch.empty_like(qkv_c) if need_dqkv else qkv_c
        half_d = head_dim // 2
        half_align = half_d & -half_d
        grad_align = (
            half_align
            if all(
                (stride % half_align == 0)
                for present, st, sh in ((has_dq, dq_st, dq_sh), (has_dk, dk_st, dk_sh), (has_dv, dv_st, dv_sh))
                if present
                for stride in (st, sh)
            )
            else 1
        )
        block_h = max(triton.next_power_of_2(half_d), 16)
        num_warps = 4 if block_h <= 128 else 8

        out_dqw: torch.Tensor | None = None
        out_dkw: torch.Tensor | None = None

        use_pdl = triton_pdl_enabled(qkv_c.device)
        if not (need_dqw or need_dkw):
            grid = (triton.cdiv(n_tokens, _FWD_ROWS), hq + 2 * hk)
            _fused_qkv_qk_norm_rope_bwd_nodw_kernel[grid](
                qkv_c,
                qw_c,
                kw_c,
                cos_c,
                sin_c,
                q_rstd,
                k_rstd,
                dq_v if has_dq else qkv_c,
                dk_v if has_dk else qkv_c,
                dv_v if has_dv else qkv_c,
                dqkv_out,
                n_tokens,
                seq_len,
                ctx.cos_sb,
                ctx.cos_ss,
                ctx.sin_sb,
                ctx.sin_ss,
                dq_st,
                dq_sh,
                dk_st,
                dk_sh,
                dv_st,
                dv_sh,
                HQ=hq,
                HK=hk,
                D=head_dim,
                HALF_D=half_d,
                BLOCK_H=block_h,
                ROWS=_FWD_ROWS,
                HAS_DQ=has_dq,
                HAS_DK=has_dk,
                HAS_DV=has_dv,
                GRAD_ALIGN=grad_align,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
        else:
            num_blocks = min(n_tokens, _BWD_MAX_BLOCKS)
            partial_dqw = (
                torch.empty((num_blocks * hq, head_dim), device=qw_c.device, dtype=torch.float32)
                if (need_dqw and has_dq)
                else q_rstd
            )
            partial_dkw = (
                torch.empty((num_blocks * hk, head_dim), device=kw_c.device, dtype=torch.float32)
                if (need_dkw and has_dk)
                else k_rstd
            )
            _fused_qkv_qk_norm_rope_bwd_dw_kernel[(num_blocks, hq + 2 * hk)](
                qkv_c,
                qw_c,
                kw_c,
                cos_c,
                sin_c,
                q_rstd,
                k_rstd,
                dq_v if has_dq else qkv_c,
                dk_v if has_dk else qkv_c,
                dv_v if has_dv else qkv_c,
                dqkv_out,
                partial_dqw,
                partial_dkw,
                n_tokens,
                seq_len,
                num_blocks,
                ctx.cos_sb,
                ctx.cos_ss,
                ctx.sin_sb,
                ctx.sin_ss,
                dq_st,
                dq_sh,
                dk_st,
                dk_sh,
                dv_st,
                dv_sh,
                HQ=hq,
                HK=hk,
                D=head_dim,
                HALF_D=half_d,
                BLOCK_H=block_h,
                HAS_DQ=has_dq,
                HAS_DK=has_dk,
                HAS_DV=has_dv,
                COMPUTE_DQKV=need_dqkv,
                COMPUTE_DQW=bool(need_dqw and has_dq),
                COMPUTE_DKW=bool(need_dkw and has_dk),
                GRAD_ALIGN=grad_align,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                **pdl_launch_kwargs(use_pdl),
            )
            if need_dqw:
                out_dqw = (
                    partial_dqw.sum(dim=0).to(ctx.qw_dtype) if has_dq else torch.zeros_like(qw_c, dtype=ctx.qw_dtype)
                )
            if need_dkw:
                out_dkw = (
                    partial_dkw.sum(dim=0).to(ctx.kw_dtype) if has_dk else torch.zeros_like(kw_c, dtype=ctx.kw_dtype)
                )

        return (
            dqkv_out if need_dqkv else None,
            out_dqw,
            out_dkw,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_qkv_qk_norm_rope(
    packed_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``packed_qkv [B, S, (Hq+2*Hk)*D] -> (q_bshd, k_bshd, v_bshd)`` applying Q/K RMSNorm and full RoPE in a
    single Triton pass on CUDA, with exact eager fallback off CUDA."""
    if _supports_triton_fused_qkv_qk_rope(
        packed_qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    ):
        return _FusedQkvQkNormRopeFunction.apply(
            packed_qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            float(q_eps),
            float(k_eps),
        )
    return fused_qkv_qk_norm_rope_eager(
        packed_qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_eps=q_eps,
        k_eps=k_eps,
    )


def fused_qkv_qk_norm_rope_triton(
    packed_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke the Triton fused QKV+QK-Norm+RoPE autograd function directly (for interpreted/CUDA testing)."""
    return _FusedQkvQkNormRopeFunction.apply(
        packed_qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        float(q_eps),
        float(k_eps),
    )


def warm_fused_qkv_qk_norm_rope_kernels(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    w_dtype: torch.dtype,
    device: torch.device,
    *,
    weight_requires_grad: bool = True,
) -> None:
    """Rank-local startup warmup compiling the fused QKV+QK-Norm+RoPE forward and backward kernels."""
    if (
        triton is None
        or device.type != "cuda"
        or dtype not in _SUPPORTED_DTYPES
        or w_dtype not in _SUPPORTED_DTYPES
        or head_dim <= 0
        or head_dim % 2 != 0
        or head_dim > _MAX_HEAD_DIM
    ):
        return
    with torch.enable_grad():
        total_d = (num_q_heads + 2 * num_kv_heads) * head_dim
        qkv = torch.zeros((1, 8, total_d), device=device, dtype=dtype, requires_grad=True)
        qw = torch.ones((head_dim,), device=device, dtype=w_dtype, requires_grad=weight_requires_grad)
        kw = torch.ones((head_dim,), device=device, dtype=w_dtype, requires_grad=weight_requires_grad)
        cos = torch.ones((1, 8, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 8, head_dim), device=device, dtype=dtype)
        q, k, v = fused_qkv_qk_norm_rope(
            qkv,
            qw,
            kw,
            cos,
            sin,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        (q.sum() + k.sum() + v.sum()).backward()
