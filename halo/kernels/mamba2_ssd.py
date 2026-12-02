"""Deterministic Triton Mamba-2 SSD kernels with native per-document isolation via ``seq_idx``. Forward runs
segmented chunk cumsum, chunk-state contraction, linear state passing and tiled causal scan; backward computes exact
adjoints with zero atomics and zero cross-document precision leakage."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_MIN_EXTENT = 16
_MAX_CHUNK_SIZE = 256
_MAX_HEAD_DIM = 128
_MAX_DSTATE = 128
_STATE_PASS_BLOCK_PN = 256

_MULTI_DOC_CACHE_ERROR = (
    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
    "training rows, which take none."
)


def mamba2_ssd_enabled() -> bool:
    """Whether the BF16 Triton Mamba-2 SSD path is enabled (default on; ``HALO_MAMBA2_SSD_KERNEL=0`` disables)."""
    return env_flag("HALO_MAMBA2_SSD_KERNEL", True)


def mamba2_ssd_triton_available() -> bool:
    """Whether Triton is importable in this runtime."""
    return triton is not None and tl is not None


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def _dot_tile_config(device: torch.device, chunk_size: int, p_pad: int) -> tuple[int, int, int]:
    """Return ``(num_stages, block_m_scan, block_p)``. On Hopper (SM90) and earlier, capping M <= 32 keeps every
    ``tl.dot`` on synchronous MMAv2 (avoiding Triton 3.6 Hopper WGMMA async-proxy hazards) while Blackwell (SM100+)
    uses full 64-row tiles and 2 pipeline stages."""
    if torch.cuda.get_device_capability(device)[0] >= 10:
        return 2, min(64, _next_pow2(chunk_size)), min(64, p_pad)
    return 1, min(32, _next_pow2(chunk_size)), min(32, p_pad)


def _bwd_bc_tile_config(device: torch.device, chunk_size: int, n_pad: int) -> tuple[int, int, int, int]:
    """Return ``(num_stages, block_m, block_k, block_n)`` for ``dC``/``dB`` backward kernels. Capping ``BLOCK_M <= 32``
    keeps synchronous MMAv2 (zero WGMMA) on Hopper while ``BLOCK_N <= 64`` halves ``N``-axis register accumulators so
    SM90+ can run 2-stage HBM pipelining with zero register spills."""
    block_m = min(32, _next_pow2(chunk_size))
    block_k = min(64, _next_pow2(chunk_size))
    block_n = min(64, n_pad)
    stages = 2 if torch.cuda.get_device_capability(device)[0] >= 9 else 1
    return stages, block_m, block_k, block_n


def _ensure_last_contig(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _dt_clamp_flags(dt_softplus: bool, dt_limit: tuple[float, float]) -> tuple[bool, bool, float, float]:
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    has_dt_min = (dt_min > 0.0) if dt_softplus else math.isfinite(dt_min)
    has_dt_max = math.isfinite(dt_max)
    return has_dt_min, has_dt_max, (dt_min if has_dt_min else 0.0), (dt_max if has_dt_max else 0.0)


def _check_multi_doc_cache_refusal(
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    return_final_states: bool,
) -> None:
    if (
        seq_idx is not None
        and (initial_states is not None or return_final_states)
        and seq_idx.shape[1] > 1
        and bool((seq_idx[:, 1:] != seq_idx[:, :-1]).any())
    ):
        raise ValueError(_MULTI_DOC_CACHE_ERROR)


def mamba2_ssd_supported(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    *,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> bool:
    """Whether ``mamba2_ssd`` takes the BF16 CUDA Triton path for this call (zero D2H syncs)."""
    if not mamba2_ssd_enabled() or not mamba2_ssd_triton_available():
        return False
    if initial_states is not None or return_final_states:
        return False
    tensors = [hidden_states, dt, A, B, C]
    for opt in (D, dt_bias, seq_idx):
        if opt is not None:
            tensors.append(opt)
    if any(type(tensor) not in (torch.Tensor, nn.Parameter) or not tensor.is_cuda for tensor in tensors):
        return False
    device = hidden_states.device
    if any(tensor.device != device for tensor in tensors[1:]):
        return False
    if hidden_states.dtype != torch.bfloat16 or B.dtype != torch.bfloat16 or C.dtype != torch.bfloat16:
        return False
    if dt.dtype not in (torch.bfloat16, torch.float32):
        return False
    if hidden_states.ndim != 4 or dt.ndim != 3 or B.ndim != 4 or C.ndim != 4 or A.ndim != 1:
        return False
    batch, length, heads, head_dim = hidden_states.shape
    groups, dstate = B.shape[2], B.shape[3]
    if dt.shape != (batch, length, heads) or A.shape != (heads,):
        return False
    if B.shape[:2] != (batch, length) or C.shape != B.shape:
        return False
    if D is not None and (D.ndim != 1 or D.shape != (heads,)):
        return False
    if dt_bias is not None and (dt_bias.ndim != 1 or dt_bias.shape != (heads,)):
        return False
    if seq_idx is not None and (seq_idx.ndim != 2 or seq_idx.shape != (batch, length)):
        return False
    if batch < 1 or length < 1 or heads < 1 or groups < 1 or heads % groups != 0:
        return False
    if not (_MIN_EXTENT <= chunk_size <= _MAX_CHUNK_SIZE):
        return False
    return _MIN_EXTENT <= head_dim <= _MAX_HEAD_DIM and _MIN_EXTENT <= dstate <= _MAX_DSTATE


if triton is not None and tl is not None:

    @triton.jit
    def _safe_exp(x, valid):
        return tl.where(valid, tl.exp(tl.where(valid, x, 0.0)), 0.0)

    @triton.jit
    def _safe_softplus(z):
        large = z > 20.0
        return tl.where(large, z, tl.log(1.0 + tl.exp(tl.where(large, 0.0, z))))

    @triton.jit(
        do_not_specialize=["T", "nchunks", "stride_dtb", "stride_dtt", "stride_seq_b", "stride_seq_t"],
        do_not_specialize_on_alignment=["dt_ptr", "seq_idx_ptr"],
    )
    def _ssd_dt_cumsum_fwd_kernel(
        dt_ptr,
        A_ptr,
        dt_bias_ptr,
        seq_idx_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        carry_in_ptr,
        carry_through_ptr,
        T,
        nchunks,
        stride_dtb,
        stride_dtt,
        stride_seq_b,
        stride_seq_t,
        dt_min,
        dt_max,
        H: tl.constexpr,
        L: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_DT_MIN: tl.constexpr,
        HAS_DT_MAX: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        in_h = h_offs < H
        A_vec = tl.load(A_ptr + h_offs, mask=in_h, other=0.0).to(tl.float32)
        if HAS_DT_BIAS:
            bias_vec = tl.load(dt_bias_ptr + h_offs, mask=in_h, other=0.0).to(tl.float32)
        else:
            bias_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)

        zero_i32 = tl.full((), 0, dtype=tl.int32)
        one_i32 = tl.full((), 1, dtype=tl.int32)
        neg_one_i32 = tl.full((), -1, dtype=tl.int32)
        dt_b_base = b * stride_dtb
        seq_b_base = b * stride_seq_b
        if HAS_SEQ_IDX:
            prev_t = tl.maximum(t0 - 1, tl.full((), 0, dtype=tl.int64))
            prev_chunk_seq = tl.load(
                seq_idx_ptr + seq_b_base + prev_t * stride_seq_t,
                mask=c > 0,
                other=0,
            ).to(tl.int32)
        else:
            prev_chunk_seq = zero_i32
        prev_seq = zero_i32
        seg = zero_i32
        carry_in_val = zero_i32
        all_same = zero_i32

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        out_base = (pid_bc * H + h_offs.to(tl.int64)) * L
        seg_base = pid_bc * L

        for k in range(0, L):
            k_i64 = tl.full((), 0, dtype=tl.int64) + k
            t = t0 + k_i64
            in_t = t < T_i64
            is_k0 = k_i64 == 0
            gt_k0 = k_i64 > 0
            if HAS_SEQ_IDX:
                cur_seq = tl.load(seq_idx_ptr + seq_b_base + t * stride_seq_t, mask=in_t, other=0).to(tl.int32)
                c_in_k0 = tl.where((c > 0) & (cur_seq == prev_chunk_seq), one_i32, zero_i32)
                carry_in_val = tl.where(is_k0 & in_t, c_in_k0, carry_in_val)
                same_seg = gt_k0 & in_t & (cur_seq == prev_seq)
                is_new_seg = gt_k0 & in_t & (cur_seq != prev_seq)
                seg = tl.where(is_k0, zero_i32, tl.where(is_new_seg, seg + one_i32, seg))
                all_same = tl.where(
                    is_k0 & in_t,
                    c_in_k0,
                    tl.where(is_new_seg, zero_i32, all_same),
                )
                prev_seq = tl.where(in_t, cur_seq, prev_seq)
                if pid_h == 0:
                    tl.store(seg_id_ptr + seg_base + k_i64, tl.where(in_t, seg, neg_one_i32))
            else:
                same_seg = gt_k0 & in_t

            mask_hk = in_h & in_t
            dt_raw = tl.load(dt_ptr + dt_b_base + t * stride_dtt + h_offs, mask=mask_hk, other=0.0).to(tl.float32)
            dt_raw = dt_raw + bias_vec
            dt_val = _safe_softplus(dt_raw) if DT_SOFTPLUS else dt_raw
            if HAS_DT_MIN:
                dt_val = tl.maximum(dt_val, dt_min)
            if HAS_DT_MAX:
                dt_val = tl.minimum(dt_val, dt_max)
            dt_eff_k = tl.where(mask_hk, dt_val, 0.0)
            dA_k = dt_eff_k * A_vec
            acc = tl.where(in_h & same_seg, acc, 0.0) + dA_k
            acc = tl.where(mask_hk, acc, 0.0)

            tl.store(dt_eff_ptr + out_base + k_i64, dt_eff_k, mask=in_h)
            tl.store(dA_cs_ptr + out_base + k_i64, acc, mask=in_h)

        if HAS_SEQ_IDX and pid_h == 0:
            tl.store(carry_in_ptr + pid_bc, carry_in_val)
            tl.store(carry_through_ptr + pid_bc, all_same)

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_xb",
            "stride_xt",
            "stride_xh",
            "stride_bb",
            "stride_bt",
            "stride_bg",
        ],
        do_not_specialize_on_alignment=["x_ptr", "B_ptr"],
    )
    def _ssd_chunk_state_fwd_kernel(
        x_ptr,
        B_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        chunk_states_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_bb,
        stride_bt,
        stride_bg,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        BLOCK_P: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        p_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        t0 = c * L
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        dA_base = (pid_bc * H + h) * L
        a_last = tl.load(dA_cs_ptr + dA_base + k_last)
        seg_base = pid_bc * L
        seg_last = tl.load(seg_id_ptr + seg_base + k_last) if HAS_SEQ_IDX else tl.full((), 0, dtype=tl.int32)

        p_offs = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        n_offs = tl.arange(0, N_PAD)
        in_p = p_offs < P
        in_n = n_offs < N

        x_base = b * stride_xb + h * stride_xh
        b_base = b * stride_bb + g * stride_bg

        S_acc = tl.zeros((BLOCK_P, N_PAD), dtype=tl.float32)
        for k0 in range(0, L, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            t_offs = t0 + k_offs.to(tl.int64)
            valid_k = (k_offs < L) & (t_offs < T_i64)
            if HAS_SEQ_IDX:
                seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                valid_state = valid_k & (seg_k == seg_last)
            else:
                valid_state = valid_k

            a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            dt_k = tl.load(dt_eff_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            weight_k = _safe_exp(a_last - a_k, valid_state) * dt_k

            x_T = tl.load(
                x_ptr + x_base + t_offs[None, :] * stride_xt + p_offs[:, None],
                mask=in_p[:, None] & valid_state[None, :],
                other=0.0,
            ).to(tl.float32)
            B_k = tl.load(
                B_ptr + b_base + t_offs[:, None] * stride_bt + n_offs[None, :],
                mask=valid_state[:, None] & in_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            S_acc = tl.dot((x_T * weight_k[None, :]).to(tl.bfloat16), B_k, S_acc)

        state_base = (pid_bc * H + h) * (P * N)
        tl.store(
            chunk_states_ptr + state_base + p_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
            S_acc,
            mask=in_p[:, None] & in_n[None, :],
        )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_state_passing_fwd_kernel(
        states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        T,
        nchunks,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        h_state = tl.zeros((BLOCK_PN,), dtype=tl.float32)

        for c in range(0, nchunks):
            c_i64 = tl.full((), 0, dtype=tl.int64) + c
            bc = b * nchunks_i64 + c_i64
            state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
            s_c = tl.load(states_ptr + state_off, mask=in_pn, other=0.0)
            tl.store(states_ptr + state_off, h_state, mask=in_pn)

            k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
            a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
            ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
            scale = _safe_exp(a_last, ct)
            h_state = scale * h_state + s_c

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_xb",
            "stride_xt",
            "stride_xh",
            "stride_bb",
            "stride_bt",
            "stride_bg",
            "stride_cb",
            "stride_ct",
            "stride_cg",
            "stride_yb",
            "stride_yt",
            "stride_yh",
        ],
        do_not_specialize_on_alignment=["x_ptr", "B_ptr", "C_ptr", "y_ptr"],
    )
    def _ssd_chunk_scan_fwd_kernel(
        x_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        prev_states_ptr,
        seg_id_ptr,
        carry_in_ptr,
        y_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_bb,
        stride_bt,
        stride_bg,
        stride_cb,
        stride_ct,
        stride_cg,
        stride_yb,
        stride_yt,
        stride_yh,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        P_PAD: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        m_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        t0 = c * L
        m0 = m_tile * BLOCK_M

        m_offs = m0 + tl.arange(0, BLOCK_M)
        t_m = t0 + m_offs.to(tl.int64)
        valid_m = (m_offs < L) & (t_m < T_i64)
        p_offs = tl.arange(0, P_PAD)
        n_offs = tl.arange(0, N_PAD)
        in_p = p_offs < P
        in_n = n_offs < N

        dA_base = (pid_bc * H + h) * L
        seg_base = pid_bc * L
        a_m = tl.load(dA_cs_ptr + dA_base + m_offs, mask=valid_m, other=0.0)
        if HAS_SEQ_IDX:
            seg_m = tl.load(seg_id_ptr + seg_base + m_offs, mask=valid_m, other=-1)
            c_in = tl.load(carry_in_ptr + pid_bc) != 0
            valid_off = valid_m & c_in & (seg_m == 0)
        else:
            seg_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
            c_in = c > 0
            valid_off = valid_m & c_in

        c_base = b * stride_cb + g * stride_cg
        C_m = tl.load(
            C_ptr + c_base + t_m[:, None] * stride_ct + n_offs[None, :],
            mask=valid_m[:, None] & in_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        if c_in:
            state_base = (pid_bc * H + h) * (P * N)
            prev_T = tl.load(
                prev_states_ptr + state_base + p_offs[None, :].to(tl.int64) * N + n_offs[:, None].to(tl.int64),
                mask=in_n[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            off_decay = _safe_exp(a_m, valid_off)
            y_acc = tl.dot(C_m, prev_T) * off_decay[:, None]
        else:
            y_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)

        x_base = b * stride_xb + h * stride_xh
        b_base = b * stride_bb + g * stride_bg

        m_end = tl.minimum(m0 + BLOCK_M, L)
        for k0 in range(0, m_end, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            t_k = t0 + k_offs.to(tl.int64)
            valid_k = (k_offs < L) & (t_k < T_i64)
            causal = m_offs[:, None] >= k_offs[None, :]
            if HAS_SEQ_IDX:
                seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                valid_mk = valid_m[:, None] & valid_k[None, :] & causal & (seg_m[:, None] == seg_k[None, :])
            else:
                valid_mk = valid_m[:, None] & valid_k[None, :] & causal

            B_k_T = tl.load(
                B_ptr + b_base + t_k[None, :] * stride_bt + n_offs[:, None],
                mask=in_n[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            CB = tl.dot(C_m, B_k_T)
            a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            dt_k = tl.load(dt_eff_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            decay = _safe_exp(a_m[:, None] - a_k[None, :], valid_mk)
            x_k = tl.load(
                x_ptr + x_base + t_k[:, None] * stride_xt + p_offs[None, :],
                mask=valid_k[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            y_acc = tl.dot((CB * decay * dt_k[None, :]).to(tl.bfloat16), x_k, y_acc)

        if HAS_D:
            D_h = tl.load(D_ptr + h).to(tl.float32)
            x_m = tl.load(
                x_ptr + x_base + t_m[:, None] * stride_xt + p_offs[None, :],
                mask=valid_m[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            y_acc = y_acc + D_h * x_m

        y_base = b * stride_yb + h * stride_yh
        tl.store(
            y_ptr + y_base + t_m[:, None] * stride_yt + p_offs[None, :],
            y_acc.to(y_ptr.dtype.element_ty),
            mask=valid_m[:, None] & in_p[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_dob",
            "stride_dot",
            "stride_doh",
            "stride_cb",
            "stride_ct",
            "stride_cg",
        ],
        do_not_specialize_on_alignment=["dout_ptr", "C_ptr"],
    )
    def _ssd_bwd_dprev_states_kernel(
        dout_ptr,
        C_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        carry_in_ptr,
        dstates_ptr,
        T,
        nchunks,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_cb,
        stride_ct,
        stride_cg,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        BLOCK_P: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        p_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        t0 = c * L

        p_offs = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        n_offs = tl.arange(0, N_PAD)
        in_p = p_offs < P
        in_n = n_offs < N

        c_in = tl.load(carry_in_ptr + pid_bc) != 0 if HAS_SEQ_IDX else c > 0

        dP_acc = tl.zeros((BLOCK_P, N_PAD), dtype=tl.float32)
        if c_in:
            dA_base = (pid_bc * H + h) * L
            seg_base = pid_bc * L
            do_base = b * stride_dob + h * stride_doh
            c_base = b * stride_cb + g * stride_cg

            for k0 in range(0, L, BLOCK_K):
                k_offs = k0 + tl.arange(0, BLOCK_K)
                t_k = t0 + k_offs.to(tl.int64)
                valid_k = (k_offs < L) & (t_k < T_i64)
                if HAS_SEQ_IDX:
                    seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                    valid_off = valid_k & (seg_k == 0)
                else:
                    valid_off = valid_k
                a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                off_decay = _safe_exp(a_k, valid_off)

                dout_T = tl.load(
                    dout_ptr + do_base + t_k[None, :] * stride_dot + p_offs[:, None],
                    mask=in_p[:, None] & valid_off[None, :],
                    other=0.0,
                ).to(tl.float32)
                C_k = tl.load(
                    C_ptr + c_base + t_k[:, None] * stride_ct + n_offs[None, :],
                    mask=valid_off[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dP_acc = tl.dot((dout_T * off_decay[None, :]).to(tl.bfloat16), C_k, dP_acc)

        state_base = (pid_bc * H + h) * (P * N)
        tl.store(
            dstates_ptr + state_base + p_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
            dP_acc,
            mask=in_p[:, None] & in_n[None, :],
        )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_state_passing_bwd_kernel(
        dstates_ptr,
        prev_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        ddA_cs_end_partial_ptr,
        T,
        nchunks,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        NUM_PN_BLOCKS: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        dh_next = tl.zeros((BLOCK_PN,), dtype=tl.float32)

        for i in range(0, nchunks):
            c_i64 = nchunks_i64 - 1 - i
            bc = b * nchunks_i64 + c_i64
            state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)

            dp_c = tl.load(dstates_ptr + state_off, mask=in_pn, other=0.0)
            tl.store(dstates_ptr + state_off, dh_next, mask=in_pn)

            k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
            a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
            ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
            scale = _safe_exp(a_last, ct)

            h_c = tl.load(prev_states_ptr + state_off, mask=in_pn, other=0.0)
            ddA_part = tl.where(ct, scale * tl.sum(dh_next * h_c, axis=0), 0.0)
            tl.store(ddA_cs_end_partial_ptr + (bc * H + h) * NUM_PN_BLOCKS + pid_pn, ddA_part)

            dh_next = scale * dh_next + dp_c

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_xb",
            "stride_xt",
            "stride_xh",
            "stride_bb",
            "stride_bt",
            "stride_bg",
            "stride_cb",
            "stride_ct",
            "stride_cg",
            "stride_dob",
            "stride_dot",
            "stride_doh",
            "stride_dxb",
            "stride_dxt",
            "stride_dxh",
        ],
        do_not_specialize_on_alignment=["x_ptr", "B_ptr", "C_ptr", "dout_ptr", "dx_ptr"],
    )
    def _ssd_bwd_dx_ddt_kernel(
        x_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        dout_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        dstates_ptr,
        seg_id_ptr,
        dx_ptr,
        ddt_scan_ptr,
        dD_partial_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_bb,
        stride_bt,
        stride_bg,
        stride_cb,
        stride_ct,
        stride_cg,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_dxb,
        stride_dxt,
        stride_dxh,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        P_PAD: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        m_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        t0 = c * L
        s0 = m_tile * BLOCK_M
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        s_offs = s0 + tl.arange(0, BLOCK_M)
        t_s = t0 + s_offs.to(tl.int64)
        valid_s = (s_offs < L) & (t_s < T_i64)
        p_offs = tl.arange(0, P_PAD)
        n_offs = tl.arange(0, N_PAD)
        in_p = p_offs < P
        in_n = n_offs < N

        dA_base = (pid_bc * H + h) * L
        seg_base = pid_bc * L
        a_s = tl.load(dA_cs_ptr + dA_base + s_offs, mask=valid_s, other=0.0)
        a_last = tl.load(dA_cs_ptr + dA_base + k_last)
        if HAS_SEQ_IDX:
            seg_s = tl.load(seg_id_ptr + seg_base + s_offs, mask=valid_s, other=-1)
            seg_last = tl.load(seg_id_ptr + seg_base + k_last)
            valid_state = valid_s & (seg_s == seg_last)
        else:
            seg_s = tl.zeros((BLOCK_M,), dtype=tl.int32)
            valid_state = valid_s

        b_base = b * stride_bb + g * stride_bg
        B_s = tl.load(
            B_ptr + b_base + t_s[:, None] * stride_bt + n_offs[None, :],
            mask=valid_s[:, None] & in_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        state_base = (pid_bc * H + h) * (P * N)
        dS_T = tl.load(
            dstates_ptr + state_base + p_offs[None, :].to(tl.int64) * N + n_offs[:, None].to(tl.int64),
            mask=in_n[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        state_decay = _safe_exp(a_last - a_s, valid_state)
        du_acc = tl.dot(B_s, dS_T) * state_decay[:, None]

        c_base = b * stride_cb + g * stride_cg
        do_base = b * stride_dob + h * stride_doh

        for k0 in range(s0, L, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            t_k = t0 + k_offs.to(tl.int64)
            valid_k = (k_offs < L) & (t_k < T_i64)
            causal_T = k_offs[None, :] >= s_offs[:, None]
            if HAS_SEQ_IDX:
                seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                valid_sk = valid_s[:, None] & valid_k[None, :] & causal_T & (seg_s[:, None] == seg_k[None, :])
            else:
                valid_sk = valid_s[:, None] & valid_k[None, :] & causal_T

            C_k_T = tl.load(
                C_ptr + c_base + t_k[None, :] * stride_ct + n_offs[:, None],
                mask=in_n[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            BC = tl.dot(B_s, C_k_T)
            a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            decay = _safe_exp(a_k[None, :] - a_s[:, None], valid_sk)
            dout_k = tl.load(
                dout_ptr + do_base + t_k[:, None] * stride_dot + p_offs[None, :],
                mask=valid_k[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            du_acc = tl.dot((BC * decay).to(tl.bfloat16), dout_k, du_acc)

        x_base = b * stride_xb + h * stride_xh
        x_s = tl.load(
            x_ptr + x_base + t_s[:, None] * stride_xt + p_offs[None, :],
            mask=valid_s[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dt_s = tl.load(dt_eff_ptr + dA_base + s_offs, mask=valid_s, other=0.0)

        ddt_scan_s = tl.where(valid_s, tl.sum(du_acc * x_s, axis=1), 0.0)
        tl.store(ddt_scan_ptr + dA_base + s_offs, ddt_scan_s, mask=s_offs < L)

        dx_s = du_acc * dt_s[:, None]
        if HAS_D:
            dout_s = tl.load(
                dout_ptr + do_base + t_s[:, None] * stride_dot + p_offs[None, :],
                mask=valid_s[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            D_h = tl.load(D_ptr + h).to(tl.float32)
            dx_s = dx_s + D_h * dout_s
            dD_tile = tl.sum(dout_s * x_s)
            tl.store(dD_partial_ptr + (pid_bc * H + h) * NUM_M_TILES + m_tile.to(tl.int64), dD_tile)

        dx_base = b * stride_dxb + h * stride_dxh
        tl.store(
            dx_ptr + dx_base + t_s[:, None] * stride_dxt + p_offs[None, :],
            dx_s.to(dx_ptr.dtype.element_ty),
            mask=valid_s[:, None] & in_p[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_xb",
            "stride_xt",
            "stride_xh",
            "stride_bb",
            "stride_bt",
            "stride_bg",
            "stride_cb",
            "stride_ct",
            "stride_cg",
            "stride_dob",
            "stride_dot",
            "stride_doh",
            "stride_dcb",
            "stride_dct",
            "stride_dcg",
        ],
        do_not_specialize_on_alignment=["x_ptr", "B_ptr", "C_ptr", "dout_ptr", "dC_ptr"],
    )
    def _ssd_bwd_dc_kernel(
        x_ptr,
        B_ptr,
        C_ptr,
        dout_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        prev_states_ptr,
        seg_id_ptr,
        carry_in_ptr,
        dC_ptr,
        ddA_cs_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_bb,
        stride_bt,
        stride_bg,
        stride_cb,
        stride_ct,
        stride_cg,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_dcb,
        stride_dct,
        stride_dcg,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_N_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_mn = tl.program_id(2)
        m_tile = pid_mn // NUM_N_TILES
        n_tile = pid_mn % NUM_N_TILES
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L
        m0 = m_tile * BLOCK_M
        n0 = n_tile * BLOCK_N

        m_offs = m0 + tl.arange(0, BLOCK_M)
        t_m = t0 + m_offs.to(tl.int64)
        valid_m = (m_offs < L) & (t_m < T_i64)
        p_offs = tl.arange(0, P_PAD)
        n_offs = n0 + tl.arange(0, BLOCK_N)
        in_p = p_offs < P
        in_n = n_offs < N

        seg_base = pid_bc * L
        if HAS_SEQ_IDX:
            seg_m = tl.load(seg_id_ptr + seg_base + m_offs, mask=valid_m, other=-1)
            c_in = tl.load(carry_in_ptr + pid_bc) != 0
            valid_off = valid_m & c_in & (seg_m == 0)
        else:
            seg_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
            c_in = c > 0
            valid_off = valid_m & c_in

        c_base = b * stride_cb + g * stride_cg
        C_m = tl.load(
            C_ptr + c_base + t_m[:, None] * stride_ct + n_offs[None, :].to(tl.int64),
            mask=valid_m[:, None] & in_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        b_base = b * stride_bb + g * stride_bg
        x_b_base = b * stride_xb
        do_b_base = b * stride_dob
        m_end = tl.minimum(m0 + BLOCK_M, L)

        dC_group = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for q in range(0, H_PER_G):
            h = g * H_PER_G + q
            dA_base = (pid_bc * H + h) * L
            a_m = tl.load(dA_cs_ptr + dA_base + m_offs, mask=valid_m, other=0.0)
            dout_m = tl.load(
                dout_ptr + do_b_base + h * stride_doh + t_m[:, None] * stride_dot + p_offs[None, :],
                mask=valid_m[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            if c_in:
                off_decay = _safe_exp(a_m, valid_off)
                state_base = (pid_bc * H + h) * (P * N)
                prev_h = tl.load(
                    prev_states_ptr + state_base + p_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                    mask=in_p[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dC_h = tl.dot((dout_m.to(tl.float32) * off_decay[:, None]).to(tl.bfloat16), prev_h)
            else:
                dC_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            x_base = x_b_base + h * stride_xh
            for k0 in range(0, m_end, BLOCK_K):
                k_offs = k0 + tl.arange(0, BLOCK_K)
                t_k = t0 + k_offs.to(tl.int64)
                valid_k = (k_offs < L) & (t_k < T_i64)
                strict_causal = m_offs[:, None] > k_offs[None, :]
                if HAS_SEQ_IDX:
                    seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                    valid_mk = valid_m[:, None] & valid_k[None, :] & strict_causal & (seg_m[:, None] == seg_k[None, :])
                else:
                    valid_mk = valid_m[:, None] & valid_k[None, :] & strict_causal

                x_k_T = tl.load(
                    x_ptr + x_base + t_k[None, :] * stride_xt + p_offs[:, None],
                    mask=in_p[:, None] & valid_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dM = tl.dot(dout_m, x_k_T)
                a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                dt_k = tl.load(dt_eff_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                decay = _safe_exp(a_m[:, None] - a_k[None, :], valid_mk)
                B_k = tl.load(
                    B_ptr + b_base + t_k[:, None] * stride_bt + n_offs[None, :].to(tl.int64),
                    mask=valid_k[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dC_h = tl.dot((dM * dt_k[None, :] * decay).to(tl.bfloat16), B_k, dC_h)

            # Exclude the s == m diagonal from ddA_cs to avoid catastrophic cancellation when decay << 1.
            ddA_cs_pos = tl.where(valid_m, tl.sum(C_m.to(tl.float32) * dC_h, axis=1), 0.0)
            ddA_cs_base = ((pid_bc * H + h) * NUM_N_TILES + n_tile.to(tl.int64)) * L
            tl.store(ddA_cs_ptr + ddA_cs_base + m_offs.to(tl.int64), ddA_cs_pos, mask=m_offs < L)

            x_m = tl.load(
                x_ptr + x_base + t_m[:, None] * stride_xt + p_offs[None, :],
                mask=valid_m[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dt_m = tl.load(dt_eff_ptr + dA_base + m_offs, mask=valid_m, other=0.0)
            B_m = tl.load(
                B_ptr + b_base + t_m[:, None] * stride_bt + n_offs[None, :].to(tl.int64),
                mask=valid_m[:, None] & in_n[None, :],
                other=0.0,
            ).to(tl.float32)
            diag_w = tl.sum(dout_m.to(tl.float32) * x_m, axis=1) * dt_m
            dC_group = dC_group + dC_h + diag_w[:, None] * B_m

        dc_base = b * stride_dcb + g * stride_dcg
        tl.store(
            dC_ptr + dc_base + t_m[:, None] * stride_dct + n_offs[None, :].to(tl.int64),
            dC_group.to(dC_ptr.dtype.element_ty),
            mask=valid_m[:, None] & in_n[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "nchunks",
            "stride_xb",
            "stride_xt",
            "stride_xh",
            "stride_bb",
            "stride_bt",
            "stride_bg",
            "stride_cb",
            "stride_ct",
            "stride_cg",
            "stride_dob",
            "stride_dot",
            "stride_doh",
            "stride_dbb",
            "stride_dbt",
            "stride_dbg",
        ],
        do_not_specialize_on_alignment=["x_ptr", "B_ptr", "C_ptr", "dout_ptr", "dB_ptr"],
    )
    def _ssd_bwd_db_kernel(
        x_ptr,
        B_ptr,
        C_ptr,
        dout_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        dstates_ptr,
        seg_id_ptr,
        dB_ptr,
        ddA_cs_ptr,
        state_dot_partial_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_bb,
        stride_bt,
        stride_bg,
        stride_cb,
        stride_ct,
        stride_cg,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_dbb,
        stride_dbt,
        stride_dbg,
        H: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_N_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_MN_TILES: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_mn = tl.program_id(2)
        m_tile = pid_mn // NUM_N_TILES
        n_tile = pid_mn % NUM_N_TILES
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L
        s0 = m_tile * BLOCK_M
        n0 = n_tile * BLOCK_N
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        s_offs = s0 + tl.arange(0, BLOCK_M)
        t_s = t0 + s_offs.to(tl.int64)
        valid_s = (s_offs < L) & (t_s < T_i64)
        p_offs = tl.arange(0, P_PAD)
        n_offs = n0 + tl.arange(0, BLOCK_N)
        in_p = p_offs < P
        in_n = n_offs < N

        seg_base = pid_bc * L
        if HAS_SEQ_IDX:
            seg_s = tl.load(seg_id_ptr + seg_base + s_offs, mask=valid_s, other=-1)
            seg_last = tl.load(seg_id_ptr + seg_base + k_last)
            valid_state = valid_s & (seg_s == seg_last)
        else:
            seg_s = tl.zeros((BLOCK_M,), dtype=tl.int32)
            valid_state = valid_s

        b_base = b * stride_bb + g * stride_bg
        B_s = tl.load(
            B_ptr + b_base + t_s[:, None] * stride_bt + n_offs[None, :].to(tl.int64),
            mask=valid_s[:, None] & in_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        c_base = b * stride_cb + g * stride_cg
        x_b_base = b * stride_xb
        do_b_base = b * stride_dob

        dB_group = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for q in range(0, H_PER_G):
            h = g * H_PER_G + q
            dA_base = (pid_bc * H + h) * L
            a_s = tl.load(dA_cs_ptr + dA_base + s_offs, mask=valid_s, other=0.0)
            dt_s = tl.load(dt_eff_ptr + dA_base + s_offs, mask=valid_s, other=0.0)
            a_last = tl.load(dA_cs_ptr + dA_base + k_last)
            x_s = tl.load(
                x_ptr + x_b_base + h * stride_xh + t_s[:, None] * stride_xt + p_offs[None, :],
                mask=valid_s[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            state_decay = _safe_exp(a_last - a_s, valid_state)
            state_base = (pid_bc * H + h) * (P * N)
            dS_h = tl.load(
                dstates_ptr + state_base + p_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                mask=in_p[:, None] & in_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            dB_state_h = tl.dot((x_s.to(tl.float32) * (dt_s * state_decay)[:, None]).to(tl.bfloat16), dS_h)
            # Fold dB_state_h into dB_group and reduce its ddA_cs contribution before the k0 loop to limit live regs.
            dB_group = dB_group + dB_state_h
            is_before_last = valid_state & (s_offs.to(tl.int64) < k_last)
            ddA_cs_state_neg = tl.where(is_before_last, tl.sum(B_s.to(tl.float32) * dB_state_h, axis=1), 0.0)
            state_dot = tl.sum(ddA_cs_state_neg, axis=0)
            tl.store(state_dot_partial_ptr + (pid_bc * H + h) * NUM_MN_TILES + pid_mn.to(tl.int64), state_dot)

            dB_strict = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            do_base = do_b_base + h * stride_doh
            for k0 in range(s0, L, BLOCK_K):
                k_offs = k0 + tl.arange(0, BLOCK_K)
                t_k = t0 + k_offs.to(tl.int64)
                valid_k = (k_offs < L) & (t_k < T_i64)
                strict_causal_T = k_offs[None, :] > s_offs[:, None]
                if HAS_SEQ_IDX:
                    seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                    valid_sk = (
                        valid_s[:, None] & valid_k[None, :] & strict_causal_T & (seg_s[:, None] == seg_k[None, :])
                    )
                else:
                    valid_sk = valid_s[:, None] & valid_k[None, :] & strict_causal_T

                dout_k_T = tl.load(
                    dout_ptr + do_base + t_k[None, :] * stride_dot + p_offs[:, None],
                    mask=in_p[:, None] & valid_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dM_T = tl.dot(x_s, dout_k_T)
                a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                decay_T = _safe_exp(a_k[None, :] - a_s[:, None], valid_sk)
                C_k = tl.load(
                    C_ptr + c_base + t_k[:, None] * stride_ct + n_offs[None, :].to(tl.int64),
                    mask=valid_k[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dB_strict = tl.dot((dM_T * dt_s[:, None] * decay_T).to(tl.bfloat16), C_k, dB_strict)

            # Exclude s == k and s == k_last diagonals from ddA_cs to avoid catastrophic cancellation.
            ddA_cs_neg = tl.sum(B_s.to(tl.float32) * dB_strict, axis=1) + ddA_cs_state_neg
            ddA_cs_base = ((pid_bc * H + h) * NUM_N_TILES + n_tile.to(tl.int64)) * L
            ddA_cs_pos = tl.load(ddA_cs_ptr + ddA_cs_base + s_offs.to(tl.int64), mask=valid_s, other=0.0)
            tl.store(
                ddA_cs_ptr + ddA_cs_base + s_offs.to(tl.int64),
                tl.where(valid_s, ddA_cs_pos - ddA_cs_neg, 0.0),
                mask=s_offs < L,
            )

            dout_s = tl.load(
                dout_ptr + do_base + t_s[:, None] * stride_dot + p_offs[None, :],
                mask=valid_s[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            C_s = tl.load(
                C_ptr + c_base + t_s[:, None] * stride_ct + n_offs[None, :].to(tl.int64),
                mask=valid_s[:, None] & in_n[None, :],
                other=0.0,
            ).to(tl.float32)
            diag_w = tl.sum(dout_s * x_s.to(tl.float32), axis=1) * dt_s
            dB_group = dB_group + dB_strict + diag_w[:, None] * C_s

        db_base = b * stride_dbb + g * stride_dbg
        tl.store(
            dB_ptr + db_base + t_s[:, None] * stride_dbt + n_offs[None, :].to(tl.int64),
            dB_group.to(dB_ptr.dtype.element_ty),
            mask=valid_s[:, None] & in_n[None, :],
        )

    @triton.jit(
        do_not_specialize=["T", "nchunks", "stride_dtb", "stride_dtt", "stride_ddtb", "stride_ddtt"],
        do_not_specialize_on_alignment=["dt_ptr", "ddt_ptr"],
    )
    def _ssd_bwd_ddA_dt_kernel(
        dt_ptr,
        A_ptr,
        dt_bias_ptr,
        dt_eff_ptr,
        ddt_scan_ptr,
        ddA_cs_ptr,
        ddA_cs_end_partial_ptr,
        state_dot_partial_ptr,
        seg_id_ptr,
        ddt_ptr,
        dA_partial_ptr,
        ddt_bias_partial_ptr,
        T,
        nchunks,
        stride_dtb,
        stride_dtt,
        stride_ddtb,
        stride_ddtt,
        dt_min,
        dt_max,
        H: tl.constexpr,
        L: tl.constexpr,
        BLOCK_H: tl.constexpr,
        NUM_N_TILES: tl.constexpr,
        NUM_PN_BLOCKS: tl.constexpr,
        PN_BLOCKS_PAD: tl.constexpr,
        NUM_STATE_DOT: tl.constexpr,
        STATE_DOT_PAD: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_DT_MIN: tl.constexpr,
        HAS_DT_MAX: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        in_h = h_offs < H
        A_vec = tl.load(A_ptr + h_offs, mask=in_h, other=0.0).to(tl.float32)
        if HAS_DT_BIAS:
            bias_vec = tl.load(dt_bias_ptr + h_offs, mask=in_h, other=0.0).to(tl.float32)
        else:
            bias_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)

        pn_offs = tl.arange(0, PN_BLOCKS_PAD)
        in_pnb = pn_offs < NUM_PN_BLOCKS
        end_ptrs = (
            ddA_cs_end_partial_ptr
            + (pid_bc * H + h_offs[:, None].to(tl.int64)) * NUM_PN_BLOCKS
            + pn_offs[None, :].to(tl.int64)
        )
        ddA_cs_end_vec = tl.sum(tl.load(end_ptrs, mask=in_h[:, None] & in_pnb[None, :], other=0.0), axis=1)

        sd_offs = tl.arange(0, STATE_DOT_PAD)
        in_sd = sd_offs < NUM_STATE_DOT
        sd_ptrs = (
            state_dot_partial_ptr
            + (pid_bc * H + h_offs[:, None].to(tl.int64)) * NUM_STATE_DOT
            + sd_offs[None, :].to(tl.int64)
        )
        ddA_cs_end_vec = ddA_cs_end_vec + tl.sum(
            tl.load(sd_ptrs, mask=in_h[:, None] & in_sd[None, :], other=0.0), axis=1
        )

        dA_base = (pid_bc * H + h_offs.to(tl.int64)) * L
        ddA_cs_base = (pid_bc * H + h_offs.to(tl.int64)) * (NUM_N_TILES * L)
        seg_base = pid_bc * L
        dt_b_base = b * stride_dtb
        ddt_b_base = b * stride_ddtb

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dA_part = tl.zeros((BLOCK_H,), dtype=tl.float32)
        ddt_bias_part = tl.zeros((BLOCK_H,), dtype=tl.float32)
        next_seg = tl.full((), -2, dtype=tl.int32)

        for i in range(0, L):
            i_i64 = tl.full((), 0, dtype=tl.int64) + i
            k_i64 = (L - 1) - i_i64
            t = t0 + k_i64
            in_t = t < T_i64
            if HAS_SEQ_IDX:
                cur_seg = tl.load(seg_id_ptr + seg_base + k_i64).to(tl.int32)
                same_as_next = in_t & (i_i64 > 0) & (cur_seg == next_seg)
                next_seg = cur_seg
            else:
                same_as_next = in_t & (i_i64 > 0) & ((t + 1) < T_i64)

            mask_hk = in_h & in_t
            ddA_cs_k = tl.load(ddA_cs_ptr + ddA_cs_base + k_i64, mask=mask_hk, other=0.0)
            if NUM_N_TILES > 1:
                for nt in tl.static_range(1, NUM_N_TILES):
                    ddA_cs_k = ddA_cs_k + tl.load(ddA_cs_ptr + ddA_cs_base + nt * L + k_i64, mask=mask_hk, other=0.0)
            ddA_cs_k = ddA_cs_k + tl.where(in_h & (k_i64 == k_last), ddA_cs_end_vec, 0.0)
            ddA_k = tl.where(in_h & same_as_next, acc, 0.0) + ddA_cs_k
            acc = tl.where(mask_hk, ddA_k, 0.0)

            dt_eff_k = tl.load(dt_eff_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            dA_part = dA_part + tl.where(mask_hk, ddA_k * dt_eff_k, 0.0)

            ddt_scan_k = tl.load(ddt_scan_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            ddt_eff_k = ddt_scan_k + ddA_k * A_vec

            dt_raw = tl.load(dt_ptr + dt_b_base + t * stride_dtt + h_offs, mask=mask_hk, other=0.0).to(tl.float32)
            dt_raw = dt_raw + bias_vec
            dt_unclamped = _safe_softplus(dt_raw) if DT_SOFTPLUS else dt_raw
            in_range = mask_hk
            if HAS_DT_MIN:
                in_range = in_range & (dt_unclamped >= dt_min)
            if HAS_DT_MAX:
                in_range = in_range & (dt_unclamped <= dt_max)
            ddt_unclamped = tl.where(in_range, ddt_eff_k, 0.0)
            ddt_raw = ddt_unclamped * tl.sigmoid(dt_raw) if DT_SOFTPLUS else ddt_unclamped

            tl.store(
                ddt_ptr + ddt_b_base + t * stride_ddtt + h_offs,
                ddt_raw.to(ddt_ptr.dtype.element_ty),
                mask=mask_hk,
            )
            if HAS_DT_BIAS:
                ddt_bias_part = ddt_bias_part + tl.where(mask_hk, ddt_raw, 0.0)

        tl.store(dA_partial_ptr + pid_bc * H + h_offs, dA_part, mask=in_h)
        if HAS_DT_BIAS:
            tl.store(ddt_bias_partial_ptr + pid_bc * H + h_offs, ddt_bias_part, mask=in_h)


class _Mamba2SSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
    ) -> torch.Tensor:
        x = _ensure_last_contig(hidden_states)
        dt = _ensure_last_contig(dt)
        B = _ensure_last_contig(B)
        C = _ensure_last_contig(C)
        # Normalize tiny 1-D [H] vectors to fp32 so FSDP2 MixedPrecisionPolicy param casts never trigger JIT compiles.
        a_dtype = A.dtype
        d_dtype = None if D is None else D.dtype
        dt_bias_dtype = None if dt_bias is None else dt_bias.dtype
        A_f32 = A.contiguous().float()
        D_f32 = None if D is None else D.contiguous().float()
        dt_bias_f32 = None if dt_bias is None else dt_bias.contiguous().float()

        batch, length, heads, head_dim = x.shape
        groups, dstate = B.shape[2], B.shape[3]
        heads_per_group = heads // groups
        nchunks = (length + chunk_size - 1) // chunk_size
        device = x.device
        p_pad = max(_MIN_EXTENT, _next_pow2(head_dim))
        n_pad = max(_MIN_EXTENT, _next_pow2(dstate))
        stages, block_m_scan, block_p = _dot_tile_config(device, chunk_size, p_pad)
        block_k_scan = min(64, _next_pow2(chunk_size))

        has_seq_idx = seq_idx is not None
        if has_seq_idx:
            seq_idx_i32 = seq_idx if seq_idx.dtype == torch.int32 else seq_idx.to(torch.int32)
            seq_idx_i32 = _ensure_last_contig(seq_idx_i32)
            seg_id = torch.empty((batch, nchunks, chunk_size), device=device, dtype=torch.int32)
            carry_in = torch.empty((batch, nchunks), device=device, dtype=torch.int32)
            carry_through = torch.empty((batch, nchunks), device=device, dtype=torch.int32)
            seq_b, seq_t = seq_idx_i32.stride(0), seq_idx_i32.stride(1)
        else:
            dummy_i32 = torch.empty((1,), device=device, dtype=torch.int32)
            seq_idx_i32 = dummy_i32
            seg_id = dummy_i32
            carry_in = dummy_i32
            carry_through = dummy_i32
            seq_b, seq_t = 0, 0

        has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
        dt_eff = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        dA_cs = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)

        block_h = min(32, _next_pow2(heads))
        _ssd_dt_cumsum_fwd_kernel[(batch * nchunks, triton.cdiv(heads, block_h), 1)](
            dt,
            A_f32,
            dt_bias_f32 if dt_bias_f32 is not None else A_f32,
            seq_idx_i32,
            dt_eff,
            dA_cs,
            seg_id,
            carry_in,
            carry_through,
            length,
            nchunks,
            dt.stride(0),
            dt.stride(1),
            seq_b,
            seq_t,
            dt_min_val,
            dt_max_val,
            H=heads,
            L=chunk_size,
            BLOCK_H=block_h,
            HAS_DT_BIAS=dt_bias_f32 is not None,
            DT_SOFTPLUS=dt_softplus,
            HAS_DT_MIN=has_dt_min,
            HAS_DT_MAX=has_dt_max,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=2,
        )

        # Stage 2: chunk states -> overwritten in-place to prev_states in Stage 3.
        prev_states = torch.empty((batch, nchunks, heads, head_dim, dstate), device=device, dtype=torch.float32)
        num_p_tiles = triton.cdiv(head_dim, block_p)
        _ssd_chunk_state_fwd_kernel[(batch * nchunks, heads, num_p_tiles)](
            x,
            B,
            dt_eff,
            dA_cs,
            seg_id,
            prev_states,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            BLOCK_P=block_p,
            N_PAD=n_pad,
            BLOCK_K=block_k_scan,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages,
        )

        pn = head_dim * dstate
        num_pn_blocks = triton.cdiv(pn, _STATE_PASS_BLOCK_PN)
        _ssd_state_passing_fwd_kernel[(batch * heads, num_pn_blocks, 1)](
            prev_states,
            dA_cs,
            carry_through,
            length,
            nchunks,
            H=heads,
            L=chunk_size,
            PN=pn,
            BLOCK_PN=_STATE_PASS_BLOCK_PN,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
        )

        y = torch.empty(x.shape, device=device, dtype=x.dtype)
        num_m_tiles_scan = triton.cdiv(chunk_size, block_m_scan)
        _ssd_chunk_scan_fwd_kernel[(batch * nchunks, heads, num_m_tiles_scan)](
            x,
            B,
            C,
            D_f32 if D_f32 is not None else A_f32,
            dt_eff,
            dA_cs,
            prev_states,
            seg_id,
            carry_in,
            y,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            P_PAD=p_pad,
            N_PAD=n_pad,
            BLOCK_M=block_m_scan,
            BLOCK_K=block_k_scan,
            HAS_D=D_f32 is not None,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages,
        )

        ctx.save_for_backward(
            x,
            dt,
            A_f32,
            B,
            C,
            D_f32,
            dt_bias_f32,
            dt_eff,
            dA_cs,
            prev_states,
            seg_id if has_seq_idx else None,
            carry_in if has_seq_idx else None,
            carry_through if has_seq_idx else None,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.a_dtype = a_dtype
        ctx.d_dtype = d_dtype
        ctx.dt_bias_dtype = dt_bias_dtype
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (
            x,
            dt,
            A,
            B,
            C,
            D_c,
            dt_bias_c,
            dt_eff,
            dA_cs,
            prev_states,
            seg_id,
            carry_in,
            carry_through,
        ) = ctx.saved_tensors
        chunk_size: int = ctx.chunk_size
        dt_softplus: bool = ctx.dt_softplus
        dt_limit: tuple[float, float] = ctx.dt_limit

        dout = _ensure_last_contig(grad_output.to(x.dtype))
        batch, length, heads, head_dim = x.shape
        groups, dstate = B.shape[2], B.shape[3]
        heads_per_group = heads // groups
        nchunks = (length + chunk_size - 1) // chunk_size
        device = x.device

        has_seq_idx = seg_id is not None
        if not has_seq_idx:
            dummy_i32 = torch.empty((1,), device=device, dtype=torch.int32)
            seg_id_t = dummy_i32
            carry_in_t = dummy_i32
            carry_through_t = dummy_i32
        else:
            seg_id_t = seg_id
            carry_in_t = carry_in
            carry_through_t = carry_through

        p_pad = max(_MIN_EXTENT, _next_pow2(head_dim))
        n_pad = max(_MIN_EXTENT, _next_pow2(dstate))
        stages, block_m_scan, block_p = _dot_tile_config(device, chunk_size, p_pad)
        block_k_scan = min(64, _next_pow2(chunk_size))
        stages_bc, block_m_bc, block_k_bc, block_n_bc = _bwd_bc_tile_config(device, chunk_size, n_pad)

        # Stage B1: dP_c -> overwritten in-place to dS_c in Stage B2.
        dstates = torch.empty((batch, nchunks, heads, head_dim, dstate), device=device, dtype=torch.float32)
        num_p_tiles = triton.cdiv(head_dim, block_p)
        _ssd_bwd_dprev_states_kernel[(batch * nchunks, heads, num_p_tiles)](
            dout,
            C,
            dA_cs,
            seg_id_t,
            carry_in_t,
            dstates,
            length,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            BLOCK_P=block_p,
            N_PAD=n_pad,
            BLOCK_K=block_k_scan,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages,
        )

        # Stage B2: reverse state passing (in-place dP -> dS) + zero-atomic ddA_cs_end partials.
        pn = head_dim * dstate
        num_pn_blocks = triton.cdiv(pn, _STATE_PASS_BLOCK_PN)
        ddA_cs_end_partial = torch.empty((batch, nchunks, heads, num_pn_blocks), device=device, dtype=torch.float32)
        _ssd_state_passing_bwd_kernel[(batch * heads, num_pn_blocks, 1)](
            dstates,
            prev_states,
            dA_cs,
            carry_through_t,
            ddA_cs_end_partial,
            length,
            nchunks,
            H=heads,
            L=chunk_size,
            PN=pn,
            BLOCK_PN=_STATE_PASS_BLOCK_PN,
            NUM_PN_BLOCKS=num_pn_blocks,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
        )

        # Stage B3: dx, ddt_scan (zero 0/0 at dt==0), and zero-atomic dD partials.
        num_m_tiles_scan = triton.cdiv(chunk_size, block_m_scan)
        dx = torch.empty(x.shape, device=device, dtype=x.dtype)
        ddt_scan = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        has_D = D_c is not None
        dD_partial = (
            torch.empty((batch, nchunks, heads, num_m_tiles_scan), device=device, dtype=torch.float32) if has_D else A
        )
        _ssd_bwd_dx_ddt_kernel[(batch * nchunks, heads, num_m_tiles_scan)](
            x,
            B,
            C,
            D_c if has_D else A,
            dout,
            dt_eff,
            dA_cs,
            dstates,
            seg_id_t,
            dx,
            ddt_scan,
            dD_partial,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            P_PAD=p_pad,
            N_PAD=n_pad,
            BLOCK_M=block_m_scan,
            BLOCK_K=block_k_scan,
            NUM_M_TILES=num_m_tiles_scan,
            HAS_D=has_D,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages,
        )
        dD = dD_partial.sum(dim=(0, 1, 3)).to(ctx.d_dtype) if has_D and ctx.needs_input_grad[5] else None

        # Stage B4a: group-accumulated dC + positive ddA_cs term <C, dC_h>, tiled along N by BLOCK_N <= 64.
        num_m_tiles_bc = triton.cdiv(chunk_size, block_m_bc)
        num_n_tiles_bc = triton.cdiv(dstate, block_n_bc)
        num_mn_tiles_bc = num_m_tiles_bc * num_n_tiles_bc
        dC = torch.empty(C.shape, device=device, dtype=C.dtype)
        ddA_cs = torch.empty((batch, nchunks, heads, num_n_tiles_bc, chunk_size), device=device, dtype=torch.float32)
        _ssd_bwd_dc_kernel[(batch * nchunks, groups, num_mn_tiles_bc)](
            x,
            B,
            C,
            dout,
            dt_eff,
            dA_cs,
            prev_states,
            seg_id_t,
            carry_in_t,
            dC,
            ddA_cs,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            P_PAD=p_pad,
            BLOCK_N=block_n_bc,
            NUM_N_TILES=num_n_tiles_bc,
            BLOCK_M=block_m_bc,
            BLOCK_K=block_k_bc,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages_bc,
        )

        # Stage B4b: group-accumulated dB + negative ddA_cs term -<B, dB_h> + state dot partials.
        dB = torch.empty(B.shape, device=device, dtype=B.dtype)
        state_dot_partial = torch.empty((batch, nchunks, heads, num_mn_tiles_bc), device=device, dtype=torch.float32)
        _ssd_bwd_db_kernel[(batch * nchunks, groups, num_mn_tiles_bc)](
            x,
            B,
            C,
            dout,
            dt_eff,
            dA_cs,
            dstates,
            seg_id_t,
            dB,
            ddA_cs,
            state_dot_partial,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            H=heads,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            N=dstate,
            P_PAD=p_pad,
            BLOCK_N=block_n_bc,
            NUM_N_TILES=num_n_tiles_bc,
            BLOCK_M=block_m_bc,
            BLOCK_K=block_k_bc,
            NUM_MN_TILES=num_mn_tiles_bc,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages_bc,
        )
        del dstates

        # Stage B5: fold end/state_dot/N-tile partials + segmented reverse cumsum of ddA_cs -> dA, ddt, ddt_bias.
        has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
        ddt = torch.empty(dt.shape, device=device, dtype=dt.dtype)
        dA_partial = torch.empty((batch, nchunks, heads), device=device, dtype=torch.float32)
        has_dt_bias = dt_bias_c is not None
        ddt_bias_partial = (
            torch.empty((batch, nchunks, heads), device=device, dtype=torch.float32) if has_dt_bias else dA_partial
        )
        block_h = max(2, min(32, _next_pow2(heads)))
        pn_blocks_pad = max(2, _next_pow2(num_pn_blocks))
        state_dot_pad = max(2, _next_pow2(num_mn_tiles_bc))
        _ssd_bwd_ddA_dt_kernel[(batch * nchunks, triton.cdiv(heads, block_h), 1)](
            dt,
            A,
            dt_bias_c if has_dt_bias else A,
            dt_eff,
            ddt_scan,
            ddA_cs,
            ddA_cs_end_partial,
            state_dot_partial,
            seg_id_t,
            ddt,
            dA_partial,
            ddt_bias_partial,
            length,
            nchunks,
            dt.stride(0),
            dt.stride(1),
            ddt.stride(0),
            ddt.stride(1),
            dt_min_val,
            dt_max_val,
            H=heads,
            L=chunk_size,
            BLOCK_H=block_h,
            NUM_N_TILES=num_n_tiles_bc,
            NUM_PN_BLOCKS=num_pn_blocks,
            PN_BLOCKS_PAD=pn_blocks_pad,
            NUM_STATE_DOT=num_mn_tiles_bc,
            STATE_DOT_PAD=state_dot_pad,
            HAS_DT_BIAS=has_dt_bias,
            DT_SOFTPLUS=dt_softplus,
            HAS_DT_MIN=has_dt_min,
            HAS_DT_MAX=has_dt_max,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=2,
        )

        dA = dA_partial.sum(dim=(0, 1)).to(ctx.a_dtype) if ctx.needs_input_grad[2] else None
        ddt_bias = (
            ddt_bias_partial.sum(dim=(0, 1)).to(ctx.dt_bias_dtype) if has_dt_bias and ctx.needs_input_grad[6] else None
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            ddt if ctx.needs_input_grad[1] else None,
            dA,
            dB if ctx.needs_input_grad[3] else None,
            dC if ctx.needs_input_grad[4] else None,
            dD,
            ddt_bias,
            None,
            None,
            None,
            None,
        )


def _reference_dt_eff(
    dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt_raw = dt.to(compute_dtype)
    if dt_bias is not None:
        dt_raw = dt_raw + dt_bias.to(compute_dtype)
    dt_unclamped = F.softplus(dt_raw) if dt_softplus else dt_raw
    has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
    dt_eff = dt_unclamped
    if has_dt_min:
        dt_eff = dt_eff.clamp(min=dt_min_val)
    if has_dt_max:
        dt_eff = dt_eff.clamp(max=dt_max_val)
    return dt_raw, dt_unclamped, dt_eff


def _reference_chunk_segments(
    seq_idx: torch.Tensor | None,
    batch: int,
    length: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-chunk local segment ids (``-1`` on padding), ``carry_in`` and ``carry_through`` flags matching Stage 1."""
    nchunks = (length + chunk_size - 1) // chunk_size
    seg_id = torch.full((batch, nchunks, chunk_size), -1, dtype=torch.int64, device=device)
    carry_in = torch.zeros((batch, nchunks), dtype=torch.bool, device=device)
    carry_through = torch.zeros((batch, nchunks), dtype=torch.bool, device=device)
    if seq_idx is None:
        for c in range(nchunks):
            valid_len = min(chunk_size, length - c * chunk_size)
            seg_id[:, c, :valid_len] = 0
            if c > 0:
                carry_in[:, c] = True
                carry_through[:, c] = True
        return seg_id, carry_in, carry_through

    seq_i64 = seq_idx.to(torch.int64)
    for b in range(batch):
        for c in range(nchunks):
            t0 = c * chunk_size
            valid_len = min(chunk_size, length - t0)
            prev_chunk_seq = int(seq_i64[b, t0 - 1].item()) if c > 0 else 0
            seg = 0
            prev_seq = int(seq_i64[b, t0].item())
            c_in = c > 0 and prev_seq == prev_chunk_seq
            all_same = c_in
            seg_id[b, c, 0] = 0
            for k in range(1, valid_len):
                cur = int(seq_i64[b, t0 + k].item())
                if cur != prev_seq:
                    seg += 1
                    all_same = False
                seg_id[b, c, k] = seg
                prev_seq = cur
            carry_in[b, c] = c_in
            carry_through[b, c] = all_same
    return seg_id, carry_in, carry_through


def _safe_exp_torch(diff: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros((), dtype=diff.dtype, device=diff.device)
    return torch.where(valid, torch.exp(torch.where(valid, diff, zero)), zero)


def mamba2_ssd_reference(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching the exact segmented ``carry_in``/``carry_through`` SSD chunk equations."""
    _check_multi_doc_cache_refusal(seq_idx, initial_states, return_final_states)
    batch, length, heads, head_dim = hidden_states.shape
    groups, dstate = B.shape[2], B.shape[3]
    heads_per_group = heads // groups
    compute_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    device = hidden_states.device

    if length == 0:
        out = hidden_states.new_empty(hidden_states.shape)
        if return_final_states:
            final = (
                initial_states.to(compute_dtype)
                if initial_states is not None
                else torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
            )
            return out, final
        return out

    nchunks = (length + chunk_size - 1) // chunk_size
    pad = nchunks * chunk_size - length
    _, _, dt_eff_flat = _reference_dt_eff(dt, dt_bias, dt_softplus, dt_limit, compute_dtype)
    A_f = A.to(compute_dtype)
    dA_flat = dt_eff_flat * A_f

    seg_id, carry_in, carry_through = _reference_chunk_segments(seq_idx, batch, length, chunk_size, device)
    if initial_states is not None:
        carry_in = carry_in.clone()
        carry_through = carry_through.clone()
        carry_in[:, 0] = True
        carry_through[:, 0] = True

    def _pad_chunk(tensor: torch.Tensor) -> torch.Tensor:
        if pad > 0:
            tensor = F.pad(tensor, (0, 0) * (tensor.ndim - 2) + (0, pad))
        return tensor.reshape(batch, nchunks, chunk_size, *tensor.shape[2:])

    x_c = _pad_chunk(hidden_states.to(compute_dtype))
    B_c = _pad_chunk(B.to(compute_dtype))
    C_c = _pad_chunk(C.to(compute_dtype))
    dt_c = _pad_chunk(dt_eff_flat).permute(0, 1, 3, 2)  # [B, C, H, L]
    dA_c = _pad_chunk(dA_flat).permute(0, 1, 3, 2)  # [B, C, H, L]

    # Stage 1: segmented intra-chunk cumsum.
    dA_cs = torch.zeros_like(dA_c)
    for c in range(nchunks):
        valid_len = min(chunk_size, length - c * chunk_size)
        acc = torch.zeros((batch, heads), dtype=compute_dtype, device=device)
        for k in range(valid_len):
            same = (
                (seg_id[:, c, k] == seg_id[:, c, k - 1]).unsqueeze(-1)
                if k > 0
                else torch.zeros((batch, 1), dtype=torch.bool, device=device)
            )
            acc = torch.where(same, acc, torch.zeros_like(acc)) + dA_c[:, c, :, k]
            dA_cs[:, c, :, k] = acc

    # Stage 2 & 3: chunk states and linear O(C) state passing.
    h_state = (
        torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
        if initial_states is None
        else initial_states.to(dtype=compute_dtype, device=device)
    )
    prev_states_list: list[torch.Tensor] = []
    for c in range(nchunks):
        prev_states_list.append(h_state)
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        k_idx = torch.arange(chunk_size, device=device)
        valid_k = k_idx <= k_last
        seg_last = seg_id[:, c, k_last : k_last + 1]
        valid_state = valid_k.unsqueeze(0) & (seg_id[:, c] == seg_last)  # [B, L]
        a_last = dA_cs[:, c, :, k_last : k_last + 1]
        weight = _safe_exp_torch(a_last - dA_cs[:, c], valid_state.unsqueeze(1)) * dt_c[:, c]  # [B, H, L]
        B_exp = B_c[:, c].repeat_interleave(heads_per_group, dim=2)  # [B, L, H, N]
        u_w = x_c[:, c] * weight.permute(0, 2, 1).unsqueeze(-1)  # [B, L, H, P]
        s_c = torch.einsum("blhp,blhn->bhpn", u_w, B_exp)

        ct = carry_through[:, c].unsqueeze(-1)  # [B, 1]
        scale = _safe_exp_torch(dA_cs[:, c, :, k_last], ct)[:, :, None, None]
        h_state = scale * h_state + s_c

    prev_states = torch.stack(prev_states_list, dim=1)  # [B, C, H, P, N]
    final_state = h_state

    # Stage 4: intra-chunk causal scan + off-diag state output + D residual.
    y_chunks: list[torch.Tensor] = []
    for c in range(nchunks):
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        idx = torch.arange(chunk_size, device=device)
        valid_k = idx <= k_last
        causal = idx[:, None] >= idx[None, :]
        same_seg = seg_id[:, c, :, None] == seg_id[:, c, None, :]
        valid_mk = valid_k[None, :, None] & valid_k[None, None, :] & causal.unsqueeze(0) & same_seg  # [B, L, L]
        diff = dA_cs[:, c, :, :, None] - dA_cs[:, c, :, None, :]  # [B, H, L, L]
        decay = _safe_exp_torch(diff, valid_mk.unsqueeze(1))  # [B, H, L, L]
        C_exp = C_c[:, c].repeat_interleave(heads_per_group, dim=2)  # [B, L, H, N]
        B_exp = B_c[:, c].repeat_interleave(heads_per_group, dim=2)  # [B, L, H, N]
        cb = torch.einsum("bmhn,bkhn->bhmk", C_exp, B_exp)
        u_c = x_c[:, c] * dt_c[:, c].permute(0, 2, 1).unsqueeze(-1)  # [B, L, H, P]
        y_diag = torch.einsum("bhmk,bkhp->bmhp", cb * decay, u_c)

        valid_off = valid_k.unsqueeze(0) & carry_in[:, c : c + 1] & (seg_id[:, c] == 0)  # [B, L]
        off_decay = _safe_exp_torch(dA_cs[:, c], valid_off.unsqueeze(1))  # [B, H, L]
        y_off = torch.einsum("bmhn,bhpn->bmhp", C_exp, prev_states[:, c]) * off_decay.permute(0, 2, 1).unsqueeze(-1)

        y_c = y_diag + y_off
        if D is not None:
            y_c = y_c + D.to(compute_dtype)[None, None, :, None] * x_c[:, c]
        y_chunks.append(y_c)

    output = torch.cat(y_chunks, dim=1)[:, :length].to(hidden_states.dtype)
    return (output, final_state) if return_final_states else output


def mamba2_ssd_reference_backward(
    grad_output: torch.Tensor,
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    """Explicit 6-stage adjoint matching the Triton backward kernels (B1..B5) in pure PyTorch for verification."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, dstate = B.shape[2], B.shape[3]
    heads_per_group = heads // groups
    compute_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    device = hidden_states.device
    nchunks = (length + chunk_size - 1) // chunk_size
    pad = nchunks * chunk_size - length

    dt_raw, dt_unclamped, dt_eff_flat = _reference_dt_eff(dt, dt_bias, dt_softplus, dt_limit, compute_dtype)
    A_f = A.to(compute_dtype)
    dA_flat = dt_eff_flat * A_f
    seg_id, carry_in, carry_through = _reference_chunk_segments(seq_idx, batch, length, chunk_size, device)

    def _pad_chunk(tensor: torch.Tensor) -> torch.Tensor:
        if pad > 0:
            tensor = F.pad(tensor, (0, 0) * (tensor.ndim - 2) + (0, pad))
        return tensor.reshape(batch, nchunks, chunk_size, *tensor.shape[2:])

    x_c = _pad_chunk(hidden_states.to(compute_dtype))
    B_c = _pad_chunk(B.to(compute_dtype))
    C_c = _pad_chunk(C.to(compute_dtype))
    dout_c = _pad_chunk(grad_output.to(compute_dtype))
    dt_c = _pad_chunk(dt_eff_flat).permute(0, 1, 3, 2)
    dA_c = _pad_chunk(dA_flat).permute(0, 1, 3, 2)

    # Forward Stage 1-3 state recompute.
    dA_cs = torch.zeros_like(dA_c)
    for c in range(nchunks):
        valid_len = min(chunk_size, length - c * chunk_size)
        acc = torch.zeros((batch, heads), dtype=compute_dtype, device=device)
        for k in range(valid_len):
            same = (
                (seg_id[:, c, k] == seg_id[:, c, k - 1]).unsqueeze(-1)
                if k > 0
                else torch.zeros((batch, 1), dtype=torch.bool, device=device)
            )
            acc = torch.where(same, acc, torch.zeros_like(acc)) + dA_c[:, c, :, k]
            dA_cs[:, c, :, k] = acc

    h_state = torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
    prev_states = torch.zeros((batch, nchunks, heads, head_dim, dstate), dtype=compute_dtype, device=device)
    for c in range(nchunks):
        prev_states[:, c] = h_state
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        valid_k = torch.arange(chunk_size, device=device) <= k_last
        valid_state = valid_k.unsqueeze(0) & (seg_id[:, c] == seg_id[:, c, k_last : k_last + 1])
        weight = (
            _safe_exp_torch(dA_cs[:, c, :, k_last : k_last + 1] - dA_cs[:, c], valid_state.unsqueeze(1)) * dt_c[:, c]
        )
        B_exp = B_c[:, c].repeat_interleave(heads_per_group, dim=2)
        s_c = torch.einsum("blhp,blhn->bhpn", x_c[:, c] * weight.permute(0, 2, 1).unsqueeze(-1), B_exp)
        scale = _safe_exp_torch(dA_cs[:, c, :, k_last], carry_through[:, c].unsqueeze(-1))[:, :, None, None]
        h_state = scale * h_state + s_c

    # Stage B1: dP_c.
    dP = torch.zeros_like(prev_states)
    for c in range(nchunks):
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        valid_k = torch.arange(chunk_size, device=device) <= k_last
        valid_off = valid_k.unsqueeze(0) & carry_in[:, c : c + 1] & (seg_id[:, c] == 0)
        off_decay = _safe_exp_torch(dA_cs[:, c], valid_off.unsqueeze(1))
        C_exp = C_c[:, c].repeat_interleave(heads_per_group, dim=2)
        dP[:, c] = torch.einsum("blhp,blhn->bhpn", dout_c[:, c] * off_decay.permute(0, 2, 1).unsqueeze(-1), C_exp)

    # Stage B2: backward state passing (in-place dP -> dS) + ddA_cs_end.
    dS = torch.zeros_like(prev_states)
    ddA_cs_end = torch.zeros((batch, nchunks, heads), dtype=compute_dtype, device=device)
    dh_next = torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
    for c in range(nchunks - 1, -1, -1):
        dS[:, c] = dh_next
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        ct = carry_through[:, c].unsqueeze(-1)
        scale = _safe_exp_torch(dA_cs[:, c, :, k_last], ct)
        ddA_cs_end[:, c] = torch.where(
            ct, scale * (dh_next * prev_states[:, c]).sum(dim=(-2, -1)), torch.zeros_like(scale)
        )
        dh_next = scale[:, :, None, None] * dh_next + dP[:, c]

    # Stage B3, B4a, B4b: dx, ddt_scan, dD, dC, dB, ddA_cs via the exact register identity.
    dx_chunks: list[torch.Tensor] = []
    dB_chunks: list[torch.Tensor] = []
    dC_chunks: list[torch.Tensor] = []
    ddt_scan = torch.zeros_like(dA_cs)
    ddA_cs = torch.zeros_like(dA_cs)
    dD_acc = torch.zeros((heads,), dtype=compute_dtype, device=device)

    for c in range(nchunks):
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        idx = torch.arange(chunk_size, device=device)
        valid_k = idx <= k_last
        causal = idx[:, None] >= idx[None, :]
        same_seg = seg_id[:, c, :, None] == seg_id[:, c, None, :]
        valid_mk = valid_k[None, :, None] & valid_k[None, None, :] & causal.unsqueeze(0) & same_seg
        valid_state = valid_k.unsqueeze(0) & (seg_id[:, c] == seg_id[:, c, k_last : k_last + 1])
        valid_off = valid_k.unsqueeze(0) & carry_in[:, c : c + 1] & (seg_id[:, c] == 0)

        decay_mk = _safe_exp_torch(dA_cs[:, c, :, :, None] - dA_cs[:, c, :, None, :], valid_mk.unsqueeze(1))
        state_decay = _safe_exp_torch(dA_cs[:, c, :, k_last : k_last + 1] - dA_cs[:, c], valid_state.unsqueeze(1))
        off_decay = _safe_exp_torch(dA_cs[:, c], valid_off.unsqueeze(1))

        B_exp = B_c[:, c].repeat_interleave(heads_per_group, dim=2)
        C_exp = C_c[:, c].repeat_interleave(heads_per_group, dim=2)
        bc = torch.einsum("bshn,bkhn->bhsk", B_exp, C_exp)  # [B, H, s, k]
        decay_sk = decay_mk.transpose(-1, -2)  # [B, H, s, k]

        # B3: du -> ddt_scan (no division by dt!), dx, dD.
        du_diag = torch.einsum("bhsk,bkhp->bshp", bc * decay_sk, dout_c[:, c])
        du_state = torch.einsum("bshn,bhpn->bshp", B_exp, dS[:, c]) * state_decay.permute(0, 2, 1).unsqueeze(-1)
        du = du_diag + du_state
        ddt_scan[:, c] = (du * x_c[:, c]).sum(dim=-1).permute(0, 2, 1)
        dx_c = du * dt_c[:, c].permute(0, 2, 1).unsqueeze(-1)
        if D is not None:
            dx_c = dx_c + D.to(compute_dtype)[None, None, :, None] * dout_c[:, c]
            dD_acc = dD_acc + (dout_c[:, c] * x_c[:, c] * valid_k[None, :, None, None]).sum(dim=(0, 1, 3))
        dx_chunks.append(dx_c)

        # B4a: per-head strict-causal dC_strict -> <C, dC_strict> for cancellation-free ddA_cs, plus s==m diagonal.
        strict_causal = idx[:, None] > idx[None, :]
        valid_mk_strict = valid_k[None, :, None] & valid_k[None, None, :] & strict_causal.unsqueeze(0) & same_seg
        decay_mk_strict = _safe_exp_torch(
            dA_cs[:, c, :, :, None] - dA_cs[:, c, :, None, :], valid_mk_strict.unsqueeze(1)
        )
        dM = torch.einsum("bmhp,bkhp->bhmk", dout_c[:, c], x_c[:, c])
        dC_strict_diag_h = torch.einsum("bhmk,bkhn->bmhn", dM * decay_mk_strict * dt_c[:, c, :, None, :], B_exp)
        dC_off_h = torch.einsum("bmhp,bhpn->bmhn", dout_c[:, c], prev_states[:, c]) * off_decay.permute(
            0, 2, 1
        ).unsqueeze(-1)
        dC_strict_h = dC_strict_diag_h + dC_off_h
        diag_w = (dout_c[:, c] * x_c[:, c]).sum(dim=-1) * dt_c[:, c].permute(0, 2, 1)  # [B, L, H]
        dC_h = dC_strict_h + diag_w.unsqueeze(-1) * B_exp
        dC_chunks.append(dC_h.reshape(batch, chunk_size, groups, heads_per_group, dstate).sum(dim=3))

        # B4b: per-head strict-upper dB_strict + s<k_last state term for cancellation-free ddA_cs, plus s==k diagonal.
        dM_T = dM.transpose(-1, -2)
        decay_sk_strict = decay_mk_strict.transpose(-1, -2)
        dB_strict_diag_h = torch.einsum("bhsk,bkhn->bshn", dM_T * decay_sk_strict * dt_c[:, c, :, :, None], C_exp)
        dB_state_h = torch.einsum("bshp,bhpn->bshn", x_c[:, c], dS[:, c]) * (dt_c[:, c] * state_decay).permute(
            0, 2, 1
        ).unsqueeze(-1)
        dB_h = dB_strict_diag_h + dB_state_h + diag_w.unsqueeze(-1) * C_exp
        dB_chunks.append(dB_h.reshape(batch, chunk_size, groups, heads_per_group, dstate).sum(dim=3))

        before_last = (idx < k_last)[None, :, None, None]
        dB_state_strict = torch.where(before_last, dB_state_h, torch.zeros_like(dB_state_h))
        ddA_cs_pos = (C_exp * dC_strict_h).sum(dim=-1).permute(0, 2, 1)  # [B, H, L]
        ddA_cs_neg = (B_exp * (dB_strict_diag_h + dB_state_strict)).sum(dim=-1).permute(0, 2, 1)  # [B, H, L]
        state_dot = (B_exp * dB_state_strict).sum(dim=(1, 3))  # [B, H]
        ddA_cs[:, c] = ddA_cs_pos - ddA_cs_neg
        ddA_cs[:, c, :, k_last] = ddA_cs[:, c, :, k_last] + state_dot + ddA_cs_end[:, c]

    # Stage B5: segmented reverse cumsum -> ddA, dA, ddt, ddt_bias.
    ddA = torch.zeros_like(ddA_cs)
    for c in range(nchunks):
        valid_len = min(chunk_size, length - c * chunk_size)
        acc = torch.zeros((batch, heads), dtype=compute_dtype, device=device)
        for k in range(valid_len - 1, -1, -1):
            same_next = (
                (seg_id[:, c, k] == seg_id[:, c, k + 1]).unsqueeze(-1)
                if k + 1 < valid_len
                else torch.zeros((batch, 1), dtype=torch.bool, device=device)
            )
            acc = torch.where(same_next, acc, torch.zeros_like(acc)) + ddA_cs[:, c, :, k]
            ddA[:, c, :, k] = acc

    dA = (ddA * dt_c).sum(dim=(0, 1, 3)).to(A.dtype)
    ddt_eff = (
        (ddt_scan + ddA * A_f[None, None, :, None]).permute(0, 1, 3, 2).reshape(batch, nchunks * chunk_size, heads)
    )
    ddt_eff = ddt_eff[:, :length]

    has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
    in_range = torch.ones_like(dt_unclamped, dtype=torch.bool)
    if has_dt_min:
        in_range = in_range & (dt_unclamped >= dt_min_val)
    if has_dt_max:
        in_range = in_range & (dt_unclamped <= dt_max_val)
    ddt_unclamped = torch.where(in_range, ddt_eff, torch.zeros_like(ddt_eff))
    ddt_raw = ddt_unclamped * torch.sigmoid(dt_raw) if dt_softplus else ddt_unclamped

    dx = torch.cat(dx_chunks, dim=1)[:, :length].to(hidden_states.dtype)
    dB = torch.cat(dB_chunks, dim=1)[:, :length].to(B.dtype)
    dC = torch.cat(dC_chunks, dim=1)[:, :length].to(C.dtype)
    ddt = ddt_raw.to(dt.dtype)
    dD = dD_acc.to(D.dtype) if D is not None else None
    ddt_bias = ddt_raw.sum(dim=(0, 1)).to(dt_bias.dtype) if dt_bias is not None else None
    return dx, ddt, dA, dB, dC, dD, ddt_bias


def mamba2_ssd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mamba-2 chunked SSD scan with per-document ``seq_idx`` isolation. Dispatches to deterministic BF16 Triton
    kernels on CUDA when supported, otherwise falls back to the exact pure-PyTorch reference."""
    if mamba2_ssd_supported(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        seq_idx=seq_idx,
        initial_states=initial_states,
        return_final_states=return_final_states,
    ):
        return _Mamba2SSD.apply(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            chunk_size,
            dt_softplus,
            dt_limit,
        )
    return mamba2_ssd_reference(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        seq_idx=seq_idx,
        initial_states=initial_states,
        return_final_states=return_final_states,
    )


def warm_mamba2_ssd_kernels(
    device: torch.device,
    heads: int,
    head_dim: int,
    dstate: int,
    groups: int,
    chunk_size: int,
    *,
    dt_dtype: torch.dtype = torch.bfloat16,
    A_dtype: torch.dtype = torch.float32,
    D_dtype: torch.dtype | None = torch.float32,
    dt_bias_dtype: torch.dtype | None = torch.float32,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> None:
    """Compile every forward and backward Triton variant for one Mamba-2 layout, for both ``seq_idx=None`` and
    packed ``seq_idx`` rows. Rank-local, zero collectives."""
    if (
        not mamba2_ssd_enabled()
        or not mamba2_ssd_triton_available()
        or device.type != "cuda"
        or not torch.cuda.is_available()
    ):
        return
    if not (
        _MIN_EXTENT <= chunk_size <= _MAX_CHUNK_SIZE
        and _MIN_EXTENT <= head_dim <= _MAX_HEAD_DIM
        and _MIN_EXTENT <= dstate <= _MAX_DSTATE
        and heads >= 1
        and groups >= 1
        and heads % groups == 0
    ):
        return
    length = 2 * chunk_size
    x = torch.zeros((1, length, heads, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    dt = torch.zeros((1, length, heads), device=device, dtype=dt_dtype, requires_grad=True)
    A = -torch.ones((heads,), device=device, dtype=A_dtype, requires_grad=True)
    B = torch.zeros((1, length, groups, dstate), device=device, dtype=torch.bfloat16, requires_grad=True)
    C = torch.zeros((1, length, groups, dstate), device=device, dtype=torch.bfloat16, requires_grad=True)
    D = torch.ones((heads,), device=device, dtype=D_dtype, requires_grad=True) if D_dtype is not None else None
    dt_bias = (
        torch.zeros((heads,), device=device, dtype=dt_bias_dtype, requires_grad=True)
        if dt_bias_dtype is not None
        else None
    )
    packed_seq_idx = torch.cat(
        [
            torch.zeros((1, chunk_size), device=device, dtype=torch.int32),
            torch.ones((1, chunk_size), device=device, dtype=torch.int32),
        ],
        dim=1,
    )
    grad_targets = [t for t in (x, dt, A, B, C, D, dt_bias) if t is not None]
    for seq_idx in (None, packed_seq_idx):
        out = mamba2_ssd(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            seq_idx=seq_idx,
        )
        torch.autograd.grad(out, grad_targets, torch.zeros_like(out))
    torch.cuda.synchronize(device)
