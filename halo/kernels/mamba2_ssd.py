"""Deterministic hybrid cuBLAS-WGMMA + Triton Mamba-2 SSD v4 kernels with native per-document isolation via
``seq_idx`` and 2-stage associative Intra-Card-CP state passing. Forward runs segmented chunk cumsum, group-packed
BF16 ``CB`` and L2-resident BF16 chunk-state WGMMA contractions, parallel Intra-Card-CP FP32 state passing into compact
BF16 ``prev_states``, cuBLAS ``y_off`` projection, and zero-spill causal chunk scan; backward computes exact
zero-atomic adjoints via parallel reverse Intra-Card-CP state passing, transposed-read ``dx``/``ddt`` with fused
``x_w`` emission, a single lower-triangular ``dCB`` + cancellation-free ``ddA_cs`` kernel, and grouped ``bmm_fp32``
contractions."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp32_matmul import bmm_fp32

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
_STATE_PASS_BLOCK_PN = 512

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


def _cp_partitions(nchunks: int) -> int:
    """Associative Intra-Card-CP partition count cutting serial state-passing depth by 4x at 4k and 8x at 16k+."""
    if nchunks >= 64:
        return 8
    if nchunks >= 16:
        return 4
    return 1


def _scan_tile_config(device: torch.device, chunk_size: int, p_pad: int) -> tuple[int, int, int]:
    """Return ``(num_stages, block_m, block_k)`` for ``_ssd_chunk_scan_fwd_kernel`` and ``_ssd_bwd_dx_ddt_kernel``.
    On Hopper (SM90) and earlier, capping ``BLOCK_M <= 32`` pins every ``tl.dot`` to synchronous MMAv2 (avoiding
    Triton Hopper WGMMA async-proxy hazards) while ``BLOCK_K <= 64`` (or ``<= 32`` when ``P > 64``) enables 2-stage
    HBM pipelining with zero register spills. Blackwell (SM100+) uses 64-row tiles when ``P <= 64``."""
    cc_major = torch.cuda.get_device_capability(device)[0]
    chunk_p2 = _next_pow2(chunk_size)
    if cc_major >= 10:
        block_m = min(64 if p_pad <= 64 else 32, chunk_p2)
        block_k = min(64 if p_pad <= 64 else 32, chunk_p2)
        return 2, block_m, block_k
    block_m = min(32, chunk_p2)
    block_k = min(64 if p_pad <= 64 else 32, chunk_p2)
    stages = 2 if cc_major >= 9 else 1
    return stages, block_m, block_k


def _dcb_tile_config(device: torch.device, chunk_size: int) -> tuple[int, int, int]:
    """Return ``(num_stages, block_m, block_k)`` for ``_ssd_bwd_dcb_ddA_kernel``. Square ``<= 32x32`` tiles hug the
    causal diagonal, keep every ``tl.dot`` on synchronous MMAv2 on SM90, and run 2-stage HBM pipelining across head
    groups at high occupancy with zero register spills."""
    cc_major = torch.cuda.get_device_capability(device)[0]
    chunk_p2 = _next_pow2(chunk_size)
    block_m = min(32, chunk_p2)
    block_k = min(32, chunk_p2)
    stages = 2 if cc_major >= 9 else 1
    return stages, block_m, block_k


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


def mamba2_ssd_packed_xbc_supported(
    hidden_states_B_C: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    heads: int,
    head_dim: int,
    groups: int,
    dstate: int,
    chunk_size: int,
    *,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> bool:
    """Whether ``mamba2_ssd_packed_xbc`` takes the zero-copy packed-``xBC`` CUDA path."""
    if type(hidden_states_B_C) not in (torch.Tensor, nn.Parameter) or hidden_states_B_C.ndim != 3:
        return False
    hp = heads * head_dim
    gn = groups * dstate
    if hidden_states_B_C.shape[2] != hp + 2 * gn:
        return False
    batch, length, _ = hidden_states_B_C.shape
    if batch < 1 or length < 1:
        return False
    if hidden_states_B_C.stride(-1) != 1:
        return False
    x = hidden_states_B_C[:, :, :hp].view(batch, length, heads, head_dim)
    B = hidden_states_B_C[:, :, hp : hp + gn].view(batch, length, groups, dstate)
    C = hidden_states_B_C[:, :, hp + gn :].view(batch, length, groups, dstate)
    return mamba2_ssd_supported(
        x,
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
    )


if triton is not None and tl is not None:

    @triton.jit
    def _safe_exp(x, valid):
        return tl.where(valid, tl.exp(tl.where(valid, x, 0.0)), 0.0)

    @triton.jit
    def _safe_softplus(z):
        large = z > 20.0
        return tl.where(large, z, tl.log(1.0 + tl.exp(tl.where(large, 0.0, z))))

    @triton.jit(do_not_specialize=["T", "nchunks", "stride_seq_b", "stride_seq_t"])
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
        A_vec = tl.load(A_ptr + h_offs, mask=in_h, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if HAS_DT_BIAS:
            bias_vec = tl.load(dt_bias_ptr + h_offs, mask=in_h, other=0.0, eviction_policy="evict_last").to(tl.float32)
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
            dt_raw = tl.load(
                dt_ptr + dt_b_base + t * stride_dtt + h_offs, mask=mask_hk, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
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

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_pack_bc_kernel(
        B_ptr,
        C_ptr,
        B_pack_ptr,
        C_pack_ptr,
        T,
        nchunks,
        stride_bb,
        stride_bt,
        stride_bg,
        stride_cb,
        stride_ct,
        stride_cg,
        G: tl.constexpr,
        L: tl.constexpr,
        N: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_bcg = tl.program_id(0).to(tl.int64)
        l_tile = tl.program_id(1)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        pid_bc = pid_bcg // G
        g = pid_bcg % G
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L

        l_offs = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)
        n_offs = tl.arange(0, N_PAD)
        t_offs = t0 + l_offs.to(tl.int64)
        in_l = l_offs < L
        valid_t = in_l & (t_offs < T_i64)
        in_n = n_offs < N

        b_base = b * stride_bb + g * stride_bg
        c_base = b * stride_cb + g * stride_cg
        b_val = tl.load(
            B_ptr + b_base + t_offs[:, None] * stride_bt + n_offs[None, :],
            mask=valid_t[:, None] & in_n[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        c_val = tl.load(
            C_ptr + c_base + t_offs[:, None] * stride_ct + n_offs[None, :],
            mask=valid_t[:, None] & in_n[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)

        out_off = (pid_bcg * L + l_offs[:, None].to(tl.int64)) * N + n_offs[None, :].to(tl.int64)
        tl.store(B_pack_ptr + out_off, b_val, mask=in_l[:, None] & in_n[None, :], eviction_policy="evict_first")
        tl.store(C_pack_ptr + out_off, c_val, mask=in_l[:, None] & in_n[None, :], eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_prep_xw_kernel(
        x_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        x_w_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        H: tl.constexpr,
        G: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        l_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        q = h % H_PER_G
        bcg = pid_bc * G + g
        t0 = c * L
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        l_offs = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)
        p_offs = tl.arange(0, P_PAD)
        t_offs = t0 + l_offs.to(tl.int64)
        in_l = l_offs < L
        valid_t = in_l & (t_offs < T_i64)
        in_p = p_offs < P

        dA_base = (pid_bc * H + h) * L
        a_last = tl.load(dA_cs_ptr + dA_base + k_last)
        if HAS_SEQ_IDX:
            seg_base = pid_bc * L
            seg_last = tl.load(seg_id_ptr + seg_base + k_last)
            seg_k = tl.load(seg_id_ptr + seg_base + l_offs, mask=valid_t, other=-2)
            valid_state = valid_t & (seg_k == seg_last)
        else:
            valid_state = valid_t

        a_k = tl.load(dA_cs_ptr + dA_base + l_offs, mask=valid_state, other=0.0)
        dt_k = tl.load(dt_eff_ptr + dA_base + l_offs, mask=valid_state, other=0.0)
        weight_k = _safe_exp(a_last - a_k, valid_state) * dt_k

        x_base = b * stride_xb + h * stride_xh
        x_val = tl.load(
            x_ptr + x_base + t_offs[:, None] * stride_xt + p_offs[None, :],
            mask=valid_state[:, None] & in_p[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        xw_val = tl.where(valid_state[:, None], x_val * weight_k[:, None], 0.0).to(tl.bfloat16)

        out_off = ((bcg * L + l_offs[:, None].to(tl.int64)) * H_PER_G + q) * P + p_offs[None, :].to(tl.int64)
        tl.store(x_w_ptr + out_off, xw_val, mask=in_l[:, None] & in_p[None, :], eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_state_passing_fwd_kernel(
        chunk_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        prev_states_ptr,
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
        if PN % 8 == 0:
            pn_offs = tl.max_contiguous(tl.multiple_of(pn_offs, 8), 8)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        h_state = tl.zeros((BLOCK_PN,), dtype=tl.float32)

        for c in range(0, nchunks):
            c_i64 = tl.full((), 0, dtype=tl.int64) + c
            bc = b * nchunks_i64 + c_i64
            state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
            tl.store(prev_states_ptr + state_off, h_state.to(prev_states_ptr.dtype.element_ty), mask=in_pn)
            if c_i64 < nchunks_i64 - 1:
                s_c = tl.load(chunk_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
                a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
                ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
                scale = _safe_exp(a_last, ct)
                h_state = scale * h_state + s_c

    @triton.jit(do_not_specialize=["T", "nchunks", "part_len"])
    def _ssd_state_passing_cp_summary_fwd_kernel(
        chunk_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        prev_states_ptr,
        S_part_ptr,
        gamma_part_ptr,
        ct_part_ptr,
        T,
        nchunks,
        part_len,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        P_CP: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        p = tl.program_id(2).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        if PN % 8 == 0:
            pn_offs = tl.max_contiguous(tl.multiple_of(pn_offs, 8), 8)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        part_len_i64 = tl.full((), 0, dtype=tl.int64) + part_len
        c_start = p * part_len_i64
        c_end = tl.minimum(c_start + part_len_i64, nchunks_i64)

        h_loc = tl.zeros((BLOCK_PN,), dtype=tl.float32)
        log_g = tl.full((), 0.0, dtype=tl.float32)
        ct_all = tl.full((), 1, dtype=tl.int32)
        zero_i32 = tl.full((), 0, dtype=tl.int32)
        one_i32 = tl.full((), 1, dtype=tl.int32)

        for step in range(0, part_len):
            c_i64 = c_start + (tl.full((), 0, dtype=tl.int64) + step)
            if c_i64 < c_end:
                bc = b * nchunks_i64 + c_i64
                state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
                if p == 0:
                    tl.store(prev_states_ptr + state_off, h_loc.to(prev_states_ptr.dtype.element_ty), mask=in_pn)
                s_c = tl.load(chunk_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
                a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
                ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
                scale = _safe_exp(a_last, ct)
                h_loc = scale * h_loc + s_c
                ct_all = tl.where((ct_all != 0) & ct, one_i32, zero_i32)
                log_g = tl.where(ct_all != 0, log_g + a_last, 0.0)

        sum_off = ((b * P_CP + p) * H + h) * PN + pn_offs.to(tl.int64)
        tl.store(S_part_ptr + sum_off, h_loc, mask=in_pn)
        if pid_pn == 0:
            meta_off = (b * P_CP + p) * H + h
            tl.store(gamma_part_ptr + meta_off, log_g)
            tl.store(ct_part_ptr + meta_off, ct_all)

    @triton.jit(do_not_specialize=["T", "nchunks", "part_len"])
    def _ssd_state_passing_cp_finalize_fwd_kernel(
        chunk_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        S_part_ptr,
        gamma_part_ptr,
        ct_part_ptr,
        prev_states_ptr,
        T,
        nchunks,
        part_len,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        P_CP: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        p = tl.program_id(2).to(tl.int64) + 1
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        part_len_i64 = tl.full((), 0, dtype=tl.int64) + part_len
        c_start = p * part_len_i64
        c_end = tl.minimum(c_start + part_len_i64, nchunks_i64)

        h_state = tl.zeros((BLOCK_PN,), dtype=tl.float32)
        for q in range(0, P_CP - 1):
            q_i64 = tl.full((), 0, dtype=tl.int64) + q
            if q_i64 < p:
                s_q = tl.load(
                    S_part_ptr + ((b * P_CP + q_i64) * H + h) * PN + pn_offs.to(tl.int64), mask=in_pn, other=0.0
                )
                meta_q = (b * P_CP + q_i64) * H + h
                g_q = tl.load(gamma_part_ptr + meta_q)
                ct_q = tl.load(ct_part_ptr + meta_q) != 0
                h_state = _safe_exp(g_q, ct_q) * h_state + s_q

        for step in range(0, part_len):
            c_i64 = c_start + (tl.full((), 0, dtype=tl.int64) + step)
            if c_i64 < c_end:
                bc = b * nchunks_i64 + c_i64
                state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
                tl.store(prev_states_ptr + state_off, h_state.to(prev_states_ptr.dtype.element_ty), mask=in_pn)
                if c_i64 < c_end - 1:
                    s_c = tl.load(chunk_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                    k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
                    a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
                    ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
                    h_state = _safe_exp(a_last, ct) * h_state + s_c

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_chunk_scan_fwd_kernel(
        x_ptr,
        CB_ptr,
        C_pack_ptr,
        prev_states_ptr,
        D_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        carry_in_ptr,
        y_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_yb,
        stride_yt,
        stride_yh,
        H: tl.constexpr,
        G: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        P_PAD: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N_OFF: tl.constexpr,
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
        bcg = pid_bc * G + g
        t0 = c * L
        m0 = m_tile * BLOCK_M

        m_offs = m0 + tl.arange(0, BLOCK_M)
        t_m = t0 + m_offs.to(tl.int64)
        valid_m = (m_offs < L) & (t_m < T_i64)
        p_offs = tl.arange(0, P_PAD)
        in_p = p_offs < P

        dA_base = (pid_bc * H + h) * L
        seg_base = pid_bc * L
        a_m = tl.load(dA_cs_ptr + dA_base + m_offs, mask=valid_m, other=0.0)
        if HAS_SEQ_IDX:
            seg_m = tl.load(seg_id_ptr + seg_base + m_offs, mask=valid_m, other=-1)
            c_in_i32 = (tl.load(carry_in_ptr + pid_bc) != 0).to(tl.int32)
            valid_off = valid_m & (c_in_i32 != 0) & (seg_m == 0)
        else:
            seg_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
            c_in_i32 = (c > 0).to(tl.int32)
            valid_off = valid_m & (c_in_i32 != 0)

        if c_in_i32 != 0:
            off_decay = _safe_exp(a_m, valid_off)
            y_off_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)
            c_base = bcg * (L * N)
            ps_base = (pid_bc * H + h) * (P * N)
            for n0 in range(0, N, BLOCK_N_OFF):
                n_offs = n0 + tl.arange(0, BLOCK_N_OFF)
                in_n = n_offs < N
                c_mn = tl.load(
                    C_pack_ptr + c_base + m_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                    mask=valid_off[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                ps_np = tl.load(
                    prev_states_ptr + ps_base + p_offs[None, :].to(tl.int64) * N + n_offs[:, None].to(tl.int64),
                    mask=in_n[:, None] & in_p[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                y_off_acc = tl.dot(c_mn, ps_np, y_off_acc)
            y_acc = tl.where(valid_off[:, None], y_off_acc * off_decay[:, None], 0.0)
        else:
            y_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)

        x_base = b * stride_xb + h * stride_xh
        cb_base = bcg * (L * L)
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

            cb_mk = tl.load(
                CB_ptr + cb_base + m_offs[:, None].to(tl.int64) * L + k_offs[None, :].to(tl.int64),
                mask=valid_mk,
                other=0.0,
            ).to(tl.float32)
            a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            dt_k = tl.load(dt_eff_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            decay = _safe_exp(a_m[:, None] - a_k[None, :], valid_mk)
            w_mk = tl.where(valid_mk, cb_mk * decay * dt_k[None, :], 0.0).to(tl.bfloat16)
            x_k = tl.load(
                x_ptr + x_base + t_k[:, None] * stride_xt + p_offs[None, :],
                mask=valid_k[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            y_acc = tl.dot(w_mk, x_k, y_acc)

        if HAS_D:
            D_h = tl.load(D_ptr + h, eviction_policy="evict_last").to(tl.float32)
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
            eviction_policy="evict_first",
        )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_bwd_prep_doutw_ddAoff_kernel(
        dout_ptr,
        C_pack_ptr,
        prev_states_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        carry_in_ptr,
        dout_w_ptr,
        ddA_cs_off_ptr,
        T,
        nchunks,
        stride_dob,
        stride_dot,
        stride_doh,
        H: tl.constexpr,
        G: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        P_PAD: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N_OFF: tl.constexpr,
        BLOCK_L: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        l_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        q = h % H_PER_G
        bcg = pid_bc * G + g
        t0 = c * L

        l_offs = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)
        p_offs = tl.arange(0, P_PAD)
        t_offs = t0 + l_offs.to(tl.int64)
        in_l = l_offs < L
        valid_t = in_l & (t_offs < T_i64)
        in_p = p_offs < P

        if HAS_SEQ_IDX:  # noqa: SIM108 - Triton constexpr branch pruning
            c_in_i32 = (tl.load(carry_in_ptr + pid_bc) != 0).to(tl.int32)
        else:
            c_in_i32 = (c > 0).to(tl.int32)

        dA_base = (pid_bc * H + h) * L
        out_off = ((bcg * L + l_offs[:, None].to(tl.int64)) * H_PER_G + q) * P + p_offs[None, :].to(tl.int64)

        if c_in_i32 != 0:
            if HAS_SEQ_IDX:
                seg_l = tl.load(seg_id_ptr + pid_bc * L + l_offs, mask=valid_t, other=-1)
                valid_off = valid_t & (seg_l == 0)
            else:
                valid_off = valid_t
            a_l = tl.load(dA_cs_ptr + dA_base + l_offs, mask=valid_off, other=0.0)
            off_decay = _safe_exp(a_l, valid_off)
            do_base = b * stride_dob + h * stride_doh
            dout_l = tl.load(
                dout_ptr + do_base + t_offs[:, None] * stride_dot + p_offs[None, :],
                mask=valid_off[:, None] & in_p[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            y_off_l = tl.zeros((BLOCK_L, P_PAD), dtype=tl.float32)
            c_base = bcg * (L * N)
            ps_base = (pid_bc * H + h) * (P * N)
            for n0 in range(0, N, BLOCK_N_OFF):
                n_offs = n0 + tl.arange(0, BLOCK_N_OFF)
                in_n = n_offs < N
                c_ln = tl.load(
                    C_pack_ptr + c_base + l_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                    mask=valid_off[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                ps_np = tl.load(
                    prev_states_ptr + ps_base + p_offs[None, :].to(tl.int64) * N + n_offs[:, None].to(tl.int64),
                    mask=in_n[:, None] & in_p[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                y_off_l = tl.dot(c_ln, ps_np, y_off_l)
            dw_f32 = tl.where(valid_off[:, None], dout_l * off_decay[:, None], 0.0)
            ddA_off_l = tl.where(valid_off, tl.sum(dw_f32 * y_off_l, axis=1), 0.0)
            tl.store(dout_w_ptr + out_off, dw_f32.to(tl.bfloat16), mask=in_l[:, None] & in_p[None, :])
            tl.store(ddA_cs_off_ptr + dA_base + l_offs.to(tl.int64), ddA_off_l, mask=in_l)
        else:
            tl.store(
                dout_w_ptr + out_off, tl.zeros((BLOCK_L, P_PAD), dtype=tl.bfloat16), mask=in_l[:, None] & in_p[None, :]
            )
            tl.store(ddA_cs_off_ptr + dA_base + l_offs.to(tl.int64), tl.zeros((BLOCK_L,), dtype=tl.float32), mask=in_l)

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_state_passing_bwd_kernel(
        dP_ptr,
        prev_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        dS_ptr,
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

            tl.store(dS_ptr + state_off, dh_next.to(dS_ptr.dtype.element_ty), mask=in_pn)
            dp_c = tl.load(dP_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)

            k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
            a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
            ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
            scale = _safe_exp(a_last, ct)

            h_c = tl.load(prev_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
            ddA_part = tl.where(ct, scale * tl.sum(dh_next * h_c, axis=0), 0.0)
            tl.store(ddA_cs_end_partial_ptr + (bc * H + h) * NUM_PN_BLOCKS + pid_pn, ddA_part)

            dh_next = scale * dh_next + dp_c

    @triton.jit(do_not_specialize=["T", "nchunks", "part_len"])
    def _ssd_state_passing_cp_summary_bwd_kernel(
        dP_ptr,
        prev_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        dS_ptr,
        ddA_cs_end_partial_ptr,
        dS_part_ptr,
        gamma_part_ptr,
        ct_part_ptr,
        T,
        nchunks,
        part_len,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        NUM_PN_BLOCKS: tl.constexpr,
        P_CP: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        p = tl.program_id(2).to(tl.int64) + 1
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        part_len_i64 = tl.full((), 0, dtype=tl.int64) + part_len
        c_start = p * part_len_i64
        c_end = tl.minimum(c_start + part_len_i64, nchunks_i64)

        dh_loc = tl.zeros((BLOCK_PN,), dtype=tl.float32)
        log_g = tl.full((), 0.0, dtype=tl.float32)
        ct_all = tl.full((), 1, dtype=tl.int32)
        zero_i32 = tl.full((), 0, dtype=tl.int32)
        one_i32 = tl.full((), 1, dtype=tl.int32)

        for step in range(0, part_len):
            c_i64 = c_end - 1 - (tl.full((), 0, dtype=tl.int64) + step)
            if c_i64 >= c_start:
                bc = b * nchunks_i64 + c_i64
                state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
                k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
                a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
                ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
                scale = _safe_exp(a_last, ct)
                if p == P_CP - 1:
                    tl.store(dS_ptr + state_off, dh_loc.to(dS_ptr.dtype.element_ty), mask=in_pn)
                    h_c = tl.load(prev_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                    ddA_part = tl.where(ct, scale * tl.sum(dh_loc * h_c, axis=0), 0.0)
                    tl.store(ddA_cs_end_partial_ptr + (bc * H + h) * NUM_PN_BLOCKS + pid_pn, ddA_part)
                dp_c = tl.load(dP_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                dh_loc = scale * dh_loc + dp_c
                ct_all = tl.where((ct_all != 0) & ct, one_i32, zero_i32)
                log_g = tl.where(ct_all != 0, log_g + a_last, 0.0)

        sum_off = ((b * P_CP + p) * H + h) * PN + pn_offs.to(tl.int64)
        tl.store(dS_part_ptr + sum_off, dh_loc, mask=in_pn)
        if pid_pn == 0:
            meta_off = (b * P_CP + p) * H + h
            tl.store(gamma_part_ptr + meta_off, log_g)
            tl.store(ct_part_ptr + meta_off, ct_all)

    @triton.jit(do_not_specialize=["T", "nchunks", "part_len"])
    def _ssd_state_passing_cp_finalize_bwd_kernel(
        dP_ptr,
        prev_states_ptr,
        dA_cs_ptr,
        carry_through_ptr,
        dS_part_ptr,
        gamma_part_ptr,
        ct_part_ptr,
        dS_ptr,
        ddA_cs_end_partial_ptr,
        T,
        nchunks,
        part_len,
        H: tl.constexpr,
        L: tl.constexpr,
        PN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
        NUM_PN_BLOCKS: tl.constexpr,
        P_CP: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1).to(tl.int64)
        p = tl.program_id(2).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        pn_offs = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        in_pn = pn_offs < PN

        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        part_len_i64 = tl.full((), 0, dtype=tl.int64) + part_len
        c_start = p * part_len_i64
        c_end = tl.minimum(c_start + part_len_i64, nchunks_i64)

        dh_next = tl.zeros((BLOCK_PN,), dtype=tl.float32)
        for step_q in range(0, P_CP - 1):
            q_i64 = (P_CP - 1) - (tl.full((), 0, dtype=tl.int64) + step_q)
            if q_i64 > p:
                ds_q = tl.load(
                    dS_part_ptr + ((b * P_CP + q_i64) * H + h) * PN + pn_offs.to(tl.int64), mask=in_pn, other=0.0
                )
                meta_q = (b * P_CP + q_i64) * H + h
                g_q = tl.load(gamma_part_ptr + meta_q)
                ct_q = tl.load(ct_part_ptr + meta_q) != 0
                dh_next = _safe_exp(g_q, ct_q) * dh_next + ds_q

        for step in range(0, part_len):
            c_i64 = c_end - 1 - (tl.full((), 0, dtype=tl.int64) + step)
            if c_i64 >= c_start:
                bc = b * nchunks_i64 + c_i64
                state_off = (bc * H + h) * PN + pn_offs.to(tl.int64)
                tl.store(dS_ptr + state_off, dh_next.to(dS_ptr.dtype.element_ty), mask=in_pn)
                k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - c_i64 * L)
                a_last = tl.load(dA_cs_ptr + (bc * H + h) * L + k_last)
                ct = tl.load(carry_through_ptr + bc) != 0 if HAS_SEQ_IDX else c_i64 > 0
                scale = _safe_exp(a_last, ct)
                h_c = tl.load(prev_states_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                ddA_part = tl.where(ct, scale * tl.sum(dh_next * h_c, axis=0), 0.0)
                tl.store(ddA_cs_end_partial_ptr + (bc * H + h) * NUM_PN_BLOCKS + pid_pn, ddA_part)
                if c_i64 > c_start:
                    dp_c = tl.load(dP_ptr + state_off, mask=in_pn, other=0.0).to(tl.float32)
                    dh_next = scale * dh_next + dp_c

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_bwd_dx_ddt_kernel(
        x_ptr,
        CB_ptr,
        B_pack_ptr,
        dS_ptr,
        D_ptr,
        dout_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        dx_ptr,
        x_w_ptr,
        ddt_scan_ptr,
        ddA_cs_state_neg_ptr,
        state_dot_partial_ptr,
        dD_partial_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_dxb,
        stride_dxt,
        stride_dxh,
        H: tl.constexpr,
        G: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        P_PAD: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N_OFF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        WRITE_XW: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        m_tile = tl.program_id(2)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        g = h // H_PER_G
        q = h % H_PER_G
        bcg = pid_bc * G + g
        t0 = c * L
        s0 = m_tile * BLOCK_M
        k_last = tl.minimum(tl.full((), L - 1, dtype=tl.int64), T_i64 - 1 - t0)

        s_offs = s0 + tl.arange(0, BLOCK_M)
        t_s = t0 + s_offs.to(tl.int64)
        valid_s = (s_offs < L) & (t_s < T_i64)
        p_offs = tl.arange(0, P_PAD)
        in_p = p_offs < P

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

        state_decay = _safe_exp(a_last - a_s, valid_state)
        if c < nchunks_i64 - 1:
            du_state_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)
            b_base = bcg * (L * N)
            ds_base = (pid_bc * H + h) * (P * N)
            for n0 in range(0, N, BLOCK_N_OFF):
                n_offs = n0 + tl.arange(0, BLOCK_N_OFF)
                in_n = n_offs < N
                b_sn = tl.load(
                    B_pack_ptr + b_base + s_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                    mask=valid_state[:, None] & in_n[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                ds_np = tl.load(
                    dS_ptr + ds_base + p_offs[None, :].to(tl.int64) * N + n_offs[:, None].to(tl.int64),
                    mask=in_n[:, None] & in_p[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                du_state_acc = tl.dot(b_sn, ds_np, du_state_acc)
            du_acc = tl.where(valid_state[:, None], du_state_acc * state_decay[:, None], 0.0)
        else:
            du_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)

        # Fold state-term ddA_cs_state_neg and state_dot_partial via associativity (<B, dB_state> == <x*dt, du_state>).
        x_base = b * stride_xb + h * stride_xh
        x_s0 = tl.load(
            x_ptr + x_base + t_s[:, None] * stride_xt + p_offs[None, :],
            mask=valid_s[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dt_s = tl.load(dt_eff_ptr + dA_base + s_offs, mask=valid_s, other=0.0)
        if WRITE_XW:
            xw_s = tl.where(valid_state[:, None], x_s0 * (state_decay * dt_s)[:, None], 0.0).to(
                x_w_ptr.dtype.element_ty
            )
            tl.store(
                x_w_ptr + ((bcg * L + s_offs[:, None].to(tl.int64)) * H_PER_G + q) * P + p_offs[None, :].to(tl.int64),
                xw_s,
                mask=(s_offs[:, None] < L) & in_p[None, :],
            )
        is_before_last = valid_state & (s_offs.to(tl.int64) < k_last)
        ddA_st_neg = tl.where(is_before_last, tl.sum(du_acc * x_s0, axis=1) * dt_s, 0.0)
        tl.store(ddA_cs_state_neg_ptr + dA_base + s_offs.to(tl.int64), ddA_st_neg, mask=s_offs < L)
        tl.store(
            state_dot_partial_ptr + (pid_bc * H + h) * NUM_M_TILES + m_tile.to(tl.int64),
            tl.sum(ddA_st_neg, axis=0),
        )

        do_base = b * stride_dob + h * stride_doh
        cb_base = bcg * (L * L)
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

            bc_sk = tl.load(
                CB_ptr + cb_base + k_offs[None, :].to(tl.int64) * L + s_offs[:, None].to(tl.int64),
                mask=valid_sk,
                other=0.0,
            ).to(tl.float32)
            a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
            decay = _safe_exp(a_k[None, :] - a_s[:, None], valid_sk)
            w_sk = tl.where(valid_sk, bc_sk * decay, 0.0).to(tl.bfloat16)
            dout_k = tl.load(
                dout_ptr + do_base + t_k[:, None] * stride_dot + p_offs[None, :],
                mask=valid_k[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            du_acc = tl.dot(w_sk, dout_k, du_acc)

        x_s = tl.load(
            x_ptr + x_base + t_s[:, None] * stride_xt + p_offs[None, :],
            mask=valid_s[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.float32)

        ddt_scan_s = tl.where(valid_s, tl.sum(du_acc * x_s, axis=1), 0.0)
        tl.store(ddt_scan_ptr + dA_base + s_offs, ddt_scan_s, mask=s_offs < L)

        dx_s = du_acc * dt_s[:, None]
        if HAS_D:
            dout_s = tl.load(
                dout_ptr + do_base + t_s[:, None] * stride_dot + p_offs[None, :],
                mask=valid_s[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            D_h = tl.load(D_ptr + h, eviction_policy="evict_last").to(tl.float32)
            dx_s = dx_s + D_h * dout_s
            dD_tile = tl.sum(dout_s * x_s)
            tl.store(dD_partial_ptr + (pid_bc * H + h) * NUM_M_TILES + m_tile.to(tl.int64), dD_tile)

        dx_base = b * stride_dxb + h * stride_dxh
        tl.store(
            dx_ptr + dx_base + t_s[:, None] * stride_dxt + p_offs[None, :],
            dx_s.to(dx_ptr.dtype.element_ty),
            mask=valid_s[:, None] & in_p[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_bwd_dcb_ddA_kernel(
        x_ptr,
        dout_ptr,
        CB_ptr,
        dt_eff_ptr,
        dA_cs_ptr,
        seg_id_ptr,
        dCB_g_ptr,
        ddA_pos_partial_ptr,
        ddA_neg_partial_ptr,
        T,
        nchunks,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_dob,
        stride_dot,
        stride_doh,
        H: tl.constexpr,
        G: tl.constexpr,
        H_PER_G: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        NUM_K_TILES: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        pid_mk = tl.program_id(2)
        m_tile = pid_mk // NUM_K_TILES
        k_tile = pid_mk % NUM_K_TILES
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        bcg = pid_bc * G + g
        t0 = c * L
        m0 = m_tile * BLOCK_M
        k0 = k_tile * BLOCK_K

        m_offs = m0 + tl.arange(0, BLOCK_M)
        k_offs = k0 + tl.arange(0, BLOCK_K)
        cb_base = bcg * (L * L)

        if k0 >= m0 + BLOCK_M:
            zeros_mk = tl.zeros((BLOCK_M, BLOCK_K), dtype=dCB_g_ptr.dtype.element_ty)
            tl.store(
                dCB_g_ptr + cb_base + m_offs[:, None].to(tl.int64) * L + k_offs[None, :].to(tl.int64),
                zeros_mk,
                mask=(m_offs[:, None] < L) & (k_offs[None, :] < L),
            )
            zeros_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
            zeros_k = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for q in range(0, H_PER_G):
                h = g * H_PER_G + q
                pos_off = ((pid_bc * H + h) * NUM_K_TILES + k_tile.to(tl.int64)) * L
                neg_off = ((pid_bc * H + h) * NUM_M_TILES + m_tile.to(tl.int64)) * L
                tl.store(ddA_pos_partial_ptr + pos_off + m_offs.to(tl.int64), zeros_m, mask=m_offs < L)
                tl.store(ddA_neg_partial_ptr + neg_off + k_offs.to(tl.int64), zeros_k, mask=k_offs < L)
        else:
            t_m = t0 + m_offs.to(tl.int64)
            t_k = t0 + k_offs.to(tl.int64)
            valid_m = (m_offs < L) & (t_m < T_i64)
            valid_k = (k_offs < L) & (t_k < T_i64)
            p_offs = tl.arange(0, P_PAD)
            in_p = p_offs < P
            causal = m_offs[:, None] >= k_offs[None, :]
            strict_causal = m_offs[:, None] > k_offs[None, :]

            if HAS_SEQ_IDX:
                seg_base = pid_bc * L
                seg_m = tl.load(seg_id_ptr + seg_base + m_offs, mask=valid_m, other=-1)
                seg_k = tl.load(seg_id_ptr + seg_base + k_offs, mask=valid_k, other=-2)
                same_seg = seg_m[:, None] == seg_k[None, :]
                valid_mk = valid_m[:, None] & valid_k[None, :] & causal & same_seg
                valid_mk_strict = valid_m[:, None] & valid_k[None, :] & strict_causal & same_seg
            else:
                valid_mk = valid_m[:, None] & valid_k[None, :] & causal
                valid_mk_strict = valid_m[:, None] & valid_k[None, :] & strict_causal

            CB_tile = tl.load(
                CB_ptr + cb_base + m_offs[:, None].to(tl.int64) * L + k_offs[None, :].to(tl.int64),
                mask=valid_mk_strict,
                other=0.0,
            ).to(tl.float32)

            x_b_base = b * stride_xb
            do_b_base = b * stride_dob
            dCB_group = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

            for q in range(0, H_PER_G):
                h = g * H_PER_G + q
                dA_base = (pid_bc * H + h) * L
                dout_m = tl.load(
                    dout_ptr + do_b_base + h * stride_doh + t_m[:, None] * stride_dot + p_offs[None, :],
                    mask=valid_m[:, None] & in_p[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                x_k_T = tl.load(
                    x_ptr + x_b_base + h * stride_xh + t_k[None, :] * stride_xt + p_offs[:, None],
                    mask=in_p[:, None] & valid_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                dM = tl.dot(dout_m, x_k_T)
                a_m = tl.load(dA_cs_ptr + dA_base + m_offs, mask=valid_m, other=0.0)
                a_k = tl.load(dA_cs_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                dt_k = tl.load(dt_eff_ptr + dA_base + k_offs, mask=valid_k, other=0.0)
                decay = _safe_exp(a_m[:, None] - a_k[None, :], valid_mk)
                dCB_h = tl.where(valid_mk, dM * dt_k[None, :] * decay, 0.0)
                dCB_group = dCB_group + dCB_h

                # Exclude m == k diagonal from ddA_cs to avoid catastrophic cancellation when decay << 1.
                E_h = tl.where(valid_mk_strict, dCB_h * CB_tile, 0.0)
                pos_off = ((pid_bc * H + h) * NUM_K_TILES + k_tile.to(tl.int64)) * L
                neg_off = ((pid_bc * H + h) * NUM_M_TILES + m_tile.to(tl.int64)) * L
                tl.store(ddA_pos_partial_ptr + pos_off + m_offs.to(tl.int64), tl.sum(E_h, axis=1), mask=m_offs < L)
                tl.store(ddA_neg_partial_ptr + neg_off + k_offs.to(tl.int64), tl.sum(E_h, axis=0), mask=k_offs < L)

            tl.store(
                dCB_g_ptr + cb_base + m_offs[:, None].to(tl.int64) * L + k_offs[None, :].to(tl.int64),
                dCB_group.to(dCB_g_ptr.dtype.element_ty),
                mask=(m_offs[:, None] < L) & (k_offs[None, :] < L),
            )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_unpack_bc_kernel(
        dB_acc_ptr,
        dC_acc_ptr,
        dB_ptr,
        dC_ptr,
        T,
        nchunks,
        stride_dbb,
        stride_dbt,
        stride_dbg,
        stride_dcb,
        stride_dct,
        stride_dcg,
        G: tl.constexpr,
        L: tl.constexpr,
        N: tl.constexpr,
        N_PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        WRITE_DB: tl.constexpr,
        WRITE_DC: tl.constexpr,
    ):
        pid_bcg = tl.program_id(0).to(tl.int64)
        l_tile = tl.program_id(1)
        nchunks_i64 = tl.full((), 0, dtype=tl.int64) + nchunks
        T_i64 = tl.full((), 0, dtype=tl.int64) + T
        pid_bc = pid_bcg // G
        g = pid_bcg % G
        b = pid_bc // nchunks_i64
        c = pid_bc % nchunks_i64
        t0 = c * L

        l_offs = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)
        n_offs = tl.arange(0, N_PAD)
        t_offs = t0 + l_offs.to(tl.int64)
        valid_t = (l_offs < L) & (t_offs < T_i64)
        in_n = n_offs < N
        src_off = (pid_bcg * L + l_offs[:, None].to(tl.int64)) * N + n_offs[None, :].to(tl.int64)

        if WRITE_DB:
            db_val = tl.load(dB_acc_ptr + src_off, mask=valid_t[:, None] & in_n[None, :], other=0.0)
            db_base = b * stride_dbb + g * stride_dbg
            tl.store(
                dB_ptr + db_base + t_offs[:, None] * stride_dbt + n_offs[None, :],
                db_val.to(dB_ptr.dtype.element_ty),
                mask=valid_t[:, None] & in_n[None, :],
            )
        if WRITE_DC:
            dc_val = tl.load(dC_acc_ptr + src_off, mask=valid_t[:, None] & in_n[None, :], other=0.0)
            dc_base = b * stride_dcb + g * stride_dcg
            tl.store(
                dC_ptr + dc_base + t_offs[:, None] * stride_dct + n_offs[None, :],
                dc_val.to(dC_ptr.dtype.element_ty),
                mask=valid_t[:, None] & in_n[None, :],
            )

    @triton.jit(do_not_specialize=["T", "nchunks"])
    def _ssd_bwd_ddA_dt_kernel(
        dt_ptr,
        A_ptr,
        dt_bias_ptr,
        dt_eff_ptr,
        ddt_scan_ptr,
        ddA_pos_partial_ptr,
        ddA_neg_partial_ptr,
        ddA_cs_off_ptr,
        ddA_cs_state_neg_ptr,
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
        NUM_K_TILES: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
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
        A_vec = tl.load(A_ptr + h_offs, mask=in_h, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if HAS_DT_BIAS:
            bias_vec = tl.load(dt_bias_ptr + h_offs, mask=in_h, other=0.0, eviction_policy="evict_last").to(tl.float32)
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
        ddA_pos_base = (pid_bc * H + h_offs.to(tl.int64)) * (NUM_K_TILES * L)
        ddA_neg_base = (pid_bc * H + h_offs.to(tl.int64)) * (NUM_M_TILES * L)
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
            ddA_pos_k = tl.load(ddA_cs_off_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            for kt in tl.static_range(0, NUM_K_TILES):
                ddA_pos_k = ddA_pos_k + tl.load(
                    ddA_pos_partial_ptr + ddA_pos_base + kt * L + k_i64, mask=mask_hk, other=0.0
                )
            ddA_neg_k = tl.load(ddA_cs_state_neg_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            for mt in tl.static_range(0, NUM_M_TILES):
                ddA_neg_k = ddA_neg_k + tl.load(
                    ddA_neg_partial_ptr + ddA_neg_base + mt * L + k_i64, mask=mask_hk, other=0.0
                )
            ddA_cs_k = (ddA_pos_k - ddA_neg_k) + tl.where(in_h & (k_i64 == k_last), ddA_cs_end_vec, 0.0)
            ddA_k = tl.where(in_h & same_as_next, acc, 0.0) + ddA_cs_k
            acc = tl.where(mask_hk, ddA_k, 0.0)

            dt_eff_k = tl.load(dt_eff_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            dA_part = dA_part + tl.where(mask_hk, ddA_k * dt_eff_k, 0.0)

            ddt_scan_k = tl.load(ddt_scan_ptr + dA_base + k_i64, mask=mask_hk, other=0.0)
            ddt_eff_k = ddt_scan_k + ddA_k * A_vec

            dt_raw = tl.load(
                dt_ptr + dt_b_base + t * stride_dtt + h_offs, mask=mask_hk, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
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

    @triton.jit(do_not_specialize=["bc_total"])
    def _ssd_bwd_reduce_head_grads_kernel(
        dA_partial_ptr,
        ddt_bias_partial_ptr,
        dD_partial_ptr,
        dA_out_ptr,
        ddt_bias_out_ptr,
        dD_out_ptr,
        bc_total,
        H: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        M_TILES_PAD: tl.constexpr,
        BLOCK_BC: tl.constexpr,
        WRITE_DA: tl.constexpr,
        WRITE_DDT_BIAS: tl.constexpr,
        WRITE_DD: tl.constexpr,
    ):
        """Fuse the 3 tiny per-head backward partial reductions (``dA``, ``ddt_bias``, ``dD``) + target-dtype casts
        into one single launch (eliminating 2 extra kernels + 2 ``aten::to`` calls per Mamba layer)."""
        h = tl.program_id(0).to(tl.int64)
        bc_total_i64 = tl.full((), 0, dtype=tl.int64) + bc_total
        da_acc = tl.full((), 0.0, dtype=tl.float32)
        db_acc = tl.full((), 0.0, dtype=tl.float32)
        dd_acc = tl.full((), 0.0, dtype=tl.float32)
        mt_offs = tl.arange(0, M_TILES_PAD).to(tl.int64)
        in_mt = mt_offs < NUM_M_TILES

        for bc0 in range(0, bc_total, BLOCK_BC):
            bc_offs = bc0 + tl.arange(0, BLOCK_BC).to(tl.int64)
            valid_bc = bc_offs < bc_total_i64
            base_h = bc_offs * H + h
            if WRITE_DA:
                da_acc = da_acc + tl.sum(tl.load(dA_partial_ptr + base_h, mask=valid_bc, other=0.0), axis=0)
            if WRITE_DDT_BIAS:
                db_acc = db_acc + tl.sum(tl.load(ddt_bias_partial_ptr + base_h, mask=valid_bc, other=0.0), axis=0)
            if WRITE_DD:
                dd_vals = tl.load(
                    dD_partial_ptr + base_h[:, None] * NUM_M_TILES + mt_offs[None, :],
                    mask=valid_bc[:, None] & in_mt[None, :],
                    other=0.0,
                )
                dd_acc = dd_acc + tl.sum(tl.sum(dd_vals, axis=1), axis=0)

        if WRITE_DA:
            tl.store(dA_out_ptr + h, da_acc.to(dA_out_ptr.dtype.element_ty))
        if WRITE_DDT_BIAS:
            tl.store(ddt_bias_out_ptr + h, db_acc.to(ddt_bias_out_ptr.dtype.element_ty))
        if WRITE_DD:
            tl.store(dD_out_ptr + h, dd_acc.to(dD_out_ptr.dtype.element_ty))


_DUMMY_I32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_dummy_i32(device: torch.device) -> torch.Tensor:
    """Return a reusable 1-element int32 placeholder on ``device`` (avoiding per-layer dummy allocations)."""
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return torch.empty((1,), device=device, dtype=torch.int32)
    buf = _DUMMY_I32_CACHE.get(device)
    if buf is None:
        buf = torch.zeros((1,), device=device, dtype=torch.int32)
        _DUMMY_I32_CACHE[device] = buf
    return buf


def _as_contig_fp32_1d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    return t.contiguous().float()


def _mamba2_ssd_fwd_impl(
    x: torch.Tensor,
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
) -> tuple[torch.Tensor, tuple]:
    """Run forward Stages F1..F4 under autocast-off and return ``(y, saved_state)``."""
    device = x.device
    with torch.autocast(device.type, enabled=False):
        # Normalize tiny 1-D [H] vectors to fp32 without redundant aten::to/copy_ when already contiguous fp32.
        A_f32 = _as_contig_fp32_1d(A)
        D_f32 = None if D is None else _as_contig_fp32_1d(D)
        dt_bias_f32 = None if dt_bias is None else _as_contig_fp32_1d(dt_bias)

        batch, length, heads, head_dim = x.shape
        groups, dstate = B.shape[2], B.shape[3]
        heads_per_group = heads // groups
        nchunks = (length + chunk_size - 1) // chunk_size
        bcg = batch * nchunks * groups
        p_pad = max(_MIN_EXTENT, _next_pow2(head_dim))
        n_pad = max(_MIN_EXTENT, _next_pow2(dstate))
        block_n_off = max(_MIN_EXTENT, min(64, n_pad))
        block_l = max(_MIN_EXTENT, min(32, _next_pow2(chunk_size)))
        num_l_tiles = triton.cdiv(chunk_size, block_l)
        stages_scan, block_m_scan, block_k_scan = _scan_tile_config(device, chunk_size, p_pad)

        has_seq_idx = seq_idx is not None
        if has_seq_idx:
            seq_idx_i32 = seq_idx if seq_idx.dtype == torch.int32 else seq_idx.to(torch.int32)
            seq_idx_i32 = _ensure_last_contig(seq_idx_i32)
            seg_id = torch.empty((batch, nchunks, chunk_size), device=device, dtype=torch.int32)
            carry_in = torch.empty((batch, nchunks), device=device, dtype=torch.int32)
            carry_through = torch.empty((batch, nchunks), device=device, dtype=torch.int32)
            seq_b, seq_t = seq_idx_i32.stride(0), seq_idx_i32.stride(1)
        else:
            dummy_i32 = _get_dummy_i32(device)
            seq_idx_i32 = dummy_i32
            seg_id = dummy_i32
            carry_in = dummy_i32
            carry_through = dummy_i32
            seq_b, seq_t = 0, 0

        has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
        dt_eff = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        dA_cs = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)

        # Stage F1: segmented dt + dA cumsum (block_h <= 16 doubles CTA wave occupancy on 132-SM GPUs).
        block_h = max(2, min(16, _next_pow2(heads)))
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

        # Stage F2: pack group B/C, compute L2-resident BF16 CB and chunk_states via Hopper cuBLAS WGMMA (fp32 accum).
        B_pack = torch.empty((bcg, chunk_size, dstate), device=device, dtype=x.dtype)
        C_pack = torch.empty((bcg, chunk_size, dstate), device=device, dtype=x.dtype)
        _ssd_pack_bc_kernel[(bcg, num_l_tiles, 1)](
            B,
            C,
            B_pack,
            C_pack,
            length,
            nchunks,
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            G=groups,
            L=chunk_size,
            N=dstate,
            N_PAD=n_pad,
            BLOCK_L=block_l,
            num_warps=4,
        )
        CB = torch.bmm(C_pack, B_pack.transpose(1, 2))

        x_w = torch.empty((bcg, chunk_size, heads_per_group * head_dim), device=device, dtype=x.dtype)
        _ssd_prep_xw_kernel[(batch * nchunks, heads, num_l_tiles)](
            x,
            dt_eff,
            dA_cs,
            seg_id,
            x_w,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            H=heads,
            G=groups,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            P_PAD=p_pad,
            BLOCK_L=block_l,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
        )
        chunk_states = torch.bmm(x_w.transpose(1, 2), B_pack)
        del x_w

        # Stage F3: FP32 state-passing scan (2-stage associative Intra-Card-CP when nchunks >= 16) -> BF16 prev_states.
        prev_states = torch.empty((batch, nchunks, heads, head_dim, dstate), device=device, dtype=x.dtype)
        pn = head_dim * dstate
        num_pn_blocks = triton.cdiv(pn, _STATE_PASS_BLOCK_PN)
        p_cp = _cp_partitions(nchunks)
        if p_cp == 1:
            _ssd_state_passing_fwd_kernel[(batch * heads, num_pn_blocks, 1)](
                chunk_states,
                dA_cs,
                carry_through,
                prev_states,
                length,
                nchunks,
                H=heads,
                L=chunk_size,
                PN=pn,
                BLOCK_PN=_STATE_PASS_BLOCK_PN,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=4,
            )
        else:
            part_len = triton.cdiv(nchunks, p_cp)
            S_part = torch.empty((batch, p_cp, heads, pn), device=device, dtype=torch.float32)
            gamma_part = torch.empty((batch, p_cp, heads), device=device, dtype=torch.float32)
            ct_part = torch.empty((batch, p_cp, heads), device=device, dtype=torch.int32)
            _ssd_state_passing_cp_summary_fwd_kernel[(batch * heads, num_pn_blocks, p_cp - 1)](
                chunk_states,
                dA_cs,
                carry_through,
                prev_states,
                S_part,
                gamma_part,
                ct_part,
                length,
                nchunks,
                part_len,
                H=heads,
                L=chunk_size,
                PN=pn,
                BLOCK_PN=_STATE_PASS_BLOCK_PN,
                P_CP=p_cp,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=4,
            )
            _ssd_state_passing_cp_finalize_fwd_kernel[(batch * heads, num_pn_blocks, p_cp - 1)](
                chunk_states,
                dA_cs,
                carry_through,
                S_part,
                gamma_part,
                ct_part,
                prev_states,
                length,
                nchunks,
                part_len,
                H=heads,
                L=chunk_size,
                PN=pn,
                BLOCK_PN=_STATE_PASS_BLOCK_PN,
                P_CP=p_cp,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=4,
            )
            del S_part, gamma_part, ct_part
        del chunk_states

        # Stage F4: fused C_pack @ prev_states^T + zero-spill causal chunk scan over shared CB (no y_off_raw HBM).
        y = torch.empty(x.shape, device=device, dtype=x.dtype)
        num_m_tiles_scan = triton.cdiv(chunk_size, block_m_scan)
        _ssd_chunk_scan_fwd_kernel[(batch * nchunks, heads, num_m_tiles_scan)](
            x,
            CB,
            C_pack,
            prev_states,
            D_f32 if D_f32 is not None else A_f32,
            dt_eff,
            dA_cs,
            seg_id,
            carry_in,
            y,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            H=heads,
            G=groups,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            P_PAD=p_pad,
            N=dstate,
            BLOCK_N_OFF=block_n_off,
            BLOCK_M=block_m_scan,
            BLOCK_K=block_k_scan,
            HAS_D=D_f32 is not None,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages_scan,
        )

    saved = (
        x,
        dt,
        A_f32,
        B_pack,
        C_pack,
        CB,
        D_f32,
        dt_bias_f32,
        dt_eff,
        dA_cs,
        prev_states,
        seg_id if has_seq_idx else None,
        carry_in if has_seq_idx else None,
        carry_through if has_seq_idx else None,
    )
    return y, saved


def _mamba2_ssd_bwd_impl(
    grad_output: torch.Tensor,
    saved: tuple,
    *,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    a_dtype: torch.dtype,
    d_dtype: torch.dtype | None,
    dt_bias_dtype: torch.dtype | None,
    need_dx: bool,
    need_ddt: bool,
    need_dA: bool,
    need_dB: bool,
    need_dC: bool,
    need_dD: bool,
    need_ddt_bias: bool,
    dx_out: torch.Tensor | None = None,
    dB_out: torch.Tensor | None = None,
    dC_out: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run backward Stages B1..B5 under autocast-off, writing ``dx``/``dB``/``dC`` into caller-provided buffers when
    supplied (e.g., zero-copy packed ``dxBC`` slices)."""
    (
        x,
        dt,
        A,
        B_pack,
        C_pack,
        CB,
        D_c,
        dt_bias_c,
        dt_eff,
        dA_cs,
        prev_states,
        seg_id,
        carry_in,
        carry_through,
    ) = saved
    device = x.device
    with torch.autocast(device.type, enabled=False):
        dout_typed = grad_output if grad_output.dtype == x.dtype else grad_output.to(x.dtype)
        dout = _ensure_last_contig(dout_typed)
        batch, length, heads, head_dim = x.shape
        dstate = B_pack.shape[2]
        nchunks = (length + chunk_size - 1) // chunk_size
        groups = B_pack.shape[0] // (batch * nchunks)
        heads_per_group = heads // groups
        bcg = batch * nchunks * groups

        has_seq_idx = seg_id is not None
        if not has_seq_idx:
            dummy_i32 = _get_dummy_i32(device)
            seg_id_t = dummy_i32
            carry_in_t = dummy_i32
            carry_through_t = dummy_i32
        else:
            seg_id_t = seg_id
            carry_in_t = carry_in
            carry_through_t = carry_through

        p_pad = max(_MIN_EXTENT, _next_pow2(head_dim))
        n_pad = max(_MIN_EXTENT, _next_pow2(dstate))
        block_n_off = max(_MIN_EXTENT, min(64, n_pad))
        block_l = max(_MIN_EXTENT, min(32, _next_pow2(chunk_size)))
        num_l_tiles = triton.cdiv(chunk_size, block_l)
        stages_scan, block_m_scan, block_k_scan = _scan_tile_config(device, chunk_size, p_pad)
        stages_dcb, block_m_dcb, block_k_dcb = _dcb_tile_config(device, chunk_size)

        # Stage B1: fused C_pack @ prev_states^T + dout_w / ddA_cs_off prep (no y_off_raw HBM) + fp32 dP via WGMMA.
        prev_g = prev_states.view(bcg, heads_per_group * head_dim, dstate)
        dout_w = torch.empty((bcg, chunk_size, heads_per_group * head_dim), device=device, dtype=x.dtype)
        ddA_cs_off = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        _ssd_bwd_prep_doutw_ddAoff_kernel[(batch * nchunks, heads, num_l_tiles)](
            dout,
            C_pack,
            prev_states,
            dA_cs,
            seg_id_t,
            carry_in_t,
            dout_w,
            ddA_cs_off,
            length,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            H=heads,
            G=groups,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            P_PAD=p_pad,
            N=dstate,
            BLOCK_N_OFF=block_n_off,
            BLOCK_L=block_l,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
        )
        dP = torch.bmm(dout_w.transpose(1, 2), C_pack)

        # Stage B2: reverse FP32 state passing (2-stage Intra-Card-CP when nchunks >= 16) -> BF16 dS + ddA_end partials.
        pn = head_dim * dstate
        num_pn_blocks = triton.cdiv(pn, _STATE_PASS_BLOCK_PN)
        dS = torch.empty((batch, nchunks, heads, head_dim, dstate), device=device, dtype=x.dtype)
        ddA_cs_end_partial = torch.empty((batch, nchunks, heads, num_pn_blocks), device=device, dtype=torch.float32)
        p_cp = _cp_partitions(nchunks)
        if p_cp == 1:
            _ssd_state_passing_bwd_kernel[(batch * heads, num_pn_blocks, 1)](
                dP,
                prev_states,
                dA_cs,
                carry_through_t,
                dS,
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
        else:
            part_len = triton.cdiv(nchunks, p_cp)
            dS_part = torch.empty((batch, p_cp, heads, pn), device=device, dtype=torch.float32)
            gamma_part = torch.empty((batch, p_cp, heads), device=device, dtype=torch.float32)
            ct_part = torch.empty((batch, p_cp, heads), device=device, dtype=torch.int32)
            _ssd_state_passing_cp_summary_bwd_kernel[(batch * heads, num_pn_blocks, p_cp - 1)](
                dP,
                prev_states,
                dA_cs,
                carry_through_t,
                dS,
                ddA_cs_end_partial,
                dS_part,
                gamma_part,
                ct_part,
                length,
                nchunks,
                part_len,
                H=heads,
                L=chunk_size,
                PN=pn,
                BLOCK_PN=_STATE_PASS_BLOCK_PN,
                NUM_PN_BLOCKS=num_pn_blocks,
                P_CP=p_cp,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=4,
            )
            _ssd_state_passing_cp_finalize_bwd_kernel[(batch * heads, num_pn_blocks, p_cp - 1)](
                dP,
                prev_states,
                dA_cs,
                carry_through_t,
                dS_part,
                gamma_part,
                ct_part,
                dS,
                ddA_cs_end_partial,
                length,
                nchunks,
                part_len,
                H=heads,
                L=chunk_size,
                PN=pn,
                BLOCK_PN=_STATE_PASS_BLOCK_PN,
                NUM_PN_BLOCKS=num_pn_blocks,
                P_CP=p_cp,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=4,
            )
            del dS_part, gamma_part, ct_part
        del dP

        # Stage B3: fused B_pack @ dS^T + transposed-read CB dx/ddt + fused x_w emission (no du_state_raw HBM).
        dS_g = dS.view(bcg, heads_per_group * head_dim, dstate)

        num_m_tiles_scan = triton.cdiv(chunk_size, block_m_scan)
        dx = dx_out if dx_out is not None else torch.empty(x.shape, device=device, dtype=x.dtype)
        x_w = (
            torch.empty((bcg, chunk_size, heads_per_group * head_dim), device=device, dtype=x.dtype) if need_dB else dx
        )
        ddt_scan = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        ddA_cs_state_neg = torch.empty((batch, nchunks, heads, chunk_size), device=device, dtype=torch.float32)
        state_dot_partial = torch.empty((batch, nchunks, heads, num_m_tiles_scan), device=device, dtype=torch.float32)
        has_D = D_c is not None
        dD_partial = (
            torch.empty((batch, nchunks, heads, num_m_tiles_scan), device=device, dtype=torch.float32) if has_D else A
        )
        _ssd_bwd_dx_ddt_kernel[(batch * nchunks, heads, num_m_tiles_scan)](
            x,
            CB,
            B_pack,
            dS,
            D_c if has_D else A,
            dout,
            dt_eff,
            dA_cs,
            seg_id_t,
            dx,
            x_w,
            ddt_scan,
            ddA_cs_state_neg,
            state_dot_partial,
            dD_partial,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            H=heads,
            G=groups,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            P_PAD=p_pad,
            N=dstate,
            BLOCK_N_OFF=block_n_off,
            BLOCK_M=block_m_scan,
            BLOCK_K=block_k_scan,
            NUM_M_TILES=num_m_tiles_scan,
            HAS_D=has_D,
            HAS_SEQ_IDX=has_seq_idx,
            WRITE_XW=need_dB,
            num_warps=4,
            num_stages=stages_scan,
        )
        dD: torch.Tensor | None = None

        # Stage B4a: single lower-triangular dM = dout @ x^T -> group-summed dCB_g + cancellation-free ddA partials.
        num_m_tiles_dcb = triton.cdiv(chunk_size, block_m_dcb)
        num_k_tiles_dcb = triton.cdiv(chunk_size, block_k_dcb)
        dCB_g = torch.empty((bcg, chunk_size, chunk_size), device=device, dtype=x.dtype)
        ddA_pos_partial = torch.empty(
            (batch, nchunks, heads, num_k_tiles_dcb, chunk_size), device=device, dtype=torch.float32
        )
        ddA_neg_partial = torch.empty(
            (batch, nchunks, heads, num_m_tiles_dcb, chunk_size), device=device, dtype=torch.float32
        )
        _ssd_bwd_dcb_ddA_kernel[(batch * nchunks, groups, num_m_tiles_dcb * num_k_tiles_dcb)](
            x,
            dout,
            CB,
            dt_eff,
            dA_cs,
            seg_id_t,
            dCB_g,
            ddA_pos_partial,
            ddA_neg_partial,
            length,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            H=heads,
            G=groups,
            H_PER_G=heads_per_group,
            L=chunk_size,
            P=head_dim,
            P_PAD=p_pad,
            BLOCK_M=block_m_dcb,
            BLOCK_K=block_k_dcb,
            NUM_M_TILES=num_m_tiles_dcb,
            NUM_K_TILES=num_k_tiles_dcb,
            HAS_SEQ_IDX=has_seq_idx,
            num_warps=4,
            num_stages=stages_dcb,
        )

        # Stage B4b: grouped cuBLAS WGMMA dC and dB contractions (diag + inter-chunk state summed in fp32).
        dC_acc: torch.Tensor | None = None
        if need_dC:
            dC_acc = bmm_fp32(dCB_g, B_pack)
            bmm_fp32(dout_w, prev_g, out=dC_acc)
        del dout_w

        dB_acc: torch.Tensor | None = None
        if need_dB:
            dB_acc = bmm_fp32(dCB_g.transpose(1, 2), C_pack)
            bmm_fp32(x_w, dS_g, out=dB_acc)
        del x_w, dCB_g, dS

        dB: torch.Tensor | None = None
        dC: torch.Tensor | None = None
        if need_dB or need_dC:
            if need_dB:
                dB = (
                    dB_out
                    if dB_out is not None
                    else torch.empty((batch, length, groups, dstate), device=device, dtype=x.dtype)
                )
            if need_dC:
                dC = (
                    dC_out
                    if dC_out is not None
                    else torch.empty((batch, length, groups, dstate), device=device, dtype=x.dtype)
                )
            dB_arg = dB if dB is not None else dC
            dC_arg = dC if dC is not None else dB
            dB_acc_arg = dB_acc if dB_acc is not None else dC_acc
            dC_acc_arg = dC_acc if dC_acc is not None else dB_acc
            _ssd_unpack_bc_kernel[(bcg, num_l_tiles, 1)](
                dB_acc_arg,
                dC_acc_arg,
                dB_arg,
                dC_arg,
                length,
                nchunks,
                dB_arg.stride(0),
                dB_arg.stride(1),
                dB_arg.stride(2),
                dC_arg.stride(0),
                dC_arg.stride(1),
                dC_arg.stride(2),
                G=groups,
                L=chunk_size,
                N=dstate,
                N_PAD=n_pad,
                BLOCK_L=block_l,
                WRITE_DB=need_dB,
                WRITE_DC=need_dC,
                num_warps=4,
            )
        del dB_acc, dC_acc

        # Stage B5: fold all ddA_cs partials + segmented reverse cumsum -> ddt + single-launch head-grad reductions.
        ddt: torch.Tensor | None = None
        dA: torch.Tensor | None = None
        ddt_bias: torch.Tensor | None = None
        has_dt_bias = dt_bias_c is not None
        need_any_dt_stage = need_ddt or need_dA or (has_dt_bias and need_ddt_bias)
        dA_partial = A
        ddt_bias_partial = A
        if need_any_dt_stage:
            has_dt_min, has_dt_max, dt_min_val, dt_max_val = _dt_clamp_flags(dt_softplus, dt_limit)
            ddt = torch.empty(dt.shape, device=device, dtype=dt.dtype)
            dA_partial = torch.empty((batch, nchunks, heads), device=device, dtype=torch.float32)
            ddt_bias_partial = (
                torch.empty((batch, nchunks, heads), device=device, dtype=torch.float32) if has_dt_bias else dA_partial
            )
            block_h = max(2, min(16, _next_pow2(heads)))
            pn_blocks_pad = max(2, _next_pow2(num_pn_blocks))
            state_dot_pad = max(2, _next_pow2(num_m_tiles_scan))
            _ssd_bwd_ddA_dt_kernel[(batch * nchunks, triton.cdiv(heads, block_h), 1)](
                dt,
                A,
                dt_bias_c if has_dt_bias else A,
                dt_eff,
                ddt_scan,
                ddA_pos_partial,
                ddA_neg_partial,
                ddA_cs_off,
                ddA_cs_state_neg,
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
                NUM_K_TILES=num_k_tiles_dcb,
                NUM_M_TILES=num_m_tiles_dcb,
                NUM_PN_BLOCKS=num_pn_blocks,
                PN_BLOCKS_PAD=pn_blocks_pad,
                NUM_STATE_DOT=num_m_tiles_scan,
                STATE_DOT_PAD=state_dot_pad,
                HAS_DT_BIAS=has_dt_bias,
                DT_SOFTPLUS=dt_softplus,
                HAS_DT_MIN=has_dt_min,
                HAS_DT_MAX=has_dt_max,
                HAS_SEQ_IDX=has_seq_idx,
                num_warps=2,
            )

        write_dA = need_dA
        write_ddt_bias = has_dt_bias and need_ddt_bias
        write_dD = has_D and need_dD
        if write_dA or write_ddt_bias or write_dD:
            if write_dA:
                dA = torch.empty((heads,), device=device, dtype=a_dtype)
            if write_ddt_bias:
                ddt_bias = torch.empty((heads,), device=device, dtype=dt_bias_dtype)
            if write_dD:
                dD = torch.empty((heads,), device=device, dtype=d_dtype)
            bc_total = batch * nchunks
            block_bc = max(16, min(64, _next_pow2(bc_total)))
            m_tiles_pad = max(2, _next_pow2(num_m_tiles_scan))
            _ssd_bwd_reduce_head_grads_kernel[(heads,)](
                dA_partial,
                ddt_bias_partial,
                dD_partial,
                dA if dA is not None else A,
                ddt_bias if ddt_bias is not None else A,
                dD if dD is not None else A,
                bc_total,
                H=heads,
                NUM_M_TILES=num_m_tiles_scan,
                M_TILES_PAD=m_tiles_pad,
                BLOCK_BC=block_bc,
                WRITE_DA=write_dA,
                WRITE_DDT_BIAS=write_ddt_bias,
                WRITE_DD=write_dD,
                num_warps=2,
            )

    return (
        dx if need_dx else None,
        ddt if need_ddt else None,
        dA,
        dB if need_dB else None,
        dC if need_dC else None,
        dD,
        ddt_bias,
    )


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
        y, saved = _mamba2_ssd_fwd_impl(x, dt, A, B, C, D, dt_bias, seq_idx, chunk_size, dt_softplus, dt_limit)
        ctx.save_for_backward(*saved)
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.a_dtype = A.dtype
        ctx.d_dtype = None if D is None else D.dtype
        ctx.dt_bias_dtype = None if dt_bias is None else dt_bias.dtype
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dx, ddt, dA, dB, dC, dD, ddt_bias = _mamba2_ssd_bwd_impl(
            grad_output,
            ctx.saved_tensors,
            chunk_size=ctx.chunk_size,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            a_dtype=ctx.a_dtype,
            d_dtype=ctx.d_dtype,
            dt_bias_dtype=ctx.dt_bias_dtype,
            need_dx=ctx.needs_input_grad[0],
            need_ddt=ctx.needs_input_grad[1],
            need_dA=ctx.needs_input_grad[2],
            need_dB=ctx.needs_input_grad[3],
            need_dC=ctx.needs_input_grad[4],
            need_dD=ctx.needs_input_grad[5],
            need_ddt_bias=ctx.needs_input_grad[6],
        )
        return dx, ddt, dA, dB, dC, dD, ddt_bias, None, None, None, None


class _Mamba2SSDPackedXBC(torch.autograd.Function):
    """Zero-copy packed ``[B, T, H*P + 2*G*N]`` autograd entry: skips ``torch.split`` + ``SplitBackward`` copies and
    returns ``[B, T, H*P]`` directly without a ``torch.cat`` output copy."""

    @staticmethod
    def forward(
        ctx,
        hidden_states_B_C: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        heads: int,
        head_dim: int,
        groups: int,
        dstate: int,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
    ) -> torch.Tensor:
        xbc = _ensure_last_contig(hidden_states_B_C)
        dt = _ensure_last_contig(dt)
        batch, length, _ = xbc.shape
        hp = heads * head_dim
        gn = groups * dstate
        x = xbc[:, :, :hp].view(batch, length, heads, head_dim)
        B = xbc[:, :, hp : hp + gn].view(batch, length, groups, dstate)
        C = xbc[:, :, hp + gn :].view(batch, length, groups, dstate)
        y, saved = _mamba2_ssd_fwd_impl(x, dt, A, B, C, D, dt_bias, seq_idx, chunk_size, dt_softplus, dt_limit)
        ctx.save_for_backward(*saved)
        ctx.heads = heads
        ctx.head_dim = head_dim
        ctx.groups = groups
        ctx.dstate = dstate
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.a_dtype = A.dtype
        ctx.d_dtype = None if D is None else D.dtype
        ctx.dt_bias_dtype = None if dt_bias is None else dt_bias.dtype
        return y.view(batch, length, hp)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_xbc = ctx.needs_input_grad[0]
        x = ctx.saved_tensors[0]
        batch, length, heads, head_dim = x.shape
        groups, dstate = ctx.groups, ctx.dstate
        hp = heads * head_dim
        gn = groups * dstate

        dxBC: torch.Tensor | None = None
        dx_out: torch.Tensor | None = None
        dB_out: torch.Tensor | None = None
        dC_out: torch.Tensor | None = None
        if need_xbc:
            dxBC = torch.empty((batch, length, hp + 2 * gn), device=x.device, dtype=x.dtype)
            dx_out = dxBC[:, :, :hp].view(batch, length, heads, head_dim)
            dB_out = dxBC[:, :, hp : hp + gn].view(batch, length, groups, dstate)
            dC_out = dxBC[:, :, hp + gn :].view(batch, length, groups, dstate)

        grad_4d = _ensure_last_contig(grad_output).view(batch, length, heads, head_dim)
        _, ddt, dA, _, _, dD, ddt_bias = _mamba2_ssd_bwd_impl(
            grad_4d,
            ctx.saved_tensors,
            chunk_size=ctx.chunk_size,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            a_dtype=ctx.a_dtype,
            d_dtype=ctx.d_dtype,
            dt_bias_dtype=ctx.dt_bias_dtype,
            need_dx=need_xbc,
            need_ddt=ctx.needs_input_grad[1],
            need_dA=ctx.needs_input_grad[2],
            need_dB=need_xbc,
            need_dC=need_xbc,
            need_dD=ctx.needs_input_grad[3],
            need_ddt_bias=ctx.needs_input_grad[4],
            dx_out=dx_out,
            dB_out=dB_out,
            dC_out=dC_out,
        )
        return dxBC, ddt, dA, dD, ddt_bias, None, None, None, None, None, None, None, None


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
    """Per-chunk local segment ids (``-1`` on padding), ``carry_in`` and ``carry_through`` flags matching Stage F1."""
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
    """Explicit grouped-duality adjoint matching the Wave 2D kernels (B1..B5) in pure PyTorch for verification."""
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

    B_pack = B_c.permute(0, 1, 3, 2, 4).reshape(batch * nchunks * groups, chunk_size, dstate)
    C_pack = C_c.permute(0, 1, 3, 2, 4).reshape(batch * nchunks * groups, chunk_size, dstate)
    CB_g = torch.bmm(C_pack, B_pack.transpose(1, 2)).reshape(batch, nchunks, groups, chunk_size, chunk_size)

    idx = torch.arange(chunk_size, device=device)
    x_w_list: list[torch.Tensor] = []
    h_state = torch.zeros((batch, heads, head_dim, dstate), dtype=compute_dtype, device=device)
    prev_states = torch.zeros((batch, nchunks, heads, head_dim, dstate), dtype=compute_dtype, device=device)
    for c in range(nchunks):
        prev_states[:, c] = h_state
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        valid_k = idx <= k_last
        valid_state = valid_k.unsqueeze(0) & (seg_id[:, c] == seg_id[:, c, k_last : k_last + 1])
        weight = (
            _safe_exp_torch(dA_cs[:, c, :, k_last : k_last + 1] - dA_cs[:, c], valid_state.unsqueeze(1)) * dt_c[:, c]
        )
        xw_c = x_c[:, c] * weight.permute(0, 2, 1).unsqueeze(-1)
        x_w_list.append(xw_c)
        B_exp = B_c[:, c].repeat_interleave(heads_per_group, dim=2)
        s_c = torch.einsum("blhp,blhn->bhpn", xw_c, B_exp)
        scale = _safe_exp_torch(dA_cs[:, c, :, k_last], carry_through[:, c].unsqueeze(-1))[:, :, None, None]
        h_state = scale * h_state + s_c

    x_w_g = (
        torch.stack(x_w_list, dim=1)
        .reshape(batch, nchunks, chunk_size, groups, heads_per_group * head_dim)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch * nchunks * groups, chunk_size, heads_per_group * head_dim)
    )
    prev_g = prev_states.reshape(batch * nchunks * groups, heads_per_group * head_dim, dstate)
    y_off_raw = (
        torch.bmm(C_pack, prev_g.transpose(1, 2))
        .reshape(batch, nchunks, groups, chunk_size, heads_per_group, head_dim)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, nchunks, chunk_size, heads, head_dim)
    )

    # Stage B1: dout_w, ddA_cs_off = <dout_w, y_off_raw>, dP_c = dout_w^T @ C_pack.
    dout_w_list: list[torch.Tensor] = []
    ddA_cs_off = torch.zeros_like(dA_cs)
    dP = torch.zeros_like(prev_states)
    for c in range(nchunks):
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        valid_k = idx <= k_last
        valid_off = valid_k.unsqueeze(0) & carry_in[:, c : c + 1] & (seg_id[:, c] == 0)
        off_decay = _safe_exp_torch(dA_cs[:, c], valid_off.unsqueeze(1))
        dw_c = dout_c[:, c] * off_decay.permute(0, 2, 1).unsqueeze(-1)
        dout_w_list.append(dw_c)
        ddA_cs_off[:, c] = (dw_c * y_off_raw[:, c]).sum(dim=-1).permute(0, 2, 1)
        C_exp = C_c[:, c].repeat_interleave(heads_per_group, dim=2)
        dP[:, c] = torch.einsum("blhp,blhn->bhpn", dw_c, C_exp)

    dout_w_g = (
        torch.stack(dout_w_list, dim=1)
        .reshape(batch, nchunks, chunk_size, groups, heads_per_group * head_dim)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch * nchunks * groups, chunk_size, heads_per_group * head_dim)
    )

    # Stage B2: backward state passing -> dS + ddA_cs_end.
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

    dS_g = dS.reshape(batch * nchunks * groups, heads_per_group * head_dim, dstate)
    du_state_raw = (
        torch.bmm(B_pack, dS_g.transpose(1, 2))
        .reshape(batch, nchunks, groups, chunk_size, heads_per_group, head_dim)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, nchunks, chunk_size, heads, head_dim)
    )

    # Stage B3 & B4: dx, ddt_scan, dD, dCB_g, grouped dC/dB, cancellation-free ddA_cs.
    dx_chunks: list[torch.Tensor] = []
    ddt_scan = torch.zeros_like(dA_cs)
    ddA_cs = torch.zeros_like(dA_cs)
    dCB_g = torch.zeros((batch, nchunks, groups, chunk_size, chunk_size), dtype=compute_dtype, device=device)
    dD_acc = torch.zeros((heads,), dtype=compute_dtype, device=device)

    for c in range(nchunks):
        k_last = min(chunk_size - 1, length - 1 - c * chunk_size)
        valid_k = idx <= k_last
        causal = idx[:, None] >= idx[None, :]
        strict_causal = idx[:, None] > idx[None, :]
        same_seg = seg_id[:, c, :, None] == seg_id[:, c, None, :]
        valid_mk = valid_k[None, :, None] & valid_k[None, None, :] & causal.unsqueeze(0) & same_seg
        valid_mk_strict = valid_k[None, :, None] & valid_k[None, None, :] & strict_causal.unsqueeze(0) & same_seg
        valid_state = valid_k.unsqueeze(0) & (seg_id[:, c] == seg_id[:, c, k_last : k_last + 1])

        decay_mk = _safe_exp_torch(dA_cs[:, c, :, :, None] - dA_cs[:, c, :, None, :], valid_mk.unsqueeze(1))
        state_decay = _safe_exp_torch(dA_cs[:, c, :, k_last : k_last + 1] - dA_cs[:, c], valid_state.unsqueeze(1))
        cb_h = CB_g[:, c].repeat_interleave(heads_per_group, dim=1)
        bc_h = cb_h.transpose(-1, -2)
        decay_sk = decay_mk.transpose(-1, -2)

        # B3: du -> ddt_scan, ddA_cs_state_neg, state_dot, dx, dD.
        du_diag = torch.einsum("bhsk,bkhp->bshp", bc_h * decay_sk, dout_c[:, c])
        du_state = du_state_raw[:, c] * state_decay.permute(0, 2, 1).unsqueeze(-1)
        du = du_diag + du_state
        ddt_scan[:, c] = (du * x_c[:, c]).sum(dim=-1).permute(0, 2, 1)

        before_last = (idx < k_last)[None, :, None] & valid_state.unsqueeze(-1)
        ddA_st_neg_l = torch.where(
            before_last,
            (du_state * x_c[:, c]).sum(dim=-1) * dt_c[:, c].permute(0, 2, 1),
            torch.zeros((), dtype=compute_dtype, device=device),
        )
        state_dot = ddA_st_neg_l.sum(dim=1)  # [B, H]

        dx_c = du * dt_c[:, c].permute(0, 2, 1).unsqueeze(-1)
        if D is not None:
            dx_c = dx_c + D.to(compute_dtype)[None, None, :, None] * dout_c[:, c]
            dD_acc = dD_acc + (dout_c[:, c] * x_c[:, c] * valid_k[None, :, None, None]).sum(dim=(0, 1, 3))
        dx_chunks.append(dx_c)

        # B4a: single dM = dout @ x^T -> dCB_g and strict-causal E_h = dCB_h * CB_h.
        dM = torch.einsum("bmhp,bkhp->bhmk", dout_c[:, c], x_c[:, c])
        dCB_h = torch.where(
            valid_mk.unsqueeze(1),
            dM * decay_mk * dt_c[:, c, :, None, :],
            torch.zeros((), dtype=compute_dtype, device=device),
        )
        dCB_g[:, c] = dCB_h.reshape(batch, groups, heads_per_group, chunk_size, chunk_size).sum(dim=2)
        E_h = torch.where(
            valid_mk_strict.unsqueeze(1),
            dCB_h * cb_h,
            torch.zeros((), dtype=compute_dtype, device=device),
        )
        ddA_pos = E_h.sum(dim=-1) + ddA_cs_off[:, c]
        ddA_neg = E_h.sum(dim=-2) + ddA_st_neg_l.permute(0, 2, 1)
        ddA_cs[:, c] = ddA_pos - ddA_neg
        ddA_cs[:, c, :, k_last] = ddA_cs[:, c, :, k_last] + state_dot + ddA_cs_end[:, c]

    # B4b: grouped dC and dB contractions.
    dCB_flat = dCB_g.reshape(batch * nchunks * groups, chunk_size, chunk_size)
    dC_flat = torch.bmm(dCB_flat, B_pack) + torch.bmm(dout_w_g, prev_g)
    dB_flat = torch.bmm(dCB_flat.transpose(1, 2), C_pack) + torch.bmm(x_w_g, dS_g)
    dC = (
        dC_flat.reshape(batch, nchunks, groups, chunk_size, dstate)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, nchunks * chunk_size, groups, dstate)[:, :length]
        .to(C.dtype)
    )
    dB = (
        dB_flat.reshape(batch, nchunks, groups, chunk_size, dstate)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, nchunks * chunk_size, groups, dstate)[:, :length]
        .to(B.dtype)
    )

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
    """Mamba-2 chunked SSD scan with per-document ``seq_idx`` isolation. Dispatches to deterministic hybrid
    cuBLAS-WGMMA + Triton kernels on CUDA when supported, otherwise falls back to the exact pure-PyTorch reference."""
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


def mamba2_ssd_packed_xbc(
    hidden_states_B_C: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    heads: int,
    head_dim: int,
    groups: int,
    dstate: int,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy packed ``[B, T, H*P + 2*G*N] -> [B, T, H*P]`` Mamba-2 SSD entry avoiding split/cat copies."""
    if mamba2_ssd_packed_xbc_supported(
        hidden_states_B_C,
        dt,
        A,
        heads,
        head_dim,
        groups,
        dstate,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        seq_idx=seq_idx,
    ):
        return _Mamba2SSDPackedXBC.apply(
            hidden_states_B_C,
            dt,
            A,
            D,
            dt_bias,
            seq_idx,
            heads,
            head_dim,
            groups,
            dstate,
            chunk_size,
            dt_softplus,
            dt_limit,
        )
    batch, length, _ = hidden_states_B_C.shape
    hp = heads * head_dim
    gn = groups * dstate
    x, B, C = torch.split(hidden_states_B_C, [hp, gn, gn], dim=-1)
    out = mamba2_ssd_reference(
        x.reshape(batch, length, heads, head_dim),
        dt,
        A,
        B.reshape(batch, length, groups, dstate),
        C.reshape(batch, length, groups, dstate),
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        seq_idx=seq_idx,
    )
    return out.reshape(batch, length, hp)


def warm_mamba2_ssd_kernels(
    device: torch.device,
    heads: int,
    head_dim: int,
    dstate: int,
    groups: int,
    chunk_size: int,
    *,
    dtype: torch.dtype | None = None,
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
        or (dtype is not None and dtype != torch.bfloat16)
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
    hp = heads * head_dim
    gn = groups * dstate
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.amp.autocast("cuda", enabled=False),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        xbc = torch.zeros((1, length, hp + 2 * gn), device=device, dtype=torch.bfloat16, requires_grad=True)
        dt = torch.zeros((1, length, heads), device=device, dtype=dt_dtype, requires_grad=True)
        A = -torch.ones((heads,), device=device, dtype=A_dtype, requires_grad=True)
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
        grad_targets = [t for t in (xbc, dt, A, D, dt_bias) if t is not None]
        for seq_idx in (None, packed_seq_idx):
            out = mamba2_ssd_packed_xbc(
                xbc,
                dt,
                A,
                heads,
                head_dim,
                groups,
                dstate,
                chunk_size,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                seq_idx=seq_idx,
            )
            torch.autograd.grad(out, grad_targets, torch.zeros_like(out))
        # Pre-compile Intra-Card-CP state-passing binaries (P_CP=4 for 4k-8k and P_CP=8 for 16k+) so training never JITs.
        pn = head_dim * dstate
        num_pn_blocks = triton.cdiv(pn, _STATE_PASS_BLOCK_PN)
        for p_cp in (4, 8):
            nchunks_w = p_cp * 2
            length_w = nchunks_w * chunk_size
            part_len_w = 2
            cs_w = torch.zeros((1, nchunks_w, heads, head_dim, dstate), device=device, dtype=torch.bfloat16)
            prev_w = torch.empty_like(cs_w)
            ds_w = torch.empty_like(cs_w)
            dA_w = torch.zeros((1, nchunks_w, heads, chunk_size), device=device, dtype=torch.float32)
            ct_w = torch.ones((1, nchunks_w), device=device, dtype=torch.int32)
            part_s = torch.empty((1, p_cp, heads, pn), device=device, dtype=torch.float32)
            part_g = torch.empty((1, p_cp, heads), device=device, dtype=torch.float32)
            part_ct = torch.empty((1, p_cp, heads), device=device, dtype=torch.int32)
            ddA_end_w = torch.empty((1, nchunks_w, heads, num_pn_blocks), device=device, dtype=torch.float32)
            for has_seq in (False, True):
                _ssd_state_passing_cp_summary_fwd_kernel[(heads, num_pn_blocks, p_cp - 1)](
                    cs_w,
                    dA_w,
                    ct_w,
                    prev_w,
                    part_s,
                    part_g,
                    part_ct,
                    length_w,
                    nchunks_w,
                    part_len_w,
                    H=heads,
                    L=chunk_size,
                    PN=pn,
                    BLOCK_PN=_STATE_PASS_BLOCK_PN,
                    P_CP=p_cp,
                    HAS_SEQ_IDX=has_seq,
                    num_warps=4,
                )
                _ssd_state_passing_cp_finalize_fwd_kernel[(heads, num_pn_blocks, p_cp - 1)](
                    cs_w,
                    dA_w,
                    ct_w,
                    part_s,
                    part_g,
                    part_ct,
                    prev_w,
                    length_w,
                    nchunks_w,
                    part_len_w,
                    H=heads,
                    L=chunk_size,
                    PN=pn,
                    BLOCK_PN=_STATE_PASS_BLOCK_PN,
                    P_CP=p_cp,
                    HAS_SEQ_IDX=has_seq,
                    num_warps=4,
                )
                _ssd_state_passing_cp_summary_bwd_kernel[(heads, num_pn_blocks, p_cp - 1)](
                    cs_w,
                    prev_w,
                    dA_w,
                    ct_w,
                    ds_w,
                    ddA_end_w,
                    part_s,
                    part_g,
                    part_ct,
                    length_w,
                    nchunks_w,
                    part_len_w,
                    H=heads,
                    L=chunk_size,
                    PN=pn,
                    BLOCK_PN=_STATE_PASS_BLOCK_PN,
                    NUM_PN_BLOCKS=num_pn_blocks,
                    P_CP=p_cp,
                    HAS_SEQ_IDX=has_seq,
                    num_warps=4,
                )
                _ssd_state_passing_cp_finalize_bwd_kernel[(heads, num_pn_blocks, p_cp - 1)](
                    cs_w,
                    prev_w,
                    dA_w,
                    ct_w,
                    part_s,
                    part_g,
                    part_ct,
                    ds_w,
                    ddA_end_w,
                    length_w,
                    nchunks_w,
                    part_len_w,
                    H=heads,
                    L=chunk_size,
                    PN=pn,
                    BLOCK_PN=_STATE_PASS_BLOCK_PN,
                    NUM_PN_BLOCKS=num_pn_blocks,
                    P_CP=p_cp,
                    HAS_SEQ_IDX=has_seq,
                    num_warps=4,
                )
    torch.cuda.synchronize(device)
