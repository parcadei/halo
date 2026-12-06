"""Inkling 2 SonicMoE exact-adjoint backward and persistent grouped GEMMs."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_str
from halo.kernels.grouped_mm import (
    build_cu_seqlens_and_lpt,
    gather_rows_i32,
    get_quack_grouped_caps,
    grouped_mm_varlen_k,
    grouped_mm_varlen_m,
)
from halo.kernels.inkling2_quack_epilogue import (
    resolve_inkling2_quack_epilogue,
    run_inkling2_dx2_dswiglu_epilogue,
    run_inkling2_fc1_swiglu_epilogue,
    supports_inkling2_quack_epilogue,
)
from halo.kernels.lowp.sm90_fp8_moe import (
    FrozenExpertFp8,
    meets_wave_occupancy_gate,
    probe_sm90_fp8_grouped_mm,
    sm90_fp8_moe_enabled,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh

    from halo.kernels.lowp.dequant_triton import supports_fused_dequant as _supports_fused_dequant
    from halo.kernels.lowp.frozen_bank import _has_recompute_cache_headroom as _has_bank_recompute_headroom
    from halo.kernels.moe_permute import gather_reduce_rows as _gather_reduce_rows
    from halo.kernels.moe_route_sort import sort_routing_by_expert as _sort_routing_by_expert
except ImportError:
    triton = None
    tl = None
    _tl_tanh = None
    _supports_fused_dequant = None
    _has_bank_recompute_headroom = None
    _gather_reduce_rows = None
    _sort_routing_by_expert = None

logger = logging.getLogger(__name__)

SONIC_MOE_ENV = "HALO_INKLING2_SONIC_MOE"
SONIC_MOE_DTYPES = (torch.bfloat16, torch.float16)

# Forward packed softcapped SwiGLU tile (matches inkling2_swiglu's 8x128 tile).
_FWD_BLOCK_M = 128
_FWD_ROWS = 8
# Backward fused dSoftcappedSwiGLU + dS tile: 1 CTA per sorted row loops M in 512-wide vectorized slabs
# (3 iterations at Mini M=1152, 5 at Small M=2304) with zero atomics and zero partial buffers.
_BWD_BLOCK_M = 512

_RECOMPUTE_EPHEMERAL_OBSERVER: Callable[[int], None] | None = None
_OFFLOAD_BYTES_OBSERVER: Callable[[int], None] | None = None
_OFFLOAD_SESSION_GETTER: Callable[[], Any] | None = None
_DEQUANT_STREAMS: dict[int, torch.cuda.Stream] = {}


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _get_dequant_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _DEQUANT_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _DEQUANT_STREAMS[idx] = stream
    return stream


def set_sonic_recompute_ephemeral_observer(observer: Callable[[int], None] | None) -> None:
    """Register an observer notified when recompute attaches an ephemeral dequantized bank cache."""
    global _RECOMPUTE_EPHEMERAL_OBSERVER
    _RECOMPUTE_EPHEMERAL_OBSERVER = observer


def set_sonic_offload_bytes_observer(observer: Callable[[int], None] | None) -> None:
    """Register an observer notified of ``gate_up.nbytes`` during TapeSAC calibration."""
    global _OFFLOAD_BYTES_OBSERVER
    _OFFLOAD_BYTES_OBSERVER = observer


def set_sonic_offload_session_getter(getter: Callable[[], Any] | None) -> None:
    """Register a thread-local getter returning the active ``TIER_OFFLOAD`` session, if any."""
    global _OFFLOAD_SESSION_GETTER
    _OFFLOAD_SESSION_GETTER = getter


def inkling2_sonic_moe_enabled() -> bool:
    """Whether Inkling 2's SonicMoE exact adjoint engine is enabled via ``HALO_INKLING2_SONIC_MOE``."""
    return env_str(SONIC_MOE_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def supports_inkling2_sonic_moe() -> bool:
    """Whether the Triton kernels for Inkling 2 SonicMoE are importable."""
    return triton is not None


def _align_hint(n: int) -> int:
    if n % 16 == 0:
        return 16
    if n % 8 == 0:
        return 8
    return 1


def _use_sm90_tanh_approx(device: torch.device) -> bool:
    """Use Hopper+ native ``tanh.approx.f32`` inline PTX on SM90+ CUDA outside Triton interpret mode."""
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    if device.type != "cuda" or not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


if triton is not None:

    @triton.jit
    def _tanh_f32(x, USE_PTX_TANH: tl.constexpr):
        if USE_PTX_TANH:
            return tl.inline_asm_elementwise(
                asm="tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                args=[x.to(tl.float32)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        return _tl_tanh(x)

    @triton.jit(do_not_specialize=["n_rows"])
    def _sonic_softcapped_swiglu_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        n_rows,
        width,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Packed ``[N, 2*M]`` softcapped SwiGLU forward writing contiguous ``[N, M]``."""
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        if WIDTH_ALIGN > 1:
            width = tl.multiple_of(width, WIDTH_ALIGN)
        w_i64 = tl.cast(width, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        mask = (rows[:, None] < n_rows) & (cols[None, :] < width)
        stride_2m = w_i64 * 2
        row_base = rows[:, None] * stride_2m
        g = tl.load(gate_up_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + row_base + w_i64 + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        a_g = gate_cap * _tanh_f32(g * inv_gate_cap, USE_PTX_TANH)
        a_u = up_cap * _tanh_f32(u * inv_up_cap, USE_PTX_TANH)
        out = a_g * tl.sigmoid(g) * a_u
        tl.store(out_ptr + rows[:, None] * w_i64 + cols[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["width", "gate_cap", "up_cap", "inv_gate_cap", "inv_up_cap"])
    def _sonic_swiglu_fp8_kernel(
        gate_up, out, scales, width, gate_cap, up_cap, inv_gate_cap, inv_up_cap, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        base = gate_up + row * (2 * width)
        g = tl.load(base + col, col < width, 0).to(tl.float32)
        u = tl.load(base + width + col, col < width, 0).to(tl.float32)
        ag = gate_cap * _tanh_f32(g * inv_gate_cap, True)
        au = up_cap * _tanh_f32(u * inv_up_cap, True)
        act = (ag * tl.sigmoid(g) * au).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(act), axis=0)
        scale = tl.where(amax > 0, tl.maximum(amax / 448.0, 1e-12), 1.0)
        q = tl.clamp(act / scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out + row * width + col, q, col < width)
        tl.store(scales + row, scale)

    @triton.jit(do_not_specialize=["n_rows"])
    def _sonic_dswiglu_ds_kernel(
        gate_up_ptr,
        da_tilde_ptr,
        weights_ptr,
        d_gate_up_ptr,
        d_weights_ptr,
        a_prime_ptr,
        n_rows,
        width,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        WRITE_DGU: tl.constexpr,
        WRITE_DS: tl.constexpr,
        WRITE_APRIME: tl.constexpr,
        BLOCK_M: tl.constexpr,
        WIDTH_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """Single-pass SonicMoE adjoint backward per sorted row: recomputes ``A = softcapped_swiglu(gate, up)`` in
        registers, reduces ``ds_i = <dA_tilde_i, A_i>`` without atomics, writes contiguous ``d_gate_up`` ``[N, 2M]``,
        and optionally emits ``a_prime = s_i * A_i`` when ``dW2`` is required."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        if WIDTH_ALIGN > 1:
            width = tl.multiple_of(width, WIDTH_ALIGN)
        w_i64 = tl.cast(width, tl.int64)
        if WIDTH_ALIGN > 1:
            w_i64 = tl.multiple_of(w_i64, WIDTH_ALIGN)
        gu_base = row * (w_i64 * 2)
        m_base = row * w_i64
        s = tl.load(weights_ptr + row).to(tl.float32)
        ds_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for m0 in range(0, width, BLOCK_M):
            cols = tl.max_contiguous(tl.multiple_of(m0 + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
            mask = cols < width
            g = tl.load(gate_up_ptr + gu_base + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gate_up_ptr + gu_base + w_i64 + cols, mask=mask, other=0.0).to(tl.float32)
            dat = tl.load(da_tilde_ptr + m_base + cols, mask=mask, other=0.0).to(tl.float32)

            t_g = _tanh_f32(g * inv_gate_cap, USE_PTX_TANH)
            a_g = gate_cap * t_g
            sig = tl.sigmoid(g)
            t_u = _tanh_f32(u * inv_up_cap, USE_PTX_TANH)
            a_u = up_cap * t_u
            a_fp32 = a_g * sig * a_u

            if WRITE_DS:
                # Match the forward matmul input rounding of `gated` for tight adjoint parity.
                a_q = a_fp32.to(da_tilde_ptr.dtype.element_ty).to(tl.float32)
                ds_acc += tl.where(mask, dat * a_q, 0.0)

            if WRITE_APRIME:
                tl.store(
                    a_prime_ptr + m_base + cols,
                    (s * a_fp32).to(a_prime_ptr.dtype.element_ty),
                    mask=mask,
                )

            if WRITE_DGU:
                da = dat * s
                dg = da * a_u * sig * ((1.0 - t_g * t_g) + a_g * (1.0 - sig))
                du = da * (a_g * sig) * (1.0 - t_u * t_u)
                tl.store(d_gate_up_ptr + gu_base + cols, dg.to(d_gate_up_ptr.dtype.element_ty), mask=mask)
                tl.store(d_gate_up_ptr + gu_base + w_i64 + cols, du.to(d_gate_up_ptr.dtype.element_ty), mask=mask)

        if WRITE_DS:
            tl.store(d_weights_ptr + row, tl.sum(ds_acc, axis=0))


def _softcapped_swiglu_packed_fwd(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    n_rows, width_2m = gate_up.shape
    width = width_2m // 2
    if triton is not None and gate_up.is_cuda:
        gu = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        out = torch.empty((n_rows, width), device=gu.device, dtype=gu.dtype)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _FWD_ROWS), triton.cdiv(width, _FWD_BLOCK_M))
            _sonic_softcapped_swiglu_fwd_kernel[grid](
                gu,
                out,
                n_rows,
                width,
                gate_cap,
                up_cap,
                1.0 / gate_cap,
                1.0 / up_cap,
                BLOCK_M=_FWD_BLOCK_M,
                ROWS=_FWD_ROWS,
                WIDTH_ALIGN=_align_hint(width),
                USE_PTX_TANH=_use_sm90_tanh_approx(gu.device),
                num_warps=4,
            )
        return out
    compute_dtype = torch.promote_types(gate_up.dtype, torch.float32)
    g = gate_up[:, :width].to(compute_dtype)
    u = gate_up[:, width:].to(compute_dtype)
    a_g = gate_cap * torch.tanh(g / gate_cap)
    a_u = up_cap * torch.tanh(u / up_cap)
    return (a_g * torch.sigmoid(g) * a_u).to(gate_up.dtype)


def _softcapped_swiglu_fp8(
    gate_up: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if triton is None or not gate_up.is_cuda:
        from halo.kernels.lowp.sm90_fp8_lora import quantize_rowwise_fp8

        return quantize_rowwise_fp8(_softcapped_swiglu_fwd(gate_up, gate_cap, up_cap))
    rows, doubled = gate_up.shape
    width = doubled // 2
    out = torch.empty((rows, width), device=gate_up.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows,), device=gate_up.device, dtype=torch.float32)
    _sonic_swiglu_fp8_kernel[(rows,)](
        gate_up.contiguous(),
        out,
        scales,
        width,
        gate_cap,
        up_cap,
        1.0 / gate_cap,
        1.0 / up_cap,
        BLOCK=triton.next_power_of_2(width),
    )
    return out, scales


def _dswiglu_ds_bwd(
    gate_up: torch.Tensor,
    da_tilde: torch.Tensor,
    sorted_weights: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    write_dgu: bool,
    write_ds: bool,
    write_aprime: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    n_rows, width = da_tilde.shape
    device = da_tilde.device
    dtype = da_tilde.dtype
    d_gate_up = torch.empty((n_rows, 2 * width), device=device, dtype=dtype) if write_dgu else None
    d_weights = torch.empty((n_rows,), device=device, dtype=torch.float32) if write_ds else None
    a_prime = torch.empty((n_rows, width), device=device, dtype=dtype) if write_aprime else None

    if n_rows == 0 or width == 0:
        return d_gate_up, d_weights, a_prime

    if triton is not None and gate_up.is_cuda:
        gu = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        dat = da_tilde if da_tilde.is_contiguous() else da_tilde.contiguous()
        sw = sorted_weights if sorted_weights.is_contiguous() else sorted_weights.contiguous()
        dw_arg = d_weights if d_weights is not None else torch.empty((0,), device=device, dtype=torch.float32)
        _sonic_dswiglu_ds_kernel[(n_rows,)](
            gu,
            dat,
            sw,
            d_gate_up if d_gate_up is not None else gu,
            dw_arg,
            a_prime if a_prime is not None else dat,
            n_rows,
            width,
            gate_cap,
            up_cap,
            1.0 / gate_cap,
            1.0 / up_cap,
            WRITE_DGU=write_dgu,
            WRITE_DS=write_ds,
            WRITE_APRIME=write_aprime,
            BLOCK_M=_BWD_BLOCK_M,
            WIDTH_ALIGN=_align_hint(width),
            USE_PTX_TANH=_use_sm90_tanh_approx(device),
            num_warps=4,
        )
        return d_gate_up, d_weights, a_prime

    compute_dtype = torch.promote_types(dtype, torch.float32)
    g = gate_up[:, :width].to(compute_dtype)
    u = gate_up[:, width:].to(compute_dtype)
    dat_f = da_tilde.to(compute_dtype)
    s = sorted_weights.to(compute_dtype).unsqueeze(-1)
    t_g = torch.tanh(g / gate_cap)
    a_g = gate_cap * t_g
    sig = torch.sigmoid(g)
    t_u = torch.tanh(u / up_cap)
    a_u = up_cap * t_u
    a_fp32 = a_g * sig * a_u
    if write_ds:
        a_q = a_fp32.to(dtype).to(compute_dtype)
        d_weights = (dat_f * a_q).sum(dim=-1).to(torch.float32)
    if write_aprime:
        a_prime = (s * a_fp32).to(dtype)
    if write_dgu:
        da = dat_f * s
        dg = da * a_u * sig * ((1.0 - t_g * t_g) + a_g * (1.0 - sig))
        du = da * (a_g * sig) * (1.0 - t_u * t_u)
        d_gate_up = torch.cat([dg.to(dtype), du.to(dtype)], dim=-1)
    return d_gate_up, d_weights, a_prime


def _cpu_sort_routing_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CPU routing sort matching ``halo.kernels.moe_route_sort.sort_routing_by_expert`` when Triton is
    absent (CPU CI / macOS tests)."""
    n_rows, top_k = experts.shape
    device = experts.device
    flat_e = experts.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_t = torch.arange(n_rows, device=device, dtype=torch.long).repeat_interleave(top_k)
    valid = (flat_e >= 0) & (flat_e < num_local_experts)
    if counts is not None:
        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        flat_e, flat_w, flat_t = flat_e[idx], flat_w[idx], flat_t[idx]
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_t = flat_t[order]
    sorted_w = flat_w[order]
    binc = (
        torch.bincount(sorted_e, minlength=num_local_experts)
        if sorted_e.numel()
        else torch.zeros((num_local_experts,), dtype=torch.long, device=device)
    )
    offs = torch.cumsum(binc, dim=0).to(torch.int32)
    n_sorted = sorted_t.shape[0]
    inv_map = torch.full((n_rows, top_k), n_sorted, dtype=torch.long, device=device)
    if n_sorted > 0:
        t_order = torch.argsort(sorted_t, stable=True)
        rp = sorted_t.index_select(0, t_order)
        rc = torch.bincount(sorted_t, minlength=n_rows)
        starts = torch.cumsum(rc, 0) - rc
        slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
        inv_map[rp, slot] = t_order
    return sorted_t, sorted_w, sorted_e, offs, inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    if _gather_reduce_rows is not None:
        return _gather_reduce_rows(src, inv_map, weight)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros((1, src.shape[1]))
    return torch.cat([src, pad], dim=0)[inv_map].sum(dim=1)


def _dequant_bank_matmul(bank: Any, offs: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    raw = (
        bank.dequantize_linear(offs=offs)
        if (_supports_fused_dequant is not None and _supports_fused_dequant(bank.data, bank.in_features))
        else bank.dequantize_linear()
    )
    return raw.to(dtype).transpose(1, 2)


def _resolve_sonic_epilogue_bundle(
    tokens: torch.Tensor,
    w1: torch.Tensor,
    w2_param: torch.Tensor | None,
    w2_bank: Any,
    *,
    n_sorted: int,
    gate_cap: float,
    up_cap: float,
) -> Any:
    """Resolve and cache parity- and speed-verified SM90 QuACK softcapped-SwiGLU epilogues for SonicMoE."""
    if not supports_inkling2_quack_epilogue(tokens.device, tokens.dtype, gate_cap, up_cap):
        return None
    num_experts = int(w1.shape[0])
    hidden = int(tokens.shape[-1])
    intermediate = int(w1.shape[-1]) // 2
    w1_b_kn = bool(w1.stride(2) == 1)
    if w2_bank is not None:
        w2_b_kn = True
    elif w2_param is not None:
        w2_b_kn = bool(w2_param.stride(1) == 1 and w2_param.stride(2) != 1)
    else:
        return None
    needs_w2_grad = bool(w2_param is not None and w2_param.requires_grad)

    def _baseline_fc1(bx, bw1, b_offs, b_cu, b_idx, b_lpt):
        gu = grouped_mm_varlen_m(bx, bw1, b_offs, cu_seqlens=b_cu, a_idx_i32=b_idx, lpt_perm=b_lpt)
        return _softcapped_swiglu_packed_fwd(gu, gate_cap, up_cap)

    def _baseline_dx2(bdo, bw2, bpre, bsw, b_offs, b_cu, b_idx, b_lpt):
        dat = grouped_mm_varlen_m(bdo, bw2.transpose(-2, -1), b_offs, cu_seqlens=b_cu, a_idx_i32=b_idx, lpt_perm=b_lpt)
        return _dswiglu_ds_bwd(
            bpre,
            dat,
            bsw,
            gate_cap,
            up_cap,
            write_dgu=True,
            write_ds=True,
            write_aprime=needs_w2_grad,
        )

    return resolve_inkling2_quack_epilogue(
        tokens.device,
        tokens.dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        gate_cap=gate_cap,
        up_cap=up_cap,
        w1_b_kn=w1_b_kn,
        w2_b_kn=w2_b_kn,
        n_sorted=n_sorted,
        needs_w2_grad=needs_w2_grad,
        baseline_fc1_fn=_baseline_fc1,
        baseline_dx2_fn=_baseline_dx2,
    )


class _Inkling2SonicMoEFunction(torch.autograd.Function):
    """Unified forward/backward for Inkling 2 MoE experts using exact adjoint differentiation: saves only ``gate_up``
    (plus ``tokens`` if ``w1`` requires grad), cutting MoE activation memory by ~71% and fusing ``dSwiGLU + dS``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_weights: torch.Tensor,
        w1_param: torch.Tensor | None,
        w2_param: torch.Tensor | None,
        sorted_token_idx_i32: torch.Tensor,
        offs: torch.Tensor,
        cu_seqlens: torch.Tensor,
        lpt_perm: torch.Tensor,
        inv_map: torch.Tensor,
        w1_bank: FrozenExpertBank | None,
        w2_bank: FrozenExpertBank | None,
        gate_cap: float,
        up_cap: float,
        in_recompute: bool,
        grad_enabled: bool,
        fp8: tuple[FrozenExpertFp8 | None, FrozenExpertFp8 | None],
    ) -> torch.Tensor:
        n_recv, hidden = tokens.shape
        compute_dtype = tokens.dtype
        n_sorted = sorted_token_idx_i32.shape[0]
        recompute_tag = tokens.new_empty(0, dtype=torch.uint8)

        if n_recv == 0 or n_sorted == 0:
            ctx.save_for_backward(
                None,
                None,
                None,
                sorted_token_idx_i32,
                offs,
                cu_seqlens,
                lpt_perm,
                inv_map,
                w1_param,
                w2_param,
                recompute_tag,
            )
            ctx.gate_up_offload = None
            ctx.compute_dtype = compute_dtype
            ctx.w1_bank = w1_bank
            ctx.w2_bank = w2_bank
            ctx.gate_cap = gate_cap
            ctx.up_cap = up_cap
            ctx.sw_dtype = sorted_weights.dtype
            ctx.w1_dtype = None if w1_param is None else w1_param.dtype
            ctx.w2_dtype = None if w2_param is None else w2_param.dtype
            ctx.n_recv = n_recv
            ctx.hidden = hidden
            ctx.empty = True
            ctx.epi_dx2_op = None
            return tokens.new_zeros((n_recv, hidden))

        sw_compute = sorted_weights if sorted_weights.dtype == compute_dtype else sorted_weights.to(compute_dtype)

        fp8_w1, fp8_w2 = fp8
        ctx.fp8 = fp8
        w2_prefetched: torch.Tensor | None = None
        w2_evt: torch.cuda.Event | None = None
        if fp8_w1 is not None:
            w1 = None
        elif w1_bank is not None:
            w1 = _dequant_bank_matmul(w1_bank, offs, compute_dtype)
            if (
                in_recompute
                and tokens.is_cuda
                and not _is_cuda_graph_capturing()
                and _has_bank_recompute_headroom is not None
                and _has_bank_recompute_headroom(tokens.device, w1.nbytes, w1.nbytes // 2)
            ):
                recompute_tag._recompute_w1 = w1
                if _RECOMPUTE_EPHEMERAL_OBSERVER is not None:
                    _RECOMPUTE_EPHEMERAL_OBSERVER(w1.nbytes)
            # Double-buffered async side-stream prefetch of w2_bank overlapped with fc1 + SwiGLU (EP4 Inkling-2-Small).
            if (
                w2_bank is not None
                and fp8_w2 is None
                and tokens.is_cuda
                and not _is_cuda_graph_capturing()
                and _has_bank_recompute_headroom is not None
                and _has_bank_recompute_headroom(tokens.device, w1.nbytes // 2, 0)
            ):
                cur_stream = torch.cuda.current_stream(tokens.device)
                deq_stream = _get_dequant_stream(tokens.device)
                offs_evt = torch.cuda.Event()
                offs_evt.record(cur_stream)
                deq_stream.wait_event(offs_evt)
                with torch.cuda.stream(deq_stream):
                    w2_prefetched = _dequant_bank_matmul(w2_bank, offs, compute_dtype)
                offs.record_stream(deq_stream)
                w2_evt = torch.cuda.Event()
                w2_evt.record(deq_stream)
        else:
            assert w1_param is not None
            w1 = w1_param if w1_param.dtype == compute_dtype else w1_param.to(compute_dtype)

        epi_bundle = None
        if fp8_w1 is None and fp8_w2 is None:
            epi_bundle = _resolve_sonic_epilogue_bundle(
                tokens,
                w1,
                w2_param,
                w2_bank,
                n_sorted=n_sorted,
                gate_cap=gate_cap,
                up_cap=up_cap,
            )
        if epi_bundle is not None and epi_bundle.fwd_fc1 is not None:
            gate_up, gated = run_inkling2_fc1_swiglu_epilogue(
                epi_bundle.fwd_fc1, tokens, w1, cu_seqlens, sorted_token_idx_i32
            )
            del w1
            if _OFFLOAD_BYTES_OBSERVER is not None:
                _OFFLOAD_BYTES_OBSERVER(gate_up.nbytes)
        else:
            if fp8_w1 is not None:
                gate_up = fp8_w1.project(gather_rows_i32(tokens, sorted_token_idx_i32), offs)
            else:
                gate_up = grouped_mm_varlen_m(
                    tokens, w1, offs, cu_seqlens=cu_seqlens, a_idx_i32=sorted_token_idx_i32, lpt_perm=lpt_perm
                )
            del w1

            if _OFFLOAD_BYTES_OBSERVER is not None:
                _OFFLOAD_BYTES_OBSERVER(gate_up.nbytes)

            gated = (
                _softcapped_swiglu_packed_fwd(gate_up, gate_cap, up_cap)
                if fp8_w2 is None
                else _softcapped_swiglu_fp8(gate_up, gate_cap, up_cap)
            )

        gate_up_offload = None
        if (
            _OFFLOAD_SESSION_GETTER is not None
            and not in_recompute
            and grad_enabled
            and any(ctx.needs_input_grad[:4])
            and (not tokens.is_cuda or not _is_cuda_graph_capturing())
        ):
            off_session = _OFFLOAD_SESSION_GETTER()
            if off_session is not None:
                gate_up_offload = off_session.enqueue_d2h(gate_up)
                if gate_up_offload is not None:
                    gate_up = None

        if fp8_w2 is not None:
            w2 = None
        elif w2_bank is not None:
            if w2_prefetched is not None and w2_evt is not None:
                cur_stream = torch.cuda.current_stream(tokens.device)
                cur_stream.wait_event(w2_evt)
                w2_prefetched.record_stream(cur_stream)
                w2 = w2_prefetched
                w2_prefetched = None
            else:
                w2 = _dequant_bank_matmul(w2_bank, offs, compute_dtype)
            if (
                in_recompute
                and tokens.is_cuda
                and not _is_cuda_graph_capturing()
                and _has_bank_recompute_headroom is not None
                and _has_bank_recompute_headroom(tokens.device, w2.nbytes, 0)
            ):
                recompute_tag._recompute_w2 = w2
                if _RECOMPUTE_EPHEMERAL_OBSERVER is not None:
                    _RECOMPUTE_EPHEMERAL_OBSERVER(w2.nbytes)
        else:
            assert w2_param is not None
            w2 = w2_param if w2_param.dtype == compute_dtype else w2_param.to(compute_dtype)

        down_out = (
            grouped_mm_varlen_m(gated, w2, offs, cu_seqlens=cu_seqlens, lpt_perm=lpt_perm)
            if fp8_w2 is None
            else fp8_w2.project(gated, offs)
        )
        del gated, w2

        out = _gather_reduce(down_out, inv_map, sw_compute)
        del down_out

        need_tokens_for_w1 = w1_param is not None and w1_param.requires_grad
        ctx.save_for_backward(
            tokens if need_tokens_for_w1 else None,
            gate_up,
            sw_compute,
            sorted_token_idx_i32,
            offs,
            cu_seqlens,
            lpt_perm,
            inv_map,
            w1_param,
            w2_param,
            recompute_tag,
        )
        ctx.gate_up_offload = gate_up_offload
        ctx.compute_dtype = compute_dtype
        ctx.w1_bank = w1_bank
        ctx.w2_bank = w2_bank
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        ctx.sw_dtype = sorted_weights.dtype
        ctx.w1_dtype = None if w1_param is None else w1_param.dtype
        ctx.w2_dtype = None if w2_param is None else w2_param.dtype
        ctx.n_recv = n_recv
        ctx.hidden = hidden
        ctx.empty = False
        needs_w2_grad = w2_param is not None and w2_param.requires_grad
        ctx.epi_dx2_op = (
            None
            if epi_bundle is None
            else (epi_bundle.bwd_dx2_full if needs_w2_grad else epi_bundle.bwd_dx2_no_aprime)
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_sw, needs_w1, needs_w2 = ctx.needs_input_grad[:4]
        offload_handle = getattr(ctx, "gate_up_offload", None)
        ctx.gate_up_offload = None
        (
            tokens,
            gate_up,
            sw_compute,
            sorted_token_idx_i32,
            offs,
            cu_seqlens,
            lpt_perm,
            inv_map,
            w1_param,
            w2_param,
            recompute_tag,
        ) = ctx.saved_tensors

        cached_w1 = getattr(recompute_tag, "_recompute_w1", None)
        if cached_w1 is not None:
            recompute_tag._recompute_w1 = None
        cached_w2 = getattr(recompute_tag, "_recompute_w2", None)
        if cached_w2 is not None:
            recompute_tag._recompute_w2 = None

        if not (needs_x or needs_sw or needs_w1 or needs_w2):
            return (None,) * 16

        if ctx.empty:
            gx = (
                torch.zeros((ctx.n_recv, ctx.hidden), device=grad_out.device, dtype=grad_out.dtype)
                if needs_x
                else None
            )
            gsw = torch.zeros((0,), device=grad_out.device, dtype=ctx.sw_dtype) if needs_sw else None
            gw1 = torch.zeros_like(w1_param) if (needs_w1 and w1_param is not None) else None
            gw2 = torch.zeros_like(w2_param) if (needs_w2 and w2_param is not None) else None
            return (gx, gsw, gw1, gw2) + (None,) * 12

        compute_dtype = ctx.compute_dtype
        do = grad_out.contiguous() if any(s == 0 for s in grad_out.stride()) or grad_out.stride(-1) != 1 else grad_out
        if do.dtype != compute_dtype:
            do = do.to(compute_dtype)

        # Kick off H2D for this slot (if not already prefetched) and 1-layer-ahead prefetch for slot-1
        # so PCIe H2D overlaps completely with fc2_dX and the surrounding layer backward.
        if offload_handle is not None:
            offload_handle.prepare_backward()

        # 1. Unscaled fc2_dX: dA_tilde[i] = dO[tok(i)] @ W2[e(i)]^T (zero grad_expert buffer).
        w1_prefetched: torch.Tensor | None = None
        w1_evt: torch.cuda.Event | None = None
        fp8_w1, fp8_w2 = ctx.fp8
        if fp8_w2 is not None:
            w2 = None
        elif ctx.w2_bank is not None:
            if cached_w2 is not None and cached_w2.dtype == compute_dtype:
                w2 = cached_w2
            else:
                w2 = _dequant_bank_matmul(ctx.w2_bank, offs, compute_dtype)
            cached_w2 = None
        else:
            assert w2_param is not None
            w2 = w2_param if w2_param.dtype == compute_dtype else w2_param.to(compute_dtype)

        # Prefetch w1_bank on the side stream overlapped with fc2_dX + fused dSwiGLU/dS when uncached.
        if (
            needs_x
            and ctx.w1_bank is not None
            and fp8_w1 is None
            and w2 is not None
            and cached_w1 is None
            and do.is_cuda
            and not _is_cuda_graph_capturing()
            and _has_bank_recompute_headroom is not None
            and _has_bank_recompute_headroom(do.device, w2.nbytes * 2, 0)
        ):
            cur_stream = torch.cuda.current_stream(do.device)
            deq_stream = _get_dequant_stream(do.device)
            offs_evt = torch.cuda.Event()
            offs_evt.record(cur_stream)
            deq_stream.wait_event(offs_evt)
            with torch.cuda.stream(deq_stream):
                w1_prefetched = _dequant_bank_matmul(ctx.w1_bank, offs, compute_dtype)
            offs.record_stream(deq_stream)
            w1_evt = torch.cuda.Event()
            w1_evt.record(deq_stream)

        epi_dx2_op = getattr(ctx, "epi_dx2_op", None)
        w2_b_kn = w2 is not None and w2.stride(1) == 1 and w2.stride(2) != 1
        if (
            epi_dx2_op is not None
            and offload_handle is None
            and gate_up is not None
            and epi_dx2_op.b_kn == w2_b_kn
            and ((not needs_w2) or epi_dx2_op.writes_aprime)
        ):
            # Fused SM90 WGMMA epilogue: dO[tok(i)] @ W2^T + exact softcapped dSwiGLU + dS (+ optional a_prime)
            # in a single persistent kernel pass (eliminating da_tilde HBM round-trip and standalone Triton bwd).
            d_gate_up, d_sw_fp32, a_prime = run_inkling2_dx2_dswiglu_epilogue(
                epi_dx2_op,
                do,
                w2,
                gate_up,
                sw_compute,
                cu_seqlens,
                sorted_token_idx_i32,
            )
            del w2
            if not (needs_x or needs_w1):
                d_gate_up = None
            if not needs_sw:
                d_sw_fp32 = None
            if not needs_w2:
                a_prime = None
        else:
            if fp8_w2 is not None:
                da_tilde = fp8_w2.project(gather_rows_i32(do, sorted_token_idx_i32), offs, backward=True)
            else:
                da_tilde = grouped_mm_varlen_m(
                    do,
                    w2.transpose(-2, -1),
                    offs,
                    cu_seqlens=cu_seqlens,
                    a_idx_i32=sorted_token_idx_i32,
                    lpt_perm=lpt_perm,
                )
            del w2

            # 2. Fused dSoftcappedSwiGLU + exact adjoint dS (+ optional a_prime for trainable dW2).
            if offload_handle is not None:
                gate_up = offload_handle.wait_for_gpu()
            d_gate_up, d_sw_fp32, a_prime = _dswiglu_ds_bwd(
                gate_up,
                da_tilde,
                sw_compute,
                ctx.gate_cap,
                ctx.up_cap,
                write_dgu=bool(needs_x or needs_w1),
                write_ds=bool(needs_sw),
                write_aprime=bool(needs_w2),
            )
            if offload_handle is not None:
                offload_handle.release_staging()
                gate_up = None
            del da_tilde

        # 3. Optional trainable dW2 = (s * A)^T @ dO[tok(i)] = (dO[tok(i)]^T @ (s * A))^T.
        grad_w2 = None
        if needs_w2 and a_prime is not None:
            dw2_t = grouped_mm_varlen_k(
                do.t(),
                a_prime,
                offs,
                cu_seqlens=cu_seqlens,
                a_idx_i32=sorted_token_idx_i32,
                lpt_perm=lpt_perm,
            )
            grad_w2 = dw2_t.transpose(1, 2).contiguous()
            if ctx.w2_dtype is not None and grad_w2.dtype != ctx.w2_dtype:
                grad_w2 = grad_w2.to(ctx.w2_dtype)
            del dw2_t, a_prime

        # 4. fc1_dX + atomic-free gather_reduce.
        grad_tokens = None
        if needs_x and d_gate_up is not None:
            if fp8_w1 is not None:
                dx_sorted = fp8_w1.project(d_gate_up, offs, backward=True)
            else:
                if ctx.w1_bank is not None:
                    if w1_prefetched is not None and w1_evt is not None:
                        cur_stream = torch.cuda.current_stream(do.device)
                        cur_stream.wait_event(w1_evt)
                        w1_prefetched.record_stream(cur_stream)
                        w1 = w1_prefetched
                        w1_prefetched = None
                    elif cached_w1 is not None and cached_w1.dtype == compute_dtype:
                        w1 = cached_w1
                    else:
                        w1 = _dequant_bank_matmul(ctx.w1_bank, offs, compute_dtype)
                    cached_w1 = None
                else:
                    assert w1_param is not None
                    w1 = w1_param if w1_param.dtype == compute_dtype else w1_param.to(compute_dtype)
                dx_sorted = grouped_mm_varlen_m(
                    d_gate_up, w1.transpose(-2, -1), offs, cu_seqlens=cu_seqlens, lpt_perm=lpt_perm
                )
                del w1
            grad_tokens = _gather_reduce(dx_sorted, inv_map)
            del dx_sorted

        # 5. Optional trainable dW1 = tokens[tok(i)]^T @ d_gate_up.
        grad_w1 = None
        if needs_w1 and d_gate_up is not None and tokens is not None:
            grad_w1 = grouped_mm_varlen_k(
                tokens.t(),
                d_gate_up,
                offs,
                cu_seqlens=cu_seqlens,
                a_idx_i32=sorted_token_idx_i32,
                lpt_perm=lpt_perm,
            )
            if ctx.w1_dtype is not None and grad_w1.dtype != ctx.w1_dtype:
                grad_w1 = grad_w1.to(ctx.w1_dtype)

        grad_sw = None if d_sw_fp32 is None else d_sw_fp32.to(ctx.sw_dtype)
        return (grad_tokens, grad_sw, grad_w1, grad_w2) + (None,) * 12


def inkling2_sonic_moe_experts(
    tokens: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    experts_per_rank: int,
    gate_cap: float,
    up_cap: float,
    w1_param: torch.Tensor | None = None,
    w2_param: torch.Tensor | None = None,
    w1_bank: FrozenExpertBank | None = None,
    w2_bank: FrozenExpertBank | None = None,
    recv_counts: tuple[int, ...] | None = None,
    fp8: tuple[FrozenExpertFp8 | None, FrozenExpertFp8 | None] = (None, None),
) -> torch.Tensor:
    """Run Inkling 2's routed experts through exact SonicMoE adjoint differentiation and QuACK SM90+ grouped GEMMs."""
    sort_fn = _sort_routing_by_expert if _sort_routing_by_expert is not None else _cpu_sort_routing_by_expert
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_fn(topk_idx, topk_weights, experts_per_rank, recv_counts)
    cu_seqlens, lpt_perm = build_cu_seqlens_and_lpt(offs, counts=recv_counts)
    sorted_token_idx_i32 = sorted_token_idx.to(torch.int32).contiguous()
    if any(fp8) and not meets_wave_occupancy_gate(sorted_token_idx_i32.numel()):
        fp8 = (None, None)
    grad_enabled = torch.is_grad_enabled()
    in_recompute = (
        grad_enabled
        and (tokens.requires_grad or sorted_weights.requires_grad)
        and tokens.is_cuda
        and torch._C._current_graph_task_id() != -1
    )
    return _Inkling2SonicMoEFunction.apply(
        tokens,
        sorted_weights,
        w1_param,
        w2_param,
        sorted_token_idx_i32,
        offs,
        cu_seqlens,
        lpt_perm,
        inv_map,
        w1_bank,
        w2_bank,
        float(gate_cap),
        float(up_cap),
        in_recompute,
        grad_enabled,
        fp8,
    )


def warm_inkling2_sonic_moe_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    width: int = 128,
    needs_w2_grad: bool = False,
    fp8_width: int | None = None,
) -> None:
    """Compile the SonicMoE Triton kernels and probe QuACK grouped GEMM capabilities on ``device``. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return
    get_quack_grouped_caps(device, dtype)
    if fp8_width and sm90_fp8_moe_enabled() and probe_sm90_fp8_grouped_mm(device, dtype):
        _softcapped_swiglu_fp8(torch.zeros((16, 2 * fp8_width), device=device, dtype=dtype), 4.0, 25.0)
    gu = torch.zeros((16, 2 * width), device=device, dtype=dtype)
    dat = torch.zeros((16, width), device=device, dtype=dtype)
    sw = torch.zeros((16,), device=device, dtype=dtype)
    idx_w = torch.zeros((16,), device=device, dtype=torch.int32)
    gather_rows_i32(dat, idx_w)
    _softcapped_swiglu_packed_fwd(gu, 4.0, 25.0)
    _dswiglu_ds_bwd(gu, dat, sw, 4.0, 25.0, write_dgu=True, write_ds=True, write_aprime=needs_w2_grad)
