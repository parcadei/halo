"""SonicMoE exact-adjoint grouped MoE kernels, QuACK SM90 persistent grouped GEMM dispatch, and async DeepEP overlap
for Gemma 4 routed experts.

Replaces the baseline per-op autograd chain (``MoEGatherPermute -> grouped_mm -> GeGLU -> grouped_mm ->
MoEWeightedUnpermute``) with a single unified autograd function implementing the exact SonicMoE adjoint identity
(arXiv:2512.14080, Appendix C) with zero token-rounding approximations:

  - Forward saves only ``recv_x`` and ``gate_up`` (dropping ``sorted_tokens``, ``gated``, and ``down_out``), cutting
    MoE activation memory by ~73% and HBM traffic proportionally.
  - Backward computes the unscaled ``dA_tilde = dO[tok] @ W2^T``, then in one fused Triton pass recomputes
    ``A = gelu_tanh(gate) * up`` in registers to produce exact ``ds = <dA_tilde, A>``, ``A_prime = s * A``, and
    ``dH = dGeGLU(s * dA_tilde, gate, up)`` without ever materializing ``dY = s * dO[tok]``.
  - Under Expert Parallelism, launches 22-SM DeepEP ``dispatch`` asynchronously before the caller's 110-SM dense
    MLP side stream (preventing Hopper single-FIFO serialization under ``CUDA_DEVICE_MAX_CONNECTIONS=1``), and in
    backward launches 22-SM ``dispatch_backward`` asynchronously immediately before the 110-SM deferred weight
    gradients ``fc2_dW`` and ``fc1_dW``.
  - Optionally dispatches grouped GEMMs through ``quack.gemm_interface.gemm_tuned`` (persistent ping-pong WGMMA with
    native TMA Gather-A and LPT skew scheduling), guarded by a mandatory 2-call distinct-buffer + empty-expert
    runtime probe to catch TVM-FFI stale TMA descriptor bugs and fall back cleanly to ``F.grouped_mm``.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _libdevice_tanh
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _libdevice_tanh = None  # type: ignore[assignment]

try:
    from halo.kernels.fused_glu import is_gelu_tanh_activation as _fused_glu_is_gelu_tanh
    from halo.kernels.moe_route_sort import sort_routing_by_expert as _halo_sort_routing
    from halo.kernels.moe_route_sort import warm_route_sort_kernels as _halo_warm_route_sort
except ImportError:
    _fused_glu_is_gelu_tanh = None
    _halo_sort_routing = None
    _halo_warm_route_sort = None

logger = logging.getLogger(__name__)

SONIC_MOE_DTYPES = (torch.bfloat16,)
_WARMUP_TOKENS = 16
_QUACK_PROBE_ATOL = 5e-2

# Latched per-(device_idx, dtype) QuACK capability probe results.
_quack_caps_cache: dict[tuple[int, torch.dtype], _QuackCaps] = {}
# Latched warmup keys: (device_idx, dtype, hidden, intermediate, num_local_experts, top_k).
_warmed_sonic_keys: set[tuple[int, torch.dtype, int, int, int, int]] = set()


def sonic_moe_enabled() -> bool:
    """Opt-out switch for Gemma 4 SonicMoE exact-adjoint routing (on by default)."""
    return env_flag("HALO_GEMMA4_SONIC_MOE", True)


def sonic_quack_enabled() -> bool:
    """Opt-out switch for QuACK SM90 persistent grouped GEMM inside Gemma 4 SonicMoE (on by default)."""
    return env_flag("HALO_GEMMA4_SONIC_QUACK", True)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


_GELU_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Return True iff ``act_fn`` matches ``F.gelu(..., approximate='tanh')`` bit for bit on the probe vector."""
    if _fused_glu_is_gelu_tanh is not None:
        return bool(_fused_glu_is_gelu_tanh(act_fn))
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_GELU_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = F.gelu(probe, approximate="tanh")
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        return False


def _sort_routing(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable expert-sorted routing matching ``halo.kernels.moe_route_sort.sort_routing_by_expert``."""
    if _halo_sort_routing is not None:
        return _halo_sort_routing(experts, weights, num_local_experts, counts)
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    n_rows, top_k = experts.shape
    device = experts.device
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=device, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        if not bool(valid.all().item()):
            raise RuntimeError("An expert id outside the local experts at ep_size 1")
    else:
        num_valid = sum(counts)
        if int(valid.sum().item()) != num_valid:
            raise RuntimeError("DeepEP receive counts disagree with the received expert ids")
        valid_idx = torch.nonzero(valid, as_tuple=True)[0]
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    sorted_weights = flat_weights[order]
    bc = (
        torch.bincount(sorted_expert_ids.long(), minlength=num_local_experts)
        if sorted_expert_ids.numel()
        else torch.zeros(num_local_experts, device=device, dtype=torch.long)
    )
    offs = torch.cumsum(bc, 0, dtype=torch.int32)
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((n_rows, top_k), n_sorted, dtype=torch.long, device=device)
    if n_sorted > 0:
        tok_order = torch.argsort(sorted_token_idx, stable=True)
        rp = sorted_token_idx.index_select(0, tok_order)
        tok_counts = torch.bincount(sorted_token_idx, minlength=n_rows)
        starts = torch.cumsum(tok_counts, 0) - tok_counts
        slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
        inv_map[rp, slot] = tok_order
    return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map


# ---------------------------------------------------------------------------
# Fused Triton kernels: GeGLU-tanh fwd, SonicMoE adjoint bwd, gather-reduce,
# and stable slot-order router-weight gradient scatter.
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _geglu_tanh_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        n_rows,
        M,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
        M_ALIGNED: tl.constexpr,
    ):
        """Fused ``gelu_tanh(gate) * up`` over packed ``[N_sorted, 2*M]`` with int64 row offsets."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        rows = pid_r * ROWS + tl.arange(0, ROWS).to(tl.int64)
        row_mask = rows < n_rows
        cols_raw = pid_c * BLOCK_M + tl.arange(0, BLOCK_M)
        if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
        else:
            cols = cols_raw
        col_mask = cols < M
        mask = row_mask[:, None] & col_mask[None, :]
        stride_in = tl.zeros((), dtype=tl.int64) + 2 * M
        stride_out = tl.zeros((), dtype=tl.int64) + M
        base_in = rows[:, None] * stride_in + cols[None, :]
        gate = tl.load(gate_up_ptr + base_in, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + base_in + M, mask=mask, other=0.0).to(tl.float32)
        t = _libdevice_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
        act = 0.5 * gate * (1.0 + t)
        out = act * up
        tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["compute_ds", "compute_aprime"])
    def _geglu_tanh_bwd_ds_aprime_kernel(
        gate_up_ptr,
        da_tilde_ptr,
        weights_ptr,
        dh_ptr,
        ds_ptr,
        a_prime_ptr,
        M,
        compute_ds,
        compute_aprime,
        BLOCK_M: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        M_ALIGNED: tl.constexpr,
    ):
        """SonicMoE exact-adjoint activation backward: in one pass over ``gate_up`` and unscaled ``dA_tilde``,
        recomputes ``A = gelu_tanh(gate) * up`` in registers to produce:
          - ``ds[row] = <dA_tilde[row], A_q[row]>`` (fp32 router-weight gradient),
          - ``A_prime[row] = s[row] * A_q[row]`` (for ``fc2_dW``),
          - ``dH[row] = dGeGLU(s[row] * dA_tilde[row], gate[row], up[row])`` (for ``fc1_dX`` and ``fc1_dW``).
        """
        row = tl.program_id(0).to(tl.int64)
        s = tl.load(weights_ptr + row).to(tl.float32)
        stride_2m = tl.zeros((), dtype=tl.int64) + 2 * M
        stride_m = tl.zeros((), dtype=tl.int64) + M
        row_2m = row * stride_2m
        row_m = row * stride_m
        out_dtype = gate_up_ptr.dtype.element_ty

        if SINGLE_PASS:
            cols_raw = tl.arange(0, BLOCK_M)
            if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
            else:
                cols = cols_raw
            mask = cols < M
            gate = tl.load(gate_up_ptr + row_2m + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_2m + M + cols, mask=mask, other=0.0).to(tl.float32)
            da_tilde = tl.load(da_tilde_ptr + row_m + cols, mask=mask, other=0.0).to(tl.float32)

            t = _libdevice_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
            act = 0.5 * gate * (1.0 + t)
            a_q = (act * up).to(out_dtype).to(tl.float32)

            if compute_ds:
                ds_val = tl.sum(tl.where(mask, da_tilde * a_q, 0.0), axis=0)
                tl.store(ds_ptr + row, ds_val)
            if compute_aprime:
                tl.store(a_prime_ptr + row_m + cols, (s * a_q).to(out_dtype), mask=mask)

            da = s * da_tilde
            inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
            act_grad = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * inner_grad
            dgate = da * up * act_grad
            dup = da * act
            tl.store(dh_ptr + row_2m + cols, dgate.to(out_dtype), mask=mask)
            tl.store(dh_ptr + row_2m + M + cols, dup.to(out_dtype), mask=mask)
        else:
            ds_acc = tl.zeros((), dtype=tl.float32)
            for start in range(0, M, BLOCK_M):
                cols_raw = start + tl.arange(0, BLOCK_M)
                if M_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
                    cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_M)
                else:
                    cols = cols_raw
                mask = cols < M
                gate = tl.load(gate_up_ptr + row_2m + cols, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(gate_up_ptr + row_2m + M + cols, mask=mask, other=0.0).to(tl.float32)
                da_tilde = tl.load(da_tilde_ptr + row_m + cols, mask=mask, other=0.0).to(tl.float32)

                t = _libdevice_tanh(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate))
                act = 0.5 * gate * (1.0 + t)
                a_q = (act * up).to(out_dtype).to(tl.float32)

                if compute_ds:
                    ds_acc = ds_acc + tl.sum(tl.where(mask, da_tilde * a_q, 0.0), axis=0)
                if compute_aprime:
                    tl.store(a_prime_ptr + row_m + cols, (s * a_q).to(out_dtype), mask=mask)

                da = s * da_tilde
                inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
                act_grad = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * inner_grad
                dgate = da * up * act_grad
                dup = da * act
                tl.store(dh_ptr + row_2m + cols, dgate.to(out_dtype), mask=mask)
                tl.store(dh_ptr + row_2m + M + cols, dup.to(out_dtype), mask=mask)
            if compute_ds:
                tl.store(ds_ptr + row, ds_acc)

    @triton.jit(do_not_specialize=["n_src"])
    def _sonic_gather_reduce_kernel(
        src_ptr,
        weight_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        H_ALIGNED: tl.constexpr,
        H_DIVISIBLE: tl.constexpr,
    ):
        """Atomic-free 128-bit gather-reduce with uniform CTA-level skipping of padded sentinel slots."""
        row = tl.program_id(0).to(tl.int64)
        cols_raw = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        if H_ALIGNED:  # noqa: SIM108 - Triton constexpr branch pruning
            cols = tl.max_contiguous(tl.multiple_of(cols_raw, 8), BLOCK_H)
        else:
            cols = cols_raw
        col_mask = cols < hidden
        hidden64 = tl.zeros((), dtype=tl.int64) + hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            if src_row < n_src:
                if H_DIVISIBLE:  # noqa: SIM108 - Triton constexpr branch pruning
                    vals = tl.load(src_ptr + src_row * hidden64 + cols).to(tl.float32)
                else:
                    vals = tl.load(src_ptr + src_row * hidden64 + cols, mask=col_mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(weight_ptr + src_row).to(tl.float32)
                    vals = vals * w
                acc = acc + vals
        out_vals = acc.to(out_ptr.dtype.element_ty)
        if H_DIVISIBLE:  # noqa: SIM108 - Triton constexpr branch pruning
            tl.store(out_ptr + row * hidden64 + cols, out_vals)
        else:
            tl.store(out_ptr + row * hidden64 + cols, out_vals, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "n_sorted"])
    def _scatter_weights_bwd_kernel(
        ds_ptr,
        recv_topk_idx_ptr,
        inv_map_ptr,
        sorted_expert_ptr,
        out_ptr,
        n_rows,
        n_local,
        n_sorted,
        TOP_K: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Map expert-sorted router-weight grads ``ds [N_sorted]`` back to token-slot layout ``[N_recv, TOP_K]``
        without saving a separate ``dest`` tensor. Exact for both distinct and duplicate expert ids per token."""
        rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
        row_mask = rows < n_rows
        n_sorted64 = tl.zeros((), dtype=tl.int64) + n_sorted
        for k in tl.static_range(TOP_K):
            e = tl.load(recv_topk_idx_ptr + rows * TOP_K + k, mask=row_mask, other=-1).to(tl.int64)
            valid_e = row_mask & (e >= 0) & (e < n_local)
            occ = tl.zeros((BLOCK_ROWS,), dtype=tl.int32)
            for kp in tl.static_range(TOP_K):
                if kp < k:
                    ep = tl.load(recv_topk_idx_ptr + rows * TOP_K + kp, mask=row_mask, other=-2).to(tl.int64)
                    occ = occ + tl.where(valid_e & (ep == e), 1, 0)
            matched_val = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)
            seen = tl.zeros((BLOCK_ROWS,), dtype=tl.int32)
            for m in tl.static_range(TOP_K):
                j = tl.load(inv_map_ptr + rows * TOP_K + m, mask=valid_e, other=n_sorted64).to(tl.int64)
                j_valid = valid_e & (j < n_sorted)
                se = tl.load(sorted_expert_ptr + j, mask=j_valid, other=-3).to(tl.int64)
                is_match = j_valid & (se == e)
                take = is_match & (seen == occ)
                w_grad = tl.load(ds_ptr + j, mask=take, other=0.0).to(tl.float32)
                matched_val = matched_val + tl.where(take, w_grad, 0.0)
                seen = seen + tl.where(is_match, 1, 0)
            tl.store(out_ptr + rows * TOP_K + k, matched_val, mask=row_mask)


# ---------------------------------------------------------------------------
# Host wrappers + exact CPU/eager fallbacks for the fused Triton kernels
# ---------------------------------------------------------------------------


def _geglu_tanh_fwd(gate_up: torch.Tensor) -> torch.Tensor:
    """``gelu_tanh(gate) * up`` over packed ``[N, 2*M]``."""
    n_rows, two_m = gate_up.shape
    m = two_m // 2
    if n_rows == 0:
        return torch.empty((0, m), device=gate_up.device, dtype=gate_up.dtype)
    if gate_up.is_cuda and triton is not None:
        gate_up_c = gate_up.contiguous()
        out = torch.empty((n_rows, m), device=gate_up.device, dtype=gate_up.dtype)
        block_m, rows = (1024, 4) if m <= 1024 else (512, 8)
        m_aligned = m % 8 == 0
        grid = (_cdiv(n_rows, rows), _cdiv(m, block_m))
        _geglu_tanh_fwd_kernel[grid](
            gate_up_c,
            out,
            n_rows,
            m,
            BLOCK_M=block_m,
            ROWS=rows,
            M_ALIGNED=m_aligned,
            num_warps=8,
        )
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    acc_dtype = torch.promote_types(gate.dtype, torch.float32)
    g = gate.to(acc_dtype)
    u = up.to(acc_dtype)
    return (F.gelu(g, approximate="tanh") * u).to(gate_up.dtype)


def _geglu_tanh_bwd_ds_aprime(
    gate_up: torch.Tensor,
    da_tilde: torch.Tensor,
    sorted_weights: torch.Tensor,
    *,
    compute_ds: bool,
    compute_aprime: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """SonicMoE exact-adjoint activation backward returning ``(dH, ds, A_prime)``."""
    n_rows, two_m = gate_up.shape
    m = two_m // 2
    dtype = gate_up.dtype
    device = gate_up.device
    if n_rows == 0:
        dh = torch.empty((0, two_m), device=device, dtype=dtype)
        ds = torch.empty((0,), device=device, dtype=torch.float32) if compute_ds else None
        a_prime = torch.empty((0, m), device=device, dtype=dtype) if compute_aprime else None
        return dh, ds, a_prime

    if gate_up.is_cuda and triton is not None:
        gate_up_c = gate_up.contiguous()
        da_tilde_c = da_tilde.contiguous()
        weights_c = sorted_weights.to(torch.float32).contiguous()
        dh = torch.empty((n_rows, two_m), device=device, dtype=dtype)
        ds = torch.empty((n_rows,), device=device, dtype=torch.float32) if compute_ds else None
        a_prime = torch.empty((n_rows, m), device=device, dtype=dtype) if compute_aprime else None
        single_pass = m <= 1024
        block_m = _next_power_of_2(m) if single_pass else 1024
        m_aligned = m % 8 == 0
        _geglu_tanh_bwd_ds_aprime_kernel[(n_rows,)](
            gate_up_c,
            da_tilde_c,
            weights_c,
            dh,
            ds if ds is not None else weights_c,
            a_prime if a_prime is not None else da_tilde_c,
            m,
            int(compute_ds),
            int(compute_aprime),
            BLOCK_M=block_m,
            SINGLE_PASS=single_pass,
            M_ALIGNED=m_aligned,
            num_warps=4 if block_m <= 512 else 8,
        )
        return dh, ds, a_prime

    # Pure-PyTorch fallback (keeps fp64 precision for torch.autograd.gradcheck).
    acc_dtype = torch.promote_types(dtype, torch.float32)
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.to(acc_dtype)
    u = up.to(acc_dtype)
    dat = da_tilde.to(acc_dtype)
    s = sorted_weights.to(acc_dtype).unsqueeze(-1)
    t = torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))
    act = 0.5 * g * (1.0 + t)
    a_q = (act * u).to(dtype).to(acc_dtype)
    ds = (dat * a_q).sum(dim=-1) if compute_ds else None
    a_prime = (s * a_q).to(dtype) if compute_aprime else None
    da = s * dat
    inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * g * g)
    act_grad = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
    dgate = (da * u * act_grad).to(dtype)
    dup = (da * act).to(dtype)
    dh = torch.cat((dgate, dup), dim=-1)
    return dh, ds, a_prime


def _sonic_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Atomic-free ``out[r] = sum_{k} w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    if n_out == 0:
        return torch.empty((0, hidden), device=src.device, dtype=src.dtype)
    if src.shape[0] == 0:
        return torch.zeros((n_out, hidden), device=src.device, dtype=src.dtype)
    if src.is_cuda and triton is not None:
        src_c = src.contiguous()
        inv_c = inv_map.contiguous()
        out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
        block_h = 256 if hidden % 256 == 0 else 512
        h_aligned = hidden % 8 == 0
        h_divisible = hidden % block_h == 0
        grid = (n_out, _cdiv(hidden, block_h))
        _sonic_gather_reduce_kernel[grid](
            src_c,
            weight.contiguous() if weight is not None else src_c,
            inv_c,
            out,
            src_c.shape[0],
            hidden,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            BLOCK_H=block_h,
            H_ALIGNED=h_aligned,
            H_DIVISIBLE=h_divisible,
            num_warps=4,
        )
        return out
    acc_dtype = torch.promote_types(src.dtype, torch.float32)
    s_acc = src.to(acc_dtype)
    if weight is not None:
        s_acc = s_acc * weight.to(acc_dtype).unsqueeze(-1)
    pad = s_acc.new_zeros(1, hidden)
    return torch.cat((s_acc, pad), dim=0)[inv_map].sum(dim=1).to(src.dtype)


def _scatter_weights_bwd(
    ds: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    inv_map: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_local_experts: int,
) -> torch.Tensor:
    """Scatter ``ds [N_sorted]`` back into token-slot shape ``[N_recv, top_k]`` (fp32/fp64)."""
    n_rows, top_k = recv_topk_idx.shape
    n_sorted = ds.shape[0]
    if n_rows == 0 or n_sorted == 0:
        return torch.zeros((n_rows, top_k), device=ds.device, dtype=ds.dtype)
    if ds.is_cuda and triton is not None:
        out = torch.empty((n_rows, top_k), device=ds.device, dtype=torch.float32)
        block_rows = 128
        _scatter_weights_bwd_kernel[(_cdiv(n_rows, block_rows),)](
            ds.to(torch.float32).contiguous(),
            recv_topk_idx.contiguous(),
            inv_map.contiguous(),
            sorted_expert_ids.contiguous(),
            out,
            n_rows,
            num_local_experts,
            n_sorted,
            TOP_K=top_k,
            BLOCK_ROWS=block_rows,
            num_warps=4,
        )
        return out

    # Exact CPU / fp64 fallback mirroring the Triton kernel (including duplicate-expert tie-breaking).
    out = torch.zeros((n_rows, top_k), device=ds.device, dtype=ds.dtype)
    valid = (recv_topk_idx >= 0) & (recv_topk_idx < num_local_experts)
    inv_valid = inv_map < n_sorted
    safe_inv = inv_map.clamp(max=n_sorted - 1)
    inv_experts = torch.where(inv_valid, sorted_expert_ids[safe_inv], torch.full_like(inv_map, -3))
    inv_ds = torch.where(inv_valid, ds[safe_inv], torch.zeros_like(safe_inv, dtype=ds.dtype))
    for k in range(top_k):
        e = recv_topk_idx[:, k]
        valid_e = valid[:, k]
        if k > 0:
            occ = (recv_topk_idx[:, :k] == e.unsqueeze(1)).sum(dim=1)
        else:
            occ = torch.zeros((n_rows,), device=ds.device, dtype=torch.long)
        is_match = inv_valid & (inv_experts == e.unsqueeze(1))
        seen_before = is_match.cumsum(dim=1) - is_match.long()
        take = is_match & valid_e.unsqueeze(1) & (seen_before == occ.unsqueeze(1))
        out[:, k] = torch.where(take, inv_ds, torch.zeros_like(inv_ds)).sum(dim=1)
    return out


# ---------------------------------------------------------------------------
# QuACK SM90 persistent grouped GEMM backend with mandatory 2-call distinct-buffer
# probe and automatic fallback to torch.nn.functional.grouped_mm.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _QuackCaps:
    """Verified per-(device, dtype) QuACK grouped-GEMM capabilities."""

    gemm_fn: Callable[..., Any] | None = None
    varlen_m_ok: bool = False
    varlen_m_gather_a_ok: bool = False
    varlen_k_gather_a_ok: bool = False
    varlen_k_dw2_view_ok: bool = False
    varlen_k_dw2_tbuf_ok: bool = False
    varlen_k_plain_ok: bool = False
    supports_batch_permute: bool = False
    zeros_empty_varlen_k: bool = False
    probe_errors: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return self.gemm_fn is not None


_DISABLED_QUACK_CAPS = _QuackCaps()


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    """Ensure QuACK varlen/scheduler index tensors are strictly contiguous ``torch.int32``."""
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def _grouped_mm_varlen_m_eager(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact CPU / fp64 grouped GEMM ``out[s:e] = mat_a[s:e] @ mat_b[g]``."""
    n_rows = mat_a.shape[0]
    n_out = mat_b.shape[-1]
    out = torch.empty((n_rows, n_out), device=mat_a.device, dtype=mat_a.dtype)
    if n_rows == 0:
        return out
    starts = 0
    for g, end in enumerate(offs.tolist()):
        if end > starts:
            out[starts:end] = mat_a[starts:end] @ mat_b[g]
        starts = end
    return out


def _grouped_mm_varlen_k_eager(mat_a_t: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact CPU / fp64 grouped GEMM ``out[g] = mat_a_t[:, s:e] @ mat_b[s:e, :]``."""
    num_groups = offs.shape[0]
    m_out = mat_a_t.shape[0]
    n_out = mat_b.shape[1]
    out = torch.zeros((num_groups, m_out, n_out), device=mat_a_t.device, dtype=mat_a_t.dtype)
    starts = 0
    for g, end in enumerate(offs.tolist()):
        if end > starts:
            out[g] = mat_a_t[:, starts:end] @ mat_b[starts:end, :]
        starts = end
    return out


def _probe_quack_fn(
    gemm_fn: Callable[..., Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> _QuackCaps:
    """Run a live numerical + 2-call distinct-buffer + empty-expert probe against ``gemm_fn``.

    The 2-call distinct-buffer check catches TVM-FFI TMA descriptor stale-pointer reuse across identical shapes
    (see ``halo/kernels/jit_cache.py``). Every sub-capability is verified independently so partial support still
    accelerates verified GEMMs while unverified ones fall back cleanly to ``F.grouped_mm``.
    """
    try:
        params = set(inspect.signature(gemm_fn).parameters)
    except (TypeError, ValueError):
        return _DISABLED_QUACK_CAPS
    if "cu_seqlens_m" not in params or "cu_seqlens_k" not in params:
        return _DISABLED_QUACK_CAPS
    has_a_idx = "A_idx" in params
    has_bperm = "batch_idx_permute" in params

    # Probe layout includes TWO empty experts (g=0 and g=2) plus non-uniform counts (g=1: 16, g=3: 32)
    # and dimensions divisible by 128/64 (matching Gemma 4 H=2816, M=704, 2M=1408).
    num_experts = 4
    n_tokens = 24
    k_dim = 128
    n_dim = 64
    offs = _as_i32(torch.tensor([0, 16, 16, 48], device=device, dtype=torch.int32))
    cu = _as_i32(torch.tensor([0, 0, 16, 16, 48], device=device, dtype=torch.int32))
    lpt = _as_i32(torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32))
    tok_idx = _as_i32(torch.arange(48, device=device, dtype=torch.int32) % n_tokens)
    tok_idx_long = tok_idx.long()

    gen = torch.Generator(device=device)
    gen.manual_seed(17)
    errors: list[str] = []

    def _pair_check(label: str, call_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]]) -> bool:
        try:
            for call_id in (0, 1):
                got, ref = call_fn(call_id)
                if not torch.isfinite(got).all():
                    errors.append(f"{label}[call={call_id}]: non-finite output")
                    return False
                diff = (got.float() - ref.float()).abs().max().item()
                if diff > _QUACK_PROBE_ATOL:
                    errors.append(f"{label}[call={call_id}]: max_abs_diff={diff:.4g} > {_QUACK_PROBE_ATOL}")
                    return False
            return True
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            return False

    # Pre-allocate two distinct buffer sets per probe so call 1 cannot share addresses with call 0.
    a_seq = [torch.randn((48, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
    a_tok = [torch.randn((n_tokens, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
    b_std = [
        torch.randn((num_experts, k_dim, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
    ]
    b_t_base = [
        torch.randn((num_experts, n_dim, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
    ]
    b_k = [torch.randn((48, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]

    # 1. Probe batch_idx_permute support alongside plain varlen_m (both contiguous and transposed B).
    supports_bperm = False
    if has_bperm:
        supports_bperm = _pair_check(
            "varlen_m+bperm",
            lambda i: (
                _call_quack_m(gemm_fn, a_seq[i], b_std[i], cu, None, lpt),
                _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
            ),
        ) and _pair_check(
            "varlen_m+bperm+B_T",
            lambda i: (
                _call_quack_m(gemm_fn, a_seq[i], b_t_base[i].transpose(1, 2), cu, None, lpt),
                _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
            ),
        )
    perm_arg = lpt if supports_bperm else None

    varlen_m_ok = supports_bperm or (
        _pair_check(
            "varlen_m",
            lambda i: (
                _call_quack_m(gemm_fn, a_seq[i], b_std[i], cu, None, None),
                _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
            ),
        )
        and _pair_check(
            "varlen_m+B_T",
            lambda i: (
                _call_quack_m(gemm_fn, a_seq[i], b_t_base[i].transpose(1, 2), cu, None, None),
                _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
            ),
        )
    )

    # 2. Probe varlen_m + A_idx (used for fc1_fwd and fc2_dX, both contiguous B and transposed B).
    varlen_m_gather_a_ok = False
    if has_a_idx and varlen_m_ok:
        varlen_m_gather_a_ok = _pair_check(
            "varlen_m+A_idx",
            lambda i: (
                _call_quack_m(gemm_fn, a_tok[i], b_std[i], cu, tok_idx, perm_arg),
                _grouped_mm_varlen_m_eager(a_tok[i].index_select(0, tok_idx_long), b_std[i], offs),
            ),
        ) and _pair_check(
            "varlen_m+A_idx+B_T",
            lambda i: (
                _call_quack_m(gemm_fn, a_tok[i], b_t_base[i].transpose(1, 2), cu, tok_idx, perm_arg),
                _grouped_mm_varlen_m_eager(a_tok[i].index_select(0, tok_idx_long), b_t_base[i].transpose(1, 2), offs),
            ),
        )

    # 3. Probe varlen_k empty-group zeroing and A_idx gather for fc1_dW & fc2_dW.
    zeros_empty_varlen_k = False
    varlen_k_gather_a_ok = False
    varlen_k_dw2_view_ok = False
    varlen_k_dw2_tbuf_ok = False
    varlen_k_plain_ok = False

    if has_a_idx:
        # Check empty-expert zeroing by pre-filling out with 99.0 before calling varlen_k.
        def _test_vk_gather(i: int, *, prefill_zero: bool) -> tuple[torch.Tensor, torch.Tensor]:
            out = (
                torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                if prefill_zero
                else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
            )
            kw: dict[str, Any] = {"cu_seqlens_k": cu, "A_idx": tok_idx}
            if perm_arg is not None:
                kw["batch_idx_permute"] = perm_arg
            gemm_fn(a_tok[i].T, b_k[i], out, **kw)
            ref = _grouped_mm_varlen_k_eager(a_tok[i].index_select(0, tok_idx_long).T, b_k[i], offs)
            return out, ref

        if _pair_check("varlen_k+A_idx(unzeroed)", lambda i: _test_vk_gather(i, prefill_zero=False)):
            varlen_k_gather_a_ok = True
            zeros_empty_varlen_k = True
        elif _pair_check("varlen_k+A_idx(zeroed)", lambda i: _test_vk_gather(i, prefill_zero=True)):
            varlen_k_gather_a_ok = True
            zeros_empty_varlen_k = False

        if varlen_k_gather_a_ok:
            # Probe dW2 direct transposed output view: out = dW2.transpose(1, 2) [E, H, M] <- dO.T @ A'.
            def _test_dw2_view(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                dw2 = torch.zeros((num_experts, n_dim, k_dim), device=device, dtype=dtype)
                kw: dict[str, Any] = {"cu_seqlens_k": cu, "A_idx": tok_idx}
                if perm_arg is not None:
                    kw["batch_idx_permute"] = perm_arg
                gemm_fn(a_tok[i].T, b_k[i], dw2.transpose(1, 2), **kw)
                ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                return dw2, ref

            varlen_k_dw2_view_ok = _pair_check("varlen_k+dW2_view", _test_dw2_view)
            if not varlen_k_dw2_view_ok:

                def _test_dw2_tbuf(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                    dw2_t = torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    kw: dict[str, Any] = {"cu_seqlens_k": cu, "A_idx": tok_idx}
                    if perm_arg is not None:
                        kw["batch_idx_permute"] = perm_arg
                    gemm_fn(a_tok[i].T, b_k[i], dw2_t, **kw)
                    ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                    return dw2_t.transpose(1, 2).contiguous(), ref

                varlen_k_dw2_tbuf_ok = _pair_check("varlen_k+dW2_tbuf", _test_dw2_tbuf)

    if not varlen_k_gather_a_ok:

        def _test_vk_plain(i: int, *, prefill_zero: bool) -> tuple[torch.Tensor, torch.Tensor]:
            out = (
                torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                if prefill_zero
                else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
            )
            kw: dict[str, Any] = {"cu_seqlens_k": cu}
            if perm_arg is not None:
                kw["batch_idx_permute"] = perm_arg
            gemm_fn(a_seq[i].T, b_k[i], out, **kw)
            ref = _grouped_mm_varlen_k_eager(a_seq[i].T, b_k[i], offs)
            return out, ref

        if _pair_check("varlen_k_plain(unzeroed)", lambda i: _test_vk_plain(i, prefill_zero=False)):
            varlen_k_plain_ok = True
            zeros_empty_varlen_k = True
        elif _pair_check("varlen_k_plain(zeroed)", lambda i: _test_vk_plain(i, prefill_zero=True)):
            varlen_k_plain_ok = True
            zeros_empty_varlen_k = False

    if not (varlen_m_ok or varlen_k_gather_a_ok or varlen_k_plain_ok):
        return _QuackCaps(probe_errors=tuple(errors))
    return _QuackCaps(
        gemm_fn=gemm_fn,
        varlen_m_ok=varlen_m_ok,
        varlen_m_gather_a_ok=varlen_m_gather_a_ok,
        varlen_k_gather_a_ok=varlen_k_gather_a_ok,
        varlen_k_dw2_view_ok=varlen_k_dw2_view_ok,
        varlen_k_dw2_tbuf_ok=varlen_k_dw2_tbuf_ok,
        varlen_k_plain_ok=varlen_k_plain_ok,
        supports_batch_permute=supports_bperm,
        zeros_empty_varlen_k=zeros_empty_varlen_k,
        probe_errors=tuple(errors),
    )


def _call_quack_m(
    gemm_fn: Callable[..., Any],
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else a.shape[0]
    out = torch.empty((total_m, b.shape[-1]), device=a.device, dtype=a.dtype)
    kw: dict[str, Any] = {"cu_seqlens_m": _as_i32(cu_seqlens_m)}
    if a_idx is not None:
        kw["A_idx"] = _as_i32(a_idx)
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = _as_i32(batch_idx_permute)
    gemm_fn(a, b, out, **kw)
    return out


def _get_quack_caps(device: torch.device, dtype: torch.dtype) -> _QuackCaps:
    """Return cached QuACK capabilities for ``(device, dtype)``, probing once on SM90+ CUDA."""
    if not sonic_quack_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return _DISABLED_QUACK_CAPS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype)
    cached = _quack_caps_cache.get(key)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(idx)
        if major < 9:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415 - optional SM90+ kernel dep

        caps = _probe_quack_fn(gemm_tuned, device=device, dtype=dtype)
        if idx == 0:
            if caps.gemm_fn is not None:
                logger.info(
                    "Gemma4 SonicMoE QuACK probe active (varlen_m=%s, gather_a_m=%s, gather_a_k=%s, "
                    "dw2_view=%s, dw2_tbuf=%s, varlen_k_plain=%s, bperm=%s, zeros_empty_k=%s)",
                    caps.varlen_m_ok,
                    caps.varlen_m_gather_a_ok,
                    caps.varlen_k_gather_a_ok,
                    caps.varlen_k_dw2_view_ok,
                    caps.varlen_k_dw2_tbuf_ok,
                    caps.varlen_k_plain_ok,
                    caps.supports_batch_permute,
                    caps.zeros_empty_varlen_k,
                )
            elif caps.probe_errors:
                logger.warning(
                    "Gemma4 SonicMoE QuACK probe disabled (falling back to F.grouped_mm): %s",
                    "; ".join(caps.probe_errors[:4]),
                )
    except Exception as exc:
        if idx == 0:
            logger.warning("Gemma4 SonicMoE QuACK unavailable (falling back to F.grouped_mm): %s", exc)
        caps = _DISABLED_QUACK_CAPS
    _quack_caps_cache[key] = caps
    return caps


def _build_lpt_permute(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Longest-Processing-Time expert order ``[E] int32`` computed strictly on-device (zero H2D copy) so the heaviest
    experts schedule first across Hopper SMs."""
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    return _as_i32(torch.argsort(counts, descending=True))


def _varlen_m_gemm(
    a_tokens_or_sorted: torch.Tensor,
    b_weights: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None = None,
    sorted_token_idx_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped GEMM ``(A_eff) @ B`` where ``A_eff`` is either already sorted or gathered from ``a_tokens``."""
    if sorted_token_idx is not None:
        if caps.varlen_m_gather_a_ok and caps.gemm_fn is not None and cu_seqlens is not None:
            a_c = a_tokens_or_sorted if a_tokens_or_sorted.stride(-1) == 1 else a_tokens_or_sorted.contiguous()
            return _call_quack_m(
                caps.gemm_fn,
                a_c,
                b_weights,
                cu_seqlens,
                sorted_token_idx_i32,
                lpt_perm if caps.supports_batch_permute else None,
            )
        gathered = a_tokens_or_sorted.index_select(0, sorted_token_idx)
        if gathered.is_cuda:
            return F.grouped_mm(gathered, b_weights, offs=offs)
        return _grouped_mm_varlen_m_eager(gathered, b_weights, offs)

    if caps.varlen_m_ok and caps.gemm_fn is not None and cu_seqlens is not None:
        a_c = a_tokens_or_sorted if a_tokens_or_sorted.stride(-1) == 1 else a_tokens_or_sorted.contiguous()
        return _call_quack_m(
            caps.gemm_fn,
            a_c,
            b_weights,
            cu_seqlens,
            None,
            lpt_perm if caps.supports_batch_permute else None,
        )
    if a_tokens_or_sorted.is_cuda:
        return F.grouped_mm(a_tokens_or_sorted, b_weights, offs=offs)
    return _grouped_mm_varlen_m_eager(a_tokens_or_sorted, b_weights, offs)


def _varlen_k_dw1(
    recv_x: torch.Tensor,
    dh: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    sorted_token_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
) -> torch.Tensor:
    """Compute ``dW1[e] = X[tok(e)]^T @ dH[e]`` of shape ``[E, H, 2M]``."""
    num_experts = offs.shape[0]
    h_dim = recv_x.shape[-1]
    two_m = dh.shape[-1]
    need_zero = may_have_empty and not caps.zeros_empty_varlen_k
    if caps.varlen_k_gather_a_ok and caps.gemm_fn is not None and cu_seqlens is not None:
        x_c = recv_x.contiguous() if recv_x.stride(-1) != 1 else recv_x
        out = (
            torch.zeros((num_experts, h_dim, two_m), device=recv_x.device, dtype=recv_x.dtype)
            if need_zero
            else torch.empty((num_experts, h_dim, two_m), device=recv_x.device, dtype=recv_x.dtype)
        )
        kw: dict[str, Any] = {"cu_seqlens_k": _as_i32(cu_seqlens), "A_idx": _as_i32(sorted_token_idx_i32)}
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        caps.gemm_fn(x_c.T, dh, out, **kw)
        return out

    x_sorted = recv_x.index_select(0, sorted_token_idx)
    if caps.varlen_k_plain_ok and caps.gemm_fn is not None and cu_seqlens is not None:
        out = (
            torch.zeros((num_experts, h_dim, two_m), device=recv_x.device, dtype=recv_x.dtype)
            if need_zero
            else torch.empty((num_experts, h_dim, two_m), device=recv_x.device, dtype=recv_x.dtype)
        )
        kw = {"cu_seqlens_k": _as_i32(cu_seqlens)}
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        caps.gemm_fn(x_sorted.T, dh, out, **kw)
        return out
    if recv_x.is_cuda:
        return F.grouped_mm(x_sorted.T, dh, offs=offs)
    return _grouped_mm_varlen_k_eager(x_sorted.T, dh, offs)


def _varlen_k_dw2(
    a_prime: torch.Tensor,
    d_out: torch.Tensor,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: _QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    sorted_token_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
) -> torch.Tensor:
    """Compute ``dW2[e] = (A'_e)^T @ dO[tok(e)]`` of shape ``[E, M, H]``."""
    num_experts = offs.shape[0]
    m_dim = a_prime.shape[-1]
    h_dim = d_out.shape[-1]
    need_zero = may_have_empty and not caps.zeros_empty_varlen_k
    if (
        caps.varlen_k_gather_a_ok
        and (caps.varlen_k_dw2_view_ok or caps.varlen_k_dw2_tbuf_ok)
        and caps.gemm_fn is not None
        and cu_seqlens is not None
    ):
        do_c = d_out.contiguous() if d_out.stride(-1) != 1 else d_out
        kw: dict[str, Any] = {"cu_seqlens_k": _as_i32(cu_seqlens), "A_idx": _as_i32(sorted_token_idx_i32)}
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        if caps.varlen_k_dw2_view_ok:
            dw2 = (
                torch.zeros((num_experts, m_dim, h_dim), device=d_out.device, dtype=d_out.dtype)
                if need_zero
                else torch.empty((num_experts, m_dim, h_dim), device=d_out.device, dtype=d_out.dtype)
            )
            caps.gemm_fn(do_c.T, a_prime, dw2.transpose(1, 2), **kw)
            return dw2
        dw2_t = (
            torch.zeros((num_experts, h_dim, m_dim), device=d_out.device, dtype=d_out.dtype)
            if need_zero
            else torch.empty((num_experts, h_dim, m_dim), device=d_out.device, dtype=d_out.dtype)
        )
        caps.gemm_fn(do_c.T, a_prime, dw2_t, **kw)
        return dw2_t.transpose(1, 2).contiguous()

    do_sorted = d_out.index_select(0, sorted_token_idx)
    if caps.varlen_k_plain_ok and caps.gemm_fn is not None and cu_seqlens is not None:
        dw2 = (
            torch.zeros((num_experts, m_dim, h_dim), device=d_out.device, dtype=d_out.dtype)
            if need_zero
            else torch.empty((num_experts, m_dim, h_dim), device=d_out.device, dtype=d_out.dtype)
        )
        kw = {"cu_seqlens_k": _as_i32(cu_seqlens)}
        if caps.supports_batch_permute and lpt_perm is not None:
            kw["batch_idx_permute"] = _as_i32(lpt_perm)
        caps.gemm_fn(a_prime.T, do_sorted, dw2, **kw)
        return dw2
    if d_out.is_cuda:
        return F.grouped_mm(a_prime.T, do_sorted, offs=offs)
    return _grouped_mm_varlen_k_eager(a_prime.T, do_sorted, offs)


# ---------------------------------------------------------------------------
# Async DeepEP communication helpers (zero edits to sensitive deepep/ files)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferAsyncSpec:
    dispatch_async_kw: str | None
    combine_async_kw: str | None
    dispatch_has_prev: bool
    combine_has_prev: bool
    dispatch_has_alloc_comm: bool
    combine_has_alloc_comm: bool
    layout_async_kw: str | None
    layout_has_prev: bool
    layout_has_alloc_comm: bool
    has_capture: bool

    @property
    def can_async_dispatch(self) -> bool:
        return self.dispatch_async_kw is not None and self.dispatch_has_prev and self.has_capture

    @property
    def can_async_combine(self) -> bool:
        return self.combine_async_kw is not None and self.combine_has_prev and self.has_capture

    @property
    def can_async_layout(self) -> bool:
        return self.layout_async_kw is not None and self.layout_has_prev and self.has_capture


@functools.lru_cache(maxsize=16)
def _inspect_buffer_async_spec(buf_cls: type) -> _BufferAsyncSpec:
    def _params(method_name: str) -> set[str]:
        fn = getattr(buf_cls, method_name, None)
        if fn is None:
            return set()
        try:
            return set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return set()

    def _async_kw(params: set[str]) -> str | None:
        # Prefer DeepEP's canonical ``async_finish`` (paired with ``allocate_on_comm_stream=True`` and
        # ``previous_event`` in both ElasticBuffer and legacy Buffer), falling back to ``async_with_compute_stream``.
        if "async_finish" in params:
            return "async_finish"
        if "async_with_compute_stream" in params:
            return "async_with_compute_stream"
        return None

    dp = _params("dispatch")
    cp = _params("combine")
    lp = _params("get_dispatch_layout")
    return _BufferAsyncSpec(
        dispatch_async_kw=_async_kw(dp),
        combine_async_kw=_async_kw(cp),
        dispatch_has_prev="previous_event" in dp,
        combine_has_prev="previous_event" in cp,
        dispatch_has_alloc_comm="allocate_on_comm_stream" in dp,
        combine_has_alloc_comm="allocate_on_comm_stream" in cp,
        layout_async_kw=_async_kw(lp),
        layout_has_prev="previous_event" in lp,
        layout_has_alloc_comm="allocate_on_comm_stream" in lp,
        has_capture=callable(getattr(buf_cls, "capture", None)),
    )


def _wait_deepep_event(event: Any) -> None:
    """Enqueue a non-blocking GPU-side wait on ``current_stream`` for a DeepEP ``EventOverlap``."""
    if event is None:
        return
    wait_fn = getattr(event, "current_stream_wait", None)
    if wait_fn is None:
        return
    if getattr(event, "event", True) is not None:
        wait_fn()


def _record_on_current_stream(*tensors: Any) -> None:
    """Record ``current_stream`` ownership on CUDA tensors allocated on DeepEP's ``comm_stream`` so PyTorch's
    caching allocator cannot recycle them before downstream compute kernels finish reading them."""
    stream = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream(t.device)
            t.record_stream(stream)


def _is_elastic_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and hasattr(backend, "_arena")
        and hasattr(backend, "_resolved_num_sms")
        and hasattr(backend, "_pad")
        and hasattr(backend, "_slice")
    )


def _is_legacy_backend(backend: Any) -> bool:
    return (
        backend is not None
        and getattr(backend, "buffer", None) is not None
        and not hasattr(backend, "_resolved_num_sms")
        and callable(getattr(backend.buffer, "get_dispatch_layout", None))
    )


def _deepep_num_qps() -> int:
    try:
        from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_QPS  # noqa: PLC0415

        return int(DEEPEP_NUM_QPS)
    except Exception:
        return 0


def _deepep_topk_idx_dtype(topk_idx: torch.Tensor) -> torch.dtype:
    try:
        from halo.distributed.expert_parallel.deepep.backends import deep_ep  # noqa: PLC0415

        return deep_ep().topk_idx_t
    except Exception:
        return topk_idx.dtype


def _deepep_dispatch_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, tuple[int, ...] | None, Any, tuple[Any, ...]]:
    """Launch DeepEP dispatch asynchronously when supported; returns
    ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, event, keepalive)``."""
    if dispatcher._noop:
        return x, topk_idx, topk_weights, None, None, None, ()

    x_c = x.contiguous()
    idx_c = topk_idx.contiguous().to(_deepep_topk_idx_dtype(topk_idx))
    w_c = topk_weights.to(dtype=torch.float32).contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_experts": backend._d.num_experts,
                "num_max_tokens_per_rank": backend._arena.capacity,
                "num_sms": backend._resolved_num_sms,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            recv_x, recv_idx, recv_w, handle, event = buf.dispatch(padded_x, **kw)
            recv_counts = tuple(handle.num_recv_tokens_per_expert_list)
            return backend._slice(recv_x), recv_idx, recv_w, handle, recv_counts, event, (x_c, padded_x, idx_c, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            l_kw: dict[str, Any] = {}
            if spec.can_async_layout and spec.layout_async_kw is not None:
                l_kw["previous_event"] = buf.capture()
                l_kw[spec.layout_async_kw] = True
                if spec.layout_has_alloc_comm:
                    l_kw["allocate_on_comm_stream"] = True
            n_per_rank, n_per_rdma, n_per_expert, is_in_rank, layout_evt = buf.get_dispatch_layout(
                idx_c, backend._d.num_experts, **l_kw
            )
            d_kw: dict[str, Any] = {
                "topk_idx": idx_c,
                "topk_weights": w_c,
                "num_tokens_per_rank": n_per_rank,
                "num_tokens_per_rdma_rank": n_per_rdma,
                "is_token_in_rank": is_in_rank,
                "num_tokens_per_expert": n_per_expert,
                "previous_event": layout_evt if layout_evt is not None else buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                d_kw["allocate_on_comm_stream"] = True
            recv_x, recv_idx, recv_w, recv_counts, handle, event = buf.dispatch(x_c, **d_kw)
            return recv_x, recv_idx, recv_w, handle, tuple(recv_counts), event, (x_c, idx_c, w_c)

    recv_x, recv_idx, recv_w, handle, recv_counts = backend.dispatch_forward(x_c, idx_c, w_c)
    return recv_x, recv_idx, recv_w, handle, recv_counts, None, ()


def _deepep_combine_async(
    dispatcher: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    """Launch DeepEP combine asynchronously when supported; returns ``(combined_x, event, keepalive)``."""
    if dispatcher._noop:
        return x, None, ()

    x_c = x.contiguous()
    w_c = topk_weights.to(dtype=torch.float32).contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_x = backend._pad(x_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": w_c,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(padded_x, **kw)
            return backend._slice(combined_x), event, (x_c, padded_x, w_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": w_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            combined_x, _, event = buf.combine(x_c, **kw)
            return combined_x, event, (x_c, w_c)

    combined_x = backend.combine_forward(x_c, w_c, handle)
    return combined_x, None, ()


def _deepep_combine_bwd_async(
    dispatcher: Any,
    grad_combined_x: torch.Tensor,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, Any, tuple[Any, ...]]:
    """Launch DeepEP combine-backward (dispatch reusing ``handle``) asynchronously when supported."""
    if dispatcher._noop:
        return grad_combined_x, None, ()

    g_c = grad_combined_x.contiguous()
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "num_sms": backend._resolved_num_sms,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, event = buf.dispatch(padded_g, **kw)
            return backend._slice(grad_x), event, (g_c, padded_g)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_dispatch and spec.dispatch_async_kw is not None:
            kw = {
                "handle": handle,
                "previous_event": buf.capture(),
                spec.dispatch_async_kw: True,
            }
            if spec.dispatch_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, _, _, _, _, event = buf.dispatch(g_c, **kw)
            return grad_x, event, (g_c,)

    grad_x = backend.combine_backward(g_c, handle)
    return grad_x, None, ()


def _deepep_dispatch_bwd_async(
    dispatcher: Any,
    grad_recv_x: torch.Tensor,
    grad_recv_topk_weights: torch.Tensor | None,
    handle: Any,
    *,
    allow_async: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, Any, tuple[Any, ...]]:
    """Launch DeepEP dispatch-backward (combine reusing ``handle``) asynchronously so deferred ``fc2_dW + fc1_dW``
    can co-schedule on the remaining 110 SMs."""
    if dispatcher._noop:
        return grad_recv_x, grad_recv_topk_weights, None, ()

    g_c = grad_recv_x.contiguous()
    gw_c = grad_recv_topk_weights.to(dtype=torch.float32).contiguous() if grad_recv_topk_weights is not None else None
    backend = dispatcher.backend

    if allow_async and _is_elastic_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            padded_g = backend._pad(g_c)
            kw: dict[str, Any] = {
                "handle": handle,
                "topk_weights": gw_c,
                "num_qps": _deepep_num_qps(),
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(padded_g, **kw)
            return backend._slice(grad_x), grad_w, event, (g_c, padded_g, gw_c)

    if allow_async and _is_legacy_backend(backend):
        buf = backend.buffer
        spec = _inspect_buffer_async_spec(type(buf))
        if spec.can_async_combine and spec.combine_async_kw is not None:
            kw = {
                "handle": handle,
                "topk_weights": gw_c,
                "previous_event": buf.capture(),
                spec.combine_async_kw: True,
            }
            if spec.combine_has_alloc_comm:
                kw["allocate_on_comm_stream"] = True
            grad_x, grad_w, event = buf.combine(g_c, **kw)
            return grad_x, grad_w, event, (g_c, gw_c)

    grad_x, grad_w = backend.dispatch_backward(g_c, gw_c, handle)
    return grad_x, grad_w, None, ()


# ---------------------------------------------------------------------------
# Unified SonicMoE + Async DeepEP Autograd Function
# ---------------------------------------------------------------------------


def _materialize_grad_out(grad_out: torch.Tensor) -> torch.Tensor:
    """Materialize zero-stride broadcast grads (which grouped GEMMs reject) and ensure unit trailing stride."""
    if any(s == 0 for s in grad_out.stride()):
        if grad_out.numel() == 0:
            return torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
        return grad_out.contiguous()
    if grad_out.stride(-1) != 1:
        return grad_out.contiguous()
    return grad_out


class _Gemma4SonicMoEFunction(torch.autograd.Function):
    """Single-node autograd function for Gemma 4 ``dispatch -> sort -> fc1 -> GeGLU -> fc2 -> weighted_unpermute
    -> combine`` using the exact SonicMoE adjoint backward and Zero-Chunk Deferred-dW DeepEP overlap."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        dispatcher: Any,
        num_local_experts: int,
        pre_dispatch: tuple[Any, ...] | None,
        allow_async: bool,
        perf_ctx: Callable[[str], contextlib.AbstractContextManager] | None,
    ) -> torch.Tensor:
        perf = perf_ctx if perf_ctx is not None else contextlib.nullcontext
        compute_dtype = x.dtype
        orig_weights_dtype = top_k_weights.dtype

        if pre_dispatch is not None:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, dispatch_evt, keepalive = pre_dispatch
            _wait_deepep_event(dispatch_evt)
            if dispatch_evt is not None:
                _record_on_current_stream(recv_x, recv_topk_idx, recv_topk_weights)
            del keepalive
        elif dispatcher is not None and not dispatcher._noop:
            with perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, dispatch_evt, keepalive = (
                    _deepep_dispatch_async(dispatcher, x, top_k_index, top_k_weights, allow_async=False)
                )
                _wait_deepep_event(dispatch_evt)
                if dispatch_evt is not None:
                    _record_on_current_stream(recv_x, recv_topk_idx, recv_topk_weights)
                del keepalive
        else:
            recv_x = x
            recv_topk_idx = top_k_index
            recv_topk_weights = (
                top_k_weights.to(torch.float32) if top_k_weights.dtype != torch.float64 else top_k_weights
            )
            handle = None
            recv_counts = None

        if recv_x.dtype != compute_dtype:
            recv_x = recv_x.to(compute_dtype)

        caps = _get_quack_caps(recv_x.device, compute_dtype)
        w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
        w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)

        with perf("ep.expert_compute"):
            n_recv = recv_x.shape[0]
            if n_recv == 0:
                n_sorted = 0
                sorted_token_idx = torch.empty((0,), device=recv_x.device, dtype=torch.long)
                sorted_weights = torch.empty((0,), device=recv_x.device, dtype=recv_topk_weights.dtype)
                sorted_expert_ids = torch.empty((0,), device=recv_x.device, dtype=recv_topk_idx.dtype)
                offs = torch.zeros((num_local_experts,), device=recv_x.device, dtype=torch.int32)
                inv_map = torch.empty((0, recv_topk_idx.shape[1]), device=recv_x.device, dtype=torch.long)
                gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                expert_out = torch.empty((0, recv_x.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                cu_seqlens = None
                lpt_perm = None
                tok_i32 = None
            else:
                sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = _sort_routing(
                    recv_topk_idx, recv_topk_weights, num_local_experts, recv_counts
                )
                n_sorted = sorted_token_idx.shape[0]
                if n_sorted == 0:
                    gate_up = torch.empty((0, w1_c.shape[-1]), device=recv_x.device, dtype=compute_dtype)
                    expert_out = torch.zeros_like(recv_x)
                    cu_seqlens = None
                    lpt_perm = None
                    tok_i32 = None
                else:
                    use_quack = caps.gemm_fn is not None
                    cu_seqlens = _as_i32(F.pad(_as_i32(offs), (1, 0))) if use_quack else None
                    lpt_perm = (
                        _build_lpt_permute(cu_seqlens)
                        if (use_quack and caps.supports_batch_permute and cu_seqlens is not None)
                        else None
                    )
                    need_tok_i32 = use_quack and (caps.varlen_m_gather_a_ok or caps.varlen_k_gather_a_ok)
                    tok_i32 = _as_i32(sorted_token_idx) if need_tok_i32 else None
                    gate_up = _varlen_m_gemm(
                        recv_x,
                        w1_c,
                        offs,
                        cu_seqlens,
                        lpt_perm,
                        caps,
                        sorted_token_idx=sorted_token_idx,
                        sorted_token_idx_i32=tok_i32,
                    )
                    gated = _geglu_tanh_fwd(gate_up)
                    down_out = _varlen_m_gemm(gated, w2_c, offs, cu_seqlens, lpt_perm, caps)
                    del gated
                    expert_out = _sonic_gather_reduce(down_out, inv_map, sorted_weights)
                    del down_out

        if dispatcher is not None and not dispatcher._noop:
            with perf("ep.combine"):
                combined_x, combine_evt, keepalive = _deepep_combine_async(
                    dispatcher, expert_out, recv_topk_weights, handle, allow_async=allow_async
                )
                _wait_deepep_event(combine_evt)
                if combine_evt is not None:
                    _record_on_current_stream(combined_x)
                del keepalive
                if combined_x.dtype != compute_dtype:
                    combined_x = combined_x.to(compute_dtype)
        else:
            combined_x = expert_out

        # Save ONLY recv_x and gate_up (plus lightweight routing metadata) — drops sorted_tokens, gated, down_out!
        ctx.save_for_backward(
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.num_local_experts = num_local_experts
        ctx.recv_counts = recv_counts
        ctx.allow_async = allow_async
        ctx.compute_dtype = compute_dtype
        ctx.orig_weights_dtype = orig_weights_dtype
        ctx.n_sorted = n_sorted
        return combined_x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            recv_x,
            gate_up,
            w1,
            w2,
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            recv_topk_idx,
            cu_seqlens,
            lpt_perm,
            tok_i32,
        ) = ctx.saved_tensors
        dispatcher = ctx.dispatcher
        handle = ctx.handle
        has_ep = dispatcher is not None and not dispatcher._noop
        allow_async = ctx.allow_async and has_ep
        compute_dtype = ctx.compute_dtype
        needs_x = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[2]
        needs_w1 = ctx.needs_input_grad[3]
        needs_w2 = ctx.needs_input_grad[4]

        # 1. Combine backward (DeepEP dispatch reusing handle): launched FIRST to overlap with dense MLP backward
        #    on the caller's side stream.
        if has_ep:
            d_o, combine_bwd_evt, cb_keepalive = _deepep_combine_bwd_async(
                dispatcher, grad_out, handle, allow_async=allow_async
            )
            _wait_deepep_event(combine_bwd_evt)
            if combine_bwd_evt is not None:
                _record_on_current_stream(d_o)
            del cb_keepalive
        else:
            d_o = grad_out

        d_o = _materialize_grad_out(d_o if d_o.dtype == compute_dtype else d_o.to(compute_dtype))

        if ctx.n_sorted == 0:
            dx_recv = torch.zeros_like(recv_x) if (needs_x or has_ep) else None
            dw_recv = (
                torch.zeros(
                    recv_topk_idx.shape,
                    device=recv_x.device,
                    dtype=torch.float32 if compute_dtype != torch.float64 else torch.float64,
                )
                if needs_w
                else None
            )
            d_w1 = torch.zeros_like(w1) if needs_w1 else None
            d_w2 = torch.zeros_like(w2) if needs_w2 else None
            if has_ep:
                grad_x, grad_w, db_evt, db_keepalive = _deepep_dispatch_bwd_async(
                    dispatcher, dx_recv, dw_recv, handle, allow_async=False
                )
                _wait_deepep_event(db_evt)
                del db_keepalive
            else:
                grad_x, grad_w = dx_recv, dw_recv
            if grad_x is not None and grad_x.dtype != compute_dtype:
                grad_x = grad_x.to(compute_dtype)
            if grad_w is not None and grad_w.dtype != ctx.orig_weights_dtype:
                grad_w = grad_w.to(ctx.orig_weights_dtype)
            return (
                grad_x if needs_x else None,
                None,
                grad_w if needs_w else None,
                d_w1,
                d_w2,
                None,
                None,
                None,
                None,
                None,
            )

        caps = _get_quack_caps(recv_x.device, compute_dtype)
        w1_c = w1 if w1.dtype == compute_dtype else w1.to(compute_dtype)
        w2_c = w2 if w2.dtype == compute_dtype else w2.to(compute_dtype)
        may_have_empty = (0 in ctx.recv_counts) if ctx.recv_counts is not None else True

        # 2. Unscaled fc2_dX: dA_tilde = dO[tok] @ W2^T ([N_sorted, M]).
        da_tilde = _varlen_m_gemm(
            d_o,
            w2_c.transpose(1, 2),
            offs,
            cu_seqlens,
            lpt_perm,
            caps,
            sorted_token_idx=sorted_token_idx,
            sorted_token_idx_i32=tok_i32,
        )

        # 3. Fused SonicMoE adjoint activation backward: (dH, ds, A_prime) in one pass without dY.
        dh, ds, a_prime = _geglu_tanh_bwd_ds_aprime(
            gate_up,
            da_tilde,
            sorted_weights,
            compute_ds=needs_w,
            compute_aprime=needs_w2,
        )
        del da_tilde

        # 4. fc1_dX + atomic-free gather_reduce -> dx_recv, and ds scatter -> dw_recv.
        if needs_x or has_ep:
            if needs_x:
                dx_sorted = _varlen_m_gemm(dh, w1_c.transpose(1, 2), offs, cu_seqlens, lpt_perm, caps)
                dx_recv = _sonic_gather_reduce(dx_sorted, inv_map)
                del dx_sorted
            else:
                dx_recv = torch.zeros_like(recv_x)
        else:
            dx_recv = None

        if needs_w and ds is not None:
            dw_recv = _scatter_weights_bwd(ds, recv_topk_idx, inv_map, sorted_expert_ids, ctx.num_local_experts)
        else:
            dw_recv = None

        # 5. ZERO-CHUNK DEFERRED-dW OVERLAP:
        #    Launch 22-SM dispatch_backward (DeepEP combine) ASYNC FIRST, then immediately execute
        #    110-SM fc2_dW + fc1_dW on the compute stream concurrently, then synchronize dispatch_bwd_evt
        #    before exiting backward (so no DeepEP collective can ever overlap FSDP2/EP grad-sync).
        db_evt = None
        db_keepalive: tuple[Any, ...] = ()
        if has_ep:
            grad_x, grad_w, db_evt, db_keepalive = _deepep_dispatch_bwd_async(
                dispatcher, dx_recv, dw_recv, handle, allow_async=allow_async
            )
        else:
            grad_x, grad_w = dx_recv, dw_recv

        d_w2 = None
        if needs_w2 and a_prime is not None:
            d_w2 = _varlen_k_dw2(
                a_prime,
                d_o,
                offs,
                cu_seqlens,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                sorted_token_idx_i32=tok_i32,
                may_have_empty=may_have_empty,
            )
            del a_prime
            if d_w2.dtype != w2.dtype:
                d_w2 = d_w2.to(w2.dtype)
        del d_o

        d_w1 = None
        if needs_w1:
            d_w1 = _varlen_k_dw1(
                recv_x,
                dh,
                offs,
                cu_seqlens,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                sorted_token_idx_i32=tok_i32,
                may_have_empty=may_have_empty,
            )
            if d_w1.dtype != w1.dtype:
                d_w1 = d_w1.to(w1.dtype)
        del dh

        # Wait for async dispatch_backward BEFORE returning so grad_x/grad_w are ready and buffers stay alive.
        _wait_deepep_event(db_evt)
        if db_evt is not None:
            _record_on_current_stream(grad_x, grad_w)
        del db_keepalive, dx_recv, dw_recv

        if grad_x is not None and grad_x.dtype != compute_dtype:
            grad_x = grad_x.to(compute_dtype)
        if grad_w is not None and grad_w.dtype != ctx.orig_weights_dtype:
            grad_w = grad_w.to(ctx.orig_weights_dtype)
        return (
            grad_x if needs_x else None,
            None,
            grad_w if needs_w else None,
            d_w1,
            d_w2,
            None,
            None,
            None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Public entry points & rank-local warmup (always before first DeepEP dispatch)
# ---------------------------------------------------------------------------


def warm_gemma4_sonic_moe_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
) -> None:
    """Compile SonicMoE Triton kernels, route-sort kernels, and probe QuACK on ``device`` BEFORE any EP dispatch."""
    if not sonic_moe_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype, hidden_size, intermediate_size, num_local_experts, top_k)
    if key in _warmed_sonic_keys:
        return
    _warmed_sonic_keys.add(key)

    # Probe QuACK capabilities before entering any DeepEP barrier so every rank compiles identically up front.
    _get_quack_caps(device, dtype)

    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        if _halo_warm_route_sort is not None:
            _halo_warm_route_sort(top_k, num_local_experts, device)
        w1 = torch.zeros(
            (num_local_experts, hidden_size, 2 * intermediate_size), device=device, dtype=dtype, requires_grad=True
        )
        w2 = torch.zeros(
            (num_local_experts, intermediate_size, hidden_size), device=device, dtype=dtype, requires_grad=True
        )
        # Warm both small (<= GROUPED_MM_SMALL_TILE_DIM) and large (> GROUPED_MM_SMALL_TILE_DIM) rows-per-expert
        # regimes so neither F.grouped_mm nor QuACK compiles or lazy-loads inside a DeepEP dispatch..combine span.
        n_tok_small = max(_WARMUP_TOKENS, _cdiv(num_local_experts, max(1, top_k)))
        n_tok_large = _cdiv(num_local_experts * (GROUPED_MM_SMALL_TILE_DIM + 1), max(1, top_k))
        for n_tok in dict.fromkeys((n_tok_small, n_tok_large)):
            x = torch.zeros((n_tok, hidden_size), device=device, dtype=dtype, requires_grad=True)
            topk_idx = (
                torch.arange(n_tok, device=device, dtype=torch.long).unsqueeze(1)
                + torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0)
            ) % num_local_experts
            topk_w = torch.full((n_tok, top_k), 1.0 / top_k, device=device, dtype=torch.float32, requires_grad=True)
            out = _Gemma4SonicMoEFunction.apply(
                x, topk_idx, topk_w, w1, w2, None, num_local_experts, None, False, None
            )
            torch.autograd.grad(out.sum(), (x, topk_w, w1, w2))


def gemma4_sonic_moe_local(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    num_local_experts: int | None = None,
) -> torch.Tensor:
    """Run local (EP=1) SonicMoE exact-adjoint forward+backward directly on ``[T, H]`` tokens."""
    e_local = gate_up_proj.shape[0] if num_local_experts is None else num_local_experts
    return _Gemma4SonicMoEFunction.apply(
        hidden_states,
        top_k_index.long(),
        top_k_weights,
        gate_up_proj,
        down_proj,
        None,
        e_local,
        None,
        False,
        None,
    )


@torch.compiler.disable
def gemma4_sonic_ep_moe_forward(
    experts: Any,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    overlap_mlp_fn: Callable[[], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute ``EPGemma4MoELayer`` through SonicMoE exact-adjoint + async DeepEP overlap while preserving every
    ``EPMoELayerBase`` invariant (rank-local warmup, load accounting, rank-uniform grad leaf, buffer sizing, perf
    spans).

    When ``overlap_mlp_fn`` is provided (CUDA EP, non-deterministic), launches 22-SM DeepEP ``dispatch`` FIRST and
    invokes ``overlap_mlp_fn()`` SECOND on the caller's side stream so Hopper's single HW FIFO co-schedules both.
    Returns ``(moe_out_flat, mlp_out_or_none)``.
    """
    top_k_idx_long = top_k_index.long()
    top_k_w_f32 = top_k_weights.float()
    dispatcher = experts.dispatcher
    num_local_experts = experts.experts_per_rank
    perf = getattr(experts, "_perf", torch.profiler.record_function)

    # 1. Rank-local warmup BEFORE dispatch (never compile inside the dispatch..combine span).
    if hidden_states.is_cuda:
        warm_gemma4_sonic_moe_kernels(
            hidden_states.device,
            hidden_states.dtype,
            hidden_size=hidden_states.shape[-1],
            intermediate_size=experts.down_proj.shape[1],
            num_local_experts=num_local_experts,
            top_k=top_k_idx_long.shape[1],
        )

    # 2. Preserve load-balancing accounting and rank-uniform autograd connectivity.
    if hasattr(experts, "_record_expert_load"):
        experts._record_expert_load(top_k_idx_long)
    if hasattr(experts, "_rank_uniform_dispatch_input"):
        hidden_states = experts._rank_uniform_dispatch_input(hidden_states, top_k_w_f32)

    # Disable async overlap when determinism or an EPSpanTimer (--comm_profile) is active.
    is_default_perf = perf is torch.profiler.record_function
    allow_async = (
        hidden_states.is_cuda
        and not dispatcher._noop
        and not torch.are_deterministic_algorithms_enabled()
        and is_default_perf
    )

    if not dispatcher._noop:
        dispatcher._ensure_buffer(hidden_states.shape[0], top_k_idx_long.shape[1])

    # 3. Launch 22-SM DeepEP dispatch FIRST (async), then launch 110-SM dense MLP SECOND with full normal autograd!
    pre_dispatch = None
    mlp_out = None
    if overlap_mlp_fn is not None:
        if not dispatcher._noop:
            with perf("ep.dispatch"), torch.no_grad():
                pre_dispatch = _deepep_dispatch_async(
                    dispatcher, hidden_states, top_k_idx_long, top_k_w_f32, allow_async=allow_async
                )
        mlp_out = overlap_mlp_fn()

    moe_out = _Gemma4SonicMoEFunction.apply(
        hidden_states,
        top_k_idx_long,
        top_k_w_f32,
        experts.gate_up_proj,
        experts.down_proj,
        dispatcher,
        num_local_experts,
        pre_dispatch,
        allow_async,
        perf,
    )
    return moe_out, mlp_out


__all__ = [
    "SONIC_MOE_DTYPES",
    "gemma4_sonic_ep_moe_forward",
    "gemma4_sonic_moe_local",
    "is_gelu_tanh_activation",
    "sonic_moe_enabled",
    "sonic_quack_enabled",
    "warm_gemma4_sonic_moe_kernels",
]
