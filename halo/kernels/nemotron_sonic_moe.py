"""Hopper SM90 QuACK persistent grouped GEMM engine and exact-adjoint SonicMoE for gateless ``ReLU^2`` MoE experts.

Eliminates materializing ``sorted_tokens``, ``relu2_out``, ``expert_out``, and ``grad_expert`` across forward and
backward via the exact algebraic adjoint identity

    ds_i = <dO[tok(i)], relu(u_i)^2 @ W_2> == <dO[tok(i)] @ W_2^T, relu(u_i)^2>,

accelerates Hopper SM90 grouped GEMMs via ``quack.gemm_interface.gemm(..., tuned=False)`` (using strict ``int32``
``cu_seqlens_m`` / ``cu_seqlens_k`` / ``A_idx`` and on-device LPT ``batch_idx_permute`` with zero host syncs), and
falls back transparently to ``F.grouped_mm`` / eager PyTorch on non-SM90 hardware, unaligned shapes, or unverified ABIs.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fused_relu2 import fused_relu2_fwd
from halo.runtime.ranks import is_global_main_process

try:
    import triton
    import triton.language as tl

    from halo.kernels.moe_permute import gather_reduce_rows as _gather_reduce_rows
    from halo.kernels.moe_route_sort import sort_routing_by_expert as _sort_routing_by_expert
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _gather_reduce_rows = None
    _sort_routing_by_expert = None


def _cpu_gather_reduce_rows(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def _cpu_sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, top_k = experts.shape
    device = experts.device
    flat_e = experts.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_tok = torch.arange(n_rows, device=device, dtype=torch.long).repeat_interleave(top_k)
    valid = (flat_e >= 0) & (flat_e < num_local_experts)
    ve, vw, vtok = flat_e[valid], flat_w[valid], flat_tok[valid]
    order = torch.argsort(ve, stable=True)
    sorted_e = ve[order]
    sorted_w = vw[order]
    sorted_tok = vtok[order]
    n_valid = sorted_e.shape[0]
    offs = torch.bincount(sorted_e, minlength=num_local_experts).cumsum(0, dtype=torch.int32)
    inv_map = torch.full((n_rows, top_k), n_valid, dtype=torch.long, device=device)
    if n_valid > 0:
        tok_order = torch.argsort(sorted_tok, stable=True)
        rp = sorted_tok[tok_order]
        tok_counts = torch.bincount(rp, minlength=n_rows)
        starts = tok_counts.cumsum(0) - tok_counts
        slot = torch.arange(n_valid, device=device, dtype=torch.long) - starts[rp]
        inv_map[rp, slot] = tok_order
    return sorted_tok, sorted_w, sorted_e, offs, inv_map


def _dispatch_gather_reduce_rows(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if _gather_reduce_rows is not None:
        return _gather_reduce_rows(src, inv_map, weight)
    return _cpu_gather_reduce_rows(src, inv_map, weight)


def _dispatch_sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _sort_routing_by_expert is not None:
        return _sort_routing_by_expert(experts, weights, num_local_experts, counts)
    return _cpu_sort_routing_by_expert(experts, weights, num_local_experts, counts)


logger = logging.getLogger(__name__)

SONIC_MOE_DTYPES = (torch.bfloat16, torch.float16)
# 16-byte TMA alignment for 2-byte bf16/fp16 operands; narrow LoRA adapters (e.g. rank 32 < 128) stay on CUTLASS's
# small-tile F.grouped_mm path rather than Hopper's 128-wide persistent WGMMA tiles.
QUACK_ALIGN_ELEMENTS = 8
QUACK_MIN_GEMM_DIM = 128
_SONIC_RELU2_BLOCK_M = 512
_SONIC_RELU2_NUM_WARPS = 4
_QUACK_PROBE_ATOL_BF16 = 5e-2
_QUACK_PROBE_ATOL_FP16 = 2e-3


def nemotron_sonic_moe_enabled() -> bool:
    return os.environ.get("HALO_NEMOTRON_SONIC_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


def quack_grouped_mm_enabled() -> bool:
    return os.environ.get("HALO_NEMOTRON_QUACK_MOE", "1").strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class QuackCaps:
    """Verified per-(device, dtype) QuACK SM90 grouped-GEMM capabilities."""

    gemm_fn: Callable[..., Any] | None = None
    pass_tuned_false: bool = False
    varlen_m_ok: bool = False
    varlen_m_gather_a_ok: bool = False
    varlen_k_gather_a_ok: bool = False
    varlen_k_dw2_view_ok: bool = False
    varlen_k_dw2_tbuf_ok: bool = False
    varlen_k_plain_ok: bool = False
    supports_batch_permute_m: bool = False
    supports_batch_permute_k: bool = False
    zeros_empty_varlen_k: bool = False
    zeros_empty_varlen_k_plain: bool = False


_DISABLED_QUACK_CAPS = QuackCaps()
_quack_caps_cache: dict[tuple[int, torch.dtype], QuackCaps] = {}
_quack_gemm_loader: Callable[[], Callable[..., Any] | None] | None = None


def _default_load_quack_gemm() -> Callable[..., Any] | None:
    try:
        from quack.gemm_interface import gemm as quack_gemm  # noqa: PLC0415 - optional SM90 dep

        return quack_gemm
    except Exception:
        return None


def reset_quack_caps_cache() -> None:
    """Clear cached QuACK probe outcomes (intended for tests)."""
    _quack_caps_cache.clear()


def _grouped_mm_varlen_m_eager(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    total_m = mat_a.shape[0]
    out_n = mat_b.shape[-1]
    if total_m == 0:
        return mat_a.new_empty((0, out_n))
    out = mat_a.new_empty((total_m, out_n))
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(mat_a[start:end], mat_b[e], out=out[start:end])
        start = end
    return out


def _grouped_mm_varlen_k_eager(mat_a_t: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    num_groups = offs.shape[0]
    m_out = mat_a_t.shape[0]
    n_out = mat_b.shape[1]
    out = torch.zeros((num_groups, m_out, n_out), device=mat_a_t.device, dtype=mat_a_t.dtype)
    if mat_b.shape[0] == 0:
        return out
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(mat_a_t[:, start:end], mat_b[start:end, :], out=out[e])
        start = end
    return out


def _call_quack_varlen_m(
    gemm_fn: Callable[..., Any],
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
    pass_tuned_false: bool,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else a.shape[0]
    out = torch.empty((total_m, b.shape[-1]), device=a.device, dtype=a.dtype)
    kw: dict[str, Any] = {"out": out, "cu_seqlens_m": cu_seqlens_m}
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = batch_idx_permute
    if pass_tuned_false:
        kw["tuned"] = False
    gemm_fn(a, b, **kw)
    return out


def _call_quack_varlen_k(
    gemm_fn: Callable[..., Any],
    a_m_major: torch.Tensor,
    b_kn: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    batch_idx_permute: torch.Tensor | None,
    pass_tuned_false: bool,
) -> None:
    kw: dict[str, Any] = {"out": out, "cu_seqlens_k": cu_seqlens_k}
    if a_idx is not None:
        kw["A_idx"] = a_idx
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = batch_idx_permute
    if pass_tuned_false:
        kw["tuned"] = False
    gemm_fn(a_m_major, b_kn, **kw)


def probe_quack_gemm(
    gemm_fn: Callable[..., Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> QuackCaps:
    """Two-call distinct-buffer + empty-expert + wire-stride capability probe for ``quack.gemm_interface.gemm``.

    Runs strictly under ``inference_mode(False) + no_grad() + autocast(enabled=False)`` using a local RNG generator so
    calling from inside ``no_grad`` or ``torch.utils.checkpoint`` neither fails silently nor mutates global RNG state.
    Every metadata tensor is explicitly constructed as ``torch.int32`` (never ``int32.cumsum(0)``, which promotes to
    ``int64`` in PyTorch).
    """
    try:
        params = set(inspect.signature(gemm_fn).parameters)
    except (TypeError, ValueError):
        return _DISABLED_QUACK_CAPS
    if "cu_seqlens_m" not in params or "cu_seqlens_k" not in params or "out" not in params:
        return _DISABLED_QUACK_CAPS
    has_a_idx = "A_idx" in params
    has_bperm = "batch_idx_permute" in params
    pass_tuned_false = "tuned" in params
    atol = _QUACK_PROBE_ATOL_BF16 if dtype == torch.bfloat16 else _QUACK_PROBE_ATOL_FP16

    with torch.inference_mode(False), torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        # Two empty experts (0 and 2), skewed non-empty experts (16 and 32), >= 128 dims, and wire-padded outer stride.
        num_experts = 4
        n_tokens = 24
        k_dim = QUACK_MIN_GEMM_DIM
        wire_k = k_dim + 16
        n_dim = QUACK_MIN_GEMM_DIM
        total_m = 48
        offs = torch.tensor([0, 16, 16, 48], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 0, 16, 16, 48], device=device, dtype=torch.int32)
        lpt = torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32)
        tok_idx = ((torch.arange(total_m, device=device, dtype=torch.int32) * 7) % n_tokens).to(torch.int32)
        tok_idx_long = tok_idx.long()

        gen = torch.Generator(device=device)
        gen.manual_seed(17)

        # Two distinct buffer sets of identical shape so call 1 catches stale TMA descriptor / pointer reuse.
        a_seq = [torch.randn((total_m, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]
        a_tok = [
            (torch.randn((n_tokens, wire_k), device=device, dtype=dtype, generator=gen) * 0.1)[:, :k_dim]
            for _ in range(2)
        ]
        b_std = [
            torch.randn((num_experts, k_dim, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
        ]
        b_t_base = [
            torch.randn((num_experts, n_dim, k_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)
        ]
        b_k = [torch.randn((total_m, n_dim), device=device, dtype=dtype, generator=gen) * 0.1 for _ in range(2)]

        def _pair_check(
            call_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]], *, check_empty: bool = False
        ) -> bool:
            try:
                for call_id in (0, 1):
                    got, ref = call_fn(call_id)
                    if not torch.isfinite(got).all():
                        return False
                    if (got.float() - ref.float()).abs().max().item() > atol:
                        return False
                    if check_empty and (
                        torch.count_nonzero(got[0]).item() != 0 or torch.count_nonzero(got[2]).item() != 0
                    ):
                        return False
                return True
            except Exception:
                return False

        # 1. Plain varlen_m (contiguous B and transposed B), probing batch_idx_permute first.
        supports_bperm_m = False
        if has_bperm:
            supports_bperm_m = _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_seq[i],
                        b_std[i],
                        cu,
                        a_idx=None,
                        batch_idx_permute=lpt,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
                )
            ) and _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_seq[i],
                        b_t_base[i].transpose(1, 2),
                        cu,
                        a_idx=None,
                        batch_idx_permute=lpt,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
                )
            )
        perm_m = lpt if supports_bperm_m else None

        varlen_m_ok = supports_bperm_m or (
            _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_seq[i],
                        b_std[i],
                        cu,
                        a_idx=None,
                        batch_idx_permute=None,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(a_seq[i], b_std[i], offs),
                )
            )
            and _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_seq[i],
                        b_t_base[i].transpose(1, 2),
                        cu,
                        a_idx=None,
                        batch_idx_permute=None,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(a_seq[i], b_t_base[i].transpose(1, 2), offs),
                )
            )
        )

        # 2. varlen_m + A_idx (used for up_proj forward and down_proj dX backward, wire-padded A).
        varlen_m_gather_a_ok = False
        if has_a_idx and varlen_m_ok:
            varlen_m_gather_a_ok = _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_tok[i],
                        b_std[i],
                        cu,
                        a_idx=tok_idx,
                        batch_idx_permute=perm_m,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(a_tok[i].index_select(0, tok_idx_long), b_std[i], offs),
                )
            ) and _pair_check(
                lambda i: (
                    _call_quack_varlen_m(
                        gemm_fn,
                        a_tok[i],
                        b_t_base[i].transpose(1, 2),
                        cu,
                        a_idx=tok_idx,
                        batch_idx_permute=perm_m,
                        pass_tuned_false=pass_tuned_false,
                    ),
                    _grouped_mm_varlen_m_eager(
                        a_tok[i].index_select(0, tok_idx_long), b_t_base[i].transpose(1, 2), offs
                    ),
                )
            )

        # 3. varlen_k + A_idx (used for dW1 and dW2), probing empty-expert zeroing and batch_idx_permute.
        supports_bperm_k = False
        varlen_k_gather_a_ok = False
        zeros_empty_varlen_k = False
        varlen_k_dw2_view_ok = False
        varlen_k_dw2_tbuf_ok = False

        if has_a_idx:

            def _test_vk_gather(
                i: int, *, prefill_zero: bool, perm: torch.Tensor | None
            ) -> tuple[torch.Tensor, torch.Tensor]:
                out = (
                    torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    if prefill_zero
                    else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
                )
                _call_quack_varlen_k(
                    gemm_fn,
                    a_tok[i].T,
                    b_k[i],
                    out,
                    cu,
                    a_idx=tok_idx,
                    batch_idx_permute=perm,
                    pass_tuned_false=pass_tuned_false,
                )
                ref = _grouped_mm_varlen_k_eager(a_tok[i].index_select(0, tok_idx_long).T, b_k[i], offs)
                return out, ref

            if has_bperm and _pair_check(lambda i: _test_vk_gather(i, prefill_zero=False, perm=lpt), check_empty=True):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = True
                supports_bperm_k = True
            elif has_bperm and _pair_check(
                lambda i: _test_vk_gather(i, prefill_zero=True, perm=lpt), check_empty=True
            ):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = False
                supports_bperm_k = True
            elif _pair_check(lambda i: _test_vk_gather(i, prefill_zero=False, perm=None), check_empty=True):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = True
            elif _pair_check(lambda i: _test_vk_gather(i, prefill_zero=True, perm=None), check_empty=True):
                varlen_k_gather_a_ok = True
                zeros_empty_varlen_k = False

            perm_k = lpt if supports_bperm_k else None
            if varlen_k_gather_a_ok:

                def _test_dw2_view(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                    dw2 = torch.zeros((num_experts, n_dim, k_dim), device=device, dtype=dtype)
                    _call_quack_varlen_k(
                        gemm_fn,
                        a_tok[i].T,
                        b_k[i],
                        dw2.transpose(1, 2),
                        cu,
                        a_idx=tok_idx,
                        batch_idx_permute=perm_k,
                        pass_tuned_false=pass_tuned_false,
                    )
                    ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                    return dw2, ref

                varlen_k_dw2_view_ok = _pair_check(_test_dw2_view, check_empty=True)
                if not varlen_k_dw2_view_ok:

                    def _test_dw2_tbuf(i: int) -> tuple[torch.Tensor, torch.Tensor]:
                        dw2_t = torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                        _call_quack_varlen_k(
                            gemm_fn,
                            a_tok[i].T,
                            b_k[i],
                            dw2_t,
                            cu,
                            a_idx=tok_idx,
                            batch_idx_permute=perm_k,
                            pass_tuned_false=pass_tuned_false,
                        )
                        ref = _grouped_mm_varlen_k_eager(b_k[i].T, a_tok[i].index_select(0, tok_idx_long), offs)
                        return dw2_t.transpose(1, 2).contiguous(), ref

                    varlen_k_dw2_tbuf_ok = _pair_check(_test_dw2_tbuf, check_empty=True)

        # 4. Plain varlen_k (used by grouped_mm.py backward dW and fallback when A_idx is absent).
        varlen_k_plain_ok = False
        zeros_empty_varlen_k_plain = False
        perm_k_plain = lpt if supports_bperm_k else None

        def _test_vk_plain(
            i: int, *, prefill_zero: bool, perm: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = (
                torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                if prefill_zero
                else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
            )
            _call_quack_varlen_k(
                gemm_fn,
                a_seq[i].T,
                b_k[i],
                out,
                cu,
                a_idx=None,
                batch_idx_permute=perm,
                pass_tuned_false=pass_tuned_false,
            )
            ref = _grouped_mm_varlen_k_eager(a_seq[i].T, b_k[i], offs)
            return out, ref

        if _pair_check(lambda i: _test_vk_plain(i, prefill_zero=False, perm=perm_k_plain), check_empty=True):
            varlen_k_plain_ok = True
            zeros_empty_varlen_k_plain = True
        elif _pair_check(lambda i: _test_vk_plain(i, prefill_zero=True, perm=perm_k_plain), check_empty=True):
            varlen_k_plain_ok = True
            zeros_empty_varlen_k_plain = False
        elif perm_k_plain is not None:
            if _pair_check(lambda i: _test_vk_plain(i, prefill_zero=False, perm=None), check_empty=True):
                varlen_k_plain_ok = True
                zeros_empty_varlen_k_plain = True
                supports_bperm_k = False
            elif _pair_check(lambda i: _test_vk_plain(i, prefill_zero=True, perm=None), check_empty=True):
                varlen_k_plain_ok = True
                zeros_empty_varlen_k_plain = False
                supports_bperm_k = False

        if not (varlen_m_ok or varlen_k_gather_a_ok or varlen_k_plain_ok):
            return _DISABLED_QUACK_CAPS
        return QuackCaps(
            gemm_fn=gemm_fn,
            pass_tuned_false=pass_tuned_false,
            varlen_m_ok=varlen_m_ok,
            varlen_m_gather_a_ok=varlen_m_gather_a_ok,
            varlen_k_gather_a_ok=varlen_k_gather_a_ok,
            varlen_k_dw2_view_ok=varlen_k_dw2_view_ok,
            varlen_k_dw2_tbuf_ok=varlen_k_dw2_tbuf_ok,
            varlen_k_plain_ok=varlen_k_plain_ok,
            supports_batch_permute_m=supports_bperm_m,
            supports_batch_permute_k=supports_bperm_k,
            zeros_empty_varlen_k=zeros_empty_varlen_k,
            zeros_empty_varlen_k_plain=zeros_empty_varlen_k_plain,
        )


def get_quack_caps(device: torch.device, dtype: torch.dtype) -> QuackCaps:
    """Resolve and cache Hopper SM90 QuACK grouped-GEMM capabilities for ``(device, dtype)``.

    Explicitly gated to SM90 (``major == 9``): earlier architectures lack WGMMA, and SM100+ keeps native CUTLASS
    ``F.grouped_mm`` to avoid Blackwell varlen-K ragged-TMA speculative-read faults.
    """
    if not quack_grouped_mm_enabled() or device.type != "cuda" or dtype not in SONIC_MOE_DTYPES:
        return _DISABLED_QUACK_CAPS
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    cached = _quack_caps_cache.get(key)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major != 9:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        loader = _quack_gemm_loader if _quack_gemm_loader is not None else _default_load_quack_gemm
        gemm_fn = loader()
        if gemm_fn is None:
            _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
            return _DISABLED_QUACK_CAPS
        caps = probe_quack_gemm(gemm_fn, device=torch.device("cuda", dev_idx), dtype=dtype)
    except Exception as exc:
        if is_global_main_process():
            logger.warning(f"QuACK SM90 grouped GEMM probe fell back to grouped_mm ({type(exc).__name__}: {exc})")
        caps = _DISABLED_QUACK_CAPS
    _quack_caps_cache[key] = caps
    if is_global_main_process():
        logger.info(
            "Nemotron QuACK SM90 grouped GEMM (%s): varlen_m=%s gather_m=%s varlen_k=%s gather_k=%s dw2_view=%s lpt_m=%s lpt_k=%s",
            dtype,
            caps.varlen_m_ok,
            caps.varlen_m_gather_a_ok,
            caps.varlen_k_plain_ok,
            caps.varlen_k_gather_a_ok,
            caps.varlen_k_dw2_view_ok,
            caps.supports_batch_permute_m,
            caps.supports_batch_permute_k,
        )
    return caps


def _build_cu_and_lpt(offs_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build ``int32`` ``cu_seqlens`` ``[E + 1]`` and on-device LPT ``batch_idx_permute`` ``[E]`` with zero host syncs
    and zero H2D ``cudaMemcpyAsync`` calls."""
    cu_offs = F.pad(offs_i32, (1, 0))
    if cu_offs.dtype != torch.int32:
        cu_offs = cu_offs.to(torch.int32)
    if offs_i32.shape[0] <= 1:
        return cu_offs, None
    counts = cu_offs[1:] - cu_offs[:-1]
    lpt_perm = torch.argsort(counts, descending=True, stable=True).to(torch.int32)
    return cu_offs, lpt_perm


def _tma_row_aligned(t: torch.Tensor) -> bool:
    return t.ndim == 2 and t.stride(1) == 1 and (t.stride(0) % QUACK_ALIGN_ELEMENTS == 0)


def _tma_b_aligned(b: torch.Tensor) -> bool:
    if b.ndim != 3:
        return False
    s0, s1, s2 = b.stride()
    if s0 % QUACK_ALIGN_ELEMENTS != 0:
        return False
    if s2 == 1 and s1 % QUACK_ALIGN_ELEMENTS == 0:
        return True
    return s1 == 1 and s2 % QUACK_ALIGN_ELEMENTS == 0


def _quack_dims_eligible(dim1: int, dim2: int) -> bool:
    return (
        dim1 >= QUACK_MIN_GEMM_DIM
        and dim2 >= QUACK_MIN_GEMM_DIM
        and dim1 % QUACK_ALIGN_ELEMENTS == 0
        and dim2 % QUACK_ALIGN_ELEMENTS == 0
    )


def quack_try_varlen_m(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    cu_offs: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    caps: QuackCaps | None = None,
) -> torch.Tensor | None:
    """Execute ``A[A_idx] @ B`` (or ``A @ B``) via QuACK SM90 persistent WGMMA when eligible, else return ``None``."""
    if not (mat_a.is_cuda and mat_b.is_cuda and mat_a.dtype == mat_b.dtype and mat_a.dtype in SONIC_MOE_DTYPES):
        return None
    if mat_a.ndim != 2 or mat_b.ndim != 3 or offs_i32.ndim != 1:
        return None
    total_m = a_idx_i32.shape[0] if a_idx_i32 is not None else mat_a.shape[0]
    k_dim = mat_a.shape[1]
    n_dim = mat_b.shape[2]
    if total_m == 0:
        return mat_a.new_empty((0, n_dim))
    if not _quack_dims_eligible(k_dim, n_dim) or not _tma_b_aligned(mat_b):
        return None
    resolved = get_quack_caps(mat_a.device, mat_a.dtype) if caps is None else caps
    if resolved.gemm_fn is None:
        return None
    if a_idx_i32 is not None:
        if not resolved.varlen_m_gather_a_ok:
            return None
    elif not resolved.varlen_m_ok:
        return None
    if cu_offs is None:
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32)
    a_use = mat_a if _tma_row_aligned(mat_a) else mat_a.contiguous()
    perm = lpt_perm if resolved.supports_batch_permute_m else None
    return _call_quack_varlen_m(
        resolved.gemm_fn,
        a_use,
        mat_b,
        cu_offs,
        a_idx=a_idx_i32,
        batch_idx_permute=perm,
        pass_tuned_false=resolved.pass_tuned_false,
    )


def quack_try_varlen_k(
    mat_a_m_major: torch.Tensor,
    mat_b_kn: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    cu_offs: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    transpose_out: bool = False,
    may_have_empty: bool = True,
    caps: QuackCaps | None = None,
) -> torch.Tensor | None:
    """Execute ``A_m_major[:, A_idx] @ B_kn`` (or its transpose) via QuACK SM90 persistent WGMMA when eligible,
    else return ``None``."""
    if not (
        mat_a_m_major.is_cuda
        and mat_b_kn.is_cuda
        and mat_a_m_major.dtype == mat_b_kn.dtype
        and mat_a_m_major.dtype in SONIC_MOE_DTYPES
    ):
        return None
    if mat_a_m_major.ndim != 2 or mat_b_kn.ndim != 2 or offs_i32.ndim != 1:
        return None
    num_experts = offs_i32.shape[0]
    m_dim = mat_a_m_major.shape[0]
    n_dim = mat_b_kn.shape[1]
    out_shape = (num_experts, n_dim, m_dim) if transpose_out else (num_experts, m_dim, n_dim)
    if mat_b_kn.shape[0] == 0:
        return mat_b_kn.new_zeros(out_shape)
    if not _quack_dims_eligible(m_dim, n_dim):
        return None
    resolved = get_quack_caps(mat_b_kn.device, mat_b_kn.dtype) if caps is None else caps
    if resolved.gemm_fn is None:
        return None

    if a_idx_i32 is not None:
        if not resolved.varlen_k_gather_a_ok:
            return None
        if transpose_out and not (resolved.varlen_k_dw2_view_ok or resolved.varlen_k_dw2_tbuf_ok):
            return None
        need_zero = may_have_empty and not resolved.zeros_empty_varlen_k
    else:
        if not resolved.varlen_k_plain_ok or transpose_out:
            return None
        need_zero = may_have_empty and not resolved.zeros_empty_varlen_k_plain

    if cu_offs is None:
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32)
    a_rows = mat_a_m_major.T
    a_use = a_rows.T if _tma_row_aligned(a_rows) else a_rows.contiguous().T
    b_use = mat_b_kn if _tma_row_aligned(mat_b_kn) else mat_b_kn.contiguous()
    perm = lpt_perm if resolved.supports_batch_permute_k else None
    alloc = torch.zeros if need_zero else torch.empty

    if not transpose_out:
        out = alloc((num_experts, m_dim, n_dim), device=b_use.device, dtype=b_use.dtype)
        _call_quack_varlen_k(
            resolved.gemm_fn,
            a_use,
            b_use,
            out,
            cu_offs,
            a_idx=a_idx_i32,
            batch_idx_permute=perm,
            pass_tuned_false=resolved.pass_tuned_false,
        )
        return out

    if resolved.varlen_k_dw2_view_ok:
        out = alloc((num_experts, n_dim, m_dim), device=b_use.device, dtype=b_use.dtype)
        _call_quack_varlen_k(
            resolved.gemm_fn,
            a_use,
            b_use,
            out.transpose(1, 2),
            cu_offs,
            a_idx=a_idx_i32,
            batch_idx_permute=perm,
            pass_tuned_false=resolved.pass_tuned_false,
        )
        return out

    out_t = alloc((num_experts, m_dim, n_dim), device=b_use.device, dtype=b_use.dtype)
    _call_quack_varlen_k(
        resolved.gemm_fn,
        a_use,
        b_use,
        out_t,
        cu_offs,
        a_idx=a_idx_i32,
        batch_idx_permute=perm,
        pass_tuned_false=resolved.pass_tuned_false,
    )
    return out_t.transpose(1, 2).contiguous()


def _sonic_varlen_m_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    total_m = sorted_token_idx.shape[0] if sorted_token_idx is not None else mat_a.shape[0]
    if total_m == 0:
        return mat_a.new_empty((0, mat_b.shape[-1]))
    out = quack_try_varlen_m(
        mat_a,
        mat_b,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=a_idx_i32 if sorted_token_idx is not None else None,
        caps=caps,
    )
    if out is not None:
        return out
    src = mat_a.index_select(0, sorted_token_idx) if sorted_token_idx is not None else mat_a
    if src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(src, mat_b, offs=offs_i32)
    return _grouped_mm_varlen_m_eager(src, mat_b, offs_i32)


def _sonic_varlen_k_dw1(
    tokens: torch.Tensor,
    du: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
) -> torch.Tensor:
    out = quack_try_varlen_k(
        tokens.T,
        du,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=a_idx_i32,
        transpose_out=False,
        may_have_empty=may_have_empty,
        caps=caps,
    )
    if out is not None:
        return out
    x_sorted = tokens.index_select(0, sorted_token_idx)
    out_plain = quack_try_varlen_k(
        x_sorted.T,
        du,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=None,
        transpose_out=False,
        may_have_empty=may_have_empty,
        caps=caps,
    )
    if out_plain is not None:
        return out_plain
    if tokens.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(x_sorted.T, du, offs=offs_i32)
    return _grouped_mm_varlen_k_eager(x_sorted.T, du, offs_i32)


def _sonic_varlen_k_dw2(
    a_weighted: torch.Tensor,
    grad_out: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_offs: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
    caps: QuackCaps,
    *,
    sorted_token_idx: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    may_have_empty: bool,
) -> torch.Tensor:
    out = quack_try_varlen_k(
        grad_out.T,
        a_weighted,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=a_idx_i32,
        transpose_out=True,
        may_have_empty=may_have_empty,
        caps=caps,
    )
    if out is not None:
        return out
    do_sorted = grad_out.index_select(0, sorted_token_idx)
    out_plain = quack_try_varlen_k(
        a_weighted.T,
        do_sorted,
        offs_i32,
        cu_offs=cu_offs,
        lpt_perm=lpt_perm,
        a_idx_i32=None,
        transpose_out=False,
        may_have_empty=may_have_empty,
        caps=caps,
    )
    if out_plain is not None:
        return out_plain
    if grad_out.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(a_weighted.T, do_sorted, offs=offs_i32)
    return _grouped_mm_varlen_k_eager(a_weighted.T, do_sorted, offs_i32)


# ---------------------------------------------------------------------------
# Single-pass fused Triton backward kernel for gateless ReLU^2 SonicMoE
# ---------------------------------------------------------------------------

if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _nemotron_sonic_relu2_bwd_kernel(
        u_ptr,
        da_unscaled_ptr,
        weight_ptr,
        du_ptr,
        a_weighted_ptr,
        ds_ptr,
        n_rows,
        inter_dim,
        WRITE_DU: tl.constexpr,
        WRITE_A_WEIGHTED: tl.constexpr,
        WRITE_DS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused single-pass exact adjoint backward over one sorted row ``i``:
        - Recomputes ``a = relu(u)^2`` quantized to ``u``'s dtype (matching forward ``down_proj`` input).
        - ``ds[i] = sum_m da_unscaled[i, m] * a[i, m]`` in fp32 (exact adjoint, no saved ``expert_out``).
        - ``a_weighted[i, m] = (weight[i] * a[i, m]).to(dtype)`` (input for ``dW2 = a_weighted^T @ dO[tok]``).
        - ``du[i, m] = (where(u <= 0, 0, 2 * u) * (weight[i] * da_unscaled[i, m])).to(dtype)``.
        """
        row = tl.program_id(0).to(tl.int64)
        n_rows_i64 = tl.full((), 0, dtype=tl.int64) + n_rows
        if row >= n_rows_i64:
            return

        w = tl.load(weight_ptr + row).to(tl.float32)
        row_off = row * inter_dim
        ds_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for m0 in range(0, inter_dim, BLOCK_M):
            cols = m0 + tl.arange(0, BLOCK_M)
            mask = cols < inter_dim
            u_val = tl.load(u_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            da_val = tl.load(da_unscaled_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)

            r = tl.where(u_val <= 0.0, 0.0, u_val)
            a_q = (r * r).to(u_ptr.dtype.element_ty).to(tl.float32)

            if WRITE_DS:
                ds_acc = ds_acc + tl.where(mask, da_val * a_q, 0.0)
            if WRITE_A_WEIGHTED:
                aw = (w * a_q).to(a_weighted_ptr.dtype.element_ty)
                tl.store(a_weighted_ptr + row_off + cols, aw, mask=mask)
            if WRITE_DU:
                du = tl.where(u_val <= 0.0, 0.0, (2.0 * r) * (w * da_val)).to(du_ptr.dtype.element_ty)
                tl.store(du_ptr + row_off + cols, du, mask=mask)

        if WRITE_DS:
            tl.store(ds_ptr + row, tl.sum(ds_acc, axis=0))


def _sonic_relu2_bwd_fused(
    u: torch.Tensor,
    da_unscaled: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_du: bool,
    need_aw: bool,
    need_ds: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(du, a_weighted, ds)`` in a single Triton pass on CUDA, or exact fp32-accumulated eager on CPU."""
    n_rows, inter_dim = u.shape
    if n_rows == 0:
        du = u.new_empty((0, inter_dim)) if need_du else None
        aw = u.new_empty((0, inter_dim)) if need_aw else None
        ds = weights.new_empty((0,)) if need_ds else None
        return du, aw, ds

    if triton is not None and tl is not None and u.is_cuda and u.is_contiguous() and da_unscaled.is_contiguous():
        w_c = weights.contiguous()
        du = torch.empty_like(u) if need_du else u
        aw = torch.empty_like(u) if need_aw else u
        ds_f32 = torch.empty((n_rows,), device=u.device, dtype=torch.float32) if need_ds else w_c
        _nemotron_sonic_relu2_bwd_kernel[(n_rows,)](
            u,
            da_unscaled,
            w_c,
            du,
            aw,
            ds_f32,
            n_rows,
            inter_dim,
            WRITE_DU=need_du,
            WRITE_A_WEIGHTED=need_aw,
            WRITE_DS=need_ds,
            BLOCK_M=_SONIC_RELU2_BLOCK_M,
            num_warps=_SONIC_RELU2_NUM_WARPS,
        )
        return (
            du if need_du else None,
            aw if need_aw else None,
            ds_f32.to(weights.dtype) if need_ds else None,
        )

    u_f32 = u.float()
    da_f32 = da_unscaled.float()
    w_f32 = weights.float().unsqueeze(-1)
    r = F.relu(u_f32)
    a_q = (r * r).to(u.dtype).float()
    du = torch.where(u_f32 <= 0.0, 0.0, (2.0 * r) * (w_f32 * da_f32)).to(u.dtype) if need_du else None
    aw = (w_f32 * a_q).to(u.dtype) if need_aw else None
    ds = (da_f32 * a_q).sum(dim=-1).to(weights.dtype) if need_ds else None
    return du, aw, ds


# ---------------------------------------------------------------------------
# Autograd function: Gateless ReLU^2 SonicMoE exact adjoint
# ---------------------------------------------------------------------------


class _NemotronSonicMoEFunction(torch.autograd.Function):
    """Exact-adjoint gateless ``ReLU^2`` MoE expert compute.

    Forward computes ``u = tokens[idx] @ W1``, ``a = relu(u)^2``, ``y = a @ W2``, ``out = gather_reduce(y, inv_map, s)``
    and immediately frees ``a`` and ``y`` (saving only ``tokens`` and ``u``). Backward reconstructs ``a`` in registers
    inside ``_nemotron_sonic_relu2_bwd_kernel`` and computes ``ds`` via ``<dO[idx] @ W2^T, a>`` with zero extra GEMMs.
    """

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs_i32: torch.Tensor,
        output_dtype: torch.dtype,
        may_have_empty: bool,
    ) -> torch.Tensor:
        n_sorted = sorted_token_idx.shape[0]
        ctx.output_dtype = output_dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        ctx.weights_dtype = sorted_weights.dtype
        ctx.tokens_dtype = tokens.dtype
        ctx.may_have_empty = may_have_empty
        ctx.empty = n_sorted == 0 or tokens.shape[0] == 0

        if ctx.empty:
            ctx.save_for_backward(
                tokens, w1, w2, sorted_weights, sorted_token_idx, inv_map, offs_i32, None, None, None, None
            )
            return torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        tok_c = tokens if tokens.dtype == output_dtype else tokens.to(output_dtype)
        if tok_c.is_cuda and not _tma_row_aligned(tok_c):
            tok_c = tok_c.contiguous()
        w1_c = w1 if w1.dtype == output_dtype else w1.to(output_dtype)
        w2_c = w2 if w2.dtype == output_dtype else w2.to(output_dtype)
        sw_out = sorted_weights if sorted_weights.dtype == output_dtype else sorted_weights.to(output_dtype)

        caps = get_quack_caps(tok_c.device, output_dtype) if tok_c.is_cuda else _DISABLED_QUACK_CAPS
        cu_offs, lpt_perm = _build_cu_and_lpt(offs_i32) if caps.gemm_fn is not None else (None, None)
        a_idx_i32 = sorted_token_idx.to(torch.int32) if caps.gemm_fn is not None else None

        with torch.amp.autocast("cuda", enabled=False) if tok_c.is_cuda else _null_ctx():
            u = _sonic_varlen_m_gemm(
                tok_c,
                w1_c,
                offs_i32,
                cu_offs,
                lpt_perm,
                caps,
                sorted_token_idx=sorted_token_idx,
                a_idx_i32=a_idx_i32,
            )
            a = fused_relu2_fwd(u)
            y_exp = _sonic_varlen_m_gemm(a, w2_c, offs_i32, cu_offs, lpt_perm, caps)
            del a
            out = _dispatch_gather_reduce_rows(y_exp, inv_map, sw_out)
            del y_exp

        ctx.save_for_backward(
            tok_c,
            w1_c,
            w2_c,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dx, need_dw1, need_dw2, need_ds = ctx.needs_input_grad[:4]
        (
            tok_c,
            w1_c,
            w2_c,
            sw_out,
            sorted_token_idx,
            inv_map,
            offs_i32,
            u,
            cu_offs,
            lpt_perm,
            a_idx_i32,
        ) = ctx.saved_tensors

        if ctx.empty:
            dx = torch.zeros_like(tok_c, dtype=ctx.tokens_dtype) if need_dx else None
            dw1 = torch.zeros(w1_c.shape, device=w1_c.device, dtype=ctx.w1_dtype) if need_dw1 else None
            dw2 = torch.zeros(w2_c.shape, device=w2_c.device, dtype=ctx.w2_dtype) if need_dw2 else None
            ds = torch.zeros_like(sw_out, dtype=ctx.weights_dtype) if need_ds else None
            return dx, dw1, dw2, ds, None, None, None, None, None

        output_dtype = ctx.output_dtype
        do_c = grad_out if grad_out.dtype == output_dtype else grad_out.to(output_dtype)
        if any(s == 0 for s in do_c.stride()) or do_c.stride(-1) != 1 or (do_c.is_cuda and not _tma_row_aligned(do_c)):
            do_c = do_c.contiguous()

        caps = get_quack_caps(do_c.device, output_dtype) if do_c.is_cuda else _DISABLED_QUACK_CAPS
        need_du = need_dx or need_dw1

        with torch.amp.autocast("cuda", enabled=False) if do_c.is_cuda else _null_ctx():
            # 1. d_a_unscaled = dO[tok(i)] @ W2^T (zero dO gather copy when QuACK A_idx is active).
            da_unscaled = (
                _sonic_varlen_m_gemm(
                    do_c,
                    w2_c.transpose(-2, -1),
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                )
                if (need_du or need_ds)
                else None
            )

            # 2. Single fused Triton pass: du, a_weighted, and exact adjoint ds = <da_unscaled, relu(u)^2>.
            if need_du or need_dw2 or need_ds:
                da_arg = da_unscaled if da_unscaled is not None else u
                du, a_weighted, ds_out = _sonic_relu2_bwd_fused(
                    u,
                    da_arg,
                    sw_out,
                    need_du=need_du,
                    need_aw=need_dw2,
                    need_ds=need_ds,
                )
            else:
                du, a_weighted, ds_out = None, None, None
            del da_unscaled

            # 3. dW2 = a_weighted^T @ dO[tok(i)] via QuACK varlen_k + A_idx (zero dO gather copy).
            dw2 = None
            if need_dw2:
                dw2_c = _sonic_varlen_k_dw2(
                    a_weighted,
                    do_c,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    may_have_empty=ctx.may_have_empty,
                )
                del a_weighted
                dw2 = dw2_c if dw2_c.dtype == ctx.w2_dtype else dw2_c.to(ctx.w2_dtype)

            # 4. dW1 = tokens[tok(i)]^T @ du via QuACK varlen_k + A_idx (zero sorted_tokens copy).
            dw1 = None
            if need_dw1:
                dw1_c = _sonic_varlen_k_dw1(
                    tok_c,
                    du,
                    offs_i32,
                    cu_offs,
                    lpt_perm,
                    caps,
                    sorted_token_idx=sorted_token_idx,
                    a_idx_i32=a_idx_i32,
                    may_have_empty=ctx.may_have_empty,
                )
                dw1 = dw1_c if dw1_c.dtype == ctx.w1_dtype else dw1_c.to(ctx.w1_dtype)

            # 5. dx = gather_reduce(du @ W1^T, inv_map).
            dx = None
            if need_dx:
                dx_sorted = _sonic_varlen_m_gemm(du, w1_c.transpose(-2, -1), offs_i32, cu_offs, lpt_perm, caps)
                del du
                dx_c = _dispatch_gather_reduce_rows(dx_sorted, inv_map)
                dx = dx_c if dx_c.dtype == ctx.tokens_dtype else dx_c.to(ctx.tokens_dtype)

            ds = None
            if need_ds:
                ds = ds_out if ds_out.dtype == ctx.weights_dtype else ds_out.to(ctx.weights_dtype)

        return dx, dw1, dw2, ds, None, None, None, None, None


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NULL_CTX = _NullCtx()


def _null_ctx() -> _NullCtx:
    return _NULL_CTX


def nemotron_sonic_moe_grouped(
    tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None,
    ep_size: int = 1,
) -> torch.Tensor:
    """Drop-in exact-adjoint replacement for ``EPNemotronHMoELayer._compute_experts_grouped`` (BF16/FP16 gateless
    ``ReLU^2`` without active expert LoRA)."""
    if ep_size > 1:
        if recv_counts is None or len(recv_counts) != num_local_experts:
            raise RuntimeError(
                f"nemotron_sonic_moe_grouped at ep_size={ep_size} needs {num_local_experts} per-local-expert "
                f"receive counts, got {recv_counts!r}."
            )
        counts: tuple[int, ...] | None = recv_counts
        may_have_empty = any(c == 0 for c in recv_counts)
    else:
        counts = None
        may_have_empty = True

    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs_i32, inv_map = _dispatch_sort_routing_by_expert(
        experts, weights, num_local_experts, counts
    )
    return _NemotronSonicMoEFunction.apply(
        tokens,
        w1,
        w2,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        offs_i32,
        output_dtype,
        may_have_empty,
    )


def warm_nemotron_sonic_moe_kernels(
    device: torch.device,
    *,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    top_k: int,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Probe Hopper SM90 QuACK grouped GEMM and compile ``_nemotron_sonic_relu2_bwd_kernel`` (all grad-flag variants)
    rank-locally before step 1 so no collective peer stalls waiting on JIT compilation."""
    if device.type != "cuda" or not torch.cuda.is_available() or dtype not in SONIC_MOE_DTYPES:
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.amp.autocast("cuda", enabled=False),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        get_quack_caps(device, dtype)
        if triton is not None and tl is not None and inter_dim > 0:
            n_rows = max(1, min(num_experts * 2, 32))
            u = torch.zeros((n_rows, inter_dim), device=device, dtype=dtype)
            da = torch.zeros((n_rows, inter_dim), device=device, dtype=dtype)
            w = torch.zeros((n_rows,), device=device, dtype=dtype)
            for need_du, need_aw, need_ds in (
                (True, True, True),
                (True, True, False),
                (True, False, True),
                (False, True, True),
            ):
                _sonic_relu2_bwd_fused(u, da, w, need_du=need_du, need_aw=need_aw, need_ds=need_ds)
        if num_experts > 0 and hidden_dim > 0 and inter_dim > 0 and top_k > 0:
            n_tok = max(2, num_experts)
            hidden_w = QUACK_MIN_GEMM_DIM if hidden_dim >= QUACK_MIN_GEMM_DIM else hidden_dim
            inter_w = QUACK_MIN_GEMM_DIM if inter_dim >= QUACK_MIN_GEMM_DIM else inter_dim
            tokens = torch.zeros((n_tok, hidden_w), device=device, dtype=dtype, requires_grad=True)
            w1 = torch.zeros((num_experts, hidden_w, inter_w), device=device, dtype=dtype, requires_grad=True)
            w2 = torch.zeros((num_experts, inter_w, hidden_w), device=device, dtype=dtype, requires_grad=True)
            experts = (torch.arange(n_tok * top_k, device=device, dtype=torch.long) % num_experts).view(n_tok, top_k)
            weights = torch.zeros((n_tok, top_k), device=device, dtype=torch.float32, requires_grad=True)
            out = nemotron_sonic_moe_grouped(
                tokens, w1, w2, experts, weights, num_experts, dtype, recv_counts=None, ep_size=1
            )
            torch.autograd.grad(out, (tokens, w1, w2, weights), torch.zeros_like(out))
    torch.cuda.synchronize(device)
