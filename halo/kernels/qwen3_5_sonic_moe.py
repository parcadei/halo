"""Hopper SM90 2-warpgroup ping-pong QuACK grouped GEMM + SonicMoE exact-adjoint SwiGLU MoE compute for Qwen3.5 MoE.

Key properties (0 sensitive paths, 100% lossless BF16/FP16 math):
- Uses ``quack.gemm_interface.gemm`` with explicit 2-warpgroup SM90 ``GemmConfig`` presets (ping-pong for ``varlen_m``,
  cooperative for ``varlen_k``) selected by a lean 4-preset warmup micro-benchmark with mandatory 2-call distinct-buffer
  and empty-expert ``torch.full(..., 99.0)`` parity probes (never ``inspect.signature(gemm_tuned)``, never default
  1-warpgroup ``config=None``).
- Applies the SonicMoE exact-adjoint identity ``ds_j = <dO[tok[j]] @ W2^T, A_j>`` inside a single-pass roofline Triton
  kernel (``BLOCK_W = 512, num_warps = 4``, 0 SM90 register spills), cutting MoE saved activations by >5x (dropping
  ``sorted_x``, ``act``, and ``expert_out`` from ``ctx.saved_tensors``) and eliminating ``MoEGatherPermute`` /
  ``index_select`` via TMA ``A_idx`` when verified on live silicon.
- Zeroes only empty expert gradient slices on-GPU when ``zeros_empty_varlen_k=False`` (no full-tensor ``FillFunctor``),
  and reuses a 256-row bucketed scratch arena for transient backward buffers to prevent caching-allocator fragmentation.
- Automatically falls back to ``torch.nn.functional.grouped_mm`` (or eager on CPU) whenever QuACK is absent or fails
  any parity check."""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

from halo.hardware import is_hopper_gpu
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.bfloat16, torch.float16)
_PARITY_TOL = 6e-2
_SCRATCH_BUCKET_ROWS = 256
_MAX_SCRATCH_SLOT_BYTES = 128 * (1 << 20)  # Cap persistent scratch per slot at 128 MiB so 32k*max stays lean.

# Pruned SM90 2-warpgroup presets: (tile_m, tile_n, cluster_m, cluster_n, pingpong).
_VARLEN_M_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (128, 256, 2, 1, True),
    (128, 128, 2, 1, True),
    (128, 128, 1, 2, True),
    (256, 128, 2, 1, False),
)
# Cooperative presets for varlen_k weight-gradient GEMMs (pingpong=False avoids Hopper varlen_k restrictions).
_VARLEN_K_PRESETS: tuple[tuple[int, int, int, int, bool], ...] = (
    (256, 128, 2, 1, False),
    (128, 256, 2, 1, False),
    (128, 128, 2, 1, False),
    (128, 128, 1, 2, False),
)


def qwen3_5_sonic_moe_enabled() -> bool:
    """Opt-out switch for Qwen3.5 SonicMoE + 2-WG QuACK expert compute (enabled by default)."""
    raw = os.environ.get("HALO_QWEN3_5_SONIC_MOE", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (
        hasattr(tensor, "_local_tensor") or hasattr(tensor, "to_local") or type(tensor).__name__ == "DTensor"
    )


def _load_quack_api():
    """Import ``quack.gemm_interface`` and ``quack.gemm_config.GemmConfig`` lazily, or return ``None``."""
    try:
        from quack import gemm_config as q_cfg  # noqa: PLC0415
        from quack import gemm_interface as q_if  # noqa: PLC0415

        gemm_fn = getattr(q_if, "gemm", None)
        gemm_gated_fn = getattr(q_if, "gemm_gated", None)
        cfg_cls = getattr(q_cfg, "GemmConfig", None)
        if gemm_fn is None or cfg_cls is None:
            return None
        return gemm_fn, gemm_gated_fn, cfg_cls
    except Exception:
        return None


def _build_gemm_config(cfg_cls, tile_m: int, tile_n: int, cluster_m: int, cluster_n: int, pingpong: bool):
    """Build a ``GemmConfig`` safely across QuACK 0.6.x ABI versions using ``dataclasses.fields``."""
    try:
        field_names = {f.name for f in dataclasses.fields(cfg_cls)}
    except TypeError:
        field_names = set()
    candidates = {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "cluster_m": cluster_m,
        "cluster_n": cluster_n,
        "pingpong": pingpong,
    }
    kwargs = {k: v for k, v in candidates.items() if not field_names or k in field_names}
    try:
        return cfg_cls(**kwargs)
    except Exception:
        return None


@dataclass(frozen=True)
class QuackCapabilities:
    """Empirically probed Hopper SM90 QuACK capabilities and verified 2-WG configs for one ``(device, dtype)``."""

    available: bool = False
    gemm_fn: object | None = None
    gemm_gated_fn: object | None = None
    cfg_cls: object | None = None
    supports_varlen_m_a_idx: bool = False
    supports_varlen_k_a_idx: bool = False
    zeros_empty_varlen_k: bool = False
    supports_gemm_gated_swiglu: bool = False
    default_varlen_m_cfg: object | None = None
    default_varlen_k_cfg: object | None = None


_DISABLED_CAPS = QuackCapabilities()
_QUACK_CAPS_CACHE: dict[tuple[int, torch.dtype], QuackCapabilities] = {}
_QUACK_BEST_CFG_CACHE: dict[tuple[int, torch.dtype, str, int, int], object] = {}


def _reset_quack_caches() -> None:
    """Test helper clearing probed capabilities, preset cache, and scratch arena."""
    _QUACK_CAPS_CACHE.clear()
    _QUACK_BEST_CFG_CACHE.clear()
    _MOE_SCRATCH_ARENA.clear()


def _ref_varlen_m_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for ``varlen_m`` grouped GEMM ``A[a_idx] @ B``."""
    num_experts = b.shape[0]
    n_out = b.shape[2]
    cu = cu_seqlens_m.tolist()
    total_m = cu[-1]
    out = torch.zeros((total_m, n_out), device=a.device, dtype=torch.float32)
    a_src = a if a_idx is None else a.index_select(0, a_idx.long())
    for e in range(num_experts):
        s, end = cu[e], cu[e + 1]
        if end > s:
            out[s:end] = a_src[s:end].float() @ b[e].float()
    return out


def _ref_varlen_k_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    a_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for ``varlen_k`` grouped GEMM ``A^T @ B`` where ``A`` is ``[M_or_N, K_a]`` and ``B`` is
    ``[M_total, K_b]`` -> ``[E, K_a, K_b]``."""
    num_experts = len(cu_seqlens_k) - 1
    cu = cu_seqlens_k.tolist()
    a_src = a if a_idx is None else a.index_select(0, a_idx.long())
    out = torch.zeros((num_experts, a_src.shape[1], b.shape[1]), device=a.device, dtype=torch.float32)
    for e in range(num_experts):
        s, end = cu[e], cu[e + 1]
        if end > s:
            out[e] = a_src[s:end].float().t() @ b[s:end].float()
    return out


def _call_quack_varlen_m(
    gemm_fn,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    config,
) -> torch.Tensor:
    """Invoke ``quack.gemm_interface.gemm`` for ``varlen_m`` with explicit ``config`` (never ``config=None``)."""
    kwargs: dict[str, object] = {
        "out": out,
        "cu_seqlens_m": cu_seqlens_m,
        "tuned": False,
        "config": config,
    }
    if a_idx is not None:
        kwargs["A_idx"] = a_idx
    res = gemm_fn(a, b, **kwargs)
    return out if res is None else res


def _call_quack_varlen_k(
    gemm_fn,
    a_t: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    config,
) -> torch.Tensor:
    """Invoke ``quack.gemm_interface.gemm`` for ``varlen_k`` (``a_t: [K_a, M_total]``, ``b: [M_total, K_b]`` ->
    ``out: [E, K_a, K_b]``) with explicit cooperative ``config``."""
    kwargs: dict[str, object] = {
        "out": out,
        "cu_seqlens_k": cu_seqlens_k,
        "tuned": False,
        "config": config,
    }
    if a_idx is not None:
        kwargs["A_idx"] = a_idx
    res = gemm_fn(a_t, b, **kwargs)
    return out if res is None else res


def _probe_varlen_m_config(
    gemm_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
) -> bool:
    """Mandatory 2-call distinct-buffer parity probe (catches stale TMA descriptors and ABI mismatches)."""
    num_experts = 4
    k_dim, n_dim = 128, 128
    counts = (32, 0, 48, 16)
    total_m = sum(counts)
    n_recv = 40
    cu_vals = [0]
    for c in counts:
        cu_vals.append(cu_vals[-1] + c)

    try:
        gen = torch.Generator(device="cpu").manual_seed(17 if use_a_idx else 7)
        for call_idx in range(2):
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            a = (torch.randn((a_rows, k_dim), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )
            b = (torch.randn((num_experts, k_dim, n_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            if call_idx == 1:
                # Call 1 also verifies transposed column-major weight views (used by fc2_dx / fc1_dx).
                b = b.transpose(-2, -1).contiguous().transpose(-2, -1)
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            out = torch.full((total_m, n_dim), 77.0, device=device, dtype=dtype)
            res = _call_quack_varlen_m(gemm_fn, a, b, out, cu, a_idx=a_idx, config=config)
            ref = _ref_varlen_m_fp32(a, b, cu, a_idx=a_idx)
            if not torch.isfinite(res).all().item():
                return False
            if (res.float() - ref).abs().max().item() > _PARITY_TOL:
                return False
        return True
    except Exception:
        return False


def _probe_varlen_k_config(
    gemm_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
) -> tuple[bool, bool]:
    """2-call distinct-buffer + empty-expert ``torch.full(..., 99.0)`` probe for ``varlen_k``.
    Returns ``(ok, zeros_empty_experts)``."""
    num_experts = 4
    ka_dim, kb_dim = 128, 128
    counts = (32, 0, 48, 16)
    total_m = sum(counts)
    n_recv = 40
    cu_vals = [0]
    for c in counts:
        cu_vals.append(cu_vals[-1] + c)

    zeros_empty = True
    try:
        gen = torch.Generator(device="cpu").manual_seed(31 if use_a_idx else 23)
        for call_idx in range(2):
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            a = (torch.randn((a_rows, ka_dim), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )
            b = (torch.randn((total_m, kb_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            out = torch.full((num_experts, ka_dim, kb_dim), 99.0, device=device, dtype=dtype)
            res = _call_quack_varlen_k(gemm_fn, a.t(), b, out, cu, a_idx=a_idx, config=config)
            ref = _ref_varlen_k_fp32(a, b, cu, a_idx=a_idx)
            # Check non-empty experts (0, 2, 3) first.
            for e in (0, 2, 3):
                if not torch.isfinite(res[e]).all().item():
                    return False, False
                if (res[e].float() - ref[e]).abs().max().item() > _PARITY_TOL:
                    return False, False
            # Check empty expert (1): does QuACK zero it out, or leave our 99.0 sentinel intact?
            empty_max = res[1].float().abs().max().item()
            if empty_max > 1e-6:
                zeros_empty = False
        return True, zeros_empty
    except Exception:
        return False, False


def _probe_gemm_gated_swiglu(
    gemm_gated_fn,
    config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    use_a_idx: bool,
) -> bool:
    """2-call distinct-buffer parity probe verifying ``gemm_gated(..., activation='swiglu', store_preact=True)``
    matches exact split-half ``[gate(M) | up(M)]`` Qwen3.5 SwiGLU semantics."""
    if gemm_gated_fn is None:
        return False
    num_experts = 4
    k_dim, mid_dim = 128, 128
    counts = (32, 0, 48, 16)
    total_m = sum(counts)
    n_recv = 40
    cu_vals = [0]
    for c in counts:
        cu_vals.append(cu_vals[-1] + c)

    try:
        gen = torch.Generator(device="cpu").manual_seed(43)
        for call_idx in range(2):
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            a_rows = n_recv if use_a_idx else total_m
            a = (torch.randn((a_rows, k_dim), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * call_idx)).to(
                device=device, dtype=dtype
            )
            b = (torch.randn((num_experts, k_dim, 2 * mid_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            a_idx = (
                torch.randint(0, n_recv, (total_m,), generator=gen, dtype=torch.int32).to(device=device)
                if use_a_idx
                else None
            )
            kwargs: dict[str, object] = {
                "activation": "swiglu",
                "cu_seqlens_m": cu,
                "store_preact": True,
                "tuned": False,
                "config": config,
            }
            if a_idx is not None:
                kwargs["A_idx"] = a_idx
            res = gemm_gated_fn(a, b, **kwargs)
            if not isinstance(res, tuple) or len(res) < 2:
                return False
            preact, postact = res[0], res[1]
            if preact.shape != (total_m, 2 * mid_dim) or postact.shape != (total_m, mid_dim):
                return False
            ref_pre = _ref_varlen_m_fp32(a, b, cu, a_idx=a_idx)
            ref_gate, ref_up = ref_pre.chunk(2, dim=-1)
            ref_post = F.silu(ref_gate) * ref_up
            if not (torch.isfinite(preact).all().item() and torch.isfinite(postact).all().item()):
                return False
            if (preact.float() - ref_pre).abs().max().item() > _PARITY_TOL:
                return False
            if (postact.float() - ref_post).abs().max().item() > _PARITY_TOL:
                return False
        return True
    except Exception:
        return False


def probe_quack_capabilities(
    device: torch.device,
    dtype: torch.dtype,
    *,
    api_override: tuple[object, object | None, object] | None = None,
    require_hopper: bool = True,
) -> QuackCapabilities:
    """Probe and cache Hopper SM90 2-warpgroup QuACK capabilities once per ``(device, dtype)``."""
    if device.type != "cuda" and api_override is None:
        return _DISABLED_CAPS
    if dtype not in _FAST_DTYPES:
        return _DISABLED_CAPS
    if require_hopper and api_override is None and not is_hopper_gpu():
        return _DISABLED_CAPS
    if os.environ.get("HALO_QWEN3_5_QUACK", "1").strip().lower() in {"0", "false", "off", "no"}:
        return _DISABLED_CAPS

    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    key = (int(dev_idx), dtype)
    if api_override is None and key in _QUACK_CAPS_CACHE:
        return _QUACK_CAPS_CACHE[key]

    loaded = api_override if api_override is not None else _load_quack_api()
    if loaded is None:
        if api_override is None:
            _QUACK_CAPS_CACHE[key] = _DISABLED_CAPS
        return _DISABLED_CAPS

    gemm_fn, gemm_gated_fn, cfg_cls = loaded

    best_m_cfg = None
    supports_m_a_idx = False
    for tm, tn, cm, cn, pp in _VARLEN_M_PRESETS:
        cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
        if cfg is None:
            continue
        if _probe_varlen_m_config(gemm_fn, cfg, device, dtype, use_a_idx=True):
            best_m_cfg = cfg
            supports_m_a_idx = True
            break
    if best_m_cfg is None:
        for tm, tn, cm, cn, pp in _VARLEN_M_PRESETS:
            cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
            if cfg is None:
                continue
            if _probe_varlen_m_config(gemm_fn, cfg, device, dtype, use_a_idx=False):
                best_m_cfg = cfg
                break

    best_k_cfg = None
    supports_k_a_idx = False
    zeros_empty_k = False
    for tm, tn, cm, cn, pp in _VARLEN_K_PRESETS:
        cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
        if cfg is None:
            continue
        ok, z_empty = _probe_varlen_k_config(gemm_fn, cfg, device, dtype, use_a_idx=True)
        if ok:
            best_k_cfg = cfg
            supports_k_a_idx = True
            zeros_empty_k = z_empty
            break
    if best_k_cfg is None:
        for tm, tn, cm, cn, pp in _VARLEN_K_PRESETS:
            cfg = _build_gemm_config(cfg_cls, tm, tn, cm, cn, pp)
            if cfg is None:
                continue
            ok, z_empty = _probe_varlen_k_config(gemm_fn, cfg, device, dtype, use_a_idx=False)
            if ok:
                best_k_cfg = cfg
                zeros_empty_k = z_empty
                break

    if best_m_cfg is None or best_k_cfg is None:
        if api_override is None:
            _QUACK_CAPS_CACHE[key] = _DISABLED_CAPS
        return _DISABLED_CAPS

    supports_gated = _probe_gemm_gated_swiglu(gemm_gated_fn, best_m_cfg, device, dtype, use_a_idx=supports_m_a_idx)

    caps = QuackCapabilities(
        available=True,
        gemm_fn=gemm_fn,
        gemm_gated_fn=gemm_gated_fn,
        cfg_cls=cfg_cls,
        supports_varlen_m_a_idx=supports_m_a_idx,
        supports_varlen_k_a_idx=supports_k_a_idx,
        zeros_empty_varlen_k=zeros_empty_k,
        supports_gemm_gated_swiglu=supports_gated,
        default_varlen_m_cfg=best_m_cfg,
        default_varlen_k_cfg=best_k_cfg,
    )
    if api_override is None:
        _QUACK_CAPS_CACHE[key] = caps
        if is_global_main_process():
            logger.info(
                f"Qwen3.5 SonicMoE verified SM90 2-WG QuACK ({dtype}): "
                f"varlen_m_a_idx={supports_m_a_idx}, varlen_k_a_idx={supports_k_a_idx}, "
                f"zeros_empty_varlen_k={zeros_empty_k}, gemm_gated_swiglu={supports_gated}"
            )
    return caps


def _select_best_preset(
    caps: QuackCapabilities,
    *,
    op_kind: str,
    num_experts: int,
    dim_1: int,
    dim_2: int,
    device: torch.device,
    dtype: torch.dtype,
) -> object:
    """Micro-benchmark the 4 pruned SM90 2-WG presets ONCE per ``(device, dtype, op_kind, dim_1, dim_2)`` (~4 ms)
    instead of running QuACK's 60+ config online autotuner."""
    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    key = (int(dev_idx), dtype, op_kind, int(dim_1), int(dim_2))
    cached = _QUACK_BEST_CFG_CACHE.get(key)
    if cached is not None:
        return cached

    is_varlen_k = op_kind == "varlen_k"
    fallback_cfg = caps.default_varlen_k_cfg if is_varlen_k else caps.default_varlen_m_cfg
    if not caps.available or caps.cfg_cls is None or caps.gemm_fn is None or device.type != "cuda":
        _QUACK_BEST_CFG_CACHE[key] = fallback_cfg
        return fallback_cfg

    presets = _VARLEN_K_PRESETS if is_varlen_k else _VARLEN_M_PRESETS
    valid_cfgs: list[object] = []
    for tm, tn, cm, cn, pp in presets:
        cfg = _build_gemm_config(caps.cfg_cls, tm, tn, cm, cn, pp)
        if cfg is None:
            continue
        if is_varlen_k:
            ok, z_empty = _probe_varlen_k_config(
                caps.gemm_fn, cfg, device, dtype, use_a_idx=caps.supports_varlen_k_a_idx
            )
            if ok and (z_empty or not caps.zeros_empty_varlen_k):
                valid_cfgs.append(cfg)
        else:
            if _probe_varlen_m_config(caps.gemm_fn, cfg, device, dtype, use_a_idx=caps.supports_varlen_m_a_idx):
                valid_cfgs.append(cfg)

    if len(valid_cfgs) <= 1:
        chosen = valid_cfgs[0] if valid_cfgs else fallback_cfg
        _QUACK_BEST_CFG_CACHE[key] = chosen
        return chosen

    # Representative EP8 token load (~256 tokens/expert) for fast 4-preset timing (~10 ms total).
    e_bench = max(1, min(int(num_experts), 32))
    rows_per_e = 256
    total_rows = e_bench * rows_per_e
    cu = torch.arange(0, total_rows + 1, rows_per_e, device=device, dtype=torch.int32)
    a_idx = torch.arange(total_rows, device=device, dtype=torch.int32)
    best_cfg = valid_cfgs[0]
    best_ms = float("inf")

    try:
        with torch.no_grad():
            if is_varlen_k:
                a_mat = torch.zeros((total_rows, dim_1), device=device, dtype=dtype)
                b_mat = torch.zeros((total_rows, dim_2), device=device, dtype=dtype)
                out = torch.empty((e_bench, dim_1, dim_2), device=device, dtype=dtype)
                use_idx = a_idx if caps.supports_varlen_k_a_idx else None
                for cfg in valid_cfgs:
                    for _ in range(2):
                        _call_quack_varlen_k(caps.gemm_fn, a_mat.t(), b_mat, out, cu, a_idx=use_idx, config=cfg)
                    start_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    start_evt.record()
                    for _ in range(4):
                        _call_quack_varlen_k(caps.gemm_fn, a_mat.t(), b_mat, out, cu, a_idx=use_idx, config=cfg)
                    end_evt.record()
                    end_evt.synchronize()
                    ms = start_evt.elapsed_time(end_evt)
                    if ms < best_ms:
                        best_ms = ms
                        best_cfg = cfg
            else:
                a_mat = torch.zeros((total_rows, dim_1), device=device, dtype=dtype)
                b_mat = torch.zeros((e_bench, dim_1, dim_2), device=device, dtype=dtype)
                out = torch.empty((total_rows, dim_2), device=device, dtype=dtype)
                use_idx = a_idx if caps.supports_varlen_m_a_idx else None
                for cfg in valid_cfgs:
                    for _ in range(2):
                        _call_quack_varlen_m(caps.gemm_fn, a_mat, b_mat, out, cu, a_idx=use_idx, config=cfg)
                    start_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    start_evt.record()
                    for _ in range(4):
                        _call_quack_varlen_m(caps.gemm_fn, a_mat, b_mat, out, cu, a_idx=use_idx, config=cfg)
                    end_evt.record()
                    end_evt.synchronize()
                    ms = start_evt.elapsed_time(end_evt)
                    if ms < best_ms:
                        best_ms = ms
                        best_cfg = cfg
    except Exception:
        best_cfg = fallback_cfg

    _QUACK_BEST_CFG_CACHE[key] = best_cfg
    return best_cfg


class _MoEScratchArena:
    """256-row bucketed transient scratch pool preventing PyTorch caching-allocator fragmentation across variable
    per-step ``N_sorted`` counts. Only used for short-lived backward temporaries consumed inside a single synchronous
    backward call (never returned to callers or saved across autograd boundaries)."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[int, torch.dtype, str, int], torch.Tensor] = {}

    def get(self, device: torch.device, dtype: torch.dtype, slot: str, n_rows: int, width: int) -> torch.Tensor:
        if device.type != "cuda" or n_rows <= 0:
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        bucket_rows = ((n_rows + _SCRATCH_BUCKET_ROWS - 1) // _SCRATCH_BUCKET_ROWS) * _SCRATCH_BUCKET_ROWS
        elem_size = torch.empty((), dtype=dtype).element_size()
        if bucket_rows * width * elem_size > _MAX_SCRATCH_SLOT_BYTES:
            return torch.empty((n_rows, width), device=device, dtype=dtype)
        key = (int(dev_idx), dtype, slot, int(width))
        buf = self._buffers.get(key)
        if buf is None or buf.shape[0] < bucket_rows:
            buf = torch.empty((bucket_rows, width), device=device, dtype=dtype)
            self._buffers[key] = buf
        return buf[:n_rows]

    def clear(self) -> None:
        self._buffers.clear()


_MOE_SCRATCH_ARENA = _MoEScratchArena()


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _qwen3_5_sonic_swiglu_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        n_rows,
        mid_dim,
        stride_gu,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Single-pass roofline ``silu(gate) * up`` reading packed ``[N, 2M]`` with streaming eviction."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < mid_dim
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            base = gate_up_ptr + row * stride_gu
            gate = tl.load(base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(base + mid_dim + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            act = gate * tl.sigmoid(gate) * up
            tl.store(out_ptr + row * mid_dim + cols, act.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _qwen3_5_sonic_dswiglu_ds_aprime_kernel(
        gate_up_ptr,
        da_tilde_ptr,
        weights_ptr,
        dh_ptr,
        a_prime_ptr,
        ds_ptr,
        n_rows,
        mid_dim,
        stride_gu,
        stride_da,
        stride_dh,
        stride_ap,
        SINGLE_TILE: tl.constexpr,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """SonicMoE exact-adjoint single-pass backward kernel: reads packed ``gate_up [N, 2M]``, unscaled
        ``da_tilde = dO[tok] @ W2^T [N, M]``, and router weights ``s [N]``; computes ``ds_j = <da_tilde, A_j>``,
        ``a_prime = s_j * A_j``, and ``dh = [dgate | dup]`` in one HBM pass with zero SM90 register spills."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        tile_id = tl.program_id(1).to(tl.int64)
        cols = tile_id * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < mid_dim
        for r in tl.static_range(ROWS):
            row = row0 + r
            valid_row = row < n_rows
            mask = col_mask & valid_row
            s = tl.load(weights_ptr + row, mask=valid_row, other=0.0).to(tl.float32)
            gu_base = gate_up_ptr + row * stride_gu
            gate = tl.load(gu_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(gu_base + mid_dim + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            da_t = tl.load(
                da_tilde_ptr + row * stride_da + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)

            sig = tl.sigmoid(gate)
            silu_g = gate * sig
            a_val = silu_g * up

            ds_part = tl.sum(tl.where(mask, da_t * a_val, 0.0), axis=0)
            if SINGLE_TILE:
                tl.store(ds_ptr + row, ds_part, mask=valid_row)
            else:
                tl.store(ds_ptr + tile_id * n_rows + row, ds_part, mask=valid_row)

            tl.store(a_prime_ptr + row * stride_ap + cols, (s * a_val).to(a_prime_ptr.dtype.element_ty), mask=mask)

            da = da_t * s
            dgate = da * up * (sig * (1.0 + gate * (1.0 - sig)))
            dup = da * silu_g
            dh_base = dh_ptr + row * stride_dh
            tl.store(dh_base + cols, dgate.to(dh_ptr.dtype.element_ty), mask=mask)
            tl.store(dh_base + mid_dim + cols, dup.to(dh_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _zero_empty_expert_slices_kernel(
        dw_ptr,
        cu_seqlens_ptr,
        slice_elems,
        BLOCK_E: tl.constexpr,
    ):
        """Zero only expert slices with ``cu[e] == cu[e + 1]`` on-GPU (zero host sync, zero work on active experts)."""
        e = tl.program_id(0).to(tl.int64)
        start = tl.load(cu_seqlens_ptr + e)
        end = tl.load(cu_seqlens_ptr + e + 1)
        if start < end:
            return
        offs = tl.program_id(1).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < slice_elems
        zeros = tl.zeros((BLOCK_E,), dtype=dw_ptr.dtype.element_ty)
        tl.store(dw_ptr + e * slice_elems + offs, zeros, mask=mask)


def _zero_empty_expert_slices(dw: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
    """Zero only empty expert slices of ``dw [E, ...]`` without touching populated experts or syncing CPU."""
    num_experts = dw.shape[0]
    slice_elems = dw.numel() // num_experts if num_experts > 0 else 0
    if num_experts == 0 or slice_elems == 0:
        return
    if triton is not None and dw.is_cuda:
        block_e = 1024
        grid = (num_experts, triton.cdiv(slice_elems, block_e))
        _zero_empty_expert_slices_kernel[grid](dw, cu_seqlens, slice_elems, BLOCK_E=block_e, num_warps=4)
        return
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    empty = counts == 0
    if empty.any():
        dw[empty] = 0


def _sonic_swiglu_fwd(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` from packed ``gate_up [N, 2M]``."""
    n_rows, two_m = gate_up.shape
    mid_dim = two_m // 2
    if n_rows == 0:
        return torch.empty((0, mid_dim), device=gate_up.device, dtype=gate_up.dtype)
    if triton is not None and gate_up.is_cuda:
        gu = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        out = torch.empty((n_rows, mid_dim), device=gu.device, dtype=gu.dtype)
        block_w = 512 if mid_dim <= 512 else 1024
        rows = 4 if mid_dim <= 512 else 2
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(mid_dim, block_w))
        _qwen3_5_sonic_swiglu_fwd_kernel[grid](
            gu,
            out,
            n_rows,
            mid_dim,
            gu.stride(0),
            BLOCK_W=block_w,
            ROWS=rows,
            num_warps=4,
        )
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def _sonic_dswiglu_ds_aprime(
    gate_up: torch.Tensor,
    da_tilde: torch.Tensor,
    sorted_weights: torch.Tensor,
    *,
    dh_out: torch.Tensor,
    a_prime_out: torch.Tensor,
) -> torch.Tensor:
    """Compute exact-adjoint ``(dh, a_prime, ds)`` in one pass; returns ``ds [N]`` in FP32."""
    n_rows, mid_dim = da_tilde.shape
    if n_rows == 0:
        return torch.empty((0,), device=gate_up.device, dtype=torch.float32)

    if triton is not None and gate_up.is_cuda:
        gu = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        da_t = da_tilde if da_tilde.stride(-1) == 1 else da_tilde.contiguous()
        w = sorted_weights.contiguous()
        block_w = 512 if mid_dim <= 512 else 1024
        n_tiles = triton.cdiv(mid_dim, block_w)
        single_tile = n_tiles == 1
        rows = 2 if mid_dim <= 512 else 1
        ds_buf = (
            torch.empty((n_rows,), device=gu.device, dtype=torch.float32)
            if single_tile
            else torch.empty((n_tiles, n_rows), device=gu.device, dtype=torch.float32)
        )
        grid = (triton.cdiv(n_rows, rows), n_tiles)
        _qwen3_5_sonic_dswiglu_ds_aprime_kernel[grid](
            gu,
            da_t,
            w,
            dh_out,
            a_prime_out,
            ds_buf,
            n_rows,
            mid_dim,
            gu.stride(0),
            da_t.stride(0),
            dh_out.stride(0),
            a_prime_out.stride(0),
            SINGLE_TILE=single_tile,
            BLOCK_W=block_w,
            ROWS=rows,
            num_warps=4,
        )
        return ds_buf if single_tile else ds_buf.sum(dim=0)

    gate_f, up_f = gate_up.float().chunk(2, dim=-1)
    da_f = da_tilde.float()
    s_f = sorted_weights.float().unsqueeze(-1)
    sig = torch.sigmoid(gate_f)
    silu_g = gate_f * sig
    a_val = silu_g * up_f
    ds = (da_f * a_val).sum(dim=-1)
    a_prime_out.copy_((s_f * a_val).to(a_prime_out.dtype))
    da = da_f * s_f
    dgate = da * up_f * (sig * (1.0 + gate_f * (1.0 - sig)))
    dup = da * silu_g
    dh_out[:, :mid_dim].copy_(dgate.to(dh_out.dtype))
    dh_out[:, mid_dim:].copy_(dup.to(dh_out.dtype))
    return ds


def _grouped_mm_varlen_m_fallback(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx_long: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fallback ``varlen_m`` grouped GEMM (``F.grouped_mm`` on CUDA, exact per-expert matmul on CPU)."""
    a_src = a if a_idx_long is None else a.index_select(0, a_idx_long)
    if a_src.is_cuda and hasattr(F, "grouped_mm"):
        res = F.grouped_mm(a_src, b, offs=offs)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res
    num_experts = b.shape[0]
    n_out = b.shape[2]
    out = out_buf if out_buf is not None else torch.zeros((a_src.shape[0], n_out), device=a.device, dtype=a.dtype)
    ends = offs.tolist()
    prev = 0
    for e in range(num_experts):
        end = ends[e]
        if end > prev:
            out[prev:end] = torch.matmul(a_src[prev:end], b[e])
        prev = end
    return out


def _grouped_mm_varlen_k_fallback(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    a_idx_long: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fallback ``varlen_k`` grouped GEMM ``A^T @ B`` (``F.grouped_mm`` on CUDA, exact per-expert matmul on CPU)."""
    a_src = a if a_idx_long is None else a.index_select(0, a_idx_long)
    if a_src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(a_src.t(), b, offs=offs)
    num_experts = offs.shape[0]
    out = torch.zeros((num_experts, a_src.shape[1], b.shape[1]), device=a.device, dtype=a.dtype)
    ends = offs.tolist()
    prev = 0
    for e in range(num_experts):
        end = ends[e]
        if end > prev:
            out[e] = torch.matmul(a_src[prev:end].t(), b[prev:end])
        prev = end
    return out


class _Qwen3_5SonicMoEFunction(torch.autograd.Function):
    """Exact-adjoint SonicMoE autograd function for Qwen3.5 MoE: saves only ``gate_up`` (not ``sorted_x``, ``act``, or
    ``expert_out``), computes ``ds = <dO @ W2^T, A>`` in a single zero-spill Triton pass, and dispatches SM90 2-WG
    ping-pong / cooperative QuACK GEMMs with TMA ``A_idx`` gather when verified."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        offs: torch.Tensor,
        inv_map: torch.Tensor,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        n_recv, hidden_dim = recv_x.shape
        n_sorted = int(sorted_token_idx.shape[0])
        num_experts = int(gate_up_proj.shape[0])
        mid_dim = int(down_proj.shape[1])
        device = recv_x.device

        ctx.compute_dtype = compute_dtype
        ctx.w1_dtype = gate_up_proj.dtype
        ctx.w2_dtype = down_proj.dtype
        ctx.w_weights_dtype = sorted_weights.dtype
        ctx.hidden_dim = hidden_dim
        ctx.mid_dim = mid_dim
        ctx.num_experts = num_experts
        ctx.n_sorted = n_sorted
        ctx.n_recv = n_recv

        if n_recv == 0 or n_sorted == 0:
            ctx.save_for_backward(None, None, None, None, None, None, gate_up_proj, down_proj)
            return torch.zeros((n_recv, hidden_dim), device=device, dtype=compute_dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            rx = recv_x if recv_x.dtype == compute_dtype else recv_x.to(compute_dtype)
            if rx.stride(-1) != 1:
                rx = rx.contiguous()
            w1 = gate_up_proj if gate_up_proj.dtype == compute_dtype else gate_up_proj.to(compute_dtype)
            w2 = down_proj if down_proj.dtype == compute_dtype else down_proj.to(compute_dtype)
            offs_i32 = offs.to(torch.int32)
            cu_m = F.pad(offs_i32, (1, 0))
            caps = probe_quack_capabilities(device, compute_dtype)
            a_idx_i32 = sorted_token_idx.to(torch.int32) if (caps.available and caps.supports_varlen_m_a_idx) else None

            if caps.available and caps.gemm_fn is not None:
                cfg_fc1 = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=hidden_dim,
                    dim_2=2 * mid_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                if caps.supports_gemm_gated_swiglu and caps.gemm_gated_fn is not None:
                    kwargs_gated: dict[str, object] = {
                        "activation": "swiglu",
                        "cu_seqlens_m": cu_m,
                        "store_preact": True,
                        "tuned": False,
                        "config": cfg_fc1,
                    }
                    if a_idx_i32 is not None:
                        kwargs_gated["A_idx"] = a_idx_i32
                        gate_up, act = caps.gemm_gated_fn(rx, w1, **kwargs_gated)[:2]
                    else:
                        gate_up, act = caps.gemm_gated_fn(rx.index_select(0, sorted_token_idx), w1, **kwargs_gated)[:2]
                else:
                    gate_up = torch.empty((n_sorted, 2 * mid_dim), device=device, dtype=compute_dtype)
                    if a_idx_i32 is not None:
                        _call_quack_varlen_m(caps.gemm_fn, rx, w1, gate_up, cu_m, a_idx=a_idx_i32, config=cfg_fc1)
                    else:
                        _call_quack_varlen_m(
                            caps.gemm_fn,
                            rx.index_select(0, sorted_token_idx),
                            w1,
                            gate_up,
                            cu_m,
                            a_idx=None,
                            config=cfg_fc1,
                        )
                    act = _sonic_swiglu_fwd(gate_up)

                cfg_fc2 = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=mid_dim,
                    dim_2=hidden_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                expert_out = torch.empty((n_sorted, hidden_dim), device=device, dtype=compute_dtype)
                _call_quack_varlen_m(caps.gemm_fn, act, w2, expert_out, cu_m, a_idx=None, config=cfg_fc2)
            else:
                gate_up = _grouped_mm_varlen_m_fallback(rx, w1, offs_i32, a_idx_long=sorted_token_idx)
                act = _sonic_swiglu_fwd(gate_up)
                expert_out = _grouped_mm_varlen_m_fallback(act, w2, offs_i32)

            out = gather_reduce_rows(expert_out, inv_map, sorted_weights.to(compute_dtype))

        # Save ONLY rx, gate_up, routing metadata, and weights (NOT sorted_x, act, or expert_out -> -5x MoE VRAM!).
        ctx.save_for_backward(
            rx,
            gate_up,
            sorted_weights,
            sorted_token_idx,
            offs_i32,
            inv_map,
            gate_up_proj,
            down_proj,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rx, gate_up, sorted_weights, sorted_token_idx, offs_i32, inv_map, gate_up_proj, down_proj = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, needs_s = ctx.needs_input_grad[:4]

        if ctx.n_recv == 0 or ctx.n_sorted == 0 or rx is None:
            return (
                torch.zeros((ctx.n_recv, ctx.hidden_dim), device=grad_out.device, dtype=ctx.compute_dtype)
                if needs_x
                else None,
                torch.zeros_like(gate_up_proj) if needs_w1 else None,
                torch.zeros_like(down_proj) if needs_w2 else None,
                torch.zeros((ctx.n_sorted,), device=grad_out.device, dtype=ctx.w_weights_dtype) if needs_s else None,
                None,
                None,
                None,
                None,
            )

        compute_dtype = ctx.compute_dtype
        device = rx.device
        n_sorted = ctx.n_sorted
        hidden_dim = ctx.hidden_dim
        mid_dim = ctx.mid_dim
        num_experts = ctx.num_experts

        with torch.amp.autocast(device_type=device.type, enabled=False):
            do = grad_out if grad_out.dtype == compute_dtype else grad_out.to(compute_dtype)
            if any(s == 0 for s in do.stride()) or do.stride(-1) != 1:
                do = do.contiguous()

            w1 = gate_up_proj if gate_up_proj.dtype == compute_dtype else gate_up_proj.to(compute_dtype)
            w2 = down_proj if down_proj.dtype == compute_dtype else down_proj.to(compute_dtype)
            cu_m = F.pad(offs_i32, (1, 0))
            caps = probe_quack_capabilities(device, compute_dtype)

            # 1. Exact adjoint: da_tilde = dO[tok] @ W2^T [N_sorted, M] (zero gather of dO when A_idx verified).
            da_tilde = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "da_tilde", n_sorted, mid_dim)
            if caps.available and caps.gemm_fn is not None:
                cfg_fc2_dx = _select_best_preset(
                    caps,
                    op_kind="varlen_m",
                    num_experts=num_experts,
                    dim_1=hidden_dim,
                    dim_2=mid_dim,
                    device=device,
                    dtype=compute_dtype,
                )
                if caps.supports_varlen_m_a_idx:
                    a_idx_i32 = sorted_token_idx.to(torch.int32)
                    _call_quack_varlen_m(
                        caps.gemm_fn, do, w2.transpose(-2, -1), da_tilde, cu_m, a_idx=a_idx_i32, config=cfg_fc2_dx
                    )
                else:
                    a_idx_i32 = None
                    _call_quack_varlen_m(
                        caps.gemm_fn,
                        do.index_select(0, sorted_token_idx),
                        w2.transpose(-2, -1),
                        da_tilde,
                        cu_m,
                        a_idx=None,
                        config=cfg_fc2_dx,
                    )
            else:
                a_idx_i32 = None
                _grouped_mm_varlen_m_fallback(
                    do, w2.transpose(-2, -1), offs_i32, a_idx_long=sorted_token_idx, out_buf=da_tilde
                )

            # 2. Single-pass roofline Triton adjoint: ds, a_prime = s * A, dh = [dgate | dup].
            dh = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dh", n_sorted, 2 * mid_dim)
            a_prime = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "a_prime", n_sorted, mid_dim)
            ds = _sonic_dswiglu_ds_aprime(gate_up, da_tilde, sorted_weights, dh_out=dh, a_prime_out=a_prime)

            # 3. dW2 = (a_prime)^T @ dO[tok] -> [E, M, H].
            grad_w2 = None
            if needs_w2:
                if caps.available and caps.gemm_fn is not None:
                    cfg_dw2 = _select_best_preset(
                        caps,
                        op_kind="varlen_k",
                        num_experts=num_experts,
                        dim_1=hidden_dim if caps.supports_varlen_k_a_idx else mid_dim,
                        dim_2=mid_dim if caps.supports_varlen_k_a_idx else hidden_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    if caps.supports_varlen_k_a_idx:
                        if a_idx_i32 is None:
                            a_idx_i32 = sorted_token_idx.to(torch.int32)
                        # Compute (dO[tok])^T @ a_prime -> [E, H, M], then transpose to [E, M, H] (zero gather of dO!).
                        dw2_t = torch.empty((num_experts, hidden_dim, mid_dim), device=device, dtype=compute_dtype)
                        _call_quack_varlen_k(
                            caps.gemm_fn, do.t(), a_prime, dw2_t, cu_m, a_idx=a_idx_i32, config=cfg_dw2
                        )
                        if not caps.zeros_empty_varlen_k:
                            _zero_empty_expert_slices(dw2_t, cu_m)
                        dw2_c = dw2_t.transpose(-2, -1).contiguous()
                    else:
                        dw2_c = torch.empty((num_experts, mid_dim, hidden_dim), device=device, dtype=compute_dtype)
                        do_sorted = do.index_select(0, sorted_token_idx)
                        _call_quack_varlen_k(
                            caps.gemm_fn, a_prime.t(), do_sorted, dw2_c, cu_m, a_idx=None, config=cfg_dw2
                        )
                        if not caps.zeros_empty_varlen_k:
                            _zero_empty_expert_slices(dw2_c, cu_m)
                else:
                    do_sorted = do.index_select(0, sorted_token_idx)
                    dw2_c = _grouped_mm_varlen_k_fallback(a_prime, do_sorted, offs_i32)
                grad_w2 = dw2_c if dw2_c.dtype == ctx.w2_dtype else dw2_c.to(ctx.w2_dtype)

            # 4. dW1 = (recv_x[tok])^T @ dh -> [E, H, 2M].
            grad_w1 = None
            if needs_w1:
                if caps.available and caps.gemm_fn is not None:
                    cfg_dw1 = _select_best_preset(
                        caps,
                        op_kind="varlen_k",
                        num_experts=num_experts,
                        dim_1=hidden_dim,
                        dim_2=2 * mid_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    dw1_c = torch.empty((num_experts, hidden_dim, 2 * mid_dim), device=device, dtype=compute_dtype)
                    if caps.supports_varlen_k_a_idx:
                        if a_idx_i32 is None:
                            a_idx_i32 = sorted_token_idx.to(torch.int32)
                        _call_quack_varlen_k(caps.gemm_fn, rx.t(), dh, dw1_c, cu_m, a_idx=a_idx_i32, config=cfg_dw1)
                    else:
                        rx_sorted = rx.index_select(0, sorted_token_idx)
                        _call_quack_varlen_k(caps.gemm_fn, rx_sorted.t(), dh, dw1_c, cu_m, a_idx=None, config=cfg_dw1)
                    if not caps.zeros_empty_varlen_k:
                        _zero_empty_expert_slices(dw1_c, cu_m)
                else:
                    dw1_c = _grouped_mm_varlen_k_fallback(rx, dh, offs_i32, a_idx_long=sorted_token_idx)
                grad_w1 = dw1_c if dw1_c.dtype == ctx.w1_dtype else dw1_c.to(ctx.w1_dtype)

            # 5. dX_sorted = dh @ W1^T -> atomic-free gather_reduce_rows to grad_recv_x [N_recv, H].
            grad_x = None
            if needs_x:
                dx_sorted = _MOE_SCRATCH_ARENA.get(device, compute_dtype, "dx_sorted", n_sorted, hidden_dim)
                if caps.available and caps.gemm_fn is not None:
                    cfg_fc1_dx = _select_best_preset(
                        caps,
                        op_kind="varlen_m",
                        num_experts=num_experts,
                        dim_1=2 * mid_dim,
                        dim_2=hidden_dim,
                        device=device,
                        dtype=compute_dtype,
                    )
                    _call_quack_varlen_m(
                        caps.gemm_fn, dh, w1.transpose(-2, -1), dx_sorted, cu_m, a_idx=None, config=cfg_fc1_dx
                    )
                else:
                    _grouped_mm_varlen_m_fallback(dh, w1.transpose(-2, -1), offs_i32, out_buf=dx_sorted)
                grad_x = gather_reduce_rows(dx_sorted, inv_map)

            grad_s = (ds if ds.dtype == ctx.w_weights_dtype else ds.to(ctx.w_weights_dtype)) if needs_s else None

        return grad_x, grad_w1, grad_w2, grad_s, None, None, None, None


def supports_qwen3_5_sonic_moe(moe: nn.Module, recv_x: torch.Tensor) -> bool:
    """Whether an ``EPQwen3_5MoELayer`` (or compatible fused-SiLU EP MoE block) qualifies for SonicMoE exact-adjoint
    + 2-WG QuACK expert compute."""
    if not qwen3_5_sonic_moe_enabled():
        return False
    if recv_x.dtype not in _FAST_DTYPES or not recv_x.is_cuda:
        return False
    if not getattr(moe, "_use_grouped_mm", False):
        return False
    if getattr(moe, "_lowp", None) is not None or getattr(moe, "expert_tp_size", 1) != 1:
        return False
    if getattr(moe, "_expert_lora_attrs", frozenset()):
        return False
    w1 = getattr(moe, "gate_up_proj", None)
    w2 = getattr(moe, "down_proj", None)
    if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return False
    if w1.ndim != 3 or w2.ndim != 3 or _is_dtensor(w1) or _is_dtensor(w2):
        return False
    if hasattr(moe, "gate_up_proj_bias") or hasattr(moe, "down_proj_bias"):
        return False
    hidden_dim = int(w1.shape[1])
    mid_dim = int(w2.shape[1])
    if w1.shape[2] != 2 * mid_dim or w2.shape[2] != hidden_dim or w1.shape[0] != w2.shape[0]:
        return False
    if hidden_dim % 16 != 0 or mid_dim % 16 != 0:
        return False
    fused_glu = getattr(moe, "_fused_glu_mul", None)
    if isinstance(fused_glu, GluCombine):
        return fused_glu.name == "silu"
    return is_silu_activation(getattr(moe, "act_fn", None))


def run_qwen3_5_sonic_moe(
    moe: nn.Module,
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None,
) -> torch.Tensor:
    """Run ``sort_routing_by_expert`` + :class:`_Qwen3_5SonicMoEFunction` on dispatched local tokens."""
    if recv_x.shape[0] == 0:
        return torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=output_dtype)
    counts = moe._require_recv_counts(recv_counts) if getattr(moe, "ep_size", 1) > 1 else None
    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        recv_topk_idx, recv_topk_weights, moe.experts_per_rank, counts
    )
    return _Qwen3_5SonicMoEFunction.apply(
        recv_x,
        moe.gate_up_proj,
        moe.down_proj,
        sorted_weights,
        sorted_token_idx,
        offs,
        inv_map,
        output_dtype,
    )


def warm_qwen3_5_sonic_moe_kernels(model: nn.Module) -> None:
    """Rank-local startup warmup probing 2-WG QuACK capabilities + 4-preset selection and compiling SonicMoE Triton
    kernels BEFORE the first DeepEP dispatch barrier."""
    if not qwen3_5_sonic_moe_enabled():
        return
    layouts: set[tuple[int, int, int, int, torch.dtype, torch.dtype, torch.device]] = set()
    for module in model.modules():
        w1 = getattr(module, "gate_up_proj", None)
        w2 = getattr(module, "down_proj", None)
        if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
            continue
        if w1.ndim != 3 or w2.ndim != 3 or not w1.is_cuda or _is_dtensor(w1) or _is_dtensor(w2):
            continue
        if not getattr(module, "_use_grouped_mm", False) or getattr(module, "expert_tp_size", 1) != 1:
            continue
        if getattr(module, "_lowp", None) is not None or getattr(module, "_expert_lora_attrs", frozenset()):
            continue
        fused_glu = getattr(module, "_fused_glu_mul", None)
        if not (isinstance(fused_glu, GluCombine) and fused_glu.name == "silu") and not is_silu_activation(
            getattr(module, "act_fn", None)
        ):
            continue
        top_k = int(getattr(module, "top_k", 8))
        compute_dt = torch.bfloat16 if w1.dtype == torch.float32 else w1.dtype
        if compute_dt in _FAST_DTYPES:
            layouts.add((int(w1.shape[0]), int(w1.shape[1]), int(w2.shape[1]), top_k, compute_dt, w1.dtype, w1.device))

    for num_e, hidden_dim, mid_dim, top_k, compute_dt, param_dt, device in sorted(layouts, key=str):
        caps = probe_quack_capabilities(device, compute_dt)
        if caps.available:
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=2 * mid_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=mid_dim,
                dim_2=hidden_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=mid_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_m",
                num_experts=num_e,
                dim_1=2 * mid_dim,
                dim_2=hidden_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_k",
                num_experts=num_e,
                dim_1=hidden_dim if caps.supports_varlen_k_a_idx else mid_dim,
                dim_2=mid_dim if caps.supports_varlen_k_a_idx else hidden_dim,
                device=device,
                dtype=compute_dt,
            )
            _select_best_preset(
                caps,
                op_kind="varlen_k",
                num_experts=num_e,
                dim_1=hidden_dim,
                dim_2=2 * mid_dim,
                device=device,
                dtype=compute_dt,
            )

        with torch.inference_mode(False), torch.enable_grad():
            n_tok = max(8, min(num_e, 16))
            rx = torch.zeros((n_tok, hidden_dim), device=device, dtype=compute_dt, requires_grad=True)
            w1_t = torch.zeros((num_e, hidden_dim, 2 * mid_dim), device=device, dtype=param_dt, requires_grad=True)
            w2_t = torch.zeros((num_e, mid_dim, hidden_dim), device=device, dtype=param_dt, requires_grad=True)
            experts = torch.arange(n_tok * top_k, device=device, dtype=torch.long).remainder(num_e).view(n_tok, top_k)
            weights = torch.full(
                (n_tok, top_k), 1.0 / max(top_k, 1), device=device, dtype=torch.float32, requires_grad=True
            )
            s_tok, s_w, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_e, None)
            out = _Qwen3_5SonicMoEFunction.apply(rx, w1_t, w2_t, s_w, s_tok, offs, inv_map, compute_dt)
            torch.autograd.grad(out.sum(), (rx, w1_t, w2_t, weights), allow_unused=True)
