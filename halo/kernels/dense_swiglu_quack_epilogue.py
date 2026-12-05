"""SM90 fused CuTeDSL QuACK epilogues for dense 2D SwiGLU MLP forward and adjoint backward.

Operates directly on standard PyTorch ``nn.Linear`` weight layouts (``gate_proj.weight [I, H]``,
``up_proj.weight [I, H]``, ``down_proj.weight [H, I]``) with zero weight repacking and full
FSDP2 / checkpoint / CUDA-graph compatibility:
  * Forward split-FC1 (``dense_fc1_gate_swiglu_mod`` / ``dense_fc1_gate_swiglu_nod_mod``):
    computes ``up = X @ W_up^T`` via cuBLAS, then runs ``gate = X @ W_gate^T`` fused with
    ``postact = silu(gate) * up`` consuming ``C = up`` in SM90 WGMMA epilogue registers.
    In no-grad / remat mode, ``dense_fc1_gate_swiglu_nod_mod`` writes only ``postact`` to ``D``
    (zero HBM write of ``gate``).
  * Activation VRAM reduction: ``postact`` (``[T, I]``) is NOT saved for backward; only
    ``(x, gate, up, w_gate, w_up, w_down)`` are saved.
  * Backward dX2 (``dense_dx2_dswiglu_full_mod`` / ``dense_dx2_dswiglu_noact_mod``):
    computes ``acc = dO @ W_down`` in FP32 WGMMA accumulators, reads ``C = gate`` and
    ``TileLoad("up") = up``, evaluates exact ``dSwiGLU(gate, up, acc)``, and emits
    ``D = dgate``, ``TileStore("dup") = dup``, and (when ``dW_down`` is needed)
    recomputed ``TileStore("postact") = silu(gate) * up`` in one persistent SM90 WGMMA pass
    (eliminating the ``d_act`` HBM round-trip and standalone Triton backward launch).

Controlled by ``HALO_DENSE_SWIGLU_QUACK_EVT`` (default enabled when QuACK is installed on SM90+).
Every compiled plan is fail-closed gated by:
  1. Multi-call distinct-buffer, 4x dynamic-M expansion, and strided-input parity checks against
     an FP32 reference.
  2. Live CUDA-event median-us micro-benchmarking against the cuBLAS + Triton baseline.
  3. CUDA-graph capture + replay verification (``torch.cuda.graph``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.runtime.ranks import is_global_main_process

try:
    from halo.kernels.fused_glu import GluCombine as _GluCombine

    _SILU_COMBINE: Any = _GluCombine.silu()
except Exception:  # pragma: no cover - CPU-only hosts without Triton
    def _silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up

    _SILU_COMBINE = _silu_mul_eager

logger = logging.getLogger(__name__)

_ENV_VAR = "HALO_DENSE_SWIGLU_QUACK_EVT"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

# Module-level availability flag and QuACK epilogue bindings. All @gemm_epilogue definitions MUST
# stay at module scope so QuACK's disk-cache module_locator resolves them deterministically.
_QUACK_EPI_AVAILABLE = False
_GemmConfig: Any = None
_run_gemm_epi_plan: Any = None

dense_fc1_gate_swiglu_mod: Any = None
dense_fc1_gate_swiglu_nod_mod: Any = None
dense_dx2_dswiglu_full_mod: Any = None
dense_dx2_dswiglu_noact_mod: Any = None

try:
    from quack.activation import sigmoid as _quack_sigmoid
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import F2 as _QuackF2
    from quack.epilogue.ops import TileLoad
    from quack.gemm_config import GemmConfig as _QuackGemmConfig
    from quack.gemm_runtime.host import run_gemm_epi_plan as _quack_run_gemm_epi_plan

    def _psigmoid(v: Any) -> Any:
        s = _quack_sigmoid(v)
        return _QuackF2(*s) if isinstance(s, tuple) else s

    @gemm_epilogue(outputs=("postact",))
    def dense_fc1_gate_swiglu_mod(acc, c):
        """Dense split-FC1 gate + SwiGLU consuming ``c = up``: writes ``D = gate`` and ``postact = silu(gate) * c``."""
        sig = _psigmoid(acc)
        return {"D": acc, "postact": acc * sig * c}

    @gemm_epilogue()
    def dense_fc1_gate_swiglu_nod_mod(acc, c):
        """Dense no-grad / remat split-FC1 gate + SwiGLU consuming ``c = up``: writes only ``D = silu(gate) * c``."""
        sig = _psigmoid(acc)
        return {"D": acc * sig * c}

    @gemm_epilogue(outputs=("dup", "postact"), ops={"up": TileLoad("up")})
    def dense_dx2_dswiglu_full_mod(acc, c, up):
        """Dense backward ``dO @ W_down`` + dSwiGLU + recomputed ``postact`` (when ``dW_down`` is needed)."""
        sig = _psigmoid(c)
        g_sig = c * sig
        out = g_sig * up
        dg = acc * up * (sig * (1.0 + c * (1.0 - sig)))
        du = acc * g_sig
        return {"D": dg, "dup": du, "postact": out}

    @gemm_epilogue(outputs=("dup",), ops={"up": TileLoad("up")})
    def dense_dx2_dswiglu_noact_mod(acc, c, up):
        """Dense backward ``dO @ W_down`` + dSwiGLU without writing ``postact`` (when ``W_down`` is frozen)."""
        sig = _psigmoid(c)
        g_sig = c * sig
        dg = acc * up * (sig * (1.0 + c * (1.0 - sig)))
        du = acc * g_sig
        return {"D": dg, "dup": du}

    _GemmConfig = _QuackGemmConfig
    _run_gemm_epi_plan = _quack_run_gemm_epi_plan
    _QUACK_EPI_AVAILABLE = True
except Exception:
    _QUACK_EPI_AVAILABLE = False


# SM90 2-warpgroup ping-pong tile candidates for dense 2D MLP GEMMs.
_SM90_DENSE_TILE_SPECS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("128x192_pp", 128, 192, 2, 1, True),
    ("128x192_1x2_pp", 128, 192, 1, 2, True),
    ("128x192_1x1_pp", 128, 192, 1, 1, True),
    ("128x128_pp", 128, 128, 2, 1, True),
    ("128x128_1x1_pp", 128, 128, 1, 1, True),
)


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and hasattr(tensor, "_local_tensor")


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _verify_cuda_graph_capture_ok(device: torch.device, fn: Any) -> bool:
    """Verify a compiled QuACK epilogue plan captures and replays cleanly under ``torch.cuda.graph``."""
    try:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        graph.replay()
        torch.cuda.synchronize(device)
        return True
    except Exception:
        return False


def dense_swiglu_quack_evt_enabled() -> bool:
    """Opt-out switch for SM90 dense SwiGLU QuACK epilogues (enabled by default when QuACK is installed)."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def supports_dense_swiglu_quack_evt(device: torch.device, dtype: torch.dtype) -> bool:
    """Return ``True`` when the runtime, device, and dtype support SM90 dense SwiGLU QuACK epilogues."""
    if not _QUACK_EPI_AVAILABLE or not dense_swiglu_quack_evt_enabled():
        return False
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return False
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability(device)[0] >= 9
    except Exception:
        return False


@dataclass(frozen=True)
class _ResolvedDenseEpiOp:
    """Cached compiled QuACK epilogue plan for a dense 2D SwiGLU operation."""

    mod: Any
    plan: Any
    config: Any
    config_name: str
    b_kn: bool
    median_us: float


@dataclass
class DenseSwiGLUQuackBundle:
    """Startup-verified and speed-gated SM90 QuACK epilogue plans for dense SwiGLU forward and backward."""

    fwd_gate_swiglu: _ResolvedDenseEpiOp | None = None
    fwd_gate_swiglu_nod: _ResolvedDenseEpiOp | None = None
    bwd_dx2_full: _ResolvedDenseEpiOp | None = None
    bwd_dx2_noact: _ResolvedDenseEpiOp | None = None
    summary: str = ""

    @property
    def any_active(self) -> bool:
        return any(
            op is not None
            for op in (self.fwd_gate_swiglu, self.fwd_gate_swiglu_nod, self.bwd_dx2_full, self.bwd_dx2_noact)
        )


_BUNDLE_CACHE: dict[tuple[Any, ...], DenseSwiGLUQuackBundle | None] = {}
_BUNDLE_LOGGED: set[tuple[Any, ...]] = set()


def clear_dense_swiglu_quack_cache() -> None:
    """Clear cached QuACK epilogue bundles (intended for unit tests)."""
    _BUNDLE_CACHE.clear()
    _BUNDLE_LOGGED.clear()


def _ensure_quack_2d_row_major(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D row-major operand for QuACK TVM-FFI (``stride(1) == 1``, 16-byte aligned row stride and base
    pointer) while preserving zero-copy views on valid strided slices."""
    if t.ndim != 2:
        t = t.reshape(-1, t.shape[-1])
    align_elems = max(1, 16 // max(1, t.element_size()))
    if (
        t.stride(1) != 1
        or t.stride(0) < t.shape[1]
        or t.stride(0) % align_elems != 0
        or (t.numel() > 0 and t.data_ptr() % 16 != 0)
    ):
        return t.contiguous()
    return t


def _check_parity(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, float, float]:
    """ULP-aware finite + relative/absolute parity check returning ``(ok, max_abs, max_rel)``."""
    got_f = got.float()
    ref_f = ref.float()
    if not bool(torch.isfinite(got_f).all().item()):
        return False, float("inf"), float("inf")
    diff = (got_f - ref_f).abs()
    tol = atol + rtol * ref_f.abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_rel = float((diff / ref_f.abs().clamp_min(1.0)).max().item()) if diff.numel() else 0.0
    ok = bool((diff <= tol).all().item())
    return ok, max_abs, max_rel


def _time_cuda_median_us(fn: Any, *, device: torch.device, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(iters):
        s_evt = torch.cuda.Event(enable_timing=True)
        e_evt = torch.cuda.Event(enable_timing=True)
        s_evt.record()
        fn()
        e_evt.record()
        torch.cuda.synchronize(device)
        times.append(s_evt.elapsed_time(e_evt) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def _ref_dense_gate_swiglu(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    up: torch.Tensor,
    *,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for ``gate = x @ w_gate.T`` and ``postact = silu(gate) * up``."""
    gate_f = x.float() @ w_gate.float().t()
    post_f = F.silu(gate_f) * up.float()
    return gate_f.to(target_dtype), post_f.to(target_dtype)


def _ref_dense_dx2_dswiglu(
    d_out: torch.Tensor,
    w_down: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for ``d_act = d_out @ w_down``, ``dSwiGLU(gate, up, d_act)``, and recomputed ``act``."""
    d_act = d_out.float() @ w_down.float()
    g = gate.float()
    u = up.float()
    sig = torch.sigmoid(g)
    g_sig = g * sig
    act = g_sig * u
    dg = d_act * u * (sig * (1.0 + g * (1.0 - sig)))
    du = d_act * g_sig
    return dg.to(target_dtype), du.to(target_dtype), act.to(target_dtype)


def _dswiglu_recompute_fallback(
    gate: torch.Tensor,
    up: torch.Tensor,
    d_act: torch.Tensor,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact FP32-math fallback computing ``(d_gate, d_up, optional recomputed act)`` without saving ``act``."""
    g = gate.float()
    u = up.float()
    da = d_act.float()
    sig = torch.sigmoid(g)
    g_sig = g * sig
    dg = (da * u * (sig * (1.0 + g * (1.0 - sig)))).to(gate.dtype)
    du = (da * g_sig).to(up.dtype)
    act = (g_sig * u).to(gate.dtype) if need_act else None
    return dg, du, act


def _build_and_probe_fwd_gate_op(
    *,
    emit_gate: bool,
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    intermediate: int,
    bench_tokens: int,
    skip_reasons: list[str],
) -> _ResolvedDenseEpiOp | None:
    """Probe dense 2D ``gate + SwiGLU`` SM90 epilogue across distinct buffers, 4x dynamic M, and strided inputs."""
    mod = dense_fc1_gate_swiglu_mod if emit_gate else dense_fc1_gate_swiglu_nod_mod
    if mod is None:
        skip_reasons.append("mod_unavailable")
        return None
    if (hidden * dtype.itemsize) % 16 != 0 or (intermediate * dtype.itemsize) % 16 != 0:
        skip_reasons.append(f"unaligned({hidden},{intermediate})")
        return None

    probe_h, probe_i = 128, 128
    gen = torch.Generator(device=device).manual_seed(307)
    specs = (
        (32, 144),
        (32, 128),
        (128, 144),
    )
    cases = []
    for rows, wire_h in specs:
        x_full = torch.randn((rows, wire_h), device=device, dtype=dtype, generator=gen) * 0.4
        x_in = x_full[:, :probe_h]
        w_g = torch.randn((probe_i, probe_h), device=device, dtype=dtype, generator=gen) * 0.3
        up_in = torch.randn((rows, probe_i), device=device, dtype=dtype, generator=gen) * 0.4
        cases.append((x_in, w_g, up_in))

    rtol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 8e-2 if dtype == torch.bfloat16 else 8e-3

    bench_x = torch.randn((bench_tokens, hidden), device=device, dtype=dtype) * 0.1
    bench_wg = torch.randn((intermediate, hidden), device=device, dtype=dtype) * 0.02
    bench_up = torch.randn((bench_tokens, intermediate), device=device, dtype=dtype) * 0.1
    bench_gate = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_post = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype)

    # Baseline: cuBLAS gate GEMM + standalone Triton fused_glu.
    def _run_base() -> None:
        torch.mm(bench_x, bench_wg.t(), out=bench_gate)
        _SILU_COMBINE(bench_gate, bench_up)

    base_us = _time_cuda_median_us(_run_base, device=device)

    best: _ResolvedDenseEpiOp | None = None
    # PyTorch nn.Linear weight is [N=I, K=H] row-major -> b_kn=False uses zero-copy weight directly.
    for b_kn in (False, True):
        found_for_b_kn = False
        for cfg_name, tm, tn, cm, cn, pp in _SM90_DENSE_TILE_SPECS:
            if cn > 1 and intermediate < cn * tn:
                continue
            try:
                cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
                x0, wg0, up0 = cases[0]
                b0 = wg0.t().contiguous() if b_kn else wg0
                d0 = torch.empty_like(up0)
                epi0: dict[str, Any] = {"postact": torch.empty_like(up0)} if emit_gate else {}
                probe_plan = mod.gemm(
                    x0,
                    b0,
                    d0,
                    up0,
                    epi_args=epi0,
                    tile_M=cfg.tile_m,
                    tile_N=cfg.tile_n,
                    cluster_M=cfg.cluster_m,
                    cluster_N=cfg.cluster_n,
                    pingpong=cfg.pingpong,
                    persistent=True,
                    is_dynamic_persistent=False,
                    max_swizzle_size=cfg.max_swizzle_size,
                    cu_seqlens_m=None,
                    A_idx=None,
                    b_kn=b_kn,
                    _launch=False,
                )

                parity_ok = True
                fail_reason = ""
                for case_idx, (x_in, w_g, up_in) in enumerate(cases):
                    b_in = w_g.t().contiguous() if b_kn else w_g
                    d_buf = torch.empty_like(up_in)
                    post_buf = torch.empty_like(up_in) if emit_gate else d_buf
                    epi_vals: dict[str, Any] = {"postact": post_buf} if emit_gate else {}
                    _run_gemm_epi_plan(
                        probe_plan,
                        x_in,
                        b_in,
                        d_buf,
                        up_in,
                        epi_vals,
                        cu_seqlens_m=None,
                        A_idx=None,
                    )
                    ref_gate, ref_post = _ref_dense_gate_swiglu(x_in, w_g, up_in, target_dtype=dtype)
                    post_ok, p_abs, p_rel = _check_parity(post_buf, ref_post, rtol=rtol, atol=atol)
                    if not post_ok:
                        parity_ok = False
                        fail_reason = f"case{case_idx} post=({p_abs:.3g},{p_rel:.3g})"
                        break
                    if emit_gate:
                        gate_ok, g_abs, g_rel = _check_parity(d_buf, ref_gate, rtol=rtol, atol=atol)
                        if not gate_ok:
                            parity_ok = False
                            fail_reason = f"case{case_idx} gate=({g_abs:.3g},{g_rel:.3g})"
                            break

                if not parity_ok:
                    skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {fail_reason}")
                    continue

                bench_b = bench_wg.t().contiguous() if b_kn else bench_wg
                live_epi: dict[str, Any] = {"postact": bench_post} if emit_gate else {}
                live_d = bench_gate if emit_gate else bench_post
                live_plan = mod.gemm(
                    bench_x,
                    bench_b,
                    live_d,
                    bench_up,
                    epi_args=live_epi,
                    tile_M=cfg.tile_m,
                    tile_N=cfg.tile_n,
                    cluster_M=cfg.cluster_m,
                    cluster_N=cfg.cluster_n,
                    pingpong=cfg.pingpong,
                    persistent=True,
                    is_dynamic_persistent=False,
                    max_swizzle_size=cfg.max_swizzle_size,
                    cu_seqlens_m=None,
                    A_idx=None,
                    b_kn=b_kn,
                    _launch=False,
                )

                def _run_bench(_plan=live_plan, _b=bench_b, _d=live_d, _epi=live_epi) -> None:
                    _run_gemm_epi_plan(
                        _plan,
                        bench_x,
                        _b,
                        _d,
                        bench_up,
                        _epi,
                        cu_seqlens_m=None,
                        A_idx=None,
                    )

                med_us = _time_cuda_median_us(_run_bench, device=device)
                if not _verify_cuda_graph_capture_ok(device, _run_bench):
                    skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): graph_fail")
                    continue

                cand = _ResolvedDenseEpiOp(
                    mod=mod,
                    plan=live_plan,
                    config=cfg,
                    config_name=cfg_name,
                    b_kn=b_kn,
                    median_us=med_us,
                )
                found_for_b_kn = True
                if best is None or cand.median_us < best.median_us:
                    best = cand
            except Exception as exc:
                skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {type(exc).__name__}: {exc}")
                continue
        if found_for_b_kn:
            break

    if best is not None and best.median_us >= base_us:
        skip_reasons.append(f"slower({best.median_us:.0f}us>=base:{base_us:.0f}us)")
        return None
    return best


def _build_and_probe_bwd_dx2_op(
    *,
    need_act: bool,
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    intermediate: int,
    bench_tokens: int,
    skip_reasons: list[str],
) -> _ResolvedDenseEpiOp | None:
    """Probe dense 2D ``dO @ W_down + dSwiGLU (+ optional recomputed act)`` SM90 epilogue."""
    mod = dense_dx2_dswiglu_full_mod if need_act else dense_dx2_dswiglu_noact_mod
    if mod is None:
        skip_reasons.append("mod_unavailable")
        return None
    if (hidden * dtype.itemsize) % 16 != 0 or (intermediate * dtype.itemsize) % 16 != 0:
        skip_reasons.append(f"unaligned({hidden},{intermediate})")
        return None

    probe_h, probe_i = 128, 128
    gen = torch.Generator(device=device).manual_seed(409)
    specs = (
        (32, 144),
        (32, 128),
        (128, 144),
    )
    cases = []
    for rows, wire_h in specs:
        do_full = torch.randn((rows, wire_h), device=device, dtype=dtype, generator=gen) * 0.4
        do_in = do_full[:, :probe_h]
        w_down = torch.randn((probe_h, probe_i), device=device, dtype=dtype, generator=gen) * 0.3
        gate_in = torch.randn((rows, probe_i), device=device, dtype=dtype, generator=gen) * 1.5
        up_in = torch.randn((rows, probe_i), device=device, dtype=dtype, generator=gen) * 1.5
        cases.append((do_in, w_down, gate_in, up_in))

    rtol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 8e-2 if dtype == torch.bfloat16 else 8e-3

    bench_do = torch.randn((bench_tokens, hidden), device=device, dtype=dtype) * 0.1
    bench_wd = torch.randn((hidden, intermediate), device=device, dtype=dtype) * 0.02
    bench_gate = torch.randn((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_up = torch.randn((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_dact = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_dg = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_du = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype)
    bench_act = torch.empty((bench_tokens, intermediate), device=device, dtype=dtype) if need_act else None

    # Baseline: cuBLAS d_act = dO @ W_down + Triton dSwiGLU (or recompute fallback).
    def _run_base() -> None:
        torch.mm(bench_do, bench_wd, out=bench_dact)
        _dswiglu_recompute_fallback(bench_gate, bench_up, bench_dact, need_act=need_act)

    base_us = _time_cuda_median_us(_run_base, device=device)

    best: _ResolvedDenseEpiOp | None = None
    # W_down is [K=H, N=I] row-major -> b_kn=True uses zero-copy weight directly.
    for b_kn in (True, False):
        found_for_b_kn = False
        for cfg_name, tm, tn, cm, cn, pp in _SM90_DENSE_TILE_SPECS:
            if cn > 1 and intermediate < cn * tn:
                continue
            try:
                cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
                do0, wd0, g0, u0 = cases[0]
                b0 = wd0 if b_kn else wd0.t().contiguous()
                dg0 = torch.empty_like(g0)
                du0 = torch.empty_like(u0)
                epi0: dict[str, Any] = {"up": u0, "dup": du0}
                if need_act:
                    epi0["postact"] = torch.empty_like(g0)
                probe_plan = mod.gemm(
                    do0,
                    b0,
                    dg0,
                    g0,
                    epi_args=epi0,
                    tile_M=cfg.tile_m,
                    tile_N=cfg.tile_n,
                    cluster_M=cfg.cluster_m,
                    cluster_N=cfg.cluster_n,
                    pingpong=cfg.pingpong,
                    persistent=True,
                    is_dynamic_persistent=False,
                    max_swizzle_size=cfg.max_swizzle_size,
                    cu_seqlens_m=None,
                    A_idx=None,
                    b_kn=b_kn,
                    _launch=False,
                )

                parity_ok = True
                fail_reason = ""
                for case_idx, (do_in, wd_in, g_in, u_in) in enumerate(cases):
                    b_in = wd_in if b_kn else wd_in.t().contiguous()
                    dg_buf = torch.empty_like(g_in)
                    du_buf = torch.empty_like(u_in)
                    act_buf = torch.empty_like(g_in) if need_act else None
                    epi_vals: dict[str, Any] = {"up": u_in, "dup": du_buf}
                    if need_act and act_buf is not None:
                        epi_vals["postact"] = act_buf
                    _run_gemm_epi_plan(
                        probe_plan,
                        do_in,
                        b_in,
                        dg_buf,
                        g_in,
                        epi_vals,
                        cu_seqlens_m=None,
                        A_idx=None,
                    )
                    ref_dg, ref_du, ref_act = _ref_dense_dx2_dswiglu(do_in, wd_in, g_in, u_in, target_dtype=dtype)
                    dg_ok, dg_abs, dg_rel = _check_parity(dg_buf, ref_dg, rtol=rtol, atol=atol)
                    du_ok, du_abs, du_rel = _check_parity(du_buf, ref_du, rtol=rtol, atol=atol)
                    act_ok, act_abs, act_rel = (
                        _check_parity(act_buf, ref_act, rtol=rtol, atol=atol)
                        if (need_act and act_buf is not None)
                        else (True, 0.0, 0.0)
                    )
                    if not (dg_ok and du_ok and act_ok):
                        parity_ok = False
                        fail_reason = (
                            f"case{case_idx} dg=({dg_abs:.3g},{dg_rel:.3g}) "
                            f"du=({du_abs:.3g},{du_rel:.3g}) act=({act_abs:.3g},{act_rel:.3g})"
                        )
                        break

                if not parity_ok:
                    skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {fail_reason}")
                    continue

                bench_b = bench_wd if b_kn else bench_wd.t().contiguous()
                live_epi: dict[str, Any] = {"up": bench_up, "dup": bench_du}
                if need_act and bench_act is not None:
                    live_epi["postact"] = bench_act
                live_plan = mod.gemm(
                    bench_do,
                    bench_b,
                    bench_dg,
                    bench_gate,
                    epi_args=live_epi,
                    tile_M=cfg.tile_m,
                    tile_N=cfg.tile_n,
                    cluster_M=cfg.cluster_m,
                    cluster_N=cfg.cluster_n,
                    pingpong=cfg.pingpong,
                    persistent=True,
                    is_dynamic_persistent=False,
                    max_swizzle_size=cfg.max_swizzle_size,
                    cu_seqlens_m=None,
                    A_idx=None,
                    b_kn=b_kn,
                    _launch=False,
                )

                def _run_bench(_plan=live_plan, _b=bench_b, _epi=live_epi) -> None:
                    _run_gemm_epi_plan(
                        _plan,
                        bench_do,
                        _b,
                        bench_dg,
                        bench_gate,
                        _epi,
                        cu_seqlens_m=None,
                        A_idx=None,
                    )

                med_us = _time_cuda_median_us(_run_bench, device=device)
                if not _verify_cuda_graph_capture_ok(device, _run_bench):
                    skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): graph_fail")
                    continue

                cand = _ResolvedDenseEpiOp(
                    mod=mod,
                    plan=live_plan,
                    config=cfg,
                    config_name=cfg_name,
                    b_kn=b_kn,
                    median_us=med_us,
                )
                found_for_b_kn = True
                if best is None or cand.median_us < best.median_us:
                    best = cand
            except Exception as exc:
                skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {type(exc).__name__}: {exc}")
                continue
        if found_for_b_kn:
            break

    if best is not None and best.median_us >= base_us:
        skip_reasons.append(f"slower({best.median_us:.0f}us>=base:{base_us:.0f}us)")
        return None
    return best


def get_dense_swiglu_quack_bundle(
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    intermediate: int,
    *,
    bench_tokens: int = 4096,
) -> DenseSwiGLUQuackBundle | None:
    """Resolve and cache startup-verified SM90 dense SwiGLU QuACK epilogue plans for ``(hidden, intermediate)``."""
    if not supports_dense_swiglu_quack_evt(device, dtype):
        return None
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    key = (dev_idx, dtype, int(hidden), int(intermediate))
    if key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[key]
    if _is_cuda_graph_capturing():
        return None

    fwd_reasons: list[str] = []
    fwd_nod_reasons: list[str] = []
    bwd_full_reasons: list[str] = []
    bwd_noact_reasons: list[str] = []

    fwd_gate_swiglu = _build_and_probe_fwd_gate_op(
        emit_gate=True,
        device=device,
        dtype=dtype,
        hidden=hidden,
        intermediate=intermediate,
        bench_tokens=bench_tokens,
        skip_reasons=fwd_reasons,
    )
    fwd_gate_swiglu_nod = _build_and_probe_fwd_gate_op(
        emit_gate=False,
        device=device,
        dtype=dtype,
        hidden=hidden,
        intermediate=intermediate,
        bench_tokens=bench_tokens,
        skip_reasons=fwd_nod_reasons,
    )
    bwd_dx2_full = _build_and_probe_bwd_dx2_op(
        need_act=True,
        device=device,
        dtype=dtype,
        hidden=hidden,
        intermediate=intermediate,
        bench_tokens=bench_tokens,
        skip_reasons=bwd_full_reasons,
    )
    bwd_dx2_noact = _build_and_probe_bwd_dx2_op(
        need_act=False,
        device=device,
        dtype=dtype,
        hidden=hidden,
        intermediate=intermediate,
        bench_tokens=bench_tokens,
        skip_reasons=bwd_noact_reasons,
    )

    def _fmt(op: _ResolvedDenseEpiOp | None, reasons: list[str]) -> str:
        if op is not None:
            return f"{op.config_name}(b_kn={op.b_kn},{op.median_us:.0f}us)"
        return f"off({'; '.join(reasons[:2]) or 'skipped'})"

    summary = (
        f"fwd={_fmt(fwd_gate_swiglu, fwd_reasons)} | "
        f"fwd_nod={_fmt(fwd_gate_swiglu_nod, fwd_nod_reasons)} | "
        f"bwd_full={_fmt(bwd_dx2_full, bwd_full_reasons)} | "
        f"bwd_noact={_fmt(bwd_dx2_noact, bwd_noact_reasons)}"
    )
    bundle = DenseSwiGLUQuackBundle(
        fwd_gate_swiglu=fwd_gate_swiglu,
        fwd_gate_swiglu_nod=fwd_gate_swiglu_nod,
        bwd_dx2_full=bwd_dx2_full,
        bwd_dx2_noact=bwd_dx2_noact,
        summary=summary,
    )
    if not bundle.any_active:
        _BUNDLE_CACHE[key] = None
        if key not in _BUNDLE_LOGGED and is_global_main_process():
            _BUNDLE_LOGGED.add(key)
            logger.info(
                "Dense SwiGLU QuACK EVT inactive on %s (H=%d, I=%d): %s",
                dtype,
                hidden,
                intermediate,
                summary,
            )
        return None
    _BUNDLE_CACHE[key] = bundle
    if key not in _BUNDLE_LOGGED and is_global_main_process():
        _BUNDLE_LOGGED.add(key)
        logger.info(
            "Dense SwiGLU QuACK EVT active on %s (H=%d, I=%d): %s",
            dtype,
            hidden,
            intermediate,
            summary,
        )
    return bundle


def run_dense_fc1_gate_swiglu(
    op: _ResolvedDenseEpiOp,
    x_2d: torch.Tensor,
    w_gate: torch.Tensor,
    up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused SM90 ``gate = x_2d @ w_gate.T`` and ``act = silu(gate) * up``."""
    a_mat = _ensure_quack_2d_row_major(x_2d)
    c_mat = _ensure_quack_2d_row_major(up)
    b_mat = _ensure_quack_2d_row_major(w_gate.t().contiguous() if op.b_kn else w_gate)
    gate = torch.empty_like(c_mat)
    postact = torch.empty_like(c_mat)
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        gate,
        c_mat,
        {"postact": postact},
        cu_seqlens_m=None,
        A_idx=None,
    )
    return gate, postact


def run_dense_fc1_gate_swiglu_nod(
    op: _ResolvedDenseEpiOp,
    x_2d: torch.Tensor,
    w_gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """Execute fused SM90 no-grad ``act = silu(x_2d @ w_gate.T) * up`` without writing ``gate``."""
    a_mat = _ensure_quack_2d_row_major(x_2d)
    c_mat = _ensure_quack_2d_row_major(up)
    b_mat = _ensure_quack_2d_row_major(w_gate.t().contiguous() if op.b_kn else w_gate)
    postact = torch.empty_like(c_mat)
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        postact,
        c_mat,
        {},
        cu_seqlens_m=None,
        A_idx=None,
    )
    return postact


def run_dense_dx2_dswiglu(
    op: _ResolvedDenseEpiOp,
    d_out_2d: torch.Tensor,
    w_down: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Execute fused SM90 ``d_out_2d @ w_down`` + ``dSwiGLU`` (+ optional recomputed ``act``)."""
    a_mat = _ensure_quack_2d_row_major(d_out_2d)
    b_mat = _ensure_quack_2d_row_major(w_down if op.b_kn else w_down.t().contiguous())
    gate_c = _ensure_quack_2d_row_major(gate)
    up_c = _ensure_quack_2d_row_major(up)
    d_gate = torch.empty_like(gate_c)
    d_up = torch.empty_like(up_c)
    act = torch.empty_like(gate_c) if need_act else None
    epi_vals: dict[str, Any] = {"up": up_c, "dup": d_up}
    if need_act and act is not None:
        epi_vals["postact"] = act
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        d_gate,
        gate_c,
        epi_vals,
        cu_seqlens_m=None,
        A_idx=None,
    )
    return d_gate, d_up, act


class _FusedDenseSwiGLUMLPFunction(torch.autograd.Function):
    """Dense SwiGLU MLP autograd function dropping ``act [T, I]`` from saved tensors and using verified
    SM90 QuACK epilogues for split-FC1 forward and ``dX2 + dSwiGLU + act`` backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        bundle: DenseSwiGLUQuackBundle | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        x_dtype = x.dtype
        wg_dtype = w_gate.dtype
        wu_dtype = w_up.dtype
        wd_dtype = w_down.dtype

        x_2d = x.reshape(-1, x.shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        compute_dtype = x_2d.dtype

        wg_c = w_gate if (w_gate.dtype == compute_dtype and w_gate.is_contiguous()) else w_gate.to(compute_dtype).contiguous()
        wu_c = w_up if (w_up.dtype == compute_dtype and w_up.is_contiguous()) else w_up.to(compute_dtype).contiguous()
        wd_c = w_down if (w_down.dtype == compute_dtype and w_down.is_contiguous()) else w_down.to(compute_dtype).contiguous()

        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out_2d = torch.empty((0, wd_c.shape[0]), device=x_2d.device, dtype=x_dtype)
            ctx.save_for_backward(x_2d, x_2d.new_empty((0, wg_c.shape[0])), x_2d.new_empty((0, wu_c.shape[0])), wg_c, wu_c, wd_c)
            ctx.orig_shape = orig_shape
            ctx.dtypes = (x_dtype, wg_dtype, wu_dtype, wd_dtype)
            ctx.bundle = bundle
            return out_2d.view(*orig_shape[:-1], wd_c.shape[0])

        up = torch.mm(x_2d, wu_c.t())
        need_save = any(ctx.needs_input_grad[:4])

        if need_save:
            if bundle is not None and bundle.fwd_gate_swiglu is not None:
                gate, act = run_dense_fc1_gate_swiglu(bundle.fwd_gate_swiglu, x_2d, wg_c, up)
            else:
                gate = torch.mm(x_2d, wg_c.t())
                act = _SILU_COMBINE(gate, up)
            out_2d = torch.mm(act, wd_c.t())
            # Drop ``act [T, I]`` from saved tensors (recomputed in backward WGMMA epilogue).
            ctx.save_for_backward(x_2d, gate, up, wg_c, wu_c, wd_c)
            ctx.orig_shape = orig_shape
            ctx.dtypes = (x_dtype, wg_dtype, wu_dtype, wd_dtype)
            ctx.bundle = bundle
        else:
            if bundle is not None and bundle.fwd_gate_swiglu_nod is not None:
                act = run_dense_fc1_gate_swiglu_nod(bundle.fwd_gate_swiglu_nod, x_2d, wg_c, up)
            else:
                gate = torch.mm(x_2d, wg_c.t())
                act = _SILU_COMBINE(gate, up)
            out_2d = torch.mm(act, wd_c.t())

        return out_2d.view(*orig_shape[:-1], wd_c.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        x_2d, gate, up, wg_c, wu_c, wd_c = ctx.saved_tensors
        needs_x, needs_wg, needs_wu, needs_wd = ctx.needs_input_grad[:4]
        x_dtype, wg_dtype, wu_dtype, wd_dtype = ctx.dtypes
        bundle: DenseSwiGLUQuackBundle | None = ctx.bundle

        if grad_out is None or not (needs_x or needs_wg or needs_wu or needs_wd):
            return None, None, None, None, None

        n_rows = x_2d.shape[0]
        if n_rows == 0:
            return (
                torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_dtype) if needs_x else None,
                torch.zeros_like(wg_c, dtype=wg_dtype) if needs_wg else None,
                torch.zeros_like(wu_c, dtype=wu_dtype) if needs_wu else None,
                torch.zeros_like(wd_c, dtype=wd_dtype) if needs_wd else None,
                None,
            )

        compute_dtype = x_2d.dtype
        d_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if d_out_2d.dtype != compute_dtype or not d_out_2d.is_contiguous():
            d_out_2d = d_out_2d.to(compute_dtype).contiguous()

        if needs_wd and bundle is not None and bundle.bwd_dx2_full is not None:
            d_gate, d_up, act = run_dense_dx2_dswiglu(bundle.bwd_dx2_full, d_out_2d, wd_c, gate, up, need_act=True)
        elif not needs_wd and bundle is not None and bundle.bwd_dx2_noact is not None:
            d_gate, d_up, act = run_dense_dx2_dswiglu(bundle.bwd_dx2_noact, d_out_2d, wd_c, gate, up, need_act=False)
        else:
            d_act = torch.mm(d_out_2d, wd_c)
            d_gate, d_up, act = _dswiglu_recompute_fallback(gate, up, d_act, need_act=needs_wd)

        d_w_down: torch.Tensor | None = None
        if needs_wd and act is not None:
            d_wd_c = torch.mm(d_out_2d.t(), act)
            d_w_down = d_wd_c if d_wd_c.dtype == wd_dtype else d_wd_c.to(wd_dtype)

        d_x: torch.Tensor | None = None
        if needs_x:
            d_x_2d = torch.mm(d_gate, wg_c)
            torch.addmm(d_x_2d, d_up, wu_c, beta=1.0, alpha=1.0, out=d_x_2d)
            d_x = (d_x_2d if d_x_2d.dtype == x_dtype else d_x_2d.to(x_dtype)).view(ctx.orig_shape)

        d_w_gate: torch.Tensor | None = None
        if needs_wg:
            d_wg_c = torch.mm(d_gate.t(), x_2d)
            d_w_gate = d_wg_c if d_wg_c.dtype == wg_dtype else d_wg_c.to(wg_dtype)

        d_w_up: torch.Tensor | None = None
        if needs_wu:
            d_wu_c = torch.mm(d_up.t(), x_2d)
            d_w_up = d_wu_c if d_wu_c.dtype == wu_dtype else d_wu_c.to(wu_dtype)

        return d_x, d_w_gate, d_w_up, d_w_down, None


def fused_dense_swiglu_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    bundle: DenseSwiGLUQuackBundle | None = None,
) -> torch.Tensor:
    """Run dense SwiGLU MLP through :class:`_FusedDenseSwiGLUMLPFunction` (dropping saved ``act [T, I]``)."""
    return _FusedDenseSwiGLUMLPFunction.apply(x, w_gate, w_up, w_down, bundle)


def try_fused_dense_swiglu_mlp(
    gate_proj: nn.Module,
    up_proj: nn.Module,
    down_proj: nn.Module,
    x: torch.Tensor,
) -> torch.Tensor | None:
    """Attempt SM90 QuACK EVT dense SwiGLU MLP dispatch for plain bias-free ``nn.Linear`` triples.

    Returns ``None`` (fail-closed) when any module is not a plain bias-free ``nn.Linear``, has hooks
    or DTensor weights, is off SM90+ CUDA, uses an unsupported dtype/alignment, or when no verified
    QuACK epilogue plan is active for the shape.
    """
    if (
        not x.is_cuda
        or x.device.type != "cuda"
        or x.ndim < 2
        or _is_dtensor(x)
        or x.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    if not supports_dense_swiglu_quack_evt(x.device, x.dtype):
        return None
    # Below 8192 tokens, cuBLAS + PDL beats 128x192 pingpong wave occupancy; at >=8192 tokens
    # QuACK EVT wins both throughput (+4.0% at 4k x 6) and activation memory (-33.5 GiB).
    min_tokens = int(os.environ.get("HALO_DENSE_SWIGLU_QUACK_MIN_TOKENS", "8192"))
    if x.numel() // int(x.shape[-1]) < min_tokens:
        return None

    for mod in (gate_proj, up_proj, down_proj):
        if type(mod) is not nn.Linear or "forward" in mod.__dict__ or _has_module_hooks(mod):
            return None
        if mod.bias is not None:
            return None

    w_gate = gate_proj.weight
    w_up = up_proj.weight
    w_down = down_proj.weight
    if (
        _is_dtensor(w_gate)
        or _is_dtensor(w_up)
        or _is_dtensor(w_down)
        or w_gate.device != x.device
        or w_up.device != x.device
        or w_down.device != x.device
    ):
        return None

    hidden = int(x.shape[-1])
    if w_gate.ndim != 2 or w_up.ndim != 2 or w_down.ndim != 2:
        return None
    intermediate = int(w_gate.shape[0])
    if (
        int(w_gate.shape[1]) != hidden
        or int(w_up.shape[0]) != intermediate
        or int(w_up.shape[1]) != hidden
        or int(w_down.shape[0]) != hidden
        or int(w_down.shape[1]) != intermediate
    ):
        return None

    if w_gate.dtype not in (x.dtype, torch.float32) or w_up.dtype not in (x.dtype, torch.float32) or w_down.dtype not in (x.dtype, torch.float32):
        return None
    if (hidden * x.element_size()) % 16 != 0 or (intermediate * x.element_size()) % 16 != 0:
        return None

    bundle = get_dense_swiglu_quack_bundle(x.device, x.dtype, hidden, intermediate)
    if bundle is None or not bundle.any_active:
        return None
    return _FusedDenseSwiGLUMLPFunction.apply(x, w_gate, w_up, w_down, bundle)


def warm_dense_swiglu_quack_epilogue(
    hidden: int,
    intermediate: int,
    dtype: torch.dtype,
    device: torch.device,
) -> DenseSwiGLUQuackBundle | None:
    """Rank-local startup warmup probing and caching SM90 dense SwiGLU QuACK epilogue plans before graph capture."""
    if not supports_dense_swiglu_quack_evt(device, dtype):
        return None
    return get_dense_swiglu_quack_bundle(device, dtype, hidden, intermediate)


__all__ = [
    "DenseSwiGLUQuackBundle",
    "clear_dense_swiglu_quack_cache",
    "dense_swiglu_quack_evt_enabled",
    "fused_dense_swiglu_mlp",
    "get_dense_swiglu_quack_bundle",
    "supports_dense_swiglu_quack_evt",
    "try_fused_dense_swiglu_mlp",
    "warm_dense_swiglu_quack_epilogue",
]
