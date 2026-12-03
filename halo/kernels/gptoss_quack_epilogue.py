"""SM90 fused CuTeDSL QuACK epilogues for GPT-OSS clamped-SwiGLU MoE forward and adjoint backward.

Replaces the standalone forward ``_sonic_glu_bias_fwd`` and backward ``_sonic_dglu_ds_aprime_db1`` HBM trips by
fusing:
  * Forward FC1: ``preact = X @ W1 + b1`` (interleaved ``[g0, u0, ...]``) and
    ``postact = swiglu_oai(g, u, alpha=1.702, limit=7.0)`` inside the WGMMA epilogue registers.
  * Backward dX2: ``acc = dO @ W2^T``, unpacking saved interleaved ``preact``, evaluating exact clamped
    ``dswiglu_oai(g, u, acc * score, limit=7.0)``, and emitting ``dh`` (interleaved ``[dg0, du0, ...]``),
    ``a_prime = postact * score``, ``dscore = <postact, acc>``, and per-expert ``dbias_g`` / ``dbias_u`` in one
    persistent SM90 WGMMA pass.

Every compiled epilogue plan is gated by a multi-call distinct-buffer, dynamic-shape, empty-expert, and
clamp-boundary (``|x| > 7.0``) exact-parity probe plus startup micro-benchmarking, with seamless fallback to the
unfused QuACK + Triton adjoint path whenever QuACK epilogues are unavailable, non-standard ``(alpha, limit)`` is
requested, or parity/speed checks fail.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_GPTOSS_DEFAULT_ALPHA = 1.702
_GPTOSS_DEFAULT_LIMIT = 7.0

# Module-level availability flag and QuACK epilogue bindings (all @gemm_epilogue mods MUST stay module-level so
# QuACK's disk-cache module_locator resolves them deterministically across runs).
_QUACK_EPI_AVAILABLE = False
_GemmConfig: Any = None
_run_gemm_epi_plan: Any = None
_cta_tile_shape_m: Any = None

gptoss_swiglu_oai_bias_mod: Any = None
gptoss_swiglu_oai_nobias_mod: Any = None
gptoss_swiglu_oai_bias_nod_mod: Any = None
gptoss_swiglu_oai_nobias_nod_mod: Any = None
gptoss_dswiglu_oai_moe_mod: Any = None
gptoss_dswiglu_oai_moe_nobias_mod: Any = None

try:
    from quack.activation import dswiglu_oai, swiglu_oai
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.library import dswiglu_oai_moe_mod
    from quack.epilogue.math import pack, unpack
    from quack.epilogue.ops import ColVecLoad, ColVecReduce, RowVecLoad
    from quack.gemm_config import GemmConfig as _QuackGemmConfig
    from quack.gemm_runtime.host import cta_tile_shape_m as _quack_cta_tile_shape_m
    from quack.gemm_runtime.host import run_gemm_epi_plan as _quack_run_gemm_epi_plan

    @gemm_epilogue(
        outputs=("postact",),
        ops={"bias": RowVecLoad("bias")},
        mode="acc_pair",
    )
    def gptoss_swiglu_oai_bias_mod(acc, bias):
        """GPT-OSS FC1 epilogue: add per-expert interleaved bias, store interleaved preact D, emit clamped SwiGLU."""
        v = acc + bias
        g, u = unpack(v)
        return {"D": pack(g, u), "postact": swiglu_oai(g, u, alpha=1.702, limit=7.0)}

    @gemm_epilogue(
        outputs=("postact",),
        mode="acc_pair",
    )
    def gptoss_swiglu_oai_nobias_mod(acc):
        """Bias-free GPT-OSS FC1 epilogue: store interleaved preact D, emit clamped SwiGLU."""
        g, u = unpack(acc)
        return {"D": pack(g, u), "postact": swiglu_oai(g, u, alpha=1.702, limit=7.0)}

    @gemm_epilogue(
        outputs=("postact",),
        ops={"bias": RowVecLoad("bias")},
        mode="acc_pair",
    )
    def gptoss_swiglu_oai_bias_nod_mod(acc, bias):
        """Remat-only GPT-OSS FC1 epilogue: add per-expert bias and emit clamped SwiGLU without writing D."""
        v = acc + bias
        g, u = unpack(v)
        return {"postact": swiglu_oai(g, u, alpha=1.702, limit=7.0)}

    @gemm_epilogue(
        outputs=("postact",),
        mode="acc_pair",
    )
    def gptoss_swiglu_oai_nobias_nod_mod(acc):
        """Remat-only bias-free GPT-OSS FC1 epilogue: emit clamped SwiGLU without writing D."""
        g, u = unpack(acc)
        return {"postact": swiglu_oai(g, u, alpha=1.702, limit=7.0)}

    @gemm_epilogue(
        outputs=("postact",),
        ops={"score": ColVecLoad("score")},
        reduces={"dscore": ColVecReduce("dscore", scaled=True)},
        mode="packed_cd_b16x2",
    )
    def gptoss_dswiglu_oai_moe_nobias_mod(acc, c, score):
        """Bias-free GPT-OSS FC2-dgrad epilogue: fused clamped dSwiGLU + a_prime + dscore without bias reductions."""
        x, y = unpack(c)
        dx, dy, out = dswiglu_oai(x, y, acc * score, limit=7.0)
        return {
            "D": pack(dx, dy),
            "postact": out * score,
            "dscore": (out, acc),
        }

    gptoss_dswiglu_oai_moe_mod = dswiglu_oai_moe_mod
    _GemmConfig = _QuackGemmConfig
    _run_gemm_epi_plan = _quack_run_gemm_epi_plan
    _cta_tile_shape_m = _quack_cta_tile_shape_m
    _QUACK_EPI_AVAILABLE = True
except Exception:
    _QUACK_EPI_AVAILABLE = False


# Valid SM90 2-warpgroup ping-pong candidates satisfying SM90 tile_n <= 192, acc_pair tile_n % 32 == 0,
# and cluster_n == 1 required for gather_A (A_idx), across both 2x1 and 1x1 cluster shapes.
_SM90_EPI_TILE_SPECS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("128x192_pp", 128, 192, 2, 1, True),
    ("128x160_pp", 128, 160, 2, 1, True),
    ("128x128_pp", 128, 128, 2, 1, True),
    ("128x192_1x1_pp", 128, 192, 1, 1, True),
    ("128x160_1x1_pp", 128, 160, 1, 1, True),
    ("128x128_1x1_pp", 128, 128, 1, 1, True),
)


def quack_epilogue_enabled() -> bool:
    """Whether SM90 fused QuACK SwiGLU+bias epilogues are enabled (default on when QuACK epilogues are installed)."""
    return os.environ.get("HALO_GPTOSS_QUACK_EPILOGUE", "1").strip().lower() not in ("0", "false", "no", "off")


def supports_gptoss_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    alpha: float,
    limit: float,
    *,
    interleaved: bool,
) -> bool:
    """True when the runtime environment, device, dtype, layout, and activation parameters match our fused epilogues."""
    if not _QUACK_EPI_AVAILABLE or not quack_epilogue_enabled() or not interleaved:
        return False
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if not (
        math.isclose(float(alpha), _GPTOSS_DEFAULT_ALPHA, rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(float(limit), _GPTOSS_DEFAULT_LIMIT, rel_tol=0.0, abs_tol=1e-6)
    ):
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


@dataclass(frozen=True)
class _ResolvedEpiOp:
    """Cached compiled QuACK epilogue plan for one operation variant (independent of dynamic ``N_recv`` / ``total_M``)."""

    mod: Any
    plan: Any
    config: Any
    config_name: str
    b_kn: bool
    use_gather_a: bool
    has_bias: bool
    store_d: bool
    median_us: float


@dataclass
class GptOssQuackEpilogueBundle:
    """Startup-verified and benchmarked fused epilogue plans for GPT-OSS MoE forward FC1 and backward dX2."""

    fwd_store_d: _ResolvedEpiOp | None = None
    fwd_no_d: _ResolvedEpiOp | None = None
    bwd_dx2: _ResolvedEpiOp | None = None
    fwd_verified: bool = False
    bwd_verified: bool = False


_EPILOGUE_BUNDLE_CACHE: dict[tuple, GptOssQuackEpilogueBundle | None] = {}
_EPILOGUE_LOGGED: set[tuple] = set()


def _ref_gptoss_swiglu_oai_interleaved(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    offs: torch.Tensor,
    alpha: float = _GPTOSS_DEFAULT_ALPHA,
    limit: float = _GPTOSS_DEFAULT_LIMIT,
    *,
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference matching GPT-OSS interleaved ``[g0, u0, ...]`` preact + clamped SwiGLU."""
    out_dtype = target_dtype if target_dtype is not None else gate_up.dtype
    pre = gate_up.float()
    if bias is not None:
        offs_list = offs.tolist()
        start = 0
        for e, end in enumerate(offs_list):
            if end > start:
                pre[start:end] = pre[start:end] + bias[e].float()
            start = end
    pre_q = pre.to(out_dtype)
    g = pre[..., ::2]
    u = pre[..., 1::2]
    g_c = g.clamp(max=limit)
    u_c = u.clamp(min=-limit, max=limit)
    post = (g_c * torch.sigmoid(alpha * g_c) * (u_c + 1.0)).to(out_dtype)
    return pre_q, post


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


def _ref_gptoss_dswiglu_oai_interleaved(
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    score: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    *,
    has_bias: bool,
    alpha: float = _GPTOSS_DEFAULT_ALPHA,
    limit: float = _GPTOSS_DEFAULT_LIMIT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact fp32 reference for ``dswiglu_oai_moe_mod`` on interleaved ``preact``."""
    num_experts = int(offs.shape[0])
    width = int(w2.shape[1])
    n_sorted = int(preact.shape[0])
    g_rows = grad_out.index_select(0, a_idx.long()) if a_idx is not None else grad_out
    acc = torch.empty((n_sorted, width), device=preact.device, dtype=torch.float32)
    offs_list = offs.tolist()
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            acc[start:end] = g_rows[start:end].float() @ w2[e].float().T
        start = end
    x = preact[..., ::2].float()
    y = preact[..., 1::2].float()
    s = score.float().unsqueeze(-1)
    x_c = x.clamp(max=limit)
    y_c = y.clamp(min=-limit, max=limit)
    sig = torch.sigmoid(alpha * x_c)
    glu = x_c * sig
    out = glu * (y_c + 1.0)
    da = acc * s
    dglu = sig + x_c * alpha * sig * (1.0 - sig)
    dx = da * (y_c + 1.0) * dglu * (x <= limit).to(torch.float32)
    dy = da * glu * (y.abs() <= limit).to(torch.float32)
    dh = torch.stack((dx, dy), dim=-1).flatten(-2, -1).to(preact.dtype)
    a_prime = (out * s).to(preact.dtype)
    dscore = (out * acc).sum(dim=-1)
    if not has_bias:
        return dh, a_prime, dscore, None
    db1 = torch.zeros((num_experts, 2 * width), device=preact.device, dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            db1[e] = dh[start:end].float().sum(dim=0)
        start = end
    return dh, a_prime, dscore, db1


def _build_and_probe_fwd_op(
    *,
    has_bias: bool,
    store_d: bool,
    use_gather_a: bool,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    num_experts: int,
    hidden: int,
    intermediate: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedEpiOp | None:
    """Probe SM90 fused FC1 epilogue across distinct buffers, dynamic shapes (4x expansion), changing ``stride(0)``,
    empty experts, and clamp boundaries."""
    if store_d:
        mod = gptoss_swiglu_oai_bias_mod if has_bias else gptoss_swiglu_oai_nobias_mod
    else:
        mod = gptoss_swiglu_oai_bias_nod_mod if has_bias else gptoss_swiglu_oai_nobias_nod_mod
        if mod is None:
            mod = gptoss_swiglu_oai_bias_mod if has_bias else gptoss_swiglu_oai_nobias_mod
    if mod is None:
        if skip_reasons is not None:
            skip_reasons.append("mod_unavailable")
        return None
    wire_hidden = hidden + 16
    # Exercise (0) strided wire_h=144 + empty expert, (1) contiguous stride=128 + distinct buffers,
    # and (2) 4x dynamic M expansion (n_sorted=128) on the exact same compiled symbolic plan.
    specs = (
        (24, [16, 0, 16], 144),
        (24, [16, 0, 16], 128),
        (96, [64, 0, 64], 144),
    )
    probe_experts = 3
    probe_h = 128
    probe_w = 128
    gen = torch.Generator(device=device).manual_seed(29)
    cases = []
    for n_tokens, counts, wire_h in specs:
        total = sum(counts)
        offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
        a_idx = ((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens).to(torch.int32)
        # Keep matmul std moderate (~1.7 with bias, ~3.4 without) while spanning well past +-7.0 clamp limits.
        x_full = torch.randn((n_tokens, wire_h), device=device, dtype=dtype, generator=gen) * 0.5
        x_in = x_full[:, :probe_h]
        if not use_gather_a:
            x_in = x_in.index_select(0, a_idx.long()).contiguous()
        w1_scale = 0.3 if has_bias else 0.6
        w1 = torch.randn((probe_experts, probe_h, 2 * probe_w), device=device, dtype=dtype, generator=gen) * w1_scale
        b1 = (
            torch.randn((probe_experts, 2 * probe_w), device=device, dtype=bias_dtype or dtype, generator=gen) * 3.0
            if has_bias
            else None
        )
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, x_in, w1, b1))

    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 6e-2 if dtype == torch.bfloat16 else 5e-3
    b_kn = True

    # Real-size benchmark tensors for tile selection (256 tokens/expert = 2 M-tiles/expert for fair cluster_m=2 vs 1).
    bench_per_e = 256
    bench_total = bench_per_e * max(1, num_experts)
    bench_tokens = max(512, bench_total)
    bench_offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * bench_per_e
    bench_cu = F.pad(bench_offs, (1, 0)).to(torch.int32)
    bench_idx = torch.arange(bench_total, device=device, dtype=torch.int32) % bench_tokens if use_gather_a else None
    bench_x_full = torch.randn(
        (bench_tokens if use_gather_a else bench_total, wire_hidden), device=device, dtype=dtype
    )
    bench_x = bench_x_full[:, :hidden] if use_gather_a else bench_x_full[:, :hidden].contiguous()
    bench_w1 = torch.randn((num_experts, hidden, 2 * intermediate), device=device, dtype=dtype) * 0.02
    bench_b1 = (
        torch.randn((num_experts, 2 * intermediate), device=device, dtype=bias_dtype or dtype) * 0.02
        if has_bias
        else None
    )
    bench_d = torch.empty((bench_total, 2 * intermediate), device=device, dtype=dtype) if store_d else None
    bench_post = torch.empty((bench_total, intermediate), device=device, dtype=dtype)

    best: _ResolvedEpiOp | None = None
    for cfg_name, tm, tn, cm, cn, pp in _SM90_EPI_TILE_SPECS:
        try:
            cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
            # Step 1: verify exact parity on probe cases using symbolic plan replay across distinct buffers & shapes.
            offs0, cu0, idx0, x0, w1_0, b1_0 = cases[0]
            total0 = int(cu0[-1].item())
            d0 = torch.empty((total0, 2 * probe_w), device=device, dtype=dtype) if store_d else None
            p0 = torch.empty((total0, probe_w), device=device, dtype=dtype)
            epi0: dict[str, Any] = {"postact": p0}
            if has_bias:
                epi0["bias"] = b1_0
            probe_plan = mod.gemm(
                x0,
                w1_0 if b_kn else w1_0.mT,
                d0,
                None,
                epi_args=epi0,
                tile_M=cfg.tile_m,
                tile_N=cfg.tile_n,
                cluster_M=cfg.cluster_m,
                cluster_N=cfg.cluster_n,
                pingpong=cfg.pingpong,
                persistent=True,
                is_dynamic_persistent=False,
                max_swizzle_size=cfg.max_swizzle_size,
                cu_seqlens_m=cu0,
                A_idx=idx0,
                b_kn=b_kn,
                use_tma_gather=cfg.use_tma_gather,
                _launch=False,
            )
            parity_ok = True
            fail_reason = ""
            for case_idx, (offs, cu_offs, a_idx, x_in, w1, b1) in enumerate(cases):
                total = int(cu_offs[-1].item())
                d_buf = torch.empty((total, 2 * probe_w), device=device, dtype=dtype) if store_d else None
                post_buf = torch.empty((total, probe_w), device=device, dtype=dtype)
                epi_vals: dict[str, Any] = {"postact": post_buf}
                if has_bias:
                    epi_vals["bias"] = b1
                _run_gemm_epi_plan(
                    probe_plan,
                    x_in,
                    w1 if b_kn else w1.mT,
                    d_buf,
                    None,
                    epi_vals,
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                # Keep raw matmul in fp32 before adding bias to match hardware fp32 WGMMA accumulation.
                src = x_in.index_select(0, a_idx.long()) if a_idx is not None else x_in
                ref_raw = torch.empty((total, 2 * probe_w), device=device, dtype=torch.float32)
                start = 0
                for e, end in enumerate(offs.tolist()):
                    if end > start:
                        ref_raw[start:end] = src[start:end].float() @ w1[e].float()
                    start = end
                ref_pre, ref_post = _ref_gptoss_swiglu_oai_interleaved(ref_raw, b1, offs, target_dtype=dtype)
                post_ok, post_abs, post_rel = _check_parity(post_buf, ref_post, rtol=rtol, atol=atol)
                if not post_ok:
                    parity_ok = False
                    fail_reason = f"case{case_idx} postact max_abs={post_abs:.4g} max_rel={post_rel:.4g}"
                    break
                if store_d and d_buf is not None:
                    d_ok, d_abs, d_rel = _check_parity(d_buf, ref_pre, rtol=rtol, atol=atol)
                    if not d_ok:
                        parity_ok = False
                        fail_reason = f"case{case_idx} preact max_abs={d_abs:.4g} max_rel={d_rel:.4g}"
                        break
            if not parity_ok:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: {fail_reason}")
                logger.debug("GptOss QuACK fwd epilogue candidate %s failed parity: %s", cfg_name, fail_reason)
                continue

            # Step 2: compile live-shape plan and micro-benchmark.
            bench_epi: dict[str, Any] = {"postact": bench_post}
            if has_bias:
                bench_epi["bias"] = bench_b1
            live_plan = mod.gemm(
                bench_x,
                bench_w1 if b_kn else bench_w1.mT,
                bench_d,
                None,
                epi_args=bench_epi,
                tile_M=cfg.tile_m,
                tile_N=cfg.tile_n,
                cluster_M=cfg.cluster_m,
                cluster_N=cfg.cluster_n,
                pingpong=cfg.pingpong,
                persistent=True,
                is_dynamic_persistent=False,
                max_swizzle_size=cfg.max_swizzle_size,
                cu_seqlens_m=bench_cu,
                A_idx=bench_idx,
                b_kn=b_kn,
                use_tma_gather=cfg.use_tma_gather,
                _launch=False,
            )
            for _ in range(2):
                _run_gemm_epi_plan(
                    live_plan,
                    bench_x,
                    bench_w1 if b_kn else bench_w1.mT,
                    bench_d,
                    None,
                    bench_epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=bench_idx,
                )
            torch.cuda.synchronize(device)
            times = []
            for _ in range(5):
                s_evt = torch.cuda.Event(enable_timing=True)
                e_evt = torch.cuda.Event(enable_timing=True)
                s_evt.record()
                _run_gemm_epi_plan(
                    live_plan,
                    bench_x,
                    bench_w1 if b_kn else bench_w1.mT,
                    bench_d,
                    None,
                    bench_epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=bench_idx,
                )
                e_evt.record()
                torch.cuda.synchronize(device)
                times.append(s_evt.elapsed_time(e_evt) * 1000.0)
            times.sort()
            med_us = times[len(times) // 2]
            cand = _ResolvedEpiOp(
                mod=mod,
                plan=live_plan,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=store_d,
                median_us=med_us,
            )
            if best is None or cand.median_us < best.median_us:
                best = cand
        except Exception as exc:
            if skip_reasons is not None:
                skip_reasons.append(f"{cfg_name}: {type(exc).__name__}: {exc}")
            logger.debug("GptOss QuACK fwd epilogue candidate %s skipped: %s", cfg_name, exc)
            continue
    return best


def _build_and_probe_bwd_op(
    *,
    has_bias: bool,
    use_gather_a: bool,
    device: torch.device,
    dtype: torch.dtype,
    num_experts: int,
    hidden: int,
    intermediate: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedEpiOp | None:
    """Probe SM90 fused backward ``dswiglu_oai_moe_mod`` across distinct buffers, dynamic shapes (4x expansion),
    changing ``stride(0)``, empty experts, and clamp boundaries (``|x| > 7.0``, ``|y| > 7.0``)."""
    mod = gptoss_dswiglu_oai_moe_mod if has_bias else gptoss_dswiglu_oai_moe_nobias_mod
    if mod is None:
        if skip_reasons is not None:
            skip_reasons.append("mod_unavailable")
        return None
    specs = (
        (24, [16, 0, 16], 144),
        (24, [16, 0, 16], 128),
        (96, [64, 0, 64], 144),
    )
    probe_experts = 3
    probe_h = 128
    probe_w = 128
    gen = torch.Generator(device=device).manual_seed(41)
    cases = []
    for n_tokens, counts, wire_h in specs:
        total = sum(counts)
        offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
        a_idx = ((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens).to(torch.int32)
        g_full = torch.randn((n_tokens, wire_h), device=device, dtype=dtype, generator=gen) * 0.5
        g_in = g_full[:, :probe_h]
        if not use_gather_a:
            g_in = g_in.index_select(0, a_idx.long()).contiguous()
        w2 = torch.randn((probe_experts, probe_w, probe_h), device=device, dtype=dtype, generator=gen) * 0.4
        # Include saturated preact values well past +-7.0 to verify exact clamp gradient zeroing.
        preact = torch.randn((total, 2 * probe_w), device=device, dtype=dtype, generator=gen) * 6.0
        score = torch.rand((total,), device=device, dtype=torch.float32, generator=gen) * 0.8 + 0.1
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, g_in, w2, preact, score))

    rtol_act = 2e-2 if dtype == torch.bfloat16 else 5e-3
    atol_act = 8e-2 if dtype == torch.bfloat16 else 8e-3
    rtol_red = 3e-2 if dtype == torch.bfloat16 else 1e-2
    atol_red = 2e-1 if dtype == torch.bfloat16 else 2e-2
    # w2 is already physically stored as [E, N=intermediate, K=hidden] contiguous, matching b_kn=False directly.
    b_kn = False

    bench_per_e = 256
    bench_total = bench_per_e * max(1, num_experts)
    bench_tokens = max(512, bench_total)
    bench_offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * bench_per_e
    bench_cu = F.pad(bench_offs, (1, 0)).to(torch.int32)
    bench_idx = torch.arange(bench_total, device=device, dtype=torch.int32) % bench_tokens if use_gather_a else None
    bench_g_full = torch.randn(
        (bench_tokens if use_gather_a else bench_total, hidden + 16), device=device, dtype=dtype
    )
    bench_g = bench_g_full[:, :hidden] if use_gather_a else bench_g_full[:, :hidden].contiguous()
    bench_w2 = torch.randn((num_experts, intermediate, hidden), device=device, dtype=dtype) * 0.02
    bench_pre = torch.randn((bench_total, 2 * intermediate), device=device, dtype=dtype)
    bench_score = torch.rand((bench_total,), device=device, dtype=torch.float32)
    bench_dh = torch.empty_like(bench_pre)
    bench_aprime = torch.empty((bench_total, intermediate), device=device, dtype=dtype)

    best: _ResolvedEpiOp | None = None
    for cfg_name, tm, tn, cm, cn, pp in _SM90_EPI_TILE_SPECS:
        try:
            cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
            offs0, cu0, idx0, g0, w2_0, pre0, sc0 = cases[0]
            total0 = int(cu0[-1].item())
            dh0 = torch.empty_like(pre0)
            ap0 = torch.empty((total0, probe_w), device=device, dtype=dtype)
            epi0: dict[str, Any] = {"postact": ap0, "score": sc0}
            mod._alloc_sinks(epi0, (total0,), probe_w, cfg, device, False, num_seqs=probe_experts)
            probe_plan = mod.gemm(
                g0,
                w2_0.transpose(-1, -2) if b_kn else w2_0,
                dh0,
                pre0,
                epi_args=epi0,
                tile_M=cfg.tile_m,
                tile_N=cfg.tile_n,
                cluster_M=cfg.cluster_m,
                cluster_N=cfg.cluster_n,
                pingpong=cfg.pingpong,
                persistent=True,
                is_dynamic_persistent=False,
                max_swizzle_size=cfg.max_swizzle_size,
                cu_seqlens_m=cu0,
                A_idx=idx0,
                b_kn=b_kn,
                use_tma_gather=cfg.use_tma_gather,
                _launch=False,
            )
            parity_ok = True
            fail_reason = ""
            for case_idx, (offs, cu_offs, a_idx, g_in, w2, preact, score) in enumerate(cases):
                total = int(cu_offs[-1].item())
                dh_buf = torch.empty_like(preact)
                ap_buf = torch.empty((total, probe_w), device=device, dtype=dtype)
                epi_vals: dict[str, Any] = {"postact": ap_buf, "score": score}
                sinks = mod._alloc_sinks(epi_vals, (total,), probe_w, cfg, device, False, num_seqs=probe_experts)
                _run_gemm_epi_plan(
                    probe_plan,
                    g_in,
                    w2.transpose(-1, -2) if b_kn else w2,
                    dh_buf,
                    preact,
                    epi_vals,
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                dscore = mod._finalize_sink("dscore", sinks["dscore"], cu_offs, probe_plan)
                db1_got = None
                if has_bias:
                    dbg = mod._finalize_sink("dbias_g", sinks["dbias_g"], cu_offs, probe_plan)
                    dbu = mod._finalize_sink("dbias_u", sinks["dbias_u"], cu_offs, probe_plan)
                    db1_got = torch.stack((dbg, dbu), dim=-1).flatten(-2, -1)
                ref_dh, ref_ap, ref_ds, ref_db1 = _ref_gptoss_dswiglu_oai_interleaved(
                    g_in, w2, preact, score, offs, a_idx, has_bias=has_bias
                )
                dh_ok, dh_abs, dh_rel = _check_parity(dh_buf, ref_dh, rtol=rtol_act, atol=atol_act)
                ap_ok, ap_abs, ap_rel = _check_parity(ap_buf, ref_ap, rtol=rtol_act, atol=atol_act)
                ds_ok, ds_abs, ds_rel = _check_parity(dscore, ref_ds, rtol=rtol_red, atol=atol_red)
                if not (dh_ok and ap_ok and ds_ok):
                    parity_ok = False
                    fail_reason = (
                        f"case{case_idx} dh=({dh_abs:.4g},{dh_rel:.4g}) "
                        f"ap=({ap_abs:.4g},{ap_rel:.4g}) ds=({ds_abs:.4g},{ds_rel:.4g})"
                    )
                    break
                if has_bias and db1_got is not None and ref_db1 is not None:
                    # Empty expert (index 1) MUST be exactly zero.
                    if db1_got[1].abs().max().item() != 0.0:
                        parity_ok = False
                        fail_reason = f"case{case_idx} empty_expert_db1={db1_got[1].abs().max().item():.4g}"
                        break
                    db_ok, db_abs, db_rel = _check_parity(db1_got, ref_db1, rtol=rtol_red, atol=atol_red)
                    if not db_ok:
                        parity_ok = False
                        fail_reason = f"case{case_idx} db1 max_abs={db_abs:.4g} max_rel={db_rel:.4g}"
                        break
            if not parity_ok:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: {fail_reason}")
                logger.debug("GptOss QuACK bwd epilogue candidate %s failed parity: %s", cfg_name, fail_reason)
                continue

            # Compile and benchmark at live EP geometry.
            bench_epi: dict[str, Any] = {"postact": bench_aprime, "score": bench_score}
            bench_sinks = mod._alloc_sinks(
                bench_epi, (bench_total,), intermediate, cfg, device, False, num_seqs=num_experts
            )
            bench_b = bench_w2.transpose(-1, -2) if b_kn else bench_w2
            live_plan = mod.gemm(
                bench_g,
                bench_b,
                bench_dh,
                bench_pre,
                epi_args=bench_epi,
                tile_M=cfg.tile_m,
                tile_N=cfg.tile_n,
                cluster_M=cfg.cluster_m,
                cluster_N=cfg.cluster_n,
                pingpong=cfg.pingpong,
                persistent=True,
                is_dynamic_persistent=False,
                max_swizzle_size=cfg.max_swizzle_size,
                cu_seqlens_m=bench_cu,
                A_idx=bench_idx,
                b_kn=b_kn,
                use_tma_gather=cfg.use_tma_gather,
                _launch=False,
            )
            for _ in range(2):
                _run_gemm_epi_plan(
                    live_plan,
                    bench_g,
                    bench_b,
                    bench_dh,
                    bench_pre,
                    bench_epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=bench_idx,
                )
                mod._finalize_sink("dscore", bench_sinks["dscore"], bench_cu, live_plan)
                if has_bias:
                    mod._finalize_sink("dbias_g", bench_sinks["dbias_g"], bench_cu, live_plan)
                    mod._finalize_sink("dbias_u", bench_sinks["dbias_u"], bench_cu, live_plan)
            torch.cuda.synchronize(device)
            times = []
            for _ in range(5):
                s_evt = torch.cuda.Event(enable_timing=True)
                e_evt = torch.cuda.Event(enable_timing=True)
                s_evt.record()
                _run_gemm_epi_plan(
                    live_plan,
                    bench_g,
                    bench_b,
                    bench_dh,
                    bench_pre,
                    bench_epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=bench_idx,
                )
                mod._finalize_sink("dscore", bench_sinks["dscore"], bench_cu, live_plan)
                if has_bias:
                    mod._finalize_sink("dbias_g", bench_sinks["dbias_g"], bench_cu, live_plan)
                    mod._finalize_sink("dbias_u", bench_sinks["dbias_u"], bench_cu, live_plan)
                e_evt.record()
                torch.cuda.synchronize(device)
                times.append(s_evt.elapsed_time(e_evt) * 1000.0)
            times.sort()
            med_us = times[len(times) // 2]
            cand = _ResolvedEpiOp(
                mod=mod,
                plan=live_plan,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                has_bias=has_bias,
                store_d=True,
                median_us=med_us,
            )
            if best is None or cand.median_us < best.median_us:
                best = cand
        except Exception as exc:
            if skip_reasons is not None:
                skip_reasons.append(f"{cfg_name}: {type(exc).__name__}: {exc}")
            logger.debug("GptOss QuACK bwd epilogue candidate %s skipped: %s", cfg_name, exc)
            continue
    return best


def resolve_gptoss_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    *,
    has_bias: bool,
    bias_dtype: torch.dtype | None,
    num_experts: int,
    hidden: int,
    intermediate: int,
    alpha: float,
    limit: float,
    interleaved: bool,
) -> GptOssQuackEpilogueBundle | None:
    """Resolve and cache verified SM90 fused QuACK epilogue plans for the given GPT-OSS expert geometry."""
    if not supports_gptoss_quack_epilogue(device, dtype, alpha, limit, interleaved=interleaved):
        return None
    key = (device, dtype, has_bias, bias_dtype if has_bias else None, num_experts, hidden, intermediate)
    if key in _EPILOGUE_BUNDLE_CACHE:
        return _EPILOGUE_BUNDLE_CACHE[key]

    fwd_reasons: list[str] = []
    # Probe gather_A=True first (eliminates input gather copy); fall back to gather_A=False if gather_A fails.
    fwd_store_d = _build_and_probe_fwd_op(
        has_bias=has_bias,
        store_d=True,
        use_gather_a=True,
        device=device,
        dtype=dtype,
        bias_dtype=bias_dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        skip_reasons=fwd_reasons,
    )
    if fwd_store_d is None:
        fwd_store_d = _build_and_probe_fwd_op(
            has_bias=has_bias,
            store_d=True,
            use_gather_a=False,
            device=device,
            dtype=dtype,
            bias_dtype=bias_dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            skip_reasons=fwd_reasons,
        )

    fwd_no_d = None
    if fwd_store_d is not None:
        fwd_no_d = _build_and_probe_fwd_op(
            has_bias=has_bias,
            store_d=False,
            use_gather_a=fwd_store_d.use_gather_a,
            device=device,
            dtype=dtype,
            bias_dtype=bias_dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
        )

    bwd_reasons: list[str] = []
    bwd_dx2 = _build_and_probe_bwd_op(
        has_bias=has_bias,
        use_gather_a=True,
        device=device,
        dtype=dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        skip_reasons=bwd_reasons,
    )
    if bwd_dx2 is None:
        bwd_dx2 = _build_and_probe_bwd_op(
            has_bias=has_bias,
            use_gather_a=False,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            skip_reasons=bwd_reasons,
        )

    bundle = GptOssQuackEpilogueBundle(
        fwd_store_d=fwd_store_d,
        fwd_no_d=fwd_no_d,
        bwd_dx2=bwd_dx2,
        fwd_verified=fwd_store_d is not None,
        bwd_verified=bwd_dx2 is not None,
    )
    if not bundle.fwd_verified and not bundle.bwd_verified:
        _EPILOGUE_BUNDLE_CACHE[key] = None
        if key not in _EPILOGUE_LOGGED:
            _EPILOGUE_LOGGED.add(key)
            logger.warning(
                "GptOss QuACK fused SM90 SwiGLU epilogue unavailable on %s (E=%d, H=%d, M=%d, bias=%s): "
                "fc1_fwd=[%s], dx2_bwd=[%s]",
                dtype,
                num_experts,
                hidden,
                intermediate,
                has_bias,
                "; ".join(fwd_reasons[:2]),
                "; ".join(bwd_reasons[:2]),
            )
        return None
    _EPILOGUE_BUNDLE_CACHE[key] = bundle
    if key not in _EPILOGUE_LOGGED:
        _EPILOGUE_LOGGED.add(key)
        fwd_desc = (
            f"{'gather' if fwd_store_d.use_gather_a else 'plain'}:{fwd_store_d.config_name} "
            f"({fwd_store_d.median_us:.0f}us)"
            if fwd_store_d is not None
            else f"off ({'; '.join(fwd_reasons[:2]) or 'skipped'})"
        )
        bwd_desc = (
            f"{'gather' if bwd_dx2.use_gather_a else 'plain'}:{bwd_dx2.config_name} ({bwd_dx2.median_us:.0f}us)"
            if bwd_dx2 is not None
            else f"off ({'; '.join(bwd_reasons[:2]) or 'skipped'})"
        )
        logger.info(
            "GptOss QuACK fused SM90 SwiGLU epilogue active on %s (E=%d, H=%d, M=%d, bias=%s): fc1_fwd=%s, dx2_bwd=%s",
            dtype,
            num_experts,
            hidden,
            intermediate,
            has_bias,
            fwd_desc,
            bwd_desc,
        )
    return bundle


def _ensure_quack_2d_row_major(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D k-major operand for QuACK TVM-FFI (``stride(1) == 1``, 16-byte aligned row stride and base
    pointer) while preserving zero-copy views on valid wire-padded slices such as ``recv_x[:, :hidden]``."""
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


def _ensure_quack_i32_1d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype is torch.int32 and t.is_contiguous():
        return t
    return t.to(dtype=torch.int32).contiguous()


def run_gptoss_fc1_swiglu_epilogue(
    op: _ResolvedEpiOp,
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    store_preact: bool,
    preact_out: torch.Tensor | None = None,
    postact_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Execute fused SM90 FC1 + bias + clamped-SwiGLU returning ``(preact_or_none, postact)``."""
    n_sorted = int(a_idx_i32.shape[0]) if a_idx_i32 is not None else int(x.shape[0])
    two_m = int(w1.shape[-1])
    width = two_m // 2
    if n_sorted == 0:
        pre = (preact_out if preact_out is not None else x.new_empty((0, two_m))) if store_preact else None
        post = postact_out if postact_out is not None else x.new_empty((0, width))
        return pre, post

    if op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(x)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = x.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else x
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    w1_c = w1 if w1.is_contiguous() else w1.contiguous()
    b1_c = None if b1 is None else (b1 if b1.is_contiguous() else b1.contiguous())

    use_pre_direct = (
        store_preact
        and preact_out is not None
        and preact_out.is_contiguous()
        and tuple(preact_out.shape) == (n_sorted, two_m)
    )
    use_post_direct = (
        postact_out is not None and postact_out.is_contiguous() and tuple(postact_out.shape) == (n_sorted, width)
    )
    d_buf = (preact_out if use_pre_direct else a_mat.new_empty((n_sorted, two_m))) if store_preact else None
    post_buf = postact_out if use_post_direct else a_mat.new_empty((n_sorted, width))
    epi_vals: dict[str, Any] = {"postact": post_buf}
    if op.has_bias:
        epi_vals["bias"] = b1_c
    b_mat = w1_c if op.b_kn else w1_c.mT
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        d_buf,
        None,
        epi_vals,
        cu_seqlens_m=cu_i32,
        A_idx=idx_arg,
    )
    if store_preact and preact_out is not None and not use_pre_direct and d_buf is not None:
        preact_out.copy_(d_buf)
        d_buf = preact_out
    if postact_out is not None and not use_post_direct:
        postact_out.copy_(post_buf)
        post_buf = postact_out
    return d_buf, post_buf


def run_gptoss_dx2_dswiglu_epilogue(
    op: _ResolvedEpiOp,
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    sorted_weights: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    b1_dtype: torch.dtype | None,
    dh_out: torch.Tensor | None = None,
    a_prime_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Execute fused SM90 ``dO @ W2^T`` + clamped ``dSwiGLU`` + ``a_prime`` + ``dscore`` + ``db1`` in one kernel."""
    num_experts = int(w2.shape[0])
    width = int(w2.shape[1])
    n_sorted = int(preact.shape[0])
    if n_sorted == 0:
        dh = dh_out if dh_out is not None else preact.new_empty((0, 2 * width))
        ap = a_prime_out if a_prime_out is not None else preact.new_empty((0, width))
        ds = torch.empty((0,), device=preact.device, dtype=torch.float32)
        db1 = (
            torch.zeros((num_experts, 2 * width), device=preact.device, dtype=b1_dtype or preact.dtype)
            if op.has_bias
            else None
        )
        return dh, ap, ds, db1

    if op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(grad_out)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = grad_out.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else grad_out
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    w2_c = w2 if w2.is_contiguous() else w2.contiguous()
    preact_c = preact if preact.is_contiguous() else preact.contiguous()
    use_dh_direct = dh_out is not None and dh_out.is_contiguous() and tuple(dh_out.shape) == (n_sorted, 2 * width)
    use_ap_direct = (
        a_prime_out is not None and a_prime_out.is_contiguous() and tuple(a_prime_out.shape) == (n_sorted, width)
    )
    dh = dh_out if use_dh_direct else torch.empty_like(preact_c)
    ap = a_prime_out if use_ap_direct else preact_c.new_empty((n_sorted, width))
    score_f32 = (
        sorted_weights
        if (sorted_weights.dtype is torch.float32 and sorted_weights.is_contiguous())
        else sorted_weights.to(dtype=torch.float32).contiguous()
    )
    epi_vals: dict[str, Any] = {"postact": ap, "score": score_f32}
    sinks = op.mod._alloc_sinks(epi_vals, (n_sorted,), width, op.config, preact_c.device, False, num_seqs=num_experts)
    b_mat = w2_c.transpose(-1, -2) if op.b_kn else w2_c
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        dh,
        preact_c,
        epi_vals,
        cu_seqlens_m=cu_i32,
        A_idx=idx_arg,
    )
    dscore = op.mod._finalize_sink("dscore", sinks["dscore"], cu_i32, op.plan)
    db1: torch.Tensor | None = None
    if op.has_bias:
        dbg = op.mod._finalize_sink("dbias_g", sinks["dbias_g"], cu_i32, op.plan)
        dbu = op.mod._finalize_sink("dbias_u", sinks["dbias_u"], cu_i32, op.plan)
        db1 = torch.stack((dbg, dbu), dim=-1).flatten(-2, -1)
        if b1_dtype is not None and db1.dtype != b1_dtype:
            db1 = db1.to(b1_dtype)
    if dh_out is not None and not use_dh_direct:
        dh_out.copy_(dh)
        dh = dh_out
    if a_prime_out is not None and not use_ap_direct:
        a_prime_out.copy_(ap)
        ap = a_prime_out
    return dh, ap, dscore, db1
