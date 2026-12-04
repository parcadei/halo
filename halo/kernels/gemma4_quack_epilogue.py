"""SM90 fused CuTeDSL QuACK epilogues for Gemma 4 tanh-GeGLU MoE forward and adjoint backward.

Operates directly on Gemma 4's native concatenated ``[gate, up]`` weight and activation layout without mutating
model parameter layouts or breaking FSDP2/checkpoint compatibility:
  * Forward split-FC1 (``gemma4_fc1_up_mod`` + ``gemma4_fc1_gate_geglu_mod``): runs ``up = X[A_idx] @ W1_up``
    directly into ``gate_up[:, M:]`` (zero ``index_select``) followed by ``gate = X[A_idx] @ W1_gate`` fused with
    ``postact = gelu_tanh_approx(gate) * up`` consuming ``C = gate_up[:, M:]`` in WGMMA epilogue registers.
  * Backward dX2 (``gemma4_dgeglu_concat_moe_mod``): computes ``acc = dO[A_idx] @ W2^T``, reads zero-copy
    ``C = gate_up[:, :M]`` and ``TileLoad("up") = gate_up[:, M:]``, evaluates exact tanh-``dgeglu(gate, up, acc * score)``,
    and emits ``D = dh[:, :M]``, ``TileStore("dup") = dh[:, M:]``, ``TileStore("postact") = a_prime``, and
    ``ColVecReduce("dscore") = <out, acc>`` in one persistent SM90 WGMMA kernel (eliminating the ``da_tilde`` HBM
    round-trip and standalone Triton ``_geglu_tanh_bwd_ds_aprime`` launch).

Every compiled epilogue plan is gated by:
  1. Multi-call distinct-buffer, 4x dynamic-shape expansion, changing ``stride(0)`` (wire-padded vs contiguous),
     and empty-expert exact parity checks.
  2. An exact tanh-vs-erf GeGLU discrimination test rejecting non-tanh GELU variants.
  3. Startup CUDA-event micro-benchmarking against the unfused QuACK + Triton GeGLU baseline so each fused op
     activates only when strictly lossless AND strictly faster.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Module-level availability flag and QuACK epilogue bindings (all @gemm_epilogue mods MUST stay module-level so
# QuACK's disk-cache module_locator resolves them deterministically across processes).
_QUACK_EPI_AVAILABLE = False
_GemmConfig: Any = None
_run_gemm_epi_plan: Any = None

gemma4_fc1_up_mod: Any = None
gemma4_fc1_gate_geglu_mod: Any = None
gemma4_dgeglu_concat_moe_mod: Any = None

try:
    from quack.activation import dgeglu, geglu
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.ops import ColVecLoad, ColVecReduce, TileLoad
    from quack.gemm_config import GemmConfig as _QuackGemmConfig
    from quack.gemm_runtime.host import run_gemm_epi_plan as _quack_run_gemm_epi_plan

    @gemm_epilogue()
    def gemma4_fc1_up_mod(acc):
        """Gemma 4 split-FC1 up projection: writes ``up = X @ W1_up`` into ``D``."""
        return {"D": acc}

    @gemm_epilogue(outputs=("postact",))
    def gemma4_fc1_gate_geglu_mod(acc, c):
        """Gemma 4 split-FC1 gate+GeGLU epilogue: writes ``D = gate`` and ``postact = gelu_tanh_approx(gate) * c``."""
        return {"D": acc, "postact": geglu(acc, c)}

    @gemm_epilogue(
        outputs=("dup", "postact"),
        ops={"up": TileLoad("up"), "score": ColVecLoad("score")},
        reduces={"dscore": ColVecReduce("dscore", scaled=True)},
    )
    def gemma4_dgeglu_concat_moe_mod(acc, c, up, score):
        """Gemma 4 native-concatenated FC2-dgrad epilogue: computes exact tanh-dGeGLU over ``(c=gate, up=up)``
        with router weight ``score``, emitting ``D=dgate``, ``dup=dup``, ``postact=out*score``, ``dscore=<out, acc>``."""
        dg, du, out = dgeglu(c, up, acc * score)
        return {
            "D": dg,
            "dup": du,
            "postact": out * score,
            "dscore": (out, acc),
        }

    _GemmConfig = _QuackGemmConfig
    _run_gemm_epi_plan = _quack_run_gemm_epi_plan
    _QUACK_EPI_AVAILABLE = True
except Exception:
    _QUACK_EPI_AVAILABLE = False


# SM90 2-warpgroup ping-pong candidates tailored to Gemma 4 (M=704 = 4*176 has 0% N-tile waste at tile_n=176;
# cluster_n=1 is required for gather_A via A_idx; include both 1x1 and 2x1 clusters across exact & standard tiles).
_SM90_GEMMA4_EPI_TILE_SPECS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("128x176_1x1_pp", 128, 176, 1, 1, True),
    ("128x176_pp", 128, 176, 2, 1, True),
    ("128x192_1x1_pp", 128, 192, 1, 1, True),
    ("128x192_pp", 128, 192, 2, 1, True),
    ("128x160_1x1_pp", 128, 160, 1, 1, True),
    ("128x128_1x1_pp", 128, 128, 1, 1, True),
    ("128x128_pp", 128, 128, 2, 1, True),
)


def gemma4_quack_epilogue_enabled() -> bool:
    """Opt-out switch for SM90 fused QuACK tanh-GeGLU epilogues (on by default when QuACK epilogues exist)."""
    return os.environ.get("HALO_GEMMA4_QUACK_EPILOGUE", "1").strip().lower() not in ("0", "false", "no", "off")


def supports_gemma4_quack_epilogue(device: torch.device, dtype: torch.dtype) -> bool:
    """True when the runtime environment, device, and dtype support our SM90 fused Gemma 4 QuACK epilogues."""
    if not _QUACK_EPI_AVAILABLE or not gemma4_quack_epilogue_enabled():
        return False
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] == 9


@dataclass(frozen=True)
class _ResolvedGemma4EpiOp:
    """Cached compiled QuACK epilogue plan for one operation variant (independent of dynamic ``N_recv`` / ``M``)."""

    mod: Any
    plan: Any
    config: Any
    config_name: str
    b_kn: bool
    use_gather_a: bool
    median_us: float


@dataclass(frozen=True)
class _ResolvedGemma4Fc1SplitOp:
    """Paired split-FC1 plans: ``up_op`` computes ``up = X @ W1_up``, ``gate_op`` fuses ``gate = X @ W1_gate`` + GeGLU."""

    up_op: _ResolvedGemma4EpiOp
    gate_op: _ResolvedGemma4EpiOp
    median_us: float


@dataclass
class Gemma4QuackEpilogueBundle:
    """Startup-verified and speed-gated SM90 fused epilogue plans for Gemma 4 MoE forward FC1 and backward dX2."""

    fwd_fc1: _ResolvedGemma4Fc1SplitOp | None = None
    bwd_dx2: _ResolvedGemma4EpiOp | None = None
    fwd_verified: bool = False
    bwd_verified: bool = False
    summary: str = ""


_EPILOGUE_BUNDLE_CACHE: dict[tuple, Gemma4QuackEpilogueBundle | None] = {}
_EPILOGUE_LOGGED: set[tuple] = set()


def _ensure_quack_2d_row_major(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D k-major/n-major operand for QuACK TVM-FFI (``stride(1) == 1``, 16-byte aligned row stride
    and base pointer) while preserving zero-copy views on valid strided slices such as ``recv_x[:, :H]`` and
    ``gate_up[:, :M]`` / ``gate_up[:, M:]``."""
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


def _ensure_quack_3d_row_major(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 3D weight operand for QuACK TVM-FFI (``stride(2) == 1``, 16-byte aligned inner/batch strides and
    base pointer) while preserving zero-copy slices such as ``w1[:, :, :M]`` and ``w1[:, :, M:]``."""
    align_elems = max(1, 16 // max(1, t.element_size()))
    if (
        t.ndim != 3
        or t.stride(2) != 1
        or t.stride(1) < t.shape[2]
        or t.stride(1) % align_elems != 0
        or t.stride(0) < t.shape[1] * t.stride(1)
        or t.stride(0) % align_elems != 0
        or (t.numel() > 0 and t.data_ptr() % 16 != 0)
    ):
        return t.contiguous()
    return t


def _ensure_quack_i32_1d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype is torch.int32 and t.is_contiguous() and (t.numel() == 0 or t.data_ptr() % 16 == 0):
        return t
    return t.to(dtype=torch.int32, copy=True).contiguous()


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


def _ref_gemma4_fc1_geglu_concat(
    x_in: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    *,
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for Gemma 4 concatenated ``[gate, up]`` FC1 + tanh-approximate GeGLU."""
    out_dtype = target_dtype if target_dtype is not None else x_in.dtype
    two_m = int(w1.shape[-1])
    width = two_m // 2
    src = x_in.index_select(0, a_idx.long()) if a_idx is not None else x_in
    total = int(src.shape[0])
    pre = torch.empty((total, two_m), device=x_in.device, dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            pre[start:end] = src[start:end].float() @ w1[e].float()
        start = end
    pre_q = pre.to(out_dtype)
    gate = pre[:, :width]
    up = pre[:, width:]
    post = (F.gelu(gate, approximate="tanh") * up).to(out_dtype)
    return pre_q, post


def _ref_gemma4_dgeglu_concat(
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    score: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for Gemma 4 concatenated ``[gate, up]`` ``dO @ W2^T`` + tanh-dGeGLU adjoint."""
    width = int(w2.shape[1])
    n_sorted = int(preact.shape[0])
    g_rows = grad_out.index_select(0, a_idx.long()) if a_idx is not None else grad_out
    acc = torch.empty((n_sorted, width), device=preact.device, dtype=torch.float32)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            acc[start:end] = g_rows[start:end].float() @ w2[e].float().T
        start = end
    g = preact[:, :width].float()
    u = preact[:, width:].float()
    s = score.float().unsqueeze(-1)
    c1 = 0.7978845608028654
    t = torch.tanh(c1 * (g + 0.044715 * g * g * g))
    gelu_g = 0.5 * g * (1.0 + t)
    out = gelu_g * u
    da = acc * s
    inner_grad = c1 * (1.0 + 0.134145 * g * g)
    dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
    dg = (da * u * dgelu).to(preact.dtype)
    du = (da * gelu_g).to(preact.dtype)
    dh = torch.cat((dg, du), dim=-1)
    a_prime = (out * s).to(preact.dtype)
    dscore = (out * acc).sum(dim=-1)
    return dh, a_prime, dscore


def _skewed_bench_counts(num_experts: int, total_rows: int) -> list[int]:
    if num_experts <= 1:
        return [max(16, (total_rows // 16) * 16)]
    weights = [1.0 / ((i + 1) ** 1.15) for i in range(num_experts)]
    if num_experts >= 8:
        weights[-1] = 0.0
    if num_experts >= 16:
        weights[-2] = 0.0
    w_sum = sum(weights) or 1.0
    counts = [int((total_rows * w / w_sum) // 16) * 16 for w in weights]
    rem = max(0, total_rows - sum(counts))
    counts[0] += (rem // 16) * 16
    return counts


def _time_cuda_median_us(fn, *, device: torch.device, warmup: int = 2, iters: int = 5) -> float:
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


def _build_and_probe_fwd_split_op(
    *,
    use_gather_a: bool,
    device: torch.device,
    dtype: torch.dtype,
    num_experts: int,
    hidden: int,
    intermediate: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedGemma4Fc1SplitOp | None:
    """Probe split-FC1 SM90 epilogue (``up = X @ W1_up``, ``gate, postact = X @ W1_gate + geglu(gate, up)``)
    across distinct buffers, 4x dynamic M expansion, strided wire padding, empty experts, and tanh-vs-erf check."""
    if gemma4_fc1_up_mod is None or gemma4_fc1_gate_geglu_mod is None:
        if skip_reasons is not None:
            skip_reasons.append("mod_unavailable")
        return None
    if (intermediate * dtype.itemsize) % 16 != 0:
        if skip_reasons is not None:
            skip_reasons.append(f"unaligned_M={intermediate}")
        return None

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
        x_full = torch.randn((n_tokens, wire_h), device=device, dtype=dtype, generator=gen) * 0.4
        x_in = x_full[:, :probe_h]
        if not use_gather_a:
            x_in = x_in.index_select(0, a_idx.long()).contiguous()
        w1 = torch.randn((probe_experts, probe_h, 2 * probe_w), device=device, dtype=dtype, generator=gen) * 0.3
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, x_in, w1))

    # Deterministic exact-dot-product case distinguishing gelu_tanh(-2.6875)*64 (-0.5898) from gelu_erf (-0.6172).
    disc_offs, disc_cu, disc_idx, disc_x0, disc_w0 = cases[0]
    disc_x = torch.zeros_like(disc_x0)
    disc_x[:, 0] = 1.0
    disc_w1 = torch.zeros_like(disc_w0)
    disc_w1[:, 0, :probe_w] = -2.6875
    disc_w1[:, 0, probe_w:] = 64.0
    _, disc_ref_tanh = _ref_gemma4_fc1_geglu_concat(disc_x, disc_w1, disc_offs, disc_idx, target_dtype=dtype)
    disc_pre_f, _ = _ref_gemma4_fc1_geglu_concat(disc_x, disc_w1, disc_offs, disc_idx, target_dtype=torch.float32)
    disc_ref_erf = (F.gelu(disc_pre_f[:, :probe_w], approximate="none") * disc_pre_f[:, probe_w:]).to(dtype)

    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 6e-2 if dtype == torch.bfloat16 else 5e-3

    # Realistic live-shape benchmark tensors (32,768 sorted rows across E local experts, 5x skew).
    e_bench = max(2, min(num_experts, 64))
    counts_b = _skewed_bench_counts(e_bench, 32768)
    bench_total = sum(counts_b)
    bench_tokens = 6144 if e_bench >= 48 else 8192
    bench_offs = torch.tensor(counts_b, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    bench_cu = F.pad(bench_offs, (1, 0)).to(torch.int32)
    bench_idx = (
        ((torch.arange(bench_total, device=device, dtype=torch.int32) * 13) % bench_tokens).to(torch.int32)
        if use_gather_a
        else None
    )
    wire_h = ((hidden + 255) // 256) * 256
    bench_x_full = torch.randn((bench_tokens if use_gather_a else bench_total, wire_h), device=device, dtype=dtype)
    bench_x = bench_x_full[:, :hidden] if use_gather_a else bench_x_full[:, :hidden].contiguous()
    bench_w1 = torch.randn((e_bench, hidden, 2 * intermediate), device=device, dtype=dtype) * 0.02
    bench_pre = torch.empty((bench_total, 2 * intermediate), device=device, dtype=dtype)
    bench_post = torch.empty((bench_total, intermediate), device=device, dtype=dtype)

    best: _ResolvedGemma4Fc1SplitOp | None = None
    for b_kn in (True, False):
        found_for_b_kn = False
        for cfg_name, tm, tn, cm, cn, pp in _SM90_GEMMA4_EPI_TILE_SPECS:
            try:
                cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
                offs0, cu0, idx0, x0, w1_0 = cases[0]
                total0 = int(cu0[-1].item())
                pre0 = torch.empty((total0, 2 * probe_w), device=device, dtype=dtype)
                post0 = torch.empty((total0, probe_w), device=device, dtype=dtype)
                w1_up0 = w1_0[:, :, probe_w:]
                w1_g0 = w1_0[:, :, :probe_w]
                up_probe_plan = gemma4_fc1_up_mod.gemm(
                    x0,
                    w1_up0 if b_kn else w1_up0.mT,
                    pre0[:, probe_w:],
                    None,
                    epi_args={},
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
                gate_probe_plan = gemma4_fc1_gate_geglu_mod.gemm(
                    x0,
                    w1_g0 if b_kn else w1_g0.mT,
                    pre0[:, :probe_w],
                    pre0[:, probe_w:],
                    epi_args={"postact": post0},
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
                for case_idx, (offs, cu_offs, a_idx, x_in, w1) in enumerate(cases):
                    total = int(cu_offs[-1].item())
                    pre_buf = torch.empty((total, 2 * probe_w), device=device, dtype=dtype)
                    post_buf = torch.empty((total, probe_w), device=device, dtype=dtype)
                    w_up = w1[:, :, probe_w:]
                    w_g = w1[:, :, :probe_w]
                    _run_gemm_epi_plan(
                        up_probe_plan,
                        x_in,
                        w_up if b_kn else w_up.mT,
                        pre_buf[:, probe_w:],
                        None,
                        {},
                        cu_seqlens_m=cu_offs,
                        A_idx=a_idx,
                    )
                    _run_gemm_epi_plan(
                        gate_probe_plan,
                        x_in,
                        w_g if b_kn else w_g.mT,
                        pre_buf[:, :probe_w],
                        pre_buf[:, probe_w:],
                        {"postact": post_buf},
                        cu_seqlens_m=cu_offs,
                        A_idx=a_idx,
                    )
                    ref_pre, ref_post = _ref_gemma4_fc1_geglu_concat(x_in, w1, offs, a_idx, target_dtype=dtype)
                    post_ok, post_abs, post_rel = _check_parity(post_buf, ref_post, rtol=rtol, atol=atol)
                    if not post_ok:
                        parity_ok = False
                        fail_reason = f"case{case_idx} postact max_abs={post_abs:.4g} max_rel={post_rel:.4g}"
                        break
                    pre_ok, pre_abs, pre_rel = _check_parity(pre_buf, ref_pre, rtol=rtol, atol=atol)
                    if not pre_ok:
                        parity_ok = False
                        fail_reason = f"case{case_idx} preact max_abs={pre_abs:.4g} max_rel={pre_rel:.4g}"
                        break

                if parity_ok:
                    # Strictly verify tanh-approximate GeGLU (reject exact-erf GeGLU).
                    d_total = int(disc_cu[-1].item())
                    d_pre = torch.empty((d_total, 2 * probe_w), device=device, dtype=dtype)
                    d_post = torch.empty((d_total, probe_w), device=device, dtype=dtype)
                    dw_up = disc_w1[:, :, probe_w:]
                    dw_g = disc_w1[:, :, :probe_w]
                    _run_gemm_epi_plan(
                        up_probe_plan,
                        disc_x,
                        dw_up if b_kn else dw_up.mT,
                        d_pre[:, probe_w:],
                        None,
                        {},
                        cu_seqlens_m=disc_cu,
                        A_idx=disc_idx,
                    )
                    _run_gemm_epi_plan(
                        gate_probe_plan,
                        disc_x,
                        dw_g if b_kn else dw_g.mT,
                        d_pre[:, :probe_w],
                        d_pre[:, probe_w:],
                        {"postact": d_post},
                        cu_seqlens_m=disc_cu,
                        A_idx=disc_idx,
                    )
                    diff_tanh = (d_post.float() - disc_ref_tanh.float()).abs().max().item()
                    diff_erf = (d_post.float() - disc_ref_erf.float()).abs().max().item()
                    if (
                        not torch.isfinite(d_post).all()
                        or diff_tanh > 1e-2
                        or (diff_erf < diff_tanh * 0.5 and diff_tanh > 2e-3)
                    ):
                        parity_ok = False
                        fail_reason = f"non-tanh GeGLU (diff_tanh={diff_tanh:.4g}, diff_erf={diff_erf:.4g})"

                if not parity_ok:
                    if skip_reasons is not None:
                        skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {fail_reason}")
                    continue

                # Compile and micro-benchmark at live Gemma 4 geometry.
                bw_up = bench_w1[:, :, intermediate:]
                bw_g = bench_w1[:, :, :intermediate]
                live_up_plan = gemma4_fc1_up_mod.gemm(
                    bench_x,
                    bw_up if b_kn else bw_up.mT,
                    bench_pre[:, intermediate:],
                    None,
                    epi_args={},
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
                live_gate_plan = gemma4_fc1_gate_geglu_mod.gemm(
                    bench_x,
                    bw_g if b_kn else bw_g.mT,
                    bench_pre[:, :intermediate],
                    bench_pre[:, intermediate:],
                    epi_args={"postact": bench_post},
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

                def _run_bench(
                    _up=live_up_plan,
                    _gp=live_gate_plan,
                    _bkn=b_kn,
                    _wup=bw_up,
                    _wg=bw_g,
                ) -> None:
                    _run_gemm_epi_plan(
                        _up,
                        bench_x,
                        _wup if _bkn else _wup.mT,
                        bench_pre[:, intermediate:],
                        None,
                        {},
                        cu_seqlens_m=bench_cu,
                        A_idx=bench_idx,
                    )
                    _run_gemm_epi_plan(
                        _gp,
                        bench_x,
                        _wg if _bkn else _wg.mT,
                        bench_pre[:, :intermediate],
                        bench_pre[:, intermediate:],
                        {"postact": bench_post},
                        cu_seqlens_m=bench_cu,
                        A_idx=bench_idx,
                    )

                med_us = _time_cuda_median_us(_run_bench, device=device)
                up_op = _ResolvedGemma4EpiOp(
                    mod=gemma4_fc1_up_mod,
                    plan=live_up_plan,
                    config=cfg,
                    config_name=cfg_name,
                    b_kn=b_kn,
                    use_gather_a=use_gather_a,
                    median_us=med_us * 0.5,
                )
                gate_op = _ResolvedGemma4EpiOp(
                    mod=gemma4_fc1_gate_geglu_mod,
                    plan=live_gate_plan,
                    config=cfg,
                    config_name=cfg_name,
                    b_kn=b_kn,
                    use_gather_a=use_gather_a,
                    median_us=med_us * 0.5,
                )
                cand = _ResolvedGemma4Fc1SplitOp(up_op=up_op, gate_op=gate_op, median_us=med_us)
                found_for_b_kn = True
                if best is None or cand.median_us < best.median_us:
                    best = cand
            except Exception as exc:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}(b_kn={b_kn}): {type(exc).__name__}: {exc}")
                continue
        if found_for_b_kn:
            break
    return best


def _build_and_probe_bwd_op(
    *,
    use_gather_a: bool,
    device: torch.device,
    dtype: torch.dtype,
    num_experts: int,
    hidden: int,
    intermediate: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedGemma4EpiOp | None:
    """Probe SM90 fused backward ``gemma4_dgeglu_concat_moe_mod`` across distinct buffers, 4x dynamic expansion,
    changing ``stride(0)``, empty experts, and exact tanh-vs-erf discrimination."""
    if gemma4_dgeglu_concat_moe_mod is None:
        if skip_reasons is not None:
            skip_reasons.append("mod_unavailable")
        return None
    if (intermediate * dtype.itemsize) % 16 != 0:
        if skip_reasons is not None:
            skip_reasons.append(f"unaligned_M={intermediate}")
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
        g_full = torch.randn((n_tokens, wire_h), device=device, dtype=dtype, generator=gen) * 0.4
        g_in = g_full[:, :probe_h]
        if not use_gather_a:
            g_in = g_in.index_select(0, a_idx.long()).contiguous()
        w2 = torch.randn((probe_experts, probe_w, probe_h), device=device, dtype=dtype, generator=gen) * 0.3
        preact = torch.randn((total, 2 * probe_w), device=device, dtype=dtype, generator=gen) * 2.0
        score = torch.rand((total,), device=device, dtype=torch.float32, generator=gen) * 0.8 + 0.1
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, g_in, w2, preact, score))

    # Deterministic tanh-vs-erf discrimination case on backward recomputed postact/dgate.
    disc_offs, disc_cu, disc_idx, disc_g0, disc_w20, disc_pre0, disc_s0 = cases[0]
    disc_g = torch.zeros_like(disc_g0)
    disc_g[:, 0] = 1.0
    disc_w2 = torch.zeros_like(disc_w20)
    disc_w2[:, :, 0] = 1.0
    disc_pre = torch.empty_like(disc_pre0)
    disc_pre[:, :probe_w] = -2.6875
    disc_pre[:, probe_w:] = 64.0
    disc_s = torch.ones_like(disc_s0)
    _, disc_ap_tanh, _ = _ref_gemma4_dgeglu_concat(disc_g, disc_w2, disc_pre, disc_s, disc_offs, disc_idx)
    disc_ap_erf = (F.gelu(disc_pre[:, :probe_w].float(), approximate="none") * disc_pre[:, probe_w:].float()).to(dtype)

    rtol_act = 2e-2 if dtype == torch.bfloat16 else 5e-3
    atol_act = 8e-2 if dtype == torch.bfloat16 else 8e-3
    rtol_red = 3e-2 if dtype == torch.bfloat16 else 1e-2
    atol_red = 2e-1 if dtype == torch.bfloat16 else 2e-2
    # w2 is physically stored as [E, N=intermediate, K=hidden] contiguous -> b_kn=False directly.
    b_kn = False

    e_bench = max(2, min(num_experts, 64))
    counts_b = _skewed_bench_counts(e_bench, 32768)
    bench_total = sum(counts_b)
    bench_tokens = 6144 if e_bench >= 48 else 8192
    bench_offs = torch.tensor(counts_b, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    bench_cu = F.pad(bench_offs, (1, 0)).to(torch.int32)
    bench_idx = (
        ((torch.arange(bench_total, device=device, dtype=torch.int32) * 13) % bench_tokens).to(torch.int32)
        if use_gather_a
        else None
    )
    wire_h = ((hidden + 255) // 256) * 256
    bench_g_full = torch.randn((bench_tokens if use_gather_a else bench_total, wire_h), device=device, dtype=dtype)
    bench_g = bench_g_full[:, :hidden] if use_gather_a else bench_g_full[:, :hidden].contiguous()
    bench_w2 = torch.randn((e_bench, intermediate, hidden), device=device, dtype=dtype) * 0.02
    bench_pre = torch.randn((bench_total, 2 * intermediate), device=device, dtype=dtype)
    bench_score = torch.rand((bench_total,), device=device, dtype=torch.float32)
    bench_dh = torch.empty_like(bench_pre)
    bench_aprime = torch.empty((bench_total, intermediate), device=device, dtype=dtype)

    best: _ResolvedGemma4EpiOp | None = None
    for cfg_name, tm, tn, cm, cn, pp in _SM90_GEMMA4_EPI_TILE_SPECS:
        try:
            cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
            offs0, cu0, idx0, g0, w2_0, pre0, sc0 = cases[0]
            total0 = int(cu0[-1].item())
            dh0 = torch.empty_like(pre0)
            ap0 = torch.empty((total0, probe_w), device=device, dtype=dtype)
            epi0: dict[str, Any] = {
                "up": pre0[:, probe_w:],
                "dup": dh0[:, probe_w:],
                "postact": ap0,
                "score": sc0,
            }
            gemma4_dgeglu_concat_moe_mod._alloc_sinks(
                epi0, (total0,), probe_w, cfg, device, False, num_seqs=probe_experts
            )
            probe_plan = gemma4_dgeglu_concat_moe_mod.gemm(
                g0,
                w2_0,
                dh0[:, :probe_w],
                pre0[:, :probe_w],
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
                epi_vals: dict[str, Any] = {
                    "up": preact[:, probe_w:],
                    "dup": dh_buf[:, probe_w:],
                    "postact": ap_buf,
                    "score": score,
                }
                sinks = gemma4_dgeglu_concat_moe_mod._alloc_sinks(
                    epi_vals, (total,), probe_w, cfg, device, False, num_seqs=probe_experts
                )
                _run_gemm_epi_plan(
                    probe_plan,
                    g_in,
                    w2,
                    dh_buf[:, :probe_w],
                    preact[:, :probe_w],
                    epi_vals,
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                dscore = gemma4_dgeglu_concat_moe_mod._finalize_sink("dscore", sinks["dscore"], cu_offs, probe_plan)
                ref_dh, ref_ap, ref_ds = _ref_gemma4_dgeglu_concat(g_in, w2, preact, score, offs, a_idx)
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

            if parity_ok:
                d_total = int(disc_cu[-1].item())
                d_dh = torch.empty_like(disc_pre)
                d_ap = torch.empty((d_total, probe_w), device=device, dtype=dtype)
                d_epi: dict[str, Any] = {
                    "up": disc_pre[:, probe_w:],
                    "dup": d_dh[:, probe_w:],
                    "postact": d_ap,
                    "score": disc_s,
                }
                d_sinks = gemma4_dgeglu_concat_moe_mod._alloc_sinks(
                    d_epi, (d_total,), probe_w, cfg, device, False, num_seqs=probe_experts
                )
                _run_gemm_epi_plan(
                    probe_plan,
                    disc_g,
                    disc_w2,
                    d_dh[:, :probe_w],
                    disc_pre[:, :probe_w],
                    d_epi,
                    cu_seqlens_m=disc_cu,
                    A_idx=disc_idx,
                )
                _ = gemma4_dgeglu_concat_moe_mod._finalize_sink("dscore", d_sinks["dscore"], disc_cu, probe_plan)
                diff_tanh = (d_ap.float() - disc_ap_tanh.float()).abs().max().item()
                diff_erf = (d_ap.float() - disc_ap_erf.float()).abs().max().item()
                if (
                    not torch.isfinite(d_ap).all()
                    or diff_tanh > 1e-2
                    or (diff_erf < diff_tanh * 0.5 and diff_tanh > 2e-3)
                ):
                    parity_ok = False
                    fail_reason = f"non-tanh dGeGLU (diff_tanh={diff_tanh:.4g}, diff_erf={diff_erf:.4g})"

            if not parity_ok:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: {fail_reason}")
                continue

            # Compile and micro-benchmark at live Gemma 4 geometry.
            bench_epi: dict[str, Any] = {
                "up": bench_pre[:, intermediate:],
                "dup": bench_dh[:, intermediate:],
                "postact": bench_aprime,
                "score": bench_score,
            }
            bench_sinks = gemma4_dgeglu_concat_moe_mod._alloc_sinks(
                bench_epi, (bench_total,), intermediate, cfg, device, False, num_seqs=e_bench
            )
            live_plan = gemma4_dgeglu_concat_moe_mod.gemm(
                bench_g,
                bench_w2,
                bench_dh[:, :intermediate],
                bench_pre[:, :intermediate],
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

            def _run_bwd_bench(_plan=live_plan, _epi=bench_epi, _sinks=bench_sinks) -> None:
                _run_gemm_epi_plan(
                    _plan,
                    bench_g,
                    bench_w2,
                    bench_dh[:, :intermediate],
                    bench_pre[:, :intermediate],
                    _epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=bench_idx,
                )
                gemma4_dgeglu_concat_moe_mod._finalize_sink("dscore", _sinks["dscore"], bench_cu, _plan)

            med_us = _time_cuda_median_us(_run_bwd_bench, device=device)
            cand = _ResolvedGemma4EpiOp(
                mod=gemma4_dgeglu_concat_moe_mod,
                plan=live_plan,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                median_us=med_us,
            )
            if best is None or cand.median_us < best.median_us:
                best = cand
        except Exception as exc:
            if skip_reasons is not None:
                skip_reasons.append(f"{cfg_name}: {type(exc).__name__}: {exc}")
            continue
    return best


def resolve_gemma4_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int,
    hidden: int,
    intermediate: int,
    baseline_fc1_us: float | None = None,
    baseline_dx2_us: float | None = None,
) -> Gemma4QuackEpilogueBundle | None:
    """Resolve, parity-verify, and speed-gate SM90 fused QuACK tanh-GeGLU epilogues for Gemma 4."""
    if not supports_gemma4_quack_epilogue(device, dtype):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype, num_experts, hidden, intermediate)
    if key in _EPILOGUE_BUNDLE_CACHE:
        return _EPILOGUE_BUNDLE_CACHE[key]

    fwd_reasons: list[str] = []
    fwd_fc1 = _build_and_probe_fwd_split_op(
        use_gather_a=True,
        device=device,
        dtype=dtype,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        skip_reasons=fwd_reasons,
    )
    if fwd_fc1 is None:
        fwd_fc1 = _build_and_probe_fwd_split_op(
            use_gather_a=False,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            skip_reasons=fwd_reasons,
        )
    if fwd_fc1 is not None and baseline_fc1_us is not None and fwd_fc1.median_us >= baseline_fc1_us:
        fwd_reasons.append(f"slower({fwd_fc1.median_us:.0f}us>=base:{baseline_fc1_us:.0f}us)")
        fwd_fc1 = None

    bwd_reasons: list[str] = []
    bwd_dx2 = _build_and_probe_bwd_op(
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
            use_gather_a=False,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            skip_reasons=bwd_reasons,
        )
    if bwd_dx2 is not None and baseline_dx2_us is not None and bwd_dx2.median_us >= baseline_dx2_us:
        bwd_reasons.append(f"slower({bwd_dx2.median_us:.0f}us>=base:{baseline_dx2_us:.0f}us)")
        bwd_dx2 = None

    fwd_desc = (
        f"{'gather' if fwd_fc1.gate_op.use_gather_a else 'plain'}:{fwd_fc1.gate_op.config_name} "
        f"({fwd_fc1.median_us:.0f}us" + (f"<base:{baseline_fc1_us:.0f}us)" if baseline_fc1_us is not None else ")")
        if fwd_fc1 is not None
        else f"off({'; '.join(fwd_reasons[:2]) or 'skipped'})"
    )
    bwd_desc = (
        f"{'gather' if bwd_dx2.use_gather_a else 'plain'}:{bwd_dx2.config_name} "
        f"({bwd_dx2.median_us:.0f}us" + (f"<base:{baseline_dx2_us:.0f}us)" if baseline_dx2_us is not None else ")")
        if bwd_dx2 is not None
        else f"off({'; '.join(bwd_reasons[:2]) or 'skipped'})"
    )
    summary = f"fc1_epi={fwd_desc} | dx2_epi={bwd_desc}"
    bundle = Gemma4QuackEpilogueBundle(
        fwd_fc1=fwd_fc1,
        bwd_dx2=bwd_dx2,
        fwd_verified=fwd_fc1 is not None,
        bwd_verified=bwd_dx2 is not None,
        summary=summary,
    )
    if not bundle.fwd_verified and not bundle.bwd_verified:
        _EPILOGUE_BUNDLE_CACHE[key] = None
        if key not in _EPILOGUE_LOGGED and is_global_main_process():
            _EPILOGUE_LOGGED.add(key)
            logger.info(
                "Gemma4 QuACK fused SM90 tanh-GeGLU epilogue inactive on %s (E=%d, H=%d, M=%d): %s",
                dtype,
                num_experts,
                hidden,
                intermediate,
                summary,
            )
        return None
    _EPILOGUE_BUNDLE_CACHE[key] = bundle
    if key not in _EPILOGUE_LOGGED and is_global_main_process():
        _EPILOGUE_LOGGED.add(key)
        logger.info(
            "Gemma4 QuACK fused SM90 tanh-GeGLU epilogue active on %s (E=%d, H=%d, M=%d): %s",
            dtype,
            num_experts,
            hidden,
            intermediate,
            summary,
        )
    return bundle


def run_gemma4_fc1_geglu_epilogue(
    op: _ResolvedGemma4Fc1SplitOp,
    x: torch.Tensor,
    w1: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    preact_out: torch.Tensor | None = None,
    postact_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute split-FC1 + fused tanh-GeGLU on Gemma 4 concatenated ``w1 [E, H, 2M]``, returning ``(gate_up, gated)``."""
    n_sorted = int(a_idx_i32.shape[0]) if a_idx_i32 is not None else int(x.shape[0])
    two_m = int(w1.shape[-1])
    width = two_m // 2
    if n_sorted == 0:
        pre = preact_out if preact_out is not None else x.new_empty((0, two_m))
        post = postact_out if postact_out is not None else x.new_empty((0, width))
        return pre, post

    if op.gate_op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(x)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = x.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else x
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    w1_c = _ensure_quack_3d_row_major(w1)
    w1_gate = _ensure_quack_3d_row_major(w1_c[:, :, :width])
    w1_up = _ensure_quack_3d_row_major(w1_c[:, :, width:])
    b_up = w1_up if op.up_op.b_kn else w1_up.mT
    b_gate = w1_gate if op.gate_op.b_kn else w1_gate.mT

    half_aligned = (width * a_mat.element_size()) % 16 == 0
    use_pre_direct = (
        half_aligned
        and preact_out is not None
        and preact_out.is_contiguous()
        and tuple(preact_out.shape) == (n_sorted, two_m)
        and preact_out.data_ptr() % 16 == 0
    )
    use_post_direct = (
        postact_out is not None
        and postact_out.is_contiguous()
        and tuple(postact_out.shape) == (n_sorted, width)
        and postact_out.data_ptr() % 16 == 0
    )
    post_buf = postact_out if use_post_direct else a_mat.new_empty((n_sorted, width))

    if half_aligned:
        pre_buf = preact_out if use_pre_direct else a_mat.new_empty((n_sorted, two_m))
        d_gate = pre_buf[:, :width]
        d_up = pre_buf[:, width:]
        _run_gemm_epi_plan(
            op.up_op.plan,
            a_mat,
            b_up,
            d_up,
            None,
            {},
            cu_seqlens_m=cu_i32,
            A_idx=idx_arg,
        )
        _run_gemm_epi_plan(
            op.gate_op.plan,
            a_mat,
            b_gate,
            d_gate,
            d_up,
            {"postact": post_buf},
            cu_seqlens_m=cu_i32,
            A_idx=idx_arg,
        )
    else:
        d_up = a_mat.new_empty((n_sorted, width))
        d_gate = a_mat.new_empty((n_sorted, width))
        _run_gemm_epi_plan(
            op.up_op.plan,
            a_mat,
            b_up,
            d_up,
            None,
            {},
            cu_seqlens_m=cu_i32,
            A_idx=idx_arg,
        )
        _run_gemm_epi_plan(
            op.gate_op.plan,
            a_mat,
            b_gate,
            d_gate,
            d_up,
            {"postact": post_buf},
            cu_seqlens_m=cu_i32,
            A_idx=idx_arg,
        )
        pre_buf = torch.cat((d_gate, d_up), dim=-1)

    if preact_out is not None and not use_pre_direct:
        preact_out.copy_(pre_buf)
        pre_buf = preact_out
    if postact_out is not None and not use_post_direct:
        postact_out.copy_(post_buf)
        post_buf = postact_out
    return pre_buf, post_buf


def run_gemma4_dx2_dgeglu_epilogue(
    op: _ResolvedGemma4EpiOp,
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    sorted_weights: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    *,
    dh_out: torch.Tensor | None = None,
    a_prime_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused SM90 ``dO @ W2^T`` + tanh-dGeGLU + ``a_prime`` + ``dscore`` on Gemma 4 concatenated layout,
    returning ``(dh, dscore, a_prime)``."""
    num_experts = int(w2.shape[0])
    width = int(w2.shape[1])
    two_m = 2 * width
    n_sorted = int(preact.shape[0])
    if n_sorted == 0:
        dh = dh_out if dh_out is not None else preact.new_empty((0, two_m))
        ap = a_prime_out if a_prime_out is not None else preact.new_empty((0, width))
        ds = torch.empty((0,), device=preact.device, dtype=torch.float32)
        return dh, ds, ap

    if op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(grad_out)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = grad_out.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else grad_out
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    w2_c = _ensure_quack_3d_row_major(w2)
    b_mat = w2_c.transpose(-1, -2) if op.b_kn else w2_c
    preact_c = _ensure_quack_2d_row_major(preact)
    gate_in = _ensure_quack_2d_row_major(preact_c[:, :width])
    up_in = _ensure_quack_2d_row_major(preact_c[:, width:])

    half_aligned = (width * preact_c.element_size()) % 16 == 0
    use_dh_direct = (
        half_aligned
        and dh_out is not None
        and dh_out.is_contiguous()
        and tuple(dh_out.shape) == (n_sorted, two_m)
        and dh_out.data_ptr() % 16 == 0
    )
    use_ap_direct = (
        a_prime_out is not None
        and a_prime_out.is_contiguous()
        and tuple(a_prime_out.shape) == (n_sorted, width)
        and a_prime_out.data_ptr() % 16 == 0
    )
    ap = a_prime_out if use_ap_direct else preact_c.new_empty((n_sorted, width))
    score_f32 = (
        sorted_weights
        if (sorted_weights.dtype is torch.float32 and sorted_weights.is_contiguous())
        else sorted_weights.to(dtype=torch.float32).contiguous()
    )

    if half_aligned:
        dh = dh_out if use_dh_direct else preact_c.new_empty((n_sorted, two_m))
        d_gate = dh[:, :width]
        d_up = dh[:, width:]
    else:
        dh = None
        d_gate = preact_c.new_empty((n_sorted, width))
        d_up = preact_c.new_empty((n_sorted, width))

    epi_vals: dict[str, Any] = {
        "up": up_in,
        "dup": d_up,
        "postact": ap,
        "score": score_f32,
    }
    sinks = op.mod._alloc_sinks(epi_vals, (n_sorted,), width, op.config, preact_c.device, False, num_seqs=num_experts)
    _run_gemm_epi_plan(
        op.plan,
        a_mat,
        b_mat,
        d_gate,
        gate_in,
        epi_vals,
        cu_seqlens_m=cu_i32,
        A_idx=idx_arg,
    )
    dscore = op.mod._finalize_sink("dscore", sinks["dscore"], cu_i32, op.plan).reshape(-1)
    if dh is None:
        dh = torch.cat((d_gate, d_up), dim=-1)
    if dh_out is not None and not use_dh_direct:
        dh_out.copy_(dh)
        dh = dh_out
    if a_prime_out is not None and not use_ap_direct:
        a_prime_out.copy_(ap)
        ap = a_prime_out
    return dh, dscore, ap
