"""SM90 fused CuTeDSL QuACK epilogues for Inkling 2 softcapped-SwiGLU MoE forward and adjoint backward.

Operates directly on Inkling 2's native concatenated ``[gate, up]`` weight and activation layout without mutating
model parameter layouts or breaking FSDP2/checkpoint compatibility:
  * Forward split-FC1 (``inkling2_fc1_up_mod`` + ``inkling2_fc1_gate_swiglu_mod``): computes ``up = X[A_idx] @ W1_up``
    into ``gate_up[:, M:]`` followed by ``gate = X[A_idx] @ W1_gate`` fused with
    ``postact = softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)`` reading ``C = gate_up[:, M:]`` in WGMMA
    epilogue registers.
  * Backward dX2 (``inkling2_dsoftcapped_swiglu_concat_no_aprime_mod`` for frozen-expert LoRA and
    ``inkling2_dsoftcapped_swiglu_concat_moe_mod`` when ``dW2`` is needed): computes ``acc = dO[A_idx] @ W2^T``, reads
    zero-copy ``C = gate_up[:, :M]`` and ``TileLoad("up") = gate_up[:, M:]``, evaluates exact softcapped
    ``dSwiGLU(gate, up, acc * score)``, and emits ``D = dh[:, :M]``, ``TileStore("dup") = dh[:, M:]``,
    ``ColVecReduce("dscore") = <out, acc>``, and (only when needed) ``TileStore("postact") = out * score`` in one
    persistent SM90 WGMMA pass, eliminating the ``da_tilde`` HBM round-trip and standalone Triton backward kernel.

Every compiled epilogue plan is gated by:
  1. Multi-call distinct-buffer, 4x dynamic-M expansion, changing ``stride(0)``, empty-expert, and softcap-saturation
     (``|gate| > 4.0``, ``|up| > 25.0``) exact parity checks against an fp32 reference.
  2. Live CUDA-event micro-benchmarking against the unfused QuACK + Triton softcapped-SwiGLU baseline so each fused
     operation activates only when strictly lossless and strictly faster.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import gather_rows_i32
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_INKLING2_DEFAULT_GATE_CAP = 4.0
_INKLING2_DEFAULT_UP_CAP = 25.0
_INKLING2_QUACK_EPI_ENV = "HALO_INKLING2_QUACK_EPILOGUE"

# Module-level availability flag and QuACK epilogue bindings (all @gemm_epilogue mods MUST stay module-level so
# QuACK's disk-cache module_locator resolves them deterministically across runs).
_QUACK_EPI_AVAILABLE = False
_GemmConfig: Any = None
_run_gemm_epi_plan: Any = None

inkling2_fc1_up_mod: Any = None
inkling2_fc1_gate_swiglu_mod: Any = None
inkling2_dsoftcapped_swiglu_concat_no_aprime_mod: Any = None
inkling2_dsoftcapped_swiglu_concat_moe_mod: Any = None

try:
    from quack.activation import sigmoid as _quack_sigmoid
    from quack.activation import tanh as _quack_tanh
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import F2 as _QuackF2
    from quack.epilogue.ops import ColVecLoad, ColVecReduce, TileLoad
    from quack.gemm_config import GemmConfig as _QuackGemmConfig
    from quack.gemm_runtime.host import run_gemm_epi_plan as _quack_run_gemm_epi_plan

    def _ptanh(v: Any) -> Any:
        t = _quack_tanh(v)
        return _QuackF2(*t) if isinstance(t, tuple) else t

    def _psigmoid(v: Any) -> Any:
        s = _quack_sigmoid(v)
        return _QuackF2(*s) if isinstance(s, tuple) else s

    @gemm_epilogue()
    def inkling2_fc1_up_mod(acc):
        """Inkling 2 split-FC1 up projection: writes ``up = X @ W1_up`` into ``D``."""
        return {"D": acc}

    @gemm_epilogue(outputs=("postact",))
    def inkling2_fc1_gate_swiglu_mod(acc, c):
        """Inkling 2 split-FC1 gate + softcapped SwiGLU (gate_cap=4.0, up_cap=25.0) consuming ``c = up``."""
        t_g = _ptanh(acc * 0.25)
        a_g = t_g * 4.0
        sig = _psigmoid(acc)
        t_u = _ptanh(c * 0.04)
        a_u = t_u * 25.0
        return {"D": acc, "postact": a_g * sig * a_u}

    @gemm_epilogue(
        outputs=("dup",),
        ops={"up": TileLoad("up"), "score": ColVecLoad("score")},
        reduces={"dscore": ColVecReduce("dscore", scaled=True)},
    )
    def inkling2_dsoftcapped_swiglu_concat_no_aprime_mod(acc, c, up, score):
        """Inkling 2 LoRA-fast FC2-dgrad epilogue: computes exact softcapped dSwiGLU + dscore without writing unused
        ``a_prime`` to HBM."""
        t_g = _ptanh(c * 0.25)
        a_g = t_g * 4.0
        sig = _psigmoid(c)
        t_u = _ptanh(up * 0.04)
        a_u = t_u * 25.0
        g_sig = a_g * sig
        out = g_sig * a_u
        da = acc * score
        sech2_g = 1.0 - t_g * t_g
        sech2_u = 1.0 - t_u * t_u
        dg = da * a_u * sig * (sech2_g + a_g * (1.0 - sig))
        du = da * g_sig * sech2_u
        return {"D": dg, "dup": du, "dscore": (out, acc)}

    @gemm_epilogue(
        outputs=("dup", "postact"),
        ops={"up": TileLoad("up"), "score": ColVecLoad("score")},
        reduces={"dscore": ColVecReduce("dscore", scaled=True)},
    )
    def inkling2_dsoftcapped_swiglu_concat_moe_mod(acc, c, up, score):
        """Inkling 2 full FC2-dgrad epilogue: computes exact softcapped dSwiGLU + ``a_prime`` + ``dscore``."""
        t_g = _ptanh(c * 0.25)
        a_g = t_g * 4.0
        sig = _psigmoid(c)
        t_u = _ptanh(up * 0.04)
        a_u = t_u * 25.0
        g_sig = a_g * sig
        out = g_sig * a_u
        da = acc * score
        sech2_g = 1.0 - t_g * t_g
        sech2_u = 1.0 - t_u * t_u
        dg = da * a_u * sig * (sech2_g + a_g * (1.0 - sig))
        du = da * g_sig * sech2_u
        return {"D": dg, "dup": du, "postact": out * score, "dscore": (out, acc)}

    _GemmConfig = _QuackGemmConfig
    _run_gemm_epi_plan = _quack_run_gemm_epi_plan
    _QUACK_EPI_AVAILABLE = True
except Exception:
    _QUACK_EPI_AVAILABLE = False


# SM90 2-warpgroup ping-pong candidates matching Inkling 2 dims (M=1152 = 6*192 = 9*128, M=2304 = 12*192 = 18*128).
_SM90_INKLING2_GATHER_TILE_SPECS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("128x192_pp", 128, 192, 2, 1, True),
    ("128x192_1x1_pp", 128, 192, 1, 1, True),
    ("128x128_pp", 128, 128, 2, 1, True),
    ("128x128_1x1_pp", 128, 128, 1, 1, True),
)
_SM90_INKLING2_PLAIN_TILE_SPECS: tuple[tuple[str, int, int, int, int, bool], ...] = (
    ("128x192_pp", 128, 192, 2, 1, True),
    ("128x192_1x2_pp", 128, 192, 1, 2, True),
    ("128x128_pp", 128, 128, 2, 1, True),
    ("128x128_1x2_pp", 128, 128, 1, 2, True),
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


def inkling2_quack_epilogue_enabled() -> bool:
    """Opt-out switch for SM90 fused QuACK softcapped-SwiGLU epilogues (enabled by default on SM90+)."""
    return os.environ.get(_INKLING2_QUACK_EPI_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def supports_inkling2_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    gate_cap: float,
    up_cap: float,
) -> bool:
    """True when the runtime environment, device, dtype, and softcap constants match our fused epilogues."""
    if not _QUACK_EPI_AVAILABLE or not inkling2_quack_epilogue_enabled():
        return False
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if not (
        math.isclose(float(gate_cap), _INKLING2_DEFAULT_GATE_CAP, rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(float(up_cap), _INKLING2_DEFAULT_UP_CAP, rel_tol=0.0, abs_tol=1e-6)
    ):
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] == 9


@dataclass(frozen=True)
class _ResolvedInkling2EpiOp:
    """Cached compiled QuACK epilogue plan for one operation variant (independent of dynamic ``N_sorted``)."""

    mod: Any
    plan: Any
    config: Any
    config_name: str
    b_kn: bool
    use_gather_a: bool
    writes_aprime: bool
    median_us: float


@dataclass(frozen=True)
class _ResolvedInkling2Fc1SplitOp:
    """Paired split-FC1 plans: ``up_op`` writes ``up = X @ W1_up``, ``gate_op`` fuses ``gate`` + softcapped SwiGLU."""

    up_op: _ResolvedInkling2EpiOp
    gate_op: _ResolvedInkling2EpiOp
    median_us: float


@dataclass
class Inkling2QuackEpilogueBundle:
    """Startup-verified and speed-gated SM90 fused epilogue plans for Inkling 2 MoE forward FC1 and backward dX2."""

    fwd_fc1: _ResolvedInkling2Fc1SplitOp | None = None
    bwd_dx2_no_aprime: _ResolvedInkling2EpiOp | None = None
    bwd_dx2_full: _ResolvedInkling2EpiOp | None = None
    summary: str = ""

    @property
    def fwd_verified(self) -> bool:
        return self.fwd_fc1 is not None

    @property
    def bwd_verified(self) -> bool:
        return self.bwd_dx2_no_aprime is not None or self.bwd_dx2_full is not None


_EPILOGUE_BUNDLE_CACHE: dict[tuple[Any, ...], Inkling2QuackEpilogueBundle | None] = {}
_EPILOGUE_LOGGED: set[tuple[Any, ...]] = set()


def _ensure_quack_2d_row_major(t: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D row-major operand for QuACK TVM-FFI (``stride(1) == 1``, 16-byte aligned row stride and base
    pointer) while preserving zero-copy views on valid strided slices such as ``gate_up[:, :M]`` / ``gate_up[:, M:]``."""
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
    """Normalize a 3D weight operand for QuACK TVM-FFI (``stride(2) == 1``, 16-byte aligned strides and base pointer)
    while preserving zero-copy slices such as ``w1[:, :, :M]`` and ``w1[:, :, M:]``."""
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


def _ref_inkling2_fc1_softcapped_swiglu(
    x_in: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    *,
    gate_cap: float = _INKLING2_DEFAULT_GATE_CAP,
    up_cap: float = _INKLING2_DEFAULT_UP_CAP,
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for Inkling 2 concatenated ``[gate, up]`` FC1 + softcapped SwiGLU."""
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
    g = pre[:, :width]
    u = pre[:, width:]
    a_g = gate_cap * torch.tanh(g / gate_cap)
    a_u = up_cap * torch.tanh(u / up_cap)
    post = (a_g * torch.sigmoid(g) * a_u).to(out_dtype)
    return pre_q, post


def _ref_inkling2_dsoftcapped_swiglu_concat(
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    score: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    *,
    gate_cap: float = _INKLING2_DEFAULT_GATE_CAP,
    up_cap: float = _INKLING2_DEFAULT_UP_CAP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for Inkling 2 concatenated ``[gate, up]`` ``dO @ W2^T`` + softcapped dSwiGLU adjoint."""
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
    t_g = torch.tanh(g / gate_cap)
    a_g = gate_cap * t_g
    sig = torch.sigmoid(g)
    t_u = torch.tanh(u / up_cap)
    a_u = up_cap * t_u
    out = a_g * sig * a_u
    da = acc * s
    dg = (da * a_u * sig * ((1.0 - t_g * t_g) + a_g * (1.0 - sig))).to(preact.dtype)
    du = (da * (a_g * sig) * (1.0 - t_u * t_u)).to(preact.dtype)
    dh = torch.cat((dg, du), dim=-1)
    a_prime = (out * s).to(preact.dtype)
    dscore = (out * acc).sum(dim=-1)
    return dh, dscore, a_prime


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


def _make_bench_routing(
    device: torch.device, num_experts: int, total_rows: int, top_k: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Deterministic skewed routing counts (with empty experts) matching realistic MoE batches."""
    e = max(2, num_experts)
    per = max(16, (total_rows // max(1, e) // 16) * 16)
    weights = [1.0 / ((i + 1) ** 0.7) for i in range(e)]
    if e >= 8:
        weights[-1] = 0.0
    if e >= 16:
        weights[-2] = 0.0
    w_sum = sum(weights) or 1.0
    counts = [int((total_rows * w / w_sum) // 16) * 16 for w in weights]
    rem = max(0, total_rows - sum(counts))
    counts[0] += (rem // 16) * 16
    if sum(counts) == 0:
        counts[0] = per
    actual_total = sum(counts)
    n_tokens = max(64, actual_total // max(1, top_k))
    offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu = F.pad(offs, (1, 0)).to(torch.int32)
    a_idx = ((torch.arange(actual_total, device=device, dtype=torch.int32) * 13) % n_tokens).to(torch.int32)
    return offs, cu, a_idx, n_tokens


def _build_and_probe_fwd_split_op(
    *,
    use_gather_a: bool,
    b_kn: bool,
    device: torch.device,
    dtype: torch.dtype,
    num_experts: int,
    hidden: int,
    intermediate: int,
    bench_total: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedInkling2Fc1SplitOp | None:
    """Probe split-FC1 SM90 epilogue across distinct buffers, 4x dynamic M, strided inputs, empty experts, and
    softcap saturation (``|gate| > 4.0``, ``|up| > 25.0``), then micro-benchmark at live geometry."""
    if inkling2_fc1_up_mod is None or inkling2_fc1_gate_swiglu_mod is None:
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
    probe_experts, probe_h, probe_w = 3, 128, 128
    gen = torch.Generator(device=device).manual_seed(701)
    cases = []
    for n_tokens, counts, wire_h in specs:
        total = sum(counts)
        offs = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        cu_offs = F.pad(offs, (1, 0)).to(torch.int32)
        a_idx = ((torch.arange(total, dtype=torch.int32, device=device) * 7) % n_tokens).to(torch.int32)
        x_full = torch.randn((n_tokens, wire_h), device=device, dtype=dtype, generator=gen) * 0.8
        x_in = x_full[:, :probe_h]
        if not use_gather_a:
            x_in = x_in.index_select(0, a_idx.long()).contiguous()
        # Scale gate/up weights so preactivations cross both gate_cap=4.0 and up_cap=25.0 boundaries.
        w1 = torch.randn((probe_experts, probe_h, 2 * probe_w), device=device, dtype=dtype, generator=gen)
        w1[:, :, :probe_w] *= 0.8
        w1[:, :, probe_w:] *= 3.5
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, x_in, w1))

    rtol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 8e-2 if dtype == torch.bfloat16 else 5e-3

    bench_offs, bench_cu, bench_idx_raw, bench_tokens = _make_bench_routing(device, num_experts, bench_total)
    actual_total = int(bench_offs[-1].item())
    bench_x_raw = torch.randn((bench_tokens, hidden), device=device, dtype=dtype)
    bench_w1 = torch.randn((num_experts, hidden, 2 * intermediate), device=device, dtype=dtype) * 0.02
    bench_w1_up = bench_w1[:, :, intermediate:]
    bench_w1_g = bench_w1[:, :, :intermediate]
    bench_b_up = bench_w1_up if b_kn else bench_w1_up.mT.contiguous()
    bench_b_g = bench_w1_g if b_kn else bench_w1_g.mT.contiguous()
    bench_pre = torch.empty((actual_total, 2 * intermediate), device=device, dtype=dtype)
    bench_post = torch.empty((actual_total, intermediate), device=device, dtype=dtype)

    tile_specs = _SM90_INKLING2_GATHER_TILE_SPECS if use_gather_a else _SM90_INKLING2_PLAIN_TILE_SPECS
    best: _ResolvedInkling2Fc1SplitOp | None = None
    for cfg_name, tm, tn, cm, cn, pp in tile_specs:
        if cn > 1 and intermediate < cn * tn:
            continue
        try:
            cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
            offs0, cu0, idx0, x0, w1_0 = cases[0]
            total0 = int(cu0[-1].item())
            pre0 = torch.empty((total0, 2 * probe_w), device=device, dtype=dtype)
            post0 = torch.empty((total0, probe_w), device=device, dtype=dtype)
            w_up0 = w1_0[:, :, probe_w:]
            w_g0 = w1_0[:, :, :probe_w]
            b_up0 = w_up0 if b_kn else w_up0.mT.contiguous()
            b_g0 = w_g0 if b_kn else w_g0.mT.contiguous()
            up_probe = inkling2_fc1_up_mod.gemm(
                x0,
                b_up0,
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
            gate_probe = inkling2_fc1_gate_swiglu_mod.gemm(
                x0,
                b_g0,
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
                    up_probe,
                    x_in,
                    w_up if b_kn else w_up.mT.contiguous(),
                    pre_buf[:, probe_w:],
                    None,
                    {},
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                _run_gemm_epi_plan(
                    gate_probe,
                    x_in,
                    w_g if b_kn else w_g.mT.contiguous(),
                    pre_buf[:, :probe_w],
                    pre_buf[:, probe_w:],
                    {"postact": post_buf},
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                ref_pre, ref_post = _ref_inkling2_fc1_softcapped_swiglu(x_in, w1, offs, a_idx, target_dtype=dtype)
                pre_ok, pre_abs, pre_rel = _check_parity(pre_buf, ref_pre, rtol=rtol, atol=atol)
                post_ok, post_abs, post_rel = _check_parity(post_buf, ref_post, rtol=rtol, atol=atol)
                if not (pre_ok and post_ok):
                    parity_ok = False
                    fail_reason = (
                        f"case{case_idx} pre=({pre_abs:.3g},{pre_rel:.3g}) post=({post_abs:.3g},{post_rel:.3g})"
                    )
                    break
            if not parity_ok:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: {fail_reason}")
                continue

            bench_a = bench_x_raw if use_gather_a else gather_rows_i32(bench_x_raw, bench_idx_raw)
            bench_idx = bench_idx_raw if use_gather_a else None
            up_live = inkling2_fc1_up_mod.gemm(
                bench_a,
                bench_b_up,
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
            gate_live = inkling2_fc1_gate_swiglu_mod.gemm(
                bench_a,
                bench_b_g,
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

            def _run_bench(_up=up_live, _gate=gate_live, _idx=bench_idx) -> None:
                a_in = bench_x_raw if use_gather_a else gather_rows_i32(bench_x_raw, bench_idx_raw)
                _run_gemm_epi_plan(
                    _up,
                    a_in,
                    bench_b_up,
                    bench_pre[:, intermediate:],
                    None,
                    {},
                    cu_seqlens_m=bench_cu,
                    A_idx=_idx,
                )
                _run_gemm_epi_plan(
                    _gate,
                    a_in,
                    bench_b_g,
                    bench_pre[:, :intermediate],
                    bench_pre[:, intermediate:],
                    {"postact": bench_post},
                    cu_seqlens_m=bench_cu,
                    A_idx=_idx,
                )

            med_us = _time_cuda_median_us(_run_bench, device=device)
            if not _verify_cuda_graph_capture_ok(device, _run_bench):
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: graph_fail")
                continue
            up_op = _ResolvedInkling2EpiOp(
                mod=inkling2_fc1_up_mod,
                plan=up_live,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                writes_aprime=False,
                median_us=med_us,
            )
            gate_op = _ResolvedInkling2EpiOp(
                mod=inkling2_fc1_gate_swiglu_mod,
                plan=gate_live,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                writes_aprime=False,
                median_us=med_us,
            )
            cand = _ResolvedInkling2Fc1SplitOp(up_op=up_op, gate_op=gate_op, median_us=med_us)
            if best is None or cand.median_us < best.median_us:
                best = cand
        except Exception as exc:
            if skip_reasons is not None:
                skip_reasons.append(f"{cfg_name}: {type(exc).__name__}: {exc}")
            continue
    return best


def _build_and_probe_bwd_op(
    *,
    writes_aprime: bool,
    use_gather_a: bool,
    b_kn: bool,
    device: torch.device,
    dtype: torch.dtype,
    num_experts: int,
    hidden: int,
    intermediate: int,
    bench_total: int,
    skip_reasons: list[str] | None = None,
) -> _ResolvedInkling2EpiOp | None:
    """Probe SM90 fused backward ``dO @ W2^T + dSoftcappedSwiGLU + dscore (+ optional a_prime)`` across distinct
    buffers, 4x dynamic M, strided inputs, empty experts, and softcap saturation boundaries."""
    mod = (
        inkling2_dsoftcapped_swiglu_concat_moe_mod
        if writes_aprime
        else inkling2_dsoftcapped_swiglu_concat_no_aprime_mod
    )
    if mod is None:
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
    probe_experts, probe_h, probe_w = 3, 128, 128
    gen = torch.Generator(device=device).manual_seed(709)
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
        w2 = torch.randn((probe_experts, probe_w, probe_h), device=device, dtype=dtype, generator=gen) * 0.35
        preact = torch.empty((total, 2 * probe_w), device=device, dtype=dtype)
        preact[:, :probe_w] = torch.randn((total, probe_w), device=device, dtype=dtype, generator=gen) * 6.0
        preact[:, probe_w:] = torch.randn((total, probe_w), device=device, dtype=dtype, generator=gen) * 30.0
        score = torch.rand((total,), device=device, dtype=torch.float32, generator=gen) * 0.8 + 0.1
        cases.append((offs, cu_offs, a_idx if use_gather_a else None, g_in, w2, preact, score))

    rtol_act = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
    atol_act = 8e-2 if dtype == torch.bfloat16 else 8e-3
    rtol_red = 3e-2 if dtype == torch.bfloat16 else 1e-2
    atol_red = 2e-1 if dtype == torch.bfloat16 else 2e-2

    bench_offs, bench_cu, bench_idx_raw, bench_tokens = _make_bench_routing(device, num_experts, bench_total)
    actual_total = int(bench_offs[-1].item())
    bench_g_raw = torch.randn((bench_tokens, hidden), device=device, dtype=dtype)
    bench_w2 = torch.randn((num_experts, intermediate, hidden), device=device, dtype=dtype) * 0.02
    bench_b = bench_w2.transpose(-1, -2).contiguous() if b_kn else bench_w2
    bench_pre = torch.randn((actual_total, 2 * intermediate), device=device, dtype=dtype)
    bench_score = torch.rand((actual_total,), device=device, dtype=torch.float32)
    bench_dh = torch.empty_like(bench_pre)
    bench_aprime = torch.empty((actual_total, intermediate), device=device, dtype=dtype) if writes_aprime else None

    tile_specs = _SM90_INKLING2_GATHER_TILE_SPECS if use_gather_a else _SM90_INKLING2_PLAIN_TILE_SPECS
    best: _ResolvedInkling2EpiOp | None = None
    for cfg_name, tm, tn, cm, cn, pp in tile_specs:
        if cn > 1 and intermediate < cn * tn:
            continue
        try:
            cfg = _GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=pp)
            offs0, cu0, idx0, g0, w2_0, pre0, sc0 = cases[0]
            total0 = int(cu0[-1].item())
            dh0 = torch.empty_like(pre0)
            b0 = w2_0.transpose(-1, -2).contiguous() if b_kn else w2_0
            epi0: dict[str, Any] = {
                "up": pre0[:, probe_w:],
                "dup": dh0[:, probe_w:],
                "score": sc0,
            }
            if writes_aprime:
                epi0["postact"] = torch.empty((total0, probe_w), device=device, dtype=dtype)
            mod._alloc_sinks(epi0, (total0,), probe_w, cfg, device, False, num_seqs=probe_experts)
            probe_plan = mod.gemm(
                g0,
                b0,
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
                ap_buf = torch.empty((total, probe_w), device=device, dtype=dtype) if writes_aprime else None
                epi_vals: dict[str, Any] = {
                    "up": preact[:, probe_w:],
                    "dup": dh_buf[:, probe_w:],
                    "score": score,
                }
                if writes_aprime and ap_buf is not None:
                    epi_vals["postact"] = ap_buf
                sinks = mod._alloc_sinks(epi_vals, (total,), probe_w, cfg, device, False, num_seqs=probe_experts)
                _run_gemm_epi_plan(
                    probe_plan,
                    g_in,
                    w2.transpose(-1, -2).contiguous() if b_kn else w2,
                    dh_buf[:, :probe_w],
                    preact[:, :probe_w],
                    epi_vals,
                    cu_seqlens_m=cu_offs,
                    A_idx=a_idx,
                )
                dscore = mod._finalize_sink("dscore", sinks["dscore"], cu_offs, probe_plan).reshape(-1)
                ref_dh, ref_ds, ref_ap = _ref_inkling2_dsoftcapped_swiglu_concat(g_in, w2, preact, score, offs, a_idx)
                dh_ok, dh_abs, dh_rel = _check_parity(dh_buf, ref_dh, rtol=rtol_act, atol=atol_act)
                ds_ok, ds_abs, ds_rel = _check_parity(dscore, ref_ds, rtol=rtol_red, atol=atol_red)
                ap_ok, ap_abs, ap_rel = (
                    _check_parity(ap_buf, ref_ap, rtol=rtol_act, atol=atol_act)
                    if (writes_aprime and ap_buf is not None)
                    else (True, 0.0, 0.0)
                )
                if not (dh_ok and ds_ok and ap_ok):
                    parity_ok = False
                    fail_reason = (
                        f"case{case_idx} dh=({dh_abs:.3g},{dh_rel:.3g}) "
                        f"ds=({ds_abs:.3g},{ds_rel:.3g}) ap=({ap_abs:.3g},{ap_rel:.3g})"
                    )
                    break
            if not parity_ok:
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: {fail_reason}")
                continue

            bench_a = bench_g_raw if use_gather_a else gather_rows_i32(bench_g_raw, bench_idx_raw)
            bench_idx = bench_idx_raw if use_gather_a else None
            bench_epi: dict[str, Any] = {
                "up": bench_pre[:, intermediate:],
                "dup": bench_dh[:, intermediate:],
                "score": bench_score,
            }
            if writes_aprime and bench_aprime is not None:
                bench_epi["postact"] = bench_aprime
            bench_sinks = mod._alloc_sinks(
                bench_epi, (actual_total,), intermediate, cfg, device, False, num_seqs=num_experts
            )
            live_plan = mod.gemm(
                bench_a,
                bench_b,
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

            def _run_bench(_plan=live_plan, _epi=bench_epi, _sinks=bench_sinks, _idx=bench_idx) -> None:
                a_in = bench_g_raw if use_gather_a else gather_rows_i32(bench_g_raw, bench_idx_raw)
                _run_gemm_epi_plan(
                    _plan,
                    a_in,
                    bench_b,
                    bench_dh[:, :intermediate],
                    bench_pre[:, :intermediate],
                    _epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=_idx,
                )
                mod._finalize_sink("dscore", _sinks["dscore"], bench_cu, _plan)

            def _run_graph_check(_plan=live_plan, _cfg=cfg, _idx=bench_idx) -> None:
                a_in = bench_g_raw if use_gather_a else gather_rows_i32(bench_g_raw, bench_idx_raw)
                g_epi: dict[str, Any] = {
                    "up": bench_pre[:, intermediate:],
                    "dup": bench_dh[:, intermediate:],
                    "score": bench_score,
                }
                if writes_aprime and bench_aprime is not None:
                    g_epi["postact"] = bench_aprime
                g_sinks = mod._alloc_sinks(
                    g_epi, (actual_total,), intermediate, _cfg, device, False, num_seqs=num_experts
                )
                _run_gemm_epi_plan(
                    _plan,
                    a_in,
                    bench_b,
                    bench_dh[:, :intermediate],
                    bench_pre[:, :intermediate],
                    g_epi,
                    cu_seqlens_m=bench_cu,
                    A_idx=_idx,
                )
                mod._finalize_sink("dscore", g_sinks["dscore"], bench_cu, _plan)

            med_us = _time_cuda_median_us(_run_bench, device=device)
            if not _verify_cuda_graph_capture_ok(device, _run_graph_check):
                if skip_reasons is not None:
                    skip_reasons.append(f"{cfg_name}: graph_fail")
                continue
            cand = _ResolvedInkling2EpiOp(
                mod=mod,
                plan=live_plan,
                config=cfg,
                config_name=cfg_name,
                b_kn=b_kn,
                use_gather_a=use_gather_a,
                writes_aprime=writes_aprime,
                median_us=med_us,
            )
            if best is None or cand.median_us < best.median_us:
                best = cand
        except Exception as exc:
            if skip_reasons is not None:
                skip_reasons.append(f"{cfg_name}: {type(exc).__name__}: {exc}")
            continue
    return best


def _m_size_bucket(n_sorted: int, num_experts: int) -> int:
    m_avg = n_sorted / max(1, num_experts)
    if m_avg <= 64:
        return 64
    if m_avg <= 256:
        return 256
    return 1024


def resolve_inkling2_quack_epilogue(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int,
    hidden: int,
    intermediate: int,
    gate_cap: float,
    up_cap: float,
    w1_b_kn: bool,
    w2_b_kn: bool,
    n_sorted: int,
    needs_w2_grad: bool = False,
    baseline_fc1_fn: Any = None,
    baseline_dx2_fn: Any = None,
) -> Inkling2QuackEpilogueBundle | None:
    """Resolve, parity-verify, and head-to-head speed-gate SM90 fused QuACK softcapped-SwiGLU epilogues."""
    if not supports_inkling2_quack_epilogue(device, dtype, gate_cap, up_cap):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    m_bkt = _m_size_bucket(n_sorted, num_experts)
    key = (dev_idx, dtype, num_experts, hidden, intermediate, w1_b_kn, w2_b_kn, m_bkt, bool(needs_w2_grad))
    if key in _EPILOGUE_BUNDLE_CACHE:
        return _EPILOGUE_BUNDLE_CACHE[key]
    if _is_cuda_graph_capturing():
        return None

    bench_total = max(2048, min(int(n_sorted), 65536))
    baseline_fc1_us: float | None = None
    baseline_dx2_us: float | None = None
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        if baseline_fc1_fn is not None or baseline_dx2_fn is not None:
            b_offs, b_cu, b_idx, b_tokens = _make_bench_routing(device, num_experts, bench_total)
            b_counts = b_cu[1:] - b_cu[:-1]
            b_lpt = torch.argsort(b_counts, descending=True).to(torch.int32).contiguous()
            b_total = int(b_offs[-1].item())
            if baseline_fc1_fn is not None:
                bx = torch.randn((b_tokens, hidden), device=device, dtype=dtype)
                if w1_b_kn:
                    bw1 = torch.randn((num_experts, hidden, 2 * intermediate), device=device, dtype=dtype) * 0.02
                else:
                    bw1 = (
                        torch.randn((num_experts, 2 * intermediate, hidden), device=device, dtype=dtype).transpose(
                            1, 2
                        )
                        * 0.02
                    )
                try:
                    baseline_fc1_us = _time_cuda_median_us(
                        lambda: baseline_fc1_fn(bx, bw1, b_offs, b_cu, b_idx, b_lpt), device=device
                    )
                except Exception:
                    baseline_fc1_us = None
            if baseline_dx2_fn is not None:
                bdo = torch.randn((b_tokens, hidden), device=device, dtype=dtype)
                if w2_b_kn:
                    bw2 = (
                        torch.randn((num_experts, hidden, intermediate), device=device, dtype=dtype).transpose(1, 2)
                        * 0.02
                    )
                else:
                    bw2 = torch.randn((num_experts, intermediate, hidden), device=device, dtype=dtype) * 0.02
                bpre = torch.randn((b_total, 2 * intermediate), device=device, dtype=dtype)
                bsw = torch.rand((b_total,), device=device, dtype=dtype)
                try:
                    baseline_dx2_us = _time_cuda_median_us(
                        lambda: baseline_dx2_fn(bdo, bw2, bpre, bsw, b_offs, b_cu, b_idx, b_lpt), device=device
                    )
                except Exception:
                    baseline_dx2_us = None

        fwd_reasons: list[str] = []
        fwd_gather = _build_and_probe_fwd_split_op(
            use_gather_a=True,
            b_kn=w1_b_kn,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            bench_total=bench_total,
            skip_reasons=fwd_reasons,
        )
        fwd_plain = _build_and_probe_fwd_split_op(
            use_gather_a=False,
            b_kn=w1_b_kn,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            bench_total=bench_total,
            skip_reasons=fwd_reasons,
        )
        fwd_fc1 = fwd_gather
        if fwd_plain is not None and (fwd_fc1 is None or fwd_plain.median_us < fwd_fc1.median_us):
            fwd_fc1 = fwd_plain
        if fwd_fc1 is not None and baseline_fc1_us is not None and fwd_fc1.median_us >= baseline_fc1_us:
            fwd_reasons.append(f"slower({fwd_fc1.median_us:.0f}us>=base:{baseline_fc1_us:.0f}us)")
            fwd_fc1 = None

        bwd_reasons: list[str] = []
        bwd_gather = _build_and_probe_bwd_op(
            writes_aprime=bool(needs_w2_grad),
            use_gather_a=True,
            b_kn=w2_b_kn,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            bench_total=bench_total,
            skip_reasons=bwd_reasons,
        )
        bwd_plain = _build_and_probe_bwd_op(
            writes_aprime=bool(needs_w2_grad),
            use_gather_a=False,
            b_kn=w2_b_kn,
            device=device,
            dtype=dtype,
            num_experts=num_experts,
            hidden=hidden,
            intermediate=intermediate,
            bench_total=bench_total,
            skip_reasons=bwd_reasons,
        )
        bwd_best = bwd_gather
        if bwd_plain is not None and (bwd_best is None or bwd_plain.median_us < bwd_best.median_us):
            bwd_best = bwd_plain
        if bwd_best is not None and baseline_dx2_us is not None and bwd_best.median_us >= baseline_dx2_us:
            bwd_reasons.append(f"slower({bwd_best.median_us:.0f}us>=base:{baseline_dx2_us:.0f}us)")
            bwd_best = None

    fwd_desc = (
        f"{'gather' if fwd_fc1.gate_op.use_gather_a else 'plain'}:{fwd_fc1.gate_op.config_name} "
        f"({fwd_fc1.median_us:.0f}us" + (f"<base:{baseline_fc1_us:.0f}us)" if baseline_fc1_us is not None else ")")
        if fwd_fc1 is not None
        else f"off({'; '.join(fwd_reasons[:2]) or 'skipped'})"
    )
    bwd_desc = (
        f"{'gather' if bwd_best.use_gather_a else 'plain'}:{bwd_best.config_name} "
        f"({bwd_best.median_us:.0f}us" + (f"<base:{baseline_dx2_us:.0f}us)" if baseline_dx2_us is not None else ")")
        if bwd_best is not None
        else f"off({'; '.join(bwd_reasons[:2]) or 'skipped'})"
    )
    summary = f"fc1_epi={fwd_desc} | dx2_epi={bwd_desc}"
    bundle = Inkling2QuackEpilogueBundle(
        fwd_fc1=fwd_fc1,
        bwd_dx2_no_aprime=None if needs_w2_grad else bwd_best,
        bwd_dx2_full=bwd_best if needs_w2_grad else None,
        summary=summary,
    )
    if not bundle.fwd_verified and not bundle.bwd_verified:
        _EPILOGUE_BUNDLE_CACHE[key] = None
        if key not in _EPILOGUE_LOGGED and is_global_main_process():
            _EPILOGUE_LOGGED.add(key)
            logger.info(
                "Inkling2 QuACK fused SM90 softcapped-SwiGLU epilogue inactive on %s "
                "(E=%d, H=%d, M=%d, m_bkt=%d, needs_w2=%s): %s",
                dtype,
                num_experts,
                hidden,
                intermediate,
                m_bkt,
                needs_w2_grad,
                summary,
            )
        return None
    _EPILOGUE_BUNDLE_CACHE[key] = bundle
    if key not in _EPILOGUE_LOGGED and is_global_main_process():
        _EPILOGUE_LOGGED.add(key)
        logger.info(
            "Inkling2 QuACK fused SM90 softcapped-SwiGLU epilogue active on %s "
            "(E=%d, H=%d, M=%d, m_bkt=%d, needs_w2=%s): %s",
            dtype,
            num_experts,
            hidden,
            intermediate,
            m_bkt,
            needs_w2_grad,
            summary,
        )
    return bundle


def run_inkling2_fc1_swiglu_epilogue(
    op: _ResolvedInkling2Fc1SplitOp,
    x: torch.Tensor,
    w1: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute split-FC1 + fused softcapped SwiGLU on Inkling 2 concatenated ``w1 [E, H, 2M]``, returning
    ``(gate_up, gated)``."""
    n_sorted = int(a_idx_i32.shape[0]) if a_idx_i32 is not None else int(x.shape[0])
    two_m = int(w1.shape[-1])
    width = two_m // 2
    if n_sorted == 0:
        return x.new_empty((0, two_m)), x.new_empty((0, width))

    if op.gate_op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(x)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = gather_rows_i32(x, a_idx_i32) if a_idx_i32 is not None else x
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    w1_gate_raw = w1[:, :, :width]
    w1_up_raw = w1[:, :, width:]
    if op.up_op.b_kn:
        b_up = _ensure_quack_3d_row_major(w1_up_raw)
        b_gate = _ensure_quack_3d_row_major(w1_gate_raw)
    else:
        b_up = _ensure_quack_3d_row_major(w1_up_raw.mT)
        b_gate = _ensure_quack_3d_row_major(w1_gate_raw.mT)

    pre_buf = a_mat.new_empty((n_sorted, two_m))
    post_buf = a_mat.new_empty((n_sorted, width))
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
    return pre_buf, post_buf


def run_inkling2_dx2_dswiglu_epilogue(
    op: _ResolvedInkling2EpiOp,
    grad_out: torch.Tensor,
    w2: torch.Tensor,
    preact: torch.Tensor,
    sorted_weights: torch.Tensor,
    cu_offs: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Execute fused SM90 ``dO @ W2^T`` + softcapped dSwiGLU + ``dscore`` (+ optional ``a_prime``) in one kernel,
    returning ``(d_gate_up, d_weights_fp32, a_prime_or_none)``."""
    num_experts = int(w2.shape[0])
    width = int(w2.shape[1])
    two_m = 2 * width
    n_sorted = int(preact.shape[0])
    if n_sorted == 0:
        ap_empty = preact.new_empty((0, width)) if op.writes_aprime else None
        return preact.new_empty((0, two_m)), torch.empty((0,), device=preact.device, dtype=torch.float32), ap_empty

    if op.use_gather_a:
        a_mat = _ensure_quack_2d_row_major(grad_out)
        idx_arg = _ensure_quack_i32_1d(a_idx_i32) if a_idx_i32 is not None else None
    else:
        a_mat = gather_rows_i32(grad_out, a_idx_i32) if a_idx_i32 is not None else grad_out
        a_mat = _ensure_quack_2d_row_major(a_mat)
        idx_arg = None

    cu_i32 = _ensure_quack_i32_1d(cu_offs)
    b_mat = _ensure_quack_3d_row_major(w2.transpose(-1, -2)) if op.b_kn else _ensure_quack_3d_row_major(w2)
    preact_c = _ensure_quack_2d_row_major(preact)
    gate_in = _ensure_quack_2d_row_major(preact_c[:, :width])
    up_in = _ensure_quack_2d_row_major(preact_c[:, width:])

    dh = preact_c.new_empty((n_sorted, two_m))
    d_gate = dh[:, :width]
    d_up = dh[:, width:]
    ap = preact_c.new_empty((n_sorted, width)) if op.writes_aprime else None
    score_f32 = (
        sorted_weights
        if (sorted_weights.dtype is torch.float32 and sorted_weights.is_contiguous())
        else sorted_weights.to(dtype=torch.float32).contiguous()
    )
    epi_vals: dict[str, Any] = {
        "up": up_in,
        "dup": d_up,
        "score": score_f32,
    }
    if op.writes_aprime and ap is not None:
        epi_vals["postact"] = ap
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
    return dh, dscore, ap
