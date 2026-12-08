"""``torch.nn.functional.grouped_mm`` with SM90+ QuACK persistent WGMMA acceleration, a backward that materializes the
broadcast (zero-stride) grads SM100+ rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), and explicit ``int32``
offsets and cumulative sequence lengths."""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_str

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

QUACK_GROUPED_MM_ENV = "HALO_QUACK_GROUPED_MM"
QUACK_TUNED_ENV = "HALO_QUACK_TUNED"
QUACK_SEARCH_ENV = "HALO_QUACK_SEARCH"
QUACK_TMA_GATHER_ENV = "HALO_QUACK_TMA_GATHER"
_QUACK_DTYPES = (torch.bfloat16, torch.float16)
_QUACK_PROBE_ATOL = 5e-2
_QUACK_OFFS_META_ATTR = "_halo_quack_offs_meta"
_GATHER_ROWS = 4
_GATHER_BLOCK_K = 256


def _align_hint(n: int) -> int:
    if n % 16 == 0:
        return 16
    if n % 8 == 0:
        return 8
    return 1


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _gather_rows_i32_kernel(
        src_ptr,
        idx_ptr,
        out_ptr,
        n_rows,
        width,
        src_stride_0,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SRC_STRIDE_ALIGN: tl.constexpr = 1,
        WIDTH_ALIGN: tl.constexpr = 1,
    ):
        """Coalesced 128-bit ``int32``-indexed row gather (eliminates ``int32 -> int64`` cast kernels before QuACK)."""
        row_offs = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col_offs = tl.max_contiguous(
            tl.multiple_of(tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
        )
        if WIDTH_ALIGN > 1:
            width = tl.multiple_of(width, WIDTH_ALIGN)
        src_stride_i64 = tl.cast(src_stride_0, tl.int64)
        if SRC_STRIDE_ALIGN > 1:
            src_stride_i64 = tl.multiple_of(src_stride_i64, SRC_STRIDE_ALIGN)
        width_i64 = tl.cast(width, tl.int64)
        if WIDTH_ALIGN > 1:
            width_i64 = tl.multiple_of(width_i64, WIDTH_ALIGN)
        row_mask = row_offs < n_rows
        col_mask = col_offs < width
        src_rows = tl.load(idx_ptr + row_offs, mask=row_mask, other=0).to(tl.int64)
        mask = row_mask[:, None] & col_mask[None, :]
        vals = tl.load(
            src_ptr + src_rows[:, None] * src_stride_i64 + col_offs[None, :],
            mask=mask,
            other=0.0,
        )
        tl.store(out_ptr + row_offs[:, None] * width_i64 + col_offs[None, :], vals, mask=mask)


def gather_rows_i32(src: torch.Tensor, idx_i32: torch.Tensor) -> torch.Tensor:
    """Gather rows ``src[idx_i32]`` directly using ``int32`` indices on CUDA without ``int32 -> int64`` casting."""
    n_rows = int(idx_i32.shape[0])
    width = int(src.shape[1])
    if (
        triton is not None
        and src.is_cuda
        and idx_i32.is_cuda
        and src.device.type == "cuda"
        and idx_i32.device.type == "cuda"
        and src.ndim == 2
        and idx_i32.ndim == 1
        and idx_i32.dtype == torch.int32
        and src.stride(1) == 1
        and n_rows > 0
        and width > 0
    ):
        idx_c = idx_i32 if idx_i32.is_contiguous() else idx_i32.contiguous()
        out = torch.empty((n_rows, width), device=src.device, dtype=src.dtype)
        grid = (triton.cdiv(n_rows, _GATHER_ROWS), triton.cdiv(width, _GATHER_BLOCK_K))
        _gather_rows_i32_kernel[grid](
            src,
            idx_c,
            out,
            n_rows,
            width,
            src.stride(0),
            ROWS=_GATHER_ROWS,
            BLOCK_K=_GATHER_BLOCK_K,
            SRC_STRIDE_ALIGN=_align_hint(src.stride(0)),
            WIDTH_ALIGN=_align_hint(width),
            num_warps=4,
        )
        return out
    return src.index_select(0, idx_i32.long())


def _quack_tma_gather_enabled() -> bool:
    """Opt-in switch for SM90 TMA gather (``HALO_QUACK_TMA_GATHER=1``; enabled automatically on SM100+)."""
    return env_str(QUACK_TMA_GATHER_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _has_quack_16b_alignment(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    op_kind: str,
    cu_seqlens: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> bool:
    """Verify 16-byte pointer, stride, and metadata alignment required by SM90+/SM100+ TMA/QuACK grouped GEMMs."""
    align = GROUPED_MM_STRIDE_ALIGNMENT_BYTES
    for t in (a, b, out):
        if t.data_ptr() % align != 0:
            return False
    if op_kind == "m":
        if (a.stride(0) * a.element_size()) % align != 0:
            return False
    else:
        if (a.stride(1) * a.element_size()) % align != 0:
            return False
    for meta in (cu_seqlens, a_idx_i32, batch_idx_permute):
        if meta is not None and (
            meta.dtype != torch.int32 or not meta.is_contiguous() or meta.data_ptr() % align != 0
        ):
            return False
    return True


@dataclass(frozen=True)
class _QuackTileConfig:
    """Explicit SM90+ QuACK tile configuration passed directly to ``quack.gemm.gemm``."""

    name: str
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    pingpong: bool
    is_dynamic_persistent: bool = False
    use_tma_gather: bool = False
    max_swizzle_size: int = 8


# Live-verified SM90 gather_A-legal 2-warpgroup configs (cluster_n=1, is_dynamic_persistent=False):
# 128x192_pp / 128x128_pp are 2-WG ping-pong; 256x192/160/128_coop are 2-WG cooperative.
# 192 and 128 divide Inkling 2 Mini/Small dims (1152, 2304, 4096) with zero N-tile remainder.
_SM90_QUACK_CANDIDATES: tuple[_QuackTileConfig, ...] = (
    _QuackTileConfig("128x192_pp", 128, 192, 2, 1, True),
    _QuackTileConfig("256x192_coop", 256, 192, 2, 1, False),
    _QuackTileConfig("256x160_coop", 256, 160, 2, 1, False),
    _QuackTileConfig("256x128_coop", 256, 128, 2, 1, False),
    _QuackTileConfig("128x128_pp", 128, 128, 2, 1, True),
)
_SM90_QUACK_BY_NAME: dict[str, _QuackTileConfig] = {cfg.name: cfg for cfg in _SM90_QUACK_CANDIDATES}
_SM90_QUACK_TMA_GATHER_CFG = _QuackTileConfig("128x192_pp_tmag", 128, 192, 2, 1, True, use_tma_gather=True)
# High-upside SM90 2-WG ping-pong tile/cluster presets probed once per shape bucket on real CUDA (varlen_m, A_idx=None):
# c11 eliminates 50% wasted M-cluster CTAs when expert M <= 128; c12 adds hardware TMA multicast of A along N.
_SM90_QUACK_FAST_PROBE_PLAIN: tuple[_QuackTileConfig, ...] = (
    _SM90_QUACK_BY_NAME["128x192_pp"],
    _QuackTileConfig("128x192_pp_c11", 128, 192, 1, 1, True),
    _QuackTileConfig("128x192_pp_c12", 128, 192, 1, 2, True),
    _QuackTileConfig("128x128_pp_c12", 128, 128, 1, 2, True),
)
_SM90_QUACK_FAST_PROBE_GATHER: tuple[_QuackTileConfig, ...] = (
    _SM90_QUACK_BY_NAME["128x192_pp"],
    _QuackTileConfig("128x192_pp_c11", 128, 192, 1, 1, True),
    _SM90_QUACK_TMA_GATHER_CFG,
)
_quack_sm90_plain_winner_cache: dict[tuple[Any, ...], _QuackDirectDecision] = {}


@dataclass(frozen=True)
class _QuackDirectDecision:
    """Selected dispatch strategy for a direct QuACK grouped GEMM shape bucket.

    - ``"direct"``: call ``quack.gemm`` directly (including ``A_idx`` when present, e.g. TMA gather).
    - ``"gather_then_direct"``: ``index_select`` rows first, then call ``quack.gemm`` with ``A_idx=None``
      (reusing the compiled ``gather_a=False`` symbolic plan instead of falling back to ``F.grouped_mm``).
    - ``"grouped_mm"``: fall back to ``F.grouped_mm``."""

    mode: str
    cfg: _QuackTileConfig | None = None


@dataclass(frozen=True)
class QuackGroupedCaps:
    """Live-probed capability record for QuACK grouped GEMMs on a ``(device, dtype)`` pair."""

    name: str
    gemm_fn: Callable[..., Any] | None
    out_as_kw: bool
    extra_kwargs: tuple[tuple[str, Any], ...]
    varlen_m_ok: bool
    varlen_m_gather_a_ok: bool
    varlen_k_ok: bool
    varlen_k_gather_a_ok: bool
    supports_batch_permute: bool
    zeros_empty_varlen_k: bool
    supports_config: bool = False
    fn_params: tuple[str, ...] = ()
    device_major: int = 9
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None
    default_tile_cfg: _QuackTileConfig | None = None


_DISABLED_QUACK_CAPS = QuackGroupedCaps(
    name="grouped_mm",
    gemm_fn=None,
    out_as_kw=True,
    extra_kwargs=(),
    varlen_m_ok=False,
    varlen_m_gather_a_ok=False,
    varlen_k_ok=False,
    varlen_k_gather_a_ok=False,
    supports_batch_permute=False,
    zeros_empty_varlen_k=False,
    supports_config=False,
    fn_params=(),
    device_major=0,
    direct_fns=None,
    default_tile_cfg=None,
)

_quack_caps_cache: dict[tuple[int, torch.dtype], QuackGroupedCaps] = {}
_quack_logged: set[tuple[int, torch.dtype]] = set()
_quack_cfg_cache: dict[tuple[Any, ...], tuple[tuple[str, Any], ...]] = {}
_quack_cfg_logged: set[tuple[Any, ...]] = set()
# Symbolic-layout plan cache for ``quack.gemm.gemm`` + ``run_gemm_plan`` (keyed strictly on layout metadata,
# never dynamic row counts -> zero cache misses across dynamic MoE routing shapes).
_quack_direct_plan_cache: dict[tuple[Any, ...], object] = {}
# Selected winning direct dispatch decision per shape bucket.
_quack_direct_choice_cache: dict[tuple[Any, ...], _QuackDirectDecision] = {}
_quack_direct_choice_logged: set[tuple[Any, ...]] = set()
_quack_direct_fns_cache: tuple[Callable[..., Any], Callable[..., Any]] | None = None
_quack_direct_checked: bool = False


def quack_grouped_mm_enabled() -> bool:
    """Whether SM90+ QuACK persistent grouped GEMM dispatch is enabled via ``HALO_QUACK_GROUPED_MM``."""
    return env_str(QUACK_GROUPED_MM_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _quack_tuned_enabled() -> bool:
    """Whether QuACK online autotuner (``gemm_tuned``) is explicitly opted in via ``HALO_QUACK_TUNED=1``."""
    return env_str(QUACK_TUNED_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _quack_search_enabled() -> bool:
    """Whether full 5-config SM90 QuACK preset sweep is opted in via ``HALO_QUACK_SEARCH=1`` (default uses the
    live-verified SM90 fast path: ``grouped_mm`` at ``m_bkt <= 64`` and targeted ``128x192_pp`` / TMA-gather probes at
    ``m_bkt >= 128``, eliminating ~40s of losing cooperative-config cold compiles)."""
    return env_str(QUACK_SEARCH_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ensure_offs_i32(offs: torch.Tensor) -> torch.Tensor:
    return offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def build_cu_seqlens_and_lpt(
    offs: torch.Tensor,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cu_seqlens_i32, lpt_perm_i32)`` cached on ``offs`` so repeated grouped GEMMs in one MoE layer build
    the ``[E + 1]`` int32 prefix sums and Longest-Processing-Time-First expert order only once (skipping attribute
    caching during CUDA Graph capture so captured graphs recompute fresh device-side routing metadata every replay)."""
    offs_i32 = _ensure_offs_i32(offs)
    capturing = offs_i32.is_cuda and _is_cuda_graph_capturing()
    cache_key = (offs_i32.data_ptr(), offs_i32._version, counts is not None)
    if not capturing:
        cached = getattr(offs_i32, _QUACK_OFFS_META_ATTR, None)
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]

    cu_seqlens = F.pad(offs_i32, (1, 0)).to(torch.int32).contiguous()
    if counts is not None:
        order = sorted(range(len(counts)), key=lambda e: -counts[e])
        lpt_perm = torch.tensor(order, dtype=torch.int32, device=offs_i32.device)
    else:
        seg_counts = cu_seqlens[1:] - cu_seqlens[:-1]
        lpt_perm = torch.argsort(seg_counts, descending=True).to(torch.int32).contiguous()
    if not capturing:
        with contextlib.suppress(AttributeError, RuntimeError):
            setattr(offs_i32, _QUACK_OFFS_META_ATTR, (cache_key, cu_seqlens, lpt_perm))
    return cu_seqlens, lpt_perm


def _ref_varlen_m(
    a: torch.Tensor, b: torch.Tensor, offs_i32: torch.Tensor, a_idx_i32: torch.Tensor | None = None
) -> torch.Tensor:
    src = a.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else a
    n_rows = src.shape[0]
    out_n = b.shape[-1]
    if n_rows == 0:
        return src.new_empty((0, out_n))
    if src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(src, b, offs=offs_i32)
    offs_list = offs_i32.tolist()
    out = src.new_empty((n_rows, out_n))
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            torch.mm(src[start:end], b[e], out=out[start:end])
        start = end
    return out


def _ref_varlen_k(
    a_t: torch.Tensor, b: torch.Tensor, offs_i32: torch.Tensor, a_idx_i32: torch.Tensor | None = None
) -> torch.Tensor:
    num_experts = offs_i32.shape[0]
    k_dim = a_t.shape[0]
    n_dim = b.shape[1]
    if b.shape[0] == 0:
        return b.new_zeros((num_experts, k_dim, n_dim))
    src = a_t.t().index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else a_t.t()
    if src.is_cuda and hasattr(F, "grouped_mm"):
        return F.grouped_mm(src.t(), b, offs=offs_i32)
    offs_list = offs_i32.tolist()
    out = b.new_zeros((num_experts, k_dim, n_dim))
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            torch.mm(src[start:end].t(), b[start:end], out=out[e])
        start = end
    return out


def _load_quack_gemm_config_cls() -> type | None:
    for mod_name in ("quack.gemm_config", "quack.gemm_interface"):
        try:
            mod = __import__(mod_name, fromlist=["GemmConfig"])
        except Exception:
            continue
        cls = getattr(mod, "GemmConfig", None)
        if cls is not None:
            return cls
    return None


def _build_quack_preset_kwargs(
    fn_param_names: tuple[str, ...],
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    pingpong: bool,
    *,
    device_major: int = 9,
    gemm_config_cls: type | None = None,
) -> tuple[tuple[str, Any], ...] | None:
    """Build ABI-safe QuACK SM90+ 2-warpgroup config kwargs via ``GemmConfig`` field introspection or direct tile
    kwargs, returning ``None`` if the callable exposes neither."""
    param_set = set(fn_param_names)
    if "config" in param_set:
        cfg_cls = gemm_config_cls if gemm_config_cls is not None else _load_quack_gemm_config_cls()
        if cfg_cls is None:
            return None
        try:
            field_names = {f.name for f in dataclass_fields(cfg_cls)}
        except TypeError:
            try:
                field_names = set(inspect.signature(cfg_cls).parameters)
            except (TypeError, ValueError):
                return None
        kw: dict[str, Any] = {}
        for canonical, alt, val in (
            ("tile_m", "tile_M", tile_m),
            ("tile_n", "tile_N", tile_n),
            ("cluster_m", "cluster_M", cluster_m),
            ("cluster_n", "cluster_N", cluster_n),
            ("pingpong", "pingpong", pingpong),
        ):
            if canonical in field_names:
                kw[canonical] = val
            elif alt in field_names:
                kw[alt] = val
        if "device_capacity" in field_names:
            kw["device_capacity"] = device_major
        if not kw:
            return None
        try:
            return (("config", cfg_cls(**kw)),)
        except Exception:
            return None

    direct_kw: dict[str, Any] = {}
    for canonical, alt, val in (
        ("tile_M", "tile_m", tile_m),
        ("tile_N", "tile_n", tile_n),
        ("cluster_M", "cluster_m", cluster_m),
        ("cluster_N", "cluster_n", cluster_n),
        ("pingpong", "pingpong", pingpong),
    ):
        if canonical in param_set:
            direct_kw[canonical] = val
        elif alt in param_set:
            direct_kw[alt] = val
    return tuple(direct_kw.items()) if direct_kw else None


def _m_avg_bucket(total_m: int, num_experts: int) -> int:
    avg = total_m // max(num_experts, 1)
    if avg <= 96:
        return 64
    if avg <= 384:
        return 256
    return 1024


def _load_quack_direct() -> tuple[Callable[..., Any], Callable[..., Any]] | None:
    """Load ``(quack.gemm.gemm, quack.gemm.run_gemm_plan)`` for direct 2-WG symbolic plan replay."""
    global _quack_direct_fns_cache, _quack_direct_checked
    if _quack_direct_checked:
        return _quack_direct_fns_cache
    _quack_direct_checked = True
    try:
        from quack.gemm import gemm as quack_raw_gemm  # noqa: PLC0415
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan  # noqa: PLC0415

        if callable(quack_raw_gemm) and callable(quack_run_gemm_plan):
            _quack_direct_fns_cache = (quack_raw_gemm, quack_run_gemm_plan)
    except Exception:
        _quack_direct_fns_cache = None
    return _quack_direct_fns_cache


def _default_tile_config_for_device(device: torch.device) -> _QuackTileConfig:
    major = 9
    if device.type == "cuda":
        with contextlib.suppress(Exception):
            major = int(torch.cuda.get_device_capability(device)[0])
    if major == 9:
        return _SM90_QUACK_BY_NAME["128x192_pp"]
    try:
        from quack.gemm_config import default_config as quack_default_config  # noqa: PLC0415

        cfg = quack_default_config(device)
        return _QuackTileConfig(
            f"{cfg.tile_m}x{cfg.tile_n}_{'pp' if cfg.pingpong else 'coop'}",
            int(cfg.tile_m),
            int(cfg.tile_n),
            int(cfg.cluster_m),
            1,  # gather_A requires cluster_n == 1
            bool(cfg.pingpong),
            is_dynamic_persistent=bool(cfg.is_dynamic_persistent),
            use_tma_gather=bool(cfg.use_tma_gather),
            max_swizzle_size=int(cfg.max_swizzle_size),
        )
    except Exception:
        return _SM90_QUACK_BY_NAME["128x192_pp"]


def _direct_tile_candidates_for_device(
    device_major: int,
    default_cfg: _QuackTileConfig,
    *,
    gather_a: bool = False,
    search: bool = False,
) -> tuple[_QuackTileConfig, ...]:
    if device_major == 9:
        if search:
            return (_SM90_QUACK_TMA_GATHER_CFG, *_SM90_QUACK_CANDIDATES) if gather_a else _SM90_QUACK_CANDIDATES
        # Keep both TMA-gather and plain 128x192_pp (already compiled during probe; beats grouped_mm by -27%..-31% at
        # m_bkt>=512) while skipping the 4 losing cooperative/small configs.
        if gather_a:
            return (_SM90_QUACK_TMA_GATHER_CFG, _SM90_QUACK_BY_NAME["128x192_pp"])
        return (_SM90_QUACK_BY_NAME["128x192_pp"],)
    return (default_cfg,)


def _run_quack_direct_cached(
    cfg: _QuackTileConfig,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch QuACK directly via a symbolic-layout-cached ``_GemmPlan`` (``quack.gemm.gemm`` + ``run_gemm_plan``),
    accepting explicit 2-WG ping-pong/cooperative tile configs with zero per-call validation or shape-key misses."""
    raw_gemm, run_plan = direct_fns
    # quack.gemm.gemm expects B in (L, N, K) / (N, total_K) layout (transposed relative to gemm_interface).
    b_nk = b.mT
    varlen_kind = "m" if cu_seqlens_m is not None else "k"
    a_major = "k" if a.stride(-1) == 1 else "m"
    b_major = "k" if b_nk.stride(-1) == 1 else "n"
    d_major = "n" if out.stride(-1) == 1 else "m"
    dev_idx = a.device.index if a.device.index is not None else -1
    sym_key = (
        id(raw_gemm),
        dev_idx,
        a.dtype,
        b_nk.dtype,
        out.dtype,
        varlen_kind,
        a_major,
        b_major,
        d_major,
        a_idx_i32 is not None,
        batch_idx_permute is not None,
        cfg,
    )
    plan = _quack_direct_plan_cache.get(sym_key)
    if plan is None:
        plan = raw_gemm(
            a,
            b_nk,
            out,
            None,
            None,
            cfg.tile_m,
            cfg.tile_n,
            cfg.cluster_m,
            cfg.cluster_n,
            1,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=cfg.is_dynamic_persistent,
            max_swizzle_size=cfg.max_swizzle_size,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=a_idx_i32,
            batch_idx_permute=batch_idx_permute,
            use_tma_gather=cfg.use_tma_gather,
        )
        _quack_direct_plan_cache[sym_key] = plan
        return out
    run_plan(
        plan,
        a,
        b_nk,
        out,
        None,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=a_idx_i32,
        batch_idx_permute=batch_idx_permute,
    )
    return out


def _make_direct_quack_runner(
    cfg: _QuackTileConfig,
    *,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]],
) -> Callable[..., torch.Tensor]:
    """Wrap ``_run_quack_direct_cached`` in the ``gemm_interface.gemm`` call signature for parity probing."""

    def _runner(
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        out: torch.Tensor,
        cu_seqlens_m: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        A_idx: torch.Tensor | None = None,
        batch_idx_permute: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _run_quack_direct_cached(
            cfg,
            A,
            B,
            out,
            direct_fns=direct_fns,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            a_idx_i32=A_idx,
            batch_idx_permute=batch_idx_permute,
        )

    return _runner


def _quack_sm90_probe_enabled() -> bool:
    """Whether the fast 4-way SM90 ping-pong cluster/tile micro-probe (c21/c11/c12) is enabled (default on)."""
    return env_str("HALO_QUACK_SM90_PROBE", "1").strip().lower() not in ("0", "false", "no", "off")


def _quack_outputs_close(got: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float]:
    """Scale-aware BF16/FP16 GEMM parity check (``rtol=2e-2, atol=5e-2``) so real layer activations with
    ``|y| > 6.4`` (where 1 BF16 ULP exceeds ``5e-2``) are not falsely rejected while real numerical errors fail."""
    got_f = got.float()
    ref_f = ref.float()
    if not (torch.isfinite(got_f).all() and torch.isfinite(ref_f).all()):
        return False, float("inf")
    diff = (got_f - ref_f).abs()
    max_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
    tol = _QUACK_PROBE_ATOL + 2e-2 * ref_f.abs()
    return bool((diff <= tol).all().item()), max_diff


def _probe_sm90_plain_varlen_m(
    caps: QuackGroupedCaps,
    *,
    a_plain: torch.Tensor,
    b: torch.Tensor,
    out_buf: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lpt_perm: torch.Tensor | None,
    m_bucket: int,
    k_dim: int,
    n_dim: int,
    b_n_major: bool,
) -> tuple[_QuackDirectDecision, float, str]:
    """Parity-verify and time the 4 SM90 ping-pong cluster/tile configs (c21/c11/c12) vs ``F.grouped_mm`` once per
    plain ``varlen_m`` shape bucket, returning ``(best_decision, best_ms, timing_summary)``."""
    assert caps.direct_fns is not None
    dev_idx = a_plain.device.index if a_plain.device.index is not None else torch.cuda.current_device()
    plain_key = (id(caps.direct_fns[0]), dev_idx, a_plain.dtype, m_bucket, k_dim, n_dim, b_n_major)
    cached_dec = _quack_sm90_plain_winner_cache.get(plain_key)
    perm_arg = lpt_perm if caps.supports_batch_permute else None
    if cached_dec is not None:
        return cached_dec, 0.0, f"cached:{cached_dec.cfg.name if cached_dec.cfg is not None else cached_dec.mode}"

    best_dec = _QuackDirectDecision("grouped_mm", None)
    best_ms = float("inf")
    timings: list[str] = []

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        ref = _ref_varlen_m(a_plain, b, offs_i32, None)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        if hasattr(F, "grouped_mm"):
            try:
                F.grouped_mm(a_plain, b, offs=offs_i32)
                torch.cuda.synchronize(a_plain.device)
                t0.record()
                for _ in range(3):
                    F.grouped_mm(a_plain, b, offs=offs_i32)
                t1.record()
                torch.cuda.synchronize(a_plain.device)
                gmm_ms = t0.elapsed_time(t1) / 3.0
                best_ms = gmm_ms
                timings.append(f"gmm={gmm_ms * 1000.0:.1f}us")
            except (RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
                logger.debug("SM90 plain F.grouped_mm probe failed: %s", exc)

        for cfg in _SM90_QUACK_FAST_PROBE_PLAIN:
            if cfg.cluster_n > 1 and n_dim < cfg.cluster_n * cfg.tile_n:
                continue
            try:
                got = _run_quack_direct_cached(
                    cfg,
                    a_plain,
                    b,
                    out_buf,
                    direct_fns=caps.direct_fns,
                    cu_seqlens_m=cu_seqlens,
                    a_idx_i32=None,
                    batch_idx_permute=perm_arg,
                )
                ok_close, max_diff = _quack_outputs_close(got, ref)
                if not ok_close:
                    timings.append(f"{cfg.name}=fail({max_diff:.3g})")
                    continue
                # One warm replay on the cached symbolic plan before timing 3 steady-state replays.
                _run_quack_direct_cached(
                    cfg,
                    a_plain,
                    b,
                    out_buf,
                    direct_fns=caps.direct_fns,
                    cu_seqlens_m=cu_seqlens,
                    a_idx_i32=None,
                    batch_idx_permute=perm_arg,
                )
                torch.cuda.synchronize(a_plain.device)
                t0.record()
                for _ in range(3):
                    _run_quack_direct_cached(
                        cfg,
                        a_plain,
                        b,
                        out_buf,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_m=cu_seqlens,
                        a_idx_i32=None,
                        batch_idx_permute=perm_arg,
                    )
                t1.record()
                torch.cuda.synchronize(a_plain.device)
                ms = t0.elapsed_time(t1) / 3.0
                timings.append(f"{cfg.name}={ms * 1000.0:.1f}us")
                if ms < best_ms:
                    best_ms = ms
                    best_dec = _QuackDirectDecision("direct", cfg)
            except Exception as exc:
                timings.append(f"{cfg.name}=err({type(exc).__name__})")
                continue

    _quack_sm90_plain_winner_cache[plain_key] = best_dec
    return best_dec, best_ms, ", ".join(timings)


def _select_quack_direct_tile(
    caps: QuackGroupedCaps,
    *,
    op_kind: str,
    a: torch.Tensor,
    b: torch.Tensor,
    out_buf: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
) -> _QuackDirectDecision:
    """Select the fastest parity-verified SM90+ 2-WG direct QuACK strategy head-to-head against ``F.grouped_mm``.

    On SM90 (``HALO_QUACK_SEARCH=0`` default):
    - ``m_bkt <= 64`` routes straight to ``F.grouped_mm`` with zero cold compiles.
    - ``m_bkt >= 128, gather_a=False`` runs a 2-way ``128x192_pp`` vs ``F.grouped_mm`` check (1 compile vs 5).
    - ``m_bkt >= 128, gather_a=True`` compares ``128x192_pp_tmag`` (``use_tma_gather=True``),
      ``gather + 128x192_pp`` (reusing the compiled ``gather_a=False`` plan), and ``F.grouped_mm``."""
    if caps.direct_fns is None or caps.default_tile_cfg is None or not a.is_cuda:
        return (
            _QuackDirectDecision("direct", caps.default_tile_cfg)
            if caps.default_tile_cfg is not None
            else _QuackDirectDecision("grouped_mm", None)
        )
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    num_experts = int(offs_i32.shape[0])
    if op_kind == "m":
        total_m = int(a_idx_i32.shape[0] if a_idx_i32 is not None else a.shape[0])
        k_dim, n_dim = int(b.shape[1]), int(b.shape[2])
        b_n_major = b.stride(1) == 1
    else:
        total_m = int(b.shape[0])
        k_dim, n_dim = int(a.shape[0]), int(b.shape[1])
        b_n_major = False
    m_bucket = _m_avg_bucket(total_m, num_experts)
    gather_a = a_idx_i32 is not None
    full_search = _quack_search_enabled()
    key = (
        id(caps.direct_fns[0]),
        dev_idx,
        a.dtype,
        op_kind,
        m_bucket,
        k_dim,
        n_dim,
        b_n_major,
        gather_a,
        full_search,
    )
    if key in _quack_direct_choice_cache:
        return _quack_direct_choice_cache[key]

    # SM90 fast path: m_bkt <= 64 routes straight to grouped_mm; on real CUDA m_bkt >= 128 runs a fast 4-way
    # ping-pong cluster/tile micro-probe (c21/c11/c12) once per shape bucket so fc1/fc2/dx2/dx1 pick the fastest
    # Hopper tile (including cluster_n=2 TMA multicast of A and cluster_m=1 zero-waste on skewed experts).
    if caps.device_major == 9 and not full_search:
        capturing = _is_cuda_graph_capturing()
        sm90_pp = _SM90_QUACK_BY_NAME["128x192_pp"]
        can_plain = caps.varlen_m_ok if op_kind == "m" else caps.varlen_k_ok
        can_gather = caps.varlen_m_gather_a_ok if op_kind == "m" else caps.varlen_k_gather_a_ok
        aligned_16b = _has_quack_16b_alignment(
            a, b, out_buf, op_kind=op_kind, cu_seqlens=cu_seqlens, a_idx_i32=a_idx_i32, batch_idx_permute=lpt_perm
        )
        run_live_probe = (
            op_kind == "m"
            and m_bucket >= 64
            and can_plain
            and aligned_16b
            and a.device.type == "cuda"
            and torch.cuda.is_available()
            and _quack_sm90_probe_enabled()
            and not capturing
        )
        if not can_plain or not aligned_16b or (m_bucket <= 64 and not run_live_probe):
            decision = _QuackDirectDecision("grouped_mm", None)
            label = "grouped_mm (zero-search small-M or alignment fallback)"
        elif run_live_probe and not gather_a:
            decision, _best_ms, summary = _probe_sm90_plain_varlen_m(
                caps,
                a_plain=a,
                b=b,
                out_buf=out_buf,
                offs_i32=offs_i32,
                cu_seqlens=cu_seqlens,
                lpt_perm=lpt_perm,
                m_bucket=m_bucket,
                k_dim=k_dim,
                n_dim=n_dim,
                b_n_major=b_n_major,
            )
            win_name = decision.cfg.name if decision.cfg is not None else decision.mode
            label = f"quack_direct/{win_name} ({summary})"
        elif run_live_probe and gather_a:
            assert a_idx_i32 is not None
            if _quack_tma_gather_enabled() and can_gather and a.stride(-1) == 1:
                decision = _QuackDirectDecision("direct", _SM90_QUACK_TMA_GATHER_CFG)
                label = f"quack_direct/{_SM90_QUACK_TMA_GATHER_CFG.name} (SM90 opt-in TMA gather)"
            else:
                src_g = gather_rows_i32(a, a_idx_i32)
                plain_dec, _plain_ms, summary = _probe_sm90_plain_varlen_m(
                    caps,
                    a_plain=src_g,
                    b=b,
                    out_buf=out_buf,
                    offs_i32=offs_i32,
                    cu_seqlens=cu_seqlens,
                    lpt_perm=lpt_perm,
                    m_bucket=m_bucket,
                    k_dim=k_dim,
                    n_dim=n_dim,
                    b_n_major=b_n_major,
                )
                if not can_gather:
                    if plain_dec.cfg is None:
                        decision = _QuackDirectDecision("grouped_mm", None)
                        label = f"grouped_mm ({summary})"
                    else:
                        decision = _QuackDirectDecision("gather_then_direct", plain_dec.cfg)
                        label = f"gather_i32+quack_direct/{plain_dec.cfg.name} ({summary})"
                else:
                    # Head-to-head gather_a probe at all m_bkt >= 64 (1k/4k/8k/16k/32k): compare F.grouped_mm,
                    # gather_rows_i32 + winning plain tile, and native QuACK A_idx gather (c21 / c11 / TMA gather).
                    perm_arg = lpt_perm if caps.supports_batch_permute else None
                    t0 = torch.cuda.Event(enable_timing=True)
                    t1 = torch.cuda.Event(enable_timing=True)
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                        ref_g = _ref_varlen_m(a, b, offs_i32, a_idx_i32)
                        decision = _QuackDirectDecision("grouped_mm", None)
                        best_ms_g = float("inf")
                        g_timings: list[str] = []
                        if hasattr(F, "grouped_mm"):
                            try:
                                sg0 = gather_rows_i32(a, a_idx_i32)
                                F.grouped_mm(sg0, b, offs=offs_i32)
                                torch.cuda.synchronize(a.device)
                                t0.record()
                                for _ in range(3):
                                    sg = gather_rows_i32(a, a_idx_i32)
                                    F.grouped_mm(sg, b, offs=offs_i32)
                                t1.record()
                                torch.cuda.synchronize(a.device)
                                gmm_ms_g = t0.elapsed_time(t1) / 3.0
                                best_ms_g = gmm_ms_g
                                g_timings.append(f"gather+gmm={gmm_ms_g * 1000.0:.1f}us")
                            except (RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
                                logger.debug("SM90 gather+F.grouped_mm probe failed: %s", exc)
                        if plain_dec.cfg is not None:
                            torch.cuda.synchronize(a.device)
                            t0.record()
                            for _ in range(3):
                                sg = gather_rows_i32(a, a_idx_i32)
                                _run_quack_direct_cached(
                                    plain_dec.cfg,
                                    sg,
                                    b,
                                    out_buf,
                                    direct_fns=caps.direct_fns,
                                    cu_seqlens_m=cu_seqlens,
                                    a_idx_i32=None,
                                    batch_idx_permute=perm_arg,
                                )
                            t1.record()
                            torch.cuda.synchronize(a.device)
                            g_plain_ms = t0.elapsed_time(t1) / 3.0
                            g_timings.append(f"gather+{plain_dec.cfg.name}={g_plain_ms * 1000.0:.1f}us")
                            if g_plain_ms < best_ms_g:
                                best_ms_g = g_plain_ms
                                decision = _QuackDirectDecision("gather_then_direct", plain_dec.cfg)
                        for g_cfg in _SM90_QUACK_FAST_PROBE_GATHER:
                            if g_cfg.use_tma_gather and a.stride(-1) != 1:
                                continue
                            try:
                                got_g = _run_quack_direct_cached(
                                    g_cfg,
                                    a,
                                    b,
                                    out_buf,
                                    direct_fns=caps.direct_fns,
                                    cu_seqlens_m=cu_seqlens,
                                    a_idx_i32=a_idx_i32,
                                    batch_idx_permute=perm_arg,
                                )
                                ok_g, max_diff_g = _quack_outputs_close(got_g, ref_g)
                                if not ok_g:
                                    g_timings.append(f"direct/{g_cfg.name}=fail({max_diff_g:.3g})")
                                    continue
                                _run_quack_direct_cached(
                                    g_cfg,
                                    a,
                                    b,
                                    out_buf,
                                    direct_fns=caps.direct_fns,
                                    cu_seqlens_m=cu_seqlens,
                                    a_idx_i32=a_idx_i32,
                                    batch_idx_permute=perm_arg,
                                )
                                torch.cuda.synchronize(a.device)
                                t0.record()
                                for _ in range(3):
                                    _run_quack_direct_cached(
                                        g_cfg,
                                        a,
                                        b,
                                        out_buf,
                                        direct_fns=caps.direct_fns,
                                        cu_seqlens_m=cu_seqlens,
                                        a_idx_i32=a_idx_i32,
                                        batch_idx_permute=perm_arg,
                                    )
                                t1.record()
                                torch.cuda.synchronize(a.device)
                                ms_g = t0.elapsed_time(t1) / 3.0
                                g_timings.append(f"direct/{g_cfg.name}={ms_g * 1000.0:.1f}us")
                                if ms_g < best_ms_g:
                                    best_ms_g = ms_g
                                    decision = _QuackDirectDecision("direct", g_cfg)
                            except Exception as exc:
                                g_timings.append(f"direct/{g_cfg.name}=err({type(exc).__name__})")
                                continue
                    win_g = decision.cfg.name if decision.cfg is not None else decision.mode
                    label = f"{decision.mode}/{win_g} ({', '.join(g_timings)})"
        elif not gather_a:
            decision = _QuackDirectDecision("direct", sm90_pp)
            label = f"quack_direct/{sm90_pp.name} (zero-search SM90 default)"
        elif _quack_tma_gather_enabled() and op_kind == "m" and can_gather and a.stride(-1) == 1:
            decision = _QuackDirectDecision("direct", _SM90_QUACK_TMA_GATHER_CFG)
            label = f"quack_direct/{_SM90_QUACK_TMA_GATHER_CFG.name} (SM90 opt-in TMA gather)"
        elif m_bucket >= 512 and can_gather:
            decision = _QuackDirectDecision("direct", sm90_pp)
            label = f"quack_direct/{sm90_pp.name} (zero-search SM90 large-M gather default)"
        else:
            decision = _QuackDirectDecision("gather_then_direct", sm90_pp)
            label = f"gather_i32+quack_direct/{sm90_pp.name} (zero-search SM90 mid-M gather default)"
        if not capturing:
            _quack_direct_choice_cache[key] = decision
            if key not in _quack_direct_choice_logged:
                _quack_direct_choice_logged.add(key)
                logger.info(
                    f"QuACK direct SM90 selected for varlen_{op_kind} (K={k_dim}, N={n_dim}, m_bkt={m_bucket}, "
                    f"b_nmaj={b_n_major}, gather_a={gather_a}): {label}"
                )
        return decision

    if _is_cuda_graph_capturing():
        direct_gather_ok = caps.varlen_m_gather_a_ok if op_kind == "m" else caps.varlen_k_gather_a_ok
        if gather_a and not direct_gather_ok:
            return _QuackDirectDecision("gather_then_direct", caps.default_tile_cfg)
        return _QuackDirectDecision("direct", caps.default_tile_cfg)

    candidates = _direct_tile_candidates_for_device(
        caps.device_major, caps.default_tile_cfg, gather_a=gather_a, search=full_search
    )
    perm_arg = lpt_perm if caps.supports_batch_permute else None
    best_decision = _QuackDirectDecision("grouped_mm", None)
    best_name = "grouped_mm"
    best_ms = float("inf")
    gmm_ms = float("inf")
    can_plain_direct = caps.varlen_m_ok if op_kind == "m" else caps.varlen_k_ok
    can_gather_direct = caps.varlen_m_gather_a_ok if op_kind == "m" else caps.varlen_k_gather_a_ok

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        ref = _ref_varlen_m(a, b, offs_i32, a_idx_i32) if op_kind == "m" else _ref_varlen_k(a, b, offs_i32, a_idx_i32)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)

        # 1. Benchmark F.grouped_mm baseline head-to-head (including A_idx gather when present).
        if hasattr(F, "grouped_mm"):
            try:

                def _run_gmm() -> torch.Tensor:
                    if op_kind == "m":
                        src = a.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else a
                        return F.grouped_mm(src, b, offs=offs_i32)
                    src_t = a.t().index_select(0, a_idx_i32.long()).t() if a_idx_i32 is not None else a
                    return F.grouped_mm(src_t, b, offs=offs_i32)

                _run_gmm()
                torch.cuda.synchronize(a.device)
                t0.record()
                for _ in range(3):
                    _run_gmm()
                t1.record()
                torch.cuda.synchronize(a.device)
                gmm_ms = t0.elapsed_time(t1) / 3.0
                best_ms = gmm_ms
            except Exception:
                gmm_ms = float("inf")

        # 2. Benchmark direct QuACK candidates (including use_tma_gather=True when gather_a=True).
        for cfg in candidates:
            if gather_a and not cfg.use_tma_gather and not can_gather_direct:
                continue
            try:
                if op_kind == "k" and not caps.zeros_empty_varlen_k:
                    out_buf.zero_()
                got = _run_quack_direct_cached(
                    cfg,
                    a,
                    b,
                    out_buf,
                    direct_fns=caps.direct_fns,
                    cu_seqlens_m=cu_seqlens if op_kind == "m" else None,
                    cu_seqlens_k=cu_seqlens if op_kind == "k" else None,
                    a_idx_i32=a_idx_i32,
                    batch_idx_permute=perm_arg,
                )
                if not _quack_outputs_close(got, ref)[0]:
                    continue
                # One warm replay on cached plan before timing 3 steady-state replays.
                _run_quack_direct_cached(
                    cfg,
                    a,
                    b,
                    out_buf,
                    direct_fns=caps.direct_fns,
                    cu_seqlens_m=cu_seqlens if op_kind == "m" else None,
                    cu_seqlens_k=cu_seqlens if op_kind == "k" else None,
                    a_idx_i32=a_idx_i32,
                    batch_idx_permute=perm_arg,
                )
                torch.cuda.synchronize(a.device)
                t0.record()
                for _ in range(3):
                    _run_quack_direct_cached(
                        cfg,
                        a,
                        b,
                        out_buf,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_m=cu_seqlens if op_kind == "m" else None,
                        cu_seqlens_k=cu_seqlens if op_kind == "k" else None,
                        a_idx_i32=a_idx_i32,
                        batch_idx_permute=perm_arg,
                    )
                t1.record()
                torch.cuda.synchronize(a.device)
                ms = t0.elapsed_time(t1) / 3.0
                if ms < best_ms:
                    best_ms = ms
                    best_decision = _QuackDirectDecision("direct", cfg)
                    best_name = f"quack_direct/{cfg.name}"
            except Exception:
                continue

        # 3. For gather_a=True, also compare index_select + direct QuACK(gather_a=False), reusing the compiled
        # gather_a=False symbolic plan instead of falling back to slower F.grouped_mm.
        if gather_a and can_plain_direct:
            gather_cfg = _SM90_QUACK_BY_NAME["128x192_pp"] if caps.device_major == 9 else caps.default_tile_cfg
            try:

                def _run_gather_then_direct() -> torch.Tensor:
                    assert a_idx_i32 is not None and caps.direct_fns is not None
                    if op_kind == "m":
                        src = a.index_select(0, a_idx_i32.long())
                        return _run_quack_direct_cached(
                            gather_cfg,
                            src,
                            b,
                            out_buf,
                            direct_fns=caps.direct_fns,
                            cu_seqlens_m=cu_seqlens,
                            a_idx_i32=None,
                            batch_idx_permute=perm_arg,
                        )
                    src_t = a.t().index_select(0, a_idx_i32.long()).t()
                    if not caps.zeros_empty_varlen_k:
                        out_buf.zero_()
                    return _run_quack_direct_cached(
                        gather_cfg,
                        src_t,
                        b,
                        out_buf,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_k=cu_seqlens,
                        a_idx_i32=None,
                        batch_idx_permute=perm_arg,
                    )

                got_gd = _run_gather_then_direct()
                if (
                    torch.isfinite(got_gd).all()
                    and float((got_gd.float() - ref.float()).abs().max().item()) <= _QUACK_PROBE_ATOL
                ):
                    _run_gather_then_direct()
                    torch.cuda.synchronize(a.device)
                    t0.record()
                    for _ in range(3):
                        _run_gather_then_direct()
                    t1.record()
                    torch.cuda.synchronize(a.device)
                    gd_ms = t0.elapsed_time(t1) / 3.0
                    if gd_ms < best_ms:
                        best_ms = gd_ms
                        best_decision = _QuackDirectDecision("gather_then_direct", gather_cfg)
                        best_name = f"gather+quack_direct/{gather_cfg.name}"
            except (RuntimeError, ValueError, TypeError, NotImplementedError, AssertionError, OSError) as exc:
                logger.debug("QuACK gather_then_direct probe failed for %s: %s", gather_cfg.name, exc)

    _quack_direct_choice_cache[key] = best_decision
    if key not in _quack_direct_choice_logged:
        _quack_direct_choice_logged.add(key)
        gmm_str = f"{gmm_ms * 1000.0:.1f} us" if gmm_ms < float("inf") else "n/a"
        logger.info(
            f"QuACK direct SM90+ preset selected for varlen_{op_kind} (K={k_dim}, N={n_dim}, m_bkt={m_bucket}, "
            f"b_nmaj={b_n_major}, gather_a={gather_a}): {best_name} "
            f"({best_ms * 1000.0:.1f} us vs grouped_mm {gmm_str})"
        )
    return best_decision


def _quack_presets_for_op(op_kind: str, m_bucket: int) -> tuple[tuple[int, int, int, int, bool], ...]:
    if op_kind == "k":
        return (
            (128, 192, 2, 1, True),
            (256, 192, 2, 1, False),
            (256, 160, 2, 1, False),
            (256, 128, 2, 1, False),
            (128, 128, 2, 1, True),
        )
    return (
        (128, 192, 2, 1, True),
        (256, 192, 2, 1, False),
        (256, 160, 2, 1, False),
        (256, 128, 2, 1, False),
        (128, 128, 2, 1, True),
    )


def _select_quack_config_kwargs(
    caps: QuackGroupedCaps,
    *,
    op_kind: str,
    a: torch.Tensor,
    b: torch.Tensor,
    out_buf: torch.Tensor,
    offs_i32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    a_idx_i32: torch.Tensor | None,
    lpt_perm: torch.Tensor | None,
) -> tuple[tuple[str, Any], ...]:
    """Micro-select the fastest parity-verified SM90+ 2-warpgroup preset (~20-40 ms once per shape bucket vs ~165 s
    for ``quack.gemm_tuned``); returns ``()`` when unsupported or capturing a CUDA graph."""
    if not caps.supports_config or caps.gemm_fn is None or not a.is_cuda:
        return ()
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    num_experts = int(offs_i32.shape[0])
    if op_kind == "m":
        total_m = int(a_idx_i32.shape[0] if a_idx_i32 is not None else a.shape[0])
        k_dim, n_dim = int(b.shape[1]), int(b.shape[2])
        b_n_major = b.stride(1) == 1
    else:
        total_m = int(b.shape[0])
        k_dim, n_dim = int(a.shape[0]), int(b.shape[1])
        b_n_major = False
    m_bucket = _m_avg_bucket(total_m, num_experts)
    key = (dev_idx, a.dtype, op_kind, m_bucket, k_dim, n_dim, b_n_major, a_idx_i32 is not None)
    cached = _quack_cfg_cache.get(key)
    if cached is not None:
        return cached
    if _is_cuda_graph_capturing():
        return ()

    presets = _quack_presets_for_op(op_kind, m_bucket)
    candidates: list[tuple[str, tuple[tuple[str, Any], ...]]] = [("default", ())]
    for tm, tn, cm, cn, pp in presets:
        built = _build_quack_preset_kwargs(caps.fn_params, tm, tn, cm, cn, pp, device_major=caps.device_major)
        if built is not None:
            candidates.append((f"({tm},{tn},{cm}x{cn},pp={int(pp)})", built))
    if len(candidates) <= 1:
        _quack_cfg_cache[key] = ()
        return ()

    perm_arg = lpt_perm if caps.supports_batch_permute else None
    best_label = "default"
    best_kw: tuple[tuple[str, Any], ...] = ()
    best_ms = float("inf")

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        ref = _ref_varlen_m(a, b, offs_i32, a_idx_i32) if op_kind == "m" else _ref_varlen_k(a, b, offs_i32, a_idx_i32)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        for label, cfg_kw in candidates:
            merged_extra = caps.extra_kwargs + cfg_kw
            try:
                if op_kind == "k" and not caps.zeros_empty_varlen_k:
                    out_buf.zero_()
                got = _invoke_quack(
                    caps.gemm_fn,
                    a,
                    b,
                    out_buf,
                    out_as_kw=caps.out_as_kw,
                    extra_kwargs=merged_extra,
                    cu_seqlens_m=cu_seqlens if op_kind == "m" else None,
                    cu_seqlens_k=cu_seqlens if op_kind == "k" else None,
                    a_idx_i32=a_idx_i32,
                    batch_idx_permute=perm_arg,
                )
                if not _quack_outputs_close(got, ref)[0]:
                    continue
                torch.cuda.synchronize(a.device)
                t0.record()
                for _ in range(3):
                    _invoke_quack(
                        caps.gemm_fn,
                        a,
                        b,
                        out_buf,
                        out_as_kw=caps.out_as_kw,
                        extra_kwargs=merged_extra,
                        cu_seqlens_m=cu_seqlens if op_kind == "m" else None,
                        cu_seqlens_k=cu_seqlens if op_kind == "k" else None,
                        a_idx_i32=a_idx_i32,
                        batch_idx_permute=perm_arg,
                    )
                t1.record()
                torch.cuda.synchronize(a.device)
                ms = t0.elapsed_time(t1) / 3.0
                if ms < best_ms:
                    best_ms = ms
                    best_label = label
                    best_kw = cfg_kw
            except Exception:
                continue

    _quack_cfg_cache[key] = best_kw
    if key not in _quack_cfg_logged:
        _quack_cfg_logged.add(key)
        logger.info(
            f"QuACK SM90+ preset selected for varlen_{op_kind} (K={k_dim}, N={n_dim}, m_bkt={m_bucket}, "
            f"b_nmaj={b_n_major}, gather_a={a_idx_i32 is not None}): {best_label} ({best_ms:.3f} ms)"
        )
    return best_kw


def _invoke_quack(
    gemm_fn: Callable[..., Any],
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    out_as_kw: bool,
    extra_kwargs: tuple[tuple[str, Any], ...],
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> torch.Tensor:
    kw: dict[str, Any] = dict(extra_kwargs)
    if cu_seqlens_m is not None:
        kw["cu_seqlens_m"] = cu_seqlens_m
    if cu_seqlens_k is not None:
        kw["cu_seqlens_k"] = cu_seqlens_k
    if a_idx_i32 is not None:
        kw["A_idx"] = a_idx_i32
    if batch_idx_permute is not None:
        kw["batch_idx_permute"] = batch_idx_permute
    if out_as_kw:
        kw["out"] = out
        res = gemm_fn(a, b, **kw)
    else:
        res = gemm_fn(a, b, out, **kw)
    return res if isinstance(res, torch.Tensor) else out


def _probe_quack_candidate(
    name: str,
    gemm_fn: Callable[..., Any],
    *,
    extra_kwargs: tuple[tuple[str, Any], ...] = (),
    device: torch.device,
    dtype: torch.dtype,
    direct_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
    default_tile_cfg: _QuackTileConfig | None = None,
) -> QuackGroupedCaps:
    """Live 2-call distinct-buffer + empty-expert numerical parity probe for a QuACK grouped GEMM callable.

    Runs strictly under ``torch.no_grad()`` and constructs every offset/index tensor explicitly as ``torch.int32`` so
    TVM-FFI signatures never see ``int64`` promotions. Distinct buffers on call 0 and call 1 catch stale TMA descriptor
    pointer reuse across identical shapes."""
    try:
        sig = inspect.signature(gemm_fn)
        params = sig.parameters
    except (TypeError, ValueError):
        return _DISABLED_QUACK_CAPS

    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw and "cu_seqlens_m" not in params:
        return _DISABLED_QUACK_CAPS
    out_as_kw = "out" in params or has_var_kw
    has_a_idx = "A_idx" in params or has_var_kw
    has_bperm = "batch_idx_permute" in params or has_var_kw
    has_varlen_k = "cu_seqlens_k" in params or has_var_kw

    num_experts = 4
    n_tokens = 24
    k_dim = 64
    n_dim = 64
    # Two empty experts (0 and 2) plus non-multiple-of-16 non-empty experts (1: 13 tokens, 3: 34 tokens, total 47).
    total_m = 47
    offs = torch.tensor([0, 13, 13, total_m], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 0, 13, 13, total_m], device=device, dtype=torch.int32)
    lpt = torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32)
    tok_idx = ((torch.arange(total_m, device=device, dtype=torch.int32) * 5) % n_tokens).to(torch.int32).contiguous()

    gen = torch.Generator(device="cpu").manual_seed(17)
    last_err: list[str] = []

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        a_seq = [
            torch.randn((total_m, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype) * 0.1
            for _ in range(2)
        ]
        a_tok = [
            torch.randn((n_tokens, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype) * 0.1
            for _ in range(2)
        ]
        b_std = [
            torch.randn((num_experts, k_dim, n_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            * 0.1
            for _ in range(2)
        ]
        b_t_base = [
            torch.randn((num_experts, n_dim, k_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            * 0.1
            for _ in range(2)
        ]
        b_k = [
            torch.randn((total_m, n_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype) * 0.1
            for _ in range(2)
        ]

        def _pair_check(label: str, fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]]) -> bool:
            try:
                for call_id in (0, 1):
                    got, ref = fn(call_id)
                    if not torch.isfinite(got).all():
                        last_err.append(f"{label}[{call_id}]: non-finite")
                        return False
                    diff = float((got.float() - ref.float()).abs().max().item())
                    if diff > _QUACK_PROBE_ATOL:
                        last_err.append(f"{label}[{call_id}]: max_abs_diff={diff:.3e}")
                        return False
                return True
            except Exception as exc:
                last_err.append(f"{label}: {type(exc).__name__}: {exc}")
                return False

        def _run_m(
            a: torch.Tensor, b: torch.Tensor, a_idx: torch.Tensor | None, perm: torch.Tensor | None
        ) -> torch.Tensor:
            m_out = a_idx.shape[0] if a_idx is not None else a.shape[0]
            out = torch.empty((m_out, b.shape[-1]), device=device, dtype=dtype)
            return _invoke_quack(
                gemm_fn,
                a,
                b,
                out,
                out_as_kw=out_as_kw,
                extra_kwargs=extra_kwargs,
                cu_seqlens_m=cu,
                a_idx_i32=a_idx,
                batch_idx_permute=perm,
            )

        supports_bperm = False
        if has_bperm:
            supports_bperm = _pair_check(
                "varlen_m+lpt",
                lambda i: (_run_m(a_seq[i], b_std[i], None, lpt), _ref_varlen_m(a_seq[i], b_std[i], offs)),
            ) and _pair_check(
                "varlen_m+lpt+bT",
                lambda i: (
                    _run_m(a_seq[i], b_t_base[i].transpose(1, 2), None, lpt),
                    _ref_varlen_m(a_seq[i], b_t_base[i].transpose(1, 2), offs),
                ),
            )
        perm_arg = lpt if supports_bperm else None

        varlen_m_ok = supports_bperm or (
            _pair_check(
                "varlen_m",
                lambda i: (_run_m(a_seq[i], b_std[i], None, None), _ref_varlen_m(a_seq[i], b_std[i], offs)),
            )
            and _pair_check(
                "varlen_m+bT",
                lambda i: (
                    _run_m(a_seq[i], b_t_base[i].transpose(1, 2), None, None),
                    _ref_varlen_m(a_seq[i], b_t_base[i].transpose(1, 2), offs),
                ),
            )
        )

        varlen_m_gather_a_ok = False
        if varlen_m_ok and has_a_idx:
            varlen_m_gather_a_ok = _pair_check(
                "varlen_m+A_idx",
                lambda i: (
                    _run_m(a_tok[i], b_std[i], tok_idx, perm_arg),
                    _ref_varlen_m(a_tok[i], b_std[i], offs, tok_idx),
                ),
            ) and _pair_check(
                "varlen_m+A_idx+bT",
                lambda i: (
                    _run_m(a_tok[i], b_t_base[i].transpose(1, 2), tok_idx, perm_arg),
                    _ref_varlen_m(a_tok[i], b_t_base[i].transpose(1, 2), offs, tok_idx),
                ),
            )

        varlen_k_ok = False
        varlen_k_gather_a_ok = False
        zeros_empty_varlen_k = False
        if has_varlen_k:

            def _run_k(
                a_t: torch.Tensor, b: torch.Tensor, a_idx: torch.Tensor | None, *, prefill_zero: bool
            ) -> torch.Tensor:
                out = (
                    torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
                    if prefill_zero
                    else torch.full((num_experts, k_dim, n_dim), 99.0, device=device, dtype=dtype)
                )
                return _invoke_quack(
                    gemm_fn,
                    a_t,
                    b,
                    out,
                    out_as_kw=out_as_kw,
                    extra_kwargs=extra_kwargs,
                    cu_seqlens_k=cu,
                    a_idx_i32=a_idx,
                    batch_idx_permute=perm_arg,
                )

            if _pair_check(
                "varlen_k_nofill",
                lambda i: (
                    _run_k(a_seq[i].t(), b_k[i], None, prefill_zero=False),
                    _ref_varlen_k(a_seq[i].t(), b_k[i], offs),
                ),
            ):
                varlen_k_ok = True
                zeros_empty_varlen_k = True
            elif _pair_check(
                "varlen_k_zeroed",
                lambda i: (
                    _run_k(a_seq[i].t(), b_k[i], None, prefill_zero=True),
                    _ref_varlen_k(a_seq[i].t(), b_k[i], offs),
                ),
            ):
                varlen_k_ok = True
                zeros_empty_varlen_k = False

            if (
                varlen_k_ok
                and has_a_idx
                and _pair_check(
                    "varlen_k+A_idx",
                    lambda i: (
                        _run_k(a_tok[i].t(), b_k[i], tok_idx, prefill_zero=not zeros_empty_varlen_k),
                        _ref_varlen_k(a_tok[i].t(), b_k[i], offs, tok_idx),
                    ),
                )
            ):
                varlen_k_gather_a_ok = True

    if not (varlen_m_ok or varlen_k_ok):
        if last_err:
            logger.warning(
                f"QuACK grouped GEMM probe ({name}) fell back on ({device}, {dtype}): {'; '.join(last_err[:3])}"
            )
        return _DISABLED_QUACK_CAPS
    fn_param_names = tuple(params)
    supports_config = ("config" in params or "tile_M" in params or "tile_m" in params) and dict(extra_kwargs).get(
        "tuned", False
    ) is False
    major = 9
    if device.type == "cuda":
        with contextlib.suppress(Exception):
            major = int(torch.cuda.get_device_capability(device)[0])
    return QuackGroupedCaps(
        name=name,
        gemm_fn=gemm_fn,
        out_as_kw=out_as_kw,
        extra_kwargs=extra_kwargs,
        varlen_m_ok=varlen_m_ok,
        varlen_m_gather_a_ok=varlen_m_gather_a_ok,
        varlen_k_ok=varlen_k_ok,
        varlen_k_gather_a_ok=varlen_k_gather_a_ok,
        supports_batch_permute=supports_bperm,
        zeros_empty_varlen_k=zeros_empty_varlen_k,
        supports_config=supports_config,
        fn_params=fn_param_names,
        device_major=major,
        direct_fns=direct_fns,
        default_tile_cfg=default_tile_cfg,
    )


def _load_quack_candidates(
    device: torch.device | None = None,
) -> list[
    tuple[
        str,
        Callable[..., Any],
        tuple[tuple[str, Any], ...],
        tuple[Callable[..., Any], Callable[..., Any]] | None,
        _QuackTileConfig | None,
    ]
]:
    use_online_tuned = _quack_tuned_enabled()
    candidates: list[
        tuple[
            str,
            Callable[..., Any],
            tuple[tuple[str, Any], ...],
            tuple[Callable[..., Any], Callable[..., Any]] | None,
            _QuackTileConfig | None,
        ]
    ] = []

    if not use_online_tuned:
        direct_fns = _load_quack_direct()
        if direct_fns is not None:
            default_cfg = (
                _default_tile_config_for_device(device) if device is not None else _SM90_QUACK_BY_NAME["128x192_pp"]
            )
            candidates.append(
                (
                    f"quack_direct({default_cfg.name})",
                    _make_direct_quack_runner(default_cfg, direct_fns=direct_fns),
                    (),
                    direct_fns,
                    default_cfg,
                )
            )

    try:
        import quack.gemm_interface as qi  # noqa: PLC0415 - optional SM90+ kernel dependency
    except Exception:
        return candidates
    gemm_tuned = getattr(qi, "gemm_tuned", None)
    gemm_plain = getattr(qi, "gemm", None)
    if use_online_tuned and callable(gemm_tuned):
        candidates.append(("quack.gemm_tuned", gemm_tuned, (), None, None))
    if callable(gemm_plain):
        try:
            params = inspect.signature(gemm_plain).parameters
        except (TypeError, ValueError):
            params = {}
        if "tuned" in params:
            candidates.append(("quack.gemm(tuned=False)", gemm_plain, (("tuned", False),), None, None))
            if use_online_tuned:
                candidates.append(("quack.gemm(tuned=True)", gemm_plain, (("tuned", True),), None, None))
        else:
            candidates.append(("quack.gemm", gemm_plain, (), None, None))
    if not use_online_tuned and not candidates and callable(gemm_tuned):
        candidates.append(("quack.gemm_tuned", gemm_tuned, (), None, None))
    return candidates


def get_quack_grouped_caps(device: torch.device, dtype: torch.dtype) -> QuackGroupedCaps:
    """Resolve and cache verified QuACK grouped GEMM capabilities on ``(device, dtype)`` (SM90+ CUDA only)."""
    if not quack_grouped_mm_enabled() or device.type != "cuda" or dtype not in _QUACK_DTYPES:
        return _DISABLED_QUACK_CAPS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dtype)
    cached = _quack_caps_cache.get(key)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(idx)
    except Exception:
        _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
        return _DISABLED_QUACK_CAPS
    if major < 9:
        _quack_caps_cache[key] = _DISABLED_QUACK_CAPS
        return _DISABLED_QUACK_CAPS

    chosen = _DISABLED_QUACK_CAPS
    for name, fn, extra, direct_fns, default_cfg in _load_quack_candidates(device):
        cand = _probe_quack_candidate(
            name,
            fn,
            extra_kwargs=extra,
            device=device,
            dtype=dtype,
            direct_fns=direct_fns,
            default_tile_cfg=default_cfg,
        )
        if cand.varlen_m_ok:
            chosen = cand
            if cand.varlen_m_gather_a_ok:
                break
    _quack_caps_cache[key] = chosen
    if key not in _quack_logged:
        _quack_logged.add(key)
        if chosen.gemm_fn is not None:
            logger.info(
                f"Grouped GEMM SM90+ QuACK enabled via {chosen.name} on (cuda:{idx}, {dtype}): "
                f"varlen_m={chosen.varlen_m_ok}, gather_a={chosen.varlen_m_gather_a_ok}, "
                f"varlen_k={chosen.varlen_k_ok}, lpt={chosen.supports_batch_permute}."
            )
        else:
            logger.info(f"Grouped GEMM SM90+ QuACK unavailable on (cuda:{idx}, {dtype}); using F.grouped_mm.")
    return chosen


def _is_quack_weight_layout(mat_b: torch.Tensor) -> bool:
    """Whether 3D ``[E, K, N]`` weight ``mat_b`` is contiguous in either K-major or N-major layout per expert."""
    if mat_b.ndim != 3:
        return False
    e_cnt, k_dim, n_dim = mat_b.shape
    if e_cnt <= 0 or k_dim <= 0 or n_dim <= 0 or k_dim % 16 != 0 or n_dim % 16 != 0:
        return False
    s0, s1, s2 = mat_b.stride()
    k_major = s2 == 1 and (k_dim == 1 or s1 == n_dim) and (e_cnt == 1 or s0 == k_dim * n_dim)
    n_major = s1 == 1 and (n_dim == 1 or s2 == k_dim) and (e_cnt == 1 or s0 == k_dim * n_dim)
    return k_major or n_major


def grouped_mm_varlen_m(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped GEMM ``(A_eff) @ B`` for 2D ``mat_a`` and 3D ``[E, K, N]`` ``mat_b``, using verified SM90+ QuACK
    persistent WGMMA (with optional TMA ``A_idx`` gather and LPT scheduling) and falling back cleanly to
    ``F.grouped_mm``."""
    offs_i32 = _ensure_offs_i32(offs)
    total_m = a_idx_i32.shape[0] if a_idx_i32 is not None else mat_a.shape[0]
    if total_m == 0:
        return mat_a.new_empty((0, mat_b.shape[-1]))

    if (
        mat_a.is_cuda
        and mat_a.ndim == 2
        and mat_b.ndim == 3
        and mat_a.dtype == mat_b.dtype
        and _is_quack_weight_layout(mat_b)
    ):
        caps = get_quack_grouped_caps(mat_a.device, mat_a.dtype)
        use_quack = caps.gemm_fn is not None and (
            caps.varlen_m_ok
            if caps.direct_fns is not None
            else (caps.varlen_m_gather_a_ok if a_idx_i32 is not None else caps.varlen_m_ok)
        )
        if use_quack:
            if cu_seqlens is None or (lpt_perm is None and caps.supports_batch_permute):
                cu_cached, lpt_cached = build_cu_seqlens_and_lpt(offs_i32)
                if cu_seqlens is None:
                    cu_seqlens = cu_cached
                if lpt_perm is None:
                    lpt_perm = lpt_cached
            a_c = (
                mat_a
                if (mat_a.stride(-1) == 1 and mat_a.stride(0) > 0 and mat_a.stride(0) % 8 == 0)
                else mat_a.contiguous()
            )
            out = torch.empty((total_m, mat_b.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
            if caps.direct_fns is not None and _has_quack_16b_alignment(
                a_c,
                mat_b,
                out,
                op_kind="m",
                cu_seqlens=cu_seqlens,
                a_idx_i32=a_idx_i32,
                batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
            ):
                decision = _select_quack_direct_tile(
                    caps,
                    op_kind="m",
                    a=a_c,
                    b=mat_b,
                    out_buf=out,
                    offs_i32=offs_i32,
                    cu_seqlens=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    lpt_perm=lpt_perm,
                )
                if decision.mode == "direct" and decision.cfg is not None:
                    return _run_quack_direct_cached(
                        decision.cfg,
                        a_c,
                        mat_b,
                        out,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_m=cu_seqlens,
                        a_idx_i32=a_idx_i32,
                        batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                    )
                if decision.mode == "gather_then_direct" and decision.cfg is not None and a_idx_i32 is not None:
                    src = gather_rows_i32(a_c, a_idx_i32)
                    return _run_quack_direct_cached(
                        decision.cfg,
                        src,
                        mat_b,
                        out,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_m=cu_seqlens,
                        a_idx_i32=None,
                        batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                    )
            elif caps.direct_fns is None:
                cfg_kw = _select_quack_config_kwargs(
                    caps,
                    op_kind="m",
                    a=a_c,
                    b=mat_b,
                    out_buf=out,
                    offs_i32=offs_i32,
                    cu_seqlens=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    lpt_perm=lpt_perm,
                )
                return _invoke_quack(
                    caps.gemm_fn,  # type: ignore[arg-type]
                    a_c,
                    mat_b,
                    out,
                    out_as_kw=caps.out_as_kw,
                    extra_kwargs=caps.extra_kwargs + cfg_kw,
                    cu_seqlens_m=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                )

    src = mat_a.index_select(0, a_idx_i32.long()) if a_idx_i32 is not None else mat_a
    if src.is_cuda:
        return F.grouped_mm(src, mat_b, offs=offs_i32)
    return _ref_varlen_m(src, mat_b, offs_i32)


def grouped_mm_varlen_k(
    mat_a_t: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    a_idx_i32: torch.Tensor | None = None,
    lpt_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped outer product ``A_eff^T @ B`` returning ``[E, K, N]`` (``mat_a_t`` has shape ``[K, M_src]``), using
    verified SM90+ QuACK ``varlen_k`` with empty-expert zeroing safety and clean ``F.grouped_mm`` fallback."""
    offs_i32 = _ensure_offs_i32(offs)
    num_experts = offs_i32.shape[0]
    k_dim = mat_a_t.shape[0]
    n_dim = mat_b.shape[1]
    if mat_b.shape[0] == 0:
        return mat_b.new_zeros((num_experts, k_dim, n_dim))

    if (
        mat_a_t.is_cuda
        and mat_a_t.ndim == 2
        and mat_b.ndim == 2
        and mat_a_t.dtype == mat_b.dtype
        and k_dim > 0
        and n_dim > 0
        and k_dim % 16 == 0
        and n_dim % 16 == 0
    ):
        caps = get_quack_grouped_caps(mat_a_t.device, mat_a_t.dtype)
        use_quack = caps.gemm_fn is not None and (
            caps.varlen_k_ok
            if caps.direct_fns is not None
            else (caps.varlen_k_gather_a_ok if a_idx_i32 is not None else caps.varlen_k_ok)
        )
        if use_quack:
            if cu_seqlens is None or (lpt_perm is None and caps.supports_batch_permute):
                cu_cached, lpt_cached = build_cu_seqlens_and_lpt(offs_i32)
                if cu_seqlens is None:
                    cu_seqlens = cu_cached
                if lpt_perm is None:
                    lpt_perm = lpt_cached
            a_t_c = (
                mat_a_t
                if (mat_a_t.stride(0) == 1 and mat_a_t.stride(1) > 0 and mat_a_t.stride(1) % 8 == 0)
                else mat_a_t.t().contiguous().t()
            )
            b_c = (
                mat_b
                if (mat_b.stride(1) == 1 and mat_b.stride(0) > 0 and mat_b.stride(0) % 8 == 0)
                else mat_b.contiguous()
            )
            out = (
                torch.empty((num_experts, k_dim, n_dim), device=mat_a_t.device, dtype=mat_a_t.dtype)
                if caps.zeros_empty_varlen_k
                else torch.zeros((num_experts, k_dim, n_dim), device=mat_a_t.device, dtype=mat_a_t.dtype)
            )
            if caps.direct_fns is not None and _has_quack_16b_alignment(
                a_t_c,
                b_c,
                out,
                op_kind="k",
                cu_seqlens=cu_seqlens,
                a_idx_i32=a_idx_i32,
                batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
            ):
                decision = _select_quack_direct_tile(
                    caps,
                    op_kind="k",
                    a=a_t_c,
                    b=b_c,
                    out_buf=out,
                    offs_i32=offs_i32,
                    cu_seqlens=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    lpt_perm=lpt_perm,
                )
                if decision.mode == "direct" and decision.cfg is not None:
                    if not caps.zeros_empty_varlen_k:
                        out.zero_()
                    return _run_quack_direct_cached(
                        decision.cfg,
                        a_t_c,
                        b_c,
                        out,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_k=cu_seqlens,
                        a_idx_i32=a_idx_i32,
                        batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                    )
                if decision.mode == "gather_then_direct" and decision.cfg is not None and a_idx_i32 is not None:
                    src_t = gather_rows_i32(a_t_c.t(), a_idx_i32).t()
                    if not caps.zeros_empty_varlen_k:
                        out.zero_()
                    return _run_quack_direct_cached(
                        decision.cfg,
                        src_t,
                        b_c,
                        out,
                        direct_fns=caps.direct_fns,
                        cu_seqlens_k=cu_seqlens,
                        a_idx_i32=None,
                        batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                    )
            elif caps.direct_fns is None:
                cfg_kw = _select_quack_config_kwargs(
                    caps,
                    op_kind="k",
                    a=a_t_c,
                    b=b_c,
                    out_buf=out,
                    offs_i32=offs_i32,
                    cu_seqlens=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    lpt_perm=lpt_perm,
                )
                if not caps.zeros_empty_varlen_k and cfg_kw:
                    out.zero_()
                return _invoke_quack(
                    caps.gemm_fn,  # type: ignore[arg-type]
                    a_t_c,
                    b_c,
                    out,
                    out_as_kw=caps.out_as_kw,
                    extra_kwargs=caps.extra_kwargs + cfg_kw,
                    cu_seqlens_k=cu_seqlens,
                    a_idx_i32=a_idx_i32,
                    batch_idx_permute=lpt_perm if caps.supports_batch_permute else None,
                )

    if a_idx_i32 is not None:
        mat_a_t = mat_a_t.t().index_select(0, a_idx_i32.long()).t()
    if mat_a_t.is_cuda:
        return F.grouped_mm(mat_a_t, mat_b, offs=offs_i32)
    return _ref_varlen_k(mat_a_t, mat_b, offs_i32)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    if offs is not None and grad_output.ndim == 2 and mat_b is not None and mat_b.ndim == 3:
        grad_a = grouped_mm_varlen_m(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    else:
        grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    if offs is not None and needs_b and mat_a is not None and mat_a.ndim == 2 and grad_output.ndim == 2:
        grad_b = grouped_mm_varlen_k(mat_a.transpose(-2, -1), grad_output, offs)
    else:
        grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = _ensure_offs_i32(offs)
        ctx.save_for_backward(mat_a, mat_b, offs)
        if offs is not None and mat_a.ndim == 2 and mat_b.ndim == 3:
            return grouped_mm_varlen_m(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
