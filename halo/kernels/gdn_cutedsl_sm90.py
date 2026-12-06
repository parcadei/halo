"""Hopper CuTe DSL kernels for persistent gated delta state and its backward recurrence."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from halo.env import env_str

logger = logging.getLogger(__name__)

_GDN_BT = 64
_SUPPORTED_CUTEDSL_DTYPES = (torch.bfloat16, torch.float16)
_CUTEDSL_PARITY_TOL_BF16 = 3.0e-2
_CUTEDSL_PARITY_TOL_FP16 = 1.5e-2


def cutedsl_gdn_enabled() -> bool:
    """Whether the SM90 CuTeDSL persistent WGMMA GDN path is enabled (default on)."""
    return env_str("HALO_GDN_CUTEDSL", "1").strip().lower() not in ("0", "false", "no", "off")


def _cutedsl_force_enabled() -> bool:
    return env_str("HALO_GDN_CUTEDSL_FORCE", "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class CuteDSLGdnCapabilities:
    """Verified runtime capabilities and compiled launchers for SM90 CuTeDSL persistent GDN."""

    available: bool
    bv: int = 32
    fwd_launcher: Callable[..., None] | None = None
    bwd_launcher: Callable[..., None] | None = None
    cutedsl_ms: float | None = None
    triton_ms: float | None = None
    reason: str = ""


_CAPABILITY_CACHE: dict[tuple[str, int | None, torch.dtype, int, int, int, int], CuteDSLGdnCapabilities] = {}
_COMPILED_PAIR_CACHE: dict[tuple[int | None, torch.dtype, int, int, int, int, int], tuple[Any, Any]] = {}


@dataclass(frozen=True)
class GdnReferenceImplementations:
    """Persistent GDN implementations used by CuTeDSL capability probes."""

    build_partition_plan: Callable[..., Any]
    affine_fwd: Callable[..., Any]
    affine_bwd: Callable[..., Any]
    triton_fwd: Callable[..., Any]
    triton_bwd: Callable[..., Any]
    max_chunks: int


_reference_impl: GdnReferenceImplementations | None = None


def register_gdn_reference_implementations(reference: GdnReferenceImplementations) -> None:
    """Register the persistent GDN implementations used by the capability probe."""
    global _reference_impl
    _reference_impl = reference


def clear_cutedsl_gdn_cache() -> None:
    """Clear cached capability probes and compiled CuTeDSL kernels (intended for tests)."""
    _CAPABILITY_CACHE.clear()
    _COMPILED_PAIR_CACHE.clear()


def _import_cutedsl():
    import cutlass  # noqa: PLC0415
    import cutlass.cute as cute  # noqa: PLC0415
    from cutlass.cute.nvgpu import warpgroup  # noqa: PLC0415
    from cutlass.cute.runtime import from_dlpack  # noqa: PLC0415
    from cutlass.utils import SmemAllocator  # noqa: PLC0415

    try:
        from cuda.bindings.driver import CUstream as cu_stream_cls  # noqa: PLC0415
    except Exception:
        cu_stream_cls = None
    # Bind cutlass/cute in module globals so cute.compile resolves stringified annotations under __future__.annotations.
    globals()["cutlass"] = cutlass
    globals()["cute"] = cute
    return cutlass, cute, warpgroup, from_dlpack, SmemAllocator, cu_stream_cls


def _wrap_dlpack(tensor: torch.Tensor, from_dlpack_fn, *, assumed_align: int = 16):
    ct = from_dlpack_fn(tensor, assumed_align=assumed_align)
    if tensor.ndim > 0:
        ct = ct.mark_layout_dynamic(leading_dim=tensor.ndim - 1)
    return ct


def _make_cu_stream(device: torch.device, cu_stream_cls):
    raw_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    return cu_stream_cls(raw_ptr) if cu_stream_cls is not None else raw_ptr


def _build_sm90_cutedsl_kernels(
    *,
    num_k: int,
    num_v: int,
    k_dim: int,
    v_dim: int,
    bv: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Callable[..., None], Callable[..., None]]:
    """Compile SM90 persistent ``M=64`` WGMMA ``fwd_h`` and ``bwd_dhu`` kernels for fixed head dims and ``bv``."""
    cache_key = (device.index, dtype, num_k, num_v, k_dim, v_dim, bv)
    cached = _COMPILED_PAIR_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if k_dim != 128 or v_dim % bv != 0 or bv not in (32, 64) or num_v % num_k != 0:
        raise ValueError(f"Unsupported CuTeDSL GDN geometry: H={num_k}, HV={num_v}, K={k_dim}, V={v_dim}, BV={bv}")

    cutlass, cute, warpgroup, from_dlpack_fn, smem_alloc_cls, cu_stream_cls = _import_cutedsl()
    ab_dtype = cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float16
    group = num_v // num_k
    nv = v_dim // bv
    bt = _GDN_BT
    k_blocks_128 = k_dim // 16
    k_blocks_64 = bt // 16

    def _make_tiled_mma():
        op = warpgroup.MmaF16BF16Op(
            ab_dtype=ab_dtype,
            acc_dtype=cutlass.Float32,
            instruction_shape=(64, bv, 16),
            a_src=warpgroup.OperandSource.SMEM,
            a_major_mode=warpgroup.OperandMajorMode.K,
            b_major_mode=warpgroup.OperandMajorMode.K,
        )
        return cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)))

    @cute.kernel
    def _fwd_h_kernel(
        mK: cute.Tensor,
        mW: cute.Tensor,
        mU: cute.Tensor,
        mG: cute.Tensor,
        mH: cute.Tensor,
        mVNew: cute.Tensor,
        mPartMeta: cute.Tensor,
        mPartIds: cute.Tensor,
        sW_layout: cute.ComposedLayout,
        sH_layout: cute.ComposedLayout,
        sK_T_layout: cute.ComposedLayout,
        sV_T_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx_p, bidx_hv, _ = cute.arch.block_idx()

        ihv = bidx_hv // nv
        iv = bidx_hv % nv
        ih = ihv // group
        v0 = iv * bv

        p_idx = mPartIds[bidx_p]
        bos = mPartMeta[p_idx, 1]
        eos = mPartMeta[p_idx, 2]
        c_start = mPartMeta[p_idx, 3]
        c_end = mPartMeta[p_idx, 4]
        boh_doc = mPartMeta[p_idx, 5]

        smem = smem_alloc_cls()
        sW = smem.allocate_tensor(ab_dtype, sW_layout.outer, alignment=128, swizzle=sW_layout.inner)
        sH = smem.allocate_tensor(ab_dtype, sH_layout.outer, alignment=128, swizzle=sH_layout.inner)
        sK_T = smem.allocate_tensor(ab_dtype, sK_T_layout.outer, alignment=128, swizzle=sK_T_layout.inner)
        sV_T = smem.allocate_tensor(ab_dtype, sV_T_layout.outer, alignment=128, swizzle=sV_T_layout.inner)
        sG = smem.allocate_tensor(cutlass.Float32, cute.make_layout((bt,)), alignment=16)

        thr_mma = tiled_mma.get_slice(tidx)
        tCrW = thr_mma.make_fragment_A(thr_mma.partition_A(sW))
        tCrH_smem = thr_mma.make_fragment_B(thr_mma.partition_B(sH))
        tCrK = thr_mma.make_fragment_A(thr_mma.partition_A(sK_T))
        tCrV_smem = thr_mma.make_fragment_B(thr_mma.partition_B(sV_T))

        rV = cute.make_rmem_tensor(thr_mma.partition_shape_C((bt, bv)), cutlass.Float32)
        tVcV = thr_mma.partition_C(cute.make_identity_tensor((bt, bv)))

        rH = cute.make_rmem_tensor(thr_mma.partition_shape_C((k_dim, bv)), cutlass.Float32)
        tHcH = thr_mma.partition_C(cute.make_identity_tensor((k_dim, bv)))
        rH.fill(0.0)

        for c in range(c_start, c_end):
            t0 = bos + c * bt
            rem = eos - t0
            chunk_len = bt if rem > bt else rem
            chunk_id = boh_doc + c

            # 1. Persist current chunk state H to global memory and K-major SMEM sH[v, k].
            for i in cutlass.range_constexpr(cute.size(rH)):
                coord = tHcH[i]
                k_loc = coord[0]
                v_loc = coord[1]
                h_bf = ab_dtype(rH[i])
                mH[chunk_id, ihv, k_loc, v0 + v_loc] = h_bf
                sH[v_loc, k_loc] = h_bf

            # 2. Load g[0..chunk_len-1], sW[t, k], and sK_T[k, t] with coalesced 128-thread K-strips.
            if tidx < bt:
                sG[tidx] = mG[t0 + tidx, ihv] if tidx < chunk_len else cutlass.Float32(0.0)
            for step in cutlass.range_constexpr(bt):
                flat = tidx + step * 128
                t_loc = flat >> 7
                k_loc = flat & 127
                if t_loc < chunk_len:
                    sW[t_loc, k_loc] = mW[t0 + t_loc, ihv, k_loc]
                    sK_T[k_loc, t_loc] = mK[t0 + t_loc, ih, k_loc]
                else:
                    sW[t_loc, k_loc] = ab_dtype(0.0)
                    sK_T[k_loc, t_loc] = ab_dtype(0.0)

            cute.arch.sync_threads()
            g_last = sG[chunk_len - 1]

            # 3. WGMMA #1: rV[64, BV] = sW[64, 128] @ sH[BV, 128]^T.
            warpgroup.fence()
            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
            cute.gemm(tiled_mma, rV, tCrW[None, None, 0], tCrH_smem[None, None, 0], rV)
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            for kb in cutlass.range_constexpr(1, k_blocks_128):
                cute.gemm(tiled_mma, rV, tCrW[None, None, kb], tCrH_smem[None, None, kb], rV)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            # 4. v_c = u - rV, write v_new, scale by exp2(g_last - g[t]) into sV_T[v, t].
            for i in cutlass.range_constexpr(cute.size(rV)):
                coord = tVcV[i]
                t_loc = coord[0]
                v_loc = coord[1]
                if t_loc < chunk_len:
                    t_abs = t0 + t_loc
                    v_abs = v0 + v_loc
                    vc = cutlass.Float32(mU[t_abs, ihv, v_abs]) - rV[i]
                    mVNew[t_abs, ihv, v_abs] = ab_dtype(vc)
                    sc = cute.math.exp2(g_last - sG[t_loc])
                    sV_T[v_loc, t_loc] = ab_dtype(vc * sc)
                else:
                    sV_T[v_loc, t_loc] = ab_dtype(0.0)

            cute.arch.sync_threads()

            # 5. Decay persistent rH in registers and accumulate WGMMA #2: rH += sK_T[128, 64] @ sV_T[BV, 64]^T.
            decay_last = cute.math.exp2(g_last)
            for i in cutlass.range_constexpr(cute.size(rH)):
                rH[i] = rH[i] * decay_last

            warpgroup.fence()
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            for kb in cutlass.range_constexpr(k_blocks_64):
                cute.gemm(tiled_mma, rH, tCrK[None, None, kb], tCrV_smem[None, None, kb], rH)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            cute.arch.sync_threads()

    @cute.kernel
    def _bwd_dhu_kernel(
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mW: cute.Tensor,
        mG: cute.Tensor,
        mDO: cute.Tensor,
        mDvLocal: cute.Tensor,
        mDH: cute.Tensor,
        mDvOut: cute.Tensor,
        mPartMeta: cute.Tensor,
        mPartIds: cute.Tensor,
        scale_val: cutlass.Float32,
        sK_layout: cute.ComposedLayout,
        sDH_layout: cute.ComposedLayout,
        sQ_T_layout: cute.ComposedLayout,
        sDO_T_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx_p, bidx_hv, _ = cute.arch.block_idx()

        ihv = bidx_hv // nv
        iv = bidx_hv % nv
        ih = ihv // group
        v0 = iv * bv

        p_idx = mPartIds[bidx_p]
        bos = mPartMeta[p_idx, 1]
        eos = mPartMeta[p_idx, 2]
        c_start = mPartMeta[p_idx, 3]
        c_end = mPartMeta[p_idx, 4]
        boh_doc = mPartMeta[p_idx, 5]

        smem = smem_alloc_cls()
        sK = smem.allocate_tensor(ab_dtype, sK_layout.outer, alignment=128, swizzle=sK_layout.inner)
        sDH = smem.allocate_tensor(ab_dtype, sDH_layout.outer, alignment=128, swizzle=sDH_layout.inner)
        sQ_T = smem.allocate_tensor(ab_dtype, sQ_T_layout.outer, alignment=128, swizzle=sQ_T_layout.inner)
        sNegW_T = smem.allocate_tensor(ab_dtype, sQ_T_layout.outer, alignment=128, swizzle=sQ_T_layout.inner)
        sDO_T = smem.allocate_tensor(ab_dtype, sDO_T_layout.outer, alignment=128, swizzle=sDO_T_layout.inner)
        sDV_T = smem.allocate_tensor(ab_dtype, sDO_T_layout.outer, alignment=128, swizzle=sDO_T_layout.inner)
        sG = smem.allocate_tensor(cutlass.Float32, cute.make_layout((bt,)), alignment=16)

        thr_mma = tiled_mma.get_slice(tidx)
        tCrK = thr_mma.make_fragment_A(thr_mma.partition_A(sK))
        tCrDH_smem = thr_mma.make_fragment_B(thr_mma.partition_B(sDH))
        tCrQ_T = thr_mma.make_fragment_A(thr_mma.partition_A(sQ_T))
        tCrNegW_T = thr_mma.make_fragment_A(thr_mma.partition_A(sNegW_T))
        tCrDO_T = thr_mma.make_fragment_B(thr_mma.partition_B(sDO_T))
        tCrDV_T = thr_mma.make_fragment_B(thr_mma.partition_B(sDV_T))

        rDV = cute.make_rmem_tensor(thr_mma.partition_shape_C((bt, bv)), cutlass.Float32)
        tVcV = thr_mma.partition_C(cute.make_identity_tensor((bt, bv)))

        rDH = cute.make_rmem_tensor(thr_mma.partition_shape_C((k_dim, bv)), cutlass.Float32)
        tHcH = thr_mma.partition_C(cute.make_identity_tensor((k_dim, bv)))
        rDH.fill(0.0)

        n_chunks = c_end - c_start
        for rev_i in range(n_chunks):
            c = c_end - 1 - rev_i
            t0 = bos + c * bt
            rem = eos - t0
            chunk_len = bt if rem > bt else rem
            chunk_id = boh_doc + c

            # 1. Persist current reverse state dH to global memory and sDH[v, k].
            for i in cutlass.range_constexpr(cute.size(rDH)):
                coord = tHcH[i]
                k_loc = coord[0]
                v_loc = coord[1]
                dh_bf = ab_dtype(rDH[i])
                mDH[chunk_id, ihv, k_loc, v0 + v_loc] = dh_bf
                sDH[v_loc, k_loc] = dh_bf

            # 2. Load g[0..chunk_len-1] first so scaled Q load can fuse exp2(g) * scale.
            if tidx < bt:
                sG[tidx] = mG[t0 + tidx, ihv] if tidx < chunk_len else cutlass.Float32(0.0)
            cute.arch.sync_threads()
            g_last = sG[chunk_len - 1]

            # 3. Coalesced 128-thread loads for sK[t, k], sQ_T[k, t], sNegW_T[k, t], and sDO_T[v, t].
            for step in cutlass.range_constexpr(bt):
                flat = tidx + step * 128
                t_loc = flat >> 7
                k_loc = flat & 127
                if t_loc < chunk_len:
                    t_abs = t0 + t_loc
                    sK[t_loc, k_loc] = mK[t_abs, ih, k_loc]
                    q_sc = cutlass.Float32(mQ[t_abs, ih, k_loc]) * (cute.math.exp2(sG[t_loc]) * scale_val)
                    sQ_T[k_loc, t_loc] = ab_dtype(q_sc)
                    sNegW_T[k_loc, t_loc] = ab_dtype(-cutlass.Float32(mW[t_abs, ihv, k_loc]))
                else:
                    sK[t_loc, k_loc] = ab_dtype(0.0)
                    sQ_T[k_loc, t_loc] = ab_dtype(0.0)
                    sNegW_T[k_loc, t_loc] = ab_dtype(0.0)

            do_iters = (bt * bv) // 128
            for step in cutlass.range_constexpr(do_iters):
                flat = tidx + step * 128
                t_loc = flat // bv
                v_loc = flat % bv
                if t_loc < chunk_len:
                    sDO_T[v_loc, t_loc] = mDO[t0 + t_loc, ihv, v0 + v_loc]
                else:
                    sDO_T[v_loc, t_loc] = ab_dtype(0.0)

            cute.arch.sync_threads()

            # 4. WGMMA #1: rDV[64, BV] = sK[64, 128] @ sDH[BV, 128]^T.
            warpgroup.fence()
            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
            cute.gemm(tiled_mma, rDV, tCrK[None, None, 0], tCrDH_smem[None, None, 0], rDV)
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            for kb in cutlass.range_constexpr(1, k_blocks_128):
                cute.gemm(tiled_mma, rDV, tCrK[None, None, kb], tCrDH_smem[None, None, kb], rDV)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            # 5. dv_c = rDV * exp2(g_last - g[t]) + dv_local, store global dv_out + sDV_T[v, t].
            for i in cutlass.range_constexpr(cute.size(rDV)):
                coord = tVcV[i]
                t_loc = coord[0]
                v_loc = coord[1]
                if t_loc < chunk_len:
                    t_abs = t0 + t_loc
                    v_abs = v0 + v_loc
                    dv_val = rDV[i] * cute.math.exp2(g_last - sG[t_loc]) + cutlass.Float32(mDvLocal[t_abs, ihv, v_abs])
                    dv_bf = ab_dtype(dv_val)
                    mDvOut[t_abs, ihv, v_abs] = dv_bf
                    sDV_T[v_loc, t_loc] = dv_bf
                else:
                    sDV_T[v_loc, t_loc] = ab_dtype(0.0)

            cute.arch.sync_threads()

            # 6. Decay rDH in registers and accumulate WGMMA #2 (+Q_scaled^T @ dO) and #3 (+(-W)^T @ dV).
            decay_last = cute.math.exp2(g_last)
            for i in cutlass.range_constexpr(cute.size(rDH)):
                rDH[i] = rDH[i] * decay_last

            warpgroup.fence()
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            for kb in cutlass.range_constexpr(k_blocks_64):
                cute.gemm(tiled_mma, rDH, tCrQ_T[None, None, kb], tCrDO_T[None, None, kb], rDH)
            for kb in cutlass.range_constexpr(k_blocks_64):
                cute.gemm(tiled_mma, rDH, tCrNegW_T[None, None, kb], tCrDV_T[None, None, kb], rDH)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            cute.arch.sync_threads()

    @cute.jit
    def _launch_fwd_h(
        mK: cute.Tensor,
        mW: cute.Tensor,
        mU: cute.Tensor,
        mG: cute.Tensor,
        mH: cute.Tensor,
        mVNew: cute.Tensor,
        mPartMeta: cute.Tensor,
        mPartIds: cute.Tensor,
        n_active: cutlass.Int32,
        stream,
    ):
        sw128 = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, ab_dtype)
        sW_layout = cute.tile_to_shape(sw128, (bt, k_dim), order=(0, 1))
        sH_layout = cute.tile_to_shape(sw128, (bv, k_dim), order=(0, 1))
        sK_T_layout = cute.tile_to_shape(sw128, (k_dim, bt), order=(0, 1))
        sV_T_layout = cute.tile_to_shape(sw128, (bv, bt), order=(0, 1))
        tiled_mma = _make_tiled_mma()
        _fwd_h_kernel(
            mK,
            mW,
            mU,
            mG,
            mH,
            mVNew,
            mPartMeta,
            mPartIds,
            sW_layout,
            sH_layout,
            sK_T_layout,
            sV_T_layout,
            tiled_mma,
        ).launch(grid=(n_active, num_v * nv, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _launch_bwd_dhu(
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mW: cute.Tensor,
        mG: cute.Tensor,
        mDO: cute.Tensor,
        mDvLocal: cute.Tensor,
        mDH: cute.Tensor,
        mDvOut: cute.Tensor,
        mPartMeta: cute.Tensor,
        mPartIds: cute.Tensor,
        scale_val: cutlass.Float32,
        n_active: cutlass.Int32,
        stream,
    ):
        sw128 = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, ab_dtype)
        sK_layout = cute.tile_to_shape(sw128, (bt, k_dim), order=(0, 1))
        sDH_layout = cute.tile_to_shape(sw128, (bv, k_dim), order=(0, 1))
        sQ_T_layout = cute.tile_to_shape(sw128, (k_dim, bt), order=(0, 1))
        sDO_T_layout = cute.tile_to_shape(sw128, (bv, bt), order=(0, 1))
        tiled_mma = _make_tiled_mma()
        _bwd_dhu_kernel(
            mQ,
            mK,
            mW,
            mG,
            mDO,
            mDvLocal,
            mDH,
            mDvOut,
            mPartMeta,
            mPartIds,
            scale_val,
            sK_layout,
            sDH_layout,
            sQ_T_layout,
            sDO_T_layout,
            tiled_mma,
        ).launch(grid=(n_active, num_v * nv, 1), block=(128, 1, 1), stream=stream)

    # Compile once against dynamic-layout representative tensors with every dynamic dim > 1 so CuTeDSL
    # mark_layout_dynamic never specializes a size-1 leading/batch mode into a static broadcast stride.
    n_tok_ex = bt * 4
    ex_k = torch.zeros((n_tok_ex, num_k, k_dim), device=device, dtype=dtype)
    ex_q = torch.zeros((n_tok_ex, num_k, k_dim), device=device, dtype=dtype)
    ex_w = torch.zeros((n_tok_ex, num_v, k_dim), device=device, dtype=dtype)
    ex_u = torch.zeros((n_tok_ex, num_v, v_dim), device=device, dtype=dtype)
    ex_g = torch.zeros((n_tok_ex, num_v), device=device, dtype=torch.float32)
    ex_h = torch.zeros((4, num_v, k_dim, v_dim), device=device, dtype=dtype)
    ex_vn = torch.zeros((n_tok_ex, num_v, v_dim), device=device, dtype=dtype)
    ex_meta = torch.tensor(
        [
            [0, 0, bt, 0, 1, 0, 0],
            [0, bt, 2 * bt, 1, 1, 0, 0],
            [0, 2 * bt, 3 * bt, 2, 1, 0, 0],
            [0, 3 * bt, 4 * bt, 3, 1, 0, 0],
        ],
        device=device,
        dtype=torch.int64,
    )
    ex_ids = torch.arange(4, device=device, dtype=torch.int64)
    ex_stream = _make_cu_stream(device, cu_stream_cls)

    compiled_fwd = cute.compile(
        _launch_fwd_h,
        _wrap_dlpack(ex_k, from_dlpack_fn),
        _wrap_dlpack(ex_w, from_dlpack_fn),
        _wrap_dlpack(ex_u, from_dlpack_fn),
        _wrap_dlpack(ex_g, from_dlpack_fn, assumed_align=4),
        _wrap_dlpack(ex_h, from_dlpack_fn),
        _wrap_dlpack(ex_vn, from_dlpack_fn),
        _wrap_dlpack(ex_meta, from_dlpack_fn, assumed_align=8),
        _wrap_dlpack(ex_ids, from_dlpack_fn, assumed_align=8),
        cutlass.Int32(4),
        ex_stream,
    )
    compiled_bwd = cute.compile(
        _launch_bwd_dhu,
        _wrap_dlpack(ex_q, from_dlpack_fn),
        _wrap_dlpack(ex_k, from_dlpack_fn),
        _wrap_dlpack(ex_w, from_dlpack_fn),
        _wrap_dlpack(ex_g, from_dlpack_fn, assumed_align=4),
        _wrap_dlpack(ex_u, from_dlpack_fn),
        _wrap_dlpack(ex_u, from_dlpack_fn),
        _wrap_dlpack(ex_h, from_dlpack_fn),
        _wrap_dlpack(ex_vn, from_dlpack_fn),
        _wrap_dlpack(ex_meta, from_dlpack_fn, assumed_align=8),
        _wrap_dlpack(ex_ids, from_dlpack_fn, assumed_align=8),
        cutlass.Float32(k_dim**-0.5),
        cutlass.Int32(4),
        ex_stream,
    )

    def _run_fwd(
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
        h: torch.Tensor,
        v_new: torch.Tensor,
        part_meta: torch.Tensor,
        part_ids: torch.Tensor,
    ) -> None:
        n_active = int(part_ids.shape[0])
        if n_active <= 0:
            return
        bsz, seq_len = k.shape[0], k.shape[1]
        n_tok = bsz * seq_len
        stream = _make_cu_stream(k.device, cu_stream_cls)
        compiled_fwd(
            _wrap_dlpack(k.reshape(n_tok, num_k, k_dim), from_dlpack_fn),
            _wrap_dlpack(w.reshape(n_tok, num_v, k_dim), from_dlpack_fn),
            _wrap_dlpack(u.reshape(n_tok, num_v, v_dim), from_dlpack_fn),
            _wrap_dlpack(g.reshape(n_tok, num_v), from_dlpack_fn, assumed_align=4),
            _wrap_dlpack(h, from_dlpack_fn),
            _wrap_dlpack(v_new.reshape(n_tok, num_v, v_dim), from_dlpack_fn),
            _wrap_dlpack(part_meta, from_dlpack_fn, assumed_align=8),
            _wrap_dlpack(part_ids, from_dlpack_fn, assumed_align=8),
            cutlass.Int32(n_active),
            stream,
        )

    def _run_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        g: torch.Tensor,
        do: torch.Tensor,
        dv_local: torch.Tensor,
        dh: torch.Tensor,
        dv_out: torch.Tensor,
        part_meta: torch.Tensor,
        part_ids: torch.Tensor,
        scale: float,
    ) -> None:
        n_active = int(part_ids.shape[0])
        if n_active <= 0:
            return
        bsz, seq_len = k.shape[0], k.shape[1]
        n_tok = bsz * seq_len
        stream = _make_cu_stream(k.device, cu_stream_cls)
        compiled_bwd(
            _wrap_dlpack(q.reshape(n_tok, num_k, k_dim), from_dlpack_fn),
            _wrap_dlpack(k.reshape(n_tok, num_k, k_dim), from_dlpack_fn),
            _wrap_dlpack(w.reshape(n_tok, num_v, k_dim), from_dlpack_fn),
            _wrap_dlpack(g.reshape(n_tok, num_v), from_dlpack_fn, assumed_align=4),
            _wrap_dlpack(do.reshape(n_tok, num_v, v_dim), from_dlpack_fn),
            _wrap_dlpack(dv_local.reshape(n_tok, num_v, v_dim), from_dlpack_fn),
            _wrap_dlpack(dh, from_dlpack_fn),
            _wrap_dlpack(dv_out.reshape(n_tok, num_v, v_dim), from_dlpack_fn),
            _wrap_dlpack(part_meta, from_dlpack_fn, assumed_align=8),
            _wrap_dlpack(part_ids, from_dlpack_fn, assumed_align=8),
            cutlass.Float32(float(scale)),
            cutlass.Int32(n_active),
            stream,
        )

    pair = (_run_fwd, _run_bwd)
    _COMPILED_PAIR_CACHE[cache_key] = pair
    return pair


def _verify_cutedsl_parity(
    *,
    fwd_launcher: Callable[..., None],
    bwd_launcher: Callable[..., None],
    num_k: int,
    num_v: int,
    k_dim: int,
    v_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[bool, str]:
    """Verify dense (partial last chunk) AND packed-varlen fwd+bwd parity across 2 distinct-buffer calls each."""
    if _reference_impl is None:
        raise RuntimeError("persistent GDN reference implementations are not registered")

    tol = _CUTEDSL_PARITY_TOL_BF16 if dtype == torch.bfloat16 else _CUTEDSL_PARITY_TOL_FP16
    scale = k_dim**-0.5
    cases = (
        ("dense_partial", 170, None),
        ("varlen_packed", 192, [0, 50, 130, 192]),
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260401)

    for case_name, seq_len, cu_vals in cases:
        cu_t = torch.tensor(cu_vals, device=device, dtype=torch.int64) if cu_vals is not None else None
        cu_cpu = torch.tensor(cu_vals, dtype=torch.int64) if cu_vals is not None else None
        plan = _reference_impl.build_partition_plan(
            batch_size=1,
            seq_len=seq_len,
            cu_seqlens=cu_t,
            cu_seqlens_cpu=cu_cpu,
            chunk_indices=None,
            device=device,
            max_chunks_per_part=_reference_impl.max_chunks,
        )
        # Run 2 calls on distinct buffers to verify dynamic pointer rebinding.
        for call_idx in range(2):
            q = (torch.randn((1, seq_len, num_k, k_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            k = (torch.randn((1, seq_len, num_k, k_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            w = (torch.randn((1, seq_len, num_v, k_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            u = (torch.randn((1, seq_len, num_v, v_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            do = (torch.randn((1, seq_len, num_v, v_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            dv_local = (torch.randn((1, seq_len, num_v, v_dim), generator=gen, dtype=torch.float32) * 0.25).to(
                device=device, dtype=dtype
            )
            # Chunk-local negative log2 decay cumsum matching _gdn_gate_cumsum_beta_kernel.
            g_step = -torch.rand((1, seq_len, num_v), generator=gen, dtype=torch.float32) * 0.08
            g = torch.zeros_like(g_step)
            bounds = [(0, seq_len)] if cu_vals is None else list(zip(cu_vals[:-1], cu_vals[1:], strict=True))
            for bos, eos in bounds:
                for t0 in range(bos, eos, _GDN_BT):
                    t1 = min(t0 + _GDN_BT, eos)
                    g[:, t0:t1, :] = torch.cumsum(g_step[:, t0:t1, :], dim=1)
            g = g.to(device=device)

            h_ref, vn_ref, _, _ = _reference_impl.affine_fwd(k, w, u, g, plan)
            dh_ref, dv_ref = _reference_impl.affine_bwd(q, k, w, g, do, dv_local, scale, plan, None, None)

            h_out = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=device, dtype=dtype)
            vn_out = torch.empty_like(u)
            fwd_launcher(k, w, u, g, h_out, vn_out, plan.part_meta, plan.fwd_pass1_ids)

            dh_out = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=device, dtype=dtype)
            dv_out = torch.empty_like(do)
            bwd_launcher(q, k, w, g, do, dv_local, dh_out, dv_out, plan.part_meta, plan.bwd_pass1_ids, scale)

            for name, got, ref in (
                ("h", h_out, h_ref),
                ("v_new", vn_out, vn_ref),
                ("dh", dh_out, dh_ref),
                ("dv", dv_out, dv_ref),
            ):
                if not bool(torch.isfinite(got).all()):
                    return False, f"{case_name} call={call_idx} {name} non-finite"
                max_err = float((got.float() - ref.float()).abs().max().item())
                if max_err > tol:
                    return False, f"{case_name} call={call_idx} {name} max_err={max_err:.4e} > {tol:.4e}"
    return True, "ok"


def _benchmark_cutedsl_vs_triton(
    *,
    fwd_launcher: Callable[..., None],
    bwd_launcher: Callable[..., None],
    num_k: int,
    num_v: int,
    k_dim: int,
    v_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    seq_len: int = 4096,
    iters: int = 4,
) -> tuple[float, float]:
    """Compare CUDA-event median latency (ms) of CuTeDSL vs Triton single-pass ``fwd_h + bwd_dhu``."""
    if _reference_impl is None:
        raise RuntimeError("persistent GDN benchmark implementations are not registered")

    plan = _reference_impl.build_partition_plan(
        batch_size=1,
        seq_len=seq_len,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        device=device,
        max_chunks_per_part=_reference_impl.max_chunks,
    )
    q = torch.randn((1, seq_len, num_k, k_dim), device=device, dtype=dtype) * 0.2
    k = torch.randn((1, seq_len, num_k, k_dim), device=device, dtype=dtype) * 0.2
    w = torch.randn((1, seq_len, num_v, k_dim), device=device, dtype=dtype) * 0.2
    u = torch.randn((1, seq_len, num_v, v_dim), device=device, dtype=dtype) * 0.2
    do = torch.randn((1, seq_len, num_v, v_dim), device=device, dtype=dtype) * 0.2
    dv_local = torch.randn((1, seq_len, num_v, v_dim), device=device, dtype=dtype) * 0.2
    g = -torch.rand((1, seq_len, num_v), device=device, dtype=torch.float32) * 0.05
    h_buf = torch.empty((plan.total_chunks, num_v, k_dim, v_dim), device=device, dtype=dtype)
    vn_buf = torch.empty_like(u)
    dh_buf = torch.empty_like(h_buf)
    dv_buf = torch.empty_like(do)
    scale = k_dim**-0.5

    def _measure(fn) -> float:
        fn()
        torch.cuda.synchronize(device)
        times: list[float] = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize(device)
            times.append(float(ev0.elapsed_time(ev1)))
        times.sort()
        return times[len(times) // 2]

    def _run_cutedsl_step():
        fwd_launcher(k, w, u, g, h_buf, vn_buf, plan.part_meta, plan.fwd_pass1_ids)
        bwd_launcher(q, k, w, g, do, dv_local, dh_buf, dv_buf, plan.part_meta, plan.bwd_pass1_ids, scale)

    def _run_triton_step():
        _reference_impl.triton_fwd(k, w, u, g, plan)
        _reference_impl.triton_bwd(q, k, w, g, do, dv_local, scale, plan, None, None)

    return _measure(_run_cutedsl_step), _measure(_run_triton_step)


def probe_cutedsl_gdn_capabilities(
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_k: int,
    num_v: int,
    k_dim: int,
    v_dim: int,
    require_hopper: bool = True,
    backend_override: Callable[[int], tuple[Callable[..., None], Callable[..., None]]] | None = None,
    bench_override: Callable[[int, Callable[..., None], Callable[..., None]], tuple[float, float]] | None = None,
) -> CuteDSLGdnCapabilities:
    """Probe SM90 CuTeDSL persistent GDN availability with strict dense+varlen parity and speed arbitration."""
    cache_key = (device.type, device.index, dtype, num_k, num_v, k_dim, v_dim)
    if backend_override is None and bench_override is None:
        cached = _CAPABILITY_CACHE.get(cache_key)
        if cached is not None:
            return cached

    def _store(caps: CuteDSLGdnCapabilities) -> CuteDSLGdnCapabilities:
        if backend_override is None and bench_override is None:
            _CAPABILITY_CACHE[cache_key] = caps
        return caps

    if not cutedsl_gdn_enabled():
        return _store(CuteDSLGdnCapabilities(available=False, reason="disabled_by_env"))
    if dtype not in _SUPPORTED_CUTEDSL_DTYPES:
        return _store(CuteDSLGdnCapabilities(available=False, reason=f"unsupported_dtype:{dtype}"))
    if k_dim != 128 or v_dim <= 0 or v_dim % 32 != 0 or num_k <= 0 or num_v <= 0 or num_v % num_k != 0:
        return _store(CuteDSLGdnCapabilities(available=False, reason="unsupported_head_dims"))
    if require_hopper:
        if device.type != "cuda" or not torch.cuda.is_available():
            return _store(CuteDSLGdnCapabilities(available=False, reason="not_cuda"))
        try:
            major, _ = torch.cuda.get_device_capability(device)
        except Exception as exc:
            return _store(CuteDSLGdnCapabilities(available=False, reason=f"capability_error:{exc}"))
        if major != 9:
            return _store(CuteDSLGdnCapabilities(available=False, reason=f"non_hopper_sm{major}"))

    if _reference_impl is None:
        return CuteDSLGdnCapabilities(available=False, reason="persistent_gdn_reference_not_registered")

    candidate_bvs = [32]
    if v_dim % 64 == 0:
        candidate_bvs.append(64)

    best: CuteDSLGdnCapabilities | None = None
    last_reason = "no_candidate"
    force = _cutedsl_force_enabled()

    for bv in candidate_bvs:
        try:
            if backend_override is not None:
                fwd_fn, bwd_fn = backend_override(bv)
            else:
                fwd_fn, bwd_fn = _build_sm90_cutedsl_kernels(
                    num_k=num_k,
                    num_v=num_v,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    bv=bv,
                    dtype=dtype,
                    device=device,
                )
        except Exception as exc:
            last_reason = f"compile_failed_bv{bv}:{type(exc).__name__}:{exc}"
            continue

        try:
            ok, parity_msg = _verify_cutedsl_parity(
                fwd_launcher=fwd_fn,
                bwd_launcher=bwd_fn,
                num_k=num_k,
                num_v=num_v,
                k_dim=k_dim,
                v_dim=v_dim,
                dtype=dtype,
                device=device,
            )
        except Exception as exc:
            last_reason = f"parity_exec_failed_bv{bv}:{type(exc).__name__}:{exc}"
            continue
        if not ok:
            last_reason = f"parity_failed_bv{bv}:{parity_msg}"
            continue

        try:
            if bench_override is not None:
                cute_ms, triton_ms = bench_override(bv, fwd_fn, bwd_fn)
            elif device.type == "cuda":
                cute_ms, triton_ms = _benchmark_cutedsl_vs_triton(
                    fwd_launcher=fwd_fn,
                    bwd_launcher=bwd_fn,
                    num_k=num_k,
                    num_v=num_v,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    dtype=dtype,
                    device=device,
                )
            else:
                cute_ms, triton_ms = 0.5, 1.0
        except Exception as exc:
            last_reason = f"bench_failed_bv{bv}:{type(exc).__name__}:{exc}"
            continue

        if force or cute_ms < triton_ms:
            if best is None or (best.cutedsl_ms is not None and cute_ms < best.cutedsl_ms):
                best = CuteDSLGdnCapabilities(
                    available=True,
                    bv=bv,
                    fwd_launcher=fwd_fn,
                    bwd_launcher=bwd_fn,
                    cutedsl_ms=cute_ms,
                    triton_ms=triton_ms,
                    reason="verified",
                )
        else:
            last_reason = f"slower_bv{bv}:cutedsl={cute_ms:.3f}ms>=triton={triton_ms:.3f}ms"

    if best is not None:
        logger.info(
            "CuTeDSL SM90 persistent GDN enabled (H=%d HV=%d K=%d V=%d BV=%d: %.3f ms vs %.3f ms Triton)",
            num_k,
            num_v,
            k_dim,
            v_dim,
            best.bv,
            best.cutedsl_ms or 0.0,
            best.triton_ms or 0.0,
        )
        return _store(best)

    logger.info(
        "CuTeDSL SM90 persistent GDN fallback to Triton (H=%d HV=%d K=%d V=%d): %s",
        num_k,
        num_v,
        k_dim,
        v_dim,
        last_reason,
    )
    return _store(CuteDSLGdnCapabilities(available=False, reason=last_reason))
