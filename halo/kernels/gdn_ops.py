"""Fused single-pass Triton data-movement kernels for GatedDeltaNet: vectorized ``split_qkv_contiguous`` (eliminating
three strided ``.contiguous()`` copies in ``fla``'s input guard and the backward ``torch.cat``) and fused GQA
group-sum-and-cast ``gqa_sum_qk_to_dtype`` (eliminating transient fp32 buffers and bf16 cast copies in GDN backward)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SPLIT_BLOCK_C = 1024
_SPLIT_ROWS = 4
_SPLIT_NUM_WARPS = 4
_GQA_ROWS = 4
_GQA_MAX_GROUP = 16
_GQA_MAX_K = 1024


def _uniform_row_stride(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, stride_row)`` without copying when the last axis is contiguous and all leading dims form a
    uniform row stride."""
    if t.ndim < 2:
        raise ValueError(f"Expected at least a 2-D tensor, got shape {tuple(t.shape)}")
    if t.stride(-1) == 1:
        stride_row = t.stride(-2)
        uniform = True
        for dim in range(t.ndim - 3, -1, -1):
            if t.shape[dim] > 1 and t.stride(dim) != t.stride(dim + 1) * t.shape[dim + 1]:
                uniform = False
                break
        if uniform:
            return t, stride_row
    t_c = t.contiguous()
    return t_c, t_c.shape[-1]


def _qkv_row_align(tensors: tuple[torch.Tensor, ...], strides: tuple[int, ...], block_c: int) -> int:
    """Return 16-byte vector element alignment (8 for bf16/fp16, 4 for fp32) when every base pointer, row stride,
    segment offset, and tile width is 16-byte aligned; otherwise ``1`` for safe unaligned fallback."""
    elem_bytes = tensors[0].element_size()
    if elem_bytes <= 0 or 16 % elem_bytes != 0:
        return 1
    vec_elems = 16 // elem_bytes
    if block_c % vec_elems != 0:
        return 1
    for t in tensors:
        if t.element_size() != elem_bytes or t.data_ptr() % 16 != 0:
            return 1
    for s in strides:
        if (s * elem_bytes) % 16 != 0:
            return 1
    return vec_elems


def split_qkv_contiguous_eager(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference QKV split producing contiguous ``(query, key, value)`` head-reshaped tensors."""
    lead_shape = mixed_qkv.shape[:-1]
    query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
    num_k_heads = key_dim // head_k_dim
    num_v_heads = value_dim // head_v_dim
    return (
        query.contiguous().view(*lead_shape, num_k_heads, head_k_dim),
        key.contiguous().view(*lead_shape, num_k_heads, head_k_dim),
        value.contiguous().view(*lead_shape, num_v_heads, head_v_dim),
    )


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "stride_src_step"])
    def _split_qkv_fwd_kernel(
        src_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        n_rows,
        stride_src_step,
        KEY_DIM: tl.constexpr,
        VAL_DIM: tl.constexpr,
        N_BLOCKS_K: tl.constexpr,
        STRIDE_SCALE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROWS: tl.constexpr,
        ROW_ALIGN: tl.constexpr,
    ):
        """Single-pass segmented copy splitting ``[N, 2*KEY_DIM + VAL_DIM]`` into contiguous Q, K, and V buffers."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        row0 = pid_r * ROWS
        stride_src64 = (tl.full([], 1, tl.int64) * stride_src_step) * STRIDE_SCALE
        base_cols = tl.max_contiguous(tl.arange(0, BLOCK_C), BLOCK_C)
        base_cols64 = base_cols.to(tl.int64)

        if pid_c < N_BLOCKS_K:
            col_base = pid_c * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < KEY_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_src64
                dst_row = row * KEY_DIM
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(src_ptr + src_row + col64, mask=mask, other=0.0)
                tl.store(q_ptr + dst_row + col64, val, mask=mask)
        elif pid_c < 2 * N_BLOCKS_K:
            col_base = (pid_c - N_BLOCKS_K) * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < KEY_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_src64 + KEY_DIM
                dst_row = row * KEY_DIM
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(src_ptr + src_row + col64, mask=mask, other=0.0)
                tl.store(k_ptr + dst_row + col64, val, mask=mask)
        else:
            col_base = (pid_c - 2 * N_BLOCKS_K) * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < VAL_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_src64 + (2 * KEY_DIM)
                dst_row = row * VAL_DIM
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(src_ptr + src_row + col64, mask=mask, other=0.0)
                tl.store(v_ptr + dst_row + col64, val, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "stride_dq_step", "stride_dk_step", "stride_dv_step"])
    def _merge_qkv_bwd_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dst_ptr,
        n_rows,
        stride_dq_step,
        stride_dk_step,
        stride_dv_step,
        KEY_DIM: tl.constexpr,
        VAL_DIM: tl.constexpr,
        TOTAL_DIM: tl.constexpr,
        N_BLOCKS_K: tl.constexpr,
        DQ_SCALE: tl.constexpr,
        DK_SCALE: tl.constexpr,
        DV_SCALE: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROWS: tl.constexpr,
        ROW_ALIGN: tl.constexpr,
    ):
        """Single-pass segmented copy merging ``(dq, dk, dv)`` directly into contiguous ``d_mixed_qkv``."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        row0 = pid_r * ROWS
        zero_vec = tl.zeros((BLOCK_C,), dtype=dst_ptr.dtype.element_ty)
        base_cols = tl.max_contiguous(tl.arange(0, BLOCK_C), BLOCK_C)
        base_cols64 = base_cols.to(tl.int64)

        if pid_c < N_BLOCKS_K:
            col_base = pid_c * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < KEY_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            stride_dq64 = (tl.full([], 1, tl.int64) * stride_dq_step) * DQ_SCALE
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_dq64
                dst_row = row * TOTAL_DIM
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(dq_ptr + src_row + col64, mask=mask, other=0.0) if HAS_DQ else zero_vec
                tl.store(dst_ptr + dst_row + col64, val, mask=mask)
        elif pid_c < 2 * N_BLOCKS_K:
            col_base = (pid_c - N_BLOCKS_K) * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < KEY_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            stride_dk64 = (tl.full([], 1, tl.int64) * stride_dk_step) * DK_SCALE
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_dk64
                dst_row = row * TOTAL_DIM + KEY_DIM
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(dk_ptr + src_row + col64, mask=mask, other=0.0) if HAS_DK else zero_vec
                tl.store(dst_ptr + dst_row + col64, val, mask=mask)
        else:
            col_base = (pid_c - 2 * N_BLOCKS_K) * BLOCK_C
            col_offs = col_base + base_cols
            col_mask = col_offs < VAL_DIM
            col_base64 = col_base.to(tl.int64)
            if ROW_ALIGN > 1:
                col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
            col64 = col_base64 + base_cols64
            stride_dv64 = (tl.full([], 1, tl.int64) * stride_dv_step) * DV_SCALE
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = col_mask & (row < n_rows)
                src_row = row * stride_dv64
                dst_row = row * TOTAL_DIM + (2 * KEY_DIM)
                if ROW_ALIGN > 1:
                    src_row = tl.multiple_of(src_row, ROW_ALIGN)
                    dst_row = tl.multiple_of(dst_row, ROW_ALIGN)
                val = tl.load(dv_ptr + src_row + col64, mask=mask, other=0.0) if HAS_DV else zero_vec
                tl.store(dst_ptr + dst_row + col64, val, mask=mask)

    @triton.jit(do_not_specialize=["n_out_rows"])
    def _gqa_sum_qk_kernel(
        dq_buf_ptr,
        dk_buf_ptr,
        dq_out_ptr,
        dk_out_ptr,
        n_out_rows,
        GROUP: tl.constexpr,
        K_DIM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Single-pass fp32 group reduction writing ``dq`` and ``dk`` directly in the target dtype without fp32 buffers."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        row0 = pid_r * ROWS
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_DIM
        k64 = k_offs.to(tl.int64)

        if pid_t == 0:
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = k_mask & (row < n_out_rows)
                acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
                base = row * (GROUP * K_DIM)
                for g in tl.static_range(GROUP):
                    acc += tl.load(dq_buf_ptr + base + (g * K_DIM) + k64, mask=mask, other=0.0).to(tl.float32)
                tl.store(dq_out_ptr + row * K_DIM + k64, acc.to(dq_out_ptr.dtype.element_ty), mask=mask)
        else:
            for r in tl.static_range(ROWS):
                row = row0 + r
                mask = k_mask & (row < n_out_rows)
                acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
                base = row * (GROUP * K_DIM)
                for g in tl.static_range(GROUP):
                    acc += tl.load(dk_buf_ptr + base + (g * K_DIM) + k64, mask=mask, other=0.0).to(tl.float32)
                tl.store(dk_out_ptr + row * K_DIM + k64, acc.to(dk_out_ptr.dtype.element_ty), mask=mask)


def _supports_triton_split_qkv(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> bool:
    if (
        triton is None
        or not mixed_qkv.is_cuda
        or mixed_qkv.device.type != "cuda"
        or mixed_qkv.ndim < 2
        or mixed_qkv.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if hasattr(mixed_qkv, "_local_tensor"):
        return False
    if key_dim <= 0 or value_dim <= 0 or head_k_dim <= 0 or head_v_dim <= 0:
        return False
    if key_dim % head_k_dim != 0 or value_dim % head_v_dim != 0:
        return False
    return mixed_qkv.shape[-1] == 2 * key_dim + value_dim


def _flatten_head_grad(
    grad: torch.Tensor | None, n_rows: int, width: int, dtype: torch.dtype
) -> tuple[torch.Tensor | None, int]:
    if grad is None:
        return None, 0
    g = grad if grad.dtype == dtype else grad.to(dtype)
    if g.is_contiguous():
        return g.view(n_rows, width), width
    # Contiguous head slice with uniform row stride avoids a separate copy when heads are contiguous.
    if g.ndim >= 2 and g.stride(-1) == 1 and g.stride(-2) == g.shape[-1]:
        g_merged = g.reshape(-1, width) if g.ndim == 2 else None
        if g_merged is not None and g_merged.stride(-1) == 1:
            return g_merged, g_merged.stride(0)
    g_c = g.contiguous()
    return g_c.view(n_rows, width), width


class _SplitQKVContiguousFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mixed_qkv: torch.Tensor,
        key_dim: int,
        value_dim: int,
        head_k_dim: int,
        head_v_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead_shape = mixed_qkv.shape[:-1]
        total_dim = mixed_qkv.shape[-1]
        n_rows = mixed_qkv.numel() // total_dim if total_dim else 0
        num_k_heads = key_dim // head_k_dim
        num_v_heads = value_dim // head_v_dim

        q = torch.empty((*lead_shape, num_k_heads, head_k_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
        k = torch.empty((*lead_shape, num_k_heads, head_k_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
        v = torch.empty((*lead_shape, num_v_heads, head_v_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)

        if n_rows > 0:
            src_view, stride_src = _uniform_row_stride(mixed_qkv)
            stride_scale = 8 if stride_src % 8 == 0 else 1
            row_align = _qkv_row_align((src_view, q, k, v), (stride_src, key_dim, value_dim), _SPLIT_BLOCK_C)
            n_blocks_k = triton.cdiv(key_dim, _SPLIT_BLOCK_C)
            n_blocks_v = triton.cdiv(value_dim, _SPLIT_BLOCK_C)
            grid = (triton.cdiv(n_rows, _SPLIT_ROWS), 2 * n_blocks_k + n_blocks_v)
            _split_qkv_fwd_kernel[grid](
                src_view,
                q,
                k,
                v,
                n_rows,
                stride_src // stride_scale,
                KEY_DIM=key_dim,
                VAL_DIM=value_dim,
                N_BLOCKS_K=n_blocks_k,
                STRIDE_SCALE=stride_scale,
                BLOCK_C=_SPLIT_BLOCK_C,
                ROWS=_SPLIT_ROWS,
                ROW_ALIGN=row_align,
                num_warps=_SPLIT_NUM_WARPS,
            )

        ctx.set_materialize_grads(False)
        ctx.orig_shape = mixed_qkv.shape
        ctx.dtype = mixed_qkv.dtype
        ctx.device = mixed_qkv.device
        ctx.key_dim = key_dim
        ctx.value_dim = value_dim
        ctx.n_rows = n_rows
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor | None, dk: torch.Tensor | None, dv: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        n_rows = ctx.n_rows
        if n_rows == 0 or (dq is None and dk is None and dv is None):
            return torch.zeros(ctx.orig_shape, device=ctx.device, dtype=ctx.dtype), None, None, None, None

        key_dim = ctx.key_dim
        value_dim = ctx.value_dim
        total_dim = 2 * key_dim + value_dim
        dst = torch.empty(ctx.orig_shape, device=ctx.device, dtype=ctx.dtype)

        dq_2d, s_dq = _flatten_head_grad(dq, n_rows, key_dim, ctx.dtype)
        dk_2d, s_dk = _flatten_head_grad(dk, n_rows, key_dim, ctx.dtype)
        dv_2d, s_dv = _flatten_head_grad(dv, n_rows, value_dim, ctx.dtype)

        dq_scale = 8 if (dq_2d is not None and s_dq % 8 == 0) else 1
        dk_scale = 8 if (dk_2d is not None and s_dk % 8 == 0) else 1
        dv_scale = 8 if (dv_2d is not None and s_dv % 8 == 0) else 1

        align_tensors = tuple(t for t in (dst, dq_2d, dk_2d, dv_2d) if t is not None)
        align_strides = (
            total_dim,
            key_dim,
            value_dim,
            *(s for t, s in ((dq_2d, s_dq), (dk_2d, s_dk), (dv_2d, s_dv)) if t is not None),
        )
        row_align = _qkv_row_align(align_tensors, align_strides, _SPLIT_BLOCK_C)

        n_blocks_k = triton.cdiv(key_dim, _SPLIT_BLOCK_C)
        n_blocks_v = triton.cdiv(value_dim, _SPLIT_BLOCK_C)
        grid = (triton.cdiv(n_rows, _SPLIT_ROWS), 2 * n_blocks_k + n_blocks_v)
        _merge_qkv_bwd_kernel[grid](
            dq_2d if dq_2d is not None else dst,
            dk_2d if dk_2d is not None else dst,
            dv_2d if dv_2d is not None else dst,
            dst,
            n_rows,
            s_dq // dq_scale if dq_2d is not None else 0,
            s_dk // dk_scale if dk_2d is not None else 0,
            s_dv // dv_scale if dv_2d is not None else 0,
            KEY_DIM=key_dim,
            VAL_DIM=value_dim,
            TOTAL_DIM=total_dim,
            N_BLOCKS_K=n_blocks_k,
            DQ_SCALE=dq_scale,
            DK_SCALE=dk_scale,
            DV_SCALE=dv_scale,
            HAS_DQ=dq_2d is not None,
            HAS_DK=dk_2d is not None,
            HAS_DV=dv_2d is not None,
            BLOCK_C=_SPLIT_BLOCK_C,
            ROWS=_SPLIT_ROWS,
            ROW_ALIGN=row_align,
            num_warps=_SPLIT_NUM_WARPS,
        )
        return dst, None, None, None, None


def split_qkv_contiguous(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``mixed_qkv`` ``[..., 2*key_dim + value_dim]`` into contiguous ``(query, key, value)`` head tensors in
    one Triton pass on CUDA (and merge gradients in one pass in backward), falling back eagerly off CUDA."""
    if _supports_triton_split_qkv(mixed_qkv, key_dim, value_dim, head_k_dim, head_v_dim):
        return _SplitQKVContiguousFunction.apply(mixed_qkv, key_dim, value_dim, head_k_dim, head_v_dim)
    return split_qkv_contiguous_eager(mixed_qkv, key_dim, value_dim, head_k_dim, head_v_dim)


def split_qkv_contiguous_triton(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke the Triton ``split_qkv_contiguous`` autograd function directly (for interpreted/CUDA kernel testing)."""
    return _SplitQKVContiguousFunction.apply(mixed_qkv, key_dim, value_dim, head_k_dim, head_v_dim)


def gqa_sum_qk_to_dtype_eager(
    dq_buf: torch.Tensor,
    dk_buf: torch.Tensor,
    heads: int,
    group: int,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference GQA group reduction matching ``gated_delta_backward``'s fp32 sum and dtype cast."""
    batch, length, _, key_dim = dq_buf.shape
    dq = dq_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(q_dtype)
    dk = dk_buf.view(batch, length, heads, group, key_dim).sum(dim=3, dtype=torch.float32).to(k_dtype)
    return dq, dk


def _supports_triton_gqa_sum_qk(
    dq_buf: torch.Tensor,
    dk_buf: torch.Tensor,
    group: int,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
) -> bool:
    if triton is None or not (
        dq_buf.is_cuda and dk_buf.is_cuda and dq_buf.device.type == "cuda" and dk_buf.device.type == "cuda"
    ):
        return False
    if dq_buf.shape != dk_buf.shape or dq_buf.ndim != 4:
        return False
    if q_dtype != k_dtype or dq_buf.dtype != dk_buf.dtype:
        return False
    if q_dtype not in _SUPPORTED_DTYPES or dq_buf.dtype not in _SUPPORTED_DTYPES:
        return False
    key_dim = dq_buf.shape[-1]
    return 1 < group <= _GQA_MAX_GROUP and 0 < key_dim <= _GQA_MAX_K


def gqa_sum_qk_to_dtype_triton(
    dq_buf: torch.Tensor,
    dk_buf: torch.Tensor,
    heads: int,
    group: int,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke the Triton GQA ``dq``/``dk`` group-sum kernel directly (for interpreted/CUDA kernel testing)."""
    batch, length, _, key_dim = dq_buf.shape
    dq_in = dq_buf.contiguous()
    dk_in = dk_buf.contiguous()
    dq_out = torch.empty((batch, length, heads, key_dim), device=dq_buf.device, dtype=q_dtype)
    dk_out = torch.empty((batch, length, heads, key_dim), device=dk_buf.device, dtype=k_dtype)
    n_out_rows = batch * length * heads
    if n_out_rows > 0 and key_dim > 0:
        block_k = max(triton.next_power_of_2(key_dim), 32)
        num_warps = 4 if block_k <= 256 else 8
        grid = (triton.cdiv(n_out_rows, _GQA_ROWS), 2)
        _gqa_sum_qk_kernel[grid](
            dq_in,
            dk_in,
            dq_out,
            dk_out,
            n_out_rows,
            GROUP=group,
            K_DIM=key_dim,
            BLOCK_K=block_k,
            ROWS=_GQA_ROWS,
            num_warps=num_warps,
        )
    return dq_out, dk_out


def gqa_sum_qk_to_dtype(
    dq_buf: torch.Tensor,
    dk_buf: torch.Tensor,
    heads: int,
    group: int,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce ``[B, L, H*G, K]`` ``dq_buf`` and ``dk_buf`` across ``G`` in fp32 and store directly in
    ``(q_dtype, k_dtype)`` via one Triton pass on CUDA, falling back to eager torch otherwise."""
    if _supports_triton_gqa_sum_qk(dq_buf, dk_buf, group, q_dtype, k_dtype):
        return gqa_sum_qk_to_dtype_triton(dq_buf, dk_buf, heads, group, q_dtype, k_dtype)
    return gqa_sum_qk_to_dtype_eager(dq_buf, dk_buf, heads, group, q_dtype, k_dtype)


def warm_gdn_ops_kernels(
    *,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Compile ``split_qkv_contiguous`` (fwd + bwd) and ``gqa_sum_qk_to_dtype`` (when ``num_v_heads > num_k_heads``)
    so no step compiles mid-run."""
    if triton is None or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    total_dim = 2 * key_dim + value_dim
    x = torch.zeros((1, 4, total_dim), device=device, dtype=dtype, requires_grad=True)
    q, k, v = split_qkv_contiguous(x, key_dim, value_dim, head_k_dim, head_v_dim)
    (q.sum() + k.sum() + v.sum()).backward()

    num_k_heads = key_dim // head_k_dim
    num_v_heads = value_dim // head_v_dim
    if num_v_heads > num_k_heads and num_v_heads % num_k_heads == 0:
        group = num_v_heads // num_k_heads
        buf = torch.zeros((1, 4, num_v_heads, head_k_dim), device=device, dtype=dtype)
        gqa_sum_qk_to_dtype(buf, buf, num_k_heads, group, dtype, dtype)
