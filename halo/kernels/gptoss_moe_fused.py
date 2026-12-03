"""Fused GptOss MoE Triton kernels: bias-fused clamped SwiGLU (packed and split), bias-fused weighted unpermute with
zero-copy DeepEP wire padding, wire-padded gather permute, and deterministic zero-onehot segmented bias gradients."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_BLOCK_H = 1024
_PERM_NUM_WARPS = 4
_SEG_BLOCK_W = 512
_SEG_SPLIT_THRESHOLD = 1024
_SEG_NUM_WARPS = 4
_FUSED_UNPERM_DBIAS_MAX_HIDDEN = 4096


def _seg_num_splits(n_rows: int, num_experts: int) -> int:
    if n_rows <= _SEG_SPLIT_THRESHOLD or num_experts <= 0:
        return 1
    # Keep >= 512 (expert, split) tasks so skewed or low-E (e.g. EP8 E=4) workloads saturate SM90 SMs.
    return max(16, min(64, (512 + num_experts - 1) // num_experts))


def _glu_tile(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_m, rows, num_warps = 512, 8, 4
    grid_rows = (n_rows + rows - 1) // rows
    grid_cols = (width + block_m - 1) // block_m
    return (grid_rows, grid_cols), {"BLOCK_M": block_m, "ROWS": rows, "num_warps": num_warps}


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "num_splits"])
    def _segmented_sum_kernel(
        src_ptr,
        offs_ptr,
        out_ptr,
        n_rows,
        num_experts,
        width,
        stride_row,
        num_splits,
        BLOCK_W: tl.constexpr,
    ):
        """Deterministic segmented fp32 sum over ``offs``: ``out[s, e, w] = sum_{r in split(e, s)} src[r, w]``."""
        e = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_s = tl.program_id(2)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        stride_i64 = tl.cast(stride_row, tl.int64)

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            vals = tl.load(
                src_ptr + row * stride_i64 + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc += vals

        out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e.to(tl.int64)
        tl.store(
            out_ptr + out_row * tl.cast(width, tl.int64) + cols_i64,
            acc.to(out_ptr.dtype.element_ty),
            mask=col_mask,
        )

    @triton.jit(do_not_specialize=["n_rows"])
    def _gptoss_glu_bias_fwd_kernel(
        gate_ptr,
        up_ptr,
        gate_bias_ptr,
        up_bias_ptr,
        eids_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_gb,
        stride_ub,
        alpha,
        limit,
        HAS_BIAS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        width_i64 = tl.cast(width, tl.int64)
        sg = tl.cast(stride_gate, tl.int64)
        su = tl.cast(stride_up, tl.int64)
        sgb = tl.cast(stride_gb, tl.int64)
        sub = tl.cast(stride_ub, tl.int64)

        for r in tl.static_range(ROWS):
            row = row0 + r
            row_valid = row < n_rows_i64
            mask = col_mask & row_valid
            gate = tl.load(gate_ptr + row * sg + cols_i64, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(up_ptr + row * su + cols_i64, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                eid = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
                gb = tl.load(gate_bias_ptr + eid * sgb + cols_i64, mask=mask, other=0.0).to(tl.float32)
                ub = tl.load(up_bias_ptr + eid * sub + cols_i64, mask=mask, other=0.0).to(tl.float32)
                gate = gate + gb
                up = up + ub
                if CAST_BF16:
                    gate = gate.to(tl.bfloat16).to(tl.float32)
                    up = up.to(tl.bfloat16).to(tl.float32)
            gate_c = tl.minimum(gate, limit)
            up_c = tl.minimum(tl.maximum(up, -limit), limit)
            out = (up_c + 1.0) * (gate_c * tl.sigmoid(gate_c * alpha))
            tl.store(out_ptr + row * width_i64 + cols_i64, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _gptoss_glu_bias_bwd_kernel(
        gate_ptr,
        up_ptr,
        gate_bias_ptr,
        up_bias_ptr,
        eids_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_gb,
        stride_ub,
        stride_dgate,
        stride_dup,
        alpha,
        limit,
        HAS_BIAS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        width_i64 = tl.cast(width, tl.int64)
        sg = tl.cast(stride_gate, tl.int64)
        su = tl.cast(stride_up, tl.int64)
        sgb = tl.cast(stride_gb, tl.int64)
        sub = tl.cast(stride_ub, tl.int64)
        sdg = tl.cast(stride_dgate, tl.int64)
        sdu = tl.cast(stride_dup, tl.int64)

        for r in tl.static_range(ROWS):
            row = row0 + r
            row_valid = row < n_rows_i64
            mask = col_mask & row_valid
            gate = tl.load(gate_ptr + row * sg + cols_i64, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(up_ptr + row * su + cols_i64, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                eid = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
                gb = tl.load(gate_bias_ptr + eid * sgb + cols_i64, mask=mask, other=0.0).to(tl.float32)
                ub = tl.load(up_bias_ptr + eid * sub + cols_i64, mask=mask, other=0.0).to(tl.float32)
                gate = gate + gb
                up = up + ub
                if CAST_BF16:
                    gate = gate.to(tl.bfloat16).to(tl.float32)
                    up = up.to(tl.bfloat16).to(tl.float32)
            dout = tl.load(dout_ptr + row * width_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
            gate_c = tl.minimum(gate, limit)
            up_c = tl.minimum(tl.maximum(up, -limit), limit)
            s = tl.sigmoid(gate_c * alpha)
            glu = gate_c * s
            dglu = s + gate_c * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * (up_c + 1.0) * dglu * gate_in
            dup = dout * glu * up_in
            tl.store(dgate_ptr + row * sdg + cols_i64, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
            tl.store(dup_ptr + row * sdu + cols_i64, dup.to(dup_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_splits"])
    def _gptoss_glu_bias_bwd_fused_dbias_kernel(
        gate_ptr,
        up_ptr,
        gate_bias_ptr,
        up_bias_ptr,
        offs_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        dgb_out_ptr,
        dub_out_ptr,
        n_rows,
        num_experts,
        width,
        stride_gate,
        stride_up,
        stride_gb,
        stride_ub,
        stride_dgate,
        stride_dup,
        stride_dgb_out,
        stride_dub_out,
        alpha,
        limit,
        num_splits,
        WRITE_DGB: tl.constexpr,
        WRITE_DUB: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Clamped SwiGLU backward fused with deterministic split-segment bias gradient accumulation. Loads each
        expert's bias once per CTA and accumulates rounded ``dgate``/``dup`` in registers, eliminating the second
        ``_segmented_sum_kernel`` pass over HBM."""
        e = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_s = tl.program_id(2)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < width
        cols_i64 = cols.to(tl.int64)
        e_i64 = e.to(tl.int64)
        width_i64 = tl.cast(width, tl.int64)
        sg = tl.cast(stride_gate, tl.int64)
        su = tl.cast(stride_up, tl.int64)
        sgb = tl.cast(stride_gb, tl.int64)
        sub = tl.cast(stride_ub, tl.int64)
        sdg = tl.cast(stride_dgate, tl.int64)
        sdu = tl.cast(stride_dup, tl.int64)
        sdgbo = tl.cast(stride_dgb_out, tl.int64)
        sdubo = tl.cast(stride_dub_out, tl.int64)

        gb = tl.load(gate_bias_ptr + e_i64 * sgb + cols_i64, mask=col_mask, other=0.0).to(tl.float32)
        ub = tl.load(up_bias_ptr + e_i64 * sub + cols_i64, mask=col_mask, other=0.0).to(tl.float32)

        acc_gb = tl.zeros((BLOCK_W,), dtype=tl.float32)
        acc_ub = tl.zeros((BLOCK_W,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            gate = (
                tl.load(gate_ptr + row * sg + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                + gb
            )
            up = (
                tl.load(up_ptr + row * su + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                + ub
            )
            if CAST_BF16:
                gate = gate.to(tl.bfloat16).to(tl.float32)
                up = up.to(tl.bfloat16).to(tl.float32)
            dout = tl.load(
                dout_ptr + row * width_i64 + cols_i64, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            gate_c = tl.minimum(gate, limit)
            up_c = tl.minimum(tl.maximum(up, -limit), limit)
            s = tl.sigmoid(gate_c * alpha)
            glu = gate_c * s
            dglu = s + gate_c * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(gate <= limit, 1.0, 0.0)
            dgate_out = (dout * (up_c + 1.0) * dglu * gate_in).to(dgate_ptr.dtype.element_ty)
            dup_out = (dout * glu * up_in).to(dup_ptr.dtype.element_ty)
            tl.store(dgate_ptr + row * sdg + cols_i64, dgate_out, mask=col_mask)
            tl.store(dup_ptr + row * sdu + cols_i64, dup_out, mask=col_mask)
            if WRITE_DGB:
                acc_gb += dgate_out.to(tl.float32)
            if WRITE_DUB:
                acc_ub += dup_out.to(tl.float32)

        out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
        if WRITE_DGB:
            tl.store(
                dgb_out_ptr + out_row * sdgbo + cols_i64,
                acc_gb.to(dgb_out_ptr.dtype.element_ty),
                mask=col_mask,
            )
        if WRITE_DUB:
            tl.store(
                dub_out_ptr + out_row * sdubo + cols_i64,
                acc_ub.to(dub_out_ptr.dtype.element_ty),
                mask=col_mask,
            )

    @triton.jit(do_not_specialize=["n_src"])
    def _gather_reduce_with_bias_kernel(
        src_ptr,
        bias_ptr,
        eids_ptr,
        weight_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        wire_hidden,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Weighted unpermute fused with ``down_proj_bias`` add and zero-copy ``hidden -> wire_hidden`` tail zeroing."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        wire_mask = cols < wire_hidden
        in_hidden = cols < hidden
        cols_i64 = cols.to(tl.int64)
        n_src_i64 = tl.cast(n_src, tl.int64)
        hidden_i64 = tl.cast(hidden, tl.int64)
        wire_i64 = tl.cast(wire_hidden, tl.int64)

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            valid = src_row < n_src_i64
            load_mask = in_hidden & valid
            vals = tl.load(src_ptr + src_row * hidden_i64 + cols_i64, mask=load_mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
                b = tl.load(bias_ptr + eid * hidden_i64 + cols_i64, mask=load_mask, other=0.0).to(tl.float32)
                vals = vals + b
                if CAST_BF16:
                    vals = vals.to(tl.bfloat16).to(tl.float32)
            if HAS_WEIGHT:
                w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
                vals = vals * w
            acc += tl.where(load_mask, vals, 0.0)

        out_vals = tl.where(in_hidden, acc, 0.0)
        tl.store(out_ptr + row * wire_i64 + cols_i64, out_vals.to(out_ptr.dtype.element_ty), mask=wire_mask)

    @triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
    def _weighted_unpermute_bias_bwd_kernel(
        grad_out_ptr,
        expert_out_ptr,
        bias_ptr,
        eids_ptr,
        weight_ptr,
        token_idx_ptr,
        grad_expert_ptr,
        grad_weight_ptr,
        hidden,
        grad_out_stride,
        weight_grad,
        HAS_BIAS: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        token = tl.load(token_idx_ptr + row).to(tl.int64)
        weight = tl.load(weight_ptr + row).to(tl.float32)
        hidden_i64 = tl.cast(hidden, tl.int64)
        go_stride_i64 = tl.cast(grad_out_stride, tl.int64)
        eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else tl.cast(0, tl.int64)

        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            cols_i64 = cols.to(tl.int64)
            grad = tl.load(grad_out_ptr + token * go_stride_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                grad_expert_ptr + row * hidden_i64 + cols_i64,
                (grad * weight).to(grad_expert_ptr.dtype.element_ty),
                mask=mask,
            )
            if weight_grad != 0:
                y = tl.load(expert_out_ptr + row * hidden_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(bias_ptr + eid * hidden_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
                    y = y + b
                    if CAST_BF16:
                        y = y.to(tl.bfloat16).to(tl.float32)
                dot += grad * y
        if weight_grad != 0:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))

    @triton.jit(do_not_specialize=["grad_out_stride", "num_splits"])
    def _weighted_unpermute_bias_bwd_fused_dbias_kernel(
        grad_out_ptr,
        expert_out_ptr,
        bias_ptr,
        offs_ptr,
        weight_ptr,
        token_idx_ptr,
        grad_expert_ptr,
        grad_weight_ptr,
        dbias_out_ptr,
        num_experts,
        hidden,
        grad_out_stride,
        num_splits,
        WEIGHT_GRAD: tl.constexpr,
        CAST_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Weighted unpermute backward fused with deterministic split-segment ``down_proj_bias`` gradient
        accumulation. Loads each expert's bias once per CTA and accumulates ``grad_expert`` in registers,
        eliminating the second ``_segmented_sum_kernel`` HBM pass."""
        e = tl.program_id(0)
        pid_s = tl.program_id(1)

        seg_start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        seg_end = tl.load(offs_ptr + e)
        seg_len = seg_end - seg_start
        chunk = tl.cdiv(seg_len, num_splits)
        my_start = seg_start + pid_s * chunk
        my_end = tl.minimum(seg_end, my_start + chunk)
        my_count = tl.maximum(my_end - my_start, 0)

        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        cols_i64 = cols.to(tl.int64)
        e_i64 = e.to(tl.int64)
        hidden_i64 = tl.cast(hidden, tl.int64)
        go_stride_i64 = tl.cast(grad_out_stride, tl.int64)

        if WEIGHT_GRAD:
            b = tl.load(bias_ptr + e_i64 * hidden_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)

        acc_db = tl.zeros((BLOCK_H,), dtype=tl.float32)
        my_start_i64 = tl.cast(my_start, tl.int64)
        for step in range(0, my_count):
            row = my_start_i64 + step
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            w = tl.load(weight_ptr + row).to(tl.float32)
            grad = tl.load(grad_out_ptr + token * go_stride_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
            grad_exp_out = (grad * w).to(grad_expert_ptr.dtype.element_ty)
            tl.store(grad_expert_ptr + row * hidden_i64 + cols_i64, grad_exp_out, mask=mask)
            acc_db += grad_exp_out.to(tl.float32)
            if WEIGHT_GRAD:
                y = (
                    tl.load(
                        expert_out_ptr + row * hidden_i64 + cols_i64,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    + b
                )
                if CAST_BF16:
                    y = y.to(tl.bfloat16).to(tl.float32)
                tl.store(grad_weight_ptr + row, tl.sum(grad * y, axis=0))

        out_row = pid_s.to(tl.int64) * tl.cast(num_experts, tl.int64) + e_i64
        tl.store(
            dbias_out_ptr + out_row * hidden_i64 + cols_i64,
            acc_db.to(dbias_out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["n_rows", "src_stride"])
    def _pad_last_dim_zero_kernel(
        src_ptr,
        out_ptr,
        n_rows,
        hidden,
        padded_hidden,
        src_stride,
        BLOCK_H: tl.constexpr,
    ):
        """Copy ``src[..., :hidden]`` into ``out[..., :padded_hidden]`` with zero-filled tail in one pass."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        out_mask = cols < padded_hidden
        in_mask = cols < hidden
        cols_i64 = cols.to(tl.int64)
        vals = tl.load(src_ptr + row * tl.cast(src_stride, tl.int64) + cols_i64, mask=in_mask, other=0.0)
        tl.store(out_ptr + row * tl.cast(padded_hidden, tl.int64) + cols_i64, vals, mask=out_mask)

    @triton.jit(do_not_specialize=["src_stride"])
    def _gather_permute_slice_kernel(
        src_ptr,
        token_idx_ptr,
        out_ptr,
        hidden,
        src_stride,
        BLOCK_H: tl.constexpr,
    ):
        """Gather ``out[j, :hidden] = src[token_idx[j], :hidden]`` reading a wire-padded source row in place."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        cols_i64 = cols.to(tl.int64)
        src_row = tl.load(token_idx_ptr + row).to(tl.int64)
        vals = tl.load(src_ptr + src_row * tl.cast(src_stride, tl.int64) + cols_i64, mask=mask, other=0.0)
        tl.store(out_ptr + row * tl.cast(hidden, tl.int64) + cols_i64, vals, mask=mask)


def segmented_sum_by_offs(
    src: torch.Tensor, offs: torch.Tensor, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Deterministic zero-onehot segmented sum of ``src [N_sorted, W]`` over expert ranges defined by int32 cumulative
    ``offs [E]``. Empty segments emit exact ``0.0``."""
    num_experts = offs.shape[0]
    width = src.shape[-1]
    dtype = src.dtype if out_dtype is None else out_dtype
    if num_experts == 0:
        return torch.empty((0, width), device=src.device, dtype=dtype)
    n_rows = src.shape[0]
    if n_rows == 0:
        return torch.zeros((num_experts, width), device=src.device, dtype=dtype)

    if triton is None or not src.is_cuda:
        offs_list = offs.tolist()
        out = torch.zeros((num_experts, width), device=src.device, dtype=torch.float32)
        start = 0
        for e, end in enumerate(offs_list):
            if end > start:
                out[e] = src[start:end].float().sum(dim=0)
            start = end
        return out.to(dtype)

    if src.stride(-1) != 1:
        src = src.contiguous()
    offs_i32 = (
        offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(dtype=torch.int32).contiguous()
    )
    num_splits = _seg_num_splits(n_rows, num_experts)
    grid = (num_experts, triton.cdiv(width, _SEG_BLOCK_W), num_splits)
    if num_splits == 1:
        out = torch.empty((num_experts, width), device=src.device, dtype=dtype)
        _segmented_sum_kernel[grid](
            src,
            offs_i32,
            out,
            n_rows,
            num_experts,
            width,
            src.stride(0),
            1,
            BLOCK_W=_SEG_BLOCK_W,
            num_warps=_SEG_NUM_WARPS,
        )
        return out
    partial = torch.empty((num_splits, num_experts, width), device=src.device, dtype=torch.float32)
    _segmented_sum_kernel[grid](
        src,
        offs_i32,
        partial,
        n_rows,
        num_experts,
        width,
        src.stride(0),
        num_splits,
        BLOCK_W=_SEG_BLOCK_W,
        num_warps=_SEG_NUM_WARPS,
    )
    return partial.sum(dim=0).to(dtype)


def _gptoss_glu_bias_eager(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    eids: torch.Tensor,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    if gate_bias is not None:
        gate = gate + gate_bias.index_select(0, eids)
    if up_bias is not None:
        up = up + up_bias.index_select(0, eids)
    gate_c = gate.float().clamp(max=limit)
    up_c = up.float().clamp(min=-limit, max=limit)
    return ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gate.dtype)


class GptOssFusedGluBiasPacked(torch.autograd.Function):
    """Bias-fused GptOss clamped SwiGLU on packed ``gate_up [N, 2M]`` + ``gate_up_bias [E, 2M]`` with deterministic
    zero-onehot segmented ``d_bias``."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        gate_up_bias: torch.Tensor | None,
        eids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        if gate_up.stride(-1) != 1:
            gate_up = gate_up.contiguous()
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        has_bias = gate_up_bias is not None
        bias_contig = gate_up_bias.contiguous() if has_bias else None
        eids_contig = eids.contiguous()
        offs_contig = offs.contiguous()
        cast_bf16 = gate_up.dtype == torch.bfloat16 and (not has_bias or bias_contig.dtype == torch.bfloat16)

        ctx.alpha = float(alpha)
        ctx.limit = float(limit)
        ctx.has_bias = has_bias
        ctx.cast_bf16 = cast_bf16
        ctx.bias_grad = has_bias and ctx.needs_input_grad[1]
        ctx.bias_dtype = bias_contig.dtype if has_bias else gate_up.dtype
        ctx.save_for_backward(gate_up, bias_contig if has_bias else None, eids_contig, offs_contig)

        if n_rows == 0:
            return gate_up.new_empty((0, width))

        if triton is None or not gate_up.is_cuda:
            gate = gate_up[:, :width]
            up = gate_up[:, width:]
            gb = bias_contig[:, :width] if has_bias else None
            ub = bias_contig[:, width:] if has_bias else None
            return _gptoss_glu_bias_eager(gate, up, gb, ub, eids_contig, ctx.alpha, ctx.limit)

        out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
        grid, tile = _glu_tile(n_rows, width)
        gb_ptr = bias_contig[:, :width] if has_bias else gate_up
        ub_ptr = bias_contig[:, width:] if has_bias else gate_up
        _gptoss_glu_bias_fwd_kernel[grid](
            gate_up[:, :width],
            gate_up[:, width:],
            gb_ptr,
            ub_ptr,
            eids_contig,
            out,
            n_rows,
            width,
            gate_up.stride(0),
            gate_up.stride(0),
            bias_contig.stride(0) if has_bias else 0,
            bias_contig.stride(0) if has_bias else 0,
            ctx.alpha,
            ctx.limit,
            HAS_BIAS=has_bias,
            CAST_BF16=cast_bf16,
            **tile,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, bias, eids, offs = ctx.saved_tensors
        n_rows, two_m = gate_up.shape
        width = two_m // 2

        if n_rows == 0:
            d_gate_up = gate_up.new_empty((0, two_m))
            d_bias = (
                torch.zeros((offs.shape[0], two_m), device=gate_up.device, dtype=ctx.bias_dtype)
                if ctx.bias_grad
                else None
            )
            return d_gate_up, d_bias, None, None, None, None

        grad_out = grad_out.contiguous().view(n_rows, width)

        if triton is None or not gate_up.is_cuda:
            gate = gate_up[:, :width].float()
            up = gate_up[:, width:].float()
            if ctx.has_bias:
                gate = gate + bias[:, :width].index_select(0, eids).float()
                up = up + bias[:, width:].index_select(0, eids).float()
                if ctx.cast_bf16:
                    gate = gate.bfloat16().float()
                    up = up.bfloat16().float()
            dout = grad_out.float()
            gate_c = gate.clamp(max=ctx.limit)
            up_c = up.clamp(min=-ctx.limit, max=ctx.limit)
            s = torch.sigmoid(gate_c * ctx.alpha)
            glu = gate_c * s
            dglu = s + gate_c * ctx.alpha * s * (1.0 - s)
            dgate = dout * (up_c + 1.0) * dglu * (gate <= ctx.limit).to(dout.dtype)
            dup = dout * glu * ((up >= -ctx.limit) & (up <= ctx.limit)).to(dout.dtype)
            d_gate_up = torch.cat((dgate, dup), dim=-1).to(gate_up.dtype)
            d_bias = segmented_sum_by_offs(d_gate_up, offs, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
            return d_gate_up, d_bias, None, None, None, None

        d_gate_up = torch.empty((n_rows, two_m), device=gate_up.device, dtype=gate_up.dtype)
        if ctx.bias_grad:
            num_experts = offs.shape[0]
            offs_i32 = (
                offs
                if (offs.dtype == torch.int32 and offs.is_contiguous())
                else offs.to(dtype=torch.int32).contiguous()
            )
            num_splits = _seg_num_splits(n_rows, num_experts)
            grid = (num_experts, triton.cdiv(width, _SEG_BLOCK_W), num_splits)
            if num_splits == 1:
                d_bias = torch.empty((num_experts, two_m), device=gate_up.device, dtype=ctx.bias_dtype)
                dgb_out, dub_out = d_bias[:, :width], d_bias[:, width:]
                out_stride = d_bias.stride(0)
            else:
                partial = torch.empty((num_splits, num_experts, two_m), device=gate_up.device, dtype=torch.float32)
                partial_2d = partial.view(num_splits * num_experts, two_m)
                dgb_out, dub_out = partial_2d[:, :width], partial_2d[:, width:]
                out_stride = partial_2d.stride(0)
            _gptoss_glu_bias_bwd_fused_dbias_kernel[grid](
                gate_up[:, :width],
                gate_up[:, width:],
                bias[:, :width],
                bias[:, width:],
                offs_i32,
                grad_out,
                d_gate_up[:, :width],
                d_gate_up[:, width:],
                dgb_out,
                dub_out,
                n_rows,
                num_experts,
                width,
                gate_up.stride(0),
                gate_up.stride(0),
                bias.stride(0),
                bias.stride(0),
                d_gate_up.stride(0),
                d_gate_up.stride(0),
                out_stride,
                out_stride,
                ctx.alpha,
                ctx.limit,
                num_splits,
                WRITE_DGB=True,
                WRITE_DUB=True,
                CAST_BF16=ctx.cast_bf16,
                BLOCK_W=_SEG_BLOCK_W,
                num_warps=_SEG_NUM_WARPS,
            )
            if num_splits > 1:
                d_bias = partial.sum(dim=0).to(ctx.bias_dtype)
            return d_gate_up, d_bias, None, None, None, None

        grid, tile = _glu_tile(n_rows, width)
        gb_ptr = bias[:, :width] if ctx.has_bias else gate_up
        ub_ptr = bias[:, width:] if ctx.has_bias else gate_up
        _gptoss_glu_bias_bwd_kernel[grid](
            gate_up[:, :width],
            gate_up[:, width:],
            gb_ptr,
            ub_ptr,
            eids,
            grad_out,
            d_gate_up[:, :width],
            d_gate_up[:, width:],
            n_rows,
            width,
            gate_up.stride(0),
            gate_up.stride(0),
            bias.stride(0) if ctx.has_bias else 0,
            bias.stride(0) if ctx.has_bias else 0,
            d_gate_up.stride(0),
            d_gate_up.stride(0),
            ctx.alpha,
            ctx.limit,
            HAS_BIAS=ctx.has_bias,
            CAST_BF16=ctx.cast_bf16,
            **tile,
        )
        return d_gate_up, None, None, None, None, None


class GptOssFusedGluBiasSplit(torch.autograd.Function):
    """Bias-fused GptOss clamped SwiGLU on separate ``gate [N, M]`` / ``up [N, M]`` (for ETP and expert-LoRA)."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        eids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        if up.stride(-1) != 1:
            up = up.contiguous()
        n_rows, width = gate.shape
        has_bias = gate_bias is not None and up_bias is not None
        gb = gate_bias.contiguous() if has_bias else None
        ub = up_bias.contiguous() if has_bias else None
        eids_contig = eids.contiguous()
        offs_contig = offs.contiguous()
        cast_bf16 = gate.dtype == torch.bfloat16 and (
            not has_bias or (gb.dtype == torch.bfloat16 and ub.dtype == torch.bfloat16)
        )

        ctx.alpha = float(alpha)
        ctx.limit = float(limit)
        ctx.has_bias = has_bias
        ctx.cast_bf16 = cast_bf16
        ctx.gb_grad = has_bias and ctx.needs_input_grad[2]
        ctx.ub_grad = has_bias and ctx.needs_input_grad[3]
        ctx.gb_dtype = gb.dtype if has_bias else gate.dtype
        ctx.ub_dtype = ub.dtype if has_bias else up.dtype
        ctx.save_for_backward(gate, up, gb, ub, eids_contig, offs_contig)

        if n_rows == 0:
            return gate.new_empty((0, width))

        if triton is None or not gate.is_cuda:
            return _gptoss_glu_bias_eager(gate, up, gb, ub, eids_contig, ctx.alpha, ctx.limit)

        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        grid, tile = _glu_tile(n_rows, width)
        _gptoss_glu_bias_fwd_kernel[grid](
            gate,
            up,
            gb if has_bias else gate,
            ub if has_bias else up,
            eids_contig,
            out,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            gb.stride(0) if has_bias else 0,
            ub.stride(0) if has_bias else 0,
            ctx.alpha,
            ctx.limit,
            HAS_BIAS=has_bias,
            CAST_BF16=cast_bf16,
            **tile,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, gb, ub, eids, offs = ctx.saved_tensors
        n_rows, width = gate.shape

        if n_rows == 0:
            dgate = gate.new_empty((0, width))
            dup = up.new_empty((0, width))
            dgb = torch.zeros((offs.shape[0], width), device=gate.device, dtype=ctx.gb_dtype) if ctx.gb_grad else None
            dub = torch.zeros((offs.shape[0], width), device=up.device, dtype=ctx.ub_dtype) if ctx.ub_grad else None
            return dgate, dup, dgb, dub, None, None, None, None

        grad_out = grad_out.contiguous().view(n_rows, width)

        if triton is None or not gate.is_cuda:
            g_f = gate.float()
            u_f = up.float()
            if ctx.has_bias:
                g_f = g_f + gb.index_select(0, eids).float()
                u_f = u_f + ub.index_select(0, eids).float()
                if ctx.cast_bf16:
                    g_f = g_f.bfloat16().float()
                    u_f = u_f.bfloat16().float()
            dout = grad_out.float()
            gate_c = g_f.clamp(max=ctx.limit)
            up_c = u_f.clamp(min=-ctx.limit, max=ctx.limit)
            s = torch.sigmoid(gate_c * ctx.alpha)
            glu = gate_c * s
            dglu = s + gate_c * ctx.alpha * s * (1.0 - s)
            dgate = (dout * (up_c + 1.0) * dglu * (g_f <= ctx.limit).to(dout.dtype)).to(gate.dtype)
            dup = (dout * glu * ((u_f >= -ctx.limit) & (u_f <= ctx.limit)).to(dout.dtype)).to(up.dtype)
            dgb = segmented_sum_by_offs(dgate, offs, out_dtype=ctx.gb_dtype) if ctx.gb_grad else None
            dub = segmented_sum_by_offs(dup, offs, out_dtype=ctx.ub_dtype) if ctx.ub_grad else None
            return dgate, dup, dgb, dub, None, None, None, None

        dgate = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        dup = torch.empty((n_rows, width), device=up.device, dtype=up.dtype)
        if ctx.has_bias and (ctx.gb_grad or ctx.ub_grad):
            num_experts = offs.shape[0]
            offs_i32 = (
                offs
                if (offs.dtype == torch.int32 and offs.is_contiguous())
                else offs.to(dtype=torch.int32).contiguous()
            )
            num_splits = _seg_num_splits(n_rows, num_experts)
            grid = (num_experts, triton.cdiv(width, _SEG_BLOCK_W), num_splits)
            if num_splits == 1:
                dgb = (
                    torch.empty((num_experts, width), device=gate.device, dtype=ctx.gb_dtype) if ctx.gb_grad else None
                )
                dub = torch.empty((num_experts, width), device=up.device, dtype=ctx.ub_dtype) if ctx.ub_grad else None
                dgb_out = dgb if dgb is not None else dgate
                dub_out = dub if dub is not None else dup
                stride_dgb_out = dgb.stride(0) if dgb is not None else width
                stride_dub_out = dub.stride(0) if dub is not None else width
            else:
                partial_gb = (
                    torch.empty((num_splits, num_experts, width), device=gate.device, dtype=torch.float32)
                    if ctx.gb_grad
                    else None
                )
                partial_ub = (
                    torch.empty((num_splits, num_experts, width), device=up.device, dtype=torch.float32)
                    if ctx.ub_grad
                    else None
                )
                dgb_out = partial_gb.view(num_splits * num_experts, width) if partial_gb is not None else dgate
                dub_out = partial_ub.view(num_splits * num_experts, width) if partial_ub is not None else dup
                stride_dgb_out = width
                stride_dub_out = width
            _gptoss_glu_bias_bwd_fused_dbias_kernel[grid](
                gate,
                up,
                gb,
                ub,
                offs_i32,
                grad_out,
                dgate,
                dup,
                dgb_out,
                dub_out,
                n_rows,
                num_experts,
                width,
                gate.stride(0),
                up.stride(0),
                gb.stride(0),
                ub.stride(0),
                dgate.stride(0),
                dup.stride(0),
                stride_dgb_out,
                stride_dub_out,
                ctx.alpha,
                ctx.limit,
                num_splits,
                WRITE_DGB=ctx.gb_grad,
                WRITE_DUB=ctx.ub_grad,
                CAST_BF16=ctx.cast_bf16,
                BLOCK_W=_SEG_BLOCK_W,
                num_warps=_SEG_NUM_WARPS,
            )
            if num_splits > 1:
                dgb = partial_gb.sum(dim=0).to(ctx.gb_dtype) if partial_gb is not None else None
                dub = partial_ub.sum(dim=0).to(ctx.ub_dtype) if partial_ub is not None else None
            return dgate, dup, dgb, dub, None, None, None, None

        grid, tile = _glu_tile(n_rows, width)
        _gptoss_glu_bias_bwd_kernel[grid](
            gate,
            up,
            gb if ctx.has_bias else gate,
            ub if ctx.has_bias else up,
            eids,
            grad_out,
            dgate,
            dup,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            gb.stride(0) if ctx.has_bias else 0,
            ub.stride(0) if ctx.has_bias else 0,
            dgate.stride(0),
            dup.stride(0),
            ctx.alpha,
            ctx.limit,
            HAS_BIAS=ctx.has_bias,
            CAST_BF16=ctx.cast_bf16,
            **tile,
        )
        return dgate, dup, None, None, None, None, None, None


class GptOssGatherPermute(torch.autograd.Function):
    """Gather ``tokens[:, :hidden][sorted_token_idx]`` reading a wire-padded ``[N_recv, wire_hidden]`` buffer in place,
    and reducing its backward directly into a zero-tail-padded ``[N_recv, wire_hidden]`` gradient."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        hidden: int,
    ) -> torch.Tensor:
        wire_hidden = tokens.shape[-1]
        n_sorted = sorted_token_idx.shape[0]
        ctx.hidden = hidden
        ctx.wire_hidden = wire_hidden
        ctx.save_for_backward(inv_map.contiguous())
        if n_sorted == 0:
            return tokens.new_empty((0, hidden))
        if triton is None or not tokens.is_cuda or wire_hidden == hidden:
            src = tokens[:, :hidden] if wire_hidden != hidden else tokens
            return src.index_select(0, sorted_token_idx)
        if tokens.stride(-1) != 1:
            tokens = tokens.contiguous()
        out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
        grid = (n_sorted, triton.cdiv(hidden, _BLOCK_H))
        _gather_permute_slice_kernel[grid](
            tokens,
            sorted_token_idx.contiguous(),
            out,
            hidden,
            tokens.stride(0),
            BLOCK_H=_BLOCK_H,
            num_warps=_PERM_NUM_WARPS,
        )
        return out

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_map,) = ctx.saved_tensors
        n_out, top_k = inv_map.shape
        hidden = ctx.hidden
        wire_hidden = ctx.wire_hidden
        if n_out == 0:
            return grad_sorted.new_empty((0, wire_hidden)), None, None, None
        if triton is None or not grad_sorted.is_cuda:
            pad_row = grad_sorted.new_zeros(1, hidden)
            reduced = torch.cat([grad_sorted, pad_row], 0)[inv_map].sum(dim=1)
            if wire_hidden == hidden:
                return reduced, None, None, None
            out = grad_sorted.new_zeros((n_out, wire_hidden))
            out[:, :hidden] = reduced
            return out, None, None, None
        grad_sorted = grad_sorted.contiguous()
        out = torch.empty((n_out, wire_hidden), device=grad_sorted.device, dtype=grad_sorted.dtype)
        grid = (n_out, triton.cdiv(wire_hidden, _BLOCK_H))
        _gather_reduce_with_bias_kernel[grid](
            grad_sorted,
            grad_sorted,
            inv_map,
            grad_sorted,
            inv_map,
            out,
            grad_sorted.shape[0],
            hidden,
            wire_hidden,
            TOP_K=top_k,
            HAS_WEIGHT=False,
            HAS_BIAS=False,
            CAST_BF16=False,
            BLOCK_H=_BLOCK_H,
            num_warps=_PERM_NUM_WARPS,
        )
        return out, None, None, None


class GptOssWeightedUnpermuteBias(torch.autograd.Function):
    """Weighted unpermute fused with optional ``down_proj_bias``, zero-copy ``hidden -> wire_hidden`` output padding,
    and deterministic zero-onehot segmented ``d_down_bias``."""

    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        down_bias: torch.Tensor | None,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        offs: torch.Tensor,
        inv_map: torch.Tensor,
        wire_hidden: int,
    ) -> torch.Tensor:
        expert_out = expert_out.contiguous()
        weights = weights.contiguous()
        eids = sorted_expert_ids.contiguous()
        offs_contig = offs.contiguous()
        inv_map_contig = inv_map.contiguous()
        has_bias = down_bias is not None
        bias_contig = down_bias.contiguous() if has_bias else None
        cast_bf16 = expert_out.dtype == torch.bfloat16 and (not has_bias or bias_contig.dtype == torch.bfloat16)

        n_out, top_k = inv_map_contig.shape
        hidden = expert_out.shape[-1]

        ctx.weight_grad = ctx.needs_input_grad[2]
        ctx.bias_grad = has_bias and ctx.needs_input_grad[1]
        ctx.has_bias = has_bias
        ctx.cast_bf16 = cast_bf16
        ctx.hidden = hidden
        ctx.bias_dtype = bias_contig.dtype if has_bias else expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            bias_contig if (has_bias and ctx.weight_grad) else None,
            weights,
            sorted_token_idx.contiguous(),
            eids,
            offs_contig,
        )

        if n_out == 0:
            return expert_out.new_empty((0, wire_hidden))

        if triton is None or not expert_out.is_cuda:
            y = expert_out
            if has_bias:
                y_f = y.float() + bias_contig.index_select(0, eids).float()
                y = y_f.bfloat16() if cast_bf16 else y_f.to(expert_out.dtype)
            weighted = y.float() * weights.unsqueeze(-1).float()
            pad_row = weighted.new_zeros(1, hidden)
            reduced = torch.cat([weighted, pad_row], 0)[inv_map_contig].sum(dim=1).to(expert_out.dtype)
            if wire_hidden == hidden:
                return reduced
            out = expert_out.new_zeros((n_out, wire_hidden))
            out[:, :hidden] = reduced
            return out

        out = torch.empty((n_out, wire_hidden), device=expert_out.device, dtype=expert_out.dtype)
        grid = (n_out, triton.cdiv(wire_hidden, _BLOCK_H))
        _gather_reduce_with_bias_kernel[grid](
            expert_out,
            bias_contig if has_bias else expert_out,
            eids,
            weights,
            inv_map_contig,
            out,
            expert_out.shape[0],
            hidden,
            wire_hidden,
            TOP_K=top_k,
            HAS_WEIGHT=True,
            HAS_BIAS=has_bias,
            CAST_BF16=cast_bf16,
            BLOCK_H=_BLOCK_H,
            num_warps=_PERM_NUM_WARPS,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        expert_out, bias, weights, sorted_token_idx, eids, offs = ctx.saved_tensors
        n_sorted = sorted_token_idx.shape[0]
        hidden = ctx.hidden

        if n_sorted == 0:
            grad_expert = grad_out.new_empty((0, hidden))
            grad_bias = (
                torch.zeros((offs.shape[0], hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                if ctx.bias_grad
                else None
            )
            grad_weights = weights.new_empty((0,)) if ctx.weight_grad else None
            return grad_expert, grad_bias, grad_weights, None, None, None, None, None

        if triton is None or not grad_out.is_cuda:
            go_slice = grad_out[:, :hidden]
            gathered = go_slice.index_select(0, sorted_token_idx)
            grad_expert = (gathered.float() * weights.unsqueeze(-1).float()).to(grad_out.dtype)
            grad_bias = segmented_sum_by_offs(grad_expert, offs, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
            if not ctx.weight_grad:
                return grad_expert, grad_bias, None, None, None, None, None, None
            y = expert_out.float()
            if ctx.has_bias:
                y = y + bias.index_select(0, eids).float()
                if ctx.cast_bf16:
                    y = y.bfloat16().float()
            grad_weights = (gathered.float() * y).sum(dim=-1).to(weights.dtype)
            return grad_expert, grad_bias, grad_weights, None, None, None, None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if ctx.bias_grad and hidden <= _FUSED_UNPERM_DBIAS_MAX_HIDDEN:
            num_experts = offs.shape[0]
            offs_i32 = (
                offs
                if (offs.dtype == torch.int32 and offs.is_contiguous())
                else offs.to(dtype=torch.int32).contiguous()
            )
            num_splits = _seg_num_splits(n_sorted, num_experts)
            block_h = max(128, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 2048 else 4
            if num_splits == 1:
                grad_bias = torch.empty((num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                dbias_out = grad_bias
            else:
                partial = torch.empty((num_splits, num_experts, hidden), device=grad_out.device, dtype=torch.float32)
                dbias_out = partial
            _weighted_unpermute_bias_bwd_fused_dbias_kernel[(num_experts, num_splits)](
                grad_out,
                expert_out if ctx.weight_grad else grad_expert,
                bias if (ctx.has_bias and ctx.weight_grad) else grad_expert,
                offs_i32,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                dbias_out,
                num_experts,
                hidden,
                grad_out.stride(0),
                num_splits,
                WEIGHT_GRAD=ctx.weight_grad,
                CAST_BF16=ctx.cast_bf16,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
            if num_splits > 1:
                grad_bias = partial.sum(dim=0).to(ctx.bias_dtype)
        else:
            _weighted_unpermute_bias_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out if ctx.weight_grad else grad_expert,
                bias if (ctx.has_bias and ctx.weight_grad) else grad_expert,
                eids,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                HAS_BIAS=ctx.has_bias and ctx.weight_grad,
                CAST_BF16=ctx.cast_bf16,
                BLOCK_H=_BLOCK_H,
                num_warps=_PERM_NUM_WARPS,
            )
            grad_bias = segmented_sum_by_offs(grad_expert, offs, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
        grad_w_ret = None
        if ctx.weight_grad:
            grad_w_ret = grad_weights if grad_weights.dtype == weights.dtype else grad_weights.to(weights.dtype)
        return (
            grad_expert,
            grad_bias,
            grad_w_ret,
            None,
            None,
            None,
            None,
            None,
        )


def pad_last_dim_zero(tensor: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    """Zero-pad ``tensor``'s trailing feature dim to ``padded_hidden`` in one Triton pass on CUDA (pure-torch fallback
    off CUDA). Returns ``tensor`` untouched when its trailing dim already equals ``padded_hidden``."""
    hidden = tensor.shape[-1]
    if hidden == padded_hidden:
        return tensor
    if triton is None or not tensor.is_cuda or tensor.numel() == 0:
        out = tensor.new_empty((*tensor.shape[:-1], padded_hidden))
        if tensor.numel() > 0:
            out[..., :hidden].copy_(tensor)
            out[..., hidden:].zero_()
        return out
    src_2d = tensor.reshape(-1, hidden)
    if src_2d.stride(-1) != 1:
        src_2d = src_2d.contiguous()
    n_rows = src_2d.shape[0]
    out = tensor.new_empty((*tensor.shape[:-1], padded_hidden))
    out_2d = out.view(n_rows, padded_hidden)
    grid = (n_rows, triton.cdiv(padded_hidden, _BLOCK_H))
    _pad_last_dim_zero_kernel[grid](
        src_2d,
        out_2d,
        n_rows,
        hidden,
        padded_hidden,
        src_2d.stride(0),
        BLOCK_H=_BLOCK_H,
        num_warps=_PERM_NUM_WARPS,
    )
    return out


def warm_gptoss_moe_kernels(
    num_tokens: int,
    num_experts: int,
    hidden: int,
    wire_hidden: int,
    intermediate: int,
    top_k: int,
    *,
    packed: bool,
    has_gate_up_bias: bool,
    has_down_bias: bool,
    alpha: float,
    limit: float,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
) -> None:
    """Pre-compile every GptOss fused MoE Triton kernel before the first DeepEP dispatch so no rank stalls inside
    DeepEP's collective barrier."""
    if triton is None or device.type != "cuda":
        return
    b_dtype = dtype if bias_dtype is None else bias_dtype
    rows_per_expert = max(1, (num_tokens + num_experts - 1) // max(num_experts, 1))
    rows = rows_per_expert * num_experts
    sorted_token_idx = torch.arange(rows, device=device) % max(num_tokens, 1)
    inv_map = torch.full((num_tokens, top_k), rows, dtype=torch.long, device=device)
    if num_tokens > 0 and top_k > 0:
        inv_map[:, 0] = torch.arange(num_tokens, device=device)
    eids = torch.arange(rows, device=device) // rows_per_expert
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * rows_per_expert

    tokens = torch.zeros((num_tokens, wire_hidden), device=device, dtype=dtype, requires_grad=True)
    permuted = GptOssGatherPermute.apply(tokens, sorted_token_idx, inv_map, hidden)
    torch.autograd.grad(permuted.sum(), (tokens,))

    if packed:
        gu = torch.zeros((rows, 2 * intermediate), device=device, dtype=dtype, requires_grad=True)
        gb = (
            torch.zeros((num_experts, 2 * intermediate), device=device, dtype=b_dtype, requires_grad=True)
            if has_gate_up_bias
            else None
        )
        act = GptOssFusedGluBiasPacked.apply(gu, gb, eids, offs, alpha, limit)
        inputs = [gu, gb] if gb is not None else [gu]
        torch.autograd.grad(act.sum(), inputs)
    else:
        g = torch.zeros((rows, intermediate), device=device, dtype=dtype, requires_grad=True)
        u = torch.zeros((rows, intermediate), device=device, dtype=dtype, requires_grad=True)
        gb = (
            torch.zeros((num_experts, intermediate), device=device, dtype=b_dtype, requires_grad=True)
            if has_gate_up_bias
            else None
        )
        ub = (
            torch.zeros((num_experts, intermediate), device=device, dtype=b_dtype, requires_grad=True)
            if has_gate_up_bias
            else None
        )
        act = GptOssFusedGluBiasSplit.apply(g, u, gb, ub, eids, offs, alpha, limit)
        inputs = [g, u, gb, ub] if gb is not None else [g, u]
        torch.autograd.grad(act.sum(), inputs)

    down_out = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
    db = (
        torch.zeros((num_experts, hidden), device=device, dtype=b_dtype, requires_grad=True) if has_down_bias else None
    )
    w = torch.zeros((rows,), device=device, dtype=torch.float32, requires_grad=True)
    unperm = GptOssWeightedUnpermuteBias.apply(down_out, db, w, sorted_token_idx, eids, offs, inv_map, wire_hidden)
    u_inputs = [down_out, db, w] if db is not None else [down_out, w]
    torch.autograd.grad(unperm.sum(), u_inputs)

    if wire_hidden != hidden:
        pad_last_dim_zero(torch.zeros((num_tokens, hidden), device=device, dtype=dtype), wire_hidden)

    # Also pre-compile the fp32 partial-sum variants used when n_rows > _SEG_SPLIT_THRESHOLD.
    if has_gate_up_bias:
        partial_gu = torch.empty(
            (1, num_experts, 2 * intermediate if packed else intermediate), device=device, dtype=torch.float32
        )
        if packed:
            gu_dummy = torch.zeros((rows, 2 * intermediate), device=device, dtype=dtype)
            gb_dummy = torch.zeros((num_experts, 2 * intermediate), device=device, dtype=b_dtype)
            dgu_dummy = torch.empty_like(gu_dummy)
            dout_dummy = torch.zeros((rows, intermediate), device=device, dtype=dtype)
            p2d = partial_gu.view(num_experts, 2 * intermediate)
            _gptoss_glu_bias_bwd_fused_dbias_kernel[(num_experts, triton.cdiv(intermediate, _SEG_BLOCK_W), 1)](
                gu_dummy[:, :intermediate],
                gu_dummy[:, intermediate:],
                gb_dummy[:, :intermediate],
                gb_dummy[:, intermediate:],
                offs,
                dout_dummy,
                dgu_dummy[:, :intermediate],
                dgu_dummy[:, intermediate:],
                p2d[:, :intermediate],
                p2d[:, intermediate:],
                rows,
                num_experts,
                intermediate,
                gu_dummy.stride(0),
                gu_dummy.stride(0),
                gb_dummy.stride(0),
                gb_dummy.stride(0),
                dgu_dummy.stride(0),
                dgu_dummy.stride(0),
                p2d.stride(0),
                p2d.stride(0),
                alpha,
                limit,
                1,
                WRITE_DGB=True,
                WRITE_DUB=True,
                CAST_BF16=(dtype == torch.bfloat16 and b_dtype == torch.bfloat16),
                BLOCK_W=_SEG_BLOCK_W,
                num_warps=_SEG_NUM_WARPS,
            )
        else:
            g_dummy = torch.zeros((rows, intermediate), device=device, dtype=dtype)
            gb_dummy = torch.zeros((num_experts, intermediate), device=device, dtype=b_dtype)
            dg_dummy = torch.empty_like(g_dummy)
            du_dummy = torch.empty_like(g_dummy)
            p_ub = torch.empty_like(partial_gu)
            _gptoss_glu_bias_bwd_fused_dbias_kernel[(num_experts, triton.cdiv(intermediate, _SEG_BLOCK_W), 1)](
                g_dummy,
                g_dummy,
                gb_dummy,
                gb_dummy,
                offs,
                g_dummy,
                dg_dummy,
                du_dummy,
                partial_gu.view(num_experts, intermediate),
                p_ub.view(num_experts, intermediate),
                rows,
                num_experts,
                intermediate,
                g_dummy.stride(0),
                g_dummy.stride(0),
                gb_dummy.stride(0),
                gb_dummy.stride(0),
                dg_dummy.stride(0),
                du_dummy.stride(0),
                intermediate,
                intermediate,
                alpha,
                limit,
                1,
                WRITE_DGB=True,
                WRITE_DUB=True,
                CAST_BF16=(dtype == torch.bfloat16 and b_dtype == torch.bfloat16),
                BLOCK_W=_SEG_BLOCK_W,
                num_warps=_SEG_NUM_WARPS,
            )
    if has_down_bias and hidden <= _FUSED_UNPERM_DBIAS_MAX_HIDDEN:
        block_h = max(128, triton.next_power_of_2(hidden))
        num_warps = 8 if block_h >= 2048 else 4
        go_dummy = torch.zeros((num_tokens, wire_hidden), device=device, dtype=dtype)
        eo_dummy = torch.zeros((rows, hidden), device=device, dtype=dtype)
        db_dummy = torch.zeros((num_experts, hidden), device=device, dtype=b_dtype)
        ge_dummy = torch.empty_like(eo_dummy)
        gw_dummy = torch.empty((rows,), device=device, dtype=torch.float32)
        p_db = torch.empty((1, num_experts, hidden), device=device, dtype=torch.float32)
        _weighted_unpermute_bias_bwd_fused_dbias_kernel[(num_experts, 1)](
            go_dummy,
            eo_dummy,
            db_dummy,
            offs,
            w.detach(),
            sorted_token_idx,
            ge_dummy,
            gw_dummy,
            p_db,
            num_experts,
            hidden,
            go_dummy.stride(0),
            1,
            WEIGHT_GRAD=True,
            CAST_BF16=(dtype == torch.bfloat16 and b_dtype == torch.bfloat16),
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
    if has_gate_up_bias or has_down_bias:
        for width in dict.fromkeys((2 * intermediate if packed else intermediate, hidden)):
            partial = torch.empty((1, num_experts, width), device=device, dtype=torch.float32)
            dummy = torch.zeros((rows, width), device=device, dtype=dtype)
            _segmented_sum_kernel[(num_experts, triton.cdiv(width, _SEG_BLOCK_W), 1)](
                dummy,
                offs,
                partial,
                rows,
                num_experts,
                width,
                dummy.stride(0),
                1,
                BLOCK_W=_SEG_BLOCK_W,
                num_warps=_SEG_NUM_WARPS,
            )
