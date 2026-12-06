"""Big-chunk fused linear cross-entropy for wide-vocabulary heads (e.g. ``V=201088, H=2880``).

Small fixed-ratio chunkers choose tiny chunks (32-64 tokens) when ``V >> H``, re-reading ``lm_head.weight`` and
read-modify-writing an fp32 ``dW`` buffer dozens of times per step, while stalling backward on a host sync checking
``grad_output != 1.0``. Sizing chunks from a logits memory budget processes typical SFT batches in 1-2 chunks with
in-place Triton online-softmax gradients and a zero-sync device-side backward scale.
"""

from __future__ import annotations

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# Default logits memory budget for compacted SFT training: 1600 MiB gives 4096 rows at V=201088 in bf16 (1.53 GiB),
# covering a full 4096-token step in a single GEMM triple with zero weight re-reads and zero fp32 dW buffer.
DEFAULT_CHUNK_BUDGET_BYTES = 1600 * 1024 * 1024
# Tighter budget for uncompacted CP/PP heads whose callers assert fused peak stays well below a full bf16 logits plane.
CP_HEAD_CHUNK_BUDGET_BYTES = 800 * 1024 * 1024
_CHUNK_ROW_ALIGNMENT = 256
_MAX_CHUNK_ROWS = 4096
_MAX_BLOCK_V = 8192
_MIN_BLOCK_V = 256
_SCALE_BLOCK_SIZE = 4096
_SCALE_BLOCKS_PER_PROGRAM = 32
_SCALE_NUM_WARPS = 8


def triton_linear_ce_available() -> bool:
    """Whether the Triton online-softmax cross-entropy kernel can run on CUDA."""
    return triton is not None


def big_chunk_ce_rows(
    vocab_size: int,
    dtype: torch.dtype,
    *,
    budget_bytes: int = DEFAULT_CHUNK_BUDGET_BYTES,
    max_rows: int = _MAX_CHUNK_ROWS,
) -> int:
    """Chunk height bounded by ``budget_bytes`` for a ``[chunk, vocab_size]`` logits tile of ``dtype``."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    row_bytes = max(vocab_size, 1) * elem_bytes
    raw_rows = max(1, budget_bytes // row_bytes)
    capped = min(raw_rows, max(1, max_rows))
    if capped >= _CHUNK_ROW_ALIGNMENT:
        return (capped // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT
    return capped


if triton is not None:
    _NEG_INF = tl.constexpr(float("-inf"))

    @triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row", "ignore_index"])
    def _chunk_ce_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        predicted_ptr,
        n_rows,
        vocab_size,
        stride_row,
        ignore_index,
        COMPUTE_GRAD: tl.constexpr,
        WANT_PREDICTED: tl.constexpr,
        BLOCK_V: tl.constexpr,
        ALIGN_ELEMS: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Two-pass fp32 online log-sum-exp cross-entropy over ``logits [n_rows, vocab_size]``. Writes per-row fp32
        loss, optional int64 argmax (``-1`` on ignored rows), and when ``COMPUTE_GRAD`` overwrites ``logits`` in place
        with ``softmax(logits) - one_hot(target)`` (``0`` on ignored rows)."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * tl.cast(stride_row, tl.int64)
        if ALIGN_ELEMS > 1:
            row_base = tl.multiple_of(row_base, ALIGN_ELEMS)
        vocab_i64 = tl.cast(vocab_size, tl.int64)
        ignore_i64 = tl.cast(ignore_index, tl.int64)
        col_lanes = tl.max_contiguous(tl.arange(0, BLOCK_V), BLOCK_V)
        col_lanes_i64 = col_lanes.to(tl.int64)

        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        target = tl.load(targets_ptr + row).to(tl.int64)
        is_valid = (target != ignore_i64) & (target >= 0) & (target < vocab_i64)

        m = tl.full([], _NEG_INF, tl.float32)
        d = tl.full([], 0.0, tl.float32)
        if WANT_PREDICTED:
            best_val = tl.full([], _NEG_INF, tl.float32)
            best_idx = tl.full([], 0, tl.int64)

        for col_start in range(0, vocab_size, BLOCK_V):
            cols = col_start + col_lanes
            mask = cols < vocab_size
            col_base = row_base + tl.cast(col_start, tl.int64)
            if ALIGN_ELEMS > 1:
                col_base = tl.multiple_of(col_base, ALIGN_ELEMS)
            offs = col_base + col_lanes_i64
            x = tl.load(logits_ptr + offs, mask=mask, other=_NEG_INF, eviction_policy="evict_first").to(tl.float32)
            block_max = tl.max(x, axis=0)
            new_m = tl.maximum(m, block_max)
            alpha = tl.where(m == _NEG_INF, 0.0, tl.exp(m - new_m))
            safe_new_m = tl.where(new_m == _NEG_INF, 0.0, new_m)
            d = d * alpha + tl.sum(tl.where(mask & (x != _NEG_INF), tl.exp(x - safe_new_m), 0.0), axis=0)
            m = new_m
            if WANT_PREDICTED:
                block_idx = tl.argmax(x, axis=0).to(tl.int64) + tl.cast(col_start, tl.int64)
                better = block_max > best_val
                best_val = tl.where(better, block_max, best_val)
                best_idx = tl.where(better, block_idx, best_idx)

        lse = m + tl.log(d)
        target_safe = tl.where(is_valid, target, tl.cast(0, tl.int64))
        target_logit = tl.load(logits_ptr + row_base + target_safe, mask=is_valid, other=0.0).to(tl.float32)
        row_loss = tl.where(is_valid, lse - target_logit, 0.0)
        tl.store(losses_ptr + row, row_loss)

        if WANT_PREDICTED:
            pred_out = tl.where(is_valid, best_idx, tl.cast(-1, tl.int64))
            tl.store(predicted_ptr + row, pred_out)

        if COMPUTE_GRAD:
            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + col_lanes
                mask = cols < vocab_size
                cols_i64 = tl.cast(col_start, tl.int64) + col_lanes_i64
                col_base = row_base + tl.cast(col_start, tl.int64)
                if ALIGN_ELEMS > 1:
                    col_base = tl.multiple_of(col_base, ALIGN_ELEMS)
                offs = col_base + col_lanes_i64
                x = tl.load(logits_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                probs = tl.exp(x - lse)
                is_target = cols_i64 == target
                grad = tl.where(is_valid, probs - tl.where(is_target, 1.0, 0.0), 0.0)
                tl.store(
                    logits_ptr + offs,
                    grad.to(logits_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )

    @triton.jit(do_not_specialize=["n_elements"])
    def _inplace_scale_by_fp32_scalar_kernel(
        x_ptr,
        scale_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ALIGN_ELEMS: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Vectorized 128-bit streaming in-place multiply ``x *= scale_fp32`` with exact fp32 math (replaces
        unvectorized mixed-dtype ``elementwise_kernel<128, 4>`` and saves the ``[V, H]`` output allocation)."""
        pid = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        scale = tl.load(scale_ptr, eviction_policy="evict_last").to(tl.float32)
        n64 = tl.cast(n_elements, tl.int64)
        first_block = pid * BLOCKS_PER_PROGRAM
        total_blocks = tl.cdiv(n64, BLOCK_SIZE)
        end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, total_blocks)
        full_end = tl.minimum(end_block, n64 // BLOCK_SIZE)
        lane = tl.max_contiguous(tl.arange(0, BLOCK_SIZE).to(tl.int64), BLOCK_SIZE)

        for block in range(first_block, full_end):
            offs = block * BLOCK_SIZE + lane
            vals = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(x_ptr + offs, (vals * scale).to(x_ptr.dtype.element_ty), eviction_policy="evict_first")

        if end_block > full_end:
            offs = full_end * BLOCK_SIZE + lane
            mask = offs < n64
            if ALIGN_ELEMS > 1:
                mask = tl.max_constancy(mask, ALIGN_ELEMS)
            vals = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(x_ptr + offs, (vals * scale).to(x_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


def _scale_tensor_inplace_fp32(tensor: torch.Tensor, scale_fp32: torch.Tensor) -> torch.Tensor:
    """Multiply contiguous ``tensor`` in place by 0-dim fp32 ``scale_fp32`` using 128-bit streaming Triton on CUDA."""
    n = tensor.numel()
    if n == 0:
        return tensor
    if triton is not None and tensor.is_cuda and tensor.is_contiguous():
        scale_c = scale_fp32 if scale_fp32.is_contiguous() else scale_fp32.contiguous()
        elems_per_prog = _SCALE_BLOCK_SIZE * _SCALE_BLOCKS_PER_PROGRAM
        grid = (triton.cdiv(n, elems_per_prog),)
        use_pdl = triton_pdl_enabled(tensor.device)
        vec_elems = max(1, 16 // tensor.element_size())
        _inplace_scale_by_fp32_scalar_kernel[grid](
            tensor,
            scale_c,
            n,
            BLOCKS_PER_PROGRAM=_SCALE_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=_SCALE_BLOCK_SIZE,
            ALIGN_ELEMS=vec_elems if n % vec_elems == 0 else 1,
            num_warps=_SCALE_NUM_WARPS,
            USE_PDL=use_pdl,
            **pdl_launch_kwargs(use_pdl),
        )
        return tensor
    tensor.mul_(scale_fp32)
    return tensor


def _ce_align_elems(logits: torch.Tensor) -> int:
    """128-bit vector width in elements when ``logits`` is row-contiguous and 16-byte aligned, else ``1``."""
    vec_elems = max(1, 16 // logits.element_size())
    if logits.stride(1) == 1 and (logits.stride(0) % vec_elems) == 0 and (logits.data_ptr() % 16) == 0:
        return vec_elems
    return 1


def _chunk_ce_fwd_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    compute_grad: bool,
    want_predicted: bool,
    predicted_out: torch.Tensor | None,
) -> torch.Tensor:
    """Compute fp32 CE sum over ``logits [C, V]``, optionally fill ``predicted_out [C]``, and overwrite ``logits`` in
    place with ``dlogits`` when ``compute_grad`` is True."""
    n_rows, vocab_size = logits.shape
    if triton is not None and logits.is_cuda:
        losses = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
        pred_buf = predicted_out if (want_predicted and predicted_out is not None) else targets
        block_v = min(_MAX_BLOCK_V, max(_MIN_BLOCK_V, triton.next_power_of_2(vocab_size)))
        num_warps = 8 if block_v >= 4096 else 4
        align_elems = _ce_align_elems(logits)
        use_pdl = triton_pdl_enabled(logits.device)
        _chunk_ce_fwd_bwd_kernel[(n_rows,)](
            logits,
            targets,
            losses,
            pred_buf,
            n_rows,
            vocab_size,
            logits.stride(0),
            ignore_index,
            COMPUTE_GRAD=compute_grad,
            WANT_PREDICTED=want_predicted,
            BLOCK_V=block_v,
            ALIGN_ELEMS=align_elems,
            num_warps=num_warps,
            USE_PDL=use_pdl,
            **pdl_launch_kwargs(use_pdl),
        )
        return losses.sum(dtype=torch.float32)

    # Pure-torch fallback (CPU / off-Triton) matching exact fp32 CE and in-place dlogits semantics.
    logits_f32 = logits.float()
    valid = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
    lse = torch.logsumexp(logits_f32, dim=-1)
    safe_targets = targets.masked_fill(~valid, 0)
    target_logits = logits_f32.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_losses = torch.where(valid, lse - target_logits, torch.zeros_like(lse))

    if want_predicted and predicted_out is not None:
        pred = logits_f32.argmax(dim=-1)
        predicted_out.copy_(torch.where(valid, pred, torch.full_like(pred, -1)))

    if compute_grad:
        dlogits = torch.exp(logits_f32 - lse.unsqueeze(-1))
        dlogits.scatter_add_(
            -1,
            safe_targets.unsqueeze(-1),
            torch.where(valid, -torch.ones_like(lse), torch.zeros_like(lse)).unsqueeze(-1),
        )
        dlogits = torch.where(valid.unsqueeze(-1), dlogits, torch.zeros_like(dlogits))
        logits.copy_(dlogits.to(logits.dtype))

    return row_losses.sum(dtype=torch.float32)


class _BigChunkLinearCrossEntropy(torch.autograd.Function):
    """Big-chunk fused linear cross-entropy returning ``(ce_sum_fp32, predicted_tokens_or_none)``.

    Backward scales pre-accumulated ``(dh, dW)`` unconditionally on device by ``grad_loss`` with zero host sync.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        want_predicted: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_rows, hidden_dim = hidden.shape
        need_h_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        compute_grad = need_h_grad or need_w_grad

        ctx.n_rows = n_rows
        ctx.need_h_grad = need_h_grad
        ctx.need_w_grad = need_w_grad
        ctx.hidden_shape = hidden.shape
        ctx.hidden_dtype = hidden.dtype
        ctx.hidden_device = hidden.device
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.weight_device = weight.device
        ctx.set_materialize_grads(False)

        if n_rows == 0:
            zero_loss = hidden.new_zeros((), dtype=torch.float32)
            predicted = torch.empty((0,), device=hidden.device, dtype=torch.long) if want_predicted else None
            if predicted is not None:
                ctx.mark_non_differentiable(predicted)
            ctx.save_for_backward(None, None)
            return zero_loss, predicted

        h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
        w_compute = weight if weight.dtype == h_contig.dtype else weight.to(h_contig.dtype)
        w_compute = w_compute if w_compute.is_contiguous() else w_compute.contiguous()
        t_contig = (
            targets
            if (targets.dtype is torch.long and targets.is_contiguous())
            else targets.to(dtype=torch.long).contiguous()
        )

        total_loss = hidden.new_zeros((), dtype=torch.float32)
        predicted = torch.empty((n_rows,), device=hidden.device, dtype=torch.long) if want_predicted else None
        dh = torch.empty((n_rows, hidden_dim), device=hidden.device, dtype=h_contig.dtype) if need_h_grad else None
        dW: torch.Tensor | None = None

        step = max(1, int(chunk_rows))
        for start in range(0, n_rows, step):
            end = min(start + step, n_rows)
            h_chunk = h_contig[start:end]
            t_chunk = t_contig[start:end]
            pred_slice = predicted[start:end] if predicted is not None else None

            logits = torch.mm(h_chunk, w_compute.t())
            chunk_loss = _chunk_ce_fwd_bwd_inplace(
                logits,
                t_chunk,
                ignore_index=ignore_index,
                compute_grad=compute_grad,
                want_predicted=want_predicted,
                predicted_out=pred_slice,
            )
            total_loss = total_loss + chunk_loss

            if need_h_grad:
                torch.mm(logits, w_compute, out=dh[start:end])
            if need_w_grad:
                if dW is None:
                    dW = torch.mm(logits.t(), h_chunk)
                else:
                    torch.addmm(dW, logits.t(), h_chunk, out=dW)
            del logits

        if dW is not None and dW.dtype != weight.dtype:
            dW = dW.to(weight.dtype)

        if predicted is not None:
            ctx.mark_non_differentiable(predicted)
        ctx.save_for_backward(dh, dW)
        return total_loss, predicted

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss: torch.Tensor | None, _grad_pred: torch.Tensor | None):
        if grad_loss is None:
            return None, None, None, None, None, None
        if ctx.n_rows == 0:
            grad_h = (
                torch.zeros(ctx.hidden_shape, device=ctx.hidden_device, dtype=ctx.hidden_dtype)
                if ctx.need_h_grad
                else None
            )
            grad_w = (
                torch.zeros(ctx.weight_shape, device=ctx.weight_device, dtype=ctx.weight_dtype)
                if ctx.need_w_grad
                else None
            )
            return grad_h, grad_w, None, None, None, None

        dh, dW = ctx.saved_tensors
        grad_scale = grad_loss if grad_loss.dtype is torch.float32 else grad_loss.to(dtype=torch.float32)
        grad_h = _scale_tensor_inplace_fp32(dh, grad_scale) if dh is not None else None
        grad_w = _scale_tensor_inplace_fp32(dW, grad_scale) if dW is not None else None
        return grad_h, grad_w, None, None, None, None


def big_chunk_linear_cross_entropy_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    want_predicted: bool = False,
    chunk_rows: int | None = None,
    budget_bytes: int = DEFAULT_CHUNK_BUDGET_BYTES,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Summed fp32 cross-entropy for ``hidden @ weight.T`` against ``targets`` using large memory-budgeted chunks.

    Returns ``(ce_sum_fp32, predicted_tokens)`` where ``predicted_tokens`` is an int64 tensor (``-1`` at ignored
    positions) when ``want_predicted`` is True, else ``None``.
    """
    rows = (
        big_chunk_ce_rows(weight.shape[0], hidden.dtype, budget_bytes=budget_bytes)
        if chunk_rows is None
        else chunk_rows
    )
    return _BigChunkLinearCrossEntropy.apply(
        hidden, weight, targets, int(ignore_index), bool(want_predicted), int(rows)
    )
