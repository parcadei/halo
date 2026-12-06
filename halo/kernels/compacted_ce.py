"""Big-chunk compacted linear cross-entropy with zero saved logits and single-launch online-softmax Triton CE.
Bounds peak transient logits to <= 512 MiB (running typical SFT batches in one cuBLAS GEMM), fuses in-place logit
gradients, and skips weight-gradient allocation whenever ``lm_head.weight`` is frozen."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32, wide_dtype
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments without Triton use the eager chunked reference path.
    triton = None
    tl = None

_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024
_MIN_CHUNK_ROWS = 256
_MAX_CHUNK_ROWS = 2048
_CHUNK_ROW_ALIGNMENT = 64
_CE_GEMM_ROW_BUCKETS = (256, 512, 1024)
_MIN_BLOCK_V = 128
_MAX_BLOCK_V = 4096
# Tensors larger than 16M elements (~32 MiB bf16, e.g. [V, H] lm_head grads) scale in-place in backward to avoid
# allocating a duplicate gradient buffer; smaller tensors stay out-of-place for gradcheck and retain_graph.
_INPLACE_SCALE_THRESHOLD = 16 * 1024 * 1024

FUSED_CE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def _aligned_vocab(vocab_size: int) -> int:
    return ((vocab_size + GEMM_ALIGNMENT - 1) // GEMM_ALIGNMENT) * GEMM_ALIGNMENT


def _block_v(vocab_size: int) -> int:
    if vocab_size <= _MIN_BLOCK_V:
        return _MIN_BLOCK_V
    pow2 = 1 << (vocab_size - 1).bit_length()
    return min(_MAX_BLOCK_V, max(_MIN_BLOCK_V, pow2))


def _ce_row_align(logits: torch.Tensor, stride_row: int, block_v: int) -> int:
    """Return 16-byte vector element alignment (8 for bf16/fp16, 4 for fp32) when base pointer, row stride, and tile
    width are all 16-byte aligned; otherwise ``1`` for safe unaligned fallback."""
    elem_bytes = logits.element_size()
    if elem_bytes <= 0 or 16 % elem_bytes != 0:
        return 1
    vec_elems = 16 // elem_bytes
    if logits.data_ptr() % 16 == 0 and (stride_row * elem_bytes) % 16 == 0 and block_v % vec_elems == 0:
        return vec_elems
    return 1


def compacted_ce_chunk_rows(vocab_size: int, dtype: torch.dtype = torch.bfloat16) -> int:
    """64-row WGMMA-aligned chunk size capping transient logits at <= 512 MiB (e.g. 1728 rows at V=151936 bf16,
    1024 rows at V=248320 bf16)."""
    elem_bytes = max(2, dtype.itemsize)
    raw = _LOGITS_BUDGET_BYTES // max(1, vocab_size * elem_bytes)
    aligned = (raw // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT
    return max(_MIN_CHUNK_ROWS, min(_MAX_CHUNK_ROWS, aligned))


def _bucket_ce_gemm_rows(c_len: int, max_chunk: int) -> int:
    """Round dynamic CUDA CE chunk row counts up to a fixed small bucket set ``{256, 512, 1024, max_chunk}`` so
    cuBLASLt never triggers per-step heuristic search or lazy cubin decompression on unseen ``M`` sizes."""
    for bucket in _CE_GEMM_ROW_BUCKETS:
        if c_len <= bucket <= max_chunk:
            return bucket
    return max_chunk


if triton is not None:

    @triton.jit(
        do_not_specialize=["vocab_size", "stride_row", "ignore_index", "label_smoothing"],
        do_not_specialize_on_alignment=["targets_ptr", "losses_ptr", "correct_ptr", "inv_denom_ptr"],
    )
    def _compacted_ce_chunk_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        vocab_size,
        stride_row,
        ignore_index,
        label_smoothing,
        HAS_LABEL_SMOOTHING: tl.constexpr,
        RETURN_ACCURACY: tl.constexpr,
        WRITE_GRAD: tl.constexpr,
        PRESCALE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
        ROW_ALIGN: tl.constexpr,
    ):
        pid64 = tl.program_id(0).to(tl.int64)
        zero64 = pid64 - pid64
        row_base = pid64 * (zero64 + stride_row)
        if ROW_ALIGN > 1:
            row_base = tl.multiple_of(row_base, ROW_ALIGN)
        base_cols = tl.max_contiguous(tl.arange(0, BLOCK_V), BLOCK_V)
        base_cols64 = base_cols.to(tl.int64)
        target = tl.load(targets_ptr + pid64).to(tl.int64)
        is_valid = ((target != ignore_index) & (target >= 0) & (target < vocab_size)).to(tl.int32)

        if is_valid == 0:
            tl.store(losses_ptr + pid64, 0.0)
            if RETURN_ACCURACY:
                tl.store(correct_ptr + pid64, 0)
            if WRITE_GRAD:
                zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                for col_start in range(0, stride_row, BLOCK_V):
                    cols = col_start + base_cols
                    col_base64 = zero64 + col_start
                    if ROW_ALIGN > 1:
                        col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
                    cols64 = col_base64 + base_cols64
                    tl.store(
                        logits_ptr + row_base + cols64, zeros, mask=cols < stride_row, eviction_policy="evict_first"
                    )
        else:
            row_max = -float("inf")
            row_sum = 0.0
            row_argmax = zero64
            row_u_diff = 0.0
            row_count = 0.0

            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + base_cols
                col_base64 = zero64 + col_start
                if ROW_ALIGN > 1:
                    col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
                cols64 = col_base64 + base_cols64
                in_v = cols < vocab_size
                u = tl.load(logits_ptr + row_base + cols64, mask=in_v, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                z2 = u * 1.4426950408889634
                y_masked = tl.where(in_v, z2, -float("inf"))
                if RETURN_ACCURACY:
                    tile_max, tile_argmax_rel = tl.max(y_masked, axis=0, return_indices=True)
                    tile_argmax = (zero64 + col_start) + tile_argmax_rel.to(tl.int64)
                    better = tile_max > row_max
                    new_max = tl.where(better, tile_max, row_max)
                    row_argmax = tl.where(better, tile_argmax, row_argmax)
                else:
                    tile_max = tl.max(y_masked, axis=0)
                    new_max = tl.maximum(tile_max, row_max)
                is_first = row_max == -float("inf")
                rescale = tl.where(is_first, 0.0, tl.exp2(tl.where(is_first, -float("inf"), row_max - new_max)))
                row_sum = row_sum * rescale + tl.sum(
                    tl.where(in_v, tl.exp2(tl.where(in_v, y_masked - new_max, -float("inf"))), 0.0),
                    axis=0,
                )
                if HAS_LABEL_SMOOTHING:
                    new_m = new_max * 0.6931471805599453
                    old_m = tl.where(is_first, new_m, row_max * 0.6931471805599453)
                    row_u_diff = (
                        row_u_diff + row_count * (old_m - new_m) + tl.sum(tl.where(in_v, u - new_m, 0.0), axis=0)
                    )
                    row_count = row_count + tl.sum(in_v.to(tl.float32), axis=0)
                row_max = new_max

            log2_sum = tl.log2(row_sum)
            lse2 = row_max + log2_sum
            u_t = tl.load(logits_ptr + row_base + target, eviction_policy="evict_first").to(tl.float32)
            nll = ((row_max - u_t * 1.4426950408889634) + log2_sum) * 0.6931471805599453
            vocab_f32 = (zero64 + vocab_size).to(tl.float32)
            if HAS_LABEL_SMOOTHING:
                smooth_loss = log2_sum * 0.6931471805599453 - row_u_diff / vocab_f32
                loss_val = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
            else:
                loss_val = nll
            tl.store(losses_ptr + pid64, loss_val)
            if RETURN_ACCURACY:
                tl.store(correct_ptr + pid64, (row_argmax == target).to(tl.int32))

            if WRITE_GRAD:
                if PRESCALE_GRAD:  # noqa: SIM108 - Triton constexpr branch pruning
                    grad_scale = tl.load(inv_denom_ptr, eviction_policy="evict_last").to(tl.float32)
                else:
                    grad_scale = 1.0
                if HAS_LABEL_SMOOTHING:
                    target_sub = 1.0 - label_smoothing
                    smooth_sub = label_smoothing / vocab_f32
                else:
                    target_sub = 1.0
                    smooth_sub = 0.0
                for col_start in range(0, stride_row, BLOCK_V):
                    cols = col_start + base_cols
                    col_base64 = zero64 + col_start
                    if ROW_ALIGN > 1:
                        col_base64 = tl.multiple_of(col_base64, ROW_ALIGN)
                    cols64 = col_base64 + base_cols64
                    in_row = cols < stride_row
                    in_v = cols < vocab_size
                    u = tl.load(
                        logits_ptr + row_base + cols64, mask=in_v, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    z2 = u * 1.4426950408889634
                    p = tl.where(in_v, tl.exp2(tl.where(in_v, z2 - lse2, -float("inf"))), 0.0)
                    grad_u = p - tl.where(cols64 == target, target_sub, 0.0)
                    if HAS_LABEL_SMOOTHING:
                        grad_u = grad_u - smooth_sub
                    grad_u = tl.where(in_v, grad_u * grad_scale, 0.0)
                    tl.store(
                        logits_ptr + row_base + cols64,
                        grad_u.to(logits_ptr.dtype.element_ty),
                        mask=in_row,
                        eviction_policy="evict_first",
                    )


def _compacted_ce_chunk_eager(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    ignore_index: int,
    label_smoothing: float,
    inv_denom: torch.Tensor,
    prescale_grad: bool,
    return_token_accuracy: bool,
    write_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Eager equivalent of ``_compacted_ce_chunk_kernel``; overwrites ``logits`` in-place when ``write_grad``."""
    wide = wide_dtype(logits.dtype)
    z = logits[:, :vocab_size].to(wide)
    valid = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets)).long()
    row_max = z.max(dim=-1, keepdim=True).values
    shifted = z - row_max
    log_sum = torch.logsumexp(shifted, dim=-1)
    lse = row_max.squeeze(-1) + log_sum
    target_z = z.gather(1, safe_targets.unsqueeze(-1)).squeeze(-1)
    nll = lse - target_z
    if label_smoothing > 0.0:
        smooth_loss = log_sum - shifted.mean(dim=-1)
        row_loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
    else:
        row_loss = nll
    losses = torch.where(valid, row_loss, torch.zeros_like(row_loss))

    correct: torch.Tensor | None = None
    if return_token_accuracy:
        preds = z.argmax(dim=-1)
        correct = torch.where(
            valid, (preds == safe_targets).to(torch.int32), torch.zeros_like(safe_targets, dtype=torch.int32)
        )

    if write_grad:
        probs = torch.exp(z - lse.unsqueeze(-1))
        target_sub = 1.0 - label_smoothing
        probs.scatter_add_(
            1,
            safe_targets.unsqueeze(-1),
            torch.where(valid, torch.full_like(lse, -target_sub), torch.zeros_like(lse)).unsqueeze(-1),
        )
        if label_smoothing > 0.0:
            probs.sub_(label_smoothing / vocab_size)
        if prescale_grad:
            probs.mul_(inv_denom.to(wide))
        grad_u = torch.where(valid.unsqueeze(-1), probs, torch.zeros_like(probs))
        logits[:, :vocab_size].copy_(grad_u.to(logits.dtype))
        if logits.shape[1] > vocab_size:
            logits[:, vocab_size:].zero_()
    return losses, correct


def _resolve_denom(
    valid_count: torch.Tensor,
    num_items_in_batch: int | float | torch.Tensor | None,
    device: torch.device,
    wide: torch.dtype,
    *,
    use_valid_when_negative: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync ``(inv_denom, safe_valid)`` with device-side zero guards."""
    valid_wide = valid_count.to(wide)
    has_valid = valid_count > 0
    safe_valid = torch.where(has_valid, valid_wide, torch.ones_like(valid_wide))
    if num_items_in_batch is None:
        denom_raw = valid_wide
    elif isinstance(num_items_in_batch, torch.Tensor):
        denom_raw = num_items_in_batch.to(device=device, dtype=wide)
        if use_valid_when_negative:
            denom_raw = torch.where(denom_raw < 0, valid_wide, denom_raw)
    else:
        denom_raw = torch.tensor(float(num_items_in_batch), device=device, dtype=wide)
        if use_valid_when_negative:
            denom_raw = torch.where(denom_raw < 0, valid_wide, denom_raw)
    has_denom = denom_raw > 0
    safe_denom = torch.where(has_denom, denom_raw, torch.ones_like(denom_raw))
    inv_denom = torch.where(has_denom, 1.0 / safe_denom, torch.zeros_like(denom_raw))
    return inv_denom, safe_valid


def _resolve_compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    device = hidden.device
    if device.type in ("cuda", "cpu") and torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type)
    if hidden.dtype == weight.dtype:
        return hidden.dtype
    if hidden.dtype in (torch.bfloat16, torch.float16):
        return hidden.dtype
    return torch.promote_types(hidden.dtype, weight.dtype)


def _run_compacted_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    num_items_in_batch: int | float | torch.Tensor | None,
    label_smoothing: float,
    return_token_accuracy: bool,
    chunk_size: int,
    compute_dtype: torch.dtype,
    need_hidden_grad: bool,
    need_weight_grad: bool,
    use_valid_when_negative: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_rows = hidden.shape[0]
    vocab_size = weight.shape[0]
    device = hidden.device
    wide = wide_dtype(compute_dtype)
    need_any_grad = need_hidden_grad or need_weight_grad

    if n_rows == 0:
        d_hidden = torch.zeros_like(hidden) if need_hidden_grad else None
        d_weight = torch.zeros_like(weight) if need_weight_grad else None
        # Distinct zero tensors so ctx.mark_non_differentiable(token_accuracy) never strips grad_fn from loss.
        return hidden.new_zeros((), dtype=wide), hidden.new_zeros((), dtype=wide), d_hidden, d_weight

    use_triton = triton is not None and device.type == "cuda" and compute_dtype in FUSED_CE_DTYPES
    prescale_grad = compute_dtype != torch.float16
    v_pad = _aligned_vocab(vocab_size) if vocab_size % GEMM_ALIGNMENT != 0 else vocab_size
    w_compute = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
    if not w_compute.is_contiguous():
        w_compute = w_compute.contiguous()
    w_padded = F.pad(w_compute, (0, 0, 0, v_pad - vocab_size)) if v_pad != vocab_size else w_compute
    w_padded_t = w_padded.t()

    valid_mask = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
    valid_count = valid_mask.sum()
    inv_denom, safe_valid = _resolve_denom(
        valid_count,
        num_items_in_batch,
        device,
        wide,
        use_valid_when_negative=use_valid_when_negative,
    )
    has_valid = valid_count > 0

    max_chunk = min(n_rows, chunk_size)
    n_chunks = (n_rows + chunk_size - 1) // chunk_size
    # Bucket CUDA bf16/fp16 GEMM row counts to <=4 static shapes so cuBLASLt never lazy-loads kernels on dynamic M.
    use_bucket_pad = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    max_pad = _bucket_ce_gemm_rows(max_chunk, chunk_size) if use_bucket_pad else max_chunk
    logits_buf = torch.empty((max_pad, v_pad), device=device, dtype=compute_dtype)
    chunk_losses = torch.empty((max_chunk,), device=device, dtype=torch.float32) if use_triton else None
    chunk_correct = (
        torch.empty((max_chunk,), device=device, dtype=torch.int32) if (use_triton and return_token_accuracy) else None
    )
    inv_denom_f32 = inv_denom.to(torch.float32) if use_triton else inv_denom

    d_hidden = torch.empty(hidden.shape, device=device, dtype=hidden.dtype) if need_hidden_grad else None
    # Single-chunk bf16 on CUDA accumulates in fp32 inside cuBLAS Tensor Cores, avoiding a 1.5+ GiB fp32 d_w buffer.
    direct_bf16_dw = (
        n_chunks == 1
        and prescale_grad
        and compute_dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and device.type == "cuda"
    )
    direct_bf16_dh = (
        prescale_grad and compute_dtype == torch.bfloat16 and hidden.dtype == torch.bfloat16 and device.type == "cuda"
    )
    # Allocated on chunk 0 by a write-only GEMM (beta=0), skipping zero-fill + RMW read.
    d_w_acc: torch.Tensor | None = None
    h_pad_buf: torch.Tensor | None = None
    dh_pad_buf: torch.Tensor | None = None

    loss_sum = torch.zeros((), device=device, dtype=wide)
    correct_sum = torch.zeros((), device=device, dtype=wide)

    has_smoothing = label_smoothing > 0.0
    block_v = _block_v(vocab_size) if use_triton else 0

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        c_len = end - start
        h_slice = hidden[start:end]
        h_chunk = h_slice if h_slice.dtype == compute_dtype else h_slice.to(compute_dtype)
        if not h_chunk.is_contiguous():
            h_chunk = h_chunk.contiguous()
        t_chunk = targets[start:end].contiguous()

        pad_m = _bucket_ce_gemm_rows(c_len, chunk_size) if use_bucket_pad else c_len
        if pad_m > c_len:
            if h_pad_buf is None or h_pad_buf.shape[0] < pad_m:
                h_pad_buf = torch.empty((pad_m, hidden.shape[1]), device=device, dtype=compute_dtype)
            h_gemm = h_pad_buf[:pad_m]
            h_gemm[:c_len].copy_(h_chunk)
            h_gemm[c_len:].zero_()
            logits_pad = logits_buf[:pad_m]
            torch.mm(h_gemm, w_padded_t, out=logits_pad)
            logits_view = logits_pad[:c_len]
        else:
            h_gemm = h_chunk
            logits_pad = logits_buf[:c_len]
            logits_view = logits_pad
            torch.mm(h_chunk, w_padded_t, out=logits_view)

        if use_triton:
            row_align = _ce_row_align(logits_view, v_pad, block_v)
            _compacted_ce_chunk_kernel[(c_len,)](
                logits_view,
                t_chunk,
                chunk_losses,
                chunk_correct if chunk_correct is not None else t_chunk,
                inv_denom_f32,
                vocab_size,
                v_pad,
                ignore_index,
                float(label_smoothing),
                HAS_LABEL_SMOOTHING=has_smoothing,
                RETURN_ACCURACY=return_token_accuracy,
                WRITE_GRAD=need_any_grad,
                PRESCALE_GRAD=prescale_grad,
                BLOCK_V=block_v,
                ROW_ALIGN=row_align,
                num_warps=8,
            )
            loss_sum = loss_sum + chunk_losses[:c_len].sum()
            if chunk_correct is not None:
                correct_sum = correct_sum + chunk_correct[:c_len].sum(dtype=wide)
        else:
            c_losses, c_correct = _compacted_ce_chunk_eager(
                logits_view,
                t_chunk,
                vocab_size,
                ignore_index,
                label_smoothing,
                inv_denom,
                prescale_grad,
                return_token_accuracy,
                need_any_grad,
            )
            loss_sum = loss_sum + c_losses.sum()
            if c_correct is not None:
                correct_sum = correct_sum + c_correct.sum(dtype=wide)

        if d_hidden is not None:
            if direct_bf16_dh:
                if pad_m > c_len:
                    if dh_pad_buf is None or dh_pad_buf.shape[0] < pad_m:
                        dh_pad_buf = torch.empty((pad_m, hidden.shape[1]), device=device, dtype=hidden.dtype)
                    dh_gemm = dh_pad_buf[:pad_m]
                    torch.mm(logits_pad, w_padded, out=dh_gemm)
                    d_hidden[start:end].copy_(dh_gemm[:c_len])
                else:
                    torch.mm(logits_view, w_padded, out=d_hidden[start:end])
            else:
                d_h_wide = (
                    mm_fp32(logits_view, w_padded)
                    if wide == torch.float32
                    else (logits_view.to(wide) @ w_padded.to(wide))
                )
                if not prescale_grad:
                    d_h_wide = d_h_wide * inv_denom
                d_hidden[start:end] = d_h_wide.to(hidden.dtype)
        if need_weight_grad:
            if pad_m > c_len:
                logits_pad[c_len:].zero_()
            if direct_bf16_dw:
                d_w_acc = torch.mm(logits_pad.t(), h_gemm)
            elif d_w_acc is None:
                if wide == torch.float32:
                    d_w_acc = mm_fp32(logits_pad.t(), h_gemm)
                else:
                    d_w_acc = logits_view.t().to(wide) @ h_chunk.to(wide)
            elif wide == torch.float32:
                mm_fp32(logits_pad.t(), h_gemm, out=d_w_acc)
            else:
                d_w_acc.add_(logits_view.t().to(wide) @ h_chunk.to(wide))

    del logits_buf, h_pad_buf, dh_pad_buf, w_padded, w_padded_t, w_compute

    d_weight = None
    if d_w_acc is not None:
        if not prescale_grad:
            d_w_acc.mul_(inv_denom)
        if v_pad == vocab_size and d_w_acc.dtype == weight.dtype:
            d_weight = d_w_acc
        else:
            d_weight = d_w_acc[:vocab_size].to(weight.dtype).contiguous()
            del d_w_acc

    loss = loss_sum * inv_denom
    if return_token_accuracy:
        token_accuracy = torch.where(has_valid, correct_sum / safe_valid, torch.zeros_like(correct_sum))
    else:
        token_accuracy = hidden.new_zeros((), dtype=wide)
    return loss, token_accuracy, d_hidden, d_weight


class _CompactedCrossEntropyFunction(torch.autograd.Function):
    """Autograd bridge storing only precomputed ``d_hidden`` and (when trainable) ``d_weight``, never ``[N, V]``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        label_smoothing: float,
        return_token_accuracy: bool,
        chunk_size: int,
        compute_dtype: torch.dtype,
        grad_enabled: bool,
    ):
        need_hidden_grad = grad_enabled and ctx.needs_input_grad[0]
        need_weight_grad = grad_enabled and ctx.needs_input_grad[1]
        with _autocast_off(hidden.device):
            loss, token_accuracy, d_hidden, d_weight = _run_compacted_ce(
                hidden,
                weight,
                targets,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
                label_smoothing=label_smoothing,
                return_token_accuracy=return_token_accuracy,
                chunk_size=chunk_size,
                compute_dtype=compute_dtype,
                need_hidden_grad=need_hidden_grad,
                need_weight_grad=need_weight_grad,
            )
        ctx._mutated_in_place = False
        if need_hidden_grad or need_weight_grad:
            ctx.save_for_backward(d_hidden, d_weight)
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc):
        if ctx._mutated_in_place:
            raise RuntimeError(
                "compacted_linear_cross_entropy scales large private saved gradients in place and does not "
                "support retain_graph=True."
            )
        d_hidden, d_weight = ctx.saved_tensors
        with _autocast_off(grad_loss.device):
            out_hidden = None
            if d_hidden is not None:
                wide_h = wide_dtype(d_hidden.dtype)
                g_h = grad_loss.to(device=d_hidden.device, dtype=wide_h)
                if d_hidden.numel() > _INPLACE_SCALE_THRESHOLD:
                    d_hidden.mul_(g_h)
                    out_hidden = d_hidden
                    ctx._mutated_in_place = True
                else:
                    out_hidden = (d_hidden.to(wide_h) * g_h).to(d_hidden.dtype)
            out_weight = None
            if d_weight is not None:
                wide_w = wide_dtype(d_weight.dtype)
                g_w = grad_loss.to(device=d_weight.device, dtype=wide_w)
                if d_weight.numel() > _INPLACE_SCALE_THRESHOLD:
                    d_weight.mul_(g_w)
                    out_weight = d_weight
                    ctx._mutated_in_place = True
                else:
                    out_weight = (d_weight.to(wide_w) * g_w).to(d_weight.dtype)
        return out_hidden, out_weight, None, None, None, None, None, None, None, None


def compacted_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    return_token_accuracy: bool = True,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(loss, token_accuracy)`` for ``hidden @ weight.T`` against ``targets`` in <= 512 MiB chunks without saving
    ``[N, V]`` logits. ``hidden`` is ``[N, H]``, ``weight`` ``[V, H]``, ``targets`` ``[N]``."""
    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"compacted_linear_cross_entropy expects hidden [N, H], weight [V, H], targets [N], got "
            f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if hidden.shape[0] != targets.shape[0] or hidden.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Shape mismatch: hidden={tuple(hidden.shape)}, weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
        )
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if hidden.device.type == "meta":
        acc = hidden.new_empty((), dtype=torch.float32) if return_token_accuracy else None
        return hidden.new_empty((), dtype=torch.float32), acc

    compute_dtype = _resolve_compute_dtype(hidden, weight)
    resolved_chunk = compacted_ce_chunk_rows(weight.shape[0], compute_dtype) if chunk_size is None else chunk_size
    grad_enabled = torch.is_grad_enabled()
    if not grad_enabled or not (hidden.requires_grad or weight.requires_grad):
        with _autocast_off(hidden.device), torch.no_grad():
            loss, token_accuracy, _, _ = _run_compacted_ce(
                hidden,
                weight,
                targets,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
                label_smoothing=label_smoothing,
                return_token_accuracy=return_token_accuracy,
                chunk_size=resolved_chunk,
                compute_dtype=compute_dtype,
                need_hidden_grad=False,
                need_weight_grad=False,
            )
        return loss, (token_accuracy if return_token_accuracy else None)

    loss, token_accuracy = _CompactedCrossEntropyFunction.apply(
        hidden,
        weight,
        targets,
        ignore_index,
        num_items_in_batch,
        float(label_smoothing),
        bool(return_token_accuracy),
        resolved_chunk,
        compute_dtype,
        grad_enabled,
    )
    return loss, (token_accuracy if return_token_accuracy else None)


def run_static_compacted_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    static_denom: torch.Tensor,
    ignore_index: int = LABEL_IGNORE_INDEX,
    label_smoothing: float = 0.0,
    return_token_accuracy: bool = True,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-shape, zero-host-sync compacted CE emitting ``(loss, token_accuracy, d_hidden)`` for frozen ``lm_head``.

    Intended for CUDA-Graph capture where ``targets`` stays fixed-shape ``[N]`` (with ``ignore_index`` masked on GPU)
    and ``static_denom`` is a 0-dim GPU tensor (``< 0`` falls back to device-side ``valid_count``)."""
    compute_dtype = _resolve_compute_dtype(hidden, weight)
    resolved_chunk = compacted_ce_chunk_rows(weight.shape[0], compute_dtype) if chunk_size is None else chunk_size
    with _autocast_off(hidden.device), torch.no_grad():
        loss, token_accuracy, d_hidden, _ = _run_compacted_ce(
            hidden,
            weight,
            targets,
            ignore_index=ignore_index,
            num_items_in_batch=static_denom,
            label_smoothing=float(label_smoothing),
            return_token_accuracy=bool(return_token_accuracy),
            chunk_size=resolved_chunk,
            compute_dtype=compute_dtype,
            need_hidden_grad=True,
            need_weight_grad=False,
            use_valid_when_negative=True,
        )
    assert d_hidden is not None
    return loss, token_accuracy, d_hidden


def warm_compacted_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    vocab_size: int = _MAX_BLOCK_V,
) -> None:
    """Compile the primary ``WRITE_GRAD`` / ``RETURN_ACCURACY`` Triton CE binaries rank-locally."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_CE_DTYPES:
        return
    block_v = _block_v(vocab_size)
    v_warm = _aligned_vocab(block_v)
    n_warm = GEMM_ALIGNMENT
    logits = torch.zeros((n_warm, v_warm), device=device, dtype=dtype)
    targets = torch.zeros((n_warm,), device=device, dtype=torch.long)
    losses = torch.empty((n_warm,), device=device, dtype=torch.float32)
    correct = torch.empty((n_warm,), device=device, dtype=torch.int32)
    inv_denom = torch.ones((), device=device, dtype=torch.float32)
    prescale_grad = dtype != torch.float16
    row_align = _ce_row_align(logits, v_warm, block_v)
    for write_grad in (True, False):
        for return_acc in (True, False):
            _compacted_ce_chunk_kernel[(n_warm,)](
                logits,
                targets,
                losses,
                correct if return_acc else targets,
                inv_denom,
                v_warm,
                v_warm,
                LABEL_IGNORE_INDEX,
                0.0,
                HAS_LABEL_SMOOTHING=False,
                RETURN_ACCURACY=return_acc,
                WRITE_GRAD=write_grad,
                PRESCALE_GRAD=prescale_grad,
                BLOCK_V=block_v,
                ROW_ALIGN=row_align,
                num_warps=8,
            )
