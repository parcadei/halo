"""Big-chunk fused linear cross-entropy with optional logit scaling and tanh softcapping. Computes loss and token
accuracy on device with zero host syncs, skips weight-gradient buffers on frozen heads, and falls back to the same
chunked math on CPU or when Triton is unavailable."""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as tl_tanh
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    tl_tanh = None

# 2 GiB target budget for the chunk logits plane (bf16/fp16 logits overwritten in place with d_raw + headroom).
# At V=202k-262k this selects C=1024; at V<=152k it selects C=2048, keeping head GEMMs compute-bound.
_CHUNK_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
_BYTES_PER_LOGIT_SLOT = 6
_MIN_CHUNK_ROWS = 512
_MAX_CHUNK_ROWS = 4096
# Restrict fused head to bf16/fp32 (fp16 overflows unnormalized d_w sums and loses mantissa on V~200k probabilities).
_FUSED_DTYPES = (torch.bfloat16, torch.float32)
# Chunk elements for out-of-place backward scaling so large [V, H] bf16 gradients never allocate an fp32 copy.
_SCALE_CHUNK_ELEMENTS = 16 * 1024 * 1024


def _round_down_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1) if value > 0 else 1


def choose_chunk_size(n_rows: int, vocab_size: int) -> int:
    """Adaptive power-of-two token chunk size: 1024 for V=202k-262k, 2048 for V<=152k, bounded by ``n_rows``."""
    if n_rows <= 0:
        return 0
    raw = _CHUNK_BUDGET_BYTES // (max(vocab_size, 1) * _BYTES_PER_LOGIT_SLOT)
    chunk = min(_MAX_CHUNK_ROWS, max(_MIN_CHUNK_ROWS, _round_down_pow2(raw)))
    return min(n_rows, chunk)


def _block_v(vocab_size: int) -> int:
    if triton is None:
        return 4096
    return max(128, min(4096, triton.next_power_of_2(max(vocab_size, 1))))


def can_fuse_lm_head(
    model: nn.Module,
    *,
    labels: torch.Tensor | None,
    use_cache: bool | None,
    cache: object,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
    inputs_embeds: torch.Tensor | None = None,
) -> bool:
    """Whether ``model``'s causal-LM forward can take the fused softcap linear cross-entropy head. Rejects eval,
    no-grad, caching, non-zero ``logits_to_keep``, tuple returns, custom loss functions, biased/wrapped/hooked/TP
    ``lm_head`` modules (DTensor duck-typed via ``to_local``), and non-CUDA or fp64 tensors."""
    if labels is None or not model.training or not torch.is_grad_enabled():
        return False
    if use_cache or cache is not None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    return_dict = kwargs.get("return_dict")
    if return_dict is False or (return_dict is None and getattr(model.config, "return_dict", True) is False):
        return False
    if kwargs.get("skip_logits") is False or kwargs.get("use_token_scaling"):
        return False
    if hasattr(model, "_loss_function"):
        return False
    lm_head = getattr(model, "lm_head", None)
    if type(lm_head) is not nn.Linear or "forward" in lm_head.__dict__:
        return False
    if lm_head._forward_pre_hooks or lm_head._forward_hooks:
        return False
    if lm_head.bias is not None or hasattr(lm_head.weight, "to_local"):
        return False
    if not lm_head.weight.is_cuda or lm_head.weight.dtype not in _FUSED_DTYPES:
        return False
    return not (inputs_embeds is not None and (not inputs_embeds.is_cuda or inputs_embeds.dtype not in _FUSED_DTYPES))


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _chunk_softcap_ce_kernel(
        logits_ptr,
        targets_ptr,
        row_losses_ptr,
        row_correct_ptr,
        row_valid_ptr,
        n_rows,
        vocab_size,
        stride_logits,
        mult,
        softcap,
        mult_over_cap,
        ignore_index,
        HAS_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        WRITE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        if row_id < n_rows:
            row_offset = row_id * stride_logits
            target = tl.load(targets_ptr + row_id)
            if target == ignore_index:
                tl.store(row_losses_ptr + row_id, 0.0)
                tl.store(row_correct_ptr + row_id, 0)
                tl.store(row_valid_ptr + row_id, 0)
                if WRITE_GRAD:
                    zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                    for v_start in range(0, vocab_size, BLOCK_V):
                        cols = v_start + tl.arange(0, BLOCK_V)
                        tl.store(logits_ptr + row_offset + cols.to(tl.int64), zeros, mask=cols < vocab_size)
            else:
                row_max = float("-inf")
                row_sum_exp = 0.0
                row_argmax = 0
                target_y = 0.0
                for v_start in range(0, vocab_size, BLOCK_V):
                    cols = v_start + tl.arange(0, BLOCK_V)
                    mask = cols < vocab_size
                    z = tl.load(logits_ptr + row_offset + cols.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        y = softcap * tl_tanh(z * mult_over_cap)
                    elif HAS_SCALE:
                        y = z * mult
                    else:
                        y = z
                    y_masked = tl.where(mask, y, float("-inf"))
                    tile_max, tile_argmax_rel = tl.max(y_masked, axis=0, return_indices=True)
                    tile_argmax = v_start + tile_argmax_rel
                    row_argmax = tl.where(tile_max > row_max, tile_argmax, row_argmax)
                    new_max = tl.maximum(row_max, tile_max)
                    rescale = tl.where(row_sum_exp > 0.0, tl.exp(row_max - new_max), 0.0)
                    tile_exp = tl.where(mask, tl.exp(y_masked - new_max), 0.0)
                    row_sum_exp = row_sum_exp * rescale + tl.sum(tile_exp, axis=0)
                    row_max = new_max
                    is_target = mask & (cols.to(tl.int64) == target)
                    target_y += tl.sum(tl.where(is_target, y, 0.0), axis=0)

                log_z = row_max + tl.log(row_sum_exp)
                tl.store(row_losses_ptr + row_id, log_z - target_y)
                tl.store(row_correct_ptr + row_id, tl.where(row_argmax.to(tl.int64) == target, 1, 0))
                tl.store(row_valid_ptr + row_id, 1)

                if WRITE_GRAD:
                    for v_start in range(0, vocab_size, BLOCK_V):
                        cols = v_start + tl.arange(0, BLOCK_V)
                        mask = cols < vocab_size
                        z = tl.load(logits_ptr + row_offset + cols.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
                        if HAS_SOFTCAP:
                            t = tl_tanh(z * mult_over_cap)
                            y = softcap * t
                            d_cap = 1.0 - t * t
                        elif HAS_SCALE:
                            y = z * mult
                            d_cap = 1.0
                        else:
                            y = z
                            d_cap = 1.0
                        prob = tl.exp(y - log_z)
                        is_target = cols.to(tl.int64) == target
                        d_y = prob - tl.where(is_target, 1.0, 0.0)
                        d_z = d_y * mult * d_cap
                        tl.store(
                            logits_ptr + row_offset + cols.to(tl.int64),
                            d_z.to(logits_ptr.dtype.element_ty),
                            mask=mask,
                        )


def _chunk_softcap_ce_eager(
    logits_slice: torch.Tensor,
    targets_slice: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    write_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32 reference matching ``_chunk_softcap_ce_kernel``, overwriting ``logits_slice`` with ``d_raw``."""
    z = logits_slice.float()
    mult = 1.0 if logit_scale is None else float(logit_scale)
    if softcap is not None:
        cap = float(softcap)
        t = torch.tanh(z * (mult / cap))
        y = cap * t
    else:
        t = None
        y = z * mult if logit_scale is not None else z

    valid_mask = targets_slice != ignore_index
    safe_targets = torch.where(valid_mask, targets_slice, torch.zeros_like(targets_slice))
    log_z = torch.logsumexp(y, dim=-1)
    target_y = y.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
    row_losses = torch.where(valid_mask, log_z - target_y, torch.zeros_like(log_z))
    preds = y.argmax(dim=-1)
    row_correct = ((preds == safe_targets) & valid_mask).to(torch.int64)
    row_valid = valid_mask.to(torch.int64)

    if write_grad:
        probs = torch.exp(y - log_z.unsqueeze(1))
        probs.scatter_add_(
            1,
            safe_targets.unsqueeze(1),
            torch.where(valid_mask, -1.0, 0.0).to(probs.dtype).unsqueeze(1),
        )
        d_raw = probs * mult
        if t is not None:
            d_raw = d_raw * (1.0 - t * t)
        d_raw = torch.where(valid_mask.unsqueeze(1), d_raw, torch.zeros_like(d_raw))
        logits_slice.copy_(d_raw.to(logits_slice.dtype))

    return row_losses.sum(), row_correct.sum(), row_valid.sum()


def _chunk_softcap_ce_triton(
    logits_slice: torch.Tensor,
    targets_slice: torch.Tensor,
    row_losses: torch.Tensor,
    row_correct: torch.Tensor,
    row_valid: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    write_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cur_c, vocab_size = logits_slice.shape
    mult = 1.0 if logit_scale is None else float(logit_scale)
    cap = 1.0 if softcap is None else float(softcap)
    mult_over_cap = mult / cap if softcap is not None else mult
    block_v = _block_v(vocab_size)
    num_warps = 8 if block_v >= 2048 else 4
    _chunk_softcap_ce_kernel[(cur_c,)](
        logits_slice,
        targets_slice,
        row_losses,
        row_correct,
        row_valid,
        cur_c,
        vocab_size,
        logits_slice.stride(0),
        mult,
        cap,
        mult_over_cap,
        ignore_index,
        HAS_SCALE=logit_scale is not None,
        HAS_SOFTCAP=softcap is not None,
        WRITE_GRAD=write_grad,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )
    return (
        row_losses[:cur_c].sum(),
        row_correct[:cur_c].sum(dtype=torch.int64),
        row_valid[:cur_c].sum(dtype=torch.int64),
    )


def _scale_tensor_out_of_place(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Multiply ``tensor`` by scalar ``scale`` out of place in fp32 without materializing a full fp32 copy of large
    ``[V, H]`` gradients."""
    if tensor.dtype in (torch.float32, torch.float64):
        return tensor * scale.to(tensor.dtype)
    if tensor.numel() <= _SCALE_CHUNK_ELEMENTS:
        return (tensor.float() * scale.float()).to(tensor.dtype)
    out = torch.empty_like(tensor)
    scale_f32 = scale.float()
    flat_in = tensor.reshape(-1)
    flat_out = out.reshape(-1)
    for start in range(0, flat_in.numel(), _SCALE_CHUNK_ELEMENTS):
        end = min(start + _SCALE_CHUNK_ELEMENTS, flat_in.numel())
        flat_out[start:end] = (flat_in[start:end].float() * scale_f32).to(tensor.dtype)
    return out


class _SoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        compute_dtype: torch.dtype,
        needs_h_grad: bool,
        needs_w_grad: bool,
        chunk_size: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = hidden_2d.shape
        vocab_size = weight.shape[0]
        device = hidden_2d.device
        records_grad = needs_h_grad or needs_w_grad
        ctx.hidden_dtype = hidden_2d.dtype
        ctx.weight_dtype = weight.dtype

        if n_rows == 0:
            loss_sum = hidden_2d.new_zeros((), dtype=torch.float32)
            valid_count = targets_1d.new_zeros((), dtype=torch.int64)
            correct_count = targets_1d.new_zeros((), dtype=torch.int64)
            d_h = torch.zeros_like(hidden_2d) if needs_h_grad else None
            d_w = torch.zeros_like(weight) if needs_w_grad else None
            ctx.save_for_backward(d_h, d_w)
            ctx.mark_non_differentiable(valid_count, correct_count)
            return loss_sum, valid_count, correct_count

        autocast_ctx = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            h_contig = (
                hidden_2d.contiguous()
                if hidden_2d.dtype == compute_dtype
                else hidden_2d.to(compute_dtype).contiguous()
            )
            t_contig = targets_1d.to(device=device, dtype=torch.int64).contiguous()
            w_gemm = weight.contiguous() if weight.dtype == compute_dtype else weight.to(compute_dtype).contiguous()
            w_t = w_gemm.t()

            c_size = choose_chunk_size(n_rows, vocab_size) if chunk_size is None else min(n_rows, max(1, chunk_size))
            logits_buf = torch.empty((c_size, vocab_size), device=device, dtype=compute_dtype)
            d_h = torch.empty_like(h_contig) if needs_h_grad else None
            # Only allocate the [V, H] weight-gradient accumulator when lm_head actually trains (skipped under LoRA).
            d_w_fp32 = (
                torch.zeros((vocab_size, hidden_dim), device=device, dtype=torch.float32) if needs_w_grad else None
            )

            use_triton = triton is not None and device.type == "cuda"
            if use_triton:
                row_losses = torch.empty((c_size,), device=device, dtype=torch.float32)
                row_correct = torch.empty((c_size,), device=device, dtype=torch.int32)
                row_valid = torch.empty((c_size,), device=device, dtype=torch.int32)
            else:
                row_losses = row_correct = row_valid = None

            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            correct_count = torch.zeros((), device=device, dtype=torch.int64)
            valid_count = torch.zeros((), device=device, dtype=torch.int64)

            logits_slice = None
            for start in range(0, n_rows, c_size):
                end = min(start + c_size, n_rows)
                cur_c = end - start
                h_c = h_contig[start:end]
                t_c = t_contig[start:end]
                logits_slice = logits_buf[:cur_c]
                torch.mm(h_c, w_t, out=logits_slice)

                if use_triton:
                    c_loss, c_correct, c_valid = _chunk_softcap_ce_triton(
                        logits_slice,
                        t_c,
                        row_losses,
                        row_correct,
                        row_valid,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        ignore_index=ignore_index,
                        write_grad=records_grad,
                    )
                else:
                    c_loss, c_correct, c_valid = _chunk_softcap_ce_eager(
                        logits_slice,
                        t_c,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        ignore_index=ignore_index,
                        write_grad=records_grad,
                    )

                loss_sum = loss_sum + c_loss
                correct_count = correct_count + c_correct
                valid_count = valid_count + c_valid

                if needs_h_grad:
                    torch.mm(logits_slice, w_gemm, out=d_h[start:end])
                if d_w_fp32 is not None:
                    mm_fp32(logits_slice.t(), h_c, out=d_w_fp32)

            d_w = d_w_fp32.to(weight.dtype) if d_w_fp32 is not None else None
            del d_w_fp32, logits_slice, logits_buf

        ctx.save_for_backward(d_h, d_w)
        ctx.mark_non_differentiable(valid_count, correct_count)
        return loss_sum, valid_count, correct_count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss_sum: torch.Tensor, _grad_valid, _grad_correct):
        d_h, d_w = ctx.saved_tensors
        grad_h = (
            _scale_tensor_out_of_place(d_h, grad_loss_sum).to(ctx.hidden_dtype)
            if d_h is not None and ctx.needs_input_grad[0]
            else None
        )
        grad_w = (
            _scale_tensor_out_of_place(d_w, grad_loss_sum).to(ctx.weight_dtype)
            if d_w is not None and ctx.needs_input_grad[1]
            else None
        )
        return grad_h, grad_w, None, None, None, None, None, None, None, None


def shift_causal_labels(labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX) -> torch.Tensor:
    """Shift ``labels`` left by one token with ``ignore_index`` at the tail, matching ``ForCausalLMLoss``."""
    return F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()


def fused_softcap_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    shift_labels: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, token_accuracy)`` for ``softcap(logit_scale * (hidden_states @ weight.T))`` against aligned
    ``shift_labels`` with zero host syncs. Flattens ``[..., H]`` inputs to 2-D before chunking and skips ``d_weight``
    allocation completely when ``weight`` is frozen."""
    if softcap is not None and softcap <= 0.0:
        raise ValueError(f"softcap must be positive when set, got {softcap}")
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets_1d = shift_labels.reshape(-1)
    if hidden_2d.shape[0] != targets_1d.shape[0]:
        raise ValueError(
            f"hidden_states rows ({hidden_2d.shape[0]}) do not match shift_labels elements ({targets_1d.shape[0]})."
        )
    grad_enabled = torch.is_grad_enabled()
    needs_h_grad = grad_enabled and hidden_states.requires_grad
    needs_w_grad = grad_enabled and weight.requires_grad
    if (
        hidden_states.device.type in ("cuda", "cpu")
        and torch.is_autocast_enabled(hidden_states.device.type)
        and hidden_states.dtype != torch.float64
    ):
        compute_dtype = torch.get_autocast_dtype(hidden_states.device.type)
    else:
        compute_dtype = hidden_states.dtype

    loss_sum, valid_count, correct_count = _SoftcapLinearCE.apply(
        hidden_2d,
        weight,
        targets_1d,
        logit_scale,
        softcap,
        ignore_index,
        compute_dtype,
        needs_h_grad,
        needs_w_grad,
        chunk_size,
    )

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32).clamp(min=1.0)
        else:
            denom = float(max(num_items_in_batch, 1))
    else:
        denom = valid_count.clamp(min=1).to(torch.float32)

    has_valid = valid_count > 0
    loss = torch.where(has_valid, loss_sum / denom, loss_sum * 0.0)
    token_accuracy = correct_count.to(torch.float32) / valid_count.clamp(min=1).to(torch.float32)
    return loss, token_accuracy


def warm_softcap_cross_entropy_kernels(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> None:
    """Compile the Triton softcap cross-entropy kernel for ``(dtype, vocab_size, scale, softcap)`` using a 2-row
    scratch buffer (<1 MiB). Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in _FUSED_DTYPES or vocab_size <= 0:
        return
    logits = torch.zeros((2, vocab_size), device=device, dtype=dtype)
    targets = torch.tensor([0, ignore_index], device=device, dtype=torch.int64)
    row_losses = torch.empty((2,), device=device, dtype=torch.float32)
    row_correct = torch.empty((2,), device=device, dtype=torch.int32)
    row_valid = torch.empty((2,), device=device, dtype=torch.int32)
    for write_grad in (True, False):
        _chunk_softcap_ce_triton(
            logits,
            targets,
            row_losses,
            row_correct,
            row_valid,
            logit_scale=logit_scale,
            softcap=softcap,
            ignore_index=ignore_index,
            write_grad=write_grad,
        )
