"""Chunked fused linear cross-entropy with optional logit softcapping and zero-sync token accuracy.
Projects hidden states in ``C=4096`` chunks, evaluates softcapped softmax and in-place logit gradients in one Triton
launch per chunk, and skips the ``[V, H]`` weight-gradient accumulator whenever the head weight is frozen."""

from __future__ import annotations

import contextlib
import math
import os

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32, wide_dtype
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments without Triton use the eager chunked reference path.
    triton = None
    tl = None

# 4096 rows x 262144 vocab x 2B bf16 = 2.0 GiB reused in-place; cuts lm_head.weight reads 4x vs 1024-row chunks.
DEFAULT_CHUNK_SIZE = 4096
# Restricted to bf16 and fp32 on the fused path to avoid fp16 softmax/gradient overflow and subnormal collapse.
FUSED_CE_DTYPES = (torch.bfloat16, torch.float32)

_MIN_BLOCK_V = 128
_MAX_BLOCK_V = 4096
_LOG2E = 1.0 / math.log(2.0)
# Tensors larger than 16M elements (~32 MiB bf16, e.g. [V, H] lm_head grads) scale in-place in backward to avoid
# allocating a duplicate 1.5-2.0 GiB gradient buffer; smaller tensors stay out-of-place for gradcheck/retain_graph.
_INPLACE_SCALE_THRESHOLD = 16 * 1024 * 1024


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


def _supports_ptx_tanh_approx(device: torch.device) -> bool:
    """True on native SM90+ CUDA GPUs outside Triton interpreter mode where ``tanh.approx.f32`` is a single SFU op."""
    if os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"):
        return False
    if device.type != "cuda" or torch.version.cuda is None or not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major >= 9


if triton is not None:

    @triton.jit
    def _fast_tanh(x, USE_PTX_TANH: tl.constexpr = False):
        """Hardware-SFU tanh: single-instruction SM90+ ``tanh.approx.f32`` when enabled, else 1-ULP ``exp2`` tanh."""
        if USE_PTX_TANH:
            return tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=f,f",
                args=[x],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        ax = tl.abs(x)
        e = tl.exp2(ax * -2.8853900817779268)
        t_abs = (1.0 - e) / (1.0 + e)
        t_exp = tl.where(x >= 0.0, t_abs, -t_abs)
        return tl.where(ax < 1e-3, x - x * x * x * 0.3333333432674408, t_exp)

    @triton.jit
    def _softcap_t_and_z2(
        u,
        inv_softcap,
        softcap_log2,
        USE_PTX_TANH: tl.constexpr,
        BF16_SOFTCAP: tl.constexpr,
    ):
        """Return ``(t, z * log2(e))`` matching HF's BF16 softcap rounding when logits are BF16."""
        if BF16_SOFTCAP:
            u_scaled = (u * inv_softcap).to(tl.bfloat16).to(tl.float32)
            t = _fast_tanh(u_scaled, USE_PTX_TANH).to(tl.bfloat16).to(tl.float32)
            z = (t * (softcap_log2 * 0.6931471805599453)).to(tl.bfloat16).to(tl.float32)
            return t, z * 1.4426950408889634
        t = _fast_tanh(u * inv_softcap, USE_PTX_TANH)
        return t, t * softcap_log2

    @triton.jit(do_not_specialize=["vocab_size"])
    def _softcap_ce_chunk_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        vocab_size,
        stride_row,
        softcap_log2,
        inv_softcap,
        ignore_index,
        HAS_SOFTCAP: tl.constexpr,
        WRITE_GRAD: tl.constexpr,
        SCALE_GRAD: tl.constexpr,
        STRIDE_ALIGNED: tl.constexpr,
        V_EXACT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        row = zero64 + tl.program_id(0)
        target = tl.load(targets_ptr + row).to(tl.int64)
        is_valid = (target != ignore_index) & (target >= 0) & (target < vocab_size)
        stride64 = zero64 + stride_row
        if STRIDE_ALIGNED:
            stride64 = tl.multiple_of(stride64, 16)
        row_base = row * stride64
        col_offs = tl.max_contiguous(tl.arange(0, BLOCK_V), BLOCK_V)

        if not is_valid:
            tl.store(losses_ptr + row, 0.0)
            tl.store(correct_ptr + row, 0)
            if WRITE_GRAD:
                zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                for col_start in range(0, stride_row, BLOCK_V):
                    cols = tl.max_contiguous(col_start + col_offs, BLOCK_V)
                    if V_EXACT:
                        tl.store(logits_ptr + row_base + cols, zeros)
                    else:
                        in_row = cols < stride_row
                        if STRIDE_ALIGNED:
                            in_row = tl.max_constancy(in_row, 16)
                        tl.store(logits_ptr + row_base + cols, zeros, mask=in_row)
        else:
            row_max = -float("inf")
            row_sum = 0.0
            row_argmax = tl.full((), 0, dtype=tl.int64)

            for col_start in range(0, vocab_size, BLOCK_V):
                cols = tl.max_contiguous(col_start + col_offs, BLOCK_V)
                if V_EXACT:
                    u = tl.load(logits_ptr + row_base + cols).to(tl.float32)
                else:
                    in_v = cols < vocab_size
                    u = tl.load(logits_ptr + row_base + cols, mask=in_v, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:  # noqa: SIM108 - Triton constexpr branch pruning
                    _, z2 = _softcap_t_and_z2(
                        u, inv_softcap, softcap_log2, USE_PTX_TANH, logits_ptr.dtype.element_ty == tl.bfloat16
                    )
                else:
                    z2 = u * softcap_log2
                if V_EXACT:
                    tile_max, tile_argmax_rel = tl.max(z2, axis=0, return_indices=True)
                    tile_argmax = (zero64 + col_start) + tile_argmax_rel.to(tl.int64)
                    better = tile_max > row_max
                    new_max = tl.where(better, tile_max, row_max)
                    row_argmax = tl.where(better, tile_argmax, row_argmax)
                    rescale = tl.where(
                        row_max == -float("inf"),
                        0.0,
                        tl.exp2(tl.where(row_max == -float("inf"), -float("inf"), row_max - new_max)),
                    )
                    row_sum = row_sum * rescale + tl.sum(tl.exp2(z2 - new_max), axis=0)
                else:
                    y_masked = tl.where(in_v, z2, -float("inf"))
                    tile_max, tile_argmax_rel = tl.max(y_masked, axis=0, return_indices=True)
                    tile_argmax = (zero64 + col_start) + tile_argmax_rel.to(tl.int64)
                    better = tile_max > row_max
                    new_max = tl.where(better, tile_max, row_max)
                    row_argmax = tl.where(better, tile_argmax, row_argmax)
                    rescale = tl.where(
                        row_max == -float("inf"),
                        0.0,
                        tl.exp2(tl.where(row_max == -float("inf"), -float("inf"), row_max - new_max)),
                    )
                    row_sum = row_sum * rescale + tl.sum(
                        tl.where(in_v, tl.exp2(tl.where(in_v, y_masked - new_max, -float("inf"))), 0.0),
                        axis=0,
                    )
                row_max = new_max

            lse2 = row_max + tl.log2(row_sum)
            u_t = tl.load(logits_ptr + row_base + target).to(tl.float32)
            if HAS_SOFTCAP:  # noqa: SIM108 - Triton constexpr branch pruning
                _, z2_t = _softcap_t_and_z2(
                    u_t, inv_softcap, softcap_log2, USE_PTX_TANH, logits_ptr.dtype.element_ty == tl.bfloat16
                )
            else:
                z2_t = u_t * softcap_log2
            tl.store(losses_ptr + row, (lse2 - z2_t) * 0.6931471805599453)
            tl.store(correct_ptr + row, (row_argmax == target).to(tl.int32))

            if WRITE_GRAD:
                if SCALE_GRAD:
                    inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
                for col_start in range(0, stride_row, BLOCK_V):
                    cols = tl.max_contiguous(col_start + col_offs, BLOCK_V)
                    cols64 = cols.to(tl.int64)
                    if V_EXACT:
                        u = tl.load(logits_ptr + row_base + cols).to(tl.float32)
                        if HAS_SOFTCAP:
                            t, z2 = _softcap_t_and_z2(
                                u, inv_softcap, softcap_log2, USE_PTX_TANH, logits_ptr.dtype.element_ty == tl.bfloat16
                            )
                            p = tl.exp2(z2 - lse2)
                            grad_z = p - tl.where(cols64 == target, 1.0, 0.0)
                            grad_u = grad_z * (1.0 - t * t)
                        else:
                            z2 = u * softcap_log2
                            p = tl.exp2(z2 - lse2)
                            grad_u = p - tl.where(cols64 == target, 1.0, 0.0)
                        if SCALE_GRAD:
                            grad_u = grad_u * inv_denom
                        tl.store(logits_ptr + row_base + cols, grad_u.to(logits_ptr.dtype.element_ty))
                    else:
                        in_row = cols < stride_row
                        if STRIDE_ALIGNED:
                            in_row = tl.max_constancy(in_row, 16)
                        in_v = cols < vocab_size
                        u = tl.load(logits_ptr + row_base + cols, mask=in_v, other=0.0).to(tl.float32)
                        if HAS_SOFTCAP:
                            t, z2 = _softcap_t_and_z2(
                                u, inv_softcap, softcap_log2, USE_PTX_TANH, logits_ptr.dtype.element_ty == tl.bfloat16
                            )
                            p = tl.where(in_v, tl.exp2(tl.where(in_v, z2 - lse2, -float("inf"))), 0.0)
                            grad_z = p - tl.where(cols64 == target, 1.0, 0.0)
                            grad_u = tl.where(in_v, grad_z * (1.0 - t * t), 0.0)
                        else:
                            z2 = u * softcap_log2
                            p = tl.where(in_v, tl.exp2(tl.where(in_v, z2 - lse2, -float("inf"))), 0.0)
                            grad_z = p - tl.where(cols64 == target, 1.0, 0.0)
                            grad_u = tl.where(in_v, grad_z, 0.0)
                        if SCALE_GRAD:
                            grad_u = grad_u * inv_denom
                        tl.store(
                            logits_ptr + row_base + cols,
                            grad_u.to(logits_ptr.dtype.element_ty),
                            mask=in_row,
                        )


def _softcap_ce_chunk_eager(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    softcap: float | None,
    ignore_index: int,
    write_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager equivalent of ``_softcap_ce_chunk_kernel``; overwrites ``logits`` in-place when ``write_grad``."""
    wide = wide_dtype(logits.dtype)
    raw = logits[:, :vocab_size].to(wide)
    if softcap is not None:
        tanh_val = torch.tanh(raw / softcap)
        z = tanh_val * softcap
    else:
        tanh_val = None
        z = raw
    valid = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets)).long()
    lse = torch.logsumexp(z, dim=-1)
    target_z = z.gather(1, safe_targets.unsqueeze(-1)).squeeze(-1)
    losses = torch.where(valid, lse - target_z, torch.zeros_like(lse))
    preds = z.argmax(dim=-1)
    correct = torch.where(
        valid, (preds == safe_targets).to(torch.int32), torch.zeros_like(safe_targets, dtype=torch.int32)
    )
    if write_grad:
        probs = torch.exp(z - lse.unsqueeze(-1))
        probs.scatter_add_(
            1,
            safe_targets.unsqueeze(-1),
            torch.where(valid, -torch.ones_like(lse), torch.zeros_like(lse)).unsqueeze(-1),
        )
        grad_u = probs if tanh_val is None else probs * (1.0 - tanh_val * tanh_val)
        grad_u = torch.where(valid.unsqueeze(-1), grad_u, torch.zeros_like(grad_u))
        logits[:, :vocab_size].copy_(grad_u.to(logits.dtype))
        if logits.shape[1] > vocab_size:
            logits[:, vocab_size:].zero_()
    return losses, correct


def _resolve_denom(
    valid_count: torch.Tensor,
    num_items_in_batch: int | float | torch.Tensor | None,
    device: torch.device,
    wide: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync ``(inv_denom, safe_valid)`` with device-side zero guards."""
    valid_wide = valid_count.to(wide)
    has_valid = valid_count > 0
    safe_valid = torch.where(has_valid, valid_wide, torch.ones_like(valid_wide))
    if num_items_in_batch is None:
        denom_raw = valid_wide
    elif isinstance(num_items_in_batch, torch.Tensor):
        denom_raw = num_items_in_batch.to(device=device, dtype=wide)
    else:
        denom_raw = torch.tensor(float(num_items_in_batch), device=device, dtype=wide)
    has_denom = denom_raw > 0
    safe_denom = torch.where(has_denom, denom_raw, torch.ones_like(denom_raw))
    inv_denom = torch.where(has_denom, 1.0 / safe_denom, torch.zeros_like(denom_raw))
    return inv_denom, safe_valid


def _run_chunked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: int | float | torch.Tensor | None,
    chunk_size: int,
    compute_dtype: torch.dtype,
    need_hidden_grad: bool,
    need_weight_grad: bool,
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
    v_pad = _aligned_vocab(vocab_size) if vocab_size % GEMM_ALIGNMENT != 0 else vocab_size
    w_compute = weight.to(compute_dtype).contiguous()
    w_padded = F.pad(w_compute, (0, 0, 0, v_pad - vocab_size)) if v_pad != vocab_size else w_compute
    w_padded_t = w_padded.t()

    valid_mask = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
    valid_count = valid_mask.sum()
    inv_denom, safe_valid = _resolve_denom(valid_count, num_items_in_batch, device, wide)
    has_valid = valid_count > 0

    max_chunk = min(n_rows, chunk_size)
    logits_buf = torch.empty((max_chunk, v_pad), device=device, dtype=compute_dtype)
    chunk_losses = torch.empty((max_chunk,), device=device, dtype=wide) if use_triton else None
    chunk_correct = torch.empty((max_chunk,), device=device, dtype=torch.int32) if use_triton else None

    d_hidden = torch.empty_like(hidden) if need_hidden_grad else None
    # Allocated on the first chunk by a write-only GEMM (beta=0), skipping zero-fill + RMW read on chunk 0.
    d_w_acc: torch.Tensor | None = None
    d_weight: torch.Tensor | None = None

    loss_sum = torch.zeros((), device=device, dtype=wide)
    correct_sum = torch.zeros((), device=device, dtype=wide)

    has_softcap = softcap is not None
    softcap_f = float(softcap) if has_softcap else 1.0
    softcap_log2_f = softcap_f * _LOG2E
    inv_softcap_f = (1.0 / softcap_f) if has_softcap else 1.0
    block_v = _block_v(vocab_size) if use_triton else 0
    stride_aligned = v_pad % 16 == 0
    v_exact = vocab_size == v_pad and block_v > 0 and vocab_size % block_v == 0
    use_ptx_tanh = use_triton and has_softcap and _supports_ptx_tanh_approx(device)
    scale_in_kernel = use_triton and need_any_grad
    single_chunk = n_rows <= chunk_size
    direct_bf16 = (
        scale_in_kernel and compute_dtype == torch.bfloat16 and env_flag("HALO_LCE_DIRECT_BF16", default=True)
    )
    direct_bf16_dh = direct_bf16 and hidden.dtype == torch.bfloat16
    direct_bf16_dw = direct_bf16 and single_chunk and vocab_size == v_pad and weight.dtype == torch.bfloat16

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        c_len = end - start
        h_slice = hidden[start:end]
        h_chunk = (
            h_slice
            if h_slice.dtype == compute_dtype and h_slice.is_contiguous()
            else h_slice.to(compute_dtype).contiguous()
        )
        t_slice = targets[start:end]
        t_chunk = t_slice if t_slice.is_contiguous() else t_slice.contiguous()
        logits_view = logits_buf[:c_len]
        torch.mm(h_chunk, w_padded_t, out=logits_view)

        if use_triton:
            _softcap_ce_chunk_kernel[(c_len,)](
                logits_view,
                t_chunk,
                chunk_losses,
                chunk_correct,
                inv_denom,
                vocab_size,
                v_pad,
                softcap_log2_f,
                inv_softcap_f,
                ignore_index,
                HAS_SOFTCAP=has_softcap,
                WRITE_GRAD=need_any_grad,
                SCALE_GRAD=scale_in_kernel,
                STRIDE_ALIGNED=stride_aligned,
                V_EXACT=v_exact,
                USE_PTX_TANH=use_ptx_tanh,
                BLOCK_V=block_v,
                num_warps=8,
            )
            loss_sum = loss_sum + chunk_losses[:c_len].sum()
            correct_sum = correct_sum + chunk_correct[:c_len].sum(dtype=wide)
        else:
            c_losses, c_correct = _softcap_ce_chunk_eager(
                logits_view, t_chunk, vocab_size, softcap, ignore_index, need_any_grad
            )
            loss_sum = loss_sum + c_losses.sum()
            correct_sum = correct_sum + c_correct.sum(dtype=wide)

        if d_hidden is not None:
            if direct_bf16_dh:
                torch.mm(logits_view, w_padded, out=d_hidden[start:end])
            else:
                d_h_wide = (
                    mm_fp32(logits_view, w_padded)
                    if wide == torch.float32
                    else (logits_view.to(wide) @ w_padded.to(wide))
                )
                d_hidden[start:end] = (
                    d_h_wide.to(hidden.dtype) if scale_in_kernel else (d_h_wide * inv_denom).to(hidden.dtype)
                )
        if need_weight_grad:
            if direct_bf16_dw:
                # Single-chunk bf16 CUDA GEMM accumulates in fp32 on tensor cores and writes bf16 directly,
                # eliminating the 2.95 GiB fp32 d_w_acc allocation, mul_, and fp32->bf16 cast.
                d_weight = torch.mm(logits_view.t(), h_chunk)
            elif d_w_acc is None:
                if wide == torch.float32:
                    d_w_acc = mm_fp32(logits_view.t(), h_chunk)
                else:
                    d_w_acc = logits_view.t().to(wide) @ h_chunk.to(wide)
            elif wide == torch.float32:
                mm_fp32(logits_view.t(), h_chunk, out=d_w_acc)
            else:
                d_w_acc.add_(logits_view.t().to(wide) @ h_chunk.to(wide))

    del logits_buf, w_padded, w_padded_t, w_compute

    if d_w_acc is not None:
        if not scale_in_kernel:
            d_w_acc.mul_(inv_denom)
        d_weight = d_w_acc[:vocab_size].to(weight.dtype).contiguous()
        del d_w_acc

    loss = loss_sum * inv_denom
    token_accuracy = torch.where(has_valid, correct_sum / safe_valid, torch.zeros_like(correct_sum))
    return loss, token_accuracy, d_hidden, d_weight


class _SoftcapCrossEntropyFunction(torch.autograd.Function):
    """Autograd bridge storing only precomputed ``d_hidden`` and (when trainable) ``d_weight``, never ``[N, V]``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        chunk_size: int,
        compute_dtype: torch.dtype,
        grad_enabled: bool,
    ):
        need_hidden_grad = grad_enabled and ctx.needs_input_grad[0]
        need_weight_grad = grad_enabled and ctx.needs_input_grad[1]
        with _autocast_off(hidden.device):
            loss, token_accuracy, d_hidden, d_weight = _run_chunked_softcap_ce(
                hidden,
                weight,
                targets,
                softcap=softcap,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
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
                "fused_softcap_linear_cross_entropy scales large private saved gradients in place and does not "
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
        return out_hidden, out_weight, None, None, None, None, None, None, None


def _resolve_compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    device = hidden.device
    if device.type in ("cuda", "cpu") and torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type)
    if hidden.dtype == weight.dtype:
        return hidden.dtype
    return torch.promote_types(hidden.dtype, weight.dtype)


def fused_softcap_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, token_accuracy)`` for ``softcap(hidden @ weight.T)`` against ``targets``, without materializing
    ``[N, V]`` logits. ``hidden`` is ``[N, H]``, ``weight`` ``[V, H]``, ``targets`` ``[N]``."""
    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"fused_softcap_linear_cross_entropy expects hidden [N, H], weight [V, H], targets [N], got "
            f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if hidden.shape[0] != targets.shape[0] or hidden.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Shape mismatch: hidden={tuple(hidden.shape)}, weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
        )
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive, got {softcap}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if hidden.device.type == "meta":
        return hidden.new_empty((), dtype=torch.float32), hidden.new_empty((), dtype=torch.float32)

    compute_dtype = _resolve_compute_dtype(hidden, weight)
    grad_enabled = torch.is_grad_enabled()
    if not grad_enabled or not (hidden.requires_grad or weight.requires_grad):
        with _autocast_off(hidden.device), torch.no_grad():
            loss, token_accuracy, _, _ = _run_chunked_softcap_ce(
                hidden,
                weight,
                targets,
                softcap=softcap,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
                chunk_size=chunk_size,
                compute_dtype=compute_dtype,
                need_hidden_grad=False,
                need_weight_grad=False,
            )
        return loss, token_accuracy

    return _SoftcapCrossEntropyFunction.apply(
        hidden,
        weight,
        targets,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        compute_dtype,
        grad_enabled,
    )


def warm_softcap_cross_entropy_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    vocab_size: int = _MAX_BLOCK_V,
    softcap: float | None = 30.0,
) -> None:
    """Compile both ``WRITE_GRAD=True`` and ``WRITE_GRAD=False`` Triton CE binaries rank-locally."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_CE_DTYPES:
        return
    block_v = _block_v(vocab_size)
    v_pad = _aligned_vocab(vocab_size) if vocab_size % GEMM_ALIGNMENT != 0 else vocab_size
    stride_aligned = v_pad % 16 == 0
    v_exact = vocab_size == v_pad and vocab_size % block_v == 0
    if v_exact:
        v_warm = block_v
        vocab_warm = block_v
    else:
        v_warm = block_v + (16 if stride_aligned else GEMM_ALIGNMENT)
        vocab_warm = block_v + 1
    n_warm = GEMM_ALIGNMENT
    logits = torch.zeros((n_warm, v_warm), device=device, dtype=dtype)
    targets = torch.zeros((n_warm,), device=device, dtype=torch.long)
    losses = torch.empty((n_warm,), device=device, dtype=torch.float32)
    correct = torch.empty((n_warm,), device=device, dtype=torch.int32)
    inv_denom = torch.ones((), device=device, dtype=torch.float32)
    has_softcap = softcap is not None
    softcap_f = float(softcap) if has_softcap else 1.0
    softcap_log2_f = softcap_f * _LOG2E
    inv_softcap_f = (1.0 / softcap_f) if has_softcap else 1.0
    use_ptx_tanh = _supports_ptx_tanh_approx(device)
    for write_grad in (True, False):
        _softcap_ce_chunk_kernel[(n_warm,)](
            logits,
            targets,
            losses,
            correct,
            inv_denom,
            vocab_warm,
            v_warm,
            softcap_log2_f,
            inv_softcap_f,
            LABEL_IGNORE_INDEX,
            HAS_SOFTCAP=has_softcap,
            WRITE_GRAD=write_grad,
            SCALE_GRAD=write_grad,
            STRIDE_ALIGNED=stride_aligned,
            V_EXACT=v_exact,
            USE_PTX_TANH=use_ptx_tanh,
            BLOCK_V=block_v,
            num_warps=8,
        )
