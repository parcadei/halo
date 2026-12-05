"""Big-chunk Triton softcapped linear cross-entropy for Inkling 2's large vocabulary (V=200058): computes
``softcap * tanh(z / softcap)``, online softmax loss, token accuracy, and un-divided gradients in-place over
1024-row chunks, skipping ``dW`` completely when ``lm_head`` is frozen."""

from __future__ import annotations

import contextlib
import os

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ImportError:
    triton = None
    tl = None
    _tl_tanh = None

FUSED_CE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Chunk rows sized to keep Tensor Cores saturated (~410 MiB scratch at C=1024, V=200058 in bf16).
_LARGE_VOCAB_THRESHOLD = 65536
_LARGE_VOCAB_CHUNK_ROWS = 1024
_SMALL_VOCAB_CHUNK_ROWS = 2048
_MAX_BLOCK_V = 4096
_MIN_BLOCK_V = 128
_LOG2E = tl.constexpr(1.4426950408889634) if triton is not None else 1.4426950408889634
_LN2 = tl.constexpr(0.6931471805599453) if triton is not None else 0.6931471805599453


class SoftcapCESlab:
    """Reusable fixed-shape scratch for one full-vocabulary softcap CE call.

    The logits slab is bounded by ``chunk_rows`` instead of the complete token count. A caller may keep one
    instance beside a CUDA graph so replay reuses head scratch. The slab is single-use until the matching
    autograd backward releases it; a concurrent call falls back to the eager allocation path.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        hidden_dim: int,
        vocab_size: int,
        n_rows: int,
    ) -> None:
        device = torch.device(device)
        if device.type == "meta" or hidden_dim < 0 or vocab_size < 0 or n_rows < 0:
            raise ValueError("SoftcapCESlab dimensions must be non-negative on a real device")
        self.device = device
        self.dtype = dtype
        self.hidden_dim = int(hidden_dim)
        self.vocab_size = int(vocab_size)
        self.n_rows = int(n_rows)
        self.chunk_rows = min(_chunk_rows_for_vocab(vocab_size), self.n_rows)
        v_pad = aligned_vocab_stride(self.vocab_size)
        self.logits = torch.empty((self.chunk_rows, v_pad), device=self.device, dtype=dtype)
        self.row_losses = torch.empty((self.chunk_rows,), device=self.device, dtype=torch.float32)
        self.row_correct = torch.empty((self.chunk_rows,), device=self.device, dtype=torch.float32)
        self._busy = False

    def matches(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        hidden_dim: int,
        vocab_size: int,
        n_rows: int,
    ) -> bool:
        """Return whether this slab can serve a call without changing its math or shape."""
        return (
            not self._busy
            and self.device == device
            and self.dtype == dtype
            and self.hidden_dim == hidden_dim
            and self.vocab_size == vocab_size
            and self.n_rows == n_rows
        )

    def acquire(self) -> None:
        """Mark the slab live until :meth:`release` is called by the matching backward."""
        self._busy = True

    def release(self) -> None:
        """Allow the slab to serve the next call."""
        self._busy = False


def supports_softcap_cross_entropy() -> bool:
    """Whether the Triton backend for softcapped cross-entropy is importable."""
    return triton is not None


def _chunk_rows_for_vocab(vocab_size: int) -> int:
    return _LARGE_VOCAB_CHUNK_ROWS if vocab_size > _LARGE_VOCAB_THRESHOLD else _SMALL_VOCAB_CHUNK_ROWS


def aligned_vocab_stride(vocab_size: int) -> int:
    """Smallest ``GEMM_ALIGNMENT``-aligned row count covering ``vocab_size`` so bf16 cuBLAS stays on Tensor Cores."""
    return ((vocab_size + GEMM_ALIGNMENT - 1) // GEMM_ALIGNMENT) * GEMM_ALIGNMENT


def _block_v_for_vocab(vocab_size: int) -> int:
    return min(_MAX_BLOCK_V, max(_MIN_BLOCK_V, triton.next_power_of_2(max(vocab_size, 1))))


def _align_hint(n: int) -> int:
    if n % 16 == 0:
        return 16
    if n % 8 == 0:
        return 8
    return 1


def _use_sm90_tanh_approx(device: torch.device) -> bool:
    """Use Hopper+ native ``tanh.approx.f32`` inline PTX on SM90+ CUDA outside Triton interpret mode."""
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    if device.type != "cuda" or not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


if triton is not None:

    @triton.jit
    def _tanh_f32(x, USE_PTX_TANH: tl.constexpr):
        if USE_PTX_TANH:
            return tl.inline_asm_elementwise(
                asm="tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                args=[x.to(tl.float32)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        return _tl_tanh(x)

    @triton.jit(
        do_not_specialize=["V", "ignore_index"],
    )
    def _softcap_ce_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        correct_ptr,
        V,
        stride_logits_row,
        softcap,
        inv_softcap,
        ignore_index,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
        STRIDE_ALIGN: tl.constexpr = 1,
        USE_PTX_TANH: tl.constexpr = False,
    ):
        """One token row: online softcapped log-sum-exp, argmax accuracy, and in-place un-divided gradient
        ``(p - 1_y) * (1 - tanh(z / softcap)^2)``."""
        row = tl.program_id(0).to(tl.int64)
        stride_i64 = tl.cast(stride_logits_row, tl.int64)
        if STRIDE_ALIGN > 1:
            stride_i64 = tl.multiple_of(stride_i64, STRIDE_ALIGN)
        row_offset = row * stride_i64
        v_full = (V // BLOCK_V) * BLOCK_V
        y = tl.load(targets_ptr + row).to(tl.int64)

        if y == ignore_index:
            tl.store(loss_ptr + row, 0.0)
            tl.store(correct_ptr + row, 0.0)
            if COMPUTE_GRAD:
                zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                for col0 in range(0, v_full, BLOCK_V):
                    cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                    tl.store(logits_ptr + row_offset + cols, zeros)
                if v_full < V:
                    cols = tl.max_contiguous(tl.multiple_of(v_full + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                    tl.store(logits_ptr + row_offset + cols, zeros, mask=cols < V)
        else:
            row_max = tl.full((), float("-inf"), dtype=tl.float32)
            row_sum_exp = tl.full((), 0.0, dtype=tl.float32)
            row_argmax = tl.full((), 0, dtype=tl.int64)
            softcap_log2 = softcap * _LOG2E

            for col0 in range(0, v_full, BLOCK_V):
                cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                z = tl.load(logits_ptr + row_offset + cols).to(tl.float32)
                capped_log2 = _tanh_f32(z * inv_softcap, USE_PTX_TANH) * softcap_log2
                block_max, block_argmax_rel = tl.max(capped_log2, axis=0, return_indices=True)
                block_argmax = (col0 + block_argmax_rel).to(tl.int64)
                is_new_max = block_max > row_max
                new_max = tl.where(is_new_max, block_max, row_max)
                row_argmax = tl.where(is_new_max, block_argmax, row_argmax)
                rescale = tl.where(row_sum_exp == 0.0, 0.0, tl.exp2(row_max - new_max))
                row_sum_exp = row_sum_exp * rescale + tl.sum(tl.exp2(capped_log2 - new_max), axis=0)
                row_max = new_max

            if v_full < V:
                cols = tl.max_contiguous(tl.multiple_of(v_full + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                col_mask = cols < V
                z = tl.load(logits_ptr + row_offset + cols, mask=col_mask, other=0.0).to(tl.float32)
                capped_log2 = _tanh_f32(z * inv_softcap, USE_PTX_TANH) * softcap_log2
                capped_masked = tl.where(col_mask, capped_log2, float("-inf"))
                block_max, block_argmax_rel = tl.max(capped_masked, axis=0, return_indices=True)
                block_argmax = (v_full + block_argmax_rel).to(tl.int64)
                is_new_max = block_max > row_max
                new_max = tl.where(is_new_max, block_max, row_max)
                row_argmax = tl.where(is_new_max, block_argmax, row_argmax)
                rescale = tl.where(row_sum_exp == 0.0, 0.0, tl.exp2(row_max - new_max))
                row_sum_exp = row_sum_exp * rescale + tl.sum(
                    tl.where(col_mask, tl.exp2(capped_masked - new_max), 0.0),
                    axis=0,
                )
                row_max = new_max

            log2_z = row_max + tl.log2(row_sum_exp)
            log_z = log2_z * _LN2
            z_y = tl.load(logits_ptr + row_offset + y).to(tl.float32)
            capped_y = softcap * _tl_tanh(z_y * inv_softcap)
            tl.store(loss_ptr + row, log_z - capped_y)
            tl.store(correct_ptr + row, tl.where(row_argmax == y, 1.0, 0.0))

            if COMPUTE_GRAD:
                for col0 in range(0, v_full, BLOCK_V):
                    cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                    z = tl.load(logits_ptr + row_offset + cols).to(tl.float32)
                    t = _tanh_f32(z * inv_softcap, USE_PTX_TANH)
                    capped_log2 = t * softcap_log2
                    p = tl.exp2(capped_log2 - log2_z)
                    is_target = cols.to(tl.int64) == y
                    grad = (p - tl.where(is_target, 1.0, 0.0)) * (1.0 - t * t)
                    tl.store(logits_ptr + row_offset + cols, grad.to(logits_ptr.dtype.element_ty))
                if v_full < V:
                    cols = tl.max_contiguous(tl.multiple_of(v_full + tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
                    col_mask = cols < V
                    z = tl.load(logits_ptr + row_offset + cols, mask=col_mask, other=0.0).to(tl.float32)
                    t = _tanh_f32(z * inv_softcap, USE_PTX_TANH)
                    capped_log2 = t * softcap_log2
                    p = tl.exp2(capped_log2 - log2_z)
                    is_target = cols.to(tl.int64) == y
                    grad = (p - tl.where(is_target, 1.0, 0.0)) * (1.0 - t * t)
                    tl.store(logits_ptr + row_offset + cols, grad.to(logits_ptr.dtype.element_ty), mask=col_mask)


def _chunk_softcap_ce_eager(
    logits_view: torch.Tensor,
    targets_chunk: torch.Tensor,
    softcap: float,
    ignore_index: int,
    compute_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 per-chunk softcapped CE overwriting ``logits_view`` in-place with un-divided gradients."""
    z = logits_view.float()
    t = torch.tanh(z / softcap)
    capped = softcap * t
    valid = targets_chunk != ignore_index
    safe_targets = torch.where(valid, targets_chunk, 0)
    log_z = torch.logsumexp(capped, dim=-1)
    target_capped = capped.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_loss = torch.where(valid, log_z - target_capped, 0.0)
    row_correct = (valid & (capped.argmax(dim=-1) == safe_targets)).to(torch.float32)
    if compute_grad:
        probs = torch.exp(capped - log_z.unsqueeze(-1))
        probs.scatter_add_(
            -1,
            safe_targets.unsqueeze(-1),
            torch.where(valid, -1.0, 0.0).unsqueeze(-1),
        )
        grad = torch.where(valid.unsqueeze(-1), probs * (1.0 - t * t), 0.0)
        logits_view.copy_(grad.to(logits_view.dtype))
    return row_loss.sum(), row_correct.sum()


def _write_first_chunk_dw(a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor) -> None:
    """Write ``a @ b`` directly into an uninitialized fp32 slice ``dst`` without an initial zero-fill pass."""
    if b.is_cuda and b.dtype in (torch.bfloat16, torch.float16):
        torch.mm(a.to(b.dtype), b, out_dtype=torch.float32, out=dst)
    else:
        torch.mm(a.float(), b.float(), out=dst)


class _SoftcapLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        valid_idx: torch.Tensor | None,
        vocab_size: int,
        softcap: float,
        ignore_index: int,
        num_items_in_batch: int | torch.Tensor | None,
        compute_dtype: torch.dtype,
        compute_d_hidden: bool,
        compute_d_weight: bool,
        slab: SoftcapCESlab | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = hidden_states.device
        b_size, s_size, hidden_dim = hidden_states.shape
        weight_rows = weight.shape[0]
        ctx.hidden_shape = hidden_states.shape
        ctx.hidden_dtype = hidden_states.dtype
        ctx.weight_dtype = weight.dtype
        ctx.weight_rows = weight_rows

        if b_size == 0 or s_size <= 1 or vocab_size == 0:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(None, None, None, token_accuracy)
            ctx.mark_non_differentiable(token_accuracy)
            return loss, token_accuracy

        hidden_shift = hidden_states[:, :-1, :].reshape(-1, hidden_dim)
        target_shift = labels[:, 1:].reshape(-1).to(device=device, dtype=torch.int64)
        n_shift = hidden_shift.shape[0]

        compact_idx: torch.Tensor | None = None
        if valid_idx is not None:
            idx = valid_idx.to(device=device, dtype=torch.int64)
            n_valid = idx.numel()
            if n_valid == 0:
                loss = torch.zeros((), device=device, dtype=torch.float32)
                token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
                ctx.save_for_backward(None, None, None, token_accuracy)
                ctx.mark_non_differentiable(token_accuracy)
                return loss, token_accuracy
            if n_valid < n_shift:
                compact_idx = idx
                work_hidden = hidden_shift.index_select(0, compact_idx)
                work_targets = target_shift.index_select(0, compact_idx)
                n_work = n_valid
            else:
                work_hidden = hidden_shift
                work_targets = target_shift
                n_work = n_shift
        else:
            work_hidden = hidden_shift
            work_targets = target_shift
            n_work = n_shift

        chunk_rows = min(_chunk_rows_for_vocab(vocab_size), n_work)
        v_pad = aligned_vocab_stride(vocab_size)
        # Split unaligned vocab (e.g. V=200058 -> 200056 + 2) so 99.999% of GEMM FLOPs stay GEMM_ALIGNMENT-aligned
        # on Tensor Cores with zero weight copy and without touching any padded weight rows >= vocab_size.
        v_main = (vocab_size // GEMM_ALIGNMENT) * GEMM_ALIGNMENT
        split_tail = 0 < v_main < vocab_size
        use_triton = (
            triton is not None and hidden_states.is_cuda and weight.is_cuda and compute_dtype in FUSED_CE_DTYPES
        )
        compute_any_grad = compute_d_hidden or compute_d_weight
        active_slab = None
        if (
            slab is not None
            and not compute_d_weight
            and slab.matches(
                device=device,
                dtype=compute_dtype,
                hidden_dim=hidden_dim,
                vocab_size=vocab_size,
                n_rows=n_work,
            )
        ):
            active_slab = slab
            active_slab.acquire()
            chunk_rows = min(active_slab.chunk_rows, n_work)
        ctx.slab = active_slab
        autocast_ctx = (
            torch.autocast(device.type, enabled=False) if device.type in ("cuda", "cpu") else contextlib.nullcontext()
        )

        with autocast_ctx:
            weight_slice = weight[:vocab_size]
            weight_proj = weight_slice if weight_slice.dtype == compute_dtype else weight_slice.to(compute_dtype)
            if not weight_proj.is_contiguous():
                weight_proj = weight_proj.contiguous()
            weight_proj_t = weight_proj.t()
            weight_main = weight_proj[:v_main] if split_tail else weight_proj
            weight_main_t = weight_main.t()
            weight_tail = weight_proj[v_main:vocab_size] if split_tail else None
            weight_tail_t = weight_tail.t() if weight_tail is not None else None
            logits_buf = (
                active_slab.logits
                if active_slab is not None
                else torch.empty((chunk_rows, v_pad), device=device, dtype=compute_dtype)
            )
            # A retained backward can read this after another forward reuses the slab.
            d_hidden_unscaled = (
                torch.empty((n_work, hidden_dim), device=device, dtype=compute_dtype) if compute_d_hidden else None
            )
            d_weight_fp32 = (
                torch.empty((vocab_size, hidden_dim), device=device, dtype=torch.float32)
                if (compute_d_weight and split_tail)
                else None
            )

            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            correct_sum = torch.zeros((), device=device, dtype=torch.float32)

            if use_triton:
                row_losses = (
                    active_slab.row_losses
                    if active_slab is not None
                    else torch.empty((chunk_rows,), device=device, dtype=torch.float32)
                )
                row_correct = (
                    active_slab.row_correct
                    if active_slab is not None
                    else torch.empty((chunk_rows,), device=device, dtype=torch.float32)
                )
                block_v = _block_v_for_vocab(vocab_size)
                num_warps = 8 if block_v >= 1024 else 4
                stride_align = _align_hint(logits_buf.stride(0))
                use_ptx_tanh = _use_sm90_tanh_approx(device)

            logits_view = None
            for lo in range(0, n_work, chunk_rows):
                hi = min(lo + chunk_rows, n_work)
                c = hi - lo
                h_chunk = work_hidden[lo:hi]
                if h_chunk.dtype != compute_dtype:
                    h_chunk = h_chunk.to(compute_dtype)
                elif not h_chunk.is_contiguous():
                    h_chunk = h_chunk.contiguous()
                t_chunk = work_targets[lo:hi].contiguous()
                logits_view = logits_buf[:c, :vocab_size]
                if split_tail:
                    torch.mm(h_chunk, weight_main_t, out=logits_buf[:c, :v_main])
                    torch.mm(h_chunk, weight_tail_t, out=logits_buf[:c, v_main:vocab_size])
                else:
                    torch.mm(h_chunk, weight_proj_t, out=logits_view)

                if use_triton:
                    _softcap_ce_fwd_bwd_kernel[(c,)](
                        logits_view,
                        t_chunk,
                        row_losses,
                        row_correct,
                        vocab_size,
                        logits_buf.stride(0),
                        softcap,
                        1.0 / softcap,
                        ignore_index,
                        COMPUTE_GRAD=compute_any_grad,
                        BLOCK_V=block_v,
                        STRIDE_ALIGN=stride_align,
                        USE_PTX_TANH=use_ptx_tanh,
                        num_warps=num_warps,
                    )
                    loss_sum.add_(row_losses[:c].sum())
                    correct_sum.add_(row_correct[:c].sum())
                else:
                    chunk_loss, chunk_correct = _chunk_softcap_ce_eager(
                        logits_view,
                        t_chunk,
                        softcap,
                        ignore_index,
                        compute_any_grad,
                    )
                    loss_sum.add_(chunk_loss)
                    correct_sum.add_(chunk_correct)

                if compute_d_hidden:
                    if split_tail:
                        torch.mm(logits_buf[:c, :v_main], weight_main, out=d_hidden_unscaled[lo:hi])
                        d_hidden_unscaled[lo:hi].addmm_(logits_buf[:c, v_main:vocab_size], weight_tail)
                    else:
                        torch.mm(logits_view, weight_proj, out=d_hidden_unscaled[lo:hi])
                if compute_d_weight:
                    if split_tail:
                        if lo == 0:
                            _write_first_chunk_dw(logits_buf[:c, :v_main].t(), h_chunk, d_weight_fp32[:v_main])
                            _write_first_chunk_dw(
                                logits_buf[:c, v_main:vocab_size].t(), h_chunk, d_weight_fp32[v_main:vocab_size]
                            )
                        else:
                            mm_fp32(logits_buf[:c, :v_main].t(), h_chunk, out=d_weight_fp32[:v_main])
                            mm_fp32(
                                logits_buf[:c, v_main:vocab_size].t(), h_chunk, out=d_weight_fp32[v_main:vocab_size]
                            )
                    elif lo == 0:
                        d_weight_fp32 = mm_fp32(logits_view.t(), h_chunk)
                    else:
                        mm_fp32(logits_view.t(), h_chunk, out=d_weight_fp32)

            del logits_view, logits_buf

            if valid_idx is not None:
                valid_count = torch.full((), float(n_work), device=device, dtype=torch.float32)
            else:
                valid_count = (target_shift != ignore_index).sum().to(torch.float32)
            if num_items_in_batch is None:
                denom = valid_count
            elif isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=device, dtype=torch.float32)
            else:
                denom = torch.full((), float(num_items_in_batch), device=device, dtype=torch.float32)

            # Device-side zero guard: zero host sync and zero NaN when all labels are ignored or denom == 0.
            safe_inv_denom = torch.where(denom > 0, 1.0 / torch.where(denom > 0, denom, 1.0), 0.0)
            safe_inv_valid = torch.where(valid_count > 0, 1.0 / torch.where(valid_count > 0, valid_count, 1.0), 0.0)
            loss = loss_sum * safe_inv_denom
            token_accuracy = correct_sum * safe_inv_valid

        ctx.save_for_backward(d_hidden_unscaled, d_weight_fp32, compact_idx, safe_inv_denom)
        ctx.mark_non_differentiable(token_accuracy)
        if active_slab is not None and not compute_any_grad:
            active_slab.release()
            ctx.slab = None
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_accuracy: torch.Tensor | None):
        d_hidden_unscaled, d_weight_fp32, compact_idx, safe_inv_denom = ctx.saved_tensors
        slab = getattr(ctx, "slab", None)
        scale = grad_loss.to(torch.float32) * safe_inv_denom
        b_size, s_size, hidden_dim = ctx.hidden_shape

        d_hidden = None
        if ctx.needs_input_grad[0]:
            d_hidden = torch.zeros(ctx.hidden_shape, device=grad_loss.device, dtype=ctx.hidden_dtype)
            if d_hidden_unscaled is not None and b_size > 0 and s_size > 1:
                scaled_dh = (d_hidden_unscaled.float() * scale).to(ctx.hidden_dtype)
                if compact_idx is not None:
                    flat_idx = compact_idx + torch.div(compact_idx, s_size - 1, rounding_mode="floor")
                    d_hidden.view(-1, hidden_dim).index_copy_(0, flat_idx, scaled_dh)
                else:
                    d_hidden[:, :-1, :] = scaled_dh.view(b_size, s_size - 1, hidden_dim)

        d_weight = None
        if ctx.needs_input_grad[1]:
            if d_weight_fp32 is not None:
                scaled_dw = (d_weight_fp32 * scale).to(ctx.weight_dtype)
                if scaled_dw.shape[0] == ctx.weight_rows:
                    d_weight = scaled_dw
                else:
                    d_weight = torch.zeros(
                        (ctx.weight_rows, hidden_dim), device=grad_loss.device, dtype=ctx.weight_dtype
                    )
                    d_weight[: scaled_dw.shape[0]] = scaled_dw
            else:
                d_weight = torch.zeros((ctx.weight_rows, hidden_dim), device=grad_loss.device, dtype=ctx.weight_dtype)

        if slab is not None:
            slab.release()
            ctx.slab = None
        return d_hidden, d_weight, None, None, None, None, None, None, None, None, None, None


def softcap_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softcap: float,
    *,
    vocab_size: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | torch.Tensor | None = None,
    valid_idx: torch.Tensor | None = None,
    slab: SoftcapCESlab | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shifted softcapped LM-head cross-entropy ``(loss, token_accuracy)`` over ``hidden_states`` ``[B, S, H]``,
    ``weight`` ``[W_V, H]``, and ``labels`` ``[B, S]`` with logical ``vocab_size <= W_V`` and
    ``softcap * tanh(z / softcap)``. When ``valid_idx`` lists the non-ignored shifted token indices, ignored rows skip
    all LM-head GEMMs and CE work."""
    if softcap <= 0:
        raise ValueError(f"softcap must be positive, got {softcap}")
    logical_v = weight.shape[0] if vocab_size is None else int(vocab_size)
    if logical_v < 0 or logical_v > weight.shape[0]:
        raise ValueError(f"vocab_size must be in [0, {weight.shape[0]}], got {logical_v}")
    if (
        hidden_states.device.type in ("cuda", "cpu")
        and torch.is_autocast_enabled(hidden_states.device.type)
        and hidden_states.dtype != torch.float64
    ):
        compute_dtype = torch.get_autocast_dtype(hidden_states.device.type)
    else:
        compute_dtype = hidden_states.dtype
    # Capture grad mode before Function.apply, as autograd disables grad inside Function.forward.
    grad_enabled = torch.is_grad_enabled()
    compute_d_hidden = grad_enabled and hidden_states.requires_grad
    compute_d_weight = grad_enabled and weight.requires_grad
    return _SoftcapLinearCrossEntropy.apply(
        hidden_states,
        weight,
        labels,
        valid_idx,
        logical_v,
        float(softcap),
        int(ignore_index),
        num_items_in_batch,
        compute_dtype,
        compute_d_hidden,
        compute_d_weight,
        slab,
    )


def warm_softcap_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    softcap: float,
) -> None:
    """Compile the softcapped CE kernel for ``dtype`` at the ``BLOCK_V`` that ``vocab_size`` uses. Rank-local."""
    if triton is None or device.type != "cuda" or dtype not in FUSED_CE_DTYPES:
        return
    sample_vocab = min(vocab_size, _MAX_BLOCK_V)
    hidden = torch.zeros((1, 2, 16), device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros((sample_vocab, 16), device=device, dtype=dtype)
    labels = torch.tensor([[0, 0]], device=device, dtype=torch.long)
    loss, _ = softcap_linear_cross_entropy(hidden, weight, labels, softcap)
    torch.autograd.grad(loss, hidden)
