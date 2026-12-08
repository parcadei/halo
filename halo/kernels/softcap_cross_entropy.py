"""Big-chunk fused linear cross-entropy with optional logit scaling, tanh softcapping, and valid-row compaction.
Skips weight-gradient buffers on frozen heads, avoids fp32 accumulator zero-fills and single-chunk casts, and falls
back to the same chunked math on CPU or when Triton is unavailable."""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, gemm_dtype, mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.pdl import pdl_launch_kwargs, triton_pdl_enabled

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as tl_tanh
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    tl_tanh = None

# Conservative 2 GiB target budget for the chunk logits plane when free VRAM is unknown or tight (e.g. EP8).
_CHUNK_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
# Large-chunk budget used on CUDA when >=4 GiB VRAM headroom remains above the logits buffer (selects C=4096 at V<=262k).
_LARGE_CHUNK_BUDGET_BYTES = int(2.2 * 1024 * 1024 * 1024)
_LARGE_CHUNK_HEADROOM_BYTES = 4 * 1024 * 1024 * 1024
_MIN_FREE_HEADROOM_BYTES = 512 * 1024 * 1024
_BYTES_PER_LOGIT_SLOT = 6
_TRAINABLE_BYTES_PER_LOGIT_SLOT = 3
_MIN_CHUNK_ROWS = 512
_MAX_CHUNK_ROWS = 4096
# Restrict fused head to bf16/fp32 (fp16 overflows unnormalized d_w sums and loses mantissa on V~200k probabilities).
FUSED_CE_DTYPES = (torch.bfloat16, torch.float32)

# Keep potential reuse between the two logit passes for small chunks.
_LOGITS_STREAMING_BYTES = 32 * 1024**2


def _round_down_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1) if value > 0 else 1


# Cached per-device ``(total_bytes, non_torch_bytes, last_tight_alloc)`` baseline so ``_available_cuda_bytes`` avoids
# a ~10-30 ms CUDA driver ``cudaMemGetInfo`` stall on every training step (both when headroom is ample and during
# steady-state tight-VRAM steps), while still refreshing on genuine allocation shifts (>128 MiB) and staying 100%
# capture-safe (never querying the driver while a CUDA stream is capturing).
_cuda_mem_baseline: dict[int, tuple[int, int, int]] = {}
_TIGHT_AVAIL_REFRESH_BYTES = _LARGE_CHUNK_BUDGET_BYTES + _LARGE_CHUNK_HEADROOM_BYTES
_TIGHT_REFRESH_ALLOC_DELTA_BYTES = 128 * 1024 * 1024


def _available_cuda_bytes(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device)
    cached = _cuda_mem_baseline.get(dev_idx)
    if cached is not None:
        total_bytes, non_torch, last_tight_alloc = cached
        est_avail = max(0, total_bytes - non_torch - allocated)
        if est_avail >= _TIGHT_AVAIL_REFRESH_BYTES:
            return est_avail
        if last_tight_alloc >= 0 and abs(allocated - last_tight_alloc) < _TIGHT_REFRESH_ALLOC_DELTA_BYTES:
            return est_avail
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return est_avail
    elif torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    non_torch = max(0, (total_bytes - free_bytes) - reserved)
    avail = free_bytes + max(0, reserved - allocated)
    tight_alloc = allocated if avail < _TIGHT_AVAIL_REFRESH_BYTES else -1
    _cuda_mem_baseline[dev_idx] = (total_bytes, non_torch, tight_alloc)
    return avail


def choose_chunk_size(
    n_rows: int,
    vocab_size: int,
    *,
    needs_w_grad: bool = False,
    elem_bytes: int = 2,
    available_bytes: int | None = None,
) -> int:
    """Adaptive power-of-two token chunk size bounded by ``n_rows``. Uses up to 4096 rows when ``C * V * elem_bytes``
    fits within 2.2 GiB with >=4 GiB free VRAM headroom; otherwise falls back to the conservative 1024/2048 budget."""
    if n_rows <= 0:
        return 0
    safe_vocab = max(vocab_size, 1)
    safe_elem = max(elem_bytes, 1)
    bytes_per_slot = _TRAINABLE_BYTES_PER_LOGIT_SLOT if needs_w_grad else _BYTES_PER_LOGIT_SLOT
    conservative = min(
        _MAX_CHUNK_ROWS, max(_MIN_CHUNK_ROWS, _round_down_pow2(_CHUNK_BUDGET_BYTES // (safe_vocab * bytes_per_slot)))
    )
    if available_bytes is not None:
        max_large = min(_MAX_CHUNK_ROWS, _round_down_pow2(_LARGE_CHUNK_BUDGET_BYTES // (safe_vocab * safe_elem)))
        candidate = max_large
        while candidate > conservative:
            if available_bytes >= candidate * safe_vocab * safe_elem + _LARGE_CHUNK_HEADROOM_BYTES:
                return min(n_rows, candidate)
            candidate //= 2
        chunk = conservative
        while chunk > _MIN_CHUNK_ROWS and available_bytes < chunk * safe_vocab * safe_elem + _MIN_FREE_HEADROOM_BYTES:
            chunk //= 2
        return min(n_rows, chunk)
    return min(n_rows, conservative)


def _block_v(vocab_size: int) -> int:
    if triton is None:
        return 4096
    return max(128, min(4096, triton.next_power_of_2(max(vocab_size, 1))))


_sm90_tanh_cache: dict[int, bool] = {}


def _use_sm90_hw_tanh(device: torch.device) -> bool:
    """Use Hopper+ ``tanh.approx.f32`` PTX (``|err| <= 2e-6``) outside Triton interpret mode."""
    if device.type != "cuda":
        return False
    if os.environ.get("TRITON_INTERPRET", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    if not torch.cuda.is_available():
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _sm90_tanh_cache.get(dev_idx)
    if cached is None:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        cached = major >= 9
        _sm90_tanh_cache[dev_idx] = cached
    return cached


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
    if lm_head._forward_pre_hooks or lm_head._forward_hooks or lm_head._backward_pre_hooks or lm_head._backward_hooks:
        return False
    if lm_head.bias is not None or hasattr(lm_head.weight, "to_local"):
        return False
    if not lm_head.weight.is_cuda or lm_head.weight.dtype not in FUSED_CE_DTYPES:
        return False
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") not in FUSED_CE_DTYPES:
        return False
    return not (
        inputs_embeds is not None and (not inputs_embeds.is_cuda or inputs_embeds.dtype not in FUSED_CE_DTYPES)
    )


if triton is not None:

    @triton.jit
    def _fast_tanh(x, USE_HW_TANH: tl.constexpr):
        if USE_HW_TANH:
            return tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
            )
        return tl_tanh(x)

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
        DIVISIBLE_V: tl.constexpr,
        LOGITS_EVICTION: tl.constexpr,
        USE_HW_TANH: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        log2e: tl.constexpr = 1.4426950408889634
        row_id = tl.program_id(0).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        if row_id < n_rows:
            v_size = tl.multiple_of(vocab_size, 8) if DIVISIBLE_V else vocab_size
            s_logits = tl.multiple_of(stride_logits, 8) if DIVISIBLE_V else stride_logits
            row_offset = row_id * s_logits
            row_ptr = logits_ptr + row_offset
            target = tl.load(targets_ptr + row_id)
            if target == ignore_index:
                tl.store(row_losses_ptr + row_id, 0.0)
                tl.store(row_correct_ptr + row_id, 0)
                tl.store(row_valid_ptr + row_id, 0)
                if WRITE_GRAD:
                    zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                    for v_start in range(0, v_size, BLOCK_V):
                        cols = v_start + tl.arange(0, BLOCK_V)
                        if DIVISIBLE_V:
                            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                        tl.store(row_ptr + cols, zeros, mask=cols < v_size, eviction_policy=LOGITS_EVICTION)
            else:
                row_max = float("-inf")
                row_sum_exp = 0.0
                row_argmax = 0
                for v_start in range(0, v_size, BLOCK_V):
                    cols = v_start + tl.arange(0, BLOCK_V)
                    if DIVISIBLE_V:
                        cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                    mask = cols < v_size
                    z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy=LOGITS_EVICTION).to(tl.float32)
                    if HAS_SOFTCAP:
                        y = softcap * _fast_tanh(z * mult_over_cap, USE_HW_TANH)
                    elif HAS_SCALE:
                        y = z * mult
                    else:
                        y = z
                    y_masked = tl.where(mask, y, float("-inf"))
                    tile_max, tile_argmax_rel = tl.max(y_masked, axis=0, return_indices=True)
                    tile_argmax = v_start + tile_argmax_rel
                    row_argmax = tl.where(tile_max > row_max, tile_argmax, row_argmax)
                    new_max = tl.maximum(row_max, tile_max)
                    has_prev_max = (row_sum_exp > 0.0) & (row_max != float("-inf"))
                    rescale = tl.where(
                        has_prev_max,
                        tl.math.exp2(tl.where(has_prev_max, (row_max - new_max) * log2e, float("-inf"))),
                        0.0,
                    )
                    valid_exp = mask & (new_max != float("-inf"))
                    tile_exp = tl.where(
                        valid_exp,
                        tl.math.exp2(tl.where(valid_exp, (y_masked - new_max) * log2e, float("-inf"))),
                        0.0,
                    )
                    row_sum_exp = row_sum_exp * rescale + tl.sum(tile_exp, axis=0)
                    row_max = new_max

                valid_target = (target >= 0) & (target < v_size)
                target_z = tl.load(row_ptr + target, mask=valid_target, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    target_y = softcap * _fast_tanh(target_z * mult_over_cap, USE_HW_TANH)
                elif HAS_SCALE:
                    target_y = target_z * mult
                else:
                    target_y = target_z
                log_z = row_max + tl.log(row_sum_exp)
                tl.store(row_losses_ptr + row_id, log_z - target_y)
                tl.store(row_correct_ptr + row_id, tl.where(row_argmax.to(tl.int64) == target, 1, 0))
                tl.store(row_valid_ptr + row_id, 1)

                if WRITE_GRAD:
                    for v_start in range(0, v_size, BLOCK_V):
                        cols = v_start + tl.arange(0, BLOCK_V)
                        if DIVISIBLE_V:
                            cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
                        mask = cols < v_size
                        z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy=LOGITS_EVICTION).to(
                            tl.float32
                        )
                        if HAS_SOFTCAP:
                            t = _fast_tanh(z * mult_over_cap, USE_HW_TANH)
                            y = softcap * t
                            d_cap = 1.0 - t * t
                        elif HAS_SCALE:
                            y = z * mult
                            d_cap = 1.0
                        else:
                            y = z
                            d_cap = 1.0
                        prob = tl.math.exp2((y - log_z) * log2e)
                        is_target = cols.to(tl.int64) == target
                        d_y = prob - tl.where(is_target, 1.0, 0.0)
                        d_z = d_y * mult * d_cap
                        tl.store(
                            row_ptr + cols,
                            d_z.to(logits_ptr.dtype.element_ty),
                            mask=mask,
                            eviction_policy=LOGITS_EVICTION,
                        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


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
    logits_eviction: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cur_c, vocab_size = logits_slice.shape
    if logits_eviction is None:
        logits_eviction = "evict_first" if logits_slice.nbytes > _LOGITS_STREAMING_BYTES else ""
    mult = 1.0 if logit_scale is None else float(logit_scale)
    cap = 1.0 if softcap is None else float(softcap)
    mult_over_cap = mult / cap if softcap is not None else mult
    block_v = _block_v(vocab_size)
    num_warps = 8 if block_v >= 2048 else 4
    divisible_v = vocab_size % 8 == 0 and logits_slice.stride(0) % 8 == 0 and logits_slice.data_ptr() % 16 == 0
    use_hw_tanh = _use_sm90_hw_tanh(logits_slice.device)
    use_pdl = triton_pdl_enabled(logits_slice.device)
    pdl = pdl_launch_kwargs(use_pdl)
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
        DIVISIBLE_V=divisible_v,
        LOGITS_EVICTION=logits_eviction,
        USE_HW_TANH=use_hw_tanh,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **pdl,
    )
    return (
        row_losses[:cur_c].sum(),
        row_correct[:cur_c].sum(dtype=torch.int64),
        row_valid[:cur_c].sum(dtype=torch.int64),
    )


class _SoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        valid_idx: torch.Tensor | None,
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
        ctx.n_rows = n_rows
        ctx.hidden_dim = hidden_dim
        ctx.weight_shape = weight.shape
        ctx.device = device
        ctx.hidden_dtype = hidden_2d.dtype
        ctx.weight_dtype = weight.dtype
        ctx._backward_done = False
        ctx.all_ignored = False

        if n_rows == 0:
            loss_sum = hidden_2d.new_zeros((), dtype=torch.float32)
            valid_count = targets_1d.new_zeros((), dtype=torch.int64)
            correct_count = targets_1d.new_zeros((), dtype=torch.int64)
            ctx.all_ignored = True
            ctx.save_for_backward(None, None, None)
            ctx.mark_non_differentiable(valid_count, correct_count)
            return loss_sum, valid_count, correct_count

        compacted = False
        valid_idx_i64: torch.Tensor | None = None
        if valid_idx is not None:
            valid_idx_i64 = valid_idx.to(device=device, dtype=torch.int64).reshape(-1)
            n_valid = valid_idx_i64.shape[0]
            if n_valid == 0:
                loss_sum = hidden_2d.new_zeros((), dtype=torch.float32)
                valid_count = targets_1d.new_zeros((), dtype=torch.int64)
                correct_count = targets_1d.new_zeros((), dtype=torch.int64)
                ctx.all_ignored = True
                ctx.save_for_backward(None, None, None)
                ctx.mark_non_differentiable(valid_count, correct_count)
                return loss_sum, valid_count, correct_count
            if n_valid < n_rows:
                compacted = True
            else:
                valid_idx_i64 = None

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
            if compacted:
                assert valid_idx_i64 is not None
                n_valid = valid_idx_i64.shape[0]
                h_work = h_contig.index_select(0, valid_idx_i64)
                t_work = t_contig.index_select(0, valid_idx_i64)
                pad = (GEMM_ALIGNMENT - (n_valid % GEMM_ALIGNMENT)) % GEMM_ALIGNMENT
                if pad > 0:
                    h_work = F.pad(h_work, (0, 0, 0, pad), value=0.0)
                    t_work = F.pad(t_work, (0, pad), value=ignore_index)
                work_rows = n_valid + pad
            else:
                n_valid = n_rows
                h_work = h_contig
                t_work = t_contig
                work_rows = n_rows

            w_gemm = weight.contiguous() if weight.dtype == compute_dtype else weight.to(compute_dtype).contiguous()
            w_t = w_gemm.t()

            use_triton = triton is not None and device.type == "cuda"
            avail_bytes = _available_cuda_bytes(device) if (chunk_size is None and use_triton) else None
            c_size = (
                choose_chunk_size(
                    work_rows,
                    vocab_size,
                    needs_w_grad=needs_w_grad and use_triton,
                    elem_bytes=compute_dtype.itemsize,
                    available_bytes=avail_bytes,
                )
                if chunk_size is None
                else min(work_rows, max(1, chunk_size))
            )
            logits_buf = torch.empty((c_size, vocab_size), device=device, dtype=compute_dtype)
            d_h_work = torch.empty_like(h_work) if needs_h_grad else None
            single_chunk = work_rows <= c_size
            # Single-chunk trainable heads write d_w directly in weight.dtype; multi-chunk heads use an uninitialized
            # fp32 accumulator overwritten at chunk 0 (beta=0), skipping both zero-fill and single-chunk casts.
            d_w_fp32 = (
                torch.empty((vocab_size, hidden_dim), device=device, dtype=torch.float32)
                if (needs_w_grad and not single_chunk)
                else None
            )
            d_w: torch.Tensor | None = None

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
            for start in range(0, work_rows, c_size):
                end = min(start + c_size, work_rows)
                cur_c = end - start
                h_c = h_work[start:end]
                t_c = t_work[start:end]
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

                if d_h_work is not None:
                    torch.mm(logits_slice, w_gemm, out=d_h_work[start:end])
                if needs_w_grad:
                    if single_chunk:
                        if weight.dtype == compute_dtype:
                            d_w = torch.mm(logits_slice.t(), h_c)
                        else:
                            d_w_tmp = mm_fp32(logits_slice.t(), h_c)
                            d_w = d_w_tmp if weight.dtype == torch.float32 else d_w_tmp.to(weight.dtype)
                    else:
                        assert d_w_fp32 is not None
                        if start == 0:
                            if gemm_dtype(h_c) != torch.float32:
                                torch.mm(logits_slice.t(), h_c, out_dtype=torch.float32, out=d_w_fp32)
                            else:
                                torch.mm(logits_slice.t().float(), h_c.float(), out=d_w_fp32)
                        else:
                            mm_fp32(logits_slice.t(), h_c, out=d_w_fp32)

            del logits_slice, logits_buf
            if d_w_fp32 is not None:
                d_w = d_w_fp32 if weight.dtype == torch.float32 else d_w_fp32.to(weight.dtype)
                del d_w_fp32

        d_h_saved = d_h_work[:n_valid] if (d_h_work is not None and compacted) else d_h_work
        ctx.save_for_backward(d_h_saved, d_w, valid_idx_i64 if compacted else None)
        ctx.mark_non_differentiable(valid_count, correct_count)
        return loss_sum, valid_count, correct_count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss_sum: torch.Tensor, _grad_valid, _grad_correct):
        if ctx._backward_done:
            raise RuntimeError(
                "fused_softcap_linear_cross_entropy scales private saved gradients in place and does not support "
                "retain_graph=True."
            )
        ctx._backward_done = True
        if ctx.all_ignored:
            grad_h = (
                torch.zeros((ctx.n_rows, ctx.hidden_dim), device=ctx.device, dtype=ctx.hidden_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_w = (
                torch.zeros(ctx.weight_shape, device=ctx.device, dtype=ctx.weight_dtype)
                if ctx.needs_input_grad[1]
                else None
            )
            return grad_h, grad_w, None, None, None, None, None, None, None, None, None

        d_h, d_w, valid_idx = ctx.saved_tensors
        scale_f32 = grad_loss_sum.float()
        grad_h = None
        if d_h is not None and ctx.needs_input_grad[0]:
            d_h.mul_(scale_f32.to(d_h.dtype) if d_h.dtype == torch.float64 else scale_f32)
            d_h_cast = d_h if d_h.dtype == ctx.hidden_dtype else d_h.to(ctx.hidden_dtype)
            if valid_idx is not None:
                grad_h = torch.zeros((ctx.n_rows, ctx.hidden_dim), device=d_h_cast.device, dtype=ctx.hidden_dtype)
                grad_h.index_copy_(0, valid_idx, d_h_cast)
            else:
                grad_h = d_h_cast
        grad_w = None
        if d_w is not None and ctx.needs_input_grad[1]:
            d_w.mul_(scale_f32.to(d_w.dtype) if d_w.dtype == torch.float64 else scale_f32)
            grad_w = d_w if d_w.dtype == ctx.weight_dtype else d_w.to(ctx.weight_dtype)
        return grad_h, grad_w, None, None, None, None, None, None, None, None, None


def shift_causal_labels(labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX) -> torch.Tensor:
    """Shift ``labels`` left by one token with ``ignore_index`` at the tail, matching ``ForCausalLMLoss``."""
    return F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()


def resolve_valid_label_indices(
    shift_labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX
) -> torch.Tensor | None:
    """1-D ``int64`` indices of non-ignored positions in flattened ``shift_labels``, or ``None`` when every position
    is valid (no compaction needed). Call before the backbone forward so any CUDA ``nonzero`` sync does not drain a
    deep decoder pipeline."""
    flat = shift_labels.reshape(-1)
    valid_idx = torch.nonzero(flat != ignore_index, as_tuple=False).squeeze(-1)
    if valid_idx.shape[0] == flat.shape[0]:
        return None
    return valid_idx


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
    valid_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, token_accuracy)`` for ``softcap(logit_scale * (hidden_states @ weight.T))`` against aligned
    ``shift_labels``. When ``valid_idx`` holds unique indices of non-ignored rows, compacts hidden states before the
    vocab GEMMs and scatters ``d_hidden`` back; skips ``d_weight`` allocation when ``weight`` is frozen."""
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
    if compute_dtype == torch.float16:
        compute_dtype = torch.float32

    loss_sum, valid_count, correct_count = _SoftcapLinearCE.apply(
        hidden_2d,
        weight,
        targets_1d,
        valid_idx,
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
    if triton is None or device.type != "cuda" or dtype not in FUSED_CE_DTYPES or vocab_size <= 0:
        return
    logits = torch.zeros((2, vocab_size), device=device, dtype=dtype)
    targets = torch.tensor([0, ignore_index], device=device, dtype=torch.int64)
    row_losses = torch.empty((2,), device=device, dtype=torch.float32)
    row_correct = torch.empty((2,), device=device, dtype=torch.int32)
    row_valid = torch.empty((2,), device=device, dtype=torch.int32)
    for write_grad in (True, False):
        for logits_eviction in ("", "evict_first"):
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
                logits_eviction=logits_eviction,
            )
