"""Single-pass Triton sink rescaling and deterministic sink-gradient reduction for Hopper FlashAttention-3/2."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_BWD_CHUNK_ROWS = 256
# Finite float32 floor separating real LSE values from -inf empty-row sentinels.
_FINITE_LSE_FLOOR = -3.4e38


def _to_4d_views(out: torch.Tensor, lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    """Normalize dense ``[B, S, H, D]`` / ``[B, H, S]`` and varlen ``[T, H, D]`` / ``[H, T]`` to 4-D/3-D views."""
    if out.ndim == 4:
        batch, seq, heads, head_dim = out.shape
        if lse.ndim != 3 or lse.shape != (batch, heads, seq):
            raise ValueError(f"Expected dense lse shape {(batch, heads, seq)}, got {tuple(lse.shape)}")
        return out, lse, batch, seq, heads, head_dim
    if out.ndim == 3:
        tokens, heads, head_dim = out.shape
        if lse.ndim != 2 or lse.shape != (heads, tokens):
            raise ValueError(f"Expected varlen lse shape {(heads, tokens)}, got {tuple(lse.shape)}")
        return out.unsqueeze(0), lse.unsqueeze(0), 1, tokens, heads, head_dim
    raise ValueError(f"Unsupported attention output rank {out.ndim} for sink rescaling")


def sink_rescale_fwd_torch(
    out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for ``O_sink = sigmoid(lse - s) * O`` and ``lse_sink = logaddexp(lse, s)``, guarding
    ``lse == -inf`` rows against ``0 * NaN``."""
    out_4d, lse_3d, _, _, _, _ = _to_4d_views(out, lse)
    sink_fp32 = sink.float().view(1, -1, 1)
    lse_fp32 = lse_3d.float()
    finite = torch.isfinite(lse_fp32)
    safe_lse = torch.where(finite, lse_fp32, sink_fp32)
    lse_sink_3d = torch.where(finite, torch.logaddexp(safe_lse, sink_fp32), sink_fp32)
    gate = torch.where(finite, torch.sigmoid(safe_lse - sink_fp32), torch.zeros_like(safe_lse))
    gate_4d = gate.transpose(1, 2).unsqueeze(-1)
    out_fp32 = torch.where(finite.transpose(1, 2).unsqueeze(-1), out_4d.float() * gate_4d, 0.0)
    out_sink_4d = out_fp32.to(out.dtype)
    if out.ndim == 3:
        return out_sink_4d.squeeze(0), lse_sink_3d.squeeze(0)
    return out_sink_4d, lse_sink_3d


def sink_rescale_grad_s_torch(
    dout_sink: torch.Tensor, out_sink: torch.Tensor, lse_sink: torch.Tensor, sink: torch.Tensor
) -> torch.Tensor:
    """Exact fp32 reference for ``ds = -sum((1 - g) * <dO_sink, O_sink>)`` where ``1 - g = exp(s - lse_sink)``."""
    dout_4d, lse_3d, _, _, _, _ = _to_4d_views(dout_sink, lse_sink)
    out_4d = out_sink.unsqueeze(0) if out_sink.ndim == 3 else out_sink
    sink_fp32 = sink.float().view(1, -1, 1)
    lse_fp32 = lse_3d.float()
    finite = torch.isfinite(lse_fp32)
    p_sink = torch.where(finite, torch.exp((sink_fp32 - torch.where(finite, lse_fp32, sink_fp32)).clamp(max=0.0)), 0.0)
    # [B, S, H, D] -> dot over D -> [B, H, S]
    dot = (dout_4d.float() * out_4d.float()).sum(dim=-1).transpose(1, 2)
    ds = -(p_sink * dot).sum(dim=(0, 2))
    return ds.to(sink.dtype)


if triton is not None:

    @triton.jit
    def _sink_rescale_fwd_kernel(
        out_ptr,
        lse_ptr,
        sink_ptr,
        out_sink_ptr,
        lse_sink_ptr,
        seq_len,
        head_dim,
        stride_o_b,
        stride_o_s,
        stride_o_h,
        stride_o_d,
        stride_l_b,
        stride_l_h,
        stride_l_s,
        stride_os_b,
        stride_os_s,
        stride_os_h,
        stride_os_d,
        stride_ls_b,
        stride_ls_h,
        stride_ls_s,
        BLOCK_D: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        seq_i64 = tl.cast(seq_len, tl.int64)
        b = pid_bs // seq_i64
        s = pid_bs - b * seq_i64

        l_off = b * stride_l_b + pid_h * stride_l_h + s * stride_l_s
        lse_val = tl.load(lse_ptr + l_off).to(tl.float32)
        sink_val = tl.load(sink_ptr + pid_h).to(tl.float32)

        is_finite = (lse_val == lse_val) & (lse_val > _FINITE_LSE_FLOOR)
        safe_lse = tl.where(is_finite, lse_val, sink_val)
        m = tl.maximum(safe_lse, sink_val)
        lse_sink = tl.where(is_finite, m + tl.log(1.0 + tl.exp(-tl.abs(safe_lse - sink_val))), sink_val)
        gate = tl.where(is_finite, tl.sigmoid(safe_lse - sink_val), 0.0)

        ls_off = b * stride_ls_b + pid_h * stride_ls_h + s * stride_ls_s
        tl.store(lse_sink_ptr + ls_off, lse_sink)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < head_dim
        o_base = b * stride_o_b + s * stride_o_s + pid_h * stride_o_h
        os_base = b * stride_os_b + s * stride_os_s + pid_h * stride_os_h
        o_val = tl.load(out_ptr + o_base + d_offs.to(tl.int64) * stride_o_d, mask=d_mask, other=0.0).to(tl.float32)
        o_sink = tl.where(is_finite, gate * o_val, 0.0)
        tl.store(
            out_sink_ptr + os_base + d_offs.to(tl.int64) * stride_os_d,
            o_sink.to(out_sink_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _sink_rescale_bwd_ds_kernel(
        dout_ptr,
        out_sink_ptr,
        lse_sink_ptr,
        sink_ptr,
        partial_ptr,
        total_rows,
        seq_len,
        head_dim,
        stride_do_b,
        stride_do_s,
        stride_do_h,
        stride_do_d,
        stride_os_b,
        stride_os_s,
        stride_os_h,
        stride_os_d,
        stride_ls_b,
        stride_ls_h,
        stride_ls_s,
        stride_p_c,
        stride_p_h,
        CHUNK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_c_i32 = tl.program_id(0)
        pid_c = pid_c_i32.to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        seq_i64 = tl.cast(seq_len, tl.int64)
        row_start = pid_c * CHUNK_ROWS
        row_count = tl.minimum(CHUNK_ROWS, total_rows - pid_c_i32 * CHUNK_ROWS)

        sink_val = tl.load(sink_ptr + pid_h).to(tl.float32)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < head_dim
        d_i64 = d_offs.to(tl.int64)

        acc = 0.0
        for step in range(0, row_count):
            row = row_start + step.to(tl.int64)
            b = row // seq_i64
            s = row - b * seq_i64
            ls_off = b * stride_ls_b + pid_h * stride_ls_h + s * stride_ls_s
            lse_sink = tl.load(lse_sink_ptr + ls_off).to(tl.float32)
            is_finite = (lse_sink == lse_sink) & (lse_sink > _FINITE_LSE_FLOOR)
            diff = tl.minimum(sink_val - tl.where(is_finite, lse_sink, sink_val), 0.0)
            p_sink = tl.where(is_finite, tl.exp(diff), 0.0)

            do_base = b * stride_do_b + s * stride_do_s + pid_h * stride_do_h
            os_base = b * stride_os_b + s * stride_os_s + pid_h * stride_os_h
            do_val = tl.load(dout_ptr + do_base + d_i64 * stride_do_d, mask=d_mask, other=0.0).to(tl.float32)
            os_val = tl.load(out_sink_ptr + os_base + d_i64 * stride_os_d, mask=d_mask, other=0.0).to(tl.float32)
            dot = tl.sum(do_val * os_val, axis=0)
            acc = acc - p_sink * dot

        tl.store(partial_ptr + pid_c * stride_p_c + pid_h * stride_p_h, acc)


def sink_rescale_fwd(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass sink rescaling: ``(O_sink, lse_sink)`` via Triton on CUDA, exact torch fallback off CUDA."""
    if triton is None or not out.is_cuda:
        return sink_rescale_fwd_torch(out, lse, sink)
    out_4d, lse_3d, batch, seq, heads, head_dim = _to_4d_views(out, lse)
    total_rows = batch * seq
    out_sink_4d = torch.empty_like(out_4d)
    lse_sink_3d = torch.empty_like(lse_3d, dtype=torch.float32)
    if total_rows == 0:
        return (out_sink_4d.squeeze(0), lse_sink_3d.squeeze(0)) if out.ndim == 3 else (out_sink_4d, lse_sink_3d)
    block_d = triton.next_power_of_2(head_dim)
    sink_contig = sink.contiguous()
    _sink_rescale_fwd_kernel[(total_rows, heads)](
        out_4d,
        lse_3d,
        sink_contig,
        out_sink_4d,
        lse_sink_3d,
        seq,
        head_dim,
        out_4d.stride(0),
        out_4d.stride(1),
        out_4d.stride(2),
        out_4d.stride(3),
        lse_3d.stride(0),
        lse_3d.stride(1),
        lse_3d.stride(2),
        out_sink_4d.stride(0),
        out_sink_4d.stride(1),
        out_sink_4d.stride(2),
        out_sink_4d.stride(3),
        lse_sink_3d.stride(0),
        lse_sink_3d.stride(1),
        lse_sink_3d.stride(2),
        BLOCK_D=block_d,
    )
    if out.ndim == 3:
        return out_sink_4d.squeeze(0), lse_sink_3d.squeeze(0)
    return out_sink_4d, lse_sink_3d


def sink_rescale_grad_s(
    dout_sink: torch.Tensor, out_sink: torch.Tensor, lse_sink: torch.Tensor, sink: torch.Tensor
) -> torch.Tensor:
    """Deterministic two-stage fp32 sink gradient ``ds = -sum((1 - g) * <dO_sink, O_sink>)``."""
    if triton is None or not dout_sink.is_cuda:
        return sink_rescale_grad_s_torch(dout_sink, out_sink, lse_sink, sink)
    dout_4d, lse_3d, batch, seq, heads, head_dim = _to_4d_views(dout_sink, lse_sink)
    out_4d = out_sink.unsqueeze(0) if out_sink.ndim == 3 else out_sink
    total_rows = batch * seq
    if total_rows == 0:
        return torch.zeros_like(sink)
    num_chunks = (total_rows + _BWD_CHUNK_ROWS - 1) // _BWD_CHUNK_ROWS
    partial = torch.empty((num_chunks, heads), device=dout_sink.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(head_dim)
    sink_contig = sink.contiguous()
    _sink_rescale_bwd_ds_kernel[(num_chunks, heads)](
        dout_4d,
        out_4d,
        lse_3d,
        sink_contig,
        partial,
        total_rows,
        seq,
        head_dim,
        dout_4d.stride(0),
        dout_4d.stride(1),
        dout_4d.stride(2),
        dout_4d.stride(3),
        out_4d.stride(0),
        out_4d.stride(1),
        out_4d.stride(2),
        out_4d.stride(3),
        lse_3d.stride(0),
        lse_3d.stride(1),
        lse_3d.stride(2),
        partial.stride(0),
        partial.stride(1),
        CHUNK_ROWS=_BWD_CHUNK_ROWS,
        BLOCK_D=block_d,
    )
    return partial.sum(dim=0).to(sink.dtype)
