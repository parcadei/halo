"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output columns per program: a multiple of both formats' block sizes (16, 32) that divides 2304 and 4608.
FUSED_DEQUANT_BLOCK = 256
# Output rows per program: 8 rows x 256 cols cuts CTA launches 8x while keeping register pressure under 48/thread.
_DEQUANT_BLOCK_N = 8
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """Branchless IEEE-754 fp32 bit assembly for each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    Bit-identical to eager decode, including -0.0 (0x80000000) for code 8."""
    mag = code & 7
    mag_bits = tl.where(mag == 0, 0, 0x3F000000 + tl.where(mag >= 2, mag << 22, 0))
    value = mag_bits.to(tl.float32, bitcast=True)
    # A multiply by the sign, as eager applies it: code 8 is -0.0.
    return value * tl.where(code >= 8, -1.0, 1.0)


@triton.jit
def _nvfp4_dequant_tile(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    row0,
    col0,
    rows_per_scale,
    total_rows,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = row0 + tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < total_rows

    packed_cols = col0 // 2 + tl.arange(0, BLOCK_K // 2)
    packed = tl.load(data_ptr + rows[:, None] * (K // 2) + packed_cols[None, :], mask=row_mask, other=0).to(tl.int32)
    elements = tl.reshape(
        tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)),
        [BLOCK_N * (BLOCK_K // 16), 16],
    )

    scale_cols = col0 // 16 + tl.arange(0, BLOCK_K // 16)
    scales = tl.load(scales_ptr + rows[:, None] * (K // 16) + scale_cols[None, :], mask=row_mask).to(tl.float32)
    g_scale = tl.load(global_ptr + (rows // rows_per_scale)[:, None], mask=row_mask, other=0.0)
    scales = mul_rn(scales, g_scale)
    out = tl.reshape(
        mul_rn(elements, tl.reshape(scales, [BLOCK_N * (BLOCK_K // 16), 1])),
        [BLOCK_N, BLOCK_K],
    )

    out_cols = col0 + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + rows[:, None] * K + out_cols[None, :], out.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _mxfp8_dequant_tile(
    data_ptr,
    scales_ptr,
    out_ptr,
    row0,
    col0,
    total_rows,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = row0 + tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < total_rows

    cols = col0 + tl.arange(0, BLOCK_K)
    elements = tl.load(data_ptr + rows[:, None] * K + cols[None, :], mask=row_mask).to(tl.float32)

    scale_cols = col0 // 32 + tl.arange(0, BLOCK_K // 32)
    codes = tl.load(scales_ptr + rows[:, None] * (K // 32) + scale_cols[None, :], mask=row_mask, other=0).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(
        mul_rn(
            tl.reshape(elements, [BLOCK_N * (BLOCK_K // 32), 32]),
            tl.reshape(scales, [BLOCK_N * (BLOCK_K // 32), 1]),
        ),
        [BLOCK_N, BLOCK_K],
    )
    tl.store(out_ptr + rows[:, None] * K + cols[None, :], out.to(tl.bfloat16), mask=row_mask)


# One binary per ``(K, HAS_OFFS)``: a one-expert slice hands in a different row count, a 1-row group or scales/global
# off 16-byte alignment, and none of them compiles another.
@triton.jit(
    do_not_specialize=["rows_per_scale", "total_rows", "rows_per_expert", "num_experts"],
    do_not_specialize_on_alignment=["global_ptr", "scales_ptr", "offs_ptr"],
)
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    offs_ptr,
    rows_per_scale,
    total_rows,
    rows_per_expert,
    num_experts,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_OFFS: tl.constexpr = False,
):
    """Rows ``[row0, row0 + BLOCK_N)`` of ``[E * N, K]``, columns ``[col0, col0 + BLOCK_K)``: low nibble first, a fp8
    scale per 16 elements times the fp32 global scale of each row's group (``rows_per_scale`` rows each, contiguous
    ``[E, G]``), skipping CTAs whose expert range received zero tokens when ``HAS_OFFS`` is enabled."""
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_N
    col0 = tl.program_id(1) * BLOCK_K
    if HAS_OFFS:
        e_lo = row0 // rows_per_expert
        e_hi = tl.minimum((row0 + BLOCK_N - 1) // rows_per_expert, num_experts - 1)
        tok_start = tl.load(offs_ptr + (e_lo - 1), mask=e_lo > 0, other=0)
        tok_end = tl.load(offs_ptr + e_hi)
        if tok_start != tok_end:
            _nvfp4_dequant_tile(
                data_ptr,
                scales_ptr,
                global_ptr,
                out_ptr,
                row0,
                col0,
                rows_per_scale,
                total_rows,
                K,
                BLOCK_N,
                BLOCK_K,
            )
    else:
        _nvfp4_dequant_tile(
            data_ptr,
            scales_ptr,
            global_ptr,
            out_ptr,
            row0,
            col0,
            rows_per_scale,
            total_rows,
            K,
            BLOCK_N,
            BLOCK_K,
        )


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(
    do_not_specialize=["total_rows", "rows_per_expert", "num_experts"],
    do_not_specialize_on_alignment=["scales_ptr", "offs_ptr"],
)
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    out_ptr,
    offs_ptr,
    total_rows,
    rows_per_expert,
    num_experts,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_OFFS: tl.constexpr = False,
):
    """Rows ``[row0, row0 + BLOCK_N)`` of ``[E * N, K]``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN
    for code 255, skipping CTAs whose expert range received zero tokens when ``HAS_OFFS`` is enabled."""
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_N
    col0 = tl.program_id(1) * BLOCK_K
    if HAS_OFFS:
        e_lo = row0 // rows_per_expert
        e_hi = tl.minimum((row0 + BLOCK_N - 1) // rows_per_expert, num_experts - 1)
        tok_start = tl.load(offs_ptr + (e_lo - 1), mask=e_lo > 0, other=0)
        tok_end = tl.load(offs_ptr + e_hi)
        if tok_start != tok_end:
            _mxfp8_dequant_tile(data_ptr, scales_ptr, out_ptr, row0, col0, total_rows, K, BLOCK_N, BLOCK_K)
    else:
        _mxfp8_dequant_tile(data_ptr, scales_ptr, out_ptr, row0, col0, total_rows, K, BLOCK_N, BLOCK_K)


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. When cumulative ``int32`` token offsets ``offs`` of length ``E`` are provided, experts with zero routed
    tokens are skipped in-kernel without any host sync. Raises off :func:`supports_fused_dequant`."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    total_rows = num_experts * rows_per_expert
    if total_rows == 0:
        return out
    use_offs = offs is not None and offs.device == data.device and offs.numel() == num_experts
    if use_offs:
        offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    else:
        offs_i32 = data
    grid = (triton.cdiv(total_rows, _DEQUANT_BLOCK_N), in_features // FUSED_DEQUANT_BLOCK)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        global_scale_f32 = (
            global_scale
            if global_scale.dtype == torch.float32 and global_scale.is_contiguous()
            else global_scale.float().contiguous()
        )
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale_f32,
            out,
            offs_i32,
            rows_per_expert // scale_groups,
            total_rows,
            rows_per_expert,
            num_experts,
            K=in_features,
            BLOCK_N=_DEQUANT_BLOCK_N,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
            HAS_OFFS=use_offs,
            num_warps=4,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            offs_i32,
            total_rows,
            rows_per_expert,
            num_experts,
            K=in_features,
            BLOCK_N=_DEQUANT_BLOCK_N,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
            HAS_OFFS=use_offs,
            num_warps=4,
        )
    return out
