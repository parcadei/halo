// Streaming 128-bit CUDA AdamWBF16 kernel with exact Philox4x32-10 stochastic rounding.
// Bit-for-bit aligned with _adam_bf16_sr_kernel (16-byte __ldcs/__stcs HBM3e transactions, zero L2 thrash).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kBlockSize = 1024;
constexpr int kQuarter = kBlockSize / 4;  // 256 Philox lanes per 1024-element block
constexpr int kThreads = 128;             // 128 threads x 8 bf16 elements (1 uint4 = 16 B) = 1024 elements

__device__ __forceinline__ void philox4x32_10(
    uint64_t seed,
    uint64_t offset,
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3
) {
    uint32_t c0 = static_cast<uint32_t>(offset & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>((offset >> 32) & 0xFFFFFFFFULL);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);

    constexpr uint32_t kKeyA = 0x9E3779B9u;
    constexpr uint32_t kKeyB = 0xBB67AE85u;
    constexpr uint32_t kRoundA = 0xD2511F53u;
    constexpr uint32_t kRoundB = 0xCD9E8D57u;

#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint32_t prev_c0 = c0;
        uint32_t prev_c2 = c2;
        c0 = __umulhi(kRoundB, prev_c2) ^ c1 ^ k0;
        c2 = __umulhi(kRoundA, prev_c0) ^ c3 ^ k1;
        c1 = kRoundB * prev_c2;
        c3 = kRoundA * prev_c0;
        k0 += kKeyA;
        k1 += kKeyB;
    }
    r0 = c0;
    r1 = c1;
    r2 = c2;
    r3 = c3;
}

__device__ __forceinline__ __nv_bfloat16 sr_round_to_bf16(float x, uint32_t noise) {
    uint32_t bits = (__float_as_uint(x) + noise) & 0xFFFF0000u;
    return __float2bfloat16_rn(__uint_as_float(bits));
}

__device__ __forceinline__ void step_one_bf16(
    __nv_bfloat16 p_raw,
    __nv_bfloat16 g_raw,
    __nv_bfloat16 ea_raw,
    __nv_bfloat16 easq_raw,
    bool has_grad_scale,
    float scale_bf16_f32,
    float beta1,
    float beta2,
    float one_minus_beta1,
    float one_minus_beta2,
    float step_size,
    float bc2_sqrt,
    float eps,
    float wd_factor,
    uint32_t rand_word,
    __nv_bfloat16& p_out,
    __nv_bfloat16& ea_out,
    __nv_bfloat16& easq_out
) {
    float p = __bfloat162float(p_raw);
    float g = __bfloat162float(g_raw);
    if (has_grad_scale) {
        g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g, scale_bf16_f32)));
    }
    float ea = __bfloat162float(ea_raw);
    float easq = __bfloat162float(easq_raw);

    ea = fmaf(one_minus_beta1, g, __fmul_rn(beta1, ea));
    easq = fmaf(__fmul_rn(one_minus_beta2, g), g, __fmul_rn(beta2, easq));
    ea_out = __float2bfloat16_rn(ea);

    uint32_t easq_noise = rand_word >> 16;
    uint32_t weight_noise = rand_word & 0xFFFFu;
    easq_out = sr_round_to_bf16(easq, easq_noise);

    p = __fmul_rn(p, wd_factor);
    float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(easq), bc2_sqrt), eps);
    p = __fsub_rn(p, __fdiv_rn(__fmul_rn(step_size, ea), denom));
    p_out = sr_round_to_bf16(p, weight_noise);
}

union Bf16x8 {
    uint4 vec;
    __nv_bfloat16 vals[8];
};

template <bool kHasGradScale, bool kHasSkip>
__global__ __launch_bounds__(kThreads, 4) void adamw_bf16_sr_streaming_kernel(
    __nv_bfloat16* __restrict__ p_base,
    const __nv_bfloat16* __restrict__ grad_base,
    __nv_bfloat16* __restrict__ ea_base,
    __nv_bfloat16* __restrict__ easq_base,
    const int64_t* __restrict__ index_table,
    const float* __restrict__ hparam_table,
    int32_t num_tensors,
    int32_t table_size,
    int32_t blocks_per_program,
    const float* __restrict__ grad_scale_ptr,
    const bool* __restrict__ skip_ptr
) {
    if (kHasSkip && *skip_ptr) {
        return;
    }

    const int64_t pid = static_cast<int64_t>(blockIdx.x);
    int32_t tensor = 0;
    for (int32_t step = table_size >> 1; step > 0; step >>= 1) {
        int32_t probe = tensor + step;
        if (probe >= num_tensors) {
            probe = num_tensors - 1;
        }
        if (index_table[probe] <= pid) {
            tensor = probe;
        }
    }

    const int64_t n_tensors = static_cast<int64_t>(num_tensors);
    const int64_t first_prog = index_table[tensor];
    const int64_t n_elements = index_table[1 * n_tensors + tensor];
    const uint64_t seed = static_cast<uint64_t>(index_table[2 * n_tensors + tensor]);
    const int64_t p_off = index_table[3 * n_tensors + tensor];
    const int64_t g_off = index_table[4 * n_tensors + tensor];
    const int64_t ea_off = index_table[5 * n_tensors + tensor];
    const int64_t easq_off = index_table[6 * n_tensors + tensor];

    const int64_t first_block = (pid - first_prog) * static_cast<int64_t>(blocks_per_program);
    const int64_t total_blocks = (n_elements + kBlockSize - 1) / kBlockSize;
    int64_t end_block = first_block + static_cast<int64_t>(blocks_per_program);
    if (end_block > total_blocks) {
        end_block = total_blocks;
    }

    const float beta1 = hparam_table[0 * n_tensors + tensor];
    const float beta2 = hparam_table[1 * n_tensors + tensor];
    const float step_size = hparam_table[2 * n_tensors + tensor];
    const float bc2_sqrt = hparam_table[3 * n_tensors + tensor];
    const float eps = hparam_table[4 * n_tensors + tensor];
    const float wd_factor = hparam_table[5 * n_tensors + tensor];
    const float one_minus_beta1 = hparam_table[6 * n_tensors + tensor];
    const float one_minus_beta2 = hparam_table[7 * n_tensors + tensor];

    float scale_bf16_f32 = 1.0f;
    if (kHasGradScale) {
        scale_bf16_f32 = __bfloat162float(__float2bfloat16_rn(*grad_scale_ptr));
    }

    __nv_bfloat16* p_ptr = p_base + p_off;
    const __nv_bfloat16* g_ptr = grad_base + g_off;
    __nv_bfloat16* ea_ptr = ea_base + ea_off;
    __nv_bfloat16* easq_ptr = easq_base + easq_off;

    const bool aligned16 = (
        (reinterpret_cast<uintptr_t>(p_ptr) |
         reinterpret_cast<uintptr_t>(g_ptr) |
         reinterpret_cast<uintptr_t>(ea_ptr) |
         reinterpret_cast<uintptr_t>(easq_ptr)) & 15ULL
    ) == 0ULL;

    const int tid = threadIdx.x;
    const int lane0 = tid * 2;
    const int lane1 = lane0 + 1;

    for (int64_t block = first_block; block < end_block; ++block) {
        const int64_t block_base = block * kBlockSize;
        const int64_t elem_base = block_base + static_cast<int64_t>(tid) * 8;

        // Match Triton's tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)) order: [r0, r2, r1, r3].
        uint32_t a0, a1, a2, a3;
        uint32_t b0, b1, b2, b3;
        philox4x32_10(seed, static_cast<uint64_t>(block * kQuarter + lane0), a0, a1, a2, a3);
        philox4x32_10(seed, static_cast<uint64_t>(block * kQuarter + lane1), b0, b1, b2, b3);
        const uint32_t rands[8] = {a0, a2, a1, a3, b0, b2, b1, b3};

        if (aligned16 && (elem_base + 8 <= n_elements)) {
            Bf16x8 pv, gv, eav, easqv;
            pv.vec = __ldcs(reinterpret_cast<const uint4*>(p_ptr + elem_base));
            gv.vec = __ldcs(reinterpret_cast<const uint4*>(g_ptr + elem_base));
            eav.vec = __ldcs(reinterpret_cast<const uint4*>(ea_ptr + elem_base));
            easqv.vec = __ldcs(reinterpret_cast<const uint4*>(easq_ptr + elem_base));

            Bf16x8 p_out, ea_out, easq_out;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                step_one_bf16(
                    pv.vals[j],
                    gv.vals[j],
                    eav.vals[j],
                    easqv.vals[j],
                    kHasGradScale,
                    scale_bf16_f32,
                    beta1,
                    beta2,
                    one_minus_beta1,
                    one_minus_beta2,
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    rands[j],
                    p_out.vals[j],
                    ea_out.vals[j],
                    easq_out.vals[j]
                );
            }

            __stcs(reinterpret_cast<uint4*>(ea_ptr + elem_base), ea_out.vec);
            __stcs(reinterpret_cast<uint4*>(easq_ptr + elem_base), easq_out.vec);
            __stcs(reinterpret_cast<uint4*>(p_ptr + elem_base), p_out.vec);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int64_t idx = elem_base + j;
                if (idx < n_elements) {
                    __nv_bfloat16 p_o, ea_o, easq_o;
                    step_one_bf16(
                        p_ptr[idx],
                        g_ptr[idx],
                        ea_ptr[idx],
                        easq_ptr[idx],
                        kHasGradScale,
                        scale_bf16_f32,
                        beta1,
                        beta2,
                        one_minus_beta1,
                        one_minus_beta2,
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        rands[j],
                        p_o,
                        ea_o,
                        easq_o
                    );
                    ea_ptr[idx] = ea_o;
                    easq_ptr[idx] = easq_o;
                    p_ptr[idx] = p_o;
                }
            }
        }
    }
}

void launch_adamw_bf16_sr(
    torch::Tensor p_base,
    torch::Tensor grad_base,
    torch::Tensor ea_base,
    torch::Tensor easq_base,
    torch::Tensor index_table,
    torch::Tensor hparam_table,
    int64_t num_tensors,
    int64_t num_programs,
    int64_t table_size,
    int64_t blocks_per_program,
    c10::optional<torch::Tensor> grad_scale,
    c10::optional<torch::Tensor> skip
) {
    if (num_programs <= 0 || num_tensors <= 0) {
        return;
    }
    const at::cuda::OptionalCUDAGuard device_guard(p_base.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_base.device().index());

    auto* p_ptr = reinterpret_cast<__nv_bfloat16*>(p_base.data_ptr());
    const auto* g_ptr = reinterpret_cast<const __nv_bfloat16*>(grad_base.data_ptr());
    auto* ea_ptr = reinterpret_cast<__nv_bfloat16*>(ea_base.data_ptr());
    auto* easq_ptr = reinterpret_cast<__nv_bfloat16*>(easq_base.data_ptr());
    const auto* idx_ptr = index_table.data_ptr<int64_t>();
    const auto* hp_ptr = hparam_table.data_ptr<float>();

    const bool has_scale = grad_scale.has_value();
    const bool has_skip = skip.has_value();
    const float* scale_ptr = has_scale ? grad_scale.value().data_ptr<float>() : nullptr;
    const bool* skip_ptr = has_skip ? skip.value().data_ptr<bool>() : nullptr;

    const dim3 grid(static_cast<unsigned int>(num_programs));
    const dim3 block(kThreads);

    if (has_scale && has_skip) {
        adamw_bf16_sr_streaming_kernel<true, true><<<grid, block, 0, stream>>>(
            p_ptr, g_ptr, ea_ptr, easq_ptr, idx_ptr, hp_ptr,
            static_cast<int32_t>(num_tensors), static_cast<int32_t>(table_size),
            static_cast<int32_t>(blocks_per_program), scale_ptr, skip_ptr
        );
    } else if (has_scale && !has_skip) {
        adamw_bf16_sr_streaming_kernel<true, false><<<grid, block, 0, stream>>>(
            p_ptr, g_ptr, ea_ptr, easq_ptr, idx_ptr, hp_ptr,
            static_cast<int32_t>(num_tensors), static_cast<int32_t>(table_size),
            static_cast<int32_t>(blocks_per_program), scale_ptr, skip_ptr
        );
    } else if (!has_scale && has_skip) {
        adamw_bf16_sr_streaming_kernel<false, true><<<grid, block, 0, stream>>>(
            p_ptr, g_ptr, ea_ptr, easq_ptr, idx_ptr, hp_ptr,
            static_cast<int32_t>(num_tensors), static_cast<int32_t>(table_size),
            static_cast<int32_t>(blocks_per_program), scale_ptr, skip_ptr
        );
    } else {
        adamw_bf16_sr_streaming_kernel<false, false><<<grid, block, 0, stream>>>(
            p_ptr, g_ptr, ea_ptr, easq_ptr, idx_ptr, hp_ptr,
            static_cast<int32_t>(num_tensors), static_cast<int32_t>(table_size),
            static_cast<int32_t>(blocks_per_program), scale_ptr, skip_ptr
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_adamw_bf16_sr", &launch_adamw_bf16_sr, "Streaming 128-bit AdamWBF16 SR kernel");
}
