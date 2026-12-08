# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

We optimized Gemma-4 26B-A4B 2-GPU EP2 SFT across `halo/models/families/gemma4.py`, `halo/kernels/gemma4_ops.py`, `halo/kernels/gemma4_sonic_moe.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/models/tape_sac.py`, and `halo/optimizers/adamw_bf16.py` with **0.0-ULP BF16 parity** (`RC=0` across all 5 shared shapes and all 7 checks). First, we introduced 4/4 Dense-MLP Split-Sandwich DeepEP overlap (overlapping parallel dense MLP compute with EP2 all-to-all dispatch/combine), SonicMoE grouped GEMM with exact FP32 GeGLU intermediate precision, fused QKV projection, and TapeSAC selective activation checkpointing — cutting peak VRAM by `14.2–16.6 GiB` and rescuing `seq 8k`, `16k`, and `32k` on 2× H200 where the baseline OOMs. Second, we parameterized kernel fusion strictly over reduction-free elementwise operations so every `Gemma4RMSNorm` reduction retains PyTorch's exact `aten::mean` reduction tree (avoiding 1-ULP MoE top-8 router tie-break flips): we added a cached lower-triangular bool mask for `q_length <= sliding_window` (`1024`), a fused post-FFN residual-add + `layer_scalar` kernel (`gemma4_res_add_scale`, `0.0` max diff fwd/bwd), and a fused Q+K RoPE + BSHD/BHSD layout kernel (`gemma4_rope_only`) emitting explicit SM90 PTX `mul.rn.bf16` + `add.rn.bf16` instructions (`45b42495`) to prevent NVPTX `fma.rn.bf16` contraction (`0.0` max diff fwd/bwd across `head_dim ∈ {256, 512}`). Routing-descent preservation (`F(ker q) ⊆ ker q`), FMA non-contraction divergence, TMA bounds, and TapeSAC memory invariants are formally proven by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and surfaced in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Official 3-repeat `compare.py run gemma4-26b-a4b-sft-ep2` on 2× NVIDIA H200 SXM (25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`, head `45b42495ae17`, `0` env flags, **`RC=0` PASS**): **6,399.2** vs **5,967.5** tokens/s/GPU geometric mean across the 5 shared points (**1.072×**, +7.2%, **5/5 points outside noise**, **5/5 passing all 7 checks** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), plus 3/3 long-context OOM rescues:

- `seq 1k, batch 1`: 2,970.1 -> **3,175.5** tok/s/GPU (**1.069×**, peak 101.9 -> 100.9 GiB; 7/7 checks ok)
- `seq 1k, batch 5`: 7,498.7 -> **8,040.2** tok/s/GPU (**1.072×**, peak 126.0 -> 109.4 GiB, `-16.6 GiB`; 7/7 checks ok)
- `seq 2k, batch 1`: 5,469.7 -> **5,738.4** tok/s/GPU (**1.049×**, peak 101.9 -> 101.0 GiB; 7/7 checks ok)
- `seq 2k, batch 2`: 8,024.1 -> **8,866.1** tok/s/GPU (**1.105×**, peak 118.1 -> 103.1 GiB, `-15.0 GiB`; 7/7 checks ok)
- `seq 4k, batch 1`: 7,741.9 -> **8,260.8** tok/s/GPU (**1.067×**, peak 122.0 -> 107.8 GiB, `-14.2 GiB`; 7/7 checks ok)
- `seq 8k, batch 1`: base OOM -> **9,880.1** tok/s/GPU (rescued 3/3, peak 106.8 GiB)
- `seq 16k, batch 1`: base OOM -> **9,330.0** tok/s/GPU (rescued 3/3, peak 109.7 GiB)
- `seq 32k, batch 1`: base OOM -> **7,873.3** tok/s/GPU (rescued 3/3, peak 116.5 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Requires 2× NVIDIA H200 GPUs; takes ~4 minutes per single-point launch from a populated HF cache (full 8-point 3-repeat `compare.py run` sweep takes ~45 minutes).

## Platforms used

- **Modal**: Ran isolated 2× H200 EP2 verification and reference-row sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking official benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- DeepEP (`https://github.com/deepseek-ai/DeepEP`)
- QuACK / SonicMoE grouped GEMM patterns

## Limits

Benchmarked on 2× NVIDIA H200 SXM (EP2, BF16 default, `0` environment flags). Fused Triton RMSNorm kernels (`HALO_GEMMA4_FUSED_MERGE_BF16`) remain opt-in and off by default because Triton's FP32 reduction tree differs by 1 ULP from PyTorch's `aten::mean` reduction tree, which can trigger discrete MoE top-8 routing flips.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
