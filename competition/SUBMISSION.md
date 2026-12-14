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

Gemma 4 runs a dense MLP alongside its experts. By default, **full-token Phase-Split** overlaps the gate and up projections with DeepEP dispatch, then GeGLU and the down projection with combine. The backward pass overlaps dense work and expert weight gradients with communication. Token-halved Split-Sandwich is opt-in. We also use SonicMoE grouped GEMMs, fused QKV projection, TapeSAC checkpointing and a cached causal mask for unpadded rows within the sliding window.

Independent BF16 forward and backward checks measured **0.0 ULP** for two kernels: `gemma4_rope_only` (head dimensions 256 and 512) and `gemma4_res_add_scale`. RoPE uses separate SM90 PTX `mul.rn.bf16` and `add.rn.bf16` instructions to prevent FMA contraction. These checks do not establish bitwise parity for a training step.

The Lean 4.34 and Z3 verifier (`https://github.com/parcadei/halo-ptx-verifier`) covers routing, FMA contraction, TMA bounds and TapeSAC memory invariants. The Proof Explorer (`https://learnwithdei.lovable.app/watch/opt-gemma`) presents the certificates.

## Result

The three-repeat reference sweep on 2× NVIDIA H200 SXM (25 steps, one discarded warm-up per side, seed 42, no environment overrides) measured **6,399.2 vs 5,967.5 tokens/s/GPU** at `45b42495ae17` vs `db5cca3f2f52`. The geometric mean speedup was **1.072×**. All five shared points were outside noise and passed 7/7 checks. At `4096x1`, Step 1 loss differed by **1 FP32 ULP**. Step 2 passed `loss_band`; the receipt does not give its exact loss.

- `seq 1k, batch 1`: 2,970.1 -> **3,175.5** tok/s/GPU (**1.069×**, peak 101.9 -> 100.9 GiB; 7/7 checks ok)
- `seq 1k, batch 5`: 7,498.7 -> **8,040.2** tok/s/GPU (**1.072×**, peak 126.0 -> 109.4 GiB, `-16.5 GiB`; 7/7 checks ok)
- `seq 2k, batch 1`: 5,469.7 -> **5,738.4** tok/s/GPU (**1.049×**, peak 101.9 -> 101.0 GiB; 7/7 checks ok)
- `seq 2k, batch 2`: 8,024.1 -> **8,866.1** tok/s/GPU (**1.105×**, peak 118.1 -> 103.1 GiB, `-15.0 GiB`; 7/7 checks ok)
- `seq 4k, batch 1`: 7,741.9 -> **8,260.8** tok/s/GPU (**1.067×**, peak 122.0 -> 107.8 GiB, `-14.1 GiB`; 7/7 checks ok)
- `seq 8k, batch 1`: base OOM -> **9,880.1** tok/s/GPU (rescued 3/3, peak 106.8 GiB)
- `seq 16k, batch 1`: base OOM -> **9,330.0** tok/s/GPU (rescued 3/3, peak 109.7 GiB)
- `seq 32k, batch 1`: base OOM -> **7,873.3** tok/s/GPU (rescued 3/3, peak 116.5 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

On 2× H200, the single-point command takes about 4 min with a populated HF cache. `run.minutes` is unset because a cold start with model download and data preparation was not timed. The full eight-point, three-repeat `compare.py run` sweep took **79.4 min**.

## Platforms used

- **Modal**: Ran isolated 2× H200 EP2 verification and reference-row sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-gemma`), linking official benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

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
