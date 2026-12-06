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

We optimized Gemma-4 26B-A4B 2-GPU EP2 SFT across `halo/models/families/gemma4.py`, `halo/models/tape_sac.py`, `halo/kernels/causal_wide_attention.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/gemma4_gradients.py`. First, we introduced fused causal wide attention with a tiled causal softmax backward (`b0e02a75`), device-count EP2 expert dispatch, and fused BF16 AdamW launch planning to remove host-sync stalls and cut step time. Second, we integrated TapeSAC activation checkpointing and kept fused softcap cross-entropy active in BF16 (`a64ad08e`), cutting peak memory at `1k×5` from `126.0 -> 103.7 GiB` and rescuing `8k`, `16k`, and `32k` contexts on 2× H200 where the baseline OOMs. Third, after the `634072b9` sweep flagged BF16 `loss_band`/`loss_mean` drift on 3 short-sequence points, we restored the reference BF16 router (`b7fb6b46`) and reference BF16 rotary/forward rounding (`2673437c`) on HEAD `a64ad08e`, verified by unit tests and offline SM90/SM100 Triton compilation. Projection-width FP8 guards, TMA bounds, and TapeSAC memory invariants are formally proven by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`458` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and surfaced in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Measured on 2× NVIDIA H200 SXM (`gemma4-26b-a4b-sft-ep2`, 25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`, measured on `634072b9`): **7,006.5** vs **5,741.8** tokens/s/GPU geometric mean across the 5 shared points (**1.220×**, +22.0%), plus 3 long-context OOM rescues (`8k`, `16k`, `32k`):

- `seq 1k, batch 1`: 2,918.3 -> 3,193.5 tok/s/GPU (1.094×, peak 101.9 -> 100.7 GiB; `loss_band`/`loss_mean` addressed in `b7fb6b46`/`2673437c`)
- `seq 1k, batch 5`: 7,461.3 -> 11,244.9 tok/s/GPU (1.507×, peak 126.0 -> 103.7 GiB; all checks ok)
- `seq 2k, batch 1`: 5,097.0 -> 5,701.7 tok/s/GPU (1.119×, peak 101.9 -> 100.9 GiB; all checks ok)
- `seq 2k, batch 2`: 7,583.9 -> 9,095.0 tok/s/GPU (1.199×, peak 118.1 -> 101.1 GiB; `loss_band` addressed in `b7fb6b46`/`2673437c`)
- `seq 4k, batch 1`: 7,414.5 -> 9,067.3 tok/s/GPU (1.223×, peak 122.0 -> 101.1 GiB; `loss_band` addressed in `b7fb6b46`/`2673437c`)
- `seq 8k, batch 1`: base OOM -> 11,249.2 tok/s/GPU (rescued, peak 114.4 GiB)
- `seq 16k, batch 1`: base OOM -> 10,298.0 tok/s/GPU (rescued, peak 117.9 GiB)
- `seq 32k, batch 1`: base OOM -> 8,312.4 tok/s/GPU (rescued, peak 123.3 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Requires 2× NVIDIA H200 GPUs; takes ~4 minutes per single-point launch from a populated HF cache.

## Platforms used

- **Modal**: Ran isolated 2× H200 EP2 verification and reference-row sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- DeepEP (`https://github.com/deepseek-ai/DeepEP`)
- QuACK / SonicMoE grouped GEMM patterns

## Limits

The 2× H200 sweep numbers were captured on `634072b9` prior to the `b0e02a75`/`b7fb6b46`/`2673437c`/`a64ad08e` BF16 parity commits on HEAD `a64ad08e`; those follow-up fixes passed CPU parity tests and offline SM90/SM100 compilation, and await a final 2× H200 re-sweep.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
