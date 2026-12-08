# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

We eliminated the primary compute, memory-bandwidth, and host-synchronization bottlenecks in Inkling-2-Mini 1-GPU LoRA SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/sft.py`. First, we fused relative-position Toeplitz attention, dK/dV reordering, and softcap kernels to remove intermediate materializations and launch overhead. Second, we routed frozen MoE experts through SonicMoE grouped GEMM with an opt-in single-copy FP8 expert cache capped at 18 GiB (`6fd9b63e`) and deferred single-GPU gradient scaling through native PyTorch norms to remove CPU-GPU sync stalls. Third, we added TapeSAC selective activation checkpointing and fused BF16 AdamW launch planning, reducing peak memory at large batch sizes (136.6 -> 106.8 GiB at 4k×5) and rescuing `seq 32k, batch 1` on a single H200. All kernel, memory-budget, and FP8 admission invariants are verified by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and explored interactively in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Geometric mean throughput across the 9 shared points of `inkling2-mini-sft-lora-1gpu` on 1× NVIDIA H200 SXM (25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`): **9,810.4** vs **2,413.9** tokens/s/GPU (**4.064×**, +306.4%), with all 7 checks passing on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) and `240/240` updated parameters matching base:

- `seq 1k, batch 1`: 1,084.6 -> 6,873.9 tok/s/GPU (6.338×, peak 53.6 -> 56.8 GiB)
- `seq 1k, batch 16`: 2,708.8 -> 11,398.3 tok/s/GPU (4.208×, peak 119.2 -> 108.9 GiB)
- `seq 2k, batch 1`: 2,088.0 -> 8,461.2 tok/s/GPU (4.052×, peak 58.0 -> 64.5 GiB)
- `seq 2k, batch 8`: 2,875.0 -> 10,731.4 tok/s/GPU (3.733×, peak 119.2 -> 108.9 GiB)
- `seq 4k, batch 1`: 2,678.5 -> 10,276.7 tok/s/GPU (3.837×, peak 66.7 -> 79.6 GiB)
- `seq 4k, batch 5`: 2,903.9 -> 10,085.8 tok/s/GPU (3.473×, peak 136.6 -> 106.8 GiB)
- `seq 8k, batch 1`: 2,748.2 -> 11,325.6 tok/s/GPU (4.121×, peak 84.2 -> 109.8 GiB)
- `seq 8k, batch 2`: 2,821.9 -> 10,176.3 tok/s/GPU (3.606×, peak 119.2 -> 108.9 GiB)
- `seq 16k, batch 1`: 2,616.1 -> 9,904.0 tok/s/GPU (3.786×, peak 119.2 -> 108.9 GiB)
- `seq 32k, batch 1`: base OOM -> 8,234.8 tok/s/GPU (rescued, peak 106.1 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1× NVIDIA H200 GPU; takes ~4 minutes per single-point launch from a populated HF cache (full 10-point `compare.py run` sweep with 3 repeats takes ~45 minutes).

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- SonicMoE / grouped GEMM patterns
- PEFT (`https://github.com/huggingface/peft`)

## Limits

Benchmarked on 1× NVIDIA H200 SXM (SM90); SM100/Blackwell throughput was not measured in this sweep. Opt-in SM90 FP8 frozen-expert caching targets Hopper+ GPUs and defaults off unless explicitly enabled via `HALO_` environment flags.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
