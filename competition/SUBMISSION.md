# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

We accelerated Muse-Glimmer-30B 1-GPU LoRA SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/sft.py`. First, we fused Muse-Glimmer normalization, activation, and projection paths with streaming cache-eviction hints (`bd3a81ee`) and Programmatic Dependent Launch (PDL) to overlap kernel epilogues and prologues. Second, we enabled single-copy pre-quantized FP8 frozen-base LoRA from 8,192 tokens (`b70a504b`) so the 55.5 GiB BF16 base weights are never duplicated in VRAM while gaining Hopper FP8 tensor-core throughput. Third, we added sliding-first TapeSAC selective activation checkpointing and fused BF16 AdamW launch planning, reducing peak memory at 4k×5 from 125.3 -> 102.3 GiB and rescuing `seq 32k, batch 1` at 101.8 GiB on a single H200. Single-copy vs. dual-copy FP8 VRAM admission and TapeSAC bounds are formally proven by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and explored interactively in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Geometric mean throughput across the 9 shared points of `muse-glimmer-30b-sft-lora-1gpu` on 1× NVIDIA H200 SXM (25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`): **4,119.2** vs **2,309.9** tokens/s/GPU (**1.783×**, +78.33%), with all 7 checks passing on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) and `728/728` updated parameters matching base:

- `seq 1k, batch 1`: 1,610.1 -> 3,571.2 tok/s/GPU (2.218×, peak 61.1 -> 72.6 GiB)
- `seq 1k, batch 16`: 2,535.9 -> 4,091.8 tok/s/GPU (1.614×, peak 111.8 -> 105.5 GiB)
- `seq 2k, batch 1`: 2,131.8 -> 4,186.6 tok/s/GPU (1.964×, peak 64.4 -> 87.4 GiB)
- `seq 2k, batch 8`: 2,518.3 -> 4,118.5 tok/s/GPU (1.635×, peak 111.8 -> 105.6 GiB)
- `seq 4k, batch 1`: 2,358.5 -> 4,645.5 tok/s/GPU (1.970×, peak 71.2 -> 117.0 GiB)
- `seq 4k, batch 5`: 2,497.6 -> 3,973.3 tok/s/GPU (1.591×, peak 125.3 -> 102.3 GiB)
- `seq 8k, batch 1`: 2,429.2 -> 4,480.9 tok/s/GPU (1.845×, peak 84.7 -> 113.7 GiB)
- `seq 8k, batch 2`: 2,465.1 -> 4,075.5 tok/s/GPU (1.653×, peak 111.8 -> 105.6 GiB)
- `seq 16k, batch 1`: 2,421.2 -> 4,020.2 tok/s/GPU (1.660×, peak 111.8 -> 105.6 GiB)
- `seq 32k, batch 1`: base OOM -> 3,340.4 tok/s/GPU (rescued, peak 101.8 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires 1× NVIDIA H200 GPU; takes ~4 minutes per single-point launch from a populated HF cache.

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- PEFT (`https://github.com/huggingface/peft`)

## Limits

Benchmarked on 1× NVIDIA H200 SXM (SM90). Single-copy FP8 LoRA and PDL target Hopper+ GPUs; earlier architectures fall back to BF16.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
