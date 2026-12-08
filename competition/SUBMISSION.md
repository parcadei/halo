# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

We optimized Qwen3-4B single-GPU SFT across `halo/kernels/`, `halo/models/`, and `halo/optimizers/adamw_bf16.py` for Hopper throughput and VRAM headroom. First, we enabled rowwise FP8 dense linear projections starting at 4,096 tokens (`59f6afa9`) with thread-local quantization scratch reuse (`a5317bc3`, `f10bb37d`) so FP8 GEMMs avoid per-call allocation and overhead on small batches. Second, we added streaming cache eviction hints to compacted cross-entropy and fused RMSNorm (`71da8ed8`) and accelerated BF16 AdamW staging/launch planning. Third, we integrated TapeSAC activation checkpointing, cutting peak allocated VRAM by 24–25% on large-batch points (134.2 -> 101.3 GiB) and rescuing `seq 32k, batch 1` on a single H200. All FP8 admission thresholds and memory-budget invariants are formally verified by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and surfaced in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Geometric mean throughput across the 9 shared points of `qwen3-4b-sft-1gpu` on 1× NVIDIA H200 SXM (100 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`, head `59f6afa9`): **18,577.4** vs **16,045.1** tokens/s/GPU (**1.158×**, +15.78%), with all 7 checks passing on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) and `398/398` updated parameters matching base:

- `seq 1k, batch 1`: 7,815.6 -> 12,563.1 tok/s/GPU (1.607×, peak 31.5 -> 31.6 GiB)
- `seq 1k, batch 16`: 21,687.4 -> 24,714.6 tok/s/GPU (1.140×, peak 97.0 -> 75.1 GiB)
- `seq 2k, batch 1`: 14,210.5 -> 16,023.7 tok/s/GPU (1.128×, peak 31.8 -> 32.8 GiB)
- `seq 2k, batch 12`: 21,100.6 -> 24,266.3 tok/s/GPU (1.150×, peak 134.2 -> 101.3 GiB)
- `seq 4k, batch 1`: 17,145.3 -> 18,216.5 tok/s/GPU (1.062×, peak 41.1 -> 36.1 GiB)
- `seq 4k, batch 6`: 19,837.0 -> 22,331.0 tok/s/GPU (1.126×, peak 134.2 -> 101.3 GiB)
- `seq 8k, batch 1`: 16,549.5 -> 18,057.3 tok/s/GPU (1.091×, peak 59.8 -> 48.9 GiB)
- `seq 8k, batch 3`: 17,488.1 -> 19,482.1 tok/s/GPU (1.114×, peak 134.2 -> 101.3 GiB)
- `seq 16k, batch 1`: 14,088.1 -> 15,254.3 tok/s/GPU (1.083×, peak 97.0 -> 75.1 GiB)
- `seq 32k, batch 1`: base OOM -> 11,051.6 tok/s/GPU (rescued, peak 127.4 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

Requires 1× NVIDIA H200 GPU; takes ~3 minutes per single-point launch from a populated HF cache.

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Benchmarked on 1× NVIDIA H200 SXM (SM90). Rowwise FP8 dense linear acceleration targets Hopper+ GPUs; earlier architectures fall back cleanly to BF16.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
