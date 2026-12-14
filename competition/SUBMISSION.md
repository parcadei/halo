# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Agents: Antigravity, Codex CLI
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

The 32k batch fits on one H200 with compacted, chunked cross-entropy, fused QKV/RoPE and SwiGLU kernels, reusable FP8 scratch and BF16 AdamW weights and moments. Cross-entropy projects only supervised rows and bounds temporary logits by processing those rows in chunks. The reference config sets `gradient_checkpointing: false`, so TapeSAC is inactive. The sweep measures the combined changes, not each kernel separately.

On SM90+, rowwise FP8 is **on by default** for eligible interior MLPs from 4,096 flattened tokens. It covers training and evaluation forwards and both input and weight gradients (dX and dW). Set `HALO_SM90_ROWWISE_FP8=0` to disable it. Our Lean 4.34 and Z3 verifier (`https://github.com/parcadei/halo-ptx-verifier`) checks FP8 admission and scratch reuse.

## Result

On one H200 SXM, geometric mean throughput rose from **16,045.1 to 18,577.4 tokens/s/GPU** (1.1578×, +15.78%) across the 9 shared points. The receipt compares `db5cca3f2f52` with `59f6afa9` (100 steps, one discarded warm-up launch and 3 interleaved repeats per side, seed 42).

All 9 shared points passed 7/7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`). Mean loss rose at each point but stayed within tolerance. FP8 is not numerically equivalent to BF16. The `398/398` record counts parameters with gradients covered by each optimizer step on base and head. It does not compare update values.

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

The single-point estimate of ~3 minutes on one H200 used a populated Hugging Face cache. `run.minutes` is null because we have no timing from empty scratch and HF caches, including the model download and data build.

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-hf`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Only the head fit at 32k, so that point has no base comparison and does not enter the geometric mean.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
