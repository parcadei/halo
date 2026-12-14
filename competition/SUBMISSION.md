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

We fused normalization and LoRA operations to reduce intermediate writes during dense Muse-Glimmer-30B SFT. The softcapped loss skips ignored tokens before projecting to the vocabulary. TapeSAC chooses which activations to save and which to recompute within the GPU memory budget.

## Result

On one NVIDIA H200 SXM, geometric mean throughput rose from **2,309.9 to 4,119.2 tokens/s/GPU (1.783×)** across the 9 points both versions fit. At 32k, batch 1, only the optimized version fit, so that point does not enter the mean.

[The reference run](result.json) compared `db5cca3f2f52` with `30e54fd6` at seed 42, with 25 steps per launch, one discarded warm-up and 3 interleaved repeats per side. All 7 checks passed at every shared point. The optimizer processed at least 728 parameter tensors with gradients per step on each side (`728/728`, base/head). This measures participation, not whether gradients or parameter updates were identical.

| Sequence | Batch | Base tok/s/GPU | Optimized tok/s/GPU | Speedup | Peak GiB, base / optimized |
|---:|---:|---:|---:|---:|---:|
| 1k | 1 | 1,610.1 | 3,571.2 | 2.218× | 61.1 / 72.6 |
| 1k | 16 | 2,535.9 | 4,091.8 | 1.614× | 111.8 / 105.5 |
| 2k | 1 | 2,131.8 | 4,186.6 | 1.964× | 64.4 / 87.4 |
| 2k | 8 | 2,518.3 | 4,118.5 | 1.635× | 111.8 / 105.6 |
| 4k | 1 | 2,358.5 | 4,645.5 | 1.970× | 71.2 / 117.0 |
| 4k | 5 | 2,497.6 | 3,973.3 | 1.591× | 125.3 / 102.3 |
| 8k | 1 | 2,429.2 | 4,480.9 | 1.845× | 84.7 / 113.7 |
| 8k | 2 | 2,465.1 | 4,075.5 | 1.653× | 111.8 / 105.6 |
| 16k | 1 | 2,421.2 | 4,020.2 | 1.660× | 111.8 / 105.6 |
| 32k | 1 | OOM | 3,340.4 | — | — / 101.8 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

This command measures one point on one H200. The estimate of about 4 minutes assumes a populated HF cache. We did not time a launch from an empty scratch root and HF cache including the model download and data build, so `run.minutes` is unset.

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Interactive Proof Explorer and benchmark writeup (`https://learnwithdei.lovable.app/watch/opt-meta`). Verifier: `https://github.com/parcadei/halo-ptx-verifier`.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- PEFT (`https://github.com/huggingface/peft`)

## Limits

The results cover only dense Muse-Glimmer-30B LoRA SFT on one H200.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
