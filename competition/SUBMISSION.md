# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Agents: Antigravity, Codex CLI
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini LoRA SFT uses fused relative attention and softcap cross-entropy to avoid large intermediates. SonicMoE groups expert GEMMs, and TapeSAC selects which layer calls to checkpoint or offload within the memory budget. These paths are on by default when eligible.

Opt-in features are on-chip Toeplitz attention, dK/dV grid reordering, FP8 expert caching (18 GiB cap per device), FP8 LoRA base projections, deferred gradient scaling, stable AdamW launch planning, and CUDA graphs for full attention and the softcap head. The Lean and Z3 verifier (`https://github.com/parcadei/halo-ptx-verifier`) covers kernel and memory-budget invariants shown in the Proof Explorer (`https://learnwithdei.lovable.app/watch/opt-inkling`).

## Result

`competition/result.json` compares base `db5cca3f2f52` with `021cac80`, not later revisions. On 1× NVIDIA H200 SXM, geometric mean throughput across 9 shared points rose from **2,413.9** to **9,810.4** tokens/s/GPU (**4.064×**, +306.4%). After one discarded warm-up launch per side, the benchmark interleaved 3 repeats per side at each shared point (25 steps, seed 42). All 7 checks passed. `240/240` reports optimizer update coverage: at least 240 parameter tensors held gradients per step on each side. It does not establish equal gradients or parameter values.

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

On one H200, this single point takes about 4 min with a populated Hugging Face cache. `run.minutes` is unset because the cold start with empty scratch and cache, including model download and data build, was not timed. The full `compare.py run` sweep took **183 min** across **87 launches**.

## Platforms used

- **Modal**: Ran isolated H200 verification and full reference-row benchmark sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-inkling`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- SonicMoE / grouped GEMM patterns
- PEFT (`https://github.com/huggingface/peft`)

## Limits

This H200 sweep did not measure Blackwell throughput or the later FP8 paths.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
