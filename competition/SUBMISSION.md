# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal, lovable
- Coding agents: Antigravity, Codex CLI
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

We accelerated NVIDIA Nemotron-3.5-Lightning-30B-A3B 8-GPU EP8 SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/`. First, we replaced spill-heavy Mamba-2 SSD kernels with a hybrid cuBLAS-WGMMA and zero-spill Triton implementation and vectorized Mamba-2 state passing (`d2dd339e`), eliminating register spills and Python loop overhead. Second, we upgraded SonicMoE / QuACK grouped GEMM dispatch, coalesced async EP8 AllReduce and gradient-norm host syncs (`414092aa`), captured Mamba-2 CUDA graphs, and integrated pipelined BF16 AdamW updates. At `4334b8a2`, we combined guarded SM90 FP8 MoE with mixed-layer TapeSAC selective activation checkpointing. The subsequent fixes keep replicated gradient buckets and TapeSAC calibration in sync when ranks have different local data. DeepEP dispatch, EP8 memory-budget, and FP8 admission invariants are formally proven by our standalone Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` matched admission backtest verdicts) verifier (`https://github.com/parcadei/halo-ptx-verifier`) and explored interactively in our Lovable Proof Explorer (`https://learnwithdei.lovable.app/watch/opt-nemotron`).

## Result

**Single live receipt, not a sweep score:** at `4096x1` on 8× H200 SXM (EP8, 25 steps, seed 42), throughput rose from **6,374.6** tokens/s/GPU on `db5cca3f2f52` to **12,971.2** on `4334b8a2` (**≈2.035×**). Mean loss was 0.93796 vs 0.93854. Peak allocation on `4334b8a2` was 44.63 GiB.

Earlier measurements were separate: pre-FP8 SFT at `4096x1` reached 13,394.4 and 13,381.9 tokens/s/GPU (45.5 GiB), SFT at `16384x1` reached 13,671.5 (49.1 GiB), and LoRA at `4096x1` reached 15,399.2 vs 6,800.2 (40.4 GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Run once per checkout on 8× H200 GPUs (EP8) with Halo 1.3.0. A populated Hugging Face cache took about 4 minutes per launch. Cold-cache time was not measured, so `run.minutes` is unset.

## Platforms used

- **Modal**: Ran isolated 8× H200 EP8 verification and `compare.py measure` runs against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-nemotron`), linking benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- DeepEP (`https://github.com/deepseek-ai/DeepEP`)
- QuACK / SonicMoE grouped GEMM patterns
- Mamba-2 SSD (`https://github.com/state-spaces/mamba`)

## Limits

Following the Discord FAQ, we report the live point separately from a judged sweep. We did not run the full 12-point `compare.py run` sweep or establish three repeats per side. The receipt predates the collective fixes.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
