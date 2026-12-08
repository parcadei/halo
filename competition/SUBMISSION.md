# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

We accelerated NVIDIA Nemotron-3.5-Lightning-30B-A3B 8-GPU EP8 SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/`. First, we replaced spill-heavy Mamba-2 SSD kernels with a hybrid cuBLAS-WGMMA and zero-spill Triton implementation and vectorized Mamba-2 state passing (`d2dd339e`), eliminating register spills and Python loop overhead. Second, we upgraded SonicMoE / QuACK grouped GEMM dispatch, coalesced async EP8 AllReduce and gradient-norm host syncs (`414092aa`), captured Mamba-2 CUDA graphs, and integrated pipelined BF16 AdamW updates. Third, on HEAD `4334b8a2`, we enabled guarded SM90 FP8 MoE (`fd477d9e`) alongside dynamic-programming mixed-layer TapeSAC selective activation checkpointing (`4334b8a2`) to maintain low VRAM (`45.5 GiB` at `4k×1`, `49.1 GiB` at `16k×1`) across 8× H200. DeepEP dispatch, EP8 memory-budget, and FP8 admission invariants are formally proven by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and explored interactively in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Measured on 8× NVIDIA H200 SXM (EP8, 25 steps, seed 42, base `db5cca3f2f52`) via `compare.py measure`:

- **`nemotron-3.5-lightning-sft-ep8`, `seq 4k, batch 1`**: **13,394.4** (head repeat 2: `13,381.9`) vs **6,398.5** tokens/s/GPU (**2.093×** peak / **2.092×** median, peak `45.5 GiB`, `step1_loss` `1.2307` vs `1.2317`, `last_loss` `0.9202` vs `0.9202`).
- **`nemotron-3.5-lightning-sft-ep8`, `seq 16k, batch 1`**: **13,671.5** tokens/s/GPU at **49.1 GiB** peak allocated (`step1_loss` `1.2136`, `last_loss` `0.9081`).
- **Companion (`nemotron-3.5-lightning-sft-lora-ep8`, `seq 4k, batch 1`)**: **15,399.2** vs **6,800.2** tokens/s/GPU (**2.265×**, peak `40.4 GiB`, `step1_loss` `1.2302` vs `1.2317`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Requires 8× NVIDIA H200 GPUs (EP8); takes ~4 minutes per single-point launch from a populated HF cache.

## Platforms used

- **Modal**: Ran isolated 8× H200 EP8 verification and `compare.py measure` runs against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- DeepEP (`https://github.com/deepseek-ai/DeepEP`)
- QuACK / SonicMoE grouped GEMM patterns
- Mamba-2 SSD (`https://github.com/state-spaces/mamba`)

## Limits

8× H200 measurements were collected via `compare.py measure` at `4096x1` and `16384x1` rather than a full 12-point `compare.py run` sweep. Live 8× H200 verification of HEAD `4334b8a2` (guarded FP8 MoE + DP mixed TapeSAC) confirmed `2.035×` (`12,971` tok/s/GPU, `103.8k` cluster tok/s, `0.06%` loss parity) at `4096x1`.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
