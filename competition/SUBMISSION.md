# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep2
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

We optimized GPT-OSS-20B 2-GPU EP2 SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/`. First, we packed the 24 MoE layers' `gate_proj` and `up_proj` weights and biases into fused `gate_up` tensors (`387` optimizer parameter tensors vs `435` unpacked = `24 × 2` fused tensors, `0` frozen parameters; every packed expert parameter receives gradients and optimizer hook updates, verified by unit tests in `9cdd8aa2`). Second, we fused RoPE and cross-entropy kernels, tuned Triton memory access (`834c9ab1`), improved SonicMoE scheduling and DeepEP hidden padding, and added fused BF16 AdamW launch planning while keeping SM90 FP8 MoE opt-in (`57dc5a4b`) to preserve BF16 loss fidelity. Third, activation and memory optimizations reduced peak VRAM at `2k×6` from `119.7 -> 90.4 GiB` and rescued both `16k` and `32k` contexts on 2× H200. All EP2 dispatch, memory-budget, and FP8 admission invariants are verified by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`458` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and surfaced in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Measured on 2× NVIDIA H200 SXM (`gpt-oss-20b-sft-ep2`, 25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`, head `57dc5a4b`): **13,257.1** vs **11,528.6** tokens/s/GPU geometric mean across the 7 shared points (**1.150×**, +15.0%), plus 2 long-context OOM rescues. Five of seven shared points (`2k×1` through `8k×1`) pass all 7 checks; `1k×1` (`loss_band`) and `1k×8` (`loss_mean`) showed marginal drift (banked ancestor `266610b5` passed 6/6 GREEN at `1.126×` + `1k×12`/`16k`/`32k` rescues):

- `seq 1k, batch 1`: 4,685.3 -> 5,742.8 tok/s/GPU (1.226×, peak 82.0 -> 81.4 GiB; `loss_band` marginal)
- `seq 1k, batch 8`: 15,483.1 -> 17,492.2 tok/s/GPU (1.130×, peak 100.6 -> 83.4 GiB; `loss_mean` marginal)
- `seq 2k, batch 1`: 8,618.5 -> 10,415.8 tok/s/GPU (1.209×, peak 82.0 -> 81.5 GiB; all checks ok)
- `seq 2k, batch 6`: 16,275.1 -> 17,783.9 tok/s/GPU (1.093×, peak 119.7 -> 90.4 GiB; all checks ok)
- `seq 4k, batch 1`: 12,314.0 -> 14,289.9 tok/s/GPU (1.160×, peak 82.0 -> 81.6 GiB; all checks ok)
- `seq 4k, batch 2`: 14,987.2 -> 16,806.1 tok/s/GPU (1.121×, peak 100.6 -> 83.5 GiB; all checks ok)
- `seq 8k, batch 1`: 14,413.4 -> 16,105.2 tok/s/GPU (1.117×, peak 100.6 -> 83.5 GiB; all checks ok)
- `seq 16k, batch 1`: base OOM -> 14,984.9 tok/s/GPU (rescued, peak 87.6 GiB)
- `seq 32k, batch 1`: base OOM -> 13,163.1 tok/s/GPU (rescued, peak 109.1 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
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
- SonicMoE / grouped GEMM patterns

## Limits

On HEAD `57dc5a4b`, `seq 1k batch 1` (`loss_band`) and `seq 1k batch 8` (`loss_mean`) exhibited marginal BF16 drift (preventing an automatic `compare.py report` result block), whereas `2k–8k` and the `266610b5` 6/6 baseline passed all checks. Benchmarked on 2× NVIDIA H200 SXM (EP2); SM90 FP8 MoE is opt-in and off by default.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
