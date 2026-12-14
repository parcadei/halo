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

We optimized GPT-OSS-20B 2-GPU EP2 SFT across `halo/models/`, `halo/kernels/`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/`. First, we packed the 24 MoE layers' `gate_proj` and `up_proj` weights and biases into fused `gate_up` tensors (`387` optimizer parameter tensors vs `435` unpacked = `24 × 2` fused tensors, `0` frozen parameters; every packed expert parameter receives gradients and optimizer hook updates, verified by unit tests in `9cdd8aa2`). Second, we fused half-width RoPE with exact upstream BF16 product rounding (`(x1*c).to(bf16) ± (x2*s).to(bf16)`, `9c825316`, matching upstream `GptOssAttention` to 15 decimal places), fused cross-entropy, tuned Triton memory access (`834c9ab1`), improved SonicMoE scheduling and DeepEP hidden padding, and added fused BF16 AdamW launch planning while keeping SM90 FP8 MoE (`57dc5a4b`) and QuACK SwiGLU epilogue (`148af8e8`) opt-in to preserve exact BF16 loss fidelity. Third, activation and memory optimizations reduced peak VRAM by `17.1–28.9 GiB` across large shapes and rescued `1k×12`, `16k×1`, and `32k×1` on 2× H200. All EP2 dispatch, routing-descent, memory-budget, and FP8 admission invariants are verified by our standalone Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` matched admission backtest verdicts) verifier (`https://github.com/parcadei/halo-ptx-verifier`) and surfaced in our Lovable Proof Explorer (`https://learnwithdei.lovable.app/watch/opt-gpt-oss`).

## Result

Official 3-repeat `compare.py run gpt-oss-20b-sft-ep2` on 2× NVIDIA H200 SXM (25 steps, 1 discarded warm-up, 3 interleaved repeats, seed 42, base `db5cca3f2f52`, head `9c825316`, `0` env flags): **12,511.4** vs **10,952.2** tokens/s/GPU geometric mean across all 6 shared points (**1.142×**, +14.2%, **6/6 points outside noise**, **6/6 passing all 7 parity checks** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` with zero parity failures), plus 3/3 OOM rescues (`1k×12`, `16k×1`, `32k×1`):

- `seq 1k, batch 1`: 4,746.9 -> **5,530.0** tok/s/GPU (**1.165×**; 7/7 checks ok)
- `seq 1k, batch 12`: base OOM (fit 1/3 repeats at memory limit) -> **17,928.6** tok/s/GPU (fit 3/3 repeats on head)
- `seq 2k, batch 1`: 8,590.0 -> **10,350.3** tok/s/GPU (**1.205×**; 7/7 checks ok)
- `seq 2k, batch 5`: 15,921.8 -> **17,669.2** tok/s/GPU (**1.110×**; 7/7 checks ok)
- `seq 4k, batch 1`: 12,300.7 -> **14,245.5** tok/s/GPU (**1.158×**; 7/7 checks ok)
- `seq 4k, batch 2`: 14,995.6 -> **16,663.3** tok/s/GPU (**1.111×**; 7/7 checks ok)
- `seq 8k, batch 1`: 14,411.8 -> **15,977.2** tok/s/GPU (**1.109×**; 7/7 checks ok)
- `seq 16k, batch 1`: base OOM -> **14,836.2** tok/s/GPU (rescued 3/3)
- `seq 32k, batch 1`: base OOM -> **12,986.1** tok/s/GPU (rescued 3/3)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires 2× NVIDIA H200 GPUs; takes ~4 minutes per single-point launch from a populated HF cache.

## Platforms used

- **Modal**: Ran isolated 2× H200 EP2 verification and reference-row sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-gpt-oss`), linking official benchmark receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyTorch (`https://github.com/pytorch/pytorch`)
- Triton (`https://github.com/triton-lang/triton`)
- FlashAttention (`https://github.com/Dao-AILab/flash-attention`)
- DeepEP (`https://github.com/deepseek-ai/DeepEP`)
- SonicMoE / grouped GEMM patterns

## Limits

Benchmarked on 2× NVIDIA H200 SXM (EP2, BF16 default, `0` env flags). All 6 shared points pass 7/7 parity checks; at `seq 1k, batch 12` the baseline sits at the H200 memory limit (fitting 1/3 repeats) while head fits all 3/3 repeats cleanly (`17,928.6` tok/s/GPU). SM90 FP8 MoE (`57dc5a4b`) and QuACK SwiGLU epilogue (`148af8e8`) remain opt-in and off by default.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
