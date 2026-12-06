# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal, lovable
- Team lead: @parcadei
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

We accelerated Halo's CPU dataset preparation and tokenization pipeline for Mistral Small 4 across `halo/data/preprocessed/text_batch.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/tokenization.py`, and `halo/data/sources/loading.py`. First, we built a native SIMD BPE engine with a 64-byte SIMD bitmask pretokenizer and L1/L2 token piece caches (`00fffa52`), preserving exact byte-level BPE merge semantics and `batch_digests` parity. Second, we replaced multi-pass Python/Arrow materializations with column-projected streaming Parquet-to-IPC Best-Fit-Decreasing (BFD) packing and lock-free worker scheduling (`cc13dd30`). Third, we pruned heavy cold-start imports in text-only preparation (`24535920`) and defaulted `HALO_PARQUET_PAGE_OVERLAP=0` (`a23ca0d6`) for deterministic memory and cold-launch speed. Chunk-equivalence and pipeline invariants are formally verified by our clean-room Apache-2.0 Zero-Mathlib Lean 4.34 (`458` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` Gate B) verifier (`<VERIFIER_REPO_URL>`) and surfaced in our Lovable Proof Explorer (`<LOVABLE_URL>`).

## Result

Measured on 16 pinned CPUs (`CPUs 0-15`, cold run of the whole 100,000-row `HuggingFaceFW/fineweb-edu` `sample-10BT` sample per launch, 1 discarded warm-up, 3 interleaved repeats, base `db5cca3f2f52`), passing every check (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`):

- **Primary (`mistral-small-4-data-processing-cpu16`)**: **127,713.9** vs **1,767.5** rows/s (**72.255×**, +7,125.54%); median launch-to-exit reduced from **83.7 s -> 27.1 s** (saving 56.6 s end-to-end).
- **Companion (`mistral-small-4-tokenization-cpu16`)**: **125,513,738.4** vs **1,943,134.3** text-tokens/s (**64.593×**, +6,359.34%); median launch-to-exit reduced from **73.9 s -> 19.7 s** (all 4 checks GREEN).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only (16 pinned CPUs, no GPU required); takes ~2 minutes per single launch from a populated HF cache. Companion tokenization row: `python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16`.

## Platforms used

- **Modal**: Ran isolated 16-CPU pinned container verification and `compare.py run` sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`<LOVABLE_URL>`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyArrow (`https://github.com/apache/arrow`)
- HuggingFace Datasets & Tokenizers (`https://github.com/huggingface/tokenizers`)

## Limits

CPU-only data preprocessing and tokenization track (`run.hardware` left empty per manifest specification). Benchmarked on 16 pinned x86_64 CPUs; SIMD fast paths target AVX2/AVX-512 with a scalar C fallback for other architectures.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
