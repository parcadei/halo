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

Halo compiles the embedded C99 in `halo/data/preprocessed/native_text_engine.py` and loads it through Python's `ctypes`. The pretokenizer classifies 64 bytes at a time using AVX2 where available. Two cache levels reuse BPE results for repeated pieces. For eligible local Parquet files, Halo reads only the text column, packs tokenized rows with best-fit decreasing and streams batches to Arrow IPC.

After the measured commit, we deferred imports for text-only preparation and added optional page overlap. By default, Halo decompresses the projected pages before tokenization. Set `HALO_PARQUET_PAGE_OVERLAP=1` to try bounded decoding alongside tokenization and packing.

Chunk-equivalence and pipeline invariants are formally verified by our standalone Apache-2.0 Zero-Mathlib Lean 4.34 (`463` live-verified theorems, `7/7` NativeTrust PASS) + Z3 (`21/21` matched admission backtest verdicts) verifier (`https://github.com/parcadei/halo-ptx-verifier`) and surfaced in our Lovable Proof Explorer (`https://learnwithdei.lovable.app/watch/opt-mistral`).

## Result

Both receipts compare `00fffa52` with base `db5cca3f2f52` on 16 pinned x86_64 vCPUs, CPUs 0–15. Each cold launch processed the full 100,000-row sample from `HuggingFaceFW/fineweb-edu`, subset `sample-10BT`. After one discarded warm-up per side, all three interleaved repeats passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`.

| Reference row | Base | `00fffa52` | Speedup | Median launch to exit, base to head |
|---|---:|---:|---:|---:|
| `mistral-small-4-data-processing-cpu16` | 1,767.5 rows/s | 127,713.9 rows/s | 72.255× | 83.7 s to 27.1 s |
| `mistral-small-4-tokenization-cpu16` | 1,943,134.3 text-tokens/s | 125,513,738.4 text-tokens/s | 64.593× | 73.9 s to 19.7 s |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only (16 pinned CPUs, no GPU required); takes ~2 minutes per single launch from a populated HF cache. Companion tokenization row: `python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16`.

## Platforms used

- **Modal**: Ran isolated 16-CPU pinned container verification and `compare.py run` sweeps against `db5cca3f2f52`.
- **Lovable**: Hosts the interactive Proof Explorer & benchmark telemetry writeup (`https://learnwithdei.lovable.app/watch/opt-mistral`), linking official receipts with tamper-evident Lean 4.34 + Z3 verifier certificates.

## What it builds on

- PyArrow (`https://github.com/apache/arrow`)
- HuggingFace Datasets & Tokenizers (`https://github.com/huggingface/tokenizers`)

## Limits

CPU-only preprocessing and tokenization. No GPU performance was measured. The pretokenizer also supports SSE2, NEON and scalar C.

## Acknowledgment

- Rules read and accepted by: @parcadei, 2026-12-02
