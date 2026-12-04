#!/usr/bin/env python
"""Direct Parquet loading, fast batched Rust raw-text tokenization and non-pickling in-memory packing parity."""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
import os
import pickle
import random
import struct
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_from_disk
from datasets.table import InMemoryTable, MemoryMappedTable
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.collators import collator_rules
from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import native_text_engine, preparation, prepare_dataset_tool, text_batch
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments
from halo.data.preprocessed.text_batch import (
    fast_tokenize_and_pack_text_dataset,
    supports_fast_text_dataset,
    supports_fast_text_pack,
    supports_fast_text_tokenization,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

_WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "lambda", "sigma", "omega", "kappa", "tau")
_EOS = "<eos>"
_PAD = "<pad>"
_SPECIAL = "<|special|>"


def _sample_texts(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(1, 24))) for _ in range(count)]


@pytest.fixture(scope="module")
def bpe_tokenizer() -> PreTrainedTokenizerFast:
    """In-process byte-level BPE fast tokenizer with special tokens; needs no network."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=[_EOS, _PAD, _SPECIAL],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_sample_texts(64), trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=_EOS,
        pad_token=_PAD,
        additional_special_tokens=[_SPECIAL],
    )


def _fresh_tokenizer(base: PreTrainedTokenizerFast, *, split_special_tokens: bool = False) -> PreTrainedTokenizerFast:
    backend = Tokenizer.from_str(base.backend_tokenizer.to_str())
    backend.no_truncation()
    backend.no_padding()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=_EOS,
        pad_token=_PAD,
        additional_special_tokens=[_SPECIAL],
        split_special_tokens=split_special_tokens,
    )


def _stock_tokenize_rows(
    rows: list[str | None], tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> list[dict]:
    """Reference output from the stock per-row processor followed by ``is_valid_example``."""
    processor = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    out = []
    for text in rows:
        processed = processor({config.text_field: text})
        if is_valid_example(processed):
            out.append(processed)
    return out


# ---------------- Direct PyArrow Parquet loading ----------------


def test_direct_parquet_load_reads_in_memory_with_collision_free_fingerprint(tmp_path):
    # Include >64 KiB of rows so an equal-length interior edit tests full-file hashing (not just head/footer).
    rows = [f"row-{i:05d} " + ("alpha beta gamma " * 4) for i in range(1_200)]
    rows_swapped = list(rows)
    rows_swapped[600], rows_swapped[601] = rows_swapped[601], rows_swapped[600]
    path_a = tmp_path / "node0" / "sample.parquet"
    path_b = tmp_path / "node1" / "copy.parquet"
    path_c = tmp_path / "node0" / "edited.parquet"
    path_a.parent.mkdir()
    path_b.parent.mkdir()
    pq.write_table(pa.table({"text": rows}), path_a)
    path_b.write_bytes(path_a.read_bytes())
    os.utime(path_a, (1_000_000, 1_000_000))
    os.utime(path_b, (2_000_000, 2_000_000))
    pq.write_table(pa.table({"text": rows_swapped}), path_c)

    loaded_a = load_dataset_from_source(str(path_a))
    loaded_b = load_dataset_from_source(str(path_b))
    loaded_c = load_dataset_from_source(str(path_c))

    assert isinstance(loaded_a, DatasetDict) and "train" in loaded_a
    assert isinstance(loaded_a["train"]._data, InMemoryTable)
    assert loaded_a["train"]["text"][:3] == rows[:3]
    assert loaded_a["train"]._fingerprint == loaded_b["train"]._fingerprint
    assert 0 < len(loaded_a["train"]._fingerprint) <= 64
    assert loaded_c["train"]._fingerprint != loaded_a["train"]._fingerprint


def test_direct_parquet_load_accounts_for_uncompressed_size_and_cgroup_limit(tmp_path, monkeypatch):
    # Distinct highly compressible rows (avoiding dictionary dedup): tiny on disk under zstd, >2 MiB uncompressed.
    path = tmp_path / "compressed.parquet"
    pq.write_table(pa.table({"text": [f"row-{i:05d}-" + ("a" * 4096) for i in range(500)]}), path, compression="zstd")
    disk_bytes = os.path.getsize(path)
    uncompressed = loading._parquet_uncompressed_bytes(str(path))
    assert uncompressed is not None and uncompressed > disk_bytes * 20

    # Host RAM looks large, but cgroup headroom is below uncompressed * headroom -> must fall back.
    monkeypatch.setattr(loading, "available_host_ram_bytes", lambda: 64 << 30)
    monkeypatch.setattr(loading, "cgroup_available_ram_bytes", lambda: uncompressed * 2)
    use_direct, estimated = loading._supports_direct_parquet_load(str(path))
    assert not use_direct and estimated >= uncompressed


@pytest.mark.parametrize("payload", [b"not a parquet file", b""], ids=["corrupt-bytes", "empty-file"])
def test_corrupt_parquet_raises_file_not_found_error(tmp_path, payload):
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(payload)
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(bad))


def test_direct_parquet_load_falls_back_when_ram_is_tight(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["alpha", "beta"]}), path)
    monkeypatch.setattr(loading, "available_host_ram_bytes", lambda: 1)

    use_direct, size = loading._supports_direct_parquet_load(str(path))
    assert not use_direct and size > 0

    called = []
    real_load = loading.load_dataset

    def _recording_load(*args, **kwargs):
        called.append((args, kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(loading, "load_dataset", _recording_load)
    loaded = load_dataset_from_source(str(path))
    assert len(called) == 1
    assert loaded["train"]["text"] == ["alpha", "beta"]


def test_direct_parquet_load_falls_back_on_multi_rank(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["alpha", "beta"]}), path)
    monkeypatch.setattr(loading, "is_multi_rank_run", lambda: True)
    use_direct, size = loading._supports_direct_parquet_load(str(path))
    assert not use_direct and size == 0


def test_direct_parquet_load_clamps_pyarrow_threads_to_available_cpus(monkeypatch):
    orig_cpu, orig_io = pa.cpu_count(), pa.io_thread_count()
    try:
        monkeypatch.setattr(loading, "available_cpu_count", lambda: 1)
        loading._clamp_pyarrow_threads()
        assert pa.cpu_count() <= 1
        assert pa.io_thread_count() <= 1
    finally:
        pa.set_cpu_count(orig_cpu)
        pa.set_io_thread_count(orig_io)


# ---------------- Fast batched Rust raw-text tokenization ----------------


@pytest.mark.parametrize("pack_sequences", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["with-eos", "no-eos"])
def test_fast_text_tokenization_matches_stock_row_processor_bit_for_bit(bpe_tokenizer, pack_sequences, append_eos):
    rows = [
        "alpha beta gamma",
        "",
        None,
        "   ",
        "Ünïcodé — em—dashes… 🚀🔥 alpha",
        f"alpha {_SPECIAL} beta",
        " ".join(_WORDS) * 4,  # strictly exceeds max_length=12
        "tau",
    ]
    dataset = Dataset.from_dict({"text": rows, "extra_col": list(range(len(rows)))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=12,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=2,
    )
    tok_fast = _fresh_tokenizer(bpe_tokenizer)
    tok_ref = _fresh_tokenizer(bpe_tokenizer)

    fast = tokenize_dataset(dataset, tok_fast, config, split_name="train")
    ref = _stock_tokenize_rows(rows, tok_ref, config)

    assert isinstance(fast._data, InMemoryTable)
    assert "extra_col" not in fast.column_names
    assert fast.features["input_ids"] == Sequence(Value("int32")) or fast.data.schema.field(
        "input_ids"
    ).type == pa.list_(pa.int32())
    assert fast["input_ids"] == [row["input_ids"] for row in ref]
    assert "attention_mask" in fast.column_names
    assert fast.data.schema.field("attention_mask").type == pa.list_(pa.int8())
    assert fast["attention_mask"] == [row["attention_mask"] for row in ref]

    fast_no_mask = tokenize_dataset(
        dataset, _fresh_tokenizer(bpe_tokenizer), config, split_name="train", include_attention_mask=False
    )
    assert "attention_mask" not in fast_no_mask.column_names
    assert fast_no_mask["input_ids"] == [row["input_ids"] for row in ref]


def test_fast_text_tokenization_multithreaded_order_and_indices(bpe_tokenizer):
    rng = random.Random(7)
    rows: list[str | None] = []
    for i in range(4_500):
        if i % 37 == 0:
            rows.append("")
        elif i % 53 == 0:
            rows.append(None)
        else:
            length = rng.randrange(1, 80) if i % 11 == 0 else rng.randrange(1, 12)
            rows.append(" ".join(rng.choice(_WORDS) for _ in range(length)))

    dataset = Dataset.from_dict({"text": rows})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        append_eos=True,
        num_proc=4,
    )
    fast = tokenize_dataset(dataset, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    ref = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), config)
    assert fast["input_ids"] == [row["input_ids"] for row in ref]

    # Respects Dataset._indices from .select() and .train_test_split().
    selected = dataset.select([2500, 10, 1234, 0, 53, 99])
    assert selected._indices is not None
    fast_sel = tokenize_dataset(selected, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    ref_sel = _stock_tokenize_rows(selected["text"], _fresh_tokenizer(bpe_tokenizer), config)
    assert fast_sel["input_ids"] == [row["input_ids"] for row in ref_sel]

    splits = dataset.train_test_split(test_size=0.1, seed=42)
    assert splits["test"]._indices is not None
    fast_test = tokenize_dataset(splits["test"], _fresh_tokenizer(bpe_tokenizer), config, split_name="test")
    ref_test = _stock_tokenize_rows(splits["test"]["text"], _fresh_tokenizer(bpe_tokenizer), config)
    assert fast_test["input_ids"] == [row["input_ids"] for row in ref_test]


@pytest.mark.parametrize("pack_sequences", [True, False], ids=["packed", "unpacked"])
def test_fast_text_tokenization_ignores_stale_backend_truncation_and_padding(bpe_tokenizer, pack_sequences):
    rows = [" ".join(_WORDS) * 3, "alpha beta", "gamma delta epsilon"]
    dataset = Dataset.from_dict({"text": rows})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=16,
        pack_sequences=pack_sequences,
        append_eos=True,
        num_proc=1,
    )
    stale = _fresh_tokenizer(bpe_tokenizer)
    stale.backend_tokenizer.enable_truncation(max_length=2)
    stale.backend_tokenizer.enable_padding(length=10)

    fast = tokenize_dataset(dataset, stale, config, split_name="train")
    ref = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), config)

    assert fast["input_ids"] == [row["input_ids"] for row in ref]
    clean_fast = tokenize_dataset(dataset, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    assert fast._fingerprint == clean_fast._fingerprint
    assert stale.backend_tokenizer.truncation == {
        "max_length": 2,
        "stride": 0,
        "strategy": "longest_first",
        "direction": "right",
    }
    assert stale.backend_tokenizer.padding is not None


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_fast_text_tokenization_respects_split_special_tokens(bpe_tokenizer, split_special_tokens):
    rows = [f"alpha {_SPECIAL} beta", f"{_SPECIAL} gamma"]
    dataset = Dataset.from_dict({"text": rows})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=64,
        pack_sequences=True,
        append_eos=True,
        num_proc=1,
    )
    fast = tokenize_dataset(
        dataset, _fresh_tokenizer(bpe_tokenizer, split_special_tokens=split_special_tokens), config
    )
    ref = _stock_tokenize_rows(
        rows, _fresh_tokenizer(bpe_tokenizer, split_special_tokens=split_special_tokens), config
    )
    assert fast["input_ids"] == [row["input_ids"] for row in ref]


@pytest.mark.parametrize("rows", [["", "", ""], ["", None, ""]], ids=["empty-strings", "empty-and-null"])
def test_fast_text_tokenization_all_rejected_raises_value_error(bpe_tokenizer, rows):
    dataset = Dataset.from_dict({"text": rows})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, _fresh_tokenizer(bpe_tokenizer), config)


def test_fast_text_tokenization_eligibility_guards(bpe_tokenizer, monkeypatch):
    text_cfg = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=32)
    chat_cfg = PreprocessingConfig(model_name_or_path="fake/model", mode="chat", max_length=32)
    vlm_cfg = PreprocessingConfig(model_name_or_path="fake/model", mode="chat", is_vlm=True, max_length=32)

    assert supports_fast_text_tokenization(bpe_tokenizer, text_cfg)
    assert not supports_fast_text_tokenization(bpe_tokenizer, chat_cfg)
    assert not supports_fast_text_tokenization(bpe_tokenizer, vlm_cfg)

    # GigatokenTokenizerProxy spoofs __class__, so isinstance() is True while type() catches it.
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", bpe_tokenizer)
    object.__setattr__(proxy, "_compat", None)
    assert isinstance(proxy, PreTrainedTokenizerFast)
    assert not supports_fast_text_tokenization(proxy, text_cfg)

    class _CustomEncode(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    class _CustomCall(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    custom_enc = _CustomEncode(tokenizer_object=Tokenizer.from_str(bpe_tokenizer.backend_tokenizer.to_str()))
    custom_call = _CustomCall(tokenizer_object=Tokenizer.from_str(bpe_tokenizer.backend_tokenizer.to_str()))
    assert not supports_fast_text_tokenization(custom_enc, text_cfg)
    assert not supports_fast_text_tokenization(custom_call, text_cfg)

    monkeypatch.setattr(text_batch, "is_multi_rank_run", lambda: True)
    assert not supports_fast_text_tokenization(bpe_tokenizer, text_cfg)


def test_fast_text_dataset_rejects_string_view_and_oversized_disk_table(tmp_path, bpe_tokenizer, monkeypatch):
    text_cfg = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=32, num_proc=2)
    view_table = pa.table({"text": pa.array(["alpha beta"] * 2_500, type=pa.string_view())})
    view_ds = Dataset(InMemoryTable(view_table))
    assert not supports_fast_text_dataset(view_ds, text_cfg)

    disk_path = tmp_path / "disk_text"
    Dataset.from_dict({"text": ["alpha beta", "gamma delta"]}).save_to_disk(str(disk_path))
    disk_ds = load_from_disk(str(disk_path))
    assert isinstance(disk_ds._data, MemoryMappedTable)
    monkeypatch.setattr(text_batch, "available_host_ram_bytes", lambda: 1)
    assert not supports_fast_text_dataset(disk_ds, text_cfg)
    # InMemoryTable also honors the host/cgroup RAM guard.
    in_mem_ds = Dataset.from_dict({"text": ["alpha beta", "gamma delta"]})
    assert isinstance(in_mem_ds._data, InMemoryTable)
    assert not supports_fast_text_dataset(in_mem_ds, text_cfg)


def test_fast_text_tokenization_emits_operation_clock_logs(bpe_tokenizer, caplog):
    dataset = Dataset.from_dict({"text": ["alpha beta", "gamma delta"]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=32, pack_sequences=True, num_proc=1
    )
    with caplog.at_level(logging.INFO, logger="halo"):
        tokenize_dataset(dataset, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    messages = [record.getMessage() for record in caplog.records]
    assert "[tokenizing train] Main (rank 0)..." in messages
    assert "[tokenizing train] Main (rank 0) completed" in messages


# ---------------- Non-pickling in-memory coordinated_pack ----------------


def _in_memory_documents(dtype: str, num_docs: int = 2_503, seq_length: int = 64) -> Dataset:
    rng = np.random.default_rng(0)
    long_docs = rng.random(num_docs) < 0.1
    lengths = np.where(long_docs, rng.integers(seq_length, 3 * seq_length, num_docs), rng.integers(0, 40, num_docs))
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    features = Features({"input_ids": Sequence(Value(dtype)), "attention_mask": Sequence(Value("int32"))})
    return Dataset.from_dict(
        {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]},
        features=features,
    )


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_in_memory_coordinated_pack_matches_trl_across_batches_and_widths(
    tmp_path, monkeypatch, caplog, strategy, dtype
):
    seq_length = 64
    cache_dir = tmp_path / f"cache-{strategy}-{dtype}"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    documents = _in_memory_documents(dtype=dtype, seq_length=seq_length)
    assert isinstance(documents._data, InMemoryTable)

    reference = pack_dataset(documents, seq_length, strategy, map_kwargs={"keep_in_memory": True}).remove_columns(
        "attention_mask"
    )
    halo_columns = ["seq_lengths"] if strategy == "wrapped" else []

    def _forbid_map(*args, **kwargs):
        raise AssertionError("in-memory coordinated_pack must not invoke Dataset.map")

    monkeypatch.setattr(Dataset, "map", _forbid_map)

    for num_proc in (1, 2, 4):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="halo"):
            packed = coordinated_pack(documents, seq_length, strategy, split="train", num_proc=num_proc)
        assert isinstance(packed._data, InMemoryTable)
        assert "attention_mask" not in packed.column_names
        assert not cache_dir.exists() or list(cache_dir.iterdir()) == []
        trl_columns = packed.remove_columns(halo_columns)
        assert trl_columns.with_format(None)[:] == reference.with_format(None)[:]
        assert trl_columns.features == reference.features
        if strategy == "wrapped":
            assert [sum(pieces) for pieces in packed["seq_lengths"]] == [len(ids) for ids in packed["input_ids"]]
        messages = [record.getMessage() for record in caplog.records]
        assert "[packing the train split] Main (rank 0)..." in messages
        assert "[packing the train split] Main (rank 0) completed" in messages


def test_coordinated_pack_preserves_pack_batches_monkeypatch(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    calls = []
    real_pack = coordinated_map_module._pack_batches

    def _patched(*args, **kwargs):
        calls.append(1)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(coordinated_map_module, "_pack_batches", _patched)
    ds = Dataset.from_dict({"input_ids": [[1, 2], [3, 4]]})
    packed = coordinated_pack(ds, seq_length=4, strategy="bfd", num_proc=1)
    assert len(calls) == 1
    assert packed["input_ids"] == [[1, 2, 3, 4]]


def test_in_memory_coordinated_pack_refuses_empty_split(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    empty = Dataset.from_dict({"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}).select([])
    with pytest.raises(ValueError, match="Cannot pack the eval split: it has no rows"):
        coordinated_pack(empty, seq_length=8, strategy="wrapped", split="eval", num_proc=2)


def test_coordinated_pack_keeps_disk_backed_dataset_off_in_memory_path_under_scratch(tmp_path, monkeypatch):
    disk_path = tmp_path / "disk_ids"
    Dataset.from_dict({"input_ids": [[1, 2], [3, 4], [5, 6]]}).save_to_disk(str(disk_path))
    disk_ds = load_from_disk(str(disk_path))
    assert isinstance(disk_ds._data, MemoryMappedTable)

    def _forbid_in_memory(*args, **kwargs):
        raise AssertionError("MemoryMappedTable must stay on Dataset.map even when caching is disabled")

    monkeypatch.setattr(coordinated_map_module, "_pack_in_memory", _forbid_in_memory)
    with scratch_dataset_maps(tmp_path / "scratch"):
        packed = coordinated_pack(disk_ds, seq_length=6, strategy="bfd", split="train", num_proc=1)
    assert len(packed) == 1
    assert packed["input_ids"] == [[1, 2, 3, 4, 5, 6]]


def test_in_memory_coordinated_pack_handles_all_empty_batch_and_int32_collator_roundtrip(
    tmp_path, bpe_tokenizer, monkeypatch
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    # First 1,000-row batch is all empty documents so wrapped packing produces a 0-row chunk for batch 0.
    ids = [[]] * 1_000 + [[2, 3, 4], [5, 6]]
    features = Features({"input_ids": Sequence(Value("int32"))})
    documents = Dataset.from_dict({"input_ids": ids}, features=features)
    packed = coordinated_pack(documents, seq_length=8, strategy="wrapped", split="train", num_proc=2)
    assert packed["input_ids"] == [[2, 3, 4, 5, 6]]
    assert packed["seq_lengths"] == [[3, 2]]

    # Also verify bfd matches TRL's on_seq_length_overflow="truncate" semantics on oversized rows.
    bfd_docs = Dataset.from_dict({"input_ids": [[1] * 20, [2, 3, 4], [5, 6]]}, features=features)
    bfd_packed = coordinated_pack(bfd_docs, seq_length=8, strategy="bfd", split="train", num_proc=2)
    bfd_ref = pack_dataset(bfd_docs, 8, "bfd", map_kwargs={"keep_in_memory": True})
    assert bfd_packed["input_ids"] == bfd_ref["input_ids"]

    saved_dir = tmp_path / "saved_packed"
    packed.save_to_disk(str(saved_dir))
    reloaded = load_from_disk(str(saved_dir))
    collator = DataCollatorWithPacking(_fresh_tokenizer(bpe_tokenizer))
    batch = collator([reloaded[0]])
    assert batch["input_ids"].tolist() == [[2, 3, 4, 5, 6]]
    assert "attention_mask" not in batch


# ---------------- Wave 2B: tokenizer fast-path, forked IPC framing, fast local loads ----------------


def test_build_shared_tokenizer_skips_reparse_on_clean_backend_and_matches_canonical_json(bpe_tokenizer, monkeypatch):
    clean = _fresh_tokenizer(bpe_tokenizer, split_special_tokens=False)
    ref_clone = Tokenizer.from_str(clean.backend_tokenizer.to_str())
    ref_clone.no_truncation()
    ref_clone.no_padding()
    expected_json = ref_clone.to_str()

    real_from_str = Tokenizer.from_str

    def _forbid_reparse(*args, **kwargs):
        raise AssertionError("clean backend_tokenizer must not be reparsed when split_special_tokens matches")

    monkeypatch.setattr(text_batch.Tokenizer, "from_str", _forbid_reparse)
    shared, canonical = text_batch._build_shared_tokenizer(clean.backend_tokenizer, split_special_tokens=False)
    assert shared is clean.backend_tokenizer
    assert canonical == expected_json

    # Differing split_special_tokens clones once without mutating the caller's backend tokenizer.
    monkeypatch.setattr(text_batch.Tokenizer, "from_str", real_from_str)
    cloned, cloned_json = text_batch._build_shared_tokenizer(clean.backend_tokenizer, split_special_tokens=True)
    assert cloned is not clean.backend_tokenizer
    assert cloned_json == expected_json
    assert getattr(clean.backend_tokenizer, "encode_special_tokens", False) is False
    assert getattr(cloned, "encode_special_tokens", True) is True

    # Stale truncation/padding triggers the clean-clone path and preserves exact canonical JSON.
    stale = _fresh_tokenizer(bpe_tokenizer)
    stale.backend_tokenizer.enable_truncation(max_length=4)
    stale.backend_tokenizer.enable_padding(length=8)
    cleaned, cleaned_json = text_batch._build_shared_tokenizer(stale.backend_tokenizer, split_special_tokens=False)
    assert cleaned is not stale.backend_tokenizer
    assert cleaned.truncation is None and cleaned.padding is None
    assert stale.backend_tokenizer.truncation is not None and stale.backend_tokenizer.padding is not None
    assert cleaned_json == expected_json


def test_lpt_partition_ordering_and_static_attention_mask_buffer_sharing():
    rows: list[str | None] = [
        "a",
        None,
        "x" * 2000,
        "bc",
        "",
        "y" * 500,
        "z" * 4000,
        "d",
        "w" * 100,
        "v" * 1500,
    ]
    raw_col = pa.chunked_array([pa.array(rows, type=pa.string())])
    weighted = text_batch._partition_by_byte_length_with_weights(raw_col, None, 5)
    assert [start for start, _, _ in weighted][0] == 0
    assert [end for _, end, _ in weighted][-1] == len(rows)
    for start, end, weight in weighted:
        expected_weight = sum(len(s.encode("utf-8")) for s in rows[start:end] if isinstance(s, str))
        assert weight == expected_weight

    order = text_batch._lpt_task_order(weighted)
    assert sorted(order) == list(range(len(weighted)))
    ordered_keys = [(-weighted[idx][2], idx) for idx in order]
    assert ordered_keys == sorted(ordered_keys)

    chunks = [
        pa.array([[1, 2, 3], [4]], type=pa.list_(pa.int32())),
        pa.array([[5, 6, 7, 8, 9, 10]], type=pa.list_(pa.int32())),
        pa.array([[11, 12]], type=pa.list_(pa.int32())),
    ]
    masks = text_batch._build_static_attention_masks(chunks)
    assert [m.to_pylist() for m in masks] == [[[1, 1, 1], [1]], [[1, 1, 1, 1, 1, 1]], [[1, 1]]]
    assert all(m.type == pa.list_(pa.int8()) for m in masks)
    base_addr = masks[0].values.buffers()[1].address
    assert all(m.values.buffers()[1].address == base_addr for m in masks)


@pytest.mark.parametrize("value_type", [pa.int32(), pa.int64()], ids=["int32", "int64"])
def test_token_pipe_framing_roundtrip_out_of_order_large_payload_and_errors(value_type):
    list_type = pa.list_(value_type)
    # Task 2 spans >256 KiB so writes exceed kernel pipe capacity and exercise non-blocking selector loops.
    large_rows = [[i + j for j in range(64)] for i in range(1_200)]
    expected_tasks: list[list[pa.Array]] = [
        [pa.array([[1, 2], [3]], type=list_type)],
        [],  # All rows dropped in task 1.
        [pa.array(large_rows[:600], type=list_type), pa.array(large_rows[600:], type=list_type)],
        [pa.array([[42, 43, 44]], type=list_type)],
    ]
    r0, w0 = os.pipe()
    r1, w1 = os.pipe()

    def _writer(fd: int, items: list[tuple[int, list[pa.Array]]]) -> None:
        try:
            for task_id, chunks in items:
                text_batch._serialize_token_task(fd, task_id, chunks)
        finally:
            os.close(fd)

    # Deliver tasks deliberately out of order across two concurrent pipes.
    t0 = threading.Thread(target=_writer, args=(w0, [(3, expected_tasks[3]), (1, expected_tasks[1])]))
    t1 = threading.Thread(target=_writer, args=(w1, [(2, expected_tasks[2]), (0, expected_tasks[0])]))
    t0.start()
    t1.start()
    try:
        drained = text_batch._drain_token_pipes([r0, r1], len(expected_tasks), value_type)
    finally:
        os.close(r0)
        os.close(r1)
        t0.join(timeout=10)
        t1.join(timeout=10)

    table = text_batch._assemble_tokenized_table(drained, list_type, include_attention_mask=True)
    expected_ids = [[1, 2], [3], *large_rows, [42, 43, 44]]
    assert table.schema.field("input_ids").type == list_type
    assert table.column("input_ids").to_pylist() == expected_ids
    assert table.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected_ids]

    # Error frame propagates worker exception message.
    re_fd, we_fd = os.pipe()
    text_batch._send_token_error(we_fd, ValueError("boom-tokenize"))
    os.close(we_fd)
    try:
        with pytest.raises(RuntimeError, match="ValueError: boom-tokenize"):
            text_batch._drain_token_pipes([re_fd], 1, value_type)
    finally:
        os.close(re_fd)

    # Truncated header raises loudly.
    rt_fd, wt_fd = os.pipe()
    os.write(wt_fd, struct.pack("<i", 0))
    os.close(wt_fd)
    try:
        with pytest.raises(RuntimeError, match="mid-header"):
            text_batch._drain_token_pipes([rt_fd], 1, value_type)
    finally:
        os.close(rt_fd)

    # Clean EOF with missing tasks raises loudly.
    rm_fd, wm_fd = os.pipe()
    os.close(wm_fd)
    try:
        with pytest.raises(RuntimeError, match="missing task"):
            text_batch._drain_token_pipes([rm_fd], 2, value_type)
    finally:
        os.close(rm_fd)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="COW os.fork() pool is Linux-only")
def test_forked_tokenization_matches_stock_and_leaves_parent_env_untouched(bpe_tokenizer, monkeypatch):
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    rng = random.Random(19)
    rows: list[str | None] = [
        ""
        if i % 41 == 0
        else None
        if i % 59 == 0
        else " ".join(rng.choice(_WORDS) for _ in range(rng.randrange(1, 35)))
        for i in range(text_batch._MIN_ROWS_PER_WORKER * 3)
    ]
    dataset = Dataset.from_dict({"text": rows})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        append_eos=True,
        num_proc=4,
    )
    forked = tokenize_dataset(dataset, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    ref = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), config)
    assert "TOKENIZERS_PARALLELISM" not in os.environ
    assert forked["input_ids"] == [row["input_ids"] for row in ref]
    assert forked["attention_mask"] == [row["attention_mask"] for row in ref]


def test_pack_pipe_framing_task_ranges_coalesce_and_errors(tmp_path, monkeypatch):
    # Task-range capping keeps <= _MAX_PACK_TASK_PIPE_ITEMS items covering every batch contiguously.
    assert coordinated_map_module._build_pack_task_ranges(3) == [(0, 1), (1, 2), (2, 3)]
    capped = coordinated_map_module._build_pack_task_ranges(2_500)
    assert len(capped) == coordinated_map_module._MAX_PACK_TASK_PIPE_ITEMS
    assert capped[0][0] == 0 and capped[-1][1] == 2_500
    assert all(capped[i][1] == capped[i + 1][0] and capped[i][0] < capped[i][1] for i in range(len(capped) - 1))

    # Multi-pipe Arrow IPC round-trip with empty batch, large payload, and out-of-order completion.
    large_ids = [[i, i + 1, i + 2, i + 3] * 16 for i in range(1_200)]
    tables = [
        pa.table(
            {
                "input_ids": pa.array([[1, 2, 3]], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([[2, 1]], type=pa.list_(pa.int32())),
            }
        ),
        pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([], type=pa.list_(pa.int32())),
            }
        ),
        pa.table(
            {
                "input_ids": pa.array(large_ids, type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([[64] for _ in large_ids], type=pa.list_(pa.int32())),
            }
        ),
    ]
    r0, w0 = os.pipe()
    r1, w1 = os.pipe()

    def _writer(fd: int, items: list[tuple[int, pa.Table]]) -> None:
        try:
            for task_id, tbl in items:
                coordinated_map_module._serialize_pack_task(fd, task_id, tbl)
        finally:
            os.close(fd)

    t0 = threading.Thread(target=_writer, args=(w0, [(2, tables[2])]))
    t1 = threading.Thread(target=_writer, args=(w1, [(1, tables[1]), (0, tables[0])]))
    t0.start()
    t1.start()
    try:
        drained = coordinated_map_module._drain_pack_pipes([r0, r1], len(tables))
    finally:
        os.close(r0)
        os.close(r1)
        t0.join(timeout=10)
        t1.join(timeout=10)

    for actual, expected in zip(drained, tables, strict=True):
        assert actual.equals(expected)

    # Error frame, truncated header, and missing task fail loudly.
    re_fd, we_fd = os.pipe()
    coordinated_map_module._send_pack_error(we_fd, RuntimeError("boom-pack"))
    os.close(we_fd)
    try:
        with pytest.raises(RuntimeError, match="RuntimeError: boom-pack"):
            coordinated_map_module._drain_pack_pipes([re_fd], 1)
    finally:
        os.close(re_fd)

    rt_fd, wt_fd = os.pipe()
    os.write(wt_fd, b"123")
    os.close(wt_fd)
    try:
        with pytest.raises(RuntimeError, match="mid-header"):
            coordinated_map_module._drain_pack_pipes([rt_fd], 1)
    finally:
        os.close(rt_fd)

    rm_fd, wm_fd = os.pipe()
    os.close(wm_fd)
    try:
        with pytest.raises(RuntimeError, match="missing task"):
            coordinated_map_module._drain_pack_pipes([rm_fd], 2)
    finally:
        os.close(rm_fd)

    # Tables with >16 batch chunks are coalesced to 1 chunk by _pack_in_memory.
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    many_docs = _in_memory_documents(dtype="int32", num_docs=17_005, seq_length=64)
    packed = coordinated_pack(many_docs, seq_length=64, strategy="bfd", split="train", num_proc=2)
    assert packed._data.table.column("input_ids").num_chunks == 1


def test_parquet_content_fingerprint_xxhash_fallback_and_overlapped_load(tmp_path, monkeypatch):
    rows = [f"row-{i:05d} " + ("alpha beta gamma " * 4) for i in range(1_200)]
    edited_rows = list(rows)
    edited_rows[600], edited_rows[601] = edited_rows[601], edited_rows[600]
    path_a = tmp_path / "a.parquet"
    path_b = tmp_path / "b.parquet"
    path_c = tmp_path / "c.parquet"
    pq.write_table(pa.table({"text": rows}), path_a)
    path_b.write_bytes(path_a.read_bytes())
    os.utime(path_a, (1_000_000, 1_000_000))
    os.utime(path_b, (2_000_000, 2_000_000))
    pq.write_table(pa.table({"text": edited_rows}), path_c)

    has_xxhash = loading.xxhash is not None
    fp_xx_a = loading._parquet_content_fingerprint(str(path_a))
    fp_xx_b = loading._parquet_content_fingerprint(str(path_b))
    fp_xx_c = loading._parquet_content_fingerprint(str(path_c))
    assert len(fp_xx_a) == 32
    assert fp_xx_a == fp_xx_b
    assert fp_xx_a != fp_xx_c

    monkeypatch.setattr(loading, "xxhash", None)
    fp_sha_a = loading._parquet_content_fingerprint(str(path_a))
    fp_sha_b = loading._parquet_content_fingerprint(str(path_b))
    fp_sha_c = loading._parquet_content_fingerprint(str(path_c))
    assert len(fp_sha_a) == 32
    assert fp_sha_a == fp_sha_b
    assert fp_sha_a != fp_sha_c
    if has_xxhash:
        assert fp_xx_a != fp_sha_a

    # Prove _load_local_parquet overlaps fingerprinting with pq.read_table via a 2-party barrier.
    barrier = threading.Barrier(2, timeout=5.0)
    real_read_table = pq.read_table
    real_fp = loading._parquet_content_fingerprint

    def _barrier_read_table(*args, **kwargs):
        barrier.wait()
        return real_read_table(*args, **kwargs)

    def _barrier_fp(path: str) -> str:
        barrier.wait()
        return real_fp(path)

    monkeypatch.setattr(loading.pq, "read_table", _barrier_read_table)
    monkeypatch.setattr(loading, "_parquet_content_fingerprint", _barrier_fp)
    loaded = loading._load_local_parquet(str(path_a))
    assert loaded["train"]._fingerprint == fp_sha_a
    assert loaded["train"]["text"][:3] == rows[:3]


def test_prepare_dataset_tool_local_files_only_and_overlapped_loads(tmp_path, monkeypatch):
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    hub_id = "org/nonexistent-hub-model"

    tok_calls: list[dict] = []
    proc_calls: list[dict] = []
    cfg_calls: list[dict] = []

    class _FakeTok:
        eos_token = "</s>"
        pad_token = "</s>"
        bos_token = None
        chat_template = None

        def __len__(self) -> int:
            return 32

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(path, **kwargs):
            tok_calls.append({"path": path, **kwargs})
            return _FakeTok()

    class _FakeAutoProc:
        @staticmethod
        def from_pretrained(path, **kwargs):
            proc_calls.append({"path": path, **kwargs})
            return types.SimpleNamespace(tokenizer=_FakeTok(), chat_template=None)

    class _FakeAutoCfg:
        @staticmethod
        def from_pretrained(path, **kwargs):
            cfg_calls.append({"path": path, **kwargs})
            return types.SimpleNamespace(model_type="qwen3")

    monkeypatch.setattr(prepare_dataset_tool, "AutoTokenizer", _FakeAutoTok)
    monkeypatch.setattr(prepare_dataset_tool, "AutoProcessor", _FakeAutoProc)
    monkeypatch.setattr(prepare_dataset_tool, "AutoConfig", _FakeAutoCfg)
    monkeypatch.setattr(prepare_dataset_tool, "apply_image_pixel_bounds", lambda *a: None)
    monkeypatch.setattr(prepare_dataset_tool, "resolve_tokenizer", lambda proc: proc.tokenizer)
    monkeypatch.setattr(prepare_dataset_tool, "adopt_tokenizer_chat_template", lambda proc: None)

    prepare_dataset_tool.load_tokenizer(PreprocessingConfig(model_name_or_path=str(local_dir)))
    prepare_dataset_tool.load_tokenizer(PreprocessingConfig(model_name_or_path=hub_id))
    assert tok_calls[0]["local_files_only"] is True
    assert "local_files_only" not in tok_calls[1]

    prepare_dataset_tool.load_vlm_processor(PreprocessingConfig(model_name_or_path=str(local_dir), is_vlm=True))
    prepare_dataset_tool.load_vlm_processor(PreprocessingConfig(model_name_or_path=hub_id, is_vlm=True))
    assert proc_calls[0]["local_files_only"] is True
    assert "local_files_only" not in proc_calls[1]

    # Verify AutoConfig local_files_only and overlapped load_tokenizer + load_input_dataset in run_dataset_preparation.
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "require_declared_columns", lambda *a: None)
    monkeypatch.setattr(prepare_dataset_tool, "bake", lambda *a: None)
    monkeypatch.setattr(prepare_dataset_tool, "publish_local_output", lambda *a: None)

    barrier = threading.Barrier(2, timeout=5.0)

    def _overlapped_tok(cfg):
        barrier.wait()
        return _FakeTok()

    def _overlapped_ds(a):
        barrier.wait()
        return DatasetDict({"train": Dataset.from_dict({"text": ["hello"]})})

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _overlapped_tok)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _overlapped_ds)
    args = PrepareDatasetArguments(input="in.parquet", output=str(tmp_path / "out1"), overwrite=True)
    cfg = PreprocessingConfig(model_name_or_path=str(local_dir), mode="text", pack_sequences=True)
    prepare_dataset_tool.run_dataset_preparation(args, cfg)
    assert cfg_calls[0]["local_files_only"] is True

    # Failure in one overlapped loader joins the other thread cleanly before propagating.
    peer_finished = threading.Event()

    def _failing_tok(cfg):
        raise RuntimeError("tokenizer-load-boom")

    def _slow_ds(a):
        time.sleep(0.05)
        peer_finished.set()
        return DatasetDict({"train": Dataset.from_dict({"text": ["hello"]})})

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _failing_tok)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _slow_ds)
    args_err = PrepareDatasetArguments(input="in.parquet", output=str(tmp_path / "out2"), overwrite=True)
    cfg_err = PreprocessingConfig(model_name_or_path=hub_id, mode="text", pack_sequences=True)
    with pytest.raises(RuntimeError, match="tokenizer-load-boom"):
        prepare_dataset_tool.run_dataset_preparation(args_err, cfg_err)
    assert "local_files_only" not in cfg_calls[1]
    assert peer_finished.is_set()


# ---------------- Wave 2C: verified gigatoken, fused tokenize+BFD pack, fast BFD, fast local load ----------------


@pytest.mark.parametrize("pack_sequences", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["with-eos", "no-eos"])
def test_gigatoken_bulk_tokenization_parity_across_arrow_layouts_and_modes(
    bpe_tokenizer, monkeypatch, pack_sequences, append_eos
):
    if text_batch.gigatoken is None or text_batch._get_awkward() is None:
        pytest.skip("gigatoken / awkward unavailable")

    rng = random.Random(101)
    rows: list[str | None] = [
        "alpha beta gamma",
        "",
        None,
        "   ",
        "Ünïcodé — em—dashes… 🚀🔥 alpha",
        f"alpha {_SPECIAL} beta",
        " ".join(_WORDS) * 5,
    ]
    for i in range(300):
        if i % 43 == 0:
            rows.append("")
        elif i % 61 == 0:
            rows.append(None)
        else:
            rows.append(" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(1, 30))))

    # Exercise multi-chunk, sliced (offset > 0), and large_string Arrow inputs.
    chunk_a = pa.array(rows[:100], type=pa.string()).slice(5, 95)
    chunk_b = pa.array(rows[100:], type=pa.string())
    sliced_rows = rows[5:]
    multi_chunk_ds = Dataset(InMemoryTable(pa.table({"text": pa.chunked_array([chunk_a, chunk_b])})))
    large_str_ds = Dataset(InMemoryTable(pa.table({"text": pa.array(sliced_rows, type=pa.large_string())})))

    gt_calls: list[int] = []
    real_encode_flat = text_batch._encode_gigatoken_flat

    def _spy_encode_flat(*args, **kwargs):
        gt_calls.append(1)
        return real_encode_flat(*args, **kwargs)

    monkeypatch.setattr(text_batch, "_encode_gigatoken_flat", _spy_encode_flat)

    for num_proc in (1, 2, text_batch.available_cpu_count()):
        config = PreprocessingConfig(
            model_name_or_path="fake/model",
            mode="text",
            text_field="text",
            max_length=12,
            pack_sequences=pack_sequences,
            append_eos=append_eos,
            num_proc=num_proc,
        )
        ref = _stock_tokenize_rows(sliced_rows, _fresh_tokenizer(bpe_tokenizer), config)
        expected_ids = [row["input_ids"] for row in ref]
        expected_masks = [row["attention_mask"] for row in ref]

        fast_multi = tokenize_dataset(multi_chunk_ds, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
        assert fast_multi["input_ids"] == expected_ids
        assert fast_multi["attention_mask"] == expected_masks

        fast_large = tokenize_dataset(
            large_str_ds, _fresh_tokenizer(bpe_tokenizer), config, split_name="train", include_attention_mask=False
        )
        assert "attention_mask" not in fast_large.column_names
        assert fast_large["input_ids"] == expected_ids

    assert len(gt_calls) == 6

    # Selected _indices subset on a >256-row table stays bit-exact too.
    selected = multi_chunk_ds.select([250, 0, 12, 43, 61, 199, 5])
    cfg_sel = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=12,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=2,
    )
    monkeypatch.setattr(text_batch, "_MIN_ROWS_FOR_GIGATOKEN", 1)
    fast_sel = tokenize_dataset(selected, _fresh_tokenizer(bpe_tokenizer), cfg_sel, split_name="train")
    ref_sel = _stock_tokenize_rows(selected["text"], _fresh_tokenizer(bpe_tokenizer), cfg_sel)
    assert fast_sel["input_ids"] == [row["input_ids"] for row in ref_sel]


def test_gigatoken_parity_guard_rejects_split_specials_single_word_and_divergent_backend(bpe_tokenizer, monkeypatch):
    if text_batch.gigatoken is None or text_batch._get_awkward() is None:
        pytest.skip("gigatoken / awkward unavailable")

    monkeypatch.setattr(text_batch, "_MIN_ROWS_FOR_GIGATOKEN", 1)
    rows = [f"alpha {_SPECIAL} beta", "x<sw>y", " <sw> ", "gamma delta"] * 10
    ds = Dataset.from_dict({"text": rows})
    cfg = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=32, pack_sequences=False, append_eos=True, num_proc=2
    )

    # 1. split_special_tokens=True must never select gigatoken and must match stock bit-for-bit.
    tok_split = _fresh_tokenizer(bpe_tokenizer, split_special_tokens=True)
    raw_col = ds.data.column("text")
    shared_split, _ = text_batch._resolve_clean_tokenizer(tok_split.backend_tokenizer, split_special_tokens=True)
    assert (
        text_batch._try_resolve_verified_gigatoken(
            tok_split, shared_split, raw_col, None, original_len=len(ds), split_special_tokens=True
        )
        is None
    )
    fast_split = tokenize_dataset(ds, tok_split, cfg, split_name="train")
    ref_split = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer, split_special_tokens=True), cfg)
    assert fast_split["input_ids"] == [row["input_ids"] for row in ref_split]

    # 2. single_word=True added token diverges in gigatoken -> parity guard rejects and falls back cleanly.
    sw_backend = Tokenizer.from_str(bpe_tokenizer.backend_tokenizer.to_str())
    sw_backend.add_tokens([AddedToken("<sw>", single_word=True, special=True)])
    tok_sw = PreTrainedTokenizerFast(tokenizer_object=sw_backend, eos_token=_EOS, pad_token=_PAD)
    assert (
        text_batch._try_resolve_verified_gigatoken(
            tok_sw, sw_backend, raw_col, None, original_len=len(ds), split_special_tokens=False
        )
        is None
    )
    fast_sw = tokenize_dataset(ds, tok_sw, cfg, split_name="train")
    ref_sw = _stock_tokenize_rows(rows, tok_sw, cfg)
    assert fast_sw["input_ids"] == [row["input_ids"] for row in ref_sw]

    # 3. Divergent gigatoken backend is caught by _verify_gigatoken_parity and falls back transparently to HF.
    real_gt_cls = text_batch.gigatoken.Tokenizer

    class _CorruptGigatoken:
        def __init__(self, source):
            self._inner = real_gt_cls(source)
            self.vocab_size = self._inner.vocab_size

        def encode(self, text: str):
            out = self._inner.encode(text)
            return out[:-1] if len(out) > 0 else out

        def encode_batch(self, *args, **kwargs):
            raise AssertionError("divergent gigatoken backend must never be called for encode_batch")

    monkeypatch.setattr(text_batch.gigatoken, "Tokenizer", _CorruptGigatoken)
    tok_clean = _fresh_tokenizer(bpe_tokenizer)
    fast_fallback = tokenize_dataset(ds, tok_clean, cfg, split_name="train")
    ref_clean = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), cfg)
    assert fast_fallback["input_ids"] == [row["input_ids"] for row in ref_clean]


@pytest.mark.parametrize("append_eos", [True, False], ids=["with-eos", "no-eos"])
def test_gigatoken_max_length_one_and_empty_token_compaction(bpe_tokenizer, monkeypatch, append_eos):
    if text_batch.gigatoken is None or text_batch._get_awkward() is None:
        pytest.skip("gigatoken / awkward unavailable")

    monkeypatch.setattr(text_batch, "_MIN_ROWS_FOR_GIGATOKEN", 1)
    rows = ["alpha beta", "gamma", "delta epsilon zeta"]
    ds = Dataset.from_dict({"text": rows})
    cfg = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=1,
        pack_sequences=False,
        append_eos=append_eos,
        num_proc=2,
    )
    fast = tokenize_dataset(ds, _fresh_tokenizer(bpe_tokenizer), cfg, split_name="train")
    ref = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), cfg)
    assert fast["input_ids"] == [row["input_ids"] for row in ref]
    assert fast["attention_mask"] == [row["attention_mask"] for row in ref]

    # Compaction of 0-token outputs when add_eos=False vs preserving [eos] when add_eos=True.
    ak = text_batch._get_awkward()

    class _ZeroMiddleGT:
        def encode_batch(self, arr, parallel=False):
            return ak.Array([[10, 11], [], [12]])

    offs_no_eos, vals_no_eos = text_batch._encode_gigatoken_flat(
        _ZeroMiddleGT(), [pa.array(["a", "b", "c"])], num_proc=1, add_eos=False
    )
    assert offs_no_eos.tolist() == [0, 2, 3]
    assert vals_no_eos.tolist() == [10, 11, 12]

    offs_with_eos, vals_with_eos = text_batch._encode_gigatoken_flat(
        _ZeroMiddleGT(), [pa.array(["a", "b", "c"])], num_proc=1, add_eos=True
    )
    assert offs_with_eos.tolist() == [0, 2, 2, 3]
    assert vals_with_eos.tolist() == [10, 11, 12]


@pytest.mark.parametrize("use_gigatoken", [True, False], ids=["gigatoken", "hf-fallback"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["with-eos", "no-eos"])
def test_fused_tokenize_and_pack_matches_stock_and_trl_bfd_bit_for_bit(
    tmp_path, bpe_tokenizer, monkeypatch, caplog, use_gigatoken, append_eos
):
    if use_gigatoken and (text_batch.gigatoken is None or text_batch._get_awkward() is None):
        pytest.skip("gigatoken / awkward unavailable")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    if not use_gigatoken:
        monkeypatch.setattr(text_batch, "gigatoken", None)

    rng = random.Random(2026)
    max_length = 16
    # Include >2 _PACK_BATCH_ROWS (2,250 rows) with exact boundary lengths (15, 16, 17, >32), ties, nulls & empties.
    rows: list[str | None] = [
        " ".join(["alpha"] * 7),
        " ".join(["alpha"] * 8),
        " ".join(["alpha"] * 9),
        " ".join(_WORDS) * 4,
        "",
        None,
        f"beta {_SPECIAL} gamma",
    ]
    for i in range(2_243):
        if i % 71 == 0:
            rows.append("")
        elif i % 97 == 0:
            rows.append(None)
        elif i % 13 == 0:
            rows.append(" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(14, 40))))
        else:
            rows.append(" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(1, 10))))

    ds = Dataset(
        InMemoryTable(
            pa.table(
                {
                    "text": pa.chunked_array(
                        [
                            pa.array(rows[:600], type=pa.string()),
                            pa.array(rows[600:], type=pa.string()),
                        ]
                    )
                }
            )
        )
    )
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="text",
        max_length=max_length,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=append_eos,
        num_proc=4,
    )
    assert supports_fast_text_pack(ds, _fresh_tokenizer(bpe_tokenizer), config)

    # Stock reference: per-row tokenize -> TRL pack_dataset(strategy="bfd").
    stock_rows = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), config)
    stock_tok_ds = Dataset.from_dict(
        {"input_ids": [r["input_ids"] for r in stock_rows]},
        features=Features({"input_ids": Sequence(Value("int32"))}),
    )
    reference = pack_dataset(stock_tok_ds, max_length, "bfd", map_kwargs={"keep_in_memory": True})

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="halo"):
        fused = fast_tokenize_and_pack_text_dataset(ds, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")

    assert isinstance(fused._data, InMemoryTable)
    assert fused.column_names == ["input_ids", "seq_lengths"]
    assert fused.features == reference.features
    assert fused.with_format(None)[:] == reference.with_format(None)[:]
    messages = [record.getMessage() for record in caplog.records]
    assert "[tokenizing and packing train] Main (rank 0)..." in messages
    assert "[tokenizing and packing train] Main (rank 0) completed" in messages

    # Selected _indices subset also matches bit-for-bit.
    sel = ds.select([2200, 0, 1, 2, 3, 4, 5, 6, 500, 1500])
    fused_sel = fast_tokenize_and_pack_text_dataset(sel, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")
    sel_stock = _stock_tokenize_rows(sel["text"], _fresh_tokenizer(bpe_tokenizer), config)
    sel_ref = pack_dataset(
        Dataset.from_dict(
            {"input_ids": [r["input_ids"] for r in sel_stock]},
            features=Features({"input_ids": Sequence(Value("int32"))}),
        ),
        max_length,
        "bfd",
        map_kwargs={"keep_in_memory": True},
    )
    assert fused_sel.with_format(None)[:] == sel_ref.with_format(None)[:]

    # All-rejected split raises the standard ValueError.
    empty_ds = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        fast_tokenize_and_pack_text_dataset(empty_ds, _fresh_tokenizer(bpe_tokenizer), config, split_name="train")


def test_preprocess_dataset_routes_to_fused_pack_and_respects_monkeypatch(tmp_path, bpe_tokenizer, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    ds = DatasetDict({"train": Dataset.from_dict({"text": _sample_texts(32, seed=5)})})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    fused_calls: list[str] = []
    real_fused = preparation.fast_tokenize_and_pack_text_dataset

    def _spy_fused(*args, **kwargs):
        fused_calls.append("fused")
        return real_fused(*args, **kwargs)

    monkeypatch.setattr(preparation, "fast_tokenize_and_pack_text_dataset", _spy_fused)
    out_dir = tmp_path / "baked_fused"
    preprocess_dataset(ds, _fresh_tokenizer(bpe_tokenizer), config, str(out_dir))
    assert fused_calls == ["fused"]

    # Monkeypatching preparation.coordinated_pack bypasses the fused shortcut.
    pack_calls: list[str] = []
    real_pack = preparation.coordinated_pack

    def _patched_pack(*args, **kwargs):
        pack_calls.append("pack")
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(preparation, "coordinated_pack", _patched_pack)
    out_dir_patched = tmp_path / "baked_patched"
    preprocess_dataset(ds, _fresh_tokenizer(bpe_tokenizer), config, str(out_dir_patched))
    assert len(fused_calls) == 1
    assert pack_calls == ["pack"]
    assert load_from_disk(str(out_dir))["train"][:] == load_from_disk(str(out_dir_patched))["train"][:]


@pytest.mark.parametrize(
    "list_type",
    [pa.list_(pa.int32()), pa.list_(pa.int64()), pa.large_list(pa.int32()), pa.large_list(pa.int64())],
    ids=["list-int32", "list-int64", "large-list-int32", "large-list-int64"],
)
def test_fast_bfd_in_memory_multi_column_large_list_and_fallback(tmp_path, monkeypatch, list_type):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(77)
    seq_length = 32
    num_docs = 2_150
    lengths = np.where(
        rng.random(num_docs) < 0.15, rng.integers(seq_length, seq_length * 2, num_docs), rng.integers(0, 20, num_docs)
    )
    ids = [rng.integers(1, 500, int(n)).tolist() for n in lengths]
    labels = [[-100 if j < len(row) // 2 else row[j] for j in range(len(row))] for row in ids]

    # Split into 2 Arrow chunks to test chunk-combining inside _try_fast_pack_bfd_in_memory.
    table = pa.table(
        {
            "input_ids": pa.chunked_array([pa.array(ids[:700], type=list_type), pa.array(ids[700:], type=list_type)]),
            "labels": pa.chunked_array(
                [pa.array(labels[:700], type=list_type), pa.array(labels[700:], type=list_type)]
            ),
        }
    )
    ds = Dataset(InMemoryTable(table))
    reference = pack_dataset(ds, seq_length, "bfd", map_kwargs={"keep_in_memory": True})

    packed = coordinated_pack(ds, seq_length=seq_length, strategy="bfd", split="train", num_proc=4)
    assert packed._data.table.schema == reference._data.table.schema
    assert packed.with_format(None)[:] == reference.with_format(None)[:]

    # Mismatching column lengths fall back cleanly to TRL _pack_bfd, which raises ValueError.
    bad_tbl = pa.table(
        {
            "input_ids": pa.array([[1, 2, 3]], type=list_type),
            "labels": pa.array([[1, 2]], type=list_type),
        }
    )
    bad_ds = Dataset(InMemoryTable(bad_tbl))
    assert (
        coordinated_map_module._try_fast_pack_bfd_in_memory(bad_ds.with_format("arrow"), range(0, 1, 1000), 8, 1)
        is None
    )
    with pytest.raises(ValueError):
        coordinated_pack(bad_ds, seq_length=8, strategy="bfd", split="train", num_proc=1)

    # All-empty batch falls back to TRL _pack_bfd (exact TRL behavior).
    all_empty = Dataset(InMemoryTable(pa.table({"input_ids": pa.array([[], []], type=list_type)})))
    assert (
        coordinated_map_module._try_fast_pack_bfd_in_memory(all_empty.with_format("arrow"), range(0, 2, 1000), 8, 1)
        is None
    )


def test_fast_local_tokenizer_load_parity_guards_and_gigatoken_prefetch(tmp_path, bpe_tokenizer, monkeypatch):
    if prepare_dataset_tool._TOKENIZERS_BACKEND is None:
        pytest.skip("TokenizersBackend not available in this transformers version")

    model_dir = tmp_path / "clean_local_tok"
    model_dir.mkdir()
    bpe_tokenizer.backend_tokenizer.save(str(model_dir / "tokenizer.json"))
    chat_tmpl = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    (model_dir / "chat_template.jinja").write_text(chat_tmpl, encoding="utf-8")
    tok_cfg = {
        "tokenizer_class": "TokenizersBackend",
        "backend": "tokenizers",
        "eos_token": _EOS,
        "pad_token": _PAD,
        "extra_special_tokens": [_SPECIAL],
        "model_max_length": 4096,
    }
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    cfg = PreprocessingConfig(model_name_or_path=str(model_dir), mode="text")
    fast_tok = prepare_dataset_tool._try_fast_load_local_tokenizer(cfg)
    assert fast_tok is not None
    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    assert fast_tok.eos_token == ref_tok.eos_token
    assert fast_tok.pad_token == ref_tok.pad_token
    assert fast_tok.all_special_tokens == ref_tok.all_special_tokens
    assert fast_tok.special_tokens_map == ref_tok.special_tokens_map
    assert fast_tok.chat_template == ref_tok.chat_template
    assert len(fast_tok) == len(ref_tok)
    assert fast_tok.backend_tokenizer.to_str() == ref_tok.backend_tokenizer.to_str()

    # trust_remote_code=True disables the shortcut.
    assert (
        prepare_dataset_tool._try_fast_load_local_tokenizer(
            PreprocessingConfig(model_name_or_path=str(model_dir), trust_remote_code=True)
        )
        is None
    )

    # Override files disable the shortcut.
    for override_file in prepare_dataset_tool._TOKENIZER_OVERRIDE_FILES:
        override_path = model_dir / override_file
        override_path.write_text("{}", encoding="utf-8")
        try:
            assert prepare_dataset_tool._try_fast_load_local_tokenizer(cfg) is None
        finally:
            override_path.unlink()

    # auto_map or serialized AddedToken dicts disable the shortcut.
    for extra in (
        {"auto_map": {"AutoTokenizer": ["mod.Cls", None]}},
        {"eos_token": {"__type": "AddedToken", "content": _EOS, "special": True}},
    ):
        alt_dir = tmp_path / f"alt_{next(iter(extra))}"
        alt_dir.mkdir()
        (alt_dir / "tokenizer.json").write_text(
            (model_dir / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        merged = {**tok_cfg, **extra}
        (alt_dir / "tokenizer_config.json").write_text(json.dumps(merged), encoding="utf-8")
        assert (
            prepare_dataset_tool._try_fast_load_local_tokenizer(PreprocessingConfig(model_name_or_path=str(alt_dir)))
            is None
        )

    # Gigatoken prefetch path applies only to local text bakes, and corrupt JSON errors are swallowed cleanly.
    if prepare_dataset_tool.gigatoken is not None:
        assert prepare_dataset_tool._gigatoken_prefetch_path(cfg) == str(model_dir / "tokenizer.json")
        assert (
            prepare_dataset_tool._gigatoken_prefetch_path(
                PreprocessingConfig(model_name_or_path=str(model_dir), mode="chat")
            )
            is None
        )
        bad_json = tmp_path / "corrupt_tokenizer.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        assert prepare_dataset_tool._try_load_gigatoken_from_json(str(bad_json)) is None

        # Verify run_dataset_preparation overlaps gigatoken prefetch and attaches it to the loaded tokenizer.
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
        monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
        monkeypatch.setattr(prepare_dataset_tool, "require_declared_columns", lambda *a: None)
        monkeypatch.setattr(prepare_dataset_tool, "publish_local_output", lambda *a: None)
        monkeypatch.setattr(
            prepare_dataset_tool,
            "load_input_dataset",
            lambda a: DatasetDict({"train": Dataset.from_dict({"text": ["alpha beta"]})}),
        )
        captured: list[object] = []
        monkeypatch.setattr(prepare_dataset_tool, "bake", lambda ds, tok, *a: captured.append(tok))
        args = PrepareDatasetArguments(input="in.parquet", output=str(tmp_path / "prefetched_out"), overwrite=True)
        prepare_dataset_tool.run_dataset_preparation(args, cfg)
        assert len(captured) == 1
        assert getattr(captured[0], "_halo_gigatoken", None) is not None
        assert getattr(captured[0], "_halo_gigatoken_backend_id", None) == id(captured[0].backend_tokenizer)


# ---------------- Parallel Parquet DataPage decode, deferred local tokenizer, flat BFD planner ----------------


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "GZIP", "NONE"])
@pytest.mark.parametrize("use_dictionary", [True, False], ids=["dict", "plain"])
def test_parallel_parquet_page_reader_matches_pyarrow_across_codecs_and_encodings(
    tmp_path, monkeypatch, compression, use_dictionary
):
    if compression != "NONE":
        codec_key = "UNCOMPRESSED" if compression == "NONE" else compression
        codec_name = loading._PARQUET_CODEC_MAP.get(codec_key)
        if codec_name is not None and not pa.Codec.is_available(codec_name):
            pytest.skip(f"pyarrow codec {codec_name!r} unavailable")

    rng = random.Random(17)
    # Mix repeated strings (to exercise RLE_DICTIONARY pages) with unique strings (to trigger fallback to PLAIN pages).
    repeated = [f"repeated-prefix-{i % 5} " + ("alpha beta " * 12) for i in range(600)]
    unique = [f"unique-doc-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(30)) for i in range(1400)]
    texts = repeated + unique
    ids = [f"id-{i}" for i in range(len(texts))]
    nums = list(range(len(texts)))
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=True),
            pa.field("text", pa.string(), nullable=True),
            pa.field("large_text", pa.large_string(), nullable=False),
            pa.field("num", pa.int64(), nullable=False),
        ],
        metadata={b"custom_key": b"custom_val"},
    )
    table = pa.table({"id": ids, "text": texts, "large_text": texts, "num": nums}, schema=schema)
    path = tmp_path / f"sample_{compression}_{use_dictionary}.parquet"
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=use_dictionary,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)

    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        res = loading._try_read_parquet_parallel_pages(str(path), mm)
    assert res is not None
    fast_table, fp = res
    ref_table = pq.read_table(path)
    assert fast_table.equals(ref_table)
    assert fast_table.schema == ref_table.schema
    assert fast_table["text"].num_chunks == 1
    assert fast_table["large_text"].num_chunks == 1

    with open(path, "rb") as fh:
        expected_fp = (
            hashlib.file_digest(fh, loading.xxhash.xxh3_128).hexdigest()
            if loading.xxhash is not None
            else hashlib.file_digest(fh, "sha256").hexdigest()[:32]
        )
    assert fp == expected_fp
    assert loading._parquet_content_fingerprint(str(path)) == expected_fp

    loaded = load_dataset_from_source(str(path))
    assert isinstance(loaded, DatasetDict)
    assert loaded["train"]._fingerprint == expected_fp
    assert loaded["train"].to_dict() == ref_table.to_pydict()


def test_parallel_parquet_page_reader_fails_closed_on_nulls_multi_rg_v2_and_corrupt_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)

    base_texts = [f"row-{i}-" + ("word " * 25) for i in range(600)]

    # 1. Constant bit_width=0 dictionary page still decodes bit-exact.
    const_path = tmp_path / "const_dict.parquet"
    const_tbl = pa.table({"text": ["identical-value " * 40] * 1024})
    pq.write_table(
        const_tbl,
        const_path,
        compression="SNAPPY",
        use_dictionary=True,
        data_page_size=1024,
        write_batch_size=128,
        data_page_version="1.0",
    )
    with open(const_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        res = loading._try_read_parquet_parallel_pages(str(const_path), mm)
    if res is not None:
        assert res[0].equals(pq.read_table(const_path))

    # 2. Nullable column with actual nulls -> returns None, load_dataset_from_source falls back cleanly.
    null_texts = [None if i % 100 == 0 else t for i, t in enumerate(base_texts)]
    null_path = tmp_path / "with_nulls.parquet"
    pq.write_table(pa.table({"text": null_texts}), null_path, compression="SNAPPY", data_page_size=4096)
    with open(null_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert loading._try_read_parquet_parallel_pages(str(null_path), mm) is None
    assert load_dataset_from_source(str(null_path))["train"].data.table.equals(pq.read_table(null_path))

    # 3. Multiple row groups -> returns None and falls back cleanly.
    multi_rg_path = tmp_path / "multi_rg.parquet"
    pq.write_table(
        pa.table({"text": base_texts}),
        multi_rg_path,
        compression="SNAPPY",
        row_group_size=200,
        data_page_size=4096,
    )
    with open(multi_rg_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert loading._try_read_parquet_parallel_pages(str(multi_rg_path), mm) is None
    assert load_dataset_from_source(str(multi_rg_path))["train"].data.table.equals(pq.read_table(multi_rg_path))

    # 4. DataPage v2 -> returns None and falls back cleanly.
    v2_path = tmp_path / "v2.parquet"
    pq.write_table(
        pa.table({"text": base_texts}),
        v2_path,
        compression="SNAPPY",
        data_page_size=4096,
        data_page_version="2.0",
    )
    with open(v2_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert loading._try_read_parquet_parallel_pages(str(v2_path), mm) is None
    assert load_dataset_from_source(str(v2_path))["train"].data.table.equals(pq.read_table(v2_path))

    # 5. Unmapped codec (LZ4_RAW, which PyArrow metadata reports ambiguously as "LZ4") falls back cleanly.
    lz4_path = tmp_path / "lz4_raw.parquet"
    pq.write_table(
        pa.table({"text": base_texts}),
        lz4_path,
        compression="LZ4_RAW",
        data_page_size=4096,
        write_batch_size=128,
        data_page_version="1.0",
    )
    with open(lz4_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert loading._try_read_parquet_parallel_pages(str(lz4_path), mm) is None
    assert load_dataset_from_source(str(lz4_path))["train"].data.table.equals(pq.read_table(lz4_path))

    # 6. Single-CPU host -> returns None cleanly.
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 1)
    single_path = tmp_path / "single_cpu.parquet"
    pq.write_table(pa.table({"text": base_texts}), single_path, compression="SNAPPY", data_page_size=4096)
    with open(single_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert loading._try_read_parquet_parallel_pages(str(single_path), mm) is None

    # 6. Malformed RLE/def-level payloads fail closed to None rather than raising or mis-decoding.
    assert loading._decode_rle_bitpacked_hybrid(memoryview(b""), 0, 0, -1, 4) is None
    assert loading._decode_rle_bitpacked_hybrid(memoryview(b""), 0, 0, 33, 4) is None
    assert loading._decode_rle_bitpacked_hybrid(memoryview(b"\x04"), 0, 1, 1, 2) is None
    # RLE run of 2 zeros (null definition levels) must be rejected by _verify_all_def_levels_present.
    assert not loading._verify_all_def_levels_present(memoryview(b"\x04\x00"), 0, 2, 2)
    assert loading._verify_all_def_levels_present(memoryview(b"\x04\x01"), 0, 2, 2)
    # Empty file fingerprint via mmap path must match empty hash.
    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    expected_empty = (
        loading.xxhash.xxh3_128(b"").hexdigest()
        if loading.xxhash is not None
        else hashlib.sha256(b"").hexdigest()[:32]
    )
    assert loading._parquet_content_fingerprint(str(empty_file)) == expected_empty


def _write_clean_local_tokenizer_dir(tmp_path, bpe_tokenizer, name: str, extra_cfg: dict | None = None):
    model_dir = tmp_path / name
    model_dir.mkdir()
    bpe_tokenizer.backend_tokenizer.save(str(model_dir / "tokenizer.json"))
    tok_cfg = {
        "tokenizer_class": "TokenizersBackend",
        "backend": "tokenizers",
        "eos_token": _EOS,
        "pad_token": _PAD,
        "extra_special_tokens": [_SPECIAL],
        "model_max_length": 4096,
    }
    if extra_cfg:
        tok_cfg.update(extra_cfg)
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return model_dir


def test_deferred_local_tokenizer_transparency_guards_and_fail_closed_fallbacks(tmp_path, bpe_tokenizer, monkeypatch):
    if prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None or text_batch.gigatoken is None:
        pytest.skip("TokenizersBackend or gigatoken unavailable")

    model_dir = _write_clean_local_tokenizer_dir(tmp_path, bpe_tokenizer, "deferred_clean")
    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=True,
        num_proc=2,
    )

    # 1. load_tokenizer returns a deferred TokenizersBackend without parsing tokenizer.json in-process.
    tok = prepare_dataset_tool.load_tokenizer(cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    assert isinstance(tok, prepare_dataset_tool._TOKENIZERS_BACKEND)
    assert tok.eos_token == ref_tok.eos_token
    assert tok.pad_token == ref_tok.pad_token
    assert tok.all_special_tokens == ref_tok.all_special_tokens
    assert tok.special_tokens_map == ref_tok.special_tokens_map
    assert supports_fast_text_tokenization(tok, cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)

    # 2. End-to-end deferred tokenization (1-shot subprocess HF parity) stays deferred and matches stock HF bit-for-bit.
    rows = _sample_texts(320, seed=101)
    ds = Dataset.from_dict({"text": rows})
    tok_out = tokenize_dataset(ds, tok, cfg, split_name="train")
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    assert len(tok) == len(ref_tok)
    assert tok.eos_token_id == ref_tok.eos_token_id
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    ref_rows = _stock_tokenize_rows(rows, _fresh_tokenizer(bpe_tokenizer), cfg)
    assert tok_out["input_ids"] == [r["input_ids"] for r in ref_rows]

    # 3. Direct HF access, __call__, attribute mutation, and pickling all materialize transparently with exact parity.
    assert tok("alpha beta gamma")["input_ids"] == ref_tok("alpha beta gamma")["input_ids"]
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    assert tok.backend_tokenizer.to_str() == ref_tok.backend_tokenizer.to_str()

    tok_mut = prepare_dataset_tool.load_tokenizer(cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok_mut)
    tok_mut.pad_token = _EOS
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(tok_mut)
    assert tok_mut.pad_token == _EOS

    tok_pkl = prepare_dataset_tool.load_tokenizer(cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok_pkl)
    roundtripped = pickle.loads(pickle.dumps(tok_pkl))
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(roundtripped)
    assert roundtripped.backend_tokenizer.to_str() == ref_tok.backend_tokenizer.to_str()

    # 4. Disqualifying configs/keys force eager materialization rather than deferring.
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(
        prepare_dataset_tool.load_tokenizer(
            PreprocessingConfig(model_name_or_path=str(model_dir), mode="text", eos_token=_EOS)
        )
    )
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(
        prepare_dataset_tool.load_tokenizer(PreprocessingConfig(model_name_or_path=str(model_dir), mode="chat"))
    )
    split_dir = _write_clean_local_tokenizer_dir(
        tmp_path, bpe_tokenizer, "split_special", {"split_special_tokens": True}
    )
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(
        prepare_dataset_tool.load_tokenizer(PreprocessingConfig(model_name_or_path=str(split_dir), mode="text"))
    )
    disq_dir = _write_clean_local_tokenizer_dir(tmp_path, bpe_tokenizer, "disq_key", {"add_bos_token": True})
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(
        prepare_dataset_tool.load_tokenizer(PreprocessingConfig(model_name_or_path=str(disq_dir), mode="text"))
    )

    # 5. Missing special token in tokenizer.json (added only by TokenizersBackend.__init__) triggers fail-closed fallback.
    missing_spec_dir = _write_clean_local_tokenizer_dir(
        tmp_path, bpe_tokenizer, "missing_special", {"extra_special_tokens": [_SPECIAL, "<|only_in_cfg|>"]}
    )
    missing_cfg = PreprocessingConfig(
        model_name_or_path=str(missing_spec_dir),
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        append_eos=True,
        num_proc=1,
    )
    tok_missing = prepare_dataset_tool.load_tokenizer(missing_cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok_missing)
    ref_missing = AutoTokenizer.from_pretrained(str(missing_spec_dir), local_files_only=True)
    missing_rows = ["alpha <|only_in_cfg|> beta", *rows[:299]]
    out_missing = tokenize_dataset(Dataset.from_dict({"text": missing_rows}), tok_missing, missing_cfg, "train")
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(tok_missing)
    assert len(tok_missing) == len(ref_missing)
    assert out_missing["input_ids"] == [
        r["input_ids"] for r in _stock_tokenize_rows(missing_rows, ref_missing, missing_cfg)
    ]

    # 6. single_word=True added token triggers subprocess ok=False -> fail-closed materialization with exact HF parity.
    sw_tok = _fresh_tokenizer(bpe_tokenizer)
    sw_tok.backend_tokenizer.add_special_tokens([AddedToken("alpha", single_word=True, special=True)])
    sw_dir = _write_clean_local_tokenizer_dir(tmp_path, sw_tok, "single_word_dir")
    sw_cfg = PreprocessingConfig(
        model_name_or_path=str(sw_dir),
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        append_eos=True,
        num_proc=1,
    )
    tok_sw = prepare_dataset_tool.load_tokenizer(sw_cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok_sw)
    ref_sw = AutoTokenizer.from_pretrained(str(sw_dir), local_files_only=True)
    sw_rows = ["alpha xalphay beta", *rows[:299]]
    out_sw = tokenize_dataset(Dataset.from_dict({"text": sw_rows}), tok_sw, sw_cfg, "train")
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(tok_sw)
    assert out_sw["input_ids"] == [r["input_ids"] for r in _stock_tokenize_rows(sw_rows, ref_sw, sw_cfg)]

    # 7. Subprocess spawn error fails closed cleanly to materialized HF tokenizer.
    tok_err = prepare_dataset_tool.load_tokenizer(cfg)
    monkeypatch.setattr(text_batch, "start_hf_parity_session", lambda *a, **kw: None)
    out_err = tokenize_dataset(ds, tok_err, cfg, "train")
    assert not prepare_dataset_tool.is_deferred_local_tokenizer(tok_err)
    assert out_err["input_ids"] == [r["input_ids"] for r in ref_rows]


def test_run_dataset_preparation_deferred_parity_and_session_cleanup_on_error(tmp_path, bpe_tokenizer, monkeypatch):
    if prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None or text_batch.gigatoken is None:
        pytest.skip("TokenizersBackend or gigatoken unavailable")

    model_dir = _write_clean_local_tokenizer_dir(tmp_path, bpe_tokenizer, "prep_deferred")
    rows = _sample_texts(320, seed=202)
    pq_path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"text": rows}), pq_path)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: types.SimpleNamespace(model_type="llama")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "reject_unpackable_family", lambda *a, **kw: None)

    out_dir = tmp_path / "baked_out"
    args = PrepareDatasetArguments(input=str(pq_path), output=str(out_dir), overwrite=True)
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=True,
        num_proc=2,
    )
    prepare_dataset_tool.run_dataset_preparation(args, cfg)

    baked = load_from_disk(str(out_dir))["train"]
    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    ref_tokenized = Dataset.from_list(_stock_tokenize_rows(rows, ref_tok, cfg)).remove_columns(["attention_mask"])
    ref_packed = pack_dataset(ref_tokenized, seq_length=cfg.max_length, strategy="bfd")
    assert baked["input_ids"] == ref_packed["input_ids"]
    assert baked["seq_lengths"] == ref_packed["seq_lengths"]

    # If bake raises before consuming the session, the spawned HF parity child is closed and reaped in finally.
    created_sessions: list[object] = []
    real_start = prepare_dataset_tool.start_hf_parity_session

    def _tracking_start(*a, **kw):
        sess = real_start(*a, **kw)
        if sess is not None:
            created_sessions.append(sess)
        return sess

    monkeypatch.setattr(prepare_dataset_tool, "start_hf_parity_session", _tracking_start)
    monkeypatch.setattr(prepare_dataset_tool, "bake", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "baked_fail"), overwrite=True), cfg
        )
    assert len(created_sessions) == 1
    assert created_sessions[0]._closed is True
    assert getattr(created_sessions[0], "_proc", None) is None
    assert getattr(created_sessions[0], "_pid", -1) <= 0


def test_plan_bfd_batch_flat_and_preallocated_pack_parity(monkeypatch):
    rng = random.Random(77)
    # 1. Exact agreement between plan_bfd_batch_flat and plan_bfd_batch across diverse length distributions.
    for seq_length, lengths in (
        (16, []),
        (16, [16]),
        (16, [1, 1, 1, 16, 15, 1, 8, 8, 7, 9, 4, 4, 4, 4]),
        (64, [rng.randint(1, 64) for _ in range(1000)]),
        (4096, [rng.choice([1, 2, 100, 1024, 2048, 4095, 4096, rng.randint(1, 4096)]) for _ in range(1000)]),
    ):
        arr = np.asarray(lengths, dtype=np.int64)
        ref_bins, ref_lens = coordinated_map_module.plan_bfd_batch(arr, seq_length)
        flat_idx, bin_counts, bins_len = coordinated_map_module.plan_bfd_batch_flat(arr, seq_length)
        expected_flat = np.fromiter((idx for b in ref_bins for idx in b), dtype=np.int32)
        expected_counts = np.fromiter((len(b) for b in ref_bins), dtype=np.int32)
        assert np.array_equal(flat_idx, expected_flat)
        assert np.array_equal(bin_counts, expected_counts)
        assert np.array_equal(bins_len, np.asarray(ref_lens, dtype=np.int32))

    # 2. _pack_bfd_from_flat parity with TRL pack_dataset across add_eos, int32/int64, empty-raw + EOS, and chunk splits.
    docs = [[rng.randint(3, 500) for _ in range(rng.randint(1, 30))] for _ in range(250)]
    offs = np.zeros(len(docs) + 1, dtype=np.int64)
    np.cumsum([len(d) for d in docs], out=offs[1:])
    vals = np.fromiter((t for d in docs for t in d), dtype=np.uint32)

    monkeypatch.setattr(text_batch, "_MAX_ARROW_CHUNK_TOKENS", 600)
    for add_eos in (True, False):
        for use_int32 in (True, False):
            packed_tbl = text_batch._pack_bfd_from_flat(
                offs, vals, seq_length=24, eos_id=2, add_eos=add_eos, use_int32=use_int32, num_proc=4
            )
            ref_input = [{"input_ids": (d + [2]) if add_eos else d} for d in docs]
            ref_packed = pack_dataset(Dataset.from_list(ref_input), seq_length=24, strategy="bfd")
            assert packed_tbl["input_ids"].to_pylist() == ref_packed["input_ids"]
            assert packed_tbl["seq_lengths"].to_pylist() == ref_packed["seq_lengths"]

    # Edge case: all zero-length raw docs with add_eos=True (len(sv) == 0 -> every packed row is [eos_id]).
    empty_offs = np.zeros(5, dtype=np.int64)
    empty_vals = np.empty(0, dtype=np.uint32)
    eos_only = text_batch._pack_bfd_from_flat(
        empty_offs, empty_vals, seq_length=4, eos_id=9, add_eos=True, use_int32=True, num_proc=2
    )
    assert eos_only["input_ids"].to_pylist() == [[9, 9, 9, 9]]
    assert eos_only["seq_lengths"].to_pylist() == [[1, 1, 1, 1]]


# ---------------- Wave 3: Forked MAP_SHARED Parquet, Forked HF Parity, Forked BFD Pool, Parallel IPC ----------------


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "GZIP", "NONE"])
@pytest.mark.parametrize("use_dictionary", [True, False], ids=["dict", "plain"])
def test_forked_parquet_load_session_codecs_dict_prefix_abort_and_fallback(
    tmp_path, monkeypatch, compression, use_dictionary
):
    if not hasattr(os, "fork"):
        pytest.skip("os.fork() unavailable on this platform")
    if compression != "NONE":
        codec_name = loading._PARQUET_CODEC_MAP.get(compression)
        if codec_name is not None and not pa.Codec.is_available(codec_name):
            pytest.skip(f"pyarrow codec {codec_name!r} unavailable")

    rng = random.Random(29)
    repeated = [f"dict-prefix-{i % 4} " + ("alpha beta " * 10) for i in range(400)]
    unique = [f"plain-row-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(28)) for i in range(1600)]
    texts = repeated + unique
    ids = [f"id-{i}" for i in range(len(texts))]
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=True),
            pa.field("text", pa.string(), nullable=True),
            pa.field("large_text", pa.large_string(), nullable=False),
        ],
        metadata={b"source": b"unit-test"},
    )
    table = pa.table({"id": ids, "text": texts, "large_text": texts}, schema=schema)
    path = tmp_path / f"fork_{compression}_{use_dictionary}.parquet"
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=use_dictionary,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_ALLOW_FORKED_PARQUET_LOAD", True)
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 8)

    ref_table = pq.read_table(path)
    expected_fp = loading._parquet_content_fingerprint(str(path))

    sess = loading.start_overlapped_local_parquet_load(str(path))
    assert isinstance(sess, loading._ForkedParquetLoadSession)
    try:
        res = sess.finish_table()
    finally:
        sess.close()
    assert res is not None
    got_tbl, got_fp = res
    assert got_tbl.equals(ref_table)
    assert got_tbl.schema == ref_table.schema
    assert got_tbl.column("text").num_chunks == 1
    assert got_fp == expected_fp

    # Synchronous _load_local_parquet also takes the forked path cleanly.
    sync_dd = loading._load_local_parquet(str(path))
    assert sync_dd["train"].to_dict() == ref_table.to_pydict()
    assert sync_dd["train"].data.table.column("text").num_chunks == 1
    assert sync_dd["train"]._fingerprint == expected_fp


def test_forked_parquet_load_session_large_string_dict_overflow_and_abort(tmp_path, monkeypatch):
    if not hasattr(os, "fork"):
        pytest.skip("os.fork() unavailable on this platform")

    rng = random.Random(31)
    repeated = [f"dict-prefix-{i % 4} " + ("gamma delta " * 14) for i in range(500)]
    unique = [f"plain-row-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(30)) for i in range(1500)]
    texts = repeated + unique
    path = tmp_path / "large_dict.parquet"
    pq.write_table(
        pa.table({"large_text": pa.array(texts, type=pa.large_string())}),
        path,
        compression="SNAPPY",
        use_dictionary=True,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_ALLOW_FORKED_PARQUET_LOAD", True)
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 8)
    ref_table = pq.read_table(path)

    # 1. large_string (int64 offsets) decodes into 1 contiguous chunk.
    sess = loading.start_overlapped_local_parquet_load(str(path))
    assert sess is not None
    ds = sess.finish_dataset_dict()
    sess.close()
    assert ds is not None
    assert ds["train"].data.table.equals(ref_table)
    assert ds["train"].data.table.column("large_text").num_chunks == 1

    # 2. Mid-flight abort terminates coordinator & workers cleanly with zero leaks.
    abort_sess = loading.start_overlapped_local_parquet_load(str(path))
    assert abort_sess is not None
    abort_sess.close()
    assert abort_sess._closed is True
    assert abort_sess._coord_pid == -1
    assert abort_sess.finish_table() is None

    # 3. Tight dict slack forces Pass 1 capacity guard -> returns None, and _load_local_parquet falls back cleanly.
    monkeypatch.setattr(loading, "_FORK_PQ_DICT_SLACK_BYTES", 1)
    tight_sess = loading.start_overlapped_local_parquet_load(str(path))
    if tight_sess is not None:
        try:
            assert tight_sess.finish_dataset_dict() is None
        finally:
            tight_sess.close()
    fallback_dd = loading._load_local_parquet(str(path))
    assert fallback_dd["train"].data.table.equals(ref_table)

    # 4. Ineligible inputs (non-parquet, nulls) return None from start_overlapped_local_parquet_load.
    null_path = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"text": [None, *texts[:500]]}), null_path, data_page_size=4096)
    assert loading.start_overlapped_local_parquet_load(str(null_path)) is None
    assert loading.start_overlapped_local_parquet_load(str(tmp_path / "missing.json")) is None


def test_forked_hf_parity_session_one_shot_two_phase_rejects_and_close(tmp_path, bpe_tokenizer, monkeypatch):
    if not hasattr(os, "fork"):
        pytest.skip("os.fork() unavailable on this platform")

    monkeypatch.setattr(text_batch, "_ALLOW_FORKED_HF_PARITY", True)
    tok_path = tmp_path / "tokenizer.json"
    bpe_tokenizer.backend_tokenizer.save(str(tok_path))
    probes = ["alpha beta gamma", f" {_EOS} ", "x" + _SPECIAL + "y"]
    expected = [bpe_tokenizer.backend_tokenizer.encode(p, add_special_tokens=False).ids for p in probes]

    # 1. One-shot mode passes request_payload via COW memory without creating a request pipe.
    sess_one = text_batch.start_hf_parity_session(
        str(tok_path),
        request_payload={"eos_token": _EOS, "specials": [_EOS, _SPECIAL], "probes": probes},
    )
    assert isinstance(sess_one, text_batch._ForkedHfParitySession)
    assert sess_one._req_w == -1
    res_one = sess_one.finish()
    assert res_one is not None
    assert res_one["ok"] is True
    assert res_one["vocab_size"] == len(bpe_tokenizer)
    assert res_one["eos_id"] == bpe_tokenizer.eos_token_id
    assert res_one["probe_ids"] == expected
    assert sess_one._closed is True and sess_one._pid == -1

    # 2. Two-phase mode sends length-prefixed probes on finish().
    sess_two = text_batch.start_hf_parity_session(str(tok_path))
    assert isinstance(sess_two, text_batch._ForkedHfParitySession)
    res_two = sess_two.finish(eos_token=_EOS, specials=[_EOS, _SPECIAL], probes=probes)
    assert res_two == res_one

    # 3. Missing special token rejected cleanly with ok=False.
    sess_miss = text_batch.start_hf_parity_session(str(tok_path))
    res_miss = sess_miss.finish(eos_token=_EOS, specials=["<|not_in_file|>"], probes=probes)
    assert res_miss is not None and res_miss["ok"] is False

    # 4. single_word=True added token rejected cleanly with ok=False.
    sw_tok = _fresh_tokenizer(bpe_tokenizer)
    sw_tok.backend_tokenizer.add_special_tokens([AddedToken("alpha", single_word=True, special=True)])
    sw_path = tmp_path / "sw_tokenizer.json"
    sw_tok.backend_tokenizer.save(str(sw_path))
    sess_sw = text_batch.start_hf_parity_session(str(sw_path))
    res_sw = sess_sw.finish(eos_token=_EOS, specials=[_EOS], probes=probes)
    assert res_sw is not None and res_sw["ok"] is False

    # 5. Early close() before finish() reaps the child cleanly.
    sess_close = text_batch.start_hf_parity_session(str(tok_path))
    assert isinstance(sess_close, text_batch._ForkedHfParitySession)
    sess_close.close()
    assert sess_close._closed is True and sess_close._pid == -1
    assert sess_close.finish() is None


def test_forked_bfd_planner_pool_and_overlapped_run_dataset_preparation(tmp_path, bpe_tokenizer, monkeypatch):
    if not hasattr(os, "fork"):
        pytest.skip("os.fork() unavailable on this platform")

    monkeypatch.setattr(text_batch, "_ALLOW_FORKED_BFD_PLANNER", True)
    rng = np.random.default_rng(123)
    seq_length = 64
    trunc_all = rng.integers(1, seq_length + 1, size=22_350, dtype=np.int64)

    pool = text_batch.start_bfd_planner_pool(8)
    assert isinstance(pool, text_batch._ForkedBfdPlannerPool)
    try:
        # 1. Exact parity across 23 batches (>= _MIN_BFD_BATCHES_FOR_POOL).
        pooled = pool.plan_all(trunc_all, seq_length)
        assert pooled is not None and len(pooled) == 23
        for idx in range(23):
            s = idx * coordinated_map_module._PACK_BATCH_ROWS
            e = min(s + coordinated_map_module._PACK_BATCH_ROWS, len(trunc_all))
            ref_f, ref_c, ref_l = coordinated_map_module.plan_bfd_batch_flat(trunc_all[s:e], seq_length)
            got_f, got_c, got_l = pooled[idx]
            assert np.array_equal(got_f, ref_f)
            assert np.array_equal(got_c, ref_c)
            assert np.array_equal(got_l, ref_l)

        # 2. Pool is reusable across multiple splits (e.g. train + test) and skips small inputs cleanly.
        assert pool.plan_all(trunc_all[:1500], seq_length) is None
        pooled_again = pool.plan_all(trunc_all[:17_000], seq_length)
        assert pooled_again is not None and len(pooled_again) == 17

        # 3. _pack_bfd_from_flat using pool matches serial _pack_bfd_from_flat bit-for-bit.
        raw_lens = np.maximum(1, trunc_all[:17_000] - 1)
        offs = np.zeros(len(raw_lens) + 1, dtype=np.int64)
        np.cumsum(raw_lens, out=offs[1:])
        vals = rng.integers(3, 500, size=int(offs[-1]), dtype=np.uint32)
        tbl_serial = text_batch._pack_bfd_from_flat(
            offs, vals, seq_length=seq_length, eos_id=2, add_eos=True, use_int32=True, num_proc=4
        )
        tbl_pooled = text_batch._pack_bfd_from_flat(
            offs,
            vals,
            seq_length=seq_length,
            eos_id=2,
            add_eos=True,
            use_int32=True,
            num_proc=4,
            bfd_planner_pool=pool,
        )
        assert tbl_pooled.equals(tbl_serial)
    finally:
        pool.close()
    assert pool._closed is True and pool._pids == []

    # 4. Closing an unused pool exits cleanly without hanging.
    unused_pool = text_batch.start_bfd_planner_pool(4)
    assert isinstance(unused_pool, text_batch._ForkedBfdPlannerPool)
    unused_pool.close()
    assert unused_pool._closed is True and unused_pool._pids == []

    # 5. Full run_dataset_preparation with all 3 Linux fork paths active matches stock reference & cleans up on error.
    if prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None or text_batch.gigatoken is None:
        return
    monkeypatch.setattr(loading, "_ALLOW_FORKED_PARQUET_LOAD", True)
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(text_batch, "_ALLOW_FORKED_HF_PARITY", True)

    model_dir = _write_clean_local_tokenizer_dir(tmp_path, bpe_tokenizer, "prep_w3_fork")
    py_rng = random.Random(303)
    rows = [f"doc-{i}-" + " ".join(py_rng.choice(_WORDS) for _ in range(28)) for i in range(1_600)]
    pq_path = tmp_path / "w3_input.parquet"
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(rows))], "text": rows}),
        pq_path,
        compression="SNAPPY",
        use_dictionary=False,
        data_page_size=8192,
        write_batch_size=256,
        data_page_version="1.0",
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_w3"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: types.SimpleNamespace(model_type="llama")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "reject_unpackable_family", lambda *a, **kw: None)

    out_dir = tmp_path / "baked_w3"
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=48,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=True,
        num_proc=4,
    )
    prepare_dataset_tool.run_dataset_preparation(
        PrepareDatasetArguments(input=str(pq_path), output=str(out_dir), overwrite=True), cfg
    )
    baked = load_from_disk(str(out_dir))["train"]
    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    ref_tokenized = Dataset.from_list(_stock_tokenize_rows(rows, ref_tok, cfg)).remove_columns(["attention_mask"])
    ref_packed = pack_dataset(ref_tokenized, seq_length=cfg.max_length, strategy="bfd")
    assert baked["input_ids"] == ref_packed["input_ids"]
    assert baked["seq_lengths"] == ref_packed["seq_lengths"]

    # On bake failure, all 3 forked helpers (bfd_pool, hf_parity_session, parquet_session) are closed & reaped.
    tracked: dict[str, list[object]] = {"bfd": [], "hf": [], "pq": []}
    real_bfd = prepare_dataset_tool.start_bfd_planner_pool
    real_hf = prepare_dataset_tool.start_hf_parity_session
    real_pq = prepare_dataset_tool.start_overlapped_local_parquet_load

    def _track_bfd(*a, **kw):
        obj = real_bfd(*a, **kw)
        if obj is not None:
            tracked["bfd"].append(obj)
        return obj

    def _track_hf(*a, **kw):
        obj = real_hf(*a, **kw)
        if obj is not None:
            tracked["hf"].append(obj)
        return obj

    def _track_pq(*a, **kw):
        obj = real_pq(*a, **kw)
        if obj is not None:
            tracked["pq"].append(obj)
        return obj

    monkeypatch.setattr(prepare_dataset_tool, "start_bfd_planner_pool", _track_bfd)
    monkeypatch.setattr(prepare_dataset_tool, "start_hf_parity_session", _track_hf)
    monkeypatch.setattr(prepare_dataset_tool, "start_overlapped_local_parquet_load", _track_pq)
    monkeypatch.setattr(prepare_dataset_tool, "bake", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("w3-boom")))
    with pytest.raises(RuntimeError, match="w3-boom"):
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "baked_w3_err"), overwrite=True), cfg
        )
    assert len(tracked["bfd"]) == 1 and tracked["bfd"][0]._closed is True
    assert len(tracked["hf"]) == 1 and tracked["hf"][0]._closed is True
    assert len(tracked["pq"]) == 1 and tracked["pq"][0]._closed is True


def test_parallel_ipc_write_in_memory_dataset_dict_parity_and_fallbacks(tmp_path, monkeypatch):
    # Multi-batch in-memory Arrow tables matching _pack_bfd_from_flat's exact multi-chunk structure.
    chunks = [
        pa.table(
            {
                "input_ids": pa.array(
                    [[i * 10 + j for j in range(8)] for i in range(b * 32, (b + 1) * 32)], type=pa.list_(pa.int32())
                ),
                "seq_lengths": pa.array([[4, 4] for _ in range(32)], type=pa.list_(pa.int32())),
            }
        )
        for b in range(6)
    ]
    train_ds = Dataset(InMemoryTable(pa.concat_tables(chunks)), fingerprint="1111222233334444")
    test_ds = Dataset(InMemoryTable(chunks[0]), fingerprint="5555666677778888")
    splits = {"train": train_ds, "test": test_ds}

    ref_dir = tmp_path / "ref_save"
    DatasetDict(splits).save_to_disk(str(ref_dir))
    ref_loaded = load_from_disk(str(ref_dir))

    # 1. Small dataset (< _PARALLEL_IPC_MIN_BYTES) writes 1 Arrow IPC file per split with exact roundtrip parity.
    single_dir = tmp_path / "fast_single"
    assert preparation._try_write_in_memory_dataset_dict(splits, str(single_dir)) is True
    assert sorted(p.name for p in (single_dir / "train").glob("*.arrow")) == ["data-00000-of-00001.arrow"]
    single_loaded = load_from_disk(str(single_dir))
    assert list(single_loaded.keys()) == ["train", "test"]
    for name in ("train", "test"):
        assert single_loaded[name].features == ref_loaded[name].features
        assert single_loaded[name][:] == ref_loaded[name][:]
        assert json.loads((single_dir / name / "state.json").read_text())["_fingerprint"] == splits[name]._fingerprint

    # 2. Large table (>= _PARALLEL_IPC_MIN_BYTES) streams across multiple Arrow IPC files in parallel in exact order.
    monkeypatch.setattr(preparation, "_PARALLEL_IPC_MIN_BYTES", 1024)
    monkeypatch.setattr(preparation, "available_cpu_count", lambda: 4)
    multi_dir = tmp_path / "fast_multi"
    assert preparation._try_write_in_memory_dataset_dict(splits, str(multi_dir)) is True
    train_arrows = sorted(p.name for p in (multi_dir / "train").glob("*.arrow"))
    assert len(train_arrows) == 4
    multi_loaded = load_from_disk(str(multi_dir))
    for name in ("train", "test"):
        assert multi_loaded[name].features == ref_loaded[name].features
        assert multi_loaded[name][:] == ref_loaded[name][:]

    # 3. Guarded fallbacks return False without touching output_dir.
    assert preparation._try_write_in_memory_dataset_dict(splits, "s3://bucket/prefix") is False
    assert (
        preparation._try_write_in_memory_dataset_dict({"train": train_ds.select([5, 0])}, str(tmp_path / "idx"))
        is False
    )
    assert (
        preparation._try_write_in_memory_dataset_dict({"train": train_ds.with_format("numpy")}, str(tmp_path / "fmt"))
        is False
    )
    assert (
        preparation._try_write_in_memory_dataset_dict(
            {"train": Dataset.from_dict({"text": ["hello"]})}, str(tmp_path / "str")
        )
        is False
    )
    assert (
        preparation._try_write_in_memory_dataset_dict(
            {"train": Dataset(InMemoryTable(chunks[0].slice(0, 0)))}, str(tmp_path / "empty")
        )
        is False
    )


def _build_tekken_bpe_tokenizer(
    *,
    ignore_merges: bool = True,
    extra_added: tuple[str, ...] = ("<|a|>", "<|ab|>", "[INST]", "[/INST]"),
) -> PreTrainedTokenizerFast:
    """In-process byte-level BPE tokenizer matching the exact Tekken v15 Split + ByteLevel pre-tokenizer."""
    backend = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(native_text_engine.TEKKEN_V15_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    specials = [_PAD, _EOS, _SPECIAL, *extra_added]
    trainer = trainers.BpeTrainer(
        vocab_size=640,
        min_frequency=2,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        *_sample_texts(300, seed=91),
        "Hello World! 1234567890 foo_bar baz/qux\r\n   trailing   ",
        "The quick brown fox jumps over the lazy dog. ABCdef café naïve résumé",
        "aaaaabbbbbcccccdddddeeeee ababababababababababab",
    ]
    backend.train_from_iterator(corpus, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=_EOS,
        pad_token=_PAD,
        additional_special_tokens=[_SPECIAL, *extra_added],
    )


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "GZIP", "NONE"])
@pytest.mark.parametrize("is_large", [False, True], ids=["string", "large_string"])
def test_native_c99_parquet_plain_unpack_codecs_large_string_and_fail_closed(
    tmp_path, monkeypatch, compression, is_large
):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    rng = random.Random(401)
    dict_prefix = [f"dict-prefix-{i % 5} " + ("alpha beta " * 12) for i in range(400)]
    plain_rows = [f"plain-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(28)) for i in range(1600)]
    texts = dict_prefix + plain_rows
    str_type = pa.large_string() if is_large else pa.string()
    path = tmp_path / f"native_{compression}_{is_large}.parquet"
    pq.write_table(
        pa.table({"id": pa.array(range(len(texts)), type=pa.int64()), "text": pa.array(texts, type=str_type)}),
        path,
        compression=compression,
        use_dictionary=True,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 8)
    ref_table = pq.read_table(path)
    expected_fp = loading._parquet_content_fingerprint(str(path))

    loaded = loading._load_local_parquet(str(path))
    assert loaded["train"].data.table.equals(ref_table)
    assert loaded["train"].data.table.schema == ref_table.schema
    assert loaded["train"].data.table.column("text").num_chunks == 1
    assert loaded["train"]._fingerprint == expected_fp

    # Fail-closed guard: corrupt/truncated plain page returns None from native unpacker.
    out_data = np.empty(64, dtype=np.uint8)
    out_offs = np.zeros(3, dtype=np.int64 if is_large else np.int32)
    assert (
        native_text_engine.unpack_parquet_plain_pages_native(
            [pa.py_buffer(b"\x02\x00\x00\x00\x02\x00")],  # RLE def levels all-0 (null!)
            [1],
            has_def_levels=True,
            is_large=is_large,
            init_row=0,
            init_byte=0,
            out_data=out_data,
            out_offs=out_offs,
            num_threads=2,
        )
        is None
    )


@pytest.mark.parametrize("ignore_merges", [True, False], ids=["ignore_merges", "apply_merges"])
@pytest.mark.parametrize("compact_json", [False, True], ids=["pretty_json", "compact_json"])
@pytest.mark.parametrize("string_merges", [False, True], ids=["array_merges", "string_merges"])
def test_native_c99_tekken_bpe_exact_parity_against_hf_tokenizers(
    tmp_path, ignore_merges, compact_json, string_merges
):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    # Include >2 trigger bytes ('<', '[', '{') in one variant to exercise both SIMD memchr and general trie paths.
    extra_added = ("<|a|>", "<|ab|>", "[INST]", "{END}") if string_merges else ("<|a|>", "<|ab|>", "[INST]", "[/INST]")
    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=ignore_merges, extra_added=extra_added)
    tok_json = tmp_path / "tokenizer.json"
    raw_obj = json.loads(hf_tok.backend_tokenizer.to_str())
    if string_merges:
        raw_obj["model"]["merges"] = [
            f"{a} {b}" if isinstance(m, list) else m
            for m in raw_obj["model"]["merges"]
            for a, b in ([m] if isinstance(m, list) else [(m, "")])
        ]
    if compact_json:
        tok_json.write_text(json.dumps(raw_obj, separators=(",", ":")), encoding="utf-8")
    else:
        tok_json.write_text(json.dumps(raw_obj, indent=2), encoding="utf-8")

    assert native_text_engine.is_native_bpe_eligible_json(str(tok_json))
    native_model = native_text_engine.try_load_native_bpe(
        str(tok_json),
        eos_token=_EOS,
        specials=list(hf_tok.all_special_tokens),
        num_proc=4,
    )
    assert native_model is not None
    assert native_model.vocab_size == len(hf_tok)
    assert native_model.eos_id == hf_tok.eos_token_id

    adversarial_texts = [
        "Hello world! The quick brown fox jumps over 1234567890 lazy dogs.",
        "   leading   spaces   \r\n\r\n   trailing   spaces   ",
        "   ",
        "e\u0301 A\u0301b \u0300 !\u0300 café naïve résumé Ünïcodé",
        "中文测试 日本語 한국어 Кириллица Ελληνικά 🚀🔥✨",
        "\u00a0\u2003\t\n\r\n///!@#///\r\n",
        "<|a|><|ab|><|a|> [INST]alpha[/INST] {END} <not_special [also_not {nope",
        "a" * 600,  # >256 bytes: exercises heap-based O(L log L) long-piece BPE
        "ab" * 180,  # >256 bytes alternating pair merges
        "x",
        "1234567890",
        "ALLCAPS TitleCase camelCase snake_case kebab-case",
        *_sample_texts(280, seed=505),
    ]
    ref_backend = Tokenizer.from_file(str(tok_json))
    ref_backend.no_truncation()
    ref_backend.no_padding()

    for is_large in (False, True):
        str_type = pa.large_string() if is_large else pa.string()
        base_arr = pa.array(["prefix_ignored", *adversarial_texts, "suffix_ignored"], type=str_type)
        sliced_arr = base_arr.slice(1, len(adversarial_texts))
        for add_eos in (True, False):
            for truncate, cap in ((False, 0), (True, 16), (True, 0)):
                chunks = native_text_engine.encode_native_bpe_chunks(
                    native_model,
                    [sliced_arr],
                    eos_id=native_model.eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    cap=cap,
                    num_proc=4,
                )
                assert chunks is not None
                actual = [row for chunk in chunks for row in chunk.to_pylist()]
                expected = []
                for text in adversarial_texts:
                    ids = ref_backend.encode(text, add_special_tokens=False).ids
                    if truncate and len(ids) > cap:
                        ids = ids[:cap]
                    if add_eos:
                        ids = [*ids, native_model.eos_id]
                    if ids:
                        expected.append(ids)
                assert actual == expected
    native_model.close()


@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no_eos"])
def test_native_c99_fused_bfd_pack_exact_parity_against_trl(tmp_path, append_eos):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=True)
    model_dir = _write_clean_local_tokenizer_dir(tmp_path, hf_tok, f"tekken_bfd_{append_eos}")
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=append_eos,
        num_proc=4,
    )
    # 2,350 docs -> 3 BFD batches (1000 + 1000 + 350) including exact seq_length boundaries and >seq_length docs.
    rows = [
        *_sample_texts(2340, seed=606),
        "alpha " * 31,
        "alpha " * 32,
        "alpha " * 80,  # exercises early-stop truncation at seq_length
        "beta <|ab|> gamma [INST] delta [/INST]",
        "e\u0301 " * 25,
        "1234567890 " * 10,
        "a" * 400,
        "short",
        "   ",
        "中文 🚀",
    ]
    # Multi-chunk Arrow table + sliced view to exercise chunk concatenation and slicing.
    part_a = pa.array(rows[:1200], type=pa.string())
    part_b = pa.array(["skip", *rows[1200:]], type=pa.string()).slice(1, len(rows) - 1200)
    ds = Dataset(InMemoryTable(pa.table({"text": pa.chunked_array([part_a, part_b])})))

    tok = prepare_dataset_tool.load_tokenizer(cfg)
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    packed = fast_tokenize_and_pack_text_dataset(ds, tok, cfg, "train")
    assert prepare_dataset_tool.is_deferred_local_tokenizer(tok)
    assert len(tok) == len(hf_tok)

    ref_tokenized = Dataset.from_list(_stock_tokenize_rows(rows, hf_tok, cfg)).remove_columns(["attention_mask"])
    ref_packed = pack_dataset(ref_tokenized, seq_length=cfg.max_length, strategy="bfd")
    assert packed["input_ids"] == ref_packed["input_ids"]
    assert packed["seq_lengths"] == ref_packed["seq_lengths"]


def test_native_c99_bpe_fail_closed_guards_and_deferred_transparency(tmp_path, monkeypatch):
    if not native_text_engine.is_compiler_available() or prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None:
        pytest.skip("C compiler or TokenizersBackend unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=True)
    clean_dir = _write_clean_local_tokenizer_dir(tmp_path, hf_tok, "tekken_clean")
    clean_json = clean_dir / "tokenizer.json"
    base_obj = json.loads(clean_json.read_text(encoding="utf-8"))

    # 1. Fail-closed header / structural rejections.
    for tag, mutator in (
        ("single_word", lambda o: o["added_tokens"][0].update({"single_word": True})),
        ("lstrip", lambda o: o["added_tokens"][0].update({"lstrip": True})),
        ("rstrip", lambda o: o["added_tokens"][0].update({"rstrip": True})),
        ("normalized", lambda o: o["added_tokens"][0].update({"normalized": True})),
        ("bad_regex", lambda o: o["pre_tokenizer"]["pretokenizers"][0]["pattern"].update({"Regex": r"\w+"})),
        ("normalizer", lambda o: o.update({"normalizer": {"type": "NFC"}})),
        ("byte_fallback", lambda o: o["model"].update({"byte_fallback": True})),
        ("unk_token", lambda o: o["model"].update({"unk_token": "<unk>"})),
        ("sparse_id", lambda o: o["model"]["vocab"].update({"sparse_tok": 999999})),
    ):
        obj = json.loads(json.dumps(base_obj))
        mutator(obj)
        bad_path = tmp_path / f"bad_{tag}.json"
        bad_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        assert (
            native_text_engine.try_load_native_bpe(
                str(bad_path), eos_token=_EOS, specials=list(hf_tok.all_special_tokens), num_proc=2
            )
            is None
        ), f"guard {tag} must fail closed"

    # 2. Missing special token configured only in tokenizer_config.json fails closed to materialized HF tokenizer.
    assert (
        native_text_engine.try_load_native_bpe(
            str(clean_json), eos_token=_EOS, specials=[*hf_tok.all_special_tokens, "<|absent|>"], num_proc=2
        )
        is None
    )

    # 3. End-to-end run_dataset_preparation on clean Tekken dir skips ALL fork sessions & matches HF+TRL bit-for-bit.
    rows = _sample_texts(320, seed=707)
    pq_path = tmp_path / "tekken_in.parquet"
    pq.write_table(pa.table({"text": rows}), pq_path)
    out_dir = tmp_path / "tekken_out"

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: types.SimpleNamespace(model_type="mistral3")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "reject_unpackable_family", lambda *a, **kw: None)

    # Monkeypatching start_bfd_planner_pool / start_overlapped_local_parquet_load must never be triggered on native path.
    def _must_not_call(*_a, **_kw):
        raise AssertionError("fork session must not be spawned on native C99 path")

    monkeypatch.setattr(prepare_dataset_tool, "start_bfd_planner_pool", _must_not_call)
    monkeypatch.setattr(prepare_dataset_tool, "start_overlapped_local_parquet_load", _must_not_call)

    cfg = PreprocessingConfig(
        model_name_or_path=str(clean_dir),
        mode="text",
        text_field="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=True,
        num_proc=2,
    )
    prepare_dataset_tool.run_dataset_preparation(
        PrepareDatasetArguments(input=str(pq_path), output=str(out_dir), overwrite=True), cfg
    )
    baked = load_from_disk(str(out_dir))["train"]
    ref_tok = AutoTokenizer.from_pretrained(str(clean_dir), local_files_only=True)
    ref_tokenized = Dataset.from_list(_stock_tokenize_rows(rows, ref_tok, cfg)).remove_columns(["attention_mask"])
    ref_packed = pack_dataset(ref_tokenized, seq_length=cfg.max_length, strategy="bfd")
    assert baked["input_ids"] == ref_packed["input_ids"]
    assert baked["seq_lengths"] == ref_packed["seq_lengths"]

    # 4. Pickling a deferred tokenizer that cached _halo_native_bpe strips the C handle cleanly.
    tok = prepare_dataset_tool.load_tokenizer(cfg)
    _ = tokenize_dataset(Dataset.from_dict({"text": rows[:32]}), tok, cfg, "train")
    assert getattr(tok, "_halo_native_bpe", None) is not None
    restored = pickle.loads(pickle.dumps(tok))
    assert getattr(restored, "_halo_native_bpe", None) is None
    assert restored.backend_tokenizer.to_str() == ref_tok.backend_tokenizer.to_str()

    # 5. Compiler unavailable falls back cleanly to standard path with bit-exact output.
    tok_no_cc = prepare_dataset_tool.load_tokenizer(cfg)
    monkeypatch.setattr(text_batch, "is_compiler_available", lambda: False)
    out_no_cc = tokenize_dataset(Dataset.from_dict({"text": rows[:32]}), tok_no_cc, cfg, "train")
    assert out_no_cc["input_ids"] == [r["input_ids"] for r in _stock_tokenize_rows(rows[:32], ref_tok, cfg)]


def test_reject_unpackable_family_skips_flash_attention_probe_without_dense_leak(monkeypatch):
    # Non-leaking family (e.g. mistral3/llama): declares_flash_attention must NOT be invoked (avoids modeling imports).
    safe_cfg = types.SimpleNamespace(model_type="llama")
    monkeypatch.setattr(collator_rules, "reject_compressed_kv_rows", lambda *_a, **_kw: None)
    monkeypatch.setattr(collator_rules, "reject_unmarked_sequence_mixer_rows", lambda *_a, **_kw: None)
    monkeypatch.setattr(collator_rules, "has_dense_packing_leak", lambda cfg: cfg.model_type == "leaking")
    monkeypatch.setattr(
        collator_rules,
        "declares_flash_attention",
        lambda _cfg: (_ for _ in ()).throw(AssertionError("declares_flash_attention must not run without dense leak")),
    )
    collator_rules.reject_unpackable_family(
        safe_cfg, allow_cross_document_linear_attention=False, flag="--pack_sequences"
    )

    # Leaking family: declares_flash_attention IS checked; sdpa refuses and flash_attention_2 passes.
    leaking_cfg = types.SimpleNamespace(model_type="leaking")
    monkeypatch.setattr(collator_rules, "declares_flash_attention", lambda _cfg: False)
    with pytest.raises(ValueError, match="packing=True"):
        collator_rules.reject_unpackable_family(
            leaking_cfg, allow_cross_document_linear_attention=False, flag="--pack_sequences"
        )
    monkeypatch.setattr(collator_rules, "declares_flash_attention", lambda _cfg: True)
    collator_rules.reject_unpackable_family(
        leaking_cfg, allow_cross_document_linear_attention=False, flag="--pack_sequences"
    )


def test_native_c99_split_libraries_decoupled_parquet_unpack_and_early_reject(tmp_path, monkeypatch):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    pq_lib = native_text_engine.get_pq_unpack_lib()
    bpe_lib = native_text_engine.get_bpe_lib()
    assert pq_lib is not None
    assert bpe_lib is not None
    assert pq_lib is not bpe_lib
    assert native_text_engine.get_native_lib() is bpe_lib

    # Parquet PLAIN unpack must never wait for or touch the BPE library.
    monkeypatch.setattr(
        native_text_engine,
        "get_bpe_lib",
        lambda: (_ for _ in ()).throw(AssertionError("parquet unpack must not depend on BPE library")),
    )
    payload = b"".join(struct.pack("<I", len(s)) + s for s in (b"alpha", b"", b"gamma-delta"))
    out_data = np.empty(len(payload), dtype=np.uint8)
    out_offs = np.zeros(4, dtype=np.int32)
    written = native_text_engine.unpack_parquet_plain_pages_native(
        [pa.py_buffer(payload)],
        [3],
        has_def_levels=False,
        is_large=False,
        init_row=0,
        init_byte=0,
        out_data=out_data,
        out_offs=out_offs,
        num_threads=2,
    )
    assert written == len(b"alphagamma-delta")
    assert out_data[:written].tobytes() == b"alphagamma-delta"
    assert out_offs.tolist() == [0, 5, 5, 16]

    # try_load_native_bpe must validate tokenizer.json BEFORE waiting on get_bpe_lib().
    bad_tok = tmp_path / "not_tekken.json"
    bad_tok.write_text('{"version":"1.0","model":{"type":"WordPiece","vocab":{},"merges":[]}}', encoding="utf-8")
    assert native_text_engine.try_load_native_bpe(str(bad_tok), eos_token=None, specials=(), num_proc=2) is None


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "NONE"])
@pytest.mark.parametrize("is_large", [False, True], ids=["string", "large_string"])
def test_native_c99_multi_chunk_simd_bpe_and_dynamic_parquet_parity(tmp_path, monkeypatch, compression, is_large):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    rng = random.Random(808)
    dict_prefix = [f"dict-row-{i % 4} " + ("xyz " * 20) for i in range(300)]
    edge_rows = [
        "a" * 512,
        "abc" * 180,
        "".join(chr(33 + (k % 90)) for k in range(250)),
        "café naïve 🚀 " * 25,
        "beta <|ab|> gamma [INST] delta [/INST]",
    ]
    plain_rows = [f"plain-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(30)) for i in range(1200)]
    texts = dict_prefix + edge_rows + plain_rows
    str_type = pa.large_string() if is_large else pa.string()
    path = tmp_path / f"dyn_{compression}_{is_large}.parquet"
    pq.write_table(
        pa.table({"id": pa.array(range(len(texts)), type=pa.int64()), "text": pa.array(texts, type=str_type)}),
        path,
        compression=compression,
        use_dictionary=True,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 8)
    ref_table = pq.read_table(path)
    loaded = loading._load_local_parquet(str(path))
    assert loaded["train"].data.table.equals(ref_table)

    # Split into multiple non-uniform sliced chunks to exercise bpe_encode_multi_chunk_mt + SIMD word scanner.
    col = loaded["train"].data.table.column("text").combine_chunks()
    multi_chunks = [col.slice(0, 311), col.slice(311, 509), col.slice(820, len(texts) - 820)]

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=True)
    tok_json = tmp_path / f"tok_{compression}_{is_large}.json"
    tok_json.write_text(hf_tok.backend_tokenizer.to_str(), encoding="utf-8")
    native_model = native_text_engine.try_load_native_bpe(
        str(tok_json), eos_token=_EOS, specials=list(hf_tok.all_special_tokens), num_proc=4
    )
    assert native_model is not None
    try:
        out_chunks = native_text_engine.encode_native_bpe_chunks(
            native_model,
            multi_chunks,
            eos_id=native_model.eos_id,
            add_eos=True,
            truncate=False,
            cap=0,
            num_proc=4,
        )
        assert out_chunks is not None
        actual = [row for c in out_chunks for row in c.to_pylist()]
        expected = [
            [*hf_tok.backend_tokenizer.encode(t, add_special_tokens=False).ids, native_model.eos_id] for t in texts
        ]
        assert actual == expected
    finally:
        native_model.close()


def test_native_c99_lockfree_bpe_load_duplicate_merges_deterministic(tmp_path):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=False)
    raw_obj = json.loads(hf_tok.backend_tokenizer.to_str())
    # Duplicate an early merge at the end so parallel lock-free insert must deterministically keep the lower rank.
    merges = raw_obj["model"]["merges"]
    assert len(merges) >= 8
    raw_obj["model"]["merges"] = [*merges, merges[0], merges[1], merges[2]]
    tok_json = tmp_path / "dup_merges.json"
    tok_json.write_text(json.dumps(raw_obj, indent=2), encoding="utf-8")

    ref_backend = Tokenizer.from_file(str(tok_json))
    ref_backend.no_truncation()
    ref_backend.no_padding()
    probes = _sample_texts(64, seed=909)
    expected = [ref_backend.encode(t, add_special_tokens=False).ids for t in probes]

    for _ in range(3):
        model = native_text_engine.try_load_native_bpe(
            str(tok_json), eos_token=_EOS, specials=list(hf_tok.all_special_tokens), num_proc=8
        )
        assert model is not None
        try:
            chunks = native_text_engine.encode_native_bpe_chunks(
                model,
                [pa.array(probes, type=pa.string())],
                eos_id=None,
                add_eos=False,
                truncate=False,
                cap=0,
                num_proc=4,
            )
            assert chunks is not None
            assert [row for c in chunks for row in c.to_pylist()] == expected
        finally:
            model.close()


@pytest.mark.parametrize("ignore_merges", [True, False], ids=["ignore_merges", "apply_merges"])
def test_native_c99_l1_l2_caches_and_64b_simd_boundary_exact_parity(tmp_path, ignore_merges):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=ignore_merges)
    tok_json = tmp_path / f"tok_64b_{ignore_merges}.json"
    tok_json.write_text(hf_tok.backend_tokenizer.to_str(), encoding="utf-8")
    ref_backend = Tokenizer.from_file(str(tok_json))
    ref_backend.no_truncation()
    ref_backend.no_padding()

    model = native_text_engine.try_load_native_bpe(
        str(tok_json), eos_token=_EOS, specials=list(hf_tok.all_special_tokens), num_proc=4
    )
    assert model is not None

    # 1. Fuzz every offset 57..68 across the 64-byte SIMD block boundary with added tokens, punctuation,
    #    spaces, false triggers, combining marks, 4-byte emoji, and >64-byte single words.
    boundary_rows: list[str] = []
    for off in range(57, 69):
        pad = "a" * off
        boundary_rows.extend(
            [
                f"{pad}<|a|>tail",
                f"{pad}<|ab|> alpha",
                f"{pad}[INST]beta[/INST]",
                f"{pad},<|a|>",
                f"{pad}.\r\n/<|ab|>",
                f"{pad}   <|a|>   ",
                f"{pad}<not_added alpha",
                f"{pad}[not_added beta",
                f"{pad}e\u0301cafe\u0301",
                f"{pad}A\u0301b",
                f"{pad}\U0001f680rocket",
                f"{pad} \n\r\n  next",
                (" " * off) + "<|a|>after",
                (" " * off) + "HelloWorld",
                ("x" * off) + "Y" * 12 + "<|a|>",
            ]
        )
    boundary_rows.extend(
        [
            "a" * 70 + "<|a|>" + "b" * 70,
            " " * 64 + "alpha " + " " * 64 + "<|ab|>",
            "!" * 63 + "/\r\n" + "alpha",
            "0" * 63 + "98765" + "beta",
        ]
    )

    # 2. L1 (len 2..8) + L2 (len 9..16) collision / exact-length / repeat / 2-token probes.
    cache_probes = [
        "alpha beta gamma delta epsilon zeta theta lambda sigma omega kappa tau " * 4,
        "abcdefghij abcdefghik abcdefghil abcdefghim abcdefghij abcdefghik",
        "abcdefghijklmno abcdefghijkxmno abcdefghijklmnop abcdefghijklmnox abcdefghijklmno",
        " " + " ".join("a" * n for n in range(1, 19)) + " " + " ".join("a" * n for n in range(1, 19)),
        " ".join(f"word{i:02d}xyz" for i in range(40)) + " " + " ".join(f"word{i:02d}xyz" for i in range(40)),
    ]

    # 3. Negative control: 200 unique synthetic random 8-byte and 12-byte strings (0% cache reuse).
    rng = random.Random(2026)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    unique_random_rows = [
        " ".join("".join(rng.choice(alphabet) for _ in range(rng.choice((4, 8, 9, 12, 16, 17)))) for _ in range(10))
        for _ in range(200)
    ]

    all_rows = boundary_rows + cache_probes + unique_random_rows
    arr = pa.array(all_rows, type=pa.string())
    try:
        for add_eos in (True, False):
            for truncate, cap in ((False, 0), (True, 15)):
                chunks = native_text_engine.encode_native_bpe_chunks(
                    model,
                    [arr],
                    eos_id=model.eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    cap=cap,
                    num_proc=4,
                )
                assert chunks is not None
                actual = [row for c in chunks for row in c.to_pylist()]
                expected = []
                for text in all_rows:
                    ids = ref_backend.encode(text, add_special_tokens=False).ids
                    if truncate and len(ids) > cap:
                        ids = ids[:cap]
                    if add_eos:
                        ids = [*ids, model.eos_id]
                    if ids:
                        expected.append(ids)
                assert actual == expected
    finally:
        model.close()


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "NONE"])
@pytest.mark.parametrize("is_large", [False, True], ids=["string", "large_string"])
def test_native_c99_inline_per_page_parquet_unpack_and_fail_closed(tmp_path, monkeypatch, compression, is_large):
    if not native_text_engine.is_compiler_available():
        pytest.skip("C compiler unavailable")

    # Ensure pq_unpack.so is ready so inline per-page unpack activates deterministically inside workers.
    pq_lib = native_text_engine.get_pq_unpack_lib()
    assert pq_lib is not None

    rng = random.Random(1024)
    dict_prefix = [f"dict-{i % 5} " + ("alpha beta " * 10) for i in range(300)]
    plain_rows = [f"plain-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(26)) for i in range(1400)]
    texts = dict_prefix + plain_rows
    str_type = pa.large_string() if is_large else pa.string()
    path = tmp_path / f"inline_{compression}_{is_large}.parquet"
    pq.write_table(
        pa.table({"id": pa.array(range(len(texts)), type=pa.int64()), "text": pa.array(texts, type=str_type)}),
        path,
        compression=compression,
        use_dictionary=True,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )

    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "_INLINE_UNPACK_MIN_COL_BYTES", 1024)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)
    ref_table = pq.read_table(path)
    expected_fp = loading._parquet_content_fingerprint(str(path))

    loaded = loading._load_local_parquet(str(path))
    assert loaded["train"].data.table.equals(ref_table)
    assert loaded["train"].data.table.schema == ref_table.schema
    assert loaded["train"]._fingerprint == expected_fp
    assert loaded["train"].data.table.column("text").num_chunks > 1

    # Direct single-page unpack parity + fail-closed checks (null def level, truncated length, trailing bytes).
    good_payload = b"".join(struct.pack("<I", len(s)) + s for s in (b"hello", b"", b"world!"))
    arr = native_text_engine.unpack_single_parquet_plain_page_native(
        pa.py_buffer(good_payload), 3, has_def_levels=False, is_large=is_large, lib=pq_lib
    )
    assert arr is not None and arr.to_pylist() == ["hello", "", "world!"]
    assert arr.type == str_type

    # Single-run RLE definition levels: 3 ones -> def_len=2, hdr=(3<<1)=6, val=1.
    good_def_payload = struct.pack("<I", 2) + bytes([6, 1]) + good_payload
    arr_def = native_text_engine.unpack_single_parquet_plain_page_native(
        pa.py_buffer(good_def_payload), 3, has_def_levels=True, is_large=is_large, lib=pq_lib
    )
    assert arr_def is not None and arr_def.to_pylist() == ["hello", "", "world!"]

    # Null definition level (all zeros) -> fail closed.
    null_def_payload = struct.pack("<I", 2) + bytes([6, 0]) + good_payload
    assert (
        native_text_engine.unpack_single_parquet_plain_page_native(
            pa.py_buffer(null_def_payload), 3, has_def_levels=True, is_large=is_large, lib=pq_lib
        )
        is None
    )
    # Truncated string length -> fail closed.
    trunc_payload = struct.pack("<I", 99) + b"short"
    assert (
        native_text_engine.unpack_single_parquet_plain_page_native(
            pa.py_buffer(trunc_payload), 1, has_def_levels=False, is_large=is_large, lib=pq_lib
        )
        is None
    )
    # Trailing unconsumed bytes -> fail closed.
    assert (
        native_text_engine.unpack_single_parquet_plain_page_native(
            pa.py_buffer(good_payload + b"extra"), 3, has_def_levels=False, is_large=is_large, lib=pq_lib
        )
        is None
    )


def test_decoded_page_budget_releases_after_last_reader():
    decoded = []
    owners = [b"page one", b"page two", b"page end"]

    def decode(index):
        decoded.append(index)
        return pa.py_buffer(owners[index])

    with ThreadPoolExecutor(max_workers=1) as executor:
        pages = loading._DecodedPagePool(executor, decode, [8, 8, 8], [2, 1, 1], 16, 3)
        assert pages.acquire(0) == pa.py_buffer(owners[0]).address
        assert pages.acquire(1) == pa.py_buffer(owners[1]).address
        assert decoded == [0, 1]
        pages.release(0)
        assert pages.acquire(0) == pa.py_buffer(owners[0]).address
        executor.submit(lambda: None).result()
        assert decoded == [0, 1]
        pages.release(0)
        assert pages.acquire(2) == pa.py_buffer(owners[2]).address
        assert decoded == [0, 1, 2]
        pages.release(1)
        pages.release(2)


@pytest.mark.parametrize("compression", ["SNAPPY", "ZSTD", "NONE"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no_eos"])
def test_native_c99_column_projected_stream_parquet_to_ipc_parity(
    tmp_path, monkeypatch, caplog, compression, append_eos
):
    if not native_text_engine.is_compiler_available() or prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None:
        pytest.skip("C compiler or TokenizersBackend unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=True)
    model_dir = _write_clean_local_tokenizer_dir(tmp_path, hf_tok, f"stream_tok_{compression}_{append_eos}")

    # 2,350+ rows (>2 BFD batches of 1,000) with dict prefix + multi-PLAIN pages + unused columns (id, url, score).
    rng = random.Random(3030)
    dict_prefix = [f"dict-row-{i % 4} " + ("alpha beta " * 6) for i in range(300)]
    edge_rows = [
        "alpha " * 31,
        "alpha " * 32,
        "alpha " * 80,
        "beta <|ab|> gamma [INST] delta [/INST]",
        "e\u0301 café naïve 🚀 " * 8,
        "a" * 350,
        "   ",
    ]
    plain_rows = [f"row-{i}-" + " ".join(rng.choice(_WORDS) for _ in range(rng.randrange(2, 24))) for i in range(2050)]
    texts = dict_prefix + edge_rows + plain_rows

    pq_path = tmp_path / f"stream_{compression}_{append_eos}.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(range(len(texts)), type=pa.int64()),
                "url": pa.array([f"https://example.invalid/{i}" for i in range(len(texts))], type=pa.string()),
                "score": pa.array([float(i % 10) for i in range(len(texts))], type=pa.float64()),
                "text": pa.array(texts, type=pa.string()),
            }
        ),
        pq_path,
        compression=compression,
        use_dictionary=True,
        data_page_size=8192,
        dictionary_pagesize_limit=4096,
        write_batch_size=256,
        data_page_version="1.0",
    )
    out_dir = tmp_path / f"stream_out_{compression}_{append_eos}"

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: types.SimpleNamespace(model_type="mistral3")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "reject_unpackable_family", lambda *a, **kw: None)
    # Proves the column-projected streaming path handled the bake without falling back to full-table load.
    monkeypatch.setattr(
        loading,
        "load_dataset_from_source",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("stream bake must not fall back to generic loader")),
    )

    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=append_eos,
        num_proc=4,
    )

    def reject_eager_decode(*args, **kwargs):
        pytest.fail("bounded page leases fell back to eager decode")

    with monkeypatch.context() as leased, caplog.at_level(logging.INFO, logger="halo"):
        leased.setenv("HALO_PARQUET_PAGE_OVERLAP", "1")
        leased.setattr(prepare_dataset_tool, "decompress_single_parquet_column_pages", reject_eager_decode)
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_path), output=str(out_dir), overwrite=True), cfg
        )

    eager_dir = tmp_path / "eager"

    def reject_page_leases(*args, **kwargs):
        pytest.fail("default Parquet bake opened bounded page leases")

    with monkeypatch.context() as eager:
        eager.delenv("HALO_PARQUET_PAGE_OVERLAP", raising=False)
        eager.setattr(prepare_dataset_tool, "open_projected_parquet_page_leases", reject_page_leases)
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_path), output=str(eager_dir), overwrite=True), cfg
        )

    def artifact_digests(path):
        metadata = json.loads((path / "metadata.json").read_text())
        metadata.pop("created_at")
        return {
            "metadata.json": hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest(),
            **{
                str(item.relative_to(path)): hashlib.sha256(item.read_bytes()).hexdigest()
                for item in path.rglob("*")
                if item.is_file() and item.name != "metadata.json"
            },
        }

    assert artifact_digests(out_dir) == artifact_digests(eager_dir)

    if compression == "SNAPPY" and append_eos:
        original_acquire = loading._DecodedPagePool.acquire
        rejected_pages = []

        def reject_page(self, index):
            if index == 3:
                rejected_pages.append(index)
                return None
            return original_acquire(self, index)

        with monkeypatch.context() as broken:
            broken.setenv("HALO_PARQUET_PAGE_OVERLAP", "1")
            broken.setattr(loading._DecodedPagePool, "acquire", reject_page)
            fallback_dir = tmp_path / "fallback"
            prepare_dataset_tool.run_dataset_preparation(
                PrepareDatasetArguments(input=str(pq_path), output=str(fallback_dir), overwrite=True), cfg
            )
        assert rejected_pages
        assert artifact_digests(fallback_dir) == artifact_digests(eager_dir)
        assert not fallback_dir.with_suffix(".halo-staging").exists()

    messages = [record.getMessage() for record in caplog.records]
    assert "[tokenizing and packing train] Main (rank 0)..." in messages
    assert "[tokenizing and packing train] Main (rank 0) completed" in messages

    baked_dict = load_from_disk(str(out_dir))
    assert list(baked_dict.keys()) == ["train"]
    baked = baked_dict["train"]

    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    ref_tokenized = Dataset.from_list(_stock_tokenize_rows(texts, ref_tok, cfg)).remove_columns(["attention_mask"])
    ref_packed = pack_dataset(ref_tokenized, seq_length=cfg.max_length, strategy="bfd")
    assert baked["input_ids"] == ref_packed["input_ids"]
    assert baked["seq_lengths"] == ref_packed["seq_lengths"]

    meta = load_preprocessed_metadata(str(out_dir))
    assert meta.total_train_examples == len(ref_packed)
    assert meta.total_test_examples == 0
    assert meta.tokenizer_vocab_size == len(ref_tok)
    assert meta.packed is True
    assert meta.packing_strategy == "bfd"
    assert meta.num_shards == 1


def test_native_c99_stream_parquet_to_ipc_fail_closed_guards(tmp_path, monkeypatch):
    if not native_text_engine.is_compiler_available() or prepare_dataset_tool._DEFERRED_LOCAL_TOKENIZER_CLS is None:
        pytest.skip("C compiler or TokenizersBackend unavailable")

    hf_tok = _build_tekken_bpe_tokenizer(ignore_merges=True)
    model_dir = _write_clean_local_tokenizer_dir(tmp_path, hf_tok, "stream_guards_tok")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(loading, "_MIN_PARALLEL_PARQUET_COL_BYTES", 1024)
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: types.SimpleNamespace(model_type="mistral3")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "reject_unpackable_family", lambda *a, **kw: None)

    base_rows = [f"row-{i} " + ("alpha beta gamma delta " * 6) for i in range(600)]

    # 1. Missing declared text_field fails closed to standard path and raises exact missing-column ValueError.
    pq_missing = tmp_path / "missing_col.parquet"
    pq.write_table(pa.table({"body": base_rows}), pq_missing, data_page_size=4096, write_batch_size=128)
    cfg_missing = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    with pytest.raises(ValueError, match="text"):
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_missing), output=str(tmp_path / "out_missing"), overwrite=True),
            cfg_missing,
        )

    # 2. Unconsumed VLM image column fails closed to standard path and raises ValueError mentioning "images".
    pq_images = tmp_path / "with_images.parquet"
    pq.write_table(
        pa.table({"text": base_rows, "images": [b"png"] * len(base_rows)}),
        pq_images,
        data_page_size=4096,
        write_batch_size=128,
    )
    with pytest.raises(ValueError, match="images"):
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_images), output=str(tmp_path / "out_images"), overwrite=True),
            cfg_missing,
        )

    # 3. Monkeypatched bake / coordinated_pack / tokenize_dataset must bypass the streaming fast path.
    pq_clean = tmp_path / "clean.parquet"
    pq.write_table(
        pa.table({"text": base_rows}),
        pq_clean,
        compression="SNAPPY",
        use_dictionary=False,
        data_page_size=4096,
        write_batch_size=128,
        data_page_version="1.0",
    )
    pack_calls = []
    real_pack = preparation.coordinated_pack

    def _recording_pack(*args, **kwargs):
        pack_calls.append(1)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(preparation, "coordinated_pack", _recording_pack)
    out_patched = tmp_path / "out_patched"
    prepare_dataset_tool.run_dataset_preparation(
        PrepareDatasetArguments(input=str(pq_clean), output=str(out_patched), overwrite=True),
        cfg_missing,
    )
    assert len(pack_calls) == 1
    assert len(load_from_disk(str(out_patched))["train"]) > 0

    # 4. Mixed empty strings fail closed from streaming to standard path so 1,000-row BFD batch alignment stays exact.
    monkeypatch.setattr(preparation, "coordinated_pack", real_pack)
    mixed_rows = [
        *[f"dict-{i % 4} alpha beta" for i in range(250)],
        "",  # empty string in PLAIN page shifts 1,000-row BFD boundaries -> streaming must fail closed
        *[f"plain-{i} alpha gamma delta" for i in range(1200)],
    ]
    pq_mixed = tmp_path / "mixed_empty.parquet"
    pq.write_table(
        pa.table({"text": mixed_rows}),
        pq_mixed,
        compression="SNAPPY",
        use_dictionary=True,
        data_page_size=4096,
        dictionary_pagesize_limit=2048,
        write_batch_size=128,
        data_page_version="1.0",
    )
    out_mixed = tmp_path / "out_mixed"
    prepare_dataset_tool.run_dataset_preparation(
        PrepareDatasetArguments(input=str(pq_mixed), output=str(out_mixed), overwrite=True),
        cfg_missing,
    )
    ref_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    ref_mixed_tok = Dataset.from_list(_stock_tokenize_rows(mixed_rows, ref_tok, cfg_missing)).remove_columns(
        ["attention_mask"]
    )
    ref_mixed_packed = pack_dataset(ref_mixed_tok, seq_length=cfg_missing.max_length, strategy="bfd")
    baked_mixed = load_from_disk(str(out_mixed))["train"]
    assert baked_mixed["input_ids"] == ref_mixed_packed["input_ids"]
    assert baked_mixed["seq_lengths"] == ref_mixed_packed["seq_lengths"]

    # 5. All-empty text rows fail closed cleanly (raises ValueError, leaves no staged dir behind).
    pq_empty = tmp_path / "all_empty.parquet"
    pq.write_table(
        pa.table({"text": [""] * 400}),
        pq_empty,
        compression="SNAPPY",
        use_dictionary=False,
        data_page_size=512,
        write_batch_size=64,
        data_page_version="1.0",
    )
    out_empty = tmp_path / "out_empty"
    with pytest.raises(ValueError, match="Every example"):
        prepare_dataset_tool.run_dataset_preparation(
            PrepareDatasetArguments(input=str(pq_empty), output=str(out_empty), overwrite=True),
            cfg_missing,
        )
    assert not out_empty.exists()
    assert not (tmp_path / "out_empty.halo-staging").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
