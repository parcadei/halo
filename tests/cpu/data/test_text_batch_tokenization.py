#!/usr/bin/env python
"""Direct Parquet loading, fast batched Rust raw-text tokenization and non-pickling in-memory packing parity."""

from __future__ import annotations

import logging
import os
import random
import struct
import sys
import threading
import time
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_from_disk
from datasets.table import InMemoryTable, MemoryMappedTable
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import prepare_dataset_tool, text_batch
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments
from halo.data.preprocessed.text_batch import supports_fast_text_dataset, supports_fast_text_tokenization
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
