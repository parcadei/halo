"""Direct batched Rust tokenization of raw-text splits into an in-memory Arrow dataset without fork or map pickling."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import transformers
from datasets import Dataset
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.loading import effective_available_ram_bytes
from halo.hardware import available_host_ram_bytes
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.runtime.ranks import is_multi_rank_run

# Transformers 5.x exposes the fast backend as TokenizersBackend (aliased to PreTrainedTokenizerFast).
_FAST_TOKENIZER_BASE = getattr(transformers, "TokenizersBackend", PreTrainedTokenizerFast)
_FAST_ENCODE_PLUS = getattr(_FAST_TOKENIZER_BASE, "_encode_plus", None)
_FAST_CONVERT_ENCODING = getattr(_FAST_TOKENIZER_BASE, "_convert_encoding", None)

# Minimum rows per thread so small splits stay on one thread without thread-pool startup overhead.
_MIN_ROWS_PER_WORKER = 1024
# Dynamic work-stealing slices per worker to absorb outlier/domain skew while keeping deterministic row order.
_TASKS_PER_WORKER = 4
# L3-friendly sub-batch size per Rust encode_batch_fast call (also bounds per-slice Arrow index takes).
_SUB_BATCH_ROWS = 512
_INT32_MAX = (1 << 31) - 1
# Corpora larger than this (or exceeding host/cgroup RAM headroom) stay on streaming Dataset.map.
_MAX_DIRECT_TEXT_BYTES = 2 << 30
_DIRECT_TEXT_RAM_HEADROOM = 6
# Exact falsy set parsed by Rust tokenizers' TOKENIZERS_PARALLELISM env check (unset defaults to Rayon enabled).
_FALSY_PARALLELISM_ENV = frozenset({"", "off", "false", "f", "no", "n", "0"})


def supports_fast_text_tokenization(tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether ``tokenizer`` and ``config`` are eligible for direct batched Rust raw-text tokenization."""
    if config.mode != "text" or config.is_vlm or config.train_on_completions_only or is_multi_rank_run():
        return False
    # type(), not isinstance(): GigatokenTokenizerProxy spoofs __class__ to the wrapped tokenizer.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return False
    if not isinstance(tokenizer, _FAST_TOKENIZER_BASE):
        return False
    if _FAST_ENCODE_PLUS is None or getattr(type(tokenizer), "_encode_plus", None) is not _FAST_ENCODE_PLUS:
        return False
    if _FAST_CONVERT_ENCODING is not None and (
        getattr(type(tokenizer), "_convert_encoding", None) is not _FAST_CONVERT_ENCODING
    ):
        return False
    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
        return False
    if hasattr(tokenizer, "_switch_to_input_mode"):
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not getattr(tokenizer, "is_fast", False):
        return False
    return callable(getattr(backend, "encode_batch_fast", None)) and callable(getattr(backend, "to_str", None))


def supports_fast_text_dataset(dataset: Dataset, config: PreprocessingConfig) -> bool:
    """Whether ``dataset`` holds a bounded string Arrow column ready for direct in-memory tokenization."""
    if len(dataset) == 0 or config.text_field not in dataset.column_names:
        return False
    col_type = dataset.data.schema.field(config.text_field).type
    if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type)):
        return False
    col_nbytes = dataset.data.column(config.text_field).nbytes
    if col_nbytes > _MAX_DIRECT_TEXT_BYTES:
        return False
    avail_ram = effective_available_ram_bytes(available_host_ram_bytes())
    return avail_ram is None or col_nbytes * _DIRECT_TEXT_RAM_HEADROOM < avail_ram


def _partition_by_byte_length(
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    num_tasks: int,
) -> list[tuple[int, int]]:
    """Contiguous ``(start, end)`` ranges balanced by UTF-8 byte length without materializing an indexed string copy."""
    n = len(indices) if indices is not None else len(raw_col)
    if n == 0:
        return []
    if num_tasks <= 1:
        return [(0, n)]
    lengths = pc.fill_null(pc.binary_length(raw_col), 0).to_numpy(zero_copy_only=False)
    if indices is not None:
        lengths = lengths[indices.to_numpy(zero_copy_only=False)]
    cum = np.cumsum(lengths, dtype=np.int64)
    total_bytes = int(cum[-1])
    if total_bytes == 0:
        step = max(1, (n + num_tasks - 1) // num_tasks)
        return [(start, min(n, start + step)) for start in range(0, n, step)]
    targets = np.linspace(0, total_bytes, num_tasks + 1, dtype=np.int64)[1:-1]
    cuts = np.searchsorted(cum, targets, side="right")
    bounds = [0, *(min(int(cut), n) for cut in cuts), n]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]


def _build_shared_tokenizer(backend_tokenizer: Any, split_special_tokens: bool) -> tuple[Tokenizer, str]:
    """One clean read-only Rust tokenizer shared across worker threads (lock-free thread-local BPE cache)."""
    shared = Tokenizer.from_str(backend_tokenizer.to_str())
    shared.no_truncation()
    shared.no_padding()
    canonical_json = shared.to_str()
    if hasattr(shared, "encode_special_tokens"):
        shared.encode_special_tokens = split_special_tokens
    return shared, canonical_json


def _tokenize_slice(
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    start: int,
    end: int,
    *,
    shared_tok: Tokenizer,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    list_id_type: pa.DataType,
    include_attention_mask: bool,
) -> pa.Table:
    """Tokenize logical rows ``[start, end)`` using a shared read-only Rust backend into a typed Arrow table."""
    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    mask_list_type = pa.list_(pa.int8())

    for pos in range(start, end, _SUB_BATCH_ROWS):
        batch_len = min(_SUB_BATCH_ROWS, end - pos)
        if indices is not None:
            raw_batch = raw_col.take(indices.slice(pos, batch_len)).to_pylist()
        else:
            raw_batch = raw_col.slice(pos, batch_len).to_pylist()
        valid_texts = [text for text in raw_batch if isinstance(text, str) and text]
        if not valid_texts:
            continue
        encodings = shared_tok.encode_batch_fast(valid_texts, add_special_tokens=False)
        kept: list[list[int]] = []
        for enc in encodings:
            ids = enc.ids
            if truncate and len(ids) > cap:
                del ids[cap:]
            if add_eos:
                ids.append(eos_id)
            if ids:
                kept.append(ids)
        if not kept:
            continue
        ids_arr = pa.array(kept, type=list_id_type)
        id_chunks.append(ids_arr)
        if include_attention_mask:
            ones = pa.array(np.ones(len(ids_arr.values), dtype=np.int8), type=pa.int8())
            mask_chunks.append(pa.ListArray.from_arrays(ids_arr.offsets, ones))

    ids_col = pa.chunked_array(id_chunks, type=list_id_type) if id_chunks else pa.array([], type=list_id_type)
    if not include_attention_mask:
        return pa.table({"input_ids": ids_col})
    mask_col = pa.chunked_array(mask_chunks, type=mask_list_type) if mask_chunks else pa.array([], type=mask_list_type)
    return pa.table({"input_ids": ids_col, "attention_mask": mask_col})


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    include_attention_mask: bool = True,
) -> Dataset:
    """Tokenize a raw-text split across threads sharing one Rust backend, matching ``build_text_row_processor``."""
    original_len = len(dataset)
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = max(0, config.max_length - 1 if add_eos else config.max_length)
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
    use_int32 = len(tokenizer) <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
    list_id_type = pa.list_(pa.int32() if use_int32 else pa.int64())
    num_proc = resolve_map_num_proc(config.num_proc)
    # Match Rust tokenizers' exact Rayon check: unset defaults to enabled, avoiding nested ThreadPool + Rayon pools.
    env_parallel = os.environ.get("TOKENIZERS_PARALLELISM")
    rayon_enabled = env_parallel is None or env_parallel.strip().lower() not in _FALSY_PARALLELISM_ENV
    num_workers = 1 if rayon_enabled else max(1, min(num_proc, max(1, original_len // _MIN_ROWS_PER_WORKER)))
    num_tasks = 1 if num_workers == 1 else min(original_len, num_workers * _TASKS_PER_WORKER)

    def _run() -> Dataset:
        shared_tok, backend_json = _build_shared_tokenizer(tokenizer.backend_tokenizer, split_special_tokens)
        raw_col = dataset.data.column(config.text_field)
        indices = dataset._indices.column(0) if dataset._indices is not None else None
        ranges = _partition_by_byte_length(raw_col, indices, num_tasks)
        slice_kwargs = {
            "shared_tok": shared_tok,
            "eos_id": eos_id,
            "add_eos": add_eos,
            "truncate": truncate,
            "cap": cap,
            "list_id_type": list_id_type,
            "include_attention_mask": include_attention_mask,
        }
        if num_workers == 1 or len(ranges) == 1:
            tables = [_tokenize_slice(raw_col, indices, start, end, **slice_kwargs) for start, end in ranges]
        else:
            with ThreadPoolExecutor(max_workers=min(num_workers, len(ranges))) as pool:
                futures = [
                    pool.submit(_tokenize_slice, raw_col, indices, start, end, **slice_kwargs) for start, end in ranges
                ]
                tables = [future.result() for future in futures]

        table = pa.concat_tables(tables)
        kept_len = table.num_rows
        if original_len > 0 and kept_len == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
                f"or an assistant_message_template that does not match the rendered assistant turn, "
                f"not max_length={config.max_length}. Inspect one raw example against the config."
            )
        report_rejected_rows(
            original_len,
            kept_len,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        backend_hash = hashlib.sha256(backend_json.encode("utf-8")).hexdigest()[:16]
        fp_payload = (
            f"{rank_stable_dataset_id(dataset)}|{original_len}|{kept_len}|{config.text_field}"
            f"|{config.max_length}|{config.append_eos}|{config.pack_sequences}"
            f"|{config.train_on_completions_only}|{include_attention_mask}|{eos_id}|{split_special_tokens}|{backend_hash}"
        )
        fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:32]
        tokenized = Dataset(InMemoryTable(table), fingerprint=fingerprint)
        stamp_cache_key(tokenized, f"text_batch_{fingerprint}")
        return tokenized

    return run_load_rank_first(_run, operation_name=f"tokenizing {split_name}")
