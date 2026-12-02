"""Direct batched Rust tokenization of raw-text splits into an in-memory Arrow dataset without map pickling."""

import contextlib
import hashlib
import io
import os
import selectors
import signal
import struct
import sys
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

# Minimum rows per worker so small splits stay single-process without pool startup overhead.
_MIN_ROWS_PER_WORKER = 1024
# Dynamic work-stealing slices per worker to absorb outlier/domain skew while keeping deterministic row order.
_TASKS_PER_WORKER = 4
_FORK_TASKS_PER_WORKER = 8
# Keeps the pre-loaded 4-byte task queue within POSIX PIPE_BUF (4096 bytes) so writes before fork never block.
_MAX_TASK_PIPE_ITEMS = 1024
# L3-friendly sub-batch size per Rust encode_batch_fast call (also bounds per-slice Arrow index takes).
_SUB_BATCH_ROWS = 512
_INT32_MAX = (1 << 31) - 1
# Corpora larger than this (or exceeding host/cgroup RAM headroom) stay on streaming Dataset.map.
_MAX_DIRECT_TEXT_BYTES = 2 << 30
_DIRECT_TEXT_RAM_HEADROOM = 6
# Exact falsy set parsed by Rust tokenizers' TOKENIZERS_PARALLELISM env check (unset defaults to Rayon enabled).
_FALSY_PARALLELISM_ENV = frozenset({"", "off", "false", "f", "no", "n", "0"})
_TASK_ID_STRUCT = struct.Struct("<i")
# Framing header for each forked tokenize result: (task_id, n_rows, off_nbytes, val_nbytes); task_id=-1 signals error.
_TOKEN_HEADER_STRUCT = struct.Struct("<iiQQ")
_MAX_ERROR_BYTES = 4000
_MISSING_TASK = object()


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


def _partition_by_byte_length_with_weights(
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    num_tasks: int,
) -> list[tuple[int, int, int]]:
    """Contiguous ``(start, end, byte_weight)`` ranges balanced by UTF-8 byte length without copying string data."""
    n = len(indices) if indices is not None else len(raw_col)
    if n == 0:
        return []
    lengths = pc.fill_null(pc.binary_length(raw_col), 0).to_numpy(zero_copy_only=False)
    if indices is not None:
        lengths = lengths[indices.to_numpy(zero_copy_only=False)]
    cum = np.cumsum(lengths, dtype=np.int64)
    total_bytes = int(cum[-1])
    if num_tasks <= 1:
        return [(0, n, total_bytes)]
    if total_bytes == 0:
        step = max(1, (n + num_tasks - 1) // num_tasks)
        return [(start, min(n, start + step), 0) for start in range(0, n, step)]
    targets = np.linspace(0, total_bytes, num_tasks + 1, dtype=np.int64)[1:-1]
    cuts = np.searchsorted(cum, targets, side="right")
    bounds = [0, *(min(int(cut), n) for cut in cuts), n]
    weighted: list[tuple[int, int, int]] = []
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        if start < end:
            weight = int(cum[end - 1]) - (int(cum[start - 1]) if start > 0 else 0)
            weighted.append((start, end, weight))
    return weighted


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
    return [(start, end) for start, end, _ in _partition_by_byte_length_with_weights(raw_col, indices, num_tasks)]


def _lpt_task_order(weighted_ranges: list[tuple[int, int, int]]) -> list[int]:
    """Task indices sorted by descending byte weight (longest processing time first) with deterministic tie-breaking."""
    return sorted(range(len(weighted_ranges)), key=lambda idx: (-weighted_ranges[idx][2], idx))


def _build_shared_tokenizer(backend_tokenizer: Any, split_special_tokens: bool) -> tuple[Tokenizer, str]:
    """One clean read-only Rust tokenizer (lock-free thread-local BPE cache) and its canonical JSON."""
    if backend_tokenizer.truncation is None and backend_tokenizer.padding is None:
        canonical_json = backend_tokenizer.to_str()
        if getattr(backend_tokenizer, "encode_special_tokens", split_special_tokens) == split_special_tokens:
            return backend_tokenizer, canonical_json
        shared = Tokenizer.from_str(canonical_json)
        if hasattr(shared, "encode_special_tokens"):
            shared.encode_special_tokens = split_special_tokens
        return shared, canonical_json

    shared = Tokenizer.from_str(backend_tokenizer.to_str())
    shared.no_truncation()
    shared.no_padding()
    canonical_json = shared.to_str()
    if hasattr(shared, "encode_special_tokens"):
        shared.encode_special_tokens = split_special_tokens
    return shared, canonical_json


def _build_static_attention_masks(id_chunks: list[pa.Array]) -> list[pa.Array]:
    """Build all-ones int8 ``attention_mask`` chunks slicing one shared buffer across ``id_chunks``."""
    if not id_chunks:
        return []
    max_task_vals = max(len(arr.values) for arr in id_chunks)
    static_ones = pa.array(np.ones(max_task_vals, dtype=np.int8), type=pa.int8())
    return [pa.ListArray.from_arrays(arr.offsets, static_ones.slice(0, len(arr.values))) for arr in id_chunks]


def _tokenize_range_chunks(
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
) -> list[pa.Array]:
    """Tokenize logical rows ``[start, end)`` into non-empty ``input_ids`` Arrow list chunks."""
    id_chunks: list[pa.Array] = []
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
        if kept:
            id_chunks.append(pa.array(kept, type=list_id_type))
    return id_chunks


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
    id_chunks = _tokenize_range_chunks(
        raw_col,
        indices,
        start,
        end,
        shared_tok=shared_tok,
        eos_id=eos_id,
        add_eos=add_eos,
        truncate=truncate,
        cap=cap,
        list_id_type=list_id_type,
    )
    ids_col = pa.chunked_array(id_chunks, type=list_id_type) if id_chunks else pa.array([], type=list_id_type)
    if not include_attention_mask:
        return pa.table({"input_ids": ids_col})
    mask_list_type = pa.list_(pa.int8())
    mask_chunks = _build_static_attention_masks(id_chunks)
    mask_col = pa.chunked_array(mask_chunks, type=mask_list_type) if mask_chunks else pa.array([], type=mask_list_type)
    return pa.table({"input_ids": ids_col, "attention_mask": mask_col})


def _write_all(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write every byte of ``data`` to blocking file descriptor ``fd``."""
    view = memoryview(data).cast("B")
    sent = 0
    total = len(view)
    while sent < total:
        written = os.write(fd, view[sent:])
        if written <= 0:
            raise OSError("short write to tokenize worker pipe")
        sent += written


def _read_exact(fd: int, n: int) -> bytes:
    """Read exactly ``n`` bytes from blocking ``fd``; returns ``b""`` on clean EOF before any byte."""
    first = os.read(fd, n)
    if not first or len(first) == n:
        return first
    buf = bytearray(first)
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError(f"truncated tokenize task read ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


def _serialize_token_task(res_w: int, task_id: int, id_chunks: list[pa.Array]) -> None:
    """Stream ``task_id``'s coalesced ``input_ids`` offsets and values buffers zero-copy to ``res_w``."""
    if not id_chunks:
        _write_all(res_w, _TOKEN_HEADER_STRUCT.pack(task_id, 0, 0, 0))
        return
    coalesced = id_chunks[0] if len(id_chunks) == 1 else pa.concat_arrays(id_chunks)
    n_rows = len(coalesced)
    if n_rows == 0:
        _write_all(res_w, _TOKEN_HEADER_STRUCT.pack(task_id, 0, 0, 0))
        return
    off_arr = coalesced.offsets
    val_arr = coalesced.values
    item_nbytes = val_arr.type.bit_width // 8
    off_start = off_arr.offset * 4
    off_nbytes = (n_rows + 1) * 4
    val_start = val_arr.offset * item_nbytes
    val_nbytes = len(val_arr) * item_nbytes
    off_view = memoryview(off_arr.buffers()[1])[off_start : off_start + off_nbytes]
    _write_all(res_w, _TOKEN_HEADER_STRUCT.pack(task_id, n_rows, off_nbytes, val_nbytes))
    _write_all(res_w, off_view)
    if val_nbytes:
        val_view = memoryview(val_arr.buffers()[1])[val_start : val_start + val_nbytes]
        _write_all(res_w, val_view)


def _send_token_error(res_w: int, exc: BaseException) -> None:
    """Best-effort error frame write from a worker before exiting non-zero."""
    err_bytes = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")[:_MAX_ERROR_BYTES]
    with contextlib.suppress(OSError):
        _write_all(res_w, _TOKEN_HEADER_STRUCT.pack(-1, 0, len(err_bytes), 0))
        if err_bytes:
            _write_all(res_w, err_bytes)


def _run_tokenize_worker(
    task_r: int,
    res_w: int,
    ranges: list[tuple[int, int]],
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    *,
    shared_tok: Tokenizer,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    list_id_type: pa.DataType,
) -> None:
    """Child loop popping task IDs from ``task_r`` and streaming Arrow list buffers to ``res_w``."""
    try:
        # Disable nested Rayon inside each forked worker without mutating the parent environment.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        while True:
            raw_id = _read_exact(task_r, _TASK_ID_STRUCT.size)
            if not raw_id:
                break
            (task_id,) = _TASK_ID_STRUCT.unpack(raw_id)
            start, end = ranges[task_id]
            id_chunks = _tokenize_range_chunks(
                raw_col,
                indices,
                start,
                end,
                shared_tok=shared_tok,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                cap=cap,
                list_id_type=list_id_type,
            )
            _serialize_token_task(res_w, task_id, id_chunks)
    except BaseException as exc:
        _send_token_error(res_w, exc)
        with contextlib.suppress(OSError):
            os.close(task_r)
        with contextlib.suppress(OSError):
            os.close(res_w)
        os._exit(1)
    with contextlib.suppress(OSError):
        os.close(task_r)
    with contextlib.suppress(OSError):
        os.close(res_w)
    os._exit(0)


class _TokenPipeReader:
    """Non-blocking state machine draining framed Arrow list buffers from one worker pipe."""

    def __init__(self, fd: int, num_tasks: int, value_type: pa.DataType) -> None:
        os.set_blocking(fd, False)
        self.fd = fd
        self._fio = io.FileIO(fd, "rb", closefd=False)
        self._num_tasks = num_tasks
        self._value_type = value_type
        self._item_nbytes = value_type.bit_width // 8
        self._phase = "header"
        self._hdr_buf = bytearray(_TOKEN_HEADER_STRUCT.size)
        self._hdr_mv = memoryview(self._hdr_buf)
        self._pos = 0
        self._task_id = 0
        self._n_rows = 0
        self._off_nbytes = 0
        self._val_nbytes = 0
        self._off_buf: bytearray | None = None
        self._val_buf: bytearray | None = None
        self._err_buf: bytearray | None = None
        self._active_mv: memoryview | None = None

    def drain(self, results: list[Any]) -> bool:
        """Read all currently available bytes; returns True once the pipe reaches clean EOF."""
        while True:
            if self._phase == "header":
                n = self._fio.readinto(self._hdr_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    if self._pos == 0:
                        return True
                    raise RuntimeError(
                        f"Tokenize worker pipe closed mid-header ({self._pos}/{_TOKEN_HEADER_STRUCT.size} bytes)"
                    )
                self._pos += n
                if self._pos < _TOKEN_HEADER_STRUCT.size:
                    continue
                task_id, n_rows, off_nbytes, val_nbytes = _TOKEN_HEADER_STRUCT.unpack(self._hdr_buf)
                self._pos = 0
                if task_id == -1:
                    if off_nbytes == 0:
                        raise RuntimeError("Tokenize worker failed with an empty error message")
                    self._err_buf = bytearray(off_nbytes)
                    self._active_mv = memoryview(self._err_buf)
                    self._off_nbytes = off_nbytes
                    self._phase = "error"
                    continue
                if not (0 <= task_id < self._num_tasks) or n_rows < 0:
                    raise RuntimeError(f"Tokenize worker sent invalid header (task_id={task_id}, n_rows={n_rows})")
                if n_rows == 0:
                    if off_nbytes != 0 or val_nbytes != 0:
                        raise RuntimeError(
                            f"Tokenize worker sent non-zero buffers for empty task {task_id} "
                            f"(off={off_nbytes}, val={val_nbytes})"
                        )
                    results[task_id] = None
                    continue
                expected_off = (n_rows + 1) * 4
                if off_nbytes != expected_off or val_nbytes % self._item_nbytes != 0:
                    raise RuntimeError(
                        f"Tokenize worker sent malformed buffer sizes for task {task_id} "
                        f"(off={off_nbytes}, expected={expected_off}, val={val_nbytes})"
                    )
                self._task_id = task_id
                self._n_rows = n_rows
                self._off_nbytes = off_nbytes
                self._val_nbytes = val_nbytes
                self._off_buf = bytearray(off_nbytes)
                self._val_buf = bytearray(val_nbytes) if val_nbytes else None
                self._active_mv = memoryview(self._off_buf)
                self._phase = "offsets"
            elif self._phase == "offsets":
                n = self._fio.readinto(self._active_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    raise RuntimeError(
                        f"Tokenize worker pipe closed mid-offsets for task {self._task_id} "
                        f"({self._pos}/{self._off_nbytes} bytes)"
                    )
                self._pos += n
                if self._pos < self._off_nbytes:
                    continue
                self._active_mv.release()
                self._active_mv = None
                self._pos = 0
                if self._val_nbytes:
                    self._active_mv = memoryview(self._val_buf)
                    self._phase = "values"
                else:
                    off_arr = pa.Array.from_buffers(pa.int32(), self._n_rows + 1, [None, pa.py_buffer(self._off_buf)])
                    val_arr = pa.array([], type=self._value_type)
                    results[self._task_id] = pa.ListArray.from_arrays(off_arr, val_arr)
                    self._off_buf = None
                    self._phase = "header"
            elif self._phase == "values":
                n = self._fio.readinto(self._active_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    raise RuntimeError(
                        f"Tokenize worker pipe closed mid-values for task {self._task_id} "
                        f"({self._pos}/{self._val_nbytes} bytes)"
                    )
                self._pos += n
                if self._pos < self._val_nbytes:
                    continue
                self._active_mv.release()
                self._active_mv = None
                self._pos = 0
                off_arr = pa.Array.from_buffers(pa.int32(), self._n_rows + 1, [None, pa.py_buffer(self._off_buf)])
                val_arr = pa.Array.from_buffers(
                    self._value_type, self._val_nbytes // self._item_nbytes, [None, pa.py_buffer(self._val_buf)]
                )
                results[self._task_id] = pa.ListArray.from_arrays(off_arr, val_arr)
                self._off_buf = None
                self._val_buf = None
                self._phase = "header"
            else:
                n = self._fio.readinto(self._active_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    msg = bytes(self._err_buf[: self._pos]).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Tokenize worker failed: {msg}")
                self._pos += n
                if self._pos == self._off_nbytes:
                    msg = bytes(self._err_buf).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Tokenize worker failed: {msg}")

    def close(self) -> None:
        """Release active buffer views and close the wrapper (caller owns the underlying fd)."""
        if self._active_mv is not None:
            self._active_mv.release()
            self._active_mv = None
        self._hdr_mv.release()
        self._fio.close()


def _drain_token_pipes(fds: list[int], num_tasks: int, value_type: pa.DataType) -> list[pa.Array | None]:
    """Concurrently drain ``fds`` via ``selectors.DefaultSelector`` into exact ``0 .. num_tasks - 1`` order."""
    results: list[Any] = [_MISSING_TASK] * num_tasks
    readers: dict[int, _TokenPipeReader] = {}
    selector = selectors.DefaultSelector()
    try:
        for fd in fds:
            reader = _TokenPipeReader(fd, num_tasks, value_type)
            readers[fd] = reader
            selector.register(fd, selectors.EVENT_READ, reader)
        while selector.get_map():
            for key, _ in selector.select():
                reader = key.data
                if reader.drain(results):
                    selector.unregister(key.fileobj)
                    reader.close()
                    readers.pop(reader.fd, None)
    finally:
        selector.close()
        for reader in readers.values():
            reader.close()
    if any(item is _MISSING_TASK for item in results):
        missing = sum(1 for item in results if item is _MISSING_TASK)
        raise RuntimeError(f"Tokenize worker pool finished with {missing}/{num_tasks} missing task(s)")
    return results


def _reap_workers(pids: list[int], *, terminate: bool) -> list[tuple[int, int]]:
    """Wait for every forked worker pid, terminating stragglers first on abort; returns non-zero ``(pid, status)``."""
    if terminate:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(pid, signal.SIGTERM)
    failures: list[tuple[int, int]] = []
    for pid in pids:
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            continue
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
            failures.append((pid, status))
    return failures


def _assemble_tokenized_table(
    task_results: list[pa.Array | None],
    list_id_type: pa.DataType,
    *,
    include_attention_mask: bool,
) -> pa.Table:
    """Assemble ordered per-task ``input_ids`` arrays (and shared-buffer ``attention_mask``) into a ``pa.Table``."""
    id_chunks = [chunk for chunk in task_results if chunk is not None]
    ids_col = pa.chunked_array(id_chunks, type=list_id_type) if id_chunks else pa.array([], type=list_id_type)
    if not include_attention_mask:
        return pa.table({"input_ids": ids_col})
    mask_list_type = pa.list_(pa.int8())
    mask_chunks = _build_static_attention_masks(id_chunks)
    mask_col = pa.chunked_array(mask_chunks, type=mask_list_type) if mask_chunks else pa.array([], type=mask_list_type)
    return pa.table({"input_ids": ids_col, "attention_mask": mask_col})


def _tokenize_forked(
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    num_proc: int,
    *,
    shared_tok: Tokenizer,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    list_id_type: pa.DataType,
    include_attention_mask: bool,
) -> pa.Table:
    """Tokenize via copy-on-write forked workers pulling LPT byte-balanced ranges off a shared task pipe."""
    original_len = len(indices) if indices is not None else len(raw_col)
    target_workers = max(1, min(num_proc, original_len // _MIN_ROWS_PER_WORKER))
    num_tasks = min(original_len, target_workers * _FORK_TASKS_PER_WORKER, _MAX_TASK_PIPE_ITEMS)
    weighted_ranges = _partition_by_byte_length_with_weights(raw_col, indices, num_tasks)
    if len(weighted_ranges) <= 1:
        start, end = (weighted_ranges[0][0], weighted_ranges[0][1]) if weighted_ranges else (0, 0)
        return _tokenize_slice(
            raw_col,
            indices,
            start,
            end,
            shared_tok=shared_tok,
            eos_id=eos_id,
            add_eos=add_eos,
            truncate=truncate,
            cap=cap,
            list_id_type=list_id_type,
            include_attention_mask=include_attention_mask,
        )

    ranges = [(start, end) for start, end, _ in weighted_ranges]
    task_order = _lpt_task_order(weighted_ranges)
    task_payload = struct.pack(f"<{len(task_order)}i", *task_order)
    num_workers = min(target_workers, len(ranges))

    task_r, task_w = os.pipe()
    pids: list[int] = []
    res_fds: list[int] = []
    aborted = False
    worker_failures: list[tuple[int, int]] = []
    try:
        _write_all(task_w, task_payload)
        os.close(task_w)
        task_w = -1

        # Block SIGTERM across os.fork() so children never invoke a parent SIGTERM handler during Python atfork hooks.
        prev_sigmask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if hasattr(signal, "pthread_sigmask") else None
        )
        try:
            for _ in range(num_workers):
                res_r, res_w = os.pipe()
                try:
                    pid = os.fork()
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.close(res_r)
                    with contextlib.suppress(OSError):
                        os.close(res_w)
                    raise
                if pid == 0:
                    try:
                        with contextlib.suppress(ValueError):
                            signal.signal(signal.SIGTERM, signal.SIG_DFL)
                            signal.signal(signal.SIGINT, signal.SIG_DFL)
                        if hasattr(signal, "pthread_sigmask"):
                            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
                        os.close(res_r)
                        for fd in res_fds:
                            with contextlib.suppress(OSError):
                                os.close(fd)
                        _run_tokenize_worker(
                            task_r,
                            res_w,
                            ranges,
                            raw_col,
                            indices,
                            shared_tok=shared_tok,
                            eos_id=eos_id,
                            add_eos=add_eos,
                            truncate=truncate,
                            cap=cap,
                            list_id_type=list_id_type,
                        )
                    finally:
                        os._exit(1)
                os.close(res_w)
                pids.append(pid)
                res_fds.append(res_r)
        finally:
            if prev_sigmask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)

        os.close(task_r)
        task_r = -1

        task_results = _drain_token_pipes(res_fds, len(ranges), list_id_type.value_type)
    except BaseException:
        aborted = True
        raise
    finally:
        if task_w >= 0:
            with contextlib.suppress(OSError):
                os.close(task_w)
        if task_r >= 0:
            with contextlib.suppress(OSError):
                os.close(task_r)
        for fd in res_fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        worker_failures = _reap_workers(pids, terminate=aborted)

    if worker_failures:
        pid, status = worker_failures[0]
        raise RuntimeError(f"Tokenize worker pid {pid} exited abnormally (wait status {status})")
    return _assemble_tokenized_table(task_results, list_id_type, include_attention_mask=include_attention_mask)


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    include_attention_mask: bool = True,
) -> Dataset:
    """Tokenize a raw-text split across forked COW workers (Linux) or threads sharing one Rust backend."""
    original_len = len(dataset)
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = max(0, config.max_length - 1 if add_eos else config.max_length)
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
    use_int32 = len(tokenizer) <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
    list_id_type = pa.list_(pa.int32() if use_int32 else pa.int64())
    num_proc = resolve_map_num_proc(config.num_proc)
    use_fork = (
        sys.platform.startswith("linux")
        and hasattr(os, "fork")
        and num_proc > 1
        and original_len >= _MIN_ROWS_PER_WORKER * 2
    )
    # Match Rust tokenizers' exact Rayon check on the threaded fallback to avoid nested ThreadPool + Rayon pools.
    env_parallel = os.environ.get("TOKENIZERS_PARALLELISM")
    rayon_enabled = env_parallel is None or env_parallel.strip().lower() not in _FALSY_PARALLELISM_ENV
    num_workers = 1 if rayon_enabled else max(1, min(num_proc, max(1, original_len // _MIN_ROWS_PER_WORKER)))
    num_tasks = 1 if num_workers == 1 else min(original_len, num_workers * _TASKS_PER_WORKER)

    def _run() -> Dataset:
        shared_tok, backend_json = _build_shared_tokenizer(tokenizer.backend_tokenizer, split_special_tokens)
        raw_col = dataset.data.column(config.text_field)
        indices = dataset._indices.column(0) if dataset._indices is not None else None
        slice_kwargs = {
            "shared_tok": shared_tok,
            "eos_id": eos_id,
            "add_eos": add_eos,
            "truncate": truncate,
            "cap": cap,
            "list_id_type": list_id_type,
            "include_attention_mask": include_attention_mask,
        }
        if use_fork:
            table = _tokenize_forked(raw_col, indices, num_proc, **slice_kwargs)
        else:
            ranges = _partition_by_byte_length(raw_col, indices, num_tasks)
            if num_workers == 1 or len(ranges) == 1:
                tables = [_tokenize_slice(raw_col, indices, start, end, **slice_kwargs) for start, end in ranges]
            else:
                with ThreadPoolExecutor(max_workers=min(num_workers, len(ranges))) as pool:
                    futures = [
                        pool.submit(_tokenize_slice, raw_col, indices, start, end, **slice_kwargs)
                        for start, end in ranges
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
