"""Dataset loading from S3, the Hub or local disk into the train/test ``DatasetDict`` a trainer reads."""

import array
import contextlib
import hashlib
import mmap
import os
import pickle
import signal
import struct
import sys
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, NamedSplit, concatenate_datasets, load_dataset, load_from_disk
from datasets.table import InMemoryTable

try:
    import xxhash
except ImportError:
    xxhash = None

from halo.data.deferred_imports import defer_data_exports
from halo.data.pipeline.coordinated_map import datasets_cache_dir, run_load_rank_first
from halo.data.pipeline.map_cache_key import stamp_cache_key
from halo.data.preprocessed.metadata import is_preprocessed_dataset, load_preprocessed_metadata
from halo.data.preprocessed.native_text_engine import (
    ensure_pq_unpack_lib_async,
    is_compiler_available,
    peek_pq_unpack_lib,
    unpack_parquet_plain_pages_native,
    unpack_single_parquet_plain_page_native,
)
from halo.data.preprocessed.shard_index import SHARD_INDEX_FILE
from halo.data.render_columns import (
    drop_empty_conversation_rows,
    reject_missing_render_column,
    render_column_checks_across_ranks,
    resolve_declared_render_columns,
)
from halo.data.sources.corpus import build_corpus, placeholder_test_split, resolve_dataset_ratios, subset_dataset_dict
from halo.data.sources.paths import (
    DATA_FILE_BUILDERS,
    METADATA_FILE,
    TRAIN_TEST_SPLITS,
    data_file_builder,
    eval_split_name,
    hub_repo_id,
    parse_dataset_source,
    parse_hub_spec,
    reject_ambiguous_hub_source,
    reject_partial_splits,
    s3_object_key,
)
from halo.data.sources.replica_identity import reject_divergent_replicas
from halo.hardware import available_cpu_count, available_host_ram_bytes
from halo.log import info_logger
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import (
    agree_probe_across_ranks,
    barrier_on_exit,
    rank_consensus,
    reject_divergent_settings,
    store_join_recorded_failure,
)
from halo.runtime.filesystem import agree_input_probe_across_ranks, is_fs_load_rank, is_input_shared_filesystem
from halo.runtime.ranks import get_node_rank, is_global_main_process, is_multi_rank_run

if TYPE_CHECKING:
    from halo.data.sources.sharded_dataset import ShardedDatasetLoader

# INFO: this module's lines are the run's only record of what data actually loaded.
logger = info_logger(__name__)

# Fixed so every rank and every re-run cuts the same train/test split, whatever the caller's data seed.
_TRAIN_TEST_SPLIT_SEED = 42

_DEFAULT_DATA_SEED = 42

# Separates the ``conversation`` fallback from a declared column, the only one worth failing on.
_UNDECLARED = object()

# Direct in-memory Parquet load limits: avoids HF's arrow-conversion rewrite and xxhash scan when RAM allows.
_MAX_DIRECT_PARQUET_BYTES = 2 << 30
_DIRECT_PARQUET_RAM_HEADROOM = 6
# Single-row-group Parquet columns >= 8 MiB compressed decode their independent DataPages across CPU cores.
_MIN_PARALLEL_PARQUET_COL_BYTES = 8 << 20
_MIN_PARALLEL_PARQUET_PAGES = 4
_PARQUET_LEASE_BYTES = 64 << 20
_PARQUET_LEASE_PAGES = 64
_PARQUET_INT32_MAX = (1 << 31) - 1
_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_CGROUP_UNLIMITED_BYTES = 1 << 60
_PARQUET_CODEC_MAP: dict[str, str | None] = {
    "SNAPPY": "snappy",
    "ZSTD": "zstd",
    "GZIP": "gzip",
    "UNCOMPRESSED": None,
}
_UNPACK_U32 = struct.Struct("<I").unpack_from
# Linux COW-forked 2-pass contiguous MAP_SHARED Parquet decoder (bypasses GIL serialization during unpack).
_ALLOW_FORKED_PARQUET_LOAD = sys.platform.startswith("linux")
_MAX_FORKED_PARQUET_WORKERS = 12
_FORK_PQ_DICT_SLACK_BYTES = 16 << 20
_FORK_PQ_P1_STRUCT = struct.Struct("<iq")
_FORK_PQ_P2_STRUCT = struct.Struct("<iq")
_FORK_PQ_DONE_STRUCT = struct.Struct("<i")
_FORK_PQ_COORD_STRUCT = struct.Struct("<iq32s")
# Preserves test monkeypatching of ``pq.read_table`` while skipping ``pyarrow.dataset`` lazy import in production.
_DEFAULT_PQ_READ_TABLE = pq.read_table

_resolve_deferred = defer_data_exports(
    globals(),
    {
        "load_dataset_from_s3_uri": "halo.data.sources.s3_dataset_store",
        "share_control_files": "halo.data.sources.s3_dataset_store",
        "ShardedDatasetLoader": "halo.data.sources.sharded_dataset",
    },
)

load_dataset_from_s3_uri: Any
share_control_files: Any


def __getattr__(name: str) -> Any:
    return _resolve_deferred(name)


def _load_dataset_from_s3_uri() -> Any:
    try:
        return load_dataset_from_s3_uri
    except NameError:
        return __getattr__("load_dataset_from_s3_uri")


def _share_control_files() -> Any:
    try:
        return share_control_files
    except NameError:
        return __getattr__("share_control_files")


def _sharded_dataset_loader() -> Any:
    try:
        return ShardedDatasetLoader
    except NameError:
        return __getattr__("ShardedDatasetLoader")


def _read_parquet_table_fast(path: str, *, columns: list[str] | None = None) -> pa.Table:
    """Read a single local Parquet file directly via ``ParquetFile`` to avoid ``pq.read_table``'s dataset import."""
    if pq.read_table is not _DEFAULT_PQ_READ_TABLE:
        return pq.read_table(path, columns=columns, use_threads=True, memory_map=True)
    return pq.ParquetFile(path, memory_map=True).read(columns=columns, use_threads=True)


def _clamp_pyarrow_threads() -> None:
    """Keep PyArrow's CPU and IO pools within this process's usable CPUs so pinned runs do not oversubscribe."""
    cpus = max(1, available_cpu_count())
    if pa.cpu_count() > cpus:
        pa.set_cpu_count(cpus)
    if pa.io_thread_count() > cpus:
        pa.set_io_thread_count(cpus)


def _read_cgroup_int(path: str) -> int | None:
    try:
        with open(path) as fh:
            raw = fh.read().strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return None if value < 0 or value >= _CGROUP_UNLIMITED_BYTES else value


def cgroup_available_ram_bytes() -> int | None:
    """Tightest remaining memory headroom across cgroup v2 and v1 memory ancestors, or ``None`` if unconstrained."""
    try:
        with open(_PROC_SELF_CGROUP) as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None
    headrooms: list[int] = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, rel_path = fields
        if controllers and "memory" not in controllers.split(","):
            continue
        is_v2 = not controllers
        mount = _CGROUP_ROOT if is_v2 else os.path.join(_CGROUP_ROOT, "memory")
        segs = [seg for seg in rel_path.split("/") if seg]
        for depth in range(len(segs) + 1):
            directory = os.path.join(mount, *segs[:depth])
            if is_v2:
                limit = _read_cgroup_int(os.path.join(directory, "memory.max"))
                used = _read_cgroup_int(os.path.join(directory, "memory.current"))
            else:
                limit = _read_cgroup_int(os.path.join(directory, "memory.limit_in_bytes"))
                used = _read_cgroup_int(os.path.join(directory, "memory.usage_in_bytes"))
            if limit is not None and used is not None:
                headrooms.append(max(0, limit - used))
    return min(headrooms) if headrooms else None


def effective_available_ram_bytes(host_avail: int | None) -> int | None:
    """Minimum of host ``MemAvailable`` and the tightest container cgroup memory headroom."""
    cgroup_avail = cgroup_available_ram_bytes()
    if host_avail is None:
        return cgroup_avail
    if cgroup_avail is None:
        return host_avail
    return min(host_avail, cgroup_avail)


def _parquet_uncompressed_bytes(path: str) -> int | None:
    """Exact uncompressed byte size from the Parquet footer metadata, or ``None`` if unreadable."""
    try:
        metadata = pq.ParquetFile(path).metadata
        return sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
    except (OSError, ValueError, pa.ArrowException):
        return None


def _parquet_content_fingerprint_from_mm(mm: mmap.mmap) -> str:
    """GIL-free 128-bit content fingerprint over an already-mapped file buffer."""
    if xxhash is not None:
        return xxhash.xxh3_128(mm).hexdigest()
    return hashlib.sha256(mm).hexdigest()[:32]


def _parquet_content_fingerprint(path: str) -> str:
    """Path- and mtime-independent 128-bit full-file content fingerprint over the bounded Parquet file."""
    if xxhash is not None:
        with contextlib.suppress(OSError, ValueError):
            if os.path.getsize(path) == 0:
                return xxhash.xxh3_128(b"").hexdigest()
            with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return xxhash.xxh3_128(mm).hexdigest()
    with open(path, "rb") as fh:
        if xxhash is not None:
            return hashlib.file_digest(fh, xxhash.xxh3_128).hexdigest()
        return hashlib.file_digest(fh, "sha256").hexdigest()[:32]


def _read_thrift_varint(mv: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        byte = mv[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7


def _zigzag_decode(val: int) -> int:
    return (val >> 1) ^ -(val & 1)


def _skip_thrift_field(mv: memoryview, pos: int, ftype: int) -> int:
    if ftype in (1, 2):
        return pos
    if ftype == 3:
        return pos + 1
    if ftype in (4, 5, 6):
        _, pos = _read_thrift_varint(mv, pos)
        return pos
    if ftype == 7:
        return pos + 8
    if ftype == 8:
        length, pos = _read_thrift_varint(mv, pos)
        return pos + length
    if ftype in (9, 10):
        header = mv[pos]
        pos += 1
        size = (header >> 4) & 0xF
        elem_type = header & 0xF
        if size == 15:
            size, pos = _read_thrift_varint(mv, pos)
        for _ in range(size):
            pos = _skip_thrift_field(mv, pos, elem_type)
        return pos
    if ftype == 11:
        size, pos = _read_thrift_varint(mv, pos)
        if size > 0:
            kv = mv[pos]
            pos += 1
            kt, vt = (kv >> 4) & 0xF, kv & 0xF
            for _ in range(size):
                pos = _skip_thrift_field(mv, pos, kt)
                pos = _skip_thrift_field(mv, pos, vt)
        return pos
    if ftype == 12:
        last_id = 0
        while True:
            header = mv[pos]
            pos += 1
            if header == 0:
                return pos
            delta = (header >> 4) & 0xF
            t = header & 0xF
            if delta == 0:
                fid_zz, pos = _read_thrift_varint(mv, pos)
                last_id = _zigzag_decode(fid_zz)
            else:
                last_id += delta
            pos = _skip_thrift_field(mv, pos, t)
    raise ValueError(f"Unsupported Thrift compact field type: {ftype}")


def _read_parquet_data_page_header(mv: memoryview, pos: int) -> tuple[tuple[int | None, ...], int]:
    last_id = 0
    num_values = enc = def_enc = rep_enc = None
    while True:
        header = mv[pos]
        pos += 1
        if header == 0:
            return (num_values, enc, def_enc, rep_enc), pos
        delta = (header >> 4) & 0xF
        t = header & 0xF
        if delta == 0:
            fid_zz, pos = _read_thrift_varint(mv, pos)
            last_id = _zigzag_decode(fid_zz)
        else:
            last_id += delta
        if last_id in (1, 2, 3, 4) and t == 5:
            raw_v, pos = _read_thrift_varint(mv, pos)
            val = _zigzag_decode(raw_v)
            if last_id == 1:
                num_values = val
            elif last_id == 2:
                enc = val
            elif last_id == 3:
                def_enc = val
            elif last_id == 4:
                rep_enc = val
        else:
            pos = _skip_thrift_field(mv, pos, t)


def _read_parquet_dict_page_header(mv: memoryview, pos: int) -> tuple[tuple[int | None, int | None], int]:
    last_id = 0
    num_values = enc = None
    while True:
        header = mv[pos]
        pos += 1
        if header == 0:
            return (num_values, enc), pos
        delta = (header >> 4) & 0xF
        t = header & 0xF
        if delta == 0:
            fid_zz, pos = _read_thrift_varint(mv, pos)
            last_id = _zigzag_decode(fid_zz)
        else:
            last_id += delta
        if last_id in (1, 2) and t == 5:
            raw_v, pos = _read_thrift_varint(mv, pos)
            val = _zigzag_decode(raw_v)
            if last_id == 1:
                num_values = val
            elif last_id == 2:
                enc = val
        else:
            pos = _skip_thrift_field(mv, pos, t)


def _read_parquet_page_header(mv: memoryview, pos: int) -> tuple[tuple[object, ...], int]:
    last_id = 0
    ptype = uncomp = comp = None
    dph = None
    dict_hdr = None
    while True:
        header = mv[pos]
        pos += 1
        if header == 0:
            return (ptype, uncomp, comp, dph, dict_hdr), pos
        delta = (header >> 4) & 0xF
        t = header & 0xF
        if delta == 0:
            fid_zz, pos = _read_thrift_varint(mv, pos)
            last_id = _zigzag_decode(fid_zz)
        else:
            last_id += delta
        if last_id in (1, 2, 3) and t == 5:
            raw_v, pos = _read_thrift_varint(mv, pos)
            val = _zigzag_decode(raw_v)
            if last_id == 1:
                ptype = val
            elif last_id == 2:
                uncomp = val
            elif last_id == 3:
                comp = val
        elif last_id == 5 and t == 12:
            dph, pos = _read_parquet_data_page_header(mv, pos)
        elif last_id == 7 and t == 12:
            dict_hdr, pos = _read_parquet_dict_page_header(mv, pos)
        else:
            pos = _skip_thrift_field(mv, pos, t)


def _decode_rle_bitpacked_hybrid(mv: memoryview, pos: int, end: int, bit_width: int, count: int) -> np.ndarray | None:
    """Decode Parquet RLE/bit-packed hybrid integer indices; returns ``None`` on malformed input."""
    out = np.empty(count, dtype=np.int32)
    if bit_width == 0:
        out.fill(0)
        return out
    if bit_width < 0 or bit_width > 32:
        return None
    idx = 0
    mask = (1 << bit_width) - 1
    byte_width = (bit_width + 7) // 8
    while idx < count and pos < end:
        hdr, pos = _read_thrift_varint(mv, pos)
        if hdr & 1:
            n_vals = (hdr >> 1) * 8
            n_bytes = (n_vals * bit_width + 7) // 8
            if pos + n_bytes > end:
                return None
            take = min(n_vals, count - idx)
            chunk_int = int.from_bytes(mv[pos : pos + n_bytes], "little")
            pos += n_bytes
            for k in range(take):
                out[idx + k] = (chunk_int >> (k * bit_width)) & mask
            idx += take
        else:
            run_len = hdr >> 1
            if pos + byte_width > end:
                return None
            val = int.from_bytes(mv[pos : pos + byte_width], "little")
            pos += byte_width
            take = min(run_len, count - idx)
            out[idx : idx + take] = val
            idx += take
    return out if idx == count else None


def _scan_parquet_column_pages(
    mv: memoryview,
    start: int,
    end: int,
    expected_rows: int,
) -> list[tuple[tuple[object, ...], int, int]] | None:
    """Scan Thrift v1 page headers for a non-null string column chunk; returns ``None`` on any unsupported page."""
    if start < 0 or end > len(mv) or start >= end:
        return None
    pos = start
    pages: list[tuple[tuple[object, ...], int, int]] = []
    seen_dict = False
    total_rows = 0
    try:
        while pos < end:
            hdr, pos = _read_parquet_page_header(mv, pos)
            ptype, uncomp, comp, dph, dict_hdr = hdr
            if not isinstance(uncomp, int) or not isinstance(comp, int) or uncomp < 0 or comp < 0 or pos + comp > end:
                return None
            if ptype == 2:
                if seen_dict or dict_hdr is None:
                    return None
                d_vals, d_enc = dict_hdr
                if not isinstance(d_vals, int) or d_vals < 0 or d_enc not in (0, 2):
                    return None
                seen_dict = True
            elif ptype == 0:
                if dph is None:
                    return None
                n_vals, enc, def_enc, rep_enc = dph
                if not isinstance(n_vals, int) or n_vals < 0 or enc not in (0, 2, 8) or def_enc != 3 or rep_enc != 3:
                    return None
                if enc in (2, 8) and not seen_dict:
                    return None
                total_rows += n_vals
            else:
                return None
            pages.append((hdr, pos, pos + comp))
            pos += comp
    except (IndexError, ValueError):
        return None
    if pos != end or total_rows != expected_rows or len(pages) < _MIN_PARALLEL_PARQUET_PAGES:
        return None
    return pages


def _verify_all_def_levels_present(mv: memoryview, start: int, end: int, n_vals: int) -> bool:
    """Confirm every RLE/bit-packed definition level equals 1 (no nulls) in O(1) for the common single-run page."""
    if n_vals == 0:
        return True
    if start >= end:
        return False
    hdr, pos = _read_thrift_varint(mv, start)
    # Standard non-null page encodes a single RLE run (even header) of >= n_vals ones.
    if (hdr & 1) == 0 and (hdr >> 1) >= n_vals and pos < end and mv[pos] == 1:
        return True
    defs = _decode_rle_bitpacked_hybrid(mv, start, end, 1, n_vals)
    return defs is not None and bool(np.all(defs == 1))


def _unpack_string_column_pages(
    pages: list[tuple[tuple[object, ...], int, int]],
    raw_pages: list[pa.Buffer],
    *,
    is_large: bool,
    has_def_levels: bool,
    max_output_bytes: int | None = None,
) -> pa.ChunkedArray | None:
    """Assemble decompressed Parquet string pages into contiguous Arrow string array chunk(s); ``None`` on mismatch."""
    dict_strs: list[pa.Buffer] | None = None
    off_typecode = "q" if is_large else "i"
    arrow_type = pa.large_string() if is_large else pa.string()
    chunks: list[pa.Array] = []
    offs = array.array(off_typecode, [0])
    offs_append = offs.append
    # pa.Buffer slices are non-GC-tracked (unlike memoryview slices), avoiding 100+ GC cycles on 100k-row columns.
    parts: list[pa.Buffer] = []
    parts_append = parts.append
    cur = 0
    chunk_rows = 0
    output_bytes = offs.itemsize

    def _flush() -> None:
        nonlocal offs, offs_append, parts, parts_append, cur, chunk_rows
        if chunk_rows == 0:
            return
        data = b"".join(parts)
        chunks.append(pa.Array.from_buffers(arrow_type, chunk_rows, [None, pa.py_buffer(offs), pa.py_buffer(data)]))
        offs = array.array(off_typecode, [0])
        offs_append = offs.append
        parts = []
        parts_append = parts.append
        cur = 0
        chunk_rows = 0

    for (hdr, _, _), raw in zip(pages, raw_pages, strict=True):
        ptype, uncomp, _, dph, dict_hdr = hdr
        if len(raw) != uncomp:
            return None
        raw_slice = raw.slice
        if ptype == 2:
            dn = dict_hdr[0]
            dp = 0
            dict_strs = [None] * dn  # type: ignore[list-item]
            for i in range(dn):
                if dp + 4 > uncomp:
                    return None
                length = _UNPACK_U32(raw, dp)[0]
                dp += 4
                if dp + length > uncomp:
                    return None
                dict_strs[i] = raw_slice(dp, length)
                dp += length
            if dp != uncomp:
                return None
            continue

        n_vals, enc, _, _ = dph
        if has_def_levels:
            if uncomp < 4:
                return None
            def_len = _UNPACK_U32(raw, 0)[0]
            pos = 4 + def_len
            if pos > uncomp:
                return None
            rmv = memoryview(raw)
            try:
                if not _verify_all_def_levels_present(rmv, 4, pos, n_vals):
                    return None
            finally:
                rmv.release()
        else:
            pos = 0

        if n_vals == 0:
            if pos != uncomp:
                return None
            continue

        if enc == 0:
            for _ in range(n_vals):
                if pos + 4 > uncomp:
                    return None
                length = _UNPACK_U32(raw, pos)[0]
                pos += 4
                if pos + length > uncomp:
                    return None
                if not is_large and cur + length > _PARQUET_INT32_MAX:
                    _flush()
                parts_append(raw_slice(pos, length))
                pos += length
                cur += length
                offs_append(cur)
                chunk_rows += 1
            if pos != uncomp:
                return None
        else:
            if dict_strs is None or pos >= uncomp:
                return None
            rmv = memoryview(raw)
            try:
                bit_width = rmv[pos]
                pos += 1
                indices = _decode_rle_bitpacked_hybrid(rmv, pos, uncomp, bit_width, n_vals)
            finally:
                rmv.release()
            if indices is None:
                return None
            dict_len = len(dict_strs)
            for idx in indices.tolist():
                if idx < 0 or idx >= dict_len:
                    return None
                val = dict_strs[idx]
                length = len(val)
                if max_output_bytes is not None:
                    output_bytes += length + offs.itemsize
                    if output_bytes > max_output_bytes:
                        return None
                if not is_large and cur + length > _PARQUET_INT32_MAX:
                    _flush()
                parts_append(val)
                cur += length
                offs_append(cur)
                chunk_rows += 1

    _flush()
    return pa.chunked_array(chunks, type=arrow_type) if chunks else pa.chunked_array([], type=arrow_type)


def _unpack_string_column_pages_native(
    pages: list[tuple[tuple[object, ...], int, int]],
    raw_pages: list[pa.Buffer],
    *,
    is_large: bool,
    has_def_levels: bool,
    num_rows: int,
    num_threads: int,
) -> pa.ChunkedArray | None:
    """Fast 16-thread C99 unpack for a column with optional dict prefix + PLAIN pages; returns ``None`` if ineligible."""
    has_dict = bool(pages) and pages[0][0][0] == 2
    plain_start = 1 if has_dict else 0
    while plain_start < len(pages) and pages[plain_start][0][0] == 0 and pages[plain_start][0][3][1] != 0:
        plain_start += 1
    plain_pages = pages[plain_start:]
    if len(plain_pages) < _MIN_PARALLEL_PARQUET_PAGES or any(h[0] != 0 or h[3][1] != 0 for h, _, _ in plain_pages):
        return None

    off_dtype = np.int64 if is_large else np.int32
    arrow_type = pa.large_string() if is_large else pa.string()
    d_rows = 0
    d_bytes = 0
    d_arr: pa.Array | None = None
    d_offs: np.ndarray | None = None
    if plain_start > 0:
        dict_chunked = _unpack_string_column_pages(
            pages[:plain_start], raw_pages[:plain_start], is_large=is_large, has_def_levels=has_def_levels
        )
        if dict_chunked is None:
            return None
        d_arr = dict_chunked.combine_chunks()
        d_rows = len(d_arr)
        d_offs = np.frombuffer(d_arr.buffers()[1], dtype=off_dtype)
        d_bytes = int(d_offs[d_rows])

    raw_plain = raw_pages[plain_start:]
    total_plain_uncomp = sum(int(h[1]) for h, _, _ in plain_pages)
    if any(len(buf) != int(h[1]) for (h, _, _), buf in zip(plain_pages, raw_plain, strict=True)):
        return None
    if not is_large and d_bytes + total_plain_uncomp > _PARQUET_INT32_MAX:
        return None
    if d_rows + sum(int(h[3][0]) for h, _, _ in plain_pages) != num_rows:
        return None

    out_data = np.empty(max(1, d_bytes + total_plain_uncomp), dtype=np.uint8)
    out_offs = np.empty(num_rows + 1, dtype=off_dtype)
    if d_arr is not None and d_offs is not None:
        out_offs[: d_rows + 1] = d_offs[: d_rows + 1]
        if d_bytes > 0:
            out_data[:d_bytes] = np.frombuffer(d_arr.buffers()[2], dtype=np.uint8)[:d_bytes]
    else:
        out_offs[0] = 0

    written = unpack_parquet_plain_pages_native(
        raw_plain,
        [int(h[3][0]) for h, _, _ in plain_pages],
        has_def_levels=has_def_levels,
        is_large=is_large,
        init_row=d_rows,
        init_byte=d_bytes,
        out_data=out_data,
        out_offs=out_offs,
        num_threads=num_threads,
    )
    if written is None:
        return None
    arr = pa.Array.from_buffers(
        arrow_type,
        num_rows,
        [None, pa.py_buffer(out_offs), pa.py_buffer(out_data[:written])],
    )
    return pa.chunked_array([arr], type=arrow_type)


_INLINE_UNPACK_MIN_COL_BYTES = 16 << 20


def _projected_parquet_column(
    path: str, column_name: str
) -> tuple[pq.ColumnChunkMetaData, str | None, bool, bool, int, list[str]] | None:
    """Admit a flat, non-null Parquet string column and return its decode metadata."""
    try:
        pf = pq.ParquetFile(path)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows <= 0:
            return None
        rg = meta.row_group(0)
        arrow_schema = pf.schema_arrow
        pq_schema = pf.schema
        if len(arrow_schema) != rg.num_columns or len(pq_schema) != rg.num_columns:
            return None
        col_idx = arrow_schema.get_field_index(column_name)
        if col_idx < 0:
            return None
        field = arrow_schema.field(col_idx)
        col_meta = rg.column(col_idx)
        pq_col = pq_schema.column(col_idx)
        is_str = pa.types.is_string(field.type)
        is_large = pa.types.is_large_string(field.type)
        if not (is_str or is_large):
            return None
        codec_key = col_meta.compression
        if codec_key not in _PARQUET_CODEC_MAP:
            return None
        codec_name = _PARQUET_CODEC_MAP[codec_key]
        if codec_name is not None and not pa.Codec.is_available(codec_name):
            return None
        if pq_col.max_repetition_level != 0 or pq_col.max_definition_level not in (0, 1):
            return None
        has_def = pq_col.max_definition_level == 1
        if has_def and not (
            col_meta.statistics is not None
            and col_meta.statistics.has_null_count
            and col_meta.statistics.null_count == 0
        ):
            return None
    except (OSError, ValueError, pa.ArrowException):
        return None

    return col_meta, codec_name, is_large, has_def, meta.num_rows, list(arrow_schema.names)


def _scan_projected_parquet_pages(
    mv: memoryview, col_meta: pq.ColumnChunkMetaData, num_rows: int
) -> tuple[list[tuple[tuple[object, ...], int, int]], int] | None:
    start = col_meta.dictionary_page_offset if col_meta.has_dictionary_page else col_meta.data_page_offset
    end = start + col_meta.total_compressed_size
    pages = _scan_parquet_column_pages(mv, start, end, num_rows)
    if not pages:
        return None

    has_dict = pages[0][0][0] == 2
    plain_start = 1 if has_dict else 0
    while plain_start < len(pages) and pages[plain_start][0][0] == 0 and pages[plain_start][0][3][1] != 0:
        plain_start += 1
    plain_pages = pages[plain_start:]
    if any(h[0] != 0 or h[3][1] != 0 for h, _, _ in plain_pages):
        return None

    return pages, plain_start


def _decode_projected_page(source: memoryview, codec: pa.Codec | None, start: int, end: int, size: int) -> pa.Buffer:
    with source[start:end] as page:
        raw = pa.py_buffer(page.tobytes()) if codec is None else codec.decompress(pa.py_buffer(page), size)
    if len(raw) != size:
        raise ValueError("Parquet page size does not match its header")
    return raw


def decompress_single_parquet_column_pages(
    path: str,
    column_name: str,
    *,
    num_threads: int,
) -> tuple[list[pa.Buffer], list[int], bool, pa.Array | None, int, str, list[str]] | None:
    """Column-projected parallel PyArrow SIMD page decompression for one non-null PLAIN string column.

    Returns ``(raw_plain, plain_n_vals, has_def_levels, dict_arr, num_rows, fingerprint, schema_names)`` or ``None``
    on any unsupported Parquet layout or codec. Discarded columns are never read or decompressed.
    """
    cpus = max(1, num_threads)
    projection = _projected_parquet_column(path, column_name)
    if projection is None:
        return None
    col_meta, codec_name, is_large, has_def, num_rows, schema_names = projection

    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as file_mm:
        mv = memoryview(file_mm)
        try:
            scanned = _scan_projected_parquet_pages(mv, col_meta, num_rows)
            if scanned is None:
                return None
            pages, plain_start = scanned
            plain_pages = pages[plain_start:]
            tasks = [(idx, s, e, int(hdr[1])) for idx, (hdr, s, e) in enumerate(pages)]
            task_iter = iter(tasks)
            n_workers = min(cpus, len(tasks))

            def _decomp_worker() -> list[tuple[int, pa.Buffer]]:
                codec = pa.Codec(codec_name) if codec_name is not None else None
                out: list[tuple[int, pa.Buffer]] = []
                for pidx, start, end, size in task_iter:
                    out.append((pidx, _decode_projected_page(mv, codec, start, end, size)))
                return out

            with ThreadPoolExecutor(max_workers=cpus) as pool:
                fp_future = pool.submit(_parquet_content_fingerprint_from_mm, file_mm)
                futs = [pool.submit(_decomp_worker) for _ in range(n_workers)]
                buckets = [f.result() for f in futs]
                fingerprint = fp_future.result()
        except (OSError, ValueError, pa.ArrowException):
            return None
        finally:
            mv.release()

    raw_pages: list[pa.Buffer | None] = [None] * len(pages)
    for b in buckets:
        for pidx, buf in b:
            raw_pages[pidx] = buf
    if any(b is None for b in raw_pages):
        return None

    dict_arr: pa.Array | None = None
    dict_rows = 0
    if plain_start > 0:
        dict_chunked = _unpack_string_column_pages(
            pages[:plain_start],
            raw_pages[:plain_start],  # type: ignore[arg-type]
            is_large=is_large,
            has_def_levels=has_def,
        )
        if dict_chunked is None:
            return None
        dict_arr = dict_chunked.combine_chunks()
        dict_rows = len(dict_arr)

    raw_plain: list[pa.Buffer] = raw_pages[plain_start:]  # type: ignore[assignment]
    plain_n_vals = [int(h[3][0]) for h, _, _ in plain_pages]
    if dict_rows + sum(plain_n_vals) != num_rows:
        return None
    return raw_plain, plain_n_vals, has_def, dict_arr, num_rows, fingerprint, schema_names


class _DecodedPagePool:
    """Own ordered Arrow decode futures until the last intersecting BFD batch releases each page."""

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        decode: Callable[[int], pa.Buffer],
        sizes: list[int],
        readers: list[int],
        byte_budget: int,
        page_budget: int,
    ) -> None:
        self._pool = pool
        self._decode = decode
        self._sizes = sizes
        self._readers = readers
        self._byte_budget = byte_budget
        self._page_budget = page_budget
        self._pending: dict[int, Future[pa.Buffer]] = {}
        self._ready = threading.Condition()
        self._next = 0
        self._reserved = 0
        self._aborted = False
        self._submit_pages()

    def acquire(self, index: int) -> int | None:
        with self._ready:
            self._ready.wait_for(lambda: self._aborted or index in self._pending)
            if self._aborted:
                return None
            future = self._pending[index]
        try:
            return future.result().address
        except Exception:
            self.release(-1)
            return None

    def release(self, index: int) -> None:
        with self._ready:
            if index < 0:
                self._aborted = True
            elif not self._aborted:
                self._readers[index] -= 1
                if self._readers[index] != 0:
                    return
                del self._pending[index]
                self._reserved -= self._sizes[index]
                self._submit_pages()
            self._ready.notify_all()

    def _submit_pages(self) -> None:
        # Only admit in source order, including when a later batch releases its page first.
        while self._next < len(self._sizes) and len(self._pending) < self._page_budget:
            size = self._sizes[self._next]
            if self._reserved + size > self._byte_budget:
                break
            self._pending[self._next] = self._pool.submit(self._decode, self._next)
            self._next += 1
            self._reserved += size


@dataclass
class ProjectedParquetPageLeases:
    sizes: list[int]
    n_vals: list[int]
    has_def: bool
    dict_arr: pa.Array | None
    num_rows: int
    fingerprint: Future[str]
    schema_names: list[str]
    pages: _DecodedPagePool


@contextlib.contextmanager
def open_projected_parquet_page_leases(
    path: str, column_name: str, *, decode_workers: int, batch_rows: int
) -> Iterator[ProjectedParquetPageLeases | None]:
    """Keep Arrow page owners and their source mapping alive through the joined native bake."""
    projection = _projected_parquet_column(path, column_name)
    if projection is None:
        yield None
        return
    col_meta, codec_name, is_large, has_def, num_rows, schema_names = projection

    with contextlib.ExitStack() as stack:
        try:
            fh = stack.enter_context(open(path, "rb"))
            file_mm = stack.enter_context(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
            mv = stack.enter_context(memoryview(file_mm))
            scanned = _scan_projected_parquet_pages(mv, col_meta, num_rows)
            if scanned is None:
                raise ValueError("Unsupported leased Parquet layout")
            pages, plain_start = scanned

            decoder = threading.local()

            def decode(index: int) -> pa.Buffer:
                if not hasattr(decoder, "codec"):
                    decoder.codec = pa.Codec(codec_name) if codec_name is not None else None
                hdr, start, end = pages[index]
                return _decode_projected_page(mv, decoder.codec, start, end, hdr[1])

            pool = ThreadPoolExecutor(max_workers=decode_workers)
            stack.callback(pool.shutdown, cancel_futures=True)
            fingerprint = pool.submit(_parquet_content_fingerprint_from_mm, file_mm)
            dict_arr = None
            budget = _PARQUET_LEASE_BYTES
            if plain_start:
                # Dictionary expansion can be much larger than the compressed index pages.
                prefix = pages[:plain_start]
                prefix_bytes = sum(h[1] for h, _, _ in prefix)
                if prefix_bytes >= budget:
                    raise ValueError("Unsupported leased Parquet dictionary prefix")
                unpacked = _unpack_string_column_pages(
                    prefix,
                    list(pool.map(decode, range(plain_start))),
                    is_large=is_large,
                    has_def_levels=has_def,
                    max_output_bytes=budget - prefix_bytes,
                )
                if unpacked is None:
                    raise ValueError("Unsupported leased Parquet dictionary prefix")
                dict_arr = unpacked.chunk(0) if unpacked.num_chunks == 1 else unpacked.combine_chunks()
                del unpacked
                budget -= dict_arr.nbytes
            n_vals = [h[3][0] for h, _, _ in pages[plain_start:]]
            sizes = [h[1] for h, _, _ in pages[plain_start:]]
            row = len(dict_arr) if dict_arr is not None else 0
            readers = []
            for size, count in zip(sizes, n_vals, strict=True):
                if not 0 < size <= budget or not 0 < count <= size // 4:
                    break
                readers.append((row + count - 1) // batch_rows - row // batch_rows + 1)
                row += count
            if not sizes or len(readers) != len(sizes) or row != num_rows:
                raise ValueError("Unsupported leased Parquet layout")
            leased = _DecodedPagePool(
                pool, lambda i: decode(i + plain_start), sizes, readers, budget, _PARQUET_LEASE_PAGES
            )
        except (OSError, ValueError, OverflowError, pa.ArrowException):
            yield None
            return
        yield ProjectedParquetPageLeases(sizes, n_vals, has_def, dict_arr, num_rows, fingerprint, schema_names, leased)


def _collect_parallel_parquet_string_specs(
    rg: Any,
    arrow_schema: pa.Schema,
    pq_schema: Any,
    mv: memoryview,
    num_rows: int,
) -> tuple[
    list[tuple[int, str, str | None, bool, bool, list[tuple[tuple[object, ...], int, int]]]],
    list[str],
]:
    """Partition single-row-group columns into parallel-decodable string specs and fallback column names."""
    parallel_specs: list[tuple[int, str, str | None, bool, bool, list[tuple[tuple[object, ...], int, int]]]] = []
    other_col_names: list[str] = []
    for idx in range(rg.num_columns):
        field = arrow_schema.field(idx)
        col_meta = rg.column(idx)
        pq_col = pq_schema.column(idx)
        is_str = pa.types.is_string(field.type)
        is_large_str = pa.types.is_large_string(field.type)
        codec_key = col_meta.compression
        if (
            (is_str or is_large_str)
            and col_meta.total_compressed_size >= _MIN_PARALLEL_PARQUET_COL_BYTES
            and codec_key in _PARQUET_CODEC_MAP
            and pq_col.max_repetition_level == 0
            and pq_col.max_definition_level in (0, 1)
            and (
                pq_col.max_definition_level == 0
                or (
                    col_meta.statistics is not None
                    and col_meta.statistics.has_null_count
                    and col_meta.statistics.null_count == 0
                )
            )
        ):
            codec_name = _PARQUET_CODEC_MAP[codec_key]
            if codec_name is None or pa.Codec.is_available(codec_name):
                start = col_meta.dictionary_page_offset if col_meta.has_dictionary_page else col_meta.data_page_offset
                end = start + col_meta.total_compressed_size
                pages = _scan_parquet_column_pages(mv, start, end, num_rows)
                if pages is not None:
                    parallel_specs.append(
                        (idx, field.name, codec_name, is_large_str, pq_col.max_definition_level == 1, pages)
                    )
                    continue
        other_col_names.append(field.name)
    return parallel_specs, other_col_names


def _plan_parallel_parquet_page_tasks(
    parallel_specs: list[tuple[int, str, str | None, bool, bool, list[tuple[tuple[object, ...], int, int]]]],
    *,
    use_native: bool,
) -> tuple[list[int], list[bool], list[tuple[int, int, str | None, int, int, int, int, bool, bool]]]:
    """Identify eligible PLAIN tails per column and build flat page decompression tasks."""
    spec_plain_start: list[int] = []
    spec_inline_ok: list[bool] = []
    flat_tasks: list[tuple[int, int, str | None, int, int, int, int, bool, bool]] = []
    for spec_idx, (_, _, codec_name, is_large, has_def, pages) in enumerate(parallel_specs):
        has_dict = bool(pages) and pages[0][0][0] == 2
        plain_start = 1 if has_dict else 0
        while plain_start < len(pages) and pages[plain_start][0][0] == 0 and pages[plain_start][0][3][1] != 0:
            plain_start += 1
        plain_pages = pages[plain_start:]
        total_plain_uncomp = sum(int(h[1]) for h, _, _ in plain_pages)
        inline_ok = (
            use_native
            and total_plain_uncomp >= _INLINE_UNPACK_MIN_COL_BYTES
            and len(plain_pages) >= _MIN_PARALLEL_PARQUET_PAGES
            and all(h[0] == 0 and h[3][1] == 0 for h, _, _ in plain_pages)
        )
        spec_plain_start.append(plain_start)
        spec_inline_ok.append(inline_ok)
        for page_idx, (hdr, s, e) in enumerate(pages):
            inline_nv = int(hdr[3][0]) if (inline_ok and page_idx >= plain_start) else 0
            flat_tasks.append((spec_idx, page_idx, codec_name, s, e, int(hdr[1]), inline_nv, is_large, has_def))
    return spec_plain_start, spec_inline_ok, flat_tasks


def _decompress_parquet_pages_worker(
    mv: memoryview,
    task_iter: Iterator[tuple[int, int, str | None, int, int, int, int, bool, bool]],
) -> list[tuple[int, int, pa.Buffer | pa.Array | None, bool]]:
    """Decompress assigned Parquet pages and opportunistically unpack eligible PLAIN pages inline."""
    codecs: dict[str, pa.Codec] = {}
    out: list[tuple[int, int, pa.Buffer | pa.Array | None, bool]] = []
    for spec_idx, page_idx, cname, s, e, uncomp, inline_nv, is_large, has_def in task_iter:
        slice_mv = mv[s:e]
        try:
            if cname is None:
                raw_buf = pa.py_buffer(slice_mv.tobytes())
            else:
                codec = codecs.get(cname)
                if codec is None:
                    codec = pa.Codec(cname)
                    codecs[cname] = codec
                raw_buf = codec.decompress(pa.py_buffer(slice_mv), uncomp)
        finally:
            slice_mv.release()
        if inline_nv > 0:
            pq_lib = peek_pq_unpack_lib()
            if pq_lib is not None:
                if len(raw_buf) != uncomp:
                    out.append((spec_idx, page_idx, None, True))
                else:
                    arr = unpack_single_parquet_plain_page_native(
                        raw_buf,
                        inline_nv,
                        has_def_levels=has_def,
                        is_large=is_large,
                        lib=pq_lib,
                    )
                    del raw_buf
                    out.append((spec_idx, page_idx, arr, True))
                continue
        out.append((spec_idx, page_idx, raw_buf, False))
    return out


def _assemble_inline_parallel_string_column(
    pages: list[tuple[tuple[object, ...], int, int]],
    items: list[pa.Buffer | pa.Array | None],
    flags: list[bool],
    *,
    plain_start: int,
    is_large: bool,
    has_def: bool,
    num_rows: int,
    cpus: int,
) -> pa.ChunkedArray | None:
    """Combine dictionary prefix, inline-unpacked PLAIN pages, and remaining raw PLAIN pages into one column."""
    arrow_type = pa.large_string() if is_large else pa.string()
    out_chunks: list[pa.Array] = []
    if plain_start > 0:
        dict_chunked = _unpack_string_column_pages(
            pages[:plain_start],
            items[:plain_start],  # type: ignore[arg-type]
            is_large=is_large,
            has_def_levels=has_def,
        )
        if dict_chunked is None:
            return None
        out_chunks.extend(dict_chunked.chunks)

    pending_idx = [pi for pi in range(plain_start, len(pages)) if not flags[pi]]
    if pending_idx:
        pending_raw = [items[pi] for pi in pending_idx]
        pending_nv = [int(pages[pi][0][3][0]) for pi in pending_idx]
        if any(
            buf is None or len(buf) != int(pages[pi][0][1]) for pi, buf in zip(pending_idx, pending_raw, strict=True)
        ):
            return None
        off_dtype = np.int64 if is_large else np.int32
        pending_rows = sum(pending_nv)
        pending_cap = sum(int(pages[pi][0][1]) for pi in pending_idx)
        if not is_large and pending_cap > _PARQUET_INT32_MAX:
            return None
        p_data = np.empty(max(1, pending_cap), dtype=np.uint8)
        p_offs = np.empty(pending_rows + 1, dtype=off_dtype)
        p_offs[0] = 0
        written = unpack_parquet_plain_pages_native(
            pending_raw,  # type: ignore[arg-type]
            pending_nv,
            has_def_levels=has_def,
            is_large=is_large,
            init_row=0,
            init_byte=0,
            out_data=p_data,
            out_offs=p_offs,
            num_threads=min(cpus, len(pending_idx)),
        )
        if written is None:
            return None
        pending_arr = pa.Array.from_buffers(
            arrow_type,
            pending_rows,
            [None, pa.py_buffer(p_offs), pa.py_buffer(p_data[:written])],
        )
        # Slice contiguous batch back into each pending page's exact position.
        r_cur = 0
        for pi, nv in zip(pending_idx, pending_nv, strict=True):
            items[pi] = pending_arr.slice(r_cur, nv)
            flags[pi] = True
            r_cur += nv

    for pi in range(plain_start, len(pages)):
        arr = items[pi]
        if arr is None:
            return None
        out_chunks.append(arr)  # type: ignore[arg-type]
    chunked = pa.chunked_array(out_chunks, type=arrow_type)
    return chunked if chunked.length() == num_rows else None


def _try_read_parquet_parallel_pages(path: str, file_mm: mmap.mmap) -> tuple[pa.Table, str] | None:
    """Decode single-row-group large non-null string columns across CPU cores via PyArrow's GIL-free codecs."""
    cpus = max(1, available_cpu_count())
    if cpus <= 1:
        return None
    use_native = is_compiler_available()
    if use_native:
        ensure_pq_unpack_lib_async()
    try:
        pf = pq.ParquetFile(path)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows <= 0:
            return None
        rg = meta.row_group(0)
        arrow_schema = pf.schema_arrow
        pq_schema = pf.schema
        if len(arrow_schema) != rg.num_columns or len(pq_schema) != rg.num_columns:
            return None
    except (OSError, ValueError, pa.ArrowException):
        return None

    mv = memoryview(file_mm)
    decomp_buckets: list[list[tuple[int, int, pa.Buffer | pa.Array | None, bool]]] = []
    raw_by_spec: list[list[pa.Buffer | pa.Array | None]] = []
    try:
        parallel_specs, other_col_names = _collect_parallel_parquet_string_specs(
            rg, arrow_schema, pq_schema, mv, meta.num_rows
        )
        if not parallel_specs:
            return None

        # Identify eligible PLAIN tails per column so workers can unpack L2/L3-hot pages inline once pq_unpack.so loads.
        spec_plain_start, spec_inline_ok, flat_tasks = _plan_parallel_parquet_page_tasks(
            parallel_specs, use_native=use_native
        )

        # Dynamic work-stealing lets fp/other threads join Snappy immediately once finished and avoids stragglers.
        task_iter = iter(flat_tasks)
        n_workers = min(cpus, len(flat_tasks))
        with ThreadPoolExecutor(max_workers=cpus) as pool:
            fp_future = pool.submit(_parquet_content_fingerprint_from_mm, file_mm)
            other_future = (
                pool.submit(_read_parquet_table_fast, path, columns=other_col_names) if other_col_names else None
            )
            decomp_futures = [pool.submit(_decompress_parquet_pages_worker, mv, task_iter) for _ in range(n_workers)]
            decomp_buckets = [fut.result() for fut in decomp_futures]
            other_table = other_future.result() if other_future is not None else None
            fingerprint = fp_future.result()

        raw_by_spec = [[None] * len(spec[5]) for spec in parallel_specs]
        inline_by_spec: list[list[bool]] = [[False] * len(spec[5]) for spec in parallel_specs]
        for bucket_out in decomp_buckets:
            for spec_idx, page_idx, item, is_arr in bucket_out:
                raw_by_spec[spec_idx][page_idx] = item
                inline_by_spec[spec_idx][page_idx] = is_arr

        decoded_cols: dict[str, pa.ChunkedArray] = {}
        for spec_idx, (_, col_name, _, is_large, has_def, pages) in enumerate(parallel_specs):
            plain_start = spec_plain_start[spec_idx]
            items = raw_by_spec[spec_idx]
            flags = inline_by_spec[spec_idx]
            chunked: pa.ChunkedArray | None = None
            if spec_inline_ok[spec_idx] and any(flags[plain_start:]):
                chunked = _assemble_inline_parallel_string_column(
                    pages,
                    items,
                    flags,
                    plain_start=plain_start,
                    is_large=is_large,
                    has_def=has_def,
                    num_rows=meta.num_rows,
                    cpus=cpus,
                )
            else:
                if use_native:
                    chunked = _unpack_string_column_pages_native(
                        pages,
                        items,  # type: ignore[arg-type]
                        is_large=is_large,
                        has_def_levels=has_def,
                        num_rows=meta.num_rows,
                        num_threads=cpus,
                    )
                if chunked is None:
                    chunked = _unpack_string_column_pages(
                        pages,
                        items,  # type: ignore[arg-type]
                        is_large=is_large,
                        has_def_levels=has_def,
                    )
            if chunked is None:
                return None
            decoded_cols[col_name] = chunked

        columns: list[pa.ChunkedArray] = []
        for field in arrow_schema:
            if field.name in decoded_cols:
                columns.append(decoded_cols[field.name])
            else:
                columns.append(other_table.column(field.name))
        return pa.Table.from_arrays(columns, schema=arrow_schema), fingerprint
    except (OSError, ValueError, pa.ArrowException):
        return None
    finally:
        decomp_buckets.clear()
        raw_by_spec.clear()
        mv.release()


def _pipe_write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    sent = 0
    total = len(view)
    while sent < total:
        written = os.write(fd, view[sent:])
        if written <= 0:
            raise OSError("short write on parquet worker pipe")
        sent += written


def _pipe_read_exact(fd: int, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            raise EOFError(f"truncated read on parquet worker pipe ({len(buf)}/{size})")
        buf.extend(chunk)
    return bytes(buf)


def _reap_forked_pids(pids: list[int], *, terminate: bool) -> bool:
    """Wait for every forked helper pid, terminating stragglers on abort; returns True iff all exited 0."""
    if terminate:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(pid, signal.SIGTERM)
    all_ok = True
    for pid in pids:
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            continue
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
            all_ok = False
    return all_ok


class _ForkedParquetAbort(BaseException):
    """Internal control-flow signal raised inside a forked Parquet coordinator on parent ``SIGTERM``."""


def _spawn_parquet_fingerprint_child(file_mm: mmap.mmap, res_w: int) -> tuple[int, int]:
    """Fork a helper process that streams the 32-byte ASCII content fingerprint over a pipe."""
    fp_r, fp_w = os.pipe()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fp_pid = os.fork()
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fp_r)
        with contextlib.suppress(OSError):
            os.close(fp_w)
        raise
    if fp_pid == 0:
        try:
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_DFL)
            if hasattr(signal, "pthread_sigmask"):
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            os.close(fp_r)
            os.close(res_w)
            fp_hex = _parquet_content_fingerprint_from_mm(file_mm).encode("ascii")
            _pipe_write_all(fp_w, fp_hex)
            os.close(fp_w)
            os._exit(0)
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fp_w)
            os._exit(1)
    os.close(fp_w)
    return fp_r, fp_pid


def _parquet_worker_pass1(
    file_mm: mmap.mmap,
    plain_pages: list[tuple[tuple[object, ...], int, int]],
    ps: int,
    pe: int,
    codec_name: str | None,
    has_def: bool,
) -> tuple[list[tuple[pa.Buffer | bytes, int, int, int]], int, int]:
    """Decompress a worker's PLAIN page slice, verify def levels, and compute exact output sizes."""
    codec = pa.Codec(codec_name) if codec_name is not None else None
    fmv = memoryview(file_mm)
    decomp: list[tuple[pa.Buffer | bytes, int, int, int]] = []
    n_rows = 0
    exact_bytes = 0
    try:
        for j in range(ps, pe):
            hdr, s_, e_ = plain_pages[j]
            _, uncomp, _, dph, _ = hdr
            slice_mv = fmv[s_:e_]
            try:
                if codec is None:
                    raw: pa.Buffer | bytes = slice_mv.tobytes()
                else:
                    raw = codec.decompress(pa.py_buffer(slice_mv), int(uncomp))
            finally:
                slice_mv.release()
            if len(raw) != uncomp:
                raise ValueError("decompressed page size mismatch")
            n_vals = int(dph[0])
            if has_def:
                if uncomp < 4:
                    raise ValueError("truncated def levels")
                def_len = _UNPACK_U32(raw, 0)[0]
                pos = 4 + def_len
                if pos > uncomp:
                    raise ValueError("def levels out of bounds")
                rmv_def = memoryview(raw).cast("B")
                try:
                    if not _verify_all_def_levels_present(rmv_def, 4, pos, n_vals):
                        raise ValueError("unexpected null def level")
                finally:
                    rmv_def.release()
            else:
                pos = 0
            rem = int(uncomp) - pos - 4 * n_vals
            if rem < 0:
                raise ValueError("corrupt plain page byte count")
            exact_bytes += rem
            n_rows += n_vals
            decomp.append((raw, pos, n_vals, int(uncomp)))
    finally:
        fmv.release()
    return decomp, n_rows, exact_bytes


def _parquet_worker_pass2(
    decomp: list[tuple[pa.Buffer | bytes, int, int, int]],
    shared_data_mm: mmap.mmap,
    shared_offs_mm: mmap.mmap,
    *,
    row_start: int,
    byte_start: int,
    n_rows: int,
    exact_bytes: int,
    off_typecode: str,
    off_dtype: Any,
) -> None:
    """Write a worker's unpacked string bytes and offsets into its assigned shared mmap slot."""
    smv = memoryview(shared_data_mm)
    offs_out = np.frombuffer(shared_offs_mm, dtype=off_dtype)
    local_offs = array.array(off_typecode)
    lo_append = local_offs.append
    out_pos = byte_start
    try:
        for raw, pos, n_vals, uncomp in decomp:
            rmv = memoryview(raw).cast("B")
            try:
                for _ in range(n_vals):
                    if pos + 4 > uncomp:
                        raise ValueError("truncated string length")
                    length = _UNPACK_U32(rmv, pos)[0]
                    pos += 4
                    if pos + length > uncomp:
                        raise ValueError("truncated string payload")
                    if length:
                        smv[out_pos : out_pos + length] = rmv[pos : pos + length]
                        out_pos += length
                    pos += length
                    lo_append(out_pos)
                if pos != uncomp:
                    raise ValueError("trailing bytes in plain page")
            finally:
                rmv.release()
    finally:
        smv.release()
    if out_pos != byte_start + exact_bytes:
        raise ValueError("plain page byte count mismatch")
    offs_out[row_start + 1 : row_start + 1 + n_rows] = np.frombuffer(local_offs, dtype=off_dtype)


def _spawn_parquet_plain_worker(
    *,
    file_mm: mmap.mmap,
    shared_data_mm: mmap.mmap,
    shared_offs_mm: mmap.mmap,
    plain_pages: list[tuple[tuple[object, ...], int, int]],
    ps: int,
    pe: int,
    codec_name: str | None,
    has_def: bool,
    off_typecode: str,
    off_dtype: Any,
    fp_r: int,
    res_w: int,
    w_pipes: list[tuple[int, int]],
) -> tuple[int, int, int]:
    """Fork one 2-pass PLAIN page worker and return its coordinator-side ``(read_fd, write_fd, pid)``."""
    r_from_w, w_to_p = os.pipe()
    try:
        r_from_p, w_to_w = os.pipe()
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(r_from_w)
        with contextlib.suppress(OSError):
            os.close(w_to_p)
        raise
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
    except BaseException:
        for fd in (r_from_w, w_to_p, r_from_p, w_to_w):
            with contextlib.suppress(OSError):
                os.close(fd)
        raise
    if pid == 0:
        in_pass2 = False
        try:
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_DFL)
            if hasattr(signal, "pthread_sigmask"):
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            os.close(r_from_w)
            os.close(w_to_w)
            os.close(fp_r)
            os.close(res_w)
            for pr, pw in w_pipes:
                os.close(pr)
                os.close(pw)

            decomp, n_rows, exact_bytes = _parquet_worker_pass1(file_mm, plain_pages, ps, pe, codec_name, has_def)
            _pipe_write_all(w_to_p, _FORK_PQ_P1_STRUCT.pack(n_rows, exact_bytes))
            in_pass2 = True
            row_start, byte_start = _FORK_PQ_P2_STRUCT.unpack(_pipe_read_exact(r_from_p, _FORK_PQ_P2_STRUCT.size))
            if row_start < 0:
                os.close(w_to_p)
                os.close(r_from_p)
                os._exit(0)

            _parquet_worker_pass2(
                decomp,
                shared_data_mm,
                shared_offs_mm,
                row_start=row_start,
                byte_start=byte_start,
                n_rows=n_rows,
                exact_bytes=exact_bytes,
                off_typecode=off_typecode,
                off_dtype=off_dtype,
            )
            _pipe_write_all(w_to_p, _FORK_PQ_DONE_STRUCT.pack(0))
            os.close(w_to_p)
            os.close(r_from_p)
            os._exit(0)
        except BaseException:
            with contextlib.suppress(OSError):
                if in_pass2:
                    _pipe_write_all(w_to_p, _FORK_PQ_DONE_STRUCT.pack(-1))
                else:
                    _pipe_write_all(w_to_p, _FORK_PQ_P1_STRUCT.pack(-1, 0))
            with contextlib.suppress(OSError):
                os.close(w_to_p)
            with contextlib.suppress(OSError):
                os.close(r_from_p)
            os._exit(1)
    os.close(w_to_p)
    os.close(r_from_p)
    return r_from_w, w_to_w, pid


def _decode_parquet_dict_prefix_to_shared(
    *,
    file_mm: mmap.mmap,
    shared_data_mm: mmap.mmap,
    shared_offs_mm: mmap.mmap,
    alloc_bytes: int,
    codec_name: str | None,
    is_large: bool,
    has_def: bool,
    off_dtype: Any,
    dict_page: tuple[tuple[object, ...], int, int] | None,
    dict_data_pages: list[tuple[tuple[object, ...], int, int]],
) -> tuple[int, int]:
    """Decode leading dictionary-encoded pages into the shared mmap prefix and return ``(rows, bytes)``."""
    if not (dict_data_pages and dict_page is not None):
        np.frombuffer(shared_offs_mm, dtype=off_dtype)[0] = 0
        return 0, 0
    dict_pages = [dict_page, *dict_data_pages]
    fmv_p = memoryview(file_mm)
    try:
        codec_p = pa.Codec(codec_name) if codec_name is not None else None
        raw_dict: list[pa.Buffer] = []
        for hdr, s_, e_ in dict_pages:
            slice_mv = fmv_p[s_:e_]
            try:
                if codec_p is None:
                    raw_dict.append(pa.py_buffer(slice_mv.tobytes()))
                else:
                    raw_dict.append(codec_p.decompress(pa.py_buffer(slice_mv), int(hdr[1])))
            finally:
                slice_mv.release()
    finally:
        fmv_p.release()
    d_chunked = _unpack_string_column_pages(dict_pages, raw_dict, is_large=is_large, has_def_levels=has_def)
    if d_chunked is None:
        raise ValueError("dictionary prefix decode failed")
    d_arr = d_chunked.combine_chunks()
    d_rows = len(d_arr)
    d_offs = np.frombuffer(d_arr.buffers()[1], dtype=off_dtype)
    d_bytes = int(d_offs[d_rows])
    if d_bytes > alloc_bytes:
        raise ValueError("dictionary prefix exceeded reserved shared mmap")
    if d_bytes > 0:
        smv_p = memoryview(shared_data_mm)
        d_data = memoryview(d_arr.buffers()[2]).cast("B")
        try:
            smv_p[0:d_bytes] = d_data[:d_bytes]
        finally:
            d_data.release()
            smv_p.release()
    offs_p = np.frombuffer(shared_offs_mm, dtype=off_dtype)
    offs_p[0 : d_rows + 1] = d_offs[: d_rows + 1]
    return d_rows, d_bytes


def _cleanup_parquet_coordinator(
    w_pipes: list[tuple[int, int]],
    fp_r: int,
    pids: list[int],
    res_w: int,
    *,
    aborted: bool,
) -> None:
    """Close coordinator pipes, signal/reap any remaining forked workers, and close the result pipe."""
    for r_fd, w_fd in w_pipes:
        if w_fd >= 0:
            if aborted:
                with contextlib.suppress(OSError):
                    _pipe_write_all(w_fd, _FORK_PQ_P2_STRUCT.pack(-1, 0))
            with contextlib.suppress(OSError):
                os.close(w_fd)
        if r_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(r_fd)
    if fp_r >= 0:
        with contextlib.suppress(OSError):
            os.close(fp_r)
    if pids:
        _reap_forked_pids(pids, terminate=True)
    with contextlib.suppress(OSError):
        os.close(res_w)


def _run_parquet_coordinator(
    *,
    file_mm: mmap.mmap,
    shared_data_mm: mmap.mmap,
    shared_offs_mm: mmap.mmap,
    alloc_bytes: int,
    num_rows: int,
    codec_name: str | None,
    is_large: bool,
    has_def: bool,
    dict_page: tuple[tuple[object, ...], int, int] | None,
    dict_data_pages: list[tuple[tuple[object, ...], int, int]],
    plain_pages: list[tuple[tuple[object, ...], int, int]],
    worker_ranges: list[tuple[int, int]],
    res_w: int,
) -> None:
    """Coordinator child running Pass 1/2 workers with its own GIL so parent work never stalls the barrier."""
    w_pipes: list[tuple[int, int]] = []
    fp_r = -1
    pids: list[int] = []
    aborted = False
    try:
        off_typecode = "q" if is_large else "i"
        off_dtype = np.int64 if is_large else np.int32

        prev_sigmask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if hasattr(signal, "pthread_sigmask") else None
        )
        try:
            fp_r, fp_pid = _spawn_parquet_fingerprint_child(file_mm, res_w)
            pids.append(fp_pid)
            for ps, pe in worker_ranges:
                r_from_w, w_to_w, pid = _spawn_parquet_plain_worker(
                    file_mm=file_mm,
                    shared_data_mm=shared_data_mm,
                    shared_offs_mm=shared_offs_mm,
                    plain_pages=plain_pages,
                    ps=ps,
                    pe=pe,
                    codec_name=codec_name,
                    has_def=has_def,
                    off_typecode=off_typecode,
                    off_dtype=off_dtype,
                    fp_r=fp_r,
                    res_w=res_w,
                    w_pipes=w_pipes,
                )
                w_pipes.append((r_from_w, w_to_w))
                pids.append(pid)
        finally:
            if prev_sigmask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)

        # Decode any leading dictionary pages directly into the shared mmap prefix while workers run Pass 1.
        row_cursor, byte_cursor = _decode_parquet_dict_prefix_to_shared(
            file_mm=file_mm,
            shared_data_mm=shared_data_mm,
            shared_offs_mm=shared_offs_mm,
            alloc_bytes=alloc_bytes,
            codec_name=codec_name,
            is_large=is_large,
            has_def=has_def,
            off_dtype=off_dtype,
            dict_page=dict_page,
            dict_data_pages=dict_data_pages,
        )

        # Pass 1 barrier: collect exact (n_rows, exact_bytes) from each worker.
        p1_counts: list[tuple[int, int]] = []
        for r_from_w, _ in w_pipes:
            nr, nb = _FORK_PQ_P1_STRUCT.unpack(_pipe_read_exact(r_from_w, _FORK_PQ_P1_STRUCT.size))
            if nr < 0 or nb < 0:
                raise ValueError("parquet worker failed in Pass 1")
            p1_counts.append((nr, nb))

        total_rows = row_cursor + sum(nr for nr, _ in p1_counts)
        total_written = byte_cursor + sum(nb for _, nb in p1_counts)
        if (
            total_rows != num_rows
            or total_written > alloc_bytes
            or (not is_large and total_written > _PARQUET_INT32_MAX)
        ):
            for _, w_to_w in w_pipes:
                with contextlib.suppress(OSError):
                    _pipe_write_all(w_to_w, _FORK_PQ_P2_STRUCT.pack(-1, 0))
                    os.close(w_to_w)
            w_pipes = [(r_fd, -1) for r_fd, _ in w_pipes]
            raise ValueError("parquet shared mmap capacity or row count mismatch")

        # Release workers into Pass 2 with their exact contiguous (row_start, byte_start) slots.
        new_pipes: list[tuple[int, int]] = []
        for (nr, nb), (r_from_w, w_to_w) in zip(p1_counts, w_pipes, strict=True):
            _pipe_write_all(w_to_w, _FORK_PQ_P2_STRUCT.pack(row_cursor, byte_cursor))
            os.close(w_to_w)
            new_pipes.append((r_from_w, -1))
            row_cursor += nr
            byte_cursor += nb
        w_pipes = new_pipes

        for r_from_w, _ in w_pipes:
            (st,) = _FORK_PQ_DONE_STRUCT.unpack(_pipe_read_exact(r_from_w, _FORK_PQ_DONE_STRUCT.size))
            if st != 0:
                raise ValueError("parquet worker failed in Pass 2")
        fp_bytes = _pipe_read_exact(fp_r, 32)
        if not _reap_forked_pids(pids, terminate=False):
            raise ValueError("parquet worker exited non-zero")
        pids = []
        _pipe_write_all(res_w, _FORK_PQ_COORD_STRUCT.pack(0, total_written, fp_bytes))
    except BaseException:
        aborted = True
        with contextlib.suppress(OSError):
            _pipe_write_all(res_w, _FORK_PQ_COORD_STRUCT.pack(-1, 0, b"0" * 32))
    finally:
        _cleanup_parquet_coordinator(w_pipes, fp_r, pids, res_w, aborted=aborted)
    os._exit(1 if aborted else 0)


class _ForkedParquetLoadSession:
    """2-pass COW-forked ``MAP_SHARED`` Parquet decoder coordinated by one child process without parent GIL stalls."""

    def __init__(
        self,
        *,
        path: str,
        file_mm: mmap.mmap,
        shared_data_mm: mmap.mmap,
        shared_offs_mm: mmap.mmap,
        alloc_bytes: int,
        arrow_schema: pa.Schema,
        num_rows: int,
        col_name: str,
        is_large: bool,
        other_col_names: list[str],
        res_r: int,
        coord_pid: int,
    ) -> None:
        self._path = path
        self._file_mm: mmap.mmap | None = file_mm
        self._shared_data_mm: mmap.mmap | None = shared_data_mm
        self._shared_offs_mm: mmap.mmap | None = shared_offs_mm
        self._alloc_bytes = alloc_bytes
        self._arrow_schema = arrow_schema
        self._num_rows = num_rows
        self._col_name = col_name
        self._is_large = is_large
        self._other_col_names = other_col_names
        self._res_r = res_r
        self._coord_pid = coord_pid
        self._closed = False
        self._transferred = False
        self._result: tuple[pa.Table, str] | None = None

    def _cleanup(self, *, terminate: bool) -> None:
        if self._closed:
            return
        self._closed = True
        if self._res_r >= 0:
            with contextlib.suppress(OSError):
                os.close(self._res_r)
            self._res_r = -1
        if self._coord_pid > 0:
            _reap_forked_pids([self._coord_pid], terminate=terminate)
            self._coord_pid = -1
        if self._file_mm is not None:
            with contextlib.suppress(BufferError, OSError, ValueError):
                self._file_mm.close()
            self._file_mm = None
        if not self._transferred:
            if self._shared_data_mm is not None:
                with contextlib.suppress(BufferError, OSError, ValueError):
                    self._shared_data_mm.close()
            if self._shared_offs_mm is not None:
                with contextlib.suppress(BufferError, OSError, ValueError):
                    self._shared_offs_mm.close()
        self._shared_data_mm = None
        self._shared_offs_mm = None

    def finish_table(self) -> tuple[pa.Table, str] | None:
        """Collect coordinator status, read remaining non-target columns, and return ``(table, fingerprint)``."""
        if self._closed:
            return self._result
        aborted = False
        try:
            # Read lightweight non-target columns (e.g., "id") while coordinator/workers finish in parallel.
            other_table = (
                _read_parquet_table_fast(self._path, columns=self._other_col_names) if self._other_col_names else None
            )
            status, total_written, fp_bytes = _FORK_PQ_COORD_STRUCT.unpack(
                _pipe_read_exact(self._res_r, _FORK_PQ_COORD_STRUCT.size)
            )
            if status != 0 or total_written < 0 or total_written > self._alloc_bytes:
                raise ValueError("parquet coordinator reported decode failure")
            if not _reap_forked_pids([self._coord_pid], terminate=False):
                raise ValueError("parquet coordinator exited non-zero")
            self._coord_pid = -1

            fingerprint = fp_bytes.decode("ascii")
            arrow_type = pa.large_string() if self._is_large else pa.string()
            text_arr = pa.Array.from_buffers(
                arrow_type,
                self._num_rows,
                [
                    None,
                    pa.py_buffer(self._shared_offs_mm),
                    pa.py_buffer(self._shared_data_mm).slice(0, total_written),
                ],
            )
            self._transferred = True
            text_col = pa.chunked_array([text_arr], type=arrow_type)
            columns: list[pa.ChunkedArray] = []
            for field in self._arrow_schema:
                if field.name == self._col_name:
                    columns.append(text_col)
                else:
                    columns.append(other_table.column(field.name))
            self._result = (pa.Table.from_arrays(columns, schema=self._arrow_schema), fingerprint)
        except Exception:
            aborted = True
            self._result = None
        finally:
            self._cleanup(terminate=aborted)
        return self._result

    def finish_dataset_dict(self) -> DatasetDict | None:
        """Return a ready ``DatasetDict({'train': ...})``, or ``None`` if the forked path fell back."""
        res = self.finish_table()
        if res is None:
            return None
        table, fingerprint = res
        return DatasetDict(
            {"train": Dataset(InMemoryTable(table), split=NamedSplit("train"), fingerprint=fingerprint)}
        )

    def close(self) -> None:
        """Idempotently terminate any unfinished coordinator/workers and release resources."""
        if not self._closed:
            self._cleanup(terminate=True)
        self._result = None


def _try_start_forked_parquet_session(path: str) -> _ForkedParquetLoadSession | None:
    """Start a Linux COW-forked 2-pass ``MAP_SHARED`` Parquet decoder on the single-threaded main thread."""
    if (
        not _ALLOW_FORKED_PARQUET_LOAD
        or not hasattr(os, "fork")
        or threading.current_thread() is not threading.main_thread()
        or is_multi_rank_run()
    ):
        return None
    cpus = max(1, available_cpu_count())
    if cpus < 4:
        return None
    file_mm = None
    shared_data_mm = None
    shared_offs_mm = None
    res_r = -1
    res_w = -1
    coord_pid = -1
    try:
        pf = pq.ParquetFile(path, memory_map=True)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows <= 0:
            return None
        rg = meta.row_group(0)
        arrow_schema = pf.schema_arrow
        pq_schema = pf.schema
        if len(arrow_schema) != rg.num_columns or len(pq_schema) != rg.num_columns:
            return None

        with open(path, "rb") as fh:
            file_mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(file_mm)
        try:
            candidates: list[
                tuple[
                    int,
                    str,
                    str | None,
                    bool,
                    bool,
                    tuple[tuple[object, ...], int, int] | None,
                    list[tuple[tuple[object, ...], int, int]],
                    list[tuple[tuple[object, ...], int, int]],
                ]
            ] = []
            for idx in range(rg.num_columns):
                field = arrow_schema.field(idx)
                col_meta = rg.column(idx)
                pq_col = pq_schema.column(idx)
                is_str = pa.types.is_string(field.type)
                is_large_str = pa.types.is_large_string(field.type)
                codec_key = col_meta.compression
                if (
                    (is_str or is_large_str)
                    and col_meta.total_compressed_size >= _MIN_PARALLEL_PARQUET_COL_BYTES
                    and codec_key in _PARQUET_CODEC_MAP
                    and pq_col.max_repetition_level == 0
                    and pq_col.max_definition_level in (0, 1)
                    and (
                        pq_col.max_definition_level == 0
                        or (
                            col_meta.statistics is not None
                            and col_meta.statistics.has_null_count
                            and col_meta.statistics.null_count == 0
                        )
                    )
                ):
                    codec_name = _PARQUET_CODEC_MAP[codec_key]
                    if codec_name is None or pa.Codec.is_available(codec_name):
                        start = (
                            col_meta.dictionary_page_offset
                            if col_meta.has_dictionary_page
                            else col_meta.data_page_offset
                        )
                        end = start + col_meta.total_compressed_size
                        pages = _scan_parquet_column_pages(mv, start, end, meta.num_rows)
                        if pages is not None:
                            has_dict = pages[0][0][0] == 2
                            cand_dict_page = pages[0] if has_dict else None
                            plain_start = 1 if has_dict else 0
                            cand_dict_data_pages: list[tuple[tuple[object, ...], int, int]] = []
                            while (
                                plain_start < len(pages)
                                and pages[plain_start][0][0] == 0
                                and pages[plain_start][0][3][1] != 0
                            ):
                                cand_dict_data_pages.append(pages[plain_start])
                                plain_start += 1
                            cand_plain_pages = pages[plain_start:]
                            if len(cand_plain_pages) >= _MIN_PARALLEL_PARQUET_PAGES and not any(
                                h[0] != 0 or h[3][1] != 0 for h, _, _ in cand_plain_pages
                            ):
                                candidates.append(
                                    (
                                        col_meta.total_compressed_size,
                                        field.name,
                                        codec_name,
                                        is_large_str,
                                        pq_col.max_definition_level == 1,
                                        cand_dict_page,
                                        cand_dict_data_pages,
                                        cand_plain_pages,
                                    )
                                )
        finally:
            mv.release()

        if not candidates:
            return None
        # Choose the largest eligible string column so small preceding columns (e.g. "id") never shadow "text".
        _, col_name, codec_name, is_large, has_def, dict_page, dict_data_pages, plain_pages = max(
            candidates, key=lambda item: item[0]
        )
        other_col_names = [field.name for field in arrow_schema if field.name != col_name]

        page_uncomp = [int(h[1]) for h, _, _ in plain_pages]
        total_plain_uncomp = sum(page_uncomp)
        alloc_bytes = total_plain_uncomp + (_FORK_PQ_DICT_SLACK_BYTES if dict_data_pages else 0)
        if not is_large and total_plain_uncomp > _PARQUET_INT32_MAX:
            return None

        n_workers = min(max(2, cpus - 2), _MAX_FORKED_PARQUET_WORKERS, len(plain_pages))
        cum = np.cumsum(page_uncomp, dtype=np.int64)
        targets = np.linspace(0, total_plain_uncomp, n_workers + 1, dtype=np.int64)[1:-1]
        cuts = [0, *(int(np.searchsorted(cum, t, side="right")) for t in targets), len(plain_pages)]
        worker_ranges = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i] < cuts[i + 1]]
        if len(worker_ranges) < 2:
            return None

        off_itemsize = 8 if is_large else 4
        shared_data_mm = mmap.mmap(-1, max(1, alloc_bytes), flags=mmap.MAP_SHARED | mmap.MAP_ANON)
        shared_offs_mm = mmap.mmap(-1, (meta.num_rows + 1) * off_itemsize, flags=mmap.MAP_SHARED | mmap.MAP_ANON)

        res_r, res_w = os.pipe()
        prev_sigmask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if hasattr(signal, "pthread_sigmask") else None
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                coord_pid = os.fork()
            if coord_pid == 0:
                try:

                    def _on_term(_sig, _frame) -> None:
                        raise _ForkedParquetAbort()

                    with contextlib.suppress(ValueError):
                        signal.signal(signal.SIGTERM, _on_term)
                        signal.signal(signal.SIGINT, signal.SIG_DFL)
                    if hasattr(signal, "pthread_sigmask"):
                        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
                    os.close(res_r)
                    _run_parquet_coordinator(
                        file_mm=file_mm,
                        shared_data_mm=shared_data_mm,
                        shared_offs_mm=shared_offs_mm,
                        alloc_bytes=alloc_bytes,
                        num_rows=meta.num_rows,
                        codec_name=codec_name,
                        is_large=is_large,
                        has_def=has_def,
                        dict_page=dict_page,
                        dict_data_pages=dict_data_pages,
                        plain_pages=plain_pages,
                        worker_ranges=worker_ranges,
                        res_w=res_w,
                    )
                finally:
                    os._exit(1)
        finally:
            if prev_sigmask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)

        os.close(res_w)
        res_w = -1
        return _ForkedParquetLoadSession(
            path=path,
            file_mm=file_mm,
            shared_data_mm=shared_data_mm,
            shared_offs_mm=shared_offs_mm,
            alloc_bytes=alloc_bytes,
            arrow_schema=arrow_schema,
            num_rows=meta.num_rows,
            col_name=col_name,
            is_large=is_large,
            other_col_names=other_col_names,
            res_r=res_r,
            coord_pid=coord_pid,
        )
    except Exception:
        if res_w >= 0:
            with contextlib.suppress(OSError):
                os.close(res_w)
        if res_r >= 0:
            with contextlib.suppress(OSError):
                os.close(res_r)
        if coord_pid > 0:
            _reap_forked_pids([coord_pid], terminate=True)
        for mm_obj in (shared_data_mm, shared_offs_mm, file_mm):
            if mm_obj is not None:
                with contextlib.suppress(BufferError, OSError, ValueError):
                    mm_obj.close()
        return None


def start_overlapped_local_parquet_load(path: str) -> _ForkedParquetLoadSession | None:
    """Start an overlapped Linux ``MAP_SHARED`` local Parquet load if ``path`` qualifies, else ``None``."""
    source_type, _, key = parse_dataset_source(path)
    if source_type != "local" or data_file_builder(key) != "parquet":
        return None
    can_direct, _ = _supports_direct_parquet_load(key)
    if not can_direct or os.path.getsize(key) < _MIN_PARALLEL_PARQUET_COL_BYTES:
        return None
    _clamp_pyarrow_threads()
    return _try_start_forked_parquet_session(key)


def _supports_direct_parquet_load(path: str) -> tuple[bool, int]:
    """Whether ``path`` is a single-rank local Parquet file small enough (uncompressed) for an in-memory Arrow table."""
    if is_multi_rank_run() or not os.path.isfile(path):
        return False, 0
    file_size = os.path.getsize(path)
    if file_size > _MAX_DIRECT_PARQUET_BYTES:
        return False, file_size
    uncompressed = _parquet_uncompressed_bytes(path)
    if uncompressed is None:
        return False, file_size
    estimated_bytes = max(file_size, uncompressed)
    if estimated_bytes > _MAX_DIRECT_PARQUET_BYTES:
        return False, estimated_bytes
    avail_ram = effective_available_ram_bytes(available_host_ram_bytes())
    if avail_ram is not None and estimated_bytes * _DIRECT_PARQUET_RAM_HEADROOM >= avail_ram:
        return False, estimated_bytes
    return True, estimated_bytes


def _try_load_local_parquet_parallel_dataset(path: str) -> DatasetDict | None:
    """Attempt mmap-backed parallel page decode of ``path`` into a single-split ``DatasetDict``."""
    with (
        contextlib.suppress(OSError, ValueError),
        open(path, "rb") as fh,
        mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm,
    ):
        parallel_result = _try_read_parquet_parallel_pages(path, mm)
        if parallel_result is not None:
            table, fingerprint = parallel_result
            return DatasetDict(
                {"train": Dataset(InMemoryTable(table), split=NamedSplit("train"), fingerprint=fingerprint)}
            )
    return None


def _load_local_parquet(path: str) -> DatasetDict:
    """Read a local Parquet file via native C99 / forked MAP_SHARED / parallel page decode or PyArrow + fingerprint."""
    _clamp_pyarrow_threads()
    file_size = os.path.getsize(path)
    if file_size >= _MIN_PARALLEL_PARQUET_COL_BYTES:
        if is_compiler_available() and pq.read_table is _DEFAULT_PQ_READ_TABLE:
            parallel_ds = _try_load_local_parquet_parallel_dataset(path)
            if parallel_ds is not None:
                return parallel_ds
        forked_session = _try_start_forked_parquet_session(path)
        if forked_session is not None:
            try:
                forked_ds = forked_session.finish_dataset_dict()
                if forked_ds is not None:
                    return forked_ds
            finally:
                forked_session.close()
        if not is_compiler_available() or pq.read_table is not _DEFAULT_PQ_READ_TABLE:
            parallel_ds = _try_load_local_parquet_parallel_dataset(path)
            if parallel_ds is not None:
                return parallel_ds
    with ThreadPoolExecutor(max_workers=1) as pool:
        fp_future = pool.submit(_parquet_content_fingerprint, path)
        table = _read_parquet_table_fast(path)
        fingerprint = fp_future.result()
    return DatasetDict({"train": Dataset(InMemoryTable(table), split=NamedSplit("train"), fingerprint=fingerprint)})


def load_dataset_from_source(path: str) -> Dataset | DatasetDict:
    """S3 URI, Hub (``id:config`` suffix) or local path, auto-detected."""
    source_type, _bucket, key = parse_dataset_source(path)

    if source_type == "s3":
        if is_global_main_process():
            logger.info(f"Loading dataset from S3: {path}")
        return _load_dataset_from_s3_uri()(path, keep_in_memory=False)

    elif source_type == "hf_hub":
        reject_ambiguous_hub_source(path)
        # @split picks a split when there is no standard "train" (e.g. @train_sft).
        path, config_name, split_name = parse_hub_spec(path)
        if is_global_main_process():
            logger.info(
                f"Loading dataset from HuggingFace Hub: {path}"
                + (f" (config={config_name})" if config_name else "")
                + (f" (split={split_name})" if split_name else "")
            )
        try:
            return load_dataset(path, config_name, split=split_name, keep_in_memory=False)
        except (FileNotFoundError, OSError, ValueError) as e:
            raise FileNotFoundError(
                f"Could not load dataset '{path}' from HuggingFace Hub. "
                f"Make sure the dataset exists and you have access. Error: {e}"
            ) from e

    elif source_type == "local":
        builder = data_file_builder(key)
        if is_global_main_process():
            logger.info(f"Loading dataset from local {'file' if builder else 'path'}: {key}")
        try:
            if builder == "parquet":
                use_direct, _ = _supports_direct_parquet_load(key)
                if use_direct:
                    return _load_local_parquet(key)
            if builder is not None:
                return load_dataset(builder, data_files=key, keep_in_memory=False)
            return load_from_disk(key, keep_in_memory=False)
        except (FileNotFoundError, OSError, ValueError, pa.ArrowException) as e:
            raise FileNotFoundError(
                f"Could not load dataset from local path '{path}'. A path ending in "
                f"{'/'.join(DATA_FILE_BUILDERS)} is read as a data file; anything else must be a "
                f"directory written by ``save_to_disk``. Error: {e}"
            ) from e

    else:
        raise ValueError(f"Unknown dataset source type: {source_type} for path: {path}")


def load_dataset_split(source: str, *, split: str, config: str | None = None) -> Dataset:
    """One split: a Hub id read at ``config`` and ``split``, which replace a ``:config`` / ``@split`` suffix; any other
    source as :func:`load_dataset_from_source`, a bare Dataset or data file being its one split and a DatasetDict
    having to hold ``split``."""
    source_type, _bucket, path = parse_dataset_source(source)
    if source_type == "hf_hub":
        reject_ambiguous_hub_source(source)
        if hub_repo_id(source) != source:
            raise ValueError(
                f"Dataset {source!r} carries a ':config' or '@split' suffix; pass the bare 'org/name' and name the "
                f"config and split through their own arguments (--config / --split)."
            )
        return load_dataset(source, config, split=split)
    loaded = load_dataset_from_source(source)
    if isinstance(loaded, Dataset):
        return loaded
    if data_file_builder(path) is not None:
        return loaded["train"]
    if split not in loaded:
        raise ValueError(f"split {split!r} is not in {source}, which holds {list(loaded)}")
    return loaded[split]


def split_train_test(dataset: Dataset, test_size: float) -> DatasetDict:
    """``train_test_split`` at the fixed seed, its index files under the datasets cache: ``datasets`` would write them
    beside the source's Arrow files, which fails on a read-only input and litters a shared one."""
    name = os.path.join(datasets_cache_dir(), f"split-{dataset._fingerprint}-{test_size}-{_TRAIN_TEST_SPLIT_SEED}")
    return dataset.train_test_split(
        test_size,
        seed=_TRAIN_TEST_SPLIT_SEED,
        train_indices_cache_file_name=f"{name}-train.arrow",
        test_indices_cache_file_name=f"{name}-test.arrow",
    )


def _warn_test_size_ignored(path: str, test_size: float | None, kind: str) -> None:
    """``test_size`` cannot re-split a sharded or pre-processed dataset, whose split was fixed at preparation."""
    if test_size is None:
        return
    if is_global_main_process():
        logger.warning(
            f"test_size={test_size} is ignored for the {kind} dataset at {path}: its train/test split "
            f"was fixed when the dataset was prepared. Re-prepare it with "
            f"scripts/before_training/prepare_dataset.py --test_size to change the split."
        )


def _load_whole_dataset(path: str, test_size: float | None, *, placeholder_test: bool) -> DatasetDict:
    dataset = load_dataset_from_source(path)

    if isinstance(dataset, Dataset):
        if test_size is not None:
            return split_train_test(dataset, test_size)
        if placeholder_test:
            return placeholder_test_split(dataset, path)
        return DatasetDict({"train": dataset})

    if "train" not in dataset:
        available = [str(s) for s in dataset]
        train_like = [s for s in available if s.startswith("train")]
        suggestion = (train_like or available)[0]
        raise ValueError(
            f"Dataset {path} has no 'train' split (available splits: {available}). "
            f"Append an '@split' selector to pick one, e.g. '{path}@{suggestion}'."
        )
    held_out = eval_split_name(dataset)
    if held_out not in (None, "test"):
        if is_global_main_process():
            logger.info(f"Dataset {path} has no test split; its {held_out!r} split is the test split")
        dataset["test"] = dataset.pop(held_out)
    if "test" not in dataset:
        if test_size is not None:
            return split_train_test(dataset["train"], test_size)
        if placeholder_test:
            return placeholder_test_split(dataset["train"], path)
    elif test_size is not None:
        combined = concatenate_datasets([dataset["train"], dataset["test"]])
        if is_global_main_process():
            logger.info(f"Re-split dataset {path} with test_size={test_size}")
        return split_train_test(combined, test_size)
    return dataset


def _share_within_input_scope(loaded: tuple[DatasetDict, bytes] | None, path: str) -> DatasetDict:
    """COLLECTIVE: the load rank's DatasetDict on every rank of its input scope. The pickle of memory-mapped tables
    holds paths under ``HF_DATASETS_CACHE``, whose sharing the startup probe verified, so peers open its files."""
    loading_rank = is_fs_load_rank()
    scope = None if is_input_shared_filesystem() else get_node_rank()
    by_scope = combine_across_ranks(
        (scope, loaded[1]) if loading_rank else None,
        lambda gathered: dict(entry for entry in gathered if entry is not None),
        what=f"the loads of dataset {path}",
    )
    dataset, failure = (loaded[0], None) if loading_rank else (None, None)
    if not loading_rank:
        try:
            dataset = pickle.loads(by_scope[scope])
        except BaseException as e:  # joined below, so every rank raises with it
            failure = e
    store_join_recorded_failure("shared_dataset_load", failure, f"Opening the load rank's copy of dataset {path}")
    return dataset


def _load_replicated(path: str, test_size: float | None, *, placeholder_test: bool) -> DatasetDict:
    """Loaded whole on every rank (the first fills the cache) and agreed. A Hub source loads on each scope's load rank
    alone, which hands its copy over: the others would resolve it online again, about ten requests each."""

    def load() -> DatasetDict:
        return _load_whole_dataset(path, test_size, placeholder_test=placeholder_test)

    def load_and_pickle() -> tuple[DatasetDict, bytes] | None:
        if not is_fs_load_rank():
            return None
        dataset = load()
        return dataset, pickle.dumps(dataset)

    operation_name = f"loading dataset {path}"
    if parse_dataset_source(path)[0] == "hf_hub":
        dataset = _share_within_input_scope(run_load_rank_first(load_and_pickle, operation_name), path)
    else:
        dataset = run_load_rank_first(load, operation_name)
    reject_divergent_replicas(dataset, path, replica=0, num_replicas=1)
    return dataset


def _load_sharded(
    path: str, data_parallel_rank: int, data_parallel_size: int
) -> tuple[DatasetDict, "ShardedDatasetLoader"]:
    """COLLECTIVE: joined on the c10d store, so a rank-local failure reaches every rank as the real cause and disjoint
    shards' downloads are absorbed under ``DIST_STORE_TIMEOUT_HOURS``, not the next collective's NCCL budget."""
    if is_global_main_process():
        logger.info(f"Loading sharded dataset from {path}")
        logger.info(f"  Data parallel rank: {data_parallel_rank}/{data_parallel_size}")
    loader = _sharded_dataset_loader()(dataset_path=path, dp_rank=data_parallel_rank, dp_size=data_parallel_size)
    result, failure = None, None
    try:
        result = loader.load()
    except BaseException as e:  # a KeyboardInterrupt must reach the join too, or peers hang
        failure = e
    store_join_recorded_failure("sharded_dataset_load", failure, "Sharded dataset load")
    # Keyed by split, so a split whose index only some ranks found diverges here as well.
    reject_divergent_settings(
        loader.shard_index_digests(),
        f"The shard index of {loader.dataset_path}",
        "Every rank assigns its shards off its own read of each split's shard_index.json, so ranks "
        "reading different ones (a stale per-node copy or control-file mirror, a re-prepare racing "
        "the launch) load overlapping or missing shards.",
    )
    reject_divergent_replicas(result, path, replica=data_parallel_rank, num_replicas=data_parallel_size)
    return result, loader


def is_sharded_dataset_across_ranks(path) -> bool:
    """COLLECTIVE: the per-rank S3 probe only errs toward False (a creds flake), so the agreed MAX recovers it."""
    local = isinstance(path, str) and _sharded_dataset_loader().is_sharded_dataset(path)
    return agree_probe_across_ranks(local, path, "is_sharded_dataset")


def _load_dataset_from_path(
    path: str,
    test_size: float | None,
    data_parallel_rank: int = 0,
    data_parallel_size: int = 1,
    *,
    placeholder_test: bool = True,
) -> tuple[DatasetDict, bool]:
    """``(dataset, sharded)``: this rank's shards, else the whole source with its test split (validation, a
    ``test_size`` re-split or a placeholder). ``placeholder_test=False`` leaves a train-only source train-only, for a
    corpus deciding its held-out split."""
    # No dp_size gate: a sharded layout has no root dataset_info.json, so a fall-through load crashes at dp==1.
    if is_sharded_dataset_across_ranks(path):
        _warn_test_size_ignored(path, test_size, kind="sharded")
        return _load_sharded(path, data_parallel_rank, data_parallel_size)[0], True
    return _load_replicated(path, test_size, placeholder_test=placeholder_test), False


def _content_signature(dataset: DatasetDict) -> str:
    """Content-derived until a coordinated map diverges it per rank, so a re-push with identical shapes still changes
    the forced cache keys."""
    return ",".join(f"{name}:{dataset[name]._fingerprint}" for name in sorted(dataset))


def _load_single(
    path: str,
    test_size: float | None,
    ratio: float,
    seed: int,
    data_parallel_rank: int,
    data_parallel_size: int,
    *,
    conversation_field: str,
    conversation_declared: bool,
    conversation_knob: str,
    template_columns: Mapping[str, str | None],
) -> tuple[DatasetDict, bool, str]:
    """COLLECTIVE: a checked, filtered and subset ``DatasetDict``, whether it loaded sharded, and its pre-filter
    signature."""
    ds, sharded = _load_dataset_from_path(path, test_size, data_parallel_rank, data_parallel_size)
    # Only a raw sharded load can return a partial DatasetDict (missing splits are skipped).
    reject_partial_splits(ds, path)
    content_sig = _content_signature(ds)
    declared = resolve_declared_render_columns(
        conversation_knob, conversation_field if conversation_declared else None, template_columns
    )
    with render_column_checks_across_ranks(path, sharded=sharded):
        for knob, column in declared.items():
            reject_missing_render_column(ds, path, knob, column)
    drop_empty_conversation_rows(ds, conversation_field)
    return subset_dataset_dict(ds, ratio, seed), sharded, content_sig


def _reject_empty_splits(ds: DatasetDict, sharded: bool) -> None:
    """COLLECTIVE when ``sharded``: an empty train slice on any rank raises on every rank, while the test split raises
    only when empty on all."""
    train_empty = len(ds["train"]) == 0
    if sharded:
        # Subsetting can floor one rank's slice to zero rows; peers must raise with it, not block in the test verdict.
        train_empty = not rank_consensus(not train_empty).all_ok
    if train_empty:
        raise ValueError("No training data after schema normalization. Please check your dataset.")
    if is_global_main_process():
        logger.info(f"Training data after schema normalization: {len(ds['train'])}")
        logger.info(f"Columns in training dataset: {ds['train'].column_names}")

    test_empty = len(ds["test"]) == 0
    if sharded:
        # A rank-local empty eval split is the trainer's equalization's to refuse; raising alone here strands peers.
        test_empty = rank_consensus(test_empty).all_ok
    if test_empty:
        raise ValueError("No test data after schema normalization. Please check your dataset.")
    if is_global_main_process():
        logger.info(f"Test data after schema normalization: {len(ds['test'])}")
        logger.info(f"Columns in test dataset: {ds['test'].column_names}")


def load_datasets(
    path: str | list,
    test_size: float | None,
    dataset_ratio: float | list | None,
    conversation_field: str | None = _UNDECLARED,
    seed: int = _DEFAULT_DATA_SEED,
    data_parallel_rank: int = 0,
    data_parallel_size: int = 1,
    template_columns: Mapping[str, str | None] | None = None,
    conversation_knob: str = "conversation_field",
):
    """A declared ``conversation_field`` must exist; the refusal names ``conversation_knob``, the config field the
    caller read it from (``prompt_field`` on GRPO prompt scripts). ``template_columns`` maps each template knob to the
    column it names, as :func:`~halo.data.conversation.template_column_kwargs` reads them off a config."""
    dataset_ratio = resolve_dataset_ratios(path, dataset_ratio)
    conversation_declared = conversation_field is not _UNDECLARED
    if not conversation_declared:
        conversation_field = "conversation"
    render = {
        "conversation_field": conversation_field,
        "conversation_declared": conversation_declared,
        "conversation_knob": conversation_knob,
        "template_columns": template_columns or {},
    }
    # No outer barrier: _load_dataset_from_path coordinates the downloads and the rest is rank-deterministic.
    if isinstance(path, list):
        # Each entry loads fully: the list is sharded once as a whole, so a DP slice of a sharded entry loses data.
        loaded = [_load_dataset_from_path(entry, test_size, placeholder_test=False) for entry in path]
        content_sig = ",".join(_content_signature(entry_ds) for entry_ds, _ in loaded)
        ds, sharded = build_corpus(path, loaded, dataset_ratio, seed, **render), False
    else:
        ds, sharded, content_sig = _load_single(
            path, test_size, dataset_ratio, seed, data_parallel_rank, data_parallel_size, **render
        )
    _reject_empty_splits(ds, sharded)

    # HF's own fingerprints diverge between writer and loader ranks, breaking downstream cache keys.
    path_repr = ",".join(path) if isinstance(path, list) else str(path)
    ratio_repr = ",".join([str(r) for r in dataset_ratio]) if isinstance(dataset_ratio, list) else str(dataset_ratio)
    # The schema too: the content signature is read before a corpus pins the declared columns an unpinned load drops.
    schema_sig = ",".join(f"{name}:{ds[name].features}" for name in sorted(ds))
    meta = (
        f"{path_repr}|{test_size}|{ratio_repr}|{seed}|{len(ds['train'])}|{len(ds['test'])}"
        f"|{conversation_field}|{content_sig}|{schema_sig}"
    )
    # Equal-length shards would otherwise stamp identical keys and load rank 0's mapped shard.
    if sharded:
        meta += f"|dp{data_parallel_rank}/{data_parallel_size}"
    base_fp = hashlib.md5(meta.encode()).hexdigest()
    ds["train"]._fingerprint = f"{base_fp}-train"
    ds["test"]._fingerprint = f"{base_fp}-test"
    stamp_cache_key(ds["train"], f"loaded_{base_fp}_train")
    stamp_cache_key(ds["test"], f"loaded_{base_fp}_test")

    return ds


def share_s3_control_files(path: str | list) -> None:
    """COLLECTIVE: read each S3 source's control files once for the launch; later probes read none on other ranks."""
    for entry in path if isinstance(path, list) else [path]:
        source_type, bucket, key = parse_dataset_source(entry)
        if source_type == "s3":
            control_keys = [
                s3_object_key(key, METADATA_FILE),
                *(s3_object_key(key, split, SHARD_INDEX_FILE) for split in TRAIN_TEST_SPLITS),
            ]
            _share_control_files()(bucket, control_keys)


def is_presharded_dataset_load_across_ranks(path, data_parallel_size: int) -> bool:
    """COLLECTIVE: whether ``path`` gives each of several DP ranks a disjoint slice, which trainers pass as
    ``dataset_presharded`` so the DataLoader does not re-shard."""
    return data_parallel_size > 1 and isinstance(path, str) and is_sharded_dataset_across_ranks(path)


def load_preprocessed_dataset(
    path: str,
    data_parallel_rank: int = 0,
    data_parallel_size: int = 1,
) -> DatasetDict:
    """Pass the DATA-PARALLEL rank/size: CP/TP-group siblings share data, EP ranks (orthogonal to DP) do not."""
    if parse_dataset_source(path)[0] == "hf_hub":
        reject_ambiguous_hub_source(path)
        # Refused on every rank alike. ``load_dataset`` infers the Json builder from the saved tree's ``state.json``
        # and would return those as rows.
        raise ValueError(
            f"Pre-processed dataset {path} is on the Hub, which training does not read in place. "
            f"Download it (hf download {hub_repo_id(path)} --repo-type dataset --local-dir <dir>) "
            f"and point dataset at <dir>."
        )

    sharded = is_sharded_dataset_across_ranks(path)
    # Joined: a per-node copy without its stamp would raise here alone and strand its peers in the consensus below.
    with barrier_on_exit(f"Reading the {METADATA_FILE} of {path}"):
        recorded_shards = load_preprocessed_metadata(path).num_shards
    # A copy that adds files without removing the old ones (hf download --local-dir, rsync without --delete, an upload
    # over an earlier bake) leaves one bake's shard index beside another's rows and stamp; the index decides the load.
    if not rank_consensus((recorded_shards > 1) == sharded).all_ok:
        raise ValueError(
            f"The pre-processed dataset at {path} {'has' if sharded else 'has no readable'} {SHARD_INDEX_FILE} while its "
            f"{METADATA_FILE} records num_shards={recorded_shards} (on at least one rank): the directory mixes two "
            f"bakes, and loading it would train the other bake's rows. Fetch the dataset into an empty directory, or "
            f"re-publish it with prepare_dataset.py --overwrite."
        )
    if sharded:
        ds, loader = _load_sharded(path, data_parallel_rank, data_parallel_size)
        # The shard index gives every rank the same global verdict; per-rank emptiness is the trainer's.
        totals = {split: loader.total_examples(split) for split in TRAIN_TEST_SPLITS if split in ds}
    else:
        ds = _load_replicated(path, test_size=None, placeholder_test=True)
        # Non-sharded data is replica-identical, so a local empty split is globally empty.
        totals = {split: len(ds[split]) for split in TRAIN_TEST_SPLITS if split in ds}

    # The sharded loader skips missing splits; without this the consumer dies on ds["test"] later.
    reject_partial_splits(ds, path)
    empty = sorted(split for split, total in totals.items() if total == 0)
    if empty:
        raise ValueError(
            f"No data in the {empty} split(s) of the pre-processed dataset at {path}: they exist but "
            f"hold zero examples. Re-preprocess with non-empty splits (check test_size and the "
            f"preprocessing filters)."
        )
    return ds


def load_datasets_auto(
    path: str | list,
    test_size: float | None,
    dataset_ratio: float | list | None,
    conversation_field: str | None = _UNDECLARED,
    seed: int = _DEFAULT_DATA_SEED,
    data_parallel_rank: int = 0,
    data_parallel_size: int = 1,
    template_columns: Mapping[str, str | None] | None = None,
) -> tuple[DatasetDict, bool]:
    """``(DatasetDict, is_preprocessed)``. Pass the DATA-PARALLEL rank/size, so CP/TP-group siblings share shards."""
    # Cross-rank agreed: a transient S3 error must not split ranks onto the raw and preprocessed paths.
    preprocessed = isinstance(path, str) and agree_input_probe_across_ranks(
        lambda: is_preprocessed_dataset(path), path, "is_preprocessed_dataset"
    )
    if preprocessed:
        if is_global_main_process():
            logger.info(f"Detected pre-processed dataset at {path}")
        _warn_test_size_ignored(path, test_size, kind="pre-processed")
        if resolve_dataset_ratios(path, dataset_ratio) != 1:
            raise ValueError(
                f"dataset_ratio={dataset_ratio} cannot apply to the pre-processed dataset at {path}: its rows were "
                f"fixed when the dataset was prepared, and the run would train all of them. Unset dataset_ratio, or "
                f"subset the source before preparing it."
            )
        return load_preprocessed_dataset(path, data_parallel_rank, data_parallel_size), True

    ds = load_datasets(
        path=path,
        test_size=test_size,
        dataset_ratio=dataset_ratio,
        conversation_field=conversation_field,
        seed=seed,
        data_parallel_rank=data_parallel_rank,
        data_parallel_size=data_parallel_size,
        template_columns=template_columns,
    )
    return ds, False
