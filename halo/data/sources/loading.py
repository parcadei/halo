"""Dataset loading from S3, the Hub or local disk into the train/test ``DatasetDict`` a trainer reads."""

import array
import hashlib
import mmap
import os
import pickle
import struct
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, NamedSplit, concatenate_datasets, load_dataset, load_from_disk
from datasets.table import InMemoryTable

try:
    import xxhash
except ImportError:
    xxhash = None

from halo.data.pipeline.coordinated_map import datasets_cache_dir, run_load_rank_first
from halo.data.pipeline.map_cache_key import stamp_cache_key
from halo.data.preprocessed.metadata import is_preprocessed_dataset, load_preprocessed_metadata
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
from halo.data.sources.s3_dataset_store import load_dataset_from_s3_uri, share_control_files
from halo.data.sources.sharded_dataset import ShardedDatasetLoader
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
_PARQUET_INT32_MAX = (1 << 31) - 1
_PARQUET_CODEC_MAP: dict[str, str | None] = {
    "SNAPPY": "snappy",
    "ZSTD": "zstd",
    "GZIP": "gzip",
    "UNCOMPRESSED": None,
}
_UNPACK_U32 = struct.Struct("<I").unpack_from
_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_CGROUP_UNLIMITED_BYTES = 1 << 60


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
        try:
            if os.path.getsize(path) == 0:
                return xxhash.xxh3_128(b"").hexdigest()
            with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return xxhash.xxh3_128(mm).hexdigest()
        except (OSError, ValueError):
            pass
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
                if not is_large and cur + length > _PARQUET_INT32_MAX:
                    _flush()
                parts_append(val)
                cur += length
                offs_append(cur)
                chunk_rows += 1

    _flush()
    return pa.chunked_array(chunks, type=arrow_type) if chunks else pa.chunked_array([], type=arrow_type)


def _try_read_parquet_parallel_pages(path: str, file_mm: mmap.mmap) -> tuple[pa.Table, str] | None:
    """Decode single-row-group large non-null string columns across CPU cores via PyArrow's GIL-free codecs."""
    cpus = max(1, available_cpu_count())
    if cpus <= 1:
        return None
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
    decomp_buckets: list[list[tuple[int, int, pa.Buffer]]] = []
    raw_by_spec: list[list[pa.Buffer | None]] = []
    try:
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
                    start = (
                        col_meta.dictionary_page_offset if col_meta.has_dictionary_page else col_meta.data_page_offset
                    )
                    end = start + col_meta.total_compressed_size
                    pages = _scan_parquet_column_pages(mv, start, end, meta.num_rows)
                    if pages is not None:
                        parallel_specs.append(
                            (idx, field.name, codec_name, is_large_str, pq_col.max_definition_level == 1, pages)
                        )
                        continue
            other_col_names.append(field.name)

        if not parallel_specs:
            return None

        # Flatten all page decompression tasks across eligible columns into one GIL-free C++ pool.
        flat_tasks: list[tuple[int, int, str | None, int, int, int]] = []
        for spec_idx, (_, _, codec_name, _, _, pages) in enumerate(parallel_specs):
            for page_idx, (hdr, s, e) in enumerate(pages):
                flat_tasks.append((spec_idx, page_idx, codec_name, s, e, int(hdr[1])))

        n_workers = min(cpus, len(flat_tasks))
        buckets = [flat_tasks[i::n_workers] for i in range(n_workers)]

        def _decompress_bucket(
            items: list[tuple[int, int, str | None, int, int, int]],
        ) -> list[tuple[int, int, pa.Buffer]]:
            codecs: dict[str, pa.Codec] = {}
            out: list[tuple[int, int, pa.Buffer]] = []
            for spec_idx, page_idx, cname, s, e, uncomp in items:
                slice_mv = mv[s:e]
                try:
                    if cname is None:
                        out.append((spec_idx, page_idx, pa.py_buffer(slice_mv.tobytes())))
                    else:
                        codec = codecs.get(cname)
                        if codec is None:
                            codec = pa.Codec(cname)
                            codecs[cname] = codec
                        out.append((spec_idx, page_idx, codec.decompress(pa.py_buffer(slice_mv), uncomp)))
                finally:
                    slice_mv.release()
            return out

        with ThreadPoolExecutor(max_workers=cpus) as pool:
            fp_future = pool.submit(_parquet_content_fingerprint_from_mm, file_mm)
            other_future = (
                pool.submit(pq.read_table, path, columns=other_col_names, use_threads=True, memory_map=True)
                if other_col_names
                else None
            )
            decomp_futures = [pool.submit(_decompress_bucket, bucket) for bucket in buckets]
            decomp_buckets = [fut.result() for fut in decomp_futures]
            other_table = other_future.result() if other_future is not None else None
            fingerprint = fp_future.result()

        raw_by_spec = [[None] * len(spec[5]) for spec in parallel_specs]
        for bucket_out in decomp_buckets:
            for spec_idx, page_idx, buf in bucket_out:
                raw_by_spec[spec_idx][page_idx] = buf

        decoded_cols: dict[str, pa.ChunkedArray] = {}
        for spec_idx, (_, col_name, _, is_large, has_def, pages) in enumerate(parallel_specs):
            chunked = _unpack_string_column_pages(
                pages,
                raw_by_spec[spec_idx],  # type: ignore[arg-type]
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


def _load_local_parquet(path: str) -> DatasetDict:
    """Read a local Parquet file via parallel page decode or PyArrow overlapped with its content fingerprint."""
    _clamp_pyarrow_threads()
    file_size = os.path.getsize(path)
    if file_size >= _MIN_PARALLEL_PARQUET_COL_BYTES:
        try:
            with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                parallel_result = _try_read_parquet_parallel_pages(path, mm)
                if parallel_result is not None:
                    table, fingerprint = parallel_result
                    return DatasetDict(
                        {"train": Dataset(InMemoryTable(table), split=NamedSplit("train"), fingerprint=fingerprint)}
                    )
        except (OSError, ValueError):
            pass
    with ThreadPoolExecutor(max_workers=1) as pool:
        fp_future = pool.submit(_parquet_content_fingerprint, path)
        table = pq.read_table(path, use_threads=True, memory_map=True)
        fingerprint = fp_future.result()
    return DatasetDict({"train": Dataset(InMemoryTable(table), split=NamedSplit("train"), fingerprint=fingerprint)})


def load_dataset_from_source(path: str) -> Dataset | DatasetDict:
    """S3 URI, Hub (``id:config`` suffix) or local path, auto-detected."""
    source_type, _bucket, key = parse_dataset_source(path)

    if source_type == "s3":
        if is_global_main_process():
            logger.info(f"Loading dataset from S3: {path}")
        return load_dataset_from_s3_uri(path, keep_in_memory=False)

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
) -> tuple[DatasetDict, ShardedDatasetLoader]:
    """COLLECTIVE: joined on the c10d store, so a rank-local failure reaches every rank as the real cause and disjoint
    shards' downloads are absorbed under ``DIST_STORE_TIMEOUT_HOURS``, not the next collective's NCCL budget."""
    if is_global_main_process():
        logger.info(f"Loading sharded dataset from {path}")
        logger.info(f"  Data parallel rank: {data_parallel_rank}/{data_parallel_size}")
    loader = ShardedDatasetLoader(dataset_path=path, dp_rank=data_parallel_rank, dp_size=data_parallel_size)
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
    local = isinstance(path, str) and ShardedDatasetLoader.is_sharded_dataset(path)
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
            share_control_files(bucket, control_keys)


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
