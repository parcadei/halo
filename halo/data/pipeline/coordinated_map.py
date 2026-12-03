"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import array
import bisect
import contextlib
import functools
import hashlib
import inspect
import io
import logging
import os
import selectors
import shutil
import signal
import struct
import sys
import types
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint
from datasets.table import InMemoryTable
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_bfd, _pack_wrapped

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_PickledOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


class _PickledOnceCallable:
    """A multi-worker map callable that pickles itself once: ``datasets`` pickles the callable into each task serially,
    about a second each for a captured tokenizer. ``cache_key`` rides along so the fingerprint ``datasets`` takes of
    the bytes, which hold no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _map_with_columns_by_split(
    dataset: DatasetDict,
    fn: Callable,
    *,
    remove_columns: dict[str, list[str]],
    cache_file_names: dict[str, str],
    **map_kwargs,
) -> DatasetDict:
    """``DatasetDict.map`` per split, not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type column
    into JSON where ``DatasetDict.map`` raises."""
    return DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fn, remove_columns=remove_columns[name], cache_file_names={name: cache_file_names[name]}, **map_kwargs
            )[name]
            for name, split in dataset.items()
        }
    )


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    cache_file_name = map_cache_file_name(operation, fn, dataset, desc, op_kwargs, cache_key_extras=cache_key_extras)
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    run_operation = getattr(dataset, operation)
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            run_operation = functools.partial(_map_with_columns_by_split, dataset)
            op_kwargs = {**op_kwargs, "remove_columns": by_split}

    return coordinated_dataset_operation(
        lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs),
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _PACK_BATCH_ROWS], seq_length) for start in starts])


# Preserves test monkeypatching of ``_pack_batches``: the in-memory path runs only while it is unmodified.
_DEFAULT_PACK_BATCHES = _pack_batches
# Cap threaded packing below Python GIL futex saturation (benchmarks plateau at 4 threads).
_MAX_IN_MEMORY_PACK_WORKERS = 4
# Keeps the pre-loaded 4-byte task queue within POSIX PIPE_BUF (4096 bytes) so writes before fork never block.
_MAX_PACK_TASK_PIPE_ITEMS = 1024
# Coalesce multi-chunk packed tables past this threshold so ``save_to_disk`` writes large contiguous Arrow batches.
_PACK_COALESCE_CHUNK_THRESHOLD = 16
_PACK_TASK_ID_STRUCT = struct.Struct("<i")
# Framing header for each forked pack result: (task_id, payload_nbytes); task_id=-1 signals error.
_PACK_HEADER_STRUCT = struct.Struct("<iQ")
_PACK_MAX_ERROR_BYTES = 4000
_PACK_MISSING_TASK = object()
_FAST_BFD_INT32_MAX = (1 << 31) - 1
# Benchmarks on 100k FineWeb-Edu docs peak at 8 GIL-free NumPy gather threads (77 ms vs 201 ms single-threaded).
_MAX_FAST_BFD_GATHER_WORKERS = 8


def plan_bfd_batch(trunc_lens: np.ndarray, seq_length: int) -> tuple[list[list[int]], list[int]]:
    """Exact TRL best-fit-decreasing bin assignment over positive truncated document lengths ``<= seq_length``."""
    order = np.argsort(-trunc_lens, kind="stable")
    sorted_lens = trunc_lens[order].tolist()
    sorted_idx = order.tolist()

    active_spaces: list[int] = []
    space_to_bins: dict[int, deque[int]] = defaultdict(deque)
    bins_ids: list[list[int]] = []
    bins_len: list[int] = []

    for length, idx in zip(sorted_lens, sorted_idx, strict=True):
        if length == seq_length:
            bins_ids.append([idx])
            bins_len.append(seq_length)
            continue
        pos = bisect.bisect_left(active_spaces, length)
        if pos < len(active_spaces):
            space = active_spaces[pos]
            queue = space_to_bins[space]
            bin_idx = queue.popleft()
            if not queue:
                del active_spaces[pos]
            bins_ids[bin_idx].append(idx)
            bins_len[bin_idx] += length
            remaining = space - length
        else:
            bin_idx = len(bins_ids)
            bins_ids.append([idx])
            bins_len.append(length)
            remaining = seq_length - length
        if remaining > 0:
            rem_queue = space_to_bins[remaining]
            if not rem_queue:
                bisect.insort(active_spaces, remaining)
            rem_queue.append(bin_idx)
    return bins_ids, bins_len


def plan_bfd_batch_flat(trunc_lens: np.ndarray, seq_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GC-free exact TRL BFD bin assignment returning flat ``int32`` ``(flat_idx, bin_counts, bins_len)`` arrays."""
    n = len(trunc_lens)
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    order = np.argsort(-trunc_lens, kind="stable").astype(np.int32, copy=False)
    sorted_lens = trunc_lens[order].tolist()

    # Intrusive singly-linked FIFO queues over array.array avoid per-bin list and per-space deque GC container churn.
    active_spaces: list[int] = []
    q_head: dict[int, int] = {}
    q_tail: dict[int, int] = {}
    bin_qnext = array.array("i")
    bins_len = array.array("i")
    doc_bin = array.array("i", [0]) * n
    num_bins = 0
    bisect_left = bisect.bisect_left
    insort = bisect.insort
    bins_len_append = bins_len.append
    bin_qnext_append = bin_qnext.append

    for i, length in enumerate(sorted_lens):
        if length >= seq_length:
            doc_bin[i] = num_bins
            bins_len_append(length)
            bin_qnext_append(-1)
            num_bins += 1
            continue
        pos = bisect_left(active_spaces, length)
        if pos < len(active_spaces):
            space = active_spaces[pos]
            bin_idx = q_head[space]
            nxt = bin_qnext[bin_idx]
            if nxt == -1:
                del q_head[space]
                del q_tail[space]
                del active_spaces[pos]
            else:
                q_head[space] = nxt
            doc_bin[i] = bin_idx
            bins_len[bin_idx] += length
            remaining = space - length
        else:
            bin_idx = num_bins
            num_bins += 1
            doc_bin[i] = bin_idx
            bins_len_append(length)
            bin_qnext_append(-1)
            remaining = seq_length - length
        if remaining > 0:
            bin_qnext[bin_idx] = -1
            tail = q_tail.get(remaining)
            if tail is None:
                q_head[remaining] = bin_idx
                q_tail[remaining] = bin_idx
                insort(active_spaces, remaining)
            else:
                bin_qnext[tail] = bin_idx
                q_tail[remaining] = bin_idx

    doc_bin_arr = np.asarray(doc_bin, dtype=np.int32)
    # Stable argsort over bin_idx preserves exact within-bin insertion order from the descending-length loop.
    flat_idx = order[np.argsort(doc_bin_arr, kind="stable")]
    bin_counts = np.bincount(doc_bin_arr, minlength=num_bins).astype(np.int32, copy=False)
    bins_len_arr = np.array(bins_len, dtype=np.int32)
    return flat_idx, bin_counts, bins_len_arr


def _supports_fast_bfd_table(table: pa.Table, seq_length: int) -> bool:
    """Whether every column of ``table`` is a non-null integer list eligible for vectorized BFD packing."""
    if seq_length <= 0 or table.num_columns == 0:
        return False
    for column in table.columns:
        col_type = column.type
        if not (pa.types.is_list(col_type) or pa.types.is_large_list(col_type)):
            return False
        if not pa.types.is_integer(col_type.value_type) or column.null_count != 0:
            return False
    return True


def _empty_bfd_batch_table(names: list[str], col_types: list[pa.DataType]) -> pa.Table:
    """Zero-row Arrow table matching TRL ``_pack_bfd`` output schema for an all-empty input batch."""
    seq_val_type = pa.int64() if pa.types.is_large_list(col_types[0]) else pa.int32()
    arrays = [pa.array([], type=col_type) for col_type in col_types]
    arrays.append(pa.array([], type=pa.list_(seq_val_type)))
    return pa.Table.from_arrays(arrays, names=[*names, "seq_lengths"])


def _extract_batch_column_buffers(col: pa.Array) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(rel_offsets, values)`` views for a single non-null integer list array, or ``None`` if values have nulls."""
    if col.null_count != 0:
        return None
    offs = col.offsets.to_numpy(zero_copy_only=False)
    base = int(offs[0])
    end = int(offs[-1])
    sliced_vals = col.values.slice(base, end - base)
    if sliced_vals.null_count != 0:
        return None
    return offs - base, sliced_vals.to_numpy(zero_copy_only=False)


def _materialize_fast_bfd_batch(plan: tuple[Any, ...]) -> pa.Table:
    """Gather all columns of one planned BFD batch into a single packed Arrow table (releases the GIL in NumPy)."""
    names, col_types, col_buffers, bins_ids, bins_len, trunc_lens, valid_idx = plan
    if not bins_ids:
        return _empty_bfd_batch_table(names, col_types)

    n_valid = len(trunc_lens)
    flat_order = np.fromiter((idx for bin_ids in bins_ids for idx in bin_ids), dtype=np.int32, count=n_valid)
    src_rows = valid_idx[flat_order] if valid_idx is not None else flat_order
    packed_lengths = trunc_lens[flat_order]
    total_tokens = int(packed_lengths.sum())

    use_int64_idx = total_tokens > _FAST_BFD_INT32_MAX or any(
        len(vals) > _FAST_BFD_INT32_MAX for _, vals in col_buffers
    )
    idx_dtype = np.int64 if use_int64_idx else np.int32
    lens_idx = packed_lengths.astype(idx_dtype, copy=False)
    dst_ends = np.cumsum(lens_idx, dtype=idx_dtype)
    dst_starts = dst_ends - lens_idx
    pos_arange = np.arange(total_tokens, dtype=idx_dtype)

    out_arrays: list[pa.Array] = []
    for col_type, (rel_offs, vals) in zip(col_types, col_buffers, strict=True):
        src_starts = rel_offs[:-1][src_rows].astype(idx_dtype, copy=False)
        gather_idx = pos_arange - np.repeat(dst_starts - src_starts, lens_idx)
        gathered = vals[gather_idx]
        is_large = pa.types.is_large_list(col_type)
        off_dtype = np.int64 if is_large else np.int32
        row_offs = np.empty(len(bins_len) + 1, dtype=off_dtype)
        row_offs[0] = 0
        np.cumsum(bins_len, dtype=off_dtype, out=row_offs[1:])
        list_cls = pa.LargeListArray if is_large else pa.ListArray
        out_arrays.append(list_cls.from_arrays(pa.array(row_offs), pa.array(gathered, type=col_type.value_type)))

    seq_val_type = pa.int64() if pa.types.is_large_list(col_types[0]) else pa.int32()
    seq_offs = np.empty(len(bins_ids) + 1, dtype=np.int32)
    seq_offs[0] = 0
    np.cumsum([len(bin_ids) for bin_ids in bins_ids], dtype=np.int32, out=seq_offs[1:])
    seq_vals = pa.array(packed_lengths.astype(seq_val_type.to_pandas_dtype(), copy=False), type=seq_val_type)
    out_arrays.append(pa.ListArray.from_arrays(pa.array(seq_offs, type=pa.int32()), seq_vals))
    return pa.Table.from_arrays(out_arrays, names=[*names, "seq_lengths"])


def _try_fast_pack_bfd_in_memory(
    arrow_rows: Dataset,
    starts: Sequence[int],
    seq_length: int,
    num_proc: int,
) -> list[pa.Table] | None:
    """Vectorized in-memory BFD matching TRL ``_pack_bfd`` without a 2nd fork or IPC pipes; ``None`` falls back."""
    plans: list[tuple[Any, ...]] = []
    for start in starts:
        batch = arrow_rows[start : start + _PACK_BATCH_ROWS]
        if any(col.num_chunks != 1 for col in batch.columns):
            batch = batch.combine_chunks()
        names = list(batch.column_names)
        col_types = [col.type for col in batch.columns]
        col_buffers: list[tuple[np.ndarray, np.ndarray]] = []
        for col in batch.columns:
            extracted = _extract_batch_column_buffers(col.chunks[0])
            if extracted is None:
                return None
            col_buffers.append(extracted)
        base_lens = np.diff(col_buffers[0][0])
        for rel_offs, _ in col_buffers[1:]:
            if not np.array_equal(np.diff(rel_offs), base_lens):
                return None
        non_empty = base_lens > 0
        if np.all(non_empty):
            valid_idx = None
            valid_lens = base_lens
        else:
            valid_idx = np.nonzero(non_empty)[0].astype(np.int32)
            valid_lens = base_lens[valid_idx]
        if len(valid_lens) == 0:
            return None
        trunc_lens = np.minimum(valid_lens, seq_length)
        batch_tokens = int(trunc_lens.sum())
        if batch_tokens > _FAST_BFD_INT32_MAX and any(not pa.types.is_large_list(t) for t in col_types):
            return None
        bins_ids, bins_len = plan_bfd_batch(trunc_lens, seq_length)
        plans.append((names, col_types, col_buffers, bins_ids, bins_len, trunc_lens, valid_idx))

    gather_workers = max(1, min(_MAX_FAST_BFD_GATHER_WORKERS, num_proc, len(plans)))
    if _maps_in_workers(gather_workers) and len(plans) > 1:
        with ThreadPoolExecutor(max_workers=gather_workers) as pool:
            return list(pool.map(_materialize_fast_bfd_batch, plans))
    return [_materialize_fast_bfd_batch(plan) for plan in plans]


def _write_all_fd(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write every byte of ``data`` to blocking file descriptor ``fd``."""
    view = memoryview(data).cast("B")
    sent = 0
    total = len(view)
    while sent < total:
        written = os.write(fd, view[sent:])
        if written <= 0:
            raise OSError("short write to packing worker pipe")
        sent += written


def _read_exact_fd(fd: int, n: int) -> bytes:
    """Read exactly ``n`` bytes from blocking ``fd``; returns ``b""`` on clean EOF before any byte."""
    first = os.read(fd, n)
    if not first or len(first) == n:
        return first
    buf = bytearray(first)
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError(f"truncated packing task read ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


def _build_pack_task_ranges(num_batches: int) -> list[tuple[int, int]]:
    """Contiguous ``(lo, hi)`` batch-index ranges, capped at ``_MAX_PACK_TASK_PIPE_ITEMS`` so the task pipe never blocks."""
    if num_batches <= _MAX_PACK_TASK_PIPE_ITEMS:
        return [(idx, idx + 1) for idx in range(num_batches)]
    base, rem = divmod(num_batches, _MAX_PACK_TASK_PIPE_ITEMS)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for idx in range(_MAX_PACK_TASK_PIPE_ITEMS):
        size = base + (1 if idx < rem else 0)
        ranges.append((pos, pos + size))
        pos += size
    return ranges


def _serialize_pack_task(res_w: int, task_id: int, table: pa.Table) -> None:
    """Serialize ``table`` to an Arrow IPC stream buffer and stream ``(task_id, nbytes) + bytes`` to ``res_w``."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    raw_buf = sink.getvalue()
    _write_all_fd(res_w, _PACK_HEADER_STRUCT.pack(task_id, len(raw_buf)))
    if len(raw_buf):
        _write_all_fd(res_w, memoryview(raw_buf))


def _send_pack_error(res_w: int, exc: BaseException) -> None:
    """Best-effort error frame write from a packing worker before exiting non-zero."""
    err_bytes = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")[:_PACK_MAX_ERROR_BYTES]
    with contextlib.suppress(OSError):
        _write_all_fd(res_w, _PACK_HEADER_STRUCT.pack(-1, len(err_bytes)))
        if err_bytes:
            _write_all_fd(res_w, err_bytes)


def _run_pack_worker(
    task_r: int,
    res_w: int,
    task_ranges: list[tuple[int, int]],
    starts: Sequence[int],
    arrow_rows: Dataset,
    seq_length: int,
    packer: Callable[[pa.Table, int], pa.Table],
) -> None:
    """Child loop pulling batch task IDs from ``task_r``, packing exact TRL batches, and streaming Arrow IPC."""
    try:
        while True:
            raw_id = _read_exact_fd(task_r, _PACK_TASK_ID_STRUCT.size)
            if not raw_id:
                break
            (task_id,) = _PACK_TASK_ID_STRUCT.unpack(raw_id)
            lo, hi = task_ranges[task_id]
            if hi - lo == 1:
                start = starts[lo]
                chunk = packer(arrow_rows[start : start + _PACK_BATCH_ROWS], seq_length)
            else:
                parts = [
                    packer(arrow_rows[starts[i] : starts[i] + _PACK_BATCH_ROWS], seq_length) for i in range(lo, hi)
                ]
                non_empty_parts = [part for part in parts if part.num_rows > 0]
                chunk = pa.concat_tables(non_empty_parts) if non_empty_parts else parts[0]
            _serialize_pack_task(res_w, task_id, chunk)
    except BaseException as exc:
        _send_pack_error(res_w, exc)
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


class _PackPipeReader:
    """Non-blocking state machine draining framed Arrow IPC tables from one packing worker pipe."""

    def __init__(self, fd: int, num_tasks: int) -> None:
        os.set_blocking(fd, False)
        self.fd = fd
        self._fio = io.FileIO(fd, "rb", closefd=False)
        self._num_tasks = num_tasks
        self._phase = "header"
        self._hdr_buf = bytearray(_PACK_HEADER_STRUCT.size)
        self._hdr_mv = memoryview(self._hdr_buf)
        self._pos = 0
        self._task_id = 0
        self._payload_nbytes = 0
        self._payload_buf: bytearray | None = None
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
                        f"Packing worker pipe closed mid-header ({self._pos}/{_PACK_HEADER_STRUCT.size} bytes)"
                    )
                self._pos += n
                if self._pos < _PACK_HEADER_STRUCT.size:
                    continue
                task_id, payload_nbytes = _PACK_HEADER_STRUCT.unpack(self._hdr_buf)
                self._pos = 0
                if task_id == -1:
                    if payload_nbytes == 0:
                        raise RuntimeError("Packing worker failed with an empty error message")
                    self._payload_nbytes = payload_nbytes
                    self._payload_buf = bytearray(payload_nbytes)
                    self._active_mv = memoryview(self._payload_buf)
                    self._phase = "error"
                    continue
                if not (0 <= task_id < self._num_tasks) or payload_nbytes == 0:
                    raise RuntimeError(
                        f"Packing worker sent invalid header (task_id={task_id}, payload_nbytes={payload_nbytes})"
                    )
                self._task_id = task_id
                self._payload_nbytes = payload_nbytes
                self._payload_buf = bytearray(payload_nbytes)
                self._active_mv = memoryview(self._payload_buf)
                self._phase = "payload"
            elif self._phase == "payload":
                n = self._fio.readinto(self._active_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    raise RuntimeError(
                        f"Packing worker pipe closed mid-payload for task {self._task_id} "
                        f"({self._pos}/{self._payload_nbytes} bytes)"
                    )
                self._pos += n
                if self._pos < self._payload_nbytes:
                    continue
                self._active_mv.release()
                self._active_mv = None
                self._pos = 0
                results[self._task_id] = pa.ipc.open_stream(pa.py_buffer(self._payload_buf)).read_all()
                self._payload_buf = None
                self._phase = "header"
            else:
                n = self._fio.readinto(self._active_mv[self._pos :])
                if n is None:
                    return False
                if n == 0:
                    msg = bytes(self._payload_buf[: self._pos]).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Packing worker failed: {msg}")
                self._pos += n
                if self._pos == self._payload_nbytes:
                    msg = bytes(self._payload_buf).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Packing worker failed: {msg}")

    def close(self) -> None:
        """Release active buffer views and close the wrapper (caller owns the underlying fd)."""
        if self._active_mv is not None:
            self._active_mv.release()
            self._active_mv = None
        self._hdr_mv.release()
        self._fio.close()


def _drain_pack_pipes(fds: list[int], num_tasks: int) -> list[pa.Table]:
    """Concurrently drain ``fds`` via ``selectors.DefaultSelector`` into exact ``0 .. num_tasks - 1`` order."""
    results: list[Any] = [_PACK_MISSING_TASK] * num_tasks
    readers: dict[int, _PackPipeReader] = {}
    selector = selectors.DefaultSelector()
    try:
        for fd in fds:
            reader = _PackPipeReader(fd, num_tasks)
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
    if any(item is _PACK_MISSING_TASK for item in results):
        missing = sum(1 for item in results if item is _PACK_MISSING_TASK)
        raise RuntimeError(f"Packing worker pool finished with {missing}/{num_tasks} missing task(s)")
    return results


def _reap_pack_workers(pids: list[int], *, terminate: bool) -> list[tuple[int, int]]:
    """Wait for every forked packing worker pid, terminating stragglers on abort; returns non-zero statuses."""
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


def _pack_forked(
    arrow_rows: Dataset,
    starts: Sequence[int],
    seq_length: int,
    packer: Callable[[pa.Table, int], pa.Table],
    num_proc: int,
) -> list[pa.Table]:
    """Pack ``starts`` across copy-on-write forked workers sharing ``arrow_rows`` without pickling."""
    task_ranges = _build_pack_task_ranges(len(starts))
    num_tasks = len(task_ranges)
    num_workers = min(num_proc, num_tasks)
    task_payload = struct.pack(f"<{num_tasks}i", *range(num_tasks))

    task_r, task_w = os.pipe()
    pids: list[int] = []
    res_fds: list[int] = []
    aborted = False
    worker_failures: list[tuple[int, int]] = []
    try:
        _write_all_fd(task_w, task_payload)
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
                        _run_pack_worker(task_r, res_w, task_ranges, starts, arrow_rows, seq_length, packer)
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

        packed_chunks = _drain_pack_pipes(res_fds, num_tasks)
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
        worker_failures = _reap_pack_workers(pids, terminate=aborted)

    if worker_failures:
        pid, status = worker_failures[0]
        raise RuntimeError(f"Packing worker pid {pid} exited abnormally (wait status {status})")
    return packed_chunks


def _pack_in_memory(
    documents: Dataset,
    seq_length: int,
    strategy: str,
    split: str,
    num_proc: int,
    cache_file_name: str,
) -> Dataset:
    """Pack ``documents`` in ``_PACK_BATCH_ROWS`` chunks without pickling an ``InMemoryTable`` to workers."""
    total_rows = len(documents)
    if not total_rows:
        raise ValueError(f"Cannot pack the {split} split: it has no rows.")
    packer = _TRL_PACKERS[strategy]
    arrow_rows = documents.with_format("arrow")
    starts = range(0, total_rows, _PACK_BATCH_ROWS)

    def _pack_one(start: int) -> pa.Table:
        return packer(arrow_rows[start : start + _PACK_BATCH_ROWS], seq_length)

    packed_chunks: list[pa.Table] | None = None
    if strategy == "bfd" and _supports_fast_bfd_table(documents.data, seq_length):
        packed_chunks = _try_fast_pack_bfd_in_memory(arrow_rows, starts, seq_length, num_proc)
    if packed_chunks is None:
        use_fork = (
            sys.platform.startswith("linux") and hasattr(os, "fork") and _maps_in_workers(num_proc) and len(starts) > 1
        )
        if use_fork:
            packed_chunks = _pack_forked(arrow_rows, starts, seq_length, packer, num_proc)
        else:
            workers = max(1, min(_MAX_IN_MEMORY_PACK_WORKERS, num_proc, len(starts)))
            if _maps_in_workers(workers) and len(starts) > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    packed_chunks = list(pool.map(_pack_one, starts))
            else:
                packed_chunks = [_pack_one(start) for start in starts]
    non_empty = [chunk for chunk in packed_chunks if chunk.num_rows > 0]
    packed_table = pa.concat_tables(non_empty) if non_empty else packed_chunks[0]
    if (
        packed_table.num_columns > 0
        and max(col.num_chunks for col in packed_table.columns) > _PACK_COALESCE_CHUNK_THRESHOLD
    ):
        with contextlib.suppress(pa.ArrowCapacityError):
            packed_table = packed_table.combine_chunks()
    fingerprint = hashlib.md5(cache_file_name.encode()).hexdigest()
    return Dataset(InMemoryTable(packed_table), fingerprint=fingerprint)


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    use_in_memory = (
        not is_multi_rank_run()
        and _pack_batches is _DEFAULT_PACK_BATCHES
        and isinstance(documents._data, InMemoryTable)
    )
    if use_in_memory:
        packed = run_load_rank_first(
            functools.partial(
                _pack_in_memory,
                documents=documents,
                seq_length=seq_length,
                strategy=strategy,
                split=split,
                num_proc=num_proc,
                cache_file_name=cache_file_name,
            ),
            operation_name,
        )
        stamp_cache_key(packed, cache_file_name)
    else:
        # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
        batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
        num_proc = max(1, min(num_proc, len(batch_starts)))  # no idle worker, and no datasets warning about one
        pack = functools.partial(
            _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
        )
        if _maps_in_workers(num_proc):
            pack = _PickledOnceCallable(pack, None, cache_file_name)

        def pack_rows(**operation_kwargs) -> Dataset:
            if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
                raise ValueError(f"Cannot pack the {split} split: it has no rows.")
            return batch_starts.with_format("arrow").map(
                pack,
                batched=True,
                batch_size=1,
                remove_columns=["batch_start"],
                desc=operation_name,
                **operation_kwargs,
            )

        packed = coordinated_dataset_operation(
            pack_rows,
            dataset=dataset,
            operation_name=operation_name,
            num_proc=num_proc,
            cache_file_name=cache_file_name,
        )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
