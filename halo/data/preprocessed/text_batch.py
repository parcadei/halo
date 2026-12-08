"""Direct batched Rust tokenization of raw-text splits into an in-memory Arrow dataset without map pickling."""

import contextlib
import hashlib
import importlib
import io
import json
import logging
import os
import selectors
import signal
import struct
import subprocess
import sys
import threading
import warnings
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

try:
    import xxhash
except ImportError:
    xxhash = None

from halo.data.pipeline import coordinated_map as _coordinated_map
from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    _try_fast_pack_bfd_in_memory,
    plan_bfd_batch_flat,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_text_engine import (
    NativeBpeModel,
    encode_and_pack_bfd_native,
    encode_native_bpe_chunks,
    is_compiler_available,
    try_load_native_bpe,
)
from halo.data.sources.loading import effective_available_ram_bytes
from halo.env import env_flag
from halo.hardware import available_cpu_count, available_host_ram_bytes
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

# Loaded lazily when the gigatoken path runs so module import time stays unaffected.
_awkward: Any = None
_awkward_checked = False


gigatoken: Any
gigatoken_parallel: Any


def _load_gigatoken() -> Any:
    try:
        return gigatoken
    except NameError:
        try:
            backend = importlib.import_module("gigatoken")
            parallel = importlib.import_module("gigatoken._parallel")
        except ImportError:
            backend = parallel = None
        globals().setdefault("gigatoken", backend)
        globals().setdefault("gigatoken_parallel", parallel)
        return backend


def _load_gigatoken_parallel() -> Any:
    try:
        return gigatoken_parallel
    except NameError:
        try:
            parallel = importlib.import_module("gigatoken._parallel")
        except ImportError:
            parallel = None
        globals()["gigatoken_parallel"] = parallel
        return parallel


def __getattr__(name: str) -> Any:
    if name == "gigatoken":
        return _load_gigatoken()
    if name == "gigatoken_parallel":
        return _load_gigatoken_parallel()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if not env_flag("HALO_TEXT_LAZY_IMPORTS", default=True):
    _load_gigatoken()


def _in_gigatoken_worker() -> bool:
    parallel = globals().get("gigatoken_parallel", sys.modules.get("gigatoken._parallel"))
    return parallel is not None and parallel.in_worker_process()


def _get_awkward() -> Any:
    """Import ``awkward`` on first use; returns ``None`` if unavailable."""
    global _awkward, _awkward_checked
    if not _awkward_checked:
        try:
            _awkward = importlib.import_module("awkward")
        except ImportError:
            _awkward = None
        _awkward_checked = True
    return _awkward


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
# Below these thresholds without a prefetched gigatoken instance, HF encode_batch_fast finishes faster than model init.
_MIN_ROWS_FOR_GIGATOKEN = 256
_MIN_BYTES_FOR_GIGATOKEN = 1 << 18
# Keep every Arrow ListArray chunk far below INT32_MAX (~2.14B) so 32-bit list offsets can never overflow.
_MAX_ARROW_CHUNK_TOKENS = 1 << 29
# Measured peak scaling on 100k FineWeb-Edu rows: 16 threads for EOS bool-scatter and pre-allocated BFD gather.
_MAX_EOS_SCATTER_WORKERS = 16
_MAX_FUSED_PACK_GATHER_WORKERS = 16
_MAX_GIGATOKEN_SPECIAL_PROBES = 8
_MAX_GIGATOKEN_CORPUS_PROBES = 12
_CORPUS_PROBE_CHAR_CAP = 512
_GIGATOKEN_EQUIV_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "   leading   spaces   \r\n\r\n  1234567890 !@#///\r\n",
)
# Isolated child script running HF Rust tokenizers parity probes in parallel with parent gigatoken initialization.
_HF_PARITY_WORKER_CODE = (
    "import json, sys, tokenizers\n"
    "tok = tokenizers.Tokenizer.from_file(sys.argv[1])\n"
    "tok.no_truncation()\n"
    "tok.no_padding()\n"
    "vocab_size = tok.get_vocab_size(with_added_tokens=True)\n"
    "added = tok.get_added_tokens_decoder()\n"
    "has_single_word = any(t.single_word for t in added.values())\n"
    "added_contents = {t.content for t in added.values()}\n"
    "raw_req = sys.stdin.read()\n"
    "if not raw_req:\n"
    "    sys.exit(0)\n"
    "req = json.loads(raw_req)\n"
    "eos_token = req.get('eos_token')\n"
    "eos_id = tok.token_to_id(eos_token) if isinstance(eos_token, str) else None\n"
    "missing_specials = [s for s in req.get('specials', ()) if s not in added_contents]\n"
    "ok = (not has_single_word) and (not missing_specials) and (eos_token is None or eos_id is not None)\n"
    "probe_ids = [tok.encode(p, add_special_tokens=False).ids for p in req.get('probes', ())] if ok else []\n"
    "sys.stdout.write(json.dumps({'ok': ok, 'vocab_size': vocab_size, 'eos_id': eos_id, 'probe_ids': probe_ids}))\n"
)


# Linux COW-forked HF parity child and BFD planner pool (avoids fresh Python interpreter boot + serial BFD planning).
_ALLOW_FORKED_HF_PARITY = sys.platform.startswith("linux")
_ALLOW_FORKED_BFD_PLANNER = sys.platform.startswith("linux")
_HF_PARITY_LEN_STRUCT = struct.Struct("<I")
_MAX_BFD_PLANNER_WORKERS = 8
_MIN_BFD_BATCHES_FOR_POOL = 16
_BFD_REQ_HDR = struct.Struct("<iii")
_BFD_RES_HDR = struct.Struct("<ii")
_BFD_BATCH_HDR = struct.Struct("<ii")


def _is_deferred_local_tokenizer(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` is a deferred clean local ``TokenizersBackend`` awaiting first HF backend access."""
    return bool(getattr(tokenizer, "__dict__", {}).get("_halo_deferred", False))


class _ForkedHfParitySession:
    """Single ``os.fork()`` HF ``tokenizers`` parity verifier avoiding subprocess Python interpreter startup."""

    def __init__(self, tok_json_path: str, request_payload: dict[str, Any] | None = None) -> None:
        self._req_w = -1
        self._res_r = -1
        self._pid = -1
        self._closed = False
        self._sent_request = request_payload is not None

        has_req_pipe = request_payload is None
        req_r = -1
        req_w = -1
        if has_req_pipe:
            req_r, req_w = os.pipe()
        try:
            res_r, res_w = os.pipe()
        except BaseException:
            if has_req_pipe:
                with contextlib.suppress(OSError):
                    os.close(req_r)
                with contextlib.suppress(OSError):
                    os.close(req_w)
            raise

        prev_sigmask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if hasattr(signal, "pthread_sigmask") else None
        )
        try:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    pid = os.fork()
            except BaseException:
                for fd in (req_r, req_w, res_r, res_w):
                    if fd >= 0:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                raise
            if pid == 0:
                try:
                    with contextlib.suppress(ValueError):
                        signal.signal(signal.SIGTERM, signal.SIG_DFL)
                        signal.signal(signal.SIGINT, signal.SIG_DFL)
                    if hasattr(signal, "pthread_sigmask"):
                        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
                    if req_w >= 0:
                        os.close(req_w)
                    os.close(res_r)
                    os.environ["TOKENIZERS_PARALLELISM"] = "false"
                    tok = Tokenizer.from_file(tok_json_path)
                    tok.no_truncation()
                    tok.no_padding()
                    vocab_size = tok.get_vocab_size(with_added_tokens=True)
                    added = tok.get_added_tokens_decoder()
                    has_single_word = any(t.single_word for t in added.values())
                    added_contents = {t.content for t in added.values()}
                    if request_payload is not None:
                        req = request_payload
                    else:
                        hdr_bytes = _read_exact(req_r, _HF_PARITY_LEN_STRUCT.size)
                        if not hdr_bytes:
                            os.close(req_r)
                            os.close(res_w)
                            os._exit(0)
                        (req_len,) = _HF_PARITY_LEN_STRUCT.unpack(hdr_bytes)
                        if req_len == 0:
                            os.close(req_r)
                            os.close(res_w)
                            os._exit(0)
                        raw_req = _read_exact(req_r, req_len)
                        if len(raw_req) != req_len:
                            os._exit(1)
                        req = json.loads(raw_req.decode("utf-8"))
                    eos_token = req.get("eos_token")
                    eos_id = tok.token_to_id(eos_token) if isinstance(eos_token, str) else None
                    missing_specials = [s for s in req.get("specials", ()) if s not in added_contents]
                    ok = (not has_single_word) and (not missing_specials) and (eos_token is None or eos_id is not None)
                    probe_ids = (
                        [tok.encode(p, add_special_tokens=False).ids for p in req.get("probes", ())] if ok else []
                    )
                    out = json.dumps(
                        {"ok": ok, "vocab_size": vocab_size, "eos_id": eos_id, "probe_ids": probe_ids}
                    ).encode("utf-8")
                    _write_all(res_w, _HF_PARITY_LEN_STRUCT.pack(len(out)))
                    _write_all(res_w, out)
                    if req_r >= 0:
                        os.close(req_r)
                    os.close(res_w)
                    os._exit(0)
                except BaseException:
                    if req_r >= 0:
                        with contextlib.suppress(OSError):
                            os.close(req_r)
                    with contextlib.suppress(OSError):
                        os.close(res_w)
                    os._exit(1)
        finally:
            if prev_sigmask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)

        if req_r >= 0:
            os.close(req_r)
        os.close(res_w)
        self._req_w = req_w
        self._res_r = res_r
        self._pid = pid

    def _send_bytes(self, data: bytes) -> None:
        if self._req_w < 0 or self._sent_request:
            return
        self._sent_request = True
        try:
            with contextlib.suppress(OSError):
                _write_all(self._req_w, _HF_PARITY_LEN_STRUCT.pack(len(data)))
                if data:
                    _write_all(self._req_w, data)
        finally:
            with contextlib.suppress(OSError):
                os.close(self._req_w)
            self._req_w = -1

    def finish(
        self,
        *,
        eos_token: str | None = None,
        specials: list[str] = (),
        probes: list[str] = (),
    ) -> dict[str, Any] | None:
        """Send parity probes (if not pre-sent), collect the HF verification result, and always reap the child."""
        if self._closed or self._pid <= 0:
            return None
        try:
            if not self._sent_request:
                payload = {"eos_token": eos_token, "specials": list(specials), "probes": list(probes)}
                self._send_bytes(json.dumps(payload).encode("utf-8"))
            hdr_bytes = _read_exact(self._res_r, _HF_PARITY_LEN_STRUCT.size)
            if not hdr_bytes:
                return None
            (out_len,) = _HF_PARITY_LEN_STRUCT.unpack(hdr_bytes)
            raw_out = _read_exact(self._res_r, out_len) if out_len else b""
            if len(raw_out) != out_len:
                return None
            failures = _reap_workers([self._pid], terminate=False)
            self._pid = -1
            if failures or not raw_out:
                return None
            parsed = json.loads(raw_out.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
        finally:
            self.close()

    def close(self) -> None:
        """Close pipes and reap the forked child idempotently so no orphan process ever outlives the call."""
        if self._closed:
            return
        self._closed = True
        if self._req_w >= 0:
            if not self._sent_request:
                with contextlib.suppress(OSError):
                    _write_all(self._req_w, _HF_PARITY_LEN_STRUCT.pack(0))
            with contextlib.suppress(OSError):
                os.close(self._req_w)
            self._req_w = -1
        if self._res_r >= 0:
            with contextlib.suppress(OSError):
                os.close(self._res_r)
            self._res_r = -1
        if self._pid > 0:
            _reap_workers([self._pid], terminate=True)
            self._pid = -1


def _run_bfd_planner_worker(req_r: int, res_w: int) -> None:
    """Forked worker loop running ``plan_bfd_batch_flat`` on length-prefixed ``int32`` document-length slices."""
    try:
        while True:
            hdr = _read_exact(req_r, _BFD_REQ_HDR.size)
            if not hdr:
                break
            n_batches, seq_length, total_docs = _BFD_REQ_HDR.unpack(hdr)
            if n_batches < 0:
                break
            raw_lens = _read_exact(req_r, total_docs * 4) if total_docs else b""
            if len(raw_lens) != total_docs * 4:
                raise EOFError("truncated BFD planner request payload")
            trunc_i32 = np.frombuffer(raw_lens, dtype=np.int32)
            out = bytearray()
            pos = 0
            for _ in range(n_batches):
                end = min(pos + _PACK_BATCH_ROWS, total_docs)
                flat_idx, bin_counts, bins_len = plan_bfd_batch_flat(trunc_i32[pos:end], seq_length)
                out.extend(_BFD_BATCH_HDR.pack(len(flat_idx), len(bins_len)))
                out.extend(np.ascontiguousarray(flat_idx, dtype=np.int32).tobytes())
                out.extend(np.ascontiguousarray(bin_counts, dtype=np.int32).tobytes())
                out.extend(np.ascontiguousarray(bins_len, dtype=np.int32).tobytes())
                pos = end
            _write_all(res_w, _BFD_RES_HDR.pack(0, len(out)))
            if out:
                _write_all(res_w, out)
    except BaseException:
        with contextlib.suppress(OSError):
            _write_all(res_w, _BFD_RES_HDR.pack(-1, 0))
        with contextlib.suppress(OSError):
            os.close(req_r)
        with contextlib.suppress(OSError):
            os.close(res_w)
        os._exit(1)
    with contextlib.suppress(OSError):
        os.close(req_r)
    with contextlib.suppress(OSError):
        os.close(res_w)
    os._exit(0)


class _ForkedBfdPlannerPool:
    """Reusable COW-forked worker pool executing ``plan_bfd_batch_flat`` in parallel across CPU cores."""

    def __init__(self, num_workers: int) -> None:
        self._pipes: list[tuple[int, int]] = []
        self._pids: list[int] = []
        self._closed = False
        prev_sigmask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if hasattr(signal, "pthread_sigmask") else None
        )
        try:
            for _ in range(num_workers):
                req_r, req_w = os.pipe()
                try:
                    res_r, res_w = os.pipe()
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.close(req_r)
                    with contextlib.suppress(OSError):
                        os.close(req_w)
                    raise
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        pid = os.fork()
                except BaseException:
                    for fd in (req_r, req_w, res_r, res_w):
                        with contextlib.suppress(OSError):
                            os.close(fd)
                    raise
                if pid == 0:
                    try:
                        with contextlib.suppress(ValueError):
                            signal.signal(signal.SIGTERM, signal.SIG_DFL)
                            signal.signal(signal.SIGINT, signal.SIG_DFL)
                        if hasattr(signal, "pthread_sigmask"):
                            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
                        os.close(req_w)
                        os.close(res_r)
                        for pr, pw in self._pipes:
                            with contextlib.suppress(OSError):
                                os.close(pr)
                            with contextlib.suppress(OSError):
                                os.close(pw)
                        _run_bfd_planner_worker(req_r, res_w)
                    finally:
                        os._exit(1)
                os.close(req_r)
                os.close(res_w)
                self._pipes.append((res_r, req_w))
                self._pids.append(pid)
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            if prev_sigmask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)

    def plan_all(
        self,
        trunc_all: np.ndarray,
        seq_length: int,
        batch_rows: int = _PACK_BATCH_ROWS,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
        """Plan all BFD batches across forked workers; returns ``None`` to fall back inline on small inputs or errors."""
        if self._closed or not self._pipes or batch_rows != _PACK_BATCH_ROWS:
            return None
        n_docs = len(trunc_all)
        num_batches = (n_docs + batch_rows - 1) // batch_rows
        if num_batches < _MIN_BFD_BATCHES_FOR_POOL:
            return None
        trunc_i32 = np.ascontiguousarray(trunc_all, dtype=np.int32)
        n_workers = min(len(self._pipes), num_batches)
        assignments: list[tuple[int, int, int, int, int]] = []
        for idx in range(n_workers):
            b0 = idx * num_batches // n_workers
            b1 = (idx + 1) * num_batches // n_workers
            if b0 < b1:
                d0 = b0 * batch_rows
                d1 = min(b1 * batch_rows, n_docs)
                assignments.append((idx, b0, b1, d0, d1))
        try:
            for idx, b0, b1, d0, d1 in assignments:
                _, req_w = self._pipes[idx]
                _write_all(req_w, _BFD_REQ_HDR.pack(b1 - b0, seq_length, d1 - d0))
                if d1 > d0:
                    _write_all(req_w, memoryview(trunc_i32[d0:d1]))
            out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for idx, b0, b1, _, _ in assignments:
                res_r, _ = self._pipes[idx]
                status, payload_len = _BFD_RES_HDR.unpack(_read_exact(res_r, _BFD_RES_HDR.size))
                if status != 0:
                    raise RuntimeError("BFD planner worker failed")
                payload = _read_exact(res_r, payload_len) if payload_len else b""
                if len(payload) != payload_len:
                    raise EOFError("truncated BFD planner response payload")
                pos = 0
                for _ in range(b1 - b0):
                    count, n_bins = _BFD_BATCH_HDR.unpack_from(payload, pos)
                    pos += _BFD_BATCH_HDR.size
                    flat_idx = np.frombuffer(payload, dtype=np.int32, count=count, offset=pos)
                    pos += count * 4
                    bin_counts = np.frombuffer(payload, dtype=np.int32, count=n_bins, offset=pos)
                    pos += n_bins * 4
                    bins_len = np.frombuffer(payload, dtype=np.int32, count=n_bins, offset=pos)
                    pos += n_bins * 4
                    out.append((flat_idx, bin_counts, bins_len))
                if pos != payload_len:
                    raise RuntimeError("BFD planner response trailing bytes")
            return out if len(out) == num_batches else None
        except Exception:
            self.close(abort=True)
            return None

    def close(self, *, abort: bool = False) -> None:
        """Idempotently shut down and reap every forked BFD planner worker."""
        if self._closed:
            return
        self._closed = True
        for res_r, req_w in self._pipes:
            if not abort:
                with contextlib.suppress(OSError):
                    _write_all(req_w, _BFD_REQ_HDR.pack(-1, 0, 0))
            with contextlib.suppress(OSError):
                os.close(req_w)
            with contextlib.suppress(OSError):
                os.close(res_r)
        self._pipes = []
        if self._pids:
            _reap_workers(self._pids, terminate=abort)
            self._pids = []


def start_bfd_planner_pool(num_proc: int) -> _ForkedBfdPlannerPool | None:
    """Start a small Linux COW-forked BFD planner pool on the single-threaded main thread before Rayon init."""
    in_worker = _in_gigatoken_worker()
    if (
        not _ALLOW_FORKED_BFD_PLANNER
        or not hasattr(os, "fork")
        or threading.current_thread() is not threading.main_thread()
        or in_worker
        or num_proc < 4
        or is_multi_rank_run()
    ):
        return None
    try:
        return _ForkedBfdPlannerPool(min(_MAX_BFD_PLANNER_WORKERS, max(2, num_proc // 2)))
    except Exception:
        return None


class _SubprocessHfParitySession:
    """Isolated ``tokenizers.Tokenizer`` subprocess verifying gigatoken parity in parallel with parent work."""

    def __init__(self, tok_json_path: str, request_payload: dict[str, Any] | None = None) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False
        self._sent_request = False
        env = {**os.environ, "TOKENIZERS_PARALLELISM": "false"}
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _HF_PARITY_WORKER_CODE, tok_json_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        if request_payload is not None:
            self._send_request(request_payload)

    def _send_request(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._sent_request:
            return
        self._sent_request = True
        data = json.dumps(payload).encode("utf-8")
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.close()
        except OSError:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()

    def finish(
        self,
        *,
        eos_token: str | None = None,
        specials: list[str] = (),
        probes: list[str] = (),
    ) -> dict[str, Any] | None:
        """Send parity probes (if not pre-sent), collect the HF verification result, and always reap the child."""
        if self._closed or self._proc is None:
            return None
        try:
            if not self._sent_request:
                self._send_request({"eos_token": eos_token, "specials": list(specials), "probes": list(probes)})
            raw_out = self._proc.stdout.read() if self._proc.stdout is not None else b""
            rc = self._proc.wait()
            if rc != 0 or not raw_out:
                return None
            parsed = json.loads(raw_out.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
        finally:
            self.close()

    def close(self) -> None:
        """Close pipes and reap the child process idempotently so no orphan process ever outlives the call."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError):
                    proc.wait()
        else:
            with contextlib.suppress(OSError):
                proc.wait()


def start_hf_parity_session(
    tok_json_path: str, request_payload: dict[str, Any] | None = None
) -> _ForkedHfParitySession | _SubprocessHfParitySession | None:
    """Best-effort launch of an isolated HF ``tokenizers`` parity child (fork on Linux, else subprocess)."""
    in_worker = _in_gigatoken_worker()
    if (
        _ALLOW_FORKED_HF_PARITY
        and hasattr(os, "fork")
        and threading.current_thread() is threading.main_thread()
        and not in_worker
    ):
        try:
            return _ForkedHfParitySession(tok_json_path, request_payload=request_payload)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.debug("Forked HF parity session unavailable, falling back to subprocess: %s", exc)
    try:
        return _SubprocessHfParitySession(tok_json_path, request_payload=request_payload)
    except Exception:
        return None


_DEFAULT_START_HF_PARITY_SESSION = start_hf_parity_session


def _try_resolve_native_bpe_model(
    tokenizer: Any,
    *,
    split_special_tokens: bool,
    num_proc: int,
) -> NativeBpeModel | None:
    """Resolve a strictly validated process-local C99 BPE model for a clean local tokenizer, else ``None``."""
    if (
        split_special_tokens
        or start_hf_parity_session is not _DEFAULT_START_HF_PARITY_SESSION
        or not is_compiler_available()
    ):
        return None
    tok_dict = getattr(tokenizer, "__dict__", {})
    is_deferred = bool(tok_dict.get("_halo_deferred", False))
    if is_deferred:
        if tok_dict.get("_halo_hf_parity_session") is not None:
            return None
        tok_json_path = tok_dict.get("_halo_deferred_tok_json_path")
    else:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if (
            backend is None
            or tok_dict.get("_halo_tokenizer_backend_id") != id(backend)
            or backend.truncation is not None
            or backend.padding is not None
            or getattr(backend, "encode_special_tokens", False)
        ):
            return None
        tok_json_path = tok_dict.get("_halo_tokenizer_json_path")
    if not isinstance(tok_json_path, str) or not os.path.isfile(tok_json_path):
        return None

    cached = tok_dict.get("_halo_native_bpe")
    if (
        isinstance(cached, NativeBpeModel)
        and cached.handle
        and tok_dict.get("_halo_native_bpe_source_path") == tok_json_path
    ):
        if is_deferred:
            tokenizer._halo_verified_vocab_size = cached.vocab_size
            tokenizer._halo_verified_eos_id = cached.eos_id
        return cached

    specials = [tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str) and tok]
    eos_token = tokenizer.eos_token
    model = try_load_native_bpe(tok_json_path, eos_token=eos_token, specials=specials, num_proc=num_proc)
    if model is None:
        return None

    if is_deferred:
        tokenizer._halo_verified_vocab_size = model.vocab_size
        tokenizer._halo_verified_eos_id = model.eos_id
    with contextlib.suppress(AttributeError, TypeError):
        tokenizer._halo_native_bpe = model
        tokenizer._halo_native_bpe_source_path = tok_json_path
    return model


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
    if "_switch_to_input_mode" in getattr(tokenizer, "__dict__", {}) or hasattr(
        type(tokenizer), "_switch_to_input_mode"
    ):
        return False
    if _is_deferred_local_tokenizer(tokenizer):
        return True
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


def _resolve_clean_tokenizer(backend_tokenizer: Any, split_special_tokens: bool) -> tuple[Tokenizer, str | None]:
    """Return a clean read-only Rust tokenizer without eagerly serializing ``to_str()`` when already clean."""
    if (
        backend_tokenizer.truncation is None
        and backend_tokenizer.padding is None
        and getattr(backend_tokenizer, "encode_special_tokens", split_special_tokens) == split_special_tokens
    ):
        return backend_tokenizer, None
    return _build_shared_tokenizer(backend_tokenizer, split_special_tokens)


def _extract_valid_string_chunks(raw_col: pa.ChunkedArray, indices: pa.ChunkedArray | None) -> list[pa.Array]:
    """Non-null, non-empty string chunks in exact logical order, zero-copy when clean."""
    col = raw_col.take(indices) if indices is not None else raw_col
    if len(col) == 0:
        return []
    has_nulls = col.null_count > 0
    if has_nulls:
        mask = pc.and_(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
        col = pc.filter(col, mask)
    else:
        non_empty = pc.greater(pc.binary_length(col), 0)
        if not pc.all(non_empty).as_py():
            col = pc.filter(col, non_empty)
    return [chunk for chunk in col.chunks if len(chunk) > 0]


def _arrow_string_array_to_ak(arr: pa.Array) -> Any:
    """Zero-copy view of a non-null Arrow ``string``/``large_string`` array as an Awkward string array."""
    ak_mod = _get_awkward()
    if len(arr) == 0:
        content = ak_mod.contents.NumpyArray(np.empty(0, dtype=np.uint8), parameters={"__array__": "char"})
        layout = ak_mod.contents.ListOffsetArray(
            ak_mod.index.Index64(np.zeros(1, dtype=np.int64)), content, parameters={"__array__": "string"}
        )
        return ak_mod.Array(layout)
    is_large = pa.types.is_large_string(arr.type)
    off_dtype = np.int64 if is_large else np.int32
    offs_full = np.frombuffer(arr.buffers()[1], dtype=off_dtype)
    offs_slice = offs_full[arr.offset : arr.offset + len(arr) + 1]
    start_byte = int(offs_slice[0])
    end_byte = int(offs_slice[-1])
    if is_large and start_byte == 0:
        rel_offs = np.ascontiguousarray(offs_slice)
    else:
        rel_offs = offs_slice.astype(np.int64) - start_byte
    raw_buf = arr.buffers()[2]
    data = (
        np.frombuffer(raw_buf, dtype=np.uint8)[start_byte:end_byte]
        if raw_buf is not None and end_byte > start_byte
        else np.empty(0, dtype=np.uint8)
    )
    content = ak_mod.contents.NumpyArray(data, parameters={"__array__": "char"})
    layout = ak_mod.contents.ListOffsetArray(
        ak_mod.index.Index64(rel_offs), content, parameters={"__array__": "string"}
    )
    return ak_mod.Array(layout)


def _sample_corpus_probes(raw_col: pa.ChunkedArray, indices: pa.ChunkedArray | None) -> list[str]:
    """Up to ``_MAX_GIGATOKEN_CORPUS_PROBES`` non-empty head/middle/tail prefixes from the input corpus."""
    total = len(indices) if indices is not None else len(raw_col)
    if total == 0:
        return []
    candidate_positions: list[int] = []
    if total <= _MAX_GIGATOKEN_CORPUS_PROBES:
        candidate_positions = list(range(total))
    else:
        mid = total // 2
        candidate_positions = sorted(
            {
                0,
                1,
                2,
                3,
                max(0, mid - 2),
                max(0, mid - 1),
                mid,
                min(total - 1, mid + 1),
                total - 4,
                total - 3,
                total - 2,
                total - 1,
            }
        )
    if indices is not None:
        pos_arr = indices.take(pa.array(candidate_positions, type=pa.int64()))
        sampled = raw_col.take(pos_arr).to_pylist()
    else:
        sampled = raw_col.take(pa.array(candidate_positions, type=pa.int64())).to_pylist()
    return [text[:_CORPUS_PROBE_CHAR_CAP] for text in sampled if isinstance(text, str) and text]


def _build_gigatoken_probes(
    tokenizer: Any,
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
) -> tuple[list[str], list[str]]:
    """Return ``(all_special_tokens, probe_texts)`` covering synthetic, special-token, and corpus slices."""
    probes = list(_GIGATOKEN_EQUIV_PROBES)
    specials = [tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str) and tok]
    if specials:
        sample_specials = specials[:_MAX_GIGATOKEN_SPECIAL_PROBES]
        probes.append(" ".join(sample_specials))
        # Surrounding spaces and letters catch lstrip/rstrip/single_word/normalized mismatches immediately.
        for special in sample_specials:
            probes.append(f" {special} ")
            probes.append(f"x{special}y")
    probes.extend(_sample_corpus_probes(raw_col, indices))
    return specials, probes


def _verify_gigatoken_parity(
    gt_tok: Any,
    shared_tok: Tokenizer,
    tokenizer: Any,
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
) -> bool:
    """Confirm ``gt_tok`` matches ``shared_tok`` bit-for-bit on vocab size, specials, synthetic and corpus probes."""
    try:
        if gt_tok.vocab_size != shared_tok.get_vocab_size():
            return False
        # gigatoken does not enforce HF's single_word boundary check on added tokens.
        if any(tok.single_word for tok in shared_tok.get_added_tokens_decoder().values()):
            return False
        _, probes = _build_gigatoken_probes(tokenizer, raw_col, indices)
        for text in probes:
            expected = shared_tok.encode(text, add_special_tokens=False).ids
            actual = gt_tok.encode(text).tolist()
            if actual != expected:
                return False
        return True
    except Exception:
        return False


def _compute_file_backend_hash(tok_json_path: str) -> str:
    """Deterministic 64-bit hex digest of an unmodified local ``tokenizer.json`` file without Rust re-serialization."""
    with open(tok_json_path, "rb") as fh:
        raw = fh.read()
    if xxhash is not None:
        return xxhash.xxh3_128(raw).hexdigest()[:16]
    return hashlib.sha256(raw).hexdigest()[:16]


def _try_resolve_deferred_gigatoken(
    tokenizer: Any,
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    *,
    original_len: int,
    split_special_tokens: bool,
) -> tuple[Any, int, int | None, str] | None:
    """Verify a deferred local tokenizer against an isolated HF child while overlapping ``gigatoken`` load."""
    tok_dict = tokenizer.__dict__
    session: _SubprocessHfParitySession | None = tok_dict.pop("_halo_hf_parity_session", None)
    try:
        if split_special_tokens:
            return None
        tok_json_path = tok_dict.get("_halo_deferred_tok_json_path")
        if not isinstance(tok_json_path, str) or not os.path.isfile(tok_json_path):
            return None

        gt_tok = (
            tok_dict.get("_halo_gigatoken") if tok_dict.get("_halo_gigatoken_source_path") == tok_json_path else None
        )
        if gt_tok is None and original_len < _MIN_ROWS_FOR_GIGATOKEN and raw_col.nbytes < _MIN_BYTES_FOR_GIGATOKEN:
            return None
        if session is None and original_len < _MIN_ROWS_FOR_GIGATOKEN and raw_col.nbytes < _MIN_BYTES_FOR_GIGATOKEN:
            return None
        gt_backend = _load_gigatoken()
        if gt_backend is None:
            return None

        specials, probes = _build_gigatoken_probes(tokenizer, raw_col, indices)
        eos_token = tokenizer.eos_token
        if session is None:
            session = start_hf_parity_session(
                tok_json_path,
                request_payload={"eos_token": eos_token, "specials": specials, "probes": probes},
            )
            if session is None:
                return None

        if gt_tok is None:
            try:
                gt_tok = gt_backend.Tokenizer(tok_json_path)
            except Exception:
                return None
        if _get_awkward() is None:
            return None

        backend_hash = _compute_file_backend_hash(tok_json_path)
        hf_result = session.finish(eos_token=eos_token, specials=specials, probes=probes)
        session = None
        if not hf_result or hf_result.get("ok") is not True:
            return None

        vocab_size = hf_result.get("vocab_size")
        eos_id = hf_result.get("eos_id")
        expected_ids = hf_result.get("probe_ids")
        if (
            not isinstance(vocab_size, int)
            or gt_tok.vocab_size != vocab_size
            or not isinstance(expected_ids, list)
            or len(expected_ids) != len(probes)
        ):
            return None
        for text, expected in zip(probes, expected_ids, strict=True):
            if gt_tok.encode(text).tolist() != expected:
                return None

        tokenizer._halo_verified_vocab_size = vocab_size
        tokenizer._halo_verified_eos_id = eos_id
        return gt_tok, vocab_size, eos_id, backend_hash
    except Exception:
        return None
    finally:
        if session is not None:
            session.close()


def _try_resolve_verified_gigatoken(
    tokenizer: Any,
    shared_tok: Tokenizer,
    raw_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    *,
    original_len: int,
    split_special_tokens: bool,
) -> Any | None:
    """Return a parity-verified ``gigatoken.Tokenizer`` for this corpus, else ``None`` to run HF ``tokenizers``."""
    if split_special_tokens or getattr(shared_tok, "encode_special_tokens", False):
        return None
    gt_tok = None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    clean_attached = shared_tok is backend and backend is not None
    if clean_attached and getattr(tokenizer, "_halo_gigatoken_backend_id", None) == id(backend):
        gt_tok = getattr(tokenizer, "_halo_gigatoken", None)
    if gt_tok is None and original_len < _MIN_ROWS_FOR_GIGATOKEN and raw_col.nbytes < _MIN_BYTES_FOR_GIGATOKEN:
        return None
    gt_backend = _load_gigatoken()
    if gt_backend is None or _get_awkward() is None:
        return None
    if gt_tok is None:
        try:
            tok_json_path = (
                getattr(tokenizer, "_halo_tokenizer_json_path", None)
                if clean_attached and getattr(tokenizer, "_halo_tokenizer_backend_id", None) == id(backend)
                else None
            )
            if isinstance(tok_json_path, str) and os.path.isfile(tok_json_path):
                gt_tok = gt_backend.Tokenizer(tok_json_path)
            else:
                gt_tok = gt_backend.Tokenizer(shared_tok)
        except Exception:
            return None
    if not _verify_gigatoken_parity(gt_tok, shared_tok, tokenizer, raw_col, indices):
        return None
    return gt_tok


def _encode_gigatoken_flat(
    gt_tok: Any,
    valid_chunks: list[pa.Array],
    *,
    num_proc: int,
    add_eos: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode non-empty Arrow string chunks into flat ``(int64 offsets, uint32 token_ids)`` with exact CPU discipline."""
    if not valid_chunks:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.uint32)

    in_worker = _in_gigatoken_worker()
    use_rayon = num_proc > 1 and not in_worker and num_proc >= available_cpu_count()

    encoded_parts: list[Any] = []
    if use_rayon:
        for chunk in valid_chunks:
            encoded_parts.append(gt_tok.encode_batch(_arrow_string_array_to_ak(chunk), parallel=True))
    elif num_proc > 1:
        sub_arrays: list[pa.Array] = []
        for chunk in valid_chunks:
            n_sub = min(num_proc, max(1, len(chunk) // _MIN_ROWS_PER_WORKER))
            if n_sub <= 1:
                sub_arrays.append(chunk)
            else:
                sub_ranges = _partition_by_byte_length(pa.chunked_array([chunk]), None, n_sub)
                for start, end in sub_ranges:
                    sub_arrays.append(chunk.slice(start, end - start))
        if len(sub_arrays) == 1:
            encoded_parts.append(gt_tok.encode_batch(_arrow_string_array_to_ak(sub_arrays[0]), parallel=False))
        else:
            with ThreadPoolExecutor(max_workers=min(num_proc, len(sub_arrays))) as pool:
                encoded_parts = list(
                    pool.map(
                        lambda arr: gt_tok.encode_batch(_arrow_string_array_to_ak(arr), parallel=False), sub_arrays
                    )
                )
    else:
        for chunk in valid_chunks:
            encoded_parts.append(gt_tok.encode_batch(_arrow_string_array_to_ak(chunk), parallel=False))

    if len(encoded_parts) == 1:
        offs_all = np.asarray(encoded_parts[0].layout.offsets.data, dtype=np.int64)
        vals_all = np.asarray(encoded_parts[0].layout.content.data, dtype=np.uint32)
    else:
        total_rows = sum(len(part.layout.offsets.data) - 1 for part in encoded_parts)
        offs_all = np.empty(total_rows + 1, dtype=np.int64)
        offs_all[0] = 0
        vals_list = []
        row_cursor = 0
        tok_cursor = 0
        for part in encoded_parts:
            p_offs = np.asarray(part.layout.offsets.data, dtype=np.int64)
            p_vals = np.asarray(part.layout.content.data, dtype=np.uint32)
            p_rows = len(p_offs) - 1
            offs_all[row_cursor + 1 : row_cursor + 1 + p_rows] = p_offs[1:] + tok_cursor
            row_cursor += p_rows
            tok_cursor += len(p_vals)
            if len(p_vals):
                vals_list.append(p_vals)
        vals_all = np.concatenate(vals_list) if vals_list else np.empty(0, dtype=np.uint32)

    if not add_eos and len(offs_all) > 1:
        raw_lens = np.diff(offs_all)
        if np.any(raw_lens == 0):
            keep = raw_lens > 0
            kept_lens = raw_lens[keep]
            new_offs = np.empty(len(kept_lens) + 1, dtype=np.int64)
            new_offs[0] = 0
            np.cumsum(kept_lens, out=new_offs[1:])
            offs_all = new_offs
    return offs_all, vals_all


def _split_row_ranges_by_token_cap(offs_all: np.ndarray, target_chunks: int) -> list[tuple[int, int]]:
    """Contiguous row ranges ``(start, end)`` bounded by ``_MAX_ARROW_CHUNK_TOKENS`` tokens per chunk."""
    n_docs = len(offs_all) - 1
    if n_docs <= 0:
        return []
    total_tokens = int(offs_all[-1]) + n_docs
    min_chunks = max(1, (total_tokens + _MAX_ARROW_CHUNK_TOKENS - 1) // _MAX_ARROW_CHUNK_TOKENS)
    num_chunks = min(n_docs, max(target_chunks, min_chunks))
    if num_chunks <= 1:
        return [(0, n_docs)]
    targets = np.linspace(0, int(offs_all[-1]), num_chunks + 1, dtype=np.int64)[1:-1]
    cuts = np.searchsorted(offs_all[1:], targets, side="right")
    bounds = [0, *(min(int(c), n_docs) for c in cuts), n_docs]
    ranges: list[tuple[int, int]] = []
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        if start >= end:
            continue
        # Ensure even an extreme outlier slice cannot exceed _MAX_ARROW_CHUNK_TOKENS.
        cur = start
        while cur < end:
            limit_tok = int(offs_all[cur]) + _MAX_ARROW_CHUNK_TOKENS
            nxt = int(np.searchsorted(offs_all[cur + 1 : end + 1], limit_tok, side="right")) + cur
            if nxt <= cur:
                nxt = cur + 1
            ranges.append((cur, min(nxt, end)))
            cur = nxt
    return ranges


def _build_tokenized_table_from_flat(
    offs_all: np.ndarray,
    vals_all: np.ndarray,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    use_int32: bool,
    list_id_type: pa.DataType,
    include_attention_mask: bool,
    num_proc: int,
) -> pa.Table:
    """Materialize flat ``(int64 offsets, uint32 values)`` into typed Arrow ``input_ids`` (and optional mask)."""
    n_docs = len(offs_all) - 1
    if n_docs <= 0:
        return _assemble_tokenized_table([], list_id_type, include_attention_mask=include_attention_mask)

    val_type = pa.int32() if use_int32 else pa.int64()
    val_dtype = np.int32 if use_int32 else np.int64
    vals_typed = vals_all.view(np.int32) if use_int32 else vals_all.astype(np.int64)
    eos_val = val_dtype(eos_id) if add_eos else val_dtype(0)

    target_chunks = max(1, min(num_proc, _MAX_EOS_SCATTER_WORKERS, max(1, n_docs // _MIN_ROWS_PER_WORKER)))
    ranges = _split_row_ranges_by_token_cap(offs_all, target_chunks)

    def _build_chunk(bounds: tuple[int, int]) -> pa.Array | None:
        start, end = bounds
        so = offs_all[start : end + 1]
        base = int(so[0])
        ro = so - base
        sv = vals_typed[base : int(so[-1])]
        count = end - start
        raw_lens = np.diff(ro)

        if not truncate:
            if not add_eos:
                return pa.ListArray.from_arrays(
                    pa.array(ro.astype(np.int32), type=pa.int32()),
                    pa.array(sv, type=val_type),
                )
            new_offs = (ro + np.arange(count + 1, dtype=np.int64)).astype(np.int32)
            dst = np.empty(int(new_offs[-1]), dtype=val_dtype)
            mask = np.ones(len(dst), dtype=np.bool_)
            eos_pos = new_offs[1:] - 1
            mask[eos_pos] = False
            dst[eos_pos] = eos_val
            dst[mask] = sv
            return pa.ListArray.from_arrays(pa.array(new_offs, type=pa.int32()), pa.array(dst, type=val_type))

        kept_raw = np.minimum(raw_lens, cap)
        kept_tot = kept_raw + (1 if add_eos else 0)
        non_empty = kept_tot > 0
        if not np.all(non_empty):
            keep_idx = np.nonzero(non_empty)[0]
            if len(keep_idx) == 0:
                return None
            src_starts = ro[:-1][keep_idx]
            kept_tot = kept_tot[keep_idx]
        else:
            src_starts = ro[:-1]

        total_toks = int(kept_tot.sum())
        new_offs = np.empty(len(kept_tot) + 1, dtype=np.int32)
        new_offs[0] = 0
        np.cumsum(kept_tot, dtype=np.int32, out=new_offs[1:])

        idx_dtype = np.int64 if (len(sv) > _INT32_MAX or total_toks > _INT32_MAX) else np.int32
        kt_idx = kept_tot.astype(idx_dtype, copy=False)
        dst_ends = new_offs[1:].astype(idx_dtype, copy=False)
        dst_starts = dst_ends - kt_idx
        idx_map = np.arange(total_toks, dtype=idx_dtype) - np.repeat(
            dst_starts - src_starts.astype(idx_dtype, copy=False), kt_idx
        )
        if add_eos:
            eos_pos = new_offs[1:] - 1
            if len(sv) > 0:
                idx_map[eos_pos] = 0
                dst = sv[idx_map]
            else:
                dst = np.empty(total_toks, dtype=val_dtype)
            dst[eos_pos] = eos_val
        else:
            dst = sv[idx_map]
        return pa.ListArray.from_arrays(pa.array(new_offs, type=pa.int32()), pa.array(dst, type=val_type))

    if len(ranges) == 1 or num_proc <= 1:
        chunks = [_build_chunk(r) for r in ranges]
    else:
        with ThreadPoolExecutor(max_workers=min(num_proc, _MAX_EOS_SCATTER_WORKERS, len(ranges))) as pool:
            chunks = list(pool.map(_build_chunk, ranges))
    return _assemble_tokenized_table(chunks, list_id_type, include_attention_mask=include_attention_mask)


def _pack_bfd_from_flat(
    offs_all: np.ndarray,
    vals_all: np.ndarray,
    *,
    seq_length: int,
    eos_id: int | None,
    add_eos: bool,
    use_int32: bool,
    num_proc: int,
    bfd_planner_pool: _ForkedBfdPlannerPool | None = None,
) -> pa.Table:
    """Fused bit-exact TRL BFD packing directly from flat ``(int64 offsets, uint32 values)`` without intermediate IPC."""
    n_docs = len(offs_all) - 1
    val_type = pa.int32() if use_int32 else pa.int64()
    if n_docs <= 0:
        return pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(val_type)),
                "seq_lengths": pa.array([], type=pa.list_(pa.int32())),
            }
        )
    val_dtype = np.int32 if use_int32 else np.int64
    vals_typed = vals_all.view(np.int32) if use_int32 else vals_all.astype(np.int64)
    eos_val = val_dtype(eos_id) if add_eos else val_dtype(0)

    num_batches = (n_docs + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
    raw_all = np.diff(offs_all)
    trunc_all = np.minimum(raw_all + (1 if add_eos else 0), seq_length)
    pooled_plans = (
        bfd_planner_pool.plan_all(trunc_all, seq_length, _PACK_BATCH_ROWS)
        if bfd_planner_pool is not None and num_batches >= _MIN_BFD_BATCHES_FOR_POOL
        else None
    )
    plans: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    batch_toks: list[int] = []
    for batch_idx in range(num_batches):
        start = batch_idx * _PACK_BATCH_ROWS
        end = min(start + _PACK_BATCH_ROWS, n_docs)
        raw_lens = raw_all[start:end]
        trunc_lens = trunc_all[start:end]
        if pooled_plans is not None:
            flat_idx, bin_counts, bins_len = pooled_plans[batch_idx]
        else:
            flat_idx, bin_counts, bins_len = plan_bfd_batch_flat(trunc_lens, seq_length)
        plans.append((start, end, raw_lens, flat_idx, bin_counts, bins_len, trunc_lens))
        batch_toks.append(int(trunc_lens.sum()))

    num_groups = max(1, min(_MAX_FUSED_PACK_GATHER_WORKERS, num_proc, len(plans)))
    raw_groups = [
        range(i * len(plans) // num_groups, (i + 1) * len(plans) // num_groups)
        for i in range(num_groups)
        if i * len(plans) // num_groups < (i + 1) * len(plans) // num_groups
    ]
    # Split any group whose packed token count exceeds _MAX_ARROW_CHUNK_TOKENS so int32 Arrow offsets never overflow.
    groups: list[range] = []
    for grp in raw_groups:
        cur_start = grp.start
        acc_toks = 0
        for idx in grp:
            bt = batch_toks[idx]
            if acc_toks > 0 and acc_toks + bt > _MAX_ARROW_CHUNK_TOKENS:
                groups.append(range(cur_start, idx))
                cur_start = idx
                acc_toks = bt
            else:
                acc_toks += bt
        if cur_start < grp.stop:
            groups.append(range(cur_start, grp.stop))

    def _materialize_group(batch_range: range) -> pa.Table:
        # Pre-allocate one flat buffer per output column and reuse one per-group arange buffer for in-place index math.
        total_group_toks = sum(batch_toks[bi] for bi in batch_range)
        total_group_bins = sum(len(plans[bi][5]) for bi in batch_range)
        total_group_docs = sum(plans[bi][1] - plans[bi][0] for bi in batch_range)
        max_group_bt = max((batch_toks[bi] for bi in batch_range), default=0)
        ar32 = np.arange(max_group_bt, dtype=np.int32) if 0 < max_group_bt <= _INT32_MAX else None

        all_v = np.empty(total_group_toks, dtype=val_dtype)
        all_ro = np.empty(total_group_bins + 1, dtype=np.int32)
        all_ro[0] = 0
        all_sl = np.empty(total_group_docs, dtype=np.int32)
        all_so = np.empty(total_group_bins + 1, dtype=np.int32)
        all_so[0] = 0

        tok_cursor = 0
        bin_cursor = 0
        doc_cursor = 0
        for bi in batch_range:
            start, end, raw_lens, flat_idx, bin_counts, bins_len, trunc_lens = plans[bi]
            so = offs_all[start : end + 1]
            base = int(so[0])
            ro = so - base
            sv = vals_typed[base : int(so[-1])]
            count = end - start
            n_bins = len(bins_len)

            t_lens = trunc_lens[flat_idx]
            r_lens = raw_lens[flat_idx]
            total_toks = batch_toks[bi]

            dst_v = all_v[tok_cursor : tok_cursor + total_toks]
            if total_toks > 0:
                use_i64_idx = len(sv) > _INT32_MAX or total_toks > _INT32_MAX or ar32 is None
                idx_dtype = np.int64 if use_i64_idx else np.int32
                t_idx = t_lens.astype(idx_dtype, copy=False)
                s_idx = ro[:-1][flat_idx].astype(idx_dtype, copy=False)
                ends = np.cumsum(t_idx, dtype=idx_dtype)
                starts_dst = ends - t_idx
                idx_map = np.repeat(starts_dst - s_idx, t_idx)
                ar_slice = np.arange(total_toks, dtype=np.int64) if use_i64_idx else ar32[:total_toks]
                np.subtract(ar_slice, idx_map, out=idx_map)

                if add_eos:
                    eos_pos = ends[r_lens < seq_length] - 1
                    if len(sv) > 0:
                        if len(eos_pos):
                            idx_map[eos_pos] = 0
                        np.take(sv, idx_map, out=dst_v)
                    if len(eos_pos):
                        dst_v[eos_pos] = eos_val
                else:
                    np.take(sv, idx_map, out=dst_v)

            if n_bins > 0:
                row_offs_b = np.cumsum(bins_len, dtype=np.int32) + tok_cursor
                all_ro[bin_cursor + 1 : bin_cursor + 1 + n_bins] = row_offs_b
                seq_offs_b = np.cumsum(bin_counts, dtype=np.int32) + doc_cursor
                all_so[bin_cursor + 1 : bin_cursor + 1 + n_bins] = seq_offs_b
            if count > 0:
                all_sl[doc_cursor : doc_cursor + count] = t_lens

            tok_cursor += total_toks
            bin_cursor += n_bins
            doc_cursor += count

        return pa.table(
            {
                "input_ids": pa.ListArray.from_arrays(
                    pa.array(all_ro, type=pa.int32()), pa.array(all_v, type=val_type)
                ),
                "seq_lengths": pa.ListArray.from_arrays(
                    pa.array(all_so, type=pa.int32()), pa.array(all_sl, type=pa.int32())
                ),
            }
        )

    if len(groups) == 1:
        return _materialize_group(groups[0])
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        return pa.concat_tables(list(pool.map(_materialize_group, groups)))


def supports_fast_text_pack(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether ``dataset`` can take the fused zero-copy raw-text tokenize + BFD packing path."""
    return (
        config.pack_sequences
        and config.packing_strategy == "bfd"
        and 0 < config.max_length <= _MAX_ARROW_CHUNK_TOKENS // _PACK_BATCH_ROWS
        and config.tokenizer_backend == "hf"
        and _coordinated_map._pack_batches is _coordinated_map._DEFAULT_PACK_BATCHES
        and supports_fast_text_tokenization(tokenizer, config)
        and supports_fast_text_dataset(dataset, config)
    )


def _compute_backend_hash(shared_tok: Tokenizer, canonical_json: str | None) -> str:
    """Deterministic 64-bit hex digest of the canonical clean backend tokenizer JSON."""
    payload = shared_tok.to_str() if canonical_json is None else canonical_json
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    include_attention_mask: bool = True,
) -> Dataset:
    """Tokenize a raw-text split via verified zero-copy ``gigatoken``, else forked COW / threaded HF Rust backend."""
    original_len = len(dataset)
    truncate = not config.pack_sequences
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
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
        raw_col = dataset.data.column(config.text_field)
        indices = dataset._indices.column(0) if dataset._indices is not None else None
        native_model = _try_resolve_native_bpe_model(
            tokenizer,
            split_special_tokens=split_special_tokens,
            num_proc=num_proc,
        )
        native_table: pa.Table | None = None
        if native_model is not None:
            eos_id = native_model.eos_id if _is_deferred_local_tokenizer(tokenizer) else tokenizer.eos_token_id
            add_eos = config.append_eos and eos_id is not None
            cap = max(0, config.max_length - 1 if add_eos else config.max_length)
            if eos_id is None or 0 <= eos_id <= _INT32_MAX:
                valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                native_chunks = encode_native_bpe_chunks(
                    native_model,
                    valid_chunks,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    cap=cap,
                    num_proc=num_proc,
                )
                if native_chunks is not None:
                    native_table = _assemble_tokenized_table(
                        native_chunks,
                        pa.list_(pa.int32()),
                        include_attention_mask=include_attention_mask,
                    )
                    backend_hash = native_model.backend_hash

        if native_table is not None:
            table = native_table
        else:
            deferred_res = (
                _try_resolve_deferred_gigatoken(
                    tokenizer,
                    raw_col,
                    indices,
                    original_len=original_len,
                    split_special_tokens=split_special_tokens,
                )
                if _is_deferred_local_tokenizer(tokenizer)
                else None
            )
            if deferred_res is not None:
                gt_tok, vocab_size, eos_id, backend_hash = deferred_res
                add_eos = config.append_eos and eos_id is not None
                cap = max(0, config.max_length - 1 if add_eos else config.max_length)
                use_int32 = vocab_size <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
                list_id_type = pa.list_(pa.int32() if use_int32 else pa.int64())
                valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                offs_all, vals_all = _encode_gigatoken_flat(gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos)
                table = _build_tokenized_table_from_flat(
                    offs_all,
                    vals_all,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    cap=cap,
                    use_int32=use_int32,
                    list_id_type=list_id_type,
                    include_attention_mask=include_attention_mask,
                    num_proc=num_proc,
                )
            else:
                if _is_deferred_local_tokenizer(tokenizer):
                    tokenizer._materialize()
                eos_id = tokenizer.eos_token_id
                add_eos = config.append_eos and eos_id is not None
                cap = max(0, config.max_length - 1 if add_eos else config.max_length)
                use_int32 = len(tokenizer) <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
                list_id_type = pa.list_(pa.int32() if use_int32 else pa.int64())
                shared_tok, canonical_json = _resolve_clean_tokenizer(
                    tokenizer.backend_tokenizer, split_special_tokens
                )
                gt_tok = _try_resolve_verified_gigatoken(
                    tokenizer,
                    shared_tok,
                    raw_col,
                    indices,
                    original_len=original_len,
                    split_special_tokens=split_special_tokens,
                )
                if gt_tok is not None:
                    valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                    if canonical_json is None and num_proc > 1:
                        with ThreadPoolExecutor(max_workers=1) as hash_pool:
                            hash_future = hash_pool.submit(_compute_backend_hash, shared_tok, None)
                            offs_all, vals_all = _encode_gigatoken_flat(
                                gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos
                            )
                            backend_hash = hash_future.result()
                    else:
                        offs_all, vals_all = _encode_gigatoken_flat(
                            gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos
                        )
                        backend_hash = _compute_backend_hash(shared_tok, canonical_json)
                    table = _build_tokenized_table_from_flat(
                        offs_all,
                        vals_all,
                        eos_id=eos_id,
                        add_eos=add_eos,
                        truncate=truncate,
                        cap=cap,
                        use_int32=use_int32,
                        list_id_type=list_id_type,
                        include_attention_mask=include_attention_mask,
                        num_proc=num_proc,
                    )
                else:
                    backend_hash = _compute_backend_hash(shared_tok, canonical_json)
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
                            tables = [
                                _tokenize_slice(raw_col, indices, start, end, **slice_kwargs) for start, end in ranges
                            ]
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


def fast_tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Fused raw-text tokenization + bit-exact TRL BFD packing without intermediate IPC or a 2nd fork pool."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    original_len = len(dataset)
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
    num_proc = resolve_map_num_proc(config.num_proc)
    logger.info(f"Tokenizing and packing {split_name} split ({original_len} examples)...")

    def _run() -> Dataset:
        raw_col = dataset.data.column(config.text_field)
        indices = dataset._indices.column(0) if dataset._indices is not None else None
        bfd_pool = getattr(tokenizer, "__dict__", {}).get("_halo_bfd_planner_pool")
        native_model = _try_resolve_native_bpe_model(
            tokenizer,
            split_special_tokens=split_special_tokens,
            num_proc=num_proc,
        )
        native_packed: tuple[pa.Table, int] | None = None
        if native_model is not None:
            eos_id = native_model.eos_id if _is_deferred_local_tokenizer(tokenizer) else tokenizer.eos_token_id
            add_eos = config.append_eos and eos_id is not None
            if eos_id is None or 0 <= eos_id <= _INT32_MAX:
                valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                native_packed = encode_and_pack_bfd_native(
                    native_model,
                    valid_chunks,
                    seq_length=config.max_length,
                    batch_rows=_PACK_BATCH_ROWS,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    num_proc=num_proc,
                )

        if native_packed is not None:
            packed_table, kept_len = native_packed
            backend_hash = native_model.backend_hash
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
        else:
            deferred_res = (
                _try_resolve_deferred_gigatoken(
                    tokenizer,
                    raw_col,
                    indices,
                    original_len=original_len,
                    split_special_tokens=split_special_tokens,
                )
                if _is_deferred_local_tokenizer(tokenizer)
                else None
            )
            if deferred_res is not None:
                gt_tok, vocab_size, eos_id, backend_hash = deferred_res
                add_eos = config.append_eos and eos_id is not None
                use_int32 = vocab_size <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
                valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                offs_all, vals_all = _encode_gigatoken_flat(gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos)
                kept_len = len(offs_all) - 1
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
                packed_table = _pack_bfd_from_flat(
                    offs_all,
                    vals_all,
                    seq_length=config.max_length,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    use_int32=use_int32,
                    num_proc=num_proc,
                    bfd_planner_pool=bfd_pool,
                )
            else:
                if _is_deferred_local_tokenizer(tokenizer):
                    tokenizer._materialize()
                eos_id = tokenizer.eos_token_id
                add_eos = config.append_eos and eos_id is not None
                use_int32 = len(tokenizer) <= _INT32_MAX and (eos_id is None or 0 <= eos_id <= _INT32_MAX)
                list_id_type = pa.list_(pa.int32() if use_int32 else pa.int64())
                shared_tok, canonical_json = _resolve_clean_tokenizer(
                    tokenizer.backend_tokenizer, split_special_tokens
                )
                gt_tok = _try_resolve_verified_gigatoken(
                    tokenizer,
                    shared_tok,
                    raw_col,
                    indices,
                    original_len=original_len,
                    split_special_tokens=split_special_tokens,
                )
                if gt_tok is not None:
                    valid_chunks = _extract_valid_string_chunks(raw_col, indices)
                    if canonical_json is None and num_proc > 1:
                        with ThreadPoolExecutor(max_workers=1) as hash_pool:
                            hash_future = hash_pool.submit(_compute_backend_hash, shared_tok, None)
                            offs_all, vals_all = _encode_gigatoken_flat(
                                gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos
                            )
                            backend_hash = hash_future.result()
                    else:
                        offs_all, vals_all = _encode_gigatoken_flat(
                            gt_tok, valid_chunks, num_proc=num_proc, add_eos=add_eos
                        )
                        backend_hash = _compute_backend_hash(shared_tok, canonical_json)
                    kept_len = len(offs_all) - 1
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
                    packed_table = _pack_bfd_from_flat(
                        offs_all,
                        vals_all,
                        seq_length=config.max_length,
                        eos_id=eos_id,
                        add_eos=add_eos,
                        use_int32=use_int32,
                        num_proc=num_proc,
                        bfd_planner_pool=bfd_pool,
                    )
                else:
                    backend_hash = _compute_backend_hash(shared_tok, canonical_json)
                    use_fork = (
                        sys.platform.startswith("linux")
                        and hasattr(os, "fork")
                        and num_proc > 1
                        and original_len >= _MIN_ROWS_PER_WORKER * 2
                    )
                    env_parallel = os.environ.get("TOKENIZERS_PARALLELISM")
                    rayon_enabled = env_parallel is None or env_parallel.strip().lower() not in _FALSY_PARALLELISM_ENV
                    num_workers = (
                        1 if rayon_enabled else max(1, min(num_proc, max(1, original_len // _MIN_ROWS_PER_WORKER)))
                    )
                    num_tasks = 1 if num_workers == 1 else min(original_len, num_workers * _TASKS_PER_WORKER)
                    slice_kwargs = {
                        "shared_tok": shared_tok,
                        "eos_id": eos_id,
                        "add_eos": add_eos,
                        "truncate": False,
                        "cap": max(0, config.max_length - 1 if add_eos else config.max_length),
                        "list_id_type": list_id_type,
                        "include_attention_mask": False,
                    }
                    if use_fork:
                        tok_table = _tokenize_forked(raw_col, indices, num_proc, **slice_kwargs)
                    else:
                        ranges = _partition_by_byte_length(raw_col, indices, num_tasks)
                        if num_workers == 1 or len(ranges) == 1:
                            tables = [
                                _tokenize_slice(raw_col, indices, start, end, **slice_kwargs) for start, end in ranges
                            ]
                        else:
                            with ThreadPoolExecutor(max_workers=min(num_workers, len(ranges))) as pool:
                                futures = [
                                    pool.submit(_tokenize_slice, raw_col, indices, start, end, **slice_kwargs)
                                    for start, end in ranges
                                ]
                                tables = [future.result() for future in futures]
                        tok_table = pa.concat_tables(tables)
                    kept_len = tok_table.num_rows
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
                    tok_ds = Dataset(InMemoryTable(tok_table)).with_format("arrow")
                    starts = range(0, kept_len, _PACK_BATCH_ROWS)
                    packed_parts = _try_fast_pack_bfd_in_memory(tok_ds, starts, config.max_length, num_proc)
                    if packed_parts is None:
                        packer = _coordinated_map._TRL_PACKERS["bfd"]
                        packed_parts = [packer(tok_ds[s : s + _PACK_BATCH_ROWS], config.max_length) for s in starts]
                    non_empty = [chunk for chunk in packed_parts if chunk.num_rows > 0]
                    packed_table = pa.concat_tables(non_empty) if non_empty else packed_parts[0]

        fp_payload = (
            f"{rank_stable_dataset_id(dataset)}|{original_len}|{kept_len}|{config.text_field}"
            f"|{config.max_length}|{config.append_eos}|bfd|{eos_id}|{split_special_tokens}|{backend_hash}"
        )
        fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:32]
        packed = Dataset(InMemoryTable(packed_table), fingerprint=fingerprint)
        stamp_cache_key(packed, f"text_batch_pack_{fingerprint}")
        return packed

    return run_load_rank_first(_run, operation_name=f"tokenizing and packing {split_name}")
