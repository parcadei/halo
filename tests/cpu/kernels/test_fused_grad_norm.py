"""CPU unit tests for ``halo.kernels.fused_grad_norm``."""

from __future__ import annotations

import importlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from halo.kernels import fused_grad_norm as fgn


def test_build_norm_index_table_offsets_and_rejections() -> None:
    buf = torch.arange(24, dtype=torch.float32)
    t0 = buf[0:8]
    t1 = buf[8:20]
    non_contig = buf[::2]
    empty = torch.empty((0,), dtype=torch.float32)

    index, total_progs, accepted, rejected = fgn._build_norm_index_table([t0, non_contig, t1, empty])
    assert accepted == [t0, t1]
    assert len(rejected) == 2 and rejected[0] is non_contig and rejected[1] is empty
    assert total_progs == 2
    assert index.shape == (3, 2)
    assert index[0].tolist() == [0, 1]
    assert index[1].tolist() == [8, 12]
    assert index[2].tolist() == [0, 8]


def test_norm_staging_pool_reuses_completed_slots_and_syncs_at_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    pin_allocs = 0
    sync_calls = 0
    ready = [True]

    class _FakeEvent:
        def record(self, _stream=None) -> None:
            pass

        def query(self) -> bool:
            return ready[0]

        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        nonlocal pin_allocs
        if kwargs.pop("pin_memory", False):
            pin_allocs += 1
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    pool = fgn._NormStagingPool(torch.device("cpu"))
    first = pool.acquire()
    first.used = True
    assert pin_allocs == 1
    for _ in range(10):
        slot = pool.acquire()
        assert slot is first
        slot.used = True
    assert len(pool._slots) == 1 and pin_allocs == 1 and sync_calls == 0

    ready[0] = False
    for _ in range(fgn._STAGING_POOL_SLOTS - 1):
        slot = pool.acquire()
        slot.used = True
    assert len(pool._slots) == fgn._STAGING_POOL_SLOTS
    assert sync_calls == 0

    wrapped = pool.acquire()
    assert wrapped is first
    assert sync_calls == 1


def test_fused_grad_norm_sq_matches_foreach_reference_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(13)
    dev = torch.device("cpu")
    assert fgn.fused_grad_norm_sq([], device=dev).item() == 0.0

    shards = [
        torch.randn((32, 16), dtype=torch.float32),
        torch.randn((64,), dtype=torch.bfloat16),
        torch.randn((19, 7), dtype=torch.float16),
        torch.randn((8, 8), dtype=torch.float32).t(),  # non-contiguous fallback
    ]
    ref = fgn._foreach_grad_norm_sq(shards, device=dev)
    got = fgn.fused_grad_norm_sq(shards, device=dev)
    torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)

    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "0")
    assert not fgn.fused_grad_norm_enabled()
    got_off = fgn.fused_grad_norm_sq(shards, device=dev)
    torch.testing.assert_close(got_off, ref, rtol=0.0, atol=0.0)


def test_sm90_fused_grad_norm_kernel_ptx_zero_spills() -> None:
    if fgn.triton is None or not hasattr(fgn.triton, "compile"):
        pytest.skip("Triton compiler not installed in this CPU environment")
    try:
        gpu_target_cls = importlib.import_module("triton.backends.compiler").GPUTarget
        ast_source_cls = importlib.import_module("triton.compiler").ASTSource
    except Exception:
        pytest.skip("Triton compiler backend unavailable")

    target = gpu_target_cls("cuda", 90, 64)
    src = ast_source_cls(
        fn=fgn._fused_grad_norm_sq_kernel,
        signature={
            "base_ptr": "*bf16",
            "index_table": "*i64",
            "partials_ptr": "*fp32",
            "num_tensors": "i32",
        },
        constexprs={
            "TABLE_SIZE": fgn._MAX_TENSORS_PER_LAUNCH,
            "NUM_HALVINGS": fgn._NUM_HALVINGS,
            "BLOCKS_PER_PROGRAM": fgn._BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": fgn._BLOCK_SIZE,
            "VEC_ALIGNED": True,
            "ALIGN_ELEMS": 8,
        },
    )
    compiled = fgn.triton.compile(src, target=target, options={"num_warps": fgn._NUM_WARPS})
    ptx = compiled.asm["ptx"]
    assert ".local" not in ptx
    ptxas = None
    try:
        ptxas = importlib.import_module("triton.backends.nvidia.compiler").path_to_ptxas()[0]
    except Exception:
        ptxas = shutil.which("ptxas")
    if ptxas:
        with tempfile.TemporaryDirectory() as tmp:
            ptx_path = Path(tmp) / "fused_grad_norm.ptx"
            ptx_path.write_text(ptx, encoding="utf-8")
            proc = subprocess.run(
                [ptxas, "-v", "-arch=sm_90a", str(ptx_path), "-o", str(Path(tmp) / "out.cubin")],
                capture_output=True,
                text=True,
                check=True,
            )
            info = proc.stderr + proc.stdout
            m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", info)
            if m is not None:
                assert int(m.group(1)) == 0 and int(m.group(2)) == 0, info


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
