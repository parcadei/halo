"""Fail-closed Hopper (SM90+) Triton Programmatic Dependent Launch (PDL) helper.

Uses Triton 3.6's built-in ``tl.extra.cuda.gdc_wait()`` and ``tl.extra.cuda.gdc_launch_dependents()``
primitives with ``launch_pdl=True`` on ``cuLaunchKernelEx``. Inside CUDA 13 stream capture
(``torch.cuda.graph``), the driver records ``cudaLaunchAttributeProgrammaticStreamSerialization``
automatically without manual graph-node patching.

Controlled by ``HALO_TRITON_PDL`` (default enabled). Always fails closed to ``False`` on CPU,
ROCm, pre-SM90 GPUs, ``TRITON_INTERPRET=1``, missing Triton intrinsics, active CUDA graph capture
before probing, or any compile/launch probe error.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

_PDL_ENV_VAR = "HALO_TRITON_PDL"
_PDL_PROBE_CACHE: dict[int, bool] = {}

if triton is not None:

    @triton.jit
    def _pdl_smoke_kernel(out_ptr, USE_PDL: tl.constexpr):
        pid = tl.program_id(0)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        tl.store(out_ptr + pid, 1.0)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in ("0", "false", "no", "off")


def _is_triton_interpret() -> bool:
    raw = os.environ.get("TRITON_INTERPRET", "0")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _has_pdl_intrinsics() -> bool:
    if triton is None or tl is None:
        return False
    extra = getattr(tl, "extra", None)
    cuda_extra = getattr(extra, "cuda", None)
    return bool(
        cuda_extra is not None
        and hasattr(cuda_extra, "gdc_wait")
        and hasattr(cuda_extra, "gdc_launch_dependents")
    )


def _probe_pdl_launch(device: torch.device) -> bool:
    """One-shot compile + launch smoke test verifying ``gdc_wait``, ``gdc_launch_dependents``, and
    ``launch_pdl=True`` work end-to-end on ``device``."""
    try:
        buf = torch.zeros((1,), device=device, dtype=torch.float32)
        _pdl_smoke_kernel[(1,)](buf, USE_PDL=True, launch_pdl=True)
        return float(buf.item()) == 1.0
    except Exception as exc:
        logger.debug("Triton PDL smoke probe failed on %s: %s", device, exc)
        return False


def _resolve_cuda_device(device: torch.device | str | int | None) -> torch.device | None:
    if device is None:
        if not torch.cuda.is_available():
            return None
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if dev.index is None:
        if not torch.cuda.is_available():
            return None
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def triton_pdl_enabled(device: torch.device | str | int | None = None) -> bool:
    """Return ``True`` iff Hopper+ Triton PDL is enabled and verified on ``device``."""
    if _env_disabled(_PDL_ENV_VAR) or _is_triton_interpret():
        return False
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        return False
    dev = _resolve_cuda_device(device)
    if dev is None:
        return False

    dev_idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    cached = _PDL_PROBE_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    if not _has_pdl_intrinsics():
        _PDL_PROBE_CACHE[dev_idx] = False
        return False

    try:
        sm_major, _ = torch.cuda.get_device_capability(dev)
    except Exception:
        _PDL_PROBE_CACHE[dev_idx] = False
        return False

    if sm_major < 9:
        _PDL_PROBE_CACHE[dev_idx] = False
        return False

    # Never compile or synchronize a probe kernel inside an active CUDA graph capture stream.
    if _is_cuda_graph_capturing():
        return False

    ok = _probe_pdl_launch(dev)
    _PDL_PROBE_CACHE[dev_idx] = ok
    return ok


def pdl_launch_kwargs(use_pdl: bool) -> dict[str, Any]:
    """Return ``{"launch_pdl": True}`` only when PDL is active; empty dict otherwise."""
    return {"launch_pdl": True} if use_pdl else {}


def clear_pdl_cache() -> None:
    """Reset the per-device PDL probe cache (intended for unit tests)."""
    _PDL_PROBE_CACHE.clear()


__all__ = [
    "clear_pdl_cache",
    "pdl_launch_kwargs",
    "triton_pdl_enabled",
]
