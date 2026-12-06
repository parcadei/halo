"""Fail-closed Hopper Triton programmatic dependent launch support.

The helper probes Triton's PDL intrinsics once per CUDA device before a run uses them. It returns no launch options on
unsupported devices, in interpreter mode, during graph capture before probing, or after a failed probe.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from halo.env import env_flag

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


def _is_triton_interpret() -> bool:
    return env_flag("TRITON_INTERPRET", default=False)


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
    """Compile and launch one PDL smoke kernel on ``device``."""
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
    """Return whether the opt-in PDL path was probed successfully for ``device``."""
    if not env_flag(_PDL_ENV_VAR, default=False) or _is_triton_interpret():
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
    if _is_cuda_graph_capturing():
        return False

    ok = _probe_pdl_launch(dev)
    _PDL_PROBE_CACHE[dev_idx] = ok
    return ok


def pdl_launch_kwargs(use_pdl: bool) -> dict[str, Any]:
    """Return the Triton launch option only when the device probe passed."""
    return {"launch_pdl": True} if use_pdl else {}


def clear_pdl_cache() -> None:
    """Clear the device probe cache for tests and process setup."""
    _PDL_PROBE_CACHE.clear()


__all__ = ["clear_pdl_cache", "pdl_launch_kwargs", "triton_pdl_enabled"]
