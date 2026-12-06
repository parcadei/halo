"""Warm-up probe for Triton Programmatic Dependent Launch on Hopper and newer CUDA devices."""

import logging
import os

import torch

from halo.env import env_flag, parse_flag

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

_probe_cache: dict[int, bool] = {}

if triton is not None:

    @triton.jit
    def _pdl_smoke_kernel(out_ptr):
        tl.extra.cuda.gdc_wait()
        tl.store(out_ptr, 1.0)
        tl.extra.cuda.gdc_launch_dependents()


def warm_triton_pdl(device: torch.device) -> None:
    """Probe one CUDA device outside capture; an unsupported launch leaves PDL off."""
    if (
        not env_flag("HALO_TRITON_PDL")
        or device.type != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or parse_flag(os.environ.get("TRITON_INTERPRET", "0")) is True
    ):
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _probe_cache:
        return
    with torch.cuda.device(index):
        if torch.cuda.is_current_stream_capturing():
            return
        cuda = getattr(getattr(tl, "extra", None), "cuda", None)
        if (
            torch.cuda.get_device_capability(index)[0] < 9
            or not hasattr(cuda, "gdc_wait")
            or not hasattr(cuda, "gdc_launch_dependents")
        ):
            _probe_cache[index] = False
            return
        try:
            out = torch.zeros((), device=device, dtype=torch.float32)
            _pdl_smoke_kernel[(1,)](out, launch_pdl=True)
            _probe_cache[index] = out.item() == 1.0
        except Exception:
            logger.warning("Triton PDL probe failed on %s; using normal launches", device, exc_info=True)
            _probe_cache[index] = False


def pdl_launch_kwargs(device: torch.device) -> dict[str, bool]:
    """Return kernel and launch flags without probing, compiling or synchronizing."""
    if _probe_cache and device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        if _probe_cache.get(index, False) and env_flag("HALO_TRITON_PDL"):
            return {"USE_PDL": True, "launch_pdl": True}
    return {"USE_PDL": False}
