"""Saved-tensor hooks that replay registered elementwise and normalization operations."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_replay_tls = threading.local()


class _ReplayToken:
    __slots__ = ("fn", "args")

    def __init__(self, fn: Callable[..., torch.Tensor], args: tuple[Any, ...]):
        self.fn = fn
        self.args = args


def _replay_stack() -> list[dict[int, _ReplayToken]]:
    stack = getattr(_replay_tls, "stack", None)
    if stack is None:
        stack = _replay_tls.stack = []
    return stack


def register_tape_sac_replay(tensor: torch.Tensor, fn: Callable[..., torch.Tensor], args: tuple[Any, ...]) -> None:
    """Register a zero-extra-byte replay recipe for ``tensor`` when executing inside an active Tier-1 region."""
    stack = _replay_stack()
    if stack and torch.is_grad_enabled() and isinstance(tensor, torch.Tensor):
        stack[-1][id(tensor)] = _ReplayToken(fn, args)


def replay_rms_norm(x: torch.Tensor, norm_module: nn.Module, eps: float) -> torch.Tensor:
    """Recompute ``NemotronHRMSNorm`` using the module's live (FSDP2-unsharded) weight during backward unpack."""
    weight = norm_module.weight
    shape = (x.shape[-1],)
    with torch.no_grad():
        if weight.dtype == x.dtype:
            return F.rms_norm(x, shape, weight, eps)
        if not weight.requires_grad and x.dtype in (torch.bfloat16, torch.float16):
            return F.rms_norm(x, shape, weight.to(x.dtype), eps)
        return F.rms_norm(x.float(), shape, weight.float(), eps).type_as(x)


@contextlib.contextmanager
def tape_sac_tier1_region():
    """Active Tier-1 ``saved_tensors_hooks`` region that evicts registered cheap-FLOP activations on pack and
    recomputes them deterministically on backward unpack."""
    registry: dict[int, _ReplayToken] = {}
    stack = _replay_stack()
    stack.append(registry)

    def _pack(tensor: torch.Tensor):
        token = registry.get(id(tensor))
        return token if token is not None else tensor

    def _unpack(packed):
        if isinstance(packed, _ReplayToken):
            return packed.fn(*packed.args)
        return packed

    try:
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield
    finally:
        stack.pop()
        registry.clear()
