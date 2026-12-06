"""World reduction and EP gradient synchronization for Nemotron-H training forwards."""

from collections.abc import Callable

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.families.nemotron_ep_sync import install_coalesced_dp_allreduce
from halo.models.families.nemotron_h import configure_nemotron_training_forward


def _reduce_world_max(tensor: torch.Tensor) -> None:
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)


def get_world_max_reducer() -> Callable[[torch.Tensor], None] | None:
    """Return the default group's in-place MAX reducer, or None when no peer participates."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        return _reduce_world_max
    return None


def configure_nemotron_training() -> None:
    configure_nemotron_training_forward(
        install_ep_sync=install_coalesced_dp_allreduce,
        world_max_reducer=get_world_max_reducer,
    )
