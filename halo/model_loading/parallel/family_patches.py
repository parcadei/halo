"""Distributed dependencies of model-family patches."""

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_QPS
from halo.kernels.gemma4_sonic_moe import configure_sonic_deepep
from halo.models.cuda_graph_blocks import set_graph_eligibility_consensus
from halo.models.introspection.config_access import model_type_matches
from halo.models.tape_sac import set_tape_sac_rank_max


def _tape_sac_rank_max(values: list[int], device: torch.device) -> list[int]:
    """COLLECTIVE: return the world MAX of each int64 value using the model's device."""
    vec = torch.tensor(values, dtype=torch.int64, device=device)
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    return [int(v) for v in vec.tolist()]


def _graph_eligibility_consensus(eligible: bool, batch_size: int, seq_len: int, device: torch.device) -> bool:
    """COLLECTIVE: accept capture only if every rank is eligible and the input shapes agree."""
    lo = torch.tensor([int(eligible), batch_size, seq_len], dtype=torch.int64, device=device)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return bool(lo[0].item() == 1 and lo[1].item() == hi[1].item() and lo[2].item() == hi[2].item())


def configure_parallel_family_patches(config) -> None:
    """Bind Gemma 4's transport inputs and collectives before model build."""
    if model_type_matches(config, "gemma4"):
        configure_sonic_deepep(
            capacity_generation=lambda: capacity_scope.generation,
            num_qps=DEEPEP_NUM_QPS,
            load_deep_ep=deep_ep,
        )
        set_tape_sac_rank_max(_tape_sac_rank_max)
        set_graph_eligibility_consensus(_graph_eligibility_consensus)
