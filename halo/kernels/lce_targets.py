"""Loss-target geometry shared by CPU collators and the fused causal-LM head."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

LCE_VALID_INDICES_KEY = "_halo_lce_valid_indices"
LCE_VALID_TARGETS_KEY = "_halo_lce_valid_targets"
LCE_LABELS_SHAPE_KEY = "_halo_lce_labels_shape"


def compact_lce_targets(
    labels: torch.Tensor, *, shift: bool = True, ignore_index: int = LABEL_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened supervised row indices and targets, shifting unshifted labels within each row."""
    shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:] if shift else labels
    flat = shifted.reshape(-1)
    indices = torch.nonzero(flat != ignore_index, as_tuple=False).squeeze(-1)
    return indices, flat.index_select(0, indices)
