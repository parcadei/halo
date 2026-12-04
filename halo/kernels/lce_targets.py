"""Loss-target geometry shared by CPU collators and the fused causal-LM head."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

LCE_VALID_INDICES_KEY = "_halo_lce_valid_indices"
LCE_VALID_TARGETS_KEY = "_halo_lce_valid_targets"
LCE_LABELS_SHAPE_KEY = "_halo_lce_labels_shape"


def compact_lce_targets(
    labels: torch.Tensor,
    *,
    shift: bool = True,
    ignore_index: int = LABEL_IGNORE_INDEX,
    precomputed: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return supervised row indices and targets, accepting precomputed rows only if they match live labels."""
    shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:] if shift else labels
    flat = shifted.reshape(-1)
    supervised = flat != ignore_index
    indices, targets = precomputed
    if (
        isinstance(indices, torch.Tensor)
        and isinstance(targets, torch.Tensor)
        and indices.ndim == 1
        and indices.shape == targets.shape
        and indices.dtype == targets.dtype == torch.long
        and indices.device == targets.device == labels.device
        and indices.layout == targets.layout == torch.strided
        and indices.numel() <= flat.numel()
    ):
        # Bounds, strict order and the live count together prove that no supervised row is missing or repeated.
        in_bounds = (indices >= 0) & (indices < flat.numel())
        safe_indices = torch.where(in_bounds, indices, 0)
        matches = (
            (supervised.count_nonzero() == indices.numel())
            & in_bounds.all()
            & (indices[1:] > indices[:-1]).all()
            & ((targets != ignore_index) & (flat.index_select(0, safe_indices) == targets)).all()
        )
        if bool(matches):
            return indices, targets
    indices = torch.nonzero(supervised, as_tuple=False).squeeze(-1)
    return indices, flat.index_select(0, indices)
