"""Stack single items into model batches."""

from __future__ import annotations

import torch
from torch import Tensor

MODEL_INPUTS = (
    "actions",
    "features",
    "mask",
    "ids",
    "valid_mask",
    "is_context_row",
    "action_column_indices",
    "feature_column_indices",
)


def collate(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stack equally padded items along a new batch axis.

    Every key present in all items is stacked; :func:`model_inputs` selects the
    model's arguments.
    """
    keys = set.intersection(*(set(item) for item in items))
    return {k: torch.stack([item[k] for item in items]) for k in sorted(keys)}


def model_inputs(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    """The subset of ``batch`` that :class:`tippfn.model.TipPFN` takes."""
    return {k: batch[k] for k in MODEL_INPUTS}
