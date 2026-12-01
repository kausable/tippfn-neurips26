"""Value normalisation and missing-value handling for one model input item.

RDTC targets are squashed with ``tanh(rdtc / 0.2)``. Every other active column
(target or feature) is centred on its median and scaled with
``asinh(x / s)``, ``s = max(0.01, q75 - q25)``. Both statistics are computed per
column from the *observed prefix*: valid rows before the first row in which a
non-RDTC target is masked. Missing values are then forward-filled and the rest
set to zero.

All functions work in place on single-item tensors ``actions [L, A]`` and
``features [L, F]``, whose first ``num_actions`` / ``num_features`` slots are
active.
"""

from __future__ import annotations

import torch
from torch import Tensor

RDTC_SCALE = 0.2
ASINH_WIDTH = 0.5
ASINH_MIN_SCALE = 0.01


def rdtc_transform(rdtc: Tensor, scale: float = RDTC_SCALE) -> Tensor:
    """Map RDTC to (-1, 1); the model predicts quantiles on this scale."""
    return torch.tanh(rdtc / scale)


def observed_prefix(
    mask: Tensor, valid_mask: Tensor, signal_slots: list[int]
) -> Tensor:
    """Valid rows before the first valid row with a masked signal target.

    Without any masked signal target this is every valid row.
    """
    if signal_slots:
        predicted = mask[:, signal_slots].any(dim=1) & valid_mask
    else:
        predicted = torch.zeros_like(valid_mask)
    first = torch.nonzero(predicted)
    if first.numel() == 0:
        return valid_mask.clone()
    prefix = torch.zeros_like(valid_mask)
    prefix[: int(first[0])] = True
    return prefix & valid_mask


def _median(values: Tensor) -> Tensor:
    """Per-column median over the rows in which every column is finite."""
    rows = torch.isfinite(values).all(dim=1)
    if not rows.any():
        return torch.zeros(values.shape[1], dtype=values.dtype)
    return torch.quantile(values[rows], 0.5, dim=0)


def _asinh_scale(column: Tensor, width: float, min_scale: float) -> float:
    """Use quantile scaling for every nonempty finite set, including short series."""
    finite = column[torch.isfinite(column)]
    if finite.numel() == 0:
        return 1.0
    low = torch.quantile(finite, 0.5 - width / 2)
    high = torch.quantile(finite, 0.5 + width / 2)
    return max(float(high - low), min_scale)


def normalize_(
    actions: Tensor,
    features: Tensor,
    mask: Tensor,
    valid_mask: Tensor,
    num_actions: int,
    num_features: int,
    rdtc_slot: int = 0,
    fallback: str = "identity",
) -> None:
    """Apply the RDTC transform and robust scaling in place.

    Args:
        actions: Target values ``[L, A]``.
        features: Feature values ``[L, F]``.
        mask: ``[L, A]``, True for masked targets.
        valid_mask: ``[L]``, False for padding rows.
        num_actions: Number of active target slots.
        num_features: Number of active feature slots.
        rdtc_slot: Target slot holding RDTC.
        fallback: What to do when the observed prefix is empty: ``"identity"``
            leaves the columns unscaled (synthetic data), ``"all_valid"`` takes
            the statistics from all valid rows (real-world data).
    """
    actions[:, rdtc_slot] = rdtc_transform(actions[:, rdtc_slot])

    signal_slots = [s for s in range(num_actions) if s != rdtc_slot]
    if not signal_slots and num_features == 0:
        return
    fit_rows = observed_prefix(mask, valid_mask, signal_slots)
    if not fit_rows.any():
        if fallback == "identity":
            return
        if fallback != "all_valid":
            raise ValueError(f"unknown fallback {fallback!r}")
        fit_rows = valid_mask

    values = torch.cat([actions[:, signal_slots], features[:, :num_features]], dim=1)
    values = values - _median(values[fit_rows])
    fit = values[fit_rows]
    scales = [
        _asinh_scale(fit[:, c], ASINH_WIDTH, ASINH_MIN_SCALE)
        for c in range(values.shape[1])
    ]
    values = torch.asinh(values / torch.tensor(scales, dtype=values.dtype))

    actions[:, signal_slots] = values[:, : len(signal_slots)]
    features[:, :num_features] = values[:, len(signal_slots) :]


def add_finite_indicator_(
    actions: Tensor,
    features: Tensor,
    valid_mask: Tensor,
    num_actions: int,
    num_features: int,
) -> None:
    """Write a per-row "all active values finite" flag into the first free feature
    slot.

    The slot stays inactive (its column index remains -1), so the model does not
    attend to it; the flag is kept for parity with the paper-time inputs.
    """
    if num_features >= features.shape[1]:
        raise ValueError("no free feature slot for the finite indicator")
    values = torch.cat([actions[:, :num_actions], features[:, :num_features]], dim=1)
    finite = torch.isfinite(values).all(dim=1).to(features.dtype)
    features[:, num_features] = finite * valid_mask.to(features.dtype)


def forward_fill_(values: Tensor, nan_only: bool = False) -> None:
    """Replace missing entries by the last earlier non-missing entry of their column.

    Missing means non-finite, or only NaN with ``nan_only`` (the training-time
    behaviour). Leading missing entries are left as they are.
    """
    missing = torch.isnan(values) if nan_only else ~torch.isfinite(values)
    if not missing.any():
        return
    rows = torch.arange(values.shape[0]).unsqueeze(1).expand_as(values)
    last = torch.where(missing, -1, rows).cummax(dim=0).values
    fill = missing & (last >= 0)
    values[fill] = torch.gather(values, 0, last.clamp_min(0))[fill]


def zero_nonfinite_(values: Tensor) -> None:
    values[~torch.isfinite(values)] = 0.0
