"""Quantile levels, decoding and the pinball loss for the TipPFN output head."""

import torch
from torch import Tensor

NUM_QUANTILES = 99
MEDIAN_INDEX = NUM_QUANTILES // 2


def quantile_levels(num_quantiles: int = NUM_QUANTILES) -> Tensor:
    """Equally spaced float32 levels in (0, 1): ``j / (n + 1)`` for ``j = 1..n``."""
    return torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]


def sort_quantiles(quantiles: Tensor) -> Tensor:
    """Remove quantile crossing by sorting along the last axis."""
    return torch.sort(quantiles, dim=-1).values


def median(quantiles: Tensor) -> Tensor:
    """Median (level 0.5) of raw model outputs ``[..., 99]``."""
    return sort_quantiles(quantiles)[..., MEDIAN_INDEX]


def pinball_loss(quantiles: Tensor, target: Tensor) -> Tensor:
    """Pinball loss averaged over quantile levels, per target element.

    Args:
        quantiles: Predicted quantiles ``[..., num_quantiles]``.
        target: Targets ``[...]``; NaN targets contribute zero loss.

    Returns:
        Loss ``[...]``.
    """
    levels = quantile_levels(quantiles.shape[-1]).to(quantiles)
    missing = torch.isnan(target)
    diff = torch.where(missing, 0.0, target).unsqueeze(-1) - quantiles
    loss = torch.where(diff >= 0, levels * diff, (levels - 1.0) * diff).mean(dim=-1)
    return torch.where(missing, 0.0, loss)


def inverse_rdtc_transform(
    value: Tensor, scale: float = 0.2, eps: float = 1e-7
) -> Tensor:
    """Map ``tanh(rdtc / scale)`` model outputs back to the RDTC scale."""
    return scale * torch.atanh(value.clamp(-1 + eps, 1 - eps))
