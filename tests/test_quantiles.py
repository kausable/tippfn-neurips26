import math

import torch

from tippfn.quantiles import (
    inverse_rdtc_transform,
    median,
    pinball_loss,
    quantile_levels,
    sort_quantiles,
)


def test_levels():
    levels = quantile_levels()
    assert levels.shape == (99,)
    torch.testing.assert_close(levels, torch.arange(1, 100) / 100)


def test_sort_and_median():
    raw = torch.randn(3, 99)
    assert (sort_quantiles(raw).diff(dim=-1) >= 0).all()
    torch.testing.assert_close(median(raw), raw.median(dim=-1).values)


def test_pinball_loss():
    quantiles = torch.zeros(3, 99)
    target = torch.tensor([1.0, -1.0, math.nan])
    loss = pinball_loss(quantiles, target)
    torch.testing.assert_close(loss, torch.tensor([0.5, 0.5, 0.0]))


def test_inverse_rdtc_transform():
    rdtc = torch.tensor([-0.3, 0.0, 0.05, 0.4])
    torch.testing.assert_close(inverse_rdtc_transform(torch.tanh(rdtc / 0.2)), rdtc)
