import numpy as np
import pytest
import torch

from tippfn.columns import ColumnLayout
from tippfn.normalize import _asinh_scale
from tippfn.preprocess import build_eval_item, extend_query


@pytest.mark.parametrize("n", [1, 8, 9, 10])
def test_nonempty_scale_uses_iqr_at_every_sample_count(n):
    values = torch.arange(n, dtype=torch.float32)
    column = torch.cat(
        [values, torch.tensor([float("nan"), float("inf"), -float("inf")])]
    )
    # For 0, ..., n-1, linear q75-q25 is (n-1)/2, including zero at n=1.
    expected = max((n - 1) / 2, 0.01)
    assert _asinh_scale(column, width=0.5, min_scale=0.01) == pytest.approx(expected)


@pytest.mark.parametrize("n", [1, 8, 9, 10])
def test_constant_nonempty_scale_uses_minimum(n):
    assert _asinh_scale(torch.full((n,), 7.0), 0.5, 0.01) == 0.01


@pytest.mark.parametrize("values", [[], [float("nan"), float("inf"), -float("inf")]])
def test_empty_finite_set_keeps_identity_scale(values):
    assert _asinh_scale(torch.tensor(values, dtype=torch.float32), 0.5, 0.01) == 1.0


def test_eight_observed_values_use_iqr_before_forecast_padding():
    layout = ColumnLayout(("episode_id", "time", "rel_distance_to_crit", "signal"))
    t = np.arange(8, dtype=np.float32)
    window = np.column_stack([np.zeros(8), t, 1 - t / 7, t])
    query, future = extend_query(window, layout, window_size=8, query_length=24)
    item = build_eval_item(
        [],
        query,
        future,
        layout,
        ["rel_distance_to_crit"],
        ["signal"],
        synthetic=False,
        window_size=8,
        query_length=24,
        seed=42,
    )
    # The eight available values have median=3.5 and IQR=3.5. The sixteen
    # hidden placeholders must affect neither statistic nor its sample count.
    expected = torch.asinh((torch.arange(8, dtype=torch.float32) - 3.5) / 3.5)
    torch.testing.assert_close(item["features"][:8, 0], expected, rtol=0, atol=0)
    assert (item["features"][item["is_future_row"]] == 0).all()
