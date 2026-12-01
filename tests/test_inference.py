import numpy as np
import pytest
import torch

from tippfn.columns import ColumnLayout
from tippfn.inference import Prediction, predict
from tippfn.preprocess import build_eval_item, extend_query
from tippfn.quantiles import inverse_rdtc_transform


def test_predict_nowcast_and_forecast(model):
    rng = np.random.default_rng(0)
    t = np.arange(20.0)
    query = np.c_[t, rng.normal(size=(20, 2))]
    ctx = np.c_[np.arange(8.0), rng.normal(size=(8, 2)), np.linspace(1, 0, 8)]
    columns = ["time", "x", "y"]
    out = predict(model, query, columns, context=[ctx], horizon=4)
    assert out.quantiles.shape == (24, model.config.d_output)
    assert out.is_forecast.sum() == 4 and not out.is_forecast[:20].any()
    np.testing.assert_array_equal(out.time, np.arange(24.0))
    assert (np.diff(out.quantiles, axis=-1) >= 0).all()
    np.testing.assert_array_equal(out.quantiles, np.sort(out.raw_quantiles))
    assert np.isfinite(out.median).all()
    nowcast = predict(model, query, columns, context=[ctx])
    assert nowcast.quantiles.shape[0] == 20


def test_predict_rejects_too_long_inputs(model):
    query = np.c_[np.arange(40.0), np.zeros(40)]
    with pytest.raises(ValueError, match="at most"):
        predict(model, query, ["time", "x"], horizon=model.config.max_sequence_length)


@pytest.mark.parametrize("context_count", [0, 1, 2])
@pytest.mark.parametrize("feature_names", [[], ["signal"], ["signal", "other"]])
def test_real_feature_scaling_uses_only_available_values(context_count, feature_names):
    layout = ColumnLayout(
        ("episode_id", "time", "rel_distance_to_crit", "signal", "other")
    )
    t = np.arange(8, dtype=np.float32)
    window = np.column_stack([np.zeros(8), t, 1 - t / 8, 10 + t, 3 + t**2])
    context = [
        np.column_stack([np.full(8, i + 1), t, 1 - t / 7, 20 + t, 5 + t**2])
        for i in range(context_count)
    ]

    def build(query, future):
        return build_eval_item(
            context,
            query,
            future,
            layout,
            ["rel_distance_to_crit"],
            feature_names,
            synthetic=False,
            window_size=8,
            query_length=len(query),
            seed=42,
        )

    observed = build(window, np.zeros(8, dtype=bool))
    query, future = extend_query(window, layout, window_size=8, query_length=24)
    reference = None
    for placeholder in (0.0, 1e5, -1e5, np.nan):
        candidate = query.copy()
        for name in feature_names:
            candidate[future, layout.names.index(name)] = placeholder
        before = candidate.copy()
        got = build(candidate, future)
        np.testing.assert_array_equal(candidate, before)
        available = got["valid_mask"] & ~got["is_future_row"]
        torch.testing.assert_close(
            got["features"][available],
            observed["features"][observed["valid_mask"]],
            rtol=0,
            atol=0,
        )
        assert (got["features"][got["is_future_row"]] == 0).all()
        if reference is not None:
            for key in reference:
                torch.testing.assert_close(got[key], reference[key], rtol=0, atol=0)
        reference = got


def _prediction(quantiles):
    q = np.asarray(quantiles, dtype=np.float32)
    n, k = q.shape
    return Prediction(q, np.arange(1, k + 1) / (k + 1), np.zeros(n, bool), np.arange(n))


def test_prediction_sorts_quantiles_and_keeps_the_raw_output():
    raw = [[-0.5, 0.2, 0.1, 0.4, 0.3], [0.0, 0.1, 0.2, 0.3, 0.4]]
    out = _prediction(raw)
    np.testing.assert_array_equal(out.raw_quantiles, np.float32(raw))
    np.testing.assert_array_equal(out.quantiles, np.sort(np.float32(raw)))


def test_crossing_is_largest_inversion_over_any_pair_of_levels():
    out = _prediction(
        [
            [0.0, 0.1, 0.2, 0.3, 0.4],  # monotone
            [0.0, 0.3, 0.2, 0.25, 0.4],  # adjacent 0.3 > 0.2
            [0.5, 0.1, 0.2, 0.3, 0.6],  # 0.5 above three later levels
            [0.2, 0.2, 0.2, 0.2, 0.2],  # ties are not crossings
        ]
    )
    np.testing.assert_allclose(out.crossing, [0.0, 0.1, 0.4, 0.0], atol=1e-7)


def test_median_and_rdtc_quantiles_use_the_sorted_quantiles():
    rng = np.random.default_rng(0)
    raw = rng.uniform(-0.9, 0.9, size=(6, 99)).astype(np.float32)
    out = _prediction(raw)
    expected = inverse_rdtc_transform(torch.sort(torch.from_numpy(raw)).values)
    np.testing.assert_array_equal(out.rdtc_quantiles, expected.numpy())
    np.testing.assert_array_equal(out.median, expected.numpy()[:, 49])
