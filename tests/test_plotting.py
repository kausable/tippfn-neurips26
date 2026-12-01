import numpy as np
import pytest

from tippfn.inference import Prediction

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from tippfn.plotting import plot_prediction  # noqa: E402


def test_plot_prediction_draws_context_window_and_forecast():
    rng = np.random.default_rng(0)
    n_obs, horizon, levels = 20, 10, np.linspace(0, 1, 101)[1:-1]
    q = np.sort(rng.uniform(-1, 1, size=(n_obs + horizon, len(levels))), axis=1)
    prediction = Prediction(
        q,
        levels,
        np.arange(n_obs + horizon) >= n_obs,
        np.arange(n_obs + horizon, dtype=float),
    )
    query = np.column_stack(
        [np.arange(n_obs), rng.normal(size=n_obs), rng.normal(size=n_obs)]
    )
    context = [
        np.column_stack(
            [
                np.arange(15),
                rng.normal(size=15),
                rng.normal(size=15),
                np.linspace(1, 0, 15),
            ]
        )
    ]
    fig, (ax_r, ax_s) = plot_prediction(
        prediction,
        query,
        ["time", "x", "y"],
        context=context,
        truth=np.linspace(0.5, 0, n_obs + horizon),
        critical_index=25,
    )
    assert ax_s.get_xlim()[1] == pytest.approx(15 + n_obs + horizon - 0.5)
    labels = {line.get_label() for line in ax_r.get_lines()}
    assert {"truth", "nowcast", "forecast"} <= labels
    assert len(ax_r.collections) >= 2  # the two quantile bands
    matplotlib.pyplot.close(fig)


def _toy(n_obs, horizon, rng):
    levels = np.linspace(0, 1, 101)[1:-1]
    q = np.sort(rng.uniform(-1, 1, size=(n_obs + horizon, len(levels))), axis=1)
    p = Prediction(
        q,
        levels,
        np.arange(n_obs + horizon) >= n_obs,
        np.arange(n_obs + horizon, dtype=float),
    )
    query = np.column_stack([np.arange(n_obs), rng.normal(size=n_obs)])
    return p, query


@pytest.mark.parametrize(
    "n_obs, horizon, critical_index, delta_label",
    [
        (128, 64, 157, True),  # transition in the forecast: W and Delta
        (96, 30, 80, False),  # transition inside the window: no Delta arrow
        (32, 20, 200, False),  # transition beyond the plotted rows
        (128, 0, None, False),  # no forecast, no transition
        (16, 8, 17, False),  # short window: arrow without label
    ],
)
def test_plot_prediction_annotations(n_obs, horizon, critical_index, delta_label):
    rng = np.random.default_rng(1)
    p, query = _toy(n_obs, horizon, rng)
    context = [
        np.column_stack([np.arange(160), rng.normal(size=160), np.linspace(1, 0, 160)])
    ] * 2
    fig, (ax_r, ax_s) = plot_prediction(
        p, query, ["time", "x"], context=context, critical_index=critical_index
    )
    texts = [t.get_text() for t in ax_r.texts]
    assert (r"$\Delta$" in texts) == delta_label
    assert [t.get_text() for t in ax_s.get_yticklabels()] == ["x"]
    matplotlib.pyplot.close(fig)
