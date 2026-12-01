"""Plot a TipPFN prediction in the layout of the paper's Figure 3b.

The model input is drawn as one sequence: the context episodes, then the
observed query window, then the forecast rows. The top panel shows the RDTC
target on the model's scale, :math:`\\Lambda^* = \\tanh(\\Lambda / 0.2)`, with
the nowcast and forecast medians and their quantile bands; the bottom panel
shows the signals. Nowcast points before the last observed row were predicted
with whole-window normalization statistics (see "Input normalization" in
docs/inference.md). Needs matplotlib (``uv sync --extra figures``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tippfn.columns import RDTC, TIME
from tippfn.inference import Prediction

CONTEXT_COLOR = "#d0d0d0"
WINDOW_COLOR = "#b8e186"
FORECAST_COLOR = "#c2a5cf"
NOWCAST_LINE = "#4d9221"
FORECAST_LINE = "#7b3294"
TIP_COLOR = "#d62728"
STABLE_COLOR = "#1f77b4"
TRUTH_COLOR = "#555555"
RDTC_SCALE = 0.2


def _scaled(rdtc: np.ndarray) -> np.ndarray:
    return np.tanh(np.asarray(rdtc, dtype=float) / RDTC_SCALE)


def _normalise(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ref = ref[np.isfinite(ref)]
    centre = np.median(ref) if ref.size else 0.0
    scale = np.std(ref) if ref.size and np.std(ref) > 0 else 1.0
    return (values - centre) / scale


def _stacked(values: np.ndarray, ref: np.ndarray, row: int) -> np.ndarray:
    """``values`` scaled to a band of height 0.8 around ``-row``."""
    return -row + 0.4 * np.clip(_normalise(values, ref) / 2.5, -1.0, 1.0)


def _quantile(prediction: Prediction, level: float) -> np.ndarray:
    return prediction.quantiles[:, int(np.argmin(np.abs(prediction.levels - level)))]


def plot_prediction(
    prediction: Prediction,
    query: np.ndarray,
    columns: Sequence[str],
    *,
    context: Sequence[np.ndarray] = (),
    context_columns: Sequence[str] | None = None,
    truth: np.ndarray | None = None,
    critical_index: int | None = None,
    signal: str | None = None,
    band: tuple[float, float] = (0.1, 0.9),
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Draw context, observed window and forecast with the predicted RDTC.

    Args:
        prediction: Output of :func:`tippfn.inference.predict` for ``query``.
        query: The observed query rows passed to ``predict``.
        columns: Column names of ``query`` (as passed to ``predict``).
        context: The context episodes passed to ``predict``.
        context_columns: Their column names (default: ``columns`` plus RDTC).
        truth: Optional true RDTC of the query's observed and forecast rows.
        critical_index: Optional row of the query (counting observed and
            forecast rows) at which the transition happens; drawn as
            :math:`t_\\mathrm{crit}` with the lead time :math:`\\Delta`.
        signal: Column drawn in colour on the top row of the signal panel
            (default: the first signal column); the other signal columns are
            stacked below it in grey. Every channel is scaled by its median and
            standard deviation in the observed window.
        band: Lower and upper quantile level of the shaded bands.
        title: Optional figure title.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure and its two axes (RDTC, signals).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    columns = list(columns)
    context_columns = list(context_columns or [*columns, RDTC])
    signals = [c for c in columns if c != TIME]
    signal = signal or signals[0]
    others = [c for c in signals if c != signal]
    n_obs = len(query)
    n_all = len(prediction.quantiles)
    channels = [signal, *others]
    ref = {c: query[:, columns.index(c)] for c in channels}
    signal_height = 0.6 + 0.16 * len(channels)
    figsize = figsize or (10.0, 3.2 + signal_height)

    fig, (ax_r, ax_s) = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [2.6, signal_height]},
    )

    start = 0
    for ep in context:
        ep = np.asarray(ep, dtype=float)
        x = np.arange(start, start + len(ep))
        rdtc = ep[:, context_columns.index(RDTC)]
        tips = np.nanmin(rdtc) <= 0.05
        for ax in (ax_r, ax_s):
            ax.axvspan(
                start - 0.5,
                start + len(ep) - 0.5,
                color=CONTEXT_COLOR,
                alpha=0.25,
                lw=0,
                zorder=0,
            )
            if start:
                ax.axvline(start - 0.5, color="#8c8c8c", lw=0.8, ls="--", alpha=0.45)
        ax_r.plot(x, _scaled(rdtc), color=TRUTH_COLOR, lw=1.0, alpha=0.7)
        for row, name in enumerate(channels):
            ax_s.plot(
                x,
                _stacked(ep[:, context_columns.index(name)], ref[name], row),
                color=(TIP_COLOR if tips else STABLE_COLOR) if row == 0 else "#8a8a8a",
                lw=0.9 if row == 0 else 0.6,
                alpha=0.7,
            )
        start += len(ep)

    q0 = start
    x_obs = np.arange(q0, q0 + n_obs)
    x_all = np.arange(q0, q0 + n_all)
    for ax in (ax_r, ax_s):
        ax.axvspan(
            q0 - 0.5, q0 + n_obs - 0.5, color=WINDOW_COLOR, alpha=0.34, lw=0, zorder=0
        )
        if n_all > n_obs:
            ax.axvspan(
                q0 + n_obs - 0.5,
                q0 + n_all - 0.5,
                color=FORECAST_COLOR,
                alpha=0.34,
                lw=0,
                zorder=0,
            )
        ax.axvline(q0 - 0.5, color="#666666", lw=1.0, ls="--", alpha=0.75)

    if truth is not None:
        ax_r.plot(
            x_all[: len(truth)],
            _scaled(truth),
            color=TRUTH_COLOR,
            lw=1.0,
            label="truth",
        )
    lo, hi = _quantile(prediction, band[0]), _quantile(prediction, band[1])
    med = _quantile(prediction, 0.5)
    obs = slice(0, n_obs)
    fc = slice(n_obs - 1, n_all)
    ax_r.fill_between(x_obs, lo[obs], hi[obs], color=WINDOW_COLOR, alpha=0.42, lw=0)
    ax_r.plot(x_obs, med[obs], color=NOWCAST_LINE, lw=1.8, label="nowcast")
    if n_all > n_obs:
        ax_r.fill_between(
            x_all[fc], lo[fc], hi[fc], color=FORECAST_COLOR, alpha=0.42, lw=0
        )
        ax_r.plot(x_all[fc], med[fc], color=FORECAST_LINE, lw=1.8, label="forecast")
        ax_r.axvline(q0 + n_all - 1, color=FORECAST_LINE, lw=1.0, ls="--", alpha=0.8)
    ax_r.axvline(q0 + n_obs - 1, color=NOWCAST_LINE, lw=1.0, ls="--", alpha=0.8)
    ax_r.axhline(0.0, color="#999999", lw=0.8, ls=":")

    query_tips = critical_index is not None or (
        truth is not None and np.nanmin(truth) <= 0.05
    )
    for row, name in enumerate(channels):
        ax_s.plot(
            x_obs,
            _stacked(query[:, columns.index(name)], ref[name], row),
            color=(
                (TIP_COLOR if query_tips else STABLE_COLOR) if row == 0 else "#6f6f6f"
            ),
            lw=0.9 if row == 0 else 0.6,
        )

    ymin = -0.55
    span = q0 + n_all
    arrow_y, label_y = ymin + 0.12, ymin + 0.16

    def arrow(x0: float, x1: float, label: str, color: str) -> None:
        # Arrows and labels only where they fit: the label needs about 4% of
        # the x range, the arrow 1%.
        if (x1 - x0) / span < 0.01:
            return
        ax_r.annotate(
            "",
            (x1, arrow_y),
            (x0, arrow_y),
            arrowprops=dict(arrowstyle="<->", color=color, lw=1.0),
        )
        if (x1 - x0) / span >= 0.04:
            ax_r.text(
                (x0 + x1) / 2,
                label_y,
                label,
                color=color,
                ha="center",
                va="bottom",
                fontsize=9,
            )

    arrow(q0 - 0.5, q0 + n_obs - 1, f"$W = {n_obs}$", NOWCAST_LINE)
    if critical_index is not None and 0 <= critical_index < n_all:
        xc = q0 + critical_index
        for ax in (ax_r, ax_s):
            ax.axvline(xc, color=TIP_COLOR, lw=1.0, ls="--", alpha=0.8)
        if critical_index > n_obs - 1:
            arrow(q0 + n_obs - 1, xc, r"$\Delta$", TIP_COLOR)

    ax_r.set_ylim(ymin, 1.08)
    ax_r.set_yticks([0.0, 1.0])
    ax_r.set_yticklabels(["0", "1"])
    ax_r.set_ylabel(r"$\Lambda^*$")
    ax_s.set_yticks(-np.arange(len(channels)))
    ax_s.set_yticklabels(channels, fontsize=6)
    ax_s.set_ylim(-len(channels) + 0.4, 0.6)
    ax_s.tick_params(axis="y", length=0)
    ax_s.set_xlabel("sequence index")
    ax_s.set_xlim(-0.5, q0 + n_all - 0.5)
    ax_r.legend(frameon=True, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    regions = [
        Patch(color=CONTEXT_COLOR, alpha=0.5, label="context"),
        Patch(color=WINDOW_COLOR, alpha=0.6, label="observed window"),
        Patch(color=FORECAST_COLOR, alpha=0.6, label="forecast"),
    ]
    fig.legend(
        handles=regions,
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(0.80, 0.93),
    )
    for ax in (ax_r, ax_s):
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax_r.set_title(title, loc="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    return fig, (ax_r, ax_s)
