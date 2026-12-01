"""Figure 1: balanced AUROC over lead time, averaged across systems.

Input is ``reference/fig1_auroc_lead_time.csv``: one AUROC per method, Table 1
row (system or dataset) and lead time ``delta``. Each method uses the
configuration of its Table 1 column (TipPFN and TabPFN with two context
episodes; EWS, Bury, Huang and Zhuge at their best fixed window). Daphnia is not
part of the figure because its lead-time grid differs. The plotted line is the
across-row mean; the band is +-1 across-row standard error.

``--exclude`` / ``--only`` select rows, e.g. ``--exclude SWEC-iEEG`` draws the
figure without SWEC; the default reproduces the published figure.

    uv run python scripts/figures/fig1_auroc_lead_time.py --out fig1.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "TipPFN": "#FF9B00",
    "TabPFN 2.6": "#1C3041",
    "EWS var_tau": "#8E5572",
    "Bury": "#6290C8",
    "Huang": "#B08968",
    "Zhuge": "#6A8E7F",
}
LABELS = {"EWS var_tau": r"EWS $\tau_{\mathrm{var}}$"}
TIP_COLOR = "#d62728"


def summary(
    curves: pd.DataFrame,
    exclude: list[str] | None = None,
    only: list[str] | None = None,
) -> pd.DataFrame:
    """Across-row mean, standard error and row count per method and lead time."""
    if only:
        curves = curves[curves["row"].isin(only)]
    if exclude:
        curves = curves[~curves["row"].isin(exclude)]
    stats = curves.groupby(["method", "delta"])["auroc"].agg(["mean", "sem", "count"])
    return stats.rename(columns={"count": "n_rows"}).reset_index()


def plot(stats: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(2.0, 1.8))
    for method, color in METHODS.items():
        s = stats[stats["method"] == method].sort_values("delta")
        if s.empty:
            continue
        ax.plot(
            s["delta"],
            s["mean"],
            color=color,
            lw=1.05,
            marker="o",
            ms=2.3,
            markeredgewidth=0.45,
            label=LABELS.get(method, method),
        )
        sem = s["sem"].fillna(0)
        ax.fill_between(
            s["delta"],
            s["mean"] - sem,
            s["mean"] + sem,
            color=color,
            alpha=0.12,
            linewidth=0,
        )
    for y in (0.5, 1.0):
        ax.axhline(y, color="#9a9a9a", lw=0.65, ls=":", zorder=0)
    ax.axvline(0, color=TIP_COLOR, lw=0.75, ls="--", alpha=0.85, zorder=0)
    ax.invert_xaxis()
    ticks = [80, 40, 0, -10]
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$t_{\mathrm{crit}}$" if t == 0 else str(t) for t in ticks])
    ax.get_xticklabels()[ticks.index(0)].set_color(TIP_COLOR)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel(r"Lead time $\Delta$")
    ax.set_ylabel("AUROC")
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncols=3,
        fontsize=4.5,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.2,
    )
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--curves", type=Path, default=ROOT / "reference/fig1_auroc_lead_time.csv"
    )
    parser.add_argument("--exclude", nargs="*", default=[], metavar="ROW")
    parser.add_argument("--only", nargs="*", default=[], metavar="ROW")
    parser.add_argument("--out", type=Path, default=Path("fig1_auroc_lead_time.pdf"))
    parser.add_argument("--csv", type=Path, help="write the plotted means and SEs")
    args = parser.parse_args(argv)
    stats = summary(pd.read_csv(args.curves), args.exclude, args.only)
    plot(stats, args.out)
    if args.csv:
        stats.to_csv(args.csv, index=False)
    print(args.out)
    return stats


if __name__ == "__main__":
    main()
