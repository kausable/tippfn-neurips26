"""Figure 4: AUROC over context, features and window size; Daphnia ROC curves.

Panel a is a heatmap of the AUROC of TipPFN and TabPFN per context count,
number of features and window size on ``v3-systems-bif`` (the published
heatmap was computed from that set alone). A heatmap cell is the mean of the
per-lead-time balanced AUROC over all eight lead times (-10 to 80), weighted by
the number of items per lead time, of the nowcast score ``<model>:nc:1-median``
(items labelled by ``is_critical``, all systems of the set pooled per lead
time). Input: per-lead-time AUROC cells, by default the paper's
(``reference/fig4a_auroc_cells.csv``), or ``--sweep-scores``: score files of
``scripts/evaluate.py --config configs/eval_figures.yaml --run
v3-systems-bif-sweep [--baselines tabpfn]``.

Panel b shows the ROC curves of TipPFN (``tippfn:fc:1-median``) on Daphnia at
lead time 2 and window 16, one curve per number of context episodes (pooled
over seeds 42-44), with real (left) or simulated (right) context episodes.
Input: per-item scores, by default the paper's
(``reference/fig4b_daphnia_scores.csv``), or ``--daphnia-scores``: the score
file of ``scripts/evaluate.py --config configs/eval_figures.yaml --run
daphnia-ctxsweep``.

``--check`` compares the plotted values with the paper's: the heatmap cells
(absolute difference) and the area under each ROC curve, and exits with an
error if any differs by more than ``--tolerance``.

    uv run python scripts/figures/fig4_context_sweep.py --out fig4.pdf
    uv run python scripts/figures/fig4_context_sweep.py --out fig4.pdf \\
        --sweep-scores scores/v3-systems-bif-sweep.parquet \\
        --daphnia-scores scores/daphnia-ctxsweep.parquet --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from tippfn.evaluation.auroc import auroc, auroc_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
METHODS = {"TipPFN": "#FF9B00", "TabPFN": "#1C3041"}
SWEEP_SCORES = {"TipPFN": "tippfn:nc:1-median", "TabPFN": "tabpfn:nc:1-median"}
SWEEP_CELL = ["delta", "context", "window_size", "features"]
DAPHNIA_SCORE = "tippfn:fc:1-median"
DAPHNIA_DELTA, DAPHNIA_WINDOW = 2, 16
SOURCE_KINDS = {"real": "real context", "synthetic": "synthetic context"}
TEXT = "#2b3a4a"


def sweep_cells(paths: list[Path], repeats: int = 10) -> pd.DataFrame:
    """Per-lead-time AUROC cells of the sweep score files (pooled over systems)."""
    scores = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    frames = []
    for method, score in SWEEP_SCORES.items():
        if score in scores:
            cells = auroc_table(scores, score, SWEEP_CELL, repeats=repeats)
            frames.append(cells.assign(method=method, score=score))
    return pd.concat(frames, ignore_index=True)


def heatmap_values(cells: pd.DataFrame) -> pd.DataFrame:
    """Item-weighted mean AUROC over lead times per method, window, features and
    context."""
    w = cells["n_pos"] + cells["n_neg"]
    cells = cells.assign(_w=w, _wa=w * cells["auroc_mean"])
    keys = ["method", "window_size", "features", "context"]
    out = cells.groupby(keys)[["_wa", "_w"]].sum()
    return (out["_wa"] / out["_w"]).rename("auroc").reset_index()


def daphnia_scores(path: Path) -> pd.DataFrame:
    """Items of panel b from a score file of the ``daphnia-ctxsweep`` run."""
    df = pd.read_parquet(path)
    df = df[
        (df["delta"] == DAPHNIA_DELTA)
        & (df["window_size"] == DAPHNIA_WINDOW)
        & df["window_feasible"].astype(bool)
    ]
    cols = ["context_source_kind", "context", "seed", "query_episode_id"]
    return df[[*cols, "is_critical", DAPHNIA_SCORE]].rename(
        columns={DAPHNIA_SCORE: "score"}
    )


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, ...]:
    """False and true positive rates at every distinct score threshold."""
    order = np.argsort(-scores, kind="mergesort")
    labels, scores = labels[order].astype(bool), scores[order]
    last = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tp = np.cumsum(labels)[last]
    fp = (last + 1) - tp
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]]


def roc_aucs(items: pd.DataFrame) -> pd.DataFrame:
    """Area under each ROC curve of panel b (all items of a curve pooled)."""
    rows = []
    for (kind, context), g in items.groupby(["context_source_kind", "context"]):
        rows.append(
            dict(
                context_source_kind=kind,
                context=int(context),
                auc=auroc(g["is_critical"].to_numpy(bool), g["score"].to_numpy()),
                n=len(g),
            )
        )
    return pd.DataFrame(rows)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 6.5,
            "axes.edgecolor": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )


def plot_heatmap(fig, spec, values: pd.DataFrame) -> list:
    windows = sorted(values["window_size"].unique())
    features = sorted(values["features"].unique())
    contexts = sorted(values["context"].unique())
    gs = spec.subgridspec(len(METHODS), len(contexts), wspace=0.08, hspace=0.14)
    cmap = plt.get_cmap("PiYG").with_extremes(bad="#eeeeee")
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    axes, image = [], None
    for r, (method, color) in enumerate(METHODS.items()):
        sub = values[values["method"] == method]
        best = sub.loc[sub["auroc"].idxmax()] if len(sub) else None
        for c, context in enumerate(contexts):
            ax = fig.add_subplot(gs[r, c])
            axes.append(ax)
            grid = (
                sub[sub["context"] == context]
                .pivot(index="window_size", columns="features", values="auroc")
                .reindex(index=windows, columns=features)
                .to_numpy(dtype=float)
            )
            image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, norm=norm)
            if not np.isfinite(grid).any():
                ax.add_patch(
                    Rectangle(
                        (-0.5, -0.5),
                        len(features),
                        len(windows),
                        facecolor="none",
                        edgecolor="#e1e1e1",
                        hatch="//",
                        linewidth=0.0,
                    )
                )
            for (y, x), v in np.ndenumerate(grid):
                if not np.isfinite(v):
                    continue
                is_best = (
                    best is not None
                    and best["context"] == context
                    and best["window_size"] == windows[y]
                    and best["features"] == features[x]
                )
                ax.text(
                    x,
                    y,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=4.6,
                    color=TEXT,
                    fontweight="bold" if is_best else "normal",
                )
                if is_best:
                    ax.scatter(
                        [x + 0.31], [y + 0.29], marker="*", s=11, color=TEXT, lw=0
                    )
            if r == 0:
                ax.set_title(f"ctx={context}", pad=1.2)
            ax.set_xticks(range(len(features)))
            ax.set_xticklabels(features if r == len(METHODS) - 1 else [])
            if r == len(METHODS) - 1 and c == len(contexts) // 2:
                ax.set_xlabel("features")
            ax.set_yticks(range(len(windows)))
            ax.set_yticklabels(windows if c == 0 else [])
            if c == 0:
                ax.text(
                    -0.40,
                    0.5,
                    method,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color=color,
                    fontweight="bold",
                )
            ax.set_xticks(np.arange(-0.5, len(features)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(windows)), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.55)
            ax.tick_params(which="minor", length=0)
    axes[0].text(
        -0.62,
        -0.07,
        "window size",
        transform=axes[0].transAxes,
        rotation=90,
        ha="center",
        va="center",
        color=TEXT,
    )
    cbar = fig.colorbar(image, ax=axes, fraction=0.075, shrink=2 / 3, pad=0.04)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["0", "", "1"])
    cbar.set_label("AUROC", labelpad=1.0)
    return axes


def plot_roc(fig, spec, items: pd.DataFrame) -> list:
    contexts = sorted(items["context"].unique())
    norm = Normalize(vmin=min(contexts), vmax=max(contexts))
    cmap = plt.get_cmap("turbo")
    gs = spec.subgridspec(1, len(SOURCE_KINDS), wspace=0.1)
    axes = []
    for c, (kind, title) in enumerate(SOURCE_KINDS.items()):
        ax = fig.add_subplot(gs[0, c])
        axes.append(ax)
        sub = items[items["context_source_kind"] == kind]
        for context in contexts:
            g = sub[sub["context"] == context]
            if g["is_critical"].nunique() < 2:
                continue
            fpr, tpr = roc_curve(g["is_critical"].to_numpy(), g["score"].to_numpy())
            ax.step(fpr, tpr, where="post", color=cmap(norm(context)), lw=0.9)
        ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=0.6, ls=":")
        ax.set(xlim=(0, 1), ylim=(0, 1.01), title=title, xlabel="FPR")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if c == 0 else [])
        if c == 0:
            ax.set_ylabel("TPR")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=axes, fraction=0.05, pad=0.03)
    cbar.set_ticks(np.linspace(min(contexts), max(contexts), 5).round().astype(int))
    cbar.set_label("ctx")
    return axes


def plot(values: pd.DataFrame, items: pd.DataFrame, path: Path) -> None:
    _style()
    fig = plt.figure(figsize=(7.0, 2.35))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.17, top=0.90)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.22], wspace=0.25)
    a = plot_heatmap(fig, outer[0, 0], values)
    b = plot_roc(fig, outer[0, 1], items)
    for axes, label in ((a, "a"), (b, "b")):
        x = axes[0].get_position().x0 - 0.06
        fig.text(x, 0.95, label, fontweight="bold", fontsize=8, color=TEXT)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def compare(
    values: pd.DataFrame, aucs: pd.DataFrame, ref_values, ref_aucs
) -> pd.DataFrame:
    """Differences to the paper per heatmap cell and ROC curve."""
    keys = ["method", "window_size", "features", "context"]
    a = values.merge(ref_values, on=keys, suffixes=("", "_paper"), how="outer")
    a = a.assign(panel="a", value=a["auroc"], paper=a["auroc_paper"])
    keys_b = ["context_source_kind", "context"]
    b = aucs.merge(ref_aucs, on=keys_b, suffixes=("", "_paper"), how="outer")
    b = b.assign(panel="b", value=b["auc"], paper=b["auc_paper"])
    out = pd.concat([a, b], ignore_index=True)
    out["diff"] = out["value"] - out["paper"]
    cols = ["panel", *keys, "context_source_kind", "value", "paper", "diff"]
    return out[cols]


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cells", type=Path, default=ROOT / "reference/fig4a_auroc_cells.csv"
    )
    parser.add_argument(
        "--daphnia", type=Path, default=ROOT / "reference/fig4b_daphnia_scores.csv"
    )
    parser.add_argument("--sweep-scores", type=Path, nargs="*", default=[])
    parser.add_argument("--daphnia-scores", type=Path)
    parser.add_argument("--out", type=Path, default=Path("fig4_context_sweep.pdf"))
    parser.add_argument("--csv", type=Path, help="write the plotted values")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args(argv)

    paper_cells = pd.read_csv(args.cells)
    paper_items = pd.read_csv(args.daphnia)
    cells = paper_cells
    if args.sweep_scores:
        cells = sweep_cells(args.sweep_scores)
        for method in sorted(set(METHODS) - set(cells["method"])):
            print(f"{method}: not in the score files, the paper's cells are plotted")
            cells = pd.concat([cells, paper_cells[paper_cells["method"] == method]])
    items = daphnia_scores(args.daphnia_scores) if args.daphnia_scores else paper_items
    values, aucs = heatmap_values(cells), roc_aucs(items)
    plot(values, items, args.out)
    print(args.out)
    if args.csv:
        pd.concat(
            [values.assign(panel="a"), aucs.assign(panel="b")], ignore_index=True
        ).to_csv(args.csv, index=False)
    if args.check:
        diff = compare(values, aucs, heatmap_values(paper_cells), roc_aucs(paper_items))
        for panel, g in diff.groupby("panel"):
            d = g["diff"].abs()
            print(
                f"panel {panel}: {len(g)} values, max |diff| {d.max():.4f}, "
                f"mean |diff| {d.mean():.4f}, missing {int(d.isna().sum())}"
            )
        bad = diff[~(diff["diff"].abs() <= args.tolerance)]
        if len(bad):
            print(bad.to_string(index=False))
            sys.exit(f"{len(bad)} values differ from the paper by > {args.tolerance}")
    return values, aucs


if __name__ == "__main__":
    main()
