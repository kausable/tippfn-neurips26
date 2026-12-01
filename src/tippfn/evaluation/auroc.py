"""Class-balanced AUROC per evaluation cell, as used for the paper's results.

Each cell (dataset, system, lead time, context count, window, ...) pools the
scores of all its items. Since critical and non-critical items are not balanced,
the AUROC is averaged over 10 repeats of subsampling both classes to the size of
the smaller one (``numpy.random.RandomState(42)``, one stream per cell, positives
drawn before negatives in each repeat). Items are labelled critical by their
label group (``is_critical``); infeasible windows are dropped beforehand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve (ties count one half)."""
    labels = np.asarray(labels, dtype=bool)
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_auroc(
    labels: np.ndarray, scores: np.ndarray, repeats: int = 10, seed: int = 42
) -> tuple[float, float, int, int]:
    """Mean and std of the AUROC over class-balanced subsamples.

    Non-finite scores are dropped first.

    Returns:
        ``(mean, std, n_pos, n_neg)``; mean and std are NaN if a class is empty.
    """
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    keep = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[keep].astype(int), scores[keep]
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if not pos.size or not neg.size:
        return float("nan"), float("nan"), pos.size, neg.size
    n = min(pos.size, neg.size)
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(repeats):
        sel = np.concatenate(
            [rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)]
        )
        values.append(auroc(labels[sel], scores[sel]))
    return float(np.mean(values)), float(np.std(values)), pos.size, neg.size


def auroc_table(
    scores: pd.DataFrame,
    score: str,
    group_by: list[str],
    label: str = "is_critical",
    repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Balanced AUROC of one score per cell.

    Args:
        scores: One row per evaluation item, with the score column, the label
            column, ``window_feasible`` (optional) and the ``group_by`` columns.
            Row order matters: it fixes which items each subsample draws.
        score: Score column.
        group_by: Columns defining a cell.
        label: Boolean label column.
        repeats: Subsampling repeats.
        seed: Seed of each cell's subsampling stream.

    Returns:
        One row per cell with ``auroc_mean``, ``auroc_std``, ``n_pos``, ``n_neg``;
        cells with an empty class are left out.
    """
    df = scores
    if "window_feasible" in df:
        df = df[df["window_feasible"].astype(bool)]
    records = []
    for key, cell in df.groupby(group_by, sort=True):
        mean, std, n_pos, n_neg = balanced_auroc(
            cell[label].astype(bool).astype(float).to_numpy(),
            cell[score].to_numpy(dtype=float),
            repeats,
            seed,
        )
        if np.isfinite(mean):
            records.append(
                {
                    **dict(zip(group_by, key, strict=True)),
                    "score_name": score,
                    "auroc_mean": mean,
                    "auroc_std": std,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                }
            )
    return pd.DataFrame(records)
