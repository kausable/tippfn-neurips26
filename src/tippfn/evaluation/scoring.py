"""Risk scores from TipPFN's RDTC quantiles.

The query rows of an evaluation item are its first ``window_size`` rows (the
observed window, "nowcast", ``nc``) followed by the appended forecast rows
(``fc``). A score summarises the predicted RDTC distribution at the last row of
either part; the quantiles are on the model's ``tanh(rdtc / 0.2)`` scale. Higher
scores mean a closer transition. The paper's headline score is
``tippfn:fc:1-median``, one minus the median at the last forecast row.
"""

from __future__ import annotations

import numpy as np

from tippfn.normalize import RDTC_SCALE
from tippfn.quantiles import quantile_levels

THRESHOLDS = (0.05, 0.1, 0.2, 0.3)


def _summaries(q: np.ndarray, levels: np.ndarray) -> dict[str, float]:
    q = np.sort(q)
    out = {
        f"P(rdtc<{tau:g})": float(
            np.interp(np.tanh(tau / RDTC_SCALE), q, levels, left=0.0, right=1.0)
        )
        for tau in THRESHOLDS
    }
    out["1-mean"] = 1.0 - float(np.trapezoid(q, levels))
    out["1-median"] = 1.0 - float(np.interp(0.5, levels, q))
    return out


def query_scores(
    quantiles: np.ndarray,
    valid_mask: np.ndarray,
    is_context_row: np.ndarray,
    window_size: int,
    prefix: str = "tippfn",
    levels: np.ndarray | None = None,
) -> dict[str, float]:
    """Scores of one item.

    Args:
        quantiles: RDTC quantiles ``[R, 99]`` of every row (raw model outputs of
            the RDTC slot; they are sorted here).
        valid_mask: ``[R]`` valid rows.
        is_context_row: ``[R]`` context rows.
        window_size: Number of observed query rows.
        prefix: Score name prefix.
        levels: Quantile levels (default: TipPFN's, ``j / (Q + 1)``).

    Returns:
        ``{"<prefix>:<nc|fc>:<summary>": value}`` with the summaries
        ``P(rdtc<tau)`` for ``tau`` in :data:`THRESHOLDS` (on the RDTC scale),
        ``1-mean`` and ``1-median``.
    """
    if levels is None:
        levels = quantile_levels(quantiles.shape[-1]).numpy()
    query = np.flatnonzero(valid_mask & ~is_context_row)
    out: dict[str, float] = {}
    if not query.size:
        return out
    cutoff = query[0] + window_size
    for scope, rows in (("nc", query[query < cutoff]), ("fc", query[query >= cutoff])):
        if rows.size:
            for name, value in _summaries(quantiles[rows[-1]], levels).items():
                out[f"{prefix}:{scope}:{name}"] = value
    return out
