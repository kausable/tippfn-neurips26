"""Predict RDTC quantiles for a time series, with optional context episodes.

A query is one episode of observed signals; its RDTC is unknown. Context
episodes are episodes of the same system with known RDTC. TipPFN predicts the
RDTC distribution (99 quantiles) of every query row ("nowcast") and, with
``horizon > 0``, of ``horizon`` further rows at the query's time step
("forecast"), on which no signals are observed.

Inputs are prepared as for the paper's real-world evaluation sets: rows are used
as given (no subsampling), RDTC is ``tanh(rdtc / 0.2)``-transformed, and every
signal is median-centred and ``asinh``-scaled with statistics of the observed
rows. All episodes together must fit into the model's 512 rows.

    from tippfn import from_pretrained
    from tippfn.inference import predict

    model = from_pretrained("<repo or folder>")
    out = predict(model, query, ["time", "x"], context=[ctx], horizon=64)
    out.median  # RDTC median per query row
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from tippfn.batch import collate, model_inputs
from tippfn.columns import EPISODE_ID, RDTC, TIME, ColumnLayout
from tippfn.model import TipPFN
from tippfn.preprocess import build_eval_item, extend_query
from tippfn.quantiles import inverse_rdtc_transform, quantile_levels


@torch.no_grad()
def predict_items(
    model: TipPFN,
    items: list[dict[str, Tensor]],
    batch_size: int = 32,
    autocast: torch.dtype | None = None,
) -> np.ndarray:
    """Raw RDTC quantiles ``[N, R, Q]`` (``tanh`` scale) of prepared items.

    The quantiles are the network's outputs in level order, not sorted: they
    can cross, which is a sign of an input off the training distribution. Sort
    along the last axis for a monotone set.

    ``autocast`` runs the model under autocast to that dtype (the paper used
    ``torch.float16`` on GPU); ``None`` runs in the model's dtype.
    """
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(items), batch_size):
        batch = collate(items[i : i + batch_size])
        inputs = {k: v.to(device) for k, v in model_inputs(batch).items()}
        with torch.autocast(
            device.type, autocast or torch.float32, autocast is not None
        ):
            quantiles = model(**inputs)[:, :, 0].float()
        out.append(quantiles.cpu().numpy())
    return np.concatenate(out)


@dataclass
class Prediction:
    """RDTC quantiles of the query rows (observed rows, then forecast rows).

    Attributes:
        raw_quantiles: ``[n, Q]`` network outputs on the model's
            ``tanh(rdtc / 0.2)`` scale, in level order. The 99-quantile head
            does not enforce monotonicity, so neighbouring levels can cross
            (see :attr:`crossing`); :attr:`quantiles` is the sorted version.
        levels: ``[Q]`` quantile levels.
        is_forecast: ``[n]`` True for the appended forecast rows.
        time: ``[n]`` time of each row (forecast rows continue the query's step).
    """

    raw_quantiles: np.ndarray
    levels: np.ndarray
    is_forecast: np.ndarray
    time: np.ndarray

    @property
    def quantiles(self) -> np.ndarray:
        """``[n, Q]`` quantiles sorted per row (valid distribution), ``tanh`` scale."""
        return np.sort(self.raw_quantiles, axis=-1)

    @property
    def crossing(self) -> np.ndarray:
        """``[n]`` largest inversion of :attr:`raw_quantiles` per row, ``tanh`` scale.

        For row quantiles ``q_1..q_Q`` in level order this is
        ``max(0, max_{i < j} (q_i - q_j))``: how far any lower-level quantile
        lies above a higher-level one, over all pairs of levels (not only
        adjacent ones). It is 0 when the row is monotone.
        """
        q = self.raw_quantiles
        return np.maximum(np.max(np.maximum.accumulate(q, axis=-1) - q, axis=-1), 0)

    @property
    def rdtc_quantiles(self) -> np.ndarray:
        """:attr:`quantiles` mapped back to the RDTC scale."""
        return inverse_rdtc_transform(torch.from_numpy(self.quantiles)).numpy()

    @property
    def median(self) -> np.ndarray:
        """RDTC median per row."""
        return self.rdtc_quantiles[:, self.raw_quantiles.shape[1] // 2]


def _episode(
    rows: np.ndarray, columns: list[str], all_columns: list[str]
) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != len(columns):
        raise ValueError(f"expected rows [n, {len(columns)}] for columns {columns}")
    out = np.full((len(rows), len(all_columns)), np.nan, dtype=np.float32)
    for j, name in enumerate(columns):
        if name in all_columns:
            out[:, all_columns.index(name)] = rows[:, j]
    out[:, all_columns.index(EPISODE_ID)] = 0.0
    return out


def predict(
    model: TipPFN,
    query: np.ndarray,
    columns: list[str],
    *,
    context: Sequence[np.ndarray] = (),
    context_columns: list[str] | None = None,
    horizon: int = 0,
    autocast: torch.dtype | None = None,
) -> Prediction:
    """Nowcast (and with ``horizon > 0`` forecast) RDTC of one query episode.

    The signals are normalized with statistics of the whole observed window, so
    only the last observed row and the forecast rows are free of later
    observations; see "Input normalization" in docs/inference.md.

    Args:
        model: TipPFN model.
        query: Observed rows ``[n, len(columns)]``, sorted by time.
        columns: Column names of ``query``: ``"time"`` and the signal columns, in
            the order the signals should take as model features.
        context: Context episodes, rows ``[n_i, len(context_columns)]``.
        context_columns: Column names of the context episodes (default:
            ``columns + ["rel_distance_to_crit"]``); they must include RDTC and
            the query's signals; other columns are ignored.
        horizon: Number of forecast rows appended after the query.
        autocast: Run the model under autocast to this dtype (see
            :func:`predict_items`).

    Returns:
        Raw quantiles for the ``n + horizon`` query rows.
    """
    columns = list(columns)
    context_columns = list(context_columns or [*columns, RDTC])
    if TIME not in columns or RDTC in columns:
        raise ValueError("query columns need 'time' and no RDTC column")
    if RDTC not in context_columns or not set(columns) <= set(context_columns):
        raise ValueError("context columns need RDTC and every query column")
    signals = [c for c in columns if c != TIME]
    all_columns = [EPISODE_ID, TIME, RDTC, *signals]
    layout = ColumnLayout(tuple(all_columns))

    rows = _episode(query, columns, all_columns)
    ctx = [_episode(c, context_columns, all_columns) for c in context]
    max_len = model.config.max_sequence_length
    total = len(rows) + horizon + sum(len(c) for c in ctx)
    if total > max_len:
        raise ValueError(f"{total} rows in total, the model takes at most {max_len}")

    query_rows, is_future = extend_query(rows, layout, len(rows), len(rows) + horizon)
    item = build_eval_item(
        ctx,
        query_rows,
        is_future,
        layout,
        [RDTC],
        signals,
        synthetic=False,
        window_size=len(rows),
        query_length=len(rows) + horizon,
        seed=0,
        max_len=max_len,
    )
    quantiles = predict_items(model, [item], autocast=autocast)[0]
    query_pos = np.flatnonzero(
        item["valid_mask"].numpy() & ~item["is_context_row"].numpy()
    )
    return Prediction(
        raw_quantiles=quantiles[query_pos],
        levels=quantile_levels(quantiles.shape[-1]).numpy(),
        is_forecast=is_future,
        time=query_rows[:, layout.time_col],
    )
