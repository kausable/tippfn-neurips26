"""Baselines compared in the paper, with the paper's windowing and scoring.

Every baseline scores the evaluation items of
:func:`tippfn.evaluation.windowing.unit_items`.
The early-warning baselines (EWS, Bury et al., Zhuge et al., Huang et al.) only see
the untransformed primary signal of the query episode up to the end of the query
window, in two scopes: ``w<W>`` (the query window, ``W`` its nominal length) and
``whist`` (all rows of the episode up to the window end). On the synthetic sets, the
paper's EWS, Bury et al. and Huang et al. scores saw only the query window, with
non-finite values set to 0 (``series(..., synthetic=True)``). TabPFN sees the same
model inputs as TipPFN and is scored like it.

Upstream code and weights are not part of this package: :mod:`tippfn.baselines.fetch`
downloads them from the authors' releases at pinned commits into a local cache and
checks their SHA-256. See ``docs/reproduction.md`` for sources and licences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tippfn.columns import RDTC
from tippfn.data import EvalSet
from tippfn.evaluation.windowing import EvalItem


@dataclass(frozen=True)
class Series:
    """Observed signal of a query episode, rows ``0`` to the query window end.

    Attributes:
        signal: Signal values.
        time: Time of each row.
        rdtc: RDTC of each row (the control input of Zhuge et al.).
        window_start: First row of the query window.
        window_size: Nominal window length (names the ``w<W>`` scope).
        history: Whether the rows before the window are scored (``whist``).
    """

    signal: np.ndarray
    time: np.ndarray
    rdtc: np.ndarray
    window_start: int
    window_size: int
    history: bool = True

    def scopes(self) -> dict[str, slice]:
        """Rows of each score scope."""
        scopes = {f"w{self.window_size}": slice(self.window_start, None)}
        if self.history:
            scopes["whist"] = slice(None)
        return scopes


def series(
    es: EvalSet,
    item: EvalItem,
    window_size: int,
    column: str | None = None,
    synthetic: bool = False,
) -> Series:
    """Baseline input of one evaluation item.

    Args:
        es: Evaluation set the item was built from.
        item: Evaluation item.
        window_size: Nominal window length of the setting.
        column: Signal column (default: the set's primary signal).
        synthetic: The paper's input on the synthetic sets: the query window only
            (no ``whist`` scope), with non-finite signal values set to 0.
    """
    names = list(es.layout.names)
    start = item.window.start if synthetic else 0
    rows = es.episode(item.episode)[start : item.window.end + 1].astype(np.float64)
    signal = rows[:, names.index(column or es.primary_signal)]
    if synthetic:
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return Series(
        signal=signal,
        time=rows[:, es.layout.time_col],
        rdtc=rows[:, names.index(RDTC)],
        window_start=item.window.start - start,
        window_size=window_size,
        history=not synthetic,
    )


def fit_length(
    values: np.ndarray, length: int, mode: str, time: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bring a series to a classifier's input length, as the paper did.

    Longer series keep their last ``length`` values. Shorter ones are linearly
    resampled (``resample``, the paper's setting) or left-padded with zeros
    (``pad``) or their first value (``edge``); padded time steps continue the
    median time step backwards.
    """
    if values.size >= length:
        return values[-length:], None if time is None else time[-length:]
    if mode == "resample":
        old = np.linspace(0.0, 1.0, values.size)
        new = np.linspace(0.0, 1.0, length)
        return np.interp(new, old, values), (
            None if time is None else np.interp(new, old, time)
        )
    n_pad = length - values.size
    padded = np.pad(values, (n_pad, 0), mode="edge" if mode == "edge" else "constant")
    if time is None:
        return padded, None
    dt = float(np.median(np.diff(time))) if time.size >= 2 else 1.0
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0
    return padded, np.concatenate([time[0] + dt * np.arange(-n_pad, 0), time])
