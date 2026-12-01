"""Early-warning signals (EWS): rolling indicators and their Kendall tau trend.

This is the implementation used for the paper's DEWS column. Each indicator is
computed over a rolling window of ``rolling_fraction`` times the series length;
the score is Kendall's tau-b between time and the indicator series, so a rising
indicator gives a score close to 1. The paper reported ``var_tau``.

Adapted from DEWS by Juan Nathaniel (https://github.com/juannat7/dews).
"""

from __future__ import annotations

import numpy as np

from tippfn.baselines import Series

INDICATORS = ("var", "ar1", "lambd")


def _windows(x: np.ndarray, w: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, w)


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(den)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _lag1(wins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    head, tail = wins[:, :-1], wins[:, 1:]
    return (
        head - head.mean(axis=1, keepdims=True),
        tail - tail.mean(axis=1, keepdims=True),
    )


def _var(wins: np.ndarray) -> np.ndarray:
    return wins.var(axis=1)


def _ar1(wins: np.ndarray) -> np.ndarray:
    """Lag-1 regression slope."""
    h, t = _lag1(wins)
    return _ratio((h * t).sum(axis=1), (h**2).sum(axis=1))


def _acf(wins: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation."""
    h, t = _lag1(wins)
    return _ratio((h * t).sum(axis=1), np.sqrt((h**2).sum(axis=1) * (t**2).sum(axis=1)))


def _skw(wins: np.ndarray) -> np.ndarray:
    s = wins.std(axis=1)
    return _ratio(((wins - wins.mean(axis=1, keepdims=True)) ** 3).mean(axis=1), s**3)


def _lambd(wins: np.ndarray) -> np.ndarray:
    """Restoring rate: slope of ``dx`` against ``x`` in the detrended window."""
    t = np.arange(wins.shape[1], dtype=np.float64)
    tc = np.broadcast_to(t - t.mean(), wins.shape)
    den = (tc**2).sum(axis=1)
    slope = np.where(
        den > 0,
        (tc * (wins - wins.mean(axis=1, keepdims=True))).sum(axis=1)
        / np.where(den > 0, den, 1.0),
        0.0,
    )
    det = wins - slope[:, None] * (t - t.mean())
    x, dx = det[:, :-1], det[:, 1:] - det[:, :-1]
    return _ratio((dx * x).sum(axis=1), (x**2).sum(axis=1))


ROLLING = {"var": _var, "ar1": _ar1, "acf": _acf, "skw": _skw, "lambd": _lambd}


def kendall_tau(y: np.ndarray) -> float:
    """Kendall's tau-b between ``0..n-1`` and ``y`` (NaNs dropped)."""
    y = y[~np.isnan(y)]
    n = y.size
    if n < 2:
        return float("nan")
    i, j = np.triu_indices(n, 1)
    s = float(np.sign(y[j] - y[i]).sum())
    pairs = n * (n - 1) / 2
    _, counts = np.unique(y, return_counts=True)
    ties = float((counts * (counts - 1) / 2).sum())
    if ties == pairs:
        return float("nan")
    return s / np.sqrt(pairs * (pairs - ties))


def indicator_taus(
    signal: np.ndarray,
    rolling_fraction: float = 0.5,
    indicators: tuple[str, ...] = INDICATORS,
) -> dict[str, float]:
    """``{"<indicator>_tau": tau}`` of one series; empty if it is too short."""
    signal = np.asarray(signal, dtype=np.float64)
    n = signal.size
    w = max(1, int(min(max(rolling_fraction, 0.1), 0.9) * n))
    if n < 4 or w >= n:
        return {}
    out = {}
    for name in indicators:
        series = np.full(n, np.nan)
        series[w - 1 :] = ROLLING[name](_windows(signal, w))
        tau = kendall_tau(series)
        if np.isfinite(tau):
            out[f"{name}_tau"] = tau
    return out


def ews_scores(
    x: Series, rolling_fraction: float = 0.5, indicators: tuple[str, ...] = INDICATORS
) -> dict[str, float]:
    """``{"dews:<scope>:<indicator>_tau": tau}`` for both scopes of one item."""
    return {
        f"dews:{scope}:{k}": v
        for scope, rows in x.scopes().items()
        for k, v in indicator_taus(x.signal[rows], rolling_fraction, indicators).items()
    }
