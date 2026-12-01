import hashlib
import itertools

import numpy as np
import pytest

from tippfn.baselines import Series, fit_length
from tippfn.baselines.ews import ews_scores, kendall_tau
from tippfn.baselines.fetch import fetch


def tau_b(y):
    """Kendall's tau-b against 0..n-1, by enumerating pairs."""
    pairs = list(itertools.combinations(range(len(y)), 2))
    s = sum(np.sign(y[j] - y[i]) for i, j in pairs)
    untied_y = sum(y[i] != y[j] for i, j in pairs)
    return s / np.sqrt(len(pairs) * untied_y)


@pytest.mark.parametrize("seed", range(5))
def test_kendall_tau_matches_definition(seed):
    y = np.random.default_rng(seed).integers(0, 6, size=15).astype(float)
    assert kendall_tau(y) == pytest.approx(tau_b(y), abs=1e-12)
    y[[0, 3]] = np.nan
    assert kendall_tau(y) == pytest.approx(tau_b(y[~np.isnan(y)]), abs=1e-12)
    assert np.isnan(kendall_tau(np.ones(5)))


def test_ews_variance_trend_is_positive():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=200) * np.linspace(0.1, 2.0, 200)
    x = Series(
        signal, np.arange(200.0), np.zeros(200), window_start=72, window_size=128
    )
    scores = ews_scores(x)
    assert set(scores) == {
        f"dews:{s}:{k}_tau" for s in ("w128", "whist") for k in ("var", "ar1", "lambd")
    }
    assert scores["dews:whist:var_tau"] > 0.8


def test_fit_length():
    v, t = np.arange(4.0), np.arange(4.0) * 2
    assert np.array_equal(fit_length(v, 3, "pad", t)[0], [1, 2, 3])
    padded, time = fit_length(v, 6, "pad", t)
    assert np.array_equal(padded, [0, 0, 0, 1, 2, 3])
    assert np.array_equal(time, [-4, -2, 0, 2, 4, 6])
    assert np.array_equal(fit_length(v, 6, "edge")[0], [0, 0, 0, 1, 2, 3])
    assert np.allclose(fit_length(v, 7, "resample")[0], np.linspace(0, 3, 7))


def test_fetch_checks_sha256(tmp_path, monkeypatch):
    monkeypatch.setenv("TIPPFN_CACHE", str(tmp_path / "cache"))
    src = tmp_path / "file.bin"
    src.write_bytes(b"weights")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(src.as_uri(), "0" * 64, "x/file.bin")
    assert not (tmp_path / "cache/baselines/x/file.bin").exists()
    path = fetch(src.as_uri(), hashlib.sha256(b"weights").hexdigest(), "x/file.bin")
    assert path.read_bytes() == b"weights"
