import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "figures"))
import fig1_auroc_lead_time  # noqa: E402
import table1  # noqa: E402

# Table 1 of the paper (columns as in table1.COLUMNS): the "All datasets" row,
# the mean over all rows except the canonical ones, and the real-world rows.
PUBLISHED_ALL = [0.661, 0.782, 0.838, 0.523, 0.667, 0.572, 0.604, 0.534, 0.443]
PUBLISHED_NON_CANONICAL = [
    0.610,
    0.745,
    0.809,
    0.504,
    0.633,
    0.564,
    0.566,
    0.549,
    0.407,
]
PUBLISHED_REAL = {
    "SWEC-iEEG": [0.444, 0.512, 0.506, 0.489, 0.506],
    "TAC": [0.532, 0.508, 0.517, 0.530, 0.477],
    "DaphExt": [0.500, 0.717, 0.832, 0.511, 0.651],
}


def test_fig1_runs_on_shipped_table(tmp_path):
    stats = fig1_auroc_lead_time.main(["--out", str(tmp_path / "fig1.png")])
    assert (tmp_path / "fig1.png").stat().st_size > 0
    assert set(stats["method"]) == set(fig1_auroc_lead_time.METHODS)
    assert sorted(stats["delta"].unique()) == [-10, 0, 10, 20, 30, 40, 60, 80]
    tippfn = stats[stats["method"] == "TipPFN"]
    assert (tippfn["n_rows"] == 14).all()


def test_fig1_without_swec(tmp_path):
    full = fig1_auroc_lead_time.main(["--out", str(tmp_path / "a.png")])
    no_swec = fig1_auroc_lead_time.main(
        ["--out", str(tmp_path / "b.png"), "--exclude", "SWEC-iEEG"]
    )
    tippfn = no_swec[no_swec["method"] == "TipPFN"]
    assert (tippfn["n_rows"] == 13).all()
    assert not np.allclose(full["mean"], no_swec["mean"])


def test_table1_matches_published(tmp_path):
    out = table1.main(
        ["--out", str(tmp_path / "t.csv"), "--tex", str(tmp_path / "t.tex")]
    )
    assert len(out) == 16
    np.testing.assert_allclose(out.loc["All datasets"], PUBLISHED_ALL, atol=5e-4)
    for row, values in PUBLISHED_REAL.items():
        np.testing.assert_allclose(out.loc[row].iloc[:5], values, atol=5e-4)
    assert out.loc["SWEC-iEEG", "DEWS / best"] == pytest.approx(0.524, abs=5e-4)
    assert "textbf{.838}" in (tmp_path / "t.tex").read_text()


def test_table1_without_canonical_rows(tmp_path):
    out = table1.main(
        ["--out", str(tmp_path / "t.csv"), "--exclude", "B-Fold", "B-Hopf", "B-Trans."]
    )
    assert len(out) == 13
    np.testing.assert_allclose(
        out.loc["All datasets"], PUBLISHED_NON_CANONICAL, atol=5e-4
    )
