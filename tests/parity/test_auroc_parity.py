"""AUROC and Table 1 parity against the paper's results.

``auroc_scores.parquet`` holds per-item TipPFN scores of two evaluation settings
(v3-systems-bif with two context episodes; Daphnia with two real context
episodes) and ``auroc_cells.csv`` the AUROC cells the paper's pipeline computed
from them. ``reference/table1_tippfn.csv`` holds the TipPFN columns of Table 1
and ``reference/auroc_cells_tippfn.csv`` the AUROC cells they aggregate,
computed from the per-item score files of the paper's evaluation runs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tippfn.evaluation.auroc import auroc_table

ROOT = Path(__file__).parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "scripts"))
import make_table1  # noqa: E402


@pytest.mark.parametrize("run", ["v3-systems-bif", "daphnia"])
def test_auroc_cells_match_paper(run):
    scores = pd.read_parquet(FIXTURES / "auroc_scores.parquet")
    scores = scores[scores["run"] == run].dropna(axis=1, how="all")
    expected = pd.read_csv(FIXTURES / "auroc_cells.csv")
    expected = expected[expected["run"] == run].dropna(axis=1, how="all")
    dims = [c for c in expected if c not in ("run", "auroc_mean", "auroc_std")]
    dims = [c for c in dims if c not in ("n_pos", "n_neg")]
    got = auroc_table(scores, "tippfn:fc:1-median", dims)
    merged = expected.merge(got, on=dims, suffixes=("", "_got"), validate="1:1")
    assert len(merged) == len(expected) == len(got)
    np.testing.assert_array_equal(merged["n_pos"], merged["n_pos_got"])
    np.testing.assert_array_equal(merged["n_neg"], merged["n_neg_got"])
    for col in ("auroc_mean", "auroc_std"):
        np.testing.assert_allclose(
            merged[col], merged[f"{col}_got"], rtol=0, atol=1e-12
        )


def test_table1_matches_reference():
    """The reference cells of configs/eval_sets.yaml aggregate to its reference
    Table 1 (by default the paper's)."""
    reference = make_table1.SETS["reference"]
    cells = pd.read_csv(ROOT / reference["cells"])
    got = make_table1.table(make_table1.table_source(cells))
    expected = pd.read_csv(ROOT / reference["table1"], index_col=0)
    assert list(got.index) == list(expected.index)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)
