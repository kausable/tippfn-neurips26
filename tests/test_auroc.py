import numpy as np
import pandas as pd
import pytest

from tippfn.evaluation.auroc import auroc, auroc_table, balanced_auroc


def test_auroc_ranks_with_ties():
    labels = np.array([0, 0, 1, 1])
    assert auroc(labels, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert auroc(labels, np.array([0.4, 0.3, 0.2, 0.1])) == 0.0
    assert auroc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert auroc(labels, np.array([0.1, 0.3, 0.3, 0.4])) == pytest.approx(0.875)


def test_balanced_auroc_subsamples_the_larger_class():
    labels = np.r_[np.ones(3), np.zeros(9)]
    scores = np.r_[[0.9, 0.8, 0.7], np.linspace(0, 1, 9)]
    mean, std, n_pos, n_neg = balanced_auroc(labels, scores)
    assert (n_pos, n_neg) == (3, 9)
    assert 0 < std and 0.5 < mean < 1
    assert np.isnan(balanced_auroc(np.ones(4), np.arange(4.0))[0])


def test_auroc_table_drops_infeasible_rows_and_one_class_cells():
    df = pd.DataFrame(
        {
            "s": [0.1, 0.9, 0.2, 0.8, 5.0, 0.3],
            "is_critical": [False, True, False, True, False, False],
            "window_feasible": [True, True, True, True, False, True],
            "delta": [10, 10, 20, 20, 20, 30],
        }
    )
    out = auroc_table(df, "s", ["delta"])
    assert out["delta"].tolist() == [10, 20]
    assert out["auroc_mean"].tolist() == [1.0, 1.0]
