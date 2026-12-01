"""Preprocessing parity against the code used for the paper.

The fixtures hold raw inputs and the model inputs that the paper-time training
and evaluation pipelines built from them with fixed seeds.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tippfn.columns import ColumnLayout
from tippfn.preprocess import (
    build_eval_item,
    build_training_view,
    extend_query,
)

FIXTURES = Path(__file__).parent / "fixtures"
KEYS = (
    "ids",
    "actions",
    "features",
    "mask",
    "valid_mask",
    "is_context_row",
    "action_column_indices",
    "feature_column_indices",
)


def assert_item_equal(item: dict, expected: dict) -> None:
    for k in expected:
        got, want = item[k].numpy(), expected[k]
        assert got.shape == want.shape, k
        if want.dtype.kind == "f":
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-6, err_msg=k)
        else:
            np.testing.assert_array_equal(got, want, err_msg=k)


def test_training_views_match_paper_time():
    f = np.load(FIXTURES / "training_views.npz")
    generator = torch.Generator().manual_seed(int(f["seed"]))
    budget_generator = torch.Generator().manual_seed(int(f["budget_seed"]))
    views = int(f["views_per_sample"])
    for sample_idx, values in enumerate(f["values"]):
        for view_no in range(views):
            item = build_training_view(
                torch.from_numpy(values),
                epoch=int(f["epoch"]),
                view_no=view_no,
                sample_idx=sample_idx,
                generator=generator,
                budget_generator=budget_generator,
            )
            n = sample_idx * views + view_no
            assert_item_equal(item, {k: f[f"view/{k}"][n] for k in KEYS})


EVAL = np.load(FIXTURES / "eval_items.npz")
CASES = json.loads(str(EVAL["cases"]))


@pytest.mark.parametrize("i", range(len(CASES)), ids=[c["set"] for c in CASES])
def test_eval_items_match_paper_time(i):
    case = CASES[i]
    layout = ColumnLayout(tuple(case["columns"]))
    query, is_future = extend_query(
        EVAL[f"{i}/window"], layout, case["window_size"], case["query_length"]
    )
    item = build_eval_item(
        [EVAL[f"{i}/context/{j}"] for j in range(case["num_context"])],
        query,
        is_future,
        layout,
        case["targets"],
        case["features"],
        synthetic=case["synthetic"],
        window_size=case["window_size"],
        query_length=case["query_length"],
        seed=case["seed"],
    )
    expected = {k: EVAL[f"{i}/item/{k}"] for k in KEYS}
    if not case["synthetic"] and case["features"] and is_future.any():
        # The fixture's real-world features were scaled with the hidden forecast
        # placeholders in the fit, which this code excludes; tests/test_inference.py
        # checks that forecast rows do not change the features.
        expected.pop("features")
    assert_item_equal(item, expected)
