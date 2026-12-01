"""Baseline parity against the paper's score files.

``baseline_scores.json`` holds, for the items of ``eval_units.npz``, the baseline
scores of the paper runs. A score that the paper computed in several units (the
early-warning baselines do not depend on the context or feature setting) is stored
as ``[min, max]``: the paper ran the Keras models batched on GPU, which made Bury
and Zhuge scores of identical inputs differ by up to ~1e-3 (~6e-3 for Zhuge) between
units. EWS runs by default; the others need the ``baselines``/``tabpfn`` extras and
download upstream weights, so they only run with ``TIPPFN_BASELINES=1`` (Huang also
needs ``TIPPFN_HUANG_CHECKPOINT``).
"""

import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from test_evaluation import CASES, IDS, PROTOCOL, eval_set

from tippfn.baselines import series
from tippfn.baselines.ews import ews_scores
from tippfn.evaluation.scoring import query_scores
from tippfn.evaluation.windowing import unit_items

EXPECTED = json.loads(
    (Path(__file__).parent / "fixtures/baseline_scores.json").read_text()
)
optin = pytest.mark.skipif(
    os.environ.get("TIPPFN_BASELINES") != "1", reason="TIPPFN_BASELINES is not 1"
)


@cache
def item(i: int):
    case, unit = CASES[i], CASES[i]["unit"]
    es, index = eval_set(case["set"])
    (it,) = unit_items(
        es,
        PROTOCOL[case["set"]],
        context=unit["context"],
        window_size=unit["window_size"],
        delta=unit["delta"],
        features=unit.get("features"),
        seed=case["base_seed"],
        samples=[case["source_sample_idx"]],
        queries=[index[case["query_episode"]]],
    )
    return it, series(es, it, unit["window_size"])


def check(got: dict[str, float], i: int, prefix: str, tol: float) -> None:
    """The paper's scores of item ``i`` (some runs scored fewer scopes or modes)."""
    want = {k: v for k, v in EXPECTED[i].items() if k.startswith(prefix)}
    assert want and want.keys() <= got.keys()
    for name, value in want.items():
        lo, hi = value if isinstance(value, list) else (value, value)
        assert lo - tol <= got[name] <= hi + tol, (name, got[name], value)


def modes(prefix: str) -> tuple[str, ...]:
    return tuple(
        sorted({k.split(":")[-3] for e in EXPECTED for k in e if k.startswith(prefix)})
    )


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_ews_matches_paper(i):
    check(ews_scores(item(i)[1]), i, "dews:", 1e-12)


@pytest.fixture(scope="module")
def bury():
    from tippfn.baselines.bury import Bury

    return Bury(modes=modes("bury:"))


@pytest.fixture(scope="module")
def zhuge():
    from tippfn.baselines.zhuge import Zhuge

    return Zhuge(modes=modes("zhuge:"))


@pytest.fixture(scope="module")
def huang():
    from tippfn.baselines.huang import Huang

    return Huang(modes=("pad", "resample"))


@optin
@pytest.mark.baselines
def test_bury_matches_paper(bury):
    for i, got in enumerate(bury([item(i)[1] for i in range(len(CASES))])):
        check(got, i, "bury:", 2e-3)


@optin
@pytest.mark.baselines
def test_zhuge_matches_paper(zhuge):
    # The paper scored Zhuge on the synthetic sets only.
    cases = [i for i in range(len(CASES)) if CASES[i]["set"] == "v3-systems-bif"]
    for i, got in zip(cases, zhuge([item(i)[1] for i in cases]), strict=True):
        check(got, i, "zhuge:", 1e-5)


@optin
@pytest.mark.baselines
@pytest.mark.skipif(
    not os.environ.get("TIPPFN_HUANG_CHECKPOINT"),
    reason="TIPPFN_HUANG_CHECKPOINT is not set",
)
def test_huang_matches_paper(huang):
    for i, got in enumerate(huang([item(i)[1] for i in range(len(CASES))])):
        check(got, i, "huang:", 1e-5)


@optin
@pytest.mark.baselines
def test_tabpfn_matches_paper():
    from tippfn.baselines.tabpfn import LEVELS, TabPFN

    model = TabPFN()
    for i, case in enumerate(CASES):
        it, _ = item(i)
        q = model(it.item, it.sample, it.episode_id, case["unit"]["delta"])
        if q is None:
            assert case["unit"]["context"] == 0
            continue
        if not any(k.startswith("tabpfn:") for k in EXPECTED[i]):
            continue  # not in the paper's TabPFN score file
        got = query_scores(
            q,
            it.item["valid_mask"].numpy(),
            it.item["is_context_row"].numpy(),
            case["unit"]["window_size"],
            prefix="tabpfn",
            levels=LEVELS,
        )
        check(got, i, "tabpfn:", 6e-2)
        assert np.isfinite(list(got.values())).all()
