"""Evaluation parity against the paper's evaluation runs.

The fixtures hold, for items of a few evaluation units of the paper runs
(v3-systems-bif, TAC, Daphnia), the raw query and context episodes, the window
and context choice, the model inputs, the RDTC quantiles the paper model predicted
at the scored rows, and the scores computed from them.
"""

import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from test_preprocess import KEYS, assert_item_equal

from tippfn.data import EvalSet
from tippfn.evaluation.scoring import query_scores
from tippfn.evaluation.windowing import PROTOCOLS, unit_items
from tippfn.inference import predict_items
from tippfn.weights import load_model

FIXTURES = Path(__file__).parent / "fixtures"
F = np.load(FIXTURES / "eval_units.npz")
CASES = json.loads(str(F["cases"]))
IDS = [f"{c['set']}-ctx{c['unit']['context']}-{i}" for i, c in enumerate(CASES)]
SLOTTED = {
    "actions",
    "features",
    "mask",
    "action_column_indices",
    "feature_column_indices",
}
PROTOCOL = {
    "v3-systems-bif": PROTOCOLS["synthetic"],
    "tac": PROTOCOLS["tac"],
    "daphnia": PROTOCOLS["daphnia"],
}


@cache
def eval_set(name: str) -> tuple[EvalSet, dict[int, int]]:
    """The fixture's episodes of ``name`` as an evaluation set; episodes without
    stored rows get one placeholder row. Also maps set-wide episode indices to
    positions in it."""
    columns = tuple(str(c) for c in F[f"{name}/columns"])
    episodes = [int(e) for e in F[f"{name}/episodes"]]
    rows = []
    for e in episodes:
        key = f"{name}/episode/{e}"
        rows.append(F[key] if key in F else np.full((1, len(columns)), np.nan))
    meta = {
        k: F[f"{name}/{k}"]
        for k in (
            "sample_index",
            "group",
            "is_critical",
            "split_role",
            "source_kind",
            "snippet_id",
        )
    }
    es = EvalSet(
        name=name,
        columns=columns,
        values=np.concatenate(rows).astype(np.float32),
        episode_offsets=np.cumsum([0, *map(len, rows)]),
        system=np.full(len(episodes), name),
        primary_signal=str(F[f"{name}/primary_signal"]),
        dynamic_columns=tuple(str(c) for c in F[f"{name}/dynamic_columns"]),
        **meta,
    )
    return es, {e: i for i, e in enumerate(episodes)}


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_unit_items_match_paper(i):
    case, unit = CASES[i], CASES[i]["unit"]
    es, index = eval_set(case["set"])
    items = list(
        unit_items(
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
    )
    assert len(items) == 1
    it = items[0]
    assert it.episode_id == case["query_episode_id"]
    assert it.window.anchor == case["anchor_idx"]
    assert (it.window.start, it.window.end) == (
        case["query_window_start_idx"],
        case["query_window_end_idx"],
    )
    assert it.window.is_critical == case["is_critical"]
    assert [index[e] for e in case["context_episodes"]] == it.context_episodes
    # The paper runs stored only the active target and feature slots, and for
    # the synthetic sets no features at all (eval_items.npz covers those).
    want, got = {}, {}
    for k in KEYS:
        want[k] = F[f"{i}/item/{k}"]
        got[k] = it.item[k]
        if k in SLOTTED:
            width = want[k].shape[-1]
            if width == 0 and k.startswith("feature"):
                del want[k], got[k]
                continue
            pad = got[k][..., width:]
            assert (pad == (-1 if k.endswith("indices") else 0)).all(), k
            got[k] = got[k][..., :width]
    if not PROTOCOL[case["set"]].synthetic and it.item["is_future_row"].any():
        # The fixture's real-world features were scaled with the hidden forecast
        # placeholders in the fit, which this code excludes; compare all other
        # tensors exactly.
        want.pop("features", None)
        got.pop("features", None)
    assert_item_equal(got, want)


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_scores_match_paper(i):
    case = CASES[i]
    valid = F[f"{i}/item/valid_mask"]
    quantiles = np.full((len(valid), 99), np.nan, np.float32)
    quantiles[case["quantile_rows"]] = F[f"{i}/quantiles"]
    scores = query_scores(
        quantiles, valid, F[f"{i}/item/is_context_row"], case["unit"]["window_size"]
    )
    assert scores.keys() == case["scores"].keys()
    for name, want in case["scores"].items():
        assert scores[name] == pytest.approx(want, rel=1e-6, abs=1e-7), name


@pytest.mark.weights
@pytest.mark.skipif(
    os.environ.get("TIPPFN_WEIGHTS_DIR") is None, reason="TIPPFN_WEIGHTS_DIR is not set"
)
def test_paper_model_reproduces_fixture_quantiles():
    """Compare with the fixture quantiles on items without scaled features on
    forecast rows (real-world items with features and forecast rows are skipped,
    see above).

    The paper ran in fp16 on GPU; this check runs in fp32 on CPU.
    """
    model = load_model(os.environ["TIPPFN_WEIGHTS_DIR"])
    items, expected, rows = [], [], []
    for i, case in enumerate(CASES):
        unit = case["unit"]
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
        if (
            not PROTOCOL[case["set"]].synthetic
            and it.item["is_future_row"].any()
            and (it.item["feature_column_indices"] >= 0).any()
        ):
            continue
        items.append(it.item)
        expected.append(np.sort(F[f"{i}/quantiles"].astype(np.float32), axis=-1))
        rows.append(case["quantile_rows"])
    assert items
    quantiles = np.sort(predict_items(model, items), axis=-1)
    diff = max(
        np.abs(q[r] - e).max()
        for q, r, e in zip(quantiles, rows, expected, strict=True)
    )
    print(f"max |diff| = {diff:.3g}")
    assert diff < 1e-2
