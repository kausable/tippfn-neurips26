import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tippfn.evaluation.auroc import auroc
from tippfn.evaluation.windowing import PROTOCOLS, unit_items
from tippfn.model import TipPFN, TipPFNConfig

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "figures"))
import evaluate  # noqa: E402
import fig4_context_sweep as fig4  # noqa: E402
from test_evaluate import toy_set  # noqa: E402

# Values printed in the published Figure 4a, rows window 128/96/64, columns
# (context, features) for context 0..2 x features 0/1/8/16.
PUBLISHED_TIPPFN = {
    128: [0.55, 0.60, 0.74, 0.77, 0.75, 0.73, 0.89, 0.90, 0.81, 0.80, 0.94, 0.95],
    96: [0.60, 0.60, 0.75, 0.78, 0.66, 0.66, 0.80, 0.83, 0.68, 0.70, 0.87, 0.90],
    64: [0.54, 0.56, 0.66, 0.68, 0.51, 0.51, 0.65, 0.68, 0.55, 0.56, 0.77, 0.82],
}
PUBLISHED_TABPFN = {
    128: [0.51, 0.51, 0.54, 0.58, 0.56, 0.56, 0.75, 0.80],
    96: [0.51, 0.51, 0.55, 0.58, 0.56, 0.56, 0.76, 0.81],
    64: [0.54, 0.54, 0.58, 0.60, 0.57, 0.57, 0.78, 0.83],
}


def mixed_set():
    """The toy session plus simulated context episodes (``source_kind`` synthetic)."""
    es = toy_set()
    sim = es
    n = len(es.is_critical)
    values = es.values.copy()
    values[:, 0] += n
    return dataclasses.replace(
        es,
        values=np.concatenate([es.values, values]),
        episode_offsets=np.r_[es.episode_offsets, es.episode_offsets[1:] + len(values)],
        sample_index=np.zeros(2 * n, dtype=int),
        group=np.r_[es.group, sim.group],
        is_critical=np.r_[es.is_critical, sim.is_critical],
        split_role=np.r_[es.split_role, np.full(n, "context")],
        source_kind=np.r_[es.source_kind, np.full(n, "synthetic")],
        snippet_id=np.r_[es.snippet_id, sim.snippet_id],
        system=np.r_[es.system, sim.system],
    )


def test_heatmap_matches_published(tmp_path):
    values, aucs = fig4.main(["--out", str(tmp_path / "f.png"), "--check"])
    assert (tmp_path / "f.png").stat().st_size > 0
    for method, published in (
        ("TipPFN", PUBLISHED_TIPPFN),
        ("TabPFN", PUBLISHED_TABPFN),
    ):
        sub = values[values["method"] == method]
        for window, row in published.items():
            got = (
                sub[sub["window_size"] == window]
                .sort_values(["context", "features"])["auroc"]
                .round(2)
            )
            np.testing.assert_allclose(got, row, atol=1e-9)
    assert len(aucs) == 30 and aucs["auc"].between(0.4, 1).all()


def test_check_flags_differences():
    paper_cells = pd.read_csv(fig4.ROOT / "reference/fig4a_auroc_cells.csv")
    cells = paper_cells.copy()
    cells.loc[cells["method"] == "TabPFN", "auroc_mean"] += 0.05
    aucs = fig4.roc_aucs(pd.read_csv(fig4.ROOT / "reference/fig4b_daphnia_scores.csv"))
    diff = fig4.compare(
        fig4.heatmap_values(cells), aucs, fig4.heatmap_values(paper_cells), aucs
    )
    a = diff[diff["panel"] == "a"].set_index("method")["diff"]
    np.testing.assert_allclose(a.loc["TabPFN"], 0.05, atol=1e-12)
    np.testing.assert_allclose(a.loc["TipPFN"], 0.0, atol=1e-12)
    assert (diff.loc[diff["panel"] == "b", "diff"] == 0).all()


def test_roc_curve_area_is_auroc():
    rng = np.random.default_rng(0)
    labels = rng.random(200) < 0.4
    scores = np.round(rng.normal(size=200) + labels, 1)  # with ties
    fpr, tpr = fig4.roc_curve(labels, scores)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1
    assert np.trapezoid(tpr, fpr) == pytest.approx(auroc(labels, scores))


def test_sweep_cells_pool_systems(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for system in ("a", "b"):
        for delta in (0, 10):
            for k in range(20):
                rows.append(
                    dict(
                        system=system,
                        delta=delta,
                        context=1,
                        window_size=64,
                        features=8,
                        is_critical=k % 2 == 0,
                        **{
                            "tippfn:nc:1-median": rng.normal() + (k % 2 == 0),
                            "tabpfn:nc:1-median": rng.normal(),
                        },
                    )
                )
    path = tmp_path / "s.parquet"
    pd.DataFrame(rows).to_parquet(path)
    cells = fig4.sweep_cells([path])
    assert set(cells["method"]) == {"TipPFN", "TabPFN"}
    assert (cells["n_pos"] == 20).all() and len(cells) == 4
    values = fig4.heatmap_values(cells)
    assert len(values) == 2


def test_context_source_kind():
    es = mixed_set()
    protocol = PROTOCOLS["daphnia"]
    kw = dict(context=2, window_size=16, delta=2)
    real = list(unit_items(es, protocol, **kw))
    sim = list(unit_items(es, protocol, context_source_kind="synthetic", **kw))
    assert [it.episode for it in real] == [it.episode for it in sim]
    assert all(es.source_kind[e] == "real" for it in real for e in it.context_episodes)
    assert all(
        es.source_kind[e] == "synthetic" for it in sim for e in it.context_episodes
    )


def test_evaluate_daphnia_ctxsweep_feeds_figure(tmp_path):
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "daphnia",
        "axes": {
            "context_source_kind": ["real", "synthetic"],
            "context": [0, 2],
            "seed": [42],
            "window_size": [16],
        },
        "shards": 1,
        "repeats": 10,
    }
    scores = evaluate.evaluate(mixed_set(), run, model, {}, batch_size=8)
    assert set(scores["context_source_kind"]) == {"real", "synthetic"}
    path = tmp_path / "daphnia.parquet"
    scores.to_parquet(path)
    items = fig4.daphnia_scores(path)
    aucs = fig4.roc_aucs(items)
    assert len(aucs) == 4 and aucs["auc"].between(0, 1).all()
