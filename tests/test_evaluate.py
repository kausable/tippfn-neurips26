import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tippfn.baselines import Series, series
from tippfn.baselines.bury import Bury
from tippfn.baselines.ews import indicator_taus
from tippfn.baselines.zhuge import Zhuge
from tippfn.data import EvalSet
from tippfn.evaluation.windowing import PROTOCOLS, unit_items
from tippfn.model import TipPFN, TipPFNConfig

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import evaluate  # noqa: E402
import make_table1  # noqa: E402


def toy_set() -> EvalSet:
    """One recording session: 3 episodes that reach their transition, 3 that don't."""
    rng = np.random.default_rng(0)
    rows, critical = [], []
    for e in range(6):
        n = 300
        rdtc = np.clip(np.linspace(1.5, -0.2, n), 0, None) if e < 3 else np.ones(n)
        signal = rng.normal(size=n) * (2 - rdtc)
        rows.append(np.column_stack([np.full(n, e + 1), np.arange(n), rdtc, signal]))
        critical.append(e < 3)
    n = len(rows)
    critical = np.array(critical)
    return EvalSet(
        name="toy",
        columns=("episode_id", "time", "rel_distance_to_crit", "signal"),
        values=np.concatenate(rows).astype(np.float32),
        episode_offsets=np.cumsum([0, *map(len, rows)]),
        sample_index=np.zeros(n, dtype=int),
        group=np.where(critical, "critical", "nc_baseline"),
        is_critical=critical,
        split_role=np.full(n, "query"),
        source_kind=np.full(n, "real"),
        snippet_id=np.full(n, ""),
        system=np.full(n, "toy"),
        primary_signal="signal",
        dynamic_columns=("signal",),
    )


def test_evaluate_end_to_end(tmp_path):
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "swec",
        "axes": {"context": [0, 1], "seed": [42, 43], "window_size": [128]},
        "shards": 4,
        "repeats": 10,
    }
    baselines = evaluate.baseline_scorers(["ews"], "cpu")
    scores = evaluate.evaluate(toy_set(), run, model, baselines, batch_size=8)
    assert set(scores["context"]) == {0, 1} and set(scores["seed"]) == {42, 43}
    assert {"tippfn:fc:1-median", "dews:w128:var_tau", "is_critical"} <= set(scores)
    path = tmp_path / "scores.parquet"
    scores.to_parquet(path)
    cells = make_table1.cells_from_scores("swec", path, run["repeats"])
    source = make_table1.table_source(cells)
    assert set(source["row"]) == {"SWEC-iEEG"} and source["auroc"].between(0, 1).all()


def test_score_rows_record_the_item_windows():
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "swec",
        "axes": {"context": [0, 1], "seed": [42], "window_size": [128]},
        "shards": 1,
        "repeats": 2,
    }
    es = toy_set()
    scores = evaluate.evaluate(es, run, model, {}, batch_size=8)
    feasible = scores[scores["window_start"] >= 0]
    assert len(feasible) > 0
    assert (feasible["window_end"] - feasible["window_start"] + 1 <= 128).all()
    assert (feasible["anchor"] - feasible["delta"] == feasible["window_end"]).all()
    for row in scores.itertuples():
        items = list(
            unit_items(
                es,
                PROTOCOLS["swec"],
                context=row.context,
                window_size=128,
                delta=row.delta,
                seed=row.seed,
                queries=None,
            )
        )
        it = next(i for i in items if i.episode_id == row.query_episode_id)
        assert (it.window.start, it.window.end, it.window.anchor) == (
            row.window_start,
            row.window_end,
            row.anchor,
        )
        assert len(row.context_episode_ids) == row.context
        assert row.query_episode_id not in list(row.context_episode_ids)


def test_shard_order():
    assert evaluate.shard_order(list(range(10)), 4) == [0, 4, 8, 1, 5, 9, 2, 6, 3, 7]


@pytest.mark.parametrize("context", [0, 1, 2])
def test_swec_preserves_raw_context_rdtc_only(context):
    es = toy_set()
    protocol = PROTOCOLS["swec"]
    transformed = dataclasses.replace(protocol, context_rdtc_tanh=True)
    kwargs = dict(context=context, window_size=64, delta=10, seed=42)
    raw_items = list(unit_items(es, protocol, **kwargs))
    tanh_items = list(unit_items(es, transformed, **kwargs))
    assert len(raw_items) == len(tanh_items) == 6
    has_raw_control = False
    for raw, squashed in zip(raw_items, tanh_items, strict=True):
        assert (raw.episode, raw.context_episodes, raw.window) == (
            squashed.episode,
            squashed.context_episodes,
            squashed.window,
        )
        ctx = raw.item["is_context_row"]
        torch.testing.assert_close(
            squashed.item["actions"][ctx, 0],
            torch.tanh(raw.item["actions"][ctx, 0] / 0.2),
            rtol=0,
            atol=0,
        )
        for name in raw.item:
            if name != "actions":
                assert torch.equal(raw.item[name], squashed.item[name]), name
        assert torch.equal(raw.item["actions"][:, 1:], squashed.item["actions"][:, 1:])
        assert torch.equal(raw.item["actions"][~ctx], squashed.item["actions"][~ctx])
        if context == 1 and not es.is_critical[raw.context_episodes[0]]:
            # Constant control labels stay exactly 1 in the raw SWEC context
            # labels, rather than tanh(5).
            assert torch.all(raw.item["actions"][ctx, 0] == 1)
            has_raw_control = True
    if context == 1:
        assert has_raw_control


def test_only_swec_uses_raw_context_labels():
    assert not PROTOCOLS["swec"].context_rdtc_tanh
    assert all(p.context_rdtc_tanh for name, p in PROTOCOLS.items() if name != "swec")


@pytest.mark.parametrize("run_name", ["swec-0c", "swec-12c"])
def test_swec_runs_use_one_item_shard(run_name):
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/eval_table1.yaml").read_text()
    )
    run = config[run_name]
    assert run["shards"] == 1
    items = list(range(807))
    assert evaluate.shard_order(items, run["shards"]) == items


def test_evaluate_resumes_from_parts(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "swec",
        "axes": {"context": [0], "seed": [42, 43], "window_size": [128]},
        "shards": 4,
        "repeats": 10,
    }
    parts = tmp_path / "parts"
    full = evaluate.evaluate(toy_set(), run, model, {}, batch_size=8, parts=parts)
    names = sorted(p.name for p in parts.glob("*.parquet"))
    assert len(names) == len(evaluate.settings(run))

    (parts / names[0]).unlink()
    calls = []
    score = evaluate.score_setting
    monkeypatch.setattr(
        evaluate, "score_setting", lambda *a: calls.append(a[3]) or score(*a)
    )
    resumed = evaluate.evaluate(toy_set(), run, model, {}, batch_size=8, parts=parts)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(resumed, full)


def test_table_without_swec():
    cells = pd.read_csv(Path(__file__).parents[1] / "reference/auroc_cells_tippfn.csv")
    result = make_table1.table(
        make_table1.table_source(cells[cells["dataset"] != "swec"])
    )
    assert result.loc["SWEC-iEEG"].isna().all()
    rows = result.drop(index=["SWEC-iEEG", "All datasets"])
    pd.testing.assert_series_equal(
        result.loc["All datasets"], rows.mean(), check_names=False
    )


def test_full_windows_drops_truncated_windows():
    es = toy_set()
    loose = PROTOCOLS["swec"]
    strict = dataclasses.replace(loose, full_windows=True)

    def windows(protocol, delta):
        items = unit_items(es, protocol, context=0, window_size=128, delta=delta)
        return [(it.window.is_critical, it.window.length) for it in items]

    truncated = windows(loose, 200)
    assert any(crit and length < 128 for crit, length in truncated)
    assert windows(strict, 200) == [w for w in truncated if w[1] == 128]
    assert windows(strict, 0) == windows(loose, 0)


def test_evaluate_sample_limit():
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "swec",
        "axes": {"context": [0], "seed": [42], "window_size": [128]},
        "shards": 4,
        "repeats": 10,
    }
    full = evaluate.evaluate(toy_set(), run, model, {}, batch_size=8)
    limited = evaluate.evaluate(
        toy_set(), {**run, "samples": 1}, model, {}, batch_size=8
    )
    pd.testing.assert_frame_equal(limited, full)


def test_synthetic_baseline_input_is_zero_filled_window():
    """Synthetic sets: EWS, Bury and Huang scored the query window with non-finite
    values set to 0 (no ``whist`` scope); an all-NaN window must not fail."""
    es = toy_set()
    signal = es.values[:, es.columns.index("signal")]
    items = list(unit_items(es, PROTOCOLS["swec"], context=0, window_size=128, delta=0))
    item = next(it for it in items if it.window.is_critical)
    start = es.episode_offsets[item.episode] + item.window.start
    end = es.episode_offsets[item.episode] + item.window.end + 1
    signal[end - 20 : end] = np.nan
    other = next(it for it in items if not it.window.is_critical)
    lo = es.episode_offsets[other.episode]
    signal[lo + other.window.start : lo + other.window.end + 1] = np.nan

    x = series(es, item, 128, synthetic=True)
    expected = np.nan_to_num(signal[start:end])
    assert np.array_equal(x.signal, expected) and list(x.scopes()) == ["w128"]
    raw = series(es, item, 128)
    assert np.isnan(raw.signal[-1]) and list(raw.scopes()) == ["w128", "whist"]

    ews = evaluate.baseline_scorers(["ews"], "cpu")["ews"]
    setting = {"window_size": 128}
    scores = ews(es, [item, other], setting, True)
    assert scores[0] == {
        f"dews:w128:{k}": v for k, v in indicator_taus(expected).items()
    }
    assert all(":whist:" not in k for s in scores for k in s)
    assert ews(es, [item], setting, False)[0].keys() >= {"dews:whist:var_tau"}


def test_baselines_skip_or_zero_unobserved_windows():
    """Like the paper: Bury et al. scores an all-zero input, Zhuge et al. skips."""
    bury = Bury.__new__(Bury)
    bury.length = 500
    nan = np.full(64, np.nan)
    assert np.array_equal(bury.prepare(nan, np.arange(64.0), "resample"), np.zeros(500))
    zhuge = Zhuge.__new__(Zhuge)
    zhuge.modes = ("resample",)
    assert zhuge([Series(nan, np.arange(64.0), np.ones(64), 0, 64)]) == [{}]


def test_summary_without_table1_setting(tmp_path):
    """A run without the Table 1 window (e.g. TabPFN at window 64) has no Table 1
    cells; the summary must not fail on them."""
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    run = {
        "protocol": "swec",
        "axes": {"context": [0], "seed": [42], "window_size": [64]},
        "shards": 4,
        "repeats": 10,
    }
    path = tmp_path / "scores.parquet"
    evaluate.evaluate(toy_set(), run, model, {}, batch_size=8).to_parquet(path)
    source = make_table1.table_source(make_table1.cells_from_scores("swec", path))
    assert source.empty
    assert source.pivot_table("auroc", "row", "context").empty


def test_kept_items():
    keep = evaluate.kept_items(10, 4, 0.5)
    # shards of sizes 3, 3, 2, 2 at positions 0-2, 3-5, 6-7, 8-9
    assert [
        sum(a <= k < b for k in keep) for a, b in [(0, 3), (3, 6), (6, 8), (8, 10)]
    ] == [2, 2, 1, 1]
    # 512 items: the selection checked against the paper's TabPFN score files
    keep = evaluate.kept_items(512, 4, 0.5)
    assert len(keep) == 256 and keep[:8] == [5, 6, 7, 8, 10, 14, 15, 17]


def test_tabpfn_keep_fraction(monkeypatch):
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()

    def fake_tabpfn(es, items, setting, synthetic):

        return [{"tabpfn:nc:1-median": 0.5} for _ in items]

    run = {
        "protocol": "swec",
        "axes": {"context": [1], "seed": [42], "window_size": [128]},
        "shards": 2,
        "repeats": 10,
        "tabpfn_keep_fraction": 0.5,
    }
    scores = evaluate.evaluate(
        toy_set(), run, model, {"tabpfn": fake_tabpfn}, batch_size=8
    )
    for _, g in scores.groupby("delta"):
        assert g["tabpfn:nc:1-median"].notna().sum() == len(
            evaluate.kept_items(len(g), 2, 0.5)
        )


def test_resolve_weights():
    """``--weights`` resolves through ``models`` and works on configs without it
    (``configs/eval_figures.yaml``), which used to raise ``KeyError: 'models'``."""
    root = Path(__file__).parents[1] / "configs"
    table1 = yaml.safe_load((root / "eval_table1.yaml").read_text())
    figures = yaml.safe_load((root / "eval_figures.yaml").read_text())
    assert "models" not in figures
    assert evaluate.resolve_weights(table1, "d96") == table1["models"]["d96"]["weights"]
    assert evaluate.resolve_weights(table1, "w/dir") == "w/dir"
    assert evaluate.resolve_weights(figures, "w/dir") == "w/dir"
    assert evaluate.resolve_weights({"models": None}, "w/dir") == "w/dir"


def test_eval_sets_config(tmp_path, monkeypatch):
    """Set names come from configs/eval_sets.yaml: a renamed synthetic set runs
    the `synthetic` grid, and an existing file is used as is."""
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/eval_table1.yaml").read_text()
    )
    assert evaluate.run_config(config, "v3-synth") is config["synthetic"]
    assert evaluate.run_config(config, "tac") is config["tac"]
    sets = {**make_table1.SETS, "synthetic": ["v9-new"]}
    monkeypatch.setattr(make_table1, "SETS", sets)
    assert evaluate.run_config(config, "v9-new") is config["synthetic"]
    monkeypatch.chdir(tmp_path)
    Path("v9-new").touch()
    assert evaluate.eval_set_path("v9-new") == Path("v9-new")
    assert evaluate.eval_set_path("data/other.npz") == Path("data/other.npz")


def test_downloaded_set_is_checked(tmp_path, monkeypatch):
    """A downloaded set must have the SHA-256 of configs/eval_sets.yaml."""
    (tmp_path / "tac.npz").write_bytes(b"tac")
    monkeypatch.setattr(evaluate, "download", lambda *a: tmp_path)
    monkeypatch.chdir(tmp_path)
    sets = {**make_table1.SETS, "sha256": {"tac": hashlib.sha256(b"tac").hexdigest()}}
    monkeypatch.setattr(make_table1, "SETS", sets)
    assert evaluate.eval_set_path("tac") == tmp_path / "tac.npz"
    monkeypatch.setitem(sets["sha256"], "tac", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate.eval_set_path("tac")


def test_eval_sets_config_lists_every_checksum():
    sets = make_table1.SETS
    assert set(sets["sha256"]) == set(sets["synthetic"] + sets["real"])
