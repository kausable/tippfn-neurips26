"""Sequence builder, labels and upstream-block extraction of scripts/bury_retrain.py.

The tests that download upstream ``DL_training.py`` and train with Keras need the
``baselines`` extra and network access, so they only run with ``TIPPFN_BASELINES=1``.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tippfn.columns import TRAIN_COLUMNS

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bury_retrain as br  # noqa: E402

optin = pytest.mark.skipif(
    os.environ.get("TIPPFN_BASELINES") != "1", reason="TIPPFN_BASELINES is not 1"
)
COL = {c: i for i, c in enumerate(TRAIN_COLUMNS)}


def sample(cross: list[int | None], nan_from: list[int | None], t: int = 256):
    """One sample of ``len(cross)`` episodes; RDTC reaches 0 at ``cross[e]`` and
    ``x`` is NaN from ``nan_from[e]`` on."""
    rng = np.random.default_rng(0)
    rows = []
    for e, (c, n) in enumerate(zip(cross, nan_from, strict=True)):
        v = rng.normal(size=(t, len(TRAIN_COLUMNS))).astype(np.float32)
        v[:, COL["episode_id"]] = e
        v[:, COL["time"]] = np.arange(t)
        v[:, COL["rel_distance_to_crit"]] = 1.0 - np.arange(t) / (c or 10 * t)
        if n is not None:
            v[n:, COL["x"]] = np.nan
        rows.append(v)
    return np.concatenate(rows)


def test_sequences_and_labels():
    values = sample(
        cross=[100, None, 50, 5, None], nan_from=[None, None, 10, None, 200]
    )
    seqs = br.sample_sequences(values, "hopf")
    # episode 2 has 10 finite rows (< 25) and is dropped
    assert [(len(x), y, c) for x, _, y, c in seqs] == [
        (100, 1, True),  # cut before RDTC reaches 0, the sample's bifurcation type
        (256, 3, False),  # never reaches 0: null, whole episode
        (25, 1, True),  # cut extended to min_len
        (200, 3, False),  # cut at the first NaN
    ]
    x, t, _, _ = seqs[0]
    np.testing.assert_array_equal(x, values[:100, COL["x"]])
    np.testing.assert_array_equal(t, np.arange(100))


def write_fixture_shard(path: Path) -> None:
    values = np.load(ROOT / "tests/parity/fixtures/training_views.npz")["values"]
    np.savez(
        path,
        values=values,
        columns=np.array(TRAIN_COLUMNS),
        sample_id=np.arange(len(values)),
        bifurcation_type=np.array(["fold", "hopf", "transcritical"] * 2),
    )


def test_build(tmp_path):
    pytest.importorskip("statsmodels")
    write_fixture_shard(tmp_path / "shard_0000.npz")
    data = br.build([str(tmp_path / "shard_0000.npz")], tmp_path / "seq.npz", 6)
    assert data["resid"].shape == (24, 256)
    assert np.bincount(data["label"], minlength=4).tolist() == [5, 4, 4, 11]
    np.testing.assert_array_equal(data["critical"], data["label"] < 3)
    for r, n in zip(data["resid"], data["length"], strict=True):
        assert not r[: 256 - n].any() and np.all(np.isfinite(r))
    # residuals of the whole episode are the baseline's LOWESS residuals
    values = np.load(tmp_path / "shard_0000.npz")["values"][0, 512:768]
    want = br.lowess_residuals(
        values[:, COL["x"]].astype(np.float64),
        values[:, COL["time"]].astype(np.float64),
        0.2,
    )
    np.testing.assert_allclose(data["resid"][2], want, rtol=1e-6, atol=1e-7)

    limited = br.build([str(tmp_path / "shard_0000.npz")], tmp_path / "s.npz", 2)
    assert limited["sample_id"].tolist() == [0] * 4 + [1] * 4


def test_split_keeps_samples_together():
    sample_id = np.repeat(np.arange(40), 4)
    split = br.split_by_sample(sample_id)
    assert [len(v) // 4 for v in split.values()] == [28, 6, 6]
    sets = [set(sample_id[v]) for v in split.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    again = br.split_by_sample(sample_id)
    assert all(np.array_equal(split[k], again[k]) for k in split)


@pytest.mark.parametrize("model_type", [1, 2])
def test_augment(model_type):
    rng = np.random.default_rng(0)
    resid = np.zeros(256, np.float32)
    resid[-60:] = rng.normal(size=60) + 0.1
    for _ in range(50):
        x = br.augment(resid, 60, model_type, rng)
        nonzero = x != 0
        assert not x[:196].any() and nonzero.any()
        assert np.isclose(np.abs(x[nonzero]).mean(), 1.0)
        if model_type == 2:
            assert x[-1] != 0
    np.testing.assert_allclose(
        br.unaugmented({"resid": resid[None]}, np.array([0]))[0, -60:, 0],
        resid[-60:] / np.abs(resid[-60:]).mean(),
        rtol=1e-6,
    )


UPSTREAM_LIKE = """
import sys
model_type = int(sys.argv[1])
ts_len = 1500
CNN_layers = 1
learning_rate_param = 0.0005
batch_param = 1000
initializer_param = "lecun_normal"
model = Sequential()
model.add(Dense(4, input_shape=(ts_len, 1), kernel_initializer=initializer_param))
if CNN_layers == 2:
    model.add(Dense(8))
model_name = "best_model.pkl"
model.fit(train)
model = load_model(model_name)
"""


def test_upstream_blocks():
    hyper, block = br.upstream_blocks(UPSTREAM_LIKE)
    assert br.upstream_hyperparameters(UPSTREAM_LIKE) == {
        "CNN_layers": 1,
        "learning_rate_param": 0.0005,
        "batch_param": 1000,
        "initializer_param": "lecun_normal",
    }
    assert block.splitlines()[0] == "model = Sequential()"
    assert "ts_len = " not in block and "model_name" not in block and "fit" not in block
    with pytest.raises(ValueError, match="unexpected layout"):
        br.upstream_blocks(UPSTREAM_LIKE.replace("batch_param = 1000", "f(1)"))


@optin
def test_upstream_model():
    source = br.upstream_source()
    hp = br.upstream_hyperparameters(source)
    assert (hp["learning_rate_param"], hp["batch_param"], hp["epoch_param"]) == (
        0.0005,
        1000,
        1500,
    )
    model = br.upstream_model(source, 256)
    assert model.input_shape == (None, 256, 1) and model.output_shape == (None, 4)
    assert model.count_params() == 23_334


@optin
def test_smoke_train_and_score(tmp_path):
    from tippfn.baselines import Series
    from tippfn.baselines.bury import Bury

    write_fixture_shard(tmp_path / "shard_0000.npz")
    br.main(
        ["build", "--shards", str(tmp_path / "shard_*.npz"), "--out"]
        + [str(tmp_path / "seq.npz"), "--smoke"]
    )
    br.main(
        ["train", "--sequences", str(tmp_path / "seq.npz"), "--out-dir"]
        + [str(tmp_path / "ckpt"), "--smoke", "--verbose", "0"]
    )
    names = sorted(p.name for p in (tmp_path / "ckpt").glob("*.keras"))
    assert names == ["best_model_1_1_len256.keras", "best_model_2_2_len256.keras"]

    model = Bury(checkpoints=tmp_path / "ckpt")
    assert model.length == 256 and len(model.models) == 2
    t = np.arange(80.0)
    (scores,) = model([Series(np.sin(t / 5), t, np.zeros(80), 40, 40)])
    assert 0.0 <= scores["bury:resample:w40:prob_tip"] <= 1.0
