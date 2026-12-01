import numpy as np
import pytest
import torch

from tippfn.batch import collate, model_inputs
from tippfn.columns import TRAIN_COLUMNS, ColumnLayout
from tippfn.data import EvalSet, TrainingShard, TrainingViews
from tippfn.model import TipPFN, TipPFNConfig
from tippfn.normalize import forward_fill_, observed_prefix
from tippfn.preprocess import build_eval_item, extend_query


def random_shard(n: int, rng: np.random.Generator) -> dict:
    values = rng.normal(size=(n, 4 * 256, len(TRAIN_COLUMNS))).astype(np.float32)
    values[:, :, 0] = np.repeat(np.arange(4), 256)
    values[:, :, 1] = np.tile(np.linspace(0, 10, 256), 4)
    return dict(
        values=values,
        sample_id=np.arange(n),
        bifurcation_type=np.array(["fold"] * n),
        columns=np.array(TRAIN_COLUMNS),
        episodes_per_sample=np.array(4),
        steps_per_episode=np.array(256),
    )


def test_layout_groups():
    layout = ColumnLayout(TRAIN_COLUMNS)
    assert layout.payload_names[layout.rdtc] == "rel_distance_to_crit"
    assert len(layout.dynamic) == 14
    assert layout.payload_indices(["y", "x"]) == [1, 2]
    with pytest.raises(ValueError):
        ColumnLayout(("time", "x"))


def test_forward_fill():
    x = torch.tensor([[np.nan, 1.0], [2.0, np.inf], [np.nan, np.nan]])
    forward_fill_(x)
    torch.testing.assert_close(
        x, torch.tensor([[np.nan, 1.0], [2.0, 1.0], [2.0, 1.0]]), equal_nan=True
    )
    y = torch.tensor([[1.0], [np.inf], [np.nan]])
    forward_fill_(y, nan_only=True)
    assert y[2, 0] == np.inf


def test_observed_prefix():
    mask = torch.zeros(6, 3, dtype=torch.bool)
    mask[:, 0] = True
    mask[4:, 1] = True
    valid = torch.tensor([True] * 5 + [False])
    assert observed_prefix(mask, valid, [1, 2]).tolist() == [True] * 4 + [False] * 2
    assert observed_prefix(mask, valid, [2]).tolist() == valid.tolist()


def test_training_views_feed_the_model(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(2):
        np.savez(tmp_path / f"shard_{i}.npz", **random_shard(2, rng))
    assert len(TrainingShard.load(tmp_path / "shard_0.npz")) == 2

    views = list(TrainingViews(sorted(tmp_path.glob("*.npz")), views_per_sample=2))
    assert len(views) == 8
    batch = collate(views)
    assert batch["actions"].shape == (8, 512, 16)
    assert not torch.isnan(batch["features"]).any()
    assert batch["mask"][:, :, 0].sum(1).eq(192).all()  # RDTC masked on query rows

    model = TipPFN(TipPFNConfig(d_model=32, d_output=9, num_layers=1, num_heads=4))
    with torch.no_grad():
        out = model.eval()(**model_inputs(batch))
    assert out.shape == (8, 512, 16, 9)
    assert torch.isfinite(out).all()


def test_training_views_sample_limit(tmp_path):
    np.savez(tmp_path / "shard_0.npz", **random_shard(4, np.random.default_rng(0)))
    views = TrainingViews([tmp_path / "shard_0.npz"], views_per_sample=1)
    assert len(list(views)) == 4
    views.sample_limit = 3
    assert len(list(views)) == 3


def test_eval_set_roundtrip(tmp_path):
    columns = ("episode_id", "time", "rel_distance_to_crit", "x", "y")
    lengths = [300, 250, 280]
    values = np.concatenate(
        [
            np.c_[np.full(n, i), np.arange(n), np.linspace(1, -0.1, n), np.ones((n, 2))]
            for i, n in enumerate(lengths)
        ]
    ).astype(np.float32)
    path = tmp_path / "set.npz"
    np.savez(
        path,
        name=np.array("toy"),
        columns=np.array(columns),
        values=values,
        episode_offsets=np.cumsum([0, *lengths]),
        sample_index=np.zeros(3, dtype=np.int64),
        group=np.array(["critical", "nc_flat", "critical"]),
        is_critical=np.array([True, False, True]),
        split_role=np.array(["query"] * 3),
        source_kind=np.array([""] * 3),
        snippet_id=np.array([""] * 3),
        system=np.array(["toy"] * 3),
        primary_signal=np.array("x"),
        dynamic_columns=np.array([], dtype=str),
    )
    es = EvalSet.load(path)
    assert es.num_episodes == 3
    assert len(es.episode(1)) == 250
    assert es.episodes_of_sample(0).tolist() == [0, 1, 2]

    query, is_future = extend_query(es.episode(2)[100:228], es.layout, 128, 192)
    assert len(query) == 192 and is_future.sum() == 64
    assert query[0, 1] == 0 and query[-1, 1] == 191
    item = build_eval_item(
        [es.episode(0)],
        query,
        is_future,
        es.layout,
        ["rel_distance_to_crit", "x"],
        ["y"],
        synthetic=True,
        window_size=128,
        seed=42,
    )
    assert int(item["valid_mask"].sum()) == 256 + 192
    assert item["mask"][384:448, 1].all() and not item["mask"][:384, 1].any()
