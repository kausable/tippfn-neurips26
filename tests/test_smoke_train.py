"""End-to-end CPU smoke run of the training loop on a tiny model and shard."""

from pathlib import Path

import numpy as np

from tippfn.columns import TRAIN_COLUMNS
from tippfn.train import TrainConfig, train
from tippfn.weights import load_model

ROOT = Path(__file__).parents[1]


def test_smoke_training_run(tmp_path, capsys):
    values = np.load(ROOT / "tests/parity/fixtures/training_views.npz")["values"]
    np.savez(
        tmp_path / "shard_0000.npz",
        values=values,
        columns=np.array(TRAIN_COLUMNS),
        sample_id=np.arange(len(values)),
        bifurcation_type=np.array(["fold"] * len(values)),
    )
    config = TrainConfig.from_yaml(
        ROOT / "configs/train_smoke.yaml",
        data=str(tmp_path / "shard_*.npz"),
        out_dir=str(tmp_path / "run"),
        stop_step=6,
        checkpoint_every=3,
        log_every=3,
    )
    weights = train(config)

    losses = [float(line.split()[3]) for line in capsys.readouterr().out.splitlines()]
    assert len(losses) == 2 and all(np.isfinite(losses))
    assert sorted(p.name for p in (tmp_path / "run").glob("*.pt")) == [
        "step_000003.pt",
        "step_000006.pt",
    ]
    model = load_model(weights)
    assert model.config.d_model == 32


def test_paper_config():
    from tippfn.optim import OptimConfig, lr_scale

    config = TrainConfig.from_yaml(ROOT / "configs/train_paper.yaml")
    optim = OptimConfig(**config.optim)
    assert optim == OptimConfig()
    assert (config.stop_step, optim.schedule_steps) == (22_000, 200_000)
    assert (config.batch_size, config.global_batch_size) == (42, 168)
    assert lr_scale(config.stop_step, optim) == np.float64(
        0.1 + 0.9 * (1 - 20_001 / 198_000)
    )


def _shard(tmp_path, shards=1):
    values = np.load(ROOT / "tests/parity/fixtures/training_views.npz")["values"]
    for k in range(shards):
        np.savez(
            tmp_path / f"shard_{k:04d}.npz",
            values=values,
            columns=np.array(TRAIN_COLUMNS),
            sample_id=np.arange(len(values)),
            bifurcation_type=np.array(["fold"] * len(values)),
        )
    return str(tmp_path / "shard_*.npz")


def test_accumulated_gradient_is_mean_over_data_ranks(tmp_path):
    import torch

    from tippfn.data import TrainingViews
    from tippfn.model import TipPFN, TipPFNConfig
    from tippfn.train import accumulate_gradients

    config = TrainConfig(data="", out_dir="", precision="fp32")
    _shard(tmp_path)
    paths = sorted(str(p) for p in tmp_path.glob("shard_*.npz"))
    loader = torch.utils.data.DataLoader(TrainingViews(paths), batch_size=2)
    stream = iter(loader)
    batches = [next(stream), next(stream)]
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()

    def grads(bs):
        model.zero_grad()
        loss = accumulate_gradients(model, bs, config)
        return loss, [p.grad.clone() for p in model.parameters() if p.grad is not None]

    loss, accumulated = grads(batches)
    singles = [grads([b]) for b in batches]
    assert np.isclose(loss, np.mean([s[0] for s in singles]))
    for g, g0, g1 in zip(accumulated, singles[0][1], singles[1][1], strict=True):
        torch.testing.assert_close(g, (g0 + g1) / 2, rtol=1e-5, atol=1e-7)


def test_single_process_runs_all_data_ranks(tmp_path, monkeypatch):
    import pytest

    import tippfn.train as train_module

    ranks = []
    views = train_module.TrainingViews

    def recording(*args, rank, world_size, **kwargs):
        ranks.append((rank, world_size))
        return views(*args, rank=rank, world_size=world_size, **kwargs)

    monkeypatch.setattr(train_module, "TrainingViews", recording)
    overrides = dict(data=_shard(tmp_path, 2), out_dir=str(tmp_path / "run"))
    config = TrainConfig.from_yaml(
        ROOT / "configs/train_smoke.yaml",
        **overrides,
        global_batch_size=4,
        stop_step=2,
    )
    train(config)
    assert ranks == [(0, 2), (1, 2)]
    with pytest.raises(ValueError, match="global_batch_size"):
        train(
            TrainConfig.from_yaml(
                ROOT / "configs/train_smoke.yaml", **overrides, global_batch_size=3
            )
        )
