"""Training parity against the paper-time code: the Muon/AdamW parameter groups,
the learning-rate schedule, and three optimiser steps of a small model on a fixed
batch (loss values and resulting weights)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tippfn.model import TipPFN, TipPFNConfig
from tippfn.optim import OptimConfig, build_optimizers, build_schedulers, lr_scale
from tippfn.train import TrainConfig, train_step

F = np.load(Path(__file__).parent / "fixtures" / "training_step.npz")
META = json.loads(str(F["meta"]))


def groups(model: torch.nn.Module) -> list[dict]:
    names = {id(p): n for n, p in model.named_parameters()}
    out = []
    for opt in build_optimizers(model, OptimConfig()):
        for g in opt.param_groups:
            out.append(
                {
                    "optimizer": type(opt).__name__,
                    "weight_decay": g["weight_decay"],
                    "params": [names[id(p)] for p in g["params"]],
                }
            )
    return out


@pytest.mark.parametrize("which", ["paper", "small"])
def test_param_groups_match_paper(which):
    if which == "paper":
        with torch.device("meta"):
            model = TipPFN(TipPFNConfig())
        shapes = {n: list(p.shape) for n, p in model.named_parameters()}
        assert shapes == META["paper_shapes"]
    else:
        model = TipPFN(TipPFNConfig(**META["small_config"]))
    expected = [
        {k: g[k] for k in ("optimizer", "weight_decay", "params")}
        for g in META[f"{which}_groups"]
    ]
    assert groups(model) == expected


def test_optimizer_settings_match_paper():
    model = TipPFN(TipPFNConfig(**META["small_config"]))
    muon, adamw = build_optimizers(model, OptimConfig())
    settings = {g["optimizer"]: g["settings"] for g in META["small_groups"]}
    for opt in (muon, adamw):
        for k, v in settings[type(opt).__name__].items():
            got = opt.defaults[k]
            if k == "adjust_lr_fn":  # None and "original" are the same rule
                got = None if got == "original" else got
            assert got == (tuple(v) if isinstance(v, list) else v), k


def test_lr_schedule_matches_paper():
    config = OptimConfig()
    got = [lr_scale(s, config) for s in META["lr_steps"]]
    np.testing.assert_allclose(got, F["lr_scale"], rtol=0, atol=1e-15)


def test_training_steps_match_paper():
    model = TipPFN(TipPFNConfig(**META["small_config"])).train()
    init = {k.removeprefix("init/"): F[k] for k in F.files if k.startswith("init/")}
    model.load_state_dict({k: torch.from_numpy(v) for k, v in init.items()})
    batch = {
        k.removeprefix("batch/"): torch.from_numpy(F[k])
        for k in F.files
        if k.startswith("batch/")
    }
    optim = OptimConfig(**META["short_schedule"])
    optimizers = build_optimizers(model, optim)
    schedulers = build_schedulers(optimizers, optim)
    config = TrainConfig(data="", out_dir="", precision="fp32")
    losses = [
        train_step(model, [batch], optimizers, schedulers, config) for _ in range(3)
    ]
    # Muon orthogonalises in bf16, so the updates differ by a few per cent across
    # CPUs and thread counts: compare their direction and size per tensor. The
    # parameter groups, settings and schedule are checked exactly above.
    np.testing.assert_allclose(losses[0], F["losses"][0], rtol=1e-6)
    np.testing.assert_allclose(losses, F["losses"], rtol=1e-4)
    for name, value in model.state_dict().items():
        got = (value.numpy() - init[name]).ravel().astype(np.float64)
        want = (F[f"final/{name}"] - init[name]).ravel().astype(np.float64)
        if not want.any():
            assert not got.any(), name
            continue
        cos = got @ want / (np.linalg.norm(got) * np.linalg.norm(want))
        ratio = np.linalg.norm(got) / np.linalg.norm(want)
        assert cos > 0.99 and abs(ratio - 1) < 0.05, (name, cos, ratio)
