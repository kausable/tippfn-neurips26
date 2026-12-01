from pathlib import Path

import pytest
import yaml

from tippfn.model import TipPFN, TipPFNConfig
from tippfn.train import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / "configs/eval_table1.yaml").read_text())["models"]


@pytest.mark.parametrize("name", MODELS)
def test_scaling_config_builds_documented_model(name):
    entry = MODELS[name]
    config = TrainConfig.from_yaml(ROOT / entry["train_config"])
    model = TipPFN(TipPFNConfig(**config.model))
    assert model.config.d_model == int(name.removeprefix("d"))
    assert sum(p.numel() for p in model.parameters()) == entry["parameters"]
