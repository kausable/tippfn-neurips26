"""Load released TipPFN weights (``model.safetensors`` + ``config.json``)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from tippfn.model import TipPFN, TipPFNConfig

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"


def download(
    repo_id: str, revision: str | None = None, cache_dir: str | Path | None = None
) -> Path:
    """Fetch the weights and config from the Hugging Face Hub; returns the folder."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=[WEIGHTS_FILE, CONFIG_FILE],
    )
    return Path(path)


def load_config(path: str | Path) -> TipPFNConfig:
    """Read the ``model`` section of ``<path>/config.json``."""
    config = json.loads((Path(path) / CONFIG_FILE).read_text())
    return TipPFNConfig(**config["model"])


def load_model(path: str | Path, device: str | torch.device = "cpu") -> TipPFN:
    """Build the model from a local weights folder and load it strictly.

    Returns the model in eval mode.
    """
    path = Path(path)
    model = TipPFN(load_config(path))
    state_dict = load_file(path / WEIGHTS_FILE, device=str(device))
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def from_pretrained(
    source: str | Path,
    revision: str | None = None,
    device: str | torch.device = "cpu",
) -> TipPFN:
    """Load from a local folder, or from a Hugging Face repo id if no such folder."""
    path = Path(source)
    if not path.is_dir():
        path = download(str(source), revision=revision)
    return load_model(path, device=device)


def save_model(model: TipPFN, path: str | Path, **extra: object) -> None:
    """Write ``model.safetensors`` and ``config.json``; ``extra`` adds JSON sections."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, path / WEIGHTS_FILE)
    config = {"model": asdict(model.config), **extra}
    (path / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n")
