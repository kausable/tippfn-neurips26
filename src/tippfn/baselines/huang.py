"""Huang et al. (2024): CNN classifier of rate-induced tipping.

The network of Huang et al., *Deep learning for predicting rate-induced tipping*,
Nature Machine Intelligence 6 (2024), on series of 680 steps, re-implemented in
PyTorch from the authors' code (Zenodo record 13939234, Yu Huang), licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Upstream releases the code and training data but no trained weights; the paper
used a checkpoint trained with the upstream code and data (class 0 = rate-induced
tipping, class 1 = null). Its location is given by ``$TIPPFN_HUANG_CHECKPOINT``
(a local path or a URL); it is checked against :data:`CHECKSUM`.

Each scope is brought to 680 steps (``resample`` in the paper; series that are
long enough are cut to their last 680 steps and named ``crop_last``) without
detrending or scaling, and the score is ``prob_tip``, the softmax probability of
class 0.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tippfn.baselines import Series
from tippfn.baselines.fetch import fetch, sha256

CHECKSUM = "321a327138d2003acc128ed3bb08af184f4f278f3414bf909f4be612363c7768"


def build_model(length: int = 680, filters: int = 128, dropout: float = 0.4):
    layers = nn.Sequential(
        nn.Conv2d(1, filters, kernel_size=(3, 1), padding=1),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=(3, 1), stride=1),
        nn.Conv2d(filters, filters, kernel_size=(3, 1), padding=1),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=(3, 1), stride=1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear((length - 4) * filters * 5, 2),
    )
    return nn.Sequential(OrderedDict(layers=layers))


def checkpoint_path() -> Path:
    source = os.environ.get("TIPPFN_HUANG_CHECKPOINT")
    if not source:
        raise FileNotFoundError(
            "Set TIPPFN_HUANG_CHECKPOINT to the Huang et al. checkpoint (path or URL)"
        )
    if "://" in source:
        return fetch(source, CHECKSUM, "huang/best_model.pt")
    path = Path(source).expanduser()
    if sha256(path) != CHECKSUM:
        raise ValueError(f"{path}: SHA-256 does not match {CHECKSUM}")
    return path


def prepare(signal: np.ndarray, length: int, mode: str) -> tuple[np.ndarray, str]:
    """Model input ``[length]`` (float32) and the name of its preprocessing."""
    values = np.asarray(signal, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size >= length:
        return values[-length:], "crop_last"
    if mode == "resample":
        old = np.linspace(0.0, 1.0, values.size, dtype=np.float32)
        new = np.linspace(0.0, 1.0, length, dtype=np.float32)
        return np.interp(new, old, values).astype(np.float32), mode
    return np.pad(values, (length - values.size, 0)), mode


class Huang:
    """Huang et al. classifier; call it on a list of :class:`Series`."""

    def __init__(self, modes: Sequence[str] = ("resample",), device: str = "cpu"):
        ckpt = torch.load(checkpoint_path(), map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        self.length = int(cfg["input_len"])
        self.model = build_model(
            self.length, int(cfg["filters"]), float(cfg["dropout"])
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(device).eval()
        self.modes = tuple(modes)
        self.device = device

    def __call__(self, inputs: Sequence[Series]) -> list[dict[str, float]]:
        """``{"huang:<mode>:<scope>:prob_tip": p}`` per input."""
        keys, rows = [], []
        for i, x in enumerate(inputs):
            for scope, sel in x.scopes().items():
                if not np.isfinite(x.signal[sel]).any():
                    continue
                done = set()
                for mode in self.modes:
                    row, name = prepare(x.signal[sel], self.length, mode)
                    if name not in done:
                        done.add(name)
                        keys.append((i, f"huang:{name}:{scope}:prob_tip"))
                        rows.append(row)
        out: list[dict[str, float]] = [{} for _ in inputs]
        if rows:
            batch = torch.from_numpy(np.stack(rows)[:, None, :, None])
            with torch.no_grad():
                probs = torch.cat(
                    [
                        torch.softmax(self.model(b.to(self.device)), dim=1)[:, 0].cpu()
                        for b in batch.split(256)
                    ]
                ).numpy()
            for (i, key), p in zip(keys, probs, strict=True):
                out[i][key] = float(p)
        return out
