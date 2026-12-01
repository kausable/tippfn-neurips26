"""Bury et al. (2021): CNN-LSTM classifier of the bifurcation type ahead.

The classifiers of Bury et al., *Deep learning for early warning signals of tipping
points*, PNAS 118 (2021), trained on series of 500 steps, as redistributed by
``ewstools``. Like the paper, the score uses 6 of the 20 checkpoints (the first six
in file-name order), averages their class probabilities and reports
``prob_tip = 1 - P(null)``. Each scope is brought to 500 steps (``resample`` in the
paper), LOWESS-detrended (span 0.2) and divided by its mean absolute value.

``checkpoints`` swaps in a folder of retrained classifiers
(``best_model_{k}_{type}_len{L}.keras``, see ``scripts/bury_retrain.py``): all of
them are used, and the inputs are brought to their length ``L``.

Needs the ``baselines`` extra (TensorFlow, Keras, statsmodels).
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from tippfn.baselines import Series, fit_length
from tippfn.baselines.fetch import fetch

EWSTOOLS_COMMIT = "67d83c2b154845c74c4392904e99e9508e9e9427"
URL = (
    "https://raw.githubusercontent.com/ThomasMBury/ewstools/"
    f"{EWSTOOLS_COMMIT}/saved_classifiers/bury_pnas_21/len500/best_model_{{}}_len500.keras"
)
CHECKPOINTS = {
    "10_1": "b9df47e7673f68062469d04649e55f1e70a28c64b0361b3bfe07a9338d24e85c",
    "10_2": "98b1cf64bbdd91910911a0bdd26d4263b4ee8aa8a78aa9383ac14c8f76556a75",
    "1_1": "c50f52d03da24c98fa9d26067c61275e0430591cd9e6deaa7b18bd48a42229c8",
    "1_2": "5b973cb3734dce5af443ce3c322658edfa0a7ae359097123e40859ab1f6b050f",
    "2_1": "ecee2b6f29d8c288b0ba9b959df9ec486f0637d7744dbe3bb977474c2881a589",
    "2_2": "5c07535a61c0f7bb695a869a355c4672b8e7bb45a5677d824ae326d69f9c8f56",
}
CLASSES = ("prob_fold", "prob_hopf", "prob_transcritical", "prob_null")
LENGTH = 500


def load_keras(path: Path):
    """Load a ``.keras`` file saved with Keras 2 into Keras 3 (drops config keys
    Keras 3 rejects and the explicit input layer)."""
    from tensorflow import keras

    with zipfile.ZipFile(path) as zf:
        config = json.loads(zf.read("config.json"))
        metadata = json.loads(zf.read("metadata.json"))
        members = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    removed = {"batch_input_shape", "time_major", "implementation", "shared_object_id"}

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if k not in removed}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj

    layers = config["config"]["layers"]
    config["config"]["layers"] = [
        clean(layer) for layer in layers if layer["class_name"] != "InputLayer"
    ]
    members["config.json"] = json.dumps(config).encode()
    members["metadata.json"] = json.dumps({**metadata, "keras_version": "3.0.0"})
    with tempfile.TemporaryDirectory() as tmp:
        patched = Path(tmp) / path.name
        with zipfile.ZipFile(patched, "w") as zf:
            for name, data in members.items():
                zf.writestr(name, data)
        return keras.models.load_model(patched, compile=False)


def lowess_residuals(signal: np.ndarray, time: np.ndarray, span: float) -> np.ndarray:
    from statsmodels.nonparametric.smoothers_lowess import lowess

    return signal - lowess(signal, time, frac=span, return_sorted=False)


class Bury:
    """Bury et al. ensemble; call it on a list of :class:`Series`."""

    def __init__(
        self,
        modes: Sequence[str] = ("resample",),
        span: float = 0.2,
        checkpoints: str | Path | None = None,
    ):
        self.modes = tuple(modes)
        self.span = span
        if checkpoints is None:
            self.length = LENGTH
            self.models = [
                load_keras(
                    fetch(URL.format(k), sha, f"bury/best_model_{k}_len500.keras")
                )
                for k, sha in CHECKPOINTS.items()
            ]
            return
        from tensorflow import keras

        paths = sorted(Path(checkpoints).glob("best_model_*_len*.keras"))
        lengths = {int(p.stem.rsplit("_len", 1)[1]) for p in paths}
        if len(lengths) != 1:
            raise ValueError(f"{checkpoints}: need checkpoints of one length")
        (self.length,) = lengths
        self.models = [keras.models.load_model(p, compile=False) for p in paths]

    def prepare(self, signal: np.ndarray, time: np.ndarray, mode: str) -> np.ndarray:
        finite = np.isfinite(signal) & np.isfinite(time)
        if not finite.any():
            return np.zeros(self.length, np.float32)
        signal, time = fit_length(signal[finite], self.length, mode, time[finite])
        signal = lowess_residuals(signal, time, self.span)
        scale = float(np.mean(np.abs(signal)))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        return (signal / scale).astype(np.float32)

    def probabilities(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Ensemble-mean class probabilities of inputs ``[n, length]``."""
        probs = []
        for model in self.models:
            p = np.clip(
                np.asarray(model(x[..., None], training=False), np.float64), 0, 1
            )
            probs.append(p / p.sum(axis=1, keepdims=True))
        mean = np.mean(probs, axis=0)
        out = {name: mean[:, k] for k, name in enumerate(CLASSES)}
        out["prob_tip"] = np.mean([1.0 - p[:, 3] for p in probs], axis=0)
        return out

    def __call__(self, inputs: Sequence[Series]) -> list[dict[str, float]]:
        """``{"bury:<mode>:<scope>:<class>": p}`` per input."""
        keys, rows = [], []
        for i, x in enumerate(inputs):
            for scope, sel in x.scopes().items():
                if x.signal[sel].size:
                    for mode in self.modes:
                        keys.append((i, f"bury:{mode}:{scope}:"))
                        rows.append(self.prepare(x.signal[sel], x.time[sel], mode))
        out: list[dict[str, float]] = [{} for _ in inputs]
        if rows:
            probs = self.probabilities(np.stack(rows))
            for j, (i, prefix) in enumerate(keys):
                out[i].update({prefix + k: float(v[j]) for k, v in probs.items()})
        return out
