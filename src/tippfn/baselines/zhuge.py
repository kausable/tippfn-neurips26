"""Zhuge et al. (2025): CNN-LSTM regression of the critical control value.

The 10 checkpoints of Zhuge et al., *Deep learning for predicting the occurrence of
tipping points* (``dl_occurrence_tipping``). The network sees 500 steps of the
LOWESS-detrended signal (span 0.2, divided by its mean absolute value) next to the
control parameter rescaled to run from 0 to 1 over the input, and predicts where on
that scale the transition happens. The score is ``signed_tip_margin = 1 - prediction``
(0 if the control does not change), averaged over the ensemble.

As in the paper, the control input is the RDTC column (an affine function of the
bifurcation parameter within an episode, which the rescaling cancels). The paper
disabled Zhuge on TAC, *Daphnia* and SWEC: their non-critical episodes have constant
RDTC, so the score is 0 for them by construction. See ``docs/reproduction.md``.

Needs the ``baselines`` extra (TensorFlow, Keras, statsmodels).
"""

from __future__ import annotations

import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from tippfn.baselines import Series, fit_length
from tippfn.baselines.bury import lowess_residuals
from tippfn.baselines.fetch import fetch

COMMIT = "70e48e6b30573909639caab40d01b24eeffc8c64"
URL = (
    f"https://raw.githubusercontent.com/zhugchzo/dl_occurrence_tipping/{COMMIT}"
    "/dl_model/best_model_{}.keras"
)
CHECKPOINTS = (
    "c1925917c7330a01eb612b47a281e1c071a9e766493fd2de0198112d9921bb09",
    "a4cce20c485c33055f5d5cd204155950b9ab431f9074565363eeed855059c46f",
    "448e363d3a9ffd2afcf5b57b003b30d6d15d1a8f87eacc17a31e4f2139ca746b",
    "2186b6cf4ac99ccaa15f560e2c7106c15ccf1d1249f074406264c52bfd9f4b44",
    "05dd0c3722b9eaf22f7f75b9973e28b0de25bea1bacd6e70605cccb0f549d75d",
    "182b71e950c7a25ea167565449cd6b00d27acf14e2c5cc8394948a2f13e6853d",
    "3fce7b9663dbf22ccfc4c0b4de5dbde52a2241e2443c5c700acfec07961b93a8",
    "cceed999aee889584dce3de63172734a51c8cfac824fda439d1be770aadeac93",
    "12ce03119237a645db819c3dd1f52aa981235214c607e1ca8d66fb8ef865d234",
    "cbda04f252ea9217b1895512df3cc66e0fe5237a976a1fe761bba49f6de34050",
)
LENGTH = 500


def build_model():
    """The architecture of Zhuge et al. (weights are loaded into it)."""
    from tensorflow import keras

    layers = keras.layers
    return keras.Sequential(
        [
            layers.Input(shape=(LENGTH, 2, 1)),
            layers.Conv2D(60, (10, 2), padding="same", activation="relu"),
            layers.Dropout(0.1),
            layers.MaxPooling2D(pool_size=(4, 1)),
            layers.Reshape((-1, 60)),
            layers.LSTM(40, activation="tanh", return_sequences=True),
            layers.Dropout(0.1),
            layers.LSTM(60, activation="tanh"),
            layers.Dropout(0.1),
            layers.Dense(1, activation="linear"),
        ]
    )


def load_model(path: Path):
    model = build_model()
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / "model.weights.h5"
        with zipfile.ZipFile(path) as zf:
            weights.write_bytes(zf.read("model.weights.h5"))
        model.load_weights(weights)
    return model


class Zhuge:
    """Zhuge et al. ensemble; call it on a list of :class:`Series`."""

    def __init__(self, modes: Sequence[str] = ("resample",), span: float = 0.2):
        self.modes = tuple(modes)
        self.span = span
        self.models = [
            load_model(fetch(URL.format(k + 1), sha, f"zhuge/best_model_{k + 1}.keras"))
            for k, sha in enumerate(CHECKPOINTS)
        ]

    def prepare(
        self, signal: np.ndarray, time: np.ndarray, control: np.ndarray, mode: str
    ) -> tuple[np.ndarray, float]:
        """Model input ``[500, 2]`` and the control change over the input."""
        finite = np.isfinite(signal) & np.isfinite(time) & np.isfinite(control)
        signal, time, control = (a[finite][-LENGTH:] for a in (signal, time, control))
        start, delta = float(control[0]), float(control[-1] - control[0])
        signal, time = fit_length(signal, LENGTH, mode, time)
        control, _ = fit_length(
            control, LENGTH, "resample" if mode == "resample" else "edge"
        )
        x = np.column_stack(
            [lowess_residuals(signal, time, self.span).astype(np.float32), control]
        ).astype(np.float32)
        scale = float(np.abs(x[:, 0]).mean())
        x[:, 0] = x[:, 0] / scale if np.isfinite(scale) and scale > 0 else 0.0
        x[:, 1] = (x[:, 1] - start) / delta if np.isfinite(delta) and delta else 0.0
        return x, delta

    def __call__(self, inputs: Sequence[Series]) -> list[dict[str, float]]:
        """``{"zhuge:rdtc:<mode>:<scope>:signed_tip_margin": score}`` per input."""
        keys, rows, deltas = [], [], []
        for i, x in enumerate(inputs):
            for scope, sel in x.scopes().items():
                observed = np.isfinite(x.signal[sel]) & np.isfinite(x.rdtc[sel])
                if (observed & np.isfinite(x.time[sel])).any():
                    for mode in self.modes:
                        row, delta = self.prepare(
                            x.signal[sel], x.time[sel], x.rdtc[sel], mode
                        )
                        keys.append((i, f"zhuge:rdtc:{mode}:{scope}:signed_tip_margin"))
                        rows.append(row)
                        deltas.append(delta)
        out: list[dict[str, float]] = [{} for _ in inputs]
        if rows:
            batch = np.stack(rows)[..., None]
            pred = np.mean(
                [
                    np.asarray(m(batch, training=False), np.float64).reshape(-1)
                    for m in self.models
                ],
                axis=0,
            )
            for (i, key), p, delta in zip(keys, pred, deltas, strict=True):
                out[i][key] = 1.0 - p if delta else 0.0
        return out
