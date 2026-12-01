"""Retrain the Bury et al. (PNAS 2021) CNN-LSTM ensemble on the TipPFN prior.

Reproduces the retraining reported in the paper's appendix, which trained Bury
et al.'s classifier on the training shards of TipPFN (``sde-tipping-v2-train``)
instead of the authors' library:

    uv run python scripts/bury_retrain.py build \\
        --shards 'data/sde-tipping-v2-train/*.npz' --out bury/sequences.npz
    uv run python scripts/bury_retrain.py train --sequences bury/sequences.npz \\
        --out-dir bury/checkpoints
    uv run python scripts/bury_retrain.py evaluate --checkpoints bury/checkpoints \\
        --run tac --data data/tac.npz --weights <weights> --out scores/tac.parquet

``build`` turns every episode into one univariate sequence of the observable ``x``
(critical episodes cut before the transition and labelled with the sample's
bifurcation type, the others labelled ``null``) and LOWESS-detrends it. ``train``
trains the 20-net ensemble and writes ``best_model_{k}_{type}_len256.keras``.
``evaluate`` runs ``scripts/evaluate.py --baselines bury`` with those checkpoints.
``--smoke`` makes ``build`` and ``train`` tiny (a few samples, one epoch, two nets).

The architecture and base hyperparameters are not copied here: they are read at
run time from upstream ``dl_train/DL_training.py`` at a pinned commit
(CC BY-NC-SA 4.0), whose hyperparameter block and model-construction block are
executed with ``ts_len = 256``. Deviations from upstream are listed in
``docs/reproduction.md``. Needs the ``baselines`` extra.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tippfn.baselines.bury import lowess_residuals
from tippfn.baselines.fetch import fetch
from tippfn.columns import EPISODE_ID, RDTC, TIME, TRAIN_COLUMNS
from tippfn.data import TrainingShard

ROOT = Path(__file__).resolve().parents[1]

UPSTREAM_COMMIT = "d56b5df879efbd557dad38aca1281cd00dc404c9"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/ThomasMBury/deep-early-warnings-pnas/"
    f"{UPSTREAM_COMMIT}/dl_train/DL_training.py"
)
UPSTREAM_SHA256 = "b89cc09d8c32ecd4b497d846076dbc11a3976dff7e2106aa83e46722ecfb285a"

CLASSES = ("fold", "hopf", "transcritical", "null")
TS_LEN = 256
MIN_LEN = 25
SPAN = 0.2
SIGNAL = "x"
# Ensemble member k (1-based) has model type MODEL_TYPES[(k - 1) % 2]: 1 pads both
# sides, 2 pads the left only. Random zero-padding as a fraction of the visible
# signal length (upstream: 225/225 and 450/0 steps of 500).
MODEL_TYPES = (1, 2)
PAD_FRACTIONS = {1: (0.45, 0.45), 2: (0.90, 0.0)}
# Settings of the retraining reported in the paper's appendix; upstream trains
# 1500 epochs at batch 1000.
EPOCHS = 300
BATCH_SIZE = 8192
WARMUP_EPOCHS = 5
N_NETS = 20
VAL_FRAC = TEST_FRAC = 0.15
SPLIT_SEED = 0


# --- upstream architecture ------------------------------------------------------------


def upstream_source() -> str:
    """``DL_training.py`` at the pinned commit (downloaded once, SHA-256 checked)."""
    path = fetch(UPSTREAM_URL, UPSTREAM_SHA256, "bury/DL_training.py")
    return path.read_text()


def upstream_blocks(source: str) -> tuple[str, str]:
    """The hyperparameter block and the model-construction block of
    ``DL_training.py``: the constant assignments from ``CNN_layers = ...`` up to
    ``model = Sequential()``, and the statements from there up to
    ``model_name = ...``."""
    body = ast.parse(source).body

    def first(name: str) -> int:
        return next(
            i
            for i, s in enumerate(body)
            if isinstance(s, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in s.targets)
        )

    start, model, end = first("CNN_layers"), first("model"), first("model_name")
    hyper = body[start:model]
    if not start < model < end or not all(
        isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant) for s in hyper
    ):
        raise ValueError("unexpected layout of DL_training.py")
    return (
        ast.unparse(ast.Module(hyper, type_ignores=[])),
        ast.unparse(ast.Module(body[model:end], type_ignores=[])),
    )


def upstream_hyperparameters(source: str) -> dict:
    hyper, _ = upstream_blocks(source)
    namespace: dict = {}
    exec(hyper, {"__builtins__": {}}, namespace)  # noqa: S102 - constants only
    return namespace


def upstream_model(source: str, ts_len: int = TS_LEN):
    """Uncompiled upstream CNN-LSTM for inputs ``[n, ts_len, 1]``."""
    import warnings

    from tensorflow.keras.layers import LSTM, Conv1D, Dense, Dropout, MaxPooling1D
    from tensorflow.keras.models import Sequential

    _, block = upstream_blocks(source)
    namespace = {
        **upstream_hyperparameters(source),
        "ts_len": ts_len,
        "Sequential": Sequential,
        "Conv1D": Conv1D,
        "Dropout": Dropout,
        "MaxPooling1D": MaxPooling1D,
        "LSTM": LSTM,
        "Dense": Dense,
    }
    with warnings.catch_warnings():  # Keras 3 warns about ``input_shape``
        warnings.simplefilter("ignore", UserWarning)
        exec(block, namespace)  # noqa: S102 - pinned, checksummed upstream file
    return namespace["model"]


# --- sequences ------------------------------------------------------------------------


def sample_sequences(
    values: np.ndarray, bifurcation_type: str, min_len: int = MIN_LEN
) -> list[tuple[np.ndarray, np.ndarray, int, bool]]:
    """``(signal, time, label, critical)`` per usable episode of one sample.

    An episode is critical if its RDTC reaches 0; it is cut before the first such
    row and labelled with the sample's bifurcation type. Other episodes are
    ``null`` and kept whole. Episodes are cut at the first non-finite signal value;
    those with fewer than ``min_len`` rows are dropped, and shorter cuts are
    extended to ``min_len`` rows.
    """
    cols = {name: i for i, name in enumerate(TRAIN_COLUMNS)}
    episode = values[:, cols[EPISODE_ID]].astype(np.int64)
    out = []
    for ep in dict.fromkeys(episode.tolist()):
        rows = values[episode == ep].astype(np.float64)
        x, t, rdtc = rows[:, cols[SIGNAL]], rows[:, cols[TIME]], rows[:, cols[RDTC]]
        bad = np.flatnonzero(~np.isfinite(x))
        finite = int(bad[0]) if bad.size else x.size
        if finite < min_len:
            continue
        hits = np.flatnonzero(np.nan_to_num(rdtc, nan=np.inf) <= 0.0)
        critical = bool(hits.size)
        cut = min(int(hits[0]), finite) if critical else finite
        cut = max(min_len, cut)
        label = CLASSES.index(bifurcation_type if critical else "null")
        out.append((x[:cut], t[:cut], label, critical))
    return out


def shard_sequences(
    path: str, ts_len: int = TS_LEN, span: float = SPAN, limit: int | None = None
) -> dict[str, np.ndarray]:
    """LOWESS residuals of all sequences of one shard, right-aligned in
    ``[n, ts_len]`` zero buffers, with their lengths, labels and sample ids."""
    shard = TrainingShard.load(path)
    n = len(shard) if limit is None else min(limit, len(shard))
    resid, length, label, critical, sample_id = [], [], [], [], []
    for i in range(n):
        for x, t, y, c in sample_sequences(
            shard.values[i], str(shard.bifurcation_type[i])
        ):
            r = lowess_residuals(x, t, span)[-ts_len:].astype(np.float32)
            buf = np.zeros(ts_len, np.float32)
            buf[ts_len - r.size :] = r
            resid.append(buf)
            length.append(r.size)
            label.append(y)
            critical.append(c)
            sample_id.append(int(shard.sample_id[i]))
    return {
        "resid": np.asarray(resid, np.float32).reshape(-1, ts_len),
        "length": np.asarray(length, np.int64),
        "label": np.asarray(label, np.int64),
        "critical": np.asarray(critical, bool),
        "sample_id": np.asarray(sample_id, np.int64),
    }


def build(
    paths: list[str], out: Path, sample_limit: int | None = None, jobs: int = 1
) -> dict[str, np.ndarray]:
    """Sequences of the shards ``paths`` (in sorted order) to ``out`` (``.npz``).

    ``sample_limit`` keeps only the first samples of the first shards.
    """
    paths = sorted(paths)
    limits: list[int | None] = [None] * len(paths)
    if sample_limit is not None:
        limits, left = [], sample_limit
        for p in paths:
            with np.load(p) as f:
                n = min(left, len(f["sample_id"]))
            limits.append(n)
            left -= n
        keep = [i for i, n in enumerate(limits) if n]
        paths, limits = [paths[i] for i in keep], [limits[i] for i in keep]
    args = (paths, [TS_LEN] * len(paths), [SPAN] * len(paths), limits)
    if jobs == 1:
        parts = list(map(shard_sequences, *args))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            parts = list(pool.map(shard_sequences, *args))
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, classes=np.array(CLASSES), **data)
    counts = np.bincount(data["label"], minlength=len(CLASSES))
    print(
        f"{len(data['label'])} sequences:",
        dict(zip(CLASSES, counts.tolist(), strict=True)),
    )
    return data


# --- training -------------------------------------------------------------------------


def split_by_sample(
    sample_id: np.ndarray,
    val_frac: float = VAL_FRAC,
    test_frac: float = TEST_FRAC,
    seed: int = SPLIT_SEED,
) -> dict[str, np.ndarray]:
    """Train / validation / test indices of the sequences, split by sample so that
    the episodes of one sample stay together."""
    ids = sorted({str(s) for s in sample_id.tolist()})
    np.random.default_rng(seed).shuffle(ids)
    n = len(ids)
    n_test = max(1, round(test_frac * n)) if test_frac > 0 else 0
    n_val = max(1, round(val_frac * n)) if val_frac > 0 else 0
    n_val = min(n_val, max(0, n - n_test - 1))
    test, val = set(ids[:n_test]), set(ids[n_test : n_test + n_val])
    key = np.array([str(s) for s in sample_id.tolist()])
    is_test = np.isin(key, list(test))
    is_val = np.isin(key, list(val))
    return {
        "train": np.flatnonzero(~is_test & ~is_val),
        "validation": np.flatnonzero(is_val),
        "test": np.flatnonzero(is_test),
    }


def normalize(buf: np.ndarray) -> np.ndarray:
    """Divide by the mean absolute value of the non-zero entries (upstream)."""
    nonzero = buf != 0.0
    scale = float(np.abs(buf[nonzero]).mean()) if nonzero.any() else 0.0
    if np.isfinite(scale) and scale > 0:
        buf[nonzero] = buf[nonzero] / scale
    return buf.astype(np.float32)


def augment(
    resid: np.ndarray, length: int, model_type: int, rng: np.random.Generator
) -> np.ndarray:
    """Upstream random zero-padding of a right-aligned residual, then normalisation.

    Up to ``PAD_FRACTIONS`` of the visible signal is zeroed on the left (and, for
    model type 1, on the right), always leaving one non-zero point.
    """
    buf = resid.astype(np.float64)
    ts_len, start = buf.size, buf.size - length
    frac_left, frac_right = PAD_FRACTIONS[model_type]
    left = int(min(length - 1, int(frac_left * length)) * rng.uniform(0.0, 1.0))
    buf[start : start + left] = 0.0
    right_max = min(length - 1, int(frac_right * length))
    right = min(int(right_max * rng.uniform(0.0, 1.0)), max(0, length - left - 1))
    if right > 0:
        buf[ts_len - right :] = 0.0
    return normalize(buf)


def augmented(data, idx: np.ndarray, model_type: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = [augment(data["resid"][i], data["length"][i], model_type, rng) for i in idx]
    return np.asarray(x, np.float32).reshape(len(idx), -1, 1)


def unaugmented(data, idx: np.ndarray) -> np.ndarray:
    x = [normalize(data["resid"][i].astype(np.float64)) for i in idx]
    return np.asarray(x, np.float32).reshape(len(idx), -1, 1)


def train(
    sequences: Path,
    out_dir: Path,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    warmup_epochs: int = WARMUP_EPOCHS,
    n_nets: int = N_NETS,
    nets: list[int] | None = None,
    verbose: int = 2,
) -> dict:
    """Train the ensemble members ``nets`` (default ``1..n_nets``), keeping each
    one's best-validation-accuracy weights, and write ``train_summary.json``."""
    import keras

    source = upstream_source()
    hp = upstream_hyperparameters(source)
    lr = hp["learning_rate_param"] * batch_size / hp["batch_param"]
    with np.load(sequences) as f:
        data = {k: f[k] for k in ("resid", "length", "label", "sample_id")}
    ts_len = data["resid"].shape[1]
    split = split_by_sample(data["sample_id"])
    tr, va, te = split["train"], split["validation"], split["test"]
    out_dir.mkdir(parents=True, exist_ok=True)

    models, per_net = [], []
    for k in nets or range(1, n_nets + 1):
        model_type = MODEL_TYPES[(k - 1) % len(MODEL_TYPES)]
        seed = 1000 * model_type + k
        keras.utils.set_random_seed(seed)
        x_tr = augmented(data, tr, model_type, seed)
        x_va = augmented(data, va, model_type, seed + 1)
        model = upstream_model(source, ts_len)
        model.compile(
            loss="sparse_categorical_crossentropy",
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            metrics=["accuracy"],
        )
        path = out_dir / f"best_model_{k}_{model_type}_len{ts_len}.keras"
        callbacks = [
            keras.callbacks.LearningRateScheduler(
                lambda epoch, _: lr * min(1.0, (epoch + 1) / max(1, warmup_epochs))
            )
        ]
        fit = {}
        if len(va):
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    str(path), monitor="val_accuracy", save_best_only=True, mode="max"
                )
            )
            fit["validation_data"] = (x_va, data["label"][va])
        history = model.fit(
            x_tr,
            data["label"][tr],
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
            **fit,
        )
        if not path.exists():
            model.save(path)
        models.append(keras.models.load_model(path, compile=False))
        val_acc = history.history.get("val_accuracy", [float("nan")])
        per_net.append(
            {"net": k, "model_type": model_type, "best_val_accuracy": max(val_acc)}
        )
        print(f"net {k} (type {model_type}): best val accuracy {max(val_acc):.4f}")

    test_accuracy = float("nan")
    if len(te):
        x_te = unaugmented(data, te)
        probs = np.mean([np.asarray(m(x_te, training=False)) for m in models], axis=0)
        test_accuracy = float((probs.argmax(axis=1) == data["label"][te]).mean())
    summary = {
        "upstream_commit": UPSTREAM_COMMIT,
        "ts_len": ts_len,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "warmup_epochs": warmup_epochs,
        "split_counts": {k: len(v) for k, v in split.items()},
        "nets": per_net,
        "ensemble_test_accuracy": test_accuracy,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# --- command line ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="training sequences from the shards")
    p.add_argument("--shards", required=True, help="glob of the training shards")
    p.add_argument("--out", type=Path, required=True, help="sequence file (.npz)")
    p.add_argument("--sample-limit", type=int, help="use only the first samples")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--smoke", action="store_true", help="first 8 samples, one job")

    p = sub.add_parser("train", help="train the ensemble")
    p.add_argument("--sequences", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    p.add_argument("--nets", type=int, nargs="*", help="subset of nets 1..20")
    p.add_argument("--verbose", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="nets 1 and 2, one epoch")

    p = sub.add_parser(
        "evaluate",
        help="scripts/evaluate.py --baselines bury with the retrained checkpoints; "
        "other arguments (--run, --data, --weights, --out, ...) are passed on",
    )
    p.add_argument("--checkpoints", type=Path, required=True)

    args, rest = parser.parse_known_args(argv)
    if rest and args.command != "evaluate":
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "build":
        limit, jobs = args.sample_limit, args.jobs
        if args.smoke:
            limit, jobs = limit or 8, 1
        build(glob.glob(args.shards), args.out, limit, jobs)
    elif args.command == "train":
        epochs, batch, nets = args.epochs, args.batch_size, args.nets
        if args.smoke:
            epochs, batch, nets = 1, 32, nets or [1, 2]
        train(
            args.sequences,
            args.out_dir,
            epochs,
            batch,
            args.warmup_epochs,
            nets=nets,
            verbose=args.verbose,
        )
    else:
        cmd = [sys.executable, str(ROOT / "scripts/evaluate.py"), *rest]
        cmd += ["--baselines", "bury", "--bury-checkpoints", str(args.checkpoints)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
