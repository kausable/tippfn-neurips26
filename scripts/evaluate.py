"""Evaluate TipPFN (and optionally the baselines) on an evaluation set.

Runs one Table 1 run of ``configs/eval_table1.yaml`` end to end: builds the
evaluation items of every setting, predicts them with the released weights,
writes one row of scores per item to a parquet file and prints the run's
Table 1 cells (TipPFN columns, see ``scripts/make_table1.py``).

    uv run python scripts/evaluate.py --run tac --data tac.npz \\
        --weights path/to/weights --out scores/tac.parquet

The score files of several runs combine into Table 1 with
``make_table1.py --scores tac=scores/tac.parquet swec:20=scores/swec-0c.parquet
...``. ``--baselines`` adds baseline scores (see ``docs/reproduction.md``).

On GPU, TipPFN runs under fp16 autocast by default, as in the paper
(``--precision``). The scores of each finished setting go to
``<out>.parts/``; a rerun with the same arguments skips those settings, so an
interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tippfn.baselines import series
from tippfn.baselines.fetch import sha256
from tippfn.data import EvalSet, download
from tippfn.evaluation.scoring import query_scores
from tippfn.evaluation.windowing import PROTOCOLS, EvalItem, unit_items
from tippfn.inference import predict_items
from tippfn.weights import from_pretrained

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_table1  # noqa: E402

BASELINES = ("ews", "bury", "zhuge", "huang", "tabpfn")
PRECISION = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


def settings(run: dict) -> list[dict]:
    """Settings of a run, in score-file order (lead times innermost)."""
    axes = run["axes"]
    deltas = PROTOCOLS[run["protocol"]].deltas
    return [
        {**dict(zip(axes, values, strict=True)), "delta": d}
        for values in itertools.product(*axes.values())
        for d in deltas
    ]


def shard_order(items: list[EvalItem], shards: int) -> list[EvalItem]:
    """The paper's row order: items dealt round-robin to shards, shard by shard."""
    return [it for k in range(shards) for it in items[k::shards]]


def kept_items(n: int, shards: int, fraction: float, seed: int = 42) -> list[int]:
    """Positions (in shard order) of the items TabPFN scored in the paper's
    synthetic runs: in each shard, ``round(fraction * size)`` items drawn with
    ``numpy.random.default_rng(seed)``."""
    keep, start = [], 0
    for k in range(shards):
        size = len(range(k, n, shards))
        count = max(1, round(fraction * size)) if size else 0
        drawn = np.random.default_rng(seed).choice(size, count, replace=False)
        keep += [start + int(i) for i in np.sort(drawn)]
        start += size
    return keep


def baseline_scorers(
    names: list[str], device: str, bury_checkpoints: Path | None = None
) -> dict:
    """Per baseline, a function ``(es, items, setting, synthetic) -> [scores per
    item]`` (``synthetic``: the items come from a synthetic set).

    On synthetic sets, EWS, Bury et al. and Huang et al. score the zero-filled query
    window as in the paper (``series(..., synthetic=True)``); the paper's Zhuge et
    al. scores used the observed episode history on every set.
    """

    def early_warning(model, history=False):
        return lambda es, items, s, synthetic: model(
            [
                series(es, it, s["window_size"], synthetic=synthetic and not history)
                for it in items
            ]
        )

    if "tabpfn" in names:
        # TabPFN pulls in triton; TensorFlow and triton both bundle LLVM, and
        # importing triton after TensorFlow aborts the process ("LLVM ERROR:
        # inconsistency in registered CommandLine options").
        import tabpfn  # noqa: F401
    out = {}
    for name in names:
        if name == "ews":
            from tippfn.baselines.ews import ews_scores

            out[name] = lambda es, items, s, synthetic: [
                ews_scores(series(es, it, s["window_size"], synthetic=synthetic))
                for it in items
            ]
        elif name == "bury":
            from tippfn.baselines.bury import Bury

            out[name] = early_warning(Bury(checkpoints=bury_checkpoints))
        elif name == "zhuge":
            from tippfn.baselines.zhuge import Zhuge

            out[name] = early_warning(Zhuge(), history=True)
        elif name == "huang":
            from tippfn.baselines.huang import Huang

            out[name] = early_warning(Huang(device=device))
        elif name == "tabpfn":
            from tippfn.baselines.tabpfn import LEVELS, TabPFN

            model = TabPFN(device=device)

            def tabpfn(es, items, s, synthetic, model=model, levels=LEVELS):
                scores = []
                for it in items:
                    q = model(it.item, it.sample, it.episode_id, s["delta"])
                    scores.append(
                        {}
                        if q is None
                        else query_scores(
                            q,
                            it.item["valid_mask"].numpy(),
                            it.item["is_context_row"].numpy(),
                            s["window_size"],
                            prefix="tabpfn",
                            levels=levels,
                        )
                    )
                return scores

            out[name] = tabpfn
    return out


def resolve_weights(config: dict, weights: str) -> str:
    """Weights of a model of the config's ``models`` section, else ``weights``
    itself (folder or Hub repo); configs without ``models`` are fine."""
    return (config.get("models") or {}).get(weights, {}).get("weights", weights)


def run_config(config: dict, run: str) -> dict:
    """The grid of ``run``; a synthetic set of ``configs/eval_sets.yaml`` uses the
    config's ``synthetic`` grid unless the config lists the set itself."""
    if run not in config and run in make_table1.SETS["synthetic"]:
        return config["synthetic"]
    return config[run]


def eval_set_path(data: str) -> Path:
    """``data`` as a local path, or the name of a released set
    (``configs/eval_sets.yaml``), fetched from the Hugging Face Hub and checked
    against the SHA-256 listed there.

    Raises:
        ValueError: If a downloaded set does not have the listed SHA-256.
    """
    sets = make_table1.SETS
    if Path(data).exists() or data not in sets["synthetic"] + sets["real"]:
        return Path(data)
    folder = download(sets["hub_repo"], [f"{data}.npz"], sets["revision"])
    path = folder / f"{data}.npz"
    if sha256(path) != sets["sha256"][data]:
        raise ValueError(
            f"{path} does not match the SHA-256 of {data} in configs/eval_sets.yaml"
        )
    return path


def part_name(setting: dict) -> str:
    """File name of a setting's partial score file."""
    return "_".join(f"{k}={v}" for k, v in setting.items()) + ".parquet"


def evaluate(
    es: EvalSet,
    run: dict,
    model,
    baselines: dict,
    batch_size: int,
    autocast: torch.dtype | None = None,
    parts: Path | None = None,
) -> pd.DataFrame:
    """Scores of every setting of ``run``, one row per evaluation item.

    With ``parts``, each setting's scores are written to a file in that folder
    as soon as they are done, and settings with a file there are read back
    instead of evaluated.
    """
    protocol = PROTOCOLS[run["protocol"]]
    frames = []
    if parts is not None:
        parts.mkdir(parents=True, exist_ok=True)
    for setting in settings(run):
        part = parts / part_name(setting) if parts is not None else None
        if part is not None and part.exists():
            frames.append(pd.read_parquet(part))
            print(setting, "done", flush=True)
            continue
        frame = score_setting(
            es, protocol, run, setting, model, baselines, batch_size, autocast
        )
        if part is not None:
            frame.to_parquet(part.with_suffix(".tmp"))
            part.with_suffix(".tmp").rename(part)
        frames.append(frame)
        print(setting, len(frame), flush=True)
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


def score_setting(
    es: EvalSet,
    protocol,
    run: dict,
    setting: dict,
    model,
    baselines: dict,
    batch_size: int,
    autocast: torch.dtype | None,
) -> pd.DataFrame:
    """Scores of one setting, one row per evaluation item."""
    real = not protocol.synthetic
    rows = []
    items = list(
        unit_items(
            es,
            protocol,
            context=setting["context"],
            window_size=setting["window_size"],
            delta=setting["delta"],
            features=setting.get("features"),
            seed=setting.get("seed", 42),
            samples=list(range(run["samples"])) if "samples" in run else None,
            context_source_kind=setting.get("context_source_kind"),
        )
    )
    items = shard_order(items, run["shards"])
    if not items:
        return pd.DataFrame()
    with torch.inference_mode():
        quantiles = predict_items(
            model, [it.item for it in items], batch_size, autocast
        )
    extra = [{} for _ in items]
    for name, scorer in baselines.items():
        positions = list(range(len(items)))
        if name == "tabpfn" and run.get("tabpfn_keep_fraction"):
            positions = kept_items(
                len(items), run["shards"], run["tabpfn_keep_fraction"]
            )
        scored = scorer(es, [items[i] for i in positions], setting, protocol.synthetic)
        for i, scores in zip(positions, scored, strict=True):
            extra[i].update(scores)
    for k, it in enumerate(items):
        row = {
            "system": str(es.system[it.episode]),
            **setting,
            "source_sample_idx": it.sample,
            "query_episode_id": it.episode_id,
            "is_critical": it.window.is_critical,
            "window_feasible": True,
            "window_start": it.window.start,
            "window_end": it.window.end,
            "anchor": it.window.anchor,
            "context_episode_ids": [
                int(es.episode(e)[0, es.layout.episode_col])
                for e in it.context_episodes
            ],
        }
        if real:
            row.update(
                primary_signal=es.primary_signal,
                action_layout="rdtc_only",
                context_source_kind=setting.get("context_source_kind", "real"),
            )
        row.update(
            query_scores(
                quantiles[k],
                it.item["valid_mask"].numpy(),
                it.item["is_context_row"].numpy(),
                setting["window_size"],
            )
        )
        row.update(extra[k])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run of configs/eval_table1.yaml")
    parser.add_argument(
        "--data",
        required=True,
        help="evaluation set file, or the name of a released set to download",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="folder, Hub repo, or a model of the config's `models` section",
    )
    parser.add_argument("--out", type=Path, required=True, help="score file")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval_table1.yaml"
    )
    parser.add_argument("--baselines", nargs="*", default=[], choices=BASELINES)
    parser.add_argument(
        "--bury-checkpoints",
        type=Path,
        help="folder of retrained Bury et al. classifiers (scripts/bury_retrain.py) "
        "to use instead of the published ones",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--precision",
        choices=PRECISION,
        help="TipPFN autocast dtype (default: fp16 on GPU as in the paper, "
        "fp32 on CPU)",
    )
    args = parser.parse_args()
    precision = args.precision or ("fp16" if args.device.startswith("cuda") else "fp32")

    config = yaml.safe_load(args.config.read_text())
    run = run_config(config, args.run)
    weights = resolve_weights(config, args.weights)
    es = EvalSet.load(eval_set_path(args.data))
    model = from_pretrained(weights, device=args.device)
    baselines = baseline_scorers(args.baselines, args.device, args.bury_checkpoints)
    parts = args.out.with_name(args.out.name + ".parts")
    scores = evaluate(
        es, run, model, baselines, args.batch_size, PRECISION[precision], parts
    )
    scores.to_parquet(args.out)
    shutil.rmtree(parts)

    dataset = args.run.removesuffix("-0c").removesuffix("-12c")
    cells = make_table1.cells_from_scores(
        dataset, args.out, run["repeats"], run["protocol"] == "synthetic"
    )
    source = make_table1.table_source(cells)
    if source.empty:
        print(
            f"No Table 1 TipPFN cells: the run has no setting with window "
            f"{make_table1.WINDOW} and {make_table1.FEATURES} features"
        )
    else:
        print(source.pivot_table("auroc", "row", "context"))


if __name__ == "__main__":
    main()
