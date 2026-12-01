"""Table 1, TipPFN columns: balanced AUROC averaged over positive lead times.

Input is either the per-item TipPFN scores of the evaluation runs (``--scores
DATASET=FILE``, one parquet file per run with the columns ``tippfn:fc:1-median``,
``is_critical``, ``window_feasible``, ``delta``, ``context``, ``window_size`` and,
for the synthetic sets, ``system`` and ``features``; DATASET is a set of
``configs/eval_sets.yaml`` or ``swec``) or precomputed AUROC cells (``--cells``,
default: the reference cells of ``configs/eval_sets.yaml``, the paper's). The
script then follows the paper's aggregation:

* score ``tippfn:fc:1-median``, items labelled by ``is_critical``;
* lead times ``delta > 0``, real-world context only;
* query window 128 and 16 features (the setting the paper selected as the best
  mean over all rows; TAC pools its feature counts and seeds); Daphnia, whose
  windows are shorter, takes the best of its windows 8/12/16 per cell;
* a row is a synthetic system (all synthetic sets) or a real-world dataset; its value
  is the unweighted mean over lead times of the per-lead-time AUROC (averaged
  over runs, if a dataset has several); "All datasets" is the mean of the rows
  present (any subset of the datasets works; missing rows stay empty).

    uv run python scripts/make_table1.py --out table1_tippfn.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from tippfn.evaluation.auroc import auroc_table

ROOT = Path(__file__).resolve().parents[1]
SETS = yaml.safe_load((ROOT / "configs/eval_sets.yaml").read_text())
SCORE = "tippfn:fc:1-median"
CONTEXTS = (0, 1, 2)
WINDOW, FEATURES = 128, 16
ROWS = [
    ("B-Fold", "b_fold"),
    ("B-Hopf", "b_hopf"),
    ("B-Trans.", "b_transcritical"),
    ("B-Harv.", "b_harvesting"),
    ("B-RM TC", "b_rosenzweig_macarthur_tc"),
    ("B-RM Hopf", "b_rosenzweig_macarthur_hopf"),
    ("B-SEIRx", "b_seirx_tc"),
    ("B-AMOC", "b_amoc"),
    ("R-Bautin", "r_bautin"),
    ("R-SN", "r_saddle_node"),
    ("R-Compost", "r_compost_bomb"),
    ("R-AMOC", "r_amoc"),
    ("SWEC-iEEG", "dataset:swec"),
    ("TAC", "dataset:tac"),
    ("DaphExt", "dataset:daphnia"),
]
# Cell dimensions of the paper's AUROC summaries.
SYNTHETIC_CELL = ["system", "delta", "context", "window_size", "features"]
REAL_CELL = [
    "delta",
    "context",
    "window_size",
    "primary_signal",
    "action_layout",
    "context_source_kind",
]
DIMS = [
    "dataset",
    "system",
    "delta",
    "context",
    "window_size",
    "features",
    "primary_signal",
    "action_layout",
    "context_source_kind",
]


def cells_from_scores(
    dataset: str, path: Path, repeats: int = 10, synthetic: bool | None = None
) -> pd.DataFrame:
    """AUROC cells of one run's score file (one row per evaluation item);
    ``synthetic`` defaults to whether ``dataset`` is a synthetic set of
    ``configs/eval_sets.yaml``."""
    scores = pd.read_parquet(path)
    if synthetic is None:
        synthetic = dataset in SETS["synthetic"]
    cell = SYNTHETIC_CELL if synthetic else REAL_CELL
    cell = [c for c in cell if c in scores]
    out = auroc_table(scores, SCORE, cell, repeats=repeats)
    out["dataset"] = dataset
    return out


def _value_matches(column: pd.Series, value: float) -> pd.Series:
    return pd.to_numeric(column, errors="coerce") == value


def table_source(cells: pd.DataFrame) -> pd.DataFrame:
    """Per-lead-time AUROC of every Table 1 row and context column (no rows if
    ``cells`` has none of the Table 1 settings)."""
    df = cells[(cells["score_name"] == SCORE) & (cells["delta"] > 0)]
    if "context_source_kind" in df:
        df = df[df["context_source_kind"].fillna("") != "synthetic"]
    for col in DIMS:
        if col not in df:
            df = df.assign(**{col: float("nan")})

    # Daphnia: best window per cell (degenerate cells with zero spread skipped).
    daphnia = df["dataset"] == "daphnia"
    cand = df[daphnia & (df["auroc_std"] > 0)]
    keys = [c for c in DIMS if c != "window_size"]
    best = cand.loc[cand.groupby(keys, dropna=False)["auroc_mean"].idxmax()]
    df = pd.concat([df[~daphnia], best])

    records = []
    for name, selector in ROWS:
        if selector.startswith("dataset:"):
            rows = df[df["dataset"] == selector.removeprefix("dataset:")]
        else:
            rows = df[df["system"] == selector]
        for context in CONTEXTS:
            sub = rows[_value_matches(rows["context"], context)]
            for col, value in (("window_size", WINDOW), ("features", FEATURES)):
                match = _value_matches(sub[col], value)
                if match.any():
                    sub = sub[match]
                elif sub[col].notna().any() and selector != "dataset:daphnia":
                    sub = sub.iloc[0:0]
            group = ["delta", "window_size", "features", "primary_signal"]
            per_delta = sub.groupby(group, dropna=False)["auroc_mean"].mean()
            for (delta, window, features, _), value in per_delta.items():
                records.append(
                    dict(
                        row=name,
                        context=context,
                        delta=delta,
                        window_size=window,
                        features=features,
                        auroc=value,
                    )
                )
    columns = ["row", "context", "delta", "window_size", "features", "auroc"]
    return pd.DataFrame(records, columns=columns)


def table(source: pd.DataFrame) -> pd.DataFrame:
    """Rows x context columns, plus the "All datasets" mean.

    Rows without cells (e.g. SWEC when it was not evaluated) stay empty and are
    left out of the mean.
    """
    out = source.pivot_table("auroc", "row", "context", aggfunc="mean")
    out = out.reindex([name for name, _ in ROWS])
    out.loc["All datasets"] = out.mean()
    out.columns = [f"TipPFN {c}c" for c in out.columns]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, default=ROOT / SETS["reference"]["cells"])
    parser.add_argument(
        "--scores",
        nargs="*",
        default=[],
        metavar="DATASET[:REPEATS]=FILE",
        help="score file of one run; REPEATS: AUROC subsampling repeats "
        "(default 10; the paper's SWEC context-0 run used 20)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.scores:
        frames = []
        for spec in args.scores:
            name, path = spec.split("=", 1)
            dataset, _, repeats = name.partition(":")
            frames.append(cells_from_scores(dataset, Path(path), int(repeats or 10)))
        cells = pd.concat(frames, ignore_index=True)
    else:
        cells = pd.read_csv(args.cells)
    result = table(table_source(cells))
    print(result.round(3).to_string())
    if args.out:
        result.to_csv(args.out)


if __name__ == "__main__":
    main()
