"""Table 1: average pre-tip AUROC by system and dataset, all methods.

Input is ``reference/table1_auroc_lead_time.csv`` (``table1_lead_time`` in
``configs/eval_sets.yaml``): the balanced AUROC of every
Table 1 row and column at each positive lead time ``delta``, already reduced to
the column's fixed evaluation setting (see the paper's column-choice table). A
cell is the unweighted mean over lead times; "All datasets" is the mean of the
non-empty rows. ``scripts/make_table1.py`` recomputes the TipPFN columns from
AUROC cells or score files; this script renders the full table from the shipped
per-lead-time values.

    uv run python scripts/figures/table1.py --out table1.csv --tex table1.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = yaml.safe_load((ROOT / "configs/eval_sets.yaml").read_text())["reference"]
GROUPS = ["Canonical", "Semi-real", "Real-world & Sim-to-Real"]
COLUMNS = [
    "TipPFN / 0c",
    "TipPFN / 1c",
    "TipPFN / 2c",
    "TabPFN / 1c",
    "TabPFN / 2c",
    "DEWS / best",
    "Bury / best",
    "Huang / best",
    "Zhuge / best",
]


def table(source: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """Rows x method columns, plus the "All datasets" mean."""
    if exclude:
        source = source[~source["row"].isin(exclude)]
    order = (
        source.assign(g=source["group"].map(GROUPS.index))
        .drop_duplicates("row")
        .sort_values("g", kind="stable")["row"]
    )
    out = (
        source.groupby(["row", "column"])["auroc"]
        .mean()
        .unstack()
        .reindex(index=order, columns=COLUMNS)
    )
    out.loc["All datasets"] = out.mean()
    out.index.name = "row"
    return out


def to_latex(out: pd.DataFrame, groups: dict[str, str]) -> str:
    def cell(value: float, best: float) -> str:
        if pd.isna(value):
            return "--"
        text = f"{value:.3f}".replace("0.", ".", 1)
        return rf"\textbf{{{text}}}" if round(value, 3) == round(best, 3) else text

    header = " & ".join(["Dataset", *[c.replace(" / ", " ") for c in out.columns]])
    lines = [r"\begin{tabular}{l" + "c" * len(out.columns) + "}", r"\toprule"]
    lines += [header + r" \\", r"\midrule"]
    current = None
    for row, values in out.iterrows():
        group = groups.get(row, "Summary")
        if group != current:
            if current is not None:
                lines.append(r"\midrule")
            if group != "Summary":
                span = len(out.columns) + 1
                lines.append(rf"\multicolumn{{{span}}}{{l}}{{\emph{{{group}}}}} \\")
            current = group
        best = values.max()
        lines.append(" & ".join([row, *[cell(v, best) for v in values]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / REFERENCE["table1_lead_time"],
    )
    parser.add_argument("--exclude", nargs="*", default=[], metavar="ROW")
    parser.add_argument("--out", type=Path, help="CSV output")
    parser.add_argument("--tex", type=Path, help="LaTeX tabular output")
    args = parser.parse_args(argv)
    source = pd.read_csv(args.source)
    out = table(source, args.exclude)
    print(out.round(3).to_string())
    if args.out:
        out.to_csv(args.out)
    if args.tex:
        groups = dict(zip(source["row"], source["group"], strict=False))
        args.tex.write_text(to_latex(out, groups))
    return out


if __name__ == "__main__":
    main()
