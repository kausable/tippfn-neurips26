"""The code in README.md and the quickstart notebook run as written.

A tiny untrained model stands in for the released weights, so these tests check
the mechanics (imports, file paths, arguments, output shapes), not the numbers.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

import tippfn
from tippfn.model import TipPFN, TipPFNConfig

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def code_blocks(language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", README, re.S)


def shell_commands() -> list[str]:
    lines = "\n".join(code_blocks("bash")).splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_quickstart_snippet(monkeypatch):
    torch.manual_seed(0)
    small = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    monkeypatch.setattr(tippfn, "from_pretrained", lambda *args, **kwargs: small)
    monkeypatch.chdir(ROOT)
    (snippet,) = code_blocks("python")
    namespace: dict = {}
    exec(snippet, namespace)
    out = namespace["out"]
    assert out.median.shape == (len(namespace["query"]) + 64,)
    assert (out.quantiles[:, 1:] >= out.quantiles[:, :-1]).all()


def test_paths_in_commands_exist():
    paths = re.findall(r"(?:scripts|examples)/\S+\.py", " ".join(shell_commands()))
    assert paths
    for path in paths:
        assert (ROOT / path).is_file(), path


def test_make_table1_command():
    (command,) = [c for c in shell_commands() if "make_table1.py" in c]
    args = command.split()[command.split().index("python") + 1 :]
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    reference = pd.read_csv(ROOT / "reference/table1_tippfn.csv", index_col="row")
    lines = result.stdout.splitlines()
    all_row = next(line for line in lines if line.startswith("All datasets"))
    expected = reference.loc["All datasets"].round(3).tolist()
    assert [float(v) for v in all_row.split()[2:]] == expected


def test_evaluate_command_arguments():
    (command,) = [c for c in shell_commands() if "evaluate.py" in c]
    args = dict(re.findall(r"--(\w+) (\S+)", command))
    runs = yaml.safe_load((ROOT / "configs/eval_table1.yaml").read_text())
    sets = yaml.safe_load((ROOT / "configs/eval_sets.yaml").read_text())["sha256"]
    assert args["run"] in runs
    assert args["data"] in sets
    assert args["weights"] == "kausable/tippfn-neurips26"
    result = subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    for flag in args:
        assert f"--{flag}" in result.stdout


def test_quickstart_notebook():
    pytest.importorskip("marimo")
    pytest.importorskip("matplotlib")
    env = {**os.environ, "TIPPFN_RANDOM_MODEL": "1", "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "examples/quickstart.py"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
