"""Parity of the released paper weights against the paper-time implementation.

Opt-in: set ``TIPPFN_WEIGHTS_DIR`` to a folder with ``model.safetensors``,
``config.json`` and ``reference_logits.npz`` (inputs and fp32 CPU logits of the
paper-time code), then run ``pytest -m weights``.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tippfn.weights import load_model

WEIGHTS_DIR = os.environ.get("TIPPFN_WEIGHTS_DIR")

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(WEIGHTS_DIR is None, reason="TIPPFN_WEIGHTS_DIR is not set"),
]


def test_paper_weights_match_paper_time_code():
    path = Path(WEIGHTS_DIR)
    reference = np.load(path / "reference_logits.npz")
    inputs = {
        k.removeprefix("input/"): torch.from_numpy(reference[k])
        for k in reference.files
        if k.startswith("input/")
    }

    model = load_model(path)
    with torch.no_grad():
        logits = model(**inputs)

    expected = torch.from_numpy(reference["logits"])
    print(f"max |diff| = {(logits - expected).abs().max().item():.3g}")
    torch.testing.assert_close(logits, expected, rtol=0, atol=1e-4)
