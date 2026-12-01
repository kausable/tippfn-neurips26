"""Forward parity of a small random model against the paper-time implementation.

The fixture holds the weights, inputs and outputs of a randomly initialised
model built and run with the code used for the paper.
"""

import json
from pathlib import Path

import numpy as np
import torch

from tippfn.model import TipPFN, TipPFNConfig

FIXTURE = Path(__file__).parent / "fixtures" / "small_model.npz"


def test_small_model_matches_paper_time_outputs():
    data = np.load(FIXTURE)
    config = TipPFNConfig(**json.loads(str(data["config"])))
    state = {
        k.removeprefix("state/"): torch.from_numpy(data[k])
        for k in data.files
        if k.startswith("state/")
    }
    inputs = {
        k.removeprefix("input/"): torch.from_numpy(data[k])
        for k in data.files
        if k.startswith("input/")
    }

    model = TipPFN(config).eval()
    model.load_state_dict(state, strict=True)
    with torch.no_grad():
        outputs = model(**inputs)

    expected = torch.from_numpy(data["outputs"])
    assert outputs.shape == expected.shape
    torch.testing.assert_close(outputs, expected, rtol=0, atol=1e-5)
