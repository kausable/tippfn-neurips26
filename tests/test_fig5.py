import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tippfn.model import TipPFN, TipPFNConfig

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "figures"))
import fig5_zero_shot as fig5  # noqa: E402


def toy_dev(n: int = 1200, name: str = "microcosm") -> fig5.Series:
    t = np.linspace(0, 30, n)
    signal = (160 - np.clip(t - 20, 0, None) ** 2).astype(np.float32)
    return fig5.Series(name, t, signal, bif_time=fig5.DEV_BIF_TIME[name])


def test_reference_matches_published(tmp_path):
    band, crossings, summary = fig5.main(["--out", str(tmp_path / "f.png"), "--check"])
    assert (tmp_path / "f.png").stat().st_size > 0
    s = summary.set_index("panel")
    assert s.loc["amoc", "crossed"] == 0
    assert s.loc["blackout", "crossed"] == s.loc["microcosm", "crossed"] == 100
    # Published: median lead time 145 s and 6.79 days.
    assert round(s.loc["blackout", "median_lead"]) == 145
    assert round(s.loc["microcosm", "median_lead"], 2) == 6.79
    # AMOC: lowest mean 10 % quantile in February 2018.
    amoc = band[band["panel"] == "amoc"]
    day = amoc["time"].iloc[int(np.nanargmin(amoc["q10"]))]
    assert str(np.datetime64("2004-04-07") + np.timedelta64(int(day), "D"))[:7] == (
        "2018-02"
    )


def test_member_rows_and_grid():
    s = toy_dev()
    rows = s.member_rows(0)
    assert set(s.post_rows()) <= set(rows) and len(s.post_rows()) == fig5.POST_ROWS
    assert len(rows) <= fig5.RANDOM_ROWS + fig5.POST_ROWS
    assert not np.array_equal(rows, s.member_rows(1))
    grid = s.grid()
    bif = int(np.argmin(np.abs(s.time - s.bif_time)))
    assert {0, len(s.time) - 1, bif} <= set(grid) and set(s.post_rows()) <= set(grid)
    amoc = fig5.Series("amoc", np.arange(1000) / 2, np.zeros(1000, np.float32))
    assert len(amoc.member_rows(3)) == fig5.AMOC_ROWS
    assert len(amoc.grid()) == fig5.AMOC_ROWS


def test_summarise_crossings():
    s = toy_dev()
    points = []
    for m in range(3):
        rows = s.member_rows(m)
        q50 = np.where(s.time[rows] < 20 + m, 0.9, 0.1)
        points.append(
            pd.DataFrame(dict(member=m, row=rows, q10=q50 - 0.1, q50=q50, q90=q50))
        )
    band, crossings, member_q50 = fig5.summarise(s, pd.concat(points))
    assert crossings["crossed"].all() and member_q50.shape == (3, len(s.grid()))
    np.testing.assert_allclose(crossings["lead_time"], [7, 6, 5], atol=0.5)
    assert band["q50"].iloc[10] == pytest.approx(0.9)


def test_predict_members_small_model():
    torch.manual_seed(0)
    model = TipPFN(TipPFNConfig(d_model=32, num_layers=1, num_heads=4)).eval()
    s = toy_dev()
    points = fig5.predict_members(s, model, members=2)
    assert set(points["member"]) == {0, 1}
    assert (points["q10"] <= points["q90"] + 1e-6).all()
    band, crossings, _ = fig5.summarise(s, points)
    assert len(band) == len(s.grid()) and len(crossings) == 2


def test_loaders(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "moc.nc"
    n = 20
    with h5py.File(path, "w") as f:
        f["time"] = np.arange(n) / 2 + 1.0
        for v in fig5.AMOC_VARIABLES:
            data = np.arange(n, dtype=float)
            data[:3] = -99999.0
            f[v] = data
            f[v].attrs["_FillValue"] = -99999.0
    s = fig5.load_amoc(path)
    assert len(s.time) == n - 3 and s.time[0] == 0 and s.signal[0] == 3
    assert str(s.start) == "2004-04-03T12:00:00"

    txt = tmp_path / "blackout.txt"
    txt.write_text("2 0.5\n1 0.25\nNA 1\n3 NA\n")
    d = fig5.load_dev(txt, "blackout")
    np.testing.assert_array_equal(d.time, [1, 2])
    np.testing.assert_array_equal(d.signal, [0.25, 0.5])
