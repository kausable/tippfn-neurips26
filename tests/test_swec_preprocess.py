import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import swec_preprocess as swec  # noqa: E402


def test_bands_and_durations():
    assert len(swec.BANDS) == 16
    assert swec.BANDS[0][0] == "mrbp_0p50_0p66hz"
    assert swec.BANDS[-1][0] == "mrbp_33p97_45p00hz"
    assert swec.SUPPORT == 12.0 and swec.BASELINE_S == 331.0


def test_baseline_starts_avoid_seizures():
    seizures = [(30_000.0, 30_060.0), (200_000.0, 200_100.0)]
    starts = swec.baseline_starts("ID04", seizures, 12)
    assert len(starts) == 12
    assert starts == swec.baseline_starts("ID04", seizures, 12)
    for s in starts:
        e = s + swec.BASELINE_S
        assert int(s // swec.FILE_S) == int((e - 1e-9) // swec.FILE_S)  # one file
        for a, b in seizures:
            assert e <= a - swec.CLEARANCE_S or s >= b + swec.CLEARANCE_S


def test_episode_rdtc_and_shape():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(int(239 * 512), 20)).astype(np.float32)
    rows = swec.episode(raw, 512.0, 180.0, 1)
    assert rows.shape == (228, 19)
    assert rows[0, 2] == 1.0 and rows[168, 2] == 0.0
    assert np.all(np.diff(rows[:, 2]) <= 0)
    assert np.isfinite(rows[:, 3:]).all()


def test_sampling_rate_from_info(tmp_path, monkeypatch):
    """Each patient is read at the ``fs`` of its ``_info.mat``: the same signal
    recorded at 512 and 1024 Hz gives the same features and crop times."""
    from scipy.io import savemat

    monkeypatch.setattr(swec, "FILE_S", 20.0)
    t = np.arange(0, 40, 1 / 1024)
    # 1 Hz mean; a 6 Hz tone in the second half
    sine = (np.sin(2 * np.pi * 6 * t) * (t >= 20) + t)[:, None].repeat(2, axis=1)
    for patient, fs in (("ID01", 512), ("ID04", 1024)):
        d = tmp_path / patient
        d.mkdir()
        savemat(
            d / f"{patient}_info.mat",
            {"fs": float(fs), "seizure_begin": [30.0], "seizure_end": [35.0]},
        )
        x = sine[:: 1024 // fs].astype(np.float32)
        for h in range(2):
            n = int(fs * swec.FILE_S)
            savemat(d / f"{patient}_{h + 1}h.mat", {"EEG": x[h * n : (h + 1) * n].T})

    feats = {}
    for patient in ("ID01", "ID04"):
        fs, sz = swec.patient_info(tmp_path, patient, download=False)
        assert sz == [(30.0, 35.0)]
        raw = swec.read(tmp_path, patient, fs, 15.0, int(15 * fs), download=False)
        assert raw.shape == (int(15 * fs), 2)
        np.testing.assert_allclose(raw[0, 0], 15.0, atol=1e-4)  # crop starts at 15 s
        feats[fs] = swec.features(raw, fs)
    np.testing.assert_allclose(feats[512.0], feats[1024.0], atol=0.05)
