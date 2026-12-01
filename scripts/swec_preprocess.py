"""Build the SWEC-iEEG evaluation set from the SWEC-ETHZ long-term recordings.

The recordings come from the dataset page (http://ieeg-swez.ethz.ch/), for
research and education under its terms; this script builds the paper's
evaluation set from them (see ``docs/swec.md``). Each recording is read at its
own sampling rate (512 or 1024 Hz, the ``fs`` field of ``ID??_info.mat``).
The episodes and features are those of the paper's set:

* seizure episodes: for every annotated seizure, the recording from 180 s before
  onset (the most the paper's seizure snippets kept) to 59 s after onset;
* baseline episodes: 331 s crops from the recordings at least one hour away from
  any seizure, 6 per seizure (the paper's setting of 3 per seizure was applied to
  a seizure list that held every seizure twice), spread round-robin over the
  seizure-free stretches of each hourly file and placed at random (seeded per
  patient);
* features: 16 evenly spaced channels resampled to 128 Hz; per second, the
  log10 Welch power of 16 log-spaced bands between 0.5 and 45 Hz over a trailing
  window of 6 cycles of the band's lower edge (at least 2 s), median over
  channels; the first 12 s, where the slowest band's window is incomplete, are
  dropped, so seizures have 228 rows and baselines 320;
* RDTC: 1 at the start of a seizure episode, falling linearly to 0 at onset
  (168 s later), and 1 throughout baseline episodes.

Usage::

    python scripts/swec_preprocess.py --raw-root DIR --out swec.npz [--download]

``--download`` fetches the files it needs (``ID*_info.mat`` and the hourly
recordings that the episodes come from: 550 files, about 357 GB of the 1.6 TB) into
``--raw-root``. Needs SciPy (``uv sync --extra swec``).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "http://ieeg-swez.ethz.ch/long-term_dataset/{p}/{f}"
# Hourly files ID??_1h.mat .. ID??_<n>h.mat of the public release.
HOURS = dict(
    ID01=294, ID02=236, ID03=159, ID04=41, ID05=110, ID06=146, ID07=69,
    ID08=144, ID09=41, ID10=43, ID11=213, ID12=192, ID13=104, ID14=162,
    ID15=196, ID16=178, ID17=130, ID18=206,
)  # fmt: skip
# Seizures used in the paper: all annotated ones, except for three patients where
# only the leading seizures of the dataset's reference evaluation are kept.
KEEP = {
    "ID08": [0, 67, 68, 69],
    "ID09": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21]
    + [22, 23, 26],
    "ID14": [0, 1],
}
FS, FILE_S = 128.0, 3600.0
EDGES = np.geomspace(0.5, 45.0, 17).astype(np.float32)
BANDS = [
    (f"mrbp_{lo:.2f}_{hi:.2f}hz".replace(".", "p"), float(lo), float(hi))
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True)
]
WINDOWS = [max(2.0, 6.0 / lo) for _, lo, _ in BANDS]
SUPPORT = max(WINDOWS)  # 12 s: rows before it are dropped
# The paper asked for 260 s before and 60 s after onset of valid rows, i.e. raw
# 272 s before and 59 s after; its seizure snippets started 180 s before onset.
PRE_S, POST_S = 180.0, 59.0
BASELINE_S = SUPPORT + 319.0  # 331 s raw for 320 rows
CLEARANCE_S = 3600.0
BASELINES_PER_SEIZURE = 6
CHANNELS = 16


# --- raw data -------------------------------------------------------------------


def fetch(raw_root: Path, patient: str, name: str, download: bool) -> Path:
    path = raw_root / patient / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} (use --download)")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with (
            urlopen(URL.format(p=patient, f=name), timeout=600) as r,
            tmp.open("wb") as f,
        ):
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    return path


def load_eeg(path: Path) -> np.ndarray:
    """Recording ``[samples, channels]`` (float32) of one hourly file."""
    from scipy.io import loadmat

    arrays = [v for k, v in loadmat(path).items() if not k.startswith("__")]
    eeg = max((a for a in arrays if getattr(a, "ndim", 0) == 2), key=np.size)
    eeg = eeg.astype(np.float32, copy=False)
    return eeg.T if eeg.shape[0] < eeg.shape[1] else eeg


def patient_info(raw_root: Path, patient: str, download: bool):
    """Sampling rate (Hz) and annotated seizures ``(onset, end)`` in seconds since
    the recording start."""
    from scipy.io import loadmat

    info = loadmat(fetch(raw_root, patient, f"{patient}_info.mat", download))
    begin, end = info["seizure_begin"].ravel(), info["seizure_end"].ravel()
    sz = list(zip(begin.astype(float), end.astype(float), strict=True))
    keep = KEEP.get(patient, range(len(sz)))
    return float(info["fs"].squeeze()), [sz[i] for i in keep]


def read(
    raw_root: Path, patient: str, fs: float, start_s: float, n: int, download: bool
):
    """``n`` samples from absolute time ``start_s``, across hourly files."""
    start = int(np.floor(start_s * fs))
    per_file = int(fs * FILE_S)
    parts, hour = [], start // per_file
    while sum(map(len, parts)) < n:
        path = fetch(raw_root, patient, f"{patient}_{hour + 1}h.mat", download)
        i0 = max(0, start - hour * per_file)
        parts.append(load_eeg(path)[i0 : i0 + n - sum(map(len, parts))])
        hour += 1
    return np.concatenate(parts)


# --- baseline placement -----------------------------------------------------------


def subtract(span: tuple[float, float], blockers: list[tuple[float, float]]):
    remaining = [span]
    for b0, b1 in sorted(blockers):
        out = []
        for s, e in remaining:
            if b1 <= s or b0 >= e:
                out.append((s, e))
                continue
            if b0 > s:
                out.append((s, min(b0, e)))
            if b1 < e:
                out.append((max(b1, s), e))
        remaining = out
    return remaining


def patient_rng(patient: str) -> np.random.Generator:
    digest = hashlib.sha256(f"0:{patient}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def baseline_starts(patient: str, sz: list[tuple[float, float]], n: int) -> list[float]:
    """Absolute start times of the baseline crops of one patient.

    Crop starts are drawn from the seizure-free part of each hourly file; the
    stretches get crops round-robin (the last one only once all others are
    full), and within a stretch the crops are spread by Dirichlet-distributed
    gaps.
    """
    unsafe = [(a - CLEARANCE_S, b + CLEARANCE_S) for a, b in sz]
    spans = []
    # The paper listed the hourly files in lexicographic order of their names.
    for h in sorted(range(HOURS[patient]), key=lambda h: f"{patient}_{h + 1}h.mat"):
        for s, e in subtract((h * FILE_S, (h + 1) * FILE_S), unsafe):
            if e - BASELINE_S >= s:
                spans.append((s, e - BASELINE_S))
    if not spans or n <= 0:
        return []
    caps = [int(np.floor((last - s + BASELINE_S) / BASELINE_S)) for s, last in spans]
    counts = [0] * len(spans)
    rr = max(1, len(spans) - 1)
    while sum(counts) < n and any(counts[i] < caps[i] for i in range(rr)):
        for i in range(rr):
            if counts[i] < caps[i]:
                counts[i] += 1
                if sum(counts) >= n:
                    break
    for i, cap in enumerate(caps):
        while sum(counts) < n and counts[i] < cap:
            counts[i] += 1
    rng, starts = patient_rng(patient), []
    for (s, last), k in zip(spans, counts, strict=True):
        span = last - s
        if k == 1:
            lo, hi = np.nextafter(s, np.inf), np.nextafter(last, -np.inf)
            starts.append(s if span <= 0 else float(rng.uniform(lo, hi)))
        elif k > 1:
            slack = span - BASELINE_S * (k - 1)
            if slack <= 0:
                starts += [s + BASELINE_S * i for i in range(k)]
                continue
            gaps = rng.dirichlet(np.ones(k + 1)) * slack
            cursor = s + float(gaps[0])
            for i in range(k):
                starts.append(cursor)
                cursor += BASELINE_S + float(gaps[i + 1])
    return starts


# --- features ---------------------------------------------------------------------


def features(raw: np.ndarray, fs: float) -> np.ndarray:
    """Band-power rows ``[n, 16]``, one per second from ``SUPPORT`` on, of a
    recording sampled at ``fs`` Hz."""
    from scipy import signal

    ratio = Fraction(int(FS), int(fs)).limit_denominator(256)
    eeg = signal.resample_poly(raw, ratio.numerator, ratio.denominator, axis=0)
    eeg = eeg.astype(np.float32, copy=False)
    channels = np.unique(np.round(np.linspace(0, eeg.shape[1] - 1, CHANNELS)))
    eeg = eeg[:, channels.astype(np.int32)]
    duration = eeg.shape[0] / FS
    grid = np.arange(SUPPORT, max(duration + 1e-9, SUPPORT + 1e-9), 1.0, np.float32)
    out = np.full((grid.size, len(BANDS)), np.nan, np.float32)
    for t, end_s in enumerate(grid):
        for b, ((_, lo, hi), window) in enumerate(zip(BANDS, WINDOWS, strict=True)):
            i0 = max(0, int(round((float(end_s) - window) * FS)))
            i1 = min(eeg.shape[0], int(round(float(end_s) * FS)))
            if i1 - i0 < 2:
                continue
            seg = eeg[i0:i1].astype(np.float64)
            nperseg = min(len(seg), max(128, min(1024, len(seg))))
            freqs, psd = signal.welch(
                seg, fs=FS, axis=0, nperseg=nperseg, nfft=max(2048, nperseg)
            )
            band = (freqs >= lo) & (freqs <= hi)
            power = np.zeros(psd.shape[1], np.float32)
            if band.sum() >= 2:
                power = np.trapezoid(psd[band], freqs[band], axis=0).astype(np.float32)
            logs = np.log10(np.maximum(power, 1e-8)).astype(np.float64)
            logs = logs[np.isfinite(logs)]
            out[t, b] = np.median(logs) if logs.size else np.nan
    return out


def episode(
    raw: np.ndarray, fs: float, onset_s: float | None, episode_id: int
) -> np.ndarray:
    """Rows ``[episode_id, time, RDTC, bands...]``; ``onset_s`` from the crop start."""
    feats = features(raw, fs)
    time = np.arange(len(feats), dtype=np.float32)
    if onset_s is None:
        rdtc = np.ones_like(time)
    else:
        onset = np.float32(onset_s - SUPPORT)
        rdtc = np.clip((onset - time) / (onset - time[0]), 0.0, 1.0)
    return np.column_stack(
        [np.full_like(time, episode_id), time, rdtc.astype(np.float32), feats]
    ).astype(np.float32)


def patient_episodes(raw_root: Path, patient: str, download: bool):
    """Episodes (rows, is_critical) of one patient: seizures, then baselines."""
    fs, sz = patient_info(raw_root, patient, download)
    out = []
    for onset, _ in sz:
        start = max(0.0, onset - PRE_S)
        n = int(np.ceil((onset - start + POST_S) * fs))
        raw = read(raw_root, patient, fs, start, n, download)
        out.append((episode(raw, fs, onset - start, len(out) + 1), True))
    for start in baseline_starts(patient, sz, BASELINES_PER_SEIZURE * len(sz)):
        hour = int(start // FILE_S)
        eeg = load_eeg(fetch(raw_root, patient, f"{patient}_{hour + 1}h.mat", download))
        rel = start - hour * FILE_S
        if rel + BASELINE_S > eeg.shape[0] / fs:
            continue  # the paper skipped crops beyond a short last file
        raw = eeg[int(np.floor(rel * fs)) : int(np.ceil((rel + BASELINE_S) * fs))]
        out.append((episode(raw, fs, None, len(out) + 1), False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--patients", nargs="*", default=sorted(HOURS))
    args = parser.parse_args()

    rows, sample, critical = [], [], []
    for p in args.patients:
        print(p, flush=True)
        for values, is_critical in patient_episodes(args.raw_root, p, args.download):
            rows.append(values)
            sample.append(sorted(HOURS).index(p))
            critical.append(is_critical)
    n = len(rows)
    critical = np.array(critical)
    names = [b for b, _, _ in BANDS]
    np.savez(
        args.out,
        name="swec",
        columns=np.array(["episode_id", "time", "rel_distance_to_crit", *names]),
        values=np.concatenate(rows),
        episode_offsets=np.cumsum([0, *map(len, rows)]),
        sample_index=np.array(sample),
        group=np.where(critical, "critical", "nc_baseline"),
        is_critical=critical,
        split_role=np.full(n, "query"),
        source_kind=np.full(n, "real"),
        snippet_id=np.full(n, ""),
        system=np.full(n, "swec"),
        primary_signal=names[0],
        dynamic_columns=np.array(names),
    )


if __name__ == "__main__":
    main()
