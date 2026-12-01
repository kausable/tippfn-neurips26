"""Figure 5: zero-shot RDTC nowcasts on three real-world time series.

Panels: AMOC overturning transport at 26.5N (RAPID, ``moc_mar_hc10``), a power
grid frequency series before a blackout and a cyanobacteria microcosm
population before its collapse (the last two from the empirical examples of
Grziwotz et al. 2023). Each series is predicted without context, as one query
episode, by an ensemble of 100 members. A member keeps a random subset of the
rows (AMOC: 256 rows drawn uniformly; blackout and microcosm: 192 rows drawn
uniformly plus 64 evenly spaced rows after the bifurcation), so the members
differ only in the retained rows. Per member and row the model's 10, 50 and
90 % RDTC quantiles (``tanh(rdtc / 0.2)`` scale) are interpolated onto a fixed
grid of the series; the plotted line and band are their means over members. A
member's first crossing is the first grid point (AMOC: retained row) where its
median falls below ``tanh(0.05 / 0.2)``; the bottom row shows the
distribution of the crossings' lead times before the bifurcation.

The input data are not part of this repository (see ``docs/reproduction.md``):

* ``--dev-dir``: folder with ``blackout.txt`` and ``microcosm.txt``;
  ``--download`` fetches them from Zenodo (record 7379358) into it.
  Their terms restrict use to non-profit activities and ask users to contact
  the data owners before publishing with them.
* ``--amoc``: the RAPID MOC transports file, version v2024.1a
  (``moc_transports.nc``, from https://rapid.ac.uk/data/data-download).

With ``--weights``, the ensemble is predicted (about 10 min per panel on a CPU)
and the predictions are written to ``--cache``; without, the figure is drawn
from the predictions in the cache. ``--check`` compares the plotted values with
the paper's (``reference/fig5_zero_shot_band.csv``,
``reference/fig5_zero_shot_crossings.csv``). Panels whose data are missing are
skipped; without any data, ``--check`` and the figure use the reference values
(without the observed signal).

    uv run python scripts/figures/fig5_zero_shot.py --dev-dir data/dev --download \\
        --amoc data/moc_transports.nc --weights <weights> --out fig5.pdf --check
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PANELS = ("amoc", "blackout", "microcosm")
TITLES = {"amoc": "AMOC", "blackout": "Blackout", "microcosm": "Microcosm"}
UNITS = {"blackout": "s", "microcosm": "days"}
DEV_BIF_TIME = {"blackout": 550.0, "microcosm": 27.0}
# Seed offsets of the paper's run: the position of the system among the five
# DEV examples in alphabetical order (blackout, climate, microcosm, ...).
DEV_SEED_INDEX = {"blackout": 0, "microcosm": 2}
DEV_SEED, AMOC_SEED = 20260428, 20260429
MEMBERS, RANDOM_ROWS, POST_ROWS, AMOC_ROWS = 100, 192, 64, 256
THRESHOLD = float(np.tanh(0.05 / 0.2))
LEVELS = np.linspace(0.01, 0.99, 99, dtype=np.float32)
ZENODO_URL = (
    "https://zenodo.org/api/records/7379358/files/DEV_Bifurcation-main.zip/content"
)
ZENODO_SHA256 = "5e5fb299890014f6053e98c3e63b93a21dd9c7bff9212391c9cfd2e7d5dc9275"
DEV_SHA256 = {
    "blackout": "abd0b183c029b32c54e5dcf7044951428cdc96c7e1989a19d02c3877d3175e89",
    "microcosm": "0d29d2644768000e24e50077d7a40a24e1adc268c5da6fbbab7ce6251beb0b4c",
}
AMOC_SHA256 = "ba135d9447a87c2bf5dcc8870e2cb73ff348c412fa1bc3501145e01c79788eed"
# Rows with a missing value in any of these transports are dropped, as in the paper.
AMOC_VARIABLES = (
    "moc_mar_hc10",
    "t_gs10",
    "t_ek10",
    "t_umo10",
    "t_therm10",
    "t_aiw10",
    "t_ud10",
    "t_ld10",
    "t_bw10",
)
GREEN, TEXT, TIP = "#4f9a2a", "#2b3a4a", "#d62728"


@dataclass
class Series:
    """One panel's input: rows sorted by time, and its bifurcation time."""

    name: str
    time: np.ndarray  # float64; AMOC: days since the first row
    signal: np.ndarray  # float32
    bif_time: float | None = None
    start: np.datetime64 | None = None  # AMOC: date of the first row

    def member_rows(self, member: int) -> np.ndarray:
        """Rows retained by an ensemble member."""
        n = len(self.time)
        if self.bif_time is None:
            rng = np.random.default_rng(AMOC_SEED + 1_009 * member)
            return np.sort(rng.choice(n, AMOC_ROWS, replace=False))
        seed = DEV_SEED + 1_000_003 * DEV_SEED_INDEX[self.name] + 1_009 * member
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(n, min(RANDOM_ROWS, n), replace=False))
        return np.unique(np.r_[rows, self.post_rows()])

    def post_rows(self) -> np.ndarray:
        post = np.flatnonzero(self.time >= self.bif_time)
        pos = np.rint(np.linspace(0, len(post) - 1, POST_ROWS)).astype(int)
        return np.unique(post[pos])

    def grid(self) -> np.ndarray:
        """Rows of the fixed grid the members are interpolated onto."""
        n = len(self.time)
        if self.bif_time is None:
            return np.unique(np.rint(np.linspace(0, n - 1, AMOC_ROWS)).astype(int))
        bif = int(np.argmin(np.abs(self.time - self.bif_time)))
        selected = {0, n - 1, bif}
        for i in np.rint(np.linspace(0, n - 1, RANDOM_ROWS)).astype(int):
            if len(selected) >= RANDOM_ROWS:
                break
            selected.add(int(i))
        return np.unique(np.r_[sorted(selected), self.post_rows()])

    def x(self, rows: np.ndarray) -> np.ndarray:
        """Interpolation coordinate: time (DEV) or row number (AMOC)."""
        return rows.astype(float) if self.bif_time is None else self.time[rows]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_dev(folder: Path) -> None:
    """Fetch blackout.txt and microcosm.txt from the Zenodo record."""
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ZENODO_URL) as response:
        data = response.read()
    if _sha256(data) != ZENODO_SHA256:
        sys.exit("unexpected checksum of the Zenodo archive")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in DEV_SHA256:
            member = f"DEV_Bifurcation-main/figure_2_empirical_examples/{name}.txt"
            (folder / f"{name}.txt").write_bytes(archive.read(member))


def load_dev(path: Path, name: str) -> Series:
    """A DEV example: column 0 time, column 1 signal, non-finite rows dropped."""
    if _sha256(path.read_bytes()) != DEV_SHA256[name]:
        print(f"warning: {path} differs from the file used for the paper")
    raw = pd.read_csv(path, sep=r"\s+", header=None, na_values=["NA"])
    time, signal = raw[0].to_numpy(float), raw[1].to_numpy(float)
    keep = np.isfinite(time) & np.isfinite(signal)
    order = np.argsort(time[keep], kind="stable")
    return Series(
        name,
        time[keep][order],
        signal[keep][order].astype(np.float32),
        bif_time=DEV_BIF_TIME[name],
    )


def load_amoc(path: Path) -> Series:
    """RAPID overturning transport, rows where every transport is observed."""
    import h5py

    if _sha256(path.read_bytes()) != AMOC_SHA256:
        print(f"warning: {path} differs from the v2024.1a file used for the paper")
    with h5py.File(path, "r") as f:
        days = f["time"][:]  # days since 2004-04-01
        values = np.stack(
            [
                np.where(f[v][:] == f[v].attrs["_FillValue"], np.nan, f[v][:])
                for v in AMOC_VARIABLES
            ],
            axis=1,
        )
    keep = np.isfinite(values).all(axis=1)
    start = np.datetime64("2004-04-01") + np.round(days[keep][0] * 86400).astype(
        "timedelta64[s]"
    )
    time = (days[keep] - days[keep][0]).astype(np.float32).astype(np.float64)
    return Series("amoc", time, values[keep, 0].astype(np.float32), start=start)


def predict_members(series: Series, model, members: int, autocast=None):
    """Per member and retained row: q10, q50, q90."""
    import torch

    from tippfn.inference import predict

    rows = []
    for m in range(members):
        idx = series.member_rows(m)
        t = series.time[idx]
        query = np.stack([t - t[0], series.signal[idx]], axis=1).astype(np.float32)
        with torch.no_grad():
            prediction = predict(model, query, ["time", "signal"], autocast=autocast)
        q = prediction.quantiles.astype(np.float64)
        frame = pd.DataFrame({"panel": series.name, "member": m, "row": idx})
        for level in (10, 50, 90):
            frame[f"q{level}"] = [np.interp(level / 100, LEVELS, r) for r in q]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation, duplicates in ``xp`` averaged, NaN outside its range."""
    ux, inverse = np.unique(xp, return_inverse=True)
    uf = np.bincount(inverse, fp) / np.bincount(inverse)
    out = np.full(len(x), np.nan)
    inside = (x >= ux[0]) & (x <= ux[-1])
    out[inside] = np.interp(x[inside], ux, uf)
    return out


def summarise(series: Series, points: pd.DataFrame):
    """Band (member means on the grid) and each member's first crossing."""
    grid = series.grid()
    gx = series.x(grid)
    members, crossings = [], []
    for m, g in points.groupby("member"):
        g = g.sort_values("row")
        xp = series.x(g["row"].to_numpy())
        q = {c: _interp(gx, xp, g[c].to_numpy()) for c in ("q10", "q50", "q90")}
        members.append(q)
        if series.bif_time is None:  # AMOC: crossings on the member's own rows
            hits = g["row"].to_numpy()[g["q50"].to_numpy() < THRESHOLD]
            t = series.time[hits[0]] if len(hits) else np.nan
        else:
            hits = np.flatnonzero(q["q50"] < THRESHOLD)
            t = series.time[grid[hits[0]]] if len(hits) else np.nan
        lead = (series.bif_time - t) if series.bif_time is not None else np.nan
        crossings.append(
            dict(
                panel=series.name,
                member=int(m),
                crossed=bool(np.isfinite(t)),
                first_crossing_time=t,
                lead_time=lead,
            )
        )
    with warnings.catch_warnings():  # grid points outside every member's rows
        warnings.simplefilter("ignore", RuntimeWarning)
        means = {
            c: np.nanmean(np.stack([q[c] for q in members]), axis=0)
            for c in ("q10", "q50", "q90")
        }
    band = pd.DataFrame(
        {
            "panel": series.name,
            "point": np.arange(len(grid)),
            "time": series.time[grid],
            **means,
        }
    )
    member_q50 = np.stack([q["q50"] for q in members])
    return band, pd.DataFrame(crossings), member_q50


def compare(band, crossings, ref_band, ref_crossings) -> pd.DataFrame:
    """Per panel: largest band difference and crossing summaries vs the paper."""
    rows = []
    for panel in band["panel"].unique():
        b = band[band["panel"] == panel].reset_index(drop=True)
        rb = ref_band[ref_band["panel"] == panel].reset_index(drop=True)
        c = crossings[crossings["panel"] == panel]
        rc = ref_crossings[ref_crossings["panel"] == panel]
        rows.append(
            dict(
                panel=panel,
                band_max_diff=float(
                    np.nanmax(
                        np.abs(b[["q10", "q50", "q90"]] - rb[["q10", "q50", "q90"]])
                    )
                ),
                crossed=int(c["crossed"].sum()),
                crossed_paper=int(rc["crossed"].sum()),
                median_lead=float(c["lead_time"].median()),
                median_lead_paper=float(rc["lead_time"].median()),
                same_crossings=int(
                    np.isclose(
                        c["first_crossing_time"].to_numpy(),
                        rc["first_crossing_time"].to_numpy(),
                        equal_nan=True,
                    ).sum()
                ),
            )
        )
    return pd.DataFrame(rows)


def _x_axis(name: str, series: Series | None, time: np.ndarray) -> np.ndarray:
    """Plot coordinate: date (AMOC) or lead time before the bifurcation."""
    if name == "amoc":
        start = series.start if series is not None else np.datetime64("2004-04-07")
        return start + (np.asarray(time) * 86400).astype("timedelta64[s]")
    return DEV_BIF_TIME[name] - np.asarray(time)


def plot(panels: dict, path: Path) -> None:
    """``panels``: name -> (series or None, band, crossings, member q50 or None)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )
    names = [p for p in PANELS if p in panels]
    fig, axes = plt.subplots(
        3,
        len(names),
        figsize=(2.35 * len(names), 2.6),
        squeeze=False,
        sharex="col",
        gridspec_kw=dict(height_ratios=[1, 1.15, 0.7], hspace=0.12, wspace=0.18),
    )
    for col, name in enumerate(names):
        series, band, crossings, member_q50 = panels[name]
        top, mid, bottom = axes[:, col]
        amoc = name == "amoc"
        x = _x_axis(name, series, band["time"].to_numpy())
        if series is not None:
            top.plot(
                _x_axis(name, series, series.time),
                series.signal,
                color="#444444",
                lw=0.6,
            )
        else:
            top.text(
                0.5,
                0.5,
                "data not available",
                transform=top.transAxes,
                ha="center",
                va="center",
                color="#999999",
            )
        top.set_title(f"$\\bf{{{'abc'[col]}}}$  {TITLES[name]}", loc="left", pad=2)
        if member_q50 is not None:
            for q in member_q50:
                mid.plot(x, q, color="#6f7d8c", lw=0.25, alpha=0.15)
        mid.fill_between(x, band["q10"], band["q90"], color=GREEN, alpha=0.25, lw=0)
        mid.plot(x, band["q50"], color=GREEN, lw=1.1)
        mid.axhline(THRESHOLD, color="#888888", lw=0.6, ls="--")
        mid.set_ylim(-0.05, 1.08)
        crossed = crossings[crossings["crossed"]]
        label = f"{len(crossed)}/{len(crossings)} crossed"
        if amoc:
            low = int(np.nanargmin(band["q10"].to_numpy()))
            when = pd.Timestamp(x[low])
            mid.annotate(
                when.strftime("%Y-%b"),
                xy=(x[low], band["q10"].iloc[low]),
                xytext=(x[low], 0.45),
                ha="center",
                arrowprops=dict(arrowstyle="->", color=TEXT, lw=0.6),
            )
            top.xaxis.set_major_locator(mdates.YearLocator(4))
            bottom.set_xlabel("date")
        else:
            lead = crossed["lead_time"].median()
            label += f"\nmedian lead time $\\Delta$ = {lead:.3g} {UNITS[name]}"
            for ax in (top, mid, bottom):
                ax.axvline(0, color=TIP, ls="--", lw=0.8)
                if len(crossed):
                    ax.axvline(lead, color="#666666", ls=":", lw=0.7)
            mid.scatter(
                crossed["lead_time"],
                np.full(len(crossed), THRESHOLD),
                s=3,
                color=GREEN,
                zorder=3,
            )
            if len(crossed):
                bins = np.linspace(0, x.max(), 73)
                bottom.hist(crossed["lead_time"], bins=bins, color=GREEN, alpha=0.8)
                bottom.annotate(
                    "",
                    xy=(0, 14),
                    xytext=(lead, 14),
                    arrowprops=dict(arrowstyle="<->", color=TEXT, lw=0.6),
                )
                bottom.text(lead / 2, 17, r"$\Delta$", ha="center")
            bottom.set_xlim(x.max(), x.min())
            bottom.set_xlabel(f"Lead time $\\Delta$ [{UNITS[name]}]")
        bottom.set_ylim(0, 45)
        bottom.text(
            0.03, 0.95, label, transform=bottom.transAxes, va="top", fontsize=5.5
        )
        if col == 0:
            top.set_ylabel("signal")
            mid.set_ylabel(r"$\Lambda^*$")
            bottom.set_ylabel("count")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--amoc", type=Path)
    parser.add_argument("--weights", help="predict the ensembles with these weights")
    parser.add_argument(
        "--cache",
        type=Path,
        nargs="+",
        default=[Path("fig5_predictions.parquet")],
        help="prediction files: written (the first) with --weights, else read",
    )
    parser.add_argument("--members", type=int, default=MEMBERS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16"],
        default="fp32",
        help="fp16: autocast on GPU (the paper's AMOC panel); fp32: the DEV panels",
    )
    parser.add_argument(
        "--band", type=Path, default=ROOT / "reference/fig5_zero_shot_band.csv"
    )
    parser.add_argument(
        "--crossings",
        type=Path,
        default=ROOT / "reference/fig5_zero_shot_crossings.csv",
    )
    parser.add_argument("--out", type=Path, default=Path("fig5_zero_shot.pdf"))
    parser.add_argument("--csv", type=Path, help="write the plotted band")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args(argv)

    series: dict[str, Series] = {}
    if args.dev_dir is not None:
        if args.download:
            download_dev(args.dev_dir)
        for name in DEV_BIF_TIME:
            path = args.dev_dir / f"{name}.txt"
            if path.exists():
                series[name] = load_dev(path, name)
    if args.amoc is not None and args.amoc.exists():
        series["amoc"] = load_amoc(args.amoc)
    missing = [p for p in PANELS if p not in series]
    if missing:
        print(f"no input data for {', '.join(missing)}: skipped")

    if args.weights and series:
        import torch

        from tippfn.weights import from_pretrained

        model = from_pretrained(args.weights, device=args.device)
        autocast = torch.float16 if args.precision == "fp16" else None
        points = pd.concat(
            [predict_members(s, model, args.members, autocast) for s in series.values()]
        )
        points.to_parquet(args.cache[0])
        print(args.cache[0])
    elif series:
        points = pd.concat([pd.read_parquet(p) for p in args.cache])

    ref_band, ref_crossings = pd.read_csv(args.band), pd.read_csv(args.crossings)
    panels = {}
    for name in PANELS:
        if name in series:
            s = series[name]
            band, crossings, member_q50 = summarise(s, points[points["panel"] == name])
            panels[name] = (s, band, crossings, member_q50)
        elif not series:
            panels[name] = (
                None,
                ref_band[ref_band["panel"] == name],
                ref_crossings[ref_crossings["panel"] == name],
                None,
            )
    plot(panels, args.out)
    print(args.out)
    band = pd.concat([p[1] for p in panels.values()], ignore_index=True)
    crossings = pd.concat([p[2] for p in panels.values()], ignore_index=True)
    if args.csv:
        band.to_csv(args.csv, index=False)
    summary = compare(band, crossings, ref_band, ref_crossings)
    print(summary.to_string(index=False))
    if args.check:
        bad = summary[
            (summary["band_max_diff"] > args.tolerance)
            | (summary["crossed"] != summary["crossed_paper"])
        ]
        if len(bad):
            sys.exit(f"panels differ from the paper: {', '.join(bad['panel'])}")
    return band, crossings, summary


if __name__ == "__main__":
    main()
