# Reproduction notes

Each section below names a paper result, the command that reproduces it, and the expected numbers.
The expected TipPFN numbers are in `reference/table1_tippfn.csv` (Table 1 rows) and `reference/auroc_cells_tippfn.csv` (the per-setting AUROC cells they aggregate).
`configs/eval_sets.yaml` names the evaluation sets and these reference files; the scripts read both from there, so other sets or references are a change in that file only.
Runtimes are rough: evaluation is dominated by model inference, training by the number of steps.

## Table 1, TipPFN columns, from the paper's cells

```bash
uv run python scripts/make_table1.py
```

Prints the TipPFN 0c/1c/2c columns from `reference/auroc_cells_tippfn.csv` in about a second.
Expected (mean class-balanced AUROC):

| Row | 0c | 1c | 2c |
|---|---|---|---|
| B-Fold | 0.876 | 0.929 | 0.955 |
| B-Hopf | 0.861 | 0.935 | 0.952 |
| B-Trans. | 0.864 | 0.925 | 0.950 |
| B-Harv. | 0.846 | 0.958 | 0.974 |
| B-RM TC | 0.815 | 0.951 | 0.963 |
| B-RM Hopf | 0.769 | 0.829 | 0.904 |
| B-SEIRx | 0.582 | 0.822 | 0.905 |
| B-AMOC | 0.853 | 0.898 | 0.940 |
| R-Bautin | 0.308 | 0.543 | 0.700 |
| R-SN | 0.644 | 0.802 | 0.892 |
| R-Compost | 0.767 | 0.623 | 0.665 |
| R-AMOC | 0.257 | 0.782 | 0.913 |
| SWEC-iEEG | 0.444 | 0.512 | 0.506 |
| TAC | 0.532 | 0.508 | 0.517 |
| DaphExt | 0.500 | 0.717 | 0.832 |
| All datasets | 0.661 | 0.782 | 0.838 |

These are the TipPFN columns of Table 1 of the paper, computed on the released evaluation sets (`configs/eval_sets.yaml` pins their SHA-256) and on the SWEC-iEEG set built by `scripts/swec_preprocess.py` (see [SWEC-iEEG data](#swec-ieeg-data)).
"All datasets" is the mean of all 15 rows, SWEC-iEEG included; `scripts/figures/table1.py --exclude SWEC-iEEG` gives the mean without it.

## Table 1, TipPFN columns, from new evaluation runs

One `scripts/evaluate.py` run per set (`v3-systems-bif`, `v3-systems-rate`, `tac`, `daphnia`, `swec-0c`, `swec-12c`), then `make_table1.py --scores` over the score files (see [Evaluation runs](#evaluation-runs)).
The synthetic sets of `configs/eval_sets.yaml` share the `synthetic` grid of `configs/eval_table1.yaml`; the other runs have their own entries.
`--data` takes a local file or a set name of `configs/eval_sets.yaml`, which is downloaded from the Hugging Face Hub.

```bash
uv run python scripts/evaluate.py --run tac --data tac --weights <weights> --out scores/tac.parquet
uv run python scripts/evaluate.py --run v3-systems-bif --data v3-systems-bif --weights <weights> --out scores/v3-systems-bif.parquet
```

Expected: the table above, up to hardware and precision differences.
Runtime: about 6 min per synthetic set on one unshared H200 in fp16 (all Table 1 settings of the set), 15 min for *Daphnia* and 41 min for TAC, measured in the repository's validation run.
A synthetic setting has at most 512 items (the first 128 samples, four query episodes each, as in the paper).
Measured once with 4096 items per setting (all 1024 samples): about 25 min per `v3-systems-bif` setting on one H200 shared with another GPU job in fp32, and 2 to 3 min on an unshared H200 with fp16 autocast (the default on GPU).
Interrupted runs keep their finished settings in `<out>.parts/` and resume from there when rerun with the same arguments.
For the SWEC-iEEG row see [SWEC-iEEG data](#swec-ieeg-data).

## Table 1, baseline columns

Redrawing the stored table and rerunning the experiments are different things.
`scripts/figures/table1.py` (see [Figures and tables](#figures-and-tables-from-the-released-result-tables)) renders all nine columns from the per-lead-time values stored in `reference/table1_auroc_lead_time.csv`; it recomputes nothing.
`scripts/evaluate.py` followed by `make_table1.py --scores` recomputes the TipPFN columns only.

Add `--baselines ews bury zhuge huang tabpfn` to the evaluation runs to run the baselines as well.
They then run at the grid of `configs/eval_table1.yaml`, which does not cover every setting the baseline columns of Table 1 use:

- The synthetic, TAC and SWEC runs use window 128 only, while the paper's column-choice table uses window 64 for EWS, Huang et al. and TabPFN.
- On SWEC-iEEG only the primary signal is scored; the paper's baseline cells take, per lead time, the best of three SWEC signals, and no script here sweeps the signals or makes that selection.

Settings, licences and the paper behaviour reproduced as is are under [Baselines](#baselines).
TabPFN on CPU stays within 0.06 of the paper's GPU scores. The Huang et al. checkpoint is published separately and passed via `TIPPFN_HUANG_CHECKPOINT` (see [Baselines](#baselines)).
Runtime: TabPFN dominates (one fit per item); the early-warning baselines are fast.

## Figures and tables from the released result tables

`scripts/figures/` redraws paper figures and tables from small result tables under `reference/` (needs the `figures` extra: `uv sync --extra figures`).

| Script | Paper item | Input |
|---|---|---|
| `fig1_auroc_lead_time.py` | Figure 1, AUROC over lead time | `reference/fig1_auroc_lead_time.csv` (AUROC per method, row and lead time) |
| `table1.py` | Table 1, all nine columns | `reference/table1_auroc_lead_time.csv` (AUROC per row, column and positive lead time) |
| `fig4_context_sweep.py` | Figure 4, context sweep and Daphnia ROC curves | `reference/fig4a_auroc_cells.csv`, `reference/fig4b_daphnia_scores.csv`, or new score files (see [Figure 4](#figure-4)) |
| `fig5_zero_shot.py` | Figure 5, zero-shot nowcasts | `reference/fig5_zero_shot_band.csv`, `reference/fig5_zero_shot_crossings.csv`, or new predictions (see [Figure 5](#figure-5)) |

```bash
uv run python scripts/figures/fig1_auroc_lead_time.py --out fig1.pdf
uv run python scripts/figures/fig1_auroc_lead_time.py --exclude SWEC-iEEG --out fig1_no_swec.pdf
uv run python scripts/figures/table1.py --out table1.csv --tex table1.tex
uv run python scripts/figures/fig4_context_sweep.py --out fig4.pdf
uv run python scripts/figures/fig5_zero_shot.py --out fig5.pdf
```

Figure 1 averages the 14 non-Daphnia rows of Table 1; the band is $\pm 1$ across-row standard error.
`--exclude` / `--only` take Table 1 row names.
`reference/fig1_auroc_lead_time.csv` holds the values plotted in the paper's Figure 1; TipPFN has the highest mean AUROC at every lead time (0.879 at $\Delta = -10$, 0.852 at $\Delta = 10$, 0.816 at $\Delta = 80$).
From the stored values, `table1.py` reproduces every cell of Table 1, including SWEC-iEEG / EWS at the column's window 64 (.524; per lead time, the best of the three SWEC signals).
The TabPFN 1c and 2c cells of the real-world rows are .489 and .506 (SWEC-iEEG), .530 and .477 (TAC), .511 and .651 (DaphExt).
The "All datasets" row is .661, .782, .838 (TipPFN 0c, 1c, 2c), .523, .667 (TabPFN 1c, 2c), .572 (EWS), .604 (Bury), .534 (Huang), .443 (Zhuge).
`--exclude B-Fold B-Hopf B-Trans.` gives the mean over all rows except the canonical ones: .610, .745, .809, .504, .633, .564, .566, .549, .407.
Figures 4 and 5 can also be recomputed from the released weights and data, see the next two sections.
Figure 3b is drawn by `tippfn.plotting.plot_prediction`; `examples/quickstart.py` runs its example with the released model.

## Figure 4

Panel a is a heatmap of TipPFN and TabPFN AUROC over context episodes (0, 1, 2), features (0, 1, 8, 16) and window size (64, 96, 128).
Panel b shows TipPFN ROC curves on Daphnia at $\Delta = 2$, $W = 16$, for 0 to 20 real or simulated context episodes.

```bash
# from the paper's AUROC cells and Daphnia scores
uv run python scripts/figures/fig4_context_sweep.py --out fig4.pdf --check
# recomputed
uv run python scripts/evaluate.py --config configs/eval_figures.yaml --run v3-systems-bif-sweep \
  --data data/v3-systems-bif.npz --weights <weights> --out scores/v3-systems-bif-sweep.parquet [--baselines tabpfn]
uv run python scripts/evaluate.py --config configs/eval_figures.yaml --run daphnia-ctxsweep \
  --data data/daphnia.npz --weights <weights> --out scores/daphnia-ctxsweep.parquet
uv run python scripts/figures/fig4_context_sweep.py --out fig4.pdf --check \
  --sweep-scores scores/v3-systems-bif-sweep.parquet --daphnia-scores scores/daphnia-ctxsweep.parquet
```

`--check` compares every heatmap cell and the area under every ROC curve with the paper's values and fails above `--tolerance` (default 0.02).
Without `--baselines tabpfn`, the TabPFN row of the heatmap shows the paper's cells (the script says so) and the check covers TipPFN only.

What the published panels show, which differs from the caption:

- Panel a was computed from `v3-systems-bif` alone (its five semi-real bifurcation systems, B-Harv. to B-AMOC, pooled per lead time), not from all Table 1 datasets; only the synthetic sets have the full features x window grid.
- It uses the nowcast score `<model>:nc:1-median` (Table 1 uses the forecast score `fc`), and averages over all eight lead times $-10$ to $80$, weighted by the number of items per lead time, not over $\Delta > 0$ only.
  With these choices `reference/fig4a_auroc_cells.csv` reproduces all 60 printed values.
- Panel b uses the observed-extinction anchor, pools seeds 42 to 44 per curve (165 items), and shows no baseline curves.

`reference/fig4b_daphnia_scores.csv` holds the 4,950 per-item scores of panel b (30 curves of 165 items).
Checks of the recomputed panels against the paper's, using the released weights (fp16 on one H200):

- Panel b: the windows and context episodes `daphnia-ctxsweep` selects match those of the paper's items for every item.
- Panel a, TipPFN: all 36 cells within $3 \times 10^{-4}$ of the paper's, every printed value identical; the Table 1 cells of `v3-systems-bif` contained in the grid match `reference/table1_tippfn.csv` to the third decimal.
- Panel a, TabPFN: only 15 of the 192 settings (window 64/96/128, no features, one context episode, lead times $-10$ to $30$) and a subset of 8 samples at window 64, 16 features were recomputed, for lack of GPU time; there the 4,032 items the paper also scored match the paper's TabPFN scores (99th percentile difference $2 \times 10^{-4}$, largest $1.1 \times 10^{-2}$) and the 15 AUROC cells match to $1.3 \times 10^{-4}$.

Runtime: the TipPFN grid is 288 settings of 512 items, about 2 h on one H200 with three processes; Daphnia about 1 h.
TabPFN fits one model per kept item, 49,152 fits for the grid: about 0.4 s per fit on an unshared H200 (measured on 20 items; about 5 h), but three processes sharing one H200 managed only about 1 setting of 256 fits per 24 min each (the full grid would take a day).

## Figure 5

Zero-shot TipPFN nowcasts of three real-world series: AMOC overturning transport at 26.5°N (RAPID), a power-grid frequency series before a blackout, and a cyanobacteria microcosm before its collapse.
Each series is predicted without context by 100 ensemble members, which differ only in the rows they keep: AMOC 256 rows drawn uniformly; blackout and microcosm 192 rows drawn uniformly plus 64 evenly spaced rows after the bifurcation (550 s and day 27).
Each member's 10/50/90 % quantiles (on the model's `tanh(rdtc / 0.2)` scale) are interpolated onto a fixed grid of the series; line and band are their means over members.
A member's first crossing is the first grid point (AMOC: kept row) where its median falls below $\tanh(0.05/0.2) \approx 0.245$.
The caption's "median and 10–90 % predictive bands" are therefore member means of the model's quantiles, not percentiles across members.

The input series come from their original sources:

- Blackout and microcosm are the empirical examples of Grziwotz et al. (2023), Zenodo record [7379358](https://zenodo.org/records/7379358); `--download` fetches the archive and checks its SHA-256.
  Their README restricts the monitoring data to non-profit use and asks users to contact the data owners (Table S2 of the paper) before using them in a publication.
- AMOC is the RAPID MOC transports file, version v2024.1a (`moc_transports.nc`, DOI [10.5285/48d0bf43-0598-ceb2-e063-7086abc062f1](https://doi.org/10.5285/48d0bf43-0598-ceb2-e063-7086abc062f1)), available after a registration form at [rapid.ac.uk](https://rapid.ac.uk/data/data-download); the script checks the file's SHA-256 and warns if it differs.
  RAPID asks users of the data for this acknowledgement, which the paper also carries: "Data from the RAPID AMOC observing project is funded by the Natural Environment Research Council, U.S. National Science Foundation (NSF) with support from NOAA. They are freely available from https://rapid.ac.uk/."

```bash
uv sync --extra figures
# DEV panels in fp32 (as in the paper), AMOC in fp16 on GPU (as in the paper)
uv run python scripts/figures/fig5_zero_shot.py --dev-dir data/dev --download --weights <weights> \
  --cache scores/fig5_dev.parquet --out fig5_dev.pdf --check
uv run python scripts/figures/fig5_zero_shot.py --amoc data/moc_transports.nc --weights <weights> \
  --device cuda --precision fp16 --cache scores/fig5_amoc.parquet --out fig5_amoc.pdf --check
# all three panels from the saved predictions
uv run python scripts/figures/fig5_zero_shot.py --dev-dir data/dev --amoc data/moc_transports.nc \
  --cache scores/fig5_dev.parquet scores/fig5_amoc.parquet --out fig5.pdf --check
```

Without data and weights the script draws the bands from the reference files (no signal row).
Expected: blackout and microcosm 100/100 members cross before the bifurcation, median lead time 144.7 s and 6.79 days, as published; AMOC 0/100, lowest mean 10 % quantile in February 2018.
Recomputed with the released weights, all 300 first crossings equal the paper's, and the bands differ by at most $4 \times 10^{-7}$ (blackout, microcosm; fp32 on GPU) and $4 \times 10^{-5}$ (AMOC; fp16).
Runtime: under a minute per panel on a GPU, about 10 min on a CPU.

## Training the released checkpoint

```bash
torchrun --nproc-per-node 4 -m tippfn.train configs/train_paper.yaml --data '<shards>/*.npz'
torchrun --nproc-per-node 2 -m tippfn.train configs/train_paper.yaml --data '<shards>/*.npz'  # same recipe, 2 gradient accumulation steps
uv run python -m tippfn.train configs/train_smoke.yaml --data '<shards>/*.npz'  # tiny CPU configuration
```

`configs/train_paper.yaml` is the recipe of the released checkpoint: 4 processes x 42 views per step, Muon/AdamW, linear warmup and linear decay over a 200,000-step schedule, stopped at step 22,000.
22,000 steps of 4 x 42 views on four GPUs.
The paper run reached step 2,000 after about 4 h on four GPUs (about 7.4 s per step, validation included).
On fewer GPUs, `tippfn.train` accumulates gradients: `global_batch_size / batch_size` data ranks (4 for the paper recipe) are split evenly over the processes, and each data rank keeps the shard assignment and data order it has with one GPU per rank, so `--nproc-per-node 2` (or a single process) runs the same recipe more slowly.
The training shards are released as the Hugging Face dataset [`kausable/tippfn-neurips26-train`](https://huggingface.co/datasets/kausable/tippfn-neurips26-train) (see [weights_and_data.md](weights_and_data.md)).
Training is not bit-reproducible across hardware; expect Table 1 numbers close to, not identical with, those above.
`--resume <checkpoint>` restores the model, optimiser and scheduler state and the step, but restarts the data stream and the random state, so a resumed run does not reproduce an uninterrupted one exactly.

## Scaling study (smaller models)

The scaling study varies only the model width (`d_model`); depth, heads and all other architecture settings are the paper model's.
The `models` section of `configs/eval_table1.yaml` lists each size's weights (Hugging Face Hub repo), training recipe and parameter count, and `tests/test_scaling_configs.py` checks that each recipe builds a model of that size.

| Model | `d_model` | Parameters | Training recipe | Reported step / schedule |
| --- | --- | --- | --- | --- |
| paper model | 1280 | 209,959,779 | `configs/train_paper.yaml` | 22,000 / 200,000 |
| d256 | 256 | 8,437,603 | `configs/train_scaling_d256.yaml` | 17,000 / 175,000 |
| d96 | 96 | 1,198,083 | `configs/train_scaling_d96.yaml` | 37,000 / 262,500 |
| d32 | 32 | 137,283 | `configs/train_scaling_d32.yaml` | 83,000 / 233,334 |
| d16 | 16 | 35,923 | `configs/train_scaling_d16.yaml` | 39,000 / 233,334 |

The smaller models were trained on the first 200,000 training samples (`sample_limit`), with global batches of 128 to 192 views and schedules that keep the paper's budget of 33.6M views; each config lists its differences from the paper recipe.
d256 was trained at learning rate 6.25e-4, since it diverged at higher rates, and its reported checkpoint is the one with the lowest validation loss, before the run diverged at about step 21,000.

The scaling table uses the same evaluation runs as Table 1, with `--weights` naming a model of the `models` section (or a local weights folder):

```bash
for m in d256 d96 d32 d16; do
  uv run python scripts/evaluate.py --run tac --data data/tac.npz --weights $m --out scores/$m/tac.parquet
done
```

The smaller models' checkpoints are not released: the Hub repo ids in `configs/eval_table1.yaml` are `<hub-org>` placeholders, so `--weights d256` (and the others) does not load; pass a local weights folder trained with the recipe instead.

## Baselines

`tippfn.baselines` runs the baselines of Table 1 on the evaluation items of `tippfn.evaluation.windowing.unit_items`, with the settings used for the paper.
The early-warning baselines (EWS, Bury et al., Zhuge et al., Huang et al.) see only the untransformed primary signal of the query episode up to the end of the query window, in two scopes: `w<W>` (the query window of nominal length `W`, the scope reported in Table 1) and `whist` (the whole episode up to the window end).
TabPFN sees the same model inputs as TipPFN and is scored like it.

No upstream code or weights are part of this repository.
The model architectures are re-implemented here, and the weights are downloaded at run time from the authors' releases at pinned commits into `$TIPPFN_CACHE` (default `~/.cache/tippfn`) and checked against their SHA-256.
By downloading them you accept the upstream licences below.

```bash
uv sync --extra baselines --extra tabpfn
```

| Column | Module | Score (Table 1) | Source of code / weights | Licence | Extra |
|---|---|---|---|---|---|
| EWS | `ews` | `dews:w<W>:var_tau` | NumPy port of the indicators of [juannat7/dews](https://github.com/juannat7/dews) (rolling variance, AR(1), restoring rate; Kendall's tau-b) | Apache-2.0 (this repository) | none |
| Bury et al. (2021) | `bury` | `bury:resample:w<W>:prob_tip` | [ThomasMBury/ewstools](https://github.com/ThomasMBury/ewstools) @ `67d83c2`, `saved_classifiers/bury_pnas_21/len500/`, 6 of 20 checkpoints; not mirrored here | `ewstools` is MIT; the same classifiers are also published in [ThomasMBury/deep-early-warnings-pnas](https://github.com/ThomasMBury/deep-early-warnings-pnas) under CC BY-NC-SA 4.0 (non-commercial) | `baselines` |
| Zhuge et al. (2025) | `zhuge` | `zhuge:rdtc:resample:w<W>:signed_tip_margin` | [zhugchzo/dl_occurrence_tipping](https://github.com/zhugchzo/dl_occurrence_tipping) @ `70e48e6`, `dl_model/best_model_{1..10}.keras` | MIT | `baselines` |
| Huang et al. (2024) | `huang` | `huang:resample:w<W>:prob_tip` | architecture re-implemented from the authors' notebooks in [Zenodo 13939234](https://doi.org/10.5281/zenodo.13939234); checkpoint trained with a port of that notebook on its data, given by `$TIPPFN_HUANG_CHECKPOINT` | code and data CC BY 4.0 | none (PyTorch) |
| TabPFN 2.6 | `tabpfn` | `tabpfn:fc:1-median` | `tabpfn==7.1.1`, which downloads [`Prior-Labs/tabpfn_2_6`](https://huggingface.co/Prior-Labs/tabpfn_2_6) from the Hugging Face Hub; by installing and running it you accept Prior Labs' licences | package: Prior Labs License (Apache 2.0 with an additional provision); weights: [TABPFN-2.6 Non-Commercial License](https://huggingface.co/Prior-Labs/tabpfn_2_6/blob/main/LICENSE) | `tabpfn` |

Checksums of the weights are in the modules.
Baseline weights are fetched from the authors' releases listed above and are not part of this repository.
The TabPFN regressor checkpoint used for the paper is `tabpfn-v2.6-regressor-v2.6_default.ckpt`, SHA-256 `c855169116d79d2c957a29107ffc04464555f39aec0eef90c90390f2c2b2008b`.
Upstream releases no trained Huang et al. weights; the checkpoint used for the paper (SHA-256 `321a3271…63c7768`, see `tippfn.baselines.huang.CHECKSUM`) is published at [`kausable/tippfn-neurips26-huang`](https://huggingface.co/kausable/tippfn-neurips26-huang) (CC BY 4.0, like the code and data it was trained with).
`TIPPFN_HUANG_CHECKPOINT` takes a local path or URL to it, e.g. `https://huggingface.co/kausable/tippfn-neurips26-huang/resolve/main/best_model.pt`.

### Settings

- **EWS**: rolling window of half the series, indicators `var`, `ar1`, `lambd`; the paper reports `var_tau`.
- **Bury et al.**: each scope is linearly resampled to 500 steps, LOWESS-detrended (span 0.2) and divided by its mean absolute value; `prob_tip = 1 - P(null)` averaged over the first six checkpoints in file-name order.
  The paper also stored prefix summaries (`prob_tip_max_prefix`, ...), which are not reported and not reproduced.
- **Zhuge et al.**: the same signal preprocessing next to the control parameter rescaled to `[0, 1]` over the input; the control is the RDTC column, an affine function of the bifurcation parameter within an episode, so the rescaling makes both equivalent.
  `signed_tip_margin = 1 - prediction`, averaged over the 10 checkpoints.
- **Huang et al.**: each scope is linearly resampled to 680 steps without detrending or scaling (scopes of at least 680 rows are cut to their last 680 and named `crop_last`); `prob_tip` is the probability of class 0 (rate-induced tipping).
- **TabPFN**: fitted per item on the rows with observed RDTC (the context episodes) and predicting the query rows; seeds `42 + 1000 * sample + episode + 13 * (delta + 1000)`; 19 quantiles from the predicted histogram (levels 0.01 to 0.99).
  Items without context episodes have no training rows; the paper reports TabPFN with 1 and 2 context episodes.
  On the synthetic sets the paper scored TabPFN on half of the items of each setting, to save time: in each of the 4 shards, `round(0.5 n)` items drawn with `numpy.random.default_rng(42)` (`tabpfn_keep_fraction: 0.5` in the configs, `scripts/evaluate.py` `kept_items`); this selection matches the paper's TabPFN score files for all 192 settings of the `v3-systems-bif` grid.

`pad` (left zero-padding) is available as an alternative to `resample` for the learned baselines.
The paper's exploratory `backfill` mode is not included: its `whist` scores could not be reproduced.

### Paper behaviour that is reproduced as is

- **Zhuge et al. on real-world data**: disabled on SWEC, TAC and *Daphnia* (`--` in Table 1).
  Their non-critical episodes have constant RDTC, so the control change is zero and the score is 0 by construction: the scores carry no class information.
  An exploratory SWEC run that kept Zhuge enabled gave exactly 0 for every non-critical item and non-positive scores for the critical ones, an AUROC of 0.
- **GPU non-determinism**: the paper ran Bury et al. and Zhuge et al. batched on GPU, so identical inputs scored in different units differ by up to about 1e-3 (Bury) and 6e-3 (Zhuge).
  On CPU the scores here stay within 1e-3 (Bury) and 1e-6 (Zhuge) of the range of the paper's values; TabPFN on CPU stays within 0.06 of the paper's GPU scores (mostly within 0.01).

### Parity tests

`tests/parity/test_baselines.py` compares the baselines on the 40 items of `tests/parity/fixtures/eval_units.npz` (v3-systems-bif, TAC, *Daphnia*) with the scores in the paper's score files.
EWS runs by default and matches to 1e-12.
The learned baselines download weights and need the extras, so they run only with `TIPPFN_BASELINES=1`; Huang et al. also needs `TIPPFN_HUANG_CHECKPOINT`.

```bash
TIPPFN_BASELINES=1 TIPPFN_HUANG_CHECKPOINT=/path/to/best_model.pt uv run pytest tests/parity/test_baselines.py
```

## Bury et al. retrained on the TipPFN training data

For the paper's appendix, Bury et al.'s CNN-LSTM was also trained on the TipPFN training shards (`sde-tipping-v2-train`, see [data_format.md](data_format.md)) instead of the authors' simulated library, and evaluated with the Bury et al. baseline above.
The trained ensemble of the paper (20 networks) is published at [`kausable/tippfn-neurips26-bury-retrained`](https://huggingface.co/kausable/tippfn-neurips26-bury-retrained) (Apache-2.0); pass its folder to `evaluate --checkpoints` to skip `build` and `train`.
`scripts/bury_retrain.py` reproduces that run in three steps (needs the `baselines` extra):

```bash
uv sync --extra baselines
uv run python scripts/bury_retrain.py build --shards 'data/sde-tipping-v2-train/*.npz' --out bury/sequences.npz
uv run python scripts/bury_retrain.py train --sequences bury/sequences.npz --out-dir bury/checkpoints
uv run python scripts/bury_retrain.py evaluate --checkpoints bury/checkpoints --run tac --data data/tac.npz --weights <weights> --out scores/tac-bury256.parquet
```

`build` turns each episode into one sequence of the observable `x` and writes the LOWESS residuals (span 0.2, against the `time` column) with their labels to one `.npz` file; it runs in parallel over the shards (`--jobs`, about 14 ms per sequence on one core).
`train` trains the 20 networks one after the other and writes `best_model_{k}_{type}_len256.keras` and `train_summary.json` (per-network best validation accuracy, ensemble accuracy on the held-out test samples); `--nets` trains a subset, so the ensemble can be spread over several GPUs with the same seeds.
`evaluate` runs `scripts/evaluate.py --baselines bury --bury-checkpoints <dir>`, passing on the other arguments; with `--bury-checkpoints`, the baseline uses all checkpoints in the folder and brings each scope to their length (256) instead of 500, with the preprocessing otherwise unchanged (resample, LOWESS, division by the mean absolute value).
`--smoke` on `build` and `train` runs the whole path on 8 samples, 2 networks and 1 epoch; `TIPPFN_BASELINES=1 uv run pytest tests/test_bury_retrain.py` does that on the test fixture.

Sequences and labels:

- critical episodes, whose RDTC reaches 0, are cut before the first row with RDTC at or below 0 and labelled with the sample's `bifurcation_type` (`fold`, `hopf` or `transcritical`);
- all other episodes, including forced episodes that stay subcritical, are labelled `null` and kept whole;
- episodes are cut at the first missing `x`; episodes with fewer than 25 rows are dropped, and shorter critical cuts are extended to 25 rows;
- the class order is `fold, hopf, transcritical, null`, as in the published classifiers, so `prob_tip = 1 - P(null)` keeps its meaning;
- the residuals are right-aligned in a zero buffer of 256 steps;
- samples, not episodes, are split into 70 % training, 15 % validation and 15 % test (seed 0), so the episodes of one sample never cross splits.

`train` uses the upstream training script of [ThomasMBury/deep-early-warnings-pnas](https://github.com/ThomasMBury/deep-early-warnings-pnas) (CC BY-NC-SA 4.0) at run time: it downloads `dl_train/DL_training.py` at commit `d56b5df` into `$TIPPFN_CACHE`, checks its SHA-256, and executes two of its blocks with `ts_len = 256`: the hyperparameter assignments (`CNN_layers = 1` to `initializer_param`) and the `Sequential` model construction (Conv1D 50 filters, kernel 12; dropout 0.1; max pooling 2; LSTM 50; LSTM 10; softmax over 4 classes; LeCun-normal initialisation; 23,334 parameters).
The rest of that script reads the authors' training library with lengths 500 or 1500 hard-coded and does not run on other data.
Training follows the script otherwise: sparse categorical cross-entropy, Adam, the upstream random zero-padding of each sequence followed by division by the mean absolute value of its non-zero entries, an ensemble of 10 networks of model type 1 (padding on both sides) and 10 of model type 2 (padding on the left only), and the checkpoint with the best validation accuracy.

Deviations from upstream `DL_training.py`:

- **Sequence length 256**, the episode length of the training shards, instead of 500 or 1500.
- **Padding lengths**: upstream pads up to fixed step counts (225 left and 225 right for model type 1, 450 left for model type 2, at length 500).
  Here they are fractions of the visible signal, since the critical sequences are cut and shorter than 256: up to 45 % on each side (type 1) or 90 % on the left (type 2), always leaving at least one non-zero value.
  The validation sequences get the same random padding, as upstream.
- **Batch size and learning rate**: batch 8192 instead of 1000, with the learning rate scaled linearly from upstream's 5e-4 at batch 1000 to 4.096e-3, and a linear warmup over the first 5 epochs.
- **Epochs**: 300, as in the retraining reported in the paper's appendix; upstream trains 1500 (`--epochs 1500` restores it).
- **Seeds**: network `k` of model type `t` uses seed `1000 t + k` for Keras and for its padding; upstream seeds Python's `random` with the current time.
  Network `k` has model type 1 for odd `k` and 2 for even `k`.
- **Checkpoints** are saved in the Keras 3 `.keras` format.

Training is not bit-reproducible across hardware, so a rerun gives a similar, not identical, ensemble.
Because `train` executes CC BY-NC-SA 4.0 code, that step is for non-commercial use only.

## SWEC-iEEG data

The SWEC-ETHZ long-term iEEG dataset (18 patients) is available from its dataset page, [ieeg-swez.ethz.ch](http://ieeg-swez.ethz.ch/), for research and education under the terms given there.
`scripts/swec_preprocess.py` builds the SWEC evaluation set from those recordings and writes it in the format of the other evaluation sets (`docs/data_format.md`); see [swec.md](swec.md) for obtaining the data:

```bash
uv sync --extra swec
uv run python scripts/swec_preprocess.py --raw-root data/swec-raw --out data/swec.npz --download
```

With `--download` it fetches only the annotation files and the hourly recordings its episodes come from.
Every recording is read at its own sampling rate (`fs` in `<ID>_info.mat`; 512 Hz for 6 patients, 1024 Hz for 12).
It reproduces the episode selection of the paper's SWEC-iEEG set:

- seizures: all annotated seizures, except that for ID08, ID09 and ID14 only the leading seizures of the dataset's reference evaluation are kept (116 of 244);
- seizure episodes start 180 s before onset (the paper asked for 260 s, but its intermediate seizure snippets only kept 180 s) and end 59 s after onset;
- baselines: 6 per seizure (the paper asked for 3, but its seizure list held every seizure twice), 331 s each, at least one hour from any kept seizure, placed with the paper's round-robin and seeded random placement, over the hourly files in lexicographic order of their names (`ID01_100h.mat` before `ID01_10h.mat`), as the paper listed them;
- crops that run past the end of a short last file are skipped: one for ID04, one for ID05 and three for ID10 at the true recording rates.

The build contains 807 episodes: 116 seizure episodes and 691 baseline episodes (five baseline crops skipped).
Across all 247,568 rows and 16 bands it agrees with the set evaluated for the paper to within 9.54e-7 (float32 rounding); episode IDs, times and RDTC values agree exactly.
The Welch band powers use a fixed FFT length (`nfft = max(2048, nperseg)`), so all 16 frequency bands, including the lowest ones, are distinct.

## Scoring another method or new data on the same items

Every score file of `scripts/evaluate.py` has one row per evaluation item.
Besides the setting (`context`, `seed`, `window_size`, `delta`, ...), the query (`source_sample_idx`, `query_episode_id`, `is_critical`) and the scores, each row records:

- `window_start`, `window_end`: the observed query window, as row positions within the query episode (both inclusive; `-1` if the window does not fit);
- `anchor`: the row the lead time counts back from; for critical episodes the row of smallest |RDTC|, for non-critical ones a random row drawn once per episode and seed and shared by all lead times of the sweep (the window ends `delta` rows before it);
- `context_episode_ids`: the `episode_id` of each context episode.

The items are deterministic given the evaluation set, the protocol and the setting, so another method can be scored on exactly the same windows, either by reading these columns or by generating the items directly:

```python
from tippfn.data import EvalSet
from tippfn.evaluation.windowing import PROTOCOLS, unit_items

es = EvalSet.load("data/daphnia.npz")
for it in unit_items(es, PROTOCOLS["daphnia"], context=2, window_size=16, delta=2, seed=42):
    rows = es.episode(it.episode)                    # all rows of the query episode
    window = rows[it.window.start : it.window.end + 1]  # what the methods observe
    label = it.window.is_critical
    context = it.context_episodes                    # episode indices into es
```

`tippfn.evaluation.auroc` computes the balanced AUROC used for the paper from such a table of scores and labels.
For the Table 1 grid of a set see `configs/eval_table1.yaml`: for *Daphnia*, 55 real query episodes (30 critical, 25 non-critical) per setting, context drawn from the other real episodes, 8 seeds (42 to 49) and windows of 8, 12 and 16 days, with Table 1 reporting the best window per cell (the per-window cells are in `reference/auroc_cells_tippfn.csv`).

New data, for example null records built to test a property of the data, can be evaluated the same way: write them as an evaluation set in the format of [data_format.md](data_format.md) (one row per time step with `episode_id`, `time`, `rel_distance_to_crit` and the signal columns; `group` `critical` or a non-critical group such as `nc_baseline`; `split_role` `query`, or `context` for episodes that may only serve as context).
Non-critical episodes need no transition; the released *Daphnia* controls carry a constant RDTC of 1.
Then add a run with the protocol of the closest released set to a config file and pass both:

```bash
uv run python scripts/evaluate.py --config my_runs.yaml --run my-null-records \
  --data data/my_null_records.npz --weights <weights> --out scores/my-null-records.parquet
```

## Evaluation runs

`scripts/evaluate.py` runs one evaluation of `configs/eval_table1.yaml` end to end: evaluation set and weights in, a score file with one row per evaluation item out, followed by that run's Table 1 cells.
The runs are the settings Table 1 reads from the paper's evaluation runs; the order of the grid axes and the number of shards reproduce the row order of the paper's score files, which fixes the items each balanced-AUROC subsample draws.
SWEC context 0 was a separate run with seeds 42 to 47 and 20 AUROC repeats (`swec-0c`); SWEC with 1 and 2 context episodes used seeds 42 to 44 and 10 repeats (`swec-12c`).
SWEC runs use one item shard (`shards: 1`), which fixes the item order of the balanced-AUROC subsamples; the shard count sets the item order only and is independent of distributing settings across machines.

For SWEC-iEEG the context RDTC labels are passed in raw units (`Protocol.context_rdtc_tanh=False`), as in the paper's evaluation; all other sets use tanh(RDTC/0.2).
This applies to the TipPFN and TabPFN items alike and does not change the feature normalization or the scores; training and the inference API use tanh(RDTC/0.2).

On the real-world sets the hidden forecast feature rows are excluded from the normalization statistics, and the scale is $\max(\mathrm{IQR}, 0.01)$ for any non-empty set of finite values (`tippfn.normalize`, `tippfn.preprocess`).

Finished settings in `<out>.parts/` are reused by file name without checking the preprocessing or shard settings; use a fresh output path after changing either.

```bash
uv run python scripts/evaluate.py --run swec-0c --data data/swec.npz --weights <weights> --out scores/swec-0c.parquet
uv run python scripts/evaluate.py --run swec-12c --data data/swec.npz --weights <weights> --out scores/swec-12c.parquet
uv run python scripts/make_table1.py --scores swec:20=scores/swec-0c.parquet swec=scores/swec-12c.parquet ...
```

`--baselines ews bury zhuge huang tabpfn` adds the baseline scores to the score file.
On the synthetic sets, the paper's EWS, Bury et al. and Huang et al. scores saw only the query window, with non-finite signal values set to 0, and have no `whist` scope; `scripts/evaluate.py` does the same (Zhuge et al. sees the observed history, as in the paper).
On SWEC, the windows, query and context choices and the row order of both runs were checked against the paper's score files.
The paper ran TipPFN under fp16 autocast on GPU, which is the default of `scripts/evaluate.py` on GPU (`--precision fp16|bf16|fp32`; fp32 on CPU); on CPU in fp32 the quantiles differ by up to about 1e-2 (see `tests/parity/test_evaluation.py`).

## Tests

```bash
uv run pytest
uv run ruff check .
uv run black --check .
```

Tests under `tests/parity` compare against reference outputs of the code used for the paper; the fixtures are small and run in CI.
Tests marked `weights` compare the released weights against reference outputs; they run when `TIPPFN_WEIGHTS_DIR` points to a folder with the weights and the reference file.
