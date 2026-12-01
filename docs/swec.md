# SWEC-iEEG

The SWEC-ETHZ long-term iEEG dataset (18 patients, intracranial EEG, 512 or 1024 Hz) is available from its dataset page, [ieeg-swez.ethz.ch](http://ieeg-swez.ethz.ch/), free of charge for research and education under the terms given there.
Read and accept those terms, then build the evaluation set from the original recordings with the script below; it can also download the recordings it needs.

## Build the evaluation set

```bash
uv sync --extra swec
uv run python scripts/swec_preprocess.py --raw-root data/swec-raw --out data/swec.npz --download
```

`--download` fetches `ID??_info.mat` and only the hourly recordings the episodes come from (550 hourly files, about 357 GB / 333 GiB of the 1.6 TB; reserve at least 400 GB of free disk) from the dataset page into `--raw-root`.
Without it, the script reads files already in `--raw-root/<ID>/` (same names as on the dataset page) and stops at the first missing one.
`--patients ID01 ID02 ...` restricts the run to some patients.

Each recording is read at its own sampling rate, the `fs` field of `<ID>_info.mat` (12 of the 18 patients are recorded at 1024 Hz), for seizure and interictal crops alike.
The episodes, features and output format are described in [reproduction.md](reproduction.md#swec-ieeg-data) and [data_format.md](data_format.md).
The full build contains 807 episodes: 116 seizures and 691 controls.
Five control crops are skipped because they extend past the end of short recording files.

Then evaluate as for the other sets:

```bash
uv run python scripts/evaluate.py --run swec-0c --data data/swec.npz --weights <weights> --out scores/swec-0c.parquet
uv run python scripts/evaluate.py --run swec-12c --data data/swec.npz --weights <weights> --out scores/swec-12c.parquet
```

For SWEC-iEEG the context RDTC labels are passed in raw units (`Protocol.context_rdtc_tanh=False`), as in the paper's evaluation; all other sets use tanh(RDTC/0.2).
SWEC runs use one item shard, which fixes the item order of the balanced-AUROC subsamples.
Finished settings in `<out>.parts/` are reused without checking these settings, so use a fresh output path after changing them; see [Evaluation runs](reproduction.md#evaluation-runs).
