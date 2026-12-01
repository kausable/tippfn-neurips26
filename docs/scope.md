# Scope

This repository is a minimal, standalone reproduction package for the TipPFN model in the NeurIPS 2026 paper *In-context learning to predict critical transitions in dynamical systems*.
It depends only on PyTorch, NumPy, safetensors, `huggingface_hub`, PyYAML and pandas (evaluation tables), and implements the behaviour used for the paper, nothing added later.

## What it contains

- **Model**: the row-column transformer with its causal row mask and linear 99-quantile head, and loading of the released weights (`model.safetensors` + `config.json`) from a local folder or the Hugging Face Hub.
- **Inference**: preprocessing of a user time series (RDTC `tanh` transform, median centring and `asinh` scaling of observed features, missing-value handling) and a `predict` entry point for nowcasting and forecasting RDTC, with or without context episodes.
- **Evaluation**: the lead-time windowing, risk scores and AUROC aggregation used for the paper's results, together with a reader for the released evaluation sets.
- **Baselines**: thin adapters that run the baseline methods compared in the paper with the same windowing and scoring. Their code and weights are fetched from the original authors' releases under their own licences.
- **Figures and tables**: scripts under `scripts/figures/` that redraw Figures 1, 4 and 5 and Table 1 from the result tables under `reference/`.
  Figures 4 and 5 can also be recomputed from the released weights and data, and the TipPFN columns of Table 1 with `scripts/make_table1.py --scores` (see [reproduction.md](reproduction.md)).
  Other figures and the appendix tables have no script here.
- **Training**: the training-view construction (episode selection, row budgets, target and feature selection, masking), the quantile loss, the Muon/AdamW optimiser split with warmup and linear decay, and a plain PyTorch training loop. The released checkpoint was taken at step 22,000 of a 200,000-step schedule, so the schedule length and the stopping step are separate settings.
- **Configs**: the paper training recipe, a small CPU smoke configuration and the Table 1 evaluation grid.

## Not in this repository

- The synthetic data generator (prior) used to create the training data. The paper appendix describes it at the level of its distributions; the generated training dataset is released instead.
- Model variants and evaluation changes developed after the paper.
- Code and data for these appendix analyses:
  - the state-only evaluation sets (auxiliary variables driven by the driver state `x`, `y` only) and their regeneration; `configs/eval_sets.yaml` lists only the five released sets, whose auxiliaries are also driven by the forcing and RDTC;
  - the held-out configuration selection;
  - the targeted-ablation evaluations;
  - the baselines at their native window lengths;
  - the cluster bootstrap.
- The weights of the smaller models of the scaling study.
  Their training recipes are here, but the checkpoints are not released; the Hub repo ids in `configs/eval_table1.yaml` are `<hub-org>` placeholders.

## Parity with the paper

Each component is tested against reference outputs generated once with the code used for the paper.
Only small fixtures are part of this repository, under `tests/parity/fixtures/`:

- evaluation items and scores (`eval_units.npz`, `eval_items.npz`, `baseline_scores.json`, `auroc_scores.parquet`, `auroc_cells.csv`): windows of the simulated `v3-systems-bif` set (CC BY 4.0, see [weights_and_data.md](weights_and_data.md)) and of the real TAC (Bonciolini et al., [Dryad](https://doi.org/10.5061/dryad.4cj4k)) and *Daphnia* (Drake and Griffen, [Dryad](https://doi.org/10.5061/dryad.q3p64)) recordings, both CC0 1.0, with the scores and AUROC cells computed from them;
- model and training fixtures (`small_model.npz`, `training_step.npz`, `training_views.npz`): randomly initialised small models and training views drawn from simulated samples.

`examples/data/fig3b_example.npz` is sample 71 of the simulated `v3-systems-bif` set.
