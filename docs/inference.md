# Inference

How `tippfn.inference.predict` reads its input and what it returns.

## Weights and device

`from_pretrained(source, revision=None, device="cpu")` loads from a local folder with `model.safetensors` and `config.json`, or downloads from a Hugging Face Hub repo if no such folder exists (about 840 MB, cached after the first download).
It loads onto the CPU unless `device` is given, for example `device="cuda"`.
The quickstart notebook reads the weights location from `TIPPFN_WEIGHTS_DIR` (default: the Hub repo) and picks the GPU if one is available.

## Output scale

`out.quantiles` are the predicted quantiles on the model's `tanh(rdtc / 0.2)` scale, sorted per row.
`out.median` and `out.rdtc_quantiles` are taken from them.
`tippfn.plotting.plot_prediction` plots a prediction against the true RDTC.

## Quantile order

The 99-quantile head does not enforce monotonicity, and its neighbouring levels cross.
`predict` therefore returns the quantiles sorted per row; `out.raw_quantiles` keeps the unsorted network output and `out.crossing` the largest inversion per row.

## Input normalization

TipPFN centres each signal by its median $m$ and maps it to $\operatorname{asinh}((x - m)/s)$, with $s$ the interquartile range, with the statistics computed once over all observed rows of the query window and its context episodes, as in training.
Attention over the query is causal, but these statistics are not: a prediction at observed row $t$ is made with statistics that include the rows after $t$.
The prediction at the last observed row (the nowcast that all risk scores in the paper read) and the forecast rows use only data available at the end of the window.
Every earlier point of a predicted nowcast trajectory has seen later observations through the normalization and is not what an online run that stops at $t$ would produce; for a strictly online value at $t$, call `predict` on the series up to $t$ and read its last observed row.
Forecast rows, whose features are hidden, are excluded from the statistics, and $s = \max(\mathrm{IQR}, 0.01)$ for any non-empty set of finite values.

## Evaluation helpers

`tippfn.evaluation.windowing.unit_items` builds the evaluation items of one setting (context episodes, window, lead time) from an evaluation set, `tippfn.evaluation.scoring.query_scores` turns the predicted quantiles into risk scores, and `tippfn.evaluation.auroc.auroc_table` computes the class-balanced AUROC per cell.
