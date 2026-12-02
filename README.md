<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kausable-logo-dark.svg">
  <img src="docs/assets/kausable-logo-light.svg" alt="kausable" width="140">
</picture>

<h1>TipPFN: In-context learning to predict critical transitions in dynamical systems</h1>

<p>
<b>Yunus&nbsp;Sevinchan</b><sup>1*</sup> &middot;
<b>Juan&nbsp;Nathaniel</b><sup>2*</sup> &middot;
<b>Kai&nbsp;Ueltzhöffer</b><sup>1*</sup> &middot;
<b>Carla&nbsp;Roesch</b><sup>3*</sup> &middot;
<b>Vaios&nbsp;Laschos</b><sup>1*</sup> &middot;
<b>Tobias&nbsp;Weber</b><sup>1</sup> &middot;
<b>Hang&nbsp;Fan</b><sup>2</sup> &middot;
<b>Gregor&nbsp;Ramien</b><sup>1</sup> &middot;
<b>Johannes&nbsp;Haux</b><sup>1</sup> &middot;
<b>Pierre&nbsp;Gentine</b><sup>2</sup> &middot;
<b>Benjamin&nbsp;Herdeanu</b><sup>1*</sup>
</p>

<p>
<sup>1</sup>kausable, Heidelberg, Germany &nbsp;&nbsp;
<sup>2</sup>Columbia University, New York, USA &nbsp;&nbsp;
<sup>3</sup>University of Edinburgh, UK
<br/>
<sup>*</sup><i>Equal contribution</i>
</p>

<h3>TipPFN code, weights and data &middot; NeurIPS 2026</h3>

<a href="https://openreview.net/forum?id=24hX13I66G"><img src="https://img.shields.io/badge/NeurIPS-2026-68448b" alt="NeurIPS 2026"/></a>
<a href="https://arxiv.org/abs/2605.12308"><img src="https://img.shields.io/badge/arXiv-2605.12308-b31b1b.svg" alt="arXiv"/></a>
<a href="https://huggingface.co/collections/kausable/tippfn-neurips-2026-6af067d422e8aefe322fccae"><img src="https://img.shields.io/badge/Weights%20%26%20data-Hugging%20Face-ffd21e" alt="Hugging Face collection"/></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License"/></a>

</div>

## Highlights

- **In-context early warning.** TipPFN conditions on a few related episodes of the system under study, without retraining, and also works zero-shot.
- **Trained on synthetic data only.** The training data come from canonical bifurcation scenarios coupled to diverse, randomized stochastic dynamics.
- **Generalizes beyond its training regimes.** The paper evaluates TipPFN on unseen tipping regimes, including rate-induced tipping, on sim-to-real examples and on real-world observations.

## How TipPFN works

TipPFN is a prior-data fitted network that infers how close a dynamical system is to a critical transition.
Given an observed time series, and optionally a few related episodes as context, it predicts quantiles of the relative distance to criticality (RDTC) at every time step, for the observed window (nowcast) and beyond it (forecast).

![Overview of TipPFN](docs/assets/tippfn_overview.png)

> **Figure 2 of the paper.** **(a)** Tipping classes. **(b)** The TipBox-driven prior. **(c)** The in-context task. **(d)** Training and inference.

Critical transitions arise through bifurcations, noise or a forcing that changes too fast for the system to follow **(a)**.
TipPFN is trained only on bifurcation-induced tipping: each training sample embeds a canonical tipping system, driven towards its critical point, into a randomly wired network of auxiliary stochastic dynamics **(b)**.
From these simulations, training tasks are built as tables of context episodes with known RDTC and a query episode whose RDTC is to be predicted, both within the observed window and beyond it **(c)**.
The transformer learns to solve these tasks in context; at inference it reads real data, with or without context episodes, and its predicted RDTC serves as an early-warning signal **(d)**.

### RDTC

The prediction target is the relative distance to criticality,

```math
\Lambda(t) = 1 - \tilde\lambda(t),
```

where $`\tilde\lambda`$ is the system's forcing parameter, rescaled so that 0 marks the stable regime and 1 the bifurcation point.
RDTC is 1 in the stable regime, reaches 0 at the critical point and becomes negative once the system has passed it.
Unlike a single "will it tip" label, it is defined at every time step and does not depend on noise or on a threshold for when a transition counts as observed, which makes it a dense, well-posed training signal.
At inference, a low predicted RDTC is an early warning; TipPFN predicts 99 quantiles of it per time step.

![TipPFN task: a query window, context episodes and the predicted RDTC](docs/assets/tippfn_task.png)

> **Figure 3 of the paper.** **(a)** A multivariate time series approaching a transition at $`t_\mathrm{crit}`$, with its RDTC $`\Lambda`$ and observation windows that end $`\Delta`$ steps before $`t_\mathrm{crit}`$.
>
> **(b)** A query window of $`W = 128`$ steps with two context episodes, one that tips (red) and one that does not (blue). TipPFN conditions on the context and the observed window and predicts the RDTC; risk scores such as `nc:1-med` (nowcast) and `fc:1-med` (forecast) are read from that prediction.

## Install

Requires Python 3.12.
With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/kausable/tippfn-neurips26
cd tippfn-neurips26
uv sync
```

Or with pip, as a package:

```bash
pip install git+https://github.com/kausable/tippfn-neurips26
```

## Quickstart

Load the weights and predict RDTC quantiles for the example of Figure 3b, without and with context.

```python
import numpy as np
from tippfn import from_pretrained
from tippfn.inference import predict

model = from_pretrained("kausable/tippfn-neurips26")  # Hub repo or local folder; device="cuda" for a GPU

example = np.load("examples/data/fig3b_example.npz")  # shipped with the repository; run from its root
columns = [str(c) for c in example["columns"]]  # time, x, y, dynamic_0 ... dynamic_13
query = example["query"]  # [128, 17]: the observed window
context = [example["context_0"], example["context_1"]]  # same columns plus their known RDTC

out = predict(model, query, columns, horizon=64)  # zero-shot
out = predict(model, query, columns, context=context, horizon=64)
out.median  # RDTC median for the 128 observed and 64 forecast rows
```

[examples/quickstart.py](examples/quickstart.py) is a marimo notebook that runs the released model on the example of Figure 3b, a predator-prey system approaching a transcritical bifurcation, and plots the nowcast and forecast against the true RDTC.
It downloads the weights on the first run (about 840 MB) and runs on a laptop CPU in about 5 s.

```bash
uv run --extra figures --with marimo marimo edit examples/quickstart.py
```

[docs/inference.md](docs/inference.md) describes the output scale, the quantile order and the input normalization.

## Weights and data

The model weights, the evaluation and training sets and the retrained baselines are in the [Hugging Face collection](https://huggingface.co/collections/kausable/tippfn-neurips-2026-6af067d422e8aefe322fccae).
[docs/weights_and_data.md](docs/weights_and_data.md) lists every asset with its location and licence, and [docs/data_format.md](docs/data_format.md) describes the file formats.

## Reproducing the paper

```bash
# TipPFN columns of Table 1 from the paper's cells
uv run python scripts/make_table1.py
# one evaluation run of the released weights on the TAC set
uv run python scripts/evaluate.py --run tac --data tac --weights kausable/tippfn-neurips26 --out scores/tac.parquet
```

`scripts/figures/` redraws Figure 1, Table 1 and Figures 4 and 5 from the result tables in `reference/`.
[docs/reproduction.md](docs/reproduction.md) lists the paper results this repository reproduces (Table 1 and Figures 1, 4 and 5; see [docs/scope.md](docs/scope.md)) with their commands and expected numbers, covers the baselines (EWS, Bury et al., Zhuge et al., Huang et al., TabPFN 2.6) and training, and shows how to score another method or new data on the paper's evaluation items.

The auxiliary columns of the synthetic data carry information about the forcing that univariate baselines don't read; see [docs/data_format.md](docs/data_format.md#auxiliary-columns-of-the-synthetic-data).

## Documentation

- [docs/reproduction.md](docs/reproduction.md): reproducing each paper result, baselines, training and tests.
- [docs/inference.md](docs/inference.md): output scale, quantile order and input normalization.
- [docs/weights_and_data.md](docs/weights_and_data.md): released weights and data, with locations and licences.
- [docs/data_format.md](docs/data_format.md): evaluation and training data formats.
- [docs/swec.md](docs/swec.md): building the SWEC-iEEG evaluation set.
- [docs/scope.md](docs/scope.md): what this repository contains and what it doesn't.

## Citation

If you use TipPFN, please cite:

```bibtex
@inproceedings{sevinchan2026tippfn,
  title     = {In-context learning to predict critical transitions in dynamical systems},
  author    = {Sevinchan, Yunus and Nathaniel, Juan and Ueltzh{\"o}ffer, Kai and Roesch, Carla and Laschos, Vaios and Weber, Tobias and Fan, Hang and Ramien, Gregor and Haux, Johannes and Gentine, Pierre and Herdeanu, Benjamin},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2605.12308},
  archivePrefix = {arXiv}
}
```

## License

The code in this repository is licensed under Apache-2.0.
The weights and datasets carry the licences listed in [docs/weights_and_data.md](docs/weights_and_data.md).
The baselines' weights are downloaded from their authors' releases at run time and remain under their own licences, listed in [docs/reproduction.md](docs/reproduction.md#baselines).
