# Weights and data

All assets released with the paper, where to get them and their licences.
The Hugging Face repos are grouped in the [TipPFN NeurIPS 2026 collection](https://huggingface.co/collections/kausable/tippfn-neurips-2026-6af067d422e8aefe322fccae).

| Asset | Where | Licence |
|---|---|---|
| TipPFN checkpoint (210.7M parameters) | [`kausable/tippfn-neurips26`](https://huggingface.co/kausable/tippfn-neurips26) | Apache-2.0 |
| Evaluation sets: canonical, semi-real b- and r-tipping, TAC, DaphniaExt | [`kausable/tippfn-neurips26-eval`](https://huggingface.co/datasets/kausable/tippfn-neurips26-eval) | CC BY 4.0; real TAC and *Daphnia* episodes CC0 1.0 |
| Training data (274,488 simulated samples, about 21 GB) | [`kausable/tippfn-neurips26-train`](https://huggingface.co/datasets/kausable/tippfn-neurips26-train) | CC BY 4.0 |
| Bury et al. classifiers retrained on the TipPFN training data | [`kausable/tippfn-neurips26-bury-retrained`](https://huggingface.co/kausable/tippfn-neurips26-bury-retrained) | CC BY-NC-SA 4.0, as the upstream training code |
| Huang et al. classifier, trained with the authors' code and data | [`kausable/tippfn-neurips26-huang`](https://huggingface.co/kausable/tippfn-neurips26-huang) | CC BY 4.0 |
| SWEC-iEEG evaluation set | built from the [SWEC-ETHZ recordings](http://ieeg-swez.ethz.ch/) with `scripts/swec_preprocess.py` ([swec.md](swec.md)) | dataset terms (research and education) |
| Zero-shot series of Figure 5 | Grziwotz et al. (2023) compilation, [Zenodo 7379358](https://zenodo.org/records/7379358); AMOC transports from [RAPID](https://rapid.ac.uk/)[^rapid] | upstream terms |
| Result tables behind the paper's figures and tables | [`reference/`](../reference) | Apache-2.0 |
| Synthetic data generator | [TipBox](https://github.com/juannat7/tipbox) | see TipBox |

The file formats are described in [data_format.md](data_format.md).

`from_pretrained` takes a Hub repo or a local folder, and `scripts/evaluate.py --data <name>` downloads an evaluation set by name (`configs/eval_sets.yaml` pins each file's SHA-256).
The original weights of the baselines (Bury et al., Zhuge et al., TabPFN 2.6) are fetched from their authors' releases at run time; their sources and licences are in [reproduction.md](reproduction.md#baselines).

[^rapid]: Data from the RAPID AMOC observing project is funded by the Natural Environment Research Council, U.S. National Science Foundation (NSF) with support from NOAA. They are freely available from https://rapid.ac.uk/.
