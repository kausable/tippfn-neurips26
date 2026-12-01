# Data format

The training data and the evaluation sets are plain NumPy `.npz` files.
They can be read with `numpy.load` alone; `tippfn.data` wraps them (`TrainingShard`, `EvalSet`) and `tippfn.data.download` fetches them from the Hugging Face Hub with a local cache.

## Conventions shared by all files

- `values` holds float32 rows; `columns` names its columns.
- Two columns identify a row: `episode_id` (episode within a sample) and `time`.
  All other columns are the *payload*.
- `rel_distance_to_crit` is the relative distance to the critical point (RDTC) of the system at that time step: it decreases towards 0 as the system approaches its bifurcation and is negative after crossing it.
  It is the prediction target, so it is part of the payload but never an input feature.
- The other payload columns are observed signals.
- **The column order is part of the format.**
  The preprocessing lays out target and feature columns in payload order, as the code used for the paper did; reordering columns changes which model slot a column lands in.
- Missing values are NaN.
- A *sample* is one draw of a system (synthetic data) or one recording session (real-world data); context episodes are always taken from the same sample as the query episode.

## Training shards

The training data are 167 shards, `sde-tipping-v2-train-shard_XXXX.npz`, 274,488 samples in total, each sample one draw of a stochastic dynamical system with K = 4 episodes of T = 256 steps.

| Key | Shape, dtype | Content |
|---|---|---|
| `values` | `[n, K·T, 19]` float32 | rows of each sample, episodes one after another |
| `columns` | `[19]` str | `episode_id, time, rel_distance_to_crit, x, y, dynamic_0, …, dynamic_13` |
| `sample_id` | `[n]` int64 | global sample index |
| `bifurcation_type` | `[n]` str | `fold`, `hopf` or `transcritical` |
| `episodes_per_sample` | scalar int64 | K = 4 |
| `steps_per_episode` | scalar int64 | T = 256 |

`x`, `y` and `dynamic_0` to `dynamic_13` are signals of the simulated system.
The training-view builder (`tippfn.preprocess.build_training_view`) draws targets from `x`, `y` and `dynamic_*` and features from the remaining columns.
No deduplication step is applied; a byte-level check of all 274,488 samples, 167 shard files and 1,097,952 episodes found no duplicates.

### Auxiliary columns of the synthetic data

In the training shards and in the synthetic evaluation sets, `dynamic_0` to `dynamic_13` are 14 auxiliary variables simulated alongside the driver.
They are driven by four external inputs: the driver state `x` and `y`, the forcing parameter $\lambda$ and the RDTC target `rel_distance_to_crit`.
Each input is connected to each auxiliary variable with probability 0.8.
In the canonical and b-tipping sets (`v3-synth`, `v3-systems-bif`; the `B-*` rows of Table 1), RDTC $= 1 - \tilde\lambda$, with $\tilde\lambda$ the normalised forcing parameter, so the auxiliary columns carry a noisy, filtered readout of the forcing level.
Methods that read the auxiliary columns (TipPFN, and TabPFN with 16 features, as in Table 1) therefore receive information about the forcing that the univariate baselines (EWS, Bury et al., Huang et al.), which read only `x`, do not; Zhuge et al. reads the control parameter itself (see [reproduction.md](reproduction.md#baselines)).
The paper's appendix reports results on synthetic sets regenerated with the auxiliary variables driven by `x` and `y` only; the released sets are the ones described here.

## Evaluation sets

One file per set: `v3-synth.npz`, `v3-systems-bif.npz`, `v3-systems-rate.npz` (synthetic), `tac.npz` (thermoacoustic combustor) and `daphnia.npz` (*Daphnia* population extinction), in the Hugging Face dataset repo `kausable/tippfn-neurips26-eval`.
The set names, the repo and its revision are listed in `configs/eval_sets.yaml`; `scripts/evaluate.py --data <name>` downloads a set by name.
`scripts/swec_preprocess.py` builds `swec.npz` from the recordings on the SWEC-ETHZ dataset page (see [swec.md](swec.md)).

Episodes are concatenated along the rows of `values`; episode `i` is `values[episode_offsets[i]:episode_offsets[i + 1]]`, its rows sorted by time.
Episodes are sorted by sample, then by `episode_id`.

| Key | Shape, dtype | Content |
|---|---|---|
| `name` | scalar str | set name |
| `columns` | `[C]` str | column names (see below) |
| `values` | `[R, C]` float32 | rows of all episodes |
| `episode_offsets` | `[N + 1]` int64 | row offsets of the N episodes |
| `sample_index` | `[N]` int64 | sample the episode belongs to |
| `group` | `[N]` str | label group: `critical`, or a non-critical group such as `noncritical`, `nc_flat`, `nc_baseline`; empty if unknown |
| `is_critical` | `[N]` bool | whether the episode crosses its critical point |
| `split_role` | `[N]` str | `query` (evaluated), `context` (context only) or `ablation` |
| `source_kind` | `[N]` str | `real` or `synthetic` for real-world sets, else empty |
| `snippet_id` | `[N]` str | recording the episode was cut from, if several episodes share one; else empty |
| `system` | `[N]` str | system name (synthetic sets) or set name |
| `primary_signal` | scalar str | main observed signal: `x` for synthetic sets |
| `dynamic_columns` | `[D]` str | columns holding the system's state variables |

Columns:

- synthetic sets: `episode_id, time, dynamic_0, …, dynamic_13, x, y, rel_distance_to_crit` (1,024 samples of 8 episodes × 256 steps each; Table 1 evaluates the first 128; for the auxiliary columns `dynamic_*` see [above](#auxiliary-columns-of-the-synthetic-data));
- `tac`: `episode_id, time, rel_distance_to_crit, amplitude, amplitude_mic2, amplitude_mic3, amplitude_mic4` (one session, 160 episodes);
- `daphnia`: `episode_id, time, rel_distance_to_crit, population` (one session, 260 episodes).

For the real-world sets, RDTC is defined from the observed transition (TAC: the Hopf point of the ramp; *Daphnia*: the extinction day), and `group` distinguishes episodes that approach the transition (`critical`) from baselines and controls.
`group` takes precedence over the RDTC values when deciding whether an evaluation query is critical; without a group, an episode counts as critical if its minimum RDTC is below 0.05.
