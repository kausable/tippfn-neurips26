"""Download and read the released training shards and evaluation sets.

See ``docs/data_format.md`` for the file formats.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from tippfn.columns import TRAIN_COLUMNS, ColumnLayout
from tippfn.preprocess import PAPER_VIEWS, TrainingViewConfig, build_training_view


def download(
    repo_id: str,
    patterns: list[str] | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Fetch (part of) a dataset repository from the Hugging Face Hub.

    Files are cached locally; repeated calls do not download again. Returns the
    local folder.
    """
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=patterns,
    )
    return Path(path)


# --- training data -----------------------------------------------------------------


@dataclass
class TrainingShard:
    """One training shard: ``values [n, K * T, C]`` and per-sample metadata."""

    values: np.ndarray
    sample_id: np.ndarray
    bifurcation_type: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> TrainingShard:
        with np.load(path) as f:
            columns = tuple(str(c) for c in f["columns"])
            if columns != TRAIN_COLUMNS:
                raise ValueError(f"{path}: unexpected columns {columns}")
            return cls(f["values"], f["sample_id"], f["bifurcation_type"])

    def __len__(self) -> int:
        return len(self.values)


class TrainingViews(IterableDataset):
    """Stream training views from local shards.

    Each raw sample yields ``views_per_sample`` views. Every data-loader worker
    reads its own subset of the shards and keeps its own random streams, seeded
    with ``seed + worker id``; ``sample_idx`` counts the samples a worker has read
    in the current pass. Shards and samples are shuffled per pass.

    Args:
        paths: Shard files.
        views_per_sample: Views per raw sample (8 in the paper).
        seed: Base seed.
        rank, world_size: Split the shards across distributed processes.
        config: View settings; the defaults are the paper's.
        sample_limit: Use only the samples with ``sample_id < sample_limit`` (all
            if ``None``).
    """

    def __init__(
        self,
        paths: list[str | Path],
        views_per_sample: int = 8,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        config: TrainingViewConfig = PAPER_VIEWS,
        sample_limit: int | None = None,
    ):
        super().__init__()
        self.paths = sorted(Path(p) for p in paths)
        self.views_per_sample = views_per_sample
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.config = config
        self.sample_limit = sample_limit
        self.epoch = 0

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        worker, num_workers = (info.id, info.num_workers) if info else (0, 1)
        epoch = self.epoch
        self.epoch += 1
        generator = torch.Generator().manual_seed(self.seed + worker)
        budget_generator = torch.Generator().manual_seed(self.seed + worker + 2**31)
        order = np.random.default_rng([self.seed, epoch])

        paths = self.paths[self.rank :: self.world_size][worker::num_workers]
        sample_idx = 0
        for path in order.permutation(np.array(paths, dtype=object)):
            shard = TrainingShard.load(path)
            keep = np.arange(len(shard))
            if self.sample_limit is not None:
                keep = keep[shard.sample_id < self.sample_limit]
            for i in order.permutation(keep):
                for view_no in range(self.views_per_sample):
                    yield build_training_view(
                        shard.values[i],
                        epoch=epoch,
                        view_no=view_no,
                        sample_idx=sample_idx,
                        generator=generator,
                        budget_generator=budget_generator,
                        config=self.config,
                    )
                sample_idx += 1


# --- evaluation sets ------------------------------------------------------------------


@dataclass
class EvalSet:
    """An evaluation set: episodes concatenated along the rows of ``values``.

    Episode ``i`` is ``values[episode_offsets[i]:episode_offsets[i + 1]]``; the
    other per-episode arrays are indexed by ``i``.
    """

    name: str
    columns: tuple[str, ...]
    values: np.ndarray
    episode_offsets: np.ndarray
    sample_index: np.ndarray
    group: np.ndarray
    is_critical: np.ndarray
    split_role: np.ndarray
    source_kind: np.ndarray
    snippet_id: np.ndarray
    system: np.ndarray
    primary_signal: str
    dynamic_columns: tuple[str, ...]

    @classmethod
    def load(cls, path: str | Path) -> EvalSet:
        with np.load(path) as f:
            return cls(
                name=str(f["name"]),
                columns=tuple(str(c) for c in f["columns"]),
                values=f["values"],
                episode_offsets=f["episode_offsets"],
                sample_index=f["sample_index"],
                group=f["group"],
                is_critical=f["is_critical"],
                split_role=f["split_role"],
                source_kind=f["source_kind"],
                snippet_id=f["snippet_id"],
                system=f["system"],
                primary_signal=str(f["primary_signal"]),
                dynamic_columns=tuple(str(c) for c in f["dynamic_columns"]),
            )

    @property
    def layout(self) -> ColumnLayout:
        return ColumnLayout(self.columns)

    @property
    def num_episodes(self) -> int:
        return len(self.episode_offsets) - 1

    def episode(self, i: int) -> np.ndarray:
        """Rows ``[n, C]`` of episode ``i``, sorted by time."""
        return self.values[self.episode_offsets[i] : self.episode_offsets[i + 1]]

    def episodes_of_sample(self, sample: int) -> np.ndarray:
        """Indices of the episodes of one sample (one draw or recording session)."""
        return np.flatnonzero(self.sample_index == sample)
