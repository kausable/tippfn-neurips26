"""Build model input items from episodes: training views and evaluation items.

An item is one padded sequence of ``max_len`` rows: zero or more context episodes
followed by one query episode. Its targets ("actions") are RDTC in slot 0 plus
optional signal columns; the remaining observed columns are features. RDTC is
always masked on query rows; a forecast task additionally masks the signal
targets, and their parallel features, from a cutoff row on.

The random draws (and their order) are those of the code used for the paper, so
that the same seeds reproduce the same items. Training views use two random
streams: ``generator`` for row subsampling, column draws and tasks, and
``budget_generator`` for the column budgets and the number of context episodes
(the paper-time code drew the latter from PyTorch's global generator).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from tippfn.columns import TRAIN_COLUMNS, ColumnLayout
from tippfn.normalize import (
    add_finite_indicator_,
    forward_fill_,
    normalize_,
    zero_nonfinite_,
)

MAX_LEN = 512
MAX_ACTIONS = 16
MAX_FEATURES = 20
QUERY_LENGTH = 192
TRAIN_LAYOUT = ColumnLayout(TRAIN_COLUMNS)


@dataclass(frozen=True)
class Fit:
    """Row budget for a set of episodes; rows are subsampled with stratified jitter.

    ``total_by_count`` maps the number of episodes to an inclusive range for the
    total row count; without an entry the range is ``[min_len * k, max_len * k]``.
    ``total`` fixes the total instead.
    """

    min_len: int
    max_len: int
    total: int | None = None
    total_by_count: dict[int, tuple[int, int]] = field(default_factory=dict)


QUERY_FIT = Fit(min_len=1, max_len=256, total=QUERY_LENGTH)
TRAIN_CONTEXT_FIT = Fit(
    min_len=92,
    max_len=256,
    total_by_count={0: (0, 0), 1: (92, 256), 2: (184, 320), 3: (276, 320)},
)
EVAL_CONTEXT_FIT = Fit(
    min_len=92,
    max_len=256,
    total_by_count={0: (0, 0), 1: (256, 256), 2: (320, 320), 3: (320, 320)},
)


@dataclass(frozen=True)
class TrainingViewConfig:
    """Training-view settings of the paper run."""

    action_budget_ratios: tuple[float, ...] = (
        1.0, 0.95, 0.90, 0.86, 0.82, 0.78, 0.74, 0.70,
        0.67, 0.64, 0.61, 0.58, 0.55, 0.52, 0.49, 0.46,
    )  # fmt: skip
    feature_budget_ratios: tuple[float, ...] = (
        1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79, 0.76, 0.73,
        0.70, 0.67, 0.64, 0.61, 0.58, 0.55, 0.52, 0.49, 0.46, 0.43,
    )  # fmt: skip
    context_count_ratios: tuple[float, ...] = (0.2, 0.3, 0.3, 0.2)
    task_probs: tuple[float, float] = (0.5, 0.5)  # (none, forecast)
    forecast_range: tuple[float, float] = (0.2, 0.4)
    context_fit: Fit = TRAIN_CONTEXT_FIT
    query_fit: Fit = QUERY_FIT


PAPER_VIEWS = TrainingViewConfig()


# --- random draws ---------------------------------------------------------------


def _categorical(ratios: tuple[float, ...], generator: torch.Generator) -> int:
    """Index drawn with probabilities proportional to ``ratios``."""
    probs = torch.tensor(ratios, dtype=torch.float32)
    probs = probs / probs.sum()
    probs = probs / probs.sum(-1, keepdim=True)
    return int(torch.multinomial(probs, 1, True, generator=generator))


def _uniform_int(lo: int, hi: int, generator: torch.Generator) -> int:
    if hi <= lo:
        return lo
    return int(torch.randint(lo, hi + 1, (1,), generator=generator))


def _deterministic_subset(n_pool: int, n: int, seed: int) -> list[int]:
    perm = torch.randperm(n_pool, generator=torch.Generator().manual_seed(seed))
    chosen = set(perm[:n].tolist())
    return [i for i in range(n_pool) if i in chosen]


def _episode_seed(epoch: int, view_no: int, sample_idx: int, role_salt: int) -> int:
    phase = epoch + view_no
    seed = (phase * 1_000_003) ^ (view_no * 1_000_033) ^ (sample_idx * 1_000_037)
    return (seed ^ role_salt) & 0x7FFF_FFFF


# --- row budgets ------------------------------------------------------------------


def _allocate(
    total: int, mins: list[int], maxs: list[int], generator: torch.Generator
) -> list[int]:
    mins = [max(1, m) for m in mins]
    maxs = [max(lo, hi) for lo, hi in zip(mins, maxs, strict=True)]
    remaining = min(max(total, sum(mins)), sum(maxs)) - sum(mins)
    out = list(mins)
    cap = [hi - lo for lo, hi in zip(mins, maxs, strict=True)]
    while remaining > 0:
        choices = [i for i, c in enumerate(cap) if c > 0]
        if not choices:
            break
        i = choices[int(torch.randint(0, len(choices), (1,), generator=generator))]
        add = _uniform_int(1, min(cap[i], remaining), generator)
        out[i] += add
        cap[i] -= add
        remaining -= add
    return out


def _subsample(rows: Tensor, m: int, generator: torch.Generator) -> Tensor:
    """Keep ``m`` of the episode's rows: both endpoints plus one jittered row per
    equal-width stratum of the interior."""
    n = len(rows)
    m = max(1, min(m, n))
    if m >= n:
        return rows
    if m >= 2:
        inner = m - 2
        if inner <= 0:
            idx = torch.tensor([0, n - 1])
        else:
            starts = torch.floor(torch.arange(inner) * (n - 2) / inner).long()
            ends = torch.floor(torch.arange(1, inner + 1) * (n - 2) / inner).long()
            widths = torch.clamp(ends - starts, min=1)
            offsets = (torch.rand(inner, generator=generator) * widths).long()
            inner_idx = torch.clamp(starts + offsets + 1, min=1, max=n - 2)
            idx = torch.cat([torch.tensor([0]), inner_idx, torch.tensor([n - 1])])
    else:
        starts = torch.floor(torch.arange(m) * n / m).long()
        ends = torch.floor(torch.arange(1, m + 1) * n / m).long()
        widths = torch.clamp(ends - starts, min=1)
        offsets = (torch.rand(m, generator=generator) * widths).long()
        idx = torch.clamp(starts + offsets, min=0, max=n - 1)
    idx = torch.unique(idx, sorted=True)
    if len(idx) > m:
        idx = idx[:m]
    elif len(idx) < m:
        free = torch.ones(n, dtype=torch.bool)
        free[idx] = False
        missing = torch.where(free)[0][: m - len(idx)]
        idx = torch.sort(torch.cat([idx, missing])).values
    return rows[idx]


def _fit(episodes: list[Tensor], fit: Fit, generator: torch.Generator) -> list[Tensor]:
    k = len(episodes)
    if fit.total is not None:
        total = fit.total
    else:
        lo, hi = fit.total_by_count.get(k, (fit.min_len * k, fit.max_len * k))
        total = _uniform_int(lo, hi, generator)
    mins = [min(fit.min_len, len(ep)) for ep in episodes]
    maxs = [min(fit.max_len, len(ep)) for ep in episodes]
    lengths = _allocate(total, mins, maxs, generator)
    return [
        _subsample(ep, m, generator) for ep, m in zip(episodes, lengths, strict=True)
    ]


# --- item assembly ------------------------------------------------------------------


def _minmax(values: Tensor) -> Tensor:
    lo, hi = values.min(), values.max()
    if torch.isclose(lo, hi):
        return torch.zeros_like(values)
    return (values - lo) / (hi - lo) * 2.0 - 1.0


def _split_episodes(episode_ids: Tensor) -> list[Tensor]:
    """Row indices of each episode, in order of first appearance."""
    ids = episode_ids.long()
    order = list(dict.fromkeys(ids.tolist()))
    return [torch.where(ids == e)[0] for e in order]


def _assemble(
    data: Tensor,
    layout: ColumnLayout,
    action_cols: list[int],
    feature_cols: list[int],
    context: list[Tensor],
    query: Tensor,
    max_len: int,
) -> dict[str, Tensor]:
    rows = torch.cat([*context, query])
    n = len(rows)
    if n > max_len:
        raise ValueError(f"item has {n} rows, more than max_len={max_len}")
    payload = torch.tensor(layout.payload)
    sel = data[rows]
    item = {
        "ids": torch.zeros(max_len, 2),
        "actions": torch.zeros(max_len, MAX_ACTIONS),
        "features": torch.zeros(max_len, MAX_FEATURES),
        "mask": torch.zeros(max_len, MAX_ACTIONS, dtype=torch.bool),
        "valid_mask": torch.zeros(max_len, dtype=torch.bool),
        "is_context_row": torch.zeros(max_len, dtype=torch.bool),
        "action_column_indices": torch.full((MAX_ACTIONS,), -1, dtype=torch.long),
        "feature_column_indices": torch.full((MAX_FEATURES,), -1, dtype=torch.long),
    }
    item["ids"][:n, 0] = _minmax(sel[:, layout.episode_col])
    item["ids"][:n, 1] = _minmax(sel[:, layout.time_col])
    item["actions"][:n, : len(action_cols)] = sel[:, payload[action_cols]]
    if feature_cols:
        item["features"][:n, : len(feature_cols)] = sel[:, payload[feature_cols]]
    item["valid_mask"][:n] = True
    item["is_context_row"][: n - len(query)] = True
    item["action_column_indices"][: len(action_cols)] = torch.tensor(action_cols)
    item["feature_column_indices"][: len(feature_cols)] = torch.tensor(
        feature_cols, dtype=torch.long
    )
    return item


def _mask_query(
    item: dict[str, Tensor],
    query_len: int,
    num_actions: int,
    num_features: int,
    task_slots: list[int],
    forecast_range: tuple[float, float] | None,
    generator: torch.Generator,
) -> None:
    """Mask RDTC on all query rows and, for a forecast task, ``task_slots`` from a
    cutoff row on; features are hidden on rows where a signal target is masked."""
    n = int(item["valid_mask"].sum())
    start = n - query_len
    mask = item["mask"][start:n]
    mask[:, 0] = True
    if forecast_range is not None and task_slots:
        lo, hi = forecast_range
        frac = lo + (hi - lo) * torch.rand((), generator=generator).item()
        cutoff = min(max(int(np.ceil(query_len * frac)), 0), query_len)
        mask[min(cutoff, query_len - 1) :, task_slots] = True
    triggers = list(range(1, num_actions))
    if triggers and num_features > 0:
        hidden = mask[:, triggers].any(dim=1)
        item["features"][start:n][hidden, :num_features] = float("nan")


def build_training_view(
    values: Tensor,
    *,
    epoch: int,
    view_no: int,
    sample_idx: int,
    generator: torch.Generator,
    budget_generator: torch.Generator,
    config: TrainingViewConfig = PAPER_VIEWS,
    max_len: int = MAX_LEN,
) -> dict[str, Tensor]:
    """Turn one raw training sample into one training view.

    Args:
        values: ``[K * T, C]`` rows of one sample, columns as in
            :data:`tippfn.columns.TRAIN_COLUMNS`.
        epoch, view_no, sample_idx: Select the context and query episodes
            deterministically.
        generator, budget_generator: Random streams (see module docstring).
        config: View settings; the defaults are the paper's.
        max_len: Padded sequence length.

    Returns:
        Model inputs for one item (see :class:`tippfn.model.TipPFN`).
    """
    layout = TRAIN_LAYOUT
    data = torch.as_tensor(values, dtype=torch.float32)
    rdtc = layout.rdtc
    num_payload = len(layout.payload)

    # Targets: RDTC plus a random number of signals (x, y, dynamic_*).
    budget = _categorical(config.action_budget_ratios, budget_generator) + 1
    budget = min(budget, MAX_ACTIONS)
    action_cols = [rdtc]
    if budget > 1:
        pool = [c for c in range(num_payload) if c != rdtc]
        perm = torch.randperm(len(pool), generator=generator).tolist()
        action_cols += [pool[i] for i in perm[: budget - 1]]

    # Features: a random number of the remaining columns.
    budget = _categorical(config.feature_budget_ratios, budget_generator) + 1
    budget = min(budget, MAX_FEATURES)
    pool = [c for c in range(num_payload) if c not in action_cols]
    feature_cols = []
    if pool:
        perm = torch.randperm(len(pool), generator=generator).tolist()
        feature_cols = [pool[i] for i in perm[:budget]]

    # Episodes: context first, then one query episode from the rest.
    episodes = _split_episodes(data[:, layout.episode_col])
    num_context = _categorical(config.context_count_ratios, budget_generator)
    num_context = min(num_context, len(episodes))
    picked = _deterministic_subset(
        len(episodes), num_context, _episode_seed(epoch, view_no, sample_idx, 1)
    )
    context = [episodes[i] for i in picked]
    rest = [ep for i, ep in enumerate(episodes) if i not in picked]
    if not rest:
        raise ValueError("no episode left for the query")
    query_idx = _deterministic_subset(
        len(rest), 1, _episode_seed(epoch, view_no, sample_idx, 2)
    )
    query = rest[query_idx[0]]

    # Row budgets: query first, then context.
    (query,) = _fit([query], config.query_fit, generator)
    if context:
        context = _fit(context, config.context_fit, generator)

    item = _assemble(data, layout, action_cols, feature_cols, context, query, max_len)

    # Task: none or forecast (on the dynamic_* targets), drawn per sample.
    probs = torch.tensor(config.task_probs, dtype=torch.float64)
    draws = torch.multinomial(
        probs / probs.sum(), num_samples=1, replacement=True, generator=generator
    )
    # Per-episode assignment of the drawn tasks; with a single query episode the
    # result is always the first draw, but the draw advances the stream.
    torch.randint(0, len(draws), (1,), generator=generator)
    forecast = int(draws[0]) == 1
    dynamic = set(layout.dynamic)
    task_slots = [s for s, c in enumerate(action_cols) if c in dynamic]
    _mask_query(
        item,
        len(query),
        len(action_cols),
        len(feature_cols),
        task_slots,
        config.forecast_range if forecast else None,
        generator,
    )

    actions, features = item["actions"], item["features"]
    normalize_(
        actions,
        features,
        item["mask"],
        item["valid_mask"],
        len(action_cols),
        len(feature_cols),
        fallback="identity",
    )
    add_finite_indicator_(
        actions, features, item["valid_mask"], len(action_cols), len(feature_cols)
    )
    for tensor in (actions, features):
        forward_fill_(tensor, nan_only=True)
        zero_nonfinite_(tensor)
    return item


# --- evaluation items -------------------------------------------------------------


def extend_query(
    window: np.ndarray, layout: ColumnLayout, window_size: int, query_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shift the query window's time to start at 0 and append forecast rows.

    ``max(window_size, query_length) - window_size`` rows are appended, with zero
    values and times continuing at the window's last time step.

    Returns:
        The query rows and a boolean flag per row marking the appended rows.
    """
    rows = np.asarray(window, dtype=np.float32).copy()
    t = layout.time_col
    if len(rows):
        rows[:, t] = rows[:, t] - float(rows[0, t])
    extra = max(0, max(window_size, query_length) - window_size)
    dt = float(rows[-1, t] - rows[-2, t]) if len(rows) > 1 else 1.0
    if not np.isfinite(dt) or dt == 0.0:
        dt = 1.0
    current = float(rows[-1, t]) if len(rows) else 0.0
    future = np.zeros((extra, rows.shape[1]), dtype=np.float32)
    for i in range(extra):
        current = float(current + dt)
        future[i, t] = current
    future[:, layout.episode_col] = rows[0, layout.episode_col] if len(rows) else 0.0
    is_future = np.r_[np.zeros(len(rows), bool), np.ones(extra, bool)]
    return np.concatenate([rows, future]), is_future


def build_eval_item(
    context: list[np.ndarray],
    query: np.ndarray,
    is_future: np.ndarray,
    layout: ColumnLayout,
    target_columns: list[str],
    feature_columns: list[str],
    *,
    synthetic: bool,
    window_size: int,
    query_length: int = QUERY_LENGTH,
    seed: int,
    max_len: int = MAX_LEN,
    context_rdtc_tanh: bool = True,
) -> dict[str, Tensor]:
    """Build one evaluation item from prepared context episodes and a query.

    Args:
        context: Rows ``[n_i, C]`` of each context episode.
        query: Query rows ``[n, C]`` from :func:`extend_query`.
        is_future: ``[n]`` flags of the appended forecast rows.
        layout: Column layout of the rows.
        target_columns: RDTC and optionally one signal column to predict.
        feature_columns: Observed feature columns.
        synthetic: Synthetic sets: the context episodes and the query are
            subsampled to the paper's row budgets, all targets are masked
            after the query window, missing values are forward-filled, and the
            normalisation statistics fall back to identity. Real-world sets:
            rows are used as given, only RDTC is predicted, features are hidden
            on the forecast rows, and the statistics fall back to all valid
            rows. Hidden forecast feature placeholders are excluded from the
            normalisation fit before the masked slots are zero-filled.
        window_size: Nominal query window length.
        query_length: Nominal query length passed to :func:`extend_query`;
            synthetic items mask the signal targets from row
            ``ceil(n * window_size / query_length)`` of the ``n`` query rows on.
        seed: Seed of the row subsampling of synthetic items.
        max_len: Padded sequence length.
        context_rdtc_tanh: Apply the training RDTC transform to context labels.
            False passes raw RDTC labels, as in the paper's SWEC-iEEG evaluation.

    Returns:
        Model inputs for one item plus ``is_future_row [max_len]``.
    """
    episodes = [np.asarray(ep, dtype=np.float32).copy() for ep in context]
    episodes.append(np.asarray(query, dtype=np.float32).copy())
    for i, ep in enumerate(episodes):
        ep[:, layout.episode_col] = float(i)
    data = torch.from_numpy(np.concatenate(episodes))
    bounds = np.cumsum([0, *(len(ep) for ep in episodes)])
    rows = [torch.arange(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    ctx_rows, query_rows = rows[:-1], rows[-1]

    rdtc = layout.rdtc
    action_cols = layout.payload_indices(target_columns)
    action_cols.remove(rdtc)
    action_cols = [rdtc, *action_cols]
    feature_cols = layout.payload_indices(feature_columns)
    if set(feature_cols) & set(action_cols):
        raise ValueError("a column cannot be both a target and a feature")
    if not synthetic and len(action_cols) > 1:
        raise ValueError("real-world items predict RDTC only")

    generator = torch.Generator().manual_seed(seed)
    if synthetic:
        (query_rows,) = _fit([query_rows], QUERY_FIT, generator)
        if ctx_rows:
            ctx_rows = _fit(ctx_rows, EVAL_CONTEXT_FIT, generator)

    item = _assemble(
        data, layout, action_cols, feature_cols, ctx_rows, query_rows, max_len
    )
    num_actions, num_features = len(action_cols), len(feature_cols)
    forecast_range = None
    if synthetic:
        # Draw of the (single) forecast task; it only advances the stream.
        torch.multinomial(
            torch.ones(1, dtype=torch.float64), 1, True, generator=generator
        )
        cutoff = float(window_size) / float(max(query_length, 1))
        forecast_range = (cutoff, cutoff)
    _mask_query(
        item,
        len(query_rows),
        num_actions,
        num_features,
        list(range(num_actions)),
        forecast_range,
        generator,
    )

    actions, features = item["actions"], item["features"]
    raw_context_rdtc = (
        actions[item["is_context_row"], 0].clone() if not context_rdtc_tanh else None
    )
    n = int(item["valid_mask"].sum())
    future = torch.zeros(max_len, dtype=torch.bool)
    future[n - len(query_rows) : n] = torch.from_numpy(np.asarray(is_future, bool))
    if not synthetic:
        # Hidden forecast features must not enter the median/IQR fit.
        features[future, :num_features] = float("nan")
    normalize_(
        actions,
        features,
        item["mask"],
        item["valid_mask"],
        num_actions,
        num_features,
        fallback="identity" if synthetic else "all_valid",
    )

    if raw_context_rdtc is not None:
        actions[item["is_context_row"], 0] = raw_context_rdtc

    if synthetic:
        add_finite_indicator_(
            actions, features, item["valid_mask"], num_actions, num_features
        )
        forward_fill_(actions)
        forward_fill_(features)
    else:
        item["mask"][future, 1:num_actions] = True
    for tensor in (item["ids"], actions, features):
        zero_nonfinite_(tensor)
    item["is_future_row"] = future
    return item
