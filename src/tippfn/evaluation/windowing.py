"""Lead-time windows, query and context episode choice for the paper's evaluation.

For a query episode and a lead time ``delta``, the model sees a window of
``window_size`` rows that ends ``delta`` steps before the episode's anchor:

* critical episodes are anchored at the row of smallest ``|RDTC|``; the window
  start is clipped at the episode start, so the window can be shorter;
* non-critical episodes get one random anchor per episode, shared by all lead
  times of the sweep, chosen such that a full window fits for every lead time
  if possible.

A (episode, delta) pair whose window end falls outside the episode is
infeasible and skipped. The random choices use the seeds and the call order of
the code used for the paper, so that the paper's evaluation items are
reproduced exactly.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from torch import Tensor

from tippfn.columns import RDTC
from tippfn.data import EvalSet
from tippfn.preprocess import QUERY_LENGTH, build_eval_item, extend_query

CRITICAL_RDTC = 0.05


def hash_seed(base_seed: int, sample: int, key: str) -> int:
    """Deterministic 31-bit seed derived from a base seed, a sample and a key."""
    raw = f"{base_seed}|{sample}|{key}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0x7FFF_FFFF


@dataclass(frozen=True)
class Window:
    """Query window ``rows[start : end + 1]``; ``start = end = -1`` if infeasible."""

    start: int
    end: int
    anchor: int
    is_critical: bool

    @property
    def feasible(self) -> bool:
        return self.end >= 0

    @property
    def length(self) -> int:
        return self.end - self.start + 1 if self.feasible else 0


def is_critical_episode(group: str, rdtc: np.ndarray) -> bool:
    """Label of an episode: its label group if known, else ``min(RDTC) < 0.05``."""
    if group:
        return group == "critical"
    finite = rdtc[np.isfinite(rdtc)]
    return bool(finite.size) and float(finite.min()) < CRITICAL_RDTC


def _nc_anchor(
    n: int, window_size: int, deltas: list[int], seed: int, sample: int, episode: int
) -> int | None:
    def feasible(d: int) -> set[int]:
        lo, hi = max(0, window_size + d - 1), min(n - 1, n - 1 + d)
        return set(range(lo, hi + 1))

    sets = [feasible(d) for d in deltas]
    rng = np.random.RandomState(seed + sample * 1000 + episode)
    common = set.intersection(*sets) if all(sets) else set()
    if common:
        return int(rng.choice(sorted(common)))
    counts: dict[int, int] = {}
    for s in sets:
        for a in s:
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    return int(rng.choice(sorted(a for a, c in counts.items() if c == best)))


def query_window(
    rdtc: np.ndarray,
    *,
    is_critical: bool,
    window_size: int,
    delta: int,
    deltas: list[int],
    seed: int,
    sample: int,
    episode: int,
) -> Window:
    """Place the query window of one episode for lead time ``delta``.

    Args:
        rdtc: RDTC of the episode's rows ``[n]``.
        is_critical: Episode label, see :func:`is_critical_episode`.
        window_size: Nominal window length ``W``.
        delta: Lead time in rows; the window ends at ``anchor - delta``.
        deltas: All lead times of the sweep (they determine non-critical anchors).
        seed: Base seed of the evaluation.
        sample: Sample (draw or recording session) index.
        episode: Episode id within the sample.
    """
    n = len(rdtc)
    if is_critical:
        finite = np.flatnonzero(np.isfinite(rdtc))
        anchor = int(finite[np.argmin(np.abs(rdtc[finite]))]) if finite.size else None
    else:
        anchor = _nc_anchor(n, window_size, deltas, seed, sample, episode)
    if anchor is None:
        return Window(-1, -1, -1, is_critical)
    end = anchor - delta
    if end < 0 or end > n - 1:
        return Window(-1, -1, anchor, is_critical)
    return Window(max(0, end - window_size + 1), end, anchor, is_critical)


def contiguous_window(
    rows: np.ndarray,
    budget: int,
    rdtc_col: int,
    time_col: int,
    anchor_frac: tuple[float, float] = (0.25, 0.75),
    baseline_rdtc: float = 0.5,
) -> np.ndarray:
    """Cut a real-world context episode to ``budget`` contiguous rows.

    Episodes that come close to their critical point (``min |RDTC| <= 0.5``) are
    cut such that the row of smallest ``|RDTC|`` lies between the given fractions
    of the cut, as centred as possible; other episodes are cut in the middle.
    Time is shifted to start at 0.
    """
    n = len(rows)
    if n > budget:
        rdtc = rows[:, rdtc_col].astype(np.float32)
        finite = np.isfinite(rdtc)
        max_start = n - budget
        if finite.any() and float(np.abs(rdtc[finite]).min()) <= baseline_rdtc:
            anchor = int(np.argmin(np.abs(rdtc)))
            lo = int(np.floor(anchor_frac[0] * max(budget - 1, 0)))
            hi = int(np.ceil(anchor_frac[1] * max(budget - 1, 0)))
            start_min, start_max = max(0, anchor - hi), min(max_start, anchor - lo)
            start = int(np.clip(anchor - budget // 2, 0, max_start))
            if start_min <= start_max:
                start = int(np.clip(start, start_min, start_max))
        else:
            start = max_start // 2
        start = int(np.clip(start, 0, max_start))
        rows = rows[start : start + budget]
    out = np.asarray(rows, dtype=np.float32).copy()
    if len(out):
        out[:, time_col] -= float(out[0, time_col])
    return out


# --- episode choice -------------------------------------------------------------


def _select(pool_size: int, n: int, mode: str, seed: int) -> list[int]:
    """``n`` sorted positions out of ``pool_size`` (all if ``n >= pool_size``)."""
    if n <= 0:
        return []
    if pool_size <= n:
        return list(range(pool_size))
    if mode == "first":
        return list(range(n))
    order = list(range(pool_size))
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def select_query_episodes(
    is_critical: list[bool], count: int | None, seed: int
) -> list[int]:
    """Positions of the query episodes of one sample.

    ``count=None`` takes all; otherwise ``count`` episodes are drawn, split evenly
    between critical and non-critical ones (the extra one critical), topped up
    from the other class if one class is short.
    """
    total = len(is_critical)
    if count is None:
        return list(range(total))
    target = min(count, total)
    pools = [
        [i for i, c in enumerate(is_critical) if c],
        [i for i, c in enumerate(is_critical) if not c],
    ]
    shares = [(target + 1) // 2, target // 2]
    chosen: list[int] = []
    for k, (pool, share) in enumerate(zip(pools, shares, strict=True)):
        if share and pool:
            sub_seed = seed ^ (0x9E3779B9 * (k + 1))
            chosen += [pool[j] for j in _select(len(pool), share, "random", sub_seed)]
    if len(chosen) < target:
        rest = [i for i in range(total) if i not in set(chosen)]
        chosen += [
            rest[j]
            for j in _select(
                len(rest), target - len(chosen), "random", seed ^ 0x85EBCA6B
            )
        ]
    return sorted(chosen)


@dataclass(frozen=True)
class ContextRule:
    """How context episodes are drawn from the other episodes of the sample.

    Attributes:
        mode: ``"first"`` takes the first episodes, ``"random"`` draws them.
        composition: ``"random"``; ``"balanced"`` (half critical, half not, the
            odd one by a coin flip); ``"balanced_pair"`` (one of each for two
            context episodes).
        shuffle: Shuffle the order of the chosen episodes.
        require_full: Skip the query if fewer episodes are available.
    """

    mode: str = "random"
    composition: str = "random"
    shuffle: bool = False
    require_full: bool = False


def select_context(
    is_critical: list[bool], n: int, rule: ContextRule, seed: int
) -> list[int] | None:
    """Positions of ``n`` context episodes among the candidates, or ``None`` if
    ``rule.require_full`` and fewer than ``n`` can be chosen."""
    balanced = rule.composition == "balanced" or (
        rule.composition == "balanced_pair" and n == 2
    )
    chosen: list[int] | None = None
    if balanced and n > 0:
        crit = [i for i, c in enumerate(is_critical) if c]
        nc = [i for i, c in enumerate(is_critical) if not c]
        if crit and nc:
            n_crit = n_nc = n // 2
            if rule.composition == "balanced_pair":
                n_crit = n_nc = 1
            elif n % 2:
                if random.Random(seed ^ 0xC2B2AE35).choice([False, True]):
                    n_crit += 1
                else:
                    n_nc += 1
            chosen = [crit[j] for j in _select(len(crit), n_crit, rule.mode, seed)]
            chosen += [
                nc[j] for j in _select(len(nc), n_nc, rule.mode, seed ^ 0x9E3779B9)
            ]
            if len(chosen) < n and not rule.require_full:
                rest = [i for i in range(len(is_critical)) if i not in set(chosen)]
                fill = _select(len(rest), n - len(chosen), rule.mode, seed ^ 0xD1B54A32)
                chosen += [rest[j] for j in fill]
            if len(chosen) < n:
                return None
            chosen.sort()
        elif rule.require_full:
            return None
    if chosen is None:
        chosen = _select(len(is_critical), n, rule.mode, seed)
        if rule.require_full and len(chosen) < n:
            return None
    if rule.shuffle and len(chosen) > 1:
        random.Random(seed ^ 0x5F3759DF).shuffle(chosen)
    return chosen


# --- evaluation protocols ---------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    """Evaluation settings of one dataset family, as used for the paper.

    Attributes:
        synthetic: Synthetic sets: query and context episodes are subsampled to
            the training row budgets (see :func:`tippfn.preprocess.build_eval_item`).
            Real-world sets: context episodes are cut to contiguous rows (see
            :func:`contiguous_window`).
        deltas: Lead times of the sweep.
        query_count: Query episodes per sample (``None``: all).
        full_windows: Skip query windows shorter than ``window_size`` (cut at
            the episode start) instead of keeping them truncated.
        query_roles: Allowed ``split_role`` of query episodes.
        source_kinds: Allowed ``source_kind`` of query and context episodes
            (``None``: any).
        context: Context rule per number of context episodes.
        default_context: Context rule for numbers not in ``context``.
        context_rows: Real-world row budget of all context episodes together,
            split equally between them.
        rows_per_context_episode: Real-world row budget per context episode
            (instead of ``context_rows``).
        action_layout: ``"rdtc+primary"`` predicts RDTC and the primary signal
            (synthetic sets), ``"rdtc"`` only RDTC.
        max_features: Feature budget if the setting does not give one.
        query_length: Nominal query length; ``None`` derives it per setting as
            ``window_size + max(delta, 0) + 4``.
        context_rdtc_tanh: Transform context RDTC labels with tanh(RDTC/0.2).
            False for SWEC-iEEG (raw labels, as in the paper's evaluation);
            True for all other protocols.
    """

    synthetic: bool
    deltas: tuple[int, ...]
    query_count: int | None = None
    full_windows: bool = False
    query_roles: tuple[str, ...] = ("query",)
    source_kinds: tuple[str, ...] | None = None
    context: dict[int, ContextRule] = field(default_factory=dict)
    default_context: ContextRule = ContextRule()
    context_rows: int | None = None
    rows_per_context_episode: int | None = None
    action_layout: str = "rdtc"
    max_features: int = 20
    query_length: int | None = QUERY_LENGTH
    context_rdtc_tanh: bool = True


PROTOCOLS = {
    "synthetic": Protocol(
        synthetic=True,
        deltas=(-10, 0, 10, 20, 30, 40, 60, 80),
        query_count=4,
        full_windows=True,
        default_context=ContextRule(mode="first"),
        action_layout="rdtc+primary",
    ),
    "tac": Protocol(
        synthetic=False,
        deltas=(-10, -5, 0, 5, 10, 15, 20, 25, 30, 40, 60, 80),
        context={
            1: ContextRule(shuffle=True),
            2: ContextRule(
                composition="balanced_pair", shuffle=True, require_full=True
            ),
            3: ContextRule(composition="balanced", shuffle=True, require_full=True),
            4: ContextRule(composition="balanced", shuffle=True, require_full=True),
        },
        context_rows=320,
    ),
    "swec": Protocol(
        synthetic=False,
        deltas=(-10, 0, 10, 20, 30, 40, 60, 80),
        context={
            1: ContextRule(shuffle=True),
            2: ContextRule(
                composition="balanced_pair", shuffle=True, require_full=True
            ),
        },
        context_rows=320,
        context_rdtc_tanh=False,
    ),
    "daphnia": Protocol(
        synthetic=False,
        deltas=(-2, -1, 0, 1, 2, 4, 6, 8),
        source_kinds=("real",),
        default_context=ContextRule(
            composition="balanced", shuffle=True, require_full=True
        ),
        rows_per_context_episode=24,
        query_length=None,
    ),
}


def select_columns(
    es: EvalSet, protocol: Protocol, features: int | None
) -> tuple[list[str], list[str]]:
    """Target and feature columns: RDTC (and the primary signal), then features.

    Features start with the primary signal (RDTC-only layout) or the other of
    ``x``/``y`` (synthetic sets), followed by the remaining payload columns in
    file order, up to the feature budget.
    """
    payload = es.layout.payload_names
    primary = es.primary_signal
    targets = [RDTC]
    preferred: list[str] = []
    if protocol.action_layout == "rdtc+primary":
        targets.append(primary)
        if primary in ("x", "y"):
            preferred = [{"x": "y", "y": "x"}[primary]]
    else:
        preferred = [primary]
    budget = protocol.max_features if features is None else features
    rest = [c for c in payload if c not in targets and c not in preferred]
    return targets, (preferred + rest)[:budget]


@dataclass
class EvalItem:
    """One evaluation item and the metadata needed to score and label it."""

    sample: int
    episode: int
    episode_id: int
    context_episodes: list[int]
    window: Window
    group: str
    item: dict[str, Tensor]


def unit_items(
    es: EvalSet,
    protocol: Protocol,
    *,
    context: int,
    window_size: int,
    delta: int,
    features: int | None = None,
    seed: int = 42,
    samples: list[int] | None = None,
    queries: list[int] | None = None,
    context_source_kind: str | None = None,
) -> Iterator[EvalItem]:
    """Evaluation items of one setting (context count, window, lead time, features).

    Args:
        es: Evaluation set.
        protocol: Settings of its dataset family (see :data:`PROTOCOLS`).
        context: Number of context episodes.
        window_size: Query window length ``W``.
        delta: Lead time.
        features: Feature budget (``None``: the protocol's).
        seed: Base seed (the paper used 42, and 42-46 for the TAC repeats).
        samples: Samples to evaluate (default: all, in order).
        queries: Keep only these query episodes (indices into ``es``) after
            the query choice.
        context_source_kind: Draw the context episodes only from episodes of
            this ``source_kind`` (e.g. ``"synthetic"``: the simulated *Daphnia*
            episodes as context for the real queries); ``None``: the protocol's
            ``source_kinds``, as for the query episodes.
    """
    layout = es.layout
    rdtc_col = layout.names.index(RDTC)
    targets, feats = select_columns(es, protocol, features)
    rule = protocol.context.get(context, protocol.default_context)
    query_length = protocol.query_length or window_size + max(delta, 0) + 4
    sample_ids = sorted(set(es.sample_index.tolist())) if samples is None else samples
    for sample in sample_ids:
        episodes = es.episodes_of_sample(sample)
        allowed = [
            int(e)
            for e in episodes
            if protocol.source_kinds is None
            or es.source_kind[e] in protocol.source_kinds
        ]
        candidates_q = [e for e in allowed if es.split_role[e] in protocol.query_roles]
        if context_source_kind is not None:
            allowed = [
                int(e) for e in episodes if es.source_kind[e] == context_source_kind
            ]
        picked = select_query_episodes(
            [bool(es.is_critical[e]) for e in candidates_q],
            protocol.query_count,
            hash_seed(seed, sample, "qry_eps"),
        )
        for q in (candidates_q[i] for i in picked):
            if queries is not None and q not in queries:
                continue
            rows = es.episode(q)
            episode_id = int(rows[0, layout.episode_col])
            candidates = [
                e
                for e in allowed
                if e != q
                and not (es.snippet_id[q] and es.snippet_id[e] == es.snippet_id[q])
            ]
            chosen = select_context(
                [bool(es.is_critical[e]) for e in candidates],
                context,
                rule,
                hash_seed(seed, sample, f"ctx_{episode_id}"),
            )
            if chosen is None:
                continue
            ctx = [candidates[i] for i in chosen]
            window = query_window(
                rows[:, rdtc_col],
                is_critical=is_critical_episode(str(es.group[q]), rows[:, rdtc_col]),
                window_size=window_size,
                delta=delta,
                deltas=list(protocol.deltas),
                seed=seed,
                sample=sample,
                episode=episode_id,
            )
            if not window.feasible or (
                protocol.full_windows and window.length != window_size
            ):
                continue
            ctx_rows = [es.episode(e) for e in ctx]
            if not protocol.synthetic and ctx_rows:
                budget = protocol.rows_per_context_episode
                budgets = [budget] * len(ctx_rows)
                if budget is None:
                    base, rem = divmod(protocol.context_rows, len(ctx_rows))
                    budgets = [base + (i < rem) for i in range(len(ctx_rows))]
                ctx_rows = [
                    contiguous_window(r, b, rdtc_col, layout.time_col)
                    for r, b in zip(ctx_rows, budgets, strict=True)
                ]
            query, is_future = extend_query(
                rows[window.start : window.end + 1], layout, window_size, query_length
            )
            item = build_eval_item(
                ctx_rows,
                query,
                is_future,
                layout,
                targets,
                feats,
                synthetic=protocol.synthetic,
                window_size=window_size,
                query_length=query_length,
                seed=seed,
                context_rdtc_tanh=protocol.context_rdtc_tanh,
            )
            yield EvalItem(sample, q, episode_id, ctx, window, str(es.group[q]), item)
