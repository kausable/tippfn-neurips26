"""TabPFN 2.6 as an in-context regressor of RDTC.

For each evaluation item, TabPFN is fitted on the rows whose RDTC is observed (the
context episodes) and predicts the RDTC of the query rows. Each row is a table row
of the TipPFN model inputs: time and episode ids, all feature slots, all target
slots but RDTC with their masks, and the context and validity flags (unused slots
are constant zero columns, as in the paper). The predicted histogram is
turned into 19 quantiles (levels 0.01 to 0.99) and scored like TipPFN's
quantiles, with the prefix ``tabpfn``. Items without context episodes have no
observed RDTC and are not scored (the paper evaluated TabPFN with 1 and 2 context
episodes).

Needs the ``tabpfn`` extra. The package downloads the TabPFN 2.6 weights, which are
licensed by Prior Labs under their own terms (see ``docs/reproduction.md``).
"""

from __future__ import annotations

import numpy as np
import torch

LEVELS = np.linspace(0.01, 0.99, 19, dtype=np.float32)


def table(item: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows ``x [R, F]``, RDTC ``y [R]`` and the masked-RDTC rows ``[R]`` of an item."""
    actions, mask = item["actions"].numpy(), item["mask"].numpy()
    flags = [item["is_context_row"].numpy(), item["valid_mask"].numpy()]
    x = np.concatenate(
        [
            item["ids"].numpy(),
            item["features"].numpy(),
            actions[:, 1:],
            mask[:, 1:].astype(np.float32),
            np.stack(flags, axis=1).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x, actions[:, 0], mask[:, 0]


def histogram_quantiles(
    probs: np.ndarray, borders: np.ndarray, levels: np.ndarray = LEVELS
) -> np.ndarray:
    """Quantiles ``[n, L]`` of piecewise-uniform histograms ``probs [n, B]``."""
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    hi_cdf = np.cumsum(probs, axis=1)
    lo_cdf = np.concatenate([np.zeros_like(hi_cdf[:, :1]), hi_cdf[:, :-1]], axis=1)
    k = np.clip(
        (hi_cdf[:, None, :] < levels[None, :, None]).sum(-1), 0, len(borders) - 2
    )
    p = np.take_along_axis(probs, k, axis=1)
    lo, hi = borders[k], borders[k + 1]
    frac = np.clip(
        (levels - np.take_along_axis(lo_cdf, k, axis=1)) / np.maximum(p, 1e-12), 0, 1
    )
    q = np.where(p > 1e-12, lo + frac * (hi - lo), 0.5 * (lo + hi))
    fallback = np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi, 0.0))
    return np.where(np.isfinite(lo) & np.isfinite(hi), q, fallback).astype(np.float32)


class TabPFN:
    """TabPFN 2.6 regressor; call it on one item."""

    def __init__(self, device: str = "cpu", seed: int = 42):
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        self.seed = seed
        self.model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2_6, device=device, random_state=seed
        )

    def __call__(
        self, item: dict[str, torch.Tensor], sample: int, episode_id: int, delta: int
    ) -> np.ndarray | None:
        """RDTC quantiles ``[R, 19]`` (NaN outside the query rows), or ``None`` if
        fewer than two rows have an observed RDTC.

        ``sample``, ``episode_id`` and ``delta`` seed the regressor as in the paper.
        """
        x, y, target = table(item)
        valid, context = item["valid_mask"].numpy(), item["is_context_row"].numpy()
        query = np.flatnonzero(valid & target & ~context)
        train = valid & ~target & np.isfinite(y)
        if not query.size or train.sum() < 2:
            return None
        self.model.random_state = (
            self.seed + sample * 1000 + episode_id + (delta + 1000) * 13
        )
        self.model.fit(x[train], y[train])
        full = self.model.predict(x[query], output_type="full")
        probs = torch.softmax(full["logits"].float().cpu(), dim=-1).numpy()
        borders = full["criterion"].borders.cpu().numpy().astype(np.float64)
        out = np.full((len(valid), len(LEVELS)), np.nan, np.float32)
        out[query] = histogram_quantiles(probs.astype(np.float64), borders)
        return out
