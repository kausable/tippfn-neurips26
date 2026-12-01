"""Muon/AdamW optimiser split and the warmup + linear-decay learning-rate schedule.

As in the paper's training code: every 2D weight matrix (except embedding
tables, of which TipPFN has none) is optimised with Muon, every other parameter
with AdamW. AdamW skips weight decay on biases, norms, embeddings and all
parameters with at most one dimension. Both optimisers share the learning rate
and its schedule.

The paper's scheduler was configured as ``linear_warmup_cosine``, but the code
used for the paper picked the decay shape by testing the name for "linear", so
the learning rate decayed linearly; at step 22,000 of 200,000 its factor was
0.909. This module implements that linear decay.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn
from torch.optim import AdamW, Muon, Optimizer
from torch.optim.lr_scheduler import LambdaLR

NO_DECAY_KEYWORDS = ("bias", "norm", "embedding")


@dataclass
class OptimConfig:
    """Optimiser and schedule settings; the defaults are the paper's.

    Attributes:
        lr: Peak learning rate of both optimisers.
        weight_decay: Decoupled weight decay.
        momentum, nesterov, ns_steps: Muon momentum and Newton-Schulz steps.
        eps: ``eps`` of both Muon and AdamW.
        betas: AdamW betas.
        warmup_steps: Linear warmup steps.
        schedule_steps: Length of the schedule; the paper checkpoint was taken at
            step 22,000 of a 200,000-step schedule.
        min_lr_scale: Final learning rate as a fraction of ``lr``.
    """

    lr: float = 0.01
    weight_decay: float = 0.01
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    eps: float = 1e-7
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 2_000
    schedule_steps: int = 200_000
    min_lr_scale: float = 0.1

    def __post_init__(self) -> None:
        self.betas = tuple(self.betas)  # lists from YAML


def param_groups(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter, bool]]]:
    """Split trainable parameters into ``{"muon": [...], "adamw": [...]}``.

    Each entry is ``(name, parameter, decay)``; ``decay`` is False for AdamW
    parameters exempt from weight decay.
    """
    embeddings = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.Embedding | nn.EmbeddingBag)
        for p in m.parameters(recurse=False)
    }
    groups: dict[str, list[tuple[str, nn.Parameter, bool]]] = {"muon": [], "adamw": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in embeddings:
            groups["muon"].append((name, p, True))
        else:
            no_decay = p.ndim <= 1 or any(k in name.lower() for k in NO_DECAY_KEYWORDS)
            groups["adamw"].append((name, p, not no_decay))
    return groups


def build_optimizers(model: nn.Module, config: OptimConfig) -> list[Optimizer]:
    """Muon for the 2D weights and AdamW for the rest, in that order."""
    groups = param_groups(model)
    wd = config.weight_decay
    muon = Muon(
        [{"params": [p for _, p, _ in groups["muon"]], "weight_decay": wd}],
        lr=config.lr,
        weight_decay=wd,
        momentum=config.momentum,
        nesterov=config.nesterov,
        ns_steps=config.ns_steps,
        eps=config.eps,
        adjust_lr_fn="original",
    )
    adamw_groups = [
        {"params": [p for _, p, d in groups["adamw"] if d], "weight_decay": wd},
        {"params": [p for _, p, d in groups["adamw"] if not d], "weight_decay": 0.0},
    ]
    adamw = AdamW(
        [g for g in adamw_groups if g["params"]],
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=wd,
    )
    return [muon, adamw]


def lr_scale(step: int, config: OptimConfig) -> float:
    """Learning-rate factor at optimiser step ``step`` (0-based).

    Linear warmup to 1 over ``warmup_steps``, then linear decay to
    ``min_lr_scale`` at ``schedule_steps``.
    """
    total = config.schedule_steps
    warmup = max(0, min(config.warmup_steps, total - 1))
    if step < warmup:
        return (step + 1) / warmup
    progress = min((step - warmup + 1) / max(1, total - warmup), 1.0)
    return config.min_lr_scale + (1.0 - config.min_lr_scale) * (1.0 - progress)


def build_schedulers(
    optimizers: list[Optimizer], config: OptimConfig
) -> list[LambdaLR]:
    return [LambdaLR(opt, lambda step: lr_scale(step, config)) for opt in optimizers]
