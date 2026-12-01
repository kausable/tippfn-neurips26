"""Plain PyTorch training loop for TipPFN (single process or DDP via ``torchrun``).

The paper recipe (``configs/train_paper.yaml``): 4 GPUs x 42 views per step, 8
views per raw sample, bf16 autocast, gradient-norm clipping at 1.0, the
Muon/AdamW split with warmup and linear decay over 200,000 steps, stopped at
step 22,000 (the released checkpoint). The loss is the pinball loss over the 99
quantile levels, averaged separately over the masked RDTC cells and the masked
signal cells and combined with weights 1.0 and 0.2.

``global_batch_size / batch_size`` data ranks feed each step. With fewer
processes than data ranks, each process accumulates the gradients of several
data ranks, each with the shard assignment and data stream it has under
``torchrun`` with one process per data rank, so the paper recipe also runs on
one or two GPUs.

    uv run python -m tippfn.train configs/train_smoke.yaml
    torchrun --nproc-per-node 4 -m tippfn.train configs/train_paper.yaml
    torchrun --nproc-per-node 2 -m tippfn.train configs/train_paper.yaml  # 2 x 2 x 42
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from tippfn.batch import model_inputs
from tippfn.data import TrainingViews
from tippfn.model import TipPFN, TipPFNConfig
from tippfn.optim import OptimConfig, build_optimizers, build_schedulers
from tippfn.quantiles import pinball_loss
from tippfn.weights import save_model


@dataclass
class TrainConfig:
    """Training run settings (see ``configs/``).

    Attributes:
        data: Glob of the training shards.
        out_dir: Folder for checkpoints and the final weights.
        model: :class:`TipPFNConfig` fields.
        optim: :class:`OptimConfig` fields (schedule length included).
        stop_step: Number of optimiser steps to run.
        batch_size: Views per step and data rank.
        global_batch_size: Views per step; a multiple of ``batch_size`` (the
            number of data ranks), which is a multiple of the number of
            processes (gradient accumulation steps per process).
        views_per_sample: Views built from each raw sample.
        rdtc_weight, signal_weight: Loss weights of the RDTC and signal targets.
        grad_clip: Max gradient norm.
        precision: ``"bf16"`` (autocast) or ``"fp32"``.
        checkpoint_every: Steps between checkpoints.
        log_every: Steps between log lines.
        num_workers: Data-loader workers per process.
        seed: Seed of model initialisation and data streams.
        sample_limit: Train only on the samples with ``sample_id < sample_limit``
            (all if ``None``).
    """

    data: str
    out_dir: str
    model: dict = field(default_factory=dict)
    optim: dict = field(default_factory=dict)
    stop_step: int = 22_000
    batch_size: int = 42
    global_batch_size: int = 168
    views_per_sample: int = 8
    rdtc_weight: float = 1.0
    signal_weight: float = 0.2
    grad_clip: float = 1.0
    precision: str = "bf16"
    checkpoint_every: int = 2_000
    log_every: int = 50
    num_workers: int = 1
    seed: int = 0
    sample_limit: int | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: object) -> TrainConfig:
        return cls(**{**yaml.safe_load(Path(path).read_text()), **overrides})


def loss_fn(
    quantiles: Tensor,
    actions: Tensor,
    mask: Tensor,
    rdtc_weight: float = 1.0,
    signal_weight: float = 0.2,
) -> Tensor:
    """Weighted pinball loss of the masked target cells.

    Args:
        quantiles: Model outputs ``[B, R, A, Q]``.
        actions: Targets ``[B, R, A]``; slot 0 is RDTC.
        mask: ``[B, R, A]`` cells to predict.

    Returns:
        ``rdtc_weight * mean(RDTC cells) + signal_weight * mean(other cells)``;
        a group without masked cells is left out.
    """
    is_rdtc = torch.zeros_like(mask)
    is_rdtc[..., 0] = True
    loss = quantiles.sum() * 0.0  # keeps the graph if nothing is masked
    for weight, cells in (
        (rdtc_weight, mask & is_rdtc),
        (signal_weight, mask & ~is_rdtc),
    ):
        if cells.any():
            loss = loss + weight * pinball_loss(quantiles[cells], actions[cells]).mean()
    return loss


def accumulate_gradients(
    model: torch.nn.Module, batches: list[dict[str, Tensor]], config: TrainConfig
) -> float:
    """Add the gradient of the mean loss over ``batches`` (one per data rank).

    Under DDP, gradients are all-reduced on the last batch only. Returns the
    mean loss.
    """
    total = 0.0
    for k, batch in enumerate(batches):
        autocast = (
            torch.autocast(batch["actions"].device.type, dtype=torch.bfloat16)
            if config.precision == "bf16"
            else nullcontext()
        )
        sync = k == len(batches) - 1 or not hasattr(model, "no_sync")
        with autocast, nullcontext() if sync else model.no_sync():
            quantiles = model(**model_inputs(batch))
            loss = loss_fn(
                quantiles,
                batch["actions"],
                batch["mask"],
                config.rdtc_weight,
                config.signal_weight,
            )
            (loss / len(batches)).backward()
        total += loss.item()
    return total / len(batches)


def train_step(
    model: torch.nn.Module,
    batches: list[dict[str, Tensor]],
    optimizers: list[torch.optim.Optimizer],
    schedulers: list[torch.optim.lr_scheduler.LRScheduler],
    config: TrainConfig,
) -> float:
    """One optimiser step over one batch per local data rank; returns the loss."""
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss = accumulate_gradients(model, batches, config)
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    for opt in optimizers:
        opt.step()
    for sched in schedulers:
        sched.step()
    return loss


def _batches(loader: DataLoader, views: TrainingViews):
    """Endless iteration over passes of the training data, one epoch per pass."""
    epoch = 0
    while True:
        views.epoch = epoch  # workers get a copy of the dataset at each pass
        yield from loader
        epoch += 1


def train(config: TrainConfig, resume: str | Path | None = None) -> Path:
    """Run training; returns the folder of the final weights.

    ``resume`` continues from a checkpoint's model, optimiser and schedule state;
    the data stream starts over.
    """
    distributed = "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    data_ranks, rest = divmod(config.global_batch_size, config.batch_size)
    if rest or data_ranks % world_size:
        raise ValueError(
            f"global_batch_size {config.global_batch_size} is not batch_size "
            f"{config.batch_size} x a multiple of {world_size} processes"
        )
    accumulation = data_ranks // world_size
    torch.manual_seed(config.seed)
    model = TipPFN(TipPFNConfig(**config.model)).to(device).train()
    optim_config = OptimConfig(**config.optim)
    optimizers = build_optimizers(model, optim_config)
    schedulers = build_schedulers(optimizers, optim_config)
    step = 0
    out_dir = Path(config.out_dir)
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        for obj, s in zip(optimizers + schedulers, state["optim"], strict=True):
            obj.load_state_dict(s)
        step = state["step"]
    ddp = DistributedDataParallel(model) if distributed else model

    paths = sorted(glob.glob(config.data))
    if not paths:
        raise FileNotFoundError(f"no training shards match {config.data}")
    if len(paths) < data_ranks * max(config.num_workers, 1):
        raise ValueError(f"{len(paths)} shards for {data_ranks} data ranks x workers")
    streams = []
    for data_rank in range(rank * accumulation, (rank + 1) * accumulation):
        views = TrainingViews(
            paths,
            views_per_sample=config.views_per_sample,
            seed=config.seed,
            rank=data_rank,
            world_size=data_ranks,
            sample_limit=config.sample_limit,
        )
        loader = DataLoader(
            views,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
        streams.append(iter(_batches(loader, views)))

    def save(name: str) -> None:
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            state = {
                "model": model.state_dict(),
                "optim": [o.state_dict() for o in optimizers + schedulers],
                "step": step,
                "config": dataclasses.asdict(config),
            }
            torch.save(state, out_dir / name)

    start, start_step = time.time(), step
    while step < config.stop_step:
        batches = [
            {k: v.to(device, non_blocking=True) for k, v in next(s).items()}
            for s in streams
        ]
        loss = train_step(ddp, batches, optimizers, schedulers, config)
        step += 1
        if rank == 0 and (step % config.log_every == 0 or step == config.stop_step):
            lr = schedulers[0].get_last_lr()[0]
            print(
                f"step {step} loss {loss:.4f} lr {lr:.3g} "
                f"{(time.time() - start) / (step - start_step):.2f}s/step",
                flush=True,
            )
        if step % config.checkpoint_every == 0:
            save(f"step_{step:06d}.pt")

    final = out_dir / "weights"
    if rank == 0:
        if step % config.checkpoint_every:
            save(f"step_{step:06d}.pt")
        save_model(model, final, training={"step": step, **config.optim})
    if distributed:
        dist.destroy_process_group()
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--data", help="override the shard glob")
    parser.add_argument("--out-dir", help="override the output folder")
    args = parser.parse_args()
    overrides = {k: v for k, v in (("data", args.data), ("out_dir", args.out_dir)) if v}
    train(TrainConfig.from_yaml(args.config, **overrides), resume=args.resume)


if __name__ == "__main__":
    main()
