"""Loss, optimizer and training loop (trajectory_model_plan.md section 5). Teacher forcing over the whole window."""

from __future__ import annotations

import math
import time
from typing import Callable

import torch
from torch import nn

from .config import TrajectoryConfig
from .dataset import Split
from .evaluate import rollout
from .model import Prediction, TrajectoryModel
from .windows import WindowBatch, build_windows, sample_noise_std, sample_window_indices


REFERENCE_CHUNKS = 10  # the plan's N: masked losses are scaled to a window of this many chunks


def future_predictions(pred: Prediction, cfg: TrajectoryConfig, history_slots: int | None = None) -> Prediction:
    """The N predictions that have targets: slot K-1 predicts future chunk 0, and so on."""
    first = (cfg.max_history if history_slots is None else history_slots) - 1
    return Prediction(pred.mean[:, first:], pred.logvar[:, first:])


def _reduce(per_term: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Summed over chunks, steps and axes, averaged over the batch.

    With a target mask (B, N), the average over the chunks that have a target, times
    REFERENCE_CHUNKS: the same number for a batch of full 10-chunk windows, and one that
    doesn't grow as the horizon does.
    """
    if mask is None:
        return per_term.sum(dim=(1, 2, 3)).mean()
    return REFERENCE_CHUNKS * (per_term.sum(dim=(2, 3)) * mask).sum() / mask.sum().clamp(min=1)


def gaussian_nll(pred: Prediction, targets: torch.Tensor, beta: float = 0.0,
                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """Gaussian negative log-likelihood, reduced as in _reduce. Constant term dropped.

    beta > 0 gives beta-NLL (Seitzer et al., 2022): each term is weighted by its predicted
    variance to the power beta, treated as a constant.
    """
    per_term = 0.5 * ((targets - pred.mean).square() * torch.exp(-pred.logvar) + pred.logvar)
    if beta > 0.0:
        per_term = per_term * torch.exp(beta * pred.logvar).detach()
    return _reduce(per_term, mask)


def mean_squared_error(pred: Prediction, targets: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Same reduction as gaussian_nll, on the mean only."""
    return _reduce(0.5 * (targets - pred.mean).square(), mask)


def teacher_forced_loss(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor,
                        use_mse: bool = False, wall_index: torch.Tensor | None = None) -> tuple[torch.Tensor, Prediction]:
    """walls are (B, M, d), already indexed per sample, or (R, M, d) with wall_index (B,)."""
    pred = future_predictions(model(batch.chunks, batch.time_offsets, batch.mask, walls, batch.p_now, wall_index),
                              model.cfg, batch.history_slots)
    if use_mse:
        return mean_squared_error(pred, batch.targets, batch.target_mask), pred
    return gaussian_nll(pred, batch.targets, model.cfg.nll_beta, batch.target_mask), pred


def lr_scale(step: int, cfg: TrajectoryConfig, total_steps: int) -> float:
    """The learning rate at a step, as a share of cfg.lr: a linear warmup, then cosine decay to cfg.lr_floor."""
    warmup = min(cfg.lr_warmup_steps, total_steps)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return cfg.lr_floor + (1.0 - cfg.lr_floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def contact_share_at(step: int, cfg: TrajectoryConfig) -> float:
    """Share of a batch drawn from contact clips: all of it at first, then a ramp down to cfg.contact_share."""
    if step < cfg.contact_only_steps:
        return 1.0
    progress = min((step - cfg.contact_only_steps) / max(1, cfg.contact_ramp_steps), 1.0)
    return 1.0 + progress * (cfg.contact_share - 1.0) if cfg.contact_only_steps else cfg.contact_share


def make_optimizer(model: TrajectoryModel, total_steps: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with a linear warmup, then cosine decay to zero over total_steps."""
    cfg = model.cfg
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_scale(step, cfg, total_steps))


def rollout_fraction_at(step: int, cfg: TrajectoryConfig) -> float:
    """Share of the batch using rollout tokens: 0, then a linear ramp, then cfg.rollout_fraction."""
    span = max(1, cfg.rollout_ramp_end - cfg.rollout_ramp_start)
    return cfg.rollout_fraction * min(max((step - cfg.rollout_ramp_start) / span, 0.0), 1.0)


def horizon_at(step: int, cfg: TrajectoryConfig) -> int:
    """Chunks to predict at this step: cfg.horizon_start, a linear ramp, then cfg.future_chunks."""
    if cfg.horizon_start <= 0 or cfg.horizon_start >= cfg.future_chunks:
        return cfg.future_chunks
    span = max(1, cfg.horizon_ramp_end - cfg.horizon_ramp_start)
    progress = min(max((step - cfg.horizon_ramp_start) / span, 0.0), 1.0)
    return cfg.horizon_start + round(progress * (cfg.future_chunks - cfg.horizon_start))


def with_rollout_tokens(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor, fraction: float,
                        generator: torch.Generator | None = None, wall_index: torch.Tensor | None = None) -> WindowBatch:
    """Swap the true future tokens for the model's own mean rollout, in a random `fraction` of the batch.

    The rollout runs without gradients. Thanks to causality, a forward pass on the result reproduces
    the rollout's predictions, so the loss scores exactly what inference produces, including how
    errors build up with horizon, while each step only backpropagates through one pass.
    """
    if fraction <= 0.0:
        return batch
    K, N = batch.history_slots, batch.targets.shape[1]
    chosen = torch.rand(batch.chunks.shape[0], generator=generator).to(batch.chunks.device) < fraction
    if not chosen.any():
        return batch
    subset = WindowBatch(batch.chunks[chosen], batch.time_offsets[chosen], batch.mask[chosen], batch.targets[chosen],
                         batch.p_now[chosen])
    if wall_index is None:
        predicted = rollout(model, subset, walls[chosen]).mean
    else:
        predicted = rollout(model, subset, walls, wall_index=wall_index[chosen]).mean
    chunks = batch.chunks.clone()
    chunks[chosen, K:] = subset.p_now[:, None, None] + predicted[:, :N - 1]
    return WindowBatch(chunks, batch.time_offsets, batch.mask, batch.targets, batch.p_now, batch.room_index,
                       batch.target_mask)


class TrainingStep(nn.Module):
    """One batch's loss as a module, so torch's DistributedDataParallel can wrap it: every process
    runs it on its own batch, and the wrapper averages their gradients."""

    def __init__(self, model: TrajectoryModel):
        super().__init__()
        self.model = model

    def forward(self, batch: WindowBatch, patches: torch.Tensor, centers: torch.Tensor, wall_index: torch.Tensor,
                use_mse: bool, rollout_fraction: float, generator: torch.Generator | None):
        jitter = self.model.cfg.cloud_jitter
        if jitter > 0 and self.training:
            # Patch points are in units of their patch's radius, whose log in metres is the centre's fourth column.
            scale = jitter / torch.exp(centers[..., 3]).clamp_min(1e-6)
            shift = torch.randn(patches.shape[:-1] + (3,), generator=generator).to(patches) * scale[..., None, None]
            patches = torch.cat([patches[..., :3] + shift, patches[..., 3:]], dim=-1)
        # Each room in the batch is encoded once, with gradients flowing into the wall encoder.
        walls = self.model.encode_walls(patches, centers)
        batch = with_rollout_tokens(self.model, batch, walls, rollout_fraction, generator, wall_index)
        loss, pred = teacher_forced_loss(self.model, batch, walls, use_mse, wall_index)
        return loss, pred, batch


def fit(model: TrajectoryModel, split: Split, steps: int, noise_std: float, seed: int = 0,
        on_eval: Callable[[int, float], None] | None = None, eval_every: int = 1000,
        on_log: Callable[[int, dict], None] | None = None, log_every: int = 50, *,
        start_step: int = 0, optimizer_state: dict | None = None, amp: bool = False,
        on_checkpoint: Callable[[int, dict], None] | None = None, checkpoint_every: int = 0,
        deadline: float | None = None, rank: int = 0, world_size: int = 1, lr_steps: int | None = None) -> int:
    """Train in place. Windows are drawn fresh each step: random throw, t_now and history length.

    noise_std is the observation noise on every window's history, in metres, unless cfg sets a
    range of noise sizes (cfg.obs_noise_high), in which case each window draws its own.

    on_log gets training metrics every log_every steps; on_eval is for slower evaluation.

    To train in pieces, pass the step and optimizer state a previous call ended with: on_checkpoint
    gets both every checkpoint_every steps and when training stops. It stops early once
    time.time() passes `deadline`. Returns the number of steps done so far, which is `steps` when
    training is complete.

    The learning rate's warmup and decay span lr_steps, which is `steps` unless given. Steps past
    it train at the rate the decay ended on.

    amp runs the model in half precision on a GPU. With world_size > 1 this is one of several
    processes started by torchrun, each with its own GPU and its own batches; their gradients are
    averaged, and only rank 0 logs, evaluates and saves.
    """
    cfg = model.cfg
    device = split.positions.device
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=fused)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    # A different stream of batches for every process, and after every restart.
    generator = torch.Generator().manual_seed(seed + 7919 * rank + 104729 * start_step)
    step_module: nn.Module = TrainingStep(model)
    if world_size > 1:
        # The model's buffers are constants, so there is nothing to keep in step but the gradients.
        step_module = nn.parallel.DistributedDataParallel(step_module, device_ids=[device.index] if fused else None,
                                                          broadcast_buffers=False)
    lead = rank == 0
    done = start_step
    for step in range(start_step, steps):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * lr_scale(step, cfg, lr_steps or steps)
        contact = contact_share_at(step, cfg) if split.contact is not None else None
        throw = split.sample_throws(cfg.batch_size, generator, cfg.rooms_per_batch, contact)
        horizon = horizon_at(step, cfg)
        lengths = None if split.lengths is None else split.lengths[throw]
        t_now, n_history = sample_window_indices(split.positions.shape[1], cfg.batch_size, cfg, generator, device,
                                                 lengths=lengths, future_chunks=horizon)
        noise = sample_noise_std(cfg.batch_size, cfg, generator) if cfg.obs_noise_high > 0 else noise_std
        batch = build_windows(split.positions[throw], t_now, n_history, cfg, noise_std=noise, generator=generator,
                              lengths=lengths, future_chunks=horizon)
        present, inverse = split.room_index[throw].unique(return_inverse=True)
        use_mse = step < cfg.mse_warmup_steps
        fraction = rollout_fraction_at(step, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            loss, pred, batch = step_module(batch, *split.room_patches(present), inverse, use_mse, fraction, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if lead and on_log is not None and (step + 1) % log_every == 0:
            valid = slice(None) if batch.target_mask is None else batch.target_mask
            name = "train/mse_loss" if use_mse else "train/beta_nll" if cfg.nll_beta > 0 else "train/nll"
            on_log(step + 1, {name: loss.item(),
                              "train/grad_norm": grad_norm.item(),
                              "train/lr": optimizer.param_groups[0]["lr"],
                              "train/rollout_fraction": fraction,
                              "train/contact_share": 0.0 if contact is None else contact,
                              "train/horizon_s": horizon * cfg.chunk_len * cfg.dt,
                              "train/history_chunks": batch.history_slots,
                              "train/noise_mm": 1000 * float(noise.mean() if torch.is_tensor(noise) else noise),
                              "train/sigma_m": (torch.exp(0.5 * pred.logvar)[valid].mean() * cfg.length_scale).item(),
                              "train/rmse_m": ((pred.mean - batch.targets).square().sum(-1)[valid].mean().sqrt()
                                               * cfg.length_scale).item()})
        optimizer.step()
        done = step + 1
        if lead and on_eval is not None and (done % eval_every == 0 or done == steps):
            on_eval(done, loss.item())
        stop = False
        if deadline is not None and done % 20 == 0:
            # Every process must stop at the same step, so the lead's clock decides for all.
            flag = torch.tensor([float(lead and time.time() > deadline)], device=device)
            if world_size > 1:
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            stop = bool(flag.item())
        if lead and on_checkpoint is not None and (stop or done == steps or (checkpoint_every and done % checkpoint_every == 0)):
            on_checkpoint(done, optimizer.state_dict())
        if stop:
            break
    return done
