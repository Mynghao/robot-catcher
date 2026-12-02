"""Turn clean trajectories into training windows (trajectory_model_plan.md section 3).

Token slots are fixed relative to t_now. Slots 0..K-1 hold history, left-padded so
slot K-1 always ends exactly at t_now. Slots K..K+N-2 hold future chunks for teacher
forcing. Slot K-1+i predicts future chunk i, so all N targets have a token.

K is cfg.max_history, or, for models that place chunks by time (cfg.time_frequencies),
the longest history in the batch. N is cfg.future_chunks unless a shorter horizon is
asked for. Both can be read back from a batch: N is targets.shape[1] and K is
chunks.shape[1] - N + 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import TrajectoryConfig


@dataclass
class WindowBatch:
    chunks: torch.Tensor  # (B, S, C, 3) normalized positions; padded slots are zero
    time_offsets: torch.Tensor  # (B, S) time of each chunk's first position minus t_now (s)
    mask: torch.Tensor  # (B, S) True where the slot holds a real chunk
    targets: torch.Tensor  # (B, N, C, 3) normalized offsets from p_now
    p_now: torch.Tensor  # (B, 3) last observed (possibly noisy) position, normalized
    room_index: torch.Tensor | None = None  # (B,) which room's wall tokens to use
    # (B, N) False where a future chunk runs past the end of its clip, so there is nothing to
    # score a prediction against. None when every target is real.
    target_mask: torch.Tensor | None = None

    @property
    def history_slots(self) -> int:
        return self.chunks.shape[1] - self.targets.shape[1] + 1


def sample_window_indices(num_steps: int, batch_size: int, cfg: TrajectoryConfig,
                          generator: torch.Generator | None = None, device: torch.device | str = "cpu",
                          mode: str | None = None, lengths: torch.Tensor | None = None,
                          future_chunks: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw (t_now, history length) pairs. mode defaults to cfg.history_sampling.

    "balanced" picks a history length uniformly, then a t_now late enough to fit it.
    "t_now_first" picks t_now uniformly, then a history length from what fits before it.
    Both leave room for future_chunks (cfg.future_chunks by default) whole chunks after t_now.
    "clip" is for clips whose valid `lengths` (batch_size,) differ: t_now is uniform over the
    part of each clip that leaves one whole chunk to predict, and the history is everything
    before it, up to cfg.max_history chunks. For cfg.history_crop_share of the windows the
    history is cut to a random shorter length instead.
    """
    mode = cfg.history_sampling if mode is None else mode
    C = cfg.chunk_len
    low = C * cfg.min_history - 1
    if mode == "clip":
        lengths = torch.full((batch_size,), num_steps) if lengths is None else lengths.cpu()
        high = lengths - 1 - C
        if (high < low).any():
            raise ValueError("a clip is too short for a window")
        t_now = low + (torch.rand(batch_size, generator=generator) * (high - low + 1)).long()
        available = ((t_now + 1) // C).clamp(max=cfg.max_history)
        shorter = cfg.min_history + (torch.rand(batch_size, generator=generator) * (available - cfg.min_history + 1)).long()
        crop = torch.rand(batch_size, generator=generator) < cfg.history_crop_share
        return t_now.to(device), torch.where(crop, shorter, available).to(device)
    high = num_steps - 1 - (cfg.future_chunks if future_chunks is None else future_chunks) * C
    if high < low:
        raise ValueError(f"trajectories of {num_steps} steps are too short for this window")
    if mode == "balanced":
        longest = min(cfg.max_history, (high + 1) // C)
        n_history = torch.randint(cfg.min_history, longest + 1, (batch_size,), generator=generator)
        earliest = C * n_history - 1
        t_now = earliest + (torch.rand(batch_size, generator=generator) * (high - earliest + 1)).long()
        return t_now.to(device), n_history.to(device)
    if mode != "t_now_first":
        raise ValueError(f"unknown history sampling mode {mode!r}")
    t_now = torch.randint(low, high + 1, (batch_size,), generator=generator)
    max_h = torch.minimum(((t_now + 1) // C), torch.tensor(cfg.max_history))
    u = torch.rand(batch_size, generator=generator)
    n_history = cfg.min_history + (u * (max_h - cfg.min_history + 1)).long()
    return t_now.to(device), n_history.to(device)


def sample_noise_std(batch_size: int, cfg: TrajectoryConfig, generator: torch.Generator | None = None) -> torch.Tensor | float:
    """Observation noise for a batch of training windows, in metres: (B,) sigmas, or one number for all.

    With cfg.obs_noise_high set, each window has its own: cfg.obs_noise_clean_share of them none, the
    rest drawn evenly in log(sigma) between cfg.obs_noise_low and cfg.obs_noise_high. Otherwise
    every window has cfg.obs_noise_std.
    """
    if cfg.obs_noise_high <= 0.0:
        return cfg.obs_noise_std
    low = math.log(max(cfg.obs_noise_low, 1e-6))
    high = math.log(max(cfg.obs_noise_high, cfg.obs_noise_low, 1e-6))
    sigma = torch.exp(low + (high - low) * torch.rand(batch_size, generator=generator))
    clean = torch.rand(batch_size, generator=generator) < cfg.obs_noise_clean_share
    return sigma.masked_fill(clean, 0.0)


def build_windows(positions: torch.Tensor, t_now: torch.Tensor, n_history: torch.Tensor,
                  cfg: TrajectoryConfig, noise_std: float | torch.Tensor | None = None,
                  generator: torch.Generator | None = None, lengths: torch.Tensor | None = None,
                  future_chunks: int | None = None) -> WindowBatch:
    """Slice one window per trajectory from clean positions (B, T, 3) in metres.

    noise_std is the observation noise added to the history, in metres: one number, or (B,) with a
    sigma for each window. Targets are measured from the last observed position, noise and all, so
    a prediction added to what the tracker last reported is where the ball will truly be.

    lengths (B,) gives each clip's number of valid steps. Future chunks that run past it get
    target_mask False; what they hold is not data. future_chunks shortens the horizon.
    """
    noise_std = cfg.obs_noise_std if noise_std is None else noise_std
    device = positions.device
    B, T = positions.shape[:2]
    C = cfg.chunk_len
    N = cfg.future_chunks if future_chunks is None else future_chunks
    # Models that place chunks by time need no fixed slot count: use the longest history here.
    K = int(n_history.max()) if cfg.time_frequencies else cfg.max_history
    batch = torch.arange(B, device=device)[:, None, None]
    steps = torch.arange(C, device=device)

    slots = torch.arange(K, device=device)
    chunk_ends = t_now[:, None] - (K - 1 - slots) * C  # (B, K)
    history_index = chunk_ends[:, :, None] - (C - 1) + steps  # (B, K, C)
    history_mask = slots[None, :] >= (K - n_history[:, None])
    history = positions[batch, history_index.clamp(min=0)]
    if torch.is_tensor(noise_std):
        noise_std = noise_std.reshape(B, 1, 1, 1).to("cpu", history.dtype) if bool((noise_std > 0).any()) else 0.0
    if torch.is_tensor(noise_std) or noise_std > 0:
        # Generated on the CPU so a seeded generator behaves the same on every device.
        history = history + (noise_std * torch.randn(history.shape, generator=generator)).to(device)
    history = history * history_mask[:, :, None, None]

    future_index = t_now[:, None, None] + 1 + torch.arange(N, device=device)[None, :, None] * C + steps
    future_first = future_index[:, :N - 1, 0]
    target_mask = None
    if lengths is not None:
        target_mask = future_index[:, :, -1] < lengths.to(device)[:, None]
        future_index = future_index.clamp(max=T - 1)
    future = positions[batch, future_index]

    p_now = history[:, K - 1, C - 1]
    tokens = torch.cat([history, future[:, :N - 1]], dim=1) / cfg.length_scale
    first_index = torch.cat([history_index[:, :, 0], future_first], dim=1)
    time_offsets = (first_index - t_now[:, None]).to(positions.dtype) * cfg.dt
    mask = torch.cat([history_mask, torch.ones(B, N - 1, dtype=torch.bool, device=device)], dim=1)
    return WindowBatch(tokens, time_offsets * mask, mask, (future - p_now[:, None, None]) / cfg.length_scale,
                       p_now / cfg.length_scale, target_mask=target_mask)
