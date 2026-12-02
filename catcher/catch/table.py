"""What the model predicts along a set of test throws, saved for the catch test.

The ball's flight does not depend on the arm, so everything the model would say during a throw can
be worked out beforehand: at every update (each new chunk observed), the mean path, its standard
deviations and the sampled futures. The catch test then replays these for each way of planning,
so all of them see identical predictions, and the GPU work is done once.

A throw is in the test if its true path offers a catch at all (planner.allowed), from 0.2 s after
the throw. Its episode runs until a little after the last such moment, 4 s at most.

Files: <out>/shard_NNNNN.npz hold about a hundred throws each, in room order. Predicted positions
are float16 in metres in the robot's frame: half a millimetre or better within reach of the arm.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from catcher.trajectory.dataset import Split
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.windows import build_windows

from .episode import Throw
from .planner import PlanConfig, allowed
from .rollouts import SAMPLERS, predict_futures

FIRST_STEP = 20  # no catch sooner than this after the throw
MAX_STEP = 400  # an episode's last step, at most
TAIL = 15  # steps an episode runs on after the last moment a catch was possible
STRIDE = 2  # steps between the predicted points that are kept


def select_throws(positions: np.ndarray, lengths: np.ndarray, dt: float, cfg: PlanConfig = PlanConfig()) -> tuple[np.ndarray, np.ndarray]:
    """The clips (N, T, 3) whose true path offers a catch, and the last step of each one's episode."""
    last = np.minimum(lengths, MAX_STEP + 1)  # steps before this are data and in the episode
    step = np.arange(positions.shape[1])
    chance = np.zeros(positions.shape[:2], dtype=bool)
    for i in range(0, len(positions), 2048):  # in pieces: the velocities of a whole split are large
        part = positions[i:i + 2048].astype(np.float64)
        chance[i:i + 2048] = allowed(part, np.gradient(part, dt, axis=1), cfg)
    chance &= (step >= FIRST_STEP) & (step < last[:, None])
    rows = np.flatnonzero(chance.any(1))
    final = positions.shape[1] - 1 - np.argmax(chance[rows, ::-1], axis=1)  # the last step with a chance
    return rows, np.minimum(final + TAIL, last[rows] - 1)


def window_steps(end_step: int, chunk_len: int, min_history: int) -> np.ndarray:
    """The last observed step of each update: one per chunk, from the shortest history the model takes."""
    return np.arange(min_history * chunk_len - 1, end_step - chunk_len + 1, chunk_len)


@torch.no_grad()
def predict_shard(model: TrajectoryModel, split: Split, rows: np.ndarray, end_steps: np.ndarray, device: str,
                  samples: int = 32, horizon_chunks: int = 40, noise: float = 0.0, seed: int = 0,
                  rows_per_batch: int = 4096, amp: bool = False) -> dict[str, np.ndarray]:
    """Every update's predictions for the given clips of a split (which lives on the CPU)."""
    cfg = model.cfg
    C, scale = cfg.chunk_len, cfg.length_scale
    generator = torch.Generator().manual_seed(seed)
    pick = torch.from_numpy(np.asarray(rows))
    truth = split.positions[pick].float()
    observed = truth + noise * torch.randn(truth.shape, generator=generator) if noise > 0 else truth
    z = torch.randn((len(rows), samples, 3), generator=generator)  # one draw per future for the whole throw
    steps = [window_steps(int(end), C, cfg.min_history) for end in end_steps]
    throw_of = np.concatenate([np.full(len(s), i) for i, s in enumerate(steps)])
    step_of = np.concatenate(steps)
    room_of = split.room_index[pick].numpy()[throw_of]
    P = horizon_chunks * C // STRIDE
    out = {"mean": np.zeros((len(step_of), P, 3), np.float16), "std": np.zeros((len(step_of), P, 3), np.float16),
           **{f"samples_{name}": np.zeros((len(step_of), samples, P, 3), np.float16) for name in SAMPLERS}}
    per_batch = max(1, rows_per_batch // (1 + len(SAMPLERS) * samples))
    half = torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp)

    def kept(offsets: torch.Tensor, p_now: torch.Tensor) -> np.ndarray:
        """Normalized offsets (W, ..., N, C, 3) from p_now (W, 3) as positions in metres at every STRIDE-th step."""
        lead = (1,) * (offsets.dim() - 4)
        metres = (p_now.view(-1, *lead, 1, 1, 3) + offsets) * scale
        return metres.flatten(-3, -2)[..., STRIDE - 1::STRIDE, :].cpu().numpy()

    for room in np.unique(room_of):
        patches, centers = split.room_patches(torch.tensor([room]))
        with half:
            walls = model.encode_walls(patches.to(device), centers.to(device))[0]
        index = np.flatnonzero(room_of == room)
        for i in range(0, len(index), per_batch):
            part = index[i:i + per_batch]
            t_now = torch.from_numpy(step_of[part]).to(device)
            n_history = ((t_now + 1) // C).clamp(max=cfg.max_history)
            batch = build_windows(observed[torch.from_numpy(throw_of[part])].to(device), t_now, n_history, cfg, noise_std=0.0, future_chunks=1)
            with half:
                futures = predict_futures(model, batch.chunks, batch.time_offsets, batch.mask, batch.p_now, walls,
                                          horizon_chunks, samples, generator=generator, z=z[torch.from_numpy(throw_of[part])])
            out["mean"][part] = kept(futures.mean, batch.p_now)
            spread = (torch.exp(0.5 * futures.logvar.float()) * scale).flatten(-3, -2)[..., STRIDE - 1::STRIDE, :]
            out["std"][part] = spread.cpu().numpy()
            for name, value in futures.samples.items():
                out[f"samples_{name}"][part] = kept(value, batch.p_now)
    first = np.concatenate([[0], np.cumsum([len(s) for s in steps])[:-1]])
    out.update({"row": np.asarray(rows, np.int64), "room": split.room_index[pick].numpy().astype(np.int32),
                "truth": truth.numpy().astype(np.float32), "length": split.lengths[pick].numpy().astype(np.int32),
                "end_step": np.asarray(end_steps, np.int32), "bounce_times": split.bounce_times[pick].numpy().astype(np.float32),
                "first_window": first.astype(np.int64), "windows": np.array([len(s) for s in steps], np.int32),
                "window_step": step_of.astype(np.int32)})
    if noise > 0:
        out["observed"] = observed.numpy().astype(np.float32)
    return out


def save_shard(path: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    """Written whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(partial, meta=np.array(json.dumps(meta)), **arrays)
    partial.replace(path)


def load_throws(path: Path | str, predictions: bool = True) -> tuple[list[Throw], dict]:
    """The throws of a shard and the shard's settings. Without predictions, only the true paths."""
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    names = [key[len("samples_"):] for key in data.files if key.startswith("samples_")]
    loaded = {key: data[key] for key in (["mean", "std"] + [f"samples_{n}" for n in names] if predictions else [])}
    observed = data["observed"] if "observed" in data.files else None
    throws = []
    for i in range(len(data["row"])):
        part = slice(int(data["first_window"][i]), int(data["first_window"][i] + data["windows"][i]))
        throws.append(Throw(
            truth=data["truth"][i].astype(float), length=int(data["length"][i]), end_step=int(data["end_step"][i]),
            window_step=data["window_step"][part], mean=loaded["mean"][part] if predictions else None,
            std=loaded["std"][part] if predictions else None,
            samples={n: loaded[f"samples_{n}"][part] for n in names} if predictions else {},
            observed=None if observed is None else observed[i].astype(float), bounce_times=data["bounce_times"][i],
            dt=meta["dt"], stride=meta["stride"], points=meta["points"],
            key=(meta["split"], int(data["row"][i]), int(data["room"][i]))))
    return throws, meta
