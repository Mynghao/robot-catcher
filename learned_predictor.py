"""Adapter: the learned trajectory model (catcher/trajectory) behind stage1.py's predictor interface.

The model maps up to 0.5 s of 100 Hz history, plus a room point cloud, to the next 0.5 s. The catch
planner looks 2 s ahead, so this repeats the model's rollout, feeding each 0.5 s of predictions back
in as history.

The model was trained without drag or spin, so stage 1's aerodynamics are outside its training data.
"""
import os
from functools import lru_cache

import numpy as np
import torch

from catcher.room import Room, box_room
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.evaluate import rollout
from catcher.trajectory.generate_main_rooms import wall_inputs
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.windows import WindowBatch

DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "trajectory", "e2", "model.pt")


def default_room():
    """Stage 1 has no walls; this box is big enough to hold its throws."""
    return box_room((-2.0, -4.0, 0.0), (7.0, 4.0, 5.0))


@lru_cache(maxsize=None)
def load_trajectory_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no trajectory model at {path}. Train one with scripts/generate_trajectories.py and "
            "scripts/train_trajectory.py, or set TRAJECTORY_CHECKPOINT.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved.get("cfg", {})
    if "gravity" in cfg:
        cfg = {**cfg, "gravity": tuple(cfg["gravity"])}
    model = TrajectoryModel(TrajectoryConfig(**cfg))
    model.load_state_dict(saved["model"])
    model.no_walls = saved["config"].get("no_walls", False)    # trained with geometry blanked out
    return model.eval()


class LearnedPredictor:
    """observe / predict / ready, as in stage1.py. Observations must arrive every cfg.dt seconds."""

    def __init__(self, checkpoint=None, room: Room | None = None, horizon=2.0, model=None):
        self.model = model or load_trajectory_model(
            checkpoint or os.environ.get("TRAJECTORY_CHECKPOINT", DEFAULT_CHECKPOINT))
        cfg = self.cfg = self.model.cfg
        block = cfg.future_chunks * cfg.chunk_len * cfg.dt
        self.blocks = int(np.ceil(horizon / block))
        patches, centers = wall_inputs(room or default_room(), cfg, np.random.default_rng(0))
        if getattr(self.model, "no_walls", False):
            patches, centers = torch.zeros_like(patches), torch.zeros_like(centers)
        with torch.no_grad():
            self.walls = self.model.encode_walls(patches[None], centers[None])
        self.reset()

    def reset(self):
        self.ts, self.ps = [], []
        self.grid = None

    @property
    def ready(self):
        return self.grid is not None

    def observe(self, t, p):
        if self.ts and abs(t - self.ts[-1] - self.cfg.dt) > 0.1 * self.cfg.dt:
            self.ts, self.ps = [], []    # gap: the model needs evenly spaced history
        self.ts.append(t)
        self.ps.append(np.array(p, float))
        C = self.cfg.chunk_len
        if len(self.ts) >= C * self.cfg.min_history and len(self.ts) % C == 0:
            self._update()

    def _window(self, path):
        """One inference window ending at the last point of path, left-padded."""
        cfg = self.cfg
        C, K = cfg.chunk_len, cfg.max_history
        n = min(K, len(path) // C)
        chunks = torch.zeros(1, cfg.num_tokens, C, 3)
        offsets = torch.zeros(1, cfg.num_tokens)
        mask = torch.zeros(1, cfg.num_tokens, dtype=torch.bool)
        history = np.asarray(path[-n * C :]).reshape(n, C, 3) / cfg.length_scale
        chunks[0, K - n : K] = torch.tensor(history, dtype=torch.float32)
        offsets[0, K - n : K] = -cfg.dt * (C * torch.arange(n, 0, -1) - 1)
        mask[0, K - n : K] = True
        return WindowBatch(chunks, offsets, mask, None, chunks[:, K - 1, C - 1])

    def _update(self):
        cfg = self.cfg
        path = list(self.ps[-cfg.max_history * cfg.chunk_len :])
        n_obs = len(path)
        for _ in range(self.blocks):
            batch = self._window(path)
            mean = rollout(self.model, batch, self.walls).mean
            path += list(((batch.p_now[:, None, None] + mean)[0].reshape(-1, 3) * cfg.length_scale).numpy())
        P = np.array(path)
        self.P, self.V = P, np.gradient(P, cfg.dt, axis=0)
        self.grid = self.ts[-1] + cfg.dt * (np.arange(len(P)) - (n_obs - 1))

    def predict(self, t):
        t = np.atleast_1d(t)
        pos = np.stack([np.interp(t, self.grid, self.P[:, i]) for i in range(3)], axis=1)
        vel = np.stack([np.interp(t, self.grid, self.V[:, i]) for i in range(3)], axis=1)
        return pos, vel
