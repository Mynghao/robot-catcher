"""Stage 2 data: throws that bounce, in the same file format as generate_data.py.

Rooms are boxes of random size with zero or one plywood board. Materials are fixed per surface type,
because bounciness can't be read from the point cloud. Half the throws are aimed at the robot's catch
zone off a surface, and half are random.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from catcher.ball_sim import simulate
from catcher.room import MATERIALS, Room, box_room, random_board
from catcher.throws import sample_throw

from .config import TrajectoryConfig
from .generate_data import sample_cloud

STEPS = 200
SPLITS = {"train": (300, 60), "val_throws": (300, 4), "test_rooms": (40, 25)}


def sample_bounce_room(rng: np.random.Generator) -> Room:
    lo = np.array([-rng.uniform(1.0, 2.0), -rng.uniform(2.0, 4.0), 0.0])
    hi = np.array([rng.uniform(4.2, 6.0), rng.uniform(2.0, 4.0), rng.uniform(2.5, 4.0)])
    room = box_room(lo, hi)
    if rng.random() < 0.7:
        room.panels.append(random_board(rng, room, "board_0", material=MATERIALS["plywood"]))
    return room


def sample_bounce_throw(room: Room, rng: np.random.Generator, cfg: TrajectoryConfig) -> np.ndarray:
    """Clean positions (STEPS, 3)."""
    times = cfg.dt * np.arange(STEPS)
    if rng.random() < 0.5:
        try:
            throw = sample_throw(room, rng, 1, 3, t_end=STEPS * cfg.dt, max_tries=200)
            return throw.pos[:STEPS]
        except RuntimeError:
            pass
    p0 = rng.uniform(room.lo + 0.3, np.minimum(room.hi - 0.3, [np.inf, np.inf, 2.2]))
    direction = rng.normal(size=3)
    direction[2] = 0.5 * direction[2] + 0.3
    v0 = rng.uniform(3.0, 10.0) * direction / np.linalg.norm(direction)
    return simulate(room, p0, v0, t_end=STEPS * cfg.dt).sample(times)[0]


def generate_bounces(out: Path, cfg: TrajectoryConfig, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    (out / "rooms").mkdir(parents=True, exist_ok=True)
    n_train, n_test = SPLITS["train"][0], SPLITS["test_rooms"][0]
    rooms = [sample_bounce_room(rng) for _ in range(n_train + n_test)]
    for i, room in enumerate(rooms):
        points, normals = sample_cloud(room, cfg.n_points, rng)
        np.savez_compressed(out / "rooms" / f"room_{i:04d}.npz", points=points.astype(np.float32),
                            normals=normals.astype(np.float32))
    names = list(SPLITS)
    positions, room_id, split = [], [], []
    for s, name in enumerate(names):
        first, count = (n_train, n_test) if name == "test_rooms" else (0, n_train)
        for i in range(first, first + count):
            for _ in range(SPLITS[name][1]):
                positions.append(sample_bounce_throw(rooms[i], rng, cfg))
                room_id.append(i)
                split.append(s)
    np.savez_compressed(out / "trajectories.npz", positions=np.array(positions, np.float32),
                        room_id=np.array(room_id), split=np.array(split), split_names=np.array(names))
    manifest = {"seed": seed, "throws": {n: int(np.sum(np.array(split) == i)) for i, n in enumerate(names)}}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return manifest


if __name__ == "__main__":
    print(generate_bounces(Path("data/bounces"), TrajectoryConfig()))
