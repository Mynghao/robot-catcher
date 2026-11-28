"""Training data in the catching setup: make_room stages 1-4, the arm's pillar, and catchable throws.

Same file format as generate_data.py. Throw region, speeds, catch zone and bounce counts per stage follow
catcher/throws.py. Differences: the pillar (in its usual place for half the rooms, moved for a quarter,
absent for a quarter), throws aimed at boards more often, and 25% of throws in random directions.

    python -m catcher.trajectory.generate_main_rooms
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from catcher.ball_sim import simulate
from catcher.pillar import PILLAR_XY, add_pillar, inside_pillar
from catcher.room import Material, Room, make_room
from catcher.throws import (MAX_THROW_SPEED, STAGE_BOUNCES, THROW_HI, THROW_LO, Throw, _random_catch_point,
                            _velocity_to_hit, first_catchable_index)

from .config import TrajectoryConfig
from .generate_data import sample_cloud

STEPS = 200
STAGES = (1, 2, 2, 3, 3, 4, 4)
FIXED_BOARD = Material("fixed_board", restitution=0.625, friction=0.225)   # mid-range of random boards
SPLITS = {"train": 40, "val_throws": 4, "test_rooms": 20}


def sample_setup(stage: int, rng: np.random.Generator, pillar: str = "fixed"):
    """A room and its pillar position (None without one)."""
    room, xy = make_room(stage, rng), None
    if pillar == "mixed":
        pillar = rng.choice(["fixed", "fixed", "moved", "none"])
    if pillar == "fixed":
        xy = PILLAR_XY
    elif pillar == "moved":
        r, a = rng.uniform(0.45, 1.2), rng.uniform(-np.pi, np.pi)
        xy = r * np.array([np.cos(a), np.sin(a)])
    return (add_pillar(room, xy) if xy is not None else room), xy


def sample_catchable(room: Room, xy, stage: int, rng, board_bias=0.0, t_end=STEPS * 0.01, max_tries=400,
                     require_board=False):
    """catcher.throws.sample_throw, with the pillar in the room and optional aiming at boards. None if unlucky."""
    times = 0.01 * np.arange(round(t_end / 0.01))
    lo, hi = STAGE_BOUNCES[stage]
    boards = [p for p in room.panels if p.name.startswith("board")]
    panels = [p for p in room.panels if p.name not in ("floor", "ceiling", "wall_x+") and not p.name.startswith("pillar")]
    for _ in range(max_tries):
        p0 = rng.uniform(THROW_LO, THROW_HI)
        if hi == 0:
            target, T = _random_catch_point(rng), rng.uniform(0.8, 1.4)
        else:
            pool = boards if boards and (require_board or rng.random() < board_bias) else panels
            panel = pool[rng.integers(len(pool))]
            a, b = rng.uniform(-0.9, 0.9, size=2)
            target = panel.center + a * panel.half_extents[0] * panel.u + b * panel.half_extents[1] * panel.v
            T = rng.uniform(0.3, 0.9)
        v0 = _velocity_to_hit(p0, target, T)
        if np.linalg.norm(v0) > MAX_THROW_SPEED or (xy is not None and inside_pillar(p0, xy)):
            continue
        traj = simulate(room, p0, v0, t_end=t_end)
        pos, vel = traj.sample(times)
        ci = first_catchable_index(pos)
        if ci is None or not lo <= traj.num_bounces_before(times[ci]) <= hi:
            continue
        if require_board and not any(room.panels[b.panel_index].name.startswith("board")
                                     for b in traj.bounces if b.t <= times[ci]):
            continue
        return Throw(room, p0, v0, traj, times, pos, vel, ci, traj.num_bounces_before(times[ci]))
    return None


def sample_weighted_cloud(room: Room, n: int, rng, share: float = 0.5):
    """Like sample_cloud, with `share` of the points on boards and the pillar. Also returns an is_object label."""
    groups = [[p for p in room.panels if p.name.startswith(("board", "pillar")) == obj] for obj in (True, False)]
    n_obj = round(share * n) if groups[0] else 0
    parts = [(*sample_cloud(Room(g), k, rng), np.full(k, obj))
             for g, k, obj in ((groups[0], n_obj, True), (groups[1], n - n_obj, False)) if k]
    return tuple(np.concatenate(x) for x in zip(*parts))


def wall_inputs(room: Room, cfg: TrajectoryConfig, rng):
    """Patches and centers for a room, the way cfg was trained."""
    import torch
    from .model import build_wall_patches
    obj = None
    if cfg.object_fraction > 0:
        points, normals, obj = sample_weighted_cloud(room, cfg.n_points, rng)
        obj = torch.from_numpy(obj)
    else:
        points, normals = sample_cloud(room, cfg.n_points, rng)
    f32 = lambda x: torch.tensor(x, dtype=torch.float32)
    return build_wall_patches(f32(points), cfg, f32(normals) if cfg.use_normals else None, obj)


def fix_boards(room: Room) -> Room:
    """The same room with every board at the average bounciness."""
    return Room([replace(p, material=FIXED_BOARD) if p.name.startswith("board") else p for p in room.panels],
                room.lo, room.hi)


def board_throw(room: Room, xy, rng) -> np.ndarray:
    """A throw whose first bounce is off a board, whether or not it can then be caught."""
    boards = [p for p in room.panels if p.name.startswith("board")]
    while True:
        p0 = rng.uniform(THROW_LO, THROW_HI)
        panel = boards[rng.integers(len(boards))]
        a, b = rng.uniform(-0.9, 0.9, size=2)
        target = panel.center + a * panel.half_extents[0] * panel.u + b * panel.half_extents[1] * panel.v
        v0 = _velocity_to_hit(p0, target, rng.uniform(0.3, 0.9))
        if np.linalg.norm(v0) > MAX_THROW_SPEED or (xy is not None and inside_pillar(p0, xy)):
            continue
        traj = simulate(room, p0, v0, t_end=STEPS * 0.01)
        if traj.bounces and room.panels[traj.bounces[0].panel_index].name.startswith("board"):
            return traj.sample(0.01 * np.arange(STEPS))[0]


def random_throw(room: Room, xy, rng) -> np.ndarray:
    while True:
        p0 = rng.uniform(room.lo + 0.3, np.minimum(room.hi - 0.3, [np.inf, np.inf, 2.2]))
        if xy is None or not inside_pillar(p0, xy):
            break
    d = rng.normal(size=3) * [1, 1, 0.5] + [0, 0, 0.3]
    v0 = rng.uniform(3.0, 10.0) * d / np.linalg.norm(d)
    return simulate(room, p0, v0, t_end=STEPS * 0.01).sample(0.01 * np.arange(STEPS))[0]


def build(job):
    i, seed, kind, stages, board_bias, p_random, share, board_only, fixed = job
    rng = np.random.default_rng([seed, i])
    stage = stages[i % len(stages)]
    room, xy = sample_setup(stage, rng, "mixed")
    if fixed:
        room = fix_boards(room)
    counts = [("train", SPLITS["train"]), ("val_throws", SPLITS["val_throws"])] if kind == "train" else [("test_rooms", SPLITS["test_rooms"])]
    out, board, fallback = [], 0, 0
    for name, n in counts:
        for _ in range(n):
            if board_only:
                out.append((name, board_throw(room, xy, rng)))
                board += 1
                continue
            # A quarter random, and some direct throws in every room, not just stage 1.
            u, th = rng.random(), None
            if u > p_random:
                th = sample_catchable(room, xy, 1 if u < p_random + 0.15 else stage, rng, board_bias=board_bias)
                fallback += th is None
            out.append((name, th.pos if th else random_throw(room, xy, rng)))
            board += th is not None and any(room.panels[b.panel_index].name.startswith("board")
                                            for b in th.traj.bounces if b.t <= th.times[th.catch_index])
    if share > 0:
        points, normals, obj = sample_weighted_cloud(room, TrajectoryConfig().n_points, rng, share)
    else:
        points, normals = sample_cloud(room, TrajectoryConfig().n_points, rng)
        obj = np.zeros(len(points), bool)
    return i, points, normals, obj, out, board, fallback


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/main_rooms")
    ap.add_argument("--rooms", type=int, default=800)
    ap.add_argument("--test-rooms", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", type=int, nargs="+", default=STAGES, help="room stages, cycled over rooms")
    ap.add_argument("--board-bias", type=float, default=0.6, help="chance an aimed throw targets a board")
    ap.add_argument("--random-share", type=float, default=0.25, help="throws in random directions")
    ap.add_argument("--object-share", type=float, default=0.0, help="share of points on boards and the pillar")
    ap.add_argument("--board-only", action="store_true", help="every throw hits a board first; catchability ignored")
    ap.add_argument("--fixed-boards", action="store_true", help="all boards get the average bounciness")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "rooms").mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.seed, "train" if i < args.rooms else "test", tuple(args.stages), args.board_bias,
             args.random_share, args.object_share, args.board_only, args.fixed_boards) for i in range(args.rooms + args.test_rooms)]
    names, pos, rid, split, board, fallback = list(SPLITS), [], [], [], 0, 0
    with Pool() as pool:
        for i, points, normals, obj, throws, b, f in pool.imap(build, jobs):
            np.savez_compressed(out / "rooms" / f"room_{i:04d}.npz", points=points.astype(np.float32), normals=normals.astype(np.float32), is_object=obj)
            for name, p in throws:
                pos.append(p.astype(np.float32)); rid.append(i); split.append(names.index(name))
            board += b; fallback += f
    np.savez_compressed(out / "trajectories.npz", positions=np.array(pos), room_id=np.array(rid),
                        split=np.array(split), split_names=np.array(names))
    info = {"seed": args.seed, "stages": list(args.stages), "throws": len(pos), "board_only": args.board_only, "fixed_boards": args.fixed_boards, "hit_board_before_catch": int(board), "catchable_failed_used_random": int(fallback)}
    (out / "manifest.json").write_text(json.dumps(info))
    print(info)


if __name__ == "__main__":
    main()
