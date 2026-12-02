"""Stage 1 data: no-bounce parabolic throws in random rooms (trajectory_model_plan.md section 2).

Every throw goes through the event-driven simulator, which finds surface crossings exactly.
That catches a ball clipping a corner between two 10 ms samples, which checking the
samples alone would miss.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from catcher.ball_sim import simulate
from catcher.room import MATERIALS, Panel, Room, box_room

from .config import TrajectoryConfig

CLEARANCE_MARGIN = 0.05  # section 2.2: reject throws within r + this of any surface
MAX_PARABOLA_RESIDUAL = 1e-3  # section 2.3


@dataclass
class StageRoom:
    room: Room  # panels in the robot base frame, ready for the simulator
    width: float
    depth: float
    height: float
    yaw: float
    base: np.ndarray  # robot base position in room coordinates (x, y)
    obstacles: list[tuple[np.ndarray, np.ndarray]]  # (center, half size) in room coordinates

    def to_world(self, points: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        xy = points[..., :2] - self.base
        return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1], points[..., 2]], axis=-1)

    def rotate(self, vector: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]])


def _obstacle_panels(center: np.ndarray, half: np.ndarray, index: int) -> list[Panel]:
    """The six faces of a box, in room coordinates."""
    ex, ey, ez = np.eye(3)
    material = MATERIALS["plywood"]
    panels = []
    for sign in (1.0, -1.0):
        panels += [
            Panel(f"obstacle_{index}_x{sign:+.0f}", center + sign * half[0] * ex, sign * ex, ey, (half[1], half[2]), material),
            Panel(f"obstacle_{index}_y{sign:+.0f}", center + sign * half[1] * ey, sign * ey, ex, (half[0], half[2]), material),
            Panel(f"obstacle_{index}_z{sign:+.0f}", center + sign * half[2] * ez, sign * ez, ex, (half[0], half[1]), material),
        ]
    return panels


def sample_room(rng: np.random.Generator) -> StageRoom:
    """Section 2.1: a box room rotated about z, floor at z = 0, with the robot at least 1 m
    from the side walls, and 0-2 box obstacles standing on the floor away from the robot."""
    width, depth = rng.uniform(4.0, 10.0, size=2)
    height = rng.uniform(3.0, 6.0)
    limit = np.array([width / 2 - 1.0, depth / 2 - 1.0])
    base = rng.uniform(-limit, limit)

    obstacles = []
    for _ in range(rng.integers(0, 3)):
        half = rng.uniform([0.2, 0.2, 0.2], [0.6, 0.6, 0.8])
        while True:
            center_xy = rng.uniform([-width / 2 + half[0], -depth / 2 + half[1]],
                                    [width / 2 - half[0], depth / 2 - half[1]])
            if np.linalg.norm(center_xy - base) > 1.5:
                break
        obstacles.append((np.array([center_xy[0], center_xy[1], half[2]]), half))

    local = box_room([-width / 2, -depth / 2, 0.0], [width / 2, depth / 2, height])
    panels = list(local.panels)
    for i, (center, half) in enumerate(obstacles):
        panels += _obstacle_panels(center, half, i)

    stage_room = StageRoom(local, width, depth, height, rng.uniform(-np.pi, np.pi), base, obstacles)
    world = [Panel(p.name, stage_room.to_world(p.center), stage_room.rotate(p.normal), stage_room.rotate(p.u),
                   p.half_extents, p.material) for p in panels]
    corners = stage_room.to_world(np.array([[x, y, 0.0] for x in (-width / 2, width / 2) for y in (-depth / 2, depth / 2)]))
    stage_room.room = Room(world, np.array([*corners[:, :2].min(0), 0.0]), np.array([*corners[:, :2].max(0), height]))
    return stage_room


def distance_to_surfaces(room: Room, points: np.ndarray) -> np.ndarray:
    """Distance from each point (..., 3) to the nearest panel. Exact for bounded rectangles."""
    nearest = np.full(points.shape[:-1], np.inf)
    for panel in room.panels:
        d = points - panel.center
        along_n = np.abs(d @ panel.normal)
        along_u = np.maximum(np.abs(d @ panel.u) - panel.half_extents[0], 0.0)
        along_v = np.maximum(np.abs(d @ panel.v) - panel.half_extents[1], 0.0)
        nearest = np.minimum(nearest, np.sqrt(along_n**2 + along_u**2 + along_v**2))
    return nearest


def _inside_obstacle(room: StageRoom, p: np.ndarray) -> bool:
    return any(np.all(np.abs(p - center) <= half) for center, half in room.obstacles)


def sample_throws(stage_room: StageRoom, n: int, rng: np.random.Generator, cfg: TrajectoryConfig) -> tuple[dict, float]:
    """Section 2.2, by rejection. Returns n throws in the robot base frame and the acceptance rate."""
    times = cfg.dt * np.arange(cfg.window_steps)
    t_end = cfg.window_steps * cfg.dt
    w, d, h = stage_room.width, stage_room.depth, stage_room.height
    clearance = cfg.ball_radius + CLEARANCE_MARGIN
    low = [-w / 2 + 0.5, -d / 2 + 0.5, 0.5]
    high = [w / 2 - 0.5, d / 2 - 0.5, min(2.5, h - 0.5)]
    positions, p0s, v0s = [], [], []
    tried = 0
    while len(positions) < n:
        tried += 1
        p_local = rng.uniform(low, high)
        if _inside_obstacle(stage_room, p_local):
            continue
        speed = rng.uniform(3.0, 10.0)
        azimuth = rng.uniform(0.0, 2 * np.pi)
        elevation = np.radians(rng.uniform(-10.0, 60.0))
        v_local = speed * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        p0, v0 = stage_room.to_world(p_local), stage_room.rotate(v_local)
        trajectory = simulate(stage_room.room, p0, v0, t_end=t_end)
        if trajectory.bounces:
            continue
        pos, _ = trajectory.sample(times)
        if distance_to_surfaces(stage_room.room, pos).min() < clearance:
            continue
        positions.append(pos)
        p0s.append(p0)
        v0s.append(v0)
    return {"positions": np.stack(positions), "p0": np.stack(p0s), "v0": np.stack(v0s)}, n / tried


def sample_cloud(room: Room, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Section 2.1: n points (n, 3) and their surface normals, area-weighted across all panels."""
    areas = np.array([p.area for p in room.panels])
    index = rng.choice(len(room.panels), size=n, p=areas / areas.sum())
    ab = rng.uniform(-1.0, 1.0, size=(n, 2))
    centers = np.stack([p.center for p in room.panels])
    us = np.stack([p.u * p.half_extents[0] for p in room.panels])
    vs = np.stack([p.v * p.half_extents[1] for p in room.panels])
    normals = np.stack([p.normal for p in room.panels])
    points = centers[index] + ab[:, :1] * us[index] + ab[:, 1:] * vs[index]
    return points, normals[index]


def parabola_residuals(positions: np.ndarray, cfg: TrajectoryConfig) -> np.ndarray:
    """Section 2.3: per-throw maximum distance from the best fit of p0 + v0 t + g t^2 / 2. Shape (N,)."""
    t = cfg.dt * np.arange(positions.shape[1])
    y = positions - 0.5 * np.array(cfg.gravity) * t[None, :, None] ** 2
    A = np.stack([np.ones_like(t), t], axis=1)
    fit = A @ (np.linalg.pinv(A) @ y)
    return np.linalg.norm(y - fit, axis=-1).max(axis=1)


# Section 2.4. Split name -> (number of rooms, throws per room, shares rooms with).
SPLITS = {"train": (50, 200), "val_throws": (50, 20), "test_rooms": (10, 50), "overfit": (1, 32)}


def generate_stage1(out_dir: Path, cfg: TrajectoryConfig, seed: int = 0, log=print) -> dict:
    """Write data/stage1: one file per room, plus trajectories.npz with a split label per throw."""
    rng = np.random.default_rng(seed)
    (out_dir / "rooms").mkdir(parents=True, exist_ok=True)

    train_rooms = [sample_room(rng) for _ in range(SPLITS["train"][0])]
    test_rooms = [sample_room(rng) for _ in range(SPLITS["test_rooms"][0])]
    overfit_rooms = [sample_room(rng) for _ in range(SPLITS["overfit"][0])]
    assignments = [("train", train_rooms, 0), ("val_throws", train_rooms, 0),
                   ("test_rooms", test_rooms, len(train_rooms)),
                   ("overfit", overfit_rooms, len(train_rooms) + len(test_rooms))]

    for room_id, stage_room in enumerate(train_rooms + test_rooms + overfit_rooms):
        points, normals = sample_cloud(stage_room.room, cfg.n_points, rng)
        np.savez_compressed(out_dir / "rooms" / f"room_{room_id:04d}.npz", room_id=room_id,
                            points=points.astype(np.float32), normals=normals.astype(np.float32),
                            width=stage_room.width, depth=stage_room.depth, height=stage_room.height,
                            yaw=stage_room.yaw, base=stage_room.base,
                            obstacle_centers=np.array([c for c, _ in stage_room.obstacles]).reshape(-1, 3),
                            obstacle_half_sizes=np.array([h for _, h in stage_room.obstacles]).reshape(-1, 3))

    columns: dict[str, list] = {"positions": [], "p0": [], "v0": [], "room_id": [], "split": []}
    acceptance = []
    split_names = list(SPLITS)
    for split, rooms, first_id in assignments:
        per_room = SPLITS[split][1]
        for i, stage_room in enumerate(rooms):
            throws, rate = sample_throws(stage_room, per_room, rng, cfg)
            acceptance.append(rate)
            for key in ("positions", "p0", "v0"):
                columns[key].append(throws[key])
            columns["room_id"].append(np.full(per_room, first_id + i))
            columns["split"].append(np.full(per_room, split_names.index(split)))
        log(f"{split}: {len(rooms)} rooms x {per_room} throws, acceptance so far {np.mean(acceptance):.1%}")

    positions = np.concatenate(columns["positions"])
    residuals = parabola_residuals(positions, cfg)
    if residuals.max() >= MAX_PARABOLA_RESIDUAL:
        raise RuntimeError(f"parabola check failed: max residual {residuals.max()} m")
    data = {key: np.concatenate(columns[key]) for key in ("p0", "v0", "room_id", "split")}
    np.savez_compressed(out_dir / "trajectories.npz", positions=positions.astype(np.float32),
                        times=cfg.dt * np.arange(cfg.window_steps), split_names=np.array(split_names), **data)
    manifest = {
        "seed": seed,
        "throws": {name: int((data["split"] == i).sum()) for i, name in enumerate(split_names)},
        "acceptance_mean": float(np.mean(acceptance)),
        "acceptance_lowest_room": float(np.min(acceptance)),
        "max_parabola_residual_m": float(residuals.max()),
        "steps": cfg.window_steps,
        "dt": cfg.dt,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------- single-bounce data

BOUNCE_SPLITS = {"train": (1000, 40), "val_throws": (1000, 4), "test_rooms": (100, 20), "overfit": (1, 32)}
CLOUD_OBJECT_SHARE = 0.4  # share of cloud points on objects, as if scanned more closely than the walls
TARGET_OBJECT_SHARE = 0.75  # share of throws aimed at objects
MAX_LAUNCH_SPEED = 12.0


def sample_bounce_throws(scene, n: int, rng: np.random.Generator, cfg: TrajectoryConfig) -> tuple[dict, float]:
    """n throws that bounce exactly once in the window, plus the acceptance rate.

    Each throw is designed backwards: pick where, when, how fast and at what angle the ball hits,
    then solve for the launch. The simulator then confirms that this is the first and only bounce.
    """
    from catcher.ball_sim import GRAVITY, CompiledRoom
    from .scenes import SurfaceSampler, surface_type

    sampler = SurfaceSampler(scene)
    compiled = CompiledRoom(scene.room)
    duration = cfg.window_steps * cfg.dt
    times = cfg.dt * np.arange(cfg.window_steps)
    keys = ("positions", "p0", "v0", "bounce_time", "bounce_position", "bounce_normal", "v_in", "v_out", "surface_type")
    rows: dict[str, list] = {k: [] for k in keys}
    tried = 0
    while len(rows["p0"]) < n:
        batch = 64
        tried += batch
        target, normal, _ = sampler.sample(batch, rng, object_share=TARGET_OBJECT_SHARE, random_side=True)
        t_bounce = rng.uniform(0.15, 0.85, size=batch)
        speed = rng.uniform(2.5, 9.0, size=batch)
        cos_angle = rng.uniform(np.cos(np.radians(75.0)), 1.0, size=batch)  # uniform over the cone's solid angle
        spin = rng.uniform(0.0, 2 * np.pi, size=batch)
        helper = np.where(np.abs(normal[:, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        tangent = np.cross(normal, helper)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        other = np.cross(normal, tangent)
        sin_angle = np.sqrt(1.0 - cos_angle**2)
        v_in = -speed[:, None] * (cos_angle[:, None] * normal + sin_angle[:, None]
                                  * (np.cos(spin)[:, None] * tangent + np.sin(spin)[:, None] * other))
        v0 = v_in - GRAVITY * t_bounce[:, None]
        p0 = target - v_in * t_bounce[:, None] + 0.5 * GRAVITY * t_bounce[:, None] ** 2
        ok = scene.inside_room(p0, margin=0.05) & (np.linalg.norm(v0, axis=1) <= MAX_LAUNCH_SPEED)
        for sphere in scene.room.spheres:  # the sphere test only sees hits from outside
            ok &= np.linalg.norm(p0 - sphere.center, axis=1) > sphere.radius + 1e-6
        for i in np.flatnonzero(ok):
            trajectory = simulate(scene.room, p0[i], v0[i], t_end=duration, compiled=compiled)
            if len(trajectory.bounces) != 1 or trajectory.at_rest:
                continue
            bounce = trajectory.bounces[0]
            # The designed impact must be the first thing the ball hits.
            if abs(bounce.t - t_bounce[i]) > 1e-6 or np.abs(bounce.position - target[i]).max() > 1e-5:
                continue
            pos, _ = trajectory.sample(times)
            toward_ball = -np.sign(bounce.normal @ bounce.v_in) * bounce.normal
            for key, value in zip(keys, (pos, p0[i], v0[i], bounce.t, bounce.position, toward_ball, bounce.v_in,
                                         bounce.v_out, surface_type(bounce.surface))):
                rows[key].append(value)
    return {k: np.array(v[:n]) for k, v in rows.items()}, len(rows["p0"]) / tried


def bounce_residuals(throws: dict, restitution: float, cfg: TrajectoryConfig) -> tuple[np.ndarray, np.ndarray]:
    """Checks from the stored arrays alone, without the simulator. Per throw:

    - the largest distance (m) between the stored positions and the two parabolas implied by
      (p0, v0) before the bounce and (bounce_position, v_out) after it;
    - the error (m/s) in v_out against the bounce law about the stored normal.
    """
    g = np.array(cfg.gravity)
    t = cfg.dt * np.arange(throws["positions"].shape[1])[None, :, None]
    tb = throws["bounce_time"][:, None, None]
    before = throws["p0"][:, None] + throws["v0"][:, None] * t + 0.5 * g * t**2
    tau = t - tb
    after = throws["bounce_position"][:, None] + throws["v_out"][:, None] * tau + 0.5 * g * tau**2
    expected = np.where(t < tb, before, after)
    position_error = np.linalg.norm(throws["positions"] - expected, axis=-1).max(axis=1)
    n, v_in = throws["bounce_normal"], throws["v_in"]
    normal_speed = np.einsum("ij,ij->i", v_in, n)[:, None]
    law = v_in - (1.0 + restitution) * normal_speed * n
    return position_error, np.linalg.norm(throws["v_out"] - law, axis=1)


def _bounce_scene_job(args):
    """One scene's cloud and throws. Runs in a worker process, so it takes and returns plain data."""
    seed, n_throws, restitution, cfg = args
    from catcher.room import Material
    from .scenes import SurfaceSampler, sample_scene

    rng = np.random.default_rng(seed)
    scene = sample_scene(rng, Material("fixed", restitution=restitution, friction=0.0))
    points, normals, types = SurfaceSampler(scene).sample(cfg.n_points, rng, object_share=CLOUD_OBJECT_SHARE)
    throws, acceptance = sample_bounce_throws(scene, n_throws, rng, cfg)
    room = {"points": points.astype(np.float32), "normals": normals.astype(np.float32), "point_type": types.astype(np.uint8),
            "width": scene.width, "depth": scene.depth, "height": scene.height, "yaw": scene.yaw, "base": scene.base,
            "objects_json": json.dumps(scene.objects)}
    return room, throws, acceptance


def generate_single_bounce(out_dir: Path, cfg: TrajectoryConfig, restitution: float = 0.5, seed: int = 0,
                           workers: int = 8, splits: dict | None = None, log=print) -> dict:
    """Write a single-bounce dataset in the same layout as generate_stage1, plus bounce metadata per throw."""
    from multiprocessing import Pool
    from .scenes import SURFACE_TYPES

    splits = splits or BOUNCE_SPLITS
    (out_dir / "rooms").mkdir(parents=True, exist_ok=True)
    # val_throws shares the train scenes, so those scenes generate both splits' throws in one go.
    groups = [("train", splits["train"][0], splits["train"][1] + splits["val_throws"][1]),
              ("test_rooms", *splits["test_rooms"]), ("overfit", *splits["overfit"])]
    jobs = [(name, n_throws) for name, n_scenes, n_throws in groups for _ in range(n_scenes)]
    seeds = np.random.SeedSequence(seed).spawn(len(jobs))
    args = [(s, n_throws, restitution, cfg) for s, (_, n_throws) in zip(seeds, jobs)]

    split_names = list(splits)
    columns: dict[str, list] = {}
    acceptance = []
    pool = Pool(workers) if workers > 1 else None
    results = pool.imap(_bounce_scene_job, args, chunksize=4) if pool else map(_bounce_scene_job, args)
    with pool or contextlib.nullcontext():
        for room_id, (room, throws, rate) in enumerate(results):
            name = jobs[room_id][0]
            np.savez_compressed(out_dir / "rooms" / f"room_{room_id:04d}.npz", room_id=room_id, **room)
            n = len(throws["p0"])
            label = np.full(n, split_names.index(name))
            if name == "train":  # the last few throws of each train scene are held out
                label[splits["train"][1]:] = split_names.index("val_throws")
            for key, value in {**throws, "room_id": np.full(n, room_id), "split": label}.items():
                columns.setdefault(key, []).append(value)
            acceptance.append(rate)
            if (room_id + 1) % 200 == 0:
                log(f"{room_id + 1}/{len(jobs)} scenes, acceptance so far {np.mean(acceptance):.1%}")

    data = {k: np.concatenate(v) for k, v in columns.items()}
    position_error, law_error = bounce_residuals(data, restitution, cfg)
    if position_error.max() >= MAX_PARABOLA_RESIDUAL or law_error.max() >= 1e-6:
        raise RuntimeError(f"bounce check failed: position {position_error.max()} m, bounce law {law_error.max()} m/s")
    data["positions"] = data["positions"].astype(np.float32)
    np.savez_compressed(out_dir / "trajectories.npz", times=cfg.dt * np.arange(cfg.window_steps),
                        split_names=np.array(split_names), surface_names=np.array(SURFACE_TYPES), **data)
    manifest = {
        "seed": seed,
        "restitution": restitution,
        "friction": 0.0,
        "throws": {name: int((data["split"] == i).sum()) for i, name in enumerate(split_names)},
        "scenes": {name: n for name, n, _ in groups},
        "bounces_by_surface": {name: int((data["surface_type"] == i).sum()) for i, name in enumerate(SURFACE_TYPES)},
        "acceptance_mean": float(np.mean(acceptance)),
        "acceptance_lowest_scene": float(np.min(acceptance)),
        "max_position_residual_m": float(position_error.max()),
        "max_bounce_law_error_m_per_s": float(law_error.max()),
        "points_per_cloud": cfg.n_points,
        "steps": cfg.window_steps,
        "dt": cfg.dt,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# Long clips: throws followed through many bounces, until the ball stops or the clip runs out.
LONG_SPLITS = {"train": (3000, 40), "val_throws": (3000, 4), "test_rooms": (100, 20), "overfit": (1, 32)}
LONG_OBJECT_SHARE = 0.6  # share of throws whose first flight is aimed at an object
MAX_CLIP_BOUNCES = 64  # a clip ends here at the latest; also the width of the stored bounce table


def sample_long_throws(scene, n: int, rng: np.random.Generator, steps: int, dt: float, min_bounces: int,
                       min_steps: int) -> tuple[dict, float]:
    """n throws followed for up to `steps` time steps, plus the acceptance rate.

    Each throw starts at a random point in free space and is aimed, along a ballistic arc, at a
    random point on a surface; whatever it hits after that is up to the scene. A clip ends when
    the ball comes to rest (the simulator stops it dead there, which no ball does, so nothing
    after that moment counts as data) or at the last step. `length` is its number of valid steps;
    positions after it hold the place where the ball stopped. Clips with fewer than min_bounces bounces or shorter
    than min_steps are dropped.
    """
    from catcher.ball_sim import GRAVITY, CompiledRoom
    from .scenes import SurfaceSampler, surface_type

    sampler = SurfaceSampler(scene)
    compiled = CompiledRoom(scene.room)
    times = dt * np.arange(steps)
    keys = ("positions", "length", "p0", "v0", "n_bounces", "bounce_times", "bounce_surface")
    rows: dict[str, list] = {k: [] for k in keys}
    tried = 0
    half = np.array([scene.width / 2, scene.depth / 2])
    while len(rows["p0"]) < n:
        batch = 64
        target, _, _ = sampler.sample(batch, rng, object_share=LONG_OBJECT_SHARE)
        local = np.column_stack([rng.uniform(-half, half, size=(batch, 2)), rng.uniform(0.3, scene.height - 0.2, size=batch)])
        p0 = scene.to_world(local)
        flight = rng.uniform(0.15, 0.9, size=(batch, 1))
        v0 = (target - p0) / flight - 0.5 * GRAVITY * flight
        speed = np.linalg.norm(v0, axis=1)
        ok = scene.in_free_space(p0) & (speed >= 2.5) & (speed <= MAX_LAUNCH_SPEED)
        tried += int(ok.sum())
        for i in np.flatnonzero(ok):
            trajectory = simulate(scene.room, p0[i], v0[i], t_end=steps * dt, max_bounces=MAX_CLIP_BOUNCES, compiled=compiled)
            alive = trajectory.t_end if trajectory.at_rest else steps * dt
            length = min(steps, int(np.floor(alive / dt + 1e-9)) + 1)
            bounces = [b for b in trajectory.bounces if b.t <= (length - 1) * dt]
            if len(bounces) < min_bounces or length < min_steps:
                continue
            pos, _ = trajectory.sample(times)
            if not scene.inside_room(pos, margin=-1e-6).all():
                continue  # the ball got out of the room: never seen, but it must not become data
            bounce_times = np.full(MAX_CLIP_BOUNCES, np.inf)
            bounce_surface = np.full(MAX_CLIP_BOUNCES, -1, dtype=np.int8)
            bounce_times[:len(bounces)] = [b.t for b in bounces]
            bounce_surface[:len(bounces)] = [surface_type(b.surface) for b in bounces]
            for key, value in zip(keys, (pos, length, p0[i], v0[i], len(bounces), bounce_times, bounce_surface)):
                rows[key].append(value)
    return {k: np.array(v[:n]) for k, v in rows.items()}, len(rows["p0"]) / max(tried, 1)


def free_flight_residual(throws: dict, dt: float, gravity) -> float:
    """Largest departure (m) of the stored positions from free flight, away from bounces.

    Three samples in a row with no bounce among them lie on one parabola, so the middle one's
    second difference is gravity times dt squared. Needs nothing but the stored arrays.
    """
    positions = throws["positions"].astype(np.float64)
    steps = positions.shape[1]
    residual = np.linalg.norm(positions[:, 2:] - 2 * positions[:, 1:-1] + positions[:, :-2] - np.array(gravity) * dt**2, axis=-1)
    middle = np.arange(1, steps - 1)
    inside = middle[None, :] + 1 < throws["length"][:, None]
    # Bounces between the first and last of the three samples, counted from the bounce table.
    before = (throws["bounce_times"][:, None, :] <= ((middle - 1) * dt)[None, :, None]).sum(-1)
    through = (throws["bounce_times"][:, None, :] <= ((middle + 1) * dt)[None, :, None]).sum(-1)
    return float(residual[inside & (before == through)].max())


def _long_scene_job(args):
    """One scene's cloud and long clips. Runs in a worker process, so it takes and returns plain data."""
    seed, n_throws, restitution, cfg, steps, min_bounces, min_steps = args
    from catcher.room import Material
    from .scenes import SurfaceSampler, sample_scene

    rng = np.random.default_rng(seed)
    scene = sample_scene(rng, Material("fixed", restitution=restitution, friction=0.0))
    points, normals, types = SurfaceSampler(scene).sample(cfg.n_points, rng, object_share=CLOUD_OBJECT_SHARE)
    throws, acceptance = sample_long_throws(scene, n_throws, rng, steps, cfg.dt, min_bounces, min_steps)
    throws["residual"] = np.full(n_throws, free_flight_residual(throws, cfg.dt, cfg.gravity))
    throws["positions"] = throws["positions"].astype(np.float32)
    room = {"points": points.astype(np.float32), "normals": normals.astype(np.float32), "point_type": types.astype(np.uint8),
            "width": scene.width, "depth": scene.depth, "height": scene.height, "yaw": scene.yaw, "base": scene.base,
            "objects_json": json.dumps(scene.objects)}
    return room, throws, acceptance


def generate_long_clips(out_dir: Path, cfg: TrajectoryConfig, restitution: float = 0.5, seed: int = 0, workers: int = 8,
                        splits: dict | None = None, seconds: float = 4.0, min_bounces: int = 5,
                        min_seconds: float = 1.0, log=print) -> dict:
    """Write a dataset of long, many-bounce clips in the layout of generate_single_bounce.

    Scenes come from the same sampler and seeds. Each throw adds its valid `length` in steps and
    a table of its bounces (time and kind of surface) in place of the single-bounce columns.
    """
    from multiprocessing import Pool
    from .scenes import SURFACE_TYPES

    splits = splits or LONG_SPLITS
    steps = round(seconds / cfg.dt)
    (out_dir / "rooms").mkdir(parents=True, exist_ok=True)
    # val_throws shares the train scenes, so those scenes generate both splits' throws in one go.
    groups = [("train", splits["train"][0], splits["train"][1] + splits["val_throws"][1]),
              ("test_rooms", *splits["test_rooms"]), ("overfit", *splits["overfit"])]
    jobs = [(name, n_throws) for name, n_scenes, n_throws in groups for _ in range(n_scenes)]
    seeds = np.random.SeedSequence(seed).spawn(len(jobs))
    args = [(s, n_throws, restitution, cfg, steps, min_bounces, round(min_seconds / cfg.dt))
            for s, (_, n_throws) in zip(seeds, jobs)]

    split_names = list(splits)
    columns: dict[str, list] = {}
    acceptance = []
    pool = Pool(workers) if workers > 1 else None
    results = pool.imap(_long_scene_job, args, chunksize=4) if pool else map(_long_scene_job, args)
    with pool or contextlib.nullcontext():
        for room_id, (room, throws, rate) in enumerate(results):
            name = jobs[room_id][0]
            np.savez_compressed(out_dir / "rooms" / f"room_{room_id:04d}.npz", room_id=room_id, **room)
            n = len(throws["p0"])
            label = np.full(n, split_names.index(name))
            if name == "train":  # the last few throws of each train scene are held out
                label[splits["train"][1]:] = split_names.index("val_throws")
            for key, value in {**throws, "room_id": np.full(n, room_id), "split": label}.items():
                columns.setdefault(key, []).append(value)
            acceptance.append(rate)
            if (room_id + 1) % 200 == 0:
                log(f"{room_id + 1}/{len(jobs)} scenes, acceptance so far {np.mean(acceptance):.1%}")

    data = {k: np.concatenate(v) for k, v in columns.items()}
    residual = float(data.pop("residual").max())
    if residual >= MAX_PARABOLA_RESIDUAL:
        raise RuntimeError(f"free-flight check failed: {residual} m")
    np.savez_compressed(out_dir / "trajectories.npz", times=cfg.dt * np.arange(steps), split_names=np.array(split_names),
                        surface_names=np.array(SURFACE_TYPES), **data)
    surfaces = data["bounce_surface"]
    alive = data["length"] * cfg.dt
    manifest = {
        "kind": "long_clips",
        "seed": seed,
        "restitution": restitution,
        "friction": 0.0,
        "throws": {name: int((data["split"] == i).sum()) for i, name in enumerate(split_names)},
        "scenes": {name: n for name, n, _ in groups},
        "seconds_per_clip": {"shortest": float(alive.min()), "median": float(np.median(alive)), "longest": float(alive.max()),
                             "share_at_least_3": float((alive >= 3.0).mean())},
        "bounces_per_clip": {"fewest": int(data["n_bounces"].min()), "median": float(np.median(data["n_bounces"])),
                             "most": int(data["n_bounces"].max())},
        "bounces_by_surface": {name: int((surfaces == i).sum()) for i, name in enumerate(SURFACE_TYPES)},
        "first_bounce_by_surface": {name: int((surfaces[:, 0] == i).sum()) for i, name in enumerate(SURFACE_TYPES)},
        "acceptance_mean": float(np.mean(acceptance)),
        "max_free_flight_residual_m": residual,
        "points_per_cloud": cfg.n_points,
        "steps": steps,
        "dt": cfg.dt,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
