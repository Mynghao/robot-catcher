"""Clips of a ball bouncing around furnished rooms (furnished.py), generated in shards and packed.

Every scene has its own seed, so shards can be made in any order, on any number of machines, and
come out the same. A shard holds a few hundred scenes: their point clouds, the wall patches the
model reads, and their clips. `pack` joins the shards into flat arrays that load without parsing.

A clip is one throw, followed until the ball stops bouncing or the clip runs out. Besides the
positions it records every bounce: when, off what kind of thing, off which material, and how much
normal speed that material gives back. The model never sees those; the scores are split by them.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import TrajectoryConfig
from .generate_data import CLOUD_OBJECT_SHARE, LONG_OBJECT_SHARE, MAX_CLIP_BOUNCES, MAX_LAUNCH_SPEED, MAX_PARABOLA_RESIDUAL, free_flight_residual

REST_MIN_UP = 0.02  # a ball that stops bouncing on any slope ends its clip: from there it rolls, which isn't simulated
SPLITS = ("train", "val_throws", "test_rooms", "test_objects", "test_materials", "overfit")
HARD_VARIANTS = ("big_room", "small_room", "cluttered", "stacked")


def split_names(plan) -> tuple[str, ...]:
    """Every split a plan makes. The standard ones keep their numbers, and others follow."""
    return SPLITS + tuple(dict.fromkeys(g.name for g in plan if g.name not in SPLITS))


@dataclass(frozen=True)
class Group:
    """A run of scenes of one kind. The first val_scenes of them hold out val_clips more clips each."""

    name: str
    variant: str
    scenes: int
    clips: int
    val_scenes: int = 0
    val_clips: int = 0
    contact_clips: int = 0  # second version only: short throws at an object from close by, on top of `clips`


def make_plan(train_scenes: int = 100_000, clips: int = 40, test_scenes: int = 500, test_clips: int = 20,
              val_scenes: int = 2000, val_clips: int = 4) -> tuple[Group, ...]:
    return (Group("train", "standard", train_scenes, clips, min(val_scenes, train_scenes), val_clips),
            Group("test_rooms", "standard", test_scenes, test_clips),
            Group("test_objects", "held_out_objects", test_scenes, test_clips),
            Group("test_materials", "shuffled_materials", test_scenes, test_clips),
            Group("overfit", "standard", 1, 32))


def make_plan_v2(train_scenes: int = 100_000, clips: int = 40, contact_clips: int = 40, test_scenes: int = 500,
                 test_clips: int = 20, val_scenes: int = 2000, val_clips: int = 4) -> tuple[Group, ...]:
    """The second version's plan (rooms.py): training rooms with long and contact clips, and a test
    set for each way a room can differ from them."""
    tests = (("test_rooms", "standard"), ("test_objects", "held_out_objects"), ("test_models", "held_out_models"),
             ("test_materials", "shuffled_materials"), ("test_big_room", "big_room"), ("test_small_room", "small_room"),
             ("test_cluttered", "cluttered"))
    return (Group("train", "standard", train_scenes, clips, min(val_scenes, train_scenes), val_clips, contact_clips),
            *(Group(name, variant, test_scenes, test_clips) for name, variant in tests))


def make_blocked_plan(scenes: int = 500, clips: int = 20, name: str = "test_blocked") -> tuple[Group, ...]:
    """One set only, of second-version rooms with things standing inside the arm's reach: for
    testing, or (under another name and seed) for training something on such rooms."""
    return (Group(name, "blocked", scenes, clips),)


_WORLDS: dict = {}


def catalog_of(world: dict):
    """The rooms.Catalog a second-version dataset draws from, read once per process."""
    key = json.dumps(world, sort_keys=True)
    if key not in _WORLDS:
        from .library import Library
        from .rooms import Catalog
        _WORLDS[key] = Catalog(Library(world["library"]), world.get("catalog_seed", 0))
    return _WORLDS[key]


def make_hard_plan(scenes: int = 300, clips: int = 20) -> tuple[Group, ...]:
    """Test sets only, of scenes outside what training covers: one per kind in HARD_VARIANTS."""
    return tuple(Group(f"test_{variant}", variant, scenes, clips) for variant in HARD_VARIANTS)


def _group_of(plan: tuple[Group, ...], scene: int) -> tuple[Group, int]:
    """The group a scene number falls in, and its place within that group."""
    for group in plan:
        if scene < group.scenes:
            return group, scene
        scene -= group.scenes
    raise IndexError("scene number past the end of the plan")


CONTACT_FROM = (0.4, 1.8)  # m from the point a contact clip is aimed at to where it starts
CONTACT_FLIGHT = (0.1, 0.45)  # s until it gets there
CONTACT_TAIL = 0.4  # s kept after its second bounce, or after its first if there is no other


def sample_clips(scene, n: int, rng: np.random.Generator, steps: int, dt: float, min_steps: int = 30,
                 contact: bool = False) -> tuple[dict, dict]:
    """n clips in a furnished scene, and counts of the throws that were turned down.

    A throw starts at a random point in free space, aimed along a ballistic arc at a random point
    on a surface; what it hits after that is up to the scene. The clip ends when the ball stops
    bouncing or at the last step. `length` is its number of valid steps; positions after it hold
    where the ball stopped, and are not data.

    A `contact` clip is a short throw at an object from close by, cut off soon after its second
    bounce: nearly all of it is a ball meeting an object. In a scene without objects it is aimed
    at any surface.
    """
    from catcher.ball_sim import GRAVITY, CompiledRoom, simulate
    from .scenes import SurfaceSampler

    sampler = SurfaceSampler(scene)
    compiled = CompiledRoom(scene.room)
    material_index = {id(m): i for i, m in enumerate(scene.materials)}
    times = dt * np.arange(steps)
    keys = ("positions", "length", "p0", "v0", "n_bounces", "bounce_times", "bounce_surface", "bounce_material",
            "bounce_restitution")
    rows: dict[str, list] = {k: [] for k in keys}
    turned_down = {"tried": 0, "too_short": 0, "no_bounce": 0, "left_room": 0, "inside_solid": 0}
    half = np.array([scene.width / 2, scene.depth / 2])
    while len(rows["p0"]) < n:
        batch = 64
        if contact:
            target, _, _ = sampler.sample(batch, rng, object_share=1.0)
            away = rng.normal(size=(batch, 3))
            p0 = target + away / np.linalg.norm(away, axis=1, keepdims=True) * rng.uniform(*CONTACT_FROM, size=(batch, 1))
            flight = rng.uniform(*CONTACT_FLIGHT, size=(batch, 1))
        else:
            target, _, _ = sampler.sample(batch, rng, object_share=LONG_OBJECT_SHARE)
            local = np.column_stack([rng.uniform(-half, half, size=(batch, 2)), rng.uniform(0.3, scene.height - 0.2, size=batch)])
            p0 = scene.to_world(local)
            flight = rng.uniform(0.15, 0.9, size=(batch, 1))
        v0 = (target - p0) / flight - 0.5 * GRAVITY * flight
        speed = np.linalg.norm(v0, axis=1)
        ok = scene.in_free_space(p0) & (speed >= 2.5) & (speed <= MAX_LAUNCH_SPEED)
        for i in np.flatnonzero(ok):
            if len(rows["p0"]) >= n:
                break
            turned_down["tried"] += 1
            trajectory = simulate(scene.room, p0[i], v0[i], t_end=steps * dt, max_bounces=MAX_CLIP_BOUNCES,
                                  compiled=compiled, rest_min_up=REST_MIN_UP)
            alive = trajectory.t_end if trajectory.at_rest else steps * dt
            length = min(steps, int(np.floor(alive / dt + 1e-9)) + 1)
            bounces = [b for b in trajectory.bounces if b.t <= (length - 1) * dt]
            if contact and bounces:
                length = min(length, int(np.ceil((bounces[min(len(bounces), 2) - 1].t + CONTACT_TAIL) / dt)) + 1)
                bounces = [b for b in bounces if b.t <= (length - 1) * dt]
            if length < min_steps:
                turned_down["too_short"] += 1
                continue
            if not bounces:
                turned_down["no_bounce"] += 1
                continue
            pos, _ = trajectory.sample(times)
            # Neither can happen in a correct simulation. They are checked on every clip all the same,
            # and a clip that fails is dropped and counted.
            if not scene.inside_room(pos, margin=-1e-6).all():
                turned_down["left_room"] += 1
                continue
            if scene.inside_solid(pos[:length], 1e-5).any():
                turned_down["inside_solid"] += 1
                continue
            table = {"bounce_times": np.full(MAX_CLIP_BOUNCES, np.inf),
                     "bounce_surface": np.full(MAX_CLIP_BOUNCES, -1, dtype=np.int16),
                     "bounce_material": np.full(MAX_CLIP_BOUNCES, -1, dtype=np.int16),
                     "bounce_restitution": np.full(MAX_CLIP_BOUNCES, np.nan, dtype=np.float16)}
            k = len(bounces)
            table["bounce_times"][:k] = [b.t for b in bounces]
            table["bounce_surface"][:k] = [scene.surface_type(b.surface) for b in bounces]
            table["bounce_material"][:k] = [material_index[id(b.material)] for b in bounces]
            table["bounce_restitution"][:k] = [b.material.restitution for b in bounces]
            for key, value in {"positions": pos, "length": length, "p0": p0[i], "v0": v0[i],
                               "n_bounces": k, **table}.items():
                rows[key].append(value)
    return {k: np.array(v) for k, v in rows.items()}, turned_down


def scene_job(args) -> dict:
    """One scene: its cloud, its wall patches and its clips. Runs in a worker process."""
    import torch
    from .furnished import describe, sample_furnished_scene
    from .model import build_wall_patches
    from .scenes import SurfaceSampler

    seed, scene_number, variant, n_clips, cfg, steps, world, n_contact = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, scene_number]))
    if world is None:
        scene = sample_furnished_scene(rng, variant)
        points, normals, types = SurfaceSampler(scene).sample(cfg.n_points, rng, object_share=CLOUD_OBJECT_SHARE)
        patches, centers = build_wall_patches(torch.from_numpy(points).float(), cfg, torch.from_numpy(normals).float())
        clips, turned_down = sample_clips(scene, n_clips, rng, steps, cfg.dt)
    else:
        from .rooms import sample_room
        scene = sample_room(rng, catalog_of(world), variant)
        points, normals, types = SurfaceSampler(scene).sample_spaced(rng, cfg.object_spacing, cfg.shell_spacing)
        patches, centers = build_wall_patches(torch.from_numpy(points).float(), cfg, torch.from_numpy(normals).float(),
                                              torch.from_numpy(types >= 3))
        clips, turned_down = sample_clips(scene, n_clips, rng, steps, cfg.dt)
        clips["contact"] = np.zeros(n_clips, dtype=np.int8)
        if n_contact:
            more, more_down = sample_clips(scene, n_contact, rng, steps, cfg.dt, contact=True)
            more["contact"] = np.ones(n_contact, dtype=np.int8)
            clips = {key: np.concatenate([value, more[key]]) for key, value in clips.items()}
            turned_down = {key: value + more_down[key] for key, value in turned_down.items()}
    # Away from bounces, three samples in a row must lie on one parabola. Checked before rounding to float32.
    residual = free_flight_residual(clips, cfg.dt, cfg.gravity)
    clips["positions"] = clips["positions"].astype(np.float32)
    clips["bounce_times"] = clips["bounce_times"].astype(np.float32)
    cloud = {"points": points.astype(np.float32), "normals": normals.astype(np.float16), "point_type": types.astype(np.uint8)} \
        if world is None else {"cloud_points": np.array([len(points), int((types >= 3).sum())])}  # a spaced cloud is not kept: its size differs by room
    return {**cloud,
            "patches": patches.numpy().astype(np.float16), "centers": centers.numpy().astype(np.float32),
            "description": json.dumps(describe(scene)), "clips": clips, "turned_down": turned_down, "residual": residual}


def shard_path(out_dir: Path, shard: int) -> Path:
    return out_dir / "shards" / f"shard_{shard:05d}.npz"


def generate_shard(out_dir: Path, plan: tuple[Group, ...], shard: int, shard_size: int, cfg: TrajectoryConfig,
                   seed: int = 0, seconds: float = 6.0, workers: int = 1, log=print, world: dict | None = None) -> Path:
    """Write one shard, unless it is already there. Returns its path. `world` makes it of second-version
    rooms: {"library": a folder made by library.build_library, "catalog_seed": which kinds are held out}."""
    from multiprocessing import Pool

    path = shard_path(out_dir, shard)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "clouds").mkdir(exist_ok=True)
    total = sum(g.scenes for g in plan)
    numbers = range(shard * shard_size, min((shard + 1) * shard_size, total))
    steps = round(seconds / cfg.dt)
    jobs = []
    for number in numbers:
        group, place = _group_of(plan, number)
        extra = group.val_clips if place < group.val_scenes else 0
        jobs.append((seed, number, group.variant, group.clips + extra, cfg, steps, world, group.contact_clips if world else 0))
    pool = Pool(workers) if workers > 1 else None
    results = pool.imap(scene_job, jobs, chunksize=2) if pool else map(scene_job, jobs)
    rooms: dict[str, list] = {}
    clips: dict[str, list] = {}
    turned_down: dict[str, int] = {}
    residual = 0.0
    names = split_names(plan)
    with pool or contextlib.nullcontext():
        for number, result in zip(numbers, results):
            group, place = _group_of(plan, number)
            n = len(result["clips"]["length"])
            label = np.full(n, names.index(group.name), dtype=np.int8)
            if place < group.val_scenes:  # the last few long clips of these scenes are held out
                label[group.clips:group.clips + group.val_clips] = names.index("val_throws")
            for key, value in {**result["clips"], "room_id": np.full(n, number, dtype=np.int32), "split": label}.items():
                clips.setdefault(key, []).append(value)
            for key in ("patches", "centers", "description") + (("points", "normals", "point_type") if world is None else ("cloud_points",)):
                rooms.setdefault(key, []).append(result[key])
            for key, value in result["turned_down"].items():
                turned_down[key] = turned_down.get(key, 0) + value
            residual = max(residual, result["residual"])
    if residual >= MAX_PARABOLA_RESIDUAL:
        raise RuntimeError(f"free-flight check failed in shard {shard}: {residual} m")
    data = {k: np.concatenate(v) for k, v in clips.items()}
    data["length"] = data["length"].astype(np.int16)
    data["n_bounces"] = data["n_bounces"].astype(np.int16)
    # p0 and v0 stay in double precision: a clip replayed from rounded ones can part from the stored one at a grazing bounce.
    stats = json.dumps({"turned_down": turned_down, "residual": residual, "first_scene": numbers[0], "scenes": len(numbers)})
    if world is None:
        cloud = out_dir / "clouds" / f"cloud_{shard:05d}.npz"
        _save(cloud, points=np.stack(rooms["points"]), normals=np.stack(rooms["normals"]), point_type=np.stack(rooms["point_type"]))
    else:
        data["cloud_points"] = np.stack(rooms["cloud_points"])
    _save(path, patches=np.stack(rooms["patches"]), centers=np.stack(rooms["centers"]),
          descriptions=np.array(rooms["description"]), stats=np.array(stats), **data)
    log(f"shard {shard}: {len(numbers)} scenes, {len(data['length'])} clips")
    return path


def _save(path: Path, **arrays) -> None:
    """Written whole or not at all, so a job that dies leaves nothing that looks finished."""
    partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def pack(out_dir: Path, plan: tuple[Group, ...], shard_size: int, cfg: TrajectoryConfig, seed: int = 0,
         seconds: float = 6.0, log=print, world: dict | None = None) -> dict:
    """Join the shards into flat arrays, one file each, and write meta.json. Returns the manifest."""
    from . import forms
    from .furnished import MATERIALS, SURFACE_TYPES

    total = sum(g.scenes for g in plan)
    shards = [shard_path(out_dir, k) for k in range(-(-total // shard_size))]
    missing = [p.name for p in shards if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shards are missing, starting with {missing[:5]}")
    counts = [len(np.load(p)["length"]) for p in shards]
    n = sum(counts)
    steps = round(seconds / cfg.dt)
    point_dim = 6 if cfg.use_normals else 3
    shapes = {"positions": ((n, steps, 3), np.float32), "length": ((n,), np.int16), "room_id": ((n,), np.int32),
              "split": ((n,), np.int8), "n_bounces": ((n,), np.int16), "p0": ((n, 3), np.float64), "v0": ((n, 3), np.float64),
              "bounce_times": ((n, MAX_CLIP_BOUNCES), np.float32), "bounce_surface": ((n, MAX_CLIP_BOUNCES), np.int16),
              "bounce_material": ((n, MAX_CLIP_BOUNCES), np.int16), "bounce_restitution": ((n, MAX_CLIP_BOUNCES), np.float16),
              "patches": ((total, cfg.n_patches, cfg.patch_size, point_dim), np.float16),
              "centers": ((total, cfg.n_patches, 4 if cfg.patch_centers in ("density", "spacing") else 3), np.float32)}
    if world is not None:
        shapes["contact"] = ((n,), np.int8)
        shapes["cloud_points"] = ((total, 2), np.int32)
    surface_names = SURFACE_TYPES if world is None else catalog_of(world).surface_types
    material_table = MATERIALS if world is None else forms.MATERIALS
    out = {k: np.lib.format.open_memmap(out_dir / f"{k}.npy", mode="w+", dtype=dtype, shape=shape)
           for k, (shape, dtype) in shapes.items()}
    turned_down: dict[str, int] = {}
    residual = 0.0
    clip, room = 0, 0
    with open(out_dir / "scenes.jsonl", "w") as scenes:
        for k, path in enumerate(shards):
            shard = np.load(path)
            stats = json.loads(str(shard["stats"]))
            assert stats["first_scene"] == room, f"shard {k} starts at scene {stats['first_scene']}, expected {room}"
            for key in shapes:
                first = room if key in ("patches", "centers", "cloud_points") else clip
                out[key][first:first + len(shard[key])] = shard[key]
            scenes.write("\n".join(shard["descriptions"].tolist()) + "\n")
            for key, value in stats["turned_down"].items():
                turned_down[key] = turned_down.get(key, 0) + value
            residual = max(residual, stats["residual"])
            clip += counts[k]
            room += stats["scenes"]
            if (k + 1) % 20 == 0:
                log(f"packed {k + 1}/{len(shards)} shards")
    assert clip == n and room == total
    for array in out.values():
        array.flush()

    split, length, surfaces = np.asarray(out["split"]), np.asarray(out["length"]), out["bounce_surface"]
    alive = length * cfg.dt
    sample = slice(0, min(n, 400_000))  # enough clips for the shares below
    first = np.asarray(surfaces[sample, 0])
    every = np.asarray(surfaces[sample])
    restitution = np.asarray(out["bounce_restitution"][sample]).astype(np.float32)
    bounced = np.isfinite(restitution)
    manifest = {
        "kind": "furnished_clips" if world is None else "furnished_clips_v2",
        "seed": seed,
        "plan": [asdict(g) for g in plan],
        "shard_size": shard_size,
        "clips": {name: int((split == i).sum()) for i, name in enumerate(split_names(plan))},
        "scenes": {g.name: g.scenes for g in plan},
        "split_names": list(split_names(plan)),
        "surface_names": list(surface_names),
        "materials": {k: list(v) for k, v in material_table.items()},
        "patches": {"n_patches": cfg.n_patches, "patch_size": cfg.patch_size, "patch_centers": cfg.patch_centers,
                    "use_normals": cfg.use_normals, "dense_share": cfg.dense_share, "length_scale": cfg.length_scale},
        "points_per_cloud": cfg.n_points,
        "steps": steps,
        "dt": cfg.dt,
        "seconds_per_clip": {"shortest": float(alive.min()), "median": float(np.median(alive)), "mean": float(alive.mean()),
                             "longest": float(alive.max()), "share_at_least_3": float((alive >= 3.0).mean()),
                             "share_full_length": float((length == steps).mean())},
        "bounces_per_clip": {"fewest": int(out["n_bounces"][sample].min()), "median": float(np.median(out["n_bounces"][sample])),
                             "most": int(out["n_bounces"][sample].max())},
        "first_bounce_by_surface": {name: int((first == i).sum()) for i, name in enumerate(surface_names)},
        "bounces_by_surface": {name: int((every == i).sum()) for i, name in enumerate(surface_names)},
        "restitution_at_bounces": {"mean": float(restitution[bounced].mean()),
                                   "deciles": np.quantile(restitution[bounced], np.linspace(0.1, 0.9, 9)).round(3).tolist()},
        "throws_turned_down": turned_down,
        "max_free_flight_residual_m": residual,
    }
    if world is not None:
        cloud = np.asarray(out["cloud_points"])
        kind = np.asarray(out["contact"])
        manifest.update({
            "world": world, "catalog": catalog_of(world).describe(),
            "cloud": {"object_spacing": cfg.object_spacing, "shell_spacing": cfg.shell_spacing,
                      "points_median": int(np.median(cloud[:, 0])), "points_most": int(cloud[:, 0].max()),
                      "on_objects_median": int(np.median(cloud[:, 1]))},
            "contact_clips": {name: int(((split == i) & (kind == 1)).sum()) for i, name in enumerate(split_names(plan))},
            "seconds_per_contact_clip": {"median": float(np.median(alive[kind == 1])) if (kind == 1).any() else 0.0},
        })
        manifest["cloud"]["object_patch_share"] = cfg.object_patch_share
        del manifest["points_per_cloud"]
    (out_dir / "meta.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def generate_furnished(out_dir: Path, plan: tuple[Group, ...], cfg: TrajectoryConfig, seed: int = 0, shard_size: int = 500,
                       seconds: float = 6.0, workers: int = 1, log=print, world: dict | None = None) -> dict:
    """Every shard, then pack: for small datasets made on one machine."""
    total = sum(g.scenes for g in plan)
    for shard in range(-(-total // shard_size)):
        generate_shard(out_dir, plan, shard, shard_size, cfg, seed, seconds, workers, log, world)
    return pack(out_dir, plan, shard_size, cfg, seed, seconds, log, world)
