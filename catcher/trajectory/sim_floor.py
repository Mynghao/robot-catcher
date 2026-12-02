"""How well a simulator predicts when it knows the room exactly but not what it is made of.

The trained model reads a room's shape from a point cloud and is never told a material. The
references here get the true geometry and, like the model, have to guess each material: from what
things of that kind and part are made of in training rooms, or exactly, once the ball has been
watched bouncing off it. What they get wrong is what is left when geometry is solved and only
materials are unknown, so the gap between them and the model is what a better model could win.

Four predictors, each scored on the windows the model was scored on (evaluate.score_windows):

- "floor": the average of many simulations, each with every unwatched material drawn from the
  training rooms' materials for its kind and part. That average is the best single guess of where
  the ball will be, so this is the lowest error any model with these priors could reach.
- "prior_mean": one simulation, with every unwatched material at its kind's average.
- "never_watches": like "floor", but nothing is learned from the bounces before t_now.
- "exact": every material as it is. Its error is zero up to rounding, which checks that the scene
  was rebuilt as it was when the clips were made.
"""

from __future__ import annotations

import json
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .config import TrajectoryConfig
from .dataset import Split
from .elasticity import _columns, _key_lookup, material_keys
from .evaluate import ScoredWindows, _clip_metrics, _rmse

PREDICTORS = ("floor", "prior_mean", "never_watches", "exact")
SHELL = ("floor", "wall", "ceiling")
# Parts a few centimetres across, which a ball either clips or passes.
THIN_PARTS = ("table/legs", "chair/frame", "board/body", "beam/body", "bed/frame", "pendant/shade", "pendant/rod",
              "lamp/frame", "trampoline/frame", "ladder/body")


def scene_of(meta: dict, room: int):
    """The scene behind a room of a packed dataset, made again from the dataset's seed."""
    from .furnished import sample_furnished_scene
    from .generate_furnished import Group, _group_of

    number = meta["sampled_from"]["rooms"][room] if "sampled_from" in meta else room
    group, _ = _group_of(tuple(Group(**g) for g in meta["plan"]), number)
    rng = np.random.default_rng(np.random.SeedSequence([meta["seed"], number]))
    if "world" in meta:  # a second-version room (rooms.py)
        from .generate_furnished import catalog_of
        from .rooms import sample_room
        return sample_room(rng, catalog_of(meta["world"]), group.variant)
    return sample_furnished_scene(rng, group.variant)


def material_pools(root: Path | str, max_rooms: int = 5000) -> dict[str, np.ndarray]:
    """(restitution, friction) of every material in a dataset's training rooms, by what a scan
    could tell of it (elasticity.material_keys). "object" pools every part of every object, for
    kinds that training rooms don't have."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    train = next(g["scenes"] for g in meta["plan"] if g["name"] == "train")
    pools: dict[str, list] = {}
    with open(root / "scenes.jsonl") as lines:
        for number, line in enumerate(lines):
            if number >= min(train, max_rooms):
                break
            description = json.loads(line)
            for key, (_, restitution, friction) in zip(material_keys(description), description["materials"]):
                pools.setdefault(key, []).append((restitution, friction))
    out = {key: np.array(values) for key, values in pools.items()}
    out["object"] = np.concatenate([v for key, v in out.items() if key not in SHELL and key != "unknown"])
    return out


def _room_job(args) -> tuple[np.ndarray, np.ndarray]:
    """Every predictor's future positions for the windows of one room: (windows, predictors, steps, 3)."""
    from catcher.ball_sim import CompiledRoom, simulate

    from .furnished import describe
    from .generate_data import MAX_CLIP_BOUNCES
    from .generate_furnished import REST_MIN_UP

    meta, room, rows, p0, v0, t_now, watched, pools, steps, dt, samples, seed = args
    scene = scene_of(meta, room)
    compiled = CompiledRoom(scene.room)
    surfaces = [*scene.room.panels, *scene.room.spheres, *scene.room.meshes]
    number = {id(m): i for i, m in enumerate(scene.materials)}
    of_surface = [number[id(s.material)] for s in surfaces]
    true = list(scene.materials)
    pool = [pools.get(key, pools["object"]) for key in material_keys(describe(scene))]
    rng = np.random.default_rng(np.random.SeedSequence([seed, room]))
    ahead = dt * np.arange(1, steps + 1)
    total = steps * dt + float(t_now.max()) * dt

    def fly(p, v, materials) -> np.ndarray:
        for surface, m in zip(surfaces, of_surface):
            surface.material = materials[m]
        flight = simulate(scene.room, p, v, t_end=steps * dt, max_bounces=MAX_CLIP_BOUNCES, compiled=compiled,
                          rest_min_up=REST_MIN_UP)
        return flight.sample(ahead)[0]

    def guess(known: set, values) -> list:
        return [m if i in known else replace(m, restitution=float(values[i][0]), friction=float(values[i][1]))
                for i, m in enumerate(true)]

    out = np.empty((len(rows), len(PREDICTORS), steps, 3))
    for w in range(len(rows)):
        for surface, m in zip(surfaces, of_surface):
            surface.material = true[m]
        clip = simulate(scene.room, p0[w], v0[w], t_end=total, max_bounces=MAX_CLIP_BOUNCES, compiled=compiled,
                        rest_min_up=REST_MIN_UP)
        p, v = (x[0] for x in clip.sample(np.array([t_now[w] * dt])))
        known = set(watched[w])
        draws = [[values[rng.integers(len(values))] for values in pool] for _ in range(samples)]
        out[w, 0] = np.mean([fly(p, v, guess(known, d)) for d in draws], axis=0)
        out[w, 1] = fly(p, v, guess(known, [values.mean(0) for values in pool]))
        out[w, 2] = np.mean([fly(p, v, guess(set(), d)) for d in draws], axis=0)
        out[w, 3] = fly(p, v, true)
    return rows, out


def simulate_windows(root: Path | str, split_name: str, split: Split, windows: ScoredWindows, cfg: TrajectoryConfig,
                     pools: dict[str, np.ndarray], samples: int = 16, seed: int = 0, workers: int = 1) -> dict[str, torch.Tensor]:
    """Squared error in m^2 of each predictor on the given windows, shaped like windows.error."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    throw, t_now = windows.throw.cpu().numpy(), windows.t_now.cpu().numpy()
    _, columns = _columns(root, split_name, ("room_id", "p0", "v0"), None)
    room = columns["room_id"][throw]
    times = split.bounce_times[windows.throw].cpu().numpy()
    materials = split.bounce_material[windows.throw].cpu().numpy()
    n, N, C = windows.error.shape
    jobs = []
    for r in np.unique(room):
        rows = np.flatnonzero(room == r)
        watched = [materials[w][times[w] <= t_now[w] * cfg.dt].tolist() for w in rows]
        jobs.append((meta, int(r), rows, columns["p0"][throw[rows]], columns["v0"][throw[rows]], t_now[rows], watched, pools,
                     N * C, cfg.dt, samples, seed))
    predicted = np.empty((n, len(PREDICTORS), N * C, 3))
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.imap_unordered(_room_job, jobs, chunksize=4)
            for rows, out in results:
                predicted[rows] = out
    else:
        for rows, out in map(_room_job, jobs):
            predicted[rows] = out
    # The truth from the stored positions, as the model's targets are. Steps past a clip's end are not data and are masked.
    positions = split.positions[windows.throw].cpu().numpy()
    index = (t_now[:, None] + 1 + np.arange(N * C)).clip(max=positions.shape[1] - 1)
    truth = np.take_along_axis(positions, index[:, :, None], axis=1)
    error = ((predicted - truth[:, None]) ** 2).sum(-1).reshape(n, len(PREDICTORS), N, C)
    return {name: torch.from_numpy(error[:, i]).to(windows.error) for i, name in enumerate(PREDICTORS)}


def replayed(windows: ScoredWindows, errors: dict[str, torch.Tensor], within: float = 1e-3) -> torch.Tensor:
    """(n,) the windows whose clip the simulator reproduced: "exact" stays within `within` metres.

    A dataset that stored its throws' starts in single precision has the odd clip that can't be
    replayed from them, where a grazing bounce goes the other way. Those say nothing about any
    predictor here, and `only` leaves them out.
    """
    valid = windows.valid.expand_as(windows.error)
    return (errors["exact"] * valid).flatten(1).amax(1) <= within**2


def only(windows: ScoredWindows, keep: torch.Tensor) -> ScoredWindows:
    """The windows with those not in `keep` (n,) made to count for nothing."""
    return ScoredWindows(windows.throw, windows.t_now, windows.valid & keep[:, None, None], windows.error, windows.inside)


def summarize(split: Split, windows: ScoredWindows, errors: dict[str, torch.Tensor], cfg: TrajectoryConfig) -> dict:
    """evaluate's long-clip breakdown for the model and for each predictor, on the same steps."""
    out = {}
    for name, error in {"model": windows.error, **errors}.items():
        scores = _clip_metrics(split, windows.throw, windows.t_now, windows.valid, error, error, windows.inside, cfg)
        keep = {k: v for k, v in scores.items() if k.endswith("_rmse") and "baseline" not in k and not k.startswith("watched")}
        keep["rollout_rmse"] = _rmse(error, windows.valid)
        if name == "model":
            keep.update({k: v for k, v in scores.items() if k.endswith("_coverage") or k.endswith("_share")})
            keep["coverage_90"] = float(windows.inside[windows.valid.expand_as(windows.inside)].mean())
        out[name] = keep
    return out


def first_bounce_by_part(root: Path | str, split_name: str, split: Split, windows: ScoredWindows,
                         errors: dict[str, torch.Tensor], cfg: TrajectoryConfig, at_least: int = 15) -> dict:
    """Error in the half second after t_now on steps that follow exactly one bounce, by the part
    of the object that bounce is off, with how often the model's 90% region holds the truth.
    "thin" pools THIN_PARTS and "other_objects" every other part of an object. windows counts the
    windows a group has such steps in."""
    root = Path(root)
    n, N, C = windows.error.shape
    throw = windows.throw.cpu().numpy()
    _, columns = _columns(root, split_name, ("room_id",), None)
    position, key, _, _, key_names, _ = _key_lookup(root, columns["room_id"][throw])
    times = split.bounce_times[windows.throw].cpu().numpy().astype(np.float64)
    now = windows.t_now.cpu().numpy()[:, None] * cfg.dt
    ahead = cfg.dt * np.arange(1, N * C + 1)[None, :]
    seen = (times <= now).sum(1)
    count = (times[:, None, :] <= (now + ahead)[:, :, None]).sum(2) - seen[:, None]
    valid = windows.valid.expand(-1, -1, C).flatten(1).cpu().numpy()
    first = valid & (ahead <= 0.5 + 1e-6) & (count == 1)
    upcoming = seen.clip(max=times.shape[1] - 1)
    material = split.bounce_material[windows.throw].cpu().numpy()[np.arange(n), upcoming]
    part = np.array(key_names + ["unknown"])[key[position, material.clip(min=0)]]
    squared = {name: e.flatten(1).cpu().numpy() for name, e in {"model": windows.error, **errors}.items()}
    inside = windows.inside.flatten(1).cpu().numpy()

    def group(where: np.ndarray) -> dict | None:
        steps = first & where[:, None]
        if steps.any(1).sum() < at_least:
            return None
        return {"windows": int(steps.any(1).sum()), "coverage": float(inside[steps].mean()),
                **{f"{name}_rmse": float(np.sqrt(e[steps].mean())) for name, e in squared.items()}}

    is_object = ~np.isin(part, SHELL + ("unknown",))
    thin = np.isin(part, THIN_PARTS)
    groups = {"thin": thin, "other_objects": is_object & ~thin, **{name: part == name for name in sorted(set(part))}}
    return {name: scores for name, where in groups.items() if (scores := group(where)) is not None}
