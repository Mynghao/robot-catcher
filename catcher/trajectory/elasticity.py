"""Does the model know how bouncy things are?

The model is never told a material. It can know a surface's restitution two ways: from the shape
in the scan (a sofa is soft, a floor could be carpet or concrete) and from having watched the ball
bounce off that surface earlier in the clip. This module measures both.

For a bounce in a test clip, the model is shown the clip up to two samples before the impact and
predicts on from there. A parabola through its predicted positions just after the bounce gives the
velocity it expects the ball to leave with, and from that the restitution it implies,

    e_hat = -(u . n) / (v_in . n),

with n the true surface normal and v_in the true velocity at impact. The same bounce is then
predicted again with every earlier bounce cut out of the history, so what watching was worth
can be read off as a difference on identical bounces.

Nothing here needs the simulator's records: the normal and both velocities come from the stored
positions, and the stored restitution checks them (`ok` in the table).

`floor_sweep` is the controlled version of the second question: one room, one throw, and only
the floor's restitution changed, so anything the prediction does differently is due to what the
model saw the first bounce do.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import TrajectoryConfig
from .dataset import Split
from .evaluate import rollout
from .model import TrajectoryModel
from .windows import build_windows

LEAD_STEPS = 2  # the last sample the model sees is this many before the one at (or just before) the impact
FIT_SECONDS = 0.15  # how long after a bounce the predicted flight is fitted
FIT_MIN_SAMPLES = 4
TRUTH_SAMPLES = 12  # samples on each side of a bounce used to recover its true velocities
MIN_NORMAL_SPEED = 1.5  # m/s into the surface; slower bounces say too little about restitution
MIN_SLIDING_SPEED = 1.0  # m/s along the surface, for the same about friction
STEP_TOLERANCE = 1e-4  # in steps: bounce times are stored as float32
CLIP = (-0.25, 1.25)  # e_hat is kept inside this for line fits, so a few wild values don't decide them
NO_BOUNCE = -0.5  # an e_hat below this means the model expected the ball to carry on through


def fit_flight(points: np.ndarray, tau: np.ndarray, valid: np.ndarray, gravity) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares position and velocity at tau = 0 of p(tau) = p + v tau + g tau^2 / 2.

    points (n, W, 3) in metres, tau (n, W) in seconds, valid (n, W). Rows with fewer than two
    valid samples come back as nan.
    """
    weight = valid.astype(np.float64)
    tau = tau.astype(np.float64)
    y = points.astype(np.float64) - 0.5 * np.asarray(gravity, dtype=np.float64) * tau[..., None] ** 2
    s0, s1, s2 = weight.sum(1), (weight * tau).sum(1), (weight * tau**2).sum(1)
    b0, b1 = (weight[..., None] * y).sum(1), ((weight * tau)[..., None] * y).sum(1)
    det = s0 * s2 - s1**2
    det = np.where(det > 1e-12, det, np.nan)
    velocity = (s0[:, None] * b1 - s1[:, None] * b0) / det[:, None]
    position = (b0 - s1[:, None] * velocity) / np.where(s0 > 0, s0, np.nan)[:, None]
    return position, velocity


def implied_bounce(u: np.ndarray, v_in: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Restitution and friction that turn v_in into u at a surface with this normal.

    Friction is nan where the ball came in too squarely to tell.
    """
    into = (v_in * normal).sum(-1)
    e = -(u * normal).sum(-1) / into
    slide_in = v_in - into[:, None] * normal
    slide_out = u - (u * normal).sum(-1)[:, None] * normal
    speed = (slide_in**2).sum(-1)
    f = 1.0 - (slide_out * slide_in).sum(-1) / np.where(speed >= MIN_SLIDING_SPEED**2, speed, np.nan)
    return e, f


def read_scenes(root: Path | str, rooms) -> dict[int, dict]:
    """Descriptions of the given rooms from scenes.jsonl, whose line number is the room's id."""
    wanted = {int(r) for r in rooms}
    last = max(wanted)
    found = {}
    with open(Path(root) / "scenes.jsonl") as lines:
        for number, line in enumerate(lines):
            if number in wanted:
                found[number] = json.loads(line)
            if number >= last:
                break
    return found


def material_keys(description: dict) -> list[str]:
    """For each material in a scene, what a scan could tell of the thing made of it: "floor",
    "wall", "ceiling", or an object's kind and part, like "table/top". A wall of another material
    than the rest is still "wall": it looks the same."""
    keys = ["unknown"] * len(description["materials"])
    for item in description["objects"]:
        for role, index in item.get("materials", {}).items():
            keys[index] = role.split("_")[0] if item["kind"] == "shell" else f"{item['kind']}/{role}"
    return keys


def _columns(root: Path, split: str, names: tuple[str, ...], max_clips: int | None) -> tuple[np.ndarray, dict]:
    meta = json.loads((root / "meta.json").read_text())
    keep = np.flatnonzero(np.load(root / "split.npy") == meta["split_names"].index(split))
    if max_clips is not None:
        keep = keep[:max_clips]
    if not len(keep):
        raise ValueError(f"{root} has no clips in split {split!r}")
    out = {}
    for name in names:
        source = np.load(root / f"{name}.npy", mmap_mode="r")
        out[name] = np.array(source[keep[0]:keep[-1] + 1])[keep - keep[0]]
    return keep, out


def _seen_before(material: np.ndarray) -> np.ndarray:
    """(n, B) how many earlier bounces of each clip were off the same piece of material."""
    seen = np.zeros(material.shape, dtype=np.int16)
    for j in range(1, material.shape[1]):
        seen[:, j] = (material[:, :j] == material[:, j:j + 1]).sum(1)
    return seen


def _key_lookup(root: Path, room: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Tables to look a bounce's material up by (room, index within the scene).

    Returns the position of each room in the tables' first axis, and (rooms, widest scene)
    arrays of key number, material-name number and friction, with the lists the numbers index.
    """
    unique, position = np.unique(room, return_inverse=True)
    scenes = read_scenes(root, unique)
    widest = max(len(scenes[int(r)]["materials"]) for r in unique)
    key_names: dict[str, int] = {}
    material_names: dict[str, int] = {}
    key = np.full((len(unique), widest), -1, dtype=np.int32)
    name = np.full((len(unique), widest), -1, dtype=np.int32)
    friction = np.full((len(unique), widest), np.nan)
    for i, r in enumerate(unique):
        description = scenes[int(r)]
        for j, (k, material) in enumerate(zip(material_keys(description), description["materials"])):
            key[i, j] = key_names.setdefault(k, len(key_names))
            name[i, j] = material_names.setdefault(material[0], len(material_names))
            friction[i, j] = material[2]
    return position, key, name, friction, list(key_names), list(material_names)


def shape_priors(root: Path | str, split: str = "train", max_clips: int = 200_000) -> dict[str, dict]:
    """What a shape says about bounce, in the scenes the model trained on: for each kind of thing
    and part, the mean and spread of restitution over the bounces off it. Only a ball's first
    bounce off each piece of material is counted, so things that get hit repeatedly count once."""
    root = Path(root)
    _, data = _columns(root, split, ("room_id", "bounce_material", "bounce_restitution"), max_clips)
    position, key, _, _, key_names, _ = _key_lookup(root, data["room_id"])
    material = data["bounce_material"].astype(np.int64)
    first = (material >= 0) & (_seen_before(material) == 0)
    keys = key[position[:, None], material.clip(min=0)][first]
    restitution = data["bounce_restitution"].astype(np.float64)[first]
    out = {}
    for i, k in enumerate(key_names):
        values = restitution[keys == i]
        if len(values):
            out[k] = {"mean": float(values.mean()), "sd": float(values.std()), "bounces": int(len(values))}
    return out


def bounce_table(root: Path | str, split: str, cfg: TrajectoryConfig, max_clips: int | None = None) -> dict:
    """One row per bounce of a split of a packed furnished dataset, with what the bounce was.

    Columns: clip (row within the split), index (which bounce of its clip), room, t, t_prev (-inf
    for a first bounce) and t_next (inf for a last one), e and f (the surface's restitution and
    friction), normal, v_in, v_out, speed_n (m/s into the surface), seen_same (earlier bounces off
    the same piece of material), key and material (numbers into "key_names" and "material_names"),
    and ok: whether the stored positions give back the stored restitution, which they must for
    the normal and velocities to be trusted.
    """
    root = Path(root)
    _, data = _columns(root, split, ("positions", "length", "room_id", "bounce_times", "bounce_material", "bounce_restitution"),
                       max_clips)
    positions, length = data["positions"], data["length"].astype(np.int64)
    times, material = data["bounce_times"].astype(np.float64), data["bounce_material"].astype(np.int64)
    position_of, key, name, friction, key_names, material_names = _key_lookup(root, data["room_id"])
    seen = _seen_before(material)
    clip, index = np.nonzero(material >= 0)
    t = times[clip, index]
    t_prev = np.where(index > 0, times[clip, (index - 1).clip(min=0)], -np.inf)
    t_next = times[clip, (index + 1).clip(max=times.shape[1] - 1)]
    t_next = np.where(index + 1 < times.shape[1], t_next, np.inf)
    m = material[clip, index]
    f = friction[position_of[clip], m]

    # True velocities either side, from the samples of the two flights that meet at the bounce.
    dt = cfg.dt
    at = np.floor(t / dt + STEP_TOLERANCE).astype(np.int64)  # the last sample at or before the impact
    first_step = np.ceil(np.nan_to_num(t_prev, neginf=0.0) / dt - STEP_TOLERANCE).clip(min=0).astype(np.int64)
    last_step = np.minimum(length[clip] - 1, np.floor(np.nan_to_num(t_next, posinf=1e6) / dt + STEP_TOLERANCE)).astype(np.int64)
    back = at[:, None] - np.arange(TRUTH_SAMPLES)[None, :]
    ahead = at[:, None] + 1 + np.arange(TRUTH_SAMPLES)[None, :]
    before, after = back >= first_step[:, None], ahead <= last_step[:, None]
    top = positions.shape[1] - 1
    p_in, v_in = fit_flight(positions[clip[:, None], back.clip(0, top)], back * dt - t[:, None], before, cfg.gravity)
    p_out, v_out = fit_flight(positions[clip[:, None], ahead.clip(0, top)], ahead * dt - t[:, None], after, cfg.gravity)
    # v_out = (1 - f) v_in - (e + 1 - f) (v_in . n) n, so what is left after the sliding part points along n.
    normal = v_out - (1.0 - f)[:, None] * v_in
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        e = data["bounce_restitution"].astype(np.float64)[clip, index]
        e_check, _ = implied_bounce(v_out, v_in, normal)
        ok = ((before.sum(1) >= 3) & (after.sum(1) >= 3) & (np.abs(e_check - e) < 0.02)
              & (np.linalg.norm(p_in - p_out, axis=1) < 2e-3))
    return {"clip": clip, "index": index, "room": data["room_id"][clip].astype(np.int64), "t": t, "t_prev": t_prev,
            "t_next": t_next, "e": e, "f": f, "normal": normal, "v_in": v_in, "v_out": v_out,
            "speed_n": -(v_in * normal).sum(1), "seen_same": seen[clip, index].astype(np.int64),
            "key": key[position_of[clip], m], "material": name[position_of[clip], m], "ok": ok,
            "key_names": key_names, "material_names": material_names}


def plan_probes(table: dict, lengths: np.ndarray, cfg: TrajectoryConfig) -> dict:
    """Where each bounce's window goes, added to the table.

    t_now is LEAD_STEPS before the last sample ahead of the impact. history_watched is everything
    before it, history_hidden only the flight since the previous bounce. A bounce is probed if
    that flight was watched for at least the shortest history the model is trained on, so both
    versions know how the ball is coming in, and if enough of the flight after it is on record.
    """
    C, dt = cfg.chunk_len, cfg.dt
    t, t_prev, t_next = table["t"], table["t_prev"], table["t_next"]
    at = np.floor(t / dt + STEP_TOLERANCE).astype(np.int64)
    t_now = at - LEAD_STEPS
    first_step = np.ceil(np.nan_to_num(t_prev, neginf=0.0) / dt - STEP_TOLERANCE).clip(min=0).astype(np.int64)
    flight = t_now - first_step + 1  # samples of this flight in view
    end = np.minimum(t + FIT_SECONDS, t_next)
    fit_last = np.minimum(np.floor(end / dt + STEP_TOLERANCE).astype(np.int64), lengths[table["clip"]] - 1)
    watched = np.minimum((t_now + 1) // C, cfg.max_history)
    hidden = np.minimum(flight // C, watched)
    probed = (flight >= C * cfg.min_history) & (fit_last - at >= FIT_MIN_SAMPLES)
    table.update(at=at, t_now=t_now, fit_last=fit_last, history_watched=watched, history_hidden=hidden, probed=probed)
    return table


@torch.no_grad()
def encode_rooms(model: TrajectoryModel, split: Split) -> torch.Tensor:
    """Wall tokens of every room of a split, a few rooms at a time."""
    rooms = torch.arange(split.patches.shape[0])
    return torch.cat([model.encode_walls(*split.room_patches(part)) for part in rooms.split(32)])


@torch.no_grad()
def probe_bounces(model: TrajectoryModel, split: Split, table: dict, noise_std: float, hide_earlier: bool = False,
                  tokens: torch.Tensor | None = None, seed: int = 1234, batch_size: int = 512) -> dict:
    """The bounce the model predicts at each probed row of a planned table.

    Returns arrays over all rows, nan where a row isn't probed: e_hat and f_hat (implied restitution
    and friction), u (the velocity it expects just after), sigma_n (its one-sigma uncertainty along
    the normal at the end of the fitted stretch, in metres), and e_check: the same estimate made
    from the true positions at the same samples, which should give back the true restitution.
    """
    cfg = model.cfg
    model.eval()
    device = split.positions.device
    C, dt, scale = cfg.chunk_len, cfg.dt, cfg.length_scale
    chunks = -(-(LEAD_STEPS + 1 + round(FIT_SECONDS / dt) + 1) // C)
    steps = np.arange(chunks * C)
    rows = np.flatnonzero(table["probed"])
    history = table["history_hidden" if hide_earlier else "history_watched"]
    generator = torch.Generator().manual_seed(seed)
    tokens = encode_rooms(model, split) if tokens is None else tokens
    n = len(table["t"])
    out = {"e_hat": np.full(n, np.nan), "f_hat": np.full(n, np.nan), "u": np.full((n, 3), np.nan),
           "sigma_n": np.full(n, np.nan), "e_check": np.full(n, np.nan)}
    top = split.positions.shape[1] - 1
    for i in range(0, len(rows), batch_size):
        part = rows[i:i + batch_size]
        clip = torch.from_numpy(table["clip"][part]).to(device)
        t_now = torch.from_numpy(table["t_now"][part]).to(device)
        batch = build_windows(split.positions[clip], t_now, torch.from_numpy(history[part]).to(device), cfg,
                              noise_std=noise_std, generator=generator, lengths=split.lengths[clip], future_chunks=chunks)
        result = rollout(model, batch, tokens, wall_index=split.room_index[clip])
        predicted = ((batch.p_now[:, None, None] + result.mean) * scale).flatten(1, 2).double().cpu().numpy()
        sigma = (torch.exp(0.5 * result.logvar) * scale).flatten(1, 2).double().cpu().numpy()
        step = table["t_now"][part, None] + 1 + steps[None, :]
        valid = (step > table["at"][part, None]) & (step <= table["fit_last"][part, None])
        tau = step * dt - table["t"][part, None]
        normal, v_in = table["normal"][part], table["v_in"][part]
        _, u = fit_flight(predicted, tau, valid, cfg.gravity)
        out["u"][part] = u
        out["e_hat"][part], out["f_hat"][part] = implied_bounce(u, v_in, normal)
        last = (table["fit_last"][part] - table["t_now"][part] - 1).clip(0, len(steps) - 1)
        out["sigma_n"][part] = np.sqrt(((sigma[np.arange(len(part)), last] * normal) ** 2).sum(1))
        truth = split.positions[clip[:, None], torch.from_numpy(step.clip(max=top)).to(device)].double().cpu().numpy()
        out["e_check"][part], _ = implied_bounce(fit_flight(truth, tau, valid, cfg.gravity)[1], v_in, normal)
    return out


# ---------------------------------------------------------------- summaries

def _rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(np.float64)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def bounce_stats(e_hat: np.ndarray, e: np.ndarray, prior: np.ndarray | None = None) -> dict:
    """How well implied restitution follows the truth over a group of bounces.

    slope is of a line fitted to e_hat against the true e: 1 if the model knows each surface's
    restitution, 0 if it expects the same of all of them. With `prior` (what the shape suggests,
    nan where there is none) it also splits e_hat = c + follows_shape * prior + follows_surface *
    (e - prior): how far it goes with the shape, and how far with what this surface really is
    beyond that. The mae_* entries are the mean absolute error of the model, of always guessing
    the group's mean, and of guessing the shape's prior.
    """
    keep = np.isfinite(e_hat) & np.isfinite(e)
    e_hat, e = e_hat[keep], e[keep]
    out = {"bounces": int(len(e))}
    if len(e) < 10:
        return out
    clipped = e_hat.clip(*CLIP)
    slope, intercept = np.polyfit(e, clipped, 1) if e.std() > 1e-9 else (float("nan"), float("nan"))
    out.update(e_mean=float(e.mean()), e_hat_mean=float(clipped.mean()), e_hat_median=float(np.median(e_hat)),
               slope=float(slope), intercept=float(intercept), r=_corr(e, clipped), rank_r=_corr(_rank(e), _rank(e_hat)),
               mae=float(np.abs(clipped - e).mean()), median_abs_error=float(np.median(np.abs(e_hat - e))),
               mae_constant=float(np.abs(e.mean() - e).mean()), no_bounce_share=float((e_hat < NO_BOUNCE).mean()))
    if prior is not None:
        prior = prior[keep]
        has = np.isfinite(prior)
        out["with_prior"] = int(has.sum())
        if has.sum() >= 10:
            p, x, y = prior[has], e[has], clipped[has]
            out.update(mae_prior=float(np.abs(p - x).mean()), mae_where_prior=float(np.abs(y - x).mean()),
                       r_with_prior=_corr(p, y))
            design = np.column_stack([np.ones(len(p)), p, x - p])
            if len(np.unique(p.round(6))) >= 5 and np.linalg.matrix_rank(design) == 3:  # too few shapes can't show a trend
                weights = np.linalg.lstsq(design, y, rcond=None)[0]
                out.update(follows_shape=float(weights[1]), follows_surface=float(weights[2]))
    return out


def _by_group(numbers: np.ndarray, names: list[str], where: np.ndarray, e_hat: np.ndarray, e: np.ndarray,
              prior: np.ndarray | None = None, at_least: int = 20) -> dict:
    out = {}
    for i, name in enumerate(names):
        group = where & (numbers == i) & np.isfinite(e_hat)
        if group.sum() >= at_least:
            out[name] = {"bounces": int(group.sum()), "e_mean": float(e[group].mean()), "e_sd": float(e[group].std()),
                         "e_hat_median": float(np.median(e_hat[group])), "e_hat_mean": float(e_hat[group].clip(*CLIP).mean()),
                         "e_hat_sd": float(e_hat[group].clip(*CLIP).std())}
            if prior is not None:
                out[name]["prior"] = float(prior[group][0])
    return out


def summarize(table: dict, watched: dict, hidden: dict, priors: dict[str, dict]) -> dict:
    """Every number reported for one test set. "new" bounces are a ball's first off that piece of
    material, so only its shape can say how it bounces; "known" ones come after at least one."""
    e, seen = table["e"], table["seen_same"]
    key_names = table["key_names"]
    prior_of = np.array([priors.get(k, {}).get("mean", np.nan) for k in key_names] + [np.nan])
    prior = prior_of[table["key"]]
    base = table["ok"] & table["probed"] & (table["speed_n"] >= MIN_NORMAL_SPEED)
    new, known = base & (seen == 0), base & (seen >= 1)
    first = new & (table["index"] == 0)
    kind_names = sorted({k.split("/")[0] for k in key_names})
    kind = np.array([kind_names.index(k.split("/")[0]) for k in key_names] + [-1])[table["key"]]
    floor = table["key"] == (key_names.index("floor") if "floor" in key_names else -2)
    shell = np.isin(table["key"], [key_names.index(k) for k in ("floor", "wall", "ceiling") if k in key_names])
    w, h = watched["e_hat"], hidden["e_hat"]
    check = np.abs(watched["e_check"] - e)[base]

    def both(where: np.ndarray) -> dict:
        return {"watched": bounce_stats(w[where], e[where], prior[where]),
                "hidden": bounce_stats(h[where], e[where], prior[where]),
                "sigma_n_watched_cm": float(100 * np.nanmedian(watched["sigma_n"][where])) if where.any() else float("nan"),
                "sigma_n_hidden_cm": float(100 * np.nanmedian(hidden["sigma_n"][where])) if where.any() else float("nan")}

    parts = _by_group(table["key"], key_names, new, w, e, prior)
    listed = [v for v in parts.values() if np.isfinite(v.get("prior", np.nan))]
    by_material = _by_group(table["material"], table["material_names"], new, w, e)
    return {
        "bounces": {"all": int(len(e)), "ok": int(table["ok"].sum()), "probed": int((table["ok"] & table["probed"]).sum()),
                    "fast_enough": int(base.sum()), "new": int(new.sum()), "known": int(known.sum())},
        "estimator_check": {"median_abs_error": float(np.median(check)) if len(check) else float("nan"),
                            "p99_abs_error": float(np.quantile(check, 0.99)) if len(check) else float("nan")},
        "new": both(new),
        "new_first_bounce_of_clip": bounce_stats(w[first], e[first], prior[first]),
        "known": both(known),
        "known_by_looks": {name: both(known & (seen >= low) & (seen <= high))
                           for name, low, high in (("1", 1, 1), ("2", 2, 2), ("3_plus", 3, 10**6))},
        "floor_new": both(new & floor),
        "floor_known": both(known & floor),
        "object_new": both(new & ~shell),
        "object_known": both(known & ~shell),
        "new_by_part": parts,
        "new_by_kind": _by_group(kind, kind_names, new, w, e),
        "new_by_material": by_material,
        "floor_new_by_material": _by_group(table["material"], table["material_names"], new & floor, w, e),
        "floor_known_by_material": _by_group(table["material"], table["material_names"], known & floor, w, e),
        "across_parts": {"parts": len(listed),
                         "r_prior": _corr(np.array([v["prior"] for v in listed]), np.array([v["e_hat_median"] for v in listed])),
                         "r_truth": _corr(np.array([v["e_mean"] for v in parts.values()]),
                                          np.array([v["e_hat_median"] for v in parts.values()]))},
        "across_materials": {"materials": len(by_material),
                             "r_truth": _corr(np.array([v["e_mean"] for v in by_material.values()]),
                                              np.array([v["e_hat_median"] for v in by_material.values()]))},
    }


# ---------------------------------------------------------------- one throw, many floors

SWEEP_VALUES = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def floor_sweep(cfg: TrajectoryConfig, scenes: int = 150, throws: int = 4, values: tuple[float, ...] = SWEEP_VALUES,
                seed: int = 7, seconds: float = 2.5, device: str = "cpu") -> tuple[Split, dict]:
    """The same throws onto the same floors, with the floor's restitution set to each of `values`.

    Rooms are new standard ones. A throw is dropped steeply onto bare floor, fast enough that its
    second bounce is still a firm one on the deadest floor, and is kept only if its first two
    bounces are off the floor at every value. Returns the clips as a Split and a table of their
    first two bounces, as bounce_table makes, with `value` (which of `values`) and `throw` added.
    Floors in training lie between 0.40 and 0.77, so the ends of the sweep are outside it.
    """
    from catcher.ball_sim import CompiledRoom, simulate
    from catcher.room import Material
    from .furnished import sample_furnished_scene
    from .generate_data import CLOUD_OBJECT_SHARE
    from .generate_furnished import REST_MIN_UP
    from .model import build_wall_patches
    from .scenes import SurfaceSampler

    steps = round(seconds / cfg.dt)
    times = cfg.dt * np.arange(steps)
    rows: dict[str, list] = {k: [] for k in ("clip", "index", "room", "t", "t_prev", "t_next", "e", "f", "normal", "v_in",
                                             "v_out", "value", "throw")}
    positions, lengths, room_index, patches, centers = [], [], [], [], []
    throw_number = 0
    for number in range(scenes):
        rng = np.random.default_rng(np.random.SeedSequence([seed, number]))
        scene = sample_furnished_scene(rng, "standard")
        points, normals, _ = SurfaceSampler(scene).sample(cfg.n_points, rng, object_share=CLOUD_OBJECT_SHARE)
        floor = scene.materials[0]
        slabs = [p for p in scene.room.panels if p.material is floor]
        compiled = CompiledRoom(scene.room)
        half = np.array([scene.width / 2, scene.depth / 2])
        kept = 0
        for _ in range(60 * throws):
            if kept == throws:
                break
            p0 = scene.to_world(np.array([*rng.uniform(-half, half), rng.uniform(1.0, scene.height - 0.2)]))
            angle, sideways = rng.uniform(0, 2 * np.pi), rng.uniform(0.0, 1.0)
            v0 = np.array([sideways * np.cos(angle), sideways * np.sin(angle), rng.uniform(-4.5, -2.5)])
            if not scene.in_free_space(p0[None])[0]:
                continue
            made = []
            for e in values:
                material = Material(floor.name, restitution=float(e), friction=floor.friction)
                for panel in slabs:
                    panel.material = material
                path = simulate(scene.room, p0, v0, t_end=seconds, compiled=compiled, rest_min_up=REST_MIN_UP)
                alive = path.t_end if path.at_rest else seconds
                length = min(steps, int(np.floor(alive / cfg.dt + 1e-9)) + 1)
                hits = [b for b in path.bounces if b.t <= (length - 1) * cfg.dt]
                if (len(hits) < 2 or any(b.material is not material for b in hits[:2])
                        or -hits[0].normal.dot(hits[0].v_in) < MIN_NORMAL_SPEED / min(values)
                        or hits[1].t + 0.06 > (length - 1) * cfg.dt):
                    break
                made.append((path.sample(times)[0].astype(np.float32), length, hits))
            if len(made) < len(values):
                continue
            for which, (path_positions, length, hits) in enumerate(made):
                for j in (0, 1):
                    b = hits[j]
                    for key, value in {"clip": len(positions), "index": j, "room": number, "t": b.t,
                                       "t_prev": hits[j - 1].t if j else -np.inf,
                                       "t_next": hits[j + 1].t if j + 1 < len(hits) else np.inf, "e": values[which],
                                       "f": floor.friction, "normal": b.normal, "v_in": b.v_in, "v_out": b.v_out,
                                       "value": which, "throw": throw_number}.items():
                        rows[key].append(value)
                positions.append(path_positions)
                lengths.append(length)
                room_index.append(len(patches))
            kept += 1
            throw_number += 1
        for panel in slabs:
            panel.material = floor
        if kept:
            p, c = build_wall_patches(torch.from_numpy(points).float(), cfg, torch.from_numpy(normals).float())
            patches.append(p.half())  # as stored in a packed dataset
            centers.append(c)
    table = {k: np.array(v) for k, v in rows.items()}
    table.update(speed_n=-(table["v_in"] * table["normal"]).sum(1), seen_same=table["index"].copy(),
                 ok=np.ones(len(table["t"]), dtype=bool), values=list(values))
    split = Split(torch.from_numpy(np.stack(positions)).to(device), torch.tensor(room_index, device=device),
                  torch.stack(patches).to(device), torch.stack(centers).to(device),
                  lengths=torch.tensor(lengths, device=device))
    return split, plan_probes(table, np.array(lengths), cfg)


def summarize_sweep(table: dict, watched: dict, hidden: dict) -> dict:
    """Implied restitution at each floor value: for the first bounce, where nothing has been seen
    and it can't depend on the value, and for the second, with the first watched and with it hidden."""
    e = table["e"]
    base = table["probed"] & (table["speed_n"] >= MIN_NORMAL_SPEED)
    # Only throws whose second bounce is probed at every value, so each value has the same throws.
    second = base & (table["index"] == 1)
    whole = np.bincount(table["throw"][second], minlength=table["throw"].max() + 1) == len(table["values"])
    first, second = base & (table["index"] == 0) & whole[table["throw"]], second & whole[table["throw"]]

    def per_value(e_hat: np.ndarray, where: np.ndarray) -> list:
        return [float(np.median(e_hat[where & (table["value"] == i)])) if (where & (table["value"] == i)).any() else float("nan")
                for i in range(len(table["values"]))]

    return {"values": list(table["values"]), "throws": int(whole.sum()), "rooms": int(len(np.unique(table["room"][second]))),
            "first_bounce": {"e_hat_by_value": per_value(watched["e_hat"], first), **bounce_stats(watched["e_hat"][first], e[first])},
            "second_bounce_watched": {"e_hat_by_value": per_value(watched["e_hat"], second),
                                      **bounce_stats(watched["e_hat"][second], e[second]),
                                      "sigma_n_cm": float(100 * np.nanmedian(watched["sigma_n"][second]))},
            "second_bounce_hidden": {"e_hat_by_value": per_value(hidden["e_hat"], second),
                                     **bounce_stats(hidden["e_hat"][second], e[second]),
                                     "sigma_n_cm": float(100 * np.nanmedian(hidden["sigma_n"][second]))}}
