"""A simulator given what the trained model is given: the room as a cloud of points with normals,
and the ball's positions so far. It is the other way to predict a throw, to set the model against.

The cloud is the model's own (the points of a room's patches, catcher.trajectory.model). Each point
stands for a little disc of surface, facing along its normal and reaching about as far as its
neighbours; the ball flies as in catcher.ball_sim (exact parabolas, v_n' = -e v_n,
v_t' = (1 - friction) v_t) and bounces off the first disc it meets from the front. Nothing says
what a surface is made of, so each run draws its materials from those of the training rooms: one
each for floor, walls and ceiling, which the cloud tells apart by how they were scanned and which
way they face, and one per bounce off anything else. Several runs give a mean path and a spread,
which is what the catch test takes from the model.

Where the ball is and how fast it moves is read from the last positions seen, which are exact in
the catch test; the model is shown the same.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from catcher.ball_sim import GRAVITY, REST_SPEED, _crossing_times

CLASSES = ("floor", "wall", "ceiling", "object")
SHELL_SPACING = 0.06  # m: points farther apart than this are floor, wall or ceiling (scanned 0.10 apart; objects 0.03)
REST_MIN_UP = 0.02  # as the clips were made (catcher.trajectory.generate_furnished)
MAX_BOUNCES = 64


@dataclass
class Cloud:
    points: np.ndarray  # (N, 3) m
    normals: np.ndarray  # (N, 3) unit, out of the surface
    radius: np.ndarray  # (N,) m: how far each point's disc reaches
    kind: np.ndarray  # (N,) index into CLASSES


def spacing(points: np.ndarray, nearest: int = 4, rows: int = 2048) -> np.ndarray:
    """Distance from each point to its `nearest`-th neighbour."""
    p = torch.from_numpy(points).float()
    out = [torch.cdist(p[i:i + rows], p).topk(nearest + 1, largest=False).values[:, -1] for i in range(0, len(p), rows)]
    return torch.cat(out).numpy().astype(float)


def make_cloud(points: np.ndarray, normals: np.ndarray, reach: float = 1.0) -> Cloud:
    """Discs for a cloud: each reaches `reach` times the distance to its fourth neighbour."""
    points, normals = np.asarray(points, float), np.asarray(normals, float)
    _, first = np.unique(np.round(points / 0.002).astype(np.int64), axis=0, return_index=True)  # a point is in several patches
    first.sort()
    points, normals = points[first], normals[first]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    apart = spacing(points)
    shell = apart > SHELL_SPACING
    kind = np.where(~shell, 3, np.where(normals[:, 2] > 0.7, 0, np.where(normals[:, 2] < -0.7, 2, 1)))
    return Cloud(points, normals, reach * apart, kind)


def cloud_from_patches(patches: np.ndarray, centers: np.ndarray, length_scale: float, reach: float = 1.0) -> Cloud:
    """The cloud a room's patches hold (M, m, 6) with centres (M, 4), as catcher.trajectory.model.build_wall_patches
    makes them for clouds scanned at a set spacing: back in metres."""
    patches, centers = np.asarray(patches, float), np.asarray(centers, float)
    points = centers[:, None, :3] * length_scale + patches[..., :3] * np.exp(centers[:, 3])[:, None, None]
    return make_cloud(points.reshape(-1, 3), patches[..., 3:6].reshape(-1, 3), reach)


def first_hit(cloud: Cloud, p0: np.ndarray, v0: np.ndarray, t_max: float) -> tuple[float, int]:
    """When the flight from (p0, v0) first meets a disc from its front, and which; (inf, -1) if none does by t_max."""
    # Only discs near the flight can be met: those within their reach of the box it stays in.
    ends = np.stack([p0, p0 + v0 * t_max + 0.5 * GRAVITY * t_max**2])
    top = -v0[2] / GRAVITY[2]
    if 0.0 < top < t_max:
        ends = np.vstack([ends, p0 + v0 * top + 0.5 * GRAVITY * top**2])
    reach = float(cloud.radius.max())
    near = np.flatnonzero(((cloud.points >= ends.min(0) - reach) & (cloud.points <= ends.max(0) + reach)).all(1))
    if not len(near):
        return np.inf, -1
    points, n = cloud.points[near], cloud.normals[near]
    d0 = np.einsum("ij,ij->i", p0 - points, n)
    dv, a = n @ v0, 0.5 * (n @ GRAVITY)
    t = _crossing_times(d0, dv, a, t_max, np.full(len(n), 1e-9))
    rows, which = np.nonzero(np.isfinite(t))
    tt = t[rows, which]
    front = dv[rows] + 2.0 * a[rows] * tt < 0.0  # moving against the normal
    rows, tt = rows[front], tt[front]
    at = p0 + v0 * tt[:, None] + 0.5 * GRAVITY * tt[:, None] ** 2
    on = ((at - points[rows]) ** 2).sum(1) <= cloud.radius[near[rows]] ** 2
    if not on.any():
        return np.inf, -1
    best = int(np.argmin(np.where(on, tt, np.inf)))
    return float(tt[best]), int(near[rows[best]])


def rollout(cloud: Cloud, p0: np.ndarray, v0: np.ndarray, times: np.ndarray, shell: np.ndarray, objects: np.ndarray,
            rng: np.random.Generator, first: tuple[float, int] | None = None) -> np.ndarray:
    """Where the ball is at `times` (P,) seconds from now, starting from (p0, v0).

    shell (3, 2) is the (restitution, friction) of floor, walls and ceiling in this run; objects
    (K, 2) is what each bounce off anything else draws from. `first` is first_hit for the start,
    where it is known already: every run of one prediction flies alike until its first bounce."""
    p, v, t = np.array(p0, float), np.array(v0, float), 0.0
    end = float(times[-1])
    out = np.empty((len(times), 3))
    done = 0
    for bounce in range(MAX_BOUNCES):
        dt, hit = first if bounce == 0 and first is not None else first_hit(cloud, p, v, end - t)
        upto = len(times) if hit < 0 else int(np.searchsorted(times, t + dt, side="right"))
        tau = times[done:upto] - t
        out[done:upto] = p + v * tau[:, None] + 0.5 * GRAVITY * tau[:, None] ** 2
        done = upto
        if hit < 0:
            return out
        p = p + v * dt + 0.5 * GRAVITY * dt * dt
        v = v + GRAVITY * dt
        t += dt
        n = cloud.normals[hit]
        p = p - n.dot(p - cloud.points[hit]) * n  # onto the disc
        restitution, friction = shell[cloud.kind[hit]] if cloud.kind[hit] < 3 else objects[rng.integers(len(objects))]
        vn = n.dot(v) * n
        v = -restitution * vn + (1.0 - friction) * (v - vn)
        if abs(n.dot(v)) < REST_SPEED and n[2] > REST_MIN_UP:  # it stops bouncing here; the clips end there too
            break
    out[done:] = p
    return out


def ball_state(seen: np.ndarray, dt: float, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity now, from the positions seen so far (S, 3), one per dt.

    Exact positions (noise 0) give them exactly, unless the ball bounced in the last dt; a ball
    that has not moved lies still. With `noise` metres of error on each position, a free flight is
    fitted to the latest positions: as many as still lie on one, which is back to the last bounce."""
    p = np.asarray(seen[-1], float)
    if noise <= 0:
        if len(seen) >= 3 and np.array_equal(seen[-1], seen[-2]) and np.array_equal(seen[-2], seen[-3]):
            return p, np.zeros(3)
        return p, (p - seen[-2]) / dt + 0.5 * GRAVITY * dt
    best = None
    for k in (3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if k > len(seen):
            break
        tau = dt * np.arange(1 - k, 1)
        basis = np.stack([np.ones(k), tau], axis=1)
        fit, *_ = np.linalg.lstsq(basis, np.asarray(seen[-k:], float) - 0.5 * np.outer(tau**2, GRAVITY), rcond=None)
        off = np.linalg.norm(basis @ fit + 0.5 * np.outer(tau**2, GRAVITY) - seen[-k:], axis=1)
        if best is not None and (off.max() > 4.0 * noise * np.sqrt(3.0) or np.sqrt((off**2).mean()) > 1.5 * noise * np.sqrt(3.0)):
            break  # a bounce is among these
        best = fit
    return best[0], best[1]


def draw_shell(pools: dict[str, np.ndarray], runs: int, rng: np.random.Generator) -> np.ndarray:
    """(runs, 3, 2): each run's floor, wall and ceiling, from the training rooms' own."""
    return np.stack([pools[name][rng.integers(len(pools[name]), size=runs)] for name in CLASSES[:3]], axis=1)


def predict(cloud: Cloud, seen: np.ndarray, dt: float, times: np.ndarray, shell: np.ndarray, pools: dict[str, np.ndarray],
            rng: np.random.Generator, noise: float = 0.0) -> np.ndarray:
    """One future per row of shell (runs, 3, 2): (runs, P, 3), at `times` seconds after the last position seen.
    `noise` is the error on the positions seen (ball_state)."""
    p, v = ball_state(seen, dt, noise)
    if not v.any():
        return np.broadcast_to(p, (len(shell), len(times), 3)).copy()
    first = first_hit(cloud, p, v, float(times[-1]))
    return np.stack([rollout(cloud, p, v, times, materials, pools["object"], rng, first) for materials in shell])
