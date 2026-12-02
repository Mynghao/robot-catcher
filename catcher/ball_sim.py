"""Event-driven point-ball simulation in NumPy.

Between bounces the ball follows exact ballistic flight
    p(t) = p0 + v0 t + 1/2 g t^2,
so the time of each surface crossing is the root of a polynomial (a quadratic for
flat surfaces, a quartic for spheres) and bounces are resolved exactly: no
tunnelling, no time-step dependence. At a bounce, about the surface normal n:
    v_n' = -e v_n,      v_t' = (1 - friction) v_t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .room import Room

GRAVITY = np.array([0.0, 0.0, -9.81])
REST_SPEED = 0.05  # normal speed (m/s) below which a bounce ends the trajectory
_EPS_T = 1e-9
_EPS_T_SAME_SURFACE = 1e-6  # ignore an immediate re-hit of the surface just bounced off
_EDGE_TOLERANCE = 1e-7  # triangles overlap by this much, so a ball can't slip through a shared edge


@dataclass
class Bounce:
    t: float
    position: np.ndarray
    panel_index: int  # index into room.panels, or -1 for a sphere or mesh
    v_in: np.ndarray
    v_out: np.ndarray
    normal: np.ndarray | None = None  # unit surface normal at the contact
    surface: str = ""  # name of the panel, sphere or mesh
    material: object = None  # the surface's Material


@dataclass
class Segment:
    """Ballistic flight starting at time t0 from (p0, v0)."""

    t0: float
    p0: np.ndarray
    v0: np.ndarray

    def state(self, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        tau = np.asarray(t, dtype=float)[..., None] - self.t0
        return self.p0 + self.v0 * tau + 0.5 * GRAVITY * tau**2, self.v0 + GRAVITY * tau


@dataclass
class BallTrajectory:
    segments: list[Segment]
    bounces: list[Bounce]
    t_end: float
    at_rest: bool  # ball stopped bouncing (on the floor) before t_end

    def sample(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions and velocities at the given times, each (len(times), 3).

        After the ball comes to rest it stays put with zero velocity.
        """
        times = np.asarray(times, dtype=float)
        starts = np.array([s.t0 for s in self.segments])
        seg_idx = np.clip(np.searchsorted(starts, times, side="right") - 1, 0, None)
        pos = np.empty((len(times), 3))
        vel = np.empty((len(times), 3))
        for i, seg in enumerate(self.segments):
            m = seg_idx == i
            if m.any():
                pos[m], vel[m] = seg.state(np.minimum(times[m], self.t_end))
        if self.at_rest:
            m = times >= self.t_end
            vel[m] = 0.0
        return pos, vel

    def num_bounces_before(self, t: float) -> int:
        return sum(b.t <= t for b in self.bounces)


def _crossing_times(d0: np.ndarray, dv: np.ndarray, a: np.ndarray, t_max: float, min_t: np.ndarray) -> np.ndarray:
    """Times at which a ballistic path crosses each of P planes.

    The signed distance to a plane is d0 + dv t + a t^2. Returns (P, 2), with inf for no crossing.
    An arc can cross a plane twice, going out and coming back, and both crossings count: a ball
    lobbed from below a table top passes the top's plane beside the table, then lands on it.
    """
    # Right after a bounce d0 ~ 0 and one root is the bounce itself, give or take rounding. The
    # ball is then on the side it is moving to, and only a return from that side is a crossing.
    on_plane = np.abs(d0) <= 1e-9
    linear = np.abs(a) < 1e-12
    disc = dv * dv - 4.0 * a * d0
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.maximum(disc, 0.0))
        t = np.stack([np.where(linear, -d0 / dv, (-dv - root) / (2.0 * a)),
                      np.where(linear, np.inf, (-dv + root) / (2.0 * a))], axis=1)
        returning = np.sign(dv)[:, None] * (dv[:, None] + 2.0 * a[:, None] * t) < 0.0
        ok = (np.isfinite(t) & (t > min_t[:, None]) & (t <= t_max) & (linear | (disc >= 0.0))[:, None]
              & (~on_plane[:, None] | returning))
    return np.where(ok, t, np.inf)


class CompiledRoom:
    """A room's geometry stacked into arrays, so each hit search is a few vectorized operations.

    Compile once and pass it to `simulate` when simulating many throws in the same room.
    It doesn't see later changes to the room's geometry; materials are read live.
    """

    def __init__(self, room: Room):
        self.room = room
        panels = room.panels
        self.rect_center = np.array([p.center for p in panels], dtype=float).reshape(-1, 3)
        self.rect_normal = np.array([p.normal for p in panels], dtype=float).reshape(-1, 3)
        self.rect_u = np.array([p.u for p in panels], dtype=float).reshape(-1, 3)
        self.rect_v = np.array([p.v for p in panels], dtype=float).reshape(-1, 3)
        self.rect_half = np.array([p.half_extents for p in panels], dtype=float).reshape(-1, 2)

        triangles = [m.triangles for m in room.meshes]
        self.tri = np.concatenate(triangles) if triangles else np.zeros((0, 3, 3))
        self.tri_mesh = np.concatenate([np.full(len(t), i) for i, t in enumerate(triangles)]) if triangles \
            else np.zeros(0, dtype=int)
        normals = [m.face_normals_and_areas()[0] for m in room.meshes]
        self.tri_normal = np.concatenate(normals) if normals else np.zeros((0, 3))
        # For each edge, a unit vector in the triangle's plane pointing to its inside.
        edges = np.roll(self.tri, -1, axis=1) - self.tri
        inward = np.cross(self.tri_normal[:, None, :], edges)
        self.tri_inward = inward / np.maximum(np.linalg.norm(inward, axis=2, keepdims=True), 1e-300)

    def _plane_hit(self, anchor, normal, p0, v0, t_max, last_index, inside) -> tuple[float, int]:
        if not len(anchor):
            return np.inf, -1
        min_t = np.full(len(anchor), _EPS_T)
        if last_index is not None:
            min_t[last_index] = _EPS_T_SAME_SURFACE
        t = _crossing_times(np.einsum("ij,ij->i", p0 - anchor, normal),
                            normal @ v0, 0.5 * (normal @ GRAVITY), t_max, min_t)
        finite = np.isfinite(t)
        if not finite.any():
            return np.inf, -1
        tt = np.where(finite, t, 0.0)[:, :, None]
        points = p0 + v0 * tt + 0.5 * GRAVITY * tt * tt  # (P, 2, 3)
        t = np.where(finite & inside(points), t, np.inf)
        flat = int(np.argmin(t))
        return float(t.flat[flat]), flat // 2

    def _in_rectangles(self, points: np.ndarray) -> np.ndarray:
        d = points - self.rect_center[:, None, :]
        return ((np.abs(np.einsum("pkj,pj->pk", d, self.rect_u)) <= self.rect_half[:, :1] + 1e-9)
                & (np.abs(np.einsum("pkj,pj->pk", d, self.rect_v)) <= self.rect_half[:, 1:] + 1e-9))

    def _in_triangles(self, points: np.ndarray) -> np.ndarray:
        d = points[:, :, None, :] - self.tri[:, None, :, :]  # (F, 2, 3 corners, 3)
        return (np.einsum("fkej,fej->fke", d, self.tri_inward) >= -_EDGE_TOLERANCE).all(axis=2)

    def _sphere_hit(self, sphere, p0, v0, t_max, min_t) -> float:
        d = p0 - sphere.center
        g = GRAVITY
        roots = np.roots([0.25 * g @ g, v0 @ g, v0 @ v0 + d @ g, 2.0 * d @ v0, d @ d - sphere.radius**2])
        best = np.inf
        for root in roots:
            if abs(root.imag) > 1e-7:
                continue
            t = root.real
            for _ in range(2):  # polish the root
                rel, vel = d + v0 * t + 0.5 * g * t * t, v0 + g * t
                slope = 2.0 * rel @ vel
                if slope != 0.0:
                    t -= (rel @ rel - sphere.radius**2) / slope
            rel, vel = d + v0 * t + 0.5 * g * t * t, v0 + g * t
            if min_t < t <= t_max and rel @ vel < 0.0 and t < best:  # moving inward: an outside hit
                best = t
        return best

    def first_hit(self, p0: np.ndarray, v0: np.ndarray, t_max: float,
                  last: tuple[str, int] | None = None) -> tuple[float, str, int] | None:
        """Earliest (dt, kind, index) at which the flight from (p0, v0) hits a surface.

        kind is "panel", "triangle" or "sphere"; index is into room.panels, the stacked
        triangles, or room.spheres. `last` is the surface the ball just bounced off.
        """
        last_kind, last_index = last if last is not None else (None, None)
        best = (np.inf, "", -1)
        t, k = self._plane_hit(self.rect_center, self.rect_normal, p0, v0, t_max,
                               last_index if last_kind == "panel" else None, self._in_rectangles)
        if t < best[0]:
            best = (t, "panel", k)
        t, k = self._plane_hit(self.tri[:, 0], self.tri_normal, p0, v0, t_max,
                               last_index if last_kind == "triangle" else None, self._in_triangles)
        if t < best[0]:
            best = (t, "triangle", k)
        for i, sphere in enumerate(self.room.spheres):
            same = last_kind == "sphere" and last_index == i
            t = self._sphere_hit(sphere, p0, v0, t_max, _EPS_T_SAME_SURFACE if same else _EPS_T)
            if t < best[0]:
                best = (t, "sphere", i)
        return best if np.isfinite(best[0]) else None


def simulate(room: Room, p0, v0, t_end: float = 3.0, max_bounces: int = 50,
             compiled: CompiledRoom | None = None, rest_min_up: float = 0.7) -> BallTrajectory:
    """Simulate a point ball from (p0, v0) at t=0 until t_end.

    The ball is at rest once it leaves a surface slower than REST_SPEED and the surface faces
    upward on the ball's side, with a normal whose z is above rest_min_up. From there on a real
    ball rolls or slides, which this simulator doesn't model. The default only stops on roughly
    level surfaces and lets the ball keep hopping down a slope; pass a value near 0 to stop on
    any slope, as data generation does for surfaces that kill the bounce.
    """
    scene = compiled if compiled is not None else CompiledRoom(room)
    p = np.asarray(p0, dtype=float)
    v = np.asarray(v0, dtype=float)
    t = 0.0
    segments = [Segment(t, p.copy(), v.copy())]
    bounces: list[Bounce] = []
    last = None
    while len(bounces) < max_bounces:
        hit = scene.first_hit(p, v, t_end - t, last)
        if hit is None:
            return BallTrajectory(segments, bounces, t_end, at_rest=False)
        dt, kind, index = hit
        p, v_in = segments[-1].state(t + dt)
        t += dt
        # Snap exactly onto the surface to avoid drift through it.
        if kind == "sphere":
            surface = room.spheres[index]
            n = (p - surface.center) / np.linalg.norm(p - surface.center)
            p = surface.center + surface.radius * n
        elif kind == "panel":
            surface = room.panels[index]
            n = surface.normal
            p = p - n.dot(p - surface.center) * n
        else:
            surface = room.meshes[scene.tri_mesh[index]]
            n = scene.tri_normal[index]
            p = p - n.dot(p - scene.tri[index, 0]) * n
        vn = n.dot(v_in) * n
        vt = v_in - vn
        v = -surface.material.restitution * vn + (1.0 - surface.material.friction) * vt
        bounces.append(Bounce(t, p.copy(), index if kind == "panel" else -1, v_in, v.copy(), n.copy(), surface.name,
                              surface.material))
        # At rest: barely leaving a surface that faces upward on the ball's side.
        leaving = n.dot(v)
        if abs(leaving) < REST_SPEED and n[2] * np.sign(leaving) > rest_min_up:
            return BallTrajectory(segments, bounces, t, at_rest=True)
        segments.append(Segment(t, p.copy(), v.copy()))
        last = (kind, index)
    return BallTrajectory(segments, bounces, t, at_rest=True)
