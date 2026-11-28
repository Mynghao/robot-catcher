"""Predict a throw by physics on the room's point cloud: fit the flight, find the surface it crosses, bounce.

Surfaces come from the cloud (points, normals, and labels for boards and pillar), not from the room's panels.
Walls, floor and ceiling have known bounciness. That of boards cannot be seen before the hit, so it is
set to its average (or sampled), then measured from the observations after the hit.
"""
import numpy as np

from catcher.ball_sim import GRAVITY

E_RANGE, F_RANGE = (0.3, 0.95), (0.05, 0.4)    # what catcher.room.random_board draws from
E_MEAN, F_MEAN = np.mean(E_RANGE), np.mean(F_RANGE)
WALL, FLOOR, CEILING = (0.60, 0.15), (0.75, 0.10), (0.50, 0.15)


def _hull(q):
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    q = q[np.lexsort((q[:, 1], q[:, 0]))]

    def half(pts):
        h = []
        for p in pts:
            while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                  <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])):
                h.pop()
            h.append(p)
        return h[:-1]

    return np.array(half(q) + half(q[::-1]))


class Surface:
    def __init__(self, points, normal, is_object, margin):
        self.c, self.n, self.obj = points.mean(0), normal, is_object
        u = np.cross(normal, [0, 0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        self.uv = np.stack([u, np.cross(normal, u)])
        h = _hull((points - self.c) @ self.uv.T)
        e = np.roll(h, -1, 0) - h
        self.out = np.stack([e[:, 1], -e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True)
        self.off = (self.out * h).sum(1) + margin

    def contains(self, x):
        return bool((self.out @ (self.uv @ (x - self.c)) <= self.off).all())


def find_surfaces(points, normals, is_object, tol=0.005):
    """Group points that share a plane. Points off any sizeable plane are dropped."""
    out = []
    for obj in (True, False):
        P, N = points[is_object == obj], normals[is_object == obj]
        while len(P) >= 8:
            m = (np.abs((P - P[0]) @ N[0]) < tol) & (np.abs(N @ N[0]) > 0.98)
            if m.sum() >= 8:    # points stop short of the true edge by about their spacing
                out.append(Surface(P[m], N[0], obj, 0.01 if obj else 0.1))
            P, N = P[~m], N[~m]
    return out


def first_hit(surfaces, p, v, t_max, skip=None):
    """(time, surface) of the first surface the flight crosses, or None. `skip` was just bounced off."""
    best = None
    for s in surfaces:
        a, b, d = 0.5 * s.n @ GRAVITY, s.n @ v, s.n @ (p - s.c)
        if abs(a) < 1e-9:
            roots = (-d / b,) if abs(b) > 1e-9 else ()
        else:
            disc = b * b - 4 * a * d
            if disc < 0:
                continue
            q = np.sqrt(disc)
            roots = ((-b - q) / (2 * a), (-b + q) / (2 * a))
        for r in sorted(roots):
            if r <= (0.02 if s is skip else 1e-4) or r > t_max or (best and r >= best[0]):
                continue
            if s.contains(p + v * r + 0.5 * GRAVITY * r * r):
                best = (r, s)
                break
    return best


def bounce(s, u, e_obj, f_obj):
    if s.obj:
        e, f = e_obj, f_obj
    elif abs(s.n[2]) > 0.9:
        e, f = FLOOR if u[2] < 0 else CEILING
    else:
        e, f = WALL
    un = (s.n @ u) * s.n
    return -e * un + (1 - f) * (u - un)


def flight(surfaces, p, v, ahead, e_obj=E_MEAN, f_obj=F_MEAN, skip=None, max_bounces=8):
    """Segments [(start time, p, v)] covering `ahead` seconds from state (p, v)."""
    segs, t = [(0.0, p, v)], 0.0
    for _ in range(max_bounces):
        hit = first_hit(surfaces, p, v, ahead - t, skip)
        if hit is None:
            break
        r, skip = hit
        u = v + GRAVITY * r
        p, v, t = p + v * r + 0.5 * GRAVITY * r * r, bounce(skip, u, e_obj, f_obj), t + r
        segs.append((t, p, v))
    return segs


def sample_segments(segs, t):
    t = np.atleast_1d(np.asarray(t, float))
    starts = np.array([s[0] for s in segs])
    k = np.maximum(np.searchsorted(starts, t, side="right") - 1, 0)
    p0, v0 = np.array([s[1] for s in segs])[k], np.array([s[2] for s in segs])[k]
    tau = (t - starts[k])[:, None]
    return p0 + v0 * tau + 0.5 * GRAVITY * tau**2, v0 + GRAVITY * tau


class CloudPredictor:
    """observe / predict / ready, as in stage1.py. Finds bounces in the observations by itself."""

    def __init__(self, points, normals, is_object, horizon=2.0, sigma=0.005, min_obs=8, detect=42.0):
        self.surfaces = find_surfaces(points, normals, is_object)
        self.horizon, self.sigma, self.min_obs, self.detect = horizon, sigma, min_obs, detect
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(0)
        self.ts, self.ps = [], []    # the current flight only
        self.prior = None            # (time, mean, information) of the state just after the last impact
        self.after = None            # surface last bounced off
        self.state = self.segs = None
        self.bounce_times = []

    @property
    def ready(self):
        return self.state is not None

    def _fit(self, ts, ps, prior=None):
        """(t0, state at t0, its information, misfit in units of the noise)."""
        ts = np.asarray(ts)
        t0 = ts[0] if prior is None else prior[0]
        tau = ts - t0
        y = np.asarray(ps) - 0.5 * np.outer(tau**2, GRAVITY)
        A = np.stack([np.ones_like(tau), tau], 1)
        H, g = np.kron(A.T @ A, np.eye(3)) / self.sigma**2, (A.T @ y).reshape(-1) / self.sigma**2
        if prior is not None:
            H, g = H + prior[2], g + prior[2] @ prior[1]
        x = np.linalg.solve(H + 1e-6 * np.eye(6), g)
        cost = ((y - A @ x.reshape(2, 3)) ** 2).sum() / self.sigma**2
        if prior is not None:
            cost += (x - prior[1]) @ prior[2] @ (x - prior[1])
        return t0, x, H, cost

    def _impact(self, ts, ps, t_split):
        """Prior for the flight after a bounce near t_split, and the surface, from the flight before it."""
        t0, x, _, _ = self._fit(ts, ps, self.prior)
        hit = first_hit(self.surfaces, x[:3], x[3:], t_split + 0.04 - t0, self.after)
        if hit is None or abs(t0 + hit[0] - t_split) > 0.04:
            return None
        r, s = hit
        u, p = x[3:] + GRAVITY * r, x[:3] + x[3:] * r + 0.5 * GRAVITY * r * r
        outs = np.array([bounce(s, u, self.rng.uniform(*E_RANGE), self.rng.uniform(*F_RANGE)) for _ in range(200)])
        cov = np.zeros((6, 6))
        cov[:3, :3] = 0.01**2 * np.eye(3)
        cov[3:, 3:] = np.cov(outs.T) + 0.1**2 * np.eye(3)
        return (t0 + r, np.concatenate([p, outs.mean(0)]), np.linalg.inv(cov)), s

    def observe(self, t, p):
        self.ts.append(t)
        self.ps.append(np.array(p, float))
        ts, ps, n = self.ts, self.ps, len(self.ts)
        if n >= 5:
            # Does splitting the recent observations into two flights fit much better than one flight?
            whole = self._fit(ts, ps, self.prior)[3]
            costs = {j: self._fit(ts[:j], ps[:j], self.prior)[3] + self._fit(ts[j:], ps[j:])[3]
                     for j in range(max(3, n - 8), n - 1)}
            j = min(costs, key=costs.get)
            if whole - costs[j] > self.detect:
                impact = self._impact(ts[:j], ps[:j], 0.5 * (ts[j - 1] + ts[j]))
                self.ts, self.ps = ts[j:], ps[j:]
                self.prior, self.after = impact or (None, None)
                self.bounce_times.append(self.prior[0] if impact else self.ts[0])
        need = 2 if self.prior is not None else 3 if self.bounce_times else self.min_obs
        if len(self.ts) >= need:
            t0, x, H, _ = self._fit(self.ts, self.ps, self.prior)
            self.state, self.state_after, self.segs = (t0, x, H), self.after, None

    def _flight(self, x, e, f):
        ahead = self.ts[-1] - self.state[0] + self.horizon + 0.2
        return flight(self.surfaces, x[:3], x[3:], ahead, e, f, self.state_after)

    def predict(self, t):
        if self.segs is None:
            self.segs = self._flight(self.state[1], E_MEAN, F_MEAN)
        return sample_segments(self.segs, np.atleast_1d(t) - self.state[0])

    def sample(self, t, n=32):
        """n possible futures (n, len(t), 3): unknown bounciness and fit uncertainty."""
        L = np.linalg.cholesky(np.linalg.inv(self.state[2] + 1e-6 * np.eye(6)))
        out = []
        for _ in range(n):
            segs = self._flight(self.state[1] + L @ self.rng.normal(size=6),
                                self.rng.uniform(*E_RANGE), self.rng.uniform(*F_RANGE))
            out.append(sample_segments(segs, np.atleast_1d(t) - self.state[0])[0])
        return np.array(out)
