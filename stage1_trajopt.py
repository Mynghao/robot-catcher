"""Stage 1 with a pillar: trajectory optimization instead of RRT.

For a candidate catch, optimizes N joint waypoints over exactly the time left. Least-squares costs:
smoothness, plus hinge penalties on pillar clearance and joint speed, plus the cup's final position
and axis. The final joint pose is free, so roll and elbow are whatever suits the motion. Solved by
Levenberg-Marquardt from a few initial guesses, since a local optimizer can't cross the pillar. A
result counts only if it passes the checks in `valid`. DiffIK then tracks it, as in stage1_rrt.py.

Usage:
  .venv/bin/python stage1_trajopt.py --trials 15 --verbose
  .venv/bin/python stage1_trajopt.py --trials 10 --video media/iiwa_pillar_trajopt.mp4
"""
import argparse
import time

import mujoco
import numpy as np

from scene import PILLAR_RADIUS, PILLAR_XY, load_model
from stage1 import Aero, PREDICTORS, QD_MAX, Q_HOME
from stage1_rrt import (ARRIVE_EARLY, GOAL_AXIS_COS, GOAL_POS_TOL, ArmChecker, RRTEpisode, TimedPath,
                        sample_clear_throw)

N = 12               # waypoints
OPT_MARGIN = 0.07    # clearance the cost aims for; `valid` then requires the planner's PLAN_MARGIN, m
SPEED_FRACTION = 0.95
W_SMOOTH, W_SPEED, W_CLEAR, W_END, W_AXIS = 0.1, 10.0, 10.0, 10.0, 3.0
ITERS = 80
Q_TUCK = np.array([0.0, -0.2, 0.0, -2.0, 0.0, 0.4, 0.0])  # arm pulled in, to pass the pillar


class TrajOpt:
    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.arm = ArmChecker(model)
        self.site = self.arm.mouth
        self.lo, self.hi = model.jnt_range[:7].T
        self.jac = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))

    def _clear_rows(self, q):
        """Residuals and Jacobian rows of the clearance hinge at one waypoint."""
        d, arm = self.d, self.arm
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        pts = np.vstack([d.xpos[arm.bodies], d.site_xpos[self.site]])
        r, J = [], []
        for i, body in enumerate(arm.bodies):
            seg = pts[i + 1] - pts[i]
            s = np.clip((PILLAR_XY - pts[i, :2]) @ seg[:2] / max(seg[:2] @ seg[:2], 1e-12), 0, 1)
            c = pts[i] + s * seg
            away = c[:2] - PILLAR_XY
            dist = max(np.linalg.norm(away), 1e-6)
            short = OPT_MARGIN - (dist - PILLAR_RADIUS - arm.radii[i])
            if short > 0:
                mujoco.mj_jac(self.m, d, self.jac, None, c, body)
                r.append(W_CLEAR * short)
                J.append(-W_CLEAR * (away / dist) @ self.jac[:2, :7])
        return r, J

    def _end_rows(self, q, p, z):
        d = self.d
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_jacSite(self.m, d, self.jac, self.jr, self.site)
        cur = d.site_xmat[self.site].reshape(3, 3)[:, 2]
        e1 = np.cross(cur, [0, 0, 1.0] if abs(cur[2]) < 0.9 else [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(cur, e1)
        w = np.cross(cur, z)   # rotation still needed
        r = np.concatenate([W_END * (d.site_xpos[self.site] - p), -W_AXIS * np.array([e1 @ w, e2 @ w])])
        J = np.vstack([W_END * self.jac[:, :7], W_AXIS * e1 @ self.jr[:, :7], W_AXIS * e2 @ self.jr[:, :7]])
        return r, J

    def _residuals(self, X, q0, p, z, dt):
        rows, cols = [], []   # (residual, {waypoint index: 7-vector})
        vmax = SPEED_FRACTION * QD_MAX * dt
        Q = np.vstack([q0, X])
        for i in range(1, N + 1):
            dq = Q[i] - Q[i - 1]
            for j in range(7):
                terms = {i - 1: np.eye(7)[j] * W_SMOOTH}
                if i > 1:
                    terms[i - 2] = -np.eye(7)[j] * W_SMOOTH
                rows.append(W_SMOOTH * dq[j])
                cols.append(terms)
                excess = abs(dq[j]) - vmax[j]
                if excess > 0:
                    sgn = np.sign(dq[j]) * W_SPEED
                    terms = {i - 1: np.eye(7)[j] * sgn}
                    if i > 1:
                        terms[i - 2] = -np.eye(7)[j] * sgn
                    rows.append(W_SPEED * excess)
                    cols.append(terms)
            r, J = self._clear_rows(Q[i])
            rows += r
            cols += [{i - 1: g} for g in J]
        r, J = self._end_rows(Q[N], p, z)
        rows += list(r)
        cols += [{N - 1: g} for g in J]
        return np.array(rows), cols

    def _solve(self, X, q0, p, z, dt):
        lam = 1e-2
        r, cols = self._residuals(X, q0, p, z, dt)
        cost = r @ r
        for _ in range(ITERS):
            J = np.zeros((len(r), N * 7))
            for k, terms in enumerate(cols):
                for i, g in terms.items():
                    J[k, 7 * i : 7 * i + 7] = g
            step = np.linalg.solve(J.T @ J + lam * np.eye(N * 7), -J.T @ r).reshape(N, 7)
            Xn = np.clip(X + step, self.lo, self.hi)
            rn, cn = self._residuals(Xn, q0, p, z, dt)
            if rn @ rn < cost:
                X, r, cols, cost, lam = Xn, rn, cn, rn @ rn, max(lam / 3, 1e-5)
            else:
                lam *= 5
                if lam > 1e4:
                    break
        return X

    def valid(self, X, q0, p, z, dt):
        Q = np.vstack([q0, X])
        if np.any(np.abs(np.diff(Q, axis=0)) > QD_MAX * dt):
            return False
        if not all(self.arm.edge_free(Q[i], Q[i + 1]) for i in range(N)):
            return False
        self.d.qpos[:7] = Q[-1]
        mujoco.mj_kinematics(self.m, self.d)
        axis = self.d.site_xmat[self.site].reshape(3, 3)[:, 2]
        return np.linalg.norm(self.d.site_xpos[self.site] - p) < GOAL_POS_TOL and axis @ z > GOAL_AXIS_COS

    def plan(self, q0, q_end, p, z, duration):
        """Waypoints reaching (p, z) in `duration`, or None. q_end is a guess at the final pose."""
        dt = duration / N
        s = np.linspace(1 / N, 1, N)[:, None]
        line = q0 + s * (q_end - q0)
        bump = np.sin(np.pi * s)
        guesses = [line]
        for side in (-1.0, 1.0):   # through a tucked pose, passing the pillar on either side
            tuck = Q_TUCK.copy()
            tuck[0] = np.arctan2(*PILLAR_XY[::-1]) + side * 0.6
            guesses.append(line + bump * (tuck - (q0 + q_end) / 2))
        for X in guesses:
            X = self._solve(np.clip(X, self.lo, self.hi), q0, p, z, dt)
            if self.valid(X, q0, p, z, dt):
                return X
        return None


class FixedTimePath(TimedPath):
    def __init__(self, path, t0, duration):
        self.q = np.array(path)
        self.t = t0 + np.linspace(0, duration, len(path))


class TrajOptEpisode(RRTEpisode):
    def __init__(self, model, predictor, rng, noise_std, blind_radius):
        super().__init__(model, predictor, rng, noise_std, blind_radius, True)
        self.opt = TrajOpt(model)
        self.planner.n_candidates = 3

    def guess_end(self, p, z):
        """Final-pose guess: DiffIK from the current pose, ignoring the pillar."""
        self.goal_ik.reset(self.ik.q)
        for _ in range(60):
            q = self.goal_ik.step(p, z, 0.02, q_ref=self.ik.q)
        return q.copy()

    def plan_to(self, t, p, z, deadline):
        tic = time.perf_counter()
        duration = deadline - t
        X = None
        if duration > 0.15:
            q0 = self.ik.q.copy()
            X = self.opt.plan(q0, self.guess_end(p, z), p, z, duration)
        self.plan_ms.append(1000 * (time.perf_counter() - tic))
        if X is None:
            self.plan_fails += 1
            return False
        self.path = FixedTimePath(np.vstack([self.ik.q, X]), t, duration)
        self.goal, self.q_goal = (p.copy(), z.copy()), X[-1].copy()
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--predictor", choices=list(PREDICTORS), default="drag")
    ap.add_argument("--spin", type=float, default=150.0)
    ap.add_argument("--blind", type=float, default=2.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--video", type=str, default=None, help="write an mp4 of the episodes")
    args = ap.parse_args()

    model = load_model(pillar=True)
    renderer = frames = None
    if args.video:
        renderer = mujoco.Renderer(model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.6, 0, 0.6]
        cam.distance, cam.azimuth, cam.elevation = 3.5, -125, -15
        frames = {"cam": cam, "img": []}
    rng = np.random.default_rng(args.seed)
    ep = TrajOptEpisode(model, PREDICTORS[args.predictor](), np.random.default_rng(args.seed + 1), args.noise, args.blind)
    caught, hits, ms = [], [], []
    for k in range(args.trials):
        aero = Aero.sample(rng, args.spin)
        ep.reset(*sample_clear_throw(rng, aero), aero)
        caught.append(ep.run(frames=frames, renderer=renderer))
        hits.append(ep.min_clearance < 0)
        ms += ep.plan_ms
        if args.verbose:
            print(f"  trial {k:3d}: {'CATCH' if caught[-1] else 'drop '}  clearance={ep.min_clearance * 100:5.1f} cm  "
                  f"plans={len(ep.plan_ms)} failed={ep.plan_fails}", flush=True)
    caught, hits = np.array(caught), np.array(hits)
    print(f"TrajOpt: caught {caught.sum()}/{len(caught)}, arm hit the pillar on {hits.sum()}, "
          f"clean catches (no hit) {(caught & ~hits).sum()}/{len(caught)} = {(caught & ~hits).mean():.0%}")
    print(f"  planning calls {len(ms)}, time median {np.median(ms):.0f} ms, max {np.max(ms):.0f} ms")
    if args.video:
        import imageio.v3 as iio
        iio.imwrite(args.video, np.stack(frames["img"]), fps=30)
        print("wrote", args.video)


if __name__ == "__main__":
    main()
