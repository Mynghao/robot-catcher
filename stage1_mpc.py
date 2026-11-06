"""Stage 1 with a pillar: model predictive control instead of a planner.

Every SOLVE_TICKS control ticks, optimizes joint velocities over the next H steps and runs the first:

    min  sum_k w_k |cup error at step k|^2 + R |u|^2 + S |u_k - u_(k-1)|^2
    s.t. joint speed and position limits, pillar clearance at every step (hard constraints)

Weights w_k are large from the catch time on, and small before it, so the arm can move away from the
target for a while in order to pass the pillar. The problem is linearized around a nominal rollout
and solved as a QP (sequential QP). Several nominals are tried (last solution, and tucked past either
side of the pillar) because linearization is local. The best one by true rollout cost is kept.

Usage:
  .venv/bin/python stage1_mpc.py --trials 15 --verbose
  .venv/bin/python stage1_mpc.py --trials 10 --video media/iiwa_pillar_mpc.mp4
"""
import argparse
import time

import mujoco
import numpy as np
import quadprog

from scene import PILLAR_RADIUS, PILLAR_XY, load_model
from stage1 import Aero, CTRL_HZ, PREDICTORS, QD_MAX
from stage1_qp import ClearPlanner, PillarDiffIK
from stage1_rrt import ArmChecker, PLAN_MARGIN, sample_clear_throw
from stage1_trajopt import Q_TUCK

H = 16               # horizon steps
DT = 0.08            # step length, s
SOLVE_TICKS = round(DT * CTRL_HZ)
SQP_ITERS = 2
TRUST = 1.0          # max change from the nominal joint velocity per SQP iteration, rad/s
W_EARLY, W_AXIS = 0.02, 0.5
R, S = 1e-5, 1e-4
HANDOFF = 0.2        # the pillar-safe DiffIK finishes the last stretch, where it is more accurate, s
SAFE = PLAN_MARGIN
INFLUENCE = 0.3


class MPC:
    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.arm = ArmChecker(model)
        self.site = self.arm.mouth
        self.lo, self.hi = model.jnt_range[:7].T
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))
        self.jc = np.zeros((3, model.nv))
        self.u_max = 0.95 * QD_MAX
        n = 7 * H
        self.A = [np.hstack([DT * np.eye(7)] * (k + 1) + [np.zeros((7, n - 7 * (k + 1)))]) for k in range(H)]
        D = np.eye(n) - np.eye(n, k=-7)     # differences between consecutive u
        self.H0 = R * np.eye(n) + S * D.T @ D
        self.limit_rows = np.vstack(self.A)

    def _fk(self, q):
        d = self.d
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def rollout(self, q0, U):
        return q0 + DT * np.cumsum(U, axis=0)

    def _task(self, p, z):
        """Cup error and Jacobian at the current kinematics: 3 position rows, 2 axis rows."""
        d = self.d
        mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.site)
        cur = d.site_xmat[self.site].reshape(3, 3)[:, 2]
        e1 = np.cross(cur, [0, 0, 1.0] if abs(cur[2]) < 0.9 else [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(cur, e1)
        w = np.cross(cur, z)
        e = np.concatenate([d.site_xpos[self.site] - p, -W_AXIS * np.array([e1 @ w, e2 @ w])])
        J = np.vstack([self.jp[:, :7], W_AXIS * e1 @ self.jr[:, :7], W_AXIS * e2 @ self.jr[:, :7]])
        return e, J

    def _clearance_rows(self):
        d, arm = self.d, self.arm
        pts = np.vstack([d.xpos[arm.bodies], d.site_xpos[self.site]])
        out = []
        for i, body in enumerate(arm.bodies):
            seg = pts[i + 1] - pts[i]
            s = np.clip((PILLAR_XY - pts[i, :2]) @ seg[:2] / max(seg[:2] @ seg[:2], 1e-12), 0, 1)
            c = pts[i] + s * seg
            away = c[:2] - PILLAR_XY
            dist = max(np.linalg.norm(away), 1e-6)
            clear = dist - PILLAR_RADIUS - arm.radii[i]
            if clear < INFLUENCE:
                mujoco.mj_jac(self.m, d, self.jc, None, c, body)
                out.append((clear, (away / dist) @ self.jc[:2, :7]))
        return out

    def _weights(self, t_left):
        k_hit = min(H - 1, max(0, int(np.ceil(t_left / DT)) - 1))
        return np.where(np.arange(H) >= k_hit, 1.0, W_EARLY)

    def _qp(self, q0, U, p, z, w):
        n = 7 * H
        Q = self.rollout(q0, U)
        u = U.ravel()
        Hm, g = self.H0.copy(), self.H0 @ u
        rows, rhs = [], []
        for k in range(H):
            self._fk(Q[k])
            e, J = self._task(p, z)
            M = J @ self.A[k]
            Hm += w[k] * M.T @ M
            g += w[k] * M.T @ e
            for clear, nJ in self._clearance_rows():
                # clearance after the step stays >= SAFE, or at least doesn't drop if already inside
                rows.append(nJ @ self.A[k])
                rhs.append(min(SAFE, clear) - clear)
        # variables are x = du; bounds on u, trust region, and joint limits
        lo = np.maximum(-np.tile(self.u_max, H) - u, -TRUST)
        hi = np.minimum(np.tile(self.u_max, H) - u, TRUST)
        Qv = Q.ravel()
        C = [np.eye(n), -np.eye(n), self.limit_rows, -self.limit_rows]
        b = [lo, -hi, np.tile(self.lo, H) - Qv, Qv - np.tile(self.hi, H)]
        if rows:
            C.append(np.array(rows))
            b.append(np.array(rhs))
        try:
            x = quadprog.solve_qp(Hm + 1e-8 * np.eye(n), -g, np.vstack(C).T, np.concatenate(b))[0]
        except ValueError:
            return None
        return U + x.reshape(H, 7)

    def cost(self, q0, U, p, z, w):
        Q = self.rollout(q0, U)
        total = 0.0
        for k in range(H):
            self._fk(Q[k])
            e, _ = self._task(p, z)
            total += w[k] * e @ e
            if self.arm.clearance(Q[k]) < 0.01:
                total += 100.0
        return total

    def nominals(self, q0, U_prev):
        out = [np.vstack([U_prev[1:], np.zeros(7)])]
        for side in (-1.0, 1.0):
            tuck = Q_TUCK.copy()
            tuck[0] = np.arctan2(*PILLAR_XY[::-1]) + side * 0.6
            Uk = np.clip(np.tile((tuck - q0) / (DT * H / 2), (H, 1)), -self.u_max, self.u_max)
            Uk[H // 2 :] = 0
            out.append(Uk)
        return out

    def solve(self, q0, U_prev, p, z, t_left):
        w = self._weights(t_left)
        best, best_cost = None, np.inf
        for U in self.nominals(q0, U_prev):
            for _ in range(SQP_ITERS):
                new = self._qp(q0, U, p, z, w)
                if new is None:
                    break
                U = new
            c = self.cost(q0, U, p, z, w)
            if c < best_cost:
                best, best_cost = U, c
        return best


def make_episode(model, predictor, rng, noise, blind):
    from stage1 import Episode

    class Ep(Episode):
        def __init__(self):
            super().__init__(model, predictor, rng, noise, blind)
            self.ik = PillarDiffIK(model)   # used outside the catch approach, still pillar-safe
            self.planner = ClearPlanner()
            self.checker = ArmChecker(model)
            self.mpc = MPC(model)

        def reset(self, p0, v0, aero):
            super().reset(p0, v0, aero)
            self.min_clearance = np.inf
            self.U = np.zeros((H, 7))
            self.tick = 0
            self.solve_ms = []

        def command(self, p_des, z_des):
            dt, t = 1.0 / CTRL_HZ, self.d.time
            self.min_clearance = min(self.min_clearance, self.checker.clearance(self.d.qpos[:7]))
            t_c = self.planner.t_catch
            if t_c is None or t >= t_c - HANDOFF:
                self.d.ctrl[:] = self.ik.step(p_des, z_des, dt)
                return
            if self.tick % SOLVE_TICKS == 0:
                tic = time.perf_counter()
                U = self.mpc.solve(self.ik.q.copy(), self.U, p_des, z_des, t_c - t)
                self.solve_ms.append(1000 * (time.perf_counter() - tic))
                self.U = U if U is not None else np.vstack([self.U[1:], np.zeros(7)])
            self.tick += 1
            lo, hi = self.m.jnt_range[:7].T
            q = np.clip(self.ik.q + dt * self.U[0], lo, hi)
            if self.checker.clearance(q) > 0.01 or self.checker.clearance(q) > self.checker.clearance(self.ik.q):
                self.ik.reset(q)
            self.d.ctrl[:] = self.ik.q

    return Ep()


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
    ep = make_episode(model, PREDICTORS[args.predictor](), np.random.default_rng(args.seed + 1), args.noise, args.blind)
    caught, hits, ms = [], [], []
    for k in range(args.trials):
        aero = Aero.sample(rng, args.spin)
        ep.reset(*sample_clear_throw(rng, aero), aero)
        caught.append(ep.run(frames=frames, renderer=renderer))
        hits.append(ep.min_clearance < 0)
        ms += ep.solve_ms
        if args.verbose:
            print(f"  trial {k:3d}: {'CATCH' if caught[-1] else 'drop '}  clearance={ep.min_clearance * 100:5.1f} cm  "
                  f"solves={len(ep.solve_ms)}", flush=True)
    caught, hits = np.array(caught), np.array(hits)
    print(f"MPC: caught {caught.sum()}/{len(caught)}, arm hit the pillar on {hits.sum()}, "
          f"clean catches (no hit) {(caught & ~hits).sum()}/{len(caught)} = {(caught & ~hits).mean():.0%}")
    if ms:
        print(f"  solves {len(ms)}, time median {np.median(ms):.0f} ms, max {np.max(ms):.0f} ms")
    if args.video:
        import imageio.v3 as iio
        iio.imwrite(args.video, np.stack(frames["img"]), fps=30)
        print("wrote", args.video)


if __name__ == "__main__":
    main()
