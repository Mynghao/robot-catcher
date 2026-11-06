"""Stage 1 with a pillar, no planner: DiffIK's QP itself keeps the arm off the pillar.

Each link capsule adds one linear constraint to the QP (a velocity damper):

    d_dot = n' J_c qd >= -GAIN * (d - SAFE_DIST)

where d is the capsule's clearance, n points from the pillar to its closest point on the capsule,
and J_c is that point's Jacobian. A link may approach the pillar only as fast as its remaining
clearance allows. qd = 0 always satisfies the constraints, so the QP stays feasible.
This is local: the arm slides around the pillar but can get stuck against it.

Usage:
  .venv/bin/python stage1_qp.py --trials 15 --verbose
  .venv/bin/python stage1_qp.py --trials 10 --video media/iiwa_pillar_qp.mp4
"""
import argparse

import mujoco
import numpy as np
import quadprog

from scene import PILLAR_RADIUS, PILLAR_XY, load_model
from stage1 import Aero, CatchPlanner, DiffIK, Episode, PREDICTORS
from stage1_rrt import CUP_COLLISION_RADIUS, PLAN_MARGIN, ArmChecker, sample_clear_throw

SAFE_DIST = 0.03    # clearance the constraint holds, m
INFLUENCE = 0.25    # links further than this add no constraint, m
GAIN = 10.0         # 1/s


class PillarDiffIK(DiffIK):
    def __init__(self, model):
        super().__init__(model)
        self.arm = ArmChecker(model)
        self.jac = np.zeros((3, model.nv))

    def pillar_rows(self):
        """Constraint rows A, b with A qd >= b, from the kinematics of the current step."""
        d, arm = self.d, self.arm
        pts = np.vstack([d.xpos[arm.bodies], d.site_xpos[arm.mouth]])
        A, b = [], []
        for i, body in enumerate(arm.bodies):
            seg = pts[i + 1] - pts[i]
            s = np.clip((PILLAR_XY - pts[i, :2]) @ seg[:2] / max(seg[:2] @ seg[:2], 1e-12), 0, 1)
            c = pts[i] + s * seg
            away = c[:2] - PILLAR_XY
            dist = np.linalg.norm(away)
            clearance = dist - PILLAR_RADIUS - arm.radii[i]
            if clearance > INFLUENCE:
                continue
            mujoco.mj_jac(self.m, d, self.jac, None, c, body)
            A.append((away / dist) @ self.jac[:2, : self.nq])
            b.append(min(0.0, -GAIN * (clearance - SAFE_DIST)))
        return A, b

    def solve_qp(self, H, g, lo, hi):
        A, b = self.pillar_rows()
        C = np.vstack([np.eye(self.nq), -np.eye(self.nq)] + ([np.array(A)] if A else []))
        rhs = np.concatenate([lo, -hi, b])
        try:
            return quadprog.solve_qp(H, -g, C.T, rhs)[0]
        except ValueError:
            return np.zeros(self.nq)   # numerically infeasible: stay put


class ClearPlanner(CatchPlanner):
    def _feasible(self, t_now, ts, pos, vel, cup_pos, cup_z):
        clear = np.linalg.norm(pos[:, :2] - PILLAR_XY, axis=1) > PILLAR_RADIUS + CUP_COLLISION_RADIUS + PLAN_MARGIN
        return super()._feasible(t_now, ts, pos, vel, cup_pos, cup_z) & clear


class QPEpisode(Episode):
    def __init__(self, model, predictor, rng, noise_std, blind_radius):
        super().__init__(model, predictor, rng, noise_std, blind_radius)
        self.ik = PillarDiffIK(model)
        self.planner = ClearPlanner()
        self.checker = ArmChecker(model)

    def reset(self, p0, v0, aero):
        super().reset(p0, v0, aero)
        self.min_clearance = np.inf

    def command(self, p_des, z_des):
        self.min_clearance = min(self.min_clearance, self.checker.clearance(self.d.qpos[:7]))
        super().command(p_des, z_des)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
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
    ep = QPEpisode(model, PREDICTORS[args.predictor](), np.random.default_rng(args.seed + 1), args.noise, args.blind)
    caught, hits = [], []
    for k in range(args.trials):
        aero = Aero.sample(rng, args.spin)
        ep.reset(*sample_clear_throw(rng, aero), aero)
        caught.append(ep.run(frames=frames, renderer=renderer))
        hits.append(ep.min_clearance < 0)
        if args.verbose:
            print(f"  trial {k:3d}: {'CATCH' if caught[-1] else 'drop '}  clearance={ep.min_clearance * 100:5.1f} cm")
    caught, hits = np.array(caught), np.array(hits)
    print(f"QP DiffIK: caught {caught.sum()}/{len(caught)}, arm hit the pillar on {hits.sum()}, "
          f"clean catches (no hit) {(caught & ~hits).sum()}/{len(caught)} = {(caught & ~hits).mean():.0%}")
    if args.video:
        import imageio.v3 as iio
        iio.imwrite(args.video, np.stack(frames["img"]), fps=30)
        print("wrote", args.video)


if __name__ == "__main__":
    main()
