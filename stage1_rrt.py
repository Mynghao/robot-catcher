"""Stage 1 with a pillar: catch the ball while routing the whole arm around an obstacle.

Pipeline, run at CTRL_HZ:
  predictor -> CatchPlanner (skips catch points at the pillar)
     and commits to the earliest one with a planned path that arrives in time:
  -> goal joint configuration (iterated DiffIK, collision checked)
  -> RRT-Connect in joint space, shortcut, timed against the joint speed limits
  -> DiffIK tracks the path: the cup follows FK(path) and the posture term follows the path itself,
     so the elbow stays on the planned route as well as the cup.

--no-rrt runs plain DiffIK straight at the target, as a baseline.

Usage:
  .venv/bin/python stage1_rrt.py --trials 30
  .venv/bin/python stage1_rrt.py --trials 30 --no-rrt
  .venv/bin/mjpython stage1_rrt.py --trials 5 --view
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from scene import BALL_RADIUS, CUP_RADIUS, PILLAR_HEIGHT, PILLAR_RADIUS, PILLAR_XY, load_model
from stage1 import (Aero, CTRL_HZ, CatchPlanner, DiffIK, Episode, PREDICTORS, QD_MAX, Q_HOME,
                    rollout, sample_throw)

LINK_RADIUS = 0.08       # capsule radius around the arm's link-origin chain, m
CUP_COLLISION_RADIUS = CUP_RADIUS + 0.01
PLAN_MARGIN = 0.04       # clearance the planner keeps on top of the capsules, m
SPEED_FRACTION = 0.9     # path timing uses this fraction of the joint speed limits
REPLAN_PERIOD = 0.05     # s
GOAL_TOL = 0.04          # replan when the target moves this far from the planned goal, m
AXIS_TOL = 0.15          # same for the cup axis, rad
SAMPLE_PAD = 0.7         # RRT samples this far outside the start-goal joint box, rad
RRT_TRIES = 4            # keep the fastest of this many RRT paths
ARRIVE_EARLY = 0.05      # a path must end this long before the catch, s
GOAL_POS_TOL = 0.04      # goal IK accuracy: the cup is wider than this, and tracking keeps correcting, m
GOAL_AXIS_COS = 0.98     # cos of the allowed goal cup-axis error
COMMIT_LATE = 0.15       # commit to a path up to this late, s...
COMMIT_DEADLINE = 0.3    # ...or to the least-late path once the catch is this close, s
LOOKAHEAD = 0.08         # DiffIK lags its setpoint by about 1/kp, so aim this far ahead on the path, s


def _seg_dist(a, b, c):
    """Distance from point c to each 2D segment a[i]-b[i]."""
    d = b - a
    s = np.clip(np.sum((c - a) * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-12), 0, 1)
    return np.linalg.norm(a + s[:, None] * d - c, axis=1)


class ArmChecker:
    """Clearance between capsules along the arm and the pillar.

    The links have no collision geoms, so the arm is modeled as capsules along the chain of link
    origins. The pillar is taller than the arm's reach, so the test is 2D, in the floor plane.
    """

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.bodies = [model.body(f"link{i}").id for i in range(2, 8)] + [model.body("cup").id]
        self.mouth = model.site("cup_mouth").id
        self.radii = np.array([LINK_RADIUS] * 5 + [CUP_COLLISION_RADIUS] * 2)

    def clearance(self, q):
        self.d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, self.d)
        pts = np.vstack([self.d.xpos[self.bodies], self.d.site_xpos[self.mouth]])[:, :2]
        return np.min(_seg_dist(pts[:-1], pts[1:], PILLAR_XY) - self.radii) - PILLAR_RADIUS

    def free(self, q):
        return self.clearance(q) > PLAN_MARGIN

    def edge_free(self, a, b, res=0.06):
        n = int(np.max(np.abs(b - a)) / res) + 1
        return all(self.free(a + (b - a) * i / n) for i in range(1, n + 1))


def _steer(a, b, step):
    d = b - a
    n = np.linalg.norm(d)
    return b.copy() if n <= step else a + d * (step / n)


def rrt_connect(start, goal, checker, lo, hi, rng, step=0.35, max_iter=400, smooth=100):
    """Joint-space RRT-Connect; returns a shortcut list of configurations, or None."""
    if checker.edge_free(start, goal):
        return [start, goal]
    # Sample near the start-goal box: uniform over all of joint space gives multi-second detours.
    lo = np.maximum(lo, np.minimum(start, goal) - SAMPLE_PAD)
    hi = np.minimum(hi, np.maximum(start, goal) + SAMPLE_PAD)
    trees = [([start], [-1]), ([goal], [-1])]

    def nearest(tree, q):
        return int(np.argmin(np.linalg.norm(np.array(tree[0]) - q, axis=1)))

    def extend(tree, q):
        i = nearest(tree, q)
        new = _steer(tree[0][i], q, step)
        if not checker.edge_free(tree[0][i], new):
            return None
        tree[0].append(new)
        tree[1].append(i)
        return new

    def branch(tree, i):
        out = []
        while i >= 0:
            out.append(tree[0][i])
            i = tree[1][i]
        return out

    for it in range(max_iter):
        a, b = trees[it % 2], trees[(it + 1) % 2]
        new = extend(a, rng.uniform(lo, hi))
        if new is None:
            continue
        while True:  # greedy connect
            reached = extend(b, new)
            if reached is None:
                break
            if np.allclose(reached, new):
                from_start, from_goal = (a, b) if it % 2 == 0 else (b, a)
                path = (branch(from_start, len(from_start[0]) - 1)[::-1]
                        + branch(from_goal, len(from_goal[0]) - 1)[1:])
                return shortcut(path, checker, rng, smooth)
    return None


def shortcut(path, checker, rng, tries):
    for _ in range(tries):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and checker.edge_free(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    return path


class TimedPath:
    """Piecewise-linear joint path, timed so no joint exceeds SPEED_FRACTION of its limit."""

    def __init__(self, path, t0):
        self.q = np.array(path)
        seg = np.max(np.abs(np.diff(self.q, axis=0)) / (SPEED_FRACTION * QD_MAX), axis=1)
        self.t = t0 + np.concatenate([[0.0], np.cumsum(seg)])

    @property
    def end(self):
        return self.t[-1]

    def at(self, t):
        return np.array([np.interp(t, self.t, self.q[:, i]) for i in range(7)])


class PillarPlanner(CatchPlanner):
    """Commits to the earliest catch point that a planned, collision-free path reaches in time.

    Unlike CatchPlanner's straight-line estimate, `try_plan(t_now, t, p, v)` really plans the motion,
    so a point behind the pillar is skipped when the way around it takes too long.
    """

    try_plan = None
    on_search_failed = None
    n_candidates = 5

    def reset(self):
        super().reset()
        self.next_search = 0.0

    def _feasible(self, t_now, ts, pos, vel, cup_pos, cup_z):
        clear = np.linalg.norm(pos[:, :2] - PILLAR_XY, axis=1) > PILLAR_RADIUS + CUP_COLLISION_RADIUS + PLAN_MARGIN
        return super()._feasible(t_now, ts, pos, vel, cup_pos, cup_z) & clear

    def plan(self, t_now, predictor, cup_pos, cup_z):
        if self.t_catch is not None and self.t_catch > t_now:
            p, v = predictor.predict(self.t_catch)
            return p[0], v[0]
        if t_now < self.next_search:
            return None
        self.next_search = t_now + REPLAN_PERIOD
        ts = t_now + np.arange(0.05, self.horizon, self.dt)
        pos, vel = predictor.predict(ts)
        ok = np.flatnonzero(self._feasible(t_now, ts, pos, vel, cup_pos, cup_z))
        stride = max(1, len(ok) // self.n_candidates)
        for k in ok[::stride]:
            if self.try_plan(t_now, ts[k], pos[k], vel[k]):
                self.t_catch = ts[k]
                return pos[k], vel[k]
        target = self.on_search_failed(t_now)
        return target


class RRTEpisode(Episode):
    def __init__(self, model, predictor, rng, noise_std, blind_radius, use_rrt):
        super().__init__(model, predictor, rng, noise_std, blind_radius)
        self.use_rrt = use_rrt
        self.planner = PillarPlanner() if use_rrt else self.planner
        self.planner.try_plan = self.try_plan
        self.planner.on_search_failed = self.start_early
        self.checker = ArmChecker(model)
        self.goal_ik = DiffIK(model)
        self.lo, self.hi = model.jnt_range[:7].T

    def reset(self, p0, v0, aero):
        super().reset(p0, v0, aero)
        self.path = None
        self.goal = None             # (p, z) the current path was planned for
        self.q_goal = Q_HOME.copy()
        self.next_plan = 0.0
        self.least_late = None       # (lateness, path, q_goal, p, z, (t_catch, v)) from this search
        self.candidate = None        # (t_catch, v) while try_plan runs
        self.plan_ms = []
        self.plan_fails = 0
        self.min_clearance = np.inf

    def solve_goal(self, p, z):
        """Collision-free configuration reaching (p, z), by iterating DiffIK from a few seeds."""
        seeds = [self.ik.q, self.q_goal, Q_HOME] + [self.rng.uniform(self.lo, self.hi) * 0.6 for _ in range(2)]
        for seed in seeds:
            self.goal_ik.reset(seed)
            for _ in range(60):
                q = self.goal_ik.step(p, z, 0.02, q_ref=seed)
            pos, axis = self.goal_ik.fk()
            if np.linalg.norm(pos - p) < GOAL_POS_TOL and axis @ z > GOAL_AXIS_COS and self.checker.free(q):
                return q.copy()
        return None

    def plan_to(self, t, p, z, deadline):
        """Install the fastest of a few RRT paths to (p, z) if one arrives by the deadline."""
        tic = time.perf_counter()
        q_goal, best = self.solve_goal(p, z), None
        for _ in range(RRT_TRIES if q_goal is not None else 0):
            path = rrt_connect(self.ik.q.copy(), q_goal, self.checker, self.lo, self.hi, self.rng)
            if path is None:
                continue
            timed = TimedPath(path, t)
            if best is None or timed.end < best.end:
                best = timed
            if len(path) == 2:
                break                # straight line: can't do better
        self.plan_ms.append(1000 * (time.perf_counter() - tic))
        if best is None or best.end > deadline:
            self.plan_fails += 1
            late = None if best is None else best.end - deadline
            if self.candidate is not None and best is not None and (
                    self.least_late is None or late < self.least_late[0]):
                self.least_late = (late, best, q_goal, p.copy(), z.copy(), self.candidate)
            return False
        self.least_late = None
        self.path, self.goal, self.q_goal = best, (p.copy(), z.copy()), q_goal
        return True

    def try_plan(self, t, t_catch, p, v):
        self.candidate = (t_catch, v)
        ok = self.plan_to(t, p, -v / np.linalg.norm(v), t_catch - ARRIVE_EARLY)
        self.candidate = None
        return ok

    def start_early(self, t):
        """No path arrives in time: start along the least-late one, and commit to it if it is close
        enough or time is nearly up. Returns the catch target if committed."""
        if self.least_late is None:
            return None
        late, self.path, self.q_goal, p, z, (t_c, v) = self.least_late
        self.least_late = None
        if late > COMMIT_LATE and t_c - t > COMMIT_DEADLINE:
            return None
        self.goal, self.planner.t_catch = (p, z), t_c
        return p, v

    def track_path(self, t, dt):
        q_ref = self.path.at(t + LOOKAHEAD)
        p_set, z_set = self.ik.fk(q_ref)
        return self.ik.step(p_set, z_set, dt, q_ref=q_ref)

    def safe(self, q, q_prev):
        """Never command a move further into the planning margin."""
        if not self.checker.free(q) and self.checker.clearance(q) < self.checker.clearance(q_prev):
            self.ik.reset(q_prev)
            return q_prev
        return q

    def command(self, p_des, z_des):
        dt, t = 1.0 / CTRL_HZ, self.d.time
        self.min_clearance = min(self.min_clearance, self.checker.clearance(self.d.qpos[:7]))
        if not self.use_rrt:
            self.d.ctrl[:] = self.ik.step(p_des, z_des, dt)
            return
        t_c = self.planner.t_catch
        if t_c is None:
            q_prev = self.ik.q.copy()      # no reachable catch yet: keep moving on the early path
            self.d.ctrl[:] = self.safe(self.track_path(t, dt), q_prev) if self.path is not None else q_prev
            return
        moved = (np.linalg.norm(p_des - self.goal[0]) > GOAL_TOL
                 or np.arccos(np.clip(z_des @ self.goal[1], -1, 1)) > AXIS_TOL)
        if moved and t < t_c and t >= self.next_plan:
            self.next_plan = t + REPLAN_PERIOD
            self.plan_to(t, p_des, z_des, t_c - ARRIVE_EARLY)   # on failure, keep the current path
        q_prev = self.ik.q.copy()
        if t < self.path.end:
            q = self.track_path(t, dt)
        else:
            q = self.ik.step(p_des, z_des, dt, q_ref=self.q_goal)
        self.d.ctrl[:] = self.safe(q, q_prev)


def sample_clear_throw(rng, aero):
    """A throw the pillar doesn't block: resample until the ball's path stays clear of it."""
    while True:
        p0, v0 = sample_throw(rng, aero)
        P, _ = rollout(p0, v0, aero, 0.01, 150)
        d = np.linalg.norm(P[:, :2] - PILLAR_XY, axis=1)
        if np.min(d[P[:, 2] < PILLAR_HEIGHT + BALL_RADIUS]) > PILLAR_RADIUS + BALL_RADIUS + 0.1:
            return p0, v0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--predictor", choices=list(PREDICTORS), default="drag")
    ap.add_argument("--no-rrt", action="store_true", help="baseline: plain DiffIK, no planning")
    ap.add_argument("--spin", type=float, default=150.0)
    ap.add_argument("--blind", type=float, default=2.5)
    ap.add_argument("--vacuum", action="store_true")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--view", action="store_true", help="interactive viewer (run with mjpython on macOS)")
    ap.add_argument("--video", type=str, default=None, help="write an mp4 of the episodes")
    args = ap.parse_args()

    model = load_model(pillar=True)
    viewer = renderer = frames = None
    if args.view:
        viewer = mujoco.viewer.launch_passive(model, mujoco.MjData(model))
    if args.video:
        renderer = mujoco.Renderer(model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.6, 0, 0.6]
        cam.distance, cam.azimuth, cam.elevation = 3.5, -125, -15
        frames = {"cam": cam, "img": []}

    rng = np.random.default_rng(args.seed)
    ep = RRTEpisode(model, PREDICTORS[args.predictor](), np.random.default_rng(args.seed + 1),
                    args.noise, args.blind, not args.no_rrt)
    caught, hits, plan_ms = [], [], []
    for k in range(args.trials):
        aero = Aero.sample(rng, args.spin) if not args.vacuum else Aero()
        ep.reset(*sample_clear_throw(rng, aero), aero)
        ok = ep.run(viewer=viewer, frames=frames, renderer=renderer)
        caught.append(ok)
        hits.append(ep.min_clearance < 0)
        plan_ms += ep.plan_ms
        if args.verbose:
            print(f"  trial {k:3d}: {'CATCH' if ok else 'drop '}  clearance={ep.min_clearance * 100:5.1f} cm  "
                  f"plans={len(ep.plan_ms)} failed={ep.plan_fails}")
    label = "plain DiffIK" if args.no_rrt else "RRT + DiffIK"
    caught, hits = np.array(caught), np.array(hits)
    print(f"{label}: caught {caught.sum()}/{len(caught)}, arm hit the pillar on {hits.sum()}, "
          f"clean catches (no hit) {(caught & ~hits).sum()}/{len(caught)} = {(caught & ~hits).mean():.0%}")
    if plan_ms:
        print(f"  planning calls {len(plan_ms)}, time median {np.median(plan_ms):.0f} ms, "
              f"max {np.max(plan_ms):.0f} ms")
    if args.video:
        import imageio.v3 as iio
        iio.imwrite(args.video, np.stack(frames["img"]), fps=30)
        print("wrote", args.video)


if __name__ == "__main__":
    main()
