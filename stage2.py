"""Stage 2: catch a ball after it bounces off a wall, board, floor or ceiling. No drag or spin.

Ball bounces follow catcher.ball_sim (point ball, per-surface restitution and friction). The "oracle"
predictor knows the true path, so its catch rate is the ceiling for the planner and the arm.

  .venv/bin/python stage2.py --predictors oracle,ballistic,learned --trials 30 \
      --checkpoint outputs/trajectory/bounce1/model.pt
"""
import argparse

import mujoco
import numpy as np

from catcher.ball_sim import simulate
from catcher.throws import sample_throw
from catcher.trajectory.generate_bounces import sample_bounce_room
from scene import SHOULDER, load_model
from stage1 import Aero, BallisticPredictor, Episode, MIN_CATCH_Z, REACH

HORIZON = 3.0


class OraclePredictor:
    def __init__(self, traj):
        self.traj, self.ready = traj, True

    def reset(self):
        pass

    def observe(self, t, p):
        pass

    def predict(self, t):
        return self.traj.sample(np.atleast_1d(t))


class BounceEpisode(Episode):
    """The ball follows the bounce simulator until it reaches the cup, then MuJoCo takes over."""

    def set_throw(self, room, traj):
        self.room, self.traj, self.released = room, traj, False

    def control(self):
        if np.linalg.norm(self.d.qpos[self.ball_q : self.ball_q + 3] - self.d.site_xpos[self.mouth]) < 0.25:
            self.released = True    # near the cup: free flight and contact from here on
        super().control()

    def draw_overlay(self, scn):
        for panel in self.room.panels:
            if panel.name in ("ceiling", "floor", "wall_x+") or scn.ngeom >= scn.maxgeom:
                continue
            board = panel.name.startswith("board")
            rgba = [0.8, 0.55, 0.25, 0.7] if board else [0.7, 0.8, 0.9, 0.12 if panel.name == "wall_y+" else 0.35]
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                np.array([*panel.half_extents, 0.005]), panel.center,
                                panel.rotation().flatten(), np.array(rgba, np.float32))
            scn.ngeom += 1
        super().draw_overlay(scn)

    def post_step(self):
        if not self.released:
            # Replaying the exact path removes integrator drift and gives the same bounces as the data.
            p, v = self.traj.sample(np.array([self.d.time]))
            self.d.qpos[self.ball_q : self.ball_q + 3] = p[0]
            self.d.qvel[self.ball_v : self.ball_v + 3] = v[0]


def catchable_before_bounce(traj):
    t = np.arange(0, traj.bounces[0].t, 0.01)
    p, _ = traj.sample(t)
    d = np.linalg.norm(p - SHOULDER, axis=1)
    return bool(((d > REACH[0]) & (d < REACH[1]) & (p[:, 2] > MIN_CATCH_Z)).any())


def surfaces_hit(room, th):
    """Names of the surfaces hit before the catch zone, in order."""
    return [room.panels[b.panel_index].name for b in th.traj.bounces if b.t <= th.times[th.catch_index]]


def sample_case(rng, require_board=False):
    """A new room and a throw that reaches the catch zone only after bouncing, in 0.6-2.5 s.

    require_board keeps only throws that hit the free-standing board on the way.
    """
    while True:
        room = sample_bounce_room(rng)
        if require_board and not any(p.name.startswith("board") for p in room.panels):
            continue
        try:
            th = sample_throw(room, rng, 1, 2, t_end=HORIZON, max_tries=300)
        except RuntimeError:
            continue
        if require_board and not any(n.startswith("board") for n in surfaces_hit(room, th)):
            continue
        if 0.6 < th.times[th.catch_index] < 2.5 and not catchable_before_bounce(th.traj):
            return room, th


def make_predictor(name, room, traj, checkpoint):
    if name == "oracle":
        return OraclePredictor(traj)
    if name == "ballistic":
        return BallisticPredictor()
    from learned_predictor import LearnedPredictor, load_trajectory_model
    return LearnedPredictor(room=room, model=load_trajectory_model(checkpoint))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictors", default="oracle,ballistic,learned")
    ap.add_argument("--checkpoint", default="outputs/trajectory/bounce1/model.pt")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--board", action="store_true", help="only throws that hit the free-standing board")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--video", default=None, help="write an mp4 of every trial, plus <name>_catches.mp4")
    args = ap.parse_args()
    model = load_model()
    renderer = None
    if args.video:
        import imageio.v3 as iio
        renderer = mujoco.Renderer(model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.9, 0, 0.8]
        model.vis.headlight.ambient[:] = 0.5
        model.vis.headlight.diffuse[:] = 0.6
        cam.distance, cam.azimuth, cam.elevation = 4.8, -125, -20
    for g in range(model.ngeom):    # the bounce simulator handles the floor
        if model.geom(g).name == "floor":
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
    rng = np.random.default_rng(args.seed)
    cases = [sample_case(rng, args.board) for _ in range(args.trials)]
    for name in args.predictors.split(","):
        ok, err, clips = [], [], []
        for k, (room, th) in enumerate(cases):
            ep = BounceEpisode(model, make_predictor(name, room, th.traj, args.checkpoint), np.random.default_rng(k))
            ep.reset(th.p0, th.v0, Aero())
            ep.set_throw(room, th.traj)
            frames = {"cam": cam, "img": []} if renderer else None
            caught = ep.run(duration=HORIZON + 0.5, frames=frames, renderer=renderer)
            if renderer:
                clips.append(np.stack(frames["img"]))
            tc = ep.planner.t_catch
            # A catch before any bounce would not count; sample_case rules those throws out.
            ok.append(caught)
            if tc is not None:
                err.append(np.linalg.norm(ep.log[-1][2] - th.traj.sample(np.array([tc]))[0][0]))
            if args.verbose:
                print(f"  [{name}] {k:3d} {'CATCH' if caught else 'drop '} hits={'>'.join(surfaces_hit(room, th))} t_catch={tc}", flush=True)
        if renderer:
            stem = args.video.removesuffix(".mp4") + f"_{name}"
            iio.imwrite(stem + ".mp4", np.concatenate(clips), fps=30)
            if any(ok):
                iio.imwrite(stem + "_catches.mp4", np.concatenate([c for c, o in zip(clips, ok) if o]), fps=30)
        print(f"{name:>9}: caught {sum(ok)}/{len(ok)}, planned a catch on {len(err)}, "
              f"median error at catch {100 * np.median(err) if err else float('nan'):.1f} cm", flush=True)


if __name__ == "__main__":
    main()
