"""Stage 4 rooms plus the pillar: catch with a pillar-safe controller. No drag or spin.

  .venv/bin/python stage4.py --kind board --controller qp --predictors oracle,cloud,learned,ballistic --trials 60
"""
import argparse
from functools import partial
from multiprocessing import Pool

import numpy as np

from catcher.ball_sim import simulate
from catcher.trajectory.cloud_predictor import CloudPredictor
from catcher.trajectory.generate_main_rooms import sample_catchable, sample_setup, sample_weighted_cloud
from scene import load_model
from stage1 import Aero, BallisticPredictor
from stage1_mpc import make_episode
from stage1_qp import QPEpisode
from stage2 import BounceEpisode, HORIZON, OraclePredictor, surfaces_hit

NOISE = 0.005


def sample_case(seed, k, kind):
    """Room, pillar and throw number k. Skips throws that arrive before the arm could react."""
    rng = np.random.default_rng([seed, k])
    while True:
        room, xy = sample_setup(4, rng, "fixed")
        th = sample_catchable(room, xy, 1 if kind == "direct" else 4, rng, require_board=kind == "board")
        if th is not None and 0.6 < th.times[th.catch_index]:
            return room, th, simulate(room, th.p0, th.v0, t_end=HORIZON + 1.0)


def make_predictor(name, room, traj, checkpoint, k):
    if name == "oracle":
        return OraclePredictor(traj)
    if name == "ballistic":
        return BallisticPredictor()
    if name == "cloud":
        return CloudPredictor(*sample_weighted_cloud(room, 4096, np.random.default_rng([7, k])))
    from learned_predictor import LearnedPredictor, load_trajectory_model
    return LearnedPredictor(room=room, model=load_trajectory_model(checkpoint))


def bounce_episode(ep):
    """Give a pillar-safe episode the bouncing ball of stage 2."""
    cls = type(ep)

    class PillarBounceEpisode(BounceEpisode, cls):
        # BounceEpisode.control ends in super().control(), which resolves to cls through the MRO.
        pass

    ep.__class__ = PillarBounceEpisode
    return ep


def run_case(k, args):
    import torch
    torch.set_num_threads(1)
    room, th, traj = sample_case(args.seed, k, args.kind)
    model = load_model(pillar=True)
    for g in range(model.ngeom):    # the bounce simulator handles the floor
        if model.geom(g).name == "floor":
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
    out = {}
    for name in args.predictors.split(","):
        pred, rng = make_predictor(name, room, traj, args.checkpoint, k), np.random.default_rng(k)
        make = QPEpisode if args.controller == "qp" else make_episode
        ep = bounce_episode(make(model, pred, rng, NOISE, 0.0))
        ep.reset(th.p0, th.v0, Aero())
        ep.set_throw(room, traj)
        caught = bool(ep.run(duration=HORIZON + 0.5))
        tc = ep.planner.t_catch
        err = np.linalg.norm(ep.log[-1][2] - traj.sample(np.array([tc]))[0][0]) if tc is not None else np.nan
        out[name] = (caught, ep.min_clearance < 0, err)
    return out, surfaces_hit(room, th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictors", default="oracle,cloud,learned,ballistic")
    ap.add_argument("--checkpoint", default="outputs/trajectory/s4obj_A/model.pt")
    ap.add_argument("--kind", choices=["board", "direct", "any"], default="any")
    ap.add_argument("--controller", choices=["qp", "mpc"], default="qp")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=300)
    args = ap.parse_args()
    with Pool(8) as pool:
        rows = pool.map(partial(run_case, args=args), range(args.trials), chunksize=1)
    print(f"{args.kind} throws, {args.controller}")
    for name in args.predictors.split(","):
        c, h, e = (np.array([r[0][name][i] for r in rows], float) for i in range(3))
        print(f"{name:>10}: clean catches {int((c * (1 - h)).sum())}/{len(c)}, caught {int(c.sum())}, "
              f"arm hit pillar {int(h.sum())}, planned {int(np.isfinite(e).sum())}, "
              f"median final target error {100 * np.nanmedian(e):.1f} cm", flush=True)


if __name__ == "__main__":
    main()
