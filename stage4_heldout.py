"""Classical controllers on the RL held-out throws (gen_rl_table.py --seed 777 --rooms 300 --per-room 12).

Scored two ways: the RL task's rule (the true ball path crosses the cup mouth within 5.5 cm of its centre,
coming in within 45 deg of the cup axis), so the numbers compare with the RL policies, and MuJoCo's own catch.

  .venv/bin/python stage4_heldout.py --controller qp --predictors oracle,cloud,learned --rooms 300
"""
import argparse
from functools import partial
from multiprocessing import Pool

import numpy as np

from catcher.ball_sim import simulate
from gen_rl_table import NOISE as TABLE_NOISE, STEPS, build_room
from scene import load_model
from stage1 import Aero
from stage1_qp import QPEpisode
from stage1_rrt import RRTEpisode
from stage2 import HORIZON
from stage4 import NOISE, bounce_episode, make_predictor

CATCH_RADIUS, CATCH_COS = 0.055, 0.7


def rl_rule(ts, mouth, R, traj):
    """Did the true ball cross the cup mouth plane downward, inside the radius, coming in along the axis?"""
    ball = traj.sample(ts)[0]
    rel = np.einsum("tji,tj->ti", R, ball - mouth)
    for k in range(1, len(ts)):
        a, b = rel[k - 1], rel[k]
        if a[2] > 0 >= b[2]:
            f = a[2] / max(a[2] - b[2], 1e-6)
            m = b - a
            if np.linalg.norm(a[:2] + f * m[:2]) < CATCH_RADIUS and -m[2] / max(np.linalg.norm(m), 1e-9) > CATCH_COS:
                return True
    return False


def run_room(i, args):
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng([777, i])     # rebuild the throws' launch states, as build_room drew them
    from catcher.trajectory.generate_main_rooms import sample_catchable, sample_setup
    room2, xy = sample_setup(4, rng, "fixed")
    model = load_model(pillar=True)
    for g in range(model.ngeom):
        if model.geom(g).name == "floor":
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
    rows = []
    for n in range(12):
        th = sample_catchable(room2, xy, 1 if rng.random() < 0.15 else 4, rng, board_bias=0.5)
        if th is None or th.times[th.catch_index] < 0.5:
            continue
        rng.normal(0, TABLE_NOISE, (STEPS, 3))     # keep rng in step with build_room's noise draw
        traj = simulate(room2, th.p0, th.v0, t_end=HORIZON + 1.0)
        board = any(room2.panels[b.panel_index].name.startswith("board") for b in th.traj.bounces
                    if b.t <= th.times[th.catch_index])
        out = {}
        for name in args.predictors.split(","):
            k = 1000 * i + n
            pred = make_predictor(name, room2, traj, args.checkpoint, k)
            erng = np.random.default_rng(k)
            if args.controller == "qp":
                ep = QPEpisode(model, pred, erng, NOISE, 0.0)
            else:
                ep = RRTEpisode(model, pred, erng, NOISE, 0.0, use_rrt=True)
            ep = bounce_episode(ep)
            ep.reset(th.p0, th.v0, Aero())
            ep.set_throw(room2, traj)
            log, post = [], ep.post_step

            def ps(ep=ep, post=post, log=log):
                post()
                d = ep.d
                log.append((d.time, d.site_xpos[ep.mouth].copy(), d.site_xmat[ep.mouth].reshape(3, 3).copy()))

            ep.post_step = ps
            mj = bool(ep.run(duration=HORIZON + 0.5))
            ts = np.array([x[0] for x in log])
            rule = rl_rule(ts, np.array([x[1] for x in log]), np.array([x[2] for x in log]), traj)
            out[name] = (rule, mj, ep.min_clearance < 0)
        rows.append((board, out, th.p0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["qp", "rrt"], default="qp")
    ap.add_argument("--predictors", default="oracle,cloud,learned")
    ap.add_argument("--checkpoint", default="outputs/trajectory/s4obj_A/model.pt")
    ap.add_argument("--rooms", type=int, default=300)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out")
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        rows, names = [], args.predictors.split(",")
        for done, r in enumerate(pool.imap_unordered(partial(run_room, args=args),
                                                     range(args.first, args.first + args.rooms)), 1):
            rows += r
            if done % 10 == 0 and rows:
                rate = "  ".join(f"{nm} {np.mean([x[1][nm][0] for x in rows]):.3f}" for nm in names)
                print(f"[{done}/{args.rooms} rooms, {len(rows)} throws] RL rule: {rate}", flush=True)
    print(f"{args.controller}, {len(rows)} throws")
    for name in args.predictors.split(","):
        r, m, h = (np.array([x[1][name][j] for x in rows]) for j in range(3))
        print(f"{name:>8}: RL rule {r.mean():.3f}, MuJoCo catch {m.mean():.3f}, arm hit pillar {h.mean():.4f}")
    if args.out:
        np.save(args.out, np.array([(x[0],) + tuple(v for nm in args.predictors.split(",") for v in x[1][nm])
                                    for x in rows]))


if __name__ == "__main__":
    main()
