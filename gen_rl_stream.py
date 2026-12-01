"""Endless supply of new rooms and throws for RL, in gen_rl_table.py's format.

Writes shard_000.npz, shard_001.npz, ... into --dir and then starts over, replacing the oldest. Every shard has
new rooms, so a training run that keeps reading them never works from a fixed set of throws.

  python gen_rl_stream.py --cloud --dir /tmp/throws
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from catcher.trajectory.generate_main_rooms import wall_inputs
from gen_rl_table import M, STEPS, STRIDE, UPDATES, build_room, predict
from learned_predictor import load_trajectory_model

ORACLE_IDX = np.minimum(np.array([[9 + 5 * j + STRIDE * (m + 1) for m in range(M)] for j in range(UPDATES)]), STEPS - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rooms", type=int, default=100, help="per shard")
    ap.add_argument("--per-room", type=int, default=4)
    ap.add_argument("--slots", type=int, default=16, help="files before the oldest is replaced")
    ap.add_argument("--shards", type=int, default=0, help="stop after this many; 0 runs until killed")
    ap.add_argument("--seed", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-rate", type=float, default=0, help="throws/s after the first --slots shards; 0 is no limit")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--uncertain-only", action="store_true", help="keep throws that hit a board or the pillar")
    args = ap.parse_args()
    assert args.oracle + args.cloud + bool(args.checkpoint) == 1
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = Pool(args.workers)    # before anything touches the GPU
    if args.checkpoint:
        model = load_trajectory_model(args.checkpoint).to(args.device)
    start, total, s = time.time(), 0, 0
    while not args.shards or s < args.shards:
        tic = time.time()
        jobs = [(s * args.rooms + r, args.seed, args.per_room, args.cloud) for r in range(args.rooms)]
        rooms = list(pool.imap(build_room, jobs))
        if args.uncertain_only:
            def uncertain(i, room, throws, pred):
                keep = [n for n, t in enumerate(throws) if t[3] or t[4]]
                return i, room, [throws[n] for n in keep], None if pred is None else pred[keep]
            rooms = [uncertain(*x) for x in rooms]
        rooms = [x for x in rooms if x[2]]
        fine = np.stack([t[0] for x in rooms for t in x[2]])
        obs = np.stack([t[1] for x in rooms for t in x[2]])
        extra = {}
        if args.oracle:
            pred = fine[:, ORACLE_IDX]
        elif args.cloud:
            pred = np.concatenate([x[3] for x in rooms])
        else:
            walls = []
            with torch.no_grad():
                for i, room, throws, _ in rooms:
                    p, c = wall_inputs(room, model.cfg, np.random.default_rng([7, i]))
                    if model.no_walls:
                        p, c = torch.zeros_like(p), torch.zeros_like(c)
                    walls.append(model.encode_walls(p[None].to(args.device), c[None].to(args.device))
                                 .expand(len(throws), -1, -1))
            pred, std = (x.cpu().numpy() for x in predict(
                model, torch.cat(walls), torch.tensor(obs, dtype=torch.float32, device=args.device), args.device,
                with_std=True))
            extra["pred_std"] = std.astype(np.float32)
        f32 = lambda x: np.asarray(x, np.float32)
        tmp = out / "partial.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, upd_t=f32(0.01 * (9 + 5 * np.arange(UPDATES))), pos=f32(fine[:, ::2]), obs=f32(obs[:, ::2]),
                     pred=f32(pred), serial=np.int64(s), **extra)
        os.replace(tmp, out / f"shard_{s % args.slots:03d}.npz")
        s, total = s + 1, total + len(fine)
        if args.max_rate and s > args.slots:    # leave the GPU to the training run
            time.sleep(max(0.0, len(fine) / args.max_rate - (time.time() - tic)))
        if s <= 3 or s % 20 == 0:
            print(f"[stream] {s} shards, {total} throws, {total / (time.time() - start):.0f} throws/s", flush=True)


if __name__ == "__main__":
    main()
