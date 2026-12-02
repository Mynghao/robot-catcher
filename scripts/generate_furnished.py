"""Generate the furnished-room dataset: realistic objects whose bounce depends on their material.

    python scripts/generate_furnished.py --out data/furnished_small --train-scenes 200 --test-scenes 20 --workers 8
    python scripts/generate_furnished.py --out data/furnished --shards 0:8 --workers 4     # some shards only
    python scripts/generate_furnished.py --out data/furnished --pack                         # join them
    python scripts/generate_furnished.py --out data/furnished_hard --plan hard --seed 1 --shard-size 100

--plan hard makes test sets only, of scenes outside what training covers: oversized rooms, tiny
rooms, heavy clutter and things stacked on furniture (--test-scenes of each, 20 clips a scene).
--plan blocked, with --library, makes one test set of second-version rooms with things standing
inside the arm's reach (test_blocked), for testing how the arm plans around them; --plan
blocked_train makes --train-scenes more of them with --clips throws each (train_blocked): use
another --seed, so they are not the test's rooms.

With no --shards or --pack it makes every shard and then packs. The default is 100,000 training
scenes with 40 clips each; see cluster/generate_furnished.sbatch for making that in parallel.
"""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

# Every worker is one process on one core. Left to themselves, numpy's and torch's own threads
# fight the workers for those cores, and a shard takes ten times as long. Set before either is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.generate_furnished import generate_shard, make_blocked_plan, make_hard_plan, make_plan, make_plan_v2, pack


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/furnished")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-scenes", type=int, default=100_000)
    ap.add_argument("--clips", type=int, default=40, help="training clips per scene")
    ap.add_argument("--test-scenes", type=int, default=None, help="scenes in each test set (500, or 300 with --plan hard)")
    ap.add_argument("--plan", choices=["standard", "hard", "blocked", "blocked_train"], default="standard")
    ap.add_argument("--seconds", type=float, default=6.0, help="longest clip")
    ap.add_argument("--points", type=int, default=8192, help="points per room cloud")
    ap.add_argument("--n-patches", type=int, default=512)
    ap.add_argument("--shard-size", type=int, default=500, help="scenes per shard")
    ap.add_argument("--shards", default=None, help="first:last shard to make, last not included")
    ap.add_argument("--pack", action="store_true", help="only join the shards that are there")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--library", default=None,
                    help="make second-version rooms (catcher/trajectory/rooms.py) with objects from this prepared library "
                         "(scripts/build_object_library.py); clouds are then scanned at a set spacing")
    ap.add_argument("--contact-clips", type=int, default=40, help="with --library: short throws at objects per training scene")
    ap.add_argument("--patch-size", type=int, default=48, help="with --library: points per patch")
    args = ap.parse_args()

    start = time.time()
    out = Path(args.out)
    cfg = replace(TrajectoryConfig(), n_points=args.points, n_patches=args.n_patches, patch_centers="density", use_normals=True)
    plan = make_hard_plan(args.test_scenes or 300) if args.plan == "hard" \
        else make_plan(args.train_scenes, args.clips, args.test_scenes or 500)
    world = None
    if args.library:
        world = {"library": args.library, "catalog_seed": 0}
        cfg = replace(cfg, patch_centers="spacing", patch_size=args.patch_size)
        plan = make_blocked_plan(args.test_scenes or 500) if args.plan == "blocked" else make_blocked_plan(
            args.train_scenes, args.clips, "train_blocked") if args.plan == "blocked_train" else make_plan_v2(
            args.train_scenes, args.clips, args.contact_clips, args.test_scenes or 500, val_scenes=min(2000, args.train_scenes))
    count = -(-sum(g.scenes for g in plan) // args.shard_size)
    if not args.pack:
        first, last = (int(x) for x in args.shards.split(":")) if args.shards else (0, count)
        for shard in range(first, min(last, count)):
            generate_shard(out, plan, shard, args.shard_size, cfg, args.seed, args.seconds, args.workers,
                           log=lambda text: print(f"{text}  ({time.time() - start:.0f} s)", flush=True), world=world)
    if args.pack or not args.shards:
        manifest = pack(out, plan, args.shard_size, cfg, args.seed, args.seconds, log=lambda text: print(text, flush=True), world=world)
        print(json.dumps(manifest, indent=1))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
