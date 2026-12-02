"""Generate a dataset of long clips: throws followed through many bounces until the ball stops.

    python scripts/generate_long_clips.py [--out data/long_e05] [--restitution 0.5] [--seed 1]

One fixed elasticity, the same random rooms and objects as the single-bounce data.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.generate_data import LONG_SPLITS, generate_long_clips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/long_e05")
    ap.add_argument("--restitution", type=float, default=0.5)
    ap.add_argument("--points", type=int, default=8192, help="points per room cloud")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-scenes", type=int, default=LONG_SPLITS["train"][0])
    ap.add_argument("--test-scenes", type=int, default=LONG_SPLITS["test_rooms"][0])
    ap.add_argument("--throws", type=int, default=LONG_SPLITS["train"][1], help="training clips per scene")
    ap.add_argument("--seconds", type=float, default=4.0, help="longest clip; a ball at elasticity 0.5 stops within about 3.5 s")
    ap.add_argument("--min-bounces", type=int, default=5)
    args = ap.parse_args()
    start = time.time()
    cfg = replace(TrajectoryConfig(), n_points=args.points)
    splits = {**LONG_SPLITS, "train": (args.train_scenes, args.throws),
              "val_throws": (args.train_scenes, LONG_SPLITS["val_throws"][1]),
              "test_rooms": (args.test_scenes, LONG_SPLITS["test_rooms"][1])}
    manifest = generate_long_clips(Path(args.out), cfg, args.restitution, args.seed, args.workers, splits,
                                   seconds=args.seconds, min_bounces=args.min_bounces)
    print(f"done in {time.time() - start:.0f} s")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
