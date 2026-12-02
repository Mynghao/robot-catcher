"""Generate a single-bounce dataset: one fixed elasticity, random rooms with varied objects.

    python scripts/generate_bounce_data.py [--out data/bounce_e05] [--restitution 0.5] [--seed 0]
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.generate_data import BOUNCE_SPLITS, generate_single_bounce


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bounce_e05")
    ap.add_argument("--restitution", type=float, default=0.5)
    ap.add_argument("--points", type=int, default=8192, help="points per room cloud")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-scenes", type=int, default=BOUNCE_SPLITS["train"][0],
                    help="training scenes; throws per scene and the other splits stay the same")
    args = ap.parse_args()
    start = time.time()
    cfg = replace(TrajectoryConfig(), n_points=args.points)
    splits = {**BOUNCE_SPLITS, "train": (args.train_scenes, BOUNCE_SPLITS["train"][1]),
              "val_throws": (args.train_scenes, BOUNCE_SPLITS["val_throws"][1])}
    manifest = generate_single_bounce(Path(args.out), cfg, args.restitution, args.seed, args.workers, splits)
    print(f"done in {time.time() - start:.0f} s")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
