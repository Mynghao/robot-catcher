"""Score a trained run on any dataset split, for example on scenes from a different dataset.

    python scripts/evaluate_trajectory.py --run bounce_e05_pos_beta_60k --data data/bounce_e05 --split test_rooms
"""

import argparse
import json
from pathlib import Path

import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import evaluate_split
from catcher.trajectory.model import TrajectoryModel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test_rooms")
    ap.add_argument("--windows", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path("outputs/trajectory") / args.run
    checkpoint = torch.load(run_dir / "model.pt", map_location=args.device, weights_only=True)
    cfg = TrajectoryConfig(**checkpoint["cfg"])
    model = TrajectoryModel(cfg).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    split = load_split(args.data, args.split, cfg, args.device)
    noise = checkpoint["config"]["noise"]
    scores = {"mixed_history": evaluate_split(model, split, noise, num_windows=args.windows),
              "shuffled_walls": evaluate_split(model, split, noise, num_windows=args.windows, shuffle_walls=True)}
    out = run_dir / f"eval_{Path(args.data).name}_{args.split}.json"
    out.write_text(json.dumps(scores, indent=1))
    for name, s in scores.items():
        line = f"{name:16s} rollout {100 * s['rollout_rmse']:6.2f} cm  coverage {s['coverage_90']:.2f}"
        if "ahead_post_rmse" in s:
            line += (f"  after-bounce {100 * s['ahead_post_rmse']:6.2f} cm  before-bounce {100 * s['ahead_pre_rmse']:6.2f} cm"
                     f"  after-bounce coverage {s['ahead_post_coverage']:.2f}")
        if "near_first_bounce_rmse" in s:
            line += (f"  next 0.5 s: before a bounce {100 * s['near_pre_bounce_rmse']:6.2f} cm, after one "
                     f"{100 * s['near_first_bounce_rmse']:6.2f} cm  by horizon "
                     + "/".join(f"{100 * s[f'horizon_{band}_rmse']:.0f}" for band in
                                ("0_to_0p5s", "0p5_to_1s", "1_to_2s", "2_to_3s")) + " cm")
        print(line)
    surfaces = {k.split("_")[1]: round(100 * v, 1) for k, v in scores["mixed_history"].items() if k.startswith("surface_")}
    if surfaces:
        print("after-bounce error by surface (cm):", surfaces)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
