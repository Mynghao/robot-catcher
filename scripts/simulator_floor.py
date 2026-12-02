"""Compare a checkpoint with a simulator that knows the room but has to guess its materials
(catcher/trajectory/sim_floor.py).

    python scripts/simulator_floor.py --run furnished_v1 --data data/furnished_test_sample data/furnished_hard

Every test set of each dataset is scored on the same windows by the model and by the simulator.
The "floor" column is the lowest error a model with exact geometry and the training rooms' material
priors could reach, so model minus floor is what there is left to win. It then splits the error just
after one bounce by the part the ball hit, with the share of those steps the model's 90% region
covers. Results go to the run's folder as simulator_floor_step_<step>.json.
"""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import score_windows
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.sim_floor import first_bounce_by_part, material_pools, only, replayed, simulate_windows, summarize

ROWS = (("all steps of the 3 s", "rollout_rmse"),
        ("after 0 bounces", "bounces_0_rmse"), ("after 1 bounce", "bounces_1_rmse"), ("after 2 bounces", "bounces_2_rmse"),
        ("after 3-4 bounces", "bounces_3_to_4_rmse"), ("after 5+ bounces", "bounces_5_plus_rmse"),
        ("0-0.5 s ahead", "horizon_0_to_0p5s_rmse"), ("0.5-1 s ahead", "horizon_0p5_to_1s_rmse"),
        ("1-2 s ahead", "horizon_1_to_2s_rmse"), ("2-3 s ahead", "horizon_2_to_3s_rmse"),
        ("first bounce: off the shell", "first_bounce_shell_rmse"), ("first bounce: off an object", "first_bounce_object_rmse"),
        ("first bounce: watched material", "first_bounce_known_material_rmse"),
        ("first bounce: new material", "first_bounce_new_material_rmse"))
COLUMNS = ("model", "floor", "prior_mean", "never_watches", "exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--data", nargs="+", required=True, help="packed datasets; every test_* split of each is scored")
    ap.add_argument("--priors", default="data/furnished_small", help="packed dataset whose training rooms give the material priors")
    ap.add_argument("--checkpoint", default="model.pt", help="file name in the run's folder")
    ap.add_argument("--windows", type=int, default=2048)
    ap.add_argument("--samples", type=int, default=16, help="simulations averaged for the floor, per window")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--batch", type=int, default=None, help="windows the model rolls out at once; the scores don't depend on it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path("outputs/trajectory") / args.run
    checkpoint = torch.load(run_dir / args.checkpoint, map_location="cpu", weights_only=True)
    cfg = TrajectoryConfig(**{**checkpoint["cfg"], "gravity": tuple(checkpoint["cfg"]["gravity"])})
    model = TrajectoryModel(cfg).to(args.device)
    model.load_state_dict(checkpoint["model"])
    if args.batch:
        model.cfg = replace(cfg, batch_size=args.batch)
    step = checkpoint.get("step", checkpoint["config"]["steps"])
    noise = checkpoint["config"]["noise"]
    pools = material_pools(args.priors)
    print(f"{args.run} at step {step}; material priors from {args.priors} ({len(pools) - 1} kinds of part)")
    results = {"checkpoint": args.checkpoint, "step": step, "priors": args.priors, "windows": args.windows,
               "samples": args.samples, "sets": {}}
    started = time.time()
    for root in args.data:
        meta = json.loads((Path(root) / "meta.json").read_text())
        for name in meta["split_names"]:
            if not name.startswith("test_") or not meta["clips"].get(name):
                continue
            split = load_split(root, name, cfg, args.device)
            _, windows = score_windows(model, split, noise, args.windows)
            if args.device == "mps":
                torch.mps.empty_cache()
            errors = simulate_windows(root, name, split, windows, cfg, pools, args.samples, workers=args.workers)
            kept = replayed(windows, errors)
            windows = only(windows, kept)
            scores = summarize(split, windows, errors, cfg)
            parts = first_bounce_by_part(root, name, split, windows, errors, cfg)
            results["sets"][name] = {"data": root, "scores": scores, "first_bounce_by_part": parts,
                                     "windows_not_replayed": int((~kept).sum())}
            left_out = f", {int((~kept).sum())} left out as their clip could not be replayed" if not kept.all() else ""
            print(f"\n{name} ({root}), {args.windows} windows{left_out}, error in cm  ({time.time() - started:.0f} s)")
            print(f"  {'':32s}" + "".join(f"{c:>15s}" for c in COLUMNS) + f"{'model - floor':>15s}")
            for label, key in ROWS:
                values = [100 * scores[c][key] for c in COLUMNS]
                print(f"  {label:32s}" + "".join(f"{v:15.1f}" for v in values) + f"{values[0] - values[1]:15.1f}")
            print(f"\n  half a second after one bounce, by the part hit        windows    model    floor   90% region covers")
            for part, s in sorted(parts.items(), key=lambda item: -item[1]["model_rmse"]):
                print(f"  {part:52s} {s['windows']:7d} {100 * s['model_rmse']:8.1f} {100 * s['floor_rmse']:8.1f} {s['coverage']:10.2f}")
    out = run_dir / f"simulator_floor_step_{step:06d}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
