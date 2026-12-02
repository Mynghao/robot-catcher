"""Score checkpoints of one run on every test set of one or more datasets.

    python scripts/score_checkpoints.py --run furnished_v1 --data data/furnished data/furnished_hard

By default it scores every step_*.pt and snapshot_*.pt in the run's folder, and model.pt (or
latest.pt while the run is still training). Each test set is scored twice on the same windows:
as it is, and with every bounce before the latest one hidden. Results are added to
checkpoint_scores.json in the run's folder, under each checkpoint's step.

--noise scores the same windows with other amounts of observation noise as well, under names like
test_rooms_noise_5mm:

    python scripts/score_checkpoints.py --run rooms_v2_noise --data data/rooms_v2 --noise 0.005 0.02
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import evaluate_split
from catcher.trajectory.model import TrajectoryModel

BANDS = ("0_to_0p5s", "0p5_to_1s", "1_to_2s", "2_to_3s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--data", nargs="+", required=True, help="packed datasets; every test_* split of each is scored")
    ap.add_argument("--checkpoints", nargs="*", default=None, help="file names in the run's folder")
    ap.add_argument("--windows", type=int, default=4096)
    ap.add_argument("--noise", type=float, nargs="+", default=[], metavar="STD",
                    help="also score with these observation noise stds (m), beside the one the run was made with")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")) and not torch.cuda.is_available():
        raise SystemExit(f"the job was given a GPU on {os.environ.get('SLURMD_NODENAME', 'this node')}, but torch can't use it")

    run_dir = Path("outputs/trajectory") / args.run
    names = args.checkpoints
    if names is None:
        names = sorted(p.name for pattern in ("step_*.pt", "snapshot_*.pt") for p in run_dir.glob(pattern))
        names.append("model.pt" if (run_dir / "model.pt").exists() else "latest.pt")
    started = time.time()
    splits, model, cfg = {}, None, None
    out = run_dir / "checkpoint_scores.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        checkpoint = torch.load(run_dir / name, map_location="cpu", weights_only=True)
        if cfg is None:
            cfg = TrajectoryConfig(**{**checkpoint["cfg"], "gravity": tuple(checkpoint["cfg"]["gravity"])})
            model = TrajectoryModel(cfg).to(args.device)
            for root in args.data:
                meta = json.loads((Path(root) / "meta.json").read_text())
                for split in meta["split_names"]:
                    if split.startswith("test_") and meta["clips"].get(split):
                        splits[split] = load_split(root, split, cfg, args.device)
            print(f"test sets: {', '.join(f'{k} ({v.positions.shape[0]} clips)' for k, v in splits.items())}", flush=True)
        model.load_state_dict(checkpoint["model"])
        step = checkpoint.get("step", checkpoint["config"]["steps"])
        noise = checkpoint["config"]["noise"]
        scores = {}
        for split_name, split in splits.items():
            scores[split_name] = evaluate_split(model, split, noise, args.windows)
            scores[f"{split_name}_last_flight_only"] = evaluate_split(model, split, noise, args.windows, last_flight_only=True)
        if "test_rooms" in splits:
            scores["test_rooms_shuffled_walls"] = evaluate_split(model, splits["test_rooms"], noise, args.windows, shuffle_walls=True)
        noisy = {}
        for std in dict.fromkeys(args.noise):
            if std != noise:
                label = f"noise_{1000 * std:g}mm".replace(".", "p")
                noisy[label] = {split_name: evaluate_split(model, split, std, args.windows) for split_name, split in splits.items()}
                scores.update({f"{split_name}_{label}": s for split_name, s in noisy[label].items()})
        results[str(step)] = {"checkpoint": name, "scores": scores}
        partial = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(results, indent=1))
        partial.replace(out)
        print(f"\n{name}: step {step}  ({time.time() - started:.0f} s)")
        print(f"  {'test set':26s} {'3 s rollout':>11s} {'no walls':>9s}   {'0-0.5 / 0.5-1 / 1-2 / 2-3 s':>30s}   "
              f"{'after a bounce':>14s} {'no walls':>9s} {'cover':>6s}   {'watched':>8s} {'hidden':>7s}")
        for split_name in list(splits) + (["test_rooms_shuffled_walls"] if "test_rooms" in splits else []):
            s = scores[split_name]
            hidden = scores.get(f"{split_name}_last_flight_only")
            bands = " / ".join(f"{100 * s[f'horizon_{band}_rmse']:.0f}" for band in BANDS)
            print(f"  {split_name:26s} {100 * s['rollout_rmse']:9.1f} cm {100 * s['baseline_rmse']:6.0f} cm   {bands:>30s}   "
                  f"{100 * s['near_first_bounce_rmse']:11.1f} cm {100 * s['near_first_bounce_baseline_rmse']:6.0f} cm "
                  f"{s['coverage_90']:6.2f}   {100 * s['watched_rollout_rmse']:5.1f} cm "
                  + (f"{100 * hidden['watched_rollout_rmse']:4.1f} cm" if hidden else ""), flush=True)
        for label, by_split in noisy.items():
            print(f"  with {label.replace('noise_', '').replace('mm', ' mm').replace('p', '.')} observation noise:")
            for split_name, s in by_split.items():
                bands = " / ".join(f"{100 * s[f'horizon_{band}_rmse']:.0f}" for band in BANDS)
                print(f"  {split_name:26s} {100 * s['rollout_rmse']:9.1f} cm {'':9s}   {bands:>30s}   "
                      f"{100 * s['near_first_bounce_rmse']:11.1f} cm {'':9s} {s['coverage_90']:6.2f}", flush=True)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
