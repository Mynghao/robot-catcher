"""Test whether a checkpoint knows how bouncy things are (catcher/trajectory/elasticity.py).

    python scripts/probe_elasticity.py --run furnished_v1 --data data/furnished

For every bounce of the test sets it works out the restitution the model's predicted rebound
implies, with the clip so far in view and again with earlier bounces hidden, and compares that
with the surface's true restitution and with what its shape suggests in training scenes. It then
drops the same throws onto floors whose restitution alone is changed. Results go to the run's
folder: elasticity_step_<step>.json (the summaries) and .npz (one row per bounce).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.elasticity import (bounce_table, encode_rooms, floor_sweep, plan_probes, probe_bounces, shape_priors,
                                           summarize, summarize_sweep)
from catcher.trajectory.model import TrajectoryModel

SAVED = ("clip", "index", "room", "t", "e", "f", "speed_n", "seen_same", "key", "material", "ok", "probed", "normal", "v_in",
         "value", "throw")


def line(name: str, s: dict) -> str:
    if s.get("bounces", 0) < 10:
        return f"  {name:34s} {s.get('bounces', 0):6d} bounces: too few"
    text = (f"  {name:34s} {s['bounces']:6d}   slope {s['slope']:5.2f}  r {s['r']:5.2f}   error {s['mae']:.3f} "
            f"(constant guess {s['mae_constant']:.3f}")
    text += ")"
    if "mae_prior" in s:  # over the bounces off things training scenes have, which may be fewer
        text += f"   where shapes are known: {s['mae_where_prior']:.3f} vs shape prior {s['mae_prior']:.3f}"
    if "follows_shape" in s:
        text += f", follows shape {s['follows_shape']:5.2f}, surface {s['follows_surface']:5.2f}"
    return text


def report(name: str, s: dict) -> None:
    b = s["bounces"]
    print(f"\n{name}: {b['all']} bounces, {b['ok']} recovered from the positions, {b['probed']} probed, "
          f"{b['fast_enough']} fast enough ({b['new']} new, {b['known']} known); "
          f"estimator off by {s['estimator_check']['median_abs_error']:.4f} on the truth "
          f"(99th percentile {s['estimator_check']['p99_abs_error']:.4f})")
    print(line("new surface", s["new"]["watched"]))
    print(line("new surface, first bounce of clip", s["new_first_bounce_of_clip"]))
    print(line("new, earlier bounces hidden", s["new"]["hidden"]))
    print(line("new object (not floor/wall/ceiling)", s["object_new"]["watched"]))
    print(line("known surface, watched", s["known"]["watched"]))
    print(line("known surface, hidden", s["known"]["hidden"]))
    print(line("known object, watched", s["object_known"]["watched"]))
    print(line("known object, hidden", s["object_known"]["hidden"]))
    print(line("floor, new", s["floor_new"]["watched"]))
    print(line("floor, known, watched", s["floor_known"]["watched"]))
    print(line("floor, known, hidden", s["floor_known"]["hidden"]))
    for looks, stats in s["known_by_looks"].items():
        print(line(f"known after {looks.replace('_plus', '+')} look(s), watched", stats["watched"]))
    a = s["across_parts"]
    print(f"  across {a['parts']} kinds of part, r of the model's median with the shape prior {a['r_prior']:.2f}; "
          f"across {s['across_materials']['materials']} materials, with the truth {s['across_materials']['r_truth']:.2f}")
    print("  new surfaces by part (bounces, true mean, shape prior, model's median):")
    for part, v in sorted(s["new_by_part"].items(), key=lambda kv: kv[1]["e_mean"]):
        prior = f"{v['prior']:.2f}" if np.isfinite(v.get("prior", np.nan)) else "  - "
        print(f"    {part:22s} {v['bounces']:5d}   {v['e_mean']:.2f}   {prior}   {v['e_hat_median']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--checkpoint", default=None, help="file in the run's folder (default: model.pt, or latest.pt)")
    ap.add_argument("--data", required=True, help="the packed furnished dataset the run trained on")
    ap.add_argument("--sets", nargs="+", default=["test_rooms", "test_objects", "test_materials"])
    ap.add_argument("--prior-clips", type=int, default=200_000, help="training clips the shape priors are taken from")
    ap.add_argument("--sweep-scenes", type=int, default=150, help="rooms in the floor sweep; 0 skips it")
    ap.add_argument("--max-clips", type=int, default=None, help="clips per test set (default: all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")) and not torch.cuda.is_available():
        raise SystemExit(f"the job was given a GPU on {os.environ.get('SLURMD_NODENAME', 'this node')}, but torch can't use it")

    run_dir = Path("outputs/trajectory") / args.run
    name = args.checkpoint or ("model.pt" if (run_dir / "model.pt").exists() else "latest.pt")
    checkpoint = torch.load(run_dir / name, map_location="cpu", weights_only=True)
    cfg = TrajectoryConfig(**{**checkpoint["cfg"], "gravity": tuple(checkpoint["cfg"]["gravity"])})
    model = TrajectoryModel(cfg).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    step = checkpoint.get("step", checkpoint["config"]["steps"])
    noise = checkpoint["config"]["noise"]
    started = time.time()
    print(f"{name}: step {step}, on {args.device}", flush=True)

    priors = shape_priors(args.data, "train", args.prior_clips)
    print(f"shape priors for {len(priors)} kinds of part, from {sum(p['bounces'] for p in priors.values())} training bounces "
          f"({time.time() - started:.0f} s)", flush=True)
    results = {"checkpoint": name, "step": step, "data": args.data, "priors": priors, "sets": {}}
    arrays = {}

    def keep(prefix: str, table: dict, watched: dict, hidden: dict) -> None:
        for key in SAVED:
            if key in table:
                arrays[f"{prefix}/{key}"] = table[key]
        for label, probe in (("watched", watched), ("hidden", hidden)):
            for key in ("e_hat", "f_hat", "sigma_n", "u"):
                arrays[f"{prefix}/{key}_{label}"] = probe[key].astype(np.float32)
        for key in ("key_names", "material_names", "values"):
            if key in table:
                arrays[f"{prefix}/{key}"] = np.array(table[key])

    for split_name in args.sets:
        split = load_split(args.data, split_name, cfg, args.device)
        if args.max_clips is not None:
            split = split._subset(torch.arange(min(args.max_clips, split.positions.shape[0]), device=split.positions.device))
        table = plan_probes(bounce_table(args.data, split_name, cfg, args.max_clips), split.lengths.cpu().numpy(), cfg)
        tokens = encode_rooms(model, split)
        watched = probe_bounces(model, split, table, noise, tokens=tokens)
        hidden = probe_bounces(model, split, table, noise, hide_earlier=True, tokens=tokens)
        results["sets"][split_name] = summarize(table, watched, hidden, priors)
        keep(split_name, table, watched, hidden)
        report(split_name, results["sets"][split_name])
        print(f"  ({time.time() - started:.0f} s)", flush=True)
        del split, tokens

    if args.sweep_scenes:
        split, table = floor_sweep(cfg, scenes=args.sweep_scenes, device=args.device)
        tokens = encode_rooms(model, split)
        watched = probe_bounces(model, split, table, noise, tokens=tokens)
        hidden = probe_bounces(model, split, table, noise, hide_earlier=True, tokens=tokens)
        sweep = results["floor_sweep"] = summarize_sweep(table, watched, hidden)
        keep("floor_sweep", table, watched, hidden)
        print(f"\nfloor sweep: {sweep['throws']} throws in {sweep['rooms']} new rooms, the same at every floor  "
              f"({time.time() - started:.0f} s)")
        print("  floor restitution         " + "  ".join(f"{v:.2f}" for v in sweep["values"]))
        for label, key in (("first bounce", "first_bounce"), ("second, first watched", "second_bounce_watched"),
                           ("second, first hidden", "second_bounce_hidden")):
            s = sweep[key]
            print(f"  {label:25s} " + "  ".join(f"{v:.2f}" for v in s["e_hat_by_value"])
                  + f"   slope {s.get('slope', float('nan')):.2f}  error {s.get('mae', float('nan')):.3f}")

    out = run_dir / f"elasticity_step_{step:06d}.json"
    out.write_text(json.dumps(results, indent=1))
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    print(f"\nsaved {out} and {out.with_suffix('.npz').name}")


if __name__ == "__main__":
    main()
