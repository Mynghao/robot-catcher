"""Gather throws for PPO training (catcher/catch/rl.py) from catch-test tables into one file.

    python scripts/build_ppo_throws.py --tables outputs/catch/ppo_train outputs/catch/ppo_train_blocked --out outputs/catch/ppo_throws.npz

A table is what scripts/build_catch_table.py writes (made with --samples 0: only the mean and the
spread are used), with the rooms' surfaces beside it if scripts/build_catch_obstacles.py was run.
Use tables of training rooms; the tables of test rooms are for scoring the trained policy.

To fit thousands of rooms on a GPU, a room's distances are kept on a grid twice as coarse as the
test's (each coarse cell holds the least distance of the eight cells it covers), and predictions
keep every --thin-th point.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from catcher.catch.obstacles import CAP, Field, load_fields


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400, help="steps of each throw kept (the test's longest episode)")
    ap.add_argument("--thin", type=int, default=2, help="keep every n-th predicted point")
    args = ap.parse_args()
    one = {key: [] for key in ("truth", "end_step", "room", "updates")}
    many = {key: [] for key in ("window_step", "mean", "std")}
    fields, settings = [], None
    for folder in args.tables:
        table = Path(folder)
        index = json.loads((table / "index.json").read_text())
        settings = index["settings"]
        for shard in index["shards"]:
            if not (table / shard["file"]).exists():
                continue
            data = np.load(table / shard["file"])
            rooms = table / "obstacles" / shard["file"]
            number = {}
            if rooms.exists():
                for room, cells in load_fields(rooms).items():
                    fine = Field(cells).distance
                    x, y, z = (n // 2 for n in fine.shape)
                    coarse = fine[:2 * x, :2 * y, :2 * z].reshape(x, 2, y, 2, z, 2).min(axis=(1, 3, 5))
                    number[room] = len(fields)
                    fields.append(np.round(coarse / CAP * 255).astype(np.uint8))
            one["truth"].append(data["truth"][:, :args.steps + 1])
            one["end_step"].append(np.minimum(data["end_step"], args.steps))
            one["room"].append(np.array([number.get(int(r), -1) for r in data["room"]], np.int64))
            one["updates"].append(data["windows"])
            many["window_step"].append(data["window_step"])
            for key in ("mean", "std"):
                many[key].append(data[key][:, args.thin - 1::args.thin])
        print(f"{table}: {sum(len(x) for x in one['end_step'])} throws, {len(fields)} rooms with surfaces so far", flush=True)
    arrays = {key: np.concatenate(value) for key, value in {**one, **many}.items()}
    arrays["first"] = np.concatenate([[0], np.cumsum(arrays["updates"])[:-1]])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, fields=np.stack(fields) if fields else np.zeros((0, 1, 1, 1), np.uint8), dt=settings["dt"],
             stride=settings["stride"] * args.thin, field_cell=2, **arrays)
    print(f"{out}: {len(arrays['end_step'])} throws, {len(arrays['window_step'])} updates, {len(fields)} rooms, {out.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
