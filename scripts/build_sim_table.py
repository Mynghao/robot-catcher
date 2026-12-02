"""Predict the throws of a catch table with a simulator instead of the model (catcher/catch/cloud_sim.py).

    python scripts/build_sim_table.py --table outputs/catch/rooms_v2_200k --data data/rooms_v2 \
        --out outputs/catch/rooms_v2_200k_sim --splits test_rooms

The simulator is given what the model is given: the room's point cloud, as the dataset's patches
hold it (or those of --scans), and the ball's positions so far, with the table's noise on them. It guesses materials from the training rooms of --priors.
The new table has the same throws, updates and file names as the old one, with the simulator's
mean path and spread where the model's were and its runs as "sim" futures, so
scripts/run_catch_eval.py and scripts/report_catch.py work on it as they are and results pair with
the model's throw for throw. Each shard also keeps how long every update took.
--task i/n does every n-th shard; a shard already there is left alone. CPU only.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from catcher.catch.cloud_sim import cloud_from_patches, draw_shell, predict
from catcher.trajectory.sim_floor import material_pools


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="the model's table, whose throws are predicted again")
    ap.add_argument("--data", required=True, help="the packed dataset that table was made from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--priors", default="data/rooms_v2", help="the dataset whose training rooms' materials are drawn from")
    ap.add_argument("--splits", nargs="*", default=None, help="only these splits (default all)")
    ap.add_argument("--runs", type=int, default=32, help="simulations per update, each with its own materials")
    ap.add_argument("--reach", type=float, default=1.0, help="a point's disc reaches this many times the distance to its fourth neighbour")
    ap.add_argument("--scans", default=None, help="a folder of scripts/build_scans.py: these rooms' clouds instead of the dataset's")
    ap.add_argument("--every", type=int, default=1, help="keep every n-th throw of a shard, for a quick look")
    ap.add_argument("--task", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    table, data, out = Path(args.table), Path(args.data), Path(args.out)
    index = json.loads((table / "index.json").read_text())
    meta = json.loads((data / "meta.json").read_text())
    shards = [s for s in index["shards"] if not args.splits or s["split"] in args.splits]
    settings = {**index["settings"], "predictor": "cloud_sim", "from_table": str(table), "runs": args.runs, "samples": args.runs,
                "samplers": ["sim"], "reach": args.reach, "priors": args.priors, "every": args.every, "scans": args.scans}
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f"index.{os.getpid()}.tmp"
    partial.write_text(json.dumps({"settings": settings, "shards": shards,
                                   "splits": {k: v for k, v in index["splits"].items() if not args.splits or k in args.splits}}, indent=1))
    partial.replace(out / "index.json")
    if (table / "obstacles").exists() and not (out / "obstacles").exists():
        try:
            (out / "obstacles").symlink_to((table / "obstacles").resolve())
        except FileExistsError:  # another task made it
            pass

    task, tasks = (int(x) for x in args.task.split("/"))
    todo = [s for k, s in enumerate(shards) if k % tasks == task and not (out / s["file"]).exists()]
    if not todo:
        print("nothing to do")
        return
    pools = material_pools(args.priors)
    split_of_clip, room_of_clip = np.load(data / "split.npy"), np.load(data / "room_id.npy", mmap_mode="r")
    patches, centers = np.load(data / "patches.npy", mmap_mode="r"), np.load(data / "centers.npy", mmap_mode="r")
    scale = meta["patches"]["length_scale"]
    started = time.time()
    for shard in todo:
        source = np.load(table / shard["file"])
        keep = np.flatnonzero(split_of_clip == meta["split_names"].index(shard["split"]))
        if index["settings"].get("share"):  # the table was made from a part of the split's rooms
            part, parts = (int(x) for x in index["settings"]["share"].split("/"))
            keep = keep[np.asarray(room_of_clip[keep]) % parts == part]
        room_ids = np.unique(np.asarray(room_of_clip[keep]))  # the table numbers a split's rooms in this order
        shard_meta = json.loads(str(source["meta"]))
        dt, stride, points = shard_meta["dt"], shard_meta["stride"], shard_meta["points"]
        times = stride * np.arange(1, points + 1) * dt
        throws = np.arange(len(source["row"]))[::args.every]
        seen_all = source["observed"] if "observed" in source.files else source["truth"]
        first, count = source["first_window"], source["windows"]
        steps = [source["window_step"][first[i]:first[i] + count[i]] for i in throws]
        total = sum(len(s) for s in steps)
        mean, std = np.zeros((total, points, 3), np.float16), np.zeros((total, points, 3), np.float16)
        runs = np.zeros((total, args.runs, points, 3), np.float16)
        seconds = np.zeros(total, np.float32)
        clouds, u = {}, 0
        for i, own in zip(throws, steps):
            room = int(source["room"][i])
            if room not in clouds:
                number = int(room_ids[room])
                scan = np.load(Path(args.scans) / f"room_{number}.npz") if args.scans else {"patches": patches[number], "centers": centers[number]}
                clouds = {room: cloud_from_patches(np.array(scan["patches"]), np.array(scan["centers"]), scale, args.reach)}
            rng = np.random.default_rng([args.seed, int(source["row"][i])])
            shell = draw_shell(pools, args.runs, rng)  # one floor, wall and ceiling per run for the whole throw
            for step in own:
                tick = time.perf_counter()
                futures = predict(clouds[room], seen_all[i][:int(step) + 1].astype(float), dt, times, shell, pools, rng,
                                  noise=float(index["settings"].get("noise", 0.0)))
                seconds[u] = time.perf_counter() - tick
                mean[u], std[u], runs[u] = futures.mean(0), futures.std(0), futures
                u += 1
        arrays = {key: source[key][throws] for key in ("row", "room", "truth", "length", "end_step", "bounce_times")}
        if "observed" in source.files:
            arrays["observed"] = source["observed"][throws]
        arrays.update(first_window=np.concatenate([[0], np.cumsum([len(s) for s in steps])[:-1]]).astype(np.int64),
                      windows=np.array([len(s) for s in steps], np.int32), window_step=np.concatenate(steps).astype(np.int32),
                      mean=mean, std=std, samples_sim=runs, seconds=seconds)
        file = out / shard["file"]
        partial = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
        np.savez(partial, meta=np.array(json.dumps({**settings, "split": shard["split"], "shard": shard_meta["shard"]})), **arrays)
        partial.replace(file)
        print(f"{file.name}: {len(throws)} throws, {total} updates, {1000 * float(np.median(seconds)):.0f} ms an update at the median  "
              f"({time.time() - started:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
