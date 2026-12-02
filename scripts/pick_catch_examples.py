"""Pick a few throws of a catch test to look at, with their rooms.

    python scripts/pick_catch_examples.py --table outputs/catch/rooms_v2 --data data/rooms_v2

Sorts the throws of one split by what happened under the three ways of planning that the test
compares (mean_commit, mean, tube) and takes a few of each kind at random:

    hedging_wins   tube caught it; mean and mean_commit did not
    all_catch      all three caught it
    hedging_loses  mean caught it; tube did not
    none_catch     none of the three did, though the planner told the true future did

With --kinds blocked the sorting is for rooms with things in the arm's way (BLOCKED_KINDS below).

Writes <table>/examples.npz: a small shard of the table (table.load_throws reads it; mean and
spread only, no sampled futures) with, for each throw, its kind, what each way did in the test,
its room as surface points with normals in the robot's frame, and (where the table has them)
the room's surface cells near the arm. Beside it, <table>/examples_rooms/<room>.npz is each room's
solid geometry (obstacles.room_geometry), which the GIFs are drawn from. Reads a few megabytes, so
it can be run where the table is.
"""

import argparse
import json
from pathlib import Path

import numpy as np

# For rooms with things in the arm's way (--kinds blocked): the baseline, hedging with and without going
# around the room, the same on the mean alone, and a trained policy. The arm running into the room is no catch.
BLOCKED_METHODS = ("mean_commit", "tube", "mean_roadmap", "tube_roadmap", "tube_mpc", "ppo2_mean", "ppo2_mean_sigma", "oracle_roadmap")
BLOCKED_KINDS = {
    "all_catch": lambda r: r["tube_roadmap"] & r["ppo2_mean_sigma"] & r["mean_commit"],
    "avoiding_wins": lambda r: r["tube_roadmap"] & ~r["tube"] & r["touched_tube"],
    "variance_wins": lambda r: r["tube_roadmap"] & ~r["mean_roadmap"],
    "policy_wins": lambda r: r["ppo2_mean_sigma"] & ~r["tube_roadmap"] & ~r["mean_commit"],
    "planner_wins": lambda r: r["tube_roadmap"] & ~r["ppo2_mean_sigma"],
    "none_catch": lambda r: r["oracle_roadmap"] & ~r["tube_roadmap"] & ~r["ppo2_mean_sigma"],
}
METHODS = ("mean_commit", "mean", "tube", "oracle")
KINDS = {
    "hedging_wins": lambda r: r["tube"] & ~r["mean"] & ~r["mean_commit"],
    "all_catch": lambda r: r["tube"] & r["mean"] & r["mean_commit"],
    "hedging_loses": lambda r: r["mean"] & ~r["tube"],
    "none_catch": lambda r: r["oracle"] & ~r["tube"] & ~r["mean"] & ~r["mean_commit"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--data", required=True, help="the packed dataset the table was made from")
    ap.add_argument("--split", default="test_rooms")
    ap.add_argument("--each", type=int, default=3, help="throws of each kind")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kinds", choices=("standard", "blocked"), default="standard")
    args = ap.parse_args()
    methods, kinds = (BLOCKED_METHODS, BLOCKED_KINDS) if args.kinds == "blocked" else (METHODS, KINDS)
    table, data = Path(args.table), Path(args.data)
    index = json.loads((table / "index.json").read_text())
    files = [s["file"] for s in index["shards"] if s["split"] == args.split]

    # What each way of planning did with every throw of the split, in the table's order.
    clean = {m: [] for m in methods}
    where, rows, bounces = [], None, []
    for file in files:
        for m in methods:
            result = np.load(table / "results" / m / file)
            ran_into = np.isfinite(result["touch_time"]) & result["room_known"] if "touch_time" in result.files else np.zeros(len(result["row"]), bool)
            clean[m].append(result["caught"] & ~result["blocked"] & ~(ran_into & (args.kinds == "blocked")))
            clean.setdefault(f"touched_{m}", []).append(ran_into)
            if m == methods[0]:
                where += [(file, i) for i in range(len(result["row"]))]
                bounces.append(result["bounces_before"])
    clean = {m: np.concatenate(v) for m, v in clean.items()}
    bounces = np.concatenate(bounces)
    rng = np.random.default_rng(args.seed)
    chosen = []
    for kind, test in kinds.items():
        candidates = np.flatnonzero(test(clean))
        take = rng.choice(candidates, min(args.each, len(candidates)), replace=False)
        chosen += [(kind, int(k)) for k in np.sort(take)]
        print(f"{kind}: {len(candidates)} of {len(where)} throws; taking {len(take)}", flush=True)

    # Their rows of the table.
    one = {key: [] for key in ("row", "room", "truth", "length", "end_step", "bounce_times", "windows")}
    many = {key: [] for key in ("window_step", "mean", "std")}
    meta, opened = None, {}
    for _, k in chosen:
        file, i = where[k]
        shard = opened.setdefault(file, np.load(table / file))
        meta = json.loads(str(shard["meta"]))
        part = slice(int(shard["first_window"][i]), int(shard["first_window"][i] + shard["windows"][i]))
        for key in one:
            one[key].append(shard[key][i])
        for key in many:
            many[key].append(shard[key][part])
    arrays = {key: np.stack(value) for key, value in one.items()}
    arrays.update({key: np.concatenate(value) for key, value in many.items()})
    arrays["first_window"] = np.concatenate([[0], np.cumsum(arrays["windows"])[:-1]]).astype(np.int64)

    # Their rooms: the patches the model was shown, put back where they were.
    packed = json.loads((data / "meta.json").read_text())
    keep = np.flatnonzero(np.load(data / "split.npy") == packed["split_names"].index(args.split))
    room_of_clip = np.load(data / "room_id.npy", mmap_mode="r")
    room_ids = np.array([int(room_of_clip[keep[row]]) for row in arrays["row"]])
    assert (np.unique(np.asarray(room_of_clip[keep]))[arrays["room"]] == room_ids).all(), "the table's rooms are not the dataset's"
    patches, centers = np.load(data / "patches.npy", mmap_mode="r"), np.load(data / "centers.npy", mmap_mode="r")
    scale = packed["patches"]["length_scale"]
    points, normals = [], []
    for room in room_ids:
        patch, center = np.asarray(patches[room], np.float32), np.asarray(centers[room], np.float32)
        points.append((center[:, None, :3] * scale + patch[..., :3] * np.exp(center[:, None, 3:])).reshape(-1, 3))
        normals.append(patch[..., 3:6].reshape(-1, 3))
    scenes, wanted = {}, set(room_ids.tolist())
    with open(data / "scenes.jsonl") as f:
        for number, line in enumerate(f):
            if number in wanted:
                scenes[number] = line.strip()
                if len(scenes) == len(wanted):
                    break
    picks = np.array([k for _, k in chosen])
    # Their rooms' surfaces near the arm (<table>/obstacles, scripts/build_catch_obstacles.py), where the table has them.
    cells, found = [], {}
    for (_, k), room in zip(chosen, arrays["room"]):
        file = where[k][0]
        if (table / "obstacles" / file).exists():
            kept = found.setdefault(file, np.load(table / "obstacles" / file))
            j = int(np.flatnonzero(kept["room"] == room)[0])
            cells.append(kept["cells"][int(kept["first"][j]):int(kept["first"][j] + kept["count"][j])])
    if len(cells) == len(chosen):
        count = np.array([len(c) for c in cells], np.int64)
        arrays.update(cells=np.concatenate(cells), cell_count=count, cell_first=np.concatenate([[0], np.cumsum(count)[:-1]]))
    arrays.update(kind=np.array([kind for kind, _ in chosen]), room_id=room_ids, bounces_before=bounces[picks],
                  room_points=np.stack(points).astype(np.float32), room_normals=np.stack(normals).astype(np.float16),
                  scene=np.array([scenes[int(room)] for room in room_ids]),
                  **{f"result_{m}": clean[m][picks] for m in methods})
    out = Path(args.out) if args.out else table / "examples.npz"
    np.savez_compressed(out, meta=np.array(json.dumps({**meta, "examples_seed": args.seed})), **arrays)
    print(f"{out}: {len(chosen)} throws, {out.stat().st_size / 1e6:.1f} MB", flush=True)
    if "plan" in packed:  # the rooms themselves, made again from the dataset's recipe: what they are drawn from (needs the object library)
        from catcher.catch.obstacles import rebuild_room, room_geometry

        folder = out.with_name(out.stem + "_rooms")
        folder.mkdir(exist_ok=True)
        for room in sorted(wanted):
            np.savez_compressed(folder / f"{room}.npz", **room_geometry(rebuild_room(packed, room, json.loads(scenes[room]))))
        print(f"{folder}: {len(wanted)} rooms", flush=True)


if __name__ == "__main__":
    main()
