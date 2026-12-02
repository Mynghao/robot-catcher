"""Make the rooms of a catch table's throws again as a real scan would have them (catcher/catch/scan.py).

    python scripts/build_scans.py --table outputs/catch/rooms_v2_200k --data data/rooms_v2 --splits test_rooms \
        --out outputs/catch/scans/both --noise 0.01 --view 0 0 1.8 --estimate-normals

Each room's cloud is made again from the dataset's recipe, made worse, and cut into the patches the
model reads; <out>/room_<number>.npz holds them (patches, centers, as the dataset has them).
scripts/build_catch_table.py --scans and scripts/build_sim_table.py --scans then predict from
these instead of the dataset's own. With no --noise, --view or --estimate-normals the patches must
come out as the dataset's, which --check tests. --task i/n does every n-th room. CPU only.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from catcher.catch.obstacles import variant_of
from catcher.catch.scan import degrade
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.generate_furnished import catalog_of
from catcher.trajectory.model import build_wall_patches
from catcher.trajectory.rooms import sample_room
from catcher.trajectory.scenes import SurfaceSampler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", required=True, help="the model's weights, for how it cuts a cloud into patches")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--noise", type=float, default=0.0, help="m, standard deviation on each axis of each point")
    ap.add_argument("--view", type=float, nargs=3, default=None, help="where the one camera is; without it the scan is complete")
    ap.add_argument("--estimate-normals", action="store_true")
    ap.add_argument("--check", action="store_true", help="compare with the dataset's patches (for an unchanged scan)")
    ap.add_argument("--task", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    table, data, out = Path(args.table), Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((table / "index.json").read_text())
    meta = json.loads((data / "meta.json").read_text())
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["cfg"]
    cfg = TrajectoryConfig(**{**saved, "gravity": tuple(saved["gravity"])})
    split_of_clip, room_of_clip = np.load(data / "split.npy"), np.load(data / "room_id.npy", mmap_mode="r")
    rooms = set()
    for shard in index["shards"]:
        if (args.splits and shard["split"] not in args.splits) or not (table / shard["file"]).exists():
            continue
        keep = np.flatnonzero(split_of_clip == meta["split_names"].index(shard["split"]))
        every = np.unique(np.asarray(room_of_clip[keep]))  # the table numbers a split's rooms in this order
        rooms.update(int(r) for r in every[np.unique(np.load(table / shard["file"])["room"])])
    task, tasks = (int(x) for x in args.task.split("/"))
    todo = [r for k, r in enumerate(sorted(rooms)) if k % tasks == task and not (out / f"room_{r}.npz").exists()]
    (out / "settings.json").write_text(json.dumps({"noise": args.noise, "view": args.view, "estimate_normals": args.estimate_normals,
                                                   "data": str(data), "seed": args.seed}))
    stored = np.load(data / "patches.npy", mmap_mode="r") if args.check else None
    for count, number in enumerate(todo):
        rng = np.random.default_rng(np.random.SeedSequence([meta["seed"], number]))  # as the dataset made the room and its cloud
        scene = sample_room(rng, catalog_of(meta["world"]), variant_of(meta, number))
        points, normals, types = SurfaceSampler(scene).sample_spaced(rng, cfg.object_spacing, cfg.shell_spacing)
        whole = len(points)
        points, normals, is_object = degrade(points, normals, types >= 3, np.random.default_rng([args.seed, number]), args.noise,
                                             args.view, args.estimate_normals)
        patches, centers = build_wall_patches(torch.from_numpy(points).float(), cfg, torch.from_numpy(normals).float(),
                                              torch.from_numpy(is_object))
        patches = patches.numpy().astype(np.float16)
        if args.check:
            print(f"room {number}: largest difference from the dataset's patches {np.abs(patches.astype(float) - np.asarray(stored[number], float)).max():.4f}", flush=True)
        file = out / f"room_{number}.npz"
        partial = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
        np.savez(partial, patches=patches, centers=centers.numpy().astype(np.float32), points_kept=np.array([len(points), whole]))
        partial.replace(file)
        if count % 20 == 0:
            print(f"{count + 1}/{len(todo)}: room {number}, {len(points)} of {whole} points", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
