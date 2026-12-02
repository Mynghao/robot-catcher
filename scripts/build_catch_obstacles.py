"""Work out what the arm can run into in each room of a catch test's table.

    python scripts/build_catch_obstacles.py --table outputs/catch/rooms_v2 --data data/rooms_v2 --splits test_rooms

Each room is made again from the dataset's recipe, checked against the description the dataset
kept, and scanned (catcher/catch/obstacles.py). Writes <table>/obstacles/<shard>.npz beside each
shard; scripts/run_catch_eval.py then records whether the arm touched the room. --task i/n does
every n-th shard, and a file already there is left alone. CPU only; needs the object library.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from catcher.catch.obstacles import rebuild_room, room_cells, save_cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--data", required=True, help="the packed dataset the table was made from")
    ap.add_argument("--splits", nargs="*", default=None, help="only these splits (default all)")
    ap.add_argument("--task", default="0/1")
    args = ap.parse_args()
    table, data = Path(args.table), Path(args.data)
    index = json.loads((table / "index.json").read_text())
    meta = json.loads((data / "meta.json").read_text())
    task, tasks = (int(x) for x in args.task.split("/"))
    todo = [(k, s) for k, s in enumerate(index["shards"]) if k % tasks == task and (not args.splits or s["split"] in args.splits)
            and (table / s["file"]).exists() and not (table / "obstacles" / s["file"]).exists()]
    if not todo:
        print("nothing to do")
        return
    split_of_clip, room_of_clip = np.load(data / "split.npy"), np.load(data / "room_id.npy", mmap_mode="r")
    wanted = {}  # shard file -> (rooms as the table numbers them, their numbers in the dataset)
    for _, shard in todo:
        keep = np.flatnonzero(split_of_clip == meta["split_names"].index(shard["split"]))
        if index["settings"].get("share"):  # the table was made from a part of the split's rooms
            part, parts = (int(x) for x in index["settings"]["share"].split("/"))
            keep = keep[np.asarray(room_of_clip[keep]) % parts == part]
        every = np.unique(np.asarray(room_of_clip[keep]))  # the table numbers a split's rooms in this order
        rooms = np.unique(np.load(table / shard["file"])["room"])
        wanted[shard["file"]] = (rooms, every[rooms])
    needed = set(int(r) for _, ids in wanted.values() for r in ids)
    described = {}
    with open(data / "scenes.jsonl") as f:
        for number, line in enumerate(f):
            if number in needed:
                described[number] = json.loads(line)
                if len(described) == len(needed):
                    break
    started = time.time()
    (table / "obstacles").mkdir(exist_ok=True)
    for _, shard in todo:
        rooms, ids = wanted[shard["file"]]
        cells = [room_cells(rebuild_room(meta, int(room_id), described[int(room_id)])) for room_id in ids]
        out = table / "obstacles" / shard["file"]
        partial = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")
        save_cells(partial, rooms, cells)
        partial.replace(out)
        print(f"{shard['file']}: {len(rooms)} rooms, {int(np.mean([len(c) for c in cells]))} surface cells each on average  ({time.time() - started:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
