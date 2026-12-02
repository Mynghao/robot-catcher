"""Run the catch test: every throw of a prediction table, under each way of planning.

    python scripts/run_catch_eval.py --table outputs/catch/rooms_v2 --methods main
    python scripts/run_catch_eval.py --table outputs/catch/rooms_v2 --methods all --task 3/32

--methods is "main" (the comparison), "all" (with the variations of one thing at a time), "tuning"
(the planner settings to choose between, for a split kept for that), "around" (planning around the
room, for rooms with things in the arm's way), "spreads" (the same with another throw's spread) or names; --splits keeps the
run to some of the table's splits.
Results go to <table>/results/<method>/<shard>.npz; one that is already there is left alone, so the
work can be split with --task i/n and restarted. CPU only.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from catcher.catch.arm import Arm, ArmSim
from catcher.catch.avoid import Around, Space
from catcher.catch.obstacles import ArmShape, Field, load_fields
from catcher.catch.episode import AROUND, MAIN, SPREADS, TUNING, Method, methods, run_episode
from catcher.catch.planner import PlanConfig
from catcher.catch.table import load_throws
from catcher.mujoco_scene import build_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--methods", nargs="+", default=["main"])
    ap.add_argument("--task", default="0/1", help="i/n: do every n-th shard, starting with the i-th")
    ap.add_argument("--splits", nargs="*", default=None, help="only these splits of the table (default all)")
    ap.add_argument("--limit", type=int, default=0, help="throws per shard at most, for a quick look")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", nargs="*", default=[], help="trained policies to run as well, each as name=path/to/policy.pt")
    args = ap.parse_args()

    table = Path(args.table)
    index = json.loads((table / "index.json").read_text())
    every = methods(index["settings"]["samples"])
    names = {"main": list(MAIN), "all": list(every), "tuning": list(TUNING), "around": list(AROUND), "spreads": list(SPREADS)}.get(args.methods[0], args.methods) if len(args.methods) == 1 else args.methods
    unknown = [n for n in names if n not in every]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; there are {list(every)}")
    task, tasks = (int(x) for x in args.task.split("/"))
    model = build_model()
    arm, sim = Arm(model), ArmSim(model)
    shape = ArmShape(arm)
    policies = {}
    for spec in args.policies:
        from catcher.catch.rl import Policy
        name, _, path = spec.partition("=")
        policies[name] = Policy(path, arm, shape)
        every[name] = Method(name, "mean", planner="policy")
        names.append(name)
    started = time.time()
    for k, shard in enumerate(index["shards"]):
        file = table / shard["file"]
        if k % tasks != task or not file.exists() or (args.splits and shard["split"] not in args.splits):
            continue
        todo = [n for n in names if not (table / "results" / n / shard["file"]).exists()]
        if not todo:
            continue
        throws, meta = load_throws(file)
        for i, throw in enumerate(throws):  # the "wrong" source's spread: the throw before's, as a shuffled policy is shown
            throw.other_std = throws[i - 1].std
        if args.limit:
            throws = throws[:args.limit]
        chances = [throw.first_chance(PlanConfig()) for throw in throws]
        # With <table>/obstacles (scripts/build_catch_obstacles.py), whether the arm ran into the room is recorded too.
        rooms = table / "obstacles" / shard["file"]
        cells = load_fields(rooms) if rooms.exists() else None
        made: dict[int, tuple] = {}  # each room's surfaces and its planner (which holds its roadmap), kept for the shard

        def room_of(throw):
            if throw.key[2] not in made:
                field = None if cells is None else Field(cells[throw.key[2]])
                made[throw.key[2]] = (field, Around(Space(arm, shape, field), seed=args.seed))
            return made[throw.key[2]]

        for name in todo:
            if every[name].avoid != "ignore" and cells is None:
                continue  # planning around a room needs the room
            rows = [run_episode(throw, every[name], sim, arm, seed=args.seed, shape=shape, field=room_of(throw)[0],
                                around=room_of(throw)[1], policy=policies.get(name)) for throw in throws]
            arrays = {key: np.array([row[key] for row in rows]) for key in rows[0]}
            arrays.update(row=np.array([t.key[1] for t in throws]), room=np.array([t.key[2] for t in throws]),
                          split=np.array([meta["split"]] * len(throws)), chance_step=np.array([c[0] for c in chances]),
                          bounces_before=np.array([c[1] for c in chances]), end_step=np.array([t.end_step for t in throws]),
                          room_known=np.full(len(throws), cells is not None))
            out = table / "results" / name / shard["file"]
            out.parent.mkdir(parents=True, exist_ok=True)
            partial = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")
            np.savez(partial, **arrays)
            partial.replace(out)
            print(f"{shard['file']} {name:22s} caught {int(arrays['caught'].sum()):3d}/{len(throws)}  ({time.time() - started:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
