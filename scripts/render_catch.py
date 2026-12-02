"""Draw throws of a catch test as GIFs: the ways of planning side by side on the same throw.

    python scripts/render_catch.py --examples outputs/catch/rooms_v2/examples.npz
    python scripts/render_catch.py --examples ... --throws 0 5 --methods mean tube oracle

--examples is the file scripts/pick_catch_examples.py writes. Each throw is run again here, under
each way of planning, and the run is what gets drawn; the outcome is checked against what the test
recorded for that throw. GIFs go to <examples' folder>/videos, with a still of each beside it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from catcher.catch.episode import Method
from catcher.catch.episode import methods as all_methods
from catcher.catch.render import render_throw
from catcher.catch.table import load_throws


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", required=True)
    ap.add_argument("--throws", type=int, nargs="*", default=None, help="which of the file's throws, by position (default all)")
    ap.add_argument("--methods", nargs="+", default=["mean_commit", "mean", "tube"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--slow", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", nargs="*", default=[], help="trained policies among the methods, each as name=path/to/policy.pt")
    ap.add_argument("--tag", default="", help="added to the file names, to keep several sets of panels of one throw")
    args = ap.parse_args()
    file = Path(args.examples)
    throws, meta = load_throws(file)
    extra = np.load(file)
    every = all_methods(meta["samples"])
    policies = {}
    if args.policies:
        from catcher.catch.arm import Arm
        from catcher.catch.obstacles import ArmShape
        from catcher.catch.rl import Policy

        arm = Arm()
        for spec in args.policies:
            name, _, path = spec.partition("=")
            policies[name] = Policy(path, arm, ArmShape(arm))
            every[name] = Method(name, "mean", planner="policy")
    chosen = [every[name] for name in args.methods]
    has_cells = "cells" in extra.files  # the rooms' surfaces: with them, the arm running into the room is seen and is no catch
    out = Path(args.out) if args.out else file.parent / "videos"
    for i in (range(len(throws)) if args.throws is None else args.throws):
        throw = throws[i]
        kind, bounces = str(extra["kind"][i]), int(extra["bounces_before"][i])
        name = f"{kind}_{meta['split']}_{throw.key[1]}{args.tag}"
        cells = extra["cells"][int(extra["cell_first"][i]):int(extra["cell_first"][i] + extra["cell_count"][i])] if has_cells else None
        solid = file.with_name(file.stem + "_rooms") / f"{int(extra['room_id'][i])}.npz"  # the room itself, where the examples came with it
        geometry = dict(np.load(solid)) if solid.exists() else None
        caption = f"{meta['split']} throw {throw.key[1]}: {bounces} bounce{'' if bounces == 1 else 's'} before the first catch chance"
        results = render_throw(throw, chosen, json.loads(str(extra["scene"][i])), extra["room_points"][i], extra["room_normals"][i],
                               out / f"{name}.gif", caption, args.width, args.height, slow=args.slow, seed=args.seed,
                               still=out / f"{name}.png", cells=cells, policies=policies, geometry=geometry)
        told = []
        for method, result in zip(chosen, results):
            caught = bool(result["caught"] and not result["blocked"] and not result["touched"])
            key = f"result_{method.name}"
            same = "" if key not in extra.files else " (as in the test)" if caught == bool(extra[key][i]) else " (NOT as in the test)"
            told.append(f"{method.name} {'caught' if caught else 'missed'}{same}")
        print(f"{i:2d} {name}.gif  {(out / f'{name}.gif').stat().st_size / 1e6:.1f} MB  " + ", ".join(told), flush=True)


if __name__ == "__main__":
    main()
