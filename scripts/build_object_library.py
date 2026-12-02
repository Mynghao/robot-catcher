"""Turn fetched PhysXNet objects into the convex solids scenes are built from (catcher/trajectory/library.py).

    python scripts/build_object_library.py --source data/physxnet_sample --out data/object_library_sample
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from catcher.trajectory.library import build_library


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder made by scripts/fetch_physxnet.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    started = time.time()
    counts = build_library(args.source, args.out, workers=args.workers)
    objects = json.loads((Path(args.out) / "library.json").read_text())["objects"]
    faces, before = np.array([o["faces"] for o in objects]), np.array([o["source_faces"] for o in objects])
    pieces = np.array([len(o["piece_part"]) for o in objects])
    print(f"{counts['objects']} objects ({counts['skipped']} left out as not for indoors, {counts['failed']} could not be prepared) "
          f"in {time.time() - started:.0f} s")
    print(f"faces per object: {int(np.median(before))} before, {int(np.median(faces))} after (most {faces.max()}); "
          f"pieces per object: median {int(np.median(pieces))}, most {pieces.max()}")
    print("stands:", dict(Counter(o["mount"] for o in objects)))
    print("materials:", dict(Counter(p["material"] for o in objects for p in o["parts"].values()).most_common()))


if __name__ == "__main__":
    main()
