"""Check prepared objects against the models they came from (catcher/trajectory/library.py).

    python scripts/check_object_library.py --source data/physxnet_sample --draw 12

For every fetched object it prepares the convex pieces again and measures how much of their surface
was invented by a hull (more than 2 cm from the model) and how much of the model was left out. It
prints the worst and, with --draw, saves pictures of the model next to its pieces, worst first.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from catcher.trajectory.library import fidelity, prepare

LIGHT = np.array([0.35, 0.5, 0.8]) / np.linalg.norm([0.35, 0.5, 0.8])


def show(ax, triangles: np.ndarray, colour: str, size: np.ndarray, title: str) -> None:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = 0.5 + 0.5 * np.abs(normals @ LIGHT)
    colours = shade[:, None] * np.array(matplotlib.colors.to_rgb(colour))
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colours, edgecolors=colours, linewidths=0.2))
    span = 1.05 * size.max()
    ax.set_xlim(-span / 2, span / 2), ax.set_ylim(-span / 2, span / 2), ax.set_zlim(size[2] / 2 - span / 2, size[2] / 2 + span / 2)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=16, azim=58)
    ax.set_axis_off()
    ax.set_title(title, fontsize=7, y=0.95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder made by scripts/fetch_physxnet.py")
    ap.add_argument("--draw", type=int, default=0, help="objects to draw, the least faithful first")
    ap.add_argument("--only", nargs="*", default=None, help="object ids to check, in place of all")
    ap.add_argument("--out", default="outputs/forms")
    args = ap.parse_args()
    source = Path(args.source)
    rows = []
    for row in map(json.loads, open(source / "annotations.jsonl")):
        if args.only and row["id"] not in args.only:
            continue
        mesh = np.load(source / "objects" / f"{row['id']}.npz")
        made = prepare(mesh["vertices"], mesh["faces"], mesh["face_part"], row["data"])
        if made is None:
            continue
        rows.append({"id": row["id"], "name": made["name"], "size": np.array(made["size"]), "mesh": made["mesh"], "faces": mesh["faces"],
                     "pieces": made["pieces"], **fidelity(made["mesh"], mesh["faces"], made["pieces"])})
    for key, label in (("invented", "surface invented by a hull"), ("missing", "model left out")):
        values = np.array([r[key] for r in rows])
        print(f"{label}: median {100 * np.median(values):.1f}% of an object's surface, mean {100 * values.mean():.1f}%, "
              f"over 10% in {int((values > 0.1).sum())} of {len(rows)} objects, over 25% in {int((values > 0.25).sum())}")
    rows.sort(key=lambda r: -(r["invented"] + r["missing"]))
    print("least faithful:")
    for r in rows[:15]:
        print(f"  {r['name'][:28]:28s} id {r['id']:>6s}  invented {100 * r['invented']:4.0f}%  left out {100 * r['missing']:4.0f}%  pieces {len(r['pieces']):3d}")
    if args.draw:
        chosen = rows[:args.draw]
        columns = 4
        lines = -(-len(chosen) // columns)
        fig = plt.figure(figsize=(5.2 * columns, 2.9 * lines + 0.4))
        for i, r in enumerate(chosen):
            keep = np.random.default_rng(0).permutation(len(r["faces"]))[:12000]  # enough of a big model to see it
            ax = fig.add_subplot(lines, 2 * columns, 2 * i + 1, projection="3d")
            show(ax, r["mesh"][r["faces"][keep]], "#8a8f98", r["size"], f"{r['name']} ({r['id']}): model\n" + " x ".join(f"{s:.2f}" for s in r["size"]) + " m")
            ax = fig.add_subplot(lines, 2 * columns, 2 * i + 2, projection="3d")
            show(ax, np.concatenate([v[f] for v, f in r["pieces"]]), "#c98a3c", r["size"],
                 f"its {len(r['pieces'])} pieces\ninvented {100 * r['invented']:.0f}%, left out {100 * r['missing']:.0f}%")
        fig.subplots_adjust(left=0, right=1, top=0.97, bottom=0.0, wspace=-0.2, hspace=0.05)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "library_check.png", dpi=100)
        print(f"saved {out / 'library_check.png'}")


if __name__ == "__main__":
    main()
