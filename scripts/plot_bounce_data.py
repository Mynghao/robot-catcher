"""Plot random scenes from a bounce dataset with a few of their throws.

    python scripts/plot_bounce_data.py [--data data/bounce_e05] [--out outputs/trajectory/bounce_scenes.png]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED = "#222222", "#6d6b63"
BEFORE, AFTER, SHELL, OBJECT = "#2a78d6", "#eb6834", "#c9c7bf", "#55534c"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bounce_e05")
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--throws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/trajectory/bounce_scenes.png")
    args = ap.parse_args()

    root = Path(args.data)
    data = np.load(root / "trajectories.npz")
    names = data["surface_names"].tolist()
    rng = np.random.default_rng(args.seed)
    # Prefer scenes with objects, since they're the interesting ones.
    room_ids = rng.permutation(np.unique(data["room_id"]))
    chosen = [r for r in room_ids if json.loads(str(np.load(root / "rooms" / f"room_{r:04d}.npz")["objects_json"]))][:args.scenes]
    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    fig = plt.figure(figsize=(5.2 * cols, 4.6 * rows))
    dt = float(data["times"][1] - data["times"][0])
    for k, room_id in enumerate(chosen):
        room = np.load(root / "rooms" / f"room_{room_id:04d}.npz")
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        points, kind = room["points"], room["point_type"]
        shell = kind < names.index("sphere")
        ax.scatter(*points[shell][::6].T, s=1, color=SHELL, alpha=0.5)
        ax.scatter(*points[~shell].T, s=2, color=OBJECT, alpha=0.6)
        throws = rng.permutation(np.flatnonzero(data["room_id"] == room_id))[:args.throws]
        hit = []
        for i in throws:
            pos = data["positions"][i]
            split = int(np.ceil(data["bounce_time"][i] / dt))
            before = np.vstack([pos[:split], data["bounce_position"][i]])
            after = np.vstack([data["bounce_position"][i], pos[split:]])
            ax.plot(*before.T, color=BEFORE, lw=1.8)
            ax.plot(*after.T, color=AFTER, lw=1.8)
            ax.scatter(*data["bounce_position"][i], color="white", edgecolors=INK, s=28, zorder=5, depthshade=False)
            hit.append(names[data["surface_type"][i]])
        objects = [o["kind"] for o in json.loads(str(room["objects_json"]))]
        ax.set_title(f"scene {room_id}: {', '.join(objects)}\nhits: {', '.join(hit)}", fontsize=8, color=INK)
        ax.set_box_aspect(np.ptp(points, axis=0))
        ax.tick_params(labelsize=6, colors=MUTED)
        ax.view_init(elev=28, azim=-60 + 25 * k)
    handles = [plt.Line2D([], [], color=BEFORE, lw=2, label="Before the bounce"),
               plt.Line2D([], [], color=AFTER, lw=2, label="After the bounce"),
               plt.Line2D([], [], marker="o", color="white", markeredgecolor=INK, lw=0, label="Bounce point"),
               plt.Line2D([], [], marker="o", color=OBJECT, lw=0, ms=4, label="Point cloud: objects"),
               plt.Line2D([], [], marker="o", color=SHELL, lw=0, ms=4, label="Point cloud: room (thinned)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Single-bounce throws, elasticity 0.5", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
