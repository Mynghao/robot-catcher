"""Draw samples of the furniture forms (catcher/trajectory/forms.py), coloured by material.

    python scripts/render_forms.py --kinds chair table sofa --count 24
    python scripts/render_forms.py --library data/object_library_sample --count 48
    python scripts/render_forms.py --library data/object_library_sample --rooms 4

One image per kind goes to --out, each a grid of objects drawn from the builder as a scene would
draw them, each scaled to fill its cell and titled with the form it chose and its size.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from catcher.trajectory import forms
from catcher.trajectory.furnished import Parts
from catcher.trajectory.library import Library

COLOURS = {"hardwood": "#9c6b3f", "plywood": "#cfa66e", "laminate": "#e0cfa8", "wicker": "#b8893f", "steel": "#7f8b96",
           "sheet_metal": "#a9b4be", "hard_plastic": "#6fa8dc", "glass": "#bfe6ee", "stone": "#5d6166",
           "upholstery": "#3f8f79", "leather": "#5a3526", "mesh_fabric": "#2f3640", "solid_rubber": "#3b3b3b",
           "ceramic": "#e9e4d8", "foliage": "#4c9a2a", "cork": "#c8a27a", "paper_shade": "#f3e9c6", "cardboard": "#b5905f",
           "pillow": "#d9d2e9", "mattress": "#cfd8dc", "concrete": "#9a9a96", "brick": "#a5553f", "tile": "#d8dde0",
           "drywall": "#ece8df", "vinyl": "#c9c2a8", "carpet": "#8d7f9c", "rubber_mat": "#4a4a4a", "acoustic_tile": "#f2f2ee",
           "rug": "#9c4f5f", "curtain": "#b8a1c9", "foam": "#e3d9a8", "inflated_rubber": "#d9534f", "trampoline": "#2b6cb0"}
LIGHT = np.array([0.35, 0.5, 0.8]) / np.linalg.norm([0.35, 0.5, 0.8])
TILE = 0.1  # metres


def faces_of(parts: Parts):
    """Every flat face as (corners (k, 3), outward normal, material name)."""
    for p in parts.panels:
        # In tiles, so that matplotlib, which draws whole polygons back to front, gets big faces in the right order.
        nu, nv = (max(1, int(np.ceil(2 * h / TILE))) for h in p.half_extents)
        for i in range(nu):
            for j in range(nv):
                a0, a1 = (2 * i / nu - 1) * p.half_extents[0], (2 * (i + 1) / nu - 1) * p.half_extents[0]
                b0, b1 = (2 * j / nv - 1) * p.half_extents[1], (2 * (j + 1) / nv - 1) * p.half_extents[1]
                yield (np.array([p.center + a * p.u + b * p.v for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]), p.normal,
                       p.material.name)
    for m in parts.meshes:
        normals, _ = m.face_normals_and_areas()
        for triangle, normal in zip(m.triangles, normals):
            yield triangle, normal, m.material.name


def draw(ax, parts: Parts, size: tuple) -> set:
    span = 1.05 * max(2 * size[0], 2 * size[1], size[3])  # each object fills its cell; its title gives its size
    polygons, colours, used = [], [], set()
    for corners, normal, name in faces_of(parts):
        shade = 0.55 + 0.45 * abs(float(normal @ LIGHT))
        polygons.append(corners)
        colours.append((*(shade * np.array(matplotlib.colors.to_rgb(COLOURS.get(name, "#cc3333")))), 0.55 if name == "glass" else 1.0))
        used.add(name)
    ax.add_collection3d(Poly3DCollection(polygons, facecolors=colours, edgecolors=colours, linewidths=0.3))
    ax.set_xlim(-span / 2, span / 2), ax.set_ylim(-span / 2, span / 2), ax.set_zlim(size[3] / 2 - span / 2, size[3] / 2 + span / 2)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=16, azim=58)
    ax.set_axis_off()
    return used


def draw_rooms(args, library: Library, out: Path) -> None:
    """Whole rooms, seen from above one corner, without their ceiling and the two walls nearest the eye."""
    from catcher.trajectory.rooms import Catalog, sample_room

    catalog = Catalog(library)
    columns = min(args.rooms, 2)
    rows = -(-args.rooms // columns)
    fig = plt.figure(figsize=(8.5 * columns, 6.5 * rows + 0.6))
    used = set()
    for i in range(args.rooms):
        scene = sample_room(np.random.default_rng([args.seed, i]), catalog, args.variant)
        ax = fig.add_subplot(rows, columns, i + 1, projection="3d")
        local = Parts("room")  # the room in its own frame, so its walls run along the axes
        eye = np.array([1.0, 1.0, 0.0])
        for panel in scene.room.panels:
            centre, normal = scene.to_local(panel.center), scene.to_local(panel.center + panel.normal) - scene.to_local(panel.center)
            if panel.name == "ceiling" or (panel.name.startswith("wall") and centre @ eye > 0.1):  # between the eye and the room
                continue
            local.panels.append(type(panel)(panel.name, centre, normal, scene.to_local(panel.center + panel.u) - centre,
                                            panel.half_extents, panel.material))
        for mesh in scene.room.meshes:
            if not mesh.name.startswith("ceiling") and not (mesh.name.startswith("wall") and scene.to_local(mesh.vertices).mean(0) @ eye > 0.1):
                local.meshes.append(type(mesh)(mesh.name, scene.to_local(mesh.vertices), mesh.faces, mesh.material))
        span = max(scene.width, scene.depth)
        used |= draw(ax, local, (span / 2, span / 2, 0.0, 0.6 * span))
        ax.view_init(elev=38, azim=52)
        things = [o["kind"] for o in scene.objects if "yaw" in o]
        ax.set_title(f"{scene.width:.1f} x {scene.depth:.1f} x {scene.height:.1f} m, {len(things)} things:\n" +
                     ", ".join(things[:9]) + (" ..." if len(things) > 9 else ""), fontsize=9, y=0.96)
    fig.legend(handles=[Patch(color=COLOURS[name], label=name.replace("_", " ")) for name in COLOURS if name in used],
               loc="lower center", ncol=min(len(used), 10), fontsize=9, frameon=False)
    fig.suptitle(f"{args.rooms} {args.variant} rooms of the second version (seed {args.seed}), coloured by material", fontsize=12)
    fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0.06, wspace=-0.05, hspace=0.02)
    name = out / f"rooms_{args.variant}.png"
    fig.savefig(name, dpi=100)
    plt.close(fig)
    print(f"saved {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=list(forms.FORMS), choices=list(forms.FORMS))
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--columns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/forms")
    ap.add_argument("--library", default=None, help="draw objects of this prepared library (catcher/trajectory/library.py) instead")
    ap.add_argument("--first", type=int, default=0, help="with --library: the first object to draw")
    ap.add_argument("--rooms", type=int, default=0, help="with --library: draw this many whole rooms (catcher/trajectory/rooms.py) instead")
    ap.add_argument("--variant", default="standard", help="with --rooms: the kind of room")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    library = Library(args.library) if args.library else None
    if args.rooms:
        draw_rooms(args, library, out)
        return
    for kind in ["library"] if library else args.kinds:
        rng = np.random.default_rng(args.seed)
        pick = lambda role, weights: forms.sample_material(rng, forms._choice(rng, weights))  # noqa: E731
        made = []
        for i in range(args.count):
            parts = Parts(f"{kind}_{i}")
            if library:
                if args.first + i >= len(library.objects):
                    break
                size = library.build(args.first + i, parts, rng, pick, 3.0)
                size = (size[0], size[1], 0.0, size[3] - size[2], size[4])
                entry = library.objects[args.first + i]
                parts.move(np.eye(3), np.array([0.0, 0.0, -forms.corners(parts)[:, 2].min()]))
                parts.form = {"name": entry["name"], "stands": entry["mount"], "faces": f"{entry['faces']} faces"}
            else:
                size = forms.FORMS[kind](parts, rng, pick, 3.0)
            made.append((parts, size))
        rows = -(-len(made) // args.columns)
        fig = plt.figure(figsize=(2.6 * args.columns, 2.7 * rows + 0.6))
        used = set()
        for i, (parts, size) in enumerate(made):
            ax = fig.add_subplot(rows, args.columns, i + 1, projection="3d")
            used |= draw(ax, parts, size)
            label = ", ".join(str(v) if not isinstance(v, bool) else k for k, v in parts.form.items() if v is not False and k != "padded")
            ax.set_title(f"{label}\n{2 * size[0]:.2f} x {2 * size[1]:.2f} x {size[3]:.2f} m", fontsize=7, y=0.93)
        fig.legend(handles=[Patch(color=COLOURS[name], label=name.replace("_", " ")) for name in COLOURS if name in used],
                   loc="lower center", ncol=len(used), fontsize=9, frameon=False)
        title = f"{args.library}: objects {args.first} to {args.first + len(made) - 1}" if library else \
            f"{kind}: {args.count} draws from one builder (seed {args.seed})"
        fig.suptitle(f"{title}, coloured by material", fontsize=12)
        fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.04, wspace=-0.15, hspace=-0.05)
        name = f"library_{args.first:05d}.png" if library else f"{kind}.png"
        fig.savefig(out / name, dpi=110)
        plt.close(fig)
        print(f"saved {out / name}")


if __name__ == "__main__":
    main()
