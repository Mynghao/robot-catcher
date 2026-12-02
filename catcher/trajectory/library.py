"""Real objects for furnished rooms: PhysXNet models turned into solids the simulator can use.

A PhysXNet object (scripts/fetch_physxnet.py) is a triangle mesh of tens of thousands of faces,
in parts that each name a material. The simulator wants few faces and closed convex solids, which
it can also test a point against. So each object is cut into its connected pieces, and each piece
is replaced by its convex hull, cut in two wherever the hull bridges empty space and a cut gets rid
of it: the legs and rails of a frame come apart, and a bent tube becomes straight lengths. A solid
with things inside it stays one clean solid, and a one-piece bowl or shell comes out filled, which
a ball outside it cannot tell.

An object is then stood on the floor at its real size, facing +y like furnished.py's objects, and
every part gets one of our materials (forms.MATERIALS) from the name PhysXNet gives its own.

`build_library` does this for a folder of fetched objects and writes library.npz and library.json;
`Library` reads them back and adds an object to a furnished.Parts.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .furnished import EMBED, Parts

WELD = 0.0005  # metres: vertices closer than this are one
TINY = 0.015  # pieces smaller than this across are left out: below what a scan resolves
LOOSE = 0.015  # a hull may stand this far off the surface it wraps
LOOSE_SHARE = 0.2  # of a hull's surface that may be that far off before a cut is tried
GAIN = 0.8  # a cut must leave less hull than this share of what there was
MAX_DEPTH = 7  # cuts in a row
MAX_PIECES = 96
PROBES = 240  # points on a hull, and twenty times as many on the mesh, used to tell how loosely it fits
THIN = 0.004  # sheets are given this thickness
MOST_CORNERS = 120  # points hull() will take


def _directions(count: int = 64) -> np.ndarray:
    i = np.arange(count) + 0.5
    polar, turn = np.arccos(1 - 2 * i / count), np.pi * (1 + 5**0.5) * i
    sphere = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    return np.concatenate([sphere, np.eye(3), -np.eye(3)])


DIRECTIONS = _directions()


def hull(points: np.ndarray, tol: float = 1e-6):
    """The convex hull of a few points (n, 3), by trying every plane through three of them.

    Returns (vertices, faces, normals, offsets): triangles counter-clockwise seen from outside, and
    one outward plane per flat side, with normals @ p <= offsets inside. None if the points are flat.
    """
    points = np.unique(np.asarray(points, dtype=float).round(7), axis=0)
    if len(points) < 4:
        return None
    if len(points) > MOST_CORNERS:  # every plane through three of them is tried: memory grows with the fourth power
        raise ValueError(f"hull is for at most {MOST_CORNERS} points, not {len(points)}; _wrap picks the outermost first")
    triples = np.array(list(combinations(range(len(points)), 3)))
    a, b, c = (points[triples[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-12
    triples, a, normal = triples[keep], a[keep], normal[keep] / length[keep, None]
    side = normal @ points.T - (normal * a).sum(1)[:, None]
    above, below = (side > tol).any(1), (side < -tol).any(1)
    if not (above | below).any():
        return None  # everything in one plane
    outer = ~(above & below)
    normal, a = np.where(above[outer, None], -normal[outer], normal[outer]), a[outer]
    offset = (normal * a).sum(1)
    planes: list[tuple[np.ndarray, float]] = []
    for n, d in zip(normal, offset):  # one plane per flat side, however many triples lie in it
        if not any(n @ m > 1 - 1e-9 and abs(d - e) < 1e-7 for m, e in planes):
            planes.append((n, d))
    faces = []
    for n, d in planes:
        on = np.flatnonzero(np.abs(points @ n - d) < 10 * tol)
        u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        flat = np.stack([(points[on] - points[on[0]]) @ u, (points[on] - points[on[0]]) @ np.cross(n, u)], axis=1)
        ring = _polygon(flat)
        faces += [[on[ring[0]], on[ring[i]], on[ring[i + 1]]] for i in range(1, len(ring) - 1)]
    faces = np.array(faces)
    used, faces = np.unique(faces, return_inverse=True)
    return points[used], faces.reshape(-1, 3), np.array([n for n, _ in planes]), np.array([d for _, d in planes])


def _polygon(flat: np.ndarray) -> list[int]:
    """Corners of the convex polygon around points (k, 2), counter-clockwise, without those along an edge."""
    order = np.lexsort((flat[:, 1], flat[:, 0]))

    def chain(indices):
        out: list[int] = []
        for i in indices:
            while len(out) >= 2:
                (ax, ay), (bx, by) = flat[out[-1]] - flat[out[-2]], flat[i] - flat[out[-2]]
                if ax * by - ay * bx > 1e-14:
                    break
                out.pop()
            out.append(int(i))
        return out

    lower, upper = chain(order), chain(order[::-1])
    return lower[:-1] + upper[:-1]


def _components(faces: np.ndarray, count: int) -> np.ndarray:
    """For each face, a number shared by the faces it is joined to through vertices."""
    parent = np.arange(count)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        low = min(ra, rb, rc)
        parent[ra] = parent[rb] = parent[rc] = low
    roots = np.array([find(i) for i in faces[:, 0].tolist()])
    return np.unique(roots, return_inverse=True)[1]


def _scatter(triangles: np.ndarray, area: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """`count` points spread evenly, by area, over triangles (F, 3, 3)."""
    which = rng.choice(len(triangles), size=count, p=area / area.sum())
    a, b = rng.random(count), rng.random(count)
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = triangles[which]
    return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])


def _volume(made) -> float:
    vertices, faces = made[0], made[1]
    a, b, c = (vertices[faces[:, i]] - vertices.mean(0) for i in range(3))
    return float(np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))).sum() / 6)


def _bridges(made, corners: np.ndarray, area: np.ndarray, rng: np.random.Generator) -> bool:
    """Whether a hull has much surface where the mesh it wraps (triangles `corners`) has none:
    across the inside of a bend, or between the legs of a frame."""
    on_mesh = _scatter(corners, area, 20 * PROBES, rng)
    skin = made[0][made[1]]
    skin_area = 0.5 * np.linalg.norm(np.cross(skin[:, 1] - skin[:, 0], skin[:, 2] - skin[:, 0]), axis=1)
    on_hull = _scatter(skin, skin_area, PROBES, rng)
    gap = np.sqrt(((on_hull[:, None, :] - on_mesh[None, :, :]) ** 2).sum(-1).min(1))
    return bool((gap > LOOSE + np.sqrt(area.sum() / len(on_mesh))).mean() > LOOSE_SHARE)


def _best_cut(points: np.ndarray, faces: np.ndarray, rows: np.ndarray, centre: np.ndarray, area: np.ndarray):
    """The two sets of faces to try cutting a piece into, or None if it can't be cut.

    Cuts are tried across the piece's own axes and the model's, each at the widest empty gap (which
    parts the legs of a frame without cutting through any) and at the middle of the surface. The
    one whose two sides fit in the smallest boxes is taken.
    """
    weight = area[rows] / area[rows].sum()
    spread = (centre[rows] - weight @ centre[rows]) * np.sqrt(weight)[:, None]
    axes = np.concatenate([np.eye(3), np.linalg.svd(spread, full_matrices=False)[2]])
    low, high = points[faces[rows]].min(1), points[faces[rows]].max(1)
    tried = []
    for axis in axes:
        along = centre[rows] @ axis
        order = np.argsort(along)
        steps = np.diff(along[order])
        places = {int(np.searchsorted(np.cumsum(weight[order]), 0.5))}
        if len(steps) and steps.max() > 0.01:
            places.add(int(steps.argmax()) + 1)
        for place in places:
            if not 4 <= place <= len(rows) - 4:
                continue
            sides = order[:place], order[place:]
            # A quick stand-in for the hull left over: the boxes around the two sides.
            boxes = sum(float(np.prod(high[side].max(0) - low[side].min(0) + THIN)) for side in sides)
            tried.append((boxes, rows[sides[0]], rows[sides[1]]))
    if not tried:
        return None
    _, left, right = min(tried, key=lambda t: t[0])
    return left, right


def _wrap(points: np.ndarray):
    """The hull of the points that reach furthest in each of DIRECTIONS: at most 70 corners, and
    exact for a box. A flat set is thickened to THIN first."""
    reach = points[np.unique((points @ DIRECTIONS.T).argmax(0))]
    made = hull(reach)
    if made is None and len(reach) >= 3:
        centred = points - points.mean(0)
        along, across, normal = np.linalg.svd(centred, full_matrices=False)[2]
        if np.abs(centred @ normal).max() < THIN:
            # Only the corners of its outline, each once above and once below; of a round one, every few.
            outline = reach[_polygon(np.stack([reach @ along, reach @ across], axis=1))]
            outline = outline[np.unique(np.linspace(0, len(outline) - 1, min(len(outline), 32)).round().astype(int))]
            made = hull(np.concatenate([outline + THIN / 2 * normal, outline - THIN / 2 * normal]))
    return made


def convex_pieces(vertices: np.ndarray, faces: np.ndarray, max_pieces: int = MAX_PIECES) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convex solids (vertices, faces) that together stand in for a mesh given in metres."""
    welded, index = np.unique((vertices / WELD).round().astype(np.int64), axis=0, return_inverse=True)
    points = welded * WELD
    faces = index.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    if not len(faces):
        return []
    corners = points[faces]
    centre = corners.mean(1)
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    label = _components(faces, len(points))
    rng = np.random.default_rng(len(faces))  # the same cuts every time
    # Models can have thousands of loose bits (leaves, screws): only the biggest are worth a solid.
    order = np.argsort(label, kind="stable")
    starts = np.flatnonzero(np.diff(label[order], prepend=-1))
    across = np.linalg.norm(np.maximum.reduceat(corners.max(1)[order], starts) - np.minimum.reduceat(corners.min(1)[order], starts), axis=1)
    groups = np.split(order, starts[1:])

    def solids(rows: np.ndarray, depth: int) -> list:
        """The hulls a set of faces is best stood for by: its own, or those of its two halves if cutting
        it, and them in turn, leaves less than GAIN of the hull there was. A frame comes apart that
        way, often only at the second cut; a solid with things inside it loses nothing and stays whole."""
        own = points[np.unique(faces[rows])]
        if np.linalg.norm(own.max(0) - own.min(0)) < TINY:
            return []
        made = _wrap(own)
        if made is None:
            return []
        if depth < MAX_DEPTH and len(rows) >= 8 and area[rows].sum() > 0 and _bridges(made, corners[rows], area[rows], rng):
            cut = _best_cut(points, faces, rows, centre, area)
            if cut is not None:
                halves = solids(cut[0], depth + 1) + solids(cut[1], depth + 1)
                if halves and sum(_volume(h) for h in halves) < GAIN * _volume(made):
                    return halves
        return [made]

    found = [made for k in np.argsort(-across)[:6 * max_pieces] if across[k] >= TINY for made in solids(groups[k], 0)]
    # A piece wholly inside another is modelling debris that nothing can touch.
    found.sort(key=lambda piece: -np.prod(piece[0].max(0) - piece[0].min(0) + THIN))
    found = found[:2 * max_pieces]

    def within(i: int, j: int) -> bool:
        return bool((found[i][0] @ found[j][2].T <= found[j][3] + 1e-6).all())

    kept = [found[i] for i in range(len(found))
            if not any(j != i and within(i, j) and not (within(j, i) and j > i) for j in range(len(found)))]
    return [(v, f) for v, f, _, _ in kept[:max_pieces]]


# ---------------------------------------------------------------- materials, sizes, where it stands

# PhysXNet's own material names are free text; these words, tried in order, cover nearly all of them.
MATERIAL_WORDS = (
    (("foam", "cushion", "upholster", "padding", "padded", "sponge"), "upholstery"), (("leather",), "leather"),
    (("mesh",), "mesh_fabric"), (("pillow", "down", "feather"), "pillow"),
    (("fabric", "cloth", "textile", "cotton", "wool", "felt", "canvas", "polyester", "linen", "velvet", "nylon"), "upholstery"),
    (("mattress",), "mattress"), (("rubber", "silicone"), "solid_rubber"), (("cork",), "cork"),
    (("cardboard",), "cardboard"), (("paper",), "paper_shade"),
    (("leaf", "leaves", "plant", "foliage", "organic", "flower", "soil", "moss", "grass"), "foliage"),
    (("wicker", "rattan", "bamboo", "straw"), "wicker"), (("plywood", "mdf", "particle", "fiberboard", "chipboard"), "plywood"),
    (("laminate",), "laminate"), (("wood", "oak", "pine", "timber", "walnut", "maple"), "hardwood"),
    (("glass", "crystal"), "glass"), (("ceramic", "porcelain", "clay", "terracotta"), "ceramic"),
    (("stone", "marble", "granite", "concrete", "cement"), "stone"),
    (("sheet metal", "tin", "aluminum", "aluminium"), "sheet_metal"),
    (("steel", "metal", "iron", "brass", "copper", "chrome", "bronze", "zinc"), "steel"),
    (("plastic", "abs", "acrylic", "pvc", "polycarbonate", "resin", "vinyl", "polypropylene", "polymer"), "hard_plastic"),
)


def our_material(name: str, youngs_gpa: float | None = None) -> str:
    """The forms.MATERIALS entry for a PhysXNet material name; by stiffness when no word is known."""
    text = str(name).lower()
    for words, ours in MATERIAL_WORDS:
        if any(word in text for word in words):
            return ours
    if youngs_gpa is None:
        return "hard_plastic"
    return "steel" if youngs_gpa >= 50 else "hard_plastic" if youngs_gpa >= 1 else "upholstery"


HANGING = ("pendant", "chandelier", "ceiling", "hanging")
ON_WALL = ("wall ", "wall-", "mirror", "picture", "painting", "poster", "whiteboard")
AGAINST_WALL = ("cabinet", "bookshelf", "shelf", "wardrobe", "dresser", "bed", "sofa", "desk", "refrigerator", "fridge",
                "dishwasher", "washing", "locker", "nightstand", "piano", "radiator", "sink", "toilet", "bench")
ON_FURNITURE = ("lamp", "monitor", "display", "laptop", "keyboard", "microwave", "printer", "television", "tv", "toaster",
                "kettle", "speaker", "clock", "vase", "bowl", "mug", "bottle", "faucet")  # whatever their size
ON_FLOOR = ("floor lamp", "table", "chair", "stool", "cabinet", "bench", "ottoman", "desk", "shelf", "sofa", "bed", "trash",
            "bin", "basket", "stand", "cart", "ladder", "crib", "dresser", "wardrobe")  # however small
ON_TOP = 0.5  # metres: other things no bigger than this in any direction go on a table or shelf when one is free
NOT_INDOORS = ("street", "outdoor", "garden", "sword", "combat", "dagger", "rifle", "pistol", "gun", "weapon", "grenade")


def mount_of(name: str, size: np.ndarray) -> str:
    """Where a thing goes, in furnished.py's terms, with "top" for things that sit on furniture."""
    text = f"{name.lower()} "
    if any(word in text for word in HANGING):
        return "ceiling"
    if any(word in text for word in ON_WALL):
        return "wall"
    furniture = any(word in text for word in ON_FLOOR) and not text.strip().endswith(("table lamp", "desk lamp", "table clock"))
    if not furniture and (size.max() <= ON_TOP or (any(word in text.split() for word in ON_FURNITURE) and size.max() <= 0.9)):
        return "top"
    return "wallside" if any(word in text for word in AGAINST_WALL) else "floor"


def real_scale(extent: np.ndarray, dimension: str) -> float:
    """Metres per mesh unit. PhysXNet gives a typical size for the kind of thing, "width*depth*height"
    in cm, not this model's own (a laptop's is the closed one, of a model that stands open). Each
    side gives a scale; one more than twice off the middle one is left out, and the rest are averaged."""
    try:
        wide, deep, high = (float(x) / 100 for x in str(dimension).split("*"))
    except ValueError:
        return 1.0
    level = np.sort(extent[:2])
    ratios = np.array([min(wide, deep) / level[0], max(wide, deep) / level[1], high / extent[2]])
    middle = np.median(ratios)
    agree = ratios[(ratios > middle / 2) & (ratios < middle * 2)]
    return float(np.exp(np.log(agree).mean()))


UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # the models' y is up and they face -z


def prepare(vertices: np.ndarray, faces: np.ndarray, face_part: np.ndarray, annotation: dict) -> dict | None:
    """One fetched object as convex pieces at real size, standing at the origin, or None if nothing is left of it."""
    turned = np.asarray(vertices, dtype=float) @ UPRIGHT.T
    turned = turned * real_scale(turned.max(0) - turned.min(0), annotation.get("dimension", ""))
    low, high = turned.min(0), turned.max(0)
    turned = turned - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
    name = " ".join(str(annotation.get("object_name", "")).lower().replace("_", " ").split())
    if any(word in f"{name} {str(annotation.get('category', '')).lower()}" for word in NOT_INDOORS):
        return None
    described = {int(p["label"]): p for p in annotation.get("parts", [])}
    labels = [int(x) for x in np.unique(face_part)]
    pieces, piece_part = [], []
    for label in labels:
        made = convex_pieces(turned, faces[face_part == label])
        pieces += made
        piece_part += [label] * len(made)
    if not pieces:
        return None
    if len(pieces) > MAX_PIECES:  # the biggest pieces of the whole object
        order = np.argsort([-np.prod(v.max(0) - v.min(0) + THIN) for v, _ in pieces])[:MAX_PIECES]
        pieces, piece_part = [pieces[i] for i in order], [piece_part[i] for i in order]
    reach = np.concatenate([v for v, _ in pieces])
    low, high = reach.min(0), reach.max(0)
    shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    pieces = [(v - shift, f) for v, f in pieces]
    size = high - low
    parts, taken = {}, set()
    for label in sorted(set(piece_part)):
        p = described.get(label, {})
        stiffness = p.get("Young's Modulus (GPa)")
        part_name = "".join(ch if ch.isalnum() else " " for ch in str(p.get("name", "part")).lower()).split() or ["part"]
        part_name = " ".join(part_name)
        if part_name in taken:  # two parts of one name are still two pieces of material
            part_name = f"{part_name} {label}"
        taken.add(part_name)
        parts[label] = {"name": part_name,
                        "source_material": str(p.get("material", "")),
                        "material": our_material(p.get("material", ""), stiffness if isinstance(stiffness, (int, float)) else None)}
    return {"name": name, "category": str(annotation.get("category", "")), "size": size.tolist(), "mount": mount_of(name, size),
            "parts": parts, "pieces": pieces, "piece_part": piece_part, "mesh": turned - shift}  # the model itself, where its pieces stand


def fidelity(mesh: np.ndarray, faces: np.ndarray, pieces: list, probes: int = 3000, within: float = 0.02, seed: int = 0) -> dict:
    """How far a prepared object (prepare's "pieces") is from the model it stands for (its "mesh").

    invented: the share of the pieces' surface that is more than `within` metres from any of the
    model's, which is surface a hull put where there was none. missing: the share of the model's
    surface more than `within` outside every piece, which is model that was left out.
    """
    rng = np.random.default_rng(seed)
    corners = mesh[faces]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    keep = area > 0
    # Enough points on the model to lie about 7 mm apart, so that a gap is the hull's doing and not theirs.
    dense = int(np.clip(area[keep].sum() / 0.007**2, probes, 60_000))
    spacing = float(np.sqrt(area[keep].sum() / dense))
    cloud = _scatter(corners[keep], area[keep], dense, rng)
    on_model = cloud[:probes]
    skin = np.concatenate([v[f] for v, f in pieces])
    skin_area = 0.5 * np.linalg.norm(np.cross(skin[:, 1] - skin[:, 0], skin[:, 2] - skin[:, 0]), axis=1)
    on_pieces = _scatter(skin, skin_area, probes, rng)
    gap = np.concatenate([np.sqrt(((part[:, None, :] - cloud[None, :, :]) ** 2).sum(-1).min(1)) for part in np.array_split(on_pieces, 12)])
    gap = (gap - spacing).clip(min=0)
    outside = np.full(probes, np.inf)
    for v, _ in pieces:
        made = hull(v)
        if made is not None:
            outside = np.minimum(outside, (on_model @ made[2].T - made[3]).max(1))
    return {"invented": float((gap > within).mean()), "missing": float((outside > within).mean()),
            "invented_cm": float(100 * np.quantile(gap, 0.95)), "missing_cm": float(100 * np.quantile(outside.clip(min=0), 0.95))}


def _prepare_file(job):
    path, annotation = job
    mesh = np.load(path)
    try:
        made = prepare(mesh["vertices"], mesh["faces"], mesh["face_part"], annotation)
    except Exception as error:  # one model that can't be prepared must not cost the other thousands
        return None, int(len(mesh["faces"])), f"{type(error).__name__}: {error}"
    if made is not None:
        del made["mesh"]  # only for checking, and big
    return made, int(len(mesh["faces"])), None


def build_library(source: Path | str, out: Path | str, log=print, workers: int = 1) -> dict:
    """Prepare every object fetched into `source` and write `out`/library.npz and library.json."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    entries, vertices, faces, vertex_start, face_start, piece_start = [], [], [], [0], [0], [0]
    skipped = 0
    common: dict[str, int] = {}  # how many models of each name the whole of PhysXNet has, or else those fetched
    everything = source / "annotations_all.jsonl"
    with open(everything if everything.exists() else source / "annotations.jsonl") as lines:
        for row in map(json.loads, lines):
            name = " ".join(str(row["data"].get("object_name", "")).lower().replace("_", " ").split())
            common[name] = common.get(name, 0) + 1
    rows = [row for row in map(json.loads, open(source / "annotations.jsonl")) if (source / "objects" / f"{row['id']}.npz").exists()]
    jobs = [(source / "objects" / f"{row['id']}.npz", row["data"]) for row in rows]
    if workers > 1:
        from multiprocessing import get_context
        pool = get_context("spawn").Pool(workers)
        results = pool.imap(_prepare_file, jobs, chunksize=4)
    else:
        pool, results = None, map(_prepare_file, jobs)
    failed = []
    for row, (made, source_faces, error) in zip(rows, results):
        if error is not None:
            failed.append(row["id"])
            log(f"  object {row['id']} could not be prepared: {error}")
            continue
        if made is None:
            skipped += 1
            continue
        for v, f in made["pieces"]:
            vertices.append(v.astype(np.float32)), faces.append(f.astype(np.int32))
            vertex_start.append(vertex_start[-1] + len(v)), face_start.append(face_start[-1] + len(f))
        piece_start.append(piece_start[-1] + len(made["pieces"]))
        entries.append({"id": row["id"], "name": made["name"], "name_count": common.get(made["name"], 1),
                        "category": made["category"], "size": made["size"],
                        "mount": made["mount"], "parts": {str(k): v for k, v in made["parts"].items()},
                        "piece_part": made["piece_part"], "source_faces": source_faces,
                        "faces": int(sum(len(f) for _, f in made["pieces"]))})
        if len(entries) % 50 == 0:
            log(f"  {len(entries)} objects")
    if pool is not None:
        pool.close()
    np.savez_compressed(out / "library.npz", vertices=np.concatenate(vertices), faces=np.concatenate(faces),
                        vertex_start=np.array(vertex_start), face_start=np.array(face_start), piece_start=np.array(piece_start))
    (out / "library.json").write_text(json.dumps({"objects": entries, "skipped": skipped, "failed": failed}, indent=1))
    return {"objects": len(entries), "skipped": skipped, "failed": len(failed)}


class Library:
    """Prepared objects, ready to be put in a scene."""

    def __init__(self, root: Path | str):
        root = Path(root)
        self.objects = json.loads((root / "library.json").read_text())["objects"]
        arrays = np.load(root / "library.npz")
        self._arrays = {key: arrays[key] for key in arrays.files}
        self.by_name: dict[str, list[int]] = {}
        for i, entry in enumerate(self.objects):
            self.by_name.setdefault(entry["name"], []).append(i)

    def pieces(self, index: int) -> list[tuple[np.ndarray, np.ndarray]]:
        a = self._arrays
        out = []
        for piece in range(a["piece_start"][index], a["piece_start"][index + 1]):
            out.append((a["vertices"][a["vertex_start"][piece]:a["vertex_start"][piece + 1]].astype(float),
                        a["faces"][a["face_start"][piece]:a["face_start"][piece + 1]]))
        return out

    def build(self, index: int, parts: Parts, rng: np.random.Generator, pick, height: float) -> tuple:
        """Add object `index` to `parts`, as a furnished.py builder would: a thing that hangs is built
        downward from z = 0, one on a wall at some height up it, and anything else stands on z = 0,
        sunk EMBED into what is under it. Its mount can also be "top": a small thing for a table or shelf."""
        entry = self.objects[index]
        made = {label: pick(part["name"], {part["material"]: 1.0}) for label, part in entry["parts"].items()}
        half_x, half_y, high = entry["size"][0] / 2, entry["size"][1] / 2, entry["size"][2]
        mount = entry["mount"]
        if mount == "wall" and high > height - 0.8:  # too tall to hang: it stands against the wall
            mount = "wallside"
        lift = {"ceiling": EMBED - high, "wall": float(rng.uniform(0.6, max(0.65, min(1.6, height - high - 0.1))))}.get(mount, -EMBED)
        for number, ((v, f), label) in enumerate(zip(self.pieces(index), entry["piece_part"])):
            parts.mesh(f"{entry['parts'][str(label)]['name']} {number}", v + [0.0, 0.0, lift], f, made[str(label)])
        parts.form = {"source": "physxnet", "id": entry["id"], "name": entry["name"]}
        if mount == "ceiling":
            return half_x, half_y, -high, 0.0, mount
        return (half_x, half_y, lift, lift + high, mount) if mount == "wall" else (half_x, half_y, 0.0, high - EMBED, mount)
