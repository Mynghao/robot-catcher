"""Furnished rooms: everyday objects whose bounce depends on what they are made of.

A scene is a room (random size, rotated about z, robot inside) with a floor, walls and a ceiling
of some building material, sometimes an alcove, a cut-off corner or a sloped ceiling, and 2 to 10
objects: tables, sofas, shelves, rugs, plants and so on. Each part of each object is made of a
material, and the material sets how the ball bounces off it.

What ties shape to bounce is the table below it: a sofa is always upholstered, a box is cardboard
more often than wood, a floor may be carpet or concrete. A material gives a range, and each object
draws its own value in it, so two wooden tables differ a little. The model sees shapes only. What
it can know before a bounce is the prior for that kind of shape, and after one, what it saw.

Restitution is for a tennis ball. The one measured anchor is the ball's own specification: dropped
2.54 m onto concrete it must rebound 1.35 to 1.47 m, a restitution of 0.73 to 0.76. On other rigid,
massive surfaces the ball is what deforms, so they sit near that; thin panels flex and soft things
absorb, and those ranges are estimates. Friction is the simulator's: the share of sliding speed
lost in a bounce. The simulator has no spin, so these are estimates too.
"""

from __future__ import annotations

import numpy as np

from catcher.room import Material, Panel, Room, Sphere, TriangleMesh, box_room

from .scenes import Scene, _yaw_matrix, blob_mesh, box_panels, icosphere

# name: restitution low, high; friction low, high.
MATERIALS = {
    # Rigid and massive: the ball sets the bounce.
    "concrete": (0.70, 0.77, 0.25, 0.40),
    "brick": (0.66, 0.75, 0.30, 0.45),
    "stone": (0.70, 0.77, 0.20, 0.35),
    "tile": (0.70, 0.77, 0.10, 0.22),
    "glass": (0.68, 0.76, 0.08, 0.20),
    "steel": (0.68, 0.76, 0.12, 0.25),
    "ceramic": (0.66, 0.75, 0.10, 0.22),
    "hardwood": (0.64, 0.74, 0.20, 0.35),
    # Stiff but thin or light: the surface gives a little.
    "laminate": (0.58, 0.70, 0.15, 0.30),
    "vinyl": (0.60, 0.70, 0.22, 0.38),
    "hard_plastic": (0.55, 0.70, 0.15, 0.30),
    "plywood": (0.52, 0.66, 0.20, 0.35),
    "drywall": (0.48, 0.62, 0.25, 0.40),
    "sheet_metal": (0.45, 0.62, 0.12, 0.25),
    "cork": (0.35, 0.50, 0.35, 0.50),
    "acoustic_tile": (0.30, 0.45, 0.30, 0.45),
    "cardboard": (0.28, 0.45, 0.25, 0.40),
    "paper_shade": (0.15, 0.35, 0.25, 0.40),
    # Soft: the surface absorbs.
    "rubber_mat": (0.52, 0.66, 0.40, 0.55),
    "solid_rubber": (0.50, 0.65, 0.40, 0.55),
    "carpet": (0.40, 0.56, 0.35, 0.50),
    "mattress": (0.28, 0.48, 0.40, 0.55),
    "rug": (0.28, 0.46, 0.38, 0.55),
    "upholstery": (0.15, 0.36, 0.40, 0.60),
    "foam": (0.15, 0.35, 0.40, 0.55),
    "pillow": (0.03, 0.14, 0.50, 0.70),
    "curtain": (0.03, 0.14, 0.45, 0.65),
    "foliage": (0.02, 0.12, 0.55, 0.75),
    # Springy: the surface gives the energy back.
    "inflated_rubber": (0.74, 0.86, 0.30, 0.45),
    "trampoline": (0.82, 0.92, 0.20, 0.35),
}
MATERIAL_NAMES = tuple(MATERIALS)

FLOORS = {"hardwood": 0.30, "carpet": 0.25, "concrete": 0.15, "vinyl": 0.13, "tile": 0.12, "rubber_mat": 0.05}
WALLS = {"drywall": 0.60, "concrete": 0.15, "brick": 0.10, "plywood": 0.10, "glass": 0.05}
ODD_WALLS = {"glass": 0.5, "brick": 0.2, "concrete": 0.15, "plywood": 0.15}
CEILINGS = {"drywall": 0.5, "acoustic_tile": 0.3, "concrete": 0.2}
EMBED = 0.01  # parts reach this far into the floor, a wall or each other, so no two faces coincide


class Parts:
    """The panels, spheres and meshes of one object, in its own frame: origin on the floor under
    its middle, z up, its back toward -y."""

    def __init__(self, name: str):
        self.name = name
        self.panels: list[Panel] = []
        self.spheres: list[Sphere] = []
        self.meshes: list[TriangleMesh] = []
        self.box_starts: list[int] = []  # the first of the six panels of each box
        self.convex: list[int] = []  # meshes that are convex solids
        self.keepouts: list[tuple] = []  # (center, half) boxes nothing may start in, for shapes that aren't convex
        self.form: dict = {}  # the structural choices a forms.py builder made

    def box(self, part: str, center, half, material: Material, axes: np.ndarray | None = None) -> None:
        self.box_starts.append(len(self.panels))
        self.panels += box_panels(f"{self.name}_{part}", np.asarray(center, float), np.asarray(half, float),
                                  np.eye(3) if axes is None else axes, material)

    def slab(self, part: str, low, high, material: Material) -> None:
        """An axis-aligned box from corner `low` to corner `high`."""
        low, high = np.asarray(low, float), np.asarray(high, float)
        self.box(part, (low + high) / 2, (high - low) / 2, material)

    def mesh(self, part: str, vertices: np.ndarray, faces: np.ndarray, material: Material, convex: bool = True) -> None:
        if convex:
            self.convex.append(len(self.meshes))
        self.meshes.append(TriangleMesh(f"{self.name}_{part}", vertices, faces, material))

    def frustum(self, part: str, base, r_bottom: float, r_top: float, height: float, material: Material,
                sides: int = 16) -> None:
        """A cylinder or cut-off cone standing on `base`."""
        angle = 2 * np.pi * np.arange(sides) / sides
        ring = np.stack([np.cos(angle), np.sin(angle), np.zeros(sides)], axis=1)
        base = np.asarray(base, float)
        top = base + [0.0, 0.0, height]
        vertices = np.concatenate([base + r_bottom * ring, top + r_top * ring, [base, top]])
        i = np.arange(sides)
        j = (i + 1) % sides
        faces = np.concatenate([np.stack([i, j, sides + j], 1), np.stack([i, sides + j, sides + i], 1),
                                np.stack([np.full(sides, 2 * sides), j, i], 1),
                                np.stack([np.full(sides, 2 * sides + 1), sides + i, sides + j], 1)])
        self.mesh(part, vertices, faces, material)

    def ellipsoid(self, part: str, center, radii, material: Material, level: int = 1) -> None:
        directions, faces = icosphere(level)
        self.mesh(part, directions * np.asarray(radii, float) + np.asarray(center, float), faces, material)

    def extrusion(self, part: str, polygon, low: float, high: float, material: Material,
                  axes: np.ndarray | None = None, origin=(0.0, 0.0, 0.0)) -> None:
        """A convex polygon (k, 2), counter-clockwise in its own xy plane, pulled from z = low to high.
        `axes` then turns that frame into the object's and `origin` moves it."""
        polygon = np.asarray(polygon, float)
        k = len(polygon)
        vertices = np.concatenate([np.column_stack([polygon, np.full(k, low)]), np.column_stack([polygon, np.full(k, high)])])
        i = np.arange(k)
        j = (i + 1) % k
        fan = np.arange(1, k - 1)
        faces = np.concatenate([np.stack([i, j, k + j], 1), np.stack([i, k + j, k + i], 1),
                                np.stack([np.zeros(k - 2, int), fan + 1, fan], 1),
                                np.stack([np.full(k - 2, k), k + fan, k + fan + 1], 1)])
        if axes is not None:
            vertices = vertices @ axes.T
        self.mesh(part, vertices + np.asarray(origin, float), faces, material)

    def torus(self, part: str, center, major: float, minor: float, material: Material, axes: np.ndarray | None = None,
              around: int = 16, across: int = 8) -> None:
        theta = 2 * np.pi * np.arange(around)[:, None] / around
        phi = 2 * np.pi * np.arange(across)[None, :] / across
        ring = major + minor * np.cos(phi)
        vertices = np.stack([ring * np.cos(theta), ring * np.sin(theta), minor * np.sin(phi) + 0 * theta], axis=-1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(around), np.arange(across), indexing="ij")
        at = lambda a, b: ((a % around) * across + (b % across)).ravel()  # noqa: E731
        faces = np.concatenate([np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1)], 1),
                                np.stack([at(i, j), at(i + 1, j + 1), at(i, j + 1)], 1)])
        if axes is not None:
            vertices = vertices @ axes.T
        self.mesh(part, vertices + np.asarray(center, float), faces, material, convex=False)

    def move(self, rotation: np.ndarray, offset: np.ndarray) -> None:
        """Rotate, then shift, everything in place."""
        self.panels = [Panel(p.name, rotation @ p.center + offset, rotation @ p.normal, rotation @ p.u, p.half_extents,
                             p.material) for p in self.panels]
        self.spheres = [Sphere(s.name, rotation @ s.center + offset, s.radius, s.material) for s in self.spheres]
        self.meshes = [TriangleMesh(m.name, m.vertices @ rotation.T + offset, m.faces, m.material) for m in self.meshes]
        moved = []
        for center, half in self.keepouts:
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + center
            corners = corners @ rotation.T + offset
            moved.append(((corners.min(0) + corners.max(0)) / 2, (corners.max(0) - corners.min(0)) / 2))
        self.keepouts = moved


def _leg(parts: Parts, part: str, x: float, y: float, top: float, half: float, material: Material) -> None:
    """A square leg from just under the floor to just inside whatever sits at height `top`."""
    parts.slab(part, [x - half, y - half, -EMBED], [x + half, y + half, top + EMBED / 2], material)


# ---------------------------------------------------------------- objects
#
# A builder fills `parts` in the object's own frame and returns where it can go:
#   (half width, half depth, lowest z, highest z, mount).
# mount is "floor" (anywhere), "wallside" (usually backed against a wall), "wall" (hung on one),
# "ceiling" (hanging: built downward from z = 0), "column" (floor to ceiling) or "underlay" (lies
# under other things). `pick(role, weights)` draws a material for a part.

def _table(parts, rng, pick, height):
    w, d, h = rng.uniform(0.35, 1.0), rng.uniform(0.3, 0.6), rng.uniform(0.4, 0.95)
    t = rng.uniform(0.012, 0.03)
    top = pick("top", {"laminate": 0.35, "hardwood": 0.35, "glass": 0.15, "hard_plastic": 0.10, "steel": 0.05})
    legs = top if top.name in ("hardwood", "hard_plastic", "steel") and rng.random() < 0.6 \
        else pick("legs", {"steel": 0.5, "hardwood": 0.5})
    if rng.random() < 0.25:  # round, on a pedestal
        w = d = min(w, 0.7)
        parts.frustum("top", [0, 0, h - 2 * t], w, w, 2 * t, top, sides=20)
        parts.frustum("leg0", [0, 0, -EMBED], 0.05, 0.05, h - 2 * t + 1.5 * EMBED, legs, sides=10)
        parts.frustum("foot", [0, 0, -EMBED], 0.45 * w, 0.45 * w, 0.03 + EMBED, legs, sides=16)
    else:
        parts.slab("top", [-w, -d, h - 2 * t], [w, d, h], top)
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            _leg(parts, f"leg{i}", sx * (w - 0.07), sy * (d - 0.07), h - 2 * t, 0.025, legs)
    return w, d, 0.0, h, "floor"


def _desk(parts, rng, pick, height):
    w, d, h, t = rng.uniform(0.55, 0.9), rng.uniform(0.28, 0.4), rng.uniform(0.7, 0.78), 0.012
    m = pick("body", {"laminate": 0.5, "hardwood": 0.3, "sheet_metal": 0.2})
    parts.slab("top", [-w, -d, h - 2 * t], [w, d, h], m)
    for i, sx in enumerate((-1, 1)):
        parts.slab(f"side{i}", [sx * w - (1 + sx) * t, -d + 0.02, -EMBED], [sx * w + (1 - sx) * t, d - 0.02, h - 2 * t + EMBED / 2], m)
    parts.slab("back", [-w + 2 * t - EMBED / 2, -d + 0.02, 0.25], [w - 2 * t + EMBED / 2, -d + 0.02 + 2 * t, h - 2 * t + EMBED / 2], m)
    return w, d, 0.0, h, "wallside"


def _chair(parts, rng, pick, height):
    w, d, h = rng.uniform(0.19, 0.25), rng.uniform(0.19, 0.25), rng.uniform(0.40, 0.50)
    frame = pick("frame", {"hardwood": 0.4, "hard_plastic": 0.3, "steel": 0.3})
    seat = pick("seat", {"upholstery": 1.0}) if rng.random() < 0.4 else frame
    t = 0.035 if seat.name == "upholstery" else 0.012
    back_top = h + rng.uniform(0.35, 0.55)
    parts.slab("seat", [-w, -d, h - 2 * t], [w, d, h], seat)
    parts.slab("back", [-w, -d, h - EMBED / 2], [w, -d + (0.07 if seat.name == "upholstery" else 0.03), back_top], seat)
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        _leg(parts, f"leg{i}", sx * (w - 0.03), sy * (d - 0.03), h - 2 * t, 0.018, frame)
    return w, d, 0.0, back_top, "floor"


def _sofa(parts, rng, pick, height):
    seats = rng.integers(1, 4)
    arm = rng.uniform(0.08, 0.13)
    w, d = 0.3 * seats + arm + rng.uniform(0.0, 0.08), rng.uniform(0.40, 0.50)
    seat_h, back_h, arm_h = rng.uniform(0.38, 0.48), rng.uniform(0.75, 0.95), rng.uniform(0.55, 0.70)
    m = pick("body", {"upholstery": 1.0})
    parts.slab("base", [-w, -d, -EMBED], [w, d, seat_h], m)
    parts.slab("back", [-w, -d, seat_h - EMBED], [w, -d + rng.uniform(0.16, 0.24), back_h], m)
    for i, sx in enumerate((-1, 1)):
        parts.slab(f"arm{i}", [min(sx * w, sx * (w - 2 * arm)), -d + EMBED, seat_h - EMBED],
                   [max(sx * w, sx * (w - 2 * arm)), d, arm_h], m)
    return w, d, 0.0, back_h, "wallside"


def _bed(parts, rng, pick, height):
    w, d = rng.uniform(0.45, 1.0), rng.uniform(0.95, 1.05)
    frame_h, thick = rng.uniform(0.22, 0.38), rng.uniform(0.18, 0.30)
    frame = pick("frame", {"hardwood": 0.5, "laminate": 0.3, "steel": 0.2})
    mattress = pick("mattress", {"mattress": 1.0})
    parts.slab("frame", [-w, -d, -EMBED], [w, d, frame_h], frame)
    parts.slab("mattress", [-w + 0.02, -d + 0.05, frame_h - EMBED], [w - 0.02, d - 0.02, frame_h + thick], mattress)
    head = frame_h + thick + rng.uniform(0.25, 0.6)
    parts.slab("head", [-w, -d, frame_h - EMBED], [w, -d + 0.05 + EMBED, head], frame)
    pillow = pick("pillow", {"pillow": 1.0})
    for i in range(rng.integers(0, 3) if w > 0.7 else rng.integers(0, 2)):
        x = (i - 0.5) * w if w > 0.7 else 0.0
        parts.ellipsoid(f"pillow{i}", [x, -d + 0.38, frame_h + thick + 0.05], [0.30, 0.20, 0.08], pillow)
    return w, d, 0.0, head, "wallside"


def _bookshelf(parts, rng, pick, height):
    w, d, h, t = rng.uniform(0.3, 0.6), rng.uniform(0.12, 0.2), rng.uniform(0.9, min(2.2, height - 0.2)), 0.01
    m = pick("body", {"laminate": 0.5, "hardwood": 0.3, "sheet_metal": 0.2})
    for i, sx in enumerate((-1, 1)):
        parts.slab(f"side{i}", [sx * w - (1 + sx) * t, -d, -EMBED], [sx * w + (1 - sx) * t, d, h], m)
    parts.slab("back", [-w + EMBED, -d, 0.0], [w - EMBED, -d + 2 * t, h - EMBED], m)
    levels = max(2, round(h / 0.35))
    for i in range(levels + 1):  # bottom, shelves and top
        z = 0.04 + (h - 0.04 - 2 * t) * i / levels
        parts.slab(f"shelf{i}", [-w + EMBED, -d + EMBED, z], [w - EMBED, d, z + 2 * t], m)
    parts.keepouts.append((np.array([0.0, 0.0, h / 2]), np.array([w, d, h / 2])))
    return w, d, 0.0, h, "wallside"


def _cabinet(parts, rng, pick, height):
    w, d, h = rng.uniform(0.25, 0.6), rng.uniform(0.2, 0.35), rng.uniform(0.5, min(2.0, height - 0.2))
    body = pick("body", {"laminate": 0.4, "hardwood": 0.3, "sheet_metal": 0.3})
    parts.slab("body", [-w, -d, -EMBED], [w, d, h], body)
    if h < 1.1 and rng.random() < 0.35:  # a counter top that overhangs
        top = pick("top", {"stone": 0.4, "laminate": 0.4, "hardwood": 0.2})
        parts.slab("top", [-w - 0.02, -d, h - EMBED], [w + 0.02, d + 0.03, h + 0.03], top)
        return w + 0.02, d + 0.03, 0.0, h + 0.03, "wallside"
    return w, d, 0.0, h, "wallside"


def _box(parts, rng, pick, height):
    half = rng.uniform([0.12, 0.12, 0.10], [0.35, 0.35, 0.30])
    m = pick("body", {"cardboard": 0.45, "hard_plastic": 0.25, "hardwood": 0.20, "foam": 0.10})
    parts.slab("body", [-half[0], -half[1], -EMBED], [half[0], half[1], 2 * half[2]], m)
    top = 2 * half[2]
    if rng.random() < 0.25:  # a smaller one stacked on it
        small = half * rng.uniform(0.5, 0.9, size=3)
        shift = rng.uniform(-(half[:2] - small[:2]), half[:2] - small[:2])
        parts.slab("upper", [shift[0] - small[0], shift[1] - small[1], top - EMBED],
                   [shift[0] + small[0], shift[1] + small[1], top + 2 * small[2]], m)
        top += 2 * small[2]
    return half[0], half[1], 0.0, top, "floor"


def _ball(parts, rng, pick, height):
    r = rng.uniform(0.12, 0.4)
    m = pick("body", {"inflated_rubber": 0.60, "foam": 0.15, "solid_rubber": 0.15, "hard_plastic": 0.10})
    parts.spheres.append(Sphere(f"{parts.name}_body", np.array([0.0, 0.0, r - EMBED]), r, m))
    return r, r, 0.0, 2 * r, "floor"


def _cushion(parts, rng, pick, height):
    radii = np.array([rng.uniform(0.25, 0.5), rng.uniform(0.25, 0.5), rng.uniform(0.10, 0.25)])
    m = pick("body", {"pillow": 0.5, "upholstery": 0.5})
    parts.ellipsoid("body", [0, 0, 0.8 * radii[2]], radii, m, level=int(rng.integers(1, 3)))
    return radii[0], radii[1], 0.0, 1.8 * radii[2], "floor"


def _bin(parts, rng, pick, height):
    r, flare, h = rng.uniform(0.12, 0.3), rng.uniform(1.0, 1.25), rng.uniform(0.3, 0.9)
    m = pick("body", {"hard_plastic": 0.5, "sheet_metal": 0.4, "ceramic": 0.1})
    parts.frustum("body", [0, 0, -EMBED], r, r * flare, h + EMBED, m)
    return r * flare, r * flare, 0.0, h, "floor"


def _plant(parts, rng, pick, height):
    r, h = rng.uniform(0.10, 0.2), rng.uniform(0.2, 0.4)
    pot = pick("pot", {"ceramic": 0.6, "hard_plastic": 0.4})
    leaves = pick("leaves", {"foliage": 1.0})
    radii = np.array([rng.uniform(0.2, 0.45), rng.uniform(0.2, 0.45), rng.uniform(0.25, 0.6)])
    parts.frustum("pot", [0, 0, -EMBED], r, 1.2 * r, h + EMBED, pot, sides=12)
    parts.ellipsoid("leaves", [0, 0, h + 0.8 * radii[2]], radii, leaves)
    return max(radii[0], 1.2 * r), max(radii[1], 1.2 * r), 0.0, h + 1.8 * radii[2], "floor"


def _lamp(parts, rng, pick, height):
    base, pole_h = rng.uniform(0.12, 0.18), rng.uniform(1.2, min(1.7, height - 0.5))
    frame = pick("frame", {"steel": 0.7, "hardwood": 0.3})
    shade = pick("shade", {"paper_shade": 0.7, "hard_plastic": 0.2, "glass": 0.1})
    r_low, r_high, shade_h = rng.uniform(0.15, 0.25), rng.uniform(0.08, 0.2), rng.uniform(0.2, 0.3)
    parts.frustum("foot", [0, 0, -EMBED], base, base, 0.03 + EMBED, frame)
    parts.frustum("pole", [0, 0, 0.03 - EMBED], 0.015, 0.015, pole_h - 0.03 + 2 * EMBED, frame, sides=8)
    parts.frustum("shade", [0, 0, pole_h], r_low, r_high, shade_h, shade)
    reach = max(base, r_low)
    return reach, reach, 0.0, pole_h + shade_h, "floor"


def _rug(parts, rng, pick, height):
    w, d, t = rng.uniform(0.5, 1.5), rng.uniform(0.4, 1.2), rng.uniform(0.004, 0.008)
    m = pick("body", {"rug": 0.5, "carpet": 0.2, "foam": 0.2, "rubber_mat": 0.1})
    parts.slab("body", [-w, -d, -EMBED], [w, d, 2 * t], m)
    return w, d, 0.0, 2 * t, "underlay"


def _board(parts, rng, pick, height):
    half = (rng.uniform(0.4, 0.9), rng.uniform(0.3, 0.7))
    tilt = np.radians(rng.uniform(-60.0, 60.0))
    m = pick("body", {"plywood": 0.40, "hard_plastic": 0.20, "foam": 0.15, "sheet_metal": 0.15, "glass": 0.10})
    reach = half[1] * np.cos(tilt)  # how far the sheet extends above and below its centre
    centre = rng.uniform(0.2, max(0.25, height - reach - 0.1))  # may dip into the floor, like a ramp
    normal = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    parts.panels.append(Panel(f"{parts.name}_body", np.array([0.0, 0.0, centre]), normal, np.array([1.0, 0.0, 0.0]), half, m))
    return half[0], half[1] * abs(np.sin(tilt)) + 0.02, max(centre - reach, 0.0), centre + reach, "floor"


def _wallboard(parts, rng, pick, height):
    w, h, t = rng.uniform(0.3, 1.0), rng.uniform(0.25, 0.6), 0.02
    bottom = rng.uniform(0.6, max(0.65, min(1.4, height - 2 * h - 0.1)))
    m = pick("body", {"laminate": 0.35, "glass": 0.30, "cork": 0.20, "hard_plastic": 0.15})
    parts.slab("body", [-w, -t, bottom], [w, t, bottom + 2 * h], m)
    return w, t, bottom, bottom + 2 * h, "wall"


def _curtain(parts, rng, pick, height):
    w, t = rng.uniform(0.5, 1.5), 0.03
    bottom, top = rng.uniform(0.03, 0.3), height - rng.uniform(0.05, 0.4)
    m = pick("body", {"curtain": 1.0})
    parts.slab("body", [-w, -t, bottom], [w, t, top], m)
    return w, t, bottom, top, "wall"


def _column(parts, rng, pick, height):
    r = rng.uniform(0.12, 0.3)
    m = pick("body", {"concrete": 0.5, "drywall": 0.2, "hardwood": 0.15, "steel": 0.15})
    if rng.random() < 0.5:
        parts.frustum("body", [0, 0, -EMBED], r, r, height + 2 * EMBED, m)
    else:
        parts.slab("body", [-r, -r, -EMBED], [r, r, height + EMBED], m)
    return r, r, 0.0, height, "floor"


def _partition(parts, rng, pick, height):
    w, t = rng.uniform(0.6, 1.8), rng.uniform(0.03, 0.06)
    h = rng.uniform(1.0, height)
    h = height + EMBED if h > height - 0.3 else h
    m = pick("body", {"drywall": 0.40, "glass": 0.25, "upholstery": 0.20, "plywood": 0.15})
    parts.slab("body", [-w, -t, -EMBED], [w, t, h], m)
    return w, t, 0.0, min(h, height), "floor"


def _stairs(parts, rng, pick, height):
    steps, rise, run, w = rng.integers(3, 7), rng.uniform(0.15, 0.2), rng.uniform(0.25, 0.3), rng.uniform(0.4, 0.7)
    m = pick("body", {"hardwood": 0.5, "concrete": 0.35, "carpet": 0.15})
    d = steps * run / 2
    for i in range(steps):  # the highest step is at the back
        parts.slab(f"step{i}", [-w, -d, -EMBED if i == 0 else i * rise - EMBED], [w, d - i * run, (i + 1) * rise], m)
    return w, d, 0.0, steps * rise, "wallside"


def _ramp(parts, rng, pick, height):
    length, h, w = rng.uniform(0.4, 1.0), rng.uniform(0.2, 0.8), rng.uniform(0.3, 0.8)
    m = pick("body", {"plywood": 0.5, "concrete": 0.2, "hard_plastic": 0.2, "foam": 0.1})
    # Its side view, in a frame whose x runs along the ramp and y up; that frame's z is the object's -y.
    side_view = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).T
    parts.extrusion("body", [[-length, -EMBED], [length, -EMBED], [length, h]], -w, w, m, axes=side_view)
    return length, w, 0.0, h, "floor"


def _blob(parts, rng, pick, height):
    scale = rng.uniform(0.2, 0.5, size=3)
    radius = 1.35 * float(scale.max())
    m = pick("body", {"stone": 0.35, "foam": 0.25, "hard_plastic": 0.20, "inflated_rubber": 0.20})
    centre = np.array([0.0, 0.0, rng.uniform(0.0, 0.5 * radius)])
    mesh = blob_mesh(f"{parts.name}_body", rng, centre, scale, int(rng.choice(3, p=[0.2, 0.4, 0.4])), m)
    parts.meshes.append(mesh)
    low, high = mesh.vertices.min(0), mesh.vertices.max(0)
    parts.keepouts.append(((low + high) / 2, (high - low) / 2))
    return radius, radius, 0.0, float(high[2]), "floor"


def _trampoline(parts, rng, pick, height):
    r, h = rng.uniform(0.45, 0.7), rng.uniform(0.22, 0.35)
    bed = pick("bed", {"trampoline": 1.0})
    frame = pick("frame", {"steel": 1.0})
    parts.frustum("bed", [0, 0, h - 0.03], r, r, 0.03, bed, sides=20)
    count = int(rng.integers(4, 7))
    for i in range(count):
        a = 2 * np.pi * i / count
        _leg(parts, f"leg{i}", 0.9 * r * np.cos(a), 0.9 * r * np.sin(a), h - 0.03, 0.015, frame)
    return r, r, 0.0, h, "floor"


def _pendant(parts, rng, pick, height):
    drop, r = rng.uniform(0.3, min(1.0, max(height - 2.0, 0.35))), rng.uniform(0.12, 0.25)
    shade = pick("shade", {"glass": 0.4, "paper_shade": 0.3, "hard_plastic": 0.3})
    rod = pick("rod", {"steel": 1.0})
    parts.frustum("rod", [0, 0, -drop], 0.01, 0.01, drop + EMBED, rod, sides=6)
    if rng.random() < 0.5:
        parts.spheres.append(Sphere(f"{parts.name}_shade", np.array([0.0, 0.0, -drop - r + EMBED]), r, shade))
    else:
        parts.frustum("shade", [0, 0, -drop - 0.8 * r], 1.3 * r, 0.5 * r, 0.8 * r + EMBED, shade)
        r = 1.3 * r
    return r, r, -drop - 2 * r, 0.0, "ceiling"


def _beam(parts, rng, pick, height):
    w, d, h = rng.uniform(1.0, 3.0), rng.uniform(0.08, 0.15), rng.uniform(0.15, 0.35)
    m = pick("body", {"hardwood": 0.4, "concrete": 0.3, "drywall": 0.2, "steel": 0.1})
    parts.slab("body", [-w, -d, -h], [w, d, EMBED], m)
    return w, d, -h, 0.0, "ceiling"


def _platform(parts, rng, pick, height):
    w, d, h = rng.uniform(0.6, 1.5), rng.uniform(0.5, 1.2), rng.uniform(0.1, 0.35)
    m = pick("body", {"hardwood": 0.5, "concrete": 0.2, "carpet": 0.2, "plywood": 0.1})
    parts.slab("body", [-w, -d, -EMBED], [w, d, h], m)
    return w, d, 0.0, h, "wallside"


# Kept out of training: scenes made of these test shapes the model has never seen.

def _bench(parts, rng, pick, height):
    w, d, h, t = rng.uniform(0.5, 0.9), rng.uniform(0.15, 0.22), rng.uniform(0.40, 0.50), 0.025
    m = pick("body", {"hardwood": 0.5, "concrete": 0.3, "steel": 0.2})
    parts.slab("seat", [-w, -d, h - 2 * t], [w, d, h], m)
    for i, sx in enumerate((-1, 1)):
        parts.slab(f"leg{i}", [sx * (w - 0.15) - t, -d + 0.02, -EMBED], [sx * (w - 0.15) + t, d - 0.02, h - 2 * t + EMBED / 2], m)
    return w, d, 0.0, h, "floor"


def _ottoman(parts, rng, pick, height):
    r, h = rng.uniform(0.2, 0.4), rng.uniform(0.3, 0.45)
    m = pick("body", {"upholstery": 1.0})
    parts.frustum("body", [0, 0, -EMBED], r, r, h + EMBED, m)
    return r, r, 0.0, h, "floor"


def _cone(parts, rng, pick, height):
    r, h, foot = rng.uniform(0.12, 0.18), rng.uniform(0.45, 0.75), rng.uniform(0.17, 0.22)
    m = pick("body", {"solid_rubber": 0.7, "hard_plastic": 0.3})
    parts.slab("foot", [-foot, -foot, -EMBED], [foot, foot, 0.03], m)
    parts.frustum("body", [0, 0, 0.03 - EMBED], r, 0.025, h, m, sides=12)
    return foot, foot, 0.0, h + 0.03, "floor"


def _ladder(parts, rng, pick, height):
    w, h, lean = rng.uniform(0.2, 0.3), rng.uniform(1.2, min(1.9, height - 0.3)), np.radians(rng.uniform(14.0, 24.0))
    m = pick("body", {"sheet_metal": 0.7, "hardwood": 0.3})
    length = h / np.cos(lean) / 2 + 0.02
    for i, sign in enumerate((-1.0, 1.0)):  # two leaning sides that meet at the top
        c, s = np.cos(sign * lean), np.sin(sign * lean)
        axes = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])  # the side's long axis leans toward the middle
        centre = np.array([0.0, -sign * (h / 2) * np.tan(lean), h / 2 - EMBED])
        parts.box(f"side{i}", centre, [w, 0.012, length], m, axes=axes)
    reach = h * np.tan(lean) + 0.03
    return w, reach, 0.0, h, "floor"


def _arch(parts, rng, pick, height):
    span, r, h = rng.uniform(0.5, 0.9), rng.uniform(0.08, 0.14), rng.uniform(1.6, min(2.3, height - 0.2))
    m = pick("body", {"stone": 0.5, "concrete": 0.5})
    for i, sx in enumerate((-1, 1)):
        parts.slab(f"post{i}", [sx * span - r, -r, -EMBED], [sx * span + r, r, h - 2 * r + EMBED / 2], m)
    parts.slab("lintel", [-span - r - 0.05, -r - 0.02, h - 2 * r], [span + r + 0.05, r + 0.02, h], m)
    return span + r + 0.05, r + 0.02, 0.0, h, "floor"


def _torus(parts, rng, pick, height):
    major, minor = rng.uniform(0.25, 0.45), rng.uniform(0.07, 0.14)
    m = pick("body", {"inflated_rubber": 0.5, "solid_rubber": 0.5})
    if rng.random() < 0.5:  # lying flat
        parts.torus("body", [0, 0, minor - EMBED / 2], major, minor, m)
        reach = major + minor
        parts.keepouts.append((np.array([0.0, 0.0, minor]), np.array([reach, reach, minor])))
        return reach, reach, 0.0, 2 * minor, "floor"
    upright = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # the ring's axis along y
    reach = major + minor
    parts.torus("body", [0, 0, reach - EMBED / 2], major, minor, m, axes=upright)
    parts.keepouts.append((np.array([0.0, 0.0, reach]), np.array([reach, minor, reach])))
    return reach, minor, 0.0, 2 * reach, "floor"


# name: (builder, how often it is picked)
CATEGORIES = {
    "table": (_table, 9), "desk": (_desk, 5), "chair": (_chair, 10), "sofa": (_sofa, 7), "bed": (_bed, 4),
    "bookshelf": (_bookshelf, 6), "cabinet": (_cabinet, 7), "box": (_box, 8), "ball": (_ball, 6),
    "cushion": (_cushion, 5), "bin": (_bin, 5), "plant": (_plant, 4), "lamp": (_lamp, 3), "rug": (_rug, 5),
    "board": (_board, 4), "wallboard": (_wallboard, 5), "curtain": (_curtain, 3), "column": (_column, 3),
    "partition": (_partition, 3), "stairs": (_stairs, 2), "ramp": (_ramp, 3), "blob": (_blob, 4),
    "trampoline": (_trampoline, 2), "pendant": (_pendant, 3), "beam": (_beam, 2), "platform": (_platform, 2),
}
HELD_OUT = {"bench": (_bench, 1), "ottoman": (_ottoman, 1), "cone": (_cone, 1), "ladder": (_ladder, 1),
            "arch": (_arch, 1), "torus": (_torus, 1)}
SURFACE_TYPES = ("floor", "ceiling", "wall", *CATEGORIES, *HELD_OUT)
OBJECT_COUNT_WEIGHTS = {2: 0.08, 3: 0.12, 4: 0.16, 5: 0.17, 6: 0.15, 7: 0.12, 8: 0.09, 9: 0.06, 10: 0.05}
VARIANTS = ("standard", "held_out_objects", "shuffled_materials", "big_room", "small_room", "cluttered", "stacked")
# Rooms no training scene is like, each in one way: (width and depth range, height range) in metres.
ROOM_SIZES = {"big_room": ((9.0, 14.0), (4.5, 6.5)), "small_room": ((2.0, 3.0), (2.1, 2.4))}
STANDARD_ROOM = ((3.0, 9.0), (2.4, 4.5))
CLUTTER_COUNT = (12, 20)  # objects asked for in a "cluttered" scene; those that find no room are left out
STACK_BASES = {"table": 0.7, "desk": 1.0, "cabinet": 1.0, "platform": 1.0, "bookshelf": 1.0}  # share of the top that is usable
STACK_ITEMS = ("box", "ball", "cushion", "bin", "plant")


# ---------------------------------------------------------------- placing

def _footprint(centre, half, yaw: float) -> np.ndarray:
    """The four corners (4, 2) of a rotated rectangle on the floor."""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half
    return corners @ np.array([[c, s], [-s, c]]) + centre[:2]


def _apart(a: np.ndarray, b: np.ndarray, gap: float) -> bool:
    """Whether two convex polygons (k, 2) are more than `gap` apart, by the separating-axis test.
    Says no for some pairs that are in fact apart diagonally, never the other way round."""
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        pa, pb = a @ axes.T, b @ axes.T
        if np.any((pa.min(0) > pb.max(0) + gap) | (pb.min(0) > pa.max(0) + gap)):
            return True
    return False


class _Layout:
    """Where things already are, so new ones don't run into them."""

    def __init__(self, width: float, depth: float, height: float, base: np.ndarray):
        self.width, self.depth, self.height = width, depth, height
        self.taken: list[tuple[np.ndarray, float, float]] = []  # footprint, lowest z, highest z
        # Nothing below 1.2 m within 45 cm of the robot.
        self.taken.append((_footprint(base, np.array([0.45, 0.45]), 0.0), 0.0, 1.2))

    def free(self, corners: np.ndarray, low: float, high: float, margin: float = -1e-9) -> bool:
        limit = np.array([self.width / 2, self.depth / 2]) - margin
        if np.any(np.abs(corners) > limit):
            return False
        return all(high < z0 - 0.03 or low > z1 + 0.03 or _apart(corners, other, 0.05) for other, z0, z1 in self.taken)

    def place(self, rng, half, low: float, high: float, mount: str) -> tuple[np.ndarray, float] | None:
        """A position (x, y, z) and yaw for an object, or None if none was found."""
        w, d, top = self.width, self.depth, self.height
        if mount == "wallside":
            mount = "wall" if rng.random() < 0.75 else "floor"
            against = rng.random() < 0.7
        else:
            against = mount == "wall"
        for _ in range(30):
            if mount == "wall":
                side = int(rng.integers(4))  # the wall at y-, x+, y+, x-
                yaw = side * np.pi / 2
                along, across = (w, d) if side % 2 == 0 else (d, w)
                room = along / 2 - half[0] - 0.03
                if room <= 0:
                    continue
                gap = -EMBED if against else rng.uniform(0.03, 0.2)  # sunk a little into the wall, or standing off it
                s, back = rng.uniform(-room, room), -across / 2 + half[1] + gap
                c, sn = np.cos(yaw), np.sin(yaw)
                centre = np.array([c * s - sn * back, sn * s + c * back, 0.0])
                margin = -2 * EMBED
            else:
                yaw = rng.integers(4) * np.pi / 2 if rng.random() < 0.5 else rng.uniform(-np.pi, np.pi)
                centre = np.array([rng.uniform(-w / 2, w / 2), rng.uniform(-d / 2, d / 2), top if mount == "ceiling" else 0.0])
                margin = 0.03
            corners = _footprint(centre, np.asarray(half[:2]), yaw)
            z0, z1 = centre[2] + low, centre[2] + high
            if mount == "underlay":
                if np.all(np.abs(corners) <= np.array([w / 2, d / 2]) - 0.03):
                    return centre, yaw
                continue
            if self.free(corners, z0, z1, margin):
                self.taken.append((corners, z0, z1))
                return centre, yaw
        return None

    def place_near(self, rng, half, low: float, high: float, centre: np.ndarray, ring: tuple[float, float]) -> tuple[np.ndarray, float] | None:
        """A position and yaw for an object standing on the floor with its middle between ring[0] and
        ring[1] metres from `centre`, or None if none was found."""
        for _ in range(40):
            distance, bearing = rng.uniform(*ring), rng.uniform(-np.pi, np.pi)
            yaw = rng.integers(4) * np.pi / 2 if rng.random() < 0.5 else rng.uniform(-np.pi, np.pi)
            spot = np.array([centre[0] + distance * np.cos(bearing), centre[1] + distance * np.sin(bearing), 0.0])
            corners = _footprint(spot, np.asarray(half[:2]), yaw)
            if self.free(corners, low, high, 0.03):
                self.taken.append((corners, low, high))
                return spot, yaw
        return None

    def place_on(self, rng, base: int, usable: float, half, high: float) -> tuple[np.ndarray, float] | None:
        """A position and yaw on top of the thing at self.taken[base], or None if it doesn't fit there."""
        corners, _, top = self.taken[base]
        along, across = corners[0] - corners[1], corners[1] - corners[2]  # the base's own x and y, full size
        half_base = usable * np.array([np.linalg.norm(along), np.linalg.norm(across)]) / 2
        base_yaw = float(np.arctan2(along[1], along[0]))
        turn = int(rng.integers(4))
        mine = np.asarray(half[:2])[::-1] if turn % 2 else np.asarray(half[:2])
        room = half_base - mine - 0.02
        if np.any(room < 0) or top + high > self.height - 0.1:
            return None
        offset = rng.uniform(-room, room)
        c, s = np.cos(base_yaw), np.sin(base_yaw)
        centre = np.array([*(corners.mean(0) + np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])), top])
        yaw = base_yaw + turn * np.pi / 2
        mine_corners = _footprint(centre, np.asarray(half[:2]), yaw)
        others = [entry for k, entry in enumerate(self.taken) if k != base]
        if not all(top + high < z0 - 0.03 or top > z1 + 0.03 or _apart(mine_corners, other, 0.05) for other, z0, z1 in others):
            return None
        self.taken.append((mine_corners, top, top + high))
        return centre, yaw


def _lowest(parts: Parts) -> float:
    """The lowest z any part of an object reaches, in its own frame."""
    lows = [s.center[2] - s.radius for s in parts.spheres] + [m.vertices[:, 2].min() for m in parts.meshes]
    lows += [p.center[2] - abs(p.u[2]) * p.half_extents[0] - abs(p.v[2]) * p.half_extents[1] for p in parts.panels]
    return float(min(lows))


def sample_material(rng: np.random.Generator, name: str) -> Material:
    e_low, e_high, f_low, f_high = MATERIALS[name]
    return Material(name, restitution=float(rng.uniform(e_low, e_high)), friction=float(rng.uniform(f_low, f_high)))


def start_scene(rng: np.random.Generator, across: tuple, up: tuple, shuffled: bool = False, sample=None,
                material_names: tuple = (), surface_types: tuple = (), size: tuple | None = None):
    """An empty room: its shell, of materials drawn for it, and any change to its outline.

    Returns (scene, layout, everything, picker): the scene so far, where things already are, the
    parts built so far, and picker(roles), which gives a builder its `pick` and notes in `roles`
    which material each part got. `shuffled` makes every pick a random material. `sample`,
    `material_names` and `surface_types` default to this module's own. `size` gives the room's
    (width, depth, height) instead of drawing them from `across` and `up`.
    """
    sample = sample or sample_material
    material_names = material_names or MATERIAL_NAMES
    surface_types = surface_types or SURFACE_TYPES
    if size is None:
        width, depth = rng.uniform(*across, size=2)
        height = rng.uniform(*up)
    else:
        width, depth, height = size
    limit = np.maximum(np.array([width / 2 - 1.0, depth / 2 - 1.0]), 0.0)  # the robot is a metre from every wall, or central
    base = rng.uniform(-limit, limit)
    scene = Scene(None, width, depth, height, rng.uniform(-np.pi, np.pi), base, surface_types=surface_types,
                  solids=[], keepouts=[])
    layout = _Layout(width, depth, height, base)

    def picker(roles: dict):
        def pick(role: str, weights: dict) -> Material:
            names = material_names if shuffled else list(weights)
            p = None if shuffled else np.array(list(weights.values())) / sum(weights.values())
            material = sample(rng, names[rng.choice(len(names), p=p)])
            roles[role] = len(scene.materials)
            scene.materials.append(material)
            return material
        return pick

    shell_roles: dict = {}
    pick = picker(shell_roles)
    shell = box_room([-width / 2, -depth / 2, 0.0], [width / 2, depth / 2, height])
    floor, ceiling, wall = pick("floor", FLOORS), pick("ceiling", CEILINGS), pick("wall", WALLS)
    for panel in shell.panels:
        panel.material = {"floor": floor, "ceiling": ceiling}.get(panel.name, wall)
        if panel.name.startswith("wall") and rng.random() < 0.12:  # one wall of something else, like a window wall
            panel.material = pick(panel.name, ODD_WALLS)
    everything = [Parts("shell")]
    everything[0].panels = list(shell.panels)
    scene.objects.append({"kind": "shell", "materials": shell_roles})

    # Changes to the room's outline, made of the same stuff as its walls and ceiling.
    if rng.random() < 0.2:  # a block filling one corner: an L-shaped room
        sx, sy = rng.choice([-1, 1], size=2)
        size = np.array([rng.uniform(0.6, 0.4 * width), rng.uniform(0.6, 0.4 * depth)])
        low = np.array([sx * width / 2 - (sx > 0) * size[0], sy * depth / 2 - (sy > 0) * size[1]])
        centre = np.array([*(low + size / 2), 0.0])
        corners = _footprint(centre, size / 2 - 2 * EMBED, 0.0)
        if layout.free(corners, 0.0, height):
            layout.taken.append((corners, 0.0, height))
            parts = Parts("wall_block")
            grow = EMBED * np.array([sx, sy])
            parts.slab("body", [*np.minimum(low, low + grow), -EMBED], [*np.maximum(low + size, low + size + grow), height + EMBED], wall)
            everything.append(parts)
            scene.objects.append({"kind": "wall_block", "center": centre.tolist(), "half": (size / 2).tolist()})
    if rng.random() < 0.15:  # a corner cut off at an angle
        sx, sy = rng.choice([-1, 1], size=2)
        a, b = rng.uniform(0.5, 0.35 * width), rng.uniform(0.5, 0.35 * depth)
        corner = np.array([sx * (width / 2 + EMBED), sy * (depth / 2 + EMBED)])
        triangle = np.array([corner, corner - [sx * a, 0.0], corner - [0.0, sy * b]])
        if sx * sy < 0:  # keep it counter-clockwise
            triangle = triangle[::-1]
        box = np.array([triangle.min(0), [triangle[:, 0].max(), triangle[:, 1].min()], triangle.max(0),
                        [triangle[:, 0].min(), triangle[:, 1].max()]])
        inner = np.clip(box, [-width / 2 + 2 * EMBED, -depth / 2 + 2 * EMBED], [width / 2 - 2 * EMBED, depth / 2 - 2 * EMBED])
        if layout.free(inner, 0.0, height):
            layout.taken.append((inner, 0.0, height))
            parts = Parts("wall_cut")
            parts.extrusion("body", triangle, -EMBED, height + EMBED, wall)
            everything.append(parts)
            scene.objects.append({"kind": "wall_cut", "corner": corner.tolist(), "legs": [float(a), float(b)]})
    if rng.random() < 0.15:  # a ceiling that slopes down to one wall
        turn = int(rng.integers(4))
        along, across = (width, depth) if turn % 2 == 0 else (depth, width)
        deepest = min(1.6, height - 1.9)
        drop, run = rng.uniform(0.4 if deepest >= 0.4 else 0.5 * deepest, deepest), rng.uniform(0.3 * along, along)
        parts = Parts("ceiling_slope")
        side_view = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).T
        x0 = -along / 2 - EMBED
        parts.extrusion("body", [[x0, height - drop], [x0 + run, height + EMBED], [x0, height + EMBED]],
                        -across / 2 - EMBED, across / 2 + EMBED, ceiling, axes=side_view)
        parts.move(_yaw_matrix(turn * np.pi / 2), np.zeros(3))
        centre = _yaw_matrix(turn * np.pi / 2) @ np.array([x0 + run / 2, 0.0, 0.0])
        corners = np.clip(_footprint(centre, np.array([run / 2, across / 2]), turn * np.pi / 2),
                          [-width / 2 + 2 * EMBED, -depth / 2 + 2 * EMBED], [width / 2 - 2 * EMBED, depth / 2 - 2 * EMBED])
        layout.taken.append((corners, height - drop, height))
        everything.append(parts)
        scene.objects.append({"kind": "ceiling_slope", "turn": turn, "drop": float(drop), "run": float(run)})
    return scene, layout, everything, picker


def sample_furnished_scene(rng: np.random.Generator, variant: str = "standard") -> Scene:
    """A furnished room.

    variant "held_out_objects" fills it only with kinds of object that standard scenes never have.
    "shuffled_materials" makes every part of a random material, whatever it is: shapes then say
    nothing about bounce, and only what the ball has already done does.

    Four more go outside what standard scenes cover, one way each, with the same objects and
    materials: "big_room" and "small_room" (ROOM_SIZES), "cluttered" (CLUTTER_COUNT objects) and
    "stacked" (small things standing on tables, desks, cabinets, platforms and shelves).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    scene, layout, everything, picker = start_scene(rng, *ROOM_SIZES.get(variant, STANDARD_ROOM),
                                                    shuffled=variant == "shuffled_materials")
    width, depth, height = scene.width, scene.depth, scene.height

    catalog = HELD_OUT if variant == "held_out_objects" else CATEGORIES
    kinds = list(catalog)
    weights = np.array([catalog[k][1] for k in kinds], dtype=float)
    weights /= weights.sum()
    counts = list(OBJECT_COUNT_WEIGHTS)
    rugs = 0
    wanted = int(rng.integers(CLUTTER_COUNT[0], CLUTTER_COUNT[1] + 1)) if variant == "cluttered" \
        else counts[rng.choice(len(counts), p=list(OBJECT_COUNT_WEIGHTS.values()))]
    for i in range(wanted):
        kind = kinds[rng.choice(len(kinds), p=weights)]
        if kind == "rug":
            rugs += 1
            if rugs > 2:
                continue
        roles: dict = {}
        mark = len(scene.materials)
        parts = Parts(f"{kind}_{i}")
        half_x, half_y, low, high, mount = catalog[kind][0](parts, rng, picker(roles), height)
        if kind == "curtain":  # hangs a little off its wall
            spot = layout.place(rng, (half_x, half_y + 0.06), low, high, "wall")
        else:
            spot = layout.place(rng, (half_x, half_y), low, high, mount)
        if spot is None:
            del scene.materials[mark:]  # nothing was built from them
            continue
        centre, yaw = spot
        parts.move(_yaw_matrix(yaw), centre)
        everything.append(parts)
        scene.objects.append({"kind": kind, "center": centre.tolist(), "yaw": float(yaw), "half": [float(half_x), float(half_y)],
                              "low": float(low), "high": float(high), "materials": roles})
        if variant != "stacked" or kind not in STACK_BASES or rng.random() > 0.85:
            continue
        base = len(layout.taken) - 1
        for j in range(int(rng.integers(1, 3))):  # one or two things on top of it
            for _ in range(6):
                item = STACK_ITEMS[rng.integers(len(STACK_ITEMS))]
                roles, mark = {}, len(scene.materials)
                parts = Parts(f"{item}_{i}on{j}")
                half_x, half_y, low, high, _ = catalog[item][0](parts, rng, picker(roles), height)
                spot = layout.place_on(rng, base, STACK_BASES[kind], (half_x, half_y), high)
                if spot is None:
                    del scene.materials[mark:]
                    continue
                centre, yaw = spot
                # Sunk into the top by as much as it would be into a floor, and no further: a top is thin.
                centre = centre + [0.0, 0.0, -EMBED - _lowest(parts)]
                parts.move(_yaw_matrix(yaw), centre)
                everything.append(parts)
                scene.objects.append({"kind": item, "on": kind, "center": centre.tolist(), "yaw": float(yaw),
                                      "half": [float(half_x), float(half_y)], "low": float(low), "high": float(high),
                                      "materials": roles})
                break

    return finish_scene(scene, everything)


def finish_scene(scene: Scene, everything: list[Parts]) -> Scene:
    """Put every part into the robot base frame, with every convex solid as a set of planes."""
    width, depth, height = scene.width, scene.depth, scene.height
    panels, spheres, meshes = [], [], []
    for parts in everything:
        first = len(panels)
        panels += [Panel(p.name, scene.to_world(p.center), scene.rotate(p.normal), scene.rotate(p.u), p.half_extents,
                         p.material) for p in parts.panels]
        spheres += [Sphere(s.name, scene.to_world(s.center), s.radius, s.material) for s in parts.spheres]
        moved = [TriangleMesh(m.name, scene.to_world(m.vertices), m.faces, m.material) for m in parts.meshes]
        for start in parts.box_starts:
            faces = panels[first + start:first + start + 6]
            normals = np.stack([p.normal for p in faces])
            scene.solids.append((normals, np.einsum("ij,ij->i", normals, np.stack([p.center for p in faces]))))
        for index in parts.convex:
            normals, _ = moved[index].face_normals_and_areas()
            scene.solids.append((normals, np.einsum("ij,ij->i", normals, moved[index].triangles[:, 0])))
        for centre, half in parts.keepouts:
            axes = np.concatenate([np.eye(3), -np.eye(3)])
            normals = scene.rotate(axes)
            scene.keepouts.append((normals, np.einsum("ij,ij->i", normals, scene.to_world(centre + axes * half))))
        meshes += moved
    corners = scene.to_world(np.array([[x, y, 0.0] for x in (-width / 2, width / 2) for y in (-depth / 2, depth / 2)]))
    scene.room = Room(panels, np.array([*corners[:, :2].min(0), 0.0]), np.array([*corners[:, :2].max(0), height]),
                      spheres, meshes)
    return scene


def describe(scene: Scene) -> dict:
    """What a scene is made of, as plain data for the dataset."""
    return {"width": scene.width, "depth": scene.depth, "height": scene.height, "yaw": scene.yaw,
            "base": np.asarray(scene.base).tolist(), "objects": scene.objects,
            "materials": [[m.name, round(m.restitution, 4), round(m.friction, 4)] for m in scene.materials]}
