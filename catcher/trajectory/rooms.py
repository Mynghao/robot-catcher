"""Furnished rooms, version two: hundreds of kinds of thing instead of twenty-six.

furnished.py fills a room from 26 hand-built shapes. Here an object comes from one of four places:

- "library": a real model from PhysXNet (library.py), of a few hundred kinds, each part of the
  material its annotation names;
- "form": a chair, table or sofa from forms.py, in one of its many forms;
- "classic": one of furnished.py's own shapes, for what the library lacks: rugs, curtains, cushions,
  columns, partitions, stairs and so on;
- "composed": a few random solids stuck together, of random materials. Nothing about such a thing
  says how it bounces, and no two are alike: they are there for the geometry.

Small things (a laptop, a mug, a table lamp) are put on tables, desks and shelves. Rooms span a
wider range of sizes than furnished.py's, most of them ordinary.

A `Catalog` fixes what there is to draw from, and holds some of it back for testing: whole kinds
of library object that training rooms never have, and, of the kinds they do have, some models.
furnished.py and the datasets made with it are untouched.
"""

from __future__ import annotations

import zlib

import numpy as np

from . import forms, furnished
from .furnished import EMBED, Parts, _lowest, _yaw_matrix, finish_scene, start_scene
from .library import Library
from .scenes import Scene

VARIANTS = ("standard", "held_out_objects", "held_out_models", "shuffled_materials", "big_room", "small_room", "cluttered",
            "blocked")
SOURCES = {"library": 0.55, "form": 0.15, "classic": 0.20, "composed": 0.10}
# furnished.py's shapes that stay; its table, chair and sofa give way to forms.py's.
CLASSIC = tuple(kind for kind in furnished.CATEGORIES if kind not in forms.FORMS)
FORM_WEIGHTS = {"chair": 10, "table": 9, "sofa": 7}
ON_TOP_CLASSIC = furnished.STACK_ITEMS
BASE_WORDS = ("table", "desk", "cabinet", "dresser", "nightstand", "counter", "shelf", "bench", "stand", "platform")
HELD_OUT_KINDS = 0.12  # share of the library's kinds that training rooms never have
HELD_OUT_MODELS = 0.15  # share of the models of every other kind, where a kind has enough
# Width and depth are drawn evenly in their logarithm, so most rooms are a few metres across.
ROOMS = {"standard": (2.5, 11.0), "small_room": (1.8, 2.5), "big_room": (11.0, 15.0)}
HEIGHTS = {"small_room": (2.0, 2.3), "big_room": (5.0, 6.5)}
FLOOR_COUNTS = furnished.OBJECT_COUNT_WEIGHTS
TOP_COUNT = (0, 6)  # small things asked for; those that find no free top are left out
CLUTTER = {"floor": (12, 20), "top": (4, 10)}
# "blocked" rooms: things standing where the arm moves. Their middles are this far from the robot;
# the arm reaches 0.95 m from its shoulder, and nothing stands within 45 cm of its base in any room.
NEAR_COUNT = (3, 6)
NEAR_RING = (0.5, 1.0)
NEAR_LARGEST = 0.6  # m: the half-width of the largest thing put there
# Where the arm waits (catcher.mujoco_scene.Q_READY), in the robot's frame: forearm and cup reach out
# along +x between 0.5 and 0.75 m up. Kept clear, so no throw starts with the arm inside something;
# what is lower than the box may stand under the forearm.
READY_BOX = {"centre": (0.575, 0.0), "half": (0.275, 0.22), "low": 0.35, "high": 1.1}

COMPOSED_MATERIALS = {"hardwood": 0.2, "steel": 0.15, "hard_plastic": 0.2, "upholstery": 0.12, "glass": 0.05, "plywood": 0.08,
                      "solid_rubber": 0.05, "cardboard": 0.05, "stone": 0.05, "sheet_metal": 0.05}


def composed(parts: Parts, rng: np.random.Generator, pick, height: float) -> tuple:
    """Two to five random solids, each resting on or leaning against one before it."""
    count = int(rng.integers(2, 6))
    tops: list[tuple[np.ndarray, float]] = []  # centre (x, y) and top z of each solid so far
    for k in range(count):
        material = pick(f"solid{k}", COMPOSED_MATERIALS)
        if tops:
            (cx, cy), under = tops[int(rng.integers(len(tops)))]
            spot = np.array([cx, cy]) + rng.uniform(-0.12, 0.12, size=2)
            base = under - EMBED if rng.random() < 0.7 else -EMBED  # on it, or beside it on the floor
        else:
            spot, base = np.zeros(2), -EMBED
        shape = forms._choice(rng, {"box": 0.3, "slab": 0.2, "cylinder": 0.2, "bar": 0.2, "blob": 0.1})
        if shape == "box":
            half = rng.uniform(0.05, 0.3, size=3)
            parts.box(f"solid{k}", [*spot, base + half[2]], half, material, axes=_yaw_matrix(rng.uniform(0, np.pi)))
            top = base + 2 * half[2]
        elif shape == "slab":  # thin, lying flat or standing on edge
            half = np.array([rng.uniform(0.15, 0.5), rng.uniform(0.1, 0.4), rng.uniform(0.006, 0.02)])
            if rng.random() < 0.5:
                half = half[[0, 2, 1]]
            parts.box(f"solid{k}", [*spot, base + half[2]], half, material, axes=_yaw_matrix(rng.uniform(0, np.pi)))
            top = base + 2 * half[2]
        elif shape == "cylinder":
            radius, tall = rng.uniform(0.02, 0.25), rng.uniform(0.05, 0.9)
            parts.frustum(f"solid{k}", [*spot, base], radius, radius * rng.uniform(0.3, 1.0), tall, material, sides=12)
            top = base + tall
        elif shape == "bar":  # a thin member, upright or leaning
            tall, lean = rng.uniform(0.3, 1.2), rng.uniform(-0.4, 0.4, size=2)
            forms._bar(parts, f"solid{k}", [*spot, base + EMBED], [*(spot + lean), base + tall], rng.uniform(0.008, 0.03), material)
            top = base + tall
        else:
            radii = rng.uniform(0.06, 0.3, size=3)
            parts.ellipsoid(f"solid{k}", [*spot, base + radii[2]], radii, material)
            top = base + 2 * radii[2]
        tops.append((spot, min(top, height - 0.4)))
    return forms._done(parts, "floor", source="composed", solids=count)


class Catalog:
    """Everything a room can hold, and which of it is kept for testing."""

    def __init__(self, library: Library | None, seed: int = 0):
        self.library = library
        names = sorted(library.by_name) if library else []

        def share(text: str) -> float:  # a fixed number in [0, 1) for a name, whatever else is in the library
            return zlib.crc32(f"{seed}:{text}".encode()) / 2**32

        # A kind built by hand too goes with its hand-built namesake: a "cabinet" is seen in training, a "ladder" is not.
        always, never = set(furnished.HELD_OUT), {*CLASSIC, *forms.FORMS, "composed"}
        self.held_out_names = tuple(n for n in names if n in always or (share(n) < HELD_OUT_KINDS and n not in never))
        self.train_names = tuple(n for n in names if n not in self.held_out_names)
        self.train_models: dict[str, list[int]] = {}
        self.held_out_models: dict[str, list[int]] = {}
        for name in self.train_names:
            models = library.by_name[name]
            kept = [i for i in models if len(models) < 4 or share(f"{name}/{library.objects[i]['id']}") >= HELD_OUT_MODELS]
            self.train_models[name] = kept or models
            held = [i for i in models if i not in kept]
            if held:
                self.held_out_models[name] = held
        other = dict.fromkeys([*CLASSIC, *forms.FORMS, "composed", *furnished.HELD_OUT, *names])
        self.surface_types = ("floor", "ceiling", "wall", *other)

    def describe(self) -> dict:
        return {"kinds": len(self.surface_types) - 3, "library_kinds": len(self.train_names) + len(self.held_out_names),
                "held_out_kinds": list(self.held_out_names),
                "held_out_models": {name: [self.library.objects[i]["id"] for i in models] for name, models in self.held_out_models.items()}}

    def _library_models(self, variant: str) -> dict[str, list[int]]:
        if variant == "held_out_objects":
            return {name: self.library.by_name[name] for name in self.held_out_names}
        if variant == "held_out_models" and self.held_out_models:
            return self.held_out_models
        return self.train_models

    def draw(self, rng: np.random.Generator, variant: str, top: bool):
        """A kind and its builder(parts, rng, pick, height) for the next object: one that stands on
        the floor, a wall or the ceiling, or, with `top`, a small one for a table or shelf."""
        models = self._library_models(variant) if self.library else {}
        fits = {name: [i for i in ids if (self.library.objects[i]["mount"] == "top") == top] for name, ids in models.items()}
        fits = {name: ids for name, ids in fits.items() if ids}
        if variant == "held_out_objects":  # nothing a training room has
            sources = {"library": 0.8 if fits else 0.0, "classic": 0.0 if top else 0.2}
        elif top:
            sources = {"library": 0.7 if fits else 0.0, "classic": 0.3}
        else:
            sources = {**SOURCES, "library": SOURCES["library"] if fits else 0.0}
            if variant == "held_out_models":
                sources = {"library": 1.0} if fits else sources
        if not sum(sources.values()):
            return None
        source = forms._choice(rng, sources)
        if source == "library":
            names = list(fits)
            # Commoner kinds of thing turn up more often, but not in proportion: a room is not half chairs.
            weight = np.sqrt([self.library.objects[fits[n][0]].get("name_count", 1) for n in names])
            name = names[rng.choice(len(names), p=weight / weight.sum())]
            index = fits[name][int(rng.integers(len(fits[name])))]
            return name, lambda parts, rng, pick, height: self.library.build(index, parts, rng, pick, height)
        if source == "form":
            kind = forms._choice(rng, FORM_WEIGHTS)
            return kind, forms.FORMS[kind]
        if source == "composed":
            return "composed", composed
        if variant == "held_out_objects":
            kind = list(furnished.HELD_OUT)[int(rng.integers(len(furnished.HELD_OUT)))]
            return kind, furnished.HELD_OUT[kind][0]
        if top:
            kind = ON_TOP_CLASSIC[int(rng.integers(len(ON_TOP_CLASSIC)))]
        else:
            kind = forms._choice(rng, {k: furnished.CATEGORIES[k][1] for k in CLASSIC})
        return kind, furnished.CATEGORIES[kind][0]


def _holds_things(kind: str, mount: str, high: float) -> bool:
    return mount in ("floor", "wallside", "wall") and 0.3 <= high <= 1.6 and any(word in kind for word in BASE_WORDS)


def sample_room(rng: np.random.Generator, catalog: Catalog, variant: str = "standard") -> Scene:
    """A furnished room of the second version.

    "held_out_objects" fills it only with kinds of thing training rooms never have, and
    "held_out_models" with models they never have, of kinds they do. "shuffled_materials" makes
    every part of a random material. "big_room" and "small_room" are outside the sizes training
    covers, and "cluttered" holds far more than a training room does. "blocked" is a standard room
    with a few more things standing inside the arm's reach, in the way of its moves.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    low, high = ROOMS.get(variant, ROOMS["standard"])
    width, depth = np.exp(rng.uniform(np.log(low), np.log(high), size=2))
    if variant in HEIGHTS:
        height = rng.uniform(*HEIGHTS[variant])
    else:  # mostly ordinary ceilings, sometimes a hall
        height = rng.uniform(2.3, 3.2) if rng.random() < 0.7 else rng.uniform(3.2, 5.0)
    scene, layout, everything, picker = start_scene(rng, (), (), shuffled=variant == "shuffled_materials",
                                                    sample=forms.sample_material, material_names=tuple(forms.MATERIALS),
                                                    surface_types=catalog.surface_types, size=(float(width), float(depth), float(height)))
    if variant == "blocked":  # before anything is placed, so the room's own furniture keeps clear of the waiting arm too
        c, s = np.cos(scene.yaw), np.sin(scene.yaw)
        middle = np.array([*(np.asarray(scene.base) + [c * READY_BOX["centre"][0], -s * READY_BOX["centre"][0]]), 0.0])
        layout.taken.append((furnished._footprint(middle, np.array(READY_BOX["half"]), -scene.yaw), READY_BOX["low"], READY_BOX["high"]))
    counts = list(FLOOR_COUNTS)
    if variant == "cluttered":
        wanted, tops_wanted = (int(rng.integers(a, b + 1)) for a, b in (CLUTTER["floor"], CLUTTER["top"]))
    else:
        wanted = counts[rng.choice(len(counts), p=list(FLOOR_COUNTS.values()))]
        tops_wanted = int(rng.integers(TOP_COUNT[0], TOP_COUNT[1] + 1))
    bases: list[int] = []  # places in layout.taken that small things can stand on
    rugs = 0
    for i in range(wanted):
        drawn = catalog.draw(rng, variant, top=False)
        if drawn is None:
            break
        kind, builder = drawn
        if kind == "rug":
            rugs += 1
            if rugs > 2:
                continue
        roles: dict = {}
        mark = len(scene.materials)
        parts = Parts(f"{kind}_{i}")
        half_x, half_y, low_z, high_z, mount = builder(parts, rng, picker(roles), height)
        if mount == "top":
            mount = "floor"
        spot = layout.place(rng, (half_x, half_y + (0.06 if kind == "curtain" else 0.0)), low_z, high_z, "wall" if kind == "curtain" else mount)
        if spot is None:
            del scene.materials[mark:]  # nothing was built from them
            continue
        centre, yaw = spot
        parts.move(_yaw_matrix(yaw), centre)
        everything.append(parts)
        scene.objects.append({"kind": kind, "center": centre.tolist(), "yaw": float(yaw), "half": [float(half_x), float(half_y)],
                              "low": float(low_z), "high": float(high_z), "materials": roles, "form": parts.form})
        if _holds_things(kind, mount, high_z):
            bases.append(len(layout.taken) - 1)
    if variant == "blocked":
        near_wanted, placed, tries = int(rng.integers(NEAR_COUNT[0], NEAR_COUNT[1] + 1)), 0, 0
        while placed < near_wanted and tries < 60:
            tries += 1
            drawn = catalog.draw(rng, variant, top=False)
            if drawn is None:
                break
            kind, builder = drawn
            roles, mark = {}, len(scene.materials)
            parts = Parts(f"{kind}_near{placed}")
            half_x, half_y, low_z, high_z, mount = builder(parts, rng, picker(roles), height)
            spot = None
            if mount in ("floor", "wallside", "top") and max(half_x, half_y) <= NEAR_LARGEST and kind not in ("rug", "curtain"):
                spot = layout.place_near(rng, (half_x, half_y), low_z, high_z, np.asarray(scene.base), NEAR_RING)
            if spot is None:
                del scene.materials[mark:]
                continue
            centre, yaw = spot
            parts.move(_yaw_matrix(yaw), centre)
            everything.append(parts)
            scene.objects.append({"kind": kind, "near": True, "center": centre.tolist(), "yaw": float(yaw),
                                  "half": [float(half_x), float(half_y)], "low": float(low_z), "high": float(high_z),
                                  "materials": roles, "form": parts.form})
            placed += 1
    for j in range(tops_wanted if bases else 0):
        drawn = catalog.draw(rng, variant, top=True)
        if drawn is None:
            break
        kind, builder = drawn
        roles, mark = {}, len(scene.materials)
        parts = Parts(f"{kind}_{wanted + j}")
        half_x, half_y, low_z, high_z, _ = builder(parts, rng, picker(roles), height)
        for _ in range(4):
            base = bases[int(rng.integers(len(bases)))]
            spot = layout.place_on(rng, base, 0.8, (half_x, half_y), high_z)
            if spot is not None:
                break
        if spot is None:
            del scene.materials[mark:]
            continue
        centre, yaw = spot
        centre = centre + [0.0, 0.0, -EMBED - _lowest(parts)]  # sunk into the top as it would be into a floor
        parts.move(_yaw_matrix(yaw), centre)
        everything.append(parts)
        scene.objects.append({"kind": kind, "on": True, "center": centre.tolist(), "yaw": float(yaw),
                              "half": [float(half_x), float(half_y)], "low": float(low_z), "high": float(high_z),
                              "materials": roles, "form": parts.form})
    return finish_scene(scene, everything)
