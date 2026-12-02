"""Furniture in many forms, for the second version of the furnished generator.

furnished.py builds each kind of object as one shape with a few sizes. Here a kind is put together
from structural choices (which base, which back, arms or not, padded or not), so one builder makes
many different things, and each form draws its materials from what such a thing is really made of:
an armchair is upholstered, a folding chair is steel tube and sheet metal. The form is then what
tells a viewer how a part will bounce, as it does in a real room.

Builders have furnished.py's interface: they fill `parts` in the object's own frame (origin on the
floor under its middle, z up, back toward -y) and return (half width, half depth, lowest z,
highest z, mount). They also write the choices they made to `parts.form`.

furnished.py's own builders are left as they are: scenes of existing datasets are rebuilt from
their seeds, and must come out the same.
"""

from __future__ import annotations

import numpy as np

from catcher.room import Material

from . import furnished
from .furnished import EMBED, Parts

# name: restitution low, high; friction low, high. The three added here are guesses in the same
# spirit as furnished.MATERIALS, placed between the entries they resemble, not measurements.
MATERIALS = {
    **furnished.MATERIALS,
    "leather": (0.30, 0.48, 0.35, 0.50),  # firmer than woven upholstery
    "mesh_fabric": (0.18, 0.38, 0.35, 0.55),  # stretched over a frame, as on an office chair's back
    "wicker": (0.35, 0.52, 0.30, 0.45),
}
SOFT = ("upholstery", "leather", "mesh_fabric", "foam", "pillow")


def sample_material(rng: np.random.Generator, name: str) -> Material:
    e_low, e_high, f_low, f_high = MATERIALS[name]
    return Material(name, restitution=float(rng.uniform(e_low, e_high)), friction=float(rng.uniform(f_low, f_high)))


def _choice(rng: np.random.Generator, weights: dict):
    names = list(weights)
    p = np.array(list(weights.values()), dtype=float)
    return names[rng.choice(len(names), p=p / p.sum())]


def _bar(parts: Parts, part: str, a, b, half, material: Material) -> None:
    """A straight bar from a to b, reaching EMBED past both ends. `half` is its half width, or
    (across, the other way) for one that isn't square; across is level."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    along = (b - a) / np.linalg.norm(b - a)
    across = np.cross([0.0, 0.0, 1.0], along)
    across = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(across) < 1e-9 else across / np.linalg.norm(across)
    hx, hy = (half, half) if np.isscalar(half) else half
    parts.box(part, (a + b) / 2, [hx, hy, np.linalg.norm(b - a) / 2 + EMBED], material,
              axes=np.column_stack([across, np.cross(along, across), along]))


def _leaning_panel(parts: Parts, part: str, bottom, half_width: float, height: float, half_thick: float, lean: float,
                   material: Material) -> None:
    """A panel standing on the middle of its bottom edge and leaning back, toward -y, by `lean` radians."""
    c, s = np.cos(lean), np.sin(lean)
    up, out = np.array([0.0, -s, c]), np.array([0.0, c, s])
    parts.box(part, np.asarray(bottom, float) + up * height / 2, [half_width, half_thick, height / 2], material,
              axes=np.column_stack([[1.0, 0.0, 0.0], out, up]))


def corners(parts: Parts) -> np.ndarray:
    """Every corner of every part, (n, 3)."""
    points = [m.vertices for m in parts.meshes]
    for p in parts.panels:
        u, v = p.u * p.half_extents[0], p.v * p.half_extents[1]
        points.append(np.array([p.center + a * u + b * v for a in (-1, 1) for b in (-1, 1)]))
    for s in parts.spheres:
        points.append(s.center + s.radius * np.concatenate([np.eye(3), -np.eye(3)]))
    return np.concatenate(points)


def _done(parts: Parts, mount: str, **form) -> tuple:
    """What a builder returns, measured from what it built, which it first centres on its footprint
    as the layout expects: a back that leans or a seat that runs forward shifts the middle."""
    parts.form = form
    reach = corners(parts)
    low, high = reach.min(0), reach.max(0)
    parts.move(np.eye(3), np.array([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, 0.0]))
    return float((high[0] - low[0]) / 2), float((high[1] - low[1]) / 2), 0.0, float(high[2]), mount


# ---------------------------------------------------------------- chairs

def _dining_chair(parts, rng, pick):
    w, d, h = rng.uniform(0.19, 0.24), rng.uniform(0.19, 0.23), rng.uniform(0.43, 0.48)
    frame = pick("frame", {"hardwood": 0.8, "steel": 0.2})
    padded = rng.random() < 0.4
    if padded:
        seat = pick("seat", {"upholstery": 0.75, "leather": 0.25})
    else:
        seat = frame if frame.name == "hardwood" else pick("seat", {"plywood": 0.5, "hard_plastic": 0.5})
    t = 0.028 if padded else 0.011
    leg = rng.uniform(0.014, 0.022) if frame.name == "hardwood" else rng.uniform(0.009, 0.013)
    top = h + rng.uniform(0.38, 0.55)
    x, front, rear = w - leg - 0.004, d - leg - 0.004, -d + leg + 0.004
    parts.slab("seat", [-w, -d, h - 2 * t], [w, d, h], seat)
    arms = rng.random() < 0.15
    arm_h = h + rng.uniform(0.18, 0.24)
    for i, sx in enumerate((-1, 1)):
        _bar(parts, f"leg{i}", [sx * x, front, 0.0], [sx * x, front, arm_h if arms else h - 2 * t], leg, frame)
        _bar(parts, f"post{i}", [sx * x, rear, 0.0], [sx * x, rear, top], leg, frame)  # a back leg runs on up as a post of the back
        if arms:
            parts.slab(f"arm{i}", [sx * x - leg - 0.006, rear, arm_h - 0.01], [sx * x + leg + 0.006, d, arm_h + 0.012], frame)
    back = _choice(rng, {"slats": 0.35, "rails": 0.25, "panel": 0.4})
    thin = 0.007
    if back == "slats":
        parts.slab("rail", [-x, rear - thin, top - 0.05], [x, rear + thin, top], frame)
        count = int(rng.integers(3, 6))
        for k in range(count):
            at = (k + 1) / (count + 1) * 2 * x - x
            _bar(parts, f"slat{k}", [at, rear, h], [at, rear, top - 0.05], (rng.uniform(0.012, 0.02), 0.005), frame)
    elif back == "rails":
        count = int(rng.integers(2, 4))
        for k in range(count):
            z = top - 0.03 - k * (top - h - 0.1) / count
            parts.slab(f"rail{k}", [-x, rear - thin, z - 0.03], [x, rear + thin, z + 0.03], frame)
    else:
        low = h + rng.uniform(0.08, 0.2)
        pad = padded and rng.random() < 0.7
        parts.slab("back", [-x, rear - (0.02 if pad else thin), low], [x, rear + (0.02 if pad else thin), top], seat if pad else frame)
    stretchers = rng.random() < 0.35
    if stretchers:
        z = rng.uniform(0.1, 0.2)
        for i, sx in enumerate((-1, 1)):
            _bar(parts, f"stretcher{i}", [sx * x, rear, z], [sx * x, front, z], 0.5 * leg, frame)
    return _done(parts, "floor", style="dining", back=back, base="legs", arms=arms, padded=padded, stretchers=stretchers)


def _plastic_chair(parts, rng, pick):
    w, d, h, t = rng.uniform(0.2, 0.24), rng.uniform(0.2, 0.23), rng.uniform(0.42, 0.47), 0.007
    shell = pick("seat", {"hard_plastic": 0.85, "plywood": 0.15})
    frame = pick("frame", {"steel": 0.8, "hardwood": 0.2})
    tube = rng.uniform(0.008, 0.011) if frame.name == "steel" else rng.uniform(0.013, 0.017)
    parts.slab("seat", [-w, -d, h - 2 * t], [w, d, h], shell)
    _leaning_panel(parts, "back", [0.0, -d + t, h - t], w - 0.012, rng.uniform(0.3, 0.42), t, np.radians(rng.uniform(8.0, 16.0)), shell)
    base = _choice(rng, {"legs": 0.7, "sled": 0.3}) if frame.name == "steel" else "legs"
    if base == "legs":
        splay = rng.uniform(0.0, 0.05)
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            _bar(parts, f"leg{i}", [sx * (w - 0.04 + splay), sy * (d - 0.04 + splay), 0.0], [sx * (w - 0.04), sy * (d - 0.04), h - 2 * t],
                 tube, frame)
    else:
        for i, sx in enumerate((-1, 1)):
            x = sx * (w - 0.02)
            _bar(parts, f"runner{i}", [x, -d, tube], [x, d, tube], tube, frame)
            _bar(parts, f"leg{i}", [x, d - 0.02, tube], [x, d - 0.06, h - 2 * t], tube, frame)
            _bar(parts, f"post{i}", [x, -d + 0.02, tube], [x, -d + 0.06, h - 2 * t], tube, frame)
    return _done(parts, "floor", style="plastic", back="shell", base=base, arms=False, padded=False)


def _folding_chair(parts, rng, pick):
    w, d, h = rng.uniform(0.2, 0.23), rng.uniform(0.19, 0.22), rng.uniform(0.42, 0.46)
    frame = pick("frame", {"steel": 0.85, "hardwood": 0.15})
    if frame.name == "steel":
        seat = pick("seat", {"sheet_metal": 0.45, "hard_plastic": 0.35, "upholstery": 0.2})
    else:
        seat = frame if rng.random() < 0.6 else pick("seat", {"plywood": 1.0})
    tube = rng.uniform(0.008, 0.011) if frame.name == "steel" else rng.uniform(0.012, 0.015)
    t = 0.02 if seat.name == "upholstery" else 0.006
    top = h + rng.uniform(0.36, 0.45)
    for i, sx in enumerate((-1, 1)):
        x = sx * (w + tube - 0.002)
        _bar(parts, f"leg{i}", [x, d + 0.06, 0.0], [x, -d - 0.02, top], tube, frame)  # front foot to the top of the back
        _bar(parts, f"brace{i}", [x, -d - 0.08, 0.0], [x, d - 0.02, h - 2 * t], tube, frame)  # rear foot to the front of the seat
    parts.slab("seat", [-w, -d + 0.03, h - 2 * t], [w, d, h], seat)
    parts.slab("back", [-w, -d - 0.02 - 0.006, top - rng.uniform(0.12, 0.2)], [w, -d - 0.02 + 0.006, top], seat)
    return _done(parts, "floor", style="folding", back="panel", base="crossed", arms=False, padded=seat.name == "upholstery")


def _office_chair(parts, rng, pick):
    w, d, h = rng.uniform(0.22, 0.27), rng.uniform(0.21, 0.26), rng.uniform(0.44, 0.52)
    frame = pick("frame", {"hard_plastic": 0.6, "steel": 0.4})
    seat = pick("seat", {"upholstery": 0.5, "mesh_fabric": 0.25, "leather": 0.25})
    back = seat if rng.random() < 0.6 else pick("back", {"mesh_fabric": 0.7, "hard_plastic": 0.3})
    t, reach, hub = rng.uniform(0.03, 0.045), rng.uniform(0.28, 0.34), 0.09
    turn = rng.uniform(0.0, 2 * np.pi)
    for k in range(5):
        tip = reach * np.array([np.cos(turn + 2 * np.pi * k / 5), np.sin(turn + 2 * np.pi * k / 5), 0.0])
        _bar(parts, f"spoke{k}", [0.0, 0.0, hub], tip + [0.0, 0.0, 0.055], (0.02, 0.012), frame)
        parts.frustum(f"caster{k}", tip + [0.0, 0.0, -EMBED], 0.025, 0.025, 0.055 + EMBED, frame, sides=8)
    parts.frustum("column", [0.0, 0.0, hub - 0.03], 0.03, 0.022, h - 2 * t - hub + 0.03 + EMBED, frame, sides=10)
    parts.slab("seat", [-w, -d, h - 2 * t], [w, d, h], seat)
    lean, gap, back_h = np.radians(rng.uniform(6.0, 16.0)), rng.uniform(0.05, 0.12), rng.uniform(0.40, 0.60)
    up, out = np.array([0.0, -np.sin(lean), np.cos(lean)]), np.array([0.0, np.cos(lean), np.sin(lean)])
    bottom = np.array([0.0, -d + 0.02, h]) + gap * up
    _bar(parts, "spine", [0.0, -d + 0.06, h - t], bottom + 0.15 * up - 0.02 * out, (0.03, 0.01), frame)
    _leaning_panel(parts, "back", bottom, w * rng.uniform(0.8, 1.0), back_h, 0.008 if back.name != seat.name else 0.022, lean, back)
    arms = rng.random() < 0.6
    if arms:
        arm_h = h + rng.uniform(0.18, 0.24)
        for i, sx in enumerate((-1, 1)):
            _bar(parts, f"armpost{i}", [sx * (w - 0.015), 0.0, h - t], [sx * (w + 0.03), 0.0, arm_h], 0.012, frame)
            parts.slab(f"arm{i}", [sx * (w + 0.03) - 0.03, -0.12, arm_h - 0.008], [sx * (w + 0.03) + 0.03, 0.12, arm_h + 0.016], frame)
    return _done(parts, "floor", style="office", back="high" if back_h > 0.5 else "low", base="star", arms=arms, padded=True)


def _upholstered(parts, rng, pick, seats: int, seat_width: float, arms: str, feet: bool, chaise: bool = False) -> None:
    """A sofa or armchair body: a base on feet or on the floor, a back, block arms, and one seat
    and one back cushion per seat. Arms and back are padding over a frame; cushions are softer, and
    are a separate piece of the same cover."""
    arm = rng.uniform(0.07, 0.12) if arms != "none" else 0.0
    w, d = seats * seat_width / 2 + arm, rng.uniform(0.40, 0.48)
    seat_h, back_h = rng.uniform(0.40, 0.48), rng.uniform(0.75, 0.98)
    deck = seat_h - rng.uniform(0.09, 0.14)  # the cushions lie on this
    back_t = rng.uniform(0.12, 0.18)
    body = pick("body", {"upholstery": 0.75, "leather": 0.25})
    cushion = pick("cushion", {body.name: 1.0})
    foot_h = rng.uniform(0.05, 0.14) if feet else 0.0
    parts.slab("base", [-w, -d, foot_h - (0.0 if feet else EMBED)], [w, d, deck], body)
    parts.slab("back", [-w, -d, deck - EMBED], [w, -d + back_t, back_h], body)
    if arms != "none":
        arm_h = seat_h + (rng.uniform(0.1, 0.16) if arms == "low" else rng.uniform(0.2, 0.3))
        for i, sx in enumerate((-1, 1)):
            parts.slab(f"arm{i}", [min(sx * w, sx * (w - arm)), -d + EMBED, deck - EMBED], [max(sx * w, sx * (w - arm)), d, arm_h], body)
    inner = w - arm
    extend = rng.uniform(0.45, 0.75) if chaise else 0.0
    side = int(rng.integers(2)) if chaise else -1  # the end seat that runs on forward
    if chaise:
        x0, x1 = sorted([(1 - 2 * side) * inner, (1 - 2 * side) * (inner - seat_width)])
        parts.slab("chaise", [x0 - (arm if side == 1 else 0.0), d - EMBED, foot_h - (0.0 if feet else EMBED)],
                   [x1 + (arm if side == 0 else 0.0), d + extend, deck], body)
    for k in range(seats):
        x0, x1 = -inner + k * 2 * inner / seats + 0.004, -inner + (k + 1) * 2 * inner / seats - 0.004
        long = chaise and k == (0 if side == 1 else seats - 1)
        parts.slab(f"cushion{k}", [x0, -d + back_t - EMBED, deck - EMBED], [x1, d + (extend - 0.01 if long else 0.02), seat_h], cushion)
        parts.slab(f"pad{k}", [x0, -d + back_t - EMBED, seat_h - EMBED], [x1, -d + back_t + rng.uniform(0.08, 0.13), back_h - rng.uniform(0.0, 0.08)],
                   cushion)
    if feet:
        wood = pick("frame", {"hardwood": 0.7, "steel": 0.3})
        r = rng.uniform(0.014, 0.022)
        spots = [(sx * (w - 0.05), sy * (d - 0.05)) for sx in (-1, 1) for sy in (-1, 1)]
        if chaise:
            spots += [((1 - 2 * side) * (inner - seat_width + 0.05), d + extend - 0.05), ((1 - 2 * side) * (w - 0.05), d + extend - 0.05)]
        for i, (x, y) in enumerate(spots):
            _bar(parts, f"foot{i}", [x, y, 0.0], [x, y, foot_h], r, wood)


def _armchair(parts, rng, pick):
    arms = _choice(rng, {"high": 0.6, "low": 0.4})
    feet = rng.random() < 0.6
    _upholstered(parts, rng, pick, 1, rng.uniform(0.5, 0.62), arms, feet)
    return _done(parts, "floor", style="armchair", back="high", base="feet" if feet else "skirt", arms=True, padded=True)


def _stool(parts, rng, pick):
    tall = rng.random() < 0.4
    h, r = rng.uniform(0.62, 0.78) if tall else rng.uniform(0.42, 0.5), rng.uniform(0.15, 0.19)
    frame = pick("frame", {"hardwood": 0.5, "steel": 0.5})
    padded = rng.random() < 0.4
    if padded:
        seat = pick("seat", {"upholstery": 0.6, "leather": 0.4})
    else:
        seat = frame if frame.name == "hardwood" else pick("seat", {"hardwood": 0.5, "hard_plastic": 0.3, "sheet_metal": 0.2})
    t = 0.025 if padded else 0.012
    if rng.random() < 0.7:
        parts.frustum("seat", [0.0, 0.0, h - 2 * t], r, r, 2 * t, seat, sides=16)
    else:
        parts.slab("seat", [-r, -r, h - 2 * t], [r, r, h], seat)
    base = _choice(rng, {"legs": 0.7, "pedestal": 0.3}) if frame.name == "steel" else "legs"
    if base == "pedestal":
        parts.frustum("foot", [0.0, 0.0, -EMBED], rng.uniform(0.18, 0.23), 0.16, 0.025 + EMBED, frame, sides=16)
        parts.frustum("column", [0.0, 0.0, 0.015], 0.028, 0.028, h - 2 * t - 0.015 + EMBED, frame, sides=10)
        count = 0
    else:
        count = 3 if rng.random() < 0.25 else 4
        tube = rng.uniform(0.009, 0.012) if frame.name == "steel" else rng.uniform(0.014, 0.019)
        splay, turn = rng.uniform(0.03, 0.1) * (1.4 if tall else 1.0), rng.uniform(0.0, 2 * np.pi)
        ends = []
        for k in range(count):
            way = np.array([np.cos(turn + 2 * np.pi * k / count), np.sin(turn + 2 * np.pi * k / count), 0.0])
            ends.append(((0.7 * r + splay) * way, 0.7 * r * way + [0.0, 0.0, h - 2 * t]))
            _bar(parts, f"leg{k}", *ends[-1], tube, frame)
        if tall:  # a rung to rest feet on, between each pair of legs
            share = rng.uniform(0.25, 0.4)
            rung = [low + share * (high - low) for low, high in ends]
            for k in range(count):
                _bar(parts, f"rung{k}", rung[k], rung[(k + 1) % count], 0.7 * tube, frame)
    return _done(parts, "floor", style="stool", back="none", base=base if base == "pedestal" else f"legs{count}", arms=False,
                 padded=padded, tall=tall)


CHAIRS = {"dining": (_dining_chair, 0.30), "office": (_office_chair, 0.15), "armchair": (_armchair, 0.15),
          "stool": (_stool, 0.15), "plastic": (_plastic_chair, 0.15), "folding": (_folding_chair, 0.10)}


def chair(parts, rng, pick, height):
    return CHAIRS[_choice(rng, {name: weight for name, (_, weight) in CHAIRS.items()})][0](parts, rng, pick)


# ---------------------------------------------------------------- tables

TOPS = {  # what the top of each style of table is made of
    "dining": {"hardwood": 0.5, "laminate": 0.3, "glass": 0.1, "stone": 0.1},
    "coffee": {"hardwood": 0.4, "glass": 0.3, "laminate": 0.2, "stone": 0.1},
    "side": {"hardwood": 0.45, "laminate": 0.2, "glass": 0.15, "steel": 0.1, "wicker": 0.1},
    "pedestal": {"hardwood": 0.4, "laminate": 0.3, "stone": 0.2, "glass": 0.1},
    "trestle": {"hardwood": 0.7, "plywood": 0.3},
    "folding": {"hard_plastic": 0.7, "plywood": 0.3},
}
TABLES = {"dining": 0.30, "coffee": 0.20, "side": 0.15, "pedestal": 0.15, "trestle": 0.10, "folding": 0.10}


def table(parts, rng, pick, height):
    style = _choice(rng, TABLES)
    top = pick("top", TOPS[style])
    if style == "folding" or top.name in ("glass", "stone", "steel"):
        legs = pick("legs", {"steel": 0.75, "hardwood": 0.25} if style != "folding" else {"steel": 1.0})
    elif top.name in ("hardwood", "plywood", "wicker"):
        legs = top if rng.random() < 0.7 else pick("legs", {"steel": 0.6, "hardwood": 0.4})
    else:
        legs = pick("legs", {"steel": 0.5, "hardwood": 0.5})
    t = {"glass": rng.uniform(0.004, 0.007), "steel": rng.uniform(0.003, 0.006)}.get(top.name, rng.uniform(0.011, 0.024))
    w, d, h = {"dining": (rng.uniform(0.55, 1.0), rng.uniform(0.36, 0.5), rng.uniform(0.72, 0.78)),
               "coffee": (rng.uniform(0.4, 0.65), rng.uniform(0.25, 0.4), rng.uniform(0.35, 0.48)),
               "side": (rng.uniform(0.2, 0.3), rng.uniform(0.2, 0.3), rng.uniform(0.45, 0.65)),
               "pedestal": (rng.uniform(0.3, 0.6), 0.0, rng.uniform(1.0, 1.1) if rng.random() < 0.2 else rng.uniform(0.7, 0.76)),
               "trestle": (rng.uniform(0.6, 1.0), rng.uniform(0.36, 0.45), rng.uniform(0.72, 0.78)),
               "folding": (rng.uniform(0.6, 0.9), rng.uniform(0.3, 0.4), rng.uniform(0.72, 0.75))}[style]
    under = h - 2 * t
    # Bars reach EMBED past their ends, which is more than a glass or steel top is thick, so legs stop half of it short.
    thick = rng.uniform(0.02, 0.032) if legs.name != "steel" else rng.uniform(0.011, 0.018)
    form = {"style": style, "top": "rectangle", "base": "legs", "apron": False, "shelf": False}
    if style == "pedestal" or (style == "side" and rng.random() < 0.4):
        radius = w
        form.update(top="round", base="pedestal")
        parts.frustum("top", [0.0, 0.0, under], radius, radius, 2 * t, top, sides=24)
        parts.frustum("foot", [0.0, 0.0, -EMBED], rng.uniform(0.45, 0.6) * radius + 0.05, 0.4 * radius + 0.04, 0.03 + EMBED, legs, sides=16)
        parts.frustum("leg0", [0.0, 0.0, 0.02], rng.uniform(0.03, 0.055), 0.03, under - 0.02 + EMBED / 2, legs, sides=10)
        return _done(parts, "floor", **form)
    parts.slab("top", [-w, -d, under], [w, d, h], top)
    if style == "trestle":
        form["base"] = "trestle"
        x = w - rng.uniform(0.12, 0.25)
        for i, sx in enumerate((-1, 1)):  # an A at each end: two legs leaning together under the top
            for j, sy in enumerate((-1, 1)):
                _bar(parts, f"leg{2 * i + j}", [sx * x, sy * (d - 0.05), 0.0], [sx * x, sy * 0.04, under - EMBED / 2], thick, legs)
        z = rng.uniform(0.3, 0.5)
        _bar(parts, "stretcher", [-x, 0.0, z], [x, 0.0, z], (0.012, 0.035), legs)
    elif style == "folding":
        form["base"] = "loops"
        x = w - rng.uniform(0.15, 0.3)
        for i, sx in enumerate((-1, 1)):  # a tube loop at each end
            for j, sy in enumerate((-1, 1)):
                _bar(parts, f"leg{2 * i + j}", [sx * x, sy * (d - 0.06), thick], [sx * x, sy * (d - 0.06), under - EMBED / 2], thick, legs)
            _bar(parts, f"runner{i}", [sx * x, -d + 0.06, thick], [sx * x, d - 0.06, thick], thick, legs)
    elif style in ("coffee", "side") and rng.random() < 0.25:
        form["base"] = "panels"  # a slab at each end
        for i, sx in enumerate((-1, 1)):
            parts.slab(f"leg{i}", [sx * (w - 0.05) - 0.015, -d + 0.03, -EMBED], [sx * (w - 0.05) + 0.015, d - 0.03, under + EMBED / 2], legs)
    else:
        splay = rng.uniform(0.0, 0.06) if rng.random() < 0.3 else 0.0
        inset = thick + rng.uniform(0.01, 0.06)
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            _bar(parts, f"leg{i}", [sx * (w - inset + splay), sy * (d - inset + splay), 0.0], [sx * (w - inset), sy * (d - inset), under - EMBED / 2],
                 thick, legs)
        if style == "dining" and legs.name != "steel" and not splay and rng.random() < 0.7:
            form["apron"] = True  # rails under the top, from leg to leg
            drop = rng.uniform(0.06, 0.1)
            for i, sy in enumerate((-1, 1)):
                parts.slab(f"apron{i}", [-w + inset, sy * (d - inset) - 0.01, under - drop], [w - inset, sy * (d - inset) + 0.01, under + EMBED / 2], legs)
            for i, sx in enumerate((-1, 1)):
                parts.slab(f"apron{2 + i}", [sx * (w - inset) - 0.01, -d + inset, under - drop], [sx * (w - inset) + 0.01, d - inset, under + EMBED / 2], legs)
        if style in ("coffee", "side") and not splay and rng.random() < 0.4:
            form["shelf"] = True
            z = rng.uniform(0.1, 0.2)
            parts.slab("shelf", [-w + inset, -d + inset, z - 0.01], [w - inset, d - inset, z + 0.01], legs)
    return _done(parts, "floor", **form)


# ---------------------------------------------------------------- sofas

SOFAS = {"arms": 0.45, "sectional": 0.2, "wood_frame": 0.2, "armless": 0.15}


def _wood_frame_sofa(parts, rng, pick, seats: int):
    """A bare wooden frame with loose cushions on it: hard rails and legs around soft seats."""
    seat_width = rng.uniform(0.52, 0.62)
    w, d = seats * seat_width / 2 + 0.04, rng.uniform(0.38, 0.45)
    seat_h, back_h, arm_h = rng.uniform(0.38, 0.45), rng.uniform(0.72, 0.85), rng.uniform(0.55, 0.65)
    deck, r = seat_h - rng.uniform(0.1, 0.14), rng.uniform(0.016, 0.024)
    frame = pick("frame", {"hardwood": 0.8, "steel": 0.1, "wicker": 0.1})
    cushion = pick("cushion", {"upholstery": 0.8, "leather": 0.2})
    parts.slab("deck", [-w, -d, deck - 0.03], [w, d, deck], frame)
    for i, sx in enumerate((-1, 1)):
        x = sx * (w - r)
        _bar(parts, f"leg{i}", [x, d - r, 0.0], [x, d - r, arm_h], r, frame)
        _bar(parts, f"post{i}", [x, -d + r, 0.0], [x, -d + r, back_h], r, frame)
        parts.slab(f"arm{i}", [x - r - 0.008, -d + r, arm_h - 0.012], [x + r + 0.008, d, arm_h + 0.012], frame)
    count = int(rng.integers(1, 3))
    for k in range(count):
        z = back_h - 0.03 - k * (back_h - seat_h - 0.1) / count
        parts.slab(f"rail{k}", [-w + r, -d, z - 0.03], [w - r, -d + 2 * r, z + 0.03], frame)
    inner = w - 2 * r - 0.012
    for k in range(seats):
        x0, x1 = -inner + k * 2 * inner / seats + 0.004, -inner + (k + 1) * 2 * inner / seats - 0.004
        parts.slab(f"cushion{k}", [x0, -d + 2 * r, deck - EMBED], [x1, d, seat_h], cushion)
        _leaning_panel(parts, f"pad{k}", [(x0 + x1) / 2, -d + 2 * r + 0.1, seat_h - EMBED], (x1 - x0) / 2, back_h - seat_h - 0.04, 0.055,
                       np.radians(rng.uniform(4.0, 10.0)), cushion)


def sofa(parts, rng, pick, height):
    style = _choice(rng, SOFAS)
    seats = int(_choice(rng, {2: 0.4, 3: 0.45, 4: 0.15}))
    feet = rng.random() < 0.65
    if style == "wood_frame":
        _wood_frame_sofa(parts, rng, pick, seats)
        feet = True
    else:
        arms = "none" if style == "armless" else _choice(rng, {"high": 0.65, "low": 0.35})
        _upholstered(parts, rng, pick, seats, rng.uniform(0.52, 0.64), arms, feet, chaise=style == "sectional")
    return _done(parts, "wallside", style=style, seats=seats, base="feet" if feet else "skirt")


FORMS = {"chair": chair, "table": table, "sofa": sofa}
