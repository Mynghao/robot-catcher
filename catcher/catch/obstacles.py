"""What the arm can run into: a room's surfaces near the robot, and how far the arm is from them.

The dataset keeps a room as the patches the model reads, which are not all of its surfaces. So a
room is made again from the dataset's own recipe (its seed and the room's number give the same
room; the description kept with the dataset is checked against it), and kept as the cells of a
2 cm grid that one of its surfaces passes through, out to where the arm reaches.

`Field` is the distance from every cell of that grid to the nearest such cell, and `ArmShape` the
arm as a chain of spheres along its links and cup. The arm's clearance is the least distance of a
sphere's surface from a room surface or the floor; below zero, the arm is in something. Distances
are between cell centres, so they are good to about 2 cm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from catcher.mujoco_scene import CUP_RADIUS

from .arm import LINK_RADIUS, Arm

CELL = 0.02  # m
REACH = 1.3  # m from the base, sideways: the arm's own reach and the width of its links
TOP = 1.76  # m: as high as the grid goes
CAP = 0.2  # m: distances are not followed further than this
SHAPE = (round(2 * REACH / CELL), round(2 * REACH / CELL), round(TOP / CELL))
ORIGIN = np.array([-REACH, -REACH, 0.0])


def variant_of(meta: dict, room_id: int) -> str:
    """The kind of room a dataset's room number is, from the plan in its meta.json."""
    first = 0
    for group in meta["plan"]:
        if room_id < first + group["scenes"]:
            return group["variant"]
        first += group["scenes"]
    raise ValueError(f"room {room_id} is past the dataset's {first} rooms")


def rebuild_room(meta: dict, room_id: int, description: dict | None = None):
    """The room as it was generated (catcher.trajectory.furnished.Scene). With the description the
    dataset kept of it, checks that this is the same room and not one from changed code."""
    from catcher.trajectory.furnished import describe
    from catcher.trajectory.generate_furnished import catalog_of
    from catcher.trajectory.rooms import sample_room

    rng = np.random.default_rng(np.random.SeedSequence([meta["seed"], room_id]))
    scene = sample_room(rng, catalog_of(meta["world"]), variant_of(meta, room_id))
    if description is not None and not _same(json.loads(json.dumps(describe(scene))), description):
        raise ValueError(f"room {room_id} does not come out as the dataset has it: the room generator has changed since")
    return scene


SHELL_PANELS = ("floor", "ceiling", "wall_x-", "wall_x+", "wall_y-", "wall_y+")


def room_geometry(scene) -> dict[str, np.ndarray]:
    """A rebuilt room's solid surfaces as plain arrays, for drawing it (render.scene_model): its
    panels (centre, normal, u, half-extents; `panel_shell` marks the floor, ceiling and outer
    walls), spheres (centre, radius) and triangle meshes (all vertices and faces in one array each,
    `mesh_span` giving each mesh's first vertex, vertex count, first face and face count), with
    the material of each as an index into `materials`."""
    room = scene.room
    names = sorted({x.material.name for x in [*room.panels, *room.spheres, *room.meshes]})
    of = lambda things: np.array([names.index(x.material.name) for x in things], np.int16)  # noqa: E731
    vertices, faces, spans = [np.zeros((0, 3))], [np.zeros((0, 3), np.int64)], []
    for mesh in room.meshes:
        spans.append((sum(len(v) for v in vertices), len(mesh.vertices), sum(len(f) for f in faces), len(mesh.faces)))
        vertices.append(mesh.vertices)
        faces.append(mesh.faces)
    return {"panels": np.array([[*p.center, *p.normal, *p.u, *p.half_extents] for p in room.panels], np.float32).reshape(-1, 11),
            "panel_material": of(room.panels), "panel_shell": np.array([p.name in SHELL_PANELS for p in room.panels], bool),
            "spheres": np.array([[*s.center, s.radius] for s in room.spheres], np.float32).reshape(-1, 4),
            "sphere_material": of(room.spheres), "mesh_vertices": np.concatenate(vertices).astype(np.float32),
            "mesh_faces": np.concatenate(faces).astype(np.int32), "mesh_span": np.array(spans, np.int64).reshape(-1, 4),
            "mesh_material": of(room.meshes), "materials": np.array(names)}


def _same(a, b) -> bool:
    """Whether two descriptions are the same room. Numbers may differ in their last digits: the
    same arithmetic on another processor does not always round the same way."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def room_cells(scene, seed: int = 0) -> np.ndarray:
    """The grid cells (V, 3) within the arm's reach that hold a point of the room's surfaces, the
    floor left out (ArmShape.clearance knows the floor is there). Every panel, sphere and mesh
    triangle of the room is covered with points closer together than a cell."""
    rng = np.random.default_rng(seed)
    room, step = scene.room, 0.6 * CELL
    low, high = np.array([-REACH, -REACH, 0.5 * CELL]), np.array([REACH, REACH, TOP])
    far = float(np.linalg.norm(np.maximum(np.abs(low), np.abs(high))))  # no point of the grid is further from the base
    points = []
    for panel in room.panels:
        v = np.cross(panel.normal, panel.u)
        spans = []
        for axis, half in zip((panel.u, v), panel.half_extents):
            middle = -float(panel.center @ axis)  # where along the panel the base is
            spans.append(np.arange(max(-half, middle - far), min(half, middle + far) + step, step))
        if len(spans[0]) and len(spans[1]) and abs(float(panel.center @ panel.normal)) < far:
            a, b = np.meshgrid(*spans, indexing="ij")
            points.append(panel.center + a.reshape(-1, 1) * panel.u + b.reshape(-1, 1) * v)
    for sphere in room.spheres:
        if np.all(sphere.center + sphere.radius > low) and np.all(sphere.center - sphere.radius < high):
            direction = rng.normal(size=(int(4 * sphere.area / step**2) + 50, 3))
            points.append(sphere.center + sphere.radius * direction / np.linalg.norm(direction, axis=1, keepdims=True))
    for mesh in room.meshes:
        tri = mesh.triangles
        tri = tri[np.all(tri.max(1) > low, axis=1) & np.all(tri.min(1) < high, axis=1)]
        if len(tri):
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            tri = np.repeat(tri, np.ceil(3 * area / step**2).astype(int) + 3, axis=0)
            r1, r2 = np.sqrt(rng.random(len(tri)))[:, None], rng.random(len(tri))[:, None]
            points.append(np.concatenate([(1 - r1) * tri[:, 0] + r1 * (1 - r2) * tri[:, 1] + r1 * r2 * tri[:, 2], tri[:, 0], tri[:, 1], tri[:, 2]]))
    points = np.concatenate(points) if points else np.zeros((0, 3))
    points = points[np.all(points > low, axis=1) & np.all(points < high, axis=1)]
    cells = np.floor((points - ORIGIN) / CELL).astype(np.int64)
    cells = cells[((cells >= 0) & (cells < SHAPE)).all(1)]
    return np.unique(cells, axis=0).astype(np.uint8)


class Field:
    """Distance (m, at most CAP) from each cell of the grid to the nearest cell holding a surface."""

    def __init__(self, cells: np.ndarray):
        far = np.float32(4 * CAP**2)
        square = np.full(SHAPE, far, np.float32)
        square[tuple(np.asarray(cells, np.int64).T)] = 0.0
        # Squared distance along x, then y, then z: for each, the least over the cells in line of
        # what they hold plus the square of how far off they are. Exact, out to CAP.
        for axis in range(3):
            best = square.copy()
            for shift in range(1, int(np.ceil(CAP / CELL)) + 1):
                ahead, behind = [slice(None)] * 3, [slice(None)] * 3
                ahead[axis], behind[axis] = slice(shift, None), slice(None, -shift)
                ahead, behind = tuple(ahead), tuple(behind)
                cost = np.float32((shift * CELL) ** 2)
                np.minimum(best[ahead], square[behind] + cost, out=best[ahead])
                np.minimum(best[behind], square[ahead] + cost, out=best[behind])
            square = best
        self.distance = np.minimum(np.sqrt(square), CAP)

    def at(self, points: np.ndarray) -> np.ndarray:
        """Distance to the nearest surface at points (..., 3); CAP outside the grid."""
        index = np.floor((points - ORIGIN) / CELL).astype(np.int64)
        inside = ((index >= 0) & (index < SHAPE)).all(-1)
        index = np.clip(index, 0, np.array(SHAPE) - 1)
        return np.where(inside, self.distance[index[..., 0], index[..., 1], index[..., 2]], CAP)


class ArmShape:
    """The arm as spheres: along the links from the shoulder to the last joint (the radius the ball
    test uses for a link), and along the cup. The column below the shoulder is left out: nothing
    in a room stands within 45 cm of the base."""

    def __init__(self, arm: Arm, spacing: float = 0.035):
        self.arm = arm
        _, _, origins = arm.kinematics(np.zeros((1, 7)), jacobian=False)
        mouth, _, _ = arm.kinematics(np.zeros((1, 7)), jacobian=False)
        chain = np.concatenate([origins[0, 1:], mouth], axis=0)  # shoulder ... last joint, cup mouth
        self.segment, self.share, radius = [], [], []
        for s, length in enumerate(np.linalg.norm(np.diff(chain, axis=0), axis=1)):
            n = max(2, int(np.ceil(length / spacing)) + 1)
            self.segment += [s] * n
            self.share += list(np.linspace(0.0, 1.0, n))
            radius += [CUP_RADIUS + 0.005 if s == len(chain) - 2 else LINK_RADIUS] * n
        self.segment, self.share, self.radius = np.array(self.segment), np.array(self.share)[:, None], np.array(radius)

    def spheres(self, q: np.ndarray) -> np.ndarray:
        """Sphere centres (n, S, 3) for joint angles (n, 7)."""
        mouth, _, origins = self.arm.kinematics(q, jacobian=False)
        chain = np.concatenate([origins[:, 1:], mouth[:, None]], axis=1)
        a, b = chain[:, self.segment], chain[:, self.segment + 1]
        return a + self.share * (b - a)

    def clearance(self, q: np.ndarray, field: Field | None) -> np.ndarray:
        """Least distance (n,) from the arm's surface to a room surface or the floor; negative inside one."""
        centres = self.spheres(np.atleast_2d(q))
        gap = centres[..., 2] - self.radius  # to the floor
        if field is not None:
            gap = np.minimum(gap, field.at(centres) - self.radius)
        return gap.min(-1)


def save_cells(path: Path, rooms: np.ndarray, cells: list[np.ndarray]) -> None:
    count = np.array([len(c) for c in cells], np.int64)
    np.savez_compressed(path, room=np.asarray(rooms, np.int64), count=count, first=np.concatenate([[0], np.cumsum(count)[:-1]]),
                        cells=np.concatenate(cells) if cells else np.zeros((0, 3), np.uint8))


def load_fields(path: Path | str) -> dict[int, np.ndarray]:
    """The surface cells of each room in a file save_cells wrote, by the room's number in its split."""
    data = np.load(path)
    return {int(room): data["cells"][first:first + count] for room, first, count in zip(data["room"], data["first"], data["count"])}
