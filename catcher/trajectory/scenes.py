"""Random rooms with objects, for bounce data: boxes, tables, boards, spheres and blob meshes.

A scene is a box room (as in Stage 1: random size, rotated about z, robot inside) holding a few
obstacles. Everything shares one material, so the bounce law is the only physics to learn.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from catcher.room import Material, Panel, Room, Sphere, TriangleMesh, box_room

# What a surface is, for metrics and plots. The first three are the room's shell.
SURFACE_TYPES = ("floor", "ceiling", "wall", "sphere", "box", "table", "board", "mesh")
OBJECT_KINDS = ("sphere", "box", "table", "board", "mesh")
OBJECT_KIND_WEIGHTS = (0.25, 0.20, 0.15, 0.15, 0.25)
OBJECT_COUNT_WEIGHTS = (0.08, 0.22, 0.30, 0.25, 0.15)  # 0 to 4 objects


def surface_type(name: str) -> int:
    return SURFACE_TYPES.index(name.split("_")[0])


@dataclass
class Scene:
    room: Room  # geometry in the robot base frame, ready for the simulator
    width: float
    depth: float
    height: float
    yaw: float
    base: np.ndarray  # robot base position in room coordinates (x, y)
    objects: list[dict] = field(default_factory=list)  # kind and parameters of each object, room coordinates
    surface_types: tuple = SURFACE_TYPES  # what a surface's name can start with; the first three are the shell
    # Furnished scenes (furnished.py) only. Every convex solid as (outward normals (F, 3), offsets (F,))
    # in the robot base frame: a point is inside where normals @ point < offsets for all F.
    solids: list | None = None
    keepouts: list = field(default_factory=list)  # more volumes in that form that no throw starts in
    materials: list = field(default_factory=list)  # every Material in the scene; bounces refer to it by index

    def surface_type(self, name: str) -> int:
        return self.surface_types.index(name.split("_")[0])

    def inside_solid(self, points: np.ndarray, margin: float = 0.0, keepouts: bool = False) -> np.ndarray:
        """Where a point is deeper than `margin` inside a convex solid or sphere. A negative margin
        also counts points that close outside (a little generously near edges)."""
        inside = np.zeros(points.shape[:-1], dtype=bool)
        for normals, offsets in (self.solids or []) + (self.keepouts if keepouts else []):
            inside |= (points @ normals.T - offsets < -margin).all(-1)
        for sphere in self.room.spheres:
            inside |= np.linalg.norm(points - sphere.center, axis=-1) < sphere.radius - margin
        return inside

    def to_world(self, points: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        xy = points[..., :2] - self.base
        return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1], points[..., 2]], axis=-1)

    def to_local(self, points: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x, y = points[..., 0], points[..., 1]
        return np.stack([c * x + s * y + self.base[0], -s * x + c * y + self.base[1], points[..., 2]], axis=-1)

    def rotate(self, vectors: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([c * vectors[..., 0] - s * vectors[..., 1], s * vectors[..., 0] + c * vectors[..., 1],
                         vectors[..., 2]], axis=-1)

    def inside_room(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        local = self.to_local(points)
        half = np.array([self.width / 2, self.depth / 2])
        return ((np.abs(local[..., :2]) <= half - margin).all(-1)
                & (local[..., 2] >= margin) & (local[..., 2] <= self.height - margin))

    def in_free_space(self, points: np.ndarray, margin: float = 0.05) -> np.ndarray:
        """Inside the room and clear of every solid object by `margin`.

        Conservative: a mesh counts as its bounding sphere and a table as its whole footprint
        down to the floor. Boards are thin sheets, so nothing is inside them.
        """
        local = self.to_local(points)
        clear = self.inside_room(points, margin)
        if self.solids is not None:
            return clear & ~self.inside_solid(points, -margin, keepouts=True)
        for item in self.objects:
            offset = local - np.array(item["center"])
            if item["kind"] == "sphere":
                clear &= np.linalg.norm(offset, axis=-1) > item["radius"] + margin
            elif item["kind"] == "mesh":
                clear &= np.linalg.norm(offset, axis=-1) > 1.35 * max(item["scale"]) + margin
            elif item["kind"] in ("box", "table"):
                if item["kind"] == "box":
                    half = np.array(item["half"])
                else:  # the centre stored for a table is the foot of it, on the floor
                    half = np.array([*item["top_half"][:2], item["height"] / 2])
                    offset = offset - np.array([0.0, 0.0, item["height"] / 2])
                c, s = np.cos(item["yaw"]), np.sin(item["yaw"])
                along = np.stack([c * offset[..., 0] + s * offset[..., 1], -s * offset[..., 0] + c * offset[..., 1],
                                  offset[..., 2]], axis=-1)
                clear &= ~(np.abs(along) < half + margin).all(-1)
        return clear


def _yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q[:, [1, 0, 2]]


def box_panels(name: str, center: np.ndarray, half: np.ndarray, axes: np.ndarray, material: Material) -> list[Panel]:
    """Six outward-facing faces of a box whose axes are the columns of `axes`."""
    panels = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sign in (1.0, -1.0):
            # Panel's v axis is normal x u, which is +/- axes[:, k]; either way it spans half[k].
            panels.append(Panel(f"{name}_{'xyz'[i]}{'+' if sign > 0 else '-'}", center + sign * half[i] * axes[:, i],
                                sign * axes[:, i], axes[:, j], (half[j], half[k]), material))
    return panels


def icosphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit-sphere mesh: 20 * 4**level outward-facing triangles."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi),
                (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
    vertices = [np.array(v) / np.linalg.norm(v) for v in vertices]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        midpoints: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in midpoints:
                m = vertices[a] + vertices[b]
                vertices.append(m / np.linalg.norm(m))
                midpoints[key] = len(vertices) - 1
            return midpoints[key]

        split = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = split
    return np.array(vertices), np.array(faces)


def blob_mesh(name: str, rng: np.random.Generator, center: np.ndarray, scale: np.ndarray, level: int,
              material: Material) -> TriangleMesh:
    """A lumpy, rock-like closed mesh: an icosphere with a smooth random radius, stretched and rotated."""
    directions, faces = icosphere(level)
    radius = np.ones(len(directions))
    for _ in range(4):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        radius += rng.uniform(-0.12, 0.12) * np.cos(rng.uniform(2.0, 5.0) * (directions @ axis) + rng.uniform(0, 2 * np.pi))
    radius = np.clip(radius, 0.65, 1.35)
    vertices = (directions * radius[:, None] * scale) @ _random_rotation(rng).T + center
    return TriangleMesh(name, vertices, faces, material)


def _place(rng: np.random.Generator, width: float, depth: float, base: np.ndarray, radius_xy: float,
           placed: list[tuple[np.ndarray, float]], center_z, radius: float) -> np.ndarray | None:
    """A spot for an object inside the walls, clear of the robot and of other objects' bounding spheres."""
    limit = np.array([width / 2, depth / 2]) - radius_xy - 0.05
    if np.any(limit <= 0):
        return None
    for _ in range(40):
        center = np.array([*rng.uniform(-limit, limit), center_z()])
        if np.linalg.norm(center[:2] - base) < radius_xy + 0.4:
            continue
        if all(np.linalg.norm(center - c) > radius + r + 0.1 for c, r in placed):
            return center
    return None


def sample_scene(rng: np.random.Generator, material: Material) -> Scene:
    width, depth = rng.uniform(3.5, 7.0, size=2)
    height = rng.uniform(2.5, 4.5)
    limit = np.array([width / 2 - 1.0, depth / 2 - 1.0])
    scene = Scene(None, width, depth, height, rng.uniform(-np.pi, np.pi), rng.uniform(-limit, limit))

    local = box_room([-width / 2, -depth / 2, 0.0], [width / 2, depth / 2, height])
    panels, spheres, meshes = list(local.panels), [], []
    for p in panels:
        p.material = material
    placed: list[tuple[np.ndarray, float]] = []
    for i in range(rng.choice(len(OBJECT_COUNT_WEIGHTS), p=OBJECT_COUNT_WEIGHTS)):
        kind = OBJECT_KINDS[rng.choice(len(OBJECT_KINDS), p=OBJECT_KIND_WEIGHTS)]
        name = f"{kind}_{i}"
        if kind == "sphere":
            r = rng.uniform(0.25, 0.6)
            # Either a dome poking out of the floor or a ball in mid-air.
            z = (lambda: rng.uniform(0.0, r)) if rng.random() < 0.4 else (lambda: rng.uniform(r, height - r - 0.05))
            center = _place(rng, width, depth, scene.base, r, placed, z, r)
            if center is None:
                continue
            spheres.append(Sphere(name, center, r, material))
            placed.append((center, r))
            scene.objects.append({"kind": kind, "center": center.tolist(), "radius": r})
        elif kind == "box":
            half = rng.uniform([0.2, 0.2, 0.15], [0.6, 0.6, 0.5])
            yaw = rng.uniform(-np.pi, np.pi)
            radius = float(np.linalg.norm(half))
            center = _place(rng, width, depth, scene.base, float(np.linalg.norm(half[:2])), placed, lambda: half[2], radius)
            if center is None:
                continue
            panels += box_panels(name, center, half, _yaw_matrix(yaw), material)
            placed.append((center, radius))
            scene.objects.append({"kind": kind, "center": center.tolist(), "half": half.tolist(), "yaw": yaw})
        elif kind == "table":
            top = np.array([rng.uniform(0.4, 0.8), rng.uniform(0.3, 0.5), 0.025])
            table_height = rng.uniform(0.6, 0.95)
            yaw = rng.uniform(-np.pi, np.pi)
            axes = _yaw_matrix(yaw)
            radius_xy = float(np.linalg.norm(top[:2]))
            radius = float(np.hypot(radius_xy, table_height / 2))
            center = _place(rng, width, depth, scene.base, radius_xy, placed, lambda: table_height / 2, radius)
            if center is None:
                continue
            foot = np.array([center[0], center[1], 0.0])
            panels += box_panels(f"{name}_top", foot + [0, 0, table_height - top[2]], top, axes, material)
            leg = np.array([0.03, 0.03, (table_height - 2 * top[2]) / 2])
            for j, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                offset = axes @ np.array([sx * (top[0] - 0.09), sy * (top[1] - 0.09), leg[2]])
                panels += box_panels(f"{name}_leg{j}", foot + offset, leg, axes, material)
            placed.append((center, radius))
            scene.objects.append({"kind": kind, "center": foot.tolist(), "top_half": top.tolist(),
                                  "height": table_height, "yaw": yaw})
        elif kind == "board":
            half = (rng.uniform(0.4, 0.9), rng.uniform(0.3, 0.7))
            radius = float(np.hypot(*half))
            if height - radius - 0.05 < 0.2:
                continue
            yaw, tilt = rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(-60.0, 60.0))
            # May dip into the floor, like a ramp; never through the walls or ceiling.
            center = _place(rng, width, depth, scene.base, radius, placed,
                            lambda: rng.uniform(0.2, height - radius - 0.05), radius)
            if center is None:
                continue
            normal = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), np.sin(tilt)])
            panels.append(Panel(name, center, normal, np.cross([0.0, 0.0, 1.0], normal), half, material))
            placed.append((center, radius))
            scene.objects.append({"kind": kind, "center": center.tolist(), "half": list(half),
                                  "yaw": yaw, "tilt": float(tilt)})
        else:
            scale = rng.uniform(0.25, 0.6, size=3)
            radius = 1.35 * float(scale.max())
            level = int(rng.choice(3, p=[0.2, 0.4, 0.4]))  # 20, 80 or 320 faces: faceted to smooth
            z = (lambda: rng.uniform(0.0, 0.5 * radius)) if rng.random() < 0.5 \
                else (lambda: rng.uniform(radius, max(radius, height - radius - 0.05)))
            if height - radius - 0.05 < radius:
                z = lambda: rng.uniform(0.0, 0.5 * radius)  # noqa: E731
            center = _place(rng, width, depth, scene.base, radius, placed, z, radius)
            if center is None:
                continue
            meshes.append(blob_mesh(name, rng, center, scale, level, material))
            placed.append((center, radius))
            scene.objects.append({"kind": kind, "center": center.tolist(), "scale": scale.tolist(), "faces": 20 * 4**level})

    world_panels = [Panel(p.name, scene.to_world(p.center), scene.rotate(p.normal), scene.rotate(p.u),
                          p.half_extents, p.material) for p in panels]
    world_spheres = [Sphere(s.name, scene.to_world(s.center), s.radius, s.material) for s in spheres]
    world_meshes = [TriangleMesh(m.name, scene.to_world(m.vertices), m.faces, m.material) for m in meshes]
    corners = scene.to_world(np.array([[x, y, 0.0] for x in (-width / 2, width / 2) for y in (-depth / 2, depth / 2)]))
    scene.room = Room(world_panels, np.array([*corners[:, :2].min(0), 0.0]), np.array([*corners[:, :2].max(0), height]),
                      world_spheres, world_meshes)
    return scene


class SurfaceSampler:
    """Draws points, with outward normals, from a scene's visible surfaces."""

    def __init__(self, scene: Scene):
        self.scene = scene
        room = scene.room
        self.panels = room.panels
        self.spheres = room.spheres
        mesh_normals, mesh_areas = zip(*[m.face_normals_and_areas() for m in room.meshes]) if room.meshes else ((), ())
        self.triangles = np.concatenate([m.triangles for m in room.meshes]) if room.meshes else np.zeros((0, 3, 3))
        self.triangle_normals = np.concatenate(mesh_normals) if room.meshes else np.zeros((0, 3))
        # One row per panel, sphere and triangle, in that order.
        self.area = np.array([p.area for p in self.panels] + [s.area for s in self.spheres]
                             + [a for areas in mesh_areas for a in areas])
        kind = scene.surface_type
        self.type = np.array([kind(p.name) for p in self.panels] + [kind(s.name) for s in self.spheres]
                             + [kind(m.name) for m in room.meshes for _ in m.faces])
        self.two_sided = np.array([p.name.startswith("board") for p in self.panels]
                                  + [False] * (len(self.spheres) + len(self.triangles)))
        self.is_object = self.type >= 3  # after floor, ceiling and wall

    def sample(self, n: int, rng: np.random.Generator, object_share: float | None = None,
               random_side: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """n visible points (n, 3), unit normals (n, 3) and surface types (n,).

        By default points are uniform over surface area. object_share instead aims that share
        of them at objects (if the scene has any); the share that lands is a little lower when
        objects are partly buried in the floor. random_side flips the normal of two-sided
        boards half the time.
        """
        weights = self.area / self.area.sum()
        if object_share is not None and self.is_object.any():
            on_objects = self.area * self.is_object
            on_shell = self.area * ~self.is_object
            weights = object_share * on_objects / on_objects.sum() + (1 - object_share) * on_shell / on_shell.sum()
        points, normals, types = [], [], []
        count = 0
        while count < n:
            element = rng.choice(len(weights), size=2 * (n - count) + 16, p=weights)
            p, nrm = self._points_on(element, rng)
            if random_side:
                flip = self.two_sided[element] & (rng.random(len(element)) < 0.5)
                nrm = np.where(flip[:, None], -nrm, nrm)
            # Drop anything hidden under the floor or lying on it (the undersides of boxes and legs).
            local_z = p[:, 2]
            visible = self.scene.inside_room(p, margin=-1e-9) & ((local_z > 1e-6) | (self.type[element] == 0))
            if self.scene.solids is not None:  # parts overlap a little where they join: drop what is buried
                visible &= ~self.scene.inside_solid(p, 1e-4)
            points.append(p[visible])
            normals.append(nrm[visible])
            types.append(self.type[element][visible])
            count += int(visible.sum())
        return np.concatenate(points)[:n], np.concatenate(normals)[:n], np.concatenate(types)[:n]

    def sample_spaced(self, rng: np.random.Generator, object_spacing: float, shell_spacing: float,
                      oversample: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Visible points about object_spacing apart on objects and shell_spacing apart on floor, walls
        and ceiling, with their normals and surface types. How many there are follows from the room.

        Made as a scan is thinned: several times too many points are scattered, and one is kept for
        each cell of a grid of that spacing and each way a surface in it faces, so the two sides of a
        thin board both stay.
        """
        points, normals, types = [], [], []
        for objects, spacing in ((False, shell_spacing), (True, object_spacing)):
            area = self.area[self.is_object == objects].sum()
            if area <= 0:
                continue
            p, nrm, t = self.sample(int(np.ceil(oversample * area / spacing**2)), rng, object_share=1.0 if objects else 0.0)
            keep = (t >= 3) == objects
            p, nrm, t = p[keep], nrm[keep], t[keep]
            main = np.abs(nrm).argmax(1)
            facing = 2 * main + (np.take_along_axis(nrm, main[:, None], axis=1)[:, 0] > 0)
            _, first = np.unique(np.column_stack([np.floor(p / spacing).astype(np.int64), facing]), axis=0, return_index=True)
            first.sort()
            points.append(p[first]), normals.append(nrm[first]), types.append(t[first])
        return np.concatenate(points), np.concatenate(normals), np.concatenate(types)

    def _points_on(self, element: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        points = np.empty((len(element), 3))
        normals = np.empty((len(element), 3))
        n_panels, n_spheres = len(self.panels), len(self.spheres)
        for i in np.unique(element[element < n_panels]):
            panel, m = self.panels[i], element == i
            ab = rng.uniform(-1.0, 1.0, size=(int(m.sum()), 2))
            points[m] = panel.center + ab[:, :1] * panel.half_extents[0] * panel.u + ab[:, 1:] * panel.half_extents[1] * panel.v
            normals[m] = panel.normal
        for i in np.unique(element[(element >= n_panels) & (element < n_panels + n_spheres)]):
            sphere, m = self.spheres[i - n_panels], element == i
            direction = rng.normal(size=(int(m.sum()), 3))
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            points[m] = sphere.center + sphere.radius * direction
            normals[m] = direction
        m = element >= n_panels + n_spheres
        if m.any():
            tri = self.triangles[element[m] - n_panels - n_spheres]
            r1, r2 = np.sqrt(rng.random(int(m.sum())))[:, None], rng.random(int(m.sum()))[:, None]
            points[m] = (1 - r1) * tri[:, 0] + r1 * (1 - r2) * tri[:, 1] + r1 * r2 * tri[:, 2]
            normals[m] = self.triangle_normals[element[m] - n_panels - n_spheres]
        return points, normals
