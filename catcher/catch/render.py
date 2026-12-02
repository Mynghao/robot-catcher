"""Draw a throw of the catch test: the arm, the ball, the room, and what the planner was told.

One panel per way of planning, side by side on the same throw. In each: the ball's path so far is
orange and what it has yet to do a thin dark line; the futures the planner holds at that moment
are blue; the purple disc is the cup's mouth at the joint target the planner chose. The room is
drawn as the solids it is made of where those are given, each in its material's colour, and
otherwise from the surface points the model was shown, each as a small tile facing along its normal.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from catcher.mujoco_scene import BALL_RADIUS, CUP_RADIUS, IIWA_XML, _add_cup, add_path_to_scene

from .arm import Arm, ArmSim
from .episode import Method, Throw, run_episode

LABELS = {"mean_commit": "Mean only, commit (baseline)", "mean": "Mean only, replanning", "tube": "Mean + variance, 32 futures",
          "oracle": "True future", "oracle_commit": "True future, commit", "chunk": "Model's own sampler, 32 futures",
          "shift": "Coherent sampler, 32 futures", "ballistic": "Parabola, no room knowledge",
          "mean_filter": "Mean only + filter", "mean_rrt": "Mean only + RRT", "mean_roadmap": "Mean only + roadmap (PRM)",
          "mean_mpc": "Mean only + MPC", "tube_filter": "Mean + variance + filter", "tube_rrt": "Mean + variance + RRT",
          "tube_roadmap": "Mean + variance + roadmap (PRM)", "tube_mpc": "Mean + variance + MPC",
          "oracle_roadmap": "True future + roadmap (PRM)", "ppo2_mean": "PPO, mean only", "ppo2_mean_sigma": "PPO, mean + variance",
          "ppo2_shuffled_sigma": "PPO, mean + wrong variance"}
SHELL = 0.03  # m: a point this near the floor, the ceiling or an outer wall belongs to the room's shell
# Ball, true path, futures (and lighter, where they are seen through), target, cup, the words.
_KEY_COLOURS = ((255, 115, 0), (70, 70, 75), (25, 90, 255), (100, 140, 255), (150, 175, 245), (158, 51, 230), (175, 100, 232),
                (195, 145, 236), (26, 153, 77), (10, 140, 60), (200, 40, 40), (20, 20, 25), (40, 40, 45), (60, 60, 70), (255, 255, 255))
_NOCONTACT = dict(contype=0, conaffinity=0)
# What each material is drawn as (red, green, blue, opacity). One not listed is the plain colour at the end.
MATERIAL_COLOURS = {
    "concrete": (0.66, 0.66, 0.65, 1), "brick": (0.67, 0.38, 0.30, 1), "stone": (0.58, 0.57, 0.54, 1), "tile": (0.84, 0.86, 0.86, 1),
    "glass": (0.62, 0.80, 0.88, 0.45), "steel": (0.58, 0.61, 0.66, 1), "ceramic": (0.90, 0.88, 0.82, 1), "hardwood": (0.60, 0.42, 0.26, 1),
    "laminate": (0.78, 0.66, 0.50, 1), "vinyl": (0.72, 0.74, 0.70, 1), "hard_plastic": (0.86, 0.33, 0.28, 1),
    "plywood": (0.82, 0.68, 0.46, 1), "drywall": (0.90, 0.89, 0.85, 1), "sheet_metal": (0.70, 0.73, 0.77, 1),
    "cork": (0.72, 0.56, 0.38, 1), "acoustic_tile": (0.88, 0.87, 0.83, 1), "cardboard": (0.74, 0.60, 0.42, 1),
    "paper_shade": (0.96, 0.92, 0.78, 1), "rubber_mat": (0.26, 0.27, 0.29, 1), "solid_rubber": (0.20, 0.21, 0.23, 1),
    "carpet": (0.52, 0.56, 0.66, 1), "mattress": (0.90, 0.90, 0.93, 1), "rug": (0.62, 0.36, 0.38, 1),
    "upholstery": (0.36, 0.48, 0.62, 1), "foam": (0.93, 0.82, 0.42, 1), "pillow": (0.88, 0.76, 0.78, 1),
    "curtain": (0.74, 0.66, 0.80, 1), "foliage": (0.30, 0.56, 0.30, 1), "inflated_rubber": (0.30, 0.66, 0.78, 1),
    "trampoline": (0.16, 0.20, 0.30, 1), "wicker": (0.76, 0.62, 0.40, 1), "leather": (0.40, 0.26, 0.20, 1),
    "fabric": (0.56, 0.60, 0.68, 1), "wood": (0.62, 0.45, 0.28, 1), "metal": (0.62, 0.65, 0.70, 1), "plastic": (0.80, 0.80, 0.78, 1),
}
_PLAIN = (0.74, 0.69, 0.62, 1)


def _add_room(spec: mujoco.MjSpec, geometry: dict) -> None:
    """A room's solid surfaces (obstacles.room_geometry), its shell left out: each panel a thin
    plate, each sphere a sphere, each triangle mesh a mesh, in its material's colour."""
    colours = [MATERIAL_COLOURS.get(str(name), _PLAIN) for name in geometry["materials"]]
    quat = np.zeros(4)
    for row, material, shell in zip(geometry["panels"].astype(float), geometry["panel_material"], geometry["panel_shell"]):
        if shell:
            continue
        normal, u = row[3:6], row[6:9]
        mujoco.mju_mat2Quat(quat, np.column_stack([u, np.cross(normal, u), normal]).flatten())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[row[9], row[10], 0.002], pos=row[:3], quat=quat,
                                rgba=colours[material], **_NOCONTACT)
    for row, material in zip(geometry["spheres"].astype(float), geometry["sphere_material"]):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[row[3], 0, 0], pos=row[:3], rgba=colours[material], **_NOCONTACT)
    for k, ((v0, nv, f0, nf), material) in enumerate(zip(geometry["mesh_span"], geometry["mesh_material"])):
        mesh = spec.add_mesh(name=f"room_{k}", uservert=geometry["mesh_vertices"][v0:v0 + nv].astype(float).flatten(),
                             userface=geometry["mesh_faces"][f0:f0 + nf].astype(np.int32).flatten())
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # a surface, whatever it encloses
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"room_{k}", rgba=colours[material], **_NOCONTACT)


def _to_room(points: np.ndarray, scene: dict) -> np.ndarray:
    """Horizontal positions in the room's own frame (walls along the axes), from the robot's."""
    c, s = np.cos(scene["yaw"]), np.sin(scene["yaw"])
    return np.stack([c * points[:, 0] + s * points[:, 1], -s * points[:, 0] + c * points[:, 1]], axis=1) + np.asarray(scene["base"])


def furniture(scene: dict, points: np.ndarray) -> np.ndarray:
    """Which of a room's surface points are on what stands or hangs in it, not on its shell."""
    xy = _to_room(points, scene)
    shell = (points[:, 2] < SHELL) | (points[:, 2] > scene["height"] - SHELL) \
        | (np.abs(xy[:, 0]) > scene["width"] / 2 - SHELL) | (np.abs(xy[:, 1]) > scene["depth"] / 2 - SHELL)
    return ~shell


def scene_model(scene: dict, points: np.ndarray, normals: np.ndarray, tile: float = 0.017, geometry: dict | None = None) -> mujoco.MjModel:
    """The arm of mujoco_scene.build_model (same joints, same cup) standing in a room, to look at.
    With `geometry` (obstacles.room_geometry) the room is drawn as the solids it is made of; without,
    from the surface points the model was shown, each as a small tile facing along its normal."""
    spec = mujoco.MjSpec.from_file(str(IIWA_XML))
    for a in list(spec.actuators):
        spec.delete(a)
    for k in list(spec.keys):
        spec.delete(k)
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    _add_cup(spec.body("link7"))
    for light in list(spec.lights):
        spec.delete(light)
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.worldbody.add_light(pos=[1.0, 0.5, 6], dir=[-0.25, 0.15, -1], diffuse=[0.45, 0.45, 0.45],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.97, 0.98], rgb2=[0.86, 0.88, 0.92], width=128, height=768)
    ball = spec.worldbody.add_body(name="ball", mocap=True)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0], rgba=[1.0, 0.45, 0.0, 1.0], **_NOCONTACT)

    yaw, base, height = scene["yaw"], np.asarray(scene["base"]), scene["height"]
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s], [s, c]])
    quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    box = mujoco.mjtGeom.mjGEOM_BOX

    def place(xy) -> list[float]:
        return list(turn @ (np.asarray(xy) - base))

    w, d = scene["width"] / 2, scene["depth"] / 2
    ground = np.array(MATERIAL_COLOURS.get(scene["materials"][0][0] if scene.get("materials") else "", (0.87, 0.86, 0.83, 1))[:3])
    spec.worldbody.add_geom(type=box, size=[w, d, 0.01], pos=[*place([0, 0]), -0.01], quat=quat,
                            rgba=[*(0.45 * ground + 0.55 * np.array([0.9, 0.9, 0.88])), 1], **_NOCONTACT)
    for centre, half in (([w, 0], [0.01, d]), ([-w, 0], [0.01, d]), ([0, d], [w, 0.01]), ([0, -d], [w, 0.01])):
        spec.worldbody.add_geom(type=box, size=[*half, height / 2], pos=[*place(centre), height / 2], quat=quat,
                                rgba=[0.75, 0.78, 0.84, 0.13], **_NOCONTACT)
    if geometry is not None:
        _add_room(spec, geometry)
        return spec.compile()
    keep = furniture(scene, points)
    xy = _to_room(points, scene)
    for thing in scene["objects"]:
        if thing["kind"] == "wall_block":  # part of the walls: drawn whole, and its points left out
            centre, half = np.asarray(thing["center"][:2]), np.asarray(thing["half"])
            spec.worldbody.add_geom(type=box, size=[*half, height / 2], pos=[*place(centre), height / 2], quat=quat,
                                    rgba=[0.78, 0.8, 0.84, 1], **_NOCONTACT)
            keep &= ~(np.abs(xy - centre) < half + SHELL).all(axis=1)
    # Patches overlap, so a point can be there several times: once is enough.
    _, first = np.unique(np.round(points[keep] / 0.005).astype(np.int64), axis=0, return_index=True)
    spots, facing = points[keep][first].astype(float), np.zeros(4)
    for point, normal, half in zip(spots, normals[keep][first].astype(float), _tile_sizes(spots, tile)):
        length = np.linalg.norm(normal)
        mujoco.mju_quatZ2Vec(facing, normal / length if length > 1e-6 else np.array([0.0, 0.0, 1.0]))
        spec.worldbody.add_geom(type=box, size=[half, half, 0.004], pos=point, quat=facing, rgba=[0.74, 0.69, 0.62, 1], **_NOCONTACT)
    return spec.compile()


def _tile_sizes(spots: np.ndarray, smallest: float, largest: float = 0.055, cell: float = 0.06) -> np.ndarray:
    """Half-widths for the tiles, so they close up where points are sparse as well as where they
    are dense: from how many points share a tile's neighbourhood (its cell of a grid and the 26
    around it), taking them to lie on a surface through it."""
    cells, where, count = np.unique(np.floor(spots / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    held = {tuple(c): n for c, n in zip(cells.tolist(), count.tolist())}
    around = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    near = np.array([sum(held.get((x + i, y + j, z + k), 0) for i, j, k in around) for x, y, z in cells.tolist()])
    return np.clip(0.55 * 3 * cell / np.sqrt(near[where.reshape(-1)]), smallest, largest)


def choose_camera(path: np.ndarray, obstacles: np.ndarray, fovy: float = 45.0, elevation: float = -22.0) -> mujoco.MjvCamera:
    """A view of the robot and the part of the ball's path near it: from the side the ball comes in
    across, on whichever bearing has the least furniture between the camera and what matters."""
    near = path[np.linalg.norm(path[:, :2], axis=1) < 2.4]
    near = near if len(near) >= 2 else path[-10:]
    interest = np.concatenate([near, [[0.0, 0.0, 0.05], [0.0, 0.0, 1.3], [0.5, 0.5, 0.5], [-0.5, -0.5, 0.5]]])
    low, high = interest.min(0), interest.max(0)
    lookat = (low + high) / 2
    distance = max(2.6, 0.92 * np.linalg.norm(high - low) / 2 / np.sin(np.radians(fovy / 2)))
    targets = np.concatenate([near[::max(1, len(near) // 24)], [[0.0, 0.0, 0.4], [0.0, 0.0, 0.9]]])
    coming = near[-1, :2] - near[0, :2]
    coming = np.arctan2(coming[1], coming[0])
    best, best_score = 0.0, np.inf
    for azimuth in np.arange(0.0, 360.0, 15.0):
        a, e = np.radians(azimuth), np.radians(elevation)
        eye = lookat - distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        ray = targets - eye  # (T, 3)
        along = np.clip(((obstacles[:, None] - eye) * ray).sum(-1) / (ray * ray).sum(-1), 0.0, 1.0)  # (M, T)
        off = np.linalg.norm(obstacles[:, None] - eye - along[..., None] * ray, axis=-1)
        hidden = ((off < 0.1) & (along > 0.02) & (along < 0.9)).sum()
        score = hidden + 0.3 * (200 + hidden) * abs(np.cos(a - coming))
        if score < best_score:
            best, best_score = azimuth, score
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, best, elevation
    return cam


def _disc(scene: mujoco.MjvScene, centre: np.ndarray, axis: np.ndarray, radius: float, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_quatZ2Vec(quat, axis / np.linalg.norm(axis))
    mujoco.mju_quat2Mat(mat, quat)
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, radius, 0.003]),
                        np.asarray(centre, float), mat, np.asarray(rgba, np.float32))
    scene.ngeom += 1


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    for name in (("Arial Bold.ttf", "Helvetica.ttc") if bold else ("Arial.ttf", "Helvetica.ttc")):
        for folder in ("/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/usr/share/fonts/truetype/dejavu"):
            if (Path(folder) / name).exists():
                return ImageFont.truetype(str(Path(folder) / name), size)
    return ImageFont.load_default(size)


def render_throw(throw: Throw, methods: list[Method], scene: dict, points: np.ndarray, normals: np.ndarray, out: Path,
                 caption: str = "", width: int = 480, height: int = 400, frame_dt: float = 0.02, slow: float = 2.5,
                 seed: int = 0, still: Path | None = None, cells: np.ndarray | None = None, policies: dict | None = None,
                 geometry: dict | None = None) -> list[dict]:
    """Run the throw under each way of planning and write the runs side by side as a GIF, slowed
    `slow` times. Returns what happened in each run (run_episode's account).

    With `cells` (the room's surface cells, obstacles.room_cells) the arm is watched for running
    into the room, which then is no catch, and the ways of planning that go around the room can be
    drawn. `policies` are trained policies by method name (rl.Policy). `geometry` is the room's solid
    surfaces (obstacles.room_geometry), to draw it from in place of the surface points."""
    from PIL import Image, ImageDraw

    from .avoid import Around, Space
    from .obstacles import ArmShape, Field

    arm, sim = Arm(), ArmSim()
    shape = ArmShape(arm)
    field = None if cells is None else Field(cells)
    around = Around(Space(arm, shape, field), seed=seed)
    runs = []
    for method in methods:
        record: dict = {}
        result = run_episode(throw, method, sim, arm, seed=seed, record=record, shape=shape, field=field, around=around,
                             policy=(policies or {}).get(method.name))
        steps = record["steps"]
        result["touched"] = bool(cells is not None and np.isfinite(result["touch_time"]))
        runs.append({"result": result, "plans": record.get("plans", []), "time": np.array([s[0] for s in steps]),
                     "q": np.array([s[1] for s in steps]), "ball": np.array([s[2] for s in steps]),
                     "caught": bool(result["caught"] and not result["blocked"] and not result["touched"])})
    # Until every run is settled (the catch, or the ball's nearest pass by the cup), and half a second more.
    settled = [r["result"]["catch_time"] if r["caught"] else r["result"]["closest_time"] for r in runs]
    end = min(throw.end_step * throw.dt, max(settled) + 0.5)
    start = min(float(r["plans"][0]["time"]) for r in runs if r["plans"]) if any(r["plans"] for r in runs) else 0.0
    frame_times = np.arange(max(0.0, start - 0.06), end + 1e-9, frame_dt)
    clock = np.arange(len(throw.truth)) * throw.dt
    path = throw.truth[:throw.end_step + 1]

    model = scene_model(scene, points, normals, geometry=geometry)
    data = mujoco.MjData(model)
    cam = choose_camera(path, points[furniture(scene, points)].astype(float))
    big, small, bold = _font(17, bold=True), _font(14), _font(22, bold=True)
    panels = []
    with mujoco.Renderer(model, height, width, max_geom=model.ngeom + 6000) as renderer:
        for method, run in zip(methods, runs):
            frames = []
            for t in frame_times:
                n = min(int(np.searchsorted(run["time"], t, side="right")), len(run["time"])) - 1  # frozen once the run is over
                data.qpos[:] = run["q"][max(n, 0)] if len(run["q"]) else 0
                data.mocap_pos[0] = run["ball"][max(n, 0)]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                shown = min(t, run["time"][-1])
                add_path_to_scene(renderer.scene, path[clock[:len(path)] >= shown - 1e-9][::3], rgba=(0.2, 0.2, 0.22, 0.55), width=0.003)
                add_path_to_scene(renderer.scene, path[clock[:len(path)] <= shown + 1e-9][::2], rgba=(1.0, 0.45, 0.0, 0.9), width=0.008)
                plan = next((p for p in reversed(run["plans"]) if p["time"] <= shown + 1e-9), None)
                if plan is not None and not (run["caught"] and t >= run["time"][-1]):
                    ahead = (plan["times"] >= shown) & (plan["times"] <= throw.end_step * throw.dt)
                    many = len(plan["paths"]) > 1
                    for future in plan["paths"]:
                        add_path_to_scene(renderer.scene, future[ahead][::2], rgba=(0.1, 0.35, 1.0, 0.3 if many else 0.9),
                                          width=0.003 if many else 0.007)
                    if plan["found"]:
                        mouth, axis, _ = arm.kinematics(plan["target"][None], jacobian=False)
                        _disc(renderer.scene, mouth[0], axis[0], CUP_RADIUS, (0.62, 0.2, 0.9, 0.6))
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                title = LABELS.get(method.name, method.name)
                draw.rectangle((0, 0, 20 + int(draw.textlength(title, font=big)), 52), fill=(255, 255, 255))  # legible over any room
                draw.text((10, 8), title, font=big, fill=(20, 20, 25))
                draw.text((10, 30), f"t = {t:4.2f} s", font=small, fill=(60, 60, 70))

                def verdict(word: str, colour) -> None:
                    draw.rectangle((0, height - 40, 20 + int(draw.textlength(word, font=bold)), height), fill=(255, 255, 255))
                    draw.text((10, height - 34), word, font=bold, fill=colour)

                result = run["result"]
                struck = bool(result["caught"] and result["blocked"])  # into the cup, but off a link of the arm first: no catch
                over = result["catch_time"] if result["caught"] else result["closest_time"] + 0.12
                if result["touched"] and t >= result["touch_time"]:  # no catch from here on, whatever the cup does
                    verdict("ARM HIT THE ROOM", (200, 40, 40))
                elif t >= over:
                    word, colour = ("CAUGHT", (10, 140, 60)) if run["caught"] else \
                        ("HIT THE ARM FIRST" if struck else "MISSED", (200, 40, 40))
                    verdict(word, colour)
                frames.append(np.asarray(image))
            panels.append(frames)

    gap = np.full((height, 4, 3), 255, np.uint8)
    strip = Image.new("RGB", (len(methods) * width + 4 * (len(methods) - 1), 48), (255, 255, 255))
    words = ImageDraw.Draw(strip)
    words.text((10, 5), f"{caption}   (slowed {slow:g}x)", font=small, fill=(40, 40, 45))
    x = 10
    for colour, text in (((255, 115, 0), "ball so far"), ((70, 70, 75), "where it really goes next"),
                         ((25, 90, 255), "futures the planner holds"), ((158, 51, 230), "where the planner sends the cup")):
        words.rectangle((x, 30, x + 14, 40), fill=colour)
        words.text((x + 20, 26), text, font=small, fill=(40, 40, 45))
        x += 34 + int(words.textlength(text, font=small))
    strip = np.asarray(strip)
    whole = []
    for i in range(len(frame_times)):
        row = [panels[0][i]]
        for frames in panels[1:]:
            row += [gap, frames[i]]
        whole.append(Image.fromarray(np.concatenate([np.concatenate(row, axis=1), strip], axis=0)))
    # One palette for every frame, so a frame is stored as what changed since the last. The colours
    # that carry meaning are in it by name: they cover too few pixels to be picked from the frames.
    sample = [np.asarray(whole[i]) for i in np.linspace(0, len(whole) - 1, min(6, len(whole))).astype(int)]
    picked = Image.fromarray(np.concatenate(sample, axis=0)).quantize(colors=256 - len(_KEY_COLOURS), method=Image.Quantize.MEDIANCUT,
                                                                      dither=Image.Dither.NONE)
    palette = Image.new("P", (1, 1))
    palette.putpalette([v for colour in _KEY_COLOURS for v in colour] + picked.getpalette()[:3 * (256 - len(_KEY_COLOURS))])
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in whole]
    out.parent.mkdir(parents=True, exist_ok=True)
    pause = [int(1000 * frame_dt * slow)] * len(indexed)
    pause[-1] = 1800
    indexed[0].save(out, save_all=True, append_images=indexed[1:], duration=pause, loop=0, optimize=False)
    if still is not None:
        whole[min(len(whole) - 1, int(np.searchsorted(frame_times, max(settled) + 0.14)))].save(still)
    return [run["result"] for run in runs]
