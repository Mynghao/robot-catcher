"""Second-version rooms: real models as convex solids, many kinds of thing, spaced clouds, contact clips."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.trajectory import forms, library, rooms, sim_floor
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import score_windows
from catcher.trajectory.furnished import Parts
from catcher.trajectory.generate_furnished import (CONTACT_TAIL, generate_furnished, make_plan_v2, sample_clips)
from catcher.trajectory.model import TrajectoryModel, _spaced_patches, build_wall_patches
from catcher.trajectory.scenes import SurfaceSampler
from catcher.trajectory.train import TrainingStep, contact_share_at, fit, lr_scale

CFG = replace(TrajectoryConfig(), n_patches=96, patch_size=16, patch_centers="spacing", use_normals=True, rooms_per_batch=2,
              object_spacing=0.06, shell_spacing=0.25, position_frequencies=4, time_frequencies=8, max_history=60,
              future_chunks=12, history_sampling="clip", batch_size=16, d_model=32, decoder_layers=2, wall_layers=1)
BOX_FACES = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6],
                      [1, 3, 5], [3, 7, 5]])


def box(low, high):
    low, high = np.asarray(low, float), np.asarray(high, float)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * (high - low) + low
    return corners, BOX_FACES


def join(*meshes):
    vertices, faces, count = [], [], 0
    for v, f in meshes:
        vertices.append(v), faces.append(f + count)
        count += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


# name, typical size "wide*deep*high" in cm, parts as (material, boxes in the models' own frame: y up, facing -z)
LEGS = [box([sx * 0.8 - 0.05, -0.5, sz * 0.4 - 0.05], [sx * 0.8 + 0.05, 0.4, sz * 0.4 + 0.05]) for sx in (-1, 1) for sz in (-1, 1)]
MODELS = {
    "table": ("120*60*75", [("Wood", [box([-0.9, 0.4, -0.5], [0.9, 0.5, 0.5])]), ("Metal", LEGS)]),
    "sofa": ("180*90*80", [("Foam and Fabric", [box([-0.9, -0.4, -0.45], [0.9, 0.0, 0.45]), box([-0.9, 0.01, 0.25], [0.9, 0.4, 0.45])])]),  # seat, and a back that is a piece of its own
    "cabinet": ("90*40*110", [("Plywood", [box([-0.45, -0.55, -0.2], [0.45, 0.55, 0.2])])]),
    "table lamp": ("20*20*40", [("Plastic", [box([-0.3, -0.6, -0.3], [0.3, 0.6, 0.3])])]),
    "mug": ("9*9*10", [("Ceramic", [box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])])]),
    "wall clock": ("30*5*30", [("Glass", [box([-0.5, -0.5, -0.05], [0.5, 0.5, 0.05])])]),
    "pendant lamp": ("30*30*60", [("Steel", [box([-0.25, -0.5, -0.25], [0.25, 0.5, 0.25])])]),
    "street lamp": ("40*40*300", [("Steel", [box([-0.1, -1.0, -0.1], [0.1, 1.0, 0.1])])]),
    **{f"thing {k}": (f"{50 + 5 * k}*{40 + 3 * k}*{30 + 7 * k}", [("Unobtainium" if k % 2 else "Rubber",
                                                                 [box([-0.5, -0.3 - 0.02 * k, -0.4], [0.5, 0.3 + 0.02 * k, 0.4])])])
       for k in range(16)},
}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A library made from hand-built models, laid out as scripts/fetch_physxnet.py leaves PhysXNet."""
    source, out = tmp_path_factory.mktemp("fetched"), tmp_path_factory.mktemp("library")
    (source / "objects").mkdir()
    rng = np.random.default_rng(0)
    with open(source / "annotations.jsonl", "w") as notes:
        number = 0
        for name, (dimension, parts) in MODELS.items():
            for _ in range(5):  # five models of every kind, each a little different in shape
                stretch = rng.uniform(0.9, 1.1, size=3)
                meshes = [join(*boxes) for _, boxes in parts]
                vertices, faces = join(*meshes)
                face_part = np.concatenate([np.full(len(f), label) for label, (_, f) in enumerate(meshes)])
                np.savez(source / "objects" / f"{number}.npz", vertices=(vertices * stretch).astype(np.float32), faces=faces, face_part=face_part)
                notes.write(json.dumps({"id": str(number), "data": {
                    "object_name": name.title(), "category": "Test", "dimension": dimension,
                    "parts": [{"label": label, "name": f"Part {label}", "material": material, "Young's Modulus (GPa)": 0.02 if material == "Rubber" else 80.0}
                              for label, (material, _) in enumerate(parts)]}}) + "\n")
                number += 1
    counts = library.build_library(source, out, log=lambda *_: None)
    return out, counts


@pytest.fixture(scope="module")
def catalog(prepared):
    return rooms.Catalog(library.Library(prepared[0]))


def outward(vertices, faces) -> bool:
    centre = vertices.mean(0)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return bool(((normals * (corners[:, 0] - centre)).sum(1) > 0).all())


def test_hull_of_a_box_and_of_scattered_points():
    corners, _ = box([0, 0, 0], [1, 2, 3])
    inner = np.random.default_rng(0).uniform([0.1, 0.1, 0.1], [0.9, 1.9, 2.9], size=(20, 3))
    vertices, faces, normals, offsets = library.hull(np.concatenate([corners, inner, corners.mean(0, keepdims=True)]))
    assert len(vertices) == 8 and len(faces) == 12 and len(normals) == 6 and outward(vertices, faces)
    assert np.allclose(np.sort(offsets), [0, 0, 0, 1, 2, 3])
    cloud = np.random.default_rng(1).normal(size=(40, 3))
    vertices, faces, normals, offsets = library.hull(cloud)
    assert outward(vertices, faces) and (cloud @ normals.T <= offsets + 1e-6).all()  # the hull rounds its points to 0.1 micron
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()  # closed: every edge joins two faces
    assert library.hull(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.3, 0.2, 0]])) is None  # flat


def test_a_mesh_becomes_its_pieces_and_a_bend_is_cut():
    apart = join(box([0, 0, 0], [0.3, 0.3, 0.3]), box([1, 0, 0], [1.2, 0.5, 0.1]), box([0.1, 0.1, 0.1], [0.2, 0.2, 0.2]),
                 box([2, 2, 2], [2.005, 2.005, 2.005]))  # two solids, one hidden inside the first, and a speck
    pieces = library.convex_pieces(*apart)
    assert len(pieces) == 2 and all(len(f) == 12 and outward(v, f) for v, f in pieces)
    # An L of thin bar in one piece: its hull would bridge the corner, so it is cut along its length.
    steps = np.linspace(0, 1, 9)
    bar = [box([a, 0, 0], [b + 1e-4, 0.03, 0.03]) for a, b in zip(steps[:-1], steps[1:])] + \
          [box([0, a, 0], [0.03, b + 1e-4, 0.03]) for a, b in zip(steps[:-1], steps[1:])]
    vertices, faces = join(*bar)
    pieces = library.convex_pieces(vertices, faces)
    assert len(pieces) >= 2
    corner_gap = np.array([0.5, 0.5, 0.015])  # in the hull of the whole L, but in none of its pieces
    for v, f in pieces:
        made = library.hull(v)
        assert not (corner_gap @ made[2].T <= made[3]).all()
    # A frame in one piece, four legs joined by a rail around the top: no single cut helps, two do.
    def bar(a, b, sections=8, half=0.015):
        a, b = np.array(a, float), np.array(b, float)
        ends = [a + (b - a) * t for t in np.linspace(0, 1, sections + 1)]
        return [box(np.minimum(p, q) - half, np.maximum(p, q) + half) for p, q in zip(ends[:-1], ends[1:])]

    feet = [(-0.4, -0.3), (0.4, -0.3), (0.4, 0.3), (-0.4, 0.3)]
    frame = [m for x, y in feet for m in bar([x, y, 0], [x, y, 0.7])] + \
            [m for (x0, y0), (x1, y1) in zip(feet, feet[1:] + feet[:1]) for m in bar([x0, y0, 0.7], [x1, y1, 0.7])]
    vertices, faces = join(*frame)
    pieces = library.convex_pieces(vertices, faces)
    score = library.fidelity(vertices, faces, pieces)
    assert len(pieces) >= 8 and score["invented"] < 0.05 and score["missing"] < 0.02
    whole = library._wrap(vertices)  # what it would be uncut: a solid block, nearly all of it invented
    assert library.fidelity(vertices, faces, [(whole[0], whole[1])])["invented"] > 0.5
    # A closed case with shelves inside is left as the one solid it looks like from outside.
    case = join(box([0, 0, 0], [0.8, 0.4, 1.0]), *[box([0.0, 0.0, z], [0.8, 0.4, z + 0.02]) for z in (0.25, 0.5, 0.75)])
    assert len(library.convex_pieces(*case)) == 1
    sheet = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]]), np.array([[0, 1, 2], [1, 3, 2]]))
    (v, f), = library.convex_pieces(*sheet)
    assert np.ptp(v[:, 2]) == pytest.approx(library.THIN) and outward(v, f)  # a sheet is given a thickness
    turn = np.linspace(0, 2 * np.pi, 400, endpoint=False)  # a flat disc: far more corners than a hull is worked out from
    rim = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(400)])
    disc = (np.concatenate([rim, [[0.0, 0.0, 0.0]]]), np.array([[400, i, (i + 1) % 400] for i in range(400)]))
    (v, f), = library.convex_pieces(*disc)
    assert len(v) <= library.MOST_CORNERS and np.ptp(v[:, 2]) == pytest.approx(library.THIN) and outward(v, f)
    with pytest.raises(ValueError):
        library.hull(np.random.default_rng(0).normal(size=(library.MOST_CORNERS + 1, 3)))  # refused, not attempted


def test_materials_sizes_and_where_things_stand():
    assert library.our_material("Foam and Fabric") == "upholstery" and library.our_material("Stainless Steel") == "steel"
    assert library.our_material("ABS Plastic") == "hard_plastic" and library.our_material("Tempered glass") == "glass"
    assert library.our_material("Unobtainium", 120.0) == "steel" and library.our_material("Unobtainium", 0.01) == "upholstery"
    assert all(name in forms.MATERIALS for _, name in library.MATERIAL_WORDS)
    size = lambda *s: np.array(s)  # noqa: E731
    assert library.mount_of("pendant lamp", size(0.3, 0.3, 0.6)) == "ceiling" and library.mount_of("wall clock", size(0.3, 0.05, 0.3)) == "wall"
    assert library.mount_of("table lamp", size(0.2, 0.2, 0.4)) == "top" and library.mount_of("computer monitor", size(0.6, 0.2, 0.45)) == "top"
    assert library.mount_of("side table", size(0.4, 0.4, 0.45)) == "floor" and library.mount_of("floor lamp", size(0.3, 0.3, 1.5)) == "floor"
    assert library.mount_of("bookshelf", size(0.8, 0.3, 1.8)) == "wallside" and library.mount_of("mug", size(0.09, 0.09, 0.1)) == "top"
    # One side of the stated size is off (a closed laptop's height for a model that stands open): the other two decide.
    assert library.real_scale(np.array([1.3, 1.2, 0.85]), "35*25*2") == pytest.approx(np.sqrt(0.25 / 1.2 * 0.35 / 1.3))
    assert library.real_scale(np.array([2.0, 1.0, 1.5]), "100*50*75") == pytest.approx(0.5)  # all three agree


def test_the_library_holds_real_sized_solids_facing_the_right_way(prepared):
    out, counts = prepared
    lib = library.Library(out)
    assert counts == {"objects": 5 * (len(MODELS) - 1), "skipped": 5, "failed": 0} and "street lamp" not in lib.by_name  # nothing from outdoors
    assert all(len(models) == 5 for models in lib.by_name.values())
    table = lib.objects[lib.by_name["table"][0]]
    assert table["mount"] == "floor" and [p["material"] for p in table["parts"].values()] == ["hardwood", "steel"]
    assert table["name_count"] == 5 and table["faces"] == 12 * 5 and 0.6 < table["size"][2] < 0.9 and table["size"][0] > table["size"][1]
    pieces = lib.pieces(lib.by_name["table"][0])
    assert len(pieces) == 5 and all(outward(v, f) for v, f in pieces)
    assert min(v[:, 2].min() for v, _ in pieces) == pytest.approx(0.0)  # standing on the floor, up along z
    sofa = lib.pieces(lib.by_name["sofa"][0])
    back = max(sofa, key=lambda piece: piece[0][:, 2].max())[0]
    assert back[:, 1].max() < 0  # the models face -z; here the back is toward -y, as furnished.py's objects have it
    rng = np.random.default_rng(0)
    pick = lambda role, weights: forms.sample_material(rng, list(weights)[0])  # noqa: E731
    for name, mount in (("table", "floor"), ("pendant lamp", "ceiling"), ("wall clock", "wall"), ("mug", "top")):
        parts = Parts(f"{name}_0")
        half_x, half_y, low, high, where = lib.build(lib.by_name[name][0], parts, rng, pick, 3.0)
        reach = forms.corners(parts)
        assert where == mount and parts.form["name"] == name and len(parts.convex) == len(parts.meshes)
        assert np.abs(reach[:, 0]).max() == pytest.approx(half_x) and np.abs(reach[:, 1]).max() == pytest.approx(half_y)
        if mount == "ceiling":
            assert reach[:, 2].max() == pytest.approx(rooms.EMBED, abs=1e-6) and low < 0 and high == 0
        elif mount == "wall":
            assert 0.6 <= low == pytest.approx(reach[:, 2].min()) and high == pytest.approx(reach[:, 2].max())
        else:
            assert reach[:, 2].min() == pytest.approx(-rooms.EMBED, abs=1e-6)


def test_the_catalog_keeps_kinds_and_models_back(catalog):
    held, trained = set(catalog.held_out_names), set(catalog.train_names)
    assert held and trained and not held & trained and len(held) + len(trained) == len(MODELS) - 1
    assert rooms.Catalog(catalog.library).held_out_names == catalog.held_out_names  # the same every time
    for name in trained:
        assert set(catalog.train_models[name]).isdisjoint(catalog.held_out_models.get(name, []))
    assert catalog.held_out_models and len(set(catalog.surface_types)) == len(catalog.surface_types)
    assert catalog.surface_types[:3] == ("floor", "ceiling", "wall") and not any("_" in kind for kind in catalog.surface_types)
    rng = np.random.default_rng(0)
    drawn = {variant: [made[0] for _ in range(300) for top in (False, True) if (made := catalog.draw(rng, variant, top))]
             for variant in ("standard", "held_out_objects", "held_out_models")}  # draw gives None where there is nothing of the sort
    assert "cabinet" in trained  # furnished.py builds cabinets too, so the library's are not kept back
    assert not set(drawn["standard"]) & held
    assert set(drawn["standard"]) >= {"chair", "composed", "rug"} and set(drawn["standard"]) & trained
    assert set(drawn["held_out_objects"]) <= held | set(rooms.furnished.HELD_OUT)


def test_rooms_of_every_variant_are_sound(catalog):
    held = set(catalog.held_out_names) | set(rooms.furnished.HELD_OUT)
    sizes, on_top, sources = [], 0, set()
    for variant in rooms.VARIANTS:
        for seed in range(12):
            scene = rooms.sample_room(np.random.default_rng([seed, 3]), catalog, variant)
            things = [o for o in scene.objects if "center" in o and "yaw" in o]
            for mesh in scene.room.meshes:
                normals, areas = mesh.face_normals_and_areas()
                assert (areas > 0).all()
                if "torus" in mesh.name or "blob" in mesh.name:
                    continue
                depth = np.einsum("fj,vj->fv", normals, mesh.vertices) - np.einsum("fj,fj->f", normals, mesh.triangles[:, 0])[:, None]
                assert depth.max() < 1e-7, mesh.name
            assert all(0 <= scene.surface_type(s.name) < len(catalog.surface_types) for s in [*scene.room.panels, *scene.room.meshes])
            if variant == "held_out_objects":
                assert {o["kind"] for o in things} <= held
            if variant == "standard":
                sizes.append((scene.width, scene.height))
                assert not {o["kind"] for o in things} & set(catalog.held_out_names)
                sources |= {o.get("form", {}).get("source", "") for o in things}
            for o in things:
                if o.get("on"):  # a small thing stands on something, not on the floor
                    on_top += 1
                    assert o["center"][2] > 0.25
            assert json.dumps(rooms.furnished.describe(scene))  # plain data, as the dataset stores it
    sizes = np.array(sizes)
    assert sizes[:, 0].min() >= 2.5 and sizes[:, 0].max() <= 11.0 and np.median(sizes[:, 0]) < 6.5 and sizes[:, 1].max() <= 5.0
    assert on_top > 5 and {"physxnet", "composed"} <= sources
    big = rooms.sample_room(np.random.default_rng(1), catalog, "big_room")
    small = rooms.sample_room(np.random.default_rng(1), catalog, "small_room")
    assert min(big.width, big.depth) >= 11.0 and big.height >= 5.0 and max(small.width, small.depth) <= 2.5


def test_a_spaced_cloud_has_its_spacing_whatever_the_room(catalog):
    counts = []
    for variant, seed in (("small_room", 0), ("standard", 4), ("cluttered", 2)):
        scene = rooms.sample_room(np.random.default_rng([seed, 9]), catalog, variant)
        sampler = SurfaceSampler(scene)
        points, normals, types = sampler.sample_spaced(np.random.default_rng(0), 0.05, 0.2)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0) and len(points) == len(types)
        for objects, spacing in ((False, 0.2), (True, 0.05)):
            own = points[(types >= 3) == objects]
            if len(own) < 50:
                continue
            area = sampler.area[sampler.is_object == objects].sum()
            assert len(own) < 2.2 * area / spacing**2  # no more than a grid of that spacing holds, counting both faces of thin things
            some = own[:400]
            gap = np.sort(np.linalg.norm(some[:, None] - own[None], axis=2), axis=1)[:, 1]
            assert 0.3 * spacing < np.median(gap) < 1.2 * spacing
        counts.append(len(points))
    assert counts[0] < counts[1] < counts[2]  # more room, more points: nothing is thinned to a fixed count


def test_patches_keep_objects_and_shell_apart():
    generator = torch.Generator().manual_seed(0)
    shell = torch.rand(900, 3, generator=generator) * torch.tensor([6.0, 6.0, 0.0])
    thing = torch.rand(700, 3, generator=generator) * 0.6 + torch.tensor([2.0, 2.0, 0.0])
    points = torch.cat([shell, thing])
    is_object = torch.arange(len(points)) >= len(shell)
    normals = torch.nn.functional.normalize(torch.randn(len(points), 3, generator=generator), dim=1)
    centers, neighbors = _spaced_patches(points / CFG.length_scale, is_object, CFG)
    assert centers.shape == (CFG.n_patches,) and neighbors.shape == (CFG.n_patches, CFG.patch_size)
    on_objects = is_object[centers]
    assert (is_object[neighbors] == on_objects[:, None]).all()  # no patch mixes the two
    assert int(on_objects.sum()) == min(round(0.7 * CFG.n_patches), -(-13 * 700 // (10 * CFG.patch_size)))
    patches, centres = build_wall_patches(points, CFG, normals, is_object)
    assert patches.shape == (CFG.n_patches, CFG.patch_size, 6) and centres.shape == (CFG.n_patches, 4)
    assert torch.allclose(patches[..., :3].norm(dim=-1).amax(dim=1), torch.ones(CFG.n_patches), atol=1e-5)
    # More points than the patches hold are thinned; none on objects gives the shell every patch.
    many = torch.rand(20000, 3, generator=generator)
    centers, neighbors = _spaced_patches(many, torch.zeros(20000, dtype=torch.bool), CFG)
    assert len(centers) == CFG.n_patches and len(neighbors.unique()) > 0.8 * CFG.n_patches * CFG.patch_size / 1.1
    with pytest.raises(ValueError):
        build_wall_patches(points, CFG, normals)


def test_contact_clips_are_short_throws_at_objects(catalog):
    scene = rooms.sample_room(np.random.default_rng([4, 9]), catalog, "standard")
    rng = np.random.default_rng(0)
    clips, turned_down = sample_clips(scene, 60, rng, 600, 0.01, contact=True)
    long, _ = sample_clips(scene, 60, rng, 600, 0.01)
    first = clips["bounce_surface"][:, 0]
    assert (first >= 3).mean() > 0.8 > (long["bounce_surface"][:, 0] >= 3).mean()  # aimed at objects
    assert np.median(clips["length"]) < 0.5 * np.median(long["length"]) and clips["length"].min() >= 30
    for length, times in zip(clips["length"], clips["bounce_times"]):
        seen = times[np.isfinite(times)]
        assert 1 <= len(seen) and (seen <= (length - 1) * 0.01).all()
        # It stops soon after its second bounce: a third is there only if it came within the tail.
        assert (length - 1) * 0.01 <= seen[min(len(seen), 2) - 1] + CONTACT_TAIL + 0.011
    assert turned_down["left_room"] == 0 and turned_down["inside_solid"] == 0


def test_schedules():
    cfg = replace(CFG, lr_warmup_steps=10, lr_floor=0.1, contact_share=0.25, contact_only_steps=100, contact_ramp_steps=50)
    assert lr_scale(1000, cfg, 1000) == pytest.approx(0.1) and lr_scale(10, cfg, 1000) == pytest.approx(1.0)
    assert lr_scale(1000, replace(cfg, lr_floor=0.0), 1000) == pytest.approx(0.0)
    assert [contact_share_at(step, cfg) for step in (0, 99, 100, 125, 150, 10_000)] == pytest.approx([1, 1, 1, 0.625, 0.25, 0.25])
    assert contact_share_at(0, replace(cfg, contact_only_steps=0)) == 0.25 and contact_share_at(5, CFG) == 0.0


@pytest.fixture(scope="module")
def dataset(prepared, tmp_path_factory):
    root = tmp_path_factory.mktemp("v2")
    plan = make_plan_v2(train_scenes=5, clips=6, contact_clips=5, test_scenes=1, test_clips=6, val_scenes=2, val_clips=2)
    world = {"library": str(prepared[0]), "catalog_seed": 0}
    manifest = generate_furnished(root, plan, CFG, seed=11, shard_size=4, seconds=3.0, log=lambda *_: None, world=world)
    return root, manifest


def test_a_dataset_of_the_second_version(dataset, catalog):
    root, manifest = dataset
    assert manifest["kind"] == "furnished_clips_v2" and manifest["surface_names"] == list(catalog.surface_types)
    assert manifest["clips"]["train"] == 5 * 11 and manifest["contact_clips"]["train"] == 5 * 5 and manifest["clips"]["val_throws"] == 4
    assert manifest["contact_clips"]["val_throws"] == 0 and "leather" in manifest["materials"]
    assert manifest["catalog"]["held_out_kinds"] == list(catalog.held_out_names) and manifest["cloud"]["points_median"] > 500
    assert np.load(root / "p0.npy").dtype == np.float64 and np.load(root / "bounce_surface.npy").dtype == np.int16
    train = load_split(root, "train", CFG)
    assert train.contact.dtype == torch.bool and int(train.contact.sum()) == 25 and train.patches.shape[1:] == (96, 16, 6)
    assert train.lengths[train.contact].float().mean() < train.lengths[~train.contact].float().mean()
    generator = torch.Generator().manual_seed(0)
    for share in (0.0, 0.25, 1.0):
        throws = torch.cat([train.sample_throws(64, generator, 2, share) for _ in range(20)])
        assert train.contact[throws].float().mean().item() == pytest.approx(share, abs=0.06)
    assert len(train.room_index[train.sample_throws(64, generator, 2, 0.5)].unique()) <= 2
    # A test set has no contact clips: asked for some, it gives what it has.
    test = load_split(root, "test_objects", CFG)
    assert not test.contact.any() and len(test.sample_throws(8, generator, 1, 1.0)) == 8


def test_parts_for_several_gpus_are_the_whole_split_between_them(dataset):
    root, _ = dataset
    whole = load_split(root, "train", CFG)
    parts = [load_split(root, "train", CFG, share=(i, 2)) for i in range(2)]
    assert sum(len(p.positions) for p in parts) == len(whole.positions)
    assert sum(p.patches.shape[0] for p in parts) == whole.patches.shape[0] and all(p.patches.shape[0] for p in parts)
    rows = torch.cat([p.positions for p in parts]).flatten(1)
    assert sorted(map(tuple, rows[:, :3].tolist())) == sorted(map(tuple, whole.positions.flatten(1)[:, :3].tolist()))
    for p in parts:  # every clip still points at its own room's patches
        assert int(p.room_index.max()) == p.patches.shape[0] - 1 and len(p.sample_throws(16, torch.Generator().manual_seed(0), 2, 0.25)) == 16
    with pytest.raises(ValueError, match="part 5 of 99"):
        load_split(root, "train", CFG, share=(5, 99))


def test_training_on_it_and_replaying_its_clips(dataset):
    root, _ = dataset
    cfg = replace(CFG, contact_share=0.25, contact_only_steps=4, contact_ramp_steps=2, cloud_jitter=0.01, lr_floor=0.1,
                  mse_warmup_steps=2, rollout_ramp_start=2, rollout_ramp_end=4)
    train = load_split(root, "train", cfg)
    torch.manual_seed(0)
    model = TrajectoryModel(cfg)
    before = [p.detach().clone() for p in model.parameters()]
    shares = []
    fit(model, train, steps=8, noise_std=0.0, on_log=lambda step, row: shares.append(row["train/contact_share"]), log_every=1)
    assert shares == pytest.approx([1, 1, 1, 1, 1, 0.625, 0.25, 0.25])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    # Jitter moves cloud points while training and leaves them alone otherwise.
    step = TrainingStep(model)
    seen = []
    model.encode_walls = lambda patches, centers: seen.append(patches.clone()) or (_ for _ in ()).throw(StopIteration)
    patches, centers = train.room_patches(torch.tensor([0]))
    for mode in (step.train, step.eval):
        mode()
        with pytest.raises(StopIteration):
            step(None, patches, centers, None, False, 0.0, torch.Generator().manual_seed(0))
    assert not torch.equal(seen[0][..., :3], patches[..., :3]) and torch.equal(seen[0][..., 3:], patches[..., 3:])
    assert torch.equal(seen[1], patches)
    radius = torch.exp(centers[..., 3])[..., None, None]
    assert ((seen[0][..., :3] - patches[..., :3]) * radius).std().item() == pytest.approx(0.01, rel=0.1)
    del model.encode_walls
    # Its rooms are rebuilt from their seeds and its clips replayed exactly, held-out kinds and all.
    model.eval()
    for name in ("test_rooms", "test_objects"):
        split = load_split(root, name, cfg)
        _, windows = score_windows(model, split, 0.0, num_windows=24)
        errors = sim_floor.simulate_windows(root, name, split, windows, cfg, sim_floor.material_pools(root), samples=2)
        assert sim_floor.replayed(windows, errors).all()
        assert float(errors["exact"][windows.valid.expand_as(windows.error)].max().sqrt()) < 1e-4
        summary = sim_floor.summarize(split, sim_floor.only(windows, sim_floor.replayed(windows, errors)), errors, cfg)
        assert summary["exact"]["rollout_rmse"] < 1e-4 < summary["floor"]["rollout_rmse"]


def test_windows_that_cannot_be_replayed_are_left_out(dataset):
    root, _ = dataset
    split = load_split(root, "test_rooms", CFG)
    torch.manual_seed(0)
    _, windows = score_windows(TrajectoryModel(CFG), split, 0.0, num_windows=12)
    errors = {"exact": torch.zeros_like(windows.error)}
    errors["exact"][3] = 1.0
    kept = sim_floor.replayed(windows, errors)
    assert kept.tolist() == [i != 3 for i in range(12)]
    assert not sim_floor.only(windows, kept).valid[3].any() and torch.equal(sim_floor.only(windows, kept).valid[0], windows.valid[0])
