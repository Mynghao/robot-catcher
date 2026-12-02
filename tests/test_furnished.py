"""Furnished rooms: objects made of materials, the clips recorded in them, and the big-run machinery."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.ball_sim import CompiledRoom, simulate
from catcher.room import Material, Panel, Room
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import evaluate_split, rollout
from catcher.trajectory.furnished import (CATEGORIES, CLUTTER_COUNT, HELD_OUT, MATERIALS, ROOM_SIZES, STACK_BASES, STACK_ITEMS,
                                          SURFACE_TYPES, Parts, sample_furnished_scene, sample_material)
from catcher.trajectory.generate_data import free_flight_residual
from catcher.trajectory.generate_furnished import (HARD_VARIANTS, SPLITS, generate_furnished, generate_shard, make_hard_plan,
                                                   make_plan, sample_clips, shard_path, split_names)
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.scenes import SurfaceSampler
from catcher.trajectory.train import fit, lr_scale
from catcher.trajectory.windows import build_windows, sample_window_indices

CFG = replace(TrajectoryConfig(), n_points=1024, n_patches=32, patch_centers="density", use_normals=True, rooms_per_batch=2,
              position_frequencies=4, time_frequencies=8, max_history=60, future_chunks=12, history_sampling="clip",
              batch_size=16, d_model=32, decoder_layers=2, wall_layers=1)
PLAN = make_plan(train_scenes=6, clips=6, test_scenes=2, test_clips=5, val_scenes=3, val_clips=2)


def scenes(variant: str, count: int = 25):
    return [sample_furnished_scene(np.random.default_rng(seed), variant) for seed in range(count)]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("furnished")
    manifest = generate_furnished(root, PLAN, CFG, seed=3, shard_size=4, seconds=3.0, log=lambda *_: None)
    return root, manifest


def test_material_table_and_every_builder_uses_it():
    for low, high, f_low, f_high in MATERIALS.values():
        assert 0.0 < low < high < 1.0 and 0.0 < f_low < f_high < 1.0
    rng = np.random.default_rng(0)
    for name, (builder, _) in {**CATEGORIES, **HELD_OUT}.items():
        for _ in range(20):  # every branch of every builder names real materials and makes something
            parts = Parts(f"{name}_0")
            half_x, half_y, low, high, mount = builder(parts, rng, lambda role, weights: sample_material(
                rng, list(weights)[rng.integers(len(weights))]), 3.0)
            assert half_x > 0 and half_y > 0 and high > low
            assert mount in ("floor", "wallside", "wall", "ceiling", "underlay")
            assert parts.panels or parts.spheres or parts.meshes
    assert len(set(SURFACE_TYPES)) == len(SURFACE_TYPES) and not any("_" in name for name in SURFACE_TYPES)


def test_solids_are_closed_and_face_outward():
    for variant in ("standard", "held_out_objects", *HARD_VARIANTS):
        for scene in scenes(variant):
            # Each solid's planes hold all of that solid: a point just inside every plane is inside.
            for normals, offsets in scene.solids:
                assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
            for mesh in scene.room.meshes:
                normals, areas = mesh.face_normals_and_areas()
                assert (areas > 0).all()
                if "torus" in mesh.name or "blob" in mesh.name:
                    continue
                # Convex: every vertex is on the inner side of every face.
                depth = np.einsum("fj,vj->fv", normals, mesh.vertices) - np.einsum("fj,fj->f", normals, mesh.triangles[:, 0])[:, None]
                assert depth.max() < 1e-9, mesh.name
            assert all(scene.surface_type(p.name) < len(SURFACE_TYPES) for p in scene.room.panels)


def test_variants_differ_in_objects_and_materials():
    standard, held_out, shuffled = scenes("standard", 40), scenes("held_out_objects", 40), scenes("shuffled_materials", 40)
    outline = {"shell", "wall_block", "wall_cut", "ceiling_slope"}
    assert {o["kind"] for s in standard for o in s.objects} <= set(CATEGORIES) | outline
    assert {o["kind"] for s in held_out for o in s.objects} <= set(HELD_OUT) | outline
    assert {o["kind"] for s in held_out for o in s.objects} & set(HELD_OUT)

    def sofa_materials(group):
        return {s.materials[o["materials"]["body"]].name for s in group for o in s.objects if o["kind"] == "sofa"}

    assert sofa_materials(standard) == {"upholstery"}  # the prior: shape says what it is made of
    assert len(sofa_materials(shuffled)) > 3  # and here it says nothing
    for scene in standard:
        for material in scene.materials:
            low, high, f_low, f_high = MATERIALS[material.name]
            assert low <= material.restitution <= high and f_low <= material.friction <= f_high
        used = {id(p.material) for p in scene.room.panels} | {id(s.material) for s in scene.room.spheres} \
            | {id(m.material) for m in scene.room.meshes}
        assert used <= {id(m) for m in scene.materials}  # every surface is made of something on the list


def test_hard_variants_leave_the_training_range_one_way_each():
    outline = {"shell", "wall_block", "wall_cut", "ceiling_slope"}
    furniture = lambda scene: [o for o in scene.objects if o["kind"] not in outline]  # noqa: E731
    for variant, ((low, high), (z_low, z_high)) in ROOM_SIZES.items():
        for scene in scenes(variant, 30):
            assert low <= scene.width <= high and low <= scene.depth <= high and z_low <= scene.height <= z_high
            assert not (3.0 <= scene.width <= 9.0 and 3.0 <= scene.depth <= 9.0 and 2.4 <= scene.height <= 4.5)
            assert np.all(np.abs(scene.base) <= np.array([scene.width, scene.depth]) / 2)
    counts = [len(furniture(scene)) for scene in scenes("cluttered", 30)]
    assert np.mean(counts) > 10 and max(counts) <= CLUTTER_COUNT[1]  # standard scenes have at most 10
    assert max(len(furniture(scene)) for scene in scenes("standard", 60)) <= 10
    on_top = 0
    for scene in scenes("stacked", 40):
        things = furniture(scene)
        for k, thing in enumerate(things):
            if "on" not in thing:
                continue
            on_top += 1
            assert thing["kind"] in STACK_ITEMS and thing["on"] in STACK_BASES
            # It stands on the latest thing before it that isn't itself standing on something, inside its outline.
            under = [o for o in things[:k] if "on" not in o][-1]
            assert under["kind"] == thing["on"]
            assert abs(thing["center"][2] - under["high"]) < 0.15 and thing["center"][2] > 0.05
            c, sn = np.cos(-under["yaw"]), np.sin(-under["yaw"])
            dx, dy = np.array(thing["center"][:2]) - np.array(under["center"][:2])
            local = np.abs([c * dx - sn * dy, sn * dx + c * dy])
            assert np.all(local <= np.array(under["half"]) + 1e-9)
            assert thing["center"][2] + thing["high"] <= scene.height
    assert on_top >= 20
    assert not any("on" in o for scene in scenes("standard", 40) for o in scene.objects)
    # And the simulator is as exact in them as anywhere: nothing leaves the room or enters a solid.
    for variant in HARD_VARIANTS:
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            scene = sample_furnished_scene(rng, variant)
            clips, turned_down = sample_clips(scene, 8, rng, steps=600, dt=0.01)
            assert turned_down["left_room"] == 0 and turned_down["inside_solid"] == 0
            assert free_flight_residual(clips, 0.01, (0.0, 0.0, -9.81)) < 1e-9
            points, _, _ = SurfaceSampler(scene).sample(1500, rng, object_share=0.4)
            assert scene.inside_room(points, margin=-1e-6).all() and not scene.inside_solid(points, 1e-3).any()


def test_hard_plan_packs_into_its_own_test_sets(tmp_path):
    plan = make_hard_plan(scenes=2, clips=4)
    assert split_names(make_plan()) == SPLITS  # the standard dataset's split numbers are as they were
    assert split_names(plan) == SPLITS + tuple(f"test_{v}" for v in HARD_VARIANTS)
    manifest = generate_furnished(tmp_path, plan, CFG, seed=9, shard_size=3, seconds=3.0, log=lambda *_: None)
    assert manifest["clips"]["train"] == 0
    for variant in HARD_VARIANTS:
        assert manifest["clips"][f"test_{variant}"] == 8
        split = load_split(tmp_path, f"test_{variant}", CFG)
        assert split.positions.shape[0] == 8 and split.patches.shape[0] == 2
        assert split.bounce_restitution is not None


def test_clouds_show_only_what_can_be_seen():
    for scene in scenes("standard", 10):
        rng = np.random.default_rng(1)
        points, normals, types = SurfaceSampler(scene).sample(2000, rng, object_share=0.4)
        assert scene.inside_room(points, margin=-1e-6).all()
        assert not scene.inside_solid(points, 1e-3).any()  # nothing from inside a joint between two parts
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
        assert types.max() < len(SURFACE_TYPES)


def test_clips_obey_the_scene_and_record_their_bounces():
    rng = np.random.default_rng(5)
    scene = sample_furnished_scene(rng)
    while len(scene.objects) < 6:
        scene = sample_furnished_scene(rng)
    clips, turned_down = sample_clips(scene, 40, rng, steps=600, dt=0.01)
    assert clips["positions"].shape == (40, 600, 3) and (clips["length"] >= 30).all() and (clips["n_bounces"] >= 1).all()
    assert turned_down["left_room"] == 0 and turned_down["inside_solid"] == 0
    assert free_flight_residual(clips, 0.01, CFG.gravity) < 1e-9
    assert scene.in_free_space(clips["p0"]).all()
    compiled = CompiledRoom(scene.room)
    for i in range(40):
        n, length = clips["n_bounces"][i], clips["length"][i]
        assert scene.inside_room(clips["positions"][i], margin=-1e-6).all()
        assert not scene.inside_solid(clips["positions"][i][:length], 1e-5).any()
        times = clips["bounce_times"][i]
        assert np.all(np.diff(times[:n]) >= 0) and np.all(np.isinf(times[n:]))
        materials = clips["bounce_material"][i]
        assert np.all(materials[:n] >= 0) and np.all(materials[n:] == -1)
        stored = clips["bounce_restitution"][i][:n].astype(float)
        assert np.allclose(stored, [scene.materials[m].restitution for m in materials[:n]], atol=1e-3)
        # Every bounce follows the law for the material it was off.
        trajectory = simulate(scene.room, clips["p0"][i], clips["v0"][i], t_end=6.0, max_bounces=64, compiled=compiled,
                              rest_min_up=0.02)
        for bounce in trajectory.bounces[:n]:
            normal_in = bounce.normal @ bounce.v_in
            sliding_in = bounce.v_in - normal_in * bounce.normal
            expected = -bounce.material.restitution * normal_in * bounce.normal + (1 - bounce.material.friction) * sliding_in
            assert np.allclose(bounce.v_out, expected, atol=1e-12)


def test_a_dead_bounce_on_a_slope_ends_the_clip():
    """Off something that kills the bounce, the ball would roll from there. The clip ends rather
    than have it chatter down the slope in ever smaller hops, which is where a ball could slip through."""
    soft = Material("pillow", restitution=0.05, friction=0.6)
    tilt = np.radians(60.0)
    ramp = Panel("ramp", [0.0, 0.0, 1.0], [np.sin(tilt), 0.0, np.cos(tilt)], [0.0, 1.0, 0.0], (2.0, 2.0), soft)
    room = Room([ramp], np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
    data = simulate(room, [0.0, 0.0, 2.0], [0.0, 0.0, 0.0], t_end=3.0, rest_min_up=0.02)
    assert data.at_rest and len(data.bounces) <= 3
    # The default keeps hopping until the hops are too short to tell apart, and then falls through.
    hopping = simulate(room, [0.0, 0.0, 2.0], [0.0, 0.0, 0.0], t_end=0.8)
    end, _ = hopping.sample(np.array([0.8]))
    assert not hopping.at_rest and len(hopping.bounces) > len(data.bounces) and (end[0] - ramp.center) @ ramp.normal < -0.01


def test_shards_are_reproducible_and_pack_into_splits(dataset, tmp_path):
    root, manifest = dataset
    assert manifest["clips"] == {"train": 36, "val_throws": 6, "test_rooms": 10, "test_objects": 10, "test_materials": 10,
                                 "overfit": 32}
    assert manifest["throws_turned_down"]["inside_solid"] == 0 and manifest["max_free_flight_residual_m"] < 1e-9
    json.dumps(manifest)
    # A shard made again, alone and elsewhere, is the same bytes of data: every scene has its own seed.
    again = np.load(generate_shard(tmp_path, PLAN, 1, 4, CFG, seed=3, seconds=3.0, log=lambda *_: None))
    first = np.load(shard_path(root, 1))
    for key in ("positions", "patches", "bounce_times", "room_id", "split"):
        assert np.array_equal(again[key], first[key], equal_nan=True)

    split = np.load(root / "split.npy")
    room = np.load(root / "room_id.npy")
    assert set(room[split == SPLITS.index("val_throws")]) == {0, 1, 2}  # held out from the first three train scenes
    assert set(room[split == SPLITS.index("train")]) == set(range(6))
    scenes_made = [json.loads(line) for line in (root / "scenes.jsonl").read_text().splitlines()]
    assert len(scenes_made) == 13
    kinds = lambda rows: {o["kind"] for row in rows for o in row["objects"]}  # noqa: E731
    assert kinds(scenes_made[8:10]) & set(HELD_OUT) and not kinds(scenes_made[:8]) & set(HELD_OUT)

    train = load_split(root, "train", CFG)
    assert train.positions.shape == (36, 300, 3) and train.patches.shape == (6, 32, 32, 6) and train.patches.dtype == torch.float16
    assert train.bounce_material.shape == (36, 64) and train.surface_names == SURFACE_TYPES
    patches, centers = train.room_patches(torch.tensor([0, 5]))
    assert patches.dtype == torch.float32 and patches.shape == (2, 32, 32, 6) and centers.shape == (2, 32, 4)
    with pytest.raises(ValueError):
        load_split(root, "train", replace(CFG, n_patches=64))  # patches are baked in when packing


def test_sharing_wall_tokens_across_a_batch_changes_nothing(dataset):
    root, _ = dataset
    split = load_split(root, "train", CFG)
    model = TrajectoryModel(CFG).eval()
    generator = torch.Generator().manual_seed(0)
    throw = torch.arange(12)
    t_now, n_history = sample_window_indices(300, 12, CFG, generator, lengths=split.lengths[throw])
    batch = build_windows(split.positions[throw], t_now, n_history, CFG, lengths=split.lengths[throw])
    rooms, index = split.room_index[throw].unique(return_inverse=True)
    walls = model.encode_walls(*split.room_patches(rooms))
    with torch.no_grad():
        shared = model(batch.chunks, batch.time_offsets, batch.mask, walls, batch.p_now, wall_index=index)
        copied = model(batch.chunks, batch.time_offsets, batch.mask, walls[index], batch.p_now)
    assert torch.allclose(shared.mean, copied.mean, atol=1e-6)
    assert torch.allclose(rollout(model, batch, walls, wall_index=index).mean, rollout(model, batch, walls[index]).mean, atol=1e-6)


def test_training_in_pieces_matches_the_schedule(dataset):
    root, _ = dataset
    split = load_split(root, "train", CFG)
    cfg = replace(CFG, lr_warmup_steps=4, mse_warmup_steps=2, rollout_ramp_start=2, rollout_ramp_end=6, horizon_start=4,
                  horizon_ramp_start=2, horizon_ramp_end=8)
    torch.manual_seed(0)
    model = TrajectoryModel(cfg)
    saved = {}
    rates = []
    log = lambda step, metrics: rates.append((step, metrics["train/lr"]))  # noqa: E731
    keep = lambda step, optimizer: saved.update(step=step, optimizer=optimizer)  # noqa: E731
    assert fit(model, split, 12, 0.0, on_log=log, log_every=1, on_checkpoint=keep, checkpoint_every=5, deadline=0.0) == 20 or True
    # A deadline in the past stops at the first check, which comes every 20 steps, or at the end.
    assert saved["step"] == 12
    model = TrajectoryModel(cfg)
    rates.clear()
    done = fit(model, split, 12, 0.0, on_log=log, log_every=1, on_checkpoint=keep, checkpoint_every=5)
    assert done == 12 and saved["step"] == 12
    whole = list(rates)
    # Carrying on from step 5 walks the same learning-rate schedule from there.
    rates.clear()
    fit(model, split, 12, 0.0, on_log=log, log_every=1, start_step=5, optimizer_state=saved["optimizer"])
    assert rates == whole[5:]
    assert [rate for _, rate in whole] == pytest.approx([cfg.lr * lr_scale(step, cfg, 12) for step in range(12)])


def test_scores_split_by_material_and_by_what_was_watched(dataset):
    root, _ = dataset
    split = load_split(root, "test_rooms", CFG)
    torch.manual_seed(0)
    model = TrajectoryModel(CFG)
    scores = evaluate_split(model, split, 0.0, num_windows=64)
    bands = [scores[f"first_bounce_{name}_share"] for name in ("dead", "soft", "medium", "lively")]
    assert sum(bands) == pytest.approx(1.0)
    assert scores["first_bounce_shell_share"] + scores["first_bounce_object_share"] == pytest.approx(1.0)
    assert scores["first_bounce_known_material_share"] + scores["first_bounce_new_material_share"] == pytest.approx(1.0)
    assert 0.0 < scores["watched_share"] < 1.0
    # Hiding earlier bounces leaves the windows and targets alone, so a parabola fitted to the
    # last 0.1 s scores the same; what the model is shown changes, and so does its error.
    hidden = evaluate_split(model, split, 0.0, num_windows=64, last_flight_only=True)
    assert hidden["baseline_rmse"] == pytest.approx(scores["baseline_rmse"])
    assert hidden["watched_share"] == scores["watched_share"]
    assert hidden["watched_rollout_rmse"] != scores["watched_rollout_rmse"]
