import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.ball_sim import simulate
from catcher.room import Material
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import _bounce_metrics, evaluate_split
from catcher.trajectory.generate_data import bounce_residuals, generate_single_bounce, sample_bounce_throws
from catcher.trajectory.model import TrajectoryModel, build_wall_patches
from catcher.trajectory.scenes import SURFACE_TYPES, SurfaceSampler, sample_scene
from catcher.trajectory.train import fit
from catcher.trajectory.windows import WindowBatch

CFG = replace(TrajectoryConfig(), n_points=1024, n_patches=32, patch_centers="density", use_normals=True, rooms_per_batch=2)
MAT = Material("fixed", restitution=0.5, friction=0.0)


@pytest.fixture(scope="module")
def scenes():
    rng = np.random.default_rng(0)
    return [sample_scene(rng, MAT) for _ in range(12)]


def test_scenes_stay_inside_their_rooms(scenes):
    kinds = set()
    for s in scenes:
        kinds.update(o["kind"] for o in s.objects)
        for sphere in s.room.spheres:
            local = s.to_local(sphere.center)
            assert np.all(np.abs(local[:2]) + sphere.radius <= np.array([s.width, s.depth]) / 2)
            assert local[2] + sphere.radius <= s.height
        for mesh in s.room.meshes:
            local = s.to_local(mesh.vertices)
            assert np.all(np.abs(local[:, :2]) <= np.array([s.width, s.depth]) / 2) and local[:, 2].max() <= s.height
        np.testing.assert_allclose(s.to_world(s.to_local(np.array([0.3, -0.4, 1.0]))), [0.3, -0.4, 1.0], atol=1e-12)
    assert kinds == {"sphere", "box", "table", "board", "mesh"}


def test_cloud_points_lie_on_visible_surfaces(scenes):
    rng = np.random.default_rng(1)
    for s in scenes:
        points, normals, kind = SurfaceSampler(s).sample(2000, rng, object_share=0.4)
        assert s.inside_room(points, margin=-1e-9).all()
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-9)
        on_sphere = kind == SURFACE_TYPES.index("sphere")
        if on_sphere.any():
            distance = np.min([np.abs(np.linalg.norm(points[on_sphere] - sp.center, axis=1) - sp.radius)
                               for sp in s.room.spheres], axis=0)
            assert distance.max() < 1e-9
        floor = kind == SURFACE_TYPES.index("floor")
        assert np.abs(points[floor, 2]).max() < 1e-9 and np.all(points[~floor, 2] > 1e-6)
        if s.objects:  # up to the requested share; less when objects are partly buried in the floor
            assert 0.15 < (kind >= SURFACE_TYPES.index("sphere")).mean() < 0.45


def test_throws_bounce_exactly_once_and_obey_the_bounce_law(scenes):
    rng = np.random.default_rng(2)
    cfg = replace(CFG, n_points=256)
    for s in scenes[:6]:
        throws, rate = sample_bounce_throws(s, 12, rng, cfg)
        assert 0 < rate <= 1 and throws["positions"].shape == (12, 100, 3)
        position_error, law_error = bounce_residuals(throws, 0.5, cfg)
        assert position_error.max() < 1e-9 and law_error.max() < 1e-9
        assert bounce_residuals(throws, 0.6, cfg)[1].min() > 1e-3  # the check can tell 0.5 from 0.6
        assert np.all((throws["bounce_time"] > 0.15) & (throws["bounce_time"] < 0.85))
        for i in range(12):
            traj = simulate(s.room, throws["p0"][i], throws["v0"][i], t_end=1.0)
            assert len(traj.bounces) == 1
            assert throws["bounce_normal"][i] @ throws["v_in"][i] < 0  # stored normal faces the incoming ball
            if SURFACE_TYPES[throws["surface_type"][i]] == "sphere":
                radial = [(throws["bounce_position"][i] - sp.center) / sp.radius for sp in s.room.spheres]
                assert max(r @ throws["bounce_normal"][i] for r in radial) == pytest.approx(1.0, abs=1e-9)


def test_density_patches_put_small_patches_on_closely_scanned_points():
    g = torch.Generator().manual_seed(0)
    wall = torch.rand(600, 3, generator=g) * torch.tensor([6.0, 6.0, 0.0])
    ball = torch.nn.functional.normalize(torch.randn(400, 3, generator=g), dim=1) * 0.3 + torch.tensor([3.0, 3.0, 1.0])
    points, normals = torch.cat([wall, ball]), torch.cat([torch.tensor([[0.0, 0, 1]]).expand(600, 3), (ball - torch.tensor([3.0, 3.0, 1.0])) / 0.3])
    patches, centers = build_wall_patches(points, CFG, normals)
    assert patches.shape == (32, 32, 6) and centers.shape == (32, 4)
    np.testing.assert_allclose(patches[..., :3].norm(dim=-1).amax(1), 1.0, atol=1e-3)  # scaled to unit radius
    on_ball = (centers[:, :3] * CFG.length_scale - torch.tensor([3.0, 3.0, 1.0])).norm(dim=1) < 0.31
    assert on_ball.sum() >= 14
    radius = torch.exp(centers[:, 3])
    assert radius[on_ball].median() < 0.5 * radius[~on_ball].median()
    np.testing.assert_allclose(patches[..., 3:].norm(dim=-1), 1.0, atol=1e-5)  # normals are passed through unscaled


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("bounce")
    splits = {"train": (3, 10), "val_throws": (3, 2), "test_rooms": (2, 4), "overfit": (1, 4)}
    manifest = generate_single_bounce(root, CFG, restitution=0.5, seed=0, workers=1, splits=splits, log=lambda _: None)
    return root, manifest


def test_generated_dataset_layout(tiny_dataset):
    root, manifest = tiny_dataset
    assert manifest["throws"] == {"train": 30, "val_throws": 6, "test_rooms": 8, "overfit": 4}
    assert manifest["max_bounce_law_error_m_per_s"] < 1e-9
    assert len(list((root / "rooms").glob("*.npz"))) == 6
    room = np.load(root / "rooms" / "room_0000.npz")
    assert room["points"].shape == (1024, 3) and room["normals"].shape == (1024, 3) and room["point_type"].shape == (1024,)
    json.loads(str(room["objects_json"]))
    data = np.load(root / "trajectories.npz")
    train = data["split"] == 0
    val = data["split"] == 1
    assert set(data["room_id"][val]) == set(data["room_id"][train]) == {0, 1, 2}  # held-out throws, same scenes
    assert not set(data["room_id"][data["split"] == 2]) & {0, 1, 2}


def test_split_loading_grouped_batches_and_training(tiny_dataset):
    root, _ = tiny_dataset
    train = load_split(root, "train", CFG)
    assert (root / "patches_32x32_density_normals.pt").exists()
    again = load_split(root, "train", CFG)  # second load comes from the cache
    assert torch.equal(train.patches, again.patches)
    assert train.patches.shape == (3, 32, 32, 6) and train.centers.shape == (3, 32, 4)
    assert train.bounce_time.shape == (30,) and train.surface_names == SURFACE_TYPES
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        throw = train.sample_throws(16, g, rooms_per_batch=2)
        assert len(train.room_index[throw].unique()) <= 2
    seen = torch.cat([train.sample_throws(16, g, rooms_per_batch=2) for _ in range(200)])
    assert len(seen.unique()) == 30  # every throw is reachable
    few = train.first_per_room(4)
    assert few.positions.shape[0] == 12 and few.bounce_time.shape == (12,)

    torch.manual_seed(0)
    model = TrajectoryModel(replace(CFG, batch_size=16))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fit(model, train, steps=3, noise_std=0.0)
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items() if k.startswith("wall_encoder"))
    scores = evaluate_split(model, load_split(root, "test_rooms", CFG), 0.0, num_windows=64)
    for key in ("ahead_pre_rmse", "ahead_post_rmse", "ahead_post_baseline_rmse", "seen_rollout_rmse", "rollout_rmse"):
        assert np.isfinite(scores[key])
    assert 0 < scores["ahead_share"] < 1
    json.dumps(scores)


def test_bounce_metrics_separate_before_and_after():
    cfg = TrajectoryConfig()
    steps = cfg.future_chunks * cfg.chunk_len

    class Fake:  # the three fields _bounce_metrics reads
        bounce_time = torch.tensor([0.305, 0.10, 0.95])
        surface_type = torch.tensor([3, 2, 2])
        surface_names = SURFACE_TYPES

    t_now = torch.tensor([19, 19, 19])  # window covers 0.20 s to 0.69 s
    throw = torch.arange(3)
    targets = torch.zeros(3, cfg.future_chunks, cfg.chunk_len, 3)
    batch = WindowBatch(torch.zeros(3, cfg.num_tokens, cfg.chunk_len, 3), torch.zeros(3, cfg.num_tokens),
                        torch.ones(3, cfg.num_tokens, dtype=torch.bool), targets, torch.zeros(3, 3))
    mean = torch.zeros_like(targets).flatten(1, 2)
    step_time = (20 + torch.arange(steps)) * cfg.dt
    mean[0, step_time >= 0.305, 0] = 0.06 / cfg.length_scale  # throw 0: 6 cm off, but only after its bounce
    mean[1, :, 1] = 0.02 / cfg.length_scale  # throw 1 bounced before the window: 2 cm off throughout
    mean = mean.view_as(targets)
    out = _bounce_metrics(Fake, throw, t_now, batch, mean, torch.zeros_like(mean), cfg)
    assert out["ahead_pre_rmse"] == pytest.approx(0.0, abs=1e-7)
    assert out["ahead_post_rmse"] == pytest.approx(0.06, rel=1e-4)
    assert out["seen_rollout_rmse"] == pytest.approx(0.02, rel=1e-4)
    assert out["none_rollout_rmse"] == pytest.approx(0.0, abs=1e-7)
    assert out["surface_sphere_post_rmse"] == pytest.approx(0.06, rel=1e-4)
    assert np.isnan(out["surface_wall_post_rmse"])  # no wall bounce falls inside a window
    assert out["ahead_share"] == pytest.approx(1 / 3) and out["seen_share"] == pytest.approx(1 / 3)


def test_patches_follow_room_ids_past_ten_thousand_rooms(tmp_path):
    """Room files are numbered with four digits, so ids of 10000 and up must not be sorted as text."""
    from catcher.trajectory.dataset import _room_patches

    cfg = replace(CFG, n_points=64, n_patches=4, patch_size=8, use_normals=False)
    (tmp_path / "rooms").mkdir()
    ids = [999, 1000, 1001, 9999, 10000, 10001]
    for room_id in ids:
        # Each room's cloud sits at a height equal to its id, so its patches identify it.
        points = np.random.default_rng(room_id).uniform(0, 1, size=(64, 3)).astype(np.float32)
        points[:, 2] += room_id
        np.savez(tmp_path / "rooms" / f"room_{room_id:04d}.npz", points=points)
    _, centers = _room_patches(tmp_path, cfg, "cpu")
    heights = (centers[:, :, 2] * cfg.length_scale).mean(1).round().int().tolist()
    assert heights == [h + (0 if abs(h - i) < 1 else 0) for h, i in zip(heights, ids)] and \
        all(abs(h - i) <= 1 for h, i in zip(heights, ids))
