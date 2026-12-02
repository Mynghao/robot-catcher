"""Long clips: many bounces, any length of history, a horizon that grows during training."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.room import Material
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import _clip_metrics, evaluate_split, rollout
from catcher.trajectory.generate_data import free_flight_residual, generate_long_clips, sample_long_throws
from catcher.trajectory.model import TrajectoryModel, build_wall_patches
from catcher.trajectory.scenes import SURFACE_TYPES, sample_scene
from catcher.trajectory.train import fit, future_predictions, gaussian_nll, horizon_at, teacher_forced_loss
from catcher.trajectory.windows import build_windows, sample_window_indices

CFG = replace(TrajectoryConfig(), n_points=1024, n_patches=32, patch_centers="density", use_normals=True, rooms_per_batch=2,
              position_frequencies=4, time_frequencies=8, max_history=80, future_chunks=20, history_sampling="clip",
              batch_size=16)
MAT = Material("fixed", restitution=0.5, friction=0.0)
SPLITS = {"train": (3, 10), "val_throws": (3, 2), "test_rooms": (2, 6), "overfit": (1, 4)}


@pytest.fixture(scope="module")
def clips():
    """A scene with objects and 40 clips in it."""
    rng = np.random.default_rng(3)
    scene = sample_scene(rng, MAT)
    while len(scene.objects) < 3:
        scene = sample_scene(rng, MAT)
    throws, _ = sample_long_throws(scene, 40, rng, steps=400, dt=0.01, min_bounces=5, min_steps=100)
    return scene, throws


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("long")
    manifest = generate_long_clips(root, CFG, seed=5, workers=1, splits=SPLITS, log=lambda *_: None)
    return root, manifest


def test_clips_have_many_bounces_and_end_when_the_ball_stops(clips):
    scene, throws = clips
    assert throws["positions"].shape == (40, 400, 3)
    assert (throws["n_bounces"] >= 5).all() and (throws["length"] >= 100).all()
    assert scene.in_free_space(throws["p0"]).all()
    for i in range(40):
        n, length = throws["n_bounces"][i], throws["length"][i]
        times = throws["bounce_times"][i]
        assert np.all(np.diff(times[:n]) >= 0) and np.all(np.isinf(times[n:]))
        assert times[n - 1] <= (length - 1) * 0.01 + 1e-9
        assert np.all(throws["bounce_surface"][i][:n] >= 0) and np.all(throws["bounce_surface"][i][n:] == -1)
        # Past its length a clip holds one position: where the ball stopped.
        assert np.all(throws["positions"][i][length:] == throws["positions"][i][-1])
    assert scene.inside_room(throws["positions"], margin=-1e-6).all()
    assert free_flight_residual(throws, 0.01, CFG.gravity) < 1e-9


def test_free_space_excludes_the_insides_of_objects(clips):
    scene, _ = clips
    for item in scene.objects:
        if item["kind"] == "board":
            continue
        center = np.array(item["center"], dtype=float)
        if item["kind"] == "table":
            center[2] = item["height"] - 0.01  # inside the table top
        if scene.inside_room(scene.to_world(center), 0.05):
            assert not scene.in_free_space(scene.to_world(center))


def test_dataset_layout_and_loading(dataset):
    root, manifest = dataset
    assert manifest["throws"] == {"train": 30, "val_throws": 6, "test_rooms": 12, "overfit": 4}
    assert manifest["max_free_flight_residual_m"] < 1e-9 and manifest["bounces_per_clip"]["fewest"] >= 5
    json.dumps(manifest)
    train = load_split(root, "train", CFG)
    assert train.positions.shape == (30, 400, 3) and train.lengths.shape == (30,)
    assert train.bounce_times.shape == (30, 64) and train.bounce_surface.shape == (30, 64)
    assert train.surface_names == SURFACE_TYPES and train.bounce_time is None
    few = train.first_per_room(4)
    assert few.positions.shape[0] == 12 and few.lengths.shape == (12,) and few.bounce_times.shape == (12, 64)


def test_clip_windows_stay_inside_their_clips():
    g = torch.Generator().manual_seed(0)
    lengths = torch.randint(100, 401, (5000,), generator=g)
    t_now, h = sample_window_indices(400, 5000, CFG, g, lengths=lengths)
    C = CFG.chunk_len
    assert (t_now >= C * CFG.min_history - 1).all() and (t_now + C < lengths).all()  # one whole chunk to predict
    available = (t_now + 1) // C
    assert (h <= available).all() and (h >= CFG.min_history).all()
    whole = (h == available).float().mean()
    assert 0.7 < whole < 0.85  # all but about history_crop_share use everything since the clip began
    # Late moments are as likely as early ones: histories reach close to the longest clip.
    assert h.max() >= 75


def test_targets_past_the_end_of_a_clip_are_masked():
    positions = torch.arange(400, dtype=torch.float32)[None, :, None].expand(3, -1, 3).clone()
    lengths = torch.tensor([400, 130, 131])
    t_now = torch.tensor([99, 99, 99])
    b = build_windows(positions, t_now, torch.tensor([20, 20, 7]), CFG, lengths=lengths)
    assert b.history_slots == 20 and b.targets.shape == (3, 20, 5, 3) and b.chunks.shape[1] == 20 + 19
    assert b.target_mask[0].all()
    # Steps 100..129 are 6 whole chunks; a 131-step clip holds one step more, not one chunk more.
    assert b.target_mask[1].tolist() == [True] * 6 + [False] * 14 and torch.equal(b.target_mask[1], b.target_mask[2])
    assert b.mask[2, :20].tolist() == [False] * 13 + [True] * 7
    # Targets are offsets from the last observed position, here step 99.
    np.testing.assert_allclose(b.targets[0, :, :, 0].flatten() * CFG.length_scale, np.arange(1, 101), rtol=1e-6)
    # A shorter horizon keeps the first chunks of the longer one.
    short = build_windows(positions, t_now, torch.tensor([20, 20, 7]), CFG, lengths=lengths, future_chunks=8)
    assert short.targets.shape[1] == 8 and torch.equal(short.targets, b.targets[:, :8])
    assert torch.equal(short.target_mask, b.target_mask[:, :8])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TrajectoryModel(CFG).eval()


@pytest.fixture(scope="module")
def walls(model):
    g = torch.Generator().manual_seed(0)
    points = torch.rand(1024, 3, generator=g) * 4 - 2
    normals = torch.nn.functional.normalize(torch.randn(1024, 3, generator=g), dim=1)
    patches, centers = build_wall_patches(points, CFG, normals)
    return model.encode_walls(patches[None], centers[None])


def some_windows(n=6, seed=0, **kw):
    g = torch.Generator().manual_seed(seed)
    positions = torch.cumsum(0.02 * torch.randn(n, 400, 3, generator=g), dim=1)
    lengths = torch.randint(150, 401, (n,), generator=g)
    t_now, h = sample_window_indices(400, n, CFG, g, lengths=lengths)
    return positions, lengths, t_now, h, build_windows(positions, t_now, h, CFG, lengths=lengths, **kw)


def test_model_has_no_slot_embedding_and_takes_any_length(model, walls):
    assert model.slot_embedding is None
    *_, b = some_windows()
    w = walls.expand(6, -1, -1)
    with torch.no_grad():
        assert model(b.chunks, b.time_offsets, b.mask, w).mean.shape == (*b.chunks.shape[:2], 5, 3)
        # Longer than anything in the config: 150 history chunks.
        long = model(torch.randn(2, 180, 5, 3), 0.05 * torch.arange(-150, 30)[None].expand(2, -1).float(),
                     torch.ones(2, 180, dtype=torch.bool), walls.expand(2, -1, -1))
    assert long.mean.shape == (2, 180, 5, 3) and torch.isfinite(long.mean).all()


def test_predictions_do_not_depend_on_how_much_padding_a_batch_has(model, walls):
    positions, lengths, t_now, h, b = some_windows()
    alone = build_windows(positions[:1], t_now[:1], h[:1], CFG, lengths=lengths[:1])  # padded to its own history only
    assert alone.history_slots == int(h[0]) <= b.history_slots
    with torch.no_grad():
        together = future_predictions(model(b.chunks, b.time_offsets, b.mask, walls.expand(6, -1, -1)), CFG, b.history_slots)
        single = future_predictions(model(alone.chunks, alone.time_offsets, alone.mask, walls), CFG, alone.history_slots)
    np.testing.assert_allclose(together.mean[:1], single.mean, atol=2e-5)


def test_rollout_matches_teacher_forcing_on_its_own_predictions(model, walls):
    *_, b = some_windows(future_chunks=12)
    w = walls.expand(6, -1, -1)
    K = b.history_slots
    result = rollout(model, b, w)
    assert result.mean.shape == (6, 12, 5, 3)
    chunks = b.chunks.clone()
    chunks[:, K:] = b.p_now[:, None, None] + result.mean[:, :11]
    with torch.no_grad():
        tf = future_predictions(model(chunks, b.time_offsets, b.mask, w), CFG, K)
    np.testing.assert_allclose(tf.mean, result.mean, atol=2e-5)


def test_masked_targets_do_not_reach_the_loss(model, walls):
    *_, b = some_windows()
    assert not b.target_mask.all() and b.target_mask.any()
    w = walls.expand(6, -1, -1)
    loss, pred = teacher_forced_loss(model, b, w)
    junk = b.targets.clone()
    junk[~b.target_mask] = 1e3
    again = gaussian_nll(pred, junk, CFG.nll_beta, b.target_mask)
    assert torch.isfinite(loss) and again.item() == pytest.approx(loss.item(), rel=1e-6)
    # With every target present, the masked loss of a 10-chunk window is the plain one.
    ten = type(pred)(pred.mean[:, :10], pred.logvar[:, :10])
    everything = torch.ones(6, 10, dtype=torch.bool)
    assert gaussian_nll(ten, b.targets[:, :10], 0.5, everything).item() == pytest.approx(
        gaussian_nll(ten, b.targets[:, :10], 0.5).item(), rel=1e-5)


def test_horizon_grows_from_its_start_to_the_full_length():
    cfg = replace(CFG, future_chunks=60, horizon_start=10, horizon_ramp_start=1000, horizon_ramp_end=3000)
    assert [horizon_at(s, cfg) for s in (0, 1000, 2000, 3000, 9000)] == [10, 10, 35, 60, 60]
    assert horizon_at(0, replace(cfg, horizon_start=0)) == 60  # no ramp


def test_clip_metrics_count_bounces_from_now():
    cfg = replace(CFG, future_chunks=60)

    class Fake:  # the fields _clip_metrics reads
        bounce_times = torch.tensor([[0.50, 1.305, 1.80, float("inf")], [0.20, 0.30, 0.40, 3.9]])
        bounce_surface = torch.tensor([[0, 3, 2, -1], [2, 2, 0, 7]])
        surface_names = SURFACE_TYPES

    t_now = torch.tensor([99, 99])  # now is 0.99 s; steps run from 1.00 s to 3.99 s
    step_time = (100 + torch.arange(300)) * cfg.dt
    error = torch.zeros(2, 300)
    error[0, (step_time >= 1.305) & (step_time < 1.80)] = 0.06**2  # 6 cm off after the next bounce, off a sphere
    error[0, step_time >= 1.80] = 0.20**2  # and 20 cm off after the one after that
    error[1] = 0.01**2
    valid = torch.ones(2, 60, 1, dtype=torch.bool)
    valid[1, 20:] = False  # the second clip ends 1 s from now, before its last bounce
    out = _clip_metrics(Fake, torch.arange(2), t_now, valid, error.view(2, 60, 5), torch.ones(2, 60, 5),
                        torch.ones(2, 60, 5), cfg)
    assert out["bounces_1_rmse"] == pytest.approx(0.06, rel=1e-5)
    assert out["bounces_2_rmse"] == pytest.approx(0.20, rel=1e-5)
    assert np.isnan(out["bounces_3_to_4_rmse"])
    assert out["near_first_bounce_rmse"] == pytest.approx(0.06, rel=1e-5)
    assert out["surface_sphere_first_bounce_rmse"] == pytest.approx(0.06, rel=1e-5)
    assert np.isnan(out["surface_mesh_first_bounce_rmse"])  # that bounce is past the end of its clip
    # Before any bounce: clip 0 until 1.305 s (error 0) and all 100 valid steps of clip 1 (1 cm).
    assert out["bounces_0_rmse"] == pytest.approx(np.sqrt(100 * 0.01**2 / 131), rel=1e-4)
    assert out["horizon_2_to_3s_rmse"] == pytest.approx(0.20, rel=1e-5)  # only clip 0 lasts that long
    assert out["bounces_0_baseline_rmse"] == pytest.approx(1.0)


def test_training_on_a_range_of_noise_sizes(dataset):
    root, _ = dataset
    cfg = replace(CFG, rollout_ramp_start=0, rollout_ramp_end=1, mse_warmup_steps=0,
                  obs_noise_low=0.001, obs_noise_high=0.03, obs_noise_clean_share=0.25)
    train = load_split(root, "train", cfg)
    torch.manual_seed(0)
    model = TrajectoryModel(cfg)
    logged = []
    fit(model, train, steps=6, noise_std=0.0, on_log=lambda step, m: logged.append(m), log_every=1)
    noise = [m["train/noise_mm"] for m in logged]
    assert all(0 < n < 30 for n in noise) and len(set(noise)) == len(noise)  # a fresh draw at every step
    assert all(np.isfinite(v) for m in logged for v in m.values())
    # Scoring takes whatever noise it is asked for, on the same windows.
    val = load_split(root, "val_throws", cfg)
    clean, noisy = (evaluate_split(model, val, std, num_windows=32) for std in (0.0, 0.02))
    assert np.isfinite(clean["rollout_rmse"]) and np.isfinite(noisy["rollout_rmse"])
    assert clean["rollout_rmse"] != noisy["rollout_rmse"]


def test_training_and_scoring_run_on_long_clips(dataset):
    root, _ = dataset
    cfg = replace(CFG, horizon_start=4, horizon_ramp_start=1, horizon_ramp_end=4, rollout_ramp_start=0, rollout_ramp_end=2,
                  mse_warmup_steps=1)
    train = load_split(root, "train", cfg)
    torch.manual_seed(0)
    model = TrajectoryModel(cfg)
    logged = []
    fit(model, train, steps=5, noise_std=0.0, on_log=lambda step, m: logged.append(m), log_every=1)
    assert [m["train/horizon_s"] for m in logged] == pytest.approx([0.2, 0.2, 0.45, 0.75, 1.0])
    assert all(np.isfinite(v) for m in logged for v in m.values())
    scores = evaluate_split(model, load_split(root, "test_rooms", cfg), 0.0, num_windows=48)
    for key in ("rollout_rmse", "near_pre_bounce_rmse", "near_first_bounce_rmse", "horizon_0_to_0p5s_rmse",
                "horizon_0p5_to_1s_rmse", "bounces_1_rmse", "coverage_90"):
        assert np.isfinite(scores[key]), key
    assert len(scores["rollout_rmse_by_chunk"]) == 20
    assert sum(scores[f"bounces_{name}_share"] for name in ("0", "1", "2", "3_to_4", "5_plus")) == pytest.approx(1.0)
    json.dumps(scores)
