import numpy as np
import torch

from catcher.ball_sim import GRAVITY, simulate
from catcher.catch.cloud_sim import ball_state, cloud_from_patches, draw_shell, make_cloud, predict, rollout
from catcher.room import Material, Panel, Room
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.model import build_wall_patches


def box_cloud(rng, spacing=0.1, size=4.0, height=3.0):
    """A floor and one wall of a room, scanned on a jittered grid, with the normals a scan gives."""
    g = np.arange(0.0, size, spacing)
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    jitter = lambda n: rng.uniform(0.0, spacing, n)  # noqa: E731
    floor = np.column_stack([a + jitter(len(a)), b + jitter(len(a)), np.zeros(len(a))])
    h = np.arange(0.0, height, spacing)
    c, d = (x.ravel() for x in np.meshgrid(g, h))
    wall = np.column_stack([np.full(len(c), size), c + jitter(len(c)), d + jitter(len(c))])
    points = np.vstack([floor, wall])
    normals = np.vstack([np.tile([0.0, 0.0, 1.0], (len(floor), 1)), np.tile([-1.0, 0.0, 0.0], (len(wall), 1))])
    return points, normals


def test_a_ball_bounces_off_a_scanned_floor_and_wall_as_off_the_real_ones():
    rng = np.random.default_rng(0)
    cloud = make_cloud(*box_cloud(rng))
    assert set(cloud.kind) == {0, 1}  # floor and wall, told apart by the way they face
    floor, wall = Material("floor", 0.7, 0.1), Material("wall", 0.5, 0.2)
    room = Room(panels=[Panel("floor", np.array([2.0, 2.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), (2.0, 2.0), floor),
                        Panel("wall", np.array([4.0, 2.0, 1.5]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), (2.0, 1.5), wall)])
    p0, v0 = np.array([1.0, 2.0, 1.0]), np.array([2.5, 0.2, 1.0])
    times = 0.02 * np.arange(1, 101)
    shell = np.array([[0.7, 0.1], [0.5, 0.2], [0.5, 0.5]])
    got = rollout(cloud, p0, v0, times, shell, np.array([[0.5, 0.5]]), rng)
    truth = simulate(room, p0, v0, t_end=2.0)
    assert len(truth.bounces) >= 3
    np.testing.assert_allclose(got, truth.sample(times)[0], atol=1e-6)


def test_a_disc_is_met_only_from_its_front():
    rng = np.random.default_rng(1)
    cloud = make_cloud(*box_cloud(rng))
    below = rollout(cloud, np.array([2.0, 2.0, -0.5]), np.array([0.0, 0.0, 6.0]), np.array([0.2, 0.4]), np.full((3, 2), 0.5),
                    np.array([[0.5, 0.5]]), rng)
    assert below[0, 2] > 0.0  # up through the floor's back, as a ball leaving a surface passes its neighbours' planes


def test_the_state_is_read_from_the_last_positions():
    t = 0.01 * np.arange(12)[:, None]
    p0, v0 = np.array([0.3, -0.2, 1.0]), np.array([1.0, 2.0, 3.0])
    seen = p0 + v0 * t + 0.5 * GRAVITY * t**2
    p, v = ball_state(seen, 0.01)
    np.testing.assert_allclose(p, seen[-1])
    np.testing.assert_allclose(v, v0 + GRAVITY * 0.11, atol=1e-9)
    still = np.tile([1.0, 1.0, 0.0], (5, 1))
    assert not ball_state(still, 0.01)[1].any()


def test_runs_differ_only_after_the_first_bounce_and_patches_give_the_cloud_back():
    rng = np.random.default_rng(2)
    points, normals = box_cloud(rng)
    cfg = TrajectoryConfig(n_patches=256, patch_size=32, patch_centers="spacing", use_normals=True)
    patches, centers = build_wall_patches(torch.from_numpy(points).float(), cfg, torch.from_numpy(normals).float(),
                                          torch.zeros(len(points), dtype=torch.bool))
    cloud = cloud_from_patches(patches.numpy().astype(np.float16), centers.numpy(), cfg.length_scale)
    nearest = np.linalg.norm(cloud.points[:, None] - points[None], axis=2).min(1)
    assert nearest.max() < 2e-3 and len(cloud.points) > 0.8 * len(points)
    pools = {"floor": np.array([[0.4, 0.1], [0.9, 0.1]]), "wall": np.array([[0.5, 0.2]]), "ceiling": np.array([[0.5, 0.2]]),
             "object": np.array([[0.5, 0.5]])}
    shell = draw_shell(pools, 16, rng)
    t = 0.01 * np.arange(10)[:, None]
    seen = np.array([1.0, 2.0, 1.0]) + np.array([1.0, 0.0, 0.0]) * t + 0.5 * GRAVITY * t**2
    futures = predict(cloud, seen, 0.01, 0.02 * np.arange(1, 101), shell, pools, rng)
    spread = futures.std(0).max(1)
    # It lands 0.36 s from now: point 17 is the last before that.
    assert futures.shape == (16, 100, 3) and spread[:17].max() < 1e-9 and spread[20:].min() > 0.01


def test_a_noisy_ball_is_fitted_back_to_its_last_bounce():
    rng = np.random.default_rng(3)
    t = 0.01 * np.arange(40)[:, None]
    first = np.array([0.0, 0.0, 1.0]) + np.array([1.0, 0.0, -3.0]) * t[:25] + 0.5 * GRAVITY * t[:25] ** 2
    v1 = np.array([1.0, 0.5, 4.0])
    second = first[-1] + v1 * t[1:16] + 0.5 * GRAVITY * t[1:16] ** 2  # a bounce, then fifteen steps of a new flight
    seen = np.vstack([first, second]) + rng.normal(0.0, 0.005, (40, 3))
    p, v = ball_state(seen, 0.01, noise=0.005)
    true_v = v1 + GRAVITY * 0.15
    assert np.linalg.norm(p - second[-1]) < 0.01 and np.linalg.norm(v - true_v) < 0.25
    two = (seen[-1] - seen[-2]) / 0.01
    assert np.linalg.norm(v - true_v) < np.linalg.norm(two - true_v)


def test_a_scan_from_one_place_keeps_what_faces_the_camera_and_normals_come_back_from_the_points():
    from catcher.catch.scan import degrade, estimated_normals, visible_from
    rng = np.random.default_rng(4)
    points, normals = box_cloud(rng, spacing=0.05)
    # A board above the floor hides the floor beneath it, and its underside is not seen from above.
    g = np.arange(1.0, 2.0, 0.03)
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    top = np.column_stack([a, b, np.full(len(a), 0.8)])
    points = np.vstack([points, top, top - [0.0, 0.0, 0.02]])
    normals = np.vstack([normals, np.tile([0.0, 0.0, 1.0], (len(top), 1)), np.tile([0.0, 0.0, -1.0], (len(top), 1))])
    view = np.array([1.5, 1.5, 2.5])
    seen = visible_from(points, normals, view)
    n_box = len(points) - 2 * len(top)
    under = (np.abs(points[:n_box, :2] - 1.5).max(1) < 0.3) & (points[:n_box, 2] == 0.0)
    assert seen[n_box:n_box + len(top)].mean() > 0.95 and not seen[n_box + len(top):].any() and seen[:n_box][under].mean() < 0.05
    assert seen[:n_box][~under & (points[:n_box, 2] == 0.0) & (np.abs(points[:n_box, :2] - 1.5).max(1) > 1.0)].mean() > 0.9
    got = estimated_normals(points[:n_box] + rng.normal(0.0, 0.002, (n_box, 3)), view)
    inner = (points[:n_box, 0] < 3.7) & (points[:n_box, 2] < 0.01)  # floor points away from the wall
    assert np.einsum("ij,ij->i", got, normals[:n_box])[inner].min() > 0.95
    kept = degrade(points, normals, np.zeros(len(points), bool), rng, noise=0.01, view=view, estimate=True)
    assert len(kept[0]) == seen.sum() and kept[1].shape == kept[0].shape
