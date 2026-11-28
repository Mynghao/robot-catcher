import numpy as np

import scene
from catcher import pillar
from catcher.ball_sim import simulate
from catcher.room import box_room
from catcher.trajectory.generate_main_rooms import sample_catchable, sample_setup


def test_matches_scene():
    np.testing.assert_allclose(pillar.PILLAR_XY, scene.PILLAR_XY)
    assert (pillar.PILLAR_RADIUS, pillar.PILLAR_HEIGHT, pillar.BALL_RADIUS) == (
        scene.PILLAR_RADIUS, scene.PILLAR_HEIGHT, scene.BALL_RADIUS)


def test_ball_never_enters_pillar():
    room, rng = pillar.add_pillar(box_room()), np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        p0 = np.array([3.0, rng.uniform(-1, 1), 1.2])
        target = np.array([*pillar.PILLAR_XY + rng.uniform(-0.1, 0.1, 2), 1.0])
        v0 = (target - p0 - 0.5 * np.array([0, 0, -9.81]) * 0.25) / 0.5
        traj = simulate(room, p0, v0, t_end=1.5)
        pos, _ = traj.sample(np.arange(0, 1.5, 0.005))
        hits += any(room.panels[b.panel_index].name.startswith("pillar") for b in traj.bounces)
        d = np.linalg.norm(pos[:, :2] - pillar.PILLAR_XY, axis=1)
        assert not ((d < 0.092) & (pos[:, 2] < 2.0)).any()
    assert hits > 100


def test_require_board():
    rng, found = np.random.default_rng(0), 0
    for _ in range(15):
        room, xy = sample_setup(2, rng)
        th = sample_catchable(room, xy, 2, rng, require_board=True)
        if th is not None:
            found += 1
            assert th.bounces_before_catch == 1
    assert found


def test_object_patches():
    from catcher.trajectory.config import TrajectoryConfig
    from catcher.trajectory.generate_main_rooms import wall_inputs
    from catcher.trajectory.generate_data import distance_to_surfaces
    from catcher.room import Room
    rng = np.random.default_rng(0)
    room, _ = sample_setup(4, rng)
    cfg = TrajectoryConfig(n_patches=128, use_normals=True, object_fraction=0.5)
    patches, centers = wall_inputs(room, cfg, rng)
    assert patches.shape == (128, 32, 6) and centers.shape == (128, 3)
    objects = Room([p for p in room.panels if p.name.startswith(("board", "pillar"))])
    d = distance_to_surfaces(objects, centers.numpy() * cfg.length_scale)
    assert (d[:64] < 1e-3).all()
    points = (patches[:64, :, :3] + centers[:64, None]).numpy() * cfg.length_scale
    assert (distance_to_surfaces(objects, points) < 1e-3).all()
