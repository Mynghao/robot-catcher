import numpy as np
import pytest

from catcher.catch.arm import Arm
from catcher.catch.episode import Method, Throw, run_episode
from catcher.catch.arm import ArmSim
from catcher.catch.obstacles import CAP, CELL, ORIGIN, SHAPE, ArmShape, Field, _same, room_cells, variant_of
from catcher.mujoco_scene import Q_READY, build_model
from catcher.trajectory.rooms import Catalog, sample_room
from catcher.trajectory.scenes import SurfaceSampler


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def arm(model):
    return Arm(model)


def wall_cells(x: float) -> np.ndarray:
    ys, zs = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[2]), indexing="ij")
    return np.stack([np.full(ys.size, int((x - ORIGIN[0]) / CELL)), ys.ravel(), zs.ravel()], axis=1)


def test_field_is_the_distance_to_the_nearest_surface():
    field = Field(wall_cells(0.5))
    points = np.array([[0.3, 0.0, 0.5], [0.45, 0.2, 1.0], [0.62, -0.5, 0.3], [0.51, 0.9, 1.2], [-1.0, 0.0, 0.5], [5.0, 0.0, 0.5]])
    expected = np.minimum(np.abs(points[:, 0] - 0.51), CAP)  # the wall's cells are centred on x = 0.51
    expected[-1] = CAP  # outside the grid nothing is known to be near
    assert np.allclose(field.at(points), expected, atol=CELL)
    # A single cell: distance in every direction, not only along the axes.
    cell = np.array([[60, 70, 40]])
    centre = ORIGIN + (cell[0] + 0.5) * CELL
    offsets = np.array([[0.06, 0.08, 0.0], [0.04, -0.04, 0.04], [-0.1, 0.0, 0.1], [0.0, 0.0, 0.0]])
    assert np.allclose(Field(cell).at(centre + offsets), np.linalg.norm(offsets, axis=1), atol=1e-3)


def test_arm_shape_follows_the_arm_and_knows_the_floor(arm):
    shape = ArmShape(arm)
    q = np.stack([Q_READY, Q_READY + np.array([0.5, 0.4, 0.0, 0.3, 0.0, 0.2, 0.0])])
    centres = shape.spheres(q)
    mouth, _, origins = arm.kinematics(q, jacobian=False)
    assert np.allclose(centres[:, 0], origins[:, 1]) and np.allclose(centres[:, -1], mouth)  # shoulder to cup mouth
    assert np.linalg.norm(np.diff(centres, axis=1), axis=-1).max() < 0.05  # no gap a 13 cm link could hide in
    assert shape.clearance(Q_READY, None)[0] > 0.2
    down = Q_READY + np.array([0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0])  # folded forward, forearm into the floor
    assert shape.clearance(down, None)[0] < 0
    # A wall through where the cup waits: the ready pose touches it, and a wall well beyond does not.
    assert shape.clearance(Q_READY, Field(wall_cells(mouth[0, 0])))[0] < 0
    assert shape.clearance(Q_READY, Field(wall_cells(mouth[0, 0] + 0.3)))[0] > 0.1


def test_blocked_rooms_put_things_in_the_arms_way_and_leave_the_ready_pose_clear(arm):
    shape, catalog = ArmShape(arm), Catalog(None)
    poses = np.random.default_rng(0).uniform(0.85 * arm.lower, 0.85 * arm.upper, size=(400, 7))
    touching = {}
    for variant in ("standard", "blocked"):
        shares = []
        for n in range(6):
            scene = sample_room(np.random.default_rng([3, n]), catalog, variant)
            near = [o for o in scene.objects if o.get("near")]
            assert (len(near) >= 1) == (variant == "blocked")
            cells = room_cells(scene)
            field = Field(cells) if len(cells) else None
            assert shape.clearance(Q_READY, field)[0] > 0.05
            shares.append(float((shape.clearance(poses, field) < 0).mean()))
            if n == 0 and field is not None:  # the cells hold the room's surfaces: a scan of it lands on them
                points, _, _ = SurfaceSampler(scene).sample_spaced(np.random.default_rng(1), 0.06, 0.15)
                points = points[(np.abs(points[:, :2]) < 1.25).all(1) & (points[:, 2] > 0.05) & (points[:, 2] < 1.7)]
                assert len(points) == 0 or field.at(points).max() <= 1.5 * CELL
        touching[variant] = float(np.mean(shares))
    assert touching["blocked"] > touching["standard"] + 0.05


def test_variant_of_reads_the_plan():
    meta = {"plan": [{"variant": "standard", "scenes": 10}, {"variant": "blocked", "scenes": 5}]}
    assert variant_of(meta, 0) == "standard" and variant_of(meta, 9) == "standard" and variant_of(meta, 12) == "blocked"
    with pytest.raises(ValueError):
        variant_of(meta, 15)


def test_an_episode_reports_the_arm_touching_the_room(model, arm):
    """A ball dropped in front of the robot; with a wall where the cup must go, the catch is a touch."""
    dt, steps = 0.01, 120
    t = np.arange(steps) * dt
    truth = np.stack([np.full(steps, 0.55), np.full(steps, 0.25), 2.6 - 0.5 * 9.81 * t**2], axis=1)
    end = int(np.argmax(truth[:, 2] < 0.3))
    throw = Throw(truth=truth, length=steps, end_step=end, window_step=np.arange(9, end - 5, 5), key=("made", 0, 0))
    sim, shape, method = ArmSim(model), ArmShape(arm), Method("oracle", "truth")
    free = run_episode(throw, method, sim, arm, shape=shape)
    assert free["caught"] and np.isnan(free["touch_time"]) and free["clearance"] > 0.05
    walled = run_episode(throw, method, sim, arm, shape=shape, field=Field(wall_cells(0.55)))
    assert walled["caught"] and walled["touch_time"] < walled["catch_time"] and walled["clearance"] < 0


def test_descriptions_match_but_for_the_last_digits():
    room = {"width": 4.2, "objects": [{"kind": "chair", "yaw": 1.8550998807281918, "half": [0.3, 0.25]}], "materials": [["oak", 0.61, 0.4]]}
    again = {"width": 4.2, "objects": [{"kind": "chair", "yaw": 1.8550998807281913, "half": [0.3, 0.25]}], "materials": [["oak", 0.61, 0.4]]}
    assert _same(room, again)
    for change in ({"width": 4.21}, {"objects": [{"kind": "stool", "yaw": 1.8550998807281918, "half": [0.3, 0.25]}]}, {"objects": []}, {"materials": [["oak", 0.62, 0.4]]}):
        assert not _same(room, {**again, **change})
