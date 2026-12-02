import mujoco
import numpy as np
import pytest

from catcher.catch.arm import CATCH_RADIUS, Arm, ArmSim, JointTracker
from catcher.mujoco_scene import CUP_DEPTH, Q_READY, build_model


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def arm(model):
    return Arm(model)


def random_configs(arm, n, seed=0, inside=0.9):
    rng = np.random.default_rng(seed)
    return rng.uniform(inside * arm.lower, inside * arm.upper, size=(n, 7))


def test_kinematics_match_mujoco(model, arm):
    data = mujoco.MjData(model)
    site = model.site("cup_center").id
    q = random_configs(arm, 20)
    mouth, axis, origins, jac_pos, jac_rot = arm.kinematics(q)
    for i in range(len(q)):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)
        z = data.site_xmat[site].reshape(3, 3)[:, 2]
        assert np.allclose(axis[i], z, atol=1e-9)
        assert np.allclose(mouth[i], data.site_xpos[site] + z * CUP_DEPTH / 2, atol=1e-9)
        assert np.allclose(origins[i], data.xpos[model.jnt_bodyid[:7]], atol=1e-9)
        jacp, jacr = np.zeros((3, 7)), np.zeros((3, 7))
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        assert np.allclose(jac_rot[i], jacr, atol=1e-9)
        assert np.allclose(jac_pos[i], jacp + CUP_DEPTH / 2 * np.cross(jacr.T, z).T, atol=1e-9)


def test_position_jacobian_is_the_derivative(arm):
    q = random_configs(arm, 4, seed=1)
    _, _, _, jac_pos, _ = arm.kinematics(q)
    step = 1e-6
    for j in range(7):
        moved = q.copy()
        moved[:, j] += step
        numeric = (arm.kinematics(moved, jacobian=False)[0] - arm.kinematics(q, jacobian=False)[0]) / step
        assert np.allclose(jac_pos[:, :, j], numeric, atol=1e-5)


def test_ik_reaches_poses_the_arm_can_take(arm):
    goal = random_configs(arm, 64, seed=2, inside=0.7)
    position, axis, _ = arm.kinematics(goal, jacobian=False)
    seed = goal + np.random.default_rng(3).normal(0.0, 0.25, goal.shape)
    q, ok = arm.solve_ik(position, axis, seed, cone_deg=5.0)
    assert ok.mean() > 0.9
    reached, facing, _ = arm.kinematics(q, jacobian=False)
    assert np.linalg.norm(reached - position, axis=1)[ok].max() < 0.01
    assert np.degrees(np.arccos(np.clip(np.sum(facing * axis, axis=1), -1, 1)))[ok].max() < 10.0
    assert (q >= arm.lower - 1e-12).all() and (q <= arm.upper + 1e-12).all()
    # A point two metres away is out of reach, whatever the seed.
    _, far = arm.solve_ik(np.array([[2.0, 0.0, 0.5]]), np.array([[1.0, 0.0, 0.0]]), Q_READY)
    assert not far[0]


def test_reach_undoes_move_time(arm):
    seconds = np.array([0.0, 0.05, 0.2, 0.31, 0.6, 1.5])
    assert np.allclose(arm.move_time(arm.reach(seconds)), np.broadcast_to(seconds[:, None], (6, 7)), atol=1e-9)
    assert np.all(arm.reach(np.array([-1.0])) == 0)
    assert np.all(np.diff(arm.reach(seconds), axis=0) > 0)


def test_tracker_keeps_the_limits_and_arrives_when_move_time_says(arm):
    target = Q_READY + np.array([1.2, -0.4, 0.8, 0.5, -1.0, 0.6, 0.02])
    tracker = JointTracker(arm, Q_READY)
    dt, arrived = 1e-3, np.full(7, np.nan)
    before = np.zeros(7)
    for n in range(3000):
        q, v, a = tracker.step(target, dt)
        assert (np.abs(v) <= arm.speed + 1e-9).all()
        assert (np.abs(v - before) <= arm.acceleration * dt + 1e-9).all()
        before = v.copy()
        done = (np.abs(q - target) < 1e-4) & np.isnan(arrived)
        arrived[done] = (n + 1) * dt
    assert np.allclose(q, target, atol=1e-4) and np.abs(v).max() < 1e-2
    assert np.allclose(arrived, arm.move_time(target - Q_READY), atol=0.03)


def test_simulated_arm_follows_the_reference(model, arm):
    sim = ArmSim(model)
    target = Q_READY + np.array([1.0, -0.5, 0.7, 0.6, -0.9, 0.7, 0.5])
    tracker = JointTracker(arm, Q_READY)
    for _ in range(1500):
        sim.step(*tracker.step(target, sim.dt))
    assert np.allclose(sim.q, target, atol=2e-3)
    assert sim.worst_tracking < 0.02  # rad: the torque limits allow what the reference asks
    assert sim.saturated / sim.steps < 0.05


def ball_through(sim, start, velocity, seconds=0.2):
    """Fly a ball in a straight line past the resting arm; the crossings seen."""
    seen = []
    for n in range(int(seconds / sim.dt)):
        crossing = sim.watch(n * sim.dt, start + velocity * n * sim.dt)
        if crossing is not None:
            seen.append(crossing)
    return seen


def test_a_ball_into_the_mouth_is_caught_and_others_are_not(model):
    sim = ArmSim(model)
    mouth, axis = sim.cup()
    side = np.cross(axis, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    speed = 4.0
    # Straight down the axis.
    seen = ball_through(sim, mouth + 0.4 * axis, -speed * axis)
    assert len(seen) == 1 and seen[0].caught and seen[0].offset < 1e-6 and seen[0].angle_deg < 1e-3
    assert abs(seen[0].time - 0.1) < 2e-3
    # Just inside the rim, and just outside.
    sim.reset(Q_READY)
    assert ball_through(sim, mouth + 0.4 * axis + (CATCH_RADIUS - 0.005) * side, -speed * axis)[0].caught
    sim.reset(Q_READY)
    miss = ball_through(sim, mouth + 0.4 * axis + (CATCH_RADIUS + 0.005) * side, -speed * axis)[0]
    assert not miss.caught and abs(miss.offset - CATCH_RADIUS - 0.005) < 1e-6
    # Through the middle of the mouth, but at 45 degrees to the axis.
    sim.reset(Q_READY)
    slanted = -(axis + side) / np.sqrt(2)
    glancing = ball_through(sim, mouth - 0.4 * slanted, speed * slanted)[0]
    assert not glancing.caught and abs(glancing.angle_deg - 45.0) < 0.1 and glancing.offset < 1e-6
    # Out through the mouth from behind is not a catch, and far from the cup is nothing at all.
    sim.reset(Q_READY)
    assert ball_through(sim, mouth - 0.4 * axis, speed * axis) == []
    sim.reset(Q_READY)
    assert ball_through(sim, mouth + 0.4 * axis + 0.5 * side, -speed * axis) == []


def test_ball_against_a_link_is_noticed(model):
    sim = ArmSim(model)
    elbow = sim.data.xpos[model.jnt_bodyid[3]]
    assert sim.ball_hits_links(elbow + np.array([0.0, 0.05, 0.0]))
    assert not sim.ball_hits_links(elbow + np.array([0.0, 0.4, 0.0]))
    mouth, axis = sim.cup()
    assert not sim.ball_hits_links(mouth)  # in the cup's mouth it touches no link


def test_time_to_is_how_long_the_tracker_takes_from_a_moving_start(arm):
    rng = np.random.default_rng(5)
    assert np.allclose(arm.time_to(Q_READY, np.zeros(7), Q_READY + 0.4), arm.move_time(np.full(7, 0.4)))
    dt = 1e-3
    for _ in range(6):
        start = Q_READY + rng.uniform(-0.2, 0.2, 7)
        velocity = rng.uniform(-1.0, 1.0, 7) * arm.speed  # toward the target, away from it, or too fast to stop short
        target = start + rng.uniform(-0.6, 0.6, 7)
        tracker = JointTracker(arm, start)
        tracker.v = velocity.copy()
        arrived = np.full(7, np.nan)
        for n in range(4000):
            q, v, _ = tracker.step(target, dt)
            done = (np.abs(q - target) < 2e-4) & (np.abs(v) < 2e-2) & np.isnan(arrived)
            arrived[done] = (n + 1) * dt
        assert np.allclose(arrived, arm.time_to(start, velocity, target), atol=0.04), (arrived, arm.time_to(start, velocity, target))
