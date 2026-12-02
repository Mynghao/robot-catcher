import numpy as np
import pytest

from catcher.catch.arm import Arm, ArmSim
from catcher.catch.episode import MAIN, TUNING, Method, Throw, methods, run_episode
from catcher.catch.planner import CommitPlanner, PlanConfig, allowed, catch_options, hedge, path_velocity, shared_point
from catcher.mujoco_scene import Q_READY, build_model
from catcher.throws import SHOULDER

GRAVITY = np.array([0.0, 0.0, -9.81])
CFG = PlanConfig()


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def arm(model):
    return Arm(model)


def lob(target, flight=1.0, origin=(3.0, 0.5, 1.2), seconds=2.0, dt=0.01):
    """A ball thrown from `origin` that is at `target` after `flight` seconds: positions (T, 3)."""
    origin, target = np.asarray(origin, float), np.asarray(target, float)
    v0 = (target - origin - 0.5 * GRAVITY * flight**2) / flight
    t = dt * np.arange(round(seconds / dt))[:, None]
    return origin + v0 * t + 0.5 * GRAVITY * t**2


def test_path_velocity_is_exact_for_a_parabola():
    path = lob([0.5, 0.0, 0.8])
    times = 0.01 * np.arange(len(path))
    v0 = (path[1] - path[0]) / 0.01 - 0.5 * GRAVITY * 0.01
    assert np.allclose(path_velocity(times, path)[2:-2], (v0 + GRAVITY * times[:, None])[2:-2], atol=1e-9)


def test_allowed_wants_a_falling_ball_within_reach_coming_in():
    point = SHOULDER + [0.6, 0.0, 0.3]
    inward, down = np.array([-3.0, 0.0, 0.0]), np.array([0.0, 0.0, -2.0])
    assert allowed(point, inward + down, CFG)
    assert not allowed(point, inward - down, CFG)  # rising
    assert not allowed(point, -inward + down, CFG)  # going away
    assert not allowed(SHOULDER + [1.5, 0.0, 0.3], inward + down, CFG)  # too far
    assert not allowed(np.array([0.6, 0.0, 0.1]), inward + down, CFG)  # too low
    assert not allowed(point, 0.05 * (inward + down), CFG)  # hardly moving


def test_catch_options_lie_on_the_path_and_face_the_ball(arm):
    path = lob([0.55, 0.1, 0.75])
    times = 0.01 * np.arange(len(path))
    mouth = arm.kinematics(Q_READY, jacobian=False)[0]
    options = catch_options(times, np.stack([path, path + [0.0, 0.3, 0.0]]), 0.2, mouth, CFG)
    assert set(options.future) == {0, 1} and 2 <= (options.future == 0).sum() <= CFG.options
    assert (options.time > 0.2).all()
    velocity = path_velocity(times, path)
    for when, position, axis in zip(options.time[options.future == 0], options.position[options.future == 0],
                                    options.axis[options.future == 0]):
        k = int(round(when / 0.01))
        assert np.allclose(position, path[k]) and np.allclose(axis, -velocity[k] / np.linalg.norm(velocity[k]))
        assert allowed(position, velocity[k], CFG)
    # Nothing is offered once the ball has gone by, or from a path that never comes near.
    assert len(catch_options(times, path[None], 1.9, mouth, CFG)) == 0
    assert len(catch_options(times, path[None] + [0.0, 3.0, 0.0], 0.2, mouth, CFG)) == 0


def test_shared_point(arm):
    q = Q_READY
    # One configuration: go there.
    target, keep = shared_point(arm, q[None], np.array([0.5]))
    assert np.allclose(target, q) and keep.all()
    # Two that can both still be made: a point inside both boxes, between them.
    a, b = q + 0.2, q - 0.2
    target, keep = shared_point(arm, np.stack([a, b]), np.array([1.0, 1.0]))
    assert keep.all() and np.allclose(target, q)
    assert (np.abs(target - a) <= arm.reach(np.array([1.0]))[0]).all()
    # With unequal time the point leans to the one that is due sooner.
    target, keep = shared_point(arm, np.stack([a, b]), np.array([0.25, 3.0]))
    assert keep.all() and (np.abs(target - a) <= arm.reach(np.array([0.25]))[0] + 1e-12).all() and (target > q).all()
    # Too far apart for the time: one is given up, and the target is the other.
    target, keep = shared_point(arm, np.stack([a, b]), np.array([0.2, 0.2]))
    assert keep.sum() == 1 and (np.allclose(target, a) or np.allclose(target, b))


def test_shared_point_gives_up_the_odd_one_out(arm):
    rng = np.random.default_rng(0)
    crowd = Q_READY + rng.normal(0.0, 0.01, size=(7, 7))
    stray = Q_READY + 1.0
    configs = np.vstack([crowd[:3], stray, crowd[3:]])
    # With time for everything, all are served, from a point as near the crowd as the stray allows.
    target, keep = shared_point(arm, configs, np.full(8, 2.0))
    assert keep.all() and np.abs(target - np.median(configs, axis=0)).max() < 1e-9
    target, keep = shared_point(arm, configs, np.full(8, 0.9))
    assert keep.all() and (np.abs(target - stray) <= arm.reach(np.array([0.9]))[0] + 1e-12).all()
    assert np.abs(target - Q_READY).max() < np.abs(target - stray).max()
    # With too little, the stray is dropped and the crowd kept.
    target, keep = shared_point(arm, configs, np.full(8, 0.3))
    assert not keep[3] and keep.sum() == 7 and np.abs(target - Q_READY).max() < 0.03


def test_hedge_with_one_future_goes_where_it_says(arm):
    q = Q_READY
    configs = np.stack([q + 0.3, q + 0.1])
    plan = hedge(arm, q, configs, np.array([0.6, 1.0]), np.array([0, 0]), CFG)
    assert plan.futures == plan.alive == plan.kept == 1
    assert any(np.allclose(plan.target, c) for c in configs)
    # The same future many times over changes nothing.
    many = hedge(arm, q, np.tile(configs, (5, 1)), np.tile([0.6, 1.0], 5), np.repeat(np.arange(5), 2), CFG)
    assert np.allclose(many.target, plan.target) and many.kept == 5
    # Nothing in reach: no target.
    assert hedge(arm, q, configs + 2.0, np.array([0.3, 0.3]), np.array([0, 0]), CFG).target is None
    assert hedge(arm, q, np.zeros((0, 7)), np.zeros(0), np.zeros(0, int), CFG).target is None


def test_hedge_stays_where_both_futures_can_still_be_caught(arm):
    q = Q_READY
    left_catch, right_catch = q + 0.3, q - 0.3
    plan = hedge(arm, q, np.stack([left_catch, right_catch]), np.array([0.5, 0.5]), np.array([0, 1]), CFG)
    assert plan.alive == plan.kept == 2
    room = arm.reach(np.array([0.5 - CFG.margin]))[0]
    assert (np.abs(plan.target - left_catch) <= room + 1e-12).all() and (np.abs(plan.target - right_catch) <= room + 1e-12).all()
    # Three futures against one: nearest the three, while the one stays in reach.
    plan = hedge(arm, q, np.stack([left_catch, left_catch, left_catch, right_catch]), np.full(4, 0.7), np.arange(4), CFG)
    assert plan.kept == 4 and np.abs(plan.target - left_catch).max() < np.abs(plan.target - right_catch).max()


def test_commit_planner_takes_the_earliest_and_keeps_its_time(arm):
    path = lob([0.55, 0.1, 0.75])
    times = 0.01 * np.arange(len(path))
    mouth, axis, _ = arm.kinematics(Q_READY, jacobian=False)
    planner = CommitPlanner()
    point, facing = planner.plan(0.1, times[12:], path[12:], mouth, axis)
    first = planner.catch_time
    assert np.allclose(point, path[int(round(first / 0.01))])
    # A later, slightly different prediction keeps the time and moves the point with the path.
    moved = path + [0.0, 0.02, 0.0]
    point, _ = planner.plan(0.3, times[32:], moved[32:], mouth, axis)
    assert planner.catch_time == first and np.allclose(point, moved[int(round(first / 0.01))])
    # Nothing to catch: no plan.
    assert CommitPlanner().plan(0.1, times[12:], path[12:] + [0.0, 3.0, 0.0], mouth, axis) is None


def throw_from(truth, predicted, end=None, samples=None, key=(0,)):
    """A Throw whose predictions at each update are given by predicted(step) -> (P, 3) path function."""
    steps = np.arange(9, (end or len(truth) - 1) - 5, 5)
    ahead = lambda step: np.minimum(step + 2 * np.arange(1, 101), len(truth) - 1)  # noqa: E731
    mean = np.stack([predicted(step)[ahead(step)] for step in steps])
    extra = {} if samples is None else {"shift": np.stack([np.stack([path[ahead(step)] for path in samples(step)]) for step in steps])}
    return Throw(truth=truth, length=len(truth), end_step=end or len(truth) - 1, window_step=steps, mean=mean,
                 std=np.zeros_like(mean), samples=extra, key=key)


def test_the_arm_catches_a_lob_it_is_told_the_truth_about(model, arm):
    sim = ArmSim(model)
    truth = lob([0.5, 0.15, 0.8], flight=1.1, seconds=1.6)
    throw = throw_from(truth, lambda step: truth, end=140)
    for name in ("oracle", "oracle_commit", "mean", "mean_commit", "ballistic"):
        result = run_episode(throw, methods()[name], sim, arm)
        assert result["caught"] and not result["blocked"], name
        assert result["offset"] < 0.03 and result["angle"] < 25.0, (name, result["offset"], result["angle"])
    # A tube with no spread is the mean.
    assert run_episode(throw, methods()["tube"], sim, arm)["caught"]
    # Told of a path half a metre to the side, the arm is not there.
    wrong = throw_from(truth, lambda step: truth + [0.0, 0.5, 0.0], end=140)
    missed = run_episode(wrong, methods()["mean"], sim, arm)
    assert not missed["caught"] and missed["closest"] > 0.2


def test_hedging_catches_a_ball_that_may_go_either_way(model, arm):
    """Until late the ball may pass on either side. The mean says one side, and is wrong; the
    futures say both. Only an arm that waited between them gets to the true side in time."""
    sim = ArmSim(model)
    truth = lob([0.55, 0.22, 0.8], flight=1.1, seconds=1.6)
    other = lob([0.55, -0.22, 0.8], flight=1.1, seconds=1.6)
    known = 70  # the step after which every prediction is right: 0.4 s before the ball arrives

    def mean(step):
        return truth if step >= known else other

    def futures(step):
        return [truth] * 8 if step >= known else [truth, other] * 4

    throw = throw_from(truth, mean, end=140, samples=futures)
    hedged = run_episode(throw, Method("shift", "shift", futures=8), sim, arm)
    single = run_episode(throw, Method("mean", "mean"), sim, arm)
    commit = run_episode(throw, Method("mean_commit", "mean", "commit"), sim, arm)
    assert hedged["caught"], hedged
    assert not single["caught"] and not commit["caught"]
    assert hedged["kept"] > 4  # it kept both sides in reach for a good while
    # Told the truth from the start, the same arm catches it either way.
    assert run_episode(throw, Method("oracle", "truth"), sim, arm)["caught"]


def test_late_predictions_are_used_late(model, arm):
    sim = ArmSim(model)
    truth = lob([0.5, 0.15, 0.8], flight=1.1, seconds=1.6)
    throw = throw_from(truth, lambda step: truth, end=140)
    prompt = run_episode(throw, Method("mean", "mean"), sim, arm)
    late = run_episode(throw, Method("mean_late", "mean", latency=0.3), sim, arm)
    assert abs((late["first_target_time"] - prompt["first_target_time"]) - 0.3) < 1e-6
    assert late["plans"] < prompt["plans"]


def test_method_list():
    every = methods()
    assert set(MAIN) <= set(every)
    assert every["mean_commit"].planner == "commit" and every["shift"].futures == 32 and every["shift_k8"].futures == 8
    assert every["tube_margin0"].margin == 0.0 and every["mean_commit_late100"].latency == 0.1 and "shift_late300" in every
    assert every["tube_ready_tol30"].abstain == "ready" and every["tube_ready_tol30"].late == 0.03 and set(TUNING) <= set(every)
    assert len({(m.source, m.planner, m.futures, m.margin, m.latency, m.late, m.abstain, m.avoid) for m in every.values()}) == len(every)


def test_futures_with_no_catch_hold_the_arm_back(arm):
    configs = Q_READY + np.array([[0.6, 0.2, 0.0, 0.3, 0.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.5, 0.0, 0.0, 0.0]])
    median = configs.mean(0)
    plenty, little = np.full(2, 5.0), np.full(2, 0.3)
    # Two futures of eight offer a catch, with time to spare: a quarter of the way from the ready pose.
    target, keep = shared_point(arm, configs, plenty, anchor=Q_READY, total=8)
    assert keep.all() and np.allclose(target, Q_READY + 0.25 * (median - Q_READY))
    # All of them offer it: straight to the median, as without an anchor.
    assert np.allclose(shared_point(arm, configs, plenty, anchor=Q_READY, total=2)[0], shared_point(arm, configs, plenty)[0])
    # Short of time, the boxes decide: the target is within reach of both catches whatever the others say.
    target, keep = shared_point(arm, configs, little, anchor=Q_READY, total=8)
    assert keep.all() and (np.abs(target - configs) <= arm.reach(little) + 1e-9).all()
    assert not np.allclose(target, Q_READY + 0.25 * (median - Q_READY))


def test_a_catch_a_moment_late_is_still_gone_for(arm):
    config = (Q_READY + np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))[None]
    needed = float(arm.time_to(Q_READY, np.zeros(7), config).max())
    left, future = np.array([needed - 0.04]), np.array([0])
    assert hedge(arm, Q_READY, config, left, future, PlanConfig()).target is None
    plan = hedge(arm, Q_READY, config, left, future, PlanConfig(late=0.06))
    assert plan.target is not None and np.allclose(plan.target, config[0], atol=0.2) and plan.alive == 1


def test_the_wrong_source_is_the_tube_with_another_throws_spread():
    truth = lob([0.5, 0.15, 0.8], flight=1.1, seconds=1.6)
    throw = throw_from(truth, lambda step: truth, end=140)
    throw.std = np.full_like(throw.mean, 0.01)
    throw.other_std = np.full_like(throw.mean[:3], 0.2)  # fewer updates than this throw has: its last is used after
    z = np.random.default_rng(0).normal(size=(8, 3))
    right, wrong = throw.paths("tube", 5, 8, z), throw.paths("wrong", 5, 8, z)
    centre = throw.paths("mean", 5, 1)[0]
    assert right.shape == wrong.shape and np.allclose(right.mean(0), centre, atol=0.02)
    assert np.allclose(wrong - centre, 20.0 * (right - centre))  # the same draws, spread 20 times as far
    every = methods()
    assert every["wrong_roadmap"].source == "wrong" and every["wrong_roadmap"].futures == every["tube_roadmap"].futures
    assert every["tube_rrt"].avoid == "rrt" and every["wrong"].avoid == "ignore"
