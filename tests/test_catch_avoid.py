import numpy as np
import pytest

from catcher.catch.arm import Arm, JointTracker
from catcher.catch.avoid import GAP, Around, Roadmap, Space, rrt_connect
from catcher.catch.obstacles import CELL, ORIGIN, SHAPE, ArmShape, Field
from catcher.catch.planner import PlanConfig, hedge
from catcher.mujoco_scene import Q_READY, build_model


@pytest.fixture(scope="module")
def arm():
    return Arm(build_model())


def post_cells(x: float, y: float, radius: float = 0.06, top: float = 1.1) -> np.ndarray:
    """A round post standing on the floor."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), axis=-1).reshape(-1, 3)
    centre = ORIGIN + (index + 0.5) * CELL
    return index[(np.hypot(centre[:, 0] - x, centre[:, 1] - y) < radius) & (centre[:, 2] < top)]


@pytest.fixture(scope="module")
def beside_a_post(arm):
    """The arm with a post beside it, a pose on either side of the post, and the room's roadmap."""
    space = Space(arm, ArmShape(arm), Field(post_cells(0.0, 0.6)))
    turned = lambda angle: Q_READY + np.array([angle, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # noqa: E731
    return space, turned(0.9), turned(2.2), Roadmap(space, np.random.default_rng(0), size=500)


def test_moves_through_things_are_not_clear(beside_a_post):
    space, before, after, _ = beside_a_post
    assert space.clear(np.stack([Q_READY, before, after])).all()
    assert space.moves_clear(Q_READY, before)[0] and not space.moves_clear(before, after)[0]  # the cup would sweep through the post
    assert not space.clear((Q_READY + np.array([np.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))[None])[0]  # the forearm in the post
    assert list(space.moves_clear(np.stack([Q_READY, before]), np.stack([before, after]))) == [True, False]


def test_rrt_connect_finds_a_way_round(beside_a_post):
    space, before, after, _ = beside_a_post
    path = rrt_connect(space, before, after, np.random.default_rng(1), tries=400)
    assert path is not None and len(path) >= 3
    assert np.allclose(path[0], before) and np.allclose(path[-1], after)
    assert all(space.moves_clear(a, b)[0] for a, b in zip(path[:-1], path[1:]))
    straight = rrt_connect(space, Q_READY, before, np.random.default_rng(1))
    assert straight is not None and len(straight) == 2  # nothing in the way: one move


def test_roadmap_times_are_ways_of_clear_moves(beside_a_post):
    space, before, after, road = beside_a_post
    assert np.allclose(road.nodes[0], Q_READY) and space.clear(road.nodes).all()
    assert road.joined > 0.8 * len(road.nodes)
    reachable = np.flatnonzero(np.isfinite(road.time[0]))
    for goal in reachable[[len(reachable) // 3, -1]]:
        way = road.path(0, int(goal))
        legs = [(a, b) for a, b in zip(way[:-1], way[1:])]
        assert way[0] == 0 and way[-1] == goal and all(space.moves_clear(road.nodes[a], road.nodes[b])[0] for a, b in legs)
        assert np.isclose(sum(road.legs[a, b] for a, b in legs), road.time[0, goal], atol=1e-4)
    assert np.allclose(road.time, road.time.T)
    # From one side of the post to the other there is a way, and it takes longer than the blocked straight move would.
    start, start_cost = road.entries(before)
    end, end_cost = road.entries(after)
    through = (start_cost[0][:, None] + road.time[start[0]][:, end[0]] + end_cost[0][None]).min()
    assert np.isfinite(through) and through > space.travel(before, after)


def test_planners_differ_only_where_something_is_in_the_way(arm, beside_a_post):
    space, before, after, road = beside_a_post
    around = Around(space)
    around._road = road
    cfg, zero = PlanConfig(), np.zeros(7)
    # A catch on the far side of the post, with time enough to go round.
    configs, left, future = after[None], np.array([4.0]), np.array([0])
    blocked = around.plan("filter", before, zero, configs, left, future, cfg, None, 1)
    assert blocked.alive == 0 and np.allclose(blocked.target, before)  # no straight way: it stays
    for mode in ("roadmap", "rrt"):
        around.reset()
        plan = around.plan(mode, before, zero, configs, left, future, cfg, None, 1)
        assert plan.alive == 1 and np.allclose(plan.goal, after)
        assert not np.allclose(plan.target, before) and space.moves_clear(before, plan.target)[0]
    # With too little time to go round, nobody counts it as in reach.
    assert around.plan("roadmap", before, zero, configs, np.array([0.9]), future, cfg, None, 1).alive == 0
    # In the open all of them are the planner as it was.
    open_space = Around(Space(arm, space.shape, None))
    rng = np.random.default_rng(2)
    configs = Q_READY + rng.uniform(-0.4, 0.4, size=(12, 7))
    left, future = rng.uniform(0.6, 1.2, 12), np.repeat(np.arange(4), 3)
    expected = hedge(arm, Q_READY, configs, left, future, PlanConfig(rounds=1), None, zero, total=4, ready=Q_READY)
    for mode in ("filter", "roadmap", "rrt"):
        plan = open_space.plan(mode, Q_READY, zero, configs, left, future, cfg, None, 4)
        assert np.allclose(plan.target, expected.target) and (plan.alive, plan.kept) == (expected.alive, expected.kept)


def test_tracker_moves_straight_and_brakes_before_what_is_not_safe(arm):
    target = Q_READY + np.array([1.2, 0.3, -0.6, 0.2, 0.0, 0.4, 0.0])
    tracker, dt, worst = JointTracker(arm, Q_READY), 1e-3, 0.0
    for _ in range(2500):
        q, v, _ = tracker.step(target, dt, straight=True)
        assert (np.abs(v) <= arm.speed + 1e-9).all()
        along = (q - Q_READY) @ (target - Q_READY) / ((target - Q_READY) @ (target - Q_READY))
        worst = max(worst, float(np.abs(q - Q_READY - along * (target - Q_READY)).max()))
    assert np.allclose(q, target, atol=1e-3) and worst < 0.03  # rad off the straight line, while speeding up
    # A limit on the first joint that the target is beyond: the arm stops short of it and never crosses.
    limit = Q_READY[0] + 0.5
    tracker = JointTracker(arm, Q_READY)
    for _ in range(2500):
        q, v, _ = tracker.step(target, dt, straight=True, safe=lambda poses: bool((poses[:, 0] < limit).all()))
        assert q[0] < limit
    assert tracker.braked > 0 and np.abs(v).max() < 1e-3 and q[0] > limit - 0.05


def test_mpc_brings_the_arm_round_what_a_straight_move_would_hit(arm, beside_a_post):
    from catcher.catch.mpc import Mpc

    space, before, after, _ = beside_a_post
    mpc, tracker, plan, least = Mpc(arm, space.shape, space.field), JointTracker(arm, before), None, np.inf
    for tick in range(60):  # three seconds, a plan every 50 ms
        plan, _ = mpc.solve(tracker.q, tracker.v, after, max(2.0 - 0.05 * tick, 0.0), plan)
        for _ in range(50):
            tracker.drive(plan[0], 1e-3, safe=space.safe)
            least = min(least, float(space.gap(tracker.q)[0]))
    assert np.abs(tracker.q - after).max() < 0.05 and least > 0.0
    # The planner hands over to it only when the straight move is blocked.
    around, cfg, zero = Around(space), PlanConfig(), np.zeros(7)
    blocked = around.plan("mpc", before, zero, after[None], np.array([3.0]), np.array([0]), cfg, None, 1)
    assert blocked.alive == 1 and blocked.velocity is not None and np.allclose(blocked.goal, after)
    clear = around.plan("mpc", Q_READY, zero, before[None], np.array([3.0]), np.array([0]), cfg, None, 1)
    assert clear.velocity is None and np.allclose(clear.target, before)


def test_drive_follows_a_velocity_within_the_limits(arm):
    tracker, dt = JointTracker(arm, Q_READY), 1e-3
    wanted = np.array([5.0, -0.5, 0.2, 0.0, 0.0, 0.0, 0.0])  # the first is more than the joint can do
    before = np.zeros(7)
    for _ in range(600):
        q, v, _ = tracker.drive(wanted, dt)
        assert (np.abs(v) <= arm.speed + 1e-9).all() and (np.abs(v - before) <= arm.acceleration * dt + 1e-9).all()
        before = v.copy()
    assert np.allclose(v[1:3], wanted[1:3], atol=1e-6) and np.isclose(v[0], arm.speed[0])
    for _ in range(4000):  # on and on: it stops at the joint limits and not beyond
        q, v, _ = tracker.drive(wanted, dt)
    assert (q <= arm.upper + 1e-9).all() and (q >= arm.lower - 1e-9).all()
