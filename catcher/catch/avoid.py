"""Planning around what stands in the arm's way.

Three ways, all on planner.hedge's reasoning (keep as many predicted futures catchable as can be)
and all moving the arm in straight lines in joint space that have been checked against the room,
with JointTracker braking if a step would still bring it too near something:

- "filter": the planner as it was, with every catch pose that is in something left out, and
  every catch that the arm could only reach by a straight move through something.
- "roadmap": a roadmap of the room, made once (a PRM): a thousand or so poses clear of
  everything, joined where the straight move between two of them is clear, with the quickest time
  between every pair worked out beforehand. A catch that cannot be reached straight is reached
  along the roadmap, and how long that takes is a look-up; the pose the arm heads for may be a
  catch pose or any pose of the roadmap, whichever keeps the most futures catchable.
- "rrt": as "filter", but a catch that a straight move cannot reach is given a path by
  RRT-Connect, found when it is needed and kept while it still serves.

- "mpc": as "filter" in which catch it goes for, except that a catch counts as in reach whether
  or not the straight move to it is clear. When it is not, model predictive control (mpc.py)
  chooses the joint velocities that bring the arm there round whatever is in the way.

Times along a roadmap or an RRT path are the legs' times at full joint speed, with an allowance
for each turn; a straight move is timed as before (Arm.time_to).
"""

from __future__ import annotations

import time

import numpy as np

from catcher.mujoco_scene import Q_READY
from catcher.throws import SHOULDER

from .arm import Arm
from .obstacles import ArmShape, Field
from .planner import Plan, PlanConfig, _best_per_future, shared_point

GAP = 0.02  # m: the clearance a planned pose or move keeps
BRAKE_GAP = 0.01  # m: nearer than this (now, or where it could stop) and the arm brakes
CHECK = 0.03  # s of travel between the poses checked along a move: 2.5 degrees of the fastest joint
TURN = 0.08  # s allowed for each leg of a path that is not one straight move
MODES = ("ignore", "filter", "roadmap", "rrt", "mpc")


class Space:
    """The arm in one room: which poses and straight moves are clear of it."""

    def __init__(self, arm: Arm, shape: ArmShape, field: Field | None):
        self.arm, self.shape, self.field = arm, shape, field

    def gap(self, q: np.ndarray) -> np.ndarray:
        return self.shape.clearance(q, self.field)

    def clear(self, q: np.ndarray, gap: float = GAP) -> np.ndarray:
        return self.gap(q) >= gap

    def safe(self, q: np.ndarray) -> bool:
        return bool((self.gap(q) >= BRAKE_GAP).all())

    def travel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Seconds between poses at full joint speed (the slowest joint's)."""
        return (np.abs(a - b) / self.arm.speed).max(-1)

    def moves_clear(self, a: np.ndarray, b: np.ndarray, gap: float = GAP) -> np.ndarray:
        """Whether the straight move from each a (n, 7) to its b (n, 7) is clear, ends included."""
        a, b = np.broadcast_arrays(np.atleast_2d(a), np.atleast_2d(b))
        out = np.ones(len(a), dtype=bool)
        if not len(a):
            return out
        steps = np.maximum(np.ceil(self.travel(a, b) / CHECK).astype(int), 1)
        for count in np.unique(np.minimum(steps, 80)):  # moves of a length together
            rows = np.flatnonzero(np.minimum(steps, 80) == count)
            share = np.linspace(0.0, 1.0, count + 1)[None, :, None]
            poses = a[rows, None] + share * (b[rows] - a[rows])[:, None]
            out[rows] = (self.gap(poses.reshape(-1, 7)).reshape(len(rows), count + 1) >= gap).all(1)
        return out


class Roadmap:
    """Poses clear of the room, the clear straight moves between near ones, and the quickest time
    between every two (seconds at full joint speed; inf where there is no way). Pose 0 is the
    ready pose. Half the poses are catch poses (the cup somewhere a catch is allowed, opening up
    and outward), so the roadmap is dense where the arm will be asked to go."""

    def __init__(self, space: Space, rng: np.random.Generator, size: int = 1000, neighbours: int = 12, ready: np.ndarray = Q_READY):
        arm = space.arm
        n = 2 * size
        distance, bearing, rise = rng.uniform(0.35, 0.92, n), rng.uniform(-np.pi, np.pi, n), rng.uniform(-0.35, 1.25, n)
        outward = np.stack([np.cos(bearing), np.sin(bearing), np.zeros(n)], axis=1)
        point = SHOULDER + distance[:, None] * (np.cos(rise)[:, None] * outward + np.sin(rise)[:, None] * np.array([0.0, 0.0, 1.0]))
        axis = rng.uniform(0.0, 1.0, (n, 1)) * outward + rng.uniform(0.3, 1.0, (n, 1)) * np.array([0.0, 0.0, 1.0])
        high = point[:, 2] > 0.2
        posed, ok = arm.solve_ik(point[high], axis[high] / np.linalg.norm(axis[high], axis=1, keepdims=True), np.tile(ready, (int(high.sum()), 1)))
        anywhere = rng.uniform(0.9 * arm.lower, 0.9 * arm.upper, size=(4 * size, 7))
        catching = posed[ok][space.clear(posed[ok])][:size // 2]
        anywhere = anywhere[space.clear(anywhere)][:size - 1 - len(catching)]
        self.space = space
        self.nodes = np.concatenate([ready[None], catching, anywhere])
        count = len(self.nodes)
        apart = np.stack([space.travel(self.nodes, node) for node in self.nodes])
        near = np.argsort(apart, axis=1)[:, 1:neighbours + 1]
        pairs = np.unique(np.sort(np.stack([np.repeat(np.arange(count), near.shape[1]), near.ravel()], axis=1), axis=1), axis=0)
        joined = pairs[space.moves_clear(self.nodes[pairs[:, 0]], self.nodes[pairs[:, 1]])]
        self.legs = np.full((count, count), np.inf, np.float32)
        self.legs[joined[:, 0], joined[:, 1]] = self.legs[joined[:, 1], joined[:, 0]] = apart[joined[:, 0], joined[:, 1]] + TURN
        np.fill_diagonal(self.legs, 0.0)
        self.time = self.legs.copy()
        for k in range(count):  # the quickest way between every two, through any others (Floyd-Warshall)
            np.minimum(self.time, self.time[:, k, None] + self.time[None, k, :], out=self.time)
        self.joined = int(np.isfinite(self.time[0]).sum())  # poses that the ready pose has a way to

    def entries(self, poses: np.ndarray, neighbours: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """For each pose (n, 7), the roadmap poses nearest it (n, k) and the time of the straight
        move to each (n, k), inf where that move is not clear."""
        poses = np.atleast_2d(poses)
        apart = np.stack([self.space.travel(self.nodes, pose) for pose in poses])
        near = np.argsort(apart, axis=1)[:, :neighbours]
        cost = np.take_along_axis(apart, near, axis=1)
        clear = self.space.moves_clear(np.repeat(poses, near.shape[1], axis=0), self.nodes[near.ravel()]).reshape(near.shape)
        return near, np.where(clear, cost, np.inf)

    def path(self, a: int, b: int) -> list[int]:
        """The roadmap poses on the quickest way from a to b, both included."""
        way = [a]
        while way[-1] != b and len(way) < len(self.nodes):
            here = way[-1]
            ahead = self.legs[here] + self.time[:, b]
            ahead[here] = np.inf
            way.append(int(ahead.argmin()))
        return way


def rrt_connect(space: Space, start: np.ndarray, goal: np.ndarray, rng: np.random.Generator, tries: int = 150,
                stride: float = 0.3, shortcuts: int = 25) -> list[np.ndarray] | None:
    """A way from start to goal in clear straight moves, by RRT-Connect, then shortened; None if
    `tries` extensions did not find one. Two trees grow, one from each end: one takes a stride
    toward a random pose, the other then reaches for the new pose as far as it can get."""
    arm = space.arm
    trees = [([np.asarray(start, float)], [-1]), ([np.asarray(goal, float)], [-1])]

    def extend(tree, toward: np.ndarray, reach: bool) -> tuple[int, bool]:
        """Grow a tree toward a pose, one stride or (reach) until blocked. The last pose added, and whether it got there."""
        poses, parents = tree
        at = int(np.argmin(np.abs(np.asarray(poses) - toward).max(1)))
        arrived = False
        while True:
            step = toward - poses[at]
            far = float(np.abs(step).max())
            new = toward if far <= stride else poses[at] + step * (stride / far)
            if not space.moves_clear(poses[at], new)[0]:
                return at, False
            poses.append(new)
            parents.append(at)
            at = len(poses) - 1
            arrived = far <= stride
            if arrived or not reach:
                return at, arrived

    for attempt in range(tries):
        first, second = trees[attempt % 2], trees[1 - attempt % 2]
        sample = rng.uniform(arm.lower, arm.upper) if attempt else second[0][0]  # first, straight at the other end
        grown, _ = extend(first, sample, reach=False)
        met, arrived = extend(second, first[0][grown], reach=True)
        if arrived:
            def back(tree, at):
                out = []
                while at >= 0:
                    out.append(tree[0][at])
                    at = tree[1][at]
                return out
            # `met` holds the same pose as `grown`: from one root up to it, and from there down to the other.
            path = back(first, grown)[::-1] + back(second, met)[1:]
            if attempt % 2:
                path = path[::-1]
            for _ in range(shortcuts):
                if len(path) <= 2:
                    break
                i, j = sorted(rng.choice(len(path), 2, replace=False))
                if j - i >= 2 and space.moves_clear(path[i], path[j])[0]:
                    path = path[:i + 1] + path[j:]
            return path
    return None


class Around:
    """The planner for one throw in one room. Holds the room's roadmap (made when first needed and
    kept for the room's other throws) and, for "rrt", the path it is following."""

    def __init__(self, space: Space, seed: int = 0, roadmap_size: int = 1000):
        self.space, self.seed, self.roadmap_size = space, seed, roadmap_size
        self._road: Roadmap | None = None
        self._mpc = None
        self.build_seconds = np.nan  # how long the roadmap took to make
        self.reset()

    def reset(self) -> None:
        self.rrt_path: list[np.ndarray] | None = None
        self.mpc_plan: np.ndarray | None = None
        self.rng = np.random.default_rng(self.seed)
        self.seconds: list[float] = []  # how long each plan took to work out

    @property
    def road(self) -> Roadmap:
        if self._road is None:
            started = time.perf_counter()
            self._road = Roadmap(self.space, np.random.default_rng(self.seed), self.roadmap_size)
            self.build_seconds = time.perf_counter() - started
        return self._road

    def _first_visible(self, q: np.ndarray, way: list[np.ndarray]) -> np.ndarray | None:
        """The furthest pose along a way that a straight move from q reaches."""
        clear = self.space.moves_clear(np.broadcast_to(q, (len(way), 7)), np.asarray(way))
        return way[int(np.flatnonzero(clear)[-1])] if clear.any() else None

    def _rrt_time(self, q: np.ndarray, goal: np.ndarray) -> tuple[float, list[np.ndarray] | None]:
        """Seconds to a pose by an RRT path, and the path: the one being followed if it still leads there, or a new one."""
        space = self.space
        if self.rrt_path is not None and space.travel(self.rrt_path[-1], goal) < 0.1:
            way = self.rrt_path[:-1] + [goal]
            clear = space.moves_clear(np.broadcast_to(q, (len(way), 7)), np.asarray(way))
            if clear.any() and (len(way) < 2 or space.moves_clear(way[-2], goal)[0]):
                way = way[int(np.flatnonzero(clear)[-1]):]
            else:
                way = None
        else:
            way = None
        if way is None:
            found = rrt_connect(space, q, goal, self.rng)
            way = None if found is None else found[1:]
        if way is None:
            return np.inf, None
        legs = [q] + way
        return float(sum(space.travel(a, b) for a, b in zip(legs[:-1], legs[1:])) + TURN * len(way) + 0.15), way

    def plan(self, mode: str, q: np.ndarray, v: np.ndarray, configs: np.ndarray, left: np.ndarray, future: np.ndarray,
             cfg: PlanConfig, previous: np.ndarray | None, total: int, ready: np.ndarray = Q_READY) -> Plan:
        """Where to send the joints next (Plan.target, a pose a clear straight move away) and where
        that is on the way to (Plan.goal). With no catch in reach it is the least late one that
        there is a way to (Plan.alive is then 0); with no catch on offer, the ready pose; and with
        no clear way to either, where the arm is."""
        if mode == "roadmap":
            self.road  # made before the clock starts: it is the room's, not this plan's
        started = time.perf_counter()
        plan = self._plan(mode, q, v, configs, left, future, cfg, previous, total, ready)
        if mode == "mpc" and plan.goal is not None:
            if self.space.moves_clear(q, plan.goal)[0]:
                plan.target, self.mpc_plan = plan.goal, None
            else:  # something in the way: the first of the velocities model predictive control chooses
                if self._mpc is None:
                    from .mpc import Mpc
                    self._mpc = Mpc(self.space.arm, self.space.shape, self.space.field)
                seconds = plan.catch_time if np.isfinite(plan.catch_time) else 1.0
                self.mpc_plan, _ = self._mpc.solve(q, v, plan.goal, seconds, self.mpc_plan)
                plan.target, plan.velocity = q.copy(), self.mpc_plan[0]
        self.seconds.append(time.perf_counter() - started)
        return plan

    def _toward(self, mode: str, q: np.ndarray, goal: np.ndarray, way: list[np.ndarray] | None = None) -> np.ndarray:
        """The next pose on the way to a goal: the goal if a straight move reaches it, else the
        furthest pose of the way that one does; where the arm is, if nothing does."""
        space = self.space
        if space.moves_clear(q, goal)[0]:
            return goal
        if way is None and mode == "roadmap":
            road = self.road
            start, start_cost = road.entries(q)
            end, end_cost = road.entries(goal)
            through = start_cost[0][:, None] + road.time[start[0]][:, end[0]] + end_cost[0][None]
            if np.isfinite(through).any():
                a, b = np.unravel_index(int(through.argmin()), through.shape)
                way = [road.nodes[k] for k in road.path(int(start[0, a]), int(end[0, b]))] + [goal]
        seen = None if not way else self._first_visible(q, way)
        return q.copy() if seen is None else seen

    def _plan(self, mode, q, v, configs, left, future, cfg, previous, total, ready) -> Plan:
        space, arm = self.space, self.space.arm
        plan = Plan(None, futures=len(np.unique(future)) if len(left) else 0)
        if len(left):
            ok = space.clear(configs)
            configs, left, future = configs[ok], left[ok], future[ok]
        if not len(left):
            plan.goal = ready
            plan.target = self._toward(mode, q, ready)
            return plan
        through = mode == "mpc"  # moves through things count as moves: getting round them is left to the control
        straight = np.ones(len(configs), dtype=bool) if through else space.moves_clear(np.broadcast_to(q, configs.shape), configs)
        arrive = np.where(straight, arm.time_to(q, v, configs).max(-1), np.inf)
        ways: dict[int, list[np.ndarray]] = {}
        nodes = cost = from_q = None
        if mode == "roadmap" and not straight.all():
            road = self.road
            nodes, cost = road.entries(configs)
            start, start_cost = road.entries(q)
            start_cost = np.where(np.isfinite(start_cost[0]), arm.time_to(q, v, road.nodes[start[0]]).max(-1) + TURN, np.inf)
            from_q = (start_cost[:, None] + road.time[start[0]]).min(0)
            arrive = np.minimum(arrive, (from_q[nodes] + cost).min(1))
        elif mode == "rrt" and not (arrive <= left + cfg.late).any():  # no catch a straight move reaches in time
            heading = q if previous is None else previous
            blocked = np.flatnonzero(~straight)
            for o in blocked[np.argsort(arm.move_time(configs[blocked] - heading).max(-1))[:2]]:  # the two nearest where it was heading
                arrive[o], way = self._rrt_time(q, configs[o])
                if way is not None:
                    ways[int(o)] = way
        reachable = arrive <= left + cfg.late
        if not reachable.any():
            if np.isfinite(arrive).any():  # too late for all of them by the reckoning: try for the least late
                o = int((arrive - left).argmin())
                plan.goal = configs[o]
                plan.target = self._toward(mode, q, configs[o], ways.get(o))
            else:
                plan.goal, plan.target = None, q.copy()
            return plan
        heading = q if previous is None else previous
        chosen = _best_per_future(future, -arm.move_time(configs - heading).max(-1), reachable)
        poses, seconds = configs[chosen], left[chosen] - cfg.margin
        anchor = {"ignore": None, "ready": ready, "stay": q}[cfg.abstain]
        # In the open the planner is as it was: a pose inside every kept future's box, if every move that takes is clear.
        aim, keep = shared_point(arm, poses, seconds, anchor, total)
        if space.clear(aim[None])[0] and (through or (space.moves_clear(q, aim)[0] and space.moves_clear(np.broadcast_to(aim, poses[keep].shape), poses[keep]).all())):
            return Plan(aim, plan.futures, len(chosen), int(keep.sum()), float(left[chosen][keep].min()), goal=aim)
        # Among things: the arm waits at one of the catch poses, or at a pose of the roadmap, from which the most futures can still be caught.
        each = len(chosen)
        between = arm.move_time(poses[:, None] - poses[None]).max(-1)
        if not through:
            between[~space.moves_clear(np.repeat(poses, each, axis=0), np.tile(poses, (each, 1))).reshape(each, each)] = np.inf
        to_ready = arm.move_time(poses - ready).max(-1)
        get_there = arrive[chosen]
        if nodes is not None:
            road = self.road
            ends, end_cost = nodes[chosen], cost[chosen]
            by_road = (end_cost[:, None, :, None] + road.time[ends[:, None, :, None], ends[None, :, None, :]] + end_cost[None, :, None, :]).min((2, 3))
            between = np.minimum(between, by_road)
            from_nodes = (road.time[:, ends] + end_cost[None]).min(-1)  # (poses of the roadmap, futures)
            from_nodes[~np.isfinite(from_q)] = np.inf
            between = np.concatenate([between, from_nodes])
            to_ready = np.concatenate([to_ready, road.time[:, 0]])
            get_there = np.concatenate([get_there, from_q])
        np.fill_diagonal(between[:each], 0.0)
        serves = between <= seconds[None]
        most = serves.sum(1).max()
        share = 1.0 if anchor is None else min(1.0, most / max(total, 1))
        away = np.zeros(len(between)) if anchor is None else to_ready if cfg.abstain == "ready" else get_there
        mean_time = np.where(serves, between, 0.0).sum(1) / np.maximum(serves.sum(1), 1)
        score = np.where(serves.sum(1) == most, share * mean_time + (1.0 - share) * np.where(np.isfinite(away), away, 1e3), np.inf)
        pick = int(score.argmin())
        goal = poses[pick] if pick < each else self.road.nodes[pick - each]
        way = ways.get(int(chosen[pick])) if pick < each else None
        target = self._toward(mode, q, goal, way)
        if way is not None:
            self.rrt_path = way
        return Plan(target, plan.futures, len(chosen), int(serves[pick].sum()), float(left[chosen][serves[pick]].min()), goal=goal)
