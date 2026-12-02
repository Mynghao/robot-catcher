"""Where to send the arm, given one predicted future of the ball or several.

Two planners, on the same arm and the same joint controller:

- CommitPlanner is the rule of stage1.py's CatchPlanner on the fumi/stage1 branch: the earliest
  point of one predicted path that the cup can reach in time; that catch time is then kept.
- hedge() takes any number of predicted futures. Each future offers a few catches: a time, and the
  joint configuration that puts the cup there facing the ball. A joint that moves at a limited speed
  can still make a catch at time T if it is within reach(T - now) of where that catch needs it,
  so every catch is a box in joint space around its configuration, shrinking as its time comes.
  The arm keeps a future catchable by staying inside one of its boxes. hedge() looks for a point
  inside a box of every future, and of those points takes the one nearest the futures' median
  configuration: as close to the likely catch as it can be without giving up on the others. When
  no point serves them all with `margin` seconds to spare, it lets go of the future farthest from
  the median and tries again. With one future this is simply: go where that future says.

  Two settings change that rule (both off by default, which is the planner as first tested):
  `abstain` gives the futures that offer no catch a say. They know nothing of where the catch
  will be, so they pull the target back toward the ready pose ("ready") or toward where the arm is
  ("stay"), by their share of all the futures; the boxes still hold the arm near enough to every
  catch it is keeping. Without it the arm sets off at once for a catch that a few futures offer.
  `late` lets a catch count as in reach when the arm would be that many seconds late for it, so a
  catch that most futures agree on is not dropped, a moment before it, for a later one that few offer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from catcher.throws import SHOULDER

from .arm import Arm


@dataclass(frozen=True)
class PlanConfig:
    reach: tuple[float, float] = (0.30, 0.95)  # m from the shoulder to a catch point
    min_height: float = 0.20  # m
    min_speed: float = 0.5  # m/s: a ball slower than this is rolling or at rest
    lead: float = 0.04  # s: nothing sooner than this is planned for
    cup_speed: float = 1.8  # m/s the cup is taken to manage, to drop hopeless catches before IK
    options: int = 10  # catches considered per future, at most
    margin: float = 0.10  # s to spare that a future must be left with to count as kept
    rounds: int = 2
    late: float = 0.0  # s the arm may be late for a catch that still counts as in reach
    abstain: str = "ignore"  # what futures with no catch pull toward: "ignore" (nothing), "ready" or "stay"


def path_velocity(times: np.ndarray, paths: np.ndarray, span: int = 2) -> np.ndarray:
    """Velocity along paths (..., P, 3) sampled at `times` (P,), from points `span` apart on either
    side (one side at the ends). Exact for a parabola away from the ends."""
    P = len(times)
    index = np.arange(P)
    ahead, behind = np.minimum(index + span, P - 1), np.maximum(index - span, 0)
    return (paths[..., ahead, :] - paths[..., behind, :]) / (times[ahead] - times[behind])[:, None]


def allowed(positions: np.ndarray, velocity: np.ndarray, cfg: PlanConfig) -> np.ndarray:
    """Where along a path (..., 3) a catch is allowed at all: within reach of the shoulder, off the
    floor, the ball falling (so the cup opens upward and keeps it) and coming toward the robot
    (so the cup faces outward). The same rule picks the test throws and the planner's catches."""
    from_shoulder = positions - SHOULDER
    distance = np.linalg.norm(from_shoulder, axis=-1)
    speed = np.linalg.norm(velocity, axis=-1)
    return ((distance > cfg.reach[0]) & (distance < cfg.reach[1]) & (positions[..., 2] > cfg.min_height)
            & (velocity[..., 2] < 0) & (speed > cfg.min_speed) & (np.sum(-velocity * from_shoulder, axis=-1) > 0))


@dataclass
class Options:
    future: np.ndarray  # (O,) which future each catch belongs to
    time: np.ndarray  # (O,) when, in seconds on the throw's clock
    position: np.ndarray  # (O, 3) where the ball is then
    axis: np.ndarray  # (O, 3) the direction the cup should open: against the ball's motion

    def __len__(self) -> int:
        return len(self.time)

    def __getitem__(self, keep) -> "Options":
        return Options(self.future[keep], self.time[keep], self.position[keep], self.axis[keep])


def catch_options(times: np.ndarray, paths: np.ndarray, now: float, mouth: np.ndarray, cfg: PlanConfig) -> Options:
    """The catches each future offers: every point of it where a catch is allowed and the cup could
    get to. times (P,) and paths (S, P, 3) are the futures; mouth is where the cup is now.

    A future with more than cfg.options of them keeps every second one, or every fourth, and so on,
    counted on the throw's clock and not from the first, so the ones kept are the same from one
    plan to the next."""
    velocity = path_velocity(times, paths)
    left = times - now
    ok = allowed(paths, velocity, cfg) & (left >= cfg.lead)
    ok &= np.linalg.norm(paths - mouth, axis=-1) <= cfg.cup_speed * left + 0.15
    tick = np.round(times / (times[1] - times[0])).astype(int)
    for s in np.flatnonzero(ok.sum(1) > cfg.options):
        every = 2
        while (ok[s] & (tick % every == 0)).sum() > cfg.options:
            every *= 2
        ok[s] &= tick % every == 0
    future, point = np.nonzero(ok)
    v = velocity[future, point]
    return Options(future, times[point], paths[future, point], -v / np.linalg.norm(v, axis=1, keepdims=True))


@dataclass
class Plan:
    target: np.ndarray | None  # where to send the joints; None when no future can be caught in time
    futures: int = 0  # futures that offer a catch the arm can pose for
    alive: int = 0  # of them, those with a catch still in reach
    kept: int = 0  # of them, those the target keeps in reach with the margin to spare
    catch_time: float = np.nan  # the soonest catch among the kept futures' chosen ones
    goal: np.ndarray | None = None  # where the target is on the way to, when the way there is not straight (avoid.py)
    velocity: np.ndarray | None = None  # joint velocities to run instead of heading for the target (avoid.py's "mpc")


def _best_per_future(future: np.ndarray, score: np.ndarray, among: np.ndarray) -> np.ndarray:
    """For each future that has an option in `among`, the index of its option with the highest score."""
    index = np.flatnonzero(among)
    order = index[np.lexsort((-score[index], future[index]))]
    return order[np.r_[True, np.diff(future[order]) != 0]]


def shared_point(arm: Arm, configs: np.ndarray, seconds: np.ndarray, anchor: np.ndarray | None = None,
                 total: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A configuration from which every one of `configs` (n, 7) can still be reached within its
    `seconds` (n,), and which of them it serves (n,). When no configuration serves all, the one
    farthest from the median is given up, of the two that are in each other's way, until one does.
    Of the configurations that serve those left, the result is the nearest to their median; or,
    given an `anchor`, to a point between the anchor and the median, as far toward the median as
    the configurations served are a share of `total`."""
    radius = arm.reach(seconds)
    lower, upper = configs - radius, configs + radius
    keep = np.ones(len(configs), dtype=bool)
    while True:
        members = np.flatnonzero(keep)
        low, high = lower[members].max(0), upper[members].min(0)
        median = np.median(configs[members], axis=0)
        gap = (high - low) / arm.speed
        if len(members) == 1 or gap.min() >= 0:
            if anchor is not None:
                share = min(1.0, len(members) / max(total, 1))
                median = share * median + (1.0 - share) * anchor
            return np.clip(median, low, high), keep
        joint = int(gap.argmin())
        pair = members[lower[members, joint].argmax()], members[upper[members, joint].argmin()]
        away = [float((np.abs(configs[k] - median) / arm.speed).max()) for k in pair]
        keep[pair[int(away[1] > away[0])]] = False


def hedge(arm: Arm, q: np.ndarray, configs: np.ndarray, left: np.ndarray, future: np.ndarray, cfg: PlanConfig,
          previous: np.ndarray | None = None, v: np.ndarray | None = None, total: int = 0,
          ready: np.ndarray | None = None) -> Plan:
    """The joint target that keeps the most futures catchable (see the module's description).

    configs (O, 7) are the catch configurations on offer, left (O,) the seconds until each and
    future (O,) the future it belongs to; q and v are the arm's joint positions and velocities.

    Of a future's catches that are still in reach, the one counted is the nearest to where the arm
    is already heading (`previous`, the last target; at first, where it is). So a catch once
    chosen stays chosen while it can be made, and the futures' catches are picked close together,
    which is what lets one point serve many of them.

    total is how many futures there were, with those that offered no catch, and ready the arm's
    ready pose: what cfg.abstain needs.
    """
    if not len(left):
        return Plan(None)
    slack = left - arm.time_to(q, np.zeros(7) if v is None else v, configs).max(-1)
    reachable = slack >= -cfg.late
    plan = Plan(None, futures=len(np.unique(future)))
    if not reachable.any():
        return plan
    heading = q if previous is None else previous
    anchor = {"ignore": None, "ready": ready, "stay": q}[cfg.abstain]
    for _ in range(cfg.rounds):
        chosen = _best_per_future(future, -arm.move_time(configs - heading).max(-1), reachable)
        heading, keep = shared_point(arm, configs[chosen], left[chosen] - cfg.margin, anchor, total)
    return Plan(heading, plan.futures, len(chosen), int(keep.sum()), float(left[chosen][keep].min()))


class CommitPlanner:
    """stage1.py's CatchPlanner (fumi/stage1), with its numbers: the earliest point of the predicted
    path that passes its checks, and from then on the same catch time unless a new prediction puts
    that out of reach. Past a catch time that came to nothing it plans again, so a ball that comes
    by twice gets a second try, which the original, made for single passes, did not need."""

    reach = (0.35, 0.95)
    min_height = 0.25
    cup_speed = 1.8  # m/s
    turn_rate = 4.0  # rad/s
    hold = 0.15  # s the catch pose is held after its time

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.catch_time = None
        self.last = None

    def plan(self, now: float, times: np.ndarray, path: np.ndarray, mouth: np.ndarray,
             cup_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The catch point and the axis the cup should take, or None for no catch in sight."""
        if self.catch_time is not None and now >= self.catch_time:
            if now < self.catch_time + self.hold:
                return self.last
            self.reset()
        velocity = path_velocity(times, path)
        left = times - now
        from_shoulder = path - SHOULDER
        distance = np.linalg.norm(from_shoulder, axis=1)
        toward = -velocity / np.maximum(np.linalg.norm(velocity, axis=1, keepdims=True), 1e-9)
        turn = np.arccos(np.clip(toward @ cup_axis, -1.0, 1.0))
        ok = ((distance > self.reach[0]) & (distance < self.reach[1]) & (path[:, 2] > self.min_height)
              & (velocity[:, 2] < 0) & (np.sum(toward * from_shoulder, axis=1) > 0) & (left >= 0.05)
              & (np.linalg.norm(path - mouth, axis=1) <= self.cup_speed * left + 0.05)
              & (turn <= self.turn_rate * left + 0.2))
        if self.catch_time is not None:
            k = int(np.argmin(np.abs(times - self.catch_time)))
            if ok[k] or self.catch_time - now < 0.1:
                self.last = (path[k], toward[k])
                return self.last
        if not ok.any():
            return None
        k = int(np.argmax(ok))
        self.catch_time = float(times[k])
        self.last = (path[k], toward[k])
        return self.last
