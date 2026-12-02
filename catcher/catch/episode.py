"""One throw, one way of planning: the simulated arm tries to catch the ball.

The ball follows its recorded path whatever the arm does; a catch is that path passing into the
cup's mouth (arm.ArmSim.watch). Predictions were made beforehand from what had been observed up to
each update (table.py), so every way of planning sees exactly the same throws and the same model
outputs. A prediction made from observations up to time t reaches the planner at t + latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from catcher.mujoco_scene import Q_READY

from .arm import Arm, ArmSim, JointTracker
from .planner import CommitPlanner, PlanConfig, allowed, catch_options, hedge, path_velocity
from .rollouts import tube_samples

GRAVITY = np.array([0.0, 0.0, -9.81])
SOURCES = ("truth", "mean", "tube", "wrong", "chunk", "shift", "ballistic", "sim")


@dataclass
class Throw:
    truth: np.ndarray  # (T, 3) the ball's positions, one per dt
    length: int  # steps of it that are data; after that the ball lies where it stopped
    end_step: int  # the episode's last step
    window_step: np.ndarray  # (U,) the last step observed before each update
    mean: np.ndarray | None = None  # (U, P, 3) the model's mean path from each update
    std: np.ndarray | None = None  # (U, P, 3) its standard deviations
    samples: dict[str, np.ndarray] = field(default_factory=dict)  # sampler -> (U, S, P, 3)
    observed: np.ndarray | None = None  # (T, 3) what the predictor was shown, where that differs from the truth
    other_std: np.ndarray | None = None  # (U', P, 3) another throw's standard deviations: the "wrong" source's spread
    bounce_times: np.ndarray | None = None
    dt: float = 0.01
    stride: int = 2  # steps between predicted points
    points: int = 100  # predicted points per update
    key: tuple = ()  # (split, row) of the clip in its dataset

    def times(self, update: int) -> np.ndarray:
        """When the points of paths(update) are, in seconds: every `stride` steps on the throw's own
        clock, so an update finds its points at the same moments as the one before, whichever step
        it was made at. A catch planned for one of them is then on offer again in the next plan."""
        first = int(self.window_step[update]) + self.stride
        first += first % self.stride
        return (first + self.stride * np.arange(self.points - 1)) * self.dt

    def _raw(self, source: str, update: int, futures: int, z: np.ndarray | None) -> np.ndarray:
        """Predicted futures (S, P, 3) as they were made: point j is `stride` * (j + 1) steps after the update's last observation."""
        step = int(self.window_step[update])
        ahead = self.stride * np.arange(1, self.points + 1)
        if source == "truth":
            return self.truth[np.minimum(step + ahead, len(self.truth) - 1)][None]
        if source == "ballistic":
            seen = (self.truth if self.observed is None else self.observed)[step - 9:step + 1]
            t = self.dt * np.arange(-9, 1)
            fit, *_ = np.linalg.lstsq(np.stack([np.ones(10), t], axis=1), seen - 0.5 * np.outer(t**2, GRAVITY), rcond=None)
            return (fit[0] + np.outer(ahead * self.dt, fit[1]) + 0.5 * np.outer((ahead * self.dt)**2, GRAVITY))[None]
        if source == "mean":
            return self.mean[update][None].astype(float)
        if source == "tube":
            return tube_samples(self.mean[update].astype(float), self.std[update].astype(float), z[:futures])
        if source == "wrong":  # the tube, with the spread the model gave for another throw at the same update
            std = self.other_std[min(update, len(self.other_std) - 1)]
            return tube_samples(self.mean[update].astype(float), std.astype(float), z[:futures])
        return self.samples[source][update, :futures].astype(float)

    def paths(self, source: str, update: int, futures: int, z: np.ndarray | None = None) -> np.ndarray:
        """Predicted futures (S, P - 1, 3) from an update, each point of them at times(update)."""
        raw = self._raw(source, update, futures, z)
        if (int(self.window_step[update]) + self.stride) % self.stride == 0:
            return raw[:, :-1]
        return 0.5 * (raw[:, :-1] + raw[:, 1:])  # halfway between points: off a parabola by g dt^2 / 2, half a millimetre

    def first_chance(self, cfg: PlanConfig, first_step: int = 20) -> tuple[int, int]:
        """The first step at which the true ball could be caught, and the bounces before it."""
        velocity = np.gradient(self.truth[:self.end_step + 1], self.dt, axis=0)
        ok = allowed(self.truth[:self.end_step + 1], velocity, cfg)
        ok[:first_step] = False
        if not ok.any():
            return -1, -1
        step = int(ok.argmax())
        bounces = -1 if self.bounce_times is None else int((self.bounce_times < step * self.dt).sum())
        return step, bounces


@dataclass(frozen=True)
class Method:
    name: str
    source: str  # what the planner is told about the future: one of SOURCES
    planner: str = "hedge"  # or "commit"
    futures: int = 1
    margin: float = PlanConfig.margin
    latency: float = 0.0  # s between an observation and the prediction made from it reaching the planner
    late: float = PlanConfig.late
    abstain: str = PlanConfig.abstain
    avoid: str = "ignore"  # what is done about the room: one of avoid.MODES


def methods(samples: int = 32) -> dict[str, Method]:
    """Every way of planning in the test. The first eight are the comparison; the rest vary one
    thing at a time: how many futures, how much margin, how late the predictions arrive (one update
    of the rooms_v2 model, rolled out 2 s ahead, took 0.3 s on an L40S when this was written)."""
    out = [
        Method("oracle_commit", "truth", "commit"),
        Method("oracle", "truth"),
        Method("ballistic", "ballistic"),
        Method("mean_commit", "mean", "commit"),
        Method("mean", "mean"),
        Method("tube", "tube", futures=samples),
        Method("chunk", "chunk", futures=samples),
        Method("shift", "shift", futures=samples),
    ]
    for source in ("tube", "chunk", "shift"):
        out += [Method(f"{source}_k{k}", source, futures=k) for k in (4, 8, 16) if k < samples]
    for source in ("mean", "tube", "shift"):
        out += [Method(f"{source}_margin{round(1000 * m)}", source, futures=1 if source == "mean" else samples, margin=m)
                for m in (0.0, 0.05, 0.2)]
    for source, planner in (("truth", "hedge"), ("mean", "commit"), ("mean", "hedge"), ("tube", "hedge"), ("shift", "hedge")):
        base = {"truth": "oracle", "mean": "mean_commit" if planner == "commit" else "mean"}.get(source, source)
        out += [Method(f"{base}_late{round(1000 * late)}", source, planner, 1 if source in ("truth", "mean") else samples, latency=late)
                for late in (0.1, 0.2, 0.3)]
    for abstain in ("ignore", "ready", "stay"):
        for late in (0.0, 0.03, 0.06):
            if abstain != "ignore" or late:
                tag = ("" if abstain == "ignore" else f"_{abstain}") + (f"_tol{round(1000 * late)}" if late else "")
                out.append(Method(f"tube{tag}", "tube", futures=samples, late=late, abstain=abstain))
    out += [Method(f"mean_tol{round(1000 * late)}", "mean", late=late) for late in (0.03, 0.06)]
    # Planning around the room (avoid.py), for rooms with things in the arm's way.
    for avoid in ("filter", "roadmap", "rrt", "mpc"):
        out += [Method(f"oracle_{avoid}", "truth", avoid=avoid), Method(f"mean_{avoid}", "mean", avoid=avoid)]
        if avoid != "rrt":
            out.append(Method(f"tube_{avoid}", "tube", futures=samples, avoid=avoid))
    out.append(Method("mean_commit_filter", "mean", "commit", avoid="filter"))
    # Does the spread have to be the right one? The tube with another throw's spread, each way of planning.
    out += [Method("tube_rrt", "tube", futures=samples, avoid="rrt"), Method("wrong", "wrong", futures=samples)]
    out += [Method(f"wrong_{avoid}", "wrong", futures=samples, avoid=avoid) for avoid in ("filter", "roadmap", "rrt", "mpc")]
    # A simulator's own runs as the futures, for a table made by one (scripts/build_sim_table.py).
    out += [Method("sim", "sim", futures=samples), Method("sim_roadmap", "sim", futures=samples, avoid="roadmap")]
    return {m.name: m for m in out}


AROUND = ("oracle", "mean_commit", "mean", "tube", "oracle_filter", "mean_commit_filter", "mean_filter", "tube_filter",
          "oracle_rrt", "mean_rrt", "oracle_mpc", "mean_mpc", "tube_mpc", "oracle_roadmap", "mean_roadmap", "tube_roadmap")
SPREADS = ("tube_rrt", "wrong", "wrong_filter", "wrong_roadmap", "wrong_rrt", "wrong_mpc")  # with AROUND: mean, right spread, wrong spread
TUNING = ("tube", "mean", "mean_commit", "oracle") + tuple(
    "tube" + ("" if a == "ignore" else f"_{a}") + (f"_tol{round(1000 * l)}" if l else "")
    for a in ("ignore", "ready", "stay") for l in (0.0, 0.03, 0.06) if a != "ignore" or l) + ("mean_tol30", "mean_tol60")
MAIN = ("oracle_commit", "oracle", "ballistic", "mean_commit", "mean", "tube", "chunk", "shift")


def run_episode(throw: Throw, method: Method, sim: ArmSim, arm: Arm, cfg: PlanConfig | None = None, seed: int = 0,
                record: dict | None = None, shape=None, field=None, around=None, policy=None) -> dict:
    """Run one throw. Returns what happened: whether the ball went into the cup, how near it came
    when it did not, and how the arm and planner behaved.

    With `shape` (obstacles.ArmShape) the arm is watched for running into things: the floor, and
    with `field` (obstacles.Field) the room's surfaces. The result then has the least clearance the
    arm had and when it first touched. A method whose `avoid` is not "ignore" plans around the
    room and needs `around` (avoid.Around, for this room); the others take no notice of it. A method
    whose planner is "policy" is a trained policy (rl.Policy, given as `policy`), which sets the
    joint velocities itself 50 times a second from what it is shown.

    A dict given as `record` is filled with the run itself, for drawing it: "plans", one per plan
    (when it was made, the predicted futures it was given and their times, the joint target it
    chose, the hedging planner's own account), and "steps", one per simulation step (time, joint
    angles, ball position)."""
    cfg = PlanConfig(margin=method.margin, late=method.late, abstain=method.abstain) if cfg is None else cfg
    rng = np.random.default_rng([seed, *[abs(int(k)) for k in throw.key if isinstance(k, (int, np.integer))]])
    z = rng.normal(size=(max(method.futures, 1), 3))  # the tube's draws: one per future, kept for the whole throw
    avoid = method.avoid != "ignore"
    if avoid:
        around.reset()
    sim.reset(Q_READY)
    tracker = JointTracker(arm, Q_READY)
    commit = CommitPlanner()
    target, previous, velocity = Q_READY.copy(), None, None
    if method.planner == "policy":
        policy.reset()
    ready_at = throw.window_step * throw.dt + method.latency
    steps = int(round(throw.end_step * throw.dt / sim.dt))
    fine = np.arange(steps + 2) * sim.dt
    coarse = np.arange(len(throw.truth)) * throw.dt
    ball = np.stack([np.interp(fine, coarse, throw.truth[:, i]) for i in range(3)], axis=1)
    update = -1
    out = {"caught": False, "catch_time": np.nan, "offset": np.nan, "angle": np.nan, "crossings": 0,
           "best_offset": np.inf, "closest": np.inf, "closest_time": np.nan, "hit_time": np.nan, "plans": 0, "planned": 0,
           "first_target_time": np.nan, "alive": 0.0, "kept": 0.0, "futures": 0.0, "gave_up": 0,
           "clearance": np.inf, "touch_time": np.nan, "braked": 0, "plan_seconds": np.nan, "plan_seconds_most": np.nan,
           "roadmap_seconds": np.nan}
    for n in range(steps + 1):
        now = n * sim.dt
        newest = int(np.searchsorted(ready_at, now + 1e-9, side="right")) - 1
        if newest > update:
            update = newest
            out["plans"] += 1
            times = throw.times(update)
            mouth, axis = sim.cup()
            q = sim.q
            paths = throw.paths(method.source, update, 1 if method.planner == "commit" else method.futures, z)
            plan = None
            if method.planner == "policy":
                found = None  # it is asked below, at its own rate
            elif method.planner == "commit":
                found = commit.plan(now, times, paths[0], mouth, axis)
                if found is None:
                    target = Q_READY.copy()
                else:
                    target = arm.solve_ik(found[0], found[1], q)[0][0]  # as near as the arm gets, reached or not
                    if avoid and not around.space.clear(target[None])[0]:  # the catch pose is in something: stay
                        target, found = q.copy(), None
            else:
                options = catch_options(times, paths, now, mouth, cfg)
                configs = np.zeros((0, 7))
                if len(options):
                    # Posed from where the arm is heading, so a catch planned before gets the same pose again.
                    configs, ok = arm.solve_ik(options.position, options.axis, q if previous is None else previous)
                    options, configs = options[ok], configs[ok]
                if avoid:
                    plan = around.plan(method.avoid, q, sim.data.qvel.copy(), configs, options.time - now, options.future, cfg,
                                       previous, len(paths))
                    target, previous, velocity = plan.target, plan.goal if plan.alive else None, plan.velocity
                    found = plan.target if plan.alive else None
                else:
                    plan = hedge(arm, q, configs, options.time - now, options.future, cfg, previous, sim.data.qvel.copy(),
                                 total=len(paths), ready=Q_READY)
                    found = plan.target
                    if found is not None:
                        target = previous = plan.target
                if found is not None:
                    out["alive"] += plan.alive
                    out["kept"] += plan.kept
                    out["futures"] += plan.futures
                    out["gave_up"] += int(plan.kept < plan.alive)
                elif not avoid:
                    previous = None
                    if len(options):  # too late for all of them by the reckoning: try for the least late
                        target = configs[int((options.time - now - arm.time_to(q, sim.data.qvel, configs).max(-1)).argmax())]
                    else:
                        target = Q_READY.copy()
            if found is not None:
                out["planned"] += 1
                if np.isnan(out["first_target_time"]):
                    out["first_target_time"] = now
            if record is not None:
                record.setdefault("plans", []).append({"time": now, "times": times, "paths": paths, "target": np.array(target),
                                                       "found": found is not None, "plan": plan})
        if method.planner == "policy":
            if n % round(policy.dt / sim.dt) == 0:
                velocity = policy.act(throw, update, now, tracker.q, tracker.v, ball[n], shape, field)
            sim.step(*tracker.drive(velocity, sim.dt))
        elif velocity is not None:
            sim.step(*tracker.drive(velocity, sim.dt, safe=around.space.safe))
        else:
            sim.step(*tracker.step(target, sim.dt, straight=avoid, safe=around.space.safe if avoid else None))
        after = now + sim.dt
        crossing = sim.watch(after, ball[n + 1])
        if record is not None:
            record.setdefault("steps", []).append((after, sim.q, ball[n + 1].copy()))
        if shape is not None and n % 10 == 0:
            gap = float(shape.clearance(sim.q, field)[0])
            out["clearance"] = min(out["clearance"], gap)
            if gap < 0 and np.isnan(out["touch_time"]):
                out["touch_time"] = after
        if n % 5 == 0:
            mouth, _ = sim.cup()
            distance = float(np.linalg.norm(ball[n + 1] - mouth))
            if distance < out["closest"]:
                out["closest"], out["closest_time"] = distance, after
            if np.isnan(out["hit_time"]) and sim.ball_hits_links(ball[n + 1]):
                out["hit_time"] = after
        if crossing is not None:
            out["crossings"] += 1
            if crossing.offset < out["best_offset"]:
                out["best_offset"], out["offset"], out["angle"] = crossing.offset, crossing.offset, crossing.angle_deg
            if crossing.caught:
                out.update(caught=True, catch_time=crossing.time, offset=crossing.offset, angle=crossing.angle_deg)
                break
    for key in ("alive", "kept", "futures"):
        out[key] = out[key] / max(out["planned"], 1)
    out["braked"] = tracker.braked
    if avoid and around.seconds:
        out["plan_seconds"], out["plan_seconds_most"] = float(np.median(around.seconds)), float(np.max(around.seconds))
        out["roadmap_seconds"] = around.build_seconds if method.avoid == "roadmap" else np.nan
    out["saturated"] = sim.saturated / max(sim.steps, 1)
    out["worst_tracking"] = sim.worst_tracking
    # The ball would have struck a link before reaching the cup: no catch, whatever the cup did.
    out["blocked"] = bool(out["hit_time"] < (out["catch_time"] if out["caught"] else np.inf))
    return out
