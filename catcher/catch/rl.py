"""Catching learned by trial: thousands of arms at once on a GPU, trained with PPO.

The task is the catch test's own (episode.py), made to run in batches: the same arm, the same joint
speed and acceleration limits, the same recorded throws and predictions made beforehand, the same
rule for a catch, and the same test for the arm running into the room (obstacles.py). The arm here
simply follows its limits; in the test MuJoCo's arm follows the same reference to within a
milliradian, and a trained policy is scored there, in episode.run_episode, like any planner.

What the policy sees follows the RL task on the fumi/stage1 branch: the joints, the cup, the ball
now, the predicted ball at 15 lead times relative to the cup, how near each link is to the room,
and its last action. `sigma` adds the predictor's standard deviations at those lead times ("own"),
or another throw's as a control ("shuffled"); "none" is the mean alone. The critic also sees where
the ball will really be and how long the episode has left; the policy sees only the time so far. The action is a speed for each joint, as a share of its limit, 50 times
a second. Rewards are that task's too: a catch, a near miss by how near, staying close to where the
ball can really be caught, and penalties for nearing or touching the room and for jerky actions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from catcher.mujoco_scene import BALL_RADIUS, CUP_DEPTH, Q_READY

from .arm import CATCH_CONE_DEG, CATCH_RADIUS, LINK_RADIUS, Arm
from .obstacles import CAP, CELL, ORIGIN, ArmShape
from .planner import PlanConfig, allowed

LEADS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6)  # s ahead that the policy is told of
CONTROL_DT = 0.02  # s between actions
SIGMAS = ("none", "own", "shuffled")
CLOCKS = ("time_left", "elapsed")  # what a policy is shown of the time; the first is the leak described in actor_obs
SPREAD = (0.05, 0.5)  # the least and most a policy's actions are spread, as shares of a joint's top speed
NEAR = 0.1  # m: closer to the room than this is penalised


class TorchArm:
    """Arm.kinematics and ArmShape.spheres in torch, for batches on a GPU."""

    def __init__(self, arm: Arm, shape: ArmShape, device):
        as_tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        self.base_pos, self.base_rot = as_tensor(arm.base_pos), as_tensor(arm.base_rot)
        self.link_pos, self.link_rot = as_tensor(arm.link_pos), as_tensor(arm.link_rot)
        self.site_pos, self.site_rot = as_tensor(arm.site_pos), as_tensor(arm.site_rot)
        self.lower, self.upper = as_tensor(arm.lower), as_tensor(arm.upper)
        self.speed, self.acceleration = as_tensor(arm.speed), as_tensor(arm.acceleration)
        self.segment = torch.as_tensor(shape.segment, device=device)
        self.share = as_tensor(shape.share)
        self.radius = as_tensor(shape.radius)
        self.segments = int(shape.segment.max()) + 1

    def kinematics(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mouth (n, 3), cup axis (n, 3) and joint origins (n, 7, 3) for joint angles (n, 7)."""
        n = len(q)
        rot, pos = self.base_rot.expand(n, 3, 3), self.base_pos.expand(n, 3)
        cos, sin = torch.cos(q), torch.sin(q)
        origins = []
        for i in range(7):
            pos = pos + rot @ self.link_pos[i]
            rot = rot @ self.link_rot[i]
            origins.append(pos)
            turn = torch.zeros(n, 3, 3, device=q.device)
            turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = cos[:, i], -sin[:, i], sin[:, i], cos[:, i], 1.0
            rot = rot @ turn
        axis = (rot @ self.site_rot)[..., 2]
        mouth = pos + (rot @ self.site_pos) + axis * (CUP_DEPTH / 2)
        return mouth, axis, torch.stack(origins, dim=1)

    def spheres(self, mouth: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        chain = torch.cat([origins[:, 1:], mouth[:, None]], dim=1)
        a, b = chain[:, self.segment], chain[:, self.segment + 1]
        return a + self.share * (b - a)


def predicted_at(mean: torch.Tensor, std: torch.Tensor, since: torch.Tensor, dt: float, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A prediction (n, P, 3), whose point j is stride * (j + 1) steps after its last observation,
    read at the lead times, `since` (n,) seconds after that observation: (n, L, 3) each."""
    leads = torch.tensor(LEADS, device=mean.device)
    x = ((since[:, None] + leads) / (dt * stride) - 1.0).clamp(0, mean.shape[1] - 1)
    low = x.floor().long().clamp(max=mean.shape[1] - 2)
    w = (x - low).unsqueeze(-1)
    take = lambda table, i: table.gather(1, i.unsqueeze(-1).expand(-1, -1, 3))  # noqa: E731
    return take(mean, low) * (1 - w) + take(mean, low + 1) * w, take(std, low) * (1 - w) + take(std, low + 1) * w


def actor_obs(q, v, speed, mouth, axis, ball, mean, std, ready, clock, clearance, last_action, sigma: str) -> torch.Tensor:
    """What the policy is shown (n, D). mean and std (n, L, 3) are the prediction at the lead times, in the robot's frame.
    `clock` (n,) is the time since the throw began. (It is not the time left: an episode ends just after the last
    moment the ball can really be caught, so the time left would tell the policy when that is. The first
    policies were shown it, CLOCKS[0], and caught nearly as much as a planner told the true future.)"""
    seen = ready[:, None, None].float()
    parts = [q - torch.as_tensor(Q_READY, dtype=q.dtype, device=q.device), v / speed, mouth, axis, ball, ball - mouth,
             ((mean - mouth[:, None]) * seen).flatten(1)]
    if sigma != "none":
        parts.append((std * seen).flatten(1))
    return torch.cat(parts + [ready[:, None].float(), clock[:, None], clearance, last_action], dim=1)


@dataclass
class Throws:
    """Throws for training, as tensors on one device. Predictions are kept flat: throw i's updates are
    rows first[i] ... first[i] + updates[i] - 1 of mean and std."""

    truth: torch.Tensor  # (M, T, 3) the ball every dt
    end_step: torch.Tensor  # (M,)
    room: torch.Tensor  # (M,) which of `fields` the throw is in; -1 for none
    first: torch.Tensor  # (M,)
    updates: torch.Tensor  # (M,)
    window_step: torch.Tensor  # (W,) the last step observed before each update
    mean: torch.Tensor  # (W, P, 3)
    std: torch.Tensor  # (W, P, 3)
    fields: torch.Tensor | None = None  # (R, *obstacles.SHAPE) uint8: distance to the nearest surface, 255 = CAP
    dt: float = 0.01
    stride: int = 2
    field_cell: float = CELL  # m: the size of a cell of `fields`

    @property
    def device(self):
        return self.truth.device


class CatchEnv:
    """Many arms, each with a throw of its own. step() takes actions (n, 7) in [-1, 1]."""

    def __init__(self, throws: Throws, arm: Arm, shape: ArmShape, num_envs: int, sigma: str = "none", seed: int = 0,
                 cfg: PlanConfig = PlanConfig()):
        assert sigma in SIGMAS
        self.throws, self.n, self.sigma, self.device = throws, num_envs, sigma, throws.device
        self.arm = TorchArm(arm, shape, self.device)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.ready = torch.as_tensor(Q_READY, dtype=torch.float32, device=self.device)
        truth = throws.truth.cpu().numpy().astype(np.float64)
        velocity = np.gradient(truth, throws.dt, axis=1)
        steps = np.arange(truth.shape[1])
        chance = allowed(truth, velocity, cfg) & (steps >= 20) & (steps <= throws.end_step.cpu().numpy()[:, None])
        self.chance = torch.as_tensor(chance, device=self.device)  # (M, T) where the true ball can be caught
        self.velocity = torch.as_tensor(velocity, dtype=torch.float32, device=self.device)
        self.other = torch.randperm(len(truth), generator=self.rng, device=self.device)  # whose spreads "shuffled" shows
        n = num_envs
        self.throw = torch.zeros(n, dtype=torch.long, device=self.device)
        self.q, self.v = self.ready.repeat(n, 1), torch.zeros(n, 7, device=self.device)
        self.tick = torch.zeros(n, dtype=torch.long, device=self.device)  # control steps into the throw
        self.last_action = torch.zeros(n, 7, device=self.device)
        self.before = torch.zeros(n, 3, device=self.device)  # the ball relative to the mouth, a moment ago
        self.started = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.sub = round(CONTROL_DT / throws.dt)
        self.actor_dim = 7 + 7 + 12 + 3 * len(LEADS) * (1 if sigma == "none" else 2) + 2 + self.arm.segments + 7
        self.critic_dim = self.actor_dim + 3 * len(LEADS) + 1
        self.counts = {"episodes": 0, "caught": 0, "touched": 0, "blocked": 0}
        self.reset(torch.arange(n, device=self.device))

    def reset(self, which: torch.Tensor) -> None:
        if len(which):
            self.throw[which] = torch.randint(len(self.throws.truth), (len(which),), generator=self.rng, device=self.device)
            self.q[which], self.v[which] = self.ready, 0.0
            self.tick[which], self.last_action[which], self.started[which] = 0, 0.0, False

    def _ball(self, step: torch.Tensor) -> torch.Tensor:
        step = step.clamp(max=self.throws.truth.shape[1] - 1)
        return self.throws.truth[self.throw, step]

    def _clearance(self, mouth: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        """Each link's distance (n, segments) from the room and the floor, at most CAP."""
        centres = self.arm.spheres(mouth, origins)
        gap = (centres[..., 2] - self.arm.radius).clamp(max=CAP)
        if self.throws.fields is not None:
            index = ((centres - torch.as_tensor(ORIGIN, dtype=torch.float32, device=self.device)) / self.throws.field_cell).floor().long()
            limit = torch.tensor(self.throws.fields.shape[1:], device=self.device)
            inside = ((index >= 0) & (index < limit)).all(-1) & (self.throws.room[self.throw] >= 0)[:, None]
            index = torch.minimum(index.clamp(min=0), limit - 1)
            room = self.throws.room[self.throw].clamp(min=0)[:, None].expand(-1, index.shape[1])
            near = self.throws.fields[room, index[..., 0], index[..., 1], index[..., 2]].float() * (CAP / 255.0)
            gap = torch.minimum(gap, torch.where(inside, near, torch.full_like(near, CAP)) - self.arm.radius)
        out = torch.full((self.n, self.arm.segments), CAP, device=self.device)
        return out.scatter_reduce(1, self.arm.segment.expand(self.n, -1), gap, reduce="amin")

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the actor and the critic are shown: (n, actor_dim), (n, critic_dim)."""
        throws, dt = self.throws, self.throws.dt
        mouth, axis, origins = self.arm.kinematics(self.q)
        step = self.tick * self.sub
        now = step * dt
        first, count = throws.first[self.throw], throws.updates[self.throw]
        # The newest update made from what had been seen by now.
        seen = (throws.window_step[(first[:, None] + torch.arange(int(count.max()), device=self.device)).clamp(max=len(throws.window_step) - 1)]
                <= step[:, None]) & (torch.arange(int(count.max()), device=self.device) < count[:, None])
        newest = seen.sum(1) - 1
        ready = newest >= 0
        row = first + newest.clamp(min=0)
        since = now - throws.window_step[row] * dt
        mean, std = predicted_at(throws.mean[row].float(), throws.std[row].float(), since, dt, throws.stride)
        if self.sigma == "shuffled":
            other = self.other[self.throw]
            row = throws.first[other] + newest.clamp(min=0).clamp(max=throws.updates[other] - 1)
            _, std = predicted_at(throws.mean[row].float(), throws.std[row].float(), since, dt, throws.stride)
        time_left = (throws.end_step[self.throw] - step) * dt  # for the critic alone, with the true future
        actor = actor_obs(self.q, self.v, self.arm.speed, mouth, axis, self._ball(step), mean, std, ready, now,
                          self._clearance(mouth, origins), self.last_action, self.sigma)
        ahead = (step[:, None] + torch.round(torch.tensor(LEADS, device=self.device) / dt).long()).clamp(max=throws.truth.shape[1] - 1)
        future = throws.truth[self.throw[:, None], ahead] - mouth[:, None]
        return actor, torch.cat([actor, future.flatten(1), time_left[:, None]], dim=1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Advance every arm one action. Returns the reward (n,), which throws ended (n,), and counts."""
        arm, dt = self.arm, self.throws.dt
        action = action.clamp(-1.0, 1.0)
        caught = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        blocked, near_score = caught.clone(), torch.zeros(self.n, device=self.device)
        for sub in range(self.sub):
            change = (action * arm.speed - self.v).clamp(-arm.acceleration * dt, arm.acceleration * dt)
            self.v = self.v + change
            q = self.q + self.v * dt
            self.v = torch.where((q < arm.lower) | (q > arm.upper), torch.zeros_like(self.v), self.v)
            self.q = q.clamp(arm.lower, arm.upper)
            mouth, axis, origins = arm.kinematics(self.q)
            ball = self._ball(self.tick * self.sub + sub + 1)
            rel = ball - mouth
            depth_before, depth = (self.before * axis).sum(-1), (rel * axis).sum(-1)
            crossed = self.started & (depth_before > 0) & (depth <= 0) & ~caught & ~blocked
            share = (depth_before / (depth_before - depth).clamp(min=1e-6)).unsqueeze(-1)
            at = self.before + share * (rel - self.before)
            offset = (at - (at * axis).sum(-1, keepdim=True) * axis).norm(dim=-1)
            motion = rel - self.before
            cos = -(motion * axis).sum(-1) / motion.norm(dim=-1).clamp(min=1e-6)
            caught |= crossed & (offset <= CATCH_RADIUS) & (cos >= np.cos(np.radians(CATCH_CONE_DEG)))
            near_score = torch.maximum(near_score, (crossed & (offset < 0.4)).float() * torch.exp(-(offset / 0.1) ** 2) * cos.clamp(min=0) ** 2)
            # The ball against a link: no catch after that, as in the test.
            chain = torch.cat([torch.zeros(self.n, 1, 3, device=self.device), origins], dim=1)
            a, along = chain[:, :-1], chain[:, 1:] - chain[:, :-1]
            t = (((ball[:, None] - a) * along).sum(-1) / (along * along).sum(-1).clamp(min=1e-12)).clamp(0, 1)
            blocked |= ((ball[:, None] - a - t.unsqueeze(-1) * along).norm(dim=-1) < LINK_RADIUS + BALL_RADIUS).any(1) & ~caught
            self.before, self.started = rel, torch.ones_like(self.started)
        self.tick = self.tick + 1
        step = self.tick * self.sub
        gap = self._clearance(mouth, origins).min(1).values
        touched = gap < 0
        # Staying close to where the ball can really still be caught, with the cup facing it there.
        points = self.throws.truth[self.throw]
        open_ = self.chance[self.throw] & (torch.arange(points.shape[1], device=self.device) >= step[:, None])
        facing = -(self.velocity[self.throw] * axis[:, None]).sum(-1) / self.velocity[self.throw].norm(dim=-1).clamp(min=1e-3)
        closeness = torch.exp(-((points - mouth[:, None]).norm(dim=-1) / 0.4) ** 2) * (0.5 + 0.5 * facing.clamp(min=0))
        shaping = (closeness * open_).max(1).values
        reward = (0.03 * shaping + 3.0 * near_score + 10.0 * caught.float() - 5.0 * touched.float()
                  - 0.2 * ((NEAR - gap) / NEAR).clamp(0, 1) - 0.002 * ((action - self.last_action) ** 2).sum(-1))
        self.last_action = action
        over = step >= self.throws.end_step[self.throw]
        done = caught | touched | blocked | over
        self.counts["episodes"] += int(done.sum())
        for name, what in (("caught", caught), ("touched", touched), ("blocked", blocked & ~caught)):
            self.counts[name] += int(what.sum())
        self.reset(torch.nonzero(done).squeeze(1))
        return reward, done, self.counts


class ActorCritic(nn.Module):
    """Two small networks, as in the task this follows: the policy's mean action with one learned
    spread per joint, and the value. Inputs are scaled by running averages of what has been seen."""

    def __init__(self, actor_dim: int, critic_dim: int, hidden: tuple[int, ...] = (512, 256, 128)):
        super().__init__()

        def net(inputs: int, outputs: int) -> nn.Sequential:
            layers, width = [], inputs
            for h in hidden:
                layers += [nn.Linear(width, h), nn.ELU()]
                width = h
            return nn.Sequential(*layers, nn.Linear(width, outputs))

        self.actor, self.critic = net(actor_dim, 7), net(critic_dim, 1)
        self.log_std = nn.Parameter(torch.full((7,), math.log(SPREAD[1])))
        for name, size in (("actor", actor_dim), ("critic", critic_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_var", torch.ones(size))
        self.register_buffer("seen", torch.tensor(1e-4))

    @torch.no_grad()
    def update_scales(self, actor: torch.Tensor, critic: torch.Tensor) -> None:
        total = self.seen + len(actor)
        for name, batch in (("actor", actor), ("critic", critic)):
            mean, var = getattr(self, f"{name}_mean"), getattr(self, f"{name}_var")
            delta = batch.mean(0) - mean
            new_var = (var * self.seen + batch.var(0, unbiased=False) * len(batch) + delta**2 * self.seen * len(batch) / total) / total
            mean += delta * len(batch) / total
            var.copy_(new_var)
        self.seen.copy_(total)

    def mean_action(self, actor: torch.Tensor) -> torch.Tensor:
        return self.actor(((actor - self.actor_mean) / torch.sqrt(self.actor_var + 1e-8)).clamp(-10, 10))

    def value(self, critic: torch.Tensor) -> torch.Tensor:
        return self.critic(((critic - self.critic_mean) / torch.sqrt(self.critic_var + 1e-8)).clamp(-10, 10)).squeeze(-1)

    def spread(self) -> torch.Tensor:
        """The policy's spread per joint, kept within SPREAD (ppo_iteration holds the parameter there).
        An action is cut off at the joint's top speed, so past that more spread costs nothing and
        the reward for spread grows it without end: left alone it passed 1000 times the top speed."""
        return self.log_std.clamp(math.log(SPREAD[0]), math.log(SPREAD[1])).exp()

    def distribution(self, actor: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean_action(actor), self.spread())


@dataclass
class PPOConfig:
    steps: int = 48  # per arm, per iteration
    epochs: int = 5
    batches: int = 4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.003
    value_weight: float = 1.0
    learning_rate: float = 1e-3
    target_kl: float = 0.01  # the learning rate is turned down when a step moves the policy more than this, and up when less
    max_grad_norm: float = 1.0


def ppo_iteration(env: CatchEnv, model: ActorCritic, optimizer: torch.optim.Optimizer, cfg: PPOConfig, obs=None) -> tuple[dict, tuple]:
    """Collect cfg.steps actions from every arm and improve the policy on them. Returns what happened and the observations to carry on from."""
    n, device = env.n, env.device
    actor, critic = env.observe() if obs is None else obs
    store = {key: [] for key in ("actor", "critic", "action", "logp", "value", "reward", "done")}
    with torch.no_grad():
        for _ in range(cfg.steps):
            model.update_scales(actor, critic)
            dist = model.distribution(actor)
            action = dist.sample()
            reward, done, _ = env.step(action)
            for key, value in (("actor", actor), ("critic", critic), ("action", action), ("logp", dist.log_prob(action).sum(-1)),
                               ("value", model.value(critic)), ("reward", reward), ("done", done.float())):
                store[key].append(value)
            actor, critic = env.observe()
        last = model.value(critic)
        data = {key: torch.stack(value) for key, value in store.items()}
        advantage, running = torch.zeros_like(data["reward"]), torch.zeros(n, device=device)
        for t in reversed(range(cfg.steps)):
            after = last if t == cfg.steps - 1 else data["value"][t + 1]
            alive = 1.0 - data["done"][t]
            running = data["reward"][t] + cfg.gamma * after * alive - data["value"][t] + cfg.gamma * cfg.lam * alive * running
            advantage[t] = running
        returns = advantage + data["value"]
        flat = {key: value.flatten(0, 1) for key, value in data.items()}
        flat["advantage"], flat["returns"] = advantage.flatten(), returns.flatten()
    kls = []
    for _ in range(cfg.epochs):
        for index in torch.randperm(n * cfg.steps, device=device).chunk(cfg.batches):
            dist = model.distribution(flat["actor"][index])
            logp = dist.log_prob(flat["action"][index]).sum(-1)
            adv = flat["advantage"][index]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = (logp - flat["logp"][index]).exp()
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            value = model.value(flat["critic"][index])
            clipped = flat["value"][index] + (value - flat["value"][index]).clamp(-cfg.clip, cfg.clip)
            value_loss = torch.maximum((value - flat["returns"][index]) ** 2, (clipped - flat["returns"][index]) ** 2).mean()
            loss = policy_loss + cfg.value_weight * value_loss - cfg.entropy * dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                model.log_std.clamp_(math.log(SPREAD[0]), math.log(SPREAD[1]))
                kl = float((flat["logp"][index] - logp).mean())
            kls.append(kl)
            rate = optimizer.param_groups[0]["lr"]
            rate = max(1e-5, rate / 1.5) if kl > 2 * cfg.target_kl else min(1e-2, rate * 1.5) if 0 < kl < cfg.target_kl / 2 else rate
            for group in optimizer.param_groups:
                group["lr"] = rate
    return {"reward": float(data["reward"].mean()), "value_loss": float(value_loss.detach()), "kl": float(np.mean(kls)),
            "learning_rate": optimizer.param_groups[0]["lr"], "action_std": float(model.spread().detach().mean())}, (actor, critic)


def load_throws(path, device, limit: int = 0) -> Throws:
    """Training throws as scripts/build_ppo_throws.py writes them."""
    data = np.load(path)
    count = len(data["end_step"]) if not limit else min(limit, len(data["end_step"]))
    rows = int(data["first"][count - 1] + data["updates"][count - 1])
    tensor = lambda name, kind, stop: torch.as_tensor(data[name][:stop], dtype=kind, device=device)  # noqa: E731
    fields = torch.as_tensor(data["fields"], device=device) if "fields" in data.files and len(data["fields"]) else None
    return Throws(truth=tensor("truth", torch.float32, count), end_step=tensor("end_step", torch.long, count),
                  room=tensor("room", torch.long, count), first=tensor("first", torch.long, count),
                  updates=tensor("updates", torch.long, count), window_step=tensor("window_step", torch.long, rows),
                  mean=tensor("mean", torch.float16, rows), std=tensor("std", torch.float16, rows), fields=fields,
                  dt=float(data["dt"]), stride=int(data["stride"]), field_cell=CELL * int(data["field_cell"]) if "field_cell" in data.files else CELL)


class Policy:
    """A trained policy, for the catch test (episode.run_episode): asked every CONTROL_DT for the
    joint velocities, from the same things it was shown in training."""

    dt = CONTROL_DT

    def __init__(self, path, arm: Arm, shape: ArmShape):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.sigma, self.iteration = saved["sigma"], saved["iteration"]
        self.clock = saved.get("clock", CLOCKS[0])  # policies saved before the clock was changed were shown the time left
        self.model = ActorCritic(saved["actor_dim"], saved["critic_dim"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.arm, self.shape = TorchArm(arm, shape, "cpu"), shape
        self.other = None  # the throw before this one: whose spreads a "shuffled" policy is shown
        self.throw = None
        self.reset()

    def reset(self) -> None:
        self.last_action = torch.zeros(1, 7)
        self.other, self.throw = self.throw, None

    @torch.no_grad()
    def act(self, throw, update: int, now: float, q: np.ndarray, v: np.ndarray, ball: np.ndarray, shape: ArmShape, field) -> np.ndarray:
        """Joint velocities (7,) for the next CONTROL_DT. `update` is the newest prediction to have arrived (-1: none yet)."""
        self.throw = throw
        as_row = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]  # noqa: E731
        qt, vt = as_row(q), as_row(v)
        mouth, axis, _ = self.arm.kinematics(qt)
        centres = shape.spheres(np.asarray(q)[None])[0]
        gap = centres[:, 2] - shape.radius
        if field is not None:
            gap = np.minimum(gap, field.at(centres) - shape.radius)
        clearance = np.array([min(CAP, gap[shape.segment == s].min()) for s in range(self.arm.segments)])
        ready = torch.tensor([update >= 0])
        mean = std = torch.zeros(1, len(LEADS), 3)
        if update >= 0:
            since = torch.tensor([now - float(throw.window_step[update]) * throw.dt])
            source = throw if self.sigma != "shuffled" or self.other is None else self.other
            spread = source.std[min(update, len(source.std) - 1)]
            mean, std = predicted_at(as_row(throw.mean[update].astype(np.float32)), as_row(spread.astype(np.float32)), since, throw.dt, throw.stride)
        clock = torch.tensor([now if self.clock == "elapsed" else throw.end_step * throw.dt - now], dtype=torch.float32)
        obs = actor_obs(qt, vt, self.arm.speed, mouth, axis, as_row(ball), mean, std, ready, clock, as_row(clearance), self.last_action, self.sigma)
        self.shown = obs
        self.last_action = self.model.mean_action(obs).clamp(-1.0, 1.0)
        return (self.last_action[0] * self.arm.speed).numpy().astype(float)
