"""Stage B: catch a bouncing ball in stage 4 rooms, around the pillar, from predicted paths.

Throws and the predictor's outputs come from CATCH_STREAM, a folder that robot-catcher/gen_rl_stream.py keeps
refilling with new rooms and throws, or from CATCH_TABLE, one fixed file (for held-out scoring).
There is no ball body: a catch is the ball's path crossing the cup mouth's disc, inward, near head-on.
That skips bounce-outs and cup contact, so final numbers must come from robot-catcher's MuJoCo sim.
The policy picks its own catch point and time. Boards and walls don't block the arm.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_joints_by_offset
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse

from .env_cfg import (
  ASSETS,
  CatchCommand,
  catch_ppo_cfg,
  catch_reach_env_cfg,
  obs_clearance,
  rew_near_pillar,
  term_pillar_hit,
)

LEADS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6)
PRED_DT = 0.05
CATCH_RADIUS = 0.055  # cup inner radius 8 cm, ball radius 3.3 cm: allows a slight rim touch
CATCH_COS = 0.7  # cup axis within 45 deg of the incoming ball
NEAR = 0.4
REACH_MIN, REACH_MAX, MIN_Z = 0.35, 0.95, 0.25
SHOULDER = (0.0, 0.0, 0.36)
FLOOR_MARGIN = 0.1
BUFFER_SHARDS = 16  # throws kept on the GPU at once; the oldest are replaced by new ones
REFRESH_STEPS = 50


class BallCommand(CatchCommand):
  """Replays one throw per env and detects catches. Each env holds its own copy of its throw."""

  def __init__(self, cfg: BallCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.stream = os.environ.get("CATCH_STREAM")
    # CATCH_STD=1: the policy also sees the predictor's own standard deviation (tables with pred_std only).
    self.use_std = os.environ.get("CATCH_STD") == "1"
    self.keys = ("pos", "obs", "pred", "pred_std") if self.use_std else ("pos", "obs", "pred")
    # CATCH_LAG=k: the policy sees the ball, and the predictions, k steps (20 ms each) late, as from a camera.
    self.lag = int(os.environ.get("CATCH_LAG", "0"))
    self.shards: dict[str, dict[str, torch.Tensor]] = {}
    self.serials: dict[str, int] = {}
    self.buffer: dict[str, torch.Tensor] = {}
    self.new_throws = 0
    if self.stream:
      while len(list(Path(self.stream).glob("shard_*.npz"))) < BUFFER_SHARDS:
        time.sleep(2.0)
      self.refresh()
    else:
      table = np.load(os.environ.get("CATCH_TABLE", ASSETS / "rl_table.npz"))
      self.buffer = {k: torch.tensor(table[k], device=self.device) for k in self.keys}
      self.upd_t = torch.tensor(table["upd_t"], device=self.device)
    n, dev = self.num_envs, self.device
    for k in self.keys:
      setattr(self, k, self.buffer[k][torch.zeros(n, dtype=torch.long, device=dev)])
    self.steps = self.pos.shape[1]
    self.vel = torch.zeros_like(self.pos)
    self.reachable = torch.zeros(n, self.steps, dtype=torch.bool, device=dev)
    self.step_times = torch.arange(self.steps, device=dev)
    self.leads = torch.tensor(LEADS, device=dev)
    self.idx = torch.arange(n, device=dev)
    self.prev_rel = torch.zeros(n, 3, device=dev)
    self.have_prev = torch.zeros(n, dtype=torch.bool, device=dev)
    self.caught = torch.zeros(n, dtype=torch.bool, device=dev)
    self.near_score = torch.zeros(n, device=dev)
    self.last_tick = -1
    self.metrics.clear()
    for name in ("caught", "pillar_hit", "crossed_near", "new_throws"):
      self.metrics[name] = torch.zeros(n, device=dev)

  def refresh(self) -> None:
    """Load shards that are new since the last look. Full shards replace the buffer's oldest content."""
    for path in sorted(Path(self.stream).glob("shard_*.npz")):
      stamp = path.stat().st_mtime_ns
      if self.serials.get(path.name) == stamp:
        continue
      with np.load(path) as f:
        new = {k: torch.tensor(f[k], device=self.device) for k in self.keys}
        self.upd_t = torch.tensor(f["upd_t"], device=self.device)
      self.serials[path.name] = stamp
      self.new_throws += len(new["pos"])
      self.shards[path.name] = new
    self.buffer = {k: torch.cat([s[k] for s in self.shards.values()]) for k in self.keys}

  def k(self) -> torch.Tensor:
    return self._env.episode_length_buf.clamp(max=self.steps - 1)

  def t_left(self) -> torch.Tensor:
    return (self.steps - self._env.episode_length_buf) * self._env.step_dt

  def ball(self, table: torch.Tensor) -> torch.Tensor:
    return table[self.idx, self.k()]

  def observed(self) -> torch.Tensor:
    """The noisy ball position as the policy sees it, CATCH_LAG steps late."""
    return self.obs[self.idx, (self.k() - self.lag).clamp(min=0)]

  def predicted(self, table: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted ball positions (N, L, 3) at now + LEADS, and whether a prediction exists yet.

    table: another array shaped like pred to read the same way, such as pred_std."""
    t = self._env.episode_length_buf * self._env.step_dt
    # An update is seen CATCH_LAG steps after it is made; lead times stay relative to now.
    j = torch.searchsorted(self.upd_t, t - self.lag * self._env.step_dt + 1e-4, right=True) - 1
    ready = j >= 0
    j = j.clamp(0, len(self.upd_t) - 1)
    P = (self.pred if table is None else table)[self.idx, j]
    x = ((t - self.upd_t[j])[:, None] + self.leads) / PRED_DT - 1.0
    x = x.clamp(0, P.shape[1] - 1)
    lo = x.floor().long().clamp(max=P.shape[1] - 2)
    w = (x - lo).unsqueeze(-1)
    take = lambda i: P.gather(1, i.unsqueeze(-1).expand(-1, -1, 3))
    out = take(lo) * (1 - w) + take(lo + 1) * w
    return out * ready[:, None, None], ready

  def tick(self) -> None:
    """Detect mouth crossings. Runs once per env step, before terminations and rewards."""
    if self.last_tick == self._env.common_step_counter:
      return
    self.last_tick = self._env.common_step_counter
    if self.stream and self.last_tick % REFRESH_STEPS == 0:
      self.refresh()
    pos, axis = self.cup()
    quat = self.robot.data.site_quat_w[:, self.site]
    rel = quat_apply_inverse(quat, self.ball(self.pos) - pos)
    prev = self.prev_rel
    crossed = self.have_prev & (prev[:, 2] > 0) & (rel[:, 2] <= 0)
    f = prev[:, 2] / (prev[:, 2] - rel[:, 2]).clamp_min(1e-6)
    lateral = (prev[:, :2] + f.unsqueeze(-1) * (rel[:, :2] - prev[:, :2])).norm(dim=-1)
    # Motion relative to the cup, so a moving cup is handled too.
    motion = rel - prev
    cos = -motion[:, 2] / motion.norm(dim=-1).clamp_min(1e-6)
    self.caught = crossed & (lateral < CATCH_RADIUS) & (cos > CATCH_COS)
    near = crossed & (lateral < NEAR)
    self.near_score = near.float() * torch.exp(-((lateral / 0.1) ** 2)) * cos.clamp_min(0) ** 2
    self.prev_rel = rel
    self.have_prev[:] = True
    m = self.metrics
    m["caught"] = torch.maximum(m["caught"], self.caught.float())
    m["new_throws"][:] = self.new_throws
    m["crossed_near"] = torch.maximum(m["crossed_near"], near.float())
    m["pillar_hit"] = torch.maximum(m["pillar_hit"], (self.clearances().min(-1).values < 0).float())

  def shaping(self) -> torch.Tensor:
    """Best future true catch point: close to the cup, and the cup facing the ball there."""
    pos, axis = self.cup()
    P, V = self.pos[self.idx], self.vel[self.idx]
    ok = self.reachable[self.idx] & (self.step_times[None] >= self.k()[:, None])
    dist = (P - pos[:, None]).norm(dim=-1)
    facing = -(V * axis[:, None]).sum(-1) / V.norm(dim=-1).clamp_min(1e-3)
    score = torch.exp(-((dist / 0.4) ** 2)) * (0.5 + 0.5 * facing.clamp_min(0))
    return (score * ok).max(dim=1).values

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    pick = torch.randint(len(self.buffer["pos"]), (len(env_ids),), device=self.device)
    for k in self.keys:
      getattr(self, k)[env_ids] = self.buffer[k][pick]
    pos = self.pos[env_ids]
    vel = torch.zeros_like(pos)
    vel[:, :-1] = (pos[:, 1:] - pos[:, :-1]) / self._env.step_dt
    self.vel[env_ids] = vel
    # Privileged, for shaping only: where the true ball can physically be caught.
    d = (pos - torch.tensor(SHOULDER, device=self.device)).norm(dim=-1)
    self.reachable[env_ids] = (d > REACH_MIN) & (d < REACH_MAX) & (pos[..., 2] > MIN_Z) & (
      (pos[..., :2] - self.pillar).norm(dim=-1) > 0.06 + 0.09
    )
    self.have_prev[env_ids] = False
    self.caught[env_ids] = False
    self.near_score[env_ids] = 0.0


@dataclass(kw_only=True)
class BallCommandCfg(CommandTermCfg):
  def build(self, env: ManagerBasedRlEnv) -> BallCommand:
    return BallCommand(self, env)


def _cmd(env: ManagerBasedRlEnv) -> BallCommand:
  return env.command_manager.get_term("catch")


def obs_ball(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  pos, axis = c.cup()
  path, ready = c.predicted()
  rel = (path - pos[:, None]) * ready[:, None, None]
  ball = c.observed()
  parts = [pos, axis, ball, ball - pos, rel.flatten(1), ready.float().unsqueeze(-1), c.t_left().unsqueeze(-1)]
  if c.use_std:
    std, _ = c.predicted(c.pred_std)
    # log10 of the deviation in metres, so 1 cm and 30 cm are both readable; 0 before the first prediction.
    parts.append((torch.log10(std.clamp_min(1e-3)) * ready[:, None, None]).flatten(1))
  return torch.cat(parts, dim=-1)


def obs_true_future(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Critic only: the true path at the same lead times."""
  c = _cmd(env)
  pos, _ = c.cup()
  k = (c.k()[:, None] + torch.round(c.leads / env.step_dt).long()).clamp(max=c.steps - 1)
  return (c.pos[c.idx].gather(1, k.unsqueeze(-1).expand(-1, -1, 3)) - pos[:, None]).flatten(1)


def rew_shaping(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _cmd(env).shaping()


def rew_near(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  c.tick()
  return c.near_score


def term_caught(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  c.tick()
  return c.caught


def term_throw_over(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  ahead = c.reachable[c.idx] & (c.step_times[None] + 3 >= c.k()[:, None])
  return ~ahead.any(dim=1) | (env.episode_length_buf >= c.steps - 1)


def rew_overspeed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How far joints go past their speed limits, as fractions of the limit, summed."""
  c = _cmd(env)
  return (c.robot.data.joint_vel[:, :7].abs() / c.qd_limit - 1).clamp_min(0).sum(-1)


def rew_move(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint speeds squared, as fractions of their limits: a cost on moving, so committing early costs something."""
  c = _cmd(env)
  return (c.robot.data.joint_vel[:, :7] / c.qd_limit).square().sum(-1)


def rew_confident(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Cup near the predicted path, counted in proportion to the prediction's confidence there.

  Uses only what the policy sees. A confident prediction makes being off it costly; an unsure one doesn't."""
  c = _cmd(env)
  pos, _ = c.cup()
  path, ready = c.predicted()
  std, _ = c.predicted(c.pred_std)
  close = torch.exp(-(((path - pos[:, None]).norm(dim=-1) / 0.2) ** 2))
  trust = 1.0 / (1.0 + (std.norm(dim=-1) / 0.05) ** 2)
  return (close * trust).max(dim=1).values * ready


def rew_floor(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  z = torch.minimum(c.robot.data.body_link_pos_w[:, c.bodies, 2].min(-1).values, c.cup()[0][:, 2])
  return ((FLOOR_MARGIN - z) / FLOOR_MARGIN).clamp(0, 1)


def catch_ball_env_cfg() -> ManagerBasedRlEnvCfg:
  cfg = catch_reach_env_cfg()
  actor = {
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "ball": ObservationTermCfg(func=obs_ball),
    "clearance": ObservationTermCfg(func=obs_clearance),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic = dict(actor, true_future=ObservationTermCfg(func=obs_true_future))
  cfg.observations = {
    "actor": ObservationGroupCfg(actor, enable_corruption=False),
    "critic": ObservationGroupCfg(critic, enable_corruption=False),
  }
  cfg.commands = {"catch": BallCommandCfg(resampling_time_range=(1e6, 1e6))}
  cfg.rewards = {
    "shaping": RewardTermCfg(func=rew_shaping, weight=0.03),
    "near": RewardTermCfg(func=rew_near, weight=3.0),
    "caught": RewardTermCfg(func=term_caught, weight=10.0),
    "near_pillar": RewardTermCfg(func=rew_near_pillar, weight=-0.2),
    "hit": RewardTermCfg(func=term_pillar_hit, weight=-5.0),
    "floor": RewardTermCfg(func=rew_floor, weight=-0.2),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.002),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "caught": TerminationTermCfg(func=term_caught),
    "pillar_hit": TerminationTermCfg(func=term_pillar_hit),
    "throw_over": TerminationTermCfg(func=term_throw_over),
  }
  cfg.episode_length_s = 2.0
  # Options for the uncertainty study, all off unless set.
  if os.environ.get("CATCH_RESET_HOME") == "1":
    cfg.events = {"home": EventTermCfg(func=reset_joints_by_offset, mode="reset",
                                       params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)})}
  if os.environ.get("CATCH_HARD_LIMIT") == "1":
    cfg.rewards["overspeed"] = RewardTermCfg(func=rew_overspeed, weight=-1.0)
  if float(os.environ.get("CATCH_MOVE_COST", "0")) > 0:
    cfg.rewards["move"] = RewardTermCfg(func=rew_move, weight=-float(os.environ["CATCH_MOVE_COST"]))
  if float(os.environ.get("CATCH_CONFIDENT", "0")) > 0:
    cfg.rewards["confident"] = RewardTermCfg(func=rew_confident, weight=float(os.environ["CATCH_CONFIDENT"]))
  return cfg


def catch_ball_ppo_cfg():
  cfg = catch_ppo_cfg()
  cfg.experiment_name = "iiwa_catch_ball"
  return cfg
