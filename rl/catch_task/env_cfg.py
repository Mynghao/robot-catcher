"""Stage A: reach a real catch point around the pillar, on time, at real joint speeds.

Targets come from assets/targets.npz: points on sampled throws (position, cup axis, time left).
The action is a joint velocity, integrated into position targets and capped below the iiwa limits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import ViewerConfig

ASSETS = Path(__file__).parent / "assets"
JOINTS = tuple(f"j{i}" for i in range(1, 8))
Q_HOME = (0.0, 0.3, 0.0, -1.6, 0.0, -0.4, 0.0)
QD_LIMITS = (1.48, 1.48, 1.75, 1.31, 2.27, 2.36, 2.36)
TAU_LIMITS = (320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0)
SPEED_FRACTION = 0.95
PILLAR_XY = (0.60, 0.25)
PILLAR_RADIUS = 0.06
LINK_BODIES = ("link2", "link3", "link4", "link5", "link6", "link7", "cup")
CAPSULE_RADII = (0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.09)
CLEAR_MARGIN = 0.07
POS_SUCCESS = 0.05
AXIS_SUCCESS = 0.98


def _spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ASSETS / "iiwa_cup.xml"))


def _robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(
      joint_pos=dict(zip(JOINTS, Q_HOME)), joint_vel={".*": 0.0}
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(
        BuiltinPositionActuatorCfg(
          target_names_expr=(j,),
          stiffness=3000.0,
          damping=120.0,
          effort_limit=tau,
          armature=0.1,
        )
        for j, tau in zip(JOINTS, TAU_LIMITS)
      )
    ),
  )


class CatchCommand(CommandTerm):
  """One catch target per env, sampled from the table on reset."""

  def __init__(self, cfg: CatchCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    table = np.load(ASSETS / "targets.npz")
    self.table_p = torch.tensor(table["p"], device=self.device)
    self.table_z = torch.tensor(table["z"], device=self.device)
    self.table_t = torch.tensor(table["t"], device=self.device)
    self.p = torch.zeros(self.num_envs, 3, device=self.device)
    self.z = torch.zeros(self.num_envs, 3, device=self.device)
    self.t_catch = torch.ones(self.num_envs, device=self.device)
    self.robot = env.scene["robot"]
    self.site = self.robot.find_sites("cup_mouth")[0][0]
    self.bodies = self.robot.find_bodies(LINK_BODIES, preserve_order=True)[0]
    self.radii = torch.tensor(CAPSULE_RADII, device=self.device)
    self.pillar = torch.tensor(PILLAR_XY, device=self.device)
    self.qd_limit = torch.tensor(QD_LIMITS, device=self.device)
    for name in ("final_pos_error", "final_axis_cos", "success", "pillar_hit", "min_clearance"):
      self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self.p, self.z, self.t_left().unsqueeze(-1)], dim=-1)

  def t_left(self) -> torch.Tensor:
    return self.t_catch - self._env.episode_length_buf * self._env.step_dt

  def cup(self) -> tuple[torch.Tensor, torch.Tensor]:
    pos = self.robot.data.site_pos_w[:, self.site] - self._env.scene.env_origins
    quat = self.robot.data.site_quat_w[:, self.site]
    axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
    return pos, quat_apply(quat, axis)

  def clearances(self) -> torch.Tensor:
    origins = self._env.scene.env_origins[:, None, :2]
    pts = self.robot.data.body_link_pos_w[:, self.bodies, :2] - origins
    mouth = self.robot.data.site_pos_w[:, self.site, :2] - origins[:, 0]
    pts = torch.cat([pts, mouth[:, None]], dim=1)
    a, seg = pts[:, :-1], pts[:, 1:] - pts[:, :-1]
    s = ((self.pillar - a) * seg).sum(-1) / seg.square().sum(-1).clamp_min(1e-12)
    closest = a + s.clamp(0, 1).unsqueeze(-1) * seg
    return (closest - self.pillar).norm(dim=-1) - self.radii - PILLAR_RADIUS

  def _update_metrics(self) -> None:
    pos, axis = self.cup()
    done = self.t_left() <= 2 * self._env.step_dt  # metrics update after resets, so one step early
    err = (pos - self.p).norm(dim=-1)
    cos = (axis * self.z).sum(-1)
    clear = self.clearances().min(-1).values
    m = self.metrics
    m["final_pos_error"] = torch.where(done, err, m["final_pos_error"])
    m["final_axis_cos"] = torch.where(done, cos, m["final_axis_cos"])
    m["success"] = torch.where(
      done, ((err < POS_SUCCESS) & (cos > AXIS_SUCCESS)).float(), m["success"]
    )
    m["pillar_hit"] = torch.maximum(m["pillar_hit"], (clear < 0).float())
    m["min_clearance"] = clear

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    idx = torch.randint(len(self.table_t), (len(env_ids),), device=self.device)
    self.p[env_ids] = self.table_p[idx]
    self.z[env_ids] = self.table_z[idx]
    self.t_catch[env_ids] = self.table_t[idx]

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class CatchCommandCfg(CommandTermCfg):
  def build(self, env: ManagerBasedRlEnv) -> CatchCommand:
    return CatchCommand(self, env)


class JointSpeedAction(ActionTerm):
  """Action in [-1, 1] per joint = fraction of its speed limit, integrated into a position target."""

  def __init__(self, cfg: JointSpeedActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.ids = self._entity.find_joints(JOINTS, preserve_order=True)[0]
    self.speed = SPEED_FRACTION * torch.tensor(QD_LIMITS, device=self.device)
    self.limits = self._entity.data.joint_pos_limits[:, self.ids]
    self.home = self._entity.data.default_joint_pos[:, self.ids].clone()
    self.target = self.home.clone()
    self.raw = torch.zeros(self.num_envs, 7, device=self.device)
    # CATCH_HARD_LIMIT=1: keep the target within one step's travel of the actual joints, so the arm cannot
    # fall behind and then sprint past its speed limits to catch up.
    self.hard_limit = os.environ.get("CATCH_HARD_LIMIT") == "1"

  @property
  def action_dim(self) -> int:
    return 7

  @property
  def raw_action(self) -> torch.Tensor:
    return self.raw

  def process_actions(self, actions: torch.Tensor) -> None:
    self.raw[:] = actions
    step = actions.clamp(-1, 1) * self.speed * self._env.step_dt
    self.target = torch.minimum(
      torch.maximum(self.target + step, self.limits[..., 0]), self.limits[..., 1]
    )
    if self.hard_limit:
      q = self._entity.data.joint_pos[:, self.ids]
      reach = self.speed * self._env.step_dt
      self.target = torch.minimum(torch.maximum(self.target, q - reach), q + reach)

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(self.target, joint_ids=self.ids)

  def reset(self, env_ids=None) -> None:
    self.raw[env_ids] = 0.0
    self.target[env_ids] = self.home[env_ids]


@dataclass(kw_only=True)
class JointSpeedActionCfg(ActionTermCfg):
  def build(self, env: ManagerBasedRlEnv) -> JointSpeedAction:
    return JointSpeedAction(self, env)


def _cmd(env: ManagerBasedRlEnv) -> CatchCommand:
  return env.command_manager.get_term("catch")


def obs_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  c = _cmd(env)
  pos, axis = c.cup()
  return torch.cat([c.p - pos, c.p, c.z, axis, pos, c.t_left().unsqueeze(-1)], dim=-1)


def obs_clearance(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _cmd(env).clearances().clamp(max=0.5)


def _errors(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  c = _cmd(env)
  pos, axis = c.cup()
  return (pos - c.p).norm(dim=-1), (axis * c.z).sum(-1)


def rew_track(env: ManagerBasedRlEnv) -> torch.Tensor:
  err, cos = _errors(env)
  return torch.exp(-((err / 0.3) ** 2)) * (0.5 + 0.5 * cos.clamp_min(0))


def rew_catch(env: ManagerBasedRlEnv) -> torch.Tensor:
  err, cos = _errors(env)
  score = torch.exp(-((err / 0.08) ** 2)) * cos.clamp_min(0) ** 4
  return term_catch_time(env).float() * score


def rew_near_pillar(env: ManagerBasedRlEnv) -> torch.Tensor:
  return ((CLEAR_MARGIN - _cmd(env).clearances()).clamp_min(0) / CLEAR_MARGIN).sum(-1)


def term_catch_time(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _cmd(env).t_left() <= env.step_dt


def term_pillar_hit(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _cmd(env).clearances().min(-1).values < 0


def catch_reach_env_cfg() -> ManagerBasedRlEnvCfg:
  terms = {
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "target": ObservationTermCfg(func=obs_target),
    "clearance": ObservationTermCfg(func=obs_clearance),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": _robot_cfg()},
      num_envs=1,
      env_spacing=0.0,  # nothing collides, and this keeps env origins at the robots
    ),
    observations={
      "actor": ObservationGroupCfg(dict(terms), enable_corruption=False),
      "critic": ObservationGroupCfg(dict(terms), enable_corruption=False),
    },
    actions={"joint_speed": JointSpeedActionCfg(entity_name="robot")},
    commands={"catch": CatchCommandCfg(resampling_time_range=(1e6, 1e6))},
    events={},
    rewards={
      "track": RewardTermCfg(func=rew_track, weight=0.02),
      "catch": RewardTermCfg(func=rew_catch, weight=10.0),
      "near_pillar": RewardTermCfg(func=rew_near_pillar, weight=-0.2),
      "hit": RewardTermCfg(func=term_pillar_hit, weight=-5.0),
      "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.002),
    },
    terminations={
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
      "catch_time": TerminationTermCfg(func=term_catch_time),
      "pillar_hit": TerminationTermCfg(func=term_pillar_hit),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="link1",
      distance=3.0,
      elevation=-15.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=8,
      njmax=32,
      mujoco=MujocoCfg(timestep=0.002, iterations=5, ls_iterations=10),
    ),
    decimation=10,
    episode_length_s=1.4,
    scale_rewards_by_dt=False,
  )


def catch_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.003,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.995,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="iiwa_catch_reach",
    wandb_project="robot-catcher",
    save_interval=250,
    num_steps_per_env=48,
    max_iterations=50_000,
  )
