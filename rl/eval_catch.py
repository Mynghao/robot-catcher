"""Score a trained catch policy on a fixed table: each env plays one throw of CATCH_TABLE, in order, once.

  CATCH_TABLE=tables/heldout_cloud.npz START_HOME=1 python rl/eval_catch.py model_9999.pt [out.npz]
"""
import sys
from dataclasses import asdict

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from catch_task import ball_env_cfg as B  # noqa: E402  also registers the tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Catch-Ball-Iiwa-Pillar"
_orig = B.BallCommand._resample_command


def _in_order(self, env_ids):
    """First throw of env i is table row i; later episodes don't count."""
    real = torch.randint
    B.torch.randint = lambda high, size, device=None: env_ids % high
    try:
        _orig(self, env_ids)
    finally:
        B.torch.randint = real


B.BallCommand._resample_command = _in_order
_tick = B.BallCommand.tick


def _tick_logged(self):
    """Also remember catches and pillar hits of each env's first episode."""
    fresh = self.last_tick != self._env.common_step_counter
    _tick(self)
    if fresh and hasattr(self, "live"):
        self.ev_c |= self.live & self.caught
        self.ev_h |= self.live & (self.clearances().min(-1).values < 0)


B.BallCommand.tick = _tick_logged


def main():
    ckpt = sys.argv[1]
    n = len(np.load(B.os.environ["CATCH_TABLE"])["pos"])
    env_cfg, agent_cfg = load_env_cfg(TASK), load_rl_cfg(TASK)
    env_cfg.scene.num_envs = n
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0"), clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device="cuda:0")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    cmd = env.unwrapped.command_manager.get_term("catch")
    # The task has no reset event, so a fresh env starts with every joint at 0 (arm straight up), not at home
    # as the classical controllers do. Put the arm at home, at rest, and let the observations see it.
    if B.os.environ.get("START_HOME"):
        home = cmd.robot.data.default_joint_pos.clone()
        cmd.robot.write_joint_state_to_sim(home, torch.zeros_like(home))
        env.unwrapped.sim.forward()
        env.unwrapped.action_manager.reset()
        obs = env.get_observations()
    else:
        obs = env.get_observations()
    cmd.live = torch.ones(n, dtype=torch.bool, device="cuda:0")
    cmd.ev_c, cmd.ev_h = torch.zeros_like(cmd.live), torch.zeros_like(cmd.live)
    joints, mouths, ends = [], [], torch.full((n,), -1, dtype=torch.long, device="cuda:0")
    with torch.inference_mode():
        for step in range(env.unwrapped.max_episode_length + 5):
            joints.append(cmd.robot.data.joint_pos[:, :7].cpu().numpy().astype(np.float32))
            mouths.append(cmd.cup()[0].cpu().numpy().astype(np.float32))
            obs, _, dones, _ = env.step(policy(obs))
            ends[cmd.live & dones.bool()] = step + 1
            cmd.live &= ~dones.bool()
            if not cmd.live.any():
                break
    c, h = cmd.ev_c.cpu().numpy(), cmd.ev_h.cpu().numpy()
    print(f"[eval] {ckpt}: caught {c.mean():.4f} ({c.sum()}/{n}), pillar hit {h.mean():.4f}", flush=True)
    if len(sys.argv) > 2:
        # joints[k] is the arm before step k of the first episode; frames from ends onward belong to the next one.
        np.savez(sys.argv[2], caught=c, hit=h, joints=np.stack(joints, 1), mouths=np.stack(mouths, 1), ends=ends.cpu().numpy(),
                 dt=env.unwrapped.step_dt, names=np.array(cmd.robot.joint_names[:7]))


if __name__ == "__main__":
    main()
