"""The catch tasks, registered with mjlab when this package is imported (see rl/train.py).

A checkout of mjlab that already has its own copy of these tasks keeps that copy.
"""
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import list_tasks, register_mjlab_task

from .ball_env_cfg import catch_ball_env_cfg, catch_ball_ppo_cfg
from .env_cfg import catch_ppo_cfg, catch_reach_env_cfg

TASKS = {
  "Mjlab-Catch-Reach-Iiwa-Pillar": (catch_reach_env_cfg, catch_ppo_cfg),
  "Mjlab-Catch-Ball-Iiwa-Pillar": (catch_ball_env_cfg, catch_ball_ppo_cfg),
}

for task_id, (env_cfg, rl_cfg) in TASKS.items():
  if task_id not in list_tasks():
    register_mjlab_task(task_id=task_id, env_cfg=env_cfg(), play_env_cfg=env_cfg(), rl_cfg=rl_cfg(),
                        runner_cls=ManipulationOnPolicyRunner)
