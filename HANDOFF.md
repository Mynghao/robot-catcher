# Handoff from the Mac session (2026-11-06)

- `robot-catcher`: branch `fumi/stage1`, commit `5cf31d4`. Pillar at (0.60, 0.25). Best so far: MPC, 9 of 15 clean catches. No `.venv` was copied; recreate with `uv venv --python 3.12 .venv` and install mujoco, numpy, matplotlib, imageio[ffmpeg], quadprog.
- `../stupid-mjlab-catch`: Stage A RL task in `src/mjlab/tasks/catch/` and `engaging_catch.sh`. It's a plain copy with no git history: on the Mac it's an uncommitted worktree, branch `fumi/catch-task`.
- Engaging: code in `~/orcd/scratch/robot-catcher-rl/mjlab`. The job uses `~/stupid-mjlab/.venv` read-only, because the lockfile's mujoco dev wheel returns 404.
- Smoke job `28130029` was still pending when this was written. The task is untested so far.
- Next: check the smoke job. Before the long run, replace `assets/targets.npz` (only 1,629 targets) with a bigger table, using `gen_targets.py`. Then launch about 5.75 h with `sbatch engaging_catch.sh`, wandb project `robot-catcher`.
- Then: evaluate on the same 15 throws against MPC, then Stage B (real ball). See `rl_plan.md`.
- `rsync` to Engaging fails because of shell startup noise; use tar over ssh. Never delete anything on the cluster without asking.
