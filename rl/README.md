# RL catching

The catch tasks for [mjlab](https://github.com/mujocolab/mjlab), kept here so this repo has everything.
Nothing in the rest of the repo imports this folder, and mjlab is only needed to run it:
`rl/train.py` registers the tasks with mjlab at launch, so mjlab's own source needs no changes.

| File | What it is |
|---|---|
| `catch_task/env_cfg.py` | Robot, joint-speed action, pillar clearances, and a reach task (move the cup to sampled catch points) |
| `catch_task/ball_env_cfg.py` | The ball-catch task: observations, rewards, catch rule, throw supply |
| `catch_task/assets/` | Robot and cup model (meshes come from `assets/iiwa14`), reach-task targets |
| `train.py` | mjlab's training script with these tasks registered |
| `eval_catch.py` | Plays each throw of a fixed table once and reports the catch rate |
| `jobs/` | Slurm scripts for MIT Engaging |

## Throws

The ball task reads throws, and the predictor's outputs for them, from one of:

- `CATCH_STREAM=<dir>`: a folder that `gen_rl_stream.py` keeps refilling with new rooms and throws (training).
- `CATCH_TABLE=<file.npz>`: a fixed table from `gen_rl_table.py` (scoring).

Both are produced with `--oracle` (true path), `--cloud` (physics predictor) or `--checkpoint <model.pt>`.

## Run

From the repo root, with a Python that has mjlab installed:

```bash
# training, with a generator writing throws beside it
python gen_rl_stream.py --cloud --dir /tmp/throws &
CATCH_STREAM=/tmp/throws python rl/train.py Mjlab-Catch-Ball-Iiwa-Pillar --env.scene.num-envs 4096

# scoring on 3,577 held-out throws
python gen_rl_table.py --cloud --rooms 300 --per-room 12 --seed 777 --out tables/heldout_cloud.npz
CATCH_TABLE=tables/heldout_cloud.npz START_HOME=1 python rl/eval_catch.py <run dir>/model_9999.pt eval/cloud.npz
```

On Engaging: `PREDICTOR=cloud sbatch rl/jobs/engaging_stream.sh`, and `rl/jobs/engaging_eval.sh` for scoring.

## Known issues

- The arm is not reset between episodes, so training episodes start where the last one ended.
  `START_HOME=1` puts the arm at home for scoring.
- Joint speed is limited only on the position target; the arm itself overshoots the limits by about 20%.
- The ball replays a precomputed path, a catch is a geometric rule (no bounce-outs), and boards do not block the arm.
