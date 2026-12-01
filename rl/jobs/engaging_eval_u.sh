#!/usr/bin/env bash
# Score the uncertainty runs on held-out throws (300 new rooms, seed 777), arm starting at home, speed cap on.
# The table comes from model A beta 0.5 and carries its spread (pred_std). Run from the repo root.
#SBATCH --job-name=eval-u
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
PY="${MJLAB_PY:-$HOME/stupid-mjlab/.venv/bin/python}"
R=logs/rsl_rl/iiwa_catch_ball
T=tables/heldout_learned_b05.npz
mkdir -p tables eval
[ -f $T ] || OMP_NUM_THREADS=1 PYTHONPATH="$PWD" "$PY" gen_rl_table.py \
  --checkpoint outputs/trajectory/s4obj_A_b0.5/model.pt --device cuda --rooms 300 --per-room 12 --seed 777 --out $T
score() {  # name checkpoint CATCH_* settings...
  n=$1 c=$2; shift 2
  env "$@" MUJOCO_GL=egl START_HOME=1 CATCH_HARD_LIMIT=1 CATCH_RESET_HOME=1 CATCH_TABLE=$T \
    "$PY" rl/eval_catch.py $R/$c eval/$n.npz 2>&1 | grep "^\[eval\]" | sed "s|^|$n |"
}
score u_base 2026-11-28_19-34-57_u_base_all/model_15749.pt CATCH_STD=0
score u_std 2026-11-28_19-35-00_u_std_all/model_15749.pt CATCH_STD=1
score u_std_move 2026-11-28_19-34-08_u_std_move_all/model_15000.pt CATCH_STD=1 CATCH_MOVE_COST=0.005
score u_std_lag 2026-11-28_19-34-16_u_std_lag_all/model_13749.pt CATCH_STD=1 CATCH_LAG=2
score u_std_conf 2026-11-28_19-34-03_u_std_conf_all/model_12499.pt CATCH_STD=1 CATCH_CONFIDENT=0.05
score u_std_all 2026-11-28_19-34-03_u_std_all_all/model_12750.pt CATCH_STD=1 CATCH_MOVE_COST=0.005 CATCH_LAG=2 CATCH_CONFIDENT=0.05
