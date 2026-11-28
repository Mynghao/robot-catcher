#!/usr/bin/env bash
# Score trained policies on held-out throws (300 new rooms, seed 777), each with its own predictor's table.
# Run from the repo root:  ORACLE=<run dir> CLOUD=<run dir> LEARNED=<run dir> sbatch rl/jobs/engaging_eval.sh
#SBATCH --job-name=rl-eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
PY="${MJLAB_PY:-$HOME/stupid-mjlab/.venv/bin/python}"
mkdir -p tables eval
declare -A ARGS=([oracle]="--oracle" [cloud]="--cloud"
                 [learned]="--checkpoint ${CHECKPOINT:-outputs/trajectory/s4obj_A/model.pt} --device cuda")
declare -A RUN=([oracle]="${ORACLE:-}" [cloud]="${CLOUD:-}" [learned]="${LEARNED:-}")
for p in oracle cloud learned; do
  [ -n "${RUN[$p]}" ] || continue
  [ -f tables/heldout_$p.npz ] || OMP_NUM_THREADS=1 PYTHONPATH="$PWD" "$PY" gen_rl_table.py ${ARGS[$p]} \
      --rooms 300 --per-room 12 --seed 777 --out tables/heldout_$p.npz
  # START_HOME=1: each throw starts with the arm at home, as the classical controllers do.
  MUJOCO_GL=egl START_HOME=1 CATCH_TABLE=tables/heldout_$p.npz "$PY" rl/eval_catch.py \
      "${RUN[$p]}/model_9999.pt" eval/$p.npz
done
