#!/bin/bash
# What the arm can run into in each room of a catch test's table (scripts/build_catch_obstacles.py).
#
#   sbatch cluster/catch_obstacles.sbatch <table-name> [--splits test_rooms ...]
#
# Run after the table is built and before cluster/catch_eval.sbatch, which then records whether
# the arm touched the room. ROOMS_DATA is the dataset the table was made from. CPU only.
#SBATCH --job-name=catch-rooms
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/build_catch_obstacles.py --table "outputs/catch/$name" --data "${ROOMS_DATA:-data/rooms_v2}" \
  --task "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" "$@"
