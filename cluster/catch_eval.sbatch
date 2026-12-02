#!/bin/bash
# The catch test: every throw of a prediction table under each way of planning (scripts/run_catch_eval.py).
#
#   sbatch cluster/catch_eval.sbatch <table-name> [methods ...]      # "all" by default; or "main", or names
#
# CPU only, one core per task. Results already written are left alone, so it can be run again after
# a stop, or with more methods. To start it when the table is done:
#
#   table=$(sbatch --parsable cluster/catch_table.sbatch <table-name>)
#   sbatch --dependency=afterok:$table cluster/catch_eval.sbatch <table-name>
#SBATCH --job-name=catch-eval
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-23
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/run_catch_eval.py --table "outputs/catch/$name" --methods "${@:-all}" \
  --task "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
