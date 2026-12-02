#!/bin/bash
# A catch table's throws predicted by the point-cloud simulator instead of the model (scripts/build_sim_table.py).
#
#   sbatch cluster/sim_table.sbatch <model-table> <new-table> [--splits test_rooms ...] [--reach 1.0]
#
# ROOMS_DATA is the dataset the model's table was made from. CPU only; a shard already there is
# left alone. The catch test then runs on the new table as on any other:
#
#   sim=$(sbatch --parsable cluster/sim_table.sbatch rooms_v2_200k rooms_v2_200k_sim --splits test_rooms)
#   sbatch --dependency=afterok:$sim cluster/catch_eval.sbatch rooms_v2_200k_sim mean_commit mean tube sim
#SBATCH --job-name=sim-table
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-25
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
table=$1
out=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/build_sim_table.py --table "outputs/catch/$table" --out "outputs/catch/$out" \
  --data "${ROOMS_DATA:-data/rooms_v2}" --task "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" "$@"
