#!/bin/bash
# Score checkpoints of a run on every test set of the furnished datasets.
#
#   sbatch cluster/score_checkpoints.sbatch <run-name> [checkpoint files in the run's folder ...]
#
# With no files it scores every step_*.pt and snapshot_*.pt, and model.pt or latest.pt.
#SBATCH --job-name=furn-score
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --exclude=node4301
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
extra=()
if [ "$#" -gt 0 ]; then extra=(--checkpoints "$@"); fi
.venv/bin/python scripts/score_checkpoints.py --run "$name" \
  --data ${FURNISHED_DATA:-data/furnished} ${FURNISHED_HARD:-data/furnished_hard} "${extra[@]}"
