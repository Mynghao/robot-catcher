#!/bin/bash
# Train the trajectory model on MIT Engaging, on one L40S GPU.
#
#   sbatch cluster/train_bounce.sbatch <run-name> [extra train_trajectory.py options]
#
# Run it from the project folder, after `uv sync` there. Example:
#   sbatch cluster/train_bounce.sbatch bounce_e05_residual --physics-residual
#SBATCH --job-name=bounce
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Log to W&B live if this node can reach it; otherwise save the log here for a later `wandb sync`.
wandb_mode=auto
if ! curl -s -m 8 -o /dev/null https://api.forge.coreweave.com; then
  echo "W&B is not reachable from $(hostname): logging offline"
  wandb_mode=offline
fi

.venv/bin/python -u scripts/train_trajectory.py --data data/bounce_e05 --split train --steps 20000 --eval-every 1000 \
  --n-patches 256 --patch-centers density --use-normals --rooms-per-batch 16 --position-frequencies 8 --nll-beta 0.5 \
  --wandb "$wandb_mode" --wandb-group single_bounce --name "$name" "$@"
