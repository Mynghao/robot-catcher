#!/bin/bash
# Train on long, many-bounce clips: the model sees everything since a clip began, and the horizon
# it predicts grows from 0.5 s to 3 s. Generate the data first with cluster/generate_long_clips.sbatch.
#
#   sbatch cluster/train_long_clips.sbatch <run-name> <steps> [extra train_trajectory.py options]
#SBATCH --job-name=long
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:30:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
steps=$2
shift 2
data=data/long_e05

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
wandb_mode=auto
if ! curl -s -m 8 -o /dev/null https://api.forge.coreweave.com; then
  echo "W&B is not reachable from $(hostname): logging offline"
  wandb_mode=offline
fi
.venv/bin/python -u scripts/train_trajectory.py --data "$data" --split train --steps "$steps" --eval-every 3000 \
  --history-sampling clip --time-frequencies 8 --max-history 0 --future-chunks 60 \
  --horizon-start 10 --horizon-ramp-start 5000 --horizon-ramp-end 30000 \
  --n-patches 256 --patch-centers density --use-normals --rooms-per-batch 16 --position-frequencies 8 --nll-beta 0.5 \
  --wandb "$wandb_mode" --wandb-group long_clips --name "$name" "$@"
