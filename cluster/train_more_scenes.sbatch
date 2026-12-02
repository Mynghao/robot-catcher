#!/bin/bash
# Generate a larger single-bounce dataset if it isn't there yet, train on it, then score the result
# on the original dataset's unseen scenes so it compares directly with earlier runs.
#
#   sbatch cluster/train_more_scenes.sbatch <run-name> <scenes> <steps> [extra train_trajectory.py options]
#SBATCH --job-name=bounce-big
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
scenes=$2
steps=$3
shift 3
data=data/bounce_e05_${scenes}scenes

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f "$data/manifest.json" ]; then
  # Seed 1, so no scene is shared with data/bounce_e05 (seed 0).
  .venv/bin/python scripts/generate_bounce_data.py --out "$data" --seed 1 --train-scenes "$scenes" --workers 8
fi
wandb_mode=auto
if ! curl -s -m 8 -o /dev/null https://api.forge.coreweave.com; then
  echo "W&B is not reachable from $(hostname): logging offline"
  wandb_mode=offline
fi
.venv/bin/python -u scripts/train_trajectory.py --data "$data" --split train --steps "$steps" --eval-every 3000 \
  --n-patches 256 --patch-centers density --use-normals --rooms-per-batch 16 --position-frequencies 8 --nll-beta 0.5 \
  --wandb "$wandb_mode" --wandb-group single_bounce --name "$name" "$@"
echo "== scored on the original dataset's unseen scenes"
.venv/bin/python scripts/evaluate_trajectory.py --run "$name" --data data/bounce_e05 --split test_rooms
