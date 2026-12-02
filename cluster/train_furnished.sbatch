#!/bin/bash
# Train the large model on furnished rooms, on two H200 GPUs. A job may run 6 hours at most, so
# training is a chain of jobs: each carries on from the last checkpoint and stops itself in time.
#
#   first=$(sbatch --parsable cluster/train_furnished.sbatch <run-name> <steps>)
#   sbatch --dependency=afterany:$first cluster/train_furnished.sbatch <run-name> <steps>   # and so on
#
# A job that finds the run finished exits at once. Options after <steps> go to train_trajectory.py.
#SBATCH --job-name=furnished
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
steps=$2
shift 2
data=${FURNISHED_DATA:-data/furnished}
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
wandb_mode=auto
if ! curl -s -m 8 -o /dev/null https://api.forge.coreweave.com; then
  echo "W&B is not reachable from $(hostname): logging offline"
  wandb_mode=offline
fi
# The horizon grows from 0.5 s to 3 s between 5% and 45% of training.
.venv/bin/torchrun --nproc_per_node="$gpus" --master-port $((20000 + SLURM_JOB_ID % 20000)) scripts/train_trajectory.py --data "$data" --split train --steps "$steps" \
  --resume --time-budget "${TIME_BUDGET:-5.4}" --amp --eval-every 5000 --checkpoint-every 1000 --final-windows 4096 \
  --print-every 500 \
  --history-sampling clip --time-frequencies 8 --max-history 0 --future-chunks 60 \
  --horizon-start 10 --horizon-ramp-start $((steps / 20)) --horizon-ramp-end $((steps * 9 / 20)) \
  --n-patches 512 --patch-centers density --use-normals --position-frequencies 8 --nll-beta 0.5 \
  --d-model 512 --n-heads 8 --decoder-layers 12 --wall-layers 6 --point-hidden 128 \
  --batch-size 512 --rooms-per-batch 64 --lr 2e-4 --lr-warmup 2000 \
  --wandb "$wandb_mode" --wandb-group furnished --name "$name" "$@"
