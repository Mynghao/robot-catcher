#!/bin/bash
# The same training as train_rooms.sbatch, on the CSAIL cluster: one whole node of the group's H200s
# (8 GPUs) at low priority, so it queues behind the group's other jobs.
#
#   cd /data/scratch-oc40/minghao/robot-catcher
#   SCHEDULE_STEPS=200000 sbatch cluster/train_rooms_csail.sbatch <run-name> 300000
#
# The step is the one the two-GPU jobs take: 8 GPUs x 128 windows from 16 rooms each is the same
# 1,024 windows from 128 rooms as 2 GPUs x 512 from 64. For another number of GPUs give --gres and
# PER_GPU (windows on each) to sbatch; rooms on each are PER_GPU / 8.
#
# The home folder here is on AFS, which a batch job may not be able to write, so everything the job
# writes (caches, W&B files) is pointed into this folder. A job cannot see the home folder at all, so
# the W&B login made there is of no use to it: for online logging keep a copy of ~/.netrc, readable
# by you alone, at .tools/wandb.netrc. Without it the run is saved offline under
# outputs/trajectory/<run-name>/wandb for a later `wandb sync`.
#
# Eight processes share the job's CPUs, so each is held to a few threads: left alone, every one
# starts a thread per CPU and they get in each other's way.
#SBATCH --job-name=rooms-train
#SBATCH --partition=vision-he-h200
#SBATCH --account=vision-he
#SBATCH --qos=vision-he-low
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=640G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
steps=$2
shift 2
per_gpu=${PER_GPU:-128}
export WANT_GPUS=${WANT_GPUS:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
export TIME_BUDGET=${TIME_BUDGET:-11.4}
cache=$PWD/.tools/job-cache
mkdir -p "$cache"
export XDG_CACHE_HOME=$cache XDG_CONFIG_HOME=$cache/config MPLCONFIGDIR=$cache/matplotlib TORCH_HOME=$cache/torch
export WANDB_CACHE_DIR=$cache/wandb WANDB_DATA_DIR=$cache/wandb-data
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
[ -e .tools/wandb.netrc ] && export NETRC=$PWD/.tools/wandb.netrc
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
exec bash cluster/train_rooms.sbatch "$name" "$steps" --batch-size "$per_gpu" --rooms-per-batch $((per_gpu / 8)) "$@"
