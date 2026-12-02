#!/bin/bash
# Train one catching policy with PPO (scripts/train_catch_ppo.py), on one GPU.
#
#   sbatch cluster/catch_ppo.sbatch <run-name> <sigma> [options ...]     # sigma: none, own or shuffled
#
# Writes outputs/catch/ppo/<run-name>. THROWS is the training file (scripts/build_ppo_throws.py).
# On the preemptable partition only, so it never takes one of the two GPUs the model's training
# chain needs; a job that is stopped starts again and carries on from its last saved policy.
#SBATCH --job-name=catch-ppo
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
sigma=$2
shift 2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -u scripts/train_catch_ppo.py --throws "${THROWS:-outputs/catch/ppo_throws.npz}" --sigma "$sigma" \
  --out "outputs/catch/ppo/$name" --resume --hours 7.6 "$@"
