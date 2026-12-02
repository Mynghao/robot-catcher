#!/bin/bash
# What a trained model predicts along held-out throws, for the catch test (scripts/build_catch_table.py).
#
#   sbatch cluster/catch_table.sbatch <table-name> [options for build_catch_table.py ...]
#
# The table goes to outputs/catch/<table-name>. Set CHECKPOINT to a file to use weights other than the
# run's latest.pt (copy latest.pt first if the run is still training, so every task reads the same
# weights), RUN for another run and SPLITS for other test sets. The array's tasks share out the
# shards; a shard already written is left alone, so a job that was stopped carries on where it was.
#
# One GPU of any kind per task (L40S alone had over a thousand jobs waiting on 2026-12-01), on the
# preemptable partition only: it does not count against the two GPUs a user may hold on
# mit_normal_gpu, which the training chain needs. node4301's GPUs do not start under this torch.
#SBATCH --job-name=catch-table
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --exclude=node4301
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-1
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift
run=${RUN:-rooms_v2}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
extra=()
[ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ] && extra+=(--benchmark)
.venv/bin/python scripts/build_catch_table.py --run "$run" --checkpoint "${CHECKPOINT:-latest.pt}" --data "${ROOMS_DATA:-data/rooms_v2}" \
  --splits ${SPLITS:-test_rooms test_objects:600 test_cluttered:600 test_models:400 test_materials:400} \
  --out "outputs/catch/$name" --task "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" "${extra[@]}" "$@"
