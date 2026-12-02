#!/bin/bash
# Generate a second-version dataset (catcher/trajectory/rooms.py) on CPUs, as an array: each task
# makes one shard of 500 scenes. 100,000 training scenes plus seven test sets of 500 are 207
# shards, so tasks 0-206. Then pack them:
#
#   jid=$(sbatch --parsable --array=0-206%48 cluster/generate_rooms.sbatch data/rooms_v2 --library data/object_library)
#   sbatch --dependency=afterok:$jid cluster/pack_furnished.sbatch data/rooms_v2 --library data/object_library
#
# Options after the folder go to scripts/generate_furnished.py, and must be the same for both.
# A task that is preempted starts again; a shard is written whole or not at all, and one already there is skipped.
#SBATCH --job-name=rooms
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out=$1
shift
.venv/bin/python -u scripts/generate_furnished.py --out "$out" --shards "$SLURM_ARRAY_TASK_ID:$((SLURM_ARRAY_TASK_ID + 1))" --workers 4 "$@"
