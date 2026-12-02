#!/bin/bash
# Generate the furnished-room dataset on CPUs, as an array: each task makes 8 shards of 500 scenes.
# 100,000 training scenes plus test sets are 204 shards, so tasks 0-25. Then pack them:
#
#   jid=$(sbatch --parsable --array=0-25 cluster/generate_furnished.sbatch data/furnished)
#   sbatch --dependency=afterok:$jid cluster/pack_furnished.sbatch data/furnished
#SBATCH --job-name=furnish
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out=$1
shift
first=$((SLURM_ARRAY_TASK_ID * 8))
.venv/bin/python -u scripts/generate_furnished.py --out "$out" --shards "$first:$((first + 8))" --workers 3 "$@"
