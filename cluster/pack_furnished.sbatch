#!/bin/bash
# Join the shards of the furnished-room dataset into flat arrays. See generate_furnished.sbatch.
#SBATCH --job-name=furnish-pack
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out=$1
shift
.venv/bin/python -u scripts/generate_furnished.py --out "$out" --pack "$@"
