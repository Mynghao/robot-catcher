#!/bin/bash
# Generate the long-clip dataset on CPUs: 3,000 training scenes with 40 clips each, by default.
#
#   sbatch cluster/generate_long_clips.sbatch [extra generate_long_clips.py options]
#SBATCH --job-name=long-data
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -u scripts/generate_long_clips.py --out data/long_e05 --seed 1 --workers 8 "$@"
