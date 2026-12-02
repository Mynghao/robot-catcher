#!/bin/bash
# Write up a catch test (scripts/report_catch.py): outputs/catch/<table-name>/report.md and report.json.
#
#   sbatch --dependency=afterany:<catch-eval job> cluster/catch_report.sbatch <table-name>
#SBATCH --job-name=catch-report
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/report_catch.py --table "outputs/catch/$name" "$@"
