#!/bin/bash
# Fetch the PhysXNet objects the rooms are built from and turn them into simulator solids.
# About 3 GB comes down (8,230 objects of 423 kinds); the library made from it is some tens of MB.
#
#   sbatch cluster/build_objects.sbatch data/physxnet data/object_library
#SBATCH --job-name=objects
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source=$1
out=$2
.venv/bin/python -m pytest tests -q -x  # nothing is fetched or built on code that fails its tests
.venv/bin/python -u scripts/fetch_physxnet.py --out "$source" --min-per-name 5 --per-name 40 --workers 8
.venv/bin/python -u scripts/build_object_library.py --source "$source" --out "$out" --workers 16
