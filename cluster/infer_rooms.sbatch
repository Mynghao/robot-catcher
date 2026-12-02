#!/bin/bash
# Look at a second-version run while it trains or after: score its newest weights on every test set,
# and animate its predictions on a few throws from some of them.
#
#   sbatch cluster/infer_rooms.sbatch <run-name>
#
# Scores go to checkpoint_scores.json in the run's folder and the GIFs to its inference folder.
# It asks for a small GPU, so it doesn't compete with the training jobs for the big ones.
#SBATCH --job-name=rooms-infer
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
data=${ROOMS_DATA:-data/rooms_v2}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
newest=model.pt
[ -e "outputs/trajectory/$name/model.pt" ] || newest=latest.pt
.venv/bin/python scripts/score_checkpoints.py --run "$name" --data "$data" --checkpoints "$newest"
for split in ${SPLITS:-test_rooms test_objects test_cluttered}; do
  .venv/bin/python scripts/animate_prediction.py --run "$name" --data "$data" --split "$split" --n "${CLIPS:-4}" --device cuda
done
