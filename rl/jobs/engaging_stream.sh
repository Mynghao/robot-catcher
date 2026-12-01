#!/usr/bin/env bash
# Train the ball-catch policy on throws generated while it trains. Run from the repo root.
#   PREDICTOR=cloud sbatch rl/jobs/engaging_stream.sh        (oracle, cloud or learned)
# MJLAB_PY is a Python with mjlab installed; CHECKPOINT is the trajectory model for PREDICTOR=learned.
# GEN_ARGS go to the generator (e.g. --uncertain-only); CATCH_* variables pick task options (rl/README.md).
# TRAIN_ARGS go to rl/train.py (e.g. --agent.resume --agent.load-run <run dir name> --agent.load-checkpoint model_5750.pt).
#SBATCH --job-name=ball-rl
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=05:45:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
PY="${MJLAB_PY:-$HOME/stupid-mjlab/.venv/bin/python}"
export CATCH_STREAM="/tmp/throws_$SLURM_JOB_ID"
case "$PREDICTOR" in
  oracle) ARGS="--oracle" ;;
  cloud) ARGS="--cloud" ;;
  learned) ARGS="--checkpoint ${CHECKPOINT:-outputs/trajectory/s4obj_A/model.pt} --device cuda --max-rate 15" ;;
esac
nvidia-smi -L
OMP_NUM_THREADS=1 PYTHONPATH="$PWD" "$PY" gen_rl_stream.py $ARGS ${GEN_ARGS:-} --workers 9 --dir "$CATCH_STREAM" &
GEN=$!
trap 'kill $GEN' EXIT
for i in $(seq 900); do    # wait for a full buffer of throws
  if [ -f "$CATCH_STREAM/shard_015.npz" ]; then break; fi
  kill -0 $GEN || { echo "generator died"; exit 1; }
  sleep 2
done
export MUJOCO_GL=egl
"$PY" rl/train.py Mjlab-Catch-Ball-Iiwa-Pillar \
  --env.scene.num-envs "${NUM_ENVS:-4096}" --agent.max-iterations "${MAX_ITERATIONS:-10000}" \
  --agent.logger tensorboard --agent.run-name "${RUN_NAME:-stream_$PREDICTOR}" ${TRAIN_ARGS:-}
