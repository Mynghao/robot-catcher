#!/bin/bash
# Run a run's newest checkpoint on every test set, and test what it knows about elasticity.
#
#   sbatch cluster/probe_elasticity.sbatch <run-name> [checkpoint file in the run's folder]
#
# With no file it first copies the weights in latest.pt to step_<step>.pt, so that what is scored
# is one fixed checkpoint even while training goes on. It then scores that checkpoint like any
# other (score_checkpoints.py) and runs the elasticity probe (probe_elasticity.py).
# PROBE_ONLY=1 skips the scoring, for a checkpoint that is already in checkpoint_scores.json.
#SBATCH --job-name=furn-probe
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --exclude=node4301
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
file=${2:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -z "$file" ]; then
  file=$(.venv/bin/python - "outputs/trajectory/$name" <<'PY'
import os, sys, torch
run = sys.argv[1]
saved = torch.load(f"{run}/model.pt" if os.path.exists(f"{run}/model.pt") else f"{run}/latest.pt", map_location="cpu", weights_only=True)
step = saved.get("step", saved["config"]["steps"])
name = f"step_{step:06d}.pt"
if not os.path.exists(f"{run}/{name}"):
    partial = f"{run}/{name}.{os.getpid()}.tmp"
    torch.save({"model": saved["model"], "config": saved["config"], "cfg": saved["cfg"], "step": step}, partial)
    os.replace(partial, f"{run}/{name}")
print(name)
PY
)
fi
echo "checkpoint: $file"
data=${FURNISHED_DATA:-data/furnished}
if [ -z "${PROBE_ONLY:-}" ]; then
  .venv/bin/python scripts/score_checkpoints.py --run "$name" --data "$data" ${FURNISHED_HARD:-data/furnished_hard} --checkpoints "$file"
fi
.venv/bin/python scripts/probe_elasticity.py --run "$name" --data "$data" --checkpoint "$file"
