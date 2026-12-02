#!/bin/bash
# The noise tests of the catch comparison for one model, on the CSAIL cluster: one array task per
# condition (clean, the three degraded scans, ball-tracking noise of 5 and 20 mm), each building the
# model's prediction table on the test_rooms throws and then running the catch test on it.
#
#   cd /data/scratch-oc40/minghao/robot-catcher
#   RUN=rooms_v2_noise CHECKPOINT=model.pt sbatch cluster/catch_noise_csail.sbatch <prefix>
#
# Tables go to outputs/catch/<prefix>_<condition>. The degraded scans (scripts/build_scans.py) are
# read from outputs/catch/scans/{noise,view,both}. The simulator's side of the comparison does not
# depend on the model (it reads the throws, the noisy ball positions and the scans, all the same for
# every model), so its tables are not made again: outputs/catch/noise_summary.py pairs the new
# results with those of rooms_v2_200k[_<condition>]_sim.
#
# One GPU of a node of the group's H200s at low priority, so it queues behind the group's other
# jobs. The table is built by two processes on that GPU; the catch test needs no GPU and runs a
# process per shard. Shards and results already written are left alone, so a stopped task carries on.
#SBATCH --job-name=catch-noise
#SBATCH --partition=vision-he-h200
#SBATCH --account=vision-he
#SBATCH --qos=vision-he-low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=outputs/slurm/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
prefix=$1
shift
run=${RUN:-rooms_v2_noise}
names=(clean scan_noise scan_view scan_both ball5 ball20)
options=("" "--scans outputs/catch/scans/noise" "--scans outputs/catch/scans/view" "--scans outputs/catch/scans/both" "--noise 0.005" "--noise 0.02")
task=${SLURM_ARRAY_TASK_ID:-0}
table=outputs/catch/${prefix}_${names[$task]}
cache=$PWD/.tools/job-cache
mkdir -p "$cache"
export XDG_CACHE_HOME=$cache XDG_CONFIG_HOME=$cache/config MPLCONFIGDIR=$cache/matplotlib TORCH_HOME=$cache/torch
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "$table: ${options[$task]:-no degradation}"

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
pids=()
for part in 0 1; do
  .venv/bin/python scripts/build_catch_table.py --run "$run" --checkpoint "${CHECKPOINT:-model.pt}" --data "${ROOMS_DATA:-data/rooms_v2}" \
    --splits ${SPLITS:-test_rooms} --out "$table" --task "$part/2" ${options[$task]} "$@" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
workers=${SLURM_CPUS_PER_TASK:-20}
pids=()
for ((part = 0; part < workers; part++)); do
  .venv/bin/python scripts/run_catch_eval.py --table "$table" --methods ${METHODS:-mean_commit mean tube} --task "$part/$workers" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "finished $table"
