#!/bin/bash
# Train the large model on second-version rooms (catcher/trajectory/rooms.py), on two H200 GPUs.
# A job may run 6 hours at most, so training is a chain of jobs: each carries on from the last
# checkpoint and stops itself in time.
#
#   first=$(sbatch --parsable cluster/train_rooms.sbatch <run-name> <steps>)
#   sbatch --dependency=afterany:$first cluster/train_rooms.sbatch <run-name> <steps>   # and so on
#
# A job that finds the run finished exits at once. Options after <steps> go to train_trajectory.py.
#
# To carry a run on past the steps it was made for, give the new total and say what the old one was:
#
#   SCHEDULE_STEPS=200000 sbatch cluster/train_rooms.sbatch <run-name> 300000
#
# The schedule below then keeps the old run's steps, and the learning rate stays where the old run
# left it, at the end of its decay. To raise it again and let it fall over the longer run instead,
# add --lr-steps 300000 at the end. The weights and scores the old run finished with are kept as
# model_200000.pt and metrics_200000.json.
#
# To make a trained model cope with a noisy tracker, fine-tune it as a new run, from a run's name or
# a .pt file of weights:
#
#   FINETUNE_FROM=rooms_v2 EVAL_EVERY=2500 SNAPSHOT_EVERY=10000 sbatch cluster/train_rooms.sbatch rooms_v2_noise 30000
#
# Every training window then gets observation noise of its own size, 1 to 30 mm (NOISE_RANGE), and
# a fifth get none (NOISE_CLEAN_SHARE). Each evaluation scores the same windows without noise and
# with 5 and 20 mm (EVAL_NOISE). The schedule above is skipped: the whole 3 s horizon and the settled
# share of contact clips from the first step, at a rate (FINETUNE_LR) a quarter of the first run's
# peak, falling to where that run ended.
#
# It takes whichever of the two partitions starts first. On the preemptable one it can be stopped
# at any moment: Slurm then puts it back in the queue and it carries on from latest.pt, which is
# written every 500 steps, so a stop costs at most that many. The weights are also kept every
# 20,000 steps as step_NNNNNN.pt, to score later.
#
# The schedule, in shares of <steps> (of SCHEDULE_STEPS when that is given): contact clips alone for the first 15%, their share of a batch
# then falling to a quarter by 20% and staying there; the horizon grows from 0.5 s to 3 s between
# 20% and 50%, so the second half trains at the full horizon; the learning rate ends at a tenth
# of its peak, so a finished run can be carried on.
#SBATCH --job-name=rooms-train
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --exclude=node4301
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
steps=$2
shift 2
planned=${SCHEDULE_STEPS:-$steps}
extend=""
[ "$planned" = "$steps" ] || extend="--extend --lr-steps $planned"
finetune=""
if [ -n "${FINETUNE_FROM:-}" ]; then
  finetune="--init-from $FINETUNE_FROM --horizon-start 0 --contact-only-steps 0 --contact-ramp-steps 0"
  finetune="$finetune --lr ${FINETUNE_LR:-5e-5} --lr-floor 0.4 --noise-range ${NOISE_RANGE:-0.001 0.03}"
  finetune="$finetune --noise-clean-share ${NOISE_CLEAN_SHARE:-0.2} --eval-noise ${EVAL_NOISE:-0.005 0.02}"
fi
data=${ROOMS_DATA:-data/rooms_v2}
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Slurm has handed out one GPU where two were asked for (node4800, 2026-11-30). One process then
# loads every room and runs out of memory at the first step, and each job behind it in the chain
# does the same. Such a job goes back to the queue instead, keeping its place in the chain.
want=${WANT_GPUS:-2}
if [ "$gpus" -lt "$want" ]; then
  echo "SHORT OF GPUS: asked for $want, got $gpus on $(hostname); back to the queue"
  scontrol requeue "$SLURM_JOB_ID"
  sleep 300
  exit 1
fi
# How much of each GPU is in use, every ten minutes, to see how close the run comes to the limit.
(while sleep "${GPU_LOG_SECONDS:-600}"; do echo "GPU memory in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; done) &
trap 'kill %1 2>/dev/null || true' EXIT
wandb_mode=auto
if ! curl -s -m 8 -o /dev/null https://api.forge.coreweave.com; then
  echo "W&B is not reachable from $(hostname): logging offline"
  wandb_mode=offline
fi
.venv/bin/torchrun --nproc_per_node="$gpus" --master-port $((20000 + SLURM_JOB_ID % 20000)) scripts/train_trajectory.py --data "$data" --split train --steps "$steps" \
  --resume --time-budget "${TIME_BUDGET:-5.4}" --amp --eval-every "${EVAL_EVERY:-5000}" --checkpoint-every "${CHECKPOINT_EVERY:-500}" \
  --snapshot-every "${SNAPSHOT_EVERY:-20000}" --final-windows 4096 --print-every "${PRINT_EVERY:-500}" \
  --history-sampling clip --time-frequencies 8 --max-history 0 --future-chunks 60 \
  --horizon-start 10 --horizon-ramp-start $((planned / 5)) --horizon-ramp-end $((planned / 2)) \
  --contact-only-steps $((planned * 3 / 20)) --contact-ramp-steps $((planned / 20)) --contact-share 0.25 \
  --n-patches 1024 --patch-size 48 --patch-centers spacing --use-normals --position-frequencies 8 --nll-beta 0.5 \
  --cloud-jitter 0.01 --lr-floor 0.1 \
  --d-model 512 --n-heads 8 --decoder-layers 12 --wall-layers 6 --point-hidden 128 \
  --batch-size 512 --rooms-per-batch 64 --lr 2e-4 --lr-warmup 2000 \
  --wandb "$wandb_mode" --wandb-group rooms_v2 --name "$name" $extend $finetune "$@"
