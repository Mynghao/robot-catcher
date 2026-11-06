# RL Plan: GPU Training on Engaging with mjlab

**Status: for review. Nothing has been set up, copied to the cluster, or launched.**

## Goal

Train a policy that catches thrown balls with the pillar at (0.60, 0.25), at real joint speeds, and compare it with MPC (9 of 15 clean catches) on the same throws.

## What already exists

| Item | State |
|---|---|
| SSH `engaging` | Works without a password prompt from this machine |
| Scratch | `~/orcd/scratch` -> `/orcd/scratch/orcd/002/fumiharu`, 252 TB free |
| `uv` on the cluster | Installed in `~/.local/bin` |
| mjlab | Your fork `stupid-mjlab` (v1.3.0, PPO, mujoco-warp), already at `~/stupid-mjlab` |
| Submit script to copy from | `stupid-mjlab/engaging.sh` |
| Earlier run outputs | `~/orcd/scratch/mjlab_runs` |
| Closest task template | `src/mjlab/tasks/manipulation` (lift cube) |

## Environment setup

1. **Clone on scratch, separate from existing work:** clone `stupid-mjlab` to `~/orcd/scratch/robot-catcher-rl/mjlab` on a new branch `fumi/catch-task`. `~/stupid-mjlab` and your existing runs stay untouched, and nothing on the cluster gets deleted.
2. **Install:** run `uv sync` there. Keep the uv cache in `$HOME/.cache/uv`, as `engaging.sh` does.
3. **Copy assets:** rsync the iiwa meshes, URDF and scene code from `robot-catcher`.
4. **Add the task:** `src/mjlab/tasks/catch/`, registered as `Mjlab-Catch-Iiwa-Pillar`.
5. **Add `engaging_catch.sh`:** based on `engaging.sh`, writing logs and checkpoints to `~/orcd/scratch/robot-catcher-rl/runs`.
6. **Smoke test:** a short run in a 15-minute slot before any full run.

## Job settings

| Setting | Proposal |
|---|---|
| Partition | `mit_normal_gpu` (6 h limit), so a 1 h job isn't preempted |
| GPU | 1× L40S, the type your mjlab runs already use |
| CPUs, memory | 8 CPUs, 64 GB |
| Parallel environments | 4096 to start, adjusted after measuring throughput |
| Time limit | 1 h first run |
| Logging | Your `wandb` setup, if `~/.env` still has the key; otherwise TensorBoard |
| Checkpoints | Every few hundred iterations, resumable |

## The task

Because the GPU makes full physics cheap, I propose training in stages inside the same environment.

**Stage A: reach.** The policy gets a catch point, cup direction and time left, and must arrive on time without touching the pillar. There is no ball, so the reward is dense. This targets the actual failure: getting around the pillar on time.

**Stage B: catch.** Add the real ball, with random drag and spin, and start from the stage A weights. Reward is for keeping the ball in the cup.

| Part | Stage A | Stage B adds |
|---|---|---|
| Observations | Joint angles and velocities, cup pose, target, cup direction, time left, pillar clearances | Observed ball position and velocity, cut off inside the 2.5 m blind radius |
| Actions | Joint position targets through the existing position actuators, limited to real joint speeds | Same |
| Reward | Cup error and axis error at the catch time, plus progress | Ball in cup |
| Penalties | Near the pillar, jerky motion | Same |
| Reset | Pillar contact | Same |
| Randomization | Catch points and times from real throw samples | Mass, drag, spin; the pillar stays fixed at first |

The predictor could stay outside the policy as an input in stage B, so the policy doesn't have to learn ball physics. I'd start that way.

## Porting work and risks

- **Arm collisions:** the arm links currently have no collision geoms. The pillar test needs capsules in the MJCF, or the same capsule distance computed in torch across all environments.
- **Aerodynamics:** drag and Magnus need rewriting in batched torch and applying as external forces every step. I haven't yet checked how mjlab exposes this.
- **Cup contacts:** the cup is 17 small geoms. mujoco-warp's contact handling and speed with this cup are unverified. If it's a problem, I'd simplify the cup for training. This matters only for stage B.
- **Throw sampling:** `sample_throw` uses a Python shooting loop, which is too slow per reset. I'd precompute a large table of throws.
- **Sim mismatch:** the policy has to be tested back in `stage1_*.py` with the same 15 throws. Physics differences between MuJoCo and mujoco-warp may lower results there.
- **Hard limits remain:** RL can't exceed joint speeds. It also has no hard safety guarantee, so the pillar check stays on at test time.
- **Scratch is not backup:** final checkpoints get copied back to this machine.

## Milestones

| Step | Done when |
|---|---|
| 1. Setup | Clone installs, and a built-in mjlab task runs on a GPU node |
| 2. Reach task | Environment runs, throughput measured |
| 3. Stage A, 1 h | Reaches targets on time, with a video from the cluster |
| 4. Compare | Tested on the 15 throws against MPC |
| 5. Stage B | Only if stage A works |

## Decisions for you

1. **Stages:** A then B as above, or go straight to the full catch? I recommend A then B, because full-catch reward is sparse early on.
2. **Repo:** new branch in a scratch clone of `stupid-mjlab`, or a fresh clone of upstream mjlab? I recommend your fork, because its Engaging setup is proven.
3. **Partition:** `mit_normal_gpu`, or `mit_preemptable` as in `engaging.sh`? I recommend `mit_normal_gpu` for runs under 6 h.
4. **Logging:** `wandb` or TensorBoard?
5. **Commit first:** should I commit the current `robot-catcher` work before starting? It's all still uncommitted.
