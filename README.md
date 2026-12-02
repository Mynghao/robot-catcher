# robot-catcher

Ball catching in general room geometries via learned ball trajectories (Team 4.5).
This is the stage-0 scaffold: a NumPy point-ball bounce simulator + throw/dataset
generator, and a MuJoCo scene of a KUKA iiwa 14 with a cup that catches using
ground-truth (oracle) ball positions.

## Setup

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # creates .venv with mujoco, numpy, matplotlib, pytest
uv run pytest      # sanity tests for the ball sim and throw generator
```

## Layout

| File | What it does |
|---|---|
| `catcher/room.py` | `Panel` (bounded two-sided rectangle) + `Material` (restitution, friction). `make_room(stage, rng)` builds the procedural room for stages 1–4. Point-cloud sampling and a flat `(P, 13)` panel encoding for the model. |
| `catcher/ball_sim.py` | Event-driven point-ball sim. Flight is exact ballistic motion; bounces are found as quadratic roots, so there's no time step and no tunnelling. Bounce: `v_n' = -e v_n`, `v_t' = (1 - friction) v_t`. |
| `catcher/throws.py` | Catch zone (reach shell around the shoulder), rejection-sampled throws per stage (stage 1: 0 bounces, 2: exactly 1, 3: 1–3, 4: 1–4), Gaussian observation noise, and `generate_dataset` → fixed-shape arrays. |
| `catcher/mujoco_scene.py` | iiwa14 + cup + room panels built with `MjSpec`; computed-torque joint control driven by either IK + joint-space cubic (`ik`) or differential IK (`diffik`). IK is damped least squares on MuJoCo Jacobians with the cup-axis cone constraint (random restarts on failure). The ball is a mocap body replayed from the NumPy sim. Offscreen rendering helpers. |
| `models/kuka_iiwa_14/` | iiwa14 model vendored from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0). |
| `scripts/simulate_ball.py` | Plot a few throws (3D + side view, bounces, catch points). |
| `scripts/generate_dataset.py` | Write a stage dataset to `data/*.npz`. |
| `scripts/run_catch.py` | Simulate one catch and save a GIF, replay it in the MuJoCo viewer (`--viewer`), or `--eval N` for a headless catch rate. |

## Bounce Lab (web UI)

A local app for building rooms, running the NumPy simulator, and inspecting and
saving the throws. It adds no dependencies beyond the project's own.

```bash
uv run python webapp/server.py    # then open http://127.0.0.1:8000 (--port to change)
```

1. Pick **Custom room** (edit the room size, surface materials, and up to 20
   flat boards) or a **Stage 1-4** preset (a new random room per throw, as in the
   stage datasets; **Edit this room** copies one into the editor).
2. Choose sampled throws (with a bounce range) or one manual throw, then **Run simulation**.
3. Play back or scrub each throw, and overlay all of them for a custom room.
4. **Save** writes exactly the displayed throws to `data/web/<name>.npz`.

Saved files have the arrays listed under "Dataset arrays", plus `stage` (0 for a
custom room) and `config_json` (the full request, for reproducing the run). A manual
throw that never reaches the catch zone has `catch_index` and `bounces_before_catch` of -1.

| File | What it does |
|---|---|
| `webapp/server.py` | Standard-library HTTP server: static files plus a JSON API, on localhost only. |
| `webapp/sim_api.py` | Converts UI JSON to and from `Room`/`Panel`, validates it, runs `catcher`, builds datasets. All geometry math stays on the Python side. |
| `webapp/frontend/` | Plain HTML/CSS/JS with Three.js (vendored, so it works offline). |

Limits: surfaces are flat rectangles (no curved geometry yet), and the ball ignores
the robot, so it passes through the base and catch zone. The arm is only in the MuJoCo sim.

## Usage

```bash
uv run python scripts/simulate_ball.py --stage 3 --n 3 --seed 2 --out outputs/stage3.png
uv run python scripts/generate_dataset.py --stage 2 --n 1000 --seed 0
uv run python scripts/run_catch.py --stage 2 --seed 3                # -> outputs/catch_stage2_seed3.gif
uv run mjpython scripts/run_catch.py --stage 2 --seed 3 --viewer     # interactive viewer (mjpython on macOS)
uv run python scripts/run_catch.py --stage 4 --eval 50 --controller diffik
```

## Trajectory model

The architecture and experiments are specified in `trajectory_model_plan.md`. The code is in
`catcher/trajectory/` (`config`, `generate_data`, `dataset`, `windows`, `model`, `train`, `evaluate`).

```bash
uv run python scripts/generate_trajectories.py                                  # data/stage1: no-bounce throws, section 2
uv run python scripts/plot_trajectories.py                                      # E0 plot of random throws
uv run python scripts/train_trajectory.py --split overfit --steps 20000 --name e1
uv run python scripts/train_trajectory.py --split train --steps 20000 --name e2  # add --per-room N, --noise 0.005
uv run python scripts/animate_prediction.py --run e2 --split test_rooms --n 3   # GIFs of predictions over time
```

### Single-bounce data (one fixed elasticity, varied geometry)

```bash
uv run python scripts/generate_bounce_data.py                # data/bounce_e05: 46k throws, 1,101 scenes, e = 0.5
uv run python scripts/plot_bounce_data.py                    # picture of random scenes with their throws
uv run python scripts/train_trajectory.py --data data/bounce_e05 --split train --steps 12000 \
    --n-patches 256 --patch-centers density --use-normals --rooms-per-batch 16 --name bounce_e05_normals
uv run python scripts/animate_prediction.py --run bounce_e05_normals --split test_rooms --n 3
```

Each scene is a random box room holding 0-4 objects: spheres (some half-buried, as domes), boxes,
tables with legs, tilted boards and lumpy blob meshes (`catcher/trajectory/scenes.py`). The simulator
handles spheres and triangle meshes exactly, alongside flat panels. Every surface has the same
elasticity and no friction. Each throw bounces exactly once in its 1 s window; it is designed
backwards from a chosen impact point, time, speed and angle, then confirmed in the simulator.

About 40% of each 8,192-point cloud lies on objects, as if they were scanned more closely than the
walls. `--patch-centers density` then gives those dense regions many small patches (about 14 cm
across, against 50 cm on walls). Training reports error separately for the part of a prediction
after a bounce that is still ahead (`ahead_post_rmse`), against a parabola fit that ignores the
walls (`ahead_post_baseline_rmse`), and per surface type (`surface_<type>_post_rmse`).

Training logs to Weights & Biases (project `robot-catcher`) if you've run `uv run wandb login`,
and otherwise saves the log locally for a later `wandb sync`. Pass `--wandb disabled` to turn it off.
Results go to `outputs/trajectory/<name>/`: `model.pt` when finished, `latest.pt` at every evaluation,
and `metrics.json` with the per-horizon numbers.

### Furnished rooms (realistic objects, material-dependent bounce, long clips)

```bash
uv run python scripts/generate_furnished.py --out data/furnished_small --train-scenes 300 --test-scenes 30 --shard-size 100
uv run python scripts/train_trajectory.py --data data/furnished_small --steps 20000 --history-sampling clip \
    --time-frequencies 8 --max-history 0 --future-chunks 60 --horizon-start 10 --n-patches 512 \
    --patch-centers density --use-normals --position-frequencies 8 --nll-beta 0.5 --rooms-per-batch 16 --name furnished_small
```

`catcher/trajectory/furnished.py` builds rooms out of 26 kinds of object (tables, sofas, beds, shelves,
rugs, curtains, plants, stairs, ...), sometimes with an alcove, a cut-off corner or a sloped ceiling.
Every part is made of one of 30 materials, and the material sets the bounce: restitution from about
0.05 (pillows, curtains) to 0.9 (a trampoline), for a tennis ball. What an object is decides what it
is likely made of (a sofa is upholstered; a box is cardboard, plastic, wood or foam), and each object
draws its own value within its material's range. The model is given shapes only, so it has to learn
that prior and then correct it from the bounces it watches. Floors are the clearest case: carpet and
concrete look the same in a point cloud.

A clip is one throw followed for up to 6 s, until the ball stops bouncing. The full dataset is
100,000 scenes with 40 clips each, made in shards on the cluster (`cluster/generate_furnished.sbatch`,
then `cluster/pack_furnished.sbatch`). It has three test sets of 500 unseen scenes:

- `test_rooms`: new rooms from the same recipe.
- `test_objects`: rooms furnished only with six kinds of object never used in training (bench,
  ottoman, traffic cone, ladder, arch, ring).
- `test_materials`: every part made of a random material, so shape says nothing about bounce.

Scores are split by how lively the next surface is, by shell or furniture, and by whether the ball
has already bounced off that material. Each test set is also scored a second time with every
earlier bounce hidden from the model (`<set>_last_flight_only`): the gap on the `watched_*` numbers
is what watching earlier bounces was worth.

`cluster/train_furnished.sbatch` trains the large model (width 512, 12 decoder layers, about 60 M
parameters) on two H200 GPUs in half precision, as a chain of 6-hour jobs that resume each other.

## Conventions

- World frame: iiwa base at the origin, z up, thrower on the +x side of the room.
- The iiwa14 joint velocity/torque limits come from the KUKA spec sheet
  (`VELOCITY_LIMITS`, `TORQUE_LIMITS`); the Menagerie model doesn't include them.
  Arm contacts are disabled since the ball isn't a MuJoCo body yet.
- The default room is x ∈ [-1.5, 4.5], y ∈ [-3, 3], z ∈ [0, 3] (stage 4 randomizes it).
- Observations at 100 Hz over 3 s (300 samples), noise σ = 5 mm by default.
- A catch counts if, at the catch time, the ball is within the cup radius of the
  cup center and the cup axis is within 30° of the incoming ball direction (−v).

## Dataset arrays (`generate_dataset`)

`times (T,)`, `pos / vel / obs (N, T, 3)`, `panels (N, P, 13)` + `panel_mask (N, P)`
(center, normal, u-axis, half extents, restitution, friction), `cloud (N, 1024, 3)`
wall point cloud, `catch_index (N,)`, `bounces_before_catch (N,)`,
`bounce_times (N, B)` (padded with inf), `p0 / v0 (N, 3)`.

## Current oracle catch rates (ground-truth target, `ik` controller, 40 throws)

| Stage | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Caught | 39/40 | 33/40 | 32/40 | 33/40 |

Misses are mostly throws that reach the workspace faster than the arm can
reorient (often balls coming off the back wall, from behind the robot).
`diffik` toward a fixed pose drops further on bounce stages (25/40 on stage 2):
straight-line Cartesian motion is slower and stalls when the arm needs to flip.
