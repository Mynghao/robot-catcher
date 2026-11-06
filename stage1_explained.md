# `stage1.py` Explained: Catching a Thrown Ball with a Cup on a 7-DoF Arm

## Overview

`stage1.py` simulates a 7-joint robot arm in MuJoCo. A cup is mounted on the end of the arm, and the arm tries to catch a ball thrown toward it. There are no bounces in this stage.

The catch is hard because **the ball's aerodynamics are hidden from the robot**. On every throw the simulator picks random values for:
- the ball's **mass** and **drag coefficient**, which give quadratic air drag
- optionally, a random **spin**, which produces a sideways Magnus force

The robot only sees the ball's position over time. From that it has to predict where the ball will be, pick a point to catch it, and move the cup there in time.

### Control pipeline (runs at `CTRL_HZ` = 100 Hz)

```
ball position (observed)
   │
   ▼
Predictor ── BallisticPredictor (gravity only)
   │       └ DragPredictor     (estimates drag online)
   ▼
CatchPlanner ── earliest reachable point on the predicted path
   │
   ▼
DiffIK ── joint motion that puts the cup mouth there, facing the ball
   │
   ▼
joint position commands → arm actuators
```

---

## 1. Constants

| Constant | Value | Meaning |
|---|---|---|
| `G` | `[0,0,-9.81]` | Gravity |
| `CTRL_HZ` | 100 | Controller rate (Hz) |
| `Q_HOME` | 7 joint angles | Rest pose of the arm |
| `REACH` | (0.35, 0.95) m | Allowed distance between the catch point and the shoulder |
| `MIN_CATCH_Z` | 0.25 m | Lowest allowed catch height |
| `EE_SPEED` | 1.8 m/s | Cup speed the planner assumes the arm can reach |
| `QD_MAX` | 2.5 rad/s | Joint speed limit |
| `CUP_TURN_RATE` | 4.0 rad/s | Cup turning speed the planner assumes |
| `GIVE_DIST`, `GIVE_TIME` | 0.0 m, 0.15 s | "Give" motion during the catch (moving the cup back along the ball's path). It is turned off because `GIVE_DIST` is 0. |
| `RHO_AIR`, `BALL_AREA` | — | Air density and ball cross-section, used to compute drag |

`BALL_RADIUS`, `CUP_DEPTH`, `CUP_RADIUS`, `SHOULDER` and `load_model` are imported from `scene.py`.

---

## 2. True physics: `Aero` and `rollout`

### `Aero`
This class holds the ball's real aerodynamics for one throw. It computes the acceleration as:

$$a = g \;-\; k\,|v|\,v \;+\; c\,(\omega \times v)$$

- `k` is the drag constant: `0.5 · ρ · Cd · A / m`
- `c` is the Magnus (lift) constant, and `ω` is the spin vector
- `Aero.sample(rng, max_spin)` draws a random mass (45–70 g), a random `Cd` (0.45–0.75), and a spin vector with a random direction and a speed of up to `max_spin`

The predictors never see this object. Only the simulator uses it.

### How the aerodynamics get into MuJoCo
Nothing in the scene XML turns on MuJoCo's air model, so the force is added by hand. Before every physics step (500 Hz), `Episode.run` writes it as an external force on the ball:

```python
self.d.xfrc_applied[self.ball, :3] = self.m.body_mass[self.ball] * self.aero_accel()
mujoco.mj_step(self.m, self.d)
```

`aero_accel()` returns `Aero.accel(v) − g`, which is only the drag and Magnus part, because MuJoCo already applies gravity. MuJoCo then integrates this force together with contacts.

MuJoCo does ship a fluid model (`density`/`viscosity` in `<option>`, and the per-geom `fluidshape="ellipsoid"` mode, which includes Magnus lift from the body's real angular velocity). Computing the force by hand instead lets each throw have its own random coefficients and an imposed spin vector, and it keeps the simulator's model identical to `rollout`'s.

Notes:
- The sampled mass only sets `k` and `c`. The force is multiplied by the model's ball mass, so the acceleration is correct, but the ball's inertia in contacts is the same on every throw.
- The force is still applied after the catch. The ball is nearly still in the cup, so it is negligible there.

### `rollout(p, v, aero, dt, n)`
This function integrates a point mass forward in time with **4th-order Runge-Kutta (RK4)** and returns arrays of positions and velocities. Two parts of the code use it:
- `sample_throw`, to aim throws
- `DragPredictor`, to predict the ball's future path

---

## 3. Predictors

Both predictors have the same interface: `reset()`, `observe(t, p)`, `ready`, and `predict(t) → (pos, vel)`. Because the interface is shared, later stages can plug in other models, such as learned ones.

### `BallisticPredictor`
- Assumes **gravity only**: `p(t) = p0 + v·τ + ½·g·τ²`
- Once it has `min_obs` (8) observations, it finds `p0` and `v` with **linear least squares** over all observations. Gravity is known, so it is subtracted from the data before the fit, which leaves a problem that is linear in `p0` and `v`:
  ```python
  A = [1, τ]                # N×2, τ = t − t_first_obs
  Y = p_obs − ½ τ² g        # N×3, one column per axis
  [p0; v] = lstsq(A, Y)     # three independent line fits at once
  ```
- It re-fits on every new observation, so noise averages out as tracking goes on.
- This is exact in a vacuum. With drag, the prediction is **biased**: the real ball falls short.

### `DragPredictor`
- Fits a **local quadratic** to the last `window` (15) observations, about 0.14 s, to estimate the ball's current state. Time is measured from *now* (`τ = t_i − t ≤ 0`), so the fitted coefficients are directly the current position, velocity and acceleration:
  ```python
  A = [1, τ, ½τ²]           # 15×3; a is free here, not fixed to g
  [p_now; v_now; a_now] = lstsq(A, last 15 positions)
  ```
- Estimates the drag constant from whatever acceleration is left after removing gravity. Since `a − g = −k|v|v + c(ω×v)`, taking the dot product with `v` removes the Magnus term exactly (`ω×v ⊥ v`):
  $$k = \frac{-(a - g)\cdot v}{|v|^3}$$
  Each estimate is clamped to ≥ 0, and the `k` that gets used is the mean of all estimates so far.
- Caveats: differentiating noisy positions twice over a short window makes each single estimate noisy, and the plain mean weights early estimates (made with little data) the same as later ones.
- Rolls out a 2 s future path with `rollout` and that `k`, and stores the path on a time grid. `predict` then interpolates along that grid.
- Spin is **not modeled**, so any curve caused by the Magnus force shows up as prediction error.

---

## 4. `CatchPlanner`

The planner chooses **when and where** to catch the ball.

1. It samples the predicted path every 10 ms, from 0.05 s to 2 s ahead.
2. `_feasible` keeps only the points that pass all of these checks:
   - distance from the shoulder is within `REACH`, and height is above `MIN_CATCH_Z`
   - the ball is **falling** (`vz < 0`)
   - the ball is moving **toward the robot**, so the cup can face it
   - the cup can **travel** there in time: distance ≤ `EE_SPEED · Δt + 5 cm`
   - the cup can **turn** to face the ball in time: angle ≤ `CUP_TURN_RATE · Δt + 0.2 rad`
3. It picks the **earliest** point that passes and stores `t_catch`.
4. **Commitment:** on later ticks it keeps the same `t_catch` as long as that time is still feasible, or if the catch is less than 0.1 s away. It only updates the predicted position for that time. This keeps the target from jumping around.

`plan` returns the predicted `(position, velocity)` at the catch time, or `None` if no point is feasible.

---

## 5. `DiffIK`: differential inverse kinematics

`DiffIK` converts "put the cup here, pointing this way" into joint motion. It works on its own kinematic copy of the arm (a separate `MjData`).

### Why differential IK instead of positional IK
- **The target moves every tick.** The prediction is refined throughout the flight. Diff IK takes one cheap step toward the current target instead of solving for a full configuration from scratch 100 times a second.
- **Limits are built in.** Joint speed and position limits are constraints of each step. Positional IK returns a goal configuration that might be far away, and you'd still need to plan a legal, fast enough path to it.
- **Continuous motion.** A 7-DoF arm has infinitely many IK solutions, and a fresh solve can jump to a different elbow or wrist branch. Diff IK always starts from the current `q`.
- **Redundancy and singularities.** The 2 spare DoF are used for a pull toward `Q_HOME`, and the damping keeps the solution stable near singularities and for targets out of reach.
- **The tradeoff:** diff IK is local and greedy, so it can get stuck near joint limits or take a poor path on large moves. Here the moves are short and the target keeps changing, so that is acceptable.

### `step(p_des, z_des, dt)`
- `fk(q)` returns the cup mouth position and the cup's axis direction (`z`).
- Builds a **5-row Jacobian** `J`: 3 rows for position, plus the rotational Jacobian projected onto 2 axes `e1`, `e2` perpendicular to the cup axis. Spinning the cup about its own axis doesn't matter, so that direction is left out.
- Computes the desired task velocity `err` as a P-controller: linear velocity `kp·(p_des − p)`, capped at `v_max`, and angular velocity `kr·(z × z_des)`.
- Solves a **damped, weighted least-squares problem with box constraints** for the joint velocities:
  $$\min_{\dot q}\; |W(J\dot q - err)|^2 + \mu\,|\dot q - \dot q_{home}|^2 + \lambda\,|\dot q|^2 \quad\text{s.t.}\quad \dot q_{lo} \le \dot q \le \dot q_{hi}$$
  - `W` weights rotation at `w_rot = 0.5` relative to position.
  - `μ` (1e-2) pulls the redundant DoF toward `Q_HOME` (`qd_home = 2·(Q_HOME − q)`). This replaces an explicit null-space projection.
  - `λ` (1e-4) is the damping, Levenberg-Marquardt style.
  - The bounds combine `±QD_MAX` with "don't cross a joint limit during this step": `(lo − q)/dt` and `(hi − q)/dt`.
- Expanding the squares gives `H = JᵀW²J + (μ+λ)I` and `g = −(JᵀW²·err + μ·qd_home)`. Without the bounds the answer is `−H⁻¹g` (classic damped least squares). With them, it calls `box_qp`.
- Integrates `q += qd·dt` and returns `q` as the joint targets. The final clip to the limits only guards against round-off.

### `box_qp(H, g, lo, hi)`
A small, dependency-free **primal active-set** solver for `min ½xᵀHx + gᵀx` subject to `lo ≤ x ≤ hi`:
1. Start from the unconstrained solution clipped to the box. Variables on a bound become "active".
2. Solve the reduced system for the free variables, with active ones held at their bounds.
3. Step toward that solution. If a free variable hits a bound on the way, stop there, make it active, and repeat.
4. At the free-set optimum, check each active bound's gradient (KKT multiplier). If one wants to move back into the box (`grad < 0` at the lower bound, `> 0` at the upper), release the worst one and repeat.
5. When no active bound wants to leave, `x` is optimal.

`H` is positive definite because `μ + λ > 0`, and with 7 variables it converges in a few iterations. This is better than clipping the damped least-squares solution: when one joint saturates, the other joints are re-optimized to make up for it.

---

## 6. `sample_throw`

This function creates a random throw that **passes near the arm under that throw's real aerodynamics**:
1. Picks a random start point 4–6 m away and a random target near the shoulder, plus a flight time `T` of 0.9–1.3 s.
2. Computes an initial velocity using the vacuum (gravity-only) formula.
3. Corrects that velocity with **20 iterations of shooting**: it simulates the throw with `rollout`, measures how far it misses the target, and adjusts `v0` by `miss / T`.

---

## 7. `Episode`: one simulated throw

`Episode` connects all the pieces inside the MuJoCo simulation.

- **`reset`** places the arm at `Q_HOME`, sets the ball's start position and velocity, and clears the predictor, planner, IK and logs.
- **`control`**, called at 100 Hz:
  1. Records the true ball position and adds optional noise to make the observation.
  2. **Occlusion:** if the ball is within `blind_radius` of the shoulder, the robot can't see it, because the arm blocks the view. The default of 2.5 m means the robot only sees the early part of the flight. Observations also stop shortly after `t_catch`.
  3. **Catch phase** (`t ≥ t_catch`): the cup holds the last target, optionally moves back along the ball's path ("give"), then tilts upright to hold the ball.
  4. **Tracking phase:** asks the planner for a target and points the cup's opening against the ball's incoming velocity (`z_des = −v̂`).
  5. If there is no target, the arm goes back to its home pose.
  6. Sends the result of `DiffIK.step` to the actuators as `ctrl`.
- **`run`** steps the physics. On every step it applies the hidden aerodynamic force to the ball through `xfrc_applied`. It calls `control` once per control tick, can show the interactive viewer or record video frames (about 30 fps), and returns `ball_in_cup()`.
- **`ball_in_cup`** converts the ball position into the cup's frame and checks that the ball is inside the cup's cylinder.
- **`draw_overlay`** draws the ball's trail (yellow), the current predicted path (blue) and the planned catch point (green).
- **`post_step`** does nothing here. It is a hook that Stage 2 uses for wall bounces.

---

## 8. Experiments and output

### `run_trials`
Runs `args.trials` throws with one predictor. For each throw it:
- samples an `Aero` (or uses a vacuum) and a throw
- runs the episode and records whether the ball was caught
- compares every logged prediction of the final catch point with the ball's **true** position at `t_catch`, giving pairs of `(time before catch, error)`

### `plot_errors`
Plots the **median catch-point error (mm, log scale)** against the **time before the catch**, with one line per predictor and the cup radius as a reference line. The output goes to `stage1_results.png`.

### `main` and command-line options

| Flag | Default | Effect |
|---|---|---|
| `--trials` | 30 | Number of throws per predictor |
| `--predictors` | `ballistic,drag` | Predictors to compare |
| `--spin` | 150 | Maximum spin (rad/s) |
| `--blind` | 2.5 | Distance from the shoulder within which the ball can't be seen (m) |
| `--vacuum` | off | Turns off aerodynamics |
| `--noise` | 0 | Standard deviation of observation noise (m) |
| `--seed` | 0 | Random seed |
| `--verbose` | off | Prints the result of each trial |
| `--view` | off | Interactive viewer (use `mjpython` on macOS) |
| `--video` | — | Saves an mp4 for each predictor, e.g. `stage1_demo_drag.mp4` |
| `--plot` | `stage1_results.png` | Path for the error plot |

The script prints the catch rate and the median catch-point error at the moment of the catch for each predictor.

Examples:
```bash
.venv/bin/python stage1.py --trials 30 --spin 150 --blind 2.5
.venv/bin/python stage1.py --trials 1 --video catch.mp4
.venv/bin/mjpython stage1.py --trials 5 --view
```

---

## Takeaways

- **Ballistic vs. drag predictor:** the gravity-only model's error grows with drag. The online drag estimate removes most of that bias.
- **Spin isn't modeled** by either predictor, so the Magnus force puts a floor under the prediction error.
- **Occlusion (`--blind`)** makes the robot commit to a prediction early, so prediction quality decides whether the catch succeeds.
- Because the **predictor interface is modular**, Stage 2 (`stage2.py`) and later stages can swap in new models and add effects like wall bounces through `post_step`.
