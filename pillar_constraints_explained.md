# Pillar Constraints and Penalties

The pillar appears in two forms:

- `stage1_qp.py` uses **hard constraints**: they can't be violated.
- `stage1_trajopt.py` uses **penalties**: violating them costs something, but is allowed.

## Shared geometry

The arm is modeled as 7 capsules along the link chain: radius 8 cm for the 5 arm links and 9 cm for the 2 cup segments. The pillar has radius 6 cm and is treated as infinitely tall, so everything is computed in the floor plane.

For each capsule $i$:

- $c_i$ is the closest point on the capsule's center line to the pillar axis.
- $n_i$ is the unit vector in the floor plane from the pillar axis to $c_i$.
- $d_i$ is the clearance:

$$
d_i = \lVert c_i - p_{pillar} \rVert - r_{pillar} - r_i
$$

## QP DiffIK: hard constraints

There is one constraint per capsule with $d_i < 25$ cm, at every control tick:

$$
n_i^\top J_i(q)\,\dot q \;\ge\; \min\big(0,\; -\gamma\,(d_i - d_{safe})\big)
$$

- The left side is how fast that capsule's clearance is changing. $J_i$ is the Jacobian at $c_i$, using its x and y rows.
- $\gamma = 10\ \text{s}^{-1}$ and $d_{safe} = 3$ cm.
- A link can approach the pillar only as fast as its remaining clearance allows, and the allowed speed reaches zero at 3 cm.
- Inside 3 cm the right side is 0, meaning "don't get any closer". $\dot q = 0$ then always satisfies the constraints, so the QP stays solvable.

The full problem, solved with `quadprog`:

$$
\min_{\dot q}\; \lVert W(J\dot q - e) \rVert^2 + \mu \lVert \dot q - \dot q_{home} \rVert^2 + \lambda \lVert \dot q \rVert^2
$$

subject to the constraints above and the box bounds

$$
\dot q_{lo} \le \dot q \le \dot q_{hi}
$$

where $e$ is the desired task velocity (the code's `err`).

## TrajOpt: penalties

The variables are 12 joint waypoints $q_1, \dots, q_{12}$, spread evenly over the time left, with $\Delta t = T / 12$. Each term below is a squared residual added to the cost.

**Pillar clearance**, for each waypoint $k$ and capsule $i$, with $W_c = 10$ and $m = 7$ cm:

$$
\big( W_c \max(0,\; m - d_i(q_k)) \big)^2
$$

**Joint speed**, for each waypoint $k$ and joint $j$, with $W_v = 10$:

$$
\big( W_v \max(0,\; |q_{k,j} - q_{k-1,j}| - 0.95\,\dot q_{max,j}\,\Delta t) \big)^2
$$

**Smoothness**, with $W_s = 0.1$:

$$
\big( W_s\,(q_{k,j} - q_{k-1,j}) \big)^2
$$

**Final cup position**, with $W_e = 10$:

$$
\lVert W_e\,(p(q_{12}) - p_{des}) \rVert^2
$$

**Final cup axis**, with $W_a = 3$. The error is measured only about the two axes perpendicular to the cup axis, so roll stays free.

The cost is minimized by Levenberg-Marquardt, for up to 80 iterations from each of 3 initial guesses.

### Validity check

Because penalties can be traded off, each result is checked afterward. It is rejected if any of these hold:

- clearance under 4 cm anywhere along the path
- any joint over its speed limit
- final cup position off by 4 cm or more
- final cup axis off by about 11° or more ($\cos\theta \le 0.98$)

## Why the difference matters

Penalties can be traded against each other, and hard constraints can't. The failed TrajOpt solutions showed this: about 10 cm short of the target, about 1 cm clearance, and speed at the limit. The optimizer spread the error across all three terms, and the validity check then rejected the result.

A sequential QP would fix this by making the pillar and speed rules inequalities, like the QP version's, applied at every waypoint.
