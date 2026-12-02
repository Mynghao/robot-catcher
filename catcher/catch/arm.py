"""The arm for the catch test: batched kinematics and IK, how long a move takes, and the simulation.

The planner compares hundreds of candidate catches at a time, so forward kinematics, Jacobians
and IK here work on batches of configurations in NumPy. The chain is read from the MuJoCo model
(catcher.mujoco_scene) and a test checks it against MuJoCo's own kinematics.

The point that has to meet the ball is the middle of the cup's mouth, `CUP_DEPTH / 2` along the
cup's axis from the model's cup_center site.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from catcher.mujoco_scene import BALL_RADIUS, CUP_DEPTH, CUP_RADIUS, Q_READY, TORQUE_LIMITS, VELOCITY_LIMITS, build_model

ACCELERATION_LIMITS = np.full(7, 10.0)  # rad/s^2: what the reference asks for; the torque limits bound what happens
CATCH_RADIUS = CUP_RADIUS - BALL_RADIUS / 2  # the ball's centre this close to the cup's axis as it enters (mujoco_scene.run_catch)
CATCH_CONE_DEG = 30.0  # and moving, relative to the cup, within this angle of the axis
LINK_RADIUS = 0.065  # the arm's links as capsules between joints, for telling when the ball would hit one


def _quat_matrix(quat: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


class Arm:
    """Kinematics of the seven joints and the cup, for batches of configurations (..., 7)."""

    def __init__(self, model: mujoco.MjModel | None = None):
        model = model or build_model()
        bodies = model.jnt_bodyid[:7]
        assert np.allclose(model.jnt_pos[:7], 0) and np.allclose(model.jnt_axis[:7], [0, 0, 1])
        assert all(model.body_parentid[bodies[i]] == bodies[i - 1] for i in range(1, 7))
        base = model.body_parentid[bodies[0]]
        assert model.body_parentid[base] == 0, "the arm's base is expected to hang off the world"
        self.base_pos = model.body_pos[base].copy()
        self.base_rot = _quat_matrix(model.body_quat[base])
        self.link_pos = model.body_pos[bodies].copy()  # (7, 3) each link's origin in its parent
        self.link_rot = np.stack([_quat_matrix(model.body_quat[b]) for b in bodies])
        site = model.site("cup_center").id
        assert model.site_bodyid[site] == bodies[-1]
        self.site_pos = model.site_pos[site].copy()
        self.site_rot = _quat_matrix(model.site_quat[site])
        self.lower, self.upper = model.jnt_range[:7].T.copy()
        self.speed = VELOCITY_LIMITS.copy()
        self.acceleration = ACCELERATION_LIMITS.copy()

    def kinematics(self, q: np.ndarray, jacobian: bool = True):
        """Mouth position (..., 3), cup axis (..., 3), each joint's origin (..., 7, 3), and the
        Jacobians of the mouth position and of the cup's rotation, each (..., 3, 7)."""
        q = np.asarray(q, float)
        lead = q.shape[:-1]
        rot = np.broadcast_to(self.base_rot, (*lead, 3, 3))
        pos = np.broadcast_to(self.base_pos, (*lead, 3))
        cos, sin = np.cos(q), np.sin(q)
        origins, axes = [], []
        for i in range(7):
            pos = pos + rot @ self.link_pos[i]
            rot = rot @ self.link_rot[i]
            origins.append(pos)
            axes.append(rot[..., 2])
            turn = np.zeros((*lead, 3, 3))
            turn[..., 0, 0], turn[..., 0, 1] = cos[..., i], -sin[..., i]
            turn[..., 1, 0], turn[..., 1, 1] = sin[..., i], cos[..., i]
            turn[..., 2, 2] = 1.0
            rot = rot @ turn
        axis = (rot @ self.site_rot)[..., 2]
        mouth = pos + rot @ self.site_pos + axis * (CUP_DEPTH / 2)
        origins = np.stack(origins, axis=-2)
        if not jacobian:
            return mouth, axis, origins
        axes = np.stack(axes, axis=-2)  # (..., 7, 3)
        jac_pos = np.swapaxes(np.cross(axes, mouth[..., None, :] - origins), -1, -2)
        return mouth, axis, origins, jac_pos, np.swapaxes(axes, -1, -2)

    def solve_ik(self, position: np.ndarray, axis: np.ndarray, seed: np.ndarray, iterations: int = 30,
                 cone_deg: float = 15.0, damping: float = 0.05, centering: float = 0.1,
                 tolerance: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """Configurations (n, 7) that put the mouth at `position` (n, 3) with the cup's axis within
        cone_deg of `axis` (n, 3), near `seed` ((7,) or (n, 7)); and which of them got there (n,).

        Damped least squares on the mouth's position and the two rotations that tilt the axis (a
        turn about the axis is free), with the spare freedom pulled toward the seed, so the answer
        is the solution nearest where the arm is now.
        """
        position, axis = np.atleast_2d(position), np.atleast_2d(axis)
        n = len(position)
        seed = np.broadcast_to(seed, (n, 7))
        q = seed.copy()
        cone = np.radians(cone_deg)
        eye5, eye7 = np.eye(5), np.eye(7)
        for _ in range(iterations):
            mouth, now, _, jac_pos, jac_rot = self.kinematics(q)
            error_pos = position - mouth
            far = np.linalg.norm(error_pos, axis=1, keepdims=True)
            error_pos = error_pos * np.minimum(1.0, 0.15 / np.maximum(far, 1e-9))  # a step at a time
            turn = np.cross(now, axis)
            sine = np.linalg.norm(turn, axis=1, keepdims=True)
            angle = np.arctan2(sine, np.sum(now * axis, axis=1, keepdims=True))
            error_rot = turn / np.maximum(sine, 1e-9) * np.clip(angle - cone, 0.0, 0.5)
            # Two directions across the cup's axis.
            helper = np.where(np.abs(now[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
            e1 = np.cross(now, helper)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(now, e1)
            across = np.stack([e1, e2], axis=1)  # (n, 2, 3)
            jac = np.concatenate([jac_pos, across @ jac_rot], axis=1)  # (n, 5, 7)
            error = np.concatenate([error_pos, np.einsum("nij,nj->ni", across, error_rot)], axis=1)
            gram = jac @ np.swapaxes(jac, 1, 2) + damping**2 * eye5
            pinv = np.swapaxes(jac, 1, 2) @ np.linalg.inv(gram)  # (n, 7, 5)
            step = np.einsum("nij,nj->ni", pinv, error) \
                + np.einsum("nij,nj->ni", eye7 - pinv @ jac, centering * (seed - q))
            q = np.clip(q + step, self.lower, self.upper)
        mouth, now, _ = self.kinematics(q, jacobian=False)
        off = np.degrees(np.arccos(np.clip(np.sum(now * axis, axis=1), -1.0, 1.0)))
        return q, (np.linalg.norm(position - mouth, axis=1) < tolerance) & (off < cone_deg + 5.0)

    def move_time(self, distance: np.ndarray) -> np.ndarray:
        """Seconds for each joint to move `distance` (..., 7) radians from rest to rest: speeding up,
        cruising at its limit and slowing down, or, over a short way, speeding up and slowing down."""
        distance = np.abs(distance)
        cruise = distance / self.speed + self.speed / self.acceleration
        return np.where(distance >= self.speed**2 / self.acceleration, cruise, 2.0 * np.sqrt(distance / self.acceleration))

    def time_to(self, q: np.ndarray, v: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Seconds for each joint to come to rest at `target` (..., 7) from position q and velocity v
        (7,), driven as JointTracker drives it. With v zero this is move_time. A joint already on
        its way is sooner there than one starting from rest; one moving away, or too fast to stop
        in the distance left, has to stop first and come back."""
        a, c = self.acceleration, self.speed
        gap = target - q
        distance = np.abs(gap)
        toward = v * np.where(gap >= 0, 1.0, -1.0)  # speed toward the target; negative when moving away
        stopping = toward**2 / (2.0 * a)
        turn_back = (toward < 0) | (stopping > distance)
        # Stop, then cover what is left from rest: farther when it was moving away, the overshoot otherwise.
        after_stop = np.where(toward < 0, distance + stopping, stopping - distance)
        by_stopping = np.abs(toward) / a + self.move_time(after_stop)
        peak = np.sqrt(a * distance + toward**2 / 2.0)
        cruise = (distance - (2.0 * c**2 - toward**2) / (2.0 * a)) / c
        direct = np.where(peak <= c, (2.0 * peak - toward) / a, (2.0 * c - toward) / a + cruise)
        return np.where(turn_back, by_stopping, direct)

    def reach(self, seconds: np.ndarray) -> np.ndarray:
        """How far each joint can move in `seconds` (...,), rest to rest: (..., 7). The inverse of move_time."""
        seconds = np.maximum(np.asarray(seconds, float), 0.0)[..., None]
        return np.where(seconds >= 2.0 * self.speed / self.acceleration,
                        self.speed * (seconds - self.speed / self.acceleration), self.acceleration * seconds**2 / 4.0)


class JointTracker:
    """A joint reference that heads for a target as fast as the speed and acceleration limits allow,
    and can stop on it: each joint runs at the speed from which it can still brake in time."""

    def __init__(self, arm: Arm, q: np.ndarray):
        self.arm = arm
        self.q = np.array(q, float)
        self.v = np.zeros(7)
        self.braked = 0  # steps on which `safe` said no and the arm slowed instead

    def step(self, target: np.ndarray, dt: float, straight: bool = False, safe=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One step toward `target`.

        With `straight`, every joint takes as long as the slowest, so the arm follows the straight
        line in joint space to the target (but for speeding up and for a change of target), which
        is the move a planner has checked; it arrives when it would have anyway. `safe` is asked
        about the step and about where the arm would come to rest if it then braked (two rows of
        joint angles); when it says no, the arm brakes instead. The place it was last allowed to
        stop is then where it stops.
        """
        arm = self.arm
        error = np.clip(target, arm.lower, arm.upper) - self.q
        speed = arm.speed
        if straight:
            need = np.abs(error) / arm.speed
            speed = arm.speed * need / max(float(need.max()), 1e-9)
        wanted = np.sign(error) * np.minimum(np.minimum(speed, np.sqrt(2.0 * arm.acceleration * np.abs(error))), np.abs(error) / dt)
        change = np.clip(wanted - self.v, -arm.acceleration * dt, arm.acceleration * dt)
        if safe is not None:
            v = self.v + change
            q = self.q + v * dt
            if not safe(np.stack([q, q + v * np.abs(v) / (2.0 * arm.acceleration)])):
                change = np.clip(-self.v, -arm.acceleration * dt, arm.acceleration * dt)
                self.braked += 1
        self.v = self.v + change
        self.q = self.q + self.v * dt
        return self.q, self.v, change / dt

    def drive(self, velocity: np.ndarray, dt: float, safe=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One step at a commanded joint velocity (7,), as nearly as the speed, acceleration and
        position limits allow: what a controller that outputs velocities (an MPC, a learned policy)
        drives the arm with. `safe` is as in step()."""
        arm = self.arm
        wanted = np.clip(velocity, -arm.speed, arm.speed)
        # Not faster toward a joint limit than it can stop before it.
        room_up, room_down = np.maximum(arm.upper - self.q, 0.0), np.maximum(self.q - arm.lower, 0.0)
        wanted = np.clip(wanted, -np.sqrt(2.0 * arm.acceleration * room_down), np.sqrt(2.0 * arm.acceleration * room_up))
        change = np.clip(wanted - self.v, -arm.acceleration * dt, arm.acceleration * dt)
        if safe is not None:
            v = self.v + change
            q = self.q + v * dt
            if not safe(np.stack([q, q + v * np.abs(v) / (2.0 * arm.acceleration)])):
                change = np.clip(-self.v, -arm.acceleration * dt, arm.acceleration * dt)
                self.braked += 1
        self.v = self.v + change
        self.q = np.clip(self.q + self.v * dt, arm.lower, arm.upper)
        return self.q, self.v, change / dt


@dataclass
class Crossing:
    """The ball passing through the plane of the cup's mouth, into the cup."""

    time: float
    offset: float  # m from the cup's axis
    angle_deg: float  # between the ball's motion relative to the cup and the cup's axis

    @property
    def caught(self) -> bool:
        return self.offset <= CATCH_RADIUS and self.angle_deg <= CATCH_CONE_DEG


class ArmSim:
    """The simulated arm: MuJoCo dynamics under a computed-torque controller with the iiwa's torque
    limits, following a joint reference. The ball is not in the simulation; a catch is the true
    ball path passing into the cup's mouth (`watch`)."""

    dt = 1e-3

    def __init__(self, model: mujoco.MjModel | None = None, kp: float = 400.0):
        self.model = model or build_model()
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("cup_center").id
        self.links = self.model.jnt_bodyid[:7]
        self.kp, self.kd = kp, 2.0 * np.sqrt(kp)
        self._force = np.zeros(self.model.nv)
        self.reset(Q_READY)

    def reset(self, q: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self._before = None
        self.saturated = 0
        self.steps = 0
        self.worst_tracking = 0.0

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos.copy()

    def cup(self) -> tuple[np.ndarray, np.ndarray]:
        """Mouth position and cup axis at the state last stepped from (valid after `step` or `reset`)."""
        axis = self.data.site_xmat[self.site].reshape(3, 3)[:, 2]
        return self.data.site_xpos[self.site] + axis * (CUP_DEPTH / 2), axis.copy()

    def step(self, q_ref: np.ndarray, v_ref: np.ndarray, a_ref: np.ndarray) -> None:
        """One millisecond. Afterwards the kinematics are those of the new state."""
        model, data = self.model, self.data
        mujoco.mj_step1(model, data)
        wanted = a_ref + self.kp * (q_ref - data.qpos) + self.kd * (v_ref - data.qvel)
        mujoco.mj_mulM(model, data, self._force, wanted)
        torque = self._force + data.qfrc_bias
        clipped = np.clip(torque, -TORQUE_LIMITS, TORQUE_LIMITS)
        self.saturated += int(np.any(clipped != torque))
        self.steps += 1
        self.worst_tracking = max(self.worst_tracking, float(np.abs(q_ref - data.qpos).max()))
        data.qfrc_applied[:] = clipped
        mujoco.mj_step2(model, data)
        mujoco.mj_kinematics(model, data)

    def watch(self, time: float, ball: np.ndarray) -> Crossing | None:
        """Call once per step with the ball's true position. Returns a Crossing on the step the
        ball passes through the plane of the mouth from outside, within reach of the rim."""
        mouth, axis = self.cup()
        relative = ball - mouth
        height = float(relative @ axis)
        before, self._before = self._before, (time, relative, height, mouth, ball.copy())
        if before is None or not (before[2] > 0.0 >= height):
            return None
        share = before[2] / (before[2] - height)
        at = before[1] + share * (relative - before[1])
        offset = float(np.linalg.norm(at - (at @ axis) * axis))
        if offset > 3.0 * CUP_RADIUS:
            return None  # passed the plane, but nowhere near the cup
        motion = (ball - before[4]) - (mouth - before[3])  # the ball's, as the cup sees it
        angle = float(np.degrees(np.arccos(np.clip(-(motion @ axis) / max(np.linalg.norm(motion), 1e-12), -1.0, 1.0))))
        return Crossing(before[0] + share * (time - before[0]), offset, angle)

    def ball_hits_links(self, ball: np.ndarray, ball_radius: float = BALL_RADIUS) -> bool:
        """Whether the ball touches a link, taken as capsules from the floor up to the last joint."""
        points = np.vstack([np.zeros(3), self.data.xpos[self.links]])
        a, b = points[:-1], points[1:]
        along = b - a
        share = np.clip(np.einsum("ij,ij->i", ball - a, along) / np.maximum(np.einsum("ij,ij->i", along, along), 1e-12), 0.0, 1.0)
        return bool((np.linalg.norm(ball - (a + share[:, None] * along), axis=1) < LINK_RADIUS + ball_radius).any())
