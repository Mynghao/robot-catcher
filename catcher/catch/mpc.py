"""Model predictive control for getting the arm to a catch pose around what is in its way.

Every time it is asked, it chooses joint velocities for the next HORIZON steps of STEP seconds:

    least   sum_k w_k |q_k - goal|^2  +  effort  +  changes of velocity
    with    the arm clear of the room and the floor, inside its joint limits, at its speed limits

w_k is large from the catch time on and small before it, so the arm may move away from the goal for
a while to get round something (the weights of stage1_mpc.py on the fumi/stage1 branch, which
solves a sequence of QPs with the clearance as a hard constraint). Here the speed limit is built
into the variables and the other limits are penalties, and the problem is solved by gradient
descent through the arm's kinematics and the room's distance grid, from several starting guesses at
once; the best of them by cost is used. Like any local method it can settle on the wrong side of an
obstacle, which the starting guesses are there to make less likely. The arm then runs the first of
the velocities; JointTracker's braking keeps it off the room whatever the plan says.
"""

from __future__ import annotations

import numpy as np
import torch

from catcher.mujoco_scene import Q_READY

from .arm import Arm
from .obstacles import CAP, CELL, ORIGIN, ArmShape, Field
from .rl import TorchArm

HORIZON = 12
STEP = 0.08  # s
EARLY = 0.02  # weight on the distance to the goal before the catch time, against 1 from then on
KEEP = 0.04  # m: clearance the plan aims to keep


class Mpc:
    def __init__(self, arm: Arm, shape: ArmShape, field: Field | None, iterations: int = 30):
        self.arm = TorchArm(arm, shape, "cpu")
        self.grid = None if field is None else torch.as_tensor(field.distance, dtype=torch.float32)
        self.iterations = iterations
        self.origin = torch.as_tensor(ORIGIN, dtype=torch.float32)
        self.ready = torch.as_tensor(Q_READY, dtype=torch.float32)

    def clearance(self, q: torch.Tensor) -> torch.Tensor:
        """Least distance (n,) of the arm from the room and the floor, with a slope to follow: the grid read between its cells."""
        mouth, _, origins = self.arm.kinematics(q)
        centres = self.arm.spheres(mouth, origins)
        gap = centres[..., 2] - self.arm.radius
        if self.grid is not None:
            x = (centres - self.origin) / CELL - 0.5
            limit = torch.tensor(self.grid.shape) - 1
            inside = ((x >= 0) & (x <= limit)).all(-1)
            x = torch.minimum(x.clamp(min=0), limit - 1e-4)
            low = x.floor().long()
            w = x - low
            near = 0.0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        weight = (w[..., 0] if dx else 1 - w[..., 0]) * (w[..., 1] if dy else 1 - w[..., 1]) * (w[..., 2] if dz else 1 - w[..., 2])
                        near = near + weight * self.grid[low[..., 0] + dx, low[..., 1] + dy, low[..., 2] + dz]
            gap = torch.minimum(gap, torch.where(inside, near, torch.full_like(near, CAP)) - self.arm.radius)
        return gap.min(-1).values

    def solve(self, q: np.ndarray, v: np.ndarray, goal: np.ndarray, time_left: float, before: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Joint velocities (HORIZON, 7) from pose q and velocity v toward `goal`, wanted there in
        time_left seconds; `before` is the last answer, to start from. Also the least clearance the plan keeps."""
        arm = self.arm
        q0, v0, target = (torch.as_tensor(x, dtype=torch.float32) for x in (q, v, goal))
        top = 0.97 * arm.speed
        # Starting guesses: the last answer moved on a step, straight at the goal, standing still, and by way of the ready pose.
        straight = ((target - q0) / (STEP * max(1.0, min(HORIZON, time_left / STEP)))).clamp(-top, top).expand(HORIZON, 7)
        home = ((self.ready - q0) / (STEP * HORIZON / 2)).clamp(-top, top).expand(HORIZON, 7).clone()
        home[HORIZON // 2:] = ((target - self.ready) / (STEP * HORIZON / 2)).clamp(-top, top)
        guesses = [straight, torch.zeros(HORIZON, 7), home]
        if before is not None:
            guesses.insert(0, torch.cat([torch.as_tensor(before[1:], dtype=torch.float32), torch.zeros(1, 7)]))
        raw = torch.atanh((torch.stack(guesses) / top).clamp(-0.999, 0.999)).requires_grad_(True)
        weight = torch.where(torch.arange(HORIZON) >= min(HORIZON - 1, max(0, int(np.ceil(time_left / STEP)) - 1)), 1.0, EARLY)
        optimizer = torch.optim.Adam([raw], lr=0.15)

        def cost(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u = torch.tanh(raw) * top  # (starts, HORIZON, 7), inside the speed limits whatever raw is
            poses = q0 + STEP * torch.cumsum(u, dim=1)
            gap = self.clearance(poses.reshape(-1, 7)).reshape(poses.shape[:2])
            change = torch.diff(torch.cat([v0.expand(len(u), 1, 7), u], dim=1), dim=1)
            total = (weight * (((poses - target) / arm.speed) ** 2).sum(-1)).sum(-1) \
                + 1e-3 * ((u / arm.speed) ** 2).sum((1, 2)) + 1e-2 * ((change / arm.speed) ** 2).sum((1, 2)) \
                + 20.0 * ((torch.relu(change.abs() - arm.acceleration * STEP) / arm.speed) ** 2).sum((1, 2)) \
                + 2e3 * (torch.relu(KEEP - gap) ** 2).sum(-1) \
                + 1e2 * (torch.relu(poses - arm.upper) ** 2 + torch.relu(arm.lower - poses) ** 2).sum((1, 2))
            return total, gap

        for _ in range(self.iterations):
            optimizer.zero_grad()
            total, _ = cost(raw)
            total.sum().backward()
            optimizer.step()
        with torch.no_grad():
            total, gap = cost(raw)
            total = total + 1e3 * (gap.min(1).values < 0.01)  # a plan through something is the last one to pick
            best = int(total.argmin())
            return (torch.tanh(raw[best]) * top).numpy().astype(float), float(gap[best].min())
