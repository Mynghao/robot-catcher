"""A room's scan made worse in the ways a real one is: seen from one place, with noise on every
point, and with normals worked out from the points rather than known.

The datasets' clouds are exact and complete (catcher.trajectory.scenes.SurfaceSampler). These
make from one of them what a depth camera at `view` would give, for testing a predictor on it.
"""

from __future__ import annotations

import numpy as np
import torch


def visible_from(points: np.ndarray, normals: np.ndarray, view: np.ndarray, pixel: float = 3.0, slack: float = 0.15) -> np.ndarray:
    """(P,) bool: the points a camera at `view` sees. A point is seen if its surface faces the
    camera and nothing is nearer along its line of sight: in each `pixel`-degree cell of the
    camera's view, the points within `slack` metres of the nearest one."""
    ray = points - view
    distance = np.linalg.norm(ray, axis=1)
    facing = np.einsum("ij,ij->i", normals, -ray) > 0.0
    # Cells of a cube around the camera, which are about the same size whichever way it looks.
    major = np.abs(ray).argmax(1)
    along = np.take_along_axis(ray, major[:, None], axis=1)[:, 0]
    others = np.stack([np.take_along_axis(ray, ((major + k) % 3)[:, None], axis=1)[:, 0] for k in (1, 2)], axis=1)
    grid = np.floor(others / np.maximum(np.abs(along), 1e-9)[:, None] / np.tan(np.radians(pixel))).astype(np.int64)
    cell = (2 * major + (along > 0)) * 10**8 + (grid[:, 0] + 5000) * 10**4 + grid[:, 1] + 5000
    _, index = np.unique(cell, return_inverse=True)
    nearest = np.full(index.max() + 1, np.inf)
    np.minimum.at(nearest, index[facing], distance[facing])
    return facing & (distance <= nearest[index] + slack)


def estimated_normals(points: np.ndarray, toward: np.ndarray, neighbours: int = 12, rows: int = 2048) -> np.ndarray:
    """Unit normals from each point's nearest neighbours (the direction they spread least in),
    turned to the side `toward` is on: a point (3,), such as the camera, or a direction for each point (P, 3)."""
    p = torch.from_numpy(points).float()
    out = []
    for i in range(0, len(p), rows):
        near = p[torch.cdist(p[i:i + rows], p).topk(min(neighbours, len(p)), largest=False).indices]  # (rows, k, 3)
        centred = (near - near.mean(1, keepdim=True)).double()
        out.append(torch.linalg.eigh(centred.transpose(1, 2) @ centred).eigenvectors[:, :, 0])
    normals = torch.cat(out).numpy()
    side = toward - points if np.ndim(toward) == 1 else toward
    return normals * np.where(np.einsum("ij,ij->i", normals, side) < 0.0, -1.0, 1.0)[:, None]


def degrade(points: np.ndarray, normals: np.ndarray, is_object: np.ndarray, rng: np.random.Generator, noise: float = 0.0,
            view: np.ndarray | None = None, estimate: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scan (points, normals, is_object) as a camera gives it: only what is seen from `view`,
    each point moved by `noise` metres (standard deviation, each axis), and with `estimate` the
    normals worked out from the result. Without a view the normals keep the side the true ones had."""
    if view is not None:
        keep = visible_from(points, normals, np.asarray(view, float))
        points, normals, is_object = points[keep], normals[keep], is_object[keep]
    if noise > 0:
        points = points + rng.normal(0.0, noise, points.shape)
    if estimate:
        normals = estimated_normals(points, normals if view is None else np.asarray(view, float))
    return points, normals, is_object
