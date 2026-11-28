"""The arm's pillar (scene.py) as room panels, so the ball bounces off it and the model sees it."""
import numpy as np

from .room import MATERIALS, Panel, Room

PILLAR_XY, PILLAR_RADIUS, PILLAR_HEIGHT = np.array([0.60, 0.25]), 0.06, 2.0   # same as scene.py
BALL_RADIUS = 0.033


def add_pillar(room: Room, xy=PILLAR_XY, sides: int = 8) -> Room:
    """Append a vertical prism. It is wider by the ball radius, because the simulated ball is a point."""
    r, up = PILLAR_RADIUS + BALL_RADIUS, np.array([0.0, 0.0, 1.0])
    half_w = r * np.tan(np.pi / sides) + 1e-3    # overlap slightly so nothing leaks through an edge
    for i in range(sides):
        a = 2 * np.pi * i / sides
        n = np.array([np.cos(a), np.sin(a), 0.0])
        room.panels.append(Panel(f"pillar_{i}", np.array([*xy, PILLAR_HEIGHT / 2]) + r * n, n, up,
                                 (PILLAR_HEIGHT / 2, half_w), MATERIALS["plywood"]))
    return room


def inside_pillar(p, xy=PILLAR_XY) -> bool:
    return bool(np.linalg.norm(np.asarray(p)[:2] - xy) < PILLAR_RADIUS + BALL_RADIUS + 0.02 and p[2] < PILLAR_HEIGHT)
