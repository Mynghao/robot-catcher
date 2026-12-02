import numpy as np
import pytest

from catcher.ball_sim import GRAVITY, CompiledRoom, simulate
from catcher.room import Material, Room, Sphere, TriangleMesh
from catcher.trajectory.scenes import box_panels, icosphere

MAT = Material("fixed", restitution=0.5, friction=0.0)
EMPTY = dict(lo=np.full(3, -50.0), hi=np.full(3, 50.0))


def reflect(v, n, e=0.5):
    return v - (1 + e) * (v @ n) * n


def test_ball_dropped_on_top_of_a_sphere():
    room = Room([], spheres=[Sphere("sphere_0", [0, 0, 1.0], 0.5, MAT)], **EMPTY)
    traj = simulate(room, [0, 0, 3.0], [0, 0, 0], t_end=0.7)
    b = traj.bounces[0]
    assert b.t == pytest.approx(np.sqrt(2 * 1.5 / 9.81))
    np.testing.assert_allclose(b.position, [0, 0, 1.5], atol=1e-12)
    np.testing.assert_allclose(b.normal, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(b.v_out, [0, 0, 0.5 * np.sqrt(2 * 9.81 * 1.5)], atol=1e-9)
    assert b.panel_index == -1 and b.surface == "sphere_0"


def test_sphere_bounces_use_the_tangent_plane_at_the_contact():
    rng = np.random.default_rng(0)
    sphere = Sphere("sphere_0", [0.3, -0.2, 1.0], 0.6, MAT)
    room = Room([], spheres=[sphere], **EMPTY)
    hits = 0
    for _ in range(300):
        p0 = sphere.center + rng.normal(size=3) * 2.0
        if np.linalg.norm(p0 - sphere.center) < 0.7:
            continue
        v0 = (sphere.center + rng.normal(size=3) * 0.4 - p0) * rng.uniform(1.5, 4.0)
        traj = simulate(room, p0, v0, t_end=1.0, max_bounces=1)
        if not traj.bounces:
            continue
        b = traj.bounces[0]
        hits += 1
        assert np.linalg.norm(b.position - sphere.center) == pytest.approx(0.6, abs=1e-12)
        np.testing.assert_allclose(b.normal, (b.position - sphere.center) / 0.6, atol=1e-12)
        np.testing.assert_allclose(b.v_out, reflect(b.v_in, b.normal), atol=1e-12)
        # The contact is where the ballistic path first reaches the sphere, not a later crossing.
        t = np.linspace(0, b.t, 400)[:-1, None]
        path = p0 + v0 * t + 0.5 * GRAVITY * t**2
        assert np.linalg.norm(path - sphere.center, axis=1).min() > 0.6 - 1e-9
    assert hits > 100


def test_a_fine_mesh_sphere_behaves_like_a_sphere_and_has_no_leaks():
    vertices, faces = icosphere(3)
    mesh = TriangleMesh("mesh_0", vertices * 0.6 + [0, 0, 1.0], faces, MAT)
    room = Room([], meshes=[mesh], **EMPTY)
    compiled = CompiledRoom(room)
    rng = np.random.default_rng(1)
    for _ in range(400):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        p0 = np.array([0, 0, 1.0]) + 2.0 * direction
        # Fast and aimed near the centre, so gravity can't make it miss: every throw must hit.
        v0 = -direction * 40.0 + rng.normal(size=3)
        traj = simulate(room, p0, v0, t_end=0.2, max_bounces=1, compiled=compiled)
        assert traj.bounces, "ball passed through the mesh"
        b = traj.bounces[0]
        radius = np.linalg.norm(b.position - [0, 0, 1.0])
        assert 0.59 < radius <= 0.6 + 1e-9  # on a flat facet, just inside the true sphere
        radial = (b.position - [0, 0, 1.0]) / radius
        assert abs(b.normal @ radial) > 0.995
        np.testing.assert_allclose(b.v_out, reflect(b.v_in, b.normal), atol=1e-12)


def test_ball_aimed_at_shared_edges_and_corners_never_slips_through():
    vertices, faces = icosphere(1)
    mesh = TriangleMesh("mesh_0", vertices, faces, MAT)
    room = Room([], meshes=[mesh], **EMPTY)
    for vertex in vertices[:20]:
        for other in vertices[:6]:
            if np.allclose(vertex, -other):
                continue  # opposite corners: their midpoint is the centre, not a point on the surface
            target = 0.5 * (vertex + other) if not np.allclose(vertex, other) else vertex  # edge midpoint or corner
            p0 = 3.0 * target / np.linalg.norm(target)
            traj = simulate(room, p0, (target * 0.999 - p0) * 200.0, t_end=0.02, max_bounces=1)
            assert traj.bounces


def test_box_faces_point_outward_and_stop_the_ball():
    yaw = 0.6
    axes = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    center, half = np.array([1.0, 2.0, 0.5]), np.array([0.4, 0.3, 0.5])
    panels = box_panels("box_0", center, half, axes, MAT)
    assert len(panels) == 6
    for p in panels:
        assert (p.center - center) @ p.normal > 0
        local = np.abs((p.center - center) @ axes)
        assert np.isclose(local, half).sum() >= 1
    room = Room(panels, **EMPTY)
    rng = np.random.default_rng(2)
    for _ in range(200):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        p0 = center + 3.0 * direction
        traj = simulate(room, p0, -direction * 60.0, t_end=0.1, max_bounces=1)
        assert traj.bounces
        local = (traj.bounces[0].position - center) @ axes
        assert np.all(np.abs(local) <= half + 1e-9) and np.isclose(np.abs(local), half, atol=1e-9).any()


def test_compiled_room_gives_the_same_trajectory():
    vertices, faces = icosphere(1)
    room = Room(box_panels("box_0", np.array([2.0, 0, 0.5]), np.array([0.5, 0.5, 0.5]), np.eye(3), MAT),
                spheres=[Sphere("sphere_0", [0, 0, 0.5], 0.5, MAT)],
                meshes=[TriangleMesh("mesh_0", vertices * 0.5 + [-2.0, 0, 0.5], faces, MAT)], **EMPTY)
    compiled = CompiledRoom(room)
    rng = np.random.default_rng(3)
    for _ in range(50):
        p0, v0 = rng.uniform([-3, -1, 1.5], [3, 1, 3]), rng.normal(size=3) * 2
        a = simulate(room, p0, v0, t_end=2.0, max_bounces=3)
        b = simulate(room, p0, v0, t_end=2.0, max_bounces=3, compiled=compiled)
        assert len(a.bounces) == len(b.bounces)
        for x, y in zip(a.bounces, b.bounces):
            np.testing.assert_array_equal(x.position, y.position)


def test_ball_lobbed_from_below_a_box_top_lands_on_it():
    # The arc crosses the top's plane twice: going up beside the box, then coming down onto it.
    box = box_panels("box_0", np.array([0.0, 0.0, 0.5]), np.array([0.5, 0.5, 0.5]), np.eye(3), MAT)
    room = Room(box, **EMPTY)
    p0, target, t = np.array([-2.0, 0.0, 0.5]), np.array([0.1, 0.2, 1.0]), 0.8
    traj = simulate(room, p0, (target - p0) / t - 0.5 * GRAVITY * t, t_end=0.9)
    assert [b.surface for b in traj.bounces] == ["box_0_z+"]
    assert traj.bounces[0].t == pytest.approx(t)
    np.testing.assert_allclose(traj.bounces[0].position, target, atol=1e-9)


def test_ball_lobbed_onto_a_mesh_does_not_get_inside():
    vertices, faces = icosphere(2)
    mesh = TriangleMesh("mesh_0", vertices * 0.5 + [0, 0, 1.0], faces, MAT)
    room = Room([], meshes=[mesh], **EMPTY)
    rng = np.random.default_rng(0)
    bounced = 0
    for _ in range(100):
        # From below and to the side, aimed at a point on the upper half of the mesh.
        direction = rng.normal(size=3)
        direction[2] = abs(direction[2]) + 0.3
        target = np.array([0, 0, 1.0]) + 0.5 * direction / np.linalg.norm(direction)
        p0 = np.array([*rng.uniform(-3, 3, size=2), rng.uniform(-1.0, 0.4)])
        t = rng.uniform(0.5, 0.9)
        traj = simulate(room, p0, (target - p0) / t - 0.5 * GRAVITY * t, t_end=1.5)
        positions, _ = traj.sample(np.linspace(0, 1.5, 600))
        assert np.linalg.norm(positions - [0, 0, 1.0], axis=1).min() > 0.5 * 0.79  # an icosphere's faces dip inside
        bounced += bool(traj.bounces)
    assert bounced > 80  # the rest are aimed at the rim and slip past the flat faces
