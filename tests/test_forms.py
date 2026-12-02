"""Furniture in many forms (catcher/trajectory/forms.py)."""

from collections import Counter

import numpy as np
import pytest

from catcher.trajectory import forms
from catcher.trajectory.furnished import EMBED, Parts

HARD = ("hardwood", "steel", "hard_plastic", "plywood", "sheet_metal", "glass", "stone", "laminate", "wicker")


def build(kind: str, seed: int):
    rng = np.random.default_rng(seed)
    parts, roles = Parts(f"{kind}_0"), {}

    def pick(role, weights):
        roles[role] = forms.sample_material(rng, forms._choice(rng, weights))
        return roles[role]

    return parts, roles, forms.FORMS[kind](parts, rng, pick, 3.0)


@pytest.fixture(scope="module")
def built():
    return {kind: [build(kind, seed) for seed in range(400)] for kind in forms.FORMS}


def test_added_materials_are_ranges_like_the_rest():
    for low, high, f_low, f_high in forms.MATERIALS.values():
        assert 0.0 < low < high < 1.0 and 0.0 < f_low < f_high < 1.0
    assert set(forms.MATERIALS) > set(forms.furnished.MATERIALS)
    assert all(name in forms.MATERIALS for name in forms.SOFT)


def test_every_form_stands_on_the_floor_inside_the_footprint_it_reports(built):
    for kind, made in built.items():
        for parts, _, (half_x, half_y, low, high, mount) in made:
            reach = forms.corners(parts)
            assert mount in ("floor", "wallside") and low == 0.0
            assert np.abs(reach[:, 0]).max() == pytest.approx(half_x) and np.abs(reach[:, 1]).max() == pytest.approx(half_y)
            assert reach[:, 2].max() == pytest.approx(high)
            assert -2.5 * EMBED <= reach[:, 2].min() <= 0.0, (kind, parts.form)  # into the floor, and no deeper than a part is sunk
            assert 0.15 < half_x < 1.6 and 0.15 < half_y < 1.3 and 0.3 < high < 1.3, (kind, parts.form)


def test_every_part_is_a_closed_convex_solid(built):
    for made in built.values():
        for parts, _, _ in made[:120]:
            assert len(parts.box_starts) * 6 == len(parts.panels) and len(parts.convex) == len(parts.meshes)
            for mesh in parts.meshes:
                normals, areas = mesh.face_normals_and_areas()
                assert (areas > 0).all()
                depth = np.einsum("fj,vj->fv", normals, mesh.vertices) - np.einsum("fj,fj->f", normals, mesh.triangles[:, 0])[:, None]
                assert depth.max() < 1e-9, mesh.name
            for start in parts.box_starts:
                faces = parts.panels[start:start + 6]
                centre = np.mean([p.center for p in faces], axis=0)
                assert all(p.normal @ (p.center - centre) > 0 for p in faces)  # every face looks outward
                assert min(min(p.half_extents) for p in faces) >= 0.003  # nothing thinner than 6 mm


def test_one_builder_makes_many_different_things(built):
    seen = {kind: Counter(tuple(sorted(parts.form.items())) for parts, _, _ in made) for kind, made in built.items()}
    assert len(seen["chair"]) >= 30 and len(seen["table"]) >= 12 and len(seen["sofa"]) >= 12
    styles = {kind: Counter(parts.form["style"] for parts, _, _ in made) for kind, made in built.items()}
    assert set(styles["chair"]) == set(forms.CHAIRS) and set(styles["table"]) == set(forms.TABLES)
    assert set(styles["sofa"]) == set(forms.SOFAS)
    assert all(count >= 15 for counts in styles.values() for count in counts.values())


def test_the_form_says_what_a_part_is_made_of(built):
    by_style = {}
    for kind, made in built.items():
        for parts, roles, _ in made:
            by_style.setdefault((kind, parts.form["style"]), []).append((parts, roles))
    # Soft where a real one is soft...
    assert all(roles["body"].name in ("upholstery", "leather") and roles["cushion"].name == roles["body"].name
               for _, roles in by_style["chair", "armchair"] + by_style["sofa", "arms"] + by_style["sofa", "sectional"])
    assert all(roles["seat"].name in forms.SOFT for _, roles in by_style["chair", "office"])
    assert all(roles["cushion"].name in forms.SOFT and roles["frame"].name in HARD for _, roles in by_style["sofa", "wood_frame"])
    # ...hard where it is hard...
    assert all(roles["frame"].name in HARD for _, roles in by_style["chair", "folding"] + by_style["chair", "plastic"])
    assert all(roles["seat"].name in HARD for _, roles in by_style["chair", "plastic"])
    assert all(roles["top"].name in HARD and roles.get("legs", roles["top"]).name in HARD
               for style in forms.TABLES for _, roles in by_style["table", style])
    assert all(roles["legs"].name == "steel" for _, roles in by_style["table", "folding"])
    # ...and a mix where both happen: a dining chair's seat is wood more often than it is padded.
    padded = [parts.form["padded"] for parts, _ in by_style["chair", "dining"]]
    assert 0.2 < np.mean(padded) < 0.6
    soft_share = {kind: np.mean([m.name in forms.SOFT for _, roles in [(p, r) for (k, _), v in by_style.items() if k == kind for p, r in v]
                                 for m in roles.values()]) for kind in forms.FORMS}
    assert soft_share["sofa"] > 0.6 > soft_share["chair"] > 0.1 and soft_share["table"] == 0.0


def test_thin_members_are_as_thin_as_real_ones(built):
    # Steel tube legs a couple of centimetres across, wooden legs thicker, table tops thin and wide.
    for parts, roles, _ in built["chair"]:
        if parts.form["style"] == "folding" and roles["frame"].name == "steel":
            legs = [p for p in parts.panels if "_leg" in p.name]
            assert 0.015 < 2 * min(min(p.half_extents) for p in legs) < 0.025
    for parts, roles, (half_x, _, _, high, _) in built["table"]:
        tops = [p for p in parts.panels if "_top_" in p.name] or [m for m in parts.meshes if m.name.endswith("_top")]
        assert tops
        if parts.form["top"] == "rectangle":
            thickness = 2 * min(min(p.half_extents) for p in tops)
            assert thickness < 0.05 and thickness == pytest.approx(2 * (0.5 * (high - min(p.center[2] for p in tops))), abs=1e-9)


def test_a_sectional_is_centred_on_its_footprint_with_its_back_to_the_wall(built):
    for parts, _, (half_x, half_y, _, _, mount) in built["sofa"]:
        reach = forms.corners(parts)
        assert mount == "wallside"
        assert reach[:, 1].min() == pytest.approx(-half_y) and reach[:, 1].max() == pytest.approx(half_y, abs=0.03)
        back = [p for p in parts.panels if "_back_" in p.name or "_post" in p.name or "_rail" in p.name]
        assert min(p.center[1] for p in back) < -half_y + 0.2
