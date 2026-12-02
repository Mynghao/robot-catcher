"""The elasticity probe: reading a bounce's restitution out of positions, true and predicted."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.trajectory import elasticity
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.elasticity import (MIN_NORMAL_SPEED, bounce_stats, bounce_table, fit_flight, floor_sweep, implied_bounce,
                                           plan_probes, probe_bounces, shape_priors, summarize, summarize_sweep)
from catcher.trajectory.evaluate import Rollout
from catcher.trajectory.furnished import FLOORS, MATERIALS
from catcher.trajectory.generate_furnished import generate_furnished, make_plan
from catcher.trajectory.model import TrajectoryModel

CFG = replace(TrajectoryConfig(), n_points=1024, n_patches=32, patch_centers="density", use_normals=True, rooms_per_batch=2,
              position_frequencies=4, time_frequencies=8, max_history=60, future_chunks=12, history_sampling="clip",
              batch_size=16, d_model=32, decoder_layers=2, wall_layers=1)
PLAN = make_plan(train_scenes=12, clips=10, test_scenes=6, test_clips=12, val_scenes=2, val_clips=2)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("furnished")
    generate_furnished(root, PLAN, CFG, seed=5, shard_size=8, seconds=3.0, log=lambda *_: None)
    return root


@pytest.fixture
def oracle(monkeypatch):
    """A model whose rollout is the truth: the probe should then read back the true restitution."""
    monkeypatch.setattr(elasticity, "rollout", lambda model, batch, walls, wall_index=None:
                        Rollout(batch.targets, torch.zeros_like(batch.targets)))
    return TrajectoryModel(CFG)


def test_a_bounce_is_read_back_from_samples_of_the_two_flights():
    rng = np.random.default_rng(0)
    n = 200
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    v_in = rng.normal(size=(n, 3)) * 3
    v_in -= np.maximum((v_in * normal).sum(1), 0)[:, None] * normal * 2  # heading into the surface
    v_in += rng.normal(size=(n, 3))[:, [0]] * np.cross(normal, [0.3, 0.5, 0.8]) * 2  # and along it
    e, f = rng.uniform(0.02, 0.95, n), rng.uniform(0.05, 0.75, n)
    into = (v_in * normal).sum(1)
    v_out = (1 - f)[:, None] * (v_in - into[:, None] * normal) - (e * into)[:, None] * normal
    gravity = np.array(CFG.gravity)
    tau = 0.01 * np.arange(1, 9)[None, :] + rng.uniform(0, 0.01, (n, 1))
    points = v_out[:, None] * tau[..., None] + 0.5 * gravity * tau[..., None] ** 2 + rng.normal(size=(n, 1, 3))
    valid = np.ones_like(tau, dtype=bool)
    valid[:, 5:] = rng.random((n, 3)) < 0.5
    _, fitted = fit_flight(points, tau, valid, gravity)
    np.testing.assert_allclose(fitted, v_out, atol=1e-9)
    e_hat, f_hat = implied_bounce(fitted, v_in, normal)
    np.testing.assert_allclose(e_hat, e, atol=1e-8)
    sliding = np.isfinite(f_hat)
    assert sliding.sum() > 50
    np.testing.assert_allclose(f_hat[sliding], f[sliding], atol=1e-8)
    # Carrying straight on, as if nothing were there, reads as a restitution of minus one.
    np.testing.assert_allclose(implied_bounce(v_in, v_in, normal)[0], -1.0)


def test_the_table_recovers_normals_and_restitution_from_stored_positions(dataset):
    table = bounce_table(dataset, "test_rooms", CFG)
    ok = table["ok"]
    assert ok.mean() > 0.5
    np.testing.assert_allclose(np.linalg.norm(table["normal"][ok], axis=1), 1.0, atol=1e-9)
    names = table["key_names"]
    floor = ok & (table["key"] == names.index("floor")) & (table["speed_n"] > 0.5)
    assert floor.sum() > 10
    np.testing.assert_allclose(table["normal"][floor], [[0.0, 0.0, 1.0]] * floor.sum(), atol=5e-3)
    # Floors are one of the floor materials, and each bounce's restitution is in its material's range.
    for i in np.flatnonzero(ok):
        low, high = MATERIALS[table["material_names"][table["material"][i]]][:2]
        assert low - 1e-3 <= table["e"][i] <= high + 1e-3
    assert {table["material_names"][m] for m in table["material"][floor]} <= set(FLOORS)
    # A second bounce off the same floor has seen it once.
    again = table["seen_same"] > 0
    assert again.any() and (table["index"][again] > 0).all()
    assert (table["t_prev"][table["index"] == 0] == -np.inf).all()


def test_shape_priors_are_what_training_scenes_show(dataset):
    priors = shape_priors(dataset, "train")
    low = min(MATERIALS[m][0] for m in FLOORS)
    high = max(MATERIALS[m][1] for m in FLOORS)
    assert low <= priors["floor"]["mean"] <= high and priors["floor"]["bounces"] > 20
    assert all("/" in key or key in ("floor", "wall", "ceiling") for key in priors)


def test_an_oracle_reads_back_every_true_restitution(dataset, oracle):
    split = load_split(dataset, "test_rooms", CFG)
    table = plan_probes(bounce_table(dataset, "test_rooms", CFG), split.lengths.numpy(), CFG)
    use = table["ok"] & table["probed"] & (table["speed_n"] >= MIN_NORMAL_SPEED)
    assert use.sum() > 30
    # The hidden history is never longer than the watched one, and equal for a first bounce.
    assert (table["history_hidden"] <= table["history_watched"]).all()
    first = table["index"] == 0
    assert (table["history_hidden"][first & table["probed"]] == table["history_watched"][first & table["probed"]]).all()
    assert (table["history_hidden"][table["probed"]] >= CFG.min_history).all()
    # Encoding the rooms keeps no graph: with one, a few thousand rooms don't fit on a GPU.
    assert not elasticity.encode_rooms(oracle, split).requires_grad
    tokens = torch.zeros(1)
    watched = probe_bounces(oracle, split, table, noise_std=0.002, tokens=tokens)
    hidden = probe_bounces(oracle, split, table, noise_std=0.002, hide_earlier=True, tokens=tokens)
    assert np.isnan(watched["e_hat"][~table["probed"]]).all()
    np.testing.assert_allclose(watched["e_hat"][use], table["e"][use], atol=5e-3)
    np.testing.assert_allclose(hidden["e_hat"][use], table["e"][use], atol=5e-3)
    np.testing.assert_allclose(watched["e_check"][use], table["e"][use], atol=5e-3)
    summary = summarize(table, watched, hidden, shape_priors(dataset, "train"))
    assert summary["bounces"]["fast_enough"] == use.sum()
    assert summary["new"]["watched"]["slope"] == pytest.approx(1.0, abs=0.02)
    assert summary["new"]["watched"]["mae"] < 5e-3
    assert summary["estimator_check"]["p99_abs_error"] < 5e-3


def test_stats_tell_following_the_shape_from_following_the_surface():
    rng = np.random.default_rng(1)
    prior = rng.choice([0.1, 0.3, 0.45, 0.6, 0.7, 0.85], size=4000)
    e = prior + rng.uniform(-0.08, 0.08, size=4000)
    by_shape = bounce_stats(prior + rng.normal(0, 0.02, 4000), e, prior)
    assert by_shape["follows_shape"] == pytest.approx(1.0, abs=0.02) and by_shape["follows_surface"] == pytest.approx(0.0, abs=0.05)
    assert by_shape["mae"] == pytest.approx(by_shape["mae_prior"], abs=0.01)
    by_surface = bounce_stats(e + rng.normal(0, 0.02, 4000), e, prior)
    assert by_surface["follows_shape"] == pytest.approx(1.0, abs=0.02) and by_surface["follows_surface"] == pytest.approx(1.0, abs=0.05)
    assert by_surface["slope"] == pytest.approx(1.0, abs=0.02)
    blind = bounce_stats(np.full(4000, 0.5) + rng.normal(0, 0.02, 4000), e, prior)
    assert abs(blind["slope"]) < 0.02 and abs(blind["follows_shape"]) < 0.02
    assert bounce_stats(np.full(5, 0.5), np.full(5, 0.5)) == {"bounces": 5}


def test_the_floor_sweep_changes_only_the_floor(oracle):
    values = (0.3, 0.6, 0.9)
    split, table = floor_sweep(CFG, scenes=4, throws=2, values=values, seed=11)
    throws = table["throw"].max() + 1
    assert throws >= 3 and split.positions.shape[0] == throws * len(values)
    for throw in range(throws):
        rows = (table["throw"] == throw) & (table["index"] == 0)
        # Up to the first bounce every version of a throw is the same flight.
        assert np.ptp(table["t"][rows]) < 1e-9 and np.ptp(table["v_in"][rows], axis=0).max() < 1e-9
        clips = table["clip"][rows]
        upto = int(table["t"][rows][0] / CFG.dt)
        assert torch.equal(split.positions[clips[0], :upto], split.positions[clips[-1], :upto])
        assert not torch.equal(split.positions[clips[0]], split.positions[clips[-1]])
    np.testing.assert_allclose(table["e"], np.array(values)[table["value"]])
    np.testing.assert_allclose(table["normal"], [[0.0, 0.0, 1.0]] * len(table["e"]), atol=1e-12)
    assert (table["speed_n"] >= MIN_NORMAL_SPEED - 1e-9).all()
    tokens = torch.zeros(1)
    watched = probe_bounces(oracle, split, table, noise_std=0.0, tokens=tokens)
    hidden = probe_bounces(oracle, split, table, noise_std=0.0, hide_earlier=True, tokens=tokens)
    summary = summarize_sweep(table, watched, hidden)
    assert summary["throws"] >= 2
    np.testing.assert_allclose(summary["second_bounce_watched"]["e_hat_by_value"], values, atol=5e-3)
    np.testing.assert_allclose(summary["second_bounce_hidden"]["e_hat_by_value"], values, atol=5e-3)
    assert summary["second_bounce_watched"]["slope"] == pytest.approx(1.0, abs=0.02)
