"""The simulator that knows a room's geometry and guesses its materials (catcher/trajectory/sim_floor.py)."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from catcher.trajectory import sim_floor
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import evaluate_split, score_windows
from catcher.trajectory.furnished import describe
from catcher.trajectory.generate_furnished import generate_furnished, make_plan
from catcher.trajectory.model import TrajectoryModel

CFG = replace(TrajectoryConfig(), n_points=1024, n_patches=32, patch_centers="density", use_normals=True, rooms_per_batch=2,
              position_frequencies=4, time_frequencies=8, max_history=60, future_chunks=12, history_sampling="clip",
              batch_size=16, d_model=32, decoder_layers=2, wall_layers=1)
PLAN = make_plan(train_scenes=6, clips=6, test_scenes=3, test_clips=6, val_scenes=3, val_clips=2)


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("floor")
    generate_furnished(root, PLAN, CFG, seed=5, shard_size=4, seconds=3.0, log=lambda *_: None)
    split = load_split(root, "test_objects", CFG)
    torch.manual_seed(0)
    model = TrajectoryModel(CFG)
    scores, windows = score_windows(model, split, 0.0, num_windows=48)
    pools = sim_floor.material_pools(root)
    errors = sim_floor.simulate_windows(root, "test_objects", split, windows, CFG, pools, samples=4)
    return root, split, model, scores, windows, pools, errors


def test_a_room_is_rebuilt_as_it_was_packed(scored):
    root = scored[0]
    meta = json.loads((root / "meta.json").read_text())
    with open(root / "scenes.jsonl") as lines:
        packed = [json.loads(line) for line in lines]
    for room in (0, 7, len(packed) - 1):
        assert describe(sim_floor.scene_of(meta, room)) == packed[room]


def test_scoring_windows_changes_no_score(scored):
    _, split, model, scores, windows, _, _ = scored
    assert evaluate_split(model, split, 0.0, num_windows=48) == pytest.approx(scores, nan_ok=True)
    assert windows.error.shape == (48, CFG.future_chunks, CFG.chunk_len)
    assert not windows.error.requires_grad


def test_true_materials_reproduce_the_clip_and_guessed_ones_do_not(scored):
    _, split, _, _, windows, _, errors = scored
    valid = windows.valid.expand_as(windows.error)
    assert set(errors) == set(sim_floor.PREDICTORS)
    assert float(errors["exact"][valid].max().sqrt()) < 1e-4  # stored positions are float32
    for name in ("floor", "prior_mean", "never_watches"):
        assert float(errors[name][valid].mean().sqrt()) > 1e-3
    # Before the first bounce after t_now no material matters, so every predictor is exact there.
    times = split.bounce_times[windows.throw]
    now = windows.t_now[:, None] * CFG.dt
    ahead = CFG.dt * torch.arange(1, CFG.future_chunks * CFG.chunk_len + 1)
    upcoming = torch.where(times > now, times, torch.inf).min(1).values
    before = (now + ahead < upcoming[:, None] - 1e-6) & windows.valid.expand(-1, -1, CFG.chunk_len).flatten(1)
    assert before.any()
    assert float(errors["never_watches"].flatten(1)[before].max().sqrt()) < 1e-4


def test_watching_every_material_leaves_nothing_to_guess(scored):
    root, split, _, _, windows, pools, errors = scored
    # With every window's history hidden from "floor" too it equals "never_watches": same draws, nothing known.
    blind = replace(split, bounce_times=split.bounce_times + 100.0)
    hidden = sim_floor.simulate_windows(root, "test_objects", blind, windows, CFG, pools, samples=4)
    assert torch.allclose(hidden["floor"], errors["never_watches"])
    # A pool that holds one value per kind makes the average of draws the single simulation.
    narrow = {key: values.mean(0, keepdims=True) for key, values in pools.items()}
    one = sim_floor.simulate_windows(root, "test_objects", split, windows, CFG, narrow, samples=3)
    assert torch.allclose(one["floor"], one["prior_mean"], atol=1e-9)
    assert torch.allclose(one["prior_mean"], errors["prior_mean"], atol=1e-9)


def test_held_out_kinds_fall_back_on_the_pool_of_all_objects(scored):
    root, _, _, _, _, pools, _ = scored
    assert {"floor", "wall", "ceiling", "object"} <= set(pools)
    assert not any(key.split("/")[0] in ("bench", "ottoman", "cone", "ladder", "arch", "torus") for key in pools)
    assert all(values.shape[1] == 2 and (values >= 0).all() and (values <= 1).all() for values in pools.values())
    parts = sum(len(v) for k, v in pools.items() if k not in ("floor", "wall", "ceiling", "object", "unknown"))
    assert len(pools["object"]) == parts


def test_the_split_by_part_scores_the_steps_after_one_bounce(scored):
    root, split, _, scores, windows, _, errors = scored
    parts = sim_floor.first_bounce_by_part(root, "test_objects", split, windows, errors, CFG, at_least=1)
    assert parts and all(0.0 <= s["coverage"] <= 1.0 and s["exact_rmse"] < 1e-4 for s in parts.values())
    named = [name for name in parts if name not in ("thin", "other_objects")]
    assert sum(parts[name]["windows"] for name in named) == int(
        sum(parts[name]["windows"] for name in named if name in ("floor", "wall", "ceiling", "unknown"))
        + sum(parts[name]["windows"] for name in ("thin", "other_objects") if name in parts))
    summary = sim_floor.summarize(split, windows, errors, CFG)
    assert summary["model"]["rollout_rmse"] == pytest.approx(scores["rollout_rmse"])
    assert summary["model"]["near_first_bounce_rmse"] == pytest.approx(scores["near_first_bounce_rmse"])
    assert summary["exact"]["rollout_rmse"] < 1e-4
