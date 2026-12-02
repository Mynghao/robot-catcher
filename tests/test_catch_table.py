import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from catcher.catch.analysis import energy_score, mcnemar, paired_difference, spearman, wilson
from catcher.catch.arm import Arm, ArmSim
from catcher.catch.episode import Method, run_episode
from catcher.catch.planner import PlanConfig
from catcher.catch.table import STRIDE, load_throws, predict_shard, save_shard, select_throws, window_steps
from catcher.mujoco_scene import build_model
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import Split
from catcher.trajectory.evaluate import rollout
from catcher.trajectory.model import TrajectoryModel, build_wall_patches
from catcher.trajectory.windows import build_windows

ROOT = Path(__file__).resolve().parent.parent
CFG = TrajectoryConfig(d_model=32, n_heads=4, decoder_layers=2, wall_layers=1, n_points=512, n_patches=16, patch_size=8,
                       time_frequencies=8, max_history=120, future_chunks=40)
GRAVITY = np.array([0.0, 0.0, -9.81])


def make_split(seed: int = 0, lobs: int = 6, strays: int = 3) -> Split:
    """Lobs that come down through the arm's reach, and throws that never come near, in two rooms."""
    rng = np.random.default_rng(seed)
    t = CFG.dt * np.arange(600)[:, None]
    paths, lengths = [], []
    for i in range(lobs + strays):
        aim = np.array([rng.uniform(0.4, 0.6), rng.uniform(-0.25, 0.25), rng.uniform(0.6, 0.9)]) + (0.0 if i < lobs else [0.0, 4.0, 0.0])
        origin = np.array([rng.uniform(3.0, 4.0), rng.uniform(-1.0, 1.0), rng.uniform(1.0, 1.5)])
        flight = rng.uniform(0.9, 1.3)
        path = origin + (aim - origin - 0.5 * GRAVITY * flight**2) / flight * t + 0.5 * GRAVITY * t**2
        landed = int(np.argmax(path[:, 2] < 0.0))
        path[landed:] = path[landed]  # the ball stops where it comes down
        paths.append(path)
        lengths.append(landed)
    g = torch.Generator().manual_seed(seed)
    rooms = [build_wall_patches(torch.rand(CFG.n_points, 3, generator=g) * 6 - 3, CFG) for _ in range(2)]
    return Split(torch.tensor(np.array(paths), dtype=torch.float32), torch.arange(lobs + strays) % 2,
                 torch.stack([r[0] for r in rooms]), torch.stack([r[1] for r in rooms]), lengths=torch.tensor(lengths),
                 bounce_times=torch.full((lobs + strays, 4), float("inf")))


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    out = tmp_path_factory.mktemp("catch")
    torch.manual_seed(0)
    model = TrajectoryModel(CFG).eval()
    split = make_split()
    rows, ends = select_throws(split.positions.numpy(), split.lengths.numpy(), CFG.dt)
    order = np.argsort(split.room_index[torch.from_numpy(rows)].numpy(), kind="stable")
    rows, ends = rows[order], ends[order]
    arrays = predict_shard(model, split, rows, ends, "cpu", samples=4, horizon_chunks=40, rows_per_batch=40)
    meta = {"run": "test", "step": 0, "samples": 4, "dt": CFG.dt, "stride": STRIDE, "points": 100, "split": "test_rooms", "shard": 0}
    save_shard(out / "shard_00000.npz", arrays, meta)
    (out / "index.json").write_text(json.dumps({
        "settings": meta, "splits": {"test_rooms": {"clips": 9, "catchable": len(rows), "used": len(rows)}},
        "shards": [{"file": "shard_00000.npz", "split": "test_rooms", "throws": len(rows)}]}))
    return out, model, split, rows, ends, arrays


def test_only_throws_that_can_be_caught_are_chosen(table):
    _, _, split, rows, ends, _ = table
    assert sorted(rows.tolist()) == [0, 1, 2, 3, 4, 5]
    assert (ends < split.lengths.numpy()[rows]).all() and (ends > 60).all()
    assert list(window_steps(40, 5, 2)) == [9, 14, 19, 24, 29, 34]


def test_table_holds_the_models_rollouts(table):
    _, model, split, rows, ends, arrays = table
    assert arrays["mean"].shape[1:] == (100, 3) and arrays["samples_shift"].shape[1:] == (4, 100, 3)
    assert arrays["windows"].sum() == len(arrays["window_step"]) == len(arrays["mean"])
    # One update, checked against the ordinary rollout.
    i, u = 2, 7
    w = int(arrays["first_window"][i]) + u
    step = int(arrays["window_step"][w])
    t_now = torch.tensor([step])
    batch = build_windows(split.positions[int(rows[i])][None], t_now, (t_now + 1) // CFG.chunk_len, CFG)
    walls = model.encode_walls(*split.room_patches(split.room_index[int(rows[i])][None]))
    with torch.no_grad():
        expected = rollout(model, batch, walls)
    metres = ((batch.p_now[:, None, None] + expected.mean) * CFG.length_scale).flatten(1, 2)[0, STRIDE - 1::STRIDE]
    assert np.allclose(arrays["mean"][w], metres.numpy(), atol=5e-3)  # float16 on the way
    spread = (torch.exp(0.5 * expected.logvar) * CFG.length_scale).flatten(1, 2)[0, STRIDE - 1::STRIDE]
    assert np.allclose(arrays["std"][w], spread.numpy(), rtol=0.02, atol=1e-3)
    # A throw's shift futures keep their draw from one update to the next: in the first chunk, where
    # nothing has been fed back yet, each is moved from the mean to the same side every time.
    first = slice(int(arrays["first_window"][i]), int(arrays["first_window"][i] + arrays["windows"][i]))
    moved = arrays["samples_shift"][first, :, 0].astype(float) - arrays["mean"][first, None, 0].astype(float)
    assert (np.sign(moved) == np.sign(moved[:1])).mean() > 0.97  # all but where float16 rounds a small move away
    other = int(arrays["first_window"][i + 1])
    elsewhere = arrays["samples_shift"][other, :, 0].astype(float) - arrays["mean"][other, None, 0].astype(float)
    assert (np.sign(elsewhere) != np.sign(moved[0])).any()  # another throw has other draws


def test_throws_load_back_with_paths_on_one_clock(table):
    out, _, split, rows, ends, arrays = table
    throws, meta = load_throws(out / "shard_00000.npz")
    assert len(throws) == 6 and meta["split"] == "test_rooms"
    throw = throws[0]
    assert throw.key[:2] == ("test_rooms", int(rows[0])) and throw.end_step == ends[0]
    for update in (0, 1):  # made at an odd step and at an even one
        times = throw.times(update)
        steps = np.round(times / throw.dt).astype(int)
        assert (steps % 2 == 0).all() and steps[0] > throw.window_step[update]
        flying = steps < throw.length - 2  # halfway between two points is off a parabola by half a millimetre, and by more where it ends
        assert np.allclose(throw.paths("truth", update, 1)[0][flying], throw.truth[steps[flying]], atol=1e-3)
    assert throw.paths("shift", 3, 4).shape == (4, 99, 3) and throw.paths("tube", 3, 3, np.zeros((3, 3))).shape == (3, 99, 3)
    assert np.allclose(throw.paths("tube", 3, 3, np.zeros((3, 3)))[1], throw.paths("mean", 3, 1)[0])
    # A straight throw is what a parabola fitted to the last tenth of a second says it is.
    update = 6
    steps = np.round(throw.times(update) / throw.dt).astype(int)
    flying = steps < throw.length
    assert np.allclose(throw.paths("ballistic", update, 1)[0][flying], throw.truth[steps[flying]], atol=2e-3)
    step, bounces = throw.first_chance(PlanConfig())
    assert 20 <= step <= throw.end_step and bounces == 0
    bare, _ = load_throws(out / "shard_00000.npz", predictions=False)
    assert bare[0].mean is None and np.array_equal(bare[0].truth, throw.truth)


def test_episodes_run_from_the_table(table):
    out, *_ = table
    throws, _ = load_throws(out / "shard_00000.npz")
    model = build_model()
    arm, sim = Arm(model), ArmSim(model)
    caught = [run_episode(t, Method("oracle", "truth"), sim, arm)["caught"] for t in throws]
    assert sum(caught) >= 4  # lobs with a second to see them coming
    for method in (Method("mean", "mean"), Method("mean_commit", "mean", "commit"), Method("tube", "tube", futures=4),
                   Method("chunk", "chunk", futures=4), Method("shift", "shift", futures=4)):
        result = run_episode(throws[0], method, sim, arm)
        assert result["plans"] > 5 and np.isfinite(result["closest"])


def test_scripts_run_and_report(table):
    out, *_ = table
    run = lambda *args: subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    done = run("scripts/run_catch_eval.py", "--table", str(out), "--methods", "oracle", "oracle_commit", "ballistic", "mean_commit", "mean", "tube", "shift")
    assert done.returncode == 0, done.stderr[-2000:]
    again = run("scripts/run_catch_eval.py", "--table", str(out), "--methods", "oracle")
    assert again.returncode == 0 and "caught" not in again.stdout  # already there: nothing redone
    done = run("scripts/report_catch.py", "--table", str(out))
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads((out / "report.json").read_text())
    catching = report["catching"]
    assert catching["oracle"]["all"]["n"] == 6 and catching["oracle"]["all"]["rate"] >= 4 / 6
    assert catching["ballistic"]["all"]["rate"] >= 4 / 6  # no bounces here, so a parabola is right
    assert catching["mean"]["all"]["rate"] <= catching["oracle"]["all"]["rate"]  # an untrained model knows nothing
    assert set(catching["oracle"]["versus"]) == {"mean_commit", "mean", "tube"}
    versus = catching["oracle"]["versus"]["mean"]["all"]
    assert versus["difference"] == pytest.approx(catching["oracle"]["all"]["rate"] - catching["mean"]["all"]["rate"])
    assert catching["oracle"]["by_bounces"]["0"]["n"] == 6 and catching["oracle"]["by_split_and_bounces"]["test_rooms"]["0"]["n"] == 6
    assert catching["oracle"]["of_oracle_catches"]["all"]["rate"] == 1.0
    assert catching["mean"]["of_oracle_catches"]["all"]["n"] == catching["oracle"]["all"]["caught"]
    predictions = report["predictions"]["all"]
    assert predictions["samplers"] == ["chunk", "shift", "tube"] and predictions["lead_0p5_to_1s"]["points"] > 0
    assert "energy_score" in predictions["lead_0p5_to_1s"]["shift"]
    assert "## Catching" in (out / "report.md").read_text()


def test_statistics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    assert spearman(x, np.exp(x)) == pytest.approx(1.0) and spearman(x, -x) == pytest.approx(-1.0)
    assert abs(spearman(x, rng.normal(size=500))) < 0.15
    low, high = wilson(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    a = np.array([True] * 30 + [False] * 10)
    b = np.array([True] * 20 + [False] * 20)
    assert mcnemar(a, a) == 1.0 and mcnemar(a, b) == pytest.approx(2 * 0.5**10)
    paired = paired_difference(a, b, np.arange(40))
    assert paired["difference"] == pytest.approx(0.25) and paired["low"] > 0 and paired["only_first"] == 10
    # Throws that all sit in one room say nothing about spread: the interval collapses onto the difference.
    assert paired_difference(a, b, np.zeros(40))["low"] == pytest.approx(0.25)
    # The energy score: a single sample scores its distance, and of sets with the right centre the honest spread wins.
    truth = rng.normal(size=(4000, 3))
    assert np.allclose(energy_score(np.zeros((1, 4000, 3)), truth), np.linalg.norm(truth, axis=1))
    scores = {s: energy_score(s * rng.normal(size=(16, 4000, 3)), truth).mean() for s in (0.3, 1.0, 3.0)}
    assert scores[1.0] < scores[0.3] and scores[1.0] < scores[3.0]
