import numpy as np

from catcher.trajectory.cloud_predictor import CloudPredictor
from catcher.trajectory.generate_main_rooms import sample_catchable, sample_setup, sample_weighted_cloud


def test_predicts_and_finds_bounces():
    errors, found, total = [], 0, 0
    for i in range(8):
        rng = np.random.default_rng([11, i])
        room, xy = sample_setup(4, rng, "fixed")
        pred = CloudPredictor(*sample_weighted_cloud(room, 4096, rng))
        th = sample_catchable(room, xy, 4, rng, require_board=True)
        if th is None:
            continue
        hits = [b.t for b in th.traj.bounces if b.t < th.times[th.catch_index] - 0.15]
        end = th.catch_index - 5
        for k in range(end):
            pred.observe(0.01 * k, th.pos[k] + rng.normal(0, 0.005, 3))
        found += sum(any(abs(t - b) < 0.03 for b in pred.bounce_times) for t in hits)
        total += len(hits)
        errors.append(np.linalg.norm(pred.predict(0.01 * th.catch_index)[0][0] - th.pos[th.catch_index]))
        assert pred.sample([0.01 * th.catch_index], 4).shape == (4, 1, 3)
    assert total > 2 and found >= total - 1
    assert np.median(errors) < 0.02
