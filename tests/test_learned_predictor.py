import numpy as np
import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.windows import build_windows
from learned_predictor import LearnedPredictor


def make_predictor():
    torch.manual_seed(0)
    return LearnedPredictor(model=TrajectoryModel(TrajectoryConfig()).eval())


def test_window_matches_training_windows():
    pred = make_predictor()
    cfg = pred.cfg
    positions = torch.randn(1, cfg.window_steps, 3)
    for n_hist in (2, 6, 10):
        ref = build_windows(positions, torch.tensor([49]), torch.tensor([n_hist]), cfg, noise_std=0.0)
        win = pred._window(list(positions[0, 50 - 5 * n_hist : 50].numpy()))
        K = cfg.max_history
        torch.testing.assert_close(win.chunks[:, :K], ref.chunks[:, :K])
        torch.testing.assert_close(win.time_offsets[:, :K], ref.time_offsets[:, :K])
        assert torch.equal(win.mask[:, :K], ref.mask[:, :K])
        torch.testing.assert_close(win.p_now, ref.p_now)


def test_interface_and_reset():
    pred = make_predictor()
    for i in range(9):
        pred.observe(i * 0.01, np.zeros(3))
    assert not pred.ready
    pred.observe(0.09, np.array([1.0, 2.0, 3.0]))
    assert pred.ready
    pos, vel = pred.predict(0.09)
    np.testing.assert_allclose(pos[0], [1, 2, 3])
    assert pred.predict(np.arange(0.1, 2.0, 0.1))[0].shape == (19, 3)
    assert pred.grid[-1] >= 0.09 + 2.0 - 1e-9
    pred.reset()
    assert not pred.ready
