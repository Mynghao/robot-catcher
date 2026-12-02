import pytest
import torch

from catcher.catch.rollouts import predict_futures, tube_samples
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.evaluate import rollout
from catcher.trajectory.model import TrajectoryModel, build_wall_patches
from catcher.trajectory.windows import build_windows

SMALL = dict(d_model=32, n_heads=4, decoder_layers=3, wall_layers=1, n_points=512, n_patches=16, patch_size=8)
CONFIGS = {
    "slots": TrajectoryConfig(**SMALL),
    "times": TrajectoryConfig(**SMALL, time_frequencies=8, position_frequencies=4, max_history=24, future_chunks=12),
    "residual": TrajectoryConfig(**SMALL, time_frequencies=8, max_history=24, future_chunks=12, physics_residual=True),
}


def setup(name: str, windows: int = 5, seed: int = 0):
    cfg = CONFIGS[name]
    torch.manual_seed(seed)
    model = TrajectoryModel(cfg).eval()
    g = torch.Generator().manual_seed(seed)
    steps = (cfg.max_history + cfg.future_chunks) * cfg.chunk_len
    p0 = torch.rand(windows, 3, generator=g) * 2 - 1
    v0 = torch.rand(windows, 3, generator=g) * 8 - 4
    t = cfg.dt * torch.arange(steps, dtype=torch.float32)[None, :, None]
    positions = p0[:, None] + v0[:, None] * t + 0.5 * torch.tensor(cfg.gravity) * t**2
    cloud = torch.rand(cfg.n_points, 3, generator=g) * 6 - 3
    walls = model.encode_walls(*(x[None] for x in build_wall_patches(cloud, cfg)))  # (1, M, d)
    # Histories of different lengths, so some slots are padding.
    n_history = torch.randint(cfg.min_history, cfg.max_history + 1, (windows,), generator=g)
    n_history[0] = cfg.max_history
    t_now = torch.full((windows,), cfg.max_history * cfg.chunk_len - 1)
    batch = build_windows(positions, t_now, n_history, cfg)
    return model, batch, walls


def futures_of(model, batch, walls, samples=3, seed=1):
    K = batch.history_slots
    return predict_futures(model, batch.chunks[:, :K], batch.time_offsets[:, :K], batch.mask[:, :K], batch.p_now, walls[0],
                           batch.targets.shape[1], samples, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_mean_future_is_the_ordinary_rollout(name):
    model, batch, walls = setup(name)
    futures = futures_of(model, batch, walls)
    with torch.no_grad():
        expected = rollout(model, batch, walls.expand(batch.chunks.shape[0], -1, -1))
    assert torch.allclose(futures.mean, expected.mean, atol=5e-4)  # float32 through an untrained net: errors of order 1 would be bugs
    assert torch.allclose(futures.logvar, expected.logvar, atol=5e-3)
    # Asking for no samples changes nothing about the mean.
    alone = futures_of(model, batch, walls, samples=0)
    assert torch.allclose(alone.mean, futures.mean, atol=5e-4) and not alone.samples


@pytest.mark.parametrize("name", list(CONFIGS))
def test_every_future_is_what_the_model_predicts_from_the_chunks_fed_back(name):
    """The shortcut attention must agree with the model run on each whole sequence."""
    model, batch, walls = setup(name)
    futures = futures_of(model, batch, walls)
    K, N = batch.history_slots, batch.targets.shape[1]
    W, R = futures.fed.shape[:2]
    for r in range(R):
        chunks = torch.cat([batch.chunks[:, :K], batch.p_now[:, None, None] + futures.fed[:, r, :N - 1]], dim=1)
        with torch.no_grad():
            pred = model(chunks, batch.time_offsets, batch.mask, walls.expand(W, -1, -1), batch.p_now)
        assert torch.allclose(pred.mean[:, K - 1:], futures.predicted[:, r], atol=5e-4), r


def test_samplers_draw_what_they_say():
    model, batch, walls = setup("times")
    S = 4
    futures = futures_of(model, batch, walls, samples=S)
    assert futures.samples["chunk"].shape == futures.samples["shift"].shape == (5, S, 12, 5, 3)
    moved = futures.fed - futures.predicted
    assert torch.all(moved[:, 0] == 0)  # the mean future is fed back as it is
    shift = moved[:, 1 + S:]
    assert torch.allclose(shift, shift[:, :, :, :1].expand_as(shift), atol=1e-6)  # a rigid move of each chunk
    assert shift.abs().max() > 0
    jitter = moved[:, 1:1 + S]
    assert (jitter - jitter[:, :, :, :1]).abs().max() > 1e-4  # every step has its own draw
    # The chunk sampler keeps the model's means, the shift sampler the moved chunks.
    assert torch.equal(futures.samples["chunk"], futures.predicted[:, 1:1 + S])
    assert torch.equal(futures.samples["shift"], futures.fed[:, 1 + S:])
    # Futures differ from each other and repeat with the same seed.
    assert (futures.samples["shift"][:, 0] - futures.samples["shift"][:, 1]).abs().max() > 1e-4
    again = futures_of(model, batch, walls, samples=S)
    assert torch.equal(again.samples["shift"], futures.samples["shift"])


def test_shift_futures_are_displaced_by_z_times_the_spread_in_free_flight():
    """With an untrained physics-residual model every chunk is the ballistic continuation of the
    one before, so a moved chunk carries its move forward and the moves add up to z * spread."""
    model, batch, walls = setup("residual")
    S = 3
    futures = futures_of(model, batch, walls, samples=S, seed=3)
    z = torch.randn((5, S, 1, 3), generator=torch.Generator().manual_seed(3))
    rows = futures.predicted[:, 1 + S:]
    spread = None
    with torch.no_grad():
        K, N = batch.history_slots, batch.targets.shape[1]
        logvars = []
        for r in range(1 + S, 1 + 2 * S):
            chunks = torch.cat([batch.chunks[:, :K], batch.p_now[:, None, None] + futures.fed[:, r, :N - 1]], dim=1)
            pred = model(chunks, batch.time_offsets, batch.mask, walls.expand(5, -1, -1), batch.p_now)
            logvars.append(pred.logvar[:, K - 1:])
        spread = torch.stack(logvars, dim=1).exp().mean(dim=3, keepdim=True).sqrt()  # (W, S, N, 1, 3)
    displaced = futures.samples["shift"] - futures.mean[:, None]
    assert rows.shape == displaced.shape
    assert torch.allclose(displaced, (z[:, :, None] * spread).expand_as(displaced), atol=2e-4)


def test_tube_samples():
    mean, std = torch.zeros(7, 20, 3), torch.ones(7, 20, 3) * torch.arange(1, 21)[None, :, None]
    z = torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]])
    tubes = tube_samples(mean, std, z)
    assert tubes.shape == (7, 2, 20, 3)
    assert torch.equal(tubes[3, 1, 4], torch.tensor([0.0, 10.0, 0.0]))
    assert tube_samples(mean.numpy(), std.numpy(), z.numpy()).shape == (7, 2, 20, 3)
