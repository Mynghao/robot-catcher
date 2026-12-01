"""Throw table for the RL catch task: stage 4 rooms with the pillar, plus what the predictor said during each throw.

Per throw (arrays over N throws):
  pos (T, 3)       true ball position every 0.02 s
  obs (T, 3)       the same with 5 mm noise
  pred (U, M, 3)   predicted positions at upd_t[j] + 0.05 * (1..M), made from noisy history only
  pred_std (U, M, 3)  the model's own standard deviation for each of those (checkpoints only)
  t_enter, hits_board, hits_pillar
Update j uses the first 10 + 5 j observations at 100 Hz, so it is available from upd_t[j] on.

  python gen_rl_table.py --checkpoint outputs/trajectory/s4_walls/model.pt --rooms 800 --out data/rl_table.npz
  python gen_rl_table.py --cloud --rooms 800 --out data/rl_table_cloud.npz     # physics on the point cloud
  python gen_rl_table.py --oracle --rooms 20 --out data/rl_table_smoke.npz      # true future as the prediction
"""
import argparse
from multiprocessing import Pool

import numpy as np
import torch

from catcher.pillar import PILLAR_XY
from catcher.trajectory.cloud_predictor import CloudPredictor
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.evaluate import rollout
from catcher.trajectory.generate_main_rooms import sample_catchable, sample_setup, sample_weighted_cloud, wall_inputs
from learned_predictor import load_trajectory_model
from catcher.trajectory.windows import WindowBatch

STEPS, M, NOISE, STRIDE = 200, 40, 0.005, 5
UPDATES = (STEPS - 10) // 5 + 1


def build_room(job):
    i, seed, per_room, cloud = job
    rng = np.random.default_rng([seed, i])
    room, xy = sample_setup(4, rng, "fixed")
    out = []
    for _ in range(per_room):
        th = sample_catchable(room, xy, 1 if rng.random() < 0.15 else 4, rng, board_bias=0.5)
        if th is None or th.times[th.catch_index] < 0.5:    # too early for the arm to react
            continue
        fine, _ = th.traj.sample(0.01 * np.arange(STEPS))
        names = [room.panels[b.panel_index].name for b in th.traj.bounces if b.t <= th.times[th.catch_index]]
        out.append((fine, fine + rng.normal(0, NOISE, fine.shape), th.times[th.catch_index],
                    any(n.startswith("board") for n in names), any(n.startswith("pillar") for n in names)))
    pred = cloud_predictions(room, i, [t[1] for t in out]) if cloud and out else None
    return i, room, out, pred


def cloud_predictions(room, i, observed):
    p = CloudPredictor(*sample_weighted_cloud(room, TrajectoryConfig().n_points, np.random.default_rng([7, i])))
    out = np.zeros((len(observed), UPDATES, M, 3))
    for n, obs in enumerate(observed):
        p.reset()
        for k in range(STEPS):
            p.observe(0.01 * k, obs[k])
            if k >= 9 and (k - 9) % 5 == 0:
                out[n, (k - 9) // 5] = p.predict(0.01 * (k + STRIDE * np.arange(1, M + 1)))[0]
    return out


def windows(history, cfg):
    """Batched inference windows (B, L, 3) -> WindowBatch; L is a multiple of chunk_len."""
    B, L, _ = history.shape
    C, K = cfg.chunk_len, cfg.max_history
    n = min(K, L // C)
    dev = history.device
    chunks = torch.zeros(B, cfg.num_tokens, C, 3, device=dev)
    offsets = torch.zeros(B, cfg.num_tokens, device=dev)
    mask = torch.zeros(B, cfg.num_tokens, dtype=torch.bool, device=dev)
    chunks[:, K - n : K] = history[:, L - n * C :].reshape(B, n, C, 3) / cfg.length_scale
    offsets[:, K - n : K] = -cfg.dt * (C * torch.arange(n, 0, -1, device=dev) - 1)
    mask[:, K - n : K] = True
    return WindowBatch(chunks, offsets, mask, None, chunks[:, K - 1, C - 1])


@torch.no_grad()
def predict(model, walls, obs, device, with_std=False):
    """obs (B, STEPS, 3) -> (B, UPDATES, M, 3), and the same shape of standard deviations if with_std.

    Past the model's 0.5 s block, the rollout feeds its own means back in. Each later block starts from where
    the last one ended, so its deviation adds (in quadrature) the deviation at the end of the previous block."""
    cfg, out, stds = model.cfg, [], []
    for j in range(UPDATES):
        e = 10 + 5 * j
        path = obs[:, max(0, e - cfg.max_history * cfg.chunk_len) : e]
        made, spread = [], []
        while sum(x.shape[1] for x in made) < M * STRIDE:
            batch = windows(path, cfg)
            result = rollout(model, batch, walls)
            mean = result.mean.flatten(1, 2)
            own = torch.exp(0.5 * result.logvar.flatten(1, 2)) * cfg.length_scale
            if spread:
                own = torch.sqrt(own**2 + spread[-1][:, -1:] ** 2)
            spread.append(own)
            new = (batch.p_now[:, None] + mean) * cfg.length_scale
            made.append(new)
            path = torch.cat([path, new], dim=1)[:, -cfg.max_history * cfg.chunk_len :]
        out.append(torch.cat(made, 1)[:, STRIDE - 1 : M * STRIDE : STRIDE])
        stds.append(torch.cat(spread, 1)[:, STRIDE - 1 : M * STRIDE : STRIDE])
    return (torch.stack(out, 1), torch.stack(stds, 1)) if with_std else torch.stack(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--rooms", type=int, default=800)
    ap.add_argument("--per-room", type=int, default=12)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--uncertain-only", action="store_true", help="keep throws that hit a board or the pillar")
    args = ap.parse_args()
    assert args.oracle + args.cloud + bool(args.checkpoint) == 1, "pass exactly one of --oracle, --cloud and --checkpoint"
    if args.checkpoint:
        model = load_trajectory_model(args.checkpoint).to(args.device)
        blank = model.no_walls
    cols = {k: [] for k in ("pos", "obs", "pred", "t_enter", "hits_board", "hits_pillar", "room")}
    if args.checkpoint:
        cols["pred_std"] = []
    with Pool() as pool:
        for i, room, throws, pred in pool.imap(build_room, [(i, args.seed, args.per_room, args.cloud) for i in range(args.rooms)]):
            if args.uncertain_only:
                keep = [n for n, t in enumerate(throws) if t[3] or t[4]]
                throws = [throws[n] for n in keep]
                pred = None if pred is None else pred[keep]
            if not throws:
                continue
            fine, obs = (np.stack([t[k] for t in throws]) for k in (0, 1))
            if args.oracle:
                idx = np.minimum(np.array([[9 + 5 * j + STRIDE * (m + 1) for m in range(M)] for j in range(UPDATES)]), STEPS - 1)
                pred = fine[:, idx]
            elif args.checkpoint:
                p, c = wall_inputs(room, model.cfg, np.random.default_rng([7, i]))
                if blank:
                    p, c = torch.zeros_like(p), torch.zeros_like(c)
                with torch.no_grad():
                    walls = model.encode_walls(p[None].to(args.device), c[None].to(args.device)).expand(len(throws), -1, -1)
                pred, std = (x.cpu().numpy() for x in predict(
                    model, walls, torch.tensor(obs, dtype=torch.float32, device=args.device), args.device, with_std=True))
                cols["pred_std"].append(std)
            cols["pos"].append(fine[:, ::2]); cols["obs"].append(obs[:, ::2]); cols["pred"].append(pred)
            for k, v in (("t_enter", 2), ("hits_board", 3), ("hits_pillar", 4)):
                cols[k].append(np.array([t[v] for t in throws]))
            cols["room"].append(np.full(len(throws), i))
    data = {k: np.concatenate(v) for k, v in cols.items()}
    data = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in data.items()}
    np.savez_compressed(args.out, upd_t=np.float32(0.01 * (9 + 5 * np.arange(UPDATES))), **data)
    print(f"{len(data['pos'])} throws, board {data['hits_board'].mean():.0%}, pillar {data['hits_pillar'].mean():.1%}, "
          f"median time to catch zone {np.median(data['t_enter']):.2f} s")


if __name__ == "__main__":
    main()
