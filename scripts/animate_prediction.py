"""Run a trained trajectory model on individual throws and animate its predictions over time.

Each frame is one moment in the throw: the model sees only the observations so far and
predicts ahead as far as it was trained to (0.5 s, or 3 s for the long-clip runs, where it
also sees everything since the clip began). Runs on the CPU by default so it doesn't disturb
a training run.

    python scripts/animate_prediction.py --run e2_clean --split val_throws --n 3

The dataset defaults to the one the run was trained on. Stored throws last 1 s, so the ball is
never watched for more than 0.5 s. To keep watching until after the bounce, the throw can be
simulated again for longer in the scene rebuilt from the dataset's seed:

    python scripts/animate_prediction.py --run bounce_e05_50k_scenes_60k --data data/bounce_e05 \\
        --throws 45900 --after-bounce 0.3

Furnished datasets (the packed ones) work the same way, with any of their test sets as the split:

    python scripts/animate_prediction.py --run furnished_v1 --data data/furnished_hard --split test_cluttered
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.evaluate import rollout
from catcher.trajectory.model import TrajectoryModel, build_wall_patches
from catcher.trajectory.windows import build_windows

INK, MUTED, WALL = "#222222", "#6d6b63", "#b5b3ab"
TRUE_PATH, PREDICTED, BALL, OBSERVED, GEOMETRY = "#8a887f", "#2a78d6", "#eb6834", "#222222", "#55534c"


def load_model(run_dir: Path, device: str) -> tuple[TrajectoryModel, int | None, float, str]:
    """The final weights if the run has finished, otherwise the latest ones. Also the run's dataset."""
    path = run_dir / "model.pt" if (run_dir / "model.pt").exists() else run_dir / "latest.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    noise = checkpoint["config"]["noise"]
    # Older checkpoints predate saved model settings and all used the defaults.
    cfg = TrajectoryConfig(**checkpoint["cfg"]) if "cfg" in checkpoint else TrajectoryConfig(obs_noise_std=noise)
    model = TrajectoryModel(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint.get("step", checkpoint["config"].get("steps")), noise, checkpoint["config"]["data"]


def room_patches(room, cfg: TrajectoryConfig) -> tuple[torch.Tensor, torch.Tensor]:
    normals = torch.from_numpy(room["normals"]) if cfg.use_normals else None
    return build_wall_patches(torch.from_numpy(room["points"]), cfg, normals)


@torch.no_grad()
def predict_over_time(model: TrajectoryModel, positions: torch.Tensor, room: dict | None, noise: float, seed: int,
                      length: int | None = None, every: int = 1,
                      patches: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict:
    """One rollout per t_now, using all the history available at that moment (up to K chunks).

    length is a long clip's number of valid steps: t_now then runs to within a chunk of its end,
    and whatever a rollout predicts past the end is NaN here, like the truth, since the ball has
    stopped. every keeps one t_now in that many. patches are the room's stored patches and
    centres, for datasets that keep them; otherwise they are built from the room's points.
    """
    cfg = model.cfg
    C = cfg.chunk_len
    last = positions.shape[0] - cfg.future_chunks * C if length is None else length - C
    t_now = torch.arange(C * cfg.min_history - 1, last, every)
    n_history = torch.minimum((t_now + 1) // C, torch.tensor(cfg.max_history))
    device = positions.device
    batch = build_windows(positions[None].expand(len(t_now), -1, -1), t_now.to(device), n_history.to(device), cfg,
                          noise_std=noise, generator=torch.Generator().manual_seed(seed),
                          lengths=None if length is None else torch.full((len(t_now),), length, device=device))
    K = batch.history_slots
    patches, centers = patches or room_patches(room, cfg)
    walls = model.encode_walls(patches[None].to(device), centers[None].to(device)).expand(len(t_now), -1, -1)
    result = rollout(model, batch, walls)
    s = cfg.length_scale
    mean = (result.mean * s + batch.p_now[:, None, None] * s).flatten(1, 2).cpu().numpy()  # metres, (F, N C, 3)
    sigma = (torch.exp(0.5 * result.logvar) * s).flatten(1, 2).cpu().numpy()
    truth = (batch.targets * s + batch.p_now[:, None, None] * s).flatten(1, 2).cpu().numpy()
    if batch.target_mask is not None:
        gone = ~batch.target_mask[:, :, None].expand(-1, -1, C).flatten(1).cpu().numpy()
        mean[gone], sigma[gone], truth[gone] = np.nan, np.nan, np.nan
    return {"t_now": t_now.numpy(), "n_history": n_history.numpy(), "mean": mean, "sigma": sigma, "truth": truth,
            "observed": (batch.chunks[:, :K] * s).flatten(1, 2).cpu().numpy(),
            "observed_mask": batch.mask[:, :K, None].expand(-1, -1, C).flatten(1).cpu().numpy(),
            "error": np.linalg.norm(mean - truth, axis=-1)}


def rms(error: np.ndarray) -> float:
    """Root mean square of the errors that exist; nan if none do."""
    error = error[np.isfinite(error)]
    return float(np.sqrt(np.mean(error**2))) if error.size else float("nan")


def simulate_longer(root: Path, data, i: int, steps: int) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
    """Throw i simulated for `steps` time steps, with the time and place of every bounce after the first.

    The scene is rebuilt from the dataset's seed the way generate_single_bounce made it. The
    stored part of the throw must come out the same, or the rebuilt scene is the wrong one.
    """
    from catcher.ball_sim import simulate
    from catcher.room import Material
    from catcher.trajectory.scenes import sample_scene

    manifest = json.loads((root / "manifest.json").read_text())
    room_id = int(data["room_id"][i])
    rng = np.random.default_rng(np.random.SeedSequence(manifest["seed"]).spawn(room_id + 1)[room_id])
    scene = sample_scene(rng, Material("fixed", restitution=manifest["restitution"], friction=manifest["friction"]))
    dt = float(manifest["dt"])
    trajectory = simulate(scene.room, data["p0"][i], data["v0"][i], t_end=steps * dt)
    positions, _ = trajectory.sample(dt * np.arange(steps))
    stored = data["positions"][i]
    gap = np.abs(positions[:len(stored)] - stored[:steps]).max()
    if gap > 1e-4:
        raise RuntimeError(f"throw {i}: the rebuilt scene gives a different throw (off by {gap:.3g} m)")
    return positions.astype(np.float32), [(b.t, b.position) for b in trajectory.bounces[1:]]


def packed_clip(root: Path, meta: dict, i: int, dt: float) -> dict:
    """Clip i of a packed dataset (generate_furnished.pack), with its room and what each bounce was off."""
    column = lambda name: np.load(root / f"{name}.npy", mmap_mode="r")  # noqa: E731
    room_id = int(column("room_id")[i])
    with open(root / "scenes.jsonl") as f:
        scene = json.loads(next(line for number, line in enumerate(f) if number == room_id))
    shard, inside = divmod(room_id, meta["shard_size"])
    patches = torch.from_numpy(np.array(column("patches")[room_id])).float()
    centers = torch.from_numpy(np.array(column("centers")[room_id])).float()
    cloud_file = root / "clouds" / f"cloud_{shard:05d}.npz"
    if cloud_file.exists():
        cloud = np.load(cloud_file)
        points, point_type = cloud["points"][inside], cloud["point_type"][inside]
    else:
        # Second-version datasets keep only the patches, not the clouds they were cut from: put the
        # patches' points back where they were. Floor and ceiling are marked so the top view leaves them out.
        scale = meta["patches"]["length_scale"]
        points = (centers[:, None, :3] * scale + patches[..., :3] * torch.exp(centers[:, None, 3:])).reshape(-1, 3).numpy()
        level = (points[:, 2] < 0.03) | (points[:, 2] > scene["height"] - 0.03)
        point_type = np.where(level, 0, 3)
    positions = np.array(column("positions")[i])
    bounces = []
    for k in range(int(column("n_bounces")[i])):
        t = float(column("bounce_times")[i][k])
        material, restitution, _ = scene["materials"][int(column("bounce_material")[i][k])]
        bounces.append({"t": t, "position": positions[int(round(t / dt))],
                        "surface": meta["surface_names"][int(column("bounce_surface")[i][k])],
                        "material": material, "restitution": restitution})
    return {"positions": positions, "length": int(column("length")[i]), "room_id": room_id, "bounces": bounces,
            "speed": float(np.linalg.norm(column("v0")[i])), "split": meta["split_names"][int(column("split")[i])],
            "room": {"height": scene["height"], "points": points, "point_type": point_type},
            "patches": (patches, centers)}


def animate_packed(args, run_dir: Path, model: TrajectoryModel, step: int | None, noise: float, root: Path) -> None:
    """Clips of a packed furnished dataset: each titled with what the ball bounces off, in order."""
    cfg = model.cfg
    meta = json.loads((root / "meta.json").read_text())
    if args.throws:
        picks = np.array(args.throws)
    else:
        if args.split not in meta["split_names"]:
            raise SystemExit(f"{root} has no split {args.split!r}; it has {[n for n, c in meta['clips'].items() if c]}")
        pool = np.flatnonzero(np.load(root / "split.npy") == meta["split_names"].index(args.split))
        picks = np.random.default_rng(args.seed).choice(pool, size=args.n, replace=False)
    for i in picks:
        clip = packed_clip(root, meta, int(i), cfg.dt)
        length = clip["length"]
        pred = predict_over_time(model, torch.from_numpy(clip["positions"]).to(args.device), None, noise, args.seed, length,
                                 args.every or 3, patches=clip["patches"])
        error = pred["error"]
        steps = np.arange(error.shape[1]) * cfg.dt
        hits = [f"{b['surface']} ({b['material'].replace('_', ' ')}, {b['restitution']:.2f})" for b in clip["bounces"]]
        print(f"clip {i} ({clip['split']}, room {clip['room_id']}, {clip['speed']:.1f} m/s, {length * cfg.dt:.1f} s): "
              + " > ".join(hits) + "\n  error by how far ahead  "
              + "  ".join(f"{low:g}-{high:g} s {100 * rms(error[:, (steps >= low) & (steps < high)]):.1f} cm"
                          for low, high in ((0, 0.5), (0.5, 1), (1, 2), (2, 3))))
        shown = " > ".join(hits[:4]) + (f" > {len(hits) - 4} more" if len(hits) > 4 else "")
        title = (f"{args.run}" + (f" at step {step}" if step else "") + f": {clip['split']}, clip {i}\n"
                 f"bounces off (restitution): {shown or 'nothing'}")
        out = (Path(args.out_dir) if args.out_dir else run_dir / "inference") / f"{clip['split']}_clip_{i}.gif"
        animate(clip["positions"][:length], clip["room"], pred, cfg, title, out, fps=10,
                later_bounces=[(b["t"], b["position"]) for b in clip["bounces"]])
        print(f"  saved {out}")


def room_outline(room) -> np.ndarray:
    w, d = float(room["width"]) / 2, float(room["depth"]) / 2
    c, s = np.cos(room["yaw"]), np.sin(room["yaw"])
    xy = np.array([[-w, -d], [w, -d], [w, d], [-w, d], [-w, -d]]) - room["base"]
    return np.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], axis=1)


def animate(positions: np.ndarray, room, pred: dict, cfg: TrajectoryConfig, title: str, out: Path, fps: int = 8,
            bounce: tuple[float, np.ndarray] | None = None, later_bounces: list[tuple[float, np.ndarray]] = ()):
    """Side view along the throw's direction of travel, plus a top view, one frame per t_now.

    bounce is (time, position) for throws that have one; the side view then follows the
    direction the ball travels before it. later_bounces are the ones after it in a throw
    simulated for longer: the model was trained on windows holding a single bounce.
    """
    origin = positions[0, :2]
    toward = bounce[1][:2] if bounce is not None else positions[-1, :2]
    direction = (toward - origin) / np.linalg.norm(toward - origin)
    if bounce is None and later_bounces:
        # A long clip can come back on itself, ending near where it began: look across its widest spread instead.
        spread = np.linalg.svd(positions[:, :2] - positions[:, :2].mean(0), full_matrices=False)[2][0]
        direction = spread if (toward - origin) @ spread >= 0 else -spread
    along = lambda p: (p[..., :2] - origin) @ direction
    across = lambda p: (p[..., :2] - origin) @ np.array([-direction[1], direction[0]])

    fig, (side, top) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    margin = 0.6
    d = along(positions)
    side.set(xlim=(d.min() - margin, d.max() + margin), ylim=(-0.15, float(room["height"]) + 0.15),
             xlabel="distance along the throw (m)", ylabel="height (m)", title="Side view")
    side.axhline(0, color=WALL, lw=1.5)
    side.axhline(float(room["height"]), color=WALL, lw=1.5)
    top.set(xlim=(positions[:, 0].min() - margin, positions[:, 0].max() + margin),
            ylim=(positions[:, 1].min() - margin, positions[:, 1].max() + margin),
            xlabel="x (m)", ylabel="y (m)", title="Top view (grey lines are the walls)", aspect="equal")
    if "width" in room:
        top.plot(*room_outline(room).T, color=WALL, lw=1.5)
    else:  # furnished rooms aren't all rectangles: their walls are drawn from the point cloud
        walls = room["points"][room["point_type"] == 2]
        top.scatter(walls[:, 0], walls[:, 1], s=1, color=WALL, alpha=0.5, linewidths=0)
    if "point_type" in room:  # scenes with objects: draw the point cloud the model sees
        cloud = room["points"]
        objects = cloud[room["point_type"] >= 3]
        top.scatter(objects[:, 0], objects[:, 1], s=1, color=GEOMETRY, alpha=0.35, linewidths=0)
        near = cloud[np.abs(across(cloud)) < 0.15]  # a slice through the room along the throw
        side.scatter(along(near), near[:, 2], s=2, color=GEOMETRY, alpha=0.5, linewidths=0)
        side.set_title("Side view (grey dots: point cloud within 15 cm of this slice)")
        top.set_title("Top view (grey: walls and objects)")
    if bounce is not None:
        side.plot(along(bounce[1]), bounce[1][2], "o", mfc="white", mec=INK, ms=7, zorder=4)
        top.plot(bounce[1][0], bounce[1][1], "o", mfc="white", mec=INK, ms=7, zorder=4)
    for _, where in later_bounces:
        side.plot(along(where), where[2], "D", mfc="white", mec=MUTED, ms=5, zorder=4)
        top.plot(where[0], where[1], "D", mfc="white", mec=MUTED, ms=5, zorder=4)
    for ax in (side, top):
        ax.title.set(fontsize=10, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.xaxis.label.set(fontsize=9, color=MUTED)
        ax.yaxis.label.set(fontsize=9, color=MUTED)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.plot([], [], color=TRUE_PATH, lw=2, label="True future")
        ax.plot([], [], color=PREDICTED, lw=2, label="Predicted mean")
        ax.plot([], [], "o", color=OBSERVED, ms=3, label="Observed")
        ax.plot([], [], "o", color=BALL, ms=8, label="Ball now")
        if bounce is not None:
            ax.plot([], [], "o", mfc="white", mec=INK, ms=7, label="True bounce point")
        if later_bounces:
            ax.plot([], [], "D", mfc="white", mec=MUTED, ms=5, label="Later bounces" if bounce is not None else "Bounces")
    if "\n" in title:  # two lines of title leave room for the legend above the plot, clear of the ball's path
        side.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=4, borderaxespad=0)
    else:
        side.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.suptitle(title, fontsize=10 if "\n" in title else 11, color=INK)
    readout = fig.text(0.5, 0.02, "", ha="center", fontsize=9 if later_bounces else 10, color=INK, family="monospace")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92 if "\n" in title else 0.97))

    drawn: list = []

    def draw(frame: int):
        for artist in drawn:
            artist.remove()
        drawn.clear()
        truth, mean, sigma = pred["truth"][frame], pred["mean"][frame], pred["sigma"][frame]
        observed = pred["observed"][frame][pred["observed_mask"][frame]]
        now = positions[pred["t_now"][frame]]
        # 2-sigma ellipses at the end of each predicted chunk, or of every other one on long horizons.
        for i in range(cfg.chunk_len - 1, len(mean), cfg.chunk_len * (2 if len(mean) > 100 else 1)):
            if not np.isfinite(mean[i, 0]):
                break
            sigma_along = np.sqrt((direction[0] * sigma[i, 0]) ** 2 + (direction[1] * sigma[i, 1]) ** 2)
            for ax, xy, w, h in ((side, (along(mean[i]), mean[i, 2]), sigma_along, sigma[i, 2]),
                                 (top, (mean[i, 0], mean[i, 1]), sigma[i, 0], sigma[i, 1])):
                drawn.append(ax.add_patch(Ellipse(xy, 4 * w, 4 * h, color=PREDICTED, alpha=0.18, lw=0)))
        for ax, x, y, nx, ny, ox, oy, tx, ty in (
                (side, along(mean), mean[:, 2], along(now), now[2], along(observed), observed[:, 2], along(truth), truth[:, 2]),
                (top, mean[:, 0], mean[:, 1], now[0], now[1], observed[:, 0], observed[:, 1], truth[:, 0], truth[:, 1])):
            drawn.extend(ax.plot(tx, ty, color=TRUE_PATH, lw=2))
            drawn.extend(ax.plot(x, y, color=PREDICTED, lw=2))
            drawn.extend(ax.plot(ox, oy, "o", color=OBSERVED, ms=2.5))
            drawn.extend(ax.plot(nx, ny, "o", color=BALL, ms=8, zorder=5))
        error = pred["error"][frame]
        now_s = pred["t_now"][frame] * cfg.dt
        horizon = cfg.future_chunks * cfg.chunk_len * cfg.dt
        when = ""
        if bounce is not None:
            wait = bounce[0] - now_s
            when = f"   bounce in {wait:.2f} s" if wait > 0 else f"   bounced {-wait:.2f} s ago"
        ahead = [t - now_s for t, _ in later_bounces if 0 < t - now_s <= horizon]
        if ahead:
            when += f"   next bounce in {ahead[0]:.2f} s"
        if bounce is None and later_bounces:  # a long clip: how much of what is predicted lies past bounces
            when += f"   {len(ahead)} bounces ahead"
            scored = (f"   error over next 0.5 s: {100 * rms(error[:50]):5.1f} cm"
                      f"   over all {np.isfinite(error).sum() * cfg.dt:.1f} s left: {100 * rms(error):5.1f} cm")
        else:
            scored = (f"   error over next 0.5 s: {100 * np.sqrt(np.mean(error**2)):5.1f} cm"
                      f"   at 0.5 s: {100 * error[-1]:5.1f} cm")
        readout.set_text(f"t = {now_s:.2f} s{when}   history {pred['n_history'][frame] * cfg.chunk_len * cfg.dt:.2f} s{scored}")
        return drawn

    frames = list(range(len(pred["t_now"]))) + [len(pred["t_now"]) - 1] * fps  # hold the last frame
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=frames, blit=False).save(out, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--data", default=None, help="dataset folder; defaults to the one the run trained on")
    ap.add_argument("--split", default="val_throws", help="train, val_throws, test_rooms, or any other split the dataset has")
    ap.add_argument("--n", type=int, default=3, help="throws to animate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--throws", type=int, nargs="+", default=None, help="specific throw numbers, overriding --n and --split")
    ap.add_argument("--out-dir", default=None, help="folder for the GIFs; defaults to the run's inference folder")
    ap.add_argument("--every", type=int, default=None,
                    help="steps between frames; 1 by default, 3 for long clips")
    ap.add_argument("--after-bounce", type=float, default=None,
                    help="keep watching until this many seconds after the bounce, simulating the throw again for longer")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    run_dir = Path("outputs/trajectory") / args.run
    model, step, noise, trained_on = load_model(run_dir, args.device)
    cfg = model.cfg
    root = Path(args.data or trained_on)
    if (root / "meta.json").exists():
        print(f"{args.run}" + (f" at step {step}" if step else "") + f", {root}")
        return animate_packed(args, run_dir, model, step, noise, root)
    data = np.load(root / "trajectories.npz")
    pool = np.flatnonzero(data["split"] == data["split_names"].tolist().index(args.split))
    picks = np.random.default_rng(args.seed).choice(pool, size=args.n, replace=False)
    if args.throws:
        picks = np.array(args.throws)
    print(f"{args.run}" + (f" at step {step}" if step else "") + f", split {args.split}, noise {noise} m")

    for i in picks:
        positions = torch.from_numpy(data["positions"][i]).to(args.device)
        room_id = int(data["room_id"][i])
        room = np.load(root / "rooms" / f"room_{room_id:04d}.npz")
        speed = np.linalg.norm(data["v0"][i])
        bounce, hits, later, suffix = None, "", [], ""
        if "bounce_time" in data:
            bounce = (float(data["bounce_time"][i]), data["bounce_position"][i])
            hits = f", hits {data['surface_names'][data['surface_type'][i]]} at {bounce[0]:.2f} s"
            if args.after_bounce is not None:
                horizon = cfg.future_chunks * cfg.chunk_len
                steps = max(len(positions), int(np.ceil((bounce[0] + args.after_bounce) / cfg.dt)) + 1 + horizon)
                longer, later = simulate_longer(root, data, int(i), steps)
                positions, suffix = torch.from_numpy(longer).to(args.device), "_past_bounce"
        length = int(data["length"][i]) if "length" in data else None
        if length is not None:
            # Bounces of a long clip, placed at the nearest stored sample.
            times = data["bounce_times"][i][:int(data["n_bounces"][i])]
            later = [(float(t), data["positions"][i][int(round(t / cfg.dt))]) for t in times]
            hits = f", {len(times)} bounces in {length * cfg.dt:.1f} s"
        pred = predict_over_time(model, positions, room, noise, args.seed, length,
                                 args.every or (3 if length is not None else 1))
        error = pred["error"]
        if length is not None:
            title = f"{args.run}: throw {i}, room {room_id}, {args.split} ({speed:.1f} m/s launch{hits})"
            steps = np.arange(error.shape[1]) * cfg.dt
            print(f"throw {i} (room {room_id}, {speed:.1f} m/s{hits}): error by how far ahead  "
                  + "  ".join(f"{low:g}-{high:g} s {100 * rms(error[:, (steps >= low) & (steps < high)]):.1f} cm"
                              for low, high in ((0, 0.5), (0.5, 1), (1, 2), (2, 3))))
            out = (Path(args.out_dir) if args.out_dir else run_dir / "inference") / f"{args.split}_throw_{i}.gif"
            animate(positions.cpu().numpy()[:length], room, pred, cfg, title, out, fps=10, later_bounces=later)
            print(f"  saved {out}")
            continue
        rmse = np.sqrt((error**2).mean(1))
        print(f"throw {i} (room {room_id}, {speed:.1f} m/s{hits}): error over next 0.5 s  "
              f"first {100 * rmse[0]:.1f} cm  middle {100 * rmse[len(rmse) // 2]:.1f} cm  last {100 * rmse[-1]:.1f} cm  "
              f"mean {100 * np.sqrt((error**2).mean()):.1f} cm")
        if suffix:
            # Once the ball has bounced: how well the rest of this flight is predicted, up to the next bounce.
            t_future = (pred["t_now"][:, None] + 1 + np.arange(error.shape[1])) * cfg.dt
            next_bounce = later[0][0] if later else np.inf
            flight = (pred["t_now"][:, None] * cfg.dt >= bounce[0]) & (t_future < next_bounce)
            seen = pred["t_now"] * cfg.dt >= bounce[0]
            print(f"  after the bounce ({seen.sum()} frames): until the next bounce"
                  + (f" at {next_bounce:.2f} s" if later else "")
                  + f" {100 * np.sqrt((error[flight]**2).mean()):.1f} cm,"
                  f" over the full 0.5 s {100 * np.sqrt((error[seen]**2).mean()):.1f} cm")
        title = f"{args.run}: throw {i}, room {room_id}, {args.split} ({speed:.1f} m/s launch{hits})"
        out = (Path(args.out_dir) if args.out_dir else run_dir / "inference") / f"{args.split}_throw_{i}{suffix}.gif"
        animate(positions.cpu().numpy(), room, pred, cfg, title, out, bounce=bounce, later_bounces=later)
        print(f"  saved {out}")

    # Latency of one prediction with cached wall tokens, the way the catching planner would call it.
    positions = torch.from_numpy(data["positions"][picks[0]]).to(args.device)
    room = np.load(root / "rooms" / f"room_{int(data['room_id'][picks[0]]):04d}.npz")
    patches, centers = room_patches(room, cfg)
    with torch.no_grad():
        start = time.perf_counter()
        walls = model.encode_walls(patches[None].to(args.device), centers[None].to(args.device))
        wall_ms = 1e3 * (time.perf_counter() - start)
        batch = build_windows(positions[None], torch.tensor([49]), torch.tensor([min(cfg.max_history, 10)]), cfg,
                              noise_std=noise)
        timings = []
        for _ in range(20):
            start = time.perf_counter()
            rollout(model, batch, walls)
            timings.append(1e3 * (time.perf_counter() - start))
    print(f"latency on {args.device}: wall encoding {wall_ms:.1f} ms once per room, "
          f"full {cfg.future_chunks * cfg.chunk_len * cfg.dt:g} s rollout {np.median(timings):.1f} ms median "
          f"(observation interval is {1e3 * cfg.dt:.0f} ms)")


if __name__ == "__main__":
    main()
