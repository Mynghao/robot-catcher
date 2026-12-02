"""Work out what a trained model predicts along held-out throws, for the catch test.

    python scripts/build_catch_table.py --run rooms_v2 --checkpoint latest.pt --data data/rooms_v2 \
        --splits test_rooms test_objects:500 --out outputs/catch/rooms_v2

A split is given as name or name:most, to take at most that many of its catchable throws (a fixed
random choice). The work is cut into shards of about a hundred throws; --task i/n does every n-th
of them, and a shard that is already there is left alone, so the job can be split over several
GPUs and restarted. --benchmark also times a single update as a live system would run it.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from catcher.catch.rollouts import SAMPLERS, predict_futures
from catcher.catch.table import STRIDE, predict_shard, save_shard, select_throws
from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.windows import build_windows


def benchmark(model, split, row: int, device: str, samples: int) -> dict:
    """Seconds for one update of one throw: the room's walls once, then a rollout with and without
    sampled futures, at two horizons and two history lengths, in full and in half precision."""
    cfg = model.cfg
    out = {"device": torch.cuda.get_device_name() if device == "cuda" else device}

    def timed(run, repeats=8):
        took = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            result = run()
            if device == "cuda":
                torch.cuda.synchronize()
            took.append(time.perf_counter() - start)
        return float(np.median(took[1:])), result

    patches, centers = split.room_patches(split.room_index[row:row + 1])
    patches, centers = patches.to(device), centers.to(device)
    for amp in (False, True):
        tag = "half" if amp else "full"
        half = torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp)
        with half, torch.no_grad():
            out[f"walls_{tag}"], walls = timed(lambda: model.encode_walls(patches, centers)[0], repeats=4)
            for seconds_seen in (0.5, 2.0):
                t_now = torch.tensor([round(seconds_seen / cfg.dt) - 1], device=device)
                batch = build_windows(split.positions[row:row + 1].to(device), t_now, (t_now + 1) // cfg.chunk_len, cfg,
                                      noise_std=0.0, future_chunks=1)
                for horizon in (2.0, 3.0):
                    for futures in (0, samples):
                        key = f"update_{tag}_seen{seconds_seen}s_ahead{horizon}s_{futures}futures"
                        out[key], _ = timed(lambda: predict_futures(
                            model, batch.chunks, batch.time_offsets, batch.mask, batch.p_now, walls,
                            round(horizon / (cfg.dt * cfg.chunk_len)), futures, samplers=("shift",)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under outputs/trajectory")
    ap.add_argument("--checkpoint", default="latest.pt", help="file in the run's folder, or a path")
    ap.add_argument("--data", required=True, help="packed dataset")
    ap.add_argument("--splits", nargs="+", required=True, help="name or name:most")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=32, help="sampled futures of each kind per update")
    ap.add_argument("--horizon", type=float, default=2.0, help="seconds predicted ahead")
    ap.add_argument("--noise", type=float, default=0.0, help="observation noise std (m) added to what the model is shown")
    ap.add_argument("--throws-per-shard", type=int, default=100)
    ap.add_argument("--task", default="0/1", help="i/n: do every n-th shard, starting with the i-th")
    ap.add_argument("--share", default=None, help="i/n: read only the rooms whose number leaves i when divided by n (for a part of the training split)")
    ap.add_argument("--rows", type=int, default=4096, help="futures rolled out at once")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="half precision, as in training")
    ap.add_argument("--scans", default=None, help="a folder of scripts/build_scans.py: the model reads these rooms' patches instead of the dataset's")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")) and not torch.cuda.is_available():
        raise SystemExit(f"the job was given a GPU on {os.environ.get('SLURMD_NODENAME', 'this node')}, but torch can't use it")

    path = Path(args.checkpoint)
    if not path.exists():
        path = Path("outputs/trajectory") / args.run / args.checkpoint
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = TrajectoryConfig(**{**checkpoint["cfg"], "gravity": tuple(checkpoint["cfg"]["gravity"])})
    model = TrajectoryModel(cfg).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    step = checkpoint.get("step", checkpoint["config"]["steps"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    horizon_chunks = round(args.horizon / (cfg.dt * cfg.chunk_len))
    settings = {"run": args.run, "checkpoint": str(path), "step": int(step), "data": args.data, "samples": args.samples,
                "samplers": list(SAMPLERS), "horizon": args.horizon, "noise": args.noise, "trained_with_noise": checkpoint["config"]["noise"],
                "dt": cfg.dt, "stride": STRIDE, "points": horizon_chunks * cfg.chunk_len // STRIDE, "seed": args.seed, "amp": args.amp,
                "share": args.share, "scans": args.scans}
    print(f"{path}: step {step}, on {args.device}", flush=True)

    task, tasks = (int(x) for x in args.task.split("/"))
    rng = np.random.default_rng(args.seed)
    shards, chosen, loaded = [], {}, {}
    for spec in args.splits:
        name, _, most = spec.partition(":")
        split = loaded[name] = load_split(args.data, name, cfg, "cpu", share=tuple(int(x) for x in args.share.split("/")) if args.share else None)
        rows, ends = select_throws(split.positions.numpy(), split.lengths.numpy(), cfg.dt)
        if args.scans:  # the rooms as scanned again, where there is such a scan; the split numbers its rooms in the dataset's order
            meta = json.loads((Path(args.data) / "meta.json").read_text())
            numbers = np.unique(np.load(Path(args.data) / "room_id.npy")[np.load(Path(args.data) / "split.npy") == meta["split_names"].index(name)])
            needed = np.unique(split.room_index[torch.from_numpy(rows)].numpy())
            for r in needed:
                scan = np.load(Path(args.scans) / f"room_{int(numbers[r])}.npz")
                split.patches[r] = torch.from_numpy(scan["patches"]).to(split.patches)
                split.centers[r] = torch.from_numpy(scan["centers"]).to(split.centers)
            print(f"{name}: {len(needed)} rooms read from {args.scans}", flush=True)
        chosen[name] = {"clips": int(split.positions.shape[0]), "catchable": len(rows)}
        if most and len(rows) > int(most):
            keep = np.sort(rng.choice(len(rows), int(most), replace=False))
            rows, ends = rows[keep], ends[keep]
        order = np.argsort(split.room_index[torch.from_numpy(rows)].numpy(), kind="stable")  # a room's throws together
        rows, ends = rows[order], ends[order]
        chosen[name]["used"] = len(rows)
        for i in range(0, len(rows), args.throws_per_shard):
            shards.append((name, rows[i:i + args.throws_per_shard], ends[i:i + args.throws_per_shard]))
        print(f"{name}: {chosen[name]['catchable']} of {chosen[name]['clips']} clips offer a catch; using {len(rows)}", flush=True)
    index = {"settings": settings, "splits": chosen,
             "shards": [{"file": f"shard_{k:05d}.npz", "split": name, "throws": len(rows)} for k, (name, rows, _) in enumerate(shards)]}
    partial = out / f"index.{os.getpid()}.tmp"
    partial.write_text(json.dumps(index, indent=1))
    partial.replace(out / "index.json")

    if args.benchmark:
        name, rows, _ = shards[0]
        timings = benchmark(model, loaded[name], int(rows[0]), args.device, args.samples)
        (out / "latency.json").write_text(json.dumps(timings, indent=1))
        for key, value in timings.items():
            print(f"  {key}: {1000 * value:.1f} ms" if isinstance(value, float) else f"  {key}: {value}", flush=True)

    started = time.time()
    for k, (name, rows, ends) in enumerate(shards):
        file = out / f"shard_{k:05d}.npz"
        if k % tasks != task or file.exists():
            continue
        arrays = predict_shard(model, loaded[name], rows, ends, args.device, args.samples, horizon_chunks, args.noise,
                               seed=args.seed * 100003 + k, rows_per_batch=args.rows, amp=args.amp)
        save_shard(file, arrays, {**settings, "split": name, "shard": k})
        print(f"{file.name}: {len(rows)} throws, {len(arrays['window_step'])} updates  ({time.time() - started:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
