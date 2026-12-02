"""Train the trajectory model on generated data and score it against the plan's section 7 criteria.

    python scripts/train_trajectory.py --split train --steps 20000 --name e2
    python scripts/train_trajectory.py --split overfit --steps 5000 --name e1
    python scripts/train_trajectory.py --split train --steps 20000 --noise 0.005 --name e4

By default this trains on the model's own rollouts with balanced history lengths. For the plan's
original section 3 and 5 behaviour, pass --rollout-fraction 0 --history-sampling t_now_first.

Long clips (scripts/generate_long_clips.py) need a model that isn't tied to a fixed window:

    python scripts/train_trajectory.py --data data/long_e05 --steps 60000 --history-sampling clip \\
        --time-frequencies 8 --max-history 0 --future-chunks 60 --horizon-start 10 --name long

--max-history 0 gives the model everything observed since the clip began, and the horizon grows
from 0.5 s (10 chunks) to 3 s (60 chunks) as training goes on.

Furnished rooms (scripts/generate_furnished.py) are long clips too, and far more of them. The big
run adds a larger model, half precision, and --resume with --time-budget, so that training carries
on across jobs that each have a time limit; see cluster/train_furnished.sbatch. Started under
torchrun, it trains on several GPUs at once.

A model trained on clean observations reads the ball's velocity off its last few positions, so a
noisy tracker throws it badly. To make it robust, carry on from its weights on noisy histories:

    python scripts/train_trajectory.py ... --init-from rooms_v2 --name rooms_v2_noise --steps 30000 \\
        --noise-range 0.001 0.03 --noise-clean-share 0.2 --eval-noise 0.005 0.02

Every training window then gets its own noise size, between 1 and 30 mm, and a fifth get none, so
the one model serves clean and noisy trackers alike. It is scored without noise (--noise, as
before, so its curves line up with the clean run's) and again with 5 and 20 mm on the same windows.
cluster/train_rooms.sbatch does this when FINETUNE_FROM is set.

Logs to Weights & Biases: online if you've run `wandb login`, otherwise saved locally under
outputs/trajectory/<name>/wandb for a later `wandb sync`. Use --wandb disabled to turn it off.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import wandb

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.dataset import load_split
from catcher.trajectory.evaluate import evaluate_split
from catcher.trajectory.model import TrajectoryModel
from catcher.trajectory.train import fit, lr_scale


def default_device() -> str:
    """An NVIDIA GPU if there is one, then Apple's, then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def start_wandb(args: argparse.Namespace, cfg: TrajectoryConfig, out: Path, run_id: str | None = None):
    """A wandb run, or None if disabled. Never blocks on a login prompt. run_id carries on an earlier run."""
    if args.wandb == "disabled":
        return None
    mode = args.wandb
    if mode == "auto":
        mode = "online" if wandb.login(prompt=False) else "offline"
    print(f"wandb mode: {mode}", flush=True)
    return wandb.init(project=args.wandb_project, name=args.name, group=args.wandb_group, mode=mode, dir=out,
                      id=run_id, resume="allow" if run_id else None, config={**asdict(cfg), **vars(args)})


# What is kept from an evaluation at another noise size than the run's own.
NOISE_KEYS = ("teacher_forced_rmse", "one_chunk_rmse", "rollout_rmse", "coverage_90", "near_pre_bounce_rmse",
              "near_first_bounce_rmse", "horizon_0_to_0p5s_rmse", "horizon_0p5_to_1s_rmse", "horizon_1_to_2s_rmse",
              "horizon_2_to_3s_rmse")


def noise_name(std: float) -> str:
    """A noise std in metres as a name for metrics: 0.005 -> noise_5mm, 0 -> noise_0mm."""
    return f"noise_{1000 * std:g}mm".replace(".", "p")


def eval_log(prefix: str, scores: dict) -> dict:
    """Scalar metrics for wandb, in metres. Per-horizon lists stay in metrics.json."""
    logged = {f"{prefix}/{k}": v for k, v in scores.items() if not isinstance(v, list)}
    sigma = [v for v in scores["sigma_by_chunk"] if v == v]  # far chunks have no targets in short clips
    logged[f"{prefix}/sigma_mean_m"] = sum(sigma) / len(sigma)
    return logged


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/stage1")
    ap.add_argument("--split", default="train", choices=["train", "overfit"])
    ap.add_argument("--per-room", type=int, default=None, help="use only this many throws per room")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0, help="observation noise std (m)")
    ap.add_argument("--noise-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                    help="train on a range of noise sizes: each window draws its own std (m), evenly in its logarithm "
                         "between the two. --noise then only sets the noise the model is scored with")
    ap.add_argument("--noise-clean-share", type=float, default=TrajectoryConfig.obs_noise_clean_share,
                    help="with --noise-range: share of training windows left without noise")
    ap.add_argument("--eval-noise", type=float, nargs="+", default=None, metavar="STD",
                    help="also score with these noise stds (m) on the same windows, e.g. 0.005 0.02; --noise is always scored")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout-fraction", type=float, default=TrajectoryConfig.rollout_fraction,
                    help="share of each batch trained on its own rollout; 0 is pure teacher forcing")
    ap.add_argument("--rollout-ramp-start", type=int, default=TrajectoryConfig.rollout_ramp_start)
    ap.add_argument("--rollout-ramp-end", type=int, default=TrajectoryConfig.rollout_ramp_end)
    ap.add_argument("--history-sampling", default=TrajectoryConfig.history_sampling,
                    choices=["balanced", "t_now_first", "clip"], help="clip: for long clips, history from the clip's start")
    ap.add_argument("--max-history", type=int, default=TrajectoryConfig.max_history,
                    help="history chunks the model sees at most; 0 is everything a clip holds (needs --time-frequencies)")
    ap.add_argument("--future-chunks", type=int, default=TrajectoryConfig.future_chunks, help="chunks predicted (0.05 s each)")
    ap.add_argument("--horizon-start", type=int, default=TrajectoryConfig.horizon_start,
                    help="chunks predicted at first, growing to --future-chunks; 0 is no ramp")
    ap.add_argument("--horizon-ramp-start", type=int, default=TrajectoryConfig.horizon_ramp_start)
    ap.add_argument("--horizon-ramp-end", type=int, default=TrajectoryConfig.horizon_ramp_end)
    ap.add_argument("--time-frequencies", type=int, default=TrajectoryConfig.time_frequencies,
                    help="place chunks by sine/cosine features of time, so sequences can be any length; 0 is off")
    ap.add_argument("--history-crop-share", type=float, default=TrajectoryConfig.history_crop_share)
    ap.add_argument("--n-patches", type=int, default=TrajectoryConfig.n_patches)
    ap.add_argument("--patch-centers", default=TrajectoryConfig.patch_centers, choices=["fps", "density", "spacing"])
    ap.add_argument("--patch-size", type=int, default=TrajectoryConfig.patch_size)
    ap.add_argument("--cloud-jitter", type=float, default=TrajectoryConfig.cloud_jitter,
                    help="metres each cloud point is shifted by at random, anew every step")
    ap.add_argument("--lr-floor", type=float, default=TrajectoryConfig.lr_floor, help="share of --lr the decay ends at")
    ap.add_argument("--contact-share", type=float, default=TrajectoryConfig.contact_share,
                    help="share of each batch that is contact clips, once past --contact-only-steps and its ramp")
    ap.add_argument("--contact-only-steps", type=int, default=TrajectoryConfig.contact_only_steps,
                    help="train on contact clips alone until this step")
    ap.add_argument("--contact-ramp-steps", type=int, default=TrajectoryConfig.contact_ramp_steps)
    ap.add_argument("--use-normals", action="store_true", help="feed each cloud point's surface normal to the wall encoder")
    ap.add_argument("--rooms-per-batch", type=int, default=TrajectoryConfig.rooms_per_batch)
    ap.add_argument("--position-frequencies", type=int, default=TrajectoryConfig.position_frequencies,
                    help="sine/cosine position features for attention; 0 is off")
    ap.add_argument("--lr", type=float, default=TrajectoryConfig.lr)
    ap.add_argument("--lr-warmup", type=int, default=TrajectoryConfig.lr_warmup_steps)
    ap.add_argument("--batch-size", type=int, default=TrajectoryConfig.batch_size, help="windows per step, on each GPU")
    ap.add_argument("--d-model", type=int, default=TrajectoryConfig.d_model, help="width of every token")
    ap.add_argument("--n-heads", type=int, default=TrajectoryConfig.n_heads)
    ap.add_argument("--decoder-layers", type=int, default=TrajectoryConfig.decoder_layers)
    ap.add_argument("--wall-layers", type=int, default=TrajectoryConfig.wall_layers)
    ap.add_argument("--point-hidden", type=int, default=TrajectoryConfig.point_hidden)
    ap.add_argument("--amp", action="store_true", help="half precision on the GPU: about twice as fast")
    ap.add_argument("--resume", action="store_true",
                    help="carry on from this run's last checkpoint if there is one; do nothing if it already finished")
    ap.add_argument("--extend", action="store_true",
                    help="with --resume: carry on a run that was made for, or finished at, fewer --steps. The learning "
                         "rate then follows the longer run's curve, so it rises from where the shorter one left it, "
                         "unless --lr-steps keeps the shorter run's curve")
    ap.add_argument("--lr-steps", type=int, default=None,
                    help="steps the learning rate's warmup and decay span, when not --steps; later steps train at the "
                         "rate the decay ended on")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="hours after which to save and stop, to be resumed by the next job")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="steps between checkpoints; default is --eval-every")
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="also keep the weights at every this many steps, as step_NNNNNN.pt, to score later (a multiple of --checkpoint-every)")
    ap.add_argument("--print-every", type=int, default=0, help="steps between one-line progress reports; 0 is none")
    ap.add_argument("--eval-windows", type=int, default=1024, help="windows scored at each evaluation while training")
    ap.add_argument("--final-windows", type=int, default=2048, help="windows scored per split at the end")
    ap.add_argument("--physics-residual", action="store_true",
                    help="predict a correction to a ballistic extension of the previous chunk, not the positions themselves")
    ap.add_argument("--nll-beta", type=float, default=TrajectoryConfig.nll_beta,
                    help="beta-NLL weighting; 0 is plain NLL, 0.5 keeps hard predictions from being given up on")
    ap.add_argument("--init-from", default=None,
                    help="start from the weights of this run (its model.pt, or latest.pt while it trains) or of this "
                         ".pt file, with a fresh, short warm-up")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--name", required=True)
    ap.add_argument("--wandb", default="auto", choices=["auto", "online", "offline", "disabled"])
    ap.add_argument("--wandb-project", default="robot-catcher")
    ap.add_argument("--wandb-group", default=None)
    args = ap.parse_args()

    started = time.time()
    out = Path("outputs/trajectory") / args.name
    out.mkdir(parents=True, exist_ok=True)
    # Under torchrun this is one of several processes, each with a GPU of its own.
    rank, world_size = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    lead = rank == 0
    if (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")) and not torch.cuda.is_available():
        # A node whose GPUs torch can't open would otherwise train on its CPUs, far too slowly to notice.
        raise SystemExit(f"the job was given GPUs on {os.environ.get('SLURMD_NODENAME', 'this node')}, "
                         "but torch can't use them; not training on the CPU")
    if world_size > 1:
        if torch.cuda.is_available():
            args.device = f"cuda:{rank}"
            torch.cuda.set_device(rank)
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if args.resume and (out / "model.pt").exists():
        made_for = json.loads((out / "metrics.json").read_text())["args"]["steps"]
        if not (args.extend and made_for < args.steps):
            if lead:
                print(f"{out} has already finished training", flush=True)
            return
        # Carrying on past the end: the finished weights and scores keep the step count they were made for,
        # so the run reads as unfinished again. Every process must have seen them before they are moved.
        if world_size > 1:
            torch.distributed.barrier()
        if lead:
            for file in ("model.pt", "metrics.json"):
                (out / file).rename(out / file.replace(".", f"_{made_for:06d}."))
            print(f"{out} finished at {made_for} steps: carrying on to {args.steps}", flush=True)
    if args.device.startswith("cuda"):
        # Faster matrix multiplies on NVIDIA GPUs, at a precision this model doesn't need.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if lead:
            print(f"GPU: {world_size} x {torch.cuda.get_device_name(0)}", flush=True)
    packed = (Path(args.data) / "meta.json").exists()
    if args.max_history == 0:
        if not args.time_frequencies:
            ap.error("--max-history 0 needs --time-frequencies")
        clip_steps = json.loads((Path(args.data) / "meta.json").read_text())["steps"] if packed \
            else len(np.load(Path(args.data) / "trajectories.npz")["times"])
        args.max_history = clip_steps // TrajectoryConfig.chunk_len
    if args.noise_range is not None and not 0 < args.noise_range[0] <= args.noise_range[1]:
        ap.error("--noise-range needs 0 < LOW <= HIGH")
    noise_low, noise_high = args.noise_range or (0.0, 0.0)
    # Other noise sizes to score with, beside --noise.
    extra_noise = [std for std in dict.fromkeys(args.eval_noise or []) if std != args.noise]
    cfg = TrajectoryConfig(obs_noise_std=args.noise, obs_noise_low=noise_low, obs_noise_high=noise_high,
                           obs_noise_clean_share=args.noise_clean_share if args.noise_range else 0.0,
                           rollout_fraction=args.rollout_fraction,
                           rollout_ramp_start=args.rollout_ramp_start, rollout_ramp_end=args.rollout_ramp_end,
                           max_history=args.max_history, future_chunks=args.future_chunks,
                           horizon_start=args.horizon_start, horizon_ramp_start=args.horizon_ramp_start,
                           horizon_ramp_end=args.horizon_ramp_end, time_frequencies=args.time_frequencies,
                           history_crop_share=args.history_crop_share,
                           history_sampling=args.history_sampling, n_patches=args.n_patches,
                           patch_centers=args.patch_centers, use_normals=args.use_normals, patch_size=args.patch_size,
                           cloud_jitter=args.cloud_jitter, lr_floor=args.lr_floor, contact_share=args.contact_share,
                           contact_only_steps=args.contact_only_steps, contact_ramp_steps=args.contact_ramp_steps,
                           rooms_per_batch=args.rooms_per_batch, position_frequencies=args.position_frequencies,
                           lr=args.lr, lr_warmup_steps=args.lr_warmup, batch_size=args.batch_size, d_model=args.d_model,
                           n_heads=args.n_heads, decoder_layers=args.decoder_layers, wall_layers=args.wall_layers,
                           point_hidden=args.point_hidden, nll_beta=args.nll_beta, physics_residual=args.physics_residual)
    if args.init_from:
        # The weights are already trained: skip the mean-only warm-up and the rollout ramp.
        cfg = replace(cfg, mse_warmup_steps=0, rollout_ramp_start=0, rollout_ramp_end=1, lr_warmup_steps=200)
    state = None
    if args.resume and (out / "latest.pt").exists():
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        if "optimizer" not in state:
            ap.error(f"{out / 'latest.pt'} holds weights only and can't be resumed")
        # How a step's windows are divided between GPUs may differ from one job to the next, so a run can
        # carry on with more or fewer of them: half the windows and rooms on each of twice as many is the same step.
        per_gpu = ("batch_size", "rooms_per_batch")
        # A checkpoint from before a setting existed was trained with that setting at its default.
        defaults = asdict(TrajectoryConfig())
        rest = lambda settings: json.dumps({k: v for k, v in {**defaults, **settings}.items() if k not in per_gpu},  # noqa: E731
                                           sort_keys=True)
        made_for = state["config"]["steps"]
        longer = args.extend and made_for < args.steps
        if rest(state["cfg"]) != rest(asdict(cfg)) or (made_for != args.steps and not longer):
            ap.error(f"{out / 'latest.pt'} was made with other settings; use another --name or the same options")
        if lead and longer:
            rate = lambda total: cfg.lr * lr_scale(state["step"], cfg, total)  # noqa: E731
            before = rate(state["config"].get("lr_steps") or made_for)
            print(f"{made_for} -> {args.steps} steps: at step {state['step']} the learning rate goes from "
                  f"{before:.2e} to {rate(args.lr_steps or args.steps):.2e}", flush=True)
        if lead and any(state["cfg"][k] != getattr(cfg, k) for k in per_gpu):
            print("on each GPU: " + ", ".join(f"{k} {state['cfg'][k]} -> {getattr(cfg, k)}" for k in per_gpu), flush=True)

    # With several GPUs each process trains on its own part of the rooms, so no GPU holds the whole training set.
    share = (rank, world_size) if world_size > 1 and packed else None
    train = load_split(args.data, args.split, cfg, args.device, share)
    if args.per_room is not None:
        train = train.first_per_room(args.per_room)
    long_clips = train.lengths is not None
    if long_clips != (cfg.history_sampling == "clip"):
        ap.error("--history-sampling clip goes with long-clip datasets, and only with them")
    # Other processes only train; the lead also scores, logs and saves.
    val = load_split(args.data, "val_throws", cfg, args.device) if lead else None
    tests = {}
    if lead and args.split == "train":
        names = json.loads((Path(args.data) / "meta.json").read_text())["split_names"] if packed else ["test_rooms"]
        tests = {name: load_split(args.data, name, cfg, args.device) for name in names if name.startswith("test_")}
    if lead:
        part = f" on each of {world_size} GPUs" if share else ""
        print(f"{train.positions.shape[0]} throws in {train.patches.shape[0]} rooms{part}  (loaded in {time.time() - started:.0f} s)",
              flush=True)
        if long_clips:
            seconds = train.lengths.float().mean().item() * cfg.dt
            print(f"long clips: {seconds:.2f} s on average, history up to {cfg.max_history * cfg.chunk_len * cfg.dt:.1f} s, "
                  f"horizon {(cfg.horizon_start or cfg.future_chunks) * cfg.chunk_len * cfg.dt:.1f} s growing to "
                  f"{cfg.future_chunks * cfg.chunk_len * cfg.dt:.1f} s", flush=True)

    run = start_wandb(args, cfg, out, state["wandb_id"] if state else None) if lead else None
    torch.manual_seed(args.seed)
    model = TrajectoryModel(cfg).to(args.device)
    if lead:
        print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, "
              f"{world_size * cfg.batch_size} windows per step{', half precision' if args.amp else ''}", flush=True)
    if args.init_from and state is None:  # a run that has a checkpoint of its own carries on from that
        source = Path(args.init_from)
        if source.suffix != ".pt":
            source = Path("outputs/trajectory") / args.init_from
            source = source / "model.pt" if (source / "model.pt").exists() else source / "latest.pt"
        model.load_state_dict(torch.load(source, map_location=args.device, weights_only=True)["model"])
        if lead:
            print(f"continuing from {source}", flush=True)
    history = []
    start_step = 0
    if state:
        model.load_state_dict(state["model"])
        history, start_step = state["history"], state["step"]
        if lead:
            print(f"resuming {out} from step {start_step}", flush=True)
    start = time.time()

    def on_eval(step: int, loss: float):
        # The overfit split has its own room, so it's scored on itself while it trains.
        split_name = "train" if args.split == "overfit" else "val_throws"
        scored = evaluate_split(model, train if args.split == "overfit" else val, args.noise, num_windows=args.eval_windows,
                                amp=args.amp)
        if run is not None:
            run.log(eval_log(f"eval_{split_name}", scored), step=step)
        history.append({"step": step, "loss": loss, **{k: scored[k] for k in
                        ("teacher_forced_rmse", "one_chunk_rmse", "rollout_rmse", "coverage_90")}})
        # The same windows with other amounts of observation noise: a few numbers each, under their own names.
        noisy_lines = []
        for std in extra_noise:
            other = evaluate_split(model, train if args.split == "overfit" else val, std, num_windows=args.eval_windows,
                                   amp=args.amp)
            kept = {k: other[k] for k in NOISE_KEYS if k in other}
            history[-1][noise_name(std)] = kept
            if run is not None:
                run.log({f"eval_{split_name}_{noise_name(std)}/{k}": v for k, v in kept.items()}, step=step)
            bands = [other[f"horizon_{band}_rmse"] for band in ("0_to_0p5s", "0p5_to_1s", "1_to_2s", "2_to_3s")
                     if f"horizon_{band}_rmse" in other]
            noisy_lines.append(f"    with {1000 * std:g} mm noise: 1-chunk {100 * other['one_chunk_rmse']:6.2f} cm  "
                               f"rollout {100 * other['rollout_rmse']:6.2f} cm  "
                               + (f"by horizon {'/'.join(f'{100 * b:.0f}' for b in bands)} cm  " if bands else "")
                               + f"coverage {other['coverage_90']:.2f}")
        after_bounce = ""
        if "ahead_post_rmse" in scored:
            history[-1].update({k: scored[k] for k in ("ahead_pre_rmse", "ahead_post_rmse", "ahead_post_baseline_rmse",
                                                       "seen_rollout_rmse")})
            after_bounce = (f"after-bounce {100 * scored['ahead_post_rmse']:6.2f} cm "
                            f"(ignoring walls {100 * scored['ahead_post_baseline_rmse']:.0f})  ")
        if "near_first_bounce_rmse" in scored:
            keys = ("near_pre_bounce_rmse", "near_first_bounce_rmse", "near_first_bounce_baseline_rmse",
                    "horizon_0_to_0p5s_rmse", "horizon_0p5_to_1s_rmse", "horizon_1_to_2s_rmse", "horizon_2_to_3s_rmse",
                    "bounces_1_rmse", "bounces_2_rmse", "bounces_3_to_4_rmse", "bounces_5_plus_rmse")
            history[-1].update({k: scored[k] for k in keys})
            history[-1].update({k: v for k, v in scored.items() if k.startswith("first_bounce_") and k.endswith("_rmse")})
            after_bounce = (f"first bounce {100 * scored['near_first_bounce_rmse']:6.2f} cm "
                            f"(ignoring walls {100 * scored['near_first_bounce_baseline_rmse']:.0f})  by horizon "
                            + "/".join(f"{100 * scored[f'horizon_{band}_rmse']:.0f}" for band in
                                       ("0_to_0p5s", "0p5_to_1s", "1_to_2s", "2_to_3s")) + " cm  ")
        print(f"step {step:6d}  loss {loss:9.2f}  teacher-forced {100 * scored['teacher_forced_rmse']:6.2f} cm  "
              f"1-chunk {100 * scored['one_chunk_rmse']:6.2f} cm  rollout {100 * scored['rollout_rmse']:6.2f} cm  "
              f"{after_bounce}coverage {scored['coverage_90']:.2f}  ({time.time() - start:.0f} s)", flush=True)
        for line in noisy_lines:
            print(line, flush=True)

    pace = {"step": start_step, "time": time.time()}

    def on_log(step: int, metrics: dict):
        if run is not None:
            run.log(metrics, step=step)
        if args.print_every and step % args.print_every == 0:
            now = time.time()
            memory = ""
            if args.device.startswith("cuda"):  # the most this GPU has held in tensors since the last line, data included
                memory = f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                torch.cuda.reset_peak_memory_stats()
            print(f"  at step {step}: {(now - pace['time']) / (step - pace['step']):.3f} s per step, horizon "
                  f"{metrics['train/horizon_s']:.2f} s, train rmse {100 * metrics['train/rmse_m']:.1f} cm{memory}", flush=True)
            pace.update(step=step, time=now)

    def on_checkpoint(step: int, optimizer_state: dict):
        # Everything needed to carry on, and the latest weights for inference while training continues.
        partial = out / f"latest.{os.getpid()}.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer_state, "config": vars(args), "cfg": asdict(cfg),
                    "step": step, "history": history, "wandb_id": run.id if run is not None else None}, partial)
        partial.replace(out / "latest.pt")
        if args.snapshot_every and step % args.snapshot_every == 0:
            torch.save({"model": model.state_dict(), "config": vars(args), "cfg": asdict(cfg), "step": step}, partial)
            partial.replace(out / f"step_{step:06d}.pt")

    deadline = None if args.time_budget is None else started + 3600 * args.time_budget
    done = fit(model, train, args.steps, args.noise, args.seed, on_eval, args.eval_every, on_log,
               start_step=start_step, optimizer_state=state["optimizer"] if state else None, amp=args.amp,
               on_checkpoint=on_checkpoint, checkpoint_every=args.checkpoint_every or args.eval_every, deadline=deadline,
               rank=rank, world_size=world_size, lr_steps=args.lr_steps)
    if not lead:
        return
    if done < args.steps:
        print(f"PAUSED at step {done} of {args.steps} after {(time.time() - started) / 3600:.2f} h; "
              f"run again with --resume to carry on", flush=True)
        if run is not None:
            run.finish()
        return

    # Final scores at full precision, which is what inference off the cluster uses.
    windows = args.final_windows
    scores = {"train": evaluate_split(model, train, args.noise, windows)}
    if args.split == "train":
        scores["val_throws"] = evaluate_split(model, val, args.noise, windows)
        for name, split in tests.items():
            scores[name] = evaluate_split(model, split, args.noise, windows)
            if long_clips:  # the same windows with every earlier bounce hidden: what watching them was worth
                scores[f"{name}_last_flight_only"] = evaluate_split(model, split, args.noise, windows, last_flight_only=True)
        if not long_clips:  # long clips are always scored with their whole history
            scores["val_throws_full_history"] = evaluate_split(model, val, args.noise, windows, full_history=True)
            scores["test_rooms_full_history"] = evaluate_split(model, tests["test_rooms"], args.noise, windows, full_history=True)
        scores["test_rooms_shuffled_walls"] = evaluate_split(model, tests["test_rooms"], args.noise, windows, shuffle_walls=True)
        if args.amp:
            scores["test_rooms_half_precision"] = evaluate_split(model, tests["test_rooms"], args.noise, windows, amp=True)
        for std in extra_noise:  # the same windows of every split, with other amounts of observation noise
            scores[f"val_throws_{noise_name(std)}"] = evaluate_split(model, val, std, windows)
            for name, split in tests.items():
                scores[f"{name}_{noise_name(std)}"] = evaluate_split(model, split, std, windows)
    torch.save({"model": model.state_dict(), "config": vars(args), "cfg": asdict(cfg)}, out / "model.pt")
    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "history": history, "scores": scores,
                                                  "seconds": time.time() - start}, indent=1))
    print("FINAL")
    for name, s in scores.items():
        print(f"  {name:28s} teacher-forced {100 * s['teacher_forced_rmse']:6.2f}  1-chunk {100 * s['one_chunk_rmse']:6.2f}  "
              f"rollout {100 * s['rollout_rmse']:6.2f}  final step {100 * s['rollout_rmse_final_step']:6.2f}  "
              f"baseline {100 * s['baseline_rmse']:6.2f} cm  coverage {s['coverage_90']:.2f}", flush=True)
        if "ahead_post_rmse" in s:
            print(f"  {'':28s} bounce ahead: before it {100 * s['ahead_pre_rmse']:6.2f}  after it {100 * s['ahead_post_rmse']:6.2f} "
                  f"(ignoring walls {100 * s['ahead_post_baseline_rmse']:6.2f})  bounce seen {100 * s['seen_rollout_rmse']:6.2f} cm  "
                  f"after-bounce coverage {s['ahead_post_coverage']:.2f}", flush=True)
        if "near_first_bounce_rmse" in s:
            print(f"  {'':28s} next 0.5 s: before a bounce {100 * s['near_pre_bounce_rmse']:6.2f}  after one "
                  f"{100 * s['near_first_bounce_rmse']:6.2f} (ignoring walls {100 * s['near_first_bounce_baseline_rmse']:6.2f}) cm", flush=True)
            print(f"  {'':28s} by horizon (cm): " + "  ".join(
                f"{band.replace('_to_', '-').replace('p', '.')} {100 * s[f'horizon_{band}_rmse']:.1f} (walls ignored "
                f"{100 * s[f'horizon_{band}_baseline_rmse']:.0f})" for band in ("0_to_0p5s", "0p5_to_1s", "1_to_2s", "2_to_3s")), flush=True)
            print(f"  {'':28s} by bounces ahead (cm): " + "  ".join(
                f"{name.replace('_to_', '-').replace('_plus', '+')}: {100 * s[f'bounces_{name}_rmse']:.1f}"
                for name in ("0", "1", "2", "3_to_4", "5_plus")), flush=True)
        if "watched_near_rmse" in s:
            print(f"  {'':28s} where a bounce has been watched ({s['watched_share']:.0%} of windows), next 0.5 s: "
                  f"{100 * s['watched_near_rmse']:.1f}  after one more bounce {100 * s['watched_near_first_bounce_rmse']:.1f}  "
                  f"whole horizon {100 * s['watched_rollout_rmse']:.1f} cm", flush=True)
        if "first_bounce_dead_rmse" in s:
            print(f"  {'':28s} after one bounce, by what it was off (cm): " + "  ".join(
                f"{group.replace('_', ' ')} {100 * s[f'first_bounce_{group}_rmse']:.1f}" for group in
                ("dead", "soft", "medium", "lively", "shell", "object", "known_material", "new_material",
                 "floor_known", "floor_new")), flush=True)
    print(f"saved {out}  ({time.time() - start:.0f} s)", flush=True)
    if run is not None:
        for name, s in scores.items():
            run.summary.update(eval_log(f"final_{name}", s))
        run.finish()


if __name__ == "__main__":
    main()
