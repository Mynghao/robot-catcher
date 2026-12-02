"""Autoregressive rollouts, the analytic baseline, and metrics (trajectory_model_plan.md sections 6-7)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .config import TrajectoryConfig
from .dataset import Split
from .model import TrajectoryModel
from .windows import WindowBatch, build_windows, sample_window_indices

CHI2_3D_90 = 6.25  # 0.9 quantile of the chi-squared distribution with 3 degrees of freedom


@dataclass
class Rollout:
    mean: torch.Tensor  # (B, N, C, 3) normalized offsets from p_now
    logvar: torch.Tensor  # (B, N, C, 3)


@torch.no_grad()
def rollout(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor, sample: bool = False,
            generator: torch.Generator | None = None, wall_index: torch.Tensor | None = None) -> Rollout:
    """Predict N chunks from history alone. p_now stays the last observed position throughout.

    Each step appends the predicted mean, or a draw from the predicted Gaussian if sample=True.
    walls and wall_index are as in TrajectoryModel.forward.
    """
    cfg = model.cfg
    C, K, N = cfg.chunk_len, batch.history_slots, batch.targets.shape[1]
    B = batch.chunks.shape[0]
    mask = torch.cat([batch.mask[:, :K], torch.ones(B, N - 1, dtype=torch.bool, device=batch.mask.device)], dim=1)
    # The history goes through once; after that each step only computes its one new token.
    cache: dict = {}
    pred = model.extend(cache, batch.chunks[:, :K], batch.time_offsets[:, :K], mask[:, :K], walls, batch.p_now, wall_index)
    means, logvars = [pred.mean[:, -1]], [pred.logvar[:, -1]]
    for i in range(N - 1):
        offset = means[-1]
        if sample:
            noise = torch.randn(offset.shape, generator=generator).to(offset.device)
            offset = offset + noise * torch.exp(0.5 * logvars[-1])
        chunk = (batch.p_now[:, None] + offset)[:, None]
        time_offset = torch.full((B, 1), (i * C + 1) * cfg.dt, dtype=chunk.dtype, device=chunk.device)
        pred = model.extend(cache, chunk, time_offset, mask[:, :K + i + 1], walls, batch.p_now, wall_index)
        means.append(pred.mean[:, 0])
        logvars.append(pred.logvar[:, 0])
    return Rollout(torch.stack(means, dim=1), torch.stack(logvars, dim=1))


def sampled_rollouts(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor, num_samples: int = 64,
                     generator: torch.Generator | None = None) -> Rollout:
    """S sampled futures per window. Fields gain a sample dimension: (B, S, N, C, 3)."""
    B = batch.chunks.shape[0]
    expanded = WindowBatch(batch.chunks.repeat_interleave(num_samples, 0),
                           batch.time_offsets.repeat_interleave(num_samples, 0),
                           batch.mask.repeat_interleave(num_samples, 0),
                           batch.targets.repeat_interleave(num_samples, 0),
                           batch.p_now.repeat_interleave(num_samples, 0),
                           target_mask=None if batch.target_mask is None
                           else batch.target_mask.repeat_interleave(num_samples, 0))
    result = rollout(model, expanded, walls.repeat_interleave(num_samples, 0), sample=True, generator=generator)
    shape = (B, num_samples, *result.mean.shape[1:])
    return Rollout(result.mean.view(shape), result.logvar.view(shape))


def parabola_baseline(batch: WindowBatch, cfg: TrajectoryConfig, fit_chunks: int | None = None) -> torch.Tensor:
    """Section 7's E5 baseline: least-squares fit of p0 and v0 to the observed history with
    gravity known, extrapolated over the future. Returns (B, N, C, 3) offsets from p_now.

    fit_chunks fits only the newest that many chunks: a long history holds earlier bounces,
    which one parabola can't follow.
    """
    C, K, N = cfg.chunk_len, batch.history_slots, batch.targets.shape[1]
    dtype, device = batch.chunks.dtype, batch.chunks.device
    gravity = torch.tensor(cfg.gravity, dtype=dtype, device=device) / cfg.length_scale
    # Time of every history and future step relative to t_now. The history ends at t = 0.
    t_hist = cfg.dt * (torch.arange(K * C, dtype=dtype, device=device) - (K * C - 1))
    t_future = cfg.dt * torch.arange(1, N * C + 1, dtype=dtype, device=device)
    history_mask = batch.mask[:, :K]
    if fit_chunks is not None:
        history_mask = history_mask & (torch.arange(K, device=device) >= K - fit_chunks)
    valid = history_mask[:, :, None].expand(-1, -1, C).flatten(1).to(dtype)  # (B, K C)
    observed = batch.chunks[:, :K].flatten(1, 2)  # (B, K C, 3)
    y = observed - 0.5 * gravity * t_hist[:, None] ** 2
    # Normal equations for y = p + v t, weighted by the padding mask.
    s0 = valid.sum(1)
    s1 = (valid * t_hist).sum(1)
    s2 = (valid * t_hist**2).sum(1)
    b0 = (valid[:, :, None] * y).sum(1)
    b1 = (valid[:, :, None] * t_hist[:, None] * y).sum(1)
    det = s0 * s2 - s1**2
    v = (s0[:, None] * b1 - s1[:, None] * b0) / det[:, None]
    p = (b0 - s1[:, None] * v) / s0[:, None]
    future = p[:, None] + v[:, None] * t_future[None, :, None] + 0.5 * gravity * t_future[None, :, None] ** 2
    return (future - batch.p_now[:, None]).view(-1, N, C, 3)


def position_rmse(mean: torch.Tensor, targets: torch.Tensor, cfg: TrajectoryConfig) -> torch.Tensor:
    """3D position RMSE in metres, per chunk and step: (N, C). Average squared errors yourself to combine."""
    return (mean - targets).square().sum(-1).mean(0).sqrt() * cfg.length_scale


def combined_rmse(rmse: torch.Tensor) -> float:
    """One RMSE from per-step RMSEs: the root of the mean squared error."""
    return float(rmse.square().mean().sqrt())


def coverage_90(mean: torch.Tensor, logvar: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Fraction of true positions inside the predicted 90% ellipsoid, per chunk and step (section 7, E4)."""
    distance = ((targets - mean).square() * torch.exp(-logvar)).sum(-1)
    return (distance <= CHI2_3D_90).to(mean.dtype).mean(0)


def _rmse(squared: torch.Tensor, valid: torch.Tensor) -> float:
    """Root of the mean of squared errors (m^2) where valid; nan where nothing is."""
    valid = valid.expand_as(squared)
    return float(squared[valid].mean().sqrt()) if valid.any() else float("nan")


@dataclass
class ScoredWindows:
    """The windows evaluate_split scored and the model's error on each, so that another predictor
    can be scored on the same ones."""

    throw: torch.Tensor  # (n,) the clip each window is from
    t_now: torch.Tensor  # (n,) the last step the model saw
    valid: torch.Tensor  # (n, N, 1) chunks that have a target
    error: torch.Tensor  # (n, N, C) squared rollout error in m^2
    inside: torch.Tensor  # (n, N, C) 1 where the truth lies in the predicted 90% region


def evaluate_split(model: TrajectoryModel, split: Split, noise_std: float, num_windows: int = 2048, seed: int = 1234,
                   full_history: bool = False, shuffle_walls: bool = False, amp: bool = False,
                   last_flight_only: bool = False) -> dict:
    """score_windows without the per-window errors."""
    return score_windows(model, split, noise_std, num_windows, seed, full_history, shuffle_walls, amp, last_flight_only)[0]


@torch.no_grad()
def score_windows(model: TrajectoryModel, split: Split, noise_std: float, num_windows: int = 2048, seed: int = 1234,
                  full_history: bool = False, shuffle_walls: bool = False, amp: bool = False,
                  last_flight_only: bool = False) -> tuple[dict, ScoredWindows]:
    """Metrics in metres on fixed windows, so runs and models are compared on identical inputs.

    Windows always use the "t_now_first" mix, whatever the model trained on, so scores stay
    comparable across runs. full_history uses K history chunks everywhere instead.
    shuffle_walls gives each window another room's walls (section 7, E3b).

    For single-bounce datasets the result also splits the error by where the bounce falls:
    "ahead" (inside the 0.5 s being predicted, scored separately before and after the bounce),
    "seen" (already in the history) and "none" (after the predicted window).

    For long clips, t_now is anywhere in the clip and the history is everything before it.
    Predictions past the end of a clip have no target and are left out of every number; the
    result also splits the error by how far ahead a step is and how many bounces come first.

    last_flight_only hides what the model could have learned by watching: on the same windows, the
    history starts just after the latest bounce, so no earlier bounce is in view. The watched_*
    numbers, on windows that do have an earlier bounce, then show what watching it was worth.

    amp runs the model in half precision on a GPU, as training with it does.
    """
    cfg = model.cfg
    model.eval()
    device = split.positions.device
    generator = torch.Generator().manual_seed(seed)
    throw = torch.randint(0, split.positions.shape[0], (num_windows,), generator=generator).to(device)
    lengths = None
    if split.lengths is not None:
        lengths = split.lengths[throw]
        t_now, n_history = sample_window_indices(split.positions.shape[1], num_windows, replace(cfg, history_crop_share=0.0),
                                                 generator, device, mode="clip", lengths=lengths)
        if last_flight_only:
            times = split.bounce_times[throw]
            seen = torch.searchsorted(times, (t_now * cfg.dt).to(times.dtype)[:, None], right=True)
            latest = times.gather(1, (seen - 1).clamp(min=0))[:, 0]
            first_step = torch.ceil(latest / cfg.dt - 1e-4).long()  # the first sample at or after that bounce
            since = ((t_now - first_step + 1) // cfg.chunk_len).clamp(min=cfg.min_history)
            n_history = torch.where(seen[:, 0] > 0, torch.minimum(n_history, since), n_history)
    elif full_history:
        t_now = torch.full((num_windows,), cfg.max_history * cfg.chunk_len - 1, device=device)
        n_history = torch.full((num_windows,), cfg.max_history, device=device)
    else:
        t_now, n_history = sample_window_indices(split.positions.shape[1], num_windows, cfg, generator, device,
                                                 mode="t_now_first")
    batch = build_windows(split.positions[throw], t_now, n_history, cfg, noise_std=noise_std, generator=generator,
                          lengths=lengths)
    K, N = batch.history_slots, batch.targets.shape[1]
    room = split.room_index[throw]
    if shuffle_walls:
        room = (room + 1) % split.patches.shape[0]
    # Encode only the rooms these windows use, a few at a time, to bound memory.
    used, room = room.unique(return_inverse=True)
    half = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda")
    with half:
        tokens = torch.cat([model.encode_walls(*split.room_patches(part)) for part in used.split(32)])

    tf_mean, ro_mean, ro_logvar = [], [], []
    for i in range(0, num_windows, cfg.batch_size):
        j = i + cfg.batch_size
        part = WindowBatch(batch.chunks[i:j], batch.time_offsets[i:j], batch.mask[i:j], batch.targets[i:j], batch.p_now[i:j])
        with half:
            pred = model(part.chunks, part.time_offsets, part.mask, tokens, part.p_now, wall_index=room[i:j])
            result = rollout(model, part, tokens, wall_index=room[i:j])
        tf_mean.append(pred.mean[:, K - 1:])
        ro_mean.append(result.mean)
        ro_logvar.append(result.logvar)
    tf_mean, ro_mean, ro_logvar = torch.cat(tf_mean), torch.cat(ro_mean), torch.cat(ro_logvar)

    # Squared errors in m^2 per window, chunk and step. valid marks the chunks that have a target.
    scale = cfg.length_scale**2
    valid = torch.ones(num_windows, N, 1, dtype=torch.bool, device=device) if batch.target_mask is None \
        else batch.target_mask[:, :, None]
    tf_error = (tf_mean - batch.targets).square().sum(-1) * scale
    ro_error = (ro_mean - batch.targets).square().sum(-1) * scale
    base_error = (parabola_baseline(batch, cfg, 2 if lengths is not None else None) - batch.targets).square().sum(-1) * scale
    inside = (((batch.targets - ro_mean).square() * torch.exp(-ro_logvar)).sum(-1) <= CHI2_3D_90).to(ro_mean.dtype)
    sigma = (torch.exp(0.5 * ro_logvar) * cfg.length_scale).mean(-1)

    def mean_where(values: torch.Tensor, where: torch.Tensor) -> float:
        where = where.expand_as(values)
        return float(values[where].mean()) if where.any() else float("nan")

    extra = {}
    if split.bounce_time is not None:
        extra = _bounce_metrics(split, throw, t_now, batch, ro_mean, ro_logvar, cfg)
    if split.bounce_times is not None:
        extra = _clip_metrics(split, throw, t_now, valid, ro_error, base_error, inside, cfg)
    return {
        **extra,
        "teacher_forced_rmse": _rmse(tf_error, valid),
        "one_chunk_rmse": _rmse(ro_error[:, :1], valid[:, :1]),
        "rollout_rmse": _rmse(ro_error, valid),
        "rollout_rmse_final_step": _rmse(ro_error[:, -1:, -1:], valid[:, -1:]),
        "rollout_rmse_by_chunk": [_rmse(ro_error[:, i], valid[:, i]) for i in range(N)],
        "baseline_rmse": _rmse(base_error, valid),
        "baseline_rmse_by_chunk": [_rmse(base_error[:, i], valid[:, i]) for i in range(N)],
        "coverage_90": mean_where(inside, valid),
        "coverage_90_by_chunk": [mean_where(inside[:, i], valid[:, i]) for i in range(N)],
        "sigma_by_chunk": [mean_where(sigma[:, i], valid[:, i]) for i in range(N)],
    }, ScoredWindows(throw, t_now, valid, ro_error, inside)


BOUNCE_BUCKETS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3_to_4", 3, 4), ("5_plus", 5, 10**6))
# How much normal speed the next surface gives back: cushions and curtains, carpet and cardboard, wood and concrete.
RESTITUTION_BANDS = (("dead", 0.0, 0.2), ("soft", 0.2, 0.45), ("medium", 0.45, 0.62), ("lively", 0.62, 1.0))
HORIZON_BANDS = (("0_to_0p5s", 0.0, 0.5), ("0p5_to_1s", 0.5, 1.0), ("1_to_2s", 1.0, 2.0), ("2_to_3s", 2.0, 3.0))


def _clip_metrics(split: Split, throw: torch.Tensor, t_now: torch.Tensor, valid: torch.Tensor, error: torch.Tensor,
                  baseline: torch.Tensor, inside: torch.Tensor, cfg: TrajectoryConfig) -> dict:
    """Rollout error in metres on long clips, split three ways.

    - bounces_<k>: steps the ball reaches after k bounces, counted from t_now.
    - horizon_<band>: steps that far ahead of t_now.
    - near_*: the first 0.5 s only, before any bounce and after exactly one. These two match what
      the single-bounce runs call before- and after-bounce error, and surface_<kind>_first_bounce
      splits the second by what the ball bounced off.
    Every group also has the error of a parabola fitted to the last 0.1 s, which ignores walls.

    Furnished datasets record what each bounce was off, and the after-one-bounce error is split
    further. first_bounce_<band>: by how lively the surface is. first_bounce_shell / _object: room
    shell or furniture. first_bounce_known_material / _new_material: whether the ball had already
    bounced off that same piece of material earlier in the clip, so the model could have learned
    its bounce from watching, and the same for floors alone, whose material shape never reveals.
    """
    n, N, C = error.shape
    steps = N * C
    error, baseline, inside = error.flatten(1), baseline.flatten(1), inside.flatten(1)
    valid = valid.expand(-1, -1, C).flatten(1)
    ahead = cfg.dt * torch.arange(1, steps + 1, device=error.device)  # seconds after t_now
    times = split.bounce_times[throw]  # (n, B), ascending, padded with inf
    now = (t_now * cfg.dt).to(times.dtype)[:, None]
    seen = torch.searchsorted(times, now, right=True)  # bounces already in the history, (n, 1)
    count = torch.searchsorted(times, (now + ahead).contiguous(), right=True) - seen

    out = {}
    for name, low, high in BOUNCE_BUCKETS:
        group = valid & (count >= low) & (count <= high)
        out[f"bounces_{name}_rmse"] = _rmse(error, group)
        out[f"bounces_{name}_baseline_rmse"] = _rmse(baseline, group)
        out[f"bounces_{name}_coverage"] = float(inside[group].mean()) if group.any() else float("nan")
        out[f"bounces_{name}_share"] = float(group.sum() / valid.sum())
    for name, low, high in HORIZON_BANDS:
        group = valid & (ahead > low + 1e-6) & (ahead <= high + 1e-6)
        out[f"horizon_{name}_rmse"] = _rmse(error, group)
        out[f"horizon_{name}_baseline_rmse"] = _rmse(baseline, group)
        out[f"horizon_{name}_coverage"] = float(inside[group].mean()) if group.any() else float("nan")
    near = valid & (ahead <= 0.5 + 1e-6)
    first = near & (count == 1)
    # Windows where the ball has been watched through a bounce, and has flown at least the shortest
    # history since: evaluate_split's last_flight_only can hide that bounce from these.
    since = now - times.gather(1, (seen - 1).clamp(min=0))
    watched = (seen > 0) & (since >= cfg.min_history * C * cfg.dt)
    out["watched_share"] = float(watched.float().mean())
    out["watched_rollout_rmse"] = _rmse(error, valid & watched)
    out["watched_near_rmse"] = _rmse(error, near & watched)
    out["watched_near_first_bounce_rmse"] = _rmse(error, first & watched)
    out["near_pre_bounce_rmse"] = _rmse(error, near & (count == 0))
    out["near_first_bounce_rmse"] = _rmse(error, first)
    out["near_first_bounce_baseline_rmse"] = _rmse(baseline, first)
    out["near_first_bounce_coverage"] = float(inside[first].mean()) if first.any() else float("nan")
    # What the next bounce after t_now is off.
    upcoming = seen.clamp(max=times.shape[1] - 1)
    kind = split.bounce_surface[throw].gather(1, upcoming)
    for i, name in enumerate(split.surface_names):
        out[f"surface_{name}_first_bounce_rmse"] = _rmse(error, first & (kind == i))
    if getattr(split, "bounce_restitution", None) is None:
        return out

    def group(name: str, where: torch.Tensor) -> None:
        where = first & where
        out[f"first_bounce_{name}_rmse"] = _rmse(error, where)
        out[f"first_bounce_{name}_baseline_rmse"] = _rmse(baseline, where)
        out[f"first_bounce_{name}_coverage"] = float(inside[where].mean()) if where.any() else float("nan")
        out[f"first_bounce_{name}_share"] = float(where.sum() / first.sum().clamp(min=1))

    restitution = split.bounce_restitution[throw].gather(1, upcoming)
    for name, low, high in RESTITUTION_BANDS:
        group(name, (restitution >= low) & (restitution < high))
    group("shell", kind < 3)
    group("object", kind >= 3)
    materials = split.bounce_material[throw]
    earlier = torch.arange(materials.shape[1], device=materials.device)[None, :] < seen
    known = ((materials == materials.gather(1, upcoming)) & earlier).any(dim=1, keepdim=True)
    group("known_material", known)
    group("new_material", ~known)
    group("floor_known", known & (kind == 0))
    group("floor_new", ~known & (kind == 0))
    return out


def _bounce_metrics(split: Split, throw: torch.Tensor, t_now: torch.Tensor, batch: WindowBatch,
                    mean: torch.Tensor, logvar: torch.Tensor, cfg: TrajectoryConfig) -> dict:
    """Rollout error in metres, split by where each throw's bounce falls relative to the window."""
    steps = cfg.future_chunks * cfg.chunk_len
    error = (mean - batch.targets).square().sum(-1).flatten(1) * cfg.length_scale**2  # squared, (n, steps)
    baseline = (parabola_baseline(batch, cfg) - batch.targets).square().sum(-1).flatten(1) * cfg.length_scale**2
    inside = (((batch.targets - mean).square() * torch.exp(-logvar)).sum(-1) <= CHI2_3D_90).flatten(1).float()
    step_time = (t_now[:, None] + 1 + torch.arange(steps, device=t_now.device)) * cfg.dt
    bounce_time = split.bounce_time[throw][:, None]
    after = step_time >= bounce_time
    ahead = (bounce_time > t_now[:, None] * cfg.dt) & (bounce_time <= step_time[:, -1:])
    seen = bounce_time <= t_now[:, None] * cfg.dt
    none = bounce_time > step_time[:, -1:]

    def rmse(values: torch.Tensor, mask: torch.Tensor) -> float:
        mask = mask.expand_as(values)
        return float(values[mask].mean().sqrt()) if mask.any() else float("nan")

    post = ahead & after
    out = {
        "ahead_pre_rmse": rmse(error, ahead & ~after),
        "ahead_post_rmse": rmse(error, post),
        "ahead_post_baseline_rmse": rmse(baseline, post),  # a parabola fit, which ignores the bounce
        "ahead_post_coverage": float(inside[post].mean()) if post.any() else float("nan"),
        "seen_rollout_rmse": rmse(error, seen),
        "none_rollout_rmse": rmse(error, none),
        "ahead_share": float(ahead.float().mean()),
        "seen_share": float(seen.float().mean()),
    }
    kind = split.surface_type[throw][:, None]
    for i, name in enumerate(split.surface_names):
        out[f"surface_{name}_post_rmse"] = rmse(error, post & (kind == i))
    return out
