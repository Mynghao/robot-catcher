"""Many predicted futures per observation window, for a planner.

evaluate.rollout gives one future per window: the mean, each chunk fed back to predict the next.
A planner that hedges wants several whole futures per window. Three ways of drawing them:

- "chunk": evaluate.sampled_rollouts. Every step of every chunk gets its own draw from that
  chunk's Gaussian, and the result is fed back. As there, the future kept is the model's mean for
  each chunk given the draws before it, not the draws themselves.
- "shift": one draw z per future, for the whole of it. Chunk i is the model's mean, given the
  sampled chunks before it, moved rigidly by z * (s_i - s_{i-1}), where s_i is that chunk's standard
  deviation. The model was trained on its own mean rollouts, so s_i is how far the truth lies from
  the rollout at that horizon in all, not how much is added in chunk i: feeding a moved chunk back
  already carries the earlier shifts forward, and only the growth is added. A rigid move leaves the
  velocity within a chunk alone, so the model continues the moved path instead of a kinked one.
- "tube" (tube_samples, no model needed): mean + z * s, the same z along the whole future. This is
  what the mean and the variance alone can say. Nothing is fed back, so every future is the mean
  path displaced, and none of them can take a different bounce.

All windows of a call share one room, and all futures of a window share its history. Both are used:
the room's attention keys are computed once, and the history's once per window, so a few thousand
futures cost little more than a few thousand single tokens per step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from catcher.trajectory.model import TrajectoryModel

SAMPLERS = ("chunk", "shift")


@dataclass
class Futures:
    mean: torch.Tensor  # (W, N, C, 3) the mean rollout, normalized offsets from p_now
    logvar: torch.Tensor  # (W, N, C, 3) of the mean rollout
    samples: dict[str, torch.Tensor]  # sampler -> (W, S, N, C, 3) sampled futures, same units
    # Every future, the mean first and then each sampler's in turn, (W, R, N, C, 3): the chunks that
    # were fed back, and what the model predicted for each chunk given those before it.
    fed: torch.Tensor | None = None
    predicted: torch.Tensor | None = None


def _shared_cross(attn, x: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Cross-attention of x (B, Q, d) to one room's keys and values (heads, M, d / heads)."""
    B, Q, d = x.shape
    heads = attn.n_heads
    q = attn.query(x).view(B * Q, heads, d // heads).transpose(0, 1)  # (heads, B Q, dh)
    weights = (torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(d // heads)).softmax(-1)
    return attn.out(torch.bmm(weights, values).transpose(0, 1).reshape(B, Q, d))


@torch.no_grad()
def predict_futures(model: TrajectoryModel, chunks: torch.Tensor, time_offsets: torch.Tensor, mask: torch.Tensor,
                    p_now: torch.Tensor, walls: torch.Tensor, horizon_chunks: int, num_samples: int = 0,
                    samplers: tuple[str, ...] = SAMPLERS, generator: torch.Generator | None = None,
                    z: torch.Tensor | None = None) -> Futures:
    """The mean rollout and num_samples sampled futures of each kind, for W windows in one room.

    chunks (W, K, C, 3), time_offsets (W, K) and mask (W, K) are the history only, as the first K
    slots of a WindowBatch; p_now is (W, 3) and walls (M, d) the room's wall tokens. z (W, S, 3), if
    given, is the shift sampler's draw for each future: windows of one throw given the same z have
    futures that carry over from one update to the next instead of being drawn afresh.
    """
    cfg = model.cfg
    W, K, C = chunks.shape[:3]
    N = horizon_chunks
    kinds = [name for name in samplers if num_samples > 0]
    unknown = set(kinds) - set(SAMPLERS)
    if unknown:
        raise ValueError(f"unknown samplers {sorted(unknown)}")
    R = 1 + num_samples * len(kinds)  # futures per window: the mean first
    B = W * R
    device = chunks.device
    heads, d = cfg.n_heads, cfg.d_model

    # The history, once per window. Each block's keys and values are kept for the futures to attend to.
    x = model._embed_chunks(chunks, time_offsets, mask)
    self_mask = (model._causal(K)[None, None] & mask[:, None, None, :]) | torch.eye(K, dtype=torch.bool, device=device)[None, None]
    history, room = [], []
    for block in model.blocks:
        h = block.norm_self(x)
        keys, values = block.self_attn.project(h)  # (W, heads, K, dh)
        x = x + block.self_attn.attend(h, keys, values, self_mask)
        wall_keys, wall_values = block.cross_attn.project(walls[None])
        room.append((wall_keys[0], wall_values[0]))
        x = x + _shared_cross(block.cross_attn, block.norm_cross(x), *room[-1])
        x = x + block.mlp(block.norm_mlp(x))
        history.append((keys, values))
    pred = model._predict(x[:, -1:], chunks[:, -1:], p_now)
    mean = pred.mean[:, 0, None].expand(W, R, C, 3)  # the first future chunk is the same for every future
    logvar = pred.logvar[:, 0, None].expand(W, R, C, 3)

    def draw(*shape):
        return torch.randn(shape, generator=generator).to(device)

    z = (draw(W, num_samples, 1, 3) if z is None else z.to(device)[:, :, None]) if "shift" in kinds else None
    spread_before = torch.zeros(W, num_samples, 1, 3, device=device)
    rows = {name: slice(1 + i * num_samples, 1 + (i + 1) * num_samples) for i, name in enumerate(kinds)}

    def realise(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """The chunk each future takes, given what the model predicts for it: (W, R, C, 3)."""
        nonlocal spread_before
        chunk = mean.clone()
        if "chunk" in rows:
            part = rows["chunk"]
            chunk[:, part] = mean[:, part] + draw(W, num_samples, C, 3) * torch.exp(0.5 * logvar[:, part].float())
        if "shift" in rows:
            part = rows["shift"]
            spread = logvar[:, part].float().exp().mean(dim=2, keepdim=True).sqrt()  # one per chunk and axis
            chunk[:, part] = mean[:, part] + z * (spread - spread_before)
            spread_before = spread
        return chunk

    p_rows = p_now[:, None].expand(W, R, 3).reshape(B, 3)
    taken = [realise(mean, logvar)]
    predicted = [mean]
    logvars = [logvar[:, 0]]
    future = None  # per block: keys and values of the future tokens so far, (B, heads, N - 1, dh)
    hidden = ~mask[:, None, None, :]  # (W, 1, 1, K) history slots that are padding
    ones = torch.ones(B, 1, dtype=torch.bool, device=device)
    for i in range(N - 1):
        chunk = (p_rows[:, None] + taken[-1].reshape(B, C, 3))[:, None]  # (B, 1, C, 3)
        time_offset = torch.full((B, 1), (i * C + 1) * cfg.dt, dtype=chunk.dtype, device=device)
        x = model._embed_chunks(chunk, time_offset, ones, first_slot=K + i)
        if future is None:
            future = [(torch.empty(B, heads, N - 1, d // heads, dtype=k.dtype, device=device),
                       torch.empty(B, heads, N - 1, d // heads, dtype=k.dtype, device=device)) for k, _ in history]
        for block, (hist_keys, hist_values), (fut_keys, fut_values), wall in zip(model.blocks, history, future, room):
            h = block.norm_self(x)
            keys, values = block.self_attn.project(h)  # (B, heads, 1, dh)
            fut_keys[:, :, i], fut_values[:, :, i] = keys[:, :, 0].to(fut_keys.dtype), values[:, :, 0].to(fut_values.dtype)
            q = block.self_attn._split(block.self_attn.query(h))  # (B, heads, 1, dh)
            # A window's futures are so many queries on its one history; each also sees its own future tokens.
            q_window = q.view(W, R, heads, -1).transpose(1, 2)  # (W, heads, R, dh)
            on_history = (q_window @ hist_keys.transpose(-1, -2).to(q.dtype)).masked_fill(hidden, float("-inf"))
            on_history = on_history.transpose(1, 2).reshape(B, heads, K)
            on_future = (q @ fut_keys[:, :, :i + 1].transpose(-1, -2).to(q.dtype))[:, :, 0]  # (B, heads, i + 1)
            weights = (torch.cat([on_history, on_future], dim=-1) / math.sqrt(d // heads)).softmax(-1)
            from_history = weights[..., :K].view(W, R, heads, K).transpose(1, 2) @ hist_values.to(q.dtype)  # (W, heads, R, dh)
            attended = from_history.transpose(1, 2).reshape(B, heads, -1) \
                + (weights[..., None, K:] @ fut_values[:, :, :i + 1].to(q.dtype))[:, :, 0]
            x = x + block.self_attn.out(attended.reshape(B, 1, d))
            x = x + _shared_cross(block.cross_attn, block.norm_cross(x), *wall)
            x = x + block.mlp(block.norm_mlp(x))
        pred = model._predict(x, chunk, p_rows)
        mean, logvar = pred.mean.view(W, R, C, 3), pred.logvar.view(W, R, C, 3)
        taken.append(realise(mean, logvar))
        predicted.append(mean)
        logvars.append(logvar[:, 0])
    taken, predicted = torch.stack(taken, dim=2), torch.stack(predicted, dim=2)  # (W, R, N, C, 3)
    kept = {"chunk": predicted, "shift": taken}
    return Futures(taken[:, 0], torch.stack(logvars, dim=1), {name: kept[name][:, part] for name, part in rows.items()},
                   fed=taken, predicted=predicted)


def tube_samples(mean, std, z):
    """Futures from a mean path and its standard deviations alone: mean + z * std, one z per future.

    mean and std are (..., P, 3) and z is (S, 3); the result is (..., S, P, 3). Works on arrays and tensors.
    """
    return mean[..., None, :, :] + z[:, None, :] * std[..., None, :, :]
