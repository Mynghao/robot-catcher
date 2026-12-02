"""Wall encoder + causal trajectory decoder with a Gaussian head (trajectory_model_plan.md section 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import TrajectoryConfig


def farthest_point_sample(points: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of k far-apart points. Starts from the point farthest from the
    centroid, so the chosen points don't depend on the order of the input."""
    chosen = [(points - points.mean(0)).square().sum(-1).argmax()]
    distance = (points - points[chosen[0]]).square().sum(-1)
    for _ in range(k - 1):
        chosen.append(distance.argmax())
        distance = torch.minimum(distance, (points - points[chosen[-1]]).square().sum(-1))
    return torch.stack(chosen)


def _spaced_patches(points: torch.Tensor, is_object: torch.Tensor, cfg: TrajectoryConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch centres (M,) and each patch's points (M, m), as indices, for a cloud scanned at a set
    spacing. Objects and shell are patched apart, so a patch on a chair holds no floor. Objects get
    the patches they need, up to cfg.object_patch_share of them; where a group has more points than
    its patches hold, every k-th is used, which is the same cloud scanned a little more coarsely."""
    m, total = cfg.patch_size, cfg.n_patches
    rows_of = [is_object.nonzero().flatten(), (~is_object).nonzero().flatten()]
    on_objects = 0 if len(rows_of[0]) < m else min(round(total * cfg.object_patch_share), math.ceil(1.3 * len(rows_of[0]) / m))
    if len(rows_of[1]) < m:
        on_objects = total
    centers, neighbors = [], []
    for rows, budget in zip(rows_of, (on_objects, total - on_objects)):
        if budget == 0:
            continue
        limit = int(budget * m / 1.1)
        if len(rows) > limit:
            rows = rows[torch.linspace(0, len(rows) - 1, limit).long()]
        own = points[rows]
        chosen = farthest_point_sample(own, min(budget, len(rows)))
        chosen = chosen[torch.arange(budget) % len(chosen)]  # fewer points than patches: some centres twice
        centers.append(rows[chosen])
        neighbors.append(rows[torch.cdist(own[chosen], own).topk(m, largest=False).indices])
    return torch.cat(centers), torch.cat(neighbors)


def build_wall_patches(points: torch.Tensor, cfg: TrajectoryConfig, normals: torch.Tensor | None = None,
                       is_object: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Group a room's point cloud (P, 3) in metres into patches.

    Returns patches (M, m, 3 or 6), relative to their centers and normalized, and
    centers (M, 3), normalized. Depends only on the room, so compute it once per room.
    With cfg.patch_centers "density" or "spacing", patches are also scaled to unit radius and
    centers gain a fourth column, the log of that radius in metres. "spacing" needs is_object (P,).
    """
    points = points / cfg.length_scale
    if cfg.patch_centers == "spacing":
        if is_object is None:
            raise ValueError('patch_centers "spacing" needs to know which points are on objects')
        index, neighbors = _spaced_patches(points, is_object, cfg)
        centers = points[index]
        offsets = points[neighbors] - centers[:, None]
        radius = offsets.norm(dim=-1).amax(dim=1, keepdim=True).clamp_min(1e-6)
        patches = offsets / radius[:, :, None]
        centers = torch.cat([centers, torch.log(radius * cfg.length_scale)], dim=1)
        if cfg.use_normals:
            if normals is None:
                raise ValueError("cfg.use_normals is set but no normals were given")
            patches = torch.cat([patches, normals[neighbors]], dim=-1)
        return patches, centers
    if cfg.patch_centers == "density":
        spread = cfg.n_patches // 2
        # How closely each point was scanned: the distance to its 8th nearest neighbour.
        spacing = torch.cdist(points, points).topk(9, largest=False).values[:, -1]
        dense = spacing.argsort()[:int(cfg.dense_share * len(points))]
        index = torch.cat([farthest_point_sample(points, spread),
                           dense[farthest_point_sample(points[dense], cfg.n_patches - spread)]])
    elif cfg.patch_centers == "fps":
        index = farthest_point_sample(points, cfg.n_patches)
    else:
        raise ValueError(f"unknown patch_centers {cfg.patch_centers!r}")
    centers = points[index]
    nearest = torch.cdist(centers, points).topk(cfg.patch_size, largest=False)
    neighbors = nearest.indices
    patches = points[neighbors] - centers[:, None]
    if cfg.patch_centers == "density":
        radius = nearest.values[:, -1:].clamp_min(1e-6)
        patches = patches / radius[:, :, None]
        centers = torch.cat([centers, torch.log(radius * cfg.length_scale)], dim=1)
    if cfg.use_normals:
        if normals is None:
            raise ValueError("cfg.use_normals is set but no normals were given")
        patches = torch.cat([patches, normals[neighbors]], dim=-1)
    return patches, centers


def position_features(positions: torch.Tensor, frequencies: int) -> torch.Tensor:
    """Sines and cosines of normalized positions (..., 3) at doubling frequencies: (..., 6 * frequencies).

    The finest wavelength at 8 frequencies is about 15 cm, for the length scale of 3 m.
    """
    scales = math.pi * 2.0 ** torch.arange(frequencies, device=positions.device, dtype=positions.dtype)
    angles = positions[..., None] * scales
    return torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)


def time_features(times: torch.Tensor, frequencies: int) -> torch.Tensor:
    """Sines and cosines of times in seconds (...) at wavelengths halving from 16 s: (..., 2 * frequencies).

    At 8 frequencies the shortest wavelength is 0.125 s, so chunks 0.05 s apart stay distinct.
    """
    scales = (2.0 * math.pi / 16.0) * 2.0 ** torch.arange(frequencies, device=times.device, dtype=times.dtype)
    angles = times[..., None] * scales
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Attention(nn.Module):
    """Multi-head attention. mask is (B, 1, Q, K) and True where the query may attend."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], self.n_heads, -1).transpose(1, 2)

    def project(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values for a context, to reuse across calls to attend()."""
        return self._split(self.key(context)), self._split(self.value(context))

    def attend(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
               mask: torch.Tensor | None = None) -> torch.Tensor:
        attended = F.scaled_dot_product_attention(self._split(self.query(queries)), keys, values, attn_mask=mask)
        return self.out(attended.transpose(1, 2).flatten(2))

    def forward(self, queries: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.attend(queries, *self.project(context), mask)


def _full_precision(x: torch.Tensor):
    """Turns mixed precision off for a block. Positions go in and come out at full precision:
    half precision keeps about three digits, which is centimetres over a room."""
    return torch.autocast(device_type=x.device.type, enabled=False)


def _mlp(d_model: int, ratio: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_model, ratio * d_model), nn.GELU(), nn.Linear(ratio * d_model, d_model))


class WallLayer(nn.Module):
    """Pre-LayerNorm self-attention among wall tokens."""

    def __init__(self, cfg: TrajectoryConfig):
        super().__init__()
        self.norm_attn = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)
        self.norm_mlp = nn.LayerNorm(cfg.d_model)
        self.mlp = _mlp(cfg.d_model, cfg.mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_attn(x)
        x = x + self.attn(h, h)
        return x + self.mlp(self.norm_mlp(x))


class WallEncoder(nn.Module):
    """Mini PointNet on each patch, a center embedding, then self-attention (section 4.1)."""

    def __init__(self, cfg: TrajectoryConfig):
        super().__init__()
        point_dim = 6 if cfg.use_normals else 3
        hidden = cfg.point_hidden
        self.point_mlp = nn.Sequential(nn.Linear(point_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                       nn.Linear(2 * hidden, cfg.d_model))
        self.position_frequencies = cfg.position_frequencies
        center_dim = (4 if cfg.patch_centers in ("density", "spacing") else 3) + cfg.position_feature_dim
        self.center_mlp = nn.Sequential(nn.Linear(center_dim, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.layers = nn.ModuleList(WallLayer(cfg) for _ in range(cfg.wall_layers))
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, patches: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """patches (R, M, m, point_dim), centers (R, M, 3 or 4) -> wall tokens (R, M, d)."""
        with _full_precision(patches):
            patches, centers = patches.float(), centers.float()
            if self.position_frequencies:
                centers = torch.cat([centers, position_features(centers[..., :3], self.position_frequencies)], dim=-1)
            x = self.point_mlp(patches).amax(dim=2) + self.center_mlp(centers)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class DecoderBlock(nn.Module):
    """Causal self-attention, cross-attention to the walls, then an MLP (section 4.3)."""

    def __init__(self, cfg: TrajectoryConfig):
        super().__init__()
        self.norm_self = nn.LayerNorm(cfg.d_model)
        self.self_attn = Attention(cfg.d_model, cfg.n_heads)
        self.norm_cross = nn.LayerNorm(cfg.d_model)
        self.cross_attn = Attention(cfg.d_model, cfg.n_heads)
        self.norm_mlp = nn.LayerNorm(cfg.d_model)
        self.mlp = _mlp(cfg.d_model, cfg.mlp_ratio)

    def wall_memory(self, walls: torch.Tensor, wall_index: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """The walls' attention keys and values, one set per sample."""
        keys, values = self.cross_attn.project(walls)
        return (keys, values) if wall_index is None else (keys[wall_index], values[wall_index])

    def forward(self, x: torch.Tensor, walls: torch.Tensor, self_mask: torch.Tensor,
                wall_index: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm_self(x)
        x = x + self.self_attn(h, h, self_mask)
        x = x + self.cross_attn.attend(self.norm_cross(x), *self.wall_memory(walls, wall_index))
        return x + self.mlp(self.norm_mlp(x))


@dataclass
class Prediction:
    mean: torch.Tensor  # (B, S, C, 3) next-chunk mean, normalized offset from p_now
    logvar: torch.Tensor  # (B, S, C, 3)


class TrajectoryModel(nn.Module):
    def __init__(self, cfg: TrajectoryConfig):
        super().__init__()
        self.cfg = cfg
        self.wall_encoder = WallEncoder(cfg)
        self.chunk_mlp = nn.Sequential(nn.Linear(cfg.token_input_dim, cfg.d_model), nn.GELU(),
                                       nn.Linear(cfg.d_model, cfg.d_model))
        # A chunk's place in the sequence: a learned embedding per slot, or features of its time.
        self.slot_embedding = None if cfg.time_frequencies else nn.Embedding(cfg.num_tokens, cfg.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.decoder_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        if cfg.physics_residual:
            # Per chunk: a log-variance for each step, plus a correction to the ballistic extension
            # of the previous chunk, as a shift (3) and a change in velocity (3). The corrected chunk
            # is still a clean arc, so the next chunk's extension has no jitter to mistake for
            # velocity. At a bounce the velocity change is the impulse.
            self.head = nn.Linear(cfg.d_model, 3 * cfg.chunk_len + 6)
            with torch.no_grad():  # start at zero correction: an untrained model is plain ballistic flight
                self.head.weight[-6:] = 0.0
                self.head.bias[-6:] = 0.0
        else:
            self.head = nn.Linear(cfg.d_model, 6 * cfg.chunk_len)
        self.register_buffer("causal", torch.tril(torch.ones(cfg.num_tokens, cfg.num_tokens, dtype=torch.bool)),
                             persistent=False)
        # Next-chunk steps, in seconds after a chunk's last position, for the physics residual.
        self.register_buffer("step_times", cfg.dt * torch.arange(1, cfg.chunk_len + 1, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("gravity", torch.tensor(cfg.gravity, dtype=torch.float32) / cfg.length_scale,
                             persistent=False)

    def encode_walls(self, patches: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """Wall tokens (R, M, d). Cache these per room at inference time."""
        return self.wall_encoder(patches, centers)

    def _embed_chunks(self, chunks: torch.Tensor, time_offsets: torch.Tensor, mask: torch.Tensor,
                      first_slot: int = 0) -> torch.Tensor:
        first = chunks[:, :, :1]
        features = torch.cat([(chunks - first).flatten(2), first[:, :, 0], time_offsets[:, :, None]], dim=-1)
        if self.cfg.position_frequencies:
            ends = torch.stack([chunks[:, :, 0], chunks[:, :, -1]], dim=2)  # where the chunk starts and ends
            features = torch.cat([features, position_features(ends, self.cfg.position_frequencies).flatten(2)], dim=-1)
        if self.slot_embedding is None:
            features = torch.cat([features, time_features(time_offsets, self.cfg.time_frequencies)], dim=-1)
            with _full_precision(features):
                return self.chunk_mlp(features.float()) * mask[:, :, None]
        slots = first_slot + torch.arange(chunks.shape[1], device=chunks.device)
        with _full_precision(features):
            tokens = self.chunk_mlp(features.float()) + self.slot_embedding(slots)
        return tokens * mask[:, :, None]

    def _causal(self, size: int) -> torch.Tensor:
        """Lower-triangular (size, size) mask, grown when a sequence is longer than any before."""
        if size > self.causal.shape[0]:
            self.causal = torch.tril(torch.ones(size, size, dtype=torch.bool, device=self.causal.device))
        return self.causal[:size, :size]

    def _ballistic_offset(self, chunks: torch.Tensor, p_now: torch.Tensor) -> torch.Tensor:
        """Constant-gravity extrapolation of each chunk into the next one, as an offset from p_now."""
        C, dt = self.cfg.chunk_len, self.cfg.dt
        duration = (C - 1) * dt
        # Mean velocity over a chunk is its midpoint velocity; advance it to the chunk's end.
        v_end = (chunks[:, :, -1] - chunks[:, :, 0]) / duration + self.gravity * duration / 2
        t = self.step_times[None, None, :, None]
        future = chunks[:, :, -1:] + v_end[:, :, None] * t + 0.5 * self.gravity * t**2
        return future - p_now[:, None, None]

    def forward(self, chunks: torch.Tensor, time_offsets: torch.Tensor, mask: torch.Tensor, walls: torch.Tensor,
                p_now: torch.Tensor | None = None, wall_index: torch.Tensor | None = None) -> Prediction:
        """Predict each slot's next chunk.

        chunks (B, S, C, 3), time_offsets (B, S), mask (B, S), walls (B, M, d).
        p_now (B, 3) is only needed when cfg.physics_residual is on.
        With wall_index (B,), walls are (R, M, d), one per room, and sample i uses walls[wall_index[i]].
        That gives the same result as indexing them first and is cheaper when samples share rooms.
        """
        S = chunks.shape[1]
        # Valid tokens attend to themselves and earlier valid tokens. Every token keeps
        # itself in view so padded rows aren't empty, which would give NaNs.
        self_mask = self._causal(S)[None, None] & mask[:, None, None, :]
        self_mask = self_mask | torch.eye(S, dtype=torch.bool, device=mask.device)[None, None]
        x = self._embed_chunks(chunks, time_offsets, mask)
        for block in self.blocks:
            x = block(x, walls, self_mask, wall_index)
        return self._predict(x, chunks, p_now)

    def _predict(self, x: torch.Tensor, chunks: torch.Tensor, p_now: torch.Tensor | None) -> Prediction:
        C = self.cfg.chunk_len
        with _full_precision(x):
            out = self.head(self.norm(x.float()))
        if self.cfg.physics_residual:
            logvar = out[..., :3 * C].view(*x.shape[:2], C, 3)
            shift, velocity_change = out[..., None, -6:-3], out[..., None, -3:]
            # Velocity change is in normalized units per chunk, so both outputs are of order one.
            progress = (self.step_times / (C * self.cfg.dt))[None, None, :, None]
            mean = self._ballistic_offset(chunks, p_now) + shift + velocity_change * progress
        else:
            out = out.view(*x.shape[:2], C, 6)
            mean, logvar = out[..., :3], out[..., 3:]
        return Prediction(mean, logvar.clamp(self.cfg.logvar_min, self.cfg.logvar_max))

    def extend(self, cache: dict, chunk: torch.Tensor, time_offset: torch.Tensor, mask: torch.Tensor,
               walls: torch.Tensor, p_now: torch.Tensor | None = None, wall_index: torch.Tensor | None = None) -> Prediction:
        """Append tokens to a sequence and predict from them, reusing earlier work.

        The decoder is causal, so earlier tokens' states never change. `cache` holds what later
        tokens need from them, plus the walls' attention keys and values, and is updated in
        place; start with {}. The walls must be the same on every call.
        chunk is (B, S_new, C, 3) and mask (B, S_total) covers earlier and new tokens. Gives the
        same predictions as forward() on the whole sequence, for the new tokens only.
        """
        first_slot = mask.shape[1] - chunk.shape[1]
        x = self._embed_chunks(chunk, time_offset, mask[:, first_slot:], first_slot)
        S = mask.shape[1]
        rows = torch.arange(first_slot, S, device=mask.device)
        self_mask = (self._causal(S)[first_slot:][None, None] & mask[:, None, None, :]) \
            | (rows[:, None] == torch.arange(S, device=mask.device))[None, None]
        if not cache:
            cache["tokens"] = [None] * len(self.blocks)
            cache["walls"] = [block.wall_memory(walls, wall_index) for block in self.blocks]
        for i, block in enumerate(self.blocks):
            h = block.norm_self(x)
            cache["tokens"][i] = h if cache["tokens"][i] is None else torch.cat([cache["tokens"][i], h], dim=1)
            x = x + block.self_attn(h, cache["tokens"][i], self_mask)
            x = x + block.cross_attn.attend(block.norm_cross(x), *cache["walls"][i])
            x = x + block.mlp(block.norm_mlp(x))
        return self._predict(x, chunk, p_now)
