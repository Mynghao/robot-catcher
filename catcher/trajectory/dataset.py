"""Load generated trajectories and rooms for training and evaluation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import TrajectoryConfig
from .model import build_wall_patches


@dataclass
class Split:
    positions: torch.Tensor  # (N, T, 3) clean positions in metres
    room_index: torch.Tensor  # (N,) index into patches and centers
    patches: torch.Tensor  # (R, M, m, 3 or 6)
    centers: torch.Tensor  # (R, M, 3 or 4)
    # Bounce datasets only.
    bounce_time: torch.Tensor | None = None  # (N,) seconds from the start of the throw
    surface_type: torch.Tensor | None = None  # (N,) index into surface_names
    surface_names: tuple[str, ...] = ()
    # Long-clip datasets only. Positions past a clip's length hold where the ball stopped and are not data.
    lengths: torch.Tensor | None = None  # (N,) valid steps in each clip
    bounce_times: torch.Tensor | None = None  # (N, B) seconds, padded with inf
    bounce_surface: torch.Tensor | None = None  # (N, B) index into surface_names, padded with -1
    # Furnished datasets only: what each bounce was off, which the model is never told.
    bounce_material: torch.Tensor | None = None  # (N, B) index into the scene's materials, padded with -1
    bounce_restitution: torch.Tensor | None = None  # (N, B) share of normal speed kept, padded with nan
    # Second-version datasets only: clips that are a short throw at an object from close by.
    contact: torch.Tensor | None = None  # (N,) bool

    def _subset(self, keep: torch.Tensor) -> "Split":
        pick = lambda x: None if x is None else x[keep]  # noqa: E731
        return Split(self.positions[keep], self.room_index[keep], self.patches, self.centers,
                     pick(self.bounce_time), pick(self.surface_type), self.surface_names,
                     pick(self.lengths), pick(self.bounce_times), pick(self.bounce_surface),
                     pick(self.bounce_material), pick(self.bounce_restitution), pick(self.contact))

    def room_patches(self, rooms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Patches and centres of the given rooms, as float32 on the device the positions are on.

        A big dataset keeps its patches in main memory at half precision, and only the rooms of
        the batch at hand are sent to the GPU.
        """
        device = self.positions.device
        index = rooms.to(self.patches.device)
        return self.patches[index].to(device).float(), self.centers[index].to(device)

    def first_per_room(self, per_room: int) -> "Split":
        """The first `per_room` throws of each room, so smaller training sets nest inside larger ones."""
        keep = []
        for room in range(self.patches.shape[0]):
            keep.append(torch.nonzero(self.room_index == room).flatten()[:per_room])
        return self._subset(torch.cat(keep))

    def sample_throws(self, batch_size: int, generator: torch.Generator | None = None,
                      rooms_per_batch: int = 0, contact_share: float | None = None) -> torch.Tensor:
        """Throw indices for a training batch. With rooms_per_batch, all of them come from that many
        rooms. With contact_share, on a dataset that has contact clips, about that share of the
        batch are contact clips and the rest are not; a room that lacks one kind gives the other."""
        device = self.positions.device
        if contact_share is None or self.contact is None:
            kinds = [None]
            wanted = torch.zeros(batch_size, dtype=torch.long)
        else:
            kinds = [False, True]
            wanted = (torch.rand(batch_size, generator=generator) < contact_share).long()
        if not hasattr(self, "_by_room"):
            self._by_room = {}
        tables = []
        for kind in kinds:
            if kind not in self._by_room:
                rows = torch.arange(len(self.room_index)) if kind is None else torch.nonzero(self.contact.cpu() == kind).flatten()
                rooms = self.room_index.cpu()[rows]
                count = torch.bincount(rooms, minlength=self.patches.shape[0])
                self._by_room[kind] = (rows[torch.argsort(rooms, stable=True)], torch.cumsum(count, 0) - count, count)
            tables.append(self._by_room[kind])
        order = torch.cat([t[0] for t in tables])
        shift = torch.tensor([0] + [len(t[0]) for t in tables[:-1]]).cumsum(0)
        start = torch.stack([t[1] + s for t, s in zip(tables, shift)])  # (kinds, rooms)
        count = torch.stack([t[2] for t in tables])
        occupied = torch.nonzero(count.sum(0)).flatten()
        if rooms_per_batch <= 0:
            room = occupied[torch.randint(0, len(occupied), (batch_size,), generator=generator)] if len(kinds) > 1 else None
            if room is None:
                return torch.randint(0, self.positions.shape[0], (batch_size,), generator=generator).to(device)
        else:
            chosen = occupied[torch.randint(0, len(occupied), (rooms_per_batch,), generator=generator)]
            room = chosen[torch.randint(0, rooms_per_batch, (batch_size,), generator=generator)]
        if len(kinds) > 1:
            wanted = torch.where(count[wanted, room] > 0, wanted, 1 - wanted)
        within = (torch.rand(batch_size, generator=generator) * count[wanted, room]).long()
        return order[start[wanted, room] + within].to(device)


def _room_patches(root: Path, cfg: TrajectoryConfig, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Patches for every room in the dataset, built once per patch setting and cached on disk."""
    key = f"{cfg.n_patches}x{cfg.patch_size}_{cfg.patch_centers}_{'normals' if cfg.use_normals else 'xyz'}"
    cache = root / f"patches_{key}.pt"
    if cache.exists():
        saved = torch.load(cache, weights_only=True)
        return saved["patches"], saved["centers"]
    patches, centers = [], []
    # In room-id order, by number: sorted as text, room_10000 would land between room_1000 and room_1001.
    for path in sorted((root / "rooms").glob("room_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
        room = np.load(path)
        normals = torch.from_numpy(room["normals"]).to(device) if cfg.use_normals else None
        p, c = build_wall_patches(torch.from_numpy(room["points"]).to(device), cfg, normals)
        patches.append(p.cpu())
        centers.append(c.cpu())
    patches, centers = torch.stack(patches), torch.stack(centers)
    # Written whole or not at all, so runs that start together on one dataset can't read half a file.
    partial = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    torch.save({"patches": patches, "centers": centers}, partial)
    partial.replace(cache)
    return patches, centers


PATCHES_ON_DEVICE = 8192  # with more rooms than this, patches stay in main memory


def _load_packed(root: Path, split: str, cfg: TrajectoryConfig, device: str, share: tuple[int, int] | None = None) -> Split:
    """A split of a packed dataset (generate_furnished.pack): flat .npy files, read in pieces.

    share = (i, n) keeps only the rooms whose number leaves i when divided by n: one of n equal
    parts that together are the whole split. Each of n training processes takes its own part,
    so none has to hold all of a big dataset on its GPU.
    """
    meta = json.loads((root / "meta.json").read_text())
    names = meta["split_names"]
    if split not in names:
        raise ValueError(f"unknown split {split!r}; expected one of {names}")
    made = meta["patches"]
    asked = {"n_patches": cfg.n_patches, "patch_size": cfg.patch_size, "patch_centers": cfg.patch_centers,
             "use_normals": cfg.use_normals, "dense_share": cfg.dense_share, "length_scale": cfg.length_scale}
    if made != asked:
        raise ValueError(f"{root} was packed with patches {made}, but the model is set up for {asked}")
    keep = np.flatnonzero(np.load(root / "split.npy") == names.index(split))
    room_id = np.load(root / "room_id.npy")
    if share is not None:
        keep = keep[room_id[keep] % share[1] == share[0]]
    if not len(keep):
        raise ValueError(f"{root} has no clips in split {split!r}" + (f", part {share[0]} of {share[1]}" if share else ""))
    unique, room_index = np.unique(room_id[keep], return_inverse=True)

    def column(name: str, where: str = device, rows: np.ndarray = keep, dtype=None) -> torch.Tensor:
        source = np.load(root / f"{name}.npy", mmap_mode="r")
        out = torch.empty((len(rows), *source.shape[1:]), dtype=dtype or torch.from_numpy(source[:1].copy()).dtype, device=where)
        step = max(1, (256 << 20) // max(1, source[0].nbytes))  # about 256 MB at a time
        for i in range(0, len(rows), step):
            part = rows[i:i + step]
            # Rows in one run are read as a slice, which is far faster from a file than picking them out.
            block = source[part[0]:part[-1] + 1] if part[-1] - part[0] + 1 == len(part) else source[part]
            out[i:i + step] = torch.from_numpy(np.array(block)).to(where)
        return out

    where = device if len(unique) <= PATCHES_ON_DEVICE else "cpu"
    return Split(column("positions"), torch.from_numpy(room_index).to(device),
                 column("patches", where, unique), column("centers", where, unique),
                 surface_names=tuple(meta["surface_names"]), lengths=column("length", dtype=torch.long),
                 bounce_times=column("bounce_times"), bounce_surface=column("bounce_surface", dtype=torch.long),
                 bounce_material=column("bounce_material", dtype=torch.long),
                 bounce_restitution=column("bounce_restitution", dtype=torch.float32),
                 contact=column("contact", dtype=torch.bool) if (root / "contact.npy").exists() else None)


def load_split(root: Path | str, split: str, cfg: TrajectoryConfig, device: str = "cpu",
               share: tuple[int, int] | None = None) -> Split:
    """A split of a dataset, on `device`. `share` loads one part of a packed dataset (see _load_packed)."""
    root = Path(root)
    if (root / "meta.json").exists():
        return _load_packed(root, split, cfg, device, share)
    if share is not None:
        raise ValueError("only a packed dataset can be loaded in parts")
    data = np.load(root / "trajectories.npz")
    names = data["split_names"].tolist()
    if split not in names:
        raise ValueError(f"unknown split {split!r}; expected one of {names}")
    keep = data["split"] == names.index(split)
    # Room files are numbered from 0 in room_id order, so ids index the stacked patches directly.
    unique, room_index = np.unique(data["room_id"][keep], return_inverse=True)
    patches, centers = _room_patches(root, cfg, device)
    extra = {}
    if "bounce_time" in data:
        extra = {"bounce_time": torch.from_numpy(data["bounce_time"][keep]).float().to(device),
                 "surface_type": torch.from_numpy(data["surface_type"][keep]).to(device),
                 "surface_names": tuple(data["surface_names"].tolist())}
    if "length" in data:
        extra = {"lengths": torch.from_numpy(data["length"][keep]).long().to(device),
                 "bounce_times": torch.from_numpy(data["bounce_times"][keep]).float().to(device),
                 "bounce_surface": torch.from_numpy(data["bounce_surface"][keep]).long().to(device),
                 "surface_names": tuple(data["surface_names"].tolist())}
    return Split(torch.from_numpy(data["positions"][keep]).to(device), torch.from_numpy(room_index).to(device),
                 patches[unique].to(device), centers[unique].to(device), **extra)
