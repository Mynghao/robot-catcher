"""Fetch part of PhysXNet (https://huggingface.co/datasets/Caoza/PhysX-3D): the meshes and
annotations of chosen objects, without the 16 GB archive they sit in.

    python scripts/fetch_physxnet.py --out data/physxnet_sample --names 150 --per-name 1
    python scripts/fetch_physxnet.py --out data/physxnet --min-per-name 5 --per-name 40

PhysXNet.zip is read by byte range: first its directory (56 MB, kept as zip_index.json), then
the annotations (23 MB, kept as annotations_all.jsonl), then only the part meshes of the objects
picked. Objects are picked evenly over object names, commonest names first, because the set is
two thirds chairs and tables. Each object becomes objects/<id>.npz (vertices, faces and the part
each face belongs to, in the archive's own units and axes), and annotations.jsonl holds the picked
objects' annotations.

PhysXNet is under the ShapeNet terms of use (non-commercial research; no passing it on except to
colleagues who accept the same terms). data/ is not committed.
"""

import argparse
import io
import json
import struct
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/datasets/Caoza/PhysX-3D/resolve/main/PhysXNet.zip"
AGENT = {"User-Agent": "python-urllib"}


def fetch(low: int, high: int) -> bytes:
    """Bytes low..high of the archive, both included."""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={low}-{high}", **AGENT}), timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


class _Remote(io.RawIOBase):
    """The archive as a file that reads by range, for zipfile to find the directory in."""

    def __init__(self):
        self.pos = 0
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD", headers=AGENT)) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        data = fetch(self.pos, min(self.pos + len(b), self.size) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def unpack(block: bytes, at: int, compressed: int) -> bytes:
    """The file whose local header starts at block[at]."""
    signature, _, _, method, _, _, _, _, _, n, m = struct.unpack("<IHHHHHIIIHH", block[at:at + 30])
    if signature != 0x04034B50:
        raise ValueError("not at a file header")
    data = block[at + 30 + n + m: at + 30 + n + m + compressed]
    return zlib.decompressobj(-15).decompress(data) if method == 8 else data


def parse_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) and triangles (F, 3) of a Wavefront file; faces with more corners are fanned."""
    vertices, faces = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(c.split("/")[0]) for c in line.split()[1:]]
            corners = [c - 1 if c > 0 else len(vertices) + c for c in corners]
            faces += [[corners[0], corners[i], corners[i + 1]] for i in range(1, len(corners) - 1)]
    return np.array(vertices, dtype=np.float32).reshape(-1, 3), np.array(faces, dtype=np.int32).reshape(-1, 3)


def longest_side(annotation: dict) -> float:
    try:
        return max(float(x) for x in str(annotation["dimension"]).split("*"))
    except (KeyError, ValueError):
        return 0.0


def pick(annotations: dict[str, dict], names: int | None, per_name: int, min_per_name: int, min_cm: float, seed: int) -> list[str]:
    """Up to per_name objects of each name that has at least min_per_name, for the commonest `names` names."""
    by_name = defaultdict(list)
    for key in sorted(annotations, key=int):
        if longest_side(annotations[key]) >= min_cm:
            by_name[str(annotations[key].get("object_name", "")).strip().lower()].append(key)
    ranked = sorted((n for n in by_name if n and len(by_name[n]) >= min_per_name), key=lambda n: (-len(by_name[n]), n))
    rng = np.random.default_rng(seed)
    return [key for name in ranked[:names] for key in rng.permutation(by_name[name])[:per_name].tolist()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", type=int, default=None, help="only this many of the commonest object names")
    ap.add_argument("--per-name", type=int, default=40, help="objects of each name, at most")
    ap.add_argument("--min-per-name", type=int, default=1, help="leave out names with fewer objects than this")
    ap.add_argument("--min-cm", type=float, default=15.0, help="leave out objects whose longest side is shorter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "objects").mkdir(parents=True, exist_ok=True)

    index = out / "zip_index.json"
    if not index.exists():
        archive = zipfile.ZipFile(io.BufferedReader(_Remote(), buffer_size=8 << 20))
        index.write_text(json.dumps([(i.filename, i.compress_size, i.header_offset) for i in archive.infolist() if not i.is_dir()]))
        print(f"read the archive's directory: {index}")
    entries = json.loads(index.read_text())
    entries = [(e[0], e[-2], e[-1]) for e in entries]  # an index made by hand may also carry the unpacked size

    everything = out / "annotations_all.jsonl"
    if not everything.exists():
        notes = [e for e in entries if "/finaljson/" in e[0] and e[0].endswith(".json")]
        low = min(e[2] for e in notes)
        block = fetch(low, max(e[2] + e[1] for e in notes) + 4096)
        with open(everything, "w") as f:
            for name, compressed, offset in notes:
                f.write(json.dumps({"id": Path(name).stem, "data": json.loads(unpack(block, offset - low, compressed))}) + "\n")
        print(f"fetched {len(notes)} annotations: {everything}")
    annotations = {row["id"]: row["data"] for row in map(json.loads, open(everything))}

    meshes = defaultdict(list)
    for name, compressed, offset in entries:
        parts = name.split("/")
        if name.endswith(".obj") and "partseg" in parts:
            meshes[parts[parts.index("partseg") + 1]].append((int(Path(name).stem), compressed, offset))
    chosen = [key for key in pick(annotations, args.names, args.per_name, args.min_per_name, args.min_cm, args.seed) if key in meshes]
    todo = [key for key in chosen if not (out / "objects" / f"{key}.npz").exists()]
    print(f"{len(chosen)} objects picked, {len(todo)} to fetch, {sum(c for key in todo for _, c, _ in meshes[key]) / 1e6:.0f} MB")

    def one(key: str) -> int:
        files = sorted(meshes[key], key=lambda f: f[2])
        runs = [[files[0]]]  # files that lie close together come in one request
        for f in files[1:]:
            last = runs[-1][-1]
            runs[-1].append(f) if f[2] - (last[2] + last[1]) < 256_000 else runs.append([f])
        vertices, faces, part = [], [], []
        count, fetched = 0, 0
        for run in runs:
            low = run[0][2]
            block = fetch(low, run[-1][2] + run[-1][1] + 1024)
            fetched += len(block)
            for number, compressed, offset in run:
                v, f = parse_obj(unpack(block, offset - low, compressed).decode("utf-8", "replace"))
                vertices.append(v), faces.append(f + count), part.append(np.full(len(f), number, dtype=np.int16))
                count += len(v)
        np.savez_compressed(out / "objects" / f"{key}.npz", vertices=np.concatenate(vertices), faces=np.concatenate(faces),
                            face_part=np.concatenate(part))
        return fetched

    with ThreadPoolExecutor(args.workers) as pool:
        total = sum(pool.map(one, todo))
    with open(out / "annotations.jsonl", "w") as f:
        for key in chosen:
            f.write(json.dumps({"id": key, "data": annotations[key]}) + "\n")
    print(f"fetched {total / 1e6:.0f} MB; {len(chosen)} objects in {out / 'objects'}")


if __name__ == "__main__":
    main()
