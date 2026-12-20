"""Package a CarlaSC Cartesian Test clip as a WorldOcc occupancy scene.

CarlaSC frames are ego-centred 128 x 128 x 8 semantic grids at 0.4 m and
10 Hz.  The Test split has no box/track annotations, so moving vehicles are
kept as an unassociated per-frame traffic layer and the static background is
fused across frames.  A 20 s demo clip uses 40 frames at 2 Hz.
"""

import argparse
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from .build import DYNAMIC, FREE, GROUND, RES, STATIC, Z, fill_ground, project, traffic_layers

CACHE = Path.home() / ".cache" / "worldocc-drive"
SOURCE = CACHE / "carlasc" / "Cartesian" / "Test"
OUT = CACHE / "clip-maps"

# DynamicCity conf/vae/dataset/carlasc.yaml raw 23-class -> 12-class.
CARLASC_SEMANTIC_MAP = np.array(
    [0, 1, 2, 3, 4, 5, 6, 6, 8, 9, 10, 2, 5, 3, 7, 3, 3, 2, 5, 3, 3, 3, 7],
    dtype=np.int64,
)
# CarlaSC 12-class free-last order -> shared WorldOcc-OCC semantic ids.
CARLASC_TO_OCC = np.array(
    [15, 1, 0, 7, 15, 11, 14, 13, 16, 4, 2, 17],
    dtype=np.uint8,
)
SOURCE_SIZE = 128
SOURCE_HALF = SOURCE_SIZE * RES / 2
PAD_OFFSET = 100 - SOURCE_SIZE // 2  # 128 cells centred in the 200-cell clip view
SUPPORT = np.zeros((200, 200), dtype=bool)
SUPPORT[PAD_OFFSET : PAD_OFFSET + SOURCE_SIZE, PAD_OFFSET : PAD_OFFSET + SOURCE_SIZE] = True
SUPPORT_FLAT = SUPPORT.ravel()

SCENES = {
    "carlasc-heavy": ("Town10_Heavy", 760),
    "carlasc-medium": ("Town10_Medium", 620),
    "carlasc-light": ("Town10_Light", 1580),
}


def convert_label(path):
    raw = np.fromfile(path, dtype=np.uint32).reshape(SOURCE_SIZE, SOURCE_SIZE, 8)
    mapped = CARLASC_SEMANTIC_MAP[raw]
    cls = np.where(mapped == 0, 11, mapped - 1)
    return CARLASC_TO_OCC[cls]


def read_scene(root, town):
    folder = Path(root) / town / "cartesian"
    poses = np.loadtxt(folder / "poses.txt", dtype=np.float64).reshape(-1, 3, 4)
    poses4 = np.tile(np.eye(4), (len(poses), 1, 1))
    poses4[:, :3] = poses
    return folder / "evaluation", poses4


def world_grid(meta):
    xy = np.asarray(meta["route"], dtype=np.float64)
    a = np.asarray(meta["yaw"], dtype=np.float64)
    extent = SOURCE_HALF * (np.abs(np.sin(a)) + np.abs(np.cos(a)))[:, None]
    lo = np.floor((xy - extent).min(axis=0) / RES).astype(int)
    hi = np.ceil((xy + extent).max(axis=0) / RES).astype(int)
    return lo, hi - lo


def fuse(meta, frames):
    """Fuse static labels from padded 200-cell ego views with support masking."""
    origin, shape = world_grid(meta)
    n = int(np.prod(shape))
    channel = np.full(18, -1)
    channel[STATIC] = np.arange(len(STATIC))
    votes = np.zeros((n, Z, len(STATIC)), np.uint8)
    seen = np.zeros(n, np.uint8)
    occluded = np.zeros(n, bool)
    for k in range(len(frames)):
        dst, src = project(meta, k, origin, shape)
        keep = SUPPORT_FLAT[src]
        dst, src = dst[keep], src[keep]
        cols = frames[k].reshape(-1, Z)[src]
        seen[dst] += 1
        occluded[dst] |= DYNAMIC[cols].any(axis=1)
        i, z = np.nonzero((channel[cols] >= 0) & ~DYNAMIC[cols])
        votes[dst[i], z, channel[cols[i, z]]] += 1
    best = votes.max(axis=2)
    grid = np.where(
        best.astype(int) * 100 >= np.maximum(1, seen[:, None].astype(int) * 15),
        STATIC[votes.argmax(axis=2)],
        FREE,
    ).astype(np.uint8)
    grid = grid.reshape(*shape, Z)
    seen = seen.reshape(shape)
    hidden = occluded.reshape(shape) & (grid == FREE).all(axis=2)
    hole = hidden & (seen > 0)
    filled = fill_ground(grid, seen > 0, hidden)
    assert not DYNAMIC[grid].any()
    return origin, grid, seen, filled, dict(holes=int(hole.sum()), filled=int(filled.sum()))


def build_clip(source, town, start, name, out=OUT, n_frames=40, step=5):
    labels, poses = read_scene(source, town)
    if start < 0 or start + step * (n_frames - 1) >= len(poses):
        raise ValueError("Clip exceeds CarlaSC scene")
    ref0 = np.linalg.inv(poses[start])
    meta = dict(
        version=3,
        id=name,
        speed=0.0,
        route=[],
        yaw=[],
        windows=[],
        actors=[],
        actorStep=10,
        parked=[],
        traffic=[],
    )
    frames = []
    for k in range(n_frames):
        frame_idx = start + step * k
        pose = ref0 @ poses[frame_idx]
        x, y = pose[:2, 3]
        yaw = math.atan2(pose[1, 0], pose[0, 0])
        meta["route"].append([round(float(x), 3), round(float(y), 3)])
        meta["yaw"].append(round(float(yaw), 5))
        grid = convert_label(labels / f"{frame_idx:06d}.label")
        padded = np.full((200, 200, Z), FREE, np.uint8)
        # CarlaSC z=0 is the road surface; existing Drive maps expect ground at z=1.
        padded[PAD_OFFSET : PAD_OFFSET + SOURCE_SIZE, PAD_OFFSET : PAD_OFFSET + SOURCE_SIZE, 1:9] = grid
        frames.append(padded)
    route = np.asarray(meta["route"], dtype=np.float64)
    if len(route) > 1:
        meta["speed"] = round(float(np.linalg.norm(route[1] - route[0]) * 2), 3)
    origin, grid, seen, filled, stats = fuse(meta, frames)
    parked = np.zeros((len(frames),), dtype=bool)
    offsets, words = traffic_layers(meta, frames, np.zeros((len(frames), 200, 200, Z), bool))
    meta.pop("traffic", None)
    meta.update(
        id=name,
        origin=origin.tolist(),
        shape=list(grid.shape[:2]),
        offsets=offsets,
        resolution=RES,
        depth=Z,
    )
    # No actor boxes exist in CarlaSC; keep an explicitly empty timeline.
    meta["actors"] = []
    meta["windows"] = []
    head = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    flags = (seen > 0).astype(np.uint8) + filled.astype(np.uint8)
    data = (
        struct.pack("<I", len(head))
        + head
        + flags.tobytes()
        + grid.tobytes()
        + words.tobytes()
    )
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    dest = out / (name + ".wmap")
    dest.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    distance = float(
        sum(np.linalg.norm(route[k + 1] - route[k]) for k in range(len(route) - 1))
    )
    return dict(
        scene=name,
        town=town,
        start=start,
        frames=len(frames),
        distance=round(distance, 1),
        map_shape=meta["shape"],
        traffic=int(len(words)),
        actors=0,
        parked=0,
        static_vehicle_voxels=0,
        packed=dest.stat().st_size,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for name in args.scenes or SCENES:
        town, start = SCENES[name]
        print(json.dumps(build_clip(args.source, town, start, name, args.out)), flush=True)


if __name__ == "__main__":
    main()
