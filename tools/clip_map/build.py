"""Build a world-aligned static volume and sparse per-frame traffic from a Drive clip."""

import gzip
import hashlib
import json
import struct

import numpy as np
from .parking import VEHICLES
from .actors import restrict_to_map
from scipy.ndimage import distance_transform_edt, uniform_filter

SIZE, Z, RES, FREE = 200, 12, 0.4, 17
DYNAMIC = np.isin(np.arange(18), [2, 3, 4, 5, 6, 7, 9, 10])
GROUND = (11, 12, 13, 14)
STATIC = np.r_[np.flatnonzero(~DYNAMIC[:FREE]), VEHICLES]


def world_grid(meta):
    xy, a = np.array(meta["route"]), np.array(meta["yaw"])
    extent = 40 * (np.abs(np.sin(a)) + np.abs(np.cos(a)))[:, None]
    lo = np.floor((xy - extent).min(axis=0) / RES).astype(int)
    hi = np.ceil((xy + extent).max(axis=0) / RES).astype(int)
    return lo, hi - lo


def project(meta, k, origin, shape):
    """Gather source voxels at world cell centers. No forward-splat gaps on turns."""
    x, y = meta["route"][k]
    a = meta["yaw"][k]
    c, s = np.cos(a), np.sin(a)
    radius = (abs(c) + abs(s)) * 40
    axes = []
    for offset, count, center in zip(origin, shape, (x, y)):
        axis = (np.arange(count) + offset + 0.5) * RES - center
        indices = np.flatnonzero(np.abs(axis) <= radius)
        axes.append((indices, axis[indices]))
    (ix, u), (iy, v) = axes
    i = np.floor((c * u[:, None] + s * v) / RES + 100).astype(int)
    j = np.floor((c * v - s * u[:, None]) / RES + 100).astype(int)
    ok = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
    dest = (ix[:, None] * shape[1] + iy)[ok]
    return dest, (i * SIZE + j)[ok]


def fill_ground(grid, support, occluded):
    """Only interpolate empty actor footprints with nearby, consistent surface evidence."""
    holes = occluded & support & np.all(grid == FREE, axis=2)
    ground = np.isin(grid, GROUND)
    has = ground.any(axis=2)
    filled = np.zeros_like(holes)
    if not holes.any() or not has.any():
        return filled
    # Use a real surface voxel (including height), never an entire nearby column.
    dist, (a, b) = distance_transform_edt(~has, return_indices=True)
    z = ground.argmax(axis=2)
    label = np.take_along_axis(grid, z[..., None], axis=2)[..., 0]

    # At least 6 supporting columns, with a 75% majority within 2 m.
    def count(mask):
        return np.rint(
            uniform_filter(mask.astype(float), size=11, mode="constant") * 121
        )

    total = count(has)
    for cls in GROUND:
        near = holes & (dist <= 5) & (total >= 6) & (label[a, b] == cls)
        near &= count(has & (label == cls)) >= 0.75 * total
        i, j = np.nonzero(near)
        grid[i, j, z[a[i, j], b[i, j]]] = cls
        filled |= near
    return filled


def fuse(meta, frames, keep=None, parked=None):
    origin, shape = world_grid(meta)
    Z = int(np.asarray(frames).shape[3])
    n = int(np.prod(shape))
    votes = np.zeros((n, Z, len(STATIC)), np.uint8)
    seen = np.zeros(n, np.uint8)
    occluded = np.zeros(n, bool)
    channel = np.full(18, -1)
    channel[STATIC] = np.arange(len(STATIC))
    for k in range(len(frames)) if keep is None else keep:
        dst, src = project(meta, k, origin, shape)
        cols = frames[k].reshape(-1, Z)[src]
        stationary = parked[k].reshape(-1, Z)[src] if parked is not None else False
        seen[dst] += 1
        occluded[dst] |= DYNAMIC[cols].any(axis=1)
        i, z = np.nonzero(((channel[cols] >= 0) & ~DYNAMIC[cols]) | stationary)
        votes[dst[i], z, channel[cols[i, z]]] += 1
    # Free cells frequently include unobserved space in the exported crops.
    # Keep the strongest static label (including parked vehicles) with at least 15% frame support.
    best = votes.max(axis=2)
    grid = np.where(
        best.astype(int) * 100 >= np.maximum(1, seen[:, None].astype(int) * 15),
        STATIC[votes.argmax(axis=2)],
        FREE,
    ).astype(np.uint8)
    grid = grid.reshape(*shape, Z)
    seen = seen.reshape(shape)
    hidden = occluded.reshape(shape)
    hole = hidden & (grid == FREE).all(axis=2)
    filled = fill_ground(grid, seen > 0, hidden)
    assert not (DYNAMIC[grid] & ~np.isin(grid, VEHICLES)).any()
    if parked is None:
        assert not DYNAMIC[grid].any()
    return (
        origin,
        grid,
        seen,
        filled,
        dict(holes=int(hole.sum()), filled=int(filled.sum())),
    )


def traffic_layers(meta, frames, parked):
    """Keep only traffic voxels not represented by the map or an actor."""
    for window in meta["windows"]:
        window.pop("patches")
        window["intervals"] = len(window["path"]) - 1
    offsets, encoded = [0], []
    for k, frame in enumerate(frames):
        flat = frame.ravel()
        idx = np.flatnonzero(DYNAMIC[flat] & ~parked[k].ravel())
        words = (idx << 5) | flat[idx]
        encoded.append(words.astype("<u4"))
        offsets.append(offsets[-1] + len(words))
    return offsets, np.concatenate(encoded)


def pack(scene, out, meta, frames, parked, moved, original):
    origin, grid, seen, filled, stats = fuse(meta, frames, parked=parked)
    restrict_to_map(meta, origin, seen)
    stats.update(
        parked=len(meta["parked"]), static_vehicle_voxels=int(DYNAMIC[grid].sum())
    )
    offsets, words = traffic_layers(meta, frames, parked | moved)
    assert not (parked & moved).any()
    assert len(words) + parked.sum() + moved.sum() == DYNAMIC[frames].sum()
    meta.update(
        version=3,
        id=scene,
        origin=origin.tolist(),
        shape=list(grid.shape[:2]),
        offsets=offsets,
        resolution=RES,
        depth=int(grid.shape[2]),
    )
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
    dest = out / (scene + ".wmap")
    dest.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    return dict(
        scene=scene,
        frames=len(frames),
        map_shape=meta["shape"],
        original=original,
        packed=dest.stat().st_size,
        traffic=len(words),
        actors=len(meta["actors"]),
        templates=sum(bool(a["body"]) for a in meta["actors"]),
        **stats,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
