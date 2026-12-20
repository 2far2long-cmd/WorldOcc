"""Package a token-verified 2 Hz nuPlan-Occupancy and OpenScene subset as a Drive scene."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .build import pack
from .parking import separate

# Source XYZ is 0.5 m, origin (-50,-50,-3). Sample at Drive cell centres.
# Preserve the source ego origin and planar axes. Source background includes
# both ground and elevated structures. Road dividers belong to the road layer.
# nuPlan has no vegetation class. Use that static obstacle slot for czone_sign
# so the renderer can distinguish construction zones from traffic cones.
LABELS = np.array([17, 15, 4, 2, 7, 8, 1, 16, 0, 255, 255, 255, 11, 13, 12, 1], np.uint8)


def project_point(scene, k, point):
    m = scene.frames[k]
    return m[:2, :2].T @ (np.asarray(point) - m[:2, 3])


def convert(data):
    g = data["occ"]
    if g.shape[1:] != (200, 200, 16) or not np.all(abs(data["dt"] - 500000) < 50000):
        raise ValueError("Expected 200 x 200 x 16 occupancy at 2 Hz")
    if g.min() < 0 or g.max() >= 16 or np.isin(g, [9, 10, 11]).any():
        raise ValueError("Unknown nuPlan occupancy label")
    axis = np.floor(100 + (np.arange(200) - 99.5) * 0.8).astype(int)
    # Source z=5 is the local road at roughly -0.25 m.
    z = np.floor((np.arange(12) * 0.4 - 0.8 + 3) / 0.5 + 1e-8).astype(int)
    raw = g[:, axis[:, None, None], axis[None, :, None], z[None, None, :]]
    frames = LABELS[raw]
    frames[..., :2][raw[..., :2] == 1] = 14
    return frames


def build(path, name, out):
    d = np.load(path, allow_pickle=False)
    xy, yaw = d["xy"], d["yaw"]
    frames = convert(d)
    meta = dict(
        speed=round(2 * np.linalg.norm(xy[1]), 3),
        route=xy.round(3).tolist(),
        yaw=yaw.round(6).tolist(),
        windows=[],
        traffic=[],
    )
    transforms = []
    tracks = []
    for pos, a, raw in zip(xy, yaw, json.loads(str(d["boxes"]))):
        c, s = np.cos(a), np.sin(a)
        m = np.eye(4)
        m[:2, :2] = [[c, s], [-s, c]]
        m[:2, 3] = -m[:2, :2] @ pos
        transforms.append(m)
        tracks.append(
            {
                t: (x, y, h, w, l, cls)
                for t, cls, x, y, h, w, l in raw
                if 0.1 < w < 15 and 0.1 < l < 40
            }
        )
    scene = SimpleNamespace(frames=transforms, tracks=tracks, hz=2, windows={})
    # Select moving vehicles with a complete three-second intervention.
    selected = set()
    for k in [0, len(xy) // 2]:
        if k+6 >= len(xy):
            continue
        options = []
        for t, (x, y, h, w, l, cls) in tracks[k].items():
            if t in selected or cls != 4 or not 1 < w < 3 or not 3 < l < 7:
                continue
            if not all(t in b for b in tracks[k : k + 7]):
                continue
            p = np.array(
                [project_point(scene, j, tracks[j][t][:2]) for j in range(k, k + 7)]
            )
            speed = np.linalg.norm(np.diff(p, axis=0), axis=1) * 2
            if speed.max() > 14 or np.max(abs(p - xy[k : k + 7])) > 40:
                continue
            distance = np.hypot(x, y)
            if distance < 6 or distance > 34:
                continue
            score = (
                abs(distance - 14)
                + max(0, -x)
                + 15 * (np.mean(speed) < 0.4)
                + max(0, speed[0] - 10)
            )
            options.append((score, t, p, h, w, l, cls))
        if not options:
            continue
        _, t, p, h, w, l, cls = min(options, key=lambda row: row[0])
        selected.add(t)
        index = len(meta["windows"])
        scene.windows[k] = (t, None)
        meta["windows"].append(
            dict(
                start=k,
                track=index,
                path=p.round(4).tolist(),
                yaw=round(h + yaw[k], 6),
                size=[w, l],
                label=cls,
                patches=[],
            )
        )
    parked, moved = separate(scene, meta, frames, project_point)
    stats = pack(name, out, meta, frames, parked, moved, path.stat().st_size)
    assert all(
        any(a["id"] == w["track"] for a in meta["actors"]) for w in meta["windows"]
    )
    return stats, len(meta["windows"])


def export(metadata, occ, start, length, dest):
    """Join a single OpenScene log to dense occupancy by exact sample token."""
    import pickle
    with metadata.open("rb") as f:
        seq = sorted(pickle.load(f), key=lambda r: r["timestamp"])[start:start+length]
    if len(seq) != length or length < 2 or start < 0:
        raise ValueError("Bad clip range")
    if any(a["sample_next"] != b["token"] or b["sample_prev"] != a["token"]
           for a, b in zip(seq, seq[1:])):
        raise ValueError("Broken sample chain")
    if any(not np.allclose(a["lidar2ego"], np.eye(4)) for a in seq):
        raise ValueError("Expected ego-aligned box annotations")
    poses = np.stack([a["ego2global"] for a in seq])
    yaw = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    xy = (poses[:, :2, 3]-poses[0, :2, 3]) @ np.array([[c, -s], [s, c]])
    ids, boxes, grids = {}, [], []
    labels = dict(vehicle=4, pedestrian=7, bicycle=2)
    needed = {a['token'] for a in seq}
    files = {}
    for p in occ.rglob('*.npz'):
        if p.stem in needed:
            if p.stem in files:
                raise ValueError("Duplicate sample token " + p.stem)
            files[p.stem] = p
    for a in seq:
        ann = a["anns"]
        rows = []
        for uid, b, name in zip(ann['track_tokens'], ann['gt_boxes'], ann['gt_names']):
            if name in labels:
                rows.append([ids.setdefault(uid, len(ids)), labels[name],
                             *np.asarray(b)[[0, 1, 6, 4, 3]].tolist()])
        boxes.append(rows)
        with np.load(files[a['token']]) as data:
            grids.append(data['occ'])
    np.savez_compressed(dest, occ=np.stack(grids), xy=xy, yaw=yaw-yaw[0],
                        boxes=json.dumps(boxes), dt=np.diff([a['timestamp'] for a in seq]))
