"""Build WorldOcc occupancy scenes from PandaSet semantic LiDAR and cuboids.

PandaSet ships world-frame semantic LiDAR points, tracked 3D cuboids and
camera images for each 8 s log.  The upstream SSCBench-PandaSet occupancy
archive was not released, so this adapter follows the SSCBench voxelisation
protocol for PandaSet: static semantic LiDAR returns are fused across a short
neighbourhood of 10 Hz scans, dynamic objects are labelled from the current
scan and cuboid annotations, and the result is resampled to the Drive 0.4 m,
2 Hz, 128x128x8-equivalent 200x200x12 local grid.

The source grid is ego-centred with x forward, y left and z up.  PandaSet's
sensor frame uses x right, y forward, z up; its cuboid yaw therefore needs no
extra offset after transforming the world points into the Drive ego frame.
"""

import argparse
import gzip
import hashlib
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np


from .build import DYNAMIC, FREE, RES, Z, pack
from .parking import separate, stationary

CACHE = Path.home() / ".cache" / "worldocc-drive" / "pandaset"
OUT = Path.home() / ".cache" / "worldocc-drive" / "clip-maps"

SIZE = 200
FRAMES = 16
STEP = 5  # 10 Hz native -> 2 Hz drive samples
NEIGHBOURHOOD = 4  # static LiDAR aggregation window: +/-0.4 s at 10 Hz

# PandaSet raw segmentation class -> shared WorldOcc Drive semantic slot.
# -1 means ignored (transient sensor artefacts and animals).
RAW_TO_OCC = np.full(64, -1, dtype=np.int16)
RAW_TO_OCC[5] = 16   # Vegetation
RAW_TO_OCC[6] = 14   # Ground
RAW_TO_OCC[7] = 11   # Road
RAW_TO_OCC[8] = 11   # Lane Line Marking
RAW_TO_OCC[9] = 11   # Stop Line Marking
RAW_TO_OCC[10] = 11  # Other Road Marking
RAW_TO_OCC[11] = 13  # Sidewalk
RAW_TO_OCC[12] = 11  # Driveway
RAW_TO_OCC[13] = 4   # Car
RAW_TO_OCC[14] = 10  # Pickup Truck
RAW_TO_OCC[15] = 10  # Medium-sized Truck
RAW_TO_OCC[16] = 10  # Semi-truck
RAW_TO_OCC[17] = 9   # Towed Object
RAW_TO_OCC[18] = 6   # Motorcycle
RAW_TO_OCC[19] = 5   # Construction Vehicle
RAW_TO_OCC[20] = 10  # Other Vehicle - Uncommon
RAW_TO_OCC[21] = 5   # Other Vehicle - Pedicab
RAW_TO_OCC[22] = 4   # Emergency Vehicle
RAW_TO_OCC[23] = 3   # Bus
RAW_TO_OCC[24] = 2   # Personal Mobility Device
RAW_TO_OCC[25] = 2   # Motorized Scooter
RAW_TO_OCC[26] = 2   # Bicycle
RAW_TO_OCC[27] = 3   # Train
RAW_TO_OCC[28] = 3   # Trolley
RAW_TO_OCC[29] = 3   # Tram / Subway
RAW_TO_OCC[30] = 7   # Pedestrian
RAW_TO_OCC[31] = 7   # Pedestrian with Object
RAW_TO_OCC[34] = 15  # Pylons
RAW_TO_OCC[35] = 1   # Road Barriers
RAW_TO_OCC[36] = 15  # Signs
RAW_TO_OCC[37] = 8   # Cones
RAW_TO_OCC[38] = 15  # Construction Signs
RAW_TO_OCC[39] = 1   # Temporary Construction Barriers
RAW_TO_OCC[40] = 0   # Rolling Containers
RAW_TO_OCC[41] = 15  # Building
RAW_TO_OCC[42] = 0   # Other Static Object

VEHICLES = (3, 4, 5, 9, 10)
SCENES = {
    "pandaset-021": "021",
    "pandaset-027": "027",
    "pandaset-095": "095",
}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rounded(x, digits):
    value = round(float(x), digits)
    return 0.0 if value == 0 else value


def rotation_matrix(q):
    w, x, y, z = (float(q[k]) for k in ("w", "x", "y", "z"))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_from_json(pose):
    q = pose["heading"]
    w = float(q["w"])
    x = float(q["x"])
    y = float(q["y"])
    z = float(q["z"])
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    # PandaSet's vehicle/sensor frame has +y forward and +x right.
    # Drive maps use +x forward and +y left.
    R = rotation_matrix(q)
    theta = math.atan2(float(R[1, 1]), float(R[0, 1]))
    return (
        float(pose["position"]["x"]),
        float(pose["position"]["y"]),
        float(pose["position"]["z"]),
        yaw,
        theta,
    )


class Sequence:
    def __init__(self, root):
        self.root = Path(root)
        self.poses_raw = json.loads((self.root / "lidar" / "poses.json").read_text())
        self.poses = [pose_from_json(p) for p in self.poses_raw]
        classes = json.loads(
            (self.root / "annotations" / "semseg" / "classes.json").read_text()
        )
        self.name_to_id = {name: int(key) for key, name in classes.items()}
        self._lidar = {}
        self._semseg = {}
        self._cuboids = {}

    def pose(self, f):
        return self.poses[f]

    def lidar(self, f):
        if f not in self._lidar:
            with gzip.open(self.root / "lidar" / f"{f:02d}.pkl.gz", "rb") as fh:
                df = pickle.load(fh)
            self._lidar[f] = np.stack(
                [
                    df["x"].to_numpy(dtype=np.float32),
                    df["y"].to_numpy(dtype=np.float32),
                    df["z"].to_numpy(dtype=np.float32),
                ],
                axis=1,
            )
        return self._lidar[f]

    def semseg(self, f):
        if f not in self._semseg:
            with gzip.open(
                self.root / "annotations" / "semseg" / f"{f:02d}.pkl.gz", "rb"
            ) as fh:
                df = pickle.load(fh)
            self._semseg[f] = df["class"].to_numpy(dtype=np.int16)
        return self._semseg[f]

    def cuboids(self, f):
        if f not in self._cuboids:
            with gzip.open(
                self.root / "annotations" / "cuboids" / f"{f:02d}.pkl.gz", "rb"
            ) as fh:
                df = pickle.load(fh)
            self._cuboids[f] = df
        return self._cuboids[f]

    def occ_label(self, name):
        raw = self.name_to_id.get(name, -1)
        if raw < 0 or raw >= len(RAW_TO_OCC):
            return -1
        return int(RAW_TO_OCC[raw])


def fit_ground_plane(seq, frame_indices):
    pts = []
    for f in frame_indices:
        p = seq.lidar(f)
        s = seq.semseg(f)
        m = (s == 7) & (np.abs(p[:, 0]) < 120) & (np.abs(p[:, 1]) < 120)
        if m.any():
            pts.append(p[m][:, :3].astype(np.float64))
    p = np.concatenate(pts, axis=0)
    # Robust least-squares plane for the shallow urban slope.
    A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    coef, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
    for _ in range(3):
        res = p[:, 2] - np.einsum("ij,j->i", A, coef)
        keep = np.abs(res) < np.percentile(np.abs(res), 85)
        coef, *_ = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)
    return coef


def plane_height(coef, x, y):
    return coef[0] * x + coef[1] * y + coef[2]


def transform_local(seq, f, coef, frame_pose, frame_idx):
    """World semantic points -> Drive ego-local (forward, left, voxel z)."""
    ex, ey, ez, yawp, theta = frame_pose
    p = seq.lidar(frame_idx)
    cls = seq.semseg(frame_idx)
    if len(cls) != len(p):
        raise ValueError(f"LiDAR / semseg row mismatch at {frame_idx}")
    dx = p[:, 0] - ex
    dy = p[:, 1] - ey
    c, s = math.cos(theta), math.sin(theta)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    h = plane_height(coef, p[:, 0], p[:, 1])
    z = p[:, 2] - h
    return u, v, z, cls


def stamp_points(out, seq, coef, pose, f, dynamic=None):
    u, v, z, raw = transform_local(seq, f, coef, pose, f)
    occ = RAW_TO_OCC[np.clip(raw, 0, len(RAW_TO_OCC) - 1)]
    keep = occ >= 0
    if dynamic is True:
        keep &= np.isin(occ, [2, 3, 4, 5, 6, 7, 9, 10])
    elif dynamic is False:
        keep &= ~np.isin(occ, [2, 3, 4, 5, 6, 7, 9, 10])
    # PandaSet includes the ego vehicle's own roof points, labelled Car.
    # Drop the ego footprint so they do not become a phantom obstacle.
    keep &= ~((np.abs(u) < 1.8) & (np.abs(v) < 1.0))
    i = np.floor(u[keep] / RES + 100).astype(np.int32)
    j = np.floor(v[keep] / RES + 100).astype(np.int32)
    zz = np.floor(z[keep] / RES + 1).astype(np.int32)
    lab = occ[keep].astype(np.uint8)
    ok = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE) & (zz >= 0) & (zz < Z)
    i, j, zz, lab = i[ok], j[ok], zz[ok], lab[ok]
    zz = np.maximum(zz, 1)
    out[i, j, zz] = lab
    return len(lab)


def fill_cuboids(out, seq, coef, pose, f):
    ex, ey, ez, yawp, theta = pose
    cub = seq.cuboids(f)
    if len(cub) == 0:
        return 0
    c, s = math.cos(theta), math.sin(theta)
    count = 0
    for _, row in cub.iterrows():
        label = seq.occ_label(row["label"])
        if label < 0:
            continue
        width = float(row["dimensions.x"])
        length = float(row["dimensions.y"])
        height = float(row["dimensions.z"])
        if not (0.15 < width <= 20 and 0.15 < length <= 50 and 0.15 < height <= 8):
            continue
        bx = float(row["position.x"])
        by = float(row["position.y"])
        bz = float(row["position.z"])
        dx, dy = bx - ex, by - ey
        cx = c * dx + s * dy
        cy = -s * dx + c * dy
        # PandaSet box yaw is around its +y-forward axis; relative to ego.
        a = float(row["yaw"]) - yawp
        ca, sa = math.cos(a), math.sin(a)
        hc = plane_height(coef, bx, by)
        zrel = bz - hc
        z0 = int(math.floor((zrel - height / 2) / RES + 1))
        z1 = int(math.floor((zrel + height / 2) / RES + 1))
        z0 = max(0, z0)
        z1 = min(Z - 1, z1)
        if z1 < z0:
            continue
        half_l, half_w = length / 2, width / 2
        rx = abs(ca) * half_l + abs(sa) * half_w
        ry = abs(sa) * half_l + abs(ca) * half_w
        i0 = max(0, int(math.floor((cx - rx) / RES + 99.5)))
        i1 = min(SIZE - 1, int(math.ceil((cx + rx) / RES + 99.5)))
        j0 = max(0, int(math.floor((cy - ry) / RES + 99.5)))
        j1 = min(SIZE - 1, int(math.ceil((cy + ry) / RES + 99.5)))
        if i0 > i1 or j0 > j1:
            continue
        ii, jj = np.meshgrid(
            np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij"
        )
        u = (ii - 99.5) * RES - cx
        v = (jj - 99.5) * RES - cy
        along = ca * u + sa * v
        lateral = -sa * u + ca * v
        inside = (np.abs(along) <= half_l) & (np.abs(lateral) <= half_w)
        if inside.any():
            ii, jj = ii[inside], jj[inside]
            out[ii, jj, z0 : z1 + 1] = label
            count += int(inside.sum()) * (z1 - z0 + 1)
    return count


def local_box(row, seq, pose):
    ex, ey, ez, yawp, theta = pose
    label = seq.occ_label(row["label"])
    if label < 0 or not DYNAMIC[label]:
        return None
    width = float(row["dimensions.x"])
    length = float(row["dimensions.y"])
    if not (0.15 < width <= 20 and 0.15 < length <= 50):
        return None
    dx = float(row["position.x"]) - ex
    dy = float(row["position.y"]) - ey
    c, s = math.cos(theta), math.sin(theta)
    x = c * dx + s * dy
    y = -s * dx + c * dy
    a = wrap(float(row["yaw"]) - yawp)
    return x, y, a, width, length, label


def build_scene(root, name, out=OUT, original=0):
    seq = Sequence(root)
    frame_indices = [STEP * k for k in range(FRAMES)]
    coef = fit_ground_plane(seq, frame_indices)

    poses = [seq.pose(f) for f in frame_indices]
    x0, y0, z0, yawp0, theta0 = poses[0]
    c0, s0 = math.cos(theta0), math.sin(theta0)
    route, yaws, zs = [], [], []
    for x, y, z, yawp, theta in poses:
        dx, dy = x - x0, y - y0
        route.append(
            [
                rounded(c0 * dx + s0 * dy, 3),
                rounded(-s0 * dx + c0 * dy, 3),
            ]
        )
        yaws.append(rounded(wrap(theta - theta0), 6))
        zs.append(rounded(z - z0, 4))
    # Estimate local road normal along trajectory from dz/ds tangent
    rxy_arr = np.asarray(route, dtype=np.float64)
    zs_arr = np.asarray(zs, dtype=np.float64)
    ups = np.zeros((len(route), 3), dtype=np.float64)
    ups[:, 2] = 1.0
    for idx_k in range(len(route)):
        i0, i1 = max(0, idx_k - 1), min(len(route) - 1, idx_k + 1)
        dxy = rxy_arr[i1] - rxy_arr[i0]
        ds2 = float(dxy[0] ** 2 + dxy[1] ** 2)
        if ds2 > 1e-4:
            dz = float(zs_arr[i1] - zs_arr[i0])
            ups[idx_k, 0] = -dz * dxy[0] / ds2
            ups[idx_k, 1] = -dz * dxy[1] / ds2
    from worldocc.simulator.clip_map import build_truez_header_fields
    truez = build_truez_header_fields(route, zs, ups)

    frames = []
    tracks = []
    for k, f in enumerate(frame_indices):
        pose = poses[k]
        out_grid = np.full((SIZE, SIZE, Z), FREE, dtype=np.uint8)
        # Static returns from the 10 Hz neighbourhood, dynamic only at the
        # sampled instant, then cuboid volumes for dense object surfaces.
        for j in range(max(0, f - NEIGHBOURHOOD), min(80, f + NEIGHBOURHOOD + 1)):
            stamp_points(out_grid, seq, coef, pose, j, dynamic=False)
        stamp_points(out_grid, seq, coef, pose, f, dynamic=True)
        fill_cuboids(out_grid, seq, coef, pose, f)
        frames.append(out_grid)
        boxes = {}
        for _, row in seq.cuboids(f).iterrows():
            box = local_box(row, seq, pose)
            if box is None:
                continue
            token = str(row["uuid"])
            x, y, a, w, length, label = box
            boxes[token] = (x, y, a, w, length, label)
        tracks.append(boxes)

    frames = np.stack(frames, axis=0)
    transforms = []
    for (rx, ry), yaw in zip(route, yaws):
        c, s = math.cos(yaw), math.sin(yaw)
        m = np.eye(4)
        m[:2, :2] = [[c, s], [-s, c]]
        m[:2, 3] = -m[:2, :2] @ np.array([rx, ry])
        transforms.append(m)
    scene = SimpleNamespace(
        name=name,
        hz=2,
        frames=transforms,
        tracks=tracks,
        windows={},
        route=route,
    )
    meta = dict(
        speed=round(2 * float(np.linalg.norm(np.array(route[1]) - route[0])), 3),
        route=route,
        yaw=yaws,
        **truez,
        windows=[],
        traffic=[],
    )

    def project_point(scene_arg, k, point):
        m = scene_arg.frames[k]
        return m[:2, :2].T @ (np.asarray(point) - m[:2, 3])

    # Pick up to two nearby moving vehicle encounters with a complete 3 s track.
    selected = set()
    for k in (0, 6):
        options = []
        if k + 6 >= len(tracks):
            continue
        for token, (x, y, a, w, length, label) in tracks[k].items():
            if token in selected or label not in VEHICLES:
                continue
            if not all(token in tracks[j] for j in range(k, k + 7)):
                continue
            p = np.array(
                [project_point(scene, j, tracks[j][token][:2]) for j in range(k, k + 7)]
            )
            speed = np.linalg.norm(np.diff(p, axis=0), axis=1) * 2
            if speed.max() > 18 or np.linalg.norm(p[-1] - p[0]) < 1.5:
                continue
            world_path = [
                (
                    j,
                    float(p[j - k][0]),
                    float(p[j - k][1]),
                    float(tracks[j][token][2] + yaws[j]),
                    True,
                )
                for j in range(k, k + 7)
            ]
            if stationary(world_path):
                continue
            distance = math.hypot(x, y)
            if distance < 6 or distance > 34 or x < -2:
                continue
            score = (
                abs(distance - 14)
                + max(0, -x) * 2
                + 15 * (speed.mean() < 0.5)
                + max(0, speed.max() - 12)
            )
            options.append((score, token, p, a, w, length, label))
        if not options:
            continue
        _, token, p, a, w, length, label = min(options, key=lambda row: row[0])
        selected.add(token)
        index = len(meta["windows"])
        scene.windows[k] = (token, None)
        meta["windows"].append(
            dict(
                start=k,
                track=index,
                path=[
                    [rounded(v, 4) for v in point] for point in p.tolist()
                ],
                yaw=rounded(float(a + yaws[k]), 6),
                size=[float(w), float(length)],
                label=int(label),
                patches=[],
            )
        )

    parked, moved = separate(scene, meta, frames, project_point)
    stats = pack(name, out, meta, frames, parked, moved, original)
    return stats


def build_front(root, name, out=OUT):
    root = Path(root)
    from PIL import Image
    sheet = Image.new("RGB", (5 * 256, math.ceil(FRAMES / 5) * 144))
    for k in range(FRAMES):
        f = STEP * k
        with Image.open(root / "camera" / "front_camera" / f"{f:02d}.jpg") as im:
            im = im.convert("RGB")
            # Center-crop to 16:9 before downscaling.
            w, h = im.size
            target = 16 / 9
            if w / h > target:
                nw = int(h * target)
                im = im.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
            elif w / h < target:
                nh = int(w / target)
                im = im.crop((0, (h - nh) // 2, w, (h + nh) // 2))
            im = im.resize((256, 144), Image.Resampling.LANCZOS)
            sheet.paste(im, ((k % 5) * 256, (k // 5) * 144))
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    dest = out / (name + ".front.webp")
    sheet.save(dest, quality=68, method=5)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--source", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--front", action="store_true")
    args = parser.parse_args()
    for name in args.scenes or SCENES:
        seq = SCENES.get(name, name.split("-")[-1])
        if not name.replace("-", "").isalnum():
            parser.error("Invalid scene name")
        root = args.source / seq
        stats = build_scene(root, name, args.out, original=0)
        if args.front:
            front = build_front(root, name, args.out)
            stats["front_webp"] = str(front)
            stats["front_bytes"] = front.stat().st_size
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
