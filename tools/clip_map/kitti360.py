"""Package SSCBench-KITTI-360 occupancy grids as WorldOcc occupancy scenes.

SSCBench-KITTI-360 provides 256 x 256 x 32 voxel semantic grids at 0.2 m,
sampled every five raw 10 Hz frames (2 Hz).  The grid is in the KITTI-360
velodyne frame: x forward from 0 to 51.2 m, y left from -25.6 to 25.6 m and
z up from -2 to 4.4 m.  Each frame is resampled to the Drive 200 x 200 x 12
grid at 0.4 m, with the road surface placed on layer 1 and clip-local poses
derived from the official KITTI-360 cam0 poses and velodyne calibration.

SSCBench-KITTI-360 supplies semantic occupancy only, without instance tracks
or cuboids.  Moving vehicles, pedestrians and cyclists therefore remain in
the per-frame traffic layer.  Free Drive, Challenge and Replay work; there
are no tracked actors or scripted interventions, as in the CarlaSC clips.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


from .build import DYNAMIC, FREE, RES, Z, pack

CACHE = Path.home() / ".cache" / "worldocc-drive" / "kitti360"
OUT = Path.home() / ".cache" / "worldocc-drive" / "clip-maps"

SIZE = 200
SOURCE_SIZE = 256
SOURCE_Z = 32
FRAMES = 40
STEP = 5  # native 10 Hz -> 2 Hz
GROUND_Z = -1.5  # road surface in the velodyne-centred SSCBench grid

SCENES = {
    "kitti-0000": "kitti-0000",
    "kitti-0004": "kitti-0004",
    "kitti-0005": "kitti-0005",
}

# SSCBench-KITTI-360 / SemanticKITTI raw label -> shared WorldOcc semantic slot.
RAW_TO_OCC = np.full(300, -1, dtype=np.int16)
RAW_TO_OCC[10] = 4   # car
RAW_TO_OCC[11] = 2   # bicycle
RAW_TO_OCC[13] = 3   # bus
RAW_TO_OCC[15] = 6   # motorcycle
RAW_TO_OCC[16] = 9   # on-rails / trailer slot
RAW_TO_OCC[18] = 10  # truck
RAW_TO_OCC[20] = 10  # other-vehicle
RAW_TO_OCC[30] = 7   # person
RAW_TO_OCC[31] = 2   # bicyclist
RAW_TO_OCC[32] = 6   # motorcyclist
RAW_TO_OCC[40] = 11  # road
RAW_TO_OCC[44] = 12  # parking -> other flat
RAW_TO_OCC[48] = 13  # sidewalk
RAW_TO_OCC[49] = 14  # other-ground -> terrain
RAW_TO_OCC[50] = 15  # building
RAW_TO_OCC[51] = 1   # fence -> barrier
RAW_TO_OCC[52] = 0   # other-structure -> other static
RAW_TO_OCC[60] = 11  # lane-marking -> road
RAW_TO_OCC[70] = 16  # vegetation
RAW_TO_OCC[71] = 16  # trunk -> vegetation
RAW_TO_OCC[72] = 14  # terrain
RAW_TO_OCC[80] = 15  # pole -> manmade
RAW_TO_OCC[81] = 15  # traffic-sign -> manmade
RAW_TO_OCC[99] = 0   # other-object
RAW_TO_OCC[252] = 4   # moving-car
RAW_TO_OCC[253] = 2   # moving-bicyclist
RAW_TO_OCC[254] = 7   # moving-person
RAW_TO_OCC[255] = 6   # moving-motorcyclist
RAW_TO_OCC[256] = 9   # moving-on-rails
RAW_TO_OCC[257] = 3   # moving-bus
RAW_TO_OCC[258] = 10  # moving-truck
RAW_TO_OCC[259] = 10  # moving-other-vehicle

GROUND_CLASSES = (11, 12, 13, 14)
PRIORITY = np.zeros(18, dtype=np.int8)
PRIORITY[[11, 12, 13, 14]] = 0
PRIORITY[16] = 1
PRIORITY[[0, 1, 8, 15]] = 2
PRIORITY[[2, 3, 4, 5, 6, 7, 9, 10]] = 3


def rounded(x, digits):
    value = round(float(x), digits)
    return 0.0 if value == 0 else value


def parse_perspective(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            out[key.strip()] = np.asarray([float(x) for x in value.split()])
        except ValueError:
            continue
    return out


def velo_to_cam_rect(calibration):
    persp = parse_perspective(calibration / "perspective.txt")
    R_rect = persp["R_rect_00"].reshape(3, 3)
    Tr = np.loadtxt(calibration / "calib_cam_to_velo.txt").reshape(3, 4)
    cam_to_velo = np.eye(4)
    cam_to_velo[:3, :4] = Tr
    velo_to_cam = np.linalg.inv(cam_to_velo)
    rect = np.eye(4)
    rect[:3, :] = R_rect @ velo_to_cam[:3, :]
    return rect


def load_manifest(root):
    recs = json.loads((root / "poses.json").read_text())
    if len(recs) != FRAMES:
        raise ValueError(f"Expected {FRAMES} poses, got {len(recs)}")
    return recs


def route_from_poses(root, calibration=None, with_elevation=False):
    recs = load_manifest(root)
    calibration = calibration or (CACHE / "calibration")
    rect = velo_to_cam_rect(calibration)
    transforms = []
    for rec in recs:
        cam = np.asarray(rec["cam0_to_world"], dtype=np.float64)
        transforms.append(cam @ rect)
    ref = np.linalg.inv(transforms[0])
    route, yaws, zs, pitches, rolls = [], [], [], [], []
    for T in transforms:
        rel = ref @ T
        route.append([rounded(rel[0, 3], 3), rounded(rel[1, 3], 3)])
        yaws.append(rounded(math.atan2(rel[1, 0], rel[0, 0]), 6))
        zs.append(rounded(rel[2, 3], 4))
        pitches.append(rounded(math.asin(max(-1.0, min(1.0, -rel[2, 0]))), 5))
        rolls.append(rounded(math.atan2(rel[2, 1], rel[2, 2]), 5))
    if not with_elevation:
        return route, yaws
    pts = np.column_stack([np.asarray(route), np.asarray(zs)])
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    plane, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    rms = float(np.sqrt(np.mean((pts[:, 2] - A @ plane) ** 2)))
    return route, yaws, zs, pitches, rolls, [rounded(v, 6) for v in plane], rounded(rms, 6)


def convert_label(path):
    """Read one SSCBench voxel grid and resample to Drive 200x200x12."""
    raw = np.fromfile(path, dtype=np.uint16).reshape(
        SOURCE_SIZE, SOURCE_SIZE, SOURCE_Z
    )
    ix, iy, iz = np.nonzero(raw)
    labels = raw[ix, iy, iz]
    if labels.size == 0:
        return np.full((SIZE, SIZE, Z), FREE, dtype=np.uint8)
    occ = RAW_TO_OCC[np.clip(labels, 0, len(RAW_TO_OCC) - 1)]
    keep = occ >= 0
    if not keep.any():
        return np.full((SIZE, SIZE, Z), FREE, dtype=np.uint8)
    ix, iy, iz = ix[keep], iy[keep], iz[keep]
    occ = occ[keep].astype(np.uint8)
    x = (ix + 0.5) * 0.2
    y = -25.6 + (iy + 0.5) * 0.2
    z = -2.0 + (iz + 0.5) * 0.2
    i = np.floor(x / RES + 100).astype(np.int32)
    j = np.floor(y / RES + 100).astype(np.int32)
    k = np.floor((z - GROUND_Z) / RES + 1).astype(np.int32)
    ok = (
        (i >= 0)
        & (i < SIZE)
        & (j >= 0)
        & (j < SIZE)
        & (k >= 0)
        & (k < Z)
    )
    i, j, k, occ = i[ok], j[ok], k[ok], occ[ok]
    k = np.maximum(k, 1)
    out = np.full((SIZE, SIZE, Z), FREE, dtype=np.uint8)
    priority = PRIORITY[occ]
    order = np.argsort(priority, kind="stable")
    out[i[order], j[order], k[order]] = occ[order]
    return out


def build_scene(root, name, out=OUT, original=0):
    root = Path(root)
    route, yaws, zs, pitches, rolls, plane, rms = route_from_poses(
        root, root.parent / "calibration", with_elevation=True
    )
    recs = load_manifest(root)
    frames = np.stack(
        [convert_label(root / "voxels" / f"{rec['local']:06d}.label") for rec in recs],
        axis=0,
    )
    meta = dict(
        speed=rounded(2 * float(np.linalg.norm(np.array(route[1]) - route[0])), 3),
        route=route,
        yaw=yaws,
        z=zs,
        pitch=pitches,
        roll=rolls,
        road_plane=plane,
        road_plane_rms=rms,
        windows=[],
        parked=[],
        actors=[],
        actorStep=10,
    )
    parked = np.zeros(frames.shape, dtype=bool)
    moved = np.zeros(frames.shape, dtype=bool)
    stats = pack(name, out, meta, frames, parked, moved, original)
    return stats


def build_front(root, name, out=OUT):
    root = Path(root)
    recs = load_manifest(root)
    from PIL import Image
    sheet = Image.new("RGB", (5 * 256, math.ceil(FRAMES / 5) * 144))
    for k, rec in enumerate(recs):
        path = root / "image_00" / f"{rec['local']:06d}.png"
        with Image.open(path) as im:
            im = im.convert("RGB")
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
        if not name.replace("-", "").isalnum():
            parser.error("Invalid scene name")
        root = args.source / SCENES.get(name, name)
        stats = build_scene(root, name, args.out, original=0)
        if args.front:
            front = build_front(root, name, args.out)
            stats["front_webp"] = str(front)
            stats["front_bytes"] = front.stat().st_size
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
