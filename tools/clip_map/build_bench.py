"""Reconstruct 16-layer occupancy scenes for the nuScenes validation split.

The browser demo scenes keep their 12-layer assets; the Python Bench scenes use
the same v3 ``.wmap`` format with the full Occ3D depth of 16 and the same
static occupancy and actor timeline conventions.  Run on a machine with the licensed
nuScenes Occ3D validation directory, e.g.:

    python -m tools.clip_map.build_bench --out /path/maps --workers 8
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import math
from types import SimpleNamespace
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from worldocc.simulator.scene_sampling import _boxes
from tools.clip_map.build import pack
from tools.clip_map.parking import separate


def _pose(info):
    p = np.eye(4)
    p[:3, :3] = Rotation.from_quat(
        np.roll(info["ego2global_rotation"], -1)).as_matrix()
    p[:3, 3] = info["ego2global_translation"]
    return p


def _serialize(value):
    return value.decode() if isinstance(value, bytes) else np.asarray(value).tolist()


def _scene_infos(infos, scene_token):
    return sorted([f for f in infos if f.get("scene_token") == scene_token],
                  key=lambda row: row["timestamp"])


def _scene_name(frames):
    for part in Path(frames[0]["occ_path"]).parts:
        if part.startswith("scene-") and part[6:].isdigit():
            return part
    raise ValueError("Cannot resolve scene name from occ_path")


def _write_archive(frames, path: Path):
    poses = np.stack([_pose(f) for f in frames])
    grids = []
    for info in frames:
        with np.load(Path(info["occ_path"]) / "labels.npz") as data:
            grids.append(data["semantics"])
    boxes = [
        {k: f[k] for k in ("ego_from_sensor", "gt_boxes", "gt_names",
                           "instance_tokens")}
        for f in frames
    ]
    rt = np.linalg.inv(poses[1:]) @ poses[:-1]
    payload = io.BytesIO()
    np.savez_compressed(
        payload,
        scene=_scene_name(frames),
        ref=np.stack(grids),
        rt=rt,
        annotations=json.dumps(boxes, default=_serialize),
    )
    path.write_bytes(payload.getvalue())


def world_point(scene, k, point):
    frame = scene.frames[k]
    return frame[:2, :2].T @ (np.asarray(point) - frame[:2, 3])


def angle(frame):
    return math.atan2(frame[1, 0], frame[0, 0])


def _read_scene(path):
    # Follow the Drive scene transform convention without importing the web server.
    with np.load(path, allow_pickle=False) as data:
        grids, steps = data["ref"], data["rt"]
        infos = json.loads(str(data["annotations"]))
        name = str(data["scene"])
        hz = int(data["hz"]) if "hz" in data else 2
    if (len(grids) < 2 or len(steps) != len(grids) - 1 or len(infos) != len(grids)
            or grids.shape[1:] != (200, 200, 16)):
        raise ValueError("Expected aligned 2 Hz occupancy, transforms and annotations")
    if hz not in (2, 10) or (len(grids)-1) % (hz // 2):
        raise ValueError("Expected 2 or 10 Hz data ending on a 2 Hz keyframe")
    if name != path.stem or not name.startswith(("scene-", "waymo-")) or not name[6:].isdigit():
        raise ValueError("Invalid scene identifier")
    if grids.min() < 0 or grids.max() > 17:
        raise ValueError("Unknown occupancy label")
    native = [np.eye(4)]
    stride = hz // 2
    if stride > 1:
        for step in steps:
            native.append(step @ native[-1])
        anchors = np.stack(native[::stride])
        steps = anchors[1:] @ np.linalg.inv(anchors[:-1])
        grids = grids[::stride]
    frames = [np.eye(4)]
    se3_frames = [np.eye(4)]
    for step in steps:
        se3_frames.append(step @ se3_frames[-1])
        yaw = angle(step)
        c, s = math.cos(yaw), math.sin(yaw)
        rt = np.eye(4)
        rt[:2, :2] = [[c, -s], [s, c]]
        rt[:2, 3] = step[:2, 3]
        frames.append(rt @ frames[-1])
    se3_w0 = np.stack([np.linalg.inv(m) for m in se3_frames])
    pts_w0 = se3_w0[:, :3, 3]
    eul = Rotation.from_matrix(se3_w0[:, :3, :3]).as_euler("xyz", degrees=False)
    A = np.column_stack([pts_w0[:, 0], pts_w0[:, 1], np.ones(len(pts_w0))])
    plane, *_ = np.linalg.lstsq(A, pts_w0[:, 2], rcond=None)
    plane_rms = float(np.sqrt(np.mean((pts_w0[:, 2] - A @ plane) ** 2)))
    return SimpleNamespace(name=name, grids=grids, frames=frames, native_frames=native, hz=hz, windows={},
                           speed=float(np.linalg.norm(steps[0, :2, 3]) * 2),
                           route=[np.linalg.inv(m)[:2, 3].tolist() for m in frames],
                           z=pts_w0[:, 2].tolist(),
                           roll=eul[:, 0].tolist(),
                           pitch=eul[:, 1].tolist(),
                           road_plane=plane.tolist(),
                           road_plane_rms=plane_rms,
                           tracks=[dict(_boxes(info)) for info in infos[::stride]]), infos


def build_scene(args):
    scene_path, out, depth = args
    scene_path = Path(scene_path)
    out = Path(out)
    start = time.time()
    scene, infos = _read_scene(scene_path)
    frames = np.ascontiguousarray(scene.grids[..., :depth], dtype=np.uint8)
    meta = dict(
        version=1,
        speed=round(float(scene.speed), 3),
        route=np.round(scene.route, 3).tolist(),
        yaw=[round(float(-angle(m)), 5) for m in scene.frames],
        z=np.round(scene.z, 4).tolist(),
        pitch=np.round(scene.pitch, 5).tolist(),
        roll=np.round(scene.roll, 5).tolist(),
        road_plane=[round(float(v), 6) for v in scene.road_plane],
        road_plane_rms=round(float(scene.road_plane_rms), 6),
        windows=[],
        traffic=[],
    )
    parked, moved = separate(scene, meta, frames, world_point,
                             actors=True, infos=infos)
    stats = pack(scene.name, out, meta, frames, parked, moved,
                 original=scene_path.stat().st_size)
    stats["seconds"] = round(time.time() - start, 2)
    return stats


def _input_paths(infos_path: Path, archive_dir: Path | None,
                 max_scenes: int | None, rebuild=False):
    with open(infos_path, "rb") as f:
        infos = pickle.load(f)["infos"]
    by_scene = {}
    for info in infos:
        parts = Path(info["occ_path"]).parts
        name = next((p for p in parts if p.startswith("scene-") and p[6:].isdigit()), None)
        if name:
            by_scene.setdefault(name, []).append(info)
    names = sorted(by_scene)
    if max_scenes:
        names = names[:max_scenes]
    paths = []
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        frames = sorted(by_scene[name], key=lambda row: row["timestamp"])
        if archive_dir is not None:
            p = archive_dir / f"{name}.npz"
            if rebuild or not p.exists() or p.stat().st_size == 0:
                _write_archive(frames, p)
            paths.append(str(p))
        else:
            # Temporary in-process write is handled inside workers by passing
            # source paths; callers should provide --archive-dir for reuse.
            raise ValueError("--archive-dir is required for parallel builds")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infos", default="data/nuscenes/world-nuscenes_infos_val.pkl")
    ap.add_argument("--archive-dir", default=str(Path.home() / ".cache/worldocc-bench/archives"))
    ap.add_argument("--out", default=str(Path.home() / ".cache/worldocc-bench/maps"))
    ap.add_argument("--depth", type=int, choices=[12, 16], default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--rebuild-archives", action="store_true")
    args = ap.parse_args()
    infos_path = Path(args.infos)
    archive_dir = Path(args.archive_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = _input_paths(infos_path, archive_dir,
                         args.max_scenes or None, args.rebuild_archives)
    print(f"building {len(paths)} scenes -> {out}", flush=True)
    jobs = [(p, str(out), args.depth) for p in paths]
    done = 0
    if args.workers <= 1:
        for job in jobs:
            stats = build_scene(job)
            done += 1
            print(f"[{done}/{len(jobs)}] {stats['scene']} "
                  f"shape={stats['map_shape']} actors={stats['actors']} "
                  f"packed={stats['packed']} {stats['seconds']}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_scene, job): job for job in jobs}
            for fut in as_completed(futs):
                stats = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {stats['scene']} "
                      f"shape={stats['map_shape']} actors={stats['actors']} "
                      f"packed={stats['packed']} {stats['seconds']}s",
                      flush=True)


if __name__ == "__main__":
    main()
