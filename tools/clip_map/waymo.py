"""Convert Occ3D-Waymo validation scenes and matching KITTI-style box infos."""
import json
import pickle
import numpy as np
from scipy.optimize import linear_sum_assignment

LABEL = np.array(
    [0, 4, 7, 15, 2, 15, 15, 8, 2, 6, 15, 16, 16, 11, 13, 12, 14, -1, -1, -1, -1, -1, -1, 17]
)
NAMES = {
    "Car": "car",
    "Truck": "truck",
    "Bus": "bus",
    "Vehicle": "car",
    "Pedestrian": "pedestrian",
    "Cyclist": "bicycle",
}


def annotations(rows, poses):
    # Waymo validation metadata lacks instance ids. Associate adjacent 10 Hz
    # boxes in global coordinates with a conservative distance gate.
    result = []
    last = None
    uid = 0
    for row, pose in zip(rows, poses):
        ann = row["annos"]
        cal = row["calib"]
        tf = np.linalg.inv(cal["Tr_velo_to_cam"]) @ np.linalg.inv(cal["R0_rect"])
        keep = np.array([name in NAMES for name in ann["name"]], bool)
        names = [NAMES[k] for k in np.asarray(ann["name"])[keep]]
        centers = np.asarray(ann["location"])[keep] @ tf[:3, :3].T + tf[:3, 3]
        yaw = np.asarray(ann["rotation_y"])[keep]
        forward = np.stack([np.cos(yaw), yaw * 0, -np.sin(yaw)], 1) @ tf[:3, :3].T
        # The downloaded info stores l,h,w. Re-encode to the local demo's
        # nuScenes adapter input convention (l,w,h,heading + pi/2).
        dims = np.asarray(ann["dimensions"])[keep][:, [0, 2, 1]]
        boxes = np.column_stack([centers, dims, np.arctan2(forward[:, 1], forward[:, 0]) + np.pi / 2])
        xy = (centers @ pose[:3, :3].T + pose[:3, 3])[:, :2]
        ids = [None] * len(xy)
        if last is not None:
            prev, classes, tokens = last
            cost = np.linalg.norm(xy[:, None] - prev[None], axis=2)
            if cost.size:
                cost[np.asarray(names)[:, None] != np.asarray(classes)[None, :]] = 100
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 3.5:
                        ids[i] = tokens[j]
        for i in range(len(ids)):
            if ids[i] is None:
                uid += 1
                ids[i] = str(uid)
        last = xy, names, ids
        result.append(
            dict(
                gt_boxes=boxes.tolist(),
                gt_names=names,
                instance_tokens=ids,
                ego_from_sensor=np.eye(4).tolist(),
            )
        )
    return result


def export(root, scene, info_path, dest):
    with open(info_path, "rb") as f:
        infos = {r["image"]["image_idx"] % 1000000: r for r in pickle.load(f)}
    source = root / "validation" / f"{scene:03d}"
    files = sorted(source.glob("*_04.npz"))
    if len(files) < 6:
        raise ValueError("Expected at least six 10 Hz observations")
    poses, grids, rows = [], [], []
    for k in range((len(files)-1)//5*5+1):
        with np.load(source / f"{k:03d}_04.npz") as d:
            poses.append(d["ego2global"])
            raw = d["voxel_label"].astype(int)
            if raw.min() < 0 or raw.max() >= len(LABEL) or LABEL[raw].min() < 0:
                raise ValueError("Unsupported Waymo label")
            grids.append(LABEL[raw].astype(np.uint8))
        rows.append(infos[scene*1000+k])
    poses = np.stack(poses)
    np.savez_compressed(dest, scene=f"waymo-{scene:03d}", ref=np.stack(grids),
                        hz=10, rt=np.linalg.inv(poses[1:]) @ poses[:-1],
                        annotations=json.dumps(annotations(rows, poses)))
