"""Write the minimal annotation index directly from nuScenes and Occ3D."""
import argparse
import pickle
from pathlib import Path

import numpy as np


def index(root, gts, split, max_scenes):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import create_splits_scenes
    from pyquaternion import Quaternion

    version = "v1.0-mini" if split.startswith("mini") else "v1.0-trainval"
    db = NuScenes(version=version, dataroot=str(root), verbose=False)
    scenes = {s['name']: s for s in db.scene}
    names = sorted(create_splits_scenes()[split])
    for name in names[:max_scenes]:
        scene = scenes[name]
        token = scene['first_sample_token']
        while token:
            s = db.get("sample", token)
            lidar = db.get("sample_data", s["data"]["LIDAR_TOP"])
            eg = db.get("ego_pose", lidar["ego_pose_token"])
            cs = db.get("calibrated_sensor", lidar["calibrated_sensor_token"])
            ext = transform_matrix(cs["translation"], Quaternion(cs["rotation"]))
            occ = gts / name / token
            if not (occ / "labels.npz").is_file():
                raise FileNotFoundError(occ / "labels.npz")
            ids, boxes, labels = [], [], []
            for ann_token in s["anns"]:
                ann = db.get("sample_annotation", ann_token)
                b = db.get_box(ann_token)
                for tf in (eg, cs):
                    b.translate(-np.array(tf['translation']))
                    b.rotate(Quaternion(tf['rotation']).inverse)
                ids.append(ann["instance_token"])
                boxes.append([*b.center, *b.wlh[[1, 0, 2]], b.orientation.yaw_pitch_roll[0]])
                labels.append(category_to_detection_name(b.name) or b.name)
            yield dict(scene_token=scene["token"], timestamp=s["timestamp"], token=token,
                       occ_path=str(occ), ego2global_rotation=eg["rotation"],
                       ego2global_translation=eg["translation"], ego_from_sensor=ext,
                       gt_boxes=boxes, gt_names=labels, instance_tokens=ids)
            token = s["next"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--gts", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val", "mini_train", "mini_val"], default="val")
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = list(index(args.root, args.gts.resolve(), args.split, args.max_scenes))
    if not records:
        parser.error("Empty index")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        pickle.dump(dict(infos=records, split=args.split), f)
    print("Wrote", len(records), "samples to", args.out)


if __name__ == "__main__":
    main()
