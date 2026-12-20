import numpy as np
from ..builder import PIPELINES


NUSC_TO_OCC3D = {
    'car': 4, 'truck': 10, 'trailer': 9, 'bus': 3,
    'construction_vehicle': 5, 'bicycle': 2, 'motorcycle': 6,
    'pedestrian': 7, 'traffic_cone': 8, 'barrier': 1,
}
DYNAMIC_IDS = {2, 3, 4, 5, 6, 7, 9, 10}


@PIPELINES.register_module()
class ExtractActorBBoxes(object):
    """Extract dynamic actor bboxes from GT annotations for
    II_EraseInpaint's BBoxEncoder.

    Reads from `results`:
        - ``gt_bboxes_3d`` (LiDARInstance3DBoxes): [N, 9] boxes in LiDAR frame.
        - ``gt_labels_3d`` (np.ndarray): [N] OCC3D class IDs.
        - ``ego_from_sensor`` (np.ndarray): [4, 4] LiDAR → ego transform.

    Writes to `results`:
        - ``actor_bboxes`` (list): per-sample list of
          ``(cx, cy, yaw, w, l, cls_id, h)`` tuples in ego frame.
    """

    def __call__(self, results):
        gt_boxes_3d = results['gt_bboxes_3d']
        gt_labels_3d = results['gt_labels_3d']
        lidar_to_ego = np.array(results['ego_from_sensor'], dtype=np.float32)

        R = lidar_to_ego[:2, :2]
        t = lidar_to_ego[:2, 3]

        centers = gt_boxes_3d.center.numpy()
        dims = gt_boxes_3d.dims.numpy()
        yaws = gt_boxes_3d.yaw.numpy()

        bboxes = []
        for i in range(len(gt_labels_3d)):
            cls_id = int(gt_labels_3d[i])
            if cls_id in DYNAMIC_IDS:
                pos_ego = R @ centers[i, :2] + t
                bboxes.append((
                    float(pos_ego[0]),
                    float(pos_ego[1]),
                    float(yaws[i]),
                    float(dims[i, 0]),
                    float(dims[i, 1]),
                    cls_id,
                    float(dims[i, 2]),
                ))

        results['actor_bboxes'] = bboxes
        return results
