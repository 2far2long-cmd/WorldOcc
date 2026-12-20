from ..builder import PIPELINES
import numpy as np


NUSC_TO_OCC3D = {
    'car': 4, 'truck': 10, 'trailer': 9, 'bus': 3,
    'construction_vehicle': 5, 'bicycle': 2, 'motorcycle': 6,
    'pedestrian': 7, 'traffic_cone': 8, 'barrier': 1,
}


@PIPELINES.register_module()
class MovingObjectFilter(object):
    def __init__(self, dynamic_class_ids, dis_thres=1.0):
        self.dis_thres = dis_thres
        self.future_frames = 6
        self.dynamic_class_ids = dynamic_class_ids

    def _map_class_names(self, names):
        # TODO: Use vectorized
        labels = []
        for name in names:
            labels.append(NUSC_TO_OCC3D.get(name, 0))
        return np.array(labels, dtype=np.int64)

    def __call__(self, results):
        gt_bboxes_3d = results['gt_bboxes_3d']
        gt_attr_labels = results['gt_attr_labels']
        gt_names_3d = results['gt_names_3d']

        # Class filter: keep only dynamic classes
        all_class_labels = self._map_class_names(gt_names_3d)
        class_mask = np.array([c in self.dynamic_class_ids for c in all_class_labels], dtype=bool)

        # Movement filter: drop (near-)static actors.  Uses the LiDAR-frame
        # per-step deltas (cols 0-11 of gt_attr_labels), which live in a
        # single consistent frame — unlike ego-frame trajectories that
        # rotate per frame, so frame-to-frame subtraction there is invalid.
        # An actor is static if its cumulative displacement from frame 0
        # over the valid future steps is below ``dis_thres``.
        attr = gt_attr_labels
        deltas_lidar = attr[:, :12].reshape(-1, 6, 2).astype(np.float32)
        fut_masks = attr[:, 12:18].astype(bool)
        deltas_lidar[~fut_masks] = 0.0
        cum_disp = np.cumsum(deltas_lidar, axis=1)          # [N, 6, 2]
        total_disp = np.linalg.norm(cum_disp[:, -1], axis=-1)  # [N]
        moving_mask = total_disp >= self.dis_thres

        keep = class_mask & moving_mask
        results['gt_bboxes_3d'] = gt_bboxes_3d[keep]
        results['gt_names_3d'] = gt_names_3d[keep]
        results['gt_attr_labels'] = gt_attr_labels[keep]
        results['gt_labels_3d'] = all_class_labels[keep]

        return results
