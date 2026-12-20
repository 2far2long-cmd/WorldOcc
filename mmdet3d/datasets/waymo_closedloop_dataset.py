# Copyright (c) OpenMMLab. All rights reserved.
"""Waymo dataset adapter for the occ3d closed-loop simulator (ego warp only).

This subclass of :class:`WaymoWorldDataset` emits the *same* batch/meta contract
that :class:`NuScenesWorldDataset` emits for the closed-loop occupancy
simulator, but from the Occ3D-Waymo release:

* occupancy ``{split}/{seq:03d}/{frame:03d}_04.npz`` (key ``voxel_label``);
* ego pose ``pose`` (4x4 ego->global), identical to
  ``cam_infos_vali.pkl[scene][frame][0]['ego2global']``;
* KITTI-style camera-frame boxes in ``annos`` (Car / Pedestrian / Cyclist),
  converted here to the vehicle/ego frame.

Actor erase-print is intentionally **not** supported: the release has no
tracking ids, so no ``instance_tokens`` / ``actor_*`` arrays are produced.  The
pipeline therefore uses only ``LoadStreamOcc3D`` (no ``LoadActorInfo``), and the
simulator is the ego-only Warp-Recenter path.
"""
import copy
import math

import numpy as np
import torch
import pyquaternion

from .builder import DATASETS
from .waymo_world_dataset import WaymoWorldDataset
from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes, Box3DMode

# KITTI/Waymo detection names -> occ3d ids (only the names in Occ3D-Waymo val).
WAYMO_NAME_TO_OCC3D = {
    'Car': 4, 'Vehicle': 4, 'Van': 4,
    'Truck': 10, 'Trailer': 9, 'Bus': 3,
    'Pedestrian': 7, 'Person': 7,
    'Cyclist': 2, 'Bicycle': 2, 'Motorcycle': 6,
}

# GT future-trajectory horizon used for ``gt_ego_fut_trajs`` (3 s @ 2 Hz).
_GT_FUT_HORIZON = 6


@DATASETS.register_module()
class WaymoClosedLoopDataset(WaymoWorldDataset):
    """Waymo adapter emitting the NuScenesWorldDataset simulator contract."""

    def __init__(self, path_replace=None, **kwargs):
        self.path_replace = path_replace
        super().__init__(**kwargs)

    # ── helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _rt(src_info, dst_info):
        """Transform src ego frame -> dst ego frame (``inv(P_dst) @ P_src``)."""
        p_src = np.asarray(src_info['ego2global'], dtype=np.float64)
        p_dst = np.asarray(dst_info['ego2global'], dtype=np.float64)
        return np.linalg.inv(p_dst) @ p_src

    @staticmethod
    def _boxes_ego_frame(info):
        """KITTI camera-frame ``annos`` -> vehicle/ego-frame ``[N,7]`` boxes.

        ``location`` is in the (rectified) camera frame; ``p_ego =
        inv(Tr_velo_to_cam) @ inv(R0_rect) @ p_cam`` lands box centres on the
        ground (z ~= 0), i.e. in the Waymo vehicle frame.  Dimensions follow the
        nuScenes-world convention ``[..., w, l, h, yaw]`` (the order the ST-P3
        metric reads: col 3 = width, col 4 = length).
        """
        annos = info['annos']
        loc = np.asarray(annos['location'], dtype=np.float64)
        dims = np.asarray(annos['dimensions'], dtype=np.float64)  # [h, w, l]
        ry = np.asarray(annos['rotation_y'], dtype=np.float64)
        calib = info['calib']
        tr = np.asarray(calib['Tr_velo_to_cam'], dtype=np.float64)
        r0 = np.asarray(calib['R0_rect'], dtype=np.float64)
        m = np.linalg.inv(tr) @ np.linalg.inv(r0)               # cam -> ego
        if len(loc) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        pc = np.concatenate([loc, np.ones((len(loc), 1))], axis=1)
        p = (m @ pc.T).T[:, :3]
        heading_cam = np.stack(
            [np.sin(ry), np.zeros_like(ry), np.cos(ry)], axis=1)
        heading = (m[:3, :3] @ heading_cam.T).T
        yaw = np.arctan2(heading[:, 1], heading[:, 0])
        boxes = np.stack([p[:, 0], p[:, 1], p[:, 2],
                          dims[:, 1], dims[:, 2], dims[:, 0]], axis=1)
        boxes = np.concatenate([boxes, yaw[:, None]], axis=1)
        return boxes.astype(np.float32)

    # ── annotation enrichment ──────────────────────────────────────────
    def load_annotations(self, ann_file):
        data_infos = super().load_annotations(ann_file)
        for info in data_infos:
            s, f = info['scene_idx'], info['frame_idx']
            info['scene_token'] = 'scene_{:03d}'.format(s)
            info['token'] = '{:03d}_{:03d}'.format(s, f)
            info['lidar_path'] = ''
            info['sweeps'] = []
            info['ego_from_sensor'] = np.eye(4, dtype=np.float32)
            info['gt_boxes'] = self._boxes_ego_frame(info)
            info['gt_names'] = list(info['annos']['name'])
            info['valid_flag'] = np.ones(len(info['gt_boxes']), dtype=bool)
            info['gt_velocity'] = np.zeros((len(info['gt_boxes']), 2),
                                           dtype=np.float32)
        self._add_ego_motion(data_infos)
        return data_infos

    def _add_ego_motion(self, data_infos):
        """Attach per-frame ``gt_ego_fut_trajs`` / ``gt_ego_fut_cmd`` /
        ``gt_ego_lcf_feat`` derived from the consecutive ego poses."""
        n = len(data_infos)
        for i, info in enumerate(data_infos):
            p0 = np.asarray(info['ego2global'], dtype=np.float64)

            def pose_in_ego(j):
                pj = np.asarray(data_infos[j]['ego2global'], dtype=np.float64)
                return np.linalg.inv(p0) @ pj

            # future trajectory: per-step deltas that cumsum to the future
            # position of the recorded ego in the current frame.
            positions = [np.zeros(2, dtype=np.float64)]
            fut_valid = True
            for j in range(1, _GT_FUT_HORIZON + 1):
                k = i + j
                if k < n and data_infos[k]['prev'] == data_infos[k - 1]['frame_idx'] \
                        and data_infos[k]['scene_idx'] == info['scene_idx']:
                    positions.append(pose_in_ego(k)[:2, 3])
                else:
                    fut_valid = False
                    positions.append(positions[-1])
            positions = np.asarray(positions)
            trajs = positions[1:] - positions[:-1]
            info['gt_ego_fut_trajs'] = trajs.astype(np.float32)
            info['fut_valid_flag'] = bool(fut_valid)

            # route command one-hot [left, right, straight] from future heading.
            disp = positions[-1]
            yaw = math.atan2(disp[1], disp[0])
            cmd = np.zeros(3, dtype=np.float32)
            cmd[0 if yaw > 0.5 else (1 if yaw < -0.5 else 2)] = 1.0
            info['gt_ego_fut_cmd'] = cmd

            # lcf feat [vx, vy, 0, 0, w, 0, 0, 0, 0] (indices 0/1/4 used).
            lcf = np.zeros(9, dtype=np.float32)
            dt = 0.5
            if i + 1 < n and data_infos[i + 1]['scene_idx'] == info['scene_idx']:
                dt = (float(data_infos[i + 1]['timestamp'])
                      - float(info['timestamp'])) / 1e6
                if dt <= 1e-6:
                    dt = 0.5
            if fut_valid:
                t = positions[1]
                lcf[0] = t[0] / dt
                lcf[1] = t[1] / dt
                lcf[4] = yaw / dt
            elif i + 1 < n and data_infos[i + 1]['scene_idx'] == info['scene_idx']:
                t = pose_in_ego(i + 1)[:2, 3]
                lcf[0] = t[0] / dt
                lcf[1] = t[1] / dt
                lcf[4] = math.atan2(t[1], t[0]) / dt
            info['gt_ego_lcf_feat'] = lcf

    # ── simulator contract ─────────────────────────────────────────────
    def get_data_info(self, index):
        info = self.data_infos[index]
        input_dict = dict(
            index=index,
            occ_path=info['occ_path'],
            sample_idx=info['token'],
            pts_filename=info.get('pts_filename', ''),
            sweeps=info.get('sweeps', []),
            timestamp=info['timestamp'] / 1e6,
            prev=info['prev'],
            scene_name=info['scene_token'],
            scene_token=info['scene_token'],
            path_replace=self.path_replace,
            rollout=False,
            rollout_idx=0,
            ego_from_sensor=info['ego_from_sensor'],
        )

        occ_index = [index]
        input_dict.update(self.load_previous_frame_info(index, info))
        input_dict.update(self.load_future_frame_info(index, info))
        input_dict['occ_index'] = (input_dict['previous_occ_index'] + occ_index
                                   + input_dict['future_occ_index'])
        input_dict['sample_weight'] = 1
        input_dict.update(self.get_ego_trajs_info(index, info))
        input_dict.update(self.get_box_info(index))
        return input_dict

    def load_future_frame_info(self, index, info):
        future_occ_path, future_occ_index = [], []
        curr_to_future_ego_rt = []
        curr_ego_to_global, ego_to_global_rotation = [], []
        ego_to_global_translation, pose_mat = [], []

        last_future_info = copy.deepcopy(info)
        curr_ego_to_global.append(np.asarray(info['ego2global']))
        ego_to_global_rotation.append(info['ego2global_rotation'])
        ego_to_global_translation.append(info['ego2global_translation'])
        pose_mat.append(np.asarray(info['ego2global']))

        valid_frame = np.ones(self.load_future_frame_number, dtype=bool)
        for i in range(self.load_future_frame_number):
            future_index = min(index + i + 1, len(self.data_infos) - 1)
            future_info = self.data_infos[future_index]
            if future_info['prev'] == last_future_info['frame_idx']:
                future_occ_path.append(future_info['occ_path'])
                future_occ_index.append(future_index)
                future_prev_info = self.data_infos[max(future_index - 1, 0)]
                if future_prev_info['frame_idx'] == future_info['prev']:
                    curr_to_future_ego = self._rt(future_prev_info, future_info)
                else:
                    curr_to_future_ego = np.eye(4)
                use_info = future_info
                last_future_info = copy.deepcopy(future_info)
            else:
                future_occ_path.append(last_future_info['occ_path'])
                future_occ_index.append(max(future_index - 1, index))
                curr_to_future_ego = np.eye(4)
                use_info = last_future_info
                valid_frame[i:] = False

            curr_to_future_ego_rt.append(curr_to_future_ego)
            curr_ego_to_global.append(np.asarray(use_info['ego2global']))
            ego_to_global_rotation.append(use_info['ego2global_rotation'])
            ego_to_global_translation.append(use_info['ego2global_translation'])
            pose_mat.append(np.asarray(use_info['ego2global']))

        return dict(
            future_occ_path=future_occ_path,
            future_occ_index=future_occ_index,
            curr_to_future_ego_rt=np.asarray(curr_to_future_ego_rt,
                                             dtype=np.float32),
            curr_ego_to_global=np.asarray(curr_ego_to_global),
            ego_to_global_rotation=np.asarray(ego_to_global_rotation),
            ego_to_global_translation=np.asarray(ego_to_global_translation),
            pose_mat=np.asarray(pose_mat),
            valid_frame=valid_frame,
        )

    def load_previous_frame_info(self, index, info):
        previous_occ_path, previous_occ_index = [], []
        previous_curr_to_prev_ego_rt = []
        last_previous_info = copy.deepcopy(info)
        for i in range(self.load_previous_frame_number):
            previous_index = max(index - i - 1, 0)
            previous_info = self.data_infos[previous_index]
            if previous_info['frame_idx'] == last_previous_info['prev']:
                previous_occ_index.append(previous_index)
                if self.load_previous_data:
                    previous_occ_path.append(previous_info['occ_path'])
                prev_prev_info = self.data_infos[max(previous_index - 1, 0)]
                if prev_prev_info['frame_idx'] == previous_info['prev']:
                    rt = self._rt(prev_prev_info, previous_info)
                else:
                    rt = np.eye(4)
                previous_curr_to_prev_ego_rt.append(rt)
                last_previous_info = copy.deepcopy(previous_info)
            else:
                if self.load_previous_data:
                    previous_occ_path.append(last_previous_info['occ_path'])
                previous_curr_to_prev_ego_rt.append(np.eye(4))
                previous_occ_index.append(max(previous_index, index))

        output = dict(
            previous_occ_path=list(reversed(previous_occ_path)),
            previous_curr_to_prev_ego_rt=list(reversed(previous_curr_to_prev_ego_rt)),
            previous_occ_index=list(reversed(previous_occ_index)),
        )
        prev_trans, prev_rot, prev_lcf, prev_cmd = [], [], [], []
        for prev_idx in output['previous_occ_index']:
            pinfo = self.data_infos[prev_idx]
            prev_trans.append(pinfo['ego2global_translation'])
            prev_rot.append(pinfo['ego2global_rotation'])
            f = pinfo['gt_ego_lcf_feat']
            prev_lcf.append([f[0], f[1], f[4]])
            prev_cmd.append(pinfo['gt_ego_fut_cmd'])
        if prev_trans:
            output['prev_ego_translation'] = np.asarray(prev_trans, np.float32)
            output['prev_ego_rotation'] = np.asarray(prev_rot, np.float32)
            output['prev_ego_lcf_feat'] = np.asarray(prev_lcf, np.float32)
            output['prev_ego_fut_cmd'] = np.asarray(prev_cmd, np.float32)
        return output

    def get_ego_trajs_info(self, index, info):
        gt_ego_fut_trajs, gt_ego_fut_cmd, gt_ego_lcf_feat = [], [], []
        for i in range(self.load_future_frame_number):
            src = info if i == 0 else self.data_infos[
                min(index + i, len(self.data_infos) - 1)]
            gt_ego_fut_trajs.append(src['gt_ego_fut_trajs'][0])
            gt_ego_fut_cmd.append(src['gt_ego_fut_cmd'])
            f = src['gt_ego_lcf_feat']
            gt_ego_lcf_feat.append([f[0], f[1], f[4]])
        return dict(
            gt_ego_fut_trajs=np.asarray(gt_ego_fut_trajs, dtype=np.float32),
            gt_ego_fut_cmd=np.asarray(gt_ego_fut_cmd, dtype=np.float32),
            gt_ego_lcf_feat=np.asarray(gt_ego_lcf_feat, dtype=np.float32),
        )

    def get_box_info(self, index):
        info = self.data_infos[index]
        mask = info['valid_flag']
        gt_boxes = np.asarray(info['gt_boxes'])[mask]
        gt_names = np.asarray(info['gt_names'])[mask]
        gt_velocity = np.asarray(info['gt_velocity'])[mask]
        gt_velocity = np.nan_to_num(gt_velocity, nan=0.0)
        boxes = np.concatenate([gt_boxes, gt_velocity], axis=-1)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            boxes, box_dim=boxes.shape[-1], origin=(0.5, 0.5, 0.5)
        ).convert_to(self.box_mode_3d)
        # Occ3D-Waymo val has no agent-future annotations -> the ST-P3
        # object-collision raster is left empty (obj_col is not reported).
        gt_attr_labels = np.zeros((len(gt_boxes), 34), dtype=np.float32)
        gt_labels_3d = np.array(
            [WAYMO_NAME_TO_OCC3D.get(str(n), 0) for n in gt_names],
            dtype=np.int64)
        return dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_names_3d=gt_names,
            gt_attr_labels=gt_attr_labels,
            fut_valid_flag=mask,
            gt_labels_3d=gt_labels_3d,
        )
