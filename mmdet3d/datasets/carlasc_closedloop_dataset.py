# Copyright (c) OpenMMLab. All rights reserved.
"""CarlaSC (Cartesian, 128x128x8) adapter for the occ3d closed-loop simulator.

Emits the same ego-only batch/meta contract as ``WaymoClosedLoopDataset`` from
the DynamicCity Test split:

    data/carlasc/Cartesian/Test/<TownXX_*>/cartesian/evaluation/{i:06d}.label
    data/carlasc/Cartesian/Test/<TownXX_*>/cartesian/poses.txt

Occupancy grids are ego-centred (128x128x8 @ 0.4 m -> +/-25.6 m), native 10 Hz.
The 23 raw CARLA classes are remapped to the 12-class free-last scheme in
``LoadStreamOcc3D`` (dataset_type='carlasc').  No 3D boxes / tracking ids, so
only the ego Warp-Recenter path is supported.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .builder import DATASETS
from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes

_GT_FUT_HORIZON = 6


@DATASETS.register_module()
class CarlaSCOccDataset(Dataset):
    def __init__(self,
                 data_root,
                 split='Test',
                 scene_folder='cartesian/evaluation',
                 pose_subdir='cartesian',
                 load_interval=1,
                 pipeline=None,
                 classes=None,
                 test_mode=True,
                 load_future_frame_number=6,
                 load_previous_frame_number=0,
                 load_previous_data=False,
                 use_sequence_group_flag=False,
                 sequences_split_num=1,
                 pose_convention='ego2world',
                 path_replace=None,
                 dataset_name='carlasc',
                 **kwargs):
        super().__init__()
        from mmdet3d.datasets.pipelines import Compose
        self.data_root = data_root
        self.split = split
        self.scene_folder = scene_folder
        self.pose_subdir = pose_subdir
        self.load_interval = load_interval
        self.test_mode = test_mode
        self.load_future_frame_number = load_future_frame_number
        self.load_previous_frame_number = load_previous_frame_number
        self.load_previous_data = load_previous_data
        self.use_sequence_group_flag = use_sequence_group_flag
        self.sequences_split_num = sequences_split_num
        self.pose_convention = pose_convention
        self.path_replace = path_replace
        self.CLASSES = list(classes) if classes is not None else None
        self.box_mode_3d = 'LiDAR'
        self.data_infos = self.load_annotations()
        self.pipeline = Compose(pipeline)

    # ── loading ────────────────────────────────────────────────────────
    def load_annotations(self):
        root = Path(self.data_root) / self.split
        data_infos = []
        for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            occ_dir = scene_dir / self.scene_folder
            labels = sorted(map(str, occ_dir.glob('*.label')))
            if not labels:
                continue
            poses = np.loadtxt(scene_dir / self.pose_subdir / 'poses.txt')
            poses = np.asarray(poses, dtype=np.float64).reshape(-1, 12)
            scene_token = scene_dir.name
            frames = list(range(len(labels)))[::self.load_interval]
            prev = None
            for f in frames:
                p4 = np.eye(4, dtype=np.float64)
                p4[:3] = poses[f].reshape(3, 4)
                ego2global = p4 if self.pose_convention == 'ego2world' \
                    else np.linalg.inv(p4)
                info = dict(
                    occ_path=labels[f],
                    frame_idx=f,
                    token='{}_{:06d}'.format(scene_token, f),
                    scene_token=scene_token,
                    scene_name=scene_token,
                    timestamp=float(f) * 0.1,
                    prev=prev,
                    ego2global=ego2global,
                    lidar_path='',
                    sweeps=[],
                    ego_from_sensor=np.eye(4, dtype=np.float32),
                    gt_boxes=np.zeros((0, 7), dtype=np.float32),
                    gt_names=np.array([], dtype='<U16'),
                    gt_velocity=np.zeros((0, 2), dtype=np.float32),
                    valid_flag=np.zeros(0, dtype=bool),
                )
                info['ego2global_translation'] = ego2global[:3, 3].tolist()
                info['ego2global_rotation'] = [1.0, 0.0, 0.0, 0.0]
                data_infos.append(info)
                prev = f
        self._add_ego_motion(data_infos)
        return data_infos

    def _add_ego_motion(self, data_infos):
        n = len(data_infos)
        for i, info in enumerate(data_infos):
            p0 = info['ego2global']

            def pose_in_ego(j):
                return np.linalg.inv(p0) @ data_infos[j]['ego2global']

            positions = [np.zeros(2)]
            fut_valid = True
            for j in range(1, _GT_FUT_HORIZON + 1):
                k = i + j
                if k < n and data_infos[k]['prev'] == data_infos[k - 1]['frame_idx'] \
                        and data_infos[k]['scene_token'] == info['scene_token']:
                    positions.append(pose_in_ego(k)[:2, 3])
                else:
                    fut_valid = False
                    positions.append(positions[-1])
            positions = np.asarray(positions)
            info['gt_ego_fut_trajs'] = (positions[1:] - positions[:-1]).astype(np.float32)
            info['fut_valid_flag'] = bool(fut_valid)

            disp = positions[-1]
            yaw = math.atan2(disp[1], disp[0])
            cmd = np.zeros(3, dtype=np.float32)
            cmd[0 if yaw > 0.5 else (1 if yaw < -0.5 else 2)] = 1.0
            info['gt_ego_fut_cmd'] = cmd

            lcf = np.zeros(9, dtype=np.float32)
            dt = 0.1
            if fut_valid:
                t = positions[1]
                lcf[0], lcf[1], lcf[4] = t[0] / dt, t[1] / dt, yaw / dt
            elif i + 1 < n and data_infos[i + 1]['scene_token'] == info['scene_token']:
                t = pose_in_ego(i + 1)[:2, 3]
                lcf[0], lcf[1] = t[0] / dt, t[1] / dt
                lcf[4] = math.atan2(t[1], t[0]) / dt
            info['gt_ego_lcf_feat'] = lcf

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, index):
        return self.pipeline(self.get_data_info(index))

    # ── simulator contract ─────────────────────────────────────────────
    @staticmethod
    def _rt(src_info, dst_info):
        return (np.linalg.inv(np.asarray(dst_info['ego2global']))
                @ np.asarray(src_info['ego2global']))

    def get_data_info(self, index):
        info = self.data_infos[index]
        input_dict = dict(
            index=index,
            occ_path=info['occ_path'],
            sample_idx=info['token'],
            pts_filename='',
            sweeps=[],
            timestamp=info['timestamp'],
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
        ego_to_global_rotation, ego_to_global_translation = [], []
        last_future_info = info
        n = len(self.data_infos)
        for i in range(self.load_future_frame_number):
            future_index = min(index + i + 1, n - 1)
            future_info = self.data_infos[future_index]
            if future_info['prev'] == last_future_info['frame_idx']:
                future_occ_path.append(future_info['occ_path'])
                future_occ_index.append(future_index)
                fprev = self.data_infos[max(future_index - 1, 0)]
                if fprev['frame_idx'] == future_info['prev']:
                    rt = self._rt(fprev, future_info)
                else:
                    rt = np.eye(4)
                use_info = future_info
                last_future_info = future_info
            else:
                future_occ_path.append(last_future_info['occ_path'])
                future_occ_index.append(max(future_index - 1, index))
                rt = np.eye(4)
                use_info = last_future_info
            curr_to_future_ego_rt.append(rt)
            ego_to_global_rotation.append(use_info['ego2global_rotation'])
            ego_to_global_translation.append(use_info['ego2global_translation'])
        return dict(
            future_occ_path=future_occ_path,
            future_occ_index=future_occ_index,
            curr_to_future_ego_rt=np.asarray(curr_to_future_ego_rt,
                                             dtype=np.float32),
            ego_to_global_rotation=np.asarray(ego_to_global_rotation),
            ego_to_global_translation=np.asarray(ego_to_global_translation),
        )

    def load_previous_frame_info(self, index, info):
        return dict(previous_occ_path=[], previous_occ_index=[],
                    previous_curr_to_prev_ego_rt=[])

    def get_ego_trajs_info(self, index, info):
        trajs, cmds, lcf = [], [], []
        for i in range(self.load_future_frame_number):
            src = info if i == 0 else self.data_infos[
                min(index + i, len(self.data_infos) - 1)]
            trajs.append(src['gt_ego_fut_trajs'][0])
            cmds.append(src['gt_ego_fut_cmd'])
            f = src['gt_ego_lcf_feat']
            lcf.append([f[0], f[1], f[4]])
        return dict(
            gt_ego_fut_trajs=np.asarray(trajs, dtype=np.float32),
            gt_ego_fut_cmd=np.asarray(cmds, dtype=np.float32),
            gt_ego_lcf_feat=np.asarray(lcf, dtype=np.float32),
        )

    def get_box_info(self, index):
        boxes = np.zeros((0, 9), dtype=np.float32)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            boxes, box_dim=9, origin=(0.5, 0.5, 0.5))
        return dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_names_3d=np.array([]),
            gt_attr_labels=np.zeros((0, 34), dtype=np.float32),
            fut_valid_flag=np.zeros(0, dtype=bool),
            gt_labels_3d=np.zeros(0, dtype=np.int64),
        )
