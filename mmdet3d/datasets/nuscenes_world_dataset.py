# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os

import mmcv
import math
import cv2 as cv
import numpy as np
import torch
import pyquaternion
from tqdm import tqdm
from .builder import DATASETS
from .custom_3d import Custom3DDataset
from .utils import nuscenes_get_rt_matrix
from .occ_metrics import Metric_mIoU
from terminaltables import AsciiTable
from nuscenes.utils.geometry_utils import transform_matrix
from mmdet3d.utils import get_root_logger

from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes, Box3DMode


def _quat_to_yaw(q):
    """Quaternion [w, x, y, z] → yaw (rad), for the AOE metric."""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@DATASETS.register_module()
class NuScenesWorldDataset(Custom3DDataset):

    def __init__(self,
                 ann_file,
                 pipeline=None,
                 data_root=None,
                 classes=None,
                 load_interval=1,
                 test_mode=False,
                 generate_mode=False,
                 generate_scene=None,
                 load_future_frame_number=0,
                 load_previous_frame_number=0,
                 load_previous_data=False,
                 filter_empty_gt=False,
                 # SOLLOFusion
                 use_sequence_group_flag=False,
                 sequences_split_num=1,
                 # BEVAug
                 bda_aug_conf=None,
                 path_replace=None,
                 #
                 dataset_name='occ3d',
                   eval_metric='miou',
                    eval_time=(0, 1, 2, 3),
                    skip_recon_eval=True,
                   **kwargs
                  ):
        self.load_interval = load_interval
        self.path_replace = path_replace
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            test_mode=test_mode,
            filter_empty_gt=filter_empty_gt,
            generate_mode=generate_mode,
            generate_scene=generate_scene,
        )
        self.load_previous_data = load_previous_data
        self.load_previous_frame_number = load_previous_frame_number
        self.load_future_frame_number = load_future_frame_number
        # SOLOFusion
        self.use_sequence_group_flag = use_sequence_group_flag
        self.sequences_split_num = sequences_split_num
        # sequences_split_num splits eacgh sequence into sequences_split_num parts.
        if self.test_mode:
            assert self.sequences_split_num == 1
        if self.use_sequence_group_flag:
            self._set_sequence_group_flag()  # Must be called after load_annotations b/c load_annotations does sorting.
        # BEVAug
        self.bda_aug_conf = bda_aug_conf
        #
        self.dataset_name = dataset_name
        self.eval_metric = eval_metric
        self.eval_time = eval_time
        self.skip_recon_eval = skip_recon_eval
        self.box_mode_3d = Box3DMode.LIDAR

    def _set_sequence_group_flag(self):
        """
        Set each sequence to be a different group
        """

        res = []
        curr_sequence = 0
        for idx in range(len(self.data_infos)):
            if idx != 0 and len(self.data_infos[idx]['prev']) == 0:
                # Not first frame and # of sweeps is 0 -> new sequence
                curr_sequence += 1
            res.append(curr_sequence)

        self.flag = np.array(res, dtype=np.int64)

        if self.sequences_split_num != 1:
            if self.sequences_split_num == 'all':
                self.flag = np.array(range(len(self.data_infos)), dtype=np.int64)
            else:
                bin_counts = np.bincount(self.flag)
                new_flags = []
                curr_new_flag = 0
                for curr_flag in range(len(bin_counts)):
                    curr_sequence_length = np.array(
                        list(range(0,
                                   bin_counts[curr_flag],
                                   math.ceil(bin_counts[curr_flag] / self.sequences_split_num)))
                        + [bin_counts[curr_flag]])
                    for sub_seq_idx in (curr_sequence_length[1:] - curr_sequence_length[:-1]):
                        for _ in range(sub_seq_idx):
                            new_flags.append(curr_new_flag)
                        curr_new_flag += 1

                assert len(new_flags) == len(self.flag)
                assert len(np.bincount(new_flags)) == len(np.bincount(self.flag)) * self.sequences_split_num
                self.flag = np.array(new_flags, dtype=np.int64)

    def compute_L2(self, trajs, gt_trajs):
        '''
        trajs: torch.Tensor (n_future, 2)
        gt_trajs: torch.Tensor (n_future, 2)
        '''
        # return torch.sqrt(((trajs[:, :, :2] - gt_trajs[:, :, :2]) ** 2).sum(dim=-1))
        # import pdb; pdb.set_trace()
        pred_len = trajs.shape[0]
        ade = float(
            sum(
                np.sqrt(
                    (trajs[i, 0] - gt_trajs[i, 0]) ** 2
                    + (trajs[i, 1] - gt_trajs[i, 1]) ** 2
                )
                for i in range(pred_len)
            )
            / pred_len
        )

        return ade

    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        data = mmcv.load(ann_file, file_format='pkl')
        data_infos = list(sorted(data['infos'], key=lambda e: e['timestamp']))
        data_infos = data_infos[::self.load_interval]
        self.metadata = data['metadata']
        self.version = self.metadata['version']

        if self.generate_mode:
            generate_data_infos = []
            for info in data_infos:
                scene_name = info['occ_path'].split('/')[-2]
                if scene_name != self.generate_scene:
                    continue
                generate_data_infos.append(info)
            return generate_data_infos
        return data_infos

    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocol modified from SECOND.Pytorch
        input_dict = dict(
            index=index,
            occ_path=info['occ_path'],
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            can_bus=info['can_bus'],
            prev=info['prev'],
            scene_name=info['occ_path'].split('/')[-2],
            map_location=info['map_location'],
            path_replace=self.path_replace,
            # True for closed-loop rollout twin samples whose tokens live in a
            # separate token store (LoadStreamLatentToken.rollout_data_path).
            rollout=bool(info.get('rollout', False)),
            # Variant index when multiple rollout stores / takes exist (scaled
            # sim data); selects the token store inside LoadStreamLatentToken.
            rollout_idx=int(info.get('rollout_idx', 0)),
        )

        if self.use_sequence_group_flag:
            input_dict['sample_index'] = index
            input_dict['sequence_group_idx'] = self.flag[index]
            input_dict['start_of_sequence'] = index == 0 or self.flag[index - 1] != self.flag[index]

            if not input_dict['start_of_sequence']:
                input_dict['curr_to_prev_ego_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index - 1], "ego", "ego"))
            else:
                input_dict['curr_to_prev_ego_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index], "ego", "ego"))

        occ_index = [index]

        # Load previous frame info
        input_dict.update(self.load_previous_frame_info(index, info))

        # Load future frame info
        input_dict.update(self.load_future_frame_info(index, info))

        # Update occ_index
        input_dict['occ_index'] = input_dict['previous_occ_index'] + occ_index + input_dict['future_occ_index']
        sample_weight = 1
        if len(input_dict['previous_occ_index']) != len(set(input_dict['previous_occ_index'])):
            sample_weight = 0.1
        input_dict['sample_weight'] = sample_weight
        input_dict['ego_from_sensor'] = info['ego_from_sensor']

        # Load Ego traj info
        input_dict.update(self.get_ego_trajs_info(index, info))

        # Load Box info
        input_dict.update(self.get_box_info(index))

        # Load per-frame annotation data (for LoadActorInfo)
        input_dict.update(self.get_future_box_info(index, info))

        return input_dict

    def load_future_frame_info(self, index, info):
        future_occ_path = []  # list of future occupancy path
        future_occ_index = []  # list of future occupancy index
        curr_to_future_ego_rt = []  # list of transformation from current frame to future frame, calc by ego2global_t+1.inverse @ ego2global_t
        curr_ego_to_global_rt = []  # list of transformation from ego to global, store from current frame to future frame
        ego_to_global_rotation = []  # list of ego to global rotation, store the quaternion for training
        ego_to_global_translation = []  # list of ego to global translation, store the translation for training
        pose_mat = []  # list of pose matrix, the pose matrix obtain from ego2global and ego2sensor, only used current frame
        ego_from_sensor = []  # list of ego from sensor, the transformation from sensor to ego,
        ego_to_lidar = []  # list of ego to lidar, the transformation from ego to lidar

        last_future_info = copy.deepcopy(info)
        last_future_index = index

        # init current frame information
        ego_to_global = transform_matrix(info['ego2global_translation'],
                                         pyquaternion.Quaternion(info['ego2global_rotation']))
        curr_ego_to_global_rt.append(ego_to_global)
        ego_to_global_rotation.append(info['ego2global_rotation'])
        ego_to_global_translation.append(info['ego2global_translation'])
        pose_mat.append(info['pose_mat'])
        ego_from_sensor.append(info['ego_from_sensor'])
        ego2lidar = transform_matrix(info['lidar2ego_translation'], pyquaternion.Quaternion(info['lidar2ego_rotation']),
                                     inverse=True)
        ego_to_lidar.append(ego2lidar)

        valid_frame = np.ones(self.load_future_frame_number, dtype=bool)
        for i in range(self.load_future_frame_number):
            future_index = min(index + i + 1, len(self.data_infos) - 1)
            # check the future frame is in the same sequence
            future_info = self.data_infos[future_index]
            if future_info['prev'] == last_future_info['token']:  # check the future frame is in the same sequence
                future_occ_path.append(future_info['occ_path'])
                future_occ_index.append(future_index)
                # get the transformation from current frame to previous frame
                future_prev_info = self.data_infos[max(future_index - 1, 0)]

                if future_prev_info['token'] == future_info['prev']:
                    curr_to_future_ego = nuscenes_get_rt_matrix(future_prev_info, future_info, "ego", "ego")
                else:
                    curr_to_future_ego = nuscenes_get_rt_matrix(future_info, future_info, "ego", "ego")
                curr_to_future_ego_rt.append(curr_to_future_ego)

                # get ego_to_global
                ego_to_global = transform_matrix(future_info['ego2global_translation'],
                                                 pyquaternion.Quaternion(future_info['ego2global_rotation']))
                curr_ego_to_global_rt.append(ego_to_global)
                ego_to_global_rotation.append(future_info['ego2global_rotation'])
                ego_to_global_translation.append(future_info['ego2global_translation'])

                pose_mat.append(future_info['pose_mat'])

                # ego2lidar
                ego2lidar = transform_matrix(future_info['lidar2ego_translation'],
                                             pyquaternion.Quaternion(future_info['lidar2ego_rotation']), inverse=True)
                ego_to_lidar.append(ego2lidar)

                # update the last future info
                last_future_info = copy.deepcopy(future_info)
                last_future_index = copy.deepcopy(future_index)
            else:
                future_occ_path.append(last_future_info['occ_path'])
                future_occ_index.append(last_future_index)

                # get the transformation from current frame to previous frame
                curr_to_future_ego = nuscenes_get_rt_matrix(last_future_info, last_future_info, 'ego', 'ego')
                curr_to_future_ego_rt.append(curr_to_future_ego)

                # get ego_to_global
                ego_to_global = transform_matrix(last_future_info['ego2global_translation'],
                                                 pyquaternion.Quaternion(last_future_info['ego2global_rotation']))
                curr_ego_to_global_rt.append(ego_to_global)
                ego_to_global_rotation.append(last_future_info['ego2global_rotation'])
                ego_to_global_translation.append(last_future_info['ego2global_translation'])

                pose_mat.append(last_future_info['pose_mat'])

                # ego2lidar
                ego2lidar = transform_matrix(last_future_info['lidar2ego_translation'],
                                             pyquaternion.Quaternion(last_future_info['lidar2ego_rotation']),
                                             inverse=True)
                ego_to_lidar.append(ego2lidar)

                valid_frame[i:] = False

        output_dict = dict(
            future_occ_path=future_occ_path,
            future_occ_index=future_occ_index,
            curr_to_future_ego_rt=np.array(curr_to_future_ego_rt),
            curr_ego_to_global=np.array(curr_ego_to_global_rt),
            ego_to_global_rotation=np.array(ego_to_global_rotation),
            ego_to_global_translation=np.array(ego_to_global_translation),
            pose_mat=np.array(pose_mat),
            valid_frame=valid_frame,
            ego_to_lidar=np.array(ego_to_lidar)
        )
        return output_dict

    def load_previous_frame_info(self, index, info):
        previous_occ_path = []  # list of previous occupancy path
        previous_occ_index = []  # list of previous occupancy index
        previous_curr_to_prev_ego_rt = []  # list of transformation from current frame to previous frame
        last_previous_info = copy.deepcopy(info)
        last_previous_index = index
        for i in range(self.load_previous_frame_number):
            previous_index = max(index - i - 1, 0)
            # check the previous frame is in the same sequence
            previous_info = self.data_infos[previous_index]

            if previous_info['token'] == last_previous_info['prev']:
                previous_occ_index.append(previous_index)
                if self.load_previous_data:
                    previous_occ_path.append(previous_info['occ_path'])

                # get the transformation from current frame to previous frame
                prev_prev_info = self.data_infos[max(previous_index - 1, 0)]
                if prev_prev_info['token'] == previous_info['prev']:
                    curr_to_prev_ego_rt = nuscenes_get_rt_matrix(previous_info, prev_prev_info, "ego", "ego")
                else:
                    curr_to_prev_ego_rt = nuscenes_get_rt_matrix(previous_info, previous_info, "ego", "ego")

                previous_curr_to_prev_ego_rt.append(curr_to_prev_ego_rt)

                # update the last previous info
                last_previous_info = copy.deepcopy(previous_info)
                last_previous_index = copy.deepcopy(previous_index)
            else:
                if self.load_previous_data:
                    previous_occ_path.append(last_previous_info['occ_path'])

                # get the transformation from current frame to previous frame
                curr_to_prev_ego_rt = nuscenes_get_rt_matrix(last_previous_info, last_previous_info, "ego", "ego")
                previous_curr_to_prev_ego_rt.append(curr_to_prev_ego_rt)

                previous_occ_index.append(last_previous_index)

        output_dict = dict(
            previous_occ_path=list(reversed(previous_occ_path)),
            previous_curr_to_prev_ego_rt=list(reversed(previous_curr_to_prev_ego_rt)),
            previous_occ_index=list(reversed(previous_occ_index))
        )
        # Also export previous-frame ego poses (used by ego planner)
        prev_ego_trans = []
        prev_ego_rot = []
        prev_ego_lcf = []
        prev_ego_cmd = []
        for prev_idx in output_dict['previous_occ_index']:
            pinfo = self.data_infos[prev_idx]
            prev_ego_trans.append(pinfo['ego2global_translation'])
            prev_ego_rot.append(pinfo['ego2global_rotation'])
            ego_feat = pinfo['gt_ego_lcf_feat']
            ego_vx, ego_vy, ego_w = ego_feat[0], ego_feat[1], ego_feat[4]
            prev_ego_lcf.append([ego_vx, ego_vy, ego_w])
            prev_ego_cmd.append(pinfo['gt_ego_fut_cmd'])
        if prev_ego_trans:
            output_dict['prev_ego_translation'] = np.array(prev_ego_trans, dtype=np.float32)
            output_dict['prev_ego_rotation'] = np.array(prev_ego_rot, dtype=np.float32)
            output_dict['prev_ego_lcf_feat'] = np.array(prev_ego_lcf, dtype=np.float32)
            output_dict['prev_ego_fut_cmd'] = np.array(prev_ego_cmd, dtype=np.float32)
        return output_dict

    def get_ego_trajs_info(self, index, info):
        # get traj info
        gt_ego_fut_trajs = []
        gt_ego_fut_cmd = []
        gt_ego_lcf_feat = []
        for i in range(self.load_future_frame_number):
            if i == 0:
                trajs = info['gt_ego_fut_trajs']
                gt_ego_fut_trajs.append(trajs[0])
                gt_ego_fut_cmd.append(info['gt_ego_fut_cmd'])
                ego_feat = info['gt_ego_lcf_feat']
                ego_vx, ego_vy, ego_w = ego_feat[0], ego_feat[1], ego_feat[4]
                gt_ego_lcf_feat.append([ego_vx, ego_vy, ego_w])
            else:
                get_info = self.data_infos[min(index + i, len(self.data_infos) - 1)]
                trajs = get_info['gt_ego_fut_trajs']
                gt_ego_fut_trajs.append(trajs[0])
                gt_ego_fut_cmd.append(get_info['gt_ego_fut_cmd'])
                ego_feat = get_info['gt_ego_lcf_feat']
                ego_vx, ego_vy, ego_w = ego_feat[0], ego_feat[1], ego_feat[4]
                gt_ego_lcf_feat.append([ego_vx, ego_vy, ego_w])

        gt_ego_fut_trajs = np.array(gt_ego_fut_trajs)
        gt_ego_fut_cmd = np.array(gt_ego_fut_cmd)
        gt_ego_lcf_feat = np.array(gt_ego_lcf_feat)
        output_dict = dict(
            gt_ego_fut_trajs=gt_ego_fut_trajs,
            gt_ego_fut_cmd=gt_ego_fut_cmd,
            gt_ego_lcf_feat=gt_ego_lcf_feat,
        )
        return output_dict

    def get_box_info(self, index):
        info = self.data_infos[index]
        # Load Box info
        mask = info['valid_flag']
        gt_bboxes_3d = info['gt_boxes'][mask]
        gt_names_3d = info['gt_names'][mask]
        gt_velocity = info['gt_velocity'][mask]
        nan_mask = np.isnan(gt_velocity[:, 0])
        gt_velocity[nan_mask] = [0.0, 0.0]
        gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d,
            box_dim=gt_bboxes_3d.shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)

        gt_fut_trajs = info['gt_agent_fut_trajs'][mask]  # N, 2*6
        gt_fut_masks = info['gt_agent_fut_masks'][mask]  # N, 6
        gt_fut_goal = info['gt_agent_fut_goal'][mask]  # N
        gt_lcf_feat = info['gt_agent_lcf_feat'][mask]  # N, 9
        gt_fut_yaw = info['gt_agent_fut_yaw'][mask]  # N, 6
        attr_labels = np.concatenate(
            [gt_fut_trajs, gt_fut_masks, gt_fut_goal[..., None], gt_lcf_feat, gt_fut_yaw], axis=-1
        ).astype(np.float32)
        output_dict = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_names_3d=gt_names_3d,
            gt_attr_labels=attr_labels,
            fut_valid_flag=mask,
        )
        # Map nuScenes class names → OCC3D numeric IDs for LoadActorCondition
        map_nusc_to_occ3d = {
            'car': 4, 'truck': 10, 'trailer': 9, 'bus': 3,
            'construction_vehicle': 5, 'bicycle': 2, 'motorcycle': 6,
            'pedestrian': 7, 'traffic_cone': 8, 'barrier': 1,
        }
        gt_labels_3d = np.array([map_nusc_to_occ3d.get(n, 0) for n in gt_names_3d],
                                dtype=np.int64)
        output_dict['gt_labels_3d'] = gt_labels_3d

        return output_dict

    def get_future_box_info(self, index, info):
        """Load per-frame annotation data for future frames (used by LoadActorInfo).

        Returns dict with lists (indexed by future step) of per-frame arrays:
            all_gt_boxes:   list of [N_t, 7]   raw gt_boxes (x,y,z,w,l,h,yaw)
            all_gt_names:   list of [N_t]       class names (short form)
            all_instance_tokens: list of [N_t]  instance tokens
            all_valid_flags: list of [N_t]      bool valid flags
            all_lidar2ego:   list of [4,4]      lidar2ego transforms
            all_ego2global:  list of [4,4]      ego2global transforms
            all_token:       list of str        sample tokens
            all_curr_to_frame_ego: list of [4,4] current→frame ego transforms
        """
        n_fut = self.load_future_frame_number
        all_gt_boxes = []
        all_gt_names = []
        all_instance_tokens = []
        all_valid_flags = []
        all_lidar2ego = []
        all_ego2global = []
        all_token = []
        all_curr_to_frame_ego = []

        # Current frame (index 0)
        curr_info = self.data_infos[index]
        all_gt_boxes.append(curr_info['gt_boxes'])
        all_gt_names.append(curr_info['gt_names'])
        inst = curr_info.get('instance_tokens', [])
        all_instance_tokens.append(inst if len(inst) == len(curr_info['gt_boxes']) else [''] * len(curr_info['gt_boxes']))
        all_valid_flags.append(curr_info['valid_flag'])
        all_lidar2ego.append(curr_info['ego_from_sensor'])
        e2g = transform_matrix(curr_info['ego2global_translation'],
                               pyquaternion.Quaternion(curr_info['ego2global_rotation']))
        all_ego2global.append(e2g)
        all_token.append(curr_info['token'])
        all_curr_to_frame_ego.append(np.eye(4, dtype=np.float32))

        # Future frames
        last_future_info = copy.deepcopy(curr_info)
        for i in range(n_fut):
            future_index = min(index + i + 1, len(self.data_infos) - 1)
            future_info = self.data_infos[future_index]

            if future_info['prev'] == last_future_info['token']:
                use_info = future_info
                last_future_info = copy.deepcopy(future_info)
            else:
                use_info = last_future_info

            all_gt_boxes.append(use_info['gt_boxes'])
            all_gt_names.append(use_info['gt_names'])
            inst = use_info.get('instance_tokens', [])
            all_instance_tokens.append(inst if len(inst) == len(use_info['gt_boxes']) else [''] * len(use_info['gt_boxes']))
            all_valid_flags.append(use_info['valid_flag'])
            all_lidar2ego.append(use_info['ego_from_sensor'])

            e2g = transform_matrix(use_info['ego2global_translation'],
                                   pyquaternion.Quaternion(use_info['ego2global_rotation']))
            all_ego2global.append(e2g)
            all_token.append(use_info['token'])

            # curr → frame ego transform
            T = nuscenes_get_rt_matrix(curr_info, use_info, 'ego', 'ego')
            all_curr_to_frame_ego.append(T.astype(np.float32))

        return dict(
            all_gt_boxes=all_gt_boxes,
            all_gt_names=all_gt_names,
            all_instance_tokens=all_instance_tokens,
            all_valid_flags=all_valid_flags,
            all_lidar2ego=all_lidar2ego,
            all_ego2global=all_ego2global,
            all_token=all_token,
            all_curr_to_frame_ego=all_curr_to_frame_ego,
        )

    def evaluate_miou(self, results, logger=None):
        pred_sems, gt_sems = [], []
        data_index = []
        times = []

        num_classes = 17 if self.dataset_name == 'openocc' else 18
        self.miou_metric = Metric_mIoU(
            num_classes=num_classes,
            use_lidar_mask=False,
            use_image_mask=False,
            logger=logger
        )

        print('\nStarting Evaluation...')
        processed_set = set()
        for result in results:
            data_id = result['index']
            for i, id in enumerate(data_id):
                if id in processed_set: continue
                processed_set.add(id)

                pred_sem = result['semantics'][i]
                time = result['time'] if 'time' in result else 0
                data_index.append(id)
                pred_sems.append(pred_sem)
                times.append(time)

        # calc the average time
        if len(times) > 0:
            avg_time = sum(times) / len(times)
            print(f'Average time: {avg_time}')

        for index in tqdm(data_index):
            if index >= len(self.data_infos):
                break
            info = self.data_infos[index]

            occ_path = info['occ_path']
            if self.dataset_name == 'openocc':
                occ_path = occ_path.replace('gts', 'openocc_v2')
            occ_path = os.path.join(occ_path, 'labels.npz')
            occ_gt = np.load(occ_path, allow_pickle=True)

            gt_semantics = occ_gt['semantics']
            pr_semantics = pred_sems[data_index.index(index)]

            self.miou_metric.add_batch(pr_semantics, gt_semantics, None, None)
            self.miou_metric.add_iou_batch(pr_semantics, gt_semantics, None, None)

        _, miou, _, _, _ = self.miou_metric.count_miou()
        iou = self.miou_metric.count_iou()
        eval_dict = {
            'semantics_miou': miou,
            'binary_iou': iou
        }
        return eval_dict

    def evaluate_forecasting_miou(self, results, logger):
        if logger is None:
            logger = get_root_logger()

        print('\nStarting Evaluation...')
        num_classes = 17 if self.dataset_name == 'openocc' else 18
        self.miou_metric_list = []
        for i in range(self.load_future_frame_number):
            self.miou_metric_list.append(
                Metric_mIoU(num_classes=num_classes, use_lidar_mask=False, use_image_mask=False, logger=logger)
            )
        self.curr_miou_metric = Metric_mIoU(num_classes=num_classes, use_lidar_mask=False, use_image_mask=False,
                                            logger=logger)

        data_index = []
        occ_index = []
        # Occupancy-related
        pred_curr_sems, pred_futu_sems, targ_curr_sems, targ_futu_sems = [], [], [], []
        times = []

        processed_set = set()
        for result in results:
            data_id = result['index']
            for i, id in enumerate(data_id):
                if id in processed_set: continue
                processed_set.add(id)
                # Occupancy-related
                pred_curr_sem = result['pred_curr_semantics'][i]
                pred_futu_sem = result['pred_futu_semantics'][i]
                targ_curr_sem = result['targ_curr_semantics'][i]
                targ_futu_sem = result['targ_futu_semantics'][i]
                time = result['time'] if 'time' in result else 0

                occ_index.append(result['occ_index'][i])
                data_index.append(id)
                pred_curr_sems.append(pred_curr_sem)
                pred_futu_sems.append(pred_futu_sem)
                targ_curr_sems.append(targ_curr_sem)
                targ_futu_sems.append(targ_futu_sem)
                times.append(time)

        # filter valid data
        # Occupancy-related
        valid_pred_curr_sems, valid_pred_futu_sems, valid_targ_curr_sems, valid_targ_futu_sems = [], [], [], []
        valid_times = []
        for i, occ_idx in tqdm(enumerate(occ_index)):
            if len(occ_idx) != len(set(occ_idx)):
                continue
            valid_pred_curr_sems.append(pred_curr_sems[i])
            valid_pred_futu_sems.append(pred_futu_sems[i])
            valid_targ_curr_sems.append(targ_curr_sems[i])
            valid_targ_futu_sems.append(targ_futu_sems[i])
            valid_times.append(times[i])

        # calc the average time
        if len(valid_times) > 0:
            avg_time = np.mean(valid_times)
            logger.info(f'Average time: {avg_time:.2f}s')

        # delete invalid data
        pred_curr_sems = valid_pred_curr_sems
        pred_futu_sems = valid_pred_futu_sems
        targ_curr_sems = valid_targ_curr_sems
        targ_futu_sems = valid_targ_futu_sems

        # evaluate time 0s also means reconstructing the current frame
        eval_dict = dict()
        if 0 in self.eval_time and not self.skip_recon_eval:
            for i in tqdm(range(len(pred_curr_sems))):
                pred_curr_sem = pred_curr_sems[i][0]
                targ_curr_sem = targ_curr_sems[i][0]
                self.curr_miou_metric.add_batch(pred_curr_sem, targ_curr_sem, None, None)
                self.curr_miou_metric.add_iou_batch(pred_curr_sem, targ_curr_sem, None, None)
            print(f'evaluating time {0}s ----------------------')
            _, miou, _, _, _ = self.curr_miou_metric.count_miou()
            iou = self.curr_miou_metric.count_iou()
            eval_dict.update(
                {
                    f'semantics_miou_time_{0}s': miou,
                    f'binary_iou_time_{0}s': iou
                }
            )

        # evaluate future frames
        for i in tqdm(range(len(pred_futu_sems))):
            pred_futu_sem = pred_futu_sems[i]
            targ_futu_sem = targ_futu_sems[i]
            for j in range(pred_futu_sem.shape[0]):
                time = 0.5 * (j + 1)
                if time in self.eval_time:
                    self.miou_metric_list[j].add_batch(pred_futu_sem[j], targ_futu_sem[j], None, None)
                    self.miou_metric_list[j].add_iou_batch(pred_futu_sem[j], targ_futu_sem[j], None, None)

        # Create result tabel
        table_data = [['Time', 'mIoU', 'IoU']]

        restore_table_data = []
        for i in range(self.load_future_frame_number):
            time = 0.5 * (i + 1)
            if time in self.eval_time:
                _, miou, _, _, _ = self.miou_metric_list[i].count_miou()
                print(f'evaluating time {time}s ----------------------')
                iou = self.miou_metric_list[i].count_iou()
                restore_table_data.append([f'{time}s', f'{miou:.2f}', f'{iou:.2f}'])
                eval_dict.update(
                    {
                        f'semantics_miou_time_{time}s': miou,
                        f'binary_iou_time_{time}s': iou
                    }
                )
        # calc the average
        miou_list = []
        iou_list = []
        for i in range(self.load_future_frame_number):
            time = 0.5 * (i + 1)
            if time in self.eval_time:
                _, miou, _, _, _ = self.miou_metric_list[i].count_miou()
                iou = self.miou_metric_list[i].count_iou()
                miou_list.append(miou)
                iou_list.append(iou)
        restore_table_data.append(['Average', f'{np.mean(miou_list):.2f}', f'{np.mean(iou_list):.2f}'])

        for i in range(len(restore_table_data)):
            table_data.append(restore_table_data[i])

        table = AsciiTable(table_data)
        logger.info('Evaluation Results:')
        logger.info(table.table)
        return eval_dict

    def evaluate_actor_bbox(self, results, logger):
        """Evaluate actor prediction: ATE (m), ASE (m), AOE (rad)."""
        if logger is None:
            logger = get_root_logger()

        logger.info('\nStarting Actor Prediction Evaluation...')
        n_fut = self.load_future_frame_number
        times = [1, 2, 3]
        t_indices = [0, 2, 4]

        ate = {t: [] for t in times}
        ase = {t: [] for t in times}
        aoe = {t: [] for t in times}

        for result in results:
            pred_pose = result['pred_actor_pose']        # [B, T, N, 6]
            pred_size = result['pred_actor_sizes']       # [B, T, N, 3]
            gt_pose = result['targ_actor_poses']         # [B, T, N, 6]
            gt_size = result['target_actor_size']        # [B, N, 3]
            mask = result['actor_frame_masks']            # [B, T, N]

            bs, T, N = pred_pose.shape[:3]

            for b in range(bs):
                for t_idx, t in zip(t_indices, times):
                    if t_idx >= T:
                        continue
                    for n in range(N):
                        if not mask[b, t_idx, n]:
                            continue

                        # ATE: xy L2
                        dx = pred_pose[b, t_idx, n, 0] - gt_pose[b, t_idx, n, 0]
                        dy = pred_pose[b, t_idx, n, 1] - gt_pose[b, t_idx, n, 1]
                        ate[t].append(math.sqrt(dx * dx + dy * dy))

                        # ASE: wlh L1 (sum over 3 dims)
                        se = (abs(pred_size[b, t_idx, n, 0] - gt_size[b, n, 0]) +
                              abs(pred_size[b, t_idx, n, 1] - gt_size[b, n, 1]) +
                              abs(pred_size[b, t_idx, n, 2] - gt_size[b, n, 2]))
                        ase[t].append(se)

                        # AOE: yaw difference
                        pyaw = _quat_to_yaw(pred_pose[b, t_idx, n, 2:6])
                        gyaw = _quat_to_yaw(gt_pose[b, t_idx, n, 2:6])
                        d = abs(pyaw - gyaw)
                        d = min(d, 2 * math.pi - d)  # wrap to [0, π]
                        aoe[t].append(d)

        table_data = [['Time', 'ATE(m)', 'ASE(m)', 'AOE(rad)']]
        eval_dict = {}
        for t in times:
            n_ate = len(ate[t])
            avg_ate = np.mean(ate[t]) if n_ate > 0 else 0.0
            avg_ase = np.mean(ase[t]) if len(ase[t]) > 0 else 0.0
            avg_aoe = np.mean(aoe[t]) if len(aoe[t]) > 0 else 0.0
            table_data.append([f'{t}s', f'{avg_ate:.3f}', f'{avg_ase:.3f}', f'{avg_aoe:.3f}'])
            eval_dict[f'actor/ate_{t}s'] = avg_ate
            eval_dict[f'actor/ase_{t}s'] = avg_ase
            eval_dict[f'actor/aoe_{t}s'] = avg_aoe

        # Average over all time steps
        avg_ate = np.mean([eval_dict[f'actor/ate_{t}s'] for t in times])
        avg_ase = np.mean([eval_dict[f'actor/ase_{t}s'] for t in times])
        avg_aoe = np.mean([eval_dict[f'actor/aoe_{t}s'] for t in times])
        table_data.append(['Avg', f'{avg_ate:.3f}', f'{avg_ase:.3f}', f'{avg_aoe:.3f}'])
        eval_dict['actor/ate'] = avg_ate
        eval_dict['actor/ase'] = avg_ase
        eval_dict['actor/aoe'] = avg_aoe

        table = AsciiTable(table_data)
        logger.info('Actor Prediction Results:')
        logger.info(table.table)
        return eval_dict

    def evaluate_actor_emerging(self, results, logger):
        if logger is None:
            logger = get_root_logger()

        sum_sq = 0.0
        n_total = 0

        logger.info('\nStarting Emerging Actor Evaluation...')
        for result_idx, result in enumerate(tqdm(results, desc='EmergingActorEval')):
            pred_pose = torch.from_numpy(result['pred_actor_pose']).float()
            gt_pose = torch.from_numpy(result['targ_actor_poses']).float()
            future_masks = torch.from_numpy(result['actor_frame_masks']).float()
            curr_masks = torch.from_numpy(result['curr_actor_masks']).float()
            emerging = (~curr_masks.bool()) & future_masks.any(dim=1)
            pred_xy = pred_pose[..., :2]
            gt_xy = gt_pose[..., :2]
            sq_err = (pred_xy - gt_xy).pow(2).sum(dim=-1)
            for b in range(pred_pose.shape[0]):
                for n in range(pred_pose.shape[2]):
                    if emerging[b, n]:
                        valid_t = future_masks[b, :, n].bool()
                        sum_sq += sq_err[b, valid_t, n].sum().item()
                        n_total += valid_t.sum().item()
        eval_dict = {}
        if n_total > 0:
            eval_dict['actor/emerging_l2'] = math.sqrt(sum_sq / n_total)
        else:
            eval_dict['actor/emerging_l2'] = 0.0
        logger.info(f'Emerging Actor L2 = {eval_dict["actor/emerging_l2"]:.6f}  (n={n_total})')
        return eval_dict

    def evaluate_occ_bbox_consistency(self, results, logger):
        """Per-class: fraction of predicted occ voxels that fall inside a matching GT bbox.

        For each class C:
          num = predicted-C voxels inside ANY GT bbox of class C
          den = total predicted-C voxels
          score = num / den  ∈ [0, 1]

        High score = predicted occ aligns with GT bboxes.
        Low score = model places class-C occ where no class-C bbox exists.

        Returns empty dict when results do not contain actor keys (pure-occ models).
        """
        if logger is None:
            logger = get_root_logger()
        # Guard: skip if model doesn't produce actor predictions
        if not results or 'targ_actor_poses' not in results[0]:
            logger.info('Skipping Occ-BBox evaluation (no actor predictions in results).')
            return {}

        VOXEL = 0.4
        XMIN, YMIN = -40, -40

        def _rasterize_bbox(grid, cx, cy, yaw, w, l, cls):
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            half_l, half_w = l / 2, w / 2
            c0 = max(0, int((cx - half_l - XMIN) / VOXEL))
            c1 = min(200, int((cx + half_l - XMIN) / VOXEL) + 1)
            r0 = max(0, int((cy - half_w - YMIN) / VOXEL))
            r1 = min(200, int((cy + half_w - YMIN) / VOXEL) + 1)
            cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1), indexing='xy')
            wx = cc * VOXEL + XMIN + VOXEL / 2
            wy = rr * VOXEL + YMIN + VOXEL / 2
            lx = (wx - cx) * cos_y + (wy - cy) * sin_y
            ly = -(wx - cx) * sin_y + (wy - cy) * cos_y
            xy_ok = (np.abs(lx) <= half_l) & (np.abs(ly) <= half_w)
            grid[rr[xy_ok], cc[xy_ok]] = cls

        logger.info('\nStarting OCC-BBox Consistency Evaluation...')
        per_class = {}

        for result in tqdm(results, desc='OccBBoxEval'):
            pred_futu = result.get('pred_futu_semantics')
            gt_poses = result['targ_actor_poses']
            gt_sizes = result['target_actor_size']
            gt_class = result['target_actor_class']
            masks = result['actor_frame_masks']
            if pred_futu is None:
                continue

            bs, T = gt_poses.shape[:2]
            for b in range(bs):
                for t in range(T):
                    occ = pred_futu[b, t]
                    if occ.ndim == 3:
                        occ = occ.argmax(-1)

                    # Build bbox label map for this frame
                    bbox_map = np.full((200, 200), -1, dtype=np.int32)
                    for n in range(gt_poses.shape[2]):
                        if not masks[b, t, n]:
                            continue
                        cx = gt_poses[b, t, n, 0]
                        cy = gt_poses[b, t, n, 1]
                        q = gt_poses[b, t, n, 2:6]
                        yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                                         1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))
                        _rasterize_bbox(bbox_map, cx, cy, yaw,
                                        gt_sizes[b, n, 0], gt_sizes[b, n, 1],
                                        int(gt_class[b, n]))

                    # Accumulate per-dynamic-class
                    for cls_id in (2, 3, 4, 5, 6, 7, 9, 10):
                        pred_mask = (occ == cls_id)
                        if not pred_mask.any():
                            continue
                        in_bbox = pred_mask & (bbox_map == cls_id)
                        if cls_id not in per_class:
                            per_class[cls_id] = [0.0, 0.0]
                        per_class[cls_id][0] += in_bbox.sum()
                        per_class[cls_id][1] += pred_mask.sum()

        class_names = {2: 'bicycle', 3: 'bus', 4: 'car', 5: 'construction_vehicle',
                       6: 'motorcycle', 7: 'pedestrian', 9: 'trailer', 10: 'truck'}

        eval_dict = {}
        table = [['Class', 'BBox-Match Rate']]
        rates = []
        for cls_id in sorted(per_class.keys()):
            n_match, n_pred = per_class[cls_id]
            rate = n_match / n_pred if n_pred > 0 else 0.0
            table.append([class_names[cls_id], f'{rate:.4f}'])
            eval_dict[f'occ_bbox/rate_{class_names[cls_id]}'] = rate
            rates.append(rate)

        avg = float(np.mean(rates)) if rates else 0.0
        table.append(['Average', f'{avg:.4f}'])
        eval_dict['occ_bbox/avg_rate'] = avg

        logger.info(AsciiTable(table).table)
        return eval_dict

    def evaluate(self, results, logger=None, runner=None, show_dir=None, **eval_kwargs):
        metric = eval_kwargs.get('metric', None)
        if metric is not None:
            if isinstance(metric, list):
                metric = metric[0]
            self.eval_metric = metric
        # Remove args not consumed by sub-evaluators
        for key in ['metric', 'pipeline', 'interval', 'tmpdir', 'start',
                     'gpu_collect', 'save_best', 'rule', 'by_epoch',
                     'vis_only', 'max_vis',
                     'vis_sample_count', 'vis_dir']:
            eval_kwargs.pop(key, None)
        if self.eval_metric == 'miou':
            return self.evaluate_miou(results, logger=logger)
        elif self.eval_metric == 'forecasting_miou':
            return self.evaluate_forecasting_miou(results, logger=logger)
        elif self.eval_metric == 'conditional_occ':
            ret = {}
            ret.update(self.evaluate_forecasting_miou(results, logger=logger))
            ret.update(self.evaluate_occ_bbox_consistency(results, logger=logger))
            return ret
        elif self.eval_metric == 'bbox_actor':
            ret = {}
            ret.update(self.evaluate_actor_bbox(results, logger=logger))
            ret.update(self.evaluate_actor_emerging(results, logger=logger))
            return ret
