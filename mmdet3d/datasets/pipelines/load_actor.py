from ..builder import PIPELINES
import numpy as np


NUSC_TO_OCC3D = {
    'car': 4, 'truck': 10, 'trailer': 9, 'bus': 3,
    'construction_vehicle': 5, 'bicycle': 2, 'motorcycle': 6,
    'pedestrian': 7, 'traffic_cone': 8, 'barrier': 1,
}
DYNAMIC_CLASS_IDS = {2, 3, 4, 5, 6, 7, 9, 10}
POINT_CLOUD_RANGE = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]


@PIPELINES.register_module()
class LoadActorInfo(object):
    """Build tracked per-frame actor poses using instance_token tracking.

    Replaces MovingObjectFilter + ObjectRangeFilter + LoadActorCondition.
    Uses instance_tokens (stored in PKL by add_instance_tokens.py) to
    track the same actor across frames — exact same approach as the
    nuScenes converter's `next` chain.

    Expects in results (from get_future_box_info):
        all_gt_boxes:   list of [N_t, 7] arrays  (x,y,z,w,l,h,yaw)
        all_gt_names:   list of [N_t] class names (short form)
        all_instance_tokens: list of [N_t] token lists
        all_valid_flags: list of [N_t] bool arrays
        all_lidar2ego:   list of [4,4] lidar→ego matrices
        all_ego2global:  list of [4,4] ego→global matrices
        all_curr_to_frame_ego: list of [4,4] curr_ego→frame_ego matrices

    Writes to results:
        actor_ego_trajs:   [S, F, 2]    per-frame ego xy
        actor_ego_yaws:    [S, F]       per-frame yaw
        actor_frame_masks: [S, F]       bool valid
        actor_class_labels: [S]         OCC3D class IDs
        actor_sizes:       [S, 3]       (w, l, h) from first sighting
    """

    def __init__(self, max_actor_num=128, dynamic_class_ids=None,
                 point_cloud_range=None, dis_thres=1.0):
        self.max_actor_num = max_actor_num
        self.dynamic_class_ids = set(dynamic_class_ids) if dynamic_class_ids else DYNAMIC_CLASS_IDS
        self.point_cloud_range = point_cloud_range if point_cloud_range else POINT_CLOUD_RANGE
        self.dis_thres = float(dis_thres)

    @staticmethod
    def _lidar_to_ego_pt(lidar_xy, lidar2ego):
        R = lidar2ego[:3, :3]
        t = lidar2ego[:3, 3]
        pt = R @ np.array([lidar_xy[0], lidar_xy[1], 0.0], dtype=np.float32) + t
        return pt[:2]

    def __call__(self, results):
        all_gt_boxes = results['all_gt_boxes']
        all_gt_names = results['all_gt_names']
        all_inst_tokens = results['all_instance_tokens']
        all_valid_flags = results['all_valid_flags']
        all_lidar2ego = results['all_lidar2ego']
        all_ego2global = results['all_ego2global']

        n_avail = len(all_gt_boxes)
        if n_avail == 0:
            raise ValueError('LoadActorInfo requires at least the current frame')

        # ── 1. Build per-frame entry lists ──
        # frame_data[t] = list of dicts with keys:
        #   inst_token, category, gt_box[x,y,z,w,l,h,yaw], valid
        frame_data = []
        for t in range(n_avail):
            boxes = all_gt_boxes[t]
            names = all_gt_names[t]
            tokens = all_inst_tokens[t]
            flags = all_valid_flags[t]
            entries = []
            for i in range(len(boxes)):
                if not flags[i]:
                    continue
                cat = names[i]
                occ_id = NUSC_TO_OCC3D.get(cat, 0)
                if occ_id not in self.dynamic_class_ids:
                    continue
                xy = boxes[i, :2]
                if not (self.point_cloud_range[0] <= xy[0] <= self.point_cloud_range[3]
                        and self.point_cloud_range[1] <= xy[1] <= self.point_cloud_range[4]):
                    continue
                entries.append({
                    'inst_token': tokens[i] if i < len(tokens) else '',
                    'category': cat,
                    'occ_id': occ_id,
                    'gt_box': boxes[i],
                    'global_xy': (
                        all_ego2global[t]
                        @ all_lidar2ego[t]
                        @ np.asarray([
                            boxes[i, 0], boxes[i, 1], boxes[i, 2], 1.0
                        ], dtype=np.float32)
                    )[:2],
                })
            frame_data.append(entries)

        # ── 2. Verify instance_tokens are available ──
        all_have_tokens = all(
            entry['inst_token']
            for t_entries in frame_data
            for entry in t_entries
        )
        if not all_have_tokens:
            raise RuntimeError(
                'instance_tokens missing from PKL. Run tools/add_instance_tokens.py '
                'to patch the annotation file before using LoadActorInfo.'
            )

        # ── 3. Group by instance_token → slot_id ──
        inst_to_slot = {}
        slot_to_inst = {}
        next_slot = 0

        for t in range(n_avail):
            for entry in frame_data[t]:
                tok = entry['inst_token']
                if tok not in inst_to_slot:
                    inst_to_slot[tok] = next_slot
                    slot_to_inst[next_slot] = tok
                    next_slot += 1

        # Build lookup: (inst_token, t) → entry
        lookup = {}
        for t in range(n_avail):
            for entry in frame_data[t]:
                lookup[(entry['inst_token'], t)] = entry

        # Match MovingObjectFilter's original candidate definition: a track
        # must move by at least ``dis_thres`` during the first six future
        # frames.  Global coordinates make this independent of ego motion;
        # using all 12 frames here would silently change the candidate pool in
        # the 6-second horizon experiment.
        moving_instances = []
        movement_horizon = min(n_avail - 1, 6)
        for slot_id in range(next_slot):
            inst = slot_to_inst[slot_id]
            current = lookup.get((inst, 0))
            if current is None:
                continue
            future = [
                lookup[(inst, t)]
                for t in range(1, movement_horizon + 1)
                if (inst, t) in lookup
            ]
            if not future:
                continue
            displacement = np.linalg.norm(
                np.asarray(future[-1]['global_xy'])
                - np.asarray(current['global_xy']))
            if displacement >= self.dis_thres:
                moving_instances.append(inst)

        num_slots = len(moving_instances)

        # ── 4. Fill per-frame arrays ──
        trajs = np.zeros((num_slots, n_avail, 2), dtype=np.float32)
        yaws = np.zeros((num_slots, n_avail), dtype=np.float32)
        masks = np.zeros((num_slots, n_avail), dtype=bool)
        labels = np.zeros(num_slots, dtype=np.int64)
        bboxes = np.zeros((num_slots, 3), dtype=np.float32)
        z_bottoms = np.zeros(num_slots, dtype=np.float32)

        for slot_id, inst in enumerate(moving_instances):
            first_t = None
            for t in range(n_avail):
                if (inst, t) in lookup:
                    first_t = t
                    break
            if first_t is None:
                continue

            for t in range(n_avail):
                key = (inst, t)
                if key not in lookup:
                    continue
                entry = lookup[key]
                gt_box = entry['gt_box']
                l2e = all_lidar2ego[t]
                pos = self._lidar_to_ego_pt(gt_box[:2], l2e)
                trajs[slot_id, t] = pos
                yaws[slot_id, t] = gt_box[6].astype(np.float32)
                masks[slot_id, t] = True

                if not bboxes[slot_id].any():
                    bboxes[slot_id] = gt_box[3:6].astype(np.float32)  # (w, l, h)
                    labels[slot_id] = entry['occ_id']
                    center_lidar = np.asarray(
                        [gt_box[0], gt_box[1],
                         gt_box[2] - gt_box[5] / 2.0],
                        dtype=np.float32)
                    R3 = l2e[:3, :3].astype(np.float32)
                    t3 = l2e[:3, 3].astype(np.float32)
                    z_bottoms[slot_id] = float((R3 @ center_lidar + t3)[2])

        # ── 5. Pad to max_actor_num ──
        S = num_slots
        if S >= self.max_actor_num:
            idx = np.arange(self.max_actor_num)
            trajs = trajs[idx]
            yaws = yaws[idx]
            masks = masks[idx]
            labels = labels[idx]
            bboxes = bboxes[idx]
            z_bottoms = z_bottoms[idx]
        else:
            pad = self.max_actor_num - S
            trajs = np.concatenate([
                trajs,
                np.zeros((pad, n_avail, 2), dtype=np.float32),
            ], axis=0)
            yaws = np.concatenate([
                yaws,
                np.zeros((pad, n_avail), dtype=np.float32),
            ], axis=0)
            masks = np.concatenate([
                masks,
                np.zeros((pad, n_avail), dtype=bool),
            ], axis=0)
            labels = np.concatenate([labels, np.zeros(pad, dtype=np.int64)], axis=0)
            bboxes = np.concatenate([bboxes, np.zeros((pad, 3), dtype=np.float32)], axis=0)
            z_bottoms = np.concatenate([
                z_bottoms, np.zeros(pad, dtype=np.float32)
            ], axis=0)

        results['actor_ego_trajs'] = trajs
        results['actor_ego_yaws'] = yaws
        results['actor_frame_masks'] = masks
        results['actor_class_labels'] = labels
        results['actor_sizes'] = bboxes
        results['actor_ego_z_bottoms'] = z_bottoms
        return results


@PIPELINES.register_module()
class LoadActorCondition(object):

    def _goal_to_command(self, goal):
        cmd = np.zeros((len(goal), 3), dtype=np.float32)
        left = (goal >= 0) & (goal <= 2)
        right = (goal >= 3) & (goal <= 5)
        straight = (goal >= 6) | (goal == 9)
        cmd[left, 1] = 1.0
        cmd[right, 0] = 1.0
        cmd[straight, 2] = 1.0
        return cmd

    @staticmethod
    def _lidar_to_ego_3d(points, lidar_to_ego):
        N = points.shape[0]
        pts_h = np.concatenate([points[..., :3], np.ones((N, 1))], axis=-1)
        pts_ego = (lidar_to_ego[:3, :] @ pts_h.T).T
        return pts_ego.astype(points.dtype)

    @staticmethod
    def _lidar_to_ego_2d(points_xy, lidar_to_ego):
        R = lidar_to_ego[:2, :2]
        t = lidar_to_ego[:2, 3]
        return points_xy @ R.T + t

    def __call__(self, results):
        """Build ego-frame actor condition arrays from GT annotations.

        Expects upstream filters (MovingObjectFilter + ObjectRangeFilter) to
        have already removed non-dynamic, non-moving, and out-of-range actors.

        Reads from results:
            gt_bboxes_3d (LiDARInstance3DBoxes): Bounding boxes in LiDAR frame.
            gt_attr_labels (np.ndarray): [N, 34] per-actor attributes:
                cols  0-11: future trajectory deltas (Δx,Δy per 0.5s step, LiDAR frame)
                cols 12-17: per-step validity masks
                col     18: future goal class (shared with x_pos in lcf)
                cols 19-27: lcf features (y_pos, yaw, vx, vy, w, l, h, cls, cmd0)
                cols 28-33: future yaw per step (LiDAR frame)
            ego_from_sensor (np.ndarray): [4,4] LiDAR->ego rigid transform.
            gt_labels_3d (np.ndarray): [N] OCC3D class IDs.
            curr_to_future_ego_rt (np.ndarray): [F, 4, 4] per-step ego_t → ego_{t+1} transforms.

        Writes to results (unpadded — PadToMaxActor should follow):
            actor_ego_trajs (np.ndarray): [N, 7, 2]  per-frame ego xy for
                current + 6 future frames (each in its own ego frame).
            actor_ego_yaws (np.ndarray): [N, 7]   per-frame yaw (each in its own ego frame).
            actor_frame_masks (np.ndarray): [N, 7] per-frame validity (col0=current=True).
            actor_sizes (np.ndarray): [N, 3]  dimensions (w, l, h).
        """
        gt_bboxes_3d = results['gt_bboxes_3d']
        gt_attr_labels = results['gt_attr_labels']

        attr = gt_attr_labels
        deltas_lidar = attr[:, :12].reshape(-1, 6, 2).astype(np.float32)
        fut_masks = attr[:, 12:18].astype(bool)
        fut_yaw_lidar = attr[:, 28:34]

        centers = gt_bboxes_3d.center.numpy()
        num_actors = len(centers)

        lidar_to_ego = np.array(results['ego_from_sensor'], dtype=np.float32)

        # ── ego-0 frame positions and yaws ──
        lidar_positions = centers.astype(np.float32)

        # Current position: LiDAR → ego-0
        curr_pose_ego0 = self._lidar_to_ego_3d(lidar_positions, lidar_to_ego)[:, :2]  # [N, 2]

        # Future positions: LiDAR-0 deltas → absolute LiDAR-0 → ego-0
        lidar_curr_xy = lidar_positions[:, :2]
        abs_lidar = lidar_curr_xy[:, None] + deltas_lidar.cumsum(axis=1)
        fut_ego0 = self._lidar_to_ego_2d(                           # [N, 6, 2]
            abs_lidar.reshape(-1, 2), lidar_to_ego).reshape(-1, 6, 2)

        # Current yaw in ego-0 frame (= mmdet3d convention)
        yaw_ego0 = gt_bboxes_3d.yaw.numpy().astype(np.float32)      # [N]

        # Future yaws in ego-0: cumulative deltas from current
        fut_yaw_ego0 = yaw_ego0[:, None] + np.cumsum(fut_yaw_lidar, axis=1)  # [N, 6]

        # ── per-frame ego transform ──
        # curr_to_future_ego_rt[t] = per-step transform: ego_t → ego_{t+1}
        T_future = results.get('curr_to_future_ego_rt')  # [F, 4, 4] or None
        n_future = 6

        per_frame_xy = np.zeros((num_actors, 7, 2), dtype=np.float32)
        per_frame_yaw = np.zeros((num_actors, 7), dtype=np.float32)

        # Frame 0: ego-0
        per_frame_xy[:, 0] = curr_pose_ego0
        per_frame_yaw[:, 0] = yaw_ego0

        # Compute per-frame by composing per-step transforms
        R_acc = np.eye(2, dtype=np.float32)    # cumulative rotation: ego-0 → ego-t
        t_acc = np.zeros(2, dtype=np.float32)  # cumulative translation
        yaw_acc = 0.0                          # cumulative frame yaw

        for t in range(1, n_future + 1):
            if T_future is not None and t - 1 < len(T_future):
                R_step = T_future[t - 1, :2, :2].astype(np.float32)
                t_step = T_future[t - 1, :2, 3].astype(np.float32)
                step_yaw = np.arctan2(R_step[1, 0], R_step[0, 0])
            else:
                R_step = np.eye(2, dtype=np.float32)
                t_step = np.zeros(2, dtype=np.float32)
                step_yaw = 0.0

            # Compose: T_acc = T_step @ T_acc
            R_acc = R_step @ R_acc
            t_acc = R_step @ t_acc + t_step
            yaw_acc += step_yaw

            # Position: ego-0 → ego-t via cumulative transform
            per_frame_xy[:, t] = fut_ego0[:, t - 1] @ R_acc.T + t_acc

            # Yaw: ego-0 yaw + agent rotation + cumulative frame rotation
            per_frame_yaw[:, t] = fut_yaw_ego0[:, t - 1] + yaw_acc

        actor_ego_trajs = per_frame_xy
        actor_ego_yaws = per_frame_yaw

        # We don't use actor cmd since we don't want to predict more params for policy learning.

        # Combined per-frame mask: [N, 7] (col0=current always valid, col1:6=future)
        frame_masks = np.ones((num_actors, 7), dtype=bool)
        frame_masks[:, 1:] = fut_masks
        results['actor_frame_masks'] = frame_masks

        actor_class_labels = results['gt_labels_3d'][:num_actors]

        results['actor_ego_trajs'] = actor_ego_trajs
        results['actor_ego_yaws'] = actor_ego_yaws
        results['actor_class_labels'] = actor_class_labels
        # GT bbox dimensions (width, length, height) for OBB collision
        bbox_dims = gt_bboxes_3d.tensor.numpy()[:, 3:6]  # [N, 3] = (w, l, h)
        results['actor_sizes'] = bbox_dims.astype(np.float32)

        # ── Actor bbox Z-bottom in ego-0 frame (for rasterize z_start) ──
        # Matches tools/rasterize_all_actors.py: transform the LiDAR-frame
        # bbox bottom to ego frame, then z_start = int((z_ego + 1.0) / 0.4).
        zc_lidar = centers[:, 2]
        z_bottom_lidar = zc_lidar - bbox_dims[:, 2] / 2.0
        z_bottom_pts = np.stack(
            [centers[:, 0], centers[:, 1], z_bottom_lidar], axis=-1)
        z_bottom_ego = self._lidar_to_ego_3d(z_bottom_pts, lidar_to_ego)[:, 2]
        results['actor_ego_z_bottoms'] = z_bottom_ego.astype(np.float32)
        return results


@PIPELINES.register_module()
class LoadActorNoTracking(object):
    """Load per-frame actors independently WITHOUT tracking.

    Unlike LoadActorInfo which tracks the same actor across frames using
    instance_token, this pipeline treats each frame's actor set as
    independent.  No cross-frame correspondence is maintained.

    Output shapes (all per-frame independent):
        actor_ego_trajs:   [max_actor, num_frames, 2]   per-frame xy in ego_t
        actor_ego_yaws:    [max_actor, num_frames]       per-frame yaw in ego_t
        actor_frame_masks: [max_actor, num_frames]       per-frame validity
        actor_class_labels: [max_actor, num_frames]      per-frame class IDs
        actor_sizes:      [max_actor, num_frames, 3]    per-frame (w, l, h)

    Note: actor_frame_masks[:, t] = first N_t entries True, rest False,
    independently for each frame t.
    """

    def __init__(self, max_actor_num=128, num_frames=7):
        self.max_actor_num = max_actor_num
        self.num_frames = num_frames

    @staticmethod
    def _lidar_to_ego_pt(lidar_xy, lidar2ego):
        R = lidar2ego[:3, :3]
        t = lidar2ego[:3, 3]
        pt = R @ np.array([lidar_xy[0], lidar_xy[1], 0.0], dtype=np.float32) + t
        return pt[:2]

    def __call__(self, results):
        all_gt_boxes = results['all_gt_boxes']
        all_gt_names = results['all_gt_names']
        all_valid_flags = results['all_valid_flags']
        all_lidar2ego = results['all_lidar2ego']

        n_avail = min(len(all_gt_boxes), self.num_frames)
        M = self.max_actor_num
        F = self.num_frames

        trajs = np.zeros((M, F, 2), dtype=np.float32)
        yaws = np.zeros((M, F), dtype=np.float32)
        masks = np.zeros((M, F), dtype=bool)
        labels = np.zeros((M, F), dtype=np.int64)
        bboxes = np.zeros((M, F, 3), dtype=np.float32)

        dynamic_set = list(DYNAMIC_CLASS_IDS)

        for t in range(n_avail):
            boxes = all_gt_boxes[t]
            names = all_gt_names[t]
            flags = all_valid_flags[t]
            l2e = all_lidar2ego[t]

            occ_ids = np.array([NUSC_TO_OCC3D.get(cat, 0) for cat in names])

            valid = flags & np.isin(occ_ids, dynamic_set)
            xy = boxes[:, :2]
            valid &= (xy[:, 0] >= POINT_CLOUD_RANGE[0]) & (xy[:, 0] <= POINT_CLOUD_RANGE[3])
            valid &= (xy[:, 1] >= POINT_CLOUD_RANGE[1]) & (xy[:, 1] <= POINT_CLOUD_RANGE[4])

            valid_idx = np.where(valid)[0]
            N_t = min(len(valid_idx), M)
            if N_t == 0:
                continue

            idx = valid_idx[:N_t]
            R, tr = l2e[:2, :2], l2e[:2, 3]
            trajs[:N_t, t] = boxes[idx, :2] @ R.T + tr
            yaws[:N_t, t] = boxes[idx, 6]
            masks[:N_t, t] = True
            labels[:N_t, t] = occ_ids[idx]
            bboxes[:N_t, t] = boxes[idx, 3:6]

        results['actor_ego_trajs'] = trajs
        results['actor_ego_yaws'] = yaws
        results['actor_frame_masks'] = masks
        # results['actor_class_labels'] = labels
        # results['actor_sizes'] = bboxes
        return results
