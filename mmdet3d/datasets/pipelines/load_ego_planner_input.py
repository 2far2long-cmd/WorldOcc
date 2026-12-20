import os
import numpy as np
from ..builder import PIPELINES


@PIPELINES.register_module()
class LoadEgoPlannerInput(object):
    """Load 3 consecutive tokens (t-2, t-1, t) and compute GT waypoints.

    Expects `results` from NuScenesWorldDataset with ``load_previous_frame_number=2``
    and ``load_future_frame_number=6``.

    Reads:
        - ``scene_name``, ``sample_idx`` for the current token.
        - ``previous_occ_index`` for 2 previous frame tokens.
        - ``curr_ego_to_global``: [7, 4, 4] ego → global transforms (current + 6 future).
        - ``valid_frame``: [6] bool mask for future frames.
        - ``token_data_path`` (from config) pointing to ``token_4f/``.

    Writes:
        - ``latent``: [3, 128, 50, 50] input tokens at t-2, t-1, t.
        - ``gt_waypoints``: [6, 3] future waypoints (x, y, yaw) in current ego frame.
    """

    def __init__(self, token_data_path):
        self.token_data_path = token_data_path

    def _load_token(self, scene_name, sample_idx):
        path = os.path.join(self.token_data_path, str(scene_name), f'{sample_idx}.npz')
        if os.path.exists(path):
            return np.load(path)['token']
        return np.zeros((128, 50, 50), dtype=np.float32)

    def __call__(self, results):
        scene_name = results['scene_name']

        # Load 2 previous tokens
        prev_indices = results['previous_occ_index']
        prev_tokens = [self._load_token(scene_name, str(idx)) for idx in prev_indices]

        # Load current token
        curr_token = self._load_token(scene_name, results['sample_idx'])

        # Stack in order: t-2, t-1, t
        results['latent'] = np.stack(prev_tokens + [curr_token]).astype(np.float32)

        # ── Compute GT waypoints in current ego frame ──
        # curr_ego_to_global[0] = T_curr_global  (current ego→global)
        # curr_ego_to_global[i+1] = T_fut_global  (future ego→global)
        ego_to_global = results['curr_ego_to_global']  # [7, 4, 4]
        valid = results['valid_frame']  # [6]

        T_curr_inv = np.linalg.inv(ego_to_global[0])

        waypoints = []
        for i in range(6):
            if valid[i]:
                T_rel = T_curr_inv @ ego_to_global[i + 1]
                x, y = float(T_rel[0, 3]), float(T_rel[1, 3])
                yaw = np.arctan2(T_rel[1, 0], T_rel[0, 0])
                waypoints.append([x, y, yaw])
            else:
                waypoints.append([0.0, 0.0, 0.0])

        wps = np.array(waypoints, dtype=np.float32)  # [6, 3] absolute
        # Convert to relative deltas for TrajLoss (which does cumsum internally)
        deltas = np.zeros_like(wps)
        deltas[0] = wps[0]
        for i in range(1, 6):
            if valid[i]:
                deltas[i] = wps[i] - wps[i - 1]
            else:
                deltas[i] = 0.0
        results['gt_waypoints'] = deltas
        return results
