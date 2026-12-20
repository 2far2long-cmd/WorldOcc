"""Map-only Bench API. No fallback to recorded per-step occupancy."""
import numpy as np
from .clip_world import ClipWorldState, DT, pose_to_rt, quaternion_to_yaw


class WorldOccBenchEnv:
    """Planner-facing interface. Each action is six ego-relative XY waypoints."""

    def __init__(self, data_iter, dataset=None, tokenizer=None, device="cpu",
                 ego_type=4, ego_size=(1.8, 4.5, 1.5), controller="ilqr",
                 solver="numba", clip_root=None, traffic=None, *,
                 traffic_mode="gt", num_actors=0, min_ep_steps=1,
                 deviation_term=0, sim_backend="clip", substeps=10):
        if sim_backend != "clip" or substeps != 10 or deviation_term != 0:
            raise ValueError("Bench requires clip maps, 20 Hz physics and scene support")
        if traffic_mode != "gt" or num_actors:
            raise ValueError("Provide an explicit clip traffic controller")
        self.sim_backend = "clip"
        self.min_ep_steps = min_ep_steps
        self.device = device
        self.tokenizer = tokenizer
        self.ego_type = ego_type
        self.ego_sizes = np.asarray(ego_size, np.float32)
        self.world = ClipWorldState(data_iter=data_iter, clip_root=clip_root,
                                    controller=controller, solver=solver,
                                    ego_sizes=ego_size, traffic=traffic)

    def reset(self, seed=None, options=None):
        self.world.reset(seed)
        if self.world.max_steps < self.min_ep_steps:
            raise ValueError("Clip shorter than requested minimum")
        self._term_reason = ""
        self._sync()
        self._seed_bev_token()
        return self._get_obs(), {}

    def _sync(self):
        w = self.world
        self.ego_rts = w.ego_rts
        self._ego_gt_pose, self._ego_yaw = w._ego_gt_pose, w._ego_yaw
        self.step_count, self.max_steps = w.step_count, w.max_steps
        self.ego_velocity = w.ego_velocity
        self.occ = w.occ
        self.bev, self.bev_history = w.occ, w.occ_history

    def step(self, action):
        self.world.step(action)
        self._sync()
        self._term_reason = self.world.term_reason
        self._update_bev_token()
        # Evaluation uses score_clip_episode. No training reward is assigned.
        return (self._get_obs(), 0.0, self.world.done, self.world.truncated,
                self.world.events["ego"])

    def _encode_token_occ(self, occ, start_of_sequence, curr_to_prev_ego_rt):
        import torch
        voxels = torch.from_numpy(occ).long()[None, None].to(self.device)
        z, shapes = self.tokenizer.forward_encoder(voxels)
        self._token_shapes = tuple(shapes)
        meta = [{
            'start_of_sequence': bool(start_of_sequence),
            'curr_to_prev_ego_rt': np.asarray(curr_to_prev_ego_rt, np.float32),
            'bda_mat': torch.eye(4, device=self.device),
        }]
        sampled = self.tokenizer.align_bev(z, meta)
        z_q, _, _ = self.tokenizer.vq(z, sampled)
        return z_q.detach().float().cpu().numpy(), shapes

    def _curr_to_prev_rt(self):
        rt_t = pose_to_rt(
            self.world._ego_gt_pose[:2], quaternion_to_yaw(self.world._ego_gt_pose[2:]))
        t = min(max(self.world.step_count - 1, 0), self.world.ego_rts.shape[0] - 1)
        T = np.eye(4, dtype=np.float64)
        T[:2, :2] = self.world.ego_rts[t, :2, :2]
        T[:2, 3] = self.world.ego_rts[t, :2, 3]
        return np.linalg.inv(self._rt_prev) @ np.linalg.inv(T) @ rt_t, rt_t

    def _seed_bev_token(self):
        self._rt_prev = self.world.rt_prev
        self._actor_bev_history = np.asarray(self.world.occ_history)
        if self.tokenizer is None:
            return
        z_q, _ = self._encode_token_occ(self.world.occ, start_of_sequence=True,
                                        curr_to_prev_ego_rt=np.eye(4))
        self._bev_token = z_q[0]
        self._bev_history_token = np.stack([z_q[0]] * 5, axis=0)

    def _update_bev_token(self):
        if self.tokenizer is None:
            self._actor_bev_history = np.asarray(self.world.occ_history)
            return
        if getattr(self, 'tokenizer_no_history', False):
            z_q, _ = self._encode_token_occ(self.world.occ,
                                            start_of_sequence=True,
                                            curr_to_prev_ego_rt=np.eye(4))
            self._bev_token = z_q[0]
            self._bev_history_token = np.stack([z_q[0]] * 5, axis=0)
            return
        curr_to_prev, rt_t = self._curr_to_prev_rt()
        z_q, _ = self._encode_token_occ(self.world.occ, start_of_sequence=False,
                                        curr_to_prev_ego_rt=curr_to_prev)
        self._bev_token = z_q[0]
        self._bev_history_token = np.concatenate(
            [self._bev_history_token[1:], z_q[0][None]], axis=0)
        self._rt_prev = rt_t

    def _get_obs(self):
        """The ego obs: the tokenizer latent when one is set, else the raw occ
        (backward compat); the ego-motion history is always merged in."""
        if self.tokenizer is not None:
            obs = self.world.ego_obs(self._bev_token, self._bev_history_token,
                                     ego_type=self.ego_type)
        else:
            obs = self.world.ego_obs(ego_type=self.ego_type)
        obs['ego_lcf9'] = self._driven_lcf9(obs['ego_lcf'])
        obs['cmd'] = obs['ego_intent']
        return obs

    def _driven_lcf9(self, lcf_hist):
        """The 9-dim lcf [vx, vy, ax, ay, w, L, W, v0, Kappa] from the DRIVEN
        ego history, in the SAME axes as ``gt_ego_lcf_feat`` (rows now carry
        ``[vx, vy, w]`` on the official ``cos(yaw + pi/2)`` axes).  The
        BEV-Planner/Ego-MLP can-bus MLPs consume this driven status, so there
        is no GT-vs-driven or format shift at eval time."""
        lcf = np.asarray(lcf_hist, np.float32)
        vx, vy, w = lcf[-1, 0], lcf[-1, 1], lcf[-1, 2]
        if len(lcf) > 1:
            ax = (vx - lcf[-2, 0]) / DT
            ay = (vy - lcf[-2, 1]) / DT
        else:
            ax = ay = 0.0
        v0 = float(np.hypot(vx, vy))
        kappa = 0.0 if v0 < 1e-3 else w / v0
        return np.array([vx, vy, ax, ay, w, 4.084, 1.85, v0, kappa],
                        dtype=np.float32)
