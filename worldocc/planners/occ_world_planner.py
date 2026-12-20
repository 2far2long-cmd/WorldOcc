"""OccWorld planner — wraps the OccWorld TransVQVAE (3D-occ world model) as a
trajectory planner for the WorldOcc closed-loop env.

The planner loads the OccWorld model + checkpoint (the Occworld conda env) and
emits a 6-frame ego trajectory from a past occupancy sequence:
    occ_seq [F, 200, 200, 16]  +  rel_poses [F, 2] (per-frame ego displacement)
    +  gt_mode [F, 3] (one-hot mode)   ->   plan [6, 2] (ego-centred waypoints)

The output is the same trajectory the OccWorld ST-P3 eval measures (the
single-trajectory mode), so the open-loop metrics are directly comparable to
OccWorld-O.

Usage (runs under the Occworld conda env):
    from worldocc.planners.occ_world_planner import OccWorldPlanner
    p = OccWorldPlanner()
    plan = p.plan(occ_seq, rel_poses, gt_mode)
"""
import inspect
import os
import sys

import numpy as np
import torch
from mmengine import Config
from mmengine.registry import MODELS

# Third-party OccWorld checkout (config/ckpts), repo-relative.
OCCW = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "third_party", "occ-world")
OCCW_CONFIG = os.path.join(OCCW, "config", "occworld.py")
OCCW_CKPT = os.path.join(OCCW, "ckpts", "occworld-latest.pth")


class OccWorldPlanner:
    def __init__(self, config=OCCW_CONFIG, ckpt=OCCW_CKPT, device="cuda:0",
                 start_frame=0, mid_frame=6, end_frame=12):
        # The OccWorld model has hardcoded `.cuda()` calls -> it must live on
        # device 0; pick the physical GPU via CUDA_VISIBLE_DEVICES.
        sys.path.insert(0, OCCW)
        import model  # noqa: F401  (registers TransVQVAE in the mmengine registry)
        cfg = Config.fromfile(config)
        self.model = MODELS.build(cfg.model)
        ckpt = torch.load(ckpt, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        self.model.load_state_dict(state, strict=False)
        self.model.to(device).eval()
        self.device = device
        self.start_frame = start_frame
        self.mid_frame = mid_frame
        self.end_frame = end_frame
        # Some occ-world checkouts expose a ``decode_occ`` speed knob on the
        # forward pass; older ones always decode.  Only forward it when the
        # installed model actually accepts it.
        self._forward_has_decode_occ = (
            'decode_occ' in inspect.signature(
                self.model.forward_autoreg_with_pose).parameters)

    def _forward(self, occ_seq, rel_poses, gt_mode, decode_occ=True):
        x = torch.as_tensor(np.asarray(occ_seq, np.int64),
                            device=self.device)[None]          # [1,F,200,200,16]
        rel = np.asarray(rel_poses, np.float32)
        gm = np.asarray(gt_mode, np.float32)
        metas = [dict(rel_poses=rel, gt_mode=gm)]
        kwargs = {}
        if self._forward_has_decode_occ:
            kwargs['decode_occ'] = decode_occ
        return self.model.forward_autoreg_with_pose(
            x, metas, start_frame=self.start_frame,
            mid_frame=self.mid_frame, end_frame=self.end_frame,
            **kwargs)

    @torch.no_grad()
    def predict_occ(self, occ_seq, rel_poses, gt_mode):
        """The model's decoded future occupancy ``[6, 200, 200, 16]`` (OccWorld
        semantic indices, 17 = free; axis0 = x_occ = left, axis1 = forward).

        Consumes the same obs inputs as ``plan``; used by the Drive-OccWorld
        (observed) baseline to score candidate ego trajectories.
        """
        out = self._forward(occ_seq, rel_poses, gt_mode, decode_occ=True)
        return out["sem_pred"][0].cpu().numpy()

    @torch.no_grad()
    def plan(self, occ_seq, rel_poses, gt_mode, mode_index=None, to_env=False,
             decode_occ=True):
        """occ_seq [F,200,200,16] (F>=end_frame), rel_poses [F,2],
        gt_mode [F,3] one-hot -> plan [6,2] ego-centred waypoints.

        ``decode_occ``: also decode the predicted occupancy (expensive; only
        needed for occ metrics).  The OccWorld trajectory is in its own frame
        (forward = +y); pass ``to_env=True`` to rotate into the WorldOcc environment
        frame (forward = +x), i.e. (x, y) -> (y, -x).
        """
        out = self._forward(occ_seq, rel_poses, gt_mode, decode_occ=decode_occ)
        pose = out["pose_decoded"][0]                           # [6,3,2]
        if mode_index is None:
            gm = np.asarray(gt_mode, np.float32)
            mode = np.argmax(gm[self.mid_frame:self.end_frame], -1)[0]
        else:
            mode = mode_index
        disp = pose[:, mode].cpu().numpy()
        plan = np.cumsum(disp, axis=0)
        if to_env:
            plan = np.stack([plan[:, 1], -plan[:, 0]], axis=-1)
        return plan
