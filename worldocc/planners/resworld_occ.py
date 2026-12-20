"""Shared open-loop inference helpers for the ResWorld-Occ planner baseline.

ResWorld-Occ feeds the faithful ResWorld head the 3-frame [current, prev1,
prev2] frozen scene-tokenizer BEV latent at its native 128-dim embedding (no
projection) plus the EGO STATUS (the official 9-dim ego-lcf) and route command,
and returns the commanded-mode cumulative plan in the current-lidar frame
(x forward, y left) used by every planner row in the WorldOcc open-loop evals.

Ego-status convention follows the bev-planner family: the 9-dim ego-lcf is the
sole ego input (open-loop = recorded ``gt_ego_lcf_feat``; closed loop = the
env's DRIVEN lcf, never the recorded can-bus / GT ego state).  Two report rows
inherit the bev-planner ego variants:
  * ``ego_in_bev``      -- ego-lcf SE-modulates the fused BEV only
                           (configs/planner/resworld_occ_ego_in_bev.py);
  * ``ego_in_bev_plan`` -- ego-lcf also concat in the init/refined trajectory
                           decoders (configs/..._ego_in_bev_plan.py).

The dataset mirrors the eval protocol: one row per sample whose future is fully
valid, with the two past frames taken from the same scene (the current frame is
repeated at a scene start, matching the start-of-sequence handling of the
tokenizer context).
"""
import os

import numpy as np
import torch

import mmcv
from mmdet3d.models import build_model

MODEL_CONFIG = 'configs/planner/resworld_occ.py'
TOKEN_ROOT = 'data/nuscenes/save_dir/token_4f'
CONTEXT = 2                       # past frames before the current one

VARIANTS = ('ego_in_bev', 'ego_in_bev_plan')
VARIANT_CONFIG = {
    'ego_in_bev': 'configs/planner/resworld_occ_ego_in_bev.py',
    'ego_in_bev_plan': 'configs/planner/resworld_occ_ego_in_bev_plan.py',
}
DEFAULT_VARIANT = 'ego_in_bev_plan'


def default_ckpt(variant):
    return 'ckpts/resworld_occ/%s/best.pt' % variant


class ResWorldOccSamples(object):
    """Open-loop sample list: (infos_index, [curr, prev1, prev2] npz paths,
    command[3], lcf[9])."""

    def __init__(self, infos):
        self.items = []
        for i in range(len(infos)):
            info = infos[i]
            if not np.asarray(info['gt_ego_fut_masks']).all():
                continue
            scene = os.path.basename(os.path.dirname(info['occ_path']))
            cur = os.path.join(TOKEN_ROOT, scene, info['token'] + '.npz')
            if not os.path.exists(cur):
                continue
            paths = [cur]
            for k in range(1, CONTEXT + 1):
                j = i - k
                if j < 0 or infos[j]['scene_token'] != info['scene_token']:
                    paths.append(cur)                   # start of sequence
                    continue
                p = os.path.join(TOKEN_ROOT,
                                 os.path.basename(
                                     os.path.dirname(infos[j]['occ_path'])),
                                 infos[j]['token'] + '.npz')
                paths.append(p if os.path.exists(p) else cur)
            self.items.append(
                (i, paths,
                 np.asarray(info['gt_ego_fut_cmd'], np.float32),
                 np.asarray(info['gt_ego_lcf_feat'], np.float32)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        idx, paths, cmd, lcf = self.items[i]
        ctx = np.stack([np.load(p)['token'] for p in paths])   # [3,128,50,50]
        return idx, ctx, cmd, lcf


class ResWorldOccPlanner(object):
    """Loads a faithful ResWorldOcc build (lcf-ego variant) and plans from a
    batch context + ego lcf.

    ``predict`` mirrors the model's forward_test on the head outputs: the
    commanded-mode per-step offsets, cumsummed into the 6-waypoint plan the
    open-loop/closed-loop protocols execute.  The 9-dim ego lcf is fed through
    the ego-status BEV branch and (for ``ego_in_bev_plan``) the decoder concat.
    """

    def __init__(self, ckpt='', device='cuda:0', variant=DEFAULT_VARIANT,
                 model_config=None):
        if variant not in VARIANTS:
            raise ValueError('unknown ResWorld-Occ variant %r '
                             '(have %s)' % (variant, VARIANTS))
        self.variant = variant
        cfg_path = model_config or VARIANT_CONFIG[variant]
        cfg = mmcv.Config.fromfile(cfg_path)
        self.model = build_model(cfg.model).to(device)
        sd = torch.load(ckpt or default_ckpt(variant),
                        map_location=device)['state_dict']
        sd = {k[len('module.'):] if k.startswith('module.') else k: v
              for k, v in sd.items()}
        self.model.load_state_dict(sd)
        self.model.eval()
        self.device = device

    def predict(self, ctx, lcf, command, which='final'):
        """ctx [B,3,128,50,50] (or a single [3,128,50,50]), lcf [B,9] (or [9]),
        command [B,3] (or [3]) -> cumulative plans [B,6,2] (or [6,2]).

        ``which`` selects the final FGTR-refined trajectory (``'final'``,
        default) or the pre-refinement prior trajectory (``'init'``) that is
        decoded directly from the scene queries, without the temporal-residual
        future-BEV refinement."""
        ctx = np.ascontiguousarray(np.asarray(ctx))
        lcf = np.asarray(lcf, np.float32)
        cmd = np.asarray(command, np.float32)
        # a bare 3-frame context [T,C,h,w] is a single sample
        if ctx.ndim == 4:
            ctx = ctx[None]
        if lcf.ndim == 1:
            lcf = lcf[None]
        if cmd.ndim == 1:
            cmd = cmd[None]
        single = (ctx.shape[0] == 1 and cmd.shape[0] == 1)
        lat = torch.from_numpy(ctx).float().to(self.device)
        bs, T = lat.shape[0], lat.shape[1]
        st = torch.from_numpy(lcf).to(self.device)
        # ego-status BEV branch input [1, bs*T, ego_status_dim]
        cb = st.unsqueeze(1).repeat(1, T, 1).reshape(1, bs * T, -1)
        # ego-lcf for the decoder concat (ignored when ego_lcf_feat_idx None)
        lcf_o = st.unsqueeze(1).unsqueeze(1)
        cmd_o = torch.nn.functional.one_hot(
            torch.tensor(np.argmax(cmd, axis=1), device=self.device),
            3).float().unsqueeze(1).unsqueeze(1)
        with torch.no_grad():
            x = self.model.encode(lat)
            outs = self.model.head([x, cb], None, cmd=cmd_o,
                                   ego_lcf_feat=lcf_o)
        key = 'ego_fut_preds' if which == 'final' else 'init_ego_fut_preds'
        pred = outs[key][torch.arange(bs), np.argmax(cmd, axis=1)]
        plans = torch.cumsum(pred, 1).cpu().numpy()
        return plans[0] if single else plans
