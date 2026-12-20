"""ResWorld-Occ: the ResWorld planning head fed by a 3-frame occ-token context.

Front-end: the precomputed scene-tokenizer latents ``[bs, T, 128, 50, 50]``
(current + two past) are fed to the ResWorldHead at their native 128-dim
embedding (no projection — same line as BEV-Planner).  The ego-status is the
official 9-dim ego-lcf (the bev-planner-family convention; driven at closed
loop), entering the head's BEV SE branch and, for the ego_in_bev_plan row, the
planner decoders.  The head predicts the 6-frame per-step ego offsets; its
``loss_plan_reg`` + ``loss_plan_reg_init`` (masked L1 on the commanded-mode
offsets) are the planning / BC training signals.  The scene tokenizer is never
called in the model.
"""
import torch
import torch.nn as nn

from mmcv.runner import BaseModule, force_fp32
from mmdet.models import DETECTORS
from mmdet.models.detectors.base import BaseDetector

from ...builder import build_head


@DETECTORS.register_module()
class ResWorldOcc(BaseDetector):
    def __init__(self,
                 pts_bbox_head,
                 occ_in_channels=128,
                 occ_proj_channels=None,
                 num_frames=3,
                 fut_ts=6,
                 ego_fut_mode=3,
                 ego_lcf_feat_idx=list(range(3)),
                 **kwargs):
        super().__init__()
        self.occ_proj = None
        if occ_proj_channels not in (None, 0) \
                and occ_proj_channels != occ_in_channels:
            self.occ_proj = nn.Conv2d(occ_in_channels, occ_proj_channels, 1)
        self.head = build_head(pts_bbox_head)
        self.num_frames = num_frames
        self.fut_ts = fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.ego_lcf_feat_idx = ego_lcf_feat_idx

    def encode(self, latent):
        """latent [bs, T, C, h, w] -> head-ready [bs*T, C, h, w]."""
        bs, T, C, h, w = latent.shape
        x = latent.reshape(bs * T, C, h, w)
        if self.occ_proj is not None:
            x = self.occ_proj(x)
        return x

    def _prep(self, latent, can_bus, cmd, lcf, device):
        bs, T, C, h, w = latent.shape
        x = self.encode(latent)
        cb = can_bus.float().unsqueeze(1).repeat(1, T, 1).reshape(1, bs * T, -1)
        if cmd.dim() == 1:
            cmd = cmd.unsqueeze(1)
        cmd_o = torch.nn.functional.one_hot(
            cmd.argmax(dim=1), self.ego_fut_mode).float().unsqueeze(1).unsqueeze(1)
        lcf_o = lcf.unsqueeze(1).unsqueeze(1) if lcf is not None else None
        return x, cb, cmd_o, lcf_o

    @staticmethod
    def _cmd_from_meta(m, device):
        c = torch.as_tensor(m['gt_ego_fut_cmd'], dtype=torch.float32,
                            device=device).reshape(-1)[:3]   # frame-0 command [3]
        return c

    @staticmethod
    def _lcf_from_meta(m, device):
        """The 9-dim ego-lcf stored in a meta dict (any stored shape)."""
        v = torch.as_tensor(m['gt_ego_lcf_feat'], dtype=torch.float32,
                            device=device).reshape(-1)
        return v[:9]

    @staticmethod
    def _masks_from_meta(m, device):
        if 'gt_ego_fut_masks' in m and m['gt_ego_fut_masks'] is not None:
            return torch.as_tensor(m['gt_ego_fut_masks'], dtype=torch.float32,
                                   device=device)
        if 'valid_frame' in m:
            v = m['valid_frame']
            if isinstance(v, (list, tuple)) and len(v) > 1:
                return torch.as_tensor(list(v), dtype=torch.float32, device=device)
        return torch.ones(6, dtype=torch.float32,
                          device=device) * int(bool(m.get('fut_valid_flag', True)))

    @force_fp32(apply_to=('latent'))
    def forward_train(self,
                      latent=None,
                      img_metas=None,
                      can_bus=None,
                      ego_fut_trajs=None,
                      ego_fut_masks=None,
                      ego_fut_cmd=None,
                      ego_lcf_feat=None,
                      **kwargs):
        """latent [bs, T, 128, 50, 50]; the ego targets are the img_metas."""
        device = latent.device
        if can_bus is None:
            # Ego-status for the BEV branch: the official 9-dim ego-lcf when
            # supplied, else the legacy recorded 18-dim can-bus of the meta.
            can_bus = (ego_lcf_feat if ego_lcf_feat is not None
                       else torch.stack([torch.as_tensor(m['can_bus'],
                                                         device=device)
                                         for m in img_metas]))
        cmd = torch.stack([self._cmd_from_meta(m, device) for m in img_metas])
        lcf = (ego_lcf_feat if ego_lcf_feat is not None
               else torch.stack([self._lcf_from_meta(m, device)
                                 for m in img_metas]))
        fut = (ego_fut_trajs if ego_fut_trajs is not None
               else torch.stack([torch.as_tensor(m['gt_ego_fut_trajs'],
                                                 device=device) for m in img_metas]))
        masks = (ego_fut_masks if ego_fut_masks is not None
                 else torch.stack([self._masks_from_meta(m, device)
                                   for m in img_metas]))

        x, cb, cmd_o, lcf_o = self._prep(latent, can_bus, cmd, lcf, device)
        outs = self.head([x, cb], img_metas,
                         cmd=cmd_o, ego_lcf_feat=lcf_o, ego_fut_trajs=fut.unsqueeze(1))
        return self.head.loss(
            None, None, None, None, outs,
            ego_fut_gt=fut.unsqueeze(1),                    # [bs, 1, 6, 2]
            ego_fut_masks=masks.float().unsqueeze(1).unsqueeze(1),  # [bs, 1, 1, 6]
            ego_fut_cmd=cmd_o,                              # [bs, 1, 1, 3]
            gt_attr_labels=None, img_metas=img_metas)

    def extract_feat(self, *args, **kwargs):
        # The occ tokens are the model input already (LoadStreamLatentToken).
        return None

    def forward(self, latent=None, img_metas=None, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(latent=latent, img_metas=img_metas, **kwargs)
        return self.forward_test(latent=latent, img_metas=img_metas, **kwargs)

    def simple_test(self, img_metas, *args, **kwargs):
        return self.forward_test(img_metas=img_metas, *args, **kwargs)

    def aug_test(self, imgs, img_metas, *args, **kwargs):
        return self.simple_test(img_metas=img_metas, *args, **kwargs)

    def forward_test(self, latent=None, img_metas=None, can_bus=None,
                     ego_fut_cmd=None, ego_lcf_feat=None, **kwargs):
        device = latent.device
        if can_bus is None:
            can_bus = (ego_lcf_feat if ego_lcf_feat is not None
                       else torch.stack([torch.as_tensor(m['can_bus'],
                                                         device=device)
                                         for m in img_metas]))
        cmd = torch.stack([self._cmd_from_meta(m, device) for m in img_metas])
        lcf = (ego_lcf_feat if ego_lcf_feat is not None
               else torch.stack([self._lcf_from_meta(m, device)
                                 for m in img_metas]))
        x, cb, cmd_o, lcf_o = self._prep(latent, can_bus, cmd, lcf, device)
        outs = self.head([x, cb], img_metas, cmd=cmd_o, ego_lcf_feat=lcf_o)
        pred = outs['ego_fut_preds']                        # [bs, mode, 6, 2]
        cmd_idx = torch.argmax(cmd, dim=1)                  # [bs]
        traj = pred[torch.arange(pred.shape[0]), cmd_idx].cumsum(dim=1)
        return dict(ego_fut_preds=traj)
