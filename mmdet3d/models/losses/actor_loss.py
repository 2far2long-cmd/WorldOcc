import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment

from mmdet3d.models.builder import LOSSES


@LOSSES.register_module()
class ActorRotationLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred_ar, targ_ar, actor_frame_masks, frame_weights=None):
        pred_ar = F.normalize(pred_ar, dim=-1)
        targ_ar = F.normalize(targ_ar, dim=-1)
        loss = 1.0 - (pred_ar * targ_ar).sum(dim=-1).abs().clamp(-1, 1)
        loss = loss.permute(0, 2, 1) * actor_frame_masks
        if frame_weights is not None:
            loss = loss * frame_weights.unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        n_valid = actor_frame_masks.sum().clamp(min=1)
        return loss.sum() / n_valid * self.loss_weight


@LOSSES.register_module()
class ActorMSELoss(nn.Module):
    """Masked MSE loss for actor translation regression (x, y)."""

    def __init__(self, loss_weight=1.0, use_log=False, smooth=False, beta=1.0, eps=0.01):
        super().__init__()
        self.loss_weight = loss_weight
        self.use_log = use_log
        self.smooth = smooth
        self.beta = beta
        self.eps = eps

    def forward(self, pred_abs, targ_abs, actor_frame_masks, frame_weights=None):
        if self.use_log:
            pred_abs = pred_abs.clamp(min=self.eps).log()
            targ_abs = targ_abs.clamp(min=self.eps).log()
        diff = (pred_abs - targ_abs).abs()
        if self.smooth:
            loss = torch.where(diff < self.beta, 0.5 * diff.pow(2) / self.beta, diff - 0.5 * self.beta).sum(dim=-1)
        else:
            loss = diff.sum(dim=-1)
        loss = loss.permute(0, 2, 1) * actor_frame_masks
        if frame_weights is not None:
            loss = loss * frame_weights.unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        n_valid = actor_frame_masks.sum().clamp(min=1)
        return loss.sum() / n_valid * self.loss_weight


@LOSSES.register_module()
class ActorFocalLoss(nn.Module):
    """Per-actor focal loss with valid-actor masking.

    For each valid actor at each frame, predicts the OCC3D class (18 classes)
    from the actor query embedding after cross-attending to BEV features.
    Invalid/padded actors are masked out entirely.

    Uses the sigmoid variant of focal loss (each class as independent binary
    classification), matching mmcv's ``FocalLoss(sigmoid=True)`` formulation.
    """

    def __init__(self, gamma=2.0, alpha=0.25, loss_weight=1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.loss_weight = loss_weight

    def forward(self, pred_logits, targ_cls, valid_mask, frame_weights=None):
        B, T, N, C = pred_logits.shape
        loss_total = 0.0
        n_valid_total = 0.0
        for t in range(T):
            pred_t = pred_logits[:, t]
            cls_t = targ_cls[:, t]
            onehot = torch.zeros_like(pred_t)
            onehot.scatter_(2, cls_t.unsqueeze(-1), 1.0)
            mask_t = valid_mask[:, :, t]

            pred = pred_t.reshape(-1, C)
            target = onehot.reshape(-1, C)
            mask = mask_t.reshape(-1)

            ce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            p = torch.sigmoid(pred)
            p_t = p * target + (1 - p) * (1 - target)
            alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)
            loss = alpha_t * ((1 - p_t) ** self.gamma) * ce
            loss = loss.sum(dim=-1)
            loss = loss * mask.float()

            if frame_weights is not None:
                loss = loss * frame_weights[t]
            loss_total += loss.sum()
            n_valid_total += mask.float().sum()
        n_valid_total = n_valid_total.clamp(min=1)
        return loss_total / n_valid_total * self.loss_weight


@LOSSES.register_module()
class ActorFocalBCELoss(nn.Module):
    """Focal loss for binary actor validity prediction.

    Focal loss naturally handles ~95% padded / ~5% valid class imbalance
    via (1-p_t)^γ down-weighting and α class balancing, without needing
    manual pos/neg normalization splits.
    """

    def __init__(self, gamma=2.0, alpha=0.25, loss_weight=1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.loss_weight = loss_weight

    def forward(self, pred, target, slot_active_mask=None, frame_weights=None):
        ce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p = torch.sigmoid(pred)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)
        loss = alpha_t * ((1 - p_t) ** self.gamma) * ce
        if slot_active_mask is not None:
            loss = loss * slot_active_mask.float()
            n_valid = slot_active_mask.sum().clamp(min=1)
        else:
            n_valid = loss.numel()
        if frame_weights is not None:
            loss = loss * frame_weights.unsqueeze(0).unsqueeze(-1)
        return loss.sum() / n_valid * self.loss_weight


@LOSSES.register_module()
class NLLTransLoss(nn.Module):
    """Gaussian NLL loss for translation with learned log-variance."""

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, logvar, target, mask):
        var = torch.exp(logvar) + 1e-6
        mse = (target - pred).pow(2)
        loss = 0.5 * (mse / var + logvar)
        loss = loss.sum(dim=-1)
        loss = loss.permute(0, 2, 1) * mask
        n_valid = mask.sum().clamp(min=1)
        return loss.sum() / n_valid * self.loss_weight


@LOSSES.register_module()
class NLLRotLoss(nn.Module):
    """Gaussian NLL loss for quaternion rotation with learned log-variance."""

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, logvar, target, mask):
        pred = F.normalize(pred, dim=-1)
        sim = torch.abs((pred * target).sum(dim=-1)).clamp(max=1.0 - 1e-6)
        squared_dist = 2.0 * (1.0 - sim)
        var = torch.exp(logvar.squeeze(-1)) + 1e-6
        loss = squared_dist / var + torch.log(var)
        loss = loss.permute(0, 2, 1) * mask
        n_valid = mask.sum().clamp(min=1)
        return loss.sum() / n_valid * self.loss_weight


def quaternion_similarity_loss(q1, q2):
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)
    dot = (q1 * q2).sum(dim=-1).abs()
    return 1 - dot


def quaternion_similarity_loss_pairs(q1, q2):
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)
    dot = (q1 @ q2.T).abs()
    return 1 - dot


@LOSSES.register_module()
class ActorSetLoss(nn.Module):
    """Set-prediction loss for actor sets via Hungarian matching.

    Uses sigmoid focal loss (Deformable DETR style) for classification,
    where matched queries are one-hot targets and unmatched queries are
    all-zeros (background). This eliminates the need for a separate
    ``no_cls`` loss term.

    loss_weight dict keys:
        h_cls_cost, h_pos_cost  — Hungarian matching costs
        pose, rot, size, cls    — loss term weights
    """

    def __init__(self, loss_weight=None, gamma=2.0, alpha=0.25):
        super().__init__()
        lw = loss_weight or {}
        self.h_cls_cost = lw.get('h_cls_cost', 2.0)
        self.h_pos_cost = lw.get('h_pos_cost', 5.0)
        self.lw_pose = lw.get('pose', 1.0)
        self.lw_rot = lw.get('rot', 1.0)
        self.lw_size = lw.get('size', 1.0)
        self.lw_cls = lw.get('cls', 1.0)
        self.gamma = gamma
        self.alpha = alpha

    def _hungarian_match(self, pred_poses, pred_logits, targ_poses, targ_cls, targ_mask):
        B, K, _ = pred_poses.shape
        device = pred_poses.device
        matched_pred, matched_targ = [], []

        for b in range(B):
            valid = targ_mask[b]
            N_valid = valid.sum().item()
            if N_valid == 0:
                matched_pred.append(torch.empty(0, dtype=torch.long, device=device))
                matched_targ.append(torch.empty(0, dtype=torch.long, device=device))
                continue

            pred_sigmoid = pred_logits[b].sigmoid()
            cls_cost = -pred_sigmoid[:, targ_cls[b]]
            pos_cost = torch.cdist(pred_poses[b, :, :2], targ_poses[b, :, :2], p=1.0)
            cost = cls_cost * self.h_cls_cost + pos_cost * self.h_pos_cost
            cost[:, ~valid] = 1e9

            cost_np = cost.cpu().detach().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            r_list, c_list = [], []
            for r, c in zip(row_ind, col_ind):
                if valid[c].item():
                    r_list.append(r)
                    c_list.append(c)

            matched_pred.append(torch.tensor(r_list, dtype=torch.long, device=device))
            matched_targ.append(torch.tensor(c_list, dtype=torch.long, device=device))

        return matched_pred, matched_targ

    def forward(self, pred_pose, pred_size, pred_logits, targ_poses, targ_size, targ_cls, targ_mask):
        B, K, _ = pred_pose.shape
        device = pred_pose.device
        loss_dict = {}

        matched_pred, matched_targ = self._hungarian_match(
            pred_pose, pred_logits, targ_poses, targ_cls, targ_mask)

        mp_all = torch.cat(matched_pred)
        mt_all = torch.cat(matched_targ)
        batch_idx = torch.cat([torch.full_like(mp, b) for b, mp in enumerate(matched_pred)])

        if len(mp_all) > 0:
            bs = float(B)

            loss_dict['actor_pose_loss'] = F.l1_loss(
                pred_pose[batch_idx, mp_all, :2], targ_poses[batch_idx, mt_all, :2],
                reduction='sum') / bs * self.lw_pose
            loss_dict['actor_rot_loss'] = quaternion_similarity_loss(
                pred_pose[batch_idx, mp_all, 2:6], targ_poses[batch_idx, mt_all, 2:6]
            ).sum() / bs * self.lw_rot
            loss_dict['actor_size_loss'] = F.mse_loss(
                pred_size[batch_idx, mp_all], targ_size[batch_idx, mt_all],
                reduction='sum') / bs * self.lw_size
        # ── Unified sigmoid focal loss over ALL queries ──
        #   Matched queries  → one-hot target at the ground-truth class
        #   Unmatched queries → all-zeros (background)
        #   This follows the Deformable DETR paradigm and eliminates the
        #   need for a separate ``no_cls`` loss term.
        C = pred_logits.shape[-1]
        cls_targets = torch.zeros(B, K, C, device=device)
        if len(mp_all) > 0:
            cls_targets[batch_idx, mp_all] = F.one_hot(
                targ_cls[batch_idx, mt_all], num_classes=C).float()

        pred_2d = pred_logits.reshape(-1, C)
        targ_2d = cls_targets.reshape(-1, C)

        ce = F.binary_cross_entropy_with_logits(pred_2d, targ_2d, reduction='none')
        p = torch.sigmoid(pred_2d)
        p_t = p * targ_2d + (1 - p) * (1 - targ_2d)
        alpha_t = targ_2d * self.alpha + (1 - targ_2d) * (1 - self.alpha)
        loss = alpha_t * ((1 - p_t) ** self.gamma) * ce
        loss = loss.sum(dim=-1).sum() / float(B)
        loss_dict['actor_cls_loss'] = loss * self.lw_cls

        return loss_dict
