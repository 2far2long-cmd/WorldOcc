import math
import torch
import torch.nn as nn

from mmdet3d.models.builder import LOSSES


@LOSSES.register_module()
class GRPOLoss(nn.Module):
    def __init__(self, clip_eps=0.2, kl_beta=0.01, loss_weight=1.0):
        super().__init__()
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.loss_weight = loss_weight

    def forward(self, logp_new, logp_old, advantages):
        ratio = torch.exp(logp_new - logp_old)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        kl = (logp_old - logp_new).mean()
        loss = dict(policy_loss=self.loss_weight * policy_loss, kl_loss=self.loss_weight * self.kl_beta * kl)
        return loss
