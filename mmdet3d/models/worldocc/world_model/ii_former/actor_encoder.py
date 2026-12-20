import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorEncoder(nn.Module):
    """Builds slot tokens from per-actor info (pose, class, bbox) + learned slot embedding."""

    def __init__(self, max_actor_num: int, num_classes: int, embed_dims: int, use_class_size=True):
        super().__init__()
        self.use_class_size = use_class_size
        self.learned_slot_embed = nn.Embedding(max_actor_num, embed_dims)
        self.pose_encoder = nn.Sequential(
            nn.Linear(6, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, embed_dims))
        if use_class_size:
            self.class_embedding = nn.Embedding(num_classes, embed_dims)
            self.bbox_encoder = nn.Linear(3, embed_dims)

    def forward(self, batch_size, actor_now_poses, valid_actor_masks,
                actor_class_labels=None, actor_sizes=None):
        slot_embed = self.learned_slot_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)
        mask = valid_actor_masks.unsqueeze(-1).float()

        pose_feat = self.pose_encoder(actor_now_poses)
        slot_tokens = slot_embed + pose_feat * mask

        if self.use_class_size and actor_class_labels is not None:
            class_feat = self.class_embedding(actor_class_labels)
            slot_tokens = slot_tokens + class_feat * mask

        if self.use_class_size and actor_sizes is not None:
            slot_tokens = slot_tokens + self.bbox_encoder(actor_sizes) * mask

        return slot_tokens


class ActorHeads(nn.Module):
    """Predicts t+1 actor properties from shared tokens.
    Independent heads: pose (xy + quat), size (wlh), valid, class.
    """

    def __init__(self, embed_dims: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.pose_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, 6))  # xy + quat
        self.size_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, 3))  # wlh
        self.valid_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, 1))
        self.class_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, num_classes))

    def forward(self, tokens):
        pose = self.pose_head(tokens)
        xy = pose[..., :2]
        q = F.normalize(pose[..., 2:], dim=-1)
        return {
            'pred_actor_pose': torch.cat([xy, q], dim=-1),
            'pred_actor_sizes': self.size_head(tokens),
            'pred_actor_valid': self.valid_head(tokens),
            'pred_actor_class': self.class_head(tokens),
        }
