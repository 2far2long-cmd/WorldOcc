"""SB3-compatible feature extractor for the single-actor editing policy.

Reuses shared single-scale deformable attention.  The current-frame BEV
latent is sampled directly at the actor's BEV position by a single-level
(50×50) deformable attention — no BEV self-attention, no temporal fusion over
``bev_history`` and no multi-scale 50/25/12 convs, so the extractor is light
(the frozen tokenizer latent already carries the temporal alignment).  No
mask or slot embedding — just pose + class + size → token.

The default actor extractor is deliberately local-only.  An optional global
BEV cross-attention branch can be enabled explicitly for the global-context
ablation; it is never enabled implicitly by the rollout horizon.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class EgoStatusFeatureExtractor(BaseFeaturesExtractor):
    """BEV-less ego feature extractor — the perception-free (Ego-MLP-style)
    ablation for the RL ego policy.

    Consumes ONLY the ego-status obs (``actor_velocity`` [3], ``ego_intent``
    [2], ``ego_lcf`` [12, 3] kinematic history, ``actor_sizes`` [3]) through a
    small MLP.  The BEV occupancy is ignored entirely, so it isolates whether
    the reward + PPO setup can learn route-following WITHOUT perception, and
    its forward/backward is far cheaper than the deformable-attention extractor.
    """

    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        in_dim = 3 + 3 + 12 * 3 + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, features_dim), nn.ReLU(True),
            nn.Linear(features_dim, features_dim), nn.ReLU(True),
            nn.Linear(features_dim, features_dim))

    def forward(self, obs):
        vel = obs['actor_velocity'].float()
        intent = obs['ego_intent'].float()
        lcf = obs['ego_lcf'].float()
        sizes = obs['actor_sizes'].float()
        x = torch.cat([vel, intent, lcf.reshape(lcf.shape[0], -1), sizes],
                      dim=1)
        return self.net(x)

class WorldOccEgoFeatureExtractor(BaseFeaturesExtractor):
    """The light BEV + ego-status hybrid for the RL ego policy.

    The MLP (status) branch is the base feature; the BEV branch is selected by
    ``bev_mode`` for the ablation study:

      * ``deform`` (default): a SINGLE-scale ego-anchored deformable attention
        samples the current ``bev`` latent around the ego (ref = the BEV
        centre).  This is the WorldOcc-Agent architecture.
      * ``cross``: one global cross-attention layer queries the complete BEV
        with the status feature (the global-context ablation).
      * ``status``: BEV ignored entirely; only the status MLP is used (the
        perception-free ablation).

    ``MultiScaleActorDeformableAttention`` already applies the residual
    (``+ identity`` = the status query) and a built-in LayerNorm, so its output
    is returned directly -- no outer add/norm (the WorldOccActorFeatureExtractor
    uses the module the same way).  No multi-scale convs, no
    SelfAttention/TemporalFusion -- the tokenizer latent already carries the
    temporal alignment (or the raw per-frame latent under
    ``tokenizer_no_history``).  Much lighter than WorldOccActorFeatureExtractor,
    so PPO trains like the MLP while still perceiving the occupancy.
    """

    def __init__(self, observation_space, features_dim=128, embed_dims=128,
                 num_heads=8, num_points=4, bev_mode='deform'):
        super().__init__(observation_space, features_dim)
        self.embed_dims = embed_dims
        self.bev_mode = bev_mode
        in_dim = 3 + 3 + 12 * 3 + 3
        self.status_net = nn.Sequential(
            nn.Linear(in_dim, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims))
        if self.bev_mode == 'deform':
            self.bev_attn = MultiScaleActorDeformableAttention(
                embed_dims=embed_dims, num_heads=num_heads, num_levels=1,
                num_points=num_points, learned_ref=False)
        elif self.bev_mode == 'cross':
            self.global_attn = nn.MultiheadAttention(
                embed_dims, num_heads, batch_first=True)
            self.global_norm = nn.LayerNorm(embed_dims)
        elif self.bev_mode != 'status':
            raise ValueError(f'Unknown ego bev_mode: {self.bev_mode!r}')

    def forward(self, obs):
        B = obs['bev'].shape[0]
        vel = obs['actor_velocity'].float()
        intent = obs['ego_intent'].float()
        lcf = obs['ego_lcf'].float()
        sizes = obs['actor_sizes'].float()
        status = self.status_net(torch.cat(
            [vel, intent, lcf.reshape(B, -1), sizes], dim=1))  # [B, C]

        if self.bev_mode == 'status':
            return status

        bev = obs['bev'].flatten(2).permute(0, 2, 1)   # [B, 2500, C]

        if self.bev_mode == 'cross':
            # Global-context ablation: query the complete BEV with the status
            # feature. ``need_weights=False`` avoids materializing the map.
            global_feat, _ = self.global_attn(
                status.unsqueeze(1), bev, bev, need_weights=False)
            return self.global_norm(status + global_feat.squeeze(1))

        spatial_shapes = torch.tensor([[50, 50]], dtype=torch.long,
                                      device=bev.device)
        level_start_index = torch.zeros(1, dtype=torch.long, device=bev.device)
        ref = bev.new_zeros(B, 1, 2) + 0.5             # ego at BEV centre
        _, bev_feat = self.bev_attn(
            actor_queries=status.unsqueeze(1),
            bev_emb_list=[bev],
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            ref_points=ref,
        )                                              # [B, 1, C]
        return bev_feat.squeeze(1)

from mmdet3d.models.worldocc.world_model.ii_former.actor_attention import MultiScaleActorDeformableAttention


class SingleActorEncoder(nn.Module):
    """Simple encoder: pose + velocity + class + size → token. No mask/slot."""

    def __init__(self, embed_dims, num_classes):
        super().__init__()
        self.pose_encoder = nn.Sequential(
            nn.Linear(6, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, embed_dims))
        self.vel_encoder = nn.Sequential(
            nn.Linear(3, embed_dims // 2), nn.ReLU(True),
            nn.Linear(embed_dims // 2, embed_dims))
        self.class_embedding = nn.Embedding(num_classes, embed_dims)
        self.bbox_encoder = nn.Linear(3, embed_dims)

    def forward(self, actor_pose, actor_velocity, actor_class, actor_size):
        # actor_pose: [B, 6] (xy + quat, z dropped)
        # actor_velocity: [B, 3] (w, vx, vy)
        # actor_class: [B] long
        # actor_size: [B, 3]
        feat = self.pose_encoder(actor_pose)
        feat = feat + self.vel_encoder(actor_velocity)
        feat = feat + self.class_embedding(actor_class)
        feat = feat + self.bbox_encoder(actor_size)
        return feat.unsqueeze(1)  # [B, 1, C]


class ActorStatusFeatureExtractor(BaseFeaturesExtractor):
    """BEV-less actor feature extractor — the perception-free ablation.

    Consumes ONLY the actor-status obs (``actor_pose`` [6], ``actor_velocity``
    [3], ``actor_class``, ``actor_sizes`` [3]) through the same
    ``SingleActorEncoder``; the BEV occupancy is ignored entirely, isolating
    whether the reward + PPO setup can learn to attack the ego WITHOUT
    occupancy perception (the actor analogue of the ego's
    ``EgoStatusFeatureExtractor``).
    """

    def __init__(self, observation_space, features_dim=128,
                 embed_dims=128, num_classes=18):
        super().__init__(observation_space, features_dim)
        self.actor_encoder = SingleActorEncoder(embed_dims, num_classes)
        self.head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, features_dim))

    def forward(self, obs):
        actor_class = obs['actor_class'].long().squeeze(1)   # [B]
        actor_pose = obs['actor_pose'].float()                # [B, 6]
        actor_velocity = obs['actor_velocity'].float()        # [B, 3]
        actor_size = obs['actor_sizes'].float()               # [B, 3]
        tok = self.actor_encoder(actor_pose, actor_velocity,
                                 actor_class, actor_size)     # [B, 1, C]
        return self.head(tok.squeeze(1))                      # [B, features_dim]


class WorldOccActorFeatureExtractor(BaseFeaturesExtractor):
    """SB3 feature extractor for the single-actor editing policy.

    The BEV branch is selected by ``bev_mode`` for the ablation study:

      * ``deform`` (default): the current-frame BEV latent is sampled at the
        actor's BEV position by a single-level deformable attention.  This is
        the WorldOcc-Agent architecture.
      * ``cross``: one global cross-attention layer queries the complete BEV
        with the already actor-localized feature (the global-context ablation).
      * ``status``: BEV ignored entirely; only the actor-status encoder is
        used (the perception-free ablation).

    By default there is no self-attention, temporal fusion, multi-scale
    convolution, route/LCF conditioning or per-class expert.
    """

    def __init__(self, observation_space, features_dim=128,
                 embed_dims=128, num_heads=8, num_classes=18,
                 bev_mode='deform'):
        super().__init__(observation_space, features_dim)

        self.embed_dims = embed_dims
        self.bev_mode = bev_mode

        self.actor_encoder = SingleActorEncoder(embed_dims, num_classes)
        self.status_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims))
        if self.bev_mode == 'deform':
            self.actor_attn = MultiScaleActorDeformableAttention(
                embed_dims=embed_dims, num_heads=num_heads, num_levels=1, num_points=4,
                learned_ref=False)
        elif self.bev_mode == 'cross':
            self.global_attn = nn.MultiheadAttention(
                embed_dims, num_heads, batch_first=True)
            self.global_norm = nn.LayerNorm(embed_dims)
        elif self.bev_mode != 'status':
            raise ValueError(f'Unknown actor bev_mode: {self.bev_mode!r}')

    def forward(self, obs):
        B = obs['bev'].shape[0]
        actor_class = obs.get('actor_class')
        if actor_class is not None:
            actor_class = actor_class.long().squeeze(1)  # [B, 1] → [B]

        actor_pose = obs['actor_pose']  # [B, 6] — x, y, qw, qx, qy, qz, z already dropped
        actor_size = obs['actor_sizes']                         # [B, 3]
        actor_velocity = obs.get('actor_velocity',               # [B, 3] — w, vx, vy
                                 torch.zeros_like(actor_pose[:, :3]))

        actor_tokens = self.actor_encoder(actor_pose, actor_velocity,
                                          actor_class, actor_size)  # [B, 1, C]

        if self.bev_mode == 'status':
            # Perception-free ablation: the actor-status token alone.
            return self.status_head(actor_tokens.squeeze(1))

        # The current-frame BEV latent, flattened to tokens — no self-attention,
        # no temporal fusion over bev_history, no multi-scale convs (the frozen
        # tokenizer latent already carries the temporal alignment).
        bev = obs['bev'].flatten(2).permute(0, 2, 1)        # [B, 2500, C]

        if self.bev_mode == 'cross':
            # Global-context ablation: query the complete current BEV with the
            # actor token. ``need_weights=False`` avoids materializing the map.
            global_feat, _ = self.global_attn(
                actor_tokens, bev, bev, need_weights=False)
            actor_feat = self.global_norm(actor_tokens + global_feat)
            return actor_feat.squeeze(1)  # [B, 128]

        # Default ``deform``: anchor the deformable attention at the actor's
        # actual BEV position (normalized row/col in [0, 1]) instead of a
        # learned anchor: small actors (pedestrian/bicycle/motorcycle) occupy
        # only a couple of BEV cells, so a mis-anchored reference point samples
        # the wrong region and the policy never sees their local context.  The
        # 50×50 latent covers [-40, 40] m and the obs pose is in the same ego
        # frame as the BEV.
        bev_range = 40.0
        actor_ref = ((actor_pose[:, :2] + bev_range) / (2 * bev_range))
        # The occupancy latent is indexed row=x, col=y, but the deformable
        # attention reference is normalized (col, row) = (y, x) — swap so the
        # anchor lands on the actor's actual BEV cell.
        actor_ref = actor_ref[:, [1, 0]].clamp(0, 1).unsqueeze(1)  # [B, 1, 2]

        spatial_shapes = torch.tensor([[50, 50]], dtype=torch.long, device=bev.device)
        level_start_index = torch.zeros(1, dtype=torch.long, device=bev.device)
        _, actor_feat = self.actor_attn(
            actor_queries=actor_tokens,
            bev_emb_list=[bev],
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            ref_points=actor_ref,
        )  # [B, 1, C]

        return actor_feat.squeeze(1)  # [B, 128]


class MultiActorFeatureExtractor(BaseFeaturesExtractor):
    """Shared-weight feature extractor for the n-actor IPPO policy.

    Applies the *same* single-actor encoder (:class:`WorldOccActorFeatureExtractor`)
    to every actor slot (parameter sharing across the fleet), then flattens the
    per-slot features agent-major into one ``n * features_dim`` vector.  The
    standard SB3 policy/value MLPs therefore map the shared per-slot features
    to the joint ``2 n`` action and the joint scalar value.

    The observation is the batched multi-actor Dict produced by
    :class:`worldocc.simulator.multi_actor_env.WorldOccMultiActorEnv`
    (``bev`` ``[B,128,50,50]`` and per-slot ``[B, n, ...]`` fields).
    """

    def __init__(self, observation_space, n_agents=3, features_dim=128,
                 embed_dims=128, num_heads=8, num_classes=18,
                 bev_mode='deform'):
        super().__init__(observation_space, features_dim * int(n_agents))
        self.n = int(n_agents)
        self.agent_extractor = WorldOccActorFeatureExtractor(
            observation_space, features_dim=features_dim, embed_dims=embed_dims,
            num_heads=num_heads, num_classes=num_classes, bev_mode=bev_mode)
        # The CUDA deformable-attention op requires the batch to divide
        # ``im2col_step`` (default 64); per-agent encoding gives B*n, which is
        # not generally a divisor, so use step 1 (always valid).
        attn = getattr(self.agent_extractor, 'actor_attn', None)
        if attn is not None and hasattr(attn, 'im2col_step'):
            attn.im2col_step = 1

    def forward(self, obs):
        bev = obs['bev']                                   # [B, 128, 50, 50]
        b = bev.shape[0]
        n = self.n
        single = {
            'bev': bev.unsqueeze(1).expand(
                b, n, *bev.shape[1:]).reshape(b * n, *bev.shape[1:]),
            'actor_pose': obs['actor_pose'].float().reshape(b * n, 6),
            'actor_velocity': obs['actor_velocity'].float().reshape(b * n, 3),
            'actor_class': obs['actor_class'].long().reshape(b * n, 1),
            'actor_sizes': obs['actor_sizes'].float().reshape(b * n, 3),
        }
        feats = self.agent_extractor(single)               # [B*n, d]
        return feats.reshape(b, n * feats.shape[-1])
