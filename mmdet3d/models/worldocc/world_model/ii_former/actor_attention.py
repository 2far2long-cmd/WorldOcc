import math
import warnings
from typing import Optional, no_type_check

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
from mmcv.utils import ext_loader
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.runner.base_module import BaseModule
from mmcv.utils import deprecated_api_warning
from .ms_def_attn_function import MultiScaleDeformableAttnFunction_fp32

ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])


@ATTENTION.register_module()
class DeformableActorCrossAttention(BaseModule):
    """Deformable cross-attention from actor queries to BEV features."""

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=1,
                 num_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=False,
                 num_classes=0,
                 learned_ref=False,
                 self_attn=False,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.im2col_step = im2col_step

        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(
            embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)

        # Learned reference point head (per-layer, for decoder)
        if learned_ref:
            self.ref_point_head = nn.Sequential(
                nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
                nn.Linear(embed_dims // 2, 2))

        self.init_weights()

    def init_weights(self):
        constant_init(self.sampling_offsets, 0.)
        device = next(self.parameters()).device
        thetas = torch.arange(self.num_heads, dtype=torch.float32, device=device) \
            * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    @no_type_check
    def forward(self, query, key=None, value=None, plan_identity=None,
                query_identiy=None, query_pos=None, hist_queries=None,
                plan_queries=None, actor_queries=None, valid_actor_masks=None,
                actor_ref_points=None, spatial_shapes=None, level_start_index=None,
                **kwargs):
        if plan_identity is None:
            plan_identity = actor_queries
        if query_identiy is None:
            query_identiy = query

        # Learned per-layer reference points for non-present actors;
        # present actors use their known BEV pose as the anchor.
        pose_ref_points = kwargs.get('pose_ref_points')
        if pose_ref_points is not None and valid_actor_masks is not None:
            learned_ref = self.ref_point_head(actor_queries).sigmoid()
            learned_ref = learned_ref.unsqueeze(2)  # [B, N, 1, 2]
            mask_ = valid_actor_masks.unsqueeze(-1).unsqueeze(-1).float()  # [B, N, 1, 1]
            actor_ref_points = torch.where(mask_.bool(), pose_ref_points.unsqueeze(2), learned_ref)
            actor_ref_points = actor_ref_points.clamp(0, 1)
        elif actor_ref_points is None and hasattr(self, 'ref_point_head'):
            actor_ref_points = self.ref_point_head(actor_queries).sigmoid()
            actor_ref_points = actor_ref_points.unsqueeze(2)
        elif actor_ref_points is not None:
            actor_ref_points = actor_ref_points.clamp(0, 1)
        bs, na, _ = actor_queries.shape

        # Project BEV features as values
        value = self.value_proj(query)
        bs, nv, _ = value.shape
        value = value.view(bs, nv, self.num_heads, -1)  # [bs, n_v, n_heads, head_dim]

        # Sampling offsets from actor queries
        sampling_offsets = self.sampling_offsets(actor_queries).view(
            bs, na, self.num_heads, self.num_levels, self.num_points, 2)
        assert not torch.any(torch.isnan(sampling_offsets)), "NaN in sampling_offsets"
        assert not torch.any(torch.isinf(sampling_offsets)), "Inf in sampling_offsets"

        attention_weights = self.attention_weights(actor_queries).view(
            bs, na, self.num_heads, self.num_levels, self.num_points)
        attention_weights = attention_weights.softmax(dim=-1)
        assert not torch.any(torch.isnan(attention_weights)), "NaN in attention_weights"

        # Reference points + normalized offsets → sampling locations
        offset_normalizer = torch.stack(
            [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)  # [n_levels, 2] → (w, h)
        sampling_locations = actor_ref_points[:, :, None, :, None, :] \
            + sampling_offsets / offset_normalizer[None, None, None, :, None, :]

        output = MultiScaleDeformableAttnFunction_fp32.apply(
            value, spatial_shapes, level_start_index,
            sampling_locations, attention_weights, self.im2col_step)

        output = self.output_proj(output)
        assert not torch.any(torch.isnan(output)), "NaN in deformable cross-attn output"
        result = self.dropout(output) + plan_identity
        return query, result


@ATTENTION.register_module()
class MultiScaleActorDeformableAttention(BaseModule):
    """True multi-scale deformable attention with shared reference points.

    Actor queries attend to all BEV scales in a single operation with joint
    softmax over num_levels × num_points, matching the original Deformable DETR
    design. Reference points are predicted from actor queries via a shared MLP.
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=3,
                 num_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 learned_ref=True,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.im2col_step = im2col_step
        self.learned_ref = learned_ref

        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(
            embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)

        if learned_ref:
            self.ref_point_head = nn.Sequential(
                nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(True),
                nn.Linear(embed_dims // 2, 2))

        self.actor_norm = nn.LayerNorm(embed_dims)

        self.init_weights()

    def init_weights(self):
        constant_init(self.sampling_offsets, 0.)
        device = next(self.parameters()).device
        thetas = torch.arange(self.num_heads, dtype=torch.float32, device=device) \
            * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    @no_type_check
    def forward(self, query=None, key=None, value=None, identity=None,
                query_pos=None, key_pos=None, attn_mask=None,
                key_padding_mask=None, **kwargs):
        actor_queries = kwargs.get('actor_queries')
        bev_emb_list = kwargs.get('bev_emb_list')
        spatial_shapes = kwargs.get('spatial_shapes')
        level_start_index = kwargs.get('level_start_index')

        if identity is None:
            identity = actor_queries

        bs, na, _ = actor_queries.shape

        # Concat all BEV scales → single projection (value_proj is per-token)
        v = torch.cat(bev_emb_list, dim=1)
        value = self.value_proj(v).view(
            bs, -1, self.num_heads, self.embed_dims // self.num_heads)

        # Shared reference points: use provided or predict from actor queries
        ref_points = kwargs.get('ref_points')
        if ref_points is None:
            assert self.learned_ref
            ref_points = self.ref_point_head(actor_queries).sigmoid()
        # [B, N, 2] or [B, N, 1, 2]

        # Per-query sampling offsets
        sampling_offsets = self.sampling_offsets(actor_queries).view(
            bs, na, self.num_heads, self.num_levels, self.num_points, 2)

        # Joint softmax over num_levels × num_points
        attention_weights = self.attention_weights(actor_queries).view(
            bs, na, self.num_heads, -1)
        attention_weights = attention_weights.softmax(dim=-1)
        attention_weights = attention_weights.view(
            bs, na, self.num_heads, self.num_levels, self.num_points)

        # Sampling locations: ref_point + normalized offsets
        offset_normalizer = torch.stack(
            [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        sampling_locations = ref_points[:, :, None, None, None, :] \
            + sampling_offsets / offset_normalizer[None, None, None, :, None, :]

        output = MultiScaleDeformableAttnFunction_fp32.apply(
            value, spatial_shapes, level_start_index,
            sampling_locations, attention_weights, self.im2col_step)

        output = self.output_proj(output)
        result = self.dropout(output) + identity
        result = self.actor_norm(result)
        return query, result


@ATTENTION.register_module()
class BevActorCrossAttention(BaseModule):
    """Standard cross-attention: Q=BEV, KV=condition tokens.

    Inject into each decoder layer like DiT: self_attn → cond_cross_attn → ffn.
    Returns (conditioned_BEV, unchanged_condition) for actor_cross_attn signature.
    """

    def __init__(self, embed_dims=256, num_heads=8, dropout=0.1, init_cfg=None,
                 filter_invalid=False, dist_bias=False, bev_shape=None, **kwargs):
        super().__init__(init_cfg)
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.filter_invalid = filter_invalid
        self.dist_bias = dist_bias
        self.norm = nn.LayerNorm(embed_dims)
        if dist_bias:
            self.tau_head = nn.Linear(embed_dims, num_heads)
            if bev_shape is not None:
                h, w = bev_shape
                yy = torch.arange(h).float() / h
                xx = torch.arange(w).float() / w
                gy, gx = torch.meshgrid(yy, xx, indexing='ij')
                self.register_buffer('bev_pos_grid',
                                     torch.stack([gx, gy], dim=-1).reshape(1, -1, 2))

    def forward(self, query, key=None, value=None, identity=None,
                query_pos=None, key_pos=None, attn_mask=None,
                key_padding_mask=None, **kwargs):
        condition = kwargs.get('actor_queries')
        valid_mask = kwargs.get('valid_actor_masks')
        all_invalid = None
        if self.filter_invalid and valid_mask is not None:
            key_padding_mask = ~valid_mask.bool()
            all_invalid = key_padding_mask.all(dim=-1)
            if all_invalid.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_invalid] = False

        if self.dist_bias:
            actor_ref_points = kwargs.get('actor_ref_points')
            if actor_ref_points is not None:
                actor_pos = actor_ref_points
                if actor_pos.dim() == 4:
                    actor_pos = actor_pos.squeeze(2)
                D = torch.cdist(self.bev_pos_grid.expand(actor_pos.size(0), -1, -1),
                                actor_pos, p=2)
                tau = F.softplus(self.tau_head(query))  # [B, N_bev, H]
                dist_bias = -tau.permute(0, 2, 1).unsqueeze(-1) * D.unsqueeze(1)
                # PyTorch <2.0: 3D attn_mask must be [B*H, L, S]
                dist_bias = dist_bias.reshape(-1, *D.shape[1:])
                attn_mask = dist_bias if attn_mask is None else attn_mask + dist_bias

        attn_out, _ = self.cross_attn(query, condition, condition,
                                      key_padding_mask=key_padding_mask,
                                      attn_mask=attn_mask)
        if all_invalid is not None and all_invalid.any():
            attn_out = torch.where(all_invalid[:, None, None],
                                   torch.zeros_like(attn_out), attn_out)
        query = query + self.dropout(attn_out)
        query = self.norm(query)
        return query, condition
