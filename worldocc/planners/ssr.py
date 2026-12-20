"""Faithful port of SSR ("Navigation-Guided Sparse Scene Representation",
ICLR 2025) planning onto the PRE-COMPUTED occupancy scene-tokenizer latents.

The original SSR consumes a dense BEV feature ``[B, 10000, 256]`` produced by
its own BEVFormer encoder, command-gates it (``SELayer``), compresses it to
``num_scenes`` (16) scene tokens with ``TokenLearnerV11``, refines them with a
3-layer self-attention ``latent_decoder``, cross-attends ``3*6 = 18``
way-point queries with a 1-layer ``way_decoder``, and decodes per-step ego
displacements with a 2-layer MLP (``ego_fut_decoder``).  A training-only latent
world model (2-layer self-attn + ``TokenFuser``) predicts the next-frame BEV and
is supervised with an MSE (``loss_bev``).

Here the tokenizer latent ``[128, 50, 50]`` REPLACES the dense BEV.  Per the
reproduction spec the latent is **not** projected to 256 channels: the whole
head is scaled to ``embed_dims = latent C = 128`` keeping SSR's structure and
ratios (pos encoding ``num_feats=64`` -> 128 ch so ``bev_query`` = 256; FFN 2x;
8 heads; ``TokenLearnerV11(16, 256)``; way-point embed ``2*embed = 256``).

Documented adaptations
----------------------
* **Ego status.**  SSR's planning head is ego-free, but its BEV encoder injects
  ``can_bus`` into the BEV queries (``bev_queries + can_bus``,
  ``use_can_bus=True``).  The frozen tokenizer latent carries no ego motion, so
  following ResWorld we inject the 9-dim ego-lcf feature with an MLP + SE gate
  on the latent (ResWorld's ``ego_status_mlp`` + ``ego_status_se``), replacing
  SSR's can_bus path.
* **Per-sample command.**  The original hardcodes the batch command
  (``cmd = cmd[0, 0, 0]``) because it runs ``samples_per_gpu=1``.  At our
  effective batch of 8 the commands are mixed, so the navigation embedding/gating
  and the command-selected mode gather are done per sample.  They reduce exactly
  to the original when the whole batch shares one command.
* **World-model target** is the next frame's tokenizer latent, detached (the
  ``token_4f`` store is 4-frame temporally fused, so this target overlaps the
  input).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

BEV_C = 128                 # frozen tokenizer latent channels
BEV_H = BEV_W = 50          # tokenizer latent spatial size
EGO_FUT_MODE = 3            # right / left / straight
FUT_STEPS = 6               # 6 waypoints @ 0.5 s = 3 s horizon
NUM_SCENES = 16             # SSR scene tokens


# ── TokenLearnerV11 / TokenFuser (verbatim from SSR tokenlearner.py) ─────────
class MlpBlock(nn.Module):
    """Simple MLP block with GELU activation and dropout."""

    def __init__(self, input_dim, mlp_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, output_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        return x


class TokenLearnerV11(nn.Module):
    """TokenLearner v1.1: soft spatial selection of ``num_tokens`` scene tokens."""

    def __init__(self, num_tokens, in_channels, bottleneck_dim=64,
                 dropout_rate=0.):
        super().__init__()
        self.num_tokens = num_tokens
        self.bottleneck_dim = bottleneck_dim
        self.dropout_rate = dropout_rate
        self.layer_norm = nn.GroupNorm(1, in_channels, eps=1e-6)
        self.mlp = MlpBlock(input_dim=in_channels, mlp_dim=self.bottleneck_dim,
                            output_dim=self.num_tokens,
                            dropout_rate=self.dropout_rate)

    def forward(self, inputs, deterministic=True):
        """[B, HW, C] or [B, C, H, W] -> ([B, num_token, C], selection)."""
        if inputs.dim() == 4:
            n, c, h, w = inputs.shape
            inputs = inputs.view(n, c, h * w).permute(0, 2, 1)

        selected = self.mlp(
            self.layer_norm(inputs.permute(0, 2, 1)).permute(0, 2, 1))
        # selected [B, num_token, HW]
        selected = selected.permute(0, 2, 1).softmax(dim=-1)
        feat = inputs.view(inputs.shape[0], -1, inputs.shape[-1])
        outputs = torch.einsum('bsi,bic->bsc', selected, feat)
        return outputs, selected


class TokenFuser(nn.Module):
    """Token fusion module (inverse of TokenLearner), used by the world model."""

    def __init__(self, num_tokens, in_channels, use_normalization=True,
                 bottleneck_dim=64, dropout_rate=0.):
        super().__init__()
        self.use_normalization = use_normalization
        self.bottleneck_dim = bottleneck_dim
        self.dropout_rate = dropout_rate
        self.norm = nn.GroupNorm(1, in_channels, eps=1e-6)
        self.norm1 = nn.GroupNorm(1, in_channels, eps=1e-6) \
            if use_normalization else None
        self.norm2 = nn.GroupNorm(1, in_channels, eps=1e-6) \
            if use_normalization else None
        self.dense = nn.Linear(in_features=num_tokens,
                               out_features=bottleneck_dim)
        self.mlp = MlpBlock(input_dim=in_channels, mlp_dim=bottleneck_dim,
                            output_dim=bottleneck_dim,
                            dropout_rate=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, inputs, original):
        """inputs [B, n_token, C] + original [B, HW, C] -> [B, HW, C]."""
        is_2d = False
        if original.dim() == 4:
            is_2d = True
            n, c, h, w = original.shape
            original = original.view(n, c, h * w).permute(0, 2, 1)

        if self.use_normalization:
            inputs = self.norm1(inputs.permute(0, 2, 1)).permute(0, 2, 1)

        inputs = self.dense(inputs.permute(0, 2, 1))

        if self.use_normalization:
            inputs = self.norm2(inputs)

        original = self.norm(original.permute(0, 2, 1)).permute(0, 2, 1)
        mix = self.mlp(original).sigmoid()

        fused = torch.einsum('bcs,bhs->bhc', inputs, mix)
        fused = self.dropout(fused)

        if is_2d:
            fused = fused.view(n, h, w, c).permute(0, 3, 1, 2)
        return fused


# ── SSE / MLN / positional encoding (verbatim SSR structure) ─────────────────
class MLN(nn.Module):
    """StreamPETR Modulated LayerNorm: FiLM on the command/plan code."""

    def __init__(self, c_dim, f_dim=256, use_ln=True):
        super().__init__()
        self.c_dim = c_dim
        self.f_dim = f_dim
        self.use_ln = use_ln
        self.reduce = nn.Sequential(nn.Linear(c_dim, f_dim), nn.ReLU())
        self.gamma = nn.Linear(f_dim, f_dim)
        self.beta = nn.Linear(f_dim, f_dim)
        if self.use_ln:
            self.ln = nn.LayerNorm(f_dim, elementwise_affine=False)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, c):
        if self.use_ln:
            x = self.ln(x)
        c = self.reduce(c)
        gamma = self.gamma(c)
        beta = self.beta(c)
        return gamma * x + beta


class SELayer(nn.Module):
    """Squeeze-and-excitation command gating applied to the BEV tokens."""

    def __init__(self, channels, act_layer=nn.ReLU, gate_layer=nn.Sigmoid):
        super().__init__()
        self.mlp_reduce = nn.Linear(channels, channels)
        self.act1 = act_layer()
        self.mlp_expand = nn.Linear(channels, channels)
        self.gate = gate_layer()

    def forward(self, x, x_se):
        x_se = self.mlp_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.mlp_expand(x_se)
        return x * self.gate(x_se)


class LearnedPositionalEncoding(nn.Module):
    """Row/col learnable BEV positional encoding -> [B, 2*num_feats, H, W]."""

    def __init__(self, num_feats, row_num_embed=BEV_H, col_num_embed=BEV_W):
        super().__init__()
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)
        self.num_feats = num_feats
        self.row_num_embed = row_num_embed
        self.col_num_embed = col_num_embed

    def forward(self, bs, h, w, device):
        x = torch.arange(w, device=device)
        y = torch.arange(h, device=device)
        x_embed = self.col_embed(x).unsqueeze(0).repeat(h, 1, 1)
        y_embed = self.row_embed(y).unsqueeze(1).repeat(1, w, 1)
        pos = torch.cat([x_embed, y_embed], dim=-1)             # [h, w, 2*C]
        pos = pos.permute(2, 0, 1).unsqueeze(0).repeat(bs, 1, 1, 1)
        return pos


class TransformerDecoderLayer(nn.Module):
    """One mmcv ``BaseTransformerLayer`` with operation_order
    ``(self_attn|cross_attn, norm, ffn, norm)`` (batch_first=False tensors)."""

    def __init__(self, embed_dims, num_heads, ffn_channels, attn_type,
                 dropout=0.0):
        super().__init__()
        assert attn_type in ('self_attn', 'cross_attn')
        self.attn_type = attn_type
        self.attn = nn.MultiheadAttention(embed_dims, num_heads,
                                          dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_channels), nn.ReLU(True),
            nn.Dropout(dropout), nn.Linear(ffn_channels, embed_dims),
            nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, query, key, value, query_pos=None, key_pos=None):
        q = query if query_pos is None else query + query_pos
        k = key if key_pos is None else key + key_pos
        attn_out = self.attn(q, k, value)[0]
        x = self.norm1(query + attn_out)          # attn (res) + norm
        x = self.norm2(x + self.ffn(x))           # ffn (res) + norm
        return x


class SSRPlanner(nn.Module):
    """The whole SSR model (head + optional latent world model) at C=128.

    ``latent`` [B, 128, 50, 50]: the pre-computed frozen-tokenizer latent of the
    current frame.  ``command`` [B, 3]: one-hot (RIGHT, LEFT, FORWARD).  Returns a
    dict with ``ego_fut_preds`` [B, 3, 6, 2] per-step displacements and (when a
    next-frame latent is supplied) ``pred_bev`` [B, 2500, 128].
    """

    def __init__(self, embed_dims=BEV_C, num_heads=8, ffn_channels=256,
                 num_scenes=NUM_SCENES, ego_fut_mode=EGO_FUT_MODE,
                 fut_ts=FUT_STEPS, bev_h=BEV_H, bev_w=BEV_W, pos_num_feats=64,
                 latent_layers=3, way_layers=1, world_layers=2,
                 ego_status_dim=9, loss_plan_weight=1.0, loss_bev_weight=1.0):
        super().__init__()
        self.embed_dims = embed_dims
        self.fut_ts = fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.num_scenes = num_scenes
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.loss_plan_weight = loss_plan_weight
        self.loss_bev_weight = loss_bev_weight

        self.pos_encoding = LearnedPositionalEncoding(pos_num_feats, bev_h, bev_w)
        self.navi_embedding = nn.Embedding(3, embed_dims)
        self.navi_se = SELayer(embed_dims)

        # Ego-lcf injection (ResWorld-style), replacing SSR's can_bus path.
        self.ego_status_mlp = nn.Sequential(
            nn.Linear(ego_status_dim, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims))
        self.ego_status_se = SELayer(embed_dims)

        # in_channels = cat(bev_navi(embed), pos(2*pos_num_feats)).
        self.tokenlearner = TokenLearnerV11(num_scenes,
                                            embed_dims + 2 * pos_num_feats)
        self.latent_decoder = nn.ModuleList(
            [TransformerDecoderLayer(embed_dims, num_heads, ffn_channels,
                                     'self_attn') for _ in range(latent_layers)])

        self.way_point = nn.Embedding(ego_fut_mode * fut_ts, embed_dims * 2)
        self.way_decoder = nn.ModuleList(
            [TransformerDecoderLayer(embed_dims, num_heads, ffn_channels,
                                     'cross_attn') for _ in range(way_layers)])

        self.ego_fut_decoder = nn.Sequential(
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, 2))
        self.action_mln = MLN(fut_ts * 2, f_dim=embed_dims)

        self.latent_world_model = nn.ModuleList(
            [TransformerDecoderLayer(embed_dims, num_heads, ffn_channels,
                                     'self_attn')
             for _ in range(world_layers)])
        self.tokenfuser = TokenFuser(num_scenes, embed_dims)

        self.loss_plan_reg = nn.L1Loss(reduction='none')
        self.loss_bev = nn.MSELoss(reduction='mean')
        self._init_weights()

    def _init_weights(self):
        for decoder in (self.latent_decoder, self.way_decoder,
                        self.latent_world_model):
            for p in decoder.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    @staticmethod
    def _flatten(latent):
        if latent.dim() == 4:
            return latent.flatten(2).permute(0, 2, 1)          # [B, HW, C]
        return latent

    def forward(self, latent, command, ego_status=None, next_latent=None):
        B = latent.shape[0]
        command = command.reshape(B, -1)

        bev_embed = self._flatten(latent)                      # [B, HW, C]
        if ego_status is not None:
            st = self.ego_status_mlp(
                ego_status.reshape(B, -1).float())[:, None]     # [B, 1, C]
            bev_embed = self.ego_status_se(bev_embed, st)       # [B, HW, C]
        pos = self.pos_encoding(B, self.bev_h, self.bev_w,
                                latent.device)
        pos = pos.flatten(2).permute(0, 2, 1)                  # [B, HW, 2*pos]

        # PER-SAMPLE navigation embedding (original used one command for the
        # whole batch; identical when all commands match).
        navi_embed = command.float() @ self.navi_embedding.weight   # [B, C]
        bev_navi = self.navi_se(bev_embed, navi_embed[:, None])     # [B, HW, C]

        bev_query = torch.cat((bev_navi, pos), -1)
        learned_latent_query, _ = self.tokenlearner(bev_query)      # [B, 16, 2C]
        learned_latent_query = learned_latent_query.permute(1, 0, 2)
        latent_query, latent_pos = torch.split(learned_latent_query,
                                               self.embed_dims, dim=2)

        for layer in self.latent_decoder:
            latent_query = layer(latent_query, latent_query, latent_query,
                                 query_pos=latent_pos, key_pos=latent_pos)

        way_point = self.way_point.weight
        wp_pos, way_point = torch.split(way_point, self.embed_dims, dim=1)
        wp_pos = wp_pos.unsqueeze(0).expand(B, -1, -1).permute(1, 0, 2)
        way_point = way_point.unsqueeze(0).expand(B, -1, -1).permute(1, 0, 2)
        for layer in self.way_decoder:
            way_point = layer(way_point, latent_query, latent_query,
                              query_pos=wp_pos, key_pos=latent_pos)

        outputs = self.ego_fut_decoder(way_point)                    # [18,B,2]
        ego_fut_preds = outputs.permute(1, 0, 2).reshape(
            B, self.ego_fut_mode, self.fut_ts, 2)

        # command-selected plan -> action-modulate the scene tokens.
        cmd_idx = command.argmax(dim=-1)
        selected = ego_fut_preds[torch.arange(B, device=latent.device), cmd_idx]
        # [1, B, 12] so it broadcasts over the 16 scene tokens ([16, B, C]),
        # matching the original [1, 1, 12] at B = 1.
        wp_vector = selected.reshape(B, self.fut_ts * 2).unsqueeze(0)
        act_query = self.action_mln(latent_query, wp_vector)         # [16,B,C]

        outs = {
            'bev_embed': bev_embed,
            'scene_query': latent_query,
            'act_query': act_query,
            'ego_fut_preds': ego_fut_preds,
            'pred_bev': None,
        }
        if next_latent is not None:
            pred_latent = act_query
            for layer in self.latent_world_model:
                pred_latent = layer(pred_latent, pred_latent, pred_latent)
            outs['pred_bev'] = self.tokenfuser(pred_latent.permute(1, 0, 2),
                                               bev_embed)            # [B,HW,C]
        return outs

    def loss(self, preds, ego_fut_gt, ego_fut_masks, ego_fut_cmd,
             next_latent=None):
        """SSR losses: masked L1 planning (commanded mode only) + BEV MSE.

        ``ego_fut_gt`` [B,6,2] per-step deltas; ``ego_fut_masks`` [B,6];
        ``ego_fut_cmd`` [B,3] one-hot; ``next_latent`` [B,128,50,50] (optional).
        """
        ego_fut_preds = preds['ego_fut_preds']
        B = ego_fut_preds.shape[0]
        gt = ego_fut_gt.reshape(B, 1, self.fut_ts, 2).repeat(
            1, self.ego_fut_mode, 1, 1)
        masks = ego_fut_masks.reshape(B, 1, self.fut_ts, 1)
        cmd = ego_fut_cmd.reshape(B, self.ego_fut_mode, 1, 1)
        weight = (cmd * masks).repeat(1, 1, 1, 2)
        loss_plan = self.loss_plan_reg(ego_fut_preds, gt)
        loss_dict = {
            'loss_plan_reg': (loss_plan * weight).sum()
            / weight.sum().clamp(min=1.0) * self.loss_plan_weight,
        }
        if preds.get('pred_bev') is not None and next_latent is not None:
            target = self._flatten(next_latent).detach()
            loss_dict['loss_bev'] = self.loss_bev(preds['pred_bev'],
                                                  target) * self.loss_bev_weight
        return loss_dict


def plan_from_pred(pred, command):
    """Pred per-step deltas [B,3,6,2] + one-hot command [B,3] ->
    command-selected cumulative trajectory [B,6,2] (x forward, y left)."""
    idx = torch.argmax(command.reshape(command.shape[0], -1), dim=-1)
    sel = pred[torch.arange(pred.shape[0], device=pred.device), idx]
    return torch.cumsum(sel, dim=1)


class SSRClosedLoop:
    """Closed-loop wrapper for the SSR planner baseline.

    Feeds the faithful SSR head the CURRENT tokenizer-latent frame (SSR was
    trained on the single 4-frame-fused ``token_4f`` latent) at its native
    128-dim embedding, the DRIVEN ego-lcf (9-dim, the bev-planner-family
    ego-status convention) and the route command, and returns the
    commanded-mode cumulative plan in the env frame (x forward, y left).  The
    wrapper interface is identical to ``BevPlannerClosedLoop``
    (``plan(bev_history, lcf, command)``) so it plugs into the shared
    closed-loop runner.
    """

    def __init__(self, ckpt='ckpts/ssr/ssr.pt', device='cuda:0'):
        self.device = device
        self.model = SSRPlanner()
        state = torch.load(ckpt, map_location='cpu')['state_dict']
        self.model.load_state_dict(state)
        self.model.to(device).eval()

    def plan(self, bev_history, lcf, command):
        lat = np.asarray(bev_history)[-1]                     # [128,50,50]
        x = torch.from_numpy(np.asarray(lat, np.float32)).to(
            self.device).unsqueeze(0)
        st = torch.from_numpy(np.asarray(lcf, np.float32)).to(
            self.device).unsqueeze(0)
        cmd = torch.from_numpy(np.asarray(command, np.float32)).to(
            self.device).unsqueeze(0)
        with torch.no_grad():
            pred = self.model(x, command=cmd, ego_status=st)['ego_fut_preds']
        idx = int(np.argmax(np.asarray(command)))
        plan = torch.cumsum(pred[0, idx], dim=0).cpu().numpy()
        return plan.astype(np.float32)
